"""PMD numerics against a pinned author fixture and pretrained Small compositions."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import numpy as np
import pytest

from meristax.core.layers.rotary import RotaryFactors
from meristax.finetune.vision import pmt_head_finetune
from meristax.serialization import load_weights
from meristax.vision.models import (
    PMT,
    dinov3_vits16_pretrain_lvd1689m,
    lingbot_vits16,
)
from meristax.vision.models.pmd import (
    PlainMaskDecoder,
    PMTConfig,
    PMTFeatures,
    ReferenceBatchNorm,
)

DATA = Path(__file__).parents[1] / "data"
REFERENCE = DATA / "pmt_tiny_reference.npz"


def _reference_name(name: str) -> str:
    if name == "queries":
        return "decoder.q.weight"
    match = re.fullmatch(r"lateral\[(\d+)\]\.(.+)", name)
    if match:
        index, suffix = match.groups()
        if suffix == "scale":
            return f"decoder.scalers.{index}"
        if suffix.startswith("norm."):
            return f"norm.{index}.{suffix.removeprefix('norm.')}"
        layer, field = suffix.split(".")
        return f"decoder.lateral_projections.{index}.{'0' if layer == 'fc1' else '2'}.{field}"
    match = re.fullmatch(r"blocks\[(\d+)\]\.(.+)", name)
    if match:
        index, suffix = match.groups()
        suffix = (
            suffix.replace("prenorm.", "norm1.")
            .replace("norm.", "norm2.")
            .replace("attn.proj.", "attention.o_proj.")
            .replace("attn.query_bias", "attention.q_proj.bias")
            .replace("attn.value_bias", "attention.v_proj.bias")
            .replace("ls1.gamma", "layer_scale1.lambda1")
            .replace("ls2.gamma", "layer_scale2.lambda1")
            .replace("mlp.fc1.", "mlp.up_proj.")
            .replace("mlp.fc2.", "mlp.down_proj.")
        )
        return f"decoder.blocks.{index}.{suffix}"
    match = re.fullmatch(r"mask_head\.layers\[(\d+)\]\.(.+)", name)
    if match:
        return f"decoder.mask_head.{2 * int(match[1])}.{match[2]}"
    return "decoder." + re.sub(r"upscale\[(\d+)\]", r"upscale.\1", name)


def _load_decoder(
    fixture, *, decoder_rope: bool = False
) -> tuple[PlainMaskDecoder, eqx.nn.State]:
    config = PMTConfig.small(
        dim=8,
        num_heads=2,
        hidden_dim=8,
        taps=(0, 1),
        num_queries=2,
        num_blocks=2,
        norm_layer="batchnorm",
    )
    decoder, state = eqx.nn.make_with_state(PlainMaskDecoder)(
        config,
        num_classes=3,
        num_prefix_tokens=2,
        patch_size=(8, 8),
        decoder_rope=decoder_rope,
        key=jr.PRNGKey(1),
    )
    consumed = set()

    def copy_author_tensor(path, leaf):
        if not eqx.is_array(leaf):
            return leaf
        name = jtu.keystr(path).lstrip(".")
        if name.endswith(".attn.qkv.weight"):
            prefix = _reference_name(name).removesuffix(".attn.qkv.weight")
            keys = [f"{prefix}.attention.{part}_proj.weight" for part in "qkv"]
            value = np.concatenate([fixture[key] for key in keys], axis=0)
            consumed.update(keys)
        else:
            key = _reference_name(name)
            value = np.asarray(fixture[key])
            consumed.add(key)
        if name.endswith(".conv1.weight"):
            value = value.swapaxes(0, 1)[:, :, ::-1, ::-1]
        if value.shape != leaf.shape:
            assert value.size == leaf.size
            value = value.reshape(leaf.shape)
        return jnp.asarray(value, dtype=leaf.dtype)

    decoder = jtu.tree_map_with_path(copy_author_tensor, decoder)
    for index, lateral in enumerate(decoder.lateral):
        norm = lateral.norm
        for state_index, suffix in (
            (norm.mean_index, "running_mean"),
            (norm.variance_index, "running_var"),
            (norm.count_index, "num_batches_tracked"),
        ):
            key = f"norm.{index}.{suffix}"
            state = state.set(state_index, jnp.asarray(fixture[key]))
            consumed.add(key)
    expected = {key for key in fixture.files if key.startswith(("decoder.", "norm."))}
    assert consumed == expected - {"decoder.attn_mask_probs"}
    return decoder, state


def test_author_sync_batchnorm_training_statistics():
    with np.load(REFERENCE) as fixture:
        norm, state = eqx.nn.make_with_state(ReferenceBatchNorm)(8)
        norm = eqx.tree_at(
            lambda layer: (layer.weight, layer.bias),
            norm,
            (
                jnp.asarray(fixture["norm.0.weight"]),
                jnp.asarray(fixture["norm.0.bias"]),
            ),
        )
        for index, suffix in (
            (norm.mean_index, "running_mean"),
            (norm.variance_index, "running_var"),
            (norm.count_index, "num_batches_tracked"),
        ):
            state = state.set(index, jnp.asarray(fixture[f"norm.0.{suffix}"]))
        values = jnp.asarray(fixture["batchnorm_train.input"])
        output, updated = jax.vmap(
            lambda sample: norm(sample, state, inference=False),
            axis_name="pmt_batch",
            out_axes=(0, None),
        )(values)
        np.testing.assert_allclose(
            output, fixture["batchnorm_train.output"], atol=2e-5, rtol=2e-5
        )
        for index, suffix in (
            (norm.mean_index, "running_mean"),
            (norm.variance_index, "running_var"),
            (norm.count_index, "num_batches_tracked"),
        ):
            np.testing.assert_allclose(
                updated.get(index), fixture[f"batchnorm_train.{suffix}"], atol=2e-6
            )


# The fixture's RoPE is the reference's decoder-owned module
# (models/qualify_pmt.py), so a decoder that owns its RoPE must reproduce the
# fixture from features that carry no encoder rotary.
@pytest.mark.parametrize("decoder_rope", [False, True])
@pytest.mark.parametrize("masked", [True, False])
def test_author_decoder_numerical_parity(masked: bool, decoder_rope: bool):
    provenance = json.loads(REFERENCE.with_suffix(".json").read_text())
    assert provenance["author_revision"] == "0e803722aa5737a242b383dec1b90c2c66b86baa"
    mode = "masked" if masked else "unmasked"
    with np.load(REFERENCE) as fixture:
        decoder, state = _load_decoder(fixture, decoder_rope=decoder_rope)
        decoder = eqx.tree_at(lambda model: model.masked_attention, decoder, masked)
        levels = tuple(jnp.asarray(fixture[f"level.{index}"]) for index in range(2))
        cos = jnp.asarray(fixture["rope.cos"])
        sin = jnp.asarray(fixture["rope.sin"])
        rotary = RotaryFactors(
            sin=jnp.concatenate((jnp.zeros((2, 4)), sin)),
            cos=jnp.concatenate((jnp.ones((2, 4)), cos)),
            layout="split_half",
        )
        if decoder.rope is not None:
            own = decoder.rope.get_factors(H=2, W=3)
            np.testing.assert_allclose(own.cos, cos, atol=1e-6)
            np.testing.assert_allclose(own.sin, sin, atol=1e-6)
            rotary = None
        features = PMTFeatures(
            levels=levels,
            rotary=rotary,
            grid_size=(2, 3),
            patch_size=(8, 8),
            prefix_tokens=("cls", "register_0"),
            taps=(0, 1),
            positional_configuration=(),
            backbone_id="fixture",
            backbone_digest=hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
            input_view="native",
        )
        projected = []
        for index, (layer, level) in enumerate(
            zip(decoder.lateral, levels, strict=True)
        ):
            normalized, _ = layer.norm(level.T, state, inference=True)
            np.testing.assert_allclose(
                normalized.T, fixture[f"normalized.{index}"], atol=2e-6, rtol=2e-6
            )
            value, _ = layer(level, state, inference=True)
            np.testing.assert_allclose(
                value, fixture[f"lateral.{index}"], atol=2e-6, rtol=2e-6
            )
            projected.append(value)
        np.testing.assert_allclose(
            jnp.sum(jnp.stack(projected), axis=0),
            fixture["fused"],
            atol=3e-6,
            rtol=3e-6,
        )
        result, returned_state = decoder(features, state, key=jr.PRNGKey(12))
        assert returned_state is state
        predictions = (*result.auxiliary, result.final)
        assert len(predictions) == (3 if masked else 1)
        for index, prediction in enumerate(predictions):
            np.testing.assert_allclose(
                prediction.class_logits,
                fixture[f"{mode}.class.{index}"],
                atol=2e-4,
                rtol=2e-4,
            )
            np.testing.assert_allclose(
                prediction.mask_logits,
                fixture[f"{mode}.mask.{index}"],
                atol=2e-4,
                rtol=2e-4,
            )


@pytest.mark.live_reference_parity
@pytest.mark.parametrize("provider", ["dinov3", "lingbot"])
def test_pretrained_small_composition_reference_and_decoder_fit(provider: str):
    if provider == "dinov3":
        archive = (
            Path.home()
            / ".cache/meristax/dinov3/dinov3_vits16_pretrain_lvd1689m.tar.lz4"
        )
        if not archive.is_file():
            pytest.skip("DINOv3 Small native checkpoint is not cached locally")
        backbone = dinov3_vits16_pretrain_lvd1689m(pretrained=True)
        fixture_path = DATA / "pmt_dinov3_taps_reference.npz"
    else:
        archive = Path.home() / ".cache/meristax/lingbot/lingbot_vits16.tar.lz4"
        record_path = archive.with_suffix("").with_suffix(".conversion.json")
        if not archive.is_file() or not record_path.is_file():
            pytest.skip("LingBot-Vision Small native checkpoint is not cached locally")
        record = json.loads(record_path.read_text())
        backbone = load_weights(
            lingbot_vits16(),
            path=archive,
            expected_sha256=record["converted_archive_sha256"],
            expected_model_config=record["model_config"],
        )
        fixture_path = DATA / "lingbot_vits16_reference.npz"

    model = PMT(backbone, 3, key=jr.PRNGKey(12), backbone_id=provider)
    with np.load(fixture_path) as reference:
        image = jnp.asarray(reference["image" if provider == "dinov3" else "input"])
        features = model.encode(image)
        assert features.taps == (2, 5, 8, 11)
        assert features.prefix_tokens == (
            "cls",
            "register_0",
            "register_1",
            "register_2",
            "register_3",
        )
        assert features.grid_size == (2, 3)
        for level, tap in zip(features.levels, features.taps, strict=True):
            expected = f"tap_{tap}" + ("" if provider == "dinov3" else "_norm")
            tolerance = 1e-4 if provider == "dinov3" else 1.5e-4
            np.testing.assert_allclose(
                level, reference[expected], atol=tolerance, rtol=tolerance
            )
        output = model.decode(features, key=jr.PRNGKey(13))
        assert output.final.mask_logits.shape == (
            100,
            4 * features.grid_size[0],
            4 * features.grid_size[1],
        )
        assert bool(jnp.all(jnp.isfinite(output.final.mask_logits)))

    plan = pmt_head_finetune(model)
    assert plan.report.total_params > plan.report.trainable_params > 0
    assert all(path.startswith("head.") for path in plan.report.target_paths)
    fit_features = model.encode(jr.normal(jr.PRNGKey(14), (3, 32, 48)))

    def loss(trainable):
        candidate = eqx.combine(trainable, plan.frozen)
        prediction = candidate.decode(fit_features, key=jr.PRNGKey(15)).final
        return jnp.mean(prediction.class_logits**2) + jnp.mean(
            prediction.mask_logits**2
        )

    value, gradient = eqx.filter_value_and_grad(loss)(plan.trainable)
    assert bool(jnp.isfinite(value))
    assert gradient.head.queries is not None
    updated = eqx.combine(
        eqx.apply_updates(
            plan.trainable,
            jtu.tree_map(
                lambda leaf: -1e-4 * leaf if eqx.is_array(leaf) else None,
                gradient,
            ),
        ),
        plan.frozen,
    )
    assert not np.array_equal(updated.head.queries, model.head.queries)
    for old, new in zip(
        jtu.tree_leaves(model.backbone), jtu.tree_leaves(updated.backbone)
    ):
        if eqx.is_array(old):
            np.testing.assert_array_equal(old, new)
    after = updated.encode(jr.normal(jr.PRNGKey(14), (3, 32, 48)))
    for old, new in zip(fit_features.levels, after.levels, strict=True):
        np.testing.assert_array_equal(old, new)
