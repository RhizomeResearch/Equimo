"""Frozen-feature PMD, normalization, and bound checkpoint behavior."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import numpy as np
import pytest

from meristax.finetune import extract_features
from meristax.finetune.vision import pmt_head_finetune
from meristax.utils import nearest_power_of_2_divisor
from meristax.vision import pmt_checkpoint
from meristax.vision._encoder_identity import encoder_array_digest
from meristax.vision.models import PMT, PlainMaskDecoder, PMTConfig, VisionTransformer
from meristax.vision.models import vit as vit_models
from meristax.vision.models.eomt import anneal_mask_state
from meristax.vision.models.pmd import (
    PMTMaskState,
    ReferenceBatchNorm,
    anneal_pmt_mask_state,
)
from meristax.vision.models.pmt import _has_dinov3_rope, mask_free_pmt
from meristax.vision.pmt_checkpoint import (
    load_pmt_checkpoint,
    load_pmt_decoder,
    save_pmt_checkpoint,
    save_pmt_decoder,
)
from support.init_stats import assert_normal, assert_uniform


def _model(
    seed: int = 0,
    *,
    norm: str = "groupnorm",
    norm_kwargs: dict | None = None,
    rope: dict | None = None,
    local_rope: bool = True,
    dynamic_img_size: bool = True,
    class_token: bool = True,
    reg_tokens: int = 1,
    reg_tokens_after_patches: bool = False,
    register_rope: dict | None = None,
) -> tuple[PMT, eqx.nn.State]:
    patch_rope = {
        "strategy": "period",
        "base": 100.0,
        "normalize_coords": "separate",
        "dtype": jnp.float32,
        **(rope or {}),
    }
    backbone = VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=8,
        patch_size=8,
        num_heads=2,
        depths=[2],
        class_token=class_token,
        global_pos_embed_cls=class_token,
        reg_tokens=reg_tokens,
        reg_tokens_after_patches=reg_tokens_after_patches,
        local_pos_embed_reg=register_rope is not None,
        local_pos_embed_config_reg=(
            None if register_rope is None else {**patch_rope, **register_rope}
        ),
        num_classes=0,
        dynamic_img_size=dynamic_img_size,
        use_local_pos_embed=local_rope,
        local_pos_embed_config_patch=patch_rope,
        global_pos_embed_reg=True,
        key=jr.PRNGKey(seed),
    )
    config = PMTConfig.small(
        dim=8,
        num_heads=2,
        hidden_dim=8,
        taps=(0, 1),
        num_blocks=2,
        num_queries=2,
        norm_layer=norm,
        norm_kwargs=norm_kwargs or {},
    )
    return eqx.nn.make_with_state(PMT)(
        backbone, 3, key=jr.PRNGKey(1), config=config, backbone_id="tiny-base"
    )


def test_presets_and_group_count():
    small = PMTConfig.small()
    assert (small.dim, small.num_heads, small.hidden_dim, small.taps) == (
        384,
        6,
        384,
        (2, 5, 8, 11),
    )
    assert (PMTConfig.base().dim, PMTConfig.base().taps) == (768, (2, 5, 8, 11))
    assert (PMTConfig.large().dim, PMTConfig.large().taps) == (1024, (5, 11, 17, 23))
    assert PMTConfig.small(num_queries=200).num_queries == 200
    assert PMTConfig.small(norm_kwargs={"eps": 1e-4}).norm_kwargs == (("eps", 1e-4),)
    assert [nearest_power_of_2_divisor(dim, 32) for dim in (384, 768, 1024)] == [32] * 3
    assert nearest_power_of_2_divisor(24, 32) == 8
    decoder = eqx.filter_eval_shape(
        PlainMaskDecoder,
        PMTConfig.small(
            dim=24,
            num_heads=2,
            hidden_dim=24,
            taps=(0, 1),
            num_queries=2,
            num_blocks=1,
        ),
        num_classes=3,
        num_prefix_tokens=2,
        patch_size=(8, 8),
        key=jr.PRNGKey(0),
    )
    assert decoder.lateral[0].norm.groups == 8
    with pytest.raises(ValueError, match="norm_layer"):
        PMTConfig(norm_layer="unknown")
    with pytest.raises(ValueError, match="normalization option"):
        PMTConfig(norm_kwargs={"momentum": 0.1})


def test_random_decoder_draws_the_reference_pytorch_defaults():
    # The reference builds every decoder layer with PyTorch defaults and never
    # reinitializes them (tue-mps/pmt image/models/pmd.py:52-98 and
    # image/models/layers.py:22-41, 163-248 at 0e80372): nn.Linear and nn.Conv
    # draw weight and bias from uniform(+-1/sqrt(fan_in)), with fan_in of a
    # transposed convolution taken from weight.size(1) * kernel area, the query
    # nn.Embedding draws normal(0, 1), and scales and norms start at one and zero.
    dim, hidden = 512, 1024
    decoder = PlainMaskDecoder(
        PMTConfig.small(
            dim=dim, num_heads=8, hidden_dim=hidden, taps=(0,), num_blocks=1
        ),
        num_classes=3,
        num_prefix_tokens=1,
        patch_size=(8, 8),
        key=jr.PRNGKey(0),
    )
    lateral, block = decoder.lateral[0], decoder.blocks[0]
    attention, upscale = block.attn, decoder.upscale[0]
    uniform = {
        dim: (
            lateral.fc1.weight,
            lateral.fc1.bias,
            # The separate q, k and v projections share fan_in, so the fused
            # weight has their bound; k has no bias, q and v have default ones.
            attention.qkv.weight,
            attention.query_bias,
            attention.value_bias,
            attention.proj.weight,
            attention.proj.bias,
            block.mlp.fc1.weight,
            block.mlp.fc1.bias,
            decoder.class_head.weight,
            *(
                leaf
                for layer in decoder.mask_head.layers
                for leaf in (layer.weight, layer.bias)
            ),
        ),
        dim // 2: (lateral.fc2.weight, lateral.fc2.bias),
        hidden: (block.mlp.fc2.weight, block.mlp.fc2.bias),
        dim * 2 * 2: (upscale.conv1.weight, upscale.conv1.bias),
        3 * 3: (upscale.conv2.weight,),
    }
    for fan_in, leaves in uniform.items():
        for leaf in leaves:
            assert_uniform(leaf, fan_in**-0.5)
    # Four class biases are too few for a spread check.
    assert 0 < np.abs(decoder.class_head.bias).max() <= dim**-0.5
    assert attention.qkv.bias is None

    assert decoder.queries.shape == (100, dim)
    assert_normal(decoder.queries, 1.0)
    for ones in (lateral.scale, block.ls1.gamma, block.ls2.gamma):
        np.testing.assert_array_equal(ones, 1.0)
    for norm in (
        lateral.norm,
        block.prenorm,
        block.norm,
        decoder.decoder_norm,
        upscale.norm,
    ):
        np.testing.assert_array_equal(norm.weight, 1.0)
        np.testing.assert_array_equal(norm.bias, 0.0)


def test_groupnorm_no_state_batch_independence_and_geometry():
    model, state = _model()
    assert not model.is_stateful()
    assert jtu.tree_leaves(state) == []
    assert model.head.lateral[0].norm.groups == 8
    key = jr.PRNGKey(7)
    first = jr.normal(jr.PRNGKey(3), (3, 16, 24))
    second = jr.normal(jr.PRNGKey(4), (3, 16, 24))
    alone = model(first, key=key)
    with_state, returned = model(first, state, key=key)
    np.testing.assert_array_equal(alone.final.mask_logits, with_state.final.mask_logits)
    assert returned is state
    batched = jax.vmap(lambda image: model(image, key=key))(jnp.stack((first, second)))
    np.testing.assert_allclose(
        alone.final.mask_logits, batched.final.mask_logits[0], atol=1e-6
    )
    assert alone.final.mask_logits.shape == (2, 4, 6)
    assert alone.final.class_logits.shape == (2, 4)

    assert len(alone.auxiliary) == 2
    features = model.encode(first)
    assert features.grid_size == (2, 3)
    assert features.prefix_tokens == ("cls", "register_0")
    assert all(level.shape == (8, 8) for level in features.levels)
    np.testing.assert_array_equal(model.encoder_features(first), features.levels[-1])
    np.testing.assert_array_equal(model.features(first, key=key), features.levels[-1])

    cached = model.decode(features, key=key)
    np.testing.assert_array_equal(cached.final.mask_logits, alone.final.mask_logits)
    compiled = eqx.filter_jit(lambda image: model(image, key=key))(first)
    np.testing.assert_allclose(
        compiled.final.mask_logits, alone.final.mask_logits, atol=2e-5
    )


def test_encoder_digest_tells_the_register_order_apart():
    suffix, _ = _model(reg_tokens_after_patches=True)
    prefix, _ = _model()

    # The same arrays, read in another token order.
    arrays = [
        jtu.tree_leaves(eqx.filter(pmt.backbone, eqx.is_array))
        for pmt in (suffix, prefix)
    ]
    assert all(jnp.array_equal(a, b) for a, b in zip(*arrays, strict=True))
    assert suffix.backbone_digest != prefix.backbone_digest


def test_cached_features_reject_a_different_encoder_with_the_same_name():
    original, _ = _model(seed=0)
    different, _ = _model(seed=99)
    image = jr.normal(jr.PRNGKey(17), (3, 16, 24))

    features = original.encode(image)

    assert features.backbone_id == different.backbone_id
    assert features.backbone_digest == original.backbone_digest
    assert features.backbone_digest != different.backbone_digest
    with pytest.raises(ValueError, match="encoder"):
        different.decode(features, key=jr.PRNGKey(18))


@pytest.mark.parametrize("pool", ["mean_patch", "cls_patch_mean"])
def test_named_patch_pools_skip_class_and_register_tokens(pool: str):
    model, _ = _model()
    image = jr.normal(jr.PRNGKey(5), (3, 16, 24))
    tokens = model.encoder_features(image)
    # The fixture encoder has one class and one register token before six patches.
    assert tokens.shape == (8, 8)
    patch_mean = tokens[2:].mean(axis=0)
    expected = (
        patch_mean if pool == "mean_patch" else jnp.concatenate([tokens[0], patch_mean])
    )

    pooled = extract_features(model, image, pool=pool)

    np.testing.assert_allclose(pooled, expected, rtol=1e-6, atol=1e-6)


def test_pools_of_a_class_token_free_encoder_skip_its_register():
    model, _ = _model(class_token=False)
    image = jr.normal(jr.PRNGKey(5), (3, 16, 24))
    tokens = model.encoder_features(image)
    # One register, no class token, then six patches; timm pools such encoders
    # with global_pool='avg'.
    assert tokens.shape == (7, 8)
    patch_mean = tokens[1:].mean(axis=0)

    for pool in ("mean_patch", "auto"):
        pooled = extract_features(model, image, pool=pool)
        np.testing.assert_allclose(pooled, patch_mean, rtol=1e-6, atol=1e-6)
    for pool in ("cls", "cls_patch_mean"):
        with pytest.raises(ValueError, match="CLS prefix token"):
            extract_features(model, image, pool=pool)


@pytest.mark.parametrize("masked_attention", [True, False])
def test_registers_after_the_patches_only_permute_the_reference_layout(
    masked_attention: bool,
):
    # The reference decoder reads patches from ``num_q + num_prefix_tokens`` to
    # the end (tue-mps/pmt image/models/pmd.py:105, :156-162 at 0e80372). Lateral
    # GroupNorm pools every token and attention is permutation-equivariant once
    # rotary rows move with their tokens, so a register after the patches must
    # give the predictions of the same weights with the register first.
    suffix, _ = _model(reg_tokens_after_patches=True)
    prefix, _ = _model()
    if not masked_attention:
        suffix, prefix = (
            mask_free_pmt(model, PMTMaskState(jnp.zeros(2)))
            for model in (suffix, prefix)
        )
    # Same weights; only the static token order differs.
    arrays = [
        jtu.tree_leaves(eqx.filter(pmt.backbone, eqx.is_array))
        for pmt in (suffix, prefix)
    ]
    assert all(jnp.array_equal(a, b) for a, b in zip(*arrays, strict=True))
    image = jr.normal(jr.PRNGKey(5), (3, 16, 24))
    # Block one keeps every mask; block two takes the annealing path.
    call = {"key": jr.PRNGKey(6), "mask_state": PMTMaskState(jnp.array([1.0, 0.5]))}

    features = suffix.encode(image)
    assert features.prefix_tokens == ("cls",)
    assert features.suffix_tokens == ("register_0",)
    output = suffix(image, **call)
    expected = prefix(image, **call)
    assert len(output.auxiliary) == (2 if masked_attention else 0)
    if masked_attention:
        # Zero retention probabilities lift every mask, so the layout
        # comparison below only exercises the masks if they move the output.
        unmasked = suffix(image, key=call["key"], mask_state=PMTMaskState(jnp.zeros(2)))
        assert (
            jnp.abs(output.final.mask_logits - unmasked.final.mask_logits).max() > 1e-2
        )
    for actual, reference in zip(
        (*output.auxiliary, output.final),
        (*expected.auxiliary, expected.final),
        strict=True,
    ):
        assert actual.mask_logits.shape == (2, 4, 6)
        np.testing.assert_allclose(
            actual.mask_logits, reference.mask_logits, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            actual.class_logits, reference.class_logits, rtol=1e-5, atol=1e-5
        )

    # Class token, 2 x 3 patches, register.
    tokens = suffix.encoder_features(image)
    reference_tokens = prefix.encoder_features(image)
    upstream = jnp.concatenate(
        [reference_tokens[:1], reference_tokens[2:], reference_tokens[1:2]]
    )
    np.testing.assert_allclose(tokens, upstream, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        extract_features(suffix, image, pool="mean_patch"),
        tokens[1:-1].mean(axis=0),
        rtol=1e-6,
        atol=1e-6,
    )
    with pytest.raises(ValueError, match="decoder geometry"):
        prefix.head(features, key=jr.PRNGKey(6))
    # Same prefix count as the features, but no trailing register.
    no_suffix = PlainMaskDecoder(
        suffix.head.config,
        num_classes=3,
        num_prefix_tokens=1,
        patch_size=(8, 8),
        key=jr.PRNGKey(1),
    )
    with pytest.raises(ValueError, match="decoder geometry"):
        no_suffix(features, key=jr.PRNGKey(6))


@pytest.mark.parametrize("reg_tokens_after_patches", [True, False])
def test_decoder_rotates_only_the_patch_rows(reg_tokens_after_patches: bool):
    # The reference decoder rotates only the last grid-many rows and leaves the
    # queries, class and register tokens unrotated (tue-mps/pmt
    # image/models/utils.py:107-121, applied by layers.py:189-191 at 0e80372),
    # even when the encoder rotates its registers as ViT-5 does.
    # With one frequency per axis, a unit period puts the 2 x 2 register grid's
    # normalized +-0.5 coordinates at angle pi, where sine vanishes.
    model, _ = _model(
        reg_tokens=4,
        reg_tokens_after_patches=reg_tokens_after_patches,
        register_rope={"base": None, "min_period": 0.3, "max_period": 0.3},
    )
    image = jr.normal(jr.PRNGKey(5), (3, 16, 24))
    call = {"key": jr.PRNGKey(6), "mask_state": PMTMaskState(jnp.array([1.0, 0.5]))}
    features = model.encode(image)
    # Class token, 2 x 3 patches and a 2 x 2 register grid, first or last.
    patches = np.arange(1, 7) if reg_tokens_after_patches else np.arange(5, 11)
    non_patch = np.setdiff1d(np.arange(11), patches)
    # The encoder rotates its registers, as ViT-5 does.
    assert jnp.abs(features.rotary.sin[non_patch]).max() > 1e-2

    def decode_with_angles(rows, angle):
        sin = features.rotary.sin.at[rows].set(jnp.sin(angle))
        cos = features.rotary.cos.at[rows].set(jnp.cos(angle))
        changed = eqx.tree_at(
            lambda f: (f.rotary.sin, f.rotary.cos), features, (sin, cos)
        )
        return model.decode(changed, **call).final.mask_logits

    output = model.decode(features, **call).final.mask_logits
    np.testing.assert_array_equal(decode_with_angles(non_patch, 1.0), output)
    # The patch rows do reach the decoder.
    assert jnp.abs(decode_with_angles(patches, 1.0) - output).max() > 1e-3


@pytest.mark.parametrize(
    ("builder", "reused"),
    [
        ("dinov3_vits16_pretrain_lvd1689m", True),
        # EUPE and LingBot-Vision train the DINOv3 RoPE.
        ("eupe_vits16", True),
        ("lingbot_vits16", True),
        ("vit5_small", False),
        ("dinov2_vits14_reg", False),
    ],
)
def test_only_dinov3_rope_presets_share_their_rope_with_the_decoder(
    builder: str, reused: bool
):
    backbone = eqx.filter_eval_shape(getattr(vit_models, builder))
    assert _has_dinov3_rope(backbone) is reused


@pytest.mark.parametrize(
    "encoder_rope",
    [
        {"base": None, "min_period": 0.5, "max_period": 2.0},
        # ViT-5's axial RoPE (wangf3014/ViT-5 models_vit5.py at b7b0796).
        {"strategy": "mode", "pt_seq_len": 2},
        None,
    ],
    ids=["other-periods", "axial", "none"],
)
def test_decoder_owns_a_dinov3_rope_unless_the_encoder_has_one(
    tmp_path: Path, encoder_rope: dict | None
):
    # The reference reuses the encoder RoPE only for DINOv3 encoders; every
    # other encoder, with or without RoPE, gets a decoder-owned DINOv3 RoPE of
    # theta 100 (tue-mps/pmt image/models/pmt.py:49-55, :158-166 at 0e80372).
    dinov3, _ = _model()
    model, _ = _model(rope=encoder_rope, local_rope=encoder_rope is not None)
    assert dinov3.head.rope is None
    assert jtu.tree_leaves(model.head.rope) == []
    image = jr.normal(jr.PRNGKey(5), (3, 16, 24))
    call = {"key": jr.PRNGKey(6), "mask_state": PMTMaskState(jnp.array([1.0, 0.5]))}
    features = model.encode(image)
    assert (features.rotary is None) == (encoder_rope is None)
    # Same decoder weights; the DINOv3 encoder's rotary is the theta-100 table.
    with_dinov3_rotary = eqx.tree_at(
        lambda f: f.rotary,
        features,
        dinov3.encode(image).rotary,
        is_leaf=lambda node: node is None,
    )
    np.testing.assert_allclose(
        model.decode(features, **call).final.mask_logits,
        dinov3.head(with_dinov3_rotary, **call).final.mask_logits,
        rtol=1e-6,
        atol=1e-6,
    )
    # The reference rescales its own RoPE coordinates in training
    # (layers.py:138-144), while encoder features are always computed at
    # inference.
    training = {**call, "inference": False}
    assert (
        jnp.abs(
            model.head(features, **training).final.mask_logits
            - dinov3.head(with_dinov3_rotary, **training).final.mask_logits
        ).max()
        > 1e-4
    )

    # DINOv3 records are unchanged; a decoder-owned RoPE is recorded so an
    # artifact whose decoder reused the encoder rotary does not load into it.
    assert "decoder_rope" not in pmt_checkpoint._configuration(
        dinov3, kind="decoder", base_digest=""
    )
    restored, _, _ = load_pmt_decoder(save_pmt_decoder(tmp_path / "own", model), model)
    assert restored.head.rope == model.head.rope
    reused = eqx.tree_at(lambda pmt: pmt.head.rope, model, None)
    with pytest.raises(ValueError, match="configuration"):
        load_pmt_decoder(save_pmt_decoder(tmp_path / "reused", reused), model)


@pytest.mark.parametrize("local_rope", [True, False], ids=["rope", "no-rope"])
def test_fixed_size_encoders_are_rejected_with_or_without_rope(local_rope: bool):
    # RoPE is optional, but the decoder's patch grid follows each input's size.
    with pytest.raises(ValueError, match="dynamic-size"):
        _model(local_rope=local_rope, dynamic_img_size=False)


def test_encoders_differing_only_in_rope_periods_are_distinct(tmp_path: Path):
    model, _ = _model()
    other, _ = _model(rope={"base": None, "min_period": 0.5, "max_period": 2.0})
    image = jr.normal(jr.PRNGKey(17), (3, 16, 24))
    decoder = save_pmt_decoder(tmp_path / "decoder", model)

    arrays = [
        jtu.tree_leaves(eqx.filter(pmt.backbone, eqx.is_array))
        for pmt in (model, other)
    ]
    assert all(jnp.array_equal(a, b) for a, b in zip(*arrays, strict=True))
    assert not jnp.array_equal(
        other.backbone.local_pos_embed.patch_rope.freqs,
        model.backbone.local_pos_embed.patch_rope.freqs,
    )
    with pytest.raises(ValueError, match="encoder"):
        other.decode(model.encode(image), key=jr.PRNGKey(18))
    with pytest.raises(ValueError, match="base identity"):
        load_pmt_decoder(decoder, other)


@pytest.mark.parametrize("norm", ["layernorm", "rmsnorm", "none"])
def test_alternative_lateral_norms_are_stateless(norm: str):
    model, state = _model(norm=norm)
    assert not model.is_stateful()
    assert jtu.tree_leaves(state) == []
    output = model(jnp.ones((3, 16, 24)), key=jr.PRNGKey(19))
    assert output.final.mask_logits.shape == (2, 4, 6)
    assert bool(jnp.all(jnp.isfinite(output.final.mask_logits)))


def test_reference_batchnorm_statistics_and_evaluation():
    norm, state = eqx.nn.make_with_state(ReferenceBatchNorm)(2)
    samples = jnp.asarray(
        [
            [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]],
            [[7.0, 9.0, 11.0], [8.0, 10.0, 12.0]],
        ]
    )
    output, updated = jax.vmap(
        lambda sample: norm(sample, state, inference=False),
        axis_name="pmt_batch",
        out_axes=(0, None),
    )(samples)
    data = np.asarray(samples).transpose(1, 0, 2).reshape(2, -1)
    mean = data.mean(axis=1)
    biased = data.var(axis=1)
    unbiased = data.var(axis=1, ddof=1)
    expected = (np.asarray(samples) - mean[None, :, None]) / np.sqrt(
        biased[None, :, None] + 1e-5
    )
    np.testing.assert_allclose(output, expected, atol=1e-6)
    np.testing.assert_allclose(updated.get(norm.mean_index), 0.1 * mean, atol=1e-6)
    np.testing.assert_allclose(
        updated.get(norm.variance_index), 0.9 + 0.1 * unbiased, atol=1e-6
    )
    assert int(updated.get(norm.count_index)) == 1
    evaluation, same = norm(samples[0], updated, inference=True)
    expected_eval = (np.asarray(samples[0]) - 0.1 * mean[:, None]) / np.sqrt(
        (0.9 + 0.1 * unbiased)[:, None] + 1e-5
    )
    np.testing.assert_allclose(evaluation, expected_eval, atol=1e-6)
    assert same is updated


def test_reference_batchnorm_counts_images_with_one_token_each():
    norm, state = eqx.nn.make_with_state(ReferenceBatchNorm)(2)
    samples = jnp.asarray([[[1.0], [2.0]], [[3.0], [4.0]]])
    output, updated = jax.vmap(
        lambda sample: norm(sample, state, inference=False),
        axis_name="pmt_batch",
        out_axes=(0, None),
    )(samples)
    np.testing.assert_allclose(output[:, 0, 0], [-1.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(updated.get(norm.mean_index), [0.2, 0.3])
    with pytest.raises(ValueError, match="at least two"):
        jax.vmap(
            lambda sample: norm(sample, state, inference=False),
            axis_name="pmt_batch",
            out_axes=(0, None),
        )(samples[:1])


def test_reference_batchnorm_excludes_padding_and_empty_batch_preserves_state():
    norm, state = eqx.nn.make_with_state(ReferenceBatchNorm)(2)
    samples = jnp.array(
        [
            [[1.0, 3.0], [2.0, 4.0]],
            [[100.0, 900.0], [-900.0, 800.0]],
            [[5.0, 7.0], [6.0, 8.0]],
        ]
    )
    validity = jnp.array([True, False, True])

    def forward(x, valid, state):
        return jax.vmap(
            lambda value, keep: norm(value, state, inference=False, example_valid=keep),
            axis_name="pmt_batch",
            out_axes=(0, None),
        )(x, valid)

    output, updated = eqx.filter_jit(forward)(samples, validity, state)
    data = np.asarray(samples)[np.asarray(validity)].transpose(1, 0, 2).reshape(2, -1)
    expected = (
        np.asarray(samples)[np.asarray(validity)] - data.mean(-1)[None, :, None]
    ) / np.sqrt(data.var(-1)[None, :, None] + 1e-5)
    np.testing.assert_allclose(output[validity], expected, atol=1e-6)
    np.testing.assert_array_equal(output[~validity], 0)
    np.testing.assert_allclose(updated.get(norm.mean_index), 0.1 * data.mean(-1))
    np.testing.assert_allclose(
        updated.get(norm.variance_index), 0.9 + 0.1 * data.var(-1, ddof=1)
    )
    assert int(updated.get(norm.count_index)) == 1
    empty, unchanged = eqx.filter_jit(forward)(
        jnp.full_like(samples, jnp.nan), jnp.zeros(3, bool), updated
    )
    np.testing.assert_array_equal(empty, 0)
    for left, right in zip(
        jtu.tree_leaves(updated), jtu.tree_leaves(unchanged), strict=True
    ):
        np.testing.assert_array_equal(left, right)


def test_reference_batchnorm_rejects_one_valid_observation_under_jit():
    norm, state = eqx.nn.make_with_state(ReferenceBatchNorm)(1)
    forward = eqx.filter_jit(
        lambda valid: jax.vmap(
            lambda x, v: norm(x, state, inference=False, example_valid=v),
            axis_name="pmt_batch",
            out_axes=(0, None),
        )(jnp.ones((2, 1, 1)), valid)
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="at least two valid"):
        forward(jnp.array([True, False]))


def test_reference_batchnorm_synchronizes_across_devices():
    environment = dict(os.environ)
    environment["JAX_PLATFORMS"] = "cpu"
    environment["XLA_FLAGS"] = (
        environment.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=2"
    )
    result = subprocess.run(
        [sys.executable, "tests/cases/pmt_batchnorm_distributed.py"],
        cwd=Path(__file__).parents[2],
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_padding_does_not_change_real_predictions_or_statistics():
    model, state = _model(norm="batchnorm")
    images = jr.normal(jr.PRNGKey(70), (3, 3, 16, 16))
    keys = jr.split(jr.PRNGKey(71), 3)

    @eqx.filter_jit
    def forward(images, keep, keys, state):
        return jax.vmap(
            lambda x, v, k: model(x, state, inference=False, key=k, example_valid=v),
            axis_name="pmt_batch",
            out_axes=(0, None),
        )(images, keep, keys)

    real = forward(images[:2], jnp.ones(2, bool), keys[:2], state)
    padded, padded_state = forward(images, jnp.array([True, True, False]), keys, state)
    for left, right in zip(
        jtu.tree_leaves(real),
        jtu.tree_leaves((jtu.tree_map(lambda x: x[:2], padded), padded_state)),
        strict=True,
    ):
        np.testing.assert_allclose(left, right, rtol=1e-5, atol=2e-6)


def test_decoder_plan_gradients_and_frozen_encoder():
    model, _ = _model()
    plan = pmt_head_finetune(model)
    assert plan.report.trainable_params < plan.report.total_params
    assert all(path.startswith("head.") for path in plan.report.target_paths)
    assert any(
        "lateral" in path and ".norm." in path for path in plan.report.target_paths
    )
    assert any("blocks" in path for path in plan.report.target_paths)
    assert any("queries" in path for path in plan.report.target_paths)
    image = jr.normal(jr.PRNGKey(5), (3, 16, 16))
    before = model.encode(image)

    def loss(trainable):
        candidate = eqx.combine(trainable, plan.frozen)
        prediction = candidate(image, key=jr.PRNGKey(6)).final
        return jnp.sum(prediction.class_logits**2) + jnp.sum(prediction.mask_logits**2)

    value, gradient = eqx.filter_value_and_grad(loss)(plan.trainable)
    assert bool(jnp.isfinite(value))
    assert gradient.head.queries is not None
    assert gradient.head.lateral[0].norm.weight is not None
    updates = jtu.tree_map(lambda g: -1e-4 * g if eqx.is_array(g) else None, gradient)
    changed = eqx.combine(eqx.apply_updates(plan.trainable, updates), plan.frozen)
    assert not np.array_equal(changed.head.queries, model.head.queries)
    for old, new in zip(
        jtu.tree_leaves(model.backbone), jtu.tree_leaves(changed.backbone)
    ):
        if eqx.is_array(old):
            np.testing.assert_array_equal(old, new)
    after = changed.encode(image)
    for old, new in zip(before.levels, after.levels, strict=True):
        np.testing.assert_array_equal(old, new)


def test_mask_annealing_and_state_errors():
    model, _ = _model()
    state = anneal_pmt_mask_state(5, (0, 5), (5, 10))
    np.testing.assert_array_equal(state.probabilities, [0, 1])
    np.testing.assert_array_equal(
        state.probabilities,
        anneal_mask_state(5, (0, 5), (5, 10)).probabilities,
    )
    with pytest.raises(ValueError, match="terminal"):
        mask_free_pmt(model, state)
    terminal = anneal_pmt_mask_state(10, (0, 5), (5, 10))
    unmasked = mask_free_pmt(model, terminal)
    assert not unmasked.head.masked_attention
    prediction = unmasked(jnp.ones((3, 16, 16)))
    assert prediction.auxiliary == ()
    assert prediction.final.mask_logits.shape == (2, 4, 4)
    bn_model, _ = _model(norm="batchnorm")
    with pytest.raises(ValueError, match="state"):
        bn_model(jnp.ones((3, 16, 16)), key=jr.PRNGKey(1))
    with pytest.raises(ValueError, match="state"):
        pmt_head_finetune(bn_model)
    with pytest.raises(TypeError, match="state"):
        model(jnp.ones((3, 16, 16)), object(), key=jr.PRNGKey(1))


@pytest.mark.parametrize("norm", ["groupnorm", "batchnorm"])
def test_native_checkpoints_and_exact_base_rejection(tmp_path: Path, norm: str):
    model, state = _model(norm=norm)
    actual_state = state if norm == "batchnorm" else None
    if norm == "batchnorm":
        image = jr.normal(jr.PRNGKey(8), (2, 3, 16, 16))
        _, actual_state = jax.vmap(
            lambda sample: model(sample, state, key=jr.PRNGKey(9), inference=False),
            axis_name="pmt_batch",
            out_axes=(0, None),
        )(image)
    saved_mask_state = anneal_pmt_mask_state(5, (0, 5), (5, 10))
    full = save_pmt_checkpoint(
        tmp_path / "full", model, state=actual_state, mask_state=saved_mask_state
    )
    decoder = save_pmt_decoder(
        tmp_path / "decoder", model, state=actual_state, mask_state=saved_mask_state
    )
    random_template, random_state = _model(seed=99, norm=norm)
    restored, restored_state, mask_state = load_pmt_checkpoint(
        full, random_template, state=random_state if norm == "batchnorm" else None
    )
    assert restored.backbone_digest == model.backbone_digest
    np.testing.assert_array_equal(mask_state.probabilities, [0, 1])
    assert int(mask_state.step) == 5
    image = jr.normal(jr.PRNGKey(2), (3, 16, 16))
    original_output = model(image, actual_state, key=jr.PRNGKey(3))
    new_output = restored(image, restored_state, key=jr.PRNGKey(3))
    np.testing.assert_array_equal(
        original_output[0].final.mask_logits, new_output[0].final.mask_logits
    )
    cached = model.encode(image)
    restored_cached = restored.decode(cached, restored_state, key=jr.PRNGKey(3))
    np.testing.assert_array_equal(
        original_output[0].final.mask_logits,
        restored_cached[0].final.mask_logits,
    )
    matching_template, matching_state = _model(norm=norm)
    restored_decoder, decoder_state, decoded_mask_state = load_pmt_decoder(
        decoder,
        matching_template,
        state=matching_state if norm == "batchnorm" else None,
    )
    np.testing.assert_array_equal(decoded_mask_state.probabilities, [0, 1])
    assert int(decoded_mask_state.step) == 5
    decoded = restored_decoder(image, decoder_state, key=jr.PRNGKey(3))
    np.testing.assert_array_equal(
        original_output[0].final.mask_logits, decoded[0].final.mask_logits
    )
    with pytest.raises(ValueError, match="base identity"):
        load_pmt_decoder(
            decoder,
            random_template,
            state=random_state if norm == "batchnorm" else None,
        )
    wrong_norm, wrong_state = _model(
        norm="batchnorm" if norm == "groupnorm" else "groupnorm"
    )
    with pytest.raises(ValueError):
        load_pmt_decoder(
            decoder,
            wrong_norm,
            state=wrong_state if wrong_norm.is_stateful() else None,
        )
    wrong_ontology, ontology_state = eqx.nn.make_with_state(PMT)(
        matching_template.backbone,
        3,
        key=jr.PRNGKey(1),
        config=matching_template.head.config,
        backbone_id="tiny-base",
        class_ontology=("a", "b", "c"),
    )
    with pytest.raises(ValueError, match="configuration"):
        load_pmt_decoder(
            decoder,
            wrong_ontology,
            state=ontology_state if norm == "batchnorm" else None,
        )


def test_native_checkpoints_accept_str_paths(tmp_path: Path):
    model, _ = _model()
    full = save_pmt_checkpoint(str(tmp_path / "full"), model)
    decoder = save_pmt_decoder(str(tmp_path / "decoder"), model)

    template, _ = _model(seed=99)
    restored, _, _ = load_pmt_checkpoint(str(full), template)
    restored_decoder, _, _ = load_pmt_decoder(str(decoder), _model()[0])

    assert full == tmp_path / "full.tar.lz4"
    assert decoder == tmp_path / "decoder.tar.lz4"
    assert restored.backbone_digest == model.backbone_digest
    np.testing.assert_array_equal(restored.head.queries, model.head.queries)
    assert restored_decoder.backbone_digest == model.backbone_digest


class _StoredFreqs(eqx.Module):
    """``VisionRoPE`` as encoders before Equimo 2.8 held it."""

    freqs: jax.Array


_POSITIONS_BEFORE_COMPUTED_ROPE = (
    ("global.type", "LearnedPosEmbed"),
    ("local.type", "CompositeVisionRoPE"),
    ("global.embed_size", "2"),
    ("global.antialias", "False"),
    ("local.strategy", "period"),
    ("local.normalize_coords", "separate"),
    ("local.shift_coords", "None"),
    ("local.jitter_coords", "None"),
    ("local.rescale_coords", "None"),
    ("local.dtype", "float32"),
)


@pytest.mark.parametrize("kind", ["full", "decoder"])
def test_artifacts_bound_to_encoder_with_stored_rope_frequencies_load(
    tmp_path: Path, monkeypatch, kind: str
):
    model, _ = _model()
    old_backbone = eqx.tree_at(
        lambda backbone: backbone.local_pos_embed.patch_rope,
        model.backbone,
        _StoredFreqs(model.backbone.local_pos_embed.patch_rope.freqs),
    )
    # Equimo before 2.8 stored the frequencies and recorded this positional
    # configuration, which the stored layout cannot compute.
    with monkeypatch.context() as patch:
        patch.setattr(
            pmt_checkpoint,
            "_base_digest",
            lambda _: encoder_array_digest(old_backbone),
        )
        patch.setattr(
            VisionTransformer,
            "_feature_position_configuration",
            lambda _: _POSITIONS_BEFORE_COMPUTED_ROPE,
        )
        if kind == "full":
            old_model = eqx.tree_at(lambda pmt: pmt.backbone, model, old_backbone)
            path = save_pmt_checkpoint(tmp_path / kind, old_model)
        else:
            path = save_pmt_decoder(tmp_path / kind, model)

    if kind == "full":
        template, _ = _model(seed=99)
        restored, _, _ = load_pmt_checkpoint(path, template)
        assert restored.backbone_digest == model.backbone_digest
    else:
        template, _ = eqx.nn.make_with_state(PMT)(
            model.backbone,
            3,
            key=jr.PRNGKey(5),
            config=model.head.config,
            backbone_id="tiny-base",
        )
        restored, _, _ = load_pmt_decoder(path, template)

    np.testing.assert_array_equal(restored.head.queries, model.head.queries)


def test_batchnorm_collective_axes_are_bound_to_checkpoints(tmp_path: Path):
    synchronized = {"axis_name": ("pmt_batch", "devices")}
    model, state = _model(norm="batchnorm", norm_kwargs=synchronized)
    path = save_pmt_checkpoint(tmp_path / "model", model, state=state)
    template, template_state = _model(norm="batchnorm", norm_kwargs=synchronized)
    load_pmt_checkpoint(path, template, state=template_state)
    default, default_state = _model(norm="batchnorm")
    with pytest.raises(ValueError, match="configuration"):
        load_pmt_checkpoint(path, default, state=default_state)


def test_low_precision_and_direct_state_round_trip():
    model, state = _model()
    model = jtu.tree_map(
        lambda leaf: leaf.astype(jnp.bfloat16) if eqx.is_inexact_array(leaf) else leaf,
        model,
    )
    image = jnp.ones((3, 16, 16), dtype=jnp.bfloat16)
    direct = model(image, key=jr.PRNGKey(2))
    paired, returned = model(image, state, key=jr.PRNGKey(2))
    assert direct.final.mask_logits.dtype == jnp.bfloat16
    assert bool(jnp.all(jnp.isfinite(direct.final.mask_logits)))
    np.testing.assert_array_equal(direct.final.mask_logits, paired.final.mask_logits)
    assert returned is state
    with pytest.raises(ValueError, match="length"):
        model(image, key=jr.PRNGKey(2), mask_state=PMTMaskState(jnp.ones((1,))))
