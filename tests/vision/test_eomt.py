"""Native EoMT and semantic/panoptic prediction contracts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import numpy as np
import pytest

from meristax.finetune import FeatureSpec, extract_features
from meristax.finetune.vision import eomt_full_finetune
from meristax.serialization import load_weights, save_model
from meristax.vision import segmentation
from meristax.vision.models import EoMT, VisionTransformer, vit5_small
from meristax.vision.models.eomt import (
    EoMTMaskState,
    ScaleBlock,
    anneal_mask_state,
    mask_free_eomt,
)
from meristax.vision.segmentation import panoptic_predictions, semantic_scores

REFERENCE = Path(__file__).parents[1] / "data" / "eomt_tiny_reference.npz"
PROVENANCE = REFERENCE.with_suffix(".json")


def _tiny_model(*, masked_attention: bool = True) -> EoMT:
    backbone = VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=8,
        patch_size=8,
        num_heads=2,
        depths=[2],
        reg_tokens=1,
        num_classes=0,
        dynamic_img_size=True,
        global_pos_embed_reg=True,
        eps=1e-6,
        act_layer="exactgelu",
        key=jr.PRNGKey(0),
    )
    return EoMT(
        backbone,
        3,
        num_queries=2,
        num_blocks=1,
        key=jr.PRNGKey(1),
        masked_attention=masked_attention,
    )


def _torch_name(path: str) -> str:
    if path == "queries":
        return "q.weight"
    if path == "backbone.cls_token":
        return "encoder.backbone.cls_token"
    if path == "backbone.reg_tokens":
        return "encoder.backbone.reg_token"
    if path == "backbone.global_pos_embed.weight":
        return "encoder.backbone.pos_embed"
    if path.startswith("backbone.blocks[0].blocks["):
        return (
            re.sub(
                r"backbone.blocks\[0\].blocks\[(\d+)\]",
                r"encoder.backbone.blocks.\1",
                path,
            )
            .replace(".prenorm.", ".norm1.")
            .replace(".norm.", ".norm2.")
        )
    if path.startswith("backbone."):
        return "encoder." + path
    if path.startswith("mask_head.layers["):
        return re.sub(
            r"mask_head.layers\[(\d+)\]",
            lambda match: "mask_head." + str(int(match.group(1)) * 2),
            path,
        )
    if path.startswith("upscale["):
        return re.sub(r"upscale\[(\d+)\]", r"upscale.\1", path)
    return path


def _load_reference_model(fixture) -> EoMT:
    consumed = set()

    def copy_author_tensor(path, leaf):
        if not eqx.is_array(leaf):
            return leaf
        own_name = jtu.keystr(path).lstrip(".")
        author_name = "state." + _torch_name(own_name)
        tensor = np.asarray(fixture[author_name])
        consumed.add(author_name)
        if own_name.endswith(".conv1.weight"):
            # PyTorch transposed convolution stores input/output channels and
            # spatial kernel orientation opposite to Equinox's convention.
            tensor = tensor.swapaxes(0, 1)[:, :, ::-1, ::-1]
        if tensor.shape != leaf.shape:
            assert tensor.size == leaf.size
            tensor = tensor.reshape(leaf.shape)
        return jnp.asarray(tensor, dtype=leaf.dtype)

    model = jtu.tree_map_with_path(copy_author_tensor, _tiny_model())
    author_params = {name for name in fixture.files if name.startswith("state.")} - {
        "state.attn_mask_probs",
        "state.encoder.pixel_mean",
        "state.encoder.pixel_std",
    }
    assert consumed == author_params
    return model


def test_pinned_author_query_outputs_and_attention_mask():
    provenance = json.loads(PROVENANCE.read_text())
    assert provenance["author_revision"] == "7bd19ddd621c5c6adedcd260458a34783cd4a45f"
    with np.load(REFERENCE) as fixture:
        model = _load_reference_model(fixture)
        spatial = jnp.asarray(fixture["upscale_probe.input"])
        np.testing.assert_allclose(
            model.upscale[0].conv1(spatial),
            fixture["upscale_probe.conv1"],
            rtol=2e-5,
            atol=2e-5,
        )
        np.testing.assert_allclose(
            model.upscale[0](spatial),
            fixture["upscale_probe.output"],
            rtol=2e-5,
            atol=2e-5,
        )
        image = jnp.asarray(fixture["image"])
        image = (image - jnp.asarray([0.485, 0.456, 0.406])[:, None, None]) / (
            jnp.asarray([0.229, 0.224, 0.225])[:, None, None]
        )

        attention = model._attention_mask(
            jnp.asarray(fixture["masked.mask.0"]),
            height=2,
            width=2,
            probability=jnp.asarray(1.0),
            key=jr.PRNGKey(7),
        )
        np.testing.assert_array_equal(attention, fixture["masked.attention.0"])

        for mode, candidate in (
            ("masked", model),
            ("unmasked", mask_free_eomt(model, EoMTMaskState(jnp.zeros(1)))),
        ):
            output = candidate(image, key=jr.PRNGKey(7), inference=True)
            predictions = (*output.auxiliary, output.final)
            trace = candidate.token_trace(image, key=jr.PRNGKey(7), inference=True)
            assert len(predictions) == (2 if mode == "masked" else 1)
            assert len(trace) == len(predictions)
            for index, prediction in enumerate(predictions):
                np.testing.assert_allclose(
                    trace[index],
                    fixture[f"{mode}.tokens.{index}"],
                    rtol=2e-5,
                    atol=2e-5,
                )
                np.testing.assert_allclose(
                    prediction.class_logits,
                    fixture[f"{mode}.class.{index}"],
                    rtol=2e-5,
                    atol=2e-5,
                )
                np.testing.assert_allclose(
                    prediction.mask_logits,
                    fixture[f"{mode}.mask.{index}"],
                    rtol=2e-5,
                    atol=2e-5,
                )


def test_scale_block_matches_its_transposed_convolution():
    def convolution_reference(block: ScaleBlock, x: jax.Array) -> jax.Array:
        return block.norm(block.conv2(jax.nn.gelu(block.conv1(x), approximate=False)))

    block = ScaleBlock(16, key=jr.PRNGKey(5))
    images = jr.normal(jr.PRNGKey(6), (2, 16, 3, 5))
    cotangent = jr.normal(jr.PRNGKey(7), (2, 16, 6, 10))

    def loss(forward, candidate):
        outputs = jax.vmap(lambda x: forward(candidate, x))(images)
        return jnp.sum(outputs * cotangent)

    np.testing.assert_allclose(
        jax.vmap(block)(images),
        jax.vmap(lambda x: convolution_reference(block, x))(images),
        rtol=1e-5,
        atol=1e-5,
    )
    actual = eqx.filter_grad(lambda b: loss(ScaleBlock.__call__, b))(block)
    expected = eqx.filter_grad(lambda b: loss(convolution_reference, b))(block)
    for gradient, reference in zip(
        jtu.tree_leaves(actual), jtu.tree_leaves(expected), strict=True
    ):
        np.testing.assert_allclose(gradient, reference, rtol=1e-5, atol=1e-5)

    # Only the depthwise convolution remains; a lowered transposed convolution
    # has a slow cuDNN bfloat16 weight gradient at training batch sizes.
    lowered = jax.jit(lambda b, x: b(x)).lower(block, images[0]).as_text()
    assert lowered.count("stablehlo.convolution") == 1

    low_precision = jtu.tree_map(
        lambda leaf: leaf.astype(jnp.bfloat16) if eqx.is_inexact_array(leaf) else leaf,
        block,
    )
    output = low_precision(images[0].astype(jnp.bfloat16))
    assert output.dtype == jnp.bfloat16
    np.testing.assert_allclose(
        output.astype(jnp.float32), block(images[0]), rtol=0, atol=5e-2
    )

    with jax.enable_x64(True):
        double_precision = jtu.tree_map(
            lambda leaf: (
                leaf.astype(jnp.float64) if eqx.is_inexact_array(leaf) else leaf
            ),
            block,
        )
        image = images[0].astype(jnp.float64)
        output = double_precision(image)
        assert output.dtype == jnp.float64
        np.testing.assert_allclose(
            output,
            convolution_reference(double_precision, image),
            rtol=1e-12,
            atol=1e-12,
        )


def _assert_uniform(leaf, bound):
    """Check a draw against uniform(-bound, bound) within six standard errors."""
    values = np.asarray(leaf, dtype=np.float64).ravel()
    assert np.abs(values).max() <= bound
    assert np.abs(values).max() > 0.95 * bound
    assert abs(values.std() / (bound / np.sqrt(3)) - 1) < 6 / np.sqrt(2 * values.size)


def test_random_heads_draw_the_reference_pytorch_defaults():
    # The reference builds its queries as nn.Embedding, normal(0, 1), and the
    # class head, mask MLP and ScaleBlocks with PyTorch defaults, never
    # reinitializing them (tue-mps/eomt models/eomt.py:35-53 and
    # models/scale_block.py:15-30 at 7bd19dd): weight and bias draw
    # uniform(+-1/sqrt(fan_in)), with a transposed convolution's fan_in taken
    # from weight.size(1) * kernel area.
    dim = 256
    backbone = VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=dim,
        patch_size=16,
        num_heads=4,
        depths=[1],
        num_classes=0,
        dynamic_img_size=True,
        key=jr.PRNGKey(0),
    )
    model = EoMT(backbone, 3, num_blocks=1, key=jr.PRNGKey(1))
    # log2(16) - 2 ScaleBlocks (models/eomt.py:47-53).
    assert len(model.upscale) == 2
    uniform = {
        dim: (
            model.class_head.weight,
            *(
                leaf
                for layer in model.mask_head.layers
                for leaf in (layer.weight, layer.bias)
            ),
        ),
        dim * 2 * 2: tuple(
            leaf
            for block in model.upscale
            for leaf in (block.conv1.weight, block.conv1.bias)
        ),
        3 * 3: tuple(block.conv2.weight for block in model.upscale),
    }
    for fan_in, leaves in uniform.items():
        for leaf in leaves:
            _assert_uniform(leaf, fan_in**-0.5)
    # Four class biases are too few for a spread check.
    assert 0 < np.abs(model.class_head.bias).max() <= dim**-0.5
    assert all(block.conv2.bias is None for block in model.upscale)

    queries = np.asarray(model.queries, dtype=np.float64)
    assert queries.shape == (100, dim)
    assert abs(queries.mean()) < 6 / np.sqrt(queries.size)
    assert abs(queries.std() - 1) < 6 / np.sqrt(2 * queries.size)
    for block in model.upscale:
        np.testing.assert_array_equal(block.norm.weight, 1.0)
        np.testing.assert_array_equal(block.norm.bias, 0.0)


def test_default_query_insertion_and_rectangular_geometry():
    model = _tiny_model()
    image = jr.normal(jr.PRNGKey(3), (3, 16, 24))
    output = model(image, key=jr.PRNGKey(4))
    assert output.final.class_logits.shape == (2, 4)
    assert output.final.mask_logits.shape == (2, 4, 6)
    assert len(output.auxiliary) == 1
    joint = model.joint_features(image, key=jr.PRNGKey(4))
    assert joint.shape == (2 + 2 + 6, 8)
    np.testing.assert_array_equal(model.features(image, key=jr.PRNGKey(4)), joint)

    compiled = jax.jit(lambda x: model(x, key=jr.PRNGKey(4)).final.mask_logits)(image)
    np.testing.assert_allclose(compiled, output.final.mask_logits, atol=1e-6)


def test_rotary_queries_and_rectangular_patches():
    backbone = VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=8,
        patch_size=16,
        num_heads=2,
        depths=[2, 2],
        reg_tokens=2,
        num_classes=0,
        dynamic_img_size=True,
        use_global_pos_embed=False,
        use_local_pos_embed=True,
        local_pos_embed_config_patch={
            "strategy": "period",
            "base": 100.0,
            "normalize_coords": "separate",
            "rescale_coords": 2.0,
            "dtype": jnp.float32,
            "periods_dtype": jnp.float32,
        },
        key=jr.PRNGKey(30),
    )
    model = EoMT(backbone, 3, num_queries=3, num_blocks=2, key=jr.PRNGKey(31))
    image = jr.normal(jr.PRNGKey(32), (3, 32, 48))
    tokens, height, width, rotary = backbone.prepare_tokens(
        image, key=jr.PRNGKey(33), inference=True
    )
    assert (height, width) == (2, 3)
    assert tokens.shape == (1 + 2 + 6, 8)
    assert rotary is not None
    assert rotary.cos.shape[0] == tokens.shape[0]
    output = model(image, key=jr.PRNGKey(34))
    assert output.final.mask_logits.shape == (3, 8, 12)
    assert len(output.auxiliary) == 2
    assert bool(jnp.all(jnp.isfinite(output.final.mask_logits)))


def test_rejects_unsupported_query_configuration():
    backbone = _tiny_model().backbone
    with pytest.raises(ValueError, match="between 1 and backbone depth"):
        EoMT(backbone, 3, num_blocks=3, key=jr.PRNGKey(4))
    with pytest.raises(ValueError, match="positive"):
        EoMT(backbone, 3, num_queries=0, key=jr.PRNGKey(4))
    with pytest.raises(ValueError, match="dynamic image-size"):
        EoMT(
            VisionTransformer(
                img_size=16,
                in_channels=3,
                dim=8,
                patch_size=8,
                num_heads=2,
                depths=[2],
                key=jr.PRNGKey(4),
            ),
            3,
            num_blocks=1,
            key=jr.PRNGKey(5),
        )
    with pytest.raises(ValueError, match="feature-only"):
        EoMT(
            VisionTransformer(
                img_size=16,
                in_channels=3,
                dim=8,
                patch_size=8,
                num_heads=2,
                depths=[2],
                num_classes=3,
                dynamic_img_size=True,
                key=jr.PRNGKey(4),
            ),
            3,
            num_blocks=1,
            key=jr.PRNGKey(5),
        )
    with pytest.raises(ValueError, match="explicit PRNG key"):
        _tiny_model()(jnp.zeros((3, 16, 16)))


@pytest.mark.parametrize("inference", [True, False])
def test_registers_after_the_patches_only_permute_the_reference_layout(inference):
    # The reference reads patches from ``num_q + num_prefix_tokens`` to the end
    # (tue-mps/eomt models/eomt.py:60, :138 at 7bd19dd). Attention is
    # permutation-equivariant once rotary rows move with their tokens, so ViT-5
    # registers after the patches must give the predictions of the same weights
    # with the registers first, which is the reference layout.
    def model(after_patches: bool) -> EoMT:
        # ViT-5's 1e-4 layer scale and std-0.02 weights hide any mask (outputs
        # move by ~1e-7), so unit layer scales and fan-in weights let a wrong
        # query mask change the predictions.
        backbone = vit5_small(
            img_size=16,
            patch_size=8,
            dim=8,
            num_heads=2,
            depths=[2],
            num_classes=0,
            dynamic_img_size=True,
            reg_tokens_after_patches=after_patches,
            init_values=1.0,
            weight_init="jax",
            key=jr.PRNGKey(60),
        )
        return EoMT(backbone, 3, num_queries=3, num_blocks=2, key=jr.PRNGKey(61))

    suffix, prefix = model(True), model(False)
    assert (suffix.num_prefix_tokens, suffix.num_suffix_tokens) == (1, 4)
    assert (prefix.num_prefix_tokens, prefix.num_suffix_tokens) == (5, 0)
    image = jr.normal(jr.PRNGKey(62), (3, 16, 24))
    # Block one keeps every mask; block two takes the annealing path.
    call = {
        "key": jr.PRNGKey(63),
        "inference": inference,
        "mask_state": EoMTMaskState(jnp.array([1.0, 0.5])),
    }

    output = suffix(image, **call)
    expected = prefix(image, **call)
    unmasked = suffix(image, **{**call, "mask_state": EoMTMaskState(jnp.zeros(2))})
    assert jnp.abs(output.final.mask_logits - unmasked.final.mask_logits).max() > 1e-2
    assert len(output.auxiliary) == 2
    for actual, reference in zip(
        (*output.auxiliary, output.final),
        (*expected.auxiliary, expected.final),
        strict=True,
    ):
        assert actual.mask_logits.shape == (3, 4, 6)
        np.testing.assert_allclose(
            actual.mask_logits, reference.mask_logits, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            actual.class_logits, reference.class_logits, rtol=1e-5, atol=1e-5
        )

    # Queries, class token, 2 x 3 patches, registers.
    tokens = suffix.features(image, **call)
    joint = prefix.features(image, **call)
    upstream = jnp.concatenate([joint[:4], joint[8:], joint[4:8]])
    np.testing.assert_allclose(tokens, upstream, rtol=1e-5, atol=1e-5)
    # Fine-tuning readouts run keyless, so they read the mask-free model.
    mask_free = mask_free_eomt(suffix, EoMTMaskState(jnp.zeros(2)))
    patches = extract_features(
        mask_free,
        image,
        pool=None,
        feature_spec=FeatureSpec("features", "BNC", "patches", None),
    )
    np.testing.assert_array_equal(patches, mask_free.features(image)[4:-4])


@pytest.mark.parametrize(
    ("class_token", "auto"),
    [(True, "cls"), (False, "mean_patch")],
    ids=("cls", "no-cls"),
)
def test_feature_pools_read_backbone_tokens_after_the_queries(class_token, auto):
    backbone = VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=8,
        patch_size=8,
        num_heads=2,
        depths=[2],
        class_token=class_token,
        global_pos_embed_cls=class_token,
        reg_tokens=1,
        num_classes=0,
        dynamic_img_size=True,
        key=jr.PRNGKey(40),
    )
    model = EoMT(
        backbone,
        3,
        num_queries=2,
        num_blocks=1,
        key=jr.PRNGKey(41),
        masked_attention=False,
    )
    image = jr.normal(jr.PRNGKey(42), (3, 16, 24))

    # The reference concatenates the queries before the backbone tokens and
    # reads the patches after ``num_q + num_prefix_tokens`` (tue-mps/eomt
    # models/eomt.py:60, :167 at 7bd19dd); EoMT has no image-level readout.
    tokens = model.features(image)
    prefix = 2 if class_token else 1
    assert tokens.shape == (2 + prefix + 6, 8)
    patch_mean = tokens[2 + prefix :].mean(axis=0)
    expected = {"mean_patch": patch_mean}
    if class_token:
        expected["cls"] = tokens[2]
        expected["cls_patch_mean"] = jnp.concatenate([tokens[2], patch_mean])

    for pool, value in expected.items():
        pooled = extract_features(model, image, pool=pool)
        from_spec = extract_features(
            model,
            image,
            pool=pool,
            feature_spec=FeatureSpec("features", "BNC", "all", pool),
        )
        np.testing.assert_allclose(pooled, value, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(from_spec, value, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        extract_features(model, image), expected[auto], rtol=1e-6, atol=1e-6
    )
    patches = extract_features(
        model,
        image,
        pool=None,
        feature_spec=FeatureSpec("features", "BNC", "patches", None),
    )
    np.testing.assert_array_equal(patches, tokens[2 + prefix :])
    if not class_token:
        for pool in ("cls", "cls_patch_mean"):
            with pytest.raises(ValueError, match="CLS prefix token"):
                extract_features(model, image, pool=pool)


def test_mask_schedule_and_terminal_transition():
    early = anneal_mask_state(0, (2,), (12,))
    middle = anneal_mask_state(7, (2,), (12,))
    terminal = anneal_mask_state(12, (2,), (12,))
    np.testing.assert_array_equal(early.probabilities, [1])
    np.testing.assert_allclose(middle.probabilities, [0.5**0.9], rtol=1e-6)
    np.testing.assert_array_equal(terminal.probabilities, [0])
    with pytest.raises(ValueError, match="terminal"):
        mask_free_eomt(_tiny_model(), middle)
    assert not mask_free_eomt(_tiny_model(), terminal).masked_attention
    # Ends whose float32 quotient end / end rounds below one on GPUs must still be exactly zero.
    for end in (600, 624, 648, 5352):
        at_end = anneal_mask_state(end, (0, 0), (end, end))
        np.testing.assert_array_equal(at_end.probabilities, [0, 0])
        assert anneal_mask_state(end - 1, (0,), (end,)).probabilities[0] > 0
    with pytest.raises(ValueError, match="must follow"):
        anneal_mask_state(0, (0,), (0,))


def test_low_precision_logits_and_segmentation_adapters():
    model = jtu.tree_map(
        lambda leaf: leaf.astype(jnp.bfloat16) if eqx.is_inexact_array(leaf) else leaf,
        _tiny_model(masked_attention=False),
    )
    output = model(jnp.zeros((3, 16, 16), dtype=jnp.bfloat16)).final
    assert output.class_logits.dtype == jnp.bfloat16
    assert output.mask_logits.dtype == jnp.bfloat16
    semantic = semantic_scores(output.mask_logits, output.class_logits)
    panoptic = panoptic_predictions(
        output.mask_logits, output.class_logits, stuff_classes=(0,), mask_threshold=0.5
    )
    assert semantic.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(semantic)))
    assert panoptic.class_ids.dtype == jnp.int32


def test_mask_polarity_and_per_query_removal(monkeypatch):
    model = _tiny_model()
    logits = jnp.array(
        [
            [[2.0, -2.0], [2.0, -2.0]],
            [[-2.0, 2.0], [-2.0, 2.0]],
        ]
    )

    def masks():
        return [
            model._attention_mask(
                logits, height=2, width=2, probability=jnp.asarray(p), key=jr.PRNGKey(4)
            )
            for p in (1.0, 0.0)
        ]

    masked, unmasked = masks()
    np.testing.assert_array_equal(masked[:2, 4:], [[1, 0, 1, 0], [0, 1, 0, 1]])
    assert bool(jnp.all(unmasked))
    # Float32 uniform draws span [0, 1 - 2**-23]; zero retention must drop a mask even
    # for a draw of exactly zero, and full retention keep it for the largest draw.
    extremes = jnp.array([0.0, 1 - 2**-23], dtype=jnp.float32)
    monkeypatch.setattr(
        segmentation, "jr", SimpleNamespace(uniform=lambda key, shape: extremes)
    )
    masked, unmasked = masks()
    np.testing.assert_array_equal(masked[:2, 4:], [[1, 0, 1, 0], [0, 1, 0, 1]])
    assert bool(jnp.all(unmasked))


def test_full_encoder_plan_gradients_and_reload(tmp_path):
    terminal_state = anneal_mask_state(12, (2,), (12,))
    model = mask_free_eomt(_tiny_model(), terminal_state)
    plan = eomt_full_finetune(model)
    assert plan.report.trainable_params == plan.report.total_params
    paths = set(plan.report.target_paths)
    assert "queries" in paths
    assert any("patch_embed" in path for path in paths)
    assert any("upscale" in path for path in paths)
    image = jr.normal(jr.PRNGKey(9), (3, 16, 16))

    def loss(candidate):
        output = candidate(image, key=jr.PRNGKey(2), inference=False).final
        return jnp.sum(output.class_logits**2) + jnp.sum(output.mask_logits**2)

    # The plan trains every leaf, so its gradients cover the whole model.
    gradients = eqx.filter_grad(lambda params: loss(plan.combine(params)))(
        plan.trainable
    )
    for gradient in (
        gradients.backbone.patch_embed.proj.weight,
        gradients.backbone.blocks[0].blocks[0].attn.qkv.weight,
        gradients.queries,
        gradients.class_head.weight,
        gradients.mask_head.layers[0].weight,
        gradients.upscale[0].conv1.weight,
    ):
        assert bool(jnp.all(jnp.isfinite(gradient)))
        assert bool(jnp.any(gradient != 0))

    updates = jtu.tree_map(lambda gradient: -1e-4 * gradient, gradients)
    updated = plan.combine(eqx.apply_updates(plan.trainable, updates))
    assert not jnp.array_equal(
        updated.backbone.patch_embed.proj.weight, model.backbone.patch_embed.proj.weight
    )
    assert not jnp.array_equal(updated.queries, model.queries)
    assert not jnp.array_equal(updated.class_head.weight, model.class_head.weight)
    assert not jnp.array_equal(
        updated.upscale[0].conv1.weight, model.upscale[0].conv1.weight
    )

    checkpoint_config = {
        "num_classes": 3,
        "num_queries": 2,
        "num_blocks": 1,
        "masked_attention": False,
        "mask_step": int(terminal_state.step),
        "mask_probabilities": terminal_state.probabilities.tolist(),
    }
    path = save_model(
        tmp_path / "eomt",
        model,
        model_config=checkpoint_config,
        compression=False,
    )
    restored = load_weights(
        mask_free_eomt(_tiny_model(), terminal_state),
        path=path,
        expected_model_config=checkpoint_config,
    )
    np.testing.assert_allclose(
        restored(image, key=jr.PRNGKey(3)).final.mask_logits,
        model(image, key=jr.PRNGKey(3)).final.mask_logits,
        rtol=0,
        atol=0,
    )
