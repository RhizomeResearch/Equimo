import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import meristax.audio.models as am
import meristax.finetune as mxft
from meristax.registry import get_model_cls
from support.hub import use_manifest
from support.init_stats import assert_normal

KEY = jr.PRNGKey(0)
NUM_CLASSES = 10
SPEC = jr.normal(KEY, (64, 32))


def _small_ast(**kwargs):
    cfg = {
        "input_fdim": 32,
        "input_tdim": 64,
        "dim": 32,
        "patch_size": 16,
        "fstride": 16,
        "tstride": 16,
        "num_heads": 4,
        "depths": [1],
        "num_classes": NUM_CLASSES,
        "key": KEY,
    }
    cfg.update(kwargs)
    return am.AudioSpectrogramTransformer(**cfg)


# Models are immutable PyTrees; eager calls with the same shapes reuse compiled
# operations.
@pytest.fixture(scope="module")
def model():
    return _small_ast()


def test_ast_forward_is_finite_and_vmaps_over_a_batch(model):
    batch = jr.normal(KEY, (3, 64, 32))

    y = model(SPEC, key=KEY, inference=True)
    batched = jax.vmap(lambda x: model(x, key=KEY, inference=True))(batch)

    assert y.shape == (NUM_CLASSES,)
    assert jnp.all(jnp.isfinite(y))
    assert batched.shape == (3, NUM_CLASSES)
    assert jnp.all(jnp.isfinite(batched))
    assert jnp.allclose(
        batched[0], model(batch[0], key=KEY, inference=True), rtol=1e-5, atol=1e-5
    )


def test_ast_cls_patch_mean_global_pool():
    model = _small_ast(global_pool="cls_patch_mean", head_norm_layer="layernorm")
    y = model(SPEC, key=KEY, inference=True)

    assert model.head.in_features == 64
    assert y.shape == (NUM_CLASSES,)
    assert jnp.all(jnp.isfinite(y))


def test_ast_factory_forward_with_overrides():
    model = am.ast_tiny_patch16_224(
        input_fdim=32,
        input_tdim=64,
        dim=32,
        fstride=16,
        tstride=16,
        num_heads=4,
        depths=[1],
        num_classes=NUM_CLASSES,
        key=KEY,
    )
    y = model(SPEC, key=KEY, inference=True)

    assert y.shape == (NUM_CLASSES,)
    assert jnp.all(jnp.isfinite(y))


def test_ast_features_and_aux_shapes(model):
    features = model.features(SPEC, key=KEY, inference=True)
    aux = model.forward_features(SPEC, key=KEY, inference=True)

    assert model.grid_size == (2, 4)
    assert model.num_patches == 8
    assert features.shape == (10, 32)
    assert aux["x_norm_cls_token"].shape == (32,)
    assert aux["x_norm_dist_token"].shape == (32,)
    assert aux["x_norm_patchtokens"].shape == (8, 32)
    assert aux["x_prenorm"].shape == (10, 32)
    assert jnp.all(jnp.isfinite(features))


def test_ast_embed_tokens_are_the_sequence_its_blocks_consume():
    model = _small_ast(depths=[0])

    # Reference AST concatenates the class, distillation and patch tokens,
    # then adds the position table (YuanGongND/ast src/models/ast_models.py
    # lines 175-180 at 31088be).
    expected = (
        jnp.concatenate([model.cls_token, model.dist_token, model.patch_embed(SPEC)])
        + model.pos_embed
    )

    assert jnp.allclose(model.embed_tokens(SPEC, inference=True), expected)
    assert jnp.allclose(model.features(SPEC, inference=True), expected)


def test_ast_intermediate_features():
    model = _small_ast(depths=[2])

    intermediates = model.intermediate_features(
        SPEC,
        key=KEY,
        inference=True,
        n_last_blocks=2,
    )

    assert len(intermediates) == 2
    assert intermediates[-1].shape == (10, 32)
    assert jnp.all(jnp.isfinite(intermediates[-1]))


def test_ast_intermediate_features_apply_the_final_norm_on_request():
    model = _small_ast(depths=[2])
    spec = mxft.FeatureSpec(
        "intermediate_features",
        "BNC",
        "all",
        None,
        layer_aggregation={"method": "separate"},
        endpoint_options={"indices": (0, 1), "apply_norm": True},
    )

    raw = model.intermediate_features(SPEC, inference=True, indices=(0, 1))
    normed = model.intermediate_features(
        SPEC, inference=True, indices=(0, 1), apply_norm=True
    )
    from_spec = mxft.extract_features(model, SPEC, feature_spec=spec)
    final = model.forward_features(SPEC, inference=True)

    # As ViT's apply_norm, every output goes through the final norm, so the
    # last one holds forward_features' normalized class, distillation and
    # patch tokens.
    for raw_output, normed_output, spec_output in zip(
        raw, normed, from_spec, strict=True
    ):
        assert jnp.allclose(normed_output, jax.vmap(model.norm)(raw_output))
        assert jnp.allclose(spec_output, normed_output)
    np.testing.assert_allclose(normed[-1][0], final["x_norm_cls_token"], atol=1e-6)
    np.testing.assert_allclose(normed[-1][1], final["x_norm_dist_token"], atol=1e-6)
    np.testing.assert_allclose(normed[-1][2:], final["x_norm_patchtokens"], atol=1e-6)


_EXACT_GELU_PROBE = jnp.linspace(-4.0, 4.0, 33)


def _exact_gelu(x):
    return 0.5 * x * (1.0 + jax.scipy.special.erf(x / jnp.sqrt(2.0)))


@pytest.mark.parametrize(
    ("factory", "block_eps", "head_norm_eps"),
    [
        # Reference AST: timm DeiT blocks (LayerNorm eps 1e-6) and an mlp_head
        # LayerNorm with PyTorch's default eps 1e-5.
        ("ast_tiny_patch16_224", 1e-6, 1e-5),
        ("ast_small_patch16_224", 1e-6, 1e-5),
        ("ast_base_patch16_224", 1e-6, 1e-5),
        ("ast_base_patch16_384", 1e-6, 1e-5),
        # Hugging Face AST checkpoints: layer_norm_eps 1e-12 everywhere.
        ("ast_base_patch16_audioset_10_10_0_4593", 1e-12, 1e-12),
        ("ast_base_patch16_speechcommands_v2_10_10_0_9812", 1e-12, 1e-12),
    ],
)
def test_ast_factories_use_exact_gelu_and_reference_norms(
    factory, block_eps, head_norm_eps
):
    model = getattr(am, factory)(
        input_fdim=32,
        input_tdim=64,
        dim=32,
        fstride=16,
        tstride=16,
        num_heads=4,
        depths=[1],
        num_classes=NUM_CLASSES,
        key=KEY,
    )
    block = model.blocks[0].blocks[0]

    assert jnp.allclose(
        block.mlp.act_layer(_EXACT_GELU_PROBE),
        _exact_gelu(_EXACT_GELU_PROBE),
        rtol=0.0,
        atol=1e-6,
    )
    assert block.prenorm.eps == block_eps
    assert block.norm.eps == block_eps
    assert model.norm.eps == block_eps
    assert isinstance(model.head_norm, eqx.nn.LayerNorm)
    assert model.head_norm.shape == (32,)
    assert model.head_norm.eps == head_norm_eps


def test_ast_head_norm_eps_defaults_to_eps():
    shared = _small_ast(head_norm_layer="layernorm", eps=1e-6)
    separate = _small_ast(head_norm_layer="layernorm", eps=1e-6, head_norm_eps=1e-3)

    assert shared.head_norm.eps == 1e-6
    assert separate.norm.eps == 1e-6
    assert separate.head_norm.eps == 1e-3


def test_ast_random_init_matches_reference():
    # ast_models.py line 113 draws the position table, and timm 0.4.5 (the
    # pinned dependency) the class and distillation tokens at
    # vision_transformer.py lines 334 and 394, all from trunc_normal_(std=.02).
    model = _small_ast(dim=256, num_heads=4)

    for leaf in (model.pos_embed, model.cls_token, model.dist_token):
        assert_normal(leaf, 0.02)


def test_ast_weight_init_matches_reference():
    # timm 0.4.5 vision_transformer.py lines 335-341 draw the DeiT blocks'
    # linears from trunc_normal_(std=.02) with zero biases; AST builds its
    # patch convolution and head as new PyTorch layers (ast_models.py lines 84
    # and 73), which keep uniform(+-1/sqrt(fan_in)).
    model = _small_ast(dim=256, num_heads=4)
    (block,) = model.blocks[0].blocks

    for linear in (block.attn.qkv, block.attn.proj, block.mlp.fc1, block.mlp.fc2):
        # The bounds are absolute, 100 stds out, so the draw is a normal.
        assert_normal(linear.weight, 0.02)
        np.testing.assert_array_equal(linear.bias, 0.0)
    for layer, fan_in in ((model.head, 256), (model.patch_embed.proj, 16 * 16)):
        bound = fan_in**-0.5
        for leaf in (layer.weight, layer.bias):
            values = np.asarray(leaf, dtype=np.float64).ravel()
            assert np.abs(values).max() <= bound
            assert np.abs(values).max() > 0.5 * bound


def test_ast_unsupported_pretrained_variant_raises(monkeypatch):
    published = (
        "ast_base_patch16_audioset_10_10_0_4593",
        "ast_base_patch16_speechcommands_v2_10_10_0_9812",
    )
    use_manifest(monkeypatch, {name: {} for name in published})
    with pytest.raises(
        ValueError, match=f"Supported AST pretrained variants: {', '.join(published)}"
    ):
        am.ast_base_patch16_224(pretrained=True)


def test_audio_ast_registered_by_modality():
    assert get_model_cls("ast", modality="audio") is am.AudioSpectrogramTransformer


def test_ast_wrong_input_size_raises(model):
    with pytest.raises(AssertionError, match="time dimension"):
        model(jnp.ones((65, 32)), key=KEY, inference=True)

    with pytest.raises(AssertionError, match="frequency dimension"):
        model(jnp.ones((64, 33)), key=KEY, inference=True)
