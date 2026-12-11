import hashlib

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from meristax.core.layers import ffn
from meristax.core.layers.ffn import Mlp as CoreMlp
from meristax.core.layers.norm import get_norm as get_core_norm
from meristax.tabular import layers
from meristax.tabular.layers import attention, blocks, decoder, preprocessing, registry
from meristax.tabular.layers.mlp import _call_mlp
from support import bf16_logits
from support.bf16_logits import FIRST_KEY_WEIGHT, IDENTITY, TOKENS, Projection
from support.init_stats import assert_normal, assert_uniform
from support.jaxpr import assert_prng_free_jaxpr
from support.tabpfn import with_signal


def _incontext_reference(model, x, n_train):
    """Full-row projections and per-query KV selection, including test-head reuse."""
    heads, width = model.num_heads, model.head_dim
    q, k, v = (
        jax.vmap(projection)(x).reshape(x.shape[0], heads, width).transpose(1, 0, 2)
        for projection in (model.q_proj, model.k_proj, model.v_proj)
    )
    k, v = k[:, :n_train], v[:, :n_train]
    if model.softmax_scaling is not None:
        q = model.softmax_scaling(q, n_train)
    test_heads = model.num_kv_heads_test or heads
    head_indices = jnp.arange(heads) // (heads // test_heads)
    training_query = jnp.arange(x.shape[0])[None, :, None, None] < n_train
    keys = jnp.where(training_query, k[:, None], k[head_indices, None])
    values = jnp.where(training_query, v[:, None], v[head_indices, None])
    scores = jnp.einsum("hqd,hqkd->hqk", q, keys) / jnp.sqrt(width)
    out = jnp.einsum("hqk,hqkd->hqd", jax.nn.softmax(scores, axis=-1), values)
    return jax.vmap(model.proj)(out.transpose(1, 0, 2).reshape(x.shape[0], -1))


@eqx.filter_jit
def _incontext_parity_outputs(model, x, n_train):
    """Reference and layer outputs, vmapped outputs and gradients in one program."""

    def loss(state, reference):
        m, value = state
        y = _incontext_reference(m, value, n_train) if reference else m(value, n_train)
        return jnp.square(y.astype(jnp.float32)).mean()

    return (
        _incontext_reference(model, x, n_train),
        model(x, n_train),
        jax.vmap(lambda value: model(value, n_train))(jnp.stack((x, x))),
        eqx.filter_grad(loss)((model, x), False),
        eqx.filter_grad(loss)((model, x), True),
    )


@pytest.mark.parametrize("dtype", (jnp.float32, jnp.bfloat16))
@pytest.mark.parametrize(
    "n_train,kv_heads,scaled",
    ((1, None, False), (3, 1, False), (3, 2, True), (5, None, True), (5, 1, True)),
)
def test_incontext_attention_projection_parity(dtype, n_train, kv_heads, scaled):
    scaling = (
        attention.SoftmaxScaling(2, 4, hidden_dim=4, key=jr.PRNGKey(2))
        if scaled
        else None
    )
    model = with_signal(
        attention.InContextAttention(
            8,
            2,
            key=jr.PRNGKey(0),
            num_kv_heads_test=kv_heads,
            softmax_scaling=scaling,
        )
    )
    model = jax.tree.map(
        lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf, model
    )
    x = jr.normal(jr.PRNGKey(1), (5, 8), dtype=dtype)
    tolerance = 0.02 if dtype == jnp.bfloat16 else 1e-5

    expected, actual, batched, actual_grad, expected_grad = _incontext_parity_outputs(
        model, x, n_train
    )

    for output in (model(x, n_train), actual):
        assert output.shape == x.shape
        assert output.dtype == dtype
        assert jnp.allclose(output, expected, atol=tolerance, rtol=tolerance)
    assert jnp.allclose(batched, expected[None], atol=tolerance, rtol=tolerance)
    for actual, expected in zip(
        jax.tree.leaves(actual_grad), jax.tree.leaves(expected_grad), strict=True
    ):
        assert actual.dtype == expected.dtype
        assert jnp.all(jnp.isfinite(actual))
        assert jnp.allclose(actual, expected, atol=tolerance, rtol=tolerance)


def _attention_weight():
    layer = eqx.tree_at(
        lambda m: (m.q_proj, m.k_proj, m.v_proj, m.proj),
        attention.Attention(2, 1, key=jr.PRNGKey(0)),
        (IDENTITY, IDENTITY, Projection(bf16_logits.value), IDENTITY),
    )
    return layer(TOKENS, inference=True)[0, 0], FIRST_KEY_WEIGHT


def _decoder_log_probability():
    layer = eqx.tree_at(
        lambda m: (m.q_proj, m.k_proj),
        decoder.AttentionDecoder(
            2, 2, head_dim=2, num_heads=1, use_softmax_scaling=False, key=jr.PRNGKey(0)
        ),
        (IDENTITY, IDENTITY),
    )
    out = layer(TOKENS, TOKENS[:1], jnp.arange(2), 2, inference=True)
    # TabPFN's decoder returns log(clip(p, 1e-5) + 3e-5).
    return out[0, 0], np.log(FIRST_KEY_WEIGHT + 3e-5)


@pytest.mark.parametrize(
    "readout", [_attention_weight, _decoder_log_probability], ids=["attn", "decoder"]
)
def test_attention_takes_bfloat16_logits_in_float32(readout):
    out, expected = readout()

    assert out.dtype == jnp.bfloat16
    assert jnp.allclose(out.astype(jnp.float32), expected, rtol=0, atol=1e-2)


@pytest.mark.parametrize("heads", [1, 6])
def test_decoder_accumulates_rare_class_probability_before_rounding(heads):
    layer = decoder.AttentionDecoder(
        2,
        heads,
        head_dim=1,
        num_heads=heads,
        use_softmax_scaling=False,
        key=jr.PRNGKey(0),
    )
    layer = eqx.tree_at(lambda m: (m.q_proj, m.k_proj), layer, (IDENTITY, IDENTITY))
    # Each head gives every rare token less than the smallest FP16 subnormal.
    logits = -18.0 - np.arange(heads) % 2
    train = jnp.asarray(
        np.vstack((np.zeros((1, heads)), np.tile(logits, (2048, 1)))), jnp.float16
    )
    labels = jnp.arange(train.shape[0]) > 0
    log_probs = jax.jit(
        lambda x: layer(
            train, x, labels.astype(jnp.int32), train.shape[0], inference=True
        )
    )(jnp.ones((1, heads), jnp.float16))
    mass = 2048 * np.exp(logits)
    expected = np.log(np.mean(mass / (1 + mass)) + 3e-5)
    assert log_probs.dtype == jnp.float16
    np.testing.assert_allclose(log_probs[0, 1], expected, atol=0.005)


@pytest.fixture
def isolated_layer_registries():
    """Undo test registrations in the tabular and shared FFN registries."""
    registries = (registry._LAYER_REGISTRY, ffn._FFN_REGISTRY)
    saved = [dict(entries) for entries in registries]
    yield
    for entries, snapshot in zip(registries, saved, strict=True):
        entries.clear()
        entries.update(snapshot)


def test_default_tabular_layer_registries():
    assert layers.get_attn("attention") is layers.Attention
    assert layers.get_attn("crossattention") is layers.CrossAttention
    assert layers.get_attn("incontextattention") is layers.InContextAttention
    assert layers.get_attn("softmaxscaling") is layers.SoftmaxScaling

    assert layers.get_attn_block("attentionblock") is layers.AttentionBlock
    assert layers.get_attn_block("crossattentionblock") is layers.CrossAttentionBlock
    assert (
        layers.get_attn_block("incontextattentionblock")
        is layers.InContextAttentionBlock
    )
    assert (
        layers.get_attn_block("inducedattentionblock") is layers.InducedAttentionBlock
    )

    assert layers.Mlp is CoreMlp
    assert layers.get_ffn("mlp") is CoreMlp
    assert layers.get_preprocessor("preprocessor") is layers.Preprocessor
    assert layers.get_embedding("labelembedding") is layers.LabelEmbedding
    assert layers.get_decoder("attentiondecoder") is layers.AttentionDecoder

    assert layers.get_layer("attention") is layers.Attention
    assert layers.get_layer("attentionblock") is layers.AttentionBlock
    assert layers.get_layer("featuredistributionencoder") is (
        layers.FeatureDistributionEncoder
    )
    assert layers.get_layer("mlp") is CoreMlp
    assert layers.get_layer(layers.Attention) is layers.Attention
    assert layers.get_layer("tabularrmsnorm") is layers.TabularRMSNorm


def test_tabular_norm_names_leave_the_core_norm_registry_unchanged():
    assert layers.get_layer("tabularrmsnorm") is layers.TabularRMSNorm
    assert layers.get_layer("rmsnorm") is eqx.nn.RMSNorm
    with pytest.raises(ValueError, match="tabularrmsnorm"):
        get_core_norm("tabularrmsnorm")


def test_blocks_build_the_norm_the_tabular_registry_holds(isolated_layer_registries):
    class CustomNorm(layers.TabularRMSNorm):
        pass

    layers.register_layer("tabularrmsnorm", force=True)(CustomNorm)
    layers.register_layer("customnorm")(CustomNorm)

    default = layers.AttentionBlock(8, 2, key=jr.PRNGKey(0))
    named = layers.AttentionBlock(8, 2, norm_layer="customnorm", key=jr.PRNGKey(0))
    assert type(default.norm) is CustomNorm
    assert type(named.norm) is CustomNorm


def test_tabular_register_layer_duplicate_and_force(isolated_layer_registries):
    class CustomTabularLayer(eqx.Module):
        pass

    assert (
        layers.register_layer("custom_tabular_layer")(CustomTabularLayer)
        is CustomTabularLayer
    )
    assert layers.get_layer("custom_tabular_layer") is CustomTabularLayer

    with pytest.raises(ValueError):
        layers.register_layer("custom_tabular_layer")(CustomTabularLayer)

    assert (
        layers.register_layer("custom_tabular_layer", force=True)(CustomTabularLayer)
        is CustomTabularLayer
    )


def test_tabular_family_registration_adds_global_layer_lookup(
    isolated_layer_registries,
):
    class CustomTabularFfn(eqx.Module):
        pass

    assert (
        layers.register_ffn("custom_tabular_ffn")(CustomTabularFfn) is CustomTabularFfn
    )
    assert layers.get_ffn("custom_tabular_ffn") is CustomTabularFfn
    assert layers.get_layer("custom_tabular_ffn") is CustomTabularFfn


@pytest.mark.parametrize(
    ("module", "family", "registry_attr"),
    (
        (attention, "attn", "_ATTN_REGISTRY"),
        (blocks, "attn_block", "_ATTN_BLOCK_REGISTRY"),
        (decoder, "decoder", "_DECODER_REGISTRY"),
        (decoder, "embedding", "_EMBEDDING_REGISTRY"),
        (preprocessing, "preprocessor", "_PREPROCESSOR_REGISTRY"),
    ),
    ids=lambda value: value if isinstance(value, str) else value.__name__,
)
def test_family_registration_collisions_are_atomic(
    monkeypatch, module, family, registry_attr
):
    monkeypatch.setattr(module, registry_attr, {})
    monkeypatch.setattr(registry, "_LAYER_REGISTRY", {})
    register = getattr(module, f"register_{family}")
    get = getattr(module, f"get_{family}")

    class Existing(eqx.Module):
        pass

    class Replacement(eqx.Module):
        pass

    layers.register_layer("Shared")(Existing)
    with pytest.raises(ValueError, match="already registered"):
        register("SHARED")(Replacement)
    assert getattr(module, registry_attr) == {}
    assert layers.get_layer("shared") is Existing

    assert register("SHARED", force=True)(Replacement) is Replacement
    assert get("Shared") is Replacement
    assert layers.get_layer("shared") is Replacement

    layers.register_layer("shared", force=True)(Existing)
    with pytest.raises(ValueError, match="already registered"):
        register("shared")(Existing)
    assert get("shared") is Replacement
    assert layers.get_layer("shared") is Existing


def test_tabular_unknown_layer_raises():
    with pytest.raises(ValueError):
        layers.get_attn("__missing_tabular_attn__")
    with pytest.raises(ValueError):
        layers.get_layer("__missing_tabular_layer__")


def test_old_tabular_layer_names_are_not_exported():
    assert not hasattr(layers, "TabularMlp")
    assert not hasattr(layers, "TabularPreprocessor")
    assert not hasattr(layers, "ClassAttentionDecoder")


@pytest.mark.parametrize(
    "tokens",
    (
        lambda key: (
            blocks.InducedAttentionBlock(
                64, 4, num_inducing_points=256, key=key
            ).inducing_vectors
        ),
        lambda key: (
            blocks.ColumnAggregator(64, 4, 1, num_cls_tokens=256, key=key).cls_tokens
        ),
    ),
    ids=("inducing_vectors", "cls_tokens"),
)
def test_learned_tokens_follow_tabpfn_trunc_normal(tokens):
    # tabpfn 10.3.0 architectures/tabpfn_v3.py lines 1400 and 1607:
    # nn.init.trunc_normal_(std=0.02), whose bounds -2 and 2 are absolute, so
    # the draw is a normal with std 0.02, about 4.6% of it beyond two stds.
    assert_normal(tokens(jr.PRNGKey(0)), 0.02)


@pytest.mark.parametrize(
    "build",
    (
        lambda key: attention.Attention(64, 4, key=key),
        lambda key: attention.CrossAttention(64, 4, key=key),
        lambda key: attention.InContextAttention(64, 4, key=key),
    ),
    ids=("attention", "cross_attention", "in_context_attention"),
)
def test_attention_projections_follow_tabpfn_xavier_and_zero_init(build):
    # tabpfn 10.3.0 architectures/tabpfn_v3.py lines 855-858, 904-907, 964-976:
    # xavier_uniform q, k and v, bound sqrt(6 / (fan_in + fan_out)), and a zero
    # bias-free out-projection.
    model = build(jr.PRNGKey(0))
    for projection in (model.q_proj, model.k_proj, model.v_proj):
        assert projection.bias is None
        assert_uniform(projection.weight, np.sqrt(6 / (64 + 64)))
    assert model.proj.bias is None
    assert not np.any(np.asarray(model.proj.weight))


@pytest.mark.parametrize(
    "build, call",
    (
        (
            lambda key: layers.CrossAttentionBlock(64, 4, key=key),
            lambda block, x: block(x, x[:3], inference=True),
        ),
        (
            lambda key: layers.AttentionBlock(64, 4, key=key),
            lambda block, x: block(x, inference=True),
        ),
        (
            lambda key: layers.InContextAttentionBlock(64, 4, key=key),
            lambda block, x: block(x, n_train=3, inference=True),
        ),
    ),
    ids=("cross_attention", "attention", "in_context_attention"),
)
def test_blocks_start_as_identity_with_tabpfn_mlp_init(build, call):
    # tabpfn_v3.py lines 719-736: linear2 starts at zero and linear1 keeps
    # PyTorch's default U(-1/sqrt(fan_in), 1/sqrt(fan_in)), both bias-free.
    # With the zero out-projections, every residual branch adds nothing.
    block = build(jr.PRNGKey(0))
    assert block.mlp.fc1.bias is None and block.mlp.fc2.bias is None
    assert_uniform(block.mlp.fc1.weight, 1 / np.sqrt(64))
    assert not np.any(np.asarray(block.mlp.fc2.weight))
    x = jr.normal(jr.PRNGKey(1), (5, 64))
    assert jnp.array_equal(call(block, x), x)


def test_softmax_scaling_starts_without_query_modulation():
    # tabpfn_v3.py lines 776-778 zero query_mlp's output layer, so the scale is
    # base_mlp(log n) * (1 + tanh(0)); base_mlp keeps PyTorch's default draw.
    scaling = attention.SoftmaxScaling(4, 16, hidden_dim=64, key=jr.PRNGKey(0))
    assert not np.any(np.asarray(scaling.query_mlp.fc2.weight))
    assert not np.any(np.asarray(scaling.query_mlp.fc2.bias))
    assert_uniform(scaling.base_mlp.fc2.weight, 1 / np.sqrt(64))
    assert_uniform(scaling.base_mlp.fc2.bias, 1 / np.sqrt(64))
    q = jr.normal(jr.PRNGKey(1), (4, 5, 16))
    fc1, fc2 = scaling.base_mlp.fc1, scaling.base_mlp.fc2
    hidden = jax.nn.gelu(fc1.weight[:, 0] * jnp.log(7.0) + fc1.bias, approximate=False)
    base = fc2.weight @ hidden + fc2.bias
    assert jnp.allclose(scaling(q, 7), q * base.reshape(4, 1, 16), atol=1e-6)


@pytest.mark.parametrize("num_classes, dim", ((160, 128), (160, 512), (4, 16)))
def test_label_embedding_rows_follow_tabpfn_orthogonal_init(num_classes, dim):
    # tabpfn_v3.py lines 686-716 (TrainableOrthogonalEmbedding): the first
    # min(num_classes, dim) rows are orthonormal and the rest have unit norm.
    weight = np.asarray(
        layers.LabelEmbedding(num_classes, dim, key=jr.PRNGKey(0)).embedding.weight,
        dtype=np.float64,
    )
    rank = min(num_classes, dim)
    assert weight.shape == (num_classes, dim)
    np.testing.assert_allclose(weight[:rank] @ weight[:rank].T, np.eye(rank), atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(weight, axis=-1), 1.0, atol=1e-5)


def test_drop_path_zero_block_is_deterministic_without_key():
    block = with_signal(layers.AttentionBlock(8, 2, drop_path=0.0, key=jr.PRNGKey(0)))
    x = jr.normal(jr.PRNGKey(1), (4, 8))

    out_inference = block(x, inference=True)
    out_training = block(x, inference=False)

    assert_prng_free_jaxpr(
        lambda value, key: block(value, key=key, inference=True),
        x,
        jr.PRNGKey(2),
    )

    assert jnp.allclose(out_inference, out_training)


def test_preprocessor_singleton_forward_and_gradients_are_finite():
    preprocessor = layers.Preprocessor()
    x = jnp.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 2.0, jnp.nan, 5.0],
            [3.0, 2.0, jnp.inf, -jnp.inf],
        ]
    )

    out, gradients = jax.jit(
        lambda inputs: (
            preprocessor(inputs, n_train=1),
            jax.grad(lambda v: preprocessor(v, n_train=1).sum())(inputs),
        )
    )(x)

    assert bool(jnp.all(jnp.isfinite(out)))
    assert bool(jnp.all(jnp.isfinite(gradients)))


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_preprocessor_standardizes_small_variance_before_rounding(dtype):
    x = jnp.array([[-0.001], [0.001], [jnp.nan], [0.001]], dtype=dtype)
    values = layers.Preprocessor(feature_group_size=1, use_nan_indicators=False)(x, 3)
    # The missing row is imputed to zero. Sample standard deviation is the nonzero magnitude.
    assert values.dtype == dtype
    np.testing.assert_allclose(
        values[:, 0, 0].astype(jnp.float32), [-1, 1, 0, 1], atol=0.001
    )


def test_preprocessor_multirow_uses_sample_standard_deviation():
    preprocessor = layers.Preprocessor(
        feature_group_size=2,
        use_nan_indicators=False,
    )
    x = jnp.array(
        [
            [1.0, 2.0, 3.0],
            [3.0, 2.0, 7.0],
            [5.0, 2.0, 11.0],
        ]
    )
    train = x[:2]
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, ddof=1, keepdims=True)
    std = jnp.where(std == 0, jnp.ones_like(std), std)
    normalized = jnp.clip(
        (x - mean) / (std + jnp.finfo(std.dtype).eps),
        min=-100,
        max=100,
    )
    expected = jnp.stack(
        [jnp.roll(normalized, -(2**i), axis=1) for i in range(2)],
        axis=-1,
    )

    assert jnp.allclose(preprocessor(x, n_train=2), expected)


# Upstream tabpfn_v3._spline_based_regression_borders anchors (bucket index at
# 5000 buckets, border value); the right half mirrors the left half.
_UPSTREAM_BORDER_ANCHORS = (
    (0, -128.0),
    (5, -16.9),
    (20, -13.0),
    (100, -9.9),
    (200, -8.47),
    (500, -6.48),
    (1000, -4.40),
    (2500, 0.0),
    (4000, 4.40),
    (4500, 6.48),
    (4800, 8.47),
    (4900, 9.9),
    (4980, 13.0),
    (4995, 16.9),
    (5000, 128.0),
)
# Phi^-1(0.75): a half-normal with scale s has half its mass below 0.6745 * s
# and mean s * sqrt(2 / pi).
_HALF_NORMAL_MEDIAN = 0.6744897501960817


@pytest.mark.parametrize("num_buckets", (5000, 10000))
def test_regression_borders_interpolate_upstream_reference_points(num_buckets):
    borders = layers.regression_borders(num_buckets)
    scale = num_buckets // 5000

    assert borders.shape == (num_buckets + 1,)
    assert borders.dtype == jnp.float32
    for index, value in _UPSTREAM_BORDER_ANCHORS:
        assert borders[index * scale] == jnp.float32(value), index
    assert bool(jnp.all(jnp.diff(borders) > 0))
    assert jnp.array_equal(borders, -borders[::-1])


# SHA-256 of the little-endian float32 `regression_borders` buffer stored in all
# four TabPFN v3 regressor checkpoints (default, 20260417_mediumdata,
# 20260506_ood, 20260506_timeseries) of Prior-Labs/tabpfn_3 at revision
# 24a16a89d245878b846555110985634aa2e656d7. Upstream loads this stored buffer
# over the recomputed spline, so it is what the regressors decode with.
_UPSTREAM_CHECKPOINT_BORDERS_SHA256 = (
    "b699df036849579631ee637b3206b17c14d47a545122deabd55749766fc49e8d"
)


def test_regression_borders_match_upstream_checkpoint_buffer():
    borders = layers.regression_borders(5000)

    # Interior points are linear between the anchors that bracket them.
    assert borders[1] == jnp.float32(-128.0 + (-16.9 + 128.0) / 5)
    assert borders[150] == jnp.float32((-9.9 - 8.47) / 2)
    assert borders[1750] == jnp.float32(-4.40 / 2)
    assert borders[2501] == jnp.float32(4.40 / 1500)
    digest = hashlib.sha256(borders.astype("<f4").tobytes()).hexdigest()
    assert digest == _UPSTREAM_CHECKPOINT_BORDERS_SHA256


def test_regression_borders_scale_to_small_bucket_counts():
    borders = layers.regression_borders(16)

    # Index 1 lies between the scaled anchors 200 * 16 / 5000 = 0.64 (-8.47)
    # and 500 * 16 / 5000 = 1.6 (-6.48).
    expected_first_inner = -8.47 + (1 - 0.64) / (1.6 - 0.64) * (-6.48 + 8.47)
    assert borders.shape == (17,)
    assert (borders[0], borders[8], borders[16]) == (-128.0, 0.0, 128.0)
    assert jnp.allclose(borders[1], expected_first_inner)
    assert jnp.array_equal(borders, -borders[::-1])
    with pytest.raises(ValueError, match="num_buckets"):
        layers.regression_borders(0)


def _one_hot_logits(index, num_buckets):
    return jnp.where(jnp.arange(num_buckets) == index, 100.0, -100.0)


def test_bar_distribution_mean_uses_halfnormal_tails():
    borders = jnp.array([-3.0, -1.0, 0.0, 2.0, 5.0])
    tail = (2 / jnp.pi) ** 0.5 / _HALF_NORMAL_MEDIAN

    left = layers.bar_distribution_mean(_one_hot_logits(0, 4), borders)
    right = layers.bar_distribution_mean(_one_hot_logits(3, 4), borders)
    inner = layers.bar_distribution_mean(_one_hot_logits(2, 4), borders)
    mixed = layers.bar_distribution_mean(
        jnp.log(jnp.array([0, 0.25, 0.75, 0])), borders
    )

    assert jnp.allclose(left, -1.0 - 2.0 * tail)
    assert jnp.allclose(right, 2.0 + 3.0 * tail)
    assert jnp.allclose(inner, 1.0)
    assert jnp.allclose(mixed, 0.25 * -0.5 + 0.75 * 1.0)


def test_bar_distribution_quantile_interpolates_within_bucket():
    borders = jnp.array([0.0, 1.0, 2.0, 3.0, 4.0])
    uniform = jnp.zeros(4)
    skewed = jnp.log(jnp.array([0.5, 0.25, 0.125, 0.125]))
    logits = jnp.stack((uniform, skewed))

    def quantile(q):
        return layers.bar_distribution_quantile(logits, q, borders)

    assert quantile(0.5).shape == (2,)
    assert jnp.allclose(quantile(0.125), jnp.array([0.5, 0.25]))
    assert jnp.allclose(quantile(0.5), jnp.array([2.0, 1.0]))
    assert jnp.allclose(quantile(0.6), jnp.array([2.4, 1.4]))
    assert jnp.allclose(quantile(0.875), jnp.array([3.5, 3.0]))
    levels = jnp.stack([quantile(q) for q in (0.05, 0.25, 0.5, 0.75, 0.95)])
    assert bool(jnp.all(jnp.diff(levels, axis=0) > 0))


def test_bar_distribution_mode_uses_density():
    borders = jnp.array([0.0, 0.1, 1.0, 2.0])
    # Bucket 0 holds less mass than bucket 1 but has the highest density.
    logits = jnp.log(jnp.array([0.2, 0.5, 0.3]))

    assert jnp.allclose(layers.bar_distribution_mode(logits, borders), 0.05)


def test_bar_distribution_decoders_promote_bfloat16_and_match_under_jit():
    borders = layers.regression_borders(16)
    logits = jr.normal(jr.PRNGKey(0), (3, 16))
    decoders = (
        layers.bar_distribution_mean,
        layers.bar_distribution_mode,
        lambda logits, borders: layers.bar_distribution_quantile(logits, 0.3, borders),
    )

    for decode in decoders:
        out = decode(logits.astype(jnp.bfloat16), borders)
        assert out.shape == (3,)
        assert out.dtype == jnp.float32
        assert jnp.allclose(jax.jit(decode)(logits, borders), decode(logits, borders))
    with pytest.raises(ValueError, match="num_buckets"):
        layers.bar_distribution_mean(logits, borders[:-1])


def test_tabular_mlp_helper_preserves_leading_dimensions():
    mlp = layers.Mlp(
        in_dim=4,
        hidden_dim=8,
        out_dim=6,
        act_layer="exactgelu",
        dropout_rate=0.0,
        norm_layer=None,
        key=jr.PRNGKey(0),
    )
    x = jr.normal(jr.PRNGKey(1), (2, 3, 4))

    out = _call_mlp(mlp, x, key=jr.PRNGKey(2), inference=True)
    expected = mlp(
        x.reshape(-1, x.shape[-1]),
        key=jr.PRNGKey(2),
        inference=True,
    ).reshape(2, 3, 6)

    assert jnp.allclose(out, expected)
    assert_prng_free_jaxpr(
        lambda value, key: _call_mlp(mlp, value, key=key, inference=True),
        x,
        jr.PRNGKey(2),
    )


class _KeyedNoise(eqx.Module):
    """Linear layer that adds key-dependent noise outside inference."""

    linear: eqx.nn.Linear
    _needs_key = True

    def __call__(self, x, *, key=None, inference=None):
        y = self.linear(x)
        if inference is True or key is None:
            return y
        return y + jr.normal(key, y.shape, y.dtype)


def _with_keyed_noise(module):
    return jax.tree.map(
        lambda node: _KeyedNoise(node) if isinstance(node, eqx.nn.Linear) else node,
        module,
        is_leaf=lambda node: isinstance(node, eqx.nn.Linear),
    )


@pytest.mark.parametrize(
    "build, varied_axis",
    (
        (
            lambda key: layers.FeatureDistributionEncoder(
                8, 2, 1, num_inducing_points=2, key=key
            ),
            1,
        ),
        (lambda key: layers.ColumnAggregator(8, 2, 2, num_cls_tokens=2, key=key), 0),
    ),
    ids=("columns", "rows"),
)
def test_vmapped_tabular_layers_draw_a_key_per_slice(build, varied_axis):
    module = with_signal(build(jr.PRNGKey(0)))
    call = eqx.filter_jit(
        (lambda m, x, **mode: m(x, 3, **mode))
        if isinstance(module, layers.FeatureDistributionEncoder)
        else (lambda m, x, **mode: m(x, **mode))
    )
    # Five rows and three columns, identical along the vmapped axis.
    slice_shape = [5, 3, 8]
    slice_shape[varied_axis] = 1
    x = jnp.repeat(jr.normal(jr.PRNGKey(1), slice_shape), 3, axis=varied_axis)
    noisy = _with_keyed_noise(module)

    trained = jnp.moveaxis(
        call(noisy, x, key=jr.PRNGKey(2), inference=False), varied_axis, 0
    )
    evaluated = call(noisy, x, key=jr.PRNGKey(2), inference=True)

    assert not jnp.allclose(trained[0], trained[1])
    assert not jnp.allclose(trained[1], trained[2])
    # A key=None call compiles a separate program, so compare within tolerance.
    keyless = call(module, x, key=None, inference=True)
    assert jnp.allclose(evaluated, keyless, rtol=1e-5, atol=1e-5)
    evaluated = jnp.moveaxis(evaluated, varied_axis, 0)
    assert jnp.allclose(evaluated[0], evaluated[1])
