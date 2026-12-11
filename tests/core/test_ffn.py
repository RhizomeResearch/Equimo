"""Tests for meristax.core.layers.ffn."""

import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from meristax.core.layers.ffn import (
    DINOHead,
    LinearStack,
    Mlp,
    SwiGlu,
    SwiGluFused,
    WeightNormLinear,
    get_ffn,
)
from support.jaxpr import assert_prng_free_jaxpr

KEY = jr.PRNGKey(0)
SEQLEN = 16
DIM = 64
FFNS = pytest.mark.parametrize("ffn_cls", [Mlp, SwiGlu, SwiGluFused])


def _cast(tree, dtype):
    return jax.tree.map(
        lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf, tree
    )


def _linear(layer, x):
    out = np.asarray(x, np.float64) @ np.asarray(layer.weight, np.float64).T
    return out if layer.bias is None else out + np.asarray(layer.bias)


def _gelu(x):
    return np.asarray(jax.nn.gelu(jnp.asarray(x, jnp.float32)), np.float64)


def _silu(x):
    return x / (1 + np.exp(-x))


@FFNS
def test_ffn_signature_uses_dimension_vocabulary(ffn_cls):
    parameters = inspect.signature(ffn_cls).parameters

    assert "in_dim" in parameters
    assert "out_dim" in parameters
    assert "dim" not in parameters


@FFNS
def test_ffn_output_width_defaults_to_the_input_width(ffn_cls):
    x = jr.normal(KEY, (SEQLEN, DIM))

    assert ffn_cls(DIM, key=KEY)(x, inference=True).shape == (SEQLEN, DIM)
    assert ffn_cls(DIM, out_dim=32, hidden_dim=128, key=KEY)(
        x, inference=True
    ).shape == (SEQLEN, 32)
    assert get_ffn(ffn_cls.__name__) is ffn_cls


@FFNS
def test_ffn_bias_can_be_disabled(ffn_cls):
    layer = ffn_cls(DIM, bias=False, key=KEY)
    linears = [
        leaf
        for leaf in jax.tree.leaves(
            layer, is_leaf=lambda n: isinstance(n, eqx.nn.Linear)
        )
        if isinstance(leaf, eqx.nn.Linear)
    ]

    assert len(linears) >= 2
    assert all(linear.bias is None for linear in linears)


@FFNS
def test_ffn_dropout_applies_only_in_training(ffn_cls):
    x = jr.normal(KEY, (SEQLEN, DIM))
    noisy = ffn_cls(DIM, dropout_rate=0.9, key=KEY)
    keys = jr.PRNGKey(1), jr.PRNGKey(2)

    assert jnp.allclose(
        noisy(x, keys[0], inference=True), noisy(x, keys[1], inference=True)
    )
    assert not jnp.allclose(
        noisy(x, keys[0], inference=False), noisy(x, keys[1], inference=False)
    )
    clean = ffn_cls(DIM, dropout_rate=0.0, key=KEY)
    assert jnp.allclose(clean(x, KEY, inference=False), clean(x, KEY, inference=True))
    assert_prng_free_jaxpr(lambda value: noisy(value, key=KEY, inference=True), x)


@FFNS
def test_ffn_runs_without_a_key_under_inference(ffn_cls):
    layer = ffn_cls(DIM, dropout_rate=0.1, key=KEY)
    x = jr.normal(jr.PRNGKey(1), (SEQLEN, DIM))

    keyless = layer(x, inference=True)
    keyed = layer(x, jr.PRNGKey(2), inference=True)

    assert jnp.array_equal(keyless, keyed)


@FFNS
def test_ffn_requires_a_key_outside_inference(ffn_cls):
    layer = ffn_cls(DIM, dropout_rate=0.1, key=KEY)
    x = jr.normal(jr.PRNGKey(1), (SEQLEN, DIM))

    with pytest.raises(ValueError, match="PRNG key is required"):
        layer(x, inference=False)


def test_mlp_matches_reference_with_post_activation_norm():
    mlp = Mlp(DIM, hidden_dim=96, out_dim=32, norm_layer=eqx.nn.LayerNorm, key=KEY)
    x = jr.normal(KEY, (SEQLEN, DIM))

    hidden = _gelu(_linear(mlp.fc1, x))
    mean = hidden.mean(-1, keepdims=True)
    var = hidden.var(-1, keepdims=True)
    normed = (hidden - mean) / np.sqrt(var + 1e-5)
    expected = _linear(mlp.fc2, normed)

    np.testing.assert_allclose(mlp(x, inference=True), expected, rtol=1e-4, atol=1e-4)


def test_mlp_mask_zeroes_masked_tokens():
    mlp = Mlp(DIM, key=KEY)
    x = jr.normal(KEY, (SEQLEN, DIM))
    mask = (jnp.arange(SEQLEN) % 3 != 0)[:, None].astype(jnp.float32)
    unmasked = mlp(x, KEY, inference=True)

    out = mlp(x, KEY, mask=mask, inference=True)
    assert jnp.array_equal(out[::3], jnp.zeros_like(out[::3]))
    assert jnp.allclose(out, unmasked * mask)
    assert jnp.allclose(
        mlp(x, KEY, mask=jnp.ones((SEQLEN, 1)), inference=True), unmasked
    )


@pytest.mark.parametrize(
    "hidden_dim, align_to, hidden",
    # The hidden width is 2/3 of hidden_dim, rounded up to a multiple of align_to.
    [(None, 8, 48), (100, 8, 72), (100, 16, 80), (128, 8, 88)],
)
def test_swiglu_hidden_width_is_aligned_two_thirds(hidden_dim, align_to, hidden):
    unfused = SwiGlu(DIM, hidden_dim=hidden_dim, align_to=align_to, key=KEY)
    fused = SwiGluFused(DIM, hidden_dim=hidden_dim, align_to=align_to, key=KEY)

    assert unfused.w1.out_features == unfused.w2.out_features == hidden
    assert unfused.w3.in_features == fused.w3.in_features == hidden
    assert fused.w12.out_features == 2 * hidden


def test_swiglu_matches_reference_and_its_fused_projection():
    unfused = SwiGlu(DIM, hidden_dim=100, out_dim=32, key=KEY)
    x = jr.normal(jr.PRNGKey(1), (SEQLEN, DIM))
    expected = _linear(
        unfused.w3, _silu(_linear(unfused.w1, x)) * _linear(unfused.w2, x)
    )
    np.testing.assert_allclose(
        unfused(x, inference=True), expected, rtol=1e-4, atol=1e-5
    )

    # The fused projection stacks the gate (first half) on the value path.
    fused = SwiGluFused(DIM, hidden_dim=100, out_dim=32, key=KEY)
    fused = eqx.tree_at(
        lambda m: (m.w12.weight, m.w12.bias, m.w3),
        fused,
        (
            jnp.concatenate([unfused.w1.weight, unfused.w2.weight]),
            jnp.concatenate([unfused.w1.bias, unfused.w2.bias]),
            unfused.w3,
        ),
    )
    np.testing.assert_allclose(
        fused(x, inference=True), unfused(x, inference=True), rtol=1e-5, atol=1e-6
    )


def test_weight_norm_linear_normalizes_rows_before_scaling():
    """Normalize each weight row before applying its learned scale."""
    layer = WeightNormLinear(DIM, 32, key=KEY)
    assert layer.weight_g.shape == (32, 1)
    assert jnp.all(layer.weight_g == 1.0)

    layer = eqx.tree_at(
        lambda m: (m.weight_v, m.weight_g),
        WeightNormLinear(2, 2, key=KEY),
        (jnp.array([[3.0, 4.0], [0.0, -2.0]]), jnp.array([[2.0], [3.0]])),
    )
    x = jnp.array([[1.0, 0.0], [0.0, 1.0], [1.0, 2.0]])
    expected = jnp.array([[1.2, 0.0], [1.6, -3.0], [4.4, -6.0]])

    assert jnp.allclose(layer(x), expected, atol=1e-6)


def test_zero_weight_row_can_receive_a_gradient():
    layer = WeightNormLinear(2, 1, key=KEY)
    x = jnp.array([[2.0, -3.0]], dtype=jnp.float16)

    def loss(v):
        return eqx.tree_at(lambda m: m.weight_v, layer, v)(x).sum()

    output, grad = jax.jit(jax.value_and_grad(loss))(jnp.zeros_like(x))
    np.testing.assert_array_equal(output, 0)
    np.testing.assert_array_equal(grad, x)


def test_dino_head_bottleneck_is_linear_before_l2_norm():
    """The final MLP projection is linear before L2 normalization."""
    head = DINOHead(DIM, 32, hidden_features=96, bottleneck_features=24, key=KEY)
    x = jr.normal(KEY, (SEQLEN, DIM))

    assert (head.fc1.out_features, head.fc3.out_features) == (96, 24)
    h = _gelu(_linear(head.fc1, x))
    h = _gelu(_linear(head.fc2, h))
    h = _linear(head.fc3, h)
    h = h / np.linalg.norm(h, axis=-1, keepdims=True)
    v = np.asarray(head.last.weight_v, np.float64)
    expected = h @ (v / np.linalg.norm(v, axis=1, keepdims=True)).T

    np.testing.assert_allclose(head(x), expected, rtol=1e-4, atol=1e-5)
    # key and inference only reach projections that need them.
    assert jnp.array_equal(head(x, key=jr.PRNGKey(1), inference=False), head(x))


def test_dino_head_zero_bottleneck_has_finite_gradients():
    head = DINOHead(4, 4, hidden_features=4, bottleneck_features=4, key=KEY)
    head = eqx.tree_at(
        lambda h: (h.fc3.weight, h.fc3.bias),
        head,
        (jnp.zeros_like(head.fc3.weight), jnp.zeros_like(head.fc3.bias)),
    )

    def loss(bias):
        return eqx.tree_at(lambda h: h.fc3.bias, head, bias)(jnp.zeros((1, 4))).sum()

    grad = jax.jit(jax.grad(loss))(head.fc3.bias)
    weights = np.asarray(head.last.weight_v)
    expected = (weights / np.linalg.norm(weights, axis=1, keepdims=True)).sum(
        axis=0
    ) / 1e-12
    np.testing.assert_allclose(grad, expected, rtol=1e-5)


def test_dino_head_defaults_follow_dinov2():
    head = eqx.filter_eval_shape(DINOHead, DIM, 32, key=KEY)

    assert (head.fc1.out_features, head.fc2.out_features) == (2048, 2048)
    assert head.fc3.out_features == 256
    assert head.last.weight_v.shape == (32, 256)


@pytest.mark.parametrize(
    "dtype", (jnp.bfloat16, jnp.float16), ids=("bfloat16", "float16")
)
def test_dino_head_low_precision_stays_finite(dtype):
    """The L2-norm epsilon is applied in float32, so low precision stays finite."""
    head = _cast(
        DINOHead(DIM, 32, hidden_features=96, bottleneck_features=24, key=KEY), dtype
    )
    x = jr.normal(KEY, (SEQLEN, DIM)).astype(dtype)
    out = head(x)

    assert out.dtype == dtype
    assert jnp.all(jnp.isfinite(out))


class TestLinearStack:
    def test_layer_widths_follow_the_depth(self):
        stack = LinearStack(8, 16, 4, 3, key=KEY)
        widths = [(layer.in_features, layer.out_features) for layer in stack.layers]
        assert widths == [(8, 16), (16, 16), (16, 4)]

    @pytest.mark.parametrize("shape", [(), (3,), (3, 5)])
    def test_applies_over_the_last_axis_of_any_rank(self, shape):
        stack = LinearStack(8, 16, 4, 3, key=KEY)
        x = jr.normal(KEY, (*shape, 8))
        out = stack(x)
        assert out.shape == (*shape, 4)
        assert jnp.allclose(out[(0,) * len(shape)], stack(x[(0,) * len(shape)]))

    def test_activation_runs_between_layers_only(self):
        stack = LinearStack(4, 4, 1, 2, act_layer="relu", key=KEY)
        x = jr.normal(KEY, (4,))
        expected = stack.layers[1](jax.nn.relu(stack.layers[0](x)))
        assert jnp.array_equal(stack(x), expected)


def test_get_ffn_resolves_registered_names():
    assert get_ffn("dinohead") is DINOHead
    assert get_ffn("weightnormlinear") is WeightNormLinear
    with pytest.raises(ValueError, match="unknown module string"):
        get_ffn("nonexistent_ffn")
