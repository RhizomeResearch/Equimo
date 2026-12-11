"""Tests for meristax.core.layers.norm."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from meristax.core.layers import AttentionBlock
from meristax.core.layers.norm import (
    GRN,
    DyT,
    LayerNorm2d,
    LayerScale,
    RMSNorm2d,
    RMSNormGated,
    get_norm,
    layer_norm,
)

KEY = jr.PRNGKey(0)
DIM = 64
C, H, W = 32, 8, 8
# Small inputs make the epsilon contribute measurably to the statistics.
EPS = 1e-3
SCALE = 0.05


def _rms_normalize(x, axis, eps):
    x = np.asarray(x, np.float64)
    return x / np.sqrt(np.mean(x**2, axis=axis, keepdims=True) + eps)


def _standardize(x, axis, eps):
    x = np.asarray(x, np.float64)
    centered = x - x.mean(axis=axis, keepdims=True)
    return centered / np.sqrt(np.mean(centered**2, axis=axis, keepdims=True) + eps)


def test_rms_norm_gated_matches_reference_formula():
    keys = jr.split(KEY, 3)
    layer = RMSNormGated(DIM, eps=EPS)
    assert layer.w.shape == (DIM,)
    assert jnp.all(layer.w == 1.0)
    layer = eqx.tree_at(lambda m: m.w, layer, jr.normal(keys[0], (DIM,)))
    x = SCALE * jr.normal(keys[1], (DIM,))
    z = jr.uniform(keys[2], (DIM,)) + 0.1
    w = np.asarray(layer.w, np.float64)

    assert layer.eps == EPS
    np.testing.assert_allclose(layer(x), w * _rms_normalize(x, -1, EPS), rtol=1e-5)
    # The gate multiplies the input before normalization.
    np.testing.assert_allclose(
        layer(x, z=z), w * _rms_normalize(x * z, -1, EPS), rtol=1e-5
    )
    assert jnp.allclose(layer(x, z=jnp.ones(DIM)), layer(x), atol=1e-6)
    assert jnp.allclose(layer(x, z=jnp.zeros(DIM)), 0.0, atol=1e-6)


def test_rms_norm_gated_preserves_large_finite_gate_products():
    x = jnp.array([512, -256], jnp.float16)
    z = jnp.array([256, 512], jnp.float16)
    out = jax.jit(lambda x, z: RMSNormGated(2)(x, z))(x, z)
    assert out.dtype == x.dtype
    np.testing.assert_array_equal(out, [1, -1])


@pytest.mark.parametrize("affine", (True, False), ids=("affine", "plain"))
@pytest.mark.parametrize("cls", (RMSNorm2d, LayerNorm2d))
def test_2d_norms_normalize_channels_at_each_pixel(cls, affine):
    keys = jr.split(KEY, 3)
    layer = cls(C, eps=EPS, affine=affine)
    x = SCALE * jr.normal(keys[0], (C, H, W))
    reference = _rms_normalize if cls is RMSNorm2d else _standardize
    expected = reference(x, 0, EPS)

    assert layer.eps == EPS
    if affine:
        assert layer.weight.shape == (C,)
        assert jnp.all(layer.weight == 1.0)
        if cls is LayerNorm2d:
            assert layer.bias.shape == (C,)
            assert jnp.all(layer.bias == 0.0)
        weight = jr.normal(keys[1], (C,))
        layer = eqx.tree_at(lambda m: m.weight, layer, weight)
        expected = expected * np.asarray(weight)[:, None, None]
        if cls is LayerNorm2d:
            bias = jr.normal(keys[2], (C,))
            layer = eqx.tree_at(lambda m: m.bias, layer, bias)
            expected = expected + np.asarray(bias)[:, None, None]
    else:
        assert layer.weight is None
        assert getattr(layer, "bias", None) is None

    np.testing.assert_allclose(layer(x), expected, rtol=1e-4, atol=1e-5)


def test_layer_norm_2d_computes_bfloat16_affine_in_float32():
    layer = eqx.tree_at(
        lambda m: (m.weight, m.bias),
        LayerNorm2d(C),
        (
            jnp.full((C,), 1.5, dtype=jnp.bfloat16),
            jnp.full((C,), -0.25, dtype=jnp.bfloat16),
        ),
    )
    x = jr.normal(KEY, (C, H, W)).astype(jnp.bfloat16)
    out = layer(x)
    expected = (
        LayerNorm2d(C, affine=False)(x.astype(jnp.float32)) * 1.5 - 0.25
    ).astype(jnp.bfloat16)
    assert out.dtype == jnp.bfloat16
    assert jnp.array_equal(out, expected)


@pytest.mark.parametrize(
    "dtype", (jnp.bfloat16, jnp.float16), ids=("bfloat16", "float16")
)
@pytest.mark.parametrize(
    "build, shape",
    [
        (lambda: RMSNormGated(DIM), (DIM,)),
        (lambda: LayerScale(DIM, init_values=0.5), (DIM,)),
        (lambda: DyT(DIM), (DIM,)),
        (lambda: RMSNorm2d(C), (C, H, W)),
        (lambda: LayerNorm2d(C), (C, H, W)),
    ],
    ids=("RMSNormGated", "LayerScale", "DyT", "RMSNorm2d", "LayerNorm2d"),
)
def test_low_precision_inputs_keep_their_dtype(build, shape, dtype):
    layer = build()
    x = jr.normal(KEY, shape)
    out = layer(x.astype(dtype))

    assert out.dtype == dtype
    np.testing.assert_allclose(
        out.astype(jnp.float32),
        layer(x.astype(dtype).astype(jnp.float32)),
        rtol=1e-2,
        atol=1e-2,
    )


@pytest.mark.parametrize(
    "axis, shape", [(0, (DIM,)), (0, (DIM, H, W)), (-1, (4, DIM))], ids=str
)
def test_layer_scale_scales_along_its_axis(axis, shape):
    layer = LayerScale(DIM, init_values=1e-2, axis=axis)
    x = jr.normal(KEY, shape)
    assert jnp.allclose(layer(x), 1e-2 * x, atol=1e-6)

    gamma = jnp.arange(DIM, dtype=jnp.float32)
    layer = eqx.tree_at(lambda m: m.gamma, layer, gamma)
    broadcast = [1] * len(shape)
    broadcast[axis] = DIM
    assert jnp.array_equal(layer(x), x * gamma.reshape(broadcast))


def test_layer_scale_checks_channels_and_casts_its_gamma():
    with pytest.raises(ValueError, match="Channel mismatch"):
        LayerScale(DIM, axis=0)(jnp.ones(DIM + 1))

    layer = LayerScale(DIM, init_values=0.5, dtype=jnp.bfloat16)
    assert layer.gamma.dtype == jnp.bfloat16
    out = layer(jnp.ones(DIM))
    assert out.dtype == jnp.float32
    assert jnp.array_equal(out, jnp.full(DIM, 0.5))


def test_dyt_is_an_affine_transform_of_tanh():
    layer = DyT(DIM, alpha_init_value=0.3)
    assert jnp.array_equal(layer.alpha, jnp.full((DIM,), 0.3))
    assert jnp.array_equal(layer.weight, jnp.ones(DIM))
    assert jnp.array_equal(layer.bias, jnp.zeros(DIM))

    keys = jr.split(KEY, 3)
    layer = eqx.tree_at(
        lambda m: (m.weight, m.bias),
        layer,
        (jr.normal(keys[0], (DIM,)), jr.normal(keys[1], (DIM,))),
    )
    x = jr.normal(keys[2], (DIM,))
    expected = np.tanh(0.3 * np.asarray(x, np.float64)) * np.asarray(
        layer.weight
    ) + np.asarray(layer.bias)
    np.testing.assert_allclose(layer(x), expected, rtol=1e-5, atol=1e-6)
    # alpha=0 leaves only the bias; tanh saturates for extreme inputs.
    assert jnp.allclose(DyT(DIM, alpha_init_value=0.0)(x), 0.0)
    assert jnp.all(jnp.isfinite(DyT(DIM)(jnp.full((DIM,), 1e4))))


def test_dyt_registered_name_works_as_block_norm_layer():
    """Blocks build norms as norm_layer(dim, eps=eps); DyT must accept that."""
    block = AttentionBlock(DIM, 2, norm_layer="dynamictanh", key=KEY)
    x = jr.normal(KEY, (4, DIM))

    assert isinstance(block.prenorm, DyT)
    assert jnp.all(jnp.isfinite(block(x, None, inference=True)))


class TestGRN:
    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
    @pytest.mark.parametrize("zero_channels", [1, 4])
    @pytest.mark.parametrize("weight", [0.0, 0.5])
    def test_zero_channels_have_finite_gradients(self, dtype, zero_channels, weight):
        layer = GRN(4)
        layer = eqx.tree_at(lambda m: m.weight, layer, jnp.full((4,), weight))
        x = jnp.arange(1, 17, dtype=dtype).reshape(4, 2, 2)
        x = x.at[:zero_channels].set(0)

        value, grad = jax.jit(jax.value_and_grad(lambda x: layer(x).sum()))(x)

        assert value.dtype == dtype
        assert grad.dtype == dtype
        assert jnp.isfinite(value)
        assert jnp.all(jnp.isfinite(grad))
        assert jnp.array_equal(grad[:zero_channels], jnp.ones_like(x[:zero_channels]))
        if weight == 0.0 or zero_channels == 4:
            assert jnp.array_equal(grad, jnp.ones_like(x))

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
    def test_nonzero_affine_preserves_channel_competition(self, dtype):
        layer = GRN(3)
        layer = eqx.tree_at(
            lambda m: (m.weight, m.bias),
            layer,
            (jnp.array([0.5, 1.0, 1.5]), jnp.array([-1.0, 0.0, 1.0])),
        )
        x = jnp.broadcast_to(jnp.arange(3, dtype=dtype)[:, None, None], (3, 2, 2))

        output = jax.jit(jax.vmap(layer))(jnp.stack([x, x]))

        # Spatial norms are [0, 2, 4], giving channel responses [0, 1, 2].
        expected = jnp.broadcast_to(
            jnp.array([-1.0, 2.0, 9.0], dtype=dtype)[None, :, None, None],
            (2, 3, 2, 2),
        )
        assert output.dtype == dtype
        assert jnp.allclose(output, expected, atol=1e-5, rtol=0)


def test_get_norm_resolves_registered_and_equinox_names():
    for name, expected in {
        "rmsnormgated": RMSNormGated,
        "layerscale": LayerScale,
        "dynamictanh": DyT,
        "rmsnorm2d": RMSNorm2d,
        "layernorm2d": LayerNorm2d,
        "grn": GRN,
        "layernorm": eqx.nn.LayerNorm,
        "rmsnorm": eqx.nn.RMSNorm,
        "groupnorm": eqx.nn.GroupNorm,
    }.items():
        assert get_norm(name) is expected, name
    with pytest.raises(ValueError, match="unknown module string"):
        get_norm("nonexistent_norm")


class TestLayerNormFunction:
    @pytest.mark.parametrize("shape", [(), (3,), (3, 5)])
    def test_applies_over_the_last_axis_of_any_rank(self, shape):
        norm = eqx.nn.LayerNorm(DIM)
        x = jr.normal(KEY, (*shape, DIM))
        out = layer_norm(norm, x)
        assert out.shape == x.shape
        index = (0,) * len(shape)
        assert jnp.array_equal(out[index], norm(x[index]))

    def test_computes_in_float32_and_returns_the_input_dtype(self):
        norm = eqx.nn.LayerNorm(DIM)
        x = jr.normal(KEY, (4, DIM)).astype(jnp.bfloat16)
        out = layer_norm(norm, x)
        assert out.dtype == jnp.bfloat16
        expected = jax.vmap(norm)(x.astype(jnp.float32)).astype(jnp.bfloat16)
        assert jnp.array_equal(out, expected)
