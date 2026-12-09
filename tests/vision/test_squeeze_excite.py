"""Tests for meristax.vision.layers.squeeze_excite."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from meristax.vision.layers.squeeze_excite import (
    EffectiveSEModule,
    SEModule,
    get_se,
)

KEY = jr.PRNGKey(0)
IN_CHANNELS = 32
H, W = 8, 8
LOW_PRECISION = pytest.mark.parametrize(
    "dtype", (jnp.bfloat16, jnp.float16), ids=("bfloat16", "float16")
)


def _cast_floating(module, dtype):
    return jax.tree_util.tree_map(
        lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf,
        module,
    )


def _pointwise(conv, vector):
    weight = np.asarray(conv.weight)[:, :, 0, 0]
    return weight @ vector + np.asarray(conv.bias).reshape(-1)


def _sigmoid(value):
    return 1.0 / (1.0 + np.exp(-value))


def _hard_sigmoid(value):
    return np.clip(value + 3.0, 0.0, 6.0) / 6.0


# SEModule


class TestSEModule:
    @pytest.mark.parametrize(
        ("kwargs", "gate", "reduced"),
        [
            # 32 / 16 channels round up to the divisor of 8.
            ({}, _sigmoid, 8),
            ({"rd_ratio": 0.5}, _sigmoid, 16),
            # An explicit width overrides the ratio and the divisor, as in timm.
            ({"rd_ratio": 0.5, "rd_channels": 12}, _sigmoid, 12),
            ({"act_layer": jax.nn.hard_sigmoid}, _hard_sigmoid, 8),
            # Extra keywords are accepted for registry construction.
            ({"unknown_kwarg": True}, _sigmoid, 8),
        ],
        ids=["default", "rd_ratio", "rd_channels", "hard_sigmoid", "extra_kwargs"],
    )
    def test_gates_channels_with_the_squeezed_mean(self, kwargs, gate, reduced):
        se = SEModule(IN_CHANNELS, key=KEY, **kwargs)
        x = jr.normal(KEY, (IN_CHANNELS, H, W))
        assert se.fc1.out_channels == reduced

        squeezed = np.asarray(x).mean(axis=(1, 2))
        hidden = np.maximum(_pointwise(se.fc1, squeezed), 0.0)
        expected = np.asarray(x) * gate(_pointwise(se.fc2, hidden))[:, None, None]

        out = se(x)
        assert out.dtype == jnp.float32
        np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)

    def test_use_norm_normalizes_the_reduced_channels(self):
        se = SEModule(IN_CHANNELS, use_norm=True, key=KEY)
        assert isinstance(se.norm, eqx.nn.GroupNorm)
        x = jr.normal(KEY, (IN_CHANNELS, H, W))

        squeezed = x.mean(axis=(1, 2), keepdims=True)
        hidden = jax.nn.relu(se.norm(se.fc1(squeezed)))
        expected = x * jax.nn.sigmoid(se.fc2(hidden))

        np.testing.assert_allclose(se(x), expected, rtol=1e-5, atol=1e-6)

    @LOW_PRECISION
    def test_low_precision_output_finite(self, dtype):
        se = _cast_floating(SEModule(IN_CHANNELS, key=KEY), dtype)
        out = se(jr.normal(KEY, (IN_CHANNELS, H, W)).astype(dtype))
        assert out.dtype == dtype
        assert jnp.all(jnp.isfinite(out))


# EffectiveSEModule


class TestEffectiveSEModule:
    @pytest.mark.parametrize(
        ("kwargs", "gate"),
        [
            ({}, _hard_sigmoid),
            ({"act_layer": jax.nn.sigmoid}, _sigmoid),
            ({"unknown_kwarg": 42}, _hard_sigmoid),
        ],
        ids=["default", "sigmoid", "extra_kwargs"],
    )
    def test_gates_channels_without_reduction(self, kwargs, gate):
        se = EffectiveSEModule(IN_CHANNELS, key=KEY, **kwargs)
        x = jr.normal(KEY, (IN_CHANNELS, H, W))
        assert se.fc.out_channels == IN_CHANNELS

        squeezed = np.asarray(x).mean(axis=(1, 2))
        expected = np.asarray(x) * gate(_pointwise(se.fc, squeezed))[:, None, None]

        np.testing.assert_allclose(se(x), expected, rtol=1e-5, atol=1e-6)

    @LOW_PRECISION
    def test_low_precision_output_finite(self, dtype):
        se = _cast_floating(EffectiveSEModule(IN_CHANNELS, key=KEY), dtype)
        out = se(jr.normal(KEY, (IN_CHANNELS, H, W)).astype(dtype))
        assert out.dtype == dtype
        assert jnp.all(jnp.isfinite(out))


# get_se


class TestGetSe:
    @pytest.mark.parametrize(
        "name, expected",
        [
            ("semodule", SEModule),
            ("effectivesemodule", EffectiveSEModule),
        ],
    )
    def test_string_resolution(self, name, expected):
        assert get_se(name) is expected

    def test_unknown_string_raises(self):
        with pytest.raises(ValueError, match="unknown module string"):
            get_se("nonexistent_se")
