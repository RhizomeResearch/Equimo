"""Tests for meristax.vision.layers.downsample."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from meristax.vision.layers.downsample import (
    ConvNormDownsampler,
    PWSEDownsampler,
    get_downsampler,
)
from _jaxpr_utils import assert_prng_free_jaxpr

KEY = jr.PRNGKey(0)
IN_CHANNELS = 32
OUT_CHANNELS = 64
H, W = 16, 16


# ---------------------------------------------------------------------------
# ConvNormDownsampler
# ---------------------------------------------------------------------------


class TestConvNormDownsampler:
    def test_simple_output_shape_default_out_channels(self):
        ds = ConvNormDownsampler(IN_CHANNELS, key=KEY)
        x = jnp.ones((IN_CHANNELS, H, W))
        out = ds(x)
        assert out.shape == (IN_CHANNELS * 2, H // 2, W // 2)

    def test_simple_output_shape_custom_out_channels(self):
        ds = ConvNormDownsampler(IN_CHANNELS, out_channels=OUT_CHANNELS, key=KEY)
        x = jnp.ones((IN_CHANNELS, H, W))
        out = ds(x)
        assert out.shape == (OUT_CHANNELS, H // 2, W // 2)

    def test_double_output_shape(self):
        """Double mode applies stride-2 twice → spatial dims quartered."""
        ds = ConvNormDownsampler(
            IN_CHANNELS, out_channels=OUT_CHANNELS, mode="double", key=KEY
        )
        x = jnp.ones((IN_CHANNELS, H, W))
        out = ds(x)
        assert out.shape == (OUT_CHANNELS, H // 4, W // 4)

    def test_simple_output_finite(self):
        ds = ConvNormDownsampler(IN_CHANNELS, key=KEY)
        x = jr.normal(KEY, (IN_CHANNELS, H, W))
        assert jnp.all(jnp.isfinite(ds(x)))

    def test_double_output_finite(self):
        ds = ConvNormDownsampler(
            IN_CHANNELS, out_channels=OUT_CHANNELS, mode="double", key=KEY
        )
        x = jr.normal(KEY, (IN_CHANNELS, H, W))
        assert jnp.all(jnp.isfinite(ds(x)))

    def test_no_norm(self):
        ds = ConvNormDownsampler(IN_CHANNELS, use_norm=False, key=KEY)
        x = jr.normal(KEY, (IN_CHANNELS, H, W))
        assert jnp.all(jnp.isfinite(ds(x)))

    def test_use_bias(self):
        ds = ConvNormDownsampler(IN_CHANNELS, use_bias=True, key=KEY)
        x = jr.normal(KEY, (IN_CHANNELS, H, W))
        assert jnp.all(jnp.isfinite(ds(x)))

    def test_simple_with_act_layer(self):
        import jax

        ds = ConvNormDownsampler(IN_CHANNELS, act_layer=jax.nn.gelu, key=KEY)
        x = jr.normal(KEY, (IN_CHANNELS, H, W))
        out = ds(x)
        assert out.shape == (IN_CHANNELS * 2, H // 2, W // 2)
        assert jnp.all(jnp.isfinite(out))

    def test_bfloat16_input(self):
        ds = ConvNormDownsampler(IN_CHANNELS, key=KEY)
        dtype = jnp.bfloat16
        ds = jax.tree_util.tree_map(
            lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf,
            ds,
        )
        x = jr.normal(KEY, (IN_CHANNELS, H, W)).astype(dtype)
        out = ds(x)
        assert jnp.all(jnp.isfinite(out))


# ---------------------------------------------------------------------------
# PWSEDownsampler
# ---------------------------------------------------------------------------


class TestPWSEDownsampler:
    def test_output_shape(self):
        ds = PWSEDownsampler(IN_CHANNELS, OUT_CHANNELS, key=KEY)
        x = jnp.ones((IN_CHANNELS, H, W))
        out = ds(x, KEY)
        assert out.shape == (OUT_CHANNELS, H // 2, W // 2)

    def test_output_finite(self):
        ds = PWSEDownsampler(IN_CHANNELS, OUT_CHANNELS, key=KEY)
        x = jr.normal(KEY, (IN_CHANNELS, H, W))
        assert jnp.all(jnp.isfinite(ds(x, KEY)))

    def test_deterministic_in_inference_mode(self):
        ds = PWSEDownsampler(IN_CHANNELS, OUT_CHANNELS, drop_path=0.5, key=KEY)
        x = jr.normal(KEY, (IN_CHANNELS, H, W))
        assert_prng_free_jaxpr(lambda value: ds(value, KEY, inference=True), x)
        out1 = ds(x, jr.PRNGKey(1), inference=True)
        out2 = ds(x, jr.PRNGKey(2), inference=True)
        assert jnp.allclose(out1, out2)
        assert jnp.array_equal(ds(x, inference=True), out1)

    def test_requires_a_key_outside_inference(self):
        ds = PWSEDownsampler(IN_CHANNELS, OUT_CHANNELS, drop_path=0.5, key=KEY)
        x = jr.normal(KEY, (IN_CHANNELS, H, W))
        with pytest.raises(ValueError, match="PRNG key is required"):
            ds(x, inference=False)

    def test_stochastic_in_train_mode(self):
        ds = PWSEDownsampler(IN_CHANNELS, OUT_CHANNELS, drop_path=0.5, key=KEY)
        x = jr.normal(KEY, (IN_CHANNELS, H, W))
        out1 = ds(x, jr.PRNGKey(1), inference=False)
        out2 = ds(x, jr.PRNGKey(2), inference=False)
        assert not jnp.allclose(out1, out2)

    def test_caps_every_group_norm(self):
        ds = PWSEDownsampler(IN_CHANNELS, OUT_CHANNELS, norm_max_group=4, key=KEY)
        norms = [
            leaf
            for leaf in jax.tree_util.tree_leaves(
                ds, is_leaf=lambda node: isinstance(node, eqx.nn.GroupNorm)
            )
            if isinstance(leaf, eqx.nn.GroupNorm)
        ]

        # Two depthwise convs, two double convs and three in the patch merging.
        assert len(norms) == 9
        assert all(norm.groups == 4 for norm in norms)

    def test_kwargs_ignored(self):
        ds = PWSEDownsampler(IN_CHANNELS, OUT_CHANNELS, key=KEY, unknown_kwarg=True)
        x = jr.normal(KEY, (IN_CHANNELS, H, W))
        assert ds(x, KEY).shape == (OUT_CHANNELS, H // 2, W // 2)

    def test_bfloat16_input(self):
        ds = PWSEDownsampler(IN_CHANNELS, OUT_CHANNELS, key=KEY)
        dtype = jnp.bfloat16
        ds = jax.tree_util.tree_map(
            lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf,
            ds,
        )
        x = jr.normal(KEY, (IN_CHANNELS, H, W)).astype(dtype)
        out = ds(x, KEY, inference=True)
        assert jnp.all(jnp.isfinite(out))


# ---------------------------------------------------------------------------
# get_downsampler
# ---------------------------------------------------------------------------


class TestGetDownsampler:
    @pytest.mark.parametrize(
        "name, expected",
        [
            ("convnormdownsampler", ConvNormDownsampler),
            ("pwsedownsampler", PWSEDownsampler),
        ],
    )
    def test_string_resolution(self, name, expected):
        assert get_downsampler(name) is expected

    def test_unknown_string_raises(self):
        with pytest.raises(ValueError, match="unknown module string"):
            get_downsampler("nonexistent_ds")
