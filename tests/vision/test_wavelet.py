"""Tests for meristax.vision.layers.wavelet."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from meristax.vision.layers.wavelet import (
    HWDConv,
    _haar_1d,
    get_wavelet,
    haar_dwt_split,
    haar_dwt_split_conv,
    inverse_haar_dwt_split,
)

KEY = jr.PRNGKey(0)


# Haar wavelet helpers


class TestHaarHelpers:
    def test_haar_1d_orthonormal(self):
        """h0 and h1 must be unit norm and orthogonal to each other."""
        h0, h1 = _haar_1d()
        assert h0.shape == h1.shape == (2,)
        assert jnp.allclose(jnp.dot(h0, h0), jnp.array(1.0), atol=1e-6)
        assert jnp.allclose(jnp.dot(h1, h1), jnp.array(1.0), atol=1e-6)
        assert jnp.allclose(jnp.dot(h0, h1), jnp.array(0.0), atol=1e-6)


class TestHaarLinear:
    """Tests for the polyphase (slicing) Haar DWT implementation."""

    @pytest.mark.parametrize(
        ("shape", "band_shape"),
        [((8, 16, 16), (8, 8, 8)), ((4, 17, 15), (4, 9, 8))],
        ids=["even", "odd"],
    )
    def test_band_shapes_round_up(self, shape, band_shape):
        for band in haar_dwt_split(jr.normal(KEY, shape)):
            assert band.shape == band_shape

    def test_energy_conservation(self):
        """Parseval's theorem: sum of squared sub-band coefficients == input energy."""
        x = jr.normal(KEY, (4, 8, 8))
        LL, HL, LH, HH = haar_dwt_split(x)
        total_energy = sum(jnp.sum(b**2) for b in (LL, HL, LH, HH))
        assert jnp.allclose(total_energy, jnp.sum(x**2), rtol=1e-4)

    def test_dtype_preserved(self):
        for dtype in (jnp.float32, jnp.bfloat16, jnp.float16):
            x = jr.normal(KEY, (2, 8, 8)).astype(dtype)
            LL, _, _, _ = haar_dwt_split(x, dtype=dtype)
            assert LL.dtype == dtype

    def test_constant_input_ll_only(self):
        """A spatially constant signal has zero energy in all detail bands."""
        x = jnp.ones((2, 8, 8)) * 3.0
        LL, HL, LH, HH = haar_dwt_split(x)
        assert jnp.allclose(HL, 0.0, atol=1e-7)
        assert jnp.allclose(LH, 0.0, atol=1e-7)
        assert jnp.allclose(HH, 0.0, atol=1e-7)
        assert jnp.allclose(LL, 6.0, atol=1e-6)

    def test_jit_compatible(self):
        x = jr.normal(KEY, (4, 16, 16))
        for eager, jitted in zip(
            haar_dwt_split(x), jax.jit(haar_dwt_split)(x), strict=True
        ):
            assert jitted.shape == (4, 8, 8)
            assert jnp.allclose(jitted, eager, atol=1e-6)

    @pytest.mark.parametrize("shape", [(4, 8, 8), (4, 17, 15), (2, 1, 1), (3, 7, 11)])
    def test_equivalence_conv_vs_linear(self, shape):
        """Linear and conv implementations must produce matching results."""
        x = jr.normal(KEY, shape)
        conv_bands = haar_dwt_split_conv(x)
        linear_bands = haar_dwt_split(x)
        for c, l in zip(conv_bands, linear_bands):
            assert c.shape == l.shape
            assert jnp.allclose(c, l, atol=1e-6, rtol=1e-5), (
                f"Max abs diff: {float(jnp.max(jnp.abs(c - l)))}"
            )

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
    def test_equivalence_conv_vs_linear_dtypes(self, dtype):
        x = jr.normal(KEY, (4, 16, 16)).astype(dtype)
        conv_bands = haar_dwt_split_conv(x, dtype=dtype)
        linear_bands = haar_dwt_split(x, dtype=dtype)
        atol = 1e-6 if dtype == jnp.float32 else 8e-2
        for c, l in zip(conv_bands, linear_bands):
            assert jnp.allclose(c, l, atol=atol), (
                f"dtype={dtype}, max diff: {float(jnp.max(jnp.abs(c - l)))}"
            )

    def test_hwdconv_uses_linear_and_matches_conv(self):
        """End-to-end: HWDConv output with linear backend ≈ manual conv-based split."""
        in_c, out_c = 4, 8
        layer = HWDConv(in_c, out_c, mode="accurate", key=KEY)
        x = jr.normal(KEY, (in_c, 16, 16))

        # HWDConv uses the slicing-based haar_dwt_split internally.
        out_layer = layer(x, key=KEY)

        # Manually reproduce with conv-based split
        LL, HL, LH, HH = haar_dwt_split_conv(x, dtype=x.dtype)
        y_conv = jnp.concatenate([LL, HL, LH, HH], axis=0)
        y_conv = layer.pre_norm(y_conv)
        y_conv = layer.proj(y_conv)
        y_conv = layer.act(y_conv)
        # dropout is 0.0 by default, so no key needed for comparison

        assert jnp.allclose(out_layer, y_conv, atol=1e-5), (
            f"Max diff: {float(jnp.max(jnp.abs(out_layer - y_conv)))}"
        )


class TestInverseHaarLinear:
    """Tests for the inverse polyphase Haar DWT."""

    @pytest.mark.parametrize("shape", [(1, 2, 2), (4, 8, 8)])
    def test_perfect_reconstruction_even(self, shape):
        """Forward → inverse must recover the original signal (even dims)."""
        x = jr.normal(KEY, shape)
        bands = haar_dwt_split(x)
        x_rec = inverse_haar_dwt_split(*bands, dtype=x.dtype)
        assert x_rec.shape == x.shape
        assert jnp.allclose(x_rec, x, atol=1e-6), (
            f"Max abs err: {float(jnp.max(jnp.abs(x_rec - x)))}"
        )

    @pytest.mark.parametrize(
        "shape",
        [(4, 17, 15), (2, 1, 1), (2, 9, 8), (2, 8, 9)],
        ids=["both-odd", "single-pixel", "odd-height", "odd-width"],
    )
    def test_perfect_reconstruction_odd(self, shape):
        """Forward → inverse with orig dims must recover the signal (odd dims)."""
        _C, H, W = shape
        x = jr.normal(KEY, shape)
        bands = haar_dwt_split(x)
        x_rec = inverse_haar_dwt_split(*bands, orig_h=H, orig_w=W, dtype=x.dtype)
        assert x_rec.shape == x.shape
        assert jnp.allclose(x_rec, x, atol=1e-6), (
            f"Max abs err: {float(jnp.max(jnp.abs(x_rec - x)))}"
        )

    def test_reconstruction_without_crop_oversized(self):
        """Without orig dims, inverse of an odd-dim input is zero-padded at boundary."""
        x = jr.normal(KEY, (2, 7, 5))
        bands = haar_dwt_split(x)
        x_rec = inverse_haar_dwt_split(*bands, dtype=x.dtype)
        assert x_rec.shape == (2, 8, 6)
        assert jnp.allclose(x_rec[:, :7, :5], x, atol=1e-6)

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
    def test_roundtrip_keeps_dtype_and_accuracy(self, dtype):
        x = jr.normal(KEY, (4, 16, 16)).astype(dtype)
        bands = haar_dwt_split(x, dtype=dtype)
        x_rec = inverse_haar_dwt_split(*bands, dtype=dtype)
        assert x_rec.dtype == dtype
        atol = 1e-6 if dtype == jnp.float32 else 5e-2
        assert jnp.allclose(x_rec, x, atol=atol), (
            f"dtype={dtype}, max diff: {float(jnp.max(jnp.abs(x_rec - x)))}"
        )

    def test_inverse_of_conv_forward(self):
        """Inverse of linear impl must also invert the conv-based forward."""
        x = jr.normal(KEY, (4, 8, 8))
        conv_bands = haar_dwt_split_conv(x)
        x_rec = inverse_haar_dwt_split(*conv_bands, dtype=x.dtype)
        assert jnp.allclose(x_rec, x, atol=1e-5), (
            f"Max abs err: {float(jnp.max(jnp.abs(x_rec - x)))}"
        )

    def test_jit_compatible(self):
        x = jr.normal(KEY, (4, 16, 16))
        bands = haar_dwt_split(x)

        @jax.jit
        def roundtrip(LL, HL, LH, HH):
            return inverse_haar_dwt_split(LL, HL, LH, HH)

        x_rec = roundtrip(*bands)
        assert jnp.allclose(x_rec, x, atol=1e-6)


# HWDConv


class TestHWDConv:
    @pytest.mark.parametrize("mode", ["h_discard", "band_grouped", "accurate"])
    def test_halves_spatial_dims(self, mode):
        in_c, out_c = 8, 16 if mode == "band_grouped" else 12
        layer = HWDConv(in_c, out_c, mode=mode, key=KEY)
        x = jr.normal(KEY, (in_c, 16, 16))
        out = layer(x, key=KEY)
        assert out.shape == (out_c, 8, 8)

    @pytest.mark.parametrize(
        "dtype",
        (jnp.float32, jnp.bfloat16, jnp.float16),
        ids=("float32", "bfloat16", "float16"),
    )
    def test_output_dtype_preserved(self, dtype):
        layer = HWDConv(4, 8, key=KEY)
        layer = jax.tree_util.tree_map(
            lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf,
            layer,
        )
        x = jr.normal(KEY, (4, 16, 16)).astype(dtype)
        out = layer(x, key=KEY)
        assert out.dtype == dtype
        assert jnp.all(jnp.isfinite(out))

    def test_inference_mode_deterministic(self):
        layer = HWDConv(4, 8, dropout=0.5, key=KEY)
        x = jr.normal(KEY, (4, 16, 16))
        out1 = layer(x, key=jr.PRNGKey(1), inference=True)
        out2 = layer(x, key=jr.PRNGKey(2), inference=True)
        assert jnp.array_equal(out1, out2)
        assert jnp.array_equal(layer(x, inference=True), out1)

    def test_active_dropout_requires_a_key(self):
        layer = HWDConv(4, 8, dropout=0.5, key=KEY)
        x = jr.normal(KEY, (4, 16, 16))
        with pytest.raises(RuntimeError, match="requires a key"):
            layer(x)

    def test_band_grouped_out_not_divisible_by_4_raises(self):
        with pytest.raises(ValueError, match="divisible by 4"):
            HWDConv(4, 6, mode="band_grouped", key=KEY)

    def test_jit_compatible(self):
        layer = HWDConv(4, 8, key=KEY)
        x = jr.normal(KEY, (4, 16, 16))
        fn = eqx.filter_jit(lambda m, x: m(x, key=KEY))
        out = fn(layer, x)
        assert out.shape == (8, 8, 8)


# get_wavelet


class TestGetWavelet:
    def test_string_hwdconv(self):
        assert get_wavelet("hwdconv") is HWDConv

    def test_unknown_string_raises(self):
        with pytest.raises(ValueError, match="unknown module string"):
            get_wavelet("nonexistent_wavelet")
