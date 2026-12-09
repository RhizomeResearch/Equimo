"""Tests for meristax.vision.layers.patch."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from meristax.vision.layers.convolution import SingleConvBlock
from meristax.vision.layers.patch import (
    ConvPatchEmbed,
    PatchEmbedding,
    PatchMerging,
    SEPatchMerging,
    get_patch,
)

KEY = jr.PRNGKey(0)
LOW_PRECISION = pytest.mark.parametrize(
    "dtype", (jnp.bfloat16, jnp.float16), ids=("bfloat16", "float16")
)


def _cast_floating(module, dtype):
    return jax.tree_util.tree_map(
        lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf,
        module,
    )


def _group_norm_groups(module):
    return sorted(
        leaf.groups
        for leaf in jax.tree.leaves(
            module, is_leaf=lambda node: isinstance(node, eqx.nn.GroupNorm)
        )
        if isinstance(leaf, eqx.nn.GroupNorm)
    )


# PatchEmbedding


class TestPatchEmbedding:
    IN_CHANNELS = 3
    DIM = 16
    PATCH_SIZE = 8
    IMG_SIZE = 32
    GRID = IMG_SIZE // PATCH_SIZE

    @pytest.mark.parametrize(
        ("flatten", "expected"),
        [(True, (GRID * GRID, DIM)), (False, (DIM, GRID, GRID))],
        ids=["flattened", "spatial"],
    )
    def test_output_layout(self, flatten, expected):
        layer = PatchEmbedding(
            self.IN_CHANNELS, self.DIM, self.PATCH_SIZE, flatten=flatten, key=KEY
        )
        out = layer(jr.normal(KEY, (self.IN_CHANNELS, self.IMG_SIZE, self.IMG_SIZE)))
        assert out.shape == expected
        assert jnp.all(jnp.isfinite(out))

    def test_grid_metadata_follows_the_configured_image_size(self):
        layer = PatchEmbedding(
            self.IN_CHANNELS, self.DIM, self.PATCH_SIZE, img_size=self.IMG_SIZE, key=KEY
        )
        assert layer.num_patches == self.GRID**2
        assert layer.grid_size == (self.GRID, self.GRID)

        unsized = PatchEmbedding(self.IN_CHANNELS, self.DIM, self.PATCH_SIZE, key=KEY)
        assert unsized.img_size is None
        assert unsized.grid_size is None
        assert unsized.num_patches is None

    @pytest.mark.parametrize(
        ("shape", "match"),
        [
            ((IN_CHANNELS, 24, IMG_SIZE), "height"),
            ((IN_CHANNELS, IMG_SIZE, 24), "width"),
        ],
    )
    def test_fixed_size_rejects_other_sizes(self, shape, match):
        layer = PatchEmbedding(
            self.IN_CHANNELS, self.DIM, self.PATCH_SIZE, img_size=self.IMG_SIZE, key=KEY
        )
        with pytest.raises(AssertionError, match=match):
            layer(jr.normal(KEY, shape))

    def test_dynamic_img_size_accepts_other_divisible_sizes(self):
        layer = PatchEmbedding(
            self.IN_CHANNELS,
            self.DIM,
            self.PATCH_SIZE,
            img_size=self.IMG_SIZE,
            dynamic_img_size=True,
            key=KEY,
        )
        out = layer(jr.normal(KEY, (self.IN_CHANNELS, 24, 24)))
        assert out.shape == (9, self.DIM)

    @pytest.mark.parametrize("shape", ((3, 0, 32), (3, 32, 0), (3, 0, 0)))
    @pytest.mark.parametrize("pad", (False, True))
    def test_empty_spatial_dimensions_rejected(self, shape, pad):
        layer = PatchEmbedding(
            3, 8, 16, dynamic_img_size=True, dynamic_img_pad=pad, key=KEY
        )
        with pytest.raises(ValueError, match="positive"):
            eqx.filter_jit(layer)(jnp.zeros(shape))

    def test_dynamic_img_pad_pads_non_divisible_sizes(self):
        layer = PatchEmbedding(
            self.IN_CHANNELS,
            self.DIM,
            self.PATCH_SIZE,
            dynamic_img_size=True,
            dynamic_img_pad=True,
            key=KEY,
        )
        size = 30
        out = layer(jr.normal(KEY, (self.IN_CHANNELS, size, size)))
        assert out.shape == (math.ceil(size / self.PATCH_SIZE) ** 2, self.DIM)
        assert jnp.all(jnp.isfinite(out))

    def test_rectangular_patch_size(self):
        layer = PatchEmbedding(self.IN_CHANNELS, self.DIM, (4, 8), key=KEY)
        # 32 // 4 rows by 32 // 8 columns.
        assert layer(jr.normal(KEY, (self.IN_CHANNELS, 32, 32))).shape == (32, self.DIM)

    @LOW_PRECISION
    def test_dtype_preserved(self, dtype):
        layer = _cast_floating(
            PatchEmbedding(self.IN_CHANNELS, self.DIM, self.PATCH_SIZE, key=KEY), dtype
        )
        x = jr.normal(KEY, (self.IN_CHANNELS, self.IMG_SIZE, self.IMG_SIZE))
        out = layer(x.astype(dtype))
        assert out.dtype == dtype
        assert jnp.all(jnp.isfinite(out))

    @pytest.mark.parametrize("dtype", (jnp.float32, jnp.bfloat16))
    def test_norm_layer_keeps_dtype(self, dtype):
        layer = PatchEmbedding(
            self.IN_CHANNELS,
            self.DIM,
            self.PATCH_SIZE,
            norm_layer=eqx.nn.LayerNorm,
            key=KEY,
        )
        layer = _cast_floating(layer, dtype)
        x = jr.normal(KEY, (self.IN_CHANNELS, self.IMG_SIZE, self.IMG_SIZE))
        out = layer(x.astype(dtype))
        assert out.dtype == dtype
        assert jnp.all(jnp.isfinite(out))


# ConvPatchEmbed


class TestConvPatchEmbed:
    H, W = 16, 16

    @pytest.mark.parametrize(
        ("in_channels", "hidden_channels", "embed_dim"), [(3, 8, 16), (1, 4, 32)]
    )
    def test_two_stride_two_stages_reduce_each_side_by_four(
        self, in_channels, hidden_channels, embed_dim
    ):
        layer = ConvPatchEmbed(in_channels, hidden_channels, embed_dim, key=KEY)
        out = layer(jr.normal(KEY, (in_channels, self.H, self.W)))
        assert out.shape == (embed_dim, self.H // 4, self.W // 4)
        assert jnp.all(jnp.isfinite(out))

    def test_custom_activation_is_a_static_field(self):
        layer = ConvPatchEmbed(3, 8, 16, act_layer=jax.nn.gelu, key=KEY)
        assert layer.act is jax.nn.gelu
        assert layer.act not in jax.tree_util.tree_leaves(layer)
        assert jnp.all(jnp.isfinite(layer(jr.normal(KEY, (3, self.H, self.W)))))

    def test_odd_spatial_dimensions_use_convolution_output_shape(self):
        layer = ConvPatchEmbed(3, 4, 8, key=KEY)
        x = jr.normal(KEY, (3, 65, 67))

        assert layer(x).shape == (8, 17, 17)

    @LOW_PRECISION
    def test_dtype_preserved(self, dtype):
        layer = _cast_floating(ConvPatchEmbed(3, 8, 16, key=KEY), dtype)
        out = layer(jr.normal(KEY, (3, self.H, self.W)).astype(dtype))
        assert out.dtype == dtype
        assert jnp.all(jnp.isfinite(out))


# PatchMerging


class TestPatchMerging:
    DIM = 16
    SEQLEN = 64  # 8×8 grid

    @pytest.mark.parametrize(
        ("kwargs", "seqlen", "expected"),
        [
            # Output channels default to twice the input width.
            ({}, SEQLEN, (SEQLEN // 4, 2 * DIM)),
            ({"out_dim": 24}, SEQLEN, (SEQLEN // 4, 24)),
            # The expansion ratio only sizes the hidden width.
            ({"ratio": 2.0}, SEQLEN, (SEQLEN // 4, 2 * DIM)),
            ({}, 144, (36, 2 * DIM)),
        ],
        ids=["default", "out_dim", "ratio", "larger_grid"],
    )
    def test_halves_the_token_grid(self, kwargs, seqlen, expected):
        layer = PatchMerging(self.DIM, key=KEY, **kwargs)
        out = layer(jr.normal(KEY, (seqlen, self.DIM)))
        assert out.shape == expected
        assert jnp.all(jnp.isfinite(out))
        out_dim = kwargs.get("out_dim", 2 * self.DIM)
        hidden = int(out_dim * kwargs.get("ratio", 4.0))
        assert layer.conv1.conv.out_channels == hidden

    def test_conv_types_are_single_conv_block(self):
        layer = PatchMerging(self.DIM, key=KEY)
        assert isinstance(layer.conv1, SingleConvBlock)
        assert isinstance(layer.conv2, SingleConvBlock)
        assert isinstance(layer.conv3, SingleConvBlock)

    def test_projection_is_normalized_without_activation(self):
        """MLLA/VSSD end PatchMerging with ConvLayer(kernel_size=1,
        act_func=None) and its default BatchNorm, here GroupNorm."""
        layer = PatchMerging(self.DIM, key=KEY)
        out = layer(jr.normal(KEY, (self.SEQLEN, self.DIM)))

        assert isinstance(layer.conv3.norm, eqx.nn.GroupNorm)
        assert isinstance(layer.conv3.act, eqx.nn.Identity)
        assert jnp.any(out < 0)

    @LOW_PRECISION
    def test_dtype_preserved(self, dtype):
        layer = _cast_floating(PatchMerging(self.DIM, key=KEY), dtype)
        out = layer(jr.normal(KEY, (self.SEQLEN, self.DIM)).astype(dtype))
        assert out.dtype == dtype
        assert jnp.all(jnp.isfinite(out))


# SEPatchMerging


class TestSEPatchMerging:
    IN_CHANNELS = 16
    OUT_CHANNELS = 32
    H, W = 8, 8

    @pytest.mark.parametrize(
        ("out_channels", "kwargs", "hidden", "groups"),
        [
            # Groups are the largest power-of-two divisor up to norm_max_group.
            (OUT_CHANNELS, {}, 64, [32, 32, 32]),
            (IN_CHANNELS, {}, 64, [16, 32, 32]),
            (OUT_CHANNELS, {"expansion_ratio": 2.0}, 32, [32, 32, 32]),
            (OUT_CHANNELS, {"act_layer": jax.nn.gelu}, 64, [32, 32, 32]),
            (OUT_CHANNELS, {"norm_max_group": 16}, 64, [16, 16, 16]),
        ],
        ids=["default", "same_channels", "expansion_ratio", "gelu", "norm_max_group"],
    )
    def test_halves_spatial_dims(self, out_channels, kwargs, hidden, groups):
        layer = SEPatchMerging(self.IN_CHANNELS, out_channels, key=KEY, **kwargs)
        out = layer(jr.normal(KEY, (self.IN_CHANNELS, self.H, self.W)))
        assert out.shape == (out_channels, self.H // 2, self.W // 2)
        assert jnp.all(jnp.isfinite(out))
        assert layer.conv1.out_channels == hidden
        # SHViT's reducing convolution is depthwise (model/shvit.py line 74).
        assert layer.conv2.weight.shape == (hidden, 1, 3, 3)
        assert _group_norm_groups(layer) == groups

    def test_custom_activation_is_a_static_field(self):
        layer = SEPatchMerging(
            self.IN_CHANNELS, self.OUT_CHANNELS, act_layer=jax.nn.gelu, key=KEY
        )
        assert layer.act is jax.nn.gelu
        assert layer.act not in jax.tree_util.tree_leaves(layer)

    @LOW_PRECISION
    def test_dtype_preserved(self, dtype):
        layer = _cast_floating(
            SEPatchMerging(self.IN_CHANNELS, self.OUT_CHANNELS, key=KEY), dtype
        )
        out = layer(jr.normal(KEY, (self.IN_CHANNELS, self.H, self.W)).astype(dtype))
        assert out.dtype == dtype
        assert jnp.all(jnp.isfinite(out))


# get_patch


class TestGetPatch:
    @pytest.mark.parametrize(
        "name, expected",
        [
            ("patchembedding", PatchEmbedding),
            ("convpatchembed", ConvPatchEmbed),
            ("patchmerging", PatchMerging),
            ("sepatchmerging", SEPatchMerging),
        ],
    )
    def test_string_resolution(self, name, expected):
        assert get_patch(name) is expected

    def test_unknown_string_raises(self):
        with pytest.raises(ValueError, match="unknown module string"):
            get_patch("nonexistent_patch")
