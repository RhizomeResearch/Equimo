"""Tests for meristax.vision.layers.convolution."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from meristax.vision.layers.convolution import (
    C3,
    UIB,
    ATConv,
    ATConvBlock,
    C2f,
    C3k,
    C3k2,
    ConvBottleneck,
    DoubleConvBlock,
    DSConv,
    FasterNetBlock,
    FreeNetBlock,
    GenericGhostModule,
    GhostBottleneck,
    GLUConv,
    IFormerBlock,
    IFormerStem,
    MBConv,
    PartialConv2d,
    S2Mixer,
    ShiftFFN,
    ShiftNeck,
    SingleConvBlock,
    Stem,
    _adaptive_avg_pool1d,
    get_conv,
)
from support.jaxpr import assert_prng_free_jaxpr

KEY = jr.PRNGKey(0)
IN_CHANNELS = 16
OUT_CHANNELS = 32
H, W = 16, 16


class TestConvolutionLayers:
    @pytest.mark.parametrize(
        "cls, kwargs",
        [
            (
                SingleConvBlock,
                {"in_channels": IN_CHANNELS, "out_channels": OUT_CHANNELS},
            ),
            (DoubleConvBlock, {"channels": IN_CHANNELS}),
            (
                Stem,
                {
                    "in_channels": 3,
                    "embed_dim": IN_CHANNELS,
                    "img_size": 32,
                    "patch_size": 4,
                },
            ),
            (ConvBottleneck, {"in_channels": IN_CHANNELS, "out_channels": IN_CHANNELS}),
            (C2f, {"in_channels": IN_CHANNELS, "out_channels": IN_CHANNELS}),
            (C3k, {"in_channels": IN_CHANNELS, "out_channels": IN_CHANNELS}),
            (C3, {"in_channels": IN_CHANNELS, "out_channels": IN_CHANNELS}),
            (C3k2, {"in_channels": IN_CHANNELS, "out_channels": IN_CHANNELS}),
            (MBConv, {"in_channels": IN_CHANNELS, "out_channels": OUT_CHANNELS}),
            (DSConv, {"in_channels": IN_CHANNELS, "out_channels": OUT_CHANNELS}),
            (
                UIB,
                {
                    "in_channels": IN_CHANNELS,
                    "out_channels": OUT_CHANNELS,
                    "start_dw_kernel_size": 3,
                    "middle_dw_kernel_size": 3,
                },
            ),
            (IFormerStem, {"in_channels": 3, "out_channels": IN_CHANNELS}),
            (IFormerBlock, {"channels": IN_CHANNELS}),
            (
                GenericGhostModule,
                {"in_channels": IN_CHANNELS, "out_channels": OUT_CHANNELS},
            ),
            (
                GhostBottleneck,
                {
                    "in_channels": IN_CHANNELS,
                    "mid_channels": IN_CHANNELS * 2,
                    "out_channels": OUT_CHANNELS,
                },
            ),
            (PartialConv2d, {"channels": IN_CHANNELS, "n_dim": 4}),
            (FasterNetBlock, {"channels": IN_CHANNELS}),
            (GLUConv, {"channels": IN_CHANNELS, "hidden_channels": IN_CHANNELS * 2}),
            (ATConv, {"channels": IN_CHANNELS}),
            (ATConvBlock, {"channels": IN_CHANNELS}),
            (S2Mixer, {"channels": IN_CHANNELS}),
            (ShiftNeck, {"channels": IN_CHANNELS}),
            (ShiftFFN, {"channels": IN_CHANNELS}),
            (FreeNetBlock, {"channels": IN_CHANNELS}),
        ],
    )
    def test_output_shape_and_finite(self, cls, kwargs):
        key = KEY
        model = cls(**kwargs, key=key)

        # Determine input shape
        if cls in (Stem, IFormerStem):
            x = jr.normal(key, (3, 32, 32))
        elif cls == PartialConv2d:
            x = jr.normal(key, (IN_CHANNELS, H, W))
        else:
            in_c = (
                kwargs.get("in_channels")
                or kwargs.get("channels")
                or kwargs.get("dim")
                or IN_CHANNELS
            )
            x = jr.normal(key, (in_c, H, W))

        assert_prng_free_jaxpr(lambda value: model(value, key=key, inference=True), x)
        out = model(x, key=key, inference=True)

        if cls == Stem:
            # Stem flattens to (seqlen, dim)
            expected_patches = (32 // 4) ** 2
            assert out.shape == (expected_patches, IN_CHANNELS)
        elif cls == ShiftNeck:
            assert out.shape == x.shape
        else:
            # For most others, spatial dims might change depending on stride
            pass

        assert jnp.all(jnp.isfinite(out))

    def test_registry(self):
        assert get_conv("singleconvblock") is SingleConvBlock
        assert get_conv("doubleconvblock") is DoubleConvBlock
        assert get_conv("stem") is Stem

    @pytest.mark.parametrize("fuse", [False, True])
    def test_mbconv_none_activation_is_identity(self, fuse):
        x = jr.normal(KEY, (IN_CHANNELS, H, W))
        outs = [
            MBConv(IN_CHANNELS, OUT_CHANNELS, act_layer=act, fuse=fuse, key=KEY)(
                x, inference=True
            )
            for act in (None, lambda value: value)
        ]

        assert outs[0].shape == (OUT_CHANNELS, H, W)
        assert jnp.array_equal(outs[0], outs[1])

    @pytest.mark.parametrize(
        "make_block,expected_norms",
        [
            (lambda: MBConv(64, 64, norm_max_group=4, fuse=False, key=KEY), 3),
            (lambda: MBConv(64, 64, norm_max_group=4, fuse=True, key=KEY), 2),
            (lambda: DSConv(64, 64, norm_max_group=4, key=KEY), 2),
        ],
        ids=["mbconv", "fused-mbconv", "dsconv"],
    )
    def test_caps_every_group_norm(self, make_block, expected_norms):
        block = eqx.filter_eval_shape(make_block)
        norms = [
            leaf
            for leaf in jax.tree_util.tree_leaves(
                block, is_leaf=lambda node: isinstance(node, eqx.nn.GroupNorm)
            )
            if isinstance(leaf, eqx.nn.GroupNorm)
        ]

        assert len(norms) == expected_norms
        assert all(norm.groups == 4 for norm in norms)

    def test_mbconv_se_squeezes_like_torchvision_mobilenetv3(self):
        # torchvision v0.20.1 mobilenetv3.py L96: _make_divisible(72 // 4, 8)
        # rounds 18 to 16, below 90% of 18, so it steps up to 24.
        block = eqx.filter_eval_shape(
            lambda: MBConv(24, 40, mid_channels=72, se=True, key=KEY)
        )

        assert block.se_conv.fc1.weight.shape == (24, 72, 1, 1)
        assert block.se_conv.fc2.weight.shape == (72, 24, 1, 1)

    @pytest.mark.parametrize("fuse", [False, True])
    def test_mbconv_se_gates_the_activated_expansion(self, fuse):
        """torchvision v0.20.1 mobilenetv3.py L81-97: the SE follows the
        depthwise activation; it squeezes with a ReLU and gates with
        Hardsigmoid, relu6(x + 3) / 6."""
        block = MBConv(IN_CHANNELS, OUT_CHANNELS, se=True, fuse=fuse, key=KEY)
        x = jr.normal(jr.PRNGKey(1), (IN_CHANNELS, H, W))

        if fuse:
            expanded = block.spatial_conv(x, inference=True)
        else:
            expanded = block.depth_conv(
                block.inverted_conv(x, inference=True), inference=True
            )
        expanded = jax.nn.relu6(expanded)
        se = block.se_conv
        pooled = expanded.mean(axis=(1, 2))
        hidden = jax.nn.relu(se.fc1.weight[:, :, 0, 0] @ pooled + se.fc1.bias[:, 0, 0])
        gate = jax.nn.relu6(
            se.fc2.weight[:, :, 0, 0] @ hidden + se.fc2.bias[:, 0, 0] + 3
        )
        expected = block.point_conv(expanded * (gate / 6)[:, None, None])

        np.testing.assert_allclose(
            block(x, inference=True), expected, rtol=1e-5, atol=1e-5
        )

    def test_low_precision(self):
        model = SingleConvBlock(IN_CHANNELS, OUT_CHANNELS, key=KEY)
        model = jax.tree_util.tree_map(
            lambda leaf: (
                leaf.astype(jnp.bfloat16) if eqx.is_inexact_array(leaf) else leaf
            ),
            model,
        )
        x = jr.normal(KEY, (IN_CHANNELS, H, W)).astype(jnp.bfloat16)
        out = model(x, inference=True)
        assert out.dtype == jnp.bfloat16
        assert jnp.all(jnp.isfinite(out))

    def test_ghostnet_fusion(self):
        from meristax.vision.layers.convolution import (
            finalize_ghostnet,
            update_ghostnet,
        )

        model = GhostBottleneck(IN_CHANNELS, IN_CHANNELS * 2, OUT_CHANNELS, key=KEY)

        # Test update_ghostnet
        fused_model = update_ghostnet(model)
        assert isinstance(fused_model, GhostBottleneck)

        # Test finalize_ghostnet
        final_model = finalize_ghostnet(model)
        assert final_model.inference is True

        x = jr.normal(KEY, (IN_CHANNELS, H, W))
        out = final_model(x, inference=True)
        assert out.shape[0] == OUT_CHANNELS


def _torch_adaptive_avg_pool1d(x: np.ndarray, output_size: int) -> np.ndarray:
    """torch.nn.AdaptiveAvgPool1d window rule (ATen AdaptivePooling.h)."""
    length = x.shape[-1]
    windows = [
        (
            math.floor(i * length / output_size),
            math.ceil((i + 1) * length / output_size),
        )
        for i in range(output_size)
    ]
    return np.stack([x[..., a:b].mean(axis=-1) for a, b in windows], axis=-1)


def test_atconv_pool_on_fewer_positions_than_outputs_repeats_and_overlaps():
    # Windows for L=4, n=9: [0,1) [0,1) [0,2) [1,2) [1,3) [2,3) [2,4) [3,4) [3,4).
    pooled = _adaptive_avg_pool1d(jnp.arange(4, dtype=jnp.float32)[None], 9)

    np.testing.assert_array_equal(
        pooled, [[0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.0]]
    )


@pytest.mark.parametrize(
    "length, output_size",
    [(1, 9), (4, 9), (9, 9), (10, 9), (49, 9), (64, 25), (3136, 9)],
)
def test_atconv_pool_matches_torch_adaptive_avg_pool1d(length, output_size):
    x = np.asarray(jr.normal(KEY, (3, length)))

    np.testing.assert_allclose(
        _adaptive_avg_pool1d(jnp.asarray(x), output_size),
        _torch_adaptive_avg_pool1d(x, output_size),
        rtol=1e-6,
        atol=1e-6,
    )


def test_atconv_pool_keeps_bfloat16():
    x = jr.normal(KEY, (3, 49)).astype(jnp.bfloat16)

    assert _adaptive_avg_pool1d(x, 9).dtype == jnp.bfloat16


# price112/Attentive-Convolution@ffbc46d models/AttNet.py:171-172:
# glu_hidden_features = int(2 * int(dim * exp_rate) / 3).
@pytest.mark.parametrize(
    "channels, exp_rate, glu_hidden", [(64, 2.0, 85), (64, 4.0, 170), (40, 8.0, 213)]
)
def test_atconv_block_glu_is_two_thirds_of_the_expanded_width(
    channels, exp_rate, glu_hidden
):
    block = eqx.filter_eval_shape(
        lambda: ATConvBlock(channels, exp_rate=exp_rate, key=KEY)
    )
    assert block.channel_mixer.conv1.weight.shape[:2] == (2 * glu_hidden, channels)
    assert block.channel_mixer.conv2.weight.shape[:2] == (channels, glu_hidden)


@pytest.mark.parametrize("height, width", [(1, 1), (2, 2), (2, 3), (7, 7)])
def test_atconv_accepts_maps_smaller_than_kernel_area(height, width):
    layer = ATConv(IN_CHANNELS, key=KEY)
    x = jr.normal(KEY, (IN_CHANNELS, height, width))

    assert_prng_free_jaxpr(lambda value: layer(value, inference=True), x)
    out = jax.jit(lambda value: layer(value, inference=True))(x)

    assert out.shape == x.shape
    assert jnp.all(jnp.isfinite(out))
