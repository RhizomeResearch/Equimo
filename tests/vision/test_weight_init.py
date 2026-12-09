"""Random initialization of the convolutional and hybrid vision backbones.

Expected values come from each family's reference init (see
``meristax.core.layers.weight_init``): ``trunc_normal_(std=0.02)``, whose
absolute bounds never bind, so draws are normal(0.02); PyTorch's default
``uniform(+-1 / sqrt(fan_in))``; ``kaiming_normal_(mode="fan_out")`` with std
``sqrt(2 / (out_channels * prod(kernel)))``; torchvision's normal(0.01)
MobileNetV3 linears; SHViT's bias-free ``Conv2d_BN`` and the zeroed norm
weights of its ``bn_weight_init=0``; and EfficientViT's ``zero_last_gamma``.
"""

import math

import equinox as eqx
import jax
import jax.random as jr
import numpy as np
import pytest

import meristax.vision.models as mxvm
from meristax.vision.layers.attention import LowFormerBlock, RFAttentionBlock
from meristax.vision.layers.convolution import DSConv, MBConv
from meristax.vision.layers.downsample import PWSEDownsampler
from meristax.vision.layers.squeeze_excite import SEModule

KEY = jr.PRNGKey(0)
NUM_CLASSES = 100
# Relative tolerance on sample standard deviations pooled over at least a few
# thousand entries.
STD_RTOL = 0.05
CONV_TYPES = (eqx.nn.Conv, eqx.nn.ConvTranspose)


def _layers(tree, types):
    def is_layer(node):
        return isinstance(node, types)

    return [node for node in jax.tree.leaves(tree, is_leaf=is_layer) if is_layer(node)]


def _pooled(arrays) -> np.ndarray:
    return np.concatenate([np.ravel(np.asarray(array)) for array in arrays])


def _assert_normal_002_with_zero_biases(layers) -> None:
    weights = _pooled(layer.weight for layer in layers)
    assert weights.size > 5000
    np.testing.assert_allclose(np.std(weights), 0.02, rtol=STD_RTOL)
    # A normal puts about 4.6% of its draws beyond two standard deviations; a
    # uniform of the same std puts none there.
    assert np.mean(np.abs(weights) > 2 * 0.02) > 0.03
    for layer in layers:
        if layer.bias is not None:
            np.testing.assert_array_equal(layer.bias, 0.0)


def _assert_pytorch_default(conv) -> None:
    fan_in = math.prod(conv.weight.shape[1:])
    bound = 1.0 / math.sqrt(fan_in)
    assert np.abs(np.asarray(conv.weight)).max() <= bound
    if conv.bias is not None:
        bias = np.asarray(conv.bias)
        assert np.abs(bias).max() <= bound
        assert np.any(bias != 0.0)


TRUNC_NORMAL_FAMILIES = {
    "convnext": lambda key: mxvm.ConvNeXt(
        depths=[1, 1], dims=[32, 64], num_classes=NUM_CLASSES, key=key
    ),
    "convnextv2": lambda key: mxvm.ConvNeXt(
        depths=[1, 1],
        dims=[32, 64],
        use_grn=True,
        layer_scale_init_value=None,
        num_classes=NUM_CLASSES,
        key=key,
    ),
    "iformer": lambda key: mxvm.IFormer(
        in_channels=3,
        modules=["iformerblock"],
        module_kwargs=[{"kernel_size": 3, "expand_ratio": 2}],
        downsamplers=["iformerstem"],
        downsampler_kwargs=[{}],
        dims=[32],
        depths=[1],
        num_classes=NUM_CLASSES,
        key=key,
    ),
    "attnet": lambda key: mxvm.AttNet(
        in_channels=3,
        dims=[32, 64],
        depths=[1, 1],
        exp_rates=[2, 2],
        kernel_sizes=[3, 3],
        num_classes=NUM_CLASSES,
        key=key,
    ),
    "lowformer": lambda key: mxvm.LowFormer(
        in_channels=3,
        widths=[16, 32, 64],
        depths=[1, 2, 1],
        att_strides=[1, 1, 1],
        block_types=["conv", "conv", "attention"],
        num_classes=NUM_CLASSES,
        key=key,
    ),
    "reduceformer": lambda key: mxvm.ReduceFormer(
        in_channels=3,
        widths=[16, 32, 64],
        depths=[1, 2, 1],
        block_types=["conv", "conv", "attention"],
        head_dim=8,
        num_classes=NUM_CLASSES,
        key=key,
    ),
}


@pytest.mark.parametrize("family", sorted(TRUNC_NORMAL_FAMILIES))
def test_trunc_normal_families_draw_every_layer_from_normal_002(family):
    model = TRUNC_NORMAL_FAMILIES[family](KEY)
    layers = _layers(model, (eqx.nn.Linear, *CONV_TYPES))

    _assert_normal_002_with_zero_biases(layers)
    # No layer keeps the default draw: each one's spread follows the reference
    # std rather than 1 / sqrt(3 * fan_in).
    for layer in layers:
        if layer.weight.size >= 1000:
            np.testing.assert_allclose(np.std(layer.weight), 0.02, rtol=0.15)


TIMM_FAMILIES = {
    "fastervit": lambda key: mxvm.FasterViT(
        img_size=64,
        in_channels=3,
        dim=16,
        in_dim=8,
        num_heads=2,
        hat=True,
        depths=[1, 1, 2],
        window_size=2,
        ct_size=1,
        num_classes=NUM_CLASSES,
        key=key,
    ),
    "mlla": lambda key: mxvm.Mlla(
        img_size=32,
        in_channels=3,
        dim=16,
        depths=[1, 1],
        num_heads=[1, 2],
        num_classes=NUM_CLASSES,
        key=key,
    ),
    "vssd": lambda key: mxvm.Vssd(
        img_size=32,
        in_channels=3,
        dim=16,
        d_state=8,
        depths=[1, 1],
        num_heads=[1, 2],
        attentions_layers=("mamba2mixer", "attention"),
        num_classes=NUM_CLASSES,
        key=key,
    ),
}


@pytest.mark.parametrize("family", sorted(TIMM_FAMILIES))
def test_timm_families_redraw_linears_and_keep_default_convolutions(family):
    model = TIMM_FAMILIES[family](KEY)

    _assert_normal_002_with_zero_biases(_layers(model, eqx.nn.Linear))
    convs = _layers(model, eqx.nn.Conv)
    assert convs
    for conv in convs:
        _assert_pytorch_default(conv)


def test_mobilenetv3_follows_torchvision_init():
    model = mxvm.MobileNetv3(
        in_channels=3,
        layers_config=[(16, 64, 3, 2, True, "relu"), (32, 96, 5, 1, True, "relu")],
        last_channels=256,
        num_classes=NUM_CLASSES,
        key=KEY,
    )

    convs = _layers(model, eqx.nn.Conv)
    # Each convolution's weight divided by its kaiming fan-out std is a unit
    # normal.
    standardized = _pooled(
        np.asarray(conv.weight)
        / math.sqrt(2.0 / (conv.weight.shape[0] * math.prod(conv.weight.shape[2:])))
        for conv in convs
    )
    assert standardized.size > 5000
    np.testing.assert_allclose(np.std(standardized), 1.0, rtol=STD_RTOL)
    for conv in convs:
        if conv.bias is not None:
            np.testing.assert_array_equal(conv.bias, 0.0)
    np.testing.assert_allclose(np.std(model.classifier.weight), 0.01, rtol=STD_RTOL)
    np.testing.assert_array_equal(model.classifier.bias, 0.0)


def test_shvit_follows_the_conv2d_bn_init():
    model = mxvm.SHViT(
        in_channels=3,
        dim=[16, 32],
        pdim=[4, 8],
        qk_dim=[4, 4],
        depths=[1, 1],
        block_type=["s", "s"],
        num_classes=NUM_CLASSES,
        key=KEY,
    )

    blocks = [block for chunk in model.blocks for block in chunk.blocks]
    for block in blocks:
        np.testing.assert_array_equal(block.conv.module.layers[1].weight, 0.0)
        np.testing.assert_array_equal(block.mixer.module.proj.layers[2].weight, 0.0)
        np.testing.assert_array_equal(block.ffn.conv1.norm.weight, 1.0)
        np.testing.assert_array_equal(block.ffn.conv2.norm.weight, 0.0)
    downsampler = model.blocks[0].downsample
    assert isinstance(downsampler, PWSEDownsampler)
    for depthwise, ffn in (
        (downsampler.conv1, downsampler.conv2),
        (downsampler.conv3, downsampler.conv4),
    ):
        np.testing.assert_array_equal(depthwise.module.norm.weight, 1.0)
        np.testing.assert_array_equal(ffn.conv2.norm.weight, 0.0)
    np.testing.assert_allclose(np.std(model.head.weight), 0.02, rtol=STD_RTOL)
    np.testing.assert_array_equal(model.head.bias, 0.0)

    # Every official convolution is a bias-free Conv2d_BN, except the SE ones
    # (timm's SqueezeExcite), which keep PyTorch's default bias.
    se_convs = _layers(_layers(model, SEModule), eqx.nn.Conv)
    assert se_convs
    for conv in se_convs:
        _assert_pytorch_default(conv)
    se_ids = {id(conv) for conv in se_convs}
    convs = [conv for conv in _layers(model, eqx.nn.Conv) if id(conv) not in se_ids]
    assert any(conv.bias is not None for conv in convs)
    for conv in convs:
        if conv.bias is not None:
            np.testing.assert_array_equal(conv.bias, 0.0)


def _is_zero(norm) -> bool:
    return bool(np.all(np.asarray(norm.weight) == 0.0))


def _keeps_shape(branch) -> bool:
    """Whether ``branch`` maps its input to an output of the same shape.

    LowFormer (``backbone.py`` at 661dd34, lines 102 and 130) and ReduceFormer
    (DL4AGX ``backbone.py`` at 9f7b291, lines 221 and 240) wrap exactly these
    blocks in ``ResidualBlock(..., IdentityLayer())``: the stride-1 blocks that
    keep the width. ``zero_last_gamma`` zeroes only those.
    """
    convs = [conv for conv in _layers(branch, eqx.nn.Conv)]
    first, last = convs[0], branch.point_conv.conv
    unstrided = all(stride == 1 for conv in convs for stride in conv.stride)
    return unstrided and first.in_channels == last.out_channels


def test_lowformer_zeroes_the_last_norm_of_residual_mbconvs_only():
    model = TRUNC_NORMAL_FAMILIES["lowformer"](KEY)

    blocks = _layers(model.blocks, LowFormerBlock)
    assert blocks
    assert all(_is_zero(block.local.point_conv.norm) for block in blocks)
    locals_ = {id(block.local) for block in blocks}
    branches = [
        m
        for m in _layers((model.input_stem, model.blocks), MBConv)
        if id(m) not in locals_
    ]
    expected = [_keeps_shape(branch) for branch in branches]
    # The stem block and the second stage-1 MBConv keep their shape; the
    # stride-2 MBConvs that open a stage do not.
    assert set(expected) == {False, True}
    assert [_is_zero(branch.point_conv.norm) for branch in branches] == expected


@pytest.mark.parametrize("residual", [False, True])
def test_reduceformer_zeroes_the_last_norm_of_residual_branches_only(residual):
    model = mxvm.ReduceFormer(
        in_channels=3,
        widths=[16, 32, 64],
        depths=[1, 2, 1],
        block_types=["conv", "conv", "attention"],
        head_dim=8,
        # The default builds the reference's shortcuts.
        **({} if residual else {"residual": False}),
        num_classes=NUM_CLASSES,
        key=KEY,
    )

    blocks = _layers(model.blocks, RFAttentionBlock)
    assert blocks
    assert all(_is_zero(block.local_module.point_conv.norm) for block in blocks)
    locals_ = {id(block.local_module) for block in blocks}
    branches = [
        m
        for m in _layers((model.block_stem, model.blocks), (MBConv, DSConv))
        if id(m) not in locals_
    ]
    shape_keeping = [_keeps_shape(branch) for branch in branches]
    assert set(shape_keeping) == {False, True}
    # The reference wraps every shape-keeping block in an identity shortcut
    # (DL4AGX reduceformer/backbone.py lines 221 and 240 at 9f7b2910).
    expected = [residual and keeps for keeps in shape_keeping]
    assert [_is_zero(branch.point_conv.norm) for branch in branches] == expected
