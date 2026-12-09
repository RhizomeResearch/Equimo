"""MobileNetV3 against torchvision's ``mobilenetv3.py`` at v0.20.1.

The parameter counts are the ``num_params`` torchvision publishes for its
ImageNet weights (lines 302 and 346); GroupNorm, which replaces BatchNorm,
has as many parameters.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.vision.models as mxvm
from meristax.vision.models.mobilenet import InvertedResidual
from support.parameters import num_parameters

KEY = jr.PRNGKey(0)


@pytest.mark.parametrize(
    ("factory", "expected_parameters", "features_shape"),
    [
        # The last convolution widens the last block's 96 or 160 channels six
        # times (lines 176-177) at stride 32.
        (mxvm.mobilenetv3_small, 2_542_856, (576, 7, 7)),
        (mxvm.mobilenetv3_large, 5_483_032, (960, 7, 7)),
    ],
    ids=["small", "large"],
)
def test_mobilenetv3_presets_match_torchvision(
    factory, expected_parameters, features_shape
):
    model = eqx.filter_eval_shape(lambda: factory(key=KEY))

    features = eqx.filter_eval_shape(
        lambda m, x: m.features(x, inference=True), model, jnp.zeros((3, 224, 224))
    )
    logits = eqx.filter_eval_shape(
        lambda m, x: m(x, inference=True), model, jnp.zeros((3, 224, 224))
    )

    assert num_parameters(model) == expected_parameters
    assert features.shape == features_shape
    assert logits.shape == (1000,)


def test_mobilenetv3_classifier_dropout_needs_a_key_in_training():
    model = mxvm.MobileNetv3(
        in_channels=3,
        layers_config=[(8, 3, 8, 8, False, "relu", 1)],
        last_channels=16,
        num_classes=4,
        key=KEY,
    )
    x = jr.normal(KEY, (3, 16, 16))

    # torchvision's classifier drops 20% of the hidden features (line 125).
    assert model.dropout.p == 0.2
    assert not jnp.allclose(
        model(x, key=jr.PRNGKey(1), inference=False),
        model(x, key=jr.PRNGKey(2), inference=False),
    )
    with pytest.raises(ValueError, match="PRNG key is required"):
        model(x, inference=False)


def _conv_norm(block, x, *, stride=1, groups=1):
    """``block``'s convolution with torchvision's symmetric ``(k - 1) // 2``
    padding (``Conv2dNormActivation``), then its norm."""
    weight = block.conv.weight
    pad = (weight.shape[-1] - 1) // 2
    out = jax.lax.conv_general_dilated(
        x[None],
        weight,
        window_strides=(stride, stride),
        padding=((pad, pad), (pad, pad)),
        feature_group_count=groups,
    )[0]
    return block.norm(out)


@pytest.mark.parametrize(
    ("row", "act", "se_channels"),
    [
        # An expanding stride-2 block: _make_divisible(64 // 4, 8) = 16.
        ((16, 3, 64, 24, True, "hard_swish", 2), jax.nn.hard_swish, 16),
        # A residual block that does not expand: _make_divisible(16 // 4, 8)
        # = 8, its minimum.
        ((16, 5, 16, 16, True, "relu", 1), jax.nn.relu, 8),
    ],
    ids=["expand-stride2", "no-expand-residual"],
)
def test_inverted_residual_follows_torchvision_order(row, act, se_channels):
    in_channels, _, mid_channels, out_channels, _, _, stride = row
    block = InvertedResidual(*row, key=KEY)
    x = jr.normal(jr.PRNGKey(1), (in_channels, 8, 8))

    # torchvision's InvertedResidual (lines 52-114): expansion only when it
    # widens, depthwise convolution then activation, squeeze-and-excite on
    # the activated output (fc1 -> ReLU -> fc2 -> hardsigmoid, ops/misc.py
    # lines 224-260), a linear projection, and a residual at stride 1 with
    # equal widths.
    out = x if block.expand_conv is None else act(_conv_norm(block.expand_conv, x))
    out = act(_conv_norm(block.depth_conv, out, stride=stride, groups=mid_channels))
    scale = jnp.mean(out, axis=(1, 2), keepdims=True)
    scale = block.se.fc2(jax.nn.relu(block.se.fc1(scale)))
    out = _conv_norm(block.project_conv, out * jax.nn.hard_sigmoid(scale))
    if stride == 1 and in_channels == out_channels:
        out = out + x

    assert (block.expand_conv is None) == (mid_channels == in_channels)
    assert block.se.fc1.out_channels == se_channels
    assert jnp.allclose(block(x), out, rtol=1e-5, atol=1e-5)
