__all__ = ["MobileNetv3", "mobilenetv3_large", "mobilenetv3_small"]


from collections.abc import Sequence

import equinox as eqx
import jax
import jax.random as jr
from einops import reduce
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core._prng import split_for_mode
from meristax.core.factory import build_model_variant
from meristax.core.intermediates import intermediate_indices
from meristax.core.layers._apply import _apply_linear
from meristax.core.layers.weight_init import init_weights
from meristax.registry import register_model
from meristax.utils import make_divisible
from meristax.vision.layers.convolution import SingleConvBlock
from meristax.vision.layers.squeeze_excite import SEModule

# One row of torchvision's inverted residual table, in its column order:
# (in_channels, kernel_size, expanded_channels, out_channels, use_se,
# activation, stride).
MNLayerConfig = tuple[int, int, int, int, bool, str, int]


class InvertedResidual(eqx.Module):
    """MobileNetV3 bottleneck block.

    torchvision's ``InvertedResidual`` (``torchvision/models/mobilenetv3.py``
    at v0.20.1, lines 52-114): a pointwise expansion, skipped when the block
    does not expand, a depthwise convolution, a squeeze-and-excite on the
    activated depthwise output, and a linear pointwise projection, with a
    residual connection when the block keeps the stride and the width. The
    convolutions have no bias and pad symmetrically.
    """

    residual: bool = eqx.field(static=True)

    expand_conv: SingleConvBlock | None
    depth_conv: SingleConvBlock
    se: SEModule | None
    project_conv: SingleConvBlock

    def __init__(
        self,
        in_channels: int,
        kernel_size: int,
        mid_channels: int,
        out_channels: int,
        se: bool,
        act_layer: str,
        stride: int,
        *,
        key: PRNGKeyArray,
    ):
        key_expand, key_depth, key_se, key_project = jr.split(key, 4)
        self.residual = stride == 1 and in_channels == out_channels
        self.expand_conv = (
            SingleConvBlock(
                in_channels,
                mid_channels,
                kernel_size=1,
                padding=0,
                use_bias=False,
                act_layer=act_layer,
                key=key_expand,
            )
            if mid_channels != in_channels
            else None
        )
        self.depth_conv = SingleConvBlock(
            mid_channels,
            mid_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=(kernel_size - 1) // 2,
            groups=mid_channels,
            use_bias=False,
            act_layer=act_layer,
            key=key_depth,
        )
        self.se = (
            SEModule(
                mid_channels,
                rd_channels=make_divisible(mid_channels // 4, 8),
                act_layer="hard_sigmoid",
                key=key_se,
            )
            if se
            else None
        )
        self.project_conv = SingleConvBlock(
            mid_channels,
            out_channels,
            kernel_size=1,
            padding=0,
            use_bias=False,
            key=key_project,
        )

    def __call__(
        self, x: Float[Array, "channels height width"]
    ) -> Float[Array, "out_channels new_height new_width"]:
        out = x if self.expand_conv is None else self.expand_conv(x)
        out = self.depth_conv(out)
        if self.se is not None:
            out = self.se(out)
        out = self.project_conv(out)
        return out + x if self.residual else out


@register_model("mobilenetv3", modality="vision")
class MobileNetv3(eqx.Module):
    """MobileNetV3 image classifier[1], as torchvision builds it.

    ``layers_config`` rows follow torchvision's inverted residual table
    (``torchvision/models/mobilenetv3.py`` at v0.20.1, lines 223-269). A
    stride-2 hardswish stem feeds the blocks, then a 1x1 hardswish convolution
    widens the last block's output six times; the classifier is a
    ``last_channels`` hidden linear layer with hardswish and dropout, then the
    output linear layer (lines 156-195). BatchNorm is replaced by GroupNorm.
    The convolutional trunk is deterministic: ``key`` and ``inference`` only
    drive the classifier dropout.

    The presets are torchvision's default tables. Its ``width_mult`` and
    ``reduced_tail`` variants can be written as ``layers_config`` rows and
    ``last_channels``, but its ``dilated`` segmentation variant (lines 82-89
    and 227) cannot: blocks have no dilation. torchvision's ``classifier[0]``
    is ``pre_logits`` here, as timm's ``conv_head``: it stays when
    ``num_classes`` is 0, so headless models return ``last_channels``
    features, and only ``classifier`` is tagged as the head.

    References:
        [1]: Howard, et al., 2019. https://arxiv.org/abs/1905.02244
    """

    conv1: SingleConvBlock
    layers: tuple[InvertedResidual, ...]
    lastconv: SingleConvBlock
    pre_logits: eqx.nn.Linear
    dropout: eqx.nn.Dropout
    classifier: eqx.nn.Linear | eqx.nn.Identity

    def __init__(
        self,
        in_channels: int,
        layers_config: Sequence[MNLayerConfig],
        *,
        last_channels: int = 1280,
        num_classes: int | None = 1000,
        dropout: float = 0.2,
        key: PRNGKeyArray,
        **kwargs,
    ):
        key_conv1, key_layers, key_lastconv, key_pre_logits, key_clf, key_init = (
            jr.split(key, 6)
        )

        self.conv1 = SingleConvBlock(
            in_channels,
            layers_config[0][0],
            kernel_size=3,
            stride=2,
            padding=1,
            use_bias=False,
            act_layer="hard_swish",
            key=key_conv1,
        )
        self.layers = tuple(
            InvertedResidual(*row, key=layer_key)
            for row, layer_key in zip(
                layers_config, jr.split(key_layers, len(layers_config))
            )
        )
        lastconv_channels = 6 * layers_config[-1][3]
        self.lastconv = SingleConvBlock(
            layers_config[-1][3],
            lastconv_channels,
            kernel_size=1,
            padding=0,
            use_bias=False,
            act_layer="hard_swish",
            key=key_lastconv,
        )
        self.pre_logits = eqx.nn.Linear(
            lastconv_channels, last_channels, key=key_pre_logits
        )
        self.dropout = eqx.nn.Dropout(dropout)
        self.classifier = (
            eqx.nn.Linear(last_channels, num_classes, key=key_clf)
            if num_classes is not None and num_classes > 0
            else eqx.nn.Identity()
        )
        # torchvision's MobileNetV3 draws convolutions from
        # kaiming_normal_(mode="fan_out") and linear weights from normal(0.01),
        # with zero biases.
        (
            self.conv1,
            self.layers,
            self.lastconv,
            self.pre_logits,
            self.classifier,
        ) = init_weights(
            (self.conv1, self.layers, self.lastconv, self.pre_logits, self.classifier),
            "torchvision_mobilenet",
            key=key_init,
        )

    def features(
        self,
        x: Float[Array, "..."],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "..."]:
        x = self.conv1(x)
        for layer in self.layers:
            x = layer(x)
        return self.lastconv(x)

    def intermediate_features(
        self,
        x: Float[Array, "..."],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        indices: Sequence[int] | None = None,
        n_last_blocks: int | None = None,
    ) -> tuple[Float[Array, "..."], ...]:
        """Return selected native stem, block and last-convolution outputs."""

        stages = (self.conv1, *self.layers, self.lastconv)
        wanted = intermediate_indices(
            len(stages), indices=indices, n_last_blocks=n_last_blocks
        )
        outputs = []
        for i, stage in enumerate(stages):
            x = stage(x)
            if i in wanted:
                outputs.append(x)

        return tuple(outputs)

    def __call__(
        self,
        x: Float[Array, "..."],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "..."]:
        _, key_dropout = split_for_mode(key, 2, inference=inference)

        x = self.features(x)
        x = reduce(x, "c h w -> c", "mean")
        x = _apply_linear(self.pre_logits, x, key=key, inference=inference)
        x = self.dropout(jax.nn.hard_swish(x), inference=inference, key=key_dropout)
        x = _apply_linear(self.classifier, x, key=key, inference=inference, site=1)

        return x


_MOBILENET_BASE_CFG: dict = {
    "in_channels": 3,
}

# torchvision/models/mobilenetv3.py at v0.20.1, lines 232-265.
_MOBILENET_REGISTRY: dict[str, tuple[dict, dict]] = {
    "mobilenetv3_small": (
        _MOBILENET_BASE_CFG,
        {
            "layers_config": [
                (16, 3, 16, 16, True, "relu", 2),
                (16, 3, 72, 24, False, "relu", 2),
                (24, 3, 88, 24, False, "relu", 1),
                (24, 5, 96, 40, True, "hard_swish", 2),
                (40, 5, 240, 40, True, "hard_swish", 1),
                (40, 5, 240, 40, True, "hard_swish", 1),
                (40, 5, 120, 48, True, "hard_swish", 1),
                (48, 5, 144, 48, True, "hard_swish", 1),
                (48, 5, 288, 96, True, "hard_swish", 2),
                (96, 5, 576, 96, True, "hard_swish", 1),
                (96, 5, 576, 96, True, "hard_swish", 1),
            ],
            "last_channels": 1024,
        },
    ),
    "mobilenetv3_large": (
        _MOBILENET_BASE_CFG,
        {
            "layers_config": [
                (16, 3, 16, 16, False, "relu", 1),
                (16, 3, 64, 24, False, "relu", 2),
                (24, 3, 72, 24, False, "relu", 1),
                (24, 5, 72, 40, True, "relu", 2),
                (40, 5, 120, 40, True, "relu", 1),
                (40, 5, 120, 40, True, "relu", 1),
                (40, 3, 240, 80, False, "hard_swish", 2),
                (80, 3, 200, 80, False, "hard_swish", 1),
                (80, 3, 184, 80, False, "hard_swish", 1),
                (80, 3, 184, 80, False, "hard_swish", 1),
                (80, 3, 480, 112, True, "hard_swish", 1),
                (112, 3, 672, 112, True, "hard_swish", 1),
                (112, 5, 672, 160, True, "hard_swish", 2),
                (160, 5, 960, 160, True, "hard_swish", 1),
                (160, 5, 960, 160, True, "hard_swish", 1),
            ],
            "last_channels": 1280,
        },
    ),
}


def _build_mobilenet(
    variant: str,
    pretrained: bool = False,
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    **overrides,
) -> MobileNetv3:
    return build_model_variant(
        MobileNetv3,
        _MOBILENET_REGISTRY,
        variant,
        pretrained=pretrained,
        inference_mode=inference_mode,
        key=key,
        pretrained_label="MobileNetV3",
        **overrides,
    )


def mobilenetv3_small(**kwargs) -> MobileNetv3:
    """MobileNetV3-Small: 11 inverted residual blocks, 2,542,856 parameters."""
    return _build_mobilenet("mobilenetv3_small", **kwargs)


def mobilenetv3_large(**kwargs) -> MobileNetv3:
    """MobileNetV3-Large: 15 inverted residual blocks, 5,483,032 parameters."""
    return _build_mobilenet("mobilenetv3_large", **kwargs)
