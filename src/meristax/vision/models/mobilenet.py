__all__ = ["MobileNetv3", "mobilenetv3_large", "mobilenetv3_small"]


from collections.abc import Sequence

import equinox as eqx
import jax.random as jr
from einops import reduce
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core._prng import fold_in_for_mode, split_for_mode
from meristax.core.factory import build_model_variant
from meristax.core.intermediates import intermediate_indices
from meristax.core.layers._apply import _apply_linear
from meristax.core.layers.activation import get_act
from meristax.core.layers.weight_init import init_weights
from meristax.registry import register_model
from meristax.vision.layers.convolution import MBConv, SingleConvBlock

MNLayerConfig = tuple[int, int, int, int, bool, str]


@register_model("mobilenetv3", modality="vision")
class MobileNetv3(eqx.Module):
    """MobileNetV3 image classifier built from MBConv layer configurations."""

    conv1: SingleConvBlock
    layers: tuple[MBConv, ...]
    dropout: eqx.nn.Dropout
    classifier: eqx.nn.Linear

    def __init__(
        self,
        in_channels: int,
        layers_config: list[MNLayerConfig],
        *,
        last_channels: int = 1280,
        num_classes: int | None = 1000,
        dropout: float = 0.0,
        key: PRNGKeyArray,
        **kwargs,
    ):
        key_conv1, key_init, key_clf = jr.split(key, 3)

        self.conv1 = SingleConvBlock(
            in_channels,
            layers_config[0][0],
            kernel_size=3,
            stride=2,
            act_layer="hard_swish",
            key=key_conv1,
        )
        self.layers = tuple(
            MBConv(
                in_channels=in_c,
                out_channels=layers_config[i + 1][0]
                if i + 1 < len(layers_config)
                else last_channels,
                mid_channels=mid_c,
                kernel_size=k,
                stride=s,
                se=se,
                act_layer=(get_act(act), get_act(act), None),
                residual=True,
                key=jr.fold_in(key, i),
            )
            for i, (in_c, mid_c, k, s, se, act) in enumerate(layers_config)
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
        self.conv1, self.layers, self.classifier = init_weights(
            (self.conv1, self.layers, self.classifier),
            "torchvision_mobilenet",
            key=key_init,
        )

    def features(
        self,
        x: Float[Array, "..."],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "..."]:
        key_conv1, key_layers = split_for_mode(key, 2, inference=inference)

        x = self.conv1(x, inference=inference, key=key_conv1)
        for i, layer in enumerate(self.layers):
            x = layer(
                x,
                inference=inference,
                key=fold_in_for_mode(key_layers, i, inference=inference),
            )

        return x

    def intermediate_features(
        self,
        x: Float[Array, "..."],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        indices: Sequence[int] | None = None,
        n_last_blocks: int | None = None,
    ) -> tuple[Float[Array, "..."], ...]:
        """Return selected native stem/layer outputs."""

        total = len(self.layers) + 1
        wanted = intermediate_indices(
            total, indices=indices, n_last_blocks=n_last_blocks
        )
        key_conv1, key_layers = split_for_mode(key, 2, inference=inference)
        outputs = []

        x = self.conv1(x, inference=inference, key=key_conv1)
        if 0 in wanted:
            outputs.append(x)
        for i, layer in enumerate(self.layers, start=1):
            x = layer(
                x,
                inference=inference,
                key=fold_in_for_mode(key_layers, i - 1, inference=inference),
            )
            if i in wanted:
                outputs.append(x)

        return tuple(outputs)

    def __call__(
        self,
        x: Float[Array, "..."],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "..."]:
        key_f, key_d = split_for_mode(key, 2, inference=inference)

        x = self.features(x, inference=inference, key=key_f)
        x = reduce(x, "c h w -> c", "mean")
        x = self.dropout(x, inference=inference, key=key_d)
        x = _apply_linear(self.classifier, x, key=key, inference=inference)

        return x


_MOBILENET_BASE_CFG: dict = {
    "in_channels": 3,
}

_MOBILENET_REGISTRY: dict[str, tuple[dict, dict]] = {
    "mobilenetv3_small": (
        _MOBILENET_BASE_CFG,
        {
            "layers_config": [
                (16, 16, 3, 2, True, "relu"),
                (24, 72, 3, 2, False, "relu"),
                (24, 88, 3, 1, False, "relu"),
                (40, 96, 5, 2, True, "hard_swish"),
                (40, 240, 5, 1, True, "hard_swish"),
                (40, 240, 5, 1, True, "hard_swish"),
                (48, 120, 5, 1, True, "hard_swish"),
                (48, 144, 5, 1, True, "hard_swish"),
                (96, 288, 5, 2, True, "hard_swish"),
                (96, 576, 5, 1, True, "hard_swish"),
                (96, 576, 5, 1, True, "hard_swish"),
            ],
        },
    ),
    "mobilenetv3_large": (
        _MOBILENET_BASE_CFG,
        {
            "layers_config": [
                (16, 16, 3, 1, False, "relu"),
                (24, 64, 3, 2, False, "relu"),
                (24, 72, 3, 1, False, "relu"),
                (40, 72, 5, 2, True, "relu"),
                (40, 120, 5, 1, True, "relu"),
                (40, 120, 5, 1, True, "relu"),
                (80, 240, 3, 2, False, "hard_swish"),
                (80, 200, 3, 1, False, "hard_swish"),
                (80, 184, 3, 1, False, "hard_swish"),
                (80, 184, 3, 1, False, "hard_swish"),
                (112, 480, 3, 1, True, "hard_swish"),
                (112, 672, 3, 1, True, "hard_swish"),
                (160, 672, 5, 2, True, "hard_swish"),
                (160, 960, 5, 1, True, "hard_swish"),
                (160, 960, 5, 1, True, "hard_swish"),
            ],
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
    """MobileNetV3-Small — 11 MBConv blocks, last_channels 1280."""
    return _build_mobilenet("mobilenetv3_small", **kwargs)


def mobilenetv3_large(**kwargs) -> MobileNetv3:
    """MobileNetV3-Large — 15 MBConv blocks, last_channels 1280."""
    return _build_mobilenet("mobilenetv3_large", **kwargs)
