__all__ = [
    "AttNet",
    "attnet_s",
    "attnet_t1",
    "attnet_t2",
    "attnet_t3",
    "attnet_t4",
    "attnet_xs",
    "attnet_xxs",
]

from collections.abc import Callable, Sequence

import equinox as eqx
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core._prng import split_for_mode
from meristax.core.factory import build_model_variant
from meristax.core.intermediates import intermediate_indices
from meristax.core.layers._apply import _apply_linear
from meristax.core.layers.activation import get_act
from meristax.core.layers.generic import BlockChunk
from meristax.core.layers.norm import get_norm
from meristax.core.layers.weight_init import init_weights
from meristax.registry import register_model
from meristax.utils import make_drop_path_schedule
from meristax.vision.layers import get_layer

from ._features import _run_stages


@register_model("attnet", modality="vision")
class AttNet(eqx.Module):
    """Attentive-convolution image classifier built from ATConv stages[1].

    Follows the official AttNet (price112/Attentive-Convolution at ffbc46d,
    ``models/AttNet.py``): a stem of two bias-free stride-2 3x3 convolutions
    with ``act_layer`` between them, a bias-free stride-2 3x3 convolution
    before every later stage, ``ATConvBlock`` stages, then global average
    pooling, a LayerNorm and the linear head. The ``attnet_*`` presets are its
    ``model_configs`` and have its parameter counts. GroupNorm stands in for
    the BatchNorm of the stem and downsamplers.

    References:
        [1]: Yu, et al., 2025. https://arxiv.org/abs/2510.20092
    """

    blocks: tuple[BlockChunk, ...]
    norm: eqx.Module
    head: eqx.nn.Linear | eqx.nn.Identity

    def __init__(
        self,
        in_channels: int,
        *,
        dims: Sequence[int] = (64, 128, 256, 512),
        depths: Sequence[int] = (2, 2, 6, 2),
        exp_rates: Sequence[int] = (4, 4, 4, 4),
        kernel_sizes: Sequence[int] = (5, 5, 5, 5),
        conv_bias: bool = True,
        use_layer_scale: bool = True,
        glu_dwconv: Sequence[bool] = (True, True, True, True),
        glu_norm: Sequence[bool] = (True, True, True, True),
        drop_path_rate: float = 0.0,
        dropout: float = 0.0,
        drop_path_uniform: bool = False,
        act_layer: str | Callable = "exactgelu",
        norm_layer: str | type[eqx.Module] = "layernorm",
        num_classes: int | None = 1000,
        eps=1e-5,
        key: PRNGKeyArray,
        **kwargs,
    ):
        key_blk, key_head, key_init = jr.split(key, 3)

        depth = sum(depths)

        act_layer = get_act(act_layer)
        norm_layer = get_norm(norm_layer)

        dpr = make_drop_path_schedule(
            drop_path_rate, [depth], uniform=drop_path_uniform
        )

        blocks = []
        _bc_dim = [in_channels, *dims[:-1]]
        for i, _k in enumerate(jr.split(key_blk, len(dims))):
            blocks.append(
                BlockChunk(
                    depth=depths[i],
                    in_channels=_bc_dim[i],
                    out_channels=dims[i],
                    module="atconvblock",
                    module_kwargs={
                        "channels": dims[i],
                        "kernel_size": kernel_sizes[i],
                        "exp_rate": exp_rates[i],
                        "act_layer": act_layer,
                        "glu_norm": glu_norm[i],
                        "glu_dwconv": glu_dwconv[i],
                        "use_bias": conv_bias,
                        "dropout": dropout,
                        "use_layer_scale": use_layer_scale,
                    },
                    downsampler="convnormdownsampler",
                    # The official stem runs act_layer between its two strided
                    # convolutions; the later downsamplers have none.
                    downsampler_kwargs=(
                        {"mode": "double", "act_layer": act_layer}
                        if i == 0
                        else {"mode": "simple"}
                    ),
                    drop_path=dpr[sum(depths[:i]) : sum(depths[: i + 1])],
                    layer_resolver=get_layer,
                    key=_k,
                )
            )
        self.blocks = tuple(blocks)

        self.norm = norm_layer(dims[-1], eps=eps)
        self.head = (
            eqx.nn.Linear(dims[-1], num_classes, key=key_head)
            if num_classes is not None and num_classes > 0
            else eqx.nn.Identity()
        )
        # The official _init_weights draws every convolution and linear weight
        # from trunc_normal_(std=0.02) with zero biases.
        self.blocks, self.head = init_weights(
            (self.blocks, self.head), "trunc_normal", key=key_init
        )

    def features(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ) -> Float[Array, "num_classes"]:  # noqa: F821
        key_blocks = split_for_mode(key, len(self.blocks), inference=inference)
        x, _ = _run_stages(self.blocks, x, key_blocks, inference=inference)
        return x

    def intermediate_features(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        indices: Sequence[int] | None = None,
        n_last_blocks: int | None = None,
        **kwargs,
    ) -> tuple[Float[Array, "channels height width"], ...]:
        """Return selected native stage outputs."""

        wanted = intermediate_indices(
            len(self.blocks),
            indices=indices,
            n_last_blocks=n_last_blocks,
        )
        key_blocks = split_for_mode(key, len(self.blocks), inference=inference)
        _, outputs = _run_stages(
            self.blocks, x, key_blocks, inference=inference, indices=wanted
        )
        return outputs

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ) -> Float[Array, "num_classes"]:  # noqa: F821
        x = self.features(x, inference=inference, key=key)
        x = self.norm(x.mean((1, 2)))
        x = _apply_linear(self.head, x, key=key, inference=inference)

        return x


_ATTNET_BASE_CFG: dict = {
    "in_channels": 3,
    "exp_rates": [8, 8, 4, 4],
    "glu_dwconv": [True, True, True, True],
    "kernel_sizes": [3, 3, 3, 3],
}

_ATTNET_REGISTRY: dict[str, tuple[dict, dict]] = {
    "attnet_xxs": (
        _ATTNET_BASE_CFG,
        {
            "depths": [2, 2, 4, 2],
            "dims": [32, 64, 128, 240],
            "glu_norm": [False, False, False, False],
            "drop_path_rate": 0.02,
            "use_layer_scale": False,
        },
    ),
    "attnet_xs": (
        _ATTNET_BASE_CFG,
        {
            "depths": [2, 2, 7, 2],
            "dims": [40, 80, 160, 320],
            "glu_norm": [False, False, False, False],
            "drop_path_rate": 0.02,
            "use_layer_scale": True,
        },
    ),
    "attnet_s": (
        _ATTNET_BASE_CFG,
        {
            "depths": [2, 3, 10, 3],
            "dims": [40, 80, 160, 320],
            "glu_norm": [False, False, False, False],
            "drop_path_rate": 0.1,
            "use_layer_scale": False,
        },
    ),
    "attnet_t1": (
        _ATTNET_BASE_CFG,
        {
            "depths": [2, 3, 12, 3],
            "dims": [48, 96, 224, 384],
            "drop_path_rate": 0.1,
        },
    ),
    "attnet_t2": (
        _ATTNET_BASE_CFG,
        {
            "depths": [3, 3, 16, 3],
            "dims": [64, 128, 288, 512],
            "drop_path_rate": 0.2,
        },
    ),
    "attnet_t3": (
        _ATTNET_BASE_CFG,
        {
            "depths": [4, 4, 26, 4],
            "dims": [72, 144, 320, 576],
            "drop_path_rate": 0.4,
        },
    ),
    "attnet_t4": (
        _ATTNET_BASE_CFG,
        {
            "depths": [5, 5, 28, 5],
            "dims": [96, 192, 384, 768],
            "drop_path_rate": 0.5,
        },
    ),
}


def _build_attnet(
    variant: str,
    pretrained: bool = False,
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    **overrides,
) -> AttNet:
    return build_model_variant(
        AttNet,
        _ATTNET_REGISTRY,
        variant,
        pretrained=pretrained,
        inference_mode=inference_mode,
        key=key,
        pretrained_label="AttNet",
        **overrides,
    )


def attnet_xxs(**kwargs) -> AttNet:
    """AttNet-XXS — 32→240 dims, depths [2,2,4,2], drop_path 0.02."""
    return _build_attnet("attnet_xxs", **kwargs)


def attnet_xs(**kwargs) -> AttNet:
    """AttNet-XS — 40→320 dims, depths [2,2,7,2], drop_path 0.02."""
    return _build_attnet("attnet_xs", **kwargs)


def attnet_s(**kwargs) -> AttNet:
    """AttNet-S — 40→320 dims, depths [2,3,10,3], drop_path 0.1."""
    return _build_attnet("attnet_s", **kwargs)


def attnet_t1(**kwargs) -> AttNet:
    """AttNet-T1 — 48→384 dims, depths [2,3,12,3], drop_path 0.1."""
    return _build_attnet("attnet_t1", **kwargs)


def attnet_t2(**kwargs) -> AttNet:
    """AttNet-T2 — 64→512 dims, depths [3,3,16,3], drop_path 0.2."""
    return _build_attnet("attnet_t2", **kwargs)


def attnet_t3(**kwargs) -> AttNet:
    """AttNet-T3 — 72→576 dims, depths [4,4,26,4], drop_path 0.4."""
    return _build_attnet("attnet_t3", **kwargs)


def attnet_t4(**kwargs) -> AttNet:
    """AttNet-T4 — 96→768 dims, depths [5,5,28,5], drop_path 0.5."""
    return _build_attnet("attnet_t4", **kwargs)
