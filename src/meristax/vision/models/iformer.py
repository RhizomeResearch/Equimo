__all__ = [
    "IFormer",
    "iformer_l",
    "iformer_l_faster",
    "iformer_m",
    "iformer_m_faster",
    "iformer_s",
    "iformer_t",
]

from collections.abc import Callable, Sequence

import equinox as eqx
import jax.random as jr
from jaxtyping import PRNGKeyArray

from meristax.core.factory import build_model_variant
from meristax.core.layers.activation import get_act
from meristax.core.layers.generic import BlockChunk
from meristax.core.layers.norm import get_norm
from meristax.core.layers.weight_init import init_weights
from meristax.registry import register_model
from meristax.utils import make_drop_path_schedule
from meristax.vision.layers import get_layer
from meristax.vision.models._features import DenseStageFeatures


@register_model("iformer", modality="vision")
class IFormer(DenseStageFeatures, eqx.Module):
    """iFormer mobile ConvNet/transformer hybrid classifier assembled from staged chunks [1].

    References:
        [1]: Zheng, 2025. iFormer: Integrating ConvNet and Transformer for Mobile
        Application. ICLR. https://arxiv.org/abs/2501.15369
    """

    blocks: tuple[BlockChunk, ...]
    dropout: eqx.nn.Dropout
    norm: type[eqx.Module]
    head: eqx.nn.Linear | eqx.nn.Identity

    def __init__(
        self,
        in_channels: int,
        *,
        modules: Sequence[str | type[eqx.Module] | None] = (None, None, None, None),
        module_kwargs: Sequence[dict] = ({}, {}, {}, {}),
        downsamplers: Sequence[str | type[eqx.Module] | None] = (
            None,
            None,
            None,
            None,
        ),
        downsampler_kwargs: Sequence[dict] = ({}, {}, {}, {}),
        downsample_last: bool = False,
        dims: Sequence[int] = (64, 128, 256, 512),
        depths: Sequence[int] = (2, 2, 6, 2),
        dropout: float = 0.0,
        drop_path_rate: float = 0.0,
        drop_path_uniform: bool = False,
        act_layer: str | Callable = "gelu",
        norm_layer: str | type[eqx.Module] = "layernorm",
        num_classes: int | None = 1000,
        eps=1e-5,
        init_values: float | None = None,
        key: PRNGKeyArray,
        **kwargs,
    ):
        key_init, key_blk, key_head = jr.split(key, 3)

        depth = sum(depths)

        act_layer = get_act(act_layer)
        norm_layer = get_norm(norm_layer)
        resolved_modules: list[type[eqx.Module] | None] = [
            get_layer(module) if module is not None else None for module in modules
        ]
        downsamplers = [get_layer(b) if b is not None else None for b in downsamplers]

        universal_kwargs = {"act_layer": act_layer}

        dpr = make_drop_path_schedule(
            drop_path_rate, [depth], uniform=drop_path_uniform
        )

        blocks = []
        _bc_dim = [in_channels, *dims[:-1]]
        block_keys = jr.split(key_blk, len(dims))
        for i, _k in enumerate(block_keys):
            has_ds = downsamplers[i] is not None
            block_dim = _bc_dim[i] if (has_ds and downsample_last) else dims[i]
            mod_kw = universal_kwargs | module_kwargs[i]
            module = resolved_modules[i]
            if module is not None:
                axis_key = (
                    "channels" if module.__name__.lower() == "iformerblock" else "dim"
                )
                mod_kw = mod_kw | {axis_key: block_dim}
            ds_kw = universal_kwargs | downsampler_kwargs[i]
            blocks.append(
                BlockChunk(
                    depth=depths[i],
                    in_channels=_bc_dim[i],
                    out_channels=dims[i],
                    module=module,
                    module_kwargs=mod_kw,
                    downsampler=downsamplers[i],
                    downsampler_kwargs=ds_kw,
                    downsampler_needs_key=has_ds,
                    downsample_last=downsample_last,
                    drop_path=dpr[sum(depths[:i]) : sum(depths[: i + 1])],
                    init_values=init_values,
                    key=_k,
                )
            )
        self.blocks = tuple(blocks)

        self.dropout = eqx.nn.Dropout(p=dropout)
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


_IFORMER_BASE_CFG: dict = {
    "in_channels": 3,
    "modules": [
        "iformerblock",
        "iformerblock",
        "iformerblock",
        "shmablock",
        "iformerblock",
        "shmablock",
    ],
    "downsamplers": [
        "iformerstem",
        "convnormdownsampler",
        "convnormdownsampler",
        None,
        None,
        "convnormdownsampler",
    ],
    "downsampler_kwargs": [{}, {}, {}, {}, {}, {}],
    "downsample_last": False,
}

_IFORMER_REGISTRY: dict[str, tuple[dict, dict]] = {
    "iformer_t": (
        _IFORMER_BASE_CFG,
        {
            "dims": [32, 64, 128, 128, 128, 256],
            "depths": [2, 2, 6, 3, 1, 2],
            "module_kwargs": [
                {"kernel_size": 7, "expand_ratio": 3.0},
                {"kernel_size": 7, "expand_ratio": 3.0},
                {"kernel_size": 7, "expand_ratio": 3.0},
                {
                    "num_heads": 1,
                    "head_dim_reduce_ratio": 2,
                    "attn_ratio": 1.0,
                    "ffn_ratio": 2.0,
                },
                {"kernel_size": 7, "expand_ratio": 3.0},
                {
                    "num_heads": 1,
                    "head_dim_reduce_ratio": 4,
                    "attn_ratio": 1.0,
                    "ffn_ratio": 2.0,
                },
            ],
        },
    ),
    "iformer_s": (
        _IFORMER_BASE_CFG,
        {
            "dims": [32, 64, 176, 176, 176, 320],
            "depths": [2, 2, 9, 3, 1, 2],
            "module_kwargs": [
                {"kernel_size": 7, "expand_ratio": 4.0},
                {"kernel_size": 7, "expand_ratio": 4.0},
                {"kernel_size": 7, "expand_ratio": 4.0},
                {
                    "num_heads": 1,
                    "head_dim_reduce_ratio": 2,
                    "attn_ratio": 1.0,
                    "ffn_ratio": 3.0,
                },
                {"kernel_size": 7, "expand_ratio": 4.0},
                {
                    "num_heads": 1,
                    "head_dim_reduce_ratio": 4,
                    "attn_ratio": 1.0,
                    "ffn_ratio": 3.0,
                },
            ],
        },
    ),
    "iformer_m": (
        _IFORMER_BASE_CFG,
        {
            "dims": [48, 96, 192, 192, 192, 384],
            "depths": [2, 2, 9, 4, 1, 2],
            "module_kwargs": [
                {"kernel_size": 7, "expand_ratio": 4.0},
                {"kernel_size": 7, "expand_ratio": 4.0},
                {"kernel_size": 7, "expand_ratio": 4.0},
                {
                    "num_heads": 1,
                    "head_dim_reduce_ratio": 2,
                    "attn_ratio": 1.0,
                    "ffn_ratio": 3.0,
                },
                {"kernel_size": 7, "expand_ratio": 4.0},
                {
                    "num_heads": 1,
                    "head_dim_reduce_ratio": 4,
                    "attn_ratio": 1.0,
                    "ffn_ratio": 3.0,
                },
            ],
        },
    ),
    # TODO: share windowing to avoid intermediate resizes
    "iformer_m_faster": (
        _IFORMER_BASE_CFG,
        {
            "dims": [48, 96, 192, 192, 192, 384],
            "depths": [2, 2, 9, 4, 1, 2],
            "module_kwargs": [
                {"kernel_size": 7, "expand_ratio": 4.0},
                {"kernel_size": 7, "expand_ratio": 4.0},
                {"kernel_size": 7, "expand_ratio": 4.0},
                {
                    "num_heads": 1,
                    "head_dim_reduce_ratio": 2,
                    "attn_ratio": 1.0,
                    "ffn_ratio": 3.0,
                    "window_size": 16,
                },
                {"kernel_size": 7, "expand_ratio": 4.0},
                {
                    "num_heads": 1,
                    "head_dim_reduce_ratio": 4,
                    "attn_ratio": 1.0,
                    "ffn_ratio": 3.0,
                },
            ],
        },
    ),
    "iformer_l": (
        _IFORMER_BASE_CFG,
        {
            "dims": [48, 96, 256, 256, 256, 384],
            "depths": [2, 2, 8, 8, 1, 2],
            "module_kwargs": [
                {"kernel_size": 7, "expand_ratio": 4.0},
                {"kernel_size": 7, "expand_ratio": 4.0},
                {"kernel_size": 7, "expand_ratio": 4.0},
                {
                    "num_heads": 1,
                    "head_dim_reduce_ratio": 2,
                    "attn_ratio": 1.0,
                    "ffn_ratio": 3.0,
                },
                {"kernel_size": 7, "expand_ratio": 4.0},
                {
                    "num_heads": 1,
                    "head_dim_reduce_ratio": 4,
                    "attn_ratio": 1.0,
                    "ffn_ratio": 3.0,
                },
            ],
        },
    ),
    # TODO: share windowing to avoid intermediate resizes
    "iformer_l_faster": (
        _IFORMER_BASE_CFG,
        {
            "dims": [48, 96, 256, 256, 256, 384],
            "depths": [2, 2, 8, 8, 1, 2],
            "module_kwargs": [
                {"kernel_size": 7, "expand_ratio": 4.0},
                {"kernel_size": 7, "expand_ratio": 4.0},
                {"kernel_size": 7, "expand_ratio": 4.0},
                {
                    "num_heads": 1,
                    "head_dim_reduce_ratio": 2,
                    "attn_ratio": 1.0,
                    "ffn_ratio": 3.0,
                    "window_size": 16,
                },
                {"kernel_size": 7, "expand_ratio": 4.0},
                {
                    "num_heads": 1,
                    "head_dim_reduce_ratio": 4,
                    "attn_ratio": 1.0,
                    "ffn_ratio": 3.0,
                },
            ],
        },
    ),
}


def _build_iformer(
    variant: str,
    pretrained: bool = False,
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    **overrides,
) -> IFormer:
    return build_model_variant(
        IFormer,
        _IFORMER_REGISTRY,
        variant,
        pretrained=pretrained,
        inference_mode=inference_mode,
        key=key,
        pretrained_label="IFormer",
        **overrides,
    )


def iformer_t(**kwargs) -> IFormer:
    """IFormer-T — 32→256 dims, depths [2,2,6,3,1,2], expand_ratio 3.0."""
    return _build_iformer("iformer_t", **kwargs)


def iformer_s(**kwargs) -> IFormer:
    """IFormer-S — 32→320 dims, depths [2,2,9,3,1,2], expand_ratio 4.0."""
    return _build_iformer("iformer_s", **kwargs)


def iformer_m(**kwargs) -> IFormer:
    """IFormer-M — 48→384 dims, depths [2,2,9,4,1,2], expand_ratio 4.0."""
    return _build_iformer("iformer_m", **kwargs)


def iformer_m_faster(**kwargs) -> IFormer:
    """IFormer-M (faster) — same as iformer_m with window_size=16 in stage 3."""
    return _build_iformer("iformer_m_faster", **kwargs)


def iformer_l(**kwargs) -> IFormer:
    """IFormer-L — 48→384 dims, depths [2,2,8,8,1,2], expand_ratio 4.0."""
    return _build_iformer("iformer_l", **kwargs)


def iformer_l_faster(**kwargs) -> IFormer:
    """IFormer-L (faster) — same as iformer_l with window_size=16 in stage 3."""
    return _build_iformer("iformer_l_faster", **kwargs)
