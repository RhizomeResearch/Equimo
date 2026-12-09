__all__ = [
    "ReduceFormer",
    "reduceformer_backbone_b1",
    "reduceformer_backbone_b2",
    "reduceformer_backbone_b3",
]

from collections.abc import Callable, Sequence
from typing import Literal

import equinox as eqx
import jax
import jax.random as jr
from einops import reduce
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
from meristax.vision.layers.attention import RFAttentionBlock
from meristax.vision.layers.convolution import (
    DSConv,
    MBConv,
    SingleConvBlock,
    zero_last_norm,
)

from ._features import _run_stages


def _make_reduceformer_chunk(
    block_type: Literal["conv", "attention"],
    in_channels: int,
    out_channels: int,
    depth: int,
    *,
    key: PRNGKeyArray,
    stride: int = 1,
    expand_ratio: float = 1.0,
    fuse_mbconv: bool = False,
    norm_layer,
    act_layer,
    norm_max_group: int = 32,
    dropout: float = 0.0,
    drop_path: float | list[float] = 0.0,
    residual: bool = True,
    # attention-only params
    head_dim: int = 32,
    heads_ratio: float = 1.0,
    scales: tuple[int, ...] = (5,),
) -> BlockChunk:
    is_ds = expand_ratio == 1.0
    if block_type == "conv":
        block_cls = DSConv if is_ds else MBConv
        mkw: dict = {
            "in_channels": [in_channels] + [out_channels] * max(depth - 1, 0),
            "out_channels": out_channels,
            "stride": [stride] + [1] * max(depth - 1, 0),
            "use_bias": False,
            "norm_layer": norm_layer,
            "norm_max_group": norm_max_group,
            "act_layer": (act_layer, None) if is_ds else (act_layer, act_layer, None),
            "dropout": dropout,
            "residual": residual,
        }
        if not is_ds:
            mkw["expand_ratio"] = expand_ratio
            mkw["fuse"] = fuse_mbconv
        return BlockChunk(
            depth=depth,
            module=block_cls,
            module_kwargs=mkw,
            drop_path=drop_path,
            key=key,
        )
    else:  # attention
        return BlockChunk(
            depth=depth,
            in_channels=in_channels,
            out_channels=out_channels,
            module=RFAttentionBlock,
            module_kwargs={
                "in_channels": out_channels,
                "head_dim": head_dim,
                "heads_ratio": heads_ratio,
                "scales": scales,
                "rfattn_norm_layer": norm_layer,
                "norm_max_group": norm_max_group,
                "expand_ratio": expand_ratio,
                "mbconv_norm_layers": (None, None, norm_layer),
                "mbconv_act_layers": (act_layer, act_layer, None),
                "fuse_mbconv": fuse_mbconv,
                "context_drop": dropout,
                "local_drop": dropout,
            },
            downsampler=MBConv,
            downsampler_kwargs={
                "stride": 2,
                "expand_ratio": expand_ratio,
                "norm_layer": (None, None, norm_layer),
                "norm_max_group": norm_max_group,
                "act_layer": (act_layer, act_layer, None),
                "use_bias": (True, True, False),
                "dropout": dropout,
                "fuse": fuse_mbconv,
                "residual": False,
            },
            downsampler_needs_key=True,
            downsample_last=False,
            drop_path=drop_path,
            key=key,
        )


def _zero_residual_norms[T](tree: T) -> T:
    """Zero the last norm of every residual MBConv and DSConv in ``tree``.

    These are the blocks with ``residual`` set and the local MBConv of each
    residual ``RFAttentionBlock``, whose residual the block adds. ReduceFormer
    trains with EfficientViT's ``train_cls_model.py`` (at 5375cf9, lines 24-25
    and 70-74), whose ``zero_last_gamma`` zeroes them
    (``efficientvit/apps/utils/init.py`` lines 48-66).
    """

    def is_branch(module) -> bool:
        return isinstance(module, (MBConv, DSConv, RFAttentionBlock)) and (
            module.residual
        )

    def zero(module):
        if isinstance(module, RFAttentionBlock) and module.residual:
            return eqx.tree_at(
                lambda b: b.local_module, module, zero_last_norm(module.local_module)
            )
        return zero_last_norm(module) if is_branch(module) else module

    return jax.tree.map(zero, tree, is_leaf=is_branch)


@register_model("reduceformer", modality="vision")
class ReduceFormer(eqx.Module):
    """ReduceFormer image classifier with convolutional and RF-attention stages.

    ``norm_max_group`` caps the group count of every GroupNorm. ``residual``
    (default ``True``) adds an identity shortcut to every stem block and every
    stride-1 convolutional-stage block that keeps its width, as the official
    backbone wraps them in ``ResidualBlock`` (NVIDIA/DL4AGX
    ``Models/ReduceFormer/reduceformer/backbone.py`` lines 221 and 240 at
    9f7b2910); ``RFAttentionBlock`` stages are residual either way.
    """

    conv_stem: SingleConvBlock
    block_stem: eqx.Module
    blocks: tuple[eqx.Module, ...]
    head: eqx.nn.Linear | eqx.nn.Identity

    def __init__(
        self,
        in_channels: int,
        widths: list[int],
        depths: list[int],
        block_types: list[Literal["conv", "attention"]],
        *,
        key: PRNGKeyArray,
        head_dim: int = 32,
        expand_ratio: float = 4.0,
        norm_layer: str | type[eqx.Module] = "groupnorm",
        norm_max_group: int = 32,
        act_layer: str | Callable = "hard_swish",
        fuse_mbconv: bool = False,
        num_classes: int | None = 1000,
        dropout: float = 0.0,
        drop_path_rate: float = 0.0,
        drop_path_uniform: bool = False,
        residual: bool = True,
        **kwargs,
    ):
        if not len(widths) == len(depths) == len(block_types):
            raise ValueError(
                "`widths`, `depths`, `strides`, and `expand_ratios` and `block_types` must have the same lengths."
            )

        key_stem, key_head, *key_blocks, key_init = jr.split(key, 3 + len(depths))

        depth = sum(depths)

        dpr = make_drop_path_schedule(
            drop_path_rate, [depth], uniform=drop_path_uniform
        )

        act_layer = get_act(act_layer)
        norm_layer = get_norm(norm_layer)

        width_stem = widths.pop(0)
        depth_stem = depths.pop(0)
        block_type_stem = block_types.pop(0)
        key_block_stem = key_blocks.pop(0)
        dpr_stem = 0.0

        self.conv_stem = SingleConvBlock(
            in_channels=in_channels,
            out_channels=width_stem,
            kernel_size=3,
            stride=2,
            padding="SAME",
            use_bias=False,
            norm_layer=norm_layer,
            norm_max_group=norm_max_group,
            act_layer=act_layer,
            key=key_stem,
        )
        self.block_stem = _make_reduceformer_chunk(
            block_type_stem,
            width_stem,
            width_stem,
            depth_stem,
            stride=1,
            expand_ratio=1.0,
            norm_layer=norm_layer,
            act_layer=act_layer,
            norm_max_group=norm_max_group,
            dropout=dropout,
            residual=residual,
            drop_path=dpr_stem,
            key=key_block_stem,
        )

        self.blocks = tuple(
            _make_reduceformer_chunk(
                block_type,
                in_channels=widths[i - 1] if i > 0 else width_stem,
                out_channels=widths[i],
                depth=depth,
                stride=2,
                expand_ratio=expand_ratio,
                fuse_mbconv=fuse_mbconv,
                norm_layer=norm_layer,
                act_layer=act_layer,
                norm_max_group=norm_max_group,
                dropout=dropout,
                drop_path=dpr[sum(depths[:i]) : sum(depths[: i + 1])],
                residual=residual,
                head_dim=head_dim,
                key=key_block,
            )
            for i, (depth, block_type, key_block) in enumerate(
                zip(depths, block_types, key_blocks)
            )
        )

        self.head = (
            eqx.nn.Linear(
                in_features=widths[-1], out_features=num_classes, key=key_head
            )
            if num_classes is not None and num_classes > 0
            else eqx.nn.Identity()
        )
        # EfficientViT's training script initializes with init_modules
        # (trunc_normal_(std=0.02) weights, zero biases) and then zero_last_gamma.
        self.conv_stem, self.block_stem, self.blocks, self.head = _zero_residual_norms(
            init_weights(
                (self.conv_stem, self.block_stem, self.blocks, self.head),
                "trunc_normal",
                key=key_init,
            )
        )

    def intermediates(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ):
        key_stem, *key_blocks, key_block_stem = split_for_mode(
            key, len(self.blocks) + 2, inference=inference
        )

        x = self.conv_stem(x, inference=inference, key=key_stem)
        x = self.block_stem(x, inference=inference, key=key_block_stem)

        _, outputs = _run_stages(
            self.blocks,
            x,
            key_blocks,
            inference=inference,
            indices=range(len(self.blocks)),
        )
        return [x, *outputs]

    def intermediate_features(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        indices: Sequence[int] | None = None,
        n_last_blocks: int | None = None,
        **kwargs,
    ):
        """Return selected native stem/stage outputs."""

        outputs = tuple(self.intermediates(x, key=key, inference=inference, **kwargs))
        wanted = intermediate_indices(
            len(outputs),
            indices=indices,
            n_last_blocks=n_last_blocks,
        )
        return tuple(output for i, output in enumerate(outputs) if i in wanted)

    def features(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ) -> Float[Array, "seqlen dim"]:
        """Extract features from input image.

        Args:
            x: Input image tensor
            inference: Whether to run stochastic layers in inference mode;
                True disables dropout and drop-path.
            key: PRNG key for random operations

        Returns:
            Processed feature tensor
        """
        key_stem, *key_blocks, key_block_stem = split_for_mode(
            key, len(self.blocks) + 2, inference=inference
        )

        x = self.conv_stem(x, inference=inference, key=key_stem)
        x = self.block_stem(x, inference=inference, key=key_block_stem)

        x, _ = _run_stages(self.blocks, x, key_blocks, inference=inference)

        return x

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ) -> Float[Array, "num_classes"]:  # noqa: F821
        """Process input image through the full network.

        Args:
            x: Input image tensor
            inference: Whether to run stochastic layers in inference mode;
                True disables dropout and drop-path.
            key: PRNG key for random operations

        Returns:
            Classification logits
        """
        x = self.features(x, inference=inference, key=key, **kwargs)

        x = reduce(x, "c h w -> c", "mean")

        x = _apply_linear(self.head, x, key=key, inference=inference)

        return x


_REDUCEFORMER_BASE_CFG: dict = {
    "in_channels": 3,
    "block_types": ["conv", "conv", "conv", "attention", "attention"],
}

_REDUCEFORMER_REGISTRY: dict[str, tuple[dict, dict]] = {
    "reduceformer_backbone_b1": (
        _REDUCEFORMER_BASE_CFG,
        {
            "widths": [16, 32, 64, 128, 256],
            "depths": [1, 2, 3, 3, 4],
            "head_dim": 16,
        },
    ),
    "reduceformer_backbone_b2": (
        _REDUCEFORMER_BASE_CFG,
        {
            "widths": [24, 48, 96, 192, 384],
            "depths": [1, 3, 4, 4, 6],
            "head_dim": 32,
        },
    ),
    "reduceformer_backbone_b3": (
        _REDUCEFORMER_BASE_CFG,
        {
            "widths": [32, 64, 128, 256, 512],
            "depths": [1, 4, 6, 6, 9],
            "head_dim": 32,
        },
    ),
}


def _build_reduceformer(
    variant: str,
    pretrained: bool = False,
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    **overrides,
) -> ReduceFormer:
    return build_model_variant(
        ReduceFormer,
        _REDUCEFORMER_REGISTRY,
        variant,
        pretrained=pretrained,
        inference_mode=inference_mode,
        key=key,
        pretrained_label="ReduceFormer",
        deepcopy_cfg=True,
        **overrides,
    )


def reduceformer_backbone_b1(**kwargs) -> ReduceFormer:
    """ReduceFormer-B1 — widths [16→256], depths [1,2,3,3,4], head_dim 16."""
    return _build_reduceformer("reduceformer_backbone_b1", **kwargs)


def reduceformer_backbone_b2(**kwargs) -> ReduceFormer:
    """ReduceFormer-B2 — widths [24→384], depths [1,3,4,4,6], head_dim 32."""
    return _build_reduceformer("reduceformer_backbone_b2", **kwargs)


def reduceformer_backbone_b3(**kwargs) -> ReduceFormer:
    """ReduceFormer-B3 — widths [32→512], depths [1,4,6,6,9], head_dim 32."""
    return _build_reduceformer("reduceformer_backbone_b3", **kwargs)
