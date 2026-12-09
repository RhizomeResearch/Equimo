__all__ = [
    "LowFormer",
    "lowformer_backbone_b0",
    "lowformer_backbone_b1",
    "lowformer_backbone_b2",
    "lowformer_backbone_b3",
    "lowformer_backbone_b15",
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
from meristax.vision.layers.attention import LowFormerBlock
from meristax.vision.layers.convolution import (
    MBConv,
    SingleConvBlock,
    zero_last_norm,
)

from ._features import _run_stages


def _mbconv_kwargs(
    *,
    fused: bool,
    norm_layer,
    act_layer,
    norm_max_group: int,
) -> dict:
    """Keyword arguments of an MBConv built as the official LowFormer builds it.

    The official implementation normalizes both convolutions of a fused MBConv
    but only the last of an unfused one, and pads its 3x3 convolutions
    symmetrically, as PyTorch does.
    """
    return {
        "fuse": fused,
        "fuse_threshold": None,
        "padding": 1,
        "use_bias": False,
        "norm_layer": (norm_layer, None, norm_layer)
        if fused
        else (None, None, norm_layer),
        "norm_max_group": norm_max_group,
        "act_layer": (act_layer, act_layer, None),
    }


def _make_lowformer_chunk(
    block_type: Literal["conv", "attention"],
    in_channels: int,
    out_channels: int,
    depth: int,
    *,
    key: PRNGKeyArray,
    stride: int = 1,
    expand_ratio: float = 4.0,
    downsample_expand_ratio: float = 4.0,
    fuse_mbconv: bool = True,
    norm_layer,
    act_layer,
    norm_max_group: int = 32,
    drop_path: float | list[float] = 0.0,
    # attention-only params
    mlp_ratio: float = 4.0,
    att_stride: int = 1,
    attention_type: str = "softmax",
) -> BlockChunk:
    mbconv = _mbconv_kwargs(
        fused=fuse_mbconv,
        norm_layer=norm_layer,
        act_layer=act_layer,
        norm_max_group=norm_max_group,
    )
    if block_type == "conv":
        # The first block changes the resolution and width, so it has no
        # residual and its own expansion.
        rest = max(depth - 1, 0)
        return BlockChunk(
            depth=depth,
            module=MBConv,
            module_kwargs=mbconv
            | {
                "in_channels": [in_channels] + [out_channels] * rest,
                "out_channels": out_channels,
                "stride": [stride] + [1] * rest,
                "expand_ratio": [
                    downsample_expand_ratio if stride > 1 else expand_ratio
                ]
                + [expand_ratio] * rest,
                "residual": True,
            },
            drop_path=drop_path,
            key=key,
        )
    return BlockChunk(
        depth=depth,
        in_channels=in_channels,
        out_channels=out_channels,
        module=LowFormerBlock,
        module_kwargs={
            "dim": out_channels,
            "mlp_ratio": mlp_ratio,
            "expand_ratio": expand_ratio,
            "att_stride": att_stride,
            "attention_type": attention_type,
            "fuse_mbconv": fuse_mbconv,
            "act_layer": act_layer,
            "norm_layer": norm_layer,
            "norm_max_group": norm_max_group,
        },
        downsampler=MBConv,
        downsampler_kwargs=mbconv
        | {"stride": 2, "expand_ratio": downsample_expand_ratio},
        downsampler_needs_key=True,
        downsample_last=False,
        drop_path=drop_path,
        key=key,
    )


def _zero_residual_norms[T](tree: T) -> T:
    """Zero the last norm of every residual MBConv in ``tree``.

    These are the MBConvs with ``residual`` set and the local MBConv of each
    ``LowFormerBlock``, whose residual the block adds; the official
    ``ResidualBlock`` wraps both with an identity shortcut, so EfficientViT's
    ``zero_last_gamma`` reaches them (``lowformer/apps/utils/init.py`` at
    661dd34, lines 48-66, called with ``last_gamma=0`` by
    ``train_cls_model.py`` lines 31-32 and 102-106).
    """

    def is_branch(module) -> bool:
        return isinstance(module, LowFormerBlock) or (
            isinstance(module, MBConv) and module.residual
        )

    def zero(module):
        if isinstance(module, LowFormerBlock):
            return eqx.tree_at(lambda b: b.local, module, zero_last_norm(module.local))
        return zero_last_norm(module) if is_branch(module) else module

    return jax.tree.map(zero, tree, is_leaf=is_branch)


@register_model("lowformer", modality="vision")
class LowFormer(eqx.Module):
    """LowFormer image classifier [1], built as the official implementation.

    A stride-2 convolution and ``depths[0]`` MBConvs form the stem. Each
    ``"conv"`` stage is a stack of MBConvs and each ``"attention"`` stage a
    stride-2 MBConv followed by :class:`LowFormerBlock`s; the first, stride-2
    MBConv of a stage expands by ``downsample_expand_ratio`` and the others by
    ``blocks_expand_ratio``. A ``"conv"`` stage of depth 0 is skipped, keeping
    the resolution and width. MBConvs are fused when ``fuse_mbconv`` is set,
    except the local MBConv of attention blocks of 256 channels or more.
    ``norm_layer`` stands in for the official BatchNorm, and the head averages
    the final map and applies one linear layer.

    References:
        [1]: Nottebaum, M., Dunnhofer, M., & Micheloni, C. (2025). LowFormer:
        Hardware Efficient Design for Convolutional Transformer Backbones.
        WACV. https://doi.org/10.48550/arXiv.2409.03460
    """

    input_stem: eqx.nn.Sequential
    blocks: tuple[eqx.Module, ...]
    head: eqx.nn.Linear | eqx.nn.Identity

    def __init__(
        self,
        in_channels: int,
        widths: list[int],
        depths: list[int],
        att_strides: list[int],
        block_types: list[Literal["conv", "attention"]],
        *,
        key: PRNGKeyArray,
        mlp_ratio: float = 4.0,
        attention_type: Literal["softmax", "sigmoid"] = "softmax",
        stem_expand_ratio: float = 2.0,
        blocks_expand_ratio: float = 4.0,
        downsample_expand_ratio: float = 4.0,
        norm_layer: str | type[eqx.Module] = "groupnorm",
        norm_max_group: int = 32,
        act_layer: str | Callable = "hard_swish",
        fuse_mbconv: bool = True,
        num_classes: int | None = 1000,
        drop_path_rate: float = 0.0,
        drop_path_uniform: bool = False,
        **kwargs,
    ):
        if not len(widths) == len(depths) == len(att_strides) == len(block_types):
            raise ValueError(
                "`widths`, `depths`, `att_strides`, and `block_types` must have the same lengths."
            )

        # The stem pops its key from key_blocks, which then holds one key per stage.
        key_stem, key_head, *key_blocks, key_init = jr.split(key, 3 + len(depths))

        depth = sum(depths)
        act_layer = get_act(act_layer)
        norm_layer = get_norm(norm_layer)

        width_stem = widths.pop(0)
        depth_stem = depths.pop(0)
        block_type_stem = block_types.pop(0)
        key_block_stem = key_blocks.pop(0)
        # The stem has no attention, but zipping with the popped lists below needs
        # its stride entry gone too.
        att_strides.pop(0)

        dpr = make_drop_path_schedule(
            drop_path_rate, [depth], uniform=drop_path_uniform
        )

        self.input_stem = eqx.nn.Sequential(
            [
                SingleConvBlock(
                    in_channels=in_channels,
                    out_channels=width_stem,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    use_bias=False,
                    norm_layer=norm_layer,
                    norm_max_group=norm_max_group,
                    act_layer=act_layer,
                    key=key_stem,
                ),
                _make_lowformer_chunk(
                    block_type_stem,
                    width_stem,
                    width_stem,
                    depth_stem,
                    stride=1,
                    expand_ratio=stem_expand_ratio,
                    fuse_mbconv=fuse_mbconv,
                    norm_layer=norm_layer,
                    act_layer=act_layer,
                    norm_max_group=norm_max_group,
                    key=key_block_stem,
                ),
            ]
        )

        stages = []
        stage_in = width_stem
        for i, (stage_depth, att_stride, block_type, key_block) in enumerate(
            zip(depths, att_strides, block_types, key_blocks)
        ):
            stages.append(
                _make_lowformer_chunk(
                    block_type,
                    in_channels=stage_in,
                    out_channels=widths[i],
                    depth=stage_depth,
                    stride=2,
                    expand_ratio=blocks_expand_ratio,
                    downsample_expand_ratio=downsample_expand_ratio,
                    fuse_mbconv=fuse_mbconv,
                    norm_layer=norm_layer,
                    act_layer=act_layer,
                    norm_max_group=norm_max_group,
                    drop_path=dpr[sum(depths[:i]) : sum(depths[: i + 1])],
                    mlp_ratio=mlp_ratio,
                    att_stride=att_stride,
                    attention_type=attention_type,
                    key=key_block,
                )
            )
            # An empty convolution stage has no block to change the width.
            if block_type == "attention" or stage_depth > 0:
                stage_in = widths[i]
        self.blocks = tuple(stages)

        self.head = (
            eqx.nn.Linear(in_features=stage_in, out_features=num_classes, key=key_head)
            if num_classes is not None and num_classes > 0
            else eqx.nn.Identity()
        )
        # The official training script initializes with EfficientViT's
        # init_modules (trunc_normal_(std=0.02) weights, zero biases) and then
        # zero_last_gamma.
        self.input_stem, self.blocks, self.head = _zero_residual_norms(
            init_weights(
                (self.input_stem, self.blocks, self.head), "trunc_normal", key=key_init
            )
        )

    def _stem_features(self, x: Array, *, key: PRNGKeyArray, inference: bool | None):
        if inference is True:
            for layer in self.input_stem.layers:
                x = layer(x, key=key, inference=True)
        else:
            x = self.input_stem(x, key=key)
        return x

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
        key_stem, *key_blocks = split_for_mode(
            key, len(self.blocks) + 1, inference=inference
        )

        x = self._stem_features(x, key=key_stem, inference=inference)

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
        """Return selected native stem/stage outputs."""

        total = len(self.blocks) + 1
        wanted = intermediate_indices(
            total, indices=indices, n_last_blocks=n_last_blocks
        )
        key_stem, *key_blocks = split_for_mode(
            key, len(self.blocks) + 1, inference=inference
        )
        x = self._stem_features(x, key=key_stem, inference=inference)
        stem_outputs = (x,) if 0 in wanted else ()
        _, outputs = _run_stages(
            self.blocks,
            x,
            key_blocks,
            inference=inference,
            indices=frozenset(i - 1 for i in wanted),
        )
        return stem_outputs + outputs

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


_LOWFORMER_BASE_CFG: dict = {
    "in_channels": 3,
    "block_types": ["conv", "conv", "conv", "attention", "attention"],
    # Only attention stages read their entry: the first attends at half its
    # resolution.
    "att_strides": [1, 1, 1, 2, 1],
    "fuse_mbconv": True,
}

# The official configurations (lowformer_model.py and configs/cls/imagenet).
# B1, B1.5, B2 and B3 widen the stride-2 MBConvs ("bigit"), and B3 its stem
# MBConv too ("huge_model"). B2 was not released; its stages 1 and 2 are
# empty in the official configuration.
_LOWFORMER_REGISTRY: dict[str, tuple[dict, dict]] = {
    "lowformer_backbone_b0": (
        _LOWFORMER_BASE_CFG,
        {
            "widths": [16, 32, 64, 128, 256],
            "depths": [0, 1, 1, 3, 4],
            "downsample_expand_ratio": 4.0,
        },
    ),
    "lowformer_backbone_b1": (
        _LOWFORMER_BASE_CFG,
        {
            "widths": [16, 32, 64, 128, 256],
            "depths": [0, 1, 1, 5, 5],
            "downsample_expand_ratio": 6.0,
        },
    ),
    "lowformer_backbone_b15": (
        _LOWFORMER_BASE_CFG,
        {
            "widths": [20, 40, 80, 160, 320],
            "depths": [0, 1, 1, 6, 6],
            "downsample_expand_ratio": 6.0,
        },
    ),
    "lowformer_backbone_b2": (
        _LOWFORMER_BASE_CFG,
        {
            "widths": [24, 48, 96, 192, 384],
            "depths": [0, 0, 0, 6, 6],
            "downsample_expand_ratio": 6.0,
        },
    ),
    "lowformer_backbone_b3": (
        _LOWFORMER_BASE_CFG,
        {
            "widths": [32, 64, 128, 256, 512],
            "depths": [1, 2, 3, 6, 6],
            "stem_expand_ratio": 4.0,
            "downsample_expand_ratio": 6.0,
        },
    ),
}


def _build_lowformer(
    variant: str,
    pretrained: bool = False,
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    **overrides,
) -> LowFormer:
    return build_model_variant(
        LowFormer,
        _LOWFORMER_REGISTRY,
        variant,
        pretrained=pretrained,
        inference_mode=inference_mode,
        key=key,
        pretrained_label="LowFormer",
        deepcopy_cfg=True,
        **overrides,
    )


def lowformer_backbone_b0(**kwargs) -> LowFormer:
    """LowFormer-B0: widths 16 to 256, depths [0, 1, 1, 3, 4]."""
    return _build_lowformer("lowformer_backbone_b0", **kwargs)


def lowformer_backbone_b1(**kwargs) -> LowFormer:
    """LowFormer-B1: widths 16 to 256, depths [0, 1, 1, 5, 5]."""
    return _build_lowformer("lowformer_backbone_b1", **kwargs)


def lowformer_backbone_b15(**kwargs) -> LowFormer:
    """LowFormer-B1.5: widths 20 to 320, depths [0, 1, 1, 6, 6]."""
    return _build_lowformer("lowformer_backbone_b15", **kwargs)


def lowformer_backbone_b2(**kwargs) -> LowFormer:
    """LowFormer-B2 (unreleased): widths 24 to 384, depths [0, 0, 0, 6, 6]."""
    return _build_lowformer("lowformer_backbone_b2", **kwargs)


def lowformer_backbone_b3(**kwargs) -> LowFormer:
    """LowFormer-B3: widths 32 to 512, depths [1, 2, 3, 6, 6]."""
    return _build_lowformer("lowformer_backbone_b3", **kwargs)
