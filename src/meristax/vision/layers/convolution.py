import math
import operator
from collections.abc import Callable, Sequence
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from einops import rearrange
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core._prng import (
    default_key_for_mode,
    fold_in_for_mode,
    split_for_mode,
)
from meristax.core.layers._apply import _apply_linear
from meristax.core.layers._registry import make_get, make_register
from meristax.core.layers.activation import get_act
from meristax.core.layers.dropout import DropPathAdd, split_drop_path
from meristax.core.layers.norm import (
    GRN,
    LayerNorm2d,
    LayerScale,
    RMSNorm2d,
    get_norm,
    maybe_layer_scale,
)
from meristax.utils import make_divisible, nearest_power_of_2_divisor
from meristax.vision.layers.squeeze_excite import SEModule

_CONV_REGISTRY: dict[str, type[eqx.Module]] = {}


register_conv = make_register(_CONV_REGISTRY)


get_conv = make_get(_CONV_REGISTRY)


def upsample_twofold(
    conv: eqx.nn.ConvTranspose2d, x: Float[Array, "channels height width"]
) -> Float[Array, "out_channels twice_height twice_width"]:
    """Apply a 2x2 stride-2 transposed convolution as a per-pixel matmul.

    The windows do not overlap, so this equals the transposed convolution
    followed by depth-to-space. Lowering it as a convolution sends its bfloat16
    weight gradient to an untuned cuDNN kernel that dominates training steps at
    larger batch sizes, and leaves export gaps.
    """
    assert conv.bias is not None
    _, height, width = x.shape
    # Equinox correlates the stored kernel with the dilated input.
    weight = conv.weight[:, :, ::-1, ::-1]
    # Accumulate in at least float32 without demoting float64 inputs.
    accumulation_dtype = jnp.promote_types(jnp.result_type(weight, x), jnp.float32)
    upscaled = jnp.einsum(
        "oiab,ihw->ohawb", weight, x, preferred_element_type=accumulation_dtype
    )
    upscaled = upscaled.reshape(-1, 2 * height, 2 * width) + conv.bias
    return upscaled.astype(x.dtype)


@register_conv()
class SingleConvBlock(eqx.Module):
    """A basic convolution block combining convolution, normalization and activation.

    This block provides a streamlined combination of convolution, optional group
    normalization, and optional activation in a single unit. It's designed to be
    a fundamental building block for larger architectures.

    Attributes:
        conv: Convolution layer
        norm: Normalization layer (GroupNorm or Identity)
        act: Activation layer (Lambda or Identity)
    """

    conv: eqx.nn.Conv2d | eqx.nn.ConvTranspose2d
    norm: eqx.nn.GroupNorm | eqx.nn.Identity
    act: Callable
    dropout: eqx.nn.Dropout

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        key: PRNGKeyArray,
        kernel_size: int = 3,
        stride: int = 1,
        padding: str | int = "SAME",
        norm_layer: str | type[eqx.Module] | None = "groupnorm",
        norm_max_group: int = 32,
        act_layer: str | Callable | None = None,
        dropout: float = 0.0,
        transposed: bool = False,
        norm_kwargs: dict | None = None,
        **kwargs,
    ):
        """Initialize the SingleConvBlock.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            key: PRNG key for initialization
            norm_layer: Normalization layer class or registry name (default: "groupnorm")
            act_layer: Optional activation function or registry name (default: None)
            norm_kwargs: Args passed to the norm layer. This allows disabling
                weights of LayerNorm, which do not work well with conv layers
            **kwargs: Additional arguments passed to Conv layer
        """
        norm_kwargs = {} if norm_kwargs is None else norm_kwargs
        if norm_layer is not None:
            norm_layer = get_norm(norm_layer)
        if act_layer is not None:
            act_layer = get_act(act_layer)

        conv = eqx.nn.ConvTranspose2d if transposed else eqx.nn.Conv2d
        self.conv = conv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            key=key,
            **kwargs,
        )

        # TODO: test
        if norm_layer is not None:
            if norm_layer == eqx.nn.GroupNorm:
                num_groups = nearest_power_of_2_divisor(out_channels, norm_max_group)
                self.norm = eqx.nn.GroupNorm(num_groups, out_channels, **norm_kwargs)
            else:
                self.norm = norm_layer(out_channels, **norm_kwargs)
        else:
            self.norm = eqx.nn.Identity()

        self.dropout = eqx.nn.Dropout(dropout)
        self.act = act_layer if act_layer is not None else eqx.nn.Identity()

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        if key is None and self.dropout.p > 0:
            key = default_key_for_mode(key, inference=inference)
        return self.dropout(
            self.act(self.norm(self.conv(x))), inference=inference, key=key
        )


@register_conv()
class DoubleConvBlock(eqx.Module):
    """A residual convolutional block with normalization and regularization.

    This block implements a residual connection with two convolution layers,
    group normalization, activation, layer scaling, and drop path regularization.
    The block preserves the input channel count while allowing for an optional
    intermediate hidden channel count.

    Attributes:
        conv1: First convolution layer
        conv2: Second convolution layer
        norm1: Group normalization after first conv
        norm2: Group normalization after second conv
        drop_path1: Drop path regularization for residual connection
        act: Activation function
        ls1: Layer scaling module
    """

    residual: bool = eqx.field(static=True)

    conv1: SingleConvBlock
    conv2: SingleConvBlock
    drop_path1: DropPathAdd
    ls1: LayerScale | eqx.nn.Identity

    def __init__(
        self,
        *,
        channels: int,
        hidden_channels: int | None = None,
        kernel_size: int = 3,
        stride: int = 1,
        padding: str | int = "SAME",
        use_bias: bool = False,
        act_layer: str | Callable | None = "gelu",
        norm_max_group: int = 32,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        init_values: float | None = None,
        key: PRNGKeyArray,
    ):
        """Initialize the ConvBlock.

        Args:
            channels: Number of input/output channels.
            hidden_channels: Optional intermediate channel count (defaults to ``channels``).
            key: PRNG key for initialization
            kernel_size: Size of the convolutional kernel (default: 3)
            stride: Stride of the convolution (default: 1)
            padding: Padding size for convolution (default: SAME)
            act_layer: Activation function or registry name (default: "gelu")
            norm_max_group: Maximum group count for both GroupNorms (default: 32)
            drop_path: Drop path rate (default: 0.0)
            init_values: Initial value for layer scaling (default: None)
        """
        if act_layer is not None:
            act_layer = get_act(act_layer)

        key_conv1, key_conv2 = jr.split(key, 2)

        hidden_channels: int = hidden_channels or channels

        self.residual = stride == 1

        self.conv1 = SingleConvBlock(
            channels,
            hidden_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            use_bias=use_bias,
            norm_layer="groupnorm",
            norm_max_group=norm_max_group,
            act_layer=act_layer,
            dropout=dropout,
            key=key_conv1,
        )
        self.conv2 = SingleConvBlock(
            hidden_channels,
            channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            use_bias=use_bias,
            norm_layer="groupnorm",
            norm_max_group=norm_max_group,
            act_layer=None,
            dropout=dropout,
            key=key_conv2,
        )

        dr1, _ = split_drop_path(drop_path)

        self.drop_path1 = DropPathAdd(dr1)

        self.ls1 = maybe_layer_scale(channels, init_values=init_values)

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)
        key_conv1, key_conv2, key_drop_path = split_for_mode(
            key, 3, inference=inference
        )

        out = self.conv1(x, inference=inference, key=key_conv1)
        out = self.conv2(out, inference=inference, key=key_conv2)
        out = self.ls1(out)

        if self.residual:
            out = self.drop_path1(x, out, inference=inference, key=key_drop_path)

        return out


@register_conv()
class Stem(eqx.Module):
    """Image-to-embedding stem network for vision transformers.

    This module processes raw input images into patch embeddings through a series
    of convolutional stages. It includes three main components:
    1. Initial downsampling with conv + norm + activation
    2. Residual block with two convolutions
    3. Final downsampling and channel projection

    The output is reshaped into a sequence of patch embeddings suitable for
    transformer processing.

    Attributes:
        num_patches: Total number of patches (static)
        patches_resolution: Spatial resolution of patches (static)
        conv1: Initial convolution block
        conv2: Middle residual convolution blocks
        conv3: Final convolution blocks
    """

    num_patches: int = eqx.field(static=True)
    patches_resolution: tuple[int, int] = eqx.field(static=True)

    conv1: SingleConvBlock
    conv2: eqx.nn.Sequential
    conv3: eqx.nn.Sequential

    def __init__(
        self,
        in_channels: int,
        *,
        key: PRNGKeyArray,
        img_size: int = 224,
        patch_size: int = 4,
        embed_dim=96,
        **kwargs,
    ):
        """Initialize the Stem network.

        Args:
            in_channels: Number of input image channels
            key: PRNG key for initialization
            img_size: Input image size (default: 224)
            patch_size: Size of each patch (default: 4)
            embed_dim: Final embedding dimension (default: 96)
            **kwargs: Additional arguments passed to convolution blocks
        """
        self.num_patches = (img_size // patch_size) ** 2
        self.patches_resolution = (img_size // patch_size, img_size // patch_size)
        (
            key_conv1,
            key_conv2,
            key_conv3,
            key_conv4,
            key_conv5,
        ) = jr.split(key, 5)

        self.conv1 = SingleConvBlock(
            in_channels=in_channels,
            out_channels=embed_dim // 2,
            kernel_size=3,
            stride=2,
            padding=1,
            use_bias=False,
            act_layer="relu",
            key=key_conv1,
        )

        self.conv2 = eqx.nn.Sequential(
            [
                SingleConvBlock(
                    in_channels=embed_dim // 2,
                    out_channels=embed_dim // 2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    use_bias=False,
                    act_layer="relu",
                    key=key_conv2,
                ),
                SingleConvBlock(
                    in_channels=embed_dim // 2,
                    out_channels=embed_dim // 2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    use_bias=False,
                    act_layer=None,
                    key=key_conv3,
                ),
            ]
        )

        self.conv3 = eqx.nn.Sequential(
            [
                SingleConvBlock(
                    in_channels=embed_dim // 2,
                    out_channels=embed_dim * 4,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    use_bias=False,
                    act_layer="relu",
                    key=key_conv4,
                ),
                SingleConvBlock(
                    in_channels=embed_dim * 4,
                    out_channels=embed_dim,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    use_bias=False,
                    act_layer=None,
                    key=key_conv5,
                ),
            ]
        )

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "seqlen dim"]:
        key_conv1 = fold_in_for_mode(key, 0, inference=inference)
        x = self.conv1(x, key=key_conv1, inference=inference)
        x = self.conv2(x) + x
        x = self.conv3(x)

        return rearrange(x, "c h w -> (h w) c")


@register_conv()
class ConvBottleneck(eqx.Module):
    """YOLO's Bottleneck to be used into a C2F or C3k2 block."""

    add: bool = eqx.field(static=True)

    conv1: SingleConvBlock
    conv2: SingleConvBlock

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        key: PRNGKeyArray,
        shortcut: bool = True,
        groups: int = 1,
        kernel_sizes: Sequence[int] = [3, 3],
        expansion_ratio: float = 0.5,
    ):
        key_conv1, key_conv2 = jr.split(key, 2)

        hidden_channels = int(out_channels * expansion_ratio)

        self.conv1 = SingleConvBlock(
            in_channels=in_channels,
            out_channels=hidden_channels,
            act_layer="silu",
            kernel_size=kernel_sizes[0],
            stride=1,
            padding="SAME",
            key=key_conv1,
        )
        self.conv2 = SingleConvBlock(
            in_channels=hidden_channels,
            out_channels=out_channels,
            act_layer="silu",
            kernel_size=kernel_sizes[1],
            stride=1,
            padding="SAME",
            groups=groups,
            key=key_conv2,
        )

        self.add = shortcut and in_channels == out_channels

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)
        k1, k2 = split_for_mode(key, 2, inference=inference)

        x1 = self.conv2(
            self.conv1(x, key=k1, inference=inference), key=k2, inference=inference
        )

        if self.add:
            return x + x1
        return x1


@register_conv()
class C2f(eqx.Module):
    """YOLO's Fast CSP Bottleneck"""

    hidden_channels: int = eqx.field(static=True)

    conv1: SingleConvBlock
    conv2: SingleConvBlock
    blocks: tuple[ConvBottleneck, ...]

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        key: PRNGKeyArray,
        n: int = 1,
        shortcut: bool = False,
        groups: int = 1,
        expansion_ratio: float = 0.5,
    ):
        key_conv1, key_conv2, *key_blocks = jr.split(key, 2 + n)

        self.hidden_channels = int(out_channels * expansion_ratio)

        self.conv1 = SingleConvBlock(
            in_channels=in_channels,
            out_channels=self.hidden_channels * 2,
            act_layer="silu",
            kernel_size=1,
            stride=1,
            padding="SAME",
            key=key_conv1,
        )
        self.conv2 = SingleConvBlock(
            in_channels=(2 + n) * self.hidden_channels,
            out_channels=out_channels,
            act_layer="silu",
            kernel_size=1,
            stride=1,
            padding="SAME",
            key=key_conv2,
        )

        self.blocks = tuple(
            ConvBottleneck(
                in_channels=self.hidden_channels,
                out_channels=self.hidden_channels,
                shortcut=shortcut,
                groups=groups,
                kernel_sizes=[3, 3],
                expansion_ratio=1.0,
                key=key_blocks[i],
            )
            for i in range(n)
        )

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)
        k1, k2, *k_blocks = split_for_mode(
            key, 2 + len(self.blocks), inference=inference
        )

        y = list(jnp.split(self.conv1(x, key=k1, inference=inference), 2, axis=0))
        for i, blk in enumerate(self.blocks):
            y.append(blk(y[-1], key=k_blocks[i], inference=inference))

        return self.conv2(jnp.concatenate(y, axis=0), key=k2, inference=inference)


@register_conv()
class C3k(eqx.Module):
    """YOLO's Fast CSP Bottleneck with 3 convolutions with customizable kernel"""

    conv1: SingleConvBlock
    conv2: SingleConvBlock
    conv3: SingleConvBlock
    blocks: tuple[ConvBottleneck, ...]

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        key: PRNGKeyArray,
        n: int = 1,
        kernel_sizes: Sequence[int] = [3, 3],
        shortcut: bool = True,
        groups: int = 1,
        expansion_ratio: float = 0.5,
    ):
        key_conv1, key_conv2, key_conv3, *key_blocks = jr.split(key, 3 + n)

        hidden_channels = int(out_channels * expansion_ratio)

        self.conv1 = SingleConvBlock(
            in_channels=in_channels,
            out_channels=hidden_channels,
            act_layer="silu",
            kernel_size=1,
            stride=1,
            padding="SAME",
            key=key_conv1,
        )
        self.conv2 = SingleConvBlock(
            in_channels=in_channels,
            out_channels=hidden_channels,
            act_layer="silu",
            kernel_size=1,
            stride=1,
            padding="SAME",
            key=key_conv2,
        )
        self.conv3 = SingleConvBlock(
            in_channels=2 * hidden_channels,
            out_channels=out_channels,
            act_layer="silu",
            kernel_size=1,
            stride=1,
            padding="SAME",
            key=key_conv3,
        )

        self.blocks = tuple(
            ConvBottleneck(
                in_channels=hidden_channels,
                out_channels=hidden_channels,
                shortcut=shortcut,
                groups=groups,
                kernel_sizes=kernel_sizes,
                expansion_ratio=1.0,
                key=key_blocks[i],
            )
            for i in range(n)
        )

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)
        k1, k2, k3, *k_blocks = split_for_mode(
            key, 3 + len(self.blocks), inference=inference
        )

        y = self.conv1(x, key=k1, inference=inference)
        for i, blk in enumerate(self.blocks):
            y = blk(y, key=k_blocks[i], inference=inference)

        out = jnp.concatenate([y, self.conv2(x, key=k2, inference=inference)], axis=0)
        return self.conv3(out, key=k3, inference=inference)


@register_conv()
class C3(eqx.Module):
    """YOLO's Fast CSP Bottleneck with 3 convolutions"""

    c3k: C3k

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        key: PRNGKeyArray,
        shortcut: bool = True,
        groups: int = 1,
        expansion_ratio: float = 0.5,
    ):
        self.c3k = C3k(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_sizes=[1, 3],
            shortcut=shortcut,
            groups=groups,
            expansion_ratio=expansion_ratio,
            key=key,
        )

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        return self.c3k(x, key=key, inference=inference)


@register_conv()
class C3k2(eqx.Module):
    """YOLO's Fast CSP Bottleneck"""

    hidden_channels: int = eqx.field(static=True)

    conv1: SingleConvBlock
    conv2: SingleConvBlock
    blocks: tuple[ConvBottleneck, ...] | tuple[C3k, ...]

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        key: PRNGKeyArray,
        n: int = 1,
        shortcut: bool = True,
        groups: int = 1,
        expansion_ratio: float = 0.5,
        c3k: bool = True,
    ):
        key_conv1, key_conv2, *key_blocks = jr.split(key, 2 + n)

        self.hidden_channels = int(out_channels * expansion_ratio)

        self.conv1 = SingleConvBlock(
            in_channels=in_channels,
            out_channels=self.hidden_channels * 2,
            act_layer="silu",
            kernel_size=1,
            stride=1,
            padding="SAME",
            key=key_conv1,
        )
        self.conv2 = SingleConvBlock(
            in_channels=(2 + n) * self.hidden_channels,
            out_channels=out_channels,
            act_layer="silu",
            kernel_size=1,
            stride=1,
            padding="SAME",
            key=key_conv2,
        )

        if c3k:
            self.blocks = tuple(
                C3k(
                    in_channels=self.hidden_channels,
                    out_channels=self.hidden_channels,
                    n=2,
                    shortcut=shortcut,
                    groups=groups,
                    key=key_blocks[i],
                )
                for i in range(n)
            )
        else:
            self.blocks = tuple(
                ConvBottleneck(
                    in_channels=self.hidden_channels,
                    out_channels=self.hidden_channels,
                    shortcut=shortcut,
                    groups=groups,
                    key=key_blocks[i],
                )
                for i in range(n)
            )

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)
        k1, k2, *k_blocks = split_for_mode(
            key, 2 + len(self.blocks), inference=inference
        )

        y = list(jnp.split(self.conv1(x, key=k1, inference=inference), 2, axis=0))
        for i, blk in enumerate(self.blocks):
            y.append(blk(y[-1], key=k_blocks[i], inference=inference))

        return self.conv2(jnp.concatenate(y, axis=0), key=k2, inference=inference)


@register_conv()
class MBConv(eqx.Module):
    """MobileNet Conv Block with optional fusing from [1].

    ``fuse`` replaces the pointwise expansion and depthwise convolution by one
    ``kernel_size`` convolution when ``in_channels`` is at most
    ``fuse_threshold`` (always when it is ``None``). ``padding`` applies to the
    ``kernel_size`` convolution. ``"SAME"`` pads a
    stride-2 convolution only after the input, while PyTorch's symmetric
    ``kernel_size // 2`` also pads before it, which shifts every output by one
    input pixel.

    LowFormer's MBConv has no squeeze-and-excite. ``se=True`` adds torchvision's
    MobileNetV3 one (``torchvision/models/mobilenetv3.py`` at v0.20.1, lines
    81-97): on the activated depthwise (or fused) output, squeezing to
    ``make_divisible(mid_channels // 4, 8)`` channels with a ReLU, gated by a
    hard sigmoid.

    References:
        [1]: Nottebaum, M., Dunnhofer, M., & Micheloni, C. (2024). LowFormer:
        Hardware Efficient Design for Convolutional Transformer Backbones (No.
        arXiv:2409.03460). arXiv. https://doi.org/10.48550/arXiv.2409.03460
    """

    fused: bool = eqx.field(static=True)
    residual: bool = eqx.field(static=True)

    inverted_conv: SingleConvBlock | None
    depth_conv: SingleConvBlock | None
    spatial_conv: SingleConvBlock | None
    pre_pw_act: Callable
    point_conv: SingleConvBlock
    se_conv: SEModule | None
    drop_path: DropPathAdd
    ls: LayerScale | eqx.nn.Identity

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        key: PRNGKeyArray,
        mid_channels: int | None = None,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | str = "SAME",
        use_bias: tuple[bool, ...] | bool = False,
        expand_ratio: float = 6.0,
        norm_layer: tuple[str | type[eqx.Module] | None, ...]
        | str
        | type[eqx.Module]
        | None = "groupnorm",
        norm_max_group: int = 32,
        act_layer: tuple[str | Callable | None, ...] | str | Callable | None = "relu6",
        se: bool = False,
        fuse: bool = False,
        fuse_threshold: int | None = 256,
        fuse_group: bool = False,
        fused_conv_groups: int = 1,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        residual: bool = False,
        init_values: float | None = None,
        **kwargs,
    ):
        key_inverted, key_depth, key_point, key_se = jr.split(key, 4)

        if not isinstance(norm_layer, tuple):
            norm_layer = (norm_layer,) * 3
        if act_layer is None or isinstance(act_layer, str) or callable(act_layer):
            act_layer = (act_layer,) * 3

        # Resolve registry names
        norm_layer = tuple(get_norm(n) if n is not None else None for n in norm_layer)
        act_layer = tuple(get_act(a) if a is not None else None for a in act_layer)
        if isinstance(use_bias, bool):
            use_bias: tuple = (use_bias,) * 3
        if len(use_bias) != 3:
            raise ValueError(
                f"`use_bias` should be a Tuple of length 3, got: {len(use_bias)}"
            )
        if len(norm_layer) != 3:
            raise ValueError(
                f"`norm_layer` should be a Tuple of length 3, got: {len(norm_layer)}"
            )
        if len(act_layer) != 3:
            raise ValueError(
                f"`act_layer` should be a Tuple of length 3, got: {len(act_layer)}"
            )

        # Ensure shapes are the same between input and output
        self.residual = residual and (stride == 1) and (in_channels == out_channels)

        mid_channels = (
            mid_channels
            if mid_channels is not None
            else round(in_channels * expand_ratio)
        )
        self.fused = fuse and (fuse_threshold is None or in_channels <= fuse_threshold)

        self.inverted_conv = (
            SingleConvBlock(
                in_channels=in_channels,
                out_channels=mid_channels,
                kernel_size=1,
                stride=1,
                norm_layer=norm_layer[0],
                norm_max_group=norm_max_group,
                act_layer=act_layer[0],
                use_bias=use_bias[0],
                padding="SAME",
                key=key_inverted,
            )
            if not self.fused
            else None
        )
        self.depth_conv = (
            SingleConvBlock(
                in_channels=mid_channels,
                out_channels=mid_channels,
                kernel_size=kernel_size,
                stride=stride,
                groups=mid_channels,
                norm_layer=norm_layer[1],
                norm_max_group=norm_max_group,
                act_layer=None,
                use_bias=use_bias[1],
                padding=padding,
                key=key_depth,
            )
            if not self.fused
            else None
        )
        self.spatial_conv = (
            SingleConvBlock(
                in_channels=in_channels,
                out_channels=mid_channels,
                kernel_size=kernel_size,
                stride=stride,
                groups=2
                if fuse_group and fused_conv_groups == 1
                else fused_conv_groups,
                norm_layer=norm_layer[0],
                norm_max_group=norm_max_group,
                act_layer=None,
                use_bias=use_bias[0],
                padding=padding,
                key=key_depth,
            )
            if self.fused
            else None
        )

        pre_pw_act = act_layer[0] if self.fused else act_layer[1]
        self.pre_pw_act = pre_pw_act if pre_pw_act is not None else eqx.nn.Identity()

        self.point_conv = SingleConvBlock(
            in_channels=mid_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            norm_layer=norm_layer[2],
            norm_max_group=norm_max_group,
            act_layer=act_layer[2],
            use_bias=use_bias[2],
            padding="SAME",
            dropout=dropout,
            key=key_point,
        )
        self.se_conv = (
            SEModule(
                mid_channels,
                rd_channels=make_divisible(mid_channels // 4, 8),
                act_layer="hard_sigmoid",
                key=key_se,
            )
            if se
            else None
        )

        self.ls = (
            LayerScale(out_channels, axis=0, init_values=init_values)
            if init_values is not None and self.residual
            else eqx.nn.Identity()
        )
        self.drop_path = DropPathAdd(drop_path)

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)
        key_spatial, key_inverted, key_depth, key_point, key_droppath = split_for_mode(
            key, 5, inference=inference
        )
        if self.fused:
            assert self.spatial_conv is not None
            out = self.spatial_conv(x, inference=inference, key=key_spatial)
        else:
            assert self.inverted_conv is not None and self.depth_conv is not None
            out = self.inverted_conv(x, inference=inference, key=key_inverted)
            out = self.depth_conv(out, inference=inference, key=key_depth)

        out = self.pre_pw_act(out)
        if self.se_conv is not None:
            out = self.se_conv(out)

        out = self.point_conv(out, inference=inference, key=key_point)

        if self.residual:
            out = self.drop_path(x, self.ls(out), inference=inference, key=key_droppath)

        return out


@register_conv()
class DSConv(eqx.Module):
    """Depthwise-separable convolution block with optional residual drop path."""

    residual: bool = eqx.field(static=True)

    depth_conv: SingleConvBlock
    point_conv: SingleConvBlock
    dropout: eqx.nn.Dropout
    drop_path: DropPathAdd
    ls: LayerScale | eqx.nn.Identity

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        key: PRNGKeyArray,
        kernel_size: int = 3,
        stride: int = 1,
        use_bias: tuple[bool, ...] | bool = False,
        norm_layer: tuple[str | type[eqx.Module] | None, ...]
        | str
        | type[eqx.Module]
        | None = "groupnorm",
        norm_max_group: int = 32,
        act_layer: tuple[str | Callable | None, ...] | str | Callable | None = "relu6",
        residual: bool = False,
        init_values: float | None = None,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        **kwargs,
    ):
        key_depth, key_point = jr.split(key, 2)

        if not isinstance(norm_layer, tuple):
            norm_layer = (norm_layer,) * 2
        if act_layer is None or isinstance(act_layer, str) or callable(act_layer):
            act_layer = (act_layer,) * 2

        # Resolve registry names
        norm_layer = tuple(get_norm(n) if n is not None else None for n in norm_layer)
        act_layer = tuple(get_act(a) if a is not None else None for a in act_layer)
        if isinstance(use_bias, bool):
            use_bias: tuple = (use_bias,) * 2
        if len(use_bias) != 2:
            raise ValueError(
                f"`use_bias` should be a Tuple of length 2, got: {len(use_bias)}"
            )
        if len(norm_layer) != 2:
            raise ValueError(
                f"`norm_layer` should be a Tuple of length 2, got: {len(norm_layer)}"
            )
        if len(act_layer) != 2:
            raise ValueError(
                f"`act_layer` should be a Tuple of length 2, got: {len(act_layer)}"
            )

        # Ensure shapes are the same between input and output
        self.residual = residual and (stride == 1) and (in_channels == out_channels)

        self.depth_conv = SingleConvBlock(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=in_channels,
            norm_layer=norm_layer[0],
            norm_max_group=norm_max_group,
            act_layer=act_layer[0],
            use_bias=use_bias[0],
            padding="SAME",
            key=key_depth,
        )
        self.point_conv = SingleConvBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            norm_layer=norm_layer[1],
            norm_max_group=norm_max_group,
            act_layer=act_layer[1],
            use_bias=use_bias[1],
            padding="SAME",
            key=key_point,
        )

        self.ls = (
            LayerScale(out_channels, axis=0, init_values=init_values)
            if init_values is not None and self.residual
            else eqx.nn.Identity()
        )
        self.dropout = eqx.nn.Dropout(dropout)
        self.drop_path = DropPathAdd(drop_path)

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)
        key_depth, key_point, key_dropout, key_droppath = split_for_mode(
            key, 4, inference=inference
        )

        out = self.depth_conv(x, inference=inference, key=key_depth)
        out = self.point_conv(out, inference=inference, key=key_point)

        out = self.dropout(out, inference=inference, key=key_dropout)

        if self.residual:
            out = self.drop_path(x, self.ls(out), inference=inference, key=key_droppath)

        return out


def zero_last_norm[B: (MBConv, DSConv)](block: B) -> B:
    """Return ``block`` with the weight of its last norm zeroed.

    A residual branch built this way starts as the identity. EfficientViT's
    ``zero_last_gamma`` (``efficientvit/apps/utils/init.py`` at 5375cf9, lines
    48-66), which LowFormer and ReduceFormer train with (``last_gamma=0``),
    zeroes the norm of ``point_conv`` in every residual MBConv and DSConv. A
    block whose ``point_conv`` has no affine norm is returned unchanged.
    """

    if getattr(block.point_conv.norm, "weight", None) is None:
        return block
    return eqx.tree_at(
        lambda b: b.point_conv.norm.weight, block, replace_fn=jnp.zeros_like
    )


@register_conv()
class UIB(eqx.Module):
    """MobileNet v4's Universal Inverted Bottleneck with optional fusing from [1].

    References:
        [1]: Qin, Danfeng, Chas Leichner, Manolis Delakis, Marco Fornoni,
        Shixin Luo, Fan Yang, Weijun Wang, Colby Banbury, Chengxi Ye, Berkin
        Akin, Vaibhav Aggarwal, Tenghui Zhu, Daniele Moro, and Andrew Howard.
        2024. "MobileNetV4 -- Universal Models for the Mobile Ecosystem."
    """

    residual: bool = eqx.field(static=True)

    start_dw_conv: SingleConvBlock | None
    expand_conv: SingleConvBlock
    middle_dw_conv: SingleConvBlock | None
    proj_conv: SingleConvBlock

    ls: LayerScale | eqx.nn.Identity
    dropout: eqx.nn.Dropout
    drop_path: DropPathAdd

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        start_dw_kernel_size: int | None,
        middle_dw_kernel_size: int | None,
        middle_dw_downsample: bool = True,
        stride: int = 1,
        expand_ratio: float = 6.0,
        norm_layer: str | type[eqx.Module] = "groupnorm",
        act_layer: str | Callable | None = "relu",
        dropout: float = 0.0,
        drop_path: float = 0.0,
        init_values: float | None = None,
        residual: bool = False,
        key: PRNGKeyArray,
        **kwargs,
    ):
        key_sdwc, key_ec, key_mdwc, key_proj = jr.split(key, 4)

        norm_layer = get_norm(norm_layer)
        if act_layer is not None:
            act_layer = get_act(act_layer)

        self.start_dw_conv = (
            SingleConvBlock(
                in_channels,
                in_channels,
                kernel_size=start_dw_kernel_size,
                stride=stride if not middle_dw_downsample else 1,
                padding=(start_dw_kernel_size - 1) // 2,
                groups=in_channels,
                use_bias=False,
                norm_layer=norm_layer,
                key=key_sdwc,
            )
            if start_dw_kernel_size
            else None
        )

        expand_channels = make_divisible(in_channels * expand_ratio, 8)
        self.expand_conv = SingleConvBlock(
            in_channels,
            expand_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            use_bias=False,
            norm_layer=norm_layer,
            act_layer=act_layer,
            key=key_ec,
        )

        self.middle_dw_conv = (
            SingleConvBlock(
                expand_channels,
                expand_channels,
                kernel_size=middle_dw_kernel_size,
                stride=stride if middle_dw_downsample else 1,
                padding=(middle_dw_kernel_size - 1) // 2,
                groups=expand_channels,
                use_bias=False,
                norm_layer=norm_layer,
                act_layer=act_layer,
                key=key_mdwc,
            )
            if middle_dw_kernel_size
            else None
        )

        self.proj_conv = SingleConvBlock(
            expand_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            use_bias=False,
            norm_layer=norm_layer,
            key=key_proj,
        )

        # Ensure shapes are the same between input and output
        self.residual = residual and (stride == 1) and (in_channels == out_channels)
        self.ls = (
            LayerScale(out_channels, axis=0, init_values=init_values)
            if init_values is not None and self.residual
            else eqx.nn.Identity()
        )
        self.dropout = eqx.nn.Dropout(dropout)
        self.drop_path = DropPathAdd(drop_path)

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)
        key_sdwc, key_ec, key_mdwc, key_proj, key_dropout, key_droppath = (
            split_for_mode(key, 6, inference=inference)
        )

        out = x

        if self.start_dw_conv is not None:
            out = self.start_dw_conv(out, inference=inference, key=key_sdwc)

        out = self.expand_conv(out, inference=inference, key=key_ec)

        if self.middle_dw_conv is not None:
            out = self.middle_dw_conv(out, inference=inference, key=key_mdwc)

        out = self.proj_conv(out, inference=inference, key=key_proj)

        out = self.dropout(out, inference=inference, key=key_dropout)

        if self.residual:
            out = self.drop_path(x, self.ls(out), inference=inference, key=key_droppath)

        return out


@register_conv()
class IFormerStem(eqx.Module):
    """Two-step convolutional input stem used by iFormer variants."""

    conv1: SingleConvBlock
    fused_ib: MBConv

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        act_layer: str | Callable = "gelu",
        key: PRNGKeyArray,
        **kwargs,
    ):
        key_conv1, key_fusedib = jr.split(key, 2)

        act_layer = get_act(act_layer)

        self.conv1 = SingleConvBlock(
            in_channels=in_channels,
            out_channels=int(out_channels / 2),
            kernel_size=5,
            stride=2,
            act_layer=act_layer,
            use_bias=False,
            key=key_conv1,
        )
        self.fused_ib = MBConv(
            in_channels=int(out_channels / 2),
            out_channels=out_channels,
            kernel_size=5,
            stride=2,
            expand_ratio=4.0,
            act_layer=(act_layer, None, None),
            fuse=True,
            use_bias=False,
            key=key_fusedib,
        )

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "nc nh nw"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)
        key_conv1, key_fusedib = split_for_mode(key, 2, inference=inference)

        x = self.conv1(x, inference=inference, key=key_conv1)
        x = self.fused_ib(x, inference=inference, key=key_fusedib)

        return x


@register_conv()
class IFormerBlock(eqx.Module):
    """iFormer convolutional mixing block with depthwise and pointwise convolutions."""

    residual: bool = eqx.field(static=True)

    conv1: SingleConvBlock
    conv2: SingleConvBlock
    conv3: SingleConvBlock
    ls: LayerScale | eqx.nn.Identity
    dropout: eqx.nn.Dropout
    drop_path: DropPathAdd

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 7,
        expand_ratio: float = 3.0,
        act_layer: str | Callable = "gelu",
        dropout: float = 0.0,
        drop_path: float = 0.0,
        residual: bool = True,
        init_values: float | None = None,
        key: PRNGKeyArray,
        **kwargs,
    ):
        key_conv1, key_conv2, key_conv3 = jr.split(key, 3)
        self.residual = residual

        act_layer = get_act(act_layer)

        mid_channels = int(channels * expand_ratio)
        self.conv1 = SingleConvBlock(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            stride=1,
            groups=channels,
            act_layer=None,
            use_bias=False,
            key=key_conv1,
        )
        self.conv2 = SingleConvBlock(
            in_channels=channels,
            out_channels=mid_channels,
            kernel_size=1,
            stride=1,
            act_layer=act_layer,
            use_bias=False,
            key=key_conv2,
        )
        self.conv3 = SingleConvBlock(
            in_channels=mid_channels,
            out_channels=channels,
            kernel_size=1,
            stride=1,
            act_layer=None,
            use_bias=False,
            key=key_conv3,
        )
        self.ls = maybe_layer_scale(channels, axis=0, init_values=init_values)
        self.dropout = eqx.nn.Dropout(dropout)
        self.drop_path = DropPathAdd(drop_path)

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)
        key_conv1, key_conv2, key_conv3, key_dropout, key_droppath = split_for_mode(
            key, 5, inference=inference
        )

        out = self.conv1(x, inference=inference, key=key_conv1)
        out = self.conv2(out, inference=inference, key=key_conv2)
        out = self.conv3(out, inference=inference, key=key_conv3)
        out = self.dropout(out, inference=inference, key=key_dropout)
        if self.residual:
            out = self.drop_path(x, self.ls(out), inference=inference, key=key_droppath)

        return out


@register_conv()
class ConvNeXtBlock(eqx.Module):
    """ConvNeXt block: DwConv7x7 -> norm -> PwConv1(C->4*C) -> GELU -> [GRN] -> PwConv2(4*C->C).

    Depthwise convolution, a channel-wise norm,
    two pointwise convolutions (1x1 Conv2d),
    optional Global Response Normalization, and optional LayerScale.

    This class can be used to build ConvNeXt V1 blocks
    ("A ConvNet for the 2020s", Liu et al., 2022)
    or V2 blocks ("ConvNeXt V2: Co-designing...", Woo et al., 2023).
    V1 is the default: ``use_grn=False, init_values=1e-6``.
    V2 replaces LayerScale with a Global Response Normalization,
    inserted on the expanded 4*C dimension,
    between the activation and the second pointwise convolution:
    ``use_grn=True, init_values=None``.

    ``norm_layer`` is orthogonal to the V1/V2 choice above: it swaps the
    block's internal norm (LayerNorm2d by default, SimpleNorm2d for the
    zepto_rms size family, as in timm).

    Input/Output convention: (C, H, W).
    """

    dwconv: eqx.nn.Conv2d
    norm: eqx.Module
    pwconv1: eqx.nn.Conv2d
    act: Callable = eqx.field(static=True)
    grn: GRN | eqx.nn.Identity
    pwconv2: eqx.nn.Conv2d
    ls: LayerScale | eqx.nn.Identity
    drop_path: DropPathAdd

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 7,
        mlp_ratio: float = 4.0,
        act_layer: str | Callable = "gelu",
        norm_layer: str | type[eqx.Module] = "layernorm2d",
        use_grn: bool = False,
        drop_path: float = 0.0,
        init_values: float | None = 1e-6,
        key: PRNGKeyArray,
        **kwargs,
    ):
        key_dw, key_pw1, key_pw2 = jr.split(key, 3)

        act_layer = get_act(act_layer)
        norm_layer = get_norm(norm_layer)

        mid_channels = int(channels * mlp_ratio)
        self.dwconv = eqx.nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
            key=key_dw,
        )
        self.norm = norm_layer(channels, eps=1e-6)
        self.pwconv1 = eqx.nn.Conv2d(
            in_channels=channels,
            out_channels=mid_channels,
            kernel_size=1,
            key=key_pw1,
        )
        self.act = act_layer
        self.grn = GRN(mid_channels, eps=1e-6) if use_grn else eqx.nn.Identity()
        self.pwconv2 = eqx.nn.Conv2d(
            in_channels=mid_channels,
            out_channels=channels,
            kernel_size=1,
            key=key_pw2,
        )
        self.ls = maybe_layer_scale(channels, axis=0, init_values=init_values)
        self.drop_path = DropPathAdd(drop_path)

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ) -> Float[Array, "channels height width"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)

        out = self.dwconv(x)
        out = self.norm(out)
        out = self.act(self.pwconv1(out))
        out = self.grn(out)
        out = self.pwconv2(out)
        out = self.drop_path(x, self.ls(out), inference=inference, key=key)

        return out


@register_conv()
class GenericGhostModule(eqx.Module):
    """GhostNet v3-like module with GroupNorm and training-time branch fusion.

    - Uses shared GroupNorm after linear summations (keeps GN's batch-size robustness).
    - Preserves the linear pre-norm structure of the reference:
      primary:   [skip (identity) + scale(1x1) + Σ conv_k] → GN → act
      cheap:     [skip (identity, when ratio=2) + scale(1x1 depthwise) + Σ depthwise conv_k] → GN → act
    - Provides test-time fusion into single Conv2d layers (still followed by GN+act).

    Input/Output convention: (C, H, W).
    """

    # Static configuration
    mode: Literal["original", "shortcut"] = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    num_conv_branches: int = eqx.field(static=True)
    kernel_size: int = eqx.field(static=True)
    dw_size: int = eqx.field(static=True)
    stride: int = eqx.field(static=True)
    primary_has_skip: bool = eqx.field(static=True)
    cheap_has_skip: bool = eqx.field(static=True)

    # Runtime flags
    inference: bool

    # Inference
    primary_conv: eqx.nn.Conv2d
    cheap_operation: eqx.nn.Conv2d

    # Training
    primary_rpr_conv: tuple[eqx.nn.Conv2d, ...]
    primary_rpr_scale: eqx.nn.Conv2d | eqx.nn.Identity
    primary_shared_norm: eqx.nn.GroupNorm
    primary_activation: Callable

    cheap_rpr_conv: tuple[eqx.nn.Conv2d, ...]
    cheap_rpr_scale: eqx.nn.Conv2d | eqx.nn.Identity
    cheap_shared_norm: eqx.nn.GroupNorm
    cheap_activation: Callable

    short_conv: eqx.nn.Identity | eqx.nn.Sequential
    pool2: eqx.nn.AvgPool2d
    gate_scale: float = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 1,
        ratio: int = 2,
        dw_size: int = 3,
        stride: int = 1,
        act_layer: str | Callable = "relu",
        num_conv_branches: int = 3,
        mode: Literal["original", "shortcut"] = "original",
        key: PRNGKeyArray,
    ):
        act_layer = get_act(act_layer)

        # Key management
        key_primary, key_cheap, key_pscale, key_cscale, key_s1, key_s2, key_s3 = (
            jr.split(key, 7)
        )
        key_ps = jr.split(key_primary, num_conv_branches)
        key_cs = jr.split(key_cheap, num_conv_branches)

        init_channels = math.ceil(out_channels / ratio)
        new_channels = init_channels * (ratio - 1)

        primary_has_skip = (in_channels == init_channels) and (stride == 1)
        primary_has_scale = kernel_size > 1
        cheap_has_skip = init_channels == new_channels
        cheap_has_scale = dw_size > 1

        self.inference = False
        self.mode = mode
        self.num_conv_branches = num_conv_branches
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.dw_size = dw_size
        self.stride = stride
        self.primary_has_skip = primary_has_skip
        self.cheap_has_skip = cheap_has_skip

        # Those are actually placeholders, updated at each epoch, only used at inference time
        self.primary_conv = eqx.nn.Conv2d(
            in_channels=in_channels,
            out_channels=init_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            use_bias=False,
            key=key_primary,
        )
        self.cheap_operation = eqx.nn.Conv2d(
            in_channels=init_channels,
            out_channels=new_channels,
            kernel_size=dw_size,
            stride=1,
            padding=dw_size // 2,
            groups=init_channels,
            use_bias=False,
            key=key_cheap,
        )

        # Primary training branches
        init_num_groups = nearest_power_of_2_divisor(init_channels, 32)
        self.primary_rpr_conv = tuple(
            eqx.nn.Conv2d(
                in_channels=in_channels,
                out_channels=init_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                use_bias=False,
                key=key_ps[i],
            )
            for i in range(num_conv_branches)
        )
        self.primary_rpr_scale = (
            eqx.nn.Conv2d(
                in_channels=in_channels,
                out_channels=init_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                use_bias=False,
                key=key_pscale,
            )
            if primary_has_scale
            else eqx.nn.Identity()
        )
        self.primary_shared_norm = eqx.nn.GroupNorm(init_num_groups, init_channels)
        self.primary_activation = act_layer

        # Cheap training branches (depthwise)
        newchannels_num_groups = nearest_power_of_2_divisor(new_channels, 32)
        self.cheap_rpr_conv = tuple(
            eqx.nn.Conv2d(
                in_channels=init_channels,
                out_channels=new_channels,
                kernel_size=dw_size,
                stride=1,
                padding=dw_size // 2,
                groups=init_channels,
                use_bias=False,
                key=key_cs[i],
            )
            for i in range(self.num_conv_branches)
        )
        self.cheap_rpr_scale = (
            eqx.nn.Conv2d(
                in_channels=init_channels,
                out_channels=new_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                groups=init_channels,
                use_bias=False,
                key=key_cscale,
            )
            if cheap_has_scale
            else eqx.nn.Identity()
        )
        self.cheap_shared_norm = eqx.nn.GroupNorm(newchannels_num_groups, new_channels)
        self.cheap_activation = act_layer

        out_num_groups = nearest_power_of_2_divisor(out_channels, 32)
        self.short_conv = (
            eqx.nn.Sequential(
                [
                    eqx.nn.Conv2d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=kernel_size,
                        stride=stride,
                        padding=kernel_size // 2,
                        use_bias=False,
                        key=key_s1,
                    ),
                    eqx.nn.GroupNorm(out_num_groups, out_channels),
                    eqx.nn.Conv2d(
                        in_channels=out_channels,
                        out_channels=out_channels,
                        kernel_size=[1, 5],
                        stride=1,
                        padding=[0, 2],
                        groups=out_channels,
                        use_bias=False,
                        key=key_s2,
                    ),
                    eqx.nn.GroupNorm(out_num_groups, out_channels),
                    eqx.nn.Conv2d(
                        in_channels=out_channels,
                        out_channels=out_channels,
                        kernel_size=[5, 1],
                        stride=1,
                        padding=[2, 0],
                        groups=out_channels,
                        use_bias=False,
                        key=key_s3,
                    ),
                    eqx.nn.GroupNorm(out_num_groups, out_channels),
                ]
            )
            if mode == "shortcut"
            else eqx.nn.Identity()
        )

        self.pool2 = eqx.nn.AvgPool2d(
            kernel_size=2, stride=2, padding=0, use_ceil=False
        )
        self.gate_scale = 1.0

    def training_features(self, x):
        # Primary path pre-norm linear sum
        terms = []
        if self.primary_has_skip:
            terms.append(x)  # identity
        if not isinstance(self.primary_rpr_scale, eqx.nn.Identity):
            terms.append(self.primary_rpr_scale(x))
        terms.extend(conv(x) for conv in self.primary_rpr_conv)

        if not terms:
            # Fallback for traceable but empty branches (e.g. finalized model)
            x1 = jnp.zeros((self.primary_conv.out_channels, x.shape[1], x.shape[2]))
        else:
            x1_sum = jax.tree_util.tree_reduce(operator.add, terms)
            x1 = self.primary_activation(self.primary_shared_norm(x1_sum))

        # Cheap path pre-norm linear sum
        cheap_terms = []
        if self.cheap_has_skip:
            cheap_terms.append(x1)  # identity
        if not isinstance(self.cheap_rpr_scale, eqx.nn.Identity):
            cheap_terms.append(self.cheap_rpr_scale(x1))
        cheap_terms.extend(conv(x1) for conv in self.cheap_rpr_conv)

        if not cheap_terms:
            x2 = jnp.zeros(
                (self.cheap_operation.out_channels, x1.shape[1], x1.shape[2])
            )
        else:
            x2_sum = jax.tree_util.tree_reduce(operator.add, cheap_terms)
            x2 = self.cheap_activation(self.cheap_shared_norm(x2_sum))

        out = jnp.concatenate([x1, x2], axis=0)
        return out

    def inference_features(self, x):
        x1 = self.primary_activation(self.primary_shared_norm(self.primary_conv(x)))
        x2 = self.cheap_activation(self.cheap_shared_norm(self.cheap_operation(x1)))
        out = jnp.concatenate([x1, x2], axis=0)
        return out

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        use_inference = self.inference if inference is None else inference

        # If inference is a literal bool, use Python if to avoid tracing other branch.
        # This is necessary when training branches are removed (finalized).
        if isinstance(use_inference, bool):
            if use_inference:
                out = self.inference_features(x)
            else:
                out = self.training_features(x)
        else:
            out = jax.lax.cond(
                use_inference,
                self.inference_features,
                self.training_features,
                operand=x,
            )

        if self.mode == "shortcut":
            res = self.short_conv(self.pool2(x))
            gating = jax.image.resize(
                image=jax.nn.sigmoid(res / self.gate_scale),
                shape=(res.shape[0], out.shape[1], out.shape[2]),
                method="nearest",
            )
            out = out[: self.out_channels, :, :] * gating[: self.out_channels, :, :]

        return out


@register_conv()
class GhostBottleneck(eqx.Module):
    """Ghost bottleneck with optional SE and re-parameterizable depthwise stage."""

    # Static config
    stride: int = eqx.field(static=True)
    use_shortcut_mode_in_ghost1: bool = eqx.field(static=True)
    allow_identity_residual: bool = eqx.field(static=True)

    inference: bool

    ghost1: "GenericGhostModule"
    ghost2: "GenericGhostModule"

    dw_conv: eqx.nn.Conv2d | eqx.nn.Identity
    dw_rpr_conv: tuple[eqx.nn.Conv2d, ...]  # depthwise conv branches (no bias)
    dw_rpr_scale: eqx.nn.Conv2d | eqx.nn.Identity  # optional 1x1 depthwise (no bias)
    dw_shared_norm: eqx.nn.GroupNorm | eqx.nn.Identity

    se: eqx.Module | eqx.nn.Identity

    shortcut: eqx.nn.Sequential | eqx.nn.Identity

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        *,
        dw_kernel_size: int = 3,
        stride: int = 1,
        act_layer: str | Callable = "relu",
        se_ratio: float = 0.0,
        use_shortcut_mode_in_ghost1: bool = True,
        allow_identity_residual: bool = True,
        key: PRNGKeyArray,
        **kwargs,
    ):
        self.stride = stride
        self.inference = False
        self.allow_identity_residual = allow_identity_residual

        self.use_shortcut_mode_in_ghost1 = use_shortcut_mode_in_ghost1

        k_g1, k_g2, k_dw_main, k_dw_scale, k_sc1, k_sc2 = jr.split(key, 6)
        k_dw_list = jr.split(k_dw_main, 3)

        # ghost1 (expansion)
        self.ghost1 = GenericGhostModule(
            in_channels=in_channels,
            out_channels=mid_channels,
            kernel_size=1,
            ratio=2,
            dw_size=dw_kernel_size,
            stride=1,
            act_layer=act_layer,
            num_conv_branches=3,
            mode="shortcut" if self.use_shortcut_mode_in_ghost1 else "original",
            key=k_g1,
        )

        # Depthwise stage (only if stride > 1)
        if stride > 1:
            # Training-time branches (depthwise, no bias); no activation; shared GN after sum
            self.dw_rpr_conv = tuple(
                eqx.nn.Conv2d(
                    in_channels=mid_channels,
                    out_channels=mid_channels,
                    kernel_size=dw_kernel_size,
                    stride=stride,
                    padding=(dw_kernel_size - 1) // 2,
                    groups=mid_channels,
                    use_bias=False,
                    key=k_dw_list[i],
                )
                for i in range(3)
            )
            # Optional scale branch (1x1, depthwise, stride=stride)
            self.dw_rpr_scale = (
                eqx.nn.Conv2d(
                    in_channels=mid_channels,
                    out_channels=mid_channels,
                    kernel_size=1,
                    stride=stride,
                    padding=0,
                    groups=mid_channels,
                    use_bias=False,
                    key=k_dw_scale,
                )
                if dw_kernel_size > 1
                else eqx.nn.Identity()
            )
            # Shared GroupNorm
            num_groups_dw = nearest_power_of_2_divisor(mid_channels, 32)
            self.dw_shared_norm = eqx.nn.GroupNorm(num_groups_dw, mid_channels)

            # Inference fused depthwise conv (weights filled by update)
            self.dw_conv = eqx.nn.Conv2d(
                in_channels=mid_channels,
                out_channels=mid_channels,
                kernel_size=dw_kernel_size,
                stride=stride,
                padding=(dw_kernel_size - 1) // 2,
                groups=mid_channels,
                use_bias=False,
                key=k_dw_main,
            )
        else:
            # No depthwise stage when stride == 1
            self.dw_rpr_conv = ()
            self.dw_rpr_scale = eqx.nn.Identity()
            self.dw_shared_norm = eqx.nn.Identity()
            self.dw_conv = eqx.nn.Identity()

        # SE
        if se_ratio is not None and se_ratio > 0.0:
            # Use provided SEModule with rd_ratio=se_ratio
            self.se = SEModule(in_channels=mid_channels, rd_ratio=se_ratio, key=k_sc1)
        else:
            self.se = eqx.nn.Identity()

        # ghost2 (projection)
        self.ghost2 = GenericGhostModule(
            in_channels=mid_channels,
            out_channels=out_channels,
            kernel_size=1,
            ratio=2,
            dw_size=dw_kernel_size,
            stride=1,
            act_layer=act_layer,
            num_conv_branches=3,
            mode="original",
            key=k_g2,
        )

        # Shortcut
        if (in_channels == out_channels) and (stride == 1):
            self.shortcut = eqx.nn.Identity()
        else:
            num_groups_sc_in = nearest_power_of_2_divisor(in_channels, 32)
            num_groups_sc_out = nearest_power_of_2_divisor(out_channels, 32)
            self.shortcut = eqx.nn.Sequential(
                [
                    eqx.nn.Conv2d(
                        in_channels=in_channels,
                        out_channels=in_channels,
                        kernel_size=dw_kernel_size,
                        stride=stride,
                        padding=(dw_kernel_size - 1) // 2,
                        groups=in_channels,
                        use_bias=False,
                        key=k_sc1,
                    ),
                    eqx.nn.GroupNorm(num_groups_sc_in, in_channels),
                    eqx.nn.Conv2d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=1,
                        stride=1,
                        padding=0,
                        use_bias=False,
                        key=k_sc2,
                    ),
                    eqx.nn.GroupNorm(num_groups_sc_out, out_channels),
                ]
            )

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        use_inference = self.inference if inference is None else inference

        if key is None:
            key = default_key_for_mode(key, inference=inference)
        k_g1, k_g2 = split_for_mode(key, 2, inference=inference)
        residual = x

        x = self.ghost1(x, key=k_g1, inference=use_inference)

        if self.stride > 1:
            if isinstance(use_inference, bool):
                if use_inference:
                    x = self.dw_shared_norm(self.dw_conv(x))
                else:
                    terms = [conv(x) for conv in self.dw_rpr_conv]
                    if not isinstance(self.dw_rpr_scale, eqx.nn.Identity):
                        terms.append(self.dw_rpr_scale(x))
                    x = self.dw_shared_norm(
                        jax.tree_util.tree_reduce(operator.add, terms)
                    )
            else:
                x = jax.lax.cond(
                    use_inference,
                    lambda y: self.dw_shared_norm(self.dw_conv(y)),
                    lambda y: self.dw_shared_norm(
                        jax.tree_util.tree_reduce(
                            operator.add,
                            (
                                []
                                if isinstance(self.dw_rpr_scale, eqx.nn.Identity)
                                else [self.dw_rpr_scale(y)]
                            )
                            + [conv(y) for conv in self.dw_rpr_conv],
                        ),
                    ),
                    operand=x,
                )

        x = self.se(x)

        x = self.ghost2(x, key=k_g2, inference=use_inference)

        if not isinstance(self.shortcut, eqx.nn.Identity):
            x = x + self.shortcut(residual)
        elif self.allow_identity_residual:
            x = x + residual

        return x


def _pad_kernel_to_target(kernel: Array, target_size: tuple[int, ...]) -> Array:
    kh, kw = kernel.shape[-2], kernel.shape[-1]
    th, tw = target_size
    if (kh, kw) == (th, tw):
        return kernel
    pad_h = (th - kh) // 2
    pad_w = (tw - kw) // 2
    padding_config = [
        (0, 0),  # out_channels
        (0, 0),  # in_channels_per_group
        (pad_h, pad_h),  # height
        (pad_w, pad_w),  # width
    ]
    return jnp.pad(kernel, padding_config, mode="constant", constant_values=0)


def _make_identity_kernel_standard(out_ch: int, in_ch: int, kh: int, kw: int) -> Array:
    """Identity kernel for standard conv (groups=1). Only valid if out_ch == in_ch."""
    assert out_ch == in_ch, "Standard identity requires out_ch == in_ch."
    k = jnp.zeros((out_ch, in_ch, kh, kw))
    cy, cx = kh // 2, kw // 2
    idx = jnp.arange(out_ch)
    k = k.at[idx, idx, cy, cx].set(1.0)
    return k


def _make_identity_kernel_depthwise(out_ch: int, in_ch: int, kh: int, kw: int) -> Array:
    """Identity kernel for depthwise conv with channel multiplier m = out_ch // in_ch."""
    assert out_ch % in_ch == 0, "Depthwise identity requires out_ch multiple of in_ch."
    m = out_ch // in_ch  # channel multiplier
    k = jnp.zeros((out_ch, 1, kh, kw))
    cy, cx = kh // 2, kw // 2
    # For identity skip, we only use this when m==1 (ratio=2). Keep generic for clarity.
    for c in range(in_ch):
        for r in range(m):
            k = k.at[c * m + r, 0, cy, cx].set(1.0)
    return k


def _update_ghostmodule(module: GenericGhostModule) -> GenericGhostModule:
    """
    Fuses the training branches into the inference convolutions (weights only).
    Keeps GroupNorms; no bias is fused (bias is redundant with GN's affine).
    """
    if not isinstance(module, GenericGhostModule):
        return module

    # Fuse primary
    primary_w = jax.tree_util.tree_reduce(
        operator.add, [conv.weight for conv in module.primary_rpr_conv]
    )
    if not isinstance(module.primary_rpr_scale, eqx.nn.Identity):
        target_k = module.primary_conv.weight.shape[-2:]
        scale_w = _pad_kernel_to_target(module.primary_rpr_scale.weight, target_k)
        primary_w = primary_w + scale_w
    if module.primary_has_skip:
        kh, kw = module.primary_conv.weight.shape[-2:]
        id_w = _make_identity_kernel_standard(
            module.primary_conv.out_channels, module.primary_conv.in_channels, kh, kw
        )
        primary_w = primary_w + id_w
    fused_primary = eqx.tree_at(lambda c: c.weight, module.primary_conv, primary_w)

    # Fuse cheap (depthwise)
    cheap_w = jax.tree_util.tree_reduce(
        operator.add, [conv.weight for conv in module.cheap_rpr_conv]
    )
    if not isinstance(module.cheap_rpr_scale, eqx.nn.Identity):
        target_k = module.cheap_operation.weight.shape[-2:]
        scale_w = _pad_kernel_to_target(module.cheap_rpr_scale.weight, target_k)
        cheap_w = cheap_w + scale_w
    if module.cheap_has_skip:
        init_ch = module.primary_conv.out_channels
        new_ch = module.cheap_operation.out_channels
        kh, kw = module.cheap_operation.weight.shape[-2:]
        if new_ch == init_ch:
            id_w = _make_identity_kernel_depthwise(new_ch, init_ch, kh, kw)
            cheap_w = cheap_w + id_w
    fused_cheap = eqx.tree_at(lambda c: c.weight, module.cheap_operation, cheap_w)

    # Install fused convs
    module = eqx.tree_at(lambda m: m.primary_conv, module, fused_primary)
    module = eqx.tree_at(lambda m: m.cheap_operation, module, fused_cheap)

    return module


def _finalize_ghostmodule(module: "GenericGhostModule") -> "GenericGhostModule":
    """Finalize a GenericGhostModule for inference."""
    if not isinstance(module, GenericGhostModule):
        return module
    fused = _update_ghostmodule(module)
    # Drop training-only branches and switch to inference
    fused = eqx.tree_at(lambda m: m.primary_rpr_conv, fused, [])
    fused = eqx.tree_at(lambda m: m.cheap_rpr_conv, fused, [])
    fused = eqx.tree_at(lambda m: m.primary_rpr_scale, fused, eqx.nn.Identity())
    fused = eqx.tree_at(lambda m: m.cheap_rpr_scale, fused, eqx.nn.Identity())
    fused = eqx.tree_at(lambda m: m.inference, fused, True)
    return fused


def _update_ghostbottleneck(module: "GhostBottleneck") -> "GhostBottleneck":
    """Fuse depthwise stage and nested GhostModules for a GhostBottleneck."""
    if not isinstance(module, GhostBottleneck):
        return module

    # Fuse depthwise stage (if present)
    if module.stride > 1 and len(module.dw_rpr_conv) > 0:
        dw_w = jax.tree_util.tree_reduce(
            operator.add, [conv.weight for conv in module.dw_rpr_conv]
        )
        if not isinstance(module.dw_rpr_scale, eqx.nn.Identity):
            target_k = module.dw_conv.weight.shape[-2:]
            scale_w = _pad_kernel_to_target(module.dw_rpr_scale.weight, target_k)
            dw_w = dw_w + scale_w
        fused_dw = eqx.tree_at(lambda c: c.weight, module.dw_conv, dw_w)
        module = eqx.tree_at(lambda m: m.dw_conv, module, fused_dw)

    # Update nested GhostModules
    module = eqx.tree_at(lambda m: m.ghost1, module, _update_ghostmodule(module.ghost1))
    module = eqx.tree_at(lambda m: m.ghost2, module, _update_ghostmodule(module.ghost2))
    return module


def _finalize_ghostbottleneck(module: "GhostBottleneck") -> "GhostBottleneck":
    """Finalize a GhostBottleneck for inference."""
    if not isinstance(module, GhostBottleneck):
        return module

    fused = _update_ghostbottleneck(module)

    # Drop depthwise training branches
    if fused.stride > 1:
        fused = eqx.tree_at(lambda m: m.dw_rpr_conv, fused, [])
        fused = eqx.tree_at(lambda m: m.dw_rpr_scale, fused, eqx.nn.Identity())

    # Finalize nested GhostModules
    fused = eqx.tree_at(lambda m: m.ghost1, fused, _finalize_ghostmodule(fused.ghost1))
    fused = eqx.tree_at(lambda m: m.ghost2, fused, _finalize_ghostmodule(fused.ghost2))

    # Switch to inference
    fused = eqx.tree_at(lambda m: m.inference, fused, True)
    return fused


def update_ghostnet(
    model: eqx.Module | GenericGhostModule | GhostBottleneck,
) -> eqx.Module | GenericGhostModule | GhostBottleneck:
    """
    Recursively fuse training branches for both GenericGhostModule and GhostBottleneck.
    Keeps GroupNorm layers; no bias fusion.
    """

    def _update_leaf(m):
        if isinstance(m, GenericGhostModule):
            return _update_ghostmodule(m)
        if isinstance(m, GhostBottleneck):
            return _update_ghostbottleneck(m)
        return m

    is_leaf = lambda m: isinstance(m, (GenericGhostModule, GhostBottleneck))
    return jax.tree_util.tree_map(_update_leaf, model, is_leaf=is_leaf)


def finalize_ghostnet(
    model: eqx.Module | GenericGhostModule | GhostBottleneck,
) -> eqx.Module | GenericGhostModule | GhostBottleneck:
    """
    Recursively finalize both GenericGhostModule and GhostBottleneck for inference:
    - Fuse training branches.
    - Remove training-only branches.
    - Switch to inference path.
    """

    def _finalize_leaf(m):
        if isinstance(m, GenericGhostModule):
            return _finalize_ghostmodule(m)
        if isinstance(m, GhostBottleneck):
            return _finalize_ghostbottleneck(m)
        return m

    is_leaf = lambda m: isinstance(m, (GenericGhostModule, GhostBottleneck))
    return jax.tree_util.tree_map(_finalize_leaf, model, is_leaf=is_leaf)


@register_conv()
class PartialConv2d(eqx.Module):
    """Partial 2D convolution on the channel dimension.

    This layer applies a standard 2D convolution only to the first `C // n_dim`
    input channels and leaves the remaining channels untouched (identity). It
    follows the "partial convolution" idea used to increase throughput by
    reducing compute on a subset of channels while preserving overall tensor
    shape, as explored in [1].

    References:
      [1]. Chen et al., "Run, Don't Walk: Chasing Higher FLOPS for Faster Neural
           Networks" [arXiv:2303.03667](https://arxiv.org/abs/2303.03667).

    Implementation details:
    - Let `C` be `channels` and `c = C // n_dim`. Only the first `c`
      channels are convolved with a `Conv2d(c, c, ...)`. The remaining
      `C - c` channels are forwarded unchanged.
    - The forward pass uses a functional "update-slice" pattern
      (`x.at[:c, ...].set(y1)`), which compiles to an efficient
      `dynamic_update_slice` under XLA. With JIT buffer donation, this can be
      performed in-place by the compiler.
    - Spatial dimensions must be preserved by the convolution so that the
      updated slice matches the input slice shape (e.g., use `stride=1` and
      `padding="SAME"`). If spatial dimensions change, the slice update will
      fail with a shape error.

    Attributes
    - partial_channels: Number of channels to be convolved, computed as
            `channels // n_dim`. This is treated as a static field for
            compilation stability.
    - conv: The underlying `eqx.nn.Conv2d(c, c, ...)` applied to the first `c`
            channels.

    Notes
    - FLOPs reduction is approximately `c / C = 1 / n_dim` relative to a full
      convolution with the same kernel.
    """

    partial_channels: int = eqx.field(static=True)

    conv: eqx.nn.Conv2d

    def __init__(
        self,
        channels: int,
        n_dim: int,
        *,
        key: PRNGKeyArray,
        kernel_size: int = 3,
        padding: str | int = "SAME",
        use_bias: bool = False,
        **kwargs,
    ):
        """
        Initialize a PartialConv2d layer.

        Parameters
        - channels: Total number of input/output channels `C`.
        - n_dim: Divisor used to determine the number of convolved channels.
                 The layer will convolve `C // n_dim` channels and leave the
                 remaining channels untouched. Must be > 0, and
                 `C // n_dim` must be >= 1 for a meaningful layer.
        - key: PRNG key used to initialize the underlying convolution weights.
        - kernel_size: Convolution kernel size (passed to `eqx.nn.Conv2d`).
        - padding: Convolution padding (passed to `eqx.nn.Conv2d`). Use
                   `"SAME"` to preserve spatial dimensions with `stride=1`.
                   Integer or other forms supported by `eqx.nn.Conv2d` are also
                   accepted, but must preserve H and W for the slice update.
        - use_bias: Whether to include a bias term in the underlying convolution.
        - **kwargs: Forwarded to `eqx.nn.Conv2d` (e.g., `dilation`, `groups`).
        """
        self.partial_channels = channels // n_dim
        assert self.partial_channels >= 1, "channels // n_dim must be >= 1"
        assert self.partial_channels <= channels, (
            "Computed convolved channels exceed total channels"
        )

        if isinstance(padding, str):
            assert padding.upper() == "SAME", (
                'When padding is a string, it must be "SAME"'
            )
        else:
            # If padding is numeric, ensure it preserves H, W for stride=1
            # For Conv2d with dilation d and kernel k, effective kernel is k_eff = (k - 1) * d + 1.
            # Output H' = H + 2*pad - k_eff + 1; preserving H requires k_eff odd and pad = k_eff // 2.
            dilation = kwargs.get("dilation", 1)
            if isinstance(dilation, (tuple, list)):
                # Require isotropic dilation for simplicity
                assert len(dilation) == 2 and dilation[0] == dilation[1], (
                    "dilation must be an int or an equal pair"
                )
                dilation = dilation[0]
            assert isinstance(dilation, int) and dilation >= 1, (
                "dilation must be a positive int"
            )
            assert isinstance(kernel_size, int) and kernel_size >= 1, (
                "kernel_size must be a positive int"
            )

            k_eff = (kernel_size - 1) * dilation + 1
            assert isinstance(padding, int) and padding >= 0, (
                "padding must be a non-negative int"
            )
            assert k_eff % 2 == 1 and padding == k_eff // 2, (
                "Integer padding must preserve spatial size: require effective kernel odd and "
                f"padding == ((kernel_size-1)*dilation+1)//2; got k_eff={k_eff}, padding={padding}"
            )

        self.conv = eqx.nn.Conv2d(
            in_channels=self.partial_channels,
            out_channels=self.partial_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            use_bias=use_bias,
            key=key,
            **kwargs,
        )

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        c = self.partial_channels
        y1 = self.conv(x[:c, :, :])
        return x.at[:c, :, :].set(y1)


@register_conv()
class FasterNetBlock(eqx.Module):
    """
    FasterNet-style residual block with Partial Convolution-based spatial mixing
    and pointwise MLP, adapted to Equinox/JAX.

    Structure
    - Spatial mixing: `PartialConv2d` applies a 3×3 convolution to the first
      `C // n_dim` channels and leaves the remaining channels unchanged. This
      reduces compute while keeping the tensor shape intact. See [1].
    - Channel MLP: two pointwise (1*1) convolutions expand and then project
      channels (`C -> mlp_ratio*C -> C`), with normalization and activation
      in between.
    - Regularization: includes dropout after the MLP and optional stochastic
      depth (DropPath) on the residual branch.
    - Residual: optional residual connection `y = x + DropPath(MLP(SpatialMix(x)))`.

    Shape invariants
    - Input: `[channels, height, width]`
    - Output: `[channels, height, width]` (same spatial and channel dimensions)

    References
    - [1] Chen et al., "Run, Don't Walk: Chasing Higher FLOPS for Faster Neural
          Networks" [arXiv:2303.03667](https://arxiv.org/abs/2303.03667).

    Attributes
    - residual: Whether to use a residual connection with stochastic depth.
    - spatial_mixing: `PartialConv2d` performing partial 3×3 spatial mixing.
    - pw_conv1: Pointwise convolution expanding channels to `mlp_ratio * C`.
    - pw_conv2: Pointwise convolution projecting channels back to `C`.
    - norm: Normalization layer applied on the expanded channels.
    - act: Activation applied after normalization (defaults to identity if none).
    - dropout: Dropout applied after the MLP.
    - drop_path: Stochastic depth module for residual addition.
    """

    residual: bool = eqx.field(static=True)

    spatial_mixing: PartialConv2d
    pw_conv1: eqx.nn.Conv2d
    pw_conv2: eqx.nn.Conv2d
    norm: eqx.Module
    act: eqx.Module
    ls: LayerScale | eqx.nn.Identity
    dropout: eqx.nn.Dropout
    drop_path: DropPathAdd

    def __init__(
        self,
        channels: int,
        *,
        key: PRNGKeyArray,
        n_dim: int = 4,
        mlp_ratio: int = 3,
        norm_layer: str | type[eqx.Module] | None = "groupnorm",
        norm_max_group: int = 32,
        act_layer: str | Callable | None = "relu",
        dropout: float = 0.0,
        drop_path: float = 0.0,
        norm_kwargs: dict | None = None,
        residual: bool = True,
        init_values: float | None = None,
    ):
        """
        Initialize a FasterNetBlock.

        Parameters
        - channels: Number of input/output channels `C`.
        - key: PRNG key used to initialize submodules. Internally split for
          spatial mixing and pointwise convolutions.
        - n_dim: Divisor determining the fraction of channels convolved by
          `PartialConv2d`; the convolved channels are `C // n_dim`.
        - mlp_ratio: Expansion ratio for the MLP (1×1 convs): hidden size is
          `mlp_ratio * C`.
        - kernel_size: Kernel size for the spatial mixing convolution (passed
          to `PartialConv2d`).
        - padding: Padding for the spatial mixing convolution. Use `"SAME"`
          to preserve spatial dimensions.
        - norm_layer: Normalization constructor applied on the expanded
          channels. If `eqx.nn.GroupNorm`, the number of groups is chosen as
          the largest power-of-two divisor of `hidden_channels` not exceeding
          `norm_max_group`. If `None`, uses identity.
        - norm_max_group: Maximum group count when using `GroupNorm`.
        - act_layer: Callable used to construct an activation function. If
          `None`, uses identity. Passed to `eqx.nn.Lambda`.
        - dropout: Dropout probability applied after the MLP branch.
        - drop_path: Stochastic depth probability on the residual branch.
        - norm_kwargs: Extra keyword arguments forwarded to the normalization
          layer constructor.
        - residual: Whether to add the residual connection (with DropPath).

        Notes
        - The block preserves `[H, W]`. Ensure `PartialConv2d` is configured
          to preserve spatial dimensions (e.g., `"SAME"` padding).
        - When `norm_layer` is not `GroupNorm`, it should accept the channel
          count as its first argument.
        - The same input/output channel count `C` is used throughout the block.
        """
        norm_kwargs = {} if norm_kwargs is None else norm_kwargs

        key_sm, key_pw1, key_pw2 = jr.split(key, 3)
        self.residual = residual

        self.spatial_mixing = PartialConv2d(channels=channels, n_dim=n_dim, key=key_sm)

        hidden_channels = mlp_ratio * channels
        self.pw_conv1 = eqx.nn.Conv2d(
            channels,
            hidden_channels,
            kernel_size=1,
            stride=1,
            padding="SAME",
            use_bias=False,
            key=key_pw1,
        )
        self.pw_conv2 = eqx.nn.Conv2d(
            hidden_channels,
            channels,
            kernel_size=1,
            stride=1,
            padding="SAME",
            use_bias=False,
            key=key_pw2,
        )

        if norm_layer is not None:
            norm_layer = get_norm(norm_layer)
            if norm_layer == eqx.nn.GroupNorm:
                num_groups = nearest_power_of_2_divisor(hidden_channels, norm_max_group)
                self.norm = eqx.nn.GroupNorm(num_groups, hidden_channels, **norm_kwargs)
            else:
                self.norm = norm_layer(hidden_channels, **norm_kwargs)
        else:
            self.norm = eqx.nn.Identity()

        self.dropout = eqx.nn.Dropout(dropout)
        self.drop_path = DropPathAdd(drop_path)
        self.ls = (
            LayerScale(channels, axis=0, init_values=init_values)
            if init_values is not None and self.residual
            else eqx.nn.Identity()
        )
        act_layer = get_act(act_layer) if act_layer is not None else None
        self.act = eqx.nn.Lambda(act_layer) if act_layer else eqx.nn.Identity()

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)
        key_dropout, key_droppath = split_for_mode(key, 2, inference=inference)
        x1 = self.spatial_mixing(x, key=key, inference=inference)
        out = self.dropout(
            self.pw_conv2(self.act(self.norm(self.pw_conv1(x1)))),
            inference=inference,
            key=key_dropout,
        )

        if self.residual:
            out = self.drop_path(x, self.ls(out), inference=inference, key=key_droppath)

        return out


@register_conv()
class GLUConv(eqx.Module):
    """Convolutional gated linear unit used as a channel mixer."""

    conv1: eqx.nn.Conv2d
    conv2: eqx.nn.Conv2d
    dwconv: eqx.nn.Conv2d | eqx.nn.Identity
    norm: RMSNorm2d | eqx.nn.Identity
    act: Callable
    dr1: eqx.nn.Dropout
    dr2: eqx.nn.Dropout

    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        *,
        glu_norm: bool = True,
        glu_dwconv: bool = False,
        act_layer: str | Callable = "gelu",
        dropout: float = 0.0,
        key: PRNGKeyArray,
    ):
        act_layer = get_act(act_layer)
        key_conv1, key_conv2, key_dwconv = jr.split(key, 3)

        self.conv1 = eqx.nn.Conv2d(
            in_channels=channels,
            out_channels=hidden_channels * 2,
            kernel_size=1,
            stride=1,
            padding=0,
            use_bias=True,
            key=key_conv1,
        )
        self.conv2 = eqx.nn.Conv2d(
            in_channels=hidden_channels,
            out_channels=channels,
            kernel_size=1,
            stride=1,
            padding=0,
            use_bias=True,
            key=key_conv2,
        )
        self.dwconv = (
            eqx.nn.Conv2d(
                in_channels=hidden_channels,
                out_channels=hidden_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=hidden_channels,
                use_bias=True,
                key=key_dwconv,
            )
            if glu_dwconv
            else eqx.nn.Identity()
        )

        self.norm = RMSNorm2d(hidden_channels) if glu_norm else eqx.nn.Identity()

        self.act = act_layer
        self.dr1 = eqx.nn.Dropout(dropout)
        self.dr2 = eqx.nn.Dropout(dropout)

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)
        key_dr1, key_dr2 = split_for_mode(key, 2, inference=inference)

        x, v = jnp.split(self.conv1(x), 2)

        x = self.norm(self.act(self.dwconv(x)) * v)
        x = self.dr1(x, inference=inference, key=key_dr1)
        x = self.conv2(x)
        x = self.dr2(x, inference=inference, key=key_dr2)

        return x


def _adaptive_avg_pool1d(
    x: Float[Array, "... length"], output_size: int
) -> Float[Array, "... output_size"]:
    # torch.nn.AdaptiveAvgPool1d windows, [floor(i*L/n), ceil((i+1)*L/n)), which the
    # reference ATConv uses. They may overlap, so n > L is valid; eqx.nn.AdaptiveAvgPool1d
    # splits the axis differently and fails when L < n.
    length = x.shape[-1]
    pooled = []
    for i in range(output_size):
        start = (i * length) // output_size
        end = -(-(i + 1) * length // output_size)
        pooled.append(x[..., start:end].mean(axis=-1))
    return jnp.stack(pooled, axis=-1)


@register_conv()
class ATConv(eqx.Module):
    """
    Attentive Convolution (ATConv) layer that generates per-sample, per-channel 3×3 dynamic kernels
    and applies them as a depthwise grouped 2D convolution with linear-time cost, capturing adaptive
    routing and lateral inhibition principles identified as key advantages of self-attention over static
    convolutions[1].

    The operator first projects features, synthesizes a per-channel HWIO kernel from pooled spatial
    summaries, subtracts a learnable fraction of its channel-wise mean to induce inhibition, then
    performs a depthwise convolution followed by a 1×1 projection, matching the reference design
    that unifies attention-like expressivity with convolutional efficiency[1].

    The k*k kernel summaries average the flattened spatial map over the same windows as
    ``torch.nn.AdaptiveAvgPool1d`` in the reference implementation, so feature maps with
    fewer than k*k positions are valid.

    References:
        [1]. Yu, et al., Attentive Convolution: Unifying the Expressivity of Self-Attention with Convolutional
             Efficiency. 2025. arXiv:2510.20092
    """

    kernel_size: int = eqx.field(static=True)
    padding: int = eqx.field(static=True)

    x_proj: eqx.nn.Conv2d
    proj: eqx.nn.Conv2d
    kernel_proj: eqx.nn.Conv2d
    kernel_act: Callable
    kernel_gen: eqx.nn.Linear
    difference_control: jax.Array

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 3,
        act_layer: str | Callable = "gelu",
        use_bias: bool = True,
        key: PRNGKeyArray,
    ):
        act_layer = get_act(act_layer)
        key_xproj, key_proj, key_kp, key_kg = jr.split(key, 4)

        self.kernel_size = kernel_size
        k2 = kernel_size**2
        self.padding = kernel_size // 2

        self.x_proj = eqx.nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            stride=1,
            padding=0,
            use_bias=use_bias,
            key=key_xproj,
        )
        self.proj = eqx.nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            stride=1,
            padding=0,
            use_bias=use_bias,
            key=key_proj,
        )
        self.kernel_proj = eqx.nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=1,
            stride=1,
            padding=0,
            use_bias=use_bias,
            key=key_kp,
        )
        self.kernel_act = act_layer
        self.kernel_gen = eqx.nn.Linear(k2, k2, use_bias=use_bias, key=key_kg)
        self.difference_control = jnp.zeros((1, 1, 1, channels))

    def _generate_kernels(
        self,
        x: Float[Array, "channels height width"],
        *,
        key: PRNGKeyArray | None,
        inference: bool | None,
    ) -> Float[Array, "k k 1 channels"]:
        kernels = self.kernel_proj(x)
        kernels = _adaptive_avg_pool1d(
            rearrange(kernels, "c h w -> c (h w)"), self.kernel_size**2
        )
        kernels = self.kernel_act(kernels)
        kernels = _apply_linear(self.kernel_gen, kernels, key=key, inference=inference)
        kernels = rearrange(
            kernels, "c (k1 k2) -> k1 k2 1 c", k1=self.kernel_size, k2=self.kernel_size
        )

        return kernels

    def _apply_kernel_difference(
        self, kernels: Float[Array, "channels k k"]
    ) -> Float[Array, "channels k k"]:
        mean_kernels = kernels.mean(axis=(0, 1, 2), keepdims=True)
        factor = jax.nn.sigmoid(self.difference_control)

        return kernels - factor * mean_kernels

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        kernels = self._generate_kernels(x, key=key, inference=inference)
        kernels = self._apply_kernel_difference(kernels)

        x = self.x_proj(x)
        C, _H, _W = x.shape
        x = jax.lax.conv_general_dilated(
            x[None, ...],  # (N, C, H, W)
            kernels,  # (H, W, I=1, O=C)
            window_strides=(1, 1),
            padding=((self.padding, self.padding), (self.padding, self.padding)),
            lhs_dilation=None,
            rhs_dilation=None,
            dimension_numbers=("NCHW", "HWIO", "NCHW"),
            feature_group_count=C,  # depthwise
        )[0]

        x = self.proj(x)

        return x


@register_conv()
class ATConvBlock(eqx.Module):
    """Attentive-convolution residual block with GLU channel mixing."""

    residual: bool = eqx.field(static=True)

    token_mixer: ATConv
    channel_mixer: GLUConv
    ls1: LayerScale | eqx.nn.Identity
    ls2: LayerScale | eqx.nn.Identity
    norm1: LayerNorm2d
    norm2: LayerNorm2d
    drop_path1: DropPathAdd
    drop_path2: DropPathAdd

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 3,
        exp_rate: float = 4.0,
        act_layer: str | Callable = "gelu",
        glu_norm: bool = True,
        glu_dwconv: bool = False,
        use_bias: bool = True,
        dropout: float = 0.0,
        drop_path: float | list[float] = 0.0,
        use_layer_scale: bool = True,
        residual: bool = True,
        key: PRNGKeyArray,
        **kwargs,
    ):
        key_tm, key_cm = jr.split(key, 2)
        self.residual = residual

        hidden_features = int(channels * exp_rate)
        glu_hidden_features = int(2 * hidden_features / 3)

        self.token_mixer = ATConv(
            channels,
            kernel_size=kernel_size,
            act_layer=act_layer,
            use_bias=use_bias,
            key=key_tm,
        )
        self.channel_mixer = GLUConv(
            channels,
            hidden_channels=glu_hidden_features,
            glu_norm=glu_norm,
            glu_dwconv=glu_dwconv,
            act_layer=act_layer,
            dropout=dropout,
            key=key_cm,
        )

        self.ls1 = LayerScale(channels) if use_layer_scale else eqx.nn.Identity()
        self.ls2 = LayerScale(channels) if use_layer_scale else eqx.nn.Identity()

        self.norm1 = LayerNorm2d(channels)
        self.norm2 = LayerNorm2d(channels)

        dr1, dr2 = split_drop_path(drop_path)

        self.drop_path1 = DropPathAdd(dr1)
        self.drop_path2 = DropPathAdd(dr2)

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)
        key_tm, key_cm, key_dr1, key_dr2 = split_for_mode(key, 4, inference=inference)

        x1 = self.token_mixer(self.norm1(x), inference=inference, key=key_tm)
        if self.residual:
            x1 = self.drop_path1(
                x,
                self.ls1(x1),
                inference=inference,
                key=key_dr1,
            )
        x2 = self.channel_mixer(self.norm2(x1), inference=inference, key=key_cm)

        if self.residual:
            x2 = self.drop_path2(
                x1,
                self.ls2(x2),
                inference=inference,
                key=key_dr2,
            )

        return x2


@register_conv()
class S2Mixer(eqx.Module):
    """
    Sparse Sampling Mixer (S2-Mixer) from FreeNet.

    It samples multiple segments of partially continuous signals across spatial
    and channel dimensions for convolutional processing using Sparse-wise
    Convolutions (SWConv). It splits the input channels into mixed branches
    and an identity branch. The mixed branches use dilated convolutions to
    capture long-range dependencies efficiently.

    Attributes:
        mix_convs: Tuple of convolutional blocks for the mixing branches.
        split_indices: Indices used to split the input tensor along the channel dimension.
    """

    mix_convs: tuple[eqx.nn.Conv2d, ...]
    split_indices: list[int] = eqx.field(static=True)

    def __init__(
        self,
        channels: int,
        *,
        key: PRNGKeyArray,
        sampling_ratio: float = 0.125,
        kernel_sizes: Sequence[int] = [5, 7],
        dilations: Sequence[int] = [2, 2],
    ):
        """
        Args:
            channels: Input/output channel count.
            sampling_ratio: Ratio of channels used for each mixing branch.
            kernel_sizes: Kernel sizes for the SWConvs (default: [5, 7]).
            dilations: Dilation rates for the SWConvs (default: [2, 2]).
        """
        mix_channels = int(channels * sampling_ratio)
        num_branches = len(kernel_sizes)

        # Calculate split indices: [mix_dim, mix_dim*2, ...]
        # The remainder will be the identity branch.
        self.split_indices = [mix_channels * (i + 1) for i in range(num_branches)]

        if self.split_indices[-1] > channels:
            raise ValueError(
                "Sampling ratio and number of branches exceed total channels."
            )

        keys = jr.split(key, num_branches)
        mix_convs = []

        for i, (k, d) in enumerate(zip(kernel_sizes, dilations)):
            mix_convs.append(
                eqx.nn.Conv2d(
                    mix_channels,
                    mix_channels,
                    kernel_size=k,
                    stride=1,
                    dilation=d,
                    padding="SAME",
                    groups=mix_channels,
                    use_bias=False,
                    key=keys[i],
                )
            )
        self.mix_convs = tuple(mix_convs)

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        # Split channels: [branch1_in, branch2_in, ..., identity_in]
        splits = jnp.split(x, self.split_indices, axis=0)

        outs = [conv(splits[i]) for i, conv in enumerate(self.mix_convs)]
        # remaining identity channels
        outs.append(splits[-1])

        return jnp.concatenate(outs, axis=0)


@register_conv()
class ShiftNeck(eqx.Module):
    """
    ShiftNeck of the FreeNet model.

    It takes an input tensor, generates a global bias
    using a bottleneck MLP (reduction ratio 8), and adds this bias
    to the original input.

    Architecture:
    Input -> GAP -> Reduce(1/8) -> Act -> Expand(8) -> Broadcast -> Add -> Output
    """

    reduce: eqx.nn.Conv2d
    expand: eqx.nn.Conv2d
    act: Callable

    def __init__(
        self,
        channels: int,
        *,
        key: PRNGKeyArray,
        reduction_ratio: int = 8,
        act_layer: str | Callable = "relu",
    ):
        """
        Args:
            channels: Input/output channel count (usually 2c in ShiftFFN).
            reduction_ratio: Reduction factor for the bottleneck (default 8).
        """
        act_layer = get_act(act_layer)
        key_r, key_e = jr.split(key, 2)

        hidden_channels = max(1, channels // reduction_ratio)

        self.reduce = eqx.nn.Conv2d(
            in_channels=channels,
            out_channels=hidden_channels,
            kernel_size=1,
            use_bias=True,
            key=key_r,
        )

        self.act = act_layer

        self.expand = eqx.nn.Conv2d(
            in_channels=hidden_channels,
            out_channels=channels,
            kernel_size=1,
            use_bias=True,
            key=key_e,
        )

    def __call__(
        self,
        x: Float[Array, "c h w"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "c h w"]:
        gap = jnp.mean(x, axis=(1, 2), keepdims=True)

        bias = self.reduce(gap)
        bias = self.act(bias)
        bias = self.expand(bias)

        return x + bias


@register_conv()
class ShiftFFN(eqx.Module):
    """
    Shift Feed-Forward Network (ShiftFFN) matching Diagram (d).

    Flow:
    1. Proj 2x: c -> 2c
    2. Split:
       - Branch A: Identity (2c)
       - Branch B: ShiftNeck (2c -> 2c biased)
    3. Concat: A + B -> 4c
    4. Act
    5. Proj 1/4x: 4c -> c
    """

    conv1: eqx.nn.Conv2d
    shift_neck: ShiftNeck
    conv2: eqx.nn.Conv2d
    act: Callable

    def __init__(
        self,
        channels: int,
        *,
        key: PRNGKeyArray,
        expansion_ratio_first: int = 2,
        neck_reduction_ratio: int = 8,
        act_layer: str | Callable = "gelu",
    ):
        act_layer = get_act(act_layer)
        key_c1, key_sn, key_c2 = jr.split(key, 3)

        mid_channels = channels * expansion_ratio_first

        self.conv1 = eqx.nn.Conv2d(
            in_channels=channels,
            out_channels=mid_channels,
            kernel_size=1,
            use_bias=True,
            key=key_c1,
        )

        self.shift_neck = ShiftNeck(
            channels=mid_channels,
            reduction_ratio=neck_reduction_ratio,
            act_layer=act_layer,
            key=key_sn,
        )

        self.act = act_layer

        self.conv2 = eqx.nn.Conv2d(
            in_channels=mid_channels * 2,
            out_channels=channels,
            kernel_size=1,
            use_bias=True,
            key=key_c2,
        )

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        x_expanded = self.conv1(x)
        x_biased = self.shift_neck(x_expanded, key=key, inference=inference)

        x_cat = jnp.concatenate([x_expanded, x_biased], axis=0)
        x_cat = self.act(x_cat)

        x_out = self.conv2(x_cat)

        return x_out


@register_conv()
class FreeNetBlock(eqx.Module):
    """
    FreeNet Block combining S2-Mixer and ShiftFFN.

    Structure:
    Input -> [S2-Mixer] -> [Norm] -> [ShiftFFN] -> Output

    The authors explicitly mention eliminating the residual branch between
    the token mixer and channel mixer to form a single shortcut branch.
    Thus, the residual connection wraps the entire sequence.

    Reference:
        [1.] Yu, Hao, Haoyu Chen, Wei Peng, Xu Cheng, and Guoying Zhao. 2025.
          "FreeNet: Liberating Depth-Wise Separable Operations for Building
          Faster Mobile Vision Architectures." in AAAI conference on artificial
          intelligence (AAAI).
    """

    residual: bool = eqx.field(static=True)

    mixer: S2Mixer
    norm: eqx.Module
    ffn: ShiftFFN
    ls: LayerScale | eqx.nn.Identity
    drop_path: DropPathAdd

    def __init__(
        self,
        channels: int,
        *,
        key: PRNGKeyArray,
        mixer_ratio: float = 0.125,
        mixer_kernel_sizes: Sequence[int] = [5, 7],
        mixer_dilations: Sequence[int] = [2, 2],
        ffn_expansion: int = 2,
        norm_layer: str | type[eqx.Module] | None = "groupnorm",
        norm_kwargs: dict | None = None,
        drop_path: float = 0.0,
        act_layer: str | Callable = "gelu",
        init_values: float | None = None,
        residual: bool = True,
        **kwargs,
    ):
        norm_kwargs = {} if norm_kwargs is None else norm_kwargs
        act_layer = get_act(act_layer)
        if norm_layer is not None:
            norm_layer = get_norm(norm_layer)
        key_mix, key_ffn = jr.split(key, 2)
        self.residual = residual

        self.mixer = S2Mixer(
            channels=channels,
            sampling_ratio=mixer_ratio,
            kernel_sizes=mixer_kernel_sizes,
            dilations=mixer_dilations,
            key=key_mix,
        )

        if norm_layer == eqx.nn.GroupNorm:
            num_groups = nearest_power_of_2_divisor(channels, 32)
            self.norm = eqx.nn.GroupNorm(num_groups, channels, **norm_kwargs)
        elif norm_layer is not None:
            self.norm = norm_layer(channels, **norm_kwargs)
        else:
            self.norm = eqx.nn.Identity()

        self.ffn = ShiftFFN(
            channels=channels,
            expansion_ratio_first=ffn_expansion,
            act_layer=act_layer,
            key=key_ffn,
        )

        self.ls = (
            LayerScale(channels, axis=0, init_values=init_values)
            if init_values is not None and self.residual
            else eqx.nn.Identity()
        )
        self.drop_path = DropPathAdd(drop_path)

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        if key is None:
            key = default_key_for_mode(key, inference=inference)
        key_mix, key_ffn, key_dp = split_for_mode(key, 3, inference=inference)

        out = self.ffn(
            self.norm(self.mixer(x, key=key_mix, inference=inference)),
            inference=inference,
            key=key_ffn,
        )

        if self.residual:
            out = self.drop_path(x, self.ls(out), inference=inference, key=key_dp)

        return out
