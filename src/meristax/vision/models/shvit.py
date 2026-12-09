__all__ = ["SHViT"]


from collections.abc import Callable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from einops import reduce
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core._prng import split_for_mode
from meristax.core.intermediates import intermediate_indices
from meristax.core.layers._apply import _apply_linear
from meristax.core.layers.activation import get_act
from meristax.core.layers.generic import BlockChunk, Residual
from meristax.core.layers.norm import get_norm
from meristax.core.layers.weight_init import init_linear
from meristax.registry import register_model
from meristax.utils import nearest_power_of_2_divisor, to_list
from meristax.vision.layers import get_layer
from meristax.vision.layers.attention import SHSA
from meristax.vision.layers.convolution import DoubleConvBlock, SingleConvBlock
from meristax.vision.layers.downsample import _shvit_ffn


class BasicBlock(eqx.Module):
    """Basic processing block combining convolution, attention and FFN.

    Processes features through three stages:
    1. Depthwise convolution with group normalization
    2. Optional SHSA (Single Head Self-Attention) mixer
    3. Feed-forward network of two pointwise convolutions, ``2 * dim`` wide

    This is the official ``BasicBlock`` (ysj9909/SHViT ``model/shvit.py`` at
    6a729cc, lines 153-166), whose ``Conv2d_BN`` convolutions have no bias.

    Attributes:
        conv: Depthwise convolution with normalization and residual
        mixer: Residual SHSA attention, or ``None`` if block_type != 's'
        ffn: Feed-forward network using convolutions
    """

    conv: Residual
    mixer: Residual | None
    ffn: DoubleConvBlock

    def __init__(
        self,
        dim: int,
        qk_dim: int,
        pdim: int,
        block_type: str,
        *,
        key: PRNGKeyArray,
        act_layer: Callable = jax.nn.relu,
        drop_path: float = 0.0,
        norm_max_group: int = 32,
        **kwargs,
    ):
        key_conv1, key_shsa, key_conv2 = jr.split(key, 3)
        num_groups = nearest_power_of_2_divisor(dim, norm_max_group)
        self.conv = Residual(
            eqx.nn.Sequential(
                [
                    eqx.nn.Conv(
                        num_spatial_dims=2,
                        in_channels=dim,
                        out_channels=dim,
                        kernel_size=3,
                        stride=1,
                        padding=1,
                        groups=dim,
                        use_bias=False,
                        key=key_conv1,
                    ),
                    # The official BasicBlock builds the depthwise convolution
                    # with Conv2d_BN(bn_weight_init=0) (model/shvit.py at 6a729cc).
                    eqx.tree_at(
                        lambda norm: norm.weight,
                        eqx.nn.GroupNorm(num_groups, dim),
                        replace_fn=jnp.zeros_like,
                    ),
                ]
            ),
            drop_path=drop_path,
        )
        self.mixer = (
            Residual(
                SHSA(
                    dim,
                    qk_dim,
                    pdim,
                    norm_max_group=norm_max_group,
                    key=key_shsa,
                ),
                drop_path=drop_path,
            )
            if block_type == "s"
            else None
        )
        self.ffn = _shvit_ffn(
            dim,
            act_layer=act_layer,
            drop_path=drop_path,
            norm_max_group=norm_max_group,
            key=key_conv2,
        )

    def __call__(
        self,
        x: Float[Array, "seqlen dim"],
        key: PRNGKeyArray,
        inference: bool | None = None,
    ) -> Float[Array, "seqlen dim"]:
        key_conv, key_mixer, key_ffn = split_for_mode(key, 3, inference=inference)
        x = self.conv(x, inference=inference, key=key_conv)
        if self.mixer is not None:
            x = self.mixer(x, inference=inference, key=key_mixer)
        return self.ffn(x, inference=inference, key=key_ffn)


@register_model("shvit", modality="vision")
class SHViT(eqx.Module):
    """Single Head Vision Transformer (SHViT)[1].

    A vision transformer that processes images through a simplified architecture
    combining convolutions and self-attention mechanisms. Features progressive
    spatial reduction and channel expansion through multiple stages.
    ``norm_max_group`` caps the group count of every channel GroupNorm.

    The layout is the official one (ysj9909/SHViT ``model/shvit.py`` at
    6a729cc, lines 169-229): a 16x patchify stem, then stages whose first
    block, from the second stage on, is the downsampler, so each stage output
    is at that stage's width, as the detection backbone taps them
    (``downstream/shvit.py`` lines 301-310). The official presets
    (``model/build.py``) use ``block_type=("i", "s", "s")``, ``qk_dim=16`` and
    S1 ``dim=(128, 224, 320)``, ``pdim=(32, 48, 68)``, ``depths=(2, 4, 5)``;
    S2 ``dim=(128, 308, 448)``, ``pdim=(32, 66, 96)``, ``depths=(2, 4, 5)``;
    S3 ``dim=(192, 352, 448)``, ``pdim=(48, 75, 96)``, ``depths=(3, 5, 5)``;
    S4 ``dim=(224, 336, 448)``, ``pdim=(48, 72, 96)``, ``depths=(4, 7, 6)``.
    BatchNorm is replaced by GroupNorm and the head's BatchNorm1d by
    ``norm_layer``; with the default LayerNorm, every preset has the official
    parameter count.

    Attributes:
        patch_embed: Initial patch embedding through conv layers
        blocks: List of processing blocks with downsampling
        norm: The official head's BatchNorm1d (``BN_Linear.bn``), ``Identity``
            without classes. It sits at the top-level path ``norm``, as in the
            other Meristax backbones, so it is not tagged ``head`` and
            head-only training leaves it frozen.
        head: The official head's linear layer (``BN_Linear.l``), ``Identity``
            without classes

    References:
        [1]: Yun, et al., 2024. https://arxiv.org/abs/2401.16456
    """

    patch_embed: eqx.nn.Sequential
    blocks: tuple[eqx.Module, ...]
    norm: eqx.Module
    head: eqx.Module

    def __init__(
        self,
        in_channels: int = 3,
        dim: Sequence[int] = (128, 256, 384),
        pdim: Sequence[int] = (32, 64, 96),
        qk_dim: Sequence[int] = (16, 16, 16),
        depths: Sequence[int] = (1, 2, 3),
        block_type: Sequence[str] = ("s", "s", "s"),
        *,
        key: PRNGKeyArray,
        act_layer: str | Callable = "relu",
        norm_layer: str | type[eqx.Module] = "layernorm",
        norm_max_group: int = 32,
        drop_path_rate: float = 0.0,
        drop_path_uniform: bool = False,
        num_classes: int | None = 1000,
        **kwargs,
    ):
        act_layer = get_act(act_layer)
        norm_layer = get_norm(norm_layer)

        key_conv1, key_conv2, key_conv3, key_conv4, key_head, *block_subkeys = jr.split(
            key, 5 + len(depths)
        )

        n_chunks = len(depths)
        dims = to_list(dim, n_chunks)

        self.patch_embed = eqx.nn.Sequential(
            [
                SingleConvBlock(
                    in_channels=in_channels,
                    out_channels=dims[0] // 8,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    use_bias=False,
                    act_layer=act_layer,
                    norm_max_group=norm_max_group,
                    key=key_conv1,
                ),
                SingleConvBlock(
                    in_channels=dims[0] // 8,
                    out_channels=dims[0] // 4,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    use_bias=False,
                    act_layer=act_layer,
                    norm_max_group=norm_max_group,
                    key=key_conv2,
                ),
                SingleConvBlock(
                    in_channels=dims[0] // 4,
                    out_channels=dims[0] // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    use_bias=False,
                    act_layer=act_layer,
                    norm_max_group=norm_max_group,
                    key=key_conv3,
                ),
                SingleConvBlock(
                    in_channels=dims[0] // 2,
                    out_channels=dims[0],
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    use_bias=False,
                    act_layer=lambda x: x,
                    norm_max_group=norm_max_group,
                    key=key_conv4,
                ),
            ]
        )

        dpr = (
            np.linspace(0.0, drop_path_rate, n_chunks).tolist()
            if not drop_path_uniform
            else to_list(drop_path_rate, n_chunks)
        )

        qk_dims = to_list(qk_dim, n_chunks)
        pdims = to_list(pdim, n_chunks)
        block_types = to_list(block_type, n_chunks)
        self.blocks = tuple(
            BlockChunk(
                depth=depth,
                module=BasicBlock,
                module_kwargs={
                    "dim": dims[i],
                    "qk_dim": qk_dims[i],
                    "pdim": pdims[i],
                    "block_type": block_types[i],
                    "act_layer": act_layer,
                    "norm_max_group": norm_max_group,
                },
                downsampler="pwsedownsampler" if i > 0 else None,
                downsampler_kwargs=(
                    {
                        "in_channels": dims[i - 1],
                        "out_channels": dims[i],
                        "act_layer": act_layer,
                        "norm_max_group": norm_max_group,
                    }
                    if i > 0
                    else {}
                ),
                downsampler_needs_key=i > 0,
                drop_path=dpr[i],
                layer_resolver=get_layer,
                key=block_subkeys[i],
            )
            for i, depth in enumerate(depths)
        )

        # The norm is the BatchNorm1d of the official BN_Linear head, so a
        # headless model returns the raw pooled features, as the official
        # Identity head does (model/shvit.py line 212).
        has_head = num_classes is not None and num_classes > 0
        self.norm = norm_layer(dims[-1]) if has_head else eqx.nn.Identity()
        # The official BN_Linear head draws its weight from
        # trunc_normal_(std=0.02) with a zero bias.
        self.head = (
            init_linear(
                eqx.nn.Linear(dims[-1], num_classes, key=key_head),
                "timm",
                "head",
                key=key_head,
            )
            if has_head
            else eqx.nn.Identity()
        )

    def features(
        self,
        x: Float[Array, "..."],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "..."]:
        keys = split_for_mode(key, len(self.blocks), inference=inference)

        x = self.patch_embed(x)
        for i, blk in enumerate(self.blocks):
            x = blk(x, inference=inference, key=keys[i])

        return x

    def intermediate_features(
        self,
        x: Float[Array, "..."],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        indices: Sequence[int] | None = None,
        n_last_blocks: int | None = None,
    ) -> tuple[Float[Array, "..."], ...]:
        """Return selected native stem/stage outputs."""

        total = len(self.blocks) + 1
        wanted = intermediate_indices(
            total, indices=indices, n_last_blocks=n_last_blocks
        )
        keys = split_for_mode(key, len(self.blocks), inference=inference)
        outputs = []

        x = self.patch_embed(x)
        if 0 in wanted:
            outputs.append(x)
        for i, blk in enumerate(self.blocks, start=1):
            x = blk(x, inference=inference, key=keys[i - 1])
            if i in wanted:
                outputs.append(x)

        return tuple(outputs)

    def __call__(
        self,
        x: Float[Array, "..."],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "..."]:
        """Process input image through the full SHViT network.

        Args:
            x: Input image tensor
            inference: Whether to run stochastic layers in inference mode;
                True disables dropout and drop-path.
            key: PRNG key for random operations

        Returns:
            Classification logits for each class
        """
        x = self.features(x, inference=inference, key=key)
        x = reduce(x, "c h w -> c", "mean")
        x = self.norm(x)
        x = _apply_linear(self.head, x, key=key, inference=inference)

        return x
