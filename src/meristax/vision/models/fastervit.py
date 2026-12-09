__all__ = ["FasterViT"]

from collections.abc import Callable, Sequence
from typing import Literal

import equinox as eqx
import jax
import jax.random as jr
from einops import rearrange
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core._prng import site_key, split_for_mode
from meristax.core.intermediates import intermediate_indices
from meristax.core.layers._apply import _apply_linear
from meristax.core.layers.activation import get_act
from meristax.core.layers.ffn import get_ffn
from meristax.core.layers.norm import LayerNorm2d, get_norm
from meristax.core.layers.weight_init import init_weights
from meristax.registry import register_model
from meristax.utils import make_drop_path_schedule, pool_sd, to_list
from meristax.vision.layers import get_layer
from meristax.vision.layers.attention import HATBlock
from meristax.vision.layers.convolution import DoubleConvBlock
from meristax.vision.layers.patch import ConvPatchEmbed

_DOUBLE_CONV_CONFIG_KEYS = frozenset(
    (
        "channels",
        "hidden_channels",
        "kernel_size",
        "stride",
        "padding",
        "use_bias",
        "act_layer",
        "norm_max_group",
        "dropout",
        "drop_path",
        "init_values",
    )
)


class TokenInitializer(eqx.Module):
    """Initializes and processes carrier tokens for the network.

    Creates carrier tokens by applying positional embeddings and pooling
    to the input features. Used to generate global tokens for attention.
    """

    ct_size: int = eqx.field(static=True)
    stride: int = eqx.field(static=True)
    kernel: int = eqx.field(static=True)

    pos_embed: eqx.nn.Conv
    pool: eqx.nn.AvgPool2d

    def __init__(
        self,
        dim: int,
        input_resolution: int,
        window_size: int,
        *,
        key: PRNGKeyArray,
        ct_size: int = 1,
        **kwargs,
    ):
        self.ct_size = ct_size
        output_size = int(ct_size * input_resolution / window_size)
        self.stride = int(input_resolution / output_size)
        self.kernel = int(input_resolution - (output_size - 1) * self.stride)

        self.pos_embed = eqx.nn.Conv(
            num_spatial_dims=2,
            in_channels=dim,
            out_channels=dim,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dim,
            key=key,
        )
        self.pool = eqx.nn.AvgPool2d(kernel_size=self.kernel, stride=self.stride)

    def __call__(
        self,
        x: Float[Array, "channels height weight"],
    ) -> Float[Array, "new_channels seqlen"]:
        x = self.pos_embed(x)
        x = self.pool(x)

        ct = rearrange(
            x, "c (h h1) (w w1) -> (h w h1 w1) c", h1=self.ct_size, w1=self.ct_size
        )

        return ct


class Downsample(eqx.Module):
    """FasterViT stage downsampler: channel LayerNorm, then a stride-2 conv.

    Halves the resolution and doubles the channels with a bias-free 3x3
    convolution, as the reference ``Downsample`` (NVlabs/FasterViT
    ``faster_vit.py`` lines 410-440 at 22154cc; timm's ``LayerNorm2d`` eps is
    1e-6).
    """

    norm: LayerNorm2d
    reduction: eqx.nn.Conv2d

    def __init__(self, in_channels: int, *, key: PRNGKeyArray):
        self.norm = LayerNorm2d(in_channels, eps=1e-6)
        self.reduction = eqx.nn.Conv2d(
            in_channels,
            2 * in_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            use_bias=False,
            key=key,
        )

    def __call__(
        self, x: Float[Array, "channels height width"], *args, **kwargs
    ) -> Float[Array, "out_channels new_height new_width"]:
        return self.reduction(self.norm(x))


class BlockChunk(eqx.Module):
    """A chunk of processing blocks with optional downsampling and global tokenization.

    Handles a sequence of processing blocks (either ConvBlock or HATBlock),
    with support for window partitioning, global tokenization, and downsampling.
    """

    reshape: bool = eqx.field(static=True)
    downsampler_contains_dropout: bool = eqx.field(static=True)
    is_hat: bool = eqx.field(static=True)
    ct_size: int = eqx.field(static=True)
    window_size: int = eqx.field(static=True)
    do_gt: bool = eqx.field(static=True)

    blocks: tuple[eqx.Module, ...]
    downsample: eqx.Module
    global_tokenizer: TokenInitializer | eqx.nn.Identity

    def __init__(
        self,
        input_resolution: int,
        window_size: int,
        depth: int,
        *,
        key: PRNGKeyArray,
        block: str | type[eqx.Module] = "hatblock",
        downsampler: str | type[eqx.Module] = Downsample,
        downsampler_contains_dropout: bool = False,
        only_local: bool = False,
        hierarchy: bool = True,
        ct_size: int = 1,
        **kwargs,
    ):
        block = get_layer(block)
        downsampler = get_layer(downsampler)
        key_ds, key_gt, *block_subkeys = jr.split(key, depth + 2)
        if not issubclass(downsampler, eqx.nn.Identity) and kwargs.get("dim") is None:
            raise ValueError("Using a downsampler requires passing a `dim` argument.")

        self.reshape = True
        self.downsampler_contains_dropout = downsampler_contains_dropout
        self.is_hat = block is HATBlock
        self.ct_size = ct_size
        self.window_size = window_size

        keys_to_spread = [
            k for k, v in kwargs.items() if isinstance(v, list) and len(v) == depth
        ]

        blocks = []
        for i in range(depth):
            config = kwargs | {k: kwargs[k][i] for k in keys_to_spread}
            if block is DoubleConvBlock:
                # The reference ConvBlock keeps nn.Conv2d's default bias.
                config = {"use_bias": True} | config | {"channels": config["dim"]}
                config = {
                    k: v for k, v in config.items() if k in _DOUBLE_CONV_CONFIG_KEYS
                }

            if self.is_hat:
                config = config | {
                    "sr_ratio": (
                        input_resolution // window_size if not only_local else 1
                    ),
                    "window_size": window_size,
                    "last": i == depth - 1,
                    "ct_size": self.ct_size,
                }

            blocks.append(
                block(**config, key=block_subkeys[i]),
            )
        self.blocks = tuple(blocks)

        self.downsample = downsampler(in_channels=kwargs.get("dim"), key=key_ds)

        if (
            len(self.blocks)
            and not only_local
            and input_resolution // window_size > 1
            and hierarchy
            and self.is_hat
        ):
            self.do_gt = True
            self.global_tokenizer = TokenInitializer(
                kwargs["dim"],
                input_resolution,
                window_size,
                ct_size=self.ct_size,
                key=key_gt,
            )
        else:
            self.do_gt = False
            self.global_tokenizer = eqx.nn.Identity()

    def window_partition(
        self,
        x: Float[Array, "channels height width"],
        window_size: int,
    ) -> Float[Array, "patches window_size channels"]:
        """Partition input tensor into windows.

        Args:
            x: Input tensor of shape (channels, height, width)
            window_size: Size of each window

        Returns:
            Tensor partitioned into windows of specified size
        """
        return rearrange(
            x,
            "c (h h1) (w w1) -> (h w) (h1 w1) c",
            h1=window_size,
            w1=window_size,
        )

    def window_reverse(
        self,
        x: Float[Array, "patches window_size channels"],
        window_size: int,
        h: int,
        w: int,
    ) -> Float[Array, "channels height width"]:
        """Reverse window partitioning to original tensor shape.

        Args:
            x: Window partitioned tensor
            window_size: Size of each window
            h: Original height
            w: Original width

        Returns:
            Tensor restored to original spatial dimensions
        """
        return rearrange(
            x,
            "(h w) (h1 w1) c -> c (h h1) (w w1)",
            h=h // window_size,
            w=w // window_size,
            h1=window_size,
            w1=window_size,
        )

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray,
        inference: bool | None = None,
    ) -> Float[Array, "..."]:
        keys = split_for_mode(key, len(self.blocks), inference=inference)
        ct = self.global_tokenizer(x) if self.do_gt else None
        _c, h, w = x.shape

        if self.is_hat:
            x = self.window_partition(x, self.window_size)
            for blk, key_block in zip(self.blocks, keys):
                x, ct = blk(x, ct, key=key_block, inference=inference)
            x = self.window_reverse(x, self.window_size, h, w)
        else:
            for blk, key_block in zip(self.blocks, keys):
                x = blk(x, inference=inference, key=key_block)

        if self.downsampler_contains_dropout:
            # ``key`` is already split for the blocks; a site key keeps the
            # downsampler's draws independent of theirs.
            x = self.downsample(
                x, inference=inference, key=site_key(key, 0, inference=inference)
            )
        else:
            x = self.downsample(x)

        return x


@register_model("fastervit", modality="vision")
class FasterViT(eqx.Module):
    """FasterViT: Fast Vision Transformers with Hierarchical Attention[1]

    Implements a vision transformer architecture that combines convolution and
    hierarchical attention mechanisms for efficient image processing. Features
    carrier tokens, window attention, and progressive feature resolution reduction.

    References:
        [1]: Hatamizadeh, et al., 2023. https://arxiv.org/abs/2306.06189
    """

    patch_embed: ConvPatchEmbed
    blocks: tuple[eqx.Module, ...]
    norm: eqx.Module
    head: eqx.Module

    dim: int = eqx.field(static=True)
    global_pool: str = eqx.field(static=True)

    def __init__(
        self,
        img_size: int,
        in_channels: int,
        dim: int,
        in_dim: int,
        num_heads: int | list[int],
        hat: bool | list[bool],
        depths: list[int],
        window_size: int | list[int],
        ct_size: int,
        *,
        key: PRNGKeyArray,
        drop_path_rate: float = 0.0,
        drop_path_uniform: bool = False,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        act_layer: str | Callable = "exactgelu",
        attn_layer: str | type[eqx.Module] = "windowedattention",
        ffn_layer: str | type[eqx.Module] = "mlp",
        ffn_bias: bool = True,
        norm_layer: str | type[eqx.Module] = "layernorm",
        init_values: float | None = None,
        ls_convblock: bool = False,
        do_propagation: bool = False,
        global_pool: Literal["", "token", "avg", "avgmax", "max"] = "avg",
        num_classes: int | None = 1000,
        **kwargs,
    ):
        act_layer = get_act(act_layer)
        ffn_layer = get_ffn(ffn_layer)
        norm_layer = get_norm(norm_layer)

        depth = sum(depths)
        key_patchemb, key_init, _key_cls, _key_reg, key_head, *block_subkeys = jr.split(
            key, 5 + len(depths)
        )
        self.dim = dim
        self.global_pool = global_pool

        self.patch_embed = ConvPatchEmbed(
            in_channels=in_channels,
            hidden_channels=in_dim,
            embed_dim=dim,
            key=key_patchemb,
        )

        dpr = make_drop_path_schedule(
            drop_path_rate, [depth], uniform=drop_path_uniform
        )

        n_chunks = len(depths)
        num_heads = to_list(num_heads, n_chunks)
        hat = to_list(hat, n_chunks)
        attn_layer = to_list(attn_layer, n_chunks)
        window_size = to_list(window_size, n_chunks)
        self.blocks = tuple(
            BlockChunk(
                block="doubleconvblock" if i < 2 else "hatblock",
                dim=int(dim * 2**i),
                depth=depth,
                input_resolution=int(2 ** (-2 - i) * img_size),
                window_size=window_size[i],
                ct_size=ct_size,
                num_heads=num_heads[i],
                mlp_ratio=mlp_ratio,
                drop_path=dpr[sum(depths[:i]) : sum(depths[: i + 1])],
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                qk_norm=qk_norm,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                act_layer=act_layer,
                attn_layer=attn_layer[i],
                ffn_layer=ffn_layer,
                ffn_bias=ffn_bias,
                norm_layer=norm_layer,
                init_values=None if i < 2 and not ls_convblock else init_values,
                downsampler=Downsample if i < len(depths) - 1 else eqx.nn.Identity,
                only_local=not hat[i],
                do_propagation=do_propagation,
                key=block_subkeys[i],
            )
            for i, depth in enumerate(depths)
        )

        num_features = int(dim * 2 ** (len(depths) - 1))
        self.norm = norm_layer(num_features)
        self.head = (
            eqx.nn.Linear(num_features, num_classes, key=key_head)
            if num_classes is not None and num_classes > 0
            else eqx.nn.Identity()
        )
        # The official _init_weights draws every linear weight from
        # trunc_normal_(std=0.02) with a zero bias and keeps PyTorch's default
        # convolutions.
        self.patch_embed, self.blocks, self.head = init_weights(
            (self.patch_embed, self.blocks, self.head), "timm", key=key_init
        )

    def features(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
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
        _key_posdrop, *block_subkeys = split_for_mode(
            key, len(self.blocks) + 1, inference=inference
        )
        x = self.patch_embed(x)

        for blk, key_block in zip(self.blocks, block_subkeys):
            x = blk(x, inference=inference, key=key_block)

        x = rearrange(x, "c h w -> (h w) c")

        return x

    def intermediate_features(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        indices: Sequence[int] | None = None,
        n_last_blocks: int | None = None,
    ) -> tuple[Float[Array, "..."], ...]:
        """Return selected native patch/stage feature maps."""

        total = len(self.blocks) + 1
        wanted = intermediate_indices(
            total, indices=indices, n_last_blocks=n_last_blocks
        )
        _, *block_subkeys = split_for_mode(
            key, len(self.blocks) + 1, inference=inference
        )
        outputs = []

        x = self.patch_embed(x)
        if 0 in wanted:
            outputs.append(x)
        for i, (blk, key_block) in enumerate(zip(self.blocks, block_subkeys), start=1):
            x = blk(x, inference=inference, key=key_block)
            if i in wanted:
                outputs.append(x)

        return tuple(outputs)

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "num_classes"]:  # noqa: F821
        """Process input image through the full network.

        Args:
            x: Input image tensor
            inference: Whether to run stochastic layers in inference mode;
                True disables dropout and drop-path.
            key: PRNG key for random operations

        Returns:
            Classification logits for each class
        """
        x = self.features(x, inference=inference, key=key)
        x = jax.vmap(self.norm)(x)
        x = pool_sd(
            x,
            num_prefix_tokens=0,
            pool_type=self.global_pool,
            reduce_include_prefix=False,
        )

        x = _apply_linear(self.head, x, key=key, inference=inference)

        return x
