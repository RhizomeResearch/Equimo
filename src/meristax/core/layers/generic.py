from collections.abc import Callable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from einops import rearrange
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core._prng import split_for_mode
from meristax.core.intermediates import intermediate_indices
from meristax.core.layers._registry import NamedLayerRegistry, _resolve_from_registries
from meristax.core.layers.dropout import DropPathAdd
from meristax.core.layers.norm import LayerScale
from meristax.core.layers.weight_init import WeightInit, weight_init_kwargs


def _core_layer_registries() -> tuple[NamedLayerRegistry, ...]:
    """Return the registries that make up the shared core layer scope."""
    from meristax.core.layers.attention import (
        _ATTN_BLOCK_REGISTRY,
        _ATTN_REGISTRY,
    )
    from meristax.core.layers.dropout import _DROPOUT_REGISTRY
    from meristax.core.layers.ffn import _FFN_REGISTRY
    from meristax.core.layers.mamba import _MIXER_REGISTRY
    from meristax.core.layers.norm import _NORM_REGISTRY

    return (
        ("attention block", _ATTN_BLOCK_REGISTRY),
        ("mixer", _MIXER_REGISTRY),
        ("attention", _ATTN_REGISTRY),
        ("normalization", _NORM_REGISTRY),
        ("feed-forward", _FFN_REGISTRY),
        ("dropout", _DROPOUT_REGISTRY),
    )


def get_layer(name_or_cls: str | type[eqx.Module]) -> type[eqx.Module]:
    """Resolve a class from the core layer registries.

    Args:
        name_or_cls: A registered name (case-insensitive) or an eqx.Module subclass.

    Returns:
        The resolved module class.

    Raises:
        ValueError: If the name is not found in the core layer scope.
    """
    if not isinstance(name_or_cls, str):
        return name_or_cls

    return _resolve_from_registries(
        name_or_cls,
        _core_layer_registries(),
        scope="core layer",
    )


LayerResolver = Callable[
    [str | type[eqx.Module]],
    type[eqx.Module],
]


class Residual(eqx.Module):
    """A wrapper module that adds a residual connection with optional drop path.

    This module wraps any other module and adds a residual (skip) connection around it.
    It also includes drop path regularization which stochastically drops the residual
    path during training. The computation flow is:
    input -> [main branch: module] + [residual branch: identity with drop path] -> output

    Attributes:
        module: The module to wrap with a residual connection
        drop_path: DropPath module for residual connection regularization
    """

    module: eqx.Module
    ls: LayerScale | eqx.nn.Identity
    drop_path: DropPathAdd

    def __init__(
        self,
        module: eqx.Module,
        dim: int | None = None,
        axis: int | None = None,
        init_values: float | None = None,
        drop_path: float = 0.0,
    ):
        """Initialize the Residual wrapper.

        Args:
            module: The module to wrap with a residual connection
            drop_path: Drop path rate (probability of dropping the residual connection)
                      (default: 0)
        """
        self.module = module
        self.ls = (
            LayerScale(dim, axis=axis, init_values=init_values)
            if dim is not None and axis is not None and init_values is not None
            else eqx.nn.Identity()
        )
        self.drop_path = DropPathAdd(drop_path)

    def __call__(
        self,
        x: Float[Array, "..."],
        key: PRNGKeyArray | None = None,
        pass_args: bool = False,
        inference: bool | None = None,
    ) -> Float[Array, "..."]:
        """Forward pass of the residual block.

        Args:
            x: Input tensor of any shape
            inference: Whether wrapped stochastic layers should run in inference mode
            key: PRNG key for randomness
            pass_args: Whether to pass inference and key to the wrapped module
                      (default: False)

        Returns:
            Output tensor with same shape as input, combining the module output
            with the residual connection through drop path
        """
        key_module, key_drop_path = split_for_mode(key, 2, inference=inference)
        if pass_args:
            x2 = self.module(x, inference=inference, key=key_module)
        else:
            x2 = self.module(x)

        return self.drop_path(
            x,
            self.ls(x2),
            inference=inference,
            key=key_drop_path,
        )


class WindowedSequence(eqx.Module):
    """Apply image blocks independently over padded spatial windows."""

    blocks: tuple[eqx.Module, ...]
    window_size: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        depth: int,
        block_type: str | type[eqx.Module],
        block_kwargs: dict,
        *,
        window_size: int = 16,
        drop_path: float | list[float] = 0.0,
        key: PRNGKeyArray,
    ):
        self.window_size = window_size
        block_type = get_layer(block_type)
        keys = jr.split(key, depth)

        if isinstance(drop_path, list):
            dpr = drop_path
            if len(dpr) != depth:
                raise ValueError(f"Got {len(dpr)} values for a depth of {depth}.")
        else:
            dpr = [drop_path] * depth

        internal_kwargs = block_kwargs.copy()
        internal_kwargs["window_size"] = 0

        self.blocks = tuple(
            block_type(
                in_channels=in_channels, drop_path=dpr[i], key=k, **internal_kwargs
            )
            for i, k in enumerate(keys)
        )

    def __call__(
        self,
        x: Float[Array, "C H W"],
        key: PRNGKeyArray | None = None,
        inference: bool = False,
    ) -> Float[Array, "C H W"]:
        _C, H, W = x.shape

        pad_h = (self.window_size - H % self.window_size) % self.window_size
        pad_w = (self.window_size - W % self.window_size) % self.window_size

        x_padded = x
        if pad_h > 0 or pad_w > 0:
            x_padded = jnp.pad(x, ((0, 0), (0, pad_h), (0, pad_w)))

        H_pad, W_pad = x_padded.shape[1], x_padded.shape[2]

        # Reshape to (Num_Windows, C, Win_Size, Win_Size)
        # We treat Num_Windows as a batch dimension for the internal blocks
        x_windows = rearrange(
            x_padded,
            "c (nh ws_h) (nw ws_w) -> (nh nw) c ws_h ws_w",
            ws_h=self.window_size,
            ws_w=self.window_size,
        )

        num_windows = x_windows.shape[0]
        window_keys = split_for_mode(key, num_windows, inference=inference)
        window_keys = None if key is None else jnp.stack(window_keys)

        def serial_blocks(x_win, k_seq):
            ks = split_for_mode(k_seq, len(self.blocks), inference=inference)
            for block, k_blk in zip(self.blocks, ks):
                x_win = block(x_win, key=k_blk, inference=inference)
            return x_win

        x_windows = jax.vmap(serial_blocks)(x_windows, window_keys)

        x_out = rearrange(
            x_windows,
            "(nh nw) c ws_h ws_w -> c (nh ws_h) (nw ws_w)",
            nh=H_pad // self.window_size,
            nw=W_pad // self.window_size,
        )

        if pad_h > 0 or pad_w > 0:
            x_out = x_out[:, :H, :W]

        return x_out


class BlockChunk(eqx.Module):
    """Universal block chunk for building staged vision architectures.

    Groups a sequence of identical blocks with optional positional embedding
    and downsampling. Supports both pre- and post-downsampling, stochastic
    depth scheduling, and dropout-aware downsampler handling.

    This is the canonical building block for multi-stage models in meristax.
    Blocks and downsamplers are specified by type and receive their kwargs
    through dedicated dicts, keeping the constructor explicit and composable.

    Conventions:
    - Blocks receive the width key that matches their domain via
      ``module_kwargs``: transformer-style blocks use ``dim``, preserving
      convolution blocks use ``channels``.
    - Downsamplers using the channel convention (CNN-style) receive
      ``in_channels`` / ``out_channels`` injected from the top-level params.
    - Downsamplers using the token convention (transformer-style, e.g.
      ``PatchMerging``) should have ``in_dim`` / ``out_dim`` set in
      ``downsampler_kwargs``.
    - Any list-valued entry in ``module_kwargs`` whose length equals ``depth``
      is automatically spread across blocks (e.g. per-block attention types).

    Args:
        depth: Number of blocks.
        in_channels: Input channel count. When provided, injected into
            ``downsampler_kwargs`` (via ``setdefault``) as ``in_channels``.
        out_channels: Output channel count. Injected similarly.
        module: Block type to instantiate ``depth`` times. Either ``module``
            or ``downsampler`` must be given.
        module_kwargs: Constructor kwargs shared by all blocks. List-valued
            entries of length ``depth`` are spread per block.
        posemb: Optional positional embedding type applied before blocks.
        posemb_kwargs: Constructor kwargs for the positional embedding.
        downsampler: Optional downsampler type. Applied before or after blocks
            depending on ``downsample_last``.
        downsampler_kwargs: Constructor kwargs for the downsampler.
        downsampler_needs_key: Set ``True`` when the downsampler's ``__call__``
            requires ``key`` and ``inference`` to be forwarded (e.g. it
            contains dropout or other stochastic operations).
        downsample_last: Apply the downsampler after blocks instead of before.
        drop_path: Global or per-block drop-path rate. A single float is
            broadcast; a sequence must have length ``depth``.
        init_values: Layer-scale initialisation value passed to each block.
            Skipped (not forwarded) when ``None``.
        layer_resolver: Resolver used for string-valued layer arguments. Defaults
            to the core layer scope; vision callers should inject
            ``meristax.vision.layers.get_layer``.
        key: PRNG key for parameter initialisation.

    Attributes:
        downsample_last: Static flag for downsampling order.
        downsampler_needs_key: Static flag — ``True`` when the downsampler needs ``key``/``inference``.
        posemb: Positional embedding module (``Identity`` when unused).
        blocks: Tuple of processing blocks, or ``None`` when ``depth == 0``.
        downsample: Downsampling module, or ``None`` when unused.
    """

    downsample_last: bool = eqx.field(static=True)
    downsampler_needs_key: bool = eqx.field(static=True)

    posemb: eqx.Module
    blocks: tuple[eqx.Module, ...] | None
    downsample: eqx.Module | None

    def __init__(
        self,
        depth: int,
        *,
        in_channels: int | None = None,
        out_channels: int | None = None,
        module: str | type[eqx.Module] | None = None,
        module_kwargs: dict | None = None,
        posemb: str | type[eqx.Module] | None = None,
        posemb_kwargs: dict | None = None,
        downsampler: str | type[eqx.Module] | None = None,
        downsampler_kwargs: dict | None = None,
        downsampler_needs_key: bool = False,
        downsample_last: bool = False,
        drop_path: float | Sequence[float] = 0.0,
        init_values: float | None = None,
        layer_resolver: LayerResolver = get_layer,
        key: PRNGKeyArray,
    ):
        module_kwargs = {} if module_kwargs is None else module_kwargs
        posemb_kwargs = {} if posemb_kwargs is None else posemb_kwargs
        downsampler_kwargs = {} if downsampler_kwargs is None else downsampler_kwargs
        assert module is not None or downsampler is not None, (
            "At least one of `module` or `downsampler` must be specified."
        )

        # Resolve string names to classes via the layer registries.
        if module is not None:
            module = layer_resolver(module)
        if posemb is not None:
            posemb = layer_resolver(posemb)
        if downsampler is not None:
            downsampler = layer_resolver(downsampler)

        key_ds, key_pos, *block_subkeys = jr.split(key, depth + 2)

        self.downsample_last = downsample_last
        self.downsampler_needs_key = downsampler_needs_key

        if isinstance(drop_path, (int, float)):
            dpr = [float(drop_path)] * depth
        else:
            dpr = list(drop_path)
            if len(dpr) != depth:
                raise ValueError(
                    f"drop_path length {len(dpr)} does not match depth {depth}."
                )

        self.posemb = (
            posemb(**posemb_kwargs, key=key_pos)
            if posemb is not None
            else eqx.nn.Identity()
        )

        if module is not None and depth > 0:
            keys_to_spread = [
                k
                for k, v in module_kwargs.items()
                if isinstance(v, list) and len(v) == depth
            ]
            blocks = []
            for i in range(depth):
                config = module_kwargs | {
                    k: module_kwargs[k][i] for k in keys_to_spread
                }
                block_init_kwargs = {}
                if init_values is not None:
                    block_init_kwargs["init_values"] = init_values
                blocks.append(
                    module(
                        drop_path=dpr[i],
                        **block_init_kwargs,
                        **config,
                        key=block_subkeys[i],
                    )
                )
            self.blocks = tuple(blocks)
        else:
            self.blocks = None

        if downsampler is not None:
            ds_kwargs = downsampler_kwargs.copy()
            if in_channels is not None:
                ds_kwargs.setdefault("in_channels", in_channels)
            if out_channels is not None:
                ds_kwargs.setdefault("out_channels", out_channels)
            self.downsample = downsampler(**ds_kwargs, key=key_ds)
        else:
            self.downsample = None

    def __call__(
        self,
        x: Float[Array, "..."],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        checkpoint: bool = False,
        **kwargs,
    ) -> Float[Array, "..."]:
        n_blocks = len(self.blocks) if self.blocks is not None else 0
        key_down, *keys = split_for_mode(key, n_blocks + 2, inference=inference)

        x = self.posemb(x)

        if not self.downsample_last and self.downsample is not None:
            if self.downsampler_needs_key:
                x = self.downsample(x, inference=inference, key=key_down)
            else:
                x = self.downsample(x)

        if self.blocks is not None:
            for blk, key_block in zip(self.blocks, keys):
                run = eqx.filter_checkpoint(blk) if checkpoint else blk
                x = run(x, inference=inference, key=key_block, **kwargs)

        if self.downsample_last and self.downsample is not None:
            if self.downsampler_needs_key:
                x = self.downsample(x, inference=inference, key=key_down)
            else:
                x = self.downsample(x)

        return x

    def intermediate_features(
        self,
        x: Float[Array, "..."],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        indices: Sequence[int] | None = None,
        n_last_blocks: int | None = None,
        checkpoint: bool = False,
        **kwargs,
    ) -> tuple[Float[Array, "..."], tuple[Float[Array, "..."], ...]]:
        """Run the chunk and return selected outputs after internal blocks."""

        n_blocks = len(self.blocks) if self.blocks is not None else 0
        wanted = intermediate_indices(
            n_blocks,
            indices=indices,
            n_last_blocks=n_last_blocks,
        )
        key_down, *keys = split_for_mode(key, n_blocks + 2, inference=inference)
        outputs = []

        x = self.posemb(x)

        if not self.downsample_last and self.downsample is not None:
            if self.downsampler_needs_key:
                x = self.downsample(x, inference=inference, key=key_down)
            else:
                x = self.downsample(x)

        if self.blocks is not None:
            for i, (blk, key_block) in enumerate(zip(self.blocks, keys)):
                run = eqx.filter_checkpoint(blk) if checkpoint else blk
                x = run(x, inference=inference, key=key_block, **kwargs)
                if i in wanted:
                    outputs.append(x)

        if self.downsample_last and self.downsample is not None:
            if self.downsampler_needs_key:
                x = self.downsample(x, inference=inference, key=key_down)
            else:
                x = self.downsample(x)

        return x, tuple(outputs)


def make_transformer_block_chunk(
    *,
    depth: int,
    dim: int,
    num_heads: int,
    block: type[eqx.Module],
    attn_layer: type[eqx.Module],
    ffn_layer: type[eqx.Module],
    mlp_ratio: float,
    qkv_bias: bool,
    proj_bias: bool,
    qk_norm: bool,
    attn_drop: float,
    proj_drop: float,
    act_layer: Callable,
    ffn_bias: bool,
    ffn_kwargs: dict,
    norm_layer: type[eqx.Module],
    eps: float,
    drop_path: list[float],
    init_values: float | None,
    key: PRNGKeyArray,
    weight_init: WeightInit = "default",
) -> BlockChunk | None:
    """Build a ViT-style ``BlockChunk`` or return ``None`` for depth 0.

    ``weight_init`` is passed to blocks that take it (see
    :mod:`meristax.core.layers.weight_init`).
    """

    if depth <= 0:
        return None

    return BlockChunk(
        depth=depth,
        module=block,
        module_kwargs={
            "dim": dim,
            "num_heads": num_heads,
            "mlp_ratio": mlp_ratio,
            "qkv_bias": qkv_bias,
            "proj_bias": proj_bias,
            "qk_norm": qk_norm,
            "attn_drop": attn_drop,
            "proj_drop": proj_drop,
            "act_layer": act_layer,
            "attn_layer": attn_layer,
            "ffn_layer": ffn_layer,
            "ffn_bias": ffn_bias,
            "ffn_kwargs": ffn_kwargs,
            "norm_layer": norm_layer,
            "eps": eps,
            **weight_init_kwargs(block, weight_init),
        },
        drop_path=drop_path,
        init_values=init_values,
        key=key,
    )


def count_chunk_blocks(blocks: Sequence[BlockChunk]) -> int:
    """Count concrete blocks across a sequence of ``BlockChunk``s."""

    return sum(0 if chunk.blocks is None else len(chunk.blocks) for chunk in blocks)
