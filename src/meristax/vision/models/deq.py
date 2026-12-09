"""DEQ model (ConvNeXt variant).

Thin wrapper around :class:`~.implicit.DEQBlock` embedded in a standard
four-stage ConvNet layout. The FPI stage is configured via three orthogonal
components — injector, stabilizer, strategy — each resolvable from its
registry name or passed directly as an instance / class.

Defaults are minimal at the library level (``add`` + ``identity`` + ``entry``).
Model presets such as :func:`deq_convnext_t` override these with combinations
tuned for the specific backbone. For deep ConvNeXt / iFormer stacks the
recommended override is:

* ``fpi_injector = "prenorm_add"`` — pre-normalize ``z`` and add a 1x1
  projection of ``x`` (precomputed once per forward).
* ``fpi_stabilizer = "projected"`` — ``GroupNorm(z_out)`` to keep iterates
  bounded (MDEQ-style).
* ``fpi_strategy = "entry"`` — inject only at the stack entry; blocks keep
  their own internal residual and normalization.
"""

__all__ = ["DEQ", "deq_convnext_t"]

from collections.abc import Callable, Sequence

import equinox as eqx
import jax
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core._prng import split_for_mode
from meristax.core.factory import build_model_variant
from meristax.core.implicit import (
    DEQBlock,
    DEQCell,
    get_injector,
    get_stabilizer,
    get_strategy,
)
from meristax.core.implicit.injectors import FiLM, PreNormAdd, ProjAdd
from meristax.core.intermediates import intermediate_indices
from meristax.core.layers._apply import _apply_linear
from meristax.core.layers.activation import get_act
from meristax.core.layers.norm import get_norm
from meristax.registry import register_model
from meristax.utils import make_drop_path_schedule
from meristax.vision.layers import get_layer


class BlockChunk(eqx.Module):
    """One model stage: optional downsampler + either a plain block list or a DEQ block."""

    block_type: str = eqx.field(static=True)
    downsample_last: bool = eqx.field(static=True)

    blocks: tuple[eqx.Module, ...] | None
    z0_block: eqx.Module | None
    deq_block: DEQBlock | None
    downsample: eqx.Module | None

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth: int,
        *,
        block_type: str = "normal",
        module: type[eqx.Module] | None = None,
        module_kwargs: dict | None = None,
        downsampler: type[eqx.Module] | None = None,
        downsampler_kwargs: dict | None = None,
        z0_module: type[eqx.Module] | None = None,
        z0_module_kwargs: dict | None = None,
        downsample_last: bool = False,
        # Minimal defaults. Model presets override these for specific backbones.
        injector: str = "add",
        stabilizer: str = "identity",
        strategy: str = "entry",
        tol: float = 1e-3,
        max_steps: int = 50,
        z0_init: str = "zeros",
        drop_path: float | Sequence[float] = 0.0,
        key: PRNGKeyArray,
    ):
        module_kwargs = {} if module_kwargs is None else module_kwargs
        downsampler_kwargs = {} if downsampler_kwargs is None else downsampler_kwargs
        z0_module_kwargs = {} if z0_module_kwargs is None else z0_module_kwargs
        assert module is not None or downsampler is not None, (
            "Either `module` or `downsampler` must be defined."
        )

        key_ds, key_fpi, *block_subkeys = jr.split(key, depth + 2)
        keys_to_spread = [
            k
            for k, v in module_kwargs.items()
            if isinstance(v, list) and len(v) == depth
        ]

        self.block_type = block_type
        self.downsample_last = downsample_last

        # Channel bookkeeping for main modules and downsampler.
        down_in = in_channels
        down_out = out_channels
        if downsampler is not None:
            block_in = block_out = in_channels if downsample_last else out_channels
        else:
            if depth > 1 and out_channels != in_channels:
                raise ValueError(
                    "Please use a dedicated downsampler to have a block of depth>1."
                )
            if block_type == "fpi" and out_channels != in_channels:
                raise ValueError(
                    "Please use a dedicated downsampler to use FPI blocks."
                )
            block_in = in_channels
            block_out = out_channels

        if module is not None:
            module_axis = (
                "channels"
                if module.__name__.lower()
                in {
                    "atconvblock",
                    "convnextblock",
                    "doubleconvblock",
                    "fasternetblock",
                    "freenetblock",
                    "iformerblock",
                }
                else "dim"
            )
            if block_type == "normal":
                blocks = []
                for i in range(depth):
                    config = (
                        {module_axis: block_out}
                        | module_kwargs
                        | {k: module_kwargs[k][i] for k in keys_to_spread}
                    )
                    blocks.append(
                        module(
                            in_channels=block_in,
                            out_channels=block_out,
                            drop_path=drop_path[i]
                            if isinstance(drop_path, (list, tuple, jax.Array))
                            else drop_path,
                            **config,
                            key=block_subkeys[i],
                        )
                    )
                self.blocks = tuple(blocks)
                self.z0_block = None
                self.deq_block = None

            elif block_type == "fpi":
                key_z0, key_inj, key_stab, key_strat = jr.split(key_fpi, 4)

                self.blocks = None
                self.z0_block = (
                    z0_module(
                        in_channels=block_in,
                        out_channels=block_out,
                        **z0_module_kwargs,
                        key=key_z0,
                    )
                    if z0_module is not None
                    else None
                )

                injector_cls = get_injector(injector)
                stabilizer_cls = get_stabilizer(stabilizer)
                strategy_cls = get_strategy(strategy)

                if injector_cls in (ProjAdd, PreNormAdd, FiLM):
                    injector_obj = injector_cls(
                        in_channels=block_in,
                        out_channels=block_in,
                        key=key_inj,
                    )
                else:
                    injector_obj = injector_cls(channels=block_in, key=key_inj)
                stabilizer_obj = stabilizer_cls(dim=block_in, key=key_stab)
                strategy_obj = strategy_cls(dim=block_in, key=key_strat)

                self.deq_block = DEQBlock(
                    channels=block_in,
                    depth=depth,
                    module=module,
                    module_kwargs={
                        module_axis: block_out,
                        "in_channels": block_in,
                        "out_channels": block_out,
                    }
                    | module_kwargs,
                    injector=injector_obj,
                    stabilizer=stabilizer_obj,
                    strategy=strategy_obj,
                    tol=tol,
                    max_steps=max_steps,
                    z0_init=z0_init,
                    key=block_subkeys[0],
                )
            else:
                raise ValueError(f"Unknown block type {block_type}.")
        else:
            # Only downsampler.
            self.blocks = None
            self.z0_block = None
            self.deq_block = None

        self.downsample = (
            downsampler(
                in_channels=down_in,
                out_channels=down_out,
                **downsampler_kwargs,
                key=key_ds,
            )
            if downsampler is not None
            else None
        )

    @property
    def n_blocks(self) -> int:
        n = 2
        if self.deq_block is not None:
            n += 1
        if self.blocks is not None:
            n += len(self.blocks)
        return n

    def __call__(
        self,
        x: Float[Array, "..."],
        *,
        z0: Float[Array, "..."] | None = None,
        key: PRNGKeyArray | None = None,
        inference: bool | None = False,
        **kwargs,
    ) -> tuple[Float[Array, "..."], list]:
        key_down, key_z0, *keys = split_for_mode(
            key, self.n_blocks, inference=inference
        )

        auxs = []

        if not self.downsample_last and self.downsample:
            x = self.downsample(x, inference=inference, key=key_down)

        if self.block_type == "normal" and self.blocks is not None:
            for blk, key_block in zip(self.blocks, keys):
                x = blk(x, inference=inference, key=key_block, **kwargs)
        elif self.block_type == "fpi" and self.deq_block is not None:
            z0 = (
                self.z0_block(x, inference=inference, key=key_z0)
                if z0 is None and self.z0_block is not None
                else z0
            )

            x, aux = self.deq_block(x, z0, inference=inference, key=keys[0])
            auxs.append(aux)

        if self.downsample_last and self.downsample:
            x = self.downsample(x, inference=inference, key=key_down)

        return x, auxs


@register_model("deq", modality="vision")
class DEQ(eqx.Module):
    """Four-stage model with one or more stages promoted to a DEQ block.

    Library-level FPI defaults are minimal: ``add`` injector, ``identity``
    stabilizer, ``entry`` strategy. Override via the ``fpi_*`` kwargs, or use
    a model preset (e.g. :func:`deq_convnext_t`) which ships a tuned combo.

    ``fpi_z0_init`` sets the ``z0_init`` of every
    :class:`~meristax.core.implicit.DEQBlock`: the solver starts from zeros by
    default, and ``"mixed"`` or ``"random"`` opt into noisy start states
    during training (inference still starts from zeros, or the given ``z0``).
    """

    fpi_index: list[int] = eqx.field(static=True)

    blocks: tuple[BlockChunk, ...]
    dropout: eqx.nn.Dropout
    norm: eqx.Module
    head: eqx.nn.Linear | eqx.nn.Identity

    def __init__(
        self,
        in_channels: int,
        *,
        modules: Sequence[str | None] = (None, None, None, None),
        module_kwargs: Sequence[dict] = ({}, {}, {}, {}),
        downsamplers: Sequence[str | None] = (None, None, None, None),
        downsampler_kwargs: Sequence[dict] = ({}, {}, {}, {}),
        downsample_last: bool = False,
        z0_module: str | None = None,
        z0_module_kwargs: dict | None = None,
        block_types: Sequence[str] = ("normal", "normal", "normal", "normal"),
        dims: Sequence[int] = (64, 128, 256, 512),
        depths: Sequence[int] = (2, 2, 6, 2),
        # --- FPI configuration ---
        # Minimal defaults. Presets override for specific backbones.
        fpi_injector: str = "add",
        fpi_stabilizer: str = "identity",
        fpi_strategy: str = "entry",
        fpi_maxsteps: int = 50,
        fpi_tol: float = 1e-3,
        fpi_z0_init: str = "zeros",
        # -------------------------
        drop_path_rate: float = 0.0,
        dropout: float = 0.0,
        drop_path_uniform: bool = False,
        act_layer: Callable | str = jax.nn.gelu,
        norm_layer: str | type[eqx.Module] = eqx.nn.LayerNorm,
        num_classes: int = 1000,
        eps: float = 1e-5,
        key: PRNGKeyArray,
        **kwargs,
    ):
        z0_module_kwargs = {} if z0_module_kwargs is None else z0_module_kwargs
        key_blk, key_head = jr.split(key, 2)

        act_layer = get_act(act_layer)
        norm_layer_cls = get_norm(norm_layer)
        modules_classes = [get_layer(b) if b is not None else None for b in modules]
        downsamplers_classes = [
            get_layer(b) if b is not None else None for b in downsamplers
        ]
        z0_module_cls = get_layer(z0_module) if z0_module is not None else None

        universal_kwargs = {"act_layer": act_layer}

        dpr = make_drop_path_schedule(drop_path_rate, depths, uniform=drop_path_uniform)

        self.fpi_index = [i for i, t in enumerate(block_types) if t == "fpi"]

        blocks = []
        _bc_dim = [in_channels, *dims[:-1]]
        block_keys = jr.split(key_blk, len(dims))
        for i, _k in enumerate(block_keys):
            blocks.append(
                BlockChunk(
                    in_channels=_bc_dim[i],
                    out_channels=dims[i],
                    depth=depths[i],
                    module=modules_classes[i],
                    module_kwargs=universal_kwargs | module_kwargs[i],
                    downsampler=downsamplers_classes[i],
                    downsampler_kwargs=universal_kwargs | downsampler_kwargs[i],
                    downsample_last=downsample_last,
                    block_type=block_types[i],
                    z0_module=z0_module_cls,
                    z0_module_kwargs=z0_module_kwargs,
                    injector=fpi_injector,
                    stabilizer=fpi_stabilizer,
                    strategy=fpi_strategy,
                    tol=fpi_tol,
                    max_steps=fpi_maxsteps,
                    z0_init=fpi_z0_init,
                    drop_path=dpr[sum(depths[:i]) : sum(depths[: i + 1])],
                    key=_k,
                )
            )
        self.blocks = tuple(blocks)

        self.dropout = eqx.nn.Dropout(p=dropout)
        self.norm = norm_layer_cls(dims[-1], eps=eps)
        self.head = (
            eqx.nn.Linear(dims[-1], num_classes, key=key_head)
            if num_classes > 0
            else eqx.nn.Identity()
        )

    def features(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ) -> tuple[Float[Array, "num_classes"], list]:  # noqa: F821
        key_drop, *key_blocks = split_for_mode(
            key, len(self.blocks) + 1, inference=inference
        )
        auxs = []
        for blk, key_blk in zip(self.blocks, key_blocks):
            x, aux = blk(x, inference=inference, key=key_blk)
            if aux:
                auxs.extend(aux)
        x = self.dropout(x, inference=inference, key=key_drop)
        return x, auxs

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
        _, *key_blocks = split_for_mode(key, len(self.blocks) + 1, inference=inference)
        outputs = []
        for i, (blk, key_blk) in enumerate(zip(self.blocks, key_blocks)):
            x, _ = blk(x, inference=inference, key=key_blk)
            if i in wanted:
                outputs.append(x)
        return tuple(outputs)

    def readout(
        self,
        z_star: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ):
        if len(self.fpi_index) == 0:
            raise ValueError("`readout` called but no fpi block is present.")
        if len(self.fpi_index) > 1:
            raise NotImplementedError(
                "`readout` called but with multiple fpi blocks. "
                "This behavior is currently not supported."
            )

        # The stages after the fixed point run in the caller's mode, as
        # MDEQClsNet.predict runs its head in the module's train/eval mode
        # (locuslab/deq MDEQ-Vision/lib/models/mdeq.py:137-157 at 1fb7059).
        # Keys are split as in ``features``, so a readout of ``aux["z_star"]``
        # with the key given to ``__call__`` reproduces its logits.
        key_drop, *key_blocks = split_for_mode(
            key, len(self.blocks) + 1, inference=inference
        )
        fpi_index: int = self.fpi_index[0]
        x = z_star
        fpi_stage = self.blocks[fpi_index]
        if fpi_stage.downsample_last and fpi_stage.downsample is not None:
            key_down = split_for_mode(
                key_blocks[fpi_index], fpi_stage.n_blocks, inference=inference
            )[0]
            x = fpi_stage.downsample(x, inference=inference, key=key_down)
        for blk, key_blk in zip(
            self.blocks[fpi_index + 1 :], key_blocks[fpi_index + 1 :]
        ):
            x, _ = blk(x, inference=inference, key=key_blk)
        x = self.dropout(x, inference=inference, key=key_drop)
        x = self.norm(x.mean((1, 2)))
        x = _apply_linear(self.head, x, key=key, inference=inference)

        return x

    def get_fpi_cells(self) -> tuple[DEQCell, ...]:
        return tuple(
            b.deq_block.cell
            for b in self.blocks
            if getattr(b, "block_type", None) == "fpi" and b.deq_block is not None
        )

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ) -> tuple[Float[Array, "num_classes"], list]:  # noqa: F821
        x, auxs = self.features(x, inference=inference, key=key)
        x = self.norm(x.mean((1, 2)))
        x = _apply_linear(self.head, x, key=key, inference=inference)

        return x, auxs


# Model presets.
# The preset ships a tuned FPI combo (pre-norm injection, norm-projection
# stabilization, single entry injection) — the combination that reliably
# converges for a 9-block ConvNeXt FPI stage with LayerScale(1e-6) init.
# Users who call the bare DEQ class get the minimal defaults instead.
_DEQ_BASE_CFG: dict = {
    "in_channels": 3,
    "num_classes": 1000,
    "dims": [96, 192, 384, 768],
    "depths": [3, 3, 9, 3],
    "block_types": ["normal", "normal", "fpi", "normal"],
    "modules": ["convnextblock", "convnextblock", "convnextblock", "convnextblock"],
    "module_kwargs": [{}, {}, {}, {}],
    "downsamplers": [
        "convnextstem",
        "convnextdownsampler",
        "convnextdownsampler",
        "convnextdownsampler",
    ],
    # Tuned FPI combo for a deep ConvNeXt stack.
    "fpi_injector": "prenorm_add",
    "fpi_stabilizer": "projected",
    "fpi_strategy": "entry",
}

_DEQ_REGISTRY: dict[str, tuple[dict, dict]] = {
    "deq_convnext_t": (
        _DEQ_BASE_CFG,
        {},
    ),
}


def _build_deq(
    variant: str,
    pretrained: bool = False,
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    **overrides,
) -> DEQ:
    return build_model_variant(
        DEQ,
        _DEQ_REGISTRY,
        variant,
        pretrained=pretrained,
        inference_mode=inference_mode,
        key=key,
        pretrained_label="DEQ",
        **overrides,
    )


def deq_convnext_t(**kwargs) -> DEQ:
    """Build the tiny ConvNeXt-style DEQ model variant."""

    return _build_deq("deq_convnext_t", **kwargs)
