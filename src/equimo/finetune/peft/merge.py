"""Fold every PEFT wrapper of a model into plain base modules."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx

from .._typing import PyTree
from ..paths import path_to_str
from . import _common
from .adapters import (
    AdaptFormerBlock,
    OrthogonalLinear,
    OutputAdapterModule,
    ParallelAdapterBlock,
    SerialAdapterBlock,
)
from .base import iter_wrappers, map_wrappers
from .dora import DoRALinear, _fold_dora
from .ia3 import IA3Linear, _fold_ia3
from .lora import (
    AdaLoRAModule,
    FourierFTLinear,
    LoRAFALinear,
    LoRALinear,
    RandLoRALinear,
)
from .prefix import PrefixAttention, PrefixTunedModel
from .prompts import PromptedModel
from .scale_shift import ScaleShiftWrapper, _fold_scale_shift
from .vera import VeRALinear, _fold_vera

_FOLDS: dict[type, Callable[[eqx.Module], eqx.Module]] = {
    LoRALinear: _common.unwrap_merged,
    LoRAFALinear: _common.unwrap_merged,
    RandLoRALinear: _common.unwrap_merged,
    FourierFTLinear: _common.unwrap_merged,
    AdaLoRAModule: _common.unwrap_merged,
    OrthogonalLinear: _common.unwrap_merged,
    DoRALinear: _fold_dora,
    IA3Linear: _fold_ia3,
    VeRALinear: _fold_vera,
    ScaleShiftWrapper: _fold_scale_shift,
}

MERGEABLE_PEFT_WRAPPERS: tuple[type, ...] = tuple(_FOLDS)
"""Wrapper types whose update folds into the module they wrap (``.base``)."""

_UNMERGEABLE_PEFT_WRAPPERS: tuple[type, ...] = (
    SerialAdapterBlock,
    OutputAdapterModule,
    ParallelAdapterBlock,
    AdaptFormerBlock,
    PromptedModel,
    PrefixTunedModel,
    PrefixAttention,
)


def merge_peft(model: PyTree) -> PyTree:
    """Return *model* with every PEFT wrapper folded into its base module.

    Each wrapper in :data:`MERGEABLE_PEFT_WRAPPERS` is replaced by its base
    module with the update folded into its weights, so the result has the
    tree structure of the model before PEFT was applied. Stacked wrappers fold
    innermost first, whatever methods they come from.

    Raises:
        ValueError: If the model holds a wrapper whose computation does not
            fold into weights (adapter blocks, prompts, prefixes), or a
            wrapper created with ``mergeable=False``.
    """

    unmergeable = iter_wrappers(model, _UNMERGEABLE_PEFT_WRAPPERS)
    if unmergeable:
        path, wrapper = unmergeable[0]
        raise ValueError(
            f"Cannot merge {type(wrapper).__name__} at {path_to_str(path)!r}: "
            "its computation does not fold into weights; strip it instead."
        )
    return map_wrappers(model, MERGEABLE_PEFT_WRAPPERS, _fold)


def _fold(wrapper: eqx.Module) -> eqx.Module:
    base = wrapper.base
    if isinstance(base, MERGEABLE_PEFT_WRAPPERS):
        wrapper = eqx.tree_at(lambda module: module.base, wrapper, _fold(base))
    fold = next(_FOLDS[cls] for cls in type(wrapper).__mro__ if cls in _FOLDS)
    return fold(wrapper)


__all__ = (
    "MERGEABLE_PEFT_WRAPPERS",
    "merge_peft",
)
