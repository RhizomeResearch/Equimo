"""Fold every PEFT wrapper of a model into plain base modules."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx

from .._typing import PyTree
from ..paths import path_to_str
from . import _common
from .adapters import _ADAPTER_BLOCKS, OrthogonalLinear
from .base import iter_wrappers, map_wrappers_innermost_first
from .dora import DoRALinear, _fold_dora
from .ia3 import IA3Linear, _fold_ia3
from .lora import _LORA_FAMILY_TAGS
from .prefix import PrefixAttention, PrefixTunedModel
from .prompts import PromptedModel
from .scale_shift import ScaleShiftWrapper, _fold_scale_shift
from .vera import VeRALinear, _fold_vera

# Each PEFT wrapper, the tag its trainable leaves carry, and how it folds into
# the module it wraps. Inspection reads the tags to tell whether a plan merges.
_MERGEABLE: tuple[tuple[type, str, Callable[[eqx.Module], eqx.Module]], ...] = (
    *(
        (wrapper, tag, _common.unwrap_merged)
        for wrapper, tag in _LORA_FAMILY_TAGS.items()
    ),
    (OrthogonalLinear, "orthogonal", _common.unwrap_merged),
    (DoRALinear, "dora", _fold_dora),
    (IA3Linear, "ia3", _fold_ia3),
    (VeRALinear, "vera", _fold_vera),
    (ScaleShiftWrapper, "scale_shift", _fold_scale_shift),
)
# Wrappers that add computation no weight can absorb.
_UNMERGEABLE: tuple[tuple[type, str], ...] = (
    *((block, "adapter") for block in _ADAPTER_BLOCKS),
    (PromptedModel, "prompt"),
    (PrefixTunedModel, "prefix"),
    (PrefixAttention, "prefix"),
)

_FOLDS = {wrapper: fold for wrapper, _, fold in _MERGEABLE}
MERGEABLE_PEFT_WRAPPERS: tuple[type, ...] = tuple(_FOLDS)
"""Wrapper types whose update folds into the module they wrap (``.base``)."""
_MERGEABLE_PEFT_TAGS = frozenset(tag for _, tag, _ in _MERGEABLE)
_UNMERGEABLE_PEFT_TAGS = frozenset(tag for _, tag in _UNMERGEABLE)
_UNMERGEABLE_PEFT_WRAPPERS = tuple(wrapper for wrapper, _ in _UNMERGEABLE)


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
    return map_wrappers_innermost_first(model, MERGEABLE_PEFT_WRAPPERS, _fold)


def _fold(wrapper: eqx.Module) -> eqx.Module:
    fold = next(_FOLDS[cls] for cls in type(wrapper).__mro__ if cls in _FOLDS)
    return fold(wrapper)


__all__ = (
    "MERGEABLE_PEFT_WRAPPERS",
    "merge_peft",
)
