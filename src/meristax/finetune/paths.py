"""Path utilities for Meristax fine-tuning PyTrees."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax.tree_util as jtu

from meristax.core.paths import is_path_prefix, path_to_str, str_to_path
from meristax.core.tags import key_path_to_path

from ._typing import Path, PyTree
from .config import ParamInfo

LeafFilter = Callable[[Any], bool]


def iter_param_leaves(
    tree: PyTree,
    *,
    predicate: LeafFilter = eqx.is_inexact_array,
) -> tuple[tuple[Path, Any], ...]:
    """Return stable paths and values for parameter-like leaves."""

    filtered = eqx.filter(tree, predicate)
    return tuple(
        (key_path_to_path(key_path), leaf)
        for key_path, leaf in jtu.tree_leaves_with_path(filtered)
        if predicate(leaf)
    )


def iter_param_paths(
    tree: PyTree,
    *,
    predicate: LeafFilter = eqx.is_inexact_array,
) -> tuple[Path, ...]:
    """Return stable paths for parameter-like leaves."""

    return tuple(path for path, _ in iter_param_leaves(tree, predicate=predicate))


def extract_param_paths(
    tree: PyTree,
    *,
    predicate: LeafFilter = eqx.is_inexact_array,
) -> tuple[str, ...]:
    """Return dot-formatted paths for parameter-like leaves."""

    return tuple(
        path_to_str(path) for path in iter_param_paths(tree, predicate=predicate)
    )


def make_path_tree(
    tree: PyTree,
    *,
    predicate: LeafFilter = eqx.is_inexact_array,
) -> PyTree:
    """Replace parameter-like leaves with their stable paths."""

    filtered = eqx.filter(tree, predicate)
    return jtu.tree_map_with_path(
        lambda key_path, _: key_path_to_path(key_path),
        filtered,
    )


def make_param_info_tree(
    tree: PyTree,
    *,
    predicate: LeafFilter = eqx.is_inexact_array,
) -> PyTree:
    """Replace parameter-like leaves with base ``ParamInfo`` records."""

    filtered = eqx.filter(tree, predicate)
    return jtu.tree_map_with_path(_param_info_from_leaf, filtered)


def _param_info_from_leaf(key_path: tuple[Any, ...], leaf: Any) -> ParamInfo:
    return ParamInfo(
        path=key_path_to_path(key_path),
        logical_id=path_to_str(key_path_to_path(key_path)),
        is_array=eqx.is_array(leaf),
        is_inexact_array=eqx.is_inexact_array(leaf),
    )


__all__ = (
    "LeafFilter",
    "extract_param_paths",
    "is_path_prefix",
    "iter_param_leaves",
    "iter_param_paths",
    "key_path_to_path",
    "make_param_info_tree",
    "make_path_tree",
    "path_to_str",
    "str_to_path",
)
