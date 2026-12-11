"""Stable names for PyTree paths, and the settings behind computed tables.

Checkpoints and fine-tuning bundles name tensors with :func:`path_to_str`:
model arrays by their path (:func:`named_arrays`) and ``eqx.nn.State``
arrays by the path of their ``StateIndex`` (:func:`state_arrays`), so a
state saved in one process binds to the markers of another
(:func:`bind_state`). Hashes that identify a model add
:func:`computed_value_settings`, since tables a module computes from static
fields are not leaves.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax
import jax.tree_util as jtu

from meristax._io import preview
from meristax.core.tags import Path, key_path_to_path

type KeyPath = tuple[Any, ...]


def path_to_str(path: Path) -> str:
    """Format a path as an unambiguous dot-separated string.

    Identifier-like components are written as they are. Dots and backslashes
    inside string components are escaped, and integer-looking string components
    get a ``\\s`` prefix so they cannot be confused with sequence indices.
    """

    return ".".join(_format_path_part(part) for part in path)


def str_to_path(path: str) -> Path:
    """Parse a path produced by :func:`path_to_str`."""

    if not path:
        return ()
    return tuple(_decode_path_part(part) for part in _split_path(path))


def is_path_prefix(prefix: Path, path: Path) -> bool:
    """Return whether ``prefix`` identifies ``path`` or one of its parents."""

    return len(prefix) <= len(path) and path[: len(prefix)] == prefix


def tensor_name(key_path: KeyPath) -> str:
    """Name the leaf at a JAX *key_path* as checkpoints and bundles store it."""

    return path_to_str(key_path_to_path(key_path))


def named_arrays(tree: Any, prefix: KeyPath = ()) -> dict[str, Any]:
    """Return the array leaves of *tree* by :func:`tensor_name`, under *prefix*.

    ``jax.ShapeDtypeStruct`` leaves of ``eqx.filter_eval_shape`` templates
    count as arrays. Other leaves are configuration the constructor supplies,
    such as functions and the Python ``p`` and ``inference`` of
    ``eqx.nn.Dropout``, and ``StateIndex`` leaves hold values that live in
    the state; none of them is named.

    Raises:
        ValueError: If two leaves get the same name.
    """

    arrays: dict[str, Any] = {}
    for key_path, leaf in jtu.tree_leaves_with_path(tree, is_leaf=is_state_index):
        if eqx.is_array(leaf) or isinstance(leaf, jax.ShapeDtypeStruct):
            name = tensor_name((*prefix, *key_path))
            if name in arrays:
                raise ValueError(f"Two leaves share the tensor name {name!r}.")
            arrays[name] = leaf
    return arrays


def state_index_paths(model: Any) -> dict[Any, KeyPath]:
    """Return the key path of each ``eqx.nn.StateIndex`` of *model*, by marker.

    Raises:
        ValueError: If one ``StateIndex`` appears at two paths.
    """

    paths: dict[Any, KeyPath] = {}
    for key_path, leaf in jtu.tree_leaves_with_path(model, is_leaf=is_state_index):
        if not is_state_index(leaf):
            continue
        if leaf.marker in paths:
            raise ValueError(
                f"{tensor_name(paths[leaf.marker])!r} and {tensor_name(key_path)!r} "
                "hold the same eqx.nn.StateIndex; state is named by the path of "
                "its StateIndex, so each must appear once."
            )
        paths[leaf.marker] = key_path
    return paths


def state_arrays(paths: Mapping[Any, KeyPath], state: eqx.nn.State) -> dict[str, Any]:
    """Return the arrays of *state*, named under the path of their ``StateIndex``.

    *paths* is :func:`state_index_paths` of the model *state* belongs to.

    Raises:
        TypeError: If *state* is not an ``eqx.nn.State``.
        ValueError: If *state* misses an entry of the model or holds entries
            of other modules.
    """

    values, markers = _state_entries(state)
    missing = [
        tensor_name(path) for marker, path in paths.items() if marker not in markers
    ]
    if missing:
        raise ValueError(
            f"The state has no entry for the StateIndex at {preview(missing)}; "
            "pass the state built with this model."
        )
    if len(markers) != len(paths):
        raise ValueError(
            f"The state holds {len(markers) - len(paths)} entries for StateIndex "
            "objects outside the model; pass state.substate(model)."
        )
    arrays: dict[str, Any] = {}
    for value, marker in zip(values, markers, strict=True):
        arrays |= named_arrays(value, prefix=paths[marker])
    return arrays


def bind_state(
    paths: Mapping[Any, KeyPath], state: eqx.nn.State, arrays: Mapping[str, Any]
) -> eqx.nn.State:
    """Return a new *state* holding *arrays*, named as :func:`state_arrays` names them.

    The result keeps the markers of *state*, so it binds to the model whose
    :func:`state_index_paths` are *paths*; *state* itself is not changed.
    """

    values, markers = _state_entries(state)
    restored = tuple(
        jtu.tree_map_with_path(
            lambda sub_path, _, prefix=paths[marker]: arrays[
                tensor_name((*prefix, *sub_path))
            ],
            value,
        )
        for value, marker in zip(values, markers, strict=True)
    )
    return eqx.nn.State.tree_unflatten(markers, restored)


def require_state(state: Any) -> eqx.nn.State:
    """Return *state*, checked to be an ``eqx.nn.State``.

    Raises:
        TypeError: If it is not.
    """

    if not isinstance(state, eqx.nn.State):
        raise TypeError(
            f"state= must be an eqx.nn.State, as eqx.nn.make_with_state returns, "
            f"not {type(state).__name__}."
        )
    return state


def _state_entries(state: Any) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Return the values of *state* and their markers."""

    return require_state(state).tree_flatten()


def is_state_index(node: Any) -> bool:
    """Whether *node* is an ``eqx.nn.StateIndex``, for ``is_leaf=``."""

    return isinstance(node, eqx.nn.StateIndex)


def computed_value_settings(model: Any) -> list[tuple[tuple[Any, ...], str, str]]:
    """Return ``(key path, field name, str(value))`` for the static fields of
    every module that computes static tables, such as RoPE frequencies.

    A module marks itself with ``_has_computed_tables: ClassVar[bool] = True``.
    Its tables are not leaves, so hashes over leaves cannot see them; they
    follow from these fields, which hashes that identify a model therefore
    include. Strings keep the hashes independent of floating-point rounding.
    """

    settings: list[tuple[tuple[Any, ...], str, str]] = []
    for path, node in jtu.tree_leaves_with_path(model, is_leaf=_has_computed_tables):
        if not _has_computed_tables(node):
            continue
        settings.extend(
            (path, field.name, str(getattr(node, field.name)))
            for field in dataclasses.fields(node)
            if field.metadata.get("static", False)
        )
    return settings


def _has_computed_tables(node: Any) -> bool:
    return getattr(type(node), "_has_computed_tables", False)


def _parse_path_part(part: str) -> str | int:
    try:
        return int(part)
    except ValueError:
        return part


def _format_path_part(part: str | int) -> str:
    if isinstance(part, int):
        return str(part)
    escaped = part.replace("\\", "\\\\").replace(".", "\\.")
    if not part or isinstance(_parse_path_part(part), int):
        return f"\\s{escaped}"
    return escaped


def _split_path(path: str) -> tuple[str, ...]:
    parts: list[str] = []
    current: list[str] = []
    index = 0
    while index < len(path):
        char = path[index]
        if char == "\\":
            if index + 1 >= len(path):
                raise ValueError("Path cannot end with an escape character.")
            current.extend((char, path[index + 1]))
            index += 2
            continue
        if char == ".":
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
        index += 1
    parts.append("".join(current))
    return tuple(parts)


def _decode_path_part(part: str) -> str | int:
    force_string = part.startswith("\\s")
    if force_string:
        part = part[2:]

    decoded: list[str] = []
    index = 0
    while index < len(part):
        if part[index] == "\\":
            if index + 1 >= len(part):
                raise ValueError("Path cannot end with an escape character.")
            decoded.append(part[index + 1])
            index += 2
        else:
            decoded.append(part[index])
            index += 1
    value = "".join(decoded)
    return value if force_string else _parse_path_part(value)
