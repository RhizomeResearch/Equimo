"""Compatibility-critical primitives shared by PEFT delta formats."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any

import equinox as eqx
import jax
import jax.random as jr
import jax.tree_util as jtu
import numpy as np

from meristax.core.paths import computed_value_settings

from .._typing import Path, PyTree
from ..config import FineTuneBundleError
from ..paths import key_path_to_path, path_to_str
from ..tags import Tagger
from .base import get_path


def bundle_get_path(model: PyTree, path: Path, *, method_name: str):
    """Resolve a delta path with the stable bundle compatibility error."""

    try:
        return get_path(model, path)
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise FineTuneBundleError(
            f"{method_name} delta expects path {path_to_str(path)}, "
            "but the base model has no matching leaf."
        ) from error


def is_linear_like(module: Any) -> bool:
    """Return whether ``module`` exposes a callable two-dimensional weight."""

    weight = getattr(module, "weight", None)
    return (
        callable(module)
        and weight is not None
        and eqx.is_inexact_array(weight)
        and weight.ndim == 2
    )


def linear_weight(module: Any) -> jax.Array:
    """Return a validated linear-like weight array."""

    weight = getattr(module, "weight", None)
    if weight is None or not eqx.is_inexact_array(weight) or weight.ndim != 2:
        raise TypeError(f"{type(module).__name__} is not a linear-like module.")
    return weight


def linear_bias(module: Any) -> jax.Array | None:
    """Return a validated optional linear-like bias array."""

    bias = getattr(module, "bias", None)
    if bias is None:
        return None
    if not eqx.is_inexact_array(bias):
        raise TypeError(f"{type(module).__name__}.bias is not an inexact array.")
    return bias


def linear_state(linear: eqx.nn.Linear) -> dict[str, Any]:
    """Encode an Equinox linear layer without changing its state schema."""

    return {
        "in_features": linear.in_features,
        "out_features": linear.out_features,
        "use_bias": linear.bias is not None,
        "weight": linear.weight,
        "bias": linear.bias,
    }


def linear_from_state(state: dict[str, Any]) -> eqx.nn.Linear:
    """Decode the stable Equinox linear-layer state schema."""

    linear = eqx.nn.Linear(
        int(state["in_features"]),
        int(state["out_features"]),
        use_bias=bool(state["use_bias"]),
        key=jr.PRNGKey(0),
    )
    linear = eqx.tree_at(lambda layer: layer.weight, linear, state["weight"])
    if state["bias"] is not None:
        linear = eqx.tree_at(lambda layer: layer.bias, linear, state["bias"])
    return linear


def hash_inexact_pytree(
    model: PyTree,
    *,
    include_head: bool,
    include_values: bool,
    logical_ids_only: bool,
    prefix: str,
    tagger: Tagger | None = None,
) -> str:
    """Hash inexact leaves using explicit persisted-format policies.

    Without *include_head*, leaves that :func:`is_head_leaf` gives to the head
    under *tagger* are left out, and so are the settings of modules whose
    path it gives to the head, which *tagger* is asked about with
    ``leaf=None``.

    With *include_values*, the hash also covers the settings of modules that
    compute values from their configuration, such as RoPE periods, since
    those values are not leaves.
    """

    digest = hashlib.sha256()
    for key_path, leaf in jtu.tree_leaves_with_path(model):
        if not eqx.is_inexact_array(leaf):
            continue
        path = key_path_to_path(key_path)
        if not include_head and is_head_leaf(path, leaf, tagger):
            continue
        digest.update(path_to_str(path).encode())
        if logical_ids_only:
            digest.update(b"\0")
            continue
        digest.update(str(tuple(leaf.shape)).encode())
        digest.update(str(leaf.dtype).encode())
        if include_values:
            # A byte view of the host copy, so hashing makes no second copy.
            digest.update(np.ascontiguousarray(leaf).reshape(-1).view(np.uint8))
    if include_values:
        for key_path, name, setting in computed_value_settings(model):
            path = key_path_to_path(key_path)
            if include_head or not is_head_leaf(path, None, tagger):
                digest.update(f"{path_to_str(path)}.{name}={setting}".encode())
    return f"{prefix}{digest.hexdigest()}"


def hash_json(payload: Any) -> str:
    """Hash a JSON-serializable *payload*, for fingerprints that plans and bundles store.

    Changing the encoding changes every stored fingerprint.
    """
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def is_head_path(path: Path) -> bool:
    """Return whether a logical path belongs to a classifier head."""

    return any(str(part) in {"head", "classifier"} for part in path)


def is_head_leaf(path: Path, leaf: Any, tagger: Tagger | None = None) -> bool:
    """Return whether a leaf, or the module at *path* when *leaf* is ``None``, is head.

    Without *tagger* the path decides (:func:`is_head_path`); with one, its
    ``head`` tag does. Hashes that leave the head out ask this with
    ``leaf=None`` for each module that computes tables from its settings,
    such as RoPE, since those settings are not leaves; a tagger used there
    must then decide from the path alone.
    """

    if tagger is None:
        return is_head_path(path)
    return "head" in tagger(path, leaf)


def validate_logical_parameter_schema(
    schema: Mapping[str, int] | Iterable[tuple[str, int]],
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Validate and canonicalize a logical-ID to feature-width schema."""

    entries = tuple(schema.items()) if isinstance(schema, Mapping) else tuple(schema)
    if not entries:
        raise ValueError("Logical parameter schema must be non-empty.")
    logical_ids: list[str] = []
    feature_dims: list[int] = []
    seen: set[str] = set()
    for logical_id, feature_dim in entries:
        if not isinstance(logical_id, str) or not logical_id:
            raise ValueError("Logical parameter IDs must be non-empty strings.")
        if logical_id in seen:
            raise ValueError(f"Found duplicate logical parameter ID {logical_id!r}.")
        if not isinstance(feature_dim, int) or isinstance(feature_dim, bool):
            raise TypeError(
                f"Feature width for logical parameter ID {logical_id!r} must be an integer."
            )
        if feature_dim < 1:
            raise ValueError(
                f"Feature width for logical parameter ID {logical_id!r} must be positive."
            )
        seen.add(logical_id)
        logical_ids.append(logical_id)
        feature_dims.append(feature_dim)
    return tuple(logical_ids), tuple(feature_dims)


__all__ = (
    "bundle_get_path",
    "hash_inexact_pytree",
    "is_head_path",
    "is_linear_like",
    "linear_bias",
    "linear_from_state",
    "linear_state",
    "linear_weight",
    "validate_logical_parameter_schema",
)
