"""Internal helpers for avoiding dead PRNG work in static inference."""

from typing import Any

import jax.random as jr


def split_for_mode(key: Any, num: int = 2, *, inference: bool | None) -> tuple:
    """Split ``key`` unless inference is statically known to be deterministic."""

    if inference is True:
        return (key,) * num
    if key is None:
        raise ValueError(
            "A PRNG key is required for stochastic forward passes; pass key=... "
            "or run with inference=True."
        )
    return tuple(jr.split(key, num))


def fold_in_for_mode(key: Any, data: Any, *, inference: bool | None):
    """Fold ``data`` into ``key`` outside static deterministic inference."""

    if inference is True or key is None:
        return key
    return jr.fold_in(key, data)


# ``jr.fold_in(key, i)`` equals ``jr.split(key, n)[i]`` for ``i < n``, so site
# keys fold in values far above any split count and differ from the keys a
# module already hands to its other layers.
_SITE_OFFSET = 1 << 30


def site_key(key: Any, site: int, *, inference: bool | None):
    """Return the key for call site *site* of a module that received *key*.

    Sites are numbered within one method. Outside static inference the key is
    derived from *key* without consuming it, so the method's existing splits
    keep their values.
    """

    return fold_in_for_mode(key, _SITE_OFFSET + site, inference=inference)


def default_key_for_mode(
    key: Any,
    *,
    inference: bool | None,
    seed: int = 0,
):
    """Keep an absent key absent in static inference; otherwise use ``seed``."""

    if key is not None or inference is True:
        return key
    return jr.PRNGKey(seed)
