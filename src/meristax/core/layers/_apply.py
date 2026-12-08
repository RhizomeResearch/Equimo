"""Apply vector modules over arrays of any rank.

Layers a model calls on vectors, such as linear projections, can be replaced
after construction, for instance by fine-tuning wrappers with dropout. A
replacement that needs the forward pass's PRNG key and mode sets a truthy
``_needs_key`` attribute; it is then called as
``module(v, key=k, inference=inference)`` with one key per vector. Every other
module is called exactly as before, so models without such layers trace the
same program.
"""

from typing import Any

import equinox as eqx
import jax
import jax.random as jr

from .._prng import site_key


def _apply_linear(
    module: eqx.Module,
    x: jax.Array,
    *,
    key: Any = None,
    inference: bool | None = None,
    site: int = 0,
) -> jax.Array:
    """Apply a vector module to every vector along the last axis of *x*.

    *key* is the calling method's own key, and *site* numbers the call within
    that method (see :func:`meristax.core._prng.site_key`).
    """

    if not _needs_key(module):
        apply = module
        for _ in range(x.ndim - 1):
            apply = jax.vmap(apply)
        return apply(x)
    return _apply_keyed(module, x, key=key, inference=inference, site=site)


def _apply_module_last_dim(
    module: eqx.Module,
    x: jax.Array,
    *,
    key: Any = None,
    inference: bool | None = None,
    site: int = 0,
) -> jax.Array:
    """Apply a vector module independently over every leading dimension.

    Like :func:`_apply_linear`, but flattening the leading axes into one, which
    lowers to a different program for inputs that are not matrices.
    """

    if not _needs_key(module):
        leading_shape = x.shape[:-1]
        flat = x.reshape(-1, x.shape[-1])
        output = jax.vmap(module)(flat)
        return output.reshape(*leading_shape, output.shape[-1])
    return _apply_keyed(module, x, key=key, inference=inference, site=site)


def _apply_layers(
    module: eqx.Module,
    x: jax.Array,
    *,
    key: Any = None,
    inference: bool | None = None,
) -> jax.Array:
    """Apply *module* over the last axis of *x*, an ``eqx.nn.Sequential`` layer
    by layer, layer *i* at site *i* of *key*.

    ``eqx.nn.Sequential`` would call its layers without the key and mode that
    a replaced layer (a fine-tuning wrapper with dropout) needs.
    """

    layers = module.layers if isinstance(module, eqx.nn.Sequential) else (module,)
    for site, layer in enumerate(layers):
        x = _apply_linear(layer, x, key=key, inference=inference, site=site)
    return x


def _needs_key(module: Any) -> bool:
    return bool(getattr(module, "_needs_key", False))


def _apply_keyed(
    module: eqx.Module,
    x: jax.Array,
    *,
    key: Any,
    inference: bool | None,
    site: int,
) -> jax.Array:
    flat = x.reshape(-1, x.shape[-1])
    if inference is True or key is None:
        # Without a key the module decides: dropout outside inference raises.
        output = jax.vmap(lambda v: module(v, inference=inference))(flat)
    else:
        keys = jr.split(site_key(key, site, inference=inference), flat.shape[0])
        output = jax.vmap(lambda v, k: module(v, key=k, inference=inference))(
            flat, keys
        )
    return output.reshape(*x.shape[:-1], output.shape[-1])
