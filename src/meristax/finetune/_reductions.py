"""Stable reductions shared by feature extraction and fine-tuning heads."""

import jax
import jax.numpy as jnp

from meristax.core.ops._norm import l2_norm


def l2_normalize(x: jax.Array, eps: float, axis: int = -1) -> jax.Array:
    working = x.astype(jnp.result_type(x, jnp.float32))
    norm = l2_norm(working, axis, keepdims=True)
    return (working / jnp.maximum(norm, eps)).astype(jnp.result_type(x, 0.0))


def weighted_mean(x: jax.Array, weights: jax.Array, axis: int, eps: float) -> jax.Array:
    dtype = jnp.result_type(x, jnp.float32)
    weights = weights.astype(dtype)
    total = jnp.sum(weights, axis=axis)
    summed = jnp.sum(x.astype(dtype) * weights, axis=axis)
    result = summed / jnp.maximum(total, eps)
    return result.astype(jnp.result_type(x, 0.0))


def generalized_mean(
    x: jax.Array, axis: int | tuple[int, ...], p: float, eps: float
) -> jax.Array:
    working = x.astype(jnp.result_type(x, jnp.float32))
    powered = jnp.maximum(working, eps) ** p
    return (jnp.mean(powered, axis=axis) ** (1.0 / p)).astype(jnp.result_type(x, 0.0))
