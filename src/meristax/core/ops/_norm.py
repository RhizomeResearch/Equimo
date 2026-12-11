"""Euclidean norms with a finite derivative for zero vectors."""

import jax
import jax.numpy as jnp


def sqrt_nonnegative(x: jax.Array) -> jax.Array:
    """Square root on nonnegative values, taking zero as the derivative at zero."""
    zero = x == 0
    return jnp.where(zero, 0, jnp.sqrt(jnp.where(zero, 1, x)))


def l2_norm(x: jax.Array, axis: int, *, keepdims: bool = False) -> jax.Array:
    working = x.astype(jnp.result_type(x, jnp.float32))
    return sqrt_nonnegative(
        jnp.sum(jnp.abs(working) ** 2, axis=axis, keepdims=keepdims)
    )
