"""Parameter counts of abstract models, comparable with PyTorch's ``numel`` sums."""

import math

import jax
import jax.numpy as jnp


def num_parameters(model) -> int:
    """Count the floating-point entries of a model built with ``eqx.filter_eval_shape``."""
    return sum(
        math.prod(leaf.shape)
        for leaf in jax.tree.leaves(model)
        if isinstance(leaf, jax.ShapeDtypeStruct)
        and jnp.issubdtype(leaf.dtype, jnp.inexact)
    )
