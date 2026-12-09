"""Single-head attention inputs whose logits collapse when rounded to bfloat16.

With queries and keys equal to ``TOKENS``, the first query's logits are
``16 * 16 + 1 = 257`` and ``16 * 16 = 256``. Both are exact in float32, but
bfloat16 rounds them to 256, which splits that query's attention evenly. Each
value marks its token, so an attention output reads the attention weights.
"""

import math
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp

TOKENS = jnp.asarray([[16.0, 1.0], [16.0, 0.0]], dtype=jnp.bfloat16)

# softmax((257, 256) / sqrt(2)) for a head width of 2.
FIRST_KEY_WEIGHT = 1 / (1 + math.exp(-(2**-0.5)))


def value(token: jax.Array) -> jax.Array:
    """``(1, 0)`` for the first token and ``(0, 1)`` for the second."""
    return jnp.stack([token[1], 1 - token[1]])


def qkv(token: jax.Array) -> jax.Array:
    """Fused query, key and value of a token, for one head of width 2."""
    return jnp.concatenate([token, token, value(token)])


def channel_map(tokens: jax.Array) -> jax.Array:
    """Lay out ``[tokens, channels]`` as a ``[channels, 1, tokens]`` map."""
    return tokens.T[:, None, :]


class Projection(eqx.Module):
    """Replace a projection with ``fn``, ignoring any key or mode argument."""

    fn: Callable[[jax.Array], jax.Array]

    def __call__(self, x: jax.Array, *args, **kwargs) -> jax.Array:
        return self.fn(x)


IDENTITY = Projection(lambda x: x)
