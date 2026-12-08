from typing import Optional

import equinox as eqx
import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray
from meristax.core.layers._registry import make_get, make_register

_DROPOUT_REGISTRY: dict[str, type[eqx.Module]] = {}


def _drop_probability(p: float | jax.Array) -> float:
    if isinstance(p, jax.Array):
        if p.size != 1:
            raise ValueError(f"Got {p.size} values for p")
        p = float(p.reshape(()))
    else:
        p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"Drop probability must be between 0 and 1, got {p}.")
    return p


register_dropout = make_register(_DROPOUT_REGISTRY)


get_dropout = make_get(_DROPOUT_REGISTRY)


def split_drop_path(drop_path: float | list[float]) -> tuple[float, float]:
    """Normalize a 1-or-2-element drop-path spec into ``(rate1, rate2)``."""
    if isinstance(drop_path, list):
        if len(drop_path) == 1:
            return float(drop_path[0]), float(drop_path[0])
        if len(drop_path) == 2:
            return float(drop_path[0]), float(drop_path[1])
        raise AssertionError(
            f"`drop_path` needs 1 or 2 elements, got {len(drop_path)}."
        )
    return float(drop_path), float(drop_path)


@register_dropout()
class DropPath(eqx.Module, strict=True):
    """Applies drop path (stochastic depth) to one unbatched example.

    During training the whole input is zeroed with probability ``p`` and otherwise
    rescaled by ``1 / (1 - p)``; during inference this layer does nothing.
    """

    p: float
    inference: bool

    def __init__(
        self,
        p: float | jax.Array = 0.5,
        inference: bool = False,
    ):
        """**Arguments:**

        - `p`: The probability of dropping the whole input.
        - `inference`: Whether to actually apply dropout at all. If `True` then dropout
            is *not* applied. If `False` then dropout is applied. This may be toggled
            with overridden during [`DropPath.__call__`][].
        """

        self.p = _drop_probability(p)
        self.inference = inference

    def __call__(
        self,
        x: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: Optional[bool] = None,
    ) -> Array:
        """**Arguments:**

        - `x`: An any-dimensional JAX array to dropout.
        - `key`: A `jax.random.PRNGKey` used to provide randomness for calculating
            which elements to dropout. (Keyword only argument.)
        - `inference`: As per [`DropPath.__init__`][]. If `True` or
            `False` then it will take priority over `self.inference`. If `None`
            then the value from `self.inference` will be used.
        """

        if inference is None:
            inference = self.inference
        if isinstance(self.p, (int, float)) and self.p == 0:
            inference = True
        if inference:
            return x
        elif self.p == 1:
            return jnp.zeros_like(x)
        elif key is None:
            raise RuntimeError(
                "DropPath requires a key when running in non-deterministic mode."
            )
        else:
            # Modules are unbatched, so one draw keeps or drops the whole example.
            q = 1 - lax.stop_gradient(self.p)
            keep = jr.bernoulli(key, q)
            return x * keep / q


@register_dropout()
class DropPathAdd(eqx.Module, strict=True):
    """Applies drop path (stochastic depth), by adding the second input to the first.

    Note that this layer behaves differently during training and inference. During
    training then dropout is randomly applied; during inference this layer does nothing.
    """

    p: float
    inference: bool

    def __init__(
        self,
        p: float | jax.Array = 0.5,
        inference: bool = False,
    ):
        """**Arguments:**

        - `p`: The fraction of entries to set to zero. (On average.)
        - `inference`: Whether to actually apply dropout at all. If `True` then dropout
            is *not* applied. If `False` then dropout is applied. This may be toggled
            with overridden during [`DropPathAdd.__call__`][].
        """

        self.p = _drop_probability(p)
        self.inference = inference

    def __call__(
        self,
        x1: Array,
        x2: Array,
        *,
        key: Optional[PRNGKeyArray] = None,
        inference: Optional[bool] = None,
    ) -> Array:
        """**Arguments:**

        - `x1`: An any-dimensional JAX array.
        - `x2`: A x1-dimensional JAX array to stochastically add to x1.
        - `key`: A `jax.random.PRNGKey` used to provide randomness for calculating
            which elements to dropout. (Keyword only argument.)
        - `inference`: As per [`DropPathAdd.__init__`][]. If `True` or
            `False` then it will take priority over `self.inference`. If `None`
            then the value from `self.inference` will be used.
        """

        if inference is None:
            inference = self.inference
        if isinstance(self.p, (int, float)) and self.p == 0:
            inference = True
        if inference:
            return x1 + x2
        elif self.p == 1:
            return x1
        elif key is None:
            raise RuntimeError(
                "DropPathAdd requires a key when running in non-deterministic mode."
            )
        else:
            q = 1 - lax.stop_gradient(self.p)
            add = jr.bernoulli(key, q)
            return lax.cond(add, lambda x, y: x + y, lambda x, y: x, x1, x2)
