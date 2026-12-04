"""DoRA modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from .._typing import Path, PyTree
from ..config import TargetSpec
from ..paths import path_to_str
from ..tags import Tagger, canonical_tags_for_path
from .base import get_path, iter_wrappers
from .lora import ScalingMode
from . import _common


@dataclass(frozen=True)
class DoRAConfig:
    """Configuration for DoRA linear wrappers."""

    rank: int = 8
    alpha: float = 16.0
    scaling: ScalingMode = "alpha_over_r"
    dropout: float = 0.0
    init: str = "kaiming_A_zero_B"
    magnitude_axis: Literal["logical_output"] = "logical_output"
    magnitude_init: Literal["base_weight_norm"] = "base_weight_norm"
    norm_gradient: Literal["full", "detached"] = "full"
    norm_impl: Literal["dense", "factored"] = "dense"
    eps: float = 1e-6
    train_base: bool = False
    mergeable: bool = True
    target: TargetSpec = field(
        default_factory=lambda: TargetSpec(
            tags_any=("attention.qkv", "attention.proj"),
        )
    )


class DoRALinear(eqx.Module):
    """Weight-decomposed low-rank adaptation for linear modules."""

    base: eqx.nn.Linear
    lora_A: jax.Array
    lora_B: jax.Array
    magnitude: jax.Array
    rank: int = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    scaling_mode: ScalingMode = eqx.field(static=True)
    dropout: float = eqx.field(static=True)
    eps: float = eqx.field(static=True)
    train_base: bool = eqx.field(static=True)
    mergeable: bool = eqx.field(static=True)
    norm_gradient: Literal["full", "detached"] = eqx.field(static=True)
    norm_impl: Literal["dense", "factored"] = eqx.field(static=True)

    def __init__(
        self,
        base: eqx.nn.Linear,
        *,
        rank: int,
        alpha: float,
        scaling: ScalingMode,
        dropout: float,
        eps: float,
        train_base: bool,
        mergeable: bool,
        key: jax.Array,
        magnitude_init: str = "base_weight_norm",
        norm_gradient: Literal["full", "detached"] = "full",
        norm_impl: Literal["dense", "factored"] = "dense",
        lora_A: jax.Array | None = None,
        lora_B: jax.Array | None = None,
        magnitude: jax.Array | None = None,
    ):
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling_mode = scaling
        self.dropout = dropout
        self.eps = eps
        self.train_base = train_base
        self.mergeable = mergeable
        self.norm_gradient = norm_gradient
        self.norm_impl = norm_impl
        if self.norm_impl not in {"dense", "factored"}:
            raise ValueError("DoRA norm_impl must be 'dense' or 'factored'.")
        if lora_A is None or lora_B is None:
            lora_A, lora_B = _init_lora(base, rank, key)
        self.lora_A = lora_A
        self.lora_B = lora_B
        self.magnitude = (
            _init_magnitude(base, magnitude_init) if magnitude is None else magnitude
        )

    @property
    def scaling(self) -> float:
        if self.scaling_mode == "alpha_over_r":
            return float(self.alpha / self.rank)
        if self.scaling_mode == "alpha_over_sqrt_r":
            return float(self.alpha / jnp.sqrt(self.rank))
        raise ValueError(f"Unsupported DoRA scaling mode {self.scaling_mode!r}.")

    def weight(self) -> jax.Array:
        direction = self.base.weight + self._delta_weight()
        direction_norm = self._direction_norm()[:, None]
        direction = direction / jnp.maximum(direction_norm, self.eps)
        return direction * self.magnitude[:, None]

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = True,
    ) -> jax.Array:
        if self.dropout > 0.0 and not inference:
            if key is None:
                raise ValueError("A PRNG key is required when DoRA dropout is active.")
            y = self._dropout_weight_projection(x, key)
        else:
            direction_norm = self._direction_norm()
            projected = self.base.weight @ x + self._lora_projection(x)
            y = projected * self.magnitude / jnp.maximum(direction_norm, self.eps)
        if self.base.bias is not None:
            y = y + self.base.bias
        return _common.as_activation(y, x)

    def _delta_weight(self) -> jax.Array:
        return (self.lora_B @ self.lora_A) * self.scaling

    def _lora_projection(self, x: jax.Array) -> jax.Array:
        return (self.lora_B @ (self.lora_A @ x)) * self.scaling

    def _direction_norm(self) -> jax.Array:
        """Row norms of the adapted weight, in the dtype of ``magnitude``.

        Sums of squares overflow float16 and lose bits in bfloat16, so they are
        computed in at least float32; at initialization the result then equals
        ``magnitude`` exactly (see ``_init_magnitude``).
        """

        dtype = jnp.promote_types(self.base.weight.dtype, jnp.float32)
        weight = self.base.weight.astype(dtype)
        lora_A = self.lora_A.astype(dtype)
        lora_B = self.lora_B.astype(dtype)
        if self.norm_impl == "dense":
            direction_norm = jnp.linalg.norm(
                weight + (lora_B @ lora_A) * self.scaling, axis=1
            )
        else:
            direction_norm = _factored_norm(weight, lora_A, lora_B, self.scaling)
        direction_norm = direction_norm.astype(self.magnitude.dtype)
        if self.norm_gradient == "detached":
            direction_norm = jax.lax.stop_gradient(direction_norm)
        return direction_norm

    def _dropout_weight_projection(self, x: jax.Array, key: jax.Array) -> jax.Array:
        direction_norm = self._direction_norm()
        x_drop = _common.dropout(x, self.dropout, key)
        projected = (
            self.base.weight @ x + (self.lora_B @ (self.lora_A @ x_drop)) * self.scaling
        )
        return projected * self.magnitude / jnp.maximum(direction_norm, self.eps)


class DoRAMergedLinear(DoRALinear):
    """DoRA wrapper for fused projections such as QKV linears."""


def apply_dora(
    model: PyTree,
    config: DoRAConfig | None = None,
    *,
    key: jax.Array,
    tagger: Tagger = canonical_tags_for_path,
) -> PyTree:
    """Apply DoRA wrappers to selected linears."""

    config = DoRAConfig() if config is None else config
    targets = _common.resolve_module_targets(
        model, config.target, tagger=tagger, rewrites=("weight",)
    )
    keys = jr.split(key, len(targets.paths))
    updated = model
    for module_path, subkey in zip(targets.paths, keys, strict=True):
        module = get_path(updated, module_path)
        if _common.inside_wrapper(updated, module_path, DoRALinear):
            continue
        if not isinstance(module, eqx.nn.Linear):
            raise TypeError(
                f"DoRA target {path_to_str(module_path)!r} is "
                f"{type(module).__name__}, expected eqx.nn.Linear."
            )
        wrapper_type = (
            DoRAMergedLinear
            if module_path in targets.fused_qkv
            or "qkv" in {str(part) for part in module_path}
            else DoRALinear
        )
        if config.init != "kaiming_A_zero_B":
            raise ValueError(
                f"Unsupported DoRA init {config.init!r}; expected kaiming_A_zero_B."
            )
        updated = eqx.tree_at(
            lambda tree, p=module_path: get_path(tree, p),
            updated,
            wrapper_type(
                module,
                rank=config.rank,
                alpha=config.alpha,
                scaling=config.scaling,
                dropout=config.dropout,
                eps=config.eps,
                train_base=config.train_base,
                mergeable=config.mergeable,
                magnitude_init=config.magnitude_init,
                norm_gradient=config.norm_gradient,
                norm_impl=config.norm_impl,
                key=subkey,
            ),
        )
    return updated


def merge_dora(model: PyTree) -> PyTree:
    """Fold every DoRA wrapper into its base ``eqx.nn.Linear`` module."""

    updated = model
    for path, module in iter_dora_modules(updated):
        if not module.mergeable:
            raise ValueError("This DoRA module is not mergeable.")
        base = eqx.tree_at(
            lambda linear: linear.weight,
            module.base,
            module.weight().astype(module.base.weight.dtype),
        )
        updated = eqx.tree_at(lambda tree, p=path: get_path(tree, p), updated, base)
    return updated


def iter_dora_modules(model: PyTree) -> tuple[tuple[Path, DoRALinear], ...]:
    """Return path/module pairs for DoRA wrappers in ``model``."""

    return iter_wrappers(model, DoRALinear)


def _init_lora(
    base: eqx.nn.Linear,
    rank: int,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    weight = base.weight
    if weight.ndim != 2:
        raise ValueError("DoRA linear weight must be rank 2.")
    out_features, in_features = weight.shape
    key_a, _ = jr.split(key, 2)
    bound = jnp.sqrt(6.0 / in_features)
    lora_A = jr.uniform(
        key_a,
        (rank, in_features),
        minval=-bound,
        maxval=bound,
        dtype=weight.dtype,
    )
    lora_B = jnp.zeros((out_features, rank), dtype=weight.dtype)
    return lora_A, lora_B


def _factored_norm(
    weight: jax.Array, lora_A: jax.Array, lora_B: jax.Array, scaling: float
) -> jax.Array:
    """Row norms of ``weight + scaling * lora_B @ lora_A`` without forming it."""

    base_sq = jnp.sum(jnp.square(weight), axis=1)
    base_cross = weight @ lora_A.T
    gram = lora_A @ lora_A.T
    cross = 2.0 * scaling * jnp.sum(lora_B * base_cross, axis=1)
    delta_sq = (scaling**2) * jnp.einsum("or,rs,os->o", lora_B, gram, lora_B)
    return jnp.sqrt(jnp.maximum(base_sq + cross + delta_sq, 0.0))


def _init_magnitude(base: eqx.nn.Linear, magnitude_init: str) -> jax.Array:
    if magnitude_init == "base_weight_norm":
        dtype = jnp.promote_types(base.weight.dtype, jnp.float32)
        norm = jnp.linalg.norm(base.weight.astype(dtype), axis=1)
        return norm.astype(base.weight.dtype)
    raise ValueError(
        "Unsupported DoRA magnitude_init "
        f"{magnitude_init!r}; expected 'base_weight_norm'."
    )


__all__ = (
    "DoRAConfig",
    "DoRALinear",
    "DoRAMergedLinear",
    "apply_dora",
    "iter_dora_modules",
    "merge_dora",
)
