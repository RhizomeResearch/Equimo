"""DoRA modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from meristax.core.ops._norm import l2_norm, sqrt_nonnegative

from .._typing import Path, PyTree
from ..config import TargetSpec
from ..paths import path_to_str
from ..tags import Tagger
from . import _common
from .base import get_path, iter_wrappers, map_wrappers
from .lora import ScalingMode, _init_lora, _scaling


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

    _reads_base_weight: ClassVar[bool] = True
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
        return _scaling(self.scaling_mode, self.alpha, self.rank)

    def weight(self) -> jax.Array:
        dtype = jnp.result_type(self.base.weight, self.lora_A, self.lora_B)
        delta = jnp.matmul(
            self.lora_B,
            self.lora_A,
            preferred_element_type=jnp.result_type(dtype, jnp.float32),
        )
        direction = self.base.weight + self.scaling * delta
        return (direction * self._magnitude_scale()[:, None]).astype(
            jnp.result_type(dtype, self.magnitude)
        )

    def _magnitude_scale(self) -> jax.Array:
        # Round the norm like the stored initial magnitude so a zero adapter
        # reproduces the base projection. Form their ratio in working precision.
        dtype = jnp.result_type(self.magnitude, jnp.float32)
        norm = self._direction_norm()
        rounded = norm.astype(self.magnitude.dtype).astype(dtype)
        norm = jnp.where(jnp.isfinite(rounded), rounded, norm)
        return self.magnitude.astype(dtype) / jnp.maximum(norm, self.eps)

    @property
    def _needs_key(self) -> bool:
        # Hosts then forward their key and mode (meristax.core.layers._apply).
        return self.dropout > 0.0

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = None,
    ) -> jax.Array:
        low_rank_input = (
            _common.wrapper_dropout(x, self.dropout, key)
            if self.dropout > 0.0 and not inference
            else x
        )
        dtype = jnp.result_type(
            x, self.base.weight, self.lora_A, self.lora_B, jnp.float32
        )
        base = jnp.matmul(self.base.weight, x, preferred_element_type=dtype)
        hidden = jnp.matmul(self.lora_A, low_rank_input, preferred_element_type=dtype)
        delta = (self.lora_B @ hidden) * self.scaling
        scale = self._magnitude_scale()
        y = scale * (base + delta)
        if self.base.bias is not None:
            y = y + self.base.bias
        if jnp.result_type(self.base.weight, x) != dtype:
            # At identity, match the native low-precision dot and fused bias.
            # Only correct rounding in the forward pass: the adapter and its
            # magnitude must still receive their first gradient.
            native = self.base(x)
            identity = (scale == 1) & (delta == 0) & jnp.isfinite(native)
            y = y + jax.lax.stop_gradient(jnp.where(identity, native - y, 0))
        return _common.as_activation(y, x)

    def _direction_norm(self) -> jax.Array:
        """Row norms of the adapted weight in at least FP32."""
        dtype = jnp.promote_types(self.base.weight.dtype, jnp.float32)
        weight = self.base.weight.astype(dtype)
        lora_A = self.lora_A.astype(dtype)
        lora_B = self.lora_B.astype(dtype)
        if self.norm_impl == "dense":
            direction_norm = l2_norm(weight + (lora_B @ lora_A) * self.scaling, axis=1)
        else:
            direction_norm = _factored_norm(weight, lora_A, lora_B, self.scaling)
        if self.norm_gradient == "detached":
            direction_norm = jax.lax.stop_gradient(direction_norm)
        return direction_norm


class DoRAMergedLinear(DoRALinear):
    """DoRA wrapper for fused projections such as QKV linears."""


def apply_dora(
    model: PyTree,
    config: DoRAConfig | None = None,
    *,
    key: jax.Array,
    tagger: Tagger | None = None,
) -> PyTree:
    """Apply DoRA wrappers to selected linears."""

    config = DoRAConfig() if config is None else config
    targets = _common.resolve_module_targets(
        model, config.target, tagger=tagger, rewrites=("weight",), own=DoRALinear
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
            DoRAMergedLinear if targets.is_fused_qkv(module_path) else DoRALinear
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

    return map_wrappers(model, DoRALinear, _fold_dora)


def _fold_dora(module: DoRALinear) -> eqx.Module:
    if not module.mergeable:
        raise ValueError("This DoRA module is not mergeable.")
    return eqx.tree_at(
        lambda linear: linear.weight,
        module.base,
        module.weight().astype(module.base.weight.dtype),
    )


def iter_dora_modules(model: PyTree) -> tuple[tuple[Path, DoRALinear], ...]:
    """Return path/module pairs for DoRA wrappers in ``model``."""

    return iter_wrappers(model, DoRALinear)


def _factored_norm(
    weight: jax.Array, lora_A: jax.Array, lora_B: jax.Array, scaling: float
) -> jax.Array:
    """Row norms of ``weight + scaling * lora_B @ lora_A`` without forming it."""

    base_sq = jnp.sum(jnp.square(weight), axis=1)
    base_cross = weight @ lora_A.T
    gram = lora_A @ lora_A.T
    cross = 2.0 * scaling * jnp.sum(lora_B * base_cross, axis=1)
    delta_sq = (scaling**2) * jnp.einsum("or,rs,os->o", lora_B, gram, lora_B)
    return sqrt_nonnegative(jnp.maximum(base_sq + cross + delta_sq, 0.0))


def _init_magnitude(base: eqx.nn.Linear, magnitude_init: str) -> jax.Array:
    if magnitude_init == "base_weight_norm":
        return l2_norm(base.weight, axis=1).astype(base.weight.dtype)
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
