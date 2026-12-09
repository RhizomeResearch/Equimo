"""Pooling policies for fine-tuning feature extraction."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from meristax.core.ops import softmax
from meristax.utils import pool_sd

PoolName = Literal[
    "auto",
    "none",
    "cls",
    "cls_patch_mean",
    "global_avg",
    "mean_token",
    "mean_patch",
    "mean_frame",
    "attention",
    "gem",
    "last_token",
]


class CLSPool(eqx.Module):
    """Return the CLS/prefix token at ``index``."""

    index: int = eqx.field(static=True)

    def __init__(self, index: int = 0):
        self.index = index

    def __call__(self, x: jax.Array, **kwargs) -> jax.Array:
        del kwargs
        return x[self.index]


class MeanTokenPool(eqx.Module):
    """Mean-pool token or frame features."""

    axis: int = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    def __init__(self, axis: int = 0, eps: float = 1e-12):
        self.axis = axis
        self.eps = eps

    def __call__(self, x: jax.Array, *, mask: jax.Array | None = None) -> jax.Array:
        if mask is None:
            return jnp.mean(x, axis=self.axis)

        weights = mask.astype(x.dtype)
        while weights.ndim < x.ndim:
            weights = jnp.expand_dims(weights, axis=-1)
        total = jnp.sum(weights, axis=self.axis)
        return jnp.sum(x * weights, axis=self.axis) / jnp.maximum(total, self.eps)


class MeanPatchPool(eqx.Module):
    """Mean-pool patch tokens while excluding prefix, prompt and suffix tokens."""

    num_prefix_tokens: int = eqx.field(static=True)
    num_prompt_tokens: int = eqx.field(static=True)
    num_suffix_tokens: int = eqx.field(static=True)

    def __init__(
        self,
        num_prefix_tokens: int = 1,
        *,
        num_prompt_tokens: int = 0,
        num_suffix_tokens: int = 0,
    ):
        self.num_prefix_tokens = num_prefix_tokens
        self.num_prompt_tokens = num_prompt_tokens
        self.num_suffix_tokens = num_suffix_tokens

    def __call__(self, x: jax.Array, **kwargs) -> jax.Array:
        del kwargs
        start = self.num_prefix_tokens + self.num_prompt_tokens
        return jnp.mean(x[start : x.shape[0] - self.num_suffix_tokens], axis=0)


class CLSPatchMeanPool(eqx.Module):
    """Concatenate the CLS token with the mean over patch tokens."""

    num_prefix_tokens: int = eqx.field(static=True)
    num_prompt_tokens: int = eqx.field(static=True)
    num_suffix_tokens: int = eqx.field(static=True)

    def __init__(
        self,
        num_prefix_tokens: int = 1,
        *,
        num_prompt_tokens: int = 0,
        num_suffix_tokens: int = 0,
    ):
        self.num_prefix_tokens = num_prefix_tokens
        self.num_prompt_tokens = num_prompt_tokens
        self.num_suffix_tokens = num_suffix_tokens

    def __call__(self, x: jax.Array, **kwargs) -> jax.Array:
        del kwargs
        return pool_sd(
            x[: x.shape[0] - self.num_suffix_tokens],
            pool_type="cls_patch_mean",
            num_prefix_tokens=self.num_prefix_tokens + self.num_prompt_tokens,
            reduce_include_prefix=False,
        )


class MeanFramePool(MeanTokenPool):
    """Alias module for audio/frame feature pooling."""


class _NativeReadoutPool(eqx.Module):
    """Apply a transformer's configured readout to normalized token features."""

    pool_type: str = eqx.field(static=True)
    num_prefix_tokens: int = eqx.field(static=True)
    average_distillation_tokens: bool = eqx.field(static=True)

    def __init__(
        self,
        pool_type: str,
        *,
        num_prefix_tokens: int,
        average_distillation_tokens: bool = False,
    ):
        self.pool_type = pool_type
        self.num_prefix_tokens = num_prefix_tokens
        self.average_distillation_tokens = average_distillation_tokens

    def __call__(self, features: jax.Array | dict, **kwargs) -> jax.Array:
        del kwargs
        if isinstance(features, dict):
            return self._pool_dict(features)
        if self.pool_type == "token" and self.average_distillation_tokens:
            return 0.5 * (features[0] + features[1])
        return pool_sd(
            features,
            pool_type=self.pool_type,
            num_prefix_tokens=self.num_prefix_tokens,
            reduce_include_prefix=False,
        )

    def _pool_dict(self, features: dict) -> jax.Array:
        cls_token = features.get("x_norm_cls_token")
        dist_token = features.get("x_norm_dist_token")
        patch_tokens = features.get("x_norm_patchtokens")

        if self.pool_type == "token":
            if cls_token is None:
                raise ValueError(
                    "Native token pooling requires normalized CLS features."
                )
            if self.average_distillation_tokens:
                if dist_token is None:
                    raise ValueError(
                        "Native distillation-token pooling requires normalized "
                        "distillation features."
                    )
                return 0.5 * (cls_token + dist_token)
            return cls_token

        if patch_tokens is None:
            raise ValueError(
                "Native aggregate pooling requires normalized patch features."
            )
        if self.pool_type == "cls_patch_mean":
            if cls_token is None:
                raise ValueError("CLS-patch pooling requires normalized CLS features.")
            return jnp.concatenate([cls_token, jnp.mean(patch_tokens, axis=0)], axis=0)
        if self.pool_type == "avg":
            return jnp.mean(patch_tokens, axis=0)
        if self.pool_type == "avgmax":
            return 0.5 * (
                jnp.mean(patch_tokens, axis=0) + jnp.max(patch_tokens, axis=0)
            )
        if self.pool_type == "max":
            return jnp.max(patch_tokens, axis=0)
        raise ValueError(f"Unknown native pool type {self.pool_type!r}.")


class AttentionPool(eqx.Module):
    """Single-query attention pooling over token features."""

    query: jax.Array
    eps: float = eqx.field(static=True)

    def __init__(self, dim: int, *, key: jax.Array, eps: float = 1e-12):
        self.query = jr.normal(key, (dim,), dtype=jnp.float32) / jnp.sqrt(dim)
        self.eps = eps

    def __call__(self, x: jax.Array, *, mask: jax.Array | None = None) -> jax.Array:
        scores = jnp.matmul(
            x,
            self.query,
            preferred_element_type=jnp.promote_types(
                jnp.result_type(x, self.query), jnp.float32
            ),
        )
        valid = None if mask is None else mask.astype(bool)
        weights = softmax(scores, axis=0, where=valid)
        pooled = jnp.sum(x * weights[:, None], axis=0)
        pooled = pooled / jnp.maximum(jnp.sum(weights), self.eps)
        return pooled.astype(x.dtype)


class GeMPool(eqx.Module):
    """Generalized mean pooling over a token/frame axis."""

    p: float = eqx.field(static=True)
    axis: int = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    def __init__(self, p: float = 3.0, axis: int = 0, eps: float = 1e-6):
        self.p = p
        self.axis = axis
        self.eps = eps

    def __call__(self, x: jax.Array, **kwargs) -> jax.Array:
        del kwargs
        x = jnp.clip(x, min=self.eps)
        return jnp.mean(x**self.p, axis=self.axis) ** (1.0 / self.p)


class LastTokenPool(eqx.Module):
    """Return the last token, or the last valid token under ``mask``."""

    def __call__(self, x: jax.Array, *, mask: jax.Array | None = None) -> jax.Array:
        if mask is None:
            return x[-1]
        positions = jnp.arange(mask.shape[0], dtype=jnp.int32)
        index = jnp.max(jnp.where(mask.astype(bool), positions, 0))
        return x[index]


class GlobalAveragePool(eqx.Module):
    """Mean-pool all non-channel axes of dense channel-first features."""

    def __call__(self, x: jax.Array, **kwargs) -> jax.Array:
        del kwargs
        if x.ndim <= 1:
            return x
        if x.ndim == 2:
            return jnp.mean(x, axis=0)
        return jnp.mean(x, axis=tuple(range(1, x.ndim)))


def pool_features(
    features: jax.Array | dict,
    pool: PoolName | eqx.Module | None = "auto",
    **kwargs,
) -> jax.Array | dict:
    """Apply a pooling policy to feature arrays or return dictionaries unchanged."""

    pool_kwargs = dict(kwargs)
    pool_key = pool_kwargs.pop("key", None)
    if pool is None or pool == "none":
        return features
    if isinstance(features, dict):
        if isinstance(pool, _NativeReadoutPool):
            return pool(features)
        return _pool_feature_dict(features, pool, key=pool_key, **pool_kwargs)
    if isinstance(pool, eqx.Module):
        return _call_pool(pool, features, **pool_kwargs)
    if pool == "attention":
        if pool_key is None:
            raise ValueError("pool='attention' requires a PRNG key.")
        attention_pool = AttentionPool(features.shape[-1], key=pool_key)
        return attention_pool(
            features,
            **pool_kwargs,
        )
    return _call_pool(_pool_module(pool, features), features, **pool_kwargs)


def _call_pool(pool: eqx.Module, features: jax.Array, **kwargs: object) -> jax.Array:
    if not callable(pool):
        raise TypeError(f"{type(pool).__name__} is not callable.")
    return cast(Callable[..., jax.Array], pool)(features, **kwargs)


def _pool_feature_dict(
    features: dict,
    pool: PoolName | eqx.Module,
    **kwargs,
) -> jax.Array | dict:
    if (
        pool == "auto"
        and features.get("x_norm_cls_token") is not None
        and features.get("x_norm_dist_token") is not None
    ):
        return 0.5 * (features["x_norm_cls_token"] + features["x_norm_dist_token"])
    if pool in {"auto", "cls"} and features.get("x_norm_cls_token") is not None:
        return features["x_norm_cls_token"]
    if pool == "cls_patch_mean" and (
        "x_norm_cls_token" in features or "x_norm_patchtokens" in features
    ):
        cls_token = features.get("x_norm_cls_token")
        if cls_token is None or "x_norm_patchtokens" not in features:
            raise ValueError(
                "pool='cls_patch_mean' requires CLS and patch-token features."
            )
        return jnp.concatenate(
            [cls_token, jnp.mean(features["x_norm_patchtokens"], axis=0)],
            axis=0,
        )
    if pool == "mean_patch" and "x_norm_patchtokens" in features:
        return jnp.mean(features["x_norm_patchtokens"], axis=0)
    if pool == "mean_frame" and "x_norm_patchtokens" in features:
        return jnp.mean(features["x_norm_patchtokens"], axis=0)
    if pool == "auto" and "pooler_output" in features:
        return features["pooler_output"]
    if pool == "auto" and "last_hidden_state" in features:
        return pool_features(features["last_hidden_state"], "mean_token", **kwargs)
    tokens = _normalized_token_sequence(features)
    if tokens is not None:
        _check_suffix_tokens(getattr(pool, "num_suffix_tokens", None), features)
        return pool_features(tokens, pool, **kwargs)
    if "x_prenorm" in features:
        return pool_features(features["x_prenorm"], pool, **kwargs)
    return features


def _normalized_token_sequence(features: dict) -> jax.Array | None:
    # Pool modules and the remaining names read the same post-norm tokens as
    # the named readouts above.
    if features.get("x_norm_patchtokens") is None:
        return None
    return _model_order_tokens(features)


def _model_order_tokens(features: dict) -> jax.Array:
    """Rebuild a feature dict's post-norm tokens in the model's order.

    The order is class and distillation tokens, registers, patches, then the
    tokens after the patches. A dict that publishes ``x_norm_suffix_tokens``
    (Meristax ViT) declares which registers come last, since its entries have
    the same shapes in either order; others have their registers first.
    """

    suffix_tokens = features.get("x_norm_suffix_tokens")
    num_suffix = _num_suffix_tokens(features)
    reg_tokens = features.get("x_norm_reg_tokens")
    prefix_registers = (
        [] if reg_tokens is None else [reg_tokens[: reg_tokens.shape[0] - num_suffix]]
    )
    suffix = [] if suffix_tokens is None else [suffix_tokens]
    return jnp.concatenate(
        [
            *_class_tokens(features),
            *prefix_registers,
            features["x_norm_patchtokens"],
            *suffix,
        ],
        axis=0,
    )


def _num_suffix_tokens(features: dict) -> int:
    suffix_tokens = features.get("x_norm_suffix_tokens")
    return 0 if suffix_tokens is None else int(suffix_tokens.shape[0])


def _check_suffix_tokens(expected: int | None, features: dict) -> None:
    # A pool module or model that declares the tokens after the patches slices
    # them off the rebuilt sequence, so it must agree with the dict.
    actual = _num_suffix_tokens(features)
    if expected is not None and expected != actual:
        raise ValueError(
            f"Expected {expected} tokens after the patches, but the feature "
            f"dict has {actual}."
        )


def _class_tokens(features: dict) -> list[jax.Array]:
    return [
        features[name][None]
        for name in ("x_norm_cls_token", "x_norm_dist_token")
        if features.get(name) is not None
    ]


def _pool_module(pool: PoolName, features: jax.Array) -> eqx.Module:
    if pool == "auto":
        if features.ndim <= 1:
            return IdentityPool()
        return CLSPool()
    if pool == "cls":
        return CLSPool()
    if pool == "cls_patch_mean":
        return CLSPatchMeanPool()
    if pool == "global_avg":
        return GlobalAveragePool()
    if pool == "mean_token":
        return MeanTokenPool()
    if pool == "mean_patch":
        return MeanPatchPool()
    if pool == "mean_frame":
        return MeanFramePool()
    if pool == "gem":
        return GeMPool()
    if pool == "last_token":
        return LastTokenPool()
    raise ValueError(f"Unsupported pool policy {pool!r}.")


class IdentityPool(eqx.Module):
    """Return features unchanged."""

    def __call__(self, x: jax.Array, **kwargs) -> jax.Array:
        del kwargs
        return x


__all__ = (
    "AttentionPool",
    "CLSPatchMeanPool",
    "CLSPool",
    "GeMPool",
    "GlobalAveragePool",
    "IdentityPool",
    "LastTokenPool",
    "MeanFramePool",
    "MeanPatchPool",
    "MeanTokenPool",
    "PoolName",
    "pool_features",
)
