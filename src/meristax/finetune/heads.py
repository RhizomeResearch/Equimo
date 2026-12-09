"""Task heads for Meristax fine-tuning."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from meristax.core._prng import split_optional_key
from meristax.core.ops import softmax

from ._typing import ActivationName
from .peft import _common


class IdentityHead(eqx.Module):
    """Head that returns inputs unchanged."""

    def __call__(self, x: jax.Array, **kwargs) -> jax.Array:
        del kwargs
        return x


class LinearHead(eqx.Module):
    """Linear task head with Meristax's fine-tuning defaults.

    ``weight_init`` takes ``"trunc_normal_0.02"`` (timm's head init, the
    default), ``"normal_0.01"`` (DINOv2/v3 linear evaluation) or ``"zeros"``;
    the bias is filled with ``bias_init``.
    """

    linear: eqx.nn.Linear

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        key: jax.Array,
        bias: bool = True,
        weight_init: str = "trunc_normal_0.02",
        bias_init: float = 0.0,
    ):
        self.linear = eqx.nn.Linear(
            in_features,
            out_features,
            use_bias=bias,
            key=key,
        )
        self.linear = _init_linear(
            self.linear,
            key,
            weight_init=weight_init,
            bias_init=bias_init,
        )

    @property
    def _needs_key(self) -> bool:
        # Hosts then forward their key and mode (meristax.core.layers._apply).
        return _common.needs_key(self.linear)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = True,
    ) -> jax.Array:
        return _common.apply_last_axis(self.linear, x, key=key, inference=inference)


class LayerNormReadoutHead(eqx.Module):
    """LayerNorm followed by a task head."""

    norm: eqx.nn.LayerNorm
    head: eqx.Module

    def __init__(self, in_features: int, head: eqx.Module):
        self.norm = eqx.nn.LayerNorm(in_features)
        self.head = head

    @property
    def _needs_key(self) -> bool:
        # Hosts then forward their key and mode (meristax.core.layers._apply).
        return _common.needs_key(self.norm, self.head)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = True,
    ) -> jax.Array:
        norm_key = None
        if _common.needs_key(self.norm):
            # The head numbers its call sites from 0 too, so a shared key
            # would hand the norm and the head's first layer the same draw.
            norm_key, key = split_optional_key(key, 2, inference=inference)
        x = _common.apply_last_axis(self.norm, x, key=norm_key, inference=inference)
        return _call_head(self.head, x, key=key, inference=inference)


class MultiLabelHead(eqx.Module):
    """Linear multi-label head that returns raw logits."""

    head: LinearHead

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        key: jax.Array,
        bias: bool = True,
        bias_prior: float | None = None,
    ):
        bias_init = 0.0 if bias_prior is None else _logit(bias_prior)
        self.head = LinearHead(
            in_features,
            out_features,
            key=key,
            bias=bias,
            bias_init=bias_init,
        )

    @property
    def _needs_key(self) -> bool:
        # Hosts then forward their key and mode (meristax.core.layers._apply).
        return _common.needs_key(self.head)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = True,
    ) -> jax.Array:
        return self.head(x, key=key, inference=inference)


class MLPHead(eqx.Module):
    """Small MLP task head."""

    layers: tuple[eqx.nn.Linear, ...]
    activation: ActivationName = eqx.field(static=True)
    dropout: float = eqx.field(static=True)

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        key: jax.Array,
        hidden_dim: int | None = None,
        num_layers: int = 2,
        activation: ActivationName = "gelu",
        dropout: float = 0.0,
        bias: bool = True,
    ):
        if num_layers < 1:
            raise ValueError("MLPHead requires num_layers >= 1.")

        hidden_dim = in_features if hidden_dim is None else hidden_dim
        keys = jr.split(key, num_layers)
        dims = [in_features]
        if num_layers > 1:
            dims.extend([hidden_dim] * (num_layers - 1))
        dims.append(out_features)

        self.layers = tuple(
            _init_linear(
                eqx.nn.Linear(dims[i], dims[i + 1], use_bias=bias, key=keys[i]),
                keys[i],
            )
            for i in range(num_layers)
        )
        self.activation = activation
        self.dropout = dropout

    @property
    def _needs_key(self) -> bool:
        # Hosts then forward their key and mode (meristax.core.layers._apply).
        return self.dropout > 0.0 or _common.needs_key(*self.layers)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = True,
    ) -> jax.Array:
        dropout_keys = split_optional_key(
            key, max(len(self.layers) - 1, 1), inference=inference
        )
        for index, layer in enumerate(self.layers):
            x = _common.apply_last_axis(
                layer, x, key=key, inference=inference, site=index
            )
            if index == len(self.layers) - 1:
                continue
            x = _common.activation(self.activation)(x)
            if self.dropout > 0.0 and not inference:
                x = _common.dropout(
                    x, self.dropout, dropout_keys[index], name="MLPHead"
                )
        return x


class AttentionPoolingClassifierHead(eqx.Module):
    """FINO-style attention-pooling classifier head.

    The head consumes one example's token matrix ``[tokens, in_features]`` and
    returns raw logits ``[out_features]``. It projects tokens to ``embed_dim``,
    layer-normalizes them, pools them with one learned multi-head query over
    K/V-projected tokens, and applies a final linear classifier.
    """

    input_proj: eqx.nn.Linear
    norm: eqx.nn.LayerNorm
    query_token: jax.Array
    kv: eqx.nn.Linear
    classifier: eqx.nn.Linear

    embed_dim: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    dropout: float = eqx.field(static=True)

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        key: jax.Array,
        embed_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.0,
        bias: bool = True,
    ):
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}."
            )

        key_proj, key_query, key_kv, key_classifier = jr.split(key, 4)
        self.input_proj = _init_linear(
            eqx.nn.Linear(in_features, embed_dim, use_bias=bias, key=key_proj),
            key_proj,
            weight_init="trunc_normal_0.02",
            bias_init=0.0,
        )
        self.norm = eqx.nn.LayerNorm(embed_dim)
        self.query_token = _trunc_normal_002(key_query, (embed_dim,), jnp.float32)
        self.kv = _init_linear(
            eqx.nn.Linear(embed_dim, 2 * embed_dim, use_bias=bias, key=key_kv),
            key_kv,
            weight_init="trunc_normal_0.02",
            bias_init=0.0,
        )
        self.classifier = _init_linear(
            eqx.nn.Linear(
                embed_dim,
                out_features,
                use_bias=bias,
                key=key_classifier,
            ),
            key_classifier,
            weight_init="trunc_normal_0.02",
            bias_init=0.0,
        )

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = float(dropout)

    @property
    def _needs_key(self) -> bool:
        # Hosts then forward their key and mode (meristax.core.layers._apply).
        return self.dropout > 0.0 or _common.needs_key(
            self.input_proj, self.norm, self.kv, self.classifier
        )

    def __call__(
        self,
        tokens: jax.Array,
        *,
        mask: jax.Array | None = None,
        key: jax.Array | None = None,
        inference: bool | None = True,
    ) -> jax.Array:
        if tokens.ndim != 2:
            raise ValueError(
                "AttentionPoolingClassifierHead expects tokens shaped "
                f"[tokens, features], got {tokens.shape}."
            )

        n_tokens = tokens.shape[0]
        z = _common.apply_last_axis(
            self.input_proj, tokens, key=key, inference=inference
        )
        z = _common.apply_last_axis(self.norm, z, key=key, inference=inference, site=1)

        q = self.query_token.reshape(self.num_heads, self.head_dim).astype(z.dtype)
        kv = _common.apply_last_axis(self.kv, z, key=key, inference=inference, site=2)
        kv = kv.reshape(n_tokens, 2, self.num_heads, self.head_dim)
        k = jnp.transpose(kv[:, 0, :, :], (1, 0, 2))
        v = jnp.transpose(kv[:, 1, :, :], (1, 0, 2))

        attn_logits = jnp.einsum("hd,hnd->hn", q, k)
        attn_logits = attn_logits.astype(
            jnp.promote_types(attn_logits.dtype, jnp.float32)
        )
        valid = None
        if mask is not None:
            if mask.shape != (n_tokens,):
                raise ValueError(
                    f"mask must have shape {(n_tokens,)}, got {mask.shape}."
                )
            valid = mask.astype(bool)[None, :]

        attn = softmax(
            attn_logits / jnp.sqrt(self.head_dim), axis=-1, where=valid
        ).astype(v.dtype)
        pooled = jnp.einsum("hn,hnd->hd", attn, v).reshape(self.embed_dim)

        if self.dropout > 0.0 and not inference:
            pooled = _common.dropout(
                pooled, self.dropout, key, name="AttentionPoolingClassifierHead"
            )

        return _common.apply_last_axis(
            self.classifier, pooled, key=key, inference=inference, site=3
        )


class ProjectionHead(eqx.Module):
    """Projection MLP used by contrastive or embedding tasks."""

    head: MLPHead

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        key: jax.Array,
        hidden_dim: int | None = None,
        num_layers: int = 2,
        activation: ActivationName = "gelu",
        dropout: float = 0.0,
    ):
        self.head = MLPHead(
            in_features,
            out_features,
            key=key,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            activation=activation,
            dropout=dropout,
        )

    @property
    def _needs_key(self) -> bool:
        # Hosts then forward their key and mode (meristax.core.layers._apply).
        return _common.needs_key(self.head)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = True,
    ) -> jax.Array:
        return self.head(x, key=key, inference=inference)


class ContrastiveProjectionHead(eqx.Module):
    """Projection head with optional L2 normalization."""

    projection: ProjectionHead
    l2_normalize: bool = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        key: jax.Array,
        hidden_dim: int | None = None,
        num_layers: int = 2,
        activation: ActivationName = "gelu",
        dropout: float = 0.0,
        l2_normalize: bool = True,
        eps: float = 1e-12,
    ):
        self.projection = ProjectionHead(
            in_features,
            out_features,
            key=key,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            activation=activation,
            dropout=dropout,
        )
        self.l2_normalize = l2_normalize
        self.eps = eps

    @property
    def _needs_key(self) -> bool:
        # Hosts then forward their key and mode (meristax.core.layers._apply).
        return _common.needs_key(self.projection)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = True,
    ) -> jax.Array:
        x = self.projection(x, key=key, inference=inference)
        if not self.l2_normalize:
            return x
        norm = jnp.linalg.norm(x, axis=-1, keepdims=True)
        return x / jnp.maximum(norm, self.eps)


class CTCHead(eqx.Module):
    """Frame-level CTC head that returns raw logits."""

    head: LinearHead
    blank_id: int = eqx.field(static=True)

    def __init__(
        self,
        in_features: int,
        vocab_size: int,
        *,
        key: jax.Array,
        blank_id: int = 0,
        bias: bool = True,
    ):
        self.head = LinearHead(in_features, vocab_size, key=key, bias=bias)
        self.blank_id = blank_id

    @property
    def _needs_key(self) -> bool:
        # Hosts then forward their key and mode (meristax.core.layers._apply).
        return _common.needs_key(self.head)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = True,
    ) -> jax.Array:
        return self.head(x, key=key, inference=inference)


class DenseFeatureAdapter(eqx.Module):
    """Project dense or token features along the last axis."""

    projection: eqx.nn.Linear
    activation: ActivationName = eqx.field(static=True)
    dropout: float = eqx.field(static=True)

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        key: jax.Array,
        activation: ActivationName = "identity",
        dropout: float = 0.0,
        bias: bool = True,
        weight_init: str = "trunc_normal_0.02",
        bias_init: float = 0.0,
    ):
        self.projection = _init_linear(
            eqx.nn.Linear(
                in_features,
                out_features,
                use_bias=bias,
                key=key,
            ),
            key,
            weight_init=weight_init,
            bias_init=bias_init,
        )
        self.activation = activation
        self.dropout = dropout

    @property
    def _needs_key(self) -> bool:
        # Hosts then forward their key and mode (meristax.core.layers._apply).
        return self.dropout > 0.0 or _common.needs_key(self.projection)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = True,
    ) -> jax.Array:
        y = _common.apply_last_axis(self.projection, x, key=key, inference=inference)
        y = _common.activation(self.activation)(y)
        if self.dropout > 0.0 and not inference:
            y = _common.dropout(y, self.dropout, key, name="DenseFeatureAdapter")
        return y


def _trunc_normal_002(key: jax.Array, shape: tuple[int, ...], dtype) -> jax.Array:
    # These heads follow timm's linear init (init_weights_vit_timm,
    # pytorch-image-models v1.0.26 vision_transformer.py lines 1305-1316), not
    # DINOv2/v3 linear evaluation, which draws normal(std=0.01). timm's
    # trunc_normal_(std=0.02) truncates at the absolute bounds -2 and 2
    # (layers/weight_init.py line 54): 100 standard deviations, beyond any
    # float32 normal draw, so a plain normal is the same distribution.
    # Truncating at two standard deviations would shrink the std to 0.88 * 0.02.
    return jnp.asarray(0.02, dtype=dtype) * jr.normal(key, shape, dtype)


def _init_linear(
    linear: eqx.nn.Linear,
    key: jax.Array,
    *,
    weight_init: str = "trunc_normal_0.02",
    bias_init: float = 0.0,
) -> eqx.nn.Linear:
    if weight_init == "trunc_normal_0.02":
        weight = _trunc_normal_002(key, linear.weight.shape, linear.weight.dtype)
    elif weight_init == "normal_0.01":
        # DINOv2/v3 linear evaluation (facebookresearch/dinov2 @ 7764ea0
        # dinov2/eval/linear.py:195-197, facebookresearch/dinov3 @ 6876159
        # dinov3/eval/linear.py:173-174).
        weight = jnp.asarray(0.01, linear.weight.dtype) * jr.normal(
            key, linear.weight.shape, linear.weight.dtype
        )
    elif weight_init == "zeros":
        weight = jnp.zeros_like(linear.weight)
    else:
        raise ValueError(
            f"Unsupported weight_init {weight_init!r}; expected trunc_normal_0.02, "
            "normal_0.01 or zeros."
        )

    linear = eqx.tree_at(lambda m: m.weight, linear, weight)
    if linear.bias is not None:
        bias = jnp.full_like(linear.bias, bias_init)
        linear = eqx.tree_at(lambda m: m.bias, linear, bias)
    return linear


def _call_head(
    head: eqx.Module, x: jax.Array, *, key: jax.Array | None, inference: bool | None
) -> jax.Array:
    if not callable(head):
        raise TypeError(f"{type(head).__name__} is not callable.")
    callable_head = cast(Callable[..., jax.Array], head)
    # Hand on inference=None too: the heads read it as training mode, while
    # their own default is inference.
    return _common.call_with_mode(
        callable_head, x, key=key, inference=inference, keep_none=True
    )


def _logit(p: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError("bias_prior must be in the open interval (0, 1).")
    return math.log(p / (1.0 - p))


__all__ = (
    "AttentionPoolingClassifierHead",
    "CTCHead",
    "ContrastiveProjectionHead",
    "DenseFeatureAdapter",
    "IdentityHead",
    "LayerNormReadoutHead",
    "LinearHead",
    "MLPHead",
    "MultiLabelHead",
    "ProjectionHead",
)
