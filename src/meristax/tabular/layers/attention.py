from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core.layers._apply import _apply_linear
from meristax.core.layers._registry import ClassDecorator
from meristax.core.layers.attention import (
    AttentionImplementation,
    _check_implementation,
    _fused_attention,
)
from meristax.core.layers.rotary import apply_rotary, make_1d_rotary_factors
from meristax.core.layers.weight_init import xavier_uniform

from .mlp import Mlp, _call_mlp
from .registry import _register_family, _resolve_from_registry

_ATTN_REGISTRY: dict[str, type[eqx.Module]] = {}


def _apply_rope(rope: eqx.Module, x: jax.Array) -> jax.Array:
    if isinstance(rope, eqx.nn.RotaryPositionalEmbedding):
        factors = make_1d_rotary_factors(
            x.shape[-2],
            rope.embedding_size,
            theta=rope.theta,
            layout="split_half",
            dtype=rope.dtype,
        )
        return apply_rotary(x, factors)
    return jax.vmap(rope)(x)


def register_attn(
    name: str | None = None,
    force: bool = False,
) -> ClassDecorator:
    """Register a tabular attention layer class."""

    return _register_family(_ATTN_REGISTRY, name, force)


def get_attn(module: str | type[eqx.Module]) -> type[eqx.Module]:
    """Resolve a tabular attention layer class."""
    return _resolve_from_registry(module, _ATTN_REGISTRY, "tabular attention")


def _projections(
    dim: int, inner_dim: int, key: PRNGKeyArray
) -> tuple[eqx.nn.Linear, eqx.nn.Linear, eqx.nn.Linear, eqx.nn.Linear]:
    """Return bias-free q, k, v and out projections initialized as TabPFN v3.

    TabPFN v3 draws q, k and v from ``xavier_uniform`` and zeroes the
    out-projection, so every attention residual branch starts as the identity
    (tabpfn 10.3.0, ``architectures/tabpfn_v3.py`` lines 855-858, 904-907,
    964-965 and 975-976).
    """
    key_q, key_k, key_v, key_out = jr.split(key, 4)
    q_proj, k_proj, v_proj = (
        eqx.tree_at(
            lambda linear: linear.weight,
            eqx.nn.Linear(dim, inner_dim, use_bias=False, key=subkey),
            xavier_uniform(subkey, (inner_dim, dim)),
        )
        for subkey in (key_q, key_k, key_v)
    )
    proj = eqx.tree_at(
        lambda linear: linear.weight,
        eqx.nn.Linear(inner_dim, dim, use_bias=False, key=key_out),
        replace_fn=jnp.zeros_like,
    )
    return q_proj, k_proj, v_proj, proj


def _to_heads(
    proj: eqx.nn.Linear,
    x: Float[Array, "seqlen dim"],
    num_heads: int,
    head_dim: int,
    *,
    key: PRNGKeyArray | None = None,
    inference: bool | None = None,
    site: int = 0,
) -> Float[Array, "heads seqlen head_dim"]:
    out = _apply_linear(proj, x, key=key, inference=inference, site=site)
    return out.reshape(x.shape[0], num_heads, head_dim).transpose(1, 0, 2)


def _scaled_dot_product_attention(
    q: Float[Array, "heads q_len head_dim"],
    k: Float[Array, "kv_heads kv_len head_dim"],
    v: Float[Array, "kv_heads kv_len head_dim"],
    head_dim: int,
    scaling: eqx.Module | None = None,
    n: Array | int | None = None,
    implementation: AttentionImplementation = "xla",
) -> Float[Array, "heads q_len head_dim"]:
    if scaling is not None:
        q = scaling(q, n)
    if implementation == "cudnn":
        return _fused_attention(q, k, v)
    if k.shape[0] != q.shape[0]:
        k = jnp.repeat(k, q.shape[0] // k.shape[0], axis=0)
        v = jnp.repeat(v, q.shape[0] // v.shape[0], axis=0)
    scores = jnp.einsum(
        "hqd,hkd->hqk",
        q,
        k,
        preferred_element_type=jnp.promote_types(jnp.result_type(q, k), jnp.float32),
    )
    attn = jax.nn.softmax(scores / jnp.sqrt(head_dim), axis=-1).astype(v.dtype)
    return jnp.einsum("hqk,hkd->hqd", attn, v)


@register_attn()
class SoftmaxScaling(eqx.Module):
    """Input-dependent query scaling for tabular attention."""

    base_mlp: Mlp
    query_mlp: Mlp
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        hidden_dim: int = 64,
        *,
        key: PRNGKeyArray,
        act_layer: str | Callable = "exactgelu",
    ) -> None:
        key_base, key_query = jr.split(key, 2)
        self.base_mlp = Mlp(
            in_dim=1,
            hidden_dim=hidden_dim,
            out_dim=num_heads * head_dim,
            act_layer=act_layer,
            dropout_rate=0.0,
            norm_layer=None,
            key=key_base,
        )
        query_mlp = Mlp(
            in_dim=head_dim,
            hidden_dim=hidden_dim,
            out_dim=head_dim,
            act_layer=act_layer,
            dropout_rate=0.0,
            norm_layer=None,
            key=key_query,
        )
        # A zero output layer starts the query modulation at 1 + tanh(0) = 1, as
        # TabPFN v3's SoftmaxScalingMLP (tabpfn_v3.py lines 776-778).
        self.query_mlp = eqx.tree_at(
            lambda mlp: (mlp.fc2.weight, mlp.fc2.bias),
            query_mlp,
            replace_fn=jnp.zeros_like,
        )
        self.num_heads = num_heads
        self.head_dim = head_dim

    def __call__(
        self,
        q: Float[Array, "heads seqlen head_dim"],
        n: Array | int,
    ) -> Float[Array, "heads seqlen head_dim"]:
        logn = jnp.log(jnp.maximum(jnp.asarray(n, q.dtype), 1.0)).reshape(1)
        base = _call_mlp(self.base_mlp, logn, inference=True).reshape(
            self.num_heads, 1, self.head_dim
        )
        modulation = 1 + jnp.tanh(_call_mlp(self.query_mlp, q, inference=True))
        return q * base * modulation


@register_attn()
class Attention(eqx.Module):
    """Bias-free multi-head attention for tabular token sequences."""

    dim: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    implementation: AttentionImplementation = eqx.field(static=True)

    q_proj: eqx.nn.Linear
    k_proj: eqx.nn.Linear
    v_proj: eqx.nn.Linear
    proj: eqx.nn.Linear

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        key: PRNGKeyArray,
        head_dim: int | None = None,
        implementation: AttentionImplementation = "xla",
    ) -> None:
        self.head_dim = head_dim if head_dim is not None else dim // num_heads
        self.dim = dim
        if self.head_dim * num_heads != dim:
            raise ValueError("dim must be divisible by num_heads.")
        _check_implementation(implementation)
        inner_dim = num_heads * self.head_dim
        self.q_proj, self.k_proj, self.v_proj, self.proj = _projections(
            dim, inner_dim, key
        )
        self.num_heads = num_heads
        self.implementation = implementation

    def cross(
        self,
        q_tokens: Float[Array, "q_len dim"],
        kv_tokens: Float[Array, "kv_len dim"],
        rope: eqx.Module | None = None,
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "q_len dim"]:
        q = _to_heads(
            self.q_proj,
            q_tokens,
            self.num_heads,
            self.head_dim,
            key=key,
            inference=inference,
            site=0,
        )
        k = _to_heads(
            self.k_proj,
            kv_tokens,
            self.num_heads,
            self.head_dim,
            key=key,
            inference=inference,
            site=1,
        )
        v = _to_heads(
            self.v_proj,
            kv_tokens,
            self.num_heads,
            self.head_dim,
            key=key,
            inference=inference,
            site=2,
        )
        if rope is not None:
            q = _apply_rope(rope, q)
            k = _apply_rope(rope, k)
        out = _scaled_dot_product_attention(
            q, k, v, self.head_dim, implementation=self.implementation
        )
        out = out.transpose(1, 0, 2).reshape(q_tokens.shape[0], -1)
        return _apply_linear(self.proj, out, key=key, inference=inference, site=3)

    def __call__(
        self,
        x: Float[Array, "seqlen dim"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        rope: eqx.Module | None = None,
    ) -> Float[Array, "seqlen dim"]:
        return self.cross(x, x, rope, key=key, inference=inference)


@register_attn()
class CrossAttention(eqx.Module):
    """Cross-attention with optional query scaling."""

    dim: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    implementation: AttentionImplementation = eqx.field(static=True)

    q_proj: eqx.nn.Linear
    k_proj: eqx.nn.Linear
    v_proj: eqx.nn.Linear
    proj: eqx.nn.Linear
    softmax_scaling: SoftmaxScaling | None

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        key: PRNGKeyArray,
        softmax_scaling: SoftmaxScaling | None = None,
        head_dim: int | None = None,
        implementation: AttentionImplementation = "xla",
    ) -> None:
        self.head_dim = head_dim if head_dim is not None else dim // num_heads
        self.dim = dim
        if self.head_dim * num_heads != dim:
            raise ValueError("dim must be divisible by num_heads.")
        _check_implementation(implementation)
        inner_dim = num_heads * self.head_dim
        self.q_proj, self.k_proj, self.v_proj, self.proj = _projections(
            dim, inner_dim, key
        )
        self.softmax_scaling = softmax_scaling
        self.num_heads = num_heads
        self.implementation = implementation

    def __call__(
        self,
        q_tokens: Float[Array, "q_len dim"],
        kv_tokens: Float[Array, "kv_len dim"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "q_len dim"]:
        q = _to_heads(
            self.q_proj,
            q_tokens,
            self.num_heads,
            self.head_dim,
            key=key,
            inference=inference,
            site=0,
        )
        k = _to_heads(
            self.k_proj,
            kv_tokens,
            self.num_heads,
            self.head_dim,
            key=key,
            inference=inference,
            site=1,
        )
        v = _to_heads(
            self.v_proj,
            kv_tokens,
            self.num_heads,
            self.head_dim,
            key=key,
            inference=inference,
            site=2,
        )
        out = _scaled_dot_product_attention(
            q,
            k,
            v,
            self.head_dim,
            self.softmax_scaling,
            kv_tokens.shape[0],
            self.implementation,
        )
        out = out.transpose(1, 0, 2).reshape(q_tokens.shape[0], -1)
        return _apply_linear(self.proj, out, key=key, inference=inference, site=3)


@register_attn()
class InContextAttention(eqx.Module):
    """Self-attention whose keys/values are restricted to training rows."""

    dim: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    num_kv_heads_test: int | None = eqx.field(static=True)
    implementation: AttentionImplementation = eqx.field(static=True)

    q_proj: eqx.nn.Linear
    k_proj: eqx.nn.Linear
    v_proj: eqx.nn.Linear
    proj: eqx.nn.Linear
    softmax_scaling: SoftmaxScaling | None

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        key: PRNGKeyArray,
        softmax_scaling: SoftmaxScaling | None = None,
        num_kv_heads_test: int | None = None,
        head_dim: int | None = None,
        implementation: AttentionImplementation = "xla",
    ) -> None:
        self.head_dim = head_dim if head_dim is not None else dim // num_heads
        self.dim = dim
        if self.head_dim * num_heads != dim:
            raise ValueError("dim must be divisible by num_heads.")
        _check_implementation(implementation)
        inner_dim = num_heads * self.head_dim
        self.q_proj, self.k_proj, self.v_proj, self.proj = _projections(
            dim, inner_dim, key
        )
        self.softmax_scaling = softmax_scaling
        self.num_heads = num_heads
        self.num_kv_heads_test = num_kv_heads_test
        self.implementation = implementation

    def __call__(
        self,
        x: Float[Array, "rows dim"],
        n_train: int,
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "rows dim"]:
        q = _to_heads(
            self.q_proj,
            x,
            self.num_heads,
            self.head_dim,
            key=key,
            inference=inference,
            site=0,
        )
        k = _to_heads(
            self.k_proj,
            x[:n_train],
            self.num_heads,
            self.head_dim,
            key=key,
            inference=inference,
            site=1,
        )
        v = _to_heads(
            self.v_proj,
            x[:n_train],
            self.num_heads,
            self.head_dim,
            key=key,
            inference=inference,
            site=2,
        )

        if self.num_kv_heads_test is None:
            out = _scaled_dot_product_attention(
                q,
                k,
                v,
                self.head_dim,
                self.softmax_scaling,
                n_train,
                self.implementation,
            )
        else:
            kv_heads = self.num_kv_heads_test
            out_train = _scaled_dot_product_attention(
                q[:, :n_train],
                k,
                v,
                self.head_dim,
                self.softmax_scaling,
                n_train,
                self.implementation,
            )
            out_test = _scaled_dot_product_attention(
                q[:, n_train:],
                k[:kv_heads],
                v[:kv_heads],
                self.head_dim,
                self.softmax_scaling,
                n_train,
                self.implementation,
            )
            out = jnp.concatenate([out_train, out_test], axis=1)

        out = out.transpose(1, 0, 2).reshape(x.shape[0], -1)
        return _apply_linear(self.proj, out, key=key, inference=inference, site=3)
