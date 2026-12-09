import math
import statistics
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array, ArrayLike, Float, Int, PRNGKeyArray

from meristax.core.layers._apply import _apply_linear
from meristax.core.layers._registry import ClassDecorator
from meristax.core.layers.activation import get_act
from meristax.core.ops import softmax

from .attention import SoftmaxScaling, _to_heads
from .registry import _register_family, _resolve_from_registry

_DECODER_REGISTRY: dict[str, type[eqx.Module]] = {}
_EMBEDDING_REGISTRY: dict[str, type[eqx.Module]] = {}


def register_decoder(
    name: str | None = None,
    force: bool = False,
) -> ClassDecorator:
    """Register a tabular decoder layer class.

    ``TabPFN`` builds a decoder as ``cls(num_outputs, context_dim, *, key,
    head_dim, num_heads, use_softmax_scaling, scaling_mlp_hidden_dim,
    mlp_ratio, act_layer)``, where ``context_dim`` is ``dim * num_cls_tokens``,
    and calls it as ``decoder(train_embeddings, test_embeddings, targets,
    n_train, *, key, inference)``. It always passes ``key`` (``None`` only when
    the model got none) and ``inference``, so the decoder must accept both and
    forward them to any layer that may be replaced, for instance by a PEFT
    wrapper with dropout.
    """

    return _register_family(_DECODER_REGISTRY, name, force)


def get_decoder(module: str | type[eqx.Module]) -> type[eqx.Module]:
    """Resolve a tabular decoder layer class."""
    return _resolve_from_registry(module, _DECODER_REGISTRY, "tabular decoder")


def register_embedding(
    name: str | None = None,
    force: bool = False,
) -> ClassDecorator:
    """Register a tabular label-embedding layer class.

    ``TabPFN`` builds two label embeddings as ``cls(num_outputs, width, *,
    key)``: one with ``width=dim`` for the column stage and one with
    ``width=dim * num_cls_tokens`` for the context stage. It calls each as
    ``embedding(y, *, key, inference)`` on the training targets. It always
    passes ``key`` (``None`` only when the model got none) and ``inference``,
    so the embedding must accept both and forward them to any layer that may be
    replaced, for instance by a PEFT wrapper with dropout.
    """

    return _register_family(_EMBEDDING_REGISTRY, name, force)


def get_embedding(module: str | type[eqx.Module]) -> type[eqx.Module]:
    """Resolve a tabular embedding layer class."""
    return _resolve_from_registry(module, _EMBEDDING_REGISTRY, "tabular embedding")


@register_embedding()
class LabelEmbedding(eqx.Module):
    """Embedding layer for integer class labels."""

    embedding: eqx.nn.Embedding

    def __init__(self, num_classes: int, dim: int, *, key: PRNGKeyArray) -> None:
        # TabPFN v3's TrainableOrthogonalEmbedding (tabpfn 10.3.0,
        # architectures/tabpfn_v3.py lines 686-716): the first
        # min(num_classes, dim) rows are orthonormal, from the QR factor of a
        # Gaussian (dim, rank) matrix, and any further rows are unit-norm
        # Gaussian directions.
        key_orthogonal, key_extra = jr.split(key)
        rank = min(num_classes, dim)
        q, _ = jnp.linalg.qr(jr.normal(key_orthogonal, (dim, rank)))
        extra = jr.normal(key_extra, (num_classes - rank, dim))
        extra = extra / jnp.maximum(
            jnp.linalg.norm(extra, axis=-1, keepdims=True), 1e-8
        )
        self.embedding = eqx.nn.Embedding(weight=jnp.concatenate([q.T, extra]))

    def __call__(
        self,
        y: Int[Array, " rows"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "rows dim"]:
        """Embed *y*; ``key`` and ``inference`` match :class:`LinearLabelEmbedding`."""
        return jax.vmap(self.embedding)(y)


@register_embedding()
class LinearLabelEmbedding(eqx.Module):
    """Linear embedding layer for scalar regression targets."""

    projection: eqx.nn.Linear

    def __init__(self, num_outputs: int, dim: int, *, key: PRNGKeyArray) -> None:
        del num_outputs
        self.projection = eqx.nn.Linear(1, dim, key=key)

    def __call__(
        self,
        y: Float[Array, " rows"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "rows dim"]:
        return _apply_linear(
            self.projection, jnp.asarray(y).reshape(-1, 1), key=key, inference=inference
        )


@register_decoder()
class AttentionDecoder(eqx.Module):
    """Decode test-row logits by attending to labelled train-row embeddings."""

    q_proj: eqx.nn.Linear
    k_proj: eqx.nn.Linear
    softmax_scaling: SoftmaxScaling | None
    num_classes: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)

    def __init__(
        self,
        num_classes: int,
        dim: int,
        *,
        key: PRNGKeyArray,
        head_dim: int = 64,
        num_heads: int = 6,
        use_softmax_scaling: bool = True,
        scaling_mlp_hidden_dim: int = 64,
        **kwargs,
    ) -> None:
        del kwargs
        key_q, key_k, key_scaling = jr.split(key, 3)
        inner_dim = head_dim * num_heads
        self.q_proj = eqx.nn.Linear(dim, inner_dim, key=key_q)
        self.k_proj = eqx.nn.Linear(dim, inner_dim, key=key_k)
        self.softmax_scaling = (
            SoftmaxScaling(
                num_heads,
                head_dim,
                scaling_mlp_hidden_dim,
                key=key_scaling,
            )
            if use_softmax_scaling
            else None
        )
        self.num_classes = num_classes
        self.num_heads = num_heads
        self.head_dim = head_dim

    def __call__(
        self,
        train_embeddings: Float[Array, "train dim"],
        test_embeddings: Float[Array, "test dim"],
        targets: Int[Array, " train"],
        n_train: int,
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "test classes"]:
        q = _to_heads(
            self.q_proj,
            test_embeddings,
            self.num_heads,
            self.head_dim,
            key=key,
            inference=inference,
            site=0,
        )
        k = _to_heads(
            self.k_proj,
            train_embeddings,
            self.num_heads,
            self.head_dim,
            key=key,
            inference=inference,
            site=1,
        )
        if self.softmax_scaling is not None:
            q = self.softmax_scaling(q, n_train)

        one_hot = jax.nn.one_hot(targets, self.num_classes, dtype=q.dtype)
        scores = jnp.einsum(
            "hmd,hnd->hmn",
            q,
            k,
            preferred_element_type=jnp.promote_types(
                jnp.result_type(q, k), jnp.float32
            ),
        )
        attn = softmax(scores / jnp.sqrt(self.head_dim), axis=-1).astype(q.dtype)
        probs = jnp.einsum("hmn,nc->hmc", attn, one_hot).mean(0)
        return jnp.log(jnp.clip(probs, min=1e-5) + 3e-5)


@register_decoder()
class RegressionDecoder(eqx.Module):
    """Decode test-row regression bucket logits from test embeddings."""

    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    act_layer: Callable = eqx.field(static=True)

    def __init__(
        self,
        num_outputs: int,
        dim: int,
        *,
        key: PRNGKeyArray,
        mlp_ratio: float = 2.0,
        act_layer: str | Callable = "exactgelu",
        **kwargs,
    ) -> None:
        del kwargs
        key_fc1, key_fc2 = jr.split(key, 2)
        self.fc1 = eqx.nn.Linear(dim, int(dim * mlp_ratio), key=key_fc1)
        self.fc2 = eqx.nn.Linear(int(dim * mlp_ratio), num_outputs, key=key_fc2)
        self.act_layer = get_act(act_layer)

    def __call__(
        self,
        train_embeddings: Float[Array, "train dim"],
        test_embeddings: Float[Array, "test dim"],
        targets: Array,
        n_train: int,
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "test outputs"]:
        del train_embeddings, targets, n_train
        mode = {"key": key, "inference": inference}
        hidden = self.act_layer(
            _apply_linear(self.fc1, test_embeddings, site=0, **mode)
        )
        return _apply_linear(self.fc2, hidden, site=1, **mode)


# Upstream TabPFN-3 does not learn its regression borders: it rebuilds them from
# these points, derived from the TabPFN v2.5 regressor's 5000 buckets
# (tabpfn/architectures/tabpfn_v3.py:_spline_based_regression_borders).
_BORDER_REFERENCE_POINTS = (
    (0, -128.0),
    (5, -16.9),
    (20, -13.0),
    (100, -9.9),
    (200, -8.47),
    (500, -6.48),
    (1000, -4.40),
)
_REFERENCE_NUM_BUCKETS = 5000
# A half-normal with scale s puts half its mass below s * Phi^-1(0.75).
_HALF_NORMAL_MEDIAN = statistics.NormalDist().inv_cdf(0.75)


def regression_borders(num_buckets: int) -> Float[Array, " borders"]:
    """Return the fixed TabPFN-3 regression bucket borders.

    Ports upstream ``_spline_based_regression_borders``: ``num_buckets + 1``
    increasing float32 borders in z-scored target space, antisymmetric around
    zero and spanning ``[-128, 128]``. Bucket ``i`` covers
    ``[borders[i], borders[i + 1]]``. Map them to raw target space with
    ``borders * y_std + y_mean``.
    """
    if num_buckets < 1:
        raise ValueError(f"num_buckets must be at least 1, got {num_buckets}.")
    points = (
        _BORDER_REFERENCE_POINTS
        + ((_REFERENCE_NUM_BUCKETS // 2, 0.0),)
        + tuple(
            (_REFERENCE_NUM_BUCKETS - x, -y) for x, y in _BORDER_REFERENCE_POINTS[::-1]
        )
    )
    xp = np.array([x for x, _ in points]) * (num_buckets / _REFERENCE_NUM_BUCKETS)
    fp = np.array([y for _, y in points])
    # Interpolate in float64 before rounding, as upstream does, so the borders
    # match its buffer bit for bit even under jit without x64.
    borders = np.interp(np.arange(num_buckets + 1), xp, fp).astype(np.float32)
    return jnp.asarray(borders)


def _bar_distribution(
    logits: ArrayLike, borders: ArrayLike
) -> tuple[Array, Array, Array]:
    """Return bucket probabilities, borders, and widths in at least float32."""
    logits = jnp.asarray(logits)
    borders = jnp.asarray(borders)
    if borders.ndim != 1 or logits.shape[-1:] != (borders.shape[0] - 1,):
        raise ValueError(
            "Expected logits (..., num_buckets) and borders (num_buckets + 1,), "
            f"got {logits.shape} and {borders.shape}."
        )
    dtype = jnp.promote_types(jnp.result_type(logits, borders), jnp.float32)
    probs = softmax(logits.astype(dtype), axis=-1)
    borders = borders.astype(dtype)
    return probs, borders, borders[1:] - borders[:-1]


def bar_distribution_mean(
    logits: Float[ArrayLike, "... buckets"],
    borders: Float[ArrayLike, " borders"],
) -> Float[Array, "..."]:
    """Mean of the bucket distribution with half-normal outer tails.

    Matches upstream ``FullSupportBarDistribution.mean``: inner buckets
    contribute their centres, and the two outer buckets are half-normals
    anchored at ``borders[1]`` and ``borders[-2]`` with half their mass inside
    the bucket. Logits are promoted to at least float32.
    """
    probs, borders, widths = _bar_distribution(logits, borders)
    centres = borders[:-1] + widths / 2
    tail_mean = math.sqrt(2 / math.pi) / _HALF_NORMAL_MEDIAN
    centres = centres.at[0].set(borders[1] - widths[0] * tail_mean)
    centres = centres.at[-1].set(borders[-2] + widths[-1] * tail_mean)
    return probs @ centres


def bar_distribution_quantile(
    logits: Float[ArrayLike, "... buckets"],
    q: float,
    borders: Float[ArrayLike, " borders"],
) -> Float[Array, "..."]:
    """Value with probability mass ``q`` to its left; ``q=0.5`` is the median.

    Matches upstream ``BarDistribution.icdf``: find the first bucket whose
    cumulative probability reaches ``q`` and interpolate linearly inside it.
    Logits are promoted to at least float32.
    """
    probs, borders, _ = _bar_distribution(logits, borders)
    cdf = jnp.cumsum(probs, axis=-1)
    # Counting buckets below q is torch.searchsorted(side="left") over any
    # leading axes.
    idx = jnp.clip(jnp.sum(cdf < q, axis=-1), 0, probs.shape[-1] - 1)
    cdf = jnp.concatenate((jnp.zeros_like(cdf[..., :1]), cdf), axis=-1)
    cdf_before = jnp.take_along_axis(cdf, idx[..., None], axis=-1)[..., 0]
    bucket_prob = jnp.take_along_axis(probs, idx[..., None], axis=-1)[..., 0]
    left, right = borders[idx], borders[idx + 1]
    return left + (right - left) * (q - cdf_before) / bucket_prob


def bar_distribution_mode(
    logits: Float[ArrayLike, "... buckets"],
    borders: Float[ArrayLike, " borders"],
) -> Float[Array, "..."]:
    """Centre of the bucket with the highest probability density.

    Matches upstream ``BarDistribution.mode``. Logits are promoted to at least
    float32.
    """
    probs, borders, widths = _bar_distribution(logits, borders)
    centres = borders[:-1] + widths / 2
    return centres[jnp.argmax(probs / widths, axis=-1)]
