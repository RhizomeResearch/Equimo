"""Initialization that the SAM 3.1 reference applies over PyTorch's defaults.

Equinox draws ``Linear`` and ``Conv`` layers and embeddings as PyTorch does
(see :mod:`meristax.core.layers.weight_init`), so every such layer the
reference leaves at its default keeps the Equinox draw; transposed
convolutions differ (see :func:`conv_transpose`). The helpers below redraw the
rest once at construction, from the key that built the layer, keeping leaf
shapes and dtypes.

The reference stacks layers with ``get_clones``, which deep-copies one layer
(``model_misc.py`` lines 893-894), so a stack starts as identical layers. Stacks
outside ``TransformerWrapper`` keep that, so Meristax builds each of their
layers from one key; :func:`share_vectors` reproduces the stacks it redraws.

References are to ``facebookresearch/sam3`` at
``f1647e8d0c1d280991f4d1b7d974c2704537fe66`` (``sam3/model/``) and to PyTorch
v2.5.1 (``torch/nn/``).
"""

import math
from collections.abc import Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray

from meristax.core.layers.attention import CrossAttention
from meristax.core.layers.weight_init import xavier_uniform

_TRUNC_NORMAL_STD = 0.02


def trunc_normal(key: PRNGKeyArray, shape: tuple[int, ...]) -> Array:
    """Draw timm's ``trunc_normal_(std=0.02)``.

    Its bounds ``a=-2, b=2`` are absolute, 100 standard deviations out, so the
    draw is a plain normal.
    """

    return _TRUNC_NORMAL_STD * jr.normal(key, shape)


def _is_linear(node) -> bool:
    return isinstance(node, eqx.nn.Linear)


def _linears(module) -> list[eqx.nn.Linear]:
    return [
        node for node in jax.tree.leaves(module, is_leaf=_is_linear) if _is_linear(node)
    ]


def xavier_weights[M](module: M, *, key: PRNGKeyArray) -> M:
    """Redraw every ``Linear`` weight of ``module`` from ``xavier_uniform``.

    ``TransformerWrapper._reset_parameters`` (``model_misc.py`` lines 844-852)
    does this to every matrix of the detector's encoder and decoder and of the
    tracker's memory attention; biases keep PyTorch's default.
    """

    linears = _linears(module)
    weights = [
        xavier_uniform(subkey, linear.weight.shape, linear.weight.dtype)
        for linear, subkey in zip(linears, jr.split(key, len(linears)))
    ]
    return eqx.tree_at(
        lambda tree: [linear.weight for linear in _linears(tree)], module, weights
    )


def share_vectors[M](layers: Sequence[M]) -> tuple[M, ...]:
    """Give every layer of a stack copies of the first layer's vectors.

    ``TransformerWrapper._reset_parameters`` (``model_misc.py`` lines 844-852)
    redraws only the parameters with more than one dimension of the cloned
    layers of the detector's encoder and decoder and of the tracker's memory
    attention, so each layer draws its own matrices but all share the biases
    and norms of the one layer they were cloned from. Their Meristax leaves have
    the reference's dimensions.
    """

    def share(own, first):
        if eqx.is_array(own) and own.ndim <= 1:
            return jnp.copy(first)
        return own

    first, *rest = layers
    return (first, *(jax.tree.map(share, layer, first) for layer in rest))


def multihead_attention(
    attention: CrossAttention, *, key: PRNGKeyArray, xavier_proj: bool = False
) -> CrossAttention:
    """Redraw ``attention`` as the reference's ``MultiheadAttention``.

    ``_reset_parameters`` (``model_misc.py`` lines 557-567, as
    ``torch.nn.MultiheadAttention`` in ``modules/activation.py`` lines
    1111-1121) draws q, k and v as one fused ``(3 * dim, dim)``
    ``xavier_uniform`` matrix, so each block takes the fans of the fused
    matrix, and zeroes the in- and out-projection biases. The out-projection
    weight keeps PyTorch's default, unless ``xavier_proj`` redraws it as
    ``TransformerWrapper`` does.
    """

    key_in, key_proj = jr.split(key)
    dtype = attention.q.weight.dtype
    fused = xavier_uniform(key_in, (3 * attention.internal_dim, attention.dim), dtype)
    proj_weight = attention.proj.weight
    if xavier_proj:
        proj_weight = xavier_uniform(key_proj, proj_weight.shape, dtype)
    attention = eqx.tree_at(
        lambda a: (a.q.weight, a.k.weight, a.v.weight, a.proj.weight),
        attention,
        (*jnp.split(fused, 3), proj_weight),
    )
    return eqx.tree_at(
        lambda a: (a.q.bias, a.k.bias, a.v.bias, a.proj.bias),
        attention,
        replace_fn=jnp.zeros_like,
    )


def conv_transpose[C: eqx.nn.ConvTranspose](conv: C, *, key: PRNGKeyArray) -> C:
    """Redraw a transposed convolution with PyTorch's default bound.

    PyTorch stores the weight as ``(in, out / groups, *kernel)``
    (``modules/conv.py`` lines 157-162) and reads ``fan_in`` from its second
    axis (``init.py`` lines 352-360), so its default draws weight and bias from
    ``uniform(-1/sqrt(out / groups * prod(kernel)), ...)`` (``modules/conv.py``
    lines 178-187), where Equinox uses ``in / groups``.
    """

    fan_in = conv.out_channels // conv.groups * math.prod(conv.kernel_size)
    bound = 1 / math.sqrt(fan_in)
    key_weight, key_bias = jr.split(key)
    weight = conv.weight
    conv = eqx.tree_at(
        lambda c: c.weight,
        conv,
        jr.uniform(key_weight, weight.shape, weight.dtype, -bound, bound),
    )
    if conv.bias is None:
        return conv
    bias = conv.bias
    return eqx.tree_at(
        lambda c: c.bias,
        conv,
        jr.uniform(key_bias, bias.shape, bias.dtype, -bound, bound),
    )
