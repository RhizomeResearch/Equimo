from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core._prng import split_for_mode
from meristax.core.layers._apply import _apply_linear, _apply_module_last_dim
from meristax.core.layers._registry import make_get, make_register
from meristax.core.layers.activation import get_act
from meristax.core.layers.norm import get_norm
from meristax.core.layers.weight_init import WeightInit, init_linear

_FFN_REGISTRY: dict[str, type[eqx.Module]] = {}


register_ffn = make_register(_FFN_REGISTRY)


get_ffn = make_get(_FFN_REGISTRY)


@register_ffn()
class WeightNormLinear(eqx.Module):
    """Linear layer with weight normalization.

    Implements weight normalization as described in "Weight Normalization: A Simple
    Reparameterization to Accelerate Training of Deep Neural Networks". The weights
    are parameterized as w = g * (v/||v||), where g is a scalar and v is a vector.

    Attributes:
        weight_v: The weight vector v to be normalized
        weight_g: The scalar multiplier g for controlling the output scale

    References:
        [1] https://arxiv.org/abs/1602.07868
    """

    weight_v: Float[Array, "out_features in_features"]
    weight_g: Float[Array, "out_features 1"]

    def __init__(self, in_features: int, out_features: int, key: PRNGKeyArray):
        self.weight_v = eqx.nn.Linear(
            in_features, out_features, use_bias=False, key=key
        ).weight
        self.weight_g = jnp.ones((out_features, 1))

    def __call__(
        self,
        x: Float[Array, "seqlen in_features"],
    ) -> Float[Array, "seqlen out_features"]:
        """Apply weight normalized linear transformation.

        Args:
            x: Input tensor of shape (seqlen, in_features)

        Returns:
            Transformed tensor of shape (seqlen, out_features)
        """
        v_f32 = self.weight_v.astype(jnp.float32)
        v_norm = jnp.linalg.norm(v_f32, ord=2, axis=1, keepdims=True)
        normalized_v = (v_f32 / v_norm).astype(self.weight_v.dtype)
        weight = self.weight_g * normalized_v

        out = x @ weight.T
        return out


@register_ffn()
class DINOHead(eqx.Module):
    """Multi-layer Perceptron (MLP) head used to train DINOv2 models.

    Implements the projection head architecture from DINOv2 self-supervised learning.
    Features multiple fully connected layers with activation, followed by L2
    normalization and a weight-normalized final layer.

    The architecture follows:
    input -> fc1 -> act -> fc2 -> act -> fc3 -> L2norm -> weight_norm_linear

    Attributes:
        fc1: First linear layer projecting to hidden dimension
        fc2: Second linear layer maintaining hidden dimension
        fc3: Third linear layer projecting to bottleneck dimension
        last: Final weight-normalized linear layer
        act_layer: Activation function used between layers

    References:
        [1] https://arxiv.org/abs/2304.07193
    """

    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    fc3: eqx.nn.Linear
    last: WeightNormLinear
    act_layer: Callable = eqx.field(static=True)

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        hidden_features=2048,
        bottleneck_features=256,
        key: PRNGKeyArray,
        act_layer: str | Callable = "gelu",
        **kwargs,
    ):
        """Initialize the DINOv2 projection head.

        Args:
            in_features: Number of input features
            out_features: Number of output features
            hidden_features: Number of hidden features (default: 2048)
            bottleneck_features: Number of bottleneck features (default: 256)
            key: PRNG key for initialization
            act_layer: Activation function or registry name (default: "gelu")
            **kwargs: Additional arguments
        """
        key_fc1, key_fc2, key_fc3, key_last = jr.split(key, 4)

        self.act_layer = get_act(act_layer)

        self.fc1 = eqx.nn.Linear(in_features, hidden_features, key=key_fc1)
        self.fc2 = eqx.nn.Linear(hidden_features, hidden_features, key=key_fc2)
        self.fc3 = eqx.nn.Linear(hidden_features, bottleneck_features, key=key_fc3)
        self.last = WeightNormLinear(bottleneck_features, out_features, key=key_last)

    def __call__(
        self,
        x: Float[Array, "seqlen dim"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "seqlen out_features"]:
        """Process input through the DINOv2 projection head.

        Args:
            x: Input feature tensor of shape (seqlen, dim)
            key: Passed only to projections replaced by layers that need it
                (see :mod:`meristax.core.layers._apply`)
            inference: Passed only to such projections

        Returns:
            Projected and normalized features of shape (seqlen, out_features)
        """
        x = self.act_layer(
            _apply_linear(self.fc1, x, key=key, inference=inference, site=0)
        )
        x = self.act_layer(
            _apply_linear(self.fc2, x, key=key, inference=inference, site=1)
        )
        x = _apply_linear(self.fc3, x, key=key, inference=inference, site=2)

        x_f32 = x.astype(jnp.float32)
        x = (
            x_f32 / (jnp.linalg.norm(x_f32, ord=2, axis=-1, keepdims=True) + 1e-12)
        ).astype(x.dtype)

        x = self.last(x)

        return x


@register_ffn()
class Mlp(eqx.Module):
    """Multi-layer Perceptron (MLP) module with dropout.

    A standard MLP implementation with two fully connected layers, activation function,
    and dropout for regularization. The architecture follows:
    input -> fc1 -> activation -> norm -> dropout1 -> fc2 -> dropout2 -> output

    Note: the optional inter-layer norm is applied *after* the activation, following
    the NormFormer (post-activation norm) convention. See:
    https://arxiv.org/abs/2110.09456

    Attributes:
        fc1: First linear layer
        fc2: Second linear layer
        norm: Optional norm between fc1 and fc2 (applied post-activation)
        drop1: Dropout after first layer
        drop2: Dropout after second layer
        act_layer: Activation function
    """

    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    norm: eqx.Module
    drop1: eqx.nn.Dropout
    drop2: eqx.nn.Dropout
    act_layer: Callable = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        *,
        key: PRNGKeyArray,
        out_dim: int | None = None,
        hidden_dim: int | None = None,
        act_layer: str | Callable = "gelu",
        norm_layer: str | type[eqx.Module] | None = None,
        dropout_rate: float = 0.0,
        bias: bool = True,
        eps: float = 1e-5,
        weight_init: WeightInit = "default",
        **kwargs,
    ):
        """Initialize the MLP.

        Args:
            in_dim: Input token embedding dimension
            key: PRNG key for initialization
            out_dim: Output dimension (default: same as in_dim)
            hidden_dim: Expanded hidden dimension (default: same as in_dim)
            act_layer: Activation function or registry name (default: "gelu")
            norm_layer: Optional norm layer or registry name applied post-activation after fc1 (default: None)
            dropout_rate: Dropout probability (default: 0.0)
            bias: Whether to include bias in linear layers (default: True)
            eps: Epsilon for norm layer (default: 1e-5)
            weight_init: Scheme that redraws ``fc1`` and ``fc2``
                (``meristax.core.layers.weight_init``; default: "default")
            **kwargs: Additional arguments
        """
        key_fc1, key_fc2 = jr.split(key, 2)

        self.act_layer = get_act(act_layer)
        if norm_layer is not None:
            norm_layer = get_norm(norm_layer)

        hidden_dim = hidden_dim or in_dim
        out_dim = out_dim or in_dim

        self.fc1 = init_linear(
            eqx.nn.Linear(in_dim, hidden_dim, use_bias=bias, key=key_fc1),
            weight_init,
            "mlp",
            key=key_fc1,
        )
        self.norm = norm_layer(hidden_dim, eps=eps) if norm_layer else eqx.nn.Identity()
        self.fc2 = init_linear(
            eqx.nn.Linear(hidden_dim, out_dim, use_bias=bias, key=key_fc2),
            weight_init,
            "mlp",
            key=key_fc2,
        )

        self.drop1 = eqx.nn.Dropout(dropout_rate)
        self.drop2 = eqx.nn.Dropout(dropout_rate)

    def __call__(
        self,
        x: Float[Array, "seqlen in_dim"],
        key: PRNGKeyArray | None = None,
        mask: Float[Array, "seqlen 1"] | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "seqlen out_dim"]:
        key_dr1, key_dr2 = split_for_mode(key, 2, inference=inference)

        x = self.drop1(
            jax.vmap(self.norm)(
                self.act_layer(
                    _apply_linear(self.fc1, x, key=key, inference=inference, site=0)
                )
            ),
            inference=inference,
            key=key_dr1,
        )

        if mask is not None:
            x *= mask

        x = self.drop2(
            _apply_linear(self.fc2, x, key=key, inference=inference, site=1),
            inference=inference,
            key=key_dr2,
        )

        if mask is not None:
            x *= mask

        return x


class LinearStack(eqx.Module):
    """Any number of linear layers with an activation between them.

    Applied over the last axis of an input of any rank, without dropout or
    norms, which suits prediction heads. Transformer feed-forwards use
    :class:`Mlp`. It is not registered, because it does not take the
    ``in_dim``/``hidden_dim`` arguments of the ``ffn_layer`` contract.
    """

    layers: tuple[eqx.nn.Linear, ...]
    act: Callable = eqx.field(static=True)

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        num_layers: int,
        *,
        key: PRNGKeyArray,
        act_layer: str | Callable = "relu",
    ):
        sizes = [in_features, *[hidden_features] * (num_layers - 1), out_features]
        self.layers = tuple(
            eqx.nn.Linear(size_in, size_out, key=subkey)
            for size_in, size_out, subkey in zip(
                sizes[:-1], sizes[1:], jr.split(key, num_layers)
            )
        )
        self.act = get_act(act_layer)

    def __call__(
        self,
        x: Float[Array, "... in_features"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Array:
        """Apply the stack; ``key`` and ``inference`` reach only layers that need them.

        Layer ``i`` uses site ``i`` of *key* (see
        :func:`meristax.core.layers._apply._apply_linear`), so a caller hands
        each stack its own key.
        """
        mode = {"key": key, "inference": inference}
        for site, layer in enumerate(self.layers[:-1]):
            x = self.act(_apply_module_last_dim(layer, x, site=site, **mode))
        return _apply_module_last_dim(
            self.layers[-1], x, site=len(self.layers) - 1, **mode
        )


@register_ffn()
class SwiGlu(eqx.Module):
    """SwiGLU activation module with dropout.

    Implements the SwiGLU (Swish-Gated Linear Unit) activation function with dropout,
    as described in "GLU Variants Improve Transformer" paper [1]. The architecture uses
    a gating mechanism where the input is transformed by two parallel paths and
    combined multiplicatively.

    Attributes:
        w1, w2: projection layers for both paths
        w3: Final projection layer
        drop1: Dropout after gating
        drop2: Dropout after final projection

    References:
        [1]: https://arxiv.org/pdf/2002.05202
    """

    w1: eqx.nn.Linear
    w2: eqx.nn.Linear
    w3: eqx.nn.Linear
    drop1: eqx.nn.Dropout
    drop2: eqx.nn.Dropout

    def __init__(
        self,
        in_dim: int,
        *,
        key: PRNGKeyArray,
        out_dim: int | None = None,
        hidden_dim: int | None = None,
        dropout_rate: float = 0.0,
        align_to: int = 8,
        bias: bool = True,
        weight_init: WeightInit = "default",
        **kwargs,
    ):
        """Initialize the SwiGLU module.

        Args:
            in_dim: Input token embedding dimension
            key: PRNG key for initialization
            out_dim: Output dimension (default: same as in_dim)
            hidden_dim: Size of hidden dimension before alignment (default: same as in_dim)
            dropout_rate: Dropout probability (default: 0.0)
            align_to: Constrains hidden_dim to be a multiple of this value (default: 8)
            bias: Whether to include bias in linear layers (default: True)
            weight_init: Scheme that redraws the projections
                (``meristax.core.layers.weight_init``; default: "default")
            **kwargs: Additional arguments (norm_layer is not supported and will be ignored)
        """
        key_fc1, key_fc2, key_fc3 = jr.split(key, 3)

        out_dim = out_dim or in_dim
        hidden_dim = hidden_dim or in_dim
        d = int(hidden_dim * 2 / 3)
        hidden_dim = d + (-d % align_to)

        self.w1 = init_linear(
            eqx.nn.Linear(in_dim, hidden_dim, use_bias=bias, key=key_fc1),
            weight_init,
            "mlp",
            key=key_fc1,
        )
        self.w2 = init_linear(
            eqx.nn.Linear(in_dim, hidden_dim, use_bias=bias, key=key_fc2),
            weight_init,
            "mlp",
            key=key_fc2,
        )
        self.w3 = init_linear(
            eqx.nn.Linear(hidden_dim, out_dim, use_bias=bias, key=key_fc3),
            weight_init,
            "mlp",
            key=key_fc3,
        )

        self.drop1 = eqx.nn.Dropout(dropout_rate)
        self.drop2 = eqx.nn.Dropout(dropout_rate)

    def __call__(
        self,
        x: Float[Array, "seqlen in_dim"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "seqlen out_dim"]:
        key_dr1, key_dr2 = split_for_mode(key, 2, inference=inference)

        x1 = _apply_linear(self.w1, x, key=key, inference=inference, site=0)
        x2 = _apply_linear(self.w2, x, key=key, inference=inference, site=1)

        x = self.drop1(
            jax.nn.silu(x1) * x2,
            inference=inference,
            key=key_dr1,
        )

        x = self.drop2(
            _apply_linear(self.w3, x, key=key, inference=inference, site=2),
            inference=inference,
            key=key_dr2,
        )

        return x


@register_ffn()
class SwiGluFused(eqx.Module):
    """SwiGLU activation module with a fused projection, with dropout.

    This matches the implementation of Dinov2 giant at
    https://github.com/facebookresearch/dinov2/blob/e1277af2ba9496fbadf7aec6eba56e8d882d1e35/dinov2/layers/swiglu_ffn.py#L54

    Implements the SwiGLU (Swish-Gated Linear Unit) activation function with dropout,
    as described in "GLU Variants Improve Transformer" paper [1]. The architecture uses
    a gating mechanism where the input is transformed by two parallel paths and
    combined multiplicatively.

    The computation flow is:
    1. Joint projection to higher dimension (w12)
    2. Split into two paths
    3. Apply SiLU to first path and multiply with second path
    4. Project back to original dimension (w3)

    Attributes:
        w12: Joint projection layer for both paths
        w3: Final projection layer
        drop1: Dropout after gating
        drop2: Dropout after final projection

    References:
        [1]: https://arxiv.org/pdf/2002.05202
    """

    w12: eqx.nn.Linear
    w3: eqx.nn.Linear
    drop1: eqx.nn.Dropout
    drop2: eqx.nn.Dropout

    def __init__(
        self,
        in_dim: int,
        *,
        key: PRNGKeyArray,
        out_dim: int | None = None,
        hidden_dim: int | None = None,
        dropout_rate: float = 0.0,
        align_to: int = 8,
        bias: bool = True,
        weight_init: WeightInit = "default",
        **kwargs,
    ):
        """Initialize the fused SwiGLU module.

        Args:
            in_dim: Input token embedding dimension
            key: PRNG key for initialization
            out_dim: Output dimension (default: same as in_dim)
            hidden_dim: Size of hidden dimension before alignment (default: same as in_dim)
            dropout_rate: Dropout probability (default: 0.0)
            align_to: Constrains hidden_dim to be a multiple of this value (default: 8)
            bias: Whether to include bias in linear layers (default: True)
            weight_init: Scheme that redraws the projections
                (``meristax.core.layers.weight_init``; default: "default")
            **kwargs: Additional arguments (norm_layer is not supported and will be ignored)
        """
        key_fc1, key_fc2 = jr.split(key, 2)

        out_dim = out_dim or in_dim
        hidden_dim = hidden_dim or in_dim
        d = int(hidden_dim * 2 / 3)
        hidden_dim = d + (-d % align_to)

        # ``w12`` holds the two input projections that unfused references
        # build separately.
        self.w12 = init_linear(
            eqx.nn.Linear(in_dim, 2 * hidden_dim, use_bias=bias, key=key_fc1),
            weight_init,
            "mlp",
            key=key_fc1,
            chunks=2,
        )
        self.w3 = init_linear(
            eqx.nn.Linear(hidden_dim, out_dim, use_bias=bias, key=key_fc2),
            weight_init,
            "mlp",
            key=key_fc2,
        )

        self.drop1 = eqx.nn.Dropout(dropout_rate)
        self.drop2 = eqx.nn.Dropout(dropout_rate)

    def __call__(
        self,
        x: Float[Array, "seqlen in_dim"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "seqlen out_dim"]:
        key_dr1, key_dr2 = split_for_mode(key, 2, inference=inference)

        x12 = _apply_linear(self.w12, x, key=key, inference=inference, site=0)
        x1, x2 = jnp.split(x12, 2, axis=-1)
        x = self.drop1(
            jax.nn.silu(x1) * x2,
            inference=inference,
            key=key_dr1,
        )

        x = self.drop2(
            _apply_linear(self.w3, x, key=key, inference=inference, site=1),
            inference=inference,
            key=key_dr2,
        )

        return x
