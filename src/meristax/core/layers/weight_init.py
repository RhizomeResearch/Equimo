"""Reference initialization schemes for ``Linear`` and ``Conv`` layers.

Equinox draws ``Linear`` and ``Conv`` weights and biases from
``uniform(-1/sqrt(fan_in), 1/sqrt(fan_in))``, which is PyTorch's default
(``torch/nn/modules/linear.py`` lines 114-122 and ``conv.py`` lines 178-187 at
v2.5.1). Layers built for a model trained from another recipe redraw those
leaves once at construction, from the key that built them. The leaves keep
their shapes and dtypes, so the PyTree and checkpoint signatures do not change
and pretrained weights load over them as before.

The schemes are:

- ``"default"``: keep the Equinox draw.
- ``"timm"``: timm's ``init_weights_vit_timm`` (pytorch-image-models v1.0.26,
  ``vision_transformer.py`` lines 1305-1316), shared by DINOv2, DINOv3, EUPE,
  LingBot-Vision, ViT-5 and AST: every weight from ``trunc_normal_(std=0.02)``
  and every bias zero. The truncation bounds ``a=-2, b=2`` are absolute, 100
  standard deviations out, so no float32 normal draw reaches them and the weight
  is drawn as a plain normal. Convolutions keep the default draw.
- ``"jax"``: the Flax ViT recipe of big_vision (``models/vit.py`` at 7f662ce,
  lines 66-69 and 93-96) and the TIPS Scenic encoders (``scenic/models/vit.py``
  at bf10a73, lines 207-235): ``xavier_uniform`` kernels, zero attention biases,
  ``normal(1e-6)`` MLP biases, a zero classifier head (big_vision lines
  270-272), and ``lecun_normal`` patch convolutions with zero bias (Flax's
  ``nn.Conv`` default, ``flax/linen/linear.py`` lines 49 and 486-487 at
  v0.10.4). Flax's attention builds q, k and v as separate ``(dim, dim)``
  projections (``flax/linen/attention.py`` lines 533-552, with ``DenseGeneral``
  flattening each kernel to ``(dim, dim)`` for its fans, ``linear.py`` lines
  139-149), so a fused projection draws each block with its own fans.
- ``"torch_mha"``: PyTorch defaults with ``torch.nn.MultiheadAttention``'s
  projections (``torch/nn/modules/activation.py`` lines 1111-1121 at v2.5.1):
  ``xavier_uniform`` over the fused ``(3 * dim, dim)`` in-projection and zero in-
  and out-projection biases. The out-projection weight and the MLP keep the
  default draw.
- ``"trunc_normal"``: ``"timm"`` extended to convolutions, the recipe of timm's
  ConvNeXt ``_init_weights`` (``convnext.py`` lines 632-649 at v1.0.26), the
  official ConvNeXt (``models/convnext.py`` at 048efce, lines 99-106) and
  ConvNeXt V2 (``models/convnextv2.py`` at 2553895, lines 88-95), iFormer
  (``models/iformer.py`` at 2a87540, lines 795-801), AttNet
  (``models/AttNet.py`` at ffbc46d, lines 245-252) and EfficientViT's
  ``init_modules``, which trains LowFormer (its copy in
  ``lowformer/apps/utils/init.py`` at 661dd34, lines 12-45) and ReduceFormer
  (``efficientvit/apps/utils/init.py`` at 5375cf9, lines 12-45, the
  EfficientViT release its README trains with): every linear, convolution and
  transposed convolution weight from ``trunc_normal_(std=0.02)``, drawn as a
  plain normal for the same reason, and every bias zero.
- ``"torchvision_mobilenet"``: torchvision's MobileNetV3
  (``torchvision/models/mobilenetv3.py`` lines 197-207 at v0.20.1):
  convolutions from ``kaiming_normal_(mode="fan_out")``, a normal with std
  ``sqrt(2 / (out_channels * prod(kernel_size)))`` (PyTorch's fan-out ignores
  groups), linear weights from ``normal(0.01)``, and every bias zero. Transposed
  convolutions keep the Equinox draw.

Equinox's transposed-convolution draw is not PyTorch's when the channel counts
differ: Equinox bounds it by ``1/sqrt(in_channels / groups * prod(kernel))``,
PyTorch by ``out_channels / groups`` (``torch/nn/modules/conv.py`` lines 157-162
and 178-187 at v2.5.1), so ports that keep PyTorch's default for such a layer
redraw it themselves.

``init_linear`` and ``init_conv`` redraw one layer; ``init_weights`` redraws
every layer of a module, as a PyTorch model's ``self.apply(_init_weights)``
does. ``xavier_uniform`` is PyTorch's ``xavier_uniform_`` for one ``(out, in)``
array.
"""

import inspect
import math
from typing import Literal, get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import PRNGKeyArray

WeightInit = Literal[
    "default", "timm", "jax", "torch_mha", "trunc_normal", "torchvision_mobilenet"
]
LinearRole = Literal["qkv", "proj", "mlp", "head"]

_TIMM_STD = 0.02
_JAX_MLP_BIAS_STD = 1e-6
_TORCHVISION_MOBILENET_LINEAR_STD = 0.01

# PyTorch's xavier_uniform_ (torch/nn/init.py lines 345-363 and 366-401 at
# v2.5.1) over Equinox's (out, in) weight layout.
xavier_uniform = jax.nn.initializers.glorot_uniform(in_axis=-1, out_axis=-2)


def check_weight_init(weight_init: str) -> None:
    """Raise ``ValueError`` for an unknown scheme name."""

    if weight_init not in get_args(WeightInit):
        raise ValueError(
            f"Unknown weight_init {weight_init!r}; expected one of "
            f"{', '.join(map(repr, get_args(WeightInit)))}."
        )


def weight_init_kwargs(layer: type, weight_init: WeightInit) -> dict:
    """Return the ``weight_init`` keyword for a layer that takes one.

    A layer takes the scheme when its constructor declares ``weight_init``, or
    when it accepts ``**kwargs`` and subclasses a layer that declares it, since
    such an override forwards its keywords to the base constructor. Any other
    layer, such as a user-registered attention layer, keeps its own
    initialization.
    """

    check_weight_init(weight_init)
    if _takes_weight_init(layer):
        return {"weight_init": weight_init}
    return {}


def _takes_weight_init(layer: type) -> bool:
    parameters = inspect.signature(layer).parameters
    if "weight_init" in parameters:
        return True
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return False
    return any(
        "weight_init" in inspect.signature(base).parameters
        for base in getattr(layer, "__mro__", ())[1:]
        if issubclass(base, eqx.Module) and base is not eqx.Module
    )


def _xavier_uniform(
    key: PRNGKeyArray, shape: tuple[int, ...], dtype, chunks: int
) -> jax.Array:
    # Every block of rows is its own projection, and all share one width, so a
    # single bound draws each block with its own fans.
    out_features, in_features = shape
    bound = math.sqrt(6.0 / (in_features + out_features // chunks))
    return jr.uniform(key, shape, dtype, minval=-bound, maxval=bound)


def init_linear(
    linear: eqx.nn.Linear,
    weight_init: WeightInit,
    role: LinearRole,
    *,
    key: PRNGKeyArray,
    chunks: int = 1,
) -> eqx.nn.Linear:
    """Redraw a linear layer's weight and bias under ``weight_init``.

    Args:
        linear: The layer to redraw.
        weight_init: The scheme (see the module docstring).
        role: ``"qkv"`` for a fused attention in-projection, ``"proj"`` for an
            attention out-projection, ``"mlp"`` for feed-forward layers and
            ``"head"`` for a classifier head.
        key: The key that built ``linear``.
        chunks: Number of equal blocks of output rows that the reference builds
            as separate projections (3 for fused q/k/v, 2 for a fused SwiGLU
            input projection). Only ``"jax"`` reads it.
    """

    check_weight_init(weight_init)
    if weight_init == "default":
        return linear

    key_weight, key_bias = jr.split(key)
    weight = linear.weight
    bias = linear.bias
    shape, dtype = weight.shape, weight.dtype
    if weight_init in ("timm", "trunc_normal"):
        weight = _TIMM_STD * jr.normal(key_weight, shape, dtype)
        bias = None if bias is None else jnp.zeros_like(bias)
    elif weight_init == "torchvision_mobilenet":
        weight = _TORCHVISION_MOBILENET_LINEAR_STD * jr.normal(key_weight, shape, dtype)
        bias = None if bias is None else jnp.zeros_like(bias)
    elif weight_init == "jax":
        if role == "head":
            weight = jnp.zeros_like(weight)
            bias = None if bias is None else jnp.zeros_like(bias)
        else:
            weight = _xavier_uniform(key_weight, shape, dtype, chunks)
            if bias is not None:
                bias = (
                    _JAX_MLP_BIAS_STD * jr.normal(key_bias, bias.shape, bias.dtype)
                    if role == "mlp"
                    else jnp.zeros_like(bias)
                )
    elif weight_init == "torch_mha" and role in ("qkv", "proj"):
        if role == "qkv":
            weight = _xavier_uniform(key_weight, shape, dtype, 1)
        bias = None if bias is None else jnp.zeros_like(bias)

    linear = eqx.tree_at(lambda layer: layer.weight, linear, weight)
    if bias is not None:
        linear = eqx.tree_at(lambda layer: layer.bias, linear, bias)
    return linear


def make_linear(
    in_features: int,
    out_features: int,
    weight_init: WeightInit,
    role: LinearRole,
    *,
    use_bias: bool = True,
    key: PRNGKeyArray,
    chunks: int = 1,
) -> eqx.nn.Linear:
    """Build ``eqx.nn.Linear(in_features, out_features)`` under ``weight_init``.

    The result equals ``init_linear(eqx.nn.Linear(..., key=key), weight_init,
    role, key=key, chunks=chunks)``.
    """

    check_weight_init(weight_init)
    # Every other scheme redraws every leaf from ``key``, so the Equinox draw
    # would be discarded and only its shapes are needed.
    if weight_init == "default" or (weight_init == "torch_mha" and role != "qkv"):
        linear = eqx.nn.Linear(in_features, out_features, use_bias=use_bias, key=key)
    else:
        linear = eqx.filter_eval_shape(
            eqx.nn.Linear, in_features, out_features, use_bias=use_bias, key=key
        )
    return init_linear(linear, weight_init, role, key=key, chunks=chunks)


def init_conv(
    conv: eqx.nn.Conv | eqx.nn.ConvTranspose,
    weight_init: WeightInit,
    *,
    key: PRNGKeyArray,
) -> eqx.nn.Conv | eqx.nn.ConvTranspose:
    """Redraw a convolution under ``weight_init``.

    ``"trunc_normal"`` redraws any convolution; ``"jax"`` (``lecun_normal``)
    and ``"torchvision_mobilenet"`` (``kaiming_normal_`` over the fan-out)
    redraw ``Conv`` layers only. Each gives a zero bias. The other schemes keep
    the Equinox draw, which is PyTorch's for ``Conv`` but not for a
    ``ConvTranspose`` whose channel counts differ (see the module docstring).
    """

    check_weight_init(weight_init)
    shape, dtype = conv.weight.shape, conv.weight.dtype
    if weight_init == "trunc_normal":
        weight = _TIMM_STD * jr.normal(key, shape, dtype)
    elif weight_init == "jax" and isinstance(conv, eqx.nn.Conv):
        # Equinox stores (out, in, *kernel); fan_in is in * prod(kernel), as for
        # Flax's (*kernel, in, out) layout.
        weight = jax.nn.initializers.lecun_normal(in_axis=1, out_axis=0)(
            key, shape, dtype
        )
    elif weight_init == "torchvision_mobilenet" and isinstance(conv, eqx.nn.Conv):
        # PyTorch's fan-out of an (out, in / groups, *kernel) weight is
        # out * prod(kernel), whatever the groups.
        fan_out = shape[0] * math.prod(shape[2:])
        weight = math.sqrt(2.0 / fan_out) * jr.normal(key, shape, dtype)
    else:
        return conv

    conv = eqx.tree_at(lambda layer: layer.weight, conv, weight)
    if conv.bias is not None:
        conv = eqx.tree_at(lambda layer: layer.bias, conv, jnp.zeros_like(conv.bias))
    return conv


def _is_layer(node) -> bool:
    return isinstance(node, (eqx.nn.Linear, eqx.nn.Conv, eqx.nn.ConvTranspose))


def init_weights[T](tree: T, weight_init: WeightInit, *, key: PRNGKeyArray) -> T:
    """Redraw every linear and convolution layer in ``tree`` under ``weight_init``.

    This is the counterpart of a PyTorch model's ``self.apply(_init_weights)``
    for references that initialize by layer type alone. Like ``self.apply``, it
    reaches every layer in ``tree``, including those of user-supplied modules.
    Each layer draws from its own key split from ``key``. Linear layers take the
    ``"mlp"`` role of :func:`init_linear`, so the role-dependent ``"jax"`` and
    ``"torch_mha"`` schemes are meant for :func:`init_linear` instead.
    """

    check_weight_init(weight_init)
    layers = [
        node for node in jax.tree.leaves(tree, is_leaf=_is_layer) if _is_layer(node)
    ]
    keys = iter(jr.split(key, len(layers)))

    def redraw(node):
        if isinstance(node, eqx.nn.Linear):
            return init_linear(node, weight_init, "mlp", key=next(keys))
        if _is_layer(node):
            return init_conv(node, weight_init, key=next(keys))
        return node

    return jax.tree.map(redraw, tree, is_leaf=_is_layer)
