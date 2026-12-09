import equinox as eqx
import jax
import jax.numpy as jnp
from jax import lax
from jaxtyping import Array, Float

from meristax.core.layers._apply import _apply_module_last_dim
from meristax.core.layers._registry import make_get, make_register
from meristax.core.parameters import tagged

_NORM_REGISTRY: dict[str, type[eqx.Module]] = {}


register_norm = make_register(_NORM_REGISTRY)


get_norm = make_get(_NORM_REGISTRY)


def layer_norm(norm: eqx.nn.LayerNorm, x: jax.Array) -> jax.Array:
    """Apply ``norm`` over the last axis in float32 and return the input dtype."""
    return _apply_module_last_dim(norm, x.astype(jnp.float32)).astype(x.dtype)


@register_norm()
class RMSNormGated(eqx.Module):
    """Root Mean Square (RMS) Normalization with optional gating.

    Implements RMS normalization with learnable scale parameters and optional
    gating mechanism. RMS norm is similar to Layer Norm but only normalizes by
    the root mean square, without centering the mean.

    Computation is promoted to float32 for numerical stability, then cast back
    to the input dtype to preserve mixed-precision training contracts.

    Attributes:
        w: Learnable scale parameter vector of size dim
        eps: Small constant for numerical stability (static)
    """

    w: Float[Array, "dim"]  # noqa: F821
    eps: float = eqx.field(static=True)

    def __init__(self, dim: int, eps: float = 1e-5):
        """Initialize RMSNormGated.

        Args:
            dim: Dimension of the input features
            eps: Small constant added to the variance for numerical stability
        """
        self.w = jnp.ones(dim)
        self.eps = eps

    def __call__(
        self,
        x: Float[Array, "dim"],  # noqa: F821
        z: Float[Array, "dim"] | None = None,  # noqa: F821
        **kwargs,
    ) -> Float[Array, "dim"]:  # noqa: F821
        """Apply RMS normalization with optional gating.

        Args:
            x: Input tensor of shape (dim,)
            z: Optional gating tensor of shape (dim,)

        Returns:
            Normalized tensor of same shape as input, preserving input dtype.
        """
        dtype = x.dtype

        if z is not None:
            x = x * z

        y = x.astype(jnp.float32)
        norm = y * lax.rsqrt(jnp.mean(y * y, -1, keepdims=True) + self.eps)

        # Multiply in float32 to preserve precision, then cast back to input dtype
        return (self.w * norm).astype(dtype)


@register_norm()
class LayerScale(eqx.Module):
    """Layer scaling with per-channel learnable scale.

    Supports inputs with channel-first layout. Set `axis` to the channel
    dimension (e.g., 0 for (C, H, W), 1 for (N, C, H, W)).

    The scale is cast to the input dtype before multiplication to preserve
    mixed-precision training contracts.
    """

    gamma: Float[Array, "C"] = tagged("block.layer_scale")  # noqa: F821
    axis: int = eqx.field(static=True)

    def __init__(
        self, dim: int, init_values: float = 1e-6, axis: int = 0, dtype=jnp.float32
    ):
        """Initialize LayerScale.

        Args:
            dim: Number of channels (size of the channel dimension).
            init_values: Initial scale value for all channels (typically small, e.g., 1e-6).
            axis: Index of the channel dimension in the input.
            dtype: Data type for the scale parameters.
        """
        self.gamma = jnp.full((dim,), init_values, dtype=dtype)
        self.axis = axis

    def __call__(self, x: Float[Array, "..."]) -> Float[Array, "..."]:
        """Apply per-channel scaling.

        Args:
            x: Input tensor. The size along `axis` must equal `dim`.

        Returns:
            Scaled tensor, same shape and dtype as `x`.
        """
        if x.shape[self.axis] != self.gamma.shape[0]:
            raise ValueError(
                f"Channel mismatch: x.shape[{self.axis}]={x.shape[self.axis]} "
                f"but gamma.shape[0]={self.gamma.shape[0]}"
            )

        shape = [1] * x.ndim
        shape[self.axis] = self.gamma.shape[0]
        # Cast to input dtype to avoid silent upcasting in mixed-precision training
        scale = self.gamma.reshape(shape).astype(x.dtype)

        return x * scale


def maybe_layer_scale(
    dim: int,
    *,
    init_values: float | None,
    axis: int = 0,
) -> eqx.Module:
    """Return a ``LayerScale`` when ``init_values`` is set, else ``Identity``."""
    if init_values is None:
        return eqx.nn.Identity()
    return LayerScale(dim, axis=axis, init_values=init_values)


@register_norm(name="dynamictanh")
class DyT(eqx.Module):
    """Dynamic Tanh layer.

    This layer implements the DyT layer introduced in the Transformer
    without Normalization paper[1].

    The normalization computation is promoted to float32 for numerical stability,
    then cast back to the input dtype to preserve mixed-precision training contracts.

    Attributes:
        alpha: Learnable per-channel scaling factor applied before tanh
        weight: Learnable per-channel output scale
        bias: Learnable per-channel output bias

    References:
        [1]. Zhu, et al., Transformers without Normalization. 2025.
             https://arxiv.org/abs/2503.10622
    """

    alpha: Float[Array, "dim"]  # noqa: F821
    weight: Float[Array, "dim"]  # noqa: F821
    bias: Float[Array, "dim"]  # noqa: F821

    def __init__(
        self, dim: int, alpha_init_value: float = 0.5, eps: float | None = None
    ):
        """Initialize DyT.

        Args:
            dim: Dimension of the input features
            alpha_init_value: Initial value for the per-channel scaling factor
            eps: Ignored. Blocks build norms as ``norm_layer(dim, eps=eps)``, and DyT
                has no epsilon because it does not divide by a statistic.
        """
        self.alpha = jnp.full((dim,), alpha_init_value)
        self.weight = jnp.ones(dim)
        self.bias = jnp.zeros(dim)

    def __call__(
        self,
        x: Float[Array, "dim"],  # noqa: F821
        z: Float[Array, "dim"] | None = None,  # noqa: F821
        **kwargs,
    ) -> Float[Array, "dim"]:  # noqa: F821
        """Apply dynamic tanh to input tensor.

        Args:
            x: Input tensor of shape (dim,)
            z: Unused; present for API compatibility with gated norms.

        Returns:
            Scaled tensor of same shape and dtype as input.
        """
        dtype = x.dtype
        # Promote to float32 for tanh stability, then cast output back
        x_f32 = jnp.tanh(self.alpha * x.astype(jnp.float32))
        return (x_f32 * self.weight + self.bias).astype(dtype)


@register_norm()
class RMSNorm2d(eqx.Module):
    """RMS Normalization for 2D spatial feature maps (C, H, W).

    Normalizes over the channel dimension (axis=0) at each spatial location,
    consistent with ConvNeXt-style channel normalization. Note: this differs
    from GroupNorm(groups=1) which normalizes over spatial dimensions.

    Computation is promoted to float32 for numerical stability, then cast back
    to the input dtype to preserve mixed-precision training contracts.
    """

    eps: float = eqx.field(static=True)
    weight: Float[Array, "channels"] | None  # noqa: F821

    def __init__(self, channels: int, eps: float = 1e-6, affine: bool = True):
        """
        Args:
            channels: Number of input channels (C).
            eps: Epsilon for numerical stability.
            affine: If True, learn a per-channel scale parameter (weight).
        """
        self.eps = eps
        self.weight = jnp.ones(channels) if affine else None

    def __call__(
        self, x: Float[Array, "channels height width"]
    ) -> Float[Array, "channels height width"]:
        """
        Forward pass for a single sample (C, H, W).
        Use jax.vmap(model)(batch) for (N, C, H, W) inputs.
        """
        dtype = x.dtype
        x_f32 = x.astype(jnp.float32)
        # Normalize over channel dimension: result shape (1, H, W)
        var = jnp.mean(jnp.square(x_f32), axis=0, keepdims=True)
        x_norm = x_f32 * lax.rsqrt(var + self.eps)
        if self.weight is not None:
            x_norm = x_norm * self.weight[:, None, None]
        return x_norm.astype(dtype)


@register_norm()
class SimpleNorm(eqx.Module):
    """Scales a vector to unit variance without centering it:

        output = x / sqrt(var(x) + eps) * weight.

    Used by timm's ConvNeXt "zepto_rms" size.
    For compatibility with timm's implementation,
    which uses torch.var()'s default behavior,
    var(x) is the ordinary sample variance
    (Bessel-corrected: divide by N-1 rather than N).

    Computation is promoted to float32 for numerical stability,
    then cast back to the input dtype
    to preserve mixed-precision training contracts.
    """

    eps: float = eqx.field(static=True)
    weight: Float[Array, "dim"] | None  # noqa: F821

    def __init__(self, dim: int, eps: float = 1e-6, affine: bool = True):
        """
        Args:
            dim: Size of the feature vector.
            eps: Epsilon for numerical stability.
            affine: If True, learn a per-element scale parameter (weight).
        """
        self.eps = eps
        self.weight = jnp.ones(dim) if affine else None

    def __call__(self, x: Float[Array, "dim"]) -> Float[Array, "dim"]:  # noqa: F821
        """Forward pass for a single flat feature vector."""
        dtype = x.dtype
        x_f32 = x.astype(jnp.float32)
        n = x_f32.shape[-1]
        mean = jnp.mean(x_f32, axis=-1, keepdims=True)
        var = jnp.sum(jnp.square(x_f32 - mean), axis=-1, keepdims=True) / (n - 1)
        x_norm = x_f32 * lax.rsqrt(var + self.eps)
        if self.weight is not None:
            x_norm = x_norm * self.weight
        return x_norm.astype(dtype)


@register_norm()
class SimpleNorm2d(eqx.Module):
    """SimpleNorm, applied per-pixel to a 2D map (C, H, W).

    Normalizes over the channel dimension at each spatial location.

    Computation is promoted to float32 for numerical stability,
    then cast back to the input dtype
    to preserve mixed-precision training contracts.
    """

    eps: float = eqx.field(static=True)
    weight: Float[Array, "channels"] | None  # noqa: F821

    def __init__(self, channels: int, eps: float = 1e-6, affine: bool = True):
        """
        Args:
            channels: Number of input channels (C).
            eps: Epsilon for numerical stability.
            affine: If True, learn a per-channel scale parameter (weight).
        """
        self.eps = eps
        self.weight = jnp.ones(channels) if affine else None

    def __call__(
        self, x: Float[Array, "channels height width"]
    ) -> Float[Array, "channels height width"]:
        """
        Forward pass for a single sample (C, H, W).
        Use jax.vmap(model)(batch) for (N, C, H, W) inputs.
        """
        dtype = x.dtype
        x_f32 = x.astype(jnp.float32)
        # Normalize over channel dimension: mean/var shape (1, H, W)
        n = x_f32.shape[0]
        mean = jnp.mean(x_f32, axis=0, keepdims=True)
        var = jnp.sum(jnp.square(x_f32 - mean), axis=0, keepdims=True) / (n - 1)
        x_norm = x_f32 * lax.rsqrt(var + self.eps)  # scales x, not (x - mean)
        if self.weight is not None:
            x_norm = x_norm * self.weight[:, None, None]
        return x_norm.astype(dtype)


@register_norm()
class GRN(eqx.Module):
    """Global Response Normalization for 2D spatial feature maps (C, H, W).

    Introduced in ConvNeXt V2 (Woo et al., 2023)
    as a channel-wise feature competition mechanism.

    Since weight/bias are zero-initialized,
    GRN starts as an identity function (output == input) at init.
    It only starts reweighting channels
    once weight/bias move away from zero during training.

    Computation is promoted to float32 for numerical stability,
    then cast back to the input dtype
    to preserve mixed-precision training contracts.
    """

    eps: float = eqx.field(static=True)
    weight: Float[Array, "channels"]  # noqa: F821
    bias: Float[Array, "channels"]  # noqa: F821

    def __init__(self, channels: int, eps: float = 1e-6):
        """
        Args:
            channels: Number of input channels (C).
            eps: Epsilon for numerical stability.
        """
        self.eps = eps
        self.weight = jnp.zeros(channels)
        self.bias = jnp.zeros(channels)

    def __call__(
        self, x: Float[Array, "channels height width"]
    ) -> Float[Array, "channels height width"]:
        """
        Forward pass for a single sample (C, H, W).
        Use jax.vmap(model)(batch) for (N, C, H, W) inputs.
        """
        dtype = x.dtype
        x_f32 = x.astype(jnp.float32)
        # Per-channel L2 norm over spatial dims: shape (C, 1, 1)
        squared_norm = jnp.sum(jnp.square(x_f32), axis=(1, 2), keepdims=True)
        is_zero = squared_norm == 0
        # Avoid sqrt'(0) in autodiff while keeping zero-channel norms exact.
        gx = jnp.sqrt(jnp.where(is_zero, 1.0, squared_norm))
        gx = jnp.where(is_zero, 0.0, gx)
        # Normalize across channels: shape (C, 1, 1)
        nx = gx / (jnp.mean(gx, axis=0, keepdims=True) + self.eps)
        out = (
            self.weight[:, None, None] * (x_f32 * nx) + self.bias[:, None, None] + x_f32
        )
        return out.astype(dtype)


@register_norm()
class LayerNorm2d(eqx.Module):
    """Layer Normalization for 2D spatial feature maps (C, H, W).

    Normalizes over the channel dimension (axis=0) at each spatial location,
    consistent with ConvNeXt-style channel normalization.

    WARNING: THIS IS NOT LIKE GroupNorm(groups=1, ...) as some papers describe!
    GroupNorm(groups=1) normalizes over spatial+channel dimensions, while this
    layer normalizes over channels only at each spatial location.

    Computation is promoted to float32 for numerical stability, then cast back
    to the input dtype to preserve mixed-precision training contracts.
    """

    eps: float = eqx.field(static=True)
    weight: Float[Array, "channels"] | None  # noqa: F821
    bias: Float[Array, "channels"] | None  # noqa: F821

    def __init__(self, channels: int, eps: float = 1e-6, affine: bool = True):
        self.eps = eps
        if affine:
            self.weight = jnp.ones(channels)
            self.bias = jnp.zeros(channels)
        else:
            self.weight = None
            self.bias = None

    def __call__(
        self, x: Float[Array, "channels height width"]
    ) -> Float[Array, "channels height width"]:
        dtype = x.dtype
        acc_dtype = jnp.promote_types(dtype, jnp.float32)
        x_acc = x.astype(acc_dtype)
        # Normalize over channel dimension: mean/var shape (1, H, W)
        mean = jnp.mean(x_acc, axis=0, keepdims=True)
        var = jnp.mean(jnp.square(x_acc - mean), axis=0, keepdims=True)
        x_norm = (x_acc - mean) * lax.rsqrt(var + self.eps)
        if self.weight is not None and self.bias is not None:
            x_norm = (
                x_norm * self.weight.astype(acc_dtype)[:, None, None]
                + self.bias.astype(acc_dtype)[:, None, None]
            )
        return x_norm.astype(dtype)


# Register built-in equinox norms — these cannot be decorated, so we insert directly.
# Collision checking is skipped here; these are canonical names owned by this module.
_NORM_REGISTRY["layernorm"] = eqx.nn.LayerNorm
_NORM_REGISTRY["rmsnorm"] = eqx.nn.RMSNorm
_NORM_REGISTRY["groupnorm"] = eqx.nn.GroupNorm
