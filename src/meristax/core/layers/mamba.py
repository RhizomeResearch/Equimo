import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from einops import rearrange
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core.layers._apply import _apply_linear
from meristax.core.layers._registry import make_get, make_register
from meristax.core.layers.norm import RMSNormGated, get_norm
from meristax.core.ops.scan import non_causal_linear_attn
from meristax.core.parameters import tagged

_MIXER_REGISTRY: dict[str, type[eqx.Module]] = {}


register_mixer = make_register(_MIXER_REGISTRY)


get_mixer = make_get(_MIXER_REGISTRY)


@register_mixer()
class Mamba2Mixer(eqx.Module):
    """Mamba2 Mixer in the non-causal State Space Duality form of VSSD [2].

    This class implements the Mamba2 [1] mixer as VSSD's ``Mamba2`` with
    ``linear_attn_duality`` and ``ssd_positve_dA``: the ``xBC`` channels go through
    a depthwise 2D convolution over the token grid, every token contributes its
    ``B``/``x`` outer product weighted by ``dt * exp(A_log)`` to one shared state,
    and the normalized output is gated by ``z`` without an activation. Tokens
    must form a square grid.

    Attributes:
        d_inner: Expanded inner dimension (dim * expand).
        n_heads: Number of SSM heads.
        head_dim: Dimension per SSM head.
        n_groups: Number of B/C groups; they widen the one shared state.
        indices_xBC: Split indices for the xBC tensor.
        in_proj: Input projection layer.
        conv: Depthwise 2D convolution over the xBC channels.
        dt_bias: Bias for the softplus time step.
        A_log: Log of the SSM state-decay matrix A.
        D: Direct skip connection per head.
        norm: Post-SSM normalization layer.
        out_proj: Output projection layer.

    Args:
        dim: Input/output token dimension.
        key: PRNG key for parameter initialisation.
        expand: Channel expansion ratio for the inner dimension.
        n_groups: Number of B/C groups. As in VSSD, every head reads one
            shared state of width ``n_groups * d_state``.
        head_dim: Dimension per SSM head.
        d_state: SSM state size.
        d_conv: Odd depthwise convolution kernel size.
        dt_min: Minimum time-step for initialisation.
        dt_max: Maximum time-step for initialisation.
        dt_init_floor: Floor for the time-step initialisation.
        A_init_range: Uniform range for A initialisation.
        use_bias: Whether to use bias in linear projections.
        conv_bias: Whether to use bias in the depthwise convolution.
        norm_layer: Normalisation class applied after the SSM. Must accept
            ``dim`` as its sole positional argument. ``RMSNormGated`` fuses
            Mamba2's ``SiLU(z)`` gate before normalizing; any standard norm
            (e.g. ``eqx.nn.LayerNorm``) is multiplied by ``z`` after
            normalizing, as VSSD does.

    Notes:
        Follows YuHengsss/VSSD at c10de2f (``classification/models/mamba2.py``).

    References:
        [1] Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality
            (https://arxiv.org/abs/2401.04054)
        [2] VSSD: Vision Mamba with Non-Causal State Space Duality
            (https://arxiv.org/abs/2407.18559)
    """

    d_inner: int = eqx.field(static=True)
    n_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    n_groups: int = eqx.field(static=True)
    indices_xBC: list[int] = eqx.field(static=True)

    in_proj: eqx.nn.Linear
    conv: eqx.nn.Conv2d
    dt_bias: Float[Array, "n_heads"] = tagged("ssm")
    A_log: Float[Array, "n_heads"] = tagged("ssm")
    D: Float[Array, "n_heads"] = tagged("ssm")
    norm: eqx.Module
    out_proj: eqx.nn.Linear

    def __init__(
        self,
        dim: int,
        *,
        key: PRNGKeyArray,
        expand: int = 2,
        n_groups: int = 1,
        head_dim: int = 64,
        d_state: int = 64,
        d_conv: int = 3,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        A_init_range: tuple[int, int] = (1, 16),
        use_bias: bool = False,
        conv_bias: bool = True,
        norm_layer: str | type[eqx.Module] = "layernorm",
        **kwargs,
    ):
        key_inproj, key_outproj, key_conv, key_randvals, key_a = jr.split(key, 5)
        norm_layer = get_norm(norm_layer)
        self.d_inner = int(dim * expand)
        if self.d_inner % head_dim != 0:
            raise ValueError("`d_inner` must be a multiple of `head_dim`.")
        if d_conv % 2 == 0:
            # VSSD pads by (d_conv - 1) // 2, which keeps the grid only for odd
            # kernels; an even one would shrink it below the gate's length.
            raise ValueError(f"`d_conv` must be odd, got {d_conv}.")
        self.n_heads = self.d_inner // head_dim
        self.head_dim = head_dim
        self.n_groups = n_groups
        self.indices_xBC = [self.d_inner, self.d_inner + n_groups * d_state]

        d_in_proj = 2 * self.d_inner + 2 * n_groups * d_state + self.n_heads
        self.in_proj = eqx.nn.Linear(
            dim,
            d_in_proj,
            use_bias=use_bias,
            key=key_inproj,
        )

        conv_dim = self.d_inner + 2 * n_groups * d_state
        self.conv = eqx.nn.Conv2d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            kernel_size=d_conv,
            groups=conv_dim,
            padding=(d_conv - 1) // 2,
            use_bias=conv_bias,
            key=key_conv,
        )

        rand_vals = jr.uniform(key_randvals, (self.n_heads,))
        dt = jnp.exp(
            rand_vals * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        )
        dt = jnp.clip(dt, min=dt_init_floor)
        self.dt_bias = dt + jnp.log(-jnp.expm1(-dt))

        A_min, A_max = A_init_range
        A = jr.uniform(key_a, (self.n_heads,), minval=A_min, maxval=A_max)
        self.A_log = jnp.log(A)

        self.D = jnp.ones(self.n_heads)

        self.norm = norm_layer(self.d_inner)
        self.out_proj = eqx.nn.Linear(
            self.d_inner, dim, use_bias=use_bias, key=key_outproj
        )

    def __call__(
        self,
        x: Float[Array, "seqlen dim"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool = False,
    ) -> Float[Array, "seqlen dim"]:
        dtype = x.dtype

        # VSSD's ssd_positve_dA negates dt * A with A = -exp(A_log), so each
        # token's contribution to the shared state is scaled by +dt * exp(A_log).
        # Promote to float32 for numerical stability in exp/softplus.
        A = jnp.exp(self.A_log.astype(jnp.float32))

        zxbcdt = _apply_linear(self.in_proj, x, key=key, inference=inference, site=0)

        z, xbc, dt = jnp.split(
            zxbcdt,
            [self.d_inner, zxbcdt.shape[-1] - self.n_heads],
            axis=-1,
        )

        dt = jax.nn.softplus(dt.astype(jnp.float32) + self.dt_bias.astype(jnp.float32))

        side = math.isqrt(x.shape[0])
        if side * side != x.shape[0]:
            raise ValueError(
                f"Mamba2Mixer requires a square token grid, got {x.shape[0]} tokens "
                "(not a perfect square)."
            )
        xbc_conv = rearrange(
            self.conv(rearrange(xbc, "(h w) d -> d h w", h=side, w=side)),
            "d h w -> (h w) d",
        )
        xbc_silu = jax.nn.silu(xbc_conv)

        # split the conv output into the SSM inputs
        x_inner, B, C = jnp.split(xbc_silu, self.indices_xBC, axis=-1)

        x_inner = rearrange(x_inner, "l (h p) -> l h p", p=self.head_dim)

        y = non_causal_linear_attn(
            x_inner,
            dt=dt.astype(dtype),
            A=A.astype(dtype),
            B=B,
            C=C,
            D=self.D,
        )

        y = rearrange(y, "l h p -> l (h p)")

        if isinstance(self.norm, RMSNormGated):
            y = self.norm(y, jax.nn.silu(z))
        else:
            y = jax.vmap(self.norm)(y) * z

        y = _apply_linear(self.out_proj, y, key=key, inference=inference, site=1)

        return y
