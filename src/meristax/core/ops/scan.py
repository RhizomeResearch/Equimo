# Based on the original torch pscan impl. from radarFudan:
# https://github.com/radarFudan/mamba-minimal-jax/blob/b76334404f7f1d87e47ffc1158b1bd151098d1c2/model.py
# Mamba2-related code from https://github.com/walln/scratch/blob/ab0b6b891830375b7aa64c8e46e77783b843f5ca/src/scratch/language_modeling/mamba/mamba.py#L462
import jax
import jax.numpy as jnp
from einops import einsum, rearrange, repeat
from jax import lax


# INFO: This is simply the implementation from the jimmy project (working)
#       but with batch size removed because Equinox relies on `jax.vmap`.
def selective_scan(
    u: jnp.ndarray,
    delta: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    C: jnp.ndarray,
    D: jnp.ndarray,
    delta_bias: jnp.ndarray | None = None,
    delta_softplus: bool = False,
):
    """Performs the selective scan algorithm as described in the Mamba paper.

    This function implements the classic discrete state space formula:
        x(t + 1) = Ax(t) + Bu(t)
        y(t)     = Cx(t) + Du(t)
    where B and C (and the step size delta, which is used for discretization)
    are dependent on the input x(t).

    Args:
        u (jnp.ndarray): Input tensor of shape (d, l).
        delta (jnp.ndarray): Step size tensor of shape (d, l).
        A (jnp.ndarray): State transition matrix of shape (d, n).
        B (jnp.ndarray): Input matrix of shape (n, l).
        C (jnp.ndarray): Output matrix of shape (n, l).
        D (jnp.ndarray): Direct feedthrough matrix of shape (d,).
        delta_bias (jnp.ndarray | None, optional): Bias for delta. Defaults to None.
        delta_softplus (bool, optional): Whether to apply softplus to delta. Defaults to False.

    Returns:
        jnp.ndarray: Output tensor of shape (d, l).

    References:
        [1] Mamba: Linear-Time Sequence Modeling with Selective State Spaces
        [2] The Annotated S4: run_SSM(A, B, C, u)

    Notes:
        - l: sequence length
        - d: hidden dimension
        - n: latent space dimension

    Official Implementation:
        selective_scan_ref(), https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py#L86
    """
    d_in, _ = u.shape
    delta_dtype = (
        delta.dtype if delta_bias is None else jnp.result_type(delta, delta_bias)
    )
    state_dtype = jnp.result_type(u, delta_dtype, A, B, C, D, jnp.float32)
    delta = delta.astype(state_dtype)

    if delta_bias is not None:
        delta = delta + jnp.expand_dims(delta_bias, axis=-1)
    if delta_softplus:
        delta = jax.nn.softplus(delta)

    # Discretize continuous parameters (A, B) — promote to float32 for exp stability
    deltaA = jnp.exp(einsum(delta, A.astype(state_dtype), "d l, d n -> l d n"))
    deltaB_u = einsum(
        delta, B.astype(state_dtype), u.astype(state_dtype), "d l, n l, d l -> l d n"
    )

    def scan_fn(state, token):
        decay, drive, readout = token
        state = decay * state + drive
        return state, state @ readout

    initial = jnp.zeros((d_in, A.shape[1]), dtype=state_dtype)
    _, ys = lax.scan(scan_fn, initial, (deltaA, deltaB_u, C.T))
    ys = ys.T

    y = ys + u.astype(state_dtype) * jnp.expand_dims(D, axis=-1)

    return y.astype(u.dtype)


def segsum(x: jnp.ndarray):
    """Stable segment sum calculation.

    Produces a 1-semiseperable matrix which is equivalent to a scalar SSM.

    Args:
        x (..., T): per-step log decays along the last axis.

    Returns:
        Array of shape (..., T, T) whose entry ``[i, j]`` is ``sum(x[j + 1 : i + 1])``
        for ``j <= i`` and ``-inf`` above the diagonal.
    """
    T = x.shape[-1]
    x = repeat(x, "... d -> ... d e", e=T)
    mask = jnp.tril(jnp.ones((T, T), dtype=jnp.bool_), -1)
    x = jnp.where(mask, x, 0)
    x_segsum = jnp.cumsum(x, axis=-2)
    mask = jnp.tril(jnp.ones((T, T), dtype=jnp.bool_), 0)
    x_segsum = jnp.where(mask, x_segsum, -jnp.inf)
    return x_segsum


def ssd(
    x: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    C: jnp.ndarray,
    chunk_size: int,
    initial_states: jnp.ndarray | None = None,
):
    """Structured State Space Duality (SSD).

    This function implements the SSD algorithm for computing the SSM states. It
    takes in the input tensor, A, B, and C, and returns the output tensor, y, and
    the updated SSM states. The SSD algorithm is a generalization of the SSM
    algorithm to the case where the SSM states are not scalars. It is a
    structured matrix multiplication that is equivalent to a scalar SSM.

    Args:
        x (jnp.ndarray): Input tensor of shape (l, h, p).
        A (jnp.ndarray): Per-step log decays of shape (l, h).
        B (jnp.ndarray): Input matrix of shape (l, h, n).
        C (jnp.ndarray): Output matrix of shape (l, h, n).
        chunk_size: Matrix partition size; must divide ``l``.
        initial_states: Optional state of shape (h, p, n) or (1, h, p, n).

    Returns:
        y (jnp.ndarray): Output tensor of shape (l, h, p), in ``x.dtype``.
        final_state (jnp.ndarray): Final SSM state of shape (h, p, n), in ``x.dtype``.

    Notes:
        - l: sequence length
        - h: number of heads
        - p: head dimension
        - n: state dimension

    Implementation taken from:
        https://github.com/walln/scratch/blob/ab0b6b891830375b7aa64c8e46e77783b843f5ca/src/scratch/language_modeling/mamba/mamba.py#L537
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if x.ndim != 3 or A.ndim != 2 or B.ndim != 3 or C.ndim != 3:
        raise ValueError(
            "ssd expects x=(length, heads, head_dim), A=(length, heads), "
            "and B/C=(length, heads, state_dim)."
        )
    if not (x.shape[:2] == A.shape == B.shape[:2] == C.shape[:2]):
        raise ValueError("ssd input length and head dimensions must match.")
    if B.shape != C.shape:
        raise ValueError("ssd B and C shapes must match.")
    if x.shape[0] % chunk_size != 0:
        raise ValueError(
            f"Sequence length {x.shape[0]} must be divisible by chunk_size {chunk_size}."
        )

    # Rearrange into chunks
    x, A, B, C = (
        rearrange(m, "(c l) ... -> c l ...", l=chunk_size) for m in (x, A, B, C)
    )

    A = rearrange(A, "c l h -> h c l")
    # Accumulate in float32 for exp stability
    A_cumsum = jnp.cumsum(A.astype(jnp.float32), axis=-1)

    # Compute intra-chunk state (diagonal blocks)
    L = jnp.exp(segsum(A.astype(jnp.float32)))
    Y_diag = jnp.einsum("clhn, cshn, hcls, cshp -> clhp", C, B, L, x)

    # Compute intra-chunk state - the right term of low rank factorization of the
    # off diagonal blocks; B terms
    decay_states = jnp.exp(A_cumsum[:, :, -1:] - A_cumsum)
    states = jnp.einsum("clhn, hcl, clhp -> chpn", B, decay_states, x)

    # Compute the inter-chunk SSM recurrence. Producing the correct SSM states at chunk
    # boundaries. This is the middle term of off diagonal blocks; A terms.
    state_shape = states.shape[1:]
    if initial_states is None:
        initial_states = jnp.zeros((1, *state_shape), dtype=states.dtype)
    else:
        if initial_states.shape == state_shape:
            initial_states = initial_states[None]
        elif initial_states.shape != (1, *state_shape):
            raise ValueError(
                "initial_states must have shape "
                f"{state_shape} or {(1, *state_shape)}, got {initial_states.shape}."
            )
        initial_states = initial_states.astype(states.dtype)

    states = jnp.concatenate([initial_states, states], axis=0)
    decay_chunk = jnp.exp(segsum(jnp.pad(A_cumsum[:, :, -1], ((0, 0), (1, 0)))))
    new_states = jnp.einsum("hzc, chpn -> zhpn", decay_chunk, states)
    states, final_state = new_states[:-1], new_states[-1]

    # Compute state and output conversion per chunk
    # the left term of low rank factorization of the off diagonal blocks; C terms
    state_decay_out = jnp.exp(A_cumsum)
    Y_off = jnp.einsum("clhn, chpn, hcl -> clhp", C, states, state_decay_out)

    # Add the output of intra-chunk and inter-chunk states
    Y = rearrange(Y_diag + Y_off, "c l h p -> (c l) h p")

    return Y.astype(x.dtype), final_state.astype(x.dtype)


def non_causal_linear_attn(
    x: jnp.ndarray,
    dt: jnp.ndarray,
    A: jnp.ndarray,
    B: jnp.ndarray,
    C: jnp.ndarray,
    D: jnp.ndarray,
):
    """Non-causal attention duality from the VSSD paper.

    Every head reads one state shared by all tokens, ``C @ (B^T @ (x * dt * A))``,
    plus the ``D`` skip. ``B`` and ``C`` may be ``n_groups * d_state`` wide: as in
    VSSD (YuHengsss/VSSD c10de2f, classification/models/mamba2.py L417-473), the
    groups then form one wider shared state, not one state per head group.
    """
    dtype = jnp.result_type(x, dt, A, B, C, D)
    state_dtype = jnp.result_type(dtype, jnp.float32)
    weighted = x * (dt.astype(state_dtype) * A)[..., None]
    # The shared state sums every token and can exceed the output dtype's range.
    state = jnp.matmul(
        B.T[None], weighted.swapaxes(0, 1), preferred_element_type=state_dtype
    )
    output = jnp.matmul(C[None], state, preferred_element_type=state_dtype).swapaxes(
        0, 1
    )
    return (output + x * D.astype(state_dtype)[:, None]).astype(dtype)
