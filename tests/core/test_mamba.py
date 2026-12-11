"""Tests for meristax.core.layers.mamba."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from meristax.core.layers.mamba import Mamba2Mixer, get_mixer
from meristax.core.layers.norm import RMSNormGated

KEY = jr.PRNGKey(0)
SEQLEN = 16  # 4×4 token grid
DIM = 64  # dim=64, expand=2 → d_inner=128, head_dim=64 → n_heads=2


# Compiling a whole forward is about twice as fast as running it op by op.
_forward = eqx.filter_jit(
    lambda mixer, x, key=KEY, inference=False: mixer(x, key=key, inference=inference)
)


@pytest.fixture(scope="module")
def mixer():
    return Mamba2Mixer(DIM, key=KEY)


def test_constructor_derives_head_layout_and_initial_parameters():
    mixer = Mamba2Mixer(DIM, expand=2, head_dim=32, key=KEY)
    n_heads = (DIM * 2) // 32

    assert (mixer.d_inner, mixer.n_heads) == (DIM * 2, n_heads)
    assert mixer.A_log.shape == mixer.D.shape == mixer.dt_bias.shape == (n_heads,)
    assert jnp.all(mixer.D == 1.0)
    assert isinstance(mixer.norm, eqx.nn.LayerNorm)
    # VSSD's Mamba2 defaults: d_state=64 and a depthwise 3×3 conv over
    # x, B and C (d_inner + 2 * d_state channels).
    assert mixer.conv.weight.shape == (DIM * 2 + 2 * 64, 1, 3, 3)
    with pytest.raises(ValueError, match="head_dim"):
        # d_inner=128 is not a multiple of 48.
        Mamba2Mixer(DIM, expand=2, head_dim=48, key=KEY)
    # VSSD pads by (d_conv - 1) // 2, which keeps the grid only for odd kernels.
    with pytest.raises(ValueError, match="d_conv"):
        Mamba2Mixer(DIM, d_conv=4, key=KEY)


def test_output_ignores_key_and_inference_flag(mixer):
    """Mamba2Mixer has no stochastic ops, so neither key nor mode changes it."""
    x = jr.normal(KEY, (SEQLEN, DIM))
    out = _forward(mixer, x, jr.PRNGKey(1))

    assert out.shape == (SEQLEN, DIM)
    assert jnp.all(jnp.isfinite(out))
    assert jnp.allclose(out, _forward(mixer, x, jr.PRNGKey(2)))
    assert jnp.allclose(out, _forward(mixer, x, None, True))


@pytest.mark.parametrize(
    "dtype", (jnp.bfloat16, jnp.float16), ids=("bfloat16", "float16")
)
def test_low_precision_input_finite(mixer, dtype):
    """Low-precision inputs must not produce NaN/Inf despite exp/softplus ops."""
    x = jr.normal(KEY, (SEQLEN, DIM)).astype(dtype)
    # Eager, so every op rounds to the low-precision dtype; jit fusion could keep
    # intermediates in float32 and hide an overflow.
    assert jnp.all(jnp.isfinite(mixer(x, key=KEY)))


def test_float16_mixer_combines_large_decay_with_small_time_steps(mixer):
    # exp(12) exceeds float16 range, while softplus(-12) * exp(12) is near one.
    m = eqx.tree_at(
        lambda m: (m.A_log, m.dt_bias),
        mixer,
        (jnp.full_like(mixer.A_log, 12), jnp.full_like(mixer.dt_bias, -12)),
    )
    half = jax.tree.map(
        lambda t: t.astype(jnp.float16) if eqx.is_inexact_array(t) else t, m
    )
    x = jr.normal(KEY, (SEQLEN, DIM)).astype(jnp.float16)
    y = _forward(half, x, inference=True)
    reference = _forward(
        jax.tree.map(
            lambda t: t.astype(jnp.float32) if eqx.is_inexact_array(t) else t, half
        ),
        x.astype(jnp.float32),
        inference=True,
    )
    assert y.dtype == jnp.float16
    np.testing.assert_allclose(y.astype(jnp.float32), reference, atol=0.005, rtol=0.01)


def test_bfloat16_params_finite(mixer):
    """Low-precision params (A_log in bfloat16) must not cause NaN/Inf via exp."""
    mixer = eqx.tree_at(lambda m: m.A_log, mixer, mixer.A_log.astype(jnp.bfloat16))
    x = jr.normal(KEY, (SEQLEN, DIM))
    # Eager for the same reason as the low-precision input test.
    assert jnp.all(jnp.isfinite(mixer(x, key=KEY)))


@pytest.mark.parametrize(
    "kwargs, seqlen",
    [
        ({"expand": 4}, 4),
        # d_inner=128, head_dim=32 → n_heads=4.
        ({"head_dim": 32}, 36),
        # Two B/C groups form one 2 * d_state wide shared state.
        ({"n_groups": 2}, SEQLEN),
        # BlockChunk passes drop_path; **kwargs must absorb it.
        ({"use_bias": True, "drop_path": 0.1}, SEQLEN),
        ({"norm_layer": RMSNormGated}, SEQLEN),
    ],
    ids=("expand", "head_dim", "n_groups", "bias", "rmsnormgated"),
)
def test_configurations_and_sequence_lengths_map_tokens_to_tokens(kwargs, seqlen):
    mixer = Mamba2Mixer(DIM, d_state=16, key=KEY, **kwargs)
    x = jr.normal(KEY, (seqlen, DIM))
    out = _forward(mixer, x)

    assert out.shape == (seqlen, DIM)
    assert jnp.all(jnp.isfinite(out))
    if "norm_layer" in kwargs:
        assert isinstance(mixer.norm, RMSNormGated)


def test_rejects_non_square_token_grid(mixer):
    with pytest.raises(ValueError, match="square token grid"):
        mixer(jr.normal(KEY, (SEQLEN + 1, DIM)))


@pytest.mark.parametrize("n_groups", (1, 3))
def test_forward_matches_vssd_non_causal_ssd(n_groups):
    """Follows YuHengsss/VSSD at c10de2f, classification/models/mamba2.py
    L482-560 and L404-479 with linear_attn_duality, ssd_positve_dA and zact=False:
    a depthwise 3×3 conv over the token grid, one state shared by all tokens and
    heads weighted by dt * exp(A_log), and LayerNorm(y) * z without SiLU. With
    n_groups > 1, B and C are n_groups * d_state wide and still form that one
    state (L417, L424-427), even when the groups do not divide the heads."""
    dim, d_state, head_dim, side = 8, 4, 8, 4
    d_inner, n_heads = 2 * dim, 2
    k_mixer, k_x, k_norm_w, k_norm_b, k_d = jr.split(KEY, 5)
    mixer = Mamba2Mixer(
        dim, d_state=d_state, head_dim=head_dim, n_groups=n_groups, key=k_mixer
    )
    mixer = eqx.tree_at(
        lambda m: (m.norm.weight, m.norm.bias, m.D),
        mixer,
        (
            jr.normal(k_norm_w, (d_inner,)),
            jr.normal(k_norm_b, (d_inner,)),
            jr.normal(k_d, (n_heads,)),
        ),
    )
    x = jr.normal(k_x, (side * side, dim))
    p = lambda a: np.asarray(a, np.float64)

    zxbcdt = p(x) @ p(mixer.in_proj.weight).T
    z, xbc, dt = np.split(zxbcdt, [d_inner, zxbcdt.shape[-1] - n_heads], axis=-1)
    dt = np.logaddexp(0.0, dt + p(mixer.dt_bias))
    grid = np.pad(xbc.reshape(side, side, -1), ((1, 1), (1, 1), (0, 0)))
    weight = p(mixer.conv.weight)[:, 0]
    xbc = (
        sum(
            grid[i : i + side, j : j + side] * weight[:, i, j]
            for i in range(3)
            for j in range(3)
        ).reshape(side * side, -1)
        + p(mixer.conv.bias)[:, 0, 0]
    )
    xbc = xbc / (1 + np.exp(-xbc))
    v, b, c = np.split(xbc, [d_inner, d_inner + n_groups * d_state], axis=-1)
    v = v.reshape(-1, n_heads, head_dim)
    da = dt * np.exp(p(mixer.A_log))
    kv = np.einsum("ln,lh,lhp->hnp", b, da, v)
    y = np.einsum("ln,hnp->lhp", c, kv) + p(mixer.D)[:, None] * v
    y = y.reshape(side * side, d_inner)
    y = (y - y.mean(-1, keepdims=True)) / np.sqrt(y.var(-1, keepdims=True) + 1e-5)
    y = y * p(mixer.norm.weight) + p(mixer.norm.bias)
    expected = (y * z) @ p(mixer.out_proj.weight).T

    np.testing.assert_allclose(_forward(mixer, x), expected, rtol=1e-4, atol=1e-4)


def test_get_mixer_resolves_registered_names():
    assert get_mixer("Mamba2Mixer") is Mamba2Mixer
    with pytest.raises(ValueError, match="unknown module string"):
        get_mixer("nonexistent_mixer")
