"""Tests for meristax.core.layers.mamba."""

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import pytest

from meristax.core.layers.mamba import Mamba2Mixer, get_mixer
from meristax.core.layers.norm import RMSNormGated

KEY = jr.PRNGKey(0)
SEQLEN = 16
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
    with pytest.raises(ValueError, match="head_dim"):
        # d_inner=128 is not a multiple of 48.
        Mamba2Mixer(DIM, expand=2, head_dim=48, key=KEY)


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


def test_bfloat16_params_finite(mixer):
    """Low-precision params (A_log in bfloat16) must not cause NaN/Inf via exp."""
    mixer = eqx.tree_at(lambda m: m.A_log, mixer, mixer.A_log.astype(jnp.bfloat16))
    x = jr.normal(KEY, (SEQLEN, DIM))
    # Eager for the same reason as the low-precision input test.
    assert jnp.all(jnp.isfinite(mixer(x, key=KEY)))


@pytest.mark.parametrize(
    "kwargs, seqlen",
    [
        ({"expand": 4}, 8),
        # d_inner=128, head_dim=32 → n_heads=4.
        ({"head_dim": 32}, 32),
        # n_heads=2, n_groups=2 — valid since h % g == 0.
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


def test_get_mixer_resolves_registered_names():
    assert get_mixer("Mamba2Mixer") is Mamba2Mixer
    with pytest.raises(ValueError, match="unknown module string"):
        get_mixer("nonexistent_mixer")
