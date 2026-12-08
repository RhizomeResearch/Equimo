"""Tests for state-space scan operations."""

import jax.numpy as jnp
import jax.random as jr
import numpy as np

from meristax.core.ops import selective_scan, ssd


def _ssd_reference(x, a, b, c, initial_state):
    x, a, b, c, state = (np.asarray(t, np.float64) for t in (x, a, b, c, initial_state))
    outputs = []
    for index in range(x.shape[0]):
        state = np.exp(a[index])[:, None, None] * state + np.einsum(
            "hp,hn->hpn", x[index], b[index]
        )
        outputs.append(np.einsum("hn,hpn->hp", c[index], state))
    return np.stack(outputs), state


def _selective_scan_reference(u, delta, A, B, C, D, delta_bias):
    u, delta, A, B, C, D, delta_bias = (
        np.asarray(t, np.float64) for t in (u, delta, A, B, C, D, delta_bias)
    )
    delta = np.log1p(np.exp(delta + delta_bias[:, None]))
    state = np.zeros(A.shape)
    outputs = []
    for t in range(u.shape[1]):
        step = delta[:, t, None]
        state = np.exp(step * A) * state + step * B[None, :, t] * u[:, t, None]
        outputs.append(state @ C[:, t] + D * u[:, t])
    return np.stack(outputs, axis=1)


def test_ssd_matches_recurrent_reference_with_initial_state():
    keys = jr.split(jr.PRNGKey(0), 5)
    x = jr.normal(keys[0], (6, 2, 3))
    a = -jr.uniform(keys[1], (6, 2), minval=0.01, maxval=0.2)
    b = jr.normal(keys[2], (6, 2, 4))
    c = jr.normal(keys[3], (6, 2, 4))
    initial_state = jr.normal(keys[4], (2, 3, 4))

    actual, final_state = ssd(x, a, b, c, chunk_size=2, initial_states=initial_state)
    expected, expected_final_state = _ssd_reference(x, a, b, c, initial_state)

    assert actual.shape == x.shape
    assert final_state.shape == initial_state.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(final_state, expected_final_state, rtol=1e-5, atol=1e-5)


def test_selective_scan_matches_recurrent_reference():
    keys = jr.split(jr.PRNGKey(1), 7)
    d, n, length = 3, 4, 5
    u = jr.normal(keys[0], (d, length))
    delta = jr.normal(keys[1], (d, length))
    A = -jr.uniform(keys[2], (d, n), minval=0.5, maxval=2.0)
    B = jr.normal(keys[3], (n, length))
    C = jr.normal(keys[4], (n, length))
    D = jr.normal(keys[5], (d,))
    delta_bias = jr.normal(keys[6], (d,))

    actual = selective_scan(
        u, delta, A, B, C, D, delta_bias=delta_bias, delta_softplus=True
    )

    np.testing.assert_allclose(
        actual,
        _selective_scan_reference(u, delta, A, B, C, D, delta_bias),
        rtol=1e-5,
        atol=1e-5,
    )


def test_scans_preserve_low_precision_dtype():
    x = jnp.ones((4, 1, 2), dtype=jnp.bfloat16)
    a = jnp.full((4, 1), -0.1, dtype=jnp.bfloat16)
    b = jnp.ones((4, 1, 3), dtype=jnp.bfloat16)
    c = jnp.ones((4, 1, 3), dtype=jnp.bfloat16)

    output, final_state = ssd(x, a, b, c, chunk_size=2)

    assert output.dtype == jnp.bfloat16
    assert final_state.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(output))

    u = jnp.ones((2, 4), dtype=jnp.bfloat16)
    output = selective_scan(
        u,
        delta=jnp.full((2, 4), 0.1, dtype=jnp.bfloat16),
        A=jnp.full((2, 3), -1.0, dtype=jnp.bfloat16),
        B=jnp.ones((3, 4), dtype=jnp.bfloat16),
        C=jnp.ones((3, 4), dtype=jnp.bfloat16),
        D=jnp.ones((2,), dtype=jnp.bfloat16),
    )

    assert output.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(output))
