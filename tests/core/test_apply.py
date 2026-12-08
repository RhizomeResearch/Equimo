"""Tests for meristax.core.layers._apply: key routing to replaced vector layers."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from meristax.core.layers._apply import _apply_linear, _apply_module_last_dim
from support.jaxpr import assert_prng_free_jaxpr


class _NoiseLayer(eqx.Module):
    """A vector layer that asks its host for a key and adds noise drawn from it."""

    _needs_key = True

    def __call__(self, x, *, key=None, inference=None):
        if inference is True:
            return x
        if key is None:
            raise ValueError("no key")
        return x + jr.normal(key, x.shape)


@pytest.mark.parametrize("apply", (_apply_linear, _apply_module_last_dim))
def test_layers_that_need_a_key_get_one_per_vector_from_their_call_site(apply):
    x = jr.normal(jr.PRNGKey(0), (2, 3, 4))
    key = jr.PRNGKey(1)

    output = apply(_NoiseLayer(), x, key=key, inference=False, site=2)

    # One key per vector, split from the key folded with 2**30 + site.
    vector_keys = jr.split(jr.fold_in(key, 2**30 + 2), 6)
    noise = jax.vmap(lambda k: jr.normal(k, (4,)))(vector_keys).reshape(x.shape)
    assert jnp.array_equal(output, x + noise)
    assert not jnp.array_equal(
        output, apply(_NoiseLayer(), x, key=key, inference=False, site=3)
    )
    assert jnp.array_equal(apply(_NoiseLayer(), x, key=None, inference=True), x)
    assert_prng_free_jaxpr(
        lambda v, k: apply(_NoiseLayer(), v, key=k, inference=True), x, key
    )
    with pytest.raises(ValueError, match="no key"):
        apply(_NoiseLayer(), x, key=None, inference=False)
