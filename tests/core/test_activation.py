"""Tests for meristax.core.layers.activation."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from meristax.core.layers import activation
from meristax.core.layers.activation import get_act, register_act
from meristax.core.ops import softmax


@pytest.fixture
def act_registry(monkeypatch):
    """Isolate registrations made by a test from the process-wide registry."""
    registry = dict(activation._ACT_REGISTRY)
    monkeypatch.setattr(activation, "_ACT_REGISTRY", registry)
    return registry


def test_builtin_names_resolve_to_their_functions():
    for name, expected in {
        "relu": jax.nn.relu,
        "gelu": jax.nn.gelu,
        "silu": jax.nn.silu,
        "elu": jax.nn.elu,
        "sigmoid": jax.nn.sigmoid,
        "hard_sigmoid": jax.nn.hard_sigmoid,
        "hard_swish": jax.nn.hard_swish,
        "softmax": softmax,
        "relu6": jax.nn.relu6,
    }.items():
        assert get_act(name) is expected, name
        assert get_act(name.upper()) is expected, name


def test_exactgelu_is_the_erf_gelu():
    x = np.array([-3.0, -1.0, -0.25, 0.0, 0.5, 2.0])
    expected = [v * 0.5 * (1 + math.erf(v / math.sqrt(2))) for v in x]

    np.testing.assert_allclose(
        get_act("exactgelu")(jnp.asarray(x)), expected, atol=1e-6
    )
    # The default "gelu" is the tanh approximation, which differs measurably.
    assert not np.allclose(get_act("gelu")(jnp.asarray(x)), expected, atol=1e-5)


def test_callables_pass_through_and_unknown_names_raise():
    fn = lambda x: x  # noqa: E731
    assert get_act(fn) is fn
    with pytest.raises(ValueError, match="unknown activation string"):
        get_act("nonexistent_act")


def test_register_act_names_functions_and_guards_collisions(act_registry):
    @register_act()
    def my_custom_act(x):
        return x * 2

    def raw_fn(x):
        return x + 1

    assert register_act(name="MySwish")(raw_fn) is raw_fn
    assert get_act("my_custom_act") is my_custom_act
    assert act_registry["myswish"] is raw_fn

    with pytest.raises(ValueError, match="already registered"):
        register_act(name="myswish")(my_custom_act)
    assert get_act("myswish") is raw_fn
    register_act(name="myswish", force=True)(my_custom_act)
    assert get_act("myswish") is my_custom_act
