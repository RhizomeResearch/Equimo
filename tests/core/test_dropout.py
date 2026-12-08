"""Tests for meristax.core.layers.dropout."""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from meristax.core.layers.dropout import DropPath, DropPathAdd, get_dropout

KEY = jr.PRNGKey(0)
SHAPE = (16, 64)  # (seqlen, dim) — typical token tensor


def _drop_path(layer, x, **kwargs):
    return layer(x, **kwargs)


def _drop_path_add(layer, x, **kwargs):
    return layer(jnp.ones_like(x), x, **kwargs)


# Each case: layer class, how to call it on a branch x, its output when the branch
# is kept without rescaling, and its output when the branch is dropped.
LAYERS = pytest.mark.parametrize(
    "cls, apply, kept, dropped",
    [
        (DropPath, _drop_path, lambda x: x, jnp.zeros_like),
        (DropPathAdd, _drop_path_add, lambda x: 1 + x, jnp.ones_like),
    ],
    ids=("DropPath", "DropPathAdd"),
)


@LAYERS
def test_inference_and_zero_probability_keep_the_branch(cls, apply, kept, dropped):
    x = jr.normal(KEY, SHAPE)

    # p=0 disables dropout even outside inference and without a key.
    assert jnp.array_equal(apply(cls(p=0.0), x, inference=False), kept(x))
    assert jnp.array_equal(apply(cls(p=0.9, inference=True), x), kept(x))
    # A call-time flag overrides the stored one.
    assert jnp.array_equal(
        apply(cls(p=0.9, inference=False), x, key=KEY, inference=True), kept(x)
    )


@LAYERS
def test_training_requires_a_key_unless_everything_is_dropped(
    cls, apply, kept, dropped
):
    x = jnp.full(SHAPE, 2.0)

    with pytest.raises(RuntimeError, match="requires a key"):
        apply(cls(p=0.5), x, inference=False)
    assert jnp.array_equal(apply(cls(p=1.0), x), dropped(x))


@LAYERS
@pytest.mark.parametrize(
    "p", (0.3, jnp.array([0.4]), jnp.asarray(0.4)), ids=("float", "1d", "0d")
)
def test_probability_is_stored_as_a_python_float(cls, apply, kept, dropped, p):
    layer = cls(p=p)

    assert isinstance(layer.p, float)
    assert layer.p == pytest.approx(float(jnp.ravel(jnp.asarray(p))[0]))


@LAYERS
@pytest.mark.parametrize(
    "p, message",
    [
        (-0.1, "between 0 and 1"),
        (1.1, "between 0 and 1"),
        (jnp.array([0.1, 0.2]), "values for p"),
    ],
    ids=("negative", "above_one", "two_values"),
)
def test_invalid_probability_raises(cls, apply, kept, dropped, p, message):
    with pytest.raises(ValueError, match=message):
        cls(p=p)


@LAYERS
@pytest.mark.parametrize("shape", (SHAPE, (32, 8, 8)), ids=("tokens", "chw"))
def test_training_keeps_or_drops_the_whole_example(cls, apply, kept, dropped, shape):
    """Inputs are unbatched, so stochastic depth keeps or drops the entire example."""
    layer = cls(p=0.5)
    x = jnp.ones(shape)
    outputs = jax.vmap(lambda key: apply(layer, x, key=key, inference=False))(
        jr.split(KEY, 500)
    )

    axes = tuple(range(1, outputs.ndim))
    was_dropped = jnp.all(outputs == dropped(x), axis=axes)
    # DropPath rescales a kept branch by 1 / (1 - p); DropPathAdd adds it as is.
    scale = 2.0 if cls is DropPath else 1.0
    was_kept = jnp.all(outputs == kept(scale * x), axis=axes)
    assert jnp.all(was_dropped | was_kept)
    assert abs(float(jnp.mean(was_kept)) - 0.5) < 0.1


@LAYERS
@pytest.mark.parametrize(
    "dtype", (jnp.bfloat16, jnp.float16), ids=("bfloat16", "float16")
)
def test_low_precision_inputs_keep_their_dtype(cls, apply, kept, dropped, dtype):
    x = jr.normal(KEY, SHAPE).astype(dtype)
    layer = cls(p=0.5)
    outputs = jax.vmap(lambda key: apply(layer, x, key=key))(jr.split(KEY, 16))

    assert outputs.dtype == dtype
    assert jnp.all(jnp.isfinite(outputs))


def test_get_dropout_resolves_registered_names():
    assert get_dropout("droppath") is DropPath
    assert get_dropout("DropPathAdd") is DropPathAdd
    with pytest.raises(ValueError, match="unknown module string"):
        get_dropout("nonexistent_dropout")
