"""Tests for meristax.core.layers.dropout."""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from meristax.core.layers.dropout import (
    DropPath,
    DropPathAdd,
    get_dropout,
)

# Shared fixtures

KEY = jr.PRNGKey(0)
SHAPE = (16, 64)  # (seqlen, dim) — typical token tensor


# DropPath


class TestDropPath:
    def test_output_shape(self):
        layer = DropPath(p=0.5)
        x = jr.normal(KEY, SHAPE)
        assert layer(x, key=KEY).shape == SHAPE

    def test_p_zero_acts_as_inference(self):
        """p=0 must disable dropout even without inference=True."""
        layer = DropPath(p=0.0)
        x = jr.normal(KEY, SHAPE)
        assert jnp.array_equal(layer(x, key=KEY), x)

    def test_stored_inference_true_passthrough(self):
        """Module-level inference=True must disable dropout."""
        layer = DropPath(p=0.9, inference=True)
        x = jr.normal(KEY, SHAPE)
        assert jnp.array_equal(layer(x), x)

    def test_call_inference_overrides_stored(self):
        """Call-time inference=True overrides stored inference=False."""
        layer = DropPath(p=0.9, inference=False)
        x = jr.normal(KEY, SHAPE)
        assert jnp.array_equal(layer(x, key=KEY, inference=True), x)

    def test_key_required_in_train_mode(self):
        layer = DropPath(p=0.5)
        x = jr.normal(KEY, SHAPE)
        with pytest.raises(RuntimeError, match="requires a key"):
            layer(x, inference=False)

    def test_output_finite(self):
        layer = DropPath(p=0.5)
        x = jr.normal(KEY, SHAPE)
        assert jnp.all(jnp.isfinite(layer(x, key=KEY)))

    @pytest.mark.parametrize("shape", (SHAPE, (32, 8, 8)), ids=("tokens", "chw"))
    def test_drops_whole_example(self, shape):
        """Inputs are unbatched, so stochastic depth keeps or drops the entire example."""
        layer = DropPath(p=0.5)
        x = jnp.ones(shape)
        keys = jax.vmap(jr.PRNGKey)(jnp.arange(64))
        outputs = jax.vmap(lambda key: layer(x, key=key, inference=False))(keys)

        dropped = jnp.all(outputs == 0, axis=tuple(range(1, outputs.ndim)))
        kept = jnp.all(jnp.isclose(outputs, 2.0), axis=tuple(range(1, outputs.ndim)))
        assert jnp.all(dropped | kept)
        assert jnp.any(dropped) and jnp.any(kept)

    def test_stochastic_across_keys(self):
        """Different keys must (with overwhelming probability) produce different outputs."""
        layer = DropPath(p=0.5)
        x = jnp.ones(SHAPE)
        out1 = layer(x, key=jr.PRNGKey(1), inference=False)
        out2 = layer(x, key=jr.PRNGKey(2), inference=False)
        assert not jnp.array_equal(out1, out2)

    def test_expected_value_approximately_preserved(self):
        """With rescaling by 1/q, E[output] ≈ E[input] over many samples."""
        layer = DropPath(p=0.5)
        x = jnp.ones(SHAPE)
        keys = jax.vmap(jr.PRNGKey)(jnp.arange(500))
        outputs = jax.vmap(lambda key: layer(x, key=key))(keys)
        assert jnp.abs(jnp.mean(outputs) - 1.0) < 0.1

    @pytest.mark.parametrize(
        "dtype", (jnp.bfloat16, jnp.float16), ids=("bfloat16", "float16")
    )
    def test_low_precision_input_finite(self, dtype):
        layer = DropPath(p=0.5)
        x = jr.normal(KEY, SHAPE).astype(dtype)
        out = layer(x, key=KEY)
        assert jnp.all(jnp.isfinite(out))

    def test_p_stored_as_float(self):
        layer = DropPath(p=0.3)
        assert isinstance(layer.p, float)
        assert layer.p == pytest.approx(0.3)

    def test_jax_array_p_converted_to_float(self):
        p_arr = jnp.array([0.4])
        layer = DropPath(p=p_arr)
        assert isinstance(layer.p, float)
        assert layer.p == pytest.approx(0.4)

    def test_scalar_jax_array_p_converted_to_float(self):
        layer = DropPath(p=jnp.asarray(0.4))
        assert isinstance(layer.p, float)
        assert layer.p == pytest.approx(0.4)

    def test_p_one_drops_everything_without_key(self):
        layer = DropPath(p=1.0)
        assert jnp.array_equal(layer(jnp.ones(SHAPE)), jnp.zeros(SHAPE))

    @pytest.mark.parametrize("p", (-0.1, 1.1))
    def test_probability_out_of_range_raises(self, p):
        with pytest.raises(ValueError, match="between 0 and 1"):
            DropPath(p=p)

    def test_jax_array_p_wrong_length_raises(self):
        with pytest.raises(ValueError, match="values for p"):
            DropPath(p=jnp.array([0.1, 0.2]))

    def test_3d_input(self):
        """DropPath must handle (C, H, W) inputs."""
        layer = DropPath(p=0.5)
        x = jr.normal(KEY, (32, 8, 8))
        assert layer(x, key=KEY).shape == (32, 8, 8)


# DropPathAdd


class TestDropPathAdd:
    def test_output_shape(self):
        layer = DropPathAdd(p=0.5)
        x1 = jr.normal(KEY, SHAPE)
        x2 = jr.normal(jr.PRNGKey(1), SHAPE)
        assert layer(x1, x2, key=KEY).shape == SHAPE

    def test_p_zero_always_adds(self):
        """p=0 must always add x2 to x1."""
        layer = DropPathAdd(p=0.0)
        x1 = jr.normal(KEY, SHAPE)
        x2 = jr.normal(jr.PRNGKey(1), SHAPE)
        assert jnp.array_equal(layer(x1, x2, key=KEY), x1 + x2)

    def test_stored_inference_true_always_adds(self):
        layer = DropPathAdd(p=0.9, inference=True)
        x1 = jr.normal(KEY, SHAPE)
        x2 = jr.normal(jr.PRNGKey(1), SHAPE)
        assert jnp.array_equal(layer(x1, x2), x1 + x2)

    def test_call_inference_overrides_stored(self):
        layer = DropPathAdd(p=0.9, inference=False)
        x1 = jr.normal(KEY, SHAPE)
        x2 = jr.normal(jr.PRNGKey(1), SHAPE)
        assert jnp.array_equal(layer(x1, x2, key=KEY, inference=True), x1 + x2)

    def test_key_required_in_train_mode(self):
        layer = DropPathAdd(p=0.5)
        x1 = jr.normal(KEY, SHAPE)
        x2 = jr.normal(jr.PRNGKey(1), SHAPE)
        with pytest.raises(RuntimeError, match="requires a key"):
            layer(x1, x2, inference=False)

    def test_output_finite(self):
        layer = DropPathAdd(p=0.5)
        x1 = jr.normal(KEY, SHAPE)
        x2 = jr.normal(jr.PRNGKey(1), SHAPE)
        assert jnp.all(jnp.isfinite(layer(x1, x2, key=KEY)))

    def test_stochastic_skips_or_adds(self):
        """With p < 1 output must sometimes equal x1 and sometimes x1+x2."""
        layer = DropPathAdd(p=0.5)
        x1 = jnp.ones(SHAPE)
        x2 = jnp.ones(SHAPE)
        results = {
            "add": False,
            "skip": False,
        }
        for i in range(50):
            out = layer(x1, x2, key=jr.PRNGKey(i))
            if jnp.allclose(out, x1 + x2):
                results["add"] = True
            elif jnp.allclose(out, x1):
                results["skip"] = True
            if results["add"] and results["skip"]:
                break
        assert results["add"], "DropPathAdd never added x2"
        assert results["skip"], "DropPathAdd never skipped x2"

    @pytest.mark.parametrize(
        "dtype", (jnp.bfloat16, jnp.float16), ids=("bfloat16", "float16")
    )
    def test_low_precision_input_finite(self, dtype):
        layer = DropPathAdd(p=0.5)
        x1 = jr.normal(KEY, SHAPE).astype(dtype)
        x2 = jr.normal(jr.PRNGKey(1), SHAPE).astype(dtype)
        out = layer(x1, x2, key=KEY)
        assert jnp.all(jnp.isfinite(out))

    def test_p_stored_as_float(self):
        layer = DropPathAdd(p=0.3)
        assert isinstance(layer.p, float)
        assert layer.p == pytest.approx(0.3)

    def test_jax_array_p_converted_to_float(self):
        p_arr = jnp.array([0.4])
        layer = DropPathAdd(p=p_arr)
        assert isinstance(layer.p, float)
        assert layer.p == pytest.approx(0.4)

    def test_scalar_jax_array_p_converted_to_float(self):
        layer = DropPathAdd(p=jnp.asarray(0.4))
        assert isinstance(layer.p, float)
        assert layer.p == pytest.approx(0.4)

    def test_p_one_always_skips_without_key(self):
        layer = DropPathAdd(p=1.0)
        x1 = jnp.ones(SHAPE)
        x2 = jnp.full(SHAPE, 2.0)
        assert jnp.array_equal(layer(x1, x2), x1)

    @pytest.mark.parametrize("p", (-0.1, 1.1))
    def test_probability_out_of_range_raises(self, p):
        with pytest.raises(ValueError, match="between 0 and 1"):
            DropPathAdd(p=p)

    def test_jax_array_p_wrong_length_raises(self):
        with pytest.raises(ValueError, match="values for p"):
            DropPathAdd(p=jnp.array([0.1, 0.2]))


# get_dropout


class TestGetDropout:
    def test_string_resolution_droppath(self):
        assert get_dropout("droppath") is DropPath

    def test_string_resolution_droppathadd(self):
        assert get_dropout("droppathadd") is DropPathAdd

    def test_unknown_string_raises(self):
        with pytest.raises(ValueError, match="unknown module string"):
            get_dropout("nonexistent_dropout")
