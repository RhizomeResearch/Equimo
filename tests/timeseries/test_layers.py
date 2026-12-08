import jax.numpy as jnp
import pytest

from meristax.core.layers import Mlp, apply_rotary_qk
from meristax.timeseries import layers
from meristax.timeseries.layers import registry as timeseries_registry
from meristax.timeseries.layers.axis_attn import _time_rotary_factors


@pytest.mark.parametrize("seq_len", [3, 4])
def test_xpos_matches_upstream_rotation_and_split_scale_layout(seq_len):
    dim = 4
    q = jnp.arange(1, seq_len * dim + 1, dtype=jnp.float32).reshape(1, 1, seq_len, dim)
    k = q + 0.5
    factors = _time_rotary_factors(seq_len, dim)
    rotated_q, rotated_k = apply_rotary_qk(q, k, factors)

    positions = jnp.arange(seq_len, dtype=jnp.float32)
    frequencies = 1.0 / (10_000 ** (jnp.arange(0, dim, 2) / dim))
    angles = jnp.repeat(jnp.outer(positions, frequencies), 2, axis=-1)
    sin, cos = jnp.sin(angles), jnp.cos(angles)
    base = (jnp.arange(0, dim, 2) + 0.4 * dim) / (1.4 * dim)
    power = (positions - (seq_len - 1) // 2) / 512.0
    half_scale = base[None] ** power[:, None]
    scale = jnp.concatenate((half_scale, half_scale), axis=-1)

    def rotate(x):
        pairs = x.reshape(*x.shape[:-1], -1, 2)
        paired = jnp.stack((-pairs[..., 1], pairs[..., 0]), axis=-1).reshape(x.shape)
        return x * cos + paired * sin

    assert jnp.allclose(rotated_q, rotate(q) * scale)
    assert jnp.allclose(rotated_k, rotate(k) / scale)


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_xpos_preserves_low_precision_dtype(dtype):
    values = jnp.ones((1, 1, 4, 4), dtype=dtype)

    q, k = apply_rotary_qk(values, values, _time_rotary_factors(4, 4))

    assert q.dtype == dtype
    assert k.dtype == dtype


@pytest.fixture
def isolated_layer_registry():
    saved = dict(timeseries_registry._LAYER_REGISTRY)
    yield
    timeseries_registry._LAYER_REGISTRY.clear()
    timeseries_registry._LAYER_REGISTRY.update(saved)


def test_timeseries_layer_registry(monkeypatch, isolated_layer_registry):
    assert layers.get_layer("axisattention") is layers.AxisAttention
    assert layers.get_layer("AXISATTENTION") is layers.AxisAttention
    assert layers.get_layer("patchencoder") is layers.PatchEncoder
    assert layers.get_layer("residualmlp") is layers.ResidualMlp
    assert layers.get_layer("t0block") is layers.T0Block
    assert layers.get_layer("mlp") is Mlp
    assert layers.get_layer(layers.AxisAttention) is layers.AxisAttention

    class CustomLayer(layers.ResidualMlp):
        pass

    layers.register_layer("custom_t0_layer")(CustomLayer)
    assert layers.get_layer("custom_t0_layer") is CustomLayer
    with pytest.raises(ValueError):
        layers.register_layer("custom_t0_layer")(CustomLayer)

    class ReplacementLayer(layers.ResidualMlp):
        pass

    layers.register_layer("custom_t0_layer", force=True)(ReplacementLayer)
    assert layers.get_layer("custom_t0_layer") is ReplacementLayer

    with pytest.raises(
        ValueError,
        match="not found in the time-series layer scope",
    ) as error:
        layers.get_layer("__missing_timeseries_layer__")
    assert "axisattention" in str(error.value)
    assert "mlp" in str(error.value)

    class LocalMlp(layers.ResidualMlp):
        pass

    monkeypatch.setitem(timeseries_registry._LAYER_REGISTRY, "mlp", LocalMlp)
    assert layers.get_layer("mlp") is LocalMlp
