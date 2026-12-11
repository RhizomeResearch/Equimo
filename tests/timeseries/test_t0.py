import os
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from meristax import serialization
from meristax.catalog import model_info
from meristax.core.layers import Attention, BlockChunk, Mlp, SwiGluFused
from meristax.registry import get_model_cls
from meristax.timeseries.models import T0, Forecast, t0, t0_alpha
from meristax.timeseries.models.t0 import _T0_REGISTRY, _prepare_input
from support.hub import use_manifest
from support.init_stats import assert_normal, assert_uniform
from support.reference_cache import require_cached_variant

KEY = jr.PRNGKey(0)


def _tiny(**overrides):
    cfg = {
        "embed_dim": 16,
        "num_layers": 3,
        "num_heads": 2,
        "mlp_hidden_dim": 32,
        "patch_size": 4,
        "group_every_n": 3,
        "dropout": 0.0,
    }
    cfg.update(overrides)
    return T0(**cfg, key=KEY)


def _inputs(time=7):
    values = jr.normal(jr.PRNGKey(1), (2, time))
    mask = jnp.zeros((2, time), dtype=jnp.int8)
    groups = jnp.zeros((2, time), dtype=jnp.int32)
    types = jnp.zeros((2, time), dtype=jnp.int32)
    return values, mask, groups, types


# Models are immutable PyTrees, so the tiny model is shared across tests.
@pytest.fixture(scope="module")
def model():
    return _tiny()


def test_forward_shape_finite_and_monotonic(model):
    # Seven steps are left-padded to two patches of four.
    output = model(*_inputs(), key=KEY, inference=True)
    assert output.shape == (2, 2, 4, 5)
    assert bool(jnp.all(jnp.isfinite(output)))
    assert bool(jnp.all(jnp.diff(output, axis=-1) >= 0))


def test_fp16_quantiles_add_base_before_rounding_the_cumulative_increments(model):
    bias = jnp.tile(
        jnp.array([-60_000, 30_000, 30_000, 30_000, 30_000], jnp.float16),
        model.patch_size,
    )

    # A constant decoder isolates the monotone readout from the transformer.
    def decode(x, *, key, inference):
        return jnp.broadcast_to(bias, (*x.shape[:-1], bias.size))

    model = eqx.tree_at(lambda m: m.decoder, model, decode)
    output = eqx.filter_jit(model)(*_inputs(), inference=True)
    assert output.dtype == bias.dtype
    np.testing.assert_array_equal(
        output[0, 0, 0], [-60_000, -30_000, 0, 30_000, 60_000]
    )


def test_features_flatten_variates_and_patches(model):
    features = model.features(*_inputs(), key=KEY, inference=True)
    assert features.shape == (4, 16)
    assert bool(jnp.all(jnp.isfinite(features)))


@pytest.mark.parametrize(
    ("context", "expected_shape"),
    [
        (jnp.arange(7, dtype=jnp.float32), (1, 5, 3)),
        (jnp.arange(14, dtype=jnp.float32).reshape(2, 7), (2, 5, 3)),
        (jnp.arange(28, dtype=jnp.float32).reshape(2, 2, 7), (2, 2, 5, 3)),
    ],
    ids=["series", "batch", "batch-variates"],
)
def test_predict_context_shapes_are_deterministic(model, context, expected_shape):
    first = model.predict(context, horizon=5)
    second = model.predict(context, horizon=5)

    assert first.quantiles.shape == expected_shape
    assert first.quantiles.dtype == jnp.float32
    assert first.quantile_levels == (0.1, 0.5, 0.9)
    assert first.median.shape == expected_shape[:-1]
    assert bool(jnp.all(jnp.isfinite(first.quantiles)))
    assert jnp.array_equal(first.quantiles, second.quantiles)


def test_predict_supports_missing_values_and_future_covariates(model):
    context = jnp.arange(14, dtype=jnp.float32).reshape(1, 2, 7)
    context = context.at[0, 0, 2].set(jnp.nan)
    future = jnp.arange(24, dtype=jnp.float32).reshape(1, 2, 12)
    future = future.at[0, 1, 9].set(jnp.nan)

    forecast = model.predict(
        context,
        horizon=5,
        quantiles=(0.25, 0.75),
        future_covariates=future,
    )

    assert forecast.quantiles.shape == (1, 2, 5, 2)
    assert forecast.quantile_levels == (0.25, 0.75)
    assert forecast.median.shape == (1, 2, 5)
    assert bool(jnp.all(jnp.isfinite(forecast.quantiles)))
    assert bool(jnp.all(jnp.diff(forecast.quantiles, axis=-1) >= 0))


def test_catalog_input_dtypes_match_the_arrays_predict_feeds_the_backbone():
    values, mask, groups, types, *_ = _prepare_input(
        jnp.zeros((2, 2, 7)), jnp.zeros((2, 1, 12)), 5
    )
    descriptor = {
        item.name: item.dtype for item in model_info("timeseries/t0_alpha").inputs
    }

    assert descriptor == {
        "values": "float32",
        "mask": "int8",
        "group_ids": "int32",
        "variate_type": "int32",
    }
    assert descriptor == {
        "values": str(values.dtype),
        "mask": str(mask.dtype),
        "group_ids": str(groups.dtype),
        "variate_type": str(types.dtype),
    }


def test_forecast_interpolates_median_when_not_requested():
    forecast = Forecast(
        quantiles=jnp.asarray([[[0.0, 2.0]]], dtype=jnp.float32),
        quantile_levels=(0.25, 0.75),
    )

    assert jnp.array_equal(forecast.median, jnp.asarray([[1.0]], dtype=jnp.float32))


def test_predict_validates_public_inputs(model):
    context = jnp.arange(7, dtype=jnp.float32)

    with pytest.raises(ValueError, match="horizon must be >= 1"):
        model.predict(context, horizon=0)
    with pytest.raises(ValueError, match="quantiles must be non-empty"):
        model.predict(context, horizon=1, quantiles=())
    with pytest.raises(ValueError, match="each quantile must be in"):
        model.predict(context, horizon=1, quantiles=(0.0, 0.5))
    with pytest.raises(ValueError, match="sorted ascending without duplicates"):
        model.predict(context, horizon=1, quantiles=(0.5, 0.1))
    with pytest.raises(ValueError, match="sorted ascending without duplicates"):
        model.predict(context, horizon=1, quantiles=(0.5, 0.5))
    with pytest.raises(ValueError, match="context must be"):
        model.predict(jnp.zeros((1, 1, 1, 1)), horizon=1)
    with pytest.raises(ValueError, match="future_covariates must be"):
        model.predict(
            context,
            horizon=2,
            future_covariates=jnp.zeros((1, 1, 8)),
        )


@pytest.mark.parametrize("levels", [(0.5,), (0.25, 0.75)])
def test_predict_rolls_out_beyond_native_horizon(levels):
    model = _tiny(patch_size=512)

    context = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32)
    future = None if len(levels) == 1 else jnp.ones((1, 1, 1041), dtype=jnp.float32)
    forecast = eqx.filter_jit(lambda m, x, f: m.predict(x, 1025, levels, f))(
        model, context, future
    )
    eager = model.predict(context, 1025, levels, future)
    np.testing.assert_allclose(
        forecast.quantiles, eager.quantiles, atol=1e-5, rtol=1e-5
    )

    assert forecast.quantiles.shape == (1, 1025, len(levels))
    assert forecast.quantile_levels == levels
    assert bool(jnp.all(jnp.isfinite(forecast.quantiles)))


def test_constructor_rejects_odd_head_dimension():
    with pytest.raises(ValueError, match="embed_dim / num_heads must be even"):
        _tiny(embed_dim=6, num_heads=2)


def test_constructor_rejects_empty_quantile_levels():
    with pytest.raises(ValueError, match="quantile_levels must be a non-empty"):
        _tiny(quantile_levels=())


@pytest.mark.parametrize("quantile", [0.0, 1.0, -0.1, 1.1, float("nan")])
def test_constructor_rejects_invalid_quantile_levels(quantile):
    with pytest.raises(ValueError, match="each quantile must be in"):
        _tiny(quantile_levels=(0.5, quantile))


def test_constructor_sorts_valid_quantile_levels():
    model = _tiny(quantile_levels=(0.9, 0.1, 0.5))
    assert model.quantile_levels == (0.1, 0.5, 0.9)


def test_reuses_meristax_blocks_and_t0_pattern(model):
    assert isinstance(model.blocks[0], BlockChunk)
    assert isinstance(model.patch_encoder.projection.mlp, Mlp)
    assert isinstance(model.blocks[0].blocks[0].attn.attention, Attention)
    assert isinstance(model.blocks[0].blocks[0].ffn, SwiGluFused)
    assert [block.attention_type for block in model.blocks[0].blocks] == [
        "time",
        "time",
        "group",
    ]


def test_random_init_keeps_the_pytorch_defaults_of_tfc_t0():
    # tfc-t0 0.2.1 initializes nothing itself (t0/model/), so its layers keep
    # PyTorch v2.5.1 defaults: Linear weights and biases from
    # uniform(1 / sqrt(in_features)) (torch/nn/modules/linear.py lines 114-122),
    # embeddings from N(0, 1) (sparse.py lines 180-181) and RMSNorm scales at
    # one (t0/model/layers/norm.py line 19).
    model = _tiny(embed_dim=64, mlp_hidden_dim=128, patch_size=8)
    linears = [
        leaf
        for leaf in jax.tree.leaves(
            model, is_leaf=lambda x: isinstance(x, eqx.nn.Linear)
        )
        if isinstance(leaf, eqx.nn.Linear)
    ]
    assert len(linears) == 18
    for linear in linears:
        bound = 1 / np.sqrt(linear.in_features)
        assert_uniform(linear.weight, bound)
        assert np.abs(linear.bias).max() <= bound

    assert_normal(model.patch_encoder.type_embeddings.weight, 1.0)
    scales = [
        leaf
        for path, leaf in jax.tree_util.tree_leaves_with_path(model)
        if jax.tree_util.keystr(path).endswith("norm.w")
    ]
    assert len(scales) == 13
    assert all(np.all(scale == 1.0) for scale in scales)


def test_factory_and_registry():
    kwargs = {
        "embed_dim": 16,
        "num_layers": 3,
        "num_heads": 2,
        "mlp_hidden_dim": 32,
        "patch_size": 4,
        "key": KEY,
    }
    assert isinstance(t0(**kwargs), T0)
    assert isinstance(t0_alpha(**kwargs), T0)
    assert get_model_cls("t0", modality="timeseries") is T0
    base_cfg, variant_cfg = _T0_REGISTRY["t0_alpha"]
    assert base_cfg | variant_cfg == {
        "embed_dim": 512,
        "num_layers": 24,
        "num_heads": 8,
        "mlp_hidden_dim": 2048,
        "patch_size": 32,
        "group_every_n": 3,
        "dropout": 0.1,
        "quantile_levels": (0.1, 0.25, 0.5, 0.75, 0.9),
    }


def test_t0_pretrained_alias_loads_t0_alpha(monkeypatch):
    cfg = {
        "embed_dim": 16,
        "num_layers": 3,
        "num_heads": 2,
        "mlp_hidden_dim": 32,
        "patch_size": 4,
        "group_every_n": 3,
        "dropout": 0.0,
    }
    loaded = []

    def load_built(make, identifier, **options):
        loaded.append((identifier, options["inference_mode"]))
        return make()

    monkeypatch.setitem(_T0_REGISTRY, "t0", (cfg, {}))
    use_manifest(monkeypatch, {"t0_alpha": {}})
    monkeypatch.setattr(serialization, "_load_built", load_built)

    model = t0(pretrained=True, key=KEY)

    assert isinstance(model, T0)
    assert loaded == [("t0_alpha", True)]


@pytest.mark.parametrize("factory", [t0, t0_alpha])
def test_pretrained_variants_reject_overridden_configs(monkeypatch, factory):
    use_manifest(monkeypatch, {"t0_alpha": {}})
    with pytest.raises(ValueError, match="do not accept configuration overrides"):
        factory(pretrained=True, embed_dim=16)


@pytest.mark.live_reference_parity
def test_predict_matches_tfc_t0_alpha():
    checkpoint = os.environ.get("T0_ALPHA_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set T0_ALPHA_CHECKPOINT to the upstream T0 snapshot")
    checkpoint_path = Path(checkpoint).expanduser()
    snapshot = checkpoint_path if checkpoint_path.is_dir() else checkpoint_path.parent
    if not (snapshot / "model.safetensors").is_file():
        pytest.skip(f"upstream T0 checkpoint is missing from {snapshot}")
    require_cached_variant("t0_alpha")

    torch = pytest.importorskip("torch")
    upstream = pytest.importorskip("t0")
    rng = np.random.default_rng(7)
    context = rng.standard_normal((1, 64)).astype(np.float32)
    context[0, 5] = np.nan
    horizon = 17
    quantiles = (0.1, 0.25, 0.9)

    reference = upstream.T0Forecaster.from_pretrained(str(snapshot)).eval()
    with torch.inference_mode():
        expected = reference.predict(context, horizon=horizon, quantiles=quantiles)
    actual = t0_alpha(pretrained=True, key=KEY).predict(
        context, horizon=horizon, quantiles=quantiles
    )

    np.testing.assert_allclose(
        np.asarray(actual.quantiles),
        expected.quantiles.numpy(),
        rtol=2e-5,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        np.asarray(actual.median),
        expected.median.numpy(),
        rtol=2e-5,
        atol=2e-5,
    )
