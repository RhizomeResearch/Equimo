# Time-Series Models

> **Experimental:** The `meristax.timeseries` namespace and its public exports are outside the v3 compatibility contract
> (see the [stability policy](stability.md#explicitly-experimental-surface)). Constructor and call signatures, the raw
> tensor contract, and the Equinox PyTree structure may change in a minor release; such changes are recorded in the
> changelog.

Meristax provides the T0 patch-transformer quantile forecaster and the converted T0-alpha weights. `T0.predict()` is the
main entry point: it takes raw context arrays, applies the upstream scaling and rollout pipeline, and returns quantile
forecasts in the original value domain. The raw `model(...)` forward pass is also exposed for callers who need direct
access to the backbone, its token features, or a custom preprocessing pipeline.

## Forecast with `predict()`

`model.predict(context, horizon, quantiles=(0.1, 0.5, 0.9), future_covariates=None)` returns a `Forecast`:

| Argument            | Contract                                                                                                                                                                                               |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `context`           | Raw history shaped `[T]`, `[B, T]` (`B` independent series), or `[B, V, T]` (`B` samples of `V` target variates forecast jointly). `NaN` marks a missing value. A `[T]` context is treated as `B = 1`. |
| `horizon`           | Number of future steps, `>= 1`. Horizons longer than 1024 steps are produced by autoregressive rollout.                                                                                                |
| `quantiles`         | Requested levels, strictly ascending, unique, each in `(0, 1)`. Levels other than the native `model.quantile_levels` are interpolated.                                                                 |
| `future_covariates` | Optional `[B, F, T + horizon]` known-future covariates covering both history and horizon. `NaN` marks a missing value. They condition all targets of the same sample.                                  |

| `Forecast` field  | Value                                                                                                                                         |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `quantiles`       | float32 array `[B, horizon, Q]` for a `[T]` or `[B, T]` context, `[B, V, horizon, Q]` for a `[B, V, T]` context, in the original value domain |
| `quantile_levels` | Tuple of the requested levels, ordered like the last axis of `quantiles`                                                                      |
| `median`          | `quantiles` at level `0.5`, interpolated when `0.5` was not requested; shape `quantiles.shape[:-1]`                                           |

`predict` always runs with `inference=True` and a fixed internal key, so repeated calls give identical results. It
replaces nonfinite forecast values with `0` and requires a `patch_size` that divides 1024.

The example below uses a small randomly initialized `T0`, so its forecasts are meaningless but have the real shapes:

```python
import jax.numpy as jnp
import jax.random as jr

import meristax.timeseries.models as mxtsm

key = jr.PRNGKey(0)
model = mxtsm.T0(
    embed_dim=16,
    num_layers=3,
    num_heads=2,
    mlp_hidden_dim=32,
    patch_size=4,
    group_every_n=3,
    dropout=0.0,
    key=key,
)

series = jnp.sin(jnp.arange(48, dtype=jnp.float32) / 4)  # [T]
forecast = model.predict(series, horizon=12)
print(forecast.quantiles.shape, forecast.quantile_levels)  # (1, 12, 3) (0.1, 0.5, 0.9)
print(forecast.median.shape)  # (1, 12)

batch = jnp.stack([series, 2 * series + 1])  # [B, T]
print(model.predict(batch, horizon=12).quantiles.shape)  # (2, 12, 3)
```

Multivariate targets, missing values, and known-future covariates combine in one call:

```python
context = jnp.stack([series, jnp.cos(jnp.arange(48) / 4)])[None]  # [B=1, V=2, T=48]
context = context.at[0, 1, 10].set(jnp.nan)  # missing observation
horizon = 12
calendar = jnp.arange(48 + horizon, dtype=jnp.float32)[None, None] % 7  # [B=1, F=1, T + horizon]

forecast = model.predict(
    context,
    horizon=horizon,
    quantiles=(0.05, 0.25, 0.75, 0.95),
    future_covariates=calendar,
)
print(forecast.quantiles.shape)  # (1, 2, 12, 4)
print(forecast.median.shape)  # (1, 2, 12), interpolated between 0.25 and 0.75
```

With the pretrained T0-alpha weights:

```python docs-test:network
import jax.numpy as jnp

import meristax.timeseries.models as mxtsm

model = mxtsm.t0_alpha(pretrained=True)

history = 10 + jnp.sin(jnp.arange(256, dtype=jnp.float32) * 2 * jnp.pi / 24)
forecast = model.predict(history, horizon=48, quantiles=(0.1, 0.5, 0.9))
print(forecast.quantiles.shape)  # (1, 48, 3)
lower, median, upper = forecast.quantiles[0].T
```

## Models and weights

| Factory                                                     | Builds                              | `pretrained=True` loads |
| ----------------------------------------------------------- | ----------------------------------- | ----------------------- |
| `t0(pretrained=False, inference_mode=True, **kwargs)`       | `T0` with the default configuration | `t0_alpha` weights      |
| `t0_alpha(pretrained=False, inference_mode=True, **kwargs)` | `T0` with the default configuration | `t0_alpha` weights      |

The default configuration is `embed_dim=512`, `num_layers=24`, `num_heads=8`, `mlp_hidden_dim=2048`, `patch_size=32`,
`group_every_n=3` (every third block attends across variates, the others along time), `dropout=0.1`, and native quantile
levels `(0.1, 0.25, 0.5, 0.75, 0.9)`. Pretrained builds accept no configuration overrides. Without `pretrained`, the
factories and `T0(*, ..., key)` accept overrides for a randomly initialized model.

## Raw Input Contract

The model accepts four unbatched arrays with the same `(variates, time)` shape:

| Input          | Dtype          | Contract                                                                                                                                       |
| -------------- | -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `values`       | floating point | Values consumed exactly as supplied. Replace unavailable values with a finite placeholder such as zero and describe their meaning with `mask`. |
| `mask`         | integer        | Per-cell code: `0` valid, `1` padding, `2` missing, or `4` withheld for prediction. No other code is defined.                                  |
| `group_ids`    | integer        | Nonnegative sample identifier. Target and covariate rows belonging to the same sample use the same ID; negative IDs are reserved for padding.  |
| `variate_type` | integer        | Per-cell role: `0` target, `1` historical covariate, or `2` known-future covariate.                                                            |

Only cells with mask `0` count as observed: the patch encoder receives `mask == 0` as a validity channel, and the
scaling statistics in `predict()` skip every other code. Code `1` additionally removes a time-attention key patch whose
cells are all padding. Codes `2` and `4` are treated identically by the backbone; `predict()` uses `2` for `NaN` inputs
and `4` for the target cells to forecast.

Multiple samples and their variates can be flattened together along the `variates` axis and separated with `group_ids`.
The role and group metadata for a patch are taken from its first cell, so each patch should not cross a group or role
boundary. Time attention is causal within a group, except that known-future covariate patches attend in both directions;
group attention mixes the variates that share a group ID.

Do not pass NaNs directly to the backbone. `predict()` replaces NaNs with zero and marks the corresponding cells as
missing before the forward pass.

## Scaling and Forecasting Boundary

The pretrained checkpoint was trained behind an upstream forecasting pipeline. `T0.predict()` applies that pipeline.
Callers using the raw backbone directly must reproduce these steps around `model(...)`:

- target and historical rows use causal running location and scale statistics;
- known-future covariates use per-row global statistics;
- standardized values receive an `arcsinh` transform;
- decoded quantiles are inverse-transformed back to the original value domain;
- requested non-native quantiles are interpolated;
- target/withheld horizon cells are selected from the raw output; and
- horizons longer than the direct prediction window use autoregressive rollout.

`T0.predict()` performs those operations for raw context arrays and returns finite forecasts in the original value
domain. Direct `model(...)` calls still consume values as-is and return quantiles in the supplied domain. The native
quantile levels are available as `model.quantile_levels`. Each forecast window is compiled. For repeated calls at a
fixed horizon and quantile grid, use `eqx.filter_jit(T0.predict)` and pass the model as the first argument. This
compiles the entire rollout and returns a `Forecast` with static quantile levels.

## Padding, Outputs, and Features

For `V` variates, input length `T`, patch size `P`, and `Q` native quantiles, the forward pass
`model(values, mask, group_ids, variate_type, *, key=None, inference=None)` returns:

```text
(V, ceil(T / P), P, Q)
```

Quantiles are ordered like `model.quantile_levels` and are monotonically nondecreasing along the final axis. T0
left-pads all four inputs to a multiple of `P`. The raw output therefore includes positions for that leading padding.
Flatten the patch axes and discard the same number of leading cells to align the output with the original input. This
example reuses the small model from above, with `T = 7` and `P = 4`:

```python
num_variates, time_length = 2, 7
values = jr.normal(jr.PRNGKey(1), (num_variates, time_length))
mask = jnp.zeros((num_variates, time_length), dtype=jnp.int8)  # VALID
group_ids = jnp.zeros((num_variates, time_length), dtype=jnp.int32)
variate_type = jnp.zeros((num_variates, time_length), dtype=jnp.int32)  # TARGET

raw_quantiles = model(values, mask, group_ids, variate_type, inference=True)
print(raw_quantiles.shape)  # (2, 2, 4, 5)

pad = (-time_length) % model.patch_size
aligned = raw_quantiles.reshape(
    num_variates,
    -1,
    len(model.quantile_levels),
)[:, pad : pad + time_length]
print(aligned.shape)  # (2, 7, 5)

tokens = model.features(values, mask, group_ids, variate_type, inference=True)
print(tokens.shape)  # (4, 16)
```

The model produces quantiles for every aligned cell. Select target cells marked `WITHHELD` (`mask == 4`) to obtain the
raw forecast horizon before applying the required inverse scaling.

`model.features(...)` returns post-normalization tokens shaped `(V * ceil(T / P), embed_dim)` in variate-major,
patch-minor order. The token sequence includes the leading padded patch when padding is required.

## Example Raw Forward Pass

This example assumes that `context_scaled` has already been transformed with checkpoint-faithful statistics. It
demonstrates the array layout and output selection, not a complete forecasting pipeline.

```python docs-test:network
import jax.numpy as jnp
import jax.random as jr

import meristax.timeseries.models as mxtsm

key = jr.PRNGKey(0)
model = mxtsm.t0_alpha(pretrained=True, key=key)

context_scaled = jnp.zeros((1, 64), dtype=jnp.float32)
horizon = 32
values = jnp.concatenate(
    (context_scaled, jnp.zeros((1, horizon), dtype=jnp.float32)),
    axis=-1,
)
mask = jnp.concatenate(
    (
        jnp.zeros_like(context_scaled, dtype=jnp.int8),  # VALID
        jnp.full((1, horizon), 4, dtype=jnp.int8),  # WITHHELD
    ),
    axis=-1,
)
group_ids = jnp.zeros(values.shape, dtype=jnp.int32)
variate_type = jnp.zeros(values.shape, dtype=jnp.int32)  # TARGET

raw_quantiles = model(
    values,
    mask,
    group_ids,
    variate_type,
    key=key,
    inference=True,
)

pad = (-values.shape[-1]) % model.patch_size
aligned = raw_quantiles.reshape(
    values.shape[0],
    -1,
    len(model.quantile_levels),
)[:, pad : pad + values.shape[-1]]
forecast_scaled = aligned[mask == 4]  # (horizon, 5), still in the scaled domain
```

For additional forecasting and preprocessing details, consult the upstream
[`tfc-t0`](https://github.com/theforecastingcompany/tfc-t0) project and
[`t0-alpha`](https://huggingface.co/theforecastingcompany/t0-alpha) model card.

## License and Attribution

Meristax's T0 implementation is a modified JAX/Equinox adaptation of Apache-2.0-licensed upstream work. The distributed
[`NOTICE`](../NOTICE) preserves the TFC, Datadog, and Chronos-2 attributions; the corresponding license is distributed
at [`LICENSES/tfc-t0-APACHE-2.0.txt`](../LICENSES/tfc-t0-APACHE-2.0.txt). The
[source-provenance audit](./licensing/t0-source-provenance.md) documents why the package retains that source-code
attribution.

The converted T0-alpha pretrained weights are a separate distribution concern. Their bundled snapshot, current upstream
license link, and last-checked date are listed in the
[pretrained-model license index](../LICENSES/pretrained/README.md#t0-alpha). Check the latest upstream terms before
using the weights because the bundled copy can become outdated.
