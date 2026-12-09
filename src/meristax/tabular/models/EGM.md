# meristax.tabular.models

## Overview

Tabular model families. The package `__init__` auto-imports every sibling module and re-exports its `__all__`. The only
family today is TabPFN (v3 architecture): an in-context predictor that takes a whole dataset (training rows with labels
followed by test rows) and returns predictions for the test rows.

## Interface

- `TabPFN(*, num_classes=160, num_buckets=5000, task_type="classification", dim=128, depths=(3, 3, 24), num_heads=(8, 8, 8), ..., key)`
  \[tabpfn.py:TabPFN\]: registered as model `"tabpfn"` with `modality="tabular"`. Submodules are resolved by name from
  the tabular layer registries (`context_block`, `preprocessor_layer`, `label_embedding_layer`, `decoder_layer`).
  - `features(x, y, n_train, key=None, inference=None)` returns context tokens `(rows, dim * num_cls_tokens)`
    [tabpfn.py:TabPFN.features].
  - `intermediate_features(x, y, n_train, ..., indices=None, n_last_blocks=None)` returns selected context-block outputs
    [tabpfn.py:TabPFN.intermediate_features].
  - `forward_features(...)` returns `x_norm_train`, `x_norm_test`, `x_prenorm` [tabpfn.py:TabPFN.forward_features].
  - `__call__(x, y, n_train, ...)` returns decoder output for the test rows `x[n_train:]`, passed through
    `jnp.nan_to_num(nan=0.0)` (NaN becomes 0, ±inf becomes the dtype's finite max/min), as the TabPFN-3 forward does
    [tabpfn.py:TabPFN.\_\_call\_\_].
  - `regression_borders` property returns `meristax.tabular.layers.regression_borders(num_buckets)` for regressors and
    raises `ValueError` for classifiers; it is computed, not stored, so it adds no PyTree leaf
    [tabpfn.py:TabPFN.regression_borders].
- Custom submodule classes must accept the arguments `TabPFN` passes; `act_layer` arrives as a resolved callable and
  `norm_layer` as a resolved class \[tabpfn.py:TabPFN.\_\_init\_\_, tabpfn.py:TabPFN.features,
  tabpfn.py:TabPFN.\_\_call\_\_\]:
  - `context_block` is built by `BlockChunk` with keywords `dim` (`dim * num_cls_tokens`), `num_heads`, `mlp_ratio`,
    `num_kv_heads_test`, `scaling_mlp_hidden_dim`, `act_layer`, `norm_layer`, `eps`, `drop_path`, and `key`, and is
    called as `(x, n_train=n_train, key=..., inference=...)`.
  - `preprocessor_layer` is built with keywords `feature_group_size` and `use_nan_indicators` and called as
    `(x, n_train)`.
  - `label_embedding_layer` is built as `(num_outputs, width, key=...)` for widths `dim` and `dim * num_cls_tokens` and
    called on `y[:n_train]` after non-finite float targets are imputed (see Invariants)
    [tabpfn.py:\_impute_train_targets].
  - `decoder_layer` is built as `(num_outputs, dim * num_cls_tokens, ...)` with keywords `head_dim`, `num_heads`,
    `use_softmax_scaling`, `scaling_mlp_hidden_dim`, `mlp_ratio`, `act_layer`, and `key`, and is called as
    `(train_tokens, test_tokens, y[:n_train], n_train)`.
  - Both label embeddings and the decoder are always called with `key=` (`None` only when the model got none) and
    `inference=`, so custom layers, whether passed as classes or registered with `register_embedding` /
    `register_decoder`, must accept both; the 2.8.1 signatures `(y)` and `(train, test, targets, n_train)` raise
    `TypeError` [tabpfn.py:TabPFN.\_context_tokens, tabpfn.py:TabPFN.\_\_call\_\_].
- Factories accepting `pretrained`, `inference_mode`, `key`, and config overrides: `tabpfn`, `tabpfn_regressor`,
  `tabpfn_v3_classifier_default`, `tabpfn_v3_classifier_binary`, `tabpfn_v3_classifier_multiclass`,
  `tabpfn_v3_classifier_ood`, `tabpfn_v3_regressor_default`, `tabpfn_v3_regressor_mediumdata`,
  `tabpfn_v3_regressor_ood`, `tabpfn_v3_regressor_timeseries` [tabpfn.py:\_\_all\_\_, tabpfn.py:\_TABPFN_REGISTRY].
- Re-exported registry helpers `get_model_cls`, `register_model` from `meristax.registry` [\_\_init\_\_.py].
- Internal catalog hook `_catalog_model_variants()` describing `tabular/tabpfn_v3_classifier_default`
  [tabpfn.py:\_catalog_model_variants].

## Invariants

- Inputs are one unbatched dataset: `x` is `(rows, columns)`, `y` holds labels or targets for at least the first
  `n_train` rows, and the first `n_train` rows are the in-context training set; use `jax.vmap` over datasets
  [tabpfn.py:TabPFN, tabpfn.py:TabPFN.features].
- `n_train` must be a concrete integer, not a traced value, because it slices arrays and drives Python control flow
  [src/meristax/tabular/layers/preprocessing.py:Preprocessor.\_\_call\_\_], although the catalog lists it as an `int32`
  scalar input [tabpfn.py:\_catalog_model_variants].
- `features` and `intermediate_features` ignore extra `**kwargs`, and `forward_features` and `__call__` pass theirs to
  `features` \[tabpfn.py:TabPFN.features, tabpfn.py:TabPFN.intermediate_features, tabpfn.py:TabPFN.forward_features,
  tabpfn.py:TabPFN.\_\_call\_\_\].
- `task_type` must be `"classification"` or `"regression"`; `depths` must have exactly three entries (feature encoder,
  column aggregator, context blocks); `dim` must be divisible by the first two head counts and `dim * num_cls_tokens` by
  the third (`ValueError` otherwise) [tabpfn.py:TabPFN.\_\_init\_\_]. `num_heads` is an int or a list or tuple of
  exactly three entries; another length raises `AssertionError` [src/meristax/utils.py:to_list].
- Output width is `num_classes` for classification and `num_buckets` for regression [tabpfn.py:TabPFN.\_\_init\_\_].
- Regression logits are bucket logits over `regression_borders` in z-scored target space: pretrained regressors expect
  `y[:n_train]` standardized as `(y - mean) / (std + 1e-20)` (population std, as upstream `TabPFNRegressor`), and
  raw-space values come from decoding with `borders * y_std + y_mean`. The conversion script raises unless a regressor
  checkpoint's stored `regression_borders` equal the spline exactly \[tabpfn.py:TabPFN.regression_borders,
  models/tabpfn3.py:convert_torch_to_meristax\]. All four published regressors (default, mediumdata, ood, timeseries)
  store a 5001-entry float32 buffer that is bit-identical to `regression_borders(5000)`.
  `tests/data/tabpfn_v3_regressor_default_reference.npz` holds upstream regressor logits generated by
  `models/tabpfn3.py`, which checksum-verifies both reference checkpoints (`REFERENCE_CHECKPOINT_SHA256`).
- `eps` defaults to `meristax.tabular.layers.blocks._NORM_EPS` (float32 machine epsilon), for `TabPFN` and in
  `_TABPFN_BASE_CFG`, matching TabPFN v3's `nn.RMSNorm(eps=None)`, and `norm_layer` defaults to `"tabularrmsnorm"`
  (weight-only, resolved through `meristax.tabular.layers.registry.get_layer`); the published checkpoints store only the
  norm weight. The default classifier and regressor have upstream's 53,153,144 and 58,274,944 parameters
  (Prior-Labs/tabpfn_3 at e923ba9b) minus the 8 computed RoPE frequencies [tabpfn.py:\_TABPFN_BASE_CFG].
- Parity: the classifier fixture (seed 42, training labels covering all four classes) is checked element-wise
  (`atol=2e-6`, `rtol=0`; measured max 6e-7 on the class logits, the 156 floor logits exact). The converter's
  classification gate in `models/tabpfn3.py:TOLERANCES` is an MAE below 1e-5 over the fixture's four class logits only,
  because upstream discards logits past `n_classes_` (`classifier.py` lines 2302-2305); the live default-classifier
  conversion measures 1.9e-7. Regressors are gated at MAE 5e-5 (measured at most 6.8e-6). Only the two default
  checkpoints and the 20260506 pair exist at the pinned upstream revision, so the other six converted checkpoints were
  not re-measured on the current fixture.
- The embedding input width is `feature_group_size * 2` with NaN indicators, `feature_group_size` without
  [tabpfn.py:TabPFN.\_\_init\_\_].
- Label embeddings are added only to training rows, both before the feature encoder (per column) and before the context
  blocks [tabpfn.py:TabPFN.features].
- Before both label embeddings, `_context_tokens` replaces `NaN`/`±inf` entries of a floating `y[:n_train]` with the
  mean of its finite entries, or `0` when none is finite, accumulated in at least `float32`; classification rounds
  imputed values up with `ceil`. Integer labels pass through unchanged. This matches upstream `_prepare_y` /
  `_impute_target_nan_and_inf`. The decoder receives the raw `y[:n_train]`, as upstream's many-class decoder does
  [tabpfn.py:\_impute_train_targets, tabpfn.py:TabPFN.\_context_tokens, tabpfn.py:TabPFN.\_\_call\_\_].
- `features` and `intermediate_features` share the steps before the context blocks (preprocessor, `x_embed`, column
  label embedding, feature encoder, column aggregator, context label embedding) through the private `_context_tokens`,
  which also derives the keys: `x_embed` at site 0, the column label embedding at site 1, and the context label
  embedding at site 2 of the model key. `__call__` gives the decoder site 3 \[tabpfn.py:TabPFN.\_context_tokens,
  tabpfn.py:TabPFN.\_\_call\_\_\].
- Regressor variants switch to `linearlabelembedding`, `regressiondecoder`, and no decoder softmax scaling
  [tabpfn.py:\_TABPFN_REGRESSOR_CFG].
- `tabpfn` and `tabpfn_regressor` load the `tabpfn_v3_classifier_default` and `tabpfn_v3_regressor_default` checkpoints
  when pretrained, and `_build_tabpfn` passes `pretrained_label="TabPFN"` [tabpfn.py:\_TABPFN_PRETRAINED_IDENTIFIERS].

## Side Effects

- Importing registers `TabPFN` in the global model registry via `@register_model("tabpfn", modality="tabular")`
  [tabpfn.py:TabPFN].
- `pretrained=True` loads weights through `meristax.core.factory.build_model_variant`, which downloads the checkpoint
  [tabpfn.py:\_build_tabpfn, src/meristax/core/factory.py:build_model_variant]. The catalog notes that pretrained
  TabPFN-3 weights use the `tabpfn-3-license-v1.0` license [tabpfn.py:\_catalog_model_variants].

## Verification

- Run: `devenv shell -- uv run pytest tests/tabular/test_tabpfn.py -q`
