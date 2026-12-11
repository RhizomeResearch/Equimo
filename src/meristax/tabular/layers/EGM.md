# meristax.tabular.layers

## Overview

Building blocks for TabPFN-style in-context tabular prediction: feature preprocessing, bias-free and in-context
attention, attention blocks, column-wise induced-attention encoders, per-row column aggregation, label embeddings, and
decoders. Each layer family has its own name-keyed registry, and every family registration is mirrored into a shared
tabular layer registry.

## Interface

- Registries \[registry.py:register_layer, registry.py:get_layer\]: `register_layer` adds to `_LAYER_REGISTRY`;
  `get_layer` resolves tabular names first, then falls back to `meristax.core.layers.get_layer`. Importing the tabular
  layers does not change the core norm registry.
- `TabularRMSNorm(dim, eps=_NORM_EPS)`: `eqx.nn.RMSNorm` with `use_bias=False` (a scale and no shift, as TabPFN v3's
  `nn.RMSNorm`, tabpfn 10.3.0 `tabpfn_v3.py` lines 521-537), registered in the tabular `_LAYER_REGISTRY` as
  `"tabularrmsnorm"` (not in the core norm registry); it holds only `weight` [blocks.py:TabularRMSNorm].
- The blocks, `ColumnAggregator` and `TabPFN` resolve `norm_layer` through `get_layer` (tabular `_LAYER_REGISTRY` first,
  then `meristax.core.layers.get_layer`), so a norm registered (or force-re-registered) with `register_layer` is what
  they build [registry.py:get_layer].
- Family registries, each a `register_*(name=None, force=False)` / `get_*(module)` pair: `register_attn` / `get_attn`
  [attention.py:register_attn, attention.py:get_attn]; `register_attn_block` / `get_attn_block`
  [blocks.py:register_attn_block, blocks.py:get_attn_block]; `register_decoder` / `get_decoder` and `register_embedding`
  / `get_embedding` \[decoder.py:register_decoder, decoder.py:get_decoder, decoder.py:register_embedding,
  decoder.py:get_embedding\]; `register_preprocessor` / `get_preprocessor` \[preprocessing.py:register_preprocessor,
  preprocessing.py:get_preprocessor\].
- Attention \[attention.py\]:
  - `SoftmaxScaling(num_heads, head_dim, hidden_dim=64, *, key, act_layer="exactgelu")`: input-dependent query scaling
    `q * base_mlp(log n) * (1 + tanh(query_mlp(q)))` [attention.py:SoftmaxScaling].
  - `Attention(dim, num_heads, *, key, head_dim=None, implementation="xla")`: bias-free self-attention with
    `cross(q_tokens, kv_tokens, rope=None)` and optional rotary embedding [attention.py:Attention].
  - `CrossAttention(...)(q_tokens, kv_tokens)` with optional `SoftmaxScaling` [attention.py:CrossAttention].
  - `InContextAttention(..., num_kv_heads_test=None)(x, n_train)` [attention.py:InContextAttention].
  - `Attention.cross`, `CrossAttention`, `InContextAttention`, both built-in label embeddings, and both built-in
    decoders take keyword-only `key=None` and `inference=None`, which reach only projections replaced by layers that
    need them (`meristax.core.layers._apply`). The blocks pass their attention subkey, and `TabPFN` derives the
    label-embedding keys with `site_key` in `_context_tokens` and the decoder key in `__call__`, always passing both
    `key` and `inference` [attention.py:\_to_heads] [../models/tabpfn.py:TabPFN.\_context_tokens]
    [../models/tabpfn.py:TabPFN.\_\_call\_\_].
  - A label embedding registered with `register_embedding` is built as `cls(num_outputs, width, *, key)`, with
    `width=dim` for the column stage and `dim * num_cls_tokens` for the context stage, and called as
    `embedding(y, *, key, inference)`. A decoder registered with `register_decoder` is built as
    `cls(num_outputs, dim * num_cls_tokens, *, key, head_dim, num_heads, use_softmax_scaling, scaling_mlp_hidden_dim, mlp_ratio, act_layer)`
    and called as `decoder(train, test, targets, n_train, *, key, inference)`. Both must accept `key` (`None` only when
    the model got none) and `inference` and forward them to any layer that may be replaced
    [decoder.py:register_embedding, decoder.py:register_decoder].
- Blocks [blocks.py], all pre-norm with `DropPathAdd` residuals and a bias-free shared `Mlp`:
  `CrossAttentionBlock(q_tokens, kv_tokens)`, `AttentionBlock(x, rope=None)` plus
  `forward_cross(q_tokens, kv_tokens, rope)`, `InContextAttentionBlock(x, n_train=...)`,
  `InducedAttentionBlock(x, n_train=...)` (requires `num_inducing_points`) \[blocks.py:CrossAttentionBlock,
  blocks.py:AttentionBlock, blocks.py:InContextAttentionBlock, blocks.py:InducedAttentionBlock\].
- Encoders \[blocks.py\]: `FeatureDistributionEncoder(dim, num_heads, depth, *, key, num_inducing_points=128, ...)` maps
  `(rows, columns, dim)` by running a `BlockChunk` of `InducedAttentionBlock` per column
  [blocks.py:FeatureDistributionEncoder];
  `ColumnAggregator(dim, num_heads, depth, *, key, num_cls_tokens=4, use_rope=True, rope_base=100_000.0, ...)` maps
  `(rows, columns, dim)` to `(rows, num_cls_tokens, dim)` [blocks.py:ColumnAggregator]. Random
  `InducedAttentionBlock.inducing_vectors` and `ColumnAggregator.cls_tokens` start from `normal(0, 0.02)`, as TabPFN
  v3's absolute-bound `trunc_normal_(std=0.02)` (tabpfn 10.3.0 `tabpfn_v3.py` lines 1400 and 1607)
  [blocks.py:InducedAttentionBlock] [blocks.py:ColumnAggregator]. Random init otherwise follows TabPFN v3 (tabpfn 10.3.0
  `tabpfn_v3.py`): `Attention`, `CrossAttention` and `InContextAttention` draw q, k and v from `xavier_uniform` and zero
  the out-projection (lines 855-858, 904-907, 964-965, 975-976) [attention.py:\_projections]; the blocks' bias-free
  `Mlp` starts with a zero `fc2` (lines 719-736) [blocks.py:\_mlp], so every block is the identity at init;
  `SoftmaxScaling` zeroes `query_mlp`'s output weight and bias (lines 776-778) [attention.py:SoftmaxScaling].
- Embeddings and decoders \[decoder.py\]: `LabelEmbedding(num_classes, dim, *, key)` for integer labels, whose rows
  start orthonormal (the QR factor of a Gaussian `(dim, min(num_classes, dim))` matrix) and continue with unit-norm
  Gaussian rows when `num_classes > dim`, as TabPFN v3's `TrainableOrthogonalEmbedding` (lines 686-716)
  [decoder.py:LabelEmbedding.\_\_init\_\_], `LinearLabelEmbedding(num_outputs, dim, *, key)` for scalar targets,
  `AttentionDecoder(num_classes, dim, *, key, head_dim=64, num_heads=6, use_softmax_scaling=True, ...)` returning
  test-row log-probabilities, and `RegressionDecoder(num_outputs, dim, *, key, mlp_ratio=2.0, ...)` returning test-row
  bucket logits \[decoder.py:LabelEmbedding, decoder.py:LinearLabelEmbedding, decoder.py:AttentionDecoder,
  decoder.py:RegressionDecoder\].
- Regression decoding \[decoder.py\]: `regression_borders(num_buckets)` returns the fixed TabPFN-3 borders,
  `(num_buckets + 1,)` float32 in z-scored target space [decoder.py:regression_borders];
  `bar_distribution_mean(logits, borders)`, `bar_distribution_quantile(logits, q, borders)`, and
  `bar_distribution_mode(logits, borders)` map bucket logits `(..., num_buckets)` to values `(...)`
  [decoder.py:bar_distribution_mean, decoder.py:bar_distribution_quantile, decoder.py:bar_distribution_mode].
- `Preprocessor(feature_group_size=3, use_nan_indicators=True)(x, n_train)` maps `(rows, columns)` to
  `(rows, columns, feature_group_size)`, or `(rows, columns, 2 * feature_group_size)` with NaN indicators
  [preprocessing.py:Preprocessor].
- `Mlp`, `get_ffn`, `register_ffn` are re-exported from `meristax.core.layers.ffn` [\_\_init\_\_.py].
- Internal helper `_call_mlp(mlp, x, *, key=None, inference=None)` applies the shared `Mlp` over arbitrary leading axes
  [mlp.py:\_call_mlp].

## Invariants

- Tabular blocks and encoders default to `eps=_NORM_EPS = float(jnp.finfo(jnp.float32).eps)`, the epsilon PyTorch's
  `nn.RMSNorm(eps=None)` uses for float32 and lower-precision inputs, which TabPFN v3 builds its norms with (tabpfn
  10.3.0 `tabpfn_v3.py` lines 1705-1710); float64 inputs keep the float32 epsilon, unlike torch's float64 opmath path
  [blocks.py:\_NORM_EPS]. Tabular blocks and encoders default to `norm_layer="tabularrmsnorm"`, so their norms hold only
  `weight`, as upstream's `nn.RMSNorm` does (lines 521-537); the published checkpoints store only the norm weight
  [blocks.py:TabularRMSNorm].
- Family registration checks collisions in both the family registry and `_LAYER_REGISTRY` before writing either, so a
  rejected registration leaves both unchanged; `force=True` overrides [registry.py:\_register_module].
- Attention layers require `head_dim * num_heads == dim` (`ValueError` otherwise) and validate `implementation` with
  `_check_implementation` [attention.py:Attention.\_\_init\_\_]. `implementation="cudnn"` routes to
  `meristax.core.layers.attention._fused_attention` [attention.py:\_scaled_dot_product_attention].
- On the XLA path, attention scores accumulate in at least float32
  (`preferred_element_type=promote_types(result_type(q, k), float32)`, so float64 stays float64) before
  `jax.nn.softmax`, and probabilities are cast back to the value dtype; fewer KV heads than query heads are repeated
  [attention.py:\_scaled_dot_product_attention].
- `AttentionDecoder` uses `meristax.core.ops.softmax` on scores accumulated in at least float32, averages probabilities
  over heads and sums their mass per class in that precision, and casts the final log probabilities to the query dtype.
  It computes `log(clip(probs, 1e-5) + 3e-5)` [decoder.py:AttentionDecoder.\_\_call\_\_].
- `regression_borders` ports upstream `_spline_based_regression_borders`: float64 `np.interp` over the v2.5 reference
  points (x scaled by `num_buckets / 5000`, antisymmetric around index `num_buckets / 2`, ends at ±128), cast to
  float32, so it bit-matches the upstream buffer; `num_buckets < 1` raises `ValueError` [decoder.py:regression_borders].
  The bar-distribution decoders promote logits and borders to at least float32 before `meristax.core.ops.softmax`,
  return that dtype, raise `ValueError` unless `borders` is 1D and `logits.shape[-1] == len(borders) - 1`, and take no
  temperature. `bar_distribution_mean` replaces the outer bucket centres with half-normal tail means
  `borders[1] - w0 * sqrt(2/pi) / Phi^-1(0.75)` and `borders[-2] + w_last * sqrt(2/pi) / Phi^-1(0.75)` (upstream
  `FullSupportBarDistribution.mean`); `bar_distribution_quantile` uses the first bucket whose CDF reaches `q` (torch
  `searchsorted(side='left')`, clipped to the last bucket) and interpolates linearly inside it (upstream
  `BarDistribution.icdf`); `bar_distribution_mode` returns the centre of the highest-density bucket
  [decoder.py:bar_distribution_mean, decoder.py:bar_distribution_quantile, decoder.py:bar_distribution_mode].
- Training rows are the leading `n_train` rows: `InContextAttention` builds keys and values only from `x[:n_train]`;
  with `num_kv_heads_test` set, test rows attend through only the first `num_kv_heads_test` KV heads
  [attention.py:InContextAttention.\_\_call\_\_]. `InducedAttentionBlock` summarizes only training rows into inducing
  vectors [blocks.py:InducedAttentionBlock.\_\_call\_\_].
- `Preprocessor` computes imputation means, standardization statistics and the denominator epsilon in at least float32
  using training rows only (sample std, `ddof=1`, std of 1 for a single training row or zero-variance columns), clips to
  `[-100, 100]`, rounds normalized values to the input's float dtype, and stacks `feature_group_size` column copies,
  copy `i` rolled with `jnp.roll(x, -(2**i), axis=1)` for `i` in `range(feature_group_size)` (shifts 1, 2, 4, ..., so no
  unshifted copy is kept); NaN/+inf/-inf indicators use values `-2`, `2`, `4` and are rolled and appended the same way
  [preprocessing.py:Preprocessor.\_\_call\_\_].
- `SoftmaxScaling` always runs its MLPs with `inference=True` [attention.py:SoftmaxScaling.\_\_call\_\_].
- The attention blocks accept `key=None` by returning `None` subkeys; otherwise keys are split with `split_for_mode`
  [src/meristax/core/\_prng.py:split_optional_key]. With a `None` key outside inference, a `drop_path` rate strictly
  between 0 and 1 makes `DropPathAdd` raise `RuntimeError`
  [src/meristax/core/layers/dropout.py:DropPathAdd.\_\_call\_\_]. `_call_mlp` replaces a `None` key with `jr.PRNGKey(0)`
  unless `inference=True` [mlp.py:\_call_mlp, src/meristax/core/\_prng.py:default_key_for_mode]; the blocks build their
  MLPs with `dropout_rate=0.0`, so that key does not affect their output \[blocks.py:CrossAttentionBlock,
  blocks.py:AttentionBlock, blocks.py:InContextAttentionBlock\].
- `FeatureDistributionEncoder.__call__` and `ColumnAggregator.__call__` take a required keyword `key`; it may be `None`
  only under `inference=True` (`ValueError` otherwise), because `BlockChunk` and `ColumnAggregator._row` split it with
  `split_for_mode` \[blocks.py:FeatureDistributionEncoder.\_\_call\_\_, blocks.py:ColumnAggregator.\_row,
  src/meristax/core/layers/generic.py:BlockChunk.\_\_call\_\_\]. Under `jax.vmap`, `FeatureDistributionEncoder` folds
  the column index and `ColumnAggregator` the row index into the key with `fold_in_for_mode`, so outside static
  inference each column or row draws its own drop-path decisions and dropout masks; with `inference=True` or a `None`
  key the key passes unchanged and outputs are as before \[blocks.py:FeatureDistributionEncoder.\_\_call\_\_,
  blocks.py:ColumnAggregator.\_\_call\_\_, src/meristax/core/\_prng.py:fold_in_for_mode\].
- `ColumnAggregator` requires `depth >= 1`; its last layer is a cross-attention readout from the learned CLS tokens
  [blocks.py:ColumnAggregator.\_\_init\_\_, blocks.py:ColumnAggregator.\_row].
- `LinearLabelEmbedding` ignores `num_outputs`; `RegressionDecoder` ignores train embeddings, targets, and `n_train`
  [decoder.py:LinearLabelEmbedding, decoder.py:RegressionDecoder.\_\_call\_\_].
- `AttentionDecoder` and `RegressionDecoder` discard extra keywords. `AttentionDecoder` therefore drops the `mlp_ratio`
  and `act_layer` that `TabPFN` passes, and its `SoftmaxScaling` always uses the default `exactgelu`
  \[decoder.py:AttentionDecoder.\_\_init\_\_, decoder.py:RegressionDecoder.\_\_init\_\_,
  src/meristax/tabular/models/tabpfn.py:TabPFN.\_\_init\_\_\].

## Side Effects

- Importing the modules registers every decorated class in its family registry and in `_LAYER_REGISTRY`; the encoders
  `FeatureDistributionEncoder` and `ColumnAggregator` go only into `_LAYER_REGISTRY` via `register_layer`
  [blocks.py:FeatureDistributionEncoder, blocks.py:ColumnAggregator]. No I/O.

## Verification

- Run: `devenv shell -- uv run pytest tests/tabular/test_layers.py -q`
