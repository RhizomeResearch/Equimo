# Tabular models (TabPFN-3)

`meristax.tabular` implements the [TabPFN-3](https://arxiv.org/abs/2605.13986) classifier and regressor architecture in
JAX/Equinox, with converted Prior Labs checkpoints. TabPFN is an in-context learner: one forward pass reads a labelled
training set and predicts the test rows, with no gradient updates. Use this page to run the pretrained checkpoints on
your own tables, extract TabPFN row embeddings, or build a small randomly initialized model for experiments.

Meristax exposes the model core, not the upstream scikit-learn style `TabPFNClassifier` / `TabPFNRegressor`. Their
feature transforms and their ensembling over preprocessings and target transforms are not reproduced; Meristax provides
the bucket borders and bar-distribution decoders that turn regression logits into values (see
[Regression](#regression)).

## Input contract

A TabPFN model processes one unbatched dataset:

```text
model(x, y, n_train, key=None, inference=None)
```

| Argument    | Shape / type       | Meaning                                                                                                                  |
| ----------- | ------------------ | ------------------------------------------------------------------------------------------------------------------------ |
| `x`         | `(rows, columns)`  | Float features. The first `n_train` rows are the training context, the rest are test rows.                               |
| `y`         | `(rows,)`          | Integer class labels (classifier) or float targets (regressor, [standardized](#regression)). Only `y[:n_train]` is read. |
| `n_train`   | Python `int`       | Number of leading context rows. It slices arrays, so it must be static under `jax.jit`.                                  |
| `key`       | PRNG key or `None` | Optional when `inference=True`.                                                                                          |
| `inference` | Python `bool`      | `True` disables dropout and drop-path and makes the call key-free.                                                       |

Pass raw feature values. The model standardizes each column with statistics from the training rows, clips to
`[-100, 100]`, imputes `NaN` and `±inf` with the training-row column mean, and adds indicator features that record which
cells were `NaN`, `+inf`, or `-inf`. Imputation and standardization use at least float32 precision before normalized
features are rounded to the input's float dtype.

Float training targets may also contain `NaN` or `±inf`: before the label embeddings, the model replaces them with the
mean of the finite training targets (`0` if none is finite; classifiers round it up), as the TabPFN-3 forward does. In
that case, compute the regression standardization statistics over the finite training targets only, for example
`finite = jnp.isfinite(y_train)` and then `y_train[finite].mean()` / `y_train[finite].std()`, or `jnp.where`-masked sums
divided by `finite.sum()` under `jax.jit`. `jnp.nanmean` and `jnp.nanstd` skip `NaN` but not `±inf`, so a single
infinite target would make every standardized target non-finite. Any `NaN` in the output becomes `0`, and `±inf` is
clamped to the largest or smallest finite value of the dtype.

| Task           | `model(...)` returns                                                                                               |
| -------------- | ------------------------------------------------------------------------------------------------------------------ |
| Classification | `(rows - n_train, num_classes)` log-probabilities (`num_classes=160`)                                              |
| Regression     | `(rows - n_train, num_buckets)` raw bucket logits (`num_buckets=5000`); decode them with `meristax.tabular.layers` |

## Classify with a small offline model

`TabPFN(*, num_classes=160, num_buckets=5000, task_type="classification", dim=128, depths=(3, 3, 24), num_heads=(8, 8, 8), ..., key)`
accepts the same overrides through every factory. This small classifier runs in well under a second on CPU. Labels must
be integers in `[0, num_classes)`. Random weights follow TabPFN v3's init, which zeroes every attention out-projection
and feed-forward output layer, so a freshly built model's blocks start as the identity and its predictions do not yet
depend on the features.

```python
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.tabular.models as mxtm

key = jr.PRNGKey(0)
model = mxtm.tabpfn_v3_classifier_default(
    num_classes=4,
    dim=16,
    depths=(1, 1, 1),
    num_heads=(2, 2, 2),
    num_inducing_points=4,
    num_cls_tokens=2,
    decoder_head_dim=8,
    decoder_num_heads=2,
    key=key,
)

x = jr.normal(jr.PRNGKey(1), (12, 5))  # 8 training rows + 4 test rows
x = x.at[2, 3].set(jnp.nan)  # missing values are allowed
y_train = jnp.array([0, 1, 2, 0, 1, 2, 0, 1])
n_train = 8

predict = jax.jit(
    lambda x, y, n_train: model(x, y, n_train, inference=True),
    static_argnums=2,
)
log_probs = predict(x, y_train, n_train)
print(log_probs.shape)  # (4, 4)
```

The classifier decodes probabilities by attending from test rows to training rows and averaging their one-hot labels,
then clips them before the logarithm. Classes that never appear in `y_train` therefore receive a small positive
probability, and rows sum to slightly more than one. To predict among the `k` classes present in your data, renormalize
the first `k` columns:

```python
num_observed = 3
probs = jax.nn.softmax(log_probs[:, :num_observed], axis=-1)
predicted = jnp.argmax(probs, axis=-1)
print(probs.shape, predicted.shape)  # (4, 3) (4,)
```

Batch independent datasets of the same shape with `jax.vmap`; `n_train` stays a Python constant:

```python
xs = jr.normal(jr.PRNGKey(2), (3, 12, 5))
ys = jnp.tile(y_train, (3, 1))

batched = jax.vmap(lambda x, y: model(x, y, n_train, inference=True))(xs, ys)
print(batched.shape)  # (3, 4, 4)
```

## Regression

Regressor factories switch to a linear target embedding and an MLP decoder that returns logits over `num_buckets` target
buckets for each test row, a discretized predictive distribution. Bucket `i` covers `[borders[i], borders[i + 1]]`.
`regressor.regression_borders` gives the `num_buckets + 1` fixed TabPFN-3 borders;
`meristax.tabular.layers.regression_borders(num_buckets)` gives the same array. Upstream builds them from the same
spline and never learns them. Its checkpoints still store the spline as a buffer, and all four TabPFN-3 regressor
checkpoints match it bit for bit, so Meristax checkpoints leave it out and recompute it. The borders live in
standardized target space. Pass the training targets as `(y - y_mean) / y_std`, using the population standard deviation
plus `1e-20` as upstream `TabPFNRegressor` does. Then map the borders back with `borders * y_std + y_mean` and decode
with `bar_distribution_mean`, `bar_distribution_quantile` (`q=0.5` is the median), or `bar_distribution_mode`.

```python
from meristax.tabular.layers import bar_distribution_mean, bar_distribution_quantile

regressor = mxtm.tabpfn_v3_regressor_default(
    num_buckets=16,
    dim=16,
    depths=(1, 1, 1),
    num_heads=(2, 2, 2),
    num_inducing_points=4,
    num_cls_tokens=2,
    key=key,
)
targets = 3.0 + 2.0 * jr.normal(jr.PRNGKey(3), (n_train,))
y_mean, y_std = targets.mean(), targets.std() + 1e-20

bucket_logits = regressor(x, (targets - y_mean) / y_std, n_train, inference=True)
print(bucket_logits.shape)  # (4, 16)

logits = bucket_logits / 0.9  # upstream TabPFNRegressor's default softmax_temperature
borders = regressor.regression_borders * y_std + y_mean
mean = bar_distribution_mean(logits, borders)
median = bar_distribution_quantile(logits, 0.5, borders)
low, high = (bar_distribution_quantile(logits, q, borders) for q in (0.1, 0.9))
print(mean.shape, median.shape)  # (4,) (4,)
```

Dividing by `0.9` applies the default `softmax_temperature` of upstream `TabPFNRegressor`; drop it to decode the model's
raw distribution. The mean follows upstream `FullSupportBarDistribution`, which models the two outer buckets as
half-normal tails, and the quantiles interpolate linearly inside a bucket. The decoders compute in at least float32.
These values correspond to a single upstream estimator with an identity target transform. Upstream also preprocesses
features, ensembles over feature preprocessings and target transforms, and special-cases constant training targets (a
single unique value, where the standardized targets would all be zero). Meristax reproduces none of these.

## Row embeddings

The feature endpoints take the same arguments as `__call__` and return all rows, training and test:

| Endpoint                                                                       | Returns                                                                                              |
| ------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------- |
| `model.features(x, y, n_train)`                                                | `(rows, dim * num_cls_tokens)` context tokens before the final norm (`512` wide for the checkpoints) |
| `model.forward_features(x, y, n_train)`                                        | dict with `x_norm_train` `(n_train, ...)`, `x_norm_test`, and `x_prenorm`                            |
| `model.intermediate_features(x, y, n_train, indices=None, n_last_blocks=None)` | tuple of selected context-block outputs                                                              |

```python
out = model.forward_features(x, y_train, n_train, inference=True)
print(out["x_norm_train"].shape, out["x_norm_test"].shape)  # (8, 32) (4, 32)

last_block = model.intermediate_features(
    x, y_train, n_train, inference=True, n_last_blocks=1
)
print(last_block[0].shape)  # (12, 32)
```

## Pretrained checkpoints

Every factory lives in `meristax.tabular.models` and builds the same architecture (`dim=128`, depths `(3, 3, 24)`, 4 CLS
tokens). `pretrained=True` downloads the matching Meristax checkpoint from its `RhizomeResearch` Hub repository; the
names mirror the Prior Labs TabPFN-3 release.

| Factory                           | Task           | Checkpoint                                                   |
| --------------------------------- | -------------- | ------------------------------------------------------------ |
| `tabpfn`                          | Classification | Alias of `tabpfn_v3_classifier_default` (loads its weights). |
| `tabpfn_v3_classifier_default`    | Classification | Default TabPFN-3 classifier.                                 |
| `tabpfn_v3_classifier_binary`     | Classification | Specialized for binary tasks.                                |
| `tabpfn_v3_classifier_multiclass` | Classification | Specialized for multiclass tasks.                            |
| `tabpfn_v3_classifier_ood`        | Classification | Tuned for out-of-distribution robustness.                    |
| `tabpfn_regressor`                | Regression     | Alias of `tabpfn_v3_regressor_default` (loads its weights).  |
| `tabpfn_v3_regressor_default`     | Regression     | Default TabPFN-3 regressor.                                  |
| `tabpfn_v3_regressor_mediumdata`  | Regression     | Specialized for medium-sized datasets.                       |
| `tabpfn_v3_regressor_ood`         | Regression     | Tuned for out-of-distribution robustness.                    |
| `tabpfn_v3_regressor_timeseries`  | Regression     | Specialized for time-series regression tasks.                |

The upstream model card describes TabPFN-3 as intended for classification and regression on tables up to 1M samples and
2000 features, trained purely on synthetic tasks.

```python docs-test:network
import jax
import jax.numpy as jnp

import meristax.tabular.models as mxtm

model = mxtm.tabpfn_v3_classifier_default(pretrained=True)

x = jax.random.normal(jax.random.PRNGKey(0), (12, 5))  # (rows, columns)
y = jnp.array([0, 1, 0, 1, 0, 1, 0, 1])  # labels of the 8 training rows
n_train = 8

predict = jax.jit(
    lambda x, y, n_train: model(x, y, n_train, inference=True),
    static_argnums=2,
)
log_probs = predict(x, y, n_train)  # (4, 160)
probs = jax.nn.softmax(log_probs[:, :2], axis=-1)

regressor = mxtm.tabpfn_v3_regressor_default(pretrained=True)
bucket_logits = regressor(x, jnp.linspace(-1.0, 1.0, n_train), n_train, inference=True)  # standardize real targets
print(bucket_logits.shape)  # (4, 5000)
```

## License

The pretrained TabPFN-3 weights are released by Prior Labs under the TABPFN-3 License v1.0, a non-commercial license
that requires an attribution notice to accompany any distribution. Meristax's checkpoints are converted derivatives and
are not an official Prior Labs product. Read the bundled
[license snapshot](../LICENSES/pretrained/tabpfn-3-License-v1.0.txt) and the notice and current upstream terms in the
[pretrained-model license index](../LICENSES/pretrained/README.md#tabpfn-3) before using them. The Meristax code itself
is MIT-licensed.

## Citing TabPFN

If you use TabPFN models through Meristax, please also cite the relevant TabPFN work:

```bibtex
@misc{grinsztajn2026tabpfn3technicalreport,
  title = {TabPFN-3: Technical Report},
  author = {L{\'e}o Grinsztajn and Klemens Fl{\"o}ge and Oscar Key and Felix Birkel and Philipp Jund and Brendan Roof and Mihir Manium and Shi Bin and Hoo and Magnus B{\"u}hler and Anurag Garg and Dominik Safaric and Jake Robertson and Benjamin J{\"a}ger and Simone Alessi and Adrian Hayler and Vladyslav Moroshan and Lennart Purucker and Philipp Singer and Alan Arazi and Julien Siems and Jan Hendrik Metzen and Georg Grab and Nick Erickson and Siyuan Guo and Eliott Kalfon and Simon Bing and David Salinas and Clara Cornu and Lilly Charlotte Wehrhahn and Diana Kriuchkova and Kursat Kaya and Lydia Sidhoum and Marie Salmon and Jerry Chen and Madelon Hulsebos and Yann LeCun and Samuel M{\"u}ller and Bernhard Sch{\"o}lkopf and Sauraj Gambhir and Noah Hollmann and Frank Hutter},
  year = {2026},
  eprint = {2605.13986},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2605.13986},
}

@inproceedings{hollmann2023tabpfn,
  title = {TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second},
  author = {Noah Hollmann and Samuel M{\"u}ller and Katharina Eggensperger and Frank Hutter},
  booktitle = {International Conference on Learning Representations},
  year = {2023},
  url = {https://arxiv.org/abs/2207.01848},
}
```
