# Model Merging

`meristax.finetune` merges models as plain PyTrees: weight interpolation (WiSE-FT), model soups, task vectors and their
sparsifying transforms (TIES, DARE, Model Breadcrumbs, KnOTS), and statistics-weighted merges (Fisher, RegMean). Every
function touches only floating-point array leaves and returns a new model; none of them trains or evaluates anything
except the scoring function you hand to `greedy_soup`. Use this page after fine-tuning several models from one base; to
fold PEFT wrappers into their base weights instead, see [PEFT methods](peft_methods.md).

## Setup

The examples share one tiny classifier. Its `head` field matters: merging functions recognize head leaves by a `head` or
`classifier` path part (or by a tagger, see [below](#heads-and-taggers)). The fine-tuned models are simulated by
perturbing the base weights.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft


class Classifier(eqx.Module):
    backbone: eqx.nn.MLP
    head: eqx.nn.Linear

    def __init__(self, *, key):
        backbone_key, head_key = jr.split(key)
        self.backbone = eqx.nn.MLP(16, 32, width_size=32, depth=2, key=backbone_key)
        self.head = eqx.nn.Linear(32, 4, key=head_key)

    def __call__(self, x):  # x: (16,) -> logits (4,)
        return self.head(jax.nn.gelu(self.backbone(x)))


def fake_finetune(model, key, scale=0.05):
    params, static = eqx.partition(model, eqx.is_inexact_array)
    leaves, treedef = jax.tree.flatten(params)
    keys = jr.split(key, len(leaves))
    leaves = [leaf + scale * jr.normal(k, leaf.shape) for leaf, k in zip(leaves, keys)]
    return eqx.combine(jax.tree.unflatten(treedef, leaves), static)


base = Classifier(key=jr.PRNGKey(0))
tuned_a = fake_finetune(base, jr.PRNGKey(1))
tuned_b = fake_finetune(base, jr.PRNGKey(2))
tuned_c = fake_finetune(base, jr.PRNGKey(3))

inputs = jr.normal(jr.PRNGKey(4), (64, 16))
labels = jnp.arange(64) % 4


def accuracy(model):
    logits = jax.vmap(model)(inputs)
    return float(jnp.mean(jnp.argmax(logits, axis=-1) == labels))
```

## Head handling defaults

Whether head leaves take part differs per function. Check the default before merging models whose heads were trained for
different label spaces.

| Function                                                                         | Head leaves by default                        | Option                                                  |
| -------------------------------------------------------------------------------- | --------------------------------------------- | ------------------------------------------------------- |
| `interpolate_models`                                                             | kept from the base model                      | `include_head=True`, or `WiSEFTConfig(head_policy=...)` |
| `uniform_soup`                                                                   | averaged                                      | `include_head=False` keeps the first model's head       |
| `greedy_soup`                                                                    | averaged (it calls `uniform_soup`)            | none                                                    |
| `task_vector`                                                                    | zero delta, so `apply_task_vector` keeps them | `include_head=True`                                     |
| `ties_merge`, `dare_task_vector`, `breadcrumbs_task_vector`, `knots_task_vector` | follow the input task vectors                 | set on `task_vector`                                    |
| `fisher_merge`, `regmean_merge`                                                  | merged                                        | none                                                    |

## WiSE-FT interpolation

`interpolate_models` computes `(1 - alpha) * base + alpha * tuned` leaf by leaf. Head leaves keep the base values unless
`include_head=True`:

```python
wise = mxft.interpolate_models(base, tuned_a, alpha=0.5)
assert jnp.array_equal(wise.head.weight, base.head.weight)

wise_with_head = mxft.interpolate_models(base, tuned_a, alpha=0.5, include_head=True)
```

For a zero-shot base whose head differs from the fine-tuned one, `WiSEFTConfig.head_policy` chooses between `"exclude"`
(default, base head), `"use_zero_shot"`, `"use_finetuned"`, and `"interpolate_compatible"`. A config also checks that
both models have the same architecture hash:

```python
wise_ft = mxft.interpolate_models(
    base,
    tuned_a,
    config=mxft.WiSEFTConfig(alpha=0.3, head_policy="use_finetuned"),
)
assert jnp.array_equal(wise_ft.head.weight, tuned_a.head.weight)
```

[`examples/finetuning/wise_ft.py`](../../examples/finetuning/wise_ft.py) is a standalone version.

## Model soups

`uniform_soup` returns the weighted mean of every model's floating leaves, head included by default. `weights` takes
`"equal"` or one weight per model (normalized to sum to one):

```python
soup = mxft.uniform_soup([tuned_a, tuned_b, tuned_c])
weighted = mxft.uniform_soup([tuned_a, tuned_b], weights=(3.0, 1.0))
```

`greedy_soup` adds a model only when the soup's score does not get worse. It calls your `score_fn` on candidate soups
(on held-out data in practice) and returns the soup with the indices of the models it kept:

```python
greedy, kept = mxft.greedy_soup([tuned_a, tuned_b, tuned_c], accuracy)
print(kept)  # input indices of the selected models, starting with 0
```

Without a config it starts from the first model and tries the others in input order. With `mxft.GreedySoupConfig()` it
scores every model first, starts from the best one, and tries the rest in score order (the recipe of Wortsman et al.).
Pass `higher_is_better=False` for a loss.

## Task vectors

A `TaskVector` is the difference `tuned - base`, plus hashes of the base's architecture, values, and logical IDs.
`apply_task_vector` checks those hashes against the model it is applied to and adds `scale * delta`. Head deltas are
zero unless `include_head=True`:

```python
vector_a = mxft.task_vector(base, tuned_a)
vector_b = mxft.task_vector(base, tuned_b)

restored = mxft.apply_task_vector(base, vector_a)  # equals tuned_a outside the head
forgetting = mxft.apply_task_vector(base, vector_a, scale=-1.0)  # task negation
```

The merge transforms below take and return task vectors; apply the result to the base.

### TIES

`ties_merge` trims each vector to its largest-magnitude entries (`density=0.2` keeps 20 percent, counted over the whole
vector by default), elects a sign per entry by summed mass, and averages the entries that agree with it:

```python
ties = mxft.ties_merge([vector_a, vector_b], density=0.2)
ties_model = mxft.apply_task_vector(base, ties)
```

`TIESConfig(density_scope="per_tensor")` trims each tensor separately, and `final_scale` scales the merged delta.

### DARE

`dare_task_vector` drops each delta entry with probability `drop_rate` (default 0.9) and rescales the rest by
`1 / (1 - drop_rate)`. It needs exactly one randomness source: a `key`, or `DARETransform(seed=...)`. DARE is usually
combined with another merge:

```python
dare_a = mxft.dare_task_vector(vector_a, drop_rate=0.9, key=jr.PRNGKey(5))
dare_b = mxft.dare_task_vector(vector_b, config=mxft.DARETransform(drop_rate=0.9, seed=6))
dare_ties = mxft.apply_task_vector(base, mxft.ties_merge([dare_a, dare_b]))
```

### Model Breadcrumbs

`breadcrumbs_task_vector` zeroes the smallest `bottom_fraction` (default 5 percent) and largest `top_fraction` (default
1 percent) of each tensor's deltas by magnitude:

```python
crumbs = mxft.breadcrumbs_task_vector(vector_a, bottom_fraction=0.05, top_fraction=0.01)
crumbs_model = mxft.apply_task_vector(base, crumbs)
```

`apply_task_vector` checks the base hashes, so apply every vector to the original base: combine several sparsified
vectors with `ties_merge` (or add their deltas) and apply the result once.

### KnOTS

`knots_task_vector` projects the matrix deltas of several vectors onto a shared left singular basis before averaging
(KnOTS, intended for low-rank deltas such as merged LoRA updates). Non-matrix leaves are averaged:

```python
knots = mxft.knots_task_vector([vector_a, vector_b], config=mxft.KnOTSConfig(rank=8))
knots_model = mxft.apply_task_vector(base, knots)
```

`mxft.task_vector_bundle(vector, method=...)` packages a vector as an in-memory `FineTuneBundle` with its lineage. Its
delta keeps the module layout, so `save_finetune_bundle` rejects it; save the merged model with
`meristax.serialization.save_model` instead.

## Fisher merging

`fisher_merge` computes `sum(F_i * theta_i) / sum(F_i)` per entry, with one diagonal Fisher PyTree per model, shaped
like the model. Meristax does not estimate Fisher information; a common estimate is the mean squared per-example
gradient of the log-likelihood:

```python
def nll(model, x, y):
    return -jax.nn.log_softmax(model(x))[y]


def diagonal_fisher(model):
    grads = jax.vmap(lambda x, y: eqx.filter_grad(nll)(model, x, y))(inputs, labels)
    return jax.tree.map(lambda g: jnp.mean(g**2, axis=0), grads)


fisher_model = mxft.fisher_merge(
    [tuned_a, tuned_b],
    [diagonal_fisher(tuned_a), diagonal_fisher(tuned_b)],
)
```

Each Fisher tree is divided by its global L2 norm first; pass `config=mxft.FisherMergeConfig(normalize_fisher=False)` to
use the raw values. Head leaves are merged like any other.

## RegMean

`regmean_merge` solves, for every linear weight `W` (shape `(out, in)`), the least-squares merge
`(sum W_i G_i) (sum G_i + ridge * I)^-1`, where `G_i = X_i.T @ X_i` is the Gram matrix of the inputs model `i` feeds to
that layer. Each covariance PyTree is shaped like its model: an `(in, in)` matrix at every weight to merge, any leaf
elsewhere. Leaves without a matching matrix, such as biases, are averaged.

```python
def linear_inputs(model, x):
    """Inputs of backbone.layers[0..2] and head, in that order."""
    seen = []
    for layer in model.backbone.layers[:-1]:
        seen.append(x)
        x = model.backbone.activation(layer(x))
    seen.append(x)
    seen.append(jax.nn.gelu(model.backbone.layers[-1](x)))
    return seen


def covariance_tree(model):
    grams = [x.T @ x for x in jax.vmap(linear_inputs, in_axes=(None, 0))(model, inputs)]
    weights = lambda m: [*(layer.weight for layer in m.backbone.layers), m.head.weight]
    return eqx.tree_at(weights, model, grams)


regmean_model = mxft.regmean_merge(
    [tuned_a, tuned_b],
    [covariance_tree(tuned_a), covariance_tree(tuned_b)],
    ridge=1e-5,
)
```

The [calibration collectors](calibration_collectors.md) accumulate these Gram matrices in bounded memory over many
batches; their `input_covariance` artifacts can stand in for the matrices above. `RegMeanConfig` selects the solver
(`"solve"`, `"cholesky"`, `"svd"`) and makes leaves without covariances an error (`non_matrix_policy="error"`).

## Heads and taggers

Head leaves are those on a `head` or `classifier` path part. For a model whose head has another name, declare a
`parameter_tags` method on the model, or pass `tagger=`, so that the head leaves get the `head` tag (see
[selectors](selectors.md)). `interpolate_models`, `uniform_soup`, `task_vector`, and `apply_task_vector` take `tagger`.
Pass the same tagger to `task_vector` and `apply_task_vector`: the base hashes a vector records skip head leaves by that
rule, so a vector extracted with a tagger fails the hash check when applied without it.

## PEFT merges

Folding a LoRA, DoRA, IA3, VeRA, or scale/shift delta into its base layer is a different operation from merging models:
use `mxft.merge_peft(model)` or the per-method `merge_*` functions described in [PEFT methods](peft_methods.md) and
[LoRA](lora.md). To merge several PEFT fine-tunes, fold each into a plain model with `merge_peft` first, then use the
functions on this page.

## Related regularizers

Feature distillation toward the pretrained model is a training-time alternative to weight-space merging. It takes
features you capture, either as arrays or as tap dictionaries selected by `FeatureDistillationConfig.layers`
(percentages of the tap list or tap names):

```python
student_taps = {f"encoder.{i}": jr.normal(jr.PRNGKey(10 + i), (17, 32)) for i in range(4)}
teacher_taps = {name: tap + 0.1 for name, tap in student_taps.items()}

loss = mxft.feature_distillation_loss_from_taps(
    student_taps,
    teacher_taps,
    config=mxft.FeatureDistillationConfig(layers=("50%", "100%")),
)
selected = mxft.select_feature_taps(student_taps, ("encoder.3", "100%"))
```

See [regularization](regularization.md) for L2-SP, EWC, Mixout, and the other penalties.
