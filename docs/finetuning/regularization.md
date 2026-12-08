# Regularization

`meristax.finetune` ships pure loss functions that keep a fine-tuned model close to its starting point or to a teacher:
L2-SP, EWC, Mixout, feature distillation, DELTA, adapter and task-vector norms, and AdaLoRA orthogonality. None of them
owns a training loop or an optimizer. Each returns a scalar you add to your task loss (Mixout instead resamples the
parameters before the forward pass). Use this page when full or partial fine-tuning on a small dataset drifts too far
from the pretrained model, or when you need a penalty on PEFT parameters.

## Setup: a plain JAX training step

Every example below runs the same step: `plan.combine(trainable)` rebuilds the model from the trainable partition and
the frozen leaves, the task loss and a penalty are computed on it, and `eqx.filter_value_and_grad` differentiates with
respect to the trainable leaves only. The model is a tiny random-init ViT that takes one unbatched `(3, 32, 32)` image;
`jax.vmap` batches it, and `inference=True` makes the forward pass key-free. With pretrained weights, replace
`mxvm.VisionTransformer(...)` by a factory such as `mxvm.dinov2_vits14_reg(pretrained=True)` (see
[pretrained weights](../pretrained.md); each weight family has its own [license](../../LICENSES/pretrained/README.md)).

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm
from meristax.core.ops import softmax_cross_entropy_with_integer_labels

key = jr.PRNGKey(0)
pretrained = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=[2],
    depths=[2],
    num_classes=10,
    key=key,
)
images = jr.normal(jr.PRNGKey(1), (4, 3, 32, 32))
labels = jnp.array([0, 3, 5, 9])


def task_loss(model, images, labels):
    logits = jax.vmap(lambda image: model(image, inference=True))(images)
    return softmax_cross_entropy_with_integer_labels(logits, labels).mean()


def make_step(plan, penalty, learning_rate=1e-2):
    """Return a jitted SGD step on `task_loss + penalty(model)`."""

    @eqx.filter_jit
    def step(trainable, images, labels):
        def loss_fn(trainable):
            model = plan.combine(trainable)
            return task_loss(model, images, labels) + penalty(model)

        loss, grads = eqx.filter_value_and_grad(loss_fn)(trainable)
        trainable = jax.tree.map(lambda p, g: p - learning_rate * g, trainable, grads)
        return trainable, loss

    return step


plan = mxft.prepare_finetune(pretrained, trainable=mxft.TrainableSpec(mode="full"))
```

The penalties read the model through `plan.combine`, so frozen leaves, which equal their reference, add nothing to the
loss and receive no gradient. For Optax optimizers and parameter-group labels, see [Optax integration](with_optax.md).

## Summary

| Penalty               | Function                                                    | Penalizes                                                       | Defaults                                       |
| --------------------- | ----------------------------------------------------------- | --------------------------------------------------------------- | ---------------------------------------------- |
| L2-SP                 | `l2_sp_loss(model, reference, config=L2SPConfig())`         | squared distance of backbone leaves to the reference, head norm | `alpha=1e-3`, `beta=0`, `sum`, half-scaled     |
| EWC                   | `ewc_loss(model, anchor, fisher)`                           | Fisher-weighted squared distance to an anchor                   | diagonal Fisher, `sum`, no 1/2 factor          |
| Mixout                | `mixout_tree(tree, anchor, key=...)`                        | nothing: replaces each entry by its anchor with probability `p` | `p=0.1`                                        |
| Feature distillation  | `feature_distillation_loss_from_taps(student, teacher)`     | distance between student and teacher intermediate features      | layers `50%`, `100%`, normalized `mse`, `mean` |
| DELTA                 | `delta_attention_loss(student, teacher, attention_weights)` | channel-weighted distance between feature maps                  | layer `100%`, `sum`                            |
| Adapter norm          | `adapter_norm_loss(model)`                                  | squared values of PEFT leaves                                   | every PEFT method tag, `mean`                  |
| Task-vector norm      | `task_vector_norm_loss(delta)`                              | squared values of a fine-tuning delta                           | `mean`                                         |
| AdaLoRA orthogonality | `adalora_orthogonality_loss(model)`                         | deviation of AdaLoRA `P` and `Q` from orthonormality            | sum over modules; spec hint `0.5`              |

Every function takes `coefficient=` to scale its result. The defaults follow [method defaults](method_defaults.md).

## L2-SP

L2-SP ([Li et al. 2018](https://arxiv.org/abs/1802.01483)) pulls the transferred weights towards their pretrained values
instead of towards zero. `l2_sp_loss(model, reference)` returns

`alpha / 2 * sum((w - w0) ** 2)` over the shared (backbone) leaves, plus `beta / 2 * sum(w_head ** 2)` over the head.

`L2SPConfig()` defaults to `alpha=1e-3`, `beta=0.0` (no head penalty), and `reduction="sum"`. The shared set leaves out
leaves tagged `head` and the leaves of every PEFT method; `shared_mask="all"` includes them. With `beta > 0`, the head
term covers leaves tagged `head` (`new_mask="head"` or `"newly_initialized"`), every leaf (`"all"`), or none (`"none"`).
`reduction="mean_per_parameter"` divides each term by its number of entries. Buffers are never penalized.

Use as `reference` the model as it was before fine-tuning started, after any head surgery: the two trees must have the
same parameter paths.

```python
l2sp = mxft.L2SPConfig()  # alpha=1e-3, beta=0, sum reduction
step = make_step(plan, lambda model: mxft.l2_sp_loss(model, pretrained, config=l2sp))

trainable = plan.trainable
for _ in range(2):
    trainable, loss = step(trainable, images, labels)
tuned = plan.combine(trainable)

penalty = mxft.l2_sp_loss(tuned, pretrained, config=l2sp)
assert penalty > 0
```

Passing `coefficient=c` replaces both `alpha / 2` and `beta / 2` with the single factor `c`, without the half:

```python
squared_distance = mxft.l2_sp_loss(tuned, pretrained, coefficient=1.0)
assert jnp.allclose(penalty, l2sp.alpha / 2 * squared_distance)
```

`L2SPConfig.anchor`, `library_variant`, `coefficient_hint`, and `sweep_hint` (default `(1e-5, 1e-1)`) are recorded
metadata; the loss does not read them.

## Elastic weight consolidation

EWC ([Kirkpatrick et al. 2017](https://arxiv.org/abs/1612.00796)) weights the squared distance to an anchor (the
parameters after a previous task) by a diagonal Fisher estimate. `ewc_loss(model, anchor, fisher)` returns
`sum(F * (w - w_anchor) ** 2)` with no 1/2 factor; pass `coefficient=lam / 2` to match the paper's `lam / 2` scaling.
Meristax does not compute the Fisher. Its tree must have the model's array leaves in the same order; here it is the
empirical Fisher, the mean of squared per-example gradients at the anchor:

```python
anchor = pretrained


def example_loss(model, image, label):
    return task_loss(model, image[None], label[None])


per_example_grads = eqx.filter_vmap(
    eqx.filter_grad(example_loss), in_axes=(None, 0, 0)
)(anchor, images, labels)
fisher = jax.tree.map(lambda g: jnp.mean(g**2, axis=0), per_example_grads)

lam = 100.0
step = make_step(plan, lambda model: mxft.ewc_loss(model, anchor, fisher, coefficient=lam / 2))
trainable, loss = step(plan.trainable, images, labels)
```

`EWCConfig` holds `fisher="diagonal"` (the only supported value) and `reduction` (`"sum"` or `"mean"`).

## Mixout

Mixout ([Lee et al. 2020](https://arxiv.org/abs/1909.11299)) is a stochastic regularizer rather than a penalty: in each
training step, every parameter entry is replaced by its anchor value with probability `p` (default `0.1`), and the kept
entries are rescaled so the expected parameter equals the trained one. `mixout_tree(tree, anchor, key=...)` applies it
to every floating leaf of `tree`; `anchor` must have the same structure. With `inference=True`, or `p=0`, it returns
`tree` unchanged. Restrict it to the leaves you want by passing a filtered tree; here it covers every trainable leaf,
anchored to the pretrained values:

```python
anchor_trainable = eqx.filter(pretrained, plan.trainable_mask)


@eqx.filter_jit
def mixout_step(trainable, images, labels, key, learning_rate=1e-2):
    def loss_fn(trainable):
        mixed = mxft.mixout_tree(trainable, anchor_trainable, key=key, p=0.1)
        return task_loss(plan.combine(mixed), images, labels)

    loss, grads = eqx.filter_value_and_grad(loss_fn)(trainable)
    trainable = jax.tree.map(lambda p, g: p - learning_rate * g, trainable, grads)
    return trainable, loss


trainable, loss = mixout_step(plan.trainable, images, labels, jr.PRNGKey(2))
eval_model = plan.combine(trainable)  # evaluate the trained parameters without Mixout
```

`mixout_leaf(leaf, anchor, key=...)` does the same for one array.

## Feature distillation

Feature distillation keeps intermediate features close to those of a frozen teacher, usually the pretrained model.
`feature_distillation_loss_from_taps(student_taps, teacher_taps)` selects taps from a sequence or mapping, compares each
pair, and averages the results. `FeatureDistillationConfig()` defaults to the taps at `"50%"` and `"100%"` of the
sequence, `metric="mse"` on L2-normalized features (`normalize_features=True`; `metric="cosine"` is the other choice),
`stop_gradient_teacher=True`, and `reduction="mean"`. Selectors are tap names, integer strings, or percentages;
`select_feature_taps(taps, layers)` resolves them on its own. `FeatureDistillationConfig.dense()` uses four taps (`25%`
to `100%`) for dense tasks.

```python
def block_taps(model, images):
    return jax.vmap(
        lambda image: model.intermediate_features(image, inference=True, n_last_blocks=2)
    )(images)


teacher_taps = block_taps(pretrained, images)  # tuple of (batch, tokens, dim) arrays


def distillation_penalty(model):
    return mxft.feature_distillation_loss_from_taps(
        block_taps(model, images), teacher_taps, coefficient=1.0
    )


step = make_step(plan, distillation_penalty)
trainable, loss = step(plan.trainable, images, labels)
```

In real training, compute the teacher taps from the same batch inside the step (the teacher is frozen, and its taps are
stop-gradiented). `feature_distillation_loss(student, teacher)` compares a single pair of arrays.

## DELTA

DELTA ([Li et al. 2019](https://arxiv.org/abs/1901.09229)) weights the distance between student and teacher feature maps
by a per-channel attention vector. `delta_attention_loss(student, teacher, attention_weights)` expects maps shaped
`(batch, channels, *spatial)` and one weight per channel, and returns `0.5 * sum(channels * w_c * ||diff_c||^2 / HW)`.
The caller computes the attention weights; DELTA derives them from how much the pretrained model's loss increases when
each channel is removed. The example uses uniform weights, and turns the ViT's patch tokens into a `(dim, 4, 4)` map:

```python
def patch_maps(model, images):
    tokens = jax.vmap(lambda image: model.features(image, inference=True))(images)
    patches = tokens[:, model.num_prefix_tokens :, :]  # (batch, 16, dim)
    return jnp.transpose(patches.reshape(-1, 4, 4, 32), (0, 3, 1, 2))


teacher_maps = patch_maps(pretrained, images)  # (batch, dim, 4, 4)
channel_weights = jnp.full((32,), 1.0 / 32)


def delta_penalty(model):
    return mxft.delta_attention_loss(patch_maps(model, images), teacher_maps, channel_weights)


step = make_step(plan, delta_penalty)
trainable, loss = step(plan.trainable, images, labels)
```

`DELTAAttentionConfig()` selects the `"100%"` tap when several are given, stops the teacher gradient, and sums
(`reduction="mean"` divides by the number of weighted terms). Its `feature_alignment={"channel_axis": ...}` sets the
channel axis for other layouts. `delta_attention_aux_loss_spec()` returns the matching `AuxLossSpec` (see
[AdaLoRA orthogonality](#adalora-orthogonality)).

## Adapter and task-vector norms

`adapter_norm_loss(model)` is the mean squared value of every leaf tagged with a PEFT method (`lora`, `dora`, `vera`,
`adapter`, `prompt`, `prefix`, ...); `tags=` narrows the set and `reduction="sum"` sums instead. It is a weight-decay
term for PEFT parameters, independent of the optimizer:

```python
lora_model = mxft.apply_lora(pretrained, mxft.LoRAConfig(rank=4), key=jr.PRNGKey(3))
lora_plan = mxft.prepare_finetune(
    lora_model, trainable=mxft.TrainableSpec(mode="peft", method_name="lora")
)
step = make_step(lora_plan, lambda model: mxft.adapter_norm_loss(model, coefficient=1e-4))
trainable, loss = step(lora_plan.trainable, images, labels)
```

`task_vector_norm_loss(delta)` is the mean squared value of a delta tree or of a `TaskVector` from
`mxft.task_vector(base, tuned)`. `task_vector` hashes the models on the host, so inside a jitted step pass the
difference of the floating leaves directly:

```python
pretrained_params = eqx.filter(pretrained, eqx.is_inexact_array)


def drift_penalty(model):
    params = eqx.filter(model, eqx.is_inexact_array)
    delta = jax.tree.map(jnp.subtract, params, pretrained_params)
    return mxft.task_vector_norm_loss(delta, coefficient=1e-2)


step = make_step(plan, drift_penalty)
trainable, loss = step(plan.trainable, images, labels)

vector = mxft.task_vector(pretrained, plan.combine(trainable))  # head leaves excluded
print(mxft.task_vector_norm_loss(vector))
```

See [model merging](model_merging.md) for task vectors.

## AdaLoRA orthogonality

AdaLoRA parameterizes each update as `P diag(s) Q`. `adalora_orthogonality_loss(model)` sums
`||P^T P - I||^2 + ||Q Q^T - I||^2` over every `AdaLoRAModule`, computed in float32. The rank budget controller lives in
Auxinax ([Auxinax integration](with_auxinax.md)); see [PEFT methods](peft_methods.md#adalora) for the Meristax side.

```python
adalora_model = mxft.apply_adalora(pretrained, mxft.AdaLoRAConfig(rank=4), key=jr.PRNGKey(4))
spec = mxft.adalora_orthogonality_aux_loss_spec()  # coefficient_hint=0.5, reduction="sum"
adalora_plan = mxft.prepare_finetune(
    adalora_model,
    trainable=mxft.TrainableSpec(mode="peft", method_name="adalora"),
    aux_losses=(spec,),
)
step = make_step(
    adalora_plan,
    lambda model: mxft.adalora_orthogonality_loss(model, coefficient=spec.coefficient_hint),
)
trainable, loss = step(adalora_plan.trainable, images, labels)
assert adalora_plan.aux_losses == (spec,)
```

An `AuxLossSpec` passed through `prepare_finetune(..., aux_losses=...)` is metadata stored on the plan (name, registry
key, coefficient hint, reduction); the caller still adds the loss, as above.

Full signatures: [regularization API reference](api/regularization.md).
