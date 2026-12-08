# Optax Integration

Meristax does not ship an optimizer. A `FineTunePlan` gives an optimizer everything it needs: the trainable leaves
(`plan.trainable`), one label per trained leaf (`plan.labels`), and per-label metadata (`plan.group_specs`:
learning-rate multiplier, weight decay flag, role, depth, tags). This page builds an Optax optimizer from those fields,
trains with it, adds clipping and gradient accumulation, and shows the plan-free path for full-model training. The
[fine-tuning tutorial](tutorial.md) uses the same construction end to end; [Auxinax](with_auxinax.md) compiles a plan
into a grouped optimizer without hand-written transforms.

Optax is not a Meristax dependency: install it with `pip install optax`. The examples were checked against Optax 0.2.8.

## Setup

The examples use a tiny random-initialized `VisionTransformer` (unbatched input `(3, 32, 32)`, `float32`; logits `(4,)`)
and fine-tune all of it except the patch embedding, with layer-wise learning-rate decay (see [LLRD](llrd.md)):

```python docs-test:requires=optax
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

import meristax.finetune as mxft
import meristax.vision.models as mxvm
from meristax.core.parameters import weight_decay_mask

model_key, data_key = jr.split(jr.PRNGKey(0))
model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=4,
    key=model_key,
)
plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(
        mode="full",
        freeze=mxft.TargetSpec(tags_any=("embedding.patch",)),
    ),
    labels=mxft.LLRDConfig(decay=0.75),
)

labels = jnp.arange(16) % 4
images = jr.normal(data_key, (16, 3, 32, 32)) + labels[:, None, None, None]


def loss_fn(model, images, labels):
    logits = jax.vmap(lambda x: model(x, inference=True))(images)
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


for label, group in plan.group_specs.items():
    print(f"{label:18s} lr x{group.lr_multiplier:.4f}  weight decay: {group.weight_decay}")
```

```text
embed_no_decay     lr x0.5625  weight decay: False
block_00_no_decay  lr x0.7500  weight decay: False
block_00_decay     lr x0.7500  weight decay: True
block_01_no_decay  lr x1.0000  weight decay: False
block_01_decay     lr x1.0000  weight decay: True
norm_no_decay      lr x1.0000  weight decay: False
head_decay         lr x1.0000  weight decay: True
head_no_decay      lr x1.0000  weight decay: False
```

The loss uses `inference=True` because this model has no dropout; with dropout or stochastic depth, pass a key per
example and `inference=False`, as the [tutorial](tutorial.md#5-train) does.

## Build per-label transforms

Give each label its own transform: the learning rate is the base schedule times the group's `lr_multiplier`, and the
weight decay is zero when `group.weight_decay` is false (biases, norms, position embeddings, tokens, and other vectors;
see `LLRDConfig.no_weight_decay_tags`). `optax.partition` (named `optax.multi_transform` in older Optax releases, still
an alias in 0.2.8) routes each leaf to the transform its label names:

```python docs-test:requires=optax
def make_optax_tx_from_plan(plan, base_schedule, weight_decay=0.05):
    transforms = {}
    for label, group in plan.group_specs.items():
        transforms[label] = optax.adamw(
            learning_rate=lambda step, mult=group.lr_multiplier: base_schedule(step) * mult,
            weight_decay=weight_decay if group.weight_decay else 0.0,
        )
    # Pass the labels through a function: Optax calls a callable label tree, and an Equinox module is callable.
    return optax.partition(transforms, lambda _: plan.labels)


total_steps = 20
schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0, peak_value=1e-3, warmup_steps=2, decay_steps=total_steps
)
tx = make_optax_tx_from_plan(plan, schedule)
opt_state = tx.init(plan.trainable)
```

Two details matter:

- Bind the multiplier as a default argument (`mult=group.lr_multiplier`). A plain closure over the loop variable would
  give every group the last group's multiplier.
- Initialize on `plan.trainable`, not on the full model. Frozen leaves are `None` there, so they get no optimizer state
  and receive no updates; weight decay cannot move them either.

[`examples/finetuning/full_ft_llrd_optax.py`](../../examples/finetuning/full_ft_llrd_optax.py) is the same builder as a
standalone script.

## Train

The update step differentiates with respect to the trainable tree and rebuilds the model with `plan.combine` inside the
loss. `eqx.filter_value_and_grad` and `eqx.filter_jit` ignore the `None` leaves:

```python docs-test:requires=optax
@eqx.filter_jit
def train_step(tx, trainable, opt_state, images, labels):
    def trainable_loss(trainable):
        return loss_fn(plan.combine(trainable), images, labels)

    loss, grads = eqx.filter_value_and_grad(trainable_loss)(trainable)
    updates, opt_state = tx.update(grads, opt_state, trainable)
    return eqx.apply_updates(trainable, updates), opt_state, loss


trainable = plan.trainable
losses = []
for step in range(total_steps):
    trainable, opt_state, loss = train_step(tx, trainable, opt_state, images, labels)
    losses.append(float(loss))
print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}")
assert losses[-1] < losses[0]

finetuned = plan.combine(trainable)
```

`tx.update` receives `trainable` as its `params` argument because `adamw` needs the parameter values for decoupled
weight decay. The step takes `tx` as an argument so that the next section can reuse it with another optimizer:
`eqx.filter_jit` treats the transform's functions as static and compiles once per optimizer.

## Clip and accumulate gradients

Optax wrappers compose with the partitioned transform. Clip the global norm over all trainable leaves before the
partition, and wrap the result in `optax.MultiSteps` to accumulate gradients over several microbatches before one
update:

```python docs-test:requires=optax
accumulation_steps = 4
tx = optax.MultiSteps(
    optax.chain(
        optax.clip_by_global_norm(1.0),
        make_optax_tx_from_plan(plan, schedule),
    ),
    every_k_schedule=accumulation_steps,
)
opt_state = tx.init(plan.trainable)

trainable = plan.trainable
for microbatch in range(accumulation_steps):
    batch = slice(4 * microbatch, 4 * (microbatch + 1))
    trainable, opt_state, loss = train_step(tx, trainable, opt_state, images[batch], labels[batch])
print(int(opt_state.gradient_step))  # 1 update after 4 microbatches
```

`MultiSteps` returns zero updates for the first `k - 1` microbatches and applies the mean gradient on the `k`-th. The
inner schedule therefore counts optimizer updates, not microbatches: size `decay_steps` in updates. The same
`train_step` works because it only calls `tx.update`.

## Train a whole model without a plan

For full fine-tuning without LLRD or per-group rates, skip the plan. Partition the model into floating-point arrays and
everything else, and pass `meristax.core.parameters.weight_decay_mask` as the AdamW mask. The mask applies the same
no-decay policy as `LLRDConfig`: biases, norm parameters, layer scales, position embeddings, learned tokens, and other
vectors are not decayed.

```python docs-test:requires=optax
params, static = eqx.partition(model, eqx.is_inexact_array)
tx = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adamw(schedule, weight_decay=0.05, mask=weight_decay_mask),
)
opt_state = tx.init(params)


@eqx.filter_jit
def full_step(params, opt_state, images, labels):
    loss, grads = eqx.filter_value_and_grad(
        lambda params: loss_fn(eqx.combine(params, static), images, labels)
    )(params)
    updates, opt_state = tx.update(grads, opt_state, params)
    return eqx.apply_updates(params, updates), opt_state, loss


params, opt_state, loss = full_step(params, opt_state, images, labels)
decayed = sum(jax.tree.leaves(weight_decay_mask(params)))
print(f"{decayed} of {len(jax.tree.leaves(params))} arrays are decayed")
```

`eqx.is_inexact_array` selects every floating-point leaf. That includes buffers, arrays a module stores but never trains
(frozen PEFT bases such as VeRA's random projections, or merge bookkeeping), which the mask excludes from weight decay
but Adam would still update. For a model with buffers, use `prepare_finetune` with `TrainableSpec(mode="full")`, which
leaves buffers out of `plan.trainable`.

## Related pages

- [Fine-tuning tutorial](tutorial.md): LoRA, a plan, an Optax loop, delta saving, and merging, end to end.
- [LLRD](llrd.md): how labels and multipliers are assigned.
- [Auxinax integration](with_auxinax.md): plan-aware optimizer compilation with schedules, LoRA+, SAM, and state
  checkpoints.
