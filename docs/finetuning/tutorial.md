# Fine-Tuning Tutorial

This page walks through one complete fine-tuning run: take a vision backbone, attach a new classification head, add LoRA
adapters, build a `FineTunePlan`, train it with an Optax optimizer that honors the plan's per-group learning rates, then
evaluate, save only the trained delta, and merge the adapters for deployment. Every step is shown; nothing happens
off-page. The model is a tiny random-initialized `VisionTransformer` and the data is synthetic, so the page runs offline
on a CPU in seconds. Swap in a pretrained backbone and a real data pipeline to use it for real work.

Meristax provides the model-side pieces (adapters, plans, labels, deltas, merging); it ships no optimizer or training
loop. The optimizer here is Optax (`pip install optax`). [Auxinax](with_auxinax.md) compiles the same plan into a
grouped optimizer for you.

## 1. Build a backbone and attach a head

Meristax models process one unbatched example. A `VisionTransformer` takes a `float32` image of shape
`(in_channels, img_size, img_size)` and returns logits of shape `(num_classes,)`. Its forward pass takes
`key: PRNGKeyArray | None` and `inference: bool`: training calls pass a key with `inference=False`, evaluation calls
pass `inference=True` and need no key. `jax.vmap` adds the batch axis.

The backbone below has no classifier (`num_classes=0`, so its head is an identity). `mxft.replace_head` installs a new
`mxft.LinearHead` from the backbone's 32-dimensional pooled features to 4 classes:

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm

backbone_key, head_key, lora_key, data_key, train_key = jr.split(jr.PRNGKey(0), 5)

# A tiny stand-in for a pretrained backbone: 32x32 inputs, 8x8 patches, width 32, 2 blocks.
backbone = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=0,
    key=backbone_key,
)
model = mxft.replace_head(backbone, mxft.LinearHead(32, 4, key=head_key))

image = jnp.zeros((3, 32, 32))
print(model(image, inference=True).shape)  # (4,)
```

With pretrained weights, the same two calls start from a real checkpoint. DINOv2 ViT-S/14 with registers produces
384-dimensional features and ships without a classifier; pretrained weights carry their upstream licenses (see the
[pretrained-model license index](../../LICENSES/pretrained/README.md)):

```python docs-test:network
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm

# DINOv2 is trained at 518 px; dynamic_img_size=True accepts other multiples of the patch size (14).
backbone = mxvm.dinov2_vits14_reg(pretrained=True, dynamic_img_size=True)
pretrained_model = mxft.replace_head(backbone, mxft.LinearHead(384, 10, key=jr.PRNGKey(0)))
logits = pretrained_model(jr.normal(jr.PRNGKey(1), (3, 224, 224)), inference=True)  # (10,)
```

Pretrained factories return the model with `eqx.nn.inference_mode(model, True)` applied; the explicit `inference=False`
used in the training step below still enables dropout and stochastic depth. [Heads](heads.md) covers the other heads
(MLP, attention pooling, multi-label, dense) and `replace_head` options.

## 2. Add LoRA adapters

`mxft.apply_lora` wraps the linear layers that a `TargetSpec` selects with low-rank factors `lora_A` (rank x in) and
`lora_B` (out x rank). `B` starts at zero, so the wrapped model computes exactly what the base model computes until
training moves it. Here LoRA targets the attention projections by their canonical tags:

```python
lora_config = mxft.LoRAConfig(
    rank=4,
    alpha=8.0,
    target=mxft.TargetSpec(tags_any=("attention.qkv", "attention.proj")),
)
lora_model = mxft.apply_lora(model, lora_config, key=lora_key)

print(type(lora_model.blocks[0].blocks[0].attn.proj).__name__)  # LoRALinear
print(jnp.allclose(lora_model(image, inference=True), model(image, inference=True)))  # True
```

[LoRA](lora.md) covers ranks, scaling, dropout, and merging in detail, [PEFT methods](peft_methods.md) lists the other
adapter families (DoRA, IA3, VeRA, adapters, prompts), and [Selectors](selectors.md) explains `TargetSpec`.

## 3. Prepare the plan

`mxft.prepare_finetune` decides which leaves train and labels them for the optimizer. `TrainableSpec(mode="peft")`
trains the PEFT leaves (`method_name="lora"` restricts it to LoRA) and, with `train_head=True` (the default), the new
head. Everything else is frozen. `LLRDConfig` adds layer-wise learning-rate decay: block `i` of `n` gets a multiplier of
`decay ** (n - 1 - i)` (see [LLRD](llrd.md)), and biases, norms, and other vectors land in `*_no_decay` groups:

```python
spec = mxft.TrainableSpec(mode="peft", method_name="lora", train_head=True)
plan = mxft.prepare_finetune(lora_model, trainable=spec, labels=mxft.LLRDConfig(decay=0.8))
```

The plan holds two complementary trees: `plan.trainable` has the trained leaves and `None` elsewhere, `plan.frozen` the
reverse. `plan.labels` has the same structure as `plan.trainable`, with a string label per trained leaf, and
`plan.group_specs` maps each label to its `GroupSpec` (learning-rate multiplier, weight decay flag, role, depth, tags).
`plan.combine(trainable)` rebuilds the full model from a trainable tree and the stored frozen leaves.

`plan.report` summarizes the plan. Check it before training: it catches a selector that matched too much or nothing.

```python
report = plan.report
print(f"{report.trainable_params} / {report.total_params} parameters train ({report.trainable_fraction:.1%})")
print("mergeable:", report.mergeable)
for label, count in report.trainable_by_label.items():
    group = plan.group_specs[label]
    print(f"{label:24s} {count:5d} params  lr x{group.lr_multiplier:.2f}  weight decay: {group.weight_decay}")
```

```text
1668 / 34020 parameters train (4.9%)
mergeable: True
lora_A_block_00_decay      256 params  lr x0.80  weight decay: True
lora_B_block_00_decay      512 params  lr x0.80  weight decay: True
lora_A_block_01_decay      256 params  lr x1.00  weight decay: True
lora_B_block_01_decay      512 params  lr x1.00  weight decay: True
head_decay                 128 params  lr x1.00  weight decay: True
head_no_decay                4 params  lr x1.00  weight decay: False
```

`report.frozen_by_label` counts the frozen parameters by role, `report.parameters` lists every leaf with its path, tags,
label, and multiplier, and `report.to_dict()` returns a JSON-compatible form to store with the run.

## 4. Build an optimizer from the plan

The optimizer gets one Optax transform per label. Each label's learning rate is the base schedule times the group's
`lr_multiplier`, and its weight decay is zero for `*_no_decay` groups. `optax.partition` routes each leaf to the
transform of its label. Pass the labels through a function: Optax calls a callable label tree, and an Equinox module is
callable.

```python docs-test:requires=optax
import optax

total_steps = 30
schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0, peak_value=3e-3, warmup_steps=3, decay_steps=total_steps
)
transforms = {
    label: optax.adamw(
        learning_rate=lambda step, multiplier=group.lr_multiplier: schedule(step) * multiplier,
        weight_decay=0.05 if group.weight_decay else 0.0,
    )
    for label, group in plan.group_specs.items()
}
optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.partition(transforms, lambda _: plan.labels),
)
opt_state = optimizer.init(plan.trainable)
```

The optimizer state covers only the trained leaves: frozen leaves are `None` in `plan.trainable` and get no moments.
[Optax integration](with_optax.md) covers this construction, gradient accumulation, and training without a plan.

## 5. Train

The loss takes the trainable tree, rebuilds the model with `plan.combine`, and maps the unbatched model over the batch
with `jax.vmap`. Each example gets its own key for dropout and stochastic depth (both are off in this tiny model, but a
pretrained backbone or `LoRAConfig(dropout=...)` uses them). `eqx.filter_value_and_grad` differentiates with respect to
the trainable leaves only, and `eqx.filter_jit` compiles the step.

The synthetic data shifts each image by its class index, so the classes are separable and the loss visibly falls:

```python docs-test:requires=optax
num_examples = 32
labels = jnp.arange(num_examples) % 4
images = jr.normal(data_key, (num_examples, 3, 32, 32)) + labels[:, None, None, None]


def loss_fn(trainable, images, labels, key):
    model = plan.combine(trainable)
    keys = jr.split(key, images.shape[0])
    logits = jax.vmap(lambda x, k: model(x, key=k, inference=False))(images, keys)
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


@eqx.filter_jit
def train_step(trainable, opt_state, images, labels, key):
    loss, grads = eqx.filter_value_and_grad(loss_fn)(trainable, images, labels, key)
    updates, opt_state = optimizer.update(grads, opt_state, trainable)
    trainable = eqx.apply_updates(trainable, updates)
    return trainable, opt_state, loss


trainable = plan.trainable
losses = []
for step in range(total_steps):
    train_key, step_key = jr.split(train_key)
    trainable, opt_state, loss = train_step(trainable, opt_state, images, labels, step_key)
    losses.append(float(loss))
print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}")
assert losses[-1] < losses[0]
```

In a real run, iterate over minibatches from your data loader instead of reusing one batch.

## 6. Evaluate

Rebuild the fine-tuned model once and evaluate with `inference=True`, which disables dropout and stochastic depth and
needs no key:

```python docs-test:requires=optax
finetuned = plan.combine(trainable)


@eqx.filter_jit
def accuracy(model, images, labels):
    logits = jax.vmap(lambda x: model(x, inference=True))(images)
    return jnp.mean(jnp.argmax(logits, axis=-1) == labels)


print(f"accuracy before: {float(accuracy(lora_model, images, labels)):.2f}")
print(f"accuracy after:  {float(accuracy(finetuned, images, labels)):.2f}")
```

## 7. Save and reload the delta

The base backbone stays unchanged, so the run's result is the LoRA factors plus the new head. `mxft.save_delta` writes
them to a bundle directory (`adapter_config.json` beside the arrays in `adapter_model.safetensors`) and returns the
`FineTuneBundle` it wrote. Pass `base_model=model`, the model before LoRA was applied, and `spec=spec`, the
`TrainableSpec` used for the plan: with both, the bundle also records the trained head as a difference from the base,
and it stores the base's checkpoint hash so loading onto the wrong base fails. With `base_model` but without `spec`,
saving raises `ValueError` naming the trained head leaves instead of writing a bundle that drops them; with `spec` but
no `base_model`, or with neither, saving raises `ValueError` too.

```python docs-test:requires=optax
bundle = mxft.save_delta(finetuned, "adapter", base_model=model, spec=spec, method="lora")
print([entry["path"] for entry in bundle.delta_tree["entries"]])  # ['head.linear.bias', 'head.linear.weight']

restored = mxft.load_delta(model, "adapter")
print(jnp.allclose(restored(image, inference=True), finetuned(image, inference=True), atol=1e-5))  # True
```

`load_delta(base_model, path)` rebuilds the LoRA wrappers on the base and applies the stored head delta.
[Serialization](serialization.md) covers bundle metadata, checkpoint limits, and the other delta methods.

## 8. Merge for deployment

`mxft.merge_peft` folds every mergeable adapter into its base layer and removes the wrappers, so the deployed model has
the original architecture and no adapter overhead:

```python docs-test:requires=optax
deployed = mxft.merge_peft(finetuned)
print(type(deployed.blocks[0].blocks[0].attn.qkv).__name__)  # Linear
print(jnp.allclose(deployed(image, inference=True), finetuned(image, inference=True), atol=1e-5))  # True
```

`plan.report.mergeable` (step 3) tells in advance whether this works for a given plan. Save the merged model as a full
checkpoint with `meristax.serialization.save_model` (see [Checkpoints](../checkpoints.md)).

## Next steps

- [LoRA](lora.md) and [PEFT methods](peft_methods.md): other adapters, rank masks, DoRA, and merging rules.
- [LLRD](llrd.md): depth multipliers, embedding and head rates, and no-decay tags.
- [Heads](heads.md): head types, pooling, and head replacement.
- [Optax integration](with_optax.md): per-label transforms, clipping, accumulation, and plan-free training.
- [Auxinax integration](with_auxinax.md): compile the plan into a grouped optimizer with schedules, LoRA+, SAM, AdaLoRA,
  and optimizer-state checkpoints.
- [Serialization](serialization.md): delta bundles, metadata, and loading limits.
- [Recipes](recipes.md): presets such as `lora_transformer`, `full_ft_llrd`, and LP-FT.
