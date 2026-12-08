# Debugging Checklist

Most fine-tuning failures come from training the wrong leaves, a feature or preprocessing mismatch, or optimizer
settings. This page lists common symptoms, then shows how to check a plan before the first optimizer step. Optimizer
settings (learning rate, warmup, schedules) live in your training code; Meristax only produces the plan.

## Symptoms

| Symptom                      | Likely cause                                     | First fixes                                                                  |
| ---------------------------- | ------------------------------------------------ | ---------------------------------------------------------------------------- |
| linear probe poor            | preprocessing mismatch or wrong feature pool     | verify resize, normalization, sample rate, CLS vs mean pooling               |
| PEFT underperforms probe     | wrong target modules, learning rate too low      | target more projections, adapters after both attention and MLP               |
| full FT overfits immediately | data too small, augmentation weak                | LoRA or adapters, fewer blocks, [stronger regularization](regularization.md) |
| dense task transfer poor     | no spatial or dense head                         | [spatial probe](dense_probe.md), dense adapter, or a task-specific head      |
| ASR unstable                 | sequences too long, LR too high, CTC instability | shorter crops, warmup, lower learning rate                                   |
| audio tagging flatlines      | class imbalance or weak segment coverage         | balanced sampling, fixed crop strategy                                       |
| bf16 NaNs                    | numerical instability                            | lower learning rate, compare with float32 (see [precision](../precision.md)) |
| prompt tuning collapses      | too few tokens or poor init                      | deep prompts, more tokens, switch to LoRA or adapters                        |

## Check a plan before training

The checks below run on a tiny ViT with LoRA; apply the same ones to your model and plan.

```python
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm

model = mxvm.VisionTransformer(
    img_size=32, in_channels=3, dim=32, patch_size=8, num_heads=2, depths=[2], num_classes=10, key=jr.PRNGKey(0)
)
image = jr.normal(jr.PRNGKey(1), (3, 32, 32))  # one unbatched (C, H, W) image

lora_model = mxft.apply_lora(model, mxft.LoRAConfig(rank=4), key=jr.PRNGKey(2))
plan = mxft.prepare_finetune(
    lora_model,
    trainable=mxft.TrainableSpec(mode="peft", method_name="lora", train_head=True),
)
report = plan.report
```

Confirm the trainable parameter count and the selected leaves:

```python
print(report.trainable_params, report.total_params, f"{report.trainable_fraction:.1%}")
print(report.trainable_by_label)
print(report.target_paths[:4])
```

Confirm that frozen leaves, such as the patch embedding, are absent from `plan.trainable`, not merely given a zero
learning rate:

```python
assert plan.trainable.patch_embed.proj.weight is None
```

Every trainable leaf has a label, and every label has a `GroupSpec` carrying its learning-rate multiplier and weight
decay. Norm, bias, and other vector leaves should not be decayed:

```python
trainable_leaves = jax.tree.leaves(plan.trainable)
labels = jax.tree.leaves(plan.labels)
assert len(labels) == len(trainable_leaves) and None not in labels
for label, group in plan.group_specs.items():
    print(label, group.lr_multiplier, group.weight_decay)
```

PEFT wrappers start as the identity (LoRA `B` is zero), so the wrapped model must reproduce the base model before
training. After training, compare the merged model with the wrapped one before exporting:

```python
before = model(image, inference=True)
assert jnp.allclose(lora_model(image, inference=True), before, atol=1e-5)

merged = mxft.merge_peft(lora_model)
assert jnp.allclose(merged(image, inference=True), lora_model(image, inference=True), atol=1e-5)
```

Save the plan fingerprint with optimizer state and validate the rebuilt plan before restoring that state:

```python
fingerprint = report.plan_fingerprint
rebuilt = mxft.prepare_finetune(
    plan.combine(),
    trainable=mxft.TrainableSpec(mode="peft", method_name="lora", train_head=True),
)
mxft.validate_plan(rebuilt, expected_fingerprint=fingerprint)
```

For deltas, load the saved bundle into a fresh compatible base model before publishing it (see
[serialization](serialization.md)).
