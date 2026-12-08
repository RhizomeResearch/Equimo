# Layer-Wise Learning-Rate Decay

Layer-wise learning-rate decay (LLRD) gives deeper transformer blocks larger learning rates than shallow ones, so full
fine-tuning moves general low-level features less than task-specific top layers. Meristax does not apply learning rates
itself: an `LLRDConfig` labels every trainable leaf with an optimizer group and stores the group's multiplier and
weight-decay flag in `plan.group_specs`, for your optimizer to read.

## Labeling a plan

Pass an `LLRDConfig` as `labels` to `prepare_finetune`, or use the `full_ft_llrd` recipe, which builds the same plan
with the patch embedding frozen:

```python
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm

key = jr.PRNGKey(0)
model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[4],
    num_classes=10,
    key=key,
)

plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(
        mode="full",
        freeze=mxft.TargetSpec(tags_any=("embedding.patch",)),
    ),
    labels=mxft.LLRDConfig(decay=0.5),
)
for label, group in sorted(plan.group_specs.items()):
    print(f"{label:18} lr x{group.lr_multiplier:<7} weight decay {group.weight_decay}")
# block_00_decay     lr x0.125   weight decay True
# ...
# block_03_decay     lr x1.0     weight decay True
# embed_no_decay     lr x0.0625  weight decay False
# head_decay         lr x1.0     weight decay True
# norm_no_decay      lr x1.0     weight decay False

recipe_plan = mxft.full_ft_llrd(model, decay=0.5)
assert recipe_plan.report.plan_fingerprint == plan.report.plan_fingerprint
```

Labels are `<base>_decay` or `<base>_no_decay`; multipliers live in `GroupSpec`, not in the label string. With
`max_depth` the deepest block, the multipliers are:

| Leaves                               | Label base            | Multiplier                                                                                     |
| ------------------------------------ | --------------------- | ---------------------------------------------------------------------------------------------- |
| block at depth `d`                   | `block_{d:02d}`       | `top_block_lr_multiplier * decay ** (max_depth - d)`                                           |
| embeddings (patch, position, tokens) | `embed`               | `embedding_lr_multiplier`, or `top_block_lr_multiplier * decay ** (max_depth + 1)` when `None` |
| head                                 | `head`                | `head_lr_multiplier`                                                                           |
| anything else (final norm)           | its role, e.g. `norm` | 1.0                                                                                            |

With `rebase_selected_depth=True`, `max_depth` is the deepest *trainable* block instead, so a partial fine-tune's top
selected block gets the full rate. `LLRDConfig.uniform()` (`decay=1.0`) keeps every multiplier at 1.0 while still
emitting weight-decay labels; it is also what `prepare_finetune` uses when `labels` is omitted. `LLRDConfig.vit_base()`
(0.65), `vit_large_or_huge()` (0.75), and `audio_transformer()` are presets.

Freezing the patch embedding removes its leaves from `plan.trainable`; they do not get a zero learning rate.

## Feeding an optimizer

Each label maps to one learning rate and one weight-decay flag. A plain-JAX SGD update scales the gradient of each leaf
by its group's multiplier:

```python
import jax

multipliers = jax.tree.map(lambda label: plan.group_specs[label].lr_multiplier, plan.labels)
grads = jax.tree.map(jax.numpy.ones_like, plan.trainable)  # stand-in gradients
updated = jax.tree.map(lambda p, g, m: p - 1e-3 * m * g, plan.trainable, grads, multipliers)
```

For Optax, build one transform per label with `optax.partition(transforms, lambda _: plan.labels)` (the labels tree is
an Equinox module, which Optax would call if passed directly); see [Optax integration](with_optax.md),
[Auxinax integration](with_auxinax.md), and the complete script
[`examples/finetuning/full_ft_llrd_optax.py`](../../examples/finetuning/full_ft_llrd_optax.py).

## Weight decay defaults

Bias, norm, layer-scale, state-space dynamics (`ssm`), position embedding, learned class, register, distillation, and
mask tokens, and every other array with at most one axis (`vector`, such as IA3 vectors or DoRA magnitudes) are
no-weight-decay by default. The tuple is `LLRDConfig.no_weight_decay_tags`, which defaults to
`meristax.core.parameters.DEFAULT_NO_DECAY_TAGS`, the same policy as `meristax.core.parameters.weight_decay_mask`.
DINOv2/v3-style pretraining decays position embeddings and tokens; pass `no_weight_decay_tags` without those tags to
match it:

```python
from meristax.core.parameters import DEFAULT_NO_DECAY_TAGS

decay_tokens = tuple(tag for tag in DEFAULT_NO_DECAY_TAGS if not tag.startswith("embedding."))
plan = mxft.full_ft_llrd(model, labels=mxft.LLRDConfig(decay=0.5, no_weight_decay_tags=decay_tokens))
print(plan.group_specs["embed_decay"].weight_decay)  # True
```

Buffers, such as frozen PEFT bases, are never trainable and get no label, in plans and in `make_param_labels`.

## PEFT leaves

PEFT parameters are labeled by method (`lora_A_decay`, `vera_no_decay`). When multipliers vary, the label also names the
block, head, or embedding, so each optimizer group keeps one rate. The method still comes first, so rules that match a
label prefix such as `lora_B` (LoRA+) keep working:

```python
lora_model = mxft.apply_lora(model, mxft.LoRAConfig(rank=2), key=key)
lora_plan = mxft.prepare_finetune(
    lora_model,
    trainable=mxft.TrainableSpec(mode="peft", method_name="lora"),
    labels=mxft.LLRDConfig(decay=0.5),
)
print(sorted(lora_plan.group_specs)[:4])
# ['head_decay', 'head_no_decay', 'lora_A_block_00_decay', 'lora_A_block_01_decay']
```

## Depth for models without block indices

Depth comes from the model's blocks (`blocks.3`, `stages.1`; a Meristax ViT counts blocks in execution order across
chunks). `depth_axis="stage"` labels by stage index instead. For models whose paths carry no index, such as graphs
imported with flat layer names (`"blocks.3.attn.qkv"` as one dictionary key), declare or pass a tagger that emits
`block.N` (or `stage.N` with `depth_axis="stage"`) tags; every recipe, depth range, and `TargetSpec(min_depth=...)` then
uses those depths. Build that tagger on `mxft.canonical_tags_for_path`, as the [selectors](selectors.md) page shows: it
replaces the canonical tagger, which also gives heads, norms, and PEFT wrapper leaves their tags.
