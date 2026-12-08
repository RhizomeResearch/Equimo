# Layer-Wise Learning-Rate Decay

LLRD labels blocks by original depth. Multipliers live in `GroupSpec`, not in the label string.

For `n` blocks:

```python
lr_mult(i) = decay ** (n - 1 - i)
```

```python
plan = eqft.prepare_finetune(
    model,
    trainable=eqft.TrainableSpec(
        mode="full",
        freeze=eqft.TargetSpec(tags_any=("embedding.patch",)),
    ),
    labels=eqft.LLRDConfig(decay=0.75),
)
```

Depth comes from the model's blocks (`blocks.3`, `stages.1`). For models whose paths carry no index, such as graphs
imported with flat layer names (`"blocks.3.attn.qkv"` as one dictionary key), declare or pass a tagger (see
[selectors](selectors.md)) that emits `block.N` (or `stage.N` with `depth_axis="stage"`) tags; every recipe, depth
range, and `TargetSpec(min_depth=...)` then uses those depths. Build that tagger on `eqft.canonical_tags_for_path`, as
the selectors page shows, rather than emitting the depth tags alone: it replaces the canonical tagger, which also gives
heads, norms, and PEFT wrapper leaves their tags.

Use `eqft.LLRDConfig.uniform()` when a recipe should keep a uniform backbone learning-rate multiplier while still
emitting weight-decay labels.

PEFT parameters are labeled by method (`lora_A_decay`, `vera_no_decay`). When learning rates vary, the label also names
the block, head, or embedding, so each optimizer group keeps one rate: LoRA on a ViT with `decay=0.75` gives
`lora_A_block_00_decay` through `lora_A_block_11_decay`. The method still comes first, so rules matching a label prefix
such as `lora_B` keep working.

Patch embedding freeze means `patch_embed` leaves are absent from `plan.trainable`; they do not get a zero learning
rate.

Bias, norm, layer-scale, state-space dynamics (`ssm`), position embedding, and learned class, register, distillation,
and mask token leaves, and every other array with at most one axis (`vector`, such as IA3 vectors or DoRA magnitudes),
are no-weight-decay by default (`meristax.core.parameters.DEFAULT_NO_DECAY_TAGS`, the same policy as
`meristax.core.parameters.weight_decay_mask`). DINOv2/v3-style pretraining decays position embeddings and tokens; pass
`no_weight_decay_tags` without those tags to match it. Buffers, such as frozen PEFT bases, are never trainable and get
no label, in plans and in `make_param_labels`.
