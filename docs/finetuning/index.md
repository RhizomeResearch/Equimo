# Meristax Fine-Tuning

`meristax.finetune` adapts any Equinox model: it selects what trains, wraps layers with PEFT methods, attaches heads,
assigns optimizer groups with layer-wise learning rates, merges models, and saves small deltas. It works on Meristax
models and on your own `eqx.Module` trees alike.

It does not ship optimizers, schedules, data loaders, or training loops. A `FineTunePlan` describes the model side, and
you hand it to [Optax](with_optax.md), [Auxinax](with_auxinax.md), or your own loop:

```python
import jax.random as jr
import meristax.finetune as mxft
import meristax.vision.models as mxvm

model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=[2],
    depths=[2],
    num_classes=10,
    key=jr.key(0),
)
plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(mode="full"),
    labels=mxft.LLRDConfig(decay=0.75),
)
print(plan.report)
```

`plan.trainable` holds the arrays to optimize, `plan.frozen` the rest, `plan.labels` assigns each trainable leaf to an
optimizer group, and `plan.group_specs` carries each group's learning-rate multiplier and weight-decay setting.
`plan.combine(trainable)` rebuilds the full model inside a loss function.

## Getting Started

- [Tutorial](tutorial.md): LoRA fine-tuning of a ViT end to end, from plan to training loop, delta checkpoint, and
  merged deployment model.
- [Concepts](concepts.md): what a `FineTunePlan` contains and how fingerprints identify it.
- [Selectors](selectors.md): choosing parameters by tag, path, predicate, or depth.

## Choosing a Method

- [Recipes](recipes.md): ready-made plans such as head-plus-norm, full fine-tuning with LLRD, LoRA on transformers, VPT,
  partial unfreezing, and continued self-supervised adaptation.
- [Linear probe](linear_probe.md) and [spatial linear probe](dense_probe.md) on frozen features.
- [Full and partial fine-tuning](partial_full.md), [LP-FT](lpft.md), and [LLRD](llrd.md).
- [Choosing a PEFT method](peft_methods.md), with [LoRA](lora.md), [adapters](adapters.md), and [prompts](prompts.md)
  covered in depth.
- [Heads and pooling](heads.md): classification, multi-label, CTC, and projection heads, and replacing a model's head.
- [Regularization](regularization.md): L2-SP, EWC, Mixout, DELTA, feature distillation, and adapter norms.
- [Model merging](model_merging.md): WiSE-FT, model soups, task vectors, TIES, DARE, Fisher, and RegMean merges.

## Optimizers

- [AdamW on real minibatches](adamw_performance.md) reports held-out loss, batch capacity, memory through checkpoint
  restore, and one-, two- and eight-GPU throughput with Auxinax.
- [Multi-GPU and mixed-precision training](../performance.md#mixed-precision-training) covers batch sharding, float32
  master weights, buffer donation and measured costs for full, frozen-backbone and adapter training.
- [Optax integration](with_optax.md): per-group transforms from a plan with `optax.partition`.
- [Auxinax integration](with_auxinax.md): compiling a plan into grouped AdamW, 8-bit, Muon, SAM, schedule-free, and
  AdaLoRA optimizers.

## Models and Features

- [Executable feature specifications](feature_specs.md): declaring which features a probe or head reads.
- [EoMT segmentation](eomt.md), [plain mask transformer segmentation](pmt.md), and
  [query-segmentation training](query_training.md).
- [Classification losses and numerical stability](classification_losses.md).
- [Calibration collectors](calibration_collectors.md) for data-driven initialization and merging.

## Saving and Troubleshooting

- [Serialization](serialization.md): delta checkpoints and fine-tuning bundles.
- [Debugging](debugging.md): common symptoms and how to inspect a plan.
- [Method defaults](method_defaults.md) and [reference anchors](references.md).
- [`meristax.finetune` API reference](api/index.md): every public name with its signature.

## Maintaining the API reference

The API reference is deterministic checked-in Markdown generated directly from the live objects in
`meristax.finetune.__all__`; no site generator or theme stack is required. After changing the public fine-tuning API,
regenerate it from the repository root:

```bash
uv run python docs/finetuning/generate_api_reference.py
```

Use `--check` to verify export coverage, generated signatures and defaults, local links and anchors, and that the
checked-in pages are current.
