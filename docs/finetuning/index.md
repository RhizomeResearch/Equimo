# Meristax Fine-Tuning

`meristax.finetune` provides model-side adaptation primitives for Equinox PyTrees: selectors, trainability masks,
labels, reports, heads, PEFT wrappers, deltas, and merge utilities.

It does not provide optimizers, schedules, dataloaders, trainers, or experiment tracking. The usual flow is:

```python
import meristax.finetune as eqft

plan = eqft.prepare_finetune(
    model,
    trainable=eqft.TrainableSpec(mode="full"),
    labels=eqft.LLRDConfig(decay=0.75),
)
```

Use `plan.trainable`, `plan.frozen`, `plan.labels`, and `plan.group_specs` with Optax, Rollfast, or your own training
loop.

Start with these pages:

- [Concepts](concepts.md)
- [Selectors](selectors.md)
- [Executable feature specifications](feature_specs.md)
- [Linear probe](linear_probe.md)
- [Spatial linear probe](dense_probe.md)
- [EoMT segmentation](eomt.md)
- [Plain mask transformer segmentation](pmt.md)
- [Query-segmentation training](query_training.md)
- [Classification losses and numerical stability](classification_losses.md)
- [LP-FT](lpft.md)
- [LLRD](llrd.md)
- [LoRA](lora.md)
- [Adapters](adapters.md)
- [Prompts](prompts.md)
- [Full and partial fine-tuning](partial_full.md)
- [Model merging](model_merging.md)
- [Calibration collectors](calibration_collectors.md)
- [Serialization](serialization.md)
- [Optax integration](with_optax.md)
- [Rollfast integration](with_rollfast.md)
- [Debugging](debugging.md)
- [Method defaults](method_defaults.md)
- [Reference anchors](references.md)
- [`meristax.finetune` API reference](api/index.md)

## Maintaining the API reference

The API reference is deterministic checked-in Markdown generated directly from the live objects in
`meristax.finetune.__all__`; no site generator or theme stack is required. After changing the public fine-tuning API,
regenerate it from the repository root:

```bash
uv run python docs/finetuning/generate_api_reference.py
```

Use `--check` to verify export coverage, generated signatures and defaults, local links and anchors, and that the
checked-in pages are current.
