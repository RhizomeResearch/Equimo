# Model Merging

Meristax includes pure PyTree utilities:

```python
wise = eqft.interpolate_models(base, tuned, alpha=0.5, include_head=False)
soup = eqft.uniform_soup([model_a, model_b])
vector = eqft.task_vector(base, tuned)
reconstructed = eqft.apply_task_vector(base, vector)
```

These functions leave head leaves out by path (`head`, `classifier`). For a model whose head has another name, declare
or pass the tagger that tags it `head` (see [selectors](selectors.md)); pass it to both `task_vector` and
`apply_task_vector`, since the vector's base hashes depend on it.

Advanced primitives include TIES, DARE, Model Breadcrumbs, Fisher merge, and RegMean. Fisher merging requires external
statistics. RegMean accepts external covariance PyTrees or validated `input_covariance` artifacts produced by the
[caller-driven calibration collectors](calibration_collectors.md).

PEFT wrappers that are algebraically mergeable also expose dedicated helpers:

```python
merged_lora = eqft.merge_lora(lora_model)
merged_dora = eqft.merge_dora(dora_model)
merged_ia3 = eqft.merge_ia3(ia3_model)
merged_scale_shift = eqft.merge_scale_shift(scale_shift_model)
merged_vera = eqft.merge_vera(vera_model)
```

`eqft.merge_peft(model)` folds every wrapper in `eqft.MERGEABLE_PEFT_WRAPPERS`, of any method and in any nesting, into
the module it wraps, and raises on adapter blocks, prompts, and prefixes, which do not fold into weights. The per-method
merges fold only their own method. LoRA-family wrappers (LoRA, LoRA-FA, RandLoRA, FourierFT, AdaLoRA) are the exception:
`merge_lora` folds a stack of them innermost first, and `merge_lora_fa`, `merge_randlora`, and `merge_fourierft` fold
their delta through LoRA-family wrappers below theirs. Over a wrapper of any other method they raise `ValueError`, so
use `merge_peft` for mixed stacks. `merge_scale_shift` folds into linears, convs, and affine norms; declare another
layer type that ends with `out * weight + bias` with `eqft.register_affine_output(LayerType, axis="feature")` (or
`"channel"` for channels-first outputs).

Feature distillation accepts externally captured feature arrays directly, or tap dictionaries/sequences selected by
`FeatureDistillationConfig.layers`:

```python
loss = eqft.feature_distillation_loss_from_taps(
    student_taps,
    teacher_taps,
    config=eqft.FeatureDistillationConfig(layers=("50%", "100%")),
)

selected = eqft.select_feature_taps(student_taps, ("encoder.3", "100%"))
```
