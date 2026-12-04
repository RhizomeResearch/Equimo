# LoRA

LoRA wraps selected linear modules with low-rank factors. Default initialization uses random/kaiming `A` and zero `B`,
so outputs match the base model.

```python
lora_model = eqft.apply_lora(
    model,
    eqft.LoRAConfig(rank=8, alpha=16.0),
    key=key,
)
plan = eqft.prepare_finetune(
    lora_model,
    trainable=eqft.TrainableSpec(mode="peft", method_name="lora"),
)
```

Merge for inference:

```python
merged = eqft.merge_lora(lora_model)
unmerged = eqft.unmerge_lora(merged)
```

`merge_lora` keeps the wrappers, merged, so `unmerge_lora` can undo it. To export a plain model, pass `unwrap=True`:
each wrapper is replaced by its base linear carrying the merged weight. `eqft.merge_peft` does this for every mergeable
method at once, including wrappers of different methods stacked on one layer, and returns a model with the structure it
had before PEFT was applied:

```python
plain = eqft.merge_peft(lora_model)
```

Wrappers return the dtype of their input, so float32 parameters can run under float16 or bfloat16 activations. They
accept `key` and `inference` keywords whether or not they use dropout.

Save and load a delta:

```python
eqft.save_delta(lora_model, "adapter.eqft", method="lora")
loaded = eqft.load_delta(base_model, "adapter.eqft")
```

rsLoRA, PiSSA initialization, DoRA, LoRA+ labels, and static rank masks are also available through their config classes.
