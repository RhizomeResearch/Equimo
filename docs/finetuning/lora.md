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

`LoRAConfig(dropout=...)` and `DoRAConfig(dropout=...)` drop inputs of the low-rank branch in training. Built-in models
hand each such wrapper its own key and their `inference` flag, so a forward pass needs only its usual `key`:

```python
model = eqft.apply_lora(model, eqft.LoRAConfig(rank=8, dropout=0.1), key=key)
logits = model(image, key=step_key, inference=False)  # dropout active
logits = model(image, inference=True)  # no key needed
```

A wrapper with active dropout raises `ValueError` when it is called outside `inference=True` without a key. This happens
when its caller does not forward `key` and `inference`: a custom model calling the layer as `layer(x)`, a layer inside
`eqx.nn.Sequential`, SAM 3, a wrapper nested under another PEFT wrapper, or evaluation that relies on
`eqx.nn.inference_mode` alone. Pass `inference=True`, forward the key and mode in the host (see
`equimo.core.layers._apply`), or set `dropout=0` for that target.

Save and load a delta:

```python
eqft.save_delta(lora_model, "adapter.eqft", method="lora")
loaded = eqft.load_delta(base_model, "adapter.eqft")
```

rsLoRA, PiSSA initialization, DoRA, LoRA+ labels, and static rank masks are also available through their config classes.
