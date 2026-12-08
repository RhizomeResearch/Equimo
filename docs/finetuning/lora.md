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

`merge_lora`, `unmerge_lora`, and `strip_lora` also handle LoRA-family wrappers (LoRA, LoRA-FA, RandLoRA, FourierFT,
AdaLoRA) stacked on one layer, innermost first. A per-method merge (`merge_lora`, `merge_ia3`, `merge_vera`,
`merge_scale_shift`, ...) over a wrapper of another method raises `ValueError`; use `merge_peft` for such stacks.

Wrappers return the dtype of their input, so float32 parameters can run under float16 or bfloat16 activations. They
accept `key` and `inference` keywords whether or not they use dropout.

`LoRAConfig(dropout=...)` and `DoRAConfig(dropout=...)` drop inputs of the low-rank branch in training. Built-in models,
the fine-tuning heads, and other PEFT wrappers stacked on the same layer hand each such wrapper its own key and their
`inference` flag, so a forward pass needs only its usual `key`:

```python
model = eqft.apply_lora(model, eqft.LoRAConfig(rank=8, dropout=0.1), key=key)
logits = model(image, key=step_key, inference=False)  # dropout active
logits = model(image, inference=True)  # no key needed
```

A wrapper with active dropout raises `ValueError` when it is called outside `inference=True` without a key; up to
Meristax 2.8.1 it defaulted to `inference=True` and silently skipped its dropout. A wrapper whose caller does not
forward `key` and `inference` gets neither, so it raises on every call, even when the model itself is evaluated with
`inference=True`. Such callers are a custom model calling the layer as `layer(x)`, `eqx.nn.Sequential`, and
`eqx.nn.MLP`; `eqx.nn.inference_mode` does not reach the wrappers either. Pass `inference=True` or forward the key and
mode in the host (see `meristax.core.layers._apply`). Where neither is possible, for example for a model rebuilt from a
saved delta, which keeps its dropout rate, remove the dropout or fold the wrappers before evaluating:

```python
eval_model = eqft.disable_dropout(model)  # sets every fine-tuning dropout to 0
plain = eqft.merge_peft(model)  # or fold every wrapper into its base
```

`eqft.set_dropout_rate(model, rate)` sets the dropout of every fine-tuning module that has one (LoRA and DoRA wrappers,
adapters, prefix and prompt tuning, heads) along with `eqx.nn.Dropout` layers, so a rate above 0 also turns dropout on
in modules built without it.

Save and load a delta:

```python
eqft.save_delta(lora_model, "adapter.eqft", method="lora")
loaded = eqft.load_delta(base_model, "adapter.eqft")
```

rsLoRA, PiSSA initialization, DoRA, LoRA+ labels, and static rank masks are also available through their config classes.
