# LoRA

LoRA (Hu et al. 2021) freezes a linear layer's weight `W` and learns a low-rank update, computing
`W x + (alpha / rank) * B A x`. `apply_lora` wraps the selected linear modules with `LoRALinear`; a `peft` plan then
trains only the factors (and the head). This page covers applying, training, merging, and saving plain LoRA. Variants
(rsLoRA, PiSSA, DoRA, AdaLoRA, LoRA-FA, rank masks) and the other PEFT methods are in [PEFT methods](peft_methods.md).

## Applying LoRA

The default `LoRAConfig` uses rank 8, alpha 16, and targets the modules tagged `attention.qkv` and `attention.proj`. `A`
is Kaiming-initialized and `B` starts at zero, so the wrapped model initially computes exactly what the base did:

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm
from meristax.core.ops import softmax_cross_entropy_with_integer_labels

model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=10,
    key=jr.PRNGKey(0),
)
image = jr.normal(jr.PRNGKey(1), (3, 32, 32))
images = jr.normal(jr.PRNGKey(2), (4, 3, 32, 32))
labels = jnp.array([0, 1, 2, 3])

lora_model = mxft.apply_lora(model, mxft.LoRAConfig(rank=4, alpha=8.0), key=jr.PRNGKey(3))
assert jnp.allclose(lora_model(image, inference=True), model(image, inference=True))

spec = mxft.TrainableSpec(mode="peft", method_name="lora")
plan = mxft.prepare_finetune(lora_model, trainable=spec)
print(plan.report.adapter_params, plan.report.head_params)  # 1536 330
print(plan.report.target_paths[:2])
# ('blocks.0.blocks.0.attn.qkv.lora_A', 'blocks.0.blocks.0.attn.qkv.lora_B')
```

`TrainableSpec(mode="peft")` trains the PEFT leaves plus the head; pass `train_head=False` to train the factors only.
The recipes `mxft.lora_transformer(model, key=..., rank=8, alpha=16.0, target=(...))` and
`mxft.lora_transformer_all_linear(model, key=...)` apply common configurations in one call.
`lora_transformer_all_linear` wraps every linear layer except those under a `head`-tagged module, which `mode="peft"`
trains in full (they stay frozen with `train_head=False`).

## Choosing target modules

`LoRAConfig.target` is a [`TargetSpec`](selectors.md); every linear module owning a selected leaf is wrapped. Fused QKV
projections can be restricted to some of their output rows with `target_kind="projection_segment"`, which reproduces the
paper's Q,V-only setting:

```python
all_linear = mxft.LoRAConfig(rank=4, target=mxft.TargetSpec(predicate=mxft.is_linear, exclude=("head.*",)))
q_and_v = mxft.LoRAConfig(
    rank=4,
    target=mxft.TargetSpec(tags_any=("attention.q", "attention.v"), target_kind="projection_segment"),
)
qv_model = mxft.apply_lora(model, q_and_v, key=jr.PRNGKey(4))
print([segment.name for segment in qv_model.blocks[0].blocks[0].attn.qkv.projection_segments])  # ['q', 'v']
```

## Training

Differentiate the trainable partition as for any plan. This plain-JAX SGD step trains the factors and head:

```python
def loss_fn(trainable, frozen, images, labels):
    model = eqx.combine(trainable, frozen)
    logits = jax.vmap(lambda image: model(image, inference=True))(images)
    return softmax_cross_entropy_with_integer_labels(logits, labels).mean()


@eqx.filter_jit
def sgd_step(trainable, frozen, images, labels, learning_rate=0.05):
    loss, grads = eqx.filter_value_and_grad(loss_fn)(trainable, frozen, images, labels)
    trainable = jax.tree.map(lambda p, g: p - learning_rate * g, trainable, grads)
    return trainable, loss


trainable = plan.trainable
for _ in range(5):
    trainable, loss = sgd_step(trainable, plan.frozen, images, labels)
tuned = plan.combine(trainable)
```

Labels start with the factor name (`lora_A_decay`, `lora_B_decay`), so an optimizer can give `lora_B` a larger learning
rate (LoRA+); see [Auxinax integration](with_auxinax.md) and the script
[`examples/finetuning/lora_auxinax.py`](../../examples/finetuning/lora_auxinax.py).

## Merging for inference

`merge_lora` folds `B A` into the base weight and keeps the wrappers, so `unmerge_lora` can undo it. Pass `unwrap=True`
to replace each wrapper by its base linear carrying the merged weight. `merge_peft` folds every mergeable PEFT method at
once, including wrappers of different methods stacked on one layer, and returns the structure the model had before PEFT
was applied. `strip_lora` drops the wrappers and their update:

```python
merged = mxft.merge_lora(tuned)
restored = mxft.unmerge_lora(merged)
plain = mxft.merge_peft(tuned)  # same modules as `model`, merged weights

out = tuned(image, inference=True)
assert jnp.allclose(merged(image, inference=True), out, atol=1e-5)
assert jnp.allclose(plain(image, inference=True), out, atol=1e-5)
print(type(plain.blocks[0].blocks[0].attn.qkv).__name__)  # Linear

base_again = mxft.strip_lora(tuned)  # base linears, trained head kept
```

`merge_lora`, `unmerge_lora`, and `strip_lora` also handle LoRA-family wrappers (LoRA, LoRA-FA, RandLoRA, FourierFT,
AdaLoRA) stacked on one layer, innermost first. A per-method merge over a wrapper of another method raises `ValueError`;
use `merge_peft` for such stacks. Compare merged and unmerged outputs before exporting.

## Dropout and keys

`LoRAConfig(dropout=...)` drops the inputs of the low-rank branch in training. Built-in models, the fine-tuning heads,
and other PEFT wrappers on the same layer hand each wrapper its own key and their `inference` flag, so a forward pass
needs only its usual `key`:

```python
dropout_model = mxft.apply_lora(model, mxft.LoRAConfig(rank=4, dropout=0.1), key=jr.PRNGKey(5))
train_logits = dropout_model(image, key=jr.PRNGKey(6), inference=False)  # dropout active
eval_logits = dropout_model(image, inference=True)  # no key needed
```

A wrapper with active dropout raises `ValueError` when called outside `inference=True` without a key. A wrapper whose
caller does not forward `key` and `inference` gets neither, so it raises on every call. Such callers are a custom model
calling the layer as `layer(x)`, `eqx.nn.Sequential`, and `eqx.nn.MLP`; `eqx.nn.inference_mode` does not reach the
wrappers either. Forward the key and mode in the host (see `meristax.core.layers._apply`), or remove the dropout or fold
the wrappers before evaluating:

```python
eval_model = mxft.disable_dropout(dropout_model)  # every fine-tuning dropout set to 0
plain_eval = mxft.merge_peft(dropout_model)  # or fold every wrapper into its base
```

`mxft.set_dropout_rate(model, rate)` sets the dropout of every fine-tuning module that has one (LoRA and DoRA wrappers,
adapters, prefix and prompt tuning, heads) along with `eqx.nn.Dropout` layers, so a rate above 0 also turns dropout on
in modules built without it.

Wrappers return the dtype of their input, so float32 parameters can run under float16 or bfloat16 activations.

## Saving and loading the delta

`save_delta` writes the factors to a small `.eqft` bundle, plus the head when `spec` trains it (which requires
`base_model`, so the bundle can record the trained base leaves against it; with `base_model`, a changed head that `spec`
does not select raises `ValueError` instead of being dropped); `load_delta` rebuilds the wrappers on a fresh base model:

```python
mxft.save_delta(tuned, "adapter.eqft", base_model=model, spec=spec, method="lora")
loaded = mxft.load_delta(model, "adapter.eqft")
assert jnp.allclose(loaded(image, inference=True), tuned(image, inference=True), atol=1e-6)
```

See [serialization](serialization.md) for bundle contents, lineage checks, and size limits.
