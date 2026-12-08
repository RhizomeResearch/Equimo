# Adapters

Bottleneck adapters (Houlsby et al. 2019) insert small down-project, activation, up-project modules into each
transformer block and train only those, plus the head. The up projection starts at zero, so an adapted model initially
computes exactly what the base did. This page covers serial and parallel adapters, AdaptFormer, named adapter banks, and
AdapterFusion.

## Applying adapters

`apply_adapters` wraps every block selected by `AdapterConfig.target` (default: leaves tagged `block`). A `peft` plan
with `method_name="adapter"` then trains the adapter leaves and the head:

```python
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm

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

adapted = mxft.apply_adapters(
    model,
    mxft.AdapterConfig(bottleneck=8, placement="after_mlp"),
    key=jr.PRNGKey(2),
)
assert jnp.allclose(adapted(image, inference=True), model(image, inference=True), atol=1e-6)

plan = mxft.prepare_finetune(adapted, trainable=mxft.TrainableSpec(mode="peft", method_name="adapter"))
print(plan.report.adapter_params, plan.report.target_paths[:2])
# 1106 ('blocks.0.blocks.0.mlp.adapters.0.down.weight', 'blocks.0.blocks.0.mlp.adapters.0.down.bias')
```

Train `plan.trainable` as in the [LoRA guide](lora.md#training) or the [tutorial](tutorial.md).

| `placement` | Where the adapter sits                           | Wrapper                |
| ----------- | ------------------------------------------------ | ---------------------- |
| `after_mlp` | on the block MLP output (default)                | `OutputAdapterModule`  |
| `both`      | on both the attention and MLP outputs            | `OutputAdapterModule`  |
| `parallel`  | a residual side branch from the full block input | `ParallelAdapterBlock` |

Without `bottleneck`, the width is `dim // reduction_factor` (default 16) clipped to `[bottleneck_min, bottleneck_max]`
(default `[16, 64]`). `AdapterConfig` also sets the `activation` (GELU), `dropout`, initializers (`down_init`,
`up_init="zeros"`), a trainable `residual_scale`, an optional `pre_norm`, and `train_base`. The recipe
`mxft.adapter_transformer(model, key=..., bottleneck=None, placement="after_mlp")` applies the same configuration.

## AdaptFormer

AdaptFormer (Chen et al. 2022) adds a scaled parallel branch to the block MLP. `AdaptFormerConfig.paper_chen2022()`
reproduces the paper's settings:

```python
adaptformer = mxft.apply_adaptformer(model, mxft.AdaptFormerConfig(bottleneck=8), key=jr.PRNGKey(3))
plan = mxft.prepare_finetune(
    adaptformer,
    trainable=mxft.TrainableSpec(mode="peft", method_name="adaptformer"),
)
print(plan.report.target_paths[0])  # blocks.0.blocks.0.adapter.adapter.down.weight
```

## Named adapter banks

A bank holds several named serial adapters at each site; `set_active_adapter` chooses which one runs. Use one adapter
per task or dataset on a shared frozen backbone:

```python
config = mxft.AdapterConfig(bottleneck=8)
bank = mxft.add_adapter(model, name="dataset_a", config=config, key=jr.PRNGKey(4))
bank = mxft.add_adapter(bank, name="dataset_b", config=config, key=jr.PRNGKey(5))
bank = mxft.set_active_adapter(bank, "dataset_a")
print(bank(image, inference=True).shape)  # (10,)

two_tasks = mxft.task_adapter_bank(model, key=jr.PRNGKey(6), names=("a", "b"), bottleneck=8)
```

Banks support the `after_mlp` and `both` placements; `add_adapter` raises `ValueError` for `parallel`, so use
`apply_adapters` for parallel adapters. `mxft.strip_adapters(model)` removes every adapter and restores the base
modules.

## AdapterFusion

AdapterFusion (Pfeiffer et al. 2021) trains a small attention module that mixes the outputs of the existing named
adapters at each site, with the task adapters frozen by default (`freeze_task_adapters=True`):

```python
fused = mxft.apply_adapter_fusion(bank, mxft.AdapterFusionConfig(fusion="attention"), key=jr.PRNGKey(7))
plan = mxft.prepare_finetune(fused, trainable=mxft.adapter_fusion_trainable_spec())
print(plan.report.target_paths[0])  # blocks.0.blocks.0.mlp.adapter_fusion.query.weight
print(fused(image, inference=True).shape)  # (10,)
```

`adapter_fusion_trainable_spec()` selects the `adapter_fusion` leaves and the head.

## Saving

Adapter deltas save and load like LoRA deltas with `method="adapter"`; see [serialization](serialization.md). Adapters
add computation at inference and cannot be folded into the base weights, so `merge_peft` rejects them. For an end-to-end
script on a tiny audio-style model, see
[`examples/finetuning/adapter_ast.py`](../../examples/finetuning/adapter_ast.py). Other PEFT methods (OFT/BOFT, IA3,
VeRA, scale/shift) are covered in [PEFT methods](peft_methods.md).
