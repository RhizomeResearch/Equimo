# Full and Partial Fine-Tuning

Full fine-tuning updates every backbone weight; partial fine-tuning updates only some blocks, norms, or biases and
freezes the rest. Both are plain `TrainableSpec` modes, so the same plan, labels, and training step apply as for a probe
or PEFT. Use this page to choose which leaves train; pair it with [LLRD](llrd.md) for per-depth learning rates.

## Full fine-tuning

`mode="full"` selects every floating-point leaf except buffers (such as frozen PEFT bases) and PEFT metadata, minus head
leaves when `train_head=False` and anything a `freeze` selector removes. Frozen leaves are absent from `plan.trainable`,
not trained at a zero learning rate:

```python
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm

model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[4],
    num_classes=10,
    key=jr.PRNGKey(0),
)

plan = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(
        mode="full",
        freeze=mxft.TargetSpec(tags_any=("embedding.patch",)),
    ),
)
print(plan.report.trainable_params, "of", plan.report.total_params)  # 51914 of 58090
```

`mxft.full_ft_llrd(model, decay=0.75)` builds the same plan with the patch embedding frozen and LLRD labels.

## Selecting a depth range

`mode="partial"` trains the blocks in a half-open `depth_range` (plus the head, unless `train_head=False`). Without a
range it selects the last block. Depths count blocks in execution order, across chunks:

```python
plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="partial", depth_range=(2, 4)))
print(plan.report.target_paths[0], plan.report.target_paths[-1])
# blocks.0.blocks.2.prenorm.weight head.bias
```

A range naming blocks the model does not have raises `ValueError`. With a `target`, the range is intersected with it.

## Last-k blocks on a probe

`partial_ft_last_k_blocks` counts the model's actual blocks and selects the final `k` (default `"one_third"`), the head,
and, with `train_norm=True` (the default), the normalization leaves after the last block, such as the backbone's final
`norm`. As in MAE partial fine-tuning, the norms of frozen blocks and norms before the first block stay frozen, so the
backward pass stops at the first selected block. It also freezes the patch embedding and adds LLRD labels
(`decay=0.75`). Here it trains exactly the last two blocks and the new probe head, keeping the backbone's final
normalization, embeddings, and tokens frozen:

```python
probe = mxft.make_linear_probe(
    model,
    in_features=model.dim,
    out_features=5,
    key=jr.PRNGKey(1),
    feature_spec=mxft.FeatureSpec("forward_features", "BNC", "cls", None),
)
plan = mxft.partial_ft_last_k_blocks(probe, k=2, train_norm=False)
print(plan.report.target_paths[0], plan.report.target_paths[-1])
# backbone.blocks.0.blocks.2.prenorm.weight head.linear.bias

try:
    mxft.partial_ft_last_k_blocks(probe, k=9)
except ValueError as error:
    print(error)  # k=9 exceeds 4 transformer blocks.
```

The selected blocks' own normalization leaves are always included.
`mxft.partial_unfreeze(model, mxft.PartialUnfreezeConfig(fraction=1 / 3, min_blocks=1, train_norm=True, ...))` selects
the last fraction of blocks the same way and can also unfreeze embeddings and positional parameters. Its `train_norm`
likewise adds only the norms after the last block. "After" follows the PyTree's leaf order: module field order, with
dictionary keys sorted. So in a dictionary-keyed graph, a final norm whose key sorts before the block keys (such as
`encoder.layer_norm` next to `encoder.layers.N`) is not added, and in a model with several block stacks only norms after
the last stack count. Select such norms with
`mxft.TrainableSpec(mode="surgical", target=mxft.TargetSpec(info_predicate=...))`, or use
`mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="partial", depth_range=..., train_norm=True))`, which
trains the last blocks and every normalization leaf.

## Other selective modes

| `TrainableSpec(mode=...)` | Trains                                                                                       |
| ------------------------- | -------------------------------------------------------------------------------------------- |
| `frozen`                  | nothing (an empty selection is allowed)                                                      |
| `head`                    | head leaves                                                                                  |
| `head_plus_norm`          | head and every normalization leaf; `mxft.head_plus_norm(model)` is the recipe                |
| `norm`, `bias`            | normalization or bias leaves (plus the head)                                                 |
| `scale_shift`             | the leaves of [scale/shift](peft_methods.md) wrappers (plus the head)                        |
| `partial`                 | blocks in `depth_range` (plus the head)                                                      |
| `surgical`                | a `target`, or one block chosen by `method_name` (below)                                     |
| `full`                    | every parameter except buffers                                                               |
| `peft`                    | PEFT wrapper leaves (plus the head); see [LoRA](lora.md) and [PEFT methods](peft_methods.md) |

Surgical fine-tuning (Lee et al. 2023) tunes the block matching the distribution shift: `method_name="input"` selects
the first block and the patch embedding, `"corruption"` the first block, `"feature"` and `"subpopulation"` the middle
block, and `"output"` or `"label_space"` (the default) the last block.

`TrainableSpec`'s `train_head`, `train_norm`, and `train_bias` add those leaves, model-wide, to any mode, and `freeze`
removes a selection from any mode:

```python
surgical = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="surgical", method_name="input"))
biases = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="bias"))
blocks_and_norms = mxft.prepare_finetune(
    model,
    trainable=mxft.TrainableSpec(mode="partial", depth_range=(3, 4), train_norm=True),
)
```
