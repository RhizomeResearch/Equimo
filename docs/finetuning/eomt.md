# EoMT segmentation training

`meristax.vision.models.EoMT` adds learned mask queries to the final blocks of a dynamic-size `VisionTransformer` and
predicts class and mask logits from them. This page covers building and fine-tuning EoMT: the full-encoder plan, the
mask-annealing schedule, and the mask-free inference model. Losses and matching are on
[query-segmentation training](query_training.md); semantic and panoptic post-processing is in
[segmentation](../segmentation.md).

## Build a model

EoMT takes a feature-only (`num_classes=0`) ViT built with `dynamic_img_size=True`, plain attention blocks, and a square
power-of-two patch size of at least 8. The tiny random-init backbone below satisfies these constraints:

```python
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm
from meristax.serialization import load_weights, save_model
from meristax.vision.models.eomt import anneal_mask_state, mask_free_eomt

backbone = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[3],
    num_classes=0,
    dynamic_img_size=True,
    key=jr.PRNGKey(0),
)
model = mxvm.EoMT(backbone, num_classes=5, num_queries=8, num_blocks=2, key=jr.PRNGKey(1))

image = jr.normal(jr.PRNGKey(2), (3, 32, 32))
output = model(image, key=jr.PRNGKey(3))
assert output.final.class_logits.shape == (8, 6)  # (queries, classes + no-object)
assert output.final.mask_logits.shape == (8, 8, 8)  # (queries, 2 * grid_h, 2 * grid_w)
assert len(output.auxiliary) == 2  # one per query-processing block
```

Input contract: one unbatched `(channels, height, width)` image, already normalized for the backbone, with height and
width divisible by the patch size. Batch with `jax.vmap`. `num_queries` learned queries join the token sequence before
the last `num_blocks` backbone blocks. `num_classes` excludes the extra no-object class, so class logits have
`num_classes + 1` columns. Mask logits come out at twice the patch-grid resolution.

`output.final` is the last prediction. `output.auxiliary` holds one prediction per query-processing block, each made
immediately before that block, in execution order. Code that accepts either EoMT or PMT outputs can annotate them with
`meristax.vision.segmentation.QuerySegmentationOutput`.

With `masked_attention=True` (the default), every call needs a PRNG key, including evaluation calls with
`inference=True`: each query-processing block draws which queries keep their attention mask from the current mask
probabilities. `mask_free_eomt` (below) removes that need once masks have been annealed away.

```python
keys = jr.split(jr.PRNGKey(4), 2)
images = jr.normal(jr.PRNGKey(5), (2, 3, 32, 32))
batch = jax.vmap(lambda x, k: model(x, key=k))(images, keys)
assert batch.final.mask_logits.shape == (2, 8, 8, 8)
```

`joint_features(image, key=..., inference=..., mask_state=...)` returns the final normalized tokens in
query/prefix/patch order, and `features(...)` returns the same array. `token_trace(...)` returns the joint tokens at
every prediction point:

```python
tokens = model.joint_features(image, key=jr.PRNGKey(3))
assert tokens.shape == (8 + 1 + 4 + 16, 32)  # queries, class token, 4 registers, 4x4 patches
assert len(model.token_trace(image, key=jr.PRNGKey(3))) == 3  # two auxiliary points and the final one
```

`meristax.finetune.extract_features(model, image, pool=..., key=...)` reads the backbone tokens after the queries:
`"cls"` and `"auto"` return the backbone class token (index `num_queries`), and `"mean_patch"` averages only the patch
tokens. Like the reference, EoMT has no image-level readout of its own. With masked attention on, pass `key=`.

To start from pretrained DINOv3 weights, pass the pretrained backbone. Backbone weights have their own license; see
[pretrained weight licenses](../../LICENSES/pretrained/README.md).

```python docs-test:network
import jax.random as jr

import meristax.vision.models as mxvm

dinov3 = mxvm.dinov3_vits16_pretrain_lvd1689m(pretrained=True)
eomt = mxvm.EoMT(dinov3, num_classes=19, num_queries=100, num_blocks=4, key=jr.PRNGKey(1))
photo = jr.normal(jr.PRNGKey(2), (3, 512, 512))  # use a normalized image
eomt_prediction = eomt(photo, key=jr.PRNGKey(3)).final
```

The query embeddings, class and mask heads, and upscaler are newly initialized: train the model, or load a trained EoMT
checkpoint, before using its predictions.

## Fine-tuning plan

`meristax.finetune.vision.eomt_full_finetune(model, *, decay=0.8)` trains the encoder, queries, class and mask heads,
and upscaler, with layer-wise learning-rate decay. It leaves out buffers and the backbone's `mask_token` and
`local_cls_norm` leaves, which EoMT does not use, and raises `TypeError` for other models.

```python
plan = mxft.vision.eomt_full_finetune(model)
print(plan.report.trainable_params, "trainable parameters")
print(sorted(plan.group_specs))  # block_00_decay, ..., embed_decay, head_decay, norm_no_decay, ...
```

Hand `plan.trainable`, `plan.labels`, and `plan.group_specs` to your optimizer, as described in
[Optax integration](with_optax.md) and [Auxinax integration](with_auxinax.md). The caller owns targets, the optimizer,
and the training loop; [query-segmentation training](query_training.md) shows a complete update step.

## Mask annealing

During training, EoMT applies masked attention in each query-processing block with a probability that decays to zero.
`anneal_mask_state(step, start_steps, end_steps, *, power=0.9)` computes one retention probability per block,
`(1 - progress) ** power`, where progress runs from 0 at the block's start step to 1 at its end step; at and after the
end step the probability is exactly 0. Pass the result as `mask_state` together with a training key:

```python
start_steps, end_steps = (0, 100), (100, 200)  # one entry per query-processing block

step = 50
state = anneal_mask_state(step, start_steps, end_steps)
print(state.probabilities)  # [0.536, 1.0]
train_output = model(image, key=jr.fold_in(jr.PRNGKey(6), step), inference=False, mask_state=state)
```

Store the step and the schedule boundaries with the checkpoint, so a resumed run uses the same mask policy.

## Mask-free inference

Once every block's schedule has ended, `mask_free_eomt` turns masking off. The resulting model computes only the final
prediction and needs no key:

```python
terminal = anneal_mask_state(200, start_steps, end_steps)
inference_model = mask_free_eomt(model, terminal)
prediction = inference_model(image).final
assert inference_model(image).auxiliary == ()
```

`mask_free_eomt` raises `ValueError` unless every probability in the state is zero. Disabling masks on an intermediate
checkpoint changes its evaluation behavior and needs separate validation.

## Checkpoints

Save full EoMT weights with `meristax.serialization.save_model` and restore them into the same architecture with
`load_weights`:

```python
archive = save_model(Path("eomt"), model, {"num_classes": 5, "num_queries": 8, "num_blocks": 2})
template = mxvm.EoMT(backbone, num_classes=5, num_queries=8, num_blocks=2, key=jr.PRNGKey(7))
restored = load_weights(template, path=archive)
assert jnp.allclose(restored.queries, model.queries)
```

## Reference

The numerical reference in `tests/data/eomt_tiny_reference.npz` was generated from the
[EoMT authors' implementation](https://github.com/tue-mps/eomt) at revision `7bd19ddd621c5c6adedcd260458a34783cd4a45f`.
Its provenance and generation command are in `tests/data/reference_provenance.json`.
