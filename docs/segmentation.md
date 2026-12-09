# Segmentation

Meristax has two query-based segmentation heads for Vision Transformer backbones: EoMT, which injects learned queries
into the last blocks of the encoder, and PMT, a trainable plain mask decoder on a frozen encoder. Both predict a set of
query masks with class scores, which `meristax.vision.segmentation` turns into semantic maps, panoptic segments and
instance masks. This page covers inference and post-processing; for training see the links at the end. For promptable
and open-vocabulary segmentation, see [SAM 3.1](sam3.md).

## Query predictions

Both models take one unbatched `[3, H, W]` image, normalized for the backbone, with `H` and `W` divisible by the patch
size; batch with `jax.vmap`. Each prediction holds:

- `class_logits`, shape `(Q, K + 1)`: scores over the `K` classes for each of the `Q` queries, the last column being "no
  object";
- `mask_logits`, shape `(Q, H / 4, W / 4)`: one mask per query, before the sigmoid, at a quarter of the input
  resolution.

The output has `final`, the last prediction, and `auxiliary`, a tuple of earlier predictions used for deep supervision
in training. Masked attention, on by default, restricts each query to its predicted mask in the query blocks. Each query
keeps its mask with a per-block probability (1 unless a `mask_state` from the training schedule is passed), drawn with a
PRNG key, so with masked attention on both models need a `key` even at inference.

## EoMT

`EoMT(backbone, num_classes, num_queries=100, num_blocks=4, *, key, masked_attention=True)` runs the first blocks of a
`VisionTransformer` on the patch tokens, then prepends `num_queries` learned queries for the last `num_blocks` blocks.
The backbone must be headless (`num_classes=0`), built with `dynamic_img_size=True`, and have a square power-of-two
patch of at least 8. `num_classes` excludes the no-object class. Backbones whose registers follow the patches (`vit5_*`)
work too: the query attention masks cover only the patch tokens, and the class and register tokens stay visible to every
query.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import meristax.vision.models as mxvm
from meristax.vision.models.eomt import anneal_mask_state, mask_free_eomt

backbone = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=16,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=0,
    dynamic_img_size=True,
    key=jr.PRNGKey(0),
)
eomt = mxvm.EoMT(backbone, num_classes=3, num_queries=4, num_blocks=1, key=jr.PRNGKey(1))

image = jr.normal(jr.PRNGKey(2), (3, 32, 48))
output = eomt(image, key=jr.PRNGKey(3))  # inference=True is the default
prediction = output.final
assert prediction.class_logits.shape == (4, 3 + 1)
assert prediction.mask_logits.shape == (4, 32 // 4, 48 // 4)
assert len(output.auxiliary) == 1  # one per query block

try:
    eomt(image)
except ValueError as error:
    assert "explicit PRNG key" in str(error)
```

Once training has annealed every mask probability to zero, `mask_free_eomt` returns the same model with masked attention
off. It then runs without a key and returns no auxiliary predictions.
`anneal_mask_state(step, start_steps, end_steps, *, power=0.9)` computes the per-block probabilities; here every block's
schedule has ended at step 100:

```python
terminal = anneal_mask_state(100, start_steps=(0,), end_steps=(100,))
keyless = mask_free_eomt(eomt, terminal)
prediction = keyless(image).final
assert keyless(image).auxiliary == ()

images = jr.normal(jr.PRNGKey(4), (2, 3, 32, 48))
batched = eqx.filter_jit(jax.vmap(lambda x: keyless(x).final))(images)
assert batched.mask_logits.shape == (2, 4, 8, 12)
```

`mask_free_eomt` raises unless the state is terminal, because disabling masks early changes the model's behavior. A
model built with `masked_attention=False` also runs without a key. With masks on, pass one key per image to `jax.vmap`.

`joint_features(x, ...)` (also available as `features`) returns the final normalized tokens in query, prefix, patch
order, and `token_trace(...)` the joint tokens at every prediction point.

With a pretrained backbone (new, randomly initialized queries and heads; load a trained EoMT checkpoint with
`meristax.serialization.load_weights` for meaningful predictions):

```python docs-test:network
import jax.numpy as jnp
import jax.random as jr
import meristax.vision.models as mxvm

dinov3 = mxvm.dinov3_vits16_pretrain_lvd1689m(pretrained=True)
eomt = mxvm.EoMT(dinov3, num_classes=19, num_queries=100, num_blocks=4, key=jr.PRNGKey(1))
photo = jnp.zeros((3, 512, 512))  # ImageNet-normalized pixels
eomt_prediction = eomt(photo, key=jr.PRNGKey(2)).final  # masks: (100, 128, 128)
```

## PMT

`PMT(backbone, num_classes, *, key, config=None, backbone_id="unbound", input_view="native", class_ontology=None)`
freezes a ViT encoder and trains a `PlainMaskDecoder` that reads normalized tokens from the encoder blocks listed in
`config.taps`. The backbone must be headless, be built with `dynamic_img_size=True`, and have a square power-of-two
patch of at least 8; local RoPE is optional. The decoder rotates only the patch tokens. It reuses the encoder's RoPE
only when that is DINOv3's (DINOv3, EUPE, LingBot-Vision). Any other encoder, including a dynamic-size `vit5_*` and
encoders with only a learned position embedding, gets the decoder's own theta-100 DINOv3 patch RoPE, as the reference
does (tue-mps/pmt `image/models/pmt.py` lines 49-55 and 158-166 at 0e80372). `PMTConfig.small()`, `.base()` and
`.large()` hold the published decoder sizes (Small is the default: width 384, six heads, taps `(2, 5, 8, 11)`, six
blocks, 100 queries); their keyword arguments override fields, and `config.dim` must equal the backbone width.

Build PMT through `eqx.nn.make_with_state`, which returns the model and its `eqx.nn.State`. The default GroupNorm
decoder has an empty state, and the call takes or omits it; `norm_layer="batchnorm"` keeps running statistics in the
state.

```python
from meristax.vision.models import PMTConfig

pmt_backbone = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=16,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=0,
    dynamic_img_size=True,
    use_local_pos_embed=True,
    key=jr.PRNGKey(0),
)
config = PMTConfig.small(dim=16, num_heads=2, hidden_dim=16, taps=(0, 1), num_blocks=2, num_queries=4)
pmt, state = eqx.nn.make_with_state(mxvm.PMT)(
    pmt_backbone,
    3,
    key=jr.PRNGKey(1),
    config=config,
    backbone_id="tiny-vit",
    class_ontology=("road", "car", "sky"),
)
assert not pmt.is_stateful()

output = pmt(image, key=jr.PRNGKey(3))
assert output.final.mask_logits.shape == (4, 8, 12)
assert len(output.auxiliary) == 2  # one per masked-attention decoder block

output, state = pmt(image, state, key=jr.PRNGKey(3))  # passing the state returns it
```

`encode(image)` runs the frozen encoder once and returns `PMTFeatures`: the tapped token levels (class, register and
patch tokens), the patch grid and positional geometry, and the encoder's identity (`backbone_id` and a SHA-256
`backbone_digest` of its arrays). `decode(features, ...)` runs only the decoder, so cached features can serve several
decoder steps. Decoding raises when the features come from a different encoder, even one with the same `backbone_id`.

```python
features = pmt.encode(image)
assert features.grid_size == (4, 6)
assert [level.shape for level in features.levels] == [(1 + 4 + 24, 16)] * 2
cached = pmt.decode(features, key=jr.PRNGKey(3))
```

With `norm_layer="batchnorm"`, training calls update the running statistics across the batch axis named `"pmt_batch"`;
carry the returned state to the next step:

```python
bn_pmt, bn_state = eqx.nn.make_with_state(mxvm.PMT)(
    pmt_backbone,
    3,
    key=jr.PRNGKey(1),
    config=PMTConfig.small(
        dim=16, num_heads=2, hidden_dim=16, taps=(0, 1), num_blocks=2, num_queries=4, norm_layer="batchnorm"
    ),
    backbone_id="tiny-vit",
)
assert bn_pmt.is_stateful()
outputs, bn_state = jax.vmap(
    lambda x, k: bn_pmt(x, bn_state, inference=False, key=k),
    axis_name="pmt_batch",
    out_axes=(0, None),
)(images, jr.split(jr.PRNGKey(5), 2))
```

`meristax.vision.pmt_checkpoint` saves and restores PMT models. `save_pmt_checkpoint` writes the encoder, decoder,
normalization state and mask schedule; `save_pmt_decoder` writes only the decoder, bound to the exact encoder digest,
`backbone_id`, input view and class ontology, so it loads only onto the same encoder. Both write a checkpoint directory
at exactly the path you pass (a `str` or `os.PathLike`): `config.json`, `model.safetensors` and, for a BatchNorm PMT,
`state.safetensors`. The loaders take a template model and return `(model, state, mask_state)`. A template that does not
match raises `ValueError` naming the recorded settings that differ, before any tensor is read; `kind` means the
checkpoint needs the other loader (`load_pmt_checkpoint` for full checkpoints, `load_pmt_decoder` for decoder-only
ones).

```python
from pathlib import Path

from meristax.vision.pmt_checkpoint import (
    load_pmt_checkpoint,
    load_pmt_decoder,
    save_pmt_checkpoint,
    save_pmt_decoder,
)

full_path = save_pmt_checkpoint(Path("pmt_full"), pmt, state=state)
decoder_path = save_pmt_decoder(Path("pmt_decoder"), pmt, state=state)

template, template_state = eqx.nn.make_with_state(mxvm.PMT)(
    pmt_backbone, 3, key=jr.PRNGKey(9), config=config, backbone_id="tiny-vit",
    class_ontology=("road", "car", "sky"),
)
restored, restored_state, mask_state = load_pmt_checkpoint(full_path, template, state=template_state)
restored, restored_state, mask_state = load_pmt_decoder(decoder_path, template, state=template_state)
```

With a pretrained DINOv3 backbone (a new decoder; train it or load a PMT checkpoint before using its predictions):

```python docs-test:network
import equinox as eqx
import jax.random as jr
import meristax.vision.models as mxvm

dinov3 = mxvm.dinov3_vits16_pretrain_lvd1689m(pretrained=True)
pmt_dinov3, pmt_state = eqx.nn.make_with_state(mxvm.PMT)(
    dinov3, 19, key=jr.PRNGKey(1), backbone_id="dinov3_vits16_pretrain_lvd1689m"
)
```

## Semantic and panoptic maps

`meristax.vision.segmentation` converts `(Q, h, w)` mask logits and `(Q, K + 1)` class logits from either model into
maps. All functions take one image's prediction (vmap them over a batch) and compute the softmax and sigmoid in float32.

| Function                                                                                                                | Result                                                                                                                                                         |
| ----------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `semantic_scores(mask_logits, class_logits, *, output_size=None)`                                                       | `(K, H, W)` per-class scores: class softmax without no-object, times mask sigmoid, summed over queries                                                         |
| `semantic_class_map(...)`                                                                                               | `(H, W)` argmax of `semantic_scores`                                                                                                                           |
| `panoptic_predictions(mask_logits, class_logits, *, stuff_classes, mask_threshold=0.8, overlap_threshold=0.8)`          | `PanopticPrediction(class_ids, segment_ids)`, `(H, W)` each; void pixels have class `K` and segment `-1`; each thing gets its own segment, stuff classes merge |
| `resize_mask_logits(mask_logits, size)`                                                                                 | `(Q, *size)` half-pixel bilinear resize of the logits                                                                                                          |
| `restore_panoptic_mask_logits(mask_logits, *, padded_size, resized_size, output_size)`                                  | logits upsampled to the padded input, cropped to the resized image, and resized to the original image                                                          |
| `semantic_crop_origins(scaled_size, crop_size)`, `merge_semantic_crops(crop_scores, origins, scaled_size, output_size)` | sliding-window crop positions, and the averaged merge of per-crop scores resized to the original image                                                         |

Resize the logits, never the probabilities, to the output geometry. `output_size=` does this inside `semantic_scores`:

```python
from meristax.vision.segmentation import (
    merge_semantic_crops,
    panoptic_predictions,
    resize_mask_logits,
    restore_panoptic_mask_logits,
    semantic_class_map,
    semantic_crop_origins,
    semantic_scores,
)

prediction = keyless(image).final
scores = semantic_scores(prediction.mask_logits, prediction.class_logits, output_size=(32, 48))
assert scores.shape == (3, 32, 48)
class_map = semantic_class_map(prediction.mask_logits, prediction.class_logits, output_size=(32, 48))

full_logits = resize_mask_logits(prediction.mask_logits, (32, 48))
panoptic = panoptic_predictions(full_logits, prediction.class_logits, stuff_classes=(0, 2))
assert panoptic.class_ids.shape == panoptic.segment_ids.shape == (32, 48)
```

When the input was resized and padded on the right and bottom, `restore_panoptic_mask_logits` undoes both. Here a 75 x
112 photo was resized to 32 x 48 and padded to 32 x 56 (a multiple of the patch size):

```python
padded = jnp.pad(image, ((0, 0), (0, 0), (0, 8)))
padded_prediction = keyless(padded).final  # masks at (8, 14)
restored = restore_panoptic_mask_logits(
    padded_prediction.mask_logits,
    padded_size=(32, 56),
    resized_size=(32, 48),
    output_size=(75, 112),
)
panoptic = panoptic_predictions(restored, padded_prediction.class_logits, stuff_classes=(0, 2))
assert panoptic.class_ids.shape == (75, 112)
```

For sliding-window semantic segmentation, scale the shorter side to the crop size, run the model on evenly spaced crops,
and average the overlapping scores. The crops must cover the scaled image; `merge_semantic_crops` raises otherwise.

```python
scaled = jr.normal(jr.PRNGKey(6), (3, 32, 80))  # shorter side scaled to the 32-pixel crop
origins = semantic_crop_origins((32, 80), (32, 32))
assert origins == ((0, 0), (0, 24), (0, 48))

crops = jnp.stack([scaled[:, top : top + 32, left : left + 32] for top, left in origins])
crop_predictions = jax.vmap(lambda x: keyless(x).final)(crops)
crop_scores = jax.vmap(lambda p: semantic_scores(p.mask_logits, p.class_logits, output_size=(32, 32)))(
    crop_predictions
)
merged = merge_semantic_crops(crop_scores, origins, scaled_size=(32, 80), output_size=(60, 150))
assert merged.shape == (3, 60, 150)
```

## Mask operations

For instance-style outputs, the same module has fixed-shape operations on boolean `(N, H, W)` masks, usable under `jit`:

- `iou_matrix(a, b)`: intersection over union, `(len(a), len(b))`, 0 when both masks are empty;
- `iom_matrix(a, b)`: intersection over the smaller mask's area, 0 when either mask is empty;
- `non_greedy_iom_nms(masks, threshold)`: keep mask for masks sorted by decreasing score, where every mask, kept or not,
  suppresses later masks whose IoM with it exceeds `threshold`;
- `greedy_iom_nms(masks, scores, candidates, threshold)`: classic greedy NMS by IoM in score order (stable sort), where
  only kept masks suppress and masks outside `candidates` take no part;
- `boxes_from_masks(masks)`: `(N, 4)` `(x_min, y_min, x_max, y_max)` pixel extents, zeros for an empty mask;
- `remove_overlaps(masks)`: gives each pixel to the first mask covering it, for masks sorted by decreasing priority.

```python
from meristax.vision.segmentation import (
    boxes_from_masks,
    greedy_iom_nms,
    iom_matrix,
    iou_matrix,
    non_greedy_iom_nms,
    remove_overlaps,
)

masks = jnp.zeros((3, 8, 8), bool)
masks = masks.at[0, 0:4, 0:4].set(True)  # 16 pixels
masks = masks.at[1, 0:4, 2:6].set(True)  # 16 pixels, 8 shared with mask 0
masks = masks.at[2, 1:3, 1:3].set(True)  # 4 pixels, inside mask 0
scores = jnp.array([0.9, 0.8, 0.7])

assert jnp.allclose(iou_matrix(masks, masks)[0, 1], 8 / 24)
assert jnp.allclose(iom_matrix(masks, masks)[0, 2], 1.0)
assert non_greedy_iom_nms(masks, threshold=0.6).tolist() == [True, True, False]
assert greedy_iom_nms(masks, scores, jnp.ones(3, bool), threshold=0.4).tolist() == [True, False, False]
assert boxes_from_masks(masks).tolist() == [[0, 0, 3, 3], [2, 0, 5, 3], [1, 1, 2, 2]]
assert remove_overlaps(masks).sum(axis=(1, 2)).tolist() == [16, 8, 0]
```

To build boolean masks from a model prediction, threshold its resized logits, for example
`resize_mask_logits(prediction.mask_logits, (H, W)) > 0`.

## Training

- [EoMT fine-tuning](finetuning/eomt.md): the full fine-tuning plan, mask annealing, and evaluation protocol.
- [PMT fine-tuning](finetuning/pmt.md): the decoder-only plan, BatchNorm state, feature caching and checkpoints.
- [Query-segmentation training](finetuning/query_training.md): Hungarian matching, point sampling and Mask2Former-style
  losses for both models.
- [`examples/query_segmentation_training.py`](../examples/query_segmentation_training.py): a complete training loop.
- [SAM 3.1](sam3.md): concept and interactive segmentation, and video tracking.
