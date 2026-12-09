# Plain mask transformer training

`meristax.vision.models.PMT` joins a frozen dynamic-size ViT to a trainable plain mask decoder (`PlainMaskDecoder`) that
reads several encoder taps and predicts class and mask logits from learned queries. This page covers building and
training PMT: the decoder-only plan, BatchNorm state, encoder-feature reuse, mask annealing, and checkpoints. Losses and
matching are on [query-segmentation training](query_training.md); semantic and panoptic post-processing is in
[segmentation](../segmentation.md).

## Build a model

PMT needs a feature-only (`num_classes=0`) ViT built with `dynamic_img_size=True` and a square power-of-two patch of at
least 8. RoPE is optional. The decoder reuses the encoder's RoPE when it is DINOv3's (DINOv3, EUPE, LingBot-Vision). For
any other encoder, with another RoPE or only a learned position embedding, it rotates patches with its own theta-100
DINOv3 RoPE, as the reference does. Shipped `dinov2_*` and `vit5_*` presets are not dynamic-size, and DINOv2's patch 14
is not a power of two (the reference resamples DINOv2 to patch 16). `PMTConfig` sets the decoder: the tiny one below
reads taps after blocks 0 and 1.

```python
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm
from meristax.vision.pmt_checkpoint import (
    load_pmt_checkpoint,
    load_pmt_decoder,
    save_pmt_checkpoint,
    save_pmt_decoder,
)

backbone = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=0,
    dynamic_img_size=True,
    use_local_pos_embed=True,
    key=jr.PRNGKey(0),
)
config = mxvm.PMTConfig.small(dim=32, num_heads=2, hidden_dim=32, taps=(0, 1), num_blocks=2, num_queries=8)
model = mxvm.PMT(backbone, 5, key=jr.PRNGKey(1), config=config, backbone_id="tiny-vit")

image = jr.normal(jr.PRNGKey(2), (3, 32, 32))
output = model(image, key=jr.PRNGKey(3))
assert output.final.class_logits.shape == (8, 6)  # (queries, classes + no-object)
assert output.final.mask_logits.shape == (8, 8, 8)
assert len(output.auxiliary) == 2  # one per masked-attention block
```

Input contract: one unbatched `(channels, height, width)` image, already preprocessed for the backbone, with height and
width divisible by the patch size; batch with `jax.vmap`. The second positional argument is the number of classes, which
excludes the extra no-object class. `output.final` is the last prediction, and `output.auxiliary` holds one prediction
made immediately before each masked-attention block. With masked attention on (the default), every call needs a PRNG
key, including evaluation calls; [mask-free evaluation](#mask-annealing-and-mask-free-evaluation) removes it.

`PMTConfig.small()` is the default configuration: 384 channels, six heads, six decoder blocks, taps at `(2, 5, 8, 11)`,
and 100 queries. `PMTConfig.base()` and `PMTConfig.large()` select the authors' Base and Large widths, heads, and taps,
and keyword overrides change any field (`PMTConfig.small(num_queries=200)` is the authors' Small instance-segmentation
query count). With pretrained DINOv3 Small weights (license terms in
[pretrained weight licenses](../../LICENSES/pretrained/README.md)):

```python docs-test:network
import jax.random as jr

import meristax.vision.models as mxvm

dinov3 = mxvm.dinov3_vits16_pretrain_lvd1689m(pretrained=True)
pmt = mxvm.PMT(dinov3, 19, key=jr.PRNGKey(1), backbone_id="dinov3_vits16_pretrain_lvd1689m")
photo = jr.normal(jr.PRNGKey(2), (3, 512, 512))  # use a preprocessed image
pmt_output = pmt(photo, key=jr.PRNGKey(3))
```

The decoder is newly initialized: train it, or load a trained PMT checkpoint, before using its predictions. For
LingBot-Vision Small, use `mxvm.lingbot_vits16(pretrained=True)` and a distinct `backbone_id`. A decoder trained on one
backbone is a new transfer experiment on the other, even when width and taps match.

## Decoder-only plan

`meristax.finetune.vision.pmt_head_finetune(model, *, state=None)` selects every decoder and lateral parameter and
excludes the whole encoder, including its final norm, position components, and tokens:

```python
plan = mxft.vision.pmt_head_finetune(model)
print(plan.report.trainable_params, "of", plan.report.total_params, "parameters train")
```

For the Small configuration on either Small backbone with three classes, the plan reports 29,204,740 total and 7,603,588
trainable parameters; two float32 optimizer slots for the trainable leaves take 60,828,704 bytes, excluding gradients,
step counters, and activations. Recompute these numbers when the class count, precision, norm, or decoder configuration
changes.

## Lateral normalization and state

The default lateral norm is GroupNorm, with `nearest_power_of_2_divisor(dim, norm_max_group)` groups per tap
(`norm_max_group=32` by default). GroupNorm normalizes each image independently and needs no model state. `layernorm`,
`rmsnorm`, and `none` are other stateless choices; `norm_kwargs` passes supported norm options.

The original implementation uses SyncBatchNorm over images and tokens (class and register tokens included), with epsilon
`1e-5`, momentum `0.1`, affine scale and bias, and an unbiased running variance. `norm_layer="batchnorm"` is the
single-host equivalent. It needs explicit state, built with `eqx.nn.make_with_state`, and a batch axis named
`"pmt_batch"` during training. GroupNorm and BatchNorm checkpoints are distinct architectures.

```python
bn_config = mxvm.PMTConfig.small(
    dim=32, num_heads=2, hidden_dim=32, taps=(0, 1), num_blocks=2, num_queries=8, norm_layer="batchnorm"
)
bn_model, state = eqx.nn.make_with_state(mxvm.PMT)(
    backbone, 5, key=jr.PRNGKey(1), config=bn_config, backbone_id="tiny-vit"
)
bn_plan = mxft.vision.pmt_head_finetune(bn_model, state=state)  # raises ValueError without state

images = jr.normal(jr.PRNGKey(4), (4, 3, 32, 32))
keys = jr.split(jr.PRNGKey(5), 4)
outputs, state = jax.vmap(
    lambda x, k: bn_model(x, state, inference=False, key=k),
    axis_name="pmt_batch",
    out_axes=(0, None),
)(images, keys)

eval_output, state = bn_model(image, state, key=jr.PRNGKey(6))  # inference uses running statistics
```

Every image in the batch must be an independently sampled image. For padded batches, pass `example_valid=False` for the
padded rows so BatchNorm excludes them from statistics and counts. For synchronized statistics across devices, add the
device axis with `norm_kwargs={"axis_name": ("pmt_batch", "devices")}`; [query-segmentation training](query_training.md)
covers distributed reductions, empty batches, and state replay. Carry the returned state into the next step and save it
with the model.

A stateless (GroupNorm) model called without `state` returns only the output. Passing a state, even `None`, always
returns `(output, state)`, which keeps one call site for both kinds.

## Reusing encoder features

The encoder is frozen, so its features can be computed once and decoded several times. `encode(image)` returns a
`PMTFeatures` cache, and `decode(features, ...)` takes the same state, key, mode, and mask arguments as the model call:

```python
features = model.encode(image)
decoded = model.decode(features, key=jr.PRNGKey(3))
assert jnp.allclose(decoded.final.mask_logits, output.final.mask_logits)
```

The cache stores the selected normalized encoder tokens in the encoder's token order, their grid and positional
geometry, and a SHA-256 digest of the encoder arrays plus the declared input view. Decoding rejects features from a
different encoder even when its descriptive `backbone_id` matches. The digest is computed when PMT is constructed, so
build a new PMT after replacing or casting the encoder arrays. Reuse features only while the encoder, input
preprocessing, and view are unchanged.

`encoder_features(image)` returns the final normalized encoder tap in the encoder's token order (class/register/patch,
or class/patch/register for `vit5_*`); `features(image)` returns the same array and accepts unused `key` and `inference`
arguments for the generic feature interface. Neither contains decoder query tokens. `model.num_prefix_tokens` and
`model.num_suffix_tokens` give the number of class and register tokens before and after the patches, so
`meristax.finetune.extract_features(model, image, pool="mean_patch")` averages only the patch tokens. The decoder
rotates only the patch tokens, as the reference does, even when the encoder rotates its registers. Without a class token
in the encoder, `pool="cls"` raises and `"auto"` averages the patches.

## Mask annealing and mask-free evaluation

`mxvm.anneal_pmt_mask_state(step, start_steps, end_steps, *, power=0.9)` computes one polynomial mask-retention
probability per decoder block, as `anneal_mask_state` does for [EoMT](eomt.md#mask-annealing). Pass the result as
`mask_state` during training and save it with the decoder. Once every probability is zero,
`mxvm.mask_free_pmt(model, mask_state)` disables intermediate predictions and masking; the result needs no key:

```python
start_steps, end_steps = (0, 100), (100, 200)  # one entry per decoder block
mask_state = mxvm.anneal_pmt_mask_state(50, start_steps, end_steps)
train_output = model(image, key=jr.PRNGKey(7), inference=False, mask_state=mask_state)

terminal = mxvm.anneal_pmt_mask_state(200, start_steps, end_steps)
eval_model = mxvm.mask_free_pmt(model, terminal)
assert eval_model(image).auxiliary == ()
```

Mask-free evaluation changes the evaluation path; validate it for the trained checkpoint.

## Checkpoints

`meristax.vision.pmt_checkpoint` saves either a full checkpoint (encoder, decoder, normalization state, and mask
schedule state) or a decoder-only checkpoint, each a checkpoint directory with `config.json`, `model.safetensors` and,
for a BatchNorm PMT, `state.safetensors`. Decoder-only checkpoints are bound to the exact encoder digest (arrays and
RoPE settings; a decoder that owns its RoPE also records it, so artifacts from a decoder that reused a non-DINOv3
encoder RoPE do not load into it), feature and positional configuration, input view, and ordered class ontology, so give
the model a descriptive `backbone_id` and a `class_ontology` before saving one. Both loaders take a template of the same
architecture, return `(model, state, mask_state)`, and use the bounded checkpoint reader; pass `limits=` for a stricter
local budget. A stateless PMT may pass the empty state that `eqx.nn.make_with_state` returns. A template that does not
match raises `ValueError` naming the recorded settings that differ, before any tensor is read.

```python
full_path = save_pmt_checkpoint(Path("pmt_full"), bn_model, state=state, mask_state=mask_state)
template, template_state = eqx.nn.make_with_state(mxvm.PMT)(
    backbone, 5, key=jr.PRNGKey(8), config=bn_config, backbone_id="tiny-vit"
)
restored, restored_state, restored_mask_state = load_pmt_checkpoint(full_path, template, state=template_state)

ontology = ("road", "sidewalk", "building", "vegetation", "sky")
named = mxvm.PMT(backbone, 5, key=jr.PRNGKey(1), config=config, backbone_id="tiny-vit", class_ontology=ontology)
decoder_path = save_pmt_decoder(Path("pmt_decoder"), named)
matching = mxvm.PMT(backbone, 5, key=jr.PRNGKey(9), config=config, backbone_id="tiny-vit", class_ontology=ontology)
restored_decoder, _, _ = load_pmt_decoder(decoder_path, matching)
```

## Reference

The tiny numerical fixture `tests/data/pmt_tiny_reference.npz` was generated from the
[PMT authors' implementation](https://github.com/tue-mps/pmt) at revision `0e803722aa5737a242b383dec1b90c2c66b86baa` by
`models/qualify_pmt.py`. `tests/data/pmt_dinov3_taps_reference.npz` holds all four normalized taps of the pinned
official DINOv3 Small checkpoint; its generator is `models/qualify_pmt_dinov3.py`. Hashes and schemas are in
`tests/data/reference_provenance.json`. The authors' [paper](https://arxiv.org/abs/2603.25398) describes the
architecture.
