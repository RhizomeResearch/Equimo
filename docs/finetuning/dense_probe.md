# Spatial linear probe

`meristax.finetune.vision.make_dense_probe` composes an explicit spatial feature contract with a pointwise `LinearHead`,
giving a per-patch linear readout for dense tasks such as semantic segmentation probing. One call consumes one image and
returns raw class-first logits shaped `(classes, grid_h, grid_w)`; map it with `jax.vmap` to get
`(batch, classes, grid_h, grid_w)`. For an image-level readout, use the [linear probe](linear_probe.md) instead.

## Build a probe

The example uses a tiny random-init ViT. Images are unbatched `(channels, height, width)` float arrays; a 32x32 image
with 8x8 patches gives a 4x4 grid. The probe defaults to `inference=True`, so evaluation needs no key.

```python
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm
from meristax.serialization import load_weights, save_model

backbone_config = dict(
    img_size=32, in_channels=3, dim=32, patch_size=8, num_heads=2, depths=[2], num_classes=0
)
backbone = mxvm.VisionTransformer(**backbone_config, key=jr.PRNGKey(0))

spatial_features = mxft.FeatureSpec(
    endpoint="forward_features",
    output_layout="BNC",
    token_selection="patches",
    pooling=None,
    return_metadata=True,
)
probe = mxft.vision.make_dense_probe(
    backbone,
    in_features=32,  # backbone width
    out_features=3,  # classes
    key=jr.PRNGKey(1),
    feature_spec=spatial_features,
)

image = jr.normal(jr.PRNGKey(2), (3, 32, 32))
images = jr.normal(jr.PRNGKey(3), (2, 3, 32, 32))
logits = probe(image)
batch_logits = jax.vmap(probe)(images)
assert logits.shape == (3, 4, 4)
assert batch_logits.shape == (2, 3, 4, 4)
```

The feature specification is required. It must describe either row-major `BNC` patch tokens
(`token_selection="patches"`) or all features of a `BCHW` endpoint (`token_selection="all"`), be unpooled, keep a single
feature level, and set `return_metadata=True`. Token outputs are reshaped only from the `grid_size` the backbone
publishes through its `feature_metadata` hook; the probe never infers a square grid from the token count. Class and
register tokens are removed by the feature contract before projection. Channel-first feature maps are moved to a
last-axis linear projection and returned in class-first order.

Without `head=`, the probe's head is `LinearHead(..., weight_init="normal_0.01")`: `normal(0.01)` weights with a zero
bias, as in the DINOv2 and DINOv3 linear segmentation heads, but without their BatchNorm or dropout. `make_dense_probe`
replaces the backbone's head with an identity when one resolves, and rejects a user-supplied `head` whose input or
output width differs from `in_features` and `out_features`. At call time the probe rejects missing grid geometry,
several feature levels, and a feature width that differs from the head. It performs no spatial interpolation and
computes no loss: upsample the logits to the label resolution in your training code.

For a backbone that is not a Meristax ViT, see
[`examples/finetuning/dense_probe_vit.py`](../../examples/finetuning/dense_probe_vit.py), which implements the
`features` and `feature_metadata` endpoints on a small custom module.

## Trainability

The probe owns separate `backbone` and `head` fields, so the head-only plan of a linear probe applies unchanged:

```python
head_only = mxft.prepare_finetune(probe, trainable=mxft.TrainableSpec(mode="head"))
assert head_only.report.target_paths == ("head.linear.weight", "head.linear.bias")
```

To train the head plus chosen transformer blocks, select them by path prefix. Meristax ViTs store blocks in chunks, so
the second block of the first chunk is `backbone.blocks.0.blocks.1`:

```python
head_and_blocks = mxft.prepare_finetune(
    probe,
    trainable=mxft.TrainableSpec(
        mode="surgical",
        target=mxft.TargetSpec(include=("head", "backbone.blocks.0.blocks.1")),
    ),
)
print(head_and_blocks.report.trainable_params, "of", head_and_blocks.report.total_params)
```

`mxft.partial_ft_last_k_blocks(probe, k=1, train_norm=False)` selects the last `k` blocks in execution order without
spelling out paths; see [full and partial fine-tuning](partial_full.md).

## Full-model checkpoints

Store a probe with a partially tuned backbone as a full model with `meristax.serialization.save_model`; PEFT deltas
(`save_delta`) do not cover it. Record everything needed to rebuild the wrapper in `model_config`: the backbone
constructor arguments, the feature specification, the head dimensions, the output layout, and the plan fingerprint.

```python
tuned = head_and_blocks.combine(head_and_blocks.trainable)  # after training
model_config = {
    "wrapper": "dense_probe",
    "backbone": backbone_config,
    "feature_spec": asdict(spatial_features),
    "head": {"in_features": 32, "out_features": 3},
    "output_layout": "CHW",
    "plan_fingerprint": head_and_blocks.report.plan_fingerprint,
}
archive = save_model(Path("dense_probe"), tuned, model_config)  # writes dense_probe.tar.lz4

# Rebuild the same wrapper and static configuration, then load the arrays into it.
template = mxft.vision.make_dense_probe(
    mxvm.VisionTransformer(**backbone_config, key=jr.PRNGKey(10)),
    in_features=32,
    out_features=3,
    key=jr.PRNGKey(11),
    feature_spec=spatial_features,
)
restored = load_weights(template, path=archive, expected_model_config=model_config)
assert jnp.allclose(restored(image), tuned(image))

restored_plan = mxft.prepare_finetune(
    restored,
    trainable=mxft.TrainableSpec(
        mode="surgical",
        target=mxft.TargetSpec(include=("head", "backbone.blocks.0.blocks.1")),
    ),
)
mxft.validate_plan(restored_plan, expected_fingerprint=model_config["plan_fingerprint"])
```

`expected_model_config` makes `load_weights` raise `ValueError` when the archive was recorded with a different
configuration, such as other head dimensions, feature extraction, or output layout. Validate the rebuilt plan against
the recorded fingerprint before an optimizer takes ownership of its parameters. See [Serialization](serialization.md)
for archive integrity and limits, and [Checkpoints](../checkpoints.md) for the full-model format.
