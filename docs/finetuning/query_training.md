# Query-segmentation training

`meristax.vision.query_training` supplies JAX-native matching, point sampling, and set losses for models whose outputs
implement `QuerySegmentationOutput`, such as [EoMT](eomt.md) and [PMT](pmt.md). Use it to train these models with your
own optimizer and loop: it has no optimizer or training-loop dependency, and model inference does not import it. The
Hungarian solver runs on the JAX device, supports `jit` and `vmap`, and calls no host solver or callback. For inference
post-processing (semantic maps, panoptic segments), see [segmentation](../segmentation.md).

## A training step

The example builds a tiny EoMT, two images with their target sets, and runs one plain SGD update on the
[full fine-tuning plan](eomt.md#fine-tuning-plan). Matching and point sampling run inside the differentiated function;
the loss differentiates only the predictions.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm
from meristax.vision.query_training import (
    QueryLossConfig,
    QueryTargets,
    match_queries,
    prepare_query_loss,
    query_matching_costs,
    query_segmentation_loss,
    reduce_query_losses,
    sample_query_points,
)

backbone = mxvm.VisionTransformer(
    img_size=16,
    in_channels=3,
    dim=16,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=0,
    dynamic_img_size=True,
    key=jr.PRNGKey(0),
)
model = mxvm.EoMT(backbone, num_classes=2, num_queries=3, num_blocks=1, key=jr.PRNGKey(1))
plan = mxft.vision.eomt_full_finetune(model)

# Two 16x16 images; each has up to T=2 target slots.
images = jr.normal(jr.PRNGKey(2), (2, 3, 16, 16))
left = jnp.indices((16, 16))[1] < 8
everywhere = jnp.ones((16, 16), bool)
per_image = [
    QueryTargets(jnp.array([0, 1]), jnp.stack((left, ~left)).astype(jnp.float32), jnp.array([True, True]), everywhere),
    # The second image has one object; its second slot is padding.
    QueryTargets(jnp.array([1, 0]), jnp.stack((~left, left)).astype(jnp.float32), jnp.array([True, False]), everywhere),
]
targets = jax.tree.map(lambda *leaves: jnp.stack(leaves), *per_image)

config = QueryLossConfig(matching_num_points=64, loss_num_points=64)  # small budgets for a tiny example


def example_loss(model, image, target, key):
    forward_key, sampling_key = jr.split(key)
    output = model(image, key=forward_key, inference=False)
    context = prepare_query_loss(output, target, key=sampling_key, config=config)
    return query_segmentation_loss(output, target, context)


@eqx.filter_jit
@eqx.filter_value_and_grad(has_aux=True)
def batch_loss(trainable, images, targets, key):
    model = plan.combine(trainable)
    keys = jr.split(key, images.shape[0])
    per_example = jax.vmap(example_loss, in_axes=(None, 0, 0, 0))(model, images, targets, keys)
    result = reduce_query_losses(per_example)  # sum numerators and denominators, then divide
    return result.total, result.is_valid


(loss, is_valid), grads = batch_loss(plan.trainable, images, targets, jr.PRNGKey(3))
if not bool(is_valid & jnp.isfinite(loss)):
    raise RuntimeError("Invalid loss; update rejected.")
trainable = jax.tree.map(lambda p, g: p - 1e-3 * g, plan.trainable, grads)
model = plan.combine(trainable)
```

`QueryTargets` validates one target set, so build one per image and stack them for `vmap`. Swap the SGD line for an
optimizer that reads `plan.labels` and `plan.group_specs` ([Optax](with_optax.md), [Auxinax](with_auxinax.md)).
[`examples/query_segmentation_training.py`](../../examples/query_segmentation_training.py) is the same update as a
standalone script.

`prepare_query_loss` returns a `QueryLossContext`: `context.final` and `context.auxiliary` hold the assignments,
matching points, and per-target mask-loss points. Pass the same context to `query_segmentation_loss` again to replay the
objective without resampling. The caller binds a context to the targets and the stochastic forward pass it was prepared
for; it does not hash model arrays or detect reuse after a parameter update.

## Targets and supervision

Pass one `QueryTargets(class_ids, masks, target_valid, spatial_valid, *, example_valid=True)` per image:

| Field           | Shape     | Meaning                                                     |
| --------------- | --------- | ----------------------------------------------------------- |
| `class_ids`     | `(T,)`    | Integer task class indices in `[0, C)`                      |
| `masks`         | `(T,H,W)` | Target membership in `[0, 1]` on supervised pixels          |
| `target_valid`  | `(T,)`    | Boolean; true marks a present target slot                   |
| `spatial_valid` | `(H,W)`   | Boolean; true marks a supervised, unpadded pixel            |
| `example_valid` | scalar    | Boolean, defaults to true; false excludes the whole example |

Prediction class logits have shape `(Q, C+1)`, where index `C` is no-object. Mask logits have shape `(Q, Hm, Wm)` and
can differ in resolution from the targets. The static target capacity must satisfy `0 <= T <= Q`, even when some slots
are invalid. Validity here means inclusion in the loss; it is distinct from feature-exclusion masks.

Target validity is authoritative. A valid target with an empty mask remains a target, so the data adapter must mark
absent classes or objects as invalid slots. Values in invalid slots and ignored pixels can be arbitrary; they are
removed before arithmetic or indexing. Active class IDs and mask values must be valid, and supervised predictions must
be finite.

An image with supervised pixels but no valid target slot supplies negative supervision: its queries receive no-object
classification loss. An image with no supervised pixel, or with `example_valid=False`, contributes zero to every loss
and normalizer. For partially annotated images, the adapter declares the target set according to the task's
annotation-completeness policy; these utilities cannot tell an absent object from an unannotated one.

## Loss configuration

`QueryLossConfig` has separate `(class, mask BCE, Dice)` `cost_weights` (matching) and `loss_weights` (objective), both
defaulting to `(2, 5, 5)`, plus `no_object_weight=0.1`. Matching points are always sampled uniformly. Mask-loss points
use `sampling_policy="uncertainty"` by default, with `oversample_ratio=3` and `importance_sample_ratio=0.75`; set
`sampling_policy="uniform"` for uniform loss points only. `matching_num_points` and `loss_num_points` both default to
12,544; they are positive static integers, so small examples and tests should set small counts.

Each auxiliary output is matched independently by default. `auxiliary_matching="reuse_final"` reuses the final
assignment, while each prediction still samples its own loss points. `auxiliary_weights=None` gives every auxiliary
output unit weight, `()` disables auxiliary losses, and a tuple supplies one nonnegative weight per auxiliary output in
model execution order. `result.total` is the weighted sum of the final and auxiliary losses, without division by decoder
depth. Keys are folded in by prediction index (the final prediction is index zero), then split between matching and loss
sampling.

Malformed shapes or static configuration raise errors. Invalid active values give `result.is_valid=False` and
`result.total=NaN`, and the matcher reports `assignment.is_valid`. This device-side failure signal lets the training
loop reject the update instead of silently repairing invalid predictions: always check `is_valid` and a finite loss
before committing parameters or model state, as the step above does.

## Costs and matching

`query_matching_costs(prediction, targets, points, *, config)` exposes the `(Q, T)` cost matrices of one prediction, and
`match_queries(costs, target_valid)` solves the assignment. They are what `prepare_query_loss` runs internally; call
them directly to inspect a match:

```python
image, target = images[0], jax.tree.map(lambda leaf: leaf[0], targets)
prediction = model(image, key=jr.PRNGKey(4)).final

points = sample_query_points(target.spatial_valid, key=jr.PRNGKey(5), num_points=32)
costs = query_matching_costs(prediction, target, points, config=config)
assignment = match_queries(costs.total, target.target_valid)
assert costs.total.shape == (3, 2)  # (queries, target slots)
print(assignment.query_indices, assignment.valid)  # query matched to each target slot; -1 when unmatched
```

The classification cost is the negative class probability, with the no-object entry included in the softmax. The mask
cost is the BCE averaged over sampled valid points. The Dice cost is `1 - (2 * sum(p*y) + 1) / (sum(p) + sum(y) + 1)`,
where `p = sigmoid(mask_logits)`. Invalid target columns are zero and excluded by `match_queries`.

`match_queries` assigns every valid target to a distinct query and returns fixed-capacity indices in target order, with
`-1` for invalid slots. The solver processes targets in index order, chooses the lowest column index when search
distances tie, and keeps an existing predecessor on equal costs: tie handling is deterministic, but assignments are not
guaranteed to be lexicographically minimal. Worst-case work is `O(T²Q)` and cost storage `O(TQ)`; cost construction uses
matrix products rather than a `Q*T*P` tensor. Every assignment loop is bounded, and float32 overflow returns an invalid
assignment instead of continuing an infeasible search.

## Loss terms and reductions

Each prediction's result exposes `LossTerm` statistics with `.numerator`, `.denominator`, and `.value`.
`query_prediction_loss(prediction, targets, context, *, config)` evaluates the unweighted terms of a single prediction
and its `PredictionLossContext`; `query_segmentation_loss` applies it to the final and auxiliary predictions.
Classification uses the [stable integer-label cross-entropy](classification_losses.md), which keeps nonzero losses and
target gradients for confident predictions.

| Term           | Numerator                                                         | Denominator                                                                                    |
| -------------- | ----------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Classification | Sum of weighted query negative log-likelihoods                    | Sum of query weights; matched queries have weight 1, unmatched queries have `no_object_weight` |
| Mask BCE       | Sum of each matched mask's mean BCE over its valid sampled points | Number of matched masks                                                                        |
| Dice           | Sum of matched masks' smoothed Dice losses                        | Number of matched masks                                                                        |

Empty denominators stay zero and evaluate to zero loss. Results also expose `supervised_examples` and `matched_masks`.
`reduce_query_losses(result, *, axis=0, axis_name=None)` sums numerators and denominators over a vmapped batch before
division; averaging per-image scalar losses would weight images differently. `axis_name="devices"` also reduces across a
named device axis, and `axis=None` skips the local reduction (useful inside a named map). Each auxiliary output keeps
separate statistics. These reductions do not aggregate parameter gradients or implement optimizer accumulation.

## Point sampling

`sample_query_points(spatial_valid, *, key, num_points, mask_logits=None, ...)` returns `PointSamples` with normalized
`(x, y)` coordinates and boolean validity. Pixel centers are `((x+0.5)/W, (y+0.5)/H)`. Uniform sampling picks valid
pixel cells with replacement and jitters within the chosen cell; one valid pixel is enough, and an empty domain returns
all-invalid samples. With `mask_logits`, uncertainty sampling keeps the points with the lowest absolute interpolated
logits from an oversized uniform pool, then adds fresh uniform points; ties keep candidate order. Uniform outputs have
shape `(P, 2)`, uncertainty outputs `(Q, P, 2)`.

`sample_mask_points(masks, points, *, spatial_valid=None)` samples masks at shared `(P, 2)` coordinates and returns
values and validity; `vmap` it for per-mask points. It uses half-pixel bilinear interpolation, with border extension for
prediction logits. For targets, pass `spatial_valid`: invalid and out-of-bounds neighbors contribute neither values nor
weights, and the remaining weights are renormalized. Points without support return zero and `False`, so ignored target
pixels never become background negatives. Validity-normalized targets and border-extended predictions deliberately
differ from the zero-padded `grid_sample` of the reference implementations at boundaries; no upstream random-stream or
boundary parity is claimed. Sensitive calculations and losses run in float32, also for bfloat16 model outputs.

## PMT normalization and state

PMT and `PlainMaskDecoder` accept `example_valid` on their forward and `decode` calls. For BatchNorm lateral norms,
`example_valid=False` excludes the image from all lateral moments and observation counts; it does not change the frozen
encoder or the tokens the mask model sees. Pass finite inputs for padded images. Decide normalization participation
independently of pixel annotation validity; for supervised training that excludes wholly unlabeled images, pass
`targets.supervised`.

For multi-device training, name both the batch and device axes in the norm configuration:

```python
distributed_config = mxvm.PMTConfig.small(
    norm_layer="batchnorm",
    norm_kwargs={"axis_name": ("pmt_batch", "devices")},
)
```

Then use `jax.vmap(..., axis_name="pmt_batch", out_axes=(0, None))` inside `jax.pmap(..., axis_name="devices")`.
BatchNorm reduces valid sums and observation counts across both axes, then centered squared deviations. Training
normalization uses the population variance and the running variance the unbiased estimate. Class and register tokens
count as observations. A device with no valid image still participates in collectives. A globally empty batch returns
zero normalization outputs and leaves the running state unchanged; a nonempty batch with a single observation is
rejected. The state counter counts nonempty normalization updates, not observations.

The default axis is `"pmt_batch"`. Explicit collective axes are recorded in `norm_kwargs` and checked when a checkpoint
loads; inference does not need them bound. The qualified distributed route is `pmap`; `shard_map` with nested batch
collectives is not qualified on the tested JAX version.

Pass image batches and mutable normalization state as explicit arguments to compiled training steps, including under
`pmap`. Return the normalization state as auxiliary output of the differentiated forward and commit it once, when the
update is accepted. Preparation and loss evaluation do not call the model again. If you recompute a forward on purpose,
replay its keys, attention-mask state, sampling context, and incoming normalization state; reusing a prepared context
also avoids selecting different points when roundoff changes an uncertainty tie between eager and compiled execution.
Equinox state is single-use in eager execution: copy a saved state (for example with `jax.tree.map(lambda x: x, state)`)
before a replay, and do not feed the provisional updated state into the recomputation.

## Ownership

Data adapters own the ontology, target-set conversion, annotation completeness, paired geometry, and validity
construction. Training applications own coefficient and budget selection, metrics, normalization participation, skipping
all-ignore updates, and evaluation policy. Optimizer integrations own gradient aggregation, accumulation, update
rejection, state rollback, and counters. Complete run checkpoints must also bind optimizer state, data position,
configuration, and random streams; the model checkpoint helpers do not replace that.

## References and evidence

The implementation is grounded in these pinned sources:

- [Optax Hungarian assignment](https://github.com/google-deepmind/optax/blob/225a7079f4630bf75bee94ec78de9aa69c60fab3/optax/assignment/_hungarian_algorithm.py),
  adapted for padded targets and fixed-capacity results; see `NOTICE`.
- [Mask2Former matcher](https://github.com/facebookresearch/Mask2Former/blob/161be514814ea63440fae520d2ec72707b62ba54/mask2former/modeling/matcher.py)
  and
  [criterion](https://github.com/facebookresearch/Mask2Former/blob/161be514814ea63440fae520d2ec72707b62ba54/mask2former/modeling/criterion.py),
  for the class, BCE, and Dice mathematics.
- [PointRend sampling](https://github.com/facebookresearch/detectron2/blob/9f8d35e653674932fbe7a579feee36ed9dc8e8c5/projects/PointRend/point_rend/point_features.py),
  for interpolation coordinates and uncertainty selection.
- [PMT criterion defaults](https://github.com/tue-mps/pmt/blob/0e803722aa5737a242b383dec1b90c2c66b86baa/image/training/mask_classification_semantic.py),
  for the starting weights and sampling budgets.

`tests/data/query_training_reference.json` contains values and gradients generated by the upstream functions, with
source digests and environment versions; `models/qualify_query_training.py` reproduces it from digest-verified source
files without importing Meristax. Offline tests also compare tiny assignments with exhaustive enumeration, larger cases
with SciPy, and normalization outputs and gradients with independent NumPy calculations over concatenated valid
observations. Distributed tests use two logical CPU devices. Accelerator performance, multi-host execution, and
pretrained training runs need separate qualification.
