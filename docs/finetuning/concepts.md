# Concepts

Meristax fine-tuning is model surgery plus PyTree planning. `prepare_finetune` splits an Equinox model into a trainable
and a frozen PyTree, labels every trainable leaf with an optimizer group, and records a fingerprinted report of the
split. Read this page first: every other fine-tuning guide builds on the `FineTunePlan` it describes. For an end-to-end
walkthrough see the [tutorial](tutorial.md).

## Trainable and frozen partitions

Equinox has no PyTorch-style `requires_grad`. A leaf is trainable when it is present in the PyTree you differentiate and
hand to the optimizer. `prepare_finetune` builds that tree from a `TrainableSpec`:

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm

key = jr.PRNGKey(0)
model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=10,
    key=key,
)
images = jr.normal(jr.PRNGKey(1), (4, 3, 32, 32))
labels = jnp.array([0, 1, 2, 3])

plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="head"))
trainable, frozen = plan.trainable, plan.frozen
print(plan.report.trainable_params, "of", plan.report.total_params, "parameters train")
print(plan.report.target_paths)  # ('head.weight', 'head.bias')

restored = plan.combine(trainable)  # eqx.combine(trainable, plan.frozen)
```

Frozen leaves are `None` in `plan.trainable`, so they never reach the gradient or the optimizer state. A frozen patch
embedding does not get a zero learning rate; it is absent. `plan.combine(new_trainable)` rejoins updated leaves with the
frozen tree.

## A training step

The package ships no optimizer or training loop. A plain-JAX SGD step differentiates only the trainable partition:

```python
from meristax.core.ops import softmax_cross_entropy_with_integer_labels


def loss_fn(trainable, frozen, images, labels):
    model = eqx.combine(trainable, frozen)
    logits = jax.vmap(lambda image: model(image, inference=True))(images)
    return softmax_cross_entropy_with_integer_labels(logits, labels).mean()


@eqx.filter_jit
def sgd_step(trainable, frozen, images, labels, learning_rate=0.1):
    loss, grads = eqx.filter_value_and_grad(loss_fn)(trainable, frozen, images, labels)
    trainable = jax.tree.map(lambda p, g: p - learning_rate * g, trainable, grads)
    return trainable, loss


for _ in range(3):
    trainable, loss = sgd_step(trainable, plan.frozen, images, labels)
tuned = plan.combine(trainable)
```

Real runs use per-group learning rates and weight decay from `plan.labels` and `plan.group_specs`; see
[Optax integration](with_optax.md) and [Auxinax integration](with_auxinax.md).

## What a plan contains

`FineTunePlan` is a frozen dataclass with these fields:

| Field            | Contents                                                                                                   |
| ---------------- | ---------------------------------------------------------------------------------------------------------- |
| `trainable`      | Parameters passed to the optimizer; frozen leaves are `None`.                                              |
| `frozen`         | Everything else: frozen parameters, buffers, and non-array fields.                                         |
| `labels`         | Optimizer-group label per trainable leaf (`None` elsewhere), shaped like the model.                        |
| `group_specs`    | `label -> GroupSpec`: learning-rate multiplier, weight-decay flag, depth, tags, and roles.                 |
| `trainable_mask` | Boolean tree, `True` on trainable leaves.                                                                  |
| `param_info`     | `ParamInfo` per leaf: path, tags, role, depth, label, and trainability.                                    |
| `identities`     | `ParamIdentity` per leaf: stable logical ID, module ID, role, layout, and fused-projection segment.        |
| `model_state`    | The `eqx.nn.State` passed to `prepare_finetune` (BatchNorm statistics), or `None`.                         |
| `state_policy`   | `StatePolicy` describing how training, SAM second passes, and weight averaging treat that state.           |
| `feature_spec`   | The [`FeatureSpec`](feature_specs.md) passed to `prepare_finetune`, or `None`.                             |
| `aux_losses`     | `AuxLossSpec` declarations for auxiliary losses the caller adds (see [regularization](regularization.md)). |
| `lineage`        | `ModelLineage` binding the plan to a base model, checkpoint, and preprocessing.                            |
| `report`         | `TrainableReport`: parameter counts, selected paths, per-leaf metadata, and fingerprints.                  |

```python
print(plan.group_specs["head_decay"].lr_multiplier, plan.group_specs["head_decay"].weight_decay)
print(jax.tree.leaves(plan.labels))  # ['head_decay', 'head_no_decay']
print(sum(jax.tree.leaves(plan.trainable_mask)))  # 2 trainable leaves
```

## Reports and fingerprints

`plan.report.to_dict()` is a JSON-compatible inventory of logical IDs, shapes, dtypes, roles, tags, selected leaves, and
effective optimizer groups. Save its `plan_fingerprint` with the optimizer checkpoint. After rebuilding a plan from a
restored model, validate it before restoring optimizer state:

```python
import json

saved_fingerprint = plan.report.plan_fingerprint
json.dumps(plan.report.to_dict())

rebuilt = mxft.prepare_finetune(tuned, trainable=mxft.TrainableSpec(mode="head"))
mxft.validate_plan(rebuilt, expected_fingerprint=saved_fingerprint)
```

The fingerprint covers structure and group policy; parameter updates do not change it. `validate_plan` raises
`ValueError` on any mismatch.

`GroupSpec.tags` holds the tags shared by every leaf assigned to a label, so a tag-based optimizer rule applies to a
whole group or not at all; `GroupSpec.tags_all` holds the tags of any of its leaves. `GroupSpec.role` is the first
leaf's role; use `GroupSpec.roles` and `GroupSpec.mixed_roles` when tooling needs every leaf's role.

## Non-goals

Optimizers, schedules, distributed training, dataloaders, feature caches, experiment tracking, and training loops stay
with the caller.
