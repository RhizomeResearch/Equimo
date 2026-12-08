# LP-FT

LP-FT (Kumar et al. 2022) fine-tunes in two stages: first train a linear probe on frozen features, then unfreeze the
backbone and continue from the trained head. Starting full fine-tuning from a trained head instead of a random one
distorts pretrained features less. `mxft.lpft()` returns an `LPFTRecipe` that prepares the model and plan for each
stage; you run the training in between.

## Two stages

The example uses a tiny ViT with stochastic depth and a plain-JAX training function that scales each group's learning
rate by its `GroupSpec.lr_multiplier`:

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
    drop_path_rate=0.1,
    key=jr.PRNGKey(0),
)
images = jr.normal(jr.PRNGKey(1), (4, 3, 32, 32))
labels = jnp.array([0, 1, 2, 3])


def loss_fn(trainable, frozen, images, labels, key):
    model = eqx.combine(trainable, frozen)
    keys = jr.split(key, images.shape[0])
    logits = jax.vmap(lambda image, k: model(image, key=k, inference=False))(images, keys)
    return softmax_cross_entropy_with_integer_labels(logits, labels).mean()


def train(stage, *, steps, learning_rate, key):
    plan = stage.plan
    multipliers = jax.tree.map(lambda label: plan.group_specs[label].lr_multiplier, plan.labels)

    @eqx.filter_jit
    def step(trainable, key):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(trainable, plan.frozen, images, labels, key)
        update = lambda p, g, m: p - learning_rate * m * g
        return jax.tree.map(update, trainable, grads, multipliers), loss

    trainable = plan.trainable
    for step_key in jr.split(key, steps):
        trainable, loss = step(trainable, step_key)
    return plan.combine(trainable)


recipe = mxft.lpft()

stage1 = recipe.prepare_stage1(model)
print(stage1.plan.report.target_paths)  # ('head.weight', 'head.bias')
trained_stage1 = train(stage1, steps=3, learning_rate=0.1, key=jr.PRNGKey(2))

stage2 = recipe.prepare_stage2(base_model=model, stage1_model=trained_stage1)
print(sorted(stage2.plan.group_specs))  # block_00_decay, ..., embed_decay, head_decay, norm_no_decay
tuned = train(stage2, steps=3, learning_rate=0.01, key=jr.PRNGKey(3))
```

Each `prepare_stage*` call returns a `FineTuneStage` with `name`, `model`, and `plan`. Train `stage.model` through
`stage.plan`, not the original model.

## What each stage does

| Stage | Model                                                                                   | Default trainable spec       | Labels                        |
| ----- | --------------------------------------------------------------------------------------- | ---------------------------- | ----------------------------- |
| 1     | the base model with stochastic depth and every dropout outside the head disabled        | `TrainableSpec(mode="head")` | uniform (`decay=1.0`)         |
| 2     | the base model with the trained stage-1 head transferred onto it (`mxft.transfer_head`) | `TrainableSpec(mode="full")` | `LLRDConfig()` (`decay=0.75`) |

Stage 1 disables stochastic depth, `eqx.nn.Dropout`, and the dropout of every fine-tuning module (LoRA and DoRA
wrappers, adapters, prefix and prompt tuning, fine-tuning heads) outside the head, so the head trains on deterministic
features. Stage 2 starts from the original base model, which restores its configured stochastic regularization. Tune
this with
`mxft.lpft(stage1=..., stage2=..., stage2_labels=..., stage1_policy=mxft.StagePolicy(...), head_selector=...)`; for
example, freeze the patch embedding in stage 2:

```python
recipe = mxft.lpft(
    stage2=mxft.TrainableSpec(mode="full", freeze=mxft.TargetSpec(tags_any=("embedding.patch",))),
    stage2_labels=mxft.LLRDConfig(decay=0.65),
)
stage2 = recipe.prepare_stage2(base_model=model, stage1_model=trained_stage1)
```

Stage 2 usually runs at a lower learning rate than stage 1; choosing it is up to your optimizer setup.

## Lower-level builders

`recipe.stage1_plan(model)` returns only the stage-1 plan, built from the same deterministic stage-1 model:
`recipe.stage1_plan(model).combine()` equals `recipe.prepare_stage1(model).model`. `recipe.stage2_plan(model)` builds a
stage-2 plan on a model whose head you already transferred or replaced yourself. With `preserve_trained_head=False`,
`prepare_stage2` and `stage2_plan` raise `ValueError`: reset or replace the head on the model explicitly before building
the stage-2 plan. `mxft.prepare_lpft_stage1_model` and `mxft.prepare_lpft_stage2_model` expose the two model
transformations on their own.

To run stage 1 as a probe on cached features, see the [linear probe guide](linear_probe.md).
