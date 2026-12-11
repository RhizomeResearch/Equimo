# Auxinax Integration

[Auxinax](https://github.com/RhizomeResearch/auxinax) is a JAX/Optax optimizer library with a plan-aware fine-tuning
subsystem, `auxinax.finetune`. It compiles a Meristax `FineTunePlan` into an `OptimizerBundle`: an Optax transform
grouped by the plan's labels, with `init`, `update`, `eval_params` (evaluation views such as EMA or Schedule-Free
averages), and a `report` that lists every group's effective learning rate and weight decay. Around that it provides
schedules, gradient clipping and accumulation, LoRA+, 8-bit and structured optimizers, SAM/ASAM steps, an AdaLoRA rank
controller, optimizer-state migration between stages, and optimizer-state checkpoints. Use it when you want these
without writing per-label Optax transforms yourself; [Optax integration](with_optax.md) shows the hand-written
alternative.

Install it next to Meristax:

```bash
pip install "auxinax>=3.0"
```

## Compatibility

The examples on this page run with Meristax 3.0 and Auxinax 3.0. `auxinax.finetune` reads a plan through its
`trainable`, `frozen`, `labels`, `group_specs`, and `identities` fields. The update-step helpers use
`combine(trainable)` to rebuild the model. Auxinax also provides `auxinax.integrations.meristax` for operations that use
Meristax directly. The two packages were tested together for mixed-precision updates, replicated optimizer state,
sharded batches, and checkpoint replay. [AdamW measurements](adamw_performance.md),
[reproducible benchmark](../../benchmarks/adamw_training.py)

Auxinax cannot restore optimizer-state checkpoints written by releases before 2.0: finish those runs with the release
that wrote them or start the optimizer state afresh. Auxinax 3.0 changed the updates of several methods, so only some
2.x optimizer states resume
([resuming a 2.x run](https://github.com/RhizomeResearch/auxinax/blob/main/docs/finetuning/compatibility.md#resuming-a-2x-run)).
Model weights and deltas saved by Meristax are unaffected. See the
[Auxinax repository](https://github.com/RhizomeResearch/auxinax) for its changelog and migration guide.

Two names exist in both libraries with different meanings:

| Name            | `meristax.finetune` (`mxft`)                                                                                                                       | `auxinax.finetune` (`axft`)                                                                                                                                      |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `StatePolicy`   | Frozen dataclass describing model-state semantics (`training`, `sam_second_pass`, `averaging`), stored on the plan as `plan.state_policy`          | `Literal` naming how optimizer state migrates between stages (`"reset_all"`, `"preserve_shared"`, `"preserve_exact_group"`)                                      |
| `validate_plan` | `validate_plan(plan, *, expected_fingerprint=None) -> None`: recomputes the report from `plan.combine()` and checks the `sha256:` plan fingerprint | `validate_plan(plan, *, allow_empty_groups=False) -> NormalizedPlan`: checks the structural contract and returns normalized groups and Auxinax's own fingerprint |

Keep the `mxft.` and `axft.` prefixes to tell them apart.

## Setup

Every example on this page uses a tiny random-initialized `VisionTransformer` with a 4-class `LinearHead` (unbatched
input `(3, 16, 16)`, `float32`; logits `(4,)`) and synthetic data whose classes are separable. The loss maps the
unbatched model over the batch with `jax.vmap`; it calls the model with `inference=True` because the model has no
dropout (pass per-example keys and `inference=False` when it does, as in the [tutorial](tutorial.md#5-train)). The plan
trains LoRA factors and the head with layer-wise learning-rate decay:

```python docs-test:requires=auxinax,optax
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import auxinax.finetune as axft

import meristax.finetune as mxft
import meristax.vision.models as mxvm

model_key, head_key, lora_key, data_key = jr.split(jr.PRNGKey(0), 4)
backbone = mxvm.VisionTransformer(
    img_size=16,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=0,
    key=model_key,
)
model = mxft.replace_head(backbone, mxft.LinearHead(32, 4, key=head_key))

labels = jnp.arange(16) % 4
images = jr.normal(data_key, (16, 3, 16, 16)) + labels[:, None, None, None]


def loss_fn(model, images, labels):
    logits = jax.vmap(lambda x: model(x, inference=True))(images)
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


lora_spec = mxft.TrainableSpec(mode="peft", method_name="lora")
lora_model = mxft.apply_lora(model, mxft.LoRAConfig(rank=4, alpha=8.0), key=lora_key)
plan = mxft.prepare_finetune(lora_model, trainable=lora_spec, labels=mxft.LLRDConfig(decay=0.8))
print(sorted(plan.group_specs))
```

## Compile a grouped AdamW

`axft.adamw_from_plan` validates the plan, builds one AdamW group per plan label, and wraps it with clipping, the
nonfinite-update guard, and accumulation. Its main options:

| Argument                                                | Default                | Meaning                                                                                                                |
| ------------------------------------------------------- | ---------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `total_steps`                                           | `None`                 | Schedule length in updates; required by every schedule except `"constant"`                                             |
| `base_lr`                                               | `5e-4`                 | Peak learning rate before group multipliers                                                                            |
| `schedule`                                              | `"warmup_cosine"`      | `"constant"`, `"warmup_cosine"`, `"cosine_annealing"`, `"wsd"`, `"linear"`, `"polynomial"`, or a `axft.ScheduleConfig` |
| `weight_decay`                                          | `0.05`                 | Decoupled weight decay for groups the plan decays; `*_no_decay` groups always get 0                                    |
| `b1`, `b2`, `eps`                                       | `0.9`, `0.999`, `1e-6` | AdamW moments; `eps` is not Optax's `1e-8`                                                                             |
| `clip_global_norm`                                      | `1.0`                  | Global-norm clipping over all trainable leaves; `None` disables it                                                     |
| `accumulation_steps`, `accumulation`                    | `1`, `None`            | Microbatches per applied update, or an `axft.AccumulationConfig` (for example Flora sketches)                          |
| `moment_dtype`                                          | `None` (float32)       | Storage dtype of the AdamW moments                                                                                     |
| `lora_b_lr_ratio`                                       | `None`                 | LoRA+ learning-rate ratio for `lora_B` groups (see [LoRA+](#lora))                                                     |
| `group_rules`                                           | `()`                   | `axft.GroupRule` overrides (see [Group rules](#group-rules))                                                           |
| `ema`, `swa`                                            | `None`                 | `axft.EMAConfig` / `axft.SWAConfig` evaluation views                                                                   |
| `axis_name`, `gradient_policy`, `precision`, `sharding` | `None`                 | Collective axes, nonfinite policy, mixed precision, and state sharding                                                 |

```python docs-test:requires=auxinax,optax
optim = axft.adamw_from_plan(
    plan,
    total_steps=20,
    base_lr=3e-3,
    schedule="warmup_cosine",
    weight_decay=0.05,
    clip_global_norm=1.0,
    accumulation_steps=1,
    moment_dtype=jnp.float32,
)
opt_state = optim.init(plan.trainable)

for row in optim.report.group_table():
    print(f"{row['label']:24s} lr={row['effective_lr']:.2e} wd={row['weight_decay']} params={row['params']}")
```

```text
head_decay               lr=3.00e-03 wd=0.05 params=128
head_no_decay            lr=3.00e-03 wd=0.0 params=4
lora_A_block_00_decay    lr=2.40e-03 wd=0.05 params=256
lora_A_block_01_decay    lr=3.00e-03 wd=0.05 params=256
lora_B_block_00_decay    lr=2.40e-03 wd=0.05 params=512
lora_B_block_01_decay    lr=3.00e-03 wd=0.05 params=512
```

How the plan flows into the optimizer:

- Each plan label becomes one group. Its effective learning rate is `base_lr * group.lr_multiplier * rule multipliers`:
  the plan's LLRD multiplier is applied exactly once, here `0.8` for block 0.
- `*_no_decay` groups get zero weight decay whatever `weight_decay` or the rules say.
- `init` runs on `plan.trainable`, where frozen leaves are `None`, so frozen leaves have no optimizer state and get no
  updates. Auxinax rejects a plan whose trees do not align, whose trained leaves lack a label, a `group_specs` entry, or
  a unique logical ID, or whose `*_no_decay` group enables weight decay.

`optim.report.group_table(verbose=True)` (also `policy_table()`) adds the base rate, the plan and rule multipliers,
tags, and matched rules; `print(optim.report)` gives a text summary. The bundle wraps an Optax transform (`optim.tx`):
`optim.update(grads, opt_state, trainable)` returns `(updates, opt_state)`, as in a hand-written loop.

## Train with `make_plan_update_step`

`axft.make_plan_update_step(plan, loss_fn, optim)` returns a step `step(trainable, opt_state, *args)` that calls
`loss_fn(plan.combine(trainable), *args)`, differentiates with respect to `trainable`, updates, and returns
`(trainable, opt_state, loss)`. Compile it with `eqx.filter_jit` (or `jax.jit`):

```python docs-test:requires=auxinax,optax
step = eqx.filter_jit(axft.make_plan_update_step(plan, loss_fn, optim))

trainable = plan.trainable
losses = []
for _ in range(20):
    trainable, opt_state, loss = step(trainable, opt_state, images, labels)
    losses.append(float(loss))
print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}")
assert losses[-1] < losses[0]

finetuned = plan.combine(trainable)
```

With `has_aux=True`, the loss returns `(loss, aux)` and the step returns that pair in place of `loss`. The step applies
updates with round-to-nearest; for master parameters, loss scaling, or stochastic rounding, Auxinax provides
`make_finetune_update_step` with a `FineTuneStepState` (see the Auxinax
[precision guide](https://github.com/RhizomeResearch/auxinax/blob/main/docs/finetuning/precision.md)).

## Group rules

`axft.GroupRule` adjusts the groups a plan emits. A rule matches a group when every field it sets matches:

| Field                    | Matches when                                                                                            |
| ------------------------ | ------------------------------------------------------------------------------------------------------- |
| `label`, `label_prefix`  | `group.label` equals / starts with the value                                                            |
| `role`                   | `group.role` equals the value; Meristax sets it to the role of the group's first leaf                   |
| `tag`                    | the value is in `group.tags`; Meristax sets these to the tags every leaf of the group shares            |
| `min_depth`, `max_depth` | `group.depth` is within the bounds; groups without a depth (head, embeddings) never match a depth bound |

Matching rules multiply their `lr_multiplier` into the group's rate. `weight_decay` (bool) or `weight_decay_value`
(float) changes the decay of groups the plan decays only; among several such rules the highest `priority` wins and a tie
with different values raises `ValueError`. `optimizer` overrides the group's optimizer where the bundle supports the
mix; unsupported combinations raise when the bundle is compiled. `name` labels the rule in reports, and `required=True`
makes compilation fail when the rule matches no group.

```python docs-test:requires=auxinax,optax
rules = (
    axft.GroupRule(role="head", lr_multiplier=10.0, name="fast_head"),
    axft.GroupRule(tag="block.0", weight_decay_value=0.1, name="first_block_wd", required=True),
)
ruled = axft.adamw_from_plan(plan, total_steps=20, base_lr=3e-3, group_rules=rules)
for row in ruled.report.group_table(verbose=True):
    print(f"{row['label']:24s} lr={row['effective_lr']:.2e} wd={row['weight_decay']} rules={row['matched_rules']}")
```

Auxinax reads only `label`, `role`, `depth`, `lr_multiplier`, `weight_decay`, and `tags` from each group spec. A
Meristax `GroupSpec` also records `tags_all` (tags of any leaf), `roles` (every leaf's role), and `mixed_roles`, but
Auxinax does not use them: when a label mixes roles, `GroupRule(role=...)` sees only the representative first role, so
match such groups by `label` or `label_prefix`, or by a tag all their leaves share.

## Optimizer recipes

A `axft.FineTuneOptimizerRecipe` bundles optimizer, schedule (`"warmup_cosine"`), and rule defaults for a fine-tuning
method. Compile one with `axft.compile_optimizer(plan, recipe=...)`:

| Recipe                                                               | Defaults (`base_lr`, `weight_decay`) | Use for                                                               |
| -------------------------------------------------------------------- | ------------------------------------ | --------------------------------------------------------------------- |
| `linear_probe_adamw(total_steps=...)`                                | `1e-3`, `0.0`                        | Head-only training (`TrainableSpec(mode="head")`, linear probes)      |
| `full_ft_adamw(total_steps=...)`                                     | `5e-4`, `0.05`                       | Full fine-tuning, usually with an LLRD plan                           |
| `partial_ft_adamw(total_steps=...)`                                  | `2e-4`, `0.05`                       | Last-k-blocks or other partial plans                                  |
| `lora_adamw(total_steps=..., lora_b_lr_ratio=None)`                  | `2e-4`, `0.0`                        | LoRA, or LoRA+ with a ratio                                           |
| `adapters_adamw(total_steps=...)`                                    | `1e-3`, `0.01`                       | Bottleneck adapters                                                   |
| `prompts_adamw(total_steps=...)`                                     | `1e-3`, `0.0`                        | Prompt and prefix tuning                                              |
| `bitfit_adamw(total_steps=...)`                                      | `1e-3`, `0.0`                        | Bias-only training                                                    |
| `head_backbone_adamw(backbone_lr=..., head_lr=..., total_steps=...)` | `backbone_lr`, `0.05` (head `0.01`)  | Discriminative head/backbone rates; adds `discriminative_adamw_rules` |

`no_decay_rules(tags)` returns rules that force zero decay for groups with the given tags; Meristax plans already put
those leaves in `*_no_decay` groups (`axft.DEFAULT_NO_DECAY_TAGS` mirrors
`meristax.core.parameters.DEFAULT_NO_DECAY_TAGS`). `bf16_mixed_precision()`, `bf16_master_free_precision()`, and
`fp16_mixed_precision()` return `PrecisionConfig` presets for the `precision=` argument.

```python docs-test:requires=auxinax,optax
recipe_optim = axft.compile_optimizer(plan, recipe=axft.lora_adamw(total_steps=20))
print({row["label"]: row["effective_lr"] for row in recipe_optim.report.group_table()})
```

## LoRA+

LoRA+ trains the `B` factor with a larger learning rate than `A`. Pass `lora_b_lr_ratio` to `adamw_from_plan` (or
`lora_adamw`, `adamw8_from_plan`, `schedule_free_adam_from_plan`): groups whose label starts with `lora_B`, or whose
tags include `lora.factor_B`, get their rate multiplied by the ratio. Meristax labels LoRA leaves `lora_A_*` and
`lora_B_*`, including with LLRD (`lora_B_block_00_decay`), so the rule needs no configuration:

```python docs-test:requires=auxinax,optax
lora_plus = axft.adamw_from_plan(plan, total_steps=20, base_lr=2e-4, weight_decay=0.0, lora_b_lr_ratio=16.0)
for row in lora_plus.report.group_table():
    print(f"{row['label']:24s} lr={row['effective_lr']:.2e}")
```

[`examples/finetuning/lora_auxinax.py`](../../examples/finetuning/lora_auxinax.py) is a standalone version.

## 8-bit and structured optimizers

The same plan compiles to other optimizer families. Each builder takes the shared arguments of `adamw_from_plan`
(`total_steps`, `base_lr`, `schedule`, `weight_decay`, `clip_global_norm`, `accumulation_steps`, `group_rules`, `ema`,
`swa`, `precision`) plus its own options:

| Builder                                                           | Optimizer                                                                                                           |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `adamw8_from_plan(..., state_quantization=...)`                   | AdamW with blockwise 8-bit moments (`axft.StateQuantizationConfig`); small and `keep_fp32_tags` leaves stay float32 |
| `galore_adamw_from_plan(..., galore=axft.GaLoreConfig(rank=...))` | GaLore: AdamW moments in a low-rank projection of large 2D gradients                                                |
| `apollo_adamw_from_plan(..., apollo=axft.APOLLOConfig())`         | APOLLO: AdamW-like scaling from random low-rank projections                                                         |
| `hybrid_aurora_adam_from_plan`                                    | Aurora orthogonalized updates for matrices, Adam for vectors and scalars                                            |
| `hybrid_prism_adam_from_plan`                                     | PRISM spectral shaping for matrices, Adam for the rest                                                              |
| `hybrid_kron_adam_from_plan(..., preconditioner_dtype=...)`       | PSGD Kron: Kronecker-factored preconditioners for every trainable leaf, with no internal Adam fallback              |
| `muon_adam_from_plan(..., muon=axft.MuonConfig())`                | Muon (Newton-Schulz orthogonalized momentum) for matrices, AdamW for the rest                                       |
| `schedule_free_adam_from_plan(..., total_steps=...)`              | Schedule-Free Adam (see [below](#schedule-free-adam))                                                               |

`axft.compile_optimizer(plan, recipe=..., method=...)` also selects Auxinax's other families with a typed config, such
as `axft.SOAPConfig()`, `axft.ShampooConfig()`, `axft.AdafactorConfig()`, `axft.DionConfig()`, or
`axft.NorMuonConfig()`, and keeps the recipe's learning rate, schedule, and rules.
`auxinax.integrations.meristax.adapter_method_from_plan(plan, "lora_pro")` returns the paired LoRA-Pro method for a LoRA
plan, and `"lora_fa"` the LoRA-FA method for an `mxft.apply_lora_fa` plan. Auxinax marks the Aurora, PRISM, Kron, and
Muon builders experimental, and their `optim.report.warnings` say so. `adamw8_from_plan` always enables quantization;
`StateQuantizationConfig` sets `block_size`, `min_size` (leaves with fewer elements keep float32 moments), and
`keep_fp32_tags`. The report's `state_policy` column shows which groups were quantized:

```python docs-test:requires=auxinax,optax
optim8 = axft.adamw8_from_plan(
    plan,
    total_steps=20,
    base_lr=3e-3,
    state_quantization=axft.StateQuantizationConfig(enabled=True, block_size=256, min_size=256),
)
opt_state8 = optim8.init(plan.trainable)
for row in optim8.report.group_table():
    print(f"{row['label']:24s} {row['state_policy']}")

aurora = axft.hybrid_aurora_adam_from_plan(plan, total_steps=20, base_lr=3e-3, weight_decay=0.05)
aurora_step = eqx.filter_jit(axft.make_plan_update_step(plan, loss_fn, aurora))
aurora_trainable, aurora_state, loss = aurora_step(plan.trainable, aurora.init(plan.trainable), images, labels)
```

## Estimate optimizer memory

`estimate_optimizer_state_memory(plan, optim)` estimates the state an optimizer will allocate before `init`, including
Kron preconditioner factors (`preconditioner_dtype=` overrides their dtype).
`optimizer_state_memory_summary(optim, opt_state)` measures an initialized state. Both report bytes `by_category` and
`by_group`:

```python docs-test:requires=auxinax,optax
estimate = axft.estimate_optimizer_state_memory(plan, optim8)
print(estimate.total_bytes, dict(estimate.by_category))
print(estimate.warnings)

summary = axft.optimizer_state_memory_summary(optim8, opt_state8)
print(summary.total_bytes, dict(summary.by_category))

kron = axft.hybrid_kron_adam_from_plan(plan, total_steps=20)
print(axft.estimate_optimizer_state_memory(plan, kron, preconditioner_dtype=jnp.bfloat16).preconditioner_bytes)
```

For single-step AdamW, AdamW8, and Kron, the estimate is a per-leaf model of moments and preconditioner factors, and its
`warnings` say what it leaves out; the measured summary also includes counters, guards and RNG keys. For other optimizer
families and for multi-step accumulation, the estimate traces the bundle's initializer, so it counts every state leaf,
including accumulation buffers.

## Schedule-Free Adam

`schedule_free_adam_from_plan` requires `total_steps` and defaults to a warmup-stable-decay schedule and zero weight
decay. Training updates the optimizer's working point; evaluate the averaged point that `eval_params` returns (its
default view, `"schedule_free"`):

```python docs-test:requires=auxinax,optax
sf = axft.schedule_free_adam_from_plan(plan, total_steps=10, base_lr=3e-3, weight_decay=0.0)
sf_state = sf.init(plan.trainable)
sf_step = eqx.filter_jit(axft.make_plan_update_step(plan, loss_fn, sf))

sf_trainable = plan.trainable
for _ in range(10):
    sf_trainable, sf_state, loss = sf_step(sf_trainable, sf_state, images, labels)

print(sf.eval_views)  # ('optimizer', 'schedule_free')
sf_model = plan.combine(sf.eval_params(sf_trainable, sf_state))
print(float(loss_fn(sf_model, images, labels)))
```

## EMA and SWA

`EMAConfig` and `SWAConfig` keep averaged parameter copies in the optimizer state;
`eval_params(trainable, opt_state, view=...)` returns `"optimizer"` (the training parameters), `"ema"`, or `"swa"` as a
trainable tree for `plan.combine`. SWA starts averaging after `start_fraction` of the run's updates (or at
`start_step`), and both views raise `ValueError` until their first average is recorded. Resolve averaged views outside
`jax.jit`; the updates themselves are jittable.

```python docs-test:requires=auxinax,optax
averaged = axft.adamw_from_plan(
    plan,
    total_steps=10,
    base_lr=3e-3,
    ema=axft.EMAConfig(enabled=True, decay=0.9),
    swa=axft.SWAConfig(enabled=True, start_fraction=0.5),
)
avg_state = averaged.init(plan.trainable)
avg_step = eqx.filter_jit(axft.make_plan_update_step(plan, loss_fn, averaged))

avg_trainable = plan.trainable
for _ in range(10):
    avg_trainable, avg_state, loss = avg_step(avg_trainable, avg_state, images, labels)

for view in averaged.eval_views:  # ('optimizer', 'ema', 'swa')
    view_model = plan.combine(averaged.eval_params(avg_trainable, avg_state, view=view))
    print(view, float(loss_fn(view_model, images, labels)))
```

`EMAConfig(include_tags=..., exclude_tags=...)` restricts the EMA to groups with given tags; excluded leaves return the
current parameters. The averages cover trainable parameters only: model state such as BatchNorm statistics is not
averaged, which is what `mxft.StatePolicy(averaging="recalibrate")`, the Meristax default, records.

## SAM and ASAM

`axft.make_sam_step` builds a two-pass sharpness-aware step: it computes gradients at the current parameters, perturbs
them by `rho` along the normalized gradient, and applies the base optimizer to the gradients at the perturbed point.
Each pass calls `loss_fn(plan.combine(trainable), *args)`. The base optimizer must use `accumulation_steps=1`; to
accumulate, give the batch a leading microbatch axis and pass `microbatch_axis=0`, which accumulates both passes before
one update. The step returns `(trainable, opt_state, info)` with `info.loss` and `info.perturbed_loss`:

```python docs-test:requires=auxinax,optax
base = axft.adamw_from_plan(plan, total_steps=10, base_lr=3e-3, accumulation_steps=1)
sam_step = eqx.filter_jit(
    axft.make_sam_step(plan=plan, base_optimizer=base, config=axft.SAMConfig(rho=0.05), loss_fn=loss_fn)
)

sam_trainable, sam_state = plan.trainable, base.init(plan.trainable)
for _ in range(3):
    sam_trainable, sam_state, info = sam_step(sam_trainable, sam_state, images, labels)
    print(f"loss {float(info.loss):.3f}  perturbed {float(info.perturbed_loss):.3f}")

print(axft.sam_cost_report(plan, axft.SAMConfig(rho=0.05)))
```

For ASAM (adaptive, scale-invariant perturbations), pass `config=axft.ASAMConfig(rho=0.5, eta=0.01)` and sweep both
values for the task. By default SAM perturbs every trainable leaf and ASAM skips bias and norm leaves (`perturb_bias`,
`perturb_norm`).

### Stateful models

`axft.make_stateful_sam_step` handles models with mutable state (`eqx.nn.State`, such as BatchNorm statistics). Its loss
is `loss_fn(model, model_state, key, *args) -> (loss, new_model_state)`, where `key` is replayed for both passes, and
its step is `step(trainable, opt_state, model_state, rng, *args) -> (trainable, opt_state, model_state, rng, info)` with
`rng` from `axft.init_rng_streams(seed)`.

Meristax records the intended state semantics in `mxft.StatePolicy`, passed to `prepare_finetune(..., state_policy=...)`
and stored as `plan.state_policy`. Auxinax does not read it; pass its fields explicitly:

| `mxft.StatePolicy` field | Auxinax behavior                                                                                                                                                                                               |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `training`               | Pass as `state_policy=` to the stateful step (`"frozen"`, `"microbatch_sequential"`, `"external"`; `"optimizer_step_aggregate"` needs a `model_state_aggregator`)                                              |
| `sam_second_pass`        | Auxinax always discards the second (perturbed) pass's state and commits the first pass's state after a finite applied update, which is `"discard"`; it has no equivalent of `"reuse_first_pass"` or `"update"` |
| `averaging`              | EMA/SWA views average parameters only; recalibrate state for an averaged view yourself (`"recalibrate"`)                                                                                                       |

```python docs-test:requires=auxinax,optax
class BatchNormNet(eqx.Module):
    fc: eqx.nn.Linear
    norm: eqx.nn.BatchNorm
    head: eqx.nn.Linear

    def __init__(self, key):
        fc_key, head_key = jr.split(key)
        self.fc = eqx.nn.Linear(8, 16, key=fc_key)
        self.norm = eqx.nn.BatchNorm(16, axis_name="batch", mode="batch")
        self.head = eqx.nn.Linear(16, 4, key=head_key)

    def __call__(self, x, state):
        x, state = self.norm(jax.nn.relu(self.fc(x)), state)
        return self.head(x), state


net, net_state = eqx.nn.make_with_state(BatchNormNet)(jr.PRNGKey(1))
state_plan = mxft.prepare_finetune(
    net,
    trainable=mxft.TrainableSpec(mode="full"),
    model_state=net_state,
    state_policy=mxft.StatePolicy(training="microbatch_sequential", sam_second_pass="discard"),
)


def stateful_loss(model, state, key, x, y):
    logits, state = jax.vmap(model, in_axes=(0, None), out_axes=(0, None), axis_name="batch")(x, state)
    return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean(), state


state_base = axft.adamw_from_plan(state_plan, total_steps=10, base_lr=1e-2)
stateful_step = eqx.filter_jit(
    axft.make_stateful_sam_step(
        plan=state_plan,
        base_optimizer=state_base,
        config=axft.SAMConfig(rho=0.05),
        loss_fn=stateful_loss,
        state_policy=state_plan.state_policy.training,
    )
)

x = jr.normal(jr.PRNGKey(2), (16, 8))
y = jnp.arange(16) % 4
st_trainable = state_plan.trainable
st_opt = state_base.init(state_plan.trainable)
st_model_state = state_plan.model_state
rng = axft.init_rng_streams(0)
for _ in range(3):
    st_trainable, st_opt, st_model_state, rng, info = stateful_step(
        st_trainable, st_opt, st_model_state, rng, x, y
    )
    print(f"loss {float(info.loss):.3f}  applied {bool(info.update_applied)}")
```

## AdaLoRA

AdaLoRA prunes adapter rank during training under a shrinking global budget. Meristax provides the fixed-shape
SVD-triplet wrappers (`mxft.apply_adalora`, with factors `P`, `singular`, `Q`), their orthogonality regularizer, and
`mxft.apply_lora_rank_pattern`, which applies rank masks. Auxinax provides the controller that scores ranks and decides
the masks. The loop:

1. `mxft.lora_rank_groups(model)` maps each adapter's canonical path (`"blocks.0.blocks.1.attn.qkv"`) to its maximum
   rank. `axft.make_adalora_controller(rank_groups, total_steps=..., config=axft.AdaLoRAControllerConfig(...))` builds
   the controller. `controller.init(factors)`, given each adapter's `axft.AdaLoRATriplet(P, singular, Q)` keyed by path,
   returns its state: a PyTree of fixed-shape arrays holding a sensitivity and an uncertainty average for every factor
   weight.
1. After each update, call `controller.update(state, factors, grads, applied=...)` with the updated triplets and the
   gradients that produced the update. Pass `applied` from `optim.update_with_status`, so that skipped or rejected
   updates do not count.
1. When `state.mask_due` is true, apply `controller.rank_pattern(state)`, a mapping from path to boolean mask, with
   `mxft.apply_lora_rank_pattern`. During training this zeroes pruned singular values and keeps their gradients; at the
   end, `final=True` installs a persistent mask.

Rank masks keep every shape fixed, so the step stays compiled and the optimizer state stays valid:

```python docs-test:requires=auxinax,optax
total_steps = 12
ada_model = mxft.apply_adalora(model, mxft.AdaLoRAConfig(rank=4, alpha=8.0), key=lora_key)
ada_plan = mxft.prepare_finetune(ada_model, trainable=mxft.TrainableSpec(mode="peft", method_name="adalora"))

controller = axft.make_adalora_controller(
    mxft.lora_rank_groups(ada_model),
    total_steps=total_steps,
    config=axft.AdaLoRAControllerConfig(target_budget=8, t_init=2, t_final=4, allocation_interval=2),
)
ada_optim = axft.adamw_from_plan(ada_plan, total_steps=total_steps, base_lr=1e-2, weight_decay=0.0)


def adalora_loss(trainable, images, labels):
    model = ada_plan.combine(trainable)
    orthogonality = mxft.adalora_orthogonality_loss(model)
    return loss_fn(model, images, labels) + controller.config.orthogonal_reg_weight * orthogonality


def triplets(tree):
    # combine() puts gradients into the model structure too, so the same paths find them.
    return {
        mxft.path_to_str(path): axft.AdaLoRATriplet(m.P, m.singular, m.Q)
        for path, m in mxft.iter_adalora_modules(ada_plan.combine(tree))
    }


@eqx.filter_jit
def adalora_step(trainable, opt_state, ada_state, images, labels):
    loss, grads = eqx.filter_value_and_grad(adalora_loss)(trainable, images, labels)
    updates, opt_state, status = ada_optim.update_with_status(grads, opt_state, trainable)
    trainable = eqx.apply_updates(trainable, updates)
    ada_state = controller.update(ada_state, triplets(trainable), triplets(grads), applied=status.update_applied)
    return trainable, opt_state, ada_state, loss


ada_trainable, ada_opt_state = ada_plan.trainable, ada_optim.init(ada_plan.trainable)
ada_state = controller.init(triplets(ada_trainable))
for _ in range(total_steps):
    ada_trainable, ada_opt_state, ada_state, loss = adalora_step(
        ada_trainable, ada_opt_state, ada_state, images, labels
    )
    if ada_state.mask_due:  # host side: zero the pruned singular values, keep every shape
        masked = mxft.apply_lora_rank_pattern(ada_plan.combine(ada_trainable), controller.rank_pattern(ada_state))
        ada_trainable = eqx.filter(masked, ada_plan.trainable_mask)
print(controller.rank_report(ada_state))

final_model = mxft.apply_lora_rank_pattern(
    ada_plan.combine(ada_trainable), controller.rank_pattern(ada_state), final=True
)
deployed = mxft.merge_peft(final_model)
```

`eqx.filter(masked, ada_plan.trainable_mask)` takes the trainable leaves back out of the masked model. The loss adds the
orthogonality penalty at the controller's `orthogonal_reg_weight`, which Auxinax records but does not apply.
`controller.report()` and `controller.rank_report(state)` summarize the schedule and the current ranks. Initializing
from factors requires `initial_budget=None` (or the full rank), `min_rank=0`, and `t_init + t_final < total_steps`. For
a custom importance rule, call `controller.init()` without factors and pass
`controller.update(state, scores, applied=...)` a `(group_count, max_rank)` array in `controller.group_names` order;
`axft.adalora_triplet_importance(P, singular, Q, grad_P, grad_singular, grad_Q)` computes the paper's instantaneous
per-rank score for one adapter.

## Stage transitions (LP-FT)

LP-FT trains a head on a frozen backbone, then fine-tunes the whole model (see [LP-FT](lpft.md)). Each stage has its own
plan and optimizer. `axft.reconfigure_optimizer` builds the stage-2 optimizer state from the stage-1 state:

- `state_policy` (Auxinax's `StatePolicy`): `"preserve_shared"` (default) keeps the moments, and Kron preconditioner and
  Lipschitz leaves, of parameters trained in both stages when their shapes match, and initializes the rest.
  `"preserve_exact_group"` keeps only state leaves whose optimizer-state path is unchanged (same group), and
  `"reset_all"` starts fresh.
- `counter_policy`: `"restart_schedule"` (default) resets every clock, so the stage-2 schedule starts at zero;
  `"continue_global_step"` keeps all compatible clocks; `"continue_optimizer_step_with_new_schedule"` keeps the
  optimizer and schedule clock and resets the nonfinite-guard, accumulation, and averaging clocks.

Pass the compiled stage-2 bundle as `new_bundle` (or a recipe as `new_recipe`); the call returns
`(bundle, state, report)`:

```python docs-test:requires=auxinax,optax
lpft = mxft.lpft(stage2_labels=mxft.LLRDConfig(decay=0.8))
stage1 = lpft.prepare_stage1(model)
stage1_optim = axft.compile_optimizer(stage1.plan, recipe=axft.linear_probe_adamw(total_steps=5, base_lr=1e-2))
stage1_state = stage1_optim.init(stage1.plan.trainable)
stage1_step = eqx.filter_jit(axft.make_plan_update_step(stage1.plan, loss_fn, stage1_optim))
stage1_trainable = stage1.plan.trainable
for _ in range(5):
    stage1_trainable, stage1_state, loss = stage1_step(stage1_trainable, stage1_state, images, labels)

stage2 = lpft.prepare_stage2(base_model=model, stage1_model=stage1.plan.combine(stage1_trainable))
stage2_compiled = axft.compile_optimizer(stage2.plan, recipe=axft.full_ft_adamw(total_steps=5, base_lr=1e-3))
stage2_optim, stage2_state, migration = axft.reconfigure_optimizer(
    old_plan=stage1.plan,
    old_bundle=stage1_optim,
    old_state=stage1_state,
    new_plan=stage2.plan,
    new_bundle=stage2_compiled,
    state_policy="preserve_shared",
    counter_policy="restart_schedule",
)
print(len(migration.preserved_param_leaves), "head leaves keep their moments")
print(len(migration.initialized_param_leaves), "backbone leaves start fresh")
print(dict(migration.clock_behavior))

stage2_step = eqx.filter_jit(axft.make_plan_update_step(stage2.plan, loss_fn, stage2_optim))
stage2_trainable, stage2_state, loss = stage2_step(stage2.plan.trainable, stage2_state, images, labels)
```

The report also lists preserved, initialized, dropped, and incompatible state leaves, leaves whose group changed, and
state bytes before and after. Model parameters and deltas stay with Meristax: `prepare_stage2` transfers the trained
head onto the base model.

## Optimizer-state checkpoints

Auxinax serializes optimizer state separately from the model.
`axft.make_state_checkpoint(optim, opt_state, *, model_checkpoint_id, ...)` packages the state with a manifest (plan
fingerprint, group table, optimizer settings), and
`axft.restore_state_checkpoint(optim, checkpoint, *, model_checkpoint_id, ...)` validates it against a freshly compiled
bundle before returning the state. Both require the keyword-only `model_checkpoint_id`: an identifier you choose for the
model-parameter artifact this optimizer state belongs to. Restore fails unless the identifier matches, so a resumed run
cannot pair optimizer moments with the wrong weights. Auxinax compares the string; it does not compute or verify it. A
content digest of the saved delta is a convenient choice: its `adapter_config.json` records the SHA-256 of every tensor
file, so the digest of that one file identifies the whole bundle.

```python docs-test:requires=auxinax,optax
import hashlib
from pathlib import Path

mxft.save_delta(finetuned, "adapter", base_model=model, spec=lora_spec, method="lora")
document = Path("adapter", "adapter_config.json").read_bytes()
model_checkpoint_id = "sha256:" + hashlib.sha256(document).hexdigest()

checkpoint = axft.make_state_checkpoint(
    optim,
    opt_state,
    model_checkpoint_id=model_checkpoint_id,
    metadata={"step": 20},
)

# Resume: reload the model, rebuild the same plan and optimizer, then restore the state.
resumed_model = mxft.load_delta(model, "adapter")
resumed_plan = mxft.prepare_finetune(resumed_model, trainable=lora_spec, labels=mxft.LLRDConfig(decay=0.8))
resumed_optim = axft.adamw_from_plan(
    resumed_plan,
    total_steps=20,
    base_lr=3e-3,
    schedule="warmup_cosine",
    weight_decay=0.05,
    clip_global_norm=1.0,
    moment_dtype=jnp.float32,
)
resumed_state = axft.restore_state_checkpoint(
    resumed_optim, checkpoint, model_checkpoint_id=model_checkpoint_id
)
```

With the default `strict=True`, restore also rejects a different plan fingerprint, group table, optimizer configuration,
or logical-ID table. Optional arguments add `base_model_value_hash` and `applied_updates` checks, and
`make_state_checkpoint` also stores `model_state`, `rng`, `counters`, master parameters, and loss scale. The
`OptimizerStateCheckpoint` is backend-neutral: store it with your checkpointing system. `axft.save_state_checkpoint` and
`axft.load_state_checkpoint(..., trusted=True)` write and read a local pickle file (trusted files only), and
`save_array_state_checkpoint` / `load_array_state_checkpoint` use a non-executable sharded array format. Save the model
itself with Meristax (`mxft.save_delta`, or `meristax.serialization.save_model` for a full model). The checkpoint
formats are tagged `auxinax.finetune.optimizer_state` and `auxinax.finetune.array_state`; checkpoints written by
releases before Auxinax 2.0 raise `OptimizerStateRestoreError` instead of loading.

## Validate plans and fingerprints

Both libraries validate a plan and fingerprint it, with different algorithms:

```python docs-test:requires=auxinax,optax
mxft.validate_plan(plan, expected_fingerprint=plan.report.plan_fingerprint)  # Meristax: raises on mismatch

normalized = axft.validate_plan(plan)  # Auxinax: structural checks, returns a NormalizedPlan
print(normalized.fingerprint == optim.report.fingerprint)  # True
print(plan.report.plan_fingerprint[:15], normalized.fingerprint[:8])
```

`plan.report.plan_fingerprint` (`sha256:...`) is Meristax's hash of the plan report and is what `mxft.validate_plan` and
Meristax deltas check. `optim.report.fingerprint` (plain hex) is Auxinax's structural hash of trainable paths, shapes,
dtypes, labels, logical IDs, and groups; `axft.plan_fingerprint(trainable, labels, groups, *, identities, lineage)`
computes it, and optimizer checkpoints record it. They are not interchangeable.

## Multi-device training

For a fully replicated optimizer, initialize with `jax.jit(optim.init, out_shardings=replicated)(trainable)`, where
`replicated` is a `NamedSharding` with an empty `PartitionSpec()`. An automatic mesh can otherwise place the entire
initial state on one GPU until the first update. Use per-leaf layouts for partitioned state.

How clipping sees multiple devices depends on how gradients are laid out:

- **Data parallelism with replicated gradients.** Average gradients across devices before the update
  (`jax.lax.pmean(grads, "data")` under `pmap` or `shard_map`; under `jax.jit` with sharded inputs, the loss is already
  a global mean). Every device then holds the full gradient, and clipping needs no axis: leave `axis_name` unset.
- **Parameters sharded across an axis** (each device holds a slice of a leaf inside `shard_map`). Pass that axis as
  `axis_name` (or `gradient_policy=axft.GradientPolicy(partition_axis_names=..., replicated_axis_names=...)`, or a
  `axft.ShardingPolicy`) so clipping sums the squared norms of the slices.

Passing a data-parallel axis as `axis_name` when gradients are replicated sums the same norm once per device and
over-clips by the square root of the device count. A data-parallel step with `pmap` (one device on a CPU host):

```python docs-test:requires=auxinax,optax
import functools

n_devices = jax.local_device_count()
dp_optim = axft.adamw_from_plan(plan, total_steps=10, base_lr=3e-3)  # no axis_name: gradients are averaged


@functools.partial(jax.pmap, axis_name="data")
def data_parallel_step(trainable, opt_state, images, labels):
    loss, grads = jax.value_and_grad(lambda t: loss_fn(plan.combine(t), images, labels))(trainable)
    grads = jax.lax.pmean(grads, "data")
    updates, opt_state = dp_optim.update(grads, opt_state, trainable)
    return optax.apply_updates(trainable, updates), opt_state, jax.lax.pmean(loss, "data")


def replicate(tree):
    return jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (n_devices, *leaf.shape)), tree)


def split_batch(batch):
    return batch.reshape(n_devices, -1, *batch.shape[1:])


dp_trainable, dp_state = replicate(plan.trainable), replicate(dp_optim.init(plan.trainable))
dp_trainable, dp_state, loss = data_parallel_step(dp_trainable, dp_state, split_batch(images), split_batch(labels))
print(float(loss[0]))
```

## Related pages

- [Fine-tuning tutorial](tutorial.md): the full LoRA workflow with an Optax loop.
- [Optax integration](with_optax.md): building per-label transforms by hand.
- [LLRD](llrd.md), [LoRA](lora.md), [LP-FT](lpft.md), and [Serialization](serialization.md) for the Meristax side of
  each section.
- The [Auxinax documentation](https://github.com/RhizomeResearch/auxinax) (`docs/finetuning/`) covers precision
  policies, step-state checkpoints, evaluation-view binding, and query-model training in more depth.
