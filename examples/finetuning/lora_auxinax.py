"""LoRA plan with optional Auxinax grouped AdamW integration."""

import equinox as eqx
import jax.random as jr

import meristax.finetune as mxft


model = eqx.nn.MLP(4, 2, 8, 2, key=jr.PRNGKey(0))
lora_model = mxft.apply_lora(
    model,
    mxft.LoRAConfig(target=mxft.TargetSpec(predicate=mxft.is_linear), rank=2),
    key=jr.PRNGKey(1),
)
plan = mxft.prepare_finetune(
    lora_model,
    trainable=mxft.TrainableSpec(mode="peft", method_name="lora"),
)

try:
    import auxinax.finetune as axft
except ImportError:
    axft = None

if axft is None:
    print(plan.report)
else:
    optim = axft.adamw_from_plan(
        plan,
        total_steps=1_000,
        base_lr=2e-4,
        schedule="warmup_cosine",
        weight_decay=0.0,
        lora_b_lr_ratio=16.0,
    )
    opt_state = optim.init(plan.trainable)
    del opt_state
    print(optim.report.group_table())
