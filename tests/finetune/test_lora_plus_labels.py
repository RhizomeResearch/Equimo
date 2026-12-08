"""LoRA+ label tests."""

from __future__ import annotations

import jax.random as jr

import meristax.finetune as mxft


def _lora(model):
    return mxft.apply_lora(
        model,
        mxft.LoRAConfig(
            rank=2,
            alpha=4.0,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )


_LORA_ONLY = mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False)


def test_lora_plus_labels_expose_a_and_b(tiny_vision_transformer):
    plan = mxft.prepare_finetune(_lora(tiny_vision_transformer), trainable=_LORA_ONLY)

    # LoRA+ optimizer rules match the fixed lora_B label prefix or the factor tag.
    assert "lora.factor_A" in plan.group_specs["lora_A_decay"].tags
    assert "lora.factor_B" in plan.group_specs["lora_B_decay"].tags


def test_lora_labels_name_the_block_under_layer_wise_decay(tiny_vision_transformer):
    plan = mxft.prepare_finetune(
        _lora(tiny_vision_transformer),
        trainable=_LORA_ONLY,
        labels=mxft.LLRDConfig(decay=0.5),
    )

    rates = {label: group.lr_multiplier for label, group in plan.group_specs.items()}
    assert rates == {
        "lora_A_block_00_decay": 0.5,
        "lora_A_block_01_decay": 1.0,
        "lora_B_block_00_decay": 0.5,
        "lora_B_block_01_decay": 1.0,
    }
