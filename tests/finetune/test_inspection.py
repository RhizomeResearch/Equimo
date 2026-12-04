"""Fine-tuning inspection/report tests."""

from __future__ import annotations

import equimo.finetune as eqft
import jax.random as jr
import pytest


def test_report_counts(tiny_vision_transformer):
    plan = eqft.prepare_finetune(
        tiny_vision_transformer,
        trainable=eqft.TrainableSpec(mode="head"),
    )

    report = eqft.inspect_plan(plan)
    assert report.total_params == 394
    assert report.trainable_params == 10
    assert report.head_params == 10
    assert report.trainable_fraction == 10 / 394
    assert report.trainable_by_label == {
        "head_decay": 8,
        "head_no_decay": 2,
    }
    assert report.target_paths == ("head.weight", "head.bias")


def test_inspect_trainables_prepares_default_full_plan(tiny_vision_transformer):
    report = eqft.inspect_trainables(tiny_vision_transformer)

    assert report.total_params == 394
    assert report.trainable_params == 394


def test_report_marks_lora_plan_mergeable(tiny_vision_transformer):
    lora = eqft.apply_lora(
        tiny_vision_transformer,
        eqft.LoRAConfig(rank=2, alpha=4.0),
        key=jr.PRNGKey(0),
    )
    plan = eqft.prepare_finetune(
        lora,
        trainable=eqft.TrainableSpec(mode="peft", method_name="lora"),
    )

    assert plan.report.mergeable


@pytest.mark.parametrize(
    ("apply", "tag", "mergeable"),
    (
        (
            lambda m: eqft.apply_lora_fa(
                m, eqft.LoRAFAConfig(rank=2), key=jr.PRNGKey(0)
            ),
            "lora_fa",
            True,
        ),
        (
            lambda m: eqft.apply_randlora(m, eqft.RandLoRAConfig(), key=jr.PRNGKey(0)),
            "randlora",
            True,
        ),
        (
            lambda m: eqft.apply_fourierft(
                m,
                eqft.FourierFTConfig(
                    num_coefficients=4,
                    target=eqft.TargetSpec(tags_any=("attention.proj",)),
                ),
            ),
            "fourierft",
            True,
        ),
        (lambda m: eqft.apply_orthogonal_adapters(m), "orthogonal", True),
        (
            lambda m: eqft.apply_dora(m, eqft.DoRAConfig(rank=2), key=jr.PRNGKey(0)),
            "dora",
            True,
        ),
        (
            lambda m: eqft.apply_vera(m, eqft.VeRAConfig(rank=2), key=jr.PRNGKey(0)),
            "vera",
            True,
        ),
        (lambda m: eqft.apply_scale_shift(m), "scale_shift", True),
        (
            lambda m: eqft.apply_adapters(
                m, eqft.AdapterConfig(bottleneck=2), key=jr.PRNGKey(0)
            ),
            "adapter",
            False,
        ),
    ),
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_report_counts_every_peft_method_and_its_mergeability(
    apply, tag, mergeable, tiny_vision_transformer
):
    plan = eqft.prepare_finetune(
        apply(tiny_vision_transformer),
        trainable=eqft.TrainableSpec(
            mode="peft", target=eqft.TargetSpec(tags_any=(tag,)), train_head=False
        ),
    )

    assert plan.report.adapter_params == plan.report.trainable_params > 0
    assert plan.report.mergeable is mergeable
