"""Fine-tuning inspection/report tests."""

from __future__ import annotations

import meristax.finetune as eqft
import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import pytest
from meristax.finetune.peft.base import iter_wrappers
from meristax.finetune.peft.merge import _MERGEABLE, _UNMERGEABLE
from meristax.vision.models import VisionTransformer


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


@pytest.mark.parametrize(
    "apply",
    (
        lambda m: eqft.apply_lora(
            m, eqft.LoRAConfig(rank=2, mergeable=False), key=jr.PRNGKey(0)
        ),
        lambda m: eqft.apply_ia3(m, eqft.IA3Config(mergeable=False)),
        lambda m: eqft.apply_scale_shift(m, eqft.ScaleShiftConfig(mergeable=False)),
    ),
    ids=("lora", "ia3", "scale_shift"),
)
def test_report_marks_plans_with_wrappers_built_unmergeable_not_mergeable(
    apply, tiny_vision_transformer
):
    plan = eqft.prepare_finetune(
        apply(tiny_vision_transformer),
        trainable=eqft.TrainableSpec(mode="peft", train_head=False),
    )

    assert plan.report.mergeable is False


def test_report_marks_scale_shift_on_a_conv_patch_embedding_not_mergeable():
    model = VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=16,
        patch_size=8,
        num_heads=[2],
        depths=[1],
        num_classes=2,
        key=jr.PRNGKey(0),
    )
    # The preset also scales the patch embedding's conv along the feature axis.
    ssf = eqft.apply_scale_shift(
        model, eqft.ScaleShiftConfig.paper_lian2022_vit(), key=jr.PRNGKey(1)
    )
    plan = eqft.prepare_finetune(
        ssf, trainable=eqft.TrainableSpec(mode="peft", train_head=False)
    )

    with pytest.raises(ValueError, match="'feature'-axis"):
        eqft.merge_peft(ssf)
    assert plan.report.mergeable is False


def test_report_marks_trainable_shift_into_a_bias_free_layer_not_mergeable():
    model = VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=16,
        patch_size=8,
        num_heads=[2],
        depths=[1],
        num_classes=2,
        qkv_bias=False,
        key=jr.PRNGKey(0),
    )
    ss = eqft.apply_scale_shift(model, eqft.ScaleShiftConfig())
    plan = eqft.prepare_finetune(
        ss, trainable=eqft.TrainableSpec(mode="peft", train_head=False)
    )
    # The bias-free qkv projection has nowhere to put a shift once training
    # moves it off zero.
    wrapper = next(
        wrapper
        for _, wrapper in iter_wrappers(ss, (eqft.ScaleShiftWrapper,))
        if isinstance(wrapper.base, eqx.nn.Linear) and wrapper.base.bias is None
    )
    trained = eqx.tree_at(
        lambda m: m.scale_shift.shift,
        wrapper,
        jnp.ones_like(wrapper.scale_shift.shift),
    )

    with pytest.raises(ValueError, match="bias-free"):
        eqft.merge_peft(trained)
    assert plan.report.mergeable is False


_PEFT_APPLIERS = (
    lambda m: eqft.apply_lora(m, eqft.LoRAConfig(rank=2), key=jr.PRNGKey(0)),
    lambda m: eqft.apply_lora_fa(m, eqft.LoRAFAConfig(rank=2), key=jr.PRNGKey(0)),
    lambda m: eqft.apply_randlora(m, eqft.RandLoRAConfig(), key=jr.PRNGKey(0)),
    lambda m: eqft.apply_fourierft(
        m,
        eqft.FourierFTConfig(
            num_coefficients=4, target=eqft.TargetSpec(tags_any=("attention.proj",))
        ),
    ),
    lambda m: eqft.apply_adalora(m, eqft.AdaLoRAConfig(rank=2), key=jr.PRNGKey(0)),
    lambda m: eqft.apply_orthogonal_adapters(m),
    lambda m: eqft.apply_dora(m, eqft.DoRAConfig(rank=2), key=jr.PRNGKey(0)),
    lambda m: eqft.apply_ia3(m),
    lambda m: eqft.apply_vera(m, eqft.VeRAConfig(rank=2), key=jr.PRNGKey(0)),
    lambda m: eqft.apply_scale_shift(m),
    lambda m: eqft.apply_adapters(
        m, eqft.AdapterConfig(bottleneck=2, placement="both"), key=jr.PRNGKey(0)
    ),
    lambda m: eqft.apply_adapters(
        m, eqft.ParallelAdapterConfig(bottleneck=2), key=jr.PRNGKey(0)
    ),
    lambda m: eqft.apply_adaptformer(m, key=jr.PRNGKey(0)),
    lambda m: eqft.apply_prompts(m, eqft.PromptConfig(num_tokens=2), key=jr.PRNGKey(0)),
    lambda m: eqft.apply_prefixes(
        m, eqft.PrefixConfig(num_prefix_tokens=2), key=jr.PRNGKey(0)
    ),
)


def _nested_wrappers(tree, types, prefix=()):
    for path, wrapper in iter_wrappers(tree, types):
        yield (*prefix, *path), wrapper
        yield from _nested_wrappers(wrapper.base, types, (*prefix, *path, "base"))


def test_every_peft_wrapper_trains_leaves_with_its_listed_method_tag(
    tiny_vision_transformer,
):
    listed = {wrapper: tag for wrapper, tag, _ in _MERGEABLE} | dict(_UNMERGEABLE)
    seen = set()
    for apply in _PEFT_APPLIERS:
        model = apply(tiny_vision_transformer)
        infos = eqft.iter_param_infos(model)
        for path, wrapper in _nested_wrappers(model, tuple(listed)):
            own = [
                info
                for info in infos
                if info.path[: len(path)] == path
                and info.path[len(path) : len(path) + 1] != ("base",)
            ]
            listed_type = next(cls for cls in type(wrapper).__mro__ if cls in listed)
            seen.add(listed_type)
            # Its state is recomputed from the model wrapper's tagged prefixes.
            if listed_type is eqft.PrefixAttention:
                continue
            assert any(listed[listed_type] in info.tags for info in own), path

    # Only delta bundles saved by earlier versions build serial adapter blocks.
    assert seen == set(listed) - {eqft.SerialAdapterBlock}
