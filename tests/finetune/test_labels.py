"""Fine-tuning parameter-label tests."""

from __future__ import annotations

import jax.random as jr
import jax.tree_util as jtu

import meristax.finetune as mxft

from finetune.fixtures import TinyVisionTransformer


def _infos(plan):
    return [
        leaf
        for leaf in jtu.tree_leaves(plan.param_info)
        if isinstance(leaf, mxft.ParamInfo)
    ]


def test_weight_decay_labels(tiny_vision_transformer):
    plan = mxft.prepare_finetune(
        tiny_vision_transformer,
        trainable=mxft.TrainableSpec(mode="full"),
        labels=mxft.LLRDConfig(decay=0.75),
    )

    for info in _infos(plan):
        if "norm" in info.tags or "bias" in info.tags:
            assert info.weight_decay is False
            assert info.label is not None
            assert info.label.endswith("_no_decay")


def test_labels_match_trainable_tree(tiny_vision_transformer):
    plan = mxft.prepare_finetune(
        tiny_vision_transformer,
        trainable=mxft.TrainableSpec(
            mode="full",
            freeze=mxft.TargetSpec(tags_any=("embedding.patch",)),
        ),
        labels=mxft.LLRDConfig(decay=0.75),
    )

    for info in _infos(plan):
        if info.trainable:
            assert info.label is not None
        else:
            assert info.label is None


def test_make_param_labels_direct(tiny_vision_transformer):
    labels = mxft.make_param_labels(
        tiny_vision_transformer,
        mxft.LLRDConfig(decay=0.75),
    )

    assert labels.head.weight == "head_decay"
    assert labels.head.bias == "head_no_decay"
    assert labels.blocks[1].attn.qkv.weight == "block_01_decay"


def test_make_param_labels_leaves_buffers_unlabeled(tiny_vision_transformer):
    model = mxft.apply_vera(
        tiny_vision_transformer,
        mxft.VeRAConfig(rank=3, target=mxft.TargetSpec(tags_any=("attention.proj",))),
        key=jr.PRNGKey(0),
    )

    labels = mxft.make_param_labels(model)

    proj = labels.blocks[0].attn.proj
    assert (proj.vera_A, proj.vera_B) == (None, None)
    assert proj.vera_output_scale.endswith("_no_decay")


def test_group_spec_metadata_aggregates_mixed_embedding_roles():
    model = TinyVisionTransformer(num_reg_tokens=2)

    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(mode="full"),
        labels=mxft.LLRDConfig(),
    )

    group = plan.group_specs["embed_no_decay"]
    leaf_tags = [
        set(info.tags)
        for info in jtu.tree_leaves(plan.param_info)
        if info.label == "embed_no_decay"
    ]
    assert len(leaf_tags) > 1
    assert set(group.tags) == set.intersection(*leaf_tags)
    assert "embedding.position" not in group.tags
    assert {
        "embedding.class_token",
        "embedding.patch",
        "embedding.position",
        "embedding.register_token",
    } <= set(group.tags_all)
    assert group.roles == (
        "embedding.class_token",
        "embedding.patch",
        "embedding.position",
        "embedding.register_token",
    )
    assert group.mixed_roles is True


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
