"""Layer-wise learning-rate decay tests."""

from __future__ import annotations

import equinox as eqx
import jax.random as jr
import pytest

import meristax.finetune as mxft
from meristax.vision.models.vit import VisionTransformer

from finetune.fixtures import TinyConvNeXtLike, TinyVisionTransformer, flat_graph_tagger


def test_llrd_multipliers_12_blocks():
    model = TinyVisionTransformer(depth=12, key=jr.PRNGKey(0))
    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(
            mode="full",
            freeze=mxft.TargetSpec(tags_any=("embedding.patch",)),
        ),
        labels=mxft.LLRDConfig(decay=0.75),
    )

    assert plan.group_specs["block_11_decay"].lr_multiplier == pytest.approx(1.0)
    assert plan.group_specs["block_10_decay"].lr_multiplier == pytest.approx(0.75)
    assert plan.group_specs["block_09_decay"].lr_multiplier == pytest.approx(0.75**2)
    assert plan.group_specs["block_00_decay"].lr_multiplier == pytest.approx(0.75**11)
    assert "block_11_no_decay" in plan.group_specs
    assert plan.trainable.patch_embed.proj.weight is None


def test_partial_llrd_keeps_original_depth_indices():
    model = TinyVisionTransformer(depth=12, key=jr.PRNGKey(0))
    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(
            mode="partial",
            depth_range=(8, 12),
            train_head=True,
            freeze=mxft.TargetSpec(tags_any=("embedding.patch",)),
        ),
        labels=mxft.LLRDConfig(decay=0.75, rebase_selected_depth=False),
    )

    assert "block_08_decay" in plan.group_specs
    assert "block_07_decay" not in plan.group_specs
    assert plan.group_specs["block_08_decay"].lr_multiplier == pytest.approx(0.75**3)
    assert plan.group_specs["block_11_decay"].lr_multiplier == pytest.approx(1.0)


def test_llrd_uses_inner_block_depth_for_nested_vit():
    model = VisionTransformer(
        img_size=28,
        in_channels=3,
        dim=16,
        patch_size=14,
        num_heads=[2],
        depths=[12],
        num_classes=0,
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(
            mode="partial",
            depth_range=(11, 12),
            train_head=False,
            train_norm=False,
        ),
        labels=mxft.LLRDConfig(decay=0.75),
    )

    assert "block_11_decay" in plan.group_specs
    assert "block_00_decay" not in plan.group_specs
    assert plan.trainable.blocks[0].blocks[10].attn.qkv.weight is None
    assert plan.trainable.blocks[0].blocks[11].attn.qkv.weight is not None


def test_llrd_depth_axis_stage_uses_stage_indices():
    model = TinyConvNeXtLike(stage_depths=(1, 1, 1), key=jr.PRNGKey(0))
    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(mode="full"),
        labels=mxft.LLRDConfig(decay=0.5, depth_axis="stage"),
    )

    assert plan.group_specs["block_02_decay"].lr_multiplier == pytest.approx(1.0)
    assert plan.group_specs["block_01_decay"].lr_multiplier == pytest.approx(0.5)
    assert plan.group_specs["block_00_decay"].lr_multiplier == pytest.approx(0.25)


def test_llrd_rejects_invalid_depth_axis(tiny_vision_transformer):
    with pytest.raises(ValueError, match="depth_axis"):
        mxft.prepare_finetune(
            tiny_vision_transformer,
            trainable=mxft.TrainableSpec(mode="full"),
            labels=mxft.LLRDConfig(depth_axis="layer"),  # type: ignore[arg-type]
        )


def test_llrd_reads_block_depth_from_tagger_tags(flat_graph_model):
    plan = mxft.prepare_finetune(
        flat_graph_model,
        trainable=mxft.TrainableSpec(mode="full"),
        labels=mxft.LLRDConfig(decay=0.5),
        tagger=flat_graph_tagger,
    )
    info = plan.param_info.modules

    assert info["blocks.1.attn.proj"].weight.label == "block_01_decay"
    assert info["blocks.1.attn.proj"].weight.lr_multiplier == pytest.approx(1.0)
    assert info["blocks.0.attn.proj"].weight.lr_multiplier == pytest.approx(0.5)
    assert info["head.fc"].weight.label == "head_decay"
    assert info["blocks.1.attn.qkv"].weight.trainable is False


@pytest.mark.parametrize(("depth_axis", "expected"), (("block", None), ("stage", 1)))
def test_llrd_reads_tags_only_for_paths_without_index(depth_axis, expected):
    # The canonical tagger writes ``block.1`` here from the stage index.
    model = _StageOnly(
        stages=(eqx.nn.Linear(2, 2, key=jr.PRNGKey(0)),) * 2,
    )
    info_tree, _ = mxft.labels.make_labeled_param_info_tree(
        model, mxft.LLRDConfig(depth_axis=depth_axis)
    )

    assert "block.1" in info_tree.stages[1].weight.tags
    assert info_tree.stages[1].weight.depth == expected


class _StageOnly(eqx.Module):
    stages: tuple[eqx.nn.Linear, ...]
