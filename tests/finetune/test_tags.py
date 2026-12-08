"""Fine-tuning semantic-tag tests."""

from __future__ import annotations

import equinox as eqx
import meristax.finetune as mxft
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from meristax.finetune.audio import selectors as audio_selectors
from meristax.finetune.language import selectors as language_selectors
from meristax.vision.models.vit import dinov2_vits14, dinov2_vits14_reg

from finetune.fixtures import TinyVisionTransformer, flat_graph_tagger


def _infos_by_path(model):
    return {mxft.path_to_str(info.path): info for info in mxft.iter_param_infos(model)}


class _SpecialTokenLeaves(eqx.Module):
    mask_token: jax.Array
    dist_token: jax.Array
    token_embed: jax.Array


def test_canonical_tags_include_selector_defaults():
    required = {
        "embedding",
        "embedding.patch",
        "embedding.position",
        "embedding.class_token",
        "embedding.register_token",
        "embedding.mask_token",
        "embedding.token",
        "block",
        "block.attention",
        "block.attention.qkv",
        "attention",
        "attention.qkv",
        "attention.proj",
        "block.mlp",
        "mlp",
        "mlp.hidden",
        "mlp.fc1",
        "mlp.fc2",
        "norm",
        "head",
        "audio.patch_embed",
        "text.embedding",
        "tabular.encoder",
    }

    assert required <= set(mxft.CANONICAL_TAGS)


@pytest.mark.parametrize(
    "parent",
    (("cross_attn",), ("cross_attn", 1)),
    ids=("field", "tuple_entry"),
)
@pytest.mark.parametrize(
    ("child", "tag"),
    (
        ("q", "attention.q"),
        ("k", "attention.k"),
        ("v", "attention.v"),
        ("proj", "attention.proj"),
    ),
)
def test_cross_attention_projections_carry_attention_tags(parent, child, tag):
    tags = mxft.canonical_tags_for_path(("blocks", 0, *parent, child, "weight"))

    assert {"attention", "block.attention", tag, f"block.{tag}"} <= tags


def test_semantic_tags_for_tiny_vit(tiny_vision_transformer):
    infos = _infos_by_path(tiny_vision_transformer)

    assert "embedding.patch" in infos["patch_embed.proj.weight"].tags
    assert "embedding.position" in infos["pos_embed"].tags
    assert "embedding.class_token" in infos["cls_token"].tags
    assert {
        "block",
        "block.0",
        "attention",
        "block.attention",
        "attention.qkv",
    } <= infos["blocks.0.attn.qkv.weight"].tags
    assert infos["blocks.0.attn.qkv.weight"].depth == 0
    assert "attention.proj" in infos["blocks.1.attn.proj.bias"].tags
    assert {"mlp", "block.mlp", "mlp.hidden", "mlp.fc1"} <= infos[
        "blocks.1.mlp.fc1.weight"
    ].tags
    assert "mlp.fc2" in infos["blocks.1.mlp.fc2.bias"].tags
    assert {"norm", "block.norm.post", "bias"} <= infos["blocks.1.norm2.bias"].tags
    assert "head" in infos["head.weight"].tags


def test_nested_vit_paths_use_inner_block_depth():
    path = ("blocks", 0, "blocks", 11, "attn", "qkv", "weight")
    tags = mxft.canonical_tags_for_path(path)

    assert mxft.infer_depth(path) == 11
    assert "block.11" in tags
    assert "block.0" not in tags


def test_canonical_tags_cover_prefixed_position_and_plural_token_names():
    assert "embedding.position" in mxft.canonical_tags_for_path(
        ("global_pos_embed", "weight")
    )
    assert "embedding.position" in mxft.canonical_tags_for_path(
        ("local_pos_embed", "patch_rope", "freqs")
    )
    assert "embedding.class_token" in mxft.canonical_tags_for_path(("cls_tokens",))
    assert "embedding.register_token" in mxft.canonical_tags_for_path(
        ("register_tokens",)
    )


def test_dinov2_global_pos_embed_is_no_decay_without_register_tokens():
    model = dinov2_vits14(pretrained=False, key=jr.PRNGKey(0))

    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(mode="full"),
        labels=mxft.LLRDConfig(),
    )

    info = plan.param_info.global_pos_embed.weight
    assert "embedding.position" in info.tags
    assert info.label == "embed_no_decay"
    assert info.weight_decay is False


def test_dinov2_global_pos_embed_and_register_tokens_are_no_decay():
    model = dinov2_vits14_reg(pretrained=False, key=jr.PRNGKey(0))

    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(mode="full"),
        labels=mxft.LLRDConfig(),
    )

    pos_info = plan.param_info.global_pos_embed.weight
    reg_info = plan.param_info.reg_tokens
    assert "embedding.position" in pos_info.tags
    assert pos_info.label == "embed_no_decay"
    assert pos_info.weight_decay is False
    assert "embedding.register_token" in reg_info.tags
    assert reg_info.label == "embed_no_decay"
    assert reg_info.weight_decay is False


def test_register_token_tags_and_labels():
    model = TinyVisionTransformer(num_reg_tokens=2)
    infos = _infos_by_path(model)

    assert "embedding.register_token" in infos["reg_tokens"].tags
    paths = mxft.resolve_target_paths(
        model,
        mxft.TargetSpec(tags_any=("embedding.register_token",)),
    )
    assert paths == ("reg_tokens",)

    plan = mxft.prepare_finetune(
        model,
        trainable=mxft.TrainableSpec(mode="full"),
        labels=mxft.LLRDConfig(),
    )
    assert plan.param_info.reg_tokens.label == "embed_no_decay"
    assert plan.param_info.reg_tokens.weight_decay is False


def test_make_tag_tree_records_roles(tiny_vision_transformer):
    tag_tree = mxft.make_tag_tree(tiny_vision_transformer)

    assert tag_tree.blocks[0].attn.qkv.weight.role == "attention.qkv"
    assert tag_tree.head.bias.role == "head"


def test_special_token_roles_are_inferred():
    model = _SpecialTokenLeaves(
        mask_token=jnp.zeros((1, 4), dtype=jnp.float32),
        dist_token=jnp.zeros((1, 4), dtype=jnp.float32),
        token_embed=jnp.zeros((8, 4), dtype=jnp.float32),
    )
    infos = _infos_by_path(model)

    assert infos["mask_token"].role == "embedding.mask_token"
    assert infos["dist_token"].role == "embedding.distillation_token"
    assert infos["token_embed"].role == "embedding.token"


def test_model_family_tag_adapters(tiny_ast_like_encoder, tiny_text_encoder):
    assert "embedding.patch" in mxft.canonical_tags_for_path(
        ("patch_embed", "proj", "weight")
    )

    audio_paths = audio_selectors.resolve_target_paths(
        tiny_ast_like_encoder,
        mxft.TargetSpec(tags_any=("audio.patch_embed",)),
    )
    assert audio_paths == ("patch_embed.proj.weight", "patch_embed.proj.bias")

    text_paths = language_selectors.resolve_target_paths(
        tiny_text_encoder,
        mxft.TargetSpec(tags_any=("text.embedding",)),
    )
    assert text_paths == ("token_embed.weight",)


def test_conv_stage_tags_for_convnext_like(tiny_convnext_like):
    infos = _infos_by_path(tiny_convnext_like)

    assert "stem" in infos["stem.weight"].tags
    assert {"stage", "stage.block", "conv.depthwise"} <= infos[
        "stages.0.blocks.0.dwconv.weight"
    ].tags
    assert {"conv", "conv.pointwise"} <= infos["stages.0.blocks.0.pwconv1.weight"].tags


@pytest.mark.parametrize(
    ("part", "is_conv"),
    (
        ("conv1", True),
        ("Conv_0", True),
        ("Conv2d_1", True),
        ("DepthwiseConv", True),
        ("ConvNorm", True),
        ("CONV", True),
        ("Linear_0", False),
        ("cnv", False),
    ),
)
def test_conv_tag_matches_conv_in_any_case(part, is_conv):
    tags = mxft.canonical_tags_for_path((part, "bias"))

    assert ("conv" in tags) is is_conv


@pytest.mark.parametrize(
    ("part", "tag"),
    (
        ("dwconv", "conv.depthwise"),
        ("DWConv", "conv.depthwise"),
        ("Depthwise_Conv", "conv.depthwise"),
        ("pwconv1", "conv.pointwise"),
        ("PWConv1", "conv.pointwise"),
        ("Pointwise_Conv", "conv.pointwise"),
    ),
)
def test_conv_kind_tags_match_in_any_case(part, tag):
    assert {"conv", tag} <= mxft.canonical_tags_for_path((part, "weight"))


@pytest.mark.parametrize(
    ("tags", "axis", "expected"),
    (
        ((), "block", None),
        (("block", "block.3"), "block", 3),
        (("block.3", "stage.1"), "stage", 1),
        (("block.qkv", "stage"), "block", None),
    ),
)
def test_infer_depth_from_tags_reads_indexed_tags(tags, axis, expected):
    assert mxft.infer_depth_from_tags(tags, axis=axis) == expected


def test_infer_depth_from_tags_rejects_several_indices():
    with pytest.raises(ValueError, match="several block indices"):
        mxft.infer_depth_from_tags(("block.1", "block.2"))


def test_param_info_depth_comes_from_tagger_when_paths_have_no_index(
    flat_graph_model,
):
    infos = {
        info.path: info
        for info in mxft.iter_param_infos(flat_graph_model, tagger=flat_graph_tagger)
    }

    assert infos[("modules", "blocks.0.mlp.fc1", "weight")].depth == 0
    assert infos[("modules", "blocks.1.attn.proj", "bias")].depth == 1
    assert infos[("modules", "head.fc", "weight")].depth is None
    assert all(info.depth is None for info in mxft.iter_param_infos(flat_graph_model))


def test_param_info_depth_falls_back_to_stage_tags():
    (info,) = mxft.iter_param_infos(
        {"layer": jnp.ones(2)}, tagger=lambda path, leaf: {"stage", "stage.2"}
    )

    assert info.depth == 2


def _described(infos):
    return [(info.path, info.tags, info.depth) for info in infos]


def test_param_infos_use_the_tagger_a_model_declares_unless_given_one(
    flat_graph_model, declared_flat_graph_model
):
    declared = mxft.iter_param_infos(declared_flat_graph_model)
    overridden = mxft.iter_param_infos(
        declared_flat_graph_model, tagger=mxft.canonical_tags_for_path
    )

    assert _described(declared) == _described(
        mxft.iter_param_infos(flat_graph_model, tagger=flat_graph_tagger)
    )
    assert _described(overridden) == _described(mxft.iter_param_infos(flat_graph_model))
