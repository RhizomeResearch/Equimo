"""Fine-tuning selector-resolution tests."""

from __future__ import annotations

import pytest
import equinox as eqx
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft

from finetune.fixtures import flat_graph_tagger


def test_predicate_order_root_and_nested_prefixes():
    linear = eqx.nn.Linear(2, 2, key=jr.PRNGKey(0))
    model = {"a": [linear], "ab": linear, "loose": jnp.ones(2)}
    calls = []

    def predicate(path, node):
        calls.append(path)
        return (isinstance(node, eqx.nn.Linear) and path == ("a", 0)) or path == (
            "loose",
        )

    paths = mxft.resolve_target_paths(
        model,
        mxft.TargetSpec(predicate=predicate, exclude=("*.bias",)),
    )
    assert paths == ("a.0.weight", "loose")
    assert calls == [
        ("a", 0, "weight"),
        ("a", 0, "bias"),
        ("ab", "weight"),
        ("ab", "bias"),
        ("loose",),
        ("a", 0),
        ("ab",),
    ]
    assert mxft.resolve_target_paths(
        linear, mxft.TargetSpec(predicate=mxft.is_linear)
    ) == ("weight", "bias")
    assert (
        mxft.resolve_target_paths(
            model, mxft.TargetSpec(predicate=lambda p, n: False, allow_empty=True)
        )
        == ()
    )


def test_selector_tags_qkv(tiny_vision_transformer):
    paths = mxft.resolve_target_paths(
        tiny_vision_transformer,
        mxft.TargetSpec(tags_any=("attention.qkv",)),
    )

    assert paths == (
        "blocks.0.attn.qkv.weight",
        "blocks.0.attn.qkv.bias",
        "blocks.1.attn.qkv.weight",
        "blocks.1.attn.qkv.bias",
    )


def test_selector_broad_attention_and_mlp_tags(tiny_vision_transformer):
    paths = mxft.resolve_target_paths(
        tiny_vision_transformer,
        mxft.TargetSpec(tags_any=("attention", "mlp")),
    )

    assert "blocks.0.attn.qkv.weight" in paths
    assert "blocks.0.attn.proj.bias" in paths
    assert "blocks.0.mlp.fc1.weight" in paths
    assert "blocks.1.mlp.fc2.bias" in paths


def test_selector_tags_patch_embed(tiny_vision_transformer):
    paths = mxft.resolve_target_paths(
        tiny_vision_transformer,
        mxft.TargetSpec(tags_any=("embedding.patch",)),
    )

    assert paths == ("patch_embed.proj.weight", "patch_embed.proj.bias")


def test_selector_glob_qkv(tiny_vision_transformer):
    semantic_paths = mxft.resolve_target_paths(
        tiny_vision_transformer,
        mxft.TargetSpec(tags_any=("attention.qkv",)),
    )
    glob_paths = mxft.resolve_target_paths(
        tiny_vision_transformer,
        mxft.TargetSpec(include=("*.blocks.*.attn.qkv",)),
    )

    assert glob_paths == semantic_paths


def test_selector_exclude_pos_embed(tiny_vision_transformer):
    paths = mxft.resolve_target_paths(
        tiny_vision_transformer,
        mxft.TargetSpec(include=("*",), exclude=("*.pos_embed", "*.cls_token")),
    )

    assert "patch_embed.proj.weight" in paths
    assert "head.bias" in paths
    assert "pos_embed" not in paths
    assert "cls_token" not in paths


def test_selector_callable_linear(tiny_linear_mlp):
    paths = mxft.resolve_target_paths(
        tiny_linear_mlp,
        mxft.TargetSpec(predicate=mxft.is_linear),
    )

    assert paths == ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")


def test_selector_empty_raises(tiny_vision_transformer):
    with pytest.raises(ValueError, match="missing.tag"):
        mxft.resolve_target_paths(
            tiny_vision_transformer,
            mxft.TargetSpec(tags_any=("missing.tag",)),
        )


def test_depth_resolution_for_blocks(tiny_vision_transformer):
    paths = mxft.resolve_target_paths(
        tiny_vision_transformer,
        mxft.TargetSpec(tags_any=("block",), min_depth=1, max_depth=1),
    )

    assert paths
    assert all(path.startswith("blocks.1.") for path in paths)
    assert not any(path.startswith("blocks.0.") for path in paths)


def test_info_predicate_sees_tagger_depth_and_module_tags(flat_graph_model):
    target = mxft.TargetSpec(
        info_predicate=lambda info: info.depth == 0 and "norm" in info.tags
    )

    paths = mxft.resolve_target_paths(
        flat_graph_model, target, tagger=flat_graph_tagger
    )

    assert paths == (
        r"modules.blocks\.0\.norm1.weight",
        r"modules.blocks\.0\.norm1.bias",
    )


def test_empty_info_predicate_selection_names_the_predicate(tiny_linear_mlp):
    def never(info):
        return False

    with pytest.raises(ValueError, match="info_predicate=never"):
        mxft.resolve_target(tiny_linear_mlp, mxft.TargetSpec(info_predicate=never))


def test_globs_match_dotted_keys_unescaped(flat_graph_model):
    paths = mxft.resolve_target_paths(
        flat_graph_model, mxft.TargetSpec(include=("*blocks.0.mlp.*",))
    )

    assert set(paths) == {
        r"modules.blocks\.0\.mlp\.fc1.weight",
        r"modules.blocks\.0\.mlp\.fc1.bias",
        r"modules.blocks\.0\.mlp\.fc2.weight",
        r"modules.blocks\.0\.mlp\.fc2.bias",
    }


def test_predicates_see_any_equinox_conv_module():
    conv = eqx.nn.Conv(2, 2, 2, 3, key=jr.PRNGKey(0))
    model = {"conv": conv, "scale": jnp.ones(2)}

    paths = mxft.resolve_target_paths(
        model,
        mxft.TargetSpec(predicate=lambda path, leaf: type(leaf) is eqx.nn.Conv),
    )

    assert set(paths) == {"conv.weight", "conv.bias"}
