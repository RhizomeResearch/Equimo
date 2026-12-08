"""Fine-tuning recipe tests: modality-agnostic, language, and audio recipes."""

from __future__ import annotations

import inspect

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as mxft
from meristax.core.layers.dropout import DropPathAdd
from meristax.finetune.audio import recipes as audio_recipes
from meristax.finetune.language import recipes as language_recipes

from finetune.fixtures import (
    FLAT_GRAPH_BUFFERS,
    assert_tree_allclose,
    flat_graph_tagger,
)


class _StochasticBlock(eqx.Module):
    proj: eqx.nn.Linear
    drop_path: DropPathAdd
    dropout: eqx.nn.Dropout

    def __init__(self, *, key):
        self.proj = eqx.nn.Linear(4, 4, key=key)
        self.drop_path = DropPathAdd(0.25)
        self.dropout = eqx.nn.Dropout(0.35)


class _StochasticHead(eqx.Module):
    linear: eqx.nn.Linear
    drop_path: DropPathAdd
    dropout: eqx.nn.Dropout

    def __init__(self, *, key):
        self.linear = eqx.nn.Linear(4, 2, key=key)
        self.drop_path = DropPathAdd(0.45)
        self.dropout = eqx.nn.Dropout(0.55)


class _StochasticLPFTModel(eqx.Module):
    block: _StochasticBlock
    head: _StochasticHead

    def __init__(self, *, key):
        block_key, head_key = jr.split(key, 2)
        self.block = _StochasticBlock(key=block_key)
        self.head = _StochasticHead(key=head_key)


def _head_weight_as_position_tagger(path, leaf):
    tags = set(mxft.canonical_tags_for_path(path, leaf))
    if path == ("head", "weight"):
        tags.add("embedding.position")
    return frozenset(tags)


def test_lpft_stage1_plan_disables_non_head_stochastic_regularization():
    model = _StochasticLPFTModel(key=jr.PRNGKey(0))
    recipe = mxft.lpft()

    plan = recipe.stage1_plan(model)
    stage1_model = plan.combine()

    assert stage1_model.block.drop_path.p == pytest.approx(0.0)
    assert stage1_model.block.dropout.p == pytest.approx(0.0)
    assert stage1_model.head.drop_path.p == pytest.approx(model.head.drop_path.p)
    assert stage1_model.head.dropout.p == pytest.approx(model.head.dropout.p)
    assert plan.trainable.head.linear.weight is not None
    assert plan.trainable.block.proj.weight is None


def test_lpft_stage1_policy_can_leave_stochastic_regularization_unchanged():
    model = _StochasticLPFTModel(key=jr.PRNGKey(0))
    recipe = mxft.lpft(
        stage1_policy=mxft.StagePolicy(deterministic_frozen_backbone=False)
    )

    stage1_model = recipe.stage1_plan(model).combine()

    assert stage1_model.block.drop_path.p == pytest.approx(model.block.drop_path.p)
    assert stage1_model.block.dropout.p == pytest.approx(model.block.dropout.p)


def test_lpft_stage2_transfers_head_and_restores_base_regularization():
    model = _StochasticLPFTModel(key=jr.PRNGKey(0))
    recipe = mxft.lpft(stage2_labels=mxft.LLRDConfig(decay=0.5))
    stage1 = recipe.prepare_stage1(model)
    trained_head = eqx.tree_at(
        lambda head: head.linear.weight,
        stage1.model.head,
        stage1.model.head.linear.weight + 1.0,
    )
    trained_stage1_model = eqx.tree_at(
        lambda stage_model: stage_model.head,
        stage1.model,
        trained_head,
    )

    stage2 = recipe.prepare_stage2(model, trained_stage1_model)
    direct_stage2_plan = recipe.stage2_plan(stage2.model)

    assert stage1.name == "stage1"
    assert stage2.name == "stage2"
    assert stage2.model.block.drop_path.p == pytest.approx(model.block.drop_path.p)
    assert stage2.model.block.dropout.p == pytest.approx(model.block.dropout.p)
    assert jnp.allclose(
        stage2.model.head.linear.weight,
        trained_stage1_model.head.linear.weight,
    )
    assert not jnp.allclose(stage2.model.head.linear.weight, model.head.linear.weight)
    assert stage2.plan.group_specs == direct_stage2_plan.group_specs


def test_lpft_stage1_noops_for_model_without_stochastic_regularization(
    tiny_vision_transformer,
):
    stage1 = mxft.lpft().prepare_stage1(tiny_vision_transformer)

    assert_tree_allclose(stage1.model, tiny_vision_transformer)


def test_lpft_stage_transition_preserves_head(tiny_vision_transformer):
    key = jr.PRNGKey(0)
    trained_like = mxft.replace_head(
        tiny_vision_transformer,
        mxft.LinearHead(4, 4, key=key),
    )
    recipe = mxft.lpft()

    stage2 = recipe.stage2_plan(trained_like)

    assert_tree_allclose(stage2.combine().head, trained_like.head)


def test_lpft_stage2_rejects_unsupported_head_reset(tiny_vision_transformer):
    recipe = mxft.lpft(preserve_trained_head=False)

    with pytest.raises(ValueError, match="preserve_trained_head=True"):
        recipe.stage2_plan(tiny_vision_transformer)


def test_full_ft_llrd_recipe_freezes_patch_embed(tiny_vision_transformer):
    plan = mxft.full_ft_llrd(tiny_vision_transformer, decay=0.75)

    assert plan.trainable.patch_embed.proj.weight is None
    assert "block_01_decay" in plan.group_specs


def test_full_ft_llrd_recipe_accepts_custom_tagger(tiny_vision_transformer):
    plan = mxft.full_ft_llrd(
        tiny_vision_transformer,
        tagger=_head_weight_as_position_tagger,
    )

    assert "embedding.position" in plan.param_info.head.weight.tags
    assert plan.param_info.head.weight.label == "head_no_decay"
    assert plan.param_info.head.weight.weight_decay is False


def test_full_ft_llrd_recipe_accepts_label_policy(tiny_vision_transformer):
    plan = mxft.full_ft_llrd(
        tiny_vision_transformer,
        decay=0.1,
        labels=mxft.LLRDConfig.uniform(),
    )

    assert plan.group_specs["block_00_decay"].lr_multiplier == pytest.approx(1.0)


def test_head_plus_norm_recipe_accepts_config(tiny_vision_transformer):
    plan = mxft.head_plus_norm(
        tiny_vision_transformer,
        mxft.HeadPlusNormConfig(train_head=False, train_norm=True),
    )

    assert plan.trainable.head.weight is None
    assert plan.trainable.blocks[0].norm1.weight is not None


def test_head_plus_norm_config_controls_norm_scale_and_bias(tiny_vision_transformer):
    plan = mxft.head_plus_norm(
        tiny_vision_transformer,
        mxft.HeadPlusNormConfig(
            train_head=False,
            train_norm=True,
            train_norm_scale=False,
            train_norm_bias=True,
        ),
    )

    assert plan.trainable.blocks[0].norm1.weight is None
    assert plan.trainable.blocks[0].norm1.bias is not None


def test_head_plus_norm_config_can_include_embeddings(tiny_vision_transformer):
    plan = mxft.head_plus_norm(
        tiny_vision_transformer,
        mxft.HeadPlusNormConfig(
            train_head=False,
            train_norm=False,
            include_embeddings=True,
            include_positional_parameters=True,
        ),
    )

    assert plan.trainable.patch_embed.proj.weight is not None
    assert plan.trainable.pos_embed is not None
    assert plan.trainable.blocks[0].norm1.weight is None
    assert plan.trainable.head.weight is None


def test_head_plus_norm_recipe_uses_custom_tagger(tiny_vision_transformer):
    plan = mxft.head_plus_norm(
        tiny_vision_transformer,
        mxft.HeadPlusNormConfig(
            train_head=False,
            train_norm=False,
            include_positional_parameters=True,
        ),
        tagger=_head_weight_as_position_tagger,
    )

    assert plan.trainable.head.weight is not None
    assert plan.param_info.head.weight.label == "head_no_decay"


def _token_leaves_as_head_and_norm_tagger(path, leaf):
    tags = set(mxft.canonical_tags_for_path(path, leaf))
    if path == ("pos_embed",):
        tags.add("head")
    if path == ("cls_token",):
        tags.add("norm")
    return frozenset(tags)


@pytest.mark.parametrize(
    ("config", "tagger", "expected"),
    (
        (
            mxft.HeadPlusNormConfig(
                train_head=False,
                train_norm=False,
                include_positional_parameters=True,
            ),
            _head_weight_as_position_tagger,
            {"pos_embed", "head.weight"},
        ),
        (
            # Without scales and biases, a norm-tagged leaf trains only when
            # its name is neither, as the tagged class token's is.
            mxft.HeadPlusNormConfig(
                train_norm_scale=False,
                train_norm_bias=False,
            ),
            _token_leaves_as_head_and_norm_tagger,
            {"pos_embed", "cls_token", "head.weight", "head.bias"},
        ),
    ),
    ids=("position", "head_and_norm"),
)
def test_head_plus_norm_spec_selects_by_the_tagger_given_to_prepare_finetune(
    tiny_vision_transformer, config, tagger, expected
):
    plan = mxft.prepare_finetune(
        tiny_vision_transformer, trainable=config.trainable_spec(), tagger=tagger
    )

    assert set(plan.report.target_paths) == expected


def test_partial_unfreeze_config_controls_span_and_embeddings(tiny_vision_transformer):
    plan = mxft.partial_unfreeze(
        tiny_vision_transformer,
        mxft.PartialUnfreezeConfig(
            fraction=0.5,
            train_embeddings=True,
            train_positional_parameters=True,
        ),
    )

    assert plan.trainable.blocks[0].attn.qkv.weight is None
    assert plan.trainable.blocks[1].attn.qkv.weight is not None
    assert plan.trainable.patch_embed.proj.weight is not None
    assert plan.trainable.pos_embed is not None


def test_partial_unfreeze_recipe_uses_custom_tagger(tiny_vision_transformer):
    plan = mxft.partial_unfreeze(
        tiny_vision_transformer,
        mxft.PartialUnfreezeConfig(
            fraction=0.5,
            train_head=False,
            train_norm=False,
            train_positional_parameters=True,
        ),
        tagger=_head_weight_as_position_tagger,
    )

    assert plan.trainable.head.weight is not None
    assert plan.param_info.head.weight.label == "head_no_decay"


def test_partial_ft_last_k_blocks_accepts_custom_tagger(tiny_vision_transformer):
    plan = mxft.partial_ft_last_k_blocks(
        tiny_vision_transformer,
        k=1,
        tagger=_head_weight_as_position_tagger,
    )

    assert plan.trainable.head.weight is not None
    assert plan.param_info.head.weight.label == "head_no_decay"


def test_lpft_stage_plans_accept_custom_tagger(tiny_vision_transformer):
    recipe = mxft.lpft()
    direct_stage2 = mxft.prepare_finetune(
        tiny_vision_transformer,
        trainable=recipe.stage2,
        labels=recipe.stage2_labels,
        tagger=_head_weight_as_position_tagger,
    )

    stage1 = recipe.stage1_plan(
        tiny_vision_transformer,
        tagger=_head_weight_as_position_tagger,
    )
    stage2 = recipe.stage2_plan(
        tiny_vision_transformer,
        tagger=_head_weight_as_position_tagger,
    )

    assert stage1.param_info.head.weight.label == "head_no_decay"
    assert (
        stage2.param_info.head.weight.label
        == direct_stage2.param_info.head.weight.label
    )


_TINY_BLOCK_LEAVES = tuple(
    f"{module}.{leaf}"
    for module in (
        "norm1",
        "attn.qkv",
        "attn.proj",
        "norm2",
        "mlp.fc1",
        "mlp.fc2",
    )
    for leaf in ("weight", "bias")
)

_PARTIAL_RECIPES = pytest.mark.parametrize(
    "make_plan",
    (
        lambda model, train_head=True: mxft.partial_ft_last_k_blocks(
            model, k=1, train_head=train_head
        ),
        lambda model, train_head=True: mxft.partial_unfreeze(
            model, mxft.PartialUnfreezeConfig(fraction=0.5, train_head=train_head)
        ),
    ),
    ids=("last_k_blocks", "partial_unfreeze"),
)


@_PARTIAL_RECIPES
def test_partial_recipes_train_the_final_norm_but_not_frozen_block_norms(
    tiny_vision_transformer, make_plan
):
    plan = make_plan(tiny_vision_transformer)

    assert set(plan.report.target_paths) == {
        *(f"blocks.1.{leaf}" for leaf in _TINY_BLOCK_LEAVES),
        "norm.weight",
        "norm.bias",
        "head.weight",
        "head.bias",
    }
    assert not any(label.startswith("block_00") for label in plan.group_specs)


class _NormedHead(eqx.Module):
    norm: eqx.nn.LayerNorm
    fc: eqx.nn.Linear


class _PreAndPostNormModel(eqx.Module):
    ln_pre: eqx.nn.LayerNorm
    blocks: tuple[eqx.nn.Linear, ...]
    norm: eqx.nn.LayerNorm
    head: _NormedHead


def _pre_and_post_norm_model():
    keys = jr.split(jr.PRNGKey(0), 3)
    return _PreAndPostNormModel(
        ln_pre=eqx.nn.LayerNorm(2),
        blocks=tuple(eqx.nn.Linear(2, 2, key=key) for key in keys[:2]),
        norm=eqx.nn.LayerNorm(2),
        head=_NormedHead(eqx.nn.LayerNorm(2), eqx.nn.Linear(2, 2, key=keys[2])),
    )


@_PARTIAL_RECIPES
@pytest.mark.parametrize("train_head", (True, False))
def test_partial_recipes_leave_pre_block_and_head_norms_to_their_own_flags(
    make_plan, train_head
):
    # ``ln_pre`` runs before the first block (SAM3 trunk layout), so training it
    # would need gradients through every frozen block.
    plan = make_plan(_pre_and_post_norm_model(), train_head)

    head = {"head.norm.weight", "head.norm.bias", "head.fc.weight", "head.fc.bias"}
    assert set(plan.report.target_paths) == {
        "blocks.1.weight",
        "blocks.1.bias",
        "norm.weight",
        "norm.bias",
        *(head if train_head else ()),
    }


def test_vision_partial_recipe_uses_last_blocks(tiny_vision_transformer):
    plan = mxft.recipes.partial_ft_last_k_blocks(
        tiny_vision_transformer,
        k=1,
    )

    assert plan.trainable.blocks[0].attn.qkv.weight is None
    assert plan.trainable.blocks[1].attn.qkv.weight is not None


def test_recommended_recipe_aliases_work(tiny_vision_transformer):
    lora = mxft.recipes.lora_transformer(
        tiny_vision_transformer,
        key=jr.PRNGKey(0),
        rank=2,
    )
    lora_all = mxft.recipes.lora_transformer_all_linear(
        tiny_vision_transformer,
        key=jr.PRNGKey(1),
        rank=2,
    )
    prompted = mxft.recipes.vpt_deep(
        tiny_vision_transformer,
        key=jr.PRNGKey(2),
        num_tokens=2,
    )
    bank = mxft.recipes.task_adapter_bank(
        tiny_vision_transformer,
        key=jr.PRNGKey(3),
        names=("task_a", "task_b"),
        bottleneck=3,
    )

    assert lora.blocks[0].attn.qkv.lora_A.shape[0] == 2
    assert lora_all.blocks[0].mlp.fc1.lora_A.shape[0] == 2
    assert prompted.prompts[0].shape == (2, 4)
    assert bank.blocks[0].mlp.adapter_names == ("task_a", "task_b")


def test_lora_all_linear_recipe_wraps_every_linear_but_the_head(
    tiny_vision_transformer,
):
    model = mxft.lora_transformer_all_linear(
        tiny_vision_transformer, key=jr.PRNGKey(0), rank=2
    )
    plan = mxft.prepare_finetune(
        model, trainable=mxft.TrainableSpec(mode="peft", method_name="lora")
    )

    assert {mxft.path_to_str(path) for path, _ in mxft.iter_lora_modules(model)} == {
        "patch_embed.proj",
        *(
            f"blocks.{index}.{module}"
            for index in range(2)
            for module in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
        ),
    }
    assert type(model.head) is eqx.nn.Linear
    assert plan.trainable.head.weight is not None
    assert plan.trainable.head.bias is not None


class _LooselyNamedNorm(eqx.Module):
    ln_final: eqx.nn.LayerNorm
    head: eqx.nn.Linear


def test_norm_recipes_select_registered_norm_layers_by_module_tag():
    # ``ln_final`` is not a norm name for the path tagger; its layer type is.
    model = _LooselyNamedNorm(
        eqx.nn.LayerNorm(2), eqx.nn.Linear(2, 2, key=jr.PRNGKey(0))
    )

    head_plus_norm = mxft.head_plus_norm(
        model, mxft.HeadPlusNormConfig(train_head=False)
    )
    bitfit = mxft.prepare_finetune(
        model,
        trainable=mxft.bitfit_trainable_spec(
            mxft.BitFitConfig(train_head=False, include_linear_bias=False)
        ),
    )

    assert set(head_plus_norm.report.target_paths) == {
        "ln_final.weight",
        "ln_final.bias",
    }
    assert bitfit.report.target_paths == ("ln_final.bias",)


@pytest.mark.parametrize(
    ("make_plan", "selects"),
    (
        (
            lambda model: mxft.head_plus_norm(model, tagger=flat_graph_tagger),
            lambda name, leaf: name == "head.fc" or name.endswith(("norm", "norm1")),
        ),
        (
            lambda model: mxft.partial_unfreeze(
                model,
                mxft.PartialUnfreezeConfig(
                    fraction=0.5, train_head=False, train_norm=False
                ),
                tagger=flat_graph_tagger,
            ),
            lambda name, leaf: name.startswith("blocks.1."),
        ),
        (
            lambda model: mxft.prepare_finetune(
                model,
                trainable=mxft.bitfit_trainable_spec(
                    mxft.BitFitConfig(train_head=False)
                ),
                tagger=flat_graph_tagger,
            ),
            lambda name, leaf: leaf == "bias",
        ),
        (
            lambda model: (
                mxft.continued_ssl_adaptation(
                    model,
                    mxft.ContinuedSSLAdaptationConfig(peft=None, train_norm=False),
                    key=jr.PRNGKey(0),
                    tagger=flat_graph_tagger,
                ).plan
            ),
            lambda name, leaf: name.startswith("blocks.1."),
        ),
    ),
    ids=("head_plus_norm", "partial_unfreeze", "bitfit", "continued_ssl"),
)
def test_recipes_use_the_plan_tagger_on_flat_graphs(
    flat_graph_model, make_plan, selects
):
    plan = make_plan(flat_graph_model)

    expected = {
        mxft.path_to_str(path)
        for path, _ in mxft.iter_param_leaves(flat_graph_model)
        if path[0] == "modules"
        and selects(path[1], path[2])
        and path not in FLAT_GRAPH_BUFFERS
    }
    assert set(plan.report.target_paths) == expected


def test_llrd_recipes_run_on_models_without_a_patch_embedding(flat_graph_model):
    full = mxft.full_ft_llrd(flat_graph_model, decay=0.5, tagger=flat_graph_tagger)
    partial = mxft.partial_ft_last_k_blocks(
        flat_graph_model, k=1, train_norm=False, tagger=flat_graph_tagger
    )

    assert full.param_info.modules["blocks.0.mlp.fc1"].weight.lr_multiplier == 0.5
    assert {path for path in partial.report.target_paths if "blocks" in path} == {
        mxft.path_to_str(path)
        for path, _ in mxft.iter_param_leaves(flat_graph_model)
        if str(path[1]).startswith("blocks.1.") and path not in FLAT_GRAPH_BUFFERS
    }


@pytest.mark.parametrize(
    "recipe",
    (
        mxft.lora_transformer,
        mxft.lora_transformer_all_linear,
    ),
)
def test_lora_recipes_skip_tagger_buffers(recipe, flat_graph_model):
    model = recipe(flat_graph_model, key=jr.PRNGKey(0), tagger=flat_graph_tagger)

    assert isinstance(model.modules["blocks.0.attn.qkv"], mxft.LoRAMergedLinear)
    assert type(model.modules["blocks.1.attn.qkv"]) is eqx.nn.Linear
    assert type(model.modules["head.fc"]) is eqx.nn.Linear


def test_lora_all_linear_recipe_finds_the_head_with_a_declared_tagger(
    declared_flat_graph_model,
):
    model = mxft.lora_transformer_all_linear(
        declared_flat_graph_model, key=jr.PRNGKey(0)
    )

    assert isinstance(model.modules["blocks.0.mlp.fc1"], mxft.LoRALinear)
    assert type(model.modules["head.fc"]) is eqx.nn.Linear


def test_dropout_exclusion_is_ignored_without_dropout_modules(flat_graph_model):
    # ``norm`` names several modules, which an exclusion otherwise rejects.
    model = mxft.set_dropout_rate(
        flat_graph_model, 0.1, exclude="norm", tagger=flat_graph_tagger
    )

    assert model is flat_graph_model


def test_recipes_use_the_tagger_a_model_declares(
    flat_graph_model, declared_flat_graph_model
):
    declared = mxft.partial_ft_last_k_blocks(
        declared_flat_graph_model, k=1, train_norm=False
    )
    explicit = mxft.partial_ft_last_k_blocks(
        flat_graph_model, k=1, train_norm=False, tagger=flat_graph_tagger
    )

    assert declared.report.target_paths == explicit.report.target_paths
    assert declared.report.trainable_by_label == explicit.report.trainable_by_label


def test_projection_head_recipe_uses_feature_vocabulary():
    parameters = inspect.signature(language_recipes.projection_head).parameters

    assert "in_features" in parameters
    assert "out_features" in parameters
    assert "out_dim" not in parameters


def test_language_recipes_work_on_tiny_text(tiny_text_encoder):
    lora = language_recipes.lora_encoder(tiny_text_encoder, key=jr.PRNGKey(0), rank=2)
    prefix = language_recipes.prefix_encoder(
        tiny_text_encoder, key=jr.PRNGKey(1), num_prefix_tokens=2
    )
    head = language_recipes.projection_head(
        in_features=4,
        out_features=3,
        key=jr.PRNGKey(2),
    )
    frozen = mxft.prepare_finetune(
        tiny_text_encoder, trainable=mxft.TrainableSpec(mode="frozen")
    )

    assert lora.blocks[0].attn.qkv.lora_A.shape[0] == 2
    assert prefix.prefixes[0].shape == (2, 4)
    assert head.head.layers[-1].out_features == 3
    assert frozen.report.trainable_params == 0


def test_audio_recipes_work_on_tiny_ast(tiny_ast_like_encoder):
    lora = audio_recipes.lora_ast(tiny_ast_like_encoder, key=jr.PRNGKey(0), rank=2)
    adapter = audio_recipes.adapter_ast(
        tiny_ast_like_encoder, key=jr.PRNGKey(1), bottleneck=3
    )
    head = audio_recipes.multilabel_tagging_head(4, 6, key=jr.PRNGKey(2))
    ctc = audio_recipes.ctc_head(4, 8, key=jr.PRNGKey(3))

    assert lora.blocks[0].attn.qkv.lora_A.shape[0] == 2
    assert adapter.blocks[0].mlp.adapters[0].down.out_features == 3
    assert head.head.linear.out_features == 6
    assert ctc.head.linear.out_features == 8
