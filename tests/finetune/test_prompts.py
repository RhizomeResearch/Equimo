"""Prompt tuning tests."""

from __future__ import annotations

import dataclasses
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as mxft
from finetune.fixtures import TinyTextEncoder, TinyVisionTransformer
from meristax.audio.models import AudioSpectrogramTransformer
from meristax.core._prng import site_key
from meristax.language.models import TextTransformerEncoder
from meristax.vision.models.vit import VisionTransformer
from support.init_stats import assert_normal, assert_uniform
from support.jaxpr import assert_prng_free_jaxpr

DROPOUT_PROMPT_CONFIGS = pytest.mark.parametrize(
    "config",
    [
        mxft.PromptConfig(num_tokens=2, prompt_dropout=0.5),
        mxft.VPTDeepConfig(num_tokens=2, prompt_dropout=0.5),
    ],
    ids=["shallow", "deep"],
)


class MixingBlock(eqx.Module):
    def __call__(self, x, **kwargs):
        del kwargs
        return x + jnp.mean(x, axis=0)


def _vit(**kwargs):
    options = {
        "img_size": 16,
        "in_channels": 3,
        "patch_size": 8,
        "dim": 8,
        "num_heads": 2,
        "depths": [1],
        "num_classes": 3,
        "key": jr.PRNGKey(50),
    }
    return VisionTransformer(**(options | kwargs))


@DROPOUT_PROMPT_CONFIGS
def test_prompt_dropout_changes_training_outputs_across_keys(
    config, tiny_vision_transformer
):
    prompted = mxft.apply_prompts(
        tiny_vision_transformer,
        config,
        key=jr.PRNGKey(0),
    )
    prompted = eqx.tree_at(
        lambda model: model.prompts,
        prompted,
        tuple(jnp.ones_like(prompt) for prompt in prompted.prompts),
    )
    x = jnp.ones((2, 3))

    first = prompted.features(x, key=jr.PRNGKey(1), inference=False)
    second = prompted.features(x, key=jr.PRNGKey(2), inference=False)

    assert not jnp.array_equal(first, second)


@pytest.mark.parametrize(
    ("make_base", "x"),
    [
        (TinyVisionTransformer, jnp.ones((2, 3))),
        (lambda: _vit(depths=[2]), jnp.ones((3, 16, 16))),
    ],
    ids=["token-model", "vit"],
)
@DROPOUT_PROMPT_CONFIGS
def test_prompt_dropout_is_disabled_during_inference(config, make_base, x):
    prompted = mxft.apply_prompts(
        make_base(),
        config,
        key=jr.PRNGKey(0),
    )

    first = prompted.features(x, key=jr.PRNGKey(1), inference=True)
    second = prompted.features(x, key=jr.PRNGKey(2), inference=True)

    assert jnp.array_equal(first, second)
    assert_prng_free_jaxpr(
        lambda value, key: prompted.features(value, key=key, inference=True),
        x,
        jr.PRNGKey(3),
    )


@DROPOUT_PROMPT_CONFIGS
def test_prompt_dropout_requires_key_during_training(config, tiny_vision_transformer):
    prompted = mxft.apply_prompts(
        tiny_vision_transformer,
        config,
        key=jr.PRNGKey(0),
    )

    with pytest.raises(ValueError, match="prompt dropout"):
        prompted.features(jnp.ones((2, 3)), inference=False)


@DROPOUT_PROMPT_CONFIGS
def test_prompt_dropout_replays_training_output_with_same_key(
    config, tiny_vision_transformer
):
    prompted = mxft.apply_prompts(
        tiny_vision_transformer,
        config,
        key=jr.PRNGKey(0),
    )
    x = jnp.ones((2, 3))
    key = jr.PRNGKey(1)

    first = prompted.features(x, key=key, inference=False)
    second = prompted.features(x, key=key, inference=False)

    assert jnp.array_equal(first, second)


def test_prompt_dropout_works_without_blocks():
    prompted = mxft.apply_prompts(
        TinyVisionTransformer(depth=0),
        mxft.VPTDeepConfig(num_tokens=2, prompt_dropout=0.5),
        key=jr.PRNGKey(0),
    )
    prompted = eqx.tree_at(
        lambda model: model.prompts,
        prompted,
        tuple(jnp.ones_like(prompt) for prompt in prompted.prompts),
    )
    x = jnp.ones((2, 3))

    first = prompted.features(x, key=jr.PRNGKey(1), inference=False)
    second = prompted.features(x, key=jr.PRNGKey(2), inference=False)

    assert not jnp.array_equal(first, second)


def test_vpt_deep_shapes(tiny_vision_transformer):
    prompted = mxft.apply_prompts(
        tiny_vision_transformer,
        mxft.VPTDeepConfig(num_tokens=3),
        key=jr.PRNGKey(0),
    )
    x = jnp.ones((2, 3))

    features = prompted.features(x)
    logits = prompted(x)

    assert features.shape == (6, 4)
    assert logits.shape == (2,)


def test_vpt_deep_inserts_before_replacing_prompt_slots():
    model = TinyVisionTransformer(depth=2, num_reg_tokens=2)
    prompted = mxft.apply_prompts(
        model,
        mxft.VPTDeepConfig(num_tokens=2),
        key=jr.PRNGKey(0),
    )
    x = jnp.ones((2, 3))

    features = prompted.features(x)

    assert features.shape == (7, 4)


def test_vpt_preserves_register_tokens_before_blocks():
    model = TinyVisionTransformer(depth=0, num_reg_tokens=2)
    reg_tokens = jnp.arange(8, dtype=jnp.float32).reshape(2, 4)
    model = eqx.tree_at(lambda m: m.reg_tokens, model, reg_tokens)
    model = eqx.tree_at(lambda m: m.norm, model, eqx.nn.Identity())
    prompted = mxft.apply_prompts(
        model,
        mxft.VPTDeepConfig(num_tokens=2),
        key=jr.PRNGKey(0),
    )
    x = jnp.ones((2, 3))

    features = prompted.features(x)

    assert features.shape == (7, 4)
    assert jnp.array_equal(features[3:5], reg_tokens)


def test_vpt_pooling_excludes_prompts(tiny_vision_transformer):
    prompted = mxft.apply_prompts(
        tiny_vision_transformer,
        mxft.PromptConfig(num_tokens=3),
        key=jr.PRNGKey(0),
    )
    x = jnp.ones((2, 3))

    pooled = mxft.extract_features(prompted, x, pool="mean_patch")
    features = prompted.features(x)
    manual = jnp.mean(features[4:], axis=0)

    assert jnp.allclose(pooled, manual, atol=1e-6)


@pytest.mark.parametrize(
    ("config", "inference"),
    [
        (mxft.PromptConfig(num_tokens=2), True),
        (mxft.PromptConfig(num_tokens=2), False),
        (mxft.VPTDeepConfig(num_tokens=2), True),
        (mxft.VPTDeepConfig(num_tokens=2), False),
    ],
    ids=["shallow-inference", "shallow-training", "deep-inference", "deep-training"],
)
def test_vpt_dynamic_rope_uses_prepared_grid(config, inference):
    # A non-square input gives a grid other than the configured 2x2 one, so a
    # prompt path that reused the configured grid would fail here.
    input_width, expected_tokens = 48, 13
    model = VisionTransformer(
        img_size=32,
        in_channels=3,
        patch_size=16,
        dim=8,
        num_heads=2,
        depths=[2],
        reg_tokens=4,
        num_classes=0,
        use_mask_token=True,
        use_global_pos_embed=False,
        use_local_pos_embed=True,
        local_pos_embed_reg=True,
        dynamic_img_size=True,
        key=jr.PRNGKey(0),
    )
    prompted = mxft.apply_prompts(model, config, key=jr.PRNGKey(1))
    x = jnp.ones((3, 32, input_width))
    mask = jnp.arange(2 * input_width // 16).reshape((2, -1)) % 2 == 0

    first = prompted.features(
        x,
        mask=mask,
        key=jr.PRNGKey(2),
        inference=inference,
    )
    second = prompted.features(
        x,
        mask=mask,
        key=jr.PRNGKey(2),
        inference=inference,
    )

    assert first.shape == (expected_tokens, 8)
    assert jnp.all(jnp.isfinite(first))
    assert jnp.array_equal(first, second)
    assert len(prompted.prompts) == (1 if config.depth == "shallow" else 2)


@pytest.mark.parametrize(
    ("config", "inference"),
    [
        (mxft.PromptConfig(num_tokens=2), True),
        (mxft.PromptConfig(num_tokens=2), False),
        (mxft.VPTDeepConfig(num_tokens=2), True),
        (mxft.VPTDeepConfig(num_tokens=2), False),
    ],
    ids=["shallow-inference", "shallow-training", "deep-inference", "deep-training"],
)
def test_vpt_static_rope_preserves_mask_and_position_preparation(config, inference):
    model = VisionTransformer(
        img_size=32,
        in_channels=3,
        patch_size=16,
        dim=8,
        num_heads=2,
        depths=[1],
        reg_tokens=4,
        num_classes=0,
        use_mask_token=True,
        use_global_pos_embed=True,
        use_local_pos_embed=True,
        local_pos_embed_reg=True,
        key=jr.PRNGKey(0),
    )
    prompted = mxft.apply_prompts(model, config, key=jr.PRNGKey(1))
    x = jnp.ones((3, 32, 32))
    mask = jnp.array([[True, False], [True, False]])

    masked = prompted.features(
        x,
        mask=mask,
        key=jr.PRNGKey(2),
        inference=inference,
    )
    unmasked = prompted.features(
        x,
        key=jr.PRNGKey(2),
        inference=inference,
    )

    assert masked.shape == (11, 8)
    assert jnp.all(jnp.isfinite(masked))
    assert not jnp.allclose(masked, unmasked)


def test_vit_features_token_transform_receives_dynamic_grid_and_rope():
    model = VisionTransformer(
        img_size=32,
        in_channels=3,
        patch_size=16,
        dim=8,
        num_heads=2,
        depths=[2],
        reg_tokens=4,
        num_classes=0,
        use_global_pos_embed=False,
        use_local_pos_embed=True,
        local_pos_embed_reg=True,
        dynamic_img_size=True,
        key=jr.PRNGKey(0),
    )
    x = jnp.ones((3, 32, 48))
    observed = []

    def observe(tokens, rotary, index, height, width, key, inference):
        del key, inference
        observed.append((index, height, width, rotary.sequence_length))
        return tokens, rotary

    transformed = model.features(
        x, key=jr.PRNGKey(1), inference=False, token_transform=observe
    )

    # A 32x48 image in 16x16 patches is a 2x3 grid: 1 class + 4 registers + 6.
    assert transformed.shape == (11, 8)
    assert observed == [(0, 2, 3, 11), (1, 2, 3, 11)]


def test_prompt_trainable_only_prompts_and_head(tiny_vision_transformer):
    prompted = mxft.apply_prompts(
        tiny_vision_transformer,
        mxft.PromptConfig(num_tokens=3),
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        prompted,
        trainable=mxft.TrainableSpec(
            mode="peft", method_name="prompt", train_head=True
        ),
    )

    assert plan.trainable.prompts[0] is not None
    assert plan.trainable.base.patch_embed.proj.weight is None
    assert plan.trainable.base.head.weight is not None
    assert "prompt_decay" in plan.report.trainable_by_label


def test_soft_prompt_uses_text_embedding_initialization(tiny_text_encoder):
    prompted = mxft.apply_prompts(
        tiny_text_encoder,
        mxft.SoftPromptConfig(num_tokens=2),
        key=jr.PRNGKey(0),
    )
    token_ids = jnp.array([0, 1, 2])

    features = prompted.features(token_ids)
    logits = prompted(token_ids)
    plan = mxft.prepare_finetune(
        prompted,
        trainable=mxft.TrainableSpec(
            mode="peft",
            method_name="prompt",
            train_head=False,
        ),
    )

    assert jnp.array_equal(
        prompted.prompts[0], tiny_text_encoder.token_embed.weight[:2]
    )
    assert features.shape == (5, tiny_text_encoder.dim)
    assert logits.shape == (tiny_text_encoder.token_embed.weight.shape[0],)
    assert "prompt_decay" in plan.report.trainable_by_label
    assert plan.trainable.base.head.weight is None


def test_deep_prompt_config_can_share_across_layers(tiny_vision_transformer):
    model = tiny_vision_transformer
    prompted = mxft.apply_prompts(
        model,
        mxft.PTuningV2Config(num_tokens=2, share_across_layers=True),
        key=jr.PRNGKey(0),
    )

    features = prompted.features(jnp.ones((2, 3)))

    assert len(prompted.prompts) == 1
    assert features.shape == (5, model.dim)


def test_ptuning_v2_rejects_unimplemented_mlp_reparameterizer(
    tiny_text_encoder,
):
    with pytest.raises(ValueError, match="reparameterizer"):
        mxft.apply_prompts(
            tiny_text_encoder,
            mxft.PTuningV2Config(reparameterizer="mlp"),
            key=jr.PRNGKey(0),
        )


def test_prompts_receive_gradients_when_blocks_mix_tokens(tiny_vision_transformer):
    model = eqx.tree_at(
        lambda m: m.blocks,
        tiny_vision_transformer,
        tuple(MixingBlock() for _ in tiny_vision_transformer.blocks),
    )
    prompted = mxft.apply_prompts(
        model,
        mxft.VPTDeepConfig(num_tokens=2),
        key=jr.PRNGKey(0),
    )
    x = jnp.ones((2, 3))

    def loss_fn(prompts):
        local = eqx.tree_at(lambda m: m.prompts, prompted, prompts)
        return jnp.sum(local(x))

    grads = eqx.filter_grad(loss_fn)(prompted.prompts)

    assert all(jnp.any(grad != 0) for grad in grads)


class _HeadlessTokenModel(eqx.Module):
    token_embed: eqx.nn.Embedding
    blocks: tuple

    def __call__(self, token_ids):
        return eqx.filter_vmap(self.token_embed)(token_ids)


def test_prompted_headless_model_call_requires_head():
    model = _HeadlessTokenModel(eqx.nn.Embedding(5, 4, key=jr.PRNGKey(0)), ())
    prompted = mxft.apply_prompts(
        model, mxft.PromptConfig(num_tokens=2), key=jr.PRNGKey(1)
    )
    token_ids = jnp.array([0, 1, 2])

    assert prompted.features(token_ids).shape == (5, 4)
    with pytest.raises(ValueError, match="head"):
        prompted(token_ids)


class _TokenModelWithEmbedTokensTable(_HeadlessTokenModel):
    # Hugging Face text models name their token-embedding table embed_tokens.
    embed_tokens: eqx.nn.Embedding


def test_prompted_token_model_ignores_an_embed_tokens_table():
    model = _TokenModelWithEmbedTokensTable(
        eqx.nn.Embedding(5, 4, key=jr.PRNGKey(0)),
        (),
        eqx.nn.Embedding(5, 4, key=jr.PRNGKey(2)),
    )
    prompted = mxft.apply_prompts(
        model, mxft.PromptConfig(num_tokens=2), key=jr.PRNGKey(1)
    )
    token_ids = jnp.array([0, 1, 2])

    # Only AST's embedding stage (with patch_embed and cls_token) is called as
    # embed_tokens; a text model still embeds through token_embed, and the
    # prompts go after its first row (prepend_to="after_cls").
    tokens = jax.vmap(model.token_embed)(token_ids)
    expected = jnp.concatenate([tokens[:1], prompted.prompts[0], tokens[1:]])
    assert jnp.array_equal(prompted.features(token_ids), expected)


def _prompted_real_vit(global_pool, prepend_to, exclude_prompt_tokens):
    base = VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=8,
        patch_size=8,
        num_heads=2,
        depths=[1],
        reg_tokens=4,
        num_classes=3,
        global_pool=global_pool,
        key=jr.PRNGKey(30),
    )
    return mxft.apply_prompts(
        base,
        mxft.PromptConfig(
            num_tokens=3,
            prepend_to=prepend_to,
            exclude_prompt_tokens_from_pool=exclude_prompt_tokens,
        ),
        key=jr.PRNGKey(31),
    )


def _expected_vpt_readout(tokens, global_pool, prepend_to, exclude_prompt_tokens):
    # VPT (Jia et al. 2022; KMnP/vpt src/models/vit_prompt/vit.py) applies the
    # encoder norm, then classifies the CLS token. Layouts with 3 prompts and 4
    # registers: after_cls [cls, p*3, reg*4, patch*4]; before_all
    # [p*3, cls, reg*4, patch*4].
    cls_index, prompts = (
        (0, tokens[1:4]) if prepend_to == "after_cls" else (3, tokens[:3])
    )
    pooled_tokens = tokens[8:]
    if not exclude_prompt_tokens:
        pooled_tokens = jnp.concatenate([prompts, pooled_tokens])
    patch_mean = jnp.mean(pooled_tokens, axis=0)
    return {
        "token": tokens[cls_index],
        "avg": patch_mean,
        "cls_patch_mean": jnp.concatenate([tokens[cls_index], patch_mean]),
    }[global_pool]


@pytest.mark.parametrize("exclude_prompt_tokens", [True, False])
@pytest.mark.parametrize("prepend_to", ["after_cls", "before_all"])
@pytest.mark.parametrize("global_pool", ["token", "avg", "cls_patch_mean"])
def test_prompted_vit_reads_out_normalized_cls_and_patches_by_layout(
    global_pool, prepend_to, exclude_prompt_tokens
):
    prompted = _prompted_real_vit(global_pool, prepend_to, exclude_prompt_tokens)
    base = prompted.base
    x = jr.normal(jr.PRNGKey(32), (3, 16, 16))

    tokens = jax.vmap(base.norm)(prompted.features(x))
    readout = _expected_vpt_readout(
        tokens, global_pool, prepend_to, exclude_prompt_tokens
    )

    assert jnp.allclose(prompted.forward_features(x), tokens)
    assert jnp.allclose(prompted(x), base.head(readout), atol=1e-6)
    # The default probe pool reads the same classifier input.
    auto = mxft.extract_features(prompted, x)
    assert jnp.allclose(auto, readout, atol=1e-6)


def test_prompted_vit_without_global_pool_classifies_every_non_prompt_token():
    prompted = _prompted_real_vit("", "after_cls", exclude_prompt_tokens=True)
    base = prompted.base
    x = jr.normal(jr.PRNGKey(33), (3, 16, 16))

    # timm's empty global_pool keeps every token; the base classifies each.
    tokens = jax.vmap(base.norm)(prompted.features(x))
    expected = jax.vmap(base.head)(jnp.delete(tokens, jnp.arange(1, 4), axis=0))

    assert jnp.allclose(prompted(x), expected, atol=1e-6)


def _tiny_ast(global_pool="token", depths=(1,), **dropout):
    return AudioSpectrogramTransformer(
        input_fdim=16,
        input_tdim=16,
        dim=8,
        patch_size=8,
        fstride=8,
        tstride=8,
        num_heads=2,
        depths=list(depths),
        num_classes=3,
        global_pool=global_pool,
        head_norm_layer="layernorm",
        key=jr.PRNGKey(40),
        **dropout,
    )


def _expected_ast_readout(tokens, global_pool):
    # Reference AST averages the normalized class and distillation tokens
    # (YuanGongND/ast src/models/ast_models.py:183-184 at 31088be); patch
    # readouts skip both. ``tokens`` is [cls, dist, patch*4].
    patch_mean = jnp.mean(tokens[2:], axis=0)
    return {
        "token": 0.5 * (tokens[0] + tokens[1]),
        "avg": patch_mean,
        "cls_patch_mean": jnp.concatenate([tokens[0], patch_mean]),
    }[global_pool]


@pytest.mark.parametrize("prepend_to", ["after_cls", "before_all"])
@pytest.mark.parametrize("global_pool", ["token", "avg", "cls_patch_mean"])
def test_prompted_ast_reads_out_its_tokens_as_the_base_model_does(
    global_pool, prepend_to
):
    base = _tiny_ast(global_pool)
    prompted = mxft.apply_prompts(
        base,
        mxft.PromptConfig(num_tokens=3, prepend_to=prepend_to),
        key=jr.PRNGKey(41),
    )
    x = jr.normal(jr.PRNGKey(42), (16, 16))

    # after_cls: [cls, p*3, dist, patch*4]; before_all: [p*3, cls, dist, patch*4].
    tokens = jax.vmap(base.norm)(prompted.features(x))
    prompt_rows = jnp.arange(1, 4) if prepend_to == "after_cls" else jnp.arange(3)
    readout = _expected_ast_readout(
        jnp.delete(tokens, prompt_rows, axis=0), global_pool
    )
    native = mxft.extract_features(
        prompted,
        x,
        feature_spec=mxft.FeatureSpec("forward_features", "BNC", "all", "native"),
    )

    assert tokens.shape == (9, 8)
    assert jnp.allclose(prompted.forward_features(x), tokens)
    assert jnp.allclose(prompted(x), base.head(base.head_norm(readout)), atol=1e-6)
    assert jnp.allclose(mxft.extract_features(prompted, x), readout, atol=1e-6)
    assert jnp.allclose(native, readout, atol=1e-6)


def test_prompted_ast_inserts_prompts_after_its_embedded_tokens():
    base = _tiny_ast(depths=(0,))
    prompted = mxft.apply_prompts(
        base, mxft.PromptConfig(num_tokens=3), key=jr.PRNGKey(43)
    )
    x = jr.normal(jr.PRNGKey(44), (16, 16))

    # Without blocks, the base's features are its embedded, positioned tokens.
    embedded = base.features(x, inference=True)
    expected = jnp.concatenate([embedded[:1], prompted.prompts[0], embedded[1:]])

    assert jnp.allclose(prompted.features(x), expected)


def test_prompted_ast_embedding_dropout_draws_from_key_site_one():
    base = _tiny_ast(depths=(0,), pos_drop_rate=0.5)
    prompted = mxft.apply_prompts(
        base, mxft.PromptConfig(num_tokens=3, base_mode="caller"), key=jr.PRNGKey(47)
    )
    x = jr.normal(jr.PRNGKey(48), (16, 16))
    key = jr.PRNGKey(49)

    # ``__call__`` hands its key to both the features and a keyed head, whose
    # keys come from site 0 (core/layers/_apply.py), so the embedding dropout
    # must draw from another site.
    def embedded(site):
        tokens = base.embed_tokens(
            x, key=site_key(key, site, inference=False), inference=False
        )
        return jnp.concatenate([tokens[:1], prompted.prompts[0], tokens[1:]])

    features = prompted.features(x, key=key, inference=False)

    assert jnp.allclose(features, embedded(1))
    assert not jnp.allclose(features, embedded(0))


def test_vpt_deep_on_ast_replaces_prompts_before_every_chunked_layer():
    base = _tiny_ast(depths=(2,))
    prompted = mxft.apply_prompts(
        base, mxft.VPTDeepConfig(num_tokens=2), key=jr.PRNGKey(45)
    )
    x = jr.normal(jr.PRNGKey(46), (16, 16))

    # VPT-deep (KMnP/vpt src/models/vit_prompt/vit.py:75-87, 109-129 at
    # 4410440): prompts follow the CLS token before the first layer, replace
    # the same rows before every later layer, and the encoder norm ends.
    first, second = base.blocks[0].blocks
    p0, p1 = prompted.prompts
    tokens = base.embed_tokens(x, key=None, inference=True)
    tokens = jnp.concatenate([tokens[:1], p0, tokens[1:]])
    tokens = first(tokens, inference=True)
    tokens = jnp.concatenate([tokens[:1], p1, tokens[3:]])
    tokens = second(tokens, inference=True)

    assert len(prompted.prompts) == 2
    assert jnp.allclose(
        prompted.forward_features(x), jax.vmap(base.norm)(tokens), atol=1e-6
    )


class _ClsTokenModel(eqx.Module):
    token_embed: eqx.nn.Embedding
    cls_token: jax.Array
    blocks: tuple
    head: eqx.nn.Linear
    global_pool: str = eqx.field(static=True)


def _prompted_cls_token_model(global_pool):
    model = _ClsTokenModel(
        eqx.nn.Embedding(5, 4, key=jr.PRNGKey(0)),
        jr.normal(jr.PRNGKey(1), (1, 4)),
        (),
        eqx.nn.Linear(4, 2, key=jr.PRNGKey(2)),
        global_pool,
    )
    return mxft.apply_prompts(model, mxft.PromptConfig(num_tokens=2), key=jr.PRNGKey(3))


def test_prompted_call_and_auto_pool_resolve_a_pool_alias_alike():
    prompted = _prompted_cls_token_model("mean")
    token_ids = jnp.array([0, 1, 2])

    # Layout: [cls, prompt*2, token*3], no final norm; "mean" is the
    # patch-average alias extract_features accepts.
    expected = jnp.mean(prompted.forward_features(token_ids)[3:], axis=0)

    assert jnp.allclose(mxft.extract_features(prompted, token_ids), expected)
    assert jnp.allclose(prompted(token_ids), prompted.base.head(expected), atol=1e-6)


def test_prompted_call_rejects_a_base_readout_it_cannot_mirror():
    prompted = _prompted_cls_token_model("map")
    token_ids = jnp.array([0, 1, 2])

    # A pooled feature still reads the CLS token, as for unprompted models;
    # the classifier would see a readout the base never applies, so it raises.
    cls_token = prompted.forward_features(token_ids)[0]

    assert jnp.allclose(mxft.extract_features(prompted, token_ids), cls_token)
    with pytest.raises(ValueError, match="cannot mirror the base readout"):
        prompted(token_ids)


class _PatchBlocksModel(eqx.Module):
    """Hierarchical-backbone shape: patch embedding and blocks, no class token."""

    patch_embed: eqx.nn.Linear
    blocks: tuple
    dim: int = eqx.field(static=True)


class _StoredFeaturesModel(eqx.Module):
    """A user model whose ``features`` is stored data, not ViT's hook."""

    features: jax.Array


@pytest.mark.parametrize(
    "model",
    [
        _PatchBlocksModel(eqx.nn.Linear(3, 4, key=jr.PRNGKey(0)), (), 4),
        TextTransformerEncoder(8, 2.0, 1, 2, 20, key=jr.PRNGKey(0)),
        _StoredFeaturesModel(jnp.zeros((2, 4))),
    ],
    ids=[
        "patches-without-cls",
        "text-encoder-without-blocks",
        "stored-features-array",
    ],
)
def test_apply_prompts_rejects_bases_without_a_prompted_token_path(model):
    with pytest.raises(ValueError, match="PromptedModel supports"):
        mxft.apply_prompts(model, mxft.PromptConfig(num_tokens=2), key=jr.PRNGKey(1))


def test_prompted_text_model_auto_pool_reads_first_input_token(tiny_text_encoder):
    prompted = mxft.apply_prompts(
        tiny_text_encoder,
        mxft.SoftPromptConfig(num_tokens=2),
        key=jr.PRNGKey(0),
    )
    token_ids = jnp.array([1, 2, 3])

    features = prompted.features(token_ids)
    pooled = mxft.extract_features(prompted, token_ids)

    # Input prompts come first, so the first input token follows them.
    assert jnp.allclose(pooled, features[2])
    assert jnp.allclose(prompted(token_ids), prompted.base.head(features[2]))


_DROPOUT_BASES = pytest.mark.parametrize(
    ("make_base", "x"),
    [
        (
            lambda: _vit(depths=[2], proj_drop=0.5, drop_path_rate=0.5),
            jnp.ones((3, 16, 16)),
        ),
        (
            lambda: _tiny_ast(depths=(2,), pos_drop_rate=0.5, proj_drop=0.5),
            jnp.ones((16, 16)),
        ),
    ],
    ids=["vit", "ast"],
)


@pytest.mark.parametrize("endpoint", ["features", "forward_features", "__call__"])
@pytest.mark.parametrize(
    "config",
    [mxft.PromptConfig(num_tokens=2), mxft.VPTDeepConfig(num_tokens=2)],
    ids=["shallow", "deep"],
)
@_DROPOUT_BASES
def test_prompted_model_runs_a_frozen_base_in_inference_mode(
    make_base, x, config, endpoint
):
    prompted = mxft.apply_prompts(make_base(), config, key=jr.PRNGKey(0))
    call = getattr(prompted, endpoint)

    # VPT's train() keeps the frozen embeddings and encoder in eval mode
    # (KMnP/vpt src/models/vit_prompt/vit.py:89-100 at 4410440), so training
    # the prompts runs none of the base's dropout or drop-path and needs no key.
    expected = call(x, inference=True)

    assert jnp.allclose(call(x, key=jr.PRNGKey(1), inference=False), expected)
    assert jnp.allclose(call(x, inference=False), expected)


@pytest.mark.parametrize("endpoint", ["features", "__call__"])
@_DROPOUT_BASES
def test_prompted_model_base_mode_caller_keeps_base_dropout(make_base, x, endpoint):
    config = mxft.VPTDeepConfig(num_tokens=2, base_mode="caller")
    prompted = mxft.apply_prompts(make_base(), config, key=jr.PRNGKey(0))
    call = getattr(prompted, endpoint)

    first = call(x, key=jr.PRNGKey(1), inference=False)
    second = call(x, key=jr.PRNGKey(2), inference=False)

    assert not jnp.allclose(first, call(x, inference=True))
    assert not jnp.allclose(first, second)


@pytest.mark.parametrize(
    "config",
    [
        mxft.PromptConfig(num_tokens=2, prompt_dropout=0.5),
        mxft.VPTDeepConfig(num_tokens=2, prompt_dropout=0.5),
    ],
    ids=["shallow", "deep"],
)
@pytest.mark.parametrize(
    ("make_base", "x"),
    [
        (lambda: _vit(depths=[2]), jnp.ones((3, 16, 16))),
        (lambda: _tiny_ast(depths=(2,)), jnp.ones((16, 16))),
    ],
    ids=["vit", "ast"],
)
def test_prompt_dropout_masks_do_not_depend_on_the_base_mode(make_base, x, config):
    base = make_base()
    key = jr.PRNGKey(1)

    def features(base_mode, inference):
        prompted = mxft.apply_prompts(
            base,
            dataclasses.replace(config, base_mode=base_mode),
            key=jr.PRNGKey(0),
        )
        prompted = eqx.tree_at(
            lambda model: model.prompts,
            prompted,
            tuple(jnp.ones_like(prompt) for prompt in prompted.prompts),
        )
        return prompted.features(x, key=key, inference=inference)

    # A base without dropout computes the same in both modes, so equal outputs
    # mean the prompts drew the same dropout masks from the same key.
    frozen = features("inference", inference=False)

    assert jnp.array_equal(frozen, features("caller", inference=False))
    assert not jnp.allclose(frozen, features("inference", inference=True))


def _lora_with_dropout(model):
    tuned = mxft.apply_lora(
        model, mxft.LoRAConfig(rank=2, dropout=0.5), key=jr.PRNGKey(3)
    )
    # LoRA starts with B = 0, so its dropout would not reach the output.
    return jax.tree.map(
        lambda node: (
            eqx.tree_at(lambda lora: lora.lora_B, node, jnp.ones_like(node.lora_B))
            if isinstance(node, mxft.LoRALinear)
            else node
        ),
        tuned,
        is_leaf=lambda node: isinstance(node, mxft.LoRALinear),
    )


def _lora_then_prompts(base_mode):
    return mxft.apply_prompts(
        _lora_with_dropout(_vit(depths=[2])),
        mxft.PromptConfig(num_tokens=2, base_mode=base_mode),
        key=jr.PRNGKey(0),
    )


def _prompts_then_lora(base_mode):
    return _lora_with_dropout(
        mxft.apply_prompts(
            _vit(depths=[2]),
            mxft.PromptConfig(num_tokens=2, base_mode=base_mode),
            key=jr.PRNGKey(0),
        )
    )


@pytest.mark.parametrize(
    ("base_mode", "base_dropout_runs"),
    [("auto", True), ("caller", True), ("inference", False)],
)
@pytest.mark.parametrize(
    "make_model",
    [_lora_then_prompts, _prompts_then_lora],
    ids=["lora-first", "prompts-first"],
)
def test_prompted_model_trains_other_peft_wrappers_in_the_callers_mode(
    make_model, base_mode, base_dropout_runs
):
    model = make_model(base_mode)
    x = jnp.ones((3, 16, 16))

    # LoRA leaves inside the base train with the prompts, so by default their
    # dropout follows the call; an explicit ``"inference"`` still freezes it.
    first = model(x, key=jr.PRNGKey(5), inference=False)
    second = model(x, key=jr.PRNGKey(6), inference=False)

    assert bool(jnp.allclose(first, second)) is not base_dropout_runs


class _DropoutBlock(eqx.Module):
    dropout: eqx.nn.Dropout

    def __call__(self, x, *, key=None, inference=None):
        return self.dropout(x, key=key, inference=inference)


class _DropoutTextModel(eqx.Module):
    dim: int = eqx.field(static=True)
    token_embed: eqx.nn.Embedding
    blocks: tuple


@pytest.mark.parametrize(
    ("base_mode", "base_dropout_runs"),
    [("auto", True), ("caller", True), ("inference", False)],
)
@pytest.mark.parametrize(
    "config_class",
    [mxft.PromptConfig, mxft.SoftPromptConfig, mxft.PTuningV2Config],
    ids=["prompt", "soft-prompt", "p-tuning-v2"],
)
def test_prompted_text_model_keeps_base_dropout_by_default(
    config_class, base_mode, base_dropout_runs
):
    model = _DropoutTextModel(
        4,
        eqx.nn.Embedding(5, 4, key=jr.PRNGKey(0)),
        (_DropoutBlock(eqx.nn.Dropout(0.5)), _DropoutBlock(eqx.nn.Dropout(0.5))),
    )
    prompted = mxft.apply_prompts(
        model, config_class(num_tokens=2, base_mode=base_mode), key=jr.PRNGKey(1)
    )
    token_ids = jnp.array([0, 1, 2])

    # Text prompt tuning trains against the frozen encoder in train mode:
    # P-Tuning v2 freezes BERT with requires_grad=False alone
    # (THUDM/P-tuning-v2 model/sequence_classification.py:110-111,226-227 at
    # b1520c9), and Lester et al.'s runs keep T5's 0.1 dropout.
    first = prompted.features(token_ids, key=jr.PRNGKey(2), inference=False)
    second = prompted.features(token_ids, key=jr.PRNGKey(3), inference=False)

    assert bool(jnp.allclose(first, second)) is not base_dropout_runs


def test_prompt_config_rejects_an_unknown_base_mode():
    with pytest.raises(ValueError, match="base_mode"):
        mxft.PromptConfig(base_mode="train")


@pytest.mark.parametrize(
    ("spec", "base_dropout_runs"),
    [
        (mxft.TrainableSpec(mode="peft"), False),
        (mxft.TrainableSpec(mode="head"), False),
        (mxft.TrainableSpec(mode="peft", train_norm=True), False),
        (mxft.TrainableSpec(mode="peft", train_bias=True), False),
        (mxft.TrainableSpec(mode="norm"), False),
        (mxft.TrainableSpec(mode="bias"), False),
        (mxft.TrainableSpec(mode="head_plus_norm"), False),
        (mxft.bitfit_trainable_spec(), False),
        (mxft.TrainableSpec(mode="partial"), False),
        (mxft.TrainableSpec(mode="partial", depth_range=(0, 2)), False),
        (
            mxft.TrainableSpec(
                mode="surgical",
                target=mxft.TargetSpec(include=("prompts", "base.cls_token")),
            ),
            False,
        ),
        (mxft.TrainableSpec(mode="full"), True),
        (mxft.TrainableSpec(mode="full", train_head=False), True),
        (
            mxft.TrainableSpec(
                mode="full",
                freeze=mxft.TargetSpec(tags_any=("embedding.patch",)),
            ),
            True,
        ),
        (
            mxft.TrainableSpec(
                mode="surgical", target=mxft.TargetSpec(include=("base",))
            ),
            True,
        ),
        (
            mxft.TrainableSpec(mode="full", freeze=mxft.TargetSpec(include=("base",))),
            False,
        ),
        (
            mxft.TrainableSpec(
                mode="full", freeze=mxft.TargetSpec(tags_any=("weight",))
            ),
            False,
        ),
        (
            mxft.TrainableSpec(
                mode="full",
                freeze=mxft.TargetSpec(include=("base.blocks.0.blocks.0",)),
            ),
            False,
        ),
        (
            mxft.TrainableSpec(
                mode="full", freeze=mxft.TargetSpec(include=("base.blocks",))
            ),
            False,
        ),
    ],
    ids=[
        "prompts",
        "head",
        "prompts-norm",
        "prompts-bias",
        "norm",
        "bias",
        "head-plus-norm",
        "bitfit",
        "partial-last-block",
        "partial-every-block",
        "cls-prompt",
        "full",
        "full-without-head",
        "full-frozen-patch-embedding",
        "surgical-whole-base",
        "full-frozen-base",
        "full-frozen-weights",
        "full-frozen-first-block",
        "full-frozen-blocks",
    ],
)
def test_prepare_finetune_runs_only_a_fully_trained_prompt_base_in_the_callers_mode(
    spec, base_dropout_runs
):
    base = _vit(depths=[2], drop_path_rate=0.5, proj_drop=0.5)
    prompted = mxft.apply_prompts(
        base, mxft.PromptConfig(num_tokens=2), key=jr.PRNGKey(0)
    )
    model = mxft.prepare_finetune(prompted, trainable=spec).combine()
    x = jnp.ones((3, 16, 16))

    first = model(x, key=jr.PRNGKey(1), inference=False)
    second = model(x, key=jr.PRNGKey(2), inference=False)

    # VPT keeps a prompted encoder in eval mode (KMnP/vpt @ 4410440
    # src/models/vit_prompt/vit.py:89-100), as it does for partial-k
    # (src/models/vit_models.py:33-38,173-174); only end2end trains it in
    # train mode. A plan reaches end2end by what trains, not by its mode, so a
    # "full" plan with freeze targets in the blocks or on the weights is
    # partial; only the frozen patch embedding, which runs no dropout, is
    # allowed (full_ft_llrd).
    assert (not jnp.allclose(first, second)) is base_dropout_runs


def test_full_ft_llrd_runs_a_prompted_base_in_the_callers_mode():
    prompted = mxft.apply_prompts(
        _vit(depths=[2], drop_path_rate=0.5),
        mxft.PromptConfig(num_tokens=2),
        key=jr.PRNGKey(0),
    )

    plan = mxft.full_ft_llrd(prompted)

    assert plan.combine().config.base_mode == "caller"


def test_prepare_finetune_counts_ast_head_norm_with_the_head_outside_the_base():
    prompted = mxft.apply_prompts(
        _tiny_ast(), mxft.PromptConfig(num_tokens=2), key=jr.PRNGKey(0)
    )
    # AST's mlp_head is LayerNorm then Linear (YuanGongND/ast
    # src/models/ast_models.py:73 at 31088be), and PromptedModel applies both
    # after the base, so a plan that trains neither still trains the whole base.
    spec = mxft.TrainableSpec(
        mode="surgical",
        target=mxft.TargetSpec(
            include=("base",), exclude=("base.head", "base.head_norm")
        ),
        train_head=False,
    )

    plan = mxft.prepare_finetune(prompted, trainable=spec)

    assert not any("head" in path for path in plan.report.target_paths)
    assert plan.combine().config.base_mode == "caller"


def test_prepare_finetune_keeps_an_explicit_prompt_base_mode():
    prompted = mxft.apply_prompts(
        _vit(),
        mxft.PromptConfig(num_tokens=2, base_mode="inference"),
        key=jr.PRNGKey(0),
    )

    plan = mxft.prepare_finetune(prompted, trainable=mxft.TrainableSpec(mode="full"))

    assert plan.combine().config.base_mode == "inference"


@pytest.mark.parametrize(
    "config",
    [mxft.PromptConfig(num_tokens=200), mxft.VPTDeepConfig(num_tokens=200)],
    ids=["shallow", "deep"],
)
@pytest.mark.parametrize(
    ("make_base", "fan_in"),
    [
        # RGB 4x4 patches, as VPT's 3 * prod(patch_size).
        (lambda: _vit(patch_size=4, depths=[2]), 3 * 4 * 4),
        # One-channel 8x8 spectrogram patches.
        (lambda: _tiny_ast(depths=(2,)), 1 * 8 * 8),
        # SSF wraps the patch convolution; its fan-in is the wrapped one's.
        (
            lambda: mxft.apply_scale_shift(
                _vit(patch_size=4, depths=[2]),
                mxft.ScaleShiftConfig.paper_lian2022_vit(),
                key=jr.PRNGKey(1),
            ),
            3 * 4 * 4,
        ),
    ],
    ids=["vit", "ast", "vit-scale-shift"],
)
def test_patch_bases_default_to_vpt_xavier_uniform_prompts(make_base, fan_in, config):
    prompted = mxft.apply_prompts(make_base(), config, key=jr.PRNGKey(0))
    dim = 8

    # KMnP/vpt src/models/vit_prompt/vit.py:57-70 at 4410440: U(-v, v) with
    # v = sqrt(6 / (in_channels * prod(patch_size) + prompt_dim)), where the
    # prompt width is the hidden size without a prompt projection.
    bound = math.sqrt(6.0 / (fan_in + dim))
    for prompt in prompted.prompts:
        assert prompt.shape == (200, dim)
        assert prompt.dtype == jnp.float32
        assert_uniform(prompt, bound)
    if len(prompted.prompts) > 1:
        assert not jnp.allclose(prompted.prompts[0], prompted.prompts[1])


@pytest.mark.parametrize(
    ("make_base", "config", "std"),
    [
        (
            lambda: _vit(patch_size=4),
            mxft.PromptConfig(num_tokens=200, init="normal", init_std=0.5),
            0.5,
        ),
        (TinyTextEncoder, mxft.PromptConfig(num_tokens=400), 0.02),
    ],
    ids=["explicit-normal-on-vit", "text-default"],
)
def test_explicit_normal_init_and_text_bases_draw_normal_prompts(
    make_base, config, std
):
    (prompt,) = mxft.apply_prompts(make_base(), config, key=jr.PRNGKey(0)).prompts

    assert prompt.dtype == jnp.float32
    assert_normal(prompt, std)
    # A normal draw of this size exceeds 2.5 std; a uniform one never does.
    assert float(jnp.max(jnp.abs(prompt))) > 2.5 * std


def test_vpt_xavier_uniform_init_requires_a_patch_projection():
    with pytest.raises(ValueError, match="vpt_xavier_uniform"):
        mxft.apply_prompts(
            TinyTextEncoder(),
            mxft.PromptConfig(num_tokens=2, init="vpt_xavier_uniform"),
            key=jr.PRNGKey(0),
        )


@pytest.mark.parametrize(
    ("config", "num_prompts"),
    [
        (mxft.VPTDeepConfig(num_tokens=2), 1),
        (mxft.VPTDeepConfig(num_tokens=2), 3),
        (mxft.PromptConfig(num_tokens=2), 2),
        (mxft.PTuningV2Config(num_tokens=2, share_across_layers=True), 2),
    ],
    ids=["deep-too-few", "deep-too-many", "shallow", "shared"],
)
def test_prompted_model_rejects_a_prompt_count_that_does_not_fit_its_layers(
    config, num_prompts
):
    base = TinyVisionTransformer(depth=2)
    prompts = tuple(jnp.zeros((2, base.dim)) for _ in range(num_prompts))

    with pytest.raises(ValueError, match="needs one prompt"):
        mxft.PromptedModel(base, prompts, config)


def test_load_delta_rejects_a_deep_prompt_bundle_missing_a_layer_prompt(tmp_path):
    base = TinyVisionTransformer(depth=2)
    prompted = mxft.apply_prompts(
        base, mxft.VPTDeepConfig(num_tokens=2), key=jr.PRNGKey(0)
    )
    bundle = mxft.save_delta(
        prompted, tmp_path / "vpt_deep.eqft", base_model=base, method="prompt"
    )
    stale = dataclasses.replace(
        bundle,
        adapter_config={
            **bundle.adapter_config,
            "prompts": bundle.adapter_config["prompts"][:-1],
        },
    )

    with pytest.raises(ValueError, match="needs one prompt"):
        mxft.load_delta(base, stale)
