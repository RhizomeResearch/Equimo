"""Prompt tuning tests."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as mxft
from meristax.vision.models.vit import VisionTransformer
from _jaxpr_utils import assert_prng_free_jaxpr

from fixtures import TinyVisionTransformer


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


@DROPOUT_PROMPT_CONFIGS
def test_prompt_dropout_is_disabled_during_inference(config, tiny_vision_transformer):
    prompted = mxft.apply_prompts(
        tiny_vision_transformer,
        config,
        key=jr.PRNGKey(0),
    )
    x = jnp.ones((2, 3))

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


def test_vpt_real_vit_register_rope_shape():
    model = VisionTransformer(
        img_size=32,
        in_channels=3,
        patch_size=16,
        dim=8,
        num_heads=2,
        depths=[1],
        reg_tokens=4,
        num_classes=3,
        use_global_pos_embed=False,
        use_local_pos_embed=True,
        local_pos_embed_reg=True,
        key=jr.PRNGKey(0),
    )
    prompted = mxft.apply_prompts(
        model,
        mxft.VPTDeepConfig(num_tokens=2),
        key=jr.PRNGKey(1),
    )
    x = jnp.ones((3, 32, 32))

    features = prompted.features(x, key=jr.PRNGKey(2), inference=True)

    assert features.shape == (11, 8)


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
@pytest.mark.parametrize(
    ("input_width", "expected_tokens"),
    [(32, 11), (48, 13)],
    ids=["square", "non-square"],
)
def test_vpt_dynamic_rope_uses_prepared_grid(
    config,
    inference,
    input_width,
    expected_tokens,
):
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


def test_vit_token_transform_receives_dynamic_grid_and_rope():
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
    key = jr.PRNGKey(1)
    key_pos = jr.split(key, len(model.blocks) + 1)[0]
    prepared = model._prepare_tokens(
        x,
        key=key_pos,
        mask=None,
        inference=False,
    )
    observed = []

    def observe(tokens, rotary, index, height, width, key, inference):
        del key, inference
        observed.append((index, height, width, rotary.sequence_length))
        return tokens, rotary

    transformed = model._run_blocks(
        prepared,
        key=key,
        inference=False,
        token_transform=observe,
    )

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
