"""Feature extraction and head replacement tests."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as mxft
import meristax.vision.models as mxvm
from finetune.fixtures import TinyVisionTransformer, assert_tree_allclose
from meristax.audio.models import AudioSpectrogramTransformer
from meristax.finetune import feature_extraction, pooling
from meristax.language.models import TextTransformerEncoder
from meristax.vision.models import VisionTransformer


class NoKwargFeatureModel(eqx.Module):
    def features(self, x):
        return jnp.stack([x, x + 1.0])


class InferenceOnlyFeatureModel(eqx.Module):
    def features(self, x, *, inference=True):
        return x if inference else x + 1.0


class InferenceOnlyHead(eqx.Module):
    def __call__(self, x, *, inference=True):
        return x if inference else x + 2.0


class ConvFeatureModel(eqx.Module):
    stem: tuple[()] = eqx.field(static=True)
    stages: tuple[()] = eqx.field(static=True)

    def __init__(self):
        self.stem = ()
        self.stages = ()

    def features(self, x):
        return x


class PrefixFreeTokenModel(eqx.Module):
    """ViT-like model whose features are bare patch tokens, like FasterViT."""

    patch_embed: tuple[()] = eqx.field(static=True)
    blocks: tuple[()] = eqx.field(static=True)

    def __init__(self):
        self.patch_embed = ()
        self.blocks = ()

    def features(self, x):
        return x


class PrefixFreeEmbeddingModel(eqx.Module):
    """Token-embedding model without prefix tokens, for prompt-layout tests."""

    token_embed: eqx.nn.Embedding
    blocks: tuple[()] = eqx.field(static=True)

    def __init__(self, *, key):
        self.token_embed = eqx.nn.Embedding(10, 4, key=key)
        self.blocks = ()


class MeanPatchPolicyModel(eqx.Module):
    """Array-feature model with CLS and register prefix tokens and a mean-patch policy."""

    cls_token: jnp.ndarray
    reg_tokens: jnp.ndarray
    pool_policy: str = eqx.field(static=True)

    def __init__(self):
        self.cls_token = jnp.full((1, 4), 100.0)
        self.reg_tokens = jnp.full((2, 4), -100.0)
        self.pool_policy = "mean_patch"

    def features(self, x):
        return jnp.concatenate([self.cls_token, self.reg_tokens, x], axis=0)


def _tiny_vit(**kwargs):
    cfg = {
        "img_size": 16,
        "in_channels": 3,
        "dim": 8,
        "patch_size": 8,
        "num_heads": 2,
        "depths": [1],
        "num_classes": 0,
    }
    cfg.update(kwargs)
    return VisionTransformer(**cfg)


def _tiny_ast(**kwargs):
    cfg = {
        "input_fdim": 16,
        "input_tdim": 16,
        "dim": 8,
        "patch_size": 8,
        "fstride": 8,
        "tstride": 8,
        "num_heads": 2,
        "depths": [1],
        "num_classes": 0,
    }
    cfg.update(kwargs)
    return AudioSpectrogramTransformer(**cfg)


class IntermediateTokenModel(eqx.Module):
    cls_token: jnp.ndarray
    norm: eqx.nn.LayerNorm
    num_prefix_tokens: int = eqx.field(static=True)

    def __init__(self):
        self.cls_token = jnp.zeros((1, 4), dtype=jnp.float32)
        self.norm = eqx.nn.LayerNorm(4)
        self.num_prefix_tokens = 1

    def intermediate_features(
        self,
        x,
        *,
        key=None,
        inference: bool | None = True,
        n_last_blocks: int | None = None,
        **kwargs,
    ):
        del key, inference, kwargs
        outputs = (
            jnp.concatenate([self.cls_token, x], axis=0),
            jnp.concatenate([self.cls_token + 1.0, x + 1.0], axis=0),
        )
        return outputs if n_last_blocks is None else outputs[-n_last_blocks:]


def test_replace_head_preserves_backbone(tiny_vision_transformer):
    key = jr.PRNGKey(0)
    new_head = mxft.LinearHead(4, 5, key=key)

    replaced = mxft.replace_head(tiny_vision_transformer, new_head)

    assert_tree_allclose(replaced.head, new_head)
    assert replaced.head(jnp.ones((4,))).shape == (5,)
    assert_tree_allclose(replaced.patch_embed, tiny_vision_transformer.patch_embed)
    assert_tree_allclose(replaced.blocks, tiny_vision_transformer.blocks)


def test_replace_head_validates_input_features(tiny_vision_transformer):
    with pytest.raises(ValueError, match="input-feature mismatch"):
        mxft.replace_head(
            tiny_vision_transformer,
            mxft.LinearHead(5, 3, key=jr.PRNGKey(0)),
        )


class _ConvHeadModel(eqx.Module):
    head: eqx.nn.Conv2d


@pytest.mark.parametrize(
    ("in_channels", "sample", "match"),
    (
        (5, None, "input-feature mismatch"),
        (4, jnp.ones((5, 2, 2)), "sample feature dimension mismatch"),
    ),
)
def test_replace_head_checks_conv_channels(in_channels, sample, match):
    model = _ConvHeadModel(eqx.nn.Conv2d(4, 3, 1, key=jr.PRNGKey(0)))
    head = eqx.nn.Conv2d(in_channels, 6, 1, key=jr.PRNGKey(1))

    with pytest.raises(ValueError, match=match):
        mxft.replace_head(model, head, sample_features=sample)


def test_replace_head_accepts_channels_first_samples_for_conv_heads():
    model = _ConvHeadModel(eqx.nn.Conv2d(4, 3, 1, key=jr.PRNGKey(0)))
    head = eqx.nn.Conv2d(4, 6, 1, key=jr.PRNGKey(1))

    replaced = mxft.replace_head(model, head, sample_features=jnp.ones((4, 2, 2)))

    assert jnp.array_equal(replaced.head.weight, head.weight)


def test_optional_dispatch_preserves_supported_inference_argument():
    x = jnp.ones((2, 3))

    features = mxft.extract_features(
        InferenceOnlyFeatureModel(),
        x,
        pool="none",
        key=jr.PRNGKey(0),
        inference=False,
    )
    probe = mxft.LinearProbe(
        InferenceOnlyFeatureModel(),
        InferenceOnlyHead(),
        pool="none",
    )

    assert jnp.array_equal(features, x + 1.0)
    assert jnp.array_equal(
        probe(x, key=jr.PRNGKey(0), inference=False),
        x + 3.0,
    )


@pytest.fixture(
    scope="module",
    params=[
        # Four registers, so a readout that skipped only CLS and one register
        # would fail.
        pytest.param(
            (lambda key: _tiny_vit(reg_tokens=4, key=key), (3, 16, 16), 5),
            id="vit-4-reg",
        ),
        pytest.param(
            (lambda key: _tiny_ast(key=key), (16, 16), 2),
            id="ast",
        ),
    ],
)
def real_token_model(request):
    """A model, its input, and the CLS, distillation and register tokens before
    its patch tokens (ViT [cls, reg*n, patches], AST [cls, dist, patches])."""
    build, input_shape, prefix = request.param
    return build(jr.PRNGKey(10)), jr.normal(jr.PRNGKey(11), input_shape), prefix


def test_extract_features_real_token_models_use_normalized_readouts(
    real_token_model,
):
    model, x, prefix = real_token_model
    key = jr.PRNGKey(10)

    raw = model.features(x, key=key, inference=True)
    normalized = jax.vmap(model.norm)(raw)
    patch_mean = jnp.mean(normalized[prefix:], axis=0)
    cls = mxft.extract_features(model, x, pool="cls", key=key, inference=True)
    mean_patch = mxft.extract_features(
        model, x, pool="mean_patch", key=key, inference=True
    )
    cls_patch_mean = mxft.extract_features(
        model, x, pool="cls_patch_mean", key=key, inference=True
    )
    unpooled = mxft.extract_features(model, x, pool="none", key=key, inference=True)

    assert jnp.allclose(cls, normalized[0])
    assert jnp.allclose(mean_patch, patch_mean)
    assert jnp.allclose(
        cls_patch_mean, jnp.concatenate([normalized[0], patch_mean], axis=0)
    )
    assert jnp.array_equal(unpooled, raw)


def test_extract_features_pool_modules_read_normalized_token_sequence(
    real_token_model,
):
    model, x, prefix = real_token_model
    key = jr.PRNGKey(12)

    # A module (or a name without an x_norm entry) sees the whole final-norm
    # sequence, like the named readouts.
    tokens = jax.vmap(model.norm)(model.features(x, key=key, inference=True))
    mean_patch = mxft.extract_features(
        model, x, pool=mxft.MeanPatchPool(num_prefix_tokens=prefix), key=key
    )
    second = mxft.extract_features(model, x, pool=mxft.CLSPool(1), key=key)
    last = mxft.extract_features(model, x, pool="last_token", key=key)

    assert jnp.allclose(mean_patch, jnp.mean(tokens[prefix:], axis=0), atol=1e-6)
    assert jnp.allclose(second, tokens[1], atol=1e-6)
    assert jnp.allclose(last, tokens[-1], atol=1e-6)


@pytest.mark.parametrize("pool", ["mean_patch", "cls_patch_mean"])
def test_extract_features_named_patch_pools_exclude_register_tokens(pool):
    model = TinyVisionTransformer(num_reg_tokens=2, key=jr.PRNGKey(0))
    x = jr.normal(jr.PRNGKey(1), (2, 3))
    head = mxft.LinearHead(8 if pool == "cls_patch_mean" else 4, 3, key=jr.PRNGKey(2))

    pooled = mxft.extract_features(model, x, pool=pool)
    probed = mxft.LinearProbe(model, head, pool=pool)(x)

    # Token layout is [cls, reg, reg, patch, patch].
    features = model.features(x)
    patch_mean = jnp.mean(features[3:], axis=0)
    expected = (
        jnp.concatenate([features[0], patch_mean], axis=0)
        if pool == "cls_patch_mean"
        else patch_mean
    )
    assert jnp.allclose(pooled, expected)
    assert jnp.allclose(probed, head(expected))
    assert not jnp.allclose(pooled[-4:], jnp.mean(features[1:], axis=0))


@pytest.mark.parametrize("exclude_prompt_tokens", [True, False])
@pytest.mark.parametrize(
    ("prepend_to", "cls_index", "prompt_slice"),
    [("after_cls", 0, slice(1, 4)), ("before_all", 3, slice(0, 3))],
)
def test_extract_features_named_pools_follow_prompt_layout_on_normalized_tokens(
    prepend_to, cls_index, prompt_slice, exclude_prompt_tokens
):
    key = jr.PRNGKey(20)
    base = _tiny_vit(reg_tokens=4, key=key)
    prompted = mxft.apply_prompts(
        base,
        mxft.PromptConfig(
            num_tokens=3,
            prepend_to=prepend_to,
            exclude_prompt_tokens_from_pool=exclude_prompt_tokens,
        ),
        key=jr.PRNGKey(21),
    )
    x = jr.normal(jr.PRNGKey(22), (3, 16, 16))

    # Probes read the base ViT's final-norm output, as for an unprompted ViT
    # (DINOv2 linear evaluation) and as VPT's classifier does. 1 CLS + 3 prompts
    # + 4 registers precede the 4 patch tokens.
    tokens = jax.vmap(base.norm)(prompted.features(x, key=key))
    pooled_tokens = tokens[8:]
    if not exclude_prompt_tokens:
        pooled_tokens = jnp.concatenate([tokens[prompt_slice], pooled_tokens])
    patch_mean = jnp.mean(pooled_tokens, axis=0)
    expected = {
        "cls": tokens[cls_index],
        "mean_patch": patch_mean,
        "cls_patch_mean": jnp.concatenate([tokens[cls_index], patch_mean], axis=0),
    }
    for pool, expected_pool in expected.items():
        pooled = mxft.extract_features(prompted, x, pool=pool, key=key)
        from_spec = mxft.extract_features(
            prompted,
            x,
            pool=pool,
            feature_spec=mxft.FeatureSpec(
                "forward_features",
                "BNC",
                "all",
                pool,
                exclude_prompt_tokens=exclude_prompt_tokens,
            ),
            key=key,
        )
        assert jnp.allclose(pooled, expected_pool, atol=1e-6), pool
        assert jnp.allclose(pooled, from_spec, atol=1e-6), pool


@pytest.mark.parametrize("exclude_prompt_tokens", [True, False])
def test_extract_features_mean_patch_keeps_first_token_of_prefix_free_prompted_model(
    exclude_prompt_tokens,
):
    prompted = mxft.apply_prompts(
        PrefixFreeEmbeddingModel(key=jr.PRNGKey(0)),
        mxft.PromptConfig(
            num_tokens=3,
            prepend_to="after_cls",
            exclude_prompt_tokens_from_pool=exclude_prompt_tokens,
        ),
        key=jr.PRNGKey(1),
    )
    ids = jnp.array([1, 2, 3, 4])

    pooled = mxft.extract_features(prompted, ids, pool="mean_patch")
    from_spec = mxft.extract_features(
        prompted,
        ids,
        pool="mean_patch",
        feature_spec=mxft.FeatureSpec(
            "features",
            "BNC",
            "all",
            "mean_patch",
            exclude_prompt_tokens=exclude_prompt_tokens,
        ),
    )

    # With no prefix token, after_cls prompts follow the first input token:
    # [t0, p0, p1, p2, t1, t2, t3].
    features = prompted.features(ids)
    inputs = prompted.base.token_embed.weight[ids]
    assert jnp.allclose(features[jnp.array([0, 4, 5, 6])], inputs)
    pooled_tokens = inputs if exclude_prompt_tokens else features
    expected = jnp.mean(pooled_tokens, axis=0)
    assert jnp.allclose(pooled, expected, atol=1e-6)
    assert jnp.allclose(from_spec, expected, atol=1e-6)


def test_extract_features_auto_pool_mean_patch_policy_skips_prefix_tokens():
    x = jnp.arange(12.0, dtype=jnp.float32).reshape(3, 4)

    pooled = mxft.extract_features(MeanPatchPolicyModel(), x, pool="auto")

    # Token layout is [cls, reg, reg, patch, patch, patch]; only patches count.
    assert jnp.allclose(pooled, jnp.array([4.0, 5.0, 6.0, 7.0]))


def test_extract_features_named_patch_pools_without_prefix_tokens():
    model = PrefixFreeTokenModel()
    x = jr.normal(jr.PRNGKey(0), (3, 4))

    mean_patch = mxft.extract_features(model, x, pool="mean_patch")

    assert jnp.allclose(mean_patch, jnp.mean(x, axis=0))
    with pytest.raises(ValueError, match="CLS prefix token"):
        mxft.extract_features(model, x, pool="cls_patch_mean")


def _tiny_vit5(**kwargs):
    return mxvm.vit5_small(
        img_size=16,
        patch_size=8,
        dim=8,
        num_heads=2,
        depths=[1],
        num_classes=0,
        **kwargs,
    )


@pytest.fixture(
    scope="module",
    params=[
        # models_vit5.py (wangf3014/ViT-5 at b7b0796), lines 225-227:
        # [cls, 4 patches, 4 registers]; its head reads the class token (line 233).
        pytest.param(
            (lambda key: _tiny_vit5(key=key), 0, slice(1, -4), "cls"), id="vit5"
        ),
        # [reg, reg, 4 patches]; timm pools class-token-free ViTs with 'avg'.
        pytest.param(
            (
                lambda key: _tiny_vit(
                    class_token=False, global_pos_embed_cls=False, reg_tokens=2, key=key
                ),
                None,
                slice(2, None),
                "mean_patch",
            ),
            id="no-cls-2-reg",
        ),
        # timm's global_pool='' keeps every token for the head; a pooled
        # feature is one vector, the patch mean without a class token.
        pytest.param(
            (
                lambda key: _tiny_vit(
                    class_token=False,
                    global_pos_embed_cls=False,
                    reg_tokens=2,
                    global_pool="",
                    key=key,
                ),
                None,
                slice(2, None),
                "mean_patch",
            ),
            id="no-cls-2-reg-unpooled",
        ),
    ],
)
def token_layout_vit(request):
    """A ViT, its CLS index (None without one), patch slice, and 'auto' readout."""
    build, cls_index, patches, auto = request.param
    return build(jr.PRNGKey(30)), cls_index, patches, auto


def _expected_readouts(tokens, cls_index, patches):
    patch_mean = jnp.mean(tokens[patches], axis=0)
    expected = {"mean_patch": patch_mean}
    if cls_index is not None:
        expected["cls"] = tokens[cls_index]
        expected["cls_patch_mean"] = jnp.concatenate([tokens[cls_index], patch_mean])
    return expected


def test_extract_features_named_pools_follow_vit_token_layout(token_layout_vit):
    model, cls_index, patches, auto = token_layout_vit
    x = jr.normal(jr.PRNGKey(31), (3, 16, 16))

    raw = model.features(x, inference=True)
    expected = _expected_readouts(jax.vmap(model.norm)(raw), cls_index, patches)
    expected_raw = _expected_readouts(raw, cls_index, patches)

    for pool, value in expected.items():
        pooled = mxft.extract_features(model, x, pool=pool)
        from_spec = mxft.extract_features(
            model,
            x,
            pool=pool,
            feature_spec=mxft.FeatureSpec("features", "BNC", "all", pool),
        )
        assert jnp.allclose(pooled, value, atol=1e-6), pool
        assert jnp.allclose(from_spec, expected_raw[pool], atol=1e-6), pool
    assert jnp.allclose(mxft.extract_features(model, x), expected[auto], atol=1e-6)
    selected = mxft.extract_features(
        model,
        x,
        pool=None,
        feature_spec=mxft.FeatureSpec("features", "BNC", "patches", None),
    )
    assert jnp.array_equal(selected, raw[patches])

    if cls_index is None:
        for pool in ("cls", "cls_patch_mean"):
            with pytest.raises(ValueError, match="CLS prefix token"):
                mxft.extract_features(model, x, pool=pool)
            with pytest.raises(ValueError, match="CLS prefix token"):
                mxft.extract_features(
                    model,
                    x,
                    pool=pool,
                    feature_spec=mxft.FeatureSpec("features", "BNC", "all", pool),
                )
        with pytest.raises(ValueError, match="CLS prefix token"):
            mxft.extract_features(
                model,
                x,
                pool=None,
                feature_spec=mxft.FeatureSpec("features", "BNC", "cls", None),
            )


@pytest.mark.parametrize("prepend_to", ["after_cls", "before_all"])
def test_extract_features_prompted_vit_keeps_base_token_layout(
    token_layout_vit, prepend_to
):
    base, cls_index, patches, auto = token_layout_vit
    prompted = mxft.apply_prompts(
        base,
        mxft.PromptConfig(num_tokens=3, prepend_to=prepend_to),
        key=jr.PRNGKey(32),
    )
    x = jr.normal(jr.PRNGKey(33), (3, 16, 16))

    # Prompts go after the first token or before every token.
    tokens = jax.vmap(base.norm)(prompted.features(x, key=jr.PRNGKey(34)))
    prompts = slice(1, 4) if prepend_to == "after_cls" else slice(0, 3)
    base_tokens = jnp.delete(tokens, jnp.arange(prompts.start, prompts.stop), axis=0)
    expected = _expected_readouts(base_tokens, cls_index, patches)

    for pool, value in expected.items():
        pooled = mxft.extract_features(prompted, x, pool=pool, key=jr.PRNGKey(34))
        assert jnp.allclose(pooled, value, atol=1e-6), pool
    pooled = mxft.extract_features(prompted, x, key=jr.PRNGKey(34))
    assert jnp.allclose(pooled, expected[auto], atol=1e-6)
    if cls_index is None:
        with pytest.raises(ValueError, match="CLS prefix token"):
            mxft.extract_features(prompted, x, pool="cls", key=jr.PRNGKey(34))


class _TokenEchoHead(eqx.Module):
    def __call__(self, tokens, *, mask=None, key=None, inference=None):
        del mask, key, inference
        return tokens


def test_attention_pooling_probe_reads_vit5_patches_between_cls_and_registers():
    model = _tiny_vit5(key=jr.PRNGKey(35))
    x = jr.normal(jr.PRNGKey(36), (3, 16, 16))
    probe = mxft.AttentionPoolingProbe(
        model, _TokenEchoHead(), n_last_blocks=1, prepend_cls_token=True
    )

    tokens = jax.vmap(model.norm)(model.features(x, inference=True))

    assert jnp.allclose(probe(x), tokens[:-4], atol=1e-6)


def test_vit5_pools_read_the_model_token_order_on_tokens_and_dicts():
    model = _tiny_vit5(key=jr.PRNGKey(38))
    x = jr.normal(jr.PRNGKey(39), (3, 16, 16))
    tokens = jax.vmap(model.norm)(model.features(x, inference=True))
    # models_vit5.py:225-227 (b7b0796): [cls, patches, 4 registers].
    patches = jnp.mean(tokens[1:-4], axis=0)
    counts = {
        "num_prefix_tokens": model.num_prefix_tokens,
        "num_suffix_tokens": model.num_suffix_tokens,
    }
    expected = (
        (mxft.MeanPatchPool(**counts), patches),
        (mxft.CLSPatchMeanPool(**counts), jnp.concatenate([tokens[0], patches])),
        (pooling.LastTokenPool(), tokens[-1]),
    )

    # Without the model, pool_features reads the order from the dict's
    # declared suffix tokens.
    outputs = model.forward_features(x, inference=True)

    for pool, value in expected:
        assert jnp.allclose(pool(tokens), value, atol=1e-6), pool
        pooled = mxft.extract_features(model, x, pool=pool)
        assert jnp.allclose(pooled, value, atol=1e-6), pool
        assert jnp.allclose(mxft.pool_features(outputs, pool), value, atol=1e-6)
    last = mxft.extract_features(model, x, pool="last_token")
    assert jnp.allclose(last, tokens[-1], atol=1e-6)
    last = mxft.pool_features(outputs, "last_token")
    assert jnp.allclose(last, tokens[-1], atol=1e-6)


def test_vit5_pool_module_without_the_registers_is_rejected_on_both_entry_points():
    model = _tiny_vit5(key=jr.PRNGKey(38))
    x = jr.normal(jr.PRNGKey(39), (3, 16, 16))
    # Counting none of the 4 trailing registers would average them as patches.
    pool = mxft.MeanPatchPool(num_prefix_tokens=1)

    with pytest.raises(ValueError, match="0 tokens after the patches.*4"):
        mxft.extract_features(model, x, pool=pool)
    with pytest.raises(ValueError, match="0 tokens after the patches.*4"):
        mxft.pool_features(model.forward_features(x, inference=True), pool)


def test_attention_pooling_probe_rejects_prepending_a_missing_class_token():
    # A text tower declares no class token: its first token is a word.
    model = TextTransformerEncoder(8, 2.0, 1, 2, 20, key=jr.PRNGKey(37))
    probe = mxft.AttentionPoolingProbe(
        model, _TokenEchoHead(), n_last_blocks=1, prepend_cls_token=True
    )

    with pytest.raises(ValueError, match="requires class tokens"):
        probe(jnp.arange(3), jnp.zeros(3))


@pytest.mark.parametrize("prepend_cls_token", [False, True])
@pytest.mark.parametrize("exclude_prompt_tokens", [True, False])
@pytest.mark.parametrize(
    ("base_name", "prepend_to", "num_tokens"),
    [
        ("vit", "after_cls", 3),
        ("vit", "before_all", 3),
        ("ast", "after_cls", 3),
        ("ast", "after_cls", 0),
    ],
)
def test_attention_pooling_probe_reads_prompted_tokens_by_layout(
    base_name, prepend_to, num_tokens, exclude_prompt_tokens, prepend_cls_token
):
    if base_name == "vit":
        base = _tiny_vit(reg_tokens=4, key=jr.PRNGKey(38))
        x = jr.normal(jr.PRNGKey(39), (3, 16, 16))
        num_prefix = 5  # CLS and four registers
    else:
        base = _tiny_ast(key=jr.PRNGKey(38))
        x = jr.normal(jr.PRNGKey(39), (16, 16))
        num_prefix = 2  # CLS and distillation token
    prompted = mxft.apply_prompts(
        base,
        mxft.PromptConfig(
            num_tokens=num_tokens,
            prepend_to=prepend_to,
            exclude_prompt_tokens_from_pool=exclude_prompt_tokens,
        ),
        key=jr.PRNGKey(40),
    )
    probe = mxft.AttentionPoolingProbe(
        prompted, _TokenEchoHead(), prepend_cls_token=prepend_cls_token
    )

    # The probe reads what the base's x_norm entries hold: the normalized CLS
    # and patch tokens, plus the prompts when they are pooled.
    tokens = jax.vmap(base.norm)(prompted.features(x))
    first_prompt = 1 if prepend_to == "after_cls" else 0
    prompt_rows = jnp.arange(first_prompt, first_prompt + num_tokens)
    base_tokens = jnp.delete(tokens, prompt_rows, axis=0)
    expected = base_tokens[num_prefix:]
    if not exclude_prompt_tokens:
        expected = jnp.concatenate([tokens[prompt_rows], expected])
    if prepend_cls_token:
        expected = jnp.concatenate([base_tokens[:1], expected])

    assert jnp.allclose(probe(x), expected, atol=1e-6)


def test_make_attention_pool_probe_accepts_a_prompted_backbone():
    prompted = mxft.apply_prompts(
        _tiny_vit(num_classes=3, key=jr.PRNGKey(41)),
        mxft.PromptConfig(num_tokens=2),
        key=jr.PRNGKey(42),
    )
    probe = mxft.make_attention_pool_probe(
        prompted,
        in_features=8,
        out_features=2,
        key=jr.PRNGKey(43),
        embed_dim=8,
        num_heads=2,
        prepend_cls_token=True,
    )

    assert probe(jr.normal(jr.PRNGKey(44), (3, 16, 16))).shape == (2,)


@pytest.mark.parametrize("exclude_prompt_tokens", [True, False])
@pytest.mark.parametrize("depth", ["shallow", "deep"])
@pytest.mark.parametrize("base_name", ["vit", "ast"])
def test_attention_pooling_probe_reads_prompted_intermediate_layers_by_layout(
    base_name, depth, exclude_prompt_tokens
):
    if base_name == "vit":
        base = _tiny_vit(depths=[2], reg_tokens=4, key=jr.PRNGKey(50))
        x = jr.normal(jr.PRNGKey(51), (3, 16, 16))
        embedded = base.prepare_tokens(x, key=None, inference=True)[0]
        num_prefix = 5  # CLS and four registers
    else:
        base = _tiny_ast(depths=[2], key=jr.PRNGKey(50))
        x = jr.normal(jr.PRNGKey(51), (16, 16))
        embedded = base.embed_tokens(x, inference=True)
        num_prefix = 2  # CLS and distillation token
    prompted = mxft.apply_prompts(
        base,
        mxft.PromptConfig(
            num_tokens=3,
            depth=depth,
            exclude_prompt_tokens_from_pool=exclude_prompt_tokens,
        ),
        key=jr.PRNGKey(52),
    )
    probe = mxft.AttentionPoolingProbe(
        prompted, _TokenEchoHead(), n_last_blocks=2, prepend_cls_token=True
    )

    # VPT (KMnP/vpt src/models/vit_prompt/vit.py:75-87, 109-129 at 4410440)
    # inserts prompts after the CLS token and, when deep, replaces those rows
    # before every later layer. Each layer output is then read like the final
    # features: final norm, CLS, and patches without prefix or prompt rows.
    first, second = base.blocks[0].blocks
    p0, p1 = prompted.prompts * 2 if depth == "shallow" else prompted.prompts
    layer0 = first(jnp.concatenate([embedded[:1], p0, embedded[1:]]), inference=True)
    if depth == "deep":
        layer1 = second(jnp.concatenate([layer0[:1], p1, layer0[4:]]), inference=True)
    else:
        layer1 = second(layer0, inference=True)
    cls_tokens, patch_tokens = [], []
    for layer in (layer0, layer1):
        tokens = jax.vmap(base.norm)(layer)
        base_tokens = jnp.delete(tokens, jnp.arange(1, 4), axis=0)
        cls_tokens.append(base_tokens[0])
        patches = base_tokens[num_prefix:]
        if not exclude_prompt_tokens:
            patches = jnp.concatenate([tokens[1:4], patches])
        patch_tokens.append(patches)
    expected = jnp.concatenate(
        [
            jnp.concatenate(cls_tokens)[None],
            jnp.concatenate(patch_tokens, axis=-1),
        ]
    )

    assert jnp.allclose(probe(x), expected, atol=1e-5)


@pytest.mark.parametrize("apply_norm", [False, True])
@pytest.mark.parametrize("base_name", ["vit", "ast"])
def test_prompted_intermediate_features_endpoint_applies_the_base_norm_on_request(
    base_name, apply_norm
):
    if base_name == "vit":
        base = _tiny_vit(depths=[2], key=jr.PRNGKey(60))
        x = jr.normal(jr.PRNGKey(61), (3, 16, 16))
    else:
        base = _tiny_ast(depths=[2], key=jr.PRNGKey(60))
        x = jr.normal(jr.PRNGKey(61), (16, 16))
    prompted = mxft.apply_prompts(
        base, mxft.PromptConfig(num_tokens=3), key=jr.PRNGKey(62)
    )
    spec = mxft.FeatureSpec(
        "intermediate_features",
        "BNC",
        "all",
        None,
        layer_aggregation={"method": "separate"},
        endpoint_options={"n_last_blocks": 1, "apply_norm": apply_norm},
    )

    (last,) = mxft.extract_features(prompted, x, feature_spec=spec)

    # The last layer's output is the prompted sequence ``features()`` returns
    # before the final norm; apply_norm=True maps the base's norm over it, as
    # ViT's intermediate_features(apply_norm=True) does.
    raw = prompted.features(x)
    expected = jax.vmap(base.norm)(raw) if apply_norm else raw
    assert jnp.allclose(last, expected, atol=1e-6)


def test_prompted_vit_intermediate_features_reject_a_chunk_that_changes_tokens():
    # Each layer's output is read as the next layer's input, which a chunk's
    # positional embedding would change in between.
    base = _tiny_vit(depths=[2], key=jr.PRNGKey(63))
    base = eqx.tree_at(
        lambda model: model.blocks[0].posemb,
        base,
        eqx.nn.Lambda(lambda tokens: tokens + 1.0),
    )
    prompted = mxft.apply_prompts(
        base, mxft.PromptConfig(num_tokens=3), key=jr.PRNGKey(64)
    )
    x = jr.normal(jr.PRNGKey(65), (3, 16, 16))

    with pytest.raises(ValueError, match="positional embedding or downsampler"):
        prompted.intermediate_features(x, n_last_blocks=1)


def test_extract_features_auto_pool_audio_uses_native_token_readout(
    tiny_ast_like_encoder,
):
    x = jnp.ones((2, 6))

    auto = mxft.extract_features(tiny_ast_like_encoder, x, pool="auto")
    features = tiny_ast_like_encoder.features(x)

    assert jnp.allclose(auto, 0.5 * (features[0] + features[1]))


@pytest.mark.parametrize("global_pool", ["avg", "avgmax", "max", "cls_patch_mean"])
def test_extract_features_real_ast_auto_excludes_prefix_tokens(global_pool):
    key = jr.PRNGKey(12)
    model = _tiny_ast(global_pool=global_pool, key=key)
    x = jr.normal(jr.PRNGKey(13), (16, 16))
    native = model.forward_features(x, key=key, inference=True)
    patches = native["x_norm_patchtokens"]

    pooled = mxft.extract_features(model, x, pool="auto", key=key, inference=True)

    if global_pool == "avg":
        expected = jnp.mean(patches, axis=0)
    elif global_pool == "avgmax":
        expected = 0.5 * (jnp.mean(patches, axis=0) + jnp.max(patches, axis=0))
    elif global_pool == "max":
        expected = jnp.max(patches, axis=0)
    else:
        expected = jnp.concatenate(
            [native["x_norm_cls_token"], jnp.mean(patches, axis=0)], axis=0
        )

    assert jnp.allclose(pooled, expected)


def test_extract_features_real_ast_auto_uses_normalized_cls_dist_readout():
    key = jr.PRNGKey(14)
    model = _tiny_ast(global_pool="token", key=key)
    x = jr.normal(jr.PRNGKey(15), (16, 16))
    native = model.forward_features(x, key=key, inference=True)
    raw = model.features(x, key=key, inference=True)

    pooled = mxft.extract_features(model, x, pool="auto", key=key, inference=True)
    unpooled = mxft.extract_features(model, x, pool=None, key=key, inference=True)

    expected = 0.5 * (native["x_norm_cls_token"] + native["x_norm_dist_token"])
    assert jnp.allclose(pooled, expected)
    assert jnp.array_equal(unpooled, raw)


def test_extract_features_auto_pool_text_uses_mean_token(tiny_text_encoder):
    token_ids = jnp.asarray([0, 1, 2])

    auto = mxft.extract_features(tiny_text_encoder, token_ids, pool="auto")
    mean_token = mxft.extract_features(tiny_text_encoder, token_ids, pool="mean_token")

    assert jnp.allclose(auto, mean_token)


@pytest.mark.parametrize(
    ("ids", "changed_ids", "padding_mask", "mask_as_keyword"),
    [
        (
            jnp.array([1, 2, 3, 4, 5]),
            jnp.array([1, 2, 3, 17, 18]),
            jnp.array([0, 0, 0, 1, 1]),
            False,
        ),
        (
            jnp.array([4, 5, 1, 2, 3]),
            jnp.array([17, 18, 1, 2, 3]),
            jnp.array([1, 1, 0, 0, 0]),
            True,
        ),
    ],
)
def test_extract_features_real_text_masks_padding(
    ids, changed_ids, padding_mask, mask_as_keyword
):
    key = jr.PRNGKey(16)
    model = TextTransformerEncoder(
        dim=8,
        mlp_ratio=2.0,
        depth=1,
        num_heads=2,
        vocab_size=32,
        key=key,
    )

    if mask_as_keyword:
        pooled = mxft.extract_features(
            model,
            ids,
            padding_mask=padding_mask,
            pool="auto",
            key=key,
            inference=True,
        )
        changed = mxft.extract_features(
            model,
            changed_ids,
            padding_mask=padding_mask,
            pool="auto",
            key=key,
            inference=True,
        )
    else:
        pooled = mxft.extract_features(
            model, ids, padding_mask, pool="auto", key=key, inference=True
        )
        changed = mxft.extract_features(
            model, changed_ids, padding_mask, pool="auto", key=key, inference=True
        )
    features = model.features(ids, padding_mask, key=key, inference=True)
    expected = jnp.mean(features[padding_mask == 0], axis=0)

    assert jnp.allclose(pooled, expected, rtol=1e-6, atol=1e-6)
    assert jnp.allclose(changed, pooled, rtol=1e-6, atol=1e-6)


def test_extract_features_auto_pool_conv_features_uses_global_average():
    x = jnp.arange(12.0, dtype=jnp.float32).reshape(3, 2, 2)

    pooled = mxft.extract_features(ConvFeatureModel(), x, pool="auto")

    assert jnp.array_equal(pooled, jnp.mean(x, axis=(1, 2)))


def test_extract_features_drops_optional_key_for_plain_features():
    features = mxft.extract_features(
        NoKwargFeatureModel(),
        jnp.ones((4,)),
        pool="cls",
        key=jr.PRNGKey(0),
    )

    assert features.shape == (4,)


def test_linear_probe_trainable_only_head(tiny_vision_transformer):
    key = jr.PRNGKey(1)
    probe = mxft.make_linear_probe(
        tiny_vision_transformer,
        in_features=4,
        out_features=3,
        key=key,
        pool="cls",
    )
    plan = mxft.prepare_finetune(
        probe,
        trainable=mxft.TrainableSpec(mode="head"),
    )

    assert isinstance(probe.backbone.head, mxft.IdentityHead)
    assert plan.trainable.head.linear.weight is not None
    assert plan.trainable.backbone.patch_embed.proj.weight is None
    assert plan.trainable.backbone.blocks[0].attn.qkv.weight is None
    assert plan.report.trainable_params == 15


def test_linear_probe_cls_patch_mean_layer_norm_readout_is_trainable(
    tiny_vision_transformer,
):
    key = jr.PRNGKey(2)
    head = mxft.LayerNormReadoutHead(8, mxft.LinearHead(8, 3, key=key))
    probe = mxft.make_linear_probe(
        tiny_vision_transformer,
        in_features=8,
        out_features=3,
        key=key,
        pool="cls_patch_mean",
        head=head,
    )
    plan = mxft.prepare_finetune(
        probe,
        trainable=mxft.TrainableSpec(mode="head"),
    )

    y = probe(jnp.ones((2, 3)))

    assert y.shape == (3,)
    assert plan.trainable.head.norm.weight is not None
    assert plan.trainable.head.norm.bias is not None
    assert plan.trainable.head.head.linear.weight is not None
    assert plan.trainable.backbone.patch_embed.proj.weight is None
    assert plan.report.trainable_params == 43


@pytest.mark.parametrize(
    ("head_features", "message"),
    (((5, 3), "input-feature mismatch"), ((4, 2), "output-feature mismatch")),
)
def test_make_linear_probe_rejects_inspectable_head_dimension_mismatch(
    tiny_vision_transformer,
    head_features,
    message,
):
    head = mxft.LinearHead(*head_features, key=jr.PRNGKey(20))
    with pytest.raises(ValueError, match=message):
        mxft.make_linear_probe(
            tiny_vision_transformer,
            in_features=4,
            out_features=3,
            key=jr.PRNGKey(22),
            pool="cls",
            head=head,
        )


def test_feature_extractor_filter_jit(tiny_vision_transformer):
    extractor = mxft.FeatureExtractor(tiny_vision_transformer, pool="cls")
    x = jnp.ones((2, 3))

    features = eqx.filter_jit(extractor)(x)

    assert features.shape == (4,)


def test_attention_pool_input_from_forward_features():
    features = {
        "x_norm_cls_token": jnp.ones((4,), dtype=jnp.float32),
        "x_norm_patchtokens": jnp.ones((3, 4), dtype=jnp.float32) * 2.0,
    }

    tokens = mxft.make_attention_pool_input_from_forward_features(
        features,
        prepend_cls_token=True,
        l2_normalize_cls=True,
    )

    assert tokens.shape == (4, 4)
    assert jnp.allclose(jnp.linalg.norm(tokens[0]), 1.0)
    assert jnp.allclose(tokens[1:], 2.0)


def test_attention_pool_input_from_intermediates_concatenates_layers():
    patch0 = jnp.ones((2, 4), dtype=jnp.float32)
    patch1 = patch0 * 2.0
    cls0 = jnp.ones((4,), dtype=jnp.float32)
    cls1 = cls0 * 3.0

    tokens = mxft.make_attention_pool_input_from_intermediates(
        ((patch0, cls0), (patch1, cls1)),
        2,
        prepend_cls_token=True,
    )

    assert tokens.shape == (3, 8)
    assert jnp.allclose(tokens[0], jnp.concatenate([cls0, cls1]))
    assert jnp.allclose(tokens[1:], jnp.concatenate([patch0, patch1], axis=-1))


def test_attention_pool_probe_uses_intermediate_features_and_trains_head_only():
    key = jr.PRNGKey(6)
    probe = mxft.make_attention_pool_probe(
        IntermediateTokenModel(),
        in_features=8,
        out_features=3,
        key=key,
        n_last_blocks=2,
        embed_dim=8,
        num_heads=2,
        prepend_cls_token=False,
    )
    x = jnp.ones((2, 4), dtype=jnp.float32)

    y = probe(x, key=jr.PRNGKey(7), inference=True)
    plan = mxft.prepare_finetune(probe, trainable=mxft.TrainableSpec(mode="head"))

    assert y.shape == (3,)
    assert plan.trainable.head.input_proj.weight is not None
    assert plan.trainable.backbone.cls_token is None


class _EchoFeatures(eqx.Module):
    output: object
    keys: list = eqx.field(static=True)

    def features(self, x, *, key=None, inference=None):
        self.keys.append(key)
        return self.output


class _KeyRecordingHead(eqx.Module):
    keys: list = eqx.field(static=True)

    def __call__(self, x, *, key=None, inference=None):
        self.keys.append(key)
        return x


def _distinct_keys(keys):
    data = [tuple(jr.key_data(key).ravel().tolist()) for key in keys]
    return len(set(data)) == len(data)


def test_linear_probe_gives_backbone_and_head_their_own_keys():
    keys = []
    probe = mxft.LinearProbe(
        _EchoFeatures(jnp.ones((2, 3)), keys), _KeyRecordingHead(keys), pool="none"
    )

    probe(jnp.ones((2, 3)), key=jr.PRNGKey(0), inference=False)

    assert len(keys) == 2
    assert _distinct_keys(keys)


@pytest.mark.parametrize("layer_aggregation", (None, {"method": "separate"}))
def test_feature_spec_gives_endpoint_and_pooling_their_own_keys(
    monkeypatch, layer_aggregation
):
    keys = []
    pool = feature_extraction._attention_pool_explicit

    def recording_pool(features, padding_mask, sequence_axis, feature_axis, key):
        keys.append(key)
        return pool(features, padding_mask, sequence_axis, feature_axis, key)

    monkeypatch.setattr(feature_extraction, "_attention_pool_explicit", recording_pool)
    spec = mxft.FeatureSpec(
        endpoint="features",
        output_layout="BNC",
        token_selection="all",
        pooling="attention",
        layer_aggregation=layer_aggregation,
    )
    x = jnp.ones((2, 4, 3))
    features = (x, x) if layer_aggregation else x

    mxft.extract_features(
        _EchoFeatures(features, keys),
        jnp.ones(()),
        feature_spec=spec,
        key=jr.PRNGKey(0),
        inference=False,
    )

    assert len(keys) == (3 if layer_aggregation else 2)
    assert _distinct_keys(keys)


def test_extract_features_gives_backbone_and_attention_pool_their_own_keys(
    monkeypatch,
):
    keys = []

    def recording_pool(dim, *, key):
        keys.append(key)
        return lambda features: jnp.mean(features, axis=0)

    monkeypatch.setattr(pooling, "AttentionPool", recording_pool)

    mxft.extract_features(
        _EchoFeatures(jnp.ones((4, 3)), keys),
        jnp.ones(()),
        pool="attention",
        key=jr.PRNGKey(0),
        inference=False,
    )

    assert len(keys) == 2
    assert _distinct_keys(keys)


def _attention_pooled_features(model, mode, inference):
    key = jr.PRNGKey(0)
    if mode == "linear_probe":
        probe = mxft.LinearProbe(model, mxft.IdentityHead(), pool="attention")
        return probe(jnp.ones(()), key=key, inference=inference)
    if mode == "pool":
        return mxft.extract_features(
            model, jnp.ones(()), pool="attention", key=key, inference=inference
        )
    spec = mxft.FeatureSpec(
        endpoint="features",
        output_layout="BNC",
        token_selection="all",
        pooling="attention",
        layer_aggregation={"method": "separate"} if mode == "separate" else None,
    )
    return mxft.extract_features(
        model, jnp.ones(()), feature_spec=spec, key=key, inference=inference
    )


@pytest.mark.parametrize("mode", ("linear_probe", "pool", "spec", "separate"))
def test_attention_pooling_draws_the_same_query_in_training_and_inference(mode):
    tokens = jr.normal(jr.PRNGKey(3), (2, 4, 3))
    output = (tokens, tokens) if mode == "separate" else tokens
    if mode in ("linear_probe", "pool"):
        output = tokens[0]
    model = _EchoFeatures(output, [])

    training = _attention_pooled_features(model, mode, inference=False)
    evaluation = _attention_pooled_features(model, mode, inference=True)

    assert_tree_allclose(training, evaluation)
    if mode == "separate":
        # Each level draws its own query, as in training.
        assert not jnp.allclose(evaluation[0], evaluation[1])
