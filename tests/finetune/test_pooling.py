"""Fine-tuning pooling tests."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import meristax.finetune as mxft
from support import bf16_logits


def test_pool_cls_shape():
    tokens = jnp.arange(20, dtype=jnp.float32).reshape(5, 4)
    pooled = mxft.CLSPool()(tokens)

    assert pooled.shape == (4,)
    assert jnp.array_equal(pooled, tokens[0])


def test_pool_mean_patch_excludes_cls():
    tokens = jnp.arange(20, dtype=jnp.float32).reshape(5, 4)
    pooled = mxft.MeanPatchPool(num_prefix_tokens=1)(tokens)

    assert pooled.shape == (4,)
    assert jnp.array_equal(pooled, jnp.mean(tokens[1:], axis=0))


def test_pool_cls_patch_mean_shape_and_values():
    tokens = jnp.arange(20, dtype=jnp.float32).reshape(5, 4)
    pooled = mxft.pool_features(tokens, pool="cls_patch_mean")

    expected = jnp.concatenate([tokens[0], jnp.mean(tokens[1:], axis=0)], axis=0)
    assert pooled.shape == (8,)
    assert jnp.array_equal(pooled, expected)


def test_pool_cls_patch_mean_excludes_prefix_tokens():
    tokens = jnp.arange(24, dtype=jnp.float32).reshape(6, 4)
    pooled = mxft.CLSPatchMeanPool(num_prefix_tokens=2)(tokens)

    expected = jnp.concatenate([tokens[0], jnp.mean(tokens[2:], axis=0)], axis=0)
    assert pooled.shape == (8,)
    assert jnp.array_equal(pooled, expected)


def test_patch_pools_skip_tokens_after_the_patches():
    # ViT-5 order: class token, patches, registers (wangf3014/ViT-5 at b7b0796,
    # models_vit5.py:225-227).
    tokens = jnp.arange(28, dtype=jnp.float32).reshape(7, 4)
    patches = jnp.mean(tokens[1:5], axis=0)

    mean = mxft.MeanPatchPool(num_prefix_tokens=1, num_suffix_tokens=2)(tokens)
    cls_mean = mxft.CLSPatchMeanPool(num_prefix_tokens=1, num_suffix_tokens=2)(tokens)

    assert jnp.array_equal(mean, patches)
    assert jnp.array_equal(cls_mean, jnp.concatenate([tokens[0], patches]))


def _vit5_feature_dict() -> dict:
    # A ViT-5 dict: its two registers follow the patches, so they are also its
    # suffix tokens.
    registers = jnp.full((2, 2), 100.0)
    return {
        "x_norm_cls_token": jnp.array([-1.0, -2.0]),
        "x_norm_reg_tokens": registers,
        "x_norm_patchtokens": jnp.arange(8, dtype=jnp.float32).reshape(4, 2),
        "x_norm_suffix_tokens": registers,
    }


@pytest.mark.parametrize(
    ("pool", "with_cls"),
    [
        (mxft.MeanPatchPool(num_prefix_tokens=1, num_suffix_tokens=2), False),
        (mxft.CLSPatchMeanPool(num_prefix_tokens=1, num_suffix_tokens=2), True),
    ],
)
def test_pool_features_reads_a_feature_dict_in_the_suffix_order_it_declares(
    pool, with_cls
):
    # A pool built for ViT-5 expects its registers after the patches, so it must
    # average the dict's patch tokens only, never its registers.
    features = _vit5_feature_dict()
    patches = jnp.array([3.0, 4.0])
    expected = (
        jnp.concatenate([features["x_norm_cls_token"], patches])
        if with_cls
        else patches
    )

    assert jnp.array_equal(mxft.pool_features(features, pool), expected)


@pytest.mark.parametrize(
    ("suffix", "last"),
    [(True, [100.0, 100.0]), (False, [6.0, 7.0])],
    ids=["registers-after-patches", "registers-before-patches"],
)
def test_pool_features_puts_a_dicts_registers_where_it_declares_them(suffix, last):
    # ViT-5's model order is class token, patches, registers (wangf3014/ViT-5
    # at b7b0796, models_vit5.py:225-227); other ViTs put them before the
    # patches. A name pool has no layout of its own, so the dict decides.
    features = _vit5_feature_dict()
    if not suffix:
        del features["x_norm_suffix_tokens"]

    pooled = mxft.pool_features(features, "last_token")

    assert jnp.array_equal(pooled, jnp.array(last))


@pytest.mark.parametrize(
    ("pool", "declared"),
    [
        (mxft.MeanPatchPool(num_prefix_tokens=1, num_suffix_tokens=3), 3),
        (mxft.MeanPatchPool(num_prefix_tokens=3), 0),
    ],
)
def test_pool_features_rejects_a_suffix_count_the_feature_dict_does_not_have(
    pool, declared
):
    with pytest.raises(ValueError, match=f"{declared} tokens after the patches.*2"):
        mxft.pool_features(_vit5_feature_dict(), pool)


def test_pool_mean_token_mask():
    tokens = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    mask = jnp.array([1, 1, 0])
    pooled = mxft.MeanTokenPool()(tokens, mask=mask)

    assert jnp.array_equal(pooled, jnp.mean(tokens[:2], axis=0))


@pytest.mark.parametrize(
    ("mask", "expected_index"),
    [
        (jnp.array([True, True, True, True]), 3),
        (jnp.array([1, 1, 0, 0]), 1),
        (jnp.array([0, 0, 1, 1]), 3),
        (jnp.array([1, 0, 1, 0]), 2),
        (jnp.array([0, 1, 0, 0]), 1),
        (jnp.array([False, False, False, False]), 0),
    ],
)
def test_pool_last_token_mask_layouts(mask, expected_index):
    tokens = jnp.arange(12, dtype=jnp.float32).reshape(4, 3)

    pooled = mxft.LastTokenPool()(tokens, mask=mask)

    assert jnp.array_equal(pooled, tokens[expected_index])


def test_pool_last_token_mask_jit():
    tokens = jnp.arange(12, dtype=jnp.float32).reshape(4, 3)
    mask = jnp.array([0, 1, 0, 1])

    pooled = eqx.filter_jit(mxft.LastTokenPool())(tokens, mask=mask)

    assert jnp.array_equal(pooled, tokens[3])


def test_pool_auto_feature_dict_uses_cls_distillation_mean():
    features = {
        "x_norm_cls_token": jnp.array([1.0, 3.0]),
        "x_norm_dist_token": jnp.array([3.0, 7.0]),
        "x_norm_patchtokens": jnp.array([[20.0, 30.0], [40.0, 50.0]]),
    }

    pooled = mxft.pool_features(features, pool="auto")

    assert jnp.array_equal(pooled, jnp.array([2.0, 5.0]))


def test_pool_attention_policy_uses_key():
    tokens = jnp.arange(20, dtype=jnp.float32).reshape(5, 4)

    pooled = mxft.pool_features(tokens, pool="attention", key=jr.PRNGKey(0))

    assert pooled.shape == (4,)


def test_pool_attention_policy_requires_key():
    tokens = jnp.arange(20, dtype=jnp.float32).reshape(5, 4)

    with pytest.raises(ValueError, match="requires a PRNG key"):
        mxft.pool_features(tokens, pool="attention")


def test_feature_spec_attention_pooling_returns_feature_dtype():
    class Bfloat16Tokens(eqx.Module):
        def features(self, x):
            return jnp.arange(20, dtype=jnp.bfloat16).reshape(1, 5, 4)

    pooled = mxft.extract_features(
        Bfloat16Tokens(),
        jnp.zeros((1,)),
        feature_spec=mxft.FeatureSpec("features", "BTC", "all", "attention"),
        key=jr.PRNGKey(0),
    )

    assert pooled.dtype == jnp.bfloat16


def test_attention_pool_returns_feature_dtype():
    tokens = jnp.arange(20, dtype=jnp.bfloat16).reshape(5, 4)

    pooled = mxft.AttentionPool(4, key=jr.PRNGKey(0))(tokens)

    assert pooled.dtype == jnp.bfloat16


def test_attention_pool_takes_bfloat16_scores_in_float32():
    # Scores 257 and 256 are exact in float32 but both round to 256 in
    # bfloat16; the pooled second channel reads the first token's weight.
    pool = eqx.tree_at(
        lambda p: p.query,
        mxft.AttentionPool(2, key=jr.PRNGKey(0)),
        bf16_logits.TOKENS[0],
    )
    pooled = pool(bf16_logits.TOKENS)

    assert pooled.dtype == jnp.bfloat16
    assert jnp.allclose(
        pooled[1].astype(jnp.float32), 1 / (1 + jnp.exp(-1.0)), atol=1e-2
    )


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_low_precision_pooling_preserves_constant_features_and_gradients(dtype):
    x = jnp.full((257, 2), 50, dtype)
    pooled = mxft.GeMPool()(x)
    assert pooled.dtype == dtype
    np.testing.assert_array_equal(pooled, 50)
    for count in (0, 257):
        mask = jnp.arange(len(x)) < count
        value, gradient = jax.jit(
            jax.value_and_grad(
                lambda features, mask: mxft.MeanTokenPool()(features, mask=mask).sum()
            )
        )(x, mask)
        assert value == (100 if count else 0)
        np.testing.assert_allclose(
            gradient.astype(jnp.float32), 1 / count if count else 0, rtol=0.005
        )
