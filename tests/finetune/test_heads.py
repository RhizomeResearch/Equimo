"""Fine-tuning head tests."""

from __future__ import annotations

import inspect
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import meristax.finetune as mxft
from meristax.finetune.peft._common import apply_last_axis
from meristax.vision.models.vit import VisionTransformer
from support.jaxpr import assert_prng_free_jaxpr


def test_projection_head_signatures_use_feature_vocabulary():
    for head_cls in (mxft.ProjectionHead, mxft.ContrastiveProjectionHead):
        parameters = inspect.signature(head_cls).parameters

        assert "in_features" in parameters
        assert "out_features" in parameters
        assert "out_dim" not in parameters


class KeyInferenceHead(eqx.Module):
    def __call__(self, x, *, key, inference: bool | None = True):
        inference_flag = 0.0 if inference else 1.0
        return jnp.asarray([jnp.sum(x), inference_flag, jr.uniform(key, ())])


def test_multilabel_head_raw_logits():
    key = jr.PRNGKey(0)
    head = mxft.MultiLabelHead(4, 3, key=key)
    x = jnp.ones((4,))

    logits = head(x)

    assert logits.shape == (3,)
    assert jnp.any((logits < 0.0) | (logits > 1.0))


def test_multilabel_head_bias_prior_sets_logit_bias_and_builds_under_eval_shape():
    head = mxft.MultiLabelHead(4, 3, key=jr.PRNGKey(0), bias_prior=0.1)
    shape = eqx.filter_eval_shape(
        lambda: mxft.MultiLabelHead(4, 3, key=jr.PRNGKey(0), bias_prior=0.1)
    )

    # A prior p initializes each bias to logit(p) so sigmoid(bias) starts at p.
    assert jnp.allclose(head.head.linear.bias, math.log(0.1 / 0.9))
    assert shape.head.linear.bias.shape == (3,)


def test_ctc_head_frame_logits():
    key = jr.PRNGKey(1)
    head = mxft.CTCHead(4, 7, key=key)
    x = jnp.ones((5, 4))

    logits = head(x)

    assert logits.shape == (5, 7)
    assert head.blank_id == 0


def test_contrastive_projection_head_normalizes():
    key = jr.PRNGKey(2)
    head = mxft.ContrastiveProjectionHead(
        in_features=4,
        out_features=3,
        key=key,
    )
    x = jnp.ones((4,))

    y = head(x)

    assert y.shape == (3,)
    assert jnp.linalg.norm(y) == pytest.approx(1.0, rel=1e-6)


def test_dense_feature_adapter_projects_last_axis():
    key = jr.PRNGKey(3)
    adapter = mxft.DenseFeatureAdapter(4, 2, key=key, activation="relu")
    x = jnp.ones((3, 5, 4))

    y = adapter(x)

    assert y.shape == (3, 5, 2)


def test_layer_norm_readout_head_shapes():
    key = jr.PRNGKey(4)
    head = mxft.LayerNormReadoutHead(4, mxft.LinearHead(4, 3, key=key))

    y = head(jnp.arange(4, dtype=jnp.float32))
    y_batched = head(jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4))

    assert y.shape == (3,)
    assert y_batched.shape == (2, 3, 3)


def test_layer_norm_readout_head_forwards_key_and_inference():
    head = mxft.LayerNormReadoutHead(4, KeyInferenceHead())

    y = head(
        jnp.arange(4, dtype=jnp.float32),
        key=jr.PRNGKey(5),
        inference=False,
    )

    assert y.shape == (3,)
    assert y[1] == jnp.array(1.0)


@pytest.mark.parametrize("dtype", (jnp.float32, jnp.bfloat16))
def test_attention_pooling_classifier_head_shapes_and_mask(dtype):
    key = jr.PRNGKey(6)
    head = mxft.AttentionPoolingClassifierHead(
        4,
        3,
        key=key,
        embed_dim=8,
        num_heads=2,
    )
    head = jax.tree.map(
        lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf, head
    )
    tokens = jnp.arange(20, dtype=dtype).reshape(5, 4)

    logits = head(tokens, mask=jnp.asarray([1, 1, 0, 1, 0]), inference=True)
    all_masked = head(tokens, mask=jnp.zeros((5,), dtype=bool), inference=True)

    assert logits.shape == (3,)
    assert logits.dtype == all_masked.dtype == dtype
    assert jnp.all(jnp.isfinite(logits))
    assert jnp.all(jnp.isfinite(all_masked))


def test_attention_pooling_classifier_head_init_follows_timm_trunc_normal():
    # timm's trunc_normal_(std=.02) truncates at the absolute bounds -2 and 2
    # (pytorch-image-models v1.0.26 layers/weight_init.py line 54), 100 stds
    # out: the draw is a normal with std 0.02, about 4.6% of it beyond two stds.
    head = mxft.AttentionPoolingClassifierHead(
        256, 64, key=jr.PRNGKey(0), embed_dim=256, num_heads=4
    )

    leaves = [head.query_token, head.input_proj.weight, head.kv.weight]
    leaves.append(head.classifier.weight)
    for leaf in leaves:
        values = np.asarray(leaf, dtype=np.float64).ravel()
        assert abs(values.std() / 0.02 - 1) < 6 / math.sqrt(2 * values.size)
        assert np.abs(values).max() < 2
    weights = np.concatenate([np.ravel(leaf) for leaf in leaves[1:]])
    assert np.mean(np.abs(weights) > 0.04) > 0.03
    for linear in (head.input_proj, head.kv, head.classifier):
        assert not jnp.any(linear.bias)


@pytest.mark.parametrize(
    ("weight_init", "std"),
    [
        # timm init_weights_vit_timm (pytorch-image-models v1.0.26
        # vision_transformer.py lines 1305-1316).
        ("trunc_normal_0.02", 0.02),
        # DINOv2 LinearClassifier: weight.normal_(0, 0.01), bias.zero_()
        # (facebookresearch/dinov2 @ 7764ea0 dinov2/eval/linear.py:195-197).
        ("normal_0.01", 0.01),
    ],
)
def test_linear_head_draws_its_named_weight_init(weight_init, std):
    head = mxft.LinearHead(256, 64, key=jr.PRNGKey(0), weight_init=weight_init)

    # Bounds are six standard errors of the std and mean estimates.
    weight = np.asarray(head.linear.weight, dtype=np.float64).ravel()
    assert abs(weight.std() / std - 1) < 6 / math.sqrt(2 * weight.size)
    assert abs(weight.mean()) < 6 * std / math.sqrt(weight.size)
    assert not jnp.any(head.linear.bias)


def test_linear_head_rejects_an_unknown_weight_init():
    with pytest.raises(ValueError, match="normal_0.01"):
        mxft.LinearHead(4, 3, key=jr.PRNGKey(0), weight_init="normal_0.05")


def test_mlp_head_static_inference_is_prng_free():
    head = mxft.MLPHead(
        in_features=4,
        out_features=3,
        hidden_dim=8,
        num_layers=2,
        dropout=0.5,
        key=jr.PRNGKey(7),
    )
    x = jnp.ones((4,), dtype=jnp.float32)

    assert_prng_free_jaxpr(
        lambda value, key: head(value, key=key, inference=True),
        x,
        jr.PRNGKey(8),
    )


def test_attention_pooling_classifier_head_validates_inputs():
    key = jr.PRNGKey(7)
    with pytest.raises(ValueError, match="divisible"):
        mxft.AttentionPoolingClassifierHead(4, 3, key=key, embed_dim=10, num_heads=3)

    head = mxft.AttentionPoolingClassifierHead(
        4,
        3,
        key=key,
        embed_dim=8,
        num_heads=2,
    )
    with pytest.raises(ValueError, match="tokens shaped"):
        head(jnp.ones((4,)))
    with pytest.raises(ValueError, match="mask must have shape"):
        head(jnp.ones((5, 4)), mask=jnp.ones((4,)))


def test_attention_pooling_classifier_head_requires_dropout_key():
    head = mxft.AttentionPoolingClassifierHead(
        4,
        3,
        key=jr.PRNGKey(8),
        embed_dim=8,
        num_heads=2,
        dropout=0.1,
    )

    with pytest.raises(ValueError, match="dropout"):
        head(jnp.ones((5, 4)), inference=False)


def _lora_on_every_linear(module):
    wrapped = mxft.apply_lora(
        module,
        mxft.LoRAConfig(
            rank=2, dropout=0.5, target=mxft.TargetSpec(predicate=mxft.is_linear)
        ),
        key=jr.PRNGKey(10),
    )
    return jax.tree.map(
        lambda node: (
            eqx.tree_at(
                lambda wrapper: wrapper.lora_B, node, jnp.full_like(node.lora_B, 0.1)
            )
            if isinstance(node, mxft.LoRALinear)
            else node
        ),
        wrapped,
        is_leaf=lambda node: isinstance(node, mxft.LoRALinear),
    )


_HEADS = {
    "LinearHead": lambda key: mxft.LinearHead(4, 3, key=key),
    "MultiLabelHead": lambda key: mxft.MultiLabelHead(4, 3, key=key),
    "CTCHead": lambda key: mxft.CTCHead(4, 3, key=key),
    "MLPHead": lambda key: mxft.MLPHead(4, 3, key=key),
    "ProjectionHead": lambda key: mxft.ProjectionHead(4, 3, key=key),
    "ContrastiveProjectionHead": lambda key: mxft.ContrastiveProjectionHead(
        4, 3, key=key
    ),
    "DenseFeatureAdapter": lambda key: mxft.DenseFeatureAdapter(4, 3, key=key),
    "AttentionPoolingClassifierHead": lambda key: mxft.AttentionPoolingClassifierHead(
        4, 3, key=key, embed_dim=4, num_heads=2
    ),
    "LayerNormReadoutHead": lambda key: mxft.LayerNormReadoutHead(
        4, mxft.MLPHead(4, 3, key=key)
    ),
}


@pytest.mark.parametrize("make_head", _HEADS.values(), ids=_HEADS.keys())
def test_heads_hand_their_key_and_mode_to_wrapped_linears(make_head):
    head = _lora_on_every_linear(make_head(jr.PRNGKey(9)))
    x = jnp.linspace(-1.0, 1.0, 12).reshape(3, 4)

    evaluated = head(x, inference=True)
    first, second = (head(x, key=jr.PRNGKey(seed), inference=False) for seed in (1, 2))

    assert head._needs_key
    assert jnp.allclose(evaluated, mxft.merge_peft(head)(x, inference=True), atol=1e-5)
    assert not jnp.allclose(first, second)


@pytest.mark.parametrize("make_head", _HEADS.values(), ids=_HEADS.keys())
def test_heads_without_dropout_need_no_key(make_head):
    assert not make_head(jr.PRNGKey(9))._needs_key


def test_model_heads_with_dropout_get_the_model_key_and_mode():
    model = VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=8,
        patch_size=8,
        num_heads=2,
        depths=[1],
        num_classes=3,
        key=jr.PRNGKey(0),
    )
    model = mxft.replace_head(
        model, mxft.MLPHead(8, 3, key=jr.PRNGKey(1), hidden_dim=16, dropout=0.5)
    )
    image = jr.normal(jr.PRNGKey(2), (3, 16, 16))

    first, second = (
        model(image, key=jr.PRNGKey(seed), inference=False) for seed in (3, 4)
    )

    assert not jnp.allclose(first, second)
    assert jnp.array_equal(
        model(image, key=jr.PRNGKey(3), inference=True),
        model(image, key=jr.PRNGKey(4), inference=True),
    )


@pytest.mark.parametrize("inference", (None, False, True))
def test_layer_norm_readout_head_passes_the_mode_on_unchanged(inference):
    inner = mxft.MLPHead(4, 3, key=jr.PRNGKey(1), hidden_dim=16, dropout=0.5)
    head = mxft.LayerNormReadoutHead(4, inner)
    x = jnp.linspace(-1.0, 1.0, 4)
    key = jr.PRNGKey(2)

    assert jnp.array_equal(
        head(x, key=key, inference=inference),
        inner(head.norm(x), key=key, inference=inference),
    )


class _KeyedNoise(eqx.Module):
    """Vector layer whose output is drawn from its key alone."""

    _needs_key = True

    def __call__(self, x, *, key, inference=None):
        del inference
        return jr.uniform(key, x.shape)


class _MinusKeyedNoise(eqx.Module):
    """Head subtracting its own keyed draw from its input, as a first layer would."""

    def __call__(self, x, *, key, inference=None):
        return x - apply_last_axis(_KeyedNoise(), x, key=key, inference=inference)


def test_layer_norm_readout_head_draws_norm_and_head_randomness_independently():
    head = eqx.tree_at(
        lambda h: h.norm,
        mxft.LayerNormReadoutHead(4, _MinusKeyedNoise()),
        _KeyedNoise(),
    )
    out = head(jnp.ones(4), key=jr.PRNGKey(0), inference=False)

    assert not jnp.allclose(out, 0.0)
