"""Fine-tuning head tests."""

from __future__ import annotations

import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as eqft
from meristax.finetune.peft._common import apply_last_axis
from meristax.vision.models.vit import VisionTransformer
from _jaxpr_utils import assert_prng_free_jaxpr


def test_projection_head_signatures_use_feature_vocabulary():
    for head_cls in (eqft.ProjectionHead, eqft.ContrastiveProjectionHead):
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
    head = eqft.MultiLabelHead(4, 3, key=key)
    x = jnp.ones((4,))

    logits = head(x)

    assert logits.shape == (3,)
    assert jnp.any((logits < 0.0) | (logits > 1.0))


def test_ctc_head_frame_logits():
    key = jr.PRNGKey(1)
    head = eqft.CTCHead(4, 7, key=key)
    x = jnp.ones((5, 4))

    logits = head(x)

    assert logits.shape == (5, 7)
    assert head.blank_id == 0


def test_contrastive_projection_head_normalizes():
    key = jr.PRNGKey(2)
    head = eqft.ContrastiveProjectionHead(
        in_features=4,
        out_features=3,
        key=key,
    )
    x = jnp.ones((4,))

    y = head(x)

    assert y.shape == (3,)
    assert jnp.linalg.norm(y) == jnp.array(1.0)


def test_dense_feature_adapter_projects_last_axis():
    key = jr.PRNGKey(3)
    adapter = eqft.DenseFeatureAdapter(4, 2, key=key, activation="relu")
    x = jnp.ones((3, 5, 4))

    y = adapter(x)

    assert y.shape == (3, 5, 2)


def test_layer_norm_readout_head_shapes():
    key = jr.PRNGKey(4)
    head = eqft.LayerNormReadoutHead(4, eqft.LinearHead(4, 3, key=key))

    y = head(jnp.arange(4, dtype=jnp.float32))
    y_batched = head(jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4))

    assert y.shape == (3,)
    assert y_batched.shape == (2, 3, 3)


def test_layer_norm_readout_head_forwards_key_and_inference():
    head = eqft.LayerNormReadoutHead(4, KeyInferenceHead())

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
    head = eqft.AttentionPoolingClassifierHead(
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


def test_mlp_head_static_inference_is_prng_free():
    head = eqft.MLPHead(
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
        eqft.AttentionPoolingClassifierHead(4, 3, key=key, embed_dim=10, num_heads=3)

    head = eqft.AttentionPoolingClassifierHead(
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
    head = eqft.AttentionPoolingClassifierHead(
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
    wrapped = eqft.apply_lora(
        module,
        eqft.LoRAConfig(
            rank=2, dropout=0.5, target=eqft.TargetSpec(predicate=eqft.is_linear)
        ),
        key=jr.PRNGKey(10),
    )
    return jax.tree.map(
        lambda node: (
            eqx.tree_at(
                lambda wrapper: wrapper.lora_B, node, jnp.full_like(node.lora_B, 0.1)
            )
            if isinstance(node, eqft.LoRALinear)
            else node
        ),
        wrapped,
        is_leaf=lambda node: isinstance(node, eqft.LoRALinear),
    )


_HEADS = {
    "LinearHead": lambda key: eqft.LinearHead(4, 3, key=key),
    "MultiLabelHead": lambda key: eqft.MultiLabelHead(4, 3, key=key),
    "CTCHead": lambda key: eqft.CTCHead(4, 3, key=key),
    "MLPHead": lambda key: eqft.MLPHead(4, 3, key=key),
    "ProjectionHead": lambda key: eqft.ProjectionHead(4, 3, key=key),
    "ContrastiveProjectionHead": lambda key: eqft.ContrastiveProjectionHead(
        4, 3, key=key
    ),
    "DenseFeatureAdapter": lambda key: eqft.DenseFeatureAdapter(4, 3, key=key),
    "AttentionPoolingClassifierHead": lambda key: eqft.AttentionPoolingClassifierHead(
        4, 3, key=key, embed_dim=4, num_heads=2
    ),
    "LayerNormReadoutHead": lambda key: eqft.LayerNormReadoutHead(
        4, eqft.MLPHead(4, 3, key=key)
    ),
}


@pytest.mark.parametrize("make_head", _HEADS.values(), ids=_HEADS.keys())
def test_heads_hand_their_key_and_mode_to_wrapped_linears(make_head):
    head = _lora_on_every_linear(make_head(jr.PRNGKey(9)))
    x = jnp.linspace(-1.0, 1.0, 12).reshape(3, 4)

    evaluated = head(x, inference=True)
    first, second = (head(x, key=jr.PRNGKey(seed), inference=False) for seed in (1, 2))

    assert head._needs_key
    assert jnp.allclose(evaluated, eqft.merge_peft(head)(x, inference=True), atol=1e-5)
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
    model = eqft.replace_head(
        model, eqft.MLPHead(8, 3, key=jr.PRNGKey(1), hidden_dim=16, dropout=0.5)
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
    inner = eqft.MLPHead(4, 3, key=jr.PRNGKey(1), hidden_dim=16, dropout=0.5)
    head = eqft.LayerNormReadoutHead(4, inner)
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
        eqft.LayerNormReadoutHead(4, _MinusKeyedNoise()),
        _KeyedNoise(),
    )
    out = head(jnp.ones(4), key=jr.PRNGKey(0), inference=False)

    assert not jnp.allclose(out, 0.0)
