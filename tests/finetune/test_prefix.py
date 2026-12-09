"""Prefix tuning tests."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as mxft
from meristax.core.layers import Attention, RotaryFactors
from meristax.vision.layers.attention import MaskedKeyAttention
from meristax.vision.models.pmd import PMDAttention
from support.jaxpr import assert_prng_free_jaxpr


def test_prefix_trainable_only_prefixes(tiny_vision_transformer):
    prefixed = mxft.apply_prefixes(
        tiny_vision_transformer,
        mxft.PrefixConfig(num_prefix_tokens=2),
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        prefixed,
        trainable=mxft.TrainableSpec(
            mode="peft", method_name="prefix", train_head=False
        ),
    )

    assert plan.trainable.prefixes[0] is not None
    assert plan.trainable.prefix_projections[0].down.weight is not None
    assert plan.trainable.base.patch_embed.proj.weight is None
    assert "prefix_decay" in plan.report.trainable_by_label


def test_prefix_projection_builds_kv_state(tiny_vision_transformer):
    prefixed = mxft.apply_prefixes(
        tiny_vision_transformer,
        mxft.PrefixConfig(num_prefix_tokens=2, prefix_projection=True),
        key=jr.PRNGKey(0),
    )

    projection = prefixed.prefix_projections[0]
    assert isinstance(projection, mxft.PrefixProjection)
    assert jnp.array_equal(
        prefixed.base.blocks[0].attn.state,
        projection(prefixed.prefixes[0]),
    )


def test_prefix_projection_can_be_disabled(tiny_vision_transformer):
    prefixed = mxft.apply_prefixes(
        tiny_vision_transformer,
        mxft.PrefixConfig(num_prefix_tokens=2, prefix_projection=False),
        key=jr.PRNGKey(0),
    )

    assert prefixed.prefix_projections[0] is None


def test_prefix_direct_kv_is_explicitly_unsupported(tiny_vision_transformer):
    with pytest.raises(ValueError, match="direct_kv"):
        mxft.apply_prefixes(
            tiny_vision_transformer,
            mxft.PrefixConfig(num_prefix_tokens=2, direct_kv=True),
            key=jr.PRNGKey(0),
        )


def test_prefix_target_rejects_unsupported_target(tiny_vision_transformer):
    with pytest.raises(ValueError, match="target"):
        mxft.apply_prefixes(
            tiny_vision_transformer,
            mxft.PrefixConfig(num_prefix_tokens=2, target=("attention.q",)),
            key=jr.PRNGKey(0),
        )


def test_prefix_dropout_requires_key_when_training(tiny_vision_transformer):
    prefixed = mxft.apply_prefixes(
        tiny_vision_transformer,
        mxft.PrefixConfig(num_prefix_tokens=2, prefix_dropout=0.5),
        key=jr.PRNGKey(0),
    )
    attention = prefixed.base.blocks[0].attn

    assert attention.prefix_dropout == 0.5
    with pytest.raises(ValueError, match="prefix dropout"):
        attention(jnp.ones((2, 4)), inference=False)
    attention(jnp.ones((2, 4)), key=jr.PRNGKey(1), inference=False)


def test_prefix_attention_extends_key_value_mask(tiny_vision_transformer):
    prefixed = mxft.apply_prefixes(
        tiny_vision_transformer,
        mxft.PrefixConfig(num_prefix_tokens=2),
        key=jr.PRNGKey(0),
    )
    attention = prefixed.base.blocks[0].attn
    x = jnp.ones((2, 4), dtype=jnp.float32)
    mask = jnp.ones((1, 2, 2), dtype=jnp.int32)

    y = attention(x, mask=mask, inference=True)

    assert_prng_free_jaxpr(
        lambda value, key: attention(value, mask=mask, key=key, inference=True),
        x,
        jr.PRNGKey(1),
    )

    assert attention.state.shape[2] == 2
    assert y.shape == x.shape


def test_prefix_attention_supports_interleaved_rotary_and_leading_axes(
    tiny_vision_transformer,
):
    prefixed = mxft.apply_prefixes(
        tiny_vision_transformer,
        mxft.PrefixConfig(num_prefix_tokens=2),
        key=jr.PRNGKey(0),
    )
    attention = prefixed.base.blocks[0].attn
    x = jnp.ones((3, 2, 4), dtype=jnp.float32)
    rotary = RotaryFactors(
        sin=jnp.ones((2, 4)),
        cos=jnp.zeros((2, 4)),
        layout="interleaved",
    )

    output = attention(x, rotary=rotary, inference=True)

    assert output.shape == x.shape
    assert jnp.all(jnp.isfinite(output))


def test_prefixes_receive_gradients(tiny_vision_transformer):
    prefixed = mxft.apply_prefixes(
        tiny_vision_transformer,
        mxft.PrefixConfig(num_prefix_tokens=2),
        key=jr.PRNGKey(0),
    )
    x = jnp.ones((2, 3))

    def loss_fn(prefixes):
        local = eqx.tree_at(lambda m: m.prefixes, prefixed, prefixes)
        return jnp.sum(local(x))

    grads = eqx.filter_grad(loss_fn)(prefixed.prefixes)

    assert any(jnp.any(grad != 0) for grad in grads)


def test_prefix_attention_keeps_the_query_and_value_biases_of_its_base():
    base = PMDAttention(8, 2, key=jr.PRNGKey(0))
    base = eqx.tree_at(
        lambda module: (module.query_bias, module.value_bias),
        base,
        (jnp.linspace(-1.0, 1.0, 8), jnp.linspace(2.0, -2.0, 8)),
    )
    # With no prefix tokens the wrapper must compute exactly the base attention.
    wrapped = mxft.PrefixAttention(base, jnp.zeros((2, 2, 0, 4)))
    x = jr.normal(jr.PRNGKey(1), (5, 8))

    assert jnp.allclose(
        wrapped(x, inference=True), base(x, None, inference=True), atol=1e-6
    )


def test_prefix_attention_keeps_the_masked_key_bias_of_its_base():
    masked = MaskedKeyAttention(8, 2, key=jr.PRNGKey(0))
    bias = masked.qkv.bias
    plain = eqx.tree_at(
        lambda module: module.qkv.bias,
        Attention(8, 2, key=jr.PRNGKey(0)),
        bias.at[8:16].set(0.0),
    )
    state = jr.normal(jr.PRNGKey(2), (2, 2, 3, 4))
    x = jr.normal(jr.PRNGKey(1), (5, 8))

    # A masked key bias is the same as a fused projection with a zero key bias.
    assert jnp.allclose(
        mxft.PrefixAttention(masked, state)(x, inference=True),
        mxft.PrefixAttention(plain, state)(x, inference=True),
        atol=1e-6,
    )


def test_set_dropout_rate_survives_a_prefix_bundle_round_trip(
    tiny_vision_transformer, tmp_path
):
    prefixed = mxft.apply_prefixes(
        tiny_vision_transformer,
        mxft.PrefixConfig(num_prefix_tokens=2, prefix_dropout=0.1),
        key=jr.PRNGKey(0),
    )
    path = tmp_path / "prefix.eqft"

    mxft.save_delta(
        mxft.set_dropout_rate(prefixed, 0.3),
        path,
        base_model=tiny_vision_transformer,
        method="prefix",
    )
    loaded = mxft.load_delta(tiny_vision_transformer, path)

    assert loaded.config.prefix_dropout == 0.3
    assert loaded.base.blocks[0].attn.prefix_dropout == 0.3
