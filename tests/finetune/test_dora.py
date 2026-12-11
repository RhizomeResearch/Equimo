"""DoRA tests."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import meristax.finetune as mxft


@pytest.mark.parametrize("norm_impl", ["dense", "factored"])
def test_dora_preserves_zero_rows_and_large_finite_projections(norm_impl):
    base = eqx.nn.Linear(2, 2, use_bias=False, key=jr.PRNGKey(0))
    base = eqx.tree_at(
        lambda m: m.weight, base, jnp.array([[0, 0], [512, 0]], dtype=jnp.float16)
    )
    layer = mxft.DoRALinear(
        base,
        rank=1,
        alpha=1.0,
        scaling="alpha_over_r",
        dropout=0.0,
        eps=1e-6,
        train_base=True,
        mergeable=True,
        norm_impl=norm_impl,
        key=jr.PRNGKey(1),
    )
    value = jnp.array([2.0, 1.0], jnp.float16)
    out = eqx.filter_jit(layer)(value, inference=True)
    assert jnp.array_equal(out, base(value))
    assert jnp.array_equal(layer.weight(), base.weight)
    grad = eqx.filter_grad(
        lambda m: m(value, inference=True).astype(jnp.float32).sum()
    )(layer)
    assert all(jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(grad))

    small_magnitude = eqx.tree_at(
        lambda m: m.magnitude, layer, jnp.array([0, 1], jnp.float16)
    )
    large_input = jnp.array([256, 1], jnp.float16)
    np.testing.assert_array_equal(
        eqx.filter_jit(small_magnitude)(large_input, inference=True), [0, 256]
    )

    # The adapted direction and its projection exceed FP16 range, although
    # scaling to the learned magnitude makes the merged weight and output finite.
    grown = eqx.tree_at(
        lambda m: (m.lora_A, m.lora_B),
        layer,
        (jnp.array([[512, 0]], jnp.float16), jnp.array([[0], [256]], jnp.float16)),
    )
    np.testing.assert_array_equal(grown.weight(), base.weight)
    np.testing.assert_array_equal(
        eqx.filter_jit(grown)(value, inference=True), base(value)
    )


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_zero_adapter_retains_base_projection_rounding_before_bias(dtype):
    base = eqx.nn.Linear(32, 64, key=jr.key(42), dtype=dtype)
    x = jr.normal(jr.key(43), (32,), dtype=dtype)
    layer = mxft.DoRALinear(
        base,
        rank=2,
        alpha=1,
        scaling="alpha_over_r",
        dropout=0,
        eps=1e-6,
        train_base=False,
        mergeable=True,
        key=jr.key(0),
    )
    out, reference = jax.jit(lambda x: (layer(x, inference=True), base(x)))(x)
    np.testing.assert_array_equal(out, reference)

    biased = eqx.tree_at(
        lambda m: (m.base.weight, m.base.bias, m.magnitude),
        layer,
        (
            jnp.zeros_like(base.weight),
            jnp.full_like(base.bias, 60000),
            jnp.ones_like(layer.magnitude),
        ),
    )
    np.testing.assert_array_equal(
        eqx.filter_jit(biased)(x, inference=True), biased.base.bias
    )

    amplified = eqx.tree_at(
        lambda m: (m.base.weight, m.magnitude),
        biased,
        (jnp.eye(64, 32, dtype=dtype), jnp.full_like(layer.magnitude, 1024)),
    )
    unit = jnp.ones_like(x)
    expected = (
        biased.base.bias.astype(jnp.float32) + 1024 * (jnp.arange(64) < 32)
    ).astype(dtype)
    np.testing.assert_array_equal(
        eqx.filter_jit(amplified)(unit, inference=True), expected
    )


def test_dora_zero_update_preserves_base_outputs(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    dora = mxft.apply_dora(
        tiny_vision_transformer,
        mxft.DoRAConfig(rank=2, alpha=4.0),
        key=jr.PRNGKey(0),
    )

    assert jnp.allclose(tiny_vision_transformer(x), dora(x), atol=1e-5)


def test_dora_gradients_flow_to_magnitude_and_low_rank(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    dora = mxft.apply_dora(
        tiny_vision_transformer,
        mxft.DoRAConfig(
            rank=2,
            alpha=4.0,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        dora,
        trainable=mxft.TrainableSpec(mode="peft", method_name="dora"),
    )

    def loss_fn(trainable):
        model = plan.combine(trainable)
        return jnp.sum(model(x))

    _, grads = eqx.filter_value_and_grad(loss_fn)(plan.trainable)

    assert grads.blocks[0].attn.proj.magnitude is not None
    assert grads.blocks[0].attn.proj.lora_A is not None
    assert grads.blocks[0].attn.proj.lora_B is not None
    assert grads.blocks[0].attn.proj.base.weight is None


def test_dora_train_base_includes_wrapped_base_leaves(tiny_vision_transformer):
    dora = mxft.apply_dora(
        tiny_vision_transformer,
        mxft.DoRAConfig(
            rank=2,
            alpha=4.0,
            train_base=True,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        dora,
        trainable=mxft.TrainableSpec(mode="peft", method_name="dora"),
    )

    assert plan.trainable.blocks[0].attn.proj.magnitude is not None
    assert plan.trainable.blocks[0].attn.proj.lora_A is not None
    assert plan.trainable.blocks[0].attn.proj.lora_B is not None
    assert plan.trainable.blocks[0].attn.proj.base.weight is not None
    assert plan.trainable.blocks[0].attn.proj.base.bias is not None


def test_dora_magnitude_init_base_weight_norm(tiny_vision_transformer):
    dora = mxft.apply_dora(
        tiny_vision_transformer,
        mxft.DoRAConfig(
            rank=2,
            alpha=4.0,
            magnitude_init="base_weight_norm",
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )

    assert jnp.allclose(
        dora.blocks[0].attn.proj.magnitude,
        jnp.linalg.norm(tiny_vision_transformer.blocks[0].attn.proj.weight, axis=1),
    )


def test_dora_factored_norm_matches_dense_norm(tiny_vision_transformer):
    x = jnp.ones((4,), dtype=jnp.float32)
    dense = mxft.apply_dora(
        tiny_vision_transformer,
        mxft.DoRAConfig(
            rank=2,
            alpha=4.0,
            norm_impl="dense",
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    factored = mxft.apply_dora(
        tiny_vision_transformer,
        mxft.DoRAConfig(
            rank=2,
            alpha=4.0,
            norm_impl="factored",
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    dense_module = eqx.tree_at(
        lambda model: model.blocks[0].attn.proj.lora_B,
        dense,
        jnp.ones_like(dense.blocks[0].attn.proj.lora_B) * 0.125,
    )
    factored_module = eqx.tree_at(
        lambda model: model.blocks[0].attn.proj.lora_B,
        factored,
        jnp.ones_like(factored.blocks[0].attn.proj.lora_B) * 0.125,
    )

    assert jnp.allclose(
        dense_module.blocks[0].attn.proj(x),
        factored_module.blocks[0].attn.proj(x),
        atol=1e-6,
    )
    assert jnp.allclose(
        dense_module.blocks[0].attn.proj.weight(),
        factored_module.blocks[0].attn.proj.weight(),
        atol=1e-6,
    )


def test_dora_detached_norm_changes_low_rank_gradient(tiny_vision_transformer):
    def make_module(norm_gradient: str):
        model = mxft.apply_dora(
            tiny_vision_transformer,
            mxft.DoRAConfig(
                rank=2,
                alpha=4.0,
                norm_gradient=norm_gradient,
                target=mxft.TargetSpec(tags_any=("attention.proj",)),
            ),
            key=jr.PRNGKey(0),
        )
        module = model.blocks[0].attn.proj
        return eqx.tree_at(
            lambda m: m.lora_B,
            module,
            jnp.ones_like(module.lora_B) * 0.125,
        )

    def loss_fn(module):
        return jnp.sum(module.weight())

    full = make_module("full")
    detached = make_module("detached")

    assert jnp.allclose(full.weight(), detached.weight(), atol=1e-6)
    full_grad = jax.grad(loss_fn)(full).lora_B
    detached_grad = jax.grad(loss_fn)(detached).lora_B

    assert jnp.all(jnp.isfinite(full_grad))
    assert jnp.all(jnp.isfinite(detached_grad))
    assert not jnp.allclose(full_grad, detached_grad)


def test_dora_magnitude_init_rejects_unsupported_policy(tiny_vision_transformer):
    with pytest.raises(ValueError, match="magnitude_init"):
        mxft.apply_dora(
            tiny_vision_transformer,
            mxft.DoRAConfig(
                rank=2,
                alpha=4.0,
                magnitude_init="zeros",
                target=mxft.TargetSpec(tags_any=("attention.proj",)),
            ),
            key=jr.PRNGKey(0),
        )


def test_dora_dropout_requires_key_and_affects_low_rank_branch(tiny_vision_transformer):
    dora = mxft.apply_dora(
        tiny_vision_transformer,
        mxft.DoRAConfig(
            rank=2,
            alpha=4.0,
            dropout=0.5,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    module = dora.blocks[0].attn.proj
    module = eqx.tree_at(
        lambda m: m.lora_B,
        module,
        jnp.ones_like(module.lora_B) * 0.1,
    )

    with pytest.raises(ValueError, match="PRNG key"):
        module(jnp.ones((4,)), inference=False)

    first = module(jnp.ones((4,)), key=jr.PRNGKey(1), inference=False)
    second = module(jnp.ones((4,)), key=jr.PRNGKey(2), inference=False)

    assert not jnp.allclose(first, second)


def test_dora_merge_removes_wrappers_and_preserves_outputs(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    model = mxft.apply_dora(
        tiny_vision_transformer,
        mxft.DoRAConfig(
            rank=2,
            alpha=4.0,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    # A nonzero low-rank update, so the merge has a delta to fold.
    model = eqx.tree_at(
        lambda m: m.blocks[0].attn.proj.lora_B,
        model,
        jnp.full_like(model.blocks[0].attn.proj.lora_B, 0.1),
    )

    merged = mxft.merge_dora(model)

    assert not isinstance(merged.blocks[0].attn.proj, mxft.DoRALinear)
    assert not jnp.allclose(model(x), tiny_vision_transformer(x), atol=1e-6)
    assert jnp.allclose(model(x), merged(x), atol=1e-6)
