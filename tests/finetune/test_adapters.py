"""Bottleneck adapter tests."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as mxft
from support.jaxpr import assert_prng_free_jaxpr


class _KeyAwareIdentity(eqx.Module):
    def __call__(self, x, *, key=None, inference=None):
        del key, inference
        return x


def test_adapter_zero_up_identity(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    adapted = mxft.apply_adapters(
        tiny_vision_transformer,
        mxft.AdapterConfig(bottleneck=3, placement="after_mlp"),
        key=jr.PRNGKey(0),
    )

    assert jnp.allclose(tiny_vision_transformer(x), adapted(x), atol=1e-6)


def test_adapter_after_mlp_trainable_leaves(tiny_vision_transformer):
    adapted = mxft.apply_adapters(
        tiny_vision_transformer,
        mxft.AdapterConfig(bottleneck=3, placement="after_mlp"),
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        adapted,
        trainable=mxft.TrainableSpec(
            mode="peft", method_name="adapter", train_head=True
        ),
    )

    assert plan.trainable.blocks[0].mlp.adapters[0].down.weight is not None
    assert plan.trainable.blocks[0].mlp.base.fc1.weight is None
    assert plan.trainable.head.weight is not None
    assert "adapter_decay" in plan.report.trainable_by_label


def test_adapter_train_base_includes_wrapped_base_leaves(tiny_vision_transformer):
    adapted = mxft.apply_adapters(
        tiny_vision_transformer,
        mxft.AdapterConfig(bottleneck=3, placement="after_mlp", train_base=True),
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        adapted,
        trainable=mxft.TrainableSpec(mode="peft", method_name="adapter"),
    )

    assert adapted.blocks[0].mlp.train_base
    assert plan.trainable.blocks[0].mlp.adapters[0].down.weight is not None
    assert plan.trainable.blocks[0].mlp.base.fc1.weight is not None


def test_adapter_both_placement(tiny_vision_transformer):
    adapted = mxft.apply_adapters(
        tiny_vision_transformer,
        mxft.AdapterConfig(bottleneck=3, placement="both"),
        key=jr.PRNGKey(0),
    )

    assert isinstance(adapted.blocks[0].attn, mxft.OutputAdapterModule)
    assert isinstance(adapted.blocks[0].mlp, mxft.OutputAdapterModule)
    assert len(adapted.blocks[0].attn.adapters) == 1
    assert len(adapted.blocks[0].mlp.adapters) == 1
    assert len(adapted.blocks[1].attn.adapters) == 1
    assert len(adapted.blocks[1].mlp.adapters) == 1


def test_adapter_config_spec_fields_and_residual_scale(tiny_vision_transformer):
    config = mxft.AdapterConfig(
        bottleneck=3,
        residual_scale_init=0.5,
        pre_norm=False,
        train_base=False,
    )
    adapted = mxft.apply_adapters(
        tiny_vision_transformer,
        config,
        key=jr.PRNGKey(0),
    )

    assert config.residual_scale_init == 0.5
    assert adapted.blocks[0].mlp.adapters[0].residual_scale == jnp.asarray(0.5)


def test_adapter_pre_norm_inserts_trainable_adapter_norm(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    adapted = mxft.apply_adapters(
        tiny_vision_transformer,
        mxft.AdapterConfig(bottleneck=3, placement="after_mlp", pre_norm=True),
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        adapted,
        trainable=mxft.TrainableSpec(mode="peft", method_name="adapter"),
    )

    assert isinstance(adapted.blocks[0].mlp.adapters[0].norm, eqx.nn.LayerNorm)
    assert jnp.allclose(tiny_vision_transformer(x), adapted(x), atol=1e-6)
    assert plan.trainable.blocks[0].mlp.adapters[0].norm.weight is not None
    assert plan.labels.blocks[0].mlp.adapters[0].norm.weight == "adapter_no_decay"


def test_parallel_adapter_config_uses_parallel_wrapper(tiny_vision_transformer):
    adapted = mxft.apply_adapters(
        tiny_vision_transformer,
        mxft.ParallelAdapterConfig(bottleneck=3),
        key=jr.PRNGKey(0),
    )

    assert isinstance(adapted.blocks[0], mxft.ParallelAdapterBlock)
    assert adapted.blocks[0].adapter.down.out_features == 3
    wrapper = eqx.tree_at(
        lambda block: block.base,
        adapted.blocks[0],
        _KeyAwareIdentity(),
    )
    assert_prng_free_jaxpr(
        lambda value, key: wrapper(value, key=key, inference=True),
        jnp.ones((2, 4)),
        jr.PRNGKey(1),
    )


def test_parallel_adapter_train_base_includes_wrapped_base_leaves(
    tiny_vision_transformer,
):
    adapted = mxft.apply_adapters(
        tiny_vision_transformer,
        mxft.ParallelAdapterConfig(bottleneck=3, train_base=True),
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        adapted,
        trainable=mxft.TrainableSpec(mode="peft", method_name="adapter"),
    )

    assert adapted.blocks[0].train_base
    assert plan.trainable.blocks[0].adapter.down.weight is not None
    assert plan.trainable.blocks[0].base.attn.proj.weight is not None


def test_adapter_delta_roundtrip(tmp_path, tiny_vision_transformer):
    adapted = mxft.apply_adapters(
        tiny_vision_transformer,
        mxft.AdapterConfig(bottleneck=3, placement="after_mlp"),
        key=jr.PRNGKey(0),
    )
    adapter = adapted.blocks[0].mlp.adapters[0]
    adapter = eqx.tree_at(
        lambda m: m.up.weight,
        adapter,
        jnp.ones_like(adapter.up.weight) * 0.01,
    )
    adapted = eqx.tree_at(lambda m: m.blocks[0].mlp.adapters[0], adapted, adapter)
    x = jnp.ones((2, 3))
    path = tmp_path / "adapter.eqft"

    mxft.save_delta(adapted, path, base_model=tiny_vision_transformer, method="adapter")
    loaded = mxft.load_delta(tiny_vision_transformer, path)

    assert jnp.allclose(adapted(x), loaded(x), atol=1e-6)
    assert isinstance(loaded.blocks[0].mlp.adapters[0].down, eqx.nn.Linear)
    assert jnp.array_equal(
        loaded.blocks[0].mlp.adapters[0].up.weight, adapter.up.weight
    )
    assert jnp.array_equal(
        loaded.blocks[0].mlp.adapters[0].residual_scale,
        adapter.residual_scale,
    )


def test_adapter_pre_norm_delta_roundtrip(tmp_path, tiny_vision_transformer):
    adapted = mxft.apply_adapters(
        tiny_vision_transformer,
        mxft.AdapterConfig(bottleneck=3, placement="after_mlp", pre_norm=True),
        key=jr.PRNGKey(0),
    )
    path = tmp_path / "adapter_pre_norm.eqft"

    mxft.save_delta(adapted, path, base_model=tiny_vision_transformer, method="adapter")
    loaded = mxft.load_delta(tiny_vision_transformer, path)

    assert isinstance(loaded.blocks[0].mlp.adapters[0].norm, eqx.nn.LayerNorm)
    assert jnp.array_equal(
        loaded.blocks[0].mlp.adapters[0].norm.weight,
        adapted.blocks[0].mlp.adapters[0].norm.weight,
    )


def test_adaptformer_parallel_mlp_identity(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    adapted = mxft.apply_adaptformer(
        tiny_vision_transformer,
        mxft.AdaptFormerConfig(bottleneck=3),
        key=jr.PRNGKey(0),
    )

    assert isinstance(adapted.blocks[0], mxft.AdaptFormerBlock)
    assert jnp.allclose(tiny_vision_transformer(x), adapted(x), atol=1e-6)
    wrapper = eqx.tree_at(
        lambda block: block.base,
        adapted.blocks[0],
        _KeyAwareIdentity(),
    )
    assert_prng_free_jaxpr(
        lambda value, key: wrapper(value, key=key, inference=True),
        jnp.ones((2, 4)),
        jr.PRNGKey(1),
    )
    plan = mxft.prepare_finetune(
        adapted,
        trainable=mxft.TrainableSpec(mode="peft", method_name="adaptformer"),
    )
    assert plan.trainable.blocks[0].adapter.scale is not None


def test_adaptformer_paper_profile_freezes_fixed_scale(tiny_vision_transformer):
    adapted = mxft.apply_adaptformer(
        tiny_vision_transformer,
        mxft.AdaptFormerConfig.paper_chen2022(),
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        adapted,
        trainable=mxft.TrainableSpec(mode="peft", method_name="adaptformer"),
    )

    assert adapted.blocks[0].adapter.adapter.activation == "relu"
    assert adapted.blocks[0].adapter.scale_trainable is False
    assert jnp.allclose(adapted.blocks[0].adapter.scale, jnp.asarray(0.1))
    assert plan.trainable.blocks[0].adapter.scale is None


@pytest.fixture
def adapter_bank(tiny_vision_transformer):
    model = mxft.add_adapter(
        tiny_vision_transformer,
        name="dataset_a",
        config=mxft.AdapterConfig(bottleneck=3, placement="after_mlp"),
        key=jr.PRNGKey(0),
    )
    model = mxft.add_adapter(
        model,
        name="dataset_b",
        config=mxft.AdapterConfig(bottleneck=3, placement="after_mlp"),
        key=jr.PRNGKey(1),
    )
    return model


def test_named_adapter_bank_switches_active_adapter(adapter_bank):
    model = adapter_bank
    model = mxft.set_active_adapter(model, "dataset_b")

    assert model.blocks[0].mlp.adapter_names == ("dataset_a", "dataset_b")
    assert model.blocks[0].mlp.active_adapter == "dataset_b"
    with pytest.raises(ValueError, match="not found"):
        mxft.set_active_adapter(model, "missing")


def test_adapter_bank_config_supports_policy_and_multiple_active(adapter_bank):
    model = adapter_bank

    with pytest.raises(ValueError, match="Multiple active"):
        mxft.configure_adapter_bank(
            model,
            mxft.AdapterBankConfig(active=("dataset_a", "dataset_b")),
        )

    configured = mxft.configure_adapter_bank(
        model,
        mxft.AdapterBankConfig(
            active=("dataset_a", "dataset_b"),
            allow_multiple_active=True,
        ),
    )
    ignored = mxft.configure_adapter_bank(
        model,
        mxft.AdapterBankConfig(active="missing", missing_adapter_policy="ignore"),
    )

    assert configured.blocks[0].mlp.active_adapter == ("dataset_a", "dataset_b")
    assert ignored.blocks[0].mlp.active_adapter == "dataset_a"


def test_adapter_fusion_attaches_attention_to_named_banks(adapter_bank):
    model = adapter_bank
    fused = mxft.apply_adapter_fusion(
        model,
        mxft.AdapterFusionConfig(fusion_dropout=0.0),
        key=jr.PRNGKey(2),
    )
    adapter_outputs = (jnp.zeros((4,)), jnp.zeros((4,)))
    weights = fused.blocks[0].mlp.adapter_fusion.attention_weights(
        jnp.ones((4,)),
        adapter_outputs,
    )

    assert isinstance(fused.blocks[0].mlp.adapter_fusion, mxft.AdapterFusion)
    assert fused.blocks[0].mlp.active_adapter == ("dataset_a", "dataset_b")
    assert fused.blocks[0].mlp.adapter_fusion.query.in_features == 4
    assert fused.blocks[0].mlp.adapter_fusion.key.in_features == 4
    assert fused.blocks[0].mlp.adapter_fusion.value.in_features == 4
    assert jnp.allclose(weights, jnp.array([0.5, 0.5]))
    assert fused(jnp.ones((2, 3))).shape == (2,)


@pytest.mark.parametrize("dtype", (jnp.float32, jnp.bfloat16))
def test_adapter_fusion_attention_uses_adapter_keys(dtype):
    fusion = mxft.AdapterFusion(2, 2, key=jr.PRNGKey(0))
    fusion = eqx.tree_at(
        lambda module: (
            module.query.weight,
            module.key.weight,
            module.value.weight,
        ),
        fusion,
        (
            jnp.eye(2, dtype=jnp.float32),
            jnp.eye(2, dtype=jnp.float32),
            jnp.eye(2, dtype=jnp.float32),
        ),
    )
    fusion = jax.tree.map(
        lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf, fusion
    )
    weights = fusion.attention_weights(
        jnp.asarray([1.0, 0.0], dtype=dtype),
        (
            jnp.asarray([2.0, 0.0], dtype=dtype),
            jnp.asarray([-2.0, 0.0], dtype=dtype),
        ),
    )

    assert weights.dtype == dtype
    assert weights[0] > weights[1]


def test_adapter_fusion_respects_configured_placement(tiny_vision_transformer):
    model = mxft.add_adapter(
        tiny_vision_transformer,
        name="dataset_a",
        config=mxft.AdapterConfig(bottleneck=3, placement="both"),
        key=jr.PRNGKey(0),
    )
    model = mxft.add_adapter(
        model,
        name="dataset_b",
        config=mxft.AdapterConfig(bottleneck=3, placement="both"),
        key=jr.PRNGKey(1),
    )

    fused = mxft.apply_adapter_fusion(
        model,
        mxft.AdapterFusionConfig(placement=("after_mlp",)),
        key=jr.PRNGKey(2),
    )

    assert fused.blocks[0].attn.adapter_fusion is None
    assert isinstance(fused.blocks[0].mlp.adapter_fusion, mxft.AdapterFusion)


def test_adapter_fusion_trainable_spec_freezes_task_adapters(adapter_bank):
    model = adapter_bank
    fused = mxft.apply_adapter_fusion(model, key=jr.PRNGKey(2))
    plan = mxft.prepare_finetune(
        fused,
        trainable=mxft.adapter_fusion_trainable_spec(train_head=False),
    )

    assert plan.trainable.blocks[0].mlp.adapter_fusion.query.weight is not None
    assert plan.trainable.blocks[0].mlp.adapter_fusion.key.weight is not None
    assert plan.trainable.blocks[0].mlp.adapter_fusion.value.weight is not None
    assert plan.trainable.blocks[0].mlp.adapters[0].down.weight is None
    assert plan.trainable.head.weight is None


def test_adapter_fusion_delta_roundtrip(
    tmp_path, tiny_vision_transformer, adapter_bank
):
    model = adapter_bank
    fused = mxft.apply_adapter_fusion(model, key=jr.PRNGKey(2))
    trained = eqx.tree_at(
        lambda m: m.blocks[0].mlp.adapter_fusion.query.weight,
        fused,
        jnp.ones_like(fused.blocks[0].mlp.adapter_fusion.query.weight) * 0.1,
    )
    path = tmp_path / "adapter_fusion.eqft"

    mxft.save_delta(trained, path, base_model=tiny_vision_transformer, method="adapter")
    loaded = mxft.load_delta(tiny_vision_transformer, path)

    assert isinstance(loaded.blocks[0].mlp.adapter_fusion, mxft.AdapterFusion)
    assert jnp.array_equal(
        loaded.blocks[0].mlp.adapter_fusion.query.weight,
        trained.blocks[0].mlp.adapter_fusion.query.weight,
    )


def test_named_adapter_bank_rejects_duplicate_and_parallel(tiny_vision_transformer):
    model = mxft.add_adapter(
        tiny_vision_transformer,
        name="dataset_a",
        config=mxft.AdapterConfig(bottleneck=3, placement="after_mlp"),
        key=jr.PRNGKey(0),
    )

    with pytest.raises(ValueError, match="already exists"):
        mxft.add_adapter(
            model,
            name="dataset_a",
            config=mxft.AdapterConfig(bottleneck=3, placement="after_mlp"),
            key=jr.PRNGKey(1),
        )
    with pytest.raises(ValueError, match="support"):
        mxft.add_adapter(
            tiny_vision_transformer,
            name="parallel",
            config=mxft.AdapterConfig(bottleneck=3, placement="parallel"),
            key=jr.PRNGKey(2),
        )


@pytest.mark.parametrize(
    "adapter_cls", (mxft.BottleneckAdapter, mxft.AdaptFormerAdapter)
)
def test_adapter_output_keeps_activation_dtype(adapter_cls):
    adapter = adapter_cls(4, 2, key=jr.PRNGKey(0), up_init="kaiming_uniform")
    x = jnp.ones((3, 4), dtype=jnp.bfloat16)

    assert adapter(x, inference=True).dtype == jnp.bfloat16
