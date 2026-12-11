"""LoRA-family wrapper tests: application, scaling, merge lifecycle, and bundles."""

from __future__ import annotations

import math
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as mxft
from meristax.finetune.peft.lora import lora_config_to_dict


class TinyExternalLinear(eqx.Module):
    """Linear-like stand-in for externally-owned quantized linear modules."""

    weight: jax.Array
    bias: jax.Array

    def __init__(self):
        self.weight = jnp.eye(3, dtype=jnp.float32)
        self.bias = jnp.zeros((3,), dtype=jnp.float32)

    def __call__(self, x):
        return self.weight @ x + self.bias


class TinyExternalLinearModel(eqx.Module):
    qlinear: TinyExternalLinear

    def __init__(self):
        self.qlinear = TinyExternalLinear()

    def __call__(self, x):
        return self.qlinear(x)


class TinyFanInFanOutLinear(eqx.Module):
    """Linear-like module storing weights as (in_features, out_features)."""

    weight: jax.Array
    bias: jax.Array

    def __init__(self):
        self.weight = jnp.arange(6, dtype=jnp.float32).reshape(3, 2) / 10.0
        self.bias = jnp.array([0.5, -0.25], dtype=jnp.float32)

    def __call__(self, x):
        return x @ self.weight + self.bias


class TinyFanInFanOutLinearModel(eqx.Module):
    qlinear: TinyFanInFanOutLinear

    def __init__(self):
        self.qlinear = TinyFanInFanOutLinear()

    def __call__(self, x):
        return self.qlinear(x)


def test_lora_zero_init_identity(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    lora = mxft.apply_lora(
        tiny_vision_transformer,
        mxft.LoRAConfig(rank=2, alpha=4.0),
        key=jr.PRNGKey(0),
    )

    assert jnp.allclose(tiny_vision_transformer(x), lora(x), atol=1e-6)


def test_lora_trainable_only_lora_and_head(tiny_vision_transformer):
    lora = mxft.apply_lora(
        tiny_vision_transformer,
        mxft.LoRAConfig(rank=2, alpha=4.0),
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        lora,
        trainable=mxft.TrainableSpec(mode="peft", method_name="lora", train_head=True),
    )

    assert plan.trainable.blocks[0].attn.qkv.lora_A is not None
    assert plan.trainable.blocks[0].attn.qkv.lora_B is not None
    assert plan.trainable.blocks[0].attn.qkv.base.weight is None
    assert plan.trainable.head.weight is not None
    assert set(plan.report.trainable_by_label) == {
        "head_decay",
        "head_no_decay",
        "lora_A_decay",
        "lora_B_decay",
    }


def test_lora_train_base_includes_wrapped_base_leaves(tiny_vision_transformer):
    lora = mxft.apply_lora(
        tiny_vision_transformer,
        mxft.LoRAConfig(
            rank=2,
            alpha=4.0,
            train_base=True,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        lora,
        trainable=mxft.TrainableSpec(mode="peft", method_name="lora"),
    )

    assert plan.trainable.blocks[0].attn.proj.lora_A is not None
    assert plan.trainable.blocks[0].attn.proj.lora_B is not None
    assert plan.trainable.blocks[0].attn.proj.base.weight is not None
    assert plan.trainable.blocks[0].attn.proj.base.bias is not None


def test_lora_filter_value_and_grad(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    lora = mxft.apply_lora(
        tiny_vision_transformer,
        mxft.LoRAConfig(rank=2, alpha=4.0),
        key=jr.PRNGKey(0),
    )
    plan = mxft.prepare_finetune(
        lora,
        trainable=mxft.TrainableSpec(mode="peft", method_name="lora"),
    )

    def loss_fn(trainable):
        model = plan.combine(trainable)
        return jnp.sum(model(x))

    value, grads = eqx.filter_value_and_grad(loss_fn)(plan.trainable)

    assert value.shape == ()
    assert grads.blocks[0].attn.qkv.lora_B is not None
    assert grads.blocks[0].attn.qkv.base.weight is None


def test_lora_fused_qkv_shape(tiny_vision_transformer):
    lora = mxft.apply_lora(
        tiny_vision_transformer,
        mxft.LoRAConfig(
            rank=2,
            alpha=4.0,
            target=mxft.TargetSpec(tags_any=("attention.qkv",)),
        ),
        key=jr.PRNGKey(0),
    )

    assert isinstance(lora.blocks[0].attn.qkv, mxft.LoRAMergedLinear)
    assert lora.blocks[0].attn.qkv.lora_B.shape == (
        tiny_vision_transformer.blocks[0].attn.qkv.weight.shape[0],
        2,
    )


@pytest.mark.parametrize("transposed", [False, True])
def test_lora_fused_qv_projection_segments_mask_key_rows(
    tiny_vision_transformer, transposed
):
    if transposed:
        original = tiny_vision_transformer.blocks[0].attn.qkv
        projection = eqx.tree_at(
            lambda m: (m.weight, m.bias),
            TinyFanInFanOutLinear(),
            (original.weight.T, original.bias),
        )
        tiny_vision_transformer = eqx.tree_at(
            lambda m: m.blocks[0].attn.qkv, tiny_vision_transformer, projection
        )
    lora = mxft.apply_lora(
        tiny_vision_transformer,
        mxft.LoRAConfig(
            rank=2,
            alpha=4.0,
            fan_in_fan_out=transposed,
            target=mxft.TargetSpec(
                tags_any=("attention.q", "attention.v"),
                target_kind="projection_segment",
                max_depth=0,
            ),
        ),
        key=jr.PRNGKey(0),
    )
    module = eqx.tree_at(
        lambda m: (m.lora_A, m.lora_B),
        lora.blocks[0].attn.qkv,
        (
            jnp.ones_like(lora.blocks[0].attn.qkv.lora_A),
            jnp.ones_like(lora.blocks[0].attn.qkv.lora_B),
        ),
    )
    x = jnp.ones((module.lora_A.shape[1],), dtype=module.lora_A.dtype)
    live_output = module(x)
    live_delta = live_output - module.base(x)
    delta = module.delta_weight()
    if transposed:
        delta = delta.T
    width = delta.shape[0] // 3
    assert isinstance(lora.blocks[1].attn.qkv, eqx.nn.Linear)

    assert isinstance(lora.blocks[0].attn.qkv, mxft.LoRAMergedLinear)
    assert tuple(segment.name for segment in module.projection_segments) == ("q", "v")
    assert jnp.any(jnp.abs(live_delta[:width]) > 0.0)
    assert jnp.allclose(live_delta[width : 2 * width], 0.0)
    assert jnp.any(jnp.abs(live_delta[2 * width :]) > 0.0)
    assert jnp.any(jnp.abs(delta[:width]) > 0.0)
    assert jnp.allclose(delta[width : 2 * width], 0.0)
    assert jnp.any(jnp.abs(delta[2 * width :]) > 0.0)

    assert jnp.allclose(eqx.filter_jit(module)(x), live_output, atol=1e-6)
    merged = module.merge()
    assert jnp.allclose(merged(x), live_output, atol=1e-6)
    assert jnp.allclose(merged.unmerge()(x), live_output, atol=1e-6)


@pytest.mark.parametrize(
    ("apply", "config"),
    [(mxft.apply_lora, mxft.LoRAConfig), (mxft.apply_randlora, mxft.RandLoRAConfig)],
)
def test_separate_query_projection_trains_its_full_width(apply, config):
    key = jr.key(9)
    model = {
        "attn": {"q": eqx.nn.Linear(8, 8, key=key), "k": eqx.nn.Linear(8, 8, key=key)}
    }
    target = mxft.TargetSpec(
        tags_any=("attention.q",), target_kind="projection_segment"
    )
    adapted = apply(model, config(target=target), key=key)
    assert adapted["attn"]["q"].projection_segments == ()
    assert eqx.tree_equal(adapted["attn"]["k"], model["attn"]["k"])


def test_lora_accepts_external_linear_like_targets():
    model = TinyExternalLinearModel()
    lora = mxft.apply_lora(
        model,
        mxft.LoRAConfig(
            rank=1,
            alpha=1.0,
            target=mxft.TargetSpec(include=("qlinear",)),
        ),
        key=jr.PRNGKey(0),
    )

    assert isinstance(lora.qlinear, mxft.LoRALinear)
    assert isinstance(lora.qlinear.base, TinyExternalLinear)
    assert jnp.allclose(model(jnp.ones((3,))), lora(jnp.ones((3,))), atol=1e-6)


def test_lora_fan_in_fan_out_external_linear_merges_in_base_layout():
    model = TinyFanInFanOutLinearModel()
    lora = mxft.apply_lora(
        model,
        mxft.LoRAConfig(
            rank=1,
            alpha=2.0,
            fan_in_fan_out=True,
            target=mxft.TargetSpec(include=("qlinear",)),
        ),
        key=jr.PRNGKey(0),
    )

    assert isinstance(lora.qlinear, mxft.LoRALinear)
    assert lora.qlinear.lora_A.shape == (1, 3)
    assert lora.qlinear.lora_B.shape == (2, 1)
    assert lora.qlinear.delta_weight().shape == model.qlinear.weight.shape

    x = jnp.array([1.0, -2.0, 3.0], dtype=jnp.float32)
    assert jnp.allclose(model(x), lora(x), atol=1e-6)

    trained = eqx.tree_at(
        lambda tree: tree.qlinear.lora_B,
        lora,
        jnp.array([[0.25], [-0.5]], dtype=jnp.float32),
    )
    merged = mxft.merge_lora(trained)

    assert jnp.allclose(trained(x), merged(x), atol=1e-6)
    assert merged.qlinear.base.weight.shape == model.qlinear.weight.shape

    batched = jnp.stack([x, -2 * x]).reshape(1, 2, 3)
    assert jnp.allclose(trained.qlinear(batched), merged.qlinear(batched), atol=1e-6)


def test_lora_config_to_dict_keeps_every_target_field():
    target = mxft.TargetSpec(
        include=("blocks.*",),
        expected_logical_ids=("blocks.0.attn.proj.weight",),
        predicate=mxft.is_linear,
    )

    data = lora_config_to_dict(mxft.LoRAConfig(target=target))

    assert data["target"]["expected_logical_ids"] == ("blocks.0.attn.proj.weight",)
    assert data["target"]["include"] == ("blocks.*",)
    assert data["target"]["predicate"] == "is_linear"
    assert data["target"]["info_predicate"] is None


_SQRT_RANK = {"rank": 3, "alpha": 6.0, "scaling": "alpha_over_sqrt_r"}


@pytest.mark.parametrize(
    "apply, config",
    (
        (mxft.apply_lora, mxft.RsLoRAConfig(rank=3, alpha=6.0)),
        (mxft.apply_lora, mxft.PiSSAConfig(**_SQRT_RANK)),
        (mxft.apply_lora_fa, mxft.LoRAFAConfig(**_SQRT_RANK)),
        (mxft.apply_randlora, mxft.RandLoRAConfig(**_SQRT_RANK)),
        (mxft.apply_dora, mxft.DoRAConfig(**_SQRT_RANK)),
    ),
    ids=("rslora", "pissa", "lora_fa", "randlora", "dora"),
)
def test_sqrt_rank_scaling_traces_under_jit_and_eval_shape(
    tiny_vision_transformer, apply, config
):
    model = apply(tiny_vision_transformer, config, key=jr.PRNGKey(0))
    wrapper = model.blocks[0].attn.proj
    x = jnp.linspace(-1.0, 1.0, 4)

    assert wrapper.scaling == pytest.approx(6.0 / math.sqrt(3))
    eager = wrapper(x)
    jitted = eqx.filter_jit(lambda module, value: module(value))(wrapper, x)
    assert jnp.allclose(jitted, eager, atol=1e-6)

    merged_shape = eqx.filter_eval_shape(mxft.merge_peft, model)
    assert merged_shape.blocks[0].attn.proj.weight.shape == (4, 4)

    peft_only = mxft.TrainableSpec(mode="peft")
    assert mxft.inspect_trainables(model, peft_only).mergeable
    assert mxft.prepare_finetune(model, trainable=peft_only).report.mergeable


FAMILIES = (
    ("LoRA", mxft.apply_lora, mxft.LoRAConfig(rank=2), "lora_B"),
    ("LoRA-FA", mxft.apply_lora_fa, mxft.LoRAFAConfig(rank=2), "lora_fa_B"),
    ("RandLoRA", mxft.apply_randlora, mxft.RandLoRAConfig(), "basis_scales"),
    (
        "FourierFT",
        mxft.apply_fourierft,
        mxft.FourierFTConfig(num_coefficients=2),
        "coefficients_real",
    ),
    ("AdaLoRA", mxft.apply_adalora, mxft.AdaLoRAConfig(rank=2), "singular"),
)


def _adapt_linear(base, family):
    _, apply, config, leaf_name = family
    config = replace(config, target=mxft.TargetSpec(include=("linear.weight",)))
    wrapper = apply({"linear": base}, config, key=jr.PRNGKey(1))["linear"]
    return eqx.tree_at(
        lambda module: getattr(module, leaf_name),
        wrapper,
        jnp.full_like(getattr(wrapper, leaf_name), 0.125),
    )


@pytest.mark.parametrize("family", FAMILIES, ids=lambda family: family[0])
@pytest.mark.parametrize("dtype", (jnp.float32, jnp.bfloat16))
def test_additive_lifecycle_preserves_output_dtype_and_errors(family, dtype):
    base = eqx.nn.Linear(4, 4, key=jr.PRNGKey(0))
    base = jax.tree.map(lambda value: value.astype(dtype), base)
    wrapper = _adapt_linear(base, family)
    x = jnp.asarray([0.5, -1.0, 1.5, -0.25], dtype=dtype)
    expected = wrapper(x)
    merged = wrapper.merge()
    restored = merged.unmerge()
    tolerance = 0.02 if dtype == jnp.bfloat16 else 1e-6

    assert wrapper.unmerge() is wrapper
    assert type(merged) is type(restored) is type(wrapper)
    assert merged.base.weight.dtype == restored.base.weight.dtype == dtype
    assert jnp.allclose(merged(x), expected, atol=tolerance, rtol=tolerance)
    assert jnp.allclose(restored(x), expected, atol=tolerance, rtol=tolerance)
    with pytest.raises(ValueError) as error:
        merged.merge()
    assert str(error.value) == f"{family[0]} module is already merged."


@pytest.mark.parametrize(
    "family",
    [family for family in FAMILIES if family[0] in {"AdaLoRA", "RandLoRA"}],
    ids=lambda family: family[0],
)
def test_factored_adapter_gradients_match_dense_projection(family):
    wrapper = _adapt_linear(eqx.nn.Linear(5, 3, key=jr.key(5)), family)
    x = jr.normal(jr.key(6), (7, 5))
    weights = jr.normal(jr.key(7), (7, 3))

    def loss(w, x, *, dense):
        y = (jax.vmap(w.base)(x) + x @ w.delta_weight().T) if dense else jax.vmap(w)(x)
        return jnp.sum(y * weights)

    grad = jax.jit(jax.grad(loss, (0, 1)), static_argnames="dense")
    expected = grad(wrapper, x, dense=True)
    actual = grad(wrapper, x, dense=False)
    assert eqx.tree_equal(actual, expected, rtol=2e-5, atol=1e-6)


def test_unmergeable_policy_is_checked_before_merged_state():
    wrapper = mxft.LoRALinear(
        eqx.nn.Linear(4, 4, key=jr.PRNGKey(0)),
        rank=2,
        alpha=4.0,
        scaling="alpha_over_r",
        dropout=0.0,
        train_base=False,
        mergeable=False,
        merged=True,
        key=jr.PRNGKey(1),
    )
    with pytest.raises(ValueError) as error:
        wrapper.merge()
    assert str(error.value) == "This LoRA module is not mergeable."


@pytest.mark.parametrize("merged", (False, True))
def test_heterogeneous_lora_bundle_restores_each_family(merged):
    base = {name: eqx.nn.Linear(4, 4, key=jr.PRNGKey(0)) for name, *_ in FAMILIES}
    adapted = {family[0]: _adapt_linear(base[family[0]], family) for family in FAMILIES}
    if merged:
        adapted = mxft.merge_lora(adapted)
    bundle = mxft.extract_lora_delta(adapted)
    loaded = mxft.load_lora_delta(base, bundle)
    x = jnp.ones((4,))

    assert len(bundle.adapter_config["entries"]) == len(FAMILIES)
    for name, wrapper in adapted.items():
        assert type(loaded[name]) is type(wrapper)
        assert loaded[name].merged is merged
        assert jnp.allclose(loaded[name](x), wrapper(x), atol=1e-6)
