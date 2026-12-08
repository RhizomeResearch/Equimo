"""Scale/shift tuning tests."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as eqft
from meristax.core.layers.norm import (
    GRN,
    DyT,
    LayerNorm2d,
    RMSNorm2d,
    SimpleNorm,
    SimpleNorm2d,
)


def test_scale_shift_identity(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    tuned = eqft.apply_scale_shift(
        tiny_vision_transformer,
        eqft.ScaleShiftConfig.safe_default(
            target=eqft.TargetSpec(include=("*.norm", "*.norm1", "*.norm2"))
        ),
    )

    assert jnp.allclose(tiny_vision_transformer(x), tuned(x), atol=1e-6)


def test_scale_shift_paper_init_requires_key(tiny_vision_transformer):
    with pytest.raises(ValueError, match="requires a PRNG key"):
        eqft.apply_scale_shift(
            tiny_vision_transformer,
            eqft.ScaleShiftConfig.paper_lian2022_vit(),
        )


def test_scale_shift_paper_init_uses_small_gaussian(tiny_vision_transformer):
    tuned = eqft.apply_scale_shift(
        tiny_vision_transformer,
        eqft.ScaleShiftConfig.paper_lian2022_vit(),
        key=jr.PRNGKey(0),
    )
    qkv = tuned.blocks[0].attn.qkv.scale_shift

    assert isinstance(tuned.blocks[0].attn.qkv, eqft.ScaleShiftWrapper)
    assert not jnp.array_equal(qkv.scale, jnp.ones_like(qkv.scale))
    assert not jnp.array_equal(qkv.shift, jnp.zeros_like(qkv.shift))
    assert jnp.allclose(jnp.mean(qkv.scale), 1.0, atol=0.08)
    assert jnp.allclose(jnp.mean(qkv.shift), 0.0, atol=0.08)


def test_scale_shift_default_targets_attention_mlp_and_norm(tiny_vision_transformer):
    tuned = eqft.apply_scale_shift(tiny_vision_transformer)

    assert isinstance(tuned.blocks[0].attn.qkv, eqft.ScaleShiftWrapper)
    assert isinstance(tuned.blocks[0].attn.proj, eqft.ScaleShiftWrapper)
    assert isinstance(tuned.blocks[0].mlp.fc1, eqft.ScaleShiftWrapper)
    assert isinstance(tuned.blocks[0].mlp.fc2, eqft.ScaleShiftWrapper)
    assert isinstance(tuned.blocks[0].norm1, eqft.ScaleShiftWrapper)


def test_merge_scale_shift_preserves_linear_outputs_and_removes_wrapper(
    tiny_vision_transformer,
):
    x = jnp.ones((2, 3))
    tuned = eqft.apply_scale_shift(
        tiny_vision_transformer,
        eqft.ScaleShiftConfig(target=eqft.TargetSpec(tags_any=("attention.proj",))),
    )
    tuned = eqx.tree_at(
        lambda model: (
            model.blocks[0].attn.proj.scale_shift.scale,
            model.blocks[0].attn.proj.scale_shift.shift,
        ),
        tuned,
        (
            jnp.asarray([0.5, 1.0, 1.5, 2.0]),
            jnp.asarray([0.1, -0.2, 0.3, -0.4]),
        ),
    )

    merged = eqft.merge_scale_shift(tuned)

    assert not isinstance(merged.blocks[0].attn.proj, eqft.ScaleShiftWrapper)
    assert jnp.allclose(tuned(x), merged(x), atol=1e-6)


def test_merge_scale_shift_refuses_a_feature_axis_on_conv_outputs(tiny_convnext_like):
    tuned = eqft.apply_scale_shift(
        tiny_convnext_like,
        eqft.ScaleShiftConfig(target=eqft.TargetSpec(tags_any=("conv",))),
    )

    with pytest.raises(ValueError, match="lie on the 'channel' axis"):
        eqft.merge_scale_shift(tuned)


def _affine_cases():
    key = jr.PRNGKey(0)
    vector = jnp.linspace(-1.0, 1.0, 4)
    image = jnp.linspace(-1.0, 1.0, 4 * 3 * 3).reshape(4, 3, 3)
    return (
        (eqx.nn.Linear(4, 4, key=key), "feature", vector),
        (eqx.nn.LayerNorm(4), "feature", vector),
        (eqx.nn.RMSNorm(4), "channel", vector),
        (DyT(4), "feature", vector),
        (DyT(4), "channel", vector),
        (SimpleNorm(4), "feature", vector),
        (SimpleNorm(4), "channel", vector),
        (eqx.nn.Conv2d(4, 4, 3, padding=1, key=key), "channel", image),
        (eqx.nn.GroupNorm(2, 4), "channel", image),
        (LayerNorm2d(4), "channel", image),
        (RMSNorm2d(4), "channel", image),
        (SimpleNorm2d(4), "channel", image),
    )


@pytest.mark.parametrize(
    ("base", "axis", "x"),
    _affine_cases(),
    ids=lambda value: type(value).__name__ if isinstance(value, eqx.Module) else "",
)
def test_merge_scale_shift_folds_affine_output_layers(base, axis, x):
    has_bias = getattr(base, "bias", None) is not None
    wrapper = eqft.ScaleShiftWrapper(
        base,
        eqft.ScaleShift(
            4,
            axis=axis,
            scale=jnp.asarray([0.5, 1.0, 1.5, 2.0]),
            shift=jnp.asarray([0.1, -0.2, 0.3, 0.0]) * has_bias,
        ),
    )

    merged = eqft.merge_scale_shift({"layer": wrapper})["layer"]

    assert type(merged) is type(base)
    assert jnp.allclose(merged(x), wrapper(x), atol=1e-5)


class _Affine(eqx.Module):
    weight: jax.Array
    bias: jax.Array

    def __call__(self, x):
        return jnp.tanh(x) * self.weight + self.bias


@pytest.mark.parametrize(
    ("base", "axis", "shift", "match"),
    (
        (GRN(4), "channel", 0.0, "register its type"),
        (_Affine(jnp.ones(4), jnp.zeros(4)), "feature", 0.0, "register its type"),
        (eqx.nn.Conv2d(4, 4, 1, key=jr.PRNGKey(0)), "feature", 0.0, "'channel' axis"),
        (RMSNorm2d(4), "channel", 1.0, "nonzero shift"),
        (RMSNorm2d(4, affine=False), "channel", 0.0, "weightless"),
        (eqx.nn.LayerNorm((2, 4)), "feature", 0.0, "multi-axis"),
    ),
)
def test_merge_scale_shift_refuses_layers_it_cannot_fold(base, axis, shift, match):
    wrapper = eqft.ScaleShiftWrapper(
        base,
        eqft.ScaleShift(4, axis=axis, shift=jnp.full((4,), shift)),
    )

    with pytest.raises(ValueError, match=match):
        eqft.merge_scale_shift(wrapper)


@pytest.mark.parametrize("merge", (eqft.merge_peft, eqft.merge_scale_shift))
@pytest.mark.parametrize(
    "transform", (eqx.filter_eval_shape, lambda f, m: eqx.filter_jit(f)(m))
)
def test_merge_scale_shift_refuses_a_traced_shift_into_a_bias_free_layer(
    merge, transform
):
    base = eqx.nn.Linear(4, 4, use_bias=False, key=jr.PRNGKey(0))
    wrapper = eqft.ScaleShiftWrapper(base, eqft.ScaleShift(4))
    biased = eqft.ScaleShiftWrapper(
        eqx.nn.Linear(4, 4, key=jr.PRNGKey(0)), eqft.ScaleShift(4)
    )

    # Eagerly the zero shift folds; traced, its value is unknown, so it may not.
    assert isinstance(merge(wrapper), eqx.nn.Linear)
    with pytest.raises(ValueError, match="bias-free Linear"):
        transform(merge, wrapper)
    assert isinstance(transform(merge, biased), eqx.nn.Linear)


def test_merge_scale_shift_folds_registered_affine_types():
    class _RegisteredAffine(_Affine):
        pass

    eqft.register_affine_output(_RegisteredAffine, axis="feature")
    base = _RegisteredAffine(jnp.full((4,), 2.0), jnp.ones(4))
    wrapper = eqft.ScaleShiftWrapper(
        base, eqft.ScaleShift(4, scale=jnp.full((4,), 3.0), shift=jnp.ones(4))
    )
    x = jnp.linspace(-1.0, 1.0, 4)

    merged = eqft.merge_scale_shift({"layer": wrapper})["layer"]

    assert jnp.allclose(merged.weight, 6.0)
    assert jnp.allclose(merged(x), wrapper(x), atol=1e-6)


def test_merge_scale_shift_preserves_layer_norm_outputs(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    tuned = eqft.apply_scale_shift(
        tiny_vision_transformer,
        eqft.ScaleShiftConfig(target=eqft.TargetSpec(include=("*.norm",))),
    )
    tuned = eqx.tree_at(
        lambda model: (
            model.norm.scale_shift.scale,
            model.norm.scale_shift.shift,
        ),
        tuned,
        (
            jnp.asarray([0.5, 1.0, 1.5, 2.0]),
            jnp.asarray([0.1, -0.2, 0.3, -0.4]),
        ),
    )

    merged = eqft.merge_scale_shift(tuned)

    assert not isinstance(merged.norm, eqft.ScaleShiftWrapper)
    assert jnp.allclose(tuned(x), merged(x), atol=1e-6)


def test_merge_scale_shift_rejects_non_mergeable_wrappers(tiny_vision_transformer):
    tuned = eqft.apply_scale_shift(
        tiny_vision_transformer,
        eqft.ScaleShiftConfig(
            target=eqft.TargetSpec(tags_any=("attention.proj",)),
            mergeable=False,
        ),
    )

    with pytest.raises(ValueError, match="not mergeable"):
        eqft.merge_scale_shift(tuned)


def test_scale_shift_channel_axis_and_convnet_preset():
    config = eqft.ScaleShiftConfig.convnet()
    transform = eqft.ScaleShift(
        3,
        axis="channel",
        scale=jnp.asarray([1.0, 2.0, 3.0]),
        shift=jnp.asarray([0.0, 1.0, 2.0]),
    )
    x = jnp.ones((3, 2, 2))

    y = transform(x)

    assert config.axis == "channel"
    assert config.target.tags_any == ("conv", "stage.block", "norm")
    assert jnp.array_equal(y[:, 0, 0], jnp.asarray([1.0, 3.0, 5.0]))


def test_scale_shift_labels(tiny_vision_transformer):
    tuned = eqft.apply_scale_shift(
        tiny_vision_transformer,
        eqft.ScaleShiftConfig(target=eqft.TargetSpec(include=("*.norm",))),
    )
    plan = eqft.prepare_finetune(
        tuned,
        trainable=eqft.TrainableSpec(mode="peft", method_name="scale_shift"),
    )

    assert plan.trainable.norm.scale_shift.scale is not None
    assert plan.trainable.norm.base.weight is None
    assert "scale_shift_no_decay" in plan.report.trainable_by_label


def test_scale_shift_keeps_activation_dtype():
    transform = eqft.ScaleShift(3)
    x = jnp.ones((2, 3), dtype=jnp.bfloat16)

    assert transform(x).dtype == jnp.bfloat16
