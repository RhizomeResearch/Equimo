"""Scale/shift tuning tests."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as mxft
from meristax.core.layers.norm import (
    GRN,
    DyT,
    LayerNorm2d,
    RMSNorm2d,
    SimpleNorm,
    SimpleNorm2d,
)
from meristax.vision.models import VisionTransformer


def test_scale_shift_identity(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    tuned = mxft.apply_scale_shift(
        tiny_vision_transformer,
        mxft.ScaleShiftConfig.safe_default(
            target=mxft.TargetSpec(include=("*.norm", "*.norm1", "*.norm2"))
        ),
    )

    assert jnp.allclose(tiny_vision_transformer(x), tuned(x), atol=1e-6)


def test_scale_shift_paper_init_requires_key(tiny_vision_transformer):
    with pytest.raises(ValueError, match="requires a PRNG key"):
        mxft.apply_scale_shift(
            tiny_vision_transformer,
            mxft.ScaleShiftConfig.paper_lian2022_vit(),
        )


def test_scale_shift_paper_init_uses_small_gaussian(tiny_vision_transformer):
    tuned = mxft.apply_scale_shift(
        tiny_vision_transformer,
        mxft.ScaleShiftConfig.paper_lian2022_vit(),
        key=jr.PRNGKey(0),
    )
    qkv = tuned.blocks[0].attn.qkv.scale_shift

    assert isinstance(tuned.blocks[0].attn.qkv, mxft.ScaleShiftWrapper)
    assert not jnp.array_equal(qkv.scale, jnp.ones_like(qkv.scale))
    assert not jnp.array_equal(qkv.shift, jnp.zeros_like(qkv.shift))
    assert jnp.allclose(jnp.mean(qkv.scale), 1.0, atol=0.08)
    assert jnp.allclose(jnp.mean(qkv.shift), 0.0, atol=0.08)


def test_scale_shift_default_targets_attention_mlp_and_norm(tiny_vision_transformer):
    tuned = mxft.apply_scale_shift(tiny_vision_transformer)

    assert isinstance(tuned.blocks[0].attn.qkv, mxft.ScaleShiftWrapper)
    assert isinstance(tuned.blocks[0].attn.proj, mxft.ScaleShiftWrapper)
    assert isinstance(tuned.blocks[0].mlp.fc1, mxft.ScaleShiftWrapper)
    assert isinstance(tuned.blocks[0].mlp.fc2, mxft.ScaleShiftWrapper)
    assert isinstance(tuned.blocks[0].norm1, mxft.ScaleShiftWrapper)


def test_merge_scale_shift_preserves_linear_outputs_and_removes_wrapper(
    tiny_vision_transformer,
):
    x = jnp.ones((2, 3))
    tuned = mxft.apply_scale_shift(
        tiny_vision_transformer,
        mxft.ScaleShiftConfig(target=mxft.TargetSpec(tags_any=("attention.proj",))),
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

    merged = mxft.merge_scale_shift(tuned)

    assert not isinstance(merged.blocks[0].attn.proj, mxft.ScaleShiftWrapper)
    assert jnp.allclose(tuned(x), merged(x), atol=1e-6)


# The 2-D norms are reached through the default config's "norm" tag. On a map
# whose width equals its channel count, a "feature" axis would scale the width
# without any forward error, so only the apply-time check can catch it.
@pytest.mark.parametrize(
    ("attr", "layer", "target"),
    (
        ("dwconv", None, mxft.TargetSpec(tags_any=("conv",))),
        ("norm", eqx.nn.GroupNorm(2, 4), None),
        ("norm", LayerNorm2d(4), None),
        ("norm", RMSNorm2d(4), None),
        ("norm", SimpleNorm2d(4), None),
    ),
    ids=("Conv2d", "GroupNorm", "LayerNorm2d", "RMSNorm2d", "SimpleNorm2d"),
)
def test_apply_scale_shift_rejects_an_axis_that_contradicts_the_layer_output(
    tiny_convnext_like, attr, layer, target
):
    model = tiny_convnext_like
    if layer is not None:
        model = eqx.tree_at(
            lambda m: getattr(m.stages[0].blocks[0], attr), model, layer
        )
    name = type(getattr(model.stages[0].blocks[0], attr)).__name__
    options = {} if target is None else {"target": target}

    with pytest.raises(
        ValueError, match=f"{name} at stages.0.blocks.0.{attr}, .* 'channel' axis"
    ):
        mxft.apply_scale_shift(model, mxft.ScaleShiftConfig(**options))

    tuned = mxft.apply_scale_shift(
        model, mxft.ScaleShiftConfig(axis="channel", **options)
    )
    wrapped = getattr(tuned.stages[0].blocks[0], attr)
    assert isinstance(wrapped, mxft.ScaleShiftWrapper)
    assert wrapped.scale_shift.axis == "channel"


def _ssf_vit(dim, img_size, patch_size):
    return VisionTransformer(
        img_size=img_size,
        in_channels=3,
        dim=dim,
        patch_size=patch_size,
        num_heads=[2],
        depths=[1],
        num_classes=2,
        key=jr.PRNGKey(0),
    )


# (16, 16, 8): the 2x2 patch grid cannot broadcast against 16 channels.
# (4, 16, 4): the grid width equals the width, where a last-axis scale would
# silently scale grid columns instead of embedding channels.
@pytest.mark.parametrize(
    ("dim", "img_size", "patch_size"), ((16, 16, 8), (4, 16, 4)), ids=str
)
def test_ssf_paper_preset_scales_patch_embedding_channels(dim, img_size, patch_size):
    model = _ssf_vit(dim, img_size, patch_size)
    x = jr.normal(jr.PRNGKey(2), (3, img_size, img_size))

    tuned = mxft.apply_scale_shift(
        model, mxft.ScaleShiftConfig.paper_lian2022_vit(), key=jr.PRNGKey(1)
    )
    wrapper = tuned.patch_embed.proj
    conv = model.patch_embed.proj
    scale, shift = wrapper.scale_shift.scale, wrapper.scale_shift.shift

    assert jnp.all(jnp.isfinite(tuned(x, inference=True)))
    assert wrapper.scale_shift.axis == "channel"
    # SSF's ssf_ada scales each embedding channel of the patch projection.
    assert jnp.allclose(
        wrapper(x), conv(x) * scale[:, None, None] + shift[:, None, None], atol=1e-6
    )


def test_ssf_paper_preset_merges_into_vit():
    model = _ssf_vit(16, 16, 8)
    x = jr.normal(jr.PRNGKey(2), (3, 16, 16))
    tuned = mxft.apply_scale_shift(
        model, mxft.ScaleShiftConfig.paper_lian2022_vit(), key=jr.PRNGKey(1)
    )
    plan = mxft.prepare_finetune(
        tuned, trainable=mxft.TrainableSpec(mode="peft", train_head=False)
    )
    # Stand-in for training: move every scale and shift away from its init.
    tuned = plan.combine(jax.tree.map(lambda leaf: leaf + 0.05, plan.trainable))

    merged = mxft.merge_peft(tuned)

    assert plan.report.mergeable is True
    assert not mxft.iter_scale_shift_wrappers(merged)
    assert jnp.allclose(merged(x, inference=True), tuned(x, inference=True), atol=1e-5)


# Layers are built inside the test: building them at collection costs every
# xdist worker eager compilations it may never use.
_AFFINE_CASES = {
    "Linear-feature": (lambda: eqx.nn.Linear(4, 4, key=jr.PRNGKey(0)), "feature"),
    "LayerNorm-feature": (lambda: eqx.nn.LayerNorm(4), "feature"),
    "RMSNorm-channel": (lambda: eqx.nn.RMSNorm(4), "channel"),
    "DyT-feature": (lambda: DyT(4), "feature"),
    "DyT-channel": (lambda: DyT(4), "channel"),
    "SimpleNorm-feature": (lambda: SimpleNorm(4), "feature"),
    "SimpleNorm-channel": (lambda: SimpleNorm(4), "channel"),
    "Conv2d-channel": (
        lambda: eqx.nn.Conv2d(4, 4, 3, padding=1, key=jr.PRNGKey(0)),
        "channel",
    ),
    "GroupNorm-channel": (lambda: eqx.nn.GroupNorm(2, 4), "channel"),
    "LayerNorm2d-channel": (lambda: LayerNorm2d(4), "channel"),
    "RMSNorm2d-channel": (lambda: RMSNorm2d(4), "channel"),
    "SimpleNorm2d-channel": (lambda: SimpleNorm2d(4), "channel"),
}
_SPATIAL = (eqx.nn.Conv2d, eqx.nn.GroupNorm, LayerNorm2d, RMSNorm2d, SimpleNorm2d)


@pytest.mark.parametrize(
    ("make_base", "axis"), _AFFINE_CASES.values(), ids=_AFFINE_CASES.keys()
)
def test_merge_scale_shift_folds_affine_output_layers(make_base, axis):
    base = make_base()
    x = (
        jnp.linspace(-1.0, 1.0, 4 * 3 * 3).reshape(4, 3, 3)
        if isinstance(base, _SPATIAL)
        else jnp.linspace(-1.0, 1.0, 4)
    )
    has_bias = getattr(base, "bias", None) is not None
    wrapper = mxft.ScaleShiftWrapper(
        base,
        mxft.ScaleShift(
            4,
            axis=axis,
            scale=jnp.asarray([0.5, 1.0, 1.5, 2.0]),
            shift=jnp.asarray([0.1, -0.2, 0.3, 0.0]) * has_bias,
        ),
    )

    merged = mxft.merge_scale_shift({"layer": wrapper})["layer"]

    assert type(merged) is type(base)
    assert jnp.allclose(merged(x), wrapper(x), atol=1e-5)


class _Affine(eqx.Module):
    weight: jax.Array
    bias: jax.Array

    def __call__(self, x):
        return jnp.tanh(x) * self.weight + self.bias


@pytest.mark.parametrize(
    ("make_base", "axis", "shift", "match"),
    (
        (lambda: GRN(4), "channel", 0.0, "register its type"),
        (
            lambda: _Affine(jnp.ones(4), jnp.zeros(4)),
            "feature",
            0.0,
            "register its type",
        ),
        (
            lambda: eqx.nn.Conv2d(4, 4, 1, key=jr.PRNGKey(0)),
            "feature",
            0.0,
            "'channel' axis",
        ),
        (lambda: RMSNorm2d(4), "channel", 1.0, "nonzero shift"),
        (lambda: RMSNorm2d(4, affine=False), "channel", 0.0, "weightless"),
        (lambda: eqx.nn.LayerNorm((2, 4)), "feature", 0.0, "multi-axis"),
    ),
    ids=(
        "GRN",
        "unregistered",
        "conv-feature-axis",
        "shift",
        "weightless",
        "multi-axis",
    ),
)
def test_merge_scale_shift_refuses_layers_it_cannot_fold(make_base, axis, shift, match):
    base = make_base()
    wrapper = mxft.ScaleShiftWrapper(
        base,
        mxft.ScaleShift(4, axis=axis, shift=jnp.full((4,), shift)),
    )

    with pytest.raises(ValueError, match=match):
        mxft.merge_scale_shift(wrapper)


@pytest.mark.parametrize("merge", (mxft.merge_peft, mxft.merge_scale_shift))
@pytest.mark.parametrize(
    "transform", (eqx.filter_eval_shape, lambda f, m: eqx.filter_jit(f)(m))
)
def test_merge_scale_shift_refuses_a_traced_shift_into_a_bias_free_layer(
    merge, transform
):
    base = eqx.nn.Linear(4, 4, use_bias=False, key=jr.PRNGKey(0))
    wrapper = mxft.ScaleShiftWrapper(base, mxft.ScaleShift(4))
    biased = mxft.ScaleShiftWrapper(
        eqx.nn.Linear(4, 4, key=jr.PRNGKey(0)), mxft.ScaleShift(4)
    )

    # Eagerly the zero shift folds; traced, its value is unknown, so it may not.
    assert isinstance(merge(wrapper), eqx.nn.Linear)
    with pytest.raises(ValueError, match="bias-free Linear"):
        transform(merge, wrapper)
    assert isinstance(transform(merge, biased), eqx.nn.Linear)


def test_merge_scale_shift_folds_registered_affine_types():
    class _RegisteredAffine(_Affine):
        pass

    mxft.register_affine_output(_RegisteredAffine, axis="feature")
    base = _RegisteredAffine(jnp.full((4,), 2.0), jnp.ones(4))
    wrapper = mxft.ScaleShiftWrapper(
        base, mxft.ScaleShift(4, scale=jnp.full((4,), 3.0), shift=jnp.ones(4))
    )
    x = jnp.linspace(-1.0, 1.0, 4)

    merged = mxft.merge_scale_shift({"layer": wrapper})["layer"]

    assert jnp.allclose(merged.weight, 6.0)
    assert jnp.allclose(merged(x), wrapper(x), atol=1e-6)


def test_merge_scale_shift_preserves_layer_norm_outputs(tiny_vision_transformer):
    x = jnp.ones((2, 3))
    tuned = mxft.apply_scale_shift(
        tiny_vision_transformer,
        mxft.ScaleShiftConfig(target=mxft.TargetSpec(include=("*.norm",))),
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

    merged = mxft.merge_scale_shift(tuned)

    assert not isinstance(merged.norm, mxft.ScaleShiftWrapper)
    assert jnp.allclose(tuned(x), merged(x), atol=1e-6)


def test_merge_scale_shift_rejects_non_mergeable_wrappers(tiny_vision_transformer):
    tuned = mxft.apply_scale_shift(
        tiny_vision_transformer,
        mxft.ScaleShiftConfig(
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
            mergeable=False,
        ),
    )

    with pytest.raises(ValueError, match="not mergeable"):
        mxft.merge_scale_shift(tuned)


def test_scale_shift_channel_axis_and_convnet_preset():
    config = mxft.ScaleShiftConfig.convnet()
    transform = mxft.ScaleShift(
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
    tuned = mxft.apply_scale_shift(
        tiny_vision_transformer,
        mxft.ScaleShiftConfig(target=mxft.TargetSpec(include=("*.norm",))),
    )
    plan = mxft.prepare_finetune(
        tuned,
        trainable=mxft.TrainableSpec(mode="peft", method_name="scale_shift"),
    )

    assert plan.trainable.norm.scale_shift.scale is not None
    assert plan.trainable.norm.base.weight is None
    assert "scale_shift_no_decay" in plan.report.trainable_by_label


def test_scale_shift_keeps_activation_dtype():
    transform = mxft.ScaleShift(3)
    x = jnp.ones((2, 3), dtype=jnp.bfloat16)

    assert transform(x).dtype == jnp.bfloat16
