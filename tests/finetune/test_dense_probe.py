"""Reusable classification and spatial linear-probe tests."""

from __future__ import annotations

import hashlib
from dataclasses import asdict

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as mxft
from finetune.fixtures import TinyVisionTransformer
from meristax.serialization import inspect_checkpoint, load_weights, save_model
from support.init_stats import assert_normal


class SpatialTinyVisionTransformer(TinyVisionTransformer):
    """Tiny transformer with an exact rectangular patch-grid contract."""

    def feature_metadata(self, x, *, endpoint, endpoint_options):
        del endpoint, endpoint_options
        grid_h, grid_w = 2, 3
        if x.shape[0] != grid_h * grid_w:
            raise ValueError("expected six row-major patch vectors")
        return {
            "input_size": (4, 6),
            "patch_size": (2, 2),
            "patch_padding": (0, 0),
            "grid_size": (grid_h, grid_w),
            "prefix_tokens": ("cls",),
            "tokens_include_prefix": True,
            "endpoint_normalization": "encoder_final_norm",
        }


class ChannelFirstFeatures(eqx.Module):
    def features(self, x):
        return x


def _token_spec() -> mxft.FeatureSpec:
    return mxft.FeatureSpec(
        "features",
        "BNC",
        "patches",
        None,
        return_metadata=True,
    )


def _map_spec() -> mxft.FeatureSpec:
    return mxft.FeatureSpec(
        "features",
        "BCHW",
        "all",
        None,
        return_metadata=True,
    )


def _backbone(key) -> SpatialTinyVisionTransformer:
    return SpatialTinyVisionTransformer(
        dim=4,
        hidden_dim=8,
        depth=4,
        patch_features=3,
        num_patches=6,
        num_classes=2,
        key=key,
    )


def _classification_probe(key):
    return mxft.make_linear_probe(
        _backbone(key),
        in_features=4,
        out_features=3,
        key=jr.fold_in(key, 1),
        feature_spec=mxft.FeatureSpec("features", "BNC", "cls", None),
    )


def _dense_probe(key):
    return mxft.vision.make_dense_probe(
        _backbone(key),
        in_features=4,
        out_features=3,
        key=jr.fold_in(key, 2),
        feature_spec=_token_spec(),
    )


def _input():
    return jnp.arange(18, dtype=jnp.float32).reshape(6, 3) / 10


def _array_paths(tree):
    return {
        jax.tree_util.keystr(path): leaf
        for path, leaf in jax.tree_util.tree_leaves_with_path(tree)
        if eqx.is_array(leaf)
    }


def _gradient_step(model, x, trainable):
    plan = mxft.prepare_finetune(model, trainable=trainable)

    def loss(trainable_tree):
        candidate = eqx.combine(trainable_tree, plan.frozen)
        return jnp.mean(jnp.square(candidate(x)))

    gradients = eqx.filter_grad(loss)(plan.trainable)
    updates = jax.tree.map(
        lambda gradient: None if gradient is None else -0.01 * gradient,
        gradients,
    )
    return eqx.combine(eqx.apply_updates(plan.trainable, updates), plan.frozen)


def _model_config(kind, spec, *, out_features=3):
    return {
        "wrapper": kind,
        "backbone": {
            "type": "SpatialTinyVisionTransformer",
            "dim": 4,
            "hidden_dim": 8,
            "depth": 4,
            "patch_features": 3,
            "num_patches": 6,
            "num_classes": 2,
        },
        "feature_spec": asdict(spec),
        "head": {
            "in_features": 4,
            "out_features": out_features,
            "bias": True,
            "weight_init": "normal_0.01",
            "bias_init": 0.0,
        },
        "output_layout": "C" if kind == "linear_probe" else "CHW",
    }


def test_dense_probe_token_projection_matches_every_patch():
    head = mxft.LinearHead(2, 3, key=jr.PRNGKey(0))
    head = eqx.tree_at(
        lambda module: (module.linear.weight, module.linear.bias),
        head,
        (
            jnp.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]]),
            jnp.asarray([0.5, -0.5, 1.0]),
        ),
    )

    class CoordinateFeatures(eqx.Module):
        num_prefix_tokens: int = eqx.field(static=True, default=2)

        def features(self, x):
            prefix = jnp.full((2, 2), -100, dtype=x.dtype)
            tokens = jnp.stack((x.reshape(-1), x.reshape(-1) + 10), axis=-1)
            return jnp.concatenate((prefix, tokens), axis=0)

        def feature_metadata(self, x, *, endpoint, endpoint_options):
            del endpoint, endpoint_options
            return {
                "grid_size": x.shape,
                "prefix_tokens": ("cls", "register_0"),
                "tokens_include_prefix": True,
            }

    probe = mxft.vision.make_dense_probe(
        CoordinateFeatures(),
        in_features=2,
        out_features=3,
        key=jr.PRNGKey(1),
        feature_spec=_token_spec(),
        head=head,
    )
    coordinates = jnp.arange(6, dtype=jnp.float32).reshape(2, 3)

    logits = probe(coordinates)
    token_features = jnp.stack(
        (coordinates.reshape(-1), coordinates.reshape(-1) + 10), axis=-1
    )
    expected = token_features @ head.linear.weight.T + head.linear.bias
    expected = jnp.moveaxis(expected.reshape(2, 3, 3), -1, 0)

    assert logits.shape == (3, 2, 3)
    assert jnp.array_equal(logits, expected)


def test_dense_probe_projects_channel_first_features():
    head = mxft.LinearHead(2, 2, key=jr.PRNGKey(2))
    head = eqx.tree_at(
        lambda module: (module.linear.weight, module.linear.bias),
        head,
        (jnp.asarray([[2.0, 0.0], [0.0, -1.0]]), jnp.asarray([1.0, 3.0])),
    )
    probe = mxft.vision.make_dense_probe(
        ChannelFirstFeatures(),
        in_features=2,
        out_features=2,
        key=jr.PRNGKey(3),
        feature_spec=_map_spec(),
        head=head,
    )
    features = jnp.arange(12, dtype=jnp.float32).reshape(2, 2, 3)

    logits = probe(features)

    assert logits.shape == (2, 2, 3)
    assert jnp.array_equal(logits[0], 2 * features[0] + 1)
    assert jnp.array_equal(logits[1], -features[1] + 3)


@pytest.mark.parametrize(
    ("spec", "message"),
    (
        (mxft.FeatureSpec("features", "BNC", "patches", None), "metadata"),
        (
            mxft.FeatureSpec(
                "features", "BNC", "patches", "mean_patch", return_metadata=True
            ),
            "unpooled",
        ),
        (
            mxft.FeatureSpec("features", "BNC", "all", None, return_metadata=True),
            "BNC patches",
        ),
        (
            mxft.FeatureSpec(
                "features",
                "BNC",
                "patches",
                None,
                layer_aggregation={"method": "separate"},
                return_metadata=True,
            ),
            "separate",
        ),
    ),
)
def test_dense_probe_rejects_incompatible_feature_specs(spec, message):
    with pytest.raises(ValueError, match=message):
        mxft.vision.make_dense_probe(
            ChannelFirstFeatures(),
            in_features=2,
            out_features=3,
            key=jr.PRNGKey(4),
            feature_spec=spec,
        )


@pytest.mark.parametrize(
    "make_probe",
    [mxft.make_linear_probe, mxft.vision.make_dense_probe],
    ids=["linear", "dense"],
)
def test_probes_draw_their_head_as_dinov2_and_dinov3_linear_evaluation(make_probe):
    probe = make_probe(
        _backbone(jr.PRNGKey(3)),
        in_features=256,
        out_features=64,
        key=jr.PRNGKey(4),
        feature_spec=_token_spec(),
    )

    # Classifier: weight.normal_(mean=0.0, std=0.01) and bias.zero_()
    # (facebookresearch/dinov2 @ 7764ea0 dinov2/eval/linear.py:195-197).
    # Segmentation: DINOv2's BNHead keeps mmseg's conv_seg init Normal(std=0.01)
    # with a zero bias (open-mmlab/mmsegmentation v0.27.0
    # mmseg/models/decode_heads/decode_head.py:72-73; mmcv v1.5.0
    # mmcv/cnn/utils/weight_init.py:134), as DINOv3's LinearHead does
    # (facebookresearch/dinov3 @ 6876159
    # dinov3/eval/segmentation/models/heads/linear_head.py:32-33).
    assert_normal(probe.head.linear.weight, 0.01)
    assert not jnp.any(probe.head.linear.bias)


@pytest.mark.parametrize(
    ("head_features", "message"),
    (((5, 3), "input-feature mismatch"), ((4, 2), "output-feature mismatch")),
)
def test_make_dense_probe_rejects_head_dimension_mismatch(head_features, message):
    head = mxft.LinearHead(*head_features, key=jr.PRNGKey(5))
    with pytest.raises(ValueError, match=message):
        mxft.vision.make_dense_probe(
            _backbone(jr.PRNGKey(7)),
            in_features=4,
            out_features=3,
            key=jr.PRNGKey(8),
            feature_spec=_token_spec(),
            head=head,
        )


@pytest.mark.parametrize(
    ("feature_width", "include_grid", "message"),
    ((5, True, "feature-width mismatch"), (4, False, "patch-grid metadata")),
)
def test_dense_probe_rejects_runtime_feature_contract_mismatch(
    feature_width, include_grid, message
):
    class ContractFeatures(eqx.Module):
        num_prefix_tokens: int = eqx.field(static=True, default=0)

        def features(self, x):
            return jnp.ones((6, feature_width), dtype=x.dtype)

        def feature_metadata(self, x, *, endpoint, endpoint_options):
            del x, endpoint, endpoint_options
            metadata = {"tokens_include_prefix": False}
            return metadata | ({"grid_size": (2, 3)} if include_grid else {})

    probe = mxft.vision.make_dense_probe(
        ContractFeatures(),
        in_features=4,
        out_features=3,
        key=jr.PRNGKey(8),
        feature_spec=_token_spec(),
    )

    with pytest.raises(ValueError, match=message):
        probe(jnp.ones((1,), dtype=jnp.float32))


def test_dense_probe_supports_deterministic_jit_vmap_and_gradients():
    probe = _dense_probe(jr.PRNGKey(9))
    x = _input()

    eager = probe(x)
    compiled = eqx.filter_jit(probe)(x)
    batched = eqx.filter_jit(lambda model, batch: jax.vmap(model)(batch))(
        probe, jnp.stack((x, x + 1))
    )
    gradient = jax.grad(lambda value: jnp.sum(probe(value)))(x)

    assert eager.shape == (3, 2, 3)
    assert eager.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(eager))
    # jit may reorder a matmul's operands, which changes the summation order and
    # so the rounding; how much depends on the CPU.
    assert jnp.allclose(compiled, eager, rtol=1e-4, atol=1e-6)
    assert batched.shape == (2, 3, 2, 3)
    assert gradient.shape == x.shape
    assert jnp.all(jnp.isfinite(gradient))


def test_dense_probe_preserves_homogeneous_bfloat16():
    probe = jax.tree.map(
        lambda leaf: leaf.astype(jnp.bfloat16) if eqx.is_inexact_array(leaf) else leaf,
        _dense_probe(jr.PRNGKey(10)),
    )

    logits = probe(_input().astype(jnp.bfloat16))

    assert logits.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(logits))


@pytest.mark.parametrize("factory", (_classification_probe, _dense_probe))
def test_probe_head_only_update_preserves_backbone_bitwise(factory):
    probe = factory(jr.PRNGKey(11))
    before = _array_paths(probe)

    updated = _gradient_step(probe, _input(), mxft.TrainableSpec(mode="head"))
    after = _array_paths(updated)

    assert not jnp.array_equal(
        before[".head.linear.weight"], after[".head.linear.weight"]
    )
    for path, value in before.items():
        if path.startswith(".backbone"):
            assert jnp.array_equal(value, after[path]), path


@pytest.mark.parametrize("factory", (_classification_probe, _dense_probe))
def test_probe_explicit_two_block_update_changes_only_selected_subtrees(factory):
    probe = factory(jr.PRNGKey(12))
    before = _array_paths(probe)
    spec = mxft.TrainableSpec(
        mode="surgical",
        target=mxft.TargetSpec(
            include=("head", "backbone.blocks.2", "backbone.blocks.3")
        ),
    )

    updated = _gradient_step(probe, _input(), spec)
    after = _array_paths(updated)
    changed = {
        path for path in before if not jnp.array_equal(before[path], after[path])
    }

    assert any(path.startswith(".head") for path in changed)
    assert any(path.startswith(".backbone.blocks[2]") for path in changed)
    assert any(path.startswith(".backbone.blocks[3]") for path in changed)
    assert all(
        path.startswith((".head", ".backbone.blocks[2]", ".backbone.blocks[3]"))
        for path in changed
    )


# Compression is a save_model option independent of the probe kind, so each kind
# covers one archive format.
@pytest.mark.parametrize(
    ("kind", "factory", "compression"),
    (
        ("linear_probe", _classification_probe, False),
        ("dense_probe", _dense_probe, True),
    ),
)
@pytest.mark.parametrize("selection", ("head", "last_two_blocks"))
def test_probe_checkpoint_roundtrip_before_and_after_update(
    tmp_path, kind, factory, compression, selection
):
    original = factory(jr.PRNGKey(13))
    spec = original.feature_spec
    config = _model_config(kind, spec)
    trainable = (
        mxft.TrainableSpec(mode="head")
        if selection == "head"
        else mxft.TrainableSpec(
            mode="surgical",
            target=mxft.TargetSpec(
                include=("head", "backbone.blocks.2", "backbone.blocks.3")
            ),
        )
    )
    plan = mxft.prepare_finetune(original, trainable=trainable)
    base_path = save_model(
        tmp_path / "base", original.backbone, {"backbone": config["backbone"]}
    )
    config.update(
        base_checkpoint_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(),
        trainability_report=plan.report.to_dict(),
        evaluated_parameter_view="optimizer",
    )
    trained = _gradient_step(original, _input(), trainable)

    for name, model in (("initialized", original), ("trained", trained)):
        path = tmp_path / name
        saved = save_model(path, model, config, compression=compression)
        inspected = inspect_checkpoint(
            saved,
            model=model,
            expected_model_config=config,
        )
        template = factory(jr.PRNGKey(99))
        template_logits = template(_input())
        loaded = load_weights(
            template,
            path=saved,
            expected_model_config=config,
        )

        assert inspected.verified is True
        assert inspected.model_class is not None
        assert not jnp.array_equal(template_logits, model(_input()))
        assert jnp.array_equal(loaded(_input()), model(_input()))
        assert loaded.head.linear.in_features == 4
        assert loaded.head.linear.out_features == 3
        mxft.validate_plan(
            mxft.prepare_finetune(loaded, trainable=trainable),
            expected_fingerprint=plan.report.plan_fingerprint,
        )
        if name == "trained":
            assert jnp.array_equal(
                _gradient_step(loaded, _input(), trainable)(_input()),
                _gradient_step(model, _input(), trainable)(_input()),
            )

    changed_config = _model_config(kind, spec, out_features=4)
    with pytest.raises(ValueError, match="model_config mismatch"):
        inspect_checkpoint(
            tmp_path / ("initialized.tar.lz4" if compression else "initialized"),
            model=original,
            expected_model_config=changed_config,
        )
