"""Contracts of ``models/_conversion.py``, which every converter writes through."""

import hashlib
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from models._conversion import (
    Tolerance,
    checkpoint_digests,
    checkpoint_files,
    fill_template,
    save_converted,
    variant_config,
)

from meristax import from_pretrained
from meristax.catalog import ModelInput
from meristax.serialization import inspect_checkpoint
from meristax.vision.models.convnext import _CONVNEXT_REGISTRY, ConvNeXt

VARIANT = "convnext_atto"
IMAGE = jr.normal(jr.PRNGKey(1), (3, 32, 32))


def tiny_config(act_layer="exactgelu"):
    return variant_config(
        _CONVNEXT_REGISTRY,
        VARIANT,
        depths=[1, 1, 1, 1],
        dims=[8, 16, 32, 64],
        num_classes=3,
        act_layer=act_layer,
        # Without the near-zero layer scale, the activation changes outputs.
        layer_scale_init_value=None,
    )


def classify(model):
    return model(IMAGE, inference=True)


def test_variant_config_is_json_with_dtype_names():
    registry = {"tiny": ({"dtype": jnp.bfloat16, "dims": (8, 16)}, {"depth": 2})}

    config = variant_config(registry, "tiny", depth=3)

    assert config == {"dtype": "bfloat16", "dims": [8, 16], "depth": 3}


def test_variant_config_rejects_a_class_that_is_not_a_dtype():
    registry = {"tiny": ({"norm_layer": eqx.nn.LayerNorm}, {})}

    with pytest.raises(TypeError, match="'norm_layer'.*LayerNorm"):
        variant_config(registry, "tiny")


def test_fill_template_converts_each_leaf_from_its_upstream_tensor():
    template = {
        "conv": eqx.filter_eval_shape(eqx.nn.Conv2d, 2, 3, 1, key=jr.PRNGKey(0)),
        "token": jax.ShapeDtypeStruct((4,), jnp.float32),
    }
    weight = np.arange(6, dtype=np.float32).reshape(3, 2, 1, 1)
    state = {
        "conv.weight": weight,
        "conv.bias": np.ones(3, np.float32),
        "token": np.full((1, 4), 2.0, np.float32),
        "buffer": np.zeros(2, np.float32),
    }

    model, filled = fill_template(
        template,
        state,
        {},
        {"conv.bias": ["after", 2]},
        {"token": 0},
        accounted={"buffer"},
    )

    np.testing.assert_array_equal(model["conv"].weight, weight)
    np.testing.assert_array_equal(model["conv"].bias, np.ones((3, 1, 1)))
    np.testing.assert_array_equal(model["token"], np.full(4, 2.0))
    assert filled == {
        "conv.weight": "['conv'].weight",
        "conv.bias": "['conv'].bias",
        "token": "['token']",
    }
    with pytest.raises(ValueError, match=r"fill no parameter: \['buffer'\]"):
        fill_template(template, state, {}, {"conv.bias": ["after", 2]}, {"token": 0})
    with pytest.raises(ValueError, match="has shape"):
        fill_template(template, state, {}, {}, {"token": 0}, accounted={"buffer"})
    with pytest.raises(ValueError, match="No upstream tensor 'token'"):
        fill_template(
            template,
            {k: v for k, v in state.items() if k != "token"},
            {},
            {"conv.bias": ["after", 2]},
            {},
            accounted={"buffer"},
        )


def test_save_converted_publishes_a_checkpoint_that_rebuilds_the_model(tmp_path):
    config = tiny_config()
    model = ConvNeXt(**config, key=jr.PRNGKey(0))
    expected = np.asarray(classify(model))
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"vocabulary")
    output_dir = tmp_path / "converted"

    path = save_converted(
        output_dir,
        VARIANT,
        model,
        config,
        provenance={"upstream_repo": "org/name"},
        probe=classify,
        outputs=expected,
        companion_files={"sentencepiece.model": tokenizer},
    )

    assert path == output_dir / VARIANT
    assert [entry.name for entry in output_dir.iterdir()] == [VARIANT]
    assert (path / "sentencepiece.model").read_bytes() == b"vocabulary"
    info = inspect_checkpoint(path)
    assert (info.variant, info.provenance) == (VARIANT, {"upstream_repo": "org/name"})
    assert info.model_config == config
    assert info.input_spec == {}
    np.testing.assert_array_equal(classify(from_pretrained(path)), expected)
    # The model is consumed so that it never coexists with its rebuilt copy.
    assert all(
        leaf.is_deleted()
        for leaf in jax.tree.leaves(model)
        if isinstance(leaf, jax.Array)
    )


def test_save_converted_records_the_inputs_the_catalog_lists(tmp_path, monkeypatch):
    image = ModelInput("x", (3, 32, 32), ("channels", "height", "width"), "float32", "")
    listed = SimpleNamespace(variant=VARIANT, inputs=(image,))
    monkeypatch.setattr("meristax.catalog.list_models", lambda: (listed,))
    config = tiny_config()
    model = ConvNeXt(**config, key=jr.PRNGKey(0))

    path = save_converted(
        tmp_path,
        VARIANT,
        model,
        config,
        provenance={},
        probe=classify,
        outputs=classify(model),
    )

    assert inspect_checkpoint(path).input_spec == {
        "inputs": [
            {
                "name": "x",
                "shape": [3, 32, 32],
                "axes": ["channels", "height", "width"],
                "dtype": "float32",
                "description": "",
            }
        ]
    }


def test_save_converted_rejects_a_config_that_computes_differently(tmp_path):
    model = ConvNeXt(**tiny_config(), key=jr.PRNGKey(0))

    with pytest.raises(ValueError, match="output 0 .* off by up to .*model_config"):
        save_converted(
            tmp_path,
            VARIANT,
            model,
            tiny_config(act_layer="gelu"),
            provenance={},
            probe=classify,
            outputs=classify(model),
        )

    assert list(tmp_path.iterdir()) == []


def test_save_converted_replaces_the_staging_of_an_interrupted_run(tmp_path):
    stale = tmp_path / f".{VARIANT}.partial"
    stale.mkdir()
    (stale / "model.safetensors").write_bytes(b"truncated")
    model = ConvNeXt(**tiny_config(), key=jr.PRNGKey(0))

    save_converted(
        tmp_path,
        VARIANT,
        model,
        tiny_config(),
        provenance={},
        probe=classify,
        outputs=classify(model),
    )

    assert [entry.name for entry in tmp_path.iterdir()] == [VARIANT]


def test_save_converted_never_replaces_a_conversion(tmp_path):
    (tmp_path / VARIANT).mkdir()
    model = ConvNeXt(**tiny_config(), key=jr.PRNGKey(0))

    with pytest.raises(FileExistsError, match="delete it"):
        save_converted(
            tmp_path,
            VARIANT,
            model,
            tiny_config(),
            provenance={},
            probe=classify,
            outputs=classify(model),
        )

    assert list((tmp_path / VARIANT).iterdir()) == []


def test_checkpoint_digests_cover_only_checkpoint_files(tmp_path):
    config = tiny_config()
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"vocabulary")
    model = ConvNeXt(**config, key=jr.PRNGKey(0))
    path = save_converted(
        tmp_path / "converted",
        VARIANT,
        model,
        config,
        provenance={},
        probe=classify,
        outputs=classify(model),
        companion_files={"sentencepiece.model": tokenizer},
    )

    assert checkpoint_files(path) == ["config.json", "model.safetensors"]
    assert checkpoint_digests(path) == {
        name: hashlib.sha256((path / name).read_bytes()).hexdigest()
        for name in ("config.json", "model.safetensors")
    }


@pytest.mark.parametrize(
    ("tolerance", "passes"),
    [
        (Tolerance(max_mean_absolute_error=1e-3), True),
        (Tolerance(atol=1e-3), False),
        (Tolerance(atol=1e-3, rtol=0.5), True),
    ],
)
def test_tolerance_bounds_the_mean_and_optionally_each_element(tolerance, passes):
    expected = np.ones(1000, dtype=np.float32)
    actual = expected.copy()
    actual[0] += 0.1

    if passes:
        errors = tolerance.check(actual, expected, "output")
        assert errors["max_absolute_error"] == pytest.approx(0.1)
    else:
        with pytest.raises(ValueError, match="output"):
            tolerance.check(actual, expected, "output")


@pytest.mark.parametrize(
    ("bounds", "message"),
    [({}, "accepts any output"), ({"atol": 1e-3, "rtol": -1.0}, "non-negative")],
)
def test_tolerance_must_bound_the_error(bounds, message):
    with pytest.raises(ValueError, match=message):
        Tolerance(**bounds)
