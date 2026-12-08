"""FeatureSpec conformance coverage for every built-in model family."""

import json
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import meristax.finetune as mxft
from meristax.registry import _MODEL_REGISTRY
from meristax.vision.models import VisionTransformer
from cases.finetune_cases import shared_model_invocation
from cases.model_cases import (
    MODEL_CASES,
    TRANSFORM_CASES,
    assert_low_precision_matches_float32,
    extract_features,
)


MODEL_REFERENCES = json.loads(
    (Path(__file__).parents[1] / "data" / "model_output_references.json").read_text(
        encoding="utf-8"
    )
)


def _reference_invocation(case):
    """Build a case with the seed its pinned reference output was generated with."""
    index = MODEL_CASES.index(case)
    return shared_model_invocation(
        case.registry_name, MODEL_REFERENCES["seed_base"] + index
    )


def test_every_builtin_model_family_has_a_conformance_case():
    registered = {
        (modality, name)
        for name, entries in _MODEL_REGISTRY.items()
        for modality, model_cls in entries.items()
        if model_cls.__module__.startswith("meristax.")
    }
    covered = {(case.modality, case.registry_name) for case in MODEL_CASES}

    assert covered == registered
    assert all(
        (case.low_precision_limitation is None) == case.supports_low_precision
        for case in MODEL_CASES
    )
    assert all(
        (case.onnx_batch_limitation is None) == case.onnx_batched
        for case in MODEL_CASES
    )


@pytest.mark.parametrize("case", MODEL_CASES, ids=lambda case: case.registry_name)
def test_builtin_model_family_executes_declared_feature_spec(case):
    invocation = _reference_invocation(case)
    result = extract_features(invocation, *invocation.args, key=invocation.key)
    reference = MODEL_REFERENCES["cases"][case.registry_name]

    assert result.shape == invocation.expected.shape
    assert result.dtype == invocation.expected.dtype
    assert list(result.shape) == reference["shape"]
    assert str(result.dtype) == reference["dtype"]
    assert jnp.all(jnp.isfinite(result))
    assert jnp.allclose(result, invocation.expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(result),
        np.asarray(reference["values"], dtype=reference["dtype"]),
        rtol=MODEL_REFERENCES["rtol"],
        atol=MODEL_REFERENCES["atol"],
    )


@pytest.mark.parametrize(
    "case",
    TRANSFORM_CASES,
    ids=lambda case: case.registry_name,
)
def test_feature_contract_groups_support_jit_vmap_and_gradients(case):
    invocation = _reference_invocation(case)

    def extract_one(*args_and_key):
        *args, key = args_and_key
        return extract_features(invocation, *args, key=key)

    def loss(model):
        updated = replace(invocation, model=model)
        output = extract_features(updated, *updated.args, key=updated.key)
        return jnp.sum(output.astype(jnp.float32))

    compiled = jax.jit(extract_one)(*invocation.args, invocation.key)
    batched = jax.jit(jax.vmap(extract_one))(
        *(jnp.stack((arg, arg)) for arg in invocation.args),
        jr.split(invocation.key, 2),
    )
    # Compiled, because eager differentiation dispatches and compiles every
    # backward op on its own, which costs far more than one program.
    gradients = eqx.filter_jit(eqx.filter_grad(loss))(invocation.model)
    array_gradients = [
        leaf for leaf in jax.tree.leaves(gradients) if eqx.is_inexact_array(leaf)
    ]

    # The eager feature output, which the declared-spec test checks.
    assert jnp.allclose(compiled, invocation.expected, rtol=1e-6, atol=1e-6)
    assert batched.shape == (2, *invocation.expected.shape)
    assert jnp.all(jnp.isfinite(batched))
    assert array_gradients
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in array_gradients)


@pytest.mark.parametrize("case", MODEL_CASES, ids=lambda case: case.registry_name)
def test_builtin_model_family_runs_in_bfloat16_close_to_float32(case):
    if not case.supports_low_precision:
        pytest.skip(case.low_precision_limitation)
    assert_low_precision_matches_float32(_reference_invocation(case))


def test_classless_vit_supports_patch_features_and_rejects_cls_selection():
    key = jr.PRNGKey(20)
    model = VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=8,
        patch_size=8,
        num_heads=2,
        depths=[1],
        class_token=False,
        reg_tokens=0,
        global_pos_embed_cls=False,
        num_classes=0,
        key=key,
    )
    sample = jr.normal(jr.PRNGKey(21), (3, 16, 16))
    native = model.forward_features(sample, key=key, inference=True)
    patch_spec = mxft.FeatureSpec(
        "forward_features",
        "BNC",
        "patches",
        "mean_patch",
    )
    cls_spec = mxft.FeatureSpec("forward_features", "BNC", "cls", None)

    patches = mxft.extract_features(
        model,
        sample,
        feature_spec=patch_spec,
        key=key,
        inference=True,
    )

    assert jnp.allclose(
        patches,
        jnp.mean(native["x_norm_patchtokens"], axis=0),
        rtol=1e-6,
        atol=1e-6,
    )
    with pytest.raises(ValueError, match="requires x_norm_cls_token"):
        mxft.extract_features(
            model,
            sample,
            feature_spec=cls_spec,
            key=key,
            inference=True,
        )
