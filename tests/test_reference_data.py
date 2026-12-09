"""Integrity of the checked-in reference outputs and their provenance."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import pytest

from cases.finetune_cases import shared_model_invocation
from cases.model_cases import MODEL_CASES, extract_features
from support.init_signal import with_signal

ROOT = Path(__file__).parents[1]
DATA_DIR = ROOT / "tests" / "data"


def test_reference_schema_and_provenance_coverage():
    result = subprocess.run(
        [sys.executable, ROOT / "models" / "validate_references.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    manifest = json.loads(
        (DATA_DIR / "reference_provenance.json").read_text(encoding="utf-8")
    )
    assert f"Validated {len(manifest['fixtures'])} references" in result.stdout


def _model_output_manifest():
    return json.loads(
        (DATA_DIR / "model_output_references.json").read_text(encoding="utf-8")
    )


def test_every_model_output_reference_carries_signal():
    # Outputs near zero would let the regression check pass whatever the model
    # computes, since it compares them within an absolute tolerance.
    manifest = _model_output_manifest()
    floor = 1e3 * manifest["atol"]

    def largest(values):
        if isinstance(values, list):
            return max(largest(value) for value in values)
        return abs(values)

    weak = {
        name: largest(entry["values"])
        for name, entry in manifest["cases"].items()
        if largest(entry["values"]) < floor
    }
    assert not weak, weak


def test_model_output_manifest_covers_every_registered_family_case():
    manifest = _model_output_manifest()
    assert manifest["format_version"] == 1
    assert {(entry["modality"], name) for name, entry in manifest["cases"].items()} == {
        (case.modality, case.registry_name) for case in MODEL_CASES
    }


# Weights of each case's early blocks, one per operator the blocks apply (such
# as the token mixer and the channel mixer), that its output must depend on.
_OPERATOR_WEIGHTS = {
    "ast": (
        ".blocks[0].blocks[0].attn.qkv.weight",
        ".blocks[0].blocks[0].mlp.fc1.weight",
    ),
    "text_transformer_encoder": (
        ".transformer.blocks[0].attn.qkv.weight",
        ".transformer.blocks[0].mlp.fc1.weight",
    ),
    "tabpfn": (
        ".feature_encoder.blocks.blocks[0].attn1.attn.v_proj.weight",
        ".feature_encoder.blocks.blocks[0].attn1.mlp.fc1.weight",
        ".blocks[0].blocks[0].attn.v_proj.weight",
    ),
    "t0": (
        ".blocks[0].blocks[0].attn.attention.qkv.weight",
        ".blocks[0].blocks[1].attn.attention.qkv.weight",
        ".blocks[0].blocks[0].ffn.w12.weight",
    ),
    "attnet": (
        ".blocks[0].blocks[0].token_mixer.kernel_gen.weight",
        ".blocks[0].blocks[0].channel_mixer.conv1.weight",
    ),
    "convnext": (
        ".blocks[0].blocks[0].dwconv.weight",
        ".blocks[0].blocks[0].pwconv1.weight",
    ),
    "deq": (
        ".blocks[0].deq_block.cell.blocks[0].dwconv.weight",
        ".blocks[0].deq_block.cell.blocks[0].pwconv1.weight",
    ),
    "fastervit": (
        ".blocks[0].blocks[0].conv1.conv.weight",
        ".blocks[2].blocks[0].attn.qkv.weight",
        ".blocks[2].blocks[0].mlp.fc1.weight",
    ),
    "iformer": (
        ".blocks[0].blocks[0].conv1.conv.weight",
        ".blocks[0].blocks[0].conv3.conv.weight",
    ),
    "lowformer": (
        ".input_stem.layers[1].blocks[0].attn.qkv.layers[0].conv.weight",
        ".input_stem.layers[1].blocks[0].local.spatial_conv.conv.weight",
        ".input_stem.layers[1].blocks[0].mlp_fc1.weight",
    ),
    "mlla": (
        ".blocks[0].blocks[0].in_proj.weight",
        ".blocks[0].blocks[0].attn.lepe.weight",
        ".blocks[0].blocks[0].mlp.fc1.weight",
    ),
    "mobilenetv3": (
        ".layers[0].depth_conv.conv.weight",
        ".layers[1].se.fc1.weight",
    ),
    "partialformer": (
        ".blocks[0].blocks[0].mmsa.qkv.weight",
        ".blocks[0].blocks[0].sqa.kv.weight",
        ".blocks[0].blocks[0].mlp.fc1.weight",
    ),
    "reduceformer": (
        ".block_stem.blocks[0].context_module.qkv.weight",
        ".block_stem.blocks[0].local_module.depth_conv.conv.weight",
    ),
    "shvit": (
        ".blocks[0].blocks[0].conv.module.layers[0].weight",
        ".blocks[0].blocks[0].mixer.module.qkv.conv.weight",
        ".blocks[0].blocks[0].ffn.conv1.conv.weight",
    ),
    "vit": (
        ".blocks[0].blocks[0].attn.qkv.weight",
        ".blocks[0].blocks[0].mlp.fc1.weight",
    ),
    "vssd": (
        ".blocks[0].blocks[0].attn.in_proj.weight",
        ".blocks[0].blocks[0].attn.conv.weight",
        ".blocks[0].blocks[0].mlp.fc1.weight",
    ),
    "eomt": (
        ".backbone.blocks[0].blocks[0].attn.qkv.weight",
        ".backbone.blocks[0].blocks[0].mlp.fc1.weight",
    ),
    "pmt": (
        ".backbone.blocks[0].blocks[0].attn.qkv.weight",
        ".backbone.blocks[0].blocks[0].mlp.fc1.weight",
    ),
    "causal_text_transformer": (
        ".transformer.blocks[0].attn.qkv.weight",
        ".transformer.blocks[0].mlp.fc1.weight",
    ),
    "sam3": (
        ".trunk.blocks[0].attn.v.weight",
        ".trunk.blocks[0].mlp.fc1.weight",
    ),
}


@pytest.mark.parametrize("case", MODEL_CASES, ids=lambda case: case.registry_name)
def test_model_output_reference_moves_with_each_early_block_operator(case):
    # Residual branches that start at zero, LayerScales of 1e-6 or GroupNorms
    # that pool to their biases can leave a case's output blind to its
    # blocks, and its reference then catches no init or architecture change.
    manifest = _model_output_manifest()
    invocation = shared_model_invocation(
        case.registry_name, manifest["seed_base"] + MODEL_CASES.index(case)
    )
    params, static = eqx.partition(invocation.model, eqx.is_inexact_array)

    # One compiled program serves the unperturbed and every perturbed model.
    @eqx.filter_jit
    def features(params):
        variant = replace(invocation, model=eqx.combine(params, static))
        return extract_features(variant, *invocation.args, key=invocation.key)

    output = features(params)
    # The reference check compares each element within this tolerance.
    tolerance = manifest["atol"] + manifest["rtol"] * jnp.abs(output)
    for path in _OPERATOR_WEIGHTS[case.registry_name]:
        moved = features(with_signal(params, path))
        assert jnp.max(jnp.abs(moved - output) / tolerance) > 10, path
