"""Integrity of the checked-in reference outputs and their provenance."""

import json
import subprocess
import sys
from pathlib import Path

from cases.model_cases import MODEL_CASES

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
