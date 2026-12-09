"""Manifest-driven parity against trusted upstream numerical references."""

import numpy as np
import pytest
from models.validate_references import (
    DEFAULT_DATA_DIR,
    DEFAULT_MANIFEST,
    fixture_variants,
    load_manifest,
)

from cases.pretrained_cases import PRETRAINED_PATH_CASES
from cases.reference_cases import REFERENCE_CASES
from meristax import _hub
from support.hub import use_manifest
from support.reference_cache import REQUIRE_ENV_VAR, require_cached_variant

PROVENANCE = load_manifest(DEFAULT_MANIFEST)

REVISION = "0123456789abcdef0123456789abcdef01234567"
PINNED_FILES = ("vision/config.json", "vision/model.safetensors")


@pytest.fixture
def hub_cache(tmp_path, monkeypatch):
    """An empty Hugging Face cache, and the manifest publishing ``tips`` there."""
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    monkeypatch.delenv(REQUIRE_ENV_VAR, raising=False)
    use_manifest(
        monkeypatch,
        models={
            "tips": {
                "repo_id": "org/tips",
                "subfolder": "vision",
                "revision": REVISION,
                "files": dict.fromkeys(PINNED_FILES, "0" * 64),
            }
        },
    )
    return tmp_path / "models--org--tips" / "snapshots" / REVISION


@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize(
    ("variant", "cached", "message"),
    [
        ("unknown", (), "not published"),
        ("tips", (), "lacks vision/config.json, vision/model.safetensors"),
        ("tips", PINNED_FILES[:1], "lacks vision/model.safetensors"),
    ],
)
def test_missing_reference_skips_or_fails_when_required(
    hub_cache, monkeypatch, variant, cached, message, required
):
    for name in cached:
        (hub_cache / name).parent.mkdir(parents=True, exist_ok=True)
        (hub_cache / name).touch()
    if required:
        monkeypatch.setenv(REQUIRE_ENV_VAR, "1")
    outcome = pytest.fail.Exception if required else pytest.skip.Exception

    with pytest.raises(outcome, match=message):
        require_cached_variant(variant)


def test_cached_reference_is_available(hub_cache, monkeypatch):
    monkeypatch.setenv(REQUIRE_ENV_VAR, "1")
    for name in PINNED_FILES:
        (hub_cache / name).parent.mkdir(parents=True, exist_ok=True)
        (hub_cache / name).touch()

    require_cached_variant("tips")


def test_reference_fixtures_name_published_variants():
    # Holds once a release publishes its checkpoints in _hub_manifest.json.
    published = _hub.load_manifest()["models"]
    unpublished = {
        (fixture, name)
        for fixture, provenance in PROVENANCE["fixtures"].items()
        for name in fixture_variants(provenance)
        if name not in published
    }

    assert unpublished == set()


def test_reference_matrix_tracks_every_available_pretrained_path_fixture():
    expected = {
        case.reference_fixture
        for case in PRETRAINED_PATH_CASES
        if case.reference_fixture is not None
    }
    covered = {case.fixture for case in REFERENCE_CASES}

    assert expected == covered
    assert {case.family for case in REFERENCE_CASES} == {
        "ast",
        "convnext",
        "convnextv2",
        "dinov2",
        "dinov3",
        "eupe",
        "sam31",
        "siglip2",
        "t0",
        "tabpfn",
    }
    assert {
        (case.family, case.conversion_path)
        for case in PRETRAINED_PATH_CASES
        if case.reference_fixture is None
    } == {
        ("eupe", "convnext"),
        ("lingbot", "author-checkpoint"),
        ("sam31", "text"),
        ("tips", "vision"),
        ("tips", "text"),
    }


@pytest.mark.reference_parity
@pytest.mark.parametrize(
    "case",
    REFERENCE_CASES,
    ids=lambda case: f"{case.family}-{case.identifier}",
)
def test_pretrained_model_matches_trusted_upstream_reference(case):
    provenance = PROVENANCE["fixtures"][case.fixture]
    assert provenance["identifier"] == case.identifier
    for identifier in fixture_variants(provenance):
        require_cached_variant(identifier)
    comparison = provenance.get(
        "comparison",
        {"metric": "mean_absolute_error", "atol": provenance["tolerance"]},
    )
    with np.load(DEFAULT_DATA_DIR / case.fixture, allow_pickle=False) as fixture:
        reference = {name: fixture[name] for name in fixture.files}
    actual = case.evaluate(reference)

    assert set(actual) <= set(reference)
    for name, value in actual.items():
        expected = reference[name]
        assert value.shape == expected.shape
        assert value.dtype == expected.dtype
        if comparison["metric"] == "mean_absolute_error":
            error = float(np.mean(np.abs(value - expected)))
            assert error < comparison["atol"], (
                f"{case.identifier}:{name} mean absolute error {error:.3g} "
                f"exceeds {comparison['atol']:.3g}"
            )
        elif comparison["metric"] == "allclose":
            np.testing.assert_allclose(
                value,
                expected,
                rtol=comparison["rtol"],
                atol=comparison["atol"],
            )
        else:
            raise AssertionError(f"Unknown comparison metric {comparison['metric']!r}")
