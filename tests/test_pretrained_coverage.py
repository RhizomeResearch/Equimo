"""Completeness contracts for pretrained families and conversion paths.

They check the shipped ``_hub_manifest.json``, so they pass once a release
publishes its checkpoints. The manifest's own schema (pinned commits, file
digests) is checked in ``test_hub_manifest.py``.
"""

import inspect
import runpy
from pathlib import Path

import pytest

from cases.pretrained_cases import (
    PRETRAINED_FAMILY_PREFIXES,
    PRETRAINED_PATH_CASES,
)
from meristax import _hub

PUBLISHED = _hub.load_manifest()["models"]


def test_every_convnext_conversion_target_is_published():
    converter = runpy.run_path(Path(__file__).parents[1] / "models" / "convnext.py")
    assert set(converter["VARIANTS"]) == {
        identifier
        for identifier in PUBLISHED
        if identifier.startswith(("convnext_", "convnextv2_"))
    }


def test_every_published_checkpoint_belongs_to_exactly_one_pretrained_family():
    assignments = {
        identifier: [
            family
            for family, prefix in PRETRAINED_FAMILY_PREFIXES.items()
            if identifier.startswith(prefix)
        ]
        for identifier in PUBLISHED
    }

    assert all(len(families) == 1 for families in assignments.values())
    assert {families[0] for families in assignments.values()} == set(
        PRETRAINED_FAMILY_PREFIXES
    )


def test_every_pretrained_family_and_converter_path_has_a_representative_case():
    assert {case.family for case in PRETRAINED_PATH_CASES} == set(
        PRETRAINED_FAMILY_PREFIXES
    )
    assert {(case.family, case.conversion_path) for case in PRETRAINED_PATH_CASES} == {
        ("ast", "huggingface-spectrogram"),
        ("convnext", "timm"),
        ("convnextv2", "timm"),
        ("dinov2", "timm-vit"),
        ("dinov3", "huggingface-vit"),
        ("dinov3", "huggingface-convnext"),
        ("eupe", "vit"),
        ("eupe", "convnext"),
        ("lingbot", "author-checkpoint"),
        ("sam31", "vision"),
        ("sam31", "text"),
        ("siglip2", "huggingface-vit"),
        ("t0", "tfc-t0"),
        ("tabpfn", "classifier"),
        ("tabpfn", "regressor"),
        ("tips", "vision"),
        ("tips", "text"),
    }


@pytest.mark.parametrize(
    "case",
    PRETRAINED_PATH_CASES,
    ids=lambda case: f"{case.family}-{case.conversion_path}",
)
def test_pretrained_path_is_published_with_a_public_factory(case):
    assert case.identifier in PUBLISHED

    if case.factory is None:
        assert case.identifier == "tips_vits14_hr_text"
    else:
        assert callable(case.factory)
        parameters = inspect.signature(case.factory).parameters
        assert "pretrained" in parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
