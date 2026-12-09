"""Fine-tuning docs stay in sync with the code: API reference and method defaults."""

from __future__ import annotations

import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

import meristax.finetune as mxft

ROOT = Path(__file__).parents[2]
REFERENCE_DIR = ROOT / "docs" / "finetuning" / "api"
GENERATOR = ROOT / "docs" / "finetuning" / "generate_api_reference.py"
DEFAULTS_DOC = ROOT / "docs" / "finetuning" / "method_defaults.md"
PUBLIC_MARKER = re.compile(r"<!-- meristax\.finetune:([A-Za-z_][A-Za-z0-9_]*) -->")


def _reference_text() -> str:
    return "\n".join(
        path.read_text()
        for path in sorted(REFERENCE_DIR.glob("*.md"))
        if path.name != "index.md"
    )


def _symbol_section(name: str) -> str:
    marker = f"<!-- meristax.finetune:{name} -->"
    section = _reference_text().split(marker, maxsplit=1)[1]
    return section.split("<!-- meristax.finetune:", maxsplit=1)[0]


def test_reference_inventory_matches_public_exports_exactly_once():
    documented = PUBLIC_MARKER.findall(_reference_text())

    assert Counter(documented) == Counter(mxft.__all__)
    assert all(hasattr(mxft, name) for name in mxft.__all__)


def test_reference_renders_representative_live_declarations():
    text = _reference_text()

    assert "class meristax.finetune.TrainableSpec(mode:" in text
    assert "class meristax.finetune.LinearHead(in_features:" in text
    assert "meristax.finetune.prepare_finetune(model:" in text
    assert "type meristax.finetune.LeafPredicate = Callable[" in text
    assert "meristax.finetune.CANONICAL_TAGS = (" in text
    assert not re.search(r" at 0x[0-9a-fA-F]+", text)


def test_type_aliases_do_not_report_runtime_implementation_modules():
    for name in ("FilterSpec", "LeafPredicate", "Path", "PEFTConfig", "PyTree"):
        assert "Defined in `" not in _symbol_section(name)


def test_reference_is_current_and_links_are_valid():
    pytest.importorskip("mdformat")
    result = subprocess.run(
        [sys.executable, GENERATOR, "--check"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def _method_row(method: str) -> str:
    rows = [
        line
        for line in DEFAULTS_DOC.read_text().splitlines()
        if line.startswith("|") and line.split("|", 2)[1].strip() == method
    ]
    assert len(rows) == 1
    return rows[0]


def test_prompt_config_defaults_are_documented():
    config = mxft.PromptConfig()

    assert config.num_tokens == 10
    assert config.depth == "shallow"
    assert config.init == "auto"
    assert config.init_std == 0.02

    row = _method_row("Prompt tuning (`PromptConfig`)")
    assert f"{config.num_tokens} tokens" in row
    assert config.depth in row
    assert "VPT xavier-uniform" in row
    assert f"std {config.init_std:g}" in row


def test_l2_sp_config_defaults_are_documented():
    config = mxft.L2SPConfig()

    assert config.alpha == 1e-3
    assert config.beta == 0.0
    assert config.reduction == "sum"
    assert config.library_variant == "paper_objective"

    row = _method_row("L2-SP (`L2SPConfig`)")
    assert f"alpha {config.alpha:.0e}".replace("e-0", "e-") in row
    assert f"beta {config.beta:g}" in row
    assert f"{config.reduction} reduction" in row
    assert f"half-scaled {config.library_variant.replace('_', ' ')}" in row
