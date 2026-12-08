"""Run the Python examples in README.md and docs/ so the guides stay executable.

Each page's ``python`` fences run top to bottom in one namespace, so a guide can build on its earlier blocks. They run
in a temporary directory where ``docs/`` links to the repository's, so ``docs/assets/...`` paths resolve. Words after
``python`` in a fence's info string control a block:

- ``docs-test:network`` downloads pretrained weights; it runs only when ``MERISTAX_DOCS_NETWORK=1``.
- ``docs-test:requires=<module>[,<module>...]`` runs only when every module is importable.
- ``docs-test:skip`` never runs (fragments, accelerator-only code).

Later blocks must not depend on a block that can be skipped.
"""

import importlib.util
import os
import re
from dataclasses import dataclass
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = (
    "docs/designs/",
    "docs/finetuning/api/",
    "docs/licensing/",
    # Shows the pre-3.0 `equimo` imports it migrates from.
    "docs/migration-v2.md",
)
NETWORK_ENV = "MERISTAX_DOCS_NETWORK"
_FENCE_OPEN = re.compile(r"^(?P<indent> *)(?P<fence>`{3,})python(?P<info>[^`]*)$")
_TAG = re.compile(r"^docs-test:(?P<name>[a-z]+)(?:=(?P<value>\S+))?$")


@dataclass(frozen=True)
class Block:
    line: int
    code: str
    network: bool
    skip: bool
    requires: tuple[str, ...]


def _blocks(page: Path) -> list[Block]:
    lines = page.read_text().splitlines()
    blocks = []
    index = 0
    while index < len(lines):
        opening = _FENCE_OPEN.match(lines[index])
        index += 1
        if opening is None:
            continue
        indent = len(opening["indent"])
        closing = opening["indent"] + opening["fence"]
        start = index
        while index < len(lines) and lines[index].rstrip() != closing:
            index += 1
        if index == len(lines):
            raise ValueError(f"{page}:{start}: unterminated python fence")
        body = [line[indent:] for line in lines[start:index]]
        index += 1

        network = skip = False
        requires: tuple[str, ...] = ()
        for word in opening["info"].split():
            tag = _TAG.match(word)
            if tag is None:
                raise ValueError(f"{page}:{start}: unknown fence tag {word!r}")
            if tag["name"] == "network" and tag["value"] is None:
                network = True
            elif tag["name"] == "skip" and tag["value"] is None:
                skip = True
            elif tag["name"] == "requires" and tag["value"]:
                requires = tuple(tag["value"].split(","))
            else:
                raise ValueError(f"{page}:{start}: unknown fence tag {word!r}")
        # Leading newlines keep traceback line numbers equal to the Markdown file's.
        code = "\n" * start + "\n".join(body) + "\n"
        blocks.append(Block(start + 1, code, network, skip, requires))
    return blocks


def _pages() -> list[Path]:
    pages = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    return [
        page
        for page in pages
        if not page.relative_to(ROOT).as_posix().startswith(EXCLUDED) and _blocks(page)
    ]


def _skip_reason(block: Block) -> str | None:
    if block.skip:
        return "marked docs-test:skip"
    if block.network and os.environ.get(NETWORK_ENV) != "1":
        return f"downloads weights; set {NETWORK_ENV}=1"
    missing = [
        name for name in block.requires if importlib.util.find_spec(name) is None
    ]
    if missing:
        return f"requires {', '.join(missing)}"
    return None


@pytest.mark.parametrize(
    "page", _pages(), ids=lambda page: page.relative_to(ROOT).as_posix()
)
def test_page_examples_run(page, tmp_path, monkeypatch):
    # Examples read repository assets by their checkout-relative path but write into the temporary directory.
    (tmp_path / "docs").symlink_to(ROOT / "docs")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    namespace = {"__name__": "__docs__"}
    skipped = []
    ran = 0
    for block in _blocks(page):
        reason = _skip_reason(block)
        if reason is not None:
            skipped.append(f"line {block.line}: {reason}")
            continue
        exec(compile(block.code, str(page), "exec"), namespace)  # noqa: S102
        ran += 1
    if ran == 0:
        pytest.skip("; ".join(skipped))


def test_fence_tags_control_blocks(tmp_path):
    page = tmp_path / "page.md"
    page.write_text(
        "\n".join(
            [
                "```python docs-test:network docs-test:requires=optax,auxinax",
                "x = 1",
                "```",
                "- item",
                "  ```python",
                "  y = 2",
                "  ```",
            ]
        )
    )
    blocks = _blocks(page)
    assert [(b.line, b.network, b.skip, b.requires) for b in blocks] == [
        (2, True, False, ("optax", "auxinax")),
        (6, False, False, ()),
    ]
    assert blocks[1].code.strip() == "y = 2"
    assert blocks[1].code.count("\n") == 6


def test_unknown_fence_tag_is_rejected(tmp_path):
    page = tmp_path / "page.md"
    page.write_text("```python docs-test:netwrk\nx = 1\n```\n")
    with pytest.raises(ValueError, match="unknown fence tag"):
        _blocks(page)
