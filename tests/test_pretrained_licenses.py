"""Check that every published pretrained family has bundled license materials
that agree with the Hub repositories it is published to."""

import re
import tomllib
from pathlib import Path

from cases.pretrained_cases import PRETRAINED_FAMILY_PREFIXES
from support.publisher import CATALOG

ROOT = Path(__file__).parents[1]
INDEX = ROOT / "LICENSES" / "pretrained" / "README.md"
TABLE_START = "<!-- pretrained-license-table:begin -->"
TABLE_END = "<!-- pretrained-license-table:end -->"
SNAPSHOT_LINK = re.compile(r"\[snapshot\]\(([^)]+)\)")
CURRENT_LICENSE_LINK = re.compile(r"\[[^]]+\]\(([^)]+)\)")


def _license_rows() -> dict[str, list[str]]:
    table = INDEX.read_text().split(TABLE_START, 1)[1].split(TABLE_END, 1)[0]
    rows = {}
    for line in table.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("| ").split("|")]
        if cells[0] == "Family" or re.fullmatch(r"-{3,}", cells[0]):
            continue
        assert len(cells) == 8
        assert cells[0] not in rows
        rows[cells[0]] = cells
    return rows


def test_pretrained_families_have_packaged_license_snapshots():
    repositories = CATALOG.repositories.values()
    families = {repository.family.id: repository.family for repository in repositories}
    variants = [v for r in repositories for v in r.components.values()]
    rows = _license_rows()
    assert set(rows) == set(families) == set(PRETRAINED_FAMILY_PREFIXES)

    declared_files = set(
        tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["license-files"]
    )
    for name, prefix in PRETRAINED_FAMILY_PREFIXES.items():
        row, family = rows[name], families[name]
        assert row[1] == f"`{prefix}`"
        assert int(row[2]) == sum(variant.startswith(prefix) for variant in variants)
        assert row[3] == family.license_title

        snapshot = SNAPSHOT_LINK.fullmatch(row[4])
        assert snapshot is not None
        assert snapshot.group(1) == family.license_file
        relative_path = f"LICENSES/pretrained/{snapshot.group(1)}"
        assert (ROOT / relative_path).is_file()
        assert relative_path in declared_files

        current = CURRENT_LICENSE_LINK.fullmatch(row[6])
        assert current is not None
        assert current.group(1) == family.license_url
