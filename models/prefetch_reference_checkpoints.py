"""Download everything the reference-parity tests read into the Hugging Face cache.

That is the published checkpoint of every variant named in
``tests/data/reference_provenance.json`` and the hosted SAM 3.1 video fixture,
each at the commit this release pins and verified against its pinned SHA-256.
The tests themselves never download.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    # Import siblings as ``models.*`` from the root, not ``models/`` itself,
    # where ``models/ast.py`` would shadow the standard library's ``ast``, and
    # the test cases from tests/.
    ROOT = Path(__file__).resolve().parents[1]
    sys.path[0:1] = [str(ROOT), str(ROOT / "tests")]

from models.validate_references import (
    DEFAULT_MANIFEST,
    fixture_variants,
    load_manifest,
)

from cases import sam31_video_fixture
from meristax import _hub
from meristax._checkpoint_limits import DEFAULT_CHECKPOINT_LIMITS


def reference_variants() -> list[str]:
    """The published variants the reference fixtures are evaluated with."""
    fixtures = load_manifest(DEFAULT_MANIFEST)["fixtures"]
    return sorted(
        {
            name
            for provenance in fixtures.values()
            for name in fixture_variants(provenance)
        }
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    variants = reference_variants()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "variants",
        nargs="*",
        choices=variants,
        metavar="variant",
        help="Variants to cache (default: every reference variant).",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help=f"Do not cache the video fixture {sam31_video_fixture.FILENAME}.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be cached without downloading.",
    )
    args = parser.parse_args(argv)
    args.variants = args.variants or variants
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        for variant in args.variants:
            print(f"variant={variant}")
        if not args.skip_video:
            print(f"fixture={sam31_video_fixture.FILENAME}")
        return
    for variant in args.variants:
        fetched = _hub.fetch_checkpoint(
            _hub.pinned_source(variant), DEFAULT_CHECKPOINT_LIMITS
        )
        print(f"Cached {variant}: {fetched.directory}")
    if not args.skip_video:
        try:
            path = sam31_video_fixture.download_fixture()
        except sam31_video_fixture.FixtureUnavailable as error:
            print(f"Skipped {sam31_video_fixture.FILENAME}: {error}")
        else:
            print(f"Cached {sam31_video_fixture.FILENAME}: {path}")


if __name__ == "__main__":
    main()
