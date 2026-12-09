"""Gate reference-parity tests on pinned files in the Hugging Face cache.

Reference-parity tests never download: ``models/prefetch_reference_checkpoints.py``
fills the cache first. A test whose files are missing is skipped, or fails when
``MERISTAX_REQUIRE_REFERENCE_CACHE=1`` so that a run meant to cover every
reference cannot pass by skipping them.
"""

import os
from typing import NoReturn

import pytest
from huggingface_hub import try_to_load_from_cache

from meristax import _hub

REQUIRE_ENV_VAR = "MERISTAX_REQUIRE_REFERENCE_CACHE"
PREFETCH = "run models/prefetch_reference_checkpoints.py to cache it"


def missing_reference(message: str) -> NoReturn:
    """Skip the calling test, or fail it when the reference cache is required."""
    if os.environ.get(REQUIRE_ENV_VAR) == "1":
        pytest.fail(message)
    pytest.skip(message)


def require_cached_variant(variant: str) -> None:
    """Return only if every file the manifest pins for *variant* is cached."""
    entry = _hub.load_manifest()["models"].get(variant)
    if entry is None:
        missing_reference(_hub.not_published(variant))
    uncached = sorted(
        name
        for name in entry["files"]
        if not isinstance(
            try_to_load_from_cache(entry["repo_id"], name, revision=entry["revision"]),
            str,
        )
    )
    if uncached:
        missing_reference(
            f"{variant!r} is not cached: {entry['repo_id']}@{entry['revision']} "
            f"lacks {', '.join(uncached)}; {PREFETCH}."
        )
