"""The hosted full-weight SAM 3.1 video fixture.

The fixture holds a clip's preprocessed frames and the float32 reference's decision
trace and per-frame masks, too large to keep in the repository. It is a
``safetensors`` file in the ``RhizomeResearch/meristax-test-fixtures`` dataset,
downloaded at the commit pinned here and checked against its pinned SHA-256.
``safetensors`` stores numbers only, so string entries, such as the JSON
``decisions`` trace, are kept in its text metadata. Meristax's own writer
lists everything in a fixed order, so a regenerated file keeps the digest.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from huggingface_hub.errors import LocalEntryNotFoundError

from meristax._checkpoint_limits import DEFAULT_CHECKPOINT_LIMITS
from meristax._hub import _download
from meristax._safetensors import (
    read_safetensors_header,
    read_tensors,
    require_storable_dtype,
    write_safetensors,
)

IDENTIFIER = "sam31_video_reference"
REPO_ID = "RhizomeResearch/meristax-test-fixtures"
FILENAME = f"sam31/{IDENTIFIER}.safetensors"
# The dataset commit that publishes the fixture.
REVISION = "227838f0566fb585aec85d76a4774824a8cdbb0b"
SHA256 = "5c3cc1ff99943ae748ea3f2f0c4b51bb0db8a427132040bc9901dc64c44a66f8"


class FixtureUnavailable(LookupError):
    """The fixture is not cached with its pinned SHA-256 and downloads are off."""


def download_fixture(*, local_files_only: bool = False) -> Path:
    """Return the fixture file, downloading it unless *local_files_only*.

    The file is hashed once; later calls trust the checksum record kept
    beside it while its size and mtime are unchanged. A cached file without
    the pinned SHA-256 is downloaded again.

    Raises:
        FixtureUnavailable: If *local_files_only* is set and the fixture is
            not cached with its pinned SHA-256.
        ValueError: If a fresh download does not have the pinned SHA-256.
    """
    try:
        path, _ = _download(
            REPO_ID,
            FILENAME,
            REVISION,
            SHA256,
            repo_type="dataset",
            local_files_only=local_files_only,
        )
    except LocalEntryNotFoundError as error:
        raise FixtureUnavailable(
            f"{FILENAME} is not cached with its pinned SHA-256; download it with "
            "models/prefetch_reference_checkpoints.py."
        ) from error
    return path


def load_fixture(path: Path) -> dict[str, np.ndarray]:
    """Read the arrays of a fixture file, string entries as 0-d string arrays."""
    label = f"Fixture {path}"
    header = read_safetensors_header(path, DEFAULT_CHECKPOINT_LIMITS, label=label)
    arrays = read_tensors(path, header, lambda array: array, label=label)
    return arrays | {name: np.asarray(text) for name, text in header.metadata.items()}


def write_fixture(arrays: Mapping[str, np.ndarray], path: Path) -> None:
    """Write a generated fixture; equal arrays give equal bytes.

    Raises:
        ValueError: If a string entry is not 0-d.
        TypeError: If safetensors cannot store an entry's dtype.
    """
    strings, tensors = {}, {}
    for name, value in arrays.items():
        if value.dtype.kind == "U":
            if value.ndim:
                raise ValueError(
                    f"String entry {name!r} has shape {value.shape}; only single "
                    "strings fit in the safetensors metadata."
                )
            strings[name] = value.item()
        else:
            require_storable_dtype(value.dtype, label=f"Entry {name!r}")
            tensors[name] = value
    write_safetensors(path, tensors, strings)


if __name__ == "__main__":
    with np.load(sys.argv[1], allow_pickle=False) as generated:
        write_fixture(dict(generated), Path(sys.argv[2]))
