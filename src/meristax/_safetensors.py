"""Bounded reading and deterministic writing of the ``safetensors`` format.

A file is an 8-byte little-endian header size, a JSON header mapping tensor
names to dtype, shape and byte offsets (plus string ``__metadata__``), and
the tensor bytes. Meristax parses headers itself and reads tensors as
``numpy`` arrays of ``ml_dtypes`` dtypes, so ``bfloat16`` and ``float8``
tensors need no framework round trip.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import os
import struct
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from meristax._checkpoint_limits import CheckpointLimits, limit_error
from meristax._io import (
    new_digest,
    readinto_exact,
    require_exhausted,
    require_sha256,
    unique_json_object,
)

# Weights larger than this are split across numbered shards with an index.
DEFAULT_MAX_SHARD_BYTES = 4 * 1024**3

# The real and boolean dtypes safetensors can store, by their header code;
# complex numbers and sub-byte types have no portable safetensors encoding.
SAFETENSORS_DTYPES: dict[str, np.dtype] = {
    "BOOL": np.dtype(np.bool_),
    "U8": np.dtype(np.uint8),
    "I8": np.dtype(np.int8),
    "U16": np.dtype(np.uint16),
    "I16": np.dtype(np.int16),
    "U32": np.dtype(np.uint32),
    "I32": np.dtype(np.int32),
    "U64": np.dtype(np.uint64),
    "I64": np.dtype(np.int64),
    "F16": np.dtype(np.float16),
    "BF16": np.dtype(jnp.bfloat16),
    "F32": np.dtype(np.float32),
    "F64": np.dtype(np.float64),
    "F8_E4M3": np.dtype(jnp.float8_e4m3fn),
    "F8_E5M2": np.dtype(jnp.float8_e5m2),
    "F8_E4M3FNUZ": np.dtype(jnp.float8_e4m3fnuz),
    "F8_E5M2FNUZ": np.dtype(jnp.float8_e5m2fnuz),
    "F8_E8M0": np.dtype(jnp.float8_e8m0fnu),
}
_CODES = {dtype: code for code, dtype in SAFETENSORS_DTYPES.items()}
_SUPPORTED = ", ".join(str(dtype) for dtype in _CODES)
# The data section starts on this boundary, as in files the reference
# implementation writes.
_DATA_ALIGNMENT = 8
# XLA's CPU client adopts host arrays aligned to this many bytes instead of
# copying them, which halves the memory and time of loading on CPU.
_HOST_ALIGNMENT = 64


@dataclass(frozen=True)
class TensorEntry:
    """Where one tensor lies in a ``safetensors`` file."""

    dtype: np.dtype
    shape: tuple[int, ...]
    offset: int
    nbytes: int


@dataclass(frozen=True)
class SafetensorsHeader:
    """The validated header of one ``safetensors`` file."""

    metadata: dict[str, str]
    tensors: dict[str, TensorEntry]
    # The size prefix and JSON header exactly as stored, and the file size:
    # a file that still starts with these bytes and has this size still
    # holds the tensors this header describes.
    raw: bytes
    size: int


def read_safetensors_header(
    path: Path, limits: CheckpointLimits, *, label: str
) -> SafetensorsHeader:
    """Read and validate the header of the ``safetensors`` file at *path*.

    Only the header is read. Tensors must use a dtype from
    :data:`SAFETENSORS_DTYPES` and tile the data section exactly, in any
    order, so no payload overlaps another or trails the last. Offsets in the
    result are absolute file positions.

    Raises:
        ValueError: If the header is malformed or exceeds *limits*.
    """

    with path.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if size > limits.max_file_bytes:
            raise limit_error(label, "max_file_bytes", size, limits.max_file_bytes)
        if size < 8:
            raise ValueError(f"{label} is not a safetensors file: it is truncated.")
        prefix = read_exact(handle, 8, label=label).tobytes()
        (header_size,) = struct.unpack("<Q", prefix)
        if header_size > limits.max_metadata_bytes:
            raise limit_error(
                f"{label} header",
                "max_metadata_bytes",
                header_size,
                limits.max_metadata_bytes,
            )
        data_start = 8 + header_size
        if data_start > size:
            raise ValueError(f"{label} is truncated inside its header.")
        encoded = read_exact(handle, header_size, label=label).tobytes()
    try:
        header = json.loads(encoded, object_pairs_hook=unique_json_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} has an invalid header: {error}") from error
    if not isinstance(header, dict):
        raise ValueError(f"{label} has a header that is not a JSON object.")

    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(
        isinstance(value, str) for value in metadata.values()
    ):
        raise ValueError(f"{label} has __metadata__ that is not a string mapping.")
    # Checked before the entries are parsed, which a huge count would make slow.
    if len(header) > limits.max_tensor_count:
        raise limit_error(
            label, "max_tensor_count", len(header), limits.max_tensor_count
        )

    tensors = {
        name: _tensor_entry(name, entry, data_start, limits, label=label)
        for name, entry in header.items()
    }
    _require_exact_tiling(tensors.values(), data_start, size, label=label)
    require_within_limits(tensors.values(), limits, label=label)
    return SafetensorsHeader(metadata, tensors, prefix + encoded, size)


def require_within_limits(
    entries: Iterable[TensorEntry], limits: CheckpointLimits, *, label: str
) -> None:
    """Check the tensors of one or more files together against *limits*.

    Raises:
        ValueError: If they exceed the tensor count or total array byte limit.
    """

    entries = list(entries)
    if len(entries) > limits.max_tensor_count:
        raise limit_error(
            label, "max_tensor_count", len(entries), limits.max_tensor_count
        )
    total = sum(entry.nbytes for entry in entries)
    if total > limits.max_total_array_bytes:
        raise limit_error(
            label, "max_total_array_bytes", total, limits.max_total_array_bytes
        )


def require_storable_dtype(dtype: Any, *, label: str) -> None:
    """Raise ``TypeError`` naming *label* when ``safetensors`` cannot store *dtype*."""

    if jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key):
        raise TypeError(
            f"{label} is a typed PRNG key array, which safetensors cannot store; "
            "store jax.random.key_data(key) instead."
        )
    if np.dtype(dtype) not in _CODES:
        raise TypeError(
            f"{label} has dtype {dtype}, which safetensors cannot store; "
            f"supported: {_SUPPORTED}."
        )


def read_tensors[T](
    path: Path,
    header: SafetensorsHeader,
    put: Callable[[np.ndarray], T],
    *,
    label: str,
    names: Collection[str] | None = None,
    expected_digest: str = "",
) -> dict[str, T]:
    """Read the tensors *names* (all by default) of the file *header* describes.

    Tensors are read one at a time through one handle into aligned buffers
    owned by this read alone, and each is handed to *put*, which may adopt
    the buffer instead of copying it. With an *expected_digest* (see
    :func:`meristax._io.require_digest`), the whole file is hashed as it is
    read, so the bytes checked are the bytes used.

    Raises:
        ValueError: If the file no longer starts with the header read before,
            changed size, or does not match *expected_digest*.
    """

    digest = new_digest(expected_digest, header.size) if expected_digest else None
    loaded: dict[str, T] = {}
    with path.open("rb") as handle:
        raw = read_exact(handle, len(header.raw), label=label).tobytes()
        if raw != header.raw or os.fstat(handle.fileno()).st_size != header.size:
            raise ValueError(f"{label} changed while it was being loaded.")
        if digest is not None:
            digest.update(raw)
        for name, entry in sorted(
            header.tensors.items(), key=lambda item: item[1].offset
        ):
            wanted = names is None or name in names
            if digest is None and not wanted:
                handle.seek(entry.nbytes, os.SEEK_CUR)
                continue
            data = read_exact(handle, entry.nbytes, label=label)
            if digest is not None:
                digest.update(data)
            if wanted:
                loaded[name] = put(data.view(entry.dtype).reshape(entry.shape))
        require_exhausted(handle, label=label)
    if digest is not None:
        require_sha256(digest.hexdigest(), expected_digest, label=label)
    return loaded


def read_exact(handle: io.BufferedReader, nbytes: int, *, label: str) -> np.ndarray:
    """Read exactly *nbytes* from *handle* into a new, aligned ``uint8`` array."""

    padded = np.empty(nbytes + _HOST_ALIGNMENT, np.uint8)
    start = -padded.ctypes.data % _HOST_ALIGNMENT
    data = padded[start : start + nbytes]
    readinto_exact(handle, memoryview(data), label=label)
    return data


def _tensor_entry(
    name: str, entry: object, data_start: int, limits: CheckpointLimits, *, label: str
) -> TensorEntry:
    where = f"{label} tensor {name!r}"
    if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
        raise ValueError(f"{where} needs exactly dtype, shape and data_offsets.")
    dtype = SAFETENSORS_DTYPES.get(entry["dtype"])
    if dtype is None:
        raise ValueError(
            f"{where} has unsupported dtype {entry['dtype']!r}; supported: "
            f"{', '.join(SAFETENSORS_DTYPES)}."
        )
    shape = entry["shape"]
    if not isinstance(shape, list) or not all(map(_is_count, shape)):
        raise ValueError(f"{where} has a shape that is not a list of sizes.")
    if len(shape) > limits.max_tensor_rank:
        raise limit_error(where, "max_tensor_rank", len(shape), limits.max_tensor_rank)
    if max(shape, default=0) > limits.max_tensor_dimension:
        raise limit_error(
            where, "max_tensor_dimension", max(shape), limits.max_tensor_dimension
        )
    offsets = entry["data_offsets"]
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or not all(map(_is_count, offsets))
    ):
        raise ValueError(f"{where} has invalid data_offsets.")
    begin, end = offsets
    nbytes = prod(shape) * dtype.itemsize
    if end - begin != nbytes:
        raise ValueError(
            f"{where} spans {end - begin} bytes, but its shape needs {nbytes}."
        )
    if nbytes > limits.max_tensor_bytes:
        raise limit_error(where, "max_tensor_bytes", nbytes, limits.max_tensor_bytes)
    return TensorEntry(dtype, tuple(shape), data_start + begin, nbytes)


def _is_count(value: object) -> bool:
    return type(value) is int and value >= 0


def _require_exact_tiling(
    entries: Iterable[TensorEntry], data_start: int, file_size: int, *, label: str
) -> None:
    position = data_start
    for entry in sorted(entries, key=lambda entry: (entry.offset, entry.nbytes)):
        if entry.offset != position:
            raise ValueError(f"{label} has overlapping or non-contiguous tensor data.")
        position += entry.nbytes
    if position > file_size:
        raise ValueError(f"{label} is truncated inside its tensor data.")
    if position < file_size:
        raise ValueError(f"{label} has trailing bytes after its tensor data.")


def write_safetensors(
    path: Path,
    tensors: Mapping[str, Any],
    metadata: Mapping[str, str],
    *,
    digest: hashlib._Hash | None = None,
) -> None:
    """Write *tensors* (arrays with a dtype from :data:`SAFETENSORS_DTYPES`) to *path*.

    Each tensor is copied to the host only while it is written; the copy is
    not cached on the caller's arrays.
    Metadata and tensors are listed in a fixed order, so equal inputs give
    equal bytes. Wider items come first, as the reference implementation
    orders them, so every tensor is aligned to its item size and its view
    needs no copy. A *digest* is fed every byte written, which spares
    reading the file back to hash it.
    """

    order = sorted(tensors, key=lambda name: (-tensors[name].dtype.itemsize, name))
    header: dict[str, object] = {"__metadata__": dict(sorted(metadata.items()))}
    offset = 0
    for name in order:
        tensor = tensors[name]
        nbytes = _nbytes(tensor)
        header[name] = {
            "dtype": _CODES[np.dtype(tensor.dtype)],
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % _DATA_ALIGNMENT)
    chunks = itertools.chain(
        (struct.pack("<Q", len(encoded)), encoded),
        (_host_array(tensors[name]).reshape(-1).view(np.uint8) for name in order),
    )
    with path.open("wb") as handle:
        for chunk in chunks:
            handle.write(chunk)
            if digest is not None:
                digest.update(chunk)


def plan_shards(
    tensors: Mapping[str, Any], max_shard_bytes: int
) -> list[dict[str, Any]]:
    """Split *tensors*, in name order, into shards of at most *max_shard_bytes*.

    A tensor larger than the limit gets a shard of its own, and no tensors
    give one empty shard.

    Raises:
        ValueError: If *max_shard_bytes* is not a positive integer.
    """

    if type(max_shard_bytes) is not int or max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be a positive integer.")
    shards: list[dict[str, Any]] = [{}]
    size = 0
    for name in sorted(tensors):
        nbytes = _nbytes(tensors[name])
        if shards[-1] and size + nbytes > max_shard_bytes:
            shards.append({})
            size = 0
        shards[-1][name] = tensors[name]
        size += nbytes
    return shards


def tensor_bytes(tensors: Mapping[str, Any]) -> int:
    """The total byte size of *tensors*: arrays, shape structs or header entries."""

    return sum(map(_nbytes, tensors.values()))


def _nbytes(leaf: Any) -> int:
    return prod(leaf.shape) * np.dtype(leaf.dtype).itemsize


def _host_array(tensor: Any) -> np.ndarray:
    """The bytes of *tensor* on the host, as a contiguous array."""

    if isinstance(tensor, jax.Array) and any(
        device.platform != "cpu" for device in tensor.devices()
    ):
        # NumPy conversion caches an accelerator array's host copy on the
        # array for as long as it lives, which would keep the whole model on
        # the host after a save; converting a throwaway copy frees it after
        # this tensor is written. CPU arrays convert without a copy.
        tensor = jnp.copy(tensor)
    return np.ascontiguousarray(tensor)
