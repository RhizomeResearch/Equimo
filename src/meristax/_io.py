"""Small, shared helpers for durable, bounded and verified downloads and checkpoint I/O."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import warnings
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Protocol

_COPY_CHUNK_SIZE = 1024 * 1024


class _BinaryReader(Protocol):
    def read(self, size: int = -1, /) -> bytes: ...


class _BinaryWriter(Protocol):
    def write(self, data: bytes, /) -> object: ...


class _SeekableBinaryReader(_BinaryReader, Protocol):
    def tell(self) -> int: ...

    def seek(self, offset: int, whence: int = 0, /) -> int: ...


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 digest of *path*."""

    with path.open("rb") as handle:
        return HashingReader(handle).hexdigest()


class HashingReader:
    """Read a binary stream while hashing every byte read from it.

    Whatever consumes the stream through this reader and the digest it returns
    then cover the same bytes, even if the underlying file changes meanwhile.
    """

    def __init__(self, source: _BinaryReader):
        self._source = source
        self._digest = hashlib.sha256()

    def read(self, size: int = -1, /) -> bytes:
        data = self._source.read(size)
        self._digest.update(data)
        return data

    def hexdigest(self) -> str:
        """Read the rest of the stream and return the SHA-256 of all of it."""

        while self.read(_COPY_CHUNK_SIZE):
            pass
        return self._digest.hexdigest()


def sha256_stream(handle: _SeekableBinaryReader) -> str:
    """Hash a seekable stream without changing its current position."""

    position = handle.tell()
    handle.seek(0)
    digest = HashingReader(handle).hexdigest()
    handle.seek(position)
    return digest


def validate_sha256(value: str, *, label: str) -> str:
    """Validate and normalize a hexadecimal SHA-256 digest."""

    value = value.lower()
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{label} must be a 64-character hexadecimal SHA-256 digest.")
    return value


def require_sha256(actual: str, expected: str, *, label: str) -> None:
    """Raise when the *actual* digest of *label* differs from the trusted one."""

    if actual != expected:
        raise ValueError(
            f"{label} checksum mismatch: expected {expected}, got {actual}."
        )


def sha256_record_path(path: Path) -> Path:
    """Return the file that records the verified SHA-256 of *path*."""

    return path.with_name(f"{path.name}.sha256")


def read_sha256_record(path: Path) -> tuple[str, tuple[int, int] | None]:
    """Return the digest in a checksum record and the size and mtime it covers.

    A record holding only a hexadecimal digest has no size and mtime, so the
    file it covers is hashed again before it is trusted.
    """

    payload = path.read_text().strip()
    try:
        record = json.loads(payload)
    except json.JSONDecodeError:
        return validate_sha256(payload, label=f"Checksum file {path!s}"), None
    if not isinstance(record, dict):
        raise ValueError(f"Checksum file {path!s} must contain a JSON object.")
    checksum = record.get("sha256")
    size = record.get("size")
    mtime_ns = record.get("mtime_ns")
    if (
        not isinstance(checksum, str)
        or not isinstance(size, int)
        or not isinstance(mtime_ns, int)
        or size < 0
        or mtime_ns < 0
    ):
        raise ValueError(
            f"Checksum file {path!s} contains invalid verification metadata."
        )
    return (
        validate_sha256(checksum, label=f"Checksum file {path!s}"),
        (size, mtime_ns),
    )


def write_sha256_record(
    path: Path, checksum: str, *, source: Path | None = None
) -> None:
    """Record the SHA-256, size and mtime of *path* beside it.

    Pass the staged file that will replace *path* as *source* to write the
    record before committing it: a rename keeps the size and mtime, and an
    interrupted write then never leaves a cached file without its record.
    The file *path* still holds is deleted first, so an interruption before
    the commit cannot leave it beside a record that describes *source*.
    """

    if source is None:
        stat = path.stat()
    else:
        stat = source.stat()
        path.unlink(missing_ok=True)
    payload = {
        "sha256": checksum,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    with atomic_file(sha256_record_path(path)) as temporary:
        temporary.write_text(json.dumps(payload, sort_keys=True) + "\n")


def verify_cached_file(
    path: Path, expected_sha256: str | None, *, content: bytes | None = None
) -> str | None:
    """Check a cached download against a trusted SHA-256.

    *expected_sha256* is a digest trusted independently of the cache, given by
    the caller or pinned for the file. A file that does not match it is stale,
    and ``None`` tells the caller to download it again. Without it, the file
    must match the digest recorded when it was downloaded; a missing record or
    a mismatch raises, since nothing else says what the file should be.

    A file whose size and mtime match its record is not hashed again, unless
    *content*, the bytes the caller read from it and will use, is given: those
    bytes are then hashed. A verified file without a current record gets one.

    Returns:
        The trusted digest the file matched, so a caller that reads the file
        again can check those bytes against it, or ``None`` if it is stale.
    """

    record_path = sha256_record_path(path)
    recorded: str | None = None
    recorded_stat: tuple[int, int] | None = None
    if record_path.exists():
        recorded, recorded_stat = read_sha256_record(record_path)
    trusted = expected_sha256 or recorded
    if trusted is None:
        raise ValueError(
            f"No trusted SHA-256 digest for cached file {path!s}: it has no "
            "checksum file and no digest is pinned for it. Pass expected_sha256 "
            "or delete the file to download it again."
        )

    stat = path.stat()
    current_stat = (stat.st_size, stat.st_mtime_ns)
    if content is None and recorded_stat == current_stat:
        return trusted if recorded == trusted else None

    actual = (
        sha256_file(path) if content is None else hashlib.sha256(content).hexdigest()
    )
    if actual != trusted:
        if expected_sha256 is not None:
            return None
        raise ValueError(
            f"Cached file checksum mismatch for {path!s}: expected {trusted}, "
            f"got {actual}. Delete the file to download it again."
        )
    if recorded != actual or recorded_stat != current_stat:
        try:
            write_sha256_record(path, actual)
        except OSError as error:
            warnings.warn(
                f"Could not record a checksum for cached file {path!s}: {error}. "
                "The file remains loadable from this read-only cache.",
                RuntimeWarning,
                stacklevel=2,
            )
    return trusted


class _HttpResponse(Protocol):
    @property
    def headers(self) -> Mapping[str, str]: ...

    @property
    def history(self) -> Sequence[_HttpResponse]: ...


class _StreamingResponse(Protocol):
    @property
    def headers(self) -> Mapping[str, str]: ...

    def iter_content(self, chunk_size: int) -> Iterable[bytes]: ...


def response_sha256(response: _HttpResponse) -> str | None:
    """Return the SHA-256 a server states for a response body, if any.

    Hugging Face sends a file's SHA-256 as ``X-Linked-Etag`` on the redirect to
    its CDN, whose own ``ETag`` is a different 64-digit hash, so that header is
    looked for on every redirect before the final response's ``ETag``.
    """

    for name, responses in (
        ("X-Linked-Etag", (*response.history, response)),
        ("ETag", (response,)),
    ):
        for candidate in responses:
            value = candidate.headers.get(name)
            if not isinstance(value, str):
                continue
            value = value.strip().strip('"').removeprefix("sha256:")
            try:
                return validate_sha256(value, label=name)
            except ValueError:
                continue
    return None


def copy_response(
    response: _StreamingResponse,
    destination: _BinaryWriter,
    max_bytes: int,
    *,
    label: str,
) -> str:
    """Copy a streamed response body within *max_bytes* and return its SHA-256."""

    content_length = _content_length(response.headers)
    if content_length is not None and content_length > max_bytes:
        raise ValueError(f"{label} exceeds the {max_bytes}-byte size limit.")
    digest = hashlib.sha256()
    total = 0
    for chunk in response.iter_content(chunk_size=65_536):
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"{label} exceeds the {max_bytes}-byte size limit.")
        digest.update(chunk)
        destination.write(chunk)
    return digest.hexdigest()


def _content_length(headers: Mapping[str, str]) -> int | None:
    value = headers.get("Content-Length")
    if not isinstance(value, str):
        return None
    try:
        content_length = int(value)
    except ValueError:
        return None
    return content_length if content_length >= 0 else None


@contextmanager
def atomic_file(path: Path) -> Generator[Path]:
    """Yield a same-directory temporary path and atomically replace *path*."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def atomic_directory(path: Path) -> Generator[Path]:
    """Stage a directory and replace *path* only after a successful write."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    )
    committed = False
    try:
        yield temporary
        _replace_directory(temporary, path)
        committed = True
    finally:
        if not committed:
            shutil.rmtree(temporary, ignore_errors=True)


def read_limited(handle: _BinaryReader, max_bytes: int, *, label: str) -> bytes:
    """Read at most *max_bytes* and reject larger streams."""

    payload = handle.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError(f"{label} exceeds the {max_bytes}-byte size limit.")
    return payload


def copy_limited(
    source: _BinaryReader,
    destination: _BinaryWriter,
    max_bytes: int,
    *,
    label: str,
) -> int:
    """Copy a stream while enforcing an upper byte bound."""

    total = 0
    while chunk := source.read(_COPY_CHUNK_SIZE):
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"{label} exceeds the {max_bytes}-byte size limit.")
        destination.write(chunk)
    return total


@contextmanager
def file_lock(path: Path) -> Generator[None]:
    """Hold a portable exclusive process lock for *path*."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":  # pragma: no cover - exercised on Windows CI.
            import msvcrt

            if path.stat().st_size == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _replace_directory(source: Path, destination: Path) -> None:
    if not destination.exists() and not destination.is_symlink():
        os.replace(source, destination)
        return

    backup = Path(
        tempfile.mkdtemp(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".backup",
        )
    )
    backup.rmdir()
    os.replace(destination, backup)
    try:
        os.replace(source, destination)
    except BaseException:
        os.replace(backup, destination)
        raise
    else:
        if backup.is_dir() and not backup.is_symlink():
            shutil.rmtree(backup)
        else:
            with suppress(FileNotFoundError):
                backup.unlink()
