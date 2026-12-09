"""Small, shared helpers for durable, bounded and verified downloads and checkpoint I/O."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import warnings
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Literal, Protocol

from meristax import __version__

# Messages name at most this many items of a long list.
_PREVIEW = 8


class _BinaryReader(Protocol):
    def read(self, size: int = -1, /) -> bytes: ...

    def readinto(self, buffer: memoryview, /) -> int | None: ...


class _BinaryWriter(Protocol):
    def write(self, data: bytes, /) -> object: ...


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 digest of *path*."""

    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_verified(
    path: Path, expected: str | None, *, max_bytes: int, label: str
) -> bytearray:
    """Read all of *path*, at most *max_bytes*, through one open handle.

    With an *expected* SHA-256 or git blob ID (see :func:`require_digest`),
    the bytes are checked against it, and the returned bytes are the bytes
    hashed, so parsing them leaves no window in which the file could change
    between its check and its use. ``None`` reads within the bounds alone.
    """

    with path.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if size > max_bytes:
            raise ValueError(f"{label} exceeds the {max_bytes}-byte size limit.")
        data = bytearray(size)
        readinto_exact(handle, memoryview(data), label=label)
        require_exhausted(handle, label=label)
    if expected is not None:
        require_digest(data, expected, label=label)
    return data


def readinto_exact(handle: _BinaryReader, buffer: memoryview, *, label: str) -> None:
    """Fill *buffer* from *handle*, raising if the stream ends first."""

    position = 0
    while position < len(buffer):
        read = handle.readinto(buffer[position:])
        if not read:
            raise ValueError(f"{label} was truncated while it was read.")
        position += read


def require_exhausted(handle: _BinaryReader, *, label: str) -> None:
    """Raise if *handle*, read up to the size its file had when opened, holds more."""

    if handle.read(1):
        raise ValueError(f"{label} grew while it was read.")


def require_digest(data: bytes | bytearray, expected: str, *, label: str) -> None:
    """Check *data* against a trusted SHA-256 or git blob ID.

    The Hugging Face Hub states a SHA-256 for files it stores in LFS and only
    the git blob ID (40 hexadecimal digits, a SHA-1 over a ``blob <size>``
    header and the content) for small files it stores in git, such as JSON
    configuration.
    """

    digest = new_digest(expected, len(data))
    digest.update(data)
    require_sha256(digest.hexdigest(), expected, label=label)


def new_digest(expected: str, size: int) -> hashlib._Hash:
    """Return the hash to feed *size* bytes that :func:`require_digest` checks."""

    if len(expected) == 40:
        return hashlib.sha1(b"blob %d\0" % size, usedforsecurity=False)
    return hashlib.sha256()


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


def read_sha256_record(path: Path) -> tuple[str, tuple[int, int]]:
    """Return the digest in a checksum record and the size and mtime it covers."""

    try:
        record = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Checksum file {path!s} is not valid JSON: {error}"
        ) from error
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
) -> Literal["recorded", "hashed"] | None:
    """Check a cached download against a trusted SHA-256.

    *expected_sha256* is a digest trusted independently of the cache, given by
    the caller or pinned for the file. A file that does not match it is stale,
    and ``None`` tells the caller to download it again; an unreadable record
    then counts as missing. Without it, the file must match the digest
    recorded when it was downloaded; a missing or unreadable record or a
    mismatch raises, since nothing else says what the file should be.

    A file whose size and mtime match its record is not hashed again, unless
    *content*, the bytes the caller read from it and will use, is given: those
    bytes are then hashed. A verified file without a current record gets one.

    Returns:
        ``"recorded"`` if the file's record vouched for it, ``"hashed"`` if
        its bytes were hashed, or ``None`` if it is stale.
    """

    record_path = sha256_record_path(path)
    recorded: str | None = None
    recorded_stat: tuple[int, int] | None = None
    if record_path.exists():
        try:
            recorded, recorded_stat = read_sha256_record(record_path)
        except ValueError as error:
            if expected_sha256 is None:
                raise ValueError(
                    f"{error} Delete {path!s} and its checksum file to download it "
                    "again."
                ) from error
    trusted = expected_sha256 or recorded
    if trusted is None:
        raise ValueError(
            f"No trusted SHA-256 digest for cached file {path!s}: it has no "
            "checksum file and no digest is pinned for it. Pass expected_sha256 "
            "or delete the file to download it again."
        )

    current_stat = _size_and_mtime(path)
    if content is None and recorded_stat == current_stat:
        return "recorded" if recorded == trusted else None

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
    return "hashed"


class _HttpResponse(Protocol):
    @property
    def headers(self) -> Mapping[str, str]: ...

    @property
    def history(self) -> Sequence[_HttpResponse]: ...


class _StreamingResponse(Protocol):
    @property
    def headers(self) -> Mapping[str, str]: ...

    def iter_bytes(self, chunk_size: int | None = None) -> Iterable[bytes]: ...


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
    for chunk in response.iter_bytes(chunk_size=65_536):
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


def canonical_json(payload: Any, *, label: str) -> bytes:
    """Encode *payload* as compact, key-sorted UTF-8 JSON, so equal values give equal bytes.

    Raises:
        ValueError: If *payload* holds anything but objects with string keys,
            arrays, strings, finite numbers, booleans and null.
    """

    try:
        text = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{label} must hold only JSON values (objects with string keys, "
            f"arrays, strings, finite numbers, booleans and null): {error}"
        ) from error
    return text.encode()


def unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """``object_pairs_hook`` that rejects duplicate keys instead of keeping the last."""

    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON object contains duplicate key {key!r}.")
        result[key] = value
    return result


def parse_json_object(data: bytes | bytearray, *, label: str) -> dict[str, Any]:
    """Parse *data* as one JSON object whose keys are unique.

    Raises:
        ValueError: If *data* is not valid JSON or not an object.
    """

    try:
        payload = json.loads(data, object_pairs_hook=unique_json_object)
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"{label} is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must hold a JSON object.")
    return payload


def parse_document(
    data: bytes | bytearray,
    *,
    format: str,
    version: int,
    fields: Collection[str],
    artifact: str,
    label: str,
) -> dict[str, Any]:
    """Parse the JSON document of a Meristax *artifact*, such as a ``config.json``.

    It must hold exactly ``format``, ``format_version`` and *fields*, with
    the given *format* and *version*.

    Raises:
        ValueError: If the document is not such an object; a newer
            ``format_version`` asks to upgrade Meristax.
    """

    document = parse_json_object(data, label=label)
    found = document.get("format")
    if found != format:
        raise ValueError(
            f"{label} has format {found!r} instead of {format!r}, so it is not a "
            f"{artifact}."
        )
    found = document.get("format_version")
    if type(found) is not int or found != version:
        raise ValueError(
            f"{label} uses format_version {found!r}; Meristax {__version__} reads "
            f"version {version}. Upgrade Meristax."
        )
    return require_fields(document, {"format", "format_version", *fields}, label=label)


def require_fields(
    payload: object, fields: Collection[str], *, label: str
) -> dict[str, Any]:
    """Return *payload* if it is a JSON object holding exactly *fields*.

    Raises:
        ValueError: Naming the missing and unknown fields otherwise.
    """

    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object.")
    missing = sorted(set(fields) - payload.keys())
    unknown = sorted(payload.keys() - set(fields))
    if missing or unknown:
        raise ValueError(
            f"{label} is missing {missing or 'nothing'} and has unknown fields "
            f"{unknown or 'none'}."
        )
    return payload


def preview(names: Collection[str]) -> str:
    """Name up to a few of *names*, counting the rest."""

    shown = sorted(names)[:_PREVIEW]
    rest = len(names) - len(shown)
    return ", ".join(shown) + (f" and {rest} more" if rest else "")


def require_replaceable(
    path: Path, is_own_file: Callable[[str], object], *, artifact: str
) -> None:
    """Refuse to let a save replace *path* unless it holds only files of *artifact*.

    A save replaces its whole directory, so a directory that also holds other
    files, such as the ``README.md`` of a downloaded repository, is refused
    instead of emptied.
    """

    if not path.exists():
        return
    if not path.is_dir():
        raise ValueError(
            f"{path} exists and is not a directory; save the {artifact} elsewhere."
        )
    foreign = [entry.name for entry in path.iterdir() if not is_own_file(entry.name)]
    if foreign:
        raise ValueError(
            f"{path} holds files that are not part of a {artifact}: "
            f"{preview(foreign)}. Saving replaces the whole directory, so save to "
            "a new or empty directory, or move those files out first."
        )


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


def _size_and_mtime(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns
