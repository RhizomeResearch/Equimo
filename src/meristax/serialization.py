import hashlib
import json
import os
import tarfile
import tempfile
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, cast

import equinox as eqx
import jax
import jax.tree_util as jtu
import lz4.frame
import requests
from loguru import logger

from meristax import __version__
from meristax._checkpoint_limits import (
    DEFAULT_CHECKPOINT_LIMITS,
    CheckpointLimits,
    LimitedReader,
    SeekableReader,
    array_template,
    resolve_limits,
    scan_array_stream,
)
from meristax._io import (
    HashingReader,
    atomic_directory,
    atomic_file,
    copy_limited,
    copy_response,
    file_lock,
    read_limited,
    require_sha256,
    response_sha256,
    sha256_file,
    sha256_stream,
    validate_sha256,
    verify_cached_file,
    write_sha256_record,
)
from meristax._legacy_layouts import (
    legacy_layout,
    legacy_leaves_with_path,
    restore_layout,
)
from meristax._pretrained import (
    DEFAULT_REPOSITORY_REVISION,
    PRETRAINED_ARCHIVE_SHA256,
    pinned_sha256,
)
from meristax.registry import _SAFE_IDENTIFIER_RE

DEFAULT_REPOSITORY_URL = (
    "https://huggingface.co/poiretclement/equimo/resolve/"
    f"{DEFAULT_REPOSITORY_REVISION}/models/default"
)

_CHECKPOINT_FORMAT = "meristax.model.checkpoint"
_LEGACY_CHECKPOINT_FORMAT = "equimo.model.checkpoint"
_SUPPORTED_CHECKPOINT_FORMATS = frozenset(
    (_CHECKPOINT_FORMAT, _LEGACY_CHECKPOINT_FORMAT)
)
_CHECKPOINT_FORMAT_VERSION = 1
_CHECKPOINT_MEMBER_ORDER = ("metadata.json", "weights.eqx")
_CHECKPOINT_MEMBERS = frozenset(_CHECKPOINT_MEMBER_ORDER)
_VERSIONED_METADATA_FIELDS = frozenset(
    (
        "format",
        "format_version",
        "weights_sha256",
        "model_class",
        "model_signature",
    )
)
_MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024 * 1024


@dataclass(frozen=True)
class CheckpointInfo:
    """Validated identity information for a local Meristax checkpoint.

    ``verified`` means that versioned metadata and the serialized weight digest
    were internally validated. Model compatibility is additionally checked when
    a model is supplied to :func:`inspect_checkpoint`. Legacy checkpoints expose
    a computed weight digest but always remain explicitly unverified.
    """

    path: Path
    format: str | None
    format_version: int | None
    weights_sha256: str
    model_class: str | None
    model_signature: str | None
    meristax_version: str | None
    verified: bool
    legacy: bool


def _validate_identifier(identifier: str) -> None:
    """Raise ValueError if *identifier* contains characters unsafe for use in
    file paths or URLs (e.g. ``..``, ``/``, ``?``).
    """
    if not _SAFE_IDENTIFIER_RE.fullmatch(identifier):
        raise ValueError(
            f"Unsafe model identifier: {identifier!r}. "
            "Only alphanumeric characters, hyphens, and underscores are allowed."
        )


def _decompress_archive(
    path: Path,
    *,
    expected_sha256: str | None = None,
    limits: CheckpointLimits | None = None,
) -> Path:
    """Decompress a ``.tar.lz4`` archive to a managed sibling directory.

    The archive is read through one open handle and hashed once. A
    ``.complete`` sentinel records the size, mtime and SHA-256 of the archive
    an extraction came from. When the size and mtime still match, the archive
    is hashed to confirm that digest; otherwise it is hashed while it is
    extracted. A trusted *expected_sha256* must match the digest before an
    extraction is reused or committed, so the bytes extracted are the bytes
    verified. An interrupted extraction leaves no sentinel and is retried on
    the next call. The cache name retains the full archive name so a
    caller-owned ``foo/`` is never replaced for ``foo.tar.lz4``.

    Returns:
        Path to the decompressed directory.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint archive does not exist: {path!s}")
    decompressed_dir = path.with_name(f"{path.name}.extracted")
    sentinel = decompressed_dir / ".complete"
    with path.open("rb") as handle:
        archive = _OpenArchive(path, handle, resolve_limits(limits), expected_sha256)
        if archive.extraction_is_current(sentinel):
            return decompressed_dir
        with file_lock(path.with_name(f"{path.name}.extracted.lock")):
            if archive.extraction_is_current(sentinel):
                return decompressed_dir
            with atomic_directory(decompressed_dir) as temporary:
                identity = archive.extract(temporary)
                (temporary / ".complete").write_text(_canonical_json(identity))
    return decompressed_dir


class _OpenArchive:
    """A checkpoint archive read through one open handle and hashed once."""

    def __init__(
        self,
        path: Path,
        handle: BinaryIO,
        limits: CheckpointLimits,
        expected_sha256: str | None,
    ):
        self.path = path
        self.handle = handle
        self.limits = limits
        self.expected_sha256 = expected_sha256
        self.stat = self._current_stat()
        if self.stat["archive_size"] > limits.max_archive_bytes:
            raise ValueError("Checkpoint archive exceeds its compressed byte limit.")
        self.sha256: str | None = None

    def _current_stat(self) -> dict[str, int]:
        stat = os.fstat(self.handle.fileno())
        return {"archive_size": stat.st_size, "archive_mtime_ns": stat.st_mtime_ns}

    def extraction_is_current(self, sentinel: Path) -> bool:
        """Whether *sentinel* records an extraction of these bytes."""
        try:
            recorded = json.loads(sentinel.read_text())
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(recorded, dict) or any(
            recorded.get(name) != value for name, value in self.stat.items()
        ):
            return False
        if self.expected_sha256 not in (None, recorded.get("archive_sha256")):
            # Extracted from other bytes; extracting again checks these ones.
            return False
        if self.sha256 is None:
            self.sha256 = self._read(self._check_expansion)
        return recorded == {**self.stat, "archive_sha256": self.sha256}

    def extract(self, destination: Path) -> dict[str, int | str]:
        """Extract the archive into *destination* and return its identity."""
        self.sha256 = self._read(
            lambda source: _extract_model_archive(
                source, destination, limits=self.limits
            )
        )
        if self._current_stat() != self.stat:
            raise ValueError(
                f"Checkpoint archive changed while it was being extracted: {self.path!s}."
            )
        return {**self.stat, "archive_sha256": self.sha256}

    def _check_expansion(self, source: BinaryIO) -> None:
        # Extraction enforces the expanded-byte limit; reusing an extraction
        # must too when the caller lowered it.
        if (
            self.limits.max_expanded_bytes
            < DEFAULT_CHECKPOINT_LIMITS.max_expanded_bytes
        ):
            with lz4.frame.open(source, "rb") as decoded:
                LimitedReader(decoded, self.limits.max_expanded_bytes).drain()

    def _read(self, consume: Callable[[BinaryIO], None]) -> str:
        """Pass every archive byte to *consume* once and return their SHA-256."""
        self.handle.seek(0)
        source = HashingReader(self.handle)
        try:
            consume(cast(BinaryIO, source))
        except (EOFError, RuntimeError, tarfile.TarError, ValueError) as error:
            # Bytes other than the trusted ones explain any failure to read them.
            self._require_expected(source.hexdigest())
            if isinstance(error, ValueError):
                raise
            raise ValueError(
                f"Invalid checkpoint archive {self.path!s}: {error}"
            ) from error
        sha256 = source.hexdigest()
        self._require_expected(sha256)
        return sha256

    def _require_expected(self, sha256: str) -> None:
        if self.expected_sha256 is not None:
            require_sha256(sha256, self.expected_sha256, label="Checkpoint archive")


def _extract_model_archive(
    stream: BinaryIO, destination: Path, *, limits: CheckpointLimits
) -> None:
    found: set[str] = set()
    total_size = 0
    with lz4.frame.open(stream, "rb") as compressed:
        decoded = LimitedReader(compressed, limits.max_expanded_bytes)
        with tarfile.open(fileobj=cast(BinaryIO, decoded), mode="r|") as archive:
            for member in archive:
                if member.name not in _CHECKPOINT_MEMBERS:
                    raise ValueError(
                        f"Checkpoint archive contains unexpected member {member.name!r}."
                    )
                if member.name in found:
                    raise ValueError(
                        f"Checkpoint archive contains duplicate member {member.name!r}."
                    )
                if len(found) >= limits.max_member_count:
                    raise ValueError(
                        "Checkpoint archive exceeds its member count limit."
                    )
                if not member.isfile():
                    raise ValueError(
                        f"Checkpoint archive member {member.name!r} must be a file."
                    )
                member_limit = (
                    min(limits.max_metadata_bytes, limits.max_member_bytes)
                    if member.name == "metadata.json"
                    else limits.max_member_bytes
                )
                if member.size > member_limit:
                    raise ValueError(
                        f"Checkpoint archive member {member.name!r} exceeds the "
                        f"{member_limit}-byte size limit."
                    )
                total_size += member.size
                if total_size > limits.max_expanded_bytes:
                    raise ValueError("Checkpoint archive exceeds its size limit.")
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(
                        f"Checkpoint archive member {member.name!r} could not be read."
                    )
                with (destination / member.name).open("wb") as output:
                    copied = copy_limited(
                        source,
                        output,
                        member_limit,
                        label=f"Checkpoint archive member {member.name!r}",
                    )
                if copied != member.size:
                    raise ValueError(
                        f"Checkpoint archive member {member.name!r} is truncated."
                    )
                found.add(member.name)
        decoded.drain()
    missing = _CHECKPOINT_MEMBERS - found
    if missing:
        raise ValueError(
            "Checkpoint archive is missing required members: "
            + ", ".join(sorted(missing))
            + "."
        )


def _canonical_json(payload: dict) -> str:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _unique_metadata_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Checkpoint metadata contains duplicate key {key!r}.")
        result[key] = value
    return result


def _write_metadata(path: Path, metadata: dict) -> None:
    path.write_text(_canonical_json(metadata), encoding="utf-8")


def _write_deterministic_archive(path: Path, directory: Path) -> None:
    with (
        lz4.frame.open(
            path,
            "wb",
            block_size=lz4.frame.BLOCKSIZE_MAX4MB,
            block_linked=True,
            compression_level=0,
            content_checksum=True,
            block_checksum=True,
            auto_flush=False,
            source_size=0,
        ) as output,
        tarfile.open(
            fileobj=output,
            mode="w",
            format=tarfile.PAX_FORMAT,
        ) as archive,
    ):
        for name in _CHECKPOINT_MEMBER_ORDER:
            source = directory / name
            info = tarfile.TarInfo(name=name)
            info.size = source.stat().st_size
            info.mtime = 0
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            with source.open("rb") as handle:
                archive.addfile(info, handle)


def save_model(
    path: str | os.PathLike[str],
    model: eqx.Module,
    model_config: dict,
    torch_hub_cfg: list[str] | dict | None = None,
    timm_cfg: list | None = None,
    compression: bool = True,
) -> Path:
    """Save an Equinox model with its configuration and metadata to disk.

    Args:
        path: Target path. When *compression* is ``True`` and *path* does not
            end with ``.tar.lz4``, the suffix is appended automatically.
        model: The Equinox model to save. Saved dtype is preserved — bf16 models
            are serialised in bf16.
        model_config: Hyperparameter dictionary used to reconstruct the model.
        torch_hub_cfg: Optional torch-hub configuration (list or dict).
            Defaults to ``{}`` when ``None``.
        timm_cfg: Optional timm configuration list.
            Defaults to ``[]`` when ``None``.
        compression: If ``True`` (default), create a LZ4-compressed tar archive.
            If ``False``, write a plain directory.

    Returns:
        The exact path written. A ``.tar.lz4`` suffix is included when it was
        appended automatically.
    """
    path = Path(path)
    # Guard against mutable-default aliasing from callers.
    torch_hub_cfg = torch_hub_cfg if torch_hub_cfg is not None else {}
    timm_cfg = timm_cfg if timm_cfg is not None else []

    logger.info(f"Saving model to {path}...")

    metadata = {
        "format": _CHECKPOINT_FORMAT,
        "format_version": _CHECKPOINT_FORMAT_VERSION,
        "model_config": model_config,
        "torch_hub_cfg": torch_hub_cfg,
        "timm": timm_cfg,
        "jax_version": jax.__version__,
        "equinox_version": eqx.__version__,
        "meristax_version": __version__,
        "model_class": _model_class(model),
        "model_signature": _model_signature(model),
    }

    if compression:
        logger.info("Compressing...")
        if not path.name.endswith(".tar.lz4"):
            path = path.with_name(path.name + ".tar.lz4")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            eqx.tree_serialise_leaves(tmp_path / "weights.eqx", model)
            metadata["weights_sha256"] = sha256_file(tmp_path / "weights.eqx")
            _write_metadata(tmp_path / "metadata.json", metadata)

            path.parent.mkdir(parents=True, exist_ok=True)
            with atomic_file(path) as temporary_archive:
                _write_deterministic_archive(temporary_archive, tmp_path)
    else:
        with atomic_directory(path) as temporary:
            eqx.tree_serialise_leaves(temporary / "weights.eqx", model)
            metadata["weights_sha256"] = sha256_file(temporary / "weights.eqx")
            _write_metadata(temporary / "metadata.json", metadata)

    logger.debug(f"Metadata: {metadata}")

    logger.info("Model successfully saved.")
    return path


def download(
    identifier: str,
    repository: str,
    timeout: int = 60,
    expected_sha256: str | None = None,
    *,
    limits: CheckpointLimits | None = None,
) -> Path:
    """Download a model archive from a remote repository.

    Archives are cached under ``~/.cache/meristax/<model>/``, in a subdirectory
    keyed by repository unless it is :data:`DEFAULT_REPOSITORY_URL`. A cached
    archive that does not match ``expected_sha256`` or the pinned digest is
    downloaded again; without either, it must match the digest recorded when
    it was downloaded.

    Args:
        identifier: Unique model identifier. Must contain only alphanumeric
            characters, hyphens, and underscores (validated to prevent path
            traversal).
        repository: Base URL of the repository.
        timeout: HTTP request timeout in seconds. Defaults to 60.
        expected_sha256: Optional trusted SHA-256 digest for the complete archive.
            Without it, the digest pinned for the default repository or the
            server's SHA-256 ETag is used, and the download fails if neither
            exists.
        limits: Optional byte and array limits. The compressed-byte limit also
            applies when a cached archive is reused.

    Returns:
        Local path to the downloaded (and cached) archive.

    Raises:
        ValueError: If *identifier* contains unsafe characters, if no trusted
            digest is available, if a download does not match it, or if a
            cached archive with only a recorded digest does not match that.
        requests.HTTPError: If the server returns a 4xx or 5xx response.
    """
    return _download(identifier, repository, timeout, expected_sha256, limits=limits)[0]


def _download(
    identifier: str,
    repository: str,
    timeout: int = 60,
    expected_sha256: str | None = None,
    *,
    limits: CheckpointLimits | None = None,
) -> tuple[Path, str]:
    """Download an archive as :func:`download` does.

    Returns:
        The archive's path and the trusted digest it matched, which a reader
        of the archive checks the bytes it reads against.
    """
    limits = resolve_limits(limits)
    _validate_identifier(identifier)
    if expected_sha256 is None:
        expected_sha256 = pinned_sha256(
            PRETRAINED_ARCHIVE_SHA256,
            identifier,
            repository,
            default_repository=DEFAULT_REPOSITORY_URL,
        )
    if expected_sha256 is not None:
        expected_sha256 = validate_sha256(expected_sha256, label="expected_sha256")
    logger.info(f"Downloading {identifier}...")

    repository = repository.rstrip("/")
    model = identifier.split("_")[0]
    url = f"{repository}/{model}/{identifier}.tar.lz4"
    cache_dir = Path(f"~/.cache/meristax/{model}").expanduser()
    if repository != DEFAULT_REPOSITORY_URL:
        # Other repositories get their own directory, so a same-named archive
        # from one never stands in for another's.
        cache_dir /= hashlib.sha256(repository.encode()).hexdigest()[:16]
    path = cache_dir / f"{identifier}.tar.lz4"

    if path.exists():
        if path.stat().st_size > limits.max_archive_bytes:
            raise ValueError("Cached archive exceeds its compressed byte limit.")
        verified_checksum = verify_cached_file(path, expected_sha256)
        if verified_checksum is not None:
            logger.info("Archive already downloaded, using cached file.")
            return path, verified_checksum
        logger.info(
            "Cached archive does not match its trusted digest; downloading again."
        )

    with atomic_file(path) as temporary:
        with requests.get(url, stream=True, timeout=timeout, verify=True) as res:
            res.raise_for_status()
            trusted_checksum = expected_sha256 or response_sha256(res)
            if trusted_checksum is None:
                raise ValueError(
                    f"No trusted SHA-256 digest for {identifier!r}: the server sent "
                    "no SHA-256 ETag and no digest is pinned for it. Pass "
                    "expected_sha256."
                )
            with temporary.open("wb") as output:
                actual_checksum = copy_response(
                    res,
                    output,
                    min(_MAX_DOWNLOAD_BYTES, limits.max_archive_bytes),
                    label=f"Download for {identifier!r}",
                )
        require_sha256(
            actual_checksum,
            trusted_checksum,
            label=f"Downloaded archive {identifier!r}",
        )
        write_sha256_record(path, actual_checksum, source=temporary)

    return path, actual_checksum


def _resolve_weights_dir(
    identifier: str | None,
    path: str | os.PathLike[str] | None,
    repository: str,
    expected_sha256: str | None,
    limits: CheckpointLimits,
) -> Path:
    """Return the local directory containing ``weights.eqx``.

    Handles downloading (when *identifier* is given) and decompression of
    ``.tar.lz4`` archives transparently. A local archive is checked against
    *expected_sha256*, and a downloaded one against the digest the download
    verified, while it is read for extraction.

    Raises:
        ValueError: If both or neither of *identifier*/*path* are provided.
    """
    if identifier is None and path is None:
        raise ValueError(
            "Both `identifier` and `path` are None. Please provide one of them."
        )
    if identifier is not None and path is not None:
        raise ValueError(
            "Both `identifier` and `path` are defined. Please provide only one of them."
        )
    if path is not None:
        path = Path(path)

    if identifier is not None:
        path, expected_sha256 = _download(
            identifier, repository, expected_sha256=expected_sha256, limits=limits
        )
    elif expected_sha256 is not None:
        assert path is not None
        if path.is_dir() or not path.name.endswith(".tar.lz4"):
            raise ValueError(
                "expected_sha256 applies to a .tar.lz4 archive; use "
                "expected_weights_sha256 for a checkpoint directory."
            )
        expected_sha256 = validate_sha256(expected_sha256, label="expected_sha256")

    assert path is not None
    if path.name.endswith(".tar.lz4"):
        logger.info("Decompressing...")
        path = _decompress_archive(path, expected_sha256=expected_sha256, limits=limits)

    return path


def inspect_checkpoint(
    path: str | os.PathLike[str],
    *,
    model: eqx.Module | None = None,
    allow_legacy: bool = False,
    expected_weights_sha256: str | None = None,
    expected_model_config: dict | None = None,
    limits: CheckpointLimits | None = None,
) -> CheckpointInfo:
    """Inspect and validate a local checkpoint without deserializing its weights.

    Compressed archives are safely extracted with exact member and size checks.
    Versioned checkpoints validate their metadata schema and serialized weight
    digest. When *model* is supplied, its class and array-leaf structure must
    match. Schema-less v2-alpha checkpoints are rejected unless
    *allow_legacy=True*; allowed legacy results expose a computed digest but are
    always marked as unverified.

    ``verified`` describes checkpoint-internal integrity. Supplying *model*
    additionally makes successful return evidence that model compatibility was
    checked.

    Args:
        path: Local uncompressed checkpoint directory or ``.tar.lz4`` archive.
            No download is attempted.
        model: Optional model whose class and array-leaf structure must match.
        allow_legacy: Explicitly allow a schema-less v2-alpha checkpoint.
        expected_weights_sha256: Optional trusted digest of ``weights.eqx``.
            Checked independently of metadata, including for legacy checkpoints
            and reused extraction caches. Obtain it from an admitted artifact.
        expected_model_config: Optional exact, JSON-serializable constructor
            configuration to compare with ``model_config`` in the metadata.
            Object order is ignored and tuples compare as JSON arrays. This
            checks recorded configuration, not the supplied model's static
            fields; construct that model using the same admitted configuration.
        limits: Optional checkpoint resource limits. Tensor headers and payload
            sizes are checked without allocating arrays.

    Returns:
        Immutable checkpoint identity and verification information. ``path`` is
        the caller's path as a ``Path``, not an extraction-cache path.
    """

    info, _ = _inspect_checkpoint(
        path,
        model=model,
        allow_legacy=allow_legacy,
        expected_weights_sha256=expected_weights_sha256,
        expected_model_config=expected_model_config,
        limits=limits,
    )
    return info


def _inspect_checkpoint(
    path: str | os.PathLike[str],
    *,
    model: eqx.Module | None,
    allow_legacy: bool,
    expected_weights_sha256: str | None,
    expected_model_config: dict | None,
    limits: CheckpointLimits | None,
    staging: BinaryIO | None = None,
) -> tuple[CheckpointInfo, Any]:
    """Inspect a checkpoint and return the template its weights match.

    The template is *model*, or its older layout when the checkpoint stores
    values that Meristax no longer stores (see :mod:`meristax._legacy_layouts`).
    With *staging*, the weights are copied into it and the copy is what is
    checked.
    """

    limits = resolve_limits(limits)
    if expected_weights_sha256 is not None:
        expected_weights_sha256 = validate_sha256(
            expected_weights_sha256, label="expected_weights_sha256"
        )
    if expected_model_config is not None:
        if not isinstance(expected_model_config, dict):
            raise ValueError(
                "expected_model_config must be a JSON-serializable object."
            )
        # Validate before extracting or reading a potentially large checkpoint.
        _canonical_json(expected_model_config)

    source_path = Path(path)
    if source_path.is_dir():
        checkpoint_dir = source_path
    elif source_path.name.endswith(".tar.lz4"):
        checkpoint_dir = _decompress_archive(source_path, limits=limits)
    elif not source_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {source_path!s}")
    else:
        raise ValueError(
            f"Checkpoint {source_path!s} must be a directory or .tar.lz4 archive."
        )

    return _inspect_checkpoint_directory(
        checkpoint_dir,
        result_path=source_path,
        model=model,
        allow_legacy=allow_legacy,
        expected_weights_sha256=expected_weights_sha256,
        expected_model_config=expected_model_config,
        limits=limits,
        staging=staging,
    )


def _inspect_checkpoint_directory(
    path: Path,
    *,
    result_path: Path,
    model: eqx.Module | None,
    allow_legacy: bool,
    expected_weights_sha256: str | None,
    expected_model_config: dict | None,
    limits: CheckpointLimits,
    staging: BinaryIO | None,
) -> tuple[CheckpointInfo, Any]:
    metadata_path = path / "metadata.json"
    weights_path = path / "weights.eqx"
    if not metadata_path.is_file() or not weights_path.is_file():
        raise ValueError(
            f"Checkpoint {path!s} must contain metadata.json and weights.eqx."
        )
    if limits.max_member_count < 2:
        raise ValueError("Checkpoint exceeds its member count limit.")
    if metadata_path.is_symlink() or weights_path.is_symlink():
        raise ValueError("Checkpoint members must be regular files.")
    if (
        metadata_path.stat().st_size + weights_path.stat().st_size
        > limits.max_expanded_bytes
    ):
        raise ValueError("Checkpoint exceeds its expanded byte limit.")
    metadata_limit = min(limits.max_metadata_bytes, limits.max_member_bytes)
    if metadata_path.stat().st_size > metadata_limit:
        raise ValueError(
            f"Checkpoint metadata exceeds the {metadata_limit}-byte size limit."
        )
    if weights_path.stat().st_size > limits.max_member_bytes:
        raise ValueError(
            f"Checkpoint weights exceed the {limits.max_member_bytes}-byte size limit."
        )

    with metadata_path.open("rb") as handle:
        payload = read_limited(handle, metadata_limit, label="Checkpoint metadata")
    try:
        metadata = json.loads(payload, object_pairs_hook=_unique_metadata_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Checkpoint metadata is not valid JSON: {error}") from error
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint metadata must be a JSON object.")

    if expected_model_config is not None:
        recorded_config = metadata.get("model_config")
        if not isinstance(recorded_config, dict) or _canonical_json(
            recorded_config
        ) != _canonical_json(expected_model_config):
            raise ValueError(
                "Checkpoint model_config mismatch with expected_model_config."
            )

    with weights_path.open("rb") as handle:
        weights: SeekableReader = handle
        weights_sha256 = None
        if staging is not None:
            # Hashing the copy as it is made checks the bytes later deserialized.
            source = HashingReader(handle)
            copy_limited(
                source, staging, limits.max_member_bytes, label="Checkpoint weights"
            )
            weights, weights_sha256 = staging, source.hexdigest()
        return _inspect_weights(
            metadata,
            weights,
            weights_sha256,
            result_path=result_path,
            model=model,
            allow_legacy=allow_legacy,
            expected_weights_sha256=expected_weights_sha256,
            limits=limits,
        )


def _inspect_weights(
    metadata: dict,
    weights: SeekableReader,
    weights_sha256: str | None,
    *,
    result_path: Path,
    model: eqx.Module | None,
    allow_legacy: bool,
    expected_weights_sha256: str | None,
    limits: CheckpointLimits,
) -> tuple[CheckpointInfo, Any]:
    """Check *weights* against *metadata*; *weights_sha256* is their digest if known."""
    if "format" not in metadata:
        partial_fields = (_VERSIONED_METADATA_FIELDS - {"format"}) & metadata.keys()
        if partial_fields:
            raise ValueError(
                "Checkpoint contains incomplete versioned metadata fields: "
                + ", ".join(sorted(partial_fields))
                + "."
            )
        if not allow_legacy:
            raise ValueError(
                "Checkpoint uses schema-less v2-alpha metadata; pass "
                "allow_legacy=True to inspect it as unverified."
            )
        actual_checksum = _weights_checksum(
            weights, weights_sha256, expected_weights_sha256
        )
        layout = _layout_for_stream(weights, model, limits)
        meristax_version = metadata.get("meristax_version")
        if meristax_version is None:
            meristax_version = metadata.get("equimo_version")
        info = CheckpointInfo(
            path=result_path,
            format=None,
            format_version=None,
            weights_sha256=actual_checksum,
            model_class=None,
            model_signature=None,
            meristax_version=(
                meristax_version if isinstance(meristax_version, str) else None
            ),
            verified=False,
            legacy=True,
        )
        return info, layout

    recorded_format = metadata.get("format")
    if recorded_format not in _SUPPORTED_CHECKPOINT_FORMATS:
        raise ValueError(f"Unsupported checkpoint format {recorded_format!r}.")
    format_version = metadata.get("format_version")
    if type(format_version) is not int or format_version != _CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "Unsupported checkpoint format_version="
            f"{format_version!r}; expected {_CHECKPOINT_FORMAT_VERSION}."
        )

    expected_checksum = metadata.get("weights_sha256")
    if not isinstance(expected_checksum, str):
        raise ValueError("Checkpoint metadata is missing weights_sha256.")
    expected_checksum = validate_sha256(
        expected_checksum,
        label="Checkpoint weights_sha256",
    )

    expected_class = _metadata_string(metadata, "model_class")
    expected_signature = _metadata_signature(metadata, "model_signature")
    version_field = (
        "equimo_version"
        if recorded_format == _LEGACY_CHECKPOINT_FORMAT
        else "meristax_version"
    )
    meristax_version = _metadata_string(metadata, version_field)
    _metadata_string(metadata, "jax_version")
    _metadata_string(metadata, "equinox_version")
    if not isinstance(metadata.get("model_config"), dict):
        raise ValueError("Checkpoint metadata field 'model_config' must be an object.")
    if not isinstance(metadata.get("torch_hub_cfg"), (dict, list)):
        raise ValueError(
            "Checkpoint metadata field 'torch_hub_cfg' must be an object or array."
        )
    if not isinstance(metadata.get("timm"), list):
        raise ValueError("Checkpoint metadata field 'timm' must be an array.")

    actual_checksum = _weights_checksum(
        weights, weights_sha256, expected_weights_sha256
    )
    if actual_checksum != expected_checksum:
        raise ValueError(
            "Checkpoint weights checksum mismatch: expected "
            f"{expected_checksum}, got {actual_checksum}."
        )

    layout = model
    if model is not None:
        actual_class = _model_class(model)
        if not _model_class_matches(
            expected_class, actual_class, recorded_format=recorded_format
        ):
            raise ValueError(
                f"Checkpoint model class mismatch: expected {expected_class!r}, "
                f"got {actual_class!r}."
            )
        layout = _layout_for_signature(model, expected_signature)

    _scan_weights(weights, layout, limits)

    info = CheckpointInfo(
        path=result_path,
        format=recorded_format,
        format_version=format_version,
        weights_sha256=actual_checksum,
        model_class=expected_class,
        model_signature=expected_signature,
        meristax_version=meristax_version,
        verified=True,
        legacy=False,
    )
    return info, layout


def _layout_for_signature(model: eqx.Module, expected_signature: str) -> Any:
    """Return *model* or its older layout, whichever has *expected_signature*."""
    actual_signature = _model_signature(model)
    if expected_signature == actual_signature:
        return model
    legacy = legacy_layout(model)
    if legacy is not None and expected_signature == _signature(
        legacy_leaves_with_path(model)
    ):
        return legacy
    raise ValueError(
        "Checkpoint model signature mismatch: expected "
        f"{expected_signature!r}, got {actual_signature!r}."
    )


def _layout_for_stream(
    weights: SeekableReader, model: eqx.Module | None, limits: CheckpointLimits
) -> Any:
    """Return *model* or its older layout, whichever the weight stream matches."""
    try:
        _scan_weights(weights, model, limits)
        return model
    except ValueError as error:
        legacy = None if model is None else legacy_layout(model)
        if legacy is None:
            raise
        try:
            _scan_weights(weights, legacy, limits)
        except ValueError:
            raise error from None
        return legacy


def _scan_weights(
    stream: SeekableReader, model: eqx.Module | None, limits: CheckpointLimits
) -> None:
    """Check tensor headers against *limits* and, when given, *model*'s leaves."""
    expected = None if model is None else array_template(jtu.tree_leaves(model))
    scan_array_stream(stream, limits, expected=expected)


def _weights_checksum(
    weights: SeekableReader, actual: str | None, expected: str | None
) -> str:
    if actual is None:
        actual = sha256_stream(weights)
    if expected is not None and actual != expected:
        raise ValueError(
            "Checkpoint weights checksum mismatch with expected_weights_sha256: "
            f"expected {expected}, got {actual}."
        )
    return actual


def _metadata_string(metadata: dict, field: str) -> str:
    value = metadata.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"Checkpoint metadata field {field!r} must be a non-empty string."
        )
    return value


def _metadata_signature(metadata: dict, field: str) -> str:
    value = _metadata_string(metadata, field)
    if not value.startswith("sha256:"):
        raise ValueError(
            f"Checkpoint metadata field {field!r} must use a sha256: prefix."
        )
    digest = validate_sha256(value.removeprefix("sha256:"), label=field)
    return f"sha256:{digest}"


def load_weights(
    model: eqx.Module,
    identifier: str | None = None,
    path: str | os.PathLike[str] | None = None,
    repository: str = DEFAULT_REPOSITORY_URL,
    inference_mode: bool = True,
    expected_sha256: str | None = None,
    *,
    expected_weights_sha256: str | None = None,
    expected_model_config: dict | None = None,
    limits: CheckpointLimits | None = None,
) -> eqx.Module:
    """Deserialise saved weights into an already-constructed model.

    This is the preferred loading path when using factory functions that
    already know the model configuration. Versioned metadata, model structure,
    and weight integrity are validated before deserialization. Existing v2
    alpha archives without these fields remain loadable.

    Args:
        model: A freshly-constructed model whose leaf shapes match the
            serialised checkpoint.
        identifier: Remote model identifier for downloading.  Mutually
            exclusive with *path*.
        path: Local path (directory or ``.tar.lz4`` archive) that contains
            ``weights.eqx``.  Mutually exclusive with *identifier*.
        repository: Base URL for model download.
            Defaults to :data:`DEFAULT_REPOSITORY_URL`.
        inference_mode: Pass ``True`` (default) to disable dropout for
            evaluation; ``False`` to keep training behaviour.
        expected_sha256: Optional trusted SHA-256 digest for a complete remote
            or local ``.tar.lz4`` archive. Not valid for directory inputs.
            Required for a remote archive with no pinned digest whose server
            sends no SHA-256 ETag.
        expected_weights_sha256: Optional trusted digest of ``weights.eqx``,
            checked even when an extraction cache is reused. Supports both
            versioned and legacy checkpoints.
        expected_model_config: Optional exact JSON-serializable configuration
            to compare with the recorded ``model_config``. Construct *model*
            with the same admitted configuration; this comparison does not
            inspect its static fields. See :func:`inspect_checkpoint`.
        limits: Optional checkpoint resource limits. Applies to archives,
            metadata, and every serialized tensor before loading arrays.

    Returns:
        Model with deserialised weights.  Dtype is whatever was stored
        (bf16 checkpoints are loaded as bf16).
    """
    limits = resolve_limits(limits)
    load_path = _resolve_weights_dir(
        identifier, path, repository, expected_sha256, limits
    )
    logger.info("Loading weights...")

    alpha_archive_verified = expected_sha256 is not None or (
        identifier is not None
        and pinned_sha256(
            PRETRAINED_ARCHIVE_SHA256,
            identifier,
            repository,
            default_repository=DEFAULT_REPOSITORY_URL,
        )
        is not None
    )
    # The weights are inspected in this copy, so the bytes checked are the
    # bytes deserialized even if the checkpoint changes on disk meanwhile.
    with tempfile.SpooledTemporaryFile(max_size=64 * 1024 * 1024, mode="w+b") as staged:
        checkpoint, layout = _inspect_checkpoint(
            load_path,
            model=model,
            allow_legacy=True,
            expected_weights_sha256=expected_weights_sha256,
            expected_model_config=expected_model_config,
            limits=limits,
            staging=cast(BinaryIO, staged),
        )
        if checkpoint.legacy:
            message = (
                "Loading a compatible v2-alpha checkpoint without versioned "
                "internal metadata."
            )
            if expected_weights_sha256 is not None:
                logger.info(message + " The supplied weights checksum was verified.")
            elif alpha_archive_verified:
                logger.info(message + " The complete archive checksum was verified.")
            else:
                warnings.warn(
                    message + " The local weights checksum cannot be verified.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        staged.seek(0)
        loaded = eqx.tree_deserialise_leaves(staged, layout)
        if staged.read(1):
            raise ValueError(
                "Checkpoint weights contain trailing data after model leaves."
            )
    if layout is not model:
        logger.info(
            "Checkpoint stores values that Meristax no longer stores (it computes "
            "them, or they are always zero); save the model again to drop them."
        )
        loaded = restore_layout(loaded)
    model = eqx.nn.inference_mode(loaded, inference_mode)

    logger.info("Weights loaded successfully.")
    return model


def _model_class(model: eqx.Module) -> str:
    model_type = type(model)
    return f"{model_type.__module__}.{model_type.__qualname__}"


def _model_class_matches(
    expected_class: str, actual_class: str, *, recorded_format: str
) -> bool:
    if expected_class == actual_class:
        return True
    if recorded_format == _LEGACY_CHECKPOINT_FORMAT and expected_class.startswith(
        "equimo."
    ):
        return f"meristax.{expected_class.removeprefix('equimo.')}" == actual_class
    return False


def _model_signature(model: eqx.Module) -> str:
    return _signature(jtu.tree_leaves_with_path(model))


def _signature(entries: Iterable[tuple[tuple[Any, ...], Any]]) -> str:
    leaves = [
        {
            "path": jtu.keystr(tuple(path)),
            "shape": tuple(int(dimension) for dimension in leaf.shape),
        }
        for path, leaf in entries
        if eqx.is_array(leaf)
    ]
    payload = json.dumps(leaves, sort_keys=True, separators=(",", ":")).encode()
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"
