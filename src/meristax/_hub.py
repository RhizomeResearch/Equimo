"""Hugging Face Hub sources for Meristax checkpoints.

Built-in variants are pinned in ``_hub_manifest.json`` by repository,
subfolder, 40-character commit and per-file SHA-256. ``huggingface_hub`` is
imported only inside the functions that reach the Hub, so importing Meristax
never pays for it.
"""

from __future__ import annotations

import fnmatch
import functools
import importlib.resources
import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

from meristax import __version__
from meristax._checkpoint_limits import CheckpointLimits, limit_error
from meristax._io import preview, verify_cached_file

VerifyMode = Literal["auto", "fast", "strict"]

VERIFY_ENV_VAR = "MERISTAX_VERIFY"
# Hashing a checkpoint up to this size on every warm load costs well under a
# second; past it, "auto" trusts the cache record's size and mtime instead.
STRICT_VERIFY_MAX_BYTES = 1024**3

# Shards of a tensor file are numbered with this many digits.
_SHARD_DIGITS = 5
_SHARD_NUMBER = "[0-9]" * _SHARD_DIGITS


def shard_name(stem: str, index: int, count: int) -> str:
    """The file name of shard *index* (from 0) of *count* of the tensor file *stem*."""

    return (
        f"{stem}-{index + 1:0{_SHARD_DIGITS}d}-of-{count:0{_SHARD_DIGITS}d}.safetensors"
    )


def tensor_file_names(stem: str, count: int) -> list[str]:
    """The files of the tensor file *stem* written in *count* shards."""

    if count == 1:
        return [f"{stem}.safetensors"]
    return [shard_name(stem, index, count) for index in range(count)]


def tensor_file_patterns(stem: str) -> tuple[str, str]:
    """Glob patterns of the tensor file *stem*: whole, or split into numbered shards."""

    return (
        f"{stem}.safetensors",
        f"{stem}-{_SHARD_NUMBER}-of-{_SHARD_NUMBER}.safetensors",
    )


def file_matcher(patterns: Iterable[str]) -> re.Pattern[str]:
    """A regular expression whose ``fullmatch`` accepts the names *patterns* glob."""

    return re.compile("|".join(map(fnmatch.translate, patterns)))


CHECKPOINT_CONFIG = "config.json"
CHECKPOINT_TENSORS = "model"
CHECKPOINT_INDEX = f"{CHECKPOINT_TENSORS}.safetensors.index.json"
CHECKPOINT_STATE = "state.safetensors"
_CHECKPOINT_WEIGHTS = (*tensor_file_patterns(CHECKPOINT_TENSORS), CHECKPOINT_INDEX)
_CHECKPOINT_SHARD = file_matcher(tensor_file_patterns(CHECKPOINT_TENSORS)[1:])
# The files of a checkpoint directory. Other files of a repository, such as
# adapter weights or another library's weights, are never downloaded, and a
# push replaces exactly these files of the directory it uploads to.
CHECKPOINT_PATTERNS = (CHECKPOINT_CONFIG, *_CHECKPOINT_WEIGHTS, CHECKPOINT_STATE)
CHECKPOINT_FILE = file_matcher(CHECKPOINT_PATTERNS)
# The document and tensor files of a meristax.finetune bundle directory.
BUNDLE_DOCUMENT = "adapter_config.json"
BUNDLE_TENSORS = "adapter_model"
BUNDLE_STATE = "state"
_BUNDLE_ADAPTER = (BUNDLE_DOCUMENT, *tensor_file_patterns(BUNDLE_TENSORS))
BUNDLE_PATTERNS = (*_BUNDLE_ADAPTER, *tensor_file_patterns(BUNDLE_STATE))

ArtifactKind = Literal["checkpoint", "bundle"]


@dataclass(frozen=True)
class _ArtifactFiles:
    """The files of one kind of Meristax artifact directory."""

    label: str
    # Every file it may hold; a push deletes those it does not upload.
    files: re.Pattern[str]
    # The files only this kind holds. config.json is too common and
    # state.safetensors is shared, so they show nothing about a folder.
    markers: re.Pattern[str]


# A Hub folder holds one kind of artifact, since both name their state file
# state.safetensors.
_ARTIFACTS: dict[ArtifactKind, _ArtifactFiles] = {
    "checkpoint": _ArtifactFiles(
        "Meristax checkpoint", CHECKPOINT_FILE, file_matcher(_CHECKPOINT_WEIGHTS)
    ),
    "bundle": _ArtifactFiles(
        "fine-tuning bundle",
        file_matcher(BUNDLE_PATTERNS),
        file_matcher(_BUNDLE_ADAPTER),
    ),
}
_REPO_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*")


@dataclass(frozen=True)
class HubSource:
    """A checkpoint directory in a Hub model repository.

    ``files`` maps repository paths to the SHA-256 the manifest pins for
    them; it is empty for sources the manifest does not pin, whose digests
    come from the Hub itself.
    """

    repo_id: str
    subfolder: str | None = None
    revision: str | None = None
    files: Mapping[str, str] = field(default_factory=dict)


@functools.cache
def load_manifest() -> dict[str, Any]:
    """Return the manifest of published checkpoints and tokenizers.

    The result is shared between callers and must not be modified.
    """

    resource = importlib.resources.files("meristax").joinpath("_hub_manifest.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def resolve_source(
    source: str | os.PathLike[str],
    *,
    subfolder: str | None = None,
    revision: str | None = None,
) -> Path | HubSource:
    """Resolve a checkpoint source to a local directory or a Hub source.

    In order: an existing local path; a variant published in the manifest
    (``"dinov2_vits14_reg"``); a manifest repository and subfolder, pinned
    when *revision* is ``None``; any other ``"org/name"`` Hub repository.
    A published variant or repository with an explicit *revision* is fetched
    at that revision, checked against the digests the Hub states.

    Raises:
        FileNotFoundError: If *source* is a path that does not exist.
        ValueError: If *source* is neither a published variant nor a Hub
            repository id, names a variant with another *subfolder*, or is a
            local path given a *revision*.
    """

    if isinstance(source, os.PathLike) or Path(source).exists():
        return local_source(Path(source), subfolder=subfolder, revision=revision)

    models = load_manifest()["models"]
    entry = models.get(source)
    if entry is not None and subfolder not in (None, entry.get("subfolder")):
        raise ValueError(
            f"Variant {source!r} is published in subfolder "
            f"{entry.get('subfolder')!r}, not {subfolder!r}; omit subfolder."
        )
    if entry is None and revision is None:
        matches = [
            candidate
            for candidate in models.values()
            if candidate["repo_id"] == source
            and candidate.get("subfolder") == subfolder
        ]
        entry = matches[0] if len(matches) == 1 else None
    if entry is not None:
        return _published_source(entry, revision)

    if _REPO_ID.fullmatch(source):
        return HubSource(source, subfolder, revision)
    if "/" in source or os.sep in source:
        raise FileNotFoundError(f"Checkpoint directory does not exist: {source}")
    raise ValueError(
        f"{not_published(source)} Pass a published variant, a local checkpoint "
        "directory, or a Hugging Face repository id such as 'org/name'."
    )


def pinned_source(variant: str, revision: str | None = None) -> HubSource:
    """Return the Hub source the manifest publishes *variant* at.

    Unlike :func:`resolve_source`, a local path never stands in for the
    variant, so model factories always load the files this release pins.

    Raises:
        ValueError: If *variant* is not published in this release.
    """

    entry = load_manifest()["models"].get(variant)
    if entry is None:
        raise ValueError(not_published(variant))
    return _published_source(entry, revision)


def local_source(
    path: Path, *, subfolder: str | None = None, revision: str | None = None
) -> Path:
    """Return the local checkpoint directory *path*, or its *subfolder*.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If *revision* is given; only Hub sources have revisions.
    """

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {path!s}")
    if revision is not None:
        raise ValueError(f"revision applies to Hub sources, not local {path!s}.")
    return path / subfolder if subfolder else path


@dataclass(frozen=True)
class FetchedCheckpoint:
    """Checkpoint files downloaded into the Hugging Face cache.

    ``digests`` holds the trusted digest of each file, by name: a SHA-256, or
    a git blob ID for files the Hub stores in git rather than LFS (see
    :func:`meristax._io.require_digest`). ``hashed`` names the files this
    fetch hashed in full, which need no second hash on the same load.
    """

    directory: Path
    digests: dict[str, str]
    hashed: frozenset[str]


def fetch_checkpoint(source: HubSource, limits: CheckpointLimits) -> FetchedCheckpoint:
    """Download the checkpoint files of *source* into the Hugging Face cache.

    Only the files :data:`CHECKPOINT_FILE` names are fetched. Each
    ``.safetensors`` file is verified against its trusted SHA-256: hashed in
    full when it is first downloaded, and afterwards through the ``.sha256``
    record kept beside it, whose size and mtime must still match. Small JSON
    files are checked by the caller when it reads them. For a source the
    manifest does not pin, the file sizes the Hub states are checked against
    *limits* before anything is downloaded.

    Raises:
        ValueError: If a file has no trusted SHA-256, does not match it, or
            exceeds *limits*.
        FileNotFoundError: If the source has no ``config.json``.
    """

    if source.files:
        revision, inventory, sizes = source.revision, source.files, {}
    else:
        revision, inventory, sizes = _hub_inventory(source)
    prefix = f"{source.subfolder.strip('/')}/" if source.subfolder else ""
    digests = {
        name.removeprefix(prefix): digest
        for name, digest in inventory.items()
        if name.startswith(prefix) and CHECKPOINT_FILE.fullmatch(name[len(prefix) :])
    }
    if CHECKPOINT_CONFIG not in digests:
        raise FileNotFoundError(
            f"{describe(source)} holds no Meristax checkpoint: it has no "
            f"config.json. {_subfolder_hint(inventory)}"
        )
    unverifiable = sorted(
        name
        for name, digest in digests.items()
        if not digest or (name.endswith(".safetensors") and len(digest) != 64)
    )
    if unverifiable:
        raise ValueError(
            f"{describe(source)} states no SHA-256 for {', '.join(unverifiable)}; "
            "safetensors files must be stored in LFS so they can be verified."
        )
    _check_sizes(source, {name: sizes.get(prefix + name) for name in digests}, limits)
    paths, hashed = {}, set()
    for name, digest in sorted(digests.items()):
        paths[name], fresh = _download(source.repo_id, prefix + name, revision, digest)
        if fresh:
            hashed.add(name)
    return FetchedCheckpoint(
        paths[CHECKPOINT_CONFIG].parent, digests, frozenset(hashed)
    )


def _subfolder_hint(inventory: Iterable[str]) -> str:
    """Name the subfolders of a repository that hold a checkpoint."""

    subfolders = sorted(
        {name.rpartition("/")[0] for name in inventory if name.endswith("/config.json")}
    )
    if not subfolders:
        return "Pass subfolder= for a multi-component repository."
    return f"Pass one of {', '.join(f'subfolder={name!r}' for name in subfolders)}."


def download_single_file(name: str) -> tuple[Path, str]:
    """Download the companion file the manifest pins as tokenizer *name*.

    Returns:
        The cached file and its pinned SHA-256, against which a reader should
        check the bytes it uses.

    Raises:
        ValueError: If *name* is not published in this release.
    """

    entry = load_manifest()["tokenizers"].get(name)
    if entry is None:
        raise ValueError(
            f"Tokenizer {name!r} is not published in this release of Meristax "
            f"{__version__}."
        )
    ((filename, sha256),) = entry["files"].items()
    path, _ = _download(entry["repo_id"], filename, entry["revision"], sha256)
    return path, sha256


def resolve_verify_mode(verify: VerifyMode | None) -> VerifyMode:
    """Return the verify mode of a load, checked before anything is fetched.

    An explicit *verify* wins over the ``MERISTAX_VERIFY`` environment
    variable, which wins over ``"auto"``.

    Raises:
        ValueError: If the chosen mode is not ``"auto"``, ``"fast"`` or
            ``"strict"``.
    """

    mode = verify or os.environ.get(VERIFY_ENV_VAR) or "auto"
    if mode not in ("auto", "fast", "strict"):
        origin = "verify" if verify else VERIFY_ENV_VAR
        raise ValueError(f"{origin} must be 'auto', 'fast' or 'strict', got {mode!r}.")
    return mode


def hashes_on_load(mode: VerifyMode, total_weight_bytes: int) -> bool:
    """Whether a load in *mode* hashes every cached weight byte it reads.

    ``"strict"`` does, and ``"auto"`` chooses it for checkpoints up to 1 GiB;
    ``"fast"`` trusts the size and mtime recorded for each cached file.
    """

    if mode == "auto":
        return total_weight_bytes <= STRICT_VERIFY_MAX_BYTES
    return mode == "strict"


def require_root_card(subfolder: str | None, **card_arguments: object) -> None:
    """Refuse *card_arguments* for a subfolder upload, which writes no ``README.md``."""

    given = [f"{name}=" for name, value in card_arguments.items() if value is not None]
    if subfolder is not None and given:
        raise ValueError(
            f"{' and '.join(given)} set the repository's root README.md, which a "
            "subfolder upload does not write; push without subfolder= to set it."
        )


def render_card(
    repo_id: str,
    *,
    tags: Iterable[str],
    card_metadata: Mapping[str, Any] | None,
    body: str,
) -> str:
    """Return a ``README.md`` whose front matter registers ``library_name: meristax``.

    Its tags are ``jax``, ``equinox``, ``meristax``, then *tags*, then the
    tags of *card_metadata*, such as the model family, without repeats.
    """

    metadata = dict(card_metadata or {})
    tags = ["jax", "equinox", "meristax", *tags, *metadata.pop("tags", ())]
    metadata |= {
        "library_name": "meristax",
        "tags": list(dict.fromkeys(filter(None, tags))),
    }
    front_matter = _huggingface_hub().ModelCardData(**metadata).to_yaml()
    return f"---\n{front_matter}\n---\n\n# {repo_id.split('/')[-1]}\n\n{body}"


def render_model_card(
    repo_id: str, config: Mapping[str, Any], card_metadata: Mapping[str, Any] | None
) -> str:
    """Return the ``README.md`` of a checkpoint with *config* uploaded to *repo_id*."""

    loader = "from_pretrained_with_state" if config["has_state"] else "from_pretrained"
    return render_card(
        repo_id,
        tags=[config["modality"]],
        card_metadata=card_metadata,
        body=(
            "A [Meristax](https://pypi.org/project/meristax/) checkpoint.\n\n"
            "```python\n"
            "import meristax\n\n"
            f'loaded = meristax.{loader}("{repo_id}")\n'
            "```\n"
        ),
    )


def push_artifact_to_hub(
    repo_id: str,
    files: Mapping[str, Path | bytes],
    *,
    kind: ArtifactKind,
    digests: Mapping[str, str] | None = None,
    subfolder: str | None,
    private: bool | None,
    token: str | None,
    commit_message: str,
) -> str:
    """Upload one artifact of *kind* to a folder of *repo_id* in one commit.

    *files* maps names in the folder (the root when *subfolder* is ``None``)
    to local paths, which are streamed, or bytes. The commit replaces the
    artifact already there: its files the upload does not include, such as
    the shards of a larger model, are deleted. Other files and subfolders are
    kept.

    Args:
        digests: The SHA-256 some *files* must have, such as those an
            artifact's document records. ``huggingface_hub`` hashes every
            file it uploads, so checking them reads nothing more.

    Returns:
        The commit SHA.

    Raises:
        ValueError: If a file does not match its digest, or the folder holds
            another kind of Meristax artifact, which this upload would break.
    """

    from huggingface_hub.errors import RepositoryNotFoundError

    hub = _huggingface_hub()
    artifact = _ARTIFACTS[kind]
    prefix = f"{subfolder.strip('/')}/" if subfolder else ""
    api = hub.HfApi(token=token, library_name="meristax", library_version=__version__)
    # The folder is checked before any file is hashed or the repository is
    # created, so a push that cannot succeed fails at once and creates nothing.
    try:
        listed = api.list_repo_files(repo_id)
    except RepositoryNotFoundError:
        listed = []
    present = [
        path.removeprefix(prefix)
        for path in listed
        if path.startswith(prefix) and "/" not in path.removeprefix(prefix)
    ]
    for other in _ARTIFACTS.values():
        clashing = [name for name in present if other.markers.fullmatch(name)]
        if other is not artifact and clashing:
            raise ValueError(
                f"{repo_id}/{prefix} holds a {other.label} ({preview(clashing)}), "
                f"which cannot share a folder with a {artifact.label}; push to "
                "another subfolder= or repository."
            )
    additions = {
        name: hub.CommitOperationAdd(prefix + name, files[name])
        for name in sorted(files)
    }
    for name, expected in (digests or {}).items():
        if additions[name].upload_info.sha256.hex() != expected:
            raise ValueError(
                f"{name} no longer has the SHA-256 recorded when the "
                f"{artifact.label} was saved; it changed after the save, so save "
                "it again."
            )
    api.create_repo(repo_id, private=private, exist_ok=True)
    stale = [
        hub.CommitOperationDelete(prefix + name)
        for name in sorted(present)
        if artifact.files.fullmatch(name) and name not in files
    ]
    commit = api.create_commit(
        repo_id,
        operations=[*additions.values(), *stale],
        commit_message=commit_message,
    )
    return commit.oid


def describe(source: HubSource) -> str:
    """Name *source* in messages."""

    location = source.repo_id
    if source.subfolder:
        location += f"/{source.subfolder}"
    return f"Hub repository {location!r}" + (
        f" at {source.revision}" if source.revision else ""
    )


def _published_source(entry: Mapping[str, Any], revision: str | None) -> HubSource:
    """The source of a manifest entry: pinned, or at an explicit *revision*."""

    if revision is None:
        return HubSource(
            entry["repo_id"], entry.get("subfolder"), entry["revision"], entry["files"]
        )
    return HubSource(entry["repo_id"], entry.get("subfolder"), revision)


def not_published(variant: str) -> str:
    """The message for a *variant* whose weights this release does not publish."""

    return (
        f"Pretrained weights for {variant!r} are not published in this release of "
        f"Meristax {__version__}."
    )


def _check_sizes(
    source: HubSource, sizes: Mapping[str, int | None], limits: CheckpointLimits
) -> None:
    """Check the file sizes the Hub states, where known, against *limits*."""

    shards = sum(bool(_CHECKPOINT_SHARD.fullmatch(name)) for name in sizes)
    if shards > limits.max_shard_count:
        raise limit_error(
            f"{describe(source)} shard count",
            "max_shard_count",
            shards,
            limits.max_shard_count,
        )
    for name, size in sorted(sizes.items()):
        field = (
            "max_file_bytes" if name.endswith(".safetensors") else "max_metadata_bytes"
        )
        limit = getattr(limits, field)
        if size is not None and size > limit:
            raise limit_error(f"{describe(source)}: {name}", field, size, limit)


def _hub_inventory(source: HubSource) -> tuple[str, dict[str, str], dict[str, int]]:
    """Return the commit *source* resolves to, and the digest and size the Hub
    states for each file.

    A file the Hub states no digest for maps to ``""``.
    """

    info = (
        _huggingface_hub()
        .HfApi(library_name="meristax", library_version=__version__)
        .model_info(source.repo_id, revision=source.revision, files_metadata=True)
    )
    if info.sha is None:
        raise ValueError(f"{describe(source)}: the Hub states no commit for it.")
    siblings = info.siblings or ()
    digests = {
        sibling.rfilename: (
            sibling.lfs.sha256 if sibling.lfs is not None else sibling.blob_id or ""
        )
        for sibling in siblings
    }
    sizes = {
        sibling.rfilename: sibling.size
        for sibling in siblings
        if sibling.size is not None
    }
    return info.sha, digests, sizes


def _download(
    repo_id: str,
    filename: str,
    revision: str | None,
    digest: str,
    *,
    repo_type: Literal["model", "dataset"] = "model",
    local_files_only: bool = False,
) -> tuple[Path, bool]:
    """Download *filename* and verify it against *digest*.

    Returns:
        The cached file, and whether verifying it hashed it in full rather
        than trusting its current ``.sha256`` record.

    Raises:
        LocalEntryNotFoundError: If *local_files_only* is set and the file is
            not cached with *digest*.
    """

    hub = _huggingface_hub()

    def download(force: bool) -> Path:
        return Path(
            hub.hf_hub_download(
                repo_id,
                filename,
                repo_type=repo_type,
                revision=revision,
                library_name="meristax",
                library_version=__version__,
                local_files_only=local_files_only,
                force_download=force,
            )
        )

    path = download(force=False)
    if len(digest) != 64:
        # A git blob ID, which only small git-stored files have; their reader
        # checks the bytes it reads.
        return path, False
    verified = verify_cached_file(path, digest)
    if verified is None:
        if local_files_only:
            from huggingface_hub.errors import LocalEntryNotFoundError

            raise LocalEntryNotFoundError(
                f"The cached {filename} does not have its trusted SHA-256 {digest}."
            )
        # The cached blob is corrupt; only a forced download replaces it.
        path = download(force=True)
        verified = verify_cached_file(path, digest)
        if verified is None:
            raise ValueError(
                f"{filename} downloaded from {repo_id}@{revision} does not match its "
                f"trusted SHA-256 {digest}."
            )
    return path, verified == "hashed"


def _huggingface_hub() -> ModuleType:
    import huggingface_hub

    return huggingface_hub
