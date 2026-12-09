"""An in-memory stand-in for the Hugging Face Hub, so Hub tests need no network."""

import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import httpx
import huggingface_hub
import pytest

REVISION = "0123456789abcdef0123456789abcdef01234567"


@dataclass
class FakeHub:
    """Serve checkpoint directories as Hub repositories.

    Files are downloaded into ``cache`` under ``<repo>/<revision>/``, as the
    Hugging Face cache lays out snapshots, and every call is recorded.
    """

    cache: Path
    repos: dict[str, Path] = field(default_factory=dict)
    downloads: list[tuple[str, str, str | None, bool]] = field(default_factory=list)
    uploads: list[dict] = field(default_factory=list)

    def publish(
        self, repo_id: str, directory: Path, subfolder: str | None = None
    ) -> None:
        """Serve the files of *directory* in *repo_id*, under *subfolder* if given."""

        root = self.cache.parent / "remote" / repo_id
        target = root / subfolder if subfolder else root
        shutil.copytree(directory, target, dirs_exist_ok=True)
        self.repos[repo_id] = root

    def manifest_entry(
        self, repo_id: str, subfolder: str | None = None, **extra
    ) -> dict:
        """A ``_hub_manifest.json`` model entry pinning the served files."""

        prefix = f"{subfolder}/" if subfolder else ""
        return {
            "repo_id": repo_id,
            "subfolder": subfolder,
            "revision": REVISION,
            "files": {
                path: hashlib.sha256(
                    (self.repos[repo_id] / path).read_bytes()
                ).hexdigest()
                for path in self._files(repo_id)
                if path.startswith(prefix)
            },
        } | extra

    def create_commit(self, repo_id: str, operations, commit_message: str) -> dict:
        """Apply ``CommitOperationAdd`` and ``CommitOperationDelete`` operations
        as one commit, and record it as ``{"files": {path: bytes}, "deleted": [...]}``."""

        root = self.repos.setdefault(repo_id, self.cache.parent / "remote" / repo_id)
        commit = {"repo_id": repo_id, "commit_message": commit_message}
        commit |= {"files": {}, "deleted": []}
        for operation in operations:
            target = root / operation.path_in_repo
            if isinstance(operation, huggingface_hub.CommitOperationDelete):
                target.unlink()
                commit["deleted"].append(operation.path_in_repo)
                continue
            source = operation.path_or_fileobj
            data = source if isinstance(source, bytes) else Path(source).read_bytes()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            commit["files"][operation.path_in_repo] = data
        self.uploads.append(commit)
        return commit

    def hf_hub_download(
        self,
        repo_id,
        filename,
        *,
        revision=None,
        force_download=False,
        **_,
    ) -> str:
        self.downloads.append((repo_id, filename, revision, force_download))
        source = self.repos[repo_id] / filename
        if not source.is_file():
            raise huggingface_hub.errors.EntryNotFoundError(filename)
        target = self.cache / repo_id / (revision or "main") / filename
        if force_download or not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        return str(target)

    def model_info(self, repo_id, *, revision=None, files_metadata=False, **_):
        """Describe files as the Hub does: their size, and the LFS SHA-256 for
        safetensors or else the git blob ID."""

        siblings = []
        for path in self._files(repo_id):
            data = (self.repos[repo_id] / path).read_bytes()
            lfs = None
            blob_id = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            if path.endswith(".safetensors"):
                lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
            siblings.append(
                SimpleNamespace(
                    rfilename=path, size=len(data), lfs=lfs, blob_id=blob_id
                )
            )
        return SimpleNamespace(sha=REVISION, siblings=siblings)

    def _files(self, repo_id: str) -> list[str]:
        root = self.repos[repo_id]
        return sorted(
            p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
        )


def install_fake_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    """Replace ``huggingface_hub`` downloads and ``HfApi`` with a :class:`FakeHub`."""

    hub = FakeHub(tmp_path / "hf-cache")

    class FakeApi:
        def __init__(self, token=None, **_):
            self.token = token

        def model_info(self, repo_id, **kwargs):
            return hub.model_info(repo_id, **kwargs)

        def create_repo(self, repo_id, **kwargs):
            hub.repos.setdefault(repo_id, hub.cache.parent / "remote" / repo_id)
            hub.uploads.append({"create_repo": repo_id, "token": self.token, **kwargs})

        def list_repo_files(self, repo_id, **_):
            if repo_id not in hub.repos:
                url = f"https://huggingface.co/api/models/{repo_id}"
                raise huggingface_hub.errors.RepositoryNotFoundError(
                    f"Repository {repo_id} not found.",
                    response=httpx.Response(404, request=httpx.Request("GET", url)),
                )
            return hub._files(repo_id)

        def create_commit(self, repo_id, *, operations, commit_message, **_):
            hub.create_commit(repo_id, operations, commit_message)
            return SimpleNamespace(oid=REVISION)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub.hf_hub_download)
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    return hub


def use_manifest(monkeypatch, models=None, tokenizers=None) -> None:
    """Publish *models* and *tokenizers* in the manifest for one test."""

    manifest = {
        "schema_version": 1,
        "models": models or {},
        "tokenizers": tokenizers or {},
    }
    monkeypatch.setattr("meristax._hub.load_manifest", lambda: manifest)
