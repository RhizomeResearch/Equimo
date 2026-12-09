"""Publish Meristax checkpoints to the Hugging Face Hub.

``models/huggingface/repositories.toml`` lists every repository of the
organization. A model repository is assembled from staged checkpoint
directories, ``<staging>/<variant>/`` as ``meristax.serialization.save_model``
writes them (with companion files such as ``sentencepiece.model``), plus a
model card rendered from ``models/huggingface/README.md``, the family's license
snapshot as ``LICENSE`` and a ``NOTICE`` rendered from
``models/huggingface/NOTICE``. A dataset repository is staged as
``<staging>/<name>/``, laid out as the repository is.

Each repository is committed through the Hub HTTP API, never ``git``, and the
commit replaces everything the repository held before. The commit SHA and the
SHA-256 of every checkpoint file are then written to
``src/meristax/_hub_manifest.json``, which pins what ``pretrained=True`` loads.
A repository whose staged files the manifest already pins is skipped, so an
interrupted run resumes where it stopped.

The token is read only from the environment variable ``--token-env`` names;
a saved Hugging Face login and ``HF_TOKEN`` are never used. Before anything is
written, the token must belong to ``--expected-user`` and have write access to
``--org``. ``--dry-run`` hashes and renders everything without a token or any
network access.

``--collections`` adds the selected repositories that are staged or already
published to their families' collections, creating missing ones. Without
``--staging`` it does only that, so a sync the Hub's daily collection limit
stopped can be rerun alone.

Examples::

    MERISTAX_PUBLISH_HF_TOKEN=hf_... python models/hub_publish.py \\
        --staging artifact-staging/converted \\
        --expected-user <hf-user> --only dinov2-vits14-reg
    MERISTAX_PUBLISH_HF_TOKEN=hf_... python models/hub_publish.py \\
        --collections --expected-user <hf-user>
"""

import sys
from pathlib import Path

if __name__ == "__main__":
    # Import siblings as ``models.*`` from the root, not ``models/`` itself,
    # where ``models/ast.py`` would shadow the standard library's ``ast``.
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
import dataclasses
import difflib
import importlib
import json
import math
import os
import string
import time
import tomllib
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, Literal

from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationDelete,
    DatasetCardData,
    HfApi,
)
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.utils import parse_ratelimit_headers

from meristax import __version__
from meristax._hub import CHECKPOINT_FILE, render_card
from meristax._io import atomic_file
from meristax.catalog import ModelInput
from meristax.serialization import CheckpointInfo, inspect_checkpoint

ROOT = Path(__file__).resolve().parents[1]
HUGGINGFACE = ROOT / "models" / "huggingface"
REPOSITORIES = HUGGINGFACE / "repositories.toml"
CARD_TEMPLATE = HUGGINGFACE / "README.md"
NOTICE_TEMPLATE = HUGGINGFACE / "NOTICE"
LICENSES = ROOT / "LICENSES" / "pretrained"
MANIFEST = ROOT / "src" / "meristax" / "_hub_manifest.json"
DEFAULT_ORG = "RhizomeResearch"
DEFAULT_TOKEN_ENV = "MERISTAX_PUBLISH_HF_TOKEN"
MERISTAX_URL = "https://github.com/RhizomeResearch/meristax"
# Hub-generated; a commit that replaces a repository's files keeps it.
HUB_FILES = frozenset({".gitattributes"})
# Hub write endpoints answer 429 when publishing many repositories in a row.
RATE_LIMIT_ATTEMPTS = 6
# Some limits are daily (the Hub allows 100 collection creations a day): a wait
# longer than this fails at once instead of sleeping through every attempt.
MAX_RATE_LIMIT_WAIT_S = 15 * 60

type RepoType = Literal["model", "dataset"]


class Template(string.Template):
    """The model card and notice templates, whose placeholders are ``%name``.

    mdformat escapes ``$`` in Markdown, where it opens math.
    """

    delimiter = "%"


class PublishError(Exception):
    """A problem the maintainer can fix, reported without a traceback."""


@dataclass(frozen=True)
class Family:
    """What the repositories of one model family share; see repositories.toml."""

    id: str
    name: str
    description: str
    source: str
    paper: str
    citation: str
    license: str
    license_title: str
    license_file: str
    license_url: str
    notice: str
    pipeline_tag: str
    tags: tuple[str, ...]
    collection: str
    license_name: str | None = None
    license_note: str | None = None
    usage: str | None = None


@dataclass(frozen=True)
class Repository:
    """A model repository: one checkpoint per subfolder (``None`` for the root)."""

    name: str
    family: Family
    components: Mapping[str | None, str]
    base_model: str
    pipeline_tag: str


@dataclass(frozen=True)
class Dataset:
    """A dataset repository, under its family's license and notice."""

    name: str
    family: Family
    description: str


@dataclass(frozen=True)
class Tokenizer:
    """A tokenizer the manifest pins as a file of a model repository."""

    repository: str
    file: str


@dataclass(frozen=True)
class Catalog:
    """Everything repositories.toml describes."""

    repositories: Mapping[str, Repository]
    datasets: Mapping[str, Dataset]
    collections: Mapping[str, str]
    tokenizers: Mapping[str, Tokenizer]

    @property
    def variants(self) -> dict[str, Repository]:
        """The repository that publishes each variant."""

        return {
            variant: repository
            for repository in self.repositories.values()
            for variant in repository.components.values()
        }

    def select(self, names: Sequence[str] | None) -> list[Repository | Dataset]:
        """Return the repositories *names* picks, by repository or variant name.

        Raises:
            PublishError: If a name is neither, suggesting close matches.
        """

        targets = {**self.repositories, **self.datasets}
        if not names:
            return list(targets.values())
        by_variant = self.variants
        known = [*targets, *by_variant]
        unknown = [name for name in names if name not in known]
        if unknown:
            hints = {
                name: difflib.get_close_matches(name, known, n=3) for name in unknown
            }
            raise PublishError(
                "Unknown repository or variant: "
                + "; ".join(
                    f"{name!r}"
                    + (f" (did you mean {', '.join(hint)}?)" if hint else "")
                    for name, hint in hints.items()
                )
            )
        selected = (targets.get(name) or by_variant[name] for name in names)
        return list({target.name: target for target in selected}.values())


@dataclass(frozen=True)
class Component:
    """A staged checkpoint, its files, and the repository subfolder it goes to."""

    subfolder: str | None
    variant: str
    checkpoint: CheckpointInfo
    files: Sequence[Path]

    @property
    def prefix(self) -> str:
        return f"{self.subfolder}/" if self.subfolder else ""


@dataclass(frozen=True)
class Pin:
    """A manifest entry an upload pins once it is committed.

    ``entry`` holds its fields but ``files`` and ``revision``, which
    :func:`publish` fills in with the digests of ``paths`` and the commit.
    """

    entry: Mapping[str, Any]
    paths: tuple[str, ...]

    def pinned(self, digests: Mapping[str, str]) -> dict[str, Any]:
        """The manifest entry without its commit."""

        return {**self.entry, "files": {path: digests[path] for path in self.paths}}


@dataclass(frozen=True)
class Upload:
    """The files of one repository commit and the manifest entries it pins.

    ``files`` maps repository paths to staged files or generated contents, and
    ``pins`` maps (manifest table, name) to what the commit pins there.
    """

    target: Repository | Dataset
    repo_id: str
    files: Mapping[str, Path | bytes]
    pins: Mapping[tuple[str, str], Pin]
    card: str

    @property
    def repo_type(self) -> RepoType:
        return "model" if isinstance(self.target, Repository) else "dataset"


def load_catalog(path: Path = REPOSITORIES) -> Catalog:
    """Read repositories.toml.

    Raises:
        PublishError: If a table lacks a key, has an unknown one, or names an
            unknown family or collection.
    """

    data = tomllib.loads(path.read_text(encoding="utf-8"))
    _check_keys(
        "The top level",
        data,
        ("collections", "families", "repositories", "datasets", "tokenizers"),
    )
    family_fields = [f for f in dataclasses.fields(Family) if f.name != "id"]
    families = {}
    for name, table in data["families"].items():
        _check_keys(
            f"[families.{name}]",
            table,
            [f.name for f in family_fields if f.default is dataclasses.MISSING],
            [f.name for f in family_fields],
        )
        if table["collection"] not in data["collections"]:
            raise PublishError(
                f"[families.{name}] joins collection {table['collection']!r}, which "
                "[collections] does not describe."
            )
        families[name] = Family(id=name, **(table | {"tags": tuple(table["tags"])}))

    def family(owner: str, table: Mapping[str, Any]) -> Family:
        if table["family"] not in families:
            raise PublishError(f"{owner} names unknown family {table['family']!r}.")
        return families[table["family"]]

    repositories = {}
    for name, table in data["repositories"].items():
        owner = f"[repositories.{name}]"
        _check_keys(
            owner,
            table,
            ("family", "base_model"),
            ("variant", "components", "pipeline_tag"),
        )
        if ("variant" in table) == ("components" in table):
            raise PublishError(
                f"{owner} needs either variant (a checkpoint at the root) or "
                "components (one per subfolder)."
            )
        owned = family(owner, table)
        repositories[name] = Repository(
            name=name,
            family=owned,
            components=table.get("components") or {None: table["variant"]},
            base_model=table["base_model"],
            pipeline_tag=table.get("pipeline_tag", owned.pipeline_tag),
        )
    datasets = {}
    for name, table in data["datasets"].items():
        owner = f"[datasets.{name}]"
        _check_keys(owner, table, ("family", "description"))
        datasets[name] = Dataset(name, family(owner, table), table["description"])
    tokenizers = {}
    for name, table in data["tokenizers"].items():
        _check_keys(f"[tokenizers.{name}]", table, ("repository", "file"))
        tokenizers[name] = Tokenizer(**table)
    return Catalog(repositories, datasets, data["collections"], tokenizers)


def plan_uploads(
    catalog: Catalog,
    targets: Iterable[Repository | Dataset],
    staging: Path,
    org: str,
    *,
    require_all: bool,
) -> list[Upload]:
    """Assemble the upload of every staged target, checking each before any commit.

    Targets with nothing staged are skipped, unless *require_all*.

    Raises:
        PublishError: If nothing is staged, a required target is not, or
            :func:`plan_repository` rejects a staged checkpoint.
    """

    uploads = []
    unstaged = []
    for target in targets:
        upload = (
            plan_repository(target, catalog, staging, org)
            if isinstance(target, Repository)
            else plan_dataset(target, staging, org)
        )
        if upload is None:
            unstaged.append(target.name)
        else:
            uploads.append(upload)
    layout = (
        "stage each variant as <staging>/<variant>/, the directory save_model "
        "writes, and each dataset as <staging>/<dataset>/"
    )
    if not uploads:
        missing = "" if staging.is_dir() else ", which does not exist"
        raise PublishError(f"Nothing is staged in {staging}{missing}; {layout}.")
    if require_all and unstaged:
        raise PublishError(
            f"Nothing is staged in {staging} for {', '.join(unstaged)}; {layout}."
        )
    for name in unstaged:
        print(f"{org}/{name}: nothing staged, skipped.")
    return uploads


def plan_repository(
    repository: Repository, catalog: Catalog, staging: Path, org: str
) -> Upload | None:
    """Assemble the upload of *repository*, or ``None`` if nothing is staged.

    Raises:
        PublishError: If only some components are staged, or a staged
            checkpoint holds another variant, has subdirectories or lacks a
            tokenizer file.
    """

    directories = {
        variant: staging / variant for variant in repository.components.values()
    }
    missing = [str(path) for path in directories.values() if not path.is_dir()]
    if len(missing) == len(directories):
        return None
    if missing:
        raise PublishError(
            f"{repository.name}: stage every component before publishing; "
            f"missing {', '.join(missing)}."
        )

    components = []
    for subfolder, variant in repository.components.items():
        checkpoint = inspect_checkpoint(directories[variant])
        if checkpoint.variant != variant:
            raise PublishError(
                f"{directories[variant]} holds variant {checkpoint.variant!r}, not "
                f"{variant!r}."
            )
        files = _staged_files(directories[variant])
        components.append(Component(subfolder, variant, checkpoint, files))

    repo_id = f"{org}/{repository.name}"
    card = render_model_card(repository, components, repo_id)
    files: dict[str, Path | bytes] = _community_files(repository.family, repo_id, card)
    pins: dict[tuple[str, str], Pin] = {}
    for component in components:
        files |= {component.prefix + path.name: path for path in component.files}
        entry = {
            "repo_id": repo_id,
            "subfolder": component.subfolder,
            "modality": component.checkpoint.modality,
            "family": repository.family.id,
            "license": repository.family.license_name or repository.family.license,
            "total_weight_bytes": component.checkpoint.total_weight_bytes,
        }
        paths = tuple(
            component.prefix + path.name
            for path in component.files
            if CHECKPOINT_FILE.fullmatch(path.name)
        )
        pins["models", component.variant] = Pin(entry, paths)
    for name, tokenizer in catalog.tokenizers.items():
        if tokenizer.repository != repository.name:
            continue
        if tokenizer.file not in files:
            raise PublishError(
                f"{repository.name}: tokenizer {name!r} needs {tokenizer.file}; stage "
                "it beside the checkpoint it belongs to."
            )
        subfolder, _, _ = tokenizer.file.rpartition("/")
        entry = {"repo_id": repo_id, "subfolder": subfolder or None}
        pins["tokenizers", name] = Pin(entry, (tokenizer.file,))
    return Upload(repository, repo_id, files, pins, card)


def plan_dataset(dataset: Dataset, staging: Path, org: str) -> Upload | None:
    """Assemble the upload of *dataset*, or ``None`` if nothing is staged."""

    directory = staging / dataset.name
    if not directory.is_dir():
        return None
    repo_id = f"{org}/{dataset.name}"
    files: dict[str, Path | bytes] = {
        path.relative_to(directory).as_posix(): path
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }
    card = render_dataset_card(dataset, repo_id, sorted(files))
    files |= _community_files(dataset.family, repo_id, card)
    return Upload(dataset, repo_id, files, {}, card)


def render_model_card(
    repository: Repository, components: Sequence[Component], repo_id: str
) -> str:
    """Return the ``README.md`` of *repository*: Hub metadata, then the card."""

    family = repository.family
    held = " and ".join(
        f"`{c.variant}`" + (f" in `{c.subfolder}/`" if c.subfolder else "")
        for c in components
    )
    summary = (
        f"[{family.name}]({family.source}) weights ([paper]({family.paper})) for "
        f"[Meristax]({MERISTAX_URL}), a JAX/Equinox library of multimodal models. "
        f"{family.description}\n\n"
        f"This repository holds {held}. Upstream model: "
        f"[`{repository.base_model}`](https://huggingface.co/{repository.base_model})."
    )
    body = Template(CARD_TEMPLATE.read_text(encoding="utf-8")).substitute(
        summary=summary,
        usage=_usage(repo_id, components, family.usage),
        checkpoint=_checkpoint_table(components),
        conversion=_conversion(components),
        license=_license_text(family),
        citation=family.citation,
    )
    return render_card(
        repo_id,
        tags=sorted(
            {c.checkpoint.modality for c in components if c.checkpoint.modality}
        ),
        card_metadata={
            "pipeline_tag": repository.pipeline_tag,
            "base_model": repository.base_model,
            "tags": family.tags,
            **_license_metadata(family),
        },
        body=body,
    )


def render_dataset_card(dataset: Dataset, repo_id: str, paths: Iterable[str]) -> str:
    """Return the ``README.md`` of *dataset*."""

    metadata = DatasetCardData(
        pretty_name=dataset.name,
        tags=["meristax", "test-fixtures"],
        **_license_metadata(dataset.family),
    )
    listing = "\n".join(f"- `{path}`" for path in paths)
    return (
        f"---\n{metadata.to_yaml()}\n---\n\n# {dataset.name}\n\n"
        f"{dataset.description}\n\n## Files\n\n{listing}\n\n"
        f"## License\n\n{_license_text(dataset.family)}\n"
    )


def check_token(
    identity: Mapping[str, Any],
    *,
    expected_user: str,
    org: str,
    collections: bool,
) -> None:
    """Check that the token ``whoami`` described as *identity* can publish to *org*,
    and manage its collections when *collections* is set.

    Raises:
        PublishError: If the token belongs to another account, is read-only,
            or lacks write access to *org*.
    """

    user = identity.get("name")
    if user != expected_user:
        raise PublishError(
            f"The token belongs to {user!r}, not --expected-user {expected_user!r}. "
            f"Export a token of {expected_user!r} instead."
        )
    token = identity.get("auth", {}).get("accessToken", {})
    if token.get("role") == "read":
        raise PublishError(
            f"The token of {user!r} is read-only; create a write or fine-grained "
            f"token with write access to {org!r}."
        )
    if org != user:
        role = next(
            (o.get("roleInOrg") for o in identity.get("orgs", ()) if o["name"] == org),
            None,
        )
        if role not in ("admin", "write"):
            raise PublishError(
                f"{user!r} needs the write or admin role in {org!r}; it has "
                f"{role or 'no role'}."
            )
    if token.get("role") == "fineGrained":
        granted = {
            permission
            for scope in token.get("fineGrained", {}).get("scoped", ())
            if scope["entity"]["name"] == org
            for permission in scope["permissions"]
        }
        needed = ["repo.write", *(["collection.write"] if collections else [])]
        lacking = [permission for permission in needed if permission not in granted]
        if lacking:
            raise PublishError(
                f"The fine-grained token of {user!r} lacks {', '.join(lacking)} on "
                f"{org!r}; add it in the token's settings."
            )


def authenticated_api(
    token_env: str, *, expected_user: str, org: str, collections: bool
) -> HfApi:
    """Return a Hub client for the token in *token_env*, checked to publish to *org*.

    Raises:
        PublishError: If *token_env* is unset, its token is invalid, or
            :func:`check_token` fails.
    """

    token = os.environ.get(token_env)
    if not token:
        raise PublishError(
            f"Set {token_env} to a Hugging Face token of {expected_user!r} with "
            f"write access to {org!r}; saved logins and HF_TOKEN are never used."
        )
    api = HfApi(token=token, library_name="meristax", library_version=__version__)
    try:
        identity = _retrying(api.whoami)
    except HfHubHTTPError as error:
        if error.response.status_code != 401:
            raise
        raise PublishError(
            f"The token in {token_env} is invalid or expired; export a valid token "
            f"of {expected_user!r}."
        ) from None
    check_token(identity, expected_user=expected_user, org=org, collections=collections)
    return api


def publish(
    upload: Upload,
    manifest: dict[str, Any],
    *,
    api: HfApi | None,
    private: bool,
    force: bool,
) -> None:
    """Hash *upload* and commit it unless *manifest* already pins its files.

    The commit replaces every file the repository held. Its SHA and the file
    digests are recorded in *manifest*, which is written to :data:`MANIFEST`.
    With ``api=None`` (a dry run) nothing is committed or written.
    """

    # Building an operation hashes its file once; the Hub client reuses it.
    operations = {
        path: CommitOperationAdd(path, source) for path, source in upload.files.items()
    }
    digests = {
        path: operation.upload_info.sha256.hex()
        for path, operation in operations.items()
    }
    pins = {key: pin.pinned(digests) for key, pin in upload.pins.items()}
    if (
        pins
        and not force
        and all(
            _unpinned(manifest[table].get(name)) == entry
            for (table, name), entry in pins.items()
        )
    ):
        print(f"{upload.repo_id}: unchanged, already pinned by the manifest.")
        return
    if api is None:
        _print_plan(upload, digests)
        return

    repo_id, repo_type = upload.repo_id, upload.repo_type
    _retrying(
        api.create_repo,
        repo_id,
        repo_type=repo_type,
        private=private,
        exist_ok=True,
    )
    existing = _retrying(api.list_repo_files, repo_id, repo_type=repo_type)
    stale = set(existing) - operations.keys() - HUB_FILES
    changes = [
        *operations.values(),
        *(CommitOperationDelete(path) for path in sorted(stale)),
    ]
    # Called directly, so its overload returns a CommitInfo, not a Future.
    commit = _retrying(
        lambda: api.create_commit(
            repo_id,
            operations=changes,
            commit_message=f"Publish with Meristax {__version__}",
            repo_type=repo_type,
        )
    )
    print(f"{upload.repo_id}: published commit {commit.oid}.")
    if not pins:
        for path, digest in sorted(digests.items()):
            print(f"  {path}  sha256={digest}")
        return
    for (table, name), entry in pins.items():
        manifest[table][name] = entry | {"revision": commit.oid}
    write_manifest(manifest)


def publish_uploads(
    uploads: Sequence[Upload], *, api: HfApi | None, private: bool, force: bool
) -> None:
    """Publish *uploads* with :func:`publish`, sharing one manifest."""

    manifest = read_manifest()
    for upload in uploads:
        publish(upload, manifest, api=api, private=private, force=force)


def sync_collections(
    api: HfApi | None,
    catalog: Catalog,
    repositories: Iterable[Repository],
    org: str,
    *,
    private: bool = False,
) -> None:
    """Add *repositories* to their families' collections on *org*.

    Collections are created when missing, private when *private*; items
    already present are kept.
    """

    members: dict[str, list[Repository]] = {}
    for repository in repositories:
        members.setdefault(repository.family.collection, []).append(repository)
    if api is None:
        for title, collected in members.items():
            print(f"Collection {title!r}: {', '.join(r.name for r in collected)}.")
        return
    # Creating a collection that exists still counts against the Hub's daily
    # creation limit, so existing ones are looked up first.
    existing = {
        collection.title: collection.slug
        for collection in _retrying(api.list_collections, owner=org, limit=100)
    }
    for title, collected in members.items():
        if title in existing:
            slug = existing[title]
            present = {
                item.item_id for item in _retrying(api.get_collection, slug).items
            }
        else:
            slug = _retrying(
                api.create_collection,
                title,
                namespace=org,
                description=catalog.collections[title],
                private=private,
            ).slug
            present = set()
        for repository in collected:
            item_id = f"{org}/{repository.name}"
            if item_id not in present:
                _retrying(api.add_collection_item, slug, item_id, "model")
        print(f"Collection {title!r}: {len(collected)} repositories.")
    if members:
        print(
            f"The Hub API cannot pin collections: pin new ones on "
            f"https://huggingface.co/{org} by hand."
        )


def read_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def write_manifest(manifest: Mapping[str, Any]) -> None:
    """Replace :data:`MANIFEST` atomically, so an interrupted run never leaves
    it half-written."""

    with atomic_file(MANIFEST) as temporary:
        temporary.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publish staged Meristax checkpoints to the Hugging Face Hub.",
        epilog=f"Repositories are listed in {REPOSITORIES.relative_to(ROOT)}.",
    )
    parser.add_argument(
        "--staging",
        type=Path,
        help="Directory holding one save_model checkpoint directory per variant "
        "and one directory per dataset repository; without it, nothing is "
        "published.",
    )
    parser.add_argument("--org", default=DEFAULT_ORG, help="Hub organization.")
    parser.add_argument(
        "--expected-user",
        help="Hub account the token must belong to; required unless --dry-run.",
    )
    parser.add_argument(
        "--token-env",
        default=DEFAULT_TOKEN_ENV,
        help="Environment variable holding the Hub token (default: %(default)s).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="NAME",
        help="Publish only these repositories, given by repository or variant name. "
        "They must be staged; otherwise repositories with nothing staged are skipped.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create new repositories and collections private.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Commit even when the manifest pins the staged files, to update model "
        "cards, LICENSE or NOTICE; the Hub skips files that did not change.",
    )
    parser.add_argument(
        "--collections",
        action="store_true",
        help="Add the selected repositories that are staged or already published "
        "to their families' collections.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Hash, check and render everything, print what would be committed, "
        "and write nothing; needs no token or network.",
    )
    args = parser.parse_args(argv)
    if args.staging is None and not args.collections:
        parser.error("pass --staging, --collections, or both.")
    if not args.dry_run and not args.expected_user:
        parser.error("--expected-user is required unless --dry-run is given.")
    return args


def run(args: argparse.Namespace) -> None:
    """Publish what *args* selects; see :func:`parse_args`."""

    catalog = load_catalog()
    targets = catalog.select(args.only)
    uploads = (
        []
        if args.staging is None
        else plan_uploads(
            catalog, targets, args.staging, args.org, require_all=bool(args.only)
        )
    )
    api = (
        None
        if args.dry_run
        else authenticated_api(
            args.token_env,
            expected_user=args.expected_user,
            org=args.org,
            collections=args.collections,
        )
    )
    publish_uploads(uploads, api=api, private=args.private, force=args.force)
    if args.collections:
        # A dry run writes no manifest, so what it would publish is counted
        # through the uploads.
        published = {u.repo_id for u in uploads} | {
            entry["repo_id"] for entry in read_manifest()["models"].values()
        }
        repositories = []
        for target in targets:
            if not isinstance(target, Repository):
                continue
            if f"{args.org}/{target.name}" in published:
                repositories.append(target)
            else:
                print(f"{args.org}/{target.name}: not published, so in no collection.")
        sync_collections(api, catalog, repositories, args.org, private=args.private)


def main(argv: Sequence[str] | None = None) -> None:
    try:
        run(parse_args(argv))
    except PublishError as error:
        raise SystemExit(f"error: {error}") from None


def _check_keys(
    owner: str,
    table: Mapping[str, Any],
    required: Collection[str],
    optional: Collection[str] = (),
) -> None:
    """Check that *table* has every *required* key and no other than *optional*.

    Raises:
        PublishError: Naming *owner* and its missing and unknown keys.
    """

    missing = sorted(set(required) - table.keys())
    unknown = sorted(table.keys() - set(required) - set(optional))
    problems = [
        *([f"lacks {', '.join(missing)}"] if missing else []),
        *([f"has unknown {', '.join(unknown)}"] if unknown else []),
    ]
    if problems:
        raise PublishError(f"{owner} in {REPOSITORIES.name} {' and '.join(problems)}.")


def _staged_files(directory: Path) -> list[Path]:
    """The files of a staged checkpoint directory, which has no subdirectories."""

    paths = sorted(directory.iterdir())
    nested = [path.name for path in paths if not path.is_file()]
    if nested:
        raise PublishError(
            f"{directory} must hold only files, as save_model writes them; it has "
            f"{', '.join(nested)}."
        )
    return paths


def _community_files(
    family: Family, repo_id: str, card: str
) -> dict[str, Path | bytes]:
    """The model card, license and notice every repository holds."""

    notice = Template(NOTICE_TEMPLATE.read_text(encoding="utf-8")).substitute(
        repository=repo_id,
        name=family.name,
        license_title=family.license_title,
        license_url=family.license_url,
        notice=family.notice,
    )
    return {
        "README.md": card.encode(),
        "LICENSE": (LICENSES / family.license_file).read_bytes(),
        "NOTICE": notice.encode(),
    }


def _license_metadata(family: Family) -> dict[str, Any]:
    """Card metadata naming the license; ``None`` fields are left out of the card."""

    return {
        "license": family.license,
        "license_name": family.license_name,
        "license_link": "LICENSE" if family.license_name else None,
    }


def _license_text(family: Family) -> str:
    text = (
        f"These files are derived from {family.name} and keep their upstream "
        f"license, [{family.license_title}]({family.license_url}), not Meristax's "
        "own MIT and Apache-2.0 licenses. [LICENSE](LICENSE) is a snapshot of those "
        "terms and [NOTICE](NOTICE) holds the attribution they require. The terms "
        "can change upstream, so check the linked current version before use. This "
        "is an independent conversion, not an official release of the upstream "
        "authors, and no endorsement by them is implied."
    )
    return f"{text}\n\n{family.license_note}" if family.license_note else text


def _usage(repo_id: str, components: Sequence[Component], extra: str | None) -> str:
    """A snippet loading every component, through its factory when it has one
    and from ``config.json`` otherwise, followed by the family's *extra* lines."""

    imports = ["import meristax"]
    loads = []
    alternatives = []
    for component in components:
        name = component.subfolder or "model"
        subfolder = (
            f', subfolder="{component.subfolder}"' if component.subfolder else ""
        )
        load = f'{name} = meristax.from_pretrained("{repo_id}"{subfolder})'
        module = _factory_module(component)
        if module is None:
            loads.append(load)
        else:
            imports.append(f"from {module} import {component.variant}")
            loads.append(f"{name} = {component.variant}(pretrained=True)")
            alternatives.append(load)
    lines = [*imports, ""]
    if alternatives:
        lines += [
            "# Build the architecture and load the weights this Meristax release pins.",
            *loads,
            "",
            "# Or read the architecture from config.json.",
            *alternatives,
        ]
    else:
        lines += loads
    if extra:
        lines += ["", extra.strip()]
    return "\n".join(lines)


def _factory_module(component: Component) -> str | None:
    """The module whose factory of the component's variant loads it, if any."""

    if component.checkpoint.modality is None:
        return None
    module = f"meristax.{component.checkpoint.modality}.models"
    return (
        module if hasattr(importlib.import_module(module), component.variant) else None
    )


def _checkpoint_table(components: Sequence[Component]) -> str:
    rows = [
        "| Location | Variant | Architecture | Modality | Weights |",
        "| --- | --- | --- | --- | --- |",
    ]
    inputs = []
    for component in components:
        checkpoint = component.checkpoint
        location = f"`{component.prefix}`" if component.subfolder else "root"
        rows.append(
            f"| {location} | `{component.variant}` | `{checkpoint.architecture}` | "
            f"{checkpoint.modality} | {_size(checkpoint.total_weight_bytes)} |"
        )
        if checkpoint.input_spec:
            heading = f" of `{component.prefix}`" if component.subfolder else ""
            inputs.append(f"Inputs{heading}:\n\n{_inputs(checkpoint.input_spec)}")
    config = "Each" if len(components) > 1 else "The"
    return "\n\n".join(
        [
            "\n".join(rows),
            (
                f"{config} `config.json` records the constructor arguments and the "
                "provenance of its checkpoint."
            ),
            *inputs,
        ]
    )


def _inputs(input_spec: Mapping[str, Any]) -> str:
    """A table of the inputs when *input_spec* lists them as ``meristax.catalog``
    describes them (``ModelInput.to_dict()`` under ``"inputs"``), else its JSON."""

    inputs = input_spec.get("inputs")
    fields = {field.name for field in dataclasses.fields(ModelInput)}
    if not (
        input_spec.keys() == {"inputs"}
        and isinstance(inputs, list)
        and all(isinstance(item, Mapping) and item.keys() == fields for item in inputs)
    ):
        return f"```json\n{_json(input_spec)}\n```"
    rows = [
        "| Argument | Shape | Axes | Dtype | Description |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in inputs:
        shape = " × ".join(map(str, item["shape"])) or "scalar"
        rows.append(
            f"| `{item['name']}` | {shape} | {', '.join(item['axes'])} | "
            f"`{item['dtype']}` | {item['description']} |"
        )
    return "\n".join(rows)


def _conversion(components: Sequence[Component]) -> str:
    """Where each component comes from and how it was compared, as recorded."""

    blocks = [
        (
            "The weights were converted to Meristax's JAX/Equinox parameter layout and "
            "stored as safetensors."
        )
    ]
    for component in components:
        facts = _provenance_facts(component.checkpoint.provenance)
        if facts:
            heading = f"`{component.prefix}`:\n\n" if component.subfolder else ""
            blocks.append(heading + "\n".join(f"- {fact}" for fact in facts))
    return "\n\n".join(blocks)


def _provenance_facts(provenance: Mapping[str, Any]) -> list[str]:
    """The source and comparisons *provenance* records, one sentence each.

    The upstream source is recorded as ``upstream_repo`` (a Hub or GitHub
    repository), ``upstream_revision``, ``checkpoint`` and ``checkpoint_sha256``,
    as the converters in ``models/`` write them; other keys, such as library
    versions, stay in ``config.json``.
    """

    facts = []
    if upstream := provenance.get("upstream_repo"):
        revision = provenance.get("upstream_revision")
        checkpoint = provenance.get("checkpoint")
        digest = provenance.get("checkpoint_sha256")
        facts.append(
            f"Upstream source: `{upstream}`"
            + (f" at revision `{revision}`" if revision else "")
            + (", checkpoint" if checkpoint or digest else "")
            + (f" `{checkpoint}`" if checkpoint else "")
            + (f" with SHA-256 `{digest}`" if digest else "")
            + "."
        )
    if archive := provenance.get("equimo_archive_sha256"):
        repo, revision = provenance["equimo_repo"], provenance["equimo_revision"]
        version = provenance.get("equimo_version")
        facts.append(
            f"Converted from an Equimo{f' {version}' if version else ''} archive of "
            f"[`{repo}`](https://huggingface.co/{repo}/tree/{revision}), "
            f"SHA-256 `{archive}`."
        )
    if "validation" in provenance:
        errors = _largest_errors(provenance["validation"])
        facts.append(
            "Outputs compared with the upstream implementation"
            + (
                ": largest "
                + ", ".join(
                    f"{metric.replace('_', ' ')} {value:.3g}"
                    for metric, value in errors.items()
                )
                if errors
                else "; `config.json` records the results"
            )
            + "."
        )
    return facts


def _largest_errors(record: Any) -> dict[str, float]:
    """The largest value of every ``*_error`` metric in *record*, however nested."""

    errors: dict[str, float] = {}

    def visit(node: Any, metric: str | None) -> None:
        if isinstance(node, Mapping):
            for key, value in node.items():
                visit(value, key if key.endswith("_error") else metric)
        elif isinstance(node, list):
            for item in node:
                visit(item, metric)
        elif metric and isinstance(node, int | float) and not isinstance(node, bool):
            errors[metric] = max(node, errors.get(metric, node))

    visit(record, None)
    return errors


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False)


def _size(nbytes: int) -> str:
    if nbytes >= 10**9:
        return f"{nbytes / 10**9:.2f} GB"
    return f"{nbytes / 10**6:.1f} MB"


def _unpinned(entry: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """A manifest entry without the commit, to compare with a planned one."""

    if entry is None:
        return None
    return {key: value for key, value in entry.items() if key != "revision"}


def _print_plan(upload: Upload, digests: Mapping[str, str]) -> None:
    print(f"{upload.repo_id} ({upload.repo_type}) would be committed with:")
    for path, source in upload.files.items():
        size = source.stat().st_size if isinstance(source, Path) else len(source)
        print(f"  {path}  {_size(size)}  sha256={digests[path]}")
    print(f"\n{upload.card}")


def _retrying[**P, T](call: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Call *call*, backing off exponentially on Hub rate limits (HTTP 429).

    A reset time the Hub states is waited out in full.
    """

    attempt = 1
    while True:
        try:
            return call(*args, **kwargs)
        except HfHubHTTPError as error:
            if error.response.status_code != 429 or attempt == RATE_LIMIT_ATTEMPTS:
                raise
            limit = parse_ratelimit_headers(error.response.headers)
            delay = max(
                _retry_after_seconds(error.response.headers),
                limit.reset_in_seconds if limit else 0,
                2**attempt,
            )
            if delay > MAX_RATE_LIMIT_WAIT_S:
                raise PublishError(
                    f"The Hub rate-limits this action for {delay / 3600:.1f} h; "
                    f"rerun once it allows it again. {error.response.text}"
                ) from error
            print(f"Rate limited by the Hub; retrying in {delay} s.")
            time.sleep(delay)
            attempt += 1


def _retry_after_seconds(headers: Mapping[str, str]) -> int:
    """The wait a ``Retry-After`` header asks for: seconds or an HTTP date."""

    value = headers.get("retry-after")
    if value is None:
        return 0
    if value.isdigit():
        return int(value)
    return max(0, math.ceil(parsedate_to_datetime(value).timestamp() - time.time()))


if __name__ == "__main__":
    main()
