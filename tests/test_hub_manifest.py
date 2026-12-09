"""The pinned Hub manifest, the repository inventory and the publisher that
writes the manifest from it (``models/hub_publish.py``)."""

import ast
import hashlib
import importlib
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import equinox as eqx
import httpx
import huggingface_hub
import jax
import jax.numpy as jnp
import pytest

from cases.pretrained_cases import PRETRAINED_FAMILY_PREFIXES
from meristax import _hub, registry
from meristax._checkpoint_limits import DEFAULT_CHECKPOINT_LIMITS
from meristax.catalog import ModelInput
from meristax.serialization import save_model
from support.hub import REVISION, install_fake_hub, use_manifest
from support.publisher import CATALOG, hub_publish

ROOT = Path(__file__).parents[1]
MANIFEST = ROOT / "src" / "meristax" / "_hub_manifest.json"
ORG = "RhizomeResearch"
COMMIT = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
MODEL_ENTRY_KEYS = {
    "repo_id",
    "subfolder",
    "revision",
    "modality",
    "family",
    "license",
    "total_weight_bytes",
    "files",
}
TOKENIZER_ENTRY_KEYS = {"repo_id", "subfolder", "revision", "files"}
TOKEN_ENV = "MERISTAX_PUBLISH_HF_TOKEN"
MAINTAINER = {
    "name": "maintainer",
    "orgs": [{"name": ORG, "roleInOrg": "write"}],
    "auth": {"accessToken": {"role": "write"}},
}
EQUIMO_REVISION = "8add307d131813078a1707eaa0923b32eac7ba27"
UPSTREAM_REVISION = "fedcba9876543210fedcba9876543210fedcba98"
INPUT_SPEC = {
    "inputs": [
        ModelInput("x", (3, "rows"), ("channels", "rows"), "float32", "Rows.").to_dict()
    ]
}
INPUT_TABLE = (
    "| Argument | Shape | Axes | Dtype | Description |\n"
    "| --- | --- | --- | --- | --- |\n"
    "| `x` | 3 × rows | channels, rows | `float32` | Rows. |"
)
EQUIMO_PROVENANCE = {
    "equimo_repo": "poiretclement/equimo",
    "equimo_revision": EQUIMO_REVISION,
    "equimo_archive_sha256": "ab" * 32,
    "equimo_version": "2.8.0",
}
# What a converted checkpoint records, but upstream_repo, which is the
# repository's base_model.
STAGED_PROVENANCE = EQUIMO_PROVENANCE | {
    "upstream_revision": UPSTREAM_REVISION,
    "checkpoint": "model.safetensors",
    "checkpoint_sha256": "cd" * 32,
    "torch_version": "2.9.1",
    "validation": [
        {"seed": 0, "features": {"mean_absolute_error": 1e-6}},
        {
            "seed": 1,
            "features": {"mean_absolute_error": 3e-6, "max_absolute_error": 2e-5},
        },
    ],
}
CONVERTED = (
    "Converted from an Equimo 2.8.0 archive of [`poiretclement/equimo`]"
    f"(https://huggingface.co/poiretclement/equimo/tree/{EQUIMO_REVISION}), "
    f"SHA-256 `{'ab' * 32}`."
)
UPSTREAM_ERRORS = (
    "Outputs compared with the upstream implementation: largest mean absolute "
    "error 3e-06, max absolute error 2e-05."
)


def _modality(variant: str) -> str:
    if variant.endswith("_text"):
        return "language"
    family = variant.split("_")[0]
    return {"ast": "audio", "tabpfn": "tabular", "t0": "timeseries"}.get(
        family, "vision"
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _publish_argv(staging: Path, *names: str) -> list[str]:
    return [
        "--staging",
        str(staging),
        "--expected-user",
        "maintainer",
        "--only",
        *names,
    ]


class _Tiny(eqx.Module):
    weight: jax.Array

    def __init__(self):
        self.weight = jnp.arange(2.0)


def _stage_tiny(staging: Path, variant: str, provenance: dict, **options) -> None:
    """Save a tiny checkpoint of *variant* where a conversion script stages it."""

    modality = _modality(variant)
    model_cls = type(f"Tiny{modality.title()}", (_Tiny,), {})
    with pytest.MonkeyPatch.context() as patch:
        # save_model records the registered architecture of a module's class.
        patch.setitem(
            registry._MODEL_REGISTRY, f"tiny{modality}", {modality: model_cls}
        )
        save_model(
            staging / variant,
            model_cls(),
            {},
            variant=variant,
            provenance=provenance,
            **options,
        )


@pytest.fixture(scope="module")
def staging(tmp_path_factory):
    """Stage a tiny checkpoint for every published variant, recording the
    provenance published checkpoints carry, plus the TIPS tokenizer and the test-fixture dataset."""

    directory = tmp_path_factory.mktemp("staged")
    for repository in CATALOG.repositories.values():
        provenance = STAGED_PROVENANCE | {"upstream_repo": repository.base_model}
        for variant in repository.components.values():
            _stage_tiny(directory, variant, provenance)
    (directory / "tips_vitb14_hr_text" / "sentencepiece.model").write_bytes(b"spm")
    fixture = directory / "meristax-test-fixtures" / "sam31" / "reference.safetensors"
    fixture.parent.mkdir(parents=True)
    fixture.write_bytes(b"fixture")
    return directory


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    """Point the publisher at an empty manifest of its own."""

    path = tmp_path / "_hub_manifest.json"
    path.write_text(json.dumps({"models": {}, "schema_version": 1, "tokenizers": {}}))
    monkeypatch.setattr(hub_publish, "MANIFEST", path)
    return path


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Serve the publisher the ``HfApi`` of :func:`support.hub.install_fake_hub`,
    plus the ``whoami`` and collection calls only the publisher makes.

    ``whoami`` answers ``hub.identity``, or raises it when it is an exception.
    """

    remote = install_fake_hub(tmp_path, monkeypatch)
    state = SimpleNamespace(
        identity=MAINTAINER, tokens=[], remote=remote, collections={}, writes=[]
    )
    # install_fake_hub's FakeApi, not the real client it replaced.
    fake_api: Any = huggingface_hub.HfApi

    class PublisherApi(fake_api):
        def __init__(self, token, **kwargs):
            super().__init__(token, **kwargs)
            state.tokens.append(token)

        def whoami(self):
            if isinstance(state.identity, Exception):
                raise state.identity
            return state.identity

        # The Hub keys collections by slug; the fake uses the title as slug.
        def list_collections(self, *, owner, limit):
            return [
                SimpleNamespace(title=title, slug=title)
                for title, collection in state.collections.items()
                if collection["namespace"] == owner
            ][:limit]

        def get_collection(self, slug):
            items = state.collections[slug]["items"]
            return SimpleNamespace(items=[SimpleNamespace(item_id=i) for i in items])

        def create_collection(self, title, *, namespace, description, private):
            # The real Hub counts every create call against a daily limit.
            assert title not in state.collections, "created an existing collection"
            state.writes.append(("create", title))
            state.collections[title] = {
                "namespace": namespace,
                "description": description,
                "private": private,
                "items": [],
            }
            return SimpleNamespace(slug=title)

        def add_collection_item(self, slug, item_id, item_type):
            assert item_type == "model"
            items = state.collections[slug]["items"]
            assert item_id not in items, "added an item twice"
            state.writes.append(("add", item_id))
            items.append(item_id)

    monkeypatch.setattr(hub_publish, "HfApi", PublisherApi)
    monkeypatch.setenv(TOKEN_ENV, "hf_publisher")
    monkeypatch.setenv("HF_TOKEN", "hf_ambient")
    return state


def _remote_files(hub, repo_id: str) -> set[str]:
    return {file.rfilename for file in hub.remote.model_info(repo_id).siblings}


def _commits(hub) -> list[str]:
    return [u["repo_id"] for u in hub.remote.uploads if "commit_message" in u]


def _seed(hub, repo_id: str, *paths: str) -> None:
    """Commit *paths* to *repo_id*, as a repository published before holds them."""

    operations = [
        huggingface_hub.CommitOperationAdd(path, b"old")
        for path in (".gitattributes", *paths)
    ]
    hub.remote.create_commit(repo_id, operations, "Earlier publish")


def _stage(staging: Path, target: Path, *variants: str) -> Path:
    for variant in variants:
        shutil.copytree(staging / variant, target / variant)
    return target


def test_manifest_entries_pin_full_commits_and_sha256_digests():
    manifest = json.loads(MANIFEST.read_text())

    assert manifest.keys() == {"schema_version", "models", "tokenizers"}
    assert manifest["schema_version"] == 1
    for table, keys in (
        ("models", MODEL_ENTRY_KEYS),
        ("tokenizers", TOKENIZER_ENTRY_KEYS),
    ):
        for name, entry in manifest[table].items():
            assert entry.keys() == keys, name
            assert entry["repo_id"].startswith(f"{ORG}/"), name
            assert COMMIT.fullmatch(entry["revision"]), name
            prefix = f"{entry['subfolder']}/" if entry["subfolder"] else ""
            assert entry["files"], name
            for path, digest in entry["files"].items():
                assert path.startswith(prefix), (name, path)
                assert SHA256.fullmatch(digest), (name, path)
    for name, entry in manifest["models"].items():
        prefix = f"{entry['subfolder']}/" if entry["subfolder"] else ""
        assert f"{prefix}config.json" in entry["files"], name
        assert {
            f"{prefix}model.safetensors",
            f"{prefix}model.safetensors.index.json",
        } & entry["files"].keys(), name
        assert entry["total_weight_bytes"] > 0, name


def test_manifest_pins_every_variant_in_its_published_repository():
    manifest = json.loads(MANIFEST.read_text())
    expected_models = {
        variant: (f"{ORG}/{repository.name}", subfolder, repository.family.id)
        for repository in CATALOG.repositories.values()
        for subfolder, variant in repository.components.items()
    }
    expected_tokenizers = {
        name: (f"{ORG}/{tokenizer.repository}", [tokenizer.file])
        for name, tokenizer in CATALOG.tokenizers.items()
    }

    assert {
        variant: (entry["repo_id"], entry["subfolder"], entry["family"])
        for variant, entry in manifest["models"].items()
    } == expected_models
    assert {
        name: (entry["repo_id"], list(entry["files"]))
        for name, entry in manifest["tokenizers"].items()
    } == expected_tokenizers


def test_repositories_publish_each_of_the_136_variants_once():
    repositories = CATALOG.repositories.values()
    variants = [v for r in repositories for v in r.components.values()]

    assert len(CATALOG.repositories) == 129
    assert len(variants) == len(set(variants)) == 136
    assert {r.name for r in repositories if None not in r.components} == {
        "sam3.1",
        *(f"tips-{size}-hr" for size in ("vits14", "vitb14", "vitl14", "vitso400m14")),
        "tips-vitg14-hr",
        "tips-vitg14-lr",
    }
    for repository in repositories:
        assert all(
            v.startswith(f"{repository.family.id}_")
            for v in repository.components.values()
        ), repository.name
        if None in repository.components:
            assert repository.name == repository.components[None].replace("_", "-")
    assert {r.family.id for r in repositories} == set(PRETRAINED_FAMILY_PREFIXES)


def test_families_name_their_license_collection_and_tokenizer_files():
    families = {r.family for r in CATALOG.repositories.values()}
    families |= {d.family for d in CATALOG.datasets.values()}

    assert {f.collection for f in families} == set(CATALOG.collections)
    assert all(len(d) <= 150 for d in CATALOG.collections.values())
    for family in families:
        assert (family.license == "other") == (family.license_name is not None)
        assert (hub_publish.LICENSES / family.license_file).is_file()
        assert family.citation.lstrip().startswith("@")
    for tokenizer in CATALOG.tokenizers.values():
        subfolder, _, _ = tokenizer.file.partition("/")
        assert subfolder in CATALOG.repositories[tokenizer.repository].components


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            'base_model = "facebook/dinov2-with-registers-small"\n',
            "",
            "[repositories.dinov2-vits14-reg] in repositories.toml lacks base_model.",
        ),
        (
            'variant = "dinov2_vits14_reg"\n',
            'variant = "dinov2_vits14_reg"\npipline_tag = "x"\n',
            (
                "[repositories.dinov2-vits14-reg] in repositories.toml has unknown "
                "pipline_tag."
            ),
        ),
        (
            'variant = "dinov2_vits14_reg"\n',
            "",
            "[repositories.dinov2-vits14-reg] needs either variant",
        ),
        (
            'family = "dinov2"\nvariant = "dinov2_vits14_reg"\n',
            'family = "dinov9"\nvariant = "dinov2_vits14_reg"\n',
            "[repositories.dinov2-vits14-reg] names unknown family 'dinov9'.",
        ),
        (
            'collection = "Time Series (T0)"\n',
            'collection = "Time Series"\n',
            "[families.t0] joins collection 'Time Series', which [collections]",
        ),
        (
            'pipeline_tag = "time-series-forecasting"\n',
            "",
            "[families.t0] in repositories.toml lacks pipeline_tag.",
        ),
    ],
)
def test_catalog_errors_name_the_table_and_its_keys(tmp_path, old, new, message):
    text = hub_publish.REPOSITORIES.read_text(encoding="utf-8")
    assert text.count(old) == 1
    path = tmp_path / "repositories.toml"
    path.write_text(text.replace(old, new), encoding="utf-8")

    with pytest.raises(hub_publish.PublishError, match=re.escape(message)):
        hub_publish.load_catalog(path)


def test_dry_run_renders_every_repository_offline(
    staging, manifest, monkeypatch, capsys
):
    def no_network(*args, **kwargs):
        raise AssertionError("a dry run must not reach the Hub")

    monkeypatch.setattr(hub_publish, "HfApi", no_network)
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    before = manifest.read_bytes()

    hub_publish.main(["--staging", str(staging), "--dry-run", "--collections"])

    out = capsys.readouterr().out
    for name in CATALOG.repositories:
        assert f"{ORG}/{name} (model) would be committed with:" in out
    assert f"{ORG}/meristax-test-fixtures (dataset) would be committed with:" in out
    for title in CATALOG.collections:
        assert f"Collection {title!r}:" in out
    assert manifest.read_bytes() == before


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--staging", "{missing}"], "{missing}, which does not exist;"),
        (["--staging", "{empty}"], "Nothing is staged in {empty};"),
        (
            ["--staging", "{partial}", "--only", "dinov2-vits14", "dinov2-vits14-reg"],
            "Nothing is staged in {partial} for dinov2-vits14-reg;",
        ),
    ],
)
def test_staging_without_the_selected_checkpoints_is_an_error(
    staging, tmp_path, argv, message
):
    paths = {name: tmp_path / name for name in ("missing", "empty", "partial")}
    paths["empty"].mkdir()
    _stage(staging, paths["partial"], "dinov2_vits14")

    with pytest.raises(SystemExit, match=re.escape(message.format(**paths))):
        hub_publish.main([*(arg.format(**paths) for arg in argv), "--dry-run"])


def _staged_without_text(staging: Path, target: Path) -> None:
    _stage(staging, target, "tips_vitb14_hr")


def _staged_with_another_variant(staging: Path, target: Path) -> None:
    shutil.copytree(staging / "dinov2_vits14", target / "dinov2_vits14_reg")


def _staged_without_tokenizer(staging: Path, target: Path) -> None:
    _stage(staging, target, "tips_vitb14_hr", "tips_vitb14_hr_text")
    (target / "tips_vitb14_hr_text" / "sentencepiece.model").unlink()


def _staged_with_a_subdirectory(staging: Path, target: Path) -> None:
    _stage(staging, target, "dinov2_vits14_reg")
    (target / "dinov2_vits14_reg" / "extra").mkdir()


@pytest.mark.parametrize(
    ("repository", "stage", "message"),
    [
        ("tips-vitb14-hr", _staged_without_text, "stage every component"),
        ("dinov2-vits14-reg", _staged_with_another_variant, "holds variant"),
        ("tips-vitb14-hr", _staged_without_tokenizer, "needs text/sentencepiece.model"),
        ("dinov2-vits14-reg", _staged_with_a_subdirectory, "must hold only files"),
    ],
)
def test_planning_rejects_inconsistent_staging(
    staging, tmp_path, repository, stage, message
):
    stage(staging, tmp_path)

    with pytest.raises(hub_publish.PublishError, match=re.escape(message)):
        hub_publish.plan_repository(
            CATALOG.repositories[repository], CATALOG, tmp_path, ORG
        )


def _snippet_imports_resolve(snippet: str) -> None:
    for node in ast.walk(ast.parse(snippet)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                importlib.import_module(alias.name)
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), f"{node.module}.{alias.name}"


@pytest.mark.parametrize("name", sorted(CATALOG.repositories))
def test_model_card_states_license_source_usage_and_validation(staging, name):
    repository = CATALOG.repositories[name]
    family = repository.family
    upload = hub_publish.plan_repository(repository, CATALOG, staging, ORG)
    card = huggingface_hub.ModelCard(upload.files["README.md"].decode())
    metadata = card.data.to_dict()

    assert metadata["library_name"] == "meristax"
    assert metadata["license"] == family.license
    assert metadata.get("license_name") == family.license_name
    assert metadata["base_model"] == repository.base_model
    assert metadata["pipeline_tag"] == repository.pipeline_tag
    assert metadata["tags"][:3] == ["jax", "equinox", "meristax"]
    assert set(family.tags) <= set(metadata["tags"])
    assert f"# {name}\n" in card.text
    assert family.citation in card.text
    assert f"[{family.license_title}]({family.license_url})" in card.text
    assert (
        f"Upstream model: [`{repository.base_model}`]"
        f"(https://huggingface.co/{repository.base_model})."
    ) in card.text
    upstream = (
        f"Upstream source: `{repository.base_model}` at revision "
        f"`{UPSTREAM_REVISION}`, checkpoint `model.safetensors` with SHA-256 "
        f"`{'cd' * 32}`."
    )
    for fact in (upstream, CONVERTED, UPSTREAM_ERRORS):
        assert card.text.count(fact) == len(repository.components)
    assert "Inputs" not in card.text
    snippet = card.text.split("```python\n", 1)[1].split("\n```", 1)[0]
    _snippet_imports_resolve(snippet)
    for subfolder, variant in repository.components.items():
        assert f"`{variant}`" in card.text
        argument = f', subfolder="{subfolder}"' if subfolder else ""
        target = subfolder or "model"
        assert (
            f'{target} = meristax.from_pretrained("{ORG}/{name}"{argument})' in snippet
        )
        has_factory = not (variant.startswith("tips_") and variant.endswith("_text"))
        assert (f"{target} = {variant}(pretrained=True)" in snippet) == has_factory
    if family.usage:
        assert snippet.endswith(family.usage.strip())
    if family.license_note:
        assert family.license_note in card.text
    assert (
        upload.files["LICENSE"]
        == (hub_publish.LICENSES / family.license_file).read_bytes()
    )
    notice = upload.files["NOTICE"].decode()
    assert notice.startswith(f"{ORG}/{name}\n")
    assert f"\n{family.license_title}\n" in notice
    assert f"\n{family.license_url}\n" in notice
    assert family.notice in notice


@pytest.mark.parametrize(
    ("provenance", "facts"),
    [
        ({}, []),
        (EQUIMO_PROVENANCE, [CONVERTED]),
        (
            {"upstream_repo": "facebook/dinov2-small"},
            [("Upstream source: `facebook/dinov2-small`.")],
        ),
        (
            {
                "upstream_repo": "facebook/sam3.1",
                "checkpoint_sha256": "cd" * 32,
                "torch_version": "2.9.1",
            },
            [
                (
                    "Upstream source: `facebook/sam3.1`, checkpoint with SHA-256 "
                    f"`{'cd' * 32}`."
                )
            ],
        ),
        (
            {"validation": {"mean_absolute_error": {"pooled": 2e-6, "tokens": 5e-6}}},
            [
                (
                    "Outputs compared with the upstream implementation: largest mean "
                    "absolute error 5e-06."
                )
            ],
        ),
        (
            {"validation": {"passed": True}},
            [
                (
                    "Outputs compared with the upstream implementation; `config.json` "
                    "records the results."
                )
            ],
        ),
    ],
)
def test_cards_state_only_the_provenance_config_json_records(provenance, facts):
    assert hub_publish._provenance_facts(provenance) == facts


def test_cards_show_the_inputs_a_checkpoint_records(tmp_path):
    _stage_tiny(tmp_path, "dinov2_vits14_reg", {}, input_spec=INPUT_SPEC)
    repository = CATALOG.repositories["dinov2-vits14-reg"]

    upload = hub_publish.plan_repository(repository, CATALOG, tmp_path, ORG)

    assert f"Inputs:\n\n{INPUT_TABLE}\n" in upload.card


def test_cards_show_inputs_outside_the_catalog_layout_as_json():
    spec = {"x": {"shape": [2], "dtype": "float32"}}

    assert hub_publish._inputs(spec) == (
        '```json\n{\n  "x": {\n    "dtype": "float32",\n    "shape": [\n      2\n    ]\n  }\n}\n```'
    )


@pytest.mark.parametrize(
    ("identity", "extra", "message"),
    [
        (
            MAINTAINER | {"name": "someone-else"},
            [],
            "not --expected-user 'maintainer'",
        ),
        (MAINTAINER | {"auth": {"accessToken": {"role": "read"}}}, [], "is read-only"),
        (MAINTAINER | {"orgs": []}, [], "needs the write or admin role"),
        (
            MAINTAINER | {"orgs": [{"name": ORG, "roleInOrg": "read"}]},
            [],
            "needs the write or admin role",
        ),
        (
            MAINTAINER
            | {
                "auth": {
                    "accessToken": {
                        "role": "fineGrained",
                        "fineGrained": {
                            "scoped": [
                                {
                                    "entity": {"name": ORG},
                                    "permissions": ["repo.content.read"],
                                }
                            ]
                        },
                    }
                }
            },
            [],
            "lacks repo.write",
        ),
        (
            MAINTAINER
            | {
                "auth": {
                    "accessToken": {
                        "role": "fineGrained",
                        "fineGrained": {
                            "scoped": [
                                {
                                    "entity": {"name": ORG},
                                    "permissions": ["repo.write"],
                                }
                            ]
                        },
                    }
                }
            },
            ["--collections"],
            "lacks collection.write",
        ),
        (
            huggingface_hub.errors.HfHubHTTPError(
                "401",
                response=httpx.Response(
                    401, request=httpx.Request("GET", "https://huggingface.co")
                ),
            ),
            [],
            f"The token in {TOKEN_ENV} is invalid or expired",
        ),
    ],
)
def test_preflight_rejects_tokens_that_cannot_publish_before_any_write(
    staging, manifest, hub, identity, extra, message
):
    hub.identity = identity
    before = manifest.read_bytes()

    with pytest.raises(SystemExit, match=re.escape(message)):
        hub_publish.main([*_publish_argv(staging, "dinov2-vits14-reg"), *extra])

    assert hub.tokens == ["hf_publisher"]
    assert hub.remote.uploads == []
    assert manifest.read_bytes() == before


def test_publishing_needs_the_named_token_variable_not_ambient_credentials(
    staging, manifest, hub, monkeypatch
):
    monkeypatch.delenv(TOKEN_ENV)

    with pytest.raises(SystemExit, match=f"Set {TOKEN_ENV}"):
        hub_publish.main(_publish_argv(staging, "dinov2-vits14-reg"))

    assert hub.tokens == []


def test_publish_pins_the_commit_and_replaces_stale_files_then_skips_reruns(
    staging, manifest, hub, monkeypatch, capsys
):
    repo_id = f"{ORG}/tips-vitb14-hr"
    _seed(hub, repo_id, "text/model-old.safetensors")
    argv = _publish_argv(staging, "tips_vitb14_hr_text")

    hub_publish.main(argv)

    published = json.loads(manifest.read_text())
    revision = REVISION
    for subfolder, variant in (
        ("vision", "tips_vitb14_hr"),
        ("text", "tips_vitb14_hr_text"),
    ):
        entry = published["models"][variant]
        assert entry["revision"] == revision
        assert entry["subfolder"] == subfolder
        assert entry["files"] == {
            f"{subfolder}/{name}": _sha256(staging / variant / name)
            for name in ("config.json", "model.safetensors")
        }
        assert (
            entry["total_weight_bytes"]
            == (staging / variant / "model.safetensors").stat().st_size
        )
    tokenizer = staging / "tips_vitb14_hr_text" / "sentencepiece.model"
    assert published["tokenizers"]["sentencepiece_tips"] == {
        "repo_id": repo_id,
        "subfolder": "text",
        "revision": revision,
        "files": {"text/sentencepiece.model": _sha256(tokenizer)},
    }
    assert _remote_files(hub, repo_id) == {
        ".gitattributes",
        "README.md",
        "LICENSE",
        "NOTICE",
        "vision/config.json",
        "vision/model.safetensors",
        "text/config.json",
        "text/model.safetensors",
        "text/sentencepiece.model",
    }
    assert hub.tokens == ["hf_publisher"]

    # Meristax resolves and fetches the published checkpoint and tokenizer.
    use_manifest(monkeypatch, published["models"], published["tokenizers"])
    source = _hub.resolve_source(repo_id, subfolder="text")
    assert isinstance(source, _hub.HubSource)
    assert source == _hub.HubSource(
        repo_id, "text", revision, published["models"]["tips_vitb14_hr_text"]["files"]
    )
    fetched = _hub.fetch_checkpoint(source, DEFAULT_CHECKPOINT_LIMITS)
    assert (fetched.directory / "model.safetensors").read_bytes() == (
        staging / "tips_vitb14_hr_text" / "model.safetensors"
    ).read_bytes()
    path, _ = _hub.download_single_file("sentencepiece_tips")
    assert path.read_bytes() == tokenizer.read_bytes()

    commits = _commits(hub)
    hub_publish.main(argv)

    assert commits == [repo_id, repo_id]
    assert _commits(hub) == commits
    assert f"{repo_id}: unchanged" in capsys.readouterr().out


def test_dataset_publish_replaces_its_files_and_prints_digests_without_pins(
    staging, manifest, hub, capsys
):
    repo_id = f"{ORG}/meristax-test-fixtures"
    _seed(hub, repo_id, "old.bin")
    before = manifest.read_bytes()

    hub_publish.main(_publish_argv(staging, "meristax-test-fixtures"))

    assert _remote_files(hub, repo_id) == {
        ".gitattributes",
        "README.md",
        "LICENSE",
        "NOTICE",
        "sam31/reference.safetensors",
    }
    fixture = staging / "meristax-test-fixtures" / "sam31" / "reference.safetensors"
    out = capsys.readouterr().out
    assert f"sam31/reference.safetensors  sha256={_sha256(fixture)}" in out
    assert manifest.read_bytes() == before


def test_collections_gain_the_published_repositories_once(
    staging, manifest, hub, capsys
):
    argv = [
        *_publish_argv(staging, "dinov2-vits14-reg", "dinov2-vits14"),
        "--collections",
    ]

    hub_publish.main(argv)
    hub_publish.main(argv)

    title = CATALOG.repositories["dinov2-vits14"].family.collection
    # The second run finds the collection and its items: no write at all.
    assert hub.writes == [
        ("create", title),
        ("add", f"{ORG}/dinov2-vits14-reg"),
        ("add", f"{ORG}/dinov2-vits14"),
    ]
    assert hub.collections == {
        title: {
            "namespace": ORG,
            "description": CATALOG.collections[title],
            "private": False,
            "items": [f"{ORG}/dinov2-vits14-reg", f"{ORG}/dinov2-vits14"],
        }
    }
    assert f"pin new ones on https://huggingface.co/{ORG} by hand" in (
        capsys.readouterr().out
    )


def test_collections_alone_sync_only_the_repositories_the_manifest_publishes(
    manifest, hub, capsys
):
    manifest.write_text(
        json.dumps(
            {
                "models": {"dinov2_vits14": {"repo_id": f"{ORG}/dinov2-vits14"}},
                "schema_version": 1,
                "tokenizers": {},
            }
        )
    )
    before = manifest.read_bytes()

    hub_publish.main(
        [
            "--collections",
            "--expected-user",
            "maintainer",
            "--only",
            "dinov2-vits14",
            "dinov2-vits14-reg",
        ]
    )

    title = CATALOG.repositories["dinov2-vits14"].family.collection
    assert hub.writes == [("create", title), ("add", f"{ORG}/dinov2-vits14")]
    assert _commits(hub) == []
    assert manifest.read_bytes() == before
    assert f"{ORG}/dinov2-vits14-reg: not published" in capsys.readouterr().out


def test_a_run_needs_staging_or_collections(capsys):
    with pytest.raises(SystemExit):
        hub_publish.main(["--expected-user", "maintainer"])

    assert "pass --staging, --collections, or both" in capsys.readouterr().err


def test_selecting_an_unknown_repository_suggests_close_names(staging):
    with pytest.raises(SystemExit, match="did you mean dinov2-vits14-reg"):
        hub_publish.main(
            ["--staging", str(staging), "--dry-run", "--only", "dinov2-vits14-regs"]
        )


@pytest.mark.parametrize(
    ("headers", "failures", "waits"),
    [
        ({"ratelimit": '"api";r=0;t=7'}, 1, [7]),
        ({"retry-after": "30", "ratelimit": '"api";r=990;t=7'}, 1, [30]),
        ({"ratelimit": '"api";r=0;t=0'}, 3, [2, 4, 8]),
        ({}, 2, [2, 4]),
    ],
)
def test_rate_limited_calls_back_off_at_least_as_long_as_the_hub_asks(
    monkeypatch, headers, failures, waits
):
    request = httpx.Request("POST", "https://huggingface.co/api/repos/create")
    limited = httpx.Response(429, headers=headers, request=request)
    errors = iter(
        [huggingface_hub.errors.HfHubHTTPError("429", response=limited)] * failures
    )
    slept = []
    monkeypatch.setattr(hub_publish.time, "sleep", slept.append)

    def create():
        error = next(errors, None)
        if error is not None:
            raise error
        return "created"

    assert hub_publish._retrying(create) == "created"
    assert slept == waits


def test_collections_already_on_the_hub_are_reused_not_created(staging, manifest, hub):
    title = CATALOG.repositories["dinov2-vits14"].family.collection
    hub.collections[title] = {
        "namespace": ORG,
        "description": CATALOG.collections[title],
        "private": False,
        "items": [f"{ORG}/dinov2-vits14"],
    }

    hub_publish.main(
        [*_publish_argv(staging, "dinov2-vits14-reg", "dinov2-vits14"), "--collections"]
    )

    assert hub.writes == [("add", f"{ORG}/dinov2-vits14-reg")]


@pytest.mark.parametrize(
    "retry_after", ["80002", "Fri, 01 Jan 2100 00:00:00 GMT"], ids=["seconds", "date"]
)
def test_rate_limits_longer_than_the_wait_limit_fail_at_once(monkeypatch, retry_after):
    request = httpx.Request("POST", "https://huggingface.co/api/collections")
    limited = httpx.Response(
        429,
        headers={"retry-after": retry_after},
        text="You have exceeded the rate limit for collection creation (100 per day).",
        request=request,
    )
    slept = []
    monkeypatch.setattr(hub_publish.time, "sleep", slept.append)

    def create():
        raise huggingface_hub.errors.HfHubHTTPError("429", response=limited)

    with pytest.raises(hub_publish.PublishError, match="100 per day"):
        hub_publish._retrying(create)
    assert slept == []


def test_rate_limits_give_up_after_the_last_attempt(monkeypatch):
    request = httpx.Request("POST", "https://huggingface.co/api/repos/create")
    limited = httpx.Response(429, request=request)
    slept = []
    monkeypatch.setattr(hub_publish.time, "sleep", slept.append)

    def create():
        raise huggingface_hub.errors.HfHubHTTPError("429", response=limited)

    with pytest.raises(huggingface_hub.errors.HfHubHTTPError):
        hub_publish._retrying(create)
    assert slept == [
        2**attempt for attempt in range(1, hub_publish.RATE_LIMIT_ATTEMPTS)
    ]
