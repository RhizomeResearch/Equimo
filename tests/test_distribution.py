import subprocess
import sys
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from email.policy import default
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).parents[1]
DIST_DIR = ROOT / "dist"
EXPECTED_LICENSE_FILES = [
    "LICENSE.md",
    "LICENSES/Apache-2.0.txt",
    "LICENSES/pretrained/README.md",
    "LICENSES/pretrained/ast-BSD-3-Clause.txt",
    "LICENSES/pretrained/convnext-Apache-2.0.txt",
    "LICENSES/pretrained/convnextv2-CC-BY-NC-4.0.txt",
    "LICENSES/pretrained/dinov2-Apache-2.0.txt",
    "LICENSES/pretrained/dinov3-License.md",
    "LICENSES/pretrained/eupe-FAIR-Noncommercial-Research-License.md",
    "LICENSES/pretrained/lingbot-vision-Apache-2.0.txt",
    "LICENSES/pretrained/sam-License.md",
    "LICENSES/pretrained/siglip2-Apache-2.0.txt",
    "LICENSES/pretrained/t0-alpha-Apache-2.0.txt",
    "LICENSES/pretrained/tabpfn-3-License-v1.0.txt",
    "LICENSES/pretrained/tips-Apache-2.0.txt",
    "LICENSES/tfc-t0-APACHE-2.0.txt",
    "NOTICE",
]


@pytest.fixture(scope="module")
def built_distributions():
    if not DIST_DIR.exists():
        pytest.skip("distribution artifacts have not been built")

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    distribution_name = project["name"].lower()
    version = project["version"]
    wheel = DIST_DIR / f"{distribution_name}-{version}-py3-none-any.whl"
    sdist = DIST_DIR / f"{distribution_name}-{version}.tar.gz"

    artifact_names = {
        path.name
        for path in DIST_DIR.iterdir()
        if path.suffix == ".whl" or path.name.endswith(".tar.gz")
    }
    assert artifact_names == {wheel.name, sdist.name}
    return project, wheel, sdist


def test_wheel_metadata_matches_project(built_distributions):
    project, wheel, _ = built_distributions

    with zipfile.ZipFile(wheel) as archive:
        metadata_path = next(
            path for path in archive.namelist() if path.endswith(".dist-info/METADATA")
        )
        metadata = BytesParser(policy=default).parsebytes(archive.read(metadata_path))

    assert metadata["Name"] == project["name"]
    assert metadata["Version"] == project["version"]
    assert SpecifierSet(metadata["Requires-Python"]) == SpecifierSet(
        project["requires-python"]
    )
    assert metadata["License-Expression"] == project["license"]
    assert metadata.get_all("License-File") == EXPECTED_LICENSE_FILES
    assert metadata["Description-Content-Type"] == "text/markdown"
    assert (
        metadata.get_payload(decode=True).decode()
        == (ROOT / project["readme"]).read_text()
    )


def test_built_distributions_contain_all_package_modules(built_distributions):
    project, wheel, sdist = built_distributions
    source_modules = {
        path.relative_to(ROOT / "src").as_posix()
        for path in (ROOT / "src" / "meristax").rglob("*.py")
    }

    with zipfile.ZipFile(wheel) as archive:
        wheel_modules = {path for path in archive.namelist() if path.endswith(".py")}
        wheel_contents = set(archive.namelist())
        wheel_licenses = {
            path
            for path in archive.namelist()
            if ".dist-info/licenses/" in path and not path.endswith("/")
        }

    sdist_root = f"{project['name'].lower()}-{project['version']}"
    with tarfile.open(sdist, "r:gz") as archive:
        sdist_contents = set(archive.getnames())
        sdist_modules = {
            path.removeprefix(f"{sdist_root}/src/")
            for path in sdist_contents
            if path.startswith(f"{sdist_root}/src/meristax/") and path.endswith(".py")
        }

    assert wheel_modules == source_modules
    assert "meristax/language/data/bpe_simple_vocab_16e6.txt.gz" in wheel_contents
    assert "meristax/_hub_manifest.json" in wheel_contents
    assert {path.split(".dist-info/licenses/", 1)[1] for path in wheel_licenses} == set(
        EXPECTED_LICENSE_FILES
    )
    assert sdist_modules == source_modules
    assert {
        f"{sdist_root}/PKG-INFO",
        f"{sdist_root}/CHANGELOG.md",
        f"{sdist_root}/docs/licensing/sam3-provenance.md",
        f"{sdist_root}/docs/licensing/t0-source-provenance.md",
        f"{sdist_root}/LICENSE.md",
        *(f"{sdist_root}/{path}" for path in EXPECTED_LICENSE_FILES),
        f"{sdist_root}/models/huggingface/NOTICE",
        f"{sdist_root}/models/huggingface/README.md",
        f"{sdist_root}/models/huggingface/convnext-conversion.json",
        f"{sdist_root}/models/huggingface/repositories.toml",
        f"{sdist_root}/README.md",
        f"{sdist_root}/docs/migration-v2.md",
        f"{sdist_root}/docs/migration-v3.md",
        f"{sdist_root}/docs/stability.md",
        f"{sdist_root}/docs/timeseries.md",
        f"{sdist_root}/pyproject.toml",
        f"{sdist_root}/src/meristax/language/data/bpe_simple_vocab_16e6.txt.gz",
        f"{sdist_root}/src/meristax/_hub_manifest.json",
    } <= sdist_contents


def test_wheel_imports_from_clean_environment(built_distributions, tmp_path):
    project, wheel, _ = built_distributions
    venv = tmp_path / "wheel-venv"
    python = venv / "bin" / "python"

    subprocess.run(
        ["uv", "venv", str(venv), "--python", sys.executable],
        check=True,
        cwd=tmp_path,
    )
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), str(wheel)],
        check=True,
        cwd=tmp_path,
    )

    smoke_test = """
import importlib
import importlib.metadata
from pathlib import Path
import sys

import meristax

expected_version = sys.argv[1]
assert meristax.__version__ == importlib.metadata.version("meristax") == expected_version

environment = Path(sys.prefix).resolve()
for name in (
    "meristax",
    "meristax.vision",
    "meristax.language",
    "meristax.audio",
    "meristax.tabular",
    "meristax.timeseries",
):
    module = importlib.import_module(name)
    assert Path(module.__file__).resolve().is_relative_to(environment)

# The packaged manifest resolves pinned weights; importing it must not need the Hub client.
from meristax import _hub
assert set(_hub.load_manifest()) == {"schema_version", "models", "tokenizers"}
assert "huggingface_hub" not in sys.modules
"""
    subprocess.run(
        [str(python), "-I", "-c", smoke_test, project["version"]],
        check=True,
        cwd=tmp_path,
    )
