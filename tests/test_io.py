"""Tests for serialization and vision IO."""

from dataclasses import FrozenInstanceError, replace
import hashlib
import io
import json
import multiprocessing
import os
import queue
import tarfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lz4.frame
import numpy as np
import pytest

from meristax.registry import _MODEL_REGISTRY, get_model_cls, register_model
from meristax.serialization import (
    CheckpointLimits,
    CheckpointInfo,
    DEFAULT_REPOSITORY_URL,
    _decompress_archive,
    _validate_identifier,
    inspect_checkpoint,
    load_weights,
    save_model,
)
from meristax.vision.io import _center_crop_square
from meristax.vision.layers.posemb import VisionRoPE
from _optional import require_extra
from _pathlike import FsPath

KEY = jr.PRNGKey(0)


def _decompress_archive_worker(archive_path, start_barrier, result_queue):
    try:
        start_barrier.wait(timeout=10)
        decompressed = _decompress_archive(Path(archive_path))
    except BaseException as exc:
        result_queue.put(("error", f"{type(exc).__name__}: {exc}"))
    else:
        result_queue.put(("ok", str(decompressed)))


def _read_lz4_tar(path):
    with lz4.frame.open(path, "rb") as archive:
        with tarfile.open(fileobj=archive, mode="r") as tar:
            return {
                member.name: tar.extractfile(member).read()
                for member in tar.getmembers()
            }


def _write_lz4_tar(path, members):
    with lz4.frame.open(path, "wb") as archive:
        with tarfile.open(fileobj=archive, mode="w") as tar:
            items = members.items() if hasattr(members, "items") else members
            for name, payload in items:
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))


def _read_lz4_tar_info(path):
    with lz4.frame.open(path, "rb") as archive:
        with tarfile.open(fileobj=archive, mode="r") as tar:
            return [
                (
                    member.name,
                    member.mtime,
                    member.mode,
                    member.uid,
                    member.gid,
                    member.uname,
                    member.gname,
                    dict(member.pax_headers),
                )
                for member in tar.getmembers()
            ]


# _validate_identifier


class TestValidateIdentifier:
    @pytest.mark.parametrize(
        "identifier",
        [
            "vit_base_patch16",
            "mlla-small",
            "MyModel123",
            "a",
            "A1_b2-c3",
        ],
    )
    def test_valid_identifiers(self, identifier):
        _validate_identifier(identifier)  # must not raise

    @pytest.mark.parametrize(
        "identifier",
        [
            "../etc/passwd",
            "model/../../secret",
            "model?query=1",
            "model name",
            "model.tar.lz4",
            "model\x00null",
            "model\n",
            "",
            "../../etc/passwd",
            "model?foo=bar&baz=qux",
        ],
    )
    def test_invalid_identifiers_raise(self, identifier):
        with pytest.raises(ValueError, match="Unsafe model identifier"):
            _validate_identifier(identifier)


# _center_crop_square


class TestCenterCropSquare:
    def test_wide_image_crops_width(self):
        arr = jnp.ones((64, 128, 3))
        result = _center_crop_square(arr)
        assert result.shape == (64, 64, 3)

    def test_tall_image_crops_height(self):
        arr = jnp.ones((128, 64, 3))
        result = _center_crop_square(arr)
        assert result.shape == (64, 64, 3)

    def test_crop_is_centered_wide(self):
        """For a 1×4 array [0,1,2,3], center crop to 1×2 should give [1,2]."""
        arr = jnp.arange(4).reshape(1, 4)
        result = _center_crop_square(arr)
        assert result.shape == (1, 1)

    def test_crop_is_centered_tall(self):
        """For a 4×1 array, center crop to 1×1 should yield the middle element."""
        arr = jnp.arange(4).reshape(4, 1)
        result = _center_crop_square(arr)
        assert result.shape == (1, 1)

    def test_no_copy_for_square(self):
        """Square arrays must be returned as-is (same object)."""
        arr = jnp.ones((32, 32, 3))
        assert _center_crop_square(arr) is arr

    def test_1d_raises(self):
        arr = jnp.ones((64,))
        with pytest.raises(ValueError, match="at least 2 dimensions"):
            _center_crop_square(arr)

    def test_2d_hw_array(self):
        arr = jnp.ones((64, 128))
        result = _center_crop_square(arr)
        assert result.shape == (64, 64)


# register_model / get_model_cls


class TestRegisterModel:
    def test_register_default_name(self):
        @register_model()
        class CustomModelA(eqx.Module):
            pass

        assert "custommodela" in _MODEL_REGISTRY
        assert get_model_cls("custommodela") is CustomModelA

    def test_register_custom_name(self):
        @register_model("my_custom_net")
        class CustomModelB(eqx.Module):
            pass

        assert "my_custom_net" in _MODEL_REGISTRY
        assert get_model_cls("my_custom_net") is CustomModelB

    def test_register_name_is_case_insensitive(self):
        @register_model("CamelCaseModel")
        class CustomModelC(eqx.Module):
            pass

        assert get_model_cls("camelcasemodel") is CustomModelC
        assert get_model_cls("CAMELCASEMODEL") is CustomModelC

    def test_register_non_eqx_module_raises(self):
        with pytest.raises(TypeError, match="must be a subclass of eqx.Module"):

            @register_model()
            class NotAModule:
                pass

    def test_register_duplicate_raises(self):
        @register_model()
        class UniqueModel(eqx.Module):
            pass

        with pytest.raises(ValueError, match="already registered"):

            @register_model(name="UniqueModel")
            class AnotherModel(eqx.Module):
                pass

    def test_register_same_name_different_modalities(self):
        @register_model("shared_test_model", modality="vision")
        class SharedVisionModel(eqx.Module):
            pass

        @register_model("shared_test_model", modality="language")
        class SharedLanguageModel(eqx.Module):
            pass

        assert (
            get_model_cls("shared_test_model", modality="vision") is SharedVisionModel
        )
        assert (
            get_model_cls("shared_test_model", modality="language")
            is SharedLanguageModel
        )
        with pytest.raises(ValueError, match="Ambiguous model class"):
            get_model_cls("shared_test_model")


class TestGetModelCls:
    def test_string_resolution_builtin(self):
        from meristax.vision.models import VisionTransformer

        assert get_model_cls("vit") is VisionTransformer

    def test_string_case_insensitive(self):
        from meristax.vision.models import VisionTransformer

        assert get_model_cls("VIT") is VisionTransformer
        assert get_model_cls("Vit") is VisionTransformer

    def test_class_passthrough(self):
        assert get_model_cls(eqx.nn.Linear) is eqx.nn.Linear

    def test_unknown_string_raises(self):
        with pytest.raises(ValueError, match="Unknown model class"):
            get_model_cls("nonexistent_model_xyz")

    def test_error_message_lists_available(self):
        with pytest.raises(ValueError, match="Available"):
            get_model_cls("nonexistent_model_xyz")

    def test_all_builtin_models_registered(self):
        builtins = [
            "vit",
            "mlla",
            "vssd",
            "shvit",
            "fastervit",
            "partialformer",
            "iformer",
            "mobilenetv3",
            "reduceformer",
        ]
        for name in builtins:
            cls = get_model_cls(name)
            assert issubclass(cls, eqx.Module), f"{name} not an eqx.Module subclass"


# save_model / load_weights round-trip


class _TinyModel(eqx.Module):
    """Minimal model for save/load round-trip tests."""

    linear: eqx.nn.Linear
    label: str = eqx.field(static=True)

    def __init__(
        self, in_features: int, out_features: int, *, key, label: str = "default"
    ):
        self.linear = eqx.nn.Linear(in_features, out_features, key=key)
        self.label = label

    def __call__(self, x):
        return jax.vmap(self.linear)(x)


def _drop_versioned_metadata(path):
    """Turn a saved checkpoint directory into a schema-less v2-alpha one."""
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    for key in (
        "format",
        "format_version",
        "weights_sha256",
        "model_class",
        "model_signature",
    ):
        metadata.pop(key)
    metadata_path.write_text(json.dumps(metadata))


class _RoPEModel(eqx.Module):
    linear: eqx.nn.Linear
    rope: eqx.Module


class _StoredFreqs(eqx.Module):
    """``VisionRoPE`` as checkpoints written before Equimo 2.8 store it."""

    freqs: jax.Array


def _rope_model(key):
    return _RoPEModel(
        eqx.nn.Linear(8, 4, key=key), VisionRoPE("period", dim=32, num_heads=2)
    )


def _save_pre_2_8_rope_checkpoint(path, *, freqs_scale=1.0, versioned=True):
    trained = _rope_model(jr.PRNGKey(1))
    stored = eqx.tree_at(
        lambda model: model.rope,
        trained,
        _StoredFreqs(trained.rope.freqs * freqs_scale),
    )
    save_model(path, stored, {"dim": 32}, compression=False)
    if not versioned:
        _drop_versioned_metadata(path)
    return trained


@pytest.mark.filterwarnings("ignore:.*v2-alpha checkpoint:RuntimeWarning")
@pytest.mark.parametrize("versioned", [True, False], ids=["versioned", "schema_less"])
# Backends round transcendental functions differently, by a unit or two.
@pytest.mark.parametrize("freqs_scale", [1.0, 1.0 + 2**-23], ids=["exact", "rounded"])
def test_load_weights_reads_checkpoints_storing_rope_frequencies(
    tmp_path, versioned, freqs_scale
):
    trained = _save_pre_2_8_rope_checkpoint(
        tmp_path / "model", freqs_scale=freqs_scale, versioned=versioned
    )

    loaded = load_weights(_rope_model(KEY), path=tmp_path / "model")

    assert jnp.array_equal(loaded.linear.weight, trained.linear.weight)
    assert jnp.array_equal(loaded.linear.bias, trained.linear.bias)
    assert isinstance(loaded.rope, VisionRoPE)


def test_load_weights_rejects_changed_stored_rope_frequencies(tmp_path):
    _save_pre_2_8_rope_checkpoint(tmp_path / "model", freqs_scale=0.99)

    with pytest.raises(ValueError, match="weight decay"):
        load_weights(_rope_model(KEY), path=tmp_path / "model")


class TestSaveLoadRoundTrip:
    def _make_model(self):
        return _TinyModel(8, 4, key=KEY)

    def _model_config(self):
        return {"in_features": 8, "out_features": 4}

    def _make_legacy_directory(self, path):
        save_model(path, self._make_model(), self._model_config(), compression=False)
        _drop_versioned_metadata(path)
        return path

    def test_save_creates_lz4_file(self, tmp_path):
        model = self._make_model()
        path = tmp_path / "model"
        result = save_model(path, model, self._model_config())

        assert result == tmp_path / "model.tar.lz4"
        assert (tmp_path / "model.tar.lz4").exists()

    def test_save_with_explicit_suffix(self, tmp_path):
        model = self._make_model()
        path = tmp_path / "model.tar.lz4"
        result = save_model(path, model, self._model_config())

        assert result == path
        assert path.exists()

    def test_load_weights_reads_an_archive_with_a_dotted_name(self, tmp_path):
        model = self._make_model()
        path = save_model(tmp_path / "model.v1", model, self._model_config())

        restored = load_weights(model, path=path)

        assert path.name == "model.v1.tar.lz4"
        assert jnp.array_equal(restored.linear.weight, model.linear.weight)

    def test_save_no_compression(self, tmp_path):
        model = self._make_model()
        path = tmp_path / "model_dir"
        result = save_model(path, model, self._model_config(), compression=False)

        assert result == path
        assert (path / "metadata.json").exists()
        assert (path / "weights.eqx").exists()

    def test_repeated_compressed_saves_are_byte_identical(self, tmp_path):
        model = self._make_model()
        first = save_model(tmp_path / "first", model, self._model_config())
        second = save_model(tmp_path / "second", model, self._model_config())

        assert first.read_bytes() == second.read_bytes()

    def test_changed_parameters_change_compressed_checkpoint(self, tmp_path):
        first_model = self._make_model()
        second_model = _TinyModel(8, 4, key=jr.PRNGKey(1))
        first = save_model(tmp_path / "first", first_model, self._model_config())
        second = save_model(tmp_path / "second", second_model, self._model_config())

        assert first.read_bytes() != second.read_bytes()

    def test_changed_metadata_changes_compressed_checkpoint(self, tmp_path):
        model = self._make_model()
        first = save_model(tmp_path / "first", model, self._model_config())
        second = save_model(
            tmp_path / "second",
            model,
            self._model_config() | {"provenance": "second"},
        )

        assert first.read_bytes() != second.read_bytes()

    def test_compressed_checkpoint_has_canonical_wrapper_metadata(self, tmp_path):
        archive = save_model(
            tmp_path / "model",
            self._make_model(),
            self._model_config(),
        )

        assert _read_lz4_tar_info(archive) == [
            ("metadata.json", 0, 0o644, 0, 0, "", "", {}),
            ("weights.eqx", 0, 0o644, 0, 0, "", "", {}),
        ]
        frame = lz4.frame.get_frame_info(archive.read_bytes())
        assert frame["content_checksum"] is True
        assert frame["block_checksum"] is True
        assert frame["content_size"] == 0

    def test_metadata_contains_v2_format_and_integrity(self, tmp_path):
        model = self._make_model()
        path = tmp_path / "model_dir"
        save_model(path, model, self._model_config(), compression=False)

        metadata = json.loads((path / "metadata.json").read_text())
        weights = path / "weights.eqx"
        assert metadata["format"] == "meristax.model.checkpoint"
        assert metadata["format_version"] == 1
        assert (
            metadata["weights_sha256"]
            == hashlib.sha256(weights.read_bytes()).hexdigest()
        )
        assert metadata["model_signature"].startswith("sha256:")

    def test_metadata_contains_model_config(self, tmp_path):
        model = self._make_model()
        path = tmp_path / "model_dir"
        cfg = self._model_config()
        save_model(path, model, cfg, compression=False)
        with open(path / "metadata.json") as f:
            meta = json.load(f)
        assert meta["model_config"] == cfg

    def test_mutable_default_torch_hub_cfg(self, tmp_path):
        """torch_hub_cfg=None must not share a mutable dict across calls."""
        model = self._make_model()
        path1 = tmp_path / "m1"
        path2 = tmp_path / "m2"
        save_model(path1, model, self._model_config(), compression=False)
        save_model(path2, model, self._model_config(), compression=False)
        with open(path1 / "metadata.json") as f:
            meta1 = json.load(f)
        with open(path2 / "metadata.json") as f:
            meta2 = json.load(f)
        assert meta1["torch_hub_cfg"] == {}
        assert meta2["torch_hub_cfg"] == {}

    def test_mutable_default_timm_cfg(self, tmp_path):
        model = self._make_model()
        path = tmp_path / "m_timm"
        save_model(path, model, self._model_config(), compression=False)
        with open(path / "metadata.json") as f:
            meta = json.load(f)
        assert meta["timm"] == []

    def test_load_weights_roundtrip_compressed(self, tmp_path):
        model = self._make_model()
        path = tmp_path / "model"
        save_model(path, model, self._model_config())
        loaded = load_weights(self._make_model(), path=tmp_path / "model.tar.lz4")
        x = jr.normal(KEY, (4, 8))
        assert jnp.allclose(model(x), loaded(x), atol=1e-5)

    def test_load_weights_roundtrip_uncompressed(self, tmp_path):
        model = self._make_model()
        path = tmp_path / "model_dir"
        save_model(path, model, self._model_config(), compression=False)
        loaded = load_weights(self._make_model(), path=path)
        x = jr.normal(KEY, (4, 8))
        assert jnp.allclose(model(x), loaded(x), atol=1e-5)

    @pytest.mark.parametrize("as_path", (str, FsPath), ids=("str", "pathlike"))
    @pytest.mark.parametrize(
        ("compression", "written_name"),
        ((True, "model.tar.lz4"), (False, "model")),
        ids=("archive", "directory"),
    )
    def test_save_load_and_inspect_accept_str_and_pathlike_paths(
        self, tmp_path, as_path, compression, written_name
    ):
        model = self._make_model()

        result = save_model(
            as_path(tmp_path / "model"),
            model,
            self._model_config(),
            compression=compression,
        )
        loaded = load_weights(self._make_model(), path=as_path(result))
        info = inspect_checkpoint(as_path(result), model=self._make_model())

        assert isinstance(result, Path)
        assert result == tmp_path / written_name
        assert jnp.array_equal(loaded.linear.weight, model.linear.weight)
        assert info.verified
        assert info.path == result

    def test_load_weights_expected_sha256_accepts_str_archive_path(self, tmp_path):
        model = self._make_model()
        archive = save_model(tmp_path / "model", model, self._model_config())
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()

        loaded = load_weights(
            self._make_model(), path=str(archive), expected_sha256=digest
        )

        assert jnp.array_equal(loaded.linear.weight, model.linear.weight)

    def test_load_weights_accepts_existing_alpha_metadata(self, tmp_path):
        model = self._make_model()
        path = tmp_path / "model_dir"
        save_model(path, model, self._model_config(), compression=False)
        metadata_path = path / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        for key in (
            "format",
            "format_version",
            "weights_sha256",
            "model_class",
            "model_signature",
        ):
            metadata.pop(key)
        metadata_path.write_text(json.dumps(metadata))

        with pytest.warns(RuntimeWarning, match="v2-alpha checkpoint"):
            loaded = load_weights(self._make_model(), path=path)

        x = jr.normal(KEY, (4, 8))
        assert jnp.allclose(model(x), loaded(x), atol=1e-5)

    def test_load_weights_rejects_incompatible_model_signature(self, tmp_path):
        path = tmp_path / "model_dir"
        save_model(path, self._make_model(), self._model_config(), compression=False)

        with pytest.raises(ValueError, match="model signature mismatch"):
            load_weights(_TinyModel(7, 4, key=KEY), path=path)

    @pytest.mark.parametrize("compression", (False, True))
    def test_inspect_checkpoint_validates_directory_and_archive(
        self,
        tmp_path,
        compression,
    ):
        target = tmp_path / ("model" if compression else "model_dir")
        path = save_model(
            target,
            self._make_model(),
            self._model_config(),
            compression=compression,
        )

        info = inspect_checkpoint(path)

        assert isinstance(info, CheckpointInfo)
        assert info.path == path
        assert info.format == "meristax.model.checkpoint"
        assert info.format_version == 1
        assert (
            info.weights_sha256
            == hashlib.sha256(
                (
                    _read_lz4_tar(path)["weights.eqx"]
                    if compression
                    else (path / "weights.eqx").read_bytes()
                )
            ).hexdigest()
        )
        assert info.model_class == f"{_TinyModel.__module__}.{_TinyModel.__qualname__}"
        assert info.model_signature.startswith("sha256:")
        assert isinstance(info.meristax_version, str)
        assert info.verified is True
        assert info.legacy is False
        with pytest.raises(FrozenInstanceError):
            info.verified = False

    def test_inspect_checkpoint_optionally_validates_model(self, tmp_path):
        path = save_model(
            tmp_path / "model",
            self._make_model(),
            self._model_config(),
        )

        info = inspect_checkpoint(path, model=self._make_model())

        assert info.verified is True
        with pytest.raises(ValueError, match="model signature mismatch"):
            inspect_checkpoint(path, model=_TinyModel(7, 4, key=KEY))

    def test_legacy_equimo_versioned_checkpoint_loads_into_meristax_model(
        self, tmp_path
    ):
        from meristax.vision.layers.convolution import (
            GenericGhostModule,
            GhostBottleneck,
        )

        model = GenericGhostModule(in_channels=8, out_channels=16, key=KEY)
        path = save_model(
            tmp_path / "legacy_equimo_dir",
            model,
            {"in_channels": 8, "out_channels": 16},
            compression=False,
        )
        metadata_path = path / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        assert metadata["format"] == "meristax.model.checkpoint"
        assert metadata["model_class"].startswith("meristax.")
        assert "meristax_version" in metadata

        # Rewrite metadata as a versioned checkpoint produced by Equimo 2.x.
        legacy_class = "equimo." + metadata["model_class"].removeprefix("meristax.")
        metadata["format"] = "equimo.model.checkpoint"
        metadata["model_class"] = legacy_class
        metadata["equimo_version"] = "2.8.1"
        metadata.pop("meristax_version")
        metadata_path.write_text(json.dumps(metadata))

        template = GenericGhostModule(in_channels=8, out_channels=16, key=jr.PRNGKey(1))
        info = inspect_checkpoint(path, model=template)
        assert info.verified is True
        assert info.legacy is False
        assert info.format == "equimo.model.checkpoint"
        assert info.model_class == legacy_class
        assert info.meristax_version == "2.8.1"

        loaded = load_weights(template, path=path)
        for expected_leaf, loaded_leaf in zip(
            jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)),
            jax.tree_util.tree_leaves(eqx.filter(loaded, eqx.is_array)),
            strict=True,
        ):
            assert jnp.array_equal(expected_leaf, loaded_leaf)

        # A different Meristax class must still be rejected.
        wrong_model = GhostBottleneck(
            in_channels=8, mid_channels=16, out_channels=16, key=KEY
        )
        with pytest.raises(ValueError, match="model class mismatch"):
            inspect_checkpoint(path, model=wrong_model)

        # A native meristax checkpoint must not accept an equimo.* model_class.
        metadata["format"] = "meristax.model.checkpoint"
        metadata["meristax_version"] = "3.0.0"
        metadata.pop("equimo_version")
        metadata_path.write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match="model class mismatch"):
            inspect_checkpoint(path, model=template)

    def test_inspect_checkpoint_rejects_corrupted_weights(self, tmp_path):
        path = save_model(
            tmp_path / "model_dir",
            self._make_model(),
            self._model_config(),
            compression=False,
        )
        weights_path = path / "weights.eqx"
        payload = bytearray(weights_path.read_bytes())
        payload[-1] ^= 1
        weights_path.write_bytes(payload)

        with pytest.raises(ValueError, match="checksum mismatch"):
            inspect_checkpoint(path)

    def test_inspect_checkpoint_rejects_invalid_metadata(self, tmp_path):
        path = save_model(
            tmp_path / "model_dir",
            self._make_model(),
            self._model_config(),
            compression=False,
        )
        (path / "metadata.json").write_text("{")

        with pytest.raises(ValueError, match="not valid JSON"):
            inspect_checkpoint(path)

    def test_inspect_checkpoint_validates_modern_metadata_schema(self, tmp_path):
        path = save_model(
            tmp_path / "model_dir",
            self._make_model(),
            self._model_config(),
            compression=False,
        )
        metadata_path = path / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata.pop("model_class")
        metadata_path.write_text(json.dumps(metadata))

        with pytest.raises(ValueError, match="model_class"):
            inspect_checkpoint(path)

    def test_inspect_checkpoint_rejects_unsupported_version(self, tmp_path):
        path = save_model(
            tmp_path / "model_dir",
            self._make_model(),
            self._model_config(),
            compression=False,
        )
        metadata_path = path / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["format_version"] = 999
        metadata_path.write_text(json.dumps(metadata))

        with pytest.raises(ValueError, match="Unsupported checkpoint format_version"):
            inspect_checkpoint(path)

    def test_inspect_checkpoint_enforces_directory_weight_size_limit(
        self,
        tmp_path,
    ):
        path = save_model(
            tmp_path / "model_dir",
            _TinyModel(64, 64, key=KEY),
            {"in_features": 64, "out_features": 64},
            compression=False,
        )
        weights_size = (path / "weights.eqx").stat().st_size

        with pytest.raises(ValueError, match="weights exceed"):
            inspect_checkpoint(
                path,
                limits=replace(CheckpointLimits(), max_member_bytes=weights_size - 1),
            )

    def test_inspect_checkpoint_rejects_duplicate_archive_members(self, tmp_path):
        path = save_model(
            tmp_path / "model",
            self._make_model(),
            self._model_config(),
        )
        members = _read_lz4_tar(path)
        _write_lz4_tar(
            path,
            [
                ("metadata.json", members["metadata.json"]),
                ("metadata.json", members["metadata.json"]),
                ("weights.eqx", members["weights.eqx"]),
            ],
        )

        with pytest.raises(ValueError, match="duplicate member"):
            inspect_checkpoint(path)

    def test_inspect_checkpoint_rejects_missing_archive_members(self, tmp_path):
        path = save_model(
            tmp_path / "model",
            self._make_model(),
            self._model_config(),
        )
        members = _read_lz4_tar(path)
        _write_lz4_tar(path, {"metadata.json": members["metadata.json"]})

        with pytest.raises(ValueError, match="missing required members"):
            inspect_checkpoint(path)

    def test_inspect_checkpoint_rejects_unexpected_archive_members(self, tmp_path):
        path = save_model(
            tmp_path / "model",
            self._make_model(),
            self._model_config(),
        )
        members = _read_lz4_tar(path)
        members["unexpected.txt"] = b"unexpected"
        _write_lz4_tar(path, members)

        with pytest.raises(ValueError, match="unexpected member"):
            inspect_checkpoint(path)

    def test_inspect_checkpoint_fails_closed_for_legacy_checkpoint(self, tmp_path):
        path = self._make_legacy_directory(tmp_path / "legacy")

        with pytest.raises(ValueError, match="allow_legacy=True"):
            inspect_checkpoint(path)

        info = inspect_checkpoint(path, allow_legacy=True)
        assert info.path == path
        assert info.format is None
        assert info.format_version is None
        assert (
            info.weights_sha256
            == hashlib.sha256((path / "weights.eqx").read_bytes()).hexdigest()
        )
        assert info.model_class is None
        assert info.model_signature is None
        assert info.verified is False
        assert info.legacy is True

    def test_inspect_checkpoint_allows_legacy_archive_explicitly(self, tmp_path):
        directory = self._make_legacy_directory(tmp_path / "legacy_dir")
        archive = tmp_path / "legacy.tar.lz4"
        _write_lz4_tar(
            archive,
            {
                "metadata.json": (directory / "metadata.json").read_bytes(),
                "weights.eqx": (directory / "weights.eqx").read_bytes(),
            },
        )

        info = inspect_checkpoint(archive, allow_legacy=True)

        assert info.path == archive
        assert info.verified is False
        assert info.legacy is True

    def test_load_weights_keeps_legacy_archive_compatibility(self, tmp_path):
        directory = self._make_legacy_directory(tmp_path / "legacy_dir")
        archive = tmp_path / "legacy.tar.lz4"
        _write_lz4_tar(
            archive,
            {
                "metadata.json": (directory / "metadata.json").read_bytes(),
                "weights.eqx": (directory / "weights.eqx").read_bytes(),
            },
        )

        with pytest.warns(RuntimeWarning, match="v2-alpha checkpoint"):
            loaded = load_weights(self._make_model(), path=archive)

        x = jr.normal(KEY, (4, 8))
        assert jnp.allclose(self._make_model()(x), loaded(x), atol=1e-5)

    def test_inspect_checkpoint_rejects_partial_versioned_metadata(self, tmp_path):
        path = self._make_legacy_directory(tmp_path / "legacy")
        metadata_path = path / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["weights_sha256"] = hashlib.sha256(
            (path / "weights.eqx").read_bytes()
        ).hexdigest()
        metadata_path.write_text(json.dumps(metadata))

        with pytest.raises(ValueError, match="incomplete versioned metadata"):
            inspect_checkpoint(path, allow_legacy=True)

    def test_load_weights_rejects_corruption_before_deserialization(
        self,
        tmp_path,
        monkeypatch,
    ):
        path = save_model(
            tmp_path / "model_dir",
            self._make_model(),
            self._model_config(),
            compression=False,
        )
        weights_path = path / "weights.eqx"
        payload = bytearray(weights_path.read_bytes())
        payload[-1] ^= 1
        weights_path.write_bytes(payload)
        deserialise = MagicMock()
        monkeypatch.setattr(
            "meristax.serialization.eqx.tree_deserialise_leaves",
            deserialise,
        )

        with pytest.raises(ValueError, match="checksum mismatch"):
            load_weights(self._make_model(), path=path)

        deserialise.assert_not_called()

    def test_load_weights_reuses_checkpoint_inspection(self, tmp_path, monkeypatch):
        path = save_model(
            tmp_path / "model_dir",
            self._make_model(),
            self._model_config(),
            compression=False,
        )
        from meristax import serialization

        inspect = MagicMock(wraps=serialization._inspect_checkpoint)
        monkeypatch.setattr(serialization, "_inspect_checkpoint", inspect)

        load_weights(self._make_model(), path=path)

        inspect.assert_called_once()
        assert inspect.call_args.args == (path,)
        assert inspect.call_args.kwargs["allow_legacy"] is True
        assert isinstance(inspect.call_args.kwargs["model"], _TinyModel)

    def test_inspection_revalidates_archive_content_when_stat_is_unchanged(
        self,
        tmp_path,
    ):
        path = save_model(
            tmp_path / "model",
            _TinyModel(128, 128, key=KEY),
            {"in_features": 128, "out_features": 128},
        )
        inspect_checkpoint(path)
        original_stat = path.stat()
        payload = bytearray(path.read_bytes())
        payload[len(payload) // 2] ^= 1
        path.write_bytes(payload)
        os.utime(
            path,
            ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
        )

        assert path.stat().st_size == original_stat.st_size
        assert path.stat().st_mtime_ns == original_stat.st_mtime_ns
        with pytest.raises(ValueError, match="Invalid checkpoint archive"):
            inspect_checkpoint(path)

    def test_inspect_local_checkpoint_never_downloads(
        self,
        tmp_path,
        monkeypatch,
    ):
        path = save_model(
            tmp_path / "model_dir",
            self._make_model(),
            self._model_config(),
            compression=False,
        )
        download = MagicMock(side_effect=AssertionError("unexpected download"))
        monkeypatch.setattr("meristax.serialization._download", download)

        inspect_checkpoint(path)

        download.assert_not_called()

    def test_failed_compressed_save_preserves_existing_archive(
        self, tmp_path, monkeypatch
    ):
        path = tmp_path / "model.tar.lz4"
        path.write_bytes(b"existing archive")

        def fail_serialization(*args, **kwargs):
            raise RuntimeError("serialization failed")

        monkeypatch.setattr(
            "meristax.serialization.eqx.tree_serialise_leaves", fail_serialization
        )
        with pytest.raises(RuntimeError, match="serialization failed"):
            save_model(path, self._make_model(), self._model_config())

        assert path.read_bytes() == b"existing archive"

    def test_load_weights_requires_identifier_or_path(self):
        with pytest.raises(ValueError, match="Both.*None"):
            load_weights(self._make_model())

    def test_load_weights_exclusive_identifier_path(self, tmp_path):
        with pytest.raises(ValueError, match="Both.*defined"):
            load_weights(self._make_model(), identifier="some_id", path=tmp_path / "x")

    def test_load_weights_compressed_cached_decompression(self, tmp_path):
        """Loading a compressed model twice must reuse the cached decompression dir."""
        model = self._make_model()
        path = tmp_path / "model"
        save_model(path, model, self._model_config())
        archive = tmp_path / "model.tar.lz4"
        load_weights(self._make_model(), path=archive)
        decompressed = archive.with_name(f"{archive.name}.extracted")
        assert decompressed.exists()
        # Second load must not fail
        load_weights(self._make_model(), path=archive)

    @pytest.mark.filterwarnings("ignore:os.fork\\(\\) was called.*:RuntimeWarning")
    @pytest.mark.filterwarnings(
        "ignore:This process .* is multi-threaded.*:DeprecationWarning"
    )
    def test_decompress_archive_concurrent_processes_extract_once(
        self, tmp_path, monkeypatch
    ):
        """Concurrent archive decompression must not race on the target directory."""
        if "fork" not in multiprocessing.get_all_start_methods():
            pytest.skip("requires multiprocessing fork start method")

        model = self._make_model()
        path = tmp_path / "model"
        save_model(path, model, self._model_config())
        archive = tmp_path / "model.tar.lz4"
        decompressed = archive.with_name(f"{archive.name}.extracted")

        ctx = multiprocessing.get_context("fork")
        start_barrier = ctx.Barrier(2)
        result_queue = ctx.Queue()
        extraction_queue = ctx.Queue()
        from meristax import serialization

        original_extract = serialization._extract_model_archive

        def slow_extract(*args, **kwargs):
            extraction_queue.put("extract")
            time.sleep(0.2)
            return original_extract(*args, **kwargs)

        monkeypatch.setattr(
            "meristax.serialization._extract_model_archive", slow_extract
        )

        processes = [
            ctx.Process(
                target=_decompress_archive_worker,
                args=(str(archive), start_barrier, result_queue),
            )
            for _ in range(2)
        ]
        for process in processes:
            process.start()

        results = []
        for _ in processes:
            try:
                results.append(result_queue.get(timeout=20))
            except queue.Empty:
                results.append(("error", "worker timed out"))

        for process in processes:
            process.join(timeout=10)
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()

        errors = [message for status, message in results if status == "error"]
        assert errors == []
        assert {path for status, path in results if status == "ok"} == {
            str(decompressed)
        }
        assert all(process.exitcode == 0 for process in processes)

        extraction_events = []
        while True:
            try:
                extraction_events.append(extraction_queue.get_nowait())
            except queue.Empty:
                break

        assert extraction_events == ["extract"]
        assert decompressed.exists()
        assert (decompressed / ".complete").exists()
        assert list(tmp_path.glob(".tmp_extract_*")) == []

    def test_decompression_does_not_replace_natural_sibling(self, tmp_path):
        archive = tmp_path / "model.tar.lz4"
        save_model(archive, self._make_model(), self._model_config())
        natural_sibling = tmp_path / "model"
        natural_sibling.mkdir()
        marker = natural_sibling / "owned-by-caller"
        marker.write_text("keep")

        extracted = _decompress_archive(archive)

        assert extracted == tmp_path / "model.tar.lz4.extracted"
        assert marker.read_text() == "keep"

    def test_alpha_extraction_cache_is_not_trusted(self, tmp_path):
        # Its sentinel records no digest, so it could hold any archive's members.
        archive = tmp_path / "model.tar.lz4"
        save_model(archive, self._make_model(), self._model_config())
        legacy_cache = tmp_path / "model"
        legacy_cache.mkdir()
        for name, payload in _read_lz4_tar(archive).items():
            (legacy_cache / name).write_bytes(payload)
        (legacy_cache / ".complete").touch()

        extracted = _decompress_archive(archive)

        assert extracted == tmp_path / "model.tar.lz4.extracted"
        assert (extracted / "weights.eqx").read_bytes() == (
            legacy_cache / "weights.eqx"
        ).read_bytes()


# download (no network calls)


def _archive_response(*chunks, headers=None, history=()):
    response = MagicMock()
    response.iter_content.return_value = list(chunks)
    response.headers = {} if headers is None else headers
    response.history = list(history)
    response.__enter__ = lambda response: response
    response.__exit__ = MagicMock(return_value=False)
    response.raise_for_status = MagicMock()
    return response


def _sha256(content):
    return hashlib.sha256(content).hexdigest()


def _default_cache_path(identifier):
    # Archives from the default repository stay where earlier releases put them.
    model = identifier.split("_")[0]
    return Path(f"~/.cache/meristax/{model}/{identifier}.tar.lz4").expanduser()


def _seed_cache(identifier, content, recorded=None):
    path = _default_cache_path(identifier)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    if recorded is not None:
        path.with_name(f"{path.name}.sha256").write_text(f"{recorded}\n")
    return path


class TestDownload:
    @pytest.fixture(autouse=True)
    def _isolated_home(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))

    def test_invalid_identifier_raises(self):
        from meristax.serialization import download

        with pytest.raises(ValueError, match="Unsafe model identifier"):
            download("../../malicious", repository="http://example.com")

    def test_identifier_with_slash_raises(self):
        from meristax.serialization import download

        with pytest.raises(ValueError):
            download("model/subdir", repository="http://example.com")

    def test_cached_file_returned_without_request(self):
        """If the archive already exists on disk, no HTTP request should be made."""
        from meristax.serialization import download

        identifier = "vit_test_cache"
        cache_path = _seed_cache(identifier, b"")

        with patch("meristax.serialization.requests.get") as mock_get:
            result = download(
                identifier,
                repository=DEFAULT_REPOSITORY_URL,
                expected_sha256=_sha256(b""),
            )
            mock_get.assert_not_called()
        assert result == cache_path

    def test_download_makes_get_request(self):
        """When archive is absent, a streaming GET must be issued."""
        from meristax.serialization import download

        response = _archive_response(
            b"fake data", headers={"X-Linked-Etag": f'"{_sha256(b"fake data")}"'}
        )
        with patch(
            "meristax.serialization.requests.get", return_value=response
        ) as mock_get:
            download("vit_test_dl_xyz", repository="http://example.com")
            mock_get.assert_called_once()
            call_kwargs = mock_get.call_args
            assert call_kwargs.kwargs.get("stream") is True
            assert call_kwargs.kwargs.get("timeout") is not None
            assert call_kwargs.kwargs.get("verify") is True

    def test_cached_file_checksum_is_verified(self):
        from meristax.serialization import download

        identifier = "vit_test_checksum"
        _seed_cache(identifier, b"corrupted", recorded=_sha256(b"expected"))

        with patch("meristax.serialization.requests.get") as mock_get:
            with pytest.raises(ValueError, match="checksum mismatch.*Delete the file"):
                download(identifier, repository=DEFAULT_REPOSITORY_URL)
            mock_get.assert_not_called()

    def test_read_only_legacy_cache_remains_loadable(self, monkeypatch):
        from meristax.serialization import download

        identifier = "vit_test_read_only_cache"
        cache_path = _seed_cache(identifier, b"existing")

        def fail_checksum_write(*args, **kwargs):
            raise PermissionError("read-only cache")

        monkeypatch.setattr("meristax._io.write_sha256_record", fail_checksum_write)
        with patch("meristax.serialization.requests.get") as mock_get:
            with pytest.warns(RuntimeWarning, match="read-only cache"):
                result = download(
                    identifier,
                    repository=DEFAULT_REPOSITORY_URL,
                    expected_sha256=_sha256(b"existing"),
                )
            mock_get.assert_not_called()
        assert result == cache_path

    def test_unchanged_verified_cache_does_not_rehash(self, monkeypatch):
        from meristax._io import write_sha256_record
        from meristax.serialization import download

        identifier = "vit_test_verified_cache"
        cache_path = _seed_cache(identifier, b"verified")
        write_sha256_record(cache_path, _sha256(b"verified"))

        def fail_hash(*args, **kwargs):
            raise AssertionError("unchanged cache should not be rehashed")

        monkeypatch.setattr("meristax._io.sha256_file", fail_hash)
        with patch("meristax.serialization.requests.get") as mock_get:
            result = download(identifier, repository=DEFAULT_REPOSITORY_URL)
            mock_get.assert_not_called()
        assert result == cache_path

    def test_cache_verified_with_a_digest_is_trusted_without_one_later(self):
        from meristax.serialization import download

        identifier = "vit_test_recorded_cache"
        cache_path = _seed_cache(identifier, b"cached by an earlier release")

        with patch("meristax.serialization.requests.get") as mock_get:
            download(
                identifier,
                repository=DEFAULT_REPOSITORY_URL,
                expected_sha256=_sha256(b"cached by an earlier release"),
            )
            assert download(identifier, repository=DEFAULT_REPOSITORY_URL) == cache_path
            mock_get.assert_not_called()

    @pytest.mark.parametrize("pinned", [True, False])
    def test_cached_archive_with_another_trusted_digest_is_downloaded_again(
        self, pinned, monkeypatch
    ):
        from meristax.serialization import download

        identifier = "vit_test_repinned"
        cache_path = _seed_cache(identifier, b"old archive", recorded=_sha256(b"old"))
        kwargs = {}
        if pinned:
            monkeypatch.setattr(
                "meristax.serialization.PRETRAINED_ARCHIVE_SHA256",
                {identifier: _sha256(b"new archive")},
            )
        else:
            kwargs["expected_sha256"] = _sha256(b"new archive")

        with patch(
            "meristax.serialization.requests.get",
            return_value=_archive_response(b"new archive"),
        ) as mock_get:
            result = download(identifier, repository=DEFAULT_REPOSITORY_URL, **kwargs)
            mock_get.assert_called_once()
            assert download(identifier, repository=DEFAULT_REPOSITORY_URL) == result
            mock_get.assert_called_once()
        assert result == cache_path
        assert cache_path.read_bytes() == b"new archive"

    def test_other_repositories_do_not_share_the_default_cache(self):
        from meristax.serialization import download

        identifier = "vit_test_shared_name"
        default_path = _seed_cache(
            identifier, b"default archive", recorded=_sha256(b"default archive")
        )
        response = _archive_response(
            b"other archive", headers={"ETag": f'"{_sha256(b"other archive")}"'}
        )

        with patch(
            "meristax.serialization.requests.get", return_value=response
        ) as mock_get:
            other_path = download(identifier, repository="http://example.com")
            mock_get.assert_called_once()
            assert download(identifier, repository="http://example.com/") == other_path
            mock_get.assert_called_once()
        assert other_path != default_path
        assert other_path.read_bytes() == b"other archive"
        assert default_path.read_bytes() == b"default archive"

    def test_archive_is_committed_after_its_checksum_record(self, monkeypatch):
        import meristax._io
        from meristax.serialization import download

        identifier = "vit_test_record_first"
        cache_path = _default_cache_path(identifier)
        record_path = cache_path.with_name(f"{cache_path.name}.sha256")
        replace = os.replace
        records_at_commit = []

        def checked_replace(source, destination):
            if Path(destination) == cache_path:
                records_at_commit.append(record_path.exists())
            replace(source, destination)

        monkeypatch.setattr(meristax._io.os, "replace", checked_replace)
        response = _archive_response(
            b"archive", headers={"ETag": f'"{_sha256(b"archive")}"'}
        )
        with patch("meristax.serialization.requests.get", return_value=response):
            download(identifier, repository=DEFAULT_REPOSITORY_URL)
        assert records_at_commit == [True]

    def test_interrupted_download_over_a_stale_archive_recovers(self, monkeypatch):
        import meristax._io
        from meristax.serialization import download

        identifier = "vit_test_interrupted"
        cache_path = _seed_cache(
            identifier, b"old archive", recorded=_sha256(b"old archive")
        )
        replace = os.replace

        def interrupted_replace(source, destination):
            if Path(destination) == cache_path:
                raise KeyboardInterrupt
            replace(source, destination)

        response = _archive_response(
            b"new archive", headers={"ETag": f'"{_sha256(b"new archive")}"'}
        )
        with patch("meristax.serialization.requests.get", return_value=response):
            monkeypatch.setattr(meristax._io.os, "replace", interrupted_replace)
            with pytest.raises(KeyboardInterrupt):
                download(
                    identifier,
                    repository=DEFAULT_REPOSITORY_URL,
                    expected_sha256=_sha256(b"new archive"),
                )
            monkeypatch.setattr(meristax._io.os, "replace", replace)
            assert download(identifier, repository=DEFAULT_REPOSITORY_URL) == (
                cache_path
            )
        assert cache_path.read_bytes() == b"new archive"

    def test_download_rejects_expected_checksum_mismatch(self):
        from meristax.serialization import download

        identifier = "vit_test_expected_checksum"
        with patch(
            "meristax.serialization.requests.get",
            return_value=_archive_response(b"downloaded"),
        ):
            with pytest.raises(ValueError, match="checksum mismatch"):
                download(
                    identifier,
                    repository=DEFAULT_REPOSITORY_URL,
                    expected_sha256="0" * 64,
                )
        assert not _default_cache_path(identifier).exists()

    def test_rejected_download_keeps_the_cached_archive(self):
        from meristax.serialization import download

        identifier = "vit_test_kept_cache"
        cache_path = _seed_cache(identifier, b"cached", recorded=_sha256(b"cached"))
        with patch(
            "meristax.serialization.requests.get",
            return_value=_archive_response(b"downloaded"),
        ) as mock_get:
            with pytest.raises(ValueError, match="checksum mismatch"):
                download(
                    identifier,
                    repository=DEFAULT_REPOSITORY_URL,
                    expected_sha256="0" * 64,
                )
            assert download(identifier, repository=DEFAULT_REPOSITORY_URL) == (
                cache_path
            )
            mock_get.assert_called_once()
        assert cache_path.read_bytes() == b"cached"

    def test_download_without_a_trusted_digest_is_rejected(self):
        from meristax.serialization import download

        identifier = "vit_test_untrusted"
        response = _archive_response(b"downloaded", headers={"ETag": '"not-a-sha256"'})
        with patch("meristax.serialization.requests.get", return_value=response):
            with pytest.raises(ValueError, match="expected_sha256"):
                download(identifier, repository=DEFAULT_REPOSITORY_URL)
        response.iter_content.assert_not_called()
        assert not _default_cache_path(identifier).exists()

    def test_download_reads_the_digest_from_the_redirect(self):
        from meristax.serialization import download

        identifier = "vit_test_redirect_digest"
        redirect = MagicMock()
        redirect.headers = {"X-Linked-Etag": f'"{_sha256(b"archive")}"'}
        # A CDN's own ETag can be another 64-digit hash, not the file's SHA-256.
        response = _archive_response(
            b"archive", headers={"ETag": f'"{"b" * 64}"'}, history=[redirect]
        )

        with patch("meristax.serialization.requests.get", return_value=response):
            path = download(identifier, repository=DEFAULT_REPOSITORY_URL)
        assert path == _default_cache_path(identifier)
        assert path.read_bytes() == b"archive"

    def test_cached_archive_without_a_trusted_digest_is_rejected(self):
        from meristax.serialization import download

        identifier = "vit_test_untrusted_cache"
        cache_path = _seed_cache(identifier, b"unknown origin")

        with patch("meristax.serialization.requests.get") as mock_get:
            with pytest.raises(ValueError, match="expected_sha256"):
                download(identifier, repository=DEFAULT_REPOSITORY_URL)
            mock_get.assert_not_called()
        assert not cache_path.with_name(f"{cache_path.name}.sha256").exists()

    def test_download_enforces_size_limit(self, monkeypatch):
        from meristax import serialization

        identifier = "vit_test_size_limit"
        response = _archive_response(
            b"too", b"large", headers={"X-Linked-Etag": f"sha256:{'0' * 64}"}
        )
        monkeypatch.setattr(serialization, "_MAX_DOWNLOAD_BYTES", 4)

        with patch("meristax.serialization.requests.get", return_value=response):
            with pytest.raises(ValueError, match="size limit"):
                serialization.download(identifier, repository=DEFAULT_REPOSITORY_URL)
        assert not _default_cache_path(identifier).exists()

    def test_default_repository_uses_embedded_archive_digest(self):
        from meristax.serialization import download

        with patch(
            "meristax.serialization.requests.get",
            return_value=_archive_response(b"not the pinned archive"),
        ):
            with pytest.raises(ValueError, match="checksum mismatch"):
                download("dinov2_vits14_reg", repository=DEFAULT_REPOSITORY_URL)


# load_image


class TestLoadImage:
    @pytest.fixture
    def sample_image_path(self, tmp_path):
        try:
            from PIL import Image as PILImage
        except ImportError:
            pytest.skip("Pillow not installed")
        img = PILImage.new("RGB", (64, 48), color=(128, 64, 32))
        path = tmp_path / "test.png"
        img.save(str(path))
        return str(path)

    @pytest.fixture
    def grayscale_image_path(self, tmp_path):
        try:
            from PIL import Image as PILImage
        except ImportError:
            pytest.skip("Pillow not installed")
        img = PILImage.new("L", (32, 32), color=128)
        path = tmp_path / "gray.png"
        img.save(str(path))
        return str(path)

    def test_output_shape_chw(self, sample_image_path):
        from meristax.vision.io import load_image

        out = load_image(sample_image_path)
        assert out.ndim == 3
        assert out.shape[0] == 3  # channels first

    def test_output_dtype_float32(self, sample_image_path):
        from meristax.vision.io import load_image

        out = load_image(sample_image_path)
        assert out.dtype == jnp.float32

    def test_output_range_0_1(self, sample_image_path):
        from meristax.vision.io import load_image

        out = load_image(sample_image_path)
        assert float(jnp.min(out)) >= 0.0
        assert float(jnp.max(out)) <= 1.0

    def test_grayscale_converted_to_rgb(self, grayscale_image_path):
        from meristax.vision.io import load_image

        out = load_image(grayscale_image_path)
        assert out.shape[0] == 3

    def test_resize(self, sample_image_path):
        from meristax.vision.io import load_image

        out = load_image(sample_image_path, size=32)
        assert out.shape == (3, 32, 32)

    def test_normalization_applied(self, sample_image_path):
        from meristax.vision.io import load_image

        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        out_norm = load_image(sample_image_path, mean=mean, std=std)
        out_raw = load_image(sample_image_path)
        assert not jnp.allclose(out_norm, out_raw)

    def test_normalization_formula(self, sample_image_path):
        from meristax.vision.io import load_image

        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]
        out_norm = load_image(sample_image_path, mean=mean, std=std)
        out_raw = load_image(sample_image_path)
        expected = (out_raw - 0.5) / 0.5
        assert jnp.allclose(out_norm, expected, atol=1e-5)

    def test_center_crop(self, sample_image_path):
        from meristax.vision.io import load_image

        out = load_image(sample_image_path, center_crop=True)
        _, h, w = out.shape
        assert h == w

    def test_center_crop_then_resize(self, sample_image_path):
        from meristax.vision.io import load_image

        out = load_image(sample_image_path, center_crop=True, size=32)
        assert out.shape == (3, 32, 32)

    @pytest.mark.parametrize(
        "stats",
        ({"mean": [0.5, 0.5, 0.5]}, {"std": [0.2, 0.2, 0.2]}),
        ids=("mean", "std"),
    )
    def test_normalization_requires_mean_and_std_together(self, stats):
        from meristax.vision.io import load_image

        with pytest.raises(ValueError, match="mean and std"):
            load_image("unused.png", **stats)


def test_optional_extras_smoke(tmp_path):
    pil_image = require_extra("PIL.Image", "extras")
    matplotlib = require_extra("matplotlib", "extras")
    require_extra("sklearn", "extras")

    from meristax.utils import PCAVisualizer, plot_image_and_feature_map
    from meristax.vision.io import load_image

    matplotlib.use("Agg")
    image_path = tmp_path / "image.png"
    pil_image.new("RGB", (4, 3), color=(128, 64, 32)).save(image_path)

    image = load_image(str(image_path))
    assert image.shape == (3, 3, 4)
    assert np.allclose(np.asarray(image[:, 0, 0]), np.array([128, 64, 32]) / 255.0)

    features = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    projected = PCAVisualizer(features, n_samples=8, n_components=2)(features)
    assert projected.shape == (4, 2)
    assert np.isfinite(projected).all()

    plot_path = tmp_path / "feature-map.png"
    plot_image_and_feature_map(
        np.asarray(image).transpose(1, 2, 0), projected, plot_path
    )
    assert plot_path.stat().st_size > 0
