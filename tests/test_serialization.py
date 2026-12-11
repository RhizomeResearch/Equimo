"""Checkpoint format, loading options, and Hub sources of ``meristax.serialization``."""

import hashlib
import json
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

import meristax
from meristax import _hub
from meristax.registry import register_model
from meristax.serialization import (
    CheckpointInfo,
    from_pretrained,
    inspect_checkpoint,
    load_weights,
    push_to_hub,
    save_model,
)
from support.hub import REVISION, install_fake_hub, use_manifest
from support.pathlike import FsPath

KEY = jr.PRNGKey(0)


@register_model("serialization_test_classifier", modality="test")
class Classifier(eqx.Module):
    """A registered model with a backbone, an integer buffer, a dropout and a head."""

    backbone: eqx.nn.Linear
    dropout: eqx.nn.Dropout
    positions: jax.Array
    head: eqx.nn.Linear

    def __init__(self, features: int = 4, num_classes: int = 3, *, key):
        backbone_key, head_key = jr.split(key)
        self.backbone = eqx.nn.Linear(features, features, key=backbone_key)
        self.dropout = eqx.nn.Dropout(0.1)
        self.positions = jnp.arange(features, dtype=jnp.int32)
        self.head = eqx.nn.Linear(features, num_classes, key=head_key)


def _config(features=4, num_classes=3):
    return {"features": features, "num_classes": num_classes}


def _arrays(model):
    return jax.tree.leaves(eqx.filter(model, eqx.is_array))


def _assert_same_arrays(actual, expected):
    for got, want in zip(_arrays(actual), _arrays(expected), strict=True):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)


@pytest.fixture
def classifier():
    return Classifier(key=KEY)


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    return install_fake_hub(tmp_path, monkeypatch)


class TestFormat:
    def test_save_writes_config_and_path_named_tensors(self, tmp_path, classifier):
        path = save_model(
            tmp_path / "model",
            classifier,
            _config(),
            variant="toy",
            provenance={"source": "test"},
            input_spec={"features": 4},
        )

        config = json.loads((path / "config.json").read_text())
        assert sorted(p.name for p in path.iterdir()) == [
            "config.json",
            "model.safetensors",
        ]
        versions = ("meristax_version", "jax_version", "equinox_version")
        assert {k: v for k, v in config.items() if k not in versions} == {
            "format": "meristax.checkpoint",
            "format_version": 1,
            "architecture": "serialization_test_classifier",
            "modality": "test",
            "variant": "toy",
            "has_state": False,
            "model_config": _config(),
            "input_spec": {"features": 4},
            "provenance": {"source": "test"},
        }
        assert config["meristax_version"] == meristax.__version__
        with safe_open(path / "model.safetensors", framework="np") as handle:
            assert sorted(handle.keys()) == [
                "backbone.bias",
                "backbone.weight",
                "head.bias",
                "head.weight",
                "positions",
            ]
            metadata = handle.metadata()
        assert metadata["architecture"] == "serialization_test_classifier"
        assert (
            metadata["config_sha256"]
            == hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
        )
        assert metadata["model_signature"].startswith("sha256:")

    def test_repeated_saves_are_byte_identical(self, tmp_path, classifier):
        first = save_model(tmp_path / "first", classifier, _config())
        second = save_model(tmp_path / "second", classifier, _config())
        other = save_model(tmp_path / "other", Classifier(key=jr.PRNGKey(1)), _config())

        weights = [
            (p / "model.safetensors").read_bytes() for p in (first, second, other)
        ]
        assert weights[0] == weights[1] != weights[2]
        assert (first / "config.json").read_bytes() == (
            second / "config.json"
        ).read_bytes()

    def test_model_signature_hashes_sorted_names_and_shapes_only(
        self, tmp_path, classifier
    ):
        shapes = [
            ["backbone.bias", [4]],
            ["backbone.weight", [4, 4]],
            ["head.bias", [3]],
            ["head.weight", [3, 4]],
            ["positions", [4]],
        ]
        payload = json.dumps(shapes, separators=(",", ":")).encode()
        expected = f"sha256:{hashlib.sha256(payload).hexdigest()}"
        half = eqx.tree_at(
            lambda m: m.head.weight,
            classifier,
            classifier.head.weight.astype(jnp.bfloat16),
        )

        for name, model in (("float32", classifier), ("bfloat16", half)):
            info = inspect_checkpoint(save_model(tmp_path / name, model, _config()))
            assert info.model_signature == expected

    def test_non_array_leaves_are_configuration_and_not_stored(
        self, tmp_path, classifier
    ):
        path = save_model(tmp_path / "model", classifier, _config())
        template = eqx.tree_at(
            lambda m: m.dropout.p, Classifier(key=jr.PRNGKey(1)), 0.5
        )

        loaded = load_weights(template, path=path)

        assert loaded.dropout.p == 0.5
        _assert_same_arrays(loaded, classifier)

    def test_reference_safetensors_reads_saved_tensors(self, tmp_path, classifier):
        half = eqx.tree_at(
            lambda m: m.head.weight,
            classifier,
            classifier.head.weight.astype(jnp.bfloat16),
        )
        path = save_model(tmp_path / "model", half, _config())

        with safe_open(path / "model.safetensors", framework="flax") as handle:
            np.testing.assert_array_equal(
                handle.get_tensor("head.weight"), half.head.weight
            )
            assert handle.get_tensor("head.weight").dtype == jnp.bfloat16
            np.testing.assert_array_equal(
                handle.get_tensor("positions"), classifier.positions
            )

    def test_files_written_by_reference_safetensors_load(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier, _config())
        with safe_open(path / "model.safetensors", framework="np") as handle:
            metadata = handle.metadata()
            tensors = {name: handle.get_tensor(name) for name in handle.keys()}  # noqa: SIM118
        save_file(tensors, path / "model.safetensors", metadata=metadata)

        _assert_same_arrays(
            load_weights(Classifier(key=jr.PRNGKey(1)), path=path), classifier
        )

    def test_saving_again_replaces_the_checkpoint(self, tmp_path, classifier):
        path = tmp_path / "model"
        save_model(path, classifier, _config(), max_shard_bytes=16)
        save_model(path, classifier, _config())

        assert not (path / "model.safetensors.index.json").exists()
        assert (path / "model.safetensors").is_file()

    @pytest.mark.parametrize("existing", ("project", "checkpoint with a card"))
    def test_saving_never_deletes_other_files(self, tmp_path, classifier, existing):
        path = tmp_path / "model"
        if existing == "project":
            (path / "data").mkdir(parents=True)
            (path / "train.py").write_text("print('train')")
        else:
            save_model(path, classifier, _config())
            (path / "README.md").write_text("card")
        before = sorted(p.relative_to(path) for p in path.rglob("*"))

        with pytest.raises(ValueError, match="not part of a Meristax checkpoint"):
            save_model(path, classifier, _config())
        assert sorted(p.relative_to(path) for p in path.rglob("*")) == before

    def test_saving_over_a_file_is_refused(self, tmp_path, classifier):
        (tmp_path / "model").write_text("notes")

        with pytest.raises(ValueError, match="is not a directory"):
            save_model(tmp_path / "model", classifier, _config())
        assert (tmp_path / "model").read_text() == "notes"

    def test_saving_into_an_empty_directory(self, tmp_path, classifier):
        (tmp_path / "model").mkdir()

        save_model(tmp_path / "model", classifier, _config())

        _assert_same_arrays(
            load_weights(classifier, path=tmp_path / "model"), classifier
        )

    @pytest.mark.parametrize("as_path", (str, FsPath), ids=("str", "pathlike"))
    def test_save_load_and_inspect_accept_str_and_pathlike_paths(
        self, tmp_path, classifier, as_path
    ):
        result = save_model(as_path(tmp_path / "model"), classifier, _config())
        loaded = load_weights(Classifier(key=jr.PRNGKey(1)), path=as_path(result))
        info = inspect_checkpoint(as_path(result), model=classifier)

        assert result == tmp_path / "model"
        _assert_same_arrays(loaded, classifier)
        assert info.path == result

    def test_sharded_save_round_trips_and_indexes_every_tensor(
        self, tmp_path, classifier
    ):
        path = save_model(tmp_path / "model", classifier, _config(), max_shard_bytes=40)

        index = json.loads((path / "model.safetensors.index.json").read_text())
        shards = sorted(p.name for p in path.glob("model-*.safetensors"))
        assert len(shards) > 1 and not (path / "model.safetensors").exists()
        assert shards == [
            f"model-{i:05d}-of-{len(shards):05d}.safetensors"
            for i in range(1, len(shards) + 1)
        ]
        assert set(index["weight_map"].values()) == set(shards)
        assert index["metadata"]["total_size"] == sum(
            a.nbytes for a in _arrays(classifier)
        )
        for number, shard in enumerate(shards, start=1):
            with safe_open(path / shard, framework="np") as handle:
                assert handle.metadata()["shard_index"] == str(number)
                assert handle.metadata()["shard_count"] == str(len(shards))
                assert {k for k, v in index["weight_map"].items() if v == shard} == set(
                    handle.keys()
                )
        _assert_same_arrays(
            load_weights(Classifier(key=jr.PRNGKey(1)), path=path), classifier
        )

    def test_saved_dtypes_are_preserved(self, tmp_path, classifier):
        half = jax.tree.map(
            lambda leaf: (
                leaf.astype(jnp.bfloat16) if eqx.is_inexact_array(leaf) else leaf
            ),
            classifier,
        )
        path = save_model(tmp_path / "model", half, _config())

        loaded = load_weights(Classifier(key=jr.PRNGKey(1)), path=path)

        assert loaded.head.weight.dtype == jnp.bfloat16
        assert loaded.positions.dtype == jnp.int32
        _assert_same_arrays(loaded, half)

    def test_empty_and_scalar_tensors_round_trip(self, tmp_path):
        model = {
            "empty": jnp.zeros((0, 3)),
            "scalar": jnp.asarray(2.5, jnp.bfloat16),
            "flag": jnp.asarray([True, False]),
        }
        path = save_model(tmp_path / "model", model, {})

        loaded = load_weights(jax.tree.map(jnp.zeros_like, model), path=path)

        _assert_same_arrays(loaded, model)

    def test_non_array_leaves_come_from_the_template(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier, _config())

        loaded = load_weights(classifier, path=path, inference_mode=False)

        assert loaded.dropout.p == 0.1
        assert loaded.dropout.inference is False
        assert load_weights(classifier, path=path).dropout.inference is True

    def test_inspect_reports_the_checkpoint_without_loading(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier, _config(), variant="toy")

        info = inspect_checkpoint(
            path, model=classifier, expected_model_config=_config()
        )

        assert isinstance(info, CheckpointInfo)
        assert (info.architecture, info.modality, info.variant) == (
            "serialization_test_classifier",
            "test",
            "toy",
        )
        assert info.weight_files == ("model.safetensors",)
        assert info.total_weight_bytes == (path / "model.safetensors").stat().st_size
        assert not info.has_state
        with pytest.raises(FrozenInstanceError):
            info.variant = "other"

    @pytest.mark.parametrize(
        ("model_config", "message"),
        [
            ({"activation": jax.nn.gelu}, "only JSON values"),
            ({"scale": float("nan")}, "only JSON values"),
        ],
    )
    def test_save_rejects_non_json_metadata(
        self, tmp_path, classifier, model_config, message
    ):
        with pytest.raises(ValueError, match=message):
            save_model(tmp_path / "model", classifier, model_config)
        assert not (tmp_path / "model").exists()

    def test_save_rejects_complex_leaves(self, tmp_path):
        model = eqx.nn.Linear(2, 2, key=KEY)
        model = eqx.tree_at(
            lambda m: m.weight, model, model.weight.astype(jnp.complex64)
        )

        with pytest.raises(TypeError, match="safetensors cannot store"):
            save_model(tmp_path / "model", model, {})

    def test_save_rejects_aliased_arrays(self, tmp_path):
        model = eqx.nn.Linear(2, 2, key=KEY)
        shared = jnp.zeros((2,))
        model = eqx.tree_at(
            lambda m: (m.weight, m.bias),
            model,
            (shared.reshape(1, 2).repeat(2, 0), shared),
        )
        aliased = eqx.tree_at(lambda m: m.weight, model, model.bias)

        with pytest.raises(ValueError, match="are the same array"):
            save_model(tmp_path / "model", aliased, {})

    def test_save_rejects_abstract_templates(self, tmp_path):
        template = eqx.filter_eval_shape(eqx.nn.Linear, 3, 4, key=KEY)

        with pytest.raises(ValueError, match="'weight' has a shape but no values"):
            save_model(tmp_path / "model", template, {})

    def test_save_rejects_non_positive_shard_size(self, tmp_path, classifier):
        with pytest.raises(ValueError, match="max_shard_bytes"):
            save_model(tmp_path / "model", classifier, _config(), max_shard_bytes=0)


class TestLoading:
    def test_abstract_template_loads_without_initializing(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier, _config())
        template = eqx.filter_eval_shape(Classifier, key=KEY)
        assert isinstance(template.head.weight, jax.ShapeDtypeStruct)

        loaded = load_weights(template, path=path)

        _assert_same_arrays(loaded, classifier)

    def test_dtype_casts_floating_leaves_only(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier, _config())

        loaded = load_weights(classifier, path=path, dtype=jnp.bfloat16)

        assert loaded.backbone.weight.dtype == jnp.bfloat16
        assert loaded.positions.dtype == jnp.int32
        np.testing.assert_array_equal(loaded.positions, classifier.positions)

    def test_dtype_must_be_floating(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier, _config())

        with pytest.raises(ValueError, match="floating dtype"):
            load_weights(classifier, path=path, dtype=jnp.int8)

    @pytest.mark.parametrize("as_sharding", (False, True), ids=("device", "sharding"))
    def test_device_places_every_leaf(self, tmp_path, classifier, as_sharding):
        path = save_model(tmp_path / "model", classifier, _config())
        device = jax.devices("cpu")[-1]
        placement = jax.sharding.SingleDeviceSharding(device) if as_sharding else device

        loaded = load_weights(classifier, path=path, device=placement)

        assert all(leaf.devices() == {device} for leaf in _arrays(loaded))

    def test_strict_load_reports_every_mismatch(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier.backbone, {})
        wider = eqx.nn.Linear(4, 5, key=KEY)

        with pytest.raises(
            ValueError,
            match=r"2 stored with another shape or dtype: bias \(stored \[4\]",
        ):
            load_weights(wider, path=path)

    def test_strict_false_skips_missing_and_unexpected_tensors(
        self, tmp_path, classifier
    ):
        without_head = eqx.tree_at(
            lambda m: m.head, classifier, replace_fn=lambda _: None
        )
        path = save_model(tmp_path / "model", without_head, _config())
        template = Classifier(key=jr.PRNGKey(1))

        with pytest.raises(ValueError, match="2 missing from .*head.bias, head.weight"):
            load_weights(template, path=path)
        loaded = load_weights(template, path=path, strict=False)

        np.testing.assert_array_equal(
            loaded.backbone.weight, classifier.backbone.weight
        )
        np.testing.assert_array_equal(loaded.head.weight, template.head.weight)

    def test_strict_false_still_rejects_other_shapes(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier, _config())

        with pytest.raises(ValueError, match="another shape"):
            load_weights(Classifier(5, key=KEY), path=path, strict=False)

    def test_mismatched_head_keeps_the_template_head(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier, _config())
        resized = Classifier(num_classes=10, key=jr.PRNGKey(1))

        with pytest.raises(ValueError, match="ignore_mismatched_head=True"):
            load_weights(resized, path=path)
        loaded = load_weights(resized, path=path, ignore_mismatched_head=True)

        np.testing.assert_array_equal(
            loaded.backbone.weight, classifier.backbone.weight
        )
        np.testing.assert_array_equal(loaded.head.weight, resized.head.weight)
        assert loaded.head.weight.shape == (10, 4)

    def test_mismatched_backbone_is_not_ignored_as_a_head(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier, _config())

        with pytest.raises(ValueError, match="backbone.weight"):
            load_weights(Classifier(5, key=KEY), path=path, ignore_mismatched_head=True)

    def test_abstract_template_cannot_keep_missing_values(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier, _config())
        template = eqx.filter_eval_shape(Classifier, num_classes=10, key=KEY)

        with pytest.raises(ValueError, match="abstract template with no values"):
            load_weights(template, path=path, ignore_mismatched_head=True)

    def test_other_architecture_is_rejected(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier.head, {})

        with pytest.raises(
            ValueError,
            match="holds an unregistered model class, not serialization_test_classifier",
        ):
            load_weights(classifier, path=path)

    def test_expected_model_config_must_match(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier, _config())

        load_weights(classifier, path=path, expected_model_config=_config())
        with pytest.raises(
            ValueError,
            match=r"does not match expected_model_config at extra, num_classes\.",
        ):
            load_weights(
                classifier,
                path=path,
                expected_model_config={**_config(num_classes=4), "extra": 1},
            )

    @pytest.mark.parametrize(
        ("source", "path", "message"),
        [
            (None, None, "exactly one of source"),
            ("x/y", "z", "exactly one of source"),
        ],
    )
    def test_source_and_path_are_exclusive(self, classifier, source, path, message):
        with pytest.raises(ValueError, match=message):
            load_weights(classifier, source, path=path)

    def test_missing_local_path_is_reported(self, tmp_path, classifier):
        with pytest.raises(FileNotFoundError, match="does not exist"):
            load_weights(classifier, path=tmp_path / "missing")
        with pytest.raises(FileNotFoundError, match="does not exist"):
            load_weights(classifier, str(tmp_path / "missing"))

    def test_archive_file_is_reported_as_no_longer_read(self, tmp_path, classifier):
        archive = tmp_path / "convnext_atto.tar.lz4"
        archive.write_bytes(b"archive")

        with pytest.raises(FileNotFoundError, match=r"no longer reads the \.tar"):
            load_weights(classifier, path=archive)


class TestFromPretrained:
    def test_rebuilds_the_registered_architecture(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier, _config())

        loaded = from_pretrained(path, dtype=jnp.bfloat16)

        assert isinstance(loaded, Classifier)
        assert loaded.dropout.inference is True
        assert loaded.head.weight.dtype == jnp.bfloat16
        np.testing.assert_array_equal(loaded.positions, classifier.positions)

    def test_initializes_a_resized_head_from_the_constructor(
        self, tmp_path, classifier
    ):
        path = save_model(tmp_path / "model", classifier, _config())
        key = jr.PRNGKey(7)

        loaded = from_pretrained(
            path, num_classes=10, ignore_mismatched_head=True, key=key
        )

        expected_head = Classifier(num_classes=10, key=key).head
        np.testing.assert_array_equal(loaded.head.weight, expected_head.weight)
        np.testing.assert_array_equal(
            loaded.backbone.weight, classifier.backbone.weight
        )

    def test_is_exported_lazily_from_the_package(self):
        assert meristax.from_pretrained is from_pretrained
        with pytest.raises(AttributeError):
            meristax.not_an_attribute  # noqa: B018

    def test_unregistered_checkpoint_needs_a_template(self, tmp_path, classifier):
        path = save_model(tmp_path / "model", classifier.head, {})

        with pytest.raises(ValueError, match="records no registered architecture"):
            from_pretrained(path)

    def test_pinned_variant_downloads_at_its_commit(
        self, tmp_path, monkeypatch, fake_hub, classifier
    ):
        save_model(tmp_path / "toy", classifier, _config())
        fake_hub.publish("RhizomeResearch/toy", tmp_path / "toy")
        use_manifest(
            monkeypatch, {"toy": fake_hub.manifest_entry("RhizomeResearch/toy")}
        )

        loaded = from_pretrained("toy")

        _assert_same_arrays(loaded, classifier)
        assert {(repo, revision) for repo, _, revision, _ in fake_hub.downloads} == {
            ("RhizomeResearch/toy", REVISION)
        }
        assert sorted(name for _, name, _, _ in fake_hub.downloads) == [
            "config.json",
            "model.safetensors",
        ]

    def test_pinned_repository_resolves_like_its_variant(
        self, tmp_path, monkeypatch, fake_hub, classifier
    ):
        save_model(tmp_path / "text", classifier, _config())
        fake_hub.publish("RhizomeResearch/multi", tmp_path / "text", subfolder="text")
        entry = fake_hub.manifest_entry("RhizomeResearch/multi", subfolder="text")
        use_manifest(monkeypatch, {"multi_text": entry})

        loaded = from_pretrained("RhizomeResearch/multi", subfolder="text")

        _assert_same_arrays(loaded, classifier)
        assert (
            "RhizomeResearch/multi",
            "text/model.safetensors",
            REVISION,
            False,
        ) in fake_hub.downloads

    def test_third_party_repository_is_checked_against_hub_digests(
        self, tmp_path, fake_hub, classifier
    ):
        save_model(tmp_path / "model", classifier, _config())
        fake_hub.publish("alice/classifier", tmp_path / "model")

        loaded = from_pretrained("alice/classifier")

        _assert_same_arrays(loaded, classifier)
        assert {revision for _, _, revision, _ in fake_hub.downloads} == {REVISION}

    @pytest.mark.parametrize(
        ("published", "subfolder", "hint"),
        [
            (("text", "vision"), None, "subfolder='text', subfolder='vision'"),
            (("text",), "vision", "subfolder='text'"),
        ],
    )
    def test_missing_checkpoint_names_the_subfolders_that_hold_one(
        self, tmp_path, fake_hub, classifier, published, subfolder, hint
    ):
        save_model(tmp_path / "model", classifier, _config())
        for name in published:
            fake_hub.publish("alice/multi", tmp_path / "model", subfolder=name)

        with pytest.raises(
            FileNotFoundError, match=f"no config.json. Pass one of {hint}."
        ):
            from_pretrained("alice/multi", subfolder=subfolder)

    def test_tampered_git_stored_config_is_rejected(
        self, tmp_path, fake_hub, classifier
    ):
        save_model(tmp_path / "model", classifier, _config())
        fake_hub.publish("alice/classifier", tmp_path / "model")
        from_pretrained("alice/classifier")
        cached = fake_hub.cache / "alice/classifier" / REVISION / "config.json"
        cached.write_bytes(
            cached.read_bytes().replace(b'"num_classes":3', b'"num_classes":4')
        )

        with pytest.raises(ValueError, match="config.json checksum mismatch"):
            from_pretrained("alice/classifier")

    @pytest.mark.parametrize(
        ("load", "error", "message"),
        [
            (
                lambda model: from_pretrained("alice/classifier", dtype=jnp.int8),
                ValueError,
                "floating dtype",
            ),
            (
                lambda model: load_weights(
                    model, "alice/classifier", expected_model_config={"act": print}
                ),
                ValueError,
                "expected_model_config must hold only JSON values",
            ),
            (
                lambda model: load_weights(model, "alice/classifier", state={}),
                TypeError,
                "state= must be an eqx.nn.State",
            ),
        ],
        ids=["dtype", "expected_model_config", "state"],
    )
    def test_invalid_options_are_rejected_before_any_download(
        self, tmp_path, fake_hub, classifier, load, error, message
    ):
        fake_hub.publish(
            "alice/classifier", save_model(tmp_path / "model", classifier, _config())
        )

        with pytest.raises(error, match=message):
            load(classifier)
        assert fake_hub.downloads == []

    def test_corrupted_download_is_downloaded_again_then_rejected(
        self, tmp_path, monkeypatch, fake_hub, classifier
    ):
        save_model(tmp_path / "toy", classifier, _config())
        fake_hub.publish("RhizomeResearch/toy", tmp_path / "toy")
        entry = fake_hub.manifest_entry("RhizomeResearch/toy")
        entry["files"]["model.safetensors"] = "0" * 64
        use_manifest(monkeypatch, {"toy": entry})

        with pytest.raises(ValueError, match="does not match its trusted SHA-256"):
            from_pretrained("toy")
        assert (
            "RhizomeResearch/toy",
            "model.safetensors",
            REVISION,
            True,
        ) in fake_hub.downloads


class TestSources:
    @pytest.fixture
    def manifest(self, monkeypatch):
        entry = {
            "repo_id": "RhizomeResearch/sam3.1",
            "subfolder": "text",
            "revision": REVISION,
            "files": {"text/config.json": "1" * 64},
        }
        use_manifest(monkeypatch, {"sam31_text": entry})
        return entry

    def test_variant_resolves_to_its_pinned_files(self, manifest):
        source = _hub.resolve_source("sam31_text")

        assert source == _hub.HubSource(
            "RhizomeResearch/sam3.1", "text", REVISION, manifest["files"]
        )

    def test_repository_and_subfolder_resolve_to_the_pinned_variant(self, manifest):
        assert _hub.resolve_source("RhizomeResearch/sam3.1", subfolder="text").files

    def test_explicit_revision_is_not_pinned(self, manifest):
        source = _hub.resolve_source("sam31_text", revision="main")

        assert source == _hub.HubSource("RhizomeResearch/sam3.1", "text", "main")

    def test_variant_rejects_another_subfolder(self, manifest):
        with pytest.raises(ValueError, match="omit subfolder"):
            _hub.resolve_source("sam31_text", subfolder="vision")

    def test_unpublished_variant_is_named_in_the_error(self, manifest):
        with pytest.raises(
            ValueError, match="'dinov2_vits14' are not published in this release"
        ):
            _hub.resolve_source("dinov2_vits14")

    def test_local_path_wins_and_rejects_a_revision(self, tmp_path, manifest):
        assert _hub.resolve_source(str(tmp_path)) == tmp_path
        with pytest.raises(ValueError, match="revision applies to Hub sources"):
            _hub.resolve_source(tmp_path, revision="main")

    def test_missing_relative_path_is_not_taken_for_a_repository(self):
        with pytest.raises(FileNotFoundError):
            _hub.resolve_source("./checkpoints/model")

    def test_shipped_manifest_is_valid_json_with_both_tables(self):
        manifest = json.loads(
            (Path(_hub.__file__).with_name("_hub_manifest.json")).read_text()
        )
        assert manifest["schema_version"] == 1
        assert isinstance(manifest["models"], dict)
        assert isinstance(manifest["tokenizers"], dict)

    def test_single_file_downloads_its_pinned_tokenizer(
        self, tmp_path, monkeypatch, fake_hub
    ):
        (tmp_path / "repo" / "text").mkdir(parents=True)
        (tmp_path / "repo" / "text" / "sentencepiece.model").write_bytes(b"spm")
        fake_hub.publish("RhizomeResearch/tips", tmp_path / "repo")
        digest = hashlib.sha256(b"spm").hexdigest()
        use_manifest(
            monkeypatch,
            tokenizers={
                "sentencepiece_tips": {
                    "repo_id": "RhizomeResearch/tips",
                    "subfolder": "text",
                    "revision": REVISION,
                    "files": {"text/sentencepiece.model": digest},
                }
            },
        )

        path, sha256 = _hub.download_single_file("sentencepiece_tips")

        assert (path.read_bytes(), sha256) == (b"spm", digest)
        with pytest.raises(ValueError, match="not published in this release"):
            _hub.download_single_file("other")


class TestPushToHub:
    def test_uploads_the_checkpoint_with_a_model_card(self, fake_hub, classifier):
        commit = push_to_hub(
            "alice/classifier",
            classifier,
            _config(),
            variant="toy",
            provenance={"source": "test"},
            private=True,
            token="hf_test",
            card_metadata={"license": "apache-2.0", "tags": ["toy-family", "jax"]},
        )

        create, upload = fake_hub.uploads
        assert commit == REVISION
        assert create == {
            "create_repo": "alice/classifier",
            "token": "hf_test",
            "private": True,
            "exist_ok": True,
        }
        assert sorted(upload["files"]) == [
            "README.md",
            "config.json",
            "model.safetensors",
        ]
        card = upload["files"]["README.md"].decode()
        assert card.startswith("---\n")
        assert "library_name: meristax" in card
        assert "license: apache-2.0" in card
        assert "tags:\n- jax\n- equinox\n- meristax\n- test\n- toy-family\n" in card
        assert 'meristax.from_pretrained("alice/classifier")' in card
        config = json.loads(upload["files"]["config.json"])
        assert (config["variant"], config["provenance"]) == ("toy", {"source": "test"})

    def test_push_replaces_only_the_checkpoint_it_uploads_over(
        self, fake_hub, classifier
    ):
        push_to_hub("alice/classifier", classifier, _config(), max_shard_bytes=64)
        push_to_hub("alice/classifier", classifier, _config(), subfolder="text")
        retrained = Classifier(key=jr.PRNGKey(1))
        push_to_hub("alice/classifier", retrained, _config())

        first_upload = next(u for u in fake_hub.uploads if "files" in u)
        assert "model.safetensors.index.json" in first_upload["files"]
        remote = fake_hub.repos["alice/classifier"]
        assert sorted(
            p.relative_to(remote).as_posix() for p in remote.rglob("*") if p.is_file()
        ) == [
            "README.md",
            "config.json",
            "model.safetensors",
            "text/config.json",
            "text/model.safetensors",
        ]
        _assert_same_arrays(meristax.from_pretrained("alice/classifier"), retrained)

    def test_subfolder_upload_has_no_card(self, fake_hub, classifier):
        push_to_hub("alice/multi", classifier, _config(), subfolder="text")

        assert sorted(fake_hub.uploads[-1]["files"]) == [
            "text/config.json",
            "text/model.safetensors",
        ]
        with pytest.raises(ValueError, match="root README.md"):
            push_to_hub(
                "alice/multi", classifier, _config(), subfolder="text", card_metadata={}
            )


def test_importing_meristax_does_not_import_huggingface_hub():
    script = (
        "import sys, meristax, meristax.serialization, meristax.vision.models; "
        "assert 'huggingface_hub' not in sys.modules, 'huggingface_hub was imported'"
    )

    subprocess.run([sys.executable, "-c", script], check=True)
