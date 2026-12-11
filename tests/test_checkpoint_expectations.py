"""Trust and resource checks applied before checkpoint tensors are used.

Hub files are hashed in full when downloaded. Warm loads re-hash every byte
they parse (``verify="strict"``) or trust the cache record's size and mtime
(``"fast"``); ``"auto"`` picks ``"strict"`` up to 1 GiB. Headers are checked
against ``CheckpointLimits`` before any tensor is allocated.
"""

import hashlib
import json
import os
import struct
from dataclasses import replace
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.random as jr
import numpy as np
import pytest

from meristax import _hub, _io, _safetensors, serialization
from meristax._io import sha256_record_path
from meristax.serialization import (
    CheckpointLimits,
    inspect_checkpoint,
    load_weights,
    save_model,
)
from support.hub import REVISION, install_fake_hub, use_manifest

KEY = jr.PRNGKey(0)


def _model(seed=0):
    return eqx.nn.MLP(4, 3, 8, 1, key=jr.PRNGKey(seed))


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def checkpoint(tmp_path):
    return save_model(tmp_path / "model", _model(), {"depth": 1})


def _publish_toy(tmp_path, monkeypatch):
    """Publish a pinned variant ``toy`` in a fake Hub, not yet downloaded."""

    hub = install_fake_hub(tmp_path, monkeypatch)
    model = eqx.nn.Linear(4, 4, key=KEY)
    hub.publish("RhizomeResearch/toy", save_model(tmp_path / "toy", model, {}))
    use_manifest(monkeypatch, {"toy": hub.manifest_entry("RhizomeResearch/toy")})
    template = eqx.filter_eval_shape(eqx.nn.Linear, 4, 4, key=KEY)
    cached = hub.cache / "RhizomeResearch/toy" / REVISION / "model.safetensors"
    return SimpleNamespace(model=model, template=template, cached=cached, hub=hub)


@pytest.fixture
def published(tmp_path, monkeypatch):
    """A pinned variant whose weights are in the fake Hub cache."""

    toy = _publish_toy(tmp_path, monkeypatch)
    load_weights(toy.template, "toy")
    return toy


def _tamper_keeping_stat(path):
    """Change a tensor byte without changing the file's size or mtime."""

    stat = path.stat()
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(data)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


class TestVerifyModes:
    def test_download_is_hashed_and_recorded(self, published):
        record = json.loads(sha256_record_path(published.cached).read_text())

        assert record == {
            "sha256": _sha256(published.cached),
            "size": published.cached.stat().st_size,
            "mtime_ns": published.cached.stat().st_mtime_ns,
        }

    def test_strict_hashes_every_byte_it_parses(self, published):
        _tamper_keeping_stat(published.cached)

        with pytest.raises(ValueError, match="model.safetensors checksum mismatch"):
            load_weights(published.template, "toy", verify="strict")

    def test_fast_trusts_the_record_of_an_unchanged_file(self, published, monkeypatch):
        hashed = []
        monkeypatch.setattr(
            "meristax._io.sha256_file", lambda path: hashed.append(path) or ""
        )

        loaded = load_weights(published.template, "toy", verify="fast")

        assert hashed == []
        np.testing.assert_array_equal(loaded.weight, published.model.weight)

    def test_fast_replaces_a_cached_file_whose_stat_changed(self, published):
        downloads = len(published.hub.downloads)
        published.cached.write_bytes(published.cached.read_bytes()[:-1] + b"\0")

        loaded = load_weights(published.template, "toy", verify="fast")

        np.testing.assert_array_equal(loaded.weight, published.model.weight)
        assert ("RhizomeResearch/toy", "model.safetensors", REVISION, True) in (
            published.hub.downloads[downloads:]
        )

    def test_unreadable_record_of_a_pinned_file_is_rebuilt(self, published):
        record = sha256_record_path(published.cached)
        record.write_text("{")

        loaded = load_weights(published.template, "toy", verify="fast")

        np.testing.assert_array_equal(loaded.weight, published.model.weight)
        assert json.loads(record.read_text())["sha256"] == _sha256(published.cached)

    def test_unreadable_record_without_a_trusted_digest_names_the_fix(self, tmp_path):
        cached = tmp_path / "file.bin"
        cached.write_bytes(b"data")
        sha256_record_path(cached).write_text("{")

        with pytest.raises(ValueError, match="not valid JSON.*Delete .* to download"):
            _io.verify_cached_file(cached, None)

    @pytest.mark.parametrize(
        ("threshold", "detects"), [(1024**3, True), (1, False)], ids=("small", "large")
    )
    def test_auto_is_strict_up_to_the_threshold(
        self, published, monkeypatch, threshold, detects
    ):
        monkeypatch.setattr(_hub, "STRICT_VERIFY_MAX_BYTES", threshold)
        _tamper_keeping_stat(published.cached)

        if detects:
            with pytest.raises(ValueError, match="checksum mismatch"):
                load_weights(published.template, "toy")
        else:
            load_weights(published.template, "toy")

    def test_environment_overrides_auto_and_argument_overrides_environment(
        self, published, monkeypatch
    ):
        _tamper_keeping_stat(published.cached)
        monkeypatch.setenv("MERISTAX_VERIFY", "fast")

        load_weights(published.template, "toy")
        with pytest.raises(ValueError, match="checksum mismatch"):
            load_weights(published.template, "toy", verify="strict")

    def test_first_load_hashes_each_download_once(self, tmp_path, monkeypatch):
        toy = _publish_toy(tmp_path, monkeypatch)
        hashed = []
        sha256_file = _io.sha256_file
        new_digest = _safetensors.new_digest
        monkeypatch.setattr(
            _io,
            "sha256_file",
            lambda path: hashed.append(path.name) or sha256_file(path),
        )
        monkeypatch.setattr(
            _safetensors,
            "new_digest",
            lambda *args: hashed.append("on load") or new_digest(*args),
        )

        load_weights(toy.template, "toy", verify="strict")
        first, hashed[:] = sorted(hashed), []
        load_weights(toy.template, "toy", verify="strict")

        assert first == ["config.json", "model.safetensors"]
        assert hashed == ["on load"]

    @pytest.mark.parametrize("origin", ("argument", "environment"))
    @pytest.mark.parametrize("source", ("hub", "local"))
    def test_unknown_mode_is_rejected_before_any_download(
        self, published, monkeypatch, origin, source
    ):
        if origin == "environment":
            monkeypatch.setenv("MERISTAX_VERIFY", "paranoid")
            kwargs = {}
        else:
            kwargs = {"verify": "paranoid"}
        location = {
            "hub": {"source": "toy"},
            "local": {"path": published.cached.parent},
        }
        downloads = len(published.hub.downloads)

        with pytest.raises(ValueError, match="must be 'auto', 'fast' or 'strict'"):
            load_weights(published.template, **location[source], **kwargs)
        assert len(published.hub.downloads) == downloads


class TestLocalDigests:
    def test_expected_sha256_of_the_weights(self, checkpoint):
        digest = _sha256(checkpoint / "model.safetensors")

        load_weights(_model(1), path=checkpoint, expected_sha256=digest)
        with pytest.raises(ValueError, match="checksum mismatch"):
            load_weights(_model(1), path=checkpoint, expected_sha256="0" * 64)

    def test_expected_sha256_by_file_name(self, checkpoint):
        digests = {
            name: _sha256(checkpoint / name)
            for name in ("config.json", "model.safetensors")
        }

        load_weights(_model(1), path=checkpoint, expected_sha256=digests)
        with pytest.raises(ValueError, match="config.json checksum mismatch"):
            load_weights(
                _model(1),
                path=checkpoint,
                expected_sha256=digests | {"config.json": "0" * 64},
            )

    def test_expected_sha256_must_name_checkpoint_files(self, tmp_path):
        path = save_model(tmp_path / "model", _model(), {}, max_shard_bytes=64)

        with pytest.raises(
            ValueError, match="names files .* does not have: model.safetensors"
        ):
            load_weights(_model(1), path=path, expected_sha256="0" * 64)

    def test_expected_sha256_must_be_a_sha256(self, checkpoint):
        with pytest.raises(ValueError, match="64-character hexadecimal"):
            load_weights(_model(1), path=checkpoint, expected_sha256="abc")

    def test_parsed_bytes_are_the_hashed_bytes(self, tmp_path, checkpoint, monkeypatch):
        other = save_model(tmp_path / "other", _model(2), {"depth": 1})
        digest = _sha256(checkpoint / "model.safetensors")
        opened = serialization._open

        def open_then_replace(*args, **kwargs):
            result = opened(*args, **kwargs)
            os.replace(other / "model.safetensors", checkpoint / "model.safetensors")
            return result

        monkeypatch.setattr(serialization, "_open", open_then_replace)

        with pytest.raises(ValueError, match="checksum mismatch"):
            load_weights(_model(1), path=checkpoint, expected_sha256=digest)

    def test_file_changed_after_validation_is_rejected(
        self, tmp_path, checkpoint, monkeypatch
    ):
        other = save_model(tmp_path / "other", eqx.nn.MLP(4, 3, 9, 1, key=KEY), {})
        opened = serialization._open

        def open_then_replace(*args, **kwargs):
            result = opened(*args, **kwargs)
            os.replace(other / "model.safetensors", checkpoint / "model.safetensors")
            return result

        monkeypatch.setattr(serialization, "_open", open_then_replace)

        with pytest.raises(ValueError, match="changed while it was being loaded"):
            load_weights(_model(1), path=checkpoint)


def _raw_safetensors(header, data=b""):
    encoded = json.dumps(header).encode()
    return struct.pack("<Q", len(encoded)) + encoded + data


class TestHeaders:
    @pytest.mark.parametrize(
        ("header", "data", "message"),
        [
            (
                {"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}},
                b"\0" * 4,
                "truncated inside its tensor data",
            ),
            (
                {"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
                b"\0" * 8,
                "trailing bytes",
            ),
            (
                {
                    "x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                    "y": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
                },
                b"\0" * 8,
                "overlapping",
            ),
            (
                {"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}},
                b"\0" * 4,
                "shape needs 8",
            ),
            (
                {"x": {"dtype": "C64", "shape": [1], "data_offsets": [0, 8]}},
                b"\0" * 8,
                "unsupported dtype 'C64'",
            ),
            (
                {"x": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 0]}},
                b"",
                "not a list of sizes",
            ),
            (
                {"x": {"dtype": "F32", "shape": [1]}},
                b"\0" * 4,
                "exactly dtype, shape and data_offsets",
            ),
            ({"__metadata__": {"a": 1}}, b"", "string mapping"),
        ],
    )
    def test_malformed_headers_are_rejected(self, checkpoint, header, data, message):
        (checkpoint / "model.safetensors").write_bytes(_raw_safetensors(header, data))

        with pytest.raises(ValueError, match=message):
            inspect_checkpoint(checkpoint)

    def test_duplicate_header_keys_are_rejected(self, checkpoint):
        entry = '{"dtype":"F32","shape":[1],"data_offsets":[0,4]}'
        encoded = f'{{"x":{entry},"x":{entry}}}'.encode()
        (checkpoint / "model.safetensors").write_bytes(
            struct.pack("<Q", len(encoded)) + encoded + b"\0" * 4
        )

        with pytest.raises(ValueError, match="duplicate key 'x'"):
            inspect_checkpoint(checkpoint)

    def test_header_size_beyond_the_file_is_rejected(self, checkpoint):
        (checkpoint / "model.safetensors").write_bytes(struct.pack("<Q", 1000) + b"{}")

        with pytest.raises(ValueError, match="truncated inside its header"):
            inspect_checkpoint(checkpoint)

    def test_files_of_another_save_do_not_belong_together(self, tmp_path, checkpoint):
        other = save_model(tmp_path / "other", _model(), {"depth": 2})
        os.replace(other / "model.safetensors", checkpoint / "model.safetensors")

        with pytest.raises(ValueError, match="saved with another config.json"):
            inspect_checkpoint(checkpoint)

    def test_shards_must_hold_what_the_index_lists(self, tmp_path):
        path = save_model(tmp_path / "model", _model(), {}, max_shard_bytes=64)
        index_path = path / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        weight_map = index["weight_map"]
        first, second = (
            next(name for name, file in weight_map.items() if file == shard)
            for shard in sorted(set(weight_map.values()))[:2]
        )
        weight_map[first], weight_map[second] = weight_map[second], weight_map[first]
        index_path.write_text(json.dumps(index))

        with pytest.raises(
            ValueError, match="does not hold what model.safetensors.index.json lists"
        ):
            inspect_checkpoint(path)

    def test_shards_keep_the_numbers_they_were_saved_with(self, tmp_path):
        path = save_model(tmp_path / "model", _model(), {}, max_shard_bytes=64)
        index_path = path / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        first, second = sorted(set(index["weight_map"].values()))[:2]
        os.replace(path / first, path / "renamed")
        os.replace(path / second, path / first)
        os.replace(path / "renamed", path / second)
        renamed = {first: second, second: first}
        index["weight_map"] = {
            name: renamed.get(file, file) for name, file in index["weight_map"].items()
        }
        index_path.write_text(json.dumps(index))

        with pytest.raises(ValueError, match="records shard_index '2', expected '1'"):
            inspect_checkpoint(path)

    @pytest.mark.parametrize("shard", ("../model.safetensors", "weights.bin"))
    def test_index_names_only_numbered_shards(self, tmp_path, shard):
        path = save_model(tmp_path / "model", _model(), {}, max_shard_bytes=64)
        index_path = path / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        index["weight_map"] = dict.fromkeys(index["weight_map"], shard)
        index_path.write_text(json.dumps(index))

        with pytest.raises(ValueError, match="must name shards model-00001-of-00001"):
            inspect_checkpoint(path)

    def test_weights_and_index_are_exclusive(self, tmp_path, checkpoint):
        sharded = save_model(
            tmp_path / "sharded", _model(), {"depth": 1}, max_shard_bytes=64
        )
        os.replace(
            sharded / "model.safetensors.index.json",
            checkpoint / "model.safetensors.index.json",
        )

        with pytest.raises(ValueError, match="holds both"):
            inspect_checkpoint(checkpoint)


class TestConfig:
    @pytest.mark.parametrize(
        ("change", "message"),
        [
            (
                lambda c: c | {"format": "equimo.model.checkpoint"},
                "not a Meristax checkpoint",
            ),
            (
                lambda c: c | {"format_version": 2},
                "format_version 2; .* Upgrade Meristax",
            ),
            (lambda c: c | {"format_version": True}, "format_version True"),
            (lambda c: c | {"extra": 1}, r"unknown fields \['extra'\]"),
            (
                lambda c: {k: v for k, v in c.items() if k != "variant"},
                r"missing \['variant'\]",
            ),
            (lambda c: c | {"has_state": 0}, "'has_state' has the wrong type"),
            (lambda c: c | {"model_config": []}, "'model_config' has the wrong type"),
        ],
    )
    def test_config_schema_is_enforced(self, checkpoint, change, message):
        config_path = checkpoint / "config.json"
        config_path.write_text(json.dumps(change(json.loads(config_path.read_text()))))

        with pytest.raises(ValueError, match=message):
            inspect_checkpoint(checkpoint)

    def test_duplicate_config_keys_are_rejected(self, checkpoint):
        config_path = checkpoint / "config.json"
        config_path.write_text(config_path.read_text()[:-1] + ',"variant":null}')

        with pytest.raises(ValueError, match="duplicate key 'variant'"):
            inspect_checkpoint(checkpoint)


class TestLimits:
    @pytest.mark.parametrize(
        ("field", "measure"),
        [
            (
                "max_file_bytes",
                lambda path, model: (path / "model.safetensors").stat().st_size,
            ),
            ("max_metadata_bytes", lambda path, model: _largest_metadata(path)),
            ("max_tensor_count", lambda path, model: len(_leaves(model))),
            ("max_tensor_rank", lambda path, model: 2),
            ("max_tensor_dimension", lambda path, model: 8),
            ("max_tensor_bytes", lambda path, model: 4 * 8 * 4),
            (
                "max_total_array_bytes",
                lambda path, model: sum(leaf.nbytes for leaf in _leaves(model)),
            ),
        ],
    )
    def test_limit_accepts_its_exact_value_and_rejects_one_less(
        self, checkpoint, field, measure
    ):
        exact = measure(checkpoint, _model())
        limits = replace(CheckpointLimits(), **{field: exact})

        inspect_checkpoint(checkpoint, limits=limits)
        with pytest.raises(ValueError, match=rf"CheckpointLimits\.{field}="):
            inspect_checkpoint(checkpoint, limits=replace(limits, **{field: exact - 1}))

    def test_shard_count_limit(self, tmp_path):
        path = save_model(tmp_path / "model", _model(), {}, max_shard_bytes=64)
        count = len(list(path.glob("model-*.safetensors")))

        inspect_checkpoint(path, limits=CheckpointLimits(max_shard_count=count))
        with pytest.raises(
            ValueError, match=rf"CheckpointLimits\.max_shard_count={count - 1} with"
        ):
            inspect_checkpoint(path, limits=CheckpointLimits(max_shard_count=count - 1))

    def test_limits_apply_before_any_tensor_is_read(self, checkpoint, monkeypatch):
        monkeypatch.setattr(
            serialization._Checkpoint, "read", lambda *_: pytest.fail("tensor read")
        )

        with pytest.raises(ValueError, match=r"CheckpointLimits\.max_tensor_bytes="):
            load_weights(
                _model(1), path=checkpoint, limits=CheckpointLimits(max_tensor_bytes=1)
            )

    @pytest.mark.parametrize("value", (0, -1, 1.5, True))
    def test_limits_must_be_positive_integers(self, value):
        with pytest.raises(ValueError, match="must be a positive integer"):
            CheckpointLimits(max_file_bytes=value)

    def test_limits_must_be_checkpoint_limits(self, checkpoint):
        with pytest.raises(TypeError, match="CheckpointLimits instance"):
            inspect_checkpoint(checkpoint, limits={"max_file_bytes": 1})


def _largest_metadata(path):
    weights = (path / "model.safetensors").read_bytes()
    header_size = struct.unpack("<Q", weights[:8])[0]
    return max(header_size, (path / "config.json").stat().st_size)


def _leaves(model):
    return jax.tree.leaves(eqx.filter(model, eqx.is_array))


def test_third_party_safetensors_must_be_in_lfs(tmp_path, monkeypatch):
    hub = install_fake_hub(tmp_path, monkeypatch)
    hub.publish("alice/model", save_model(tmp_path / "model", _model(), {}))
    model_info = hub.model_info

    def without_lfs(repo_id, **kwargs):
        info = model_info(repo_id, **kwargs)
        for sibling in info.siblings:
            sibling.lfs = None
        return info

    monkeypatch.setattr(hub, "model_info", without_lfs)

    with pytest.raises(ValueError, match="states no SHA-256 for model.safetensors"):
        load_weights(_model(1), "alice/model")


@pytest.mark.parametrize(
    ("max_shard_bytes", "limits", "message"),
    [
        (
            None,
            CheckpointLimits(max_file_bytes=16),
            "model.safetensors exceeds .*max_file_bytes=16",
        ),
        (
            None,
            CheckpointLimits(max_metadata_bytes=16),
            "config.json exceeds .*max_metadata_bytes=16",
        ),
        (64, CheckpointLimits(max_shard_count=1), "max_shard_count=1 with"),
    ],
)
def test_hub_file_sizes_are_limited_before_any_download(
    tmp_path, monkeypatch, max_shard_bytes, limits, message
):
    hub = install_fake_hub(tmp_path, monkeypatch)
    shards = {} if max_shard_bytes is None else {"max_shard_bytes": max_shard_bytes}
    hub.publish("alice/model", save_model(tmp_path / "model", _model(), {}, **shards))

    with pytest.raises(ValueError, match=message):
        load_weights(_model(1), "alice/model", limits=limits)
    assert hub.downloads == []


def test_hub_downloads_only_checkpoint_files(tmp_path, monkeypatch):
    hub = install_fake_hub(tmp_path, monkeypatch)
    path = save_model(tmp_path / "model", _model(), {})
    (path / "adapter_model.safetensors").write_bytes(b"other weights")
    (path / "README.md").write_text("card")
    hub.publish("alice/model", path)

    load_weights(_model(1), "alice/model")

    assert sorted(name for _, name, _, _ in hub.downloads) == [
        "config.json",
        "model.safetensors",
    ]


def test_pinned_variant_needs_no_hub_api(published, monkeypatch):
    monkeypatch.setattr(
        "huggingface_hub.HfApi", lambda *a, **k: pytest.fail("Hub API called")
    )

    loaded = load_weights(published.template, "toy")

    np.testing.assert_array_equal(loaded.weight, published.model.weight)
