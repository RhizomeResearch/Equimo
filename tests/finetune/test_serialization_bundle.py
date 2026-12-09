"""FineTuneBundle serialization metadata tests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import equinox as eqx
import huggingface_hub
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from safetensors import safe_open

import meristax.finetune as mxft
from meristax import _hub
from meristax.finetune import serialization
from meristax.serialization import CheckpointLimits, push_to_hub
from support.hub import REVISION, install_fake_hub

LORA_PROJ = mxft.LoRAConfig(
    rank=2,
    alpha=4.0,
    target=mxft.TargetSpec(tags_any=("attention.proj",)),
)


def _lora_model(base):
    return mxft.apply_lora(base, LORA_PROJ, key=jr.PRNGKey(0))


def _stateful_bundle(scale=1.0):
    """A bundle whose delta and state land in two tensor files."""

    return mxft.FineTuneBundle(
        method="lora",
        delta_tree={"first": scale * jnp.ones((2,)), "second": jnp.ones((2,))},
        model_state={"mean": jnp.ones((2,)), "updates": 3},
    )


def _files(directory):
    return sorted(path.name for path in directory.iterdir())


def _edit_document(path, edit):
    """Rewrite the bundle's adapter_config.json through *edit*, keeping its tensors."""

    document = json.loads((path / "adapter_config.json").read_bytes())
    edit(document)
    (path / "adapter_config.json").write_text(json.dumps(document))


def test_finetune_bundle_has_required_lora_metadata(tmp_path, tiny_vision_transformer):
    model = _lora_model(tiny_vision_transformer)

    bundle = mxft.save_delta(model, tmp_path / "lora", spec=ADAPTERS_ONLY)

    assert bundle.method == "lora"
    assert bundle.schema_version == 1
    assert bundle.base_model_name.endswith("TinyVisionTransformer")
    assert bundle.base_model_config["dim"] == tiny_vision_transformer.dim
    assert bundle.base_checkpoint_id.startswith("sha256:")
    assert bundle.lineage.architecture_hash == bundle.architecture_hash
    assert bundle.lineage.base_value_hash == bundle.base_checkpoint_id
    assert bundle.lineage.logical_id_table_hash
    assert (
        bundle.lineage.model_revision == bundle.meristax_version
        or bundle.meristax_version == ""
    )
    assert bundle.architecture_hash
    assert bundle.selector_spec["paths"] == (
        "blocks.0.attn.proj",
        "blocks.1.attn.proj",
    )
    assert bundle.trainable_labels.blocks[0].attn.proj.lora_A == "lora_A_decay"
    assert bundle.adapter_config["entries"]
    assert bundle.adapter_config["entries"][0]["path"] == "blocks.0.attn.proj"
    assert bundle.metadata["total_params"] > 0
    # Two (2, 4) lora_A plus two (4, 2) lora_B factors on the 4-wide proj layers.
    assert bundle.metadata["trainable_params"] == 32
    assert bundle.metadata["dtype_summary"]
    assert bundle.metadata["method_profile_id"] == "lora"
    assert bundle.metadata["calibration_artifact_references"] == ()
    assert bundle.metadata["recalibration_required"] is False
    assert "meristax_source_revision" in bundle.metadata


def _perturb_trainable(model, spec):
    plan = mxft.prepare_finetune(model, trainable=spec)
    leaves, treedef = jax.tree.flatten(plan.trainable)
    keys = jr.split(jr.PRNGKey(7), len(leaves))
    leaves = [
        leaf + 0.1 * jr.normal(key, leaf.shape, leaf.dtype)
        for leaf, key in zip(leaves, keys)
    ]
    return plan.combine(jax.tree.unflatten(treedef, leaves))


PROJ = mxft.TargetSpec(tags_any=("attention.proj",))
# Declares that only adapters were trained, so save_delta can infer the base
# checkpoint from the model itself instead of needing base_model.
ADAPTERS_ONLY = mxft.TrainableSpec(mode="peft", train_head=False)
WITH_HEAD = mxft.TrainableSpec(mode="peft")


# TinyVisionTransformer: two blocks with a Linear(4, 4) proj (16 weights + 4
# biases each) and a Linear(4, 2) head (10 parameters).
@pytest.mark.parametrize(
    ("apply", "method", "trained", "expected"),
    [
        pytest.param(
            lambda m: mxft.apply_lora(m, LORA_PROJ, key=jr.PRNGKey(0)),
            "lora",
            WITH_HEAD,
            32 + 10,
            id="lora-factors-and-trained-head",
        ),
        pytest.param(
            lambda m: mxft.apply_lora(m, LORA_PROJ, key=jr.PRNGKey(0)),
            "lora",
            ADAPTERS_ONLY,
            32,
            id="lora-unchanged-head-not-stored",
        ),
        pytest.param(
            lambda m: mxft.apply_lora(
                m, replace(LORA_PROJ, train_base=True), key=jr.PRNGKey(0)
            ),
            "lora",
            ADAPTERS_ONLY,
            32 + 2 * (16 + 4),
            id="lora-trained-base",
        ),
        pytest.param(
            lambda m: mxft.apply_lora(
                m, mxft.PiSSAConfig(rank=2, alpha=4.0, target=PROJ), key=jr.PRNGKey(0)
            ),
            "lora",
            ADAPTERS_ONLY,
            32,
            id="pissa-residual-excluded",
        ),
        pytest.param(
            lambda m: mxft.apply_lora_fa(
                m, mxft.LoRAFAConfig(rank=2, target=PROJ), key=jr.PRNGKey(0)
            ),
            "lora",
            ADAPTERS_ONLY,
            2 * (4 * 2),
            id="lora-fa-frozen-a-excluded",
        ),
        pytest.param(
            lambda m: mxft.apply_randlora(
                m, mxft.RandLoRAConfig(basis_count=4, target=PROJ), key=jr.PRNGKey(0)
            ),
            "lora",
            ADAPTERS_ONLY,
            2 * 4,
            id="randlora-random-bases-excluded",
        ),
        pytest.param(
            lambda m: mxft.apply_vera(
                m, mxft.VeRAConfig(rank=2, target=PROJ), key=jr.PRNGKey(0)
            ),
            "vera",
            WITH_HEAD,
            2 * (2 + 4) + 10,
            id="vera-scales-and-trained-head",
        ),
    ],
)
def test_save_delta_records_trainable_params_the_bundle_restores(
    tmp_path, tiny_vision_transformer, apply, method, trained, expected
):
    model = _perturb_trainable(apply(tiny_vision_transformer), trained)

    bundle = mxft.save_delta(
        model,
        tmp_path / "delta",
        base_model=tiny_vision_transformer,
        spec=WITH_HEAD,
        method=method,
    )

    assert bundle.metadata["trainable_params"] == expected
    assert bundle.metadata["trainable_fraction"] == pytest.approx(
        expected / bundle.metadata["total_params"]
    )
    loaded = mxft.load_finetune_bundle(tmp_path / "delta")
    assert loaded.metadata["trainable_params"] == expected


def test_lora_delta_bundle_roundtrip(tmp_path, tiny_vision_transformer):
    model = _lora_model(tiny_vision_transformer)
    path = tmp_path / "lora"

    bundle = mxft.save_delta(
        model, path, base_model=tiny_vision_transformer, spec=LORA_PROJ
    )
    loaded_bundle = mxft.load_finetune_bundle(path)
    loaded_model = mxft.load_delta(tiny_vision_transformer, path)

    assert loaded_bundle.method == bundle.method
    assert bundle.selector_spec["target"]["tags_any"] == ("attention.proj",)
    assert (
        loaded_model.blocks[0].attn.proj.lora_A.shape
        == model.blocks[0].attn.proj.lora_A.shape
    )


def test_bundle_carries_model_state_snapshot_and_hash(
    tmp_path, tiny_vision_transformer
):
    model = _lora_model(tiny_vision_transformer)
    model_state = {
        "batch_stats": {
            "mean": jnp.asarray([1.0, 2.0], dtype=jnp.float32),
            "var": jnp.asarray([3.0, 4.0], dtype=jnp.float32),
        },
        "updates": 7,
    }
    path = tmp_path / "stateful-lora"

    bundle = mxft.save_delta(
        model,
        path,
        base_model=tiny_vision_transformer,
        spec=LORA_PROJ,
        method="lora",
        model_state=model_state,
    )
    loaded = mxft.load_finetune_bundle(path)

    assert bundle.metadata["model_state_present"] is True
    assert bundle.metadata["model_state_hash"].startswith("sha256:")
    assert bundle.metadata["recalibration_required"] is False
    assert bundle.lineage.model_state_hash == bundle.metadata["model_state_hash"]
    assert loaded.lineage.model_state_hash == bundle.lineage.model_state_hash
    assert jnp.array_equal(
        loaded.model_state["batch_stats"]["mean"],
        model_state["batch_stats"]["mean"],
    )
    assert loaded.model_state["updates"] == 7


def test_bundle_records_recalibration_marker_without_model_state(
    tmp_path, tiny_vision_transformer
):
    model = _lora_model(tiny_vision_transformer)
    path = tmp_path / "recalibrate-lora"

    bundle = mxft.save_delta(
        model,
        path,
        base_model=tiny_vision_transformer,
        spec=LORA_PROJ,
        method="lora",
        recalibration_required=True,
    )
    loaded = mxft.load_finetune_bundle(path)

    assert bundle.model_state is None
    assert bundle.metadata["model_state_present"] is False
    assert bundle.metadata["model_state_hash"] is None
    assert bundle.lineage.model_state_hash is None
    assert bundle.metadata["recalibration_required"] is True
    assert loaded.metadata["recalibration_required"] is True


def test_delta_rejects_same_architecture_different_base_checkpoint(
    tmp_path,
    tiny_vision_transformer,
):
    model = _lora_model(tiny_vision_transformer)
    path = tmp_path / "lora"
    bundle = mxft.save_delta(model, path, spec=ADAPTERS_ONLY)
    different_base = tiny_vision_transformer.__class__(key=jr.PRNGKey(123))

    assert bundle.base_checkpoint_id.startswith("sha256:")
    with pytest.raises(mxft.FineTuneBundleError, match="base checkpoint mismatch"):
        mxft.load_delta(different_base, path)


def test_bundle_directory_names_each_array_by_its_place_in_the_json(tmp_path):
    path = tmp_path / "bundle"

    mxft.save_finetune_bundle(path, _stateful_bundle())

    assert _files(path) == [
        "adapter_config.json",
        "adapter_model.safetensors",
        "state.safetensors",
    ]
    document = json.loads((path / "adapter_config.json").read_bytes())
    assert (document["format"], document["format_version"]) == (
        "meristax.finetune.bundle",
        1,
    )
    assert {"base_model", "base_digest", "peft_config", "trainable_spec"} <= set(
        document
    )
    assert document["has_state"] is True
    assert document["files"] == {
        file: hashlib.sha256((path / file).read_bytes()).hexdigest()
        for file in ("adapter_model.safetensors", "state.safetensors")
    }
    assert document["delta_tree"]["first"] == {
        "__meristax_finetune_array__": "delta_tree.first"
    }
    assert document["model_state"] == {
        "mean": {"__meristax_finetune_array__": "model_state.mean"},
        "updates": 3,
    }
    expected = {
        "adapter_model.safetensors": ["delta_tree.first", "delta_tree.second"],
        "state.safetensors": ["model_state.mean"],
    }
    for file, names in expected.items():
        with safe_open(path / file, framework="numpy") as stored:
            assert sorted(stored.keys()) == names
            assert stored.metadata() == {
                "format": "meristax.finetune.bundle",
                "format_version": "1",
            }
            for name in names:
                np.testing.assert_array_equal(stored.get_tensor(name), np.ones(2))


def test_bundle_files_match_the_hub_bundle_patterns():
    assert set(serialization._BUNDLE.patterns) == set(_hub.BUNDLE_PATTERNS)


def test_tensor_files_past_max_shard_bytes_are_sharded(tmp_path):
    path = tmp_path / "bundle"
    bundle = mxft.FineTuneBundle(
        method="lora",
        delta_tree={name: jnp.full((2,), index) for index, name in enumerate("abc")},
        model_state={"mean": jnp.ones((2,))},
    )

    mxft.save_finetune_bundle(path, bundle, max_shard_bytes=16)

    shards = [f"adapter_model-0000{i}-of-00002.safetensors" for i in (1, 2)]
    assert _files(path) == ["adapter_config.json", *shards, "state.safetensors"]
    document = json.loads((path / "adapter_config.json").read_bytes())
    assert sorted(document["files"]) == [*shards, "state.safetensors"]
    loaded = mxft.load_finetune_bundle(path)
    for name, value in bundle.delta_tree.items():
        np.testing.assert_array_equal(loaded.delta_tree[name], value)
    np.testing.assert_array_equal(loaded.model_state["mean"], jnp.ones((2,)))

    mxft.save_finetune_bundle(path, bundle)
    assert _files(path) == [
        "adapter_config.json",
        "adapter_model.safetensors",
        "state.safetensors",
    ]


def test_bundle_reader_rejects_an_incomplete_set_of_shards(tmp_path):
    path = tmp_path / "bundle"
    mxft.save_finetune_bundle(path, _stateful_bundle(), max_shard_bytes=8)
    shard = "adapter_model-00002-of-00002.safetensors"
    (path / shard).unlink()
    _edit_document(path, lambda document: document["files"].pop(shard))

    with pytest.raises(mxft.FineTuneBundleError, match="complete set of its shards"):
        mxft.load_finetune_bundle(path)


def test_bundle_saves_are_byte_identical(tmp_path):
    mxft.save_finetune_bundle(tmp_path / "first", _stateful_bundle())
    mxft.save_finetune_bundle(tmp_path / "second", _stateful_bundle())

    for file in _files(tmp_path / "first"):
        assert (tmp_path / "first" / file).read_bytes() == (
            tmp_path / "second" / file
        ).read_bytes()


def test_bundle_without_state_arrays_writes_no_state_file(tmp_path):
    path = tmp_path / "bundle"
    bundle = replace(_stateful_bundle(), model_state={"updates": 3})

    mxft.save_finetune_bundle(path, bundle)

    assert _files(path) == ["adapter_config.json", "adapter_model.safetensors"]
    assert mxft.load_finetune_bundle(path).model_state == {"updates": 3}


def _flip_last_byte(file):
    data = bytearray(file.read_bytes())
    data[-1] ^= 0xFF
    file.write_bytes(bytes(data))


@pytest.mark.parametrize(
    "change",
    (
        pytest.param(
            lambda path, other: (path / "adapter_model.safetensors").write_bytes(
                (other / "adapter_model.safetensors").read_bytes()
            ),
            id="tensor-file-of-another-save",
        ),
        pytest.param(
            lambda path, other: _flip_last_byte(path / "state.safetensors"),
            id="corrupted-tensor-byte",
        ),
    ),
)
def test_bundle_rejects_tensor_files_its_document_did_not_record(tmp_path, change):
    mxft.save_finetune_bundle(tmp_path / "bundle", _stateful_bundle())
    mxft.save_finetune_bundle(tmp_path / "other", _stateful_bundle(scale=2.0))
    change(tmp_path / "bundle", tmp_path / "other")

    with pytest.raises(mxft.FineTuneBundleError, match="checksum mismatch"):
        mxft.load_finetune_bundle(tmp_path / "bundle")


@pytest.mark.parametrize(
    ("change", "message"),
    (
        pytest.param(
            lambda path: (path / "state.safetensors").unlink(),
            "holds the tensor files adapter_model.safetensors, but",
            id="missing-state-file",
        ),
        pytest.param(
            lambda path: (path / "adapter_model.safetensors").unlink(),
            "holds the tensor files state.safetensors, but",
            id="missing-tensor-file",
        ),
        pytest.param(
            lambda path: (path / "adapter_config.json").write_text(
                '{"format":"meristax.finetune.bundle","format":"other"}'
            ),
            "duplicate key 'format'",
            id="duplicate-json-key",
        ),
        pytest.param(
            lambda path: (path / "adapter_config.json").write_text(
                '{"format":"meristax.finetune.bundle","format_version":2}'
            ),
            "Upgrade Meristax",
            id="newer-format-version",
        ),
        pytest.param(
            lambda path: (path / "adapter_config.json").write_text(
                '{"format":"meristax.checkpoint","format_version":1}'
            ),
            "has format 'meristax.checkpoint'",
            id="other-format",
        ),
        pytest.param(
            lambda path: _edit_document(
                path, lambda document: document.pop("architecture_hash")
            ),
            r"is missing \['architecture_hash'\] and has unknown fields none",
            id="missing-field",
        ),
        pytest.param(
            lambda path: _edit_document(
                path, lambda document: document.update(adapter_config={})
            ),
            r"is missing nothing and has unknown fields \['adapter_config'\]",
            id="unknown-field",
        ),
        pytest.param(
            lambda path: _edit_document(
                path, lambda document: document.update(has_state=False)
            ),
            "has_state",
            id="has-state-disagrees-with-model-state",
        ),
        pytest.param(
            lambda path: _edit_document(
                path,
                lambda document: document.update(
                    metadata={"x": {"__meristax_finetune_tuple__": 5}}
                ),
            ),
            "Invalid array or tuple reference",
            id="malformed-tuple",
        ),
        pytest.param(
            lambda path: _edit_document(
                path, lambda document: document.update(lineage=5)
            ),
            "lineage must be a JSON object",
            id="malformed-lineage",
        ),
        pytest.param(
            lambda path: _edit_document(
                path, lambda document: document["files"].pop("state.safetensors")
            ),
            r"adapter_config.json lists adapter_model.safetensors\.",
            id="unlisted-tensor-file",
        ),
    ),
)
def test_bundle_reader_rejects_inconsistent_directories(tmp_path, change, message):
    path = tmp_path / "bundle"
    mxft.save_finetune_bundle(path, _stateful_bundle())
    change(path)

    with pytest.raises(mxft.FineTuneBundleError, match=message):
        mxft.load_finetune_bundle(path)


def test_bundle_reader_names_a_directory_without_a_bundle(tmp_path):
    with pytest.raises(FileNotFoundError, match="has no adapter_config.json"):
        mxft.load_finetune_bundle(tmp_path)


def test_bundle_reader_explains_that_archive_bundles_are_no_longer_read(tmp_path):
    archive = tmp_path / "delta.eqft"
    archive.write_bytes(b"archive")

    with pytest.raises(mxft.FineTuneBundleError, match=r"no longer reads the \.tar"):
        mxft.load_finetune_bundle(archive)


# The bundle stores two 8-byte delta arrays in one file and one 8-byte state
# array in another, so the count and total limits below pass for each file
# alone and fail only for the bundle as a whole.
@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("max_file_bytes", 1, r"CheckpointLimits\.max_file_bytes=1 "),
        ("max_metadata_bytes", 1, "1-byte size limit"),
        ("max_tensor_bytes", 4, r"CheckpointLimits\.max_tensor_bytes=4 "),
        ("max_tensor_count", 2, r"CheckpointLimits\.max_tensor_count=2 "),
        ("max_total_array_bytes", 20, r"CheckpointLimits\.max_total_array_bytes=20 "),
    ),
)
def test_bundle_reader_limits_precede_array_loading(
    tmp_path, monkeypatch, field, value, message
):
    path = tmp_path / "bundle"
    mxft.save_finetune_bundle(path, _stateful_bundle())
    monkeypatch.setattr(
        serialization,
        "read_tensors",
        lambda *args, **kwargs: pytest.fail("Array allocation started"),
    )

    with pytest.raises(mxft.FineTuneBundleError, match=message):
        mxft.load_finetune_bundle(
            path, limits=replace(CheckpointLimits(), **{field: value})
        )


def test_bundle_save_replaces_an_earlier_bundle_but_no_other_files(tmp_path):
    path = tmp_path / "bundle"
    mxft.save_finetune_bundle(path, _stateful_bundle())

    mxft.save_finetune_bundle(path, replace(_stateful_bundle(), model_state=None))

    assert _files(path) == ["adapter_config.json", "adapter_model.safetensors"]
    (path / "notes.txt").write_text("keep me")
    with pytest.raises(ValueError, match="notes.txt"):
        mxft.save_finetune_bundle(path, _stateful_bundle())
    assert (path / "notes.txt").read_text() == "keep me"
    (tmp_path / "file").write_text("keep me")
    with pytest.raises(ValueError, match="is not a directory"):
        mxft.save_finetune_bundle(tmp_path / "file", _stateful_bundle())


def test_failed_bundle_save_preserves_the_existing_bundle(tmp_path, monkeypatch):
    path = tmp_path / "bundle"
    mxft.save_finetune_bundle(path, _stateful_bundle())
    before = {file: (path / file).read_bytes() for file in _files(path)}

    def fail_write(*args, **kwargs):
        raise RuntimeError("write failed")

    monkeypatch.setattr(serialization, "write_safetensors", fail_write)
    with pytest.raises(RuntimeError, match="write failed"):
        mxft.save_finetune_bundle(path, _stateful_bundle(scale=2.0))

    assert {file: (path / file).read_bytes() for file in _files(path)} == before


@pytest.mark.parametrize(
    ("metadata", "message"),
    (
        ({"best_loss": float("nan")}, "metadata.best_loss is nan"),
        ({"run": {"__meristax_finetune_array__": "x"}}, "reserves to mark arrays"),
    ),
)
def test_bundle_rejects_metadata_it_could_not_read_back(tmp_path, metadata, message):
    bundle = mxft.FineTuneBundle(method="lora", metadata=metadata)

    with pytest.raises(ValueError, match=message):
        mxft.save_finetune_bundle(tmp_path / "bundle", bundle)
    assert not (tmp_path / "bundle").exists()


@pytest.mark.parametrize(
    ("edit", "message"),
    (
        pytest.param(
            lambda entry: entry.pop("alpha"),
            r"peft_config\.entries\.0 lacks the field 'alpha'",
            id="entry-field",
        ),
        pytest.param(
            lambda entry: entry["metadata"].pop("profile_id"),
            r"peft_config\.entries\.0\.metadata lacks the field 'profile_id'",
            id="nested-field",
        ),
    ),
)
def test_delta_missing_a_codec_field_raises_bundle_error(
    tmp_path, tiny_vision_transformer, edit, message
):
    model = mxft.apply_adalora(
        tiny_vision_transformer,
        mxft.AdaLoRAConfig(rank=2, target=PROJ),
        key=jr.PRNGKey(0),
    )
    path = tmp_path / "adalora"
    mxft.save_delta(model, path, spec=ADAPTERS_ONLY)
    _edit_document(path, lambda document: edit(document["peft_config"]["entries"][0]))

    with pytest.raises(mxft.FineTuneBundleError, match=message):
        mxft.load_delta(tiny_vision_transformer, path)


def test_delta_load_keeps_other_key_errors_as_they_are(
    tiny_vision_transformer, monkeypatch
):
    bundle = mxft.extract_lora_delta(_lora_model(tiny_vision_transformer))

    def broken(base_model, bundle):
        return {}["not a bundle field"]

    codecs = serialization._CODECS
    lora = replace(codecs["lora"], load=broken)
    monkeypatch.setattr(serialization, "_CODECS", {**codecs, "lora": lora})
    with pytest.raises(KeyError, match="not a bundle field"):
        mxft.load_delta(tiny_vision_transformer, bundle)


class _BatchNormNet(eqx.Module):
    proj: eqx.nn.Linear
    norm: eqx.nn.BatchNorm

    def __init__(self, key):
        self.proj = eqx.nn.Linear(4, 4, key=key)
        self.norm = eqx.nn.BatchNorm(4, axis_name="batch", mode="batch")

    def __call__(self, x, state):
        return self.norm(self.proj(x), state)


def _batch_call(model, x, state):
    return jax.vmap(model, axis_name="batch", in_axes=(0, None), out_axes=(0, None))(
        x, state
    )


def test_delta_keeps_the_eqx_state_of_a_stateful_model(tmp_path):
    base, state = eqx.nn.make_with_state(_BatchNormNet)(jr.PRNGKey(0))
    model = mxft.apply_lora(
        base,
        mxft.LoRAConfig(rank=2, target=mxft.TargetSpec(include=("proj.weight",))),
        key=jr.PRNGKey(1),
    )
    x = jr.normal(jr.PRNGKey(2), (8, 4))
    _, trained = _batch_call(model, x, state)
    path = tmp_path / "bundle"

    mxft.save_delta(model, path, base_model=base, model_state=trained)
    # Another process builds the base again, with StateIndex markers of its own.
    fresh_base, fresh_state = eqx.nn.make_with_state(_BatchNormNet)(jr.PRNGKey(0))
    loaded, restored = mxft.load_delta(fresh_base, path, state=fresh_state)

    assert (path / "state.safetensors").exists()
    for value, expected in zip(
        jax.tree.leaves(restored.tree_flatten()[0]),
        jax.tree.leaves(trained.tree_flatten()[0]),
        strict=True,
    ):
        np.testing.assert_array_equal(value, expected)
    inference = eqx.nn.inference_mode
    np.testing.assert_allclose(
        _batch_call(inference(loaded), x, restored)[0],
        _batch_call(inference(model), x, trained)[0],
        atol=1e-6,
    )
    with pytest.raises(TypeError, match=r"save_delta\(model, path, model_state="):
        mxft.save_finetune_bundle(
            tmp_path / "other",
            replace(mxft.load_finetune_bundle(path), model_state=trained),
        )


def test_delta_without_eqx_state_refuses_state(tmp_path, tiny_vision_transformer):
    path = tmp_path / "lora"
    mxft.save_delta(_lora_model(tiny_vision_transformer), path, spec=ADAPTERS_ONLY)
    _, state = eqx.nn.make_with_state(_BatchNormNet)(jr.PRNGKey(0))

    with pytest.raises(mxft.FineTuneBundleError, match="stores no eqx.nn.State"):
        mxft.load_delta(tiny_vision_transformer, path, state=state)


@pytest.mark.parametrize(
    ("value", "message"),
    (
        (jnp.ones((1,), jnp.complex64), "'delta_tree.value' has dtype complex64"),
        (jr.key(0), r"'delta_tree.value' is a typed PRNG key array.*key_data"),
    ),
)
def test_bundle_rejects_arrays_safetensors_cannot_store(tmp_path, value, message):
    bundle = mxft.FineTuneBundle(method="lora", delta_tree={"value": value})

    with pytest.raises(TypeError, match=message):
        mxft.save_finetune_bundle(tmp_path / "bundle", bundle)
    assert not (tmp_path / "bundle").exists()


class TestPushBundleToHub:
    def test_uploads_the_bundle_with_a_model_card(
        self, tmp_path, monkeypatch, tiny_vision_transformer
    ):
        hub = install_fake_hub(tmp_path, monkeypatch)
        model = _lora_model(tiny_vision_transformer)
        bundle = mxft.save_delta(
            model, tmp_path / "lora", base_model=tiny_vision_transformer
        )

        commit = mxft.push_bundle_to_hub(
            "alice/lora",
            bundle,
            base_model="RhizomeResearch/tiny",
            token="hf_test",
            card_metadata={"license": "apache-2.0", "tags": ["crops", "jax"]},
        )

        create, upload = hub.uploads
        assert commit == REVISION
        assert create["create_repo"] == "alice/lora"
        assert create["token"] == "hf_test"
        assert sorted(upload["files"]) == [
            "README.md",
            "adapter_config.json",
            "adapter_model.safetensors",
        ]
        assert (
            upload["files"]["adapter_config.json"]
            == (tmp_path / "lora" / "adapter_config.json").read_bytes()
        )
        card = upload["files"]["README.md"].decode()
        assert "library_name: meristax" in card
        assert "base_model: RhizomeResearch/tiny" in card
        assert "license: apache-2.0" in card
        assert "tags:\n- jax\n- equinox\n- meristax\n- lora\n- crops\n" in card
        assert 'meristax.from_pretrained("RhizomeResearch/tiny")' in card
        assert 'mxft.load_delta(base, snapshot_download("alice/lora"))' in card
        loaded = mxft.load_delta(tiny_vision_transformer, hub.repos["alice/lora"])
        x = jnp.ones((2, 3))
        assert jnp.allclose(loaded(x), model(x), atol=1e-6)

    def test_push_replaces_the_bundle_it_uploads_over(self, tmp_path, monkeypatch):
        hub = install_fake_hub(tmp_path, monkeypatch)
        mxft.save_finetune_bundle(tmp_path / "stateful", _stateful_bundle())

        mxft.push_bundle_to_hub("alice/bundle", tmp_path / "stateful")
        mxft.push_bundle_to_hub(
            "alice/bundle", replace(_stateful_bundle(), model_state=None)
        )

        assert _files(hub.repos["alice/bundle"]) == [
            "README.md",
            "adapter_config.json",
            "adapter_model.safetensors",
        ]

    def test_pushing_a_saved_bundle_uploads_its_files_without_reading_arrays(
        self, tmp_path, monkeypatch
    ):
        hub = install_fake_hub(tmp_path, monkeypatch)
        path = tmp_path / "bundle"
        mxft.save_finetune_bundle(path, _stateful_bundle())
        monkeypatch.setattr(
            serialization, "read_tensors", lambda *_, **__: pytest.fail("array read")
        )

        mxft.push_bundle_to_hub("alice/bundle", path)

        files = hub.uploads[-1]["files"]
        assert {file: files[file] for file in _files(path)} == {
            file: (path / file).read_bytes() for file in _files(path)
        }

    def test_subfolder_upload_has_no_card(self, tmp_path, monkeypatch):
        hub = install_fake_hub(tmp_path, monkeypatch)

        mxft.push_bundle_to_hub("alice/bundles", _stateful_bundle(), subfolder="a")

        assert sorted(hub.uploads[-1]["files"]) == [
            "a/adapter_config.json",
            "a/adapter_model.safetensors",
            "a/state.safetensors",
        ]
        with pytest.raises(
            ValueError, match="^base_model= set the repository's root README.md"
        ):
            mxft.push_bundle_to_hub(
                "alice/bundles",
                _stateful_bundle(),
                subfolder="a",
                base_model="RhizomeResearch/tiny",
            )

    def test_refuses_a_saved_bundle_that_changed_after_its_save(
        self, tmp_path, monkeypatch
    ):
        hub = install_fake_hub(tmp_path, monkeypatch)
        path = tmp_path / "bundle"
        mxft.save_finetune_bundle(path, _stateful_bundle())
        _flip_last_byte(path / "state.safetensors")

        with pytest.raises(ValueError, match="state.safetensors .*changed after"):
            mxft.push_bundle_to_hub("alice/bundle", path)
        assert hub.uploads == []

    def test_pushes_sharded_bundles_and_removes_stale_shards(
        self, tmp_path, monkeypatch
    ):
        hub = install_fake_hub(tmp_path, monkeypatch)
        sharded = tmp_path / "sharded"
        mxft.save_finetune_bundle(sharded, _stateful_bundle(), max_shard_bytes=8)

        mxft.push_bundle_to_hub("alice/bundle", sharded)
        assert _files(hub.repos["alice/bundle"]) == ["README.md", *_files(sharded)]
        mxft.push_bundle_to_hub("alice/bundle", _stateful_bundle())

        assert _files(hub.repos["alice/bundle"]) == [
            "README.md",
            "adapter_config.json",
            "adapter_model.safetensors",
            "state.safetensors",
        ]

    def test_a_config_json_of_another_library_does_not_block_a_bundle(
        self, tmp_path, monkeypatch
    ):
        hub = install_fake_hub(tmp_path, monkeypatch)
        hub.create_commit(
            "alice/mixed",
            [huggingface_hub.CommitOperationAdd("config.json", b"{}")],
            "transformers model",
        )

        mxft.push_bundle_to_hub("alice/mixed", _stateful_bundle())

        assert "config.json" in _files(hub.repos["alice/mixed"])

    def test_a_bundle_and_a_model_checkpoint_never_share_a_folder(
        self, tmp_path, monkeypatch
    ):
        hub = install_fake_hub(tmp_path, monkeypatch)
        model = eqx.nn.Linear(2, 2, key=jr.PRNGKey(0))
        push_to_hub("alice/model", model, {"in_features": 2})
        mxft.push_bundle_to_hub("alice/bundle", _stateful_bundle())
        before = {repo: _files(root) for repo, root in hub.repos.items()}
        calls = len(hub.uploads)

        with pytest.raises(ValueError, match="holds a Meristax checkpoint"):
            mxft.push_bundle_to_hub("alice/model", _stateful_bundle())
        with pytest.raises(ValueError, match="holds a fine-tuning bundle"):
            push_to_hub("alice/bundle", model, {"in_features": 2})

        assert {repo: _files(root) for repo, root in hub.repos.items()} == before
        # Refused before creating or committing anything.
        assert len(hub.uploads) == calls
        mxft.push_bundle_to_hub("alice/model", _stateful_bundle(), subfolder="lora")
        assert _files(hub.repos["alice/model"] / "lora") == [
            "adapter_config.json",
            "adapter_model.safetensors",
            "state.safetensors",
        ]


def test_bundle_schema_version_is_validated(tmp_path):
    path = tmp_path / "bad"
    bundle = mxft.FineTuneBundle(method="lora", schema_version=999)

    with pytest.raises(mxft.FineTuneBundleError, match="schema_version"):
        mxft.save_finetune_bundle(path, bundle)


def test_lora_bundle_missing_path_raises_bundle_error(
    tmp_path, tiny_vision_transformer
):
    model = _lora_model(tiny_vision_transformer)
    path = tmp_path / "lora"
    bundle = mxft.save_delta(model, path, base_model=tiny_vision_transformer)
    entries = [dict(entry) for entry in bundle.adapter_config["entries"]]
    entries[0]["path"] = "blocks.99.attn.proj"
    bad_bundle = replace(bundle, adapter_config={"entries": entries})

    with pytest.raises(mxft.FineTuneBundleError, match="logical-ID table mismatch"):
        mxft.load_delta(tiny_vision_transformer, bad_bundle)
