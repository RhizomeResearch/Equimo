"""FineTuneBundle serialization metadata tests."""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import tarfile
from dataclasses import replace

import jax
import jax.numpy as jnp
import jax.random as jr
import lz4.frame
import pytest

import meristax.finetune as mxft
from meristax.finetune import serialization
from meristax.serialization import CheckpointLimits

LORA_PROJ = mxft.LoRAConfig(
    rank=2,
    alpha=4.0,
    target=mxft.TargetSpec(tags_any=("attention.proj",)),
)
# Declares that only adapters were trained, so save_delta can infer the base
# checkpoint from the model itself instead of needing base_model.
ADAPTERS_ONLY = mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False)


def _lora_model(base):
    return mxft.apply_lora(base, LORA_PROJ, key=jr.PRNGKey(0))


def _read_archive(path):
    with (
        lz4.frame.open(path, "rb") as archive,
        tarfile.open(fileobj=archive, mode="r") as tar,
    ):
        return {
            member.name: tar.extractfile(member).read() for member in tar.getmembers()
        }


def _write_archive(path, members):
    with (
        lz4.frame.open(path, "wb") as archive,
        tarfile.open(fileobj=archive, mode="w") as tar,
    ):
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))


def test_finetune_bundle_has_required_lora_metadata(tmp_path, tiny_vision_transformer):
    model = _lora_model(tiny_vision_transformer)

    bundle = mxft.save_delta(model, tmp_path / "lora.eqft", spec=ADAPTERS_ONLY)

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
        tmp_path / "delta.eqft",
        base_model=tiny_vision_transformer,
        spec=WITH_HEAD,
        method=method,
    )

    assert bundle.metadata["trainable_params"] == expected
    assert bundle.metadata["trainable_fraction"] == pytest.approx(
        expected / bundle.metadata["total_params"]
    )
    loaded = mxft.load_finetune_bundle(tmp_path / "delta.eqft")
    assert loaded.metadata["trainable_params"] == expected


def test_lora_delta_bundle_roundtrip(tmp_path, tiny_vision_transformer):
    model = _lora_model(tiny_vision_transformer)
    path = tmp_path / "lora.eqft"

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
    path = tmp_path / "stateful-lora.eqft"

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
    path = tmp_path / "recalibrate-lora.eqft"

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
    path = tmp_path / "lora.eqft"
    bundle = mxft.save_delta(model, path, spec=ADAPTERS_ONLY)
    different_base = tiny_vision_transformer.__class__(key=jr.PRNGKey(123))

    assert bundle.base_checkpoint_id.startswith("sha256:")
    with pytest.raises(mxft.FineTuneBundleError, match="base checkpoint mismatch"):
        mxft.load_delta(different_base, path)


def test_delta_file_is_pickle_free_archive(tmp_path, tiny_vision_transformer):
    model = _lora_model(tiny_vision_transformer)
    path = tmp_path / "lora.eqft"

    mxft.save_delta(model, path, base_model=tiny_vision_transformer)

    with (
        lz4.frame.open(path, "rb") as archive,
        tarfile.open(fileobj=archive, mode="r") as tar,
    ):
        assert set(tar.getnames()) == {"manifest.json", "arrays.eqx"}
        manifest_file = tar.extractfile("manifest.json")
        arrays_file = tar.extractfile("arrays.eqx")
        assert manifest_file is not None
        assert arrays_file is not None
        manifest = json.loads(manifest_file.read().decode())
        arrays = arrays_file.read()

    assert manifest["format"] == "meristax.finetune.bundle"
    assert manifest["bundle"]["method"] == "lora"
    assert manifest["arrays_sha256"] == hashlib.sha256(arrays).hexdigest()
    with path.open("rb") as handle, pytest.raises(pickle.UnpicklingError):
        pickle.load(handle)


def test_bundle_rejects_corrupted_arrays(tmp_path):
    path = tmp_path / "bundle.eqft"
    bundle = mxft.FineTuneBundle(method="lora", delta_tree={"value": jnp.ones((1,))})
    mxft.save_finetune_bundle(path, bundle)
    members = _read_archive(path)
    arrays = bytearray(members["arrays.eqx"])
    arrays[-1] ^= 1
    members["arrays.eqx"] = bytes(arrays)
    _write_archive(path, members)

    with pytest.raises(mxft.FineTuneBundleError, match="checksum mismatch"):
        mxft.load_finetune_bundle(path)


def test_bundle_rejects_oversized_arrays_member(tmp_path, monkeypatch):
    path = tmp_path / "bundle.eqft"
    bundle = mxft.FineTuneBundle(method="lora", delta_tree={"value": jnp.ones((1,))})
    mxft.save_finetune_bundle(path, bundle)
    monkeypatch.setattr(serialization, "_MAX_ARRAY_BYTES", 1)

    with pytest.raises(mxft.FineTuneBundleError, match="size limit"):
        mxft.load_finetune_bundle(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("max_archive_bytes", 1, "compressed byte limit"),
        ("max_expanded_bytes", 1, "expanded byte limit"),
        ("max_member_count", 1, "member count"),
        ("max_tensor_count", 1, "count"),
        ("max_total_array_bytes", 1, "allocation"),
    ),
)
def test_bundle_reader_limits_precede_array_loading(
    tmp_path, monkeypatch, field, value, message
):
    path = tmp_path / "bundle.eqft"
    bundle = mxft.FineTuneBundle(
        method="lora",
        delta_tree={"first": jnp.ones((2,)), "second": jnp.ones((2,))},
    )
    mxft.save_finetune_bundle(path, bundle)
    monkeypatch.setattr(
        serialization.eqx,
        "tree_deserialise_leaves",
        lambda *args, **kwargs: pytest.fail("Array allocation started"),
    )
    with pytest.raises(mxft.FineTuneBundleError, match=message):
        mxft.load_finetune_bundle(
            path,
            limits=replace(CheckpointLimits(), **{field: value}),
        )


def test_bundle_rejects_duplicate_manifest_keys(tmp_path):
    path = tmp_path / "bundle.eqft"
    mxft.save_finetune_bundle(
        path,
        mxft.FineTuneBundle(method="lora", delta_tree={"value": jnp.ones((1,))}),
    )
    members = _read_archive(path)
    members["manifest.json"] = (
        b'{"format":"meristax.finetune.bundle","format":"meristax.finetune.bundle"}'
    )
    _write_archive(path, members)
    with pytest.raises(mxft.FineTuneBundleError, match="Duplicate manifest key"):
        mxft.load_finetune_bundle(path)


def test_failed_bundle_save_preserves_existing_file(tmp_path, monkeypatch):
    path = tmp_path / "bundle.eqft"
    path.write_bytes(b"existing bundle")

    def fail_serialization(*args, **kwargs):
        raise RuntimeError("serialization failed")

    monkeypatch.setattr(serialization.eqx, "tree_serialise_leaves", fail_serialization)
    with pytest.raises(RuntimeError, match="serialization failed"):
        mxft.save_finetune_bundle(path, mxft.FineTuneBundle(method="lora"))

    assert path.read_bytes() == b"existing bundle"


def test_bundle_schema_version_is_validated(tmp_path):
    path = tmp_path / "bad.eqft"
    bundle = mxft.FineTuneBundle(method="lora", schema_version=999)

    with pytest.raises(mxft.FineTuneBundleError, match="schema_version"):
        mxft.save_finetune_bundle(path, bundle)


def test_lora_bundle_missing_path_raises_bundle_error(
    tmp_path, tiny_vision_transformer
):
    model = _lora_model(tiny_vision_transformer)
    path = tmp_path / "lora.eqft"
    bundle = mxft.save_delta(model, path, base_model=tiny_vision_transformer)
    entries = [dict(entry) for entry in bundle.adapter_config["entries"]]
    entries[0]["path"] = "blocks.99.attn.proj"
    bad_bundle = replace(bundle, adapter_config={"entries": entries})

    with pytest.raises(mxft.FineTuneBundleError, match="logical-ID table mismatch"):
        mxft.load_delta(tiny_vision_transformer, bad_bundle)
