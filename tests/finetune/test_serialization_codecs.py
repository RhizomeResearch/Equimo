"""Behavior matrix for the private fine-tuning serialization codecs."""

from __future__ import annotations

import json
import tarfile
from dataclasses import replace
from typing import get_args

import jax
import jax.numpy as jnp
import jax.random as jr
import lz4.frame
import pytest

import meristax.finetune as mxft
from meristax.finetune import serialization
from meristax.finetune._serialization_codecs import build_codec_registry
from meristax.finetune.peft import PEFTConfig
from meristax.finetune.peft.lora import architecture_hash
from support.pathlike import FsPath

METHODS = (
    "lora",
    "dora",
    "adapter",
    "prompt",
    "prefix",
    "scale_shift",
    "ia3",
    "vera",
)


def _apply_method(method, base_model):
    target = mxft.TargetSpec(tags_any=("attention.proj",))
    if method == "lora":
        return mxft.apply_lora(
            base_model,
            mxft.LoRAConfig(rank=2, alpha=4.0, target=target),
            key=jr.PRNGKey(0),
        )
    if method == "dora":
        return mxft.apply_dora(
            base_model,
            mxft.DoRAConfig(rank=2, alpha=4.0, target=target),
            key=jr.PRNGKey(0),
        )
    if method == "adapter":
        return mxft.apply_adapters(
            base_model,
            mxft.AdapterConfig(bottleneck=2),
            key=jr.PRNGKey(0),
        )
    if method == "prompt":
        return mxft.apply_prompts(
            base_model,
            mxft.PromptConfig(num_tokens=2),
            key=jr.PRNGKey(0),
        )
    if method == "prefix":
        return mxft.apply_prefixes(
            base_model,
            mxft.PrefixConfig(num_prefix_tokens=2),
            key=jr.PRNGKey(0),
        )
    if method == "scale_shift":
        return mxft.apply_scale_shift(
            base_model,
            mxft.ScaleShiftConfig(
                target=mxft.TargetSpec(include=("*.norm",)),
            ),
        )
    if method == "ia3":
        return mxft.apply_ia3(base_model, mxft.IA3Config(target=target))
    if method == "vera":
        return mxft.apply_vera(
            base_model,
            mxft.VeRAConfig(rank=2, target=target),
            key=jr.PRNGKey(0),
        )
    raise AssertionError(f"Missing test factory for {method!r}.")


def test_codec_registry_is_closed_complete_and_config_aligned():
    assert tuple(serialization._CODECS) == METHODS
    assert {
        config_type
        for codec in serialization._CODECS.values()
        for config_type in codec.config_types
    } == set(get_args(PEFTConfig))

    codec = serialization._CODECS["lora"]
    with pytest.raises(ValueError, match="Duplicate delta codec method 'lora'"):
        build_codec_registry((codec, replace(codec, extract=codec.extract)))
    with pytest.raises(TypeError):
        serialization._CODECS["other"] = codec


def test_unsupported_method_errors_remain_stable(
    tmp_path,
    tiny_vision_transformer,
):
    with pytest.raises(
        ValueError,
        match=(
            "^Unsupported delta method 'other'; currently 'lora', 'dora', "
            "'adapter', 'prompt', 'prefix', 'scale_shift', 'ia3', or 'vera'\\.$"
        ),
    ):
        mxft.save_delta(tiny_vision_transformer, tmp_path / "bad.eqft", method="other")

    bundle = mxft.FineTuneBundle(method="other", schema_version=1)
    with pytest.raises(
        mxft.FineTuneBundleError,
        match="^Unsupported delta method 'other'\\.$",
    ):
        mxft.load_delta(tiny_vision_transformer, bundle)


@pytest.mark.parametrize(
    ("method", "mergeable"),
    (
        ("lora", True),
        ("dora", True),
        ("adapter", False),
        ("prompt", False),
        ("prefix", False),
        ("scale_shift", True),
        ("ia3", True),
        ("vera", True),
    ),
)
def test_codec_schema1_roundtrip_behavior_matrix(
    method,
    mergeable,
    tmp_path,
    tiny_vision_transformer,
):
    model = _apply_method(method, tiny_vision_transformer)
    codec = serialization._CODECS[method]

    extracted = codec.extract(model)
    stripped = codec.strip_to_base(model)
    assert extracted.method == method
    assert extracted.schema_version == 1
    assert extracted.architecture_hash == architecture_hash(stripped)
    assert codec.can_infer_exact_base_checkpoint(model) is True
    assert codec.is_mergeable(extracted) is mergeable
    assert codec.is_merged(extracted) is False
    entries = extracted.adapter_config.get("entries", ())
    if entries:
        changed_entries = [dict(entry) for entry in entries]
        changed_entries[0]["merged"] = True
        changed_entries[0]["mergeable"] = False
        changed = replace(
            extracted,
            adapter_config={**extracted.adapter_config, "entries": changed_entries},
        )
        assert codec.is_merged(changed) is True
        assert codec.is_mergeable(changed) is (method == "dora")

    path = tmp_path / f"{method}.eqft"
    adapters_only = mxft.TrainableSpec(
        mode="peft", method_name=method, train_head=False
    )
    saved = mxft.save_delta(model, path, spec=adapters_only, method=method)
    loaded_bundle = mxft.load_finetune_bundle(path)
    loaded_model = mxft.load_delta(tiny_vision_transformer, path)

    assert saved.schema_version == 1
    assert saved.base_checkpoint_id == serialization._checkpoint_hash(stripped)
    assert loaded_bundle.method == method
    assert loaded_bundle.schema_version == 1
    assert codec.extract(loaded_model).method == method
    assert jnp.allclose(
        loaded_model(jnp.ones((2, 3))),
        model(jnp.ones((2, 3))),
        atol=1e-6,
    )

    with (
        lz4.frame.open(path, "rb") as archive,
        tarfile.open(fileobj=archive, mode="r") as tar,
    ):
        assert set(tar.getnames()) == {"manifest.json", "arrays.eqx"}
        manifest_file = tar.extractfile("manifest.json")
        assert manifest_file is not None
        manifest = json.loads(manifest_file.read().decode())
    assert manifest["format"] == "meristax.finetune.bundle"
    assert manifest["format_version"] == 1
    assert manifest["bundle"]["method"] == method
    assert manifest["bundle"]["schema_version"] == 1


@pytest.mark.parametrize("method", METHODS)
def test_save_delta_with_base_model_and_no_spec_roundtrips_every_method(
    method,
    tmp_path,
    tiny_vision_transformer,
):
    adapted = _apply_method(method, tiny_vision_transformer)
    plan = mxft.prepare_finetune(
        adapted,
        trainable=mxft.TrainableSpec(mode="peft", method_name=method, train_head=False),
    )
    x = jnp.ones((2, 3))

    def loss(trainable):
        return jnp.sum(plan.combine(trainable)(x) ** 2)

    # A real optimizer step leaves caches derived from adapter parameters (such
    # as PrefixAttention.state) stale in the stored tree; they must not be
    # reported as unselected base-leaf changes.
    grads = jax.grad(loss)(plan.trainable)
    trained = plan.combine(
        jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, plan.trainable, grads)
    )
    path = tmp_path / f"{method}.eqft"

    mxft.save_delta(trained, path, base_model=tiny_vision_transformer, method=method)
    loaded = mxft.load_delta(tiny_vision_transformer, path)

    assert jnp.allclose(loaded(x), trained(x), atol=1e-6)


def test_save_delta_accepts_os_pathlike(tmp_path, tiny_vision_transformer):
    model = _apply_method("lora", tiny_vision_transformer)
    path = tmp_path / "lora.eqft"

    mxft.save_delta(model, FsPath(path), base_model=tiny_vision_transformer)
    loaded = mxft.load_finetune_bundle(FsPath(path))

    assert path.is_file()
    assert loaded.method == "lora"


@pytest.mark.parametrize("method", METHODS)
def test_codec_malformed_entry_error_matrix(method, tiny_vision_transformer):
    model = _apply_method(method, tiny_vision_transformer)
    codec = serialization._CODECS[method]
    bundle = codec.extract(model)
    adapter_config = dict(bundle.adapter_config)
    if method == "prompt":
        del adapter_config["prompts"]
        expected_error = KeyError
        expected_message = "prompts"
    elif method == "prefix":
        del adapter_config["prefixes"]
        expected_error = KeyError
        expected_message = "prefixes"
    else:
        entries = [dict(entry) for entry in adapter_config["entries"]]
        entries[0]["path"] = "missing.path"
        adapter_config["entries"] = entries
        expected_error = mxft.FineTuneBundleError
        expected_message = "no matching leaf"
    malformed = replace(bundle, adapter_config=adapter_config)

    with pytest.raises(expected_error, match=expected_message):
        codec.load(tiny_vision_transformer, malformed)


def test_lora_codec_preserves_inexact_base_checkpoint_rule(
    tmp_path,
    tiny_vision_transformer,
):
    model = mxft.apply_lora(
        tiny_vision_transformer,
        mxft.PiSSAConfig(
            rank=2,
            target=mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0),
        ),
        key=jr.PRNGKey(0),
    )
    codec = serialization._CODECS["lora"]

    assert codec.can_infer_exact_base_checkpoint(model) is False
    bundle = mxft.save_delta(
        model,
        tmp_path / "pissa.eqft",
        spec=mxft.TrainableSpec(mode="peft", train_head=False),
    )
    assert bundle.base_checkpoint_id is None


FEATURE_SPECS = (
    mxft.FeatureSpec("features", "BNC", "all", None, normalize="none"),
    mxft.FeatureSpec("forward_features", "BNC", "all", "native", normalize="l2"),
    mxft.FeatureSpec("features", "BNC", "all", "cls", normalize="standardize"),
    mxft.FeatureSpec("features", "BNC", "all", "cls_patch_mean"),
    mxft.FeatureSpec("features", "BCHW", "all", "global_avg"),
    mxft.FeatureSpec(
        "features",
        "BTC",
        "all",
        "mean_token",
        mask_field="padding_mask",
        preprocessing_fingerprint="sha256:preprocessing",
    ),
    mxft.FeatureSpec(
        "features", "BNC", "patches", "mean_patch", exclude_prompt_tokens=False
    ),
    mxft.FeatureSpec("features", "BCT", "frames", "mean_frame"),
    mxft.FeatureSpec("features", "BTC", "all", "attention"),
    mxft.FeatureSpec("features", "BCHW", "all", "gem"),
    mxft.FeatureSpec("features", "BTC", "all", "last_token", mask_field="padding_mask"),
    mxft.FeatureSpec("features", "BTC", "cls", None),
    mxft.FeatureSpec(
        "features",
        "BTC",
        "last_valid",
        None,
        mask_field="padding_mask",
        layer_aggregation={"method": "last"},
    ),
    mxft.FeatureSpec(
        "intermediate_features",
        "BTC",
        "all",
        "mean_token",
        layer_aggregation={"method": "mean"},
    ),
    mxft.FeatureSpec(
        "intermediate_features",
        "BC",
        "all",
        None,
        layer_aggregation={"method": "concat"},
    ),
    mxft.FeatureSpec(
        "intermediate_features",
        "BNC",
        "patches",
        None,
        layer_aggregation={"method": "separate"},
        endpoint_options={"indices": (2, 5, 8, 11), "apply_norm": True},
        return_metadata=True,
    ),
)


@pytest.mark.parametrize("feature_spec", FEATURE_SPECS)
def test_feature_spec_codec_roundtrips_supported_contract(feature_spec, tmp_path):
    path = tmp_path / "feature-spec.eqft"
    bundle = mxft.FineTuneBundle(method="lora", feature_spec=feature_spec)

    mxft.save_finetune_bundle(path, bundle)
    loaded = mxft.load_finetune_bundle(path)

    assert loaded.feature_spec == feature_spec


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda payload: payload.update(version=999), "codec version"),
        (lambda payload: payload["value"].update(unknown=True), "unknown"),
        (
            lambda payload: payload["value"].update(output_layout="BXYZ"),
            "output_layout",
        ),
    ),
)
def test_feature_spec_codec_rejects_unknown_versions_fields_and_values(
    mutation, message
):
    payload = serialization._feature_spec_to_payload(FEATURE_SPECS[0])
    mutation(payload)

    with pytest.raises(mxft.FineTuneBundleError, match=message):
        serialization._feature_spec_from_payload(payload)


def test_feature_spec_codec_reads_version_1_with_new_defaults():
    original = mxft.FeatureSpec(
        "features",
        "BNC",
        "patches",
        "mean_patch",
        preprocessing_fingerprint="sha256:legacy",
    )
    payload = serialization._feature_spec_to_payload(original)
    payload["version"] = 1
    del payload["value"]["endpoint_options"]
    del payload["value"]["return_metadata"]

    restored = serialization._feature_spec_from_payload(payload)

    assert restored == original
    assert restored.endpoint_options is None
    assert restored.return_metadata is False


def test_save_delta_carries_feature_spec_and_preprocessing_lineage(
    tmp_path, tiny_vision_transformer
):
    model = mxft.apply_lora(
        tiny_vision_transformer,
        mxft.LoRAConfig(
            rank=2,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    feature_spec = mxft.FeatureSpec(
        "features",
        "BNC",
        "all",
        "cls",
        preprocessing_fingerprint="sha256:preprocessing",
    )

    saved = mxft.save_delta(
        model,
        tmp_path / "with-feature-spec.eqft",
        base_model=tiny_vision_transformer,
        feature_spec=feature_spec,
    )
    loaded = mxft.load_finetune_bundle(tmp_path / "with-feature-spec.eqft")

    assert saved.feature_spec == feature_spec
    assert loaded.feature_spec == feature_spec
    assert loaded.lineage.preprocessing_fingerprint == "sha256:preprocessing"


def test_feature_spec_codec_rejects_lineage_fingerprint_mismatch(tmp_path):
    feature_spec = mxft.FeatureSpec(
        "features",
        "BC",
        "all",
        None,
        preprocessing_fingerprint="sha256:features",
    )
    bundle = mxft.FineTuneBundle(
        method="lora",
        feature_spec=feature_spec,
        lineage=mxft.ModelLineage(preprocessing_fingerprint="sha256:lineage"),
    )

    with pytest.raises(mxft.FineTuneBundleError, match="bundle lineage"):
        mxft.save_finetune_bundle(tmp_path / "mismatch.eqft", bundle)
