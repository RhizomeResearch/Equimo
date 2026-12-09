"""Fine-tuning delta serialization."""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
import tempfile
import warnings
from collections.abc import Callable, Mapping
from dataclasses import replace
from importlib import metadata as package_metadata
from pathlib import Path
from typing import Any, BinaryIO, cast, get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lz4.frame
import numpy as np

from meristax._checkpoint_limits import (
    CheckpointLimits,
    LimitedReader,
    array_template,
    resolve_limits,
    scan_array_stream,
)
from meristax._io import (
    atomic_file,
    copy_limited,
    read_limited,
    sha256_file,
    sha256_stream,
    validate_sha256,
)
from meristax._legacy_layouts import is_legacy_stored_leaf

from ._serialization_codecs import (
    DeltaCodec,
    build_codec_registry,
    supported_methods_text,
)
from ._typing import Path as TreePath
from ._typing import PyTree
from .config import (
    CalibrationArtifact,
    FeatureSpec,
    FineTuneBundle,
    FineTuneBundleError,
    FineTunePlan,
    ModelLineage,
    TargetSpec,
    TrainableSpec,
)
from .masks import NEVER_TRAINABLE_TAGS, resolve_trainable_paths
from .paths import iter_param_leaves, key_path_to_path, path_to_str, str_to_path
from .peft import PEFTConfig
from .peft._common import (
    segments_from_entries,
    segments_to_entries,
    target_spec_to_dict,
)
from .peft._compat import (
    bundle_get_path as _bundle_get_path,
)
from .peft._compat import (
    hash_inexact_pytree,
    hash_json,
)
from .peft._compat import (
    linear_from_state as _linear_from_state,
)
from .peft._compat import (
    linear_state as _linear_state,
)
from .peft.adapters import (
    AdapterConfig,
    OrthogonalAdapterConfig,
    extract_adapter_delta,
    load_adapter_delta,
    strip_adapters,
)
from .peft.base import get_path
from .peft.base import iter_wrappers as _iter_wrappers
from .peft.dora import DoRAConfig, DoRALinear, DoRAMergedLinear
from .peft.ia3 import IA3Config, IA3Linear, _ia3_dim
from .peft.lora import (
    FourierFTConfig,
    LoRAConfig,
    architecture_hash,
    extract_lora_delta,
    iter_adalora_modules,
    iter_fourierft_modules,
    iter_lora_fa_modules,
    iter_lora_modules,
    iter_randlora_modules,
    load_lora_delta,
    matches_architecture_hash,
    merge_lora,
    strip_lora,
)
from .peft.prefix import (
    PrefixConfig,
    PrefixProjection,
    PrefixTunedModel,
    strip_prefixes,
)
from .peft.prompts import (
    PromptConfig,
    PromptedModel,
    PTuningV2Config,
    SoftPromptConfig,
    VPTDeepConfig,
    VPTShallowConfig,
)
from .peft.scale_shift import (
    ScaleShift,
    ScaleShiftConfig,
    ScaleShiftWrapper,
    _infer_output_dim,
)
from .peft.vera import VeRAConfig, VeRALinear, strip_vera
from .tags import Tagger, iter_param_infos

_FORMAT = "meristax.finetune.bundle"
_FORMAT_VERSION = 1
_ARRAY_MARKER = "__meristax_finetune_array__"
_TUPLE_MARKER = "__meristax_finetune_tuple__"
_FEATURE_SPEC_CODEC = "meristax.finetune.FeatureSpec"
_FEATURE_SPEC_CODEC_VERSION = 2
_CALIBRATION_FORMAT = "meristax.finetune.calibration"
_CALIBRATION_FORMAT_VERSION = 1
_ARCHIVE_MEMBERS = frozenset(("manifest.json", "arrays.eqx"))
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_MAX_ARRAY_BYTES = 64 * 1024 * 1024 * 1024
_SPOOL_MEMORY_BYTES = 64 * 1024 * 1024


def _reader_limits(limits: CheckpointLimits | None) -> CheckpointLimits:
    return resolve_limits(
        limits,
        max_metadata_bytes=_MAX_MANIFEST_BYTES,
        max_member_bytes=_MAX_ARRAY_BYTES,
    )


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise FineTuneBundleError(f"Duplicate manifest key {key!r}.")
        result[key] = value
    return result


def _scan_bundle_arrays(
    stream: BinaryIO, template: dict[str, Any], limits: CheckpointLimits
) -> None:
    try:
        scan_array_stream(
            stream, limits, expected=array_template(jtu.tree_leaves(template))
        )
    except ValueError as error:
        raise FineTuneBundleError(str(error)) from error


def save_delta(
    model: PyTree,
    path: str | os.PathLike[str],
    *,
    base_model: PyTree | None = None,
    spec: Any | None = None,
    method: str = "lora",
    metadata: dict[str, Any] | None = None,
    model_state: Any | None = None,
    recalibration_required: bool | None = None,
    feature_spec: FeatureSpec | None = None,
    tagger: Tagger | None = None,
) -> FineTuneBundle:
    """Save a method delta bundle and return the saved bundle.

    The method's adapter parameters are always saved. *spec* selects which
    non-adapter leaves (head, norms, biases, trained base weights) are also
    persisted as differences from *base_model*: a ``FineTunePlan`` selects
    the leaves of its ``trainable_mask``, as resolved when it was prepared
    (custom tagger included), and a ``TrainableSpec`` is resolved with
    *tagger*, which must then be the tagger the model was trained with. With
    *base_model* but without *spec*, only adapter parameters and wrapper bases
    built with ``train_base=True`` are selected.
    With *base_model*, a leaf that differs from it but that *spec* does not
    select raises ``ValueError`` instead of being dropped. Without
    *base_model*, a trained head, norm, or bias cannot be told apart from an
    untouched one, so *spec* must be the ``FineTunePlan`` or
    ``TrainableSpec`` the model was trained with and must select only adapter
    parameters; otherwise ``ValueError`` is raised instead of silently
    storing adapters only. Pass
    ``TrainableSpec(mode="peft", method_name=method, train_head=False)`` to
    store adapters only deliberately. Optimizers remain external.
    ``model_state`` must be a bundle-serializable snapshot when supplied;
    otherwise use ``recalibration_required=True`` for exports whose
    state must be recalibrated before evaluation.
    """

    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("save_delta path must be a str or os.PathLike.")
    resolved_base_model = base_model
    resolved_spec = spec

    codec = _codec_for_save(method)
    bundle = codec.extract(model)
    if resolved_base_model is not None:
        bundle = _capture_trainable_delta(
            bundle,
            model,
            resolved_base_model,
            resolved_spec,
            codec=codec,
            tagger=tagger,
        )
    else:
        _require_base_for_unrepresented_trainables(
            model, resolved_spec, codec, tagger=tagger
        )

    bundle = _enrich_bundle(
        bundle,
        model,
        base_model=resolved_base_model,
        spec=resolved_spec,
        feature_spec=feature_spec,
        user_metadata=metadata,
        model_state=model_state,
        recalibration_required=recalibration_required,
        tagger=tagger,
    )
    save_finetune_bundle(path, bundle)
    return bundle


def load_delta(
    base_model: PyTree,
    path_or_bundle: str | os.PathLike[str] | FineTuneBundle,
    *,
    limits: CheckpointLimits | None = None,
) -> PyTree:
    """Load a delta bundle into a compatible base model.

    ``limits`` bounds archive members and tensor allocation for file inputs.
    """

    bundle = (
        path_or_bundle
        if isinstance(path_or_bundle, FineTuneBundle)
        else _read_bundle(path_or_bundle, limits=limits)
    )
    _check_schema(bundle)
    _check_base_checkpoint(base_model, bundle)
    _check_bundle_lineage_consistency(bundle)
    model = _codec_for_load(bundle.method).load(base_model, bundle)
    return _apply_trainable_delta(model, bundle)


def save_finetune_bundle(
    path: str | os.PathLike[str], bundle: FineTuneBundle
) -> FineTuneBundle:
    """Write a ``FineTuneBundle`` to disk and return it."""

    _check_schema(bundle)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    manifest, arrays = _bundle_to_manifest(bundle)
    _write_archive(path, manifest, arrays)
    return bundle


def save_calibration_artifacts(
    path: str | os.PathLike[str],
    artifacts: Mapping[str, CalibrationArtifact],
) -> dict[str, CalibrationArtifact]:
    """Write a validated set of calibration artifacts using the safe array codec."""

    from .calibration import validate_calibration_artifacts

    validate_calibration_artifacts(artifacts)
    resolved = dict(artifacts)
    arrays: dict[str, Any] = {}
    payload = {
        logical_id: {
            "kind": artifact.kind,
            "base_checkpoint_hash": artifact.base_checkpoint_hash,
            "logical_parameter_ids": artifact.logical_parameter_ids,
            "statistics": artifact.statistics,
            "sample_count": artifact.sample_count,
            "data_fingerprint": artifact.data_fingerprint,
            "accumulation_dtype": artifact.accumulation_dtype,
            "distributed_reduction": artifact.distributed_reduction,
        }
        for logical_id, artifact in resolved.items()
    }
    manifest = {
        "format": _CALIBRATION_FORMAT,
        "format_version": _CALIBRATION_FORMAT_VERSION,
        "artifacts": _encode_value(payload, arrays),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_archive(path, manifest, arrays)
    return resolved


def load_calibration_artifacts(
    path: str | os.PathLike[str],
    *,
    limits: CheckpointLimits | None = None,
) -> dict[str, CalibrationArtifact]:
    """Load and validate calibration artifacts with optional reader limits."""

    from .calibration import validate_calibration_artifacts

    path = Path(path)
    limits = _reader_limits(limits)
    manifest, arrays_data = _read_archive(path, label="Calibration file", limits=limits)
    try:
        if manifest.get("format") != _CALIBRATION_FORMAT:
            raise FineTuneBundleError(
                f"Unsupported calibration format {manifest.get('format')!r}."
            )
        if manifest.get("format_version") != _CALIBRATION_FORMAT_VERSION:
            raise FineTuneBundleError(
                "Unsupported calibration format_version="
                f"{manifest.get('format_version')!r}; expected "
                f"{_CALIBRATION_FORMAT_VERSION}."
            )
        encoded = manifest.get("artifacts")
        templates: dict[str, Any] = {}
        _collect_array_templates(encoded, templates)
        _scan_bundle_arrays(arrays_data, templates, limits)
        arrays = eqx.tree_deserialise_leaves(arrays_data, templates)
        payload = _decode_value(encoded, arrays)
    finally:
        arrays_data.close()
    if not isinstance(payload, dict):
        raise FineTuneBundleError("Calibration artifact payload must be a dictionary.")
    try:
        artifacts = {
            logical_id: CalibrationArtifact(**artifact)
            for logical_id, artifact in payload.items()
        }
    except (TypeError, ValueError) as error:
        raise FineTuneBundleError(
            f"Invalid calibration artifact payload: {error}"
        ) from error
    validate_calibration_artifacts(artifacts)
    return artifacts


def load_finetune_bundle(
    path: str | os.PathLike[str],
    base_model: PyTree | None = None,
    *,
    limits: CheckpointLimits | None = None,
) -> FineTuneBundle | PyTree:
    """Load a bounded bundle, or apply it when ``base_model`` is provided."""

    bundle = _read_bundle(path, limits=limits)
    if base_model is None:
        return bundle
    return load_delta(base_model, bundle)


def _read_bundle(
    path: str | os.PathLike[str], *, limits: CheckpointLimits | None = None
) -> FineTuneBundle:
    path = Path(path)
    limits = _reader_limits(limits)
    manifest, arrays_data = _read_archive(path, label="Delta file", limits=limits)
    try:
        bundle = _bundle_from_manifest(manifest, arrays_data, limits=limits)
    finally:
        arrays_data.close()
    _check_schema(bundle)
    return bundle


def _write_archive(
    path: Path,
    manifest: dict[str, Any],
    arrays: dict[str, Any],
) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        manifest_path = tmp_path / "manifest.json"
        arrays_path = tmp_path / "arrays.eqx"
        eqx.tree_serialise_leaves(arrays_path, arrays)
        manifest = {**manifest, "arrays_sha256": sha256_file(arrays_path)}
        with manifest_path.open("w") as handle:
            json.dump(manifest, handle, sort_keys=True)

        with (
            atomic_file(path) as temporary,
            lz4.frame.open(temporary, "wb") as archive,
            tarfile.open(fileobj=archive, mode="w") as tar,
        ):
            tar.add(manifest_path, arcname="manifest.json")
            tar.add(arrays_path, arcname="arrays.eqx")


def _read_archive(
    path: Path,
    *,
    label: str,
    limits: CheckpointLimits,
) -> tuple[dict[str, Any], BinaryIO]:
    if path.stat().st_size > limits.max_archive_bytes:
        raise FineTuneBundleError(f"{label} exceeds its compressed byte limit.")
    # Returned open to the caller, which closes it.
    arrays_data = tempfile.SpooledTemporaryFile(  # noqa: SIM115
        max_size=_SPOOL_MEMORY_BYTES, mode="w+b"
    )
    try:
        names: set[str] = set()
        manifest_payload = b""
        with lz4.frame.open(path, "rb") as archive:
            decoded = LimitedReader(archive, limits.max_expanded_bytes)
            with tarfile.open(fileobj=cast(BinaryIO, decoded), mode="r|") as tar:
                for member in tar:
                    if member.name not in _ARCHIVE_MEMBERS:
                        raise FineTuneBundleError(
                            f"{label} {path!s} contains unexpected archive member "
                            f"{member.name!r}."
                        )
                    if member.name in names:
                        raise FineTuneBundleError(
                            f"{label} {path!s} contains duplicate archive members."
                        )
                    if len(names) >= limits.max_member_count:
                        raise FineTuneBundleError(
                            f"{label} exceeds its member count limit."
                        )
                    if not member.isfile():
                        raise FineTuneBundleError(
                            f"{label} member {member.name!r} must be a regular file."
                        )
                    member_limit = (
                        min(limits.max_metadata_bytes, limits.max_member_bytes)
                        if member.name == "manifest.json"
                        else limits.max_member_bytes
                    )
                    if member.size > member_limit:
                        raise FineTuneBundleError(
                            f"{label} {member.name} exceeds the "
                            f"{member_limit}-byte size limit."
                        )
                    source = tar.extractfile(member)
                    if source is None:
                        raise FineTuneBundleError(
                            f"{label} {member.name} could not be read."
                        )
                    if member.name == "manifest.json":
                        manifest_payload = read_limited(
                            source, member_limit, label=f"{label} manifest.json"
                        )
                        copied = len(manifest_payload)
                    else:
                        copied = copy_limited(
                            source,
                            arrays_data,
                            member_limit,
                            label=f"{label} arrays.eqx",
                        )
                    if copied != member.size:
                        raise FineTuneBundleError(
                            f"{label} {member.name} is truncated."
                        )
                    names.add(member.name)
            decoded.drain()
        missing = _ARCHIVE_MEMBERS - names
        if missing:
            raise FineTuneBundleError(
                f"{label} {path!s} is missing: " + ", ".join(sorted(missing)) + "."
            )
        try:
            manifest = json.loads(manifest_payload, object_pairs_hook=_unique_object)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise FineTuneBundleError(
                f"{label} manifest.json is not valid JSON: {error}"
            ) from error
        if not isinstance(manifest, dict):
            raise FineTuneBundleError(f"{label} manifest must be a JSON object.")
        expected_checksum = manifest.get("arrays_sha256")
        if expected_checksum is None:
            warnings.warn(
                f"Loading a v2-alpha {label.lower()} without an arrays checksum.",
                RuntimeWarning,
                stacklevel=2,
            )
        elif not isinstance(expected_checksum, str):
            raise FineTuneBundleError(f"{label} arrays_sha256 must be a string.")
        else:
            try:
                expected_checksum = validate_sha256(
                    expected_checksum, label=f"{label} arrays_sha256"
                )
            except ValueError as error:
                raise FineTuneBundleError(str(error)) from error
            actual_checksum = sha256_stream(arrays_data)
            if actual_checksum != expected_checksum:
                raise FineTuneBundleError(
                    f"{label} arrays checksum mismatch: expected "
                    f"{expected_checksum}, got {actual_checksum}."
                )
        arrays_data.seek(0)
        return manifest, cast(BinaryIO, arrays_data)
    except (EOFError, RuntimeError, tarfile.TarError, ValueError) as error:
        arrays_data.close()
        raise FineTuneBundleError(
            f"Invalid {label.lower()} {path!s}: {error}"
        ) from error
    except BaseException:
        arrays_data.close()
        raise


def _bundle_to_manifest(
    bundle: FineTuneBundle,
) -> tuple[dict[str, Any], dict[str, Any]]:
    arrays: dict[str, Any] = {}
    payload = {
        "method": bundle.method,
        "schema_version": bundle.schema_version,
        "base_model_name": bundle.base_model_name,
        "base_model_config": bundle.base_model_config,
        "base_checkpoint_id": bundle.base_checkpoint_id,
        "meristax_version": bundle.meristax_version,
        "architecture_hash": bundle.architecture_hash,
        "adapter_config": bundle.adapter_config,
        "selector_spec": bundle.selector_spec,
        "feature_spec": _feature_spec_to_payload(bundle.feature_spec),
        "trainable_labels": _labels_to_metadata(bundle.trainable_labels),
        "delta_tree": bundle.delta_tree,
        "model_state": bundle.model_state,
        "lineage": _lineage_to_dict(bundle.lineage),
        "metadata": bundle.metadata,
    }
    return {
        "format": _FORMAT,
        "format_version": _FORMAT_VERSION,
        "bundle": _encode_value(payload, arrays),
    }, arrays


def _feature_spec_to_payload(spec: FeatureSpec | None) -> dict[str, Any] | None:
    if spec is None:
        return None
    return {
        "codec": _FEATURE_SPEC_CODEC,
        "version": _FEATURE_SPEC_CODEC_VERSION,
        "value": {
            "endpoint": spec.endpoint,
            "output_layout": spec.output_layout,
            "token_selection": spec.token_selection,
            "pooling": spec.pooling,
            "mask_field": spec.mask_field,
            "exclude_prompt_tokens": spec.exclude_prompt_tokens,
            "normalize": spec.normalize,
            "layer_aggregation": None
            if spec.layer_aggregation is None
            else dict(spec.layer_aggregation),
            "preprocessing_fingerprint": spec.preprocessing_fingerprint,
            "endpoint_options": None
            if spec.endpoint_options is None
            else dict(spec.endpoint_options),
            "return_metadata": spec.return_metadata,
        },
    }


def _feature_spec_from_payload(payload: Any) -> FeatureSpec | None:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise FineTuneBundleError("FeatureSpec codec payload must be a dictionary.")
    if set(payload) != {"codec", "version", "value"}:
        raise FineTuneBundleError("FeatureSpec codec payload has unknown fields.")
    if payload["codec"] != _FEATURE_SPEC_CODEC:
        raise FineTuneBundleError(
            f"Unsupported FeatureSpec codec {payload['codec']!r}."
        )
    version = payload["version"]
    if version not in {1, _FEATURE_SPEC_CODEC_VERSION}:
        raise FineTuneBundleError(
            "Unsupported FeatureSpec codec version="
            f"{version!r}; expected 1 or {_FEATURE_SPEC_CODEC_VERSION}."
        )
    value = payload["value"]
    if not isinstance(value, dict):
        raise FineTuneBundleError("FeatureSpec codec value must be a dictionary.")
    value = cast(dict[str, Any], dict(value))
    version_1_fields = {
        "endpoint",
        "output_layout",
        "token_selection",
        "pooling",
        "mask_field",
        "exclude_prompt_tokens",
        "normalize",
        "layer_aggregation",
        "preprocessing_fingerprint",
    }
    expected_fields = version_1_fields | (
        {"endpoint_options", "return_metadata"} if version == 2 else set()
    )
    unknown = set(value) - expected_fields
    missing = expected_fields - set(value)
    if unknown or missing:
        raise FineTuneBundleError(
            f"FeatureSpec codec fields do not match version {version}: "
            f"missing={sorted(missing)}, unknown={sorted(unknown)}."
        )
    if version == 1:
        value["endpoint_options"] = None
        value["return_metadata"] = False
    try:
        return FeatureSpec(**value)
    except (TypeError, ValueError) as error:
        raise FineTuneBundleError(
            f"Invalid FeatureSpec codec value: {error}"
        ) from error


def _bundle_from_manifest(
    manifest: dict[str, Any],
    arrays_data: BinaryIO,
    *,
    limits: CheckpointLimits,
) -> FineTuneBundle:
    if manifest.get("format") != _FORMAT:
        raise FineTuneBundleError(
            f"Unsupported fine-tuning bundle format {manifest.get('format')!r}."
        )
    if manifest.get("format_version") != _FORMAT_VERSION:
        raise FineTuneBundleError(
            "Unsupported fine-tuning bundle format_version="
            f"{manifest.get('format_version')!r}; expected {_FORMAT_VERSION}."
        )
    encoded = manifest["bundle"]
    template: dict[str, Any] = {}
    _collect_array_templates(encoded, template)
    _scan_bundle_arrays(arrays_data, template, limits)
    arrays = eqx.tree_deserialise_leaves(arrays_data, template)
    payload = _decode_value(encoded, arrays)
    if isinstance(payload.get("lineage"), dict):
        payload["lineage"] = _lineage_from_dict(payload["lineage"])
    payload["feature_spec"] = _feature_spec_from_payload(payload.get("feature_spec"))
    try:
        return FineTuneBundle(**payload)
    except TypeError as error:
        raise FineTuneBundleError(
            f"Fine-tuning bundle contains unknown fields: {error}."
        ) from error


def _encode_value(value: Any, arrays: dict[str, Any]) -> Any:
    if eqx.is_array(value):
        key = f"array_{len(arrays):06d}"
        array = jnp.asarray(value)
        arrays[key] = value
        return {
            _ARRAY_MARKER: key,
            "shape": list(array.shape),
            "dtype": str(array.dtype),
        }
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, tuple):
        return {_TUPLE_MARKER: [_encode_value(item, arrays) for item in value]}
    if isinstance(value, list):
        return [_encode_value(item, arrays) for item in value]
    if isinstance(value, dict):
        encoded: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    "FineTuneBundle serialization only supports string dictionary keys; "
                    f"got {key!r}."
                )
            encoded[key] = _encode_value(item, arrays)
        return encoded
    raise TypeError(
        "FineTuneBundle contains a value that cannot be serialized without pickle: "
        f"{type(value).__name__}."
    )


def _collect_array_templates(encoded: Any, template: dict[str, Any]) -> None:
    if isinstance(encoded, dict):
        if _ARRAY_MARKER in encoded:
            key = encoded[_ARRAY_MARKER]
            if not isinstance(key, str) or key in template:
                raise FineTuneBundleError("Invalid or duplicate tensor identifier.")
            shape = encoded.get("shape")
            if not isinstance(shape, list) or any(
                type(dimension) is not int or dimension < 0 for dimension in shape
            ):
                raise FineTuneBundleError("Invalid tensor shape in bundle manifest.")
            try:
                dtype = jnp.dtype(encoded["dtype"])
            except (KeyError, TypeError, ValueError) as error:
                raise FineTuneBundleError(
                    "Invalid tensor dtype in bundle manifest."
                ) from error
            low_precision = (
                dtype.kind == "V"
                and dtype.itemsize in (1, 2)
                and str(dtype).startswith(("bfloat", "float", "int", "uint"))
            )
            if dtype.kind not in "biufc" and not low_precision:
                raise FineTuneBundleError(
                    "Unsupported tensor dtype in bundle manifest."
                )
            template[key] = jax.ShapeDtypeStruct(tuple(shape), dtype)
            return
        for value in encoded.values():
            _collect_array_templates(value, template)
        return
    if isinstance(encoded, list):
        for value in encoded:
            _collect_array_templates(value, template)


def _decode_value(encoded: Any, arrays: dict[str, Any]) -> Any:
    if isinstance(encoded, dict):
        if _ARRAY_MARKER in encoded:
            return arrays[encoded[_ARRAY_MARKER]]
        if _TUPLE_MARKER in encoded:
            return tuple(_decode_value(item, arrays) for item in encoded[_TUPLE_MARKER])
        return {key: _decode_value(value, arrays) for key, value in encoded.items()}
    if isinstance(encoded, list):
        return [_decode_value(item, arrays) for item in encoded]
    return encoded


def _labels_to_metadata(labels: Any) -> dict[str, str]:
    if labels is None:
        return {}
    return {
        path_to_str(key_path_to_path(key_path)): leaf
        for key_path, leaf in jtu.tree_leaves_with_path(labels)
        if isinstance(leaf, str)
    }


def _lineage_to_dict(lineage) -> dict[str, Any]:
    return {
        "base_model_name": lineage.base_model_name,
        "architecture_hash": lineage.architecture_hash,
        "base_checkpoint_id": lineage.base_checkpoint_id,
        "base_checkpoint_hash": lineage.base_checkpoint_hash,
        "base_value_hash": lineage.base_value_hash,
        "preprocessing_fingerprint": lineage.preprocessing_fingerprint,
        "model_state_hash": lineage.model_state_hash,
        "logical_id_table_hash": lineage.logical_id_table_hash,
        "quantization_fingerprint": lineage.quantization_fingerprint,
        "sharding_fingerprint": lineage.sharding_fingerprint,
        "model_revision": lineage.model_revision,
        "parent_bundle_ids": lineage.parent_bundle_ids,
        "identity_stability": lineage.identity_stability,
        "parent_lineages": tuple(
            _lineage_to_dict(item) for item in lineage.parent_lineages
        ),
        "notes": dict(lineage.notes),
    }


def _lineage_from_dict(data: dict[str, Any]):
    from .config import ModelLineage

    parents = tuple(
        _lineage_from_dict(item) if isinstance(item, dict) else item
        for item in data.get("parent_lineages", ())
    )
    return ModelLineage(
        base_model_name=data.get("base_model_name"),
        architecture_hash=data.get("architecture_hash"),
        base_checkpoint_id=data.get("base_checkpoint_id"),
        base_checkpoint_hash=data.get("base_checkpoint_hash"),
        base_value_hash=data.get("base_value_hash"),
        preprocessing_fingerprint=data.get("preprocessing_fingerprint"),
        model_state_hash=data.get("model_state_hash"),
        logical_id_table_hash=data.get("logical_id_table_hash"),
        quantization_fingerprint=data.get("quantization_fingerprint"),
        sharding_fingerprint=data.get("sharding_fingerprint"),
        model_revision=data.get("model_revision"),
        parent_bundle_ids=tuple(data.get("parent_bundle_ids", ())),
        identity_stability=data.get("identity_stability", "path_derived"),
        parent_lineages=parents,
        notes=data.get("notes", {}),
    )


def _extract_prompt_delta(model: PyTree) -> FineTuneBundle:
    if not isinstance(model, PromptedModel):
        raise TypeError("prompt delta saving expects a PromptedModel.")
    return FineTuneBundle(
        method="prompt",
        schema_version=1,
        architecture_hash=architecture_hash(model.base),
        adapter_config={
            "prompts": model.prompts,
            "config": _config_to_dict(model.config),
            "config_class": model.config.__class__.__name__,
        },
    )


def _load_prompt_delta(base_model: PyTree, bundle: FineTuneBundle) -> PyTree:
    _check_hash(base_model, bundle, "Prompt")
    return PromptedModel(
        base_model,
        tuple(bundle.adapter_config["prompts"]),
        _prompt_config_from_dict(
            bundle.adapter_config["config"],
            bundle.adapter_config.get("config_class", "PromptConfig"),
        ),
    )


def _extract_prefix_delta(model: PyTree) -> FineTuneBundle:
    if not isinstance(model, PrefixTunedModel):
        raise TypeError("prefix delta saving expects a PrefixTunedModel.")
    return FineTuneBundle(
        method="prefix",
        schema_version=1,
        architecture_hash=architecture_hash(strip_prefixes(model.base)),
        adapter_config={
            "prefixes": model.prefixes,
            "prefix_projections": tuple(
                None if projection is None else _prefix_projection_state(projection)
                for projection in model.prefix_projections
            ),
            "config": _config_to_dict(model.config),
        },
    )


def _load_prefix_delta(base_model: PyTree, bundle: FineTuneBundle) -> PyTree:
    _check_hash(base_model, bundle, "Prefix")
    return PrefixTunedModel(
        base_model,
        tuple(bundle.adapter_config["prefixes"]),
        _prefix_config_from_dict(bundle.adapter_config["config"]),
        prefix_projections=tuple(
            None if state is None else _prefix_projection_from_state(state)
            for state in bundle.adapter_config.get("prefix_projections", ())
        )
        or None,
    )


def _prefix_projection_state(projection: PrefixProjection) -> dict[str, Any]:
    return {
        "down": _linear_state(projection.down),
        "up": _linear_state(projection.up),
        "num_heads": projection.num_heads,
        "head_dim": projection.head_dim,
    }


def _prefix_projection_from_state(state: dict[str, Any]) -> PrefixProjection:
    down = _linear_from_state(state["down"])
    up = _linear_from_state(state["up"])
    return PrefixProjection(
        int(down.in_features),
        int(down.out_features),
        int(state["num_heads"]),
        int(state["head_dim"]),
        key=jr.PRNGKey(0),
        down=down,
        up=up,
    )


def _extract_entry_delta(
    model: PyTree,
    *,
    method: str,
    wrapper_type: type,
    entry_fn: Callable[[Any], dict[str, Any]],
    strip_inline: bool = True,
    architecture_model_fn: Callable[[PyTree], PyTree] | None = None,
) -> FineTuneBundle:
    """Extract an entry-per-wrapper delta bundle.

    ``entry_fn`` maps a wrapper to its payload dict (the ``path`` key is added
    here). The architecture hash is computed over the inline-stripped tree, or
    over ``architecture_model_fn(model)`` when provided.
    """

    entries = []
    stripped = model
    for path, wrapper in _iter_wrappers(model, wrapper_type):
        entries.append({"path": path_to_str(path), **entry_fn(wrapper)})
        if strip_inline:
            stripped = eqx.tree_at(
                lambda tree, p=path: get_path(tree, p), stripped, wrapper.base
            )
    hashed = stripped if architecture_model_fn is None else architecture_model_fn(model)
    return FineTuneBundle(
        method=method,
        schema_version=1,
        architecture_hash=architecture_hash(hashed),
        adapter_config={"entries": entries},
    )


def _load_entry_delta(
    base_model: PyTree,
    bundle: FineTuneBundle,
    *,
    method_name: str,
    build_fn: Callable[[Any, dict[str, Any]], Any],
) -> PyTree:
    """Load an entry-per-wrapper delta bundle.

    ``build_fn`` validates the target module against the entry and returns the
    reconstructed wrapper to insert at the entry's path.
    """

    _check_hash(base_model, bundle, method_name)
    updated = base_model
    for entry in bundle.adapter_config.get("entries", ()):
        path = str_to_path(entry["path"])
        base = _bundle_get_path(updated, path, method_name=method_name)
        wrapper = build_fn(base, entry)
        updated = eqx.tree_at(lambda tree, p=path: get_path(tree, p), updated, wrapper)
    return updated


def _scale_shift_entry(wrapper: ScaleShiftWrapper) -> dict[str, Any]:
    return {
        "scale": wrapper.scale_shift.scale,
        "shift": wrapper.scale_shift.shift,
        "axis": wrapper.scale_shift.axis,
        "mergeable": wrapper.mergeable,
    }


def _extract_scale_shift_delta(model: PyTree) -> FineTuneBundle:
    return _extract_entry_delta(
        model,
        method="scale_shift",
        wrapper_type=ScaleShiftWrapper,
        entry_fn=_scale_shift_entry,
    )


def _build_scale_shift_wrapper(base: Any, entry: dict[str, Any]) -> Any:
    dim = int(entry["scale"].shape[0])
    if entry["scale"].shape != entry["shift"].shape:
        raise FineTuneBundleError(
            f"Scale/shift delta expects matching scale and shift shapes at "
            f"{entry['path']}, got {entry['scale'].shape} and {entry['shift'].shape}."
        )
    try:
        expected_dim = _infer_output_dim(base)
    except ValueError as error:
        raise FineTuneBundleError(
            f"Scale/shift delta at {entry['path']}: {error}"
        ) from error
    if dim != expected_dim:
        raise FineTuneBundleError(
            f"Scale/shift delta expects path {entry['path']} with feature "
            f"dimension {dim}, got {expected_dim}."
        )
    return ScaleShiftWrapper(
        base,
        ScaleShift(
            dim,
            axis=entry["axis"],
            scale=entry["scale"],
            shift=entry["shift"],
        ),
        mergeable=bool(entry.get("mergeable", True)),
    )


def _load_scale_shift_delta(base_model: PyTree, bundle: FineTuneBundle) -> PyTree:
    return _load_entry_delta(
        base_model,
        bundle,
        method_name="Scale/shift",
        build_fn=_build_scale_shift_wrapper,
    )


def _ia3_entry(wrapper: IA3Linear) -> dict[str, Any]:
    return {
        "ia3": wrapper.ia3,
        "mergeable": wrapper.mergeable,
        "weight_shape": tuple(wrapper.base.weight.shape),
        "projection_segments": segments_to_entries(wrapper.projection_segments),
    }


def _extract_ia3_delta(model: PyTree) -> FineTuneBundle:
    return _extract_entry_delta(
        model,
        method="ia3",
        wrapper_type=IA3Linear,
        entry_fn=_ia3_entry,
    )


def _build_ia3_wrapper(base: Any, entry: dict[str, Any]) -> Any:
    if not isinstance(base, eqx.nn.Linear):
        raise FineTuneBundleError(
            f"IA3 delta expects linear module at {entry['path']}, "
            f"got {type(base).__name__}."
        )
    if tuple(base.weight.shape) != tuple(entry["weight_shape"]):
        raise FineTuneBundleError(
            f"IA3 delta expects path {entry['path']} with shape "
            f"{entry['weight_shape']}, got {tuple(base.weight.shape)}."
        )
    projection_segments = segments_from_entries(entry.get("projection_segments", ()))
    try:
        expected_dim = _ia3_dim(base, projection_segments)
    except ValueError as error:
        raise FineTuneBundleError(f"IA3 delta at {entry['path']}: {error}") from error
    if tuple(entry["ia3"].shape) != (expected_dim,):
        raise FineTuneBundleError(
            f"IA3 delta expects path {entry['path']} with scale shape "
            f"({expected_dim},), got {tuple(entry['ia3'].shape)}."
        )
    return IA3Linear(
        base,
        ia3=entry["ia3"],
        projection_segments=projection_segments,
        mergeable=bool(entry.get("mergeable", True)),
    )


def _load_ia3_delta(base_model: PyTree, bundle: FineTuneBundle) -> PyTree:
    return _load_entry_delta(
        base_model,
        bundle,
        method_name="IA3",
        build_fn=_build_ia3_wrapper,
    )


def _vera_entry(wrapper: VeRALinear) -> dict[str, Any]:
    return {
        "rank": int(wrapper.vera_A.shape[0]),
        "shared": wrapper.shared,
        "frozen_A_init": wrapper.frozen_A_init,
        "frozen_B_init": wrapper.frozen_B_init,
        "mergeable": wrapper.mergeable,
        "basis_generation": wrapper.basis_generation,
        "basis_key_data": wrapper.basis_key_data,
        "basis_pool_key": wrapper.basis_pool_key,
        "share_scope": wrapper.share_scope,
        "input_scale_axis": "rank",
        "output_scale_axis": "logical_output",
        "base_weight_shape": tuple(wrapper.base.weight.shape),
        "base_bias_shape": None
        if wrapper.base.bias is None
        else tuple(wrapper.base.bias.shape),
        "vera_A": wrapper.vera_A,
        "vera_B": wrapper.vera_B,
        "vera_input_scale": wrapper.vera_input_scale,
        "vera_output_scale": wrapper.vera_output_scale,
    }


def _extract_vera_delta(model: PyTree) -> FineTuneBundle:
    return _extract_entry_delta(
        model,
        method="vera",
        wrapper_type=VeRALinear,
        entry_fn=_vera_entry,
        strip_inline=False,
        architecture_model_fn=strip_vera,
    )


def _build_vera_wrapper(base: Any, entry: dict[str, Any]) -> Any:
    if not isinstance(base, eqx.nn.Linear):
        raise FineTuneBundleError(
            f"VeRA delta expects linear module at {entry['path']}, "
            f"got {type(base).__name__}."
        )
    if tuple(base.weight.shape) != tuple(entry["base_weight_shape"]):
        raise FineTuneBundleError(
            f"VeRA delta expects path {entry['path']} with weight shape "
            f"{entry['base_weight_shape']}, got {tuple(base.weight.shape)}."
        )
    expected_bias_shape = entry["base_bias_shape"]
    actual_bias_shape = None if base.bias is None else tuple(base.bias.shape)
    if actual_bias_shape != expected_bias_shape:
        raise FineTuneBundleError(
            f"VeRA delta expects path {entry['path']} with bias shape "
            f"{expected_bias_shape}, got {actual_bias_shape}."
        )
    return VeRALinear(
        base,
        rank=int(entry["rank"]),
        key=jr.PRNGKey(0),
        shared=bool(entry.get("shared", True)),
        frozen_A_init=entry.get("frozen_A_init", "kaiming_uniform"),
        frozen_B_init=entry.get("frozen_B_init", "kaiming_uniform"),
        mergeable=bool(entry.get("mergeable", True)),
        vera_A=entry["vera_A"],
        vera_B=entry["vera_B"],
        vera_input_scale=entry["vera_input_scale"],
        vera_output_scale=entry["vera_output_scale"],
        basis_generation=entry.get("basis_generation", "unknown_legacy"),
        basis_key_data=tuple(entry.get("basis_key_data", ())),
        basis_pool_key=tuple(entry.get("basis_pool_key", ())),
        share_scope=entry.get(
            "share_scope",
            "shape_compatible" if bool(entry.get("shared", True)) else "per_module",
        ),
    )


def _load_vera_delta(base_model: PyTree, bundle: FineTuneBundle) -> PyTree:
    return _load_entry_delta(
        base_model,
        bundle,
        method_name="VeRA",
        build_fn=_build_vera_wrapper,
    )


def _dora_entry(wrapper: DoRALinear) -> dict[str, Any]:
    return {
        "class": wrapper.__class__.__name__,
        "rank": wrapper.rank,
        "alpha": wrapper.alpha,
        "scaling": wrapper.scaling_mode,
        "dropout": wrapper.dropout,
        "eps": wrapper.eps,
        "norm_gradient": wrapper.norm_gradient,
        "norm_impl": wrapper.norm_impl,
        "train_base": wrapper.train_base,
        "mergeable": wrapper.mergeable,
        "lora_A": wrapper.lora_A,
        "lora_B": wrapper.lora_B,
        "magnitude": wrapper.magnitude,
        "weight_shape": tuple(wrapper.base.weight.shape),
    }


def _extract_dora_delta(model: PyTree) -> FineTuneBundle:
    return _extract_entry_delta(
        model,
        method="dora",
        wrapper_type=DoRALinear,
        entry_fn=_dora_entry,
    )


def _build_dora_wrapper(base: Any, entry: dict[str, Any]) -> Any:
    if not isinstance(base, eqx.nn.Linear):
        raise FineTuneBundleError(
            f"DoRA delta expects linear module at {entry['path']}, "
            f"got {type(base).__name__}."
        )
    if tuple(base.weight.shape) != tuple(entry["weight_shape"]):
        raise FineTuneBundleError(
            f"DoRA delta expects path {entry['path']} with shape "
            f"{entry['weight_shape']}, got {tuple(base.weight.shape)}."
        )
    wrapper_type = (
        DoRAMergedLinear if entry["class"] == "DoRAMergedLinear" else DoRALinear
    )
    return wrapper_type(
        base,
        rank=int(entry["rank"]),
        alpha=float(entry["alpha"]),
        scaling=entry["scaling"],
        dropout=float(entry.get("dropout", 0.0)),
        eps=float(entry["eps"]),
        norm_gradient=entry.get("norm_gradient", "full"),
        norm_impl=entry.get("norm_impl", "dense"),
        train_base=bool(entry.get("train_base", False)),
        mergeable=bool(entry.get("mergeable", True)),
        key=jr.PRNGKey(0),
        lora_A=entry["lora_A"],
        lora_B=entry["lora_B"],
        magnitude=entry["magnitude"],
    )


def _load_dora_delta(base_model: PyTree, bundle: FineTuneBundle) -> PyTree:
    return _load_entry_delta(
        base_model,
        bundle,
        method_name="DoRA",
        build_fn=_build_dora_wrapper,
    )


def _check_hash(base_model: PyTree, bundle: FineTuneBundle, method_name: str) -> None:
    if bundle.architecture_hash and not matches_architecture_hash(
        bundle.architecture_hash, base_model
    ):
        raise FineTuneBundleError(
            f"{method_name} delta architecture hash mismatch: "
            f"expected {bundle.architecture_hash}, "
            f"got {architecture_hash(base_model)}."
        )


def _check_schema(bundle: FineTuneBundle) -> None:
    if bundle.schema_version != 1:
        raise FineTuneBundleError(
            f"Unsupported fine-tuning bundle schema_version={bundle.schema_version!r}; "
            "expected 1."
        )
    if (
        bundle.feature_spec is not None
        and bundle.feature_spec.preprocessing_fingerprint is not None
        and bundle.lineage.preprocessing_fingerprint is not None
        and bundle.feature_spec.preprocessing_fingerprint
        != bundle.lineage.preprocessing_fingerprint
    ):
        raise FineTuneBundleError(
            "FeatureSpec preprocessing fingerprint does not match bundle lineage."
        )


def _enrich_bundle(
    bundle: FineTuneBundle,
    model: PyTree,
    *,
    base_model: PyTree | None,
    spec: Any | None,
    feature_spec: FeatureSpec | None,
    user_metadata: dict[str, Any] | None,
    model_state: Any | None = None,
    recalibration_required: bool | None = None,
    tagger: Tagger | None,
) -> FineTuneBundle:
    metadata_model = (
        base_model
        if base_model is not None
        else _metadata_base_model(model, bundle.method)
    )
    stats = _bundle_stats(model, metadata_model, bundle, tagger=tagger)
    if isinstance(spec, FineTunePlan):
        # The plan's own trees are not metadata; its report describes them.
        stats["spec"] = spec.report.to_dict()
    elif spec is not None:
        stats["spec"] = _metadata_repr(spec)
    if user_metadata:
        stats["user_metadata"] = user_metadata
    selector_spec = (
        bundle.selector_spec or _selector_spec_from_spec(spec) or _selector_spec(bundle)
    )
    base_checkpoint_id = bundle.base_checkpoint_id
    if base_checkpoint_id is None and (
        base_model is not None or _can_infer_exact_base_checkpoint(model, bundle.method)
    ):
        base_checkpoint_id = _checkpoint_hash(metadata_model)
    base_value_hash = (
        base_checkpoint_id if base_checkpoint_id else bundle.lineage.base_value_hash
    )
    logical_id_hash = _logical_id_table_hash(bundle)
    quantization_fingerprint = _bundle_quantization_fingerprint(bundle)
    calibration_refs = _bundle_calibration_references(bundle)
    model_state_snapshot = bundle.model_state if model_state is None else model_state
    model_state_hash = _model_state_hash(model_state_snapshot)
    recalibration_marker = (
        bool(recalibration_required)
        if recalibration_required is not None
        else bool(bundle.metadata.get("recalibration_required", False))
    )
    stats.setdefault(
        "method_profile_id", bundle.metadata.get("method_profile_id", bundle.method)
    )
    stats.setdefault(
        "primary_references", bundle.metadata.get("primary_references", ())
    )
    stats.setdefault("calibration_artifact_references", calibration_refs)
    stats.setdefault("model_state_present", model_state_snapshot is not None)
    stats.setdefault("model_state_hash", model_state_hash)
    stats.setdefault("recalibration_required", recalibration_marker)
    stats.setdefault("quantization_fingerprint", quantization_fingerprint)
    stats.setdefault("meristax_source_revision", _meristax_version() or "unknown")
    resolved_feature_spec = feature_spec or bundle.feature_spec
    preprocessing_fingerprint = (
        None
        if resolved_feature_spec is None
        else resolved_feature_spec.preprocessing_fingerprint
    )
    lineage = replace(
        bundle.lineage if isinstance(bundle.lineage, ModelLineage) else ModelLineage(),
        base_model_name=bundle.lineage.base_model_name or _model_name(metadata_model),
        architecture_hash=bundle.lineage.architecture_hash or bundle.architecture_hash,
        base_checkpoint_id=bundle.lineage.base_checkpoint_id or base_checkpoint_id,
        base_checkpoint_hash=bundle.lineage.base_checkpoint_hash or base_value_hash,
        base_value_hash=base_value_hash,
        model_state_hash=bundle.lineage.model_state_hash or model_state_hash,
        logical_id_table_hash=logical_id_hash,
        quantization_fingerprint=quantization_fingerprint,
        preprocessing_fingerprint=bundle.lineage.preprocessing_fingerprint
        or preprocessing_fingerprint,
        model_revision=bundle.lineage.model_revision or _meristax_version() or None,
    )
    return replace(
        bundle,
        base_checkpoint_id=base_checkpoint_id,
        base_model_name=bundle.base_model_name or _model_name(metadata_model),
        base_model_config=bundle.base_model_config or _model_config(metadata_model),
        meristax_version=bundle.meristax_version or _meristax_version(),
        selector_spec=selector_spec,
        feature_spec=resolved_feature_spec,
        lineage=lineage,
        trainable_labels=bundle.trainable_labels
        if bundle.trainable_labels is not None
        else _trainable_labels(model, bundle.method, spec, tagger=tagger),
        model_state=model_state_snapshot,
        metadata={**stats, **dict(bundle.metadata)},
    )


def _bundle_stats(
    model: PyTree,
    base_model: PyTree,
    bundle: FineTuneBundle,
    *,
    tagger: Tagger | None,
) -> dict[str, Any]:
    total_params = _param_count(base_model)
    trainable_params = _delta_param_count(model, bundle, tagger=tagger)
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_fraction": trainable_params / total_params if total_params else 0.0,
        "dtype_summary": _dtype_summary(model),
        "target_paths": _target_paths(bundle),
        "mergeable": _is_mergeable(bundle),
        "merged": _is_merged(bundle),
    }


def _logical_id_table_hash(bundle: FineTuneBundle) -> str:
    entries = tuple(
        {
            "path": str(entry.get("path", "")),
            "class": str(entry.get("class", "")),
            "projection_segments": entry.get("projection_segments", ()),
            "factor_convention": entry.get("factor_convention"),
        }
        for entry in bundle.adapter_config.get("entries", ())
    )
    if not entries:
        entries = tuple({"path": path} for path in _target_paths(bundle))
    return hash_json(entries)


def _bundle_quantization_fingerprint(bundle: FineTuneBundle) -> str | None:
    records = []
    for entry in bundle.adapter_config.get("entries", ()):
        metadata = _entry_metadata(entry)
        fingerprint = metadata.get("quantization_fingerprint")
        if fingerprint:
            records.append(
                {
                    "path": str(entry.get("path", "")),
                    "fingerprint": fingerprint,
                }
            )
    if not records:
        return None
    return hash_json(records)


def _bundle_calibration_references(
    bundle: FineTuneBundle,
) -> tuple[dict[str, str], ...]:
    references = []
    for entry in bundle.adapter_config.get("entries", ()):
        metadata = _entry_metadata(entry)
        if not any(key.startswith("calibration_") for key in metadata):
            continue
        references.append(
            {
                "path": str(entry.get("path", "")),
                "kind": metadata.get("calibration_kind", ""),
                "sample_count": metadata.get("calibration_sample_count", ""),
                "data_fingerprint": metadata.get("calibration_data_fingerprint", ""),
                "reduction": metadata.get("calibration_reduction", ""),
                "base_checkpoint_hash": metadata.get(
                    "calibration_base_checkpoint_hash", ""
                ),
            }
        )
    return tuple(references)


def _entry_metadata(entry: dict[str, Any]) -> dict[str, str]:
    metadata = entry.get("metadata", ())
    if isinstance(metadata, dict):
        return {str(key): str(value) for key, value in metadata.items()}
    return {str(key): str(value) for key, value in tuple(metadata)}


def _model_state_hash(model_state: Any | None) -> str | None:
    if model_state is None:
        return None
    digest = hashlib.sha256()

    def update(value: Any) -> None:
        if eqx.is_array(value):
            array = np.asarray(value)
            digest.update(b"array")
            digest.update(str(array.shape).encode())
            digest.update(str(array.dtype).encode())
            digest.update(array.tobytes())
            return
        if value is None or isinstance(value, (bool, int, float, str)):
            digest.update(json.dumps(value, sort_keys=True).encode())
            return
        if isinstance(value, tuple):
            digest.update(b"tuple")
            for item in value:
                update(item)
            return
        if isinstance(value, list):
            digest.update(b"list")
            for item in value:
                update(item)
            return
        if isinstance(value, dict):
            digest.update(b"dict")
            for key in sorted(value):
                if not isinstance(key, str):
                    raise TypeError("model_state dictionary keys must be strings.")
                digest.update(key.encode())
                update(value[key])
            return
        raise TypeError(
            "model_state must be bundle-serializable: arrays, scalars, "
            f"tuples, lists, and string-keyed dicts; got {type(value).__name__}."
        )

    update(model_state)
    return f"sha256:{digest.hexdigest()}"


def _param_count(tree: PyTree) -> int:
    return int(
        sum(
            leaf.size
            for leaf in jtu.tree_leaves(eqx.filter(tree, eqx.is_inexact_array))
            if eqx.is_inexact_array(leaf)
        )
    )


def _checkpoint_hash(tree: PyTree, *, legacy_layout: bool = False) -> str:
    return hash_inexact_pytree(
        tree,
        include_head=True,
        include_values=True,
        logical_ids_only=False,
        prefix="sha256:",
        legacy_layout=legacy_layout,
    )


def _check_base_checkpoint(base_model: PyTree, bundle: FineTuneBundle) -> None:
    expected = bundle.base_checkpoint_id or bundle.lineage.base_value_hash
    if not expected or not expected.startswith("sha256:"):
        return
    if bundle.architecture_hash and not matches_architecture_hash(
        bundle.architecture_hash, base_model
    ):
        return
    actual = _checkpoint_hash(base_model)
    if actual == expected:
        return
    # Older bundles also hashed values Meristax no longer stores.
    if _checkpoint_hash(base_model, legacy_layout=True) != expected:
        raise FineTuneBundleError(
            f"{bundle.method} delta base checkpoint mismatch: "
            f"expected {expected}, got {actual}."
        )


def _check_bundle_lineage_consistency(bundle: FineTuneBundle) -> None:
    expected_logical = bundle.lineage.logical_id_table_hash
    actual_logical = _logical_id_table_hash(bundle)
    if expected_logical and expected_logical != actual_logical:
        raise FineTuneBundleError(
            f"{bundle.method} delta logical-ID table mismatch: "
            f"expected {expected_logical}, got {actual_logical}."
        )
    expected_quantization = bundle.lineage.quantization_fingerprint
    actual_quantization = _bundle_quantization_fingerprint(bundle)
    if expected_quantization != actual_quantization:
        raise FineTuneBundleError(
            f"{bundle.method} delta quantization fingerprint mismatch: "
            f"expected {expected_quantization}, got {actual_quantization}."
        )


def _metadata_base_model(model: PyTree, method: str) -> PyTree:
    return _codec_for_save(method).strip_to_base(model)


def _can_infer_exact_base_checkpoint(model: PyTree, method: str) -> bool:
    return _codec_for_save(method).can_infer_exact_base_checkpoint(model)


def _strip_wrappers(model: PyTree, wrapper_type: type) -> PyTree:
    stripped = model
    for path, wrapper in _iter_wrappers(stripped, wrapper_type):
        base = getattr(wrapper, "base", None)
        if base is None:
            continue
        stripped = eqx.tree_at(lambda tree, p=path: get_path(tree, p), stripped, base)
    return stripped


def _delta_param_count(
    model: PyTree, bundle: FineTuneBundle, *, tagger: Tagger | None
) -> int:
    """Count the trainable parameters the bundle restores.

    That is every adapter array except the frozen ones the bundle also stores
    to rebuild the wrapper (VeRA and RandLoRA bases, PiSSA residuals, LoRA-FA's
    frozen A), which the model marks with the same tags that keep them out of
    every trainable plan, plus the head, norm, bias, and base-weight deltas.
    """
    frozen = {
        path_to_str(info.path)
        for info in iter_param_infos(model, tagger=tagger)
        if not info.tags.isdisjoint(NEVER_TRAINABLE_TAGS)
    }
    count = _param_count(
        {key: value for key, value in bundle.adapter_config.items() if key != "entries"}
    )
    for entry in bundle.adapter_config.get("entries", ()):
        prefix = entry.get("path")
        count += sum(
            _param_count(value)
            for field, value in entry.items()
            if prefix is None or f"{prefix}.{field}" not in frozen
        )
    if bundle.delta_tree is not None:
        count += sum(
            _param_count(entry["delta"]) for entry in bundle.delta_tree["entries"]
        )
    return count


def _dtype_summary(tree: PyTree) -> dict[str, int]:
    summary: dict[str, int] = {}
    for leaf in jtu.tree_leaves(eqx.filter(tree, eqx.is_inexact_array)):
        if not eqx.is_inexact_array(leaf):
            continue
        dtype = str(jnp.asarray(leaf).dtype)
        summary[dtype] = summary.get(dtype, 0) + int(leaf.size)
    return summary


def _target_paths(bundle: FineTuneBundle) -> tuple[str, ...]:
    entries = bundle.adapter_config.get("entries", ())
    if entries:
        return tuple(str(entry["path"]) for entry in entries if "path" in entry)
    if "prompts" in bundle.adapter_config:
        return ("prompts",)
    if "prefixes" in bundle.adapter_config:
        return ("prefixes",)
    return ()


def _selector_spec(bundle: FineTuneBundle) -> dict[str, Any]:
    paths = _target_paths(bundle)
    return {"paths": paths} if paths else {}


def _selector_spec_from_spec(spec: Any | None) -> dict[str, Any]:
    if spec is None:
        return {}
    if isinstance(spec, TargetSpec):
        return {"target": target_spec_to_dict(spec)}
    target = getattr(spec, "target", None)
    if isinstance(target, TargetSpec):
        return {"target": target_spec_to_dict(target)}
    return {}


def _config_to_dict(config: Any) -> dict[str, Any]:
    return {
        key: value for key, value in vars(config).items() if not key.startswith("_")
    }


def _prompt_config_from_dict(
    config: dict[str, Any],
    class_name: str = "PromptConfig",
) -> PromptConfig:
    config_type = {
        "PromptConfig": PromptConfig,
        "SoftPromptConfig": SoftPromptConfig,
        "PTuningV2Config": PTuningV2Config,
        "VPTDeepConfig": VPTDeepConfig,
        "VPTShallowConfig": VPTShallowConfig,
    }.get(class_name, PromptConfig)
    return config_type(**config)


def _prefix_config_from_dict(config: dict[str, Any]) -> PrefixConfig:
    return PrefixConfig(**config)


def _trainable_labels(
    model: PyTree, method: str, spec: Any | None, *, tagger: Tagger | None
):
    if isinstance(spec, FineTunePlan):
        return spec.labels
    from .surgery import prepare_finetune

    plan = prepare_finetune(
        model,
        trainable=_trainable_spec(spec, method),
        tagger=tagger,
    )
    return plan.labels


def _selected_trainable_paths(
    model: PyTree, spec: Any | None, method: str, *, tagger: Tagger | None
) -> frozenset[TreePath]:
    if isinstance(spec, FineTunePlan):
        # The plan's mask already holds what its tagger selected, which
        # resolving again under another tagger could miss. It mirrors the
        # leaves of the model it was prepared for, so its paths only mean
        # something for a model with the same leaves.
        if _leaf_paths(spec.trainable_mask) != _leaf_paths(model):
            raise ValueError(
                "save_delta(spec=FineTunePlan) requires the plan prepared for "
                "this model; its trainable_mask does not have the model's leaves."
            )
        return frozenset(
            key_path_to_path(key_path)
            for key_path, trainable in jtu.tree_leaves_with_path(spec.trainable_mask)
            if trainable is True
        )
    return resolve_trainable_paths(model, _trainable_spec(spec, method), tagger=tagger)


def _leaf_paths(tree: PyTree) -> frozenset[TreePath]:
    return frozenset(
        key_path_to_path(key_path) for key_path, _ in jtu.tree_leaves_with_path(tree)
    )


def _trainable_spec(spec: Any | None, method: str) -> TrainableSpec:
    if isinstance(spec, TrainableSpec):
        return spec
    return TrainableSpec(
        mode="peft",
        method_name=method,
        train_head=bool(getattr(spec, "train_head", False)),
        train_norm=bool(getattr(spec, "train_norm", False)),
        train_bias=bool(getattr(spec, "train_bias", False)),
    )


def _capture_trainable_delta(
    bundle: FineTuneBundle,
    model: PyTree,
    base_model: PyTree,
    spec: Any | None,
    *,
    codec: DeltaCodec,
    tagger: Tagger | None,
) -> FineTuneBundle:
    reference = codec.load(base_model, bundle)
    trainable_paths = _selected_trainable_paths(
        model, spec, bundle.method, tagger=tagger
    )
    # Both sides go through the same strip-and-load round trip: it refreshes
    # leaves derived from adapter parameters (PrefixAttention.state is synced
    # only at call time), and the reference reproduces the model's merged
    # state, so the unmerge/re-merge rounding of merged wrappers cancels and
    # only real base-leaf changes remain.
    _reject_unselected_changes(
        codec.load(codec.strip_to_base(model), bundle),
        codec.load(codec.strip_to_base(reference), bundle),
        trainable_paths,
    )
    entries: list[dict[str, Any]] = []
    for path in sorted(trainable_paths, key=path_to_str):
        trained = get_path(model, path)
        baseline = get_path(reference, path)
        if not (eqx.is_inexact_array(trained) and eqx.is_inexact_array(baseline)):
            continue
        if trained.shape != baseline.shape:
            raise FineTuneBundleError(
                f"Trainable delta path {path_to_str(path)!r} changed shape from "
                f"{baseline.shape} to {trained.shape}."
            )
        if trained.dtype != baseline.dtype:
            raise FineTuneBundleError(
                f"Trainable delta path {path_to_str(path)!r} changed dtype from "
                f"{baseline.dtype} to {trained.dtype}."
            )
        if np.array_equal(np.asarray(trained), np.asarray(baseline)):
            continue
        entries.append(
            {
                "path": path_to_str(path),
                "shape": tuple(trained.shape),
                "dtype": str(trained.dtype),
                "delta": trained - baseline,
            }
        )
    if not entries:
        return bundle
    return replace(
        bundle,
        delta_tree={"format": "path_additions_v1", "entries": tuple(entries)},
    )


def _reject_unselected_changes(
    model: PyTree, reference: PyTree, trainable_paths: frozenset[TreePath]
) -> None:
    baseline = dict(iter_param_leaves(reference))
    changed = []
    for path, leaf in iter_param_leaves(model):
        if path in trainable_paths:
            continue
        base_leaf = baseline.get(path)
        if (
            base_leaf is None
            or base_leaf.shape != leaf.shape
            or base_leaf.dtype != leaf.dtype
            or not np.array_equal(
                np.asarray(leaf), np.asarray(base_leaf), equal_nan=True
            )
        ):
            changed.append(path_to_str(path))
    if changed:
        shown = ", ".join(changed[:8])
        if len(changed) > 8:
            shown += f", and {len(changed) - 8} more"
        raise ValueError(
            "save_delta found leaves that differ from base_model but are not "
            f"selected by spec, so the bundle would drop them: {shown}. Pass the "
            "TrainableSpec the model was trained with as spec= "
            "(TrainableSpec(mode='peft') trains the head by default), reset those "
            "leaves to base_model's values to leave them out deliberately, or save "
            "the whole model with meristax.serialization.save_model."
        )


def _apply_trainable_delta(model: PyTree, bundle: FineTuneBundle) -> PyTree:
    delta_tree = bundle.delta_tree
    if delta_tree is None:
        return model
    if not isinstance(delta_tree, Mapping) or delta_tree.get("format") != (
        "path_additions_v1"
    ):
        raise FineTuneBundleError("Unsupported FineTuneBundle delta_tree format.")

    updated = model
    for entry in delta_tree.get("entries", ()):
        path = str_to_path(entry["path"])
        leaf = _bundle_get_path(updated, path, method_name="Trainable")
        if is_legacy_stored_leaf(get_path(updated, path[:-1]), path[-1]):
            raise FineTuneBundleError(
                f"Trainable delta changes {entry['path']}, which Meristax no "
                "longer stores (it computes it from the module configuration, or "
                "it is always zero). Training probably changed it, for example "
                "through weight decay; load this bundle with the version that "
                "saved it."
            )
        if not eqx.is_inexact_array(leaf):
            raise FineTuneBundleError(
                f"Trainable delta expects an inexact array at {entry['path']}."
            )
        expected_shape = tuple(entry["shape"])
        if tuple(leaf.shape) != expected_shape:
            raise FineTuneBundleError(
                f"Trainable delta expects path {entry['path']} with shape "
                f"{expected_shape}, got {tuple(leaf.shape)}."
            )
        if str(leaf.dtype) != entry["dtype"]:
            raise FineTuneBundleError(
                f"Trainable delta expects path {entry['path']} with dtype "
                f"{entry['dtype']}, got {leaf.dtype}."
            )
        delta = jnp.asarray(entry["delta"], dtype=leaf.dtype)
        updated = eqx.tree_at(
            lambda tree, p=path: get_path(tree, p),
            updated,
            leaf + delta,
        )
    return updated


def _require_base_for_unrepresented_trainables(
    model: PyTree, spec: Any | None, codec: DeltaCodec, *, tagger: Tagger | None
) -> None:
    method = codec.method
    requires_base = (
        "save_delta requires base_model when trainable base, head, norm, or "
        "bias leaves must be persisted"
    )
    # A wrapper built with train_base=True needs a base checkpoint whatever the
    # spec, so report that before suggesting an adapters-only spec.
    trainable_base = any(
        bool(getattr(leaf, "train_base", False))
        for leaf in jtu.tree_leaves(
            model,
            is_leaf=lambda item: hasattr(item, "base") and hasattr(item, "train_base"),
        )
        if hasattr(leaf, "train_base")
    )
    if trainable_base:
        raise ValueError(f"{requires_base}; a wrapper has train_base=True.")
    # Other spec types (a TargetSpec or method config) do not record which
    # head, norm, or bias leaves were trained, so they cannot vouch that the
    # codec's adapter parameters hold every trained leaf.
    if not isinstance(spec, (FineTunePlan, TrainableSpec)):
        spec_kind = "no spec" if spec is None else type(spec).__name__
        raise ValueError(
            "save_delta without base_model needs spec= to be the FineTunePlan "
            f"or TrainableSpec the model was trained with, got {spec_kind}: "
            "otherwise it cannot tell whether the head, norms, or biases were "
            "trained, and would silently drop them. Pass the pretrained model "
            "as base_model= (changed leaves that spec does not select then "
            f"raise), or pass spec=TrainableSpec(mode='peft', method_name={method!r}, "
            "train_head=False) to store only the adapter parameters."
        )
    # Only wrapper (adapter) leaves are representable without a base checkpoint, so
    # any mode that trains base leaves, an explicit head/norm/bias flag, or a
    # target that reaches past the adapter parameters needs one.
    if isinstance(spec, TrainableSpec) and (
        spec.mode not in ("peft", "frozen")
        or any((spec.train_head, spec.train_norm, spec.train_bias))
    ):
        raise ValueError(f"{requires_base}.")
    selected = _selected_trainable_paths(model, spec, method, tagger=tagger)
    if not selected:
        return
    # The bundle holds only what the codec strips off the model: a selected
    # leaf that its strip keeps (a head, a norm, or another method's adapter
    # such as prompts under method="lora") would be dropped. Stripping keeps
    # those leaves as the same array objects.
    kept = {id(leaf) for _, leaf in iter_param_leaves(codec.strip_to_base(model))}
    unrepresented = sorted(
        path_to_str(path)
        for path, leaf in iter_param_leaves(model)
        if path in selected and id(leaf) in kept
    )
    if unrepresented:
        shown = ", ".join(unrepresented[:8])
        if len(unrepresented) > 8:
            shown += f", and {len(unrepresented) - 8} more"
        raise ValueError(
            f"{requires_base}; spec selects leaves the {method!r} delta does not "
            f"store: {shown}."
        )


def _model_name(model: PyTree) -> str:
    model_type = type(model)
    return f"{model_type.__module__}.{model_type.__qualname__}"


def _model_config(model: PyTree) -> dict[str, Any]:
    config: dict[str, Any] = {}
    for name, value in vars(model).items():
        if name.startswith("_"):
            continue
        metadata_value = _metadata_scalar(value)
        if metadata_value is not _UNSERIALIZABLE:
            config[name] = metadata_value
    return config


_UNSERIALIZABLE = object()


def _metadata_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, tuple):
        values = tuple(_metadata_scalar(item) for item in value)
        if any(item is _UNSERIALIZABLE for item in values):
            return _UNSERIALIZABLE
        return values
    if isinstance(value, list):
        values = [_metadata_scalar(item) for item in value]
        if any(item is _UNSERIALIZABLE for item in values):
            return _UNSERIALIZABLE
        return values
    if isinstance(value, dict):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            metadata_item = _metadata_scalar(item)
            if metadata_item is _UNSERIALIZABLE:
                return _UNSERIALIZABLE
            result[key] = metadata_item
        return result
    return _UNSERIALIZABLE


def _is_mergeable(bundle: FineTuneBundle) -> bool:
    return _codec_for_load(bundle.method).is_mergeable(bundle)


def _is_merged(bundle: FineTuneBundle) -> bool:
    return _codec_for_load(bundle.method).is_merged(bundle)


def _identity_model(model: PyTree) -> PyTree:
    return model


def _always_exact_base_checkpoint(model: PyTree) -> bool:
    del model
    return True


def _lora_exact_base_checkpoint(model: PyTree) -> bool:
    ordinary = tuple(module for _, module in iter_lora_modules(model))
    family = (
        *(module for _, module in iter_lora_fa_modules(model)),
        *(module for _, module in iter_randlora_modules(model)),
        *(module for _, module in iter_fourierft_modules(model)),
        *(module for _, module in iter_adalora_modules(model)),
    )
    return all(
        module.base_weight_delta is None and not module.train_base
        for module in ordinary
    ) and all(not module.train_base for module in family)


def _strip_prompt_model(model: PyTree) -> PyTree:
    return model.base if isinstance(model, PromptedModel) else model


def _strip_prefix_model(model: PyTree) -> PyTree:
    return strip_prefixes(model.base) if isinstance(model, PrefixTunedModel) else model


def _strip_dora(model: PyTree) -> PyTree:
    return _strip_wrappers(model, DoRALinear)


def _strip_scale_shift(model: PyTree) -> PyTree:
    return _strip_wrappers(model, ScaleShiftWrapper)


def _strip_ia3(model: PyTree) -> PyTree:
    return _strip_wrappers(model, IA3Linear)


def _entries_are_mergeable(bundle: FineTuneBundle) -> bool:
    entries = bundle.adapter_config.get("entries", ())
    return all(bool(entry.get("mergeable", True)) for entry in entries)


def _always_mergeable(bundle: FineTuneBundle) -> bool:
    del bundle
    return True


def _never_mergeable(bundle: FineTuneBundle) -> bool:
    del bundle
    return False


def _entries_are_merged(bundle: FineTuneBundle) -> bool:
    entries = bundle.adapter_config.get("entries", ())
    return any(bool(entry.get("merged", False)) for entry in entries)


_CODECS = build_codec_registry(
    (
        DeltaCodec(
            method="lora",
            config_types=(LoRAConfig, FourierFTConfig),
            extract=extract_lora_delta,
            load=load_lora_delta,
            strip_to_base=strip_lora,
            can_infer_exact_base_checkpoint=_lora_exact_base_checkpoint,
            merge_for_save=merge_lora,
            is_mergeable=_entries_are_mergeable,
            is_merged=_entries_are_merged,
        ),
        DeltaCodec(
            method="dora",
            config_types=(DoRAConfig,),
            extract=_extract_dora_delta,
            load=_load_dora_delta,
            strip_to_base=_strip_dora,
            can_infer_exact_base_checkpoint=_always_exact_base_checkpoint,
            merge_for_save=_identity_model,
            is_mergeable=_always_mergeable,
            is_merged=_entries_are_merged,
        ),
        DeltaCodec(
            method="adapter",
            config_types=(AdapterConfig, OrthogonalAdapterConfig),
            extract=extract_adapter_delta,
            load=load_adapter_delta,
            strip_to_base=strip_adapters,
            can_infer_exact_base_checkpoint=_always_exact_base_checkpoint,
            merge_for_save=_identity_model,
            is_mergeable=_never_mergeable,
            is_merged=_entries_are_merged,
        ),
        DeltaCodec(
            method="prompt",
            config_types=(PromptConfig,),
            extract=_extract_prompt_delta,
            load=_load_prompt_delta,
            strip_to_base=_strip_prompt_model,
            can_infer_exact_base_checkpoint=_always_exact_base_checkpoint,
            merge_for_save=_identity_model,
            is_mergeable=_never_mergeable,
            is_merged=_entries_are_merged,
        ),
        DeltaCodec(
            method="prefix",
            config_types=(PrefixConfig,),
            extract=_extract_prefix_delta,
            load=_load_prefix_delta,
            strip_to_base=_strip_prefix_model,
            can_infer_exact_base_checkpoint=_always_exact_base_checkpoint,
            merge_for_save=_identity_model,
            is_mergeable=_never_mergeable,
            is_merged=_entries_are_merged,
        ),
        DeltaCodec(
            method="scale_shift",
            config_types=(ScaleShiftConfig,),
            extract=_extract_scale_shift_delta,
            load=_load_scale_shift_delta,
            strip_to_base=_strip_scale_shift,
            can_infer_exact_base_checkpoint=_always_exact_base_checkpoint,
            merge_for_save=_identity_model,
            is_mergeable=_entries_are_mergeable,
            is_merged=_entries_are_merged,
        ),
        DeltaCodec(
            method="ia3",
            config_types=(IA3Config,),
            extract=_extract_ia3_delta,
            load=_load_ia3_delta,
            strip_to_base=_strip_ia3,
            can_infer_exact_base_checkpoint=_always_exact_base_checkpoint,
            merge_for_save=_identity_model,
            is_mergeable=_entries_are_mergeable,
            is_merged=_entries_are_merged,
        ),
        DeltaCodec(
            method="vera",
            config_types=(VeRAConfig,),
            extract=_extract_vera_delta,
            load=_load_vera_delta,
            strip_to_base=strip_vera,
            can_infer_exact_base_checkpoint=_always_exact_base_checkpoint,
            merge_for_save=_identity_model,
            is_mergeable=_entries_are_mergeable,
            is_merged=_entries_are_merged,
        ),
    )
)


def _codec_for_save(method: str) -> DeltaCodec:
    try:
        return _CODECS[method]
    except KeyError:
        supported = supported_methods_text(tuple(_CODECS))
        raise ValueError(
            f"Unsupported delta method {method!r}; currently {supported}."
        ) from None


def _codec_for_load(method: str) -> DeltaCodec:
    try:
        return _CODECS[method]
    except KeyError:
        raise FineTuneBundleError(f"Unsupported delta method {method!r}.") from None


def _validate_codec_config_families() -> None:
    codec_types = tuple(
        config_type for codec in _CODECS.values() for config_type in codec.config_types
    )
    declared_types = get_args(PEFTConfig)
    if len(codec_types) != len(set(codec_types)):
        raise RuntimeError("Delta codec config families contain duplicates.")
    if set(codec_types) != set(declared_types):
        raise RuntimeError(
            "Delta codec config families and PEFTConfig are out of synchronization."
        )


_validate_codec_config_families()


def _metadata_repr(value: Any) -> Any:
    if callable(value):
        return getattr(value, "__name__", "<callable>")
    if hasattr(value, "__dict__"):
        return {
            key: _metadata_repr(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    if isinstance(value, (tuple, list)):
        return tuple(_metadata_repr(item) for item in value)
    if isinstance(value, dict):
        return {key: _metadata_repr(item) for key, item in value.items()}
    return value


def _meristax_version() -> str:
    for name in ("meristax",):
        try:
            return package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            continue
    return ""


__all__ = (
    "load_calibration_artifacts",
    "load_delta",
    "load_finetune_bundle",
    "save_calibration_artifacts",
    "save_delta",
    "save_finetune_bundle",
)
