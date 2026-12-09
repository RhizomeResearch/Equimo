"""Fine-tuning delta and calibration serialization.

A fine-tuning bundle is a directory, local or in a Hugging Face Hub
repository::

    adapter_config.json             the bundle as JSON, naming its arrays
    adapter_model.safetensors       its arrays
    state.safetensors               the arrays of model_state, when it has any

Calibration artifacts are a ``calibration.json`` beside a
``calibration.safetensors``. A tensor file larger than ``max_shard_bytes``
is split into numbered shards, such as ``adapter_model-00001-of-00002.safetensors``.
Each array is named by :func:`meristax.core.paths.path_to_str` of its place
in the JSON document, which refers to it by that name, so nothing is pickled
or positional. The document records the SHA-256 of each tensor file, so a
load rejects tensor files from another save and corrupted bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from dataclasses import fields as dataclass_fields
from functools import cached_property
from pathlib import Path
from typing import Any, get_args, overload

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import numpy as np

from meristax import __version__, _hub
from meristax._checkpoint_limits import CheckpointLimits, limit_error, resolve_limits
from meristax._io import (
    atomic_directory,
    canonical_json,
    parse_document,
    preview,
    read_verified,
    require_fields,
    require_replaceable,
    validate_sha256,
)
from meristax._safetensors import (
    DEFAULT_MAX_SHARD_BYTES,
    SafetensorsHeader,
    plan_shards,
    read_safetensors_header,
    read_tensors,
    require_storable_dtype,
    require_within_limits,
    write_safetensors,
)
from meristax.core.paths import bind_state, state_arrays, state_index_paths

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
    metadata_strings,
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
    check_architecture_hash,
    extract_lora_delta,
    iter_adalora_modules,
    iter_fourierft_modules,
    iter_lora_fa_modules,
    iter_lora_modules,
    iter_randlora_modules,
    load_lora_delta,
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

_FORMAT_VERSION = 1
_ARRAY_MARKER = "__meristax_finetune_array__"
_TUPLE_MARKER = "__meristax_finetune_tuple__"
_MARKERS = frozenset((_ARRAY_MARKER, _TUPLE_MARKER))
_FEATURE_SPEC_CODEC = "meristax.finetune.FeatureSpec"
_FEATURE_SPEC_CODEC_VERSION = 2
# adapter_config.json names these FineTuneBundle fields after what they hold
# for the base model and the adapter; the other fields keep their names.
_DOCUMENT_NAMES = {
    "base_model_name": "base_model",
    "base_checkpoint_id": "base_digest",
    "adapter_config": "peft_config",
    "selector_spec": "trainable_spec",
}
_FIELD_NAMES = {name: field for field, name in _DOCUMENT_NAMES.items()}


@dataclass(frozen=True)
class _Layout:
    """An artifact directory: a JSON document and the ``safetensors`` files of its arrays.

    The document holds ``format``, ``format_version``, ``files`` (the SHA-256
    of each tensor file) and exactly ``fields``. Arrays go to the tensor file
    ``tensors`` (a name without ``.safetensors``), except those under a field
    named in ``field_tensors``, which go to that field's tensor file. A
    field's file is written only when the field holds arrays, while
    ``tensors`` always is, whole or in numbered shards.
    """

    format: str
    label: str
    writer: str
    document: str
    tensors: str
    field_tensors: Mapping[str, str]
    fields: frozenset[str]

    def stem_for(self, field_name: str) -> str:
        """The tensor file that stores the arrays of *field_name*."""

        return self.field_tensors.get(field_name, self.tensors)

    @property
    def stems(self) -> tuple[str, ...]:
        return (self.tensors, *self.field_tensors.values())

    @property
    def tensor_patterns(self) -> tuple[str, ...]:
        """Glob patterns of its tensor files, whole or sharded."""

        return tuple(
            name for stem in self.stems for name in _hub.tensor_file_patterns(stem)
        )

    @property
    def patterns(self) -> tuple[str, ...]:
        """Glob patterns of every file the directory may hold."""

        return (self.document, *self.tensor_patterns)

    @cached_property
    def own_file(self) -> re.Pattern[str]:
        return _hub.file_matcher(self.patterns)

    @cached_property
    def tensor_file(self) -> re.Pattern[str]:
        return _hub.file_matcher(self.tensor_patterns)

    @property
    def metadata(self) -> dict[str, str]:
        """The ``__metadata__`` of each of its tensor files."""

        return {"format": self.format, "format_version": str(_FORMAT_VERSION)}


_BUNDLE = _Layout(
    format="meristax.finetune.bundle",
    label="fine-tuning bundle",
    writer="save_delta or save_finetune_bundle",
    document=_hub.BUNDLE_DOCUMENT,
    tensors=_hub.BUNDLE_TENSORS,
    field_tensors={"model_state": _hub.BUNDLE_STATE},
    fields=frozenset(
        {
            _DOCUMENT_NAMES.get(field.name, field.name)
            for field in dataclass_fields(FineTuneBundle)
        }
        | {"has_state"}
    ),
)
_CALIBRATION = _Layout(
    format="meristax.finetune.calibration",
    label="calibration directory",
    writer="save_calibration_artifacts",
    document="calibration.json",
    tensors="calibration",
    field_tensors={},
    fields=frozenset({"artifacts"}),
)


def save_delta(
    model: PyTree,
    path: str | os.PathLike[str],
    *,
    base_model: PyTree | None = None,
    spec: Any | None = None,
    method: str = "lora",
    metadata: dict[str, Any] | None = None,
    model_state: eqx.nn.State | Mapping[str, Any] | None = None,
    recalibration_required: bool | None = None,
    feature_spec: FeatureSpec | None = None,
    tagger: Tagger | None = None,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
) -> FineTuneBundle:
    """Save a method delta bundle to the directory *path* and return it.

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
    store adapters only deliberately. Optimizers remain external. *path* is
    written as :func:`save_finetune_bundle` writes it, sharded past
    *max_shard_bytes*, so *metadata* must hold only JSON values, with finite
    numbers, and arrays.

    *model_state* is the ``eqx.nn.State`` of a stateful *model*, such as the
    BatchNorm statistics ``FineTunePlan.model_state`` carries: its arrays are
    stored under the path of their ``eqx.nn.StateIndex`` in *model*, and
    ``load_delta(..., state=)`` binds them to another process's state. A
    mapping of JSON values and arrays is stored as it is. Without either,
    pass ``recalibration_required=True`` for exports whose state must be
    recalibrated before evaluation.
    """

    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("save_delta path must be a str or os.PathLike.")
    if isinstance(model_state, eqx.nn.State):
        model_state = state_arrays(state_index_paths(model), model_state)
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
    save_finetune_bundle(path, bundle, max_shard_bytes=max_shard_bytes)
    return bundle


@overload
def load_delta(
    base_model: PyTree,
    path_or_bundle: str | os.PathLike[str] | FineTuneBundle,
    *,
    state: None = None,
    limits: CheckpointLimits | None = None,
) -> PyTree: ...


@overload
def load_delta(
    base_model: PyTree,
    path_or_bundle: str | os.PathLike[str] | FineTuneBundle,
    *,
    state: eqx.nn.State,
    limits: CheckpointLimits | None = None,
) -> tuple[PyTree, eqx.nn.State]: ...


def load_delta(
    base_model: PyTree,
    path_or_bundle: str | os.PathLike[str] | FineTuneBundle,
    *,
    state: eqx.nn.State | None = None,
    limits: CheckpointLimits | None = None,
) -> PyTree | tuple[PyTree, eqx.nn.State]:
    """Apply a delta bundle, or the bundle directory saved at a path, to *base_model*.

    Args:
        base_model: The model the bundle was trained on.
        path_or_bundle: The bundle, or the directory it was saved to.
        state: The ``eqx.nn.State`` of a stateful *base_model*, as
            ``eqx.nn.make_with_state`` returns it, to receive the state the
            bundle stores (see :func:`save_delta`). It is not modified.
        limits: Bounds on the files and tensors read from a bundle directory.

    Returns:
        The adapted model, and with *state* the stored state bound to it.

    Raises:
        FineTuneBundleError: If the bundle is malformed, exceeds *limits*,
            was saved for another architecture or base checkpoint, or stores
            no ``eqx.nn.State`` matching *state*.
    """

    bundle = (
        path_or_bundle
        if isinstance(path_or_bundle, FineTuneBundle)
        else _read_bundle(path_or_bundle, limits=limits)
    )
    _check_schema(bundle)
    _check_bundle_lineage_consistency(bundle)
    checked = _with_checked_entries(bundle)
    # The method's loader checks the architecture first, which reports a
    # mismatch more precisely than the base checkpoint hash below.
    model = _codec_for_load(bundle.method).load(base_model, checked)
    _check_base_checkpoint(base_model, bundle)
    model = _apply_trainable_delta(model, checked)
    if state is None:
        return model
    return model, _restore_model_state(model, bundle, state)


def save_finetune_bundle(
    path: str | os.PathLike[str],
    bundle: FineTuneBundle,
    *,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
) -> FineTuneBundle:
    """Write *bundle* to the directory *path*, replacing it atomically, and return it.

    The directory holds ``adapter_config.json``, ``adapter_model.safetensors``
    and, when ``bundle.model_state`` holds arrays, ``state.safetensors``. A
    tensor file larger than *max_shard_bytes* is split into numbered shards,
    such as ``adapter_model-00001-of-00002.safetensors``. Repeated saves of
    the same bundle are byte-identical.

    Raises:
        TypeError: If the bundle holds a value JSON and ``safetensors`` cannot
            represent, such as an Equinox module, a complex array or an
            ``eqx.nn.State``, which :func:`save_delta` names by its model.
        ValueError: If the bundle holds a non-finite float, such as a ``nan``
            metric in its metadata, or a dictionary key Meristax reserves, if
            *max_shard_bytes* is not a positive integer, or if *path* holds
            files that are not part of a bundle, which a save never deletes.
        FineTuneBundleError: If the bundle's schema is invalid.
    """

    _check_schema(bundle)
    if isinstance(bundle.model_state, eqx.nn.State):
        raise TypeError(
            "bundle.model_state is an eqx.nn.State, whose arrays are named by the "
            "StateIndex paths of a model; save it with save_delta(model, path, "
            "model_state=state)."
        )
    _write_artifact(path, _BUNDLE, _bundle_fields(bundle), max_shard_bytes)
    return bundle


def load_finetune_bundle(
    path: str | os.PathLike[str],
    base_model: PyTree | None = None,
    *,
    limits: CheckpointLimits | None = None,
) -> FineTuneBundle | PyTree:
    """Load the bundle directory at *path*, or apply it when *base_model* is given.

    The JSON document and every ``safetensors`` header are checked against
    each other and against *limits* before any array is read, and each
    tensor file against the SHA-256 the document records as it is read.

    Raises:
        FileNotFoundError: If *path* holds no ``adapter_config.json``.
        FineTuneBundleError: If the bundle is malformed, corrupted or exceeds
            *limits*.
    """

    bundle = _read_bundle(path, limits=limits)
    if base_model is None:
        return bundle
    return load_delta(base_model, bundle)


def push_bundle_to_hub(
    repo_id: str,
    path_or_bundle: str | os.PathLike[str] | FineTuneBundle,
    *,
    base_model: str | None = None,
    subfolder: str | None = None,
    private: bool | None = None,
    token: str | None = None,
    commit_message: str = "Upload Meristax fine-tuning bundle",
    card_metadata: dict[str, Any] | None = None,
    limits: CheckpointLimits | None = None,
) -> str:
    """Upload a fine-tuning bundle to a Hub model repository in one commit.

    A saved bundle directory is checked as :func:`load_finetune_bundle`
    checks it, and its files are uploaded as they are; their SHA-256, which
    the upload computes anyway, must match the document's. A
    :class:`FineTuneBundle` is first saved into a temporary
    directory; set ``TMPDIR`` to a disk-backed directory when the default
    one is in memory and the bundle is large. The repository is created
    when missing, and the commit replaces the bundle already at the target
    folder.

    Args:
        repo_id: The Hub model repository, ``"org/name"``.
        path_or_bundle: The bundle, as :func:`save_delta` returns it, or the
            directory it was saved to.
        base_model: The Hub repository of the model the bundle adapts, such
            as ``"RhizomeResearch/dinov3-vitl16-pretrain-lvd1689m"``. The
            model card links it as ``base_model`` and loads it in its usage
            example.
        subfolder: Upload into this directory of the repository instead of
            its root.
        private: Visibility of a repository this call creates; ``None`` uses
            the Hub's default. An existing repository keeps its own.
        token: Hugging Face token; ``None`` uses the logged-in user or
            ``HF_TOKEN``.
        commit_message: The message of the upload commit.
        card_metadata: More front matter for the ``README.md`` a root upload
            writes (``license``, ``tags``, ...). The card always sets
            ``library_name: meristax`` and starts its tags with ``jax``,
            ``equinox``, ``meristax`` and the bundle's method.
        limits: Bounds on the saved bundle's files and tensors.

    Returns:
        The commit SHA, which pins this upload as a revision.

    Raises:
        ValueError: If *subfolder* is given with *base_model* or
            *card_metadata*, since a subfolder upload writes no card, if a
            saved tensor file changed after its save, or if the target folder
            holds a Meristax model checkpoint, whose ``state.safetensors`` the
            bundle would replace.
        FineTuneBundleError: If the saved bundle is malformed or exceeds
            *limits*.
    """

    _hub.require_root_card(
        subfolder, base_model=base_model, card_metadata=card_metadata
    )
    with ExitStack() as stack:
        if isinstance(path_or_bundle, FineTuneBundle):
            staging = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="meristax-push-")
            )
            directory = Path(staging) / "bundle"
            save_finetune_bundle(directory, path_or_bundle)
        else:
            directory = Path(path_or_bundle)
        saved = _open_artifact(directory, _BUNDLE, limits)
        files: dict[str, Path | bytes] = {
            file: directory / file for file in (_BUNDLE.document, *saved.headers)
        }
        if subfolder is None:
            files["README.md"] = _bundle_card(
                repo_id, saved.document["method"], base_model, card_metadata
            ).encode()
        return _hub.push_artifact_to_hub(
            repo_id,
            files,
            kind="bundle",
            digests=saved.digests,
            subfolder=subfolder,
            private=private,
            token=token,
            commit_message=commit_message,
        )


def save_calibration_artifacts(
    path: str | os.PathLike[str],
    artifacts: Mapping[str, CalibrationArtifact],
) -> dict[str, CalibrationArtifact]:
    """Validate *artifacts* and write them to the directory *path*, replacing it atomically.

    The directory holds ``calibration.json`` and ``calibration.safetensors``.

    Raises:
        ValueError: If the artifacts are inconsistent or hold a non-finite
            float, or *path* holds files that are not part of calibration
            artifacts.
    """

    from .calibration import validate_calibration_artifacts

    validate_calibration_artifacts(artifacts)
    resolved = dict(artifacts)
    payload = {
        logical_id: _fields_of(artifact) for logical_id, artifact in resolved.items()
    }
    _write_artifact(path, _CALIBRATION, {"artifacts": payload})
    return resolved


def load_calibration_artifacts(
    path: str | os.PathLike[str],
    *,
    limits: CheckpointLimits | None = None,
) -> dict[str, CalibrationArtifact]:
    """Load and validate the calibration artifacts saved in the directory *path*.

    Raises:
        FileNotFoundError: If *path* holds no ``calibration.json``.
        FineTuneBundleError: If the artifacts are malformed, corrupted or
            exceed *limits*.
    """

    from .calibration import validate_calibration_artifacts

    payload = _read_artifact(path, _CALIBRATION, limits)["artifacts"]
    if not isinstance(payload, dict):
        raise FineTuneBundleError(
            f"{_CALIBRATION.document} artifacts must be an object."
        )
    artifacts = {
        logical_id: CalibrationArtifact(
            **_require_fields(
                artifact, CalibrationArtifact, f"Calibration artifact {logical_id!r}"
            )
        )
        for logical_id, artifact in payload.items()
    }
    validate_calibration_artifacts(artifacts)
    return artifacts


@dataclass(frozen=True)
class _Artifact:
    """An artifact directory whose document, headers and limits have been checked.

    ``document`` holds the fields as stored, arrays still referred to by name.
    """

    directory: Path
    label: str
    document: dict[str, Any]
    headers: dict[str, SafetensorsHeader]
    digests: dict[str, str]

    def fields(self) -> dict[str, Any]:
        """Read every tensor, checking each file's digest, and return the fields."""

        tensors: dict[str, jax.Array] = {}
        for file, header in self.headers.items():
            tensors |= read_tensors(
                self.directory / file,
                header,
                _adopt,
                label=f"{self.label}: {file}",
                expected_digest=self.digests[file],
            )
        return {
            name: _decode_value(value, tensors) for name, value in self.document.items()
        }


def _adopt(array: np.ndarray) -> jax.Array:
    # The buffer belongs to this load alone, so the device may adopt it
    # instead of copying it.
    return jax.device_put(array, may_alias=True)


def _read_bundle(
    path: str | os.PathLike[str], *, limits: CheckpointLimits | None = None
) -> FineTuneBundle:
    bundle = _bundle_from_fields(_read_artifact(path, _BUNDLE, limits))
    _check_schema(bundle)
    return bundle


class _Entry(Mapping[str, Any]):
    """A read-only view of a stored delta entry whose missing fields raise
    ``FineTuneBundleError`` naming them, while other ``KeyError`` stay bugs."""

    def __init__(self, fields: Mapping[str, Any], label: str) -> None:
        self._fields = fields
        self._label = label

    def __getitem__(self, name: str) -> Any:
        try:
            value = self._fields[name]
        except KeyError:
            raise FineTuneBundleError(
                f"{self._label} lacks the field {name!r}; save the bundle again."
            ) from None
        if isinstance(value, Mapping):
            return _Entry(value, f"{self._label}.{name}")
        return value

    def __contains__(self, name: object) -> bool:
        return name in self._fields

    def get(self, key: object, default: Any = None, /) -> Any:
        # Fields only some entry kinds carry are read with get.
        return self[key] if isinstance(key, str) and key in self._fields else default

    def __iter__(self) -> Iterator[str]:
        return iter(self._fields)

    def __len__(self) -> int:
        return len(self._fields)


def _with_checked_entries(bundle: FineTuneBundle) -> FineTuneBundle:
    """*bundle* with its delta entries read through :class:`_Entry` views."""

    def checked(tree: Any, name: str) -> Any:
        # Prompt and prefix deltas store no entries.
        if not isinstance(tree, Mapping) or "entries" not in tree:
            return tree
        entries = [
            _Entry(entry, f"{name}.entries.{index}")
            for index, entry in enumerate(tree["entries"])
        ]
        return {**tree, "entries": entries}

    return replace(
        bundle,
        adapter_config=checked(bundle.adapter_config, "peft_config"),
        delta_tree=checked(bundle.delta_tree, "delta_tree"),
    )


def _restore_model_state(
    model: PyTree, bundle: FineTuneBundle, state: eqx.nn.State
) -> eqx.nn.State:
    """Bind the state *bundle* stores, as :func:`save_delta` names it, to *model*."""

    stored = bundle.model_state
    if not isinstance(stored, Mapping) or not _holds_arrays(stored):
        raise FineTuneBundleError(
            "The bundle stores no eqx.nn.State; omit state=, or save the bundle "
            "with save_delta(..., model_state=state)."
        )
    paths = state_index_paths(model)
    expected = state_arrays(paths, state)
    if stored.keys() != expected.keys():
        missing, extra = (
            expected.keys() - stored.keys(),
            stored.keys() - expected.keys(),
        )
        raise FineTuneBundleError(
            "The bundle's model_state does not match the state of the adapted "
            f"model: it lacks {preview(missing) or 'nothing'} and also holds "
            f"{preview(extra) or 'nothing'}."
        )
    differing = [
        name
        for name, leaf in expected.items()
        if not eqx.is_array(stored[name])
        or (stored[name].shape, stored[name].dtype) != (leaf.shape, leaf.dtype)
    ]
    if differing:
        raise FineTuneBundleError(
            f"The bundle stores the state {preview(differing)} with another shape "
            "or dtype than the adapted model's state."
        )
    return bind_state(paths, state, stored)


def _write_artifact(
    path: str | os.PathLike[str],
    layout: _Layout,
    fields: Mapping[str, Any],
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
) -> None:
    """Write *fields* as the artifact directory *layout* describes."""

    path = Path(path)
    require_replaceable(path, layout.own_file.fullmatch, artifact=layout.label)
    arrays: dict[str, dict[str, Any]] = {layout.tensors: {}}
    document: dict[str, Any] = {}
    for name, value in fields.items():
        stem_arrays = arrays.setdefault(layout.stem_for(name), {})
        document[name] = _encode_value(value, stem_arrays, (name,))
    shards = {
        stem: plan_shards(stem_arrays, max_shard_bytes)
        for stem, stem_arrays in arrays.items()
        if stem_arrays or stem == layout.tensors
    }
    with atomic_directory(path) as staging:
        digests = {}
        for stem, stem_shards in shards.items():
            names = _hub.tensor_file_names(stem, len(stem_shards))
            for file, shard in zip(names, stem_shards, strict=True):
                digest = hashlib.sha256()
                write_safetensors(staging / file, shard, layout.metadata, digest=digest)
                digests[file] = digest.hexdigest()
        document |= {
            "format": layout.format,
            "format_version": _FORMAT_VERSION,
            "files": digests,
        }
        (staging / layout.document).write_bytes(
            canonical_json(document, label=f"{layout.document} of {path}")
        )


def _read_artifact(
    path: str | os.PathLike[str], layout: _Layout, limits: CheckpointLimits | None
) -> dict[str, Any]:
    """Return the fields of the artifact directory at *path*, its arrays loaded."""

    artifact = _open_artifact(path, layout, limits)
    with _as_bundle_error():
        return artifact.fields()


def _open_artifact(
    path: str | os.PathLike[str], layout: _Layout, limits: CheckpointLimits | None
) -> _Artifact:
    """Check the document, headers and *limits* of an artifact directory, reading no array."""

    directory = Path(path)
    label = f"{layout.label.capitalize()} {directory}"
    if directory.is_file():
        raise FineTuneBundleError(
            f"{label} is a file. Meristax {__version__} reads the directory "
            f"{layout.writer} writes, and no longer reads the .tar.lz4 archives "
            "of earlier versions; save it again with this version."
        )
    if not (directory / layout.document).is_file():
        raise FileNotFoundError(
            f"{label} has no {layout.document}; pass the directory that "
            f"{layout.writer} wrote."
        )
    limits = resolve_limits(limits)
    with _as_bundle_error():
        document = _read_document(directory, layout, limits, label)
        digests = _file_digests(document.pop("files"), layout, label)
        stored = {
            entry.name
            for entry in directory.iterdir()
            if layout.tensor_file.fullmatch(entry.name)
        }
        if stored != digests.keys():
            raise ValueError(
                f"{label} holds the tensor files {preview(stored) or 'none'}, but "
                f"{layout.document} lists {preview(digests) or 'none'}."
            )
        if len(digests) > limits.max_shard_count:
            raise limit_error(
                f"{label} tensor file count",
                "max_shard_count",
                len(digests),
                limits.max_shard_count,
            )
        expected = _tensor_names_by_stem(document, layout, label)
        listed = _files_by_stem(digests, layout, label)
        if listed.keys() != expected.keys():
            raise ValueError(
                f"{label}: {layout.document} refers to tensors of "
                f"{', '.join(sorted(expected))}, but lists files of "
                f"{', '.join(sorted(listed))}."
            )
        headers = {}
        for stem, files in listed.items():
            names: set[str] = set()
            for file in files:
                file_label = f"{label}: {file}"
                header = read_safetensors_header(
                    directory / file, limits, label=file_label
                )
                if header.metadata != layout.metadata:
                    raise ValueError(f"{file_label} was not saved as a {layout.label}.")
                if names & header.tensors.keys():
                    raise ValueError(f"{file_label} repeats tensors of another shard.")
                names |= header.tensors.keys()
                headers[file] = header
            if names != expected[stem]:
                raise ValueError(
                    f"{label}: the {stem} tensor files do not hold the tensors "
                    f"{layout.document} refers to."
                )
        require_within_limits(
            (entry for header in headers.values() for entry in header.tensors.values()),
            limits,
            label=label,
        )
    return _Artifact(directory, label, document, headers, digests)


def _read_document(
    directory: Path, layout: _Layout, limits: CheckpointLimits, label: str
) -> dict[str, Any]:
    """Return the JSON document of an artifact without ``format`` and ``format_version``."""

    document_label = f"{label}: {layout.document}"
    data = read_verified(
        directory / layout.document,
        None,
        max_bytes=limits.max_metadata_bytes,
        label=document_label,
    )
    document = parse_document(
        data,
        format=layout.format,
        version=_FORMAT_VERSION,
        fields={"files", *layout.fields},
        artifact=layout.label,
        label=document_label,
    )
    del document["format"], document["format_version"]
    return document


def _file_digests(value: Any, layout: _Layout, label: str) -> dict[str, str]:
    """Check the ``files`` table of a document: tensor file name to SHA-256."""

    if not isinstance(value, dict) or not all(
        layout.tensor_file.fullmatch(file) and isinstance(digest, str)
        for file, digest in value.items()
    ):
        raise ValueError(
            f"{label}: {layout.document} needs a files object mapping its tensor "
            "files to their SHA-256."
        )
    return {
        file: validate_sha256(digest, label=f"{label}: SHA-256 of {file}")
        for file, digest in value.items()
    }


def _files_by_stem(
    digests: Mapping[str, str], layout: _Layout, label: str
) -> dict[str, list[str]]:
    """Group the listed tensor files by tensor file, checking each is whole or complete."""

    grouped = {}
    for stem in layout.stems:
        files = sorted(
            file
            for file in digests
            if file == f"{stem}.safetensors" or file.startswith(f"{stem}-")
        )
        if files and files != _hub.tensor_file_names(stem, len(files)):
            raise ValueError(
                f"{label}: {layout.document} lists {preview(files)}, which are "
                f"neither {stem}.safetensors nor a complete set of its shards."
            )
        if files:
            grouped[stem] = files
    return grouped


def _tensor_names_by_stem(
    document: Mapping[str, Any], layout: _Layout, label: str
) -> dict[str, set[str]]:
    """Return the tensor names *document* refers to, by the tensor file that stores them."""

    names: dict[str, set[str]] = {layout.tensors: set()}
    seen: set[str] = set()
    for field_name, value in document.items():
        for name in _tensor_names(value):
            if name in seen:
                raise ValueError(
                    f"{label}: {layout.document} refers to tensor {name!r} twice."
                )
            seen.add(name)
            names.setdefault(layout.stem_for(field_name), set()).add(name)
    return names


@contextmanager
def _as_bundle_error() -> Generator[None]:
    """Report what is wrong with an artifact's files as ``FineTuneBundleError``."""

    try:
        yield
    except FineTuneBundleError:
        raise
    except ValueError as error:
        raise FineTuneBundleError(str(error)) from error


def _bundle_card(
    repo_id: str,
    method: str,
    base_model: str | None,
    card_metadata: Mapping[str, Any] | None,
) -> str:
    """Return the ``README.md`` of a bundle uploaded to *repo_id*."""

    if base_model is None:
        adapts = ""
        imports = ""
        base = "...  # the model this bundle was trained on"
    else:
        card_metadata = {**(card_metadata or {}), "base_model": base_model}
        adapts = f" for [{base_model}](https://huggingface.co/{base_model})"
        imports = "import meristax\n"
        base = f'meristax.from_pretrained("{base_model}")'
    return _hub.render_card(
        repo_id,
        tags=[method],
        card_metadata=card_metadata,
        body=(
            f"A [Meristax](https://pypi.org/project/meristax/) `{method}` "
            f"fine-tuning bundle{adapts}.\n\n"
            "```python\n"
            f"{imports}"
            "import meristax.finetune as mxft\n"
            "from huggingface_hub import snapshot_download\n\n"
            f"base = {base}\n"
            f'model = mxft.load_delta(base, snapshot_download("{repo_id}"))\n'
            "```\n"
        ),
    )


def _fields_of(value: Any) -> dict[str, Any]:
    """The fields of a dataclass instance, by name."""

    return {field.name: getattr(value, field.name) for field in dataclass_fields(value)}


def _require_fields(payload: Any, cls: type[Any], what: str) -> dict[str, Any]:
    """Return *payload* if it is an object holding exactly the fields of *cls*."""

    with _as_bundle_error():
        return require_fields(
            payload, [field.name for field in dataclass_fields(cls)], label=what
        )


def _bundle_fields(bundle: FineTuneBundle) -> dict[str, Any]:
    fields = _fields_of(bundle) | {
        "feature_spec": _feature_spec_to_payload(bundle.feature_spec),
        "trainable_labels": _labels_to_metadata(bundle.trainable_labels),
        "lineage": _lineage_to_dict(bundle.lineage),
    }
    return {
        _DOCUMENT_NAMES.get(name, name): value for name, value in fields.items()
    } | {"has_state": _holds_arrays(bundle.model_state)}


def _bundle_from_fields(fields: dict[str, Any]) -> FineTuneBundle:
    has_state = fields.pop("has_state")
    if has_state is not _holds_arrays(fields["model_state"]):
        raise FineTuneBundleError(
            f"{_BUNDLE.document} sets has_state to {has_state!r}, which does not "
            "match whether its model_state holds arrays."
        )
    fields["lineage"] = _lineage_from_dict(fields["lineage"])
    fields["feature_spec"] = _feature_spec_from_payload(fields["feature_spec"])
    return FineTuneBundle(
        **{_FIELD_NAMES.get(name, name): value for name, value in fields.items()}
    )


def _holds_arrays(tree: Any) -> bool:
    return any(eqx.is_array(leaf) for leaf in jtu.tree_leaves(tree))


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
    if version != _FEATURE_SPEC_CODEC_VERSION:
        raise FineTuneBundleError(
            "Unsupported FeatureSpec codec version="
            f"{version!r}; expected {_FEATURE_SPEC_CODEC_VERSION}."
        )
    value = _require_fields(
        payload["value"], FeatureSpec, f"FeatureSpec codec version {version} value"
    )
    try:
        return FeatureSpec(**value)
    except (TypeError, ValueError) as error:
        raise FineTuneBundleError(
            f"Invalid FeatureSpec codec value: {error}"
        ) from error


def _encode_value(value: Any, tensors: dict[str, Any], path: TreePath) -> Any:
    """Return *value* as JSON, moving each array into *tensors* under its path name."""

    if eqx.is_array(value):
        name = path_to_str(path)
        require_storable_dtype(value.dtype, label=f"Array {name!r}")
        tensors[name] = value
        return {_ARRAY_MARKER: name}
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(
            f"{path_to_str(path)} is {value}, which JSON cannot store; store it "
            "as a string or an array instead."
        )
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (tuple, list)):
        items = [
            _encode_value(item, tensors, (*path, index))
            for index, item in enumerate(value)
        ]
        return {_TUPLE_MARKER: items} if isinstance(value, tuple) else items
    if isinstance(value, dict):
        encoded: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    "FineTuneBundle serialization only supports string dictionary keys; "
                    f"got {key!r}."
                )
            if key in _MARKERS:
                raise ValueError(
                    f"{path_to_str(path)} uses the key {key!r}, which Meristax "
                    "reserves to mark arrays and tuples; rename it."
                )
            encoded[key] = _encode_value(item, tensors, (*path, key))
        return encoded
    raise TypeError(
        "FineTuneBundle contains a value that cannot be serialized without pickle: "
        f"{type(value).__name__}."
    )


def _tensor_names(encoded: Any) -> Iterator[str]:
    """Yield the names of the tensors an encoded value refers to, checking its markers."""

    if isinstance(encoded, dict):
        if not encoded.keys() & _MARKERS:
            encoded = list(encoded.values())
        elif len(encoded) == 1 and isinstance(encoded.get(_ARRAY_MARKER), str):
            yield encoded[_ARRAY_MARKER]
            return
        elif len(encoded) == 1 and isinstance(encoded.get(_TUPLE_MARKER), list):
            encoded = encoded[_TUPLE_MARKER]
        else:
            raise ValueError(f"Invalid array or tuple reference {encoded!r}.")
    if isinstance(encoded, list):
        for value in encoded:
            yield from _tensor_names(value)


def _decode_value(encoded: Any, tensors: Mapping[str, Any]) -> Any:
    """Invert :func:`_encode_value` on a value :func:`_tensor_names` has checked."""

    if isinstance(encoded, dict):
        if _ARRAY_MARKER in encoded:
            return tensors[encoded[_ARRAY_MARKER]]
        if _TUPLE_MARKER in encoded:
            return tuple(
                _decode_value(item, tensors) for item in encoded[_TUPLE_MARKER]
            )
        return {key: _decode_value(value, tensors) for key, value in encoded.items()}
    if isinstance(encoded, list):
        return [_decode_value(item, tensors) for item in encoded]
    return encoded


def _labels_to_metadata(labels: Any) -> dict[str, str]:
    if labels is None:
        return {}
    return {
        path_to_str(key_path_to_path(key_path)): leaf
        for key_path, leaf in jtu.tree_leaves_with_path(labels)
        if isinstance(leaf, str)
    }


def _lineage_to_dict(lineage: ModelLineage) -> dict[str, Any]:
    return _fields_of(lineage) | {
        "parent_lineages": tuple(
            _lineage_to_dict(item) for item in lineage.parent_lineages
        ),
        "notes": dict(lineage.notes),
    }


def _lineage_from_dict(data: Any) -> ModelLineage:
    fields = _require_fields(data, ModelLineage, "Bundle lineage")
    if not isinstance(fields["parent_lineages"], tuple):
        raise FineTuneBundleError("Bundle lineage parent_lineages must be a tuple.")
    fields["parent_lineages"] = tuple(
        map(_lineage_from_dict, fields["parent_lineages"])
    )
    return ModelLineage(**fields)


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
    check_architecture_hash(base_model, bundle, "Prompt")
    return PromptedModel(
        base_model,
        tuple(bundle.adapter_config["prompts"]),
        _prompt_config_from_dict(
            bundle.adapter_config["config"],
            bundle.adapter_config["config_class"],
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
    check_architecture_hash(base_model, bundle, "Prefix")
    return PrefixTunedModel(
        base_model,
        tuple(bundle.adapter_config["prefixes"]),
        _prefix_config_from_dict(bundle.adapter_config["config"]),
        prefix_projections=tuple(
            None if state is None else _prefix_projection_from_state(state)
            for state in bundle.adapter_config["prefix_projections"]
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

    check_architecture_hash(base_model, bundle, method_name)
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
        mergeable=bool(entry["mergeable"]),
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
    projection_segments = segments_from_entries(entry["projection_segments"])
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
        mergeable=bool(entry["mergeable"]),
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
        shared=bool(entry["shared"]),
        frozen_A_init=entry["frozen_A_init"],
        frozen_B_init=entry["frozen_B_init"],
        mergeable=bool(entry["mergeable"]),
        vera_A=entry["vera_A"],
        vera_B=entry["vera_B"],
        vera_input_scale=entry["vera_input_scale"],
        vera_output_scale=entry["vera_output_scale"],
        basis_generation=entry["basis_generation"],
        basis_key_data=tuple(entry["basis_key_data"]),
        basis_pool_key=tuple(entry["basis_pool_key"]),
        share_scope=entry["share_scope"],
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
        dropout=float(entry["dropout"]),
        eps=float(entry["eps"]),
        norm_gradient=entry["norm_gradient"],
        norm_impl=entry["norm_impl"],
        train_base=bool(entry["train_base"]),
        mergeable=bool(entry["mergeable"]),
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
    stats.setdefault("meristax_source_revision", __version__)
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
        model_revision=bundle.lineage.model_revision or __version__,
    )
    return replace(
        bundle,
        base_checkpoint_id=base_checkpoint_id,
        base_model_name=bundle.base_model_name or _model_name(metadata_model),
        base_model_config=bundle.base_model_config or _model_config(metadata_model),
        meristax_version=bundle.meristax_version or __version__,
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


def _entry_metadata(entry: Mapping[str, Any]) -> dict[str, str]:
    # Only some entry kinds carry metadata.
    return metadata_strings(entry.get("metadata", ()))


def _model_state_hash(model_state: Any | None) -> str | None:
    if model_state is None:
        return None
    digest = hashlib.sha256()

    def update(value: Any) -> None:
        if eqx.is_array(value):
            array = np.ascontiguousarray(value)
            digest.update(b"array")
            digest.update(str(array.shape).encode())
            digest.update(str(array.dtype).encode())
            digest.update(array.reshape(-1).view(np.uint8))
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


def _checkpoint_hash(tree: PyTree) -> str:
    return hash_inexact_pytree(
        tree,
        include_head=True,
        include_values=True,
        logical_ids_only=False,
        prefix="sha256:",
    )


def _check_base_checkpoint(base_model: PyTree, bundle: FineTuneBundle) -> None:
    expected = bundle.base_checkpoint_id or bundle.lineage.base_value_hash
    if not expected or not expected.startswith("sha256:"):
        return
    # The method's loader reports an architecture mismatch more precisely.
    if bundle.architecture_hash and bundle.architecture_hash != architecture_hash(
        base_model
    ):
        return
    actual = _checkpoint_hash(base_model)
    if actual != expected:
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


_PROMPT_CONFIGS = {
    config_type.__name__: config_type
    for config_type in (
        PromptConfig,
        SoftPromptConfig,
        PTuningV2Config,
        VPTDeepConfig,
        VPTShallowConfig,
    )
}


def _prompt_config_from_dict(config: dict[str, Any], class_name: str) -> PromptConfig:
    if class_name not in _PROMPT_CONFIGS:
        raise FineTuneBundleError(f"Unknown prompt config class {class_name!r}.")
    return _PROMPT_CONFIGS[class_name](**config)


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


__all__ = (
    "load_calibration_artifacts",
    "load_delta",
    "load_finetune_bundle",
    "push_bundle_to_hub",
    "save_calibration_artifacts",
    "save_delta",
    "save_finetune_bundle",
)
