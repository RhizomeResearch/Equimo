"""Configuration shells for Meristax fine-tuning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

import equinox as eqx

from meristax.core.parameters import DEFAULT_NO_DECAY_TAGS

from ._typing import LeafPredicate, Path, PyTree

TrainableMode = Literal[
    "frozen",
    "head",
    "head_plus_norm",
    "norm",
    "bias",
    "scale_shift",
    "partial",
    "surgical",
    "full",
    "peft",
]

DepthAxis = Literal["block", "stage", "module"]
TargetKind = Literal["module", "leaf", "projection_segment"]
IdentityStability = Literal["model_owned", "path_derived"]


@dataclass(frozen=True)
class TargetSpec:
    """Describe model leaves selected by paths, semantic tags, or predicates.

    ``predicate`` sees each leaf's path and value (and whole Equinox layers);
    ``info_predicate`` sees each leaf's resolved ``ParamInfo``: the tagger's
    tags, the tags its modules declare, and its depth.
    """

    tags_all: tuple[str, ...] = ()
    tags_any: tuple[str, ...] = ()
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    predicate: LeafPredicate | None = None
    min_depth: int | None = None
    max_depth: int | None = None
    target_kind: TargetKind = "leaf"
    allow_empty: bool = False
    expected_logical_ids: tuple[str, ...] | None = None
    info_predicate: Callable[[ParamInfo], bool] | None = None


@dataclass(frozen=True)
class TrainableSpec:
    """Describe the intended trainability policy for a model."""

    mode: TrainableMode
    target: TargetSpec | None = None
    freeze: TargetSpec | None = None
    train_head: bool = True
    train_norm: bool = False
    train_bias: bool = False
    depth_range: tuple[int, int] | None = None
    method_name: str | None = None
    expected_logical_ids: tuple[str, ...] | None = None


@dataclass(frozen=True)
class StatePolicy:
    """Training-state semantics for stateful Equinox models."""

    training: Literal[
        "frozen",
        "microbatch_sequential",
        "optimizer_step_aggregate",
        "external",
    ] = "frozen"
    sam_second_pass: Literal["discard", "reuse_first_pass", "update"] = "discard"
    averaging: Literal[
        "do_not_average",
        "average_arrays",
        "recalibrate",
    ] = "recalibrate"


@dataclass(frozen=True)
class WeightLayout:
    """Logical layout metadata for matrix or convolution weights."""

    physical: Literal["out_in", "in_out", "conv_oihw", "conv_hwio"] = "out_in"
    input_axis: int = 1
    output_axis: int = 0
    groups: int = 1


@dataclass(frozen=True)
class ProjectionSegment:
    """Logical segment inside a fused projection weight."""

    name: Literal["q", "k", "v", "o", "gate", "up", "down", "custom"]
    axis: int
    start: int
    stop: int


@dataclass(frozen=True)
class ParamIdentity:
    """Stable logical identity for an optimizable or mergeable parameter."""

    logical_id: str
    module_id: str
    leaf_role: str
    physical_path: Path
    tags: frozenset[str]
    depth: int | None
    alias_group: str | None
    layout: WeightLayout | None
    segment: ProjectionSegment | None


@dataclass(frozen=True)
class FeatureSpec:
    """Executable feature endpoint, layout, readout, and preprocessing contract."""

    endpoint: str
    output_layout: Literal["BNC", "BCHW", "BTC", "BCT", "BC"]
    token_selection: Literal[
        "all",
        "cls",
        "patches",
        "frames",
        "last_valid",
        "custom",
    ]
    pooling: str | None
    mask_field: str | None = None
    exclude_prompt_tokens: bool = True
    normalize: Literal["none", "l2", "standardize"] = "none"
    layer_aggregation: Mapping[str, Any] | None = None
    preprocessing_fingerprint: str | None = None
    endpoint_options: Mapping[str, Any] | None = None
    return_metadata: bool = False

    def __post_init__(self) -> None:
        layouts = {"BNC", "BCHW", "BTC", "BCT", "BC"}
        selections = {"all", "cls", "patches", "frames", "last_valid", "custom"}
        normalizations = {"none", "l2", "standardize"}
        pools = {
            None,
            "none",
            "native",
            "cls",
            "cls_patch_mean",
            "global_avg",
            "mean_token",
            "mean_patch",
            "mean_frame",
            "attention",
            "gem",
            "last_token",
        }
        if not self.endpoint:
            raise ValueError("FeatureSpec.endpoint must be a non-empty endpoint path.")
        if self.output_layout not in layouts:
            raise ValueError(
                f"Unsupported FeatureSpec.output_layout {self.output_layout!r}."
            )
        if self.token_selection not in selections:
            raise ValueError(
                f"Unsupported FeatureSpec.token_selection {self.token_selection!r}."
            )
        if self.token_selection == "custom":
            raise ValueError(
                "FeatureSpec.token_selection='custom' has no executable callback "
                "in the portable contract."
            )
        if self.pooling not in pools:
            raise ValueError(f"Unsupported FeatureSpec.pooling {self.pooling!r}.")
        if self.normalize not in normalizations:
            raise ValueError(f"Unsupported FeatureSpec.normalize {self.normalize!r}.")
        if self.mask_field is not None and not self.mask_field.isidentifier():
            raise ValueError(
                "FeatureSpec.mask_field must name one endpoint argument directly."
            )
        if not isinstance(self.return_metadata, bool):
            raise ValueError("FeatureSpec.return_metadata must be a boolean.")
        if self.endpoint_options is not None:
            self._validate_endpoint_options(self.endpoint_options)

        pooling = "none" if self.pooling is None else self.pooling
        if self.output_layout == "BC" and (
            self.token_selection != "all" or pooling != "none"
        ):
            raise ValueError(
                "FeatureSpec output_layout='BC' only supports token_selection='all' "
                "with no pooling."
            )
        if self.output_layout == "BCHW" and (
            self.token_selection != "all"
            or pooling not in {"none", "global_avg", "gem"}
        ):
            raise ValueError(
                "FeatureSpec output_layout='BCHW' supports only all features with "
                "pooling none, global_avg, or gem."
            )
        if self.token_selection in {"cls", "last_valid"} and pooling != "none":
            raise ValueError(
                f"FeatureSpec token_selection={self.token_selection!r} already "
                "produces one feature vector and cannot also pool."
            )
        if self.token_selection == "patches" and pooling not in {
            "none",
            "mean_patch",
            "global_avg",
            "gem",
            "attention",
        }:
            raise ValueError(
                "FeatureSpec token_selection='patches' requires patch-compatible "
                "pooling."
            )
        if self.token_selection == "frames" and pooling not in {
            "none",
            "mean_frame",
            "mean_token",
            "global_avg",
            "gem",
            "attention",
        }:
            raise ValueError(
                "FeatureSpec token_selection='frames' requires frame-compatible "
                "pooling."
            )
        if pooling == "native" and self.token_selection != "all":
            raise ValueError(
                "FeatureSpec pooling='native' requires token_selection='all'."
            )
        if self.mask_field is not None and not (
            self.token_selection == "last_valid"
            or pooling in {"mean_token", "mean_frame", "last_token", "attention"}
        ):
            raise ValueError(
                "FeatureSpec.mask_field requires masked token/frame pooling or "
                "token_selection='last_valid'."
            )

        if self.layer_aggregation is not None:
            keys = set(self.layer_aggregation)
            if keys != {"method"}:
                raise ValueError(
                    "FeatureSpec.layer_aggregation only accepts a 'method' field."
                )
            method = self.layer_aggregation["method"]
            if method not in {"last", "mean", "concat", "separate"}:
                raise ValueError(
                    f"Unsupported FeatureSpec layer aggregation method {method!r}."
                )

    @staticmethod
    def _validate_endpoint_options(options: Mapping[str, Any]) -> None:
        if not isinstance(options, Mapping):
            raise ValueError("FeatureSpec.endpoint_options must be a mapping.")
        unknown = set(options) - {"indices", "n_last_blocks", "apply_norm"}
        if unknown:
            raise ValueError(
                "FeatureSpec.endpoint_options contains unsupported fields: "
                f"{sorted(unknown)}."
            )
        indices = options.get("indices")
        n_last_blocks = options.get("n_last_blocks")
        apply_norm = options.get("apply_norm", False)
        if indices is not None and n_last_blocks is not None:
            raise ValueError(
                "FeatureSpec endpoint indices and n_last_blocks are mutually exclusive."
            )
        if indices is not None and (
            not isinstance(indices, (tuple, list))
            or not indices
            or any(
                not isinstance(index, int) or isinstance(index, bool)
                for index in indices
            )
        ):
            raise ValueError(
                "FeatureSpec endpoint indices must be a non-empty integer sequence."
            )
        if n_last_blocks is not None and (
            not isinstance(n_last_blocks, int)
            or isinstance(n_last_blocks, bool)
            or n_last_blocks < 1
        ):
            raise ValueError(
                "FeatureSpec endpoint n_last_blocks must be an integer >= 1."
            )
        if not isinstance(apply_norm, bool):
            raise ValueError("FeatureSpec endpoint apply_norm must be a boolean.")


@dataclass(frozen=True)
class CalibrationArtifact:
    """Immutable statistics consumed by data-aware fine-tuning methods."""

    kind: Literal[
        "activation_covariance",
        "activation_svd",
        "input_covariance",
        "quantization_residual",
        "fisher_diagonal",
    ]
    base_checkpoint_hash: str
    logical_parameter_ids: tuple[str, ...]
    statistics: PyTree
    sample_count: int
    data_fingerprint: str
    accumulation_dtype: str
    distributed_reduction: str


@dataclass(frozen=True)
class AuxLossSpec:
    """Optimizer-neutral auxiliary-loss declaration."""

    name: str
    registry_key: str
    coefficient_hint: float | None
    reduction: Literal["sum", "mean", "none"]
    normalizer: Literal["none", "parameters", "examples", "tokens"]
    required_artifacts: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelLineage:
    """Lineage binding for plans, deltas, merges, and checkpoints."""

    base_model_name: str | None = None
    architecture_hash: str | None = None
    base_checkpoint_id: str | None = None
    base_checkpoint_hash: str | None = None
    base_value_hash: str | None = None
    preprocessing_fingerprint: str | None = None
    model_state_hash: str | None = None
    logical_id_table_hash: str | None = None
    quantization_fingerprint: str | None = None
    sharding_fingerprint: str | None = None
    model_revision: str | None = None
    parent_bundle_ids: tuple[str, ...] = ()
    identity_stability: IdentityStability = "path_derived"
    parent_lineages: tuple["ModelLineage", ...] = ()
    notes: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LLRDConfig:
    """Layer-wise learning-rate decay metadata."""

    decay: float = 0.75
    depth_axis: DepthAxis = "block"
    top_block_lr_multiplier: float = 1.0
    head_lr_multiplier: float = 1.0
    embedding_lr_multiplier: float | None = None
    rebase_selected_depth: bool = False
    no_weight_decay_tags: tuple[str, ...] = DEFAULT_NO_DECAY_TAGS
    block_label_format: str = "block_{depth:02d}"
    head_label: str = "head"
    embedding_label: str = "embed"

    @classmethod
    def uniform(cls) -> "LLRDConfig":
        """Return a preset with no layer-wise learning-rate decay."""

        return cls(decay=1.0)

    @classmethod
    def vit_base(cls, *, decay: float = 0.65) -> "LLRDConfig":
        """Return the ViT-B-style LLRD preset."""

        return cls(decay=decay)

    @classmethod
    def vit_large_or_huge(cls, *, decay: float = 0.75) -> "LLRDConfig":
        """Return the ViT-L/H-style LLRD preset."""

        return cls(decay=decay)

    @classmethod
    def audio_transformer(cls, *, decay: float = 0.75) -> "LLRDConfig":
        """Return the audio-transformer LLRD preset."""

        return cls(decay=decay)


@dataclass(frozen=True)
class ParamInfo:
    """Per-leaf metadata produced by later planning phases."""

    path: Path = ()
    logical_id: str = ""
    tags: frozenset[str] = frozenset()
    role: str = ""
    depth: int | None = None
    is_array: bool = False
    is_inexact_array: bool = False
    trainable: bool = False
    weight_decay: bool = False
    lr_multiplier: float | None = None
    label: str | None = None
    layout: WeightLayout | None = None
    segment: ProjectionSegment | None = None


@dataclass(frozen=True)
class GroupSpec:
    """Metadata for one optimizer group label.

    ``tags`` holds the tags shared by every leaf of the group and ``tags_all``
    the tags of any of its leaves; ``role`` is the first leaf's role and
    ``roles`` lists every leaf's role.
    """

    label: str
    role: str
    depth: int | None
    lr_multiplier: float
    weight_decay: bool
    tags: tuple[str, ...] = ()
    tags_all: tuple[str, ...] = ()
    roles: tuple[str, ...] = ()
    mixed_roles: bool = False

    def __post_init__(self) -> None:
        if not self.tags_all and self.tags:
            object.__setattr__(self, "tags_all", tuple(self.tags))
        if not self.roles and self.role:
            object.__setattr__(self, "roles", (self.role,))
        if len(self.roles) > 1 and not self.mixed_roles:
            object.__setattr__(self, "mixed_roles", True)


@dataclass(frozen=True)
class ParameterReport:
    """Serializable metadata for one floating parameter leaf."""

    logical_id: str
    physical_path: Path
    shape: tuple[int, ...]
    dtype: str
    role: str
    tags: tuple[str, ...]
    depth: int | None
    trainable: bool
    label: str | None
    lr_multiplier: float | None
    weight_decay: bool


@dataclass(frozen=True)
class TrainableReport:
    """Summary of trainable and frozen parameter leaves.

    ``mergeable`` is true when the trainable leaves belong to PEFT methods whose
    updates fold into weights, none to one whose computation does not, and
    ``merge_peft`` accepts the model's wrappers, flags, and bases whatever
    their values. A scale/shift on a bias-free layer is therefore not
    mergeable: it folds only while its shift stays zero.
    """

    total_params: int = 0
    trainable_params: int = 0
    trainable_fraction: float = 0.0
    trainable_by_label: Mapping[str, int] = field(default_factory=dict)
    frozen_by_label: Mapping[str, int] = field(default_factory=dict)
    adapter_params: int = 0
    head_params: int = 0
    mergeable: bool = False
    estimated_delta_size_bytes: int = 0
    target_paths: tuple[str, ...] = ()
    parameters: tuple[ParameterReport, ...] = ()
    model_signature: str = ""
    plan_fingerprint: str = ""
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible plan report for persistence and review."""

        return {
            "schema_version": self.schema_version,
            "total_params": self.total_params,
            "trainable_params": self.trainable_params,
            "trainable_fraction": self.trainable_fraction,
            "trainable_by_label": dict(self.trainable_by_label),
            "frozen_by_label": dict(self.frozen_by_label),
            "adapter_params": self.adapter_params,
            "head_params": self.head_params,
            "mergeable": self.mergeable,
            "estimated_delta_size_bytes": self.estimated_delta_size_bytes,
            "target_paths": list(self.target_paths),
            "model_signature": self.model_signature,
            "plan_fingerprint": self.plan_fingerprint,
            "parameters": [
                {
                    "logical_id": parameter.logical_id,
                    "physical_path": list(parameter.physical_path),
                    "shape": list(parameter.shape),
                    "dtype": parameter.dtype,
                    "role": parameter.role,
                    "tags": list(parameter.tags),
                    "depth": parameter.depth,
                    "trainable": parameter.trainable,
                    "label": parameter.label,
                    "lr_multiplier": parameter.lr_multiplier,
                    "weight_decay": parameter.weight_decay,
                }
                for parameter in self.parameters
            ],
        }


@dataclass(frozen=True)
class FineTunePlan:
    """Partitioned model state and metadata prepared for external optimizers."""

    trainable: PyTree
    frozen: PyTree
    labels: PyTree
    group_specs: Mapping[str, GroupSpec]
    trainable_mask: PyTree
    param_info: PyTree
    identities: PyTree
    model_state: eqx.nn.State | None
    state_policy: StatePolicy
    feature_spec: FeatureSpec | None
    aux_losses: tuple[AuxLossSpec, ...]
    lineage: ModelLineage
    report: TrainableReport

    def combine(self, trainable: PyTree | None = None) -> PyTree:
        """Combine trainable leaves with the stored frozen tree."""

        return eqx.combine(
            self.trainable if trainable is None else trainable, self.frozen
        )


@dataclass(frozen=True)
class FineTuneBundle:
    """Portable fine-tuning delta bundle schema shell."""

    method: str = ""
    schema_version: int = 1
    base_model_name: str | None = None
    base_model_config: Mapping[str, Any] = field(default_factory=dict)
    base_checkpoint_id: str | None = None
    meristax_version: str = ""
    architecture_hash: str = ""
    adapter_config: Mapping[str, Any] = field(default_factory=dict)
    selector_spec: Mapping[str, Any] = field(default_factory=dict)
    feature_spec: FeatureSpec | None = None
    trainable_labels: Any = None
    delta_tree: Any = None
    model_state: Any = None
    lineage: ModelLineage = field(default_factory=ModelLineage)
    metadata: Mapping[str, Any] = field(default_factory=dict)


class FineTuneBundleError(ValueError):
    """Raised when a fine-tuning bundle is malformed or incompatible."""


__all__ = (
    "AuxLossSpec",
    "CalibrationArtifact",
    "DepthAxis",
    "FeatureSpec",
    "FineTuneBundle",
    "FineTuneBundleError",
    "FineTunePlan",
    "GroupSpec",
    "LLRDConfig",
    "ModelLineage",
    "ParamIdentity",
    "ParamInfo",
    "ProjectionSegment",
    "StatePolicy",
    "TargetSpec",
    "TargetKind",
    "TrainableMode",
    "TrainableReport",
    "TrainableSpec",
    "WeightLayout",
)
