"""Feature-extraction wrappers for fine-tuning workflows."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from meristax.core._prng import site_key, split_optional_key
from meristax.core.ops import softmax

from ._blocks import prefix_token_count
from ._typing import PyTree
from .config import FeatureSpec
from .heads import AttentionPoolingClassifierHead, IdentityHead, LinearHead, _call_head
from .peft._common import call_with_mode
from .peft.prompts import _prepends_before_all
from .pooling import (
    GlobalAveragePool,
    MeanTokenPool,
    PoolName,
    _model_order_tokens,
    _NativeReadoutPool,
    pool_features,
)
from .surgery import _validate_declared_head_dimensions, replace_head


@dataclass(frozen=True)
class FeatureLevelMetadata:
    """Immutable geometry and provenance for one extracted feature level."""

    layer_index: int | None
    feature_width: int
    source_layout: str
    endpoint_normalization: str
    post_normalization: str
    prefix_tokens: tuple[str, ...] = ()
    positional_configuration: tuple[tuple[str, str], ...] = ()
    input_size: tuple[int, int] | None = None
    patch_size: tuple[int, int] | None = None
    patch_padding: tuple[int, int] | None = None
    grid_size: tuple[int, int] | None = None
    flatten_order: Literal["row-major"] | None = None
    suffix_tokens: tuple[str, ...] = ()


class FeatureResult(eqx.Module):
    """Extracted arrays paired with static per-level feature metadata."""

    features: Any
    levels: tuple[FeatureLevelMetadata, ...] = eqx.field(static=True)


@dataclass(frozen=True)
class _FeaturePolicy:
    """Validated, layout-resolved operations compiled from ``FeatureSpec``."""

    spec: FeatureSpec
    declared_rank: int
    feature_axis: int
    sequence_axes: tuple[int, ...]

    def axes_for(self, ndim: int) -> tuple[int, tuple[int, ...]]:
        if ndim == self.declared_rank:
            return self.feature_axis, self.sequence_axes
        if ndim == self.declared_rank - 1:
            return self.feature_axis - 1, tuple(axis - 1 for axis in self.sequence_axes)
        expected = (self.declared_rank - 1, self.declared_rank)
        raise ValueError(
            f"FeatureSpec output_layout={self.spec.output_layout!r} expects an "
            f"unbatched/batched rank in {expected}, got rank {ndim}."
        )


class FeatureExtractor(eqx.Module):
    """Wrap a backbone and return pooled features."""

    model: PyTree
    pool: PoolName | eqx.Module | None = eqx.field(static=True)
    feature_spec: FeatureSpec | None = eqx.field(static=True)

    def __init__(
        self,
        model: PyTree,
        *,
        pool: PoolName | eqx.Module | None = "auto",
        feature_spec: FeatureSpec | None = None,
    ):
        self.model = model
        self.pool = pool
        self.feature_spec = feature_spec

    def __call__(
        self,
        *args,
        key: jax.Array | None = None,
        inference: bool | None = True,
        **kwargs,
    ):
        return extract_features(
            self.model,
            *args,
            pool=self.pool,
            feature_spec=self.feature_spec,
            key=key,
            inference=inference,
            **kwargs,
        )


class LinearProbe(eqx.Module):
    """Backbone feature extractor plus a trainable task head."""

    backbone: PyTree
    head: eqx.Module
    pool: PoolName | eqx.Module | None = eqx.field(static=True)
    feature_spec: FeatureSpec | None = eqx.field(static=True)

    def __init__(
        self,
        backbone: PyTree,
        head: eqx.Module,
        *,
        pool: PoolName | eqx.Module | None = "auto",
        feature_spec: FeatureSpec | None = None,
    ):
        self.backbone = backbone
        self.head = head
        self.pool = pool
        self.feature_spec = feature_spec

    def __call__(
        self,
        *args,
        key: jax.Array | None = None,
        inference: bool | None = True,
        **kwargs,
    ):
        # extract_features keeps ``key`` for pooling and site 0 for the model.
        key_head = site_key(key, 1, inference=inference)
        features = extract_features(
            self.backbone,
            *args,
            pool=self.pool,
            feature_spec=self.feature_spec,
            key=key,
            inference=inference,
            **kwargs,
        )
        if isinstance(features, FeatureResult):
            features = features.features
        return _call_head(self.head, features, key=key_head, inference=inference)


class AttentionPoolingProbe(eqx.Module):
    """Backbone plus a FINO-style attention-pooling classifier head."""

    backbone: PyTree
    head: AttentionPoolingClassifierHead

    n_last_blocks: int | None = eqx.field(static=True)
    prepend_cls_token: bool = eqx.field(static=True)
    l2_normalize_cls: bool = eqx.field(static=True)

    def __init__(
        self,
        backbone: PyTree,
        head: AttentionPoolingClassifierHead,
        *,
        n_last_blocks: int | None = None,
        prepend_cls_token: bool = False,
        l2_normalize_cls: bool = False,
    ):
        self.backbone = backbone
        self.head = head
        self.n_last_blocks = n_last_blocks
        self.prepend_cls_token = prepend_cls_token
        self.l2_normalize_cls = l2_normalize_cls

    def __call__(
        self,
        *args,
        key: jax.Array | None = None,
        inference: bool | None = True,
        mask: jax.Array | None = None,
        **kwargs,
    ) -> jax.Array:
        key_backbone, key_head = split_optional_key(key, 2, inference=inference)
        if self.n_last_blocks is None:
            features = _call_forward_features(
                self.backbone,
                *args,
                key=key_backbone,
                inference=inference,
                **kwargs,
            )
            if eqx.is_array(features) and _has_prompt_layout(self.backbone):
                features = _prompted_feature_dict(self.backbone, features)
            tokens = make_attention_pool_input_from_forward_features(
                features,
                prepend_cls_token=self.prepend_cls_token,
                l2_normalize_cls=self.l2_normalize_cls,
            )
        else:
            if not hasattr(self.backbone, "intermediate_features"):
                raise ValueError(
                    "AttentionPoolingProbe with n_last_blocks requires a backbone "
                    "with intermediate_features(...)."
                )
            prompted = _has_prompt_layout(self.backbone)
            # Prompted outputs keep the prompts in the sequence; they are
            # normalized with the base's final norm and split at the token
            # layout, as the final-feature path above does.
            norm_kwargs = (
                {"apply_norm": True}
                if prompted and hasattr(self.backbone.base, "norm")
                else {}
            )
            intermediates = call_with_mode(
                self.backbone.intermediate_features,
                *args,
                key=key_backbone,
                inference=inference,
                n_last_blocks=self.n_last_blocks,
                **norm_kwargs,
                **kwargs,
            )
            if prompted:
                intermediates = tuple(
                    _prompted_feature_dict(self.backbone, tokens)
                    for tokens in intermediates
                )
            tokens = make_attention_pool_input_from_intermediates(
                intermediates,
                self.n_last_blocks,
                norm=getattr(self.backbone, "norm", None),
                num_prefix_tokens=prefix_token_count(self.backbone),
                num_suffix_tokens=int(getattr(self.backbone, "num_suffix_tokens", 0)),
                has_cls_token=_has_cls_token(self.backbone),
                prepend_cls_token=self.prepend_cls_token,
                l2_normalize_cls=self.l2_normalize_cls,
            )

        return self.head(tokens, mask=mask, key=key_head, inference=inference)


def extract_features(
    model: PyTree,
    *args,
    pool: PoolName | eqx.Module | None = "auto",
    feature_spec: FeatureSpec | None = None,
    observed_preprocessing_fingerprint: str | None = None,
    key: jax.Array | None = None,
    inference: bool | None = True,
    **kwargs,
) -> Any:
    """Extract features through an explicit spec or the compatibility fallback.

    A supplied ``feature_spec`` controls endpoint traversal and tensor
    post-processing. Without one, the native/heuristic behavior is unchanged.
    """

    if feature_spec is not None:
        _validate_explicit_pool(pool, feature_spec)
        policy = _compile_feature_spec(feature_spec)
        return _extract_with_policy(
            model,
            policy,
            args,
            kwargs,
            key=key,
            inference=inference,
            observed_preprocessing_fingerprint=observed_preprocessing_fingerprint,
        )

    # Feature dictionaries without a CLS entry would otherwise fall back to
    # their first token, a register or patch.
    if (
        isinstance(pool, str)
        and pool in _CLS_POOL_NAMES
        and _declares_token_layout(model)
    ):
        _require_cls_token(model, pool)

    # Attention pooling draws its query from ``key`` whatever the mode, so
    # training and evaluation pool alike; the model gets a key of its own.
    key_model = site_key(key, 0, inference=inference)
    unpooled = pool is None or (isinstance(pool, str) and pool == "none")
    if not unpooled and hasattr(model, "forward_features"):
        features = call_with_mode(
            model.forward_features,
            *args,
            key=key_model,
            inference=inference,
            **kwargs,
        )
    elif hasattr(model, "features"):
        features = call_with_mode(
            model.features,
            *args,
            key=key_model,
            inference=inference,
            **kwargs,
        )
    elif hasattr(model, "forward_features"):
        features = call_with_mode(
            model.forward_features,
            *args,
            key=key_model,
            inference=inference,
            **kwargs,
        )
    else:
        features = call_with_mode(
            model,
            *args,
            key=key_model,
            inference=inference,
            **kwargs,
        )

    num_suffix_tokens = int(getattr(model, "num_suffix_tokens", 0))
    if isinstance(features, dict) and num_suffix_tokens:
        # Pool the model's own order, where ViT-5 registers follow the patches,
        # so pools see the same sequence as on the model's tokens.
        features = _model_order_tokens(features, num_suffix_tokens)
    # Dict outputs carry normalized CLS/patch entries that pool_features reads by
    # pool name, so only array features get a layout-aware pool module.
    if eqx.is_array(features):
        pool = _layout_aware_pool(model, pool)
    pool = _resolve_pool(model, features, pool)
    pool_kwargs = _pool_kwargs(model, args, kwargs)
    return pool_features(features, pool, key=key, **pool_kwargs)


def _compile_feature_spec(spec: FeatureSpec) -> _FeaturePolicy:
    layouts = {
        "BNC": (3, 2, (1,)),
        "BCHW": (4, 1, (2, 3)),
        "BTC": (3, 2, (1,)),
        "BCT": (3, 1, (2,)),
        "BC": (2, 1, ()),
    }
    declared_rank, feature_axis, sequence_axes = layouts[spec.output_layout]
    return _FeaturePolicy(spec, declared_rank, feature_axis, sequence_axes)


def _validate_explicit_pool(
    pool: PoolName | eqx.Module | None,
    spec: FeatureSpec,
) -> None:
    if pool == "auto":
        return
    if isinstance(pool, eqx.Module):
        raise ValueError(
            "An explicit FeatureSpec cannot be combined with a pool module; "
            "declare FeatureSpec.pooling instead."
        )
    supplied = "none" if pool is None else pool
    declared = "none" if spec.pooling is None else spec.pooling
    if supplied != declared:
        raise ValueError(
            f"Explicit pool={pool!r} contradicts FeatureSpec.pooling={spec.pooling!r}."
        )


def _extract_with_policy(
    model: PyTree,
    policy: _FeaturePolicy,
    args: tuple,
    kwargs: dict,
    *,
    key: jax.Array | None,
    inference: bool | None,
    observed_preprocessing_fingerprint: str | None,
) -> jax.Array | tuple[jax.Array, ...] | FeatureResult:
    _check_preprocessing_fingerprint(
        model,
        policy.spec.preprocessing_fingerprint,
        observed_preprocessing_fingerprint,
    )
    endpoint = _resolve_feature_endpoint(model, policy.spec.endpoint)
    endpoint_kwargs = _merge_endpoint_options(policy.spec, kwargs)
    mask = _resolve_spec_mask(endpoint, args, endpoint_kwargs, policy.spec.mask_field)
    # As in extract_features: ``key`` draws the pooling queries in every mode.
    key_endpoint = site_key(key, 0, inference=inference)
    features = call_with_mode(
        endpoint,
        *args,
        key=key_endpoint,
        inference=inference,
        **endpoint_kwargs,
    )
    raw_features = features
    features = _aggregate_feature_layers(features, policy)
    if _keeps_separate_levels(policy.spec):
        levels = cast(tuple[jax.Array, ...], features)
        # Not split_optional_key: each level's query must not depend on the mode.
        level_keys = (
            (None,) * len(levels) if key is None else tuple(jr.split(key, len(levels)))
        )
        processed_with_axes = tuple(
            _apply_feature_policy(model, level, mask, policy, key=level_key)
            for level, level_key in zip(levels, level_keys, strict=True)
        )
        processed = tuple(item[0] for item in processed_with_axes)
        feature_axes = tuple(item[1] for item in processed_with_axes)
    else:
        result, feature_axis = _apply_feature_policy(
            model, features, mask, policy, key=key
        )
        processed = result
        feature_axes = (feature_axis,)

    if not policy.spec.return_metadata:
        return processed
    metadata = _feature_level_metadata(
        model,
        raw_features,
        processed,
        feature_axes,
        policy,
        args,
        dict(policy.spec.endpoint_options or {}),
    )
    return FeatureResult(processed, metadata)


def _merge_endpoint_options(spec: FeatureSpec, kwargs: dict) -> dict:
    options = dict(spec.endpoint_options or {})
    conflicts = set(options) & set(kwargs)
    if conflicts:
        raise ValueError(
            "FeatureSpec endpoint options conflict with runtime arguments: "
            f"{sorted(conflicts)}."
        )
    return {**kwargs, **options}


def _keeps_separate_levels(spec: FeatureSpec) -> bool:
    return (
        spec.layer_aggregation is not None
        and spec.layer_aggregation["method"] == "separate"
    )


def _check_preprocessing_fingerprint(
    model: PyTree,
    expected: str | None,
    observed: str | None,
) -> None:
    if expected is None:
        return
    if observed is None:
        observed = getattr(model, "preprocessing_fingerprint", None)
    if observed is None:
        raise ValueError(
            "FeatureSpec requires preprocessing_fingerprint "
            f"{expected!r}, but no observed fingerprint was supplied."
        )
    if observed != expected:
        raise ValueError(
            "FeatureSpec preprocessing fingerprint mismatch: "
            f"expected {expected!r}, got {observed!r}."
        )


def _resolve_feature_endpoint(model: PyTree, endpoint: str):
    if endpoint == "__call__":
        return model
    current = model
    for component in endpoint.split("."):
        if component.isdigit():
            try:
                current = current[int(component)]
            except (IndexError, KeyError, TypeError) as error:
                raise ValueError(
                    f"FeatureSpec endpoint {endpoint!r} cannot resolve index "
                    f"{component!r}."
                ) from error
        else:
            if not hasattr(current, component):
                raise ValueError(
                    f"FeatureSpec endpoint {endpoint!r} is missing component "
                    f"{component!r} on {type(current).__name__}."
                )
            current = getattr(current, component)
    if not callable(current):
        raise ValueError(f"FeatureSpec endpoint {endpoint!r} is not callable.")
    return current


def _resolve_spec_mask(endpoint, args: tuple, kwargs: dict, field: str | None):
    if field is None:
        return None
    try:
        bound = inspect.signature(endpoint).bind_partial(*args, **kwargs)
    except TypeError as error:
        raise ValueError(
            f"FeatureSpec mask_field={field!r} could not be bound to the endpoint."
        ) from error
    if field not in bound.arguments:
        raise ValueError(
            f"FeatureSpec mask_field={field!r} was not supplied to the endpoint."
        )
    mask = bound.arguments[field]
    if not eqx.is_array(mask):
        raise ValueError(f"FeatureSpec mask_field={field!r} must be an array.")
    return mask


def _aggregate_feature_layers(features: Any, policy: _FeaturePolicy) -> Any:
    aggregation = policy.spec.layer_aggregation
    if aggregation is None:
        if isinstance(features, (tuple, list)):
            raise ValueError(
                "Feature endpoint returned multiple layers but FeatureSpec has no "
                "layer_aggregation."
            )
        return features
    if not isinstance(features, (tuple, list)) or not features:
        raise ValueError(
            "FeatureSpec.layer_aggregation requires a non-empty tuple/list endpoint."
        )
    if not all(eqx.is_array(layer) for layer in features):
        raise ValueError("FeatureSpec layer aggregation only supports array layers.")

    layers = tuple(features)
    first = layers[0]
    feature_axis, _ = policy.axes_for(first.ndim)
    if any(layer.ndim != first.ndim for layer in layers[1:]):
        raise ValueError("FeatureSpec layer aggregation requires equal layer ranks.")
    method = aggregation["method"]
    if method == "separate":
        return layers
    if method == "last":
        return layers[-1]
    if method == "mean":
        if any(layer.shape != first.shape for layer in layers[1:]):
            raise ValueError(
                "FeatureSpec layer_aggregation='mean' requires equal shapes."
            )
        return jnp.mean(jnp.stack(layers, axis=0), axis=0)
    reference = first.shape[:feature_axis] + first.shape[feature_axis + 1 :]
    for layer in layers[1:]:
        shape = layer.shape[:feature_axis] + layer.shape[feature_axis + 1 :]
        if shape != reference:
            raise ValueError(
                "FeatureSpec layer_aggregation='concat' requires non-feature "
                "dimensions to match."
            )
    return jnp.concatenate(layers, axis=feature_axis)


def _apply_feature_policy(
    model: PyTree,
    features: Any,
    mask: jax.Array | None,
    policy: _FeaturePolicy,
    *,
    key: jax.Array | None,
) -> tuple[jax.Array, int]:
    pooling = "none" if policy.spec.pooling is None else policy.spec.pooling
    if pooling == "native":
        carrier = (
            _feature_dict_carrier(features) if isinstance(features, dict) else features
        )
        if not eqx.is_array(carrier):
            raise ValueError(
                "FeatureSpec native endpoint did not return array features."
            )
        feature_axis, sequence_axes = policy.axes_for(carrier.ndim)
        result = _native_readout(
            model,
            features,
            feature_axis,
            sequence_axes,
            exclude_prompt_tokens=policy.spec.exclude_prompt_tokens,
        )
        feature_axis = result.ndim - 1
        return (
            _normalize_features(result, feature_axis, policy.spec.normalize),
            feature_axis,
        )

    selected_already = False
    carrier = features
    if isinstance(features, dict):
        carrier = _feature_dict_carrier(features)
        features, selected_already = _select_feature_dict(
            features, policy.spec.token_selection
        )
    if not eqx.is_array(features) or not eqx.is_array(carrier):
        raise ValueError(
            "FeatureSpec endpoint must resolve to an array or feature dict."
        )

    feature_axis, sequence_axes = policy.axes_for(carrier.ndim)
    if selected_already and features.ndim == carrier.ndim - 1:
        feature_axis = features.ndim - 1
        sequence_axes = ()
    elif features.ndim != carrier.ndim:
        raise ValueError("Feature dictionary values do not match the declared layout.")

    if mask is not None:
        _validate_mask_shape(mask, carrier, policy.axes_for(carrier.ndim)[0])
    if not selected_already:
        features, feature_axis, sequence_axes = _select_declared_tokens(
            model,
            features,
            mask,
            policy.spec.token_selection,
            feature_axis,
            sequence_axes,
            exclude_prompt_tokens=policy.spec.exclude_prompt_tokens,
        )
    result, feature_axis = _pool_declared_features(
        model,
        features,
        mask,
        pooling,
        feature_axis,
        sequence_axes,
        tokens_are_patches=policy.spec.token_selection == "patches",
        exclude_prompt_tokens=policy.spec.exclude_prompt_tokens,
        key=key,
    )
    return _normalize_features(
        result, feature_axis, policy.spec.normalize
    ), feature_axis


def _feature_level_metadata(
    model: PyTree,
    raw_features: Any,
    processed: jax.Array | tuple[jax.Array, ...],
    feature_axes: tuple[int, ...],
    policy: _FeaturePolicy,
    args: tuple,
    endpoint_kwargs: dict,
) -> tuple[FeatureLevelMetadata, ...]:
    contract = _model_feature_metadata(
        model,
        args,
        endpoint=policy.spec.endpoint,
        endpoint_options=endpoint_kwargs,
    )
    requires_spatial = policy.spec.token_selection == "patches" or (
        policy.spec.pooling in {"mean_patch", "cls_patch_mean"}
    )
    if contract is None and requires_spatial and policy.spec.output_layout != "BCHW":
        raise ValueError(
            "FeatureSpec requested spatial token metadata, but the model does "
            "not publish feature_metadata(...)."
        )

    raw_levels = (
        tuple(raw_features)
        if isinstance(raw_features, (tuple, list))
        else (raw_features,)
    )
    outputs = processed if isinstance(processed, tuple) else (processed,)
    layer_indices = _metadata_layer_indices(contract, policy, len(outputs))
    common = {} if contract is None else contract
    fallback_input_size = (
        _input_spatial_size(args) if policy.spec.output_layout == "BCHW" else None
    )
    prefix_tokens = tuple(common.get("prefix_tokens", ()))
    suffix_tokens = tuple(common.get("suffix_tokens", ()))
    grid_size = common.get("grid_size")
    if grid_size is not None:
        grid_size = tuple(grid_size)
        _validate_token_grid(
            raw_levels,
            policy,
            grid_size,
            len(prefix_tokens) + len(suffix_tokens),
            bool(common.get("tokens_include_prefix", True)),
        )

    metadata = []
    for position, (output, feature_axis, layer_index) in enumerate(
        zip(outputs, feature_axes, layer_indices, strict=True)
    ):
        level_grid = grid_size
        if level_grid is None and policy.spec.output_layout == "BCHW":
            raw_level = raw_levels[min(position, len(raw_levels) - 1)]
            level_grid = _dense_grid_size(raw_level, policy)
        metadata.append(
            FeatureLevelMetadata(
                layer_index=layer_index,
                feature_width=int(output.shape[feature_axis]),
                source_layout=policy.spec.output_layout,
                endpoint_normalization=str(
                    common.get("endpoint_normalization", "none")
                ),
                post_normalization=policy.spec.normalize,
                prefix_tokens=prefix_tokens,
                positional_configuration=tuple(
                    tuple(item) for item in common.get("positional_configuration", ())
                ),
                input_size=_optional_pair(
                    common.get("input_size", fallback_input_size)
                ),
                patch_size=_optional_pair(common.get("patch_size")),
                patch_padding=_optional_pair(common.get("patch_padding")),
                grid_size=_optional_pair(level_grid),
                flatten_order="row-major" if level_grid is not None else None,
                suffix_tokens=suffix_tokens,
            )
        )
    return tuple(metadata)


def _model_feature_metadata(
    model: PyTree,
    args: tuple,
    *,
    endpoint: str,
    endpoint_options: dict,
) -> dict[str, Any] | None:
    hook = getattr(model, "feature_metadata", None)
    if hook is None:
        return None
    metadata = hook(
        *args,
        endpoint=endpoint,
        endpoint_options=endpoint_options,
    )
    if not isinstance(metadata, Mapping):
        raise ValueError("model.feature_metadata(...) must return a mapping.")
    return dict(metadata)


def _metadata_layer_indices(
    contract: dict[str, Any] | None,
    policy: _FeaturePolicy,
    output_count: int,
) -> tuple[int | None, ...]:
    indices = () if contract is None else tuple(contract.get("layer_indices", ()))
    aggregation = policy.spec.layer_aggregation
    method = None if aggregation is None else aggregation["method"]
    if method == "separate":
        if len(indices) != output_count:
            raise ValueError(
                "Feature metadata layer indices do not match the separate "
                f"feature levels: expected {output_count}, got {len(indices)}."
            )
        return tuple(int(index) for index in indices)
    if method == "last" and indices:
        return (int(indices[-1]),)
    return (None,) * output_count


def _validate_token_grid(
    raw_levels: tuple[Any, ...],
    policy: _FeaturePolicy,
    grid_size: tuple[int, int],
    num_special_tokens: int,
    tokens_include_prefix: bool,
) -> None:
    expected = grid_size[0] * grid_size[1]
    for level in raw_levels:
        if isinstance(level, dict):
            patches = level.get("x_norm_patchtokens")
            if not eqx.is_array(patches):
                continue
            observed = int(patches.shape[-2])
        elif eqx.is_array(level) and policy.spec.output_layout in {"BNC", "BTC", "BCT"}:
            _, sequence_axes = policy.axes_for(level.ndim)
            if len(sequence_axes) != 1:
                continue
            observed = int(level.shape[sequence_axes[0]])
            if tokens_include_prefix:
                observed -= num_special_tokens
        else:
            continue
        if observed != expected:
            raise ValueError(
                "Feature token count does not match the declared patch grid: "
                f"observed {observed}, expected {grid_size[0]} * {grid_size[1]} "
                f"= {expected}."
            )


def _dense_grid_size(features: Any, policy: _FeaturePolicy) -> tuple[int, int]:
    if not eqx.is_array(features):
        raise ValueError("Dense feature metadata requires an array endpoint.")
    _, spatial_axes = policy.axes_for(features.ndim)
    if len(spatial_axes) != 2:
        raise ValueError("Dense feature metadata requires exactly two spatial axes.")
    return (
        int(features.shape[spatial_axes[0]]),
        int(features.shape[spatial_axes[1]]),
    )


def _optional_pair(value: Any) -> tuple[int, int] | None:
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("Feature metadata geometry fields must be integer pairs.")
    pair = tuple(int(item) for item in value)
    return cast(tuple[int, int], pair)


def _input_spatial_size(args: tuple) -> tuple[int, int] | None:
    if not args or not eqx.is_array(args[0]) or args[0].ndim < 2:
        return None
    return int(args[0].shape[-2]), int(args[0].shape[-1])


def _feature_dict_carrier(features: dict[str, Any]) -> jax.Array:
    for name in (
        "x_norm_patchtokens",
        "last_hidden_state",
        "x_prenorm",
        "x_norm_test",
        "x_norm_train",
    ):
        value = features.get(name)
        if eqx.is_array(value):
            return cast(jax.Array, value)
    raise ValueError(
        "FeatureSpec endpoint returned a dict without a known feature array."
    )


def _select_feature_dict(
    features: dict[str, Any],
    selection: str,
) -> tuple[jax.Array, bool]:
    if selection == "cls":
        value = features.get("x_norm_cls_token")
        if not eqx.is_array(value):
            raise ValueError(
                "FeatureSpec token_selection='cls' requires x_norm_cls_token."
            )
        return cast(jax.Array, value), True
    if selection in {"patches", "frames"}:
        value = features.get("x_norm_patchtokens")
        if not eqx.is_array(value):
            raise ValueError(
                f"FeatureSpec token_selection={selection!r} requires "
                "x_norm_patchtokens."
            )
        return cast(jax.Array, value), True
    if selection == "last_valid":
        for name in ("last_hidden_state", "x_prenorm"):
            value = features.get(name)
            if eqx.is_array(value):
                return cast(jax.Array, value), False
        raise ValueError(
            "FeatureSpec token_selection='last_valid' requires token features."
        )
    for name in ("last_hidden_state", "x_prenorm", "x_norm_test"):
        value = features.get(name)
        if eqx.is_array(value):
            return cast(jax.Array, value), False
    return _feature_dict_carrier(features), False


def _validate_mask_shape(
    mask: jax.Array, features: jax.Array, feature_axis: int
) -> None:
    expected = tuple(
        size for axis, size in enumerate(features.shape) if axis != feature_axis
    )
    if mask.shape != expected:
        raise ValueError(
            "FeatureSpec mask shape must match every non-feature axis; "
            f"expected {expected}, got {mask.shape}."
        )


def _select_declared_tokens(
    model: PyTree,
    features: jax.Array,
    mask: jax.Array | None,
    selection: str,
    feature_axis: int,
    sequence_axes: tuple[int, ...],
    *,
    exclude_prompt_tokens: bool,
) -> tuple[jax.Array, int, tuple[int, ...]]:
    if selection in {"all", "frames"}:
        return features, feature_axis, sequence_axes
    if len(sequence_axes) != 1:
        raise ValueError(
            f"FeatureSpec token_selection={selection!r} requires one sequence axis."
        )
    sequence_axis = sequence_axes[0]
    if selection == "cls":
        index = _explicit_cls_index(model, selection)
        result = jnp.take(features, index, axis=sequence_axis)
        return result, _axis_after_take(feature_axis, sequence_axis), ()
    if selection == "patches":
        result = _explicit_patch_tokens(
            model,
            features,
            sequence_axis,
            exclude_prompt_tokens=exclude_prompt_tokens,
        )
        return result, feature_axis, sequence_axes
    if selection == "last_valid":
        if mask is None:
            raise ValueError(
                "FeatureSpec token_selection='last_valid' requires mask_field."
            )
        result = _last_valid_token(features, mask, sequence_axis, feature_axis)
        return result, result.ndim - 1, ()
    raise AssertionError(f"Uncompiled FeatureSpec token selection {selection!r}.")


def _pool_declared_features(
    model: PyTree,
    features: jax.Array,
    mask: jax.Array | None,
    pooling: str,
    feature_axis: int,
    sequence_axes: tuple[int, ...],
    *,
    tokens_are_patches: bool,
    exclude_prompt_tokens: bool,
    key: jax.Array | None,
) -> tuple[jax.Array, int]:
    if pooling == "none":
        return features, feature_axis
    if not sequence_axes:
        raise ValueError(f"FeatureSpec pooling={pooling!r} requires sequence axes.")

    if pooling == "cls":
        if len(sequence_axes) != 1:
            raise ValueError("FeatureSpec pooling='cls' requires one sequence axis.")
        sequence_axis = sequence_axes[0]
        result = jnp.take(
            features, _explicit_cls_index(model, pooling), axis=sequence_axis
        )
        return result, _axis_after_take(feature_axis, sequence_axis)
    if pooling == "cls_patch_mean":
        if len(sequence_axes) != 1:
            raise ValueError(
                "FeatureSpec pooling='cls_patch_mean' requires one sequence axis."
            )
        sequence_axis = sequence_axes[0]
        cls = jnp.take(
            features, _explicit_cls_index(model, pooling), axis=sequence_axis
        )
        patches = (
            features
            if tokens_are_patches
            else _explicit_patch_tokens(
                model,
                features,
                sequence_axis,
                exclude_prompt_tokens=exclude_prompt_tokens,
            )
        )
        mean = jnp.mean(patches, axis=sequence_axis)
        result_feature_axis = _axis_after_take(feature_axis, sequence_axis)
        return jnp.concatenate(
            [cls, mean], axis=result_feature_axis
        ), result_feature_axis
    if pooling == "mean_patch":
        if len(sequence_axes) != 1:
            raise ValueError(
                "FeatureSpec pooling='mean_patch' requires one sequence axis."
            )
        sequence_axis = sequence_axes[0]
        patches = (
            features
            if tokens_are_patches
            else _explicit_patch_tokens(
                model,
                features,
                sequence_axis,
                exclude_prompt_tokens=exclude_prompt_tokens,
            )
        )
        return jnp.mean(patches, axis=sequence_axis), _axis_after_reduction(
            feature_axis, sequence_axes
        )
    if pooling in {"mean_token", "mean_frame"}:
        if mask is not None:
            if len(sequence_axes) != 1:
                raise ValueError("Masked mean pooling requires one sequence axis.")
            result = _masked_mean(features, mask, sequence_axes[0], feature_axis)
        else:
            result = jnp.mean(features, axis=sequence_axes)
        return result, _axis_after_reduction(feature_axis, sequence_axes)
    if pooling == "global_avg":
        return jnp.mean(features, axis=sequence_axes), _axis_after_reduction(
            feature_axis, sequence_axes
        )
    if pooling == "gem":
        clipped = jnp.clip(features, min=1e-6)
        result = jnp.mean(clipped**3.0, axis=sequence_axes) ** (1.0 / 3.0)
        return result, _axis_after_reduction(feature_axis, sequence_axes)
    if pooling == "last_token":
        if len(sequence_axes) != 1:
            raise ValueError(
                "FeatureSpec pooling='last_token' requires one sequence axis."
            )
        if mask is None:
            result = jnp.take(features, -1, axis=sequence_axes[0])
        else:
            result = _last_valid_token(features, mask, sequence_axes[0], feature_axis)
        return result, result.ndim - 1
    if pooling == "attention":
        if key is None:
            raise ValueError("FeatureSpec pooling='attention' requires a PRNG key.")
        if len(sequence_axes) != 1:
            raise ValueError(
                "FeatureSpec attention pooling requires one sequence axis."
            )
        result = _attention_pool_explicit(
            features,
            mask,
            sequence_axes[0],
            feature_axis,
            key,
        )
        return result, result.ndim - 1
    raise AssertionError(f"Uncompiled FeatureSpec pooling {pooling!r}.")


def _native_readout(
    model: PyTree,
    features: jax.Array | dict[str, Any],
    feature_axis: int,
    sequence_axes: tuple[int, ...],
    *,
    exclude_prompt_tokens: bool,
) -> jax.Array:
    pool_type = getattr(model, "global_pool", None)
    if pool_type is None:
        raise ValueError(
            "FeatureSpec pooling='native' requires model.global_pool metadata."
        )
    pool_type = _normalize_native_pool_type(pool_type)
    if isinstance(features, dict):
        feature_dict = cast(dict[str, Any], features)
        cls_value = feature_dict.get("x_norm_cls_token")
        dist_value = feature_dict.get("x_norm_dist_token")
        patches_value = feature_dict.get("x_norm_patchtokens")
        if pool_type == "token":
            if not eqx.is_array(cls_value):
                raise ValueError("Native token pooling requires x_norm_cls_token.")
            cls = cast(jax.Array, cls_value)
            if eqx.is_array(dist_value):
                return 0.5 * (cls + cast(jax.Array, dist_value))
            return cls
        if not eqx.is_array(patches_value):
            raise ValueError("Native aggregate pooling requires x_norm_patchtokens.")
        patches = cast(jax.Array, patches_value)
        if pool_type == "cls_patch_mean":
            if not eqx.is_array(cls_value):
                raise ValueError("Native CLS-patch pooling requires x_norm_cls_token.")
            cls = cast(jax.Array, cls_value)
            return jnp.concatenate([cls, jnp.mean(patches, axis=-2)], axis=-1)
        if pool_type == "avg":
            return jnp.mean(patches, axis=-2)
        if pool_type == "avgmax":
            return 0.5 * (jnp.mean(patches, axis=-2) + jnp.max(patches, axis=-2))
        if pool_type == "max":
            return jnp.max(patches, axis=-2)
        raise ValueError(f"Unsupported native pool type {pool_type!r}.")

    if len(sequence_axes) != 1:
        raise ValueError("Native transformer pooling requires one sequence axis.")
    return _layout_readout(
        features,
        _token_layout(model),
        pool_type,
        sequence_axis=sequence_axes[0],
        feature_axis=feature_axis,
        exclude_prompt_tokens=exclude_prompt_tokens,
        average_distillation_tokens=_has_dist_token(model),
    )


def _masked_mean(
    features: jax.Array,
    padding_mask: jax.Array,
    sequence_axis: int,
    feature_axis: int,
) -> jax.Array:
    valid = jnp.logical_not(padding_mask.astype(bool))
    weights = jnp.expand_dims(valid.astype(features.dtype), axis=feature_axis)
    total = jnp.sum(weights, axis=sequence_axis)
    summed = jnp.sum(features * weights, axis=sequence_axis)
    return jnp.where(total > 0, summed / jnp.maximum(total, 1), 0)


def _last_valid_token(
    features: jax.Array,
    padding_mask: jax.Array,
    sequence_axis: int,
    feature_axis: int,
) -> jax.Array:
    tokens = jnp.moveaxis(features, (sequence_axis, feature_axis), (-2, -1))
    valid = jnp.logical_not(padding_mask.astype(bool))
    positions = jnp.arange(valid.shape[-1], dtype=jnp.int32)
    index = jnp.max(jnp.where(valid, positions, 0), axis=-1)
    selected = jnp.take_along_axis(tokens, index[..., None, None], axis=-2)[..., 0, :]
    return jnp.where(jnp.any(valid, axis=-1)[..., None], selected, 0)


def _attention_pool_explicit(
    features: jax.Array,
    padding_mask: jax.Array | None,
    sequence_axis: int,
    feature_axis: int,
    key: jax.Array,
) -> jax.Array:
    tokens = jnp.moveaxis(features, (sequence_axis, feature_axis), (-2, -1))
    query = jr.normal(key, (tokens.shape[-1],), dtype=tokens.dtype) / jnp.sqrt(
        tokens.shape[-1]
    )
    working_dtype = jnp.promote_types(tokens.dtype, jnp.float32)
    scores = tokens.astype(working_dtype) @ query.astype(working_dtype)
    valid = None if padding_mask is None else ~padding_mask.astype(bool)
    weights = softmax(scores, axis=-1, where=valid).astype(tokens.dtype)
    return jnp.sum(tokens * weights[..., :, None], axis=-2)


def _normalize_features(
    features: jax.Array,
    feature_axis: int,
    normalization: str,
) -> jax.Array:
    if normalization == "none":
        return features
    dtype = features.dtype
    working = features.astype(jnp.float32)
    if normalization == "l2":
        scale = jnp.linalg.norm(working, axis=feature_axis, keepdims=True)
        normalized = working / jnp.maximum(scale, 1e-12)
    else:
        mean = jnp.mean(working, axis=feature_axis, keepdims=True)
        variance = jnp.mean((working - mean) ** 2, axis=feature_axis, keepdims=True)
        normalized = (working - mean) / jnp.sqrt(variance + 1e-6)
    return normalized.astype(dtype)


class _TokenLayout(NamedTuple):
    """Where a model's CLS, prompt, and patch tokens sit in its token sequence.

    Without prompts, a sequence is ``base_prefix`` tokens (leading tokens such
    as EoMT queries, then class and register tokens), the patches, and
    ``num_suffix`` trailing tokens such as ViT-5 registers. ``cls_index`` is
    ``None`` when the model has no class token.
    """

    cls_index: int | None
    prompt_start: int
    prompt_count: int
    base_prefix: int
    num_suffix: int


def _token_layout(model: PyTree) -> _TokenLayout:
    # Prompts follow the first token (``[cls, prompts, regs, patches]``) or precede
    # every token (``[prompts, cls, regs, patches]``), matching ``_insert_prompt``.
    # EoMT puts its queries before the backbone's prefix tokens, as the reference
    # does (tue-mps/eomt models/eomt.py:60, :167 at 7bd19dd).
    leading = int(getattr(model, "num_leading_tokens", 0))
    prompt_count = int(getattr(model, "num_prompt_tokens", 0))
    before_all = prompt_count > 0 and _prepends_before_all(model.config)
    cls_index = None
    if _reads_cls_token(model):
        cls_index = leading + (prompt_count if before_all else 0)
    return _TokenLayout(
        cls_index=cls_index,
        prompt_start=0 if before_all else 1,
        prompt_count=prompt_count,
        base_prefix=leading + prefix_token_count(model),
        num_suffix=int(getattr(model, "num_suffix_tokens", 0)),
    )


def _patches_between(
    tokens: jax.Array, layout: _TokenLayout, sequence_axis: int
) -> jax.Array:
    end = tokens.shape[sequence_axis] - layout.num_suffix
    return jax.lax.slice_in_dim(tokens, layout.base_prefix, end, axis=sequence_axis)


def _without_prompts(
    features: jax.Array, layout: _TokenLayout, sequence_axis: int
) -> jax.Array:
    if layout.prompt_count == 0:
        return features
    prompt_end = layout.prompt_start + layout.prompt_count
    return jnp.concatenate(
        [
            jax.lax.slice_in_dim(features, 0, layout.prompt_start, axis=sequence_axis),
            jax.lax.slice_in_dim(features, prompt_end, None, axis=sequence_axis),
        ],
        axis=sequence_axis,
    )


def _layout_patch_tokens(
    features: jax.Array,
    layout: _TokenLayout,
    sequence_axis: int,
    *,
    exclude_prompt_tokens: bool,
) -> jax.Array:
    if layout.prompt_count == 0:
        return _patches_between(features, layout, sequence_axis)
    prompt_end = layout.prompt_start + layout.prompt_count
    prompts = jax.lax.slice_in_dim(
        features, layout.prompt_start, prompt_end, axis=sequence_axis
    )
    # Drop the prompts before skipping the prefix: without a prefix token,
    # ``after_cls`` prompts follow the first patch token, which stays a patch.
    tokens = _without_prompts(features, layout, sequence_axis)
    patches = _patches_between(tokens, layout, sequence_axis)
    if exclude_prompt_tokens:
        return patches
    return jnp.concatenate([prompts, patches], axis=sequence_axis)


def _explicit_patch_tokens(
    model: PyTree,
    features: jax.Array,
    sequence_axis: int,
    *,
    exclude_prompt_tokens: bool,
) -> jax.Array:
    return _layout_patch_tokens(
        features,
        _token_layout(model),
        sequence_axis,
        exclude_prompt_tokens=exclude_prompt_tokens,
    )


def _explicit_cls_index(model: PyTree, pool: str) -> int:
    _require_cls_token(model, pool)
    index = _token_layout(model).cls_index
    assert index is not None
    return index


def _require_cls_token(model: PyTree, pool: str) -> None:
    if _token_layout(model).cls_index is None:
        raise ValueError(
            f"pool={pool!r} requires a model with a CLS prefix token; "
            f"{type(model).__name__} has none."
        )


def _layout_readout(
    features: jax.Array,
    layout: _TokenLayout,
    pool_type: str,
    *,
    sequence_axis: int,
    feature_axis: int,
    exclude_prompt_tokens: bool,
    average_distillation_tokens: bool = False,
) -> jax.Array:
    cls = None
    if pool_type in _CLS_POOL_TYPES:
        if layout.cls_index is None:
            raise ValueError(f"{pool_type!r} readout requires a class token.")
        cls = jnp.take(features, layout.cls_index, axis=sequence_axis)
    if pool_type == "token":
        assert cls is not None
        if average_distillation_tokens:
            assert layout.cls_index is not None
            # The distillation token follows the CLS, after any prompts
            # inserted between them.
            dist_index = layout.cls_index + 1
            if layout.prompt_count and layout.prompt_start == dist_index:
                dist_index += layout.prompt_count
            dist = jnp.take(features, dist_index, axis=sequence_axis)
            return 0.5 * (cls + dist)
        return cls
    patches = _layout_patch_tokens(
        features, layout, sequence_axis, exclude_prompt_tokens=exclude_prompt_tokens
    )
    if pool_type == "cls_patch_mean":
        assert cls is not None
        result_axis = _axis_after_take(feature_axis, sequence_axis)
        return jnp.concatenate(
            [cls, jnp.mean(patches, axis=sequence_axis)], axis=result_axis
        )
    if pool_type == "avg":
        return jnp.mean(patches, axis=sequence_axis)
    if pool_type == "avgmax":
        return 0.5 * (
            jnp.mean(patches, axis=sequence_axis) + jnp.max(patches, axis=sequence_axis)
        )
    if pool_type == "max":
        return jnp.max(patches, axis=sequence_axis)
    raise ValueError(f"Unsupported native pool type {pool_type!r}.")


class _LayoutReadoutPool(eqx.Module):
    """Apply a CLS or patch readout at a model's CLS, prompt, and patch layout."""

    pool_type: str = eqx.field(static=True)
    layout: _TokenLayout = eqx.field(static=True)
    exclude_prompt_tokens: bool = eqx.field(static=True)
    average_distillation_tokens: bool = eqx.field(static=True, default=False)

    def __call__(self, x: jax.Array, **kwargs) -> jax.Array:
        del kwargs
        if not self.pool_type:
            # An empty ``global_pool`` keeps every token, as timm's
            # global_pool_nlc does; prompts are not the model's tokens.
            if self.exclude_prompt_tokens:
                return _without_prompts(x, self.layout, 0)
            return x
        return _layout_readout(
            x,
            self.layout,
            self.pool_type,
            sequence_axis=0,
            feature_axis=1,
            exclude_prompt_tokens=self.exclude_prompt_tokens,
            average_distillation_tokens=self.average_distillation_tokens,
        )


def _layout_readout_pool(
    model: PyTree,
    pool_type: str,
    *,
    pool: str | None = None,
    average_distillation_tokens: bool = False,
) -> _LayoutReadoutPool:
    if pool_type in _CLS_POOL_TYPES:
        _require_cls_token(model, pool_type if pool is None else pool)
    return _LayoutReadoutPool(
        pool_type=pool_type,
        layout=_token_layout(model),
        exclude_prompt_tokens=bool(
            getattr(model, "exclude_prompt_tokens_from_pool", True)
        ),
        average_distillation_tokens=average_distillation_tokens,
    )


def _prompted_feature_dict(model: PyTree, tokens: jax.Array) -> dict[str, Any]:
    """Split a prompted model's normalized sequence like a ViT feature dict.

    Patch tokens include the prompts only when
    ``exclude_prompt_tokens_from_pool=False``, as for patch readouts.
    """

    layout = _token_layout(model)
    return {
        "x_norm_cls_token": None
        if layout.cls_index is None
        else tokens[layout.cls_index],
        "x_norm_patchtokens": _layout_patch_tokens(
            tokens,
            layout,
            0,
            exclude_prompt_tokens=bool(model.exclude_prompt_tokens_from_pool),
        ),
    }


def _axis_after_take(feature_axis: int, removed_axis: int) -> int:
    return feature_axis - 1 if removed_axis < feature_axis else feature_axis


def _axis_after_reduction(feature_axis: int, reduced_axes: tuple[int, ...]) -> int:
    return feature_axis - sum(axis < feature_axis for axis in reduced_axes)


def make_attention_pool_input_from_forward_features(
    features: dict[str, jax.Array | None],
    *,
    prepend_cls_token: bool = False,
    l2_normalize_cls: bool = False,
    eps: float = 1e-12,
) -> jax.Array:
    """Build attention-pool tokens from a normalized feature dictionary."""

    if not isinstance(features, dict):
        raise ValueError(
            "make_attention_pool_input_from_forward_features expects a feature dict."
        )
    patch_tokens = features.get("x_norm_patchtokens")
    if patch_tokens is None:
        raise ValueError("feature dict must contain x_norm_patchtokens.")
    if not prepend_cls_token:
        return patch_tokens.astype(jnp.float32)

    cls_token = features.get("x_norm_cls_token")
    if cls_token is None:
        raise ValueError("prepend_cls_token=True requires x_norm_cls_token.")
    cls_token = _maybe_l2_normalize(cls_token, l2_normalize_cls, eps)
    return jnp.concatenate([cls_token[None, :], patch_tokens], axis=0).astype(
        jnp.float32
    )


def make_attention_pool_input_from_intermediates(
    intermediates,
    n_last_blocks: int,
    *,
    norm: eqx.Module | None = None,
    num_prefix_tokens: int = 0,
    num_suffix_tokens: int = 0,
    has_cls_token: bool = False,
    prepend_cls_token: bool = False,
    l2_normalize_cls: bool = False,
    eps: float = 1e-12,
) -> jax.Array:
    """Concatenate final intermediate token features along the feature axis.

    Token arrays hold ``num_prefix_tokens`` tokens (the class token first when
    ``has_cls_token``), the patches, then ``num_suffix_tokens`` tokens.
    """

    intermediates = tuple(intermediates)
    if n_last_blocks < 1:
        raise ValueError("n_last_blocks must be >= 1.")
    if n_last_blocks > len(intermediates):
        raise ValueError(
            f"n_last_blocks={n_last_blocks} exceeds available "
            f"intermediates={len(intermediates)}."
        )

    selected = intermediates[-n_last_blocks:]
    pairs = tuple(
        _as_patch_cls_tokens(
            item,
            norm=norm,
            num_prefix_tokens=num_prefix_tokens,
            num_suffix_tokens=num_suffix_tokens,
            has_cls_token=has_cls_token,
        )
        for item in selected
    )
    patch_tokens = jnp.concatenate([patch for patch, _ in pairs], axis=-1)

    if not prepend_cls_token:
        return patch_tokens.astype(jnp.float32)

    cls_tokens = [cls for _, cls in pairs]
    if any(cls is None for cls in cls_tokens):
        raise ValueError("prepend_cls_token=True requires class tokens.")
    present_cls_tokens = [cls for cls in cls_tokens if cls is not None]
    cls_token = jnp.concatenate(present_cls_tokens, axis=-1)
    cls_token = _maybe_l2_normalize(cls_token, l2_normalize_cls, eps)
    return jnp.concatenate([cls_token[None, :], patch_tokens], axis=0).astype(
        jnp.float32
    )


def make_linear_probe(
    backbone: PyTree,
    *,
    in_features: int,
    out_features: int,
    key: jax.Array,
    pool: PoolName | eqx.Module | None = "auto",
    feature_spec: FeatureSpec | None = None,
    head: eqx.Module | None = None,
) -> LinearProbe:
    """Build a linear-probe wrapper with an identity backbone head.

    Without *head*, the probe trains a ``LinearHead`` drawn as DINOv2 and
    DINOv3 linear evaluation draw their classifier
    (``weight_init="normal_0.01"``): weights from ``normal(0.01)`` and a zero
    bias, not ``LinearHead``'s default ``normal(0.02)``.
    """

    probe_head = _linear_probe_head(
        LinearHead(in_features, out_features, key=key, weight_init="normal_0.01")
        if head is None
        else head,
        in_features=in_features,
        out_features=out_features,
        key=key,
        context="make_linear_probe",
    )
    return LinearProbe(
        _headless_backbone(backbone),
        probe_head,
        pool=pool,
        feature_spec=feature_spec,
    )


def make_attention_pool_probe(
    backbone: PyTree,
    *,
    in_features: int,
    out_features: int,
    key: jax.Array,
    n_last_blocks: int | None = None,
    embed_dim: int = 512,
    num_heads: int = 8,
    dropout: float = 0.0,
    bias: bool = True,
    prepend_cls_token: bool = False,
    l2_normalize_cls: bool = False,
) -> AttentionPoolingProbe:
    """Build an attention-pooling probe with an identity backbone head."""

    head = AttentionPoolingClassifierHead(
        in_features,
        out_features,
        key=key,
        embed_dim=embed_dim,
        num_heads=num_heads,
        dropout=dropout,
        bias=bias,
    )
    return AttentionPoolingProbe(
        _headless_backbone(backbone),
        head,
        n_last_blocks=n_last_blocks,
        prepend_cls_token=prepend_cls_token,
        l2_normalize_cls=l2_normalize_cls,
    )


def _linear_probe_head(
    head: eqx.Module | None,
    *,
    in_features: int,
    out_features: int,
    key: jax.Array,
    context: str,
) -> eqx.Module:
    """Return *head* or a new linear head, checked against the declared widths."""

    probe_head = (
        LinearHead(in_features, out_features, key=key) if head is None else head
    )
    _validate_declared_head_dimensions(
        probe_head,
        in_features=in_features,
        out_features=out_features,
        context=context,
    )
    return probe_head


def _headless_backbone(backbone: PyTree) -> PyTree:
    """Replace a recognized backbone head with identity; keep others unchanged."""

    try:
        return replace_head(backbone, IdentityHead())
    except ValueError:
        return backbone


def _call_forward_features(model: PyTree, *args, key, inference, **kwargs):
    if hasattr(model, "forward_features"):
        return call_with_mode(
            model.forward_features,
            *args,
            key=key,
            inference=inference,
            **kwargs,
        )
    if hasattr(model, "features"):
        return call_with_mode(
            model.features,
            *args,
            key=key,
            inference=inference,
            **kwargs,
        )
    return call_with_mode(
        model,
        *args,
        key=key,
        inference=inference,
        **kwargs,
    )


def _as_patch_cls_tokens(
    item,
    *,
    norm: eqx.Module | None,
    num_prefix_tokens: int,
    num_suffix_tokens: int,
    has_cls_token: bool,
) -> tuple[jax.Array, jax.Array | None]:
    if isinstance(item, dict):
        patch_tokens = item.get("x_norm_patchtokens")
        if patch_tokens is None:
            raise ValueError(
                "intermediate feature dict must contain x_norm_patchtokens."
            )
        return patch_tokens, item.get("x_norm_cls_token")

    if (
        isinstance(item, tuple)
        and len(item) == 2
        and eqx.is_array(item[0])
        and eqx.is_array(item[1])
        and item[0].ndim == 2
        and item[1].ndim == 1
    ):
        return item

    if not eqx.is_array(item) or item.ndim != 2:
        raise ValueError(
            "Attention-pool intermediate inputs must be token arrays shaped "
            "[tokens, features] or (patch_tokens, cls_token) pairs."
        )

    tokens = _apply_norm_to_tokens(norm, item)
    cls_token = tokens[0] if has_cls_token else None
    patch_tokens = tokens[num_prefix_tokens : tokens.shape[0] - num_suffix_tokens]
    return patch_tokens, cls_token


def _apply_norm_to_tokens(norm: eqx.Module | None, tokens: jax.Array) -> jax.Array:
    if norm is None:
        return tokens
    return jax.vmap(norm)(tokens)


def _maybe_l2_normalize(x: jax.Array, enabled: bool, eps: float) -> jax.Array:
    if not enabled:
        return x
    norm = jnp.linalg.norm(x, axis=-1, keepdims=True)
    return x / jnp.maximum(norm, eps)


def _has_cls_token(model: PyTree) -> bool:
    declared = getattr(model, "has_cls_token", None)
    if declared is not None:
        return bool(declared)
    if hasattr(model, "cls_token"):
        return model.cls_token is not None
    # A model that declares its prefix tokens puts a class token first among them.
    return _declares_token_layout(model) and prefix_token_count(model) > 0


def _has_dist_token(model: PyTree) -> bool:
    declared = getattr(model, "has_dist_token", None)
    if declared is not None:
        return bool(declared)
    return getattr(model, "dist_token", None) is not None


def _reads_cls_token(model: PyTree) -> bool:
    # A model that declares no token layout keeps reading its first token as
    # the CLS; only the attention-pool probe needs a declared class token.
    return _has_cls_token(model) or not _declares_token_layout(model)


def _has_prompt_layout(model: PyTree) -> bool:
    # A prompted model with zero prompts still returns its whole normalized
    # sequence as an array, so it takes the prompted readouts all the same.
    return hasattr(model, "num_prompt_tokens")


def _prompted_readout_type(model: PyTree) -> str:
    """Return the base readout a prompted model's ``__call__`` mirrors.

    Aliases such as ``"mean"`` resolve as for unprompted models and ``""``
    keeps every token; other readouts cannot be mirrored at the prompted
    token layout, so this raises rather than classify a different readout.
    """

    global_pool = getattr(model, "global_pool", "token")
    pool_type = _normalize_native_pool_type(global_pool)
    if pool_type and pool_type not in _NATIVE_POOL_TYPES:
        raise ValueError(
            f"PromptedModel cannot mirror the base readout global_pool="
            f"{global_pool!r} at the prompted token layout; supported readouts "
            f"are {sorted(_NATIVE_POOL_TYPES)}, their aliases 'mean' and "
            "'mean_patch', and ''. Read features with forward_features() or "
            "extract_features() instead."
        )
    return pool_type


def _pooled_readout_type(model: PyTree, global_pool: str) -> str:
    # A pooled feature is one vector, so readouts the token layout cannot
    # apply, ``""`` (every token) included, read the CLS token, or the patch
    # mean without one, instead of whatever token comes first.
    pool_type = _normalize_native_pool_type(global_pool)
    if pool_type in _NATIVE_POOL_TYPES:
        return pool_type
    return _default_readout(model)


def _default_readout(model: PyTree) -> str:
    # timm builds class-token-free ViTs with global_pool='avg' (for example
    # vit_base_patch16_gap_224) and asserts ``class_token or global_pool !=
    # 'token'`` (timm/models/vision_transformer.py:505 at v1.0.15).
    return "token" if _has_cls_token(model) else "avg"


_NATIVE_POOL_TYPES = frozenset({"token", "cls_patch_mean", "avg", "avgmax", "max"})

_CLS_POOL_TYPES = frozenset({"token", "cls_patch_mean"})

_CLS_POOL_NAMES = frozenset({"cls", "cls_patch_mean"})

_LAYOUT_POOL_TYPES = {
    "cls": "token",
    "mean_patch": "avg",
    "cls_patch_mean": "cls_patch_mean",
}


def _layout_aware_pool(model: PyTree, pool: PoolName | eqx.Module | None):
    # The named pools' context-free modules assume CLS first and one prefix token;
    # resolve them against the model's CLS, distillation, register, and prompt
    # layout instead.
    if (
        isinstance(pool, str)
        and pool in _LAYOUT_POOL_TYPES
        and _declares_token_layout(model)
    ):
        return _layout_readout_pool(model, _LAYOUT_POOL_TYPES[pool], pool=pool)
    return pool


def _resolve_pool(
    model: PyTree,
    features: Any,
    pool: PoolName | eqx.Module | None,
) -> PoolName | eqx.Module | None:
    if pool != "auto":
        return pool

    if eqx.is_array(features) and _has_prompt_layout(model):
        # Prompted models read out as their own ``__call__`` does, so a probe
        # sees the classifier's input.
        return _layout_readout_pool(
            model,
            _pooled_readout_type(model, getattr(model, "global_pool", "token")),
            average_distillation_tokens=_has_dist_token(model),
        )

    model_name = model.__class__.__name__.lower()
    if _is_audio_model(model, model_name):
        global_pool = getattr(model, "global_pool", None)
        has_dist_token = getattr(model, "dist_token", None) is not None
        if global_pool is None:
            global_pool = "token" if has_dist_token else "avg"
        return _NativeReadoutPool(
            _normalize_native_pool_type(global_pool),
            num_prefix_tokens=prefix_token_count(model),
            average_distillation_tokens=has_dist_token,
        )
    if _is_vit_like(model):
        declares_prefix = _has_prefix_metadata(model)
        global_pool = getattr(model, "global_pool", None)
        if global_pool is None:
            global_pool = _default_readout(model) if declares_prefix else "token"
        if declares_prefix:
            global_pool = _pooled_readout_type(model, global_pool)
        global_pool = _normalize_native_pool_type(global_pool)
        if global_pool in _NATIVE_POOL_TYPES and (
            eqx.is_array(features) and declares_prefix
        ):
            return _layout_readout_pool(model, global_pool)
        if global_pool in _NATIVE_POOL_TYPES:
            return _NativeReadoutPool(
                global_pool,
                num_prefix_tokens=prefix_token_count(model),
            )
    if isinstance(features, dict):
        return "auto"
    if not eqx.is_array(features):
        return pool

    if _is_text_model(model):
        if hasattr(model, "pooler") or hasattr(model, "cls_token"):
            return "cls"
        return MeanTokenPool()
    if _is_convnet_model(model):
        return GlobalAveragePool()
    if _is_mae_like(model, model_name):
        return _layout_readout_pool(model, "avg")
    if _has_prefix_metadata(model) and features.ndim > 1:
        # Query models (EoMT) and frozen-encoder decoders (PMT) have no image
        # readout of their own, so read their encoder's CLS token.
        return _layout_readout_pool(model, _default_readout(model))
    if features.ndim <= 1:
        return "none"
    return "cls"


def _normalize_native_pool_type(pool_type: str) -> str:
    if pool_type in {"mean", "mean_patch"}:
        return "avg"
    return pool_type


def _pool_kwargs(model: PyTree, args: tuple, kwargs: dict) -> dict:
    pool_kwargs = dict(kwargs)
    if not _is_text_model(model):
        return pool_kwargs

    padding_mask = pool_kwargs.pop("padding_mask", None)
    if padding_mask is None and len(args) > 1:
        padding_mask = args[1]
    if padding_mask is not None:
        pool_kwargs["mask"] = padding_mask == 0
    return pool_kwargs


def _is_vit_like(model: PyTree) -> bool:
    return hasattr(model, "patch_embed") and hasattr(model, "blocks")


def _is_mae_like(model: PyTree, model_name: str) -> bool:
    return "mae" in model_name or getattr(model, "pool_policy", None) == "mean_patch"


def _is_audio_model(model: PyTree, model_name: str) -> bool:
    return (
        "ast" in model_name
        or "audio" in model_name
        or hasattr(model, "dist_token")
        or getattr(model, "modality", None) == "audio"
    )


def _is_text_model(model: PyTree) -> bool:
    return (
        hasattr(model, "token_embed")
        or hasattr(model, "token_embedding")
        or getattr(model, "modality", None) == "text"
    )


def _is_convnet_model(model: PyTree) -> bool:
    return (
        hasattr(model, "stem")
        and hasattr(model, "stages")
        and not hasattr(model, "patch_embed")
    )


def _has_prefix_metadata(model: PyTree) -> bool:
    return any(
        hasattr(model, name)
        for name in (
            "num_base_prefix_tokens",
            "num_prefix_tokens",
            "cls_token",
            "dist_token",
            "reg_tokens",
        )
    )


def _declares_token_layout(model: PyTree) -> bool:
    return _is_vit_like(model) or _has_prefix_metadata(model)


__all__ = (
    "AttentionPoolingProbe",
    "FeatureExtractor",
    "LinearProbe",
    "extract_features",
    "make_attention_pool_input_from_forward_features",
    "make_attention_pool_input_from_intermediates",
    "make_attention_pool_probe",
    "make_linear_probe",
)
