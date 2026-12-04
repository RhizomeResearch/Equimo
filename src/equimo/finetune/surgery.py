"""Fine-tuning PyTree partitioning and model-side planning."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from equimo.core.layers.dropout import DropPath, DropPathAdd

from ._typing import Path, PyTree
from .config import (
    AuxLossSpec,
    FeatureSpec,
    FineTunePlan,
    LLRDConfig,
    ModelLineage,
    StatePolicy,
    TargetSpec,
    TrainableSpec,
)
from .inspection import make_trainable_report
from .labels import make_labeled_param_info_tree
from .masks import make_trainable_filter, resolve_trainable_paths
from .paths import is_path_prefix
from .peft.base import get_path, iter_wrappers
from .selectors import resolve_target
from .tags import Tagger, canonical_tags_for_path


def prepare_finetune(
    model: PyTree,
    *,
    trainable: TrainableSpec,
    labels: LLRDConfig | None = None,
    model_state: eqx.nn.State | None = None,
    state_policy: StatePolicy | None = None,
    feature_spec: FeatureSpec | None = None,
    aux_losses: tuple[AuxLossSpec, ...] = (),
    lineage: ModelLineage | None = None,
    tagger: Tagger = canonical_tags_for_path,
) -> FineTunePlan:
    """Partition a model and attach labels/reports for external optimizers."""

    trainable_paths = resolve_trainable_paths(model, trainable, tagger=tagger)
    trainable_mask = make_trainable_filter(model, trainable, tagger=tagger)
    trainable_tree, frozen_tree = eqx.partition(model, trainable_mask)
    param_info, group_specs = make_labeled_param_info_tree(
        model,
        labels,
        trainable_paths=trainable_paths,
        tagger=tagger,
    )
    label_tree = _labels_from_param_info(param_info)
    identities = _identities_from_param_info(param_info, model)
    report = make_trainable_report(model, param_info)

    return FineTunePlan(
        trainable=trainable_tree,
        frozen=frozen_tree,
        labels=label_tree,
        group_specs=group_specs,
        trainable_mask=trainable_mask,
        param_info=param_info,
        identities=identities,
        model_state=model_state,
        state_policy=StatePolicy() if state_policy is None else state_policy,
        feature_spec=feature_spec,
        aux_losses=aux_losses,
        lineage=ModelLineage() if lineage is None else lineage,
        report=report,
    )


def replace_head(
    model: PyTree,
    head: eqx.Module,
    *,
    selector: str | TargetSpec = "head",
    sample_features: jax.Array | None = None,
    tagger: Tagger = canonical_tags_for_path,
) -> PyTree:
    """Return ``model`` with one selected head module replaced."""

    path = _resolve_module_selector_path(model, selector, tagger=tagger)
    if not path:
        raise ValueError("replace_head cannot replace the model root.")
    old_head = get_path(model, path)
    _validate_head_replacement(old_head, head, sample_features)
    return eqx.tree_at(lambda m: get_path(m, path), model, head)


def transfer_head(
    target_model: PyTree,
    source_model: PyTree,
    *,
    selector: str | TargetSpec = "head",
    tagger: Tagger = canonical_tags_for_path,
) -> PyTree:
    """Return ``target_model`` with the selected head copied from ``source_model``."""

    target_path = _resolve_module_selector_path(target_model, selector, tagger=tagger)
    source_path = _resolve_module_selector_path(source_model, selector, tagger=tagger)
    if not target_path or not source_path:
        raise ValueError("transfer_head cannot replace the model root.")
    source_head = get_path(source_model, source_path)
    _validate_head_replacement(get_path(target_model, target_path), source_head, None)
    return eqx.tree_at(
        lambda model: get_path(model, target_path),
        target_model,
        source_head,
    )


def set_stochastic_depth_rate(
    model: PyTree,
    rate: float,
    *,
    exclude: str | TargetSpec | Path | None = None,
    tagger: Tagger = canonical_tags_for_path,
) -> PyTree:
    """Return ``model`` with Equimo stochastic-depth module rates set to ``rate``."""

    return _set_module_probability(
        model,
        rate,
        module_types=(DropPath, DropPathAdd),
        exclude=exclude,
        tagger=tagger,
    )


def disable_stochastic_depth(
    model: PyTree,
    *,
    exclude: str | TargetSpec | Path | None = None,
    tagger: Tagger = canonical_tags_for_path,
) -> PyTree:
    """Return ``model`` with Equimo stochastic depth disabled."""

    return set_stochastic_depth_rate(model, 0.0, exclude=exclude, tagger=tagger)


def set_dropout_rate(
    model: PyTree,
    rate: float,
    *,
    exclude: str | TargetSpec | Path | None = None,
    tagger: Tagger = canonical_tags_for_path,
) -> PyTree:
    """Return ``model`` with Equinox dropout module rates set to ``rate``."""

    return _set_module_probability(
        model,
        rate,
        module_types=(eqx.nn.Dropout,),
        exclude=exclude,
        tagger=tagger,
    )


def disable_dropout(
    model: PyTree,
    *,
    exclude: str | TargetSpec | Path | None = None,
    tagger: Tagger = canonical_tags_for_path,
) -> PyTree:
    """Return ``model`` with Equinox dropout modules disabled."""

    return set_dropout_rate(model, 0.0, exclude=exclude, tagger=tagger)


def extract_subtree(
    model: PyTree,
    target: TargetSpec,
    *,
    tagger: Tagger = canonical_tags_for_path,
) -> PyTree:
    """Return a tree containing only leaves selected by ``target``."""

    plan = prepare_finetune(
        model,
        trainable=TrainableSpec(mode="peft", target=target, train_head=False),
        tagger=tagger,
    )
    return plan.trainable


def _set_module_probability(
    model: PyTree,
    rate: float,
    *,
    module_types: tuple[type[Any], ...],
    exclude: str | TargetSpec | Path | None,
    tagger: Tagger,
) -> PyTree:
    modules = iter_wrappers(model, module_types)
    if not modules:
        # Nothing to change, so an exclusion naming no module is not an error.
        return model
    exclude_path = _resolve_exclude_path(model, exclude, tagger=tagger)
    updated = model
    for path, module in modules:
        if exclude_path is not None and is_path_prefix(exclude_path, path):
            continue
        replacement = eqx.tree_at(lambda item: item.p, module, float(rate))
        updated = eqx.tree_at(
            lambda tree, module_path=path: get_path(tree, module_path),
            updated,
            replacement,
        )
    return updated


def _resolve_exclude_path(
    model: PyTree,
    exclude: str | TargetSpec | Path | None,
    *,
    tagger: Tagger,
) -> Path | None:
    if exclude is None:
        return None
    if isinstance(exclude, TargetSpec):
        return _resolve_module_selector_path(model, exclude, tagger=tagger)
    if isinstance(exclude, tuple):
        return exclude
    return _resolve_module_selector_path(model, exclude, tagger=tagger)


def _resolve_module_selector_path(
    model: PyTree,
    selector: str | TargetSpec,
    *,
    tagger: Tagger,
) -> Path:
    if isinstance(selector, str):
        if hasattr(model, selector):
            return (selector,)
        selector = TargetSpec(tags_any=(selector,))
    return _resolve_single_module_path(model, selector, tagger=tagger)


def _resolve_single_module_path(
    model: PyTree,
    selector: TargetSpec,
    *,
    tagger: Tagger,
) -> tuple[str | int, ...]:
    paths = {
        info.path[:-1]
        for info in resolve_target(model, selector, allow_empty=False, tagger=tagger)
    }
    if len(paths) != 1:
        raise ValueError(
            "replace_head requires exactly one target module; "
            f"resolved {len(paths)} module paths."
        )
    return next(iter(paths))


def _validate_head_replacement(
    old_head: Any,
    new_head: Any,
    sample_features: jax.Array | None,
) -> None:
    old_in = _head_in_features(old_head)
    new_in = _head_in_features(new_head)
    if old_in is not None and new_in is not None and old_in != new_in:
        raise ValueError(
            "replace_head input-feature mismatch: "
            f"old head expects {old_in}, new head expects {new_in}."
        )

    if sample_features is None:
        return
    if sample_features.ndim == 0:
        raise ValueError("replace_head sample_features must have a feature axis.")
    # A conv head reads channels-first features.
    first_layer = _head_layer(new_head, first=True)
    if first_layer is None:
        first_layer = _head_layer(old_head, first=True)
    feature_axis = 0 if isinstance(first_layer, eqx.nn.Conv) else -1
    feature_dim = int(sample_features.shape[feature_axis])
    expected = new_in if new_in is not None else old_in
    if expected is not None and feature_dim != expected:
        raise ValueError(
            "replace_head sample feature dimension mismatch: "
            f"sample has {feature_dim}, selected head expects {expected}."
        )
    _validate_head_call(new_head, sample_features)


def _validate_head_call(head: Any, sample_features: jax.Array) -> None:
    try:
        output = head(sample_features)
    except Exception as error:
        raise ValueError(
            "replace_head could not call the replacement head with sample_features."
        ) from error
    if not eqx.is_array(output):
        raise ValueError(
            "replace_head sample validation expected the replacement head to return an array."
        )
    if jnp.asarray(output).shape == ():
        raise ValueError(
            "replace_head sample validation expected a non-scalar head output."
        )


_HEAD_LAYERS = (eqx.nn.Linear, eqx.nn.Conv)


def _head_layer(head: Any, *, first: bool) -> eqx.nn.Linear | eqx.nn.Conv | None:
    """Return the first (or last) linear or conv layer of a head, if inspectable."""

    if isinstance(head, _HEAD_LAYERS):
        return head
    for name in ("linear", "projection"):
        layer = getattr(head, name, None)
        if isinstance(layer, _HEAD_LAYERS):
            return layer
    nested_head = getattr(head, "head", None)
    if nested_head is not None and nested_head is not head:
        layer = _head_layer(nested_head, first=first)
        if layer is not None:
            return layer
    layers = getattr(head, "layers", None)
    if layers:
        edge = layers[0] if first else layers[-1]
        if isinstance(edge, _HEAD_LAYERS):
            return edge
    return None


def _head_in_features(head: Any) -> int | None:
    layer = _head_layer(head, first=True)
    if isinstance(layer, eqx.nn.Linear):
        return int(layer.in_features)
    return None if layer is None else int(layer.in_channels)


def _head_out_features(head: Any) -> int | None:
    layer = _head_layer(head, first=False)
    if isinstance(layer, eqx.nn.Linear):
        return int(layer.out_features)
    return None if layer is None else int(layer.out_channels)


def _validate_declared_head_dimensions(
    head: Any,
    *,
    in_features: int,
    out_features: int,
    context: str,
) -> None:
    """Validate inspectable head dimensions against a public declaration."""

    actual_in = _head_in_features(head)
    if actual_in is not None and actual_in != in_features:
        raise ValueError(
            f"{context} input-feature mismatch: declared {in_features}, "
            f"head expects {actual_in}."
        )
    actual_out = _head_out_features(head)
    if actual_out is not None and actual_out != out_features:
        raise ValueError(
            f"{context} output-feature mismatch: declared {out_features}, "
            f"head produces {actual_out}."
        )


def _labels_from_param_info(param_info: PyTree) -> PyTree:
    import jax.tree_util as jtu

    from .config import ParamInfo

    return jtu.tree_map(
        lambda info: info.label if isinstance(info, ParamInfo) else None,
        param_info,
    )


def _identities_from_param_info(param_info: PyTree, model: PyTree) -> PyTree:
    import jax.tree_util as jtu

    from .config import ParamIdentity, ParamInfo
    from .paths import iter_param_leaves, path_to_str

    alias_by_path = _alias_groups_by_path(model, iter_param_leaves, path_to_str)

    def identity(info):
        if not isinstance(info, ParamInfo) or not info.is_inexact_array:
            return None
        logical_id = info.logical_id or path_to_str(info.path)
        module_id = path_to_str(info.path[:-1])
        return ParamIdentity(
            logical_id=logical_id,
            module_id=module_id,
            leaf_role=info.role or (str(info.path[-1]) if info.path else "root"),
            physical_path=info.path,
            tags=info.tags,
            depth=info.depth,
            alias_group=alias_by_path.get(info.path),
            layout=info.layout,
            segment=info.segment,
        )

    return jtu.tree_map(identity, param_info)


def _alias_groups_by_path(
    model: PyTree, iter_param_leaves, path_to_str
) -> dict[tuple[str | int, ...], str]:
    by_object: dict[int, list[tuple[str | int, ...]]] = {}
    for path, leaf in iter_param_leaves(model):
        if eqx.is_inexact_array(leaf):
            by_object.setdefault(id(leaf), []).append(path)
    aliases: dict[tuple[str | int, ...], str] = {}
    for paths in by_object.values():
        if len(paths) < 2:
            continue
        canonical = tuple(sorted(path_to_str(path) for path in paths))
        alias_group = "alias:" + "|".join(canonical)
        for path in paths:
            aliases[path] = alias_group
    return aliases


__all__ = (
    "disable_dropout",
    "disable_stochastic_depth",
    "extract_subtree",
    "prepare_finetune",
    "replace_head",
    "set_dropout_rate",
    "set_stochastic_depth_rate",
    "transfer_head",
)
