"""Parameter labels and learning-rate metadata for fine-tuning plans."""

from __future__ import annotations

from dataclasses import replace
from collections.abc import Iterable
from typing import Any

import equinox as eqx
import jax.tree_util as jtu

from equimo.core.tags import infer_block_depth, infer_depth, infer_depth_from_tags

from ._typing import Path, PyTree
from ._blocks import model_block_depth, vision_block_depths
from .config import GroupSpec, LLRDConfig, ParamInfo
from .paths import iter_param_leaves, key_path_to_path
from .tags import Tagger, _model_param_info, canonical_tags_for_path


def make_param_labels(
    model: PyTree,
    llrd_config: LLRDConfig | None = None,
    *,
    trainable_paths: frozenset[Path] | None = None,
    tagger: Tagger = canonical_tags_for_path,
) -> PyTree:
    """Return a PyTree of optimizer-group labels for parameter leaves.

    Without ``trainable_paths``, every floating leaf except buffers is
    labeled; other leaves get ``None``.
    """

    info_tree, _ = make_labeled_param_info_tree(
        model,
        llrd_config,
        trainable_paths=trainable_paths,
        tagger=tagger,
    )
    return jtu.tree_map(_label_from_info, info_tree)


def make_labeled_param_info_tree(
    model: PyTree,
    llrd_config: LLRDConfig | None = None,
    *,
    trainable_paths: frozenset[Path] | None = None,
    tagger: Tagger = canonical_tags_for_path,
) -> tuple[PyTree, dict[str, GroupSpec]]:
    """Build a ``ParamInfo`` tree with trainability, labels, and group specs."""

    config = LLRDConfig(decay=1.0) if llrd_config is None else llrd_config
    block_depths = vision_block_depths(model)
    param_info = _model_param_info(model, tagger)
    infos: dict[Path, ParamInfo] = {}
    for path, leaf in iter_param_leaves(model):
        info = param_info(path, leaf)
        infos[path] = replace(info, depth=_llrd_depth(info, config, block_depths))
    selected_paths = (
        frozenset(path for path, info in infos.items() if "buffer" not in info.tags)
        if trainable_paths is None
        else trainable_paths
    )
    all_depths = _sorted_depths(infos.values())
    selected_depths = _sorted_depths(
        info for path, info in infos.items() if path in selected_paths
    )
    filtered = eqx.filter(model, eqx.is_inexact_array)
    group_specs: dict[str, GroupSpec] = {}

    def make_info(key_path: tuple[Any, ...], leaf: Any) -> ParamInfo | None:
        if not eqx.is_inexact_array(leaf):
            return None

        path = key_path_to_path(key_path)
        base = infos[path]
        trainable = path in selected_paths
        weight_decay = trainable and _uses_weight_decay(base, config)
        lr_multiplier = (
            _lr_multiplier(base, config, all_depths, selected_depths)
            if trainable
            else None
        )
        label = _label_for_info(base, config, weight_decay) if trainable else None

        info = replace(
            base,
            trainable=trainable,
            weight_decay=weight_decay,
            lr_multiplier=lr_multiplier,
            label=label,
        )
        if trainable and label is not None and lr_multiplier is not None:
            if label in group_specs:
                group_specs[label] = _merge_group_spec(group_specs[label], info)
            else:
                group_specs[label] = GroupSpec(
                    label=label,
                    role=info.role,
                    depth=info.depth,
                    lr_multiplier=lr_multiplier,
                    weight_decay=weight_decay,
                    tags=tuple(sorted(info.tags)),
                    tags_all=tuple(sorted(info.tags)),
                    roles=(info.role,) if info.role else (),
                )
        return info

    return jtu.tree_map_with_path(make_info, filtered), group_specs


def _merge_group_spec(group: GroupSpec, info: ParamInfo) -> GroupSpec:
    if (
        group.lr_multiplier != info.lr_multiplier
        or group.weight_decay != info.weight_decay
    ):
        raise ValueError(
            f"Optimizer label {group.label!r} has inconsistent learning rate "
            f"or weight decay at {info.logical_id!r}."
        )
    # Tag-based optimizer rules read ``tags``, so it keeps only the tags every
    # leaf of the group shares.
    tags = tuple(sorted(set(group.tags).intersection(info.tags)))
    tags_all = tuple(sorted(set(group.tags_all).union(info.tags)))
    roles = set(group.roles)
    if info.role:
        roles.add(info.role)
    sorted_roles = tuple(sorted(roles))
    return replace(
        group,
        tags=tags,
        tags_all=tags_all,
        roles=sorted_roles,
        mixed_roles=len(sorted_roles) > 1,
    )


def _label_from_info(info: ParamInfo | None) -> str | None:
    return info.label if isinstance(info, ParamInfo) else None


def _uses_weight_decay(info: ParamInfo, config: LLRDConfig) -> bool:
    return info.tags.isdisjoint(config.no_weight_decay_tags)


def _label_for_info(
    info: ParamInfo,
    config: LLRDConfig,
    weight_decay: bool,
) -> str:
    suffix = "decay" if weight_decay else "no_decay"
    return f"{_label_base(info, config)}_{suffix}"


def _label_base(info: ParamInfo, config: LLRDConfig) -> str:
    method = _peft_label(info)
    if method is None:
        return _location_label(info, config)
    # An optimizer group has one learning rate, so PEFT labels name the
    # location whenever the configuration gives locations different rates.
    if _uniform_learning_rates(config):
        return method
    return f"{method}_{_location_label(info, config)}"


def _uniform_learning_rates(config: LLRDConfig) -> bool:
    """Whether :func:`_lr_multiplier` gives every leaf a multiplier of one."""
    return (
        config.decay == 1.0
        and config.top_block_lr_multiplier == 1.0
        and config.head_lr_multiplier == 1.0
        and config.embedding_lr_multiplier in (None, 1.0)
    )


def _peft_label(info: ParamInfo) -> str | None:
    if "lora.factor_A" in info.tags:
        return "lora_A"
    if "lora.factor_B" in info.tags:
        return "lora_B"
    if "lora_fa.factor_B" in info.tags:
        return "lora_fa_B"
    if "adalora.P" in info.tags:
        return "adalora_P"
    if "adalora.singular" in info.tags:
        return "adalora_singular"
    if "adalora.Q" in info.tags:
        return "adalora_Q"
    if "fourierft" in info.tags:
        return "fourierft"
    if "orthogonal" in info.tags:
        return "orthogonal"
    if "randlora.scale" in info.tags:
        return "randlora_scale"
    if "randlora" in info.tags:
        return "randlora"
    if "lora" in info.tags:
        return "lora"
    if "dora.magnitude" in info.tags:
        return "dora_magnitude"
    if "dora" in info.tags:
        return "dora"
    if "adapter" in info.tags:
        return "adapter"
    if "prompt" in info.tags:
        return "prompt"
    if "prefix" in info.tags:
        return "prefix"
    if "scale_shift" in info.tags:
        return "scale_shift"
    if "ia3" in info.tags:
        return "ia3"
    if "vera" in info.tags:
        return "vera"
    return None


def _location_label(info: ParamInfo, config: LLRDConfig) -> str:
    if "head" in info.tags:
        return config.head_label
    if info.depth is not None:
        return config.block_label_format.format(depth=info.depth)
    if any(tag.startswith("embedding.") for tag in info.tags):
        return config.embedding_label
    if "norm" in info.tags:
        return "norm"
    if "bias" in info.tags:
        return "bias"
    return "param"


def _lr_multiplier(
    info: ParamInfo,
    config: LLRDConfig,
    all_depths: tuple[int, ...],
    selected_depths: tuple[int, ...],
) -> float:
    if "head" in info.tags:
        return float(config.head_lr_multiplier)

    max_depth = None
    if config.rebase_selected_depth and selected_depths:
        max_depth = max(selected_depths)
    elif all_depths:
        max_depth = max(all_depths)

    if info.depth is not None and max_depth is not None:
        return float(
            config.top_block_lr_multiplier * config.decay ** (max_depth - info.depth)
        )

    if any(tag.startswith("embedding.") for tag in info.tags):
        if config.embedding_lr_multiplier is not None:
            return float(config.embedding_lr_multiplier)
        if max_depth is not None:
            return float(
                config.top_block_lr_multiplier * config.decay ** (max_depth + 1)
            )

    return 1.0


def _sorted_depths(infos: Iterable[ParamInfo]) -> tuple[int, ...]:
    return tuple(sorted({info.depth for info in infos if info.depth is not None}))


def _llrd_depth(
    info: ParamInfo, config: LLRDConfig, block_depths: dict[Path, int]
) -> int | None:
    """Depth of *info* along ``config.depth_axis``.

    Tags give the depth only when the path has no block or stage index:
    the canonical tagger writes ``block.<N>`` with a stage index for
    stage-only paths, which is not a block depth.
    """

    path = info.path
    parts = tuple(str(part) for part in path)
    if config.depth_axis == "block":
        depth = model_block_depth(path, block_depths)
        if depth is None:
            depth = infer_block_depth(path)
    elif config.depth_axis == "stage":
        depth = _indexed_depth(parts, {"stages", "stage"})
    elif config.depth_axis == "module":
        return _first_numeric_part(parts)
    else:
        raise ValueError("LLRDConfig.depth_axis must be 'block', 'stage', or 'module'.")
    if depth is None and infer_depth(path) is None:
        depth = infer_depth_from_tags(info.tags, axis=config.depth_axis)
    return depth


def _indexed_depth(parts: tuple[str, ...], names: set[str]) -> int | None:
    for index, part in enumerate(parts[:-1]):
        if part not in names:
            continue
        depth = _maybe_int(parts[index + 1])
        if depth is not None:
            return depth
    return None


def _first_numeric_part(parts: tuple[str, ...]) -> int | None:
    for part in parts:
        value = _maybe_int(part)
        if value is not None:
            return value
    return None


def _maybe_int(value: str) -> int | None:
    return int(value) if value.isdecimal() else None


__all__ = (
    "make_labeled_param_info_tree",
    "make_param_labels",
)
