"""Semantic tags inferred from Meristax parameter paths."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, Literal

import jax
import jax.tree_util as jtu
import numpy as np

type Path = tuple[str | int, ...]
# Called with a leaf's path and the leaf, or with a module's path and None
# (see resolve_tagger).
Tagger = Callable[[Path, Any], Iterable[str]]

# ``pos_emb_funct`` holds the Swin-v2 continuous position-bias MLP.
_POSITION_EMBED_PARTS = frozenset(
    {"pos_embed", "position_embed", "position_embedding", "pos_emb_funct"}
)
_CLASS_TOKEN_PARTS = frozenset({"cls_token", "cls_tokens"})
_REGISTER_TOKEN_PARTS = frozenset(
    {"reg_token", "reg_tokens", "register_token", "register_tokens"}
)

CANONICAL_TAGS: tuple[str, ...] = (
    "embedding",
    "embedding.patch",
    "embedding.position",
    "embedding.class_token",
    "embedding.register_token",
    "embedding.distillation_token",
    "embedding.mask_token",
    "embedding.token",
    "block",
    "block.attention",
    "block.attention.qkv",
    "block.attention.q",
    "block.attention.k",
    "block.attention.v",
    "block.attention.proj",
    "attention",
    "attention.qkv",
    "attention.q",
    "attention.k",
    "attention.v",
    "attention.proj",
    "block.mlp",
    "block.mlp.hidden",
    "block.mlp.fc1",
    "block.mlp.fc2",
    "block.norm.pre",
    "block.norm.post",
    "block.drop_path",
    "block.layer_scale",
    "mlp",
    "mlp.hidden",
    "mlp.fc1",
    "mlp.fc2",
    "stem",
    "stage",
    "stage.block",
    "stage.downsample",
    "conv",
    "conv.depthwise",
    "conv.pointwise",
    "norm",
    "pool",
    "head",
    "head.classifier",
    "head.projection",
    "audio.frontend",
    "audio.spectrogram",
    "audio.patch_embed",
    "audio.frame_encoder",
    "audio.transformer.block",
    "audio.pooling",
    "audio.ctc_head",
    "audio.tagging_head",
    "text.embedding",
    "text.position",
    "text.token_type",
    "text.block",
    "text.attention.qkv",
    "text.attention.q",
    "text.attention.k",
    "text.attention.v",
    "text.attention.proj",
    "text.mlp.fc1",
    "text.mlp.fc2",
    "text.pooler",
    "text.projection_head",
    "tabular.encoder",
    "tabular.tokenizer",
    "tabular.block",
    "tabular.head",
    "ssm",
    "buffer",
    "vector",
)


def canonical_tags_for_path(path: Path, leaf: Any | None = None) -> frozenset[str]:
    """Infer canonical semantic tags from an Meristax-style parameter path.

    When *leaf* is an array with at most one axis, it also gets ``vector``.
    """

    parts = tuple(str(part) for part in path)
    tags: set[str] = set()

    if "patch_embed" in parts:
        tags.update(("embedding", "embedding.patch"))
    if any(_is_position_embed_part(part) for part in parts):
        tags.update(("embedding", "embedding.position"))
    if _CLASS_TOKEN_PARTS.intersection(parts):
        tags.update(("embedding", "embedding.class_token"))
    if _REGISTER_TOKEN_PARTS.intersection(parts):
        tags.update(("embedding", "embedding.register_token"))
    if "dist_token" in parts:
        tags.update(("embedding", "embedding.distillation_token"))
    if "mask_token" in parts:
        tags.update(("embedding", "embedding.mask_token"))
    if "token_embed" in parts or "token_embedding" in parts:
        tags.update(("embedding", "embedding.token"))
    if "queries" in parts:
        tags.update(("embedding", "embedding.token"))

    depth = infer_depth(path)
    if depth is not None:
        tags.add("block")
        tags.add(f"block.{depth}")

    _add_attention_tags(parts, tags)
    _add_mlp_tags(parts, tags)
    _add_norm_tags(parts, tags)
    _add_conv_stage_tags(parts, tags)
    _add_peft_tags(parts, tags)

    if "head" in parts or "classifier" in parts:
        tags.update(("head", "head.classifier"))
    if any(part in parts for part in ("class_head", "mask_head", "upscale")):
        tags.add("head")
    if "backbone" in parts:
        tags.add("backbone")
    if "projection_head" in parts:
        tags.update(("head", "head.projection"))
    if "pool" in parts or "pooler" in parts:
        tags.add("pool")
    if "encoder" in parts:
        tags.add("tabular.encoder")
    if "tokenizer" in parts:
        tags.add("tabular.tokenizer")

    last = parts[-1] if parts else ""
    if last == "bias" or last.endswith("_bias"):
        tags.add("bias")
    elif last in ("weight", "scale"):
        tags.add("weight")

    if isinstance(leaf, jax.Array | np.ndarray) and leaf.ndim <= 1:
        tags.add("vector")

    return frozenset(tags)


def infer_depth(path: Path) -> int | None:
    """Infer semantic block depth from common Meristax path shapes."""

    parts = tuple(str(part) for part in path)
    depth = infer_block_depth(path)
    if depth is not None:
        return depth

    for index, part in enumerate(parts[:-1]):
        if part == "stages":
            stage = _maybe_int(parts[index + 1])
            if stage is not None:
                return stage

    return None


def infer_block_depth(path: Path) -> int | None:
    """Infer the innermost block index from a parameter path."""

    parts = tuple(str(part) for part in path)
    return _last_indexed_depth(parts, {"blocks", "block"})


def infer_depth_from_tags(
    tags: Iterable[str],
    *,
    axis: Literal["block", "stage"] = "block",
) -> int | None:
    """Return the index that ``<axis>.<N>`` tags, such as ``block.3``, give.

    Taggers of models whose paths carry no indices, such as graphs imported
    with flat layer names, describe depth this way.

    Raises:
        ValueError: If *axis* is unknown or the tags name several indices.
    """

    if axis not in ("block", "stage"):
        raise ValueError(f"Depth axis must be 'block' or 'stage', got {axis!r}.")
    prefix = f"{axis}."
    depths = {
        int(tag[len(prefix) :])
        for tag in tags
        if tag.startswith(prefix) and tag[len(prefix) :].isdecimal()
    }
    if len(depths) > 1:
        raise ValueError(f"Tags name several {axis} indices: {sorted(depths)}.")
    return next(iter(depths), None)


def resolve_tagger(tree: Any, tagger: Tagger | None = None) -> Tagger | None:
    """Return *tagger*, else the tagger *tree* declares, else ``None``.

    A model declares its tagger with a ``parameter_tags(path, leaf)`` method,
    so that functions taking ``tagger=None`` describe its leaves without being
    told how; models whose paths do not follow Meristax's layout, such as graphs
    imported with flat layer names, use it. Only the object passed is read: a
    wrapper around the model, or a container of models, declares nothing.
    Taggers run while tracing, so they may read only a leaf's path, shape, and
    dtype. Hashes that identify a fine-tuning base also ask whether a module
    that computes tables from its settings, such as RoPE, belongs to the
    head; they pass that module's path with ``leaf=None``, which a tagger
    must accept and then decide from the path alone.
    """

    if tagger is not None:
        return tagger
    declared = getattr(tree, "parameter_tags", None)
    return declared if callable(declared) else None


def key_path_to_path(key_path: tuple[Any, ...]) -> Path:
    """Convert a JAX key path into Meristax's stable path representation."""

    return tuple(_key_to_part(key) for key in key_path)


def _key_to_part(key: Any) -> str | int:
    if isinstance(key, jtu.GetAttrKey):
        return key.name
    if isinstance(key, jtu.SequenceKey):
        return key.idx
    if isinstance(key, jtu.DictKey):
        return _normalise_part(key.key)

    flattened_index_key = getattr(jtu, "FlattenedIndexKey", None)
    if flattened_index_key is not None and isinstance(key, flattened_index_key):
        return _normalise_part(key.key)

    return _normalise_part(key)


def _normalise_part(part: Any) -> str | int:
    return part if isinstance(part, int) else str(part)


def _add_attention_tags(parts: tuple[str, ...], tags: set[str]) -> None:
    for index, part in enumerate(parts[:-1]):
        if part not in {
            "attn",
            "attention",
            "self_attn",
            "self_attention",
            "cross_attn",
        }:
            continue
        tags.update(("attention", "block.attention"))
        next_part = parts[index + 1]
        # A block with several cross-attentions holds them in a tuple.
        if next_part.isdecimal() and index + 2 < len(parts):
            next_part = parts[index + 2]
        if next_part == "qkv":
            tags.update(("attention.qkv", "block.attention.qkv"))
        elif next_part in {"proj", "out_proj", "projection"}:
            tags.update(("attention.proj", "block.attention.proj"))
        elif next_part in {"q", "query"}:
            tags.update(("attention.q", "block.attention.q"))
        elif next_part in {"k", "key"}:
            tags.update(("attention.k", "block.attention.k"))
        elif next_part in {"v", "value"}:
            tags.update(("attention.v", "block.attention.v"))


def _add_mlp_tags(parts: tuple[str, ...], tags: set[str]) -> None:
    mlp_like = bool({"mlp", "ffn", "feed_forward"}.intersection(parts))
    if not mlp_like:
        return
    tags.update(("mlp", "block.mlp"))
    if "fc1" in parts:
        tags.update(("mlp.hidden", "block.mlp.hidden", "mlp.fc1", "block.mlp.fc1"))
    if "fc2" in parts:
        tags.update(("mlp.fc2", "block.mlp.fc2"))


def _add_norm_tags(parts: tuple[str, ...], tags: set[str]) -> None:
    norm_parts = {"norm", "prenorm", "norm1", "norm2", "ln", "layer_norm"}
    matched = norm_parts.intersection(parts)
    matched.update(part for part in parts if part.endswith("_norm"))
    if not matched:
        return

    tags.add("norm")
    if "norm1" in matched or "prenorm" in matched:
        tags.add("block.norm.pre")
    if "norm2" in matched:
        tags.add("block.norm.post")


def _add_conv_stage_tags(parts: tuple[str, ...], tags: set[str]) -> None:
    if "stem" in parts:
        tags.add("stem")
    if "stages" in parts or "stage" in parts:
        tags.add("stage")
        if "blocks" in parts or "block" in parts:
            tags.add("stage.block")
        if "downsample" in parts:
            tags.add("stage.downsample")
    # Imported graphs name layers like ``Conv_0``, ``DWConv`` or ``PWConv1``.
    lowered = tuple(part.lower() for part in parts)
    if any("conv" in part for part in lowered):
        tags.add("conv")
    if any(part in {"dwconv", "depthwise_conv", "depthwise"} for part in lowered):
        tags.add("conv.depthwise")
    if any(
        part.startswith("pwconv") or part in {"pointwise_conv", "pointwise"}
        for part in lowered
    ):
        tags.add("conv.pointwise")


def _add_peft_tags(parts: tuple[str, ...], tags: set[str]) -> None:
    if "frozen_A" in parts:
        tags.update(("lora_fa", "peft.metadata"))
    if "lora_fa_B" in parts:
        tags.update(("peft", "lora_fa", "lora_fa.factor_B"))
    if "lora_A" in parts:
        tags.update(("lora", "lora.factor_A"))
    if "lora_B" in parts:
        tags.update(("lora", "lora.factor_B"))
    if "coefficients_real" in parts or "coefficients_imag" in parts:
        tags.update(("peft", "fourierft"))
    if "frequency_indices" in parts:
        tags.add("peft.metadata")
    if "skew" in parts:
        tags.update(("peft", "orthogonal"))
    if "basis_scales" in parts:
        tags.update(("peft", "randlora", "randlora.scale"))
    if "random_A" in parts or "random_B" in parts:
        tags.update(("randlora", "peft.metadata"))
    if "singular" in parts and "adalora" in parts:
        tags.update(("adalora", "adalora.singular"))
    if "rank_mask" in parts:
        tags.update(("lora", "lora.rank_mask"))
    if "base_weight_delta" in parts:
        tags.add("peft.metadata")
    if "magnitude" in parts:
        tags.update(("dora", "dora.magnitude"))
    if "adapter" in parts or "adapters" in parts:
        tags.add("adapter")
    if "adapter_fusion" in parts:
        tags.update(("adapter", "adapter_fusion"))
    if "prompt" in parts or "prompts" in parts:
        tags.add("prompt")
    if (
        "prefix" in parts
        or "prefixes" in parts
        or any(part.startswith("prefix_") for part in parts)
    ):
        tags.add("prefix")
    if "ia3" in parts:
        tags.add("ia3")
    if "vera_input_scale" in parts or "vera_output_scale" in parts:
        tags.add("vera")
    if "scale_shift" in parts:
        tags.add("scale_shift")


def _maybe_int(value: str) -> int | None:
    return int(value) if value.isdecimal() else None


def _is_position_embed_part(part: str) -> bool:
    return part in _POSITION_EMBED_PARTS or any(
        part.endswith(f"_{suffix}") for suffix in _POSITION_EMBED_PARTS
    )


def _last_indexed_depth(parts: tuple[str, ...], names: set[str]) -> int | None:
    depth = None
    for index, part in enumerate(parts[:-1]):
        if part in names:
            value = _maybe_int(parts[index + 1])
            if value is not None:
                depth = value
    return depth


__all__ = (
    "CANONICAL_TAGS",
    "Path",
    "Tagger",
    "canonical_tags_for_path",
    "infer_block_depth",
    "infer_depth",
    "infer_depth_from_tags",
    "key_path_to_path",
    "resolve_tagger",
)
