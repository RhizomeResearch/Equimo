"""Model structure that fine-tuning reads: block depths and prefix tokens."""

from __future__ import annotations

import jax.tree_util as jtu

from ._typing import Path, PyTree
from .paths import is_path_prefix, key_path_to_path


def vision_block_depths(model: PyTree) -> dict[Path, int]:
    """Map concrete ViT block paths to their execution-order depths."""

    from meristax.vision.models.vit import VisionTransformer

    depths: dict[Path, int] = {}
    for key_path, node in jtu.tree_leaves_with_path(
        model, is_leaf=lambda value: isinstance(value, VisionTransformer)
    ):
        if not isinstance(node, VisionTransformer):
            continue
        prefix = (*key_path_to_path(key_path), "blocks")
        depth = 0
        for chunk_index, chunk in enumerate(node.blocks):
            for block_index, _ in enumerate(chunk.blocks or ()):
                depths[(*prefix, chunk_index, "blocks", block_index)] = depth
                depth += 1
    return depths


def model_block_depth(path: Path, depths: dict[Path, int]) -> int | None:
    """Find the concrete block containing a parameter path."""

    matches = (
        (len(prefix), depth)
        for prefix, depth in depths.items()
        if is_path_prefix(prefix, path)
    )
    return max(matches, default=(0, None))[1]


def prefix_token_count(model: PyTree) -> int:
    """Return the class, distillation and register tokens *model* puts directly
    before its patch or input tokens (after any leading tokens such as EoMT
    queries, which ``num_leading_tokens`` declares).

    Declared counts win; otherwise the class, distillation and register
    tokens are counted, a token without a leading token axis as one.
    """

    if hasattr(model, "num_base_prefix_tokens"):
        return int(model.num_base_prefix_tokens)
    if hasattr(model, "num_prefix_tokens"):
        return int(model.num_prefix_tokens)
    count = 0
    for name in ("cls_token", "dist_token"):
        token = getattr(model, name, None)
        if token is not None:
            count += (
                int(token.shape[0]) if hasattr(token, "shape") and token.ndim > 1 else 1
            )
    reg_tokens = getattr(model, "reg_tokens", None)
    if reg_tokens is not None:
        count += int(reg_tokens.shape[0]) if hasattr(reg_tokens, "shape") else 1
    return count
