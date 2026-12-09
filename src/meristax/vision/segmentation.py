"""Prediction adapters for query-based image segmentation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import lax
from jaxtyping import Array, Bool, Float

from meristax.core.ops import softmax


class QueryMaskPrediction(Protocol):
    """Readable class and mask logits from a query segmentation model."""

    @property
    def class_logits(self) -> jax.Array: ...

    @property
    def mask_logits(self) -> jax.Array: ...


class QuerySegmentationOutput(Protocol):
    """Shared prediction view for query segmentation model outputs."""

    @property
    def final(self) -> QueryMaskPrediction: ...

    @property
    def auxiliary(self) -> tuple[QueryMaskPrediction, ...]: ...


class PanopticPrediction(eqx.Module):
    """Class and segment maps; ``num_classes`` and ``-1`` mean void."""

    class_ids: jax.Array
    segment_ids: jax.Array


def resize_mask_logits(mask_logits: jax.Array, size: tuple[int, int]) -> jax.Array:
    """Resize query logits before sigmoid, using half-pixel bilinear sampling."""
    if mask_logits.ndim != 3 or min(size) <= 0:
        raise ValueError("Expected (queries, height, width) logits and positive size.")
    return jax.image.resize(
        mask_logits, (mask_logits.shape[0], *size), "linear", antialias=False
    )


def _query_attention_mask(
    mask_logits: jax.Array,
    grid: tuple[int, int],
    probability: jax.Array,
    key: jax.Array,
    *,
    num_prefix_tokens: int,
    num_suffix_tokens: int,
) -> jax.Array:
    """Restrict each query to its predicted patches in query/prefix/patch/suffix order.

    Each query keeps its mask with ``probability``; otherwise, like every
    non-query row, it attends to all tokens. Queries always attend to prefix and
    suffix tokens: the references mask only the patch span (tue-mps/eomt
    models/eomt.py:135-141 at 7bd19dd), and ViT-5 registers after the patches
    take the role of their prefix registers.
    """
    num_queries = mask_logits.shape[0]
    num_patches = grid[0] * grid[1]
    allowed = resize_mask_logits(mask_logits, grid) > 0
    # Strict: uniform draws include exactly zero, which must not keep a mask at probability zero.
    keep = jr.uniform(key, (num_queries,)) < probability
    allowed = jnp.where(keep[:, None, None], allowed, True)
    patch_start = num_queries + num_prefix_tokens
    patch_end = patch_start + num_patches
    length = patch_end + num_suffix_tokens
    mask = jnp.ones((length, length), dtype=jnp.bool_)
    return mask.at[:num_queries, patch_start:patch_end].set(
        allowed.reshape(num_queries, num_patches)
    )


def _anneal_mask_probabilities(
    step: int | jax.Array,
    start_steps: tuple[int, ...],
    end_steps: tuple[int, ...],
    power: float,
) -> jax.Array:
    """Compute per-block polynomial mask retention probabilities."""
    if not start_steps or len(start_steps) != len(end_steps):
        raise ValueError("Mask annealing boundaries must have equal nonzero lengths.")
    if any(end <= start for start, end in zip(start_steps, end_steps, strict=True)):
        raise ValueError("Each mask annealing end must follow its start.")
    if power <= 0:
        raise ValueError("Mask annealing power must be positive.")
    step = jnp.asarray(step, dtype=jnp.int32)
    start = jnp.asarray(start_steps, dtype=jnp.float32)
    end = jnp.asarray(end_steps, dtype=jnp.float32)
    progress = jnp.clip((step.astype(jnp.float32) - start) / (end - start), 0, 1)
    # GPU float32 division is not correctly rounded (600 / 600 is 0.99999994 on an H100),
    # so the end step itself, not the quotient reaching one, removes the masks.
    ended = step >= jnp.asarray(end_steps, dtype=jnp.int32)
    return jnp.where(ended, 0.0, (1 - progress) ** power)


def semantic_scores(
    mask_logits: jax.Array,
    class_logits: jax.Array,
    *,
    output_size: tuple[int, int] | None = None,
) -> jax.Array:
    """Combine query masks and class scores, excluding no-object afterward."""
    _validate_logits(mask_logits, class_logits)
    if output_size is not None:
        mask_logits = resize_mask_logits(mask_logits, output_size)
    classes = softmax(class_logits.astype(jnp.float32), axis=-1)[..., :-1]
    masks = jax.nn.sigmoid(mask_logits.astype(jnp.float32))
    return jnp.einsum("qc,qhw->chw", classes, masks)


def semantic_class_map(
    mask_logits: jax.Array,
    class_logits: jax.Array,
    *,
    output_size: tuple[int, int] | None = None,
) -> jax.Array:
    """Return the highest-scoring semantic class at each pixel."""
    return jnp.argmax(
        semantic_scores(mask_logits, class_logits, output_size=output_size), axis=0
    )


def semantic_crop_origins(
    scaled_size: tuple[int, int], crop_size: tuple[int, int]
) -> tuple[tuple[int, int], ...]:
    """Row-major origins of the fewest evenly spaced crops covering the image.

    Along each axis the first crop starts at zero and the last ends at the image
    edge. With the shorter side scaled to the crop size, these are the EoMT
    reference's sliding windows, except that integer spacing keeps the last crop
    at the edge where the reference's floating-point spacing can stop short.
    """
    if min(crop_size) <= 0:
        raise ValueError("Semantic crop sizes must be positive.")
    if scaled_size[0] < crop_size[0] or scaled_size[1] < crop_size[1]:
        raise ValueError("The scaled image is smaller than one semantic crop.")

    def starts(size: int, length: int) -> list[int]:
        count = (size + length - 1) // length
        if count == 1:
            return [0]
        return [i * (size - length) // (count - 1) for i in range(count)]

    return tuple(
        (top, left)
        for top in starts(scaled_size[0], crop_size[0])
        for left in starts(scaled_size[1], crop_size[1])
    )


def merge_semantic_crops(
    crop_scores: jax.Array,
    origins: Sequence[tuple[int, int]],
    scaled_size: tuple[int, int],
    output_size: tuple[int, int],
) -> jax.Array:
    """Average overlapping crop scores, then restore original image size.

    The crops must cover the scaled image.
    """
    if crop_scores.ndim != 4 or crop_scores.shape[0] != len(origins):
        raise ValueError("Crop scores must match the supplied origins.")
    _, classes, crop_h, crop_w = crop_scores.shape
    scaled_h, scaled_w = scaled_size
    if min(scaled_h, scaled_w, *output_size) <= 0:
        raise ValueError("Semantic image sizes must be positive.")
    sums = jnp.zeros((classes, scaled_h, scaled_w), crop_scores.dtype)
    counts = jnp.zeros((1, scaled_h, scaled_w), crop_scores.dtype)
    # Origins are static, so coverage is checked before tracing. An uncovered
    # pixel's NaN would spread to every output pixel in the final resize.
    covered = np.zeros((scaled_h, scaled_w), dtype=np.bool_)
    for crop, (top, left) in zip(crop_scores, origins, strict=True):
        if top < 0 or left < 0 or top + crop_h > scaled_h or left + crop_w > scaled_w:
            raise ValueError("A semantic crop exceeds the scaled image.")
        sums = sums.at[:, top : top + crop_h, left : left + crop_w].add(crop)
        counts = counts.at[:, top : top + crop_h, left : left + crop_w].add(1)
        covered[top : top + crop_h, left : left + crop_w] = True
    if not covered.all():
        raise ValueError("Semantic crops must cover the scaled image.")
    merged = sums / counts
    return jax.image.resize(merged, (classes, *output_size), "linear", antialias=False)


def restore_panoptic_mask_logits(
    mask_logits: jax.Array,
    *,
    padded_size: tuple[int, int],
    resized_size: tuple[int, int],
    output_size: tuple[int, int],
) -> jax.Array:
    """Upsample, remove right/bottom padding, then restore original size."""
    if (
        any(value <= 0 for value in (*padded_size, *resized_size, *output_size))
        or resized_size[0] > padded_size[0]
        or resized_size[1] > padded_size[1]
    ):
        raise ValueError("Invalid panoptic resize and padding geometry.")
    padded = resize_mask_logits(mask_logits, padded_size)
    crop = padded[:, : resized_size[0], : resized_size[1]]
    return resize_mask_logits(crop, output_size)


def panoptic_predictions(
    mask_logits: jax.Array,
    class_logits: jax.Array,
    *,
    stuff_classes: Sequence[int],
    mask_threshold: float = 0.8,
    overlap_threshold: float = 0.8,
) -> PanopticPrediction:
    """Assign per-query masks to thing instances and merged stuff regions."""
    _validate_logits(mask_logits, class_logits)
    num_classes = class_logits.shape[-1] - 1
    if len(set(stuff_classes)) != len(stuff_classes) or any(
        not 0 <= cls < num_classes for cls in stuff_classes
    ):
        raise ValueError("Stuff classes must be unique valid class indices.")
    if not 0 <= mask_threshold <= 1 or not 0 <= overlap_threshold <= 1:
        raise ValueError("Panoptic thresholds must lie in [0, 1].")

    probabilities = softmax(class_logits.astype(jnp.float32), axis=-1)
    scores = jnp.max(probabilities, axis=-1)
    classes = jnp.argmax(probabilities, axis=-1).astype(jnp.int32)
    kept = (classes != num_classes) & (scores > mask_threshold)
    masks = jax.nn.sigmoid(mask_logits.astype(jnp.float32))
    weighted = jnp.where(kept[:, None, None], scores[:, None, None] * masks, -jnp.inf)
    winners = jnp.argmax(weighted, axis=0)
    height, width = mask_logits.shape[-2:]
    class_map = jnp.full((height, width), num_classes, dtype=jnp.int32)
    segment_map = jnp.full((height, width), -1, dtype=jnp.int32)
    stuff_ids = jnp.full((num_classes,), -1, dtype=jnp.int32)
    is_stuff = jnp.zeros((num_classes,), dtype=jnp.bool_)
    if stuff_classes:
        is_stuff = is_stuff.at[jnp.asarray(stuff_classes)].set(True)

    def assign(query: int, carry):
        class_map, segment_map, stuff_ids, next_id = carry
        original = masks[query] >= 0.5
        selected = winners == query
        area_original = jnp.sum(original)
        area_selected = jnp.sum(selected)
        final_mask = original & selected
        area_final = jnp.sum(final_mask)
        valid = (
            kept[query]
            & (area_original > 0)
            & (area_selected > 0)
            & (area_final > 0)
            & (area_selected / jnp.maximum(area_original, 1) >= overlap_threshold)
        )
        class_id = jnp.minimum(classes[query], num_classes - 1)
        existing = stuff_ids[class_id]
        reuse = is_stuff[class_id] & (existing >= 0)
        assigned_id = jnp.where(reuse, existing, next_id)
        draw = final_mask & valid
        class_map = jnp.where(draw, classes[query], class_map)
        segment_map = jnp.where(draw, assigned_id, segment_map)
        new_stuff = valid & is_stuff[class_id] & ~reuse
        stuff_ids = stuff_ids.at[class_id].set(
            jnp.where(new_stuff, next_id, stuff_ids[class_id])
        )
        next_id += jnp.asarray(valid & ~reuse, dtype=jnp.int32)
        return class_map, segment_map, stuff_ids, next_id

    class_map, segment_map, _, _ = lax.fori_loop(
        0,
        mask_logits.shape[0],
        assign,
        (class_map, segment_map, stuff_ids, jnp.asarray(0, dtype=jnp.int32)),
    )
    return PanopticPrediction(class_map, segment_map)


def _validate_logits(mask_logits: jax.Array, class_logits: jax.Array) -> None:
    if (
        mask_logits.ndim != 3
        or class_logits.ndim != 2
        or mask_logits.shape[0] != class_logits.shape[0]
        or mask_logits.shape[0] == 0
        or class_logits.shape[-1] < 2
    ):
        raise ValueError("Expected matching nonempty (Q,H,W) and (Q,K+1) logits.")


def _intersections(
    masks_a: Bool[Array, "a height width"], masks_b: Bool[Array, "b height width"]
) -> Float[Array, "a b"]:
    a = masks_a.reshape(masks_a.shape[0], -1).astype(jnp.float32)
    b = masks_b.reshape(masks_b.shape[0], -1).astype(jnp.float32)
    return a @ b.T


def _areas(masks: Bool[Array, "n height width"]) -> Float[Array, " n"]:
    return masks.reshape(masks.shape[0], -1).astype(jnp.float32).sum(axis=-1)


def iom_matrix(
    masks_a: Bool[Array, "a height width"], masks_b: Bool[Array, "b height width"]
) -> Float[Array, "a b"]:
    """Intersection over the smaller mask's area, 0 when either mask is empty."""
    smaller = jnp.minimum(_areas(masks_a)[:, None], _areas(masks_b)[None, :])
    return jnp.where(
        smaller > 0, _intersections(masks_a, masks_b) / jnp.maximum(smaller, 1.0), 0.0
    )


def iou_matrix(
    masks_a: Bool[Array, "a height width"], masks_b: Bool[Array, "b height width"]
) -> Float[Array, "a b"]:
    """Intersection over union, 0 when both masks are empty."""
    intersection = _intersections(masks_a, masks_b)
    union = _areas(masks_a)[:, None] + _areas(masks_b)[None, :] - intersection
    return jnp.where(union > 0, intersection / jnp.maximum(union, 1.0), 0.0)


def non_greedy_iom_nms(
    masks: Bool[Array, "n height width"], threshold: float
) -> Bool[Array, " n"]:
    """Keep mask of masks already sorted by decreasing score.

    Overlap is the intersection over the smaller of the two masks, and a
    suppressed mask still suppresses later ones.
    """
    return ~jnp.any(jnp.triu(iom_matrix(masks, masks) > threshold, k=1), axis=0)


def greedy_iom_nms(
    masks: Bool[Array, "n height width"],
    scores: Float[Array, " n"],
    candidates: Bool[Array, " n"],
    threshold: float,
) -> Bool[Array, " n"]:
    """Keep mask of a greedy NMS by intersection over minimum.

    Unlike :func:`non_greedy_iom_nms`, only masks that are kept suppress later
    ones, and masks outside ``candidates`` take no part. Scores are ranked with
    a stable sort.
    """
    count = scores.shape[0]
    order = jnp.argsort(-scores.astype(jnp.float32), stable=True)
    overlaps = (iom_matrix(masks, masks) > threshold)[order][:, order]
    ranked_candidates = candidates[order]

    def visit(kept: jax.Array, rank: jax.Array) -> tuple[jax.Array, None]:
        clear = ~jnp.any(kept & overlaps[rank])
        return kept.at[rank].set(ranked_candidates[rank] & clear), None

    kept, _ = lax.scan(visit, jnp.zeros(count, bool), jnp.arange(count))
    return jnp.zeros(count, bool).at[order].set(kept)


def boxes_from_masks(
    masks: Bool[Array, "n height width"],
) -> Float[Array, "n 4"]:
    """``(x_min, y_min, x_max, y_max)`` of each mask's extent, zeros when empty."""
    height, width = masks.shape[-2:]
    columns = jnp.any(masks, axis=-2)
    rows = jnp.any(masks, axis=-1)
    x_min = jnp.argmax(columns, axis=-1)
    x_max = width - 1 - jnp.argmax(columns[..., ::-1], axis=-1)
    y_min = jnp.argmax(rows, axis=-1)
    y_max = height - 1 - jnp.argmax(rows[..., ::-1], axis=-1)
    boxes = jnp.stack((x_min, y_min, x_max, y_max), axis=-1).astype(jnp.float32)
    return jnp.where(jnp.any(columns, axis=-1)[..., None], boxes, 0.0)


def remove_overlaps(
    masks: Bool[Array, "n height width"],
) -> Bool[Array, "n height width"]:
    """Give each pixel to the first mask covering it.

    Masks must be sorted by decreasing priority.
    """
    winner = jnp.argmax(masks, axis=0)
    indices = jnp.arange(masks.shape[0])[:, None, None]
    return masks & (winner == indices)


__all__ = [
    "PanopticPrediction",
    "QueryMaskPrediction",
    "QuerySegmentationOutput",
    "boxes_from_masks",
    "greedy_iom_nms",
    "iom_matrix",
    "iou_matrix",
    "merge_semantic_crops",
    "non_greedy_iom_nms",
    "panoptic_predictions",
    "remove_overlaps",
    "resize_mask_logits",
    "restore_panoptic_mask_logits",
    "semantic_class_map",
    "semantic_crop_origins",
    "semantic_scores",
]
