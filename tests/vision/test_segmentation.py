"""Tests for meristax.vision.segmentation."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from meristax.vision import segmentation
from meristax.vision.segmentation import (
    boxes_from_masks,
    greedy_iom_nms,
    iom_matrix,
    iou_matrix,
    merge_semantic_crops,
    non_greedy_iom_nms,
    panoptic_predictions,
    remove_overlaps,
    resize_mask_logits,
    restore_panoptic_mask_logits,
    semantic_crop_origins,
    semantic_scores,
)


def _row_masks(*spans: tuple[int, int]) -> jnp.ndarray:
    masks = np.zeros((len(spans), 1, 8), dtype=bool)
    for index, (start, stop) in enumerate(spans):
        masks[index, 0, start:stop] = True
    return jnp.asarray(masks)


def test_non_greedy_nms_lets_suppressed_masks_suppress_later_ones():
    masks = _row_masks((0, 4), (3, 7), (6, 8))
    keep = non_greedy_iom_nms(masks, 0.1)
    assert keep.tolist() == [True, False, False]


def test_greedy_nms_only_lets_kept_masks_suppress():
    masks = _row_masks((0, 4), (3, 7), (6, 8))
    scores = jnp.asarray([0.9, 0.8, 0.7])
    everything = jnp.ones(3, bool)
    assert greedy_iom_nms(masks, scores, everything, 0.1).tolist() == [
        True,
        False,
        True,
    ]
    skip_first = jnp.asarray([False, True, True])
    assert greedy_iom_nms(masks, scores, skip_first, 0.1).tolist() == [
        False,
        True,
        False,
    ]


def test_greedy_nms_breaks_score_ties_by_index():
    masks = _row_masks((0, 4), (0, 4))
    keep = greedy_iom_nms(masks, jnp.asarray([0.5, 0.5]), jnp.ones(2, bool), 0.1)
    assert keep.tolist() == [True, False]


def test_overlap_matrices_divide_by_the_smaller_mask_and_the_union():
    a = _row_masks((0, 4))
    b = _row_masks((2, 4), (6, 8))
    np.testing.assert_allclose(iom_matrix(a, b), [[1.0, 0.0]])
    np.testing.assert_allclose(iou_matrix(a, b), [[0.5, 0.0]])


def test_overlap_matrices_are_zero_for_empty_masks():
    empty = _row_masks((0, 0))
    full = _row_masks((0, 8))
    assert iom_matrix(empty, full).item() == 0.0
    assert iou_matrix(empty, empty).item() == 0.0


def test_boxes_from_masks_gives_the_extent_and_zeros_when_empty():
    masks = np.zeros((2, 4, 6), dtype=bool)
    masks[0, 1:3, 2:5] = True
    np.testing.assert_array_equal(
        boxes_from_masks(jnp.asarray(masks)), [[2, 1, 4, 2], [0, 0, 0, 0]]
    )


def test_remove_overlaps_gives_each_pixel_to_the_first_mask():
    masks = _row_masks((0, 4), (2, 6))
    resolved = remove_overlaps(masks)
    np.testing.assert_array_equal(resolved, _row_masks((0, 4), (4, 6)))


def test_semantic_reduction_and_resize_order():
    classes = jnp.array([[2.0, 0.0, -1.0], [0.0, 2.0, -1.0]])
    masks = jnp.array([[[2.0, 0.0]], [[-2.0, 4.0]]])
    actual = semantic_scores(masks, classes, output_size=(1, 3))
    expected = jnp.einsum(
        "qc,qhw->chw",
        jax.nn.softmax(classes, axis=-1)[:, :-1],
        jax.nn.sigmoid(resize_mask_logits(masks, (1, 3))),
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
    wrong_order = jax.image.resize(
        jax.nn.sigmoid(masks), (2, 1, 3), "linear", antialias=False
    )
    assert not np.allclose(
        wrong_order, jax.nn.sigmoid(resize_mask_logits(masks, (1, 3)))
    )


def test_panoptic_stuff_merge_thing_instances_and_void():
    masks = jnp.full((3, 2, 2), -10.0)
    masks = masks.at[0, 0, 0].set(10).at[1, 0, 1].set(10).at[2, 1, 0].set(10)
    classes = jnp.array([[10.0, 0.0, -10.0], [10.0, 0.0, -10.0], [0.0, 10.0, -10.0]])
    output = panoptic_predictions(masks, classes, stuff_classes=(0,))
    np.testing.assert_array_equal(output.class_ids, [[0, 0], [1, 2]])
    np.testing.assert_array_equal(output.segment_ids, [[0, 0], [1, -1]])
    compiled = jax.jit(lambda m, c: panoptic_predictions(m, c, stuff_classes=(0,)))(
        masks, classes
    )
    np.testing.assert_array_equal(compiled.segment_ids, output.segment_ids)


def test_panoptic_rejects_no_object_and_overlap():
    masks = jnp.array([[[10.0, 10.0]], [[10.0, -10.0]]])
    classes = jnp.array([[10.0, -10.0], [-10.0, 10.0]])
    output = panoptic_predictions(masks, classes, stuff_classes=())
    np.testing.assert_array_equal(output.class_ids, [[0, 0]])
    no_object = panoptic_predictions(
        masks, jnp.array([[-10.0, 10.0], [-10.0, 10.0]]), stuff_classes=()
    )
    np.testing.assert_array_equal(no_object.segment_ids, [[-1, -1]])

    # Query one wins a single pixel of its larger original region and is
    # rejected even though its class score exceeds the score threshold.
    overlap_masks = jnp.array([[[10.0, 10.0, -10.0]], [[2.0, 2.0, 10.0]]])
    overlap_classes = jnp.array([[10.0, -10.0, -10.0], [0.0, 2.0, -10.0]])
    rejected = panoptic_predictions(
        overlap_masks,
        overlap_classes,
        stuff_classes=(),
        mask_threshold=0.5,
    )
    np.testing.assert_array_equal(rejected.segment_ids, [[0, 0, -1]])


def test_semantic_crop_and_panoptic_geometry():
    crops = jnp.array([[[[1.0, 3.0]]], [[[5.0, 7.0]]]])
    merged = merge_semantic_crops(crops, ((0, 0), (0, 1)), (1, 3), (1, 3))
    np.testing.assert_allclose(merged, [[[1.0, 4.0, 7.0]]])
    with pytest.raises(ValueError, match="cover"):
        merge_semantic_crops(crops[:1], ((0, 0),), (1, 3), (1, 3))
    mask = jnp.arange(4.0).reshape(1, 2, 2)
    restored = restore_panoptic_mask_logits(
        mask, padded_size=(4, 4), resized_size=(2, 4), output_size=(4, 8)
    )
    assert restored.shape == (1, 4, 8)


def test_semantic_crop_origins_cover_evenly():
    def starts(side, crop):
        return [left for _, left in semantic_crop_origins((crop, side), (crop, crop))]

    assert starts(512, 512) == [0]
    assert starts(513, 512) == [0, 1]
    assert starts(1024, 512) == [0, 512]
    assert starts(1820, 512) == [0, 436, 872, 1308]
    # EoMT's floating-point spacing ends the last crop of this side one pixel short.
    assert starts(1347, 448) == [0, 299, 599, 899]
    origins = semantic_crop_origins((5, 7), (3, 4))
    assert origins == ((0, 0), (0, 3), (2, 0), (2, 3))
    merged = merge_semantic_crops(jnp.ones((4, 1, 3, 4)), origins, (5, 7), (5, 7))
    np.testing.assert_array_equal(merged, np.ones((1, 5, 7)))
    with pytest.raises(ValueError, match="smaller"):
        semantic_crop_origins((2, 7), (3, 4))


@pytest.mark.parametrize(
    ("probability", "query_patches"),
    [
        (1.0, [[True, False], [False, True]]),
        # The first query draws 0.25 and keeps its mask; the second draws 0.75
        # and, like the reference's dropped queries, attends to every patch.
        (0.5, [[True, False], [True, True]]),
    ],
    ids=("kept", "annealed"),
)
def test_query_attention_mask_restricts_queries_to_the_patch_span(
    monkeypatch, probability, query_patches
):
    monkeypatch.setattr(
        segmentation,
        "jr",
        SimpleNamespace(uniform=lambda key, shape: jnp.array([0.25, 0.75])),
    )
    logits = jnp.array([[[2.0, -2.0]], [[-2.0, 2.0]]])

    mask = segmentation._query_attention_mask(
        logits,
        (1, 2),
        jnp.asarray(probability),
        jax.random.PRNGKey(0),
        num_prefix_tokens=1,
        num_suffix_tokens=2,
    )

    # Order: 2 queries, 1 prefix token, 2 patches, 2 suffix registers. Only the
    # query-to-patch block is masked (tue-mps/eomt models/eomt.py:135-141 at
    # 7bd19dd); prefix and suffix tokens stay visible to every query.
    expected = np.ones((7, 7), dtype=bool)
    expected[:2, 3:5] = query_patches
    np.testing.assert_array_equal(mask, expected)
