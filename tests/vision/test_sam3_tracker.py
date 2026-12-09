"""SAM 3.1 tracker modules, tracking steps and association on a tiny random-weight model.

The steps run compiled through ``_step``, which compiles once per bucket count; a
first eager pass would compile every operation of the tracker separately.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from cases.sam3_cases import (
    DIM,
    GRID,
    IMAGE,
    MASK_SIZE,
    MEMORY,
    SOURCE_SIZE,
    add_slots,
    commit_plan,
    detector_output,
    interactive_prompt,
    tiny_sam3,
    to_bfloat16,
    track_step,
)
from meristax.core.layers.attention import with_attention_implementation
from meristax.vision.layers.posemb import VisionRoPE
from meristax.vision.models.sam3 import (
    Sam3,
    TrackOutput,
    pad_tracker_buckets,
)
from meristax.vision.models.sam3 import tracker as tracker_module
from meristax.vision.models.sam3.tracker import (
    SLOT_ACTIVE,
    SLOT_EMPTY,
    SLOT_REMOVED,
    _memory_key_rotary,
    _non_overlapping_per_state,
    _selected_memory_frames,
    _suppress_area_shrinkage,
    associate,
)
from support import bf16_logits

GPU = pytest.mark.skipif(
    jax.default_backend() != "gpu", reason="cuDNN attention requires a CUDA GPU"
)

# Compiled and eager float32 runs differ by rounding, amplified on GPU; see
# test_outputs_match_between_eager_jit_and_vmap in test_sam3.py.
_TOLERANCE = 1e-2 if jax.default_backend() == "gpu" else 1e-5

_step = eqx.filter_jit(track_step)
_commit = eqx.filter_jit(Sam3.commit)


@pytest.fixture(scope="module")
def model() -> Sam3:
    return tiny_sam3()


@pytest.fixture(scope="module")
def empty_state():
    """Build cleared states from the tracker's layout, without building its weights."""
    return eqx.filter_eval_shape(tiny_sam3).tracker.empty_state


@pytest.fixture(scope="module")
def frame_features(model):
    return eqx.filter_jit(Sam3.encode_image)(model, IMAGE)


@pytest.fixture(scope="module")
def one_object(model, frame_features):
    """One bucket with an object added in slot 0 on frame 0."""
    state = model.tracker.empty_state(1)
    state, _ = _step(
        model,
        state,
        frame_features,
        jnp.asarray(0, jnp.int32),
        add_slots(state, 0, (0, 0)),
    )
    return state


def _frame_one(model, state, frame_features, **fields):
    """Propagate into frame 1 and commit it, changing no object unless ``fields`` do."""
    return _step(
        model,
        state,
        frame_features,
        jnp.asarray(1, jnp.int32),
        commit_plan(state, 1, **fields),
    )


def test_memory_key_rotary_repeats_per_frame_and_skips_pointers():
    rope = VisionRoPE(
        "mode", dim=16, num_heads=2, freqs_for="lang", theta=10000, pt_seq_len=2
    )
    table = rope.width_first_factors(2)
    rotary = _memory_key_rotary(table, 10, jnp.asarray(8), 2)
    assert jnp.array_equal(rotary.sin[:4], table.sin)
    assert jnp.array_equal(rotary.sin[4:8], table.sin)
    assert jnp.array_equal(rotary.sin[8:], jnp.zeros((2, 8)))
    assert jnp.array_equal(rotary.cos[8:], jnp.ones((2, 8)))


def test_memory_attention_ignores_keys_past_the_length(model):
    attention = model.tracker.memory_attention
    x = jr.normal(jr.PRNGKey(7), (GRID * GRID, DIM))
    lengths = jnp.asarray(GRID * GRID + 1)
    position = jnp.zeros_like(x)
    image = jnp.zeros_like(MEMORY)
    base = attention(
        x,
        position,
        image,
        MEMORY,
        MEMORY,
        num_spatial_keys=jnp.asarray(GRID * GRID),
        key_lengths=lengths,
    )
    changed_memory = MEMORY.copy()
    changed_memory[GRID * GRID + 1 :] = 100.0
    other = attention(
        x,
        position,
        image,
        changed_memory,
        changed_memory,
        num_spatial_keys=jnp.asarray(GRID * GRID),
        key_lengths=lengths,
    )
    assert jnp.array_equal(base, other)


def test_memory_attention_chunking_matches_one_block(model, monkeypatch):
    attention = model.tracker.memory_attention
    x = jr.normal(jr.PRNGKey(7), (GRID * GRID, DIM))
    kwargs = {
        "num_spatial_keys": jnp.asarray(GRID * GRID),
        "key_lengths": jnp.asarray(GRID * GRID + 2),
    }
    arguments = (x, jnp.zeros_like(x), jnp.zeros_like(MEMORY), MEMORY, MEMORY)
    whole = attention(*arguments, **kwargs)
    monkeypatch.setattr(tracker_module, "_ATTENTION_CHUNK_QUERIES", 3)
    chunked = attention(*arguments, **kwargs)
    assert jnp.allclose(whole, chunked, rtol=1e-6, atol=1e-6)


def _decode_slots(tracker, valid):
    low = jr.normal(jr.PRNGKey(8), (DIM, GRID, GRID))
    high = jr.normal(jr.PRNGKey(9), (DIM, MASK_SIZE, MASK_SIZE))
    middle = jr.normal(jr.PRNGKey(10), (DIM, 2 * GRID, 2 * GRID))
    return tracker.mask_decoder(
        low,
        tracker.image_position(low.dtype),
        tracker.mask_decoder.upsampler.project((high, middle)),
        jnp.asarray(valid),
    )


def test_slot_without_an_object_gets_the_no_object_logit(model):
    output = _decode_slots(model.tracker, [True, False])
    absent = output.object_score_logits <= 0
    assert jnp.all(output.mask_logits[absent] == -1024.0)
    assert jnp.all(output.mask_logits[~absent] != -1024.0)


def test_slot_validity_changes_the_decoded_slot(model):
    a = _decode_slots(model.tracker, [True, False])
    b = _decode_slots(model.tracker, [False, True])
    assert not jnp.array_equal(a.mask_tokens[0], b.mask_tokens[0])


def test_ring_buffers_hold_the_latest_frames(model, frame_features, one_object):
    state = one_object
    assert state.recent_is_cond[0, 0]
    for frame in range(1, 18):
        state, _ = _step(
            model,
            state,
            frame_features,
            jnp.asarray(frame, jnp.int32),
            commit_plan(state, frame),
        )
        recent = set(state.recent_frame[0].tolist()) - {-1}
        pointers = set(state.pointer_frame[0].tolist()) - {-1}
        assert recent == set(range(max(0, frame - 5), frame + 1))
        assert pointers == set(range(max(0, frame - 14), frame + 1))
        assert state.recent_frame[0, frame % 6] == frame
        assert state.pointer_frame[0, frame % 15] == frame
        assert not state.recent_is_cond[0, frame % 6]
    assert state.cond_frame[0].tolist() == [0, -1, -1, -1]


def test_conditioning_buffer_keeps_the_four_latest_frames(
    model, frame_features, one_object
):
    state = one_object
    for frame in range(1, 7):
        plan = commit_plan(state, frame, new_state=jnp.asarray([True]))
        state, _ = _step(
            model, state, frame_features, jnp.asarray(frame, jnp.int32), plan
        )
    assert set(state.cond_frame[0].tolist()) == {3, 4, 5, 6}
    assert state.recent_is_cond[0, 6 % 6]


def test_selected_frames_skip_conditioning_entries_read_from_their_buffer(
    empty_state,
):
    state = eqx.tree_at(
        lambda s: (
            s.cond_frame,
            s.recent_frame,
            s.recent_is_cond,
            s.pointer_frame,
        ),
        empty_state(1),
        (
            jnp.asarray([[5, 6, 7, 8]], jnp.int32),
            jnp.asarray([[6, 7, 8, 3, 4, -1]], jnp.int32),
            jnp.asarray([[True, True, True, True, False, False]]),
            jnp.asarray([[8, 7, 6, 3] + [-1] * 11], jnp.int32),
        ),
    )
    cond, recent, pointer = _selected_memory_frames(
        jax.tree.map(lambda leaf: leaf[0], state)
    )
    assert cond.tolist() == [True] * 4
    # Frame 3 was a conditioning frame that left the buffer, so it counts as recent.
    assert recent.tolist() == [False, False, False, True, True, False]
    assert pointer.tolist() == [False, False, False, True] + [False] * 11


def test_memory_keys_count_only_selected_frames(model, one_object):
    bucket = jax.tree.map(lambda leaf: leaf[0], model.tracker.empty_state(1))
    _, _, _, spatial, lengths = model.tracker._memory_bank(
        bucket, jnp.asarray(0, jnp.int32), 15
    )
    assert spatial == 0 and lengths == 0

    bucket = jax.tree.map(lambda leaf: leaf[0], one_object)
    image, memory, _, spatial, lengths = model.tracker._memory_bank(
        bucket, jnp.asarray(1, jnp.int32), 15
    )
    # Frame 0 is read once, as a conditioning frame, not again as a recent one.
    assert spatial == GRID * GRID
    assert lengths == GRID * GRID + model.tracker.mask_decoder.num_slots
    assert image.shape == memory.shape


def test_stored_features_are_the_spatial_keys(model, frame_features, one_object):
    state = one_object
    _, base = _frame_one(model, state, frame_features)
    selected = eqx.tree_at(
        lambda s: s.cond_features, state, state.cond_features.at[0, 0].add(1.0)
    )
    unselected = eqx.tree_at(
        lambda s: s.cond_features, state, state.cond_features.at[0, 1].add(1.0)
    )
    _, selected_tracks = _frame_one(model, selected, frame_features)
    _, unselected_tracks = _frame_one(model, unselected, frame_features)
    assert not jnp.array_equal(selected_tracks.mask_logits, base.mask_logits)
    assert jnp.array_equal(unselected_tracks.mask_logits, base.mask_logits)


def test_pointer_encoding_depends_on_the_known_clip_length(
    model, frame_features, one_object
):
    @eqx.filter_jit
    def clips(model, state, features, frame):
        return tuple(
            model.propagate(state, features, frame, num_frames=num_frames).mask_logits
            for num_frames in (None, 40, 3)
        )

    streaming, long_clip, short_clip = clips(
        model, one_object, frame_features, jnp.asarray(1, jnp.int32)
    )
    assert jnp.array_equal(streaming, long_clip)
    assert not jnp.array_equal(streaming, short_clip)


def test_slot_status_never_returns_from_removed(model, frame_features, one_object):
    state = one_object
    assert state.slot_status[0].tolist() == [SLOT_ACTIVE, SLOT_EMPTY]

    remove = jnp.zeros((1, 2), bool).at[0, 0].set(True)
    state, _ = _frame_one(model, state, frame_features, remove=remove)
    assert state.slot_status[0].tolist() == [SLOT_REMOVED, SLOT_EMPTY]
    assert not jnp.all(state.last_masks[0, 0] == -1024.0)

    state, _ = _step(
        model,
        state,
        frame_features,
        jnp.asarray(2, jnp.int32),
        add_slots(state, 2, (0, 0), (0, 1)),
    )
    assert state.slot_status[0].tolist() == [SLOT_REMOVED, SLOT_ACTIVE]


@pytest.fixture(scope="module")
def two_buckets(model, frame_features):
    """Two buckets, each with an object added in slot 0 on frame 0."""
    state = pad_tracker_buckets(model.tracker.empty_state(1), 2)
    state, _ = _step(
        model,
        state,
        frame_features,
        jnp.asarray(0, jnp.int32),
        add_slots(state, 0, (0, 0), (1, 0)),
    )
    return state


def test_released_bucket_is_cleared_and_reused(model, frame_features, two_buckets):
    release = jnp.asarray([False, True])
    remove = jnp.zeros((2, 2), bool).at[1, 0].set(True)
    state, _ = _frame_one(
        model, two_buckets, frame_features, release=release, remove=remove
    )
    cleared = jax.tree.map(lambda leaf: leaf[1], state)
    empty = jax.tree.map(lambda leaf: leaf[0], model.tracker.empty_state(1))
    # The removed object's mask stays until the driver has shown this frame.
    assert not jnp.all(cleared.last_masks == -1024.0)
    cleared = eqx.tree_at(
        lambda s: (s.last_masks, s.last_scores),
        cleared,
        (empty.last_masks, empty.last_scores),
    )
    for got, expected in zip(jax.tree.leaves(cleared), jax.tree.leaves(empty)):
        assert jnp.array_equal(got, expected)
    assert state.recent_frame[0].tolist() == [0, 1, -1, -1, -1, -1]

    state, _ = _step(
        model,
        state,
        frame_features,
        jnp.asarray(2, jnp.int32),
        add_slots(state, 2, (1, 1)),
    )
    assert state.bucket_valid.tolist() == [True, True]
    assert state.slot_status[1].tolist() == [SLOT_EMPTY, SLOT_ACTIVE]
    assert state.cond_frame[1].tolist() == [2, -1, -1, -1]
    assert state.recent_frame[1].tolist() == [-1, -1, 2, -1, -1, -1]


def test_reencoding_changes_only_the_flagged_buckets(
    model, frame_features, two_buckets
):
    plain, _ = _frame_one(model, two_buckets, frame_features)
    reencoded, _ = _frame_one(
        model, two_buckets, frame_features, reencode=jnp.asarray([False, True])
    )
    assert jnp.array_equal(reencoded.recent_memory[0], plain.recent_memory[0])
    assert not jnp.array_equal(reencoded.recent_memory[1], plain.recent_memory[1])


def test_padding_appends_cleared_buckets_and_rejects_other_sizes(empty_state):
    state = eqx.tree_at(
        lambda s: s.slot_status,
        empty_state(1),
        jnp.full((1, 2), SLOT_ACTIVE, jnp.int8),
    )
    padded = pad_tracker_buckets(state, 2)
    assert padded.slot_status.tolist() == [
        [SLOT_ACTIVE, SLOT_ACTIVE],
        [SLOT_EMPTY, SLOT_EMPTY],
    ]
    assert padded.cond_frame[1].tolist() == [-1] * 4
    for size in (1, 3):
        with pytest.raises(ValueError, match="power of two"):
            pad_tracker_buckets(state, size)


def test_scan_matches_the_step_by_step_loop(model, frame_features):
    state = model.tracker.empty_state(1)
    # Adding to a filled slot does nothing, so one plan works for every frame.
    plan = add_slots(state, 0, (0, 0))
    frames = jnp.arange(8, dtype=jnp.int32)

    def scanned(model, state, features, frames, plan):
        def body(state, frame):
            state, tracks = track_step(
                model,
                state,
                features,
                frame,
                eqx.tree_at(lambda p: p.frame_index, plan, frame),
            )
            return state, tracks.mask_logits

        return jax.lax.scan(body, state, frames)

    scanned_state, scanned_masks = eqx.filter_jit(scanned)(
        model, state, frame_features, frames, plan
    )

    loop_state = state
    loop_masks = []
    for frame in frames:
        frame_plan = eqx.tree_at(lambda p: p.frame_index, plan, frame)
        loop_state, tracks = _step(model, loop_state, frame_features, frame, frame_plan)
        loop_masks.append(tracks.mask_logits)

    assert jnp.allclose(
        scanned_masks, jnp.stack(loop_masks), rtol=_TOLERANCE, atol=_TOLERANCE
    )
    for got, expected in zip(
        jax.tree.leaves(scanned_state), jax.tree.leaves(loop_state)
    ):
        if jnp.issubdtype(got.dtype, jnp.inexact):
            assert jnp.allclose(got, expected, rtol=_TOLERANCE, atol=_TOLERANCE)
        else:
            assert jnp.array_equal(got, expected)


def test_tracking_gradients_are_finite_and_reach_the_tracker(model, frame_features):
    state = model.tracker.empty_state(1)

    def loss(model, state):
        plan = add_slots(state, 0, (0, 0))
        state, _ = track_step(model, state, frame_features, plan.frame_index, plan)
        tracks = model.propagate(state, frame_features, jnp.asarray(1, jnp.int32))
        return jnp.sum(tracks.mask_logits) + jnp.sum(tracks.pointers)

    gradients = eqx.filter_jit(eqx.filter_grad(loss))(model, state)
    leaves = jax.tree.leaves(eqx.filter(gradients, eqx.is_inexact_array))
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in leaves)
    assert jnp.any(gradients.tracker.memory_time_embed != 0)
    assert any(
        jnp.any(leaf != 0)
        for leaf in jax.tree.leaves(
            eqx.filter(gradients.tracker.pointer_proj, eqx.is_inexact_array)
        )
    )


def test_propagate_runs_under_vmap(model, frame_features):
    state = model.tracker.empty_state(1)
    batched = jax.tree.map(lambda leaf: jnp.stack((leaf, leaf)), frame_features)
    tracks = eqx.filter_eval_shape(
        eqx.filter_vmap(
            lambda features, frame: model.propagate(state, features, frame)
        ),
        batched,
        jnp.asarray([0, 1], jnp.int32),
    )
    assert tracks.mask_logits.shape == (2, 1, 2, MASK_SIZE, MASK_SIZE)
    assert tracks.pointers.shape == (2, 1, 2, DIM)


def test_tracking_stays_finite_and_keeps_its_dtypes_in_bfloat16(model):
    half = to_bfloat16(model)
    features = eqx.filter_jit(Sam3.encode_image)(half, to_bfloat16(IMAGE))
    state = half.tracker.empty_state(1)
    assert state.cond_memory.dtype == jnp.bfloat16
    state, _ = _step(
        half, state, features, jnp.asarray(0, jnp.int32), add_slots(state, 0, (0, 0))
    )
    assert state.recent_memory.dtype == jnp.bfloat16
    assert state.cond_pointers.dtype == jnp.bfloat16
    assert state.last_masks.dtype == jnp.float32
    _, tracks = _frame_one(half, state, features)
    assert tracks.mask_logits.dtype == jnp.float32
    assert tracks.pointers.dtype == jnp.bfloat16
    for leaf in (state.recent_memory, tracks.pointers):
        assert jnp.all(jnp.isfinite(leaf.astype(jnp.float32)))


def test_unoccupied_slots_produce_zero_pointers(model, frame_features, one_object):
    state = one_object
    _, tracks = _frame_one(model, state, frame_features)
    assert jnp.all(tracks.pointers[0, 1] == 0)
    assert jnp.any(tracks.pointers[0, 0] != 0)
    assert jnp.all(state.cond_pointers[0, 0, 1] == 0)
    assert jnp.all(state.last_masks[0, 1] == -1024.0)


def test_commit_reconditions_and_suppresses_the_output_masks(model, frame_features):
    state = model.tracker.empty_state(1)
    state, _ = _step(
        model,
        state,
        frame_features,
        jnp.asarray(0, jnp.int32),
        add_slots(state, 0, (0, 0), (0, 1)),
    )
    replacement = jr.normal(jr.PRNGKey(13), (1, 2, MASK_SIZE, MASK_SIZE))
    committed, tracks = _frame_one(
        model,
        state,
        frame_features,
        recondition=jnp.asarray([[True, False]]),
        recondition_masks=replacement,
        suppress=jnp.asarray([[False, True]]),
        conditioning=jnp.asarray([[True, False]]),
    )
    old = tracks.mask_logits[0, 0]
    assert jnp.array_equal(committed.last_masks[0, 0] > 0, replacement[0, 0] > 0)
    # Pixels where both agree keep the tracker's value.
    agree = (replacement[0, 0] > 0) == (old > 0)
    assert jnp.array_equal(committed.last_masks[0, 0][agree], old[agree])
    assert jnp.all(committed.last_masks[0, 1] == -10.0)
    assert committed.cond_frame[0].tolist() == [0, -1, -1, -1]
    assert jnp.abs(committed.last_scores[0, 0]) == 10.0


def test_a_frame_committed_twice_is_read_once(model, frame_features, one_object):
    state = one_object
    tracks = TrackOutput(
        mask_logits=state.last_masks,
        object_score_logits=state.last_scores,
        iou=jnp.zeros_like(state.last_scores),
        pointers=state.pointers[:, 0],
    )
    state = _commit(model, state, frame_features, tracks, commit_plan(state, 0))
    bucket = jax.tree.map(lambda leaf: leaf[0], state)
    _, _, _, spatial, _ = model.tracker._memory_bank(
        bucket, jnp.asarray(1, jnp.int32), 15
    )
    assert state.recent_is_cond[0, 0]
    assert spatial == GRID * GRID


def test_point_object_stores_its_own_score_and_pointer(model, frame_features):
    state = model.tracker.empty_state(1)
    prompt = interactive_prompt()
    _, pointer, score = model.tracker.decode_object(
        model.interactive, frame_features, prompt
    )
    committed = model.tracker.commit_point_object(
        model.interactive,
        state,
        frame_features,
        prompt,
        jnp.asarray(2, jnp.int32),
        SOURCE_SIZE,
    )
    assert committed.slot_status[0].tolist() == [SLOT_ACTIVE, SLOT_EMPTY]
    assert committed.cond_frame[0].tolist() == [2, -1, -1, -1]
    assert jnp.array_equal(committed.pointers[0, 2, 0], pointer)
    assert committed.last_scores[0, 0] == score.astype(jnp.float32)
    assert jnp.all(committed.pointers[0, 2, 1] == 0)


def _row_masks(*spans: tuple[int, int]) -> jax.Array:
    masks = np.zeros((len(spans), 1, 8), dtype=bool)
    for index, (start, stop) in enumerate(spans):
        masks[index, 0, start:stop] = True
    return jnp.asarray(masks)


def test_non_overlap_applies_within_each_state_only():
    logits = jnp.asarray([[[3.0, 3.0]], [[5.0, 2.0]], [[1.0, 9.0]]], jnp.float32)
    kept = _non_overlapping_per_state(logits, jnp.asarray([0, 0, 1]), 2)
    assert kept[0].tolist() == [[-10.0, 3.0]]
    assert kept[1].tolist() == [[5.0, -10.0]]
    assert kept[2].tolist() == [[1.0, 9.0]]


def test_area_shrinkage_clamps_masks_losing_most_of_their_area():
    ids = jnp.asarray([[1, 0]])
    present = jnp.ones((1, 2), bool)
    # The lower ID wins the tie, so the first mask keeps 1 of its 8 pixels.
    mostly_lost = jnp.where(_row_masks((0, 8), (0, 7)), 1.0, -1.0)[None]
    kept = _suppress_area_shrinkage(mostly_lost, present, ids)
    assert jnp.all(kept[0, 0] <= -1.0)
    assert jnp.array_equal(kept[0, 1], mostly_lost[0, 1])

    half_lost = jnp.where(_row_masks((0, 8), (0, 4)), 1.0, -1.0)[None]
    kept = _suppress_area_shrinkage(half_lost, present, ids)
    assert jnp.array_equal(kept, half_lost)

    single = _suppress_area_shrinkage(mostly_lost, jnp.asarray([[True, False]]), ids)
    assert jnp.array_equal(single, mostly_lost)


def test_area_shrinkage_clamps_empty_masks_when_others_exist():
    empty = jnp.where(_row_masks((0, 0), (0, 4)), 1.0, -5.0)[None]
    kept = _suppress_area_shrinkage(
        empty, jnp.ones((1, 2), bool), jnp.asarray([[0, 1]])
    )
    assert jnp.all(kept[0, 0] == -10.0)


def _associate(empty_state, *, logits, boxes, detection_masks, track_masks, active):
    status = jnp.where(jnp.asarray(active), SLOT_ACTIVE, SLOT_EMPTY)
    state = eqx.tree_at(
        lambda s: s.slot_status,
        empty_state(track_masks.shape[0]),
        status.astype(jnp.int8),
    )
    tracks = TrackOutput(
        mask_logits=jnp.where(track_masks, 1.0, -1.0),
        object_score_logits=jnp.full(track_masks.shape[:2], 3.0),
        iou=jnp.ones(track_masks.shape[:2]),
        pointers=jnp.zeros((*track_masks.shape[:2], DIM)),
    )
    detections = eqx.tree_at(
        lambda d: d.boxes,
        detector_output(jnp.where(detection_masks, 1.0, -1.0), jnp.asarray(logits)),
        jnp.asarray(boxes),
    )
    return associate(detections, tracks, state)


CENTERED = [0.5, 0.5, 0.1, 0.1]


def test_association_runs_the_boundary_filter_after_nms(empty_state):
    detection_masks = _row_masks((0, 4), (0, 4))
    out = _associate(
        empty_state,
        logits=[3.0, 2.0],
        boxes=[[0.01, 0.5, 0.1, 0.1], CENTERED],
        detection_masks=detection_masks,
        track_masks=_row_masks((0, 1), (0, 1))[None],
        active=[[True, True]],
    )
    # The first detection wins NMS, so the second is gone even though the first
    # is then dropped by the boundary filter.
    assert out.keep.tolist() == [False, False]


def test_new_detections_ignore_the_boundary_only_when_nothing_is_tracked(empty_state):
    detection_masks = _row_masks((0, 4), (8, 12))
    kwargs = {
        "logits": [3.0, 3.0],
        "boxes": [[0.01, 0.5, 0.1, 0.1], CENTERED],
        "detection_masks": detection_masks,
        "track_masks": _row_masks((4, 6), (6, 8))[None],
    }
    untracked = _associate(empty_state, active=[[False, False]], **kwargs)
    tracked = _associate(empty_state, active=[[True, False]], **kwargs)
    assert untracked.keep.tolist() == [False, True]
    assert untracked.new_detection.tolist() == [True, True]
    assert tracked.new_detection.tolist() == [False, True]


def test_detections_suppressed_by_nms_are_never_new(empty_state):
    out = _associate(
        empty_state,
        logits=[3.0, 2.0],
        boxes=[CENTERED, CENTERED],
        detection_masks=_row_masks((0, 4), (0, 4)),
        track_masks=_row_masks((4, 8), (6, 8))[None],
        active=[[False, False]],
    )
    assert out.new_detection.tolist() == [True, False]


def test_association_zeroes_ambiguous_rows_and_columns(empty_state):
    out = _associate(
        empty_state,
        logits=[3.0, 3.0],
        boxes=[CENTERED, CENTERED],
        detection_masks=_row_masks((0, 2), (4, 8)),
        track_masks=_row_masks((0, 2), (0, 1))[None],
        active=[[True, True]],
    )
    assert out.keep.tolist() == [True, True]
    assert out.iom.shape == (2, 2)
    assert out.iom[0].tolist() == [1.0, 1.0]
    assert out.high_iom[0].tolist() == [True, True]
    # The detection reaches two tracks at 0.5, so it matches neither.
    assert out.matches[0].tolist() == [False, False]
    assert out.unique_high_iom[0].tolist() == [False, False]
    assert out.new_detection.tolist() == [False, True]
    assert out.confident_track.tolist() == [True, True]
    assert jnp.allclose(out.track_iou[0, 1], 0.5)


def test_association_reports_tracks_after_reconditioning(empty_state):
    out = _associate(
        empty_state,
        logits=[3.0, 3.0],
        boxes=[CENTERED, CENTERED],
        detection_masks=_row_masks((0, 3), (5, 8)),
        track_masks=_row_masks((0, 2), (5, 8))[None],
        active=[[True, True]],
    )
    assert out.reconditioned_nonempty.tolist() == [True, True]
    assert out.unique_high_iom[0, 0]
    assert out.confident_detection.tolist() == [True, True]
    # The first track would become the three-row detection.
    assert jnp.allclose(out.reconditioned_iou[0, 0], 1.0)


def test_association_skips_inactive_slots(empty_state):
    out = _associate(
        empty_state,
        logits=[3.0, -5.0],
        boxes=[CENTERED, CENTERED],
        detection_masks=_row_masks((0, 4), (0, 1)),
        track_masks=_row_masks((0, 4), (0, 4))[None],
        active=[[False, True]],
    )
    assert out.iom[0].tolist() == [0.0, 1.0]
    assert out.iom[1].tolist() == [0.0, 0.0]
    assert jnp.all(out.track_iou[0] == 0)


@GPU
def test_cudnn_propagation_matches_xla_under_the_bucket_vmap():
    model = to_bfloat16(tiny_sam3(32))
    fused = with_attention_implementation(model, "cudnn")
    features = model.encode_image(to_bfloat16(IMAGE))
    state = pad_tracker_buckets(model.tracker.empty_state(1), 2)
    state, _ = track_step(
        model,
        state,
        features,
        jnp.asarray(0, jnp.int32),
        add_slots(state, 0, (0, 0), (1, 1)),
    )
    frame = jnp.asarray(1, jnp.int32)
    reference = eqx.filter_jit(model.propagate)(state, features, frame)
    outputs = eqx.filter_jit(fused.propagate)(state, features, frame)
    assert jnp.allclose(
        outputs.mask_logits, reference.mask_logits, rtol=0.05, atol=0.05
    )


def test_chunked_attention_takes_bfloat16_logits_in_float32():
    q = bf16_logits.TOKENS[None]
    v = jax.vmap(bf16_logits.value)(bf16_logits.TOKENS)[None]
    out = tracker_module._chunked_attention(q, q, v, jnp.asarray(2))

    assert out.dtype == jnp.bfloat16
    assert jnp.allclose(
        out[0, 0, 0].astype(jnp.float32), bf16_logits.FIRST_KEY_WEIGHT, atol=1e-2
    )
