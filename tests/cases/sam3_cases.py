"""The tiny random-weight SAM 3.1 configuration, inputs and plans shared by its tests.

The configuration matches the one ``tests/data/sam3_tiny_reference.json`` records, so
the same template also takes the tiny reference checkpoint. Inputs are NumPy arrays,
so importing this module runs no JAX computation during collection.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from meristax.vision.models.sam3 import (
    CommitPlan,
    ConceptPrompt,
    DetectorOutput,
    InteractivePrompt,
    Sam3,
    TrackerState,
    TrackOutput,
)

DIM = 16
GRID = 4
MASK_SIZE = 4 * GRID
NUM_QUERIES = 4
NUM_SLOTS = 2
SOURCE_SIZE = (40, 60)


def _normal(seed: int, shape: tuple[int, ...]) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)


IMAGE = _normal(1, (3, 56, 56))
OTHER_IMAGE = _normal(3, (3, 56, 56))
TEXT = _normal(2, (5, DIM))
# Memory attention keys: two frames of spatial keys and three pointers.
MEMORY = _normal(4, (2 * GRID * GRID + 3, DIM))


def tiny_sam3(dim: int = DIM) -> Sam3:
    return Sam3(
        key=jr.PRNGKey(0),
        in_channels=3,
        img_size=56,
        patch_size=14,
        embed_dim=dim,
        depth=2,
        num_heads=2,
        mlp_features=2 * dim,
        window_size=2,
        global_blocks=(1,),
        dim=dim,
        head_num_heads=2,
        ffn_features=2 * dim,
        geometry_depth=1,
        fusion_depth=1,
        decoder_depth=2,
        num_queries=NUM_QUERIES,
        two_way_depth=1,
        memory_depth=1,
        memory_heads=2,
        memory_start_channels=1,
        memory_fuser_depth=1,
        num_slots=NUM_SLOTS,
    )


def to_bfloat16(tree):
    return jax.tree.map(
        lambda leaf: leaf.astype(jnp.bfloat16) if eqx.is_inexact_array(leaf) else leaf,
        tree,
    )


def concept_prompt(*, dim: int = DIM, **kwargs) -> ConceptPrompt:
    return ConceptPrompt.create(
        **{"text_features": TEXT, **kwargs},
        dim=dim,
        max_text_tokens=8,
        max_boxes=2,
        max_points=2,
    )


def interactive_prompt(**kwargs) -> InteractivePrompt:
    if "points" not in kwargs:
        kwargs.update(points=jnp.asarray([[10.0, 20.0]]), point_labels=jnp.asarray([1]))
    return InteractivePrompt.create(**kwargs, mask_size=MASK_SIZE, max_points=2)


def detector_output(
    mask_logits: jax.Array, logits: jax.Array, presence: float = 3.0
) -> DetectorOutput:
    count = mask_logits.shape[0]
    return DetectorOutput(
        logits=logits,
        presence_logit=jnp.asarray(presence),
        boxes=jnp.zeros((count, 4)),
        mask_logits=mask_logits,
        layer_boxes=jnp.zeros((1, count, 4)),
        layer_logits=logits[None],
    )


def commit_plan(state: TrackerState, frame, **fields) -> CommitPlan:
    plan = CommitPlan.empty(state, jnp.asarray(frame, jnp.int32), SOURCE_SIZE)
    if not fields:
        return plan
    return eqx.tree_at(
        lambda p: tuple(getattr(p, name) for name in fields),
        plan,
        tuple(fields.values()),
    )


def new_mask() -> np.ndarray:
    return _normal(11, (MASK_SIZE, MASK_SIZE))


def add_slots(state: TrackerState, frame, *slots: tuple[int, int]) -> CommitPlan:
    """A plan that adds an object to each ``(bucket, slot)``."""
    add = jnp.zeros_like(state.slot_status, dtype=bool)
    new_masks = jnp.zeros_like(state.last_masks)
    for bucket, slot in slots:
        add = add.at[bucket, slot].set(True)
        new_masks = new_masks.at[bucket, slot].set(new_mask())
    received = jnp.any(add, axis=-1)
    return commit_plan(
        state,
        frame,
        add=add,
        new_masks=new_masks,
        conditioning=add,
        reencode=received,
        new_state=received & ~state.bucket_valid,
    )


def track_step(
    model: Sam3, state: TrackerState, features, frame, plan: CommitPlan
) -> tuple[TrackerState, TrackOutput]:
    """Propagate into ``frame`` and commit it with ``plan``."""
    tracks = model.propagate(state, features, frame)
    return model.commit(state, features, tracks, plan), tracks


def confirmed_transitions(decisions: list[dict]) -> list[list[int]]:
    """Return the objects newly confirmed on each pass of a recorded reference trace."""
    confirmed: set[int] = set()
    transitions = []
    for record in decisions:
        survivors = sorted(
            (set(record["track_ids"]) | {object_id for object_id, _ in record["added"]})
            - set(record["removed_unmatched"])
            - set(record["removed_duplicate"])
        )
        status = record["confirmation"]["status"]
        newly = [obj for obj, value in zip(survivors, status) if value == 2]
        transitions.append(sorted(set(newly) - confirmed))
        confirmed.update(newly)
    return transitions
