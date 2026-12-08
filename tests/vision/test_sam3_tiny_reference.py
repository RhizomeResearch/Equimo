"""SAM 3.1 modules and tracker against the upstream implementation's tiny checkpoint.

``tests/data/sam3_tiny_reference.npz`` holds the upstream outputs of a tiny random
checkpoint with the configuration in ``sam3_tiny_reference.json``; see
``tests/data/README.md``. The converted model is built from an abstract template,
because every parameter comes from the checkpoint.
"""

import importlib.util
import json
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from einops import rearrange

from cases.sam3_cases import DIM, GRID, confirmed_transitions
from meristax.conversion.utils import stringify_name
from meristax.vision.layers.posemb import sine_position_encoding
from meristax.vision.models.sam3 import (
    CommitPlan,
    ConceptPrompt,
    DetectorOutput,
    ImageFeatures,
    InteractivePrompt,
    Sam3,
)
from meristax.vision.models.sam3.detector import joint_logit
from meristax.vision.models.sam3.interactive import _select_mask
from meristax.vision.models.sam3.tracker import (
    SLOT_ACTIVE,
    SLOT_REMOVED,
    associate_tracks,
)
from meristax.vision.models.sam3.video import Sam3VideoTracker
from meristax.vision.ops import resize_bilinear_antialias
from meristax.vision.segmentation import greedy_iom_nms, non_greedy_iom_nms

REFERENCE_DATA = Path(__file__).parents[1] / "data"
_PARITY = {"rtol": 1e-5, "atol": 1e-5}


@pytest.fixture(scope="module")
def tiny_reference():
    return np.load(REFERENCE_DATA / "sam3_tiny_reference.npz")


def _load_converter():
    spec = importlib.util.spec_from_file_location(
        "sam31_converter", Path(__file__).resolve().parents[2] / "models" / "sam31.py"
    )
    converter = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = converter
    spec.loader.exec_module(converter)
    return converter


def _checkpoint_state(tiny_reference) -> dict[str, np.ndarray]:
    return {
        name.removeprefix("state."): tiny_reference[name]
        for name in tiny_reference.files
        if name.startswith("state.")
    }


def _reference_config() -> dict:
    path = REFERENCE_DATA / "sam3_tiny_reference.json"
    return json.loads(path.read_text())["config"]


def _reference_template() -> Sam3:
    config = _reference_config()
    return Sam3(
        key=jr.PRNGKey(0),
        in_channels=3,
        img_size=config["img_size"],
        patch_size=config["patch_size"],
        embed_dim=config["embed_dim"],
        depth=config["depth"],
        num_heads=config["num_heads"],
        mlp_features=config["mlp_features"],
        window_size=config["window_size"],
        global_blocks=tuple(config["global_blocks"]),
        dim=config["dim"],
        head_num_heads=config["head_num_heads"],
        ffn_features=config["ffn_features"],
        geometry_depth=config["geometry_depth"],
        fusion_depth=config["fusion_depth"],
        decoder_depth=config["decoder_depth"],
        num_queries=config["num_queries"],
        two_way_depth=config["two_way_depth"],
        memory_depth=config["memory_depth"],
        memory_heads=config["memory_heads"],
        num_slots=config["num_slots"],
        memory_start_channels=config["memory_start_channels"],
        memory_fuser_depth=1,
    )


@pytest.fixture(scope="module")
def converter():
    return _load_converter()


@pytest.fixture(scope="module")
def reference_template() -> Sam3:
    return eqx.filter_eval_shape(_reference_template)


@pytest.fixture(scope="module")
def reference_model(converter, reference_template, tiny_reference) -> Sam3:
    model = converter.apply_state(
        reference_template, _checkpoint_state(tiny_reference), "multiplex"
    )
    unfilled = [
        stringify_name(path)
        for path, leaf in jax.tree_util.tree_flatten_with_path(model)[0]
        if isinstance(leaf, jax.ShapeDtypeStruct)
    ]
    assert unfilled == []
    return model


def _is_floating(leaf) -> bool:
    return isinstance(leaf, jax.ShapeDtypeStruct) and jnp.issubdtype(
        leaf.dtype, jnp.inexact
    )


def _assert_close(actual, expected) -> None:
    np.testing.assert_allclose(np.asarray(actual), expected, **_PARITY)


@pytest.mark.parametrize(
    "fixture_name",
    ["sam3_tiny_reference.npz", "sam3_tiny_occlusion_reference.npz"],
)
def test_tiny_reference_arrays_are_finite(fixture_name):
    # assert_allclose treats NaN as equal, so a NaN here would hide any mismatch.
    fixture = np.load(REFERENCE_DATA / fixture_name)
    non_finite = [
        name
        for name in fixture.files
        if fixture[name].dtype.kind == "f" and not np.isfinite(fixture[name]).all()
    ]
    assert non_finite == []


def test_tiny_reference_state_fills_every_parameter_or_is_listed(
    converter, reference_template, tiny_reference
):
    state = _checkpoint_state(tiny_reference)
    classification = converter.classify_keys(state)
    leaves = jax.tree_util.tree_flatten_with_path(
        eqx.filter(reference_template, _is_floating)
    )[0]
    template = {
        stringify_name(path): tuple(leaf.shape)
        for path, leaf in leaves
        if leaf is not None
    }
    missing = converter.check_destinations(
        classification,
        {name: tuple(value.shape) for name, value in state.items()},
        template,
        "multiplex",
    )
    assert missing == []


def test_trunk_matches_the_reference(reference_model, tiny_reference):
    output = reference_model.trunk(
        jnp.asarray(tiny_reference["inputs.trunk.args.0"][0])
    )
    _assert_close(output, tiny_reference["outputs.trunk.0"][0])


def test_neck_matches_the_reference(reference_model, tiny_reference):
    features = reference_model.neck(jnp.asarray(tiny_reference["outputs.trunk.0"][0]))
    levels = {"detector": 0, "interactive": 2, "propagation": 4}
    for name, index in levels.items():
        for level, value in enumerate(getattr(features, name)):
            _assert_close(value, tiny_reference[f"outputs.neck.{index}.{level}"][0])
            size = value.shape[-1]
            _assert_close(
                sine_position_encoding(size, size, value.shape[0] // 2),
                tiny_reference[f"outputs.neck.{index + 1}.{level}"][0],
            )


def test_geometry_encoder_matches_the_reference_without_exemplars(
    reference_model, tiny_reference
):
    tokens = tiny_reference["inputs.detector.geometry.kwargs.img_feats.0"][:, 0]
    position = tiny_reference["inputs.detector.geometry.kwargs.img_pos_embeds.0"][:, 0]
    prompt = ConceptPrompt.create(dim=DIM, max_text_tokens=1, max_boxes=1, max_points=1)
    output, valid = reference_model.detector.geometry(
        jnp.asarray(tokens), jnp.asarray(position), GRID, prompt
    )
    assert valid.tolist() == [False, False, True]
    _assert_close(output[-1:], tiny_reference["outputs.detector.geometry.0"][:, 0])


def test_fusion_encoder_matches_the_reference(reference_model, tiny_reference):
    fusion = "inputs.detector.head.fusion.kwargs"
    memory = reference_model.detector.head.fusion(
        rearrange(
            jnp.asarray(tiny_reference[f"{fusion}.src.0"][0]), "c h w -> (h w) c"
        ),
        rearrange(
            jnp.asarray(tiny_reference[f"{fusion}.src_pos.0"][0]), "c h w -> (h w) c"
        ),
        jnp.asarray(tiny_reference[f"{fusion}.prompt"][:, 0]),
        ~jnp.asarray(tiny_reference[f"{fusion}.prompt_key_padding_mask"][0]),
    )
    _assert_close(memory, tiny_reference["outputs.detector.head.fusion.memory"][:, 0])


def test_decoder_matches_the_reference(reference_model, tiny_reference):
    inputs = "inputs.detector.head.decoder.kwargs"
    decoder = reference_model.detector.head.decoder
    _assert_close(decoder.queries, tiny_reference[f"{inputs}.tgt"][:, 0])
    tokens, boxes, presence = decoder(
        jnp.asarray(tiny_reference[f"{inputs}.memory"][:, 0]),
        jnp.asarray(tiny_reference[f"{inputs}.pos"][:, 0]),
        jnp.asarray(tiny_reference[f"{inputs}.memory_text"][:, 0]),
        ~jnp.asarray(tiny_reference[f"{inputs}.text_attention_mask"][0]),
        GRID,
    )
    _assert_close(tokens, tiny_reference["outputs.detector.head.decoder.0"][:, :, 0])
    reference_boxes = tiny_reference["outputs.detector.head.decoder.1"]
    _assert_close(jax.nn.sigmoid(decoder.reference_boxes), reference_boxes[0, :, 0])
    _assert_close(boxes[0], reference_boxes[1, :, 0])
    _assert_close(presence, tiny_reference["outputs.detector.head.decoder.2"][:, 0, 0])


def test_scoring_matches_the_reference(reference_model, tiny_reference):
    inputs = "inputs.detector.head.scoring.args"
    logits = jax.vmap(reference_model.detector.head.scoring, in_axes=(0, None, None))(
        jnp.asarray(tiny_reference[f"{inputs}.0"][:, 0]),
        jnp.asarray(tiny_reference[f"{inputs}.1"][:, 0]),
        ~jnp.asarray(tiny_reference[f"{inputs}.2"][0]),
    )
    _assert_close(logits, tiny_reference["outputs.detector.head.scoring"][:, 0, :, 0])


def test_segmentation_matches_the_reference(reference_model, tiny_reference):
    inputs = "inputs.detector.head.segmentation.kwargs"
    head = reference_model.detector.head.segmentation
    pyramid = tuple(
        jnp.asarray(tiny_reference[f"{inputs}.backbone_feats.{level}"][0])
        for level in range(3)
    )
    memory = jnp.asarray(tiny_reference[f"{inputs}.encoder_hidden_states"][:, 0])
    prompt = jnp.asarray(tiny_reference[f"{inputs}.prompt"][:, 0])
    valid = ~jnp.asarray(tiny_reference[f"{inputs}.prompt_mask"][0])
    queries = jnp.asarray(tiny_reference[f"{inputs}.obj_queries"][-1, 0])

    masks = head(pyramid, memory, queries, prompt, valid)

    outputs = "outputs.detector.head.segmentation"
    _assert_close(masks, tiny_reference[f"{outputs}.pred_masks"][0])


def test_prompt_encoder_matches_the_reference_for_masks_and_boxes(
    reference_model, tiny_reference
):
    encoder = reference_model.interactive.prompt_encoder
    points = "inputs.interactive.prompt_encoder.kwargs.points"
    coordinates = tiny_reference[f"{points}.0"]
    labels = tiny_reference[f"{points}.1"]
    masks = tiny_reference["inputs.interactive.prompt_encoder.kwargs.masks"]
    for index in range(coordinates.shape[0]):
        prompt = InteractivePrompt.create(
            points=jnp.asarray(coordinates[index]),
            point_labels=jnp.asarray(labels[index]),
            mask_input=jnp.asarray(masks[index, 0]),
            mask_size=masks.shape[-1],
            max_points=1,
        )
        tokens, valid, dense = encoder(prompt)
        _assert_close(
            tokens[valid], tiny_reference["outputs.interactive.prompt_encoder.0"][index]
        )
        _assert_close(
            dense, tiny_reference["outputs.interactive.prompt_encoder.1"][index]
        )

    corners = tiny_reference["inputs.interactive.box_prompt.points"]
    prompt = InteractivePrompt.create(
        box=jnp.asarray(corners[0].ravel()),
        mask_size=masks.shape[-1],
        max_points=1,
    )
    tokens, valid, dense = encoder(prompt)
    _assert_close(
        tokens[valid], tiny_reference["outputs.interactive.box_prompt.sparse"][0]
    )
    _assert_close(dense, tiny_reference["outputs.interactive.box_prompt.dense"][0])


def test_interactive_decoder_matches_the_reference(reference_model, tiny_reference):
    inputs = "inputs.interactive.mask_decoder.kwargs"
    outputs = "outputs.interactive.mask_decoder"
    image_pe = tiny_reference[f"{inputs}.image_pe"][0]
    _assert_close(
        reference_model.interactive.prompt_encoder.dense_position_encoding(), image_pe
    )
    sparse = tiny_reference[f"{inputs}.sparse_prompt_embeddings"]
    dense = tiny_reference[f"{inputs}.dense_prompt_embeddings"]
    for index in range(sparse.shape[0]):
        masks, iou, object_score, tokens = reference_model.interactive.mask_decoder(
            jnp.asarray(tiny_reference[f"{inputs}.image_embeddings"][0]),
            jnp.asarray(image_pe),
            jnp.asarray(sparse[index]),
            jnp.ones(sparse.shape[1], bool),
            jnp.asarray(dense[index]),
            (
                jnp.asarray(tiny_reference[f"{inputs}.high_res_features.0"][0]),
                jnp.asarray(tiny_reference[f"{inputs}.high_res_features.1"][0]),
            ),
        )
        # The reference call asks for one mask, so stability picks which.
        selected = _select_mask(masks, iou, jnp.asarray(2), jnp.asarray(True))
        _assert_close(masks[selected], tiny_reference[f"{outputs}.0"][index, 0])
        _assert_close(iou[selected], tiny_reference[f"{outputs}.1"][index, 0])
        _assert_close(tokens[0], tiny_reference[f"{outputs}.2"][index, 0])
        _assert_close(object_score, tiny_reference[f"{outputs}.3"][index, 0])


def test_multiplex_decoder_matches_the_reference(reference_model, tiny_reference):
    inputs = "inputs.tracker.mask_decoder.kwargs"
    outputs = "outputs.tracker.mask_decoder"
    decoder = reference_model.tracker.mask_decoder
    extra = tiny_reference[f"{inputs}.extra_per_object_embeddings"][0]
    is_valid = np.isclose(extra, np.asarray(decoder.valid_embed), rtol=1e-6).all(-1)
    is_invalid = np.isclose(extra, np.asarray(decoder.invalid_embed), rtol=1e-6).all(-1)
    assert np.logical_xor(is_valid, is_invalid).all()
    image_pe = tiny_reference[f"{inputs}.image_pe"][0]
    _assert_close(reference_model.tracker.image_position(jnp.float32), image_pe)

    output = decoder(
        jnp.asarray(tiny_reference[f"{inputs}.image_embeddings"][0]),
        jnp.asarray(image_pe),
        (
            jnp.asarray(tiny_reference[f"{inputs}.high_res_features.0"][0]),
            jnp.asarray(tiny_reference[f"{inputs}.high_res_features.1"][0]),
        ),
        jnp.asarray(is_valid),
    )
    scores = tiny_reference[f"{outputs}.object_score_logits"][0, :, 0]
    expected_masks = np.where(
        scores[:, None, None, None] > 0, tiny_reference[f"{outputs}.masks"][0], -1024.0
    )
    _assert_close(output.mask_logits, expected_masks)
    _assert_close(output.iou, tiny_reference[f"{outputs}.iou_pred"][0])
    _assert_close(output.object_score_logits, scores)
    _assert_close(output.mask_tokens, tiny_reference[f"{outputs}.sam_tokens_out"][0])


def test_memory_encoder_matches_the_reference(reference_model, tiny_reference):
    output = reference_model.tracker.memory_encoder(
        jnp.asarray(tiny_reference["inputs.tracker.memory_encoder.args.0"][0]),
        jnp.asarray(tiny_reference["inputs.tracker.memory_encoder.args.1"][0]),
    )
    _assert_close(
        output, tiny_reference["outputs.tracker.memory_encoder.vision_features"][0]
    )


def test_memory_attention_matches_the_reference(reference_model, tiny_reference):
    inputs = "inputs.tracker.memory_attention.kwargs"
    memory = jnp.asarray(tiny_reference[f"{inputs}.memory"][:, 0])
    memory_pos = jnp.asarray(tiny_reference[f"{inputs}.memory_pos"][:, 0])
    memory_image = jnp.asarray(tiny_reference[f"{inputs}.memory_image"][:, 0])
    memory_image_pos = jnp.asarray(tiny_reference[f"{inputs}.memory_image_pos"][:, 0])
    spatial = memory_image.shape[0]
    pointers = memory.shape[0] - spatial
    output = reference_model.tracker.memory_attention(
        jnp.asarray(tiny_reference[f"{inputs}.image"][:, 0]),
        jnp.asarray(tiny_reference[f"{inputs}.src_pos"][:, 0]),
        jnp.concatenate((memory_image, jnp.zeros((pointers, DIM)))),
        memory,
        jnp.concatenate((memory_image_pos, memory_pos[spatial:])),
        num_spatial_keys=jnp.asarray(spatial),
        key_lengths=jnp.asarray(memory.shape[0]),
    )
    _assert_close(
        output, tiny_reference["outputs.tracker.memory_attention.memory"][:, 0]
    )


@pytest.mark.parametrize("case", ["full", "padded"])
def test_geometry_encoder_matches_the_reference_with_exemplars(
    reference_model, tiny_reference, case
):
    image = "inputs.detector.geometry.kwargs"
    prefix = f"inputs.detector.geometry_prompt.{case}"
    padding = tiny_reference[f"{prefix}.padding"][0]
    labels = tiny_reference[f"{prefix}.labels"][:, 0]
    prompt = ConceptPrompt(
        text_features=jnp.zeros((1, DIM)),
        text_padding_mask=jnp.ones(1, bool),
        boxes=jnp.asarray(tiny_reference[f"{prefix}.boxes"][:, 0]),
        box_labels=jnp.asarray(labels, jnp.int32),
        box_padding_mask=jnp.asarray(padding),
        points=jnp.asarray(tiny_reference[f"{prefix}.points"][:, 0]),
        point_labels=jnp.asarray(labels, jnp.int32),
        point_padding_mask=jnp.asarray(padding),
    )

    tokens, valid = reference_model.detector.geometry(
        jnp.asarray(tiny_reference[f"{image}.img_feats.0"][:, 0]),
        jnp.asarray(tiny_reference[f"{image}.img_pos_embeds.0"][:, 0]),
        GRID,
        prompt,
    )

    # The reference packs the tokens in use first; Meristax keeps padded slots.
    reference_tokens = tiny_reference[f"outputs.detector.geometry_prompt.{case}.0"][
        :, 0
    ]
    reference_padding = tiny_reference[f"outputs.detector.geometry_prompt.{case}.1"][0]
    assert jnp.sum(valid) == np.sum(~reference_padding)
    _assert_close(tokens[valid], reference_tokens[~reference_padding])


def test_joint_score_and_boxes_match_the_reference(reference_model, tiny_reference):
    head = reference_model.detector.head
    inputs = "inputs.detector.head.decoder.kwargs"
    tokens, boxes, presence = head.decoder(
        jnp.asarray(tiny_reference[f"{inputs}.memory"][:, 0]),
        jnp.asarray(tiny_reference[f"{inputs}.pos"][:, 0]),
        jnp.asarray(tiny_reference[f"{inputs}.memory_text"][:, 0]),
        ~jnp.asarray(tiny_reference[f"{inputs}.text_attention_mask"][0]),
        GRID,
    )
    logits = head.scoring(
        tokens[-1],
        jnp.asarray(tiny_reference["inputs.detector.head.scoring.args.1"][:, 0]),
        ~jnp.asarray(tiny_reference["inputs.detector.head.scoring.args.2"][0]),
    )

    joint = joint_logit(logits, presence[-1])

    _assert_close(joint, tiny_reference["outputs.detector.joint.pred_logits"][0, :, 0])
    _assert_close(boxes[-1], tiny_reference["outputs.detector.joint.pred_boxes"][0])
    _assert_close(
        presence[-1],
        tiny_reference["outputs.detector.joint.presence_logit_dec"].reshape(()),
    )


def test_mask_nms_keeps_what_the_reference_keeps(tiny_reference):
    probabilities = jnp.asarray(tiny_reference["inputs.nms.probabilities"])
    masks = jnp.asarray(tiny_reference["inputs.nms.masks"]) > 0
    candidates = probabilities > 0.4

    batched = greedy_iom_nms(masks, probabilities, candidates, 0.1)
    np.testing.assert_array_equal(batched, tiny_reference["outputs.nms.keep_batched"])

    order = jnp.argsort(-probabilities, stable=True)
    single = (
        jnp.zeros_like(candidates)
        .at[order]
        .set(candidates[order] & non_greedy_iom_nms(masks[order], 0.1))
    )
    np.testing.assert_array_equal(single, tiny_reference["outputs.nms.keep"])


def test_antialiased_resize_matches_torch(tiny_reference):
    names = sorted(
        name.removeprefix("inputs.antialias.")
        for name in tiny_reference.files
        if name.startswith("inputs.antialias.")
    )
    assert names
    for name in names:
        output = tiny_reference[f"outputs.antialias.{name}"]
        _assert_close(
            resize_bilinear_antialias(
                jnp.asarray(tiny_reference[f"inputs.antialias.{name}"]),
                output.shape[-2:],
            ),
            output,
        )


def _tiny_decisions() -> list[dict]:
    path = REFERENCE_DATA / "sam3_tiny_reference.json"
    return json.loads(path.read_text())["decisions"]


def _reference_frame(tiny_reference, frame: int) -> jax.Array:
    pixels = jnp.asarray(tiny_reference["inputs.frames"][frame], jnp.float32)
    return pixels / 127.5 - 1.0


def _pass_prefix(decisions: list[dict], frame: int) -> str:
    index = sum(record["frame"] == frame for record in decisions) - 1
    return f"frames.{frame:03d}.pass{index}"


def _slot_objects(details: dict) -> dict[int, tuple[int, int]]:
    """Map the objects of a recorded state to their bucket and slot."""
    slots = {}
    for bucket, entries in enumerate(details["assignments"]):
        for slot, entry in enumerate(entries):
            if entry >= 0:
                slots[details["obj_ids"][entry]] = (bucket, slot)
    return slots


def _recorded_detections(tiny_reference, prefix: str) -> DetectorOutput:
    scores = jnp.asarray(tiny_reference[f"{prefix}.det_scores"])
    logits = jnp.log(scores / (1.0 - scores))
    x_min, y_min, x_max, y_max = jnp.moveaxis(
        jnp.asarray(tiny_reference[f"{prefix}.det_boxes"]), -1, 0
    )
    return DetectorOutput(
        logits=logits,
        presence_logit=jnp.asarray(3.0),
        boxes=jnp.stack(
            ((x_min + x_max) / 2, (y_min + y_max) / 2, x_max - x_min, y_max - y_min),
            axis=-1,
        ),
        mask_logits=jnp.asarray(tiny_reference[f"{prefix}.det_masks"]),
        layer_boxes=jnp.zeros((1, logits.shape[0], 4)),
        layer_logits=logits[None],
    )


def _scripted_track_masks(tiny_reference, prefix: str, slots, track_ids, masks):
    """Replace the masks of the tracked objects with the fixture's script."""
    recorded = jnp.asarray(tiny_reference[f"{prefix}.track_masks"])
    for row, object_id in enumerate(track_ids):
        bucket, slot = slots[object_id]
        masks = masks.at[bucket, slot].set(recorded[row])
    return masks


def _assert_recorded_state(state, tiny_reference, prefix, frame, details) -> None:
    storage = details["storage"]
    buckets = tiny_reference[f"{prefix}.state0.maskmem_features"].shape[0]
    for name, stored in (
        ("maskmem_features", state.recent_memory[:buckets, frame % 6]),
        ("obj_ptr", state.pointers[:buckets, frame % 15]),
    ):
        _assert_close(stored, tiny_reference[f"{prefix}.state0.{name}"])
    if storage == "cond_frame_outputs":
        index = int(jnp.argmax(state.cond_frame[0] == frame))
        _assert_close(
            state.cond_memory[:buckets, index],
            tiny_reference[f"{prefix}.state0.maskmem_features"],
        )
        _assert_close(
            state.cond_pointers[:buckets, index],
            tiny_reference[f"{prefix}.state0.obj_ptr"],
        )
    else:
        assert not bool(jnp.any(state.cond_frame == frame))


def _injected_state(model, encoded, tiny_reference, decisions, frame, num_buckets):
    """Fill a tracker state with the reference's stored memory up to ``frame``."""
    state = model.tracker.empty_state(num_buckets)
    arrays = {
        name: np.asarray(getattr(state, name)).copy()
        for name in (
            "slot_status",
            "cond_memory",
            "cond_features",
            "cond_pointers",
            "cond_frame",
            "recent_memory",
            "recent_features",
            "recent_frame",
            "recent_is_cond",
            "pointers",
            "pointer_frame",
        )
    }
    for past in range(frame):
        prefix = _pass_prefix(decisions, past)
        record = [item for item in decisions if item["frame"] == past][-1]
        details = record["state_details"][0]
        memory = tiny_reference[f"{prefix}.state0.maskmem_features"]
        pointers = tiny_reference[f"{prefix}.state0.obj_ptr"]
        features = np.asarray(encoded(past).propagation[2])
        is_cond = details["storage"] == "cond_frame_outputs"
        for bucket in range(min(num_buckets, memory.shape[0])):
            if is_cond:
                arrays["cond_memory"][bucket, 0] = memory[bucket]
                arrays["cond_features"][bucket, 0] = features
                arrays["cond_pointers"][bucket, 0] = pointers[bucket]
                arrays["cond_frame"][bucket, 0] = past
            if frame - past <= 6:
                slot = past % 6
                arrays["recent_memory"][bucket, slot] = memory[bucket]
                arrays["recent_features"][bucket, slot] = features
                arrays["recent_frame"][bucket, slot] = past
                arrays["recent_is_cond"][bucket, slot] = is_cond
            if frame - past <= 15:
                slot = past % 15
                arrays["pointers"][bucket, slot] = pointers[bucket]
                arrays["pointer_frame"][bucket, slot] = past
    previous = [item for item in decisions if item["frame"] == frame - 1][-1]
    details = previous["state_details"][0]
    for bucket, entries in enumerate(details["assignments"][:num_buckets]):
        for slot, entry in enumerate(entries):
            if entry == -1:
                continue
            arrays["slot_status"][bucket, slot] = (
                SLOT_ACTIVE if entry >= 0 else SLOT_REMOVED
            )
    return eqx.tree_at(
        lambda s: (s.bucket_valid, *[getattr(s, name) for name in arrays]),
        state,
        (
            jnp.asarray([True] * num_buckets),
            *[jnp.asarray(value) for value in arrays.values()],
        ),
    )


_encode_image = eqx.filter_jit(Sam3.encode_image)
_propagate = eqx.filter_jit(Sam3.propagate)
_commit = eqx.filter_jit(Sam3.commit)


@pytest.fixture(scope="module")
def encoded(reference_model, tiny_reference):
    """Encode the frames of the reference clip, each once."""
    frames = {}

    def encode(index: int) -> ImageFeatures:
        if index not in frames:
            frames[index] = _encode_image(
                reference_model, _reference_frame(tiny_reference, index)
            )
        return frames[index]

    return encode


@pytest.mark.parametrize("frame, num_buckets", [(3, 2), (18, 1)])
def test_injected_memory_tracks_and_stores_like_the_reference(
    reference_model, tiny_reference, encoded, frame, num_buckets
):
    decisions = _tiny_decisions()
    config = _reference_config()
    state = _injected_state(
        reference_model, encoded, tiny_reference, decisions, frame, num_buckets
    )
    index = jnp.asarray(frame, jnp.int32)
    tracks = _propagate(
        reference_model, state, encoded(frame), index, num_frames=config["num_frames"]
    )

    previous = [item for item in decisions if item["frame"] == frame - 1][-1]
    slots = _slot_objects(previous["state_details"][0])
    record = next(item for item in decisions if item["frame"] == frame)
    prefix = f"frames.{frame:03d}.pass0"
    raw_masks = tiny_reference[f"{prefix}.raw_track_masks"]
    raw_scores = tiny_reference[f"{prefix}.raw_track_score_logits"]
    for row, object_id in enumerate(record["track_ids"]):
        bucket, slot = slots[object_id]
        _assert_close(tracks.mask_logits[bucket, slot], raw_masks[row])
        _assert_close(tracks.object_score_logits[bucket, slot], raw_scores[row])
    _assert_close(tracks.pointers, tiny_reference[f"{prefix}.state0.raw_obj_ptr"])

    scripted = eqx.tree_at(
        lambda t: t.mask_logits,
        tracks,
        _scripted_track_masks(
            tiny_reference, prefix, slots, record["track_ids"], tracks.mask_logits
        ),
    )
    object_ids = jnp.zeros_like(state.slot_status, dtype=jnp.int32)
    for object_id, (bucket, slot) in slots.items():
        object_ids = object_ids.at[bucket, slot].set(object_id)
    plan = eqx.tree_at(
        lambda p: p.object_ids,
        CommitPlan.empty(state, index, tuple(config["source_size"])),
        object_ids,
    )
    committed = _commit(reference_model, state, encoded(frame), scripted, plan)
    _assert_recorded_state(
        committed, tiny_reference, prefix, frame, record["state_details"][0]
    )


@pytest.mark.parametrize(
    "clip", ["sam3_tiny_reference", "sam3_tiny_occlusion_reference"]
)
def test_tracker_replays_the_reference_clip(reference_model, clip):
    config = _reference_config()
    tiny_reference = np.load(REFERENCE_DATA / f"{clip}.npz")
    decisions = json.loads((REFERENCE_DATA / f"{clip}.json").read_text())["decisions"]
    driver = Sam3VideoTracker(
        reference_model,
        num_frames=config["num_frames"],
        source_size=tuple(config["source_size"]),
        max_objects=config["max_objects"],
    )
    driver.set_prompt(
        ConceptPrompt.create(
            text_features=jnp.zeros((5, config["dim"])),
            dim=config["dim"],
            max_text_tokens=8,
            max_boxes=2,
            max_points=2,
        )
    )
    steps = driver._steps
    real_propagate = steps.propagate
    real_commit = steps.commit
    position = 0

    def record():
        return decisions[position]

    def prefix():
        current = record()
        index = sum(item["frame"] == current["frame"] for item in decisions[:position])
        return f"frames.{current['frame']:03d}.pass{index}"

    def current_slots():
        return {
            obj: (driver.policy.objects[obj].bucket, driver.policy.objects[obj].slot)
            for obj in record()["track_ids"]
        }

    def encode_and_detect(model, frame, prompt):
        name = f"frames.{driver._next_frame:03d}.pass0"
        return steps.encode_image(model, frame), _recorded_detections(
            tiny_reference, name
        )

    def propagate(model, state, features, index, num_frames):
        tracks = real_propagate(model, state, features, index, num_frames)
        slots = current_slots()
        raw_masks = tiny_reference[f"{prefix()}.raw_track_masks"]
        raw_scores = tiny_reference[f"{prefix()}.raw_track_score_logits"]
        for row, object_id in enumerate(record()["track_ids"]):
            bucket, slot = slots[object_id]
            _assert_close(tracks.mask_logits[bucket, slot], raw_masks[row])
            _assert_close(tracks.object_score_logits[bucket, slot], raw_scores[row])
        raw_pointers = tiny_reference[f"{prefix()}.state0.raw_obj_ptr"]
        _assert_close(tracks.pointers[: raw_pointers.shape[0]], raw_pointers)
        return tracks

    def script(tracks):
        if not record()["track_ids"]:
            return tracks
        return eqx.tree_at(
            lambda t: t.mask_logits,
            tracks,
            _scripted_track_masks(
                tiny_reference,
                prefix(),
                current_slots(),
                record()["track_ids"],
                tracks.mask_logits,
            ),
        )

    def associate(model, detections, tracks, state):
        keep = jnp.asarray(tiny_reference[f"{prefix()}.det_keep"])
        return (
            associate_tracks(detections, keep, keep, script(tracks), state),
            jax.nn.sigmoid(detections.logits),
        )

    def commit(model, state, features, tracks, plan):
        nonlocal position
        committed = real_commit(model, state, features, script(tracks), plan)
        current = record()
        details = current["state_details"][0]
        _assert_recorded_state(
            committed, tiny_reference, prefix(), current["frame"], details
        )
        policy_slots = {
            obj.object_id: (obj.bucket, obj.slot)
            for obj in driver.policy.live_objects()
        }
        assert policy_slots == _slot_objects(details)
        position += 1
        return committed

    steps.encode_and_detect = encode_and_detect
    steps.propagate = propagate
    steps.associate = associate
    steps.commit = commit

    predictions = []
    for frame in range(config["num_frames"]):
        predictions += driver.push_frame(_reference_frame(tiny_reference, frame))
    predictions += driver.finish()

    assert len(driver.decisions) == len(decisions)
    transitions = confirmed_transitions(decisions)
    for decision, expected, confirmed in zip(driver.decisions, decisions, transitions):
        assert decision.frame_index == expected["frame"]
        assert [[new.object_id, new.query] for new in decision.added] == expected[
            "added"
        ]
        assert list(decision.removed_unmatched) == expected["removed_unmatched"]
        assert list(decision.removed_duplicate) == expected["removed_duplicate"]
        assert [[item.object_id, item.query] for item in decision.reconditioned] == (
            expected["reconditioned_pairs"]
        )
        assert list(decision.suppressed) == expected["suppressed"]
        assert len(decision.dropped_queries) == expected["dropped"]
        assert list(decision.confirmed) == confirmed

    height, width = config["source_size"]
    assert [item.frame_index for item in predictions] == list(
        range(config["num_frames"])
    )
    for prediction in predictions:
        name = f"emitted.{prediction.frame_index:03d}"
        np.testing.assert_array_equal(
            prediction.object_ids, tiny_reference[f"{name}.object_ids"]
        )
        np.testing.assert_array_equal(prediction.masks, tiny_reference[f"{name}.masks"])
        _assert_close(prediction.scores, tiny_reference[f"{name}.scores"])
        boxes = np.asarray(prediction.boxes, np.float32)
        converted = np.stack(
            (
                boxes[:, 0] / width,
                boxes[:, 1] / height,
                (boxes[:, 2] - boxes[:, 0]) / width,
                (boxes[:, 3] - boxes[:, 1]) / height,
            ),
            axis=-1,
        )
        _assert_close(converted, tiny_reference[f"{name}.boxes"])


def test_point_track_matches_the_reference(reference_model, tiny_reference):
    config = _reference_config()
    frame = int(tiny_reference["inputs.points.frame"])
    size = config["img_size"]
    points = tiny_reference["inputs.points.coordinates"] * size
    driver = Sam3VideoTracker(
        reference_model,
        num_frames=config["num_frames"],
        source_size=tuple(config["source_size"]),
        max_objects=config["max_objects"],
    )
    track = driver.add_object(
        frame,
        _reference_frame(tiny_reference, frame),
        points,
        tiny_reference["inputs.points.labels"],
        object_id=int(tiny_reference["inputs.points.object_id"]),
    )

    def assert_frame(index: int) -> None:
        name = f"points.{index:03d}"
        state = track._state
        _assert_close(state.last_masks[0, :1], tiny_reference[f"{name}.pred_masks"][0])
        _assert_close(
            state.last_scores[0, 0],
            tiny_reference[f"{name}.object_score_logits"][0, 0],
        )
        _assert_close(
            state.pointers[0, index % 15], tiny_reference[f"{name}.obj_ptr"][0]
        )
        _assert_close(
            state.recent_memory[0, index % 6],
            tiny_reference[f"{name}.maskmem_features"][0],
        )
        is_cond = bool(tiny_reference[f"{name}.is_cond"])
        assert bool(state.recent_is_cond[0, index % 6]) == is_cond

    assert_frame(frame)
    for index in range(frame + 1, config["num_frames"]):
        track.push(_reference_frame(tiny_reference, index))
        assert_frame(index)
