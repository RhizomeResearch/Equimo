"""SAM 3.1 endpoints, prompts, decoding and PEFT on a tiny random-weight model.

The tracker modules and steps are in ``test_sam3_tracker.py``, the video driver in
``test_sam3_video.py``, and parity with the upstream tiny checkpoint in
``test_sam3_tiny_reference.py``. Compilation dominates these tests, so the heavy ones
run compiled: a first eager pass compiles every operation of the model separately.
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
    TEXT,
    add_slots,
    concept_prompt,
    detector_output,
    interactive_prompt,
    tiny_sam3,
    to_bfloat16,
    track_step,
)
from meristax.core.layers.attention import with_attention_implementation
from meristax.core.parameters import trainable_mask
from meristax.finetune import (
    AdapterConfig,
    LoRAConfig,
    LoRALinear,
    OutputAdapterModule,
    TargetSpec,
    apply_adapters,
    apply_lora,
    is_linear,
)
from meristax.vision.models.sam3 import (
    ConceptPrompt,
    InteractivePrompt,
    Sam3,
    TrackerState,
    decode_concepts,
    encode_concept,
)
from meristax.vision.models.sam3.detector import joint_logit
from meristax.vision.models.sam3.encoder import ViTDetBlock
from meristax.vision.models.sam3.interactive import _select_mask

GPU = pytest.mark.skipif(
    jax.default_backend() != "gpu", reason="cuDNN attention requires a CUDA GPU"
)

KEY = jr.PRNGKey(0)
SLOT_MASKS = np.random.default_rng(5).standard_normal(
    (4, MASK_SIZE, MASK_SIZE), dtype=np.float32
)

_detect = eqx.filter_jit(Sam3.detect)
_predict_interactive = eqx.filter_jit(Sam3.predict_interactive)


@pytest.fixture(scope="module")
def model() -> Sam3:
    return tiny_sam3()


@pytest.fixture(scope="module")
def frame_features(model):
    return eqx.filter_jit(Sam3.encode_image)(model, IMAGE)


def _all_outputs(model: Sam3, image, text, slot_masks, memory) -> dict[str, jax.Array]:
    features = model.encode_image(image)
    dim = features.propagation[2].shape[0]
    detected = model.detect(features, concept_prompt(text_features=text, dim=dim))
    interactive = model.predict_interactive(features, interactive_prompt())
    tracker = model.tracker
    low = features.propagation[2]
    multiplex = tracker.mask_decoder(
        low,
        tracker.image_position(low.dtype),
        tracker.mask_decoder.upsampler.project(features.propagation[:2]),
        jnp.asarray([True, False]),
    )
    tokens = jnp.moveaxis(low, 0, -1).reshape(GRID * GRID, dim)
    attended = tracker.memory_attention(
        tokens,
        jnp.zeros_like(tokens),
        jnp.zeros_like(memory),
        memory,
        memory,
        num_spatial_keys=jnp.asarray(GRID * GRID),
        key_lengths=jnp.asarray(GRID * GRID + 2),
    )
    return {
        "features": model.features(image),
        "pyramid_high": features.detector[0],
        "logits": detected.logits,
        "presence": detected.presence_logit,
        "boxes": detected.boxes,
        "masks": detected.mask_logits,
        "layer_boxes": detected.layer_boxes,
        "layer_logits": detected.layer_logits,
        "interactive_masks": interactive.mask_logits,
        "interactive_iou": interactive.iou,
        "object_score": interactive.object_score_logit,
        "multiplex_masks": multiplex.mask_logits,
        "multiplex_iou": multiplex.iou,
        "multiplex_scores": multiplex.object_score_logits,
        "multiplex_tokens": multiplex.mask_tokens,
        "memory": tracker.memory_encoder(low, slot_masks),
        "attended": attended,
    }


_compiled_outputs = eqx.filter_jit(_all_outputs)

# Compiled and eager float32 runs of the whole graph differ by up to 3e-3 on an
# RTX 4080, although each endpoint compiled alone agrees to rounding. On CPU the
# remaining difference comes from the tiny mask decoder's two-channel LayerNorm2d,
# which amplifies rounding wherever both channels are nearly equal.
_GPU = jax.default_backend() == "gpu"
_JIT_TOLERANCE = 1e-2 if _GPU else 1e-5
_VMAP_TOLERANCE = 1e-2 if _GPU else 1e-3

EXPECTED_SHAPES = {
    "features": (DIM, GRID, GRID),
    "pyramid_high": (DIM, MASK_SIZE, MASK_SIZE),
    "logits": (4,),
    "presence": (),
    "boxes": (4, 4),
    "masks": (4, MASK_SIZE, MASK_SIZE),
    "layer_boxes": (2, 4, 4),
    "layer_logits": (2, 4),
    "interactive_masks": (4, MASK_SIZE, MASK_SIZE),
    "interactive_iou": (4,),
    "object_score": (),
    "multiplex_masks": (2, 3, MASK_SIZE, MASK_SIZE),
    "multiplex_iou": (2, 3),
    "multiplex_scores": (2,),
    "multiplex_tokens": (2, 3, DIM),
    "memory": (DIM, GRID, GRID),
    "attended": (GRID * GRID, DIM),
}


@pytest.fixture(scope="module")
def compiled_outputs(model) -> dict[str, jax.Array]:
    return _compiled_outputs(model, IMAGE, TEXT, SLOT_MASKS, MEMORY)


def _assert_documented_and_finite(outputs: dict[str, jax.Array]) -> None:
    assert {name: value.shape for name, value in outputs.items()} == EXPECTED_SHAPES
    for name, value in outputs.items():
        assert jnp.all(jnp.isfinite(value)), name


def test_endpoints_return_documented_shapes(compiled_outputs):
    _assert_documented_and_finite(compiled_outputs)


def test_features_are_the_detector_pyramid_low_level(model):
    features, low = eqx.filter_jit(
        lambda model: (model.features(IMAGE), model.encode_image(IMAGE).detector[2])
    )(model)
    np.testing.assert_array_equal(features, low)


def test_outputs_match_between_eager_jit_and_vmap(model, compiled_outputs):
    eager = _all_outputs(model, IMAGE, TEXT, SLOT_MASKS, MEMORY)
    # Compiled, because the batched graph runs slowly op by op.
    batched = eqx.filter_jit(eqx.filter_vmap(_all_outputs, in_axes=(None, 0, 0, 0, 0)))(
        model,
        *(np.stack((value, value)) for value in (IMAGE, TEXT, SLOT_MASKS, MEMORY)),
    )
    for name, value in eager.items():
        assert jnp.allclose(
            compiled_outputs[name], value, rtol=_JIT_TOLERANCE, atol=_JIT_TOLERANCE
        ), name
        assert batched[name].shape == (2, *value.shape), name
        assert jnp.allclose(
            batched[name][0], value, rtol=_VMAP_TOLERANCE, atol=_VMAP_TOLERANCE
        ), name


def test_gradients_reach_every_module_and_stay_finite(model):
    def loss(model):
        outputs = _all_outputs(model, IMAGE, TEXT, SLOT_MASKS, MEMORY)
        return sum(jnp.sum(value.astype(jnp.float32)) for value in outputs.values())

    gradients = eqx.filter_jit(eqx.filter_grad(loss))(model)
    leaves = jax.tree.leaves(eqx.filter(gradients, eqx.is_inexact_array))
    assert leaves
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in leaves)
    for module in ("trunk", "neck", "detector", "interactive", "tracker"):
        grads = jax.tree.leaves(
            eqx.filter(getattr(gradients, module), eqx.is_inexact_array)
        )
        assert any(jnp.any(leaf != 0) for leaf in grads), module


def test_trunk_checkpointing_keeps_outputs_and_gradients(model):
    def loss(trunk, checkpoint):
        return jnp.sum(trunk(IMAGE, checkpoint=checkpoint))

    np.testing.assert_array_equal(
        model.trunk(IMAGE), model.trunk(IMAGE, checkpoint=True)
    )
    plain = eqx.filter_grad(loss)(model.trunk, False)
    checkpointed = eqx.filter_grad(loss)(model.trunk, True)
    assert eqx.tree_equal(plain, checkpointed, rtol=1e-5, atol=1e-5)


def test_gradients_stay_finite_without_any_prompt_tokens(model):
    def loss(model):
        features = model.encode_image(IMAGE)
        prompt = ConceptPrompt.create(
            dim=DIM, max_text_tokens=8, max_boxes=2, max_points=2
        )
        return jnp.sum(model.detect(features, prompt).mask_logits)

    gradients = eqx.filter_jit(eqx.filter_grad(loss))(model)
    assert all(
        jnp.all(jnp.isfinite(leaf))
        for leaf in jax.tree.leaves(eqx.filter(gradients, eqx.is_inexact_array))
    )


def test_bfloat16_outputs_are_finite_and_keep_their_dtypes(model):
    outputs = _compiled_outputs(
        to_bfloat16(model),
        *(to_bfloat16(value) for value in (IMAGE, TEXT, SLOT_MASKS, MEMORY)),
    )
    for name, value in outputs.items():
        expected = (
            jnp.float32
            if name in ("masks", "interactive_masks", "multiplex_masks")
            else jnp.bfloat16
        )
        assert value.dtype == expected, name
        assert jnp.all(jnp.isfinite(value.astype(jnp.float32))), name


def test_padded_exemplars_do_not_change_detections(model, frame_features):
    boxes = jnp.asarray([[0.5, 0.5, 0.4, 0.4]])
    prompt = concept_prompt(boxes=boxes)
    reference = _detect(model, frame_features, prompt)

    edited = eqx.tree_at(
        lambda p: (p.boxes, p.box_labels),
        prompt,
        (
            prompt.boxes.at[1].set(jnp.asarray([0.2, 0.3, 0.1, 0.1])),
            prompt.box_labels.at[1].set(1),
        ),
    )
    result = _detect(model, frame_features, edited)
    assert jnp.array_equal(result.logits, reference.logits)
    assert jnp.array_equal(result.mask_logits, reference.mask_logits)


def test_padded_points_and_absent_box_do_not_change_interactive_output(
    model, frame_features
):
    prompt = interactive_prompt()
    reference = _predict_interactive(model, frame_features, prompt)
    edited = eqx.tree_at(
        lambda p: (p.points, p.box),
        prompt,
        (
            prompt.points.at[1].set(jnp.asarray([30.0, 40.0])),
            jnp.asarray([1.0, 2.0, 3.0, 4.0]),
        ),
    )
    result = _predict_interactive(model, frame_features, edited)
    assert jnp.array_equal(result.mask_logits, reference.mask_logits)
    assert jnp.array_equal(result.iou, reference.iou)


def test_interactive_prompt_kinds_change_the_output(model, frame_features):
    points = _predict_interactive(model, frame_features, interactive_prompt())
    box = _predict_interactive(
        model,
        frame_features,
        interactive_prompt(box=jnp.asarray([4.0, 4.0, 30.0, 30.0])),
    )
    mask = _predict_interactive(
        model,
        frame_features,
        interactive_prompt(mask_input=jr.normal(KEY, (MASK_SIZE, MASK_SIZE))),
    )
    assert not jnp.array_equal(points.mask_logits, box.mask_logits)
    assert not jnp.array_equal(points.mask_logits, mask.mask_logits)


def test_interactive_point_labels_default_to_positive():
    prompt = interactive_prompt(
        points=jnp.asarray([[10.0, 20.0], [30.0, 40.0]]), point_labels=None
    )
    assert prompt.point_labels.tolist() == [1, 1]


@pytest.mark.parametrize("label", [2, -2])
def test_interactive_point_labels_outside_the_contract_are_rejected(label):
    with pytest.raises(RuntimeError, match="Point labels must be"):
        interactive_prompt(
            points=jnp.asarray([[10.0, 20.0]]), point_labels=jnp.asarray([label])
        )


def test_interactive_prompt_scales_source_pixels_to_the_model_input():
    prompt = InteractivePrompt.create(
        points=jnp.asarray([[50.0, 25.0]]),
        point_labels=jnp.asarray([1]),
        box=jnp.asarray([0.0, 25.0, 100.0, 50.0]),
        source_size=(50, 100),
        image_size=200,
        mask_size=MASK_SIZE,
        max_points=1,
    )
    np.testing.assert_allclose(prompt.points, [[100.0, 100.0]])
    np.testing.assert_allclose(prompt.box, [0.0, 100.0, 200.0, 200.0])


def test_concept_prompt_converts_source_pixels_to_normalized_exemplars():
    source = ConceptPrompt.create(
        boxes=jnp.asarray([[0.0, 10.0, 50.0, 50.0]]),
        points=jnp.asarray([[25.0, 10.0]]),
        source_size=(50, 100),
        dim=DIM,
        max_boxes=1,
        max_points=1,
    )
    np.testing.assert_allclose(source.boxes, [[0.25, 0.6, 0.5, 0.8]])
    np.testing.assert_allclose(source.points, [[0.25, 0.2]])


def test_prompt_without_exemplars_keeps_only_the_text():
    text = jnp.ones((3, DIM))
    prompt = ConceptPrompt.create(
        text_features=text,
        boxes=jnp.asarray([[0.5, 0.5, 0.2, 0.2]]),
        points=jnp.asarray([[0.5, 0.5]]),
        max_boxes=2,
        max_points=2,
    ).without_exemplars()
    assert prompt.box_padding_mask.all() and prompt.point_padding_mask.all()
    np.testing.assert_array_equal(prompt.text_features[:3], text)
    assert int((~prompt.text_padding_mask).sum()) == 3


class _RecordingTextModel:
    def features(self, token_ids, padding_mask):
        return jnp.broadcast_to(
            token_ids[:, None].astype(jnp.float32), (token_ids.shape[0], DIM)
        )


class _RecordingTokenizer:
    def __init__(self):
        self.texts = []

    def encode(self, texts):
        self.texts.extend(texts)
        return np.array([[1, 2, 3]], np.int32), np.array([[False, False, True]])


def test_encode_concept_tokenizes_and_encodes_the_concept():
    tokenizer = _RecordingTokenizer()
    prompt = encode_concept(_RecordingTextModel(), tokenizer, "yellow school bus")
    assert tokenizer.texts == ["yellow school bus"]
    np.testing.assert_array_equal(prompt.text_features[:3, 0], [1.0, 2.0, 3.0])
    assert prompt.text_padding_mask[:3].tolist() == [False, False, True]
    assert prompt.text_padding_mask[3:].all()
    assert prompt.box_padding_mask.all()


def test_encode_concept_uses_the_placeholder_for_exemplars_alone():
    tokenizer = _RecordingTokenizer()
    prompt = encode_concept(
        _RecordingTextModel(),
        tokenizer,
        boxes=jnp.asarray([[0.0, 10.0, 50.0, 50.0]]),
        source_size=(50, 100),
    )
    assert tokenizer.texts == ["<text placeholder>"]
    np.testing.assert_allclose(prompt.boxes[0], [0.25, 0.6, 0.5, 0.8])
    assert not prompt.box_padding_mask[0]


def test_encode_concept_requires_a_concept_or_exemplars():
    with pytest.raises(ValueError, match="concept, exemplars or both"):
        encode_concept(_RecordingTextModel(), _RecordingTokenizer())


def test_mask_selection_follows_the_label_count_and_stability():
    single_stable = jnp.ones((4, 4)) * 5.0
    logits = jnp.stack([single_stable] * 4)
    iou = jnp.asarray([0.1, 0.2, 0.9, 0.3])
    no_mask = jnp.asarray(False)
    assert _select_mask(logits, iou, jnp.asarray(1), no_mask) == 2
    assert _select_mask(logits, iou, jnp.asarray(2), no_mask) == 0
    assert _select_mask(logits, iou, jnp.asarray(0), jnp.asarray(True)) == 0

    unstable = jnp.zeros((4, 4))
    unstable = unstable.at[0, 0].set(1.0)
    logits = jnp.stack([unstable] * 4)
    assert _select_mask(logits, iou, jnp.asarray(2), no_mask) == 2


def test_joint_logit_equals_the_product_of_probabilities():
    class_logit = jnp.asarray([-2.0, 0.0, 3.0])
    presence = jnp.asarray([1.5, -1.0, 2.0])
    probability = jax.nn.sigmoid(class_logit) * jax.nn.sigmoid(presence)
    expected = jnp.log(probability) - jnp.log1p(-probability)
    assert jnp.allclose(joint_logit(class_logit, presence), expected, rtol=1e-5)

    extreme = joint_logit(jnp.asarray([12.0, -12.0]), jnp.asarray([200.0, -200.0]))
    assert jnp.all(jnp.isfinite(extreme))


def test_decode_concepts_ranks_thresholds_and_removes_overlaps():
    a = np.full((4, 8), -1.0)
    b = np.full((4, 8), -1.0)
    c = np.full((4, 8), -1.0)
    a[:, :4] = 1.0
    b[0, 4:6] = 1.0
    c[3, 6:8] = 1.0
    out = detector_output(
        jnp.asarray(np.stack((c, a, b)), jnp.float32),
        jnp.asarray([-3.0, 2.0, 0.5], jnp.float32),
    )
    decoded = decode_concepts(out, output_size=(4, 8), max_detections=3)

    # ``c`` falls below the threshold, and ``b`` does not overlap ``a``.
    assert decoded.keep.tolist() == [True, True, False]
    assert decoded.query_index[:2].tolist() == [1, 2]
    assert jnp.allclose(
        decoded.scores[:2], jax.nn.sigmoid(jnp.asarray([2.0, 0.5])), rtol=1e-6
    )
    assert jnp.allclose(decoded.presence, jax.nn.sigmoid(jnp.asarray(3.0)))
    assert decoded.boxes[0].tolist() == [0.0, 0.0, 3.0, 3.0]
    assert decoded.boxes[1].tolist() == [4.0, 0.0, 5.0, 0.0]
    assert jnp.sum(decoded.masks[0] & decoded.masks[1]) == 0
    assert decoded.masks[1].sum() == 2
    assert not jnp.any(decoded.masks[2])


def _three_column_detections():
    masks = np.full((3, 2, 6), -1.0)
    for index in range(3):
        masks[index, :, index * 2 : index * 2 + 2] = 1.0
    return detector_output(
        jnp.asarray(masks, jnp.float32), jnp.asarray([1.0, 3.0, 2.0], jnp.float32)
    )


def test_decode_concepts_keeps_only_the_highest_scores_at_the_cap():
    decoded = decode_concepts(
        _three_column_detections(), output_size=(2, 6), max_detections=2
    )
    assert decoded.keep.tolist() == [True, True]
    assert decoded.query_index.tolist() == [1, 2]


def test_decode_concepts_keeps_every_query_by_default():
    decoded = decode_concepts(_three_column_detections(), output_size=(2, 6))
    assert decoded.keep.tolist() == [True, True, True]
    assert decoded.query_index.tolist() == [1, 2, 0]
    assert decoded.masks.shape == (3, 2, 6)


def test_decode_concepts_runs_under_jit_and_vmap():
    logits = jr.normal(KEY, (2, 4))
    masks = jr.normal(jr.PRNGKey(5), (2, 4, 8, 8))
    decode = eqx.filter_vmap(
        lambda m, l: decode_concepts(
            detector_output(m, l),
            output_size=(16, 12),
            max_detections=2,
            threshold=0.0,
        )
    )
    decoded = eqx.filter_jit(decode)(masks, logits)
    assert decoded.masks.shape == (2, 2, 16, 12)
    assert decoded.boxes.shape == (2, 2, 4)


def test_windowed_block_attends_only_within_its_window():
    block = ViTDetBlock(16, 2, 32, window_size=2, rope_grid=2, key=KEY)
    x = jr.normal(jr.PRNGKey(6), (16, GRID, GRID))
    base = block(x)
    # A change to one channel only: layer norm cancels a shift of all channels.
    edited = block(x.at[0, 3, 3].add(1.0))

    # Tokens outside the bottom-right window keep their exact values.
    assert jnp.array_equal(edited[:, 0, :], base[:, 0, :])
    assert jnp.array_equal(edited[:, :2, :], base[:, :2, :])
    assert not jnp.array_equal(edited[:, 2, 2], base[:, 2, 2])


def test_global_block_attends_across_the_whole_grid():
    block = ViTDetBlock(16, 2, 32, window_size=0, rope_grid=2, key=KEY)
    x = jr.normal(jr.PRNGKey(6), (16, GRID, GRID))
    base = block(x)
    edited = block(x.at[0, 3, 3].add(1.0))
    assert not jnp.array_equal(edited[:, 0, 0], base[:, 0, 0])


def test_fourier_matrices_are_never_trained(model):
    mask = trainable_mask(model)
    assert mask.interactive.prompt_encoder.fourier_matrix is False
    assert mask.tracker.image_position.fourier_matrix is False
    assert mask.interactive.prompt_encoder.point_embeddings is True


def test_adapters_after_attention_run_forward(model):
    adapted = apply_adapters(
        model,
        AdapterConfig(
            bottleneck=2, placement="both", target=TargetSpec(include=("*.blocks.*",))
        ),
        key=jr.PRNGKey(7),
    )
    assert isinstance(adapted.trunk.blocks[0].attn, OutputAdapterModule)
    assert isinstance(adapted.detector.head.decoder.blocks[0].attn, OutputAdapterModule)
    _assert_documented_and_finite(
        _compiled_outputs(adapted, IMAGE, TEXT, SLOT_MASKS, MEMORY)
    )


def test_attention_proj_tag_selects_self_and_cross_attention_projections(model):
    adapted = apply_lora(
        model,
        LoRAConfig(
            rank=2,
            target=TargetSpec(tags_any=("attention.proj",), exclude=("interactive",)),
        ),
        key=KEY,
    )
    decoder_block = adapted.detector.head.decoder.blocks[0]
    transformer = adapted.tracker.mask_decoder.transformer
    assert not isinstance(decoder_block.attn.proj, eqx.nn.Linear)
    for attention in (
        *decoder_block.cross_attn,
        transformer.cross_attn,
        *transformer.blocks[0].cross_attn,
    ):
        assert not isinstance(attention.proj, eqx.nn.Linear)
    assert isinstance(
        adapted.interactive.mask_decoder.transformer.blocks[0].attn.proj,
        eqx.nn.Linear,
    )


def _with_lora_dropout(module, *, include=()):
    adapted = apply_lora(
        module,
        LoRAConfig(
            rank=2,
            dropout=0.5,
            target=TargetSpec(predicate=is_linear, include=include),
        ),
        key=jr.PRNGKey(20),
    )
    # Nonzero updates, so dropout on the low-rank input changes outputs.
    return jax.tree.map(
        lambda node: (
            eqx.tree_at(lambda m: m.lora_B, node, jnp.full_like(node.lora_B, 0.1))
            if isinstance(node, LoRALinear)
            else node
        ),
        adapted,
        is_leaf=lambda node: isinstance(node, LoRALinear),
    )


@pytest.fixture(scope="module")
def lora_dropout_model(model) -> Sam3:
    return _with_lora_dropout(model)


@pytest.fixture(scope="module")
def linear_stack_lora_dropout_model(model) -> Sam3:
    # Only the layers of the LinearStack heads carry dropout.
    return _with_lora_dropout(model, include=("*.layers.*",))


@pytest.fixture(scope="module")
def two_tracked_buckets(model, frame_features) -> TrackerState:
    """Two buckets holding the same object, committed by the plain model."""
    state = model.tracker.empty_state(2)
    plan = add_slots(state, 0, (0, 0), (1, 0))
    state, _ = eqx.filter_jit(track_step)(
        model, state, frame_features, plan.frame_index, plan
    )
    return state


def _flat(output) -> jax.Array:
    leaves = jax.tree.leaves(eqx.filter(output, eqx.is_inexact_array))
    return jnp.concatenate([jnp.ravel(leaf.astype(jnp.float32)) for leaf in leaves])


_ENDPOINTS = {
    "features": lambda m, features, state, **mode: m.features(IMAGE, **mode),
    "encode_image": lambda m, features, state, **mode: m.encode_image(IMAGE, **mode),
    "detect": lambda m, features, state, **mode: m.detect(
        features,
        concept_prompt(
            boxes=jnp.asarray([[0.5, 0.5, 0.2, 0.2]]),
            points=jnp.asarray([[0.3, 0.6]]),
        ),
        **mode,
    ),
    "predict_interactive": lambda m, features, state, **mode: m.predict_interactive(
        features, interactive_prompt(), **mode
    ),
    "propagate": lambda m, features, state, **mode: m.propagate(
        state, features, jnp.asarray(1, jnp.int32), **mode
    ),
    "commit": lambda m, features, state, **mode: m.commit(
        m.tracker.empty_state(2),
        features,
        m.propagate(m.tracker.empty_state(2), features, jnp.asarray(0, jnp.int32)),
        add_slots(m.tracker.empty_state(2), 0, (0, 0), (1, 0)),
        **mode,
    ),
}


# Compiled, because the endpoints with LoRA run slowly op by op.
@eqx.filter_jit
def _run_endpoint(endpoint: str, model, features, state, **mode):
    return _ENDPOINTS[endpoint](model, features, state, **mode)


@pytest.mark.parametrize("endpoint", _ENDPOINTS)
def test_endpoints_forward_key_and_mode_to_lora_dropout(
    lora_dropout_model, frame_features, two_tracked_buckets, endpoint
):
    def run(**mode):
        return _flat(
            _run_endpoint(
                endpoint,
                lora_dropout_model,
                frame_features,
                two_tracked_buckets,
                **mode,
            )
        )

    first = run(key=jr.PRNGKey(1), inference=False)
    assert not jnp.allclose(first, run(key=jr.PRNGKey(2), inference=False))
    evaluated = run(inference=True)
    assert jnp.array_equal(evaluated, run(key=jr.PRNGKey(1), inference=True))
    assert not jnp.allclose(first, evaluated)
    with pytest.raises(ValueError, match="PRNG key"):
        run(inference=False)


@pytest.mark.parametrize(
    "endpoint", ("detect", "predict_interactive", "propagate", "commit")
)
def test_linear_stack_heads_forward_key_and_mode_to_lora_dropout(
    linear_stack_lora_dropout_model, frame_features, two_tracked_buckets, endpoint
):
    def run(**mode):
        return _flat(
            _run_endpoint(
                endpoint,
                linear_stack_lora_dropout_model,
                frame_features,
                two_tracked_buckets,
                **mode,
            )
        )

    first = run(key=jr.PRNGKey(1), inference=False)
    assert not jnp.allclose(first, run(key=jr.PRNGKey(2), inference=False))
    assert jnp.array_equal(first, run(key=jr.PRNGKey(1), inference=False))
    assert jnp.array_equal(run(inference=True), run(key=KEY, inference=True))
    with pytest.raises(ValueError, match="PRNG key"):
        run(inference=False)


@pytest.mark.parametrize("endpoint", _ENDPOINTS)
def test_endpoints_without_keyed_layers_ignore_key_and_mode(
    model, frame_features, two_tracked_buckets, endpoint
):
    # Eager, so that both modes run the same operations and must agree exactly.
    call = _ENDPOINTS[endpoint]
    state = two_tracked_buckets
    evaluated = _flat(call(model, frame_features, state))
    trained = _flat(call(model, frame_features, state, key=KEY, inference=False))
    assert jnp.array_equal(trained, evaluated)


def test_windows_and_buckets_draw_their_own_dropout_masks(
    lora_dropout_model, frame_features, two_tracked_buckets
):
    block = _with_lora_dropout(
        ViTDetBlock(16, 2, 32, window_size=2, rope_grid=2, key=KEY)
    )
    window = jr.normal(jr.PRNGKey(6), (16, 2, 2))
    windows = block(jnp.tile(window, (1, 2, 2)), key=KEY, inference=False)
    assert not jnp.allclose(windows[:, :2, :2], windows[:, 2:, 2:])

    state = two_tracked_buckets
    tracks = _run_endpoint(
        "propagate",
        lora_dropout_model,
        frame_features,
        state,
        key=KEY,
        inference=False,
    )
    assert jnp.array_equal(state.cond_memory[0], state.cond_memory[1])
    assert not jnp.allclose(tracks.mask_logits[0], tracks.mask_logits[1])


def test_attention_implementation_switches_every_attention(model):
    switched = with_attention_implementation(model, "cudnn")
    block = switched.trunk.blocks[0]
    assert block.attn.implementation == "cudnn"
    assert switched.tracker.memory_attention.blocks[0].cross_attn.implementation == (
        "cudnn"
    )
    assert switched.detector.head.decoder.blocks[0].cross_attn[1].implementation == (
        "cudnn"
    )


@GPU
def test_cudnn_attention_matches_xla_in_bfloat16():
    # cuDNN requires head widths that are multiples of 8.
    model = to_bfloat16(tiny_sam3(32))
    fused = with_attention_implementation(model, "cudnn")
    args = (
        to_bfloat16(IMAGE),
        to_bfloat16(jr.normal(jr.PRNGKey(2), (5, 32))),
        to_bfloat16(SLOT_MASKS),
        to_bfloat16(jr.normal(jr.PRNGKey(3), MEMORY.shape[:1] + (32,))),
    )
    reference = _all_outputs(model, *args)
    outputs = _all_outputs(fused, *args)
    for name, value in reference.items():
        assert jnp.allclose(
            outputs[name].astype(jnp.float32),
            value.astype(jnp.float32),
            rtol=0.05,
            atol=0.05,
        ), name
