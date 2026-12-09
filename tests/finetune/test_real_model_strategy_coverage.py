"""Integration coverage of stable fine-tuning strategies on production models."""

from dataclasses import replace
from functools import partial
from typing import get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as mxft
from cases.finetune_cases import (
    FINETUNE_MODE_CASES,
    PEFT_CASES,
    shared_model_invocation,
)
from cases.model_cases import MODEL_CASES, extract_features
from meristax.finetune.config import TrainableMode
from meristax.finetune.peft.base import get_path
from meristax.vision.models import FasterViT, lingbot_vits16
from meristax.vision.models.sam3 import (
    CommitPlan,
    ConceptPrompt,
    InteractivePrompt,
)


def _invocation(name):
    return shared_model_invocation(name, 70)


def test_every_stable_trainable_mode_has_a_real_model_case():
    assert {case.mode for case in FINETUNE_MODE_CASES} == set(get_args(TrainableMode))
    assert {case.model_name for case in FINETUNE_MODE_CASES} == {
        "vit",
        "convnext",
        "ast",
        "text_transformer_encoder",
        "tabpfn",
        "t0",
        "sam3",
    }


@pytest.mark.parametrize("case", FINETUNE_MODE_CASES, ids=lambda case: case.mode)
def test_trainable_mode_partitions_and_recombines_a_real_model(case):
    invocation = _invocation(case.model_name)
    model = case.adapt(invocation.model, jr.PRNGKey(70))
    plan = mxft.prepare_finetune(model, trainable=case.spec)
    combined = plan.combine(plan.trainable)

    assert jax.tree.structure(combined) == jax.tree.structure(model)
    assert eqx.tree_equal(combined, model)
    assert plan.report.total_params > 0
    if case.mode == "frozen":
        assert plan.report.trainable_params == 0
    else:
        assert plan.report.trainable_params > 0


def test_real_model_full_finetune_combination_is_jittable():
    # Combining is model-agnostic, and the test above checks the recombined
    # tree of every model, so one model shows that combining traces.
    invocation = _invocation("vit")
    plan = mxft.prepare_finetune(
        invocation.model,
        trainable=mxft.TrainableSpec(mode="full"),
    )

    def inference(*args):
        combined = plan.combine(plan.trainable)
        updated = replace(invocation, model=combined)
        return extract_features(updated, *args, key=invocation.key)

    eager = inference(*invocation.args)
    compiled = jax.jit(inference)(*invocation.args)

    assert eager.shape == compiled.shape
    assert eager.dtype == compiled.dtype
    assert jnp.allclose(compiled, eager, rtol=1e-6, atol=1e-6)


def test_every_public_peft_config_family_has_a_real_model_case():
    assert {case.config_type for case in PEFT_CASES} == set(get_args(mxft.PEFTConfig))


@pytest.mark.parametrize(
    "case",
    PEFT_CASES,
    ids=lambda case: case.config_type.__name__,
)
def test_peft_config_applies_to_and_partitions_a_real_vit(case):
    adapted = case.apply(_invocation("vit").model, case.config, jr.PRNGKey(72))
    plan = mxft.prepare_finetune(
        adapted,
        trainable=mxft.TrainableSpec(
            mode="peft",
            method_name=case.config_type.__name__.removesuffix("Config").lower(),
            train_head=False,
        ),
    )

    assert jax.tree.structure(plan.combine(plan.trainable)) == jax.tree.structure(
        adapted
    )
    assert plan.report.trainable_params > 0
    assert plan.report.trainable_params < plan.report.total_params


def _with_linear_head(model, invocation):
    """Swap an identity classification head for a linear one, so it is covered."""
    for name in ("head", "classifier"):
        if isinstance(getattr(model, name, None), eqx.nn.Identity):
            output = model(*invocation.args, inference=True, **invocation.kwargs)
            # DEQ also returns its solver diagnostics.
            pooled = jax.tree.leaves(output)[0]
            linear = eqx.nn.Linear(pooled.shape[-1], 3, key=jr.PRNGKey(75))
            return eqx.tree_at(lambda m, n=name: getattr(m, n), model, linear)
    return model


def _with_nonzero_lora_updates(model):
    # Nonzero updates, so dropout on the low-rank input changes outputs.
    return jax.tree.map(
        lambda node: (
            eqx.tree_at(lambda m: m.lora_B, node, jnp.full_like(node.lora_B, 0.1))
            if isinstance(node, mxft.LoRALinear)
            else node
        ),
        model,
        is_leaf=lambda node: isinstance(node, mxft.LoRALinear),
    )


def _with_lora_dropout_on_every_linear(model, key):
    def is_linear_weight(path, leaf):
        del leaf
        return path[-1] == "weight" and isinstance(
            get_path(model, path[:-1]), eqx.nn.Linear
        )

    adapted = mxft.apply_lora(
        model,
        mxft.LoRAConfig(
            rank=2, dropout=0.5, target=mxft.TargetSpec(predicate=is_linear_weight)
        ),
        key=key,
    )
    return _with_nonzero_lora_updates(adapted)


def test_lora_dropout_reaches_fastervit_position_bias_mlps():
    # The FasterViT entry of MODEL_CASES has no carrier tokens, so it never
    # runs the carrier-token position-bias MLPs. Here stages 0-1 are conv
    # blocks, stage 2 is hierarchical with carrier tokens (sr_ratio 2), and
    # stage 3 covers a single window, so it runs the window-only HAT path
    # (sr_ratio 1) that hat=False would give.
    model = FasterViT(
        img_size=64,
        in_channels=3,
        dim=8,
        in_dim=4,
        num_heads=[1, 1, 1, 1],
        hat=[False, False, True, True],
        depths=[1, 1, 1, 1],
        window_size=[2, 2, 2, 2],
        ct_size=1,
        num_classes=0,
        key=jr.PRNGKey(0),
    )

    def is_position_bias_weight(path, leaf):
        del leaf
        return path[-1] == "weight" and any("cpb_mlp" in str(part) for part in path)

    model = mxft.apply_lora(
        model,
        mxft.LoRAConfig(
            rank=2,
            dropout=0.5,
            target=mxft.TargetSpec(predicate=is_position_bias_weight),
        ),
        key=jr.PRNGKey(1),
    )
    model = _with_nonzero_lora_updates(model)
    x = jr.normal(jr.PRNGKey(2), (3, 64, 64))
    # Compiled, because FasterViT runs slowly op by op.
    call = eqx.filter_jit(
        lambda model, key, inference: model(x, key=key, inference=inference)
    )

    first = call(model, jr.PRNGKey(3), False)

    assert not jnp.allclose(first, call(model, jr.PRNGKey(4), False))
    assert jnp.array_equal(first, call(model, jr.PRNGKey(3), False))
    assert jnp.isfinite(call(model, None, True)).all()


def _sam3_image_endpoints(model, image, *, key, inference):
    """Run the image endpoints, so that each of their layers is called."""
    keys = [None] * 3 if key is None else list(jr.split(key, 3))
    features = model.encode_image(image, key=keys[0], inference=inference)
    dim = features.propagation[2].shape[0]
    concept = ConceptPrompt.create(
        text_features=jnp.ones((3, dim)),
        boxes=jnp.asarray([[0.5, 0.5, 0.2, 0.2]]),
        points=jnp.asarray([[0.3, 0.6]]),
        dim=dim,
        max_text_tokens=4,
        max_boxes=2,
        max_points=2,
    )
    interactive = InteractivePrompt.create(
        points=jnp.asarray([[10.0, 20.0]]),
        mask_size=4 * features.propagation[2].shape[-1],
        max_points=2,
    )
    return (
        features,
        model.detect(features, concept, key=keys[1], inference=inference),
        model.predict_interactive(
            features, interactive, key=keys[2], inference=inference
        ),
    )


def _sam3_video_endpoints(model, image, *, key, inference):
    """Run the tracking endpoints, so that each of their layers is called."""
    keys = [None] * 3 if key is None else list(jr.split(key, 3))
    features = model.encode_image(image, key=keys[0], inference=inference)
    mask_size = 4 * features.propagation[2].shape[-1]
    state = model.tracker.empty_state(2)
    # Adding an object makes the commit decode its mask into a pointer.
    add = jnp.zeros_like(state.slot_status, dtype=bool).at[0, 0].set(True)
    new_masks = (
        jnp.zeros_like(state.last_masks)
        .at[0, 0]
        .set(jr.normal(jr.PRNGKey(76), (mask_size, mask_size)))
    )
    received = jnp.any(add, axis=-1)
    plan = eqx.tree_at(
        lambda p: (p.add, p.new_masks, p.conditioning, p.reencode, p.new_state),
        CommitPlan.empty(state, jnp.asarray(0, jnp.int32), (40, 60)),
        (add, new_masks, add, received, received),
    )
    tracks = model.propagate(
        state, features, jnp.asarray(0, jnp.int32), key=keys[1], inference=inference
    )
    return (
        features,
        tracks,
        model.commit(state, features, tracks, plan, key=keys[2], inference=inference),
    )


def _lora_dropout_cases():
    for case in MODEL_CASES:
        if case.registry_name == "sam3":
            # SAM 3 has no forward pass, only endpoints. Its image and tracking
            # endpoints run as separate cases, so they can run in parallel.
            yield pytest.param(case, _sam3_image_endpoints, id="sam3-image")
            yield pytest.param(case, _sam3_video_endpoints, id="sam3-video")
        else:
            yield pytest.param(case, None, id=case.registry_name)


@pytest.mark.parametrize(("case", "endpoints"), _lora_dropout_cases())
def test_lora_dropout_reaches_every_linear_a_model_calls_in_training(case, endpoints):
    invocation = _invocation(case.registry_name)
    model = _with_lora_dropout_on_every_linear(
        _with_linear_head(invocation.model, invocation), jr.PRNGKey(74)
    )

    # Compiled, because one program compiles faster than the model's ops one
    # by one, and replaying it with other keys is then cheap.
    @eqx.filter_jit
    def call(model, key, inference):
        if endpoints is None:
            output = model(
                *invocation.args, key=key, inference=inference, **invocation.kwargs
            )
        else:
            output = endpoints(model, *invocation.args, key=key, inference=inference)
        leaves = jax.tree.leaves(eqx.filter(output, eqx.is_inexact_array))
        return jnp.concatenate([jnp.ravel(leaf) for leaf in leaves])

    # A wrapper its host calls without a key raises here.
    first = call(model, jr.PRNGKey(1), False)

    assert not jnp.allclose(first, call(model, jr.PRNGKey(2), False))
    assert jnp.array_equal(first, call(model, jr.PRNGKey(1), False))
    # A wrapper its host calls without the mode raises here. Masked PMD
    # attention needs a key even in inference, so evaluation gets one too.
    assert jnp.isfinite(call(model, jr.PRNGKey(3), True)).all()


@pytest.fixture(scope="module")
def lingbot_with_key_bias():
    # Normalized keys make the key bias change attention weights, and a full
    # layer scale lets that reach the output, so a projection that kept the
    # bias would change it.
    model = lingbot_vits16(
        depths=[2], img_size=32, qk_norm=True, init_values=1.0, key=jr.PRNGKey(78)
    )
    model = jax.tree.map(
        lambda node: (
            eqx.tree_at(
                lambda linear: linear.bias,
                node,
                jr.normal(jr.PRNGKey(79), node.bias.shape),
            )
            if isinstance(node, eqx.nn.Linear) and node.bias is not None
            else node
        ),
        model,
        is_leaf=lambda node: isinstance(node, eqx.nn.Linear),
    )
    image = jr.normal(jr.PRNGKey(81), (3, 32, 32))
    return model, image, model.features(image, inference=True)


@pytest.mark.parametrize(
    "apply",
    (
        partial(mxft.apply_lora, config=mxft.LoRAConfig()),
        partial(mxft.apply_lora, config=mxft.LoRAConfig(dropout=0.5)),
        partial(mxft.apply_dora, config=mxft.DoRAConfig()),
        lambda model, key: mxft.apply_ia3(model, mxft.IA3Config()),
    ),
    ids=("lora", "lora-dropout", "dora", "ia3"),
)
def test_peft_on_masked_key_qkv_starts_from_the_bare_model(
    apply, lingbot_with_key_bias
):
    model, image, bare = lingbot_with_key_bias
    adapted = apply(model, key=jr.PRNGKey(80))

    assert any(
        not isinstance(block.attn.qkv, eqx.nn.Linear) for block in _vit_blocks(adapted)
    )
    assert jnp.allclose(adapted.features(image, inference=True), bare, atol=1e-5)
    trained = adapted.features(image, key=jr.PRNGKey(82), inference=False)
    assert trained.shape == bare.shape
    assert jnp.isfinite(trained).all()


def _perturb_qkv_wrappers(model, key):
    # Moves every wrapper parameter off its identity init so that each part of
    # the update, a scale/shift's shift included, reaches the merged weights.
    def perturb(wrapper, wrapper_key):
        leaves, treedef = jax.tree.flatten(wrapper)
        keys = jr.split(wrapper_key, len(leaves))
        moved = jax.tree.unflatten(
            treedef,
            [
                leaf + 0.3 * jr.normal(leaf_key, leaf.shape, leaf.dtype)
                if eqx.is_inexact_array(leaf)
                else leaf
                for leaf, leaf_key in zip(leaves, keys, strict=True)
            ],
        )
        return eqx.tree_at(lambda module: module.base, moved, wrapper.base)

    blocks = _vit_blocks(model)
    keys = jr.split(key, len(blocks))
    for index, block_key in enumerate(keys):
        model = eqx.tree_at(
            lambda tree, index=index: _vit_blocks(tree)[index].attn.qkv,
            model,
            perturb(blocks[index].attn.qkv, block_key),
        )
    return model


@pytest.mark.parametrize(
    "apply",
    (
        partial(mxft.apply_lora, config=mxft.LoRAConfig()),
        partial(mxft.apply_dora, config=mxft.DoRAConfig()),
        lambda model, key: mxft.apply_ia3(model, mxft.IA3Config()),
        partial(mxft.apply_scale_shift, config=mxft.ScaleShiftConfig()),
    ),
    ids=("lora", "dora", "ia3", "scale-shift"),
)
def test_merging_peft_on_masked_key_qkv_keeps_the_outputs(apply, lingbot_with_key_bias):
    model, image, _ = lingbot_with_key_bias
    adapted = _perturb_qkv_wrappers(apply(model, key=jr.PRNGKey(83)), jr.PRNGKey(84))

    assert all(hasattr(block.attn.qkv, "base") for block in _vit_blocks(adapted))
    merged = mxft.merge_peft(adapted)
    assert all(
        isinstance(block.attn.qkv, eqx.nn.Linear) for block in _vit_blocks(merged)
    )
    assert jnp.allclose(
        adapted.features(image, inference=True),
        merged.features(image, inference=True),
        atol=1e-4,
    )


def _vit_blocks(model):
    return [block for chunk in model.blocks for block in chunk.blocks]


@pytest.mark.parametrize(
    "apply",
    (
        partial(mxft.apply_adapters, config=mxft.AdapterConfig(bottleneck=2)),
        partial(
            mxft.apply_adapters,
            config=mxft.AdapterConfig(bottleneck=2, placement="parallel"),
        ),
        partial(mxft.apply_adaptformer, config=mxft.AdaptFormerConfig(bottleneck=2)),
    ),
    ids=("serial", "parallel", "adaptformer"),
)
def test_adapter_blocks_evaluate_a_real_vit_without_a_key(apply):
    invocation = _invocation("vit")
    adapted = apply(invocation.model, key=jr.PRNGKey(77))

    def evaluate(model):
        return model(*invocation.args, inference=True, **invocation.kwargs)

    # Adapters start with a zero up-projection, so they add nothing yet.
    assert jnp.allclose(evaluate(adapted), evaluate(invocation.model), atol=1e-6)
