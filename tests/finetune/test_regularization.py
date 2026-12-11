"""Regularization helper tests."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import meristax.finetune as mxft
from meristax.finetune.paths import key_path_to_path
from support.jaxpr import assert_prng_free_jaxpr


def test_l2_sp_zero_for_identical_models(tiny_vision_transformer):
    loss = mxft.l2_sp_loss(tiny_vision_transformer, tiny_vision_transformer)

    assert loss == jnp.asarray(0.0)


def test_l2_sp_reduction_and_explicit_coefficient():
    model = jnp.array([1.0, 3.0])
    reference = jnp.array([0.0, 1.0])

    unscaled = mxft.l2_sp_loss(model, reference)
    scaled_sum = mxft.l2_sp_loss(
        model,
        reference,
        coefficient=0.5,
        reduction="sum",
    )

    assert jnp.allclose(unscaled, jnp.asarray(0.0025))
    assert scaled_sum == jnp.asarray(2.5)


def test_l2_sp_respects_default_excluded_tags(tiny_vision_transformer):
    changed_head = tiny_vision_transformer.head
    changed_head = eqx.tree_at(
        lambda head: head.weight,
        changed_head,
        changed_head.weight + 10.0,
    )
    model = eqx.tree_at(lambda m: m.head, tiny_vision_transformer, changed_head)

    excluded = mxft.l2_sp_loss(model, tiny_vision_transformer)
    included = mxft.l2_sp_loss(
        model,
        tiny_vision_transformer,
        config=mxft.L2SPConfig(shared_mask="all"),
    )

    assert excluded == jnp.asarray(0.0)
    assert included > 0.0


def test_l2_sp_beta_penalizes_new_head_weights():
    model = {"backbone": jnp.array([2.0]), "head": jnp.array([3.0, 4.0])}
    reference = {"backbone": jnp.array([1.0]), "head": jnp.array([0.0, 0.0])}

    loss = mxft.l2_sp_loss(
        model,
        reference,
        config=mxft.L2SPConfig(alpha=0.2, beta=0.4),
    )

    assert jnp.allclose(loss, jnp.asarray(5.1))


def test_adapter_and_task_vector_norm_penalties(tiny_vision_transformer):
    lora = mxft.apply_lora(
        tiny_vision_transformer,
        mxft.LoRAConfig(
            rank=2,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jax.random.PRNGKey(0),
    )
    tuned_head = eqx.tree_at(
        lambda m: m.head.weight,
        tiny_vision_transformer,
        tiny_vision_transformer.head.weight + 1.0,
    )
    vector = mxft.task_vector(tiny_vision_transformer, tuned_head, include_head=True)

    assert mxft.adapter_norm_loss(lora) > 0.0
    assert mxft.task_vector_norm_loss(vector, reduction="sum") == jnp.asarray(
        tiny_vision_transformer.head.weight.size,
        dtype=jnp.float32,
    )


_ATTENTION_PROJECTIONS = mxft.TargetSpec(tags_any=("attention.proj",))


@pytest.mark.parametrize(
    "apply_peft",
    (
        lambda model: mxft.apply_lora_fa(
            model, mxft.LoRAFAConfig(rank=2), key=jax.random.PRNGKey(0)
        ),
        lambda model: mxft.apply_randlora(
            model, mxft.RandLoRAConfig(), key=jax.random.PRNGKey(0)
        ),
        lambda model: mxft.apply_vera(
            model, mxft.VeRAConfig(), key=jax.random.PRNGKey(0)
        ),
        lambda model: mxft.apply_fourierft(
            model,
            mxft.FourierFTConfig(num_coefficients=4, target=_ATTENTION_PROJECTIONS),
            key=jax.random.PRNGKey(0),
        ),
        lambda model: mxft.apply_adalora(
            model,
            mxft.AdaLoRAConfig(target=_ATTENTION_PROJECTIONS),
            key=jax.random.PRNGKey(0),
        ),
        lambda model: mxft.apply_orthogonal_adapters(
            model, mxft.OrthogonalAdapterConfig(target=_ATTENTION_PROJECTIONS)
        ),
    ),
    ids=("lora_fa", "randlora", "vera", "fourierft", "adalora", "orthogonal"),
)
def test_regularizers_treat_every_peft_method_as_adapters(
    tiny_vision_transformer, apply_peft
):
    model = apply_peft(tiny_vision_transformer)
    plan = mxft.prepare_finetune(
        model, trainable=mxft.TrainableSpec(mode="peft", train_head=False)
    )
    adapter_paths = {path for path, _ in mxft.iter_param_leaves(plan.trainable)}
    assert adapter_paths
    # Every adapter leaf moves away from the reference; nothing else does.
    tuned = jax.tree_util.tree_map_with_path(
        lambda key_path, leaf: (
            leaf + 1.0 if key_path_to_path(key_path) in adapter_paths else leaf
        ),
        model,
    )
    expected_norm = sum(
        jnp.sum(jnp.square(leaf))
        for path, leaf in mxft.iter_param_leaves(tuned)
        if path in adapter_paths
    )

    l2_sp = mxft.l2_sp_loss(
        tuned, model, config=mxft.L2SPConfig(shared_mask="backbone")
    )
    adapter_norm = mxft.adapter_norm_loss(tuned, reduction="sum")

    assert l2_sp == jnp.asarray(0.0)
    assert jnp.allclose(adapter_norm, expected_norm, rtol=1e-6)


def test_l2_sp_new_head_penalty_reads_head_tags_not_field_names():
    class _MemoryHeads(eqx.Module):
        memory_heads: jax.Array
        head: jax.Array

    model = _MemoryHeads(jnp.ones(3), jnp.array([3.0, 4.0]))
    reference = _MemoryHeads(jnp.zeros(3), jnp.zeros(2))
    config = mxft.L2SPConfig(alpha=0.0, beta=2.0, new_mask="head")

    # Only the tagged head is new: beta / 2 * (3**2 + 4**2).
    assert jnp.allclose(mxft.l2_sp_loss(model, reference, config=config), 25.0)
    assert mxft.l2_sp_loss(
        model, reference, config=config, tagger=lambda path, leaf: frozenset()
    ) == jnp.asarray(0.0)


def test_ewc_loss_uses_supplied_fisher_diagonal():
    model = jnp.array([1.0, 3.0])
    anchor = jnp.array([0.0, 1.0])
    fisher = jnp.array([2.0, 0.5])

    loss = mxft.ewc_loss(model, anchor, fisher)
    scaled_mean = mxft.ewc_loss(
        model,
        anchor,
        fisher,
        coefficient=0.5,
        reduction="mean",
    )

    assert loss == jnp.asarray(4.0)
    assert scaled_mean == jnp.asarray(1.0)


def test_ewc_config_rejects_non_diagonal_fisher():
    with pytest.raises(ValueError, match="diagonal"):
        mxft.ewc_loss(
            jnp.array([1.0]),
            jnp.array([0.0]),
            jnp.array([1.0]),
            config=mxft.EWCConfig(fisher="full"),  # type: ignore[arg-type]
        )


def test_mixout_config_matches_metadata_defaults():
    config = mxft.MixoutConfig()

    assert config.p == 0.1
    assert config.anchor == "pretrained"
    assert config.target == "full_or_partial_trainable_weights"


def test_mixout_leaf_matches_anchor_preserving_formula():
    key = jax.random.PRNGKey(0)
    leaf = jnp.array([1.0, 3.0, 5.0])
    anchor = jnp.array([0.0, 1.0, 2.0])
    keep_prob = 0.5
    mask = jax.random.bernoulli(key, keep_prob, leaf.shape)

    mixed = mxft.mixout_leaf(leaf, anchor, key=key, p=0.5)

    assert jnp.array_equal(
        mixed,
        anchor + jnp.where(mask, (leaf - anchor) / keep_prob, 0),
    )


def test_mixout_tree_inference_and_probability_validation():
    tree = {"weight": jnp.array([1.0, 2.0]), "name": "leaf"}
    anchor = {"weight": jnp.array([0.0, 0.0]), "name": "anchor"}

    mixed = mxft.mixout_tree(
        tree,
        anchor,
        key=jax.random.PRNGKey(0),
        p=0.5,
        inference=True,
    )

    assert jnp.array_equal(mixed["weight"], tree["weight"])
    assert mixed["name"] == "leaf"
    assert_prng_free_jaxpr(
        lambda weight, key: mxft.mixout_tree(
            {"weight": weight},
            {"weight": jnp.zeros_like(weight)},
            key=key,
            p=0.5,
            inference=True,
        )["weight"],
        tree["weight"],
        jax.random.PRNGKey(0),
    )
    with pytest.raises(ValueError, match="0 <= p < 1"):
        mxft.mixout_leaf(
            jnp.array([1.0]),
            jnp.array([0.0]),
            key=jax.random.PRNGKey(0),
            p=1.0,
        )


def test_feature_distillation_stops_teacher_gradient():
    student = jnp.array([[1.0, 2.0]])
    teacher = jnp.array([[2.0, 4.0]])

    grad_teacher = jax.grad(
        lambda teacher_features: mxft.feature_distillation_loss(
            student,
            teacher_features,
        )
    )(teacher)

    assert jnp.array_equal(grad_teacher, jnp.zeros_like(teacher))


def test_feature_distillation_dense_preset_and_scaling():
    config = mxft.FeatureDistillationConfig.dense(normalize_features=False)
    student = jnp.array([[1.0, 2.0]])
    teacher = jnp.array([[2.0, 4.0]])

    loss = mxft.feature_distillation_loss(
        student,
        teacher,
        config=config,
        coefficient=0.5,
    )

    assert config.layers == ("25%", "50%", "75%", "100%")
    assert loss == jnp.asarray(1.25)


def test_select_feature_taps_from_mapping_by_name_and_percentage():
    taps = {
        "early": jnp.array([1.0]),
        "middle": jnp.array([2.0]),
        "late": jnp.array([3.0]),
    }

    selected = mxft.select_feature_taps(taps, ("middle", "100%"))

    assert jnp.array_equal(selected[0], jnp.array([2.0]))
    assert jnp.array_equal(selected[1], jnp.array([3.0]))


def test_select_feature_taps_from_sequence_by_index_and_percentage():
    taps = (
        jnp.array([1.0]),
        jnp.array([2.0]),
        jnp.array([3.0]),
    )

    selected = mxft.select_feature_taps(taps, ("1", "100%"))

    assert jnp.array_equal(selected[0], jnp.array([2.0]))
    assert jnp.array_equal(selected[1], jnp.array([3.0]))


def test_feature_distillation_from_taps_stops_teacher_gradient():
    student = {
        "early": jnp.array([[1.0, 2.0]]),
        "late": jnp.array([[2.0, 4.0]]),
    }
    config = mxft.FeatureDistillationConfig(
        layers=("early", "late"),
        normalize_features=False,
    )

    grad_early, grad_late = jax.grad(
        lambda early, late: mxft.feature_distillation_loss_from_taps(
            student,
            {"early": early, "late": late},
            config=config,
        ),
        argnums=(0, 1),
    )(
        jnp.array([[2.0, 4.0]]),
        jnp.array([[4.0, 8.0]]),
    )

    assert jnp.array_equal(grad_early, jnp.zeros_like(grad_early))
    assert jnp.array_equal(grad_late, jnp.zeros_like(grad_late))


def test_feature_distillation_from_taps_aggregates_selected_layers():
    config = mxft.FeatureDistillationConfig(
        layers=("early", "late"),
        normalize_features=False,
    )
    loss = mxft.feature_distillation_loss_from_taps(
        {
            "early": jnp.array([0.0]),
            "late": jnp.array([0.0]),
        },
        {
            "early": jnp.array([1.0]),
            "late": jnp.array([3.0]),
        },
        config=config,
    )

    assert loss == jnp.asarray(5.0)


def test_delta_attention_loss_matches_reference_channel_formula():
    student = {
        "layer": jnp.asarray([[[[1.0, 2.0], [3.0, 4.0]], [[2.0, 2.0], [2.0, 2.0]]]])
    }
    teacher = {"layer": jnp.zeros((1, 2, 2, 2), dtype=jnp.float32)}
    attention = {"layer": jnp.asarray([0.25, 0.75], dtype=jnp.float32)}

    loss = mxft.delta_attention_loss(
        student,
        teacher,
        attention,
        config=mxft.DELTAAttentionConfig(layers=("layer",)),
    )

    assert jnp.allclose(loss, jnp.asarray(4.875))


def test_delta_attention_loss_stops_teacher_gradient():
    student = jnp.ones((1, 1, 2, 2), dtype=jnp.float32)
    teacher = jnp.zeros((1, 1, 2, 2), dtype=jnp.float32)
    attention = jnp.ones((1,), dtype=jnp.float32)

    grad_teacher = jax.grad(
        lambda teacher_features: mxft.delta_attention_loss(
            student,
            teacher_features,
            attention,
        )
    )(teacher)

    assert jnp.array_equal(grad_teacher, jnp.zeros_like(teacher))
    assert (
        mxft.delta_attention_aux_loss_spec().registry_key
        == "meristax.delta_attention_loss"
    )


def test_select_feature_taps_errors_are_clear():
    with pytest.raises(ValueError, match="empty"):
        mxft.select_feature_taps({}, ("50%",))
    with pytest.raises(ValueError, match="requires named taps"):
        mxft.select_feature_taps((jnp.array([1.0]),), ("late",))
    with pytest.raises(ValueError, match="Percentage"):
        mxft.select_feature_taps({"early": jnp.array([1.0])}, ("0%",))
    with pytest.raises(ValueError, match="not found"):
        mxft.select_feature_taps({"early": jnp.array([1.0])}, ("late",))


def test_regularizers_read_heads_adapters_and_buffers_from_the_tagger():
    model = {
        "backbone": jnp.array([2.0]),
        "out": jnp.array([3.0, 4.0]),
        "constant": jnp.array([7.0]),
    }
    reference = {
        "backbone": jnp.array([1.0]),
        "out": jnp.array([0.0, 0.0]),
        "constant": jnp.array([0.0]),
    }

    def tagger_adding(extra):
        def tagger(path, leaf):
            return mxft.canonical_tags_for_path(path, leaf) | extra.get(path[0], set())

        return tagger

    loss = mxft.l2_sp_loss(
        model,
        reference,
        config=mxft.L2SPConfig(alpha=0.2, beta=0.4),
        tagger=tagger_adding({"out": {"head"}, "constant": {"buffer"}}),
    )
    adapter_loss = mxft.adapter_norm_loss(
        model,
        reduction="sum",
        tagger=tagger_adding({"backbone": {"lora"}, "constant": {"buffer", "lora"}}),
    )

    # alpha / 2 * 1**2 for the backbone plus beta / 2 * 5**2 for the new head.
    assert jnp.allclose(loss, jnp.asarray(5.1))
    # The buffer carries the adapter tag too but is never trained.
    assert jnp.allclose(adapter_loss, jnp.asarray(4.0))


class _DeclaresTags(eqx.Module):
    backbone: jax.Array
    out: jax.Array
    constant: jax.Array

    def parameter_tags(self, path, leaf):
        extra = {"backbone": {"lora"}, "out": {"head"}, "constant": {"buffer"}}
        return mxft.canonical_tags_for_path(path, leaf) | extra[path[0]]


def test_regularizers_use_the_tagger_a_model_declares_and_skip_its_buffers():
    model = _DeclaresTags(jnp.array([2.0]), jnp.array([3.0, 4.0]), jnp.array([7.0]))
    reference = _DeclaresTags(jnp.array([1.0]), jnp.zeros(2), jnp.zeros(1))
    fisher = _DeclaresTags(jnp.array([2.0]), jnp.ones(2), jnp.ones(1))

    l2_sp = mxft.l2_sp_loss(
        model, reference, config=mxft.L2SPConfig(alpha=0.2, beta=0.4)
    )
    adapter = mxft.adapter_norm_loss(model, reduction="sum")
    ewc = mxft.ewc_loss(model, reference, fisher)

    # Only the head is penalized, as new: beta / 2 * 5**2.
    assert jnp.allclose(l2_sp, jnp.asarray(5.0))
    # The LoRA-tagged backbone: 2**2.
    assert jnp.allclose(adapter, jnp.asarray(4.0))
    # 2 * 1**2 for the backbone plus 3**2 + 4**2 for the head; the buffer, which
    # would add 7**2, is left out.
    assert jnp.allclose(ewc, jnp.asarray(27.0))


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16, jnp.float32])
def test_cosine_distillation_handles_large_features(dtype):
    teacher = jnp.array([256, 0], dtype)
    value, grad = jax.jit(
        jax.value_and_grad(
            lambda x: mxft.feature_distillation_loss(x, teacher, metric="cosine")
        )
    )(jnp.full_like(teacher, 256))
    assert jnp.allclose(value, 1 - 2**-0.5, atol=0.005)
    expected = 2**-0.5 / 512 * jnp.array([-1, 1])
    assert jnp.allclose(grad.astype(jnp.float32), expected, rtol=0.02)


def test_cosine_distillation_has_defined_gradient_at_zero():
    teacher = jnp.array([1.0, 0.0])
    _, grad = jax.value_and_grad(
        lambda x: mxft.feature_distillation_loss(
            x, teacher, metric="cosine", normalize_features=False
        )
    )(jnp.zeros_like(teacher))
    assert jnp.allclose(grad, -teacher / 1e-12)
