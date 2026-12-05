"""Integration coverage of stable fine-tuning strategies on production models."""

from dataclasses import replace
from functools import partial
from typing import get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import equimo.finetune as eqft
from cases.finetune_cases import (
    FINETUNE_MODE_CASES,
    PEFT_CASES,
    build_model_invocation,
)
from cases.model_cases import MODEL_CASES, extract_features
from equimo.finetune.peft.base import get_path
from equimo.finetune.config import TrainableMode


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
    key = jr.PRNGKey(70)
    invocation = build_model_invocation(case.model_name, key)
    model = case.adapt(invocation.model, key)
    plan = eqft.prepare_finetune(model, trainable=case.spec)
    combined = plan.combine(plan.trainable)

    assert jax.tree.structure(combined) == jax.tree.structure(model)
    assert eqx.tree_equal(combined, model)
    assert plan.report.total_params > 0
    if case.mode == "frozen":
        assert plan.report.trainable_params == 0
    else:
        assert plan.report.trainable_params > 0


@pytest.mark.parametrize(
    "model_name",
    ("vit", "convnext", "ast", "text_transformer_encoder", "tabpfn", "t0"),
)
def test_real_model_full_finetune_combination_is_jittable(model_name):
    invocation = build_model_invocation(model_name, jr.PRNGKey(71))
    plan = eqft.prepare_finetune(
        invocation.model,
        trainable=eqft.TrainableSpec(mode="full"),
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
    assert {case.config_type for case in PEFT_CASES} == set(get_args(eqft.PEFTConfig))


@pytest.mark.parametrize(
    "case",
    PEFT_CASES,
    ids=lambda case: case.config_type.__name__,
)
def test_peft_config_applies_to_and_partitions_a_real_vit(case):
    key = jr.PRNGKey(72)
    invocation = build_model_invocation("vit", key)
    adapted = case.apply(invocation.model, case.config, key)
    plan = eqft.prepare_finetune(
        adapted,
        trainable=eqft.TrainableSpec(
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


def _with_lora_dropout_on_every_linear(model, key):
    def is_linear_weight(path, leaf):
        del leaf
        # eqx.nn.Sequential calls its layers without the mode, so linears in
        # one (PartialFormer's qa_proj, Swin's cpb_mlp) cannot carry dropout.
        in_sequential = len(path) >= 4 and isinstance(
            get_path(model, path[:-3]), eqx.nn.Sequential
        )
        return (
            path[-1] == "weight"
            and isinstance(get_path(model, path[:-1]), eqx.nn.Linear)
            and not in_sequential
        )

    adapted = eqft.apply_lora(
        model,
        eqft.LoRAConfig(
            rank=2, dropout=0.5, target=eqft.TargetSpec(predicate=is_linear_weight)
        ),
        key=key,
    )
    # Nonzero updates, so dropout on the low-rank input changes outputs.
    return jax.tree.map(
        lambda node: (
            eqx.tree_at(lambda m: m.lora_B, node, jnp.full_like(node.lora_B, 0.1))
            if isinstance(node, eqft.LoRALinear)
            else node
        ),
        adapted,
        is_leaf=lambda node: isinstance(node, eqft.LoRALinear),
    )


@pytest.mark.parametrize(
    "case",
    [case for case in MODEL_CASES if case.registry_name != "sam3"],
    ids=lambda case: case.registry_name,
)
def test_lora_dropout_reaches_every_linear_a_model_calls_in_training(case):
    invocation = case.build(jr.PRNGKey(73))
    model = _with_lora_dropout_on_every_linear(
        _with_linear_head(invocation.model, invocation), jr.PRNGKey(74)
    )

    def train(key):
        # A wrapper its host calls without a key raises here.
        output = model(*invocation.args, key=key, inference=False, **invocation.kwargs)
        leaves = jax.tree.leaves(eqx.filter(output, eqx.is_inexact_array))
        return jnp.concatenate([jnp.ravel(leaf) for leaf in leaves])

    first = train(jr.PRNGKey(1))

    assert not jnp.allclose(first, train(jr.PRNGKey(2)))
    assert jnp.array_equal(first, train(jr.PRNGKey(1)))


@pytest.mark.parametrize(
    "apply",
    (
        partial(eqft.apply_adapters, config=eqft.AdapterConfig(bottleneck=2)),
        partial(
            eqft.apply_adapters,
            config=eqft.AdapterConfig(bottleneck=2, placement="parallel"),
        ),
        partial(eqft.apply_adaptformer, config=eqft.AdaptFormerConfig(bottleneck=2)),
    ),
    ids=("serial", "parallel", "adaptformer"),
)
def test_adapter_blocks_evaluate_a_real_vit_without_a_key(apply):
    invocation = build_model_invocation("vit", jr.PRNGKey(76))
    adapted = apply(invocation.model, key=jr.PRNGKey(77))

    def evaluate(model):
        return model(*invocation.args, inference=True, **invocation.kwargs)

    # Adapters start with a zero up-projection, so they add nothing yet.
    assert jnp.allclose(evaluate(adapted), evaluate(invocation.model), atol=1e-6)
