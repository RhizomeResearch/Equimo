"""Model surgery preserves nested PyTree paths and excluded subtrees."""

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as eqft
from meristax.core.layers.dropout import DropPath, DropPathAdd


@pytest.mark.parametrize(
    ("layer_type", "setter"),
    (
        (eqx.nn.Dropout, eqft.set_dropout_rate),
        (DropPath, eqft.set_stochastic_depth_rate),
        (DropPathAdd, eqft.set_stochastic_depth_rate),
    ),
)
def test_probability_surgery_preserves_excluded_nested_subtree(layer_type, setter):
    model = {
        "encoder": (eqx.nn.Sequential([layer_type(0.2)]),),
        "head": {"dropout": layer_type(0.5)},
    }

    updated = setter(model, 0.4, exclude=("head",))

    assert updated["encoder"][0].layers[0].p == 0.4
    assert updated["head"]["dropout"].p == 0.5
    assert model["encoder"][0].layers[0].p == 0.2
    assert isinstance(updated["encoder"], tuple)
    assert isinstance(updated["encoder"][0].layers[0], layer_type)


_DROPOUT_WRAPPERS = {
    "lora": lambda m, rate: eqft.apply_lora(
        m,
        eqft.LoRAConfig(
            rank=2, dropout=rate, target=eqft.TargetSpec(predicate=eqft.is_linear)
        ),
        key=jr.PRNGKey(1),
    ),
    "dora": lambda m, rate: eqft.apply_dora(
        m,
        eqft.DoRAConfig(
            rank=2, dropout=rate, target=eqft.TargetSpec(predicate=eqft.is_linear)
        ),
        key=jr.PRNGKey(1),
    ),
}


@pytest.mark.parametrize("apply", _DROPOUT_WRAPPERS.values(), ids=_DROPOUT_WRAPPERS)
def test_disable_dropout_lets_hosts_that_drop_the_mode_evaluate_peft_wrappers(apply):
    # eqx.nn.MLP calls its layers without a key or mode.
    mlp = eqx.nn.MLP(4, 2, 8, 2, key=jr.PRNGKey(0))
    model = apply(mlp, 0.1)
    x = jnp.linspace(-1.0, 1.0, 4)

    evaluated = eqft.disable_dropout(model)

    with pytest.raises(ValueError, match="did not forward key"):
        model(x)
    assert jnp.allclose(evaluated(x), eqft.merge_peft(model)(x), atol=1e-5)
    assert eqx.tree_equal(evaluated, apply(mlp, 0.0))


# Every fine-tuning module with a dropout rate, and how to read that rate.
_DROPOUT_MODULES = {
    "mlp_head": (
        lambda: eqft.MLPHead(4, 2, key=jr.PRNGKey(0), dropout=0.1),
        lambda m: m.dropout,
    ),
    "attention_pooling_head": (
        lambda: eqft.AttentionPoolingClassifierHead(
            4, 2, key=jr.PRNGKey(0), embed_dim=4, num_heads=1, dropout=0.1
        ),
        lambda m: m.dropout,
    ),
    "dense_feature_adapter": (
        lambda: eqft.DenseFeatureAdapter(4, 2, key=jr.PRNGKey(0), dropout=0.1),
        lambda m: m.dropout,
    ),
    "bottleneck_adapter": (
        lambda: eqft.BottleneckAdapter(4, 2, key=jr.PRNGKey(0), dropout=0.1),
        lambda m: m.dropout,
    ),
    "adapter_fusion": (
        lambda: eqft.AdapterFusion(4, 2, key=jr.PRNGKey(0), dropout=0.1),
        lambda m: m.dropout,
    ),
    "prefix": (
        lambda: eqft.PrefixAttention(
            eqx.nn.Identity(), jnp.zeros((2, 1, 1, 4)), prefix_dropout=0.1
        ),
        lambda m: m.prefix_dropout,
    ),
    "prompt": (
        lambda: eqft.PromptedModel(
            eqx.nn.Identity(),
            (jnp.zeros((1, 4)),),
            eqft.VPTShallowConfig(num_tokens=1, prompt_dropout=0.1),
        ),
        lambda m: m.config.prompt_dropout,
    ),
}


@pytest.mark.parametrize(
    ("build", "rate_of"), _DROPOUT_MODULES.values(), ids=_DROPOUT_MODULES
)
def test_set_dropout_rate_reaches_every_finetuning_dropout(build, rate_of):
    model = {"encoder": build(), "head": build()}

    updated = eqft.set_dropout_rate(model, 0.3, exclude=("head",))

    assert rate_of(updated["encoder"]) == 0.3
    assert rate_of(updated["head"]) == 0.1
    assert rate_of(eqft.disable_dropout(model)["encoder"]) == 0.0


@pytest.mark.parametrize("apply", _DROPOUT_WRAPPERS.values(), ids=_DROPOUT_WRAPPERS)
def test_set_dropout_rate_sets_peft_wrapper_dropout_outside_the_exclusion(apply):
    model = {
        "encoder": apply(eqx.nn.MLP(4, 2, 8, 1, key=jr.PRNGKey(0)), 0.1),
        "head": apply(eqx.nn.MLP(2, 2, 8, 1, key=jr.PRNGKey(2)), 0.1),
    }

    updated = eqft.set_dropout_rate(model, 0.3, exclude=("head",))

    assert [layer.dropout for layer in updated["encoder"].layers] == [0.3, 0.3]
    assert [layer.dropout for layer in updated["head"].layers] == [0.1, 0.1]
    assert [layer.dropout for layer in model["encoder"].layers] == [0.1, 0.1]
