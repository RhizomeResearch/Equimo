"""Cross-method PEFT invariant smoke tests."""

from __future__ import annotations

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import pytest

import equimo.finetune as eqft
from equimo.core.parameters import buffer_mask

from fixtures import flat_graph_tagger


@pytest.mark.parametrize(
    "apply",
    [
        pytest.param(
            partial(
                eqft.apply_lora,
                config=eqft.LoRAConfig(
                    rank=2, target=eqft.TargetSpec(tags_any=("attention.proj",))
                ),
                key=jr.PRNGKey(0),
            ),
            id="lora",
        ),
        pytest.param(
            partial(
                eqft.apply_dora,
                config=eqft.DoRAConfig(
                    rank=2, target=eqft.TargetSpec(tags_any=("attention.proj",))
                ),
                key=jr.PRNGKey(0),
            ),
            id="dora",
        ),
        pytest.param(
            partial(
                eqft.apply_adapters,
                config=eqft.AdapterConfig(bottleneck=2),
                key=jr.PRNGKey(0),
            ),
            id="adapters",
        ),
        pytest.param(
            partial(
                eqft.apply_prompts,
                config=eqft.PromptConfig(num_tokens=2),
                key=jr.PRNGKey(0),
            ),
            id="prompts",
        ),
        pytest.param(
            partial(
                eqft.apply_prefixes,
                config=eqft.PrefixConfig(num_prefix_tokens=2),
                key=jr.PRNGKey(0),
            ),
            id="prefixes",
        ),
        pytest.param(
            partial(
                eqft.apply_scale_shift,
                config=eqft.ScaleShiftConfig(
                    target=eqft.TargetSpec(include=("*.norm",))
                ),
            ),
            id="scale_shift",
        ),
        pytest.param(
            partial(
                eqft.apply_ia3,
                config=eqft.IA3Config(
                    target=eqft.TargetSpec(tags_any=("attention.proj",))
                ),
            ),
            id="ia3",
        ),
        pytest.param(
            partial(
                eqft.apply_vera,
                config=eqft.VeRAConfig(
                    rank=3, target=eqft.TargetSpec(tags_any=("attention.proj",))
                ),
                key=jr.PRNGKey(0),
            ),
            id="vera",
        ),
    ],
)
def test_peft_wrappers_filter_jit_and_vmap(apply, tiny_vision_transformer):
    model = apply(tiny_vision_transformer)
    x = jnp.ones((2, 3), dtype=jnp.float32)

    y_jit = eqx.filter_jit(model)(x)
    y_batch = jax.vmap(model)(jnp.stack([x, x]))

    assert y_jit.shape == (2,)
    assert y_batch.shape == (2, 2)


_PROJ = eqft.TargetSpec(tags_any=("attention.proj",))


@pytest.mark.parametrize(
    "apply",
    [
        pytest.param(
            partial(
                eqft.apply_lora,
                config=eqft.LoRAConfig(rank=2, target=_PROJ),
                key=jr.PRNGKey(0),
            ),
            id="lora",
        ),
        pytest.param(
            partial(
                eqft.apply_adalora,
                config=eqft.AdaLoRAConfig(rank=2, target=_PROJ),
                key=jr.PRNGKey(0),
            ),
            id="adalora",
        ),
        pytest.param(
            partial(
                eqft.apply_lora_fa,
                config=eqft.LoRAFAConfig(rank=2, target=_PROJ),
                key=jr.PRNGKey(0),
            ),
            id="lora_fa",
        ),
        pytest.param(
            partial(
                eqft.apply_randlora,
                config=eqft.RandLoRAConfig(rank=1, basis_count=2, target=_PROJ),
                key=jr.PRNGKey(0),
            ),
            id="randlora",
        ),
        pytest.param(
            partial(
                eqft.apply_fourierft,
                config=eqft.FourierFTConfig(num_coefficients=2, target=_PROJ),
                key=jr.PRNGKey(0),
            ),
            id="fourierft",
        ),
        pytest.param(
            partial(
                eqft.apply_dora,
                config=eqft.DoRAConfig(rank=2, target=_PROJ),
                key=jr.PRNGKey(0),
            ),
            id="dora",
        ),
        pytest.param(
            partial(
                eqft.apply_vera,
                config=eqft.VeRAConfig(rank=3, target=_PROJ),
                key=jr.PRNGKey(0),
            ),
            id="vera",
        ),
        pytest.param(
            partial(eqft.apply_ia3, config=eqft.IA3Config(target=_PROJ)),
            id="ia3",
        ),
        pytest.param(
            partial(
                eqft.apply_orthogonal_adapters,
                config=eqft.OrthogonalAdapterConfig(target=_PROJ),
            ),
            id="orthogonal",
        ),
        pytest.param(
            partial(
                eqft.apply_scale_shift,
                config=eqft.ScaleShiftConfig(
                    target=eqft.TargetSpec(include=("*.norm",))
                ),
            ),
            id="scale_shift",
        ),
        pytest.param(
            partial(
                eqft.apply_adapters,
                config=eqft.AdapterConfig(bottleneck=2),
                key=jr.PRNGKey(0),
            ),
            id="adapters",
        ),
    ],
)
def test_applying_a_method_twice_wraps_each_module_once(apply, tiny_vision_transformer):
    once = apply(tiny_vision_transformer)
    twice = apply(once)

    assert jtu.tree_structure(once) == jtu.tree_structure(twice)
    assert jax.tree.all(
        jax.tree.map(
            lambda a, b: bool(jnp.array_equal(a, b)),
            eqx.filter(once, eqx.is_array),
            eqx.filter(twice, eqx.is_array),
        )
    )


@pytest.mark.parametrize(
    ("apply", "buffer_names"),
    [
        pytest.param(
            partial(eqft.apply_vera, config=eqft.VeRAConfig(rank=3, target=_PROJ)),
            {"vera_A", "vera_B"},
            id="vera",
        ),
        pytest.param(
            partial(eqft.apply_lora_fa, config=eqft.LoRAFAConfig(rank=2, alpha=4.0)),
            {"frozen_A", "correction_matrix"},
            id="lora_fa",
        ),
        pytest.param(
            partial(
                eqft.apply_lora_fa,
                config=eqft.LoRAFAConfig(rank=2, alpha=4.0, custom_vjp=False),
            ),
            {"frozen_A", "correction_matrix"},
            id="lora_fa_autodiff",
        ),
        pytest.param(
            partial(
                eqft.apply_randlora,
                config=eqft.RandLoRAConfig(rank=1, basis_count=2, target=_PROJ),
            ),
            {"random_A", "random_B"},
            id="randlora",
        ),
        pytest.param(
            partial(eqft.apply_lora, config=eqft.PiSSAConfig(rank=2, target=_PROJ)),
            {"base_weight_delta"},
            id="pissa",
        ),
        pytest.param(
            partial(
                eqft.apply_adaptformer, config=eqft.AdaptFormerConfig.paper_chen2022()
            ),
            {"scale"},
            id="adaptformer_fixed_scale",
        ),
    ],
)
def test_peft_buffers_get_no_gradient_and_are_never_trained(
    apply, buffer_names, tiny_vision_transformer
):
    # Offset every array so that no zero initialization hides a gradient path.
    model = jax.tree.map(
        lambda leaf: leaf + 0.1 if eqx.is_inexact_array(leaf) else leaf,
        apply(tiny_vision_transformer, key=jr.PRNGKey(0)),
    )
    buffers = buffer_mask(model)
    assert {
        path[-1].name
        for path, is_buffer in jtu.tree_leaves_with_path(buffers)
        if is_buffer
    } == buffer_names

    grads = eqx.filter_grad(lambda m: jnp.sum(m(jnp.ones((2, 3)))))(model)
    plan = eqft.prepare_finetune(model, trainable=eqft.TrainableSpec(mode="full"))

    def leaks(is_buffer, grad, trainable):
        if not is_buffer:
            return False
        return trainable is not None or (grad is not None and bool(jnp.any(grad)))

    leaked = jtu.tree_map(leaks, buffers, grads, plan.trainable)
    assert not [
        jtu.keystr(path) for path, leak in jtu.tree_leaves_with_path(leaked) if leak
    ]


_QKV = eqft.TargetSpec(tags_any=("attention.qkv",))
_FC2 = eqft.TargetSpec(tags_any=("mlp.fc2",))
# blocks.1.attn.qkv holds a buffer weight and blocks.0.mlp.fc2 a buffer bias.
_QKV_LAYERS = ("blocks.0.attn.qkv", "blocks.1.attn.qkv")
# IA3 and scale/shift rewrite biases too, so they skip blocks.0.mlp.fc2.
_FC2_LAYERS = ("blocks.1.mlp.fc2", "blocks.0.mlp.fc2")


@pytest.mark.parametrize(
    ("apply", "target", "wrapper"),
    [
        pytest.param(
            lambda model, target, tagger: eqft.apply_lora(
                model,
                eqft.LoRAConfig(rank=2, target=target),
                key=jr.PRNGKey(0),
                tagger=tagger,
            ),
            _QKV,
            eqft.LoRAMergedLinear,
            id="lora",
        ),
        pytest.param(
            lambda model, target, tagger: eqft.apply_dora(
                model,
                eqft.DoRAConfig(rank=2, target=target),
                key=jr.PRNGKey(0),
                tagger=tagger,
            ),
            _QKV,
            eqft.DoRAMergedLinear,
            id="dora",
        ),
        pytest.param(
            lambda model, target, tagger: eqft.apply_vera(
                model,
                eqft.VeRAConfig(rank=2, target=target),
                key=jr.PRNGKey(0),
                tagger=tagger,
            ),
            _QKV,
            eqft.VeRALinear,
            id="vera",
        ),
        pytest.param(
            lambda model, target, tagger: eqft.apply_orthogonal_adapters(
                model, eqft.OrthogonalAdapterConfig(target=target), tagger=tagger
            ),
            _QKV,
            eqft.OrthogonalLinear,
            id="orthogonal",
        ),
        pytest.param(
            lambda model, target, tagger: eqft.apply_ia3(
                model, eqft.IA3Config(target=target), tagger=tagger
            ),
            _FC2,
            eqft.IA3Linear,
            id="ia3",
        ),
        pytest.param(
            lambda model, target, tagger: eqft.apply_scale_shift(
                model, eqft.ScaleShiftConfig(target=target), tagger=tagger
            ),
            _FC2,
            eqft.ScaleShiftWrapper,
            id="scale_shift",
        ),
    ],
)
def test_peft_methods_never_wrap_modules_with_tagger_buffers(
    apply, target, wrapper, flat_graph_model
):
    model = apply(flat_graph_model, target, flat_graph_tagger)
    wrapped, kept = _QKV_LAYERS if target is _QKV else _FC2_LAYERS

    assert type(model.modules[wrapped]) is wrapper
    assert type(model.modules[kept]) is eqx.nn.Linear


def test_peft_target_of_only_buffer_modules_raises(flat_graph_model):
    target = eqft.TargetSpec(tags_all=("attention.qkv", "block.1"))

    with pytest.raises(ValueError, match="weight leaves are buffers"):
        eqft.apply_lora(
            flat_graph_model,
            eqft.LoRAConfig(target=target),
            key=jr.PRNGKey(0),
            tagger=flat_graph_tagger,
        )


def test_peft_targets_skip_loose_arrays_carrying_layer_tags(flat_graph_model):
    def tagger(path, leaf):
        extra = {"attention.proj"} if path[0] == "shared_params" else set()
        return flat_graph_tagger(path, leaf) | extra

    for apply in (
        partial(eqft.apply_lora, key=jr.PRNGKey(0)),
        eqft.apply_orthogonal_adapters,
    ):
        model = apply(flat_graph_model, tagger=tagger)

        assert model.shared_params["gain"] is flat_graph_model.shared_params["gain"]


def test_merged_qkv_wrapper_is_chosen_from_tags_and_from_paths(
    flat_graph_model, tiny_vision_transformer
):
    flat = eqft.apply_lora(
        flat_graph_model,
        eqft.LoRAConfig(rank=2, target=_QKV),
        key=jr.PRNGKey(0),
        tagger=flat_graph_tagger,
    )
    nested = eqft.apply_lora(
        tiny_vision_transformer,
        eqft.LoRAConfig(rank=2, target=_QKV),
        key=jr.PRNGKey(0),
    )

    assert type(flat.modules["blocks.0.attn.qkv"]) is eqft.LoRAMergedLinear
    assert type(nested.blocks[0].attn.qkv) is eqft.LoRAMergedLinear
