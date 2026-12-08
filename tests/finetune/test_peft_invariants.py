"""Cross-method PEFT invariant smoke tests."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import pytest

import meristax.finetune as mxft
from meristax.core.layers._apply import _apply_linear
from meristax.core.parameters import buffer_mask
from meristax.finetune.peft.base import get_path

from cases.finetune_cases import build_model_invocation
from finetune.fixtures import FLAT_GRAPH_BUFFERS, flat_graph_tagger


@pytest.mark.parametrize(
    "apply",
    [
        pytest.param(
            partial(
                mxft.apply_lora,
                config=mxft.LoRAConfig(
                    rank=2, target=mxft.TargetSpec(tags_any=("attention.proj",))
                ),
                key=jr.PRNGKey(0),
            ),
            id="lora",
        ),
        pytest.param(
            partial(
                mxft.apply_dora,
                config=mxft.DoRAConfig(
                    rank=2, target=mxft.TargetSpec(tags_any=("attention.proj",))
                ),
                key=jr.PRNGKey(0),
            ),
            id="dora",
        ),
        pytest.param(
            partial(
                mxft.apply_adapters,
                config=mxft.AdapterConfig(bottleneck=2),
                key=jr.PRNGKey(0),
            ),
            id="adapters",
        ),
        pytest.param(
            partial(
                mxft.apply_prompts,
                config=mxft.PromptConfig(num_tokens=2),
                key=jr.PRNGKey(0),
            ),
            id="prompts",
        ),
        pytest.param(
            partial(
                mxft.apply_prefixes,
                config=mxft.PrefixConfig(num_prefix_tokens=2),
                key=jr.PRNGKey(0),
            ),
            id="prefixes",
        ),
        pytest.param(
            partial(
                mxft.apply_scale_shift,
                config=mxft.ScaleShiftConfig(
                    target=mxft.TargetSpec(include=("*.norm",))
                ),
            ),
            id="scale_shift",
        ),
        pytest.param(
            partial(
                mxft.apply_ia3,
                config=mxft.IA3Config(
                    target=mxft.TargetSpec(tags_any=("attention.proj",))
                ),
            ),
            id="ia3",
        ),
        pytest.param(
            partial(
                mxft.apply_vera,
                config=mxft.VeRAConfig(
                    rank=3, target=mxft.TargetSpec(tags_any=("attention.proj",))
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


_PROJ = mxft.TargetSpec(tags_any=("attention.proj",))


@pytest.mark.parametrize(
    "apply",
    [
        pytest.param(
            partial(
                mxft.apply_lora,
                config=mxft.LoRAConfig(rank=2, target=_PROJ),
                key=jr.PRNGKey(0),
            ),
            id="lora",
        ),
        pytest.param(
            partial(
                mxft.apply_adalora,
                config=mxft.AdaLoRAConfig(rank=2, target=_PROJ),
                key=jr.PRNGKey(0),
            ),
            id="adalora",
        ),
        pytest.param(
            partial(
                mxft.apply_lora_fa,
                config=mxft.LoRAFAConfig(rank=2, target=_PROJ),
                key=jr.PRNGKey(0),
            ),
            id="lora_fa",
        ),
        pytest.param(
            partial(
                mxft.apply_randlora,
                config=mxft.RandLoRAConfig(rank=1, basis_count=2, target=_PROJ),
                key=jr.PRNGKey(0),
            ),
            id="randlora",
        ),
        pytest.param(
            partial(
                mxft.apply_fourierft,
                config=mxft.FourierFTConfig(num_coefficients=2, target=_PROJ),
                key=jr.PRNGKey(0),
            ),
            id="fourierft",
        ),
        pytest.param(
            partial(
                mxft.apply_dora,
                config=mxft.DoRAConfig(rank=2, target=_PROJ),
                key=jr.PRNGKey(0),
            ),
            id="dora",
        ),
        pytest.param(
            partial(
                mxft.apply_vera,
                config=mxft.VeRAConfig(rank=3, target=_PROJ),
                key=jr.PRNGKey(0),
            ),
            id="vera",
        ),
        pytest.param(
            partial(mxft.apply_ia3, config=mxft.IA3Config(target=_PROJ)),
            id="ia3",
        ),
        pytest.param(
            partial(
                mxft.apply_orthogonal_adapters,
                config=mxft.OrthogonalAdapterConfig(target=_PROJ),
            ),
            id="orthogonal",
        ),
        pytest.param(
            partial(
                mxft.apply_scale_shift,
                config=mxft.ScaleShiftConfig(
                    target=mxft.TargetSpec(include=("*.norm",))
                ),
            ),
            id="scale_shift",
        ),
        pytest.param(
            partial(
                mxft.apply_adapters,
                config=mxft.AdapterConfig(bottleneck=2),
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
            partial(mxft.apply_vera, config=mxft.VeRAConfig(rank=3, target=_PROJ)),
            {"vera_A", "vera_B"},
            id="vera",
        ),
        pytest.param(
            partial(mxft.apply_lora_fa, config=mxft.LoRAFAConfig(rank=2, alpha=4.0)),
            {"frozen_A", "correction_matrix"},
            id="lora_fa",
        ),
        pytest.param(
            partial(
                mxft.apply_lora_fa,
                config=mxft.LoRAFAConfig(rank=2, alpha=4.0, custom_vjp=False),
            ),
            {"frozen_A", "correction_matrix"},
            id="lora_fa_autodiff",
        ),
        pytest.param(
            partial(
                mxft.apply_randlora,
                config=mxft.RandLoRAConfig(rank=1, basis_count=2, target=_PROJ),
            ),
            {"random_A", "random_B"},
            id="randlora",
        ),
        pytest.param(
            partial(mxft.apply_lora, config=mxft.PiSSAConfig(rank=2, target=_PROJ)),
            {"base_weight_delta"},
            id="pissa",
        ),
        pytest.param(
            partial(
                mxft.apply_adaptformer, config=mxft.AdaptFormerConfig.paper_chen2022()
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
    plan = mxft.prepare_finetune(model, trainable=mxft.TrainableSpec(mode="full"))

    def leaks(is_buffer, grad, trainable):
        if not is_buffer:
            return False
        return trainable is not None or (grad is not None and bool(jnp.any(grad)))

    leaked = jtu.tree_map(leaks, buffers, grads, plan.trainable)
    assert not [
        jtu.keystr(path) for path, leak in jtu.tree_leaves_with_path(leaked) if leak
    ]


_QKV = mxft.TargetSpec(tags_any=("attention.qkv",))
_FC2 = mxft.TargetSpec(tags_any=("mlp.fc2",))
# blocks.1.attn.qkv holds a buffer weight and blocks.0.mlp.fc2 a buffer bias.
_QKV_LAYERS = ("blocks.0.attn.qkv", "blocks.1.attn.qkv")
# IA3 and scale/shift rewrite biases too, so they skip blocks.0.mlp.fc2.
_FC2_LAYERS = ("blocks.1.mlp.fc2", "blocks.0.mlp.fc2")


@pytest.mark.parametrize(
    ("apply", "target", "wrapper"),
    [
        pytest.param(
            lambda model, target, tagger: mxft.apply_lora(
                model,
                mxft.LoRAConfig(rank=2, target=target),
                key=jr.PRNGKey(0),
                tagger=tagger,
            ),
            _QKV,
            mxft.LoRAMergedLinear,
            id="lora",
        ),
        pytest.param(
            lambda model, target, tagger: mxft.apply_dora(
                model,
                mxft.DoRAConfig(rank=2, target=target),
                key=jr.PRNGKey(0),
                tagger=tagger,
            ),
            _QKV,
            mxft.DoRAMergedLinear,
            id="dora",
        ),
        pytest.param(
            lambda model, target, tagger: mxft.apply_vera(
                model,
                mxft.VeRAConfig(rank=2, target=target),
                key=jr.PRNGKey(0),
                tagger=tagger,
            ),
            _QKV,
            mxft.VeRALinear,
            id="vera",
        ),
        pytest.param(
            lambda model, target, tagger: mxft.apply_orthogonal_adapters(
                model, mxft.OrthogonalAdapterConfig(target=target), tagger=tagger
            ),
            _QKV,
            mxft.OrthogonalLinear,
            id="orthogonal",
        ),
        pytest.param(
            lambda model, target, tagger: mxft.apply_ia3(
                model, mxft.IA3Config(target=target), tagger=tagger
            ),
            _FC2,
            mxft.IA3Linear,
            id="ia3",
        ),
        pytest.param(
            lambda model, target, tagger: mxft.apply_scale_shift(
                model, mxft.ScaleShiftConfig(target=target), tagger=tagger
            ),
            _FC2,
            mxft.ScaleShiftWrapper,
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
    target = mxft.TargetSpec(tags_all=("attention.qkv", "block.1"))

    with pytest.raises(ValueError, match="weight leaves are buffers"):
        mxft.apply_lora(
            flat_graph_model,
            mxft.LoRAConfig(target=target),
            key=jr.PRNGKey(0),
            tagger=flat_graph_tagger,
        )


def test_peft_targets_skip_loose_arrays_carrying_layer_tags(flat_graph_model):
    def tagger(path, leaf):
        extra = {"attention.proj"} if path[0] == "shared_params" else set()
        return flat_graph_tagger(path, leaf) | extra

    for apply in (
        partial(mxft.apply_lora, key=jr.PRNGKey(0)),
        mxft.apply_orthogonal_adapters,
    ):
        model = apply(flat_graph_model, tagger=tagger)

        assert model.shared_params["gain"] is flat_graph_model.shared_params["gain"]


@pytest.mark.parametrize(
    ("apply", "merged_type"),
    (
        (
            lambda model, **kwargs: mxft.apply_lora(
                model, mxft.LoRAConfig(rank=2, target=_QKV), **kwargs
            ),
            mxft.LoRAMergedLinear,
        ),
        (
            lambda model, **kwargs: mxft.apply_dora(
                model, mxft.DoRAConfig(rank=2, target=_QKV), **kwargs
            ),
            mxft.DoRAMergedLinear,
        ),
    ),
    ids=("lora", "dora"),
)
def test_merged_qkv_wrapper_is_chosen_from_tags_and_from_paths(
    apply, merged_type, flat_graph_model, tiny_vision_transformer
):
    flat = apply(flat_graph_model, key=jr.PRNGKey(0), tagger=flat_graph_tagger)
    nested = apply(tiny_vision_transformer, key=jr.PRNGKey(0))

    assert type(flat.modules["blocks.0.attn.qkv"]) is merged_type
    assert type(nested.blocks[0].attn.qkv) is merged_type


def _proj_model(dtype=jnp.float32):
    linear = eqx.nn.Linear(4, 6, key=jr.PRNGKey(1))
    return {"attn": {"proj": jtu.tree_map(lambda a: a.astype(dtype), linear)}}


_LINEAR_WRAPPERS = {
    "lora": lambda m: mxft.apply_lora(
        m, mxft.LoRAConfig(rank=2, target=_PROJ), key=jr.PRNGKey(0)
    ),
    "lora_fa_frozen_A": lambda m: mxft.apply_lora_fa(
        m,
        mxft.LoRAFAConfig(rank=2, gradient_mode="frozen_A", target=_PROJ),
        key=jr.PRNGKey(0),
    ),
    "lora_fa_corrected": lambda m: mxft.apply_lora_fa(
        m, mxft.LoRAFAConfig(rank=2, target=_PROJ), key=jr.PRNGKey(0)
    ),
    "randlora": lambda m: mxft.apply_randlora(
        m, mxft.RandLoRAConfig(target=_PROJ), key=jr.PRNGKey(0)
    ),
    "fourierft": lambda m: mxft.apply_fourierft(
        m, mxft.FourierFTConfig(num_coefficients=4, seed=0, target=_PROJ)
    ),
    "adalora": lambda m: mxft.apply_adalora(
        m, mxft.AdaLoRAConfig(rank=2, target=_PROJ), key=jr.PRNGKey(0)
    ),
    "dora_dense": lambda m: mxft.apply_dora(
        m, mxft.DoRAConfig(rank=2, target=_PROJ), key=jr.PRNGKey(0)
    ),
    "dora_factored": lambda m: mxft.apply_dora(
        m,
        mxft.DoRAConfig(rank=2, norm_impl="factored", target=_PROJ),
        key=jr.PRNGKey(0),
    ),
    "ia3": lambda m: mxft.apply_ia3(m, mxft.IA3Config(target=_PROJ)),
    "vera": lambda m: mxft.apply_vera(
        m, mxft.VeRAConfig(rank=2, target=_PROJ), key=jr.PRNGKey(0)
    ),
    "orthogonal": lambda m: mxft.apply_orthogonal_adapters(
        m, mxft.OrthogonalAdapterConfig(target=_PROJ)
    ),
    "boft": lambda m: mxft.apply_orthogonal_adapters(
        m,
        mxft.OrthogonalAdapterConfig(
            parameterization="butterfly_cayley", block_size=2, target=_PROJ
        ),
    ),
}


def _perturbed(wrapper):
    # Initial adapters are identities; move every array so updates are nonzero.
    leaves, treedef = jtu.tree_flatten(wrapper)
    keys = iter(jr.split(jr.PRNGKey(2), len(leaves)))
    return jtu.tree_unflatten(
        treedef,
        [
            leaf + 0.1 * jr.normal(next(keys), leaf.shape, leaf.dtype)
            if eqx.is_inexact_array(leaf)
            else leaf
            for leaf in leaves
        ],
    )


@pytest.mark.parametrize("name", sorted(_LINEAR_WRAPPERS))
def test_linear_wrappers_keep_activation_dtype_and_call_signature(name):
    wrapper = _perturbed(_LINEAR_WRAPPERS[name](_proj_model())["attn"]["proj"])
    x = jnp.linspace(-1.0, 1.0, 4)

    y32 = wrapper(x)
    y16 = wrapper(x.astype(jnp.float16), key=jr.PRNGKey(3), inference=True)
    params, static = eqx.partition(
        (wrapper, x.astype(jnp.float16)), eqx.is_inexact_array
    )
    grads = jax.grad(
        lambda p: jnp.sum(eqx.combine(p, static)[0](eqx.combine(p, static)[1])).astype(
            jnp.float32
        )
    )(params)

    assert y32.dtype == jnp.float32
    assert y16.dtype == jnp.float16
    assert jnp.allclose(y16.astype(jnp.float32), y32, atol=2e-2, rtol=2e-2)
    assert grads[1].dtype == jnp.float16
    assert all(jnp.all(jnp.isfinite(g)) for g in jtu.tree_leaves(grads))


_BFLOAT16_DENSE_WEIGHTS = {
    "orthogonal_effective": (_LINEAR_WRAPPERS["orthogonal"], "effective_weight"),
    "orthogonal_delta": (_LINEAR_WRAPPERS["orthogonal"], "delta_weight"),
    "boft_effective": (_LINEAR_WRAPPERS["boft"], "effective_weight"),
    "fourierft_delta": (
        lambda m: mxft.apply_fourierft(
            m,
            mxft.FourierFTConfig(
                num_coefficients=4,
                seed=0,
                coefficient_dtype="bfloat16",
                target=_PROJ,
            ),
        ),
        "delta_weight",
    ),
}


@pytest.mark.parametrize(
    ("apply", "method"),
    _BFLOAT16_DENSE_WEIGHTS.values(),
    ids=_BFLOAT16_DENSE_WEIGHTS.keys(),
)
def test_bfloat16_dense_weights_keep_the_adapter_dtype(apply, method):
    wrapper = _perturbed(apply(_proj_model(jnp.bfloat16))["attn"]["proj"])

    assert getattr(wrapper, method)().dtype == jnp.bfloat16


@pytest.mark.parametrize("name", ("dora_dense", "orthogonal", "boft"))
def test_bfloat16_wrappers_are_identities_at_init(name):
    model = _proj_model(jnp.bfloat16)
    wrapper = _LINEAR_WRAPPERS[name](model)["attn"]["proj"]
    x = jnp.linspace(-1.0, 1.0, 4, dtype=jnp.bfloat16)

    y = wrapper(x)

    assert y.dtype == jnp.bfloat16
    assert jnp.allclose(
        y.astype(jnp.float32),
        model["attn"]["proj"](x).astype(jnp.float32),
        rtol=1e-2,
        atol=1e-2,
    )


def test_dora_factored_norm_stays_finite_for_float16_bases():
    # Each row's sum of squares (4 * 300**2) overflows float16; its root does not.
    linear = eqx.nn.Linear(4, 6, key=jr.PRNGKey(1))
    model = {
        "attn": {
            "proj": eqx.tree_at(
                lambda m: (m.weight, m.bias),
                linear,
                (jnp.full((6, 4), 300.0, jnp.float16), jnp.zeros(6, jnp.float16)),
            )
        }
    }
    wrapper = _LINEAR_WRAPPERS["dora_factored"](model)["attn"]["proj"]

    y = wrapper(jnp.full((4,), 1e-3, jnp.float16))

    assert y.dtype == jnp.float16
    assert jnp.allclose(y.astype(jnp.float32), 1.2, rtol=1e-2)


_MERGE_CASES = {
    **_LINEAR_WRAPPERS,
    "scale_shift": lambda m: mxft.apply_scale_shift(
        m, mxft.ScaleShiftConfig(target=_PROJ)
    ),
    "pissa": lambda m: mxft.apply_lora(
        m, mxft.PiSSAConfig(rank=2, target=_PROJ), key=jr.PRNGKey(0)
    ),
}


def _trained(apply, model):
    wrapped = apply(model)
    return {"attn": {"proj": _perturbed(wrapped["attn"]["proj"])}}


@pytest.mark.parametrize("name", sorted(_MERGE_CASES))
def test_merge_peft_returns_the_original_structure_with_trained_outputs(name):
    model = _proj_model()
    trained = _trained(_MERGE_CASES[name], model)
    x = jnp.linspace(-1.0, 1.0, 4)

    merged = mxft.merge_peft(trained)

    assert jtu.tree_structure(merged) == jtu.tree_structure(model)
    assert jnp.allclose(
        merged["attn"]["proj"](x), trained["attn"]["proj"](x), atol=1e-5
    )


@pytest.mark.parametrize("inner", ("lora", "ia3", "vera", "scale_shift"))
@pytest.mark.parametrize("outer", ("dora_dense", "orthogonal", "boft"))
def test_methods_refuse_layers_whose_wrapper_reads_their_weight(outer, inner):
    wrapped = _MERGE_CASES[outer](_proj_model())

    with pytest.raises(ValueError, match="reads its base's weight"):
        _MERGE_CASES[inner](wrapped)


@pytest.mark.parametrize(
    "order", (("lora", "ia3"), ("ia3", "lora"), ("scale_shift", "lora", "dora_dense"))
)
def test_merge_peft_folds_stacked_wrappers_innermost_first(order):
    model = _proj_model()
    trained = model
    for name in order:
        trained = _trained(_MERGE_CASES[name], trained)
    x = jnp.linspace(-1.0, 1.0, 4)

    merged = mxft.merge_peft(trained)

    assert jtu.tree_structure(merged) == jtu.tree_structure(model)
    assert jnp.allclose(
        merged["attn"]["proj"](x), trained["attn"]["proj"](x), atol=1e-5
    )


def test_segmented_ia3_runs_over_a_base_another_method_wrapped(
    tiny_vision_transformer,
):
    # The default IA3 target scales the k and v rows of the fused qkv layer.
    model = mxft.apply_ia3(tiny_vision_transformer)
    model = mxft.apply_lora(model, mxft.LoRAConfig(rank=2), key=jr.PRNGKey(0))
    model = eqx.tree_at(
        lambda m: m.blocks[0].attn.qkv.base.lora_B,
        model,
        jnp.full_like(model.blocks[0].attn.qkv.base.lora_B, 0.1),
    )
    x = jnp.ones((2, 3), dtype=jnp.float32)

    assert isinstance(model.blocks[0].attn.qkv, mxft.IA3Linear)
    assert model.blocks[0].attn.qkv.projection_segments
    assert isinstance(model.blocks[0].attn.qkv.base, mxft.LoRAMergedLinear)
    assert jnp.allclose(model(x), mxft.merge_peft(model)(x), atol=1e-5)


_DROPOUT_BASES = {
    "lora": lambda m: mxft.apply_lora(
        m, mxft.LoRAConfig(rank=2, dropout=0.5, target=_PROJ), key=jr.PRNGKey(4)
    ),
    "dora": lambda m: mxft.apply_dora(
        m, mxft.DoRAConfig(rank=2, dropout=0.5, target=_PROJ), key=jr.PRNGKey(4)
    ),
}
_OUTER_WRAPPERS = (
    "ia3",
    "vera",
    "scale_shift",
    "lora",
    "lora_fa_corrected",
    "randlora",
    "fourierft",
    "adalora",
)


# LoRA never wraps a layer inside a LoRA wrapper, so that pair cannot be built.
_STACKED_DROPOUT_PAIRS = [
    (outer, inner)
    for outer in _OUTER_WRAPPERS
    for inner in sorted(_DROPOUT_BASES)
    if (outer, inner) != ("lora", "lora")
]


@pytest.mark.parametrize(("outer", "inner"), _STACKED_DROPOUT_PAIRS)
def test_stacked_wrappers_hand_a_dropout_base_the_key_and_mode(outer, inner):
    model = _trained(_MERGE_CASES[outer], _proj_model())
    model = _trained(_DROPOUT_BASES[inner], model)
    wrapper = model["attn"]["proj"]
    x = jnp.linspace(-1.0, 1.0, 4)
    expected = mxft.merge_peft(model)["attn"]["proj"](x)

    assert wrapper._needs_key
    assert jnp.allclose(wrapper(x, inference=True), expected, atol=1e-5)
    with pytest.raises(ValueError, match="did not forward key"):
        wrapper(x)
    first, second = (
        wrapper(x, key=jr.PRNGKey(seed), inference=False) for seed in (1, 2)
    )
    assert not jnp.allclose(first, second)
    # Model layers route the key and mode through the stack.
    batch = jnp.stack([x, x])
    evaluated = _apply_linear(wrapper, batch, key=jr.PRNGKey(1), inference=True)
    trained = _apply_linear(wrapper, batch, key=jr.PRNGKey(1), inference=False)
    assert jnp.allclose(evaluated, expected, atol=1e-5)
    assert not jnp.allclose(trained[0], trained[1])


@pytest.mark.parametrize("name", sorted(_MERGE_CASES))
def test_wrappers_without_dropout_need_no_key(name):
    wrapper = _MERGE_CASES[name](_proj_model())["attn"]["proj"]

    assert not getattr(wrapper, "_needs_key", False)
    assert wrapper(jnp.ones(4)).shape == (6,)


class _KeyedLinear(eqx.Module):
    weight: jax.Array
    bias: jax.Array | None
    calls: list = eqx.field(static=True)
    _needs_key: ClassVar[bool] = True

    def __call__(self, x, *, key=None, inference=None):
        self.calls.append((key, inference))
        return self.weight @ x


def test_wrapper_dropout_and_its_base_get_different_keys():
    calls = []
    base = _KeyedLinear(jnp.ones((6, 4)), None, calls)
    wrapper = mxft.LoRALinear(
        base,
        rank=2,
        alpha=2.0,
        scaling="alpha_over_r",
        dropout=0.5,
        train_base=False,
        mergeable=True,
        key=jr.PRNGKey(0),
    )
    key = jr.PRNGKey(1)

    wrapper(jnp.ones(4), key=key, inference=False)
    wrapper(jnp.ones(4), inference=True)

    assert calls[0][0] is not None
    assert not jnp.array_equal(jr.key_data(calls[0][0]), jr.key_data(key))
    assert calls[0][1] is False
    assert calls[1] == (None, True)


@pytest.mark.parametrize(
    "order",
    (
        ("lora", "randlora"),
        ("randlora", "lora"),
        ("lora_fa_corrected", "lora"),
        ("adalora", "fourierft"),
        ("pissa", "randlora"),
    ),
)
def test_merge_lora_folds_stacked_lora_family_wrappers(order):
    model = _proj_model()
    trained = model
    for name in order:
        trained = _trained(_MERGE_CASES[name], trained)
    x = jnp.linspace(-1.0, 1.0, 4)
    expected = trained["attn"]["proj"](x)

    merged = mxft.merge_lora(trained)
    unmerged = mxft.unmerge_lora(merged)
    unwrapped = mxft.merge_lora(trained, unwrap=True)
    unwrapped_merged = mxft.merge_lora(merged, unwrap=True)
    stripped = mxft.strip_lora(trained)

    assert jnp.allclose(merged["attn"]["proj"](x), expected, atol=1e-5)
    assert jtu.tree_structure(unmerged) == jtu.tree_structure(trained)
    assert all(
        jnp.allclose(a, b, atol=1e-5)
        for a, b in zip(jtu.tree_leaves(unmerged), jtu.tree_leaves(trained))
    )
    for result in (unwrapped, unwrapped_merged):
        assert jtu.tree_structure(result) == jtu.tree_structure(model)
        assert jnp.allclose(result["attn"]["proj"](x), expected, atol=1e-5)
    assert jtu.tree_structure(stripped) == jtu.tree_structure(model)


@pytest.mark.parametrize(
    ("order", "merge"),
    (
        (("lora", "ia3"), mxft.merge_lora),
        (("lora", "vera"), partial(mxft.merge_lora, unwrap=True)),
        (("ia3", "lora"), mxft.merge_ia3),
        (("vera", "lora"), mxft.merge_vera),
        (("scale_shift", "lora"), mxft.merge_scale_shift),
    ),
)
def test_method_merges_send_stacks_of_other_methods_to_merge_peft(order, merge):
    trained = _proj_model()
    for name in order:
        trained = _trained(_MERGE_CASES[name], trained)

    with pytest.raises(ValueError, match="merge_peft"):
        merge(trained)


@pytest.mark.parametrize(
    "apply",
    (
        partial(
            mxft.apply_adapters,
            config=mxft.AdapterConfig(bottleneck=2),
            key=jr.PRNGKey(0),
        ),
        partial(
            mxft.apply_prompts,
            config=mxft.PromptConfig(num_tokens=2),
            key=jr.PRNGKey(0),
        ),
        partial(
            mxft.apply_prefixes,
            config=mxft.PrefixConfig(num_prefix_tokens=2),
            key=jr.PRNGKey(0),
        ),
    ),
    ids=("adapters", "prompts", "prefixes"),
)
def test_merge_peft_refuses_wrappers_that_do_not_fold(apply, tiny_vision_transformer):
    with pytest.raises(ValueError, match="does not fold into weights"):
        mxft.merge_peft(apply(tiny_vision_transformer))


def test_merge_peft_refuses_unmergeable_wrappers():
    model = mxft.apply_ia3(_proj_model(), mxft.IA3Config(target=_PROJ, mergeable=False))

    with pytest.raises(ValueError, match="not mergeable"):
        mxft.merge_peft(model)


@pytest.mark.parametrize(
    ("name", "merge"),
    (
        ("lora", mxft.merge_lora),
        ("pissa", mxft.merge_lora),
        ("adalora", mxft.merge_lora),
        ("lora_fa_corrected", mxft.merge_lora_fa),
        ("randlora", mxft.merge_randlora),
        ("fourierft", mxft.merge_fourierft),
        ("orthogonal", mxft.merge_orthogonal_adapters),
    ),
)
@pytest.mark.parametrize("already_merged", (False, True))
def test_family_merges_unwrap_to_bare_modules(name, merge, already_merged):
    model = _proj_model()
    trained = _trained(_MERGE_CASES[name], model)
    x = jnp.linspace(-1.0, 1.0, 4)
    source = merge(trained) if already_merged else trained

    unwrapped = merge(source, unwrap=True)

    assert jtu.tree_structure(unwrapped) == jtu.tree_structure(model)
    assert jnp.allclose(
        unwrapped["attn"]["proj"](x), trained["attn"]["proj"](x), atol=1e-5
    )


def test_flat_graph_lora_round_trip_trains_and_merges_back(flat_graph_model):
    lora = mxft.apply_lora(
        flat_graph_model,
        mxft.LoRAConfig(rank=2),
        key=jr.PRNGKey(0),
        tagger=flat_graph_tagger,
    )
    plan = mxft.prepare_finetune(
        lora,
        trainable=mxft.TrainableSpec(mode="peft", method_name="lora"),
        tagger=flat_graph_tagger,
    )
    mxft.validate_plan(plan)
    x = jnp.linspace(-1.0, 1.0, 4, dtype=jnp.float16)

    def loss(trainable):
        y = eqx.combine(trainable, plan.frozen)(x)
        return jnp.sum(jnp.square(y.astype(jnp.float32)))

    grads = eqx.filter_grad(loss)(plan.trainable)
    step = jtu.tree_map(lambda p, g: p - 0.1 * g, plan.trainable, grads)
    trained = eqx.combine(step, plan.frozen)
    merged = mxft.merge_peft(trained)

    assert all(jnp.all(jnp.isfinite(g)) for g in jtu.tree_leaves(grads))
    assert jtu.tree_structure(merged) == jtu.tree_structure(flat_graph_model)
    for path in FLAT_GRAPH_BUFFERS:
        assert jnp.array_equal(
            get_path(merged, path),
            get_path(flat_graph_model, path),
        )
    assert jnp.array_equal(merged.buffers["offset"], flat_graph_model.buffers["offset"])
    assert merged(x).dtype == jnp.float16
    assert jnp.allclose(
        merged(x).astype(jnp.float32), trained(x).astype(jnp.float32), atol=1e-2
    )


def test_peft_targets_skip_buffers_the_model_declares(declared_flat_graph_model):
    model = mxft.apply_lora(
        declared_flat_graph_model, mxft.LoRAConfig(rank=2), key=jr.PRNGKey(0)
    )

    assert isinstance(model.modules["blocks.0.attn.qkv"], mxft.LoRAMergedLinear)
    assert type(model.modules["blocks.1.attn.qkv"]) is eqx.nn.Linear


@pytest.mark.parametrize(
    "apply",
    (
        lambda m, **kw: mxft.apply_lora(
            m, mxft.LoRAConfig(rank=2, **kw), key=jr.PRNGKey(0)
        ),
        lambda m, **kw: mxft.apply_dora(
            m, mxft.DoRAConfig(rank=2, **kw), key=jr.PRNGKey(0)
        ),
    ),
    ids=("lora", "dora"),
)
def test_wrapper_dropout_needs_the_mode_and_a_key_from_its_caller(
    apply, tiny_vision_transformer
):
    target = mxft.TargetSpec(tags_any=("attention.proj",))
    module = apply(tiny_vision_transformer, dropout=0.5, target=target)
    module = module.blocks[0].attn.proj
    module = eqx.tree_at(lambda m: m.lora_B, module, jnp.full_like(module.lora_B, 0.1))
    x = jnp.ones((4,))

    assert module._needs_key
    assert (
        not apply(tiny_vision_transformer, target=target).blocks[0].attn.proj._needs_key
    )
    # Neither a direct call nor a host that drops the mode may silently skip it.
    with pytest.raises(ValueError, match="did not forward key"):
        module(x)
    with pytest.raises(ValueError, match="did not forward key"):
        eqx.nn.Sequential([module])(x)
    assert jnp.array_equal(
        module(x, inference=True), module(x, key=jr.PRNGKey(1), inference=True)
    )
    assert not jnp.allclose(module(x, key=jr.PRNGKey(1)), module(x, key=jr.PRNGKey(2)))


class _FailsInside(eqx.Module):
    calls: list = eqx.field(static=True)

    def __call__(self, x, *, key=None, inference=None):
        self.calls.append((key, inference))
        raise TypeError("helper() got an unexpected keyword argument 'scale'")


class _TakesKeyOnly(eqx.Module):
    calls: list = eqx.field(static=True)

    def __call__(self, x, *, key=None):
        self.calls.append(key)
        return x


_HOSTS = {
    "scale_shift": lambda base: mxft.ScaleShiftWrapper(base, mxft.ScaleShift(4)),
    "serial_adapter": lambda base: mxft.SerialAdapterBlock(
        base, (mxft.BottleneckAdapter(4, 2, key=jr.PRNGKey(0)),)
    ),
    "parallel_adapter": lambda base: mxft.ParallelAdapterBlock(
        base, mxft.BottleneckAdapter(4, 2, key=jr.PRNGKey(0))
    ),
}


@pytest.mark.parametrize("host", _HOSTS.values(), ids=_HOSTS.keys())
def test_wrappers_run_their_base_once_when_it_raises_a_type_error(host):
    calls = []
    wrapper = host(_FailsInside(calls))

    with pytest.raises(TypeError, match="'scale'"):
        wrapper(jnp.ones(4), key=jr.PRNGKey(1), inference=False)

    assert len(calls) == 1


@pytest.mark.parametrize("host", _HOSTS.values(), ids=_HOSTS.keys())
def test_wrappers_pass_a_base_only_the_keywords_it_accepts(host):
    calls = []
    wrapper = host(_TakesKeyOnly(calls))

    wrapper(jnp.ones(4), key=jr.PRNGKey(1), inference=False)

    assert len(calls) == 1
    assert calls[0] is not None


class _TakesKeyByPosition(eqx.Module):
    calls: list = eqx.field(static=True)

    def __call__(self, x, key, *, inference=None):
        self.calls.append((key, inference))
        return x


@pytest.mark.parametrize("host", _HOSTS.values(), ids=_HOSTS.keys())
def test_wrappers_forward_a_key_their_caller_passed_by_position(host):
    calls = []
    wrapper = host(_TakesKeyByPosition(calls))

    wrapper(jnp.ones(4), None, inference=True)

    assert calls == [(None, True)]


_MODULE_WRAPPING_METHODS = {
    "lora": lambda m, t: mxft.apply_lora(
        m, mxft.LoRAConfig(rank=2, target=t), key=jr.PRNGKey(0)
    ),
    "dora": lambda m, t: mxft.apply_dora(
        m, mxft.DoRAConfig(rank=2, target=t), key=jr.PRNGKey(0)
    ),
    "vera": lambda m, t: mxft.apply_vera(
        m, mxft.VeRAConfig(rank=2, target=t), key=jr.PRNGKey(0)
    ),
    "ia3": lambda m, t: mxft.apply_ia3(m, mxft.IA3Config(target=t)),
    "scale_shift": lambda m, t: mxft.apply_scale_shift(
        m, mxft.ScaleShiftConfig(target=t)
    ),
    "orthogonal": lambda m, t: mxft.apply_orthogonal_adapters(
        m, mxft.OrthogonalAdapterConfig(target=t)
    ),
    "adapters": lambda m, t: mxft.apply_adapters(
        m, mxft.AdapterConfig(target=t), key=jr.PRNGKey(0)
    ),
    "add_adapter": lambda m, t: mxft.add_adapter(
        m, name="task", config=mxft.AdapterConfig(target=t), key=jr.PRNGKey(0)
    ),
    "adaptformer": lambda m, t: mxft.apply_adaptformer(
        m, mxft.AdaptFormerConfig(target=t), key=jr.PRNGKey(0)
    ),
}


@pytest.mark.parametrize(
    "apply", _MODULE_WRAPPING_METHODS.values(), ids=_MODULE_WRAPPING_METHODS.keys()
)
def test_module_wrapping_methods_reject_a_target_that_selects_no_module(
    apply, tiny_vision_transformer
):
    # pos_embed is a loose array: no module owns it as a weight or bias.
    target = mxft.TargetSpec(include=("pos_embed",))

    with pytest.raises(ValueError, match="selected no module to wrap"):
        apply(tiny_vision_transformer, target)

    allowed = apply(tiny_vision_transformer, replace(target, allow_empty=True))
    assert eqx.tree_equal(allowed, tiny_vision_transformer)


def _prefixed_vit_attention():
    vit = build_model_invocation("vit", jr.PRNGKey(0))
    config = mxft.PrefixConfig(
        num_prefix_tokens=2, prefix_projection=False, prefix_dropout=0.3
    )
    model = mxft.apply_prefixes(vit.model, config, key=jr.PRNGKey(1))
    attention = next(
        node
        for node in jtu.tree_leaves(
            model, is_leaf=lambda node: isinstance(node, mxft.PrefixAttention)
        )
        if isinstance(node, mxft.PrefixAttention)
    )
    return partial(attention, jnp.ones((3, attention.base.qkv.in_features)))


def _prompted_vit():
    vit = build_model_invocation("vit", jr.PRNGKey(0))
    config = mxft.PromptConfig(num_tokens=2, prompt_dropout=0.3)
    model = mxft.apply_prompts(vit.model, config, key=jr.PRNGKey(1))
    return partial(model, *vit.args, **vit.kwargs)


def _fused_adapters():
    fusion = mxft.AdapterFusion(4, 2, key=jr.PRNGKey(0), dropout=0.3)
    return partial(fusion, jnp.ones((3, 4)), (jnp.ones((3, 4)), jnp.ones((3, 4))))


_DROPOUT_LAYERS = {
    "MLPHead": lambda: partial(
        mxft.MLPHead(4, 2, key=jr.PRNGKey(0), num_layers=2, dropout=0.3),
        jnp.ones(4),
    ),
    "AttentionPoolingClassifierHead": lambda: partial(
        mxft.AttentionPoolingClassifierHead(
            4, 2, key=jr.PRNGKey(0), embed_dim=4, num_heads=2, dropout=0.3
        ),
        jnp.ones((3, 4)),
    ),
    "DenseFeatureAdapter": lambda: partial(
        mxft.DenseFeatureAdapter(4, 2, key=jr.PRNGKey(0), dropout=0.3), jnp.ones(4)
    ),
    "adapter fusion": _fused_adapters,
    "adapter": lambda: partial(
        mxft.BottleneckAdapter(4, 2, key=jr.PRNGKey(0), dropout=0.3), jnp.ones(4)
    ),
    "prompt": _prompted_vit,
    "prefix": _prefixed_vit_attention,
}


@pytest.mark.parametrize(
    ("name", "make_call"), _DROPOUT_LAYERS.items(), ids=_DROPOUT_LAYERS.keys()
)
def test_layers_with_active_dropout_name_themselves_when_called_without_a_key(
    name, make_call
):
    call = make_call()

    with pytest.raises(
        ValueError, match=f"^A PRNG key is required when {name} dropout is active.$"
    ):
        call(inference=False)
