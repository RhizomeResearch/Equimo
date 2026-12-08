"""rsLoRA tests."""

from __future__ import annotations

import math

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as mxft


def test_rslora_scaling(tiny_vision_transformer):
    model = mxft.apply_lora(
        tiny_vision_transformer,
        mxft.RsLoRAConfig(
            rank=4,
            alpha=16.0,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )

    # rsLoRA (Kalajdzievski 2023) scales the update by alpha / sqrt(rank).
    assert model.blocks[0].attn.proj.scaling == pytest.approx(16.0 / math.sqrt(4))


_SQRT_RANK = {"rank": 3, "alpha": 6.0, "scaling": "alpha_over_sqrt_r"}


@pytest.mark.parametrize(
    "apply, config",
    (
        (mxft.apply_lora, mxft.RsLoRAConfig(rank=3, alpha=6.0)),
        (mxft.apply_lora, mxft.PiSSAConfig(**_SQRT_RANK)),
        (mxft.apply_lora_fa, mxft.LoRAFAConfig(**_SQRT_RANK)),
        (mxft.apply_randlora, mxft.RandLoRAConfig(**_SQRT_RANK)),
        (mxft.apply_dora, mxft.DoRAConfig(**_SQRT_RANK)),
    ),
    ids=("rslora", "pissa", "lora_fa", "randlora", "dora"),
)
def test_sqrt_rank_scaling_traces_under_jit_and_eval_shape(
    tiny_vision_transformer, apply, config
):
    model = apply(tiny_vision_transformer, config, key=jr.PRNGKey(0))
    wrapper = model.blocks[0].attn.proj
    x = jnp.linspace(-1.0, 1.0, 4)

    assert wrapper.scaling == pytest.approx(6.0 / math.sqrt(3))
    eager = wrapper(x)
    jitted = eqx.filter_jit(lambda module, value: module(value))(wrapper, x)
    assert jnp.allclose(jitted, eager, atol=1e-6)

    merged_shape = eqx.filter_eval_shape(mxft.merge_peft, model)
    assert merged_shape.blocks[0].attn.proj.weight.shape == (4, 4)

    peft_only = mxft.TrainableSpec(mode="peft")
    assert mxft.inspect_trainables(model, peft_only).mergeable
    assert mxft.prepare_finetune(model, trainable=peft_only).report.mergeable
