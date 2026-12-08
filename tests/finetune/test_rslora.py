"""rsLoRA tests."""

from __future__ import annotations

import pytest
import jax.random as jr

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

    assert model.blocks[0].attn.proj.scaling == pytest.approx(8.0)
