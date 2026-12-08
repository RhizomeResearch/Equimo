"""Contracts for converting model parameters and inference state."""

import sys
import types

import equinox as eqx
import jax.random as jr
import pytest
from jax.tree_util import DictKey, GetAttrKey, SequenceKey

from meristax.conversion.utils import (
    convert_torch_to_equinox,
    stringify_name,
    torch_parameter_name,
)


def test_stringify_name_keeps_every_path_entry():
    path = (
        GetAttrKey("blocks"),
        SequenceKey(2),
        DictKey("q_proj"),
        GetAttrKey("weight"),
    )

    assert stringify_name(path) == "blocks.2.q_proj.weight"


@pytest.mark.parametrize(
    "parts, expected",
    (
        (("norm", "scale"), "norm.weight"),
        (("conv", "kernel"), "conv.weight"),
        (("scale", "linear", "bias"), "weight.linear.bias"),
        (("proj", "scale_x"), "proj.scale_x"),
        (("conv_kernel",), "conv_kernel"),
        (("layer", "rescale"), "layer.rescale"),
    ),
)
def test_torch_parameter_name_renames_only_whole_scale_and_kernel_components(
    parts, expected
):
    path = tuple(GetAttrKey(part) for part in parts)

    assert torch_parameter_name(path, replace_cfg={}) == expected


def test_torch_parameter_name_applies_replacements_in_order():
    path = (GetAttrKey("layers"), SequenceKey(0), GetAttrKey("weight"))

    name = torch_parameter_name(path, replace_cfg={"layers.": "", "0.": "fc."})

    assert name == "fc.weight"


def test_unknown_conversion_source_is_rejected_even_with_a_torch_model(monkeypatch):
    # The source is checked after the optional imports; stub them so the check runs
    # without the torch extra.
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setitem(sys.modules, "timm", types.ModuleType("timm"))
    jax_model = eqx.nn.Linear(3, 2, key=jr.PRNGKey(0))

    with pytest.raises(ValueError, match="Unknown conversion source"):
        convert_torch_to_equinox(jax_model, source="onnx", torch_model=object())
