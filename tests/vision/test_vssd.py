"""Tests for meristax.vision.models.vssd."""

import equinox as eqx
import jax.random as jr
import pytest

from meristax.vision.models.vssd import Vssd
from support.parameters import num_parameters

KEY = jr.PRNGKey(0)

# Official configurations of YuHengsss/VSSD at c10de2f
# (classification/configs/vssd/vssd_*_e300.yaml) with the parameter count of
# the reference VMAMBA2 built from each, sum(p.numel() for p in
# model.parameters()). They round to the published 13.5M, 24M, 40M and 89M.
# GroupNorm, standing in for BatchNorm, has the same affine parameters.
PRESETS = {
    "micro": (
        {"dim": 48, "depths": (2, 2, 8, 4), "num_heads": (2, 4, 8, 16), "d_state": 48},
        13_512_964,
    ),
    "tiny": (
        {"dim": 64, "depths": (2, 4, 8, 4), "num_heads": (2, 4, 8, 16)},
        24_270_724,
    ),
    "small": (
        {"dim": 64, "depths": (3, 4, 21, 5), "num_heads": (2, 4, 8, 16)},
        40_075_650,
    ),
    "base": (
        {"dim": 96, "depths": (3, 4, 21, 5), "num_heads": (3, 6, 12, 24)},
        88_823_151,
    ),
}


def _abstract_vssd(**config) -> Vssd:
    return eqx.filter_eval_shape(
        lambda: Vssd(img_size=224, in_channels=3, key=KEY, **config)
    )


@pytest.mark.parametrize("config, expected", PRESETS.values(), ids=PRESETS)
def test_presets_match_reference_parameter_counts(config, expected):
    model = _abstract_vssd(**config)
    assert num_parameters(model) == expected


def test_tiny_layers_match_reference_shapes():
    """Shapes from the reference vssd_tiny state dict."""
    model = _abstract_vssd(**PRESETS["tiny"][0])
    mixer = model.blocks[0].blocks[0].attn
    attention = model.blocks[3].blocks[0].attn
    downsample = model.blocks[0].downsample

    # layers.0.blocks.0.attn: in_proj (386, 64), conv2d (256, 1, 3, 3).
    assert mixer.in_proj.weight.shape == (386, 64)
    assert mixer.conv.weight.shape == (256, 1, 3, 3)
    assert mixer.A_log.shape == (2,)
    # layers.3.blocks.0.attn: to_qkv has no bias, to_out has one.
    assert attention.qkv.weight.shape == (1536, 512)
    assert attention.qkv.bias is None
    assert attention.proj.bias.shape == (512,)
    # layers.0.downsample.conv.2 ends in a norm over its 128 output channels.
    assert downsample.conv3.norm.weight.shape == (128,)


def test_expand_and_drop_rate_reach_every_stage():
    """VMAMBA2Block (mamba2.py L589-609) builds Mamba2 with ``expand`` and
    ``headdim = dim * expand // num_heads``, and passes ``drop`` to the MLP and to
    the dropout on StandardAttention's probabilities, whose ``to_out`` has none."""
    dim, expand, d_state, num_heads, p = 16, 3, 8, (2, 4, 8, 16), 0.1
    model = _abstract_vssd(
        dim=dim,
        expand=expand,
        d_state=d_state,
        num_heads=num_heads,
        drop_rate=p,
        depths=(1, 1, 1, 1),
    )
    blocks = [stage.blocks[0] for stage in model.blocks]

    # Stages 0-2 are Mamba2 over dim * 2**i channels with num_heads[i] heads:
    # in_proj [z, x, B, C, dt] is 2 * d_inner + 2 * d_state + n_heads wide.
    for i, block in enumerate(blocks[:3]):
        stage_dim = dim * 2**i
        d_inner = expand * stage_dim
        assert block.attn.in_proj.weight.shape == (
            2 * d_inner + 2 * d_state + num_heads[i],
            stage_dim,
        )
        assert block.attn.conv.weight.shape == (d_inner + 2 * d_state, 1, 3, 3)
    for block in blocks:
        assert block.mlp.drop1.p == block.mlp.drop2.p == p
    assert blocks[3].attn.attn_drop.p == p
    assert blocks[3].attn.proj_drop.p == 0.0


def test_rejects_unknown_constructor_options():
    with pytest.raises(TypeError, match="ssd_ngroups"):
        Vssd(img_size=32, in_channels=3, dim=8, ssd_ngroups=2, key=KEY)
