"""SHViT against the official implementation (ysj9909/SHViT at 6a729cc).

The presets are the official ``model/build.py`` configurations (lines 11-91),
which keep the default ``qk_dim=16``. The parameter counts are those of the
official ``SHViT`` built from them with ``num_classes=1000``, which the README
rounds to 6.3M, 11.4M, 14.2M and 16.5M. GroupNorm, which replaces BatchNorm2d,
and the head norm, which replaces BatchNorm1d, have as many parameters.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.vision.models as mxvm
from meristax.vision.layers.convolution import DoubleConvBlock
from support.parameters import num_parameters

KEY = jr.PRNGKey(0)

PRESETS = {
    "s1": {"dim": (128, 224, 320), "pdim": (32, 48, 68), "depths": (2, 4, 5)},
    "s2": {"dim": (128, 308, 448), "pdim": (32, 66, 96), "depths": (2, 4, 5)},
    "s3": {"dim": (192, 352, 448), "pdim": (48, 75, 96), "depths": (3, 5, 5)},
    "s4": {"dim": (224, 336, 448), "pdim": (48, 72, 96), "depths": (4, 7, 6)},
}


def _preset(name: str, **kwargs):
    return eqx.filter_eval_shape(
        lambda: mxvm.SHViT(
            block_type=("i", "s", "s"), key=KEY, **PRESETS[name], **kwargs
        )
    )


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        ("s1", 6_330_808),
        ("s2", 11_483_072),
        ("s3", 14_245_273),
        ("s4", 16_588_484),
    ],
)
def test_shvit_presets_match_the_official_parameter_count(preset, expected):
    assert num_parameters(_preset(preset)) == expected


def test_shvit_stages_end_at_their_own_width_and_stride():
    model = _preset("s1", num_classes=0)

    stages = eqx.filter_eval_shape(
        lambda m, x: m.intermediate_features(x, inference=True, indices=[1, 2, 3]),
        model,
        jnp.zeros((3, 224, 224)),
    )

    # The detection backbone taps blocks1-3 (downstream/shvit.py lines
    # 301-310); downsampling opens blocks2 and blocks3, after a 16x stem.
    assert [stage.shape for stage in stages] == [
        (128, 14, 14),
        (224, 7, 7),
        (320, 4, 4),
    ]


def test_shvit_ffns_apply_relu_between_their_convolutions():
    model = _preset("s1")

    ffns = [
        node
        for node in jax.tree.leaves(
            model, is_leaf=lambda node: isinstance(node, DoubleConvBlock)
        )
        if isinstance(node, DoubleConvBlock)
    ]

    # Every BasicBlock FFN plus the two FFNs of each of the two downsamplers.
    assert len(ffns) == sum(PRESETS["s1"]["depths"]) + 4
    for ffn in ffns:
        assert ffn.conv1.act is jax.nn.relu
        assert isinstance(ffn.conv2.act, eqx.nn.Identity)


def test_headless_shvit_returns_the_pooled_features():
    model = mxvm.SHViT(
        dim=(16, 32),
        pdim=(8, 8),
        qk_dim=(8, 8),
        depths=(1, 1),
        block_type=("i", "s"),
        num_classes=0,
        key=KEY,
    )
    x = jr.normal(jr.PRNGKey(1), (3, 64, 64))

    # Without classes the official head is an Identity with no BatchNorm1d
    # (model/shvit.py line 212), so the output is the pooled last stage.
    pooled = jnp.mean(model.features(x, inference=True), axis=(1, 2))
    assert jnp.allclose(model(x, inference=True), pooled, rtol=0, atol=1e-6)
