"""Tests for meristax.vision.models.attnet."""

import equinox as eqx
import jax
import jax.random as jr
import numpy as np
import pytest

import meristax.vision.models as mxvm
from support.parameters import num_parameters

KEY = jr.PRNGKey(0)

# Parameter counts of the official AttNet presets (price112/Attentive-Convolution
# at ffbc46d, models/AttNet.py L273-304), sum(p.numel() for p in
# model.parameters()) with 1000 classes. The file's comments round T1-T4, but
# give XXS, XS and S (2.86M, 5.56M, 7.69M) with the RmsNorm2d weights of
# glu_norm=True, which their model_configs entries turn off; Meristax follows
# model_configs. GroupNorm, standing in for BatchNorm, has the same affine
# parameters.
PRESET_PARAMETERS = {
    "attnet_xxs": 2_853_556,
    "attnet_xs": 5_554_902,
    "attnet_s": 7_681_316,
    "attnet_t1": 13_714_900,
    "attnet_t2": 27_010_782,
    "attnet_t3": 49_175_682,
    "attnet_t4": 87_320_214,
}


@pytest.mark.parametrize(
    "variant, expected", PRESET_PARAMETERS.items(), ids=PRESET_PARAMETERS
)
def test_presets_match_reference_parameter_counts(variant, expected):
    model = eqx.filter_eval_shape(lambda: getattr(mxvm, variant)(key=KEY))
    assert num_parameters(model) == expected


def test_stem_runs_exact_gelu_between_its_convolutions():
    """The official stem is ConvBN, nn.GELU, ConvBN (models/AttNet.py L211-214)."""
    model = mxvm.AttNet(in_channels=3, dims=[32], depths=[1], key=KEY)
    stem = model.blocks[0].downsample
    conv1, norm1, _, conv2, norm2 = stem.downsampler.layers
    x = jr.normal(jr.PRNGKey(1), (3, 32, 32))

    hidden = jax.nn.gelu(norm1(conv1(x)), approximate=False)
    np.testing.assert_allclose(stem(x), norm2(conv2(hidden)), rtol=1e-5, atol=1e-5)
