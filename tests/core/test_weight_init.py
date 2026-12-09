"""Tests for meristax.core.layers.weight_init.

Expected values come from the reference recipes: timm's trunc_normal_(std=0.02)
with absolute bounds, Glorot's xavier_uniform bound sqrt(6 / (fan_in +
fan_out)), Flax's normal(1e-6) MLP biases, LeCun's normal std sqrt(1 / fan_in)
truncated at two standard deviations of the uncorrected normal, PyTorch's
kaiming_normal_(mode="fan_out") std sqrt(2 / (out_channels * prod(kernel))),
torchvision's normal(0.01) MobileNetV3 linears, and PyTorch's
uniform(+-1 / sqrt(fan_in)) default.
"""

import math

import equinox as eqx
import jax
import jax.random as jr
import numpy as np
import pytest

from meristax.core.layers.attention import Attention, AttentionBlock
from meristax.core.layers.ffn import Mlp, SwiGlu, SwiGluFused
from meristax.core.layers.generic import make_transformer_block_chunk
from meristax.core.layers.weight_init import init_conv, init_linear, init_weights
from meristax.vision.layers.attention import MaskedKeyAttention

KEY = jr.PRNGKey(0)
DIM = 64
HIDDEN = 192
# Relative tolerance on sample standard deviations: every checked weight has at
# least 12288 entries, so the sampling error is below 1%.
STD_RTOL = 0.05
# jax.nn.initializers.truncated_normal divides by the std of a unit normal
# truncated to [-2, 2] so that the result keeps the requested std.
LECUN_TRUNCATED_STD = 0.87962566103423978


def _std(x) -> float:
    return float(np.std(np.asarray(x)))


def _assert_timm(linear: eqx.nn.Linear) -> None:
    weight = np.asarray(linear.weight)
    np.testing.assert_allclose(_std(weight), 0.02, rtol=STD_RTOL)
    # trunc_normal_(std=0.02, a=-2, b=2) truncates at absolute bounds, 100 stds
    # out: about 4.6% of draws lie beyond two standard deviations.
    assert np.mean(np.abs(weight) > 2 * 0.02) > 0.03
    assert np.abs(weight).max() < 2.0
    if linear.bias is not None:
        np.testing.assert_array_equal(linear.bias, 0.0)


def _assert_xavier(weight, fan_in: int, fan_out: int) -> None:
    weight = np.asarray(weight)
    bound = math.sqrt(6.0 / (fan_in + fan_out))
    assert np.abs(weight).max() <= bound
    assert np.abs(weight).max() > 0.98 * bound
    np.testing.assert_allclose(_std(weight), bound / math.sqrt(3.0), rtol=STD_RTOL)


def _assert_mlp_bias(bias) -> None:
    # normal(stddev=1e-6) over a few hundred entries.
    np.testing.assert_allclose(_std(bias), 1e-6, rtol=0.3)


def _assert_torch_default(linear: eqx.nn.Linear) -> None:
    bound = 1.0 / math.sqrt(linear.in_features)
    weight = np.asarray(linear.weight)
    assert np.abs(weight).max() <= bound
    np.testing.assert_allclose(_std(weight), bound / math.sqrt(3.0), rtol=STD_RTOL)


def test_attention_timm_draws_every_projection_from_trunc_normal():
    attn = Attention(DIM, 4, weight_init="timm", key=KEY)
    _assert_timm(attn.qkv)
    _assert_timm(attn.proj)


@pytest.mark.parametrize("ffn_cls", [Mlp, SwiGlu, SwiGluFused])
def test_ffn_timm_draws_every_linear_from_trunc_normal(ffn_cls):
    ffn = ffn_cls(DIM, hidden_dim=HIDDEN * 2, weight_init="timm", key=KEY)
    linears = [leaf for leaf in vars(ffn).values() if isinstance(leaf, eqx.nn.Linear)]
    assert linears
    for linear in linears:
        _assert_timm(linear)


def test_attention_jax_draws_q_k_v_as_separate_xavier_projections():
    attn = Attention(DIM, 4, weight_init="jax", key=KEY)
    for block in np.split(np.asarray(attn.qkv.weight), 3, axis=0):
        _assert_xavier(block, DIM, DIM)
    _assert_xavier(attn.proj.weight, DIM, DIM)
    np.testing.assert_array_equal(attn.qkv.bias, 0.0)
    np.testing.assert_array_equal(attn.proj.bias, 0.0)


def test_mlp_jax_uses_xavier_kernels_and_tiny_normal_biases():
    mlp = Mlp(DIM, hidden_dim=HIDDEN, weight_init="jax", key=KEY)
    _assert_xavier(mlp.fc1.weight, DIM, HIDDEN)
    _assert_xavier(mlp.fc2.weight, HIDDEN, DIM)
    _assert_mlp_bias(mlp.fc1.bias)
    _assert_mlp_bias(mlp.fc2.bias)


def test_fused_swiglu_jax_draws_each_input_projection_with_its_own_fans():
    ffn = SwiGluFused(DIM, hidden_dim=HIDDEN * 3 // 2, weight_init="jax", key=KEY)
    hidden = ffn.w3.in_features
    for block in np.split(np.asarray(ffn.w12.weight), 2, axis=0):
        _assert_xavier(block, DIM, hidden)
    _assert_xavier(ffn.w3.weight, hidden, DIM)
    _assert_mlp_bias(ffn.w12.bias)


def test_attention_torch_mha_matches_multihead_attention_reset():
    attn = Attention(DIM, 4, weight_init="torch_mha", key=KEY)
    default = Attention(DIM, 4, key=KEY)
    _assert_xavier(attn.qkv.weight, DIM, 3 * DIM)
    np.testing.assert_array_equal(attn.qkv.bias, 0.0)
    np.testing.assert_array_equal(attn.proj.bias, 0.0)
    np.testing.assert_array_equal(attn.proj.weight, default.proj.weight)


def test_mlp_torch_mha_keeps_the_pytorch_default():
    mlp = Mlp(DIM, hidden_dim=HIDDEN, weight_init="torch_mha", key=KEY)
    _assert_torch_default(mlp.fc1)
    _assert_torch_default(mlp.fc2)


@pytest.mark.parametrize("weight_init", ["timm", "torch_mha"])
def test_head_role_follows_the_scheme_draw(weight_init):
    linear = eqx.nn.Linear(DIM, HIDDEN, key=KEY)
    head = init_linear(linear, weight_init, "head", key=KEY)
    if weight_init == "timm":
        _assert_timm(head)
    else:
        np.testing.assert_array_equal(head.weight, linear.weight)
        np.testing.assert_array_equal(head.bias, linear.bias)


def test_jax_head_starts_at_zero():
    head = init_linear(eqx.nn.Linear(DIM, HIDDEN, key=KEY), "jax", "head", key=KEY)
    np.testing.assert_array_equal(head.weight, 0.0)
    np.testing.assert_array_equal(head.bias, 0.0)


def test_default_scheme_keeps_the_equinox_draw():
    key_fc1, key_fc2 = jr.split(KEY)
    mlp = Mlp(DIM, hidden_dim=HIDDEN, key=KEY)
    np.testing.assert_array_equal(
        mlp.fc1.weight, eqx.nn.Linear(DIM, HIDDEN, key=key_fc1).weight
    )
    np.testing.assert_array_equal(
        mlp.fc2.bias, eqx.nn.Linear(HIDDEN, DIM, key=key_fc2).bias
    )
    _assert_torch_default(mlp.fc1)


@pytest.mark.parametrize("weight_init", ["timm", "jax", "torch_mha"])
def test_schemes_keep_tree_structure_shapes_and_dtypes(weight_init):
    reference = eqx.filter(
        AttentionBlock(DIM, 4, ffn_layer="swiglufused", key=KEY), eqx.is_array
    )
    block = eqx.filter(
        AttentionBlock(
            DIM, 4, ffn_layer="swiglufused", weight_init=weight_init, key=KEY
        ),
        eqx.is_array,
    )
    assert jax.tree.structure(block) == jax.tree.structure(reference)
    assert [(leaf.shape, leaf.dtype) for leaf in jax.tree.leaves(block)] == [
        (leaf.shape, leaf.dtype) for leaf in jax.tree.leaves(reference)
    ]


def test_jax_conv_draws_lecun_normal_with_zero_bias():
    conv = eqx.nn.Conv(2, 3, DIM, kernel_size=8, stride=8, key=KEY)
    redrawn = init_conv(conv, "jax", key=KEY)
    std = math.sqrt(1.0 / (3 * 8 * 8))
    weight = np.asarray(redrawn.weight)
    np.testing.assert_allclose(_std(weight), std, rtol=STD_RTOL)
    assert np.abs(weight).max() <= 2 * std / LECUN_TRUNCATED_STD * (1 + 1e-6)
    assert np.abs(weight).max() > 2 * std
    np.testing.assert_array_equal(redrawn.bias, 0.0)


@pytest.mark.parametrize("weight_init", ["default", "timm", "torch_mha"])
def test_conv_keeps_the_pytorch_default_outside_jax(weight_init):
    conv = eqx.nn.Conv(2, 3, DIM, kernel_size=8, stride=8, key=KEY)
    assert init_conv(conv, weight_init, key=KEY) is conv
    bound = 1.0 / math.sqrt(3 * 8 * 8)
    assert np.abs(np.asarray(conv.weight)).max() <= bound
    assert np.abs(np.asarray(conv.bias)).max() <= bound


@pytest.mark.parametrize(
    "conv",
    [
        eqx.nn.Conv(2, DIM, DIM, kernel_size=3, key=KEY),
        eqx.nn.Conv(2, DIM * 4, DIM * 4, kernel_size=7, groups=DIM * 4, key=KEY),
        eqx.nn.ConvTranspose(2, DIM, DIM, kernel_size=4, stride=2, key=KEY),
    ],
)
def test_trunc_normal_conv_draws_normal_002_with_zero_bias(conv):
    redrawn = init_conv(conv, "trunc_normal", key=KEY)
    weight = np.asarray(redrawn.weight)
    np.testing.assert_allclose(_std(weight), 0.02, rtol=STD_RTOL)
    assert np.mean(np.abs(weight) > 2 * 0.02) > 0.03
    np.testing.assert_array_equal(redrawn.bias, 0.0)


@pytest.mark.parametrize("role", ["qkv", "proj", "mlp", "head"])
def test_trunc_normal_linear_matches_timm_for_every_role(role):
    _assert_timm(
        init_linear(eqx.nn.Linear(DIM, HIDDEN, key=KEY), "trunc_normal", role, key=KEY)
    )


@pytest.mark.parametrize(
    ("conv", "fan_out"),
    [
        (eqx.nn.Conv(2, DIM, DIM * 2, kernel_size=3, key=KEY), DIM * 2 * 9),
        # PyTorch's fan-out ignores groups: a depthwise weight (C, 1, k, k) has
        # fan-out C * k * k.
        (
            eqx.nn.Conv(2, 1024, 1024, kernel_size=5, groups=1024, key=KEY),
            1024 * 25,
        ),
    ],
)
def test_torchvision_mobilenet_conv_uses_kaiming_normal_over_fan_out(conv, fan_out):
    redrawn = init_conv(conv, "torchvision_mobilenet", key=KEY)
    np.testing.assert_allclose(
        _std(redrawn.weight), math.sqrt(2.0 / fan_out), rtol=STD_RTOL
    )
    np.testing.assert_array_equal(redrawn.bias, 0.0)


def test_torchvision_mobilenet_linear_draws_normal_001_with_zero_bias():
    linear = init_linear(
        eqx.nn.Linear(DIM, HIDDEN, key=KEY), "torchvision_mobilenet", "head", key=KEY
    )
    np.testing.assert_allclose(_std(linear.weight), 0.01, rtol=STD_RTOL)
    np.testing.assert_array_equal(linear.bias, 0.0)


@pytest.mark.parametrize("weight_init", ["default", "timm", "torchvision_mobilenet"])
def test_transposed_conv_keeps_the_default_outside_trunc_normal(weight_init):
    conv = eqx.nn.ConvTranspose(2, DIM, DIM, kernel_size=4, stride=2, key=KEY)
    assert init_conv(conv, weight_init, key=KEY) is conv


def test_init_weights_redraws_every_layer_from_its_own_key():
    keys = jr.split(KEY, 3)
    tree = {
        "convs": (
            eqx.nn.Conv(2, DIM, DIM, kernel_size=3, key=keys[0]),
            eqx.nn.ConvTranspose(2, DIM, DIM, kernel_size=3, key=keys[1]),
        ),
        "mlp": Mlp(DIM, hidden_dim=HIDDEN, key=keys[2]),
        "norm": eqx.nn.LayerNorm(DIM),
    }
    redrawn = init_weights(tree, "trunc_normal", key=KEY)

    assert jax.tree.structure(redrawn) == jax.tree.structure(tree)
    layers = [
        *redrawn["convs"],
        redrawn["mlp"].fc1,
        redrawn["mlp"].fc2,
    ]
    for layer in layers:
        np.testing.assert_allclose(_std(layer.weight), 0.02, rtol=0.1)
        np.testing.assert_array_equal(layer.bias, 0.0)
    # Same-shaped layers draw from different keys.
    assert not np.array_equal(layers[0].weight, layers[1].weight)
    np.testing.assert_array_equal(redrawn["norm"].weight, 1.0)


def test_init_weights_timm_keeps_convolutions_at_the_default_draw():
    conv = eqx.nn.Conv(2, DIM, DIM, kernel_size=3, key=KEY)
    redrawn = init_weights((conv, eqx.nn.Linear(DIM, HIDDEN, key=KEY)), "timm", key=KEY)
    assert redrawn[0] is conv
    _assert_timm(redrawn[1])


def test_masked_key_attention_takes_the_scheme():
    attn = MaskedKeyAttention(DIM, 4, weight_init="timm", key=KEY)
    _assert_timm(attn.qkv)


def test_unknown_scheme_is_rejected():
    with pytest.raises(ValueError, match="Unknown weight_init"):
        Attention(DIM, 4, weight_init="xavier", key=KEY)


class _OwnInitAttention(eqx.Module):
    qkv: eqx.nn.Linear

    def __init__(self, dim, *, key, **kwargs):
        self.qkv = eqx.nn.Linear(dim, 3 * dim, key=key)


def test_block_leaves_layers_without_the_parameter_to_their_own_init():
    block = AttentionBlock(
        DIM, 4, attn_layer=_OwnInitAttention, weight_init="timm", key=KEY
    )
    key_attn, _ = jr.split(KEY)
    np.testing.assert_array_equal(
        block.attn.qkv.weight, _OwnInitAttention(DIM, key=key_attn).qkv.weight
    )
    _assert_timm(block.mlp.fc1)


class _ForwardingAttention(Attention):
    def __init__(self, dim, num_heads, *, key, **kwargs):
        super().__init__(dim, num_heads, key=key, **kwargs)


def test_block_passes_the_scheme_to_a_subclass_that_forwards_kwargs():
    block = AttentionBlock(
        DIM, 4, attn_layer=_ForwardingAttention, weight_init="timm", key=KEY
    )
    _assert_timm(block.attn.qkv)
    _assert_timm(block.attn.proj)


def test_block_ffn_kwargs_scheme_overrides_the_block_scheme_for_the_ffn():
    block = AttentionBlock(
        DIM, 4, weight_init="timm", ffn_kwargs={"weight_init": "jax"}, key=KEY
    )
    _assert_timm(block.attn.qkv)
    _assert_xavier(block.mlp.fc1.weight, DIM, 4 * DIM)
    _assert_mlp_bias(block.mlp.fc1.bias)


def test_chunk_builder_passes_the_scheme_to_every_block():
    chunk = make_transformer_block_chunk(
        depth=2,
        dim=DIM,
        num_heads=4,
        block=AttentionBlock,
        attn_layer=Attention,
        ffn_layer=Mlp,
        mlp_ratio=3.0,
        qkv_bias=True,
        proj_bias=True,
        qk_norm=False,
        attn_drop=0.0,
        proj_drop=0.0,
        act_layer="gelu",
        ffn_bias=True,
        ffn_kwargs={},
        norm_layer="layernorm",
        eps=1e-6,
        drop_path=[0.0, 0.0],
        init_values=None,
        weight_init="jax",
        key=KEY,
    )
    for block in chunk.blocks:
        _assert_xavier(block.mlp.fc1.weight, DIM, HIDDEN)
        _assert_mlp_bias(block.mlp.fc1.bias)
        np.testing.assert_array_equal(block.attn.qkv.bias, 0.0)
