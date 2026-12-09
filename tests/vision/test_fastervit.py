"""FasterViT and its hierarchical-attention (HAT) block against the reference.

Reference: NVlabs/FasterViT ``fastervit/models/faster_vit.py`` at 22154cc.
"""

import math

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import meristax.vision.models as mxvm
from meristax.vision.layers.attention import HATBlock
from meristax.vision.models.fastervit import Downsample
from support.parameters import num_parameters

KEY = jr.PRNGKey(0)
DIM = 8


# (dim, in_dim, depths, num_heads, layer_scale, do_propagation) of the
# reference faster_vit_{0..6}_224 builders (lines 977-1250), all with
# window_size 7, ct_size 2 and hat [False, False, True, False]. The counts are
# sum(p.numel() for p in model.parameters()) of those builders; for presets 0-3
# they round to the README's 31.4M, 53.4M, 75.9M and 159.5M, while the README
# lists 424.6M, 975.5M and 1360.0M for presets 4-6.
REFERENCE_PRESETS = {
    0: ((64, 64, [2, 3, 6, 5], [2, 4, 8, 16], None, False), 31_404_840),
    1: ((80, 32, [1, 3, 8, 5], [2, 4, 8, 16], None, False), 53_366_696),
    2: ((96, 64, [3, 3, 8, 5], [2, 4, 8, 16], None, False), 75_923_816),
    3: ((128, 64, [3, 3, 12, 5], [2, 4, 8, 16], 1e-5, True), 159_547_944),
    4: ((196, 64, [3, 3, 12, 5], [4, 8, 16, 32], 1e-5, True), 365_555_712),
    5: ((320, 64, [3, 3, 12, 5], [4, 8, 16, 32], 1e-5, True), 957_520_552),
    6: ((320, 64, [3, 3, 16, 8], [4, 8, 16, 32], 1e-5, True), 1_360_328_872),
}


@pytest.mark.parametrize("preset", sorted(REFERENCE_PRESETS))
def test_parameter_count_matches_reference_preset(preset):
    (dim, in_dim, depths, num_heads, layer_scale, propagate), expected = (
        REFERENCE_PRESETS[preset]
    )
    model = eqx.filter_eval_shape(
        lambda key: mxvm.FasterViT(
            img_size=224,
            in_channels=3,
            dim=dim,
            in_dim=in_dim,
            num_heads=num_heads,
            hat=[False, False, True, False],
            depths=depths,
            window_size=7,
            ct_size=2,
            init_values=layer_scale,
            do_propagation=propagate,
            num_classes=1000,
            key=key,
        ),
        KEY,
    )

    assert num_parameters(model) == expected


def test_downsample_normalizes_channels_before_its_convolution():
    # The reference Downsample applies LayerNorm2d first, so a per-pixel
    # positive scale and shift of the channels leaves the output unchanged.
    downsample = Downsample(DIM, key=KEY)
    x = jr.normal(KEY, (DIM, 4, 4))
    scale = jnp.exp(jr.normal(jr.PRNGKey(1), (1, 4, 4)))
    shift = jr.normal(jr.PRNGKey(2), (1, 4, 4))

    out = downsample(x)

    assert out.shape == (2 * DIM, 2, 2)
    np.testing.assert_allclose(downsample(x * scale + shift), out, atol=1e-4)


def _zero(module, *getters):
    for get in getters:
        module = eqx.tree_at(get, module, replace_fn=jnp.zeros_like)
    return module


def _uniform_value_attention(block):
    """Zero queries, keys and every branch but the window attention's values.

    Queries and keys of zero leave only the position bias in the logits, the
    values are the normalized tokens and the projection is the identity, so a
    query whose bias row is zero returns the mean of its window's normalized
    tokens. The position embeddings and the carrier-token attention and MLP
    add nothing.
    """
    block = _zero(
        block,
        lambda b: b.pos_embed.cpb_mlp.layers[2].weight,
        lambda b: b.hat_pos_embed.cpb_mlp.layers[2].weight,
        lambda b: (b.hat_attn.proj.weight, b.hat_attn.proj.bias),
        lambda b: (b.hat_mlp.fc2.weight, b.hat_mlp.fc2.bias),
        lambda b: (b.mlp.fc2.weight, b.mlp.fc2.bias),
        lambda b: b.attn.qkv.bias,
    )
    qkv = jnp.zeros((3 * DIM, DIM)).at[2 * DIM :].set(jnp.eye(DIM))
    block = eqx.tree_at(lambda b: b.attn.qkv.weight, block, qkv)
    block = eqx.tree_at(lambda b: b.attn.proj.weight, block, jnp.eye(DIM))
    return eqx.tree_at(lambda b: b.attn.proj.bias, block, replace_fn=jnp.zeros_like)


def _layer_norm(x):
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)


def test_each_window_attends_with_its_own_carrier_tokens_placed_first():
    # Reference HAT.forward (lines 662-701): ct_window hands every window its
    # ct_size**2 carrier tokens, torch.cat((ct, x)) puts them before the window
    # tokens, where PosEmbMLPSwinv2D pads the bias with zeros (lines 296-299),
    # and the block returns the carrier tokens after this joint attention.
    sr_ratio, ct_size, window_size = 2, 2, 2
    block = _uniform_value_attention(
        HATBlock(
            DIM,
            num_heads=2,
            window_size=window_size,
            sr_ratio=sr_ratio,
            ct_size=ct_size,
            key=KEY,
        )
    )
    windows, per_window = sr_ratio**2, ct_size**2
    x = jr.normal(jr.PRNGKey(1), (windows, window_size**2, DIM))
    ct = jr.normal(jr.PRNGKey(2), (windows * per_window, DIM))

    x_out, ct_out = eqx.filter_jit(block)(x, ct, inference=True)

    ct_windows = np.asarray(ct).reshape(windows, per_window, DIM)
    joint = np.concatenate([ct_windows, np.asarray(x)], axis=1)
    mean = _layer_norm(joint).mean(axis=1, keepdims=True)
    expected_ct = (ct_windows + mean).reshape(-1, DIM)
    np.testing.assert_allclose(ct_out, expected_ct, rtol=1e-5, atol=1e-5)
    # Window tokens get the position bias, so they do not average uniformly.
    assert not np.allclose(x_out, np.asarray(x) + mean, atol=1e-3)


def test_last_block_propagates_carrier_tokens_with_pytorch_nearest_upsampling():
    # Reference lines 697-700: the last block adds gamma1 times the carrier
    # tokens upsampled by nn.Upsample(mode="nearest"), which reads source index
    # floor(i * ct_size / window_size): rows and columns 0, 0, 1 for 2 -> 3.
    kwargs = {
        "dim": DIM,
        "num_heads": 2,
        "window_size": 3,
        "sr_ratio": 2,
        "ct_size": 2,
        "init_values": 0.5,
        "last": True,
        "key": KEY,
    }
    plain = HATBlock(**kwargs, do_propagation=False)
    propagating = HATBlock(**kwargs, do_propagation=True)
    x = jr.normal(jr.PRNGKey(1), (4, 9, DIM))
    ct = jr.normal(jr.PRNGKey(2), (16, DIM))

    x_plain, ct_out = eqx.filter_jit(plain)(x, ct, inference=True)
    x_propagated, ct_propagated = eqx.filter_jit(propagating)(x, ct, inference=True)

    source = np.array([0, 0, 1])
    grid = np.asarray(ct_out).reshape(4, 2, 2, DIM)
    expected = 0.5 * grid[:, source][:, :, source].reshape(4, 9, DIM)
    np.testing.assert_array_equal(ct_propagated, ct_out)
    np.testing.assert_allclose(x_propagated - x_plain, expected, atol=1e-5)


def test_drop_path_draws_once_per_window():
    # timm DropPath draws one decision per row of the reference's windowed
    # batch (lines 83-87 and 690-691), so identical windows diverge in training.
    block = HATBlock(DIM, num_heads=2, window_size=2, drop_path=0.5, key=KEY)
    x = jnp.tile(jr.normal(jr.PRNGKey(1), (1, 4, DIM)), (16, 1, 1))

    call = eqx.filter_jit(block)
    trained, _ = call(x, None, key=jr.PRNGKey(2), inference=False)
    evaluated, _ = call(x, None, inference=True)

    assert not np.allclose(trained, trained[:1])
    np.testing.assert_allclose(
        evaluated, np.broadcast_to(evaluated[:1], evaluated.shape), atol=1e-6
    )


def test_block_without_hierarchy_returns_carrier_tokens_untouched():
    # Reference HAT.forward (lines 662-701) only touches the carrier tokens
    # when sr_ratio > 1; otherwise it returns them as given.
    block = HATBlock(DIM, num_heads=2, window_size=2, key=KEY)
    x = jr.normal(jr.PRNGKey(1), (4, 4, DIM))
    ct = jr.normal(jr.PRNGKey(2), (4, DIM))

    x_out, ct_out = block(x, ct, inference=True)
    x_alone, _ = block(x, None, inference=True)

    assert ct_out is ct
    np.testing.assert_array_equal(x_out, x_alone)


def test_block_defaults_to_exact_gelu():
    # The reference HAT and its Mlp default to nn.GELU, the erf form
    # (lines 376-384 and 571-590).
    block = HATBlock(DIM, num_heads=2, window_size=2, key=KEY)

    np.testing.assert_allclose(
        block.mlp.act_layer(jnp.asarray(1.0)), 0.5 * (1 + math.erf(2**-0.5)), rtol=1e-6
    )
