"""Tests for meristax.vision.layers.attention."""

import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from meristax.core.layers import Attention as CoreAttention
from meristax.core.layers import AttentionBlock as CoreAttentionBlock
from meristax.core.layers import (
    DropPath,
    Mamba2Mixer,
    Mlp,
    RotaryFactors,
    SwiGlu,
    SwiGluFused,
)
from meristax.core.layers import get_layer as get_core_layer
from meristax.core.layers.norm import LayerScale
from meristax.vision.layers import get_layer as get_vision_layer
from meristax.vision.layers.attention import (
    MMSA,
    SHMA,
    SHSA,
    SQA,
    Attention,
    AttentionBlock,
    ConvAttention,
    HATBlock,
    LinearAngularAttention,
    LinearAttention,
    LowFormerBlock,
    MaskedKeyAttention,
    MllaBlock,
    PartialFormerBlock,
    RFAttention,
    RFAttentionBlock,
    SHMABlock,
    WindowedAttention,
    get_attn,
    get_attn_block,
)
from meristax.vision.models.partialformer import BlockChunk as PartialFormerChunk
from meristax.vision.models.reduceformer import ReduceFormer
from support.jaxpr import assert_prng_free_jaxpr

KEY = jr.PRNGKey(0)
DIM = 32
NUM_HEADS = 4
SEQLEN = 16
H, W = 4, 4


class _PartialScale(eqx.Module):
    scale: float

    def __call__(self, x, *args, **kwargs):
        return x * self.scale


@pytest.mark.parametrize("patch_size", (1, 2))
@pytest.mark.parametrize("ratio", (0.0, 0.5, 1.0))
@pytest.mark.parametrize("dtype", (jnp.float32, jnp.bfloat16))
def test_partialformer_restores_ranked_patches(patch_size, ratio, dtype):
    model = PartialFormerBlock(4, 1, ratio, patch_size, key=KEY)
    model = eqx.tree_at(
        lambda m: (m.posemb, m.mmsa, m.sqa, m.mlp),
        model,
        (
            _PartialScale(1.0),
            _PartialScale(2.0),
            _PartialScale(3.0),
            _PartialScale(0.0),
        ),
    )
    model = jax.tree.map(
        lambda leaf: leaf.astype(dtype) if eqx.is_array(leaf) else leaf, model
    )
    grid = 4 // patch_size
    scores = np.tile([3.0, 1.0, 3.0, 2.0], grid * grid // 4)
    # Stable ties in the primary ranking must retain their original patch order.
    foreground = np.argsort(-scores, kind="stable")[: int(len(scores) * ratio)]
    scales = np.full(len(scores), 3.0)
    scales[foreground] = 2.0

    def to_tokens(patches):
        image = np.repeat(
            np.repeat(patches.reshape(grid, grid), patch_size, 0), patch_size, 1
        )
        return jnp.broadcast_to(jnp.asarray(image, dtype=dtype).reshape(16, 1), (16, 4))

    x, multipliers = to_tokens(scores), to_tokens(scales)
    qa = jnp.ones((1, 4), dtype=dtype)
    call = lambda x: model(x, qa, inference=True)
    for out, qa_out in (call(x), eqx.filter_jit(call)(x)):
        assert out.dtype == qa_out.dtype == dtype
        assert jnp.array_equal(out, x + x * multipliers)
        assert jnp.array_equal(qa_out, jnp.zeros_like(qa))
    grad = jax.grad(lambda x: call(x)[0].astype(jnp.float32).sum())(x)
    assert jnp.array_equal(grad, 1 + multipliers)


def test_partialformer_chunk_gives_a_stochastic_downsampler_its_own_key():
    seen_keys = []

    class _KeyRecordingDownsampler(eqx.Module):
        def __init__(self, in_dim, key):
            del in_dim, key

        def __call__(self, x, *, inference, key):
            seen_keys.append(key)
            return x

    chunk = PartialFormerChunk(
        0,
        dim=4,
        downsampler=_KeyRecordingDownsampler,
        downsampler_contains_dropout=True,
        key=KEY,
    )
    parent_key = jr.PRNGKey(7)
    chunk(jnp.ones((16, 4)), jnp.ones((1, 4)), key=parent_key, inference=False)

    (downsampler_key,) = seen_keys
    # The parent key is split for the chunk's other stochastic layers, and a
    # downsampler splitting it again would draw those same subkeys.
    assert not jnp.array_equal(downsampler_key, parent_key)


def test_reduceformer_stem_conv_and_stem_block_draw_different_keys():
    seen_keys = []

    class _KeyRecorder(eqx.Module):
        def __call__(self, x, *, inference, key):
            seen_keys.append(key)
            return x

    model = ReduceFormer(
        3, [8, 16], [1, 1], ["conv", "conv"], dropout=0.5, num_classes=None, key=KEY
    )
    model = eqx.tree_at(
        lambda m: (m.conv_stem, m.block_stem), model, (_KeyRecorder(), _KeyRecorder())
    )
    model.features(jnp.ones((8, 8, 8)), key=jr.PRNGKey(7), inference=False)

    conv_stem_key, block_stem_key = seen_keys
    assert not jnp.array_equal(conv_stem_key, block_stem_key)


class TestAttentionLayers:
    @pytest.mark.parametrize(
        "cls, kwargs",
        [
            (Attention, {"dim": DIM, "num_heads": NUM_HEADS, "qk_norm": False}),
            (Attention, {"dim": DIM, "num_heads": NUM_HEADS, "qk_norm": True}),
            (
                WindowedAttention,
                {"dim": DIM, "num_heads": NUM_HEADS, "resolution": 4, "seq_len": 16},
            ),
            (SHSA, {"dim": DIM, "qk_dim": 8, "pdim": 8}),
            (SHMA, {"dim": DIM, "num_heads": 1}),
            (
                LinearAttention,
                {"input_resolution": (4, 4), "dim": DIM, "num_heads": NUM_HEADS},
            ),
            (MMSA, {"dim": DIM, "num_heads": NUM_HEADS}),
            (SQA, {"dim": DIM, "num_heads": NUM_HEADS}),
            (LinearAngularAttention, {"dim": DIM, "num_heads": NUM_HEADS}),
            (RFAttention, {"in_channels": DIM, "out_channels": DIM}),
            (ConvAttention, {"in_channels": DIM}),
        ],
    )
    def test_attention_forward(self, cls, kwargs):
        key = KEY
        model = cls(**kwargs, key=key)

        if cls in (SHSA, SHMA, RFAttention, ConvAttention):
            x = jr.normal(key, (DIM, H, W))
        else:
            x = jr.normal(key, (SEQLEN, DIM))

        if cls is (SQA):
            q = jr.normal(key, (1, DIM))
            assert_prng_free_jaxpr(
                lambda value: model(value, q, key=key, inference=True), x
            )
            out = model(x, q, key=key, inference=True)
        else:
            assert_prng_free_jaxpr(
                lambda value: model(value, key=key, inference=True), x
            )
            out = model(x, key=key, inference=True)
        assert out.shape == x.shape
        assert jnp.all(jnp.isfinite(out))

    @pytest.mark.parametrize(
        "cls, kwargs",
        [
            (AttentionBlock, {"dim": DIM, "num_heads": NUM_HEADS}),
            (
                HATBlock,
                {"dim": DIM, "num_heads": NUM_HEADS, "window_size": 4, "sr_ratio": 2},
            ),
            (SHMABlock, {"dim": DIM}),
            (
                MllaBlock,
                {"dim": DIM, "input_resolution": (4, 4), "num_heads": NUM_HEADS},
            ),
            (
                PartialFormerBlock,
                {
                    "dim": DIM,
                    "num_heads": NUM_HEADS,
                    "foreground_ratio": 0.5,
                    "patch_size": 2,
                },
            ),
            (RFAttentionBlock, {"in_channels": DIM}),
            (LowFormerBlock, {"dim": DIM}),
        ],
    )
    def test_block_forward(self, cls, kwargs):
        key = KEY
        model = cls(**kwargs, key=key)

        if cls in (SHMABlock, RFAttentionBlock, LowFormerBlock):
            x = jr.normal(key, (DIM, H, W))
        else:
            x = jr.normal(key, (SEQLEN, DIM))

        if cls == HATBlock:
            sr_ratio = kwargs["sr_ratio"]
            ct_size = kwargs.get("ct_size", 1)
            ct_total = ct_size**2 * sr_ratio**2
            ct = jr.normal(key, (ct_total, DIM))
            assert_prng_free_jaxpr(
                lambda value: model(value, ct, key=key, inference=True), x
            )
            out, ct_out = model(x, ct, key=key, inference=True)
            assert out.shape == x.shape
            assert ct_out.shape == ct.shape
        elif cls == PartialFormerBlock:
            qa = jr.normal(key, (1, DIM))
            assert_prng_free_jaxpr(
                lambda value: model(value, qa, key=key, inference=True), x
            )
            out, qa_out = model(x, qa, key=key, inference=True)
            assert out.shape == x.shape
            assert qa_out.shape == qa.shape
        else:
            assert_prng_free_jaxpr(
                lambda value: model(value, key=key, inference=True), x
            )
            out = model(x, key=key, inference=True)
            assert out.shape == x.shape

        assert jnp.all(jnp.isfinite(out))

    def test_mlla_block_output_depends_on_attention(self):
        block = MllaBlock(DIM, input_resolution=(H, W), num_heads=NUM_HEADS, key=KEY)
        doubled_attn = jax.tree.map(
            lambda leaf: leaf * 2 if eqx.is_inexact_array(leaf) else leaf, block.attn
        )
        perturbed = eqx.tree_at(lambda b: b.attn, block, doubled_attn)
        x = jr.normal(jr.PRNGKey(1), (SEQLEN, DIM))

        out = block(x, inference=True)
        perturbed_out = perturbed(x, inference=True)

        assert not jnp.allclose(out, perturbed_out)

    @pytest.mark.parametrize("use_dwc", (True, False))
    def test_mlla_block_residual_stream_includes_first_position_encoding(self, use_dwc):
        # Zero layer scales silence the attention and MLP branches, leaving only the
        # residual stream and its two convolutional position encodings.
        block = MllaBlock(
            DIM,
            input_resolution=(H, W),
            num_heads=NUM_HEADS,
            use_dwc=use_dwc,
            init_values=0.0,
            key=KEY,
        )
        x = jr.normal(jr.PRNGKey(1), (SEQLEN, DIM))

        def position_encoding(conv, tokens):
            grid = tokens.T.reshape(DIM, H, W)
            return conv(grid).reshape(DIM, SEQLEN).T

        after_first = x + position_encoding(block.cpe1, x)
        expected = after_first + position_encoding(block.cpe2, after_first)

        assert jnp.allclose(block(x, inference=True), expected, atol=1e-5)

    def test_registry(self):
        assert get_attn("attention") is Attention
        assert get_attn_block("attentionblock") is AttentionBlock

    @pytest.mark.parametrize(
        "make_block,expected_groups",
        [
            # The attention and MLP pre-norms use one group, as in LowFormer;
            # the attention's depthwise conv and both convs of the fused
            # MBConv are capped.
            (
                lambda: LowFormerBlock(dim=64, norm_max_group=4, key=KEY),
                [1, 1, 4, 4, 4],
            ),
            # Only the unfused MBConv's pointwise conv is normalized at 256
            # channels.
            (lambda: LowFormerBlock(dim=256, norm_max_group=4, key=KEY), [1, 1, 4, 4]),
            # The output projection.
            (lambda: RFAttention(64, 64, norm_max_group=4, key=KEY), [4]),
            # The output projection, plus the MBConv's pointwise conv.
            (lambda: RFAttentionBlock(64, norm_max_group=4, key=KEY), [4, 4]),
        ],
        ids=["lowformer-block", "lowformer-block-unfused", "rf-attention", "rf-block"],
    )
    def test_cap_every_group_norm(self, make_block, expected_groups):
        # Group counts are static, so no weights need to be initialized.
        block = eqx.filter_eval_shape(make_block)
        groups = sorted(
            leaf.groups
            for leaf in jax.tree_util.tree_leaves(
                block, is_leaf=lambda node: isinstance(node, eqx.nn.GroupNorm)
            )
            if isinstance(leaf, eqx.nn.GroupNorm)
        )

        assert groups == expected_groups

    @pytest.mark.parametrize(
        "dim,num_heads,head_dim",
        [(20, 1, 10), (64, 1, 32), (128, 2, 32), (160, 2, 40), (256, 4, 32)],
    )
    def test_conv_attention_heads_follow_lowformer(self, dim, num_heads, head_dim):
        # One head per 30 channels of the halved width, each half as wide as
        # an even split of the input.
        attn = eqx.filter_eval_shape(ConvAttention, dim, key=KEY)

        assert (attn.num_heads, attn.head_dim) == (num_heads, head_dim)
        assert attn.qkv.layers[1].out_channels == 3 * num_heads * head_dim

    def test_conv_attention_keeps_each_heads_qkv_contiguous(self):
        attn = ConvAttention(128, att_kernel=3, att_stride=1, fuse=True, key=KEY)
        x = jr.normal(KEY, (128, 6, 6))
        heads, head_dim = attn.num_heads, attn.head_dim

        # LowFormer reshapes the projection to (heads, 3 * head_dim, pixels)
        # and splits each head's rows into its query, key and value.
        qkv = attn.qkv(x).reshape(heads, 3 * head_dim, 36)
        q, k, v = (part.transpose(0, 2, 1) for part in jnp.split(qkv, 3, axis=1))
        weights = jax.nn.softmax(q @ k.transpose(0, 2, 1) / head_dim**0.5, axis=-1)
        values = (weights @ v).transpose(0, 2, 1).reshape(heads * head_dim, 6, 6)
        expected = attn.upsample(values)

        assert jnp.allclose(attn(x, inference=True), expected, atol=1e-5)

    @pytest.mark.parametrize("att_stride", [1, 2])
    def test_conv_attention_keeps_odd_input_sizes(self, att_stride):
        attn = ConvAttention(
            32, att_kernel=5, att_stride=att_stride, fuse=False, key=KEY
        )

        assert attn(jr.normal(KEY, (32, 7, 9)), inference=True).shape == (32, 7, 9)

    def test_rf_attention_initialises_each_scale_independently(self):
        attn = RFAttention(DIM, DIM, scales=(3, 3), key=KEY)
        first, second = attn.aggreg

        assert first.weight.shape == second.weight.shape
        assert not jnp.allclose(first.weight, second.weight)

    def test_standard_attention_reuses_core_implementation(self):
        assert Attention is CoreAttention
        assert AttentionBlock is CoreAttentionBlock
        assert get_attn("attention") is CoreAttention
        assert get_attn_block("attentionblock") is CoreAttentionBlock

    def test_zero_init_values_retains_zero_layer_scale(self):
        block = AttentionBlock(DIM, NUM_HEADS, init_values=0.0, key=KEY)

        assert isinstance(block.ls1, LayerScale)
        assert isinstance(block.ls2, LayerScale)
        assert jnp.array_equal(block.ls1.gamma, jnp.zeros((DIM,)))
        assert jnp.array_equal(block.ls2.gamma, jnp.zeros((DIM,)))

    @pytest.mark.parametrize("qk_norm", [False, True])
    def test_standard_attention_mask_rope_and_dropout(self, qk_norm):
        model = Attention(
            DIM,
            NUM_HEADS,
            qk_norm=qk_norm,
            attn_drop=0.2,
            proj_drop=0.2,
            key=KEY,
        )
        x = jr.normal(KEY, (SEQLEN, DIM))
        angles = jr.normal(KEY, (H * W, DIM // NUM_HEADS))
        mask = jnp.tril(jnp.ones((1, SEQLEN, SEQLEN), dtype=bool))

        inference_output = model(
            x,
            mask=mask,
            rotary=RotaryFactors(
                sin=jnp.sin(angles),
                cos=jnp.cos(angles),
                layout="split_half",
            ),
            key=KEY,
            inference=True,
        )
        training_output = model(
            x,
            mask=mask,
            rotary=RotaryFactors(
                sin=jnp.sin(angles),
                cos=jnp.cos(angles),
                layout="split_half",
            ),
            key=KEY,
            inference=False,
        )

        assert inference_output.shape == training_output.shape == x.shape
        assert jnp.all(jnp.isfinite(inference_output))
        assert jnp.all(jnp.isfinite(training_output))
        assert not jnp.array_equal(inference_output, training_output)

    @pytest.mark.parametrize("batch_shape", [(), (2,)])
    def test_masked_key_attention_drops_only_the_key_bias(self, batch_shape):
        # With normalized keys, a key bias changes the attention weights.
        model = MaskedKeyAttention(DIM, NUM_HEADS, qk_norm=True, key=KEY)
        bias = jr.normal(jr.PRNGKey(1), (3 * DIM,))
        model = eqx.tree_at(lambda m: m.qkv.bias, model, bias)
        expected_model = CoreAttention(DIM, NUM_HEADS, qk_norm=True, key=KEY)
        expected_model = eqx.tree_at(
            lambda m: m.qkv.bias, expected_model, bias.at[DIM : 2 * DIM].set(0.0)
        )
        biased_model = eqx.tree_at(lambda m: m.qkv.bias, expected_model, bias)
        x = jr.normal(jr.PRNGKey(2), (*batch_shape, SEQLEN, DIM))

        out = model(x, key=None, inference=True)

        assert out.shape == x.shape
        assert jnp.allclose(out, expected_model(x, key=None, inference=True), atol=1e-6)
        assert not jnp.allclose(
            out, biased_model(x, key=None, inference=True), atol=1e-3
        )

    def test_standard_attention_batched_matches_vmap(self):
        model = Attention(DIM, NUM_HEADS, qk_norm=True, key=KEY)
        x = jr.normal(jr.PRNGKey(1), (3, SEQLEN, DIM))
        mask = jnp.broadcast_to(
            jnp.tril(jnp.ones((SEQLEN, SEQLEN), dtype=bool)),
            (x.shape[0], SEQLEN, SEQLEN),
        )

        batched = model(x, mask=mask, key=KEY, inference=True)
        vmapped = jax.vmap(
            lambda sample, sample_mask: model(
                sample,
                mask=sample_mask,
                key=KEY,
                inference=True,
            )
        )(x, mask)

        assert batched.shape == x.shape
        assert jnp.allclose(batched, vmapped, rtol=1e-5, atol=1e-6)

    def test_standard_attention_fully_masked_rows_have_zero_contribution(self):
        model = Attention(DIM, NUM_HEADS, proj_bias=False, key=KEY)
        x = jr.normal(jr.PRNGKey(1), (2, SEQLEN, DIM))
        mask = jnp.ones((2, SEQLEN, SEQLEN), dtype=bool)
        mask = mask.at[0, 3].set(False)

        batch_mask_output = model(x, mask=mask, key=KEY, inference=True)
        head_mask_output = model(
            x,
            mask=mask[..., None, :, :],
            key=KEY,
            inference=True,
        )

        assert jnp.all(jnp.isfinite(batch_mask_output))
        assert jnp.array_equal(batch_mask_output[0, 3], jnp.zeros((DIM,)))
        assert jnp.array_equal(batch_mask_output, head_mask_output)

    def test_standard_attention_validates_rotary_sequence_length(self):
        model = Attention(DIM, NUM_HEADS, key=KEY)
        x = jr.normal(jr.PRNGKey(1), (2, SEQLEN, DIM))
        rotary = RotaryFactors(
            sin=jnp.zeros((SEQLEN - 1, DIM // NUM_HEADS)),
            cos=jnp.ones((SEQLEN - 1, DIM // NUM_HEADS)),
            layout="split_half",
        )

        with pytest.raises(ValueError, match="sequence length"):
            model(x, rotary=rotary, key=KEY, inference=True)

    def test_linear_attention_supports_configured_rectangular_grid(self):
        model = LinearAttention((2, 3), DIM, NUM_HEADS, key=KEY)
        x = jr.normal(KEY, (6, DIM))

        output = model(x, key=KEY, inference=True)

        assert output.shape == x.shape
        with pytest.raises(ValueError, match="configured grid"):
            model(jnp.ones((5, DIM)), key=KEY, inference=True)

    def test_layer_registry_is_scoped_by_modality(self):
        assert get_core_layer("attention") is CoreAttention
        assert get_vision_layer("attention") is Attention

    @pytest.mark.parametrize(
        "name, cls",
        [
            ("mlp", Mlp),
            ("layernorm", eqx.nn.LayerNorm),
            ("droppath", DropPath),
            ("mamba2mixer", Mamba2Mixer),
        ],
    )
    def test_vision_layer_registry_includes_shared_core_families(self, name, cls):
        assert get_vision_layer(name) is cls

    def test_unknown_layer_lists_only_names_in_scope(self):
        with pytest.raises(ValueError) as core_error:
            get_core_layer("missing")
        with pytest.raises(ValueError) as vision_error:
            get_vision_layer("missing")

        assert "convnextblock" not in str(core_error.value)
        assert "convnextblock" in str(vision_error.value)

    def test_vision_registry_import_failure_is_surfaced(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "meristax.vision.layers.convolution", None)

        with pytest.raises(ModuleNotFoundError, match="convolution"):
            get_vision_layer("attention")

    def test_low_precision(self):
        model = Attention(DIM, NUM_HEADS, key=KEY)
        model = jax.tree_util.tree_map(
            lambda leaf: (
                leaf.astype(jnp.bfloat16) if eqx.is_inexact_array(leaf) else leaf
            ),
            model,
        )
        x = jr.normal(KEY, (SEQLEN, DIM)).astype(jnp.bfloat16)
        out = model(x, key=KEY, inference=True)
        assert out.dtype == jnp.bfloat16
        assert jnp.all(jnp.isfinite(out))


def test_windowed_shma_runs_without_a_key_under_inference():
    attention = SHMA(DIM, num_heads=1, window_size=4, key=KEY)
    x = jnp.ones((DIM, 8, 8))
    assert attention(x, key=None, inference=True).shape == (DIM, 8, 8)


_TOKENS = (SEQLEN, DIM)
_FEATURE_MAP = (DIM, H, W)
_HAT_CARRIER_TOKENS = jr.normal(jr.PRNGKey(3), (4, DIM))
_SQA_QUERY = jr.normal(jr.PRNGKey(4), (1, DIM))

# (layer factory taking dropout keywords, input shape, extra positional inputs).
_KEYED_LAYERS = {
    "attention": (lambda **d: CoreAttention(DIM, NUM_HEADS, key=KEY, **d), _TOKENS, ()),
    "attention_block": (
        lambda **d: CoreAttentionBlock(DIM, NUM_HEADS, key=KEY, **d),
        _TOKENS,
        (),
    ),
    "mlp": (
        lambda **d: Mlp(DIM, key=KEY, dropout_rate=d.get("proj_drop", 0.0)),
        _TOKENS,
        (),
    ),
    "swiglu": (
        lambda **d: SwiGlu(DIM, key=KEY, dropout_rate=d.get("proj_drop", 0.0)),
        _TOKENS,
        (),
    ),
    "swiglu_fused": (
        lambda **d: SwiGluFused(DIM, key=KEY, dropout_rate=d.get("proj_drop", 0.0)),
        _TOKENS,
        (),
    ),
    "windowed_attention": (
        lambda **d: WindowedAttention(
            DIM, NUM_HEADS, resolution=4, seq_len=SEQLEN, key=KEY, **d
        ),
        _TOKENS,
        (),
    ),
    "hat_block": (
        lambda **d: HATBlock(DIM, NUM_HEADS, window_size=4, sr_ratio=2, key=KEY, **d),
        _TOKENS,
        (_HAT_CARRIER_TOKENS,),
    ),
    "shma": (lambda **d: SHMA(DIM, num_heads=1, key=KEY, **d), _FEATURE_MAP, ()),
    "shma_block": (lambda **d: SHMABlock(DIM, key=KEY, **d), _FEATURE_MAP, ()),
    "mmsa": (lambda **d: MMSA(DIM, NUM_HEADS, key=KEY, **d), _TOKENS, ()),
    "sqa": (lambda **d: SQA(DIM, NUM_HEADS, key=KEY, **d), _TOKENS, (_SQA_QUERY,)),
    "linear_angular_attention": (
        lambda **d: LinearAngularAttention(DIM, NUM_HEADS, key=KEY, **d),
        _TOKENS,
        (),
    ),
    "rf_attention": (
        lambda **d: RFAttention(DIM, DIM, key=KEY, proj_drop=d.get("proj_drop", 0.0)),
        _FEATURE_MAP,
        (),
    ),
    "rf_attention_block": (
        lambda **d: RFAttentionBlock(DIM, key=KEY, drop_path=d.get("proj_drop", 0.0)),
        _FEATURE_MAP,
        (),
    ),
}


def _build_with_dropout(name):
    dropout = {"attn_drop": 0.1, "proj_drop": 0.1}
    if name in ("shma", "shma_block"):
        dropout = {"attn_drop": 0.1}
    return _KEYED_LAYERS[name][0](**dropout)


@pytest.mark.parametrize("name", [*_KEYED_LAYERS, "mamba2_mixer"])
def test_layer_runs_without_a_key_under_inference(name):
    if name == "mamba2_mixer":
        layer, shape, extra = Mamba2Mixer(DIM, head_dim=8, key=KEY), _TOKENS, ()
    else:
        _, shape, extra = _KEYED_LAYERS[name]
        layer = _build_with_dropout(name)
    x = jr.normal(jr.PRNGKey(1), shape)

    keyless = layer(x, *extra, inference=True)
    keyed = layer(x, *extra, key=jr.PRNGKey(2), inference=True)

    for out, ref in zip(jax.tree.leaves(keyless), jax.tree.leaves(keyed), strict=True):
        assert jnp.array_equal(out, ref)


# RFAttention's only random part is its SingleConvBlock projection, which follows the
# convolution-block convention of substituting a fixed key instead of raising.
@pytest.mark.parametrize(
    "name", [name for name in _KEYED_LAYERS if name != "rf_attention"]
)
def test_stochastic_layer_requires_a_key_outside_inference(name):
    _, shape, extra = _KEYED_LAYERS[name]
    layer = _build_with_dropout(name)
    x = jr.normal(jr.PRNGKey(1), shape)

    with pytest.raises(ValueError, match="PRNG key is required"):
        layer(x, *extra, inference=False)
