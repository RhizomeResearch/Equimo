import json
import os
import subprocess
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import meristax.vision.models as mxvm
from meristax.serialization import load_weights
from meristax.vision.models.mlla import Mlla
from meristax.vision.models.partialformer import PartialFormer
from meristax.vision.models.shvit import BasicBlock as SHViTBlock
from meristax.vision.models.vit import dinov3_vits16_pretrain_lvd1689m

# Helpers

KEY = jr.PRNGKey(0)
NUM_CLASSES = 10
IMG_64 = jr.normal(KEY, (3, 64, 64))


def _group_norm_groups(module):
    return sorted(
        leaf.groups
        for leaf in jax.tree.leaves(
            module, is_leaf=lambda node: isinstance(node, eqx.nn.GroupNorm)
        )
        if isinstance(leaf, eqx.nn.GroupNorm)
    )


# VisionTransformer


def test_vit_classification():
    key = jr.PRNGKey(0)
    model = mxvm.VisionTransformer(
        img_size=64,
        in_channels=3,
        dim=64,
        patch_size=8,
        num_heads=[2],
        depths=[2],
        num_classes=NUM_CLASSES,
        key=key,
    )
    y = model(IMG_64, key=key, inference=True)
    assert y.shape == (NUM_CLASSES,)
    assert jnp.all(jnp.isfinite(y))


def test_vit_cls_patch_mean_global_pool():
    key = jr.PRNGKey(0)
    model = mxvm.VisionTransformer(
        img_size=64,
        in_channels=3,
        dim=64,
        patch_size=8,
        num_heads=[2],
        depths=[2],
        num_classes=NUM_CLASSES,
        global_pool="cls_patch_mean",
        key=key,
    )
    y = model(IMG_64, key=key, inference=True)

    assert model.head.in_features == 128
    assert y.shape == (NUM_CLASSES,)
    assert jnp.all(jnp.isfinite(y))


def test_vit_rope():
    # RoPE requires dynamic_img_size=True so patch_embed returns (c, h, w)
    # allowing H and W to be read from spatial dims.
    key = jr.PRNGKey(1)
    model = mxvm.VisionTransformer(
        img_size=64,
        in_channels=3,
        dim=64,
        patch_size=8,
        num_heads=2,
        depths=[2],
        num_classes=NUM_CLASSES,
        use_global_pos_embed=False,
        use_local_pos_embed=True,
        dynamic_img_size=True,
        class_token=True,
        reg_tokens=0,
        key=key,
    )
    y_train = model(IMG_64, key=key, inference=False)
    y_infer = model(IMG_64, key=key, inference=True)
    assert y_train.shape == (NUM_CLASSES,)
    assert y_infer.shape == (NUM_CLASSES,)
    assert jnp.all(jnp.isfinite(y_infer))


def test_vit_private_block_runner_preserves_untransformed_features():
    key = jr.PRNGKey(2)
    model = mxvm.VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=16,
        patch_size=8,
        num_heads=2,
        depths=[1, 1],
        num_classes=0,
        use_global_pos_embed=False,
        use_local_pos_embed=True,
        dynamic_img_size=True,
        key=key,
    )
    x = jr.normal(key, (3, 32, 48))
    key_pos, *block_keys = jr.split(key, len(model.blocks) + 1)
    prepared = model._prepare_tokens(
        x,
        key=key_pos,
        mask=None,
        inference=False,
    )
    expected, height, width, rotary = prepared

    for block, block_key in zip(model.blocks, block_keys, strict=True):
        key_pos, key_rope = jr.split(key_pos, 2)
        rotary = model.local_pos_embed.get_factors(
            H=height,
            W=width,
            inference=False,
            key=key_rope,
        )
        expected = block(
            expected,
            rotary=rotary,
            inference=False,
            key=block_key,
        )

    actual = model.features(x, key=key, inference=False)

    assert jnp.array_equal(actual, expected)


def test_vit_intermediate_features_last_block_matches_features():
    key = jr.PRNGKey(2)
    model = mxvm.VisionTransformer(
        img_size=64,
        in_channels=3,
        dim=32,
        patch_size=8,
        num_heads=[2],
        depths=[2],
        num_classes=0,
        key=key,
    )

    intermediates = model.intermediate_features(
        IMG_64,
        key=key,
        inference=True,
        n_last_blocks=2,
    )
    features = model.features(IMG_64, key=key, inference=True)

    assert len(intermediates) == 2
    assert intermediates[-1].shape == features.shape
    assert jnp.allclose(intermediates[-1], features)


def test_vit_forward_features_without_class_token_has_no_cls_token():
    key = jr.PRNGKey(3)
    model = mxvm.VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=16,
        patch_size=8,
        num_heads=[2],
        depths=[1],
        num_classes=0,
        class_token=False,
        reg_tokens=0,
        global_pos_embed_cls=False,
        key=key,
    )
    x = jr.normal(key, (3, 32, 32))

    fwd = model.forward_features(x, key=key, inference=True)

    assert fwd["x_norm_cls_token"] is None
    assert fwd["x_norm_reg_tokens"].shape == (0, 16)
    assert fwd["x_norm_patchtokens"].shape == (16, 16)


# ReduceFormer


def test_reduceformer_with_fused_mbconv_classifies():
    model = mxvm.ReduceFormer(
        in_channels=3,
        widths=[8, 16],
        depths=[1, 1],
        block_types=["conv", "attention"],
        head_dim=8,
        fuse_mbconv=True,
        num_classes=NUM_CLASSES,
        key=KEY,
    )
    y_hat = model(jr.normal(KEY, (3, 32, 32)), key=KEY, inference=True)
    assert y_hat.shape == (NUM_CLASSES,)
    assert jnp.all(jnp.isfinite(y_hat))

    preset = eqx.filter_eval_shape(
        mxvm.reduceformer_backbone_b1,
        in_channels=3,
        num_classes=NUM_CLASSES,
        fuse_mbconv=True,
        key=KEY,
    )
    traced = eqx.filter_eval_shape(
        lambda m, x: m(x, inference=True), preset, jnp.zeros((3, 64, 64))
    )
    assert traced.shape == (NUM_CLASSES,)


# FasterViT


@pytest.mark.parametrize("hat", [False, True])
def test_fastervit_runs_window_stages(hat):
    key = jr.PRNGKey(0)
    model = mxvm.FasterViT(
        img_size=64,
        in_channels=3,
        dim=8,
        in_dim=4,
        num_heads=2,
        hat=hat,
        depths=[1, 1, 2],
        window_size=2,
        ct_size=1,
        num_classes=NUM_CLASSES,
        key=key,
    )

    assert model.features(IMG_64, inference=True).ndim == 2
    assert (
        len(model.intermediate_features(IMG_64, inference=True, n_last_blocks=2)) == 2
    )
    assert model(IMG_64, inference=True).shape == (NUM_CLASSES,)
    assert model(IMG_64, key=key, inference=False).shape == (NUM_CLASSES,)


# SHViT


@pytest.mark.parametrize("norm_layer", ["layernorm", "rmsnorm"])
def test_shvit_classification(norm_layer):
    key = jr.PRNGKey(0)
    model = mxvm.SHViT(
        in_channels=3,
        dim=[8],
        pdim=[4],
        qk_dim=[4],
        depths=[1],
        block_type=["s"],
        norm_layer=norm_layer,
        num_classes=NUM_CLASSES,
        key=key,
    )

    assert model(IMG_64, inference=True).shape == (NUM_CLASSES,)


def test_shvit_block_caps_every_group_norm():
    block = eqx.filter_eval_shape(
        SHViTBlock,
        dim=64,
        qk_dim=16,
        pdim=16,
        block_type="s",
        norm_max_group=4,
        key=KEY,
    )

    # The depthwise conv, the attention's output, the FFN's two convs, and the
    # attention's pre-norm, which normalizes its channels as one group.
    assert _group_norm_groups(block) == [1, 4, 4, 4, 4]


# LowFormer


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        (
            lambda: mxvm.SHViT(
                in_channels=3,
                dim=[64, 128],
                pdim=[16, 32],
                qk_dim=[16, 16],
                depths=[1, 1],
                block_type=["s", "s"],
                norm_max_group=4,
                num_classes=0,
                key=KEY,
            ),
            # SHSA's pre-norm uses a single group, as in the SHViT paper.
            {1, 4},
        ),
        (
            lambda: mxvm.ReduceFormer(
                in_channels=3,
                widths=[16, 32],
                depths=[1, 1],
                block_types=["conv", "attention"],
                head_dim=8,
                norm_max_group=4,
                num_classes=0,
                key=KEY,
            ),
            {4},
        ),
        (
            lambda: mxvm.LowFormer(
                in_channels=3,
                widths=[8, 16, 32],
                depths=[1, 1, 1],
                att_strides=[1, 1, 1],
                block_types=["conv", "conv", "attention"],
                norm_max_group=4,
                num_classes=0,
                key=KEY,
            ),
            # The attention and MLP pre-norms use a single group, as in the
            # LowFormer paper.
            {1, 4},
        ),
    ],
    ids=["shvit", "reduceformer", "lowformer"],
)
def test_models_cap_every_group_norm(build, expected):
    assert set(_group_norm_groups(eqx.filter_eval_shape(build))) == expected


@pytest.mark.parametrize(
    ("variant", "expected"),
    [
        ("lowformer_backbone_b0", (256, 2, 2)),
        ("lowformer_backbone_b1", (256, 2, 2)),
        ("lowformer_backbone_b15", (320, 2, 2)),
        # The official B2 has no blocks in stages 1 and 2, so it keeps their
        # resolution.
        ("lowformer_backbone_b2", (384, 8, 8)),
        ("lowformer_backbone_b3", (512, 2, 2)),
    ],
)
def test_lowformer_presets_follow_the_official_layout(variant, expected):
    model = eqx.filter_eval_shape(getattr(mxvm, variant), num_classes=0, key=KEY)

    features = eqx.filter_eval_shape(
        lambda m, x: m.features(x, inference=True), model, jnp.zeros((3, 64, 64))
    )

    assert features.shape == expected


def test_lowformer_preset_classifies_at_224_pixels():
    model = eqx.filter_eval_shape(
        mxvm.lowformer_backbone_b0, num_classes=NUM_CLASSES, key=KEY
    )

    y_hat = eqx.filter_eval_shape(
        lambda m, x: m(x, inference=True), model, jnp.zeros((3, 224, 224))
    )

    assert y_hat.shape == (NUM_CLASSES,)


# Mlla


def test_mlla_drop_path_schedule_is_per_block():
    """Drop-path rates rise linearly over blocks, not over stages."""
    model = Mlla(
        img_size=32,
        in_channels=3,
        dim=8,
        patch_size=4,
        depths=[1, 1, 2, 1],
        num_heads=[1, 1, 1, 1],
        num_classes=NUM_CLASSES,
        drop_path_rate=0.1,
        key=KEY,
    )
    rates = [
        (block.drop_path1.p, block.drop_path2.p)
        for chunk in model.blocks
        for block in chunk.blocks
    ]

    expected = [0.0, 0.025, 0.05, 0.075, 0.1]
    assert rates == [pytest.approx((rate, rate)) for rate in expected]
    y = model(jr.normal(KEY, (3, 32, 32)), key=KEY, inference=True)
    assert y.shape == (NUM_CLASSES,)
    assert jnp.all(jnp.isfinite(y))


# PartialFormer


def test_partialformer_foreground_ratio_range_spans_the_chunks():
    """A (start, end) ratio range is spread linearly over the chunks."""
    model = PartialFormer(
        img_size=32,
        in_channels=3,
        dim=16,
        num_heads=[1, 2],
        depths=[1, 1],
        foreground_ratios=(0.3, 0.7),
        patch_size=4,
        num_classes=NUM_CLASSES,
        key=KEY,
    )
    assert isinstance(model.blocks, tuple)
    assert [
        block.foreground_ratio for chunk in model.blocks for block in chunk.blocks
    ] == pytest.approx([0.3, 0.7])

    y = model(jr.normal(KEY, (3, 32, 32)), key=KEY, inference=True)
    assert y.shape == (NUM_CLASSES,)
    assert jnp.all(jnp.isfinite(y))


# ConvNeXt


def test_convnext_intermediate_features_and_classification_head():
    model = mxvm.ConvNeXt(
        in_channels=3,
        depths=[1, 1],
        dims=[32, 64],
        num_classes=NUM_CLASSES,
        key=KEY,
    )
    x = jr.normal(KEY, (3, 64, 64))

    intermediates = model.intermediate_features(
        x,
        key=KEY,
        inference=True,
        n_last_blocks=1,
    )

    assert len(intermediates) == 1
    # A stride-4 stem and one stride-2 downsampler.
    assert intermediates[0].shape == (64, 8, 8)
    assert jnp.all(jnp.isfinite(intermediates[0]))
    y = model(x, key=KEY, inference=True)
    assert y.shape == (NUM_CLASSES,)
    assert jnp.all(jnp.isfinite(y))


def test_convnext_bfloat16_training_and_checkpointing_preserve_accuracy():
    model_f32 = mxvm.ConvNeXt(
        in_channels=3,
        depths=[1, 2],
        dims=[8, 16],
        drop_path_rate=0.1,
        act_layer="exactgelu",
        num_classes=0,
        key=KEY,
    )
    model_bf16 = jax.tree.map(
        lambda leaf: leaf.astype(jnp.bfloat16) if eqx.is_inexact_array(leaf) else leaf,
        model_f32,
    )
    x_f32 = jr.normal(jr.PRNGKey(1), (3, 16, 16))
    x_bf16 = x_f32.astype(jnp.bfloat16)

    y_f32 = eqx.filter_jit(lambda m, x: m(x, inference=True))(model_f32, x_f32)
    y_bf16 = eqx.filter_jit(lambda m, x: m(x, inference=True))(model_bf16, x_bf16)
    assert y_bf16.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(y_bf16))
    rel_l2 = float(
        jnp.linalg.norm(y_bf16.astype(jnp.float32) - y_f32) / jnp.linalg.norm(y_f32)
    )
    assert rel_l2 < 0.05

    train_key = jr.PRNGKey(2)

    def loss(model, image, *, checkpoint):
        out = model(image, key=train_key, inference=False, checkpoint=checkpoint)
        return jnp.mean(out.astype(jnp.float32) ** 2)

    val_plain, grad_plain = eqx.filter_jit(
        eqx.filter_value_and_grad(lambda m, x: loss(m, x, checkpoint=False))
    )(model_bf16, x_bf16)
    val_ckpt, grad_ckpt = eqx.filter_jit(
        eqx.filter_value_and_grad(lambda m, x: loss(m, x, checkpoint=True))
    )(model_bf16, x_bf16)

    assert jnp.allclose(val_ckpt, val_plain, rtol=1e-4, atol=1e-4)
    grad_leaves = jax.tree.leaves(eqx.filter(grad_ckpt, eqx.is_array))
    assert grad_leaves
    assert all(jnp.all(jnp.isfinite(g)) for g in grad_leaves)
    for g_ckpt, g_plain in zip(
        grad_leaves,
        jax.tree.leaves(eqx.filter(grad_plain, eqx.is_array)),
        strict=True,
    ):
        assert jnp.allclose(g_ckpt, g_plain, rtol=1e-2, atol=1e-2)


def test_convnext_global_pool_accumulates_in_float32():
    # A 64x64 spatial map of values around 1.0 + 1e-3 swamps a bfloat16 running sum
    # (4096 has ULP 32 in bfloat16), while float32 accumulation preserves the offset.
    model = mxvm.ConvNeXt(
        in_channels=3,
        depths=[1],
        dims=[8],
        num_classes=0,
        key=KEY,
    )
    model_bf16 = jax.tree.map(
        lambda leaf: leaf.astype(jnp.bfloat16) if eqx.is_inexact_array(leaf) else leaf,
        model,
    )
    spatial = jnp.full((8, 64, 64), 1.0, dtype=jnp.bfloat16) + (
        jnp.arange(8, dtype=jnp.bfloat16)[:, None, None] * jnp.bfloat16(0.05)
    )
    spatial = spatial.at[:, 0, 0].add(jnp.bfloat16(0.5))

    class _FixedFeatures(mxvm.ConvNeXt):
        def features(self, x, key=None, inference=None, **kwargs):
            del x, key, inference, kwargs
            return spatial

    stub = _FixedFeatures(in_channels=3, depths=[1], dims=[8], num_classes=0, key=KEY)
    stub = eqx.tree_at(lambda m: m.norm, stub, model_bf16.norm)
    out = stub(jnp.zeros((3, 16, 16), dtype=jnp.bfloat16), inference=True)
    expected_pool = jnp.mean(spatial, axis=(1, 2), dtype=jnp.float32).astype(
        jnp.bfloat16
    )
    expected = model_bf16.norm(expected_pool)
    assert out.dtype == jnp.bfloat16
    assert jnp.array_equal(out, expected)


def test_convnext_multi_device_sharded_bfloat16_training():
    script = """
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import meristax.vision.models as mxvm

devices = jax.devices()
assert len(devices) == 4
k = jr.PRNGKey(0)
model = mxvm.ConvNeXt(
    in_channels=3,
    depths=[1, 1],
    dims=[8, 16],
    drop_path_rate=0.1,
    act_layer="exactgelu",
    num_classes=0,
    key=k,
)
model = jax.tree.map(
    lambda l: l.astype(jnp.bfloat16) if eqx.is_inexact_array(l) else l,
    model,
)
xs = jr.normal(jr.PRNGKey(1), (4, 3, 16, 16), dtype=jnp.bfloat16)
ks = jr.split(jr.PRNGKey(2), 4)

@eqx.filter_jit
def step(m, batch, keys):
    def loss_fn(mod):
        ys = jax.vmap(
            lambda x, key: mod(x, key=key, inference=False, checkpoint=True)
        )(batch, keys)
        return jnp.mean(ys.astype(jnp.float32) ** 2)
    return eqx.filter_value_and_grad(loss_fn)(m)

ref_loss, ref_grads = step(model, xs, ks)

# 1D mesh: Data Parallel + FSDP
mesh_1d = Mesh(devices, ("data",))
data_s = NamedSharding(mesh_1d, P("data"))
rep_s = NamedSharding(mesh_1d, P())
dp_loss, dp_grads = step(
    eqx.filter_shard(model, rep_s),
    jax.device_put(xs, data_s),
    jax.device_put(ks, data_s),
)
np.testing.assert_allclose(float(dp_loss), float(ref_loss), rtol=1e-4, atol=1e-4)

def fsdp_sharding(leaf):
    if not eqx.is_inexact_array(leaf) or leaf.ndim < 2:
        return rep_s
    for ax, dim in enumerate(leaf.shape):
        if dim % 4 == 0:
            spec = [None] * leaf.ndim
            spec[ax] = "data"
            return NamedSharding(mesh_1d, P(*spec))
    return rep_s

m_fsdp = jax.tree.map(
    lambda l: jax.device_put(l, fsdp_sharding(l)) if eqx.is_inexact_array(l) else l,
    model,
)
fsdp_loss, fsdp_grads = step(
    m_fsdp, jax.device_put(xs, data_s), jax.device_put(ks, data_s)
)
np.testing.assert_allclose(float(fsdp_loss), float(ref_loss), rtol=1e-4, atol=1e-4)

# 2D mesh: DP x Channel-parallel (pwconv1 out-channels, pwconv2 in-channels)
mesh_2d = Mesh(np.array(devices).reshape(2, 2), ("data", "model"))
dp2_s = NamedSharding(mesh_2d, P("data"))
rep2_s = NamedSharding(mesh_2d, P())

def tp_sharding(path, leaf):
    if not eqx.is_inexact_array(leaf):
        return leaf
    key_str = jax.tree_util.keystr(path)
    if ".pwconv1.weight" in key_str:
        return jax.device_put(leaf, NamedSharding(mesh_2d, P("model", None, None, None)))
    if ".pwconv1.bias" in key_str:
        return jax.device_put(leaf, NamedSharding(mesh_2d, P("model", None, None)))
    if ".pwconv2.weight" in key_str:
        return jax.device_put(leaf, NamedSharding(mesh_2d, P(None, "model", None, None)))
    return jax.device_put(leaf, rep2_s)

m_tp = jax.tree_util.tree_map_with_path(tp_sharding, model)
tp_loss, tp_grads = step(
    m_tp, jax.device_put(xs, dp2_s), jax.device_put(ks, dp2_s)
)
np.testing.assert_allclose(float(tp_loss), float(ref_loss), rtol=1e-3, atol=1e-3)

for grads in (dp_grads, fsdp_grads, tp_grads):
    leaves = jax.tree.leaves(eqx.filter(grads, eqx.is_array))
    assert leaves and all(bool(jnp.all(jnp.isfinite(g))) for g in leaves)
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = (
        env.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# Reference contracts


@pytest.mark.parametrize(
    ("factory", "periods_dtype"),
    (
        (dinov3_vits16_pretrain_lvd1689m, jnp.float32),
        # The EUPE checkpoints store periods rounded to bfloat16.
        (mxvm.eupe_vits16, jnp.bfloat16),
    ),
    ids=("dinov3", "eupe"),
)
def test_dinov3_local_rope_config_matches_official(factory, periods_dtype):
    # Frequencies are computed from static configuration, so no weights are needed.
    model = eqx.filter_eval_shape(factory, pretrained=False)
    rope = model.local_pos_embed.patch_rope

    D_head = model.dim // 6
    exponents = 2.0 * jnp.arange(D_head // 4, dtype=periods_dtype) / float(D_head // 2)
    expected = (100.0**exponents).astype(jnp.float32)

    assert rope.freqs.dtype == jnp.float32
    assert rope.normalize_coords == "separate"
    assert rope.rescale_coords == 2.0
    np.testing.assert_allclose(
        np.asarray(rope.freqs), np.asarray(expected), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    ("factory", "expected"),
    (
        # timm layers/pos_embed.py resample_abs_pos_embed defaults.
        (mxvm.vit_tiny_patch16_224, ("bicubic", True, 0.0)),
        # dinov2/hub/backbones.py: _make_dinov2_model defaults, and the
        # dinov2_*_reg builders' interpolate_antialias / interpolate_offset.
        (mxvm.dinov2_vits14, ("bicubic", False, 0.1)),
        (mxvm.dinov2_vits14_reg, ("bicubic", True, 0.0)),
        # transformers SiglipVisionEmbeddings.interpolate_pos_encoding.
        (mxvm.siglip2_vitb16_224, ("bicubic", False, 0.0)),
        # tips/pytorch/run_image_encoder_inference.py with
        # image_encoder.interpolate_pos_encoding (mode="bilinear").
        (mxvm.tips_vits14_hr, ("bilinear", True, 0.0)),
        # ViT-5 main.py resizes checkpoint tables with plain bicubic.
        (mxvm.vit5_small, ("bicubic", False, 0.0)),
    ),
    ids=("vit", "dinov2", "dinov2_reg", "siglip2", "tips", "vit5"),
)
def test_learned_pos_embed_resampling_matches_family_reference(factory, expected):
    model = eqx.filter_eval_shape(factory, depths=[1])
    pos_embed = model.global_pos_embed
    interpolation, antialias, offset = expected

    assert (
        pos_embed.interpolation,
        pos_embed.antialias,
        pos_embed.interpolate_offset,
    ) == expected
    # Features at other sizes depend on these options, so they are part of the
    # recorded encoder identity; bicubic without an offset, the only behaviour
    # before these options existed, keeps the earlier records.
    side = model.embed_size * model.patch_embed.patch_size[0]
    metadata = model.feature_metadata(
        jnp.zeros((3, side, side)), endpoint="features", endpoint_options={}
    )
    positions = dict(metadata["positional_configuration"])
    assert positions["global.antialias"] == str(antialias)
    assert positions.get("global.interpolation", "bicubic") == interpolation
    assert float(positions.get("global.interpolate_offset", 0.0)) == offset


def test_dynamic_vit_at_native_size_matches_fixed_size_vit():
    config = {
        "img_size": 32,
        "in_channels": 3,
        "dim": 16,
        "patch_size": 8,
        "num_heads": [2],
        "depths": [1],
        "reg_tokens": 1,
        "num_classes": 0,
        "interpolate_antialias": True,
        "interpolate_offset": 0.1,
        "key": KEY,
    }
    fixed = mxvm.VisionTransformer(**config)
    dynamic = mxvm.VisionTransformer(**config, dynamic_img_size=True)
    image = jr.normal(KEY, (3, 32, 32))

    np.testing.assert_array_equal(
        dynamic.features(image, key=None, inference=True),
        fixed.features(image, key=None, inference=True),
    )


def test_vision_transformer_rejects_unknown_constructor_options():
    with pytest.raises(TypeError, match="local_pos_embed_config"):
        mxvm.VisionTransformer(
            img_size=64,
            in_channels=3,
            dim=64,
            patch_size=8,
            num_heads=[2],
            depths=[2],
            local_pos_embed_config={"rescale_coords": 2.0},
            key=KEY,
        )


def test_lingbot_vits16_rectangular_features():
    model = mxvm.lingbot_vits16()
    image = jr.normal(KEY, (3, 32, 48))
    features = model.forward_features(image, key=KEY, inference=True)

    assert features["x_norm_cls_token"].shape == (384,)
    assert features["x_norm_reg_tokens"].shape == (4, 384)
    assert features["x_norm_patchtokens"].shape == (6, 384)
    assert jnp.isfinite(features["x_norm_patchtokens"]).all()

    metadata = model.feature_metadata(
        image,
        endpoint="intermediate_features",
        endpoint_options={"indices": (2, 5, 8, 11), "apply_norm": True},
    )
    assert metadata["grid_size"] == (2, 3)
    assert metadata["prefix_tokens"] == (
        "cls",
        "register_0",
        "register_1",
        "register_2",
        "register_3",
    )


@pytest.mark.live_reference_parity
def test_lingbot_vits16_matches_pinned_reference():
    directory = Path(
        os.environ.get("MERISTAX_LINGBOT_ARCHIVE_DIR", "~/.cache/meristax/lingbot")
    ).expanduser()
    archive = directory / "lingbot_vits16.tar.lz4"
    if not archive.is_file():
        pytest.skip("converted LingBot-Vision Small checkpoint is not cached locally")

    record = json.loads((directory / "lingbot_vits16.conversion.json").read_text())
    data_dir = Path(__file__).parents[1] / "data"
    reference_path = data_dir / "lingbot_vits16_reference.npz"
    provenance = json.loads((data_dir / "reference_provenance.json").read_text())[
        "fixtures"
    ][reference_path.name]
    assert record["source_code_revision"] == provenance["author_code_revision"]
    assert record["source_checkpoint_revision"] == provenance["upstream"]["revision"]
    assert (
        record["source_checkpoint_sha256"]
        == provenance["upstream"]["checkpoint_sha256"]
    )
    assert record["converted_archive_sha256"] == provenance["converted_archive_sha256"]
    with (
        jax.default_matmul_precision("highest"),
        np.load(reference_path, allow_pickle=False) as reference,
    ):
        model = load_weights(
            mxvm.lingbot_vits16(),
            path=archive,
            expected_sha256=provenance["converted_archive_sha256"],
            expected_model_config=record["model_config"],
        )
        image = jnp.asarray(reference["input"])
        key = jr.PRNGKey(42)
        output = model.forward_features(image, key=key, inference=True)
        values = {
            "class": output["x_norm_cls_token"],
            "registers": output["x_norm_reg_tokens"],
            "patches": output["x_norm_patchtokens"],
            "prenorm": output["x_prenorm"],
        }
        taps = (2, 5, 8, 11)
        raw = model.intermediate_features(image, key=key, inference=True, indices=taps)
        norm = model.intermediate_features(
            image, key=key, inference=True, indices=taps, apply_norm=True
        )
        values.update(
            {f"tap_{tap}_raw": value for tap, value in zip(taps, raw, strict=True)}
        )
        values.update(
            {f"tap_{tap}_norm": value for tap, value in zip(taps, norm, strict=True)}
        )
        for name, value in values.items():
            actual = np.asarray(value)
            expected = reference[name]
            assert actual.shape == expected.shape
            assert actual.dtype == expected.dtype
            np.testing.assert_allclose(
                actual,
                expected,
                atol=provenance["comparison"]["atol"],
                rtol=provenance["comparison"]["rtol"],
            )


# DEQ
#
# DEQ-specific concerns that these tests exercise:
#   * The forward pass composes a fixed-point solve inside a regular forward,
#     so both inference and training modes must behave sanely.
#   * The solver must actually converge — ``aux["error"]`` must land below the
#     configured tolerance, and ``||f(z*, x) - z*||`` must be small.
#   * Gradients must flow through the NeumannPhantom adjoint (the main reason
#     to use a DEQ at all).
#   * Switching injector / stabilizer / strategy via kwargs must work.


@pytest.fixture(scope="module")
def deq_model():
    """Default ``deq_convnext_t`` preset (prenorm_add + projected + entry)."""
    return mxvm.deq_convnext_t(in_channels=3, num_classes=NUM_CLASSES, key=KEY)


@pytest.fixture(scope="module")
def deq_output(deq_model):
    return deq_model(IMG_64, key=KEY, inference=True)


def test_deq_preset_exposes_one_fpi_cell(deq_model):
    from meristax.core.implicit import DEQCell

    # BlockChunk.blocks must be a pytree-friendly tuple.
    assert isinstance(deq_model.blocks, tuple)
    cells = deq_model.get_fpi_cells()
    assert isinstance(cells, tuple)
    assert len(cells) == 1
    assert isinstance(cells[0], DEQCell)


def test_deq_forward_returns_logits_and_solver_aux(deq_output):
    y, auxs = deq_output
    assert y.shape == (NUM_CLASSES,)
    assert jnp.all(jnp.isfinite(y))
    assert isinstance(auxs, list)
    # Default config has one FPI stage.
    assert len(auxs) == 1
    # Downstream regularizers read these entries.
    aux = auxs[0]
    for k in ("z_star", "trajectory", "depth", "error", "key", "x_context", "z0"):
        assert k in aux, f"aux dict missing required key: {k}"
    assert jnp.all(jnp.isfinite(aux["z_star"]))


def test_deq_forward_training_mode():
    """Training forward pass with DropPath enabled.

    The solver reuses a single RNG key across all Picard iterations to freeze
    stochastic ops; without this the fixed point does not exist. This test
    just verifies the training-mode forward runs and produces finite outputs.
    """
    model = mxvm.deq_convnext_t(
        in_channels=3,
        num_classes=NUM_CLASSES,
        drop_path_rate=0.1,
        key=KEY,
    )
    y, auxs = model(IMG_64, key=KEY, inference=False)
    assert y.shape == (NUM_CLASSES,)
    assert jnp.all(jnp.isfinite(y))
    assert len(auxs) == 1


def test_deq_features_return_the_feature_map_and_aux(deq_model):
    feats, auxs = deq_model.features(IMG_64, key=KEY, inference=True)
    assert feats.ndim == 3
    assert jnp.all(jnp.isfinite(feats))
    assert len(auxs) == 1


def test_deq_solver_converges(deq_output):
    """Solver must report convergence below tolerance and not burn max_steps."""
    aux = deq_output[1][0]
    # The preset solves to 1e-3 within 50 steps; give an order of magnitude slack.
    assert float(aux["error"]) < 1e-2, f"solver error: {float(aux['error']):.2e}"
    # If depth ≈ max_steps, the solver ran out of budget without converging.
    assert int(aux["depth"]) < 50


def test_deq_fixed_point_consistency(deq_model, deq_output):
    """At convergence, ``f(z*, x) ≈ z*`` must hold within solver tolerance."""
    aux = deq_output[1][0]
    z_star = aux["z_star"]
    (cell,) = deq_model.get_fpi_cells()

    z_next = cell(z_star, aux["x_context"], inference=True, key=aux["key"])
    rel = float(jnp.linalg.norm(z_next - z_star) / (jnp.linalg.norm(z_star) + 1e-8))
    assert rel < 1e-2, f"|f(z*) - z*| / |z*| = {rel:.2e}"


def test_deq_gradients_finite_and_nonzero(deq_model):
    """Backward pass through DEQ must produce finite, non-zero gradients.

    This is the canonical DEQ smoke test: if the implicit-differentiation
    adjoint is broken, gradients will be NaN, inf, or uniformly zero.
    """

    def loss_fn(m, x):
        y, _ = m(x, key=KEY, inference=True)
        return jnp.mean(y**2)

    grads = eqx.filter_jit(eqx.filter_grad(loss_fn))(deq_model, IMG_64)
    leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
    assert len(leaves) > 0
    assert all(jnp.all(jnp.isfinite(g)) for g in leaves), "NaN/Inf in gradients"
    assert any(jnp.any(g != 0) for g in leaves), "All-zero gradients"


def test_deq_jit_matches_eager_with_the_same_key(deq_model, deq_output):
    """The model traces under filter_jit and is deterministic for a fixed key.

    Non-determinism here would mean the fixed point does not exist.
    """

    @eqx.filter_jit
    def forward(m, x, k):
        y, _ = m(x, key=k, inference=True)
        return y

    y = forward(deq_model, IMG_64, KEY)
    assert y.shape == (NUM_CLASSES,)
    np.testing.assert_allclose(y, deq_output[0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "injector,stabilizer,strategy",
    [
        # Pre-norm + damped projection.
        ("prenorm_add", "damped_projected", "entry"),
        # Projection stabilizer alone bounds the iterate even with trivial injection.
        ("add", "projected", "entry"),
        # Projection at every block.
        ("add", "projected", "per_block"),
        # Gated injector (init_gate=0.5) is a damped Picard at init;
        # projection on top gives a belt-and-suspenders setup.
        ("gated", "projected", "entry"),
        # Projection + damping with a projected forcing term.
        ("proj_add", "damped_projected", "entry"),
    ],
)
def test_deq_injector_stabilizer_strategy_combos(injector, stabilizer, strategy):
    """Each well-posed (injector, stabilizer, strategy) combo must converge.

    Combos that lack **any** bounding mechanism — e.g. ``add + identity`` or
    ``proj_add + damped`` — are deliberately absent: ConvNeXt blocks with
    ``LayerScale(1e-6)`` are near-identity, so without at least one of
    {pre-norm on z, projection on output, convex-mix gate with init_gate < 1}
    the Picard iteration ``z_{k+1} ≈ z_k + x`` diverges linearly and burns
    through ``max_steps``. That's expected behavior, not a bug — the minimal
    combo is the library's simple default for general use, and
    architecture-specific presets (like ``deq_convnext_t``) layer bounding on
    top. For a finiteness-only smoke matrix over all 32 combos, see
    ``test_implicit.py::test_deqblock_all_combinations_run``.
    """
    model = mxvm.deq_convnext_t(
        in_channels=3,
        num_classes=NUM_CLASSES,
        fpi_injector=injector,
        fpi_stabilizer=stabilizer,
        fpi_strategy=strategy,
        key=KEY,
    )
    y, auxs = model(IMG_64, key=KEY, inference=True)
    assert y.shape == (NUM_CLASSES,)
    assert jnp.all(jnp.isfinite(y))
    # Every well-posed combo must converge within the solver's budget.
    assert int(auxs[0]["depth"]) < 50
