"""Canonical tiny-model cases shared by cross-cutting contract tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
from meristax.audio.models import AudioSpectrogramTransformer
from meristax.language.models import CausalTextTransformer, TextTransformerEncoder
from meristax.tabular.models import TabPFN
from meristax.timeseries.models import T0
from meristax.vision.models import (
    DEQ,
    PMT,
    AttNet,
    ConvNeXt,
    EoMT,
    FasterViT,
    IFormer,
    LowFormer,
    Mlla,
    MobileNetv3,
    PartialFormer,
    PMTConfig,
    ReduceFormer,
    Sam3,
    SHViT,
    VisionTransformer,
    Vssd,
)
from support import tabpfn
from support.init_signal import with_signal


@dataclass(frozen=True)
class ModelInvocation:
    model: Any
    args: tuple[jax.Array, ...]
    kwargs: dict[str, Any]
    spec: mxft.FeatureSpec
    native_features: Callable[[], jax.Array]
    key: jax.Array

    @cached_property
    def expected(self) -> jax.Array:
        """Features pooled from the model's native endpoint.

        Computed on first use: an eager forward pass costs seconds, and most
        contracts built on these cases never read it.
        """
        return self.native_features()


@dataclass(frozen=True)
class ModelCase:
    modality: str
    registry_name: str
    build: Callable[[jax.Array], ModelInvocation]
    supports_low_precision: bool = True
    low_precision_limitation: str | None = None
    onnx_batched: bool = True
    onnx_batch_limitation: str | None = None


# The tiny cases stay well within this in bfloat16; a model that loses precision
# misses it by orders of magnitude.
BFLOAT16_RELATIVE_ERROR = 0.05


def _keys(key: jax.Array, count: int = 2) -> tuple[jax.Array, ...]:
    return tuple(jr.split(key, count))


def _token_invocation(
    model: Any,
    sample: jax.Array,
    *,
    key: jax.Array,
) -> ModelInvocation:
    return ModelInvocation(
        model=model,
        args=(sample,),
        kwargs={},
        spec=mxft.FeatureSpec("features", "BNC", "all", "global_avg"),
        native_features=lambda: jnp.mean(
            model.features(sample, key=key, inference=True), axis=0
        ),
        key=key,
    )


# Meristax swaps the references' BatchNorm for GroupNorm with at most 32
# groups. With one channel per group, every channel of the norm's output
# averages to its bias over space, so the global-average features of a model
# whose residual stream ends in such norms reduce to biases. The narrow
# GroupNorm models below cap the group count, or are wide enough, to put
# several channels in each group.
def _spatial_invocation(
    model: Any,
    sample: jax.Array,
    *,
    key: jax.Array,
) -> ModelInvocation:
    return ModelInvocation(
        model=model,
        args=(sample,),
        kwargs={},
        spec=mxft.FeatureSpec("features", "BCHW", "all", "global_avg"),
        native_features=lambda: jnp.mean(
            model.features(sample, key=key, inference=True), axis=(1, 2)
        ),
        key=key,
    )


def _build_vit(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    model = VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=8,
        patch_size=8,
        num_heads=2,
        depths=[1],
        reg_tokens=1,
        num_classes=0,
        key=model_key,
    )
    sample = jr.normal(sample_key, (3, 16, 16))
    return ModelInvocation(
        model=model,
        args=(sample,),
        kwargs={},
        spec=mxft.FeatureSpec(
            "forward_features",
            "BNC",
            "patches",
            "mean_patch",
        ),
        native_features=lambda: jnp.mean(
            model.forward_features(sample, key=model_key, inference=True)[
                "x_norm_patchtokens"
            ],
            axis=0,
        ),
        key=model_key,
    )


def _build_eomt(key: jax.Array) -> ModelInvocation:
    backbone_key, model_key, sample_key = jr.split(key, 3)
    backbone = VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=8,
        patch_size=8,
        num_heads=2,
        depths=[2],
        reg_tokens=1,
        num_classes=0,
        dynamic_img_size=True,
        key=backbone_key,
    )
    model = EoMT(
        backbone, 3, num_queries=2, num_blocks=1, key=model_key, masked_attention=False
    )
    sample = jr.normal(sample_key, (3, 16, 16))
    return ModelInvocation(
        model=model,
        args=(sample,),
        kwargs={},
        spec=mxft.FeatureSpec("features", "BNC", "all", "global_avg"),
        native_features=lambda: jnp.mean(
            model.features(sample, key=model_key, inference=True), axis=0
        ),
        key=model_key,
    )


def _build_pmt(key: jax.Array) -> ModelInvocation:
    backbone_key, model_key, sample_key = jr.split(key, 3)
    backbone = VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=8,
        patch_size=8,
        num_heads=2,
        depths=[2],
        reg_tokens=1,
        num_classes=0,
        dynamic_img_size=True,
        use_local_pos_embed=True,
        global_pos_embed_reg=True,
        key=backbone_key,
    )
    model = PMT(
        backbone,
        3,
        key=model_key,
        config=PMTConfig.small(
            dim=8,
            num_heads=2,
            hidden_dim=8,
            taps=(0, 1),
            num_queries=2,
            num_blocks=2,
        ),
    )
    sample = jr.normal(sample_key, (3, 16, 16))
    return ModelInvocation(
        model=model,
        args=(sample,),
        kwargs={},
        spec=mxft.FeatureSpec("features", "BNC", "all", "global_avg"),
        native_features=lambda: jnp.mean(model.features(sample), axis=0),
        key=model_key,
    )


def _build_ast(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    model = AudioSpectrogramTransformer(
        input_fdim=16,
        input_tdim=16,
        dim=8,
        patch_size=8,
        fstride=8,
        tstride=8,
        num_heads=2,
        depths=[1],
        num_classes=0,
        key=model_key,
    )
    sample = jr.normal(sample_key, (16, 16))
    return ModelInvocation(
        model=model,
        args=(sample,),
        kwargs={},
        spec=mxft.FeatureSpec(
            "forward_features",
            "BNC",
            "frames",
            "mean_frame",
        ),
        native_features=lambda: jnp.mean(
            model.forward_features(sample, key=model_key, inference=True)[
                "x_norm_patchtokens"
            ],
            axis=0,
        ),
        key=model_key,
    )


def _build_fastervit(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    model = FasterViT(
        img_size=32,
        in_channels=3,
        dim=16,
        in_dim=8,
        num_heads=1,
        hat=False,
        # The first two stages hold only GroupNorm convolution blocks; a third
        # runs attention blocks on their output.
        depths=[1, 1, 1],
        window_size=2,
        ct_size=1,
        num_classes=0,
        key=model_key,
    )
    return _token_invocation(
        model,
        jr.normal(sample_key, (3, 32, 32)),
        key=model_key,
    )


def _build_partialformer(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    # At 32 pixels the second stage is a single patch, whose foreground is
    # empty, so its attention would see the query token alone.
    model = PartialFormer(
        img_size=64,
        in_channels=3,
        dim=16,
        num_heads=[1, 2],
        depths=[1, 1],
        foreground_ratios=0.5,
        patch_size=4,
        num_classes=0,
        key=model_key,
    )
    # Tokens are ranked by their channel mean after norm1, which is zero for
    # every token while the norm keeps its identity init, so the ranking would
    # follow rounding noise.
    model = with_signal(model, ".norm1.weight", jr.fold_in(model_key, 1))
    return _token_invocation(
        model,
        jr.normal(sample_key, (3, 64, 64)),
        key=model_key,
    )


def _build_mlla(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    model = Mlla(
        img_size=32,
        in_channels=3,
        dim=8,
        patch_size=4,
        depths=[1, 1],
        num_heads=[1, 2],
        num_classes=0,
        key=model_key,
    )
    # The reference's trunc_normal(std=0.02) output projection shrinks the
    # linear-attention branch so far that its weights barely reach the output.
    # The noise outweighs the draw, so tests/vision/test_weight_init.py, not
    # this case, checks that projection's init scale.
    model = with_signal(model, ".out_proj.weight", jr.fold_in(model_key, 1))
    return _token_invocation(
        model,
        jr.normal(sample_key, (3, 32, 32)),
        key=model_key,
    )


def _build_vssd(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    model = Vssd(
        img_size=32,
        in_channels=3,
        dim=8,
        d_state=8,
        patch_size=4,
        depths=[1, 1],
        num_heads=[1, 2],
        attentions_layers=("mamba2mixer", "attention"),
        num_classes=0,
        key=model_key,
    )
    # A fresh projection makes B and C so small that the SSD state term is
    # negligible beside the D skip connection.
    # The noise outweighs the draw, so tests/vision/test_weight_init.py, not
    # this case, checks that projection's init scale.
    model = with_signal(model, ".attn.in_proj.weight", jr.fold_in(model_key, 1))
    return _token_invocation(
        model,
        jr.normal(sample_key, (3, 32, 32)),
        key=model_key,
    )


def _build_attnet(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    model = AttNet(
        in_channels=3,
        # AttNet has no group cap; 64 channels put two in each of 32 groups.
        dims=[64],
        depths=[1],
        exp_rates=[2],
        kernel_sizes=[3],
        glu_dwconv=[False],
        glu_norm=[False],
        num_classes=0,
        key=model_key,
    )
    # LayerScales start at 1e-6, and the reference's trunc_normal(std=0.02)
    # projections make ATConv's dynamic kernels, and so its kernel difference,
    # too small to reach the output. The noise outweighs the projections' draw,
    # so tests/vision/test_weight_init.py, not this case, checks their init
    # scale.
    model = with_signal(
        model,
        (".ls1.gamma", ".ls2.gamma", ".kernel_gen.weight", ".token_mixer.proj.weight"),
        jr.fold_in(model_key, 1),
    )
    return _spatial_invocation(
        model,
        jr.normal(sample_key, (3, 32, 32)),
        key=model_key,
    )


def _build_convnext(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    model = ConvNeXt(
        in_channels=3,
        depths=[1],
        dims=[8],
        num_classes=0,
        key=model_key,
    )
    # LayerScales start at 1e-6.
    model = with_signal(model, ".ls.gamma", jr.fold_in(model_key, 1))
    return _spatial_invocation(
        model,
        jr.normal(sample_key, (3, 16, 16)),
        key=model_key,
    )


def _build_iformer(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    model = IFormer(
        in_channels=3,
        modules=["iformerblock"],
        module_kwargs=[{"kernel_size": 3, "expand_ratio": 2}],
        downsamplers=["iformerstem"],
        downsampler_kwargs=[{}],
        # IFormer has no group cap; 64 channels put two in each of 32 groups.
        dims=[64],
        depths=[1],
        num_classes=0,
        key=model_key,
    )
    return _spatial_invocation(
        model,
        jr.normal(sample_key, (3, 32, 32)),
        key=model_key,
    )


def _build_lowformer(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    model = LowFormer(
        in_channels=3,
        widths=[8],
        depths=[1],
        att_strides=[1],
        block_types=["attention"],
        attention_type="softmax",
        norm_max_group=2,
        num_classes=0,
        key=model_key,
    )
    # The reference starts the local branch's last norm at zero.
    model = with_signal(
        model, ".local.point_conv.norm.weight", jr.fold_in(model_key, 1)
    )
    return _spatial_invocation(
        model,
        jr.normal(sample_key, (3, 16, 16)),
        key=model_key,
    )


def _build_mobilenetv3(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    model = MobileNetv3(
        in_channels=3,
        # The widened last convolution has 96 channels in 32 groups.
        layers_config=[
            (8, 3, 16, 16, False, "relu", 2),
            (16, 3, 32, 16, True, "hard_swish", 1),
        ],
        last_channels=8,
        num_classes=0,
        key=model_key,
    )
    return _spatial_invocation(
        model,
        jr.normal(sample_key, (3, 16, 16)),
        key=model_key,
    )


def _build_reduceformer(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    model = ReduceFormer(
        in_channels=3,
        widths=[32],
        depths=[1],
        block_types=["attention"],
        head_dim=8,
        norm_max_group=2,
        num_classes=0,
        key=model_key,
    )
    # The reference starts the local branch's last norm at zero.
    model = with_signal(
        model, ".local_module.point_conv.norm.weight", jr.fold_in(model_key, 1)
    )
    return _spatial_invocation(
        model,
        jr.normal(sample_key, (3, 32, 32)),
        key=model_key,
    )


def _build_shvit(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    # The stem starts at dim // 8 channels, and a single channel's norm scale is
    # undone by the next norm, so 16 is the narrowest width it responds at.
    model = SHViT(
        in_channels=3,
        dim=[16],
        pdim=[4],
        qk_dim=[4],
        depths=[1],
        block_type=["s"],
        norm_max_group=2,
        num_classes=0,
        key=model_key,
    )
    # The reference starts every residual branch's last norm at zero.
    model = with_signal(
        model,
        (
            ".conv.module.layers[1].weight",
            ".mixer.module.proj.layers[2].weight",
            ".ffn.conv2.norm.weight",
        ),
        jr.fold_in(model_key, 1),
    )
    return _spatial_invocation(
        model,
        jr.normal(sample_key, (3, 32, 32)),
        key=model_key,
    )


def _build_text_transformer(key: jax.Array) -> ModelInvocation:
    model_key, _ = _keys(key)
    model = TextTransformerEncoder(
        dim=8,
        mlp_ratio=2.0,
        depth=1,
        num_heads=2,
        vocab_size=32,
        key=model_key,
    )
    ids = jnp.asarray([1, 2, 3, 4])
    padding_mask = jnp.asarray([0, 0, 0, 1])
    return ModelInvocation(
        model=model,
        args=(ids, padding_mask),
        kwargs={},
        spec=mxft.FeatureSpec(
            "features",
            "BTC",
            "all",
            "mean_token",
            mask_field="padding_mask",
        ),
        native_features=lambda: model(ids, padding_mask, key=model_key, inference=True),
        key=model_key,
    )


def _build_tabpfn(key: jax.Array) -> ModelInvocation:
    model_key, x_key, y_key = _keys(key, 3)
    model = tabpfn.with_signal(
        TabPFN(
            num_classes=4,
            dim=8,
            depths=(1, 1, 1),
            num_heads=(1, 1, 1),
            num_inducing_points=2,
            feature_group_size=2,
            num_cls_tokens=1,
            num_kv_heads_test=1,
            decoder_head_dim=4,
            decoder_num_heads=1,
            mlp_ratio=2.0,
            key=model_key,
        )
    )
    x = jr.normal(x_key, (5, 4))
    y = jr.randint(y_key, (5,), 0, 4)
    return ModelInvocation(
        model=model,
        args=(x, y),
        kwargs={"n_train": 3},
        spec=mxft.FeatureSpec("__call__", "BC", "all", None),
        native_features=lambda: model(x, y, n_train=3, key=model_key, inference=True),
        key=model_key,
    )


def _build_t0(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    model = T0(
        embed_dim=8,
        num_layers=2,
        num_heads=2,
        mlp_hidden_dim=16,
        patch_size=4,
        group_every_n=2,
        dropout=0.0,
        key=model_key,
    )
    values = jr.normal(sample_key, (2, 8))
    mask = jnp.zeros(values.shape, dtype=jnp.int8)
    # Both variates share a group, or the group attention sees one token.
    group_ids = jnp.zeros(values.shape, dtype=jnp.int32)
    variate_type = jnp.zeros(values.shape, dtype=jnp.int32)
    return ModelInvocation(
        model=model,
        args=(values, mask, group_ids, variate_type),
        kwargs={},
        spec=mxft.FeatureSpec("features", "BNC", "all", "mean_token"),
        native_features=lambda: jnp.mean(
            model.features(
                values, mask, group_ids, variate_type, key=model_key, inference=True
            ),
            axis=0,
        ),
        key=model_key,
    )


def _build_deq(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    model = DEQ(
        in_channels=3,
        depths=[1],
        dims=[8],
        block_types=["fpi"],
        modules=["convnextblock"],
        module_kwargs=[{}],
        downsamplers=["convnextstem"],
        downsampler_kwargs=[{}],
        fpi_injector="add",
        fpi_stabilizer="identity",
        fpi_strategy="entry",
        fpi_maxsteps=2,
        num_classes=0,
        key=model_key,
    )
    # LayerScales start at 1e-6.
    model = with_signal(model, ".ls.gamma", jr.fold_in(model_key, 1))
    sample = jr.normal(sample_key, (3, 16, 16))
    return ModelInvocation(
        model=model,
        args=(sample,),
        kwargs={"n_last_blocks": 1},
        spec=mxft.FeatureSpec(
            "intermediate_features",
            "BCHW",
            "all",
            "global_avg",
            layer_aggregation={"method": "last"},
        ),
        native_features=lambda: jnp.mean(
            model.intermediate_features(
                sample, key=model_key, inference=True, n_last_blocks=1
            )[-1],
            axis=(1, 2),
        ),
        key=model_key,
    )


def _build_causal_text_transformer(key: jax.Array) -> ModelInvocation:
    model_key, _ = _keys(key)
    model = CausalTextTransformer(
        dim=8,
        mlp_ratio=2.0,
        depth=1,
        num_heads=2,
        vocab_size=32,
        context_length=4,
        out_dim=4,
        act_layer="exactgelu",
        key=model_key,
    )
    ids = jnp.asarray([1, 2, 3, 0])
    padding_mask = jnp.asarray([False, False, False, True])
    return ModelInvocation(
        model=model,
        args=(ids, padding_mask),
        kwargs={},
        spec=mxft.FeatureSpec(
            "features",
            "BTC",
            "all",
            "mean_token",
            mask_field="padding_mask",
        ),
        native_features=lambda: jnp.mean(
            model.features(ids, padding_mask, key=model_key, inference=True)[:3],
            axis=0,
        ),
        key=model_key,
    )


def _build_sam3(key: jax.Array) -> ModelInvocation:
    model_key, sample_key = _keys(key)
    model = Sam3(
        key=model_key,
        in_channels=3,
        img_size=56,
        patch_size=14,
        embed_dim=16,
        depth=2,
        num_heads=2,
        mlp_features=32,
        window_size=2,
        global_blocks=(1,),
        dim=16,
        head_num_heads=2,
        ffn_features=32,
        geometry_depth=1,
        fusion_depth=1,
        decoder_depth=1,
        num_queries=2,
        two_way_depth=1,
        memory_depth=1,
        memory_heads=2,
        memory_start_channels=1,
        memory_fuser_depth=1,
        num_slots=2,
    )
    return _spatial_invocation(
        model,
        jr.normal(sample_key, (3, 56, 56)),
        key=model_key,
    )


MODEL_CASES = (
    ModelCase("audio", "ast", _build_ast),
    ModelCase("language", "text_transformer_encoder", _build_text_transformer),
    ModelCase("tabular", "tabpfn", _build_tabpfn),
    ModelCase("timeseries", "t0", _build_t0),
    ModelCase("vision", "attnet", _build_attnet),
    ModelCase("vision", "convnext", _build_convnext),
    ModelCase("vision", "deq", _build_deq),
    ModelCase("vision", "fastervit", _build_fastervit),
    ModelCase("vision", "iformer", _build_iformer),
    ModelCase("vision", "lowformer", _build_lowformer),
    ModelCase("vision", "mlla", _build_mlla),
    ModelCase("vision", "mobilenetv3", _build_mobilenetv3),
    ModelCase("vision", "partialformer", _build_partialformer),
    ModelCase("vision", "reduceformer", _build_reduceformer),
    ModelCase("vision", "shvit", _build_shvit),
    ModelCase("vision", "vit", _build_vit),
    ModelCase("vision", "vssd", _build_vssd),
    ModelCase("vision", "eomt", _build_eomt),
    ModelCase("vision", "pmt", _build_pmt),
    ModelCase("language", "causal_text_transformer", _build_causal_text_transformer),
    ModelCase("vision", "sam3", _build_sam3),
)


def extract_features(
    invocation: ModelInvocation,
    *args: jax.Array,
    key: jax.Array | None,
) -> jax.Array:
    return mxft.extract_features(
        invocation.model,
        *args,
        feature_spec=invocation.spec,
        key=key,
        inference=True,
        **invocation.kwargs,
    )


def assert_low_precision_matches_float32(invocation: ModelInvocation) -> None:
    """Run the case in bfloat16 and compare it with the float32 output."""

    def to_bfloat16(value):
        return value.astype(jnp.bfloat16) if eqx.is_inexact_array(value) else value

    low_precision = replace(
        invocation,
        model=jax.tree.map(to_bfloat16, invocation.model),
        args=tuple(jax.tree.map(to_bfloat16, arg) for arg in invocation.args),
    )
    output = extract_features(
        low_precision,
        *low_precision.args,
        key=low_precision.key,
    )
    assert output.dtype == jnp.bfloat16
    assert jnp.all(jnp.isfinite(output))
    reference = extract_features(invocation, *invocation.args, key=invocation.key)
    difference = output.astype(jnp.float32) - reference.astype(jnp.float32)
    relative_error = jnp.linalg.norm(difference) / jnp.linalg.norm(reference)
    assert relative_error < BFLOAT16_RELATIVE_ERROR, float(relative_error)


TRANSFORM_CASES = tuple(
    case
    for case in MODEL_CASES
    if case.registry_name
    in {"mlla", "convnext", "text_transformer_encoder", "tabpfn", "t0", "deq"}
)
