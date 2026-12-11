# meristax.vision.models

## Overview

Vision model architectures built from [`../layers`](../layers/EGM.md) and `meristax.core.layers`: plain and hierarchical
Vision Transformers, convolutional and hybrid backbones, a deep-equilibrium model, two query-based segmentation heads
(EoMT and PMT), and SAM 3.1 promptable segmentation and tracking. Every architecture class registers itself with
`meristax.registry.register_model(name, modality="vision")`. Named presets (for example `vit_small_patch16_224`,
`dinov3_vitb16_pretrain_lvd1689m`, `convnext_tiny`) are thin factories over per-file config registries and delegate
construction and optional pretrained loading to `meristax.core.factory.build_model_variant`. The package `__init__.py`
auto-imports every module and merges each module's `__all__` into the package namespace.

## Interface

### Package wiring

- `__init__.py` re-exports `get_model_cls` and `register_model` from `meristax.registry`, then imports every submodule
  found by `pkgutil.iter_modules` (skipping `registry`) and merges each module's `__all__`. Adding a module with a
  correct `__all__` is all that is needed to export it. `[__init__.py:__all__]`
- Registered model names: `vit` `[vit.py:VisionTransformer]`, `convnext` `[convnext.py:ConvNeXt]`, `deq` `[deq.py:DEQ]`,
  `eomt` `[eomt.py:EoMT]`, `pmt` `[pmt.py:PMT]`, `fastervit` `[fastervit.py:FasterViT]`, `iformer`
  `[iformer.py:IFormer]`, `lowformer` `[lowformer.py:LowFormer]`, `mlla` `[mlla.py:Mlla]`, `vssd` `[vssd.py:Vssd]`,
  `attnet` `[attnet.py:AttNet]`, `mobilenetv3` `[mobilenet.py:MobileNetv3]`, `partialformer`
  `[partialformer.py:PartialFormer]`, `reduceformer` `[reduceformer.py:ReduceFormer]`, `shvit` `[shvit.py:SHViT]`,
  `sam3` `[sam3/model.py:Sam3]`.

### Vision Transformer (`vit.py`)

- `VisionTransformer(img_size, in_channels, dim, patch_size, num_heads, depths, *, key, ...)`: class, register, and mask
  tokens; optional learned absolute position embedding and/or local RoPE; string layer names resolved through the layer
  registries. `[vit.py:VisionTransformer]`
- The learned position embedding follows `interpolate_mode`, `interpolate_antialias` and `interpolate_offset`
  (constructor defaults bicubic, `False`, `0.0`), and `_VIT_REGISTRY` pins each family to its reference: `vit_*` timm
  `resample_abs_pos_embed` (bicubic, antialias); `dinov2_*` hub defaults (bicubic, offset 0.1); `dinov2_*_reg` hub
  register builders (bicubic, antialias, no offset); `siglip2_*` Hugging Face
  `SiglipVisionEmbeddings.interpolate_pos_encoding` (plain bicubic); `tips_*` the TIPS PyTorch inference script
  (bilinear, antialias); `vit5_*` ViT-5 `main.py` checkpoint resize (plain bicubic). These only affect
  `dynamic_img_size=True` inputs off `img_size`, and RoPE-only models (no learned embedding) neither use nor validate
  them. `[vit.py:_VIT_REGISTRY]`, `[vit.py:_DINOV2_REG_BASE_CFG]`
- Random initialization: `global_pos_embed.weight`, `cls_token` and `reg_tokens` are zero-mean normals with std
  `pos_embed_init_std` (`None` for `dim ** -0.5`), `cls_token_init_std` and `reg_tokens_init_std`; `mask_token` starts
  at zero. The constructor defaults (0.02, 1e-6, 1e-6) are timm's `VisionTransformer.init_weights`, which DINOv2 shares.
  `_VIT_REGISTRY` overrides them per family: `dinov3_*`, `lingbot_*` and `eupe_*` set class and register tokens to 0.02
  (they have no position table); `siglip2_*` sets `pos_embed_init_std=None` (big_vision `normal(1/sqrt(width))`);
  `vit5_*` sets all three to 0.02; `tips_*` follows the Scenic training code rather than the PyTorch port, with
  `pos_embed_init_std=None`, zero class/register tokens, and `pos_embed_prefix_init_std=0.0`, which zeroes the table's
  class row (Scenic has two zero class tokens and adds its table to the patches only, scenic/models/vit.py lines 81-89
  and 110-118 at bf10a73). `pos_embed_prefix_init_std` (default `None`, the table's std) sets the std of the table's
  rows for prefix tokens. The references' `trunc_normal_(a=-2, b=2)` bounds are absolute and lie beyond any float32
  normal draw at these stds, so plain normals match. `[vit.py:VisionTransformer]`, `[vit.py:_VIT_REGISTRY]`,
  `[_embedding.py:build_token_embeddings]`
- Random linear and patch-convolution weights follow `weight_init` (default `"timm"`, schemes in
  `meristax.core.layers.weight_init`): block linears and the head draw `normal(0.02)` with zero biases, as timm's
  `init_weights_vit_timm`, DINOv2 (e1277af), DINOv3 (6876159), EUPE (7319b8b), LingBot-Vision (151e463) and ViT-5
  (b7b0796) do, and the patch convolution keeps the PyTorch default draw. `siglip2_*` and `tips_*` set `"jax"`
  (big_vision 7f662ce and TIPS Scenic bf10a73): xavier-uniform kernels with q, k and v drawn as separate projections,
  zero attention biases, `normal(1e-6)` MLP biases, a zero head and a `lecun_normal` patch convolution with a zero bias.
  `tips_*` also sets `init_values=1.0` (Scenic has no layer scale; the port uses 1.0). EoMT and PMT built on a random
  ViT inherit its scheme. `[vit.py:VisionTransformer]`, `[vit.py:_VIT_REGISTRY]`
- Endpoints, all on one unbatched `[C, H, W]` image: `__call__(x, key=None, inference=None) -> [num_classes]`;
  `features(x, key=None, mask=None, inference=None) -> [seqlen, dim]` (pre-norm tokens, order cls, registers, patches,
  or cls, patches, registers when `num_suffix_tokens > 0`);
  `intermediate_features(x, ..., indices=None, n_last_blocks=None, apply_norm=False)`; `forward_features(x) -> dict`
  (`x_norm_cls_token`, `x_norm_reg_tokens`, `x_norm_patchtokens`, `x_norm_suffix_tokens` (the registers after the
  patches, empty otherwise), `x_prenorm`); `feature_metadata(x, *, endpoint, endpoint_options)`;
  `prepare_tokens(x, *, key, inference)`; `num_blocks`; `block_at(index)`. `[vit.py:VisionTransformer.features]`,
  `[vit.py:VisionTransformer.intermediate_features]`, `[vit.py:VisionTransformer.forward_features]`,
  `[vit.py:VisionTransformer.feature_metadata]`, `[vit.py:VisionTransformer.prepare_tokens]`,
  `[vit.py:VisionTransformer.block_at]`
- `reg_tokens_after_patches=True` (static `num_suffix_tokens`) appends the registers after the patches;
  `num_prefix_tokens` counts only the tokens before the patches. `_to_token_order` permutes tokens and rotary rows
  (`_rotary_factors`) from the class/register/patch build order, so RoPE and learned position embeddings are unchanged.
  `feature_metadata` lists the trailing registers under `suffix_tokens`, and `__call__` drops them only for reducing
  `global_pool` values. `[vit.py:VisionTransformer._to_token_order]`, `[vit.py:VisionTransformer._rotary_factors]`
- `_feature_position_configuration()` describes the position-embedding setup; PMT checkpoints and features record it as
  identity metadata. It lists `global.interpolation` and `global.interpolate_offset` only when they differ from bicubic
  without an offset, the setting implied before those options existed, so a record whose antialias, interpolation and
  offset are unchanged keeps the same keys and values. The record does not encode the resampling kernel itself:
  antialias=False records written before 3.0 meant JAX Keys bicubic but now mean PyTorch A=-0.75 bicubic, and still
  match. `[vit.py:VisionTransformer._feature_position_configuration]`
- `features(..., *, token_transform=None, token_transform_key=None)` is the documented prompting hook: when given,
  `token_transform(tokens, rotary, layer_index, H, W, key, inference) -> (tokens, rotary)` runs before every logical
  block layer (once with `layer_index=0` without blocks), with one key per layer split from `token_transform_key`.
  `features` is built on two private helpers. `_prepare_tokens(x, *, key, mask, inference) -> (tokens, H, W, rotary)`
  embeds patches, applies the mask token, prepends prefix tokens and applies `pos_drop` with `site_key(key, 0)` (timm
  v1.0.26 `vision_transformer.py:1075`; also without a global embedding, like timm's Eva-based DINOv3 `eva.py:894`),
  which leaves `key` to the rotary jitter that `_run_blocks` splits from it; it returns `rotary` only at inference, and
  `None` otherwise. `_run_blocks(prepared, *, key, inference, token_transform=None, token_transform_key=None)` runs the
  blocks and the hook. `meristax.finetune.peft.prompts` inserts prompt tokens through `features(token_transform=...)`
  and treats a model as ViT-like when its callable `features` has a `token_transform` parameter.
  `[vit.py:VisionTransformer.features]`, `[vit.py:VisionTransformer._prepare_tokens]`,
  `[vit.py:VisionTransformer._run_blocks]`, `[../../finetune/peft/prompts.py:_meristax_vit_features]`,
  `[../../finetune/peft/prompts.py:_is_meristax_vit_like]`
- Factories over `_VIT_REGISTRY` via
  `_build_vit(variant, pretrained=False, inference_mode=True, key=None, **overrides)`: `vit_*` (take `**kwargs`), and
  `dinov2_*`, `dinov3_*`, `lingbot_*`, `eupe_*`, `siglip2_*`, `tips_*`, `vit5_*` (take
  `pretrained: bool = False, **kwargs`). `[vit.py:_build_vit]`, `[vit.py:_VIT_REGISTRY]`. `vit5_*` follow ViT-5
  `models_vit5.py` (b7b0796): tokens are [cls, patches, 4 registers] and `global_pool='token'`.
  `[vit.py:_VIT5_BASE_CFG]`
- Internal catalog hook `_catalog_model_variants()` describing `vision/dinov2_vits14_reg` from `_VIT_REGISTRY`, consumed
  by `meristax.catalog`. `[vit.py:_catalog_model_variants]`

### Query segmentation (`eomt.py`, `pmd.py`, `pmt.py`)

- `EoMT(backbone: VisionTransformer, num_classes, num_queries=100, num_blocks=4, *, key, masked_attention=True)`:
  learned queries injected into the last `num_blocks` ViT blocks.
  `__call__(x, *, key=None, inference=True, mask_state=None) -> EoMTOutput(final, auxiliary)` of
  `MaskPrediction(class_logits (Q, K+1), mask_logits (Q, h, w))`; `auxiliary` is empty when masked attention is off.
  `joint_features` / `features`, `token_trace`; read-only `num_prefix_tokens` (the backbone's), `num_suffix_tokens` (the
  backbone's trailing registers), `num_leading_tokens` (= `num_queries`) and `has_cls_token` describe the joint-token
  layout to fine-tuning pooling. `[eomt.py:EoMT]`, `[eomt.py:MaskPrediction]`, `[eomt.py:EoMTOutput]`
- `EoMTMaskState`, `anneal_mask_state(step, start_steps, end_steps, *, power=0.9)`, `mask_free_eomt(model, state)`, and
  `ScaleBlock(channels, *, key)` (twofold upscaling in the mask head). `[eomt.py:EoMTMaskState]`,
  `[eomt.py:anneal_mask_state]`, `[eomt.py:mask_free_eomt]`, `[eomt.py:ScaleBlock]`
- `PMT(backbone: VisionTransformer, num_classes, *, key, config=None, backbone_id="unbound", input_view="native", class_ontology=None)`:
  frozen ViT encoder plus a trainable `PlainMaskDecoder`. `encode(image) -> PMTFeatures`,
  `decode(features, state=..., *, inference, key, mask_state, example_valid)`, `__call__`, `is_stateful()`,
  `encoder_features` / `features` (the encoder's order: class/register/patch, or class/patch/register for `vit5_*`), and
  the read-only `num_prefix_tokens`, `num_suffix_tokens` and `has_cls_token` properties (the backbone's, so fine-tuning
  pooling skips class and register tokens on either side of the patches); `mask_free_pmt(model, mask_state)`.
  `[pmt.py:PMT]`, `[pmt.py:mask_free_pmt]`
- `PMTConfig` (frozen dataclass with `small()`, `base()`, `large()` presets), `PMTFeatures` (`levels`, `rotary`, and the
  static `grid_size`, `patch_size`, `prefix_tokens`, `suffix_tokens` (default `()`), `taps`, `positional_configuration`,
  `backbone_id`, `backbone_digest`, `input_view`), `PMTOutput(final, auxiliary)` (`auxiliary` is empty when masked
  attention is off), `PMTMaskState`, `anneal_pmt_mask_state`, `ReferenceBatchNorm` (stateful, cross-device BatchNorm),
  `PlainMaskDecoder`.
  `PlainMaskDecoder(config, *, num_classes, num_prefix_tokens, num_suffix_tokens=0, patch_size, decoder_rope=False, key)`
  checks both counts and the `prefix + grid + suffix` length of every level and of `rotary`. `decoder_rope=True` stores
  a decoder-owned `rope: VisionRoPE` built from `_DINOV3_LOCAL_ROPE_CFG` (static fields only, no leaves) that replaces
  `features.rotary`; otherwise `rope` is `None`. `PMDAttention` and `Lateral` are decoder internals outside
  `pmd.__all__`; import them from `pmd`. `Lateral.scale` is tagged `block.layer_scale`, so the default no-decay policy
  and layer-scale selectors treat it as a layer scale. `[pmd.py:PMTConfig]`, `[pmd.py:PMTFeatures]`,
  `[pmd.py:PMTOutput]`, `[pmd.py:ReferenceBatchNorm]`, `[pmd.py:PlainMaskDecoder]`, `[pmd.py:PMDAttention]`,
  `[pmd.py:Lateral]`
- Random initialization of the query heads follows the references' PyTorch defaults (tue-mps/eomt 7bd19dd, tue-mps/pmt
  0e80372; neither re-initializes): queries `normal(0, 1)`; class head, mask MLP, PMD laterals, attention and MLP
  linears, and `ScaleBlock` convolutions keep the Equinox draw `uniform(±1/sqrt(fan_in))`; `PMDAttention.query_bias` and
  `value_bias` draw `uniform(±1/sqrt(dim))`; layer scales and `Lateral.scale` start at one, norms at one and zero.
  `[eomt.py:EoMT]`, `[pmd.py:PMDAttention]`, `[pmd.py:PlainMaskDecoder]`

### Concept segmentation and tracking (`sam3/`)

- `Sam3` and the `sam31_multiplex` factory: promptable segmentation with a ViTDet encoder, concept detector, interactive
  head, and tracker modules with experimental tracking steps and a host-side video driver in the explicitly imported
  `sam3/video.py`. `features` returns the detector-level map. See [`sam3/EGM.md`](./sam3/EGM.md).
  `[sam3/model.py:Sam3]`, `[sam3/model.py:sam31_multiplex]`, `[sam3/video.py:Sam3VideoTracker]`

### Convolutional and hybrid backbones

- `ConvNeXt` (V1/V2, `_ols` stems, tagged in12k/in22k/fcmae, DINOv3, and EUPE checkpoints) with `convnext_sizes`,
  `convnext_v2_sizes`, and factories `convnext_*`, `convnextv2_*`, `dinov3_convnext_*_pretrain_lvd1689m`,
  `eupe_convnext_*`. `[convnext.py:ConvNeXt]`, `[convnext.py:_build_convnext]`
- `DEQ` with fixed-point (`fpi`) stages, `readout(z_star, key=None, inference=None)`, `get_fpi_cells()`, and
  `deq_convnext_t`; `features` returns `(features, auxs)` and `__call__` returns `(logits, auxs)`.
  `DEQ(fpi_z0_init="zeros")` is passed via `BlockChunk(z0_init=...)` to every `DEQBlock.z0_init`; presets accept it as
  an override. `readout` runs the stages after the single fpi stage (plus that stage's downsampler when
  `downsample_last`), `dropout`, norm and head in the caller's mode, splitting `key` like `features`, so it reproduces
  `__call__` logits for the same key (MDEQ runs its head in the module's mode: locuslab/deq `mdeq.py:137-157` at
  1fb7059); it runs without a key only under static `inference=True`. `DEQ.dropout` (elementwise, after the post-fpi
  stages) is a Meristax extension with no MDEQ counterpart: MDEQ's only post-solve dropout, `iodrop`, is fixed at p=0,
  is channel-variational and acts on the fixed point (`mdeq_core.py:351,462`). `[deq.py:DEQ]`, `[deq.py:DEQ.features]`,
  `[deq.py:DEQ.readout]`, `[deq.py:deq_convnext_t]`
- `FasterViT` (HAT carrier tokens), `IFormer` (`iformer_*`), `LowFormer` (`lowformer_backbone_b0`, `b1`, `b15`, `b2`,
  `b3`), `Mlla`, `Vssd` (both built by `build_mlla_stack`). `[fastervit.py:FasterViT]`, `[iformer.py:IFormer]`,
  `[lowformer.py:LowFormer]`, `[mlla.py:build_mlla_stack]`, `[vssd.py:Vssd]`. `fastervit.BlockChunk` passes a
  dropout-bearing downsampler (`downsampler_contains_dropout=True`) `site_key(key, 0)`, independent of the block keys,
  and builds its downsampler as `downsampler(in_channels=dim, key=key)`. `[fastervit.py:BlockChunk.__call__]`
- `FasterViT` follows NVlabs/FasterViT 22154cc: stages downsample with `fastervit.Downsample` (`LayerNorm2d` eps 1e-6,
  then a bias-free stride-2 3x3 conv), conv-stage `DoubleConvBlock`s keep conv biases, `act_layer` defaults to exact
  GELU, and the reference configs `faster_vit_{0..6}_224` have the official parameter counts
  (`tests/vision/test_fastervit.py`). `norm_layer` stands in for the official BatchNorm (stem, conv blocks, final norm).
  `[fastervit.py:Downsample]`, `[fastervit.py:FasterViT]`
- `build_mlla_stack` passes `proj_drop = drop_rate` (the MLP dropout) to every `MllaBlock` and takes `stage_kwargs`,
  per-stage dicts merged into the `MllaBlock` kwargs; `MllaBlock` forwards unknown keys to its attention layer. `Vssd`
  passes `head_dim = dim_i * expand // num_heads_i`, `expand`, `d_state`, `qkv_bias=False` and `attn_drop = drop_rate`.
  `Mlla` and `Vssd` take no `**kwargs`, so an unknown option raises `TypeError`. Mlla's tiny, small and base
  configurations (in its docstring; `cfgs/mlla_*.yaml` at LeapLabTHU/MLLA 66b6d29) reach the reference parameter counts
  (`tests/vision/test_models.py`). `Vssd` follows YuHengsss/VSSD c10de2f: its micro, tiny, small and base configurations
  (in its docstring) reach the reference parameter counts, GroupNorm stands in for BatchNorm in the stem and
  `PatchMerging`, and a whole-model check against the reference with the same GroupNorm swap matched logits to 6e-6.
  `[mlla.py:build_mlla_stack]`, `[mlla.py:Mlla]`, `[vssd.py:Vssd]`
- `AttNet` (`attnet_*`), `MobileNetv3` (`mobilenetv3_small`, `mobilenetv3_large`), `PartialFormer`, `ReduceFormer`
  (`reduceformer_backbone_b1..b3`), `SHViT`. `PartialFormer.features(..., return_qa=True)` also returns the final query
  attention token. `PartialFormer` defaults to exact GELU (paper Fig. 3), and its outputs at init depend on the
  execution mode until `norm1` is trained, because its blocks rank tokens by the LayerNorm channel mean (Eq. 3; see
  [`../layers/EGM.md`](../layers/EGM.md)). `[attnet.py:AttNet]`, `[mobilenet.py:MobileNetv3]`,
  `[partialformer.py:PartialFormer]`, `[partialformer.py:PartialFormer.features]`, `[reduceformer.py:ReduceFormer]`,
  `[shvit.py:SHViT]`
- `AttNet` follows price112/Attentive-Convolution ffbc46d (`models/AttNet.py`): a stem of two bias-free stride-2 convs
  with `act_layer` (default exact GELU) between them (`ConvNormDownsampler` `double`), a `ConvNormDownsampler` `simple`
  before later stages, `ATConvBlock` stages, then pool, LayerNorm (eps 1e-5) and head. GroupNorm stands in for
  BatchNorm. The `attnet_*` presets match the exact parameter counts of the official `model_configs` (`glu_norm=False`
  for XXS/XS/S, whose source comments count `glu_norm=True`; `tests/vision/test_attnet.py`). `[attnet.py:AttNet]`
- `MobileNetv3` is torchvision v0.20.1's MobileNetV3 with GroupNorm. `layers_config` rows are torchvision's
  `(in_channels, kernel_size, expanded_channels, out_channels, use_se, activation, stride)`. Blocks are
  `InvertedResidual`: the expansion is skipped when it does not widen, and SE follows the depthwise activation.
  `features` ends with the 6x hardswish `lastconv`, and the head is `pre_logits` -> hardswish -> dropout ->
  `classifier`. `pre_logits` (torchvision's `classifier[0]`) is kept without classes and is not head-tagged, as timm's
  `conv_head`. There is no dilation column, so torchvision's `dilated` variant cannot be built. `intermediate_features`
  lists stem, blocks and `lastconv`. `[mobilenet.py:InvertedResidual]`, `[mobilenet.py:MobileNetv3]`
- `SHViT` follows ysj9909/SHViT 6a729cc: stage i > 0 opens with `PWSEDownsampler` (the `BlockChunk` downsample runs
  first), so stage outputs match the official blocks1-3 taps. `norm` is the official head's BatchNorm1d
  (`BN_Linear.bn`), `Identity` without classes. It sits at the top-level path `norm`, so it is not head-tagged and
  head-only training freezes it. The S1-S4 configurations are documented in its docstring and reach the official
  parameter counts. `[shvit.py:SHViT]`
- `PartialFormer`'s `BlockChunk` applies each layer of its query-attention projection `qa_proj` through `_apply_layers`,
  layer `i` at site `i` of the chunk key, so PEFT wrappers there get the key and mode. Its blocks take the first keys of
  `split_for_mode(key, len(blocks) + 2)` after the query-attention dropout key, and a downsampler built with
  `downsampler_contains_dropout=True` takes the last one, so no other layer shares its key.
  `[../../core/layers/_apply.py:_apply_layers]`, `[partialformer.py:BlockChunk.__call__]`
- `LowFormer(..., norm_max_group=32)`, `ReduceFormer(..., norm_max_group=32)` and `SHViT(..., norm_max_group=32)` cap
  the group count of every GroupNorm they build: the stem, every stage block (`DSConv`, `MBConv`, `LowFormerBlock`,
  `RFAttentionBlock`, SHViT's `BasicBlock` with its depthwise conv, `DoubleConvBlock` FFN and `SHSA` mixer), and the
  downsamplers (`MBConv`, SHViT's `PWSEDownsampler`). The single-group pre-norms of `SHSA` and `LowFormerBlock` stay one
  group. The default 32 keeps existing models unchanged; GroupNorm `groups` is static, so a checkpoint of a model built
  with another value loads under either grouping. `[lowformer.py:LowFormer]`, `[reduceformer.py:ReduceFormer]`,
  `[shvit.py:SHViT]`, `[shvit.py:BasicBlock]`
- `ReduceFormer.features` and `intermediates` give `conv_stem` and `block_stem` separate keys: the stem block takes the
  last key of `split_for_mode(key, len(blocks) + 2)`, after the stage keys. `[reduceformer.py:ReduceFormer.features]`,
  `[reduceformer.py:ReduceFormer.intermediates]`
- `LowFormer` and its presets follow the official implementation (commit `661dd34`): a stride-2 conv and `depths[0]`
  residual MBConvs form the stem; a `"conv"` stage stacks MBConvs, the first stride-2 without residual, and a
  `"attention"` stage is a stride-2 MBConv then `LowFormerBlock`s; the first stage MBConv expands by
  `downsample_expand_ratio` (6 for B1 to B3, the official `bigit`), and an empty `"conv"` stage keeps its input, so
  `lowformer_backbone_b2` (official, unreleased; stages 1 and 2 empty) ends at 1/8 resolution. MBConvs follow the
  official builder: no bias, both convs normalized when fused, only the last otherwise, and the stem and stride-2 convs
  padded `kernel_size // 2` on both sides. Meristax departures: `norm_layer` (GroupNorm) stands in for BatchNorm and the
  head is one linear layer on the averaged map rather than the official `ClsHead`. No pretrained LowFormer weights are
  published. `[lowformer.py:LowFormer]`, `[lowformer.py:_mbconv_kwargs]`, `[lowformer.py:_LOWFORMER_REGISTRY]`
- Most backbones expose `features`, `intermediate_features(x, key, inference, indices, n_last_blocks)`, and `__call__`.
  `ConvNeXt` and `IFormer` inherit them from `DenseStageFeatures` (which also accepts keyword-only `checkpoint=False` to
  rematerialize stage blocks via `BlockChunk` and accumulates global spatial mean pooling in at least float32 before
  `norm`); `Mlla` and `Vssd` inherit them from `TokenStemFeatures`. `DenseStageFeatures.features` returns the last stage
  map without dropout, and `__call__` applies `dropout` to the pooled, normed vector at `site_key(key, 1)` before the
  head, as timm's ConvNeXt head (pool, norm, drop, fc) does. `[_features.py:DenseStageFeatures]`,
  `[_features.py:DenseStageFeatures.__call__]`, `[_features.py:TokenStemFeatures]`
- `ReduceFormer.intermediates` returns a list of the stem output followed by every stage output, and
  `intermediate_features` is built on it. `ReduceFormer(residual=True)` (the default) adds identity shortcuts to the
  stem blocks and every stride-1, width-keeping convolutional-stage block, as the official backbone's `ResidualBlock`s
  (NVIDIA/DL4AGX `Models/ReduceFormer/reduceformer/backbone.py` lines 221 and 240 at 9f7b2910); `RFAttentionBlock`
  stages are residual either way. `[reduceformer.py:ReduceFormer.intermediates]`, `[reduceformer.py:ReduceFormer]`
- Random initialization follows each reference (all redraws keep leaf structure):
  - `ConvNeXt` (timm v1.0.26, official ConvNeXt 048efce / V2 2553895), `IFormer` (2a87540), `AttNet` (ffbc46d),
    `LowFormer` (661dd34) and `ReduceFormer` (EfficientViT 5375cf9 training, per the DL4AGX README) use
    `weight_init.init_weights(..., "trunc_normal")`.
  - `LowFormer` and `ReduceFormer` then zero the last norm weight of every residual MBConv/DSConv, including
    `LowFormerBlock.local` and the `local_module` of `RFAttentionBlock`s (EfficientViT `zero_last_gamma`,
    `last_gamma=0`). Their init key is the trailing spare of the constructor split.
  - `FasterViT` (22154cc), `Mlla` (66b6d29) and `Vssd` (c10de2f) redraw every linear with `"timm"`; convolutions keep
    the PyTorch default. For Mlla/Vssd the redraw happens inside `build_mlla_stack`.
  - `MobileNetv3` uses `"torchvision_mobilenet"` (torchvision v0.20.1 init recipe) on its convolutions, `pre_logits` and
    `classifier`.
  - `SHViT` (6a729cc) draws its head with `"timm"`, builds every convolution outside the SE layers without a bias
    (`Conv2d_BN(bias=False)`), and zeroes the norm weight after each block's depthwise conv, `SHSA` projection and FFN
    (`Conv2d_BN(bn_weight_init=0)`).
  - `PartialFormer` has no official code and keeps the Equinox default.
  - These redraws also reach user-supplied stems, modules and attention layers, as the reference `self.apply` does.
    `[convnext.py:ConvNeXt]`, `[lowformer.py:_zero_residual_norms]`, `[reduceformer.py:_zero_residual_norms]`,
    `[mlla.py:build_mlla_stack]`, `[shvit.py:BasicBlock]`
- Building blocks not in their module's `__all__`: `MaskEmbedding` (EoMT's three-layer mask head), `TokenInitializer`
  (FasterViT's carrier tokens), `Downsample` (FasterViT's stage downsampler), `InvertedResidual` (MobileNetV3's block)
  and `BasicBlock` (SHViT's block). `[eomt.py:MaskEmbedding]`, `[fastervit.py:TokenInitializer]`,
  `[fastervit.py:Downsample]`, `[mobilenet.py:InvertedResidual]`, `[shvit.py:BasicBlock]`

### Shared private helpers

- `build_token_embeddings(...) -> TokenEmbeddings` and `build_local_rope(...)` build ViT-style patch embedding, prefix
  tokens, absolute position embedding, and composite RoPE. `build_token_embeddings` draws the class, register and
  position tables from zero-mean normals with the caller's `pos_embed_init_std` / `cls_token_init_std` /
  `reg_tokens_init_std` (a std of 0 gives zeros; `pos_embed_prefix_init_std` overrides the table's prefix rows), zeros
  the mask token, and passes `weight_init` to the `PatchEmbedding`. `[_embedding.py:build_token_embeddings]`,
  `[_embedding.py:build_local_rope]`
- `_run_stages(blocks, x, keys, *, inference, indices=(), checkpoint=False)` runs stages, forwarding `checkpoint=True`
  when enabled, and keeps selected outputs. `[_features.py:_run_stages]`

## Invariants

- Image endpoints take one unbatched channel-first `[C, H, W]` image; batch with `jax.vmap`.
  `[vit.py:VisionTransformer.feature_metadata]` raises `ValueError` when `x.ndim != 3`; `[eomt.py:EoMT]` and
  `[pmt.py:PMT.encode]` enforce the same. `Sam3.detect`, `predict_interactive`, `propagate`, `associate` and `commit`
  take encoded features, prompts or tracker state instead. `[sam3/model.py:Sam3]`
- `key` defaults to `None` and is split with `split_for_mode`, so inference (`inference=True`) runs without a key while
  stochastic forwards without a key raise. `[vit.py:VisionTransformer.features]`, `[_features.py:DenseStageFeatures]`,
  `[deq.py:DEQ.features]`
- Exceptions to keyless inference: EoMT and PMT require a key whenever `masked_attention` is on, even at inference
  (`mask_free_eomt` / `mask_free_pmt` turn it off once all mask probabilities are zero). `[eomt.py:EoMT]`,
  `[pmd.py:PlainMaskDecoder]`
- Heads are `eqx.nn.Linear` only when `num_classes` is positive, otherwise `eqx.nn.Identity`.
  `[vit.py:VisionTransformer]`, `[convnext.py:ConvNeXt]`, `[deq.py:DEQ]`
- ViT token order is cls, registers, patches, except `vit5_*` (cls, patches, registers).
  `VisionTransformer(class_token=False)` rejects `global_pool` 'token' and 'cls_patch_mean'.
  `[vit.py:VisionTransformer.forward_features]`
- Query models prepend queries (query, prefix, patch, suffix order). Their attention masks restrict queries over the
  patch span only; prefix and suffix tokens stay visible, so the masks equal the references' when
  `num_suffix_tokens == 0`, and patch reads slice `[queries + prefix, len - suffix)`. EoMT inserts identity rotary rows
  for its queries and otherwise keeps the backbone's rotary. PMD keeps only the patch rows of the encoder rotary and
  uses identity rows for queries, class and register tokens, as the reference decoder does (tue-mps/pmt
  `image/models/utils.py:107-121`). PMD reuses the encoder rotary only when `_has_dinov3_rope(backbone)` holds (patch
  RoPE `strategy`, `base` and `normalize_coords` equal `_DINOV3_LOCAL_ROPE_CFG`: DINOv3, EUPE, LingBot). Otherwise,
  including encoders without RoPE, it uses its own theta-100 DINOv3 patch RoPE (tue-mps/pmt
  `image/models/pmt.py:49-55, :158-166` at 0e80372). In training that RoPE is rescaled with
  `site_key(key, len(lateral) + 1)`: one draw per example, shared by all decoder blocks, where the reference draws one
  per batch (`utils.py:71-75`). `[../segmentation.py:_query_attention_mask]`, `[eomt.py:_predict_query_masks]`,
  `[pmt.py:_has_dinov3_rope]`, `[pmd.py:PlainMaskDecoder.__call__]`
- `VisionTransformer` masking requires `use_mask_token=True` (assert) and keeps tokens where the mask is true. RoPE
  requires a static integer `num_heads`. `block_at` raises `IndexError` outside `[0, num_blocks)`.
  `[vit.py:VisionTransformer]`, `[_embedding.py:build_local_rope]`, `[vit.py:VisionTransformer.block_at]`
- `VisionTransformer.__init__` takes no `**kwargs`, so an unknown config key raises `TypeError` instead of being
  ignored. EUPE ViTs share the DINOv3 patch RoPE config (`rescale_coords=2.0` during training) but compute periods in
  bfloat16, as the EUPE checkpoints store them. `[vit.py:VisionTransformer]`, `[vit.py:_EUPE_BASE_CFG]`
- `build_token_embeddings` results must stay direct model fields: wrapping them in a submodule changes `jtu.keystr`
  checkpoint paths. `[_embedding.py:build_token_embeddings]`
- `DenseStageFeatures` and `TokenStemFeatures` mixins must declare no fields and no `__init__`; required attributes are
  declared only under `TYPE_CHECKING`. `[_features.py:DenseStageFeatures]`
- `EoMT` requires positive `num_classes` and `num_queries`, and a `VisionTransformer` backbone with `dynamic_img_size`,
  an identity head, plain `AttentionBlock` chunks with an identity `posemb` and no downsampling, square power-of-two
  patches of at least 8, and `1 <= num_blocks <= backbone.num_blocks`. `[eomt.py:EoMT]`
- `PMT` requires `num_classes > 0`, `config.dim == backbone.dim`, `taps[-1] == backbone.num_blocks - 1`, matching heads,
  `dynamic_img_size` (local RoPE is optional; shipped `dinov2_*` and `vit5_*` presets are not dynamic-size), an identity
  head, chunks without downsampling, a square power-of-two patch of at least 8, a nonempty `backbone_id` and
  `input_view`, and a unique `class_ontology` of length `num_classes`. `encode` runs the backbone with `inference=True`
  and `stop_gradient`, so the encoder is frozen. `decode` raises when the feature identity (`backbone_id`,
  `backbone_digest`, `input_view`, positional configuration) differs from the model. `[pmt.py:PMT]`,
  `[pmd.py:PlainMaskDecoder]`, `[pmt.py:PMT.encode]`, `[pmt.py:PMT.decode]`
- `PMTConfig` validates positive sizes, `dim % num_heads == 0`, `(dim // num_heads) % 4 == 0`, sorted unique nonnegative
  taps, `norm_layer` in `{groupnorm, batchnorm, layernorm, rmsnorm, none}`, and a per-norm `norm_kwargs` allowlist.
  `[pmd.py:PMTConfig]`
- `ReferenceBatchNorm` computes in float32, casts back to the input dtype, zeroes invalid examples, stores unbiased
  running variance. In training it raises when exactly one valid observation remains across `axis_name` (`error_if` at
  run time), or, with a literal `example_valid=True`, when the batch statically has fewer than two tokens; a batch with
  no valid observation returns zeros and leaves the state unchanged. With `norm_layer="batchnorm"`, `PlainMaskDecoder`
  requires an `eqx.nn.State` and returns `(output, state)` whenever a state is passed. A literal `example_valid=True`
  derives the observation count from the token count and mapped axis sizes. `[pmd.py:ReferenceBatchNorm]`,
  `[pmd.py:PlainMaskDecoder]`
- Mask states hold float32 per-block probabilities whose length must equal the decoder or query-block count. EoMT and
  PMT treat `mask_state=None` as all-ones probabilities, which keeps every mask while masked attention is on.
  `[eomt.py:EoMTMaskState]`, `[pmd.py:PMTMaskState]`, `[eomt.py:EoMT]`, `[pmd.py:PlainMaskDecoder]`
- `DEQ.readout` raises unless exactly one stage is `fpi`. `[deq.py:DEQ.readout]`
- `LowFormer` and `ReduceFormer` pop the stem entry from the caller's `widths`, `depths`, and `block_types` lists, and
  `LowFormer` also from `att_strides`; their factories pass `deepcopy_cfg=True` to protect the registry configs.
  `[lowformer.py:LowFormer]`, `[reduceformer.py:ReduceFormer]`
- `FasterViT` HAT blocks split one key per window, as the reference's timm `DropPath` draws per window row
  (NVlabs/FasterViT `faster_vit.py` lines 83-87 and 690-691 at 22154cc). `[../layers/attention.py:HATBlock]`
- ConvNeXt variants accept `pretrained=True` exactly when the release manifest publishes them
  [../../core/factory.py:build_model_variant]. The tagged in12k, in22k and fcmae variants,
  `dinov3_convnext_*_pretrain_lvd1689m`, and `eupe_convnext_*` store `act_layer="exactgelu"` in their registry entries
  (the DINOv3 and EUPE backbones share `_HEADLESS_EXACTGELU_CONVNEXT_BASE_CFG` with `num_classes=0`), so they use exact
  GELU with or without `pretrained`. With `pretrained=True`, the other `convnext_*` and `convnextv2_*` variants default
  `act_layer="exactgelu"`, and `convnext_zepto_rms_ols` also gets `exactgelu` in its default `stem_kwargs`. A caller
  override wins in every case. `[convnext.py:_CONVNEXT_TAGGED_VARIANTS]`,
  `[convnext.py:_HEADLESS_EXACTGELU_CONVNEXT_BASE_CFG]`, `[convnext.py:_CONVNEXT_REGISTRY]`,
  `[convnext.py:_build_convnext]`

## Side Effects

- Importing the package registers every architecture in the global model registry (duplicate names raise) and mutates
  module-level config registries such as the ConvNeXt tagged-variant loop. `[__init__.py:__all__]`,
  `[convnext.py:_CONVNEXT_REGISTRY]`
- Factories with `pretrained=True` delegate to `build_model_variant`. It raises `ValueError` before construction for a
  variant the release manifest does not publish (every MobileNetV3, LowFormer, ReduceFormer, AttNet, DEQ and IFormer
  variant, plus plain `vit_*` and `vit5_*`), and otherwise traces the model and streams the pinned checkpoint from the
  Hugging Face cache through `meristax.serialization` (network and file IO). The ViT, MobileNetV3, LowFormer,
  ReduceFormer, AttNet, DEQ and IFormer builders pass `pretrained_label` so the error names the family.
  `[vit.py:_build_vit]`, `[convnext.py:_build_convnext]`
- `ReferenceBatchNorm` updates running statistics in `eqx.nn.State` during training and performs `lax.psum` over its
  `axis_name`. `[pmd.py:ReferenceBatchNorm]`
- EoMT and PMT spend PRNG keys sampling stochastic query attention masks whenever masked attention is enabled.
  `[eomt.py:EoMT]`, `[pmd.py:PlainMaskDecoder]`
- `PMT.__init__` hashes every backbone array on the host (`encoder_array_digest`); `mask_free_eomt` and `mask_free_pmt`
  read a concrete boolean and cannot run under `jit`. `[pmt.py:PMT]`, `[eomt.py:mask_free_eomt]`
- Training forwards consume keys for dropout, drop-path, and RoPE augmentation. `[vit.py:VisionTransformer.features]`

## Verification

- Run:
  `devenv shell -- uv run pytest tests/vision/test_models.py tests/core/test_factory.py tests/test_catalog.py tests/vision/test_eomt.py tests/vision/test_pmt.py tests/vision/test_pmt_reference.py tests/vision/test_fastervit.py tests/vision/test_attnet.py tests/vision/test_mobilenet.py tests/vision/test_shvit.py tests/vision/test_vssd.py tests/interop/test_prng_free_inference.py tests/test_checkpoint_signature_stability.py -q`
- `tests/vision/test_pmt_reference.py` compares `ReferenceBatchNorm` and the decoder with the author's implementation
  through the checked-in `tests/data/pmt_tiny_reference.npz` and `.json`, and needs no marker.
  `tests/test_checkpoint_signature_stability.py` checks the structure signatures of tiny ViT, EoMT, ConvNeXt, DEQ,
  hybrid-backbone and `Sam3` builds, which guard the checkpoint-path invariants above.
- `tests/vision/test_weight_init.py` checks every convolutional and hybrid family's random init statistically against
  its reference, and `tests/vision/test_models.py::test_deq_readout_reproduces_the_forward_in_the_callers_mode` and
  `::test_dense_stage_dropout_drops_the_pooled_normed_features_before_the_head` pin the DEQ readout and the ConvNeXt and
  IFormer head dropout.
- A mask-equivalence test on `vit5_*` needs `init_values=1.0` and a fan-in `weight_init`: with ViT-5's 1e-4 layer scale
  and std-0.02 weights, the masks move outputs by only about 1e-7.
- `tests/vision/test_models.py::test_learned_pos_embed_resampling_matches_family_reference` pins each ViT family's
  interpolation settings to its upstream reference, and `test_dynamic_vit_at_native_size_matches_fixed_size_vit` guards
  that native-size outputs are unchanged by resampling.
