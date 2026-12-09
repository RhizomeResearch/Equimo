# Changelog

All notable changes to Meristax (formerly Equimo) are documented here. The library follows Semantic Versioning from
version 2.0.0 onward.

## [3.0.0] - 2026-12-08

### Added

- `meristax.finetune.merge_peft(model)` folds every mergeable PEFT wrapper (LoRA, LoRA-FA, RandLoRA, FourierFT, AdaLoRA,
  OFT/BOFT, DoRA, IA3, VeRA, scale/shift) into its base module, innermost first when wrappers of several methods are
  stacked, and returns the model's pre-PEFT tree structure. `MERGEABLE_PEFT_WRAPPERS` lists those wrapper types.
  `merge_lora`, `merge_lora_fa`, `merge_randlora`, `merge_fourierft`, and `merge_orthogonal_adapters` take `unwrap=True`
  to return bare base modules.
- `merge_scale_shift` folds into convs, `GroupNorm`, `RMSNorm`, `DyT`, `SimpleNorm`, `LayerNorm2d`, `RMSNorm2d`, and
  `SimpleNorm2d`, besides linears and `LayerNorm`; `register_affine_output` declares other layer types that end with
  `out * weight + bias`.
- `TargetSpec.info_predicate` selects leaves from their resolved `ParamInfo` (tagger and module tags, depth).
- `infer_depth_from_tags` reads `block.N` or `stage.N` tags. Models whose paths carry no block index, such as imported
  graphs with flat dotted layer names, get their depth from their tagger in `ParamInfo.depth`, LLRD, depth ranges,
  surgical mode, and `TargetSpec` depth bounds.
- A `tagger` argument on `buffer_mask`, `trainable_mask`, `l2_sp_loss`, `adapter_norm_loss`,
  `continued_ssl_trainable_spec`, `continued_ssl_adaptation`, `supervised_after_ssl`, `save_delta`,
  `adapter_transformer`, `adaptformer_transformer`, `lora_transformer`, `lora_transformer_all_linear`,
  `task_adapter_bank`, `inspect_trainables`, `interpolate_models`, `uniform_soup`, `task_vector`, and
  `apply_task_vector`. In the merging functions it decides which leaves are heads (by their `head` tag).
- A model can declare its tagger with a `parameter_tags(path, leaf)` method, read by
  `meristax.core.tags.resolve_tagger`. `buffer_mask`, `trainable_mask`, `weight_decay_mask`, and `update_ema_model` use
  it when no `tagger` is passed.
- `LowFormer`, `ReduceFormer`, and `SHViT` take `norm_max_group` (default 32), which caps the group count of every
  GroupNorm they build: stem, stage blocks, and downsamplers.
- `lowformer_backbone_b15` builds LowFormer-B1.5.
- `MBConv` takes `padding` for its spatial convolution (default `"SAME"`), and `fuse_threshold=None` fuses it at any
  width.
- TabPFN regressors can be decoded to values. `meristax.tabular.layers.regression_borders(num_buckets)` reproduces the
  fixed TabPFN-3 bucket borders (upstream `_spline_based_regression_borders`), and `TabPFN.regression_borders` exposes
  them for a regressor. `bar_distribution_mean`, `bar_distribution_quantile` and `bar_distribution_mode` decode bucket
  logits as upstream's `FullSupportBarDistribution` does, with half-normal tails for the mean. Pretrained regressors
  expect training targets standardized as `(y - mean) / (std + 1e-20)` (population std); decode with
  `borders * y_std + y_mean`, and divide the logits by `0.9` to match the default `softmax_temperature` of
  `TabPFNRegressor`.
- `AudioSpectrogramTransformer` takes `head_norm_eps` (default `None`, which keeps the shared `eps`) to give the head
  norm its own epsilon.
- `LearnedPosEmbed(interpolation="bicubic" | "bilinear", interpolate_offset=0.0)` and
  `VisionTransformer(interpolate_mode="bicubic" | "bilinear", interpolate_offset=0.0)`. They select the resampling
  filter and DINOv2's scale-factor offset (`scale_factor=(new + offset) / old`). The offset must lie in `[0, 1)`.

### Changed

- **Breaking:** Renamed the package and library from `Equimo` (`equimo`) to `meristax` (Meristax, from *meristem*—a
  plant's reservoir of undifferentiated stem cells). `Equimo 2.8.2` is the final release under the old PyPI package and
  emits a `FutureWarning` on import. All top-level imports move from `equimo.*` to `meristax.*`, default caches move to
  `~/.cache/meristax/`, environment variables rename from `EQUIMO_*` to `MERISTAX_*`, checkpoints write
  `meristax.model.checkpoint` / `meristax_version` (while keeping read-side compatibility for legacy
  `equimo.model.checkpoint` archives from `poiretclement/equimo`), fine-tuning bundles use `meristax.finetune.bundle` /
  `FineTuneBundle.meristax_version`, and parameter tag/registry keys use the `meristax.` prefix. See
  `docs/migration-v3.md`.
- **Breaking:** A LoRA or DoRA wrapper with active dropout defaults to `inference=None` and raises `ValueError` when it
  is called outside `inference=True` without a key; in 2.8.1 it defaulted to `inference=True` and skipped its dropout.
  Built-in models forward their key and mode, but a wrapper whose caller does not (a custom model calling `layer(x)`,
  `eqx.nn.Sequential`, or `eqx.nn.MLP`) raises on every call, also when the model is evaluated with `inference=True`,
  and `eqx.nn.inference_mode` does not reach the wrappers. Pass `inference=True` where the wrapper is called; where that
  is not possible, as for a model rebuilt from a saved delta, which keeps its dropout rate, evaluate
  `mxft.disable_dropout(model)` or `mxft.merge_peft(model)`.
- **Breaking:** `set_dropout_rate` and `disable_dropout` also set the dropout of every fine-tuning module that has one,
  outside `exclude`: `LoRALinear` and `DoRALinear` wrappers (fused-QKV and PiSSA ones included), bottleneck adapters,
  `AdapterFusion`, prefix tuning (wrappers and `PrefixTunedModel.config`, so a saved prefix bundle keeps the new rate),
  prompt tuning, and the `MLPHead`, `AttentionPoolingClassifierHead`, and `DenseFeatureAdapter` heads. A rate above 0
  therefore turns on dropout in modules built without it, which then need a key in training, and LP-FT stage 1
  (`StagePolicy(disable_dropout=True)`) zeroes that dropout outside the head too.
- **Breaking:** A fine-tuning head with dropout (`MLPHead`, `AttentionPoolingClassifierHead`, `DenseFeatureAdapter`,
  ...) installed with `replace_head` receives the model's key and mode, so its dropout applies in training. Such a model
  called outside inference without a key raises `ValueError` (`A PRNG key is required when MLPHead dropout is active`);
  before, the head silently skipped its dropout. Heads without dropout compute the same program as before.
- **Breaking:** The SAM 3 endpoints that take `key` and `inference` (`features`, `encode_image`, `detect`,
  `predict_interactive`, `propagate`, `commit`) pass them to their attention, MLP, and linear layers, with a separate
  key per ViTDet window, scoring layer, tracker bucket, and input mask. With `inference=False` they now need a key, even
  without PEFT, as other models do; before, both arguments were ignored. Outputs with `inference=True` are unchanged.
  LoRA and DoRA dropout there now applies in training, including in the layers of the `LinearStack` heads (box,
  presence, IoU, object, mask-embedding, and pointer heads, `BoxRelativeBias.embed_x` and `embed_y`,
  `ConceptDecoder.position_proj`, and `DotProductScoring.prompt_mlp`). `Sam3Tracker.commit_point_object` and
  `commit_point_step` always run in inference, so they skip that dropout.
- **Breaking:** `download` and `load_weights` raise `ValueError` for a remote archive that has no trusted SHA-256 digest
  (no `expected_sha256`, no digest pinned for the default repository, and no SHA-256 ETag from the server), before
  reading its body, instead of accepting it unverified; pass `expected_sha256` for archives from other repositories. A
  cached archive that does not match `expected_sha256` or the pinned digest is downloaded again, so a wrong
  `expected_sha256` for a good cache now costs a download (a network error offline) before the mismatch is raised, and
  leaves the cache intact. Without either digest, a cached archive must match the checksum record of its verified
  download and is rejected when it has none. Archives from repositories other than the default one are cached in a
  directory per repository, so they are downloaded once more, and a trailing `/` on `repository` no longer puts `//` in
  the URL.
- **Breaking:** `SentencePieceTokenizer` checks its file against a SHA-256 the same way: the digest pinned for
  `sentencepiece_tips`, a new `expected_sha256` argument (also on `download`, and checked against a local `path`), or
  the server's SHA-256. A tokenizer cached by an earlier version from another URL has no checksum record and needs
  `expected_sha256` or a new download. A cached tokenizer that does not match the given or pinned digest, or exceeds 64
  MiB, is downloaded again when such a digest is available; without one, an oversized cached file raises `ValueError`
  asking to delete it. Downloads are limited to 64 MiB, the tokenizer loads exactly the bytes it verified, and a
  trailing `/` on `repository` is ignored.
- **Breaking:** `apply_dora`, `apply_vera`, `apply_scale_shift`, `apply_adapters`, `add_adapter` and `apply_adaptformer`
  raise `ValueError`, like the other methods, when the target selects no module to wrap (for example only `pos_embed`),
  instead of returning the model unchanged; pass `TargetSpec(allow_empty=True)` to accept that.
- **Breaking:** `HeadPlusNormConfig.trainable_spec()`, `bitfit_trainable_spec`, and `continued_ssl_trainable_spec` read
  the leaves' resolved tags, the tagger's plus those their modules declare, so they can also select leaves known only
  from their layer type, such as the `norm` leaves of `ln_final`. `partial_unfreeze` reads block depths and embedding
  tags from them, so a tagger's `block.N` tags set its depths. Their plans can differ from earlier versions.
- **Breaking:** `HeadPlusNormConfig.trainable_spec()` no longer takes a `tagger`: the tagger given to `prepare_finetune`
  or `head_plus_norm`, plus the tags modules declare, decides which leaves are heads and norms.
- **Breaking:** The canonical `conv`, `conv.depthwise`, and `conv.pointwise` tags match path parts in any case
  (`Conv_0`, `DWConv`, `PWConv1`). Tags, selectors, BitFit, and `ScaleShiftConfig.convnet()` can therefore select
  differently on models with such layer names, as imported graphs have; built-in models are unchanged. BitFit tells conv
  biases by the resolved `conv` tag alone, so under a custom tagger only that tagger's `conv` tag counts; 2.8.1 also
  took a bias under any path part containing `conv` as a conv bias.
- **Breaking:** `LowFormer` is built as the official implementation, so its outputs change and its earlier checkpoints
  no longer load:
  - `LowFormerBlock` adds three residual branches: `ConvAttention` and a pointwise convolution, exact GELU, convolution
    MLP, each after a single-group GroupNorm, then its local `MBConv`, fused below 256 channels. It previously added the
    attention residual twice, used a GroupNorm `DoubleConvBlock` MLP, and capped its pre-norms by `norm_max_group`. It
    takes `fuse_attention` (was `fuse_conv`), `fuse_mbconv` (default `True`), and `mlp_act_layer` (default
    `"exactgelu"`); `mbconv_norm_layers` and `mbconv_act_layers` are gone, the MBConv following `norm_layer` and
    `act_layer`.
  - `ConvAttentionBlock` is removed.
  - `ConvAttention` takes `head_dim_mul` (default 0.5): one head per 30 channels of `in_channels * head_dim_mul`, each
    `head_dim_mul` times as wide as an even split, with each head's query, key and value channels contiguous. It crops
    its upsampled output to odd input sizes.
  - The `lowformer_backbone_b0`, `b1`, `b2`, and `b3` presets use the official widths, depths, and expansions, which for
    B0 to B2 differ from the earlier ones. `lowformer_backbone_b2` is the official, unreleased B2, whose stages 1 and 2
    are empty, so its features have 1/8 of the input resolution.
  - `LowFormer` defaults `attention_type` to `"softmax"` and `fuse_mbconv` to `True`, and renames
    `blocks_attention_expand_ratio` to `downsample_expand_ratio`, which now sets the expansion of every stage's first,
    stride-2 MBConv. A `"conv"` stage of depth 0 keeps its input. The stem and stride-2 MBConvs pad symmetrically, as
    PyTorch does, and every stage MBConv drops its biases. `norm_layer` still stands in for the official BatchNorm, and
    the head stays one linear layer on the averaged features. The presets run at 224 pixels, which most did not.
- **Breaking:** `norm_max_group` reaches every GroupNorm of the blocks that take it: `LowFormerBlock` passes it to its
  `ConvAttention` and `MBConv`, `RFAttentionBlock` to its `RFAttention` and `MBConv`, `PWSEDownsampler` to all its
  GroupNorms, and SHViT's `BasicBlock` to its `DoubleConvBlock` FFN and `SHSA` mixer; before, those ignored it.
  `ConvAttention`, `DoubleConvBlock`, `MBConv`, `DSConv`, `RFAttention`, `RFAttentionBlock`, and `PWSEDownsampler` take
  `norm_max_group`, where several of them accepted it through `**kwargs` and dropped it, as `LowFormer`, `ReduceFormer`,
  and `SHViT` did. With the default 32 nothing changes. A model built with another value computes different outputs, and
  its 2.8.1 checkpoints still load without error, since group counts are not part of the checkpoint.
- **Breaking:** Prefix tuning projects queries, keys, and values through the wrapped attention's own projection, so
  `PMDAttention` keeps its trainable query and value biases and `MaskedKeyAttention` drops its key bias, as their
  unwrapped forward passes do. Prefix deltas trained with 2.8.1 on PMT decoders and LingBot ViTs still load without
  error and compute different outputs.
- **Breaking:** Core `Attention.__call__` calls `_project_qkv(x, key=..., inference=...)`, so a subclass that overrides
  `_project_qkv(self, x)`, as 2.8.1's `MaskedKeyAttention` did, raises `TypeError`; the override must accept
  keyword-only `key` and `inference` and hand them to the projection it calls.
- **Breaking:** `TabPFN` always calls its label embeddings and decoder with keyword `key` (`None` only when the model
  got none) and `inference`, so custom ones, passed as classes or registered with `register_embedding` or
  `register_decoder`, must accept both and forward them to any layer that may be replaced. Layers with the 2.8.1
  signatures `(y)` and `(train, test, targets, n_train)` raise `TypeError`.
- **Breaking:** `FourierFTConfig` now targets `attention.qkv` and `attention.proj` by default, like `LoRAConfig` and HF
  PEFT's FourierFT target mapping. The previous empty `TargetSpec()` selected every leaf, so `apply_fourierft` raised
  `TypeError` on the first non-linear layer unless a target was passed. Models whose linears carry no attention tags now
  need an explicit target, as with LoRA.
- **Breaking:** `lora_transformer_all_linear` no longer wraps the linears of modules tagged `head`, following PEFT's
  `all-linear`, which leaves out the output layer. This covers the classifier and whole head modules such as `MLPHead`,
  `class_head`, `mask_head`, `projection_head`, `upscale`, or decoder heads. `TrainableSpec(mode="peft")` trains those
  leaves in full. With `train_head=False` they now stay frozen instead of training LoRA factors. A model adapted with
  the earlier recipe has `head.base.*` and `head.lora_*` leaves, so build its template with
  `apply_lora(model, LoRAConfig(rank=rank, alpha=alpha, target=TargetSpec(predicate=is_linear)), key=key)`, the earlier
  recipe, to load its full checkpoints. LoRA delta bundles still load.
- **Breaking:** `partial_ft_last_k_blocks` and `partial_unfreeze` (`PartialUnfreezeConfig.train_norm`) no longer train
  the normalization layers of frozen blocks. With `train_norm=True` (the default) they add only the norm leaves that
  come after the last block in PyTree order, such as the final `norm` or `ln_final`. Pre-block norms (SAM 3 `ln_pre`,
  convolutional stem norms) stay frozen, and head norms follow `train_head`. This matches MAE partial fine-tuning, which
  freezes all other blocks, so the backward pass stops at the first selected block. Plans train fewer leaves and lose
  the `block_NN_no_decay` groups of frozen blocks; parameters and checkpoints are unchanged. To train every norm, use
  `prepare_finetune(model, trainable=TrainableSpec(mode="partial", depth_range=..., train_norm=True))`.
- **Breaking:** `apply_scale_shift` raises `ValueError` when the config `axis` contradicts the output axis a selected
  layer's type was registered with in `register_affine_output`, for example the default `"feature"` axis on
  convolutions, `GroupNorm`, `LayerNorm2d`, `RMSNorm2d`, or `SimpleNorm2d`, whose output channels come first. These
  configurations used to fail at forward time or silently scale the wrong axis. Use `axis="channel"` or
  `ScaleShiftConfig.convnet()`.
- **Breaking:** `meristax.finetune.save_delta` raises `ValueError` when `base_model` is given and the model has leaves
  that differ from it but that `spec` does not select, for example a trained head saved without `spec` or with
  `train_head=False`. Before, it silently wrote a bundle that restored the untrained values. Pass the `TrainableSpec`
  used for training as `spec=`, reset those leaves to `base_model`'s values to leave them out deliberately, or save the
  whole model with `meristax.serialization.save_model`. Merged adapters, such as merged PiSSA or LoRA, are compared
  without false positives. Bundles that saved correctly before are written byte-identically.
- **Breaking:** Named `cls`, `mean_patch` and `cls_patch_mean` pooling in `extract_features`, `FeatureExtractor`,
  `LinearProbe` and `make_linear_probe` follows the model's token layout, as `FeatureSpec` does. Register and
  distillation tokens are excluded for models that publish prefix metadata, now including `PMT`, which exposes its
  encoder's class and register token count as `num_prefix_tokens` (its structure and checkpoint signatures are
  unchanged). On `PromptedModel`, `prepend_to` and `exclude_prompt_tokens_from_pool` are honoured: with
  `before_all`/`input` the CLS token is the real class token, not the first prompt, and with
  `exclude_prompt_tokens_from_pool=False` the prompts and patches are averaged without the registers. ViT-like models
  without prefix tokens (for example FasterViT) no longer drop their first patch, and `cls_patch_mean` on them raises
  `ValueError`. On prompted models without a prefix token, the first input token, which `after_cls` prompts follow, is
  kept as a patch token in both the named and the `FeatureSpec` patch reductions. Named `cls_patch_mean` on
  `VisionTransformer` and `AudioSpectrogramTransformer` reads the normalized CLS and patch tokens instead of the
  pre-norm ones, following the DINOv2 linear-evaluation convention. On their feature dicts, pooling modules (for example
  `MeanPatchPool(num_prefix_tokens=...)`) and the names without a normalized entry (`gem`, `mean_token`, `last_token`,
  `attention`), also through `pool_features`, now pool the final-norm token sequence (CLS, distillation, register, then
  patch tokens) instead of `x_prenorm`, so they match the named readouts; dicts without `x_norm_patchtokens` still fall
  back to `x_prenorm`. Linear heads trained on the previous readouts see different inputs. Raw-array `pool_features`
  keeps its one-prefix-token default.
- **Breaking:** `PromptedModel` reads out like the reference VPT (Jia et al. 2022): `__call__` applies the base's final
  norm and then the base's `global_pool` at the prompt layout. `"token"` reads the real class token, also under
  `prepend_to="before_all"`/`"input"` where it follows the prompts. `avg`/`max`/`avgmax`/`cls_patch_mean` reduce the
  patch tokens without the registers, and include the prompts only when `exclude_prompt_tokens_from_pool=False`. A new
  `PromptedModel.forward_features()` returns the final-norm prompted tokens, and a `global_pool` property exposes the
  readout. `extract_features`, `FeatureExtractor`, `LinearProbe` and `make_linear_probe` therefore pool prompted ViTs on
  normalized tokens instead of the pre-norm `features()` output, as for an unprompted ViT. On prompted models,
  `pool="auto"` gives the same readout as `__call__` (for example, the first input token for `SoftPromptConfig`), and
  `FeatureSpec(pooling="native")` now works. Heads trained on the previous prompted readouts see different inputs.
- **Breaking:** `meristax.core.factory.build_model_variant(pretrained_variants=None)` allows `pretrained=True` only for
  registry variants whose checkpoint identifier (after `pretrained_identifiers` mapping) has a published archive in
  `meristax._pretrained.PRETRAINED_ARCHIVE_SHA256`; before, `None` meant unrestricted. Pass `pretrained_variants`
  explicitly to restrict further. `pretrained=True` on a variant without a published archive (plain `vit_*`, `vit5_*`,
  MobileNetV3, LowFormer, ReduceFormer, AttNet, DEQ, IFormer, and variants in user registries) therefore raises a
  `ValueError` before the model is built, naming the variants that have weights if there are any, instead of attempting
  a download that fails with an HTTP error.
- **Breaking:** `ast_tiny_patch16_224`, `ast_small_patch16_224`, `ast_base_patch16_224`, and `ast_base_patch16_384`
  build the reference AST architecture (YuanGongND/ast: a timm DeiT backbone plus `mlp_head`). They use exact GELU
  instead of the tanh approximation, LayerNorm `eps=1e-6` in the blocks and final norm instead of `1e-5`, and a
  LayerNorm with `eps=1e-5` before the classifier. The new head norm adds `head_norm.weight`/`head_norm.bias` leaves, so
  checkpoints saved from these factories with the old defaults no longer load, and outputs change. The pretrained
  AudioSet and SpeechCommands variants and the `AudioSpectrogramTransformer` constructor defaults are unchanged.
- **Breaking:** `LearnedPosEmbed` resamples its patch table at sizes other than `embed_size` the way PyTorch's
  `F.interpolate(align_corners=False)` does, in float32 and returned in the table's dtype. Without antialiasing, bicubic
  uses PyTorch's A=-0.75 kernel with replicated borders; it previously used JAX's Keys A=-0.5 kernel with renormalized
  borders. ViT factories resample as their reference implementations do: `vit_*` use timm's antialiased bicubic,
  `dinov2_*` bicubic without antialiasing and with `interpolate_offset=0.1`, `dinov2_*_reg` antialiased bicubic without
  an offset (as the DINOv2 hub builders), `siglip2_*` plain bicubic (as Hugging Face `SiglipVisionEmbeddings`), `tips_*`
  antialiased bilinear, and `vit5_*` plain bicubic. Outputs at native size are unchanged; only `dynamic_img_size=True`
  inputs at other sizes, and direct `resample` calls, change.
- **Breaking:** `VisionTransformer` feature metadata (`positional_configuration`, recorded by PMT artifacts and feature
  caches) lists `global.interpolation` and `global.interpolate_offset` when they differ from bicubic without an offset.
  The recorded values change for `vit_*`, `dinov2_*_reg` and `tips_*` (`global.antialias` is now `True`, and `tips_*`
  also gains `global.interpolation=bilinear`) and for `dinov2_*` (adds `global.interpolate_offset=0.1`), so artifacts
  recorded against those encoders before this change no longer match. Records with `global.antialias=False` and no
  offset (`siglip2_*`, `vit5_*`, and ViTs built with the defaults) keep the same keys and values and still match, but at
  sizes other than `img_size` those encoders now resample with PyTorch's bicubic kernel.
- These built-in core and vision layers default `key` to `None`: `Attention`, `AttentionBlock`, `Mlp`, `SwiGlu`,
  `SwiGluFused`, `Residual`, `BlockChunk.__call__` and `BlockChunk.intermediate_features`, `Mamba2Mixer`,
  `WindowedAttention`, `HATBlock`, `SHMA`, `SHMABlock`, `MMSA`, `SQA`, `LinearAngularAttention`, `RFAttention`,
  `RFAttentionBlock`, `PWSEDownsampler`, `HWDConv`, `PosCNN2D` and `DinoRoPE.get_factors`. Deterministic
  `inference=True` calls no longer need a key. Outside inference, layers that split keys raise `ValueError` without one
  instead of `TypeError`, and `HWDConv` with active dropout raises Equinox's dropout `RuntimeError`. `Mamba2Mixer`, and
  `HWDConv` without dropout, draw no randomness and so run without a key. Parameter order is unchanged, so positional
  callers keep working.
- Every `tagger` parameter in `meristax.finetune` defaults to `None`: the tagger the model declares, else
  `canonical_tags_for_path` (else the `head`/`classifier` path rule in the merging functions), so a model that declares
  its tagger needs no `tagger=` argument.
- Model and layer forward passes hand their `key` and `inference` to the linear layers they call, for layers that ask
  for them (such as fine-tuning wrappers with dropout), FasterViT's position-bias MLPs included; models without such
  layers compute the same program as before. These take new keyword-only `key` and `inference` arguments: in
  `meristax.core`, `LinearStack`; in `meristax.tabular`, `Attention.cross`, `CrossAttention`, `InContextAttention`, and
  the built-in label embeddings and decoders; in `meristax.vision`, EoMT's `MaskEmbedding`, the PMD laterals, and
  `PosEmbMLPSwinv1D` and `PosEmbMLPSwinv2D`; in `meristax.finetune`, `LinearHead`, `MultiLabelHead`, `CTCHead`, and
  `AdapterFusion.attention_weights`. The tabular blocks pass them to their attention.
- Leaves a tagger tags `buffer` are buffers: masks exclude them, `weight_decay_mask` never decays them, and PEFT methods
  do not wrap a layer whose rewritten weight (or bias, for IA3 and scale/shift) is one. A target selecting only such
  layers raises `ValueError`.
- PEFT linear wrappers return the dtype of their input and accept `key` and `inference` keywords. LoRA-FA updates, DoRA
  row norms, and the OFT Cayley solve are computed in at least float32. `RandLoRALinear.delta_weight` and
  `FourierFTLinear.delta_weight` return the adapter's dtype instead of the base weight's, and
  `OrthogonalLinear.effective_weight` returns the promoted dtype of the base weight and the adapter instead of the base
  weight's.
- `TrainableReport.adapter_params` and `TrainableReport.mergeable` cover LoRA-FA, RandLoRA, FourierFT, OFT, DoRA, VeRA,
  and scale/shift leaves. `mergeable` is also false when `merge_peft` would reject the model's wrappers, flags, or
  bases: a wrapper built with `mergeable=False`, scale/shift on a base that cannot fold it, or scale/shift on a
  bias-free layer, whose shift folds only while it is zero.
- `merge_scale_shift` and `merge_peft` under tracing (`jax.jit`, `eqx.filter_eval_shape`) raise `ValueError` for a
  scale/shift on a bias-free layer, since a traced shift cannot be known to be zero, instead of
  `jax.errors.TracerBoolConversionError`. An eager zero shift still folds.
- The documentation is reorganized: `README.md` is a compact landing page, and `docs/index.md` links one guide per
  modality (vision, segmentation, SAM 3.1, language, audio, tabular, time series), per infrastructure topic (pretrained
  models, checkpoints, customization, mixed precision, ONNX export), and per fine-tuning topic, including a tutorial,
  PEFT methods, heads, regularization, recipes, and Optax and Auxinax (formerly Rollfast) integration. `docs/usage.md`
  is replaced by these guides. Every Python example in `README.md` and `docs/` runs in `tests/test_docs_snippets.py`.
- Constructors no longer share mutable default arguments. Per-stage sequences (`dims`, `depths`, `num_heads`, `modules`,
  ...) default to tuples and accept any sequence, and keyword-argument dicts (`ffn_kwargs`, `norm_kwargs`,
  `module_kwargs`, `downsampler_kwargs`, `local_pos_embed_config_*`, and the `convert_torch_to_equinox` configs) default
  to `None`, meaning empty or the previous default.
- `uniform_soup` raises `ValueError` for a `weights` string other than `"equal"`.
- `register_model` and the layer-registry decorators are typed to return the decorated class, so type checkers keep
  concrete model and layer types.

### Fixed

- LoRA and DoRA dropout applies in training wherever Meristax calls the wrapped layer with its key and mode: inside
  built-in models (PartialFormer's query-attention projection included), the fine-tuning heads, bottleneck adapters,
  AdaptFormer and AdapterFusion, TabPFN, and under another PEFT wrapper on the same layer (IA3, VeRA, scale/shift,
  LoRA-FA, RandLoRA, FourierFT, AdaLoRA, OFT). Before, it was silently skipped.
- TabPFN's feature encoder and column aggregator draw drop-path decisions and dropout masks per column and per row
  instead of reusing one key across the table. Training outputs for a given key change; inference outputs do not.
- `LinearProbe`, `extract_features(pool="attention")`, and `extract_features` with a `FeatureSpec` give the model or
  endpoint, the probe head, and attention pooling independent keys instead of one shared key. Pooling keeps the caller's
  key, so pooled features and evaluation outputs are unchanged; training-mode draws of the model and head change.
- LoRA, DoRA, IA3, and scale/shift on the `qkv` of `MaskedKeyAttention` (LingBot ViTs and
  `attn_layer="maskedkeyattention"`), which the default `LoRAConfig` and `ScaleShiftConfig` target, no longer fail with
  `AttributeError` on the first forward pass, and merging them keeps the outputs. The layer accepts leading batch axes.
- IA3 with projection segments, as on a fused `qkv` by default, no longer fails with `AttributeError` when LoRA, DoRA,
  VeRA, or scale/shift wraps the same layer afterwards.
- `merge_lora`, `unmerge_lora`, and `strip_lora` fold LoRA-family wrappers (LoRA, LoRA-FA, RandLoRA, FourierFT, AdaLoRA)
  stacked on one layer, innermost first, and `merge_lora_fa`, `merge_randlora`, and `merge_fourierft` fold through
  LoRA-family wrappers below theirs. The per-method merges (`merge_lora`, `merge_ia3`, `merge_vera`,
  `merge_scale_shift`, ...) raise a `ValueError` pointing to `merge_peft` when a wrapper's base is a wrapper of a method
  they do not fold through.
- `l2_sp_loss` leaves the trainable leaves of every PEFT method (VeRA, LoRA-FA, RandLoRA, FourierFT, OFT, and AdaLoRA
  included) out of its shared penalty, and `adapter_norm_loss` penalizes all of them by default. The new-head penalty
  (`beta > 0`) takes only leaves whose tags include `head`, no longer every path containing `head` (such as `iou_head`
  or `memory_heads`). Loss values change for such models.
- `lora_config_to_dict` records `target.expected_logical_ids`, so continued-SSL plan metadata keeps it.
- `LoRAFAConfig` with `A_init="orthonormal_rows"` (the default) raises `ValueError` for a rank above the layer's input
  width instead of failing in the forward pass.
- `Sam3Tracker.empty_state`, and so `propagate` and `commit`, work when LoRA wraps `pointer_time_proj`.
- SAM 3 `detect` no longer fails with `AttributeError` when a PEFT method wraps the layers of `BoxRelativeBias.embed_x`
  or `embed_y`.
- A PartialFormer `BlockChunk` hands a downsampler with dropout its own key instead of the chunk's, and
  `ReduceFormer.features` and `intermediates` give the stem block a key of its own instead of the stem conv's. Training
  outputs for a given key change where those layers draw randomness; inference outputs do not.
- `RFAttention` with several scales initialises each scale's aggregation conv from its own key instead of one shared
  key. Random initialisation changes for multi-scale modules only; single-scale ones and pretrained weights do not.
- `load_weights` and `inspect_checkpoint` read a `.tar.lz4` checkpoint archive through one open handle and hash the
  bytes they extract or check, instead of hashing the archive and then reading it again. `load_weights` checks its
  trusted digest against those very bytes before the extraction is committed or an existing one is reused, so an archive
  replaced or modified after its digest was checked is rejected with `Checkpoint archive checksum mismatch` and leaves
  no extraction.
- `apply_lora` and `apply_dora` use the fused-QKV wrappers for layers tagged `attention.qkv`, not only for paths with a
  `qkv` part, and PEFT targets skip loose arrays instead of raising `TypeError`.
- Wrappers around arbitrary layers (`ScaleShiftWrapper`, adapter blocks, prefix-tuned and prompted models, heads) read
  the layer's signature to decide whether to pass `key` and `inference`. They no longer call a layer again after it
  raises a `TypeError` of its own, and `ScaleShiftWrapper` keeps passing the key to a layer that takes no `inference`.
  Adapter blocks around built-in blocks now evaluate with `inference=True` and no key.
- `load_delta` restores a scale/shift delta on a layer sized by a `scale` array, which `apply_scale_shift` accepts.
- `softmax_cross_entropy_with_integer_labels` gives an infinite loss for a label on a `-inf` logit, with the finite
  gradient `softmax(logits) - one_hot(labels)`, instead of a NaN loss and gradient. A slice whose logits are all `-inf`
  still gives NaN. In a slice with `+inf` logits, those logits share the probability evenly, so the loss is `log(count)`
  for a label on one of them and infinite otherwise, with the same gradient formula, instead of NaN.
- Downloads read the SHA-256 that Hugging Face sends as `X-Linked-Etag` on its redirect. Before, they read the CDN's
  `ETag`, a different hash, so an archive with no pinned digest failed with a checksum mismatch.
- `full_ft_llrd` and `partial_ft_last_k_blocks` run on models without a patch embedding.
- `set_dropout_rate` and `set_stochastic_depth_rate` no longer resolve `exclude` on models without the modules they
  change.
- `replace_head` checks conv heads' channels, with `sample_features` read channels-first.
- Selector predicates see any `eqx.nn.Conv`, and `include`/`exclude` globs also match dotted dictionary keys.
- LoRA-FA gradients with respect to float16 inputs no longer fail on mixed dtypes, DoRA factored norms of float16
  weights no longer overflow, and OFT runs in bfloat16.
- Applying a PEFT method to a layer already wrapped by DoRA or OFT raises `ValueError` when it is applied, instead of an
  `AttributeError` or `TypeError` in the forward pass. Apply DoRA and OFT after the other methods.
- `ewc_loss` leaves out buffers, as the other regularizers do, which changes its value (and its `mean` reduction) on
  models with buffers. It takes a `tagger`. `l2_sp_loss` and `adapter_norm_loss` also read the tags modules give leaves,
  such as `buffer`.
- rsLoRA scaling (`RsLoRAConfig`, or `scaling="alpha_over_sqrt_r"` on LoRA, LoRA-FA, RandLoRA, PiSSA, and DoRA) no
  longer raises `ConcretizationTypeError` under `jax.jit` or `eqx.filter_eval_shape`, so `prepare_finetune`,
  `inspect_trainables`, and `merge_peft` work with it. The scaling is now computed on the host as
  `alpha / math.sqrt(rank)`, like HF PEFT, which can shift it by one float32 ulp for some ranks.
- `MultiLabelHead(bias_prior=...)` and the implicit-layer `Gated` injector and `Damped`/`DampedProject` stabilizers
  (learnable alpha) compute their initial logit on the host, so they can be built under `eqx.filter_eval_shape`.
- `ScaleShiftConfig.paper_lian2022_vit()` scales the patch embedding per embedding channel (`axis="channel"`), as the
  SSF reference's `ssf_ada` does. Previously, including in 2.x, a ViT forward pass with the preset failed with a
  broadcast `ValueError` on the Conv patch embedding, or scaled the patch-grid width when the grid width equalled the
  embedding width. `merge_peft` now folds it into the Conv patch embedding. The preset's other targets run per token, so
  their outputs are unchanged.
- `save_model`, `load_weights`, `save_pmt_checkpoint`, `load_pmt_checkpoint`, `save_pmt_decoder`, and `load_pmt_decoder`
  accept `str` and `os.PathLike` paths instead of raising `AttributeError`. `save_delta` accepts any `os.PathLike`; its
  `TypeError` now reads "save_delta path must be a str or os.PathLike.". `inspect_checkpoint`, the public fine-tuning
  serialization functions, `SentencePieceTokenizer`, `ClipBpeTokenizer`, and `load_image` are annotated
  `str | os.PathLike[str]`.
- `ATConv` (used by `AttNet` and by `atconvblock` stages in `DEQ`) pools its generated-kernel summaries over the same
  windows as `torch.nn.AdaptiveAvgPool1d` in the reference implementation. Inputs whose feature maps have fewer than
  `kernel_size**2` positions, for example `attnet_*` below 96 x 96 pixels, no longer raise `ZeroDivisionError`. Outputs
  change whenever a stage's `H * W` is not a multiple of `kernel_size**2`, which includes 224 x 224 inputs. `ATConv` no
  longer has a `pool` attribute; it held no arrays, so checkpoint signatures and saved weights are unaffected.
- A ViT with a learned absolute position embedding and `dynamic_img_size=True` exports to ONNX at sizes other than
  `img_size`. The table is resampled with `jax.image.scale_and_translate`, which jax2onnx lowers to dense weight
  contractions instead of the bicubic ONNX `Resize` that ONNX Runtime 1.28 rejected.
- The experimental catalog descriptor for `timeseries/t0_alpha` lists `group_ids` and `variate_type` as `int32`, the
  dtype `T0.predict` feeds the backbone, instead of `int64`, which JAX truncates to `int32` unless x64 is enabled.
  `T0.predict` builds its group ids as `int32` even when x64 is enabled.
- `meristax.finetune.save_delta` records `metadata["trainable_params"]` (and `trainable_fraction`) as the trainable
  parameters the bundle restores. It now counts the stored head, norm, bias, and base-weight differences, which it used
  to leave out. It no longer counts frozen arrays the bundle keeps only to rebuild a wrapper (VeRA and RandLoRA random
  bases, the PiSSA residual, LoRA-FA's frozen `A` and correction matrix). With every trainable leaf changed, the count
  now equals the plan's `report.trainable_params`. Bundle format and hashes are unchanged, and existing bundles load as
  before.
- `TabPFN` handles non-finite targets and outputs as the TabPFN-3 forward does. In a float `y`, `NaN` and `±inf`
  training targets are replaced with the mean of the finite training targets (`0` when none is finite; classification
  rounds imputed values up) before both label embeddings. Before, one such target turned every output into `NaN`. The
  decoder still reads the raw targets. The model output goes through `nan_to_num(nan=0.0)`, so `NaN` becomes `0` and
  `±inf` becomes the dtype's largest or smallest finite value. Outputs for finite inputs are unchanged.
- Corrected the `IFormer` docstring (the mobile iFormer of Zheng, ICLR 2025, arXiv 2501.15369, not the Inception
  Transformer), the ConvNeXt-Zepto and `ConvNeXtBlock` docstrings (`zepto_rms` variants use SimpleNorm2d, as in timm,
  not RMSNorm2d), the SHSA name (Single-Head Self-Attention), and the Castling-ViT citation year (2023).

### Removed

- **Breaking:** Removed `vision.models.parcae` (previously `equimo.vision.models.parcae`: `VisionParcae`,
  `VisionParcaeDiagonalInjection`, `VisionParcaeDiagonalExactZOHInjection`, `VisionParcaeLinearInjection`,
  `VisionParcaeAdditiveInjection`, `BInitMode`, `dynamics_from_alpha`, and
  `vision_parcae_{tiny,small,base}_patch16_224`) and the `"vision_parcae"` registry entry.
- **Breaking:** Removed `meristax.finetune.LoRAPlusLabelConfig` (also exported from `meristax.finetune.peft`), which
  nothing read. LoRA plans always label the factors `lora_A_*` and `lora_B_*` (tags `lora.factor_A` and
  `lora.factor_B`), which optimizer LoRA+ rules such as Auxinax's `lora_b_lr_ratio` match.
- **Breaking:** Removed the `interpolation` keyword of `LearnedPosEmbed.__call__` and `LearnedPosEmbed.resample`, and
  the `dim` keyword of `resample`. The filter is now the module's static `interpolation` field, and `resample` no longer
  resizes the channel axis.

## [2.8.1] - 2026-11-11

### Fixed

- DEQ models run in bfloat16. Equimo now requires banax 0.1.5, whose fixed-point solvers keep their convergence errors
  in float32 instead of failing on a dtype change inside the solver loop.

## [2.8.0] - 2026-11-10

### Added

- SAM 3.1 in `equimo.vision.models.sam3` (`Sam3`, `sam31_multiplex`, `decode_concepts`, the prompt and output types and
  an experimental video tracker), `sam31_text` and `ClipBpeTokenizer` in `equimo.language` with a `clip` extra, and
  converted weights under the SAM License. See `docs/sam3.md`.
- SAM 3.1 prompting helpers: `encode_concept`, `source_size` for prompts given in original pixels, default positive
  interactive labels with validation, and `decode_concepts` keeping every query by default.
- `Sam3VideoTracker.remove_object`.
- `equimo.core.parameters` describes how optimizers should treat each leaf, for every training workflow:
  `trainable_mask` (an Equinox filter excluding buffers), `weight_decay_mask` (also usable as an Optax `mask`),
  `DEFAULT_NO_DECAY_TAGS`, `buffer_mask`, `module_tags`, and the field markers `buffer()` and `tagged(...)`. The path
  tagger moved to `equimo.core.tags`; `equimo.finetune` and `equimo.finetune.tags` re-export the same functions.

### Changed

- RoPE and Swin position embeddings compute the values that follow from their configuration (`VisionRoPE.freqs`,
  `DinoRoPE.periods`, `RoPE.rotations`, and the `PosEmbMLPSwinv1D`/`PosEmbMLPSwinv2D` coordinate and index tables) when
  used instead of storing them as PyTree leaves, so optimizers no longer see them and weight decay can no longer change
  them. They remain readable as attributes but cannot be replaced with `eqx.tree_at`; set them through constructor
  arguments. The structural signatures of models using them change. Checkpoints, fine-tuning bundles, and PMT artifacts
  saved by earlier versions still load; `load_weights` raises `ValueError` when a stored value differs from the computed
  one by more than rounding, for example after weight decay, and `load_delta` raises `FineTuneBundleError` for a bundle
  whose trained delta changed such a value. Earlier versions cannot read checkpoints, bundles, or PMT artifacts that 2.8
  saves for these models. The value hashes that identify a model (fine-tuning bundle base-checkpoint hashes, merge
  checks, PMT encoder digests) cover the static fields of these modules instead, such as RoPE `base` and
  `periods_dtype`, so a base model that differs only in those settings is rejected.
- Frozen PEFT arrays are declared buffers and excluded from every trainability mode: VeRA `vera_A`/`vera_B`, LoRA-FA
  `frozen_A`/`correction_matrix`, RandLoRA bases, PiSSA `base_weight_delta`, OFT `unmerged_weight`, and a fixed
  AdaptFormer `scale`. `mode="full"` previously trained the VeRA bases, the LoRA-FA correction matrix, and the OFT
  backup weight. `make_param_labels` without `trainable_paths` gives buffers the label `None` instead of a decay label.
- The default no-weight-decay policy (`LLRDConfig.no_weight_decay_tags`, `DEFAULT_NO_DECAY_TAGS`) also excludes layer
  scales (`block.layer_scale`, including PMD lateral scales) and state-space dynamics (`ssm`: Mamba `A_log`, `D`,
  `dt_bias`; Parcae `A_log`, `dt_bias`, `B`, `C`). Leaves of registered normalization layers are tagged `norm` whatever
  their field name, including norms inside `eqx.nn.Sequential`, and leaves named `*_bias` are tagged `bias`. The path
  tagger also tags the Swin-v2 continuous position-bias MLP (`pos_emb_funct`, used by FasterViT HAT blocks)
  `embedding.position`. These tags change tag-based selection (`TargetSpec` tags, `train_norm`, `train_bias`, and the
  `norm`, `head_plus_norm`, `bias`, and surgical modes), parameter roles, plan labels, and plan fingerprints.
  `CANONICAL_TAGS` gains `ssm`, `buffer`, and `vector`.
- The path tagger tags arrays with at most one axis `vector`, and the default no-weight-decay policy excludes them, as
  timm, MAE, and OpenCLIP do. With the tags above, built-in backbones need no `vector` tag; PEFT and probe-head vectors
  no longer decay: DoRA magnitudes, AdaLoRA singular values, VeRA and RandLoRA scales, IA3 vectors, FourierFT
  coefficients, scale/shift parameters, adapter residual scales, and the `AttentionPool` and
  `AttentionPoolingClassifierHead` query vectors. Their plan labels change from `*_decay` to `*_no_decay`.
- Position-embedding tables are evaluated while tracing, so `jax.jit` programs and ONNX exports hold them as constants.
  MLLA attention rotates queries and keys with one RoPE call, so its programs hold one table per block. Exporting `RoPE`
  (MLLA) or the Swin tables to ONNX needs a jax2onnx release that includes enpasos/jax2onnx#291; jax2onnx 0.17.1 and
  0.18.0 fail on them.
- `VisionParcae.weight_decay_mask()` follows the default policy, so it also leaves biases, norms, layer scales, vectors,
  and position embeddings undecayed.
- `update_ema_model` averages only trainable leaves; integer arrays and buffers take the current model's values.
- `l2_sp_loss`, `adapter_norm_loss`, and `task_vector_norm_loss` skip buffers.
- `VisionTransformer` raises `TypeError` for unknown constructor arguments instead of ignoring them.
- `DropPath` keeps or drops the whole unbatched input with one draw, matching `DropPathAdd`; it previously dropped rows
  of the leading axis (tokens or channels) independently.
- `PromptedModel.__call__` raises `ValueError` when the base model has no `head`; use `features()` for headless models.
- `apply_adalora` raises `ValueError` for a nonzero `dropout`, which AdaLoRA wrappers cannot apply.
- `load_image` raises `ValueError` when only one of `mean` and `std` is given.
- Tokenizer files are cached under a directory derived from the full URL, so pinned revisions no longer share a cache
  entry; existing tokenizers are downloaded once more.

### Fixed

- `FasterViT` runs models with three or more stages. Their window stages previously raised `ValueError` on every forward
  endpoint.
- `SHViT.__call__` pools before its final norm. It previously raised `ValueError` with the default `norm_layer`.
- `FeatureSpec(pooling="attention")` returns the feature dtype instead of float32 for low-precision features.
- `apply_eva_lora` skips targets it already wrapped instead of raising for missing activation artifacts.
- `MllaBlock` (used by `Mlla` and `Vssd`) applies its output projection to the gated attention output and keeps the
  first convolutional position encoding in the residual stream, as in MLLA and VSSD. Outputs of these models change.
- EUPE ViTs use the DINOv3 patch RoPE configuration, including training-time coordinate rescaling, which their config
  previously set under an ignored key. Inference outputs are unchanged.
- EUPE ViTs compute their RoPE periods in bfloat16, as the EUPE checkpoints store them. Pretrained outputs are
  unchanged; models built with `pretrained=False` previously used float32 periods.
- LoRA-FA with `custom_vjp=False`, RandLoRA, and AdaptFormer with a fixed scale stop gradients to their frozen arrays.
- `GroupSpec.tags` holds the tags shared by every leaf of the group instead of the first leaf's tags, so tag-based
  optimizer rules, such as Auxinax's `GroupRule(tag=...)`, no longer depend on which leaf a group happened to start
  with.
- `apply_lora_rank_pattern` keeps the `metadata` of LoRA wrappers, such as PiSSA's initialization record.
- Plans with layer-wise learning-rate decay, or other non-uniform multipliers, on PEFT models no longer raise
  "inconsistent learning rate": PEFT labels then also name the block, head, or embedding (`lora_A_block_03_decay`
  instead of `lora_A_decay`). Labels under uniform rates are unchanged.
- `apply_adalora` honors `scaling="alpha_over_sqrt_r"`.
- The `dynamictanh` norm (`DyT`) can be used as a block `norm_layer`.
- Adapters, AdaptFormer, scale/shift, and `AttentionPool` return the activation dtype instead of promoting bfloat16 to
  float32.
- `save_delta` without `base_model` accepts a `TrainableSpec(mode="peft")` that trains no head, norm, or bias.
- `SentencePieceTokenizer` checks for the `language` extra before downloading, writes downloads atomically, and times
  out after 60 seconds.
- PyTorch conversion renames only whole `scale` and `kernel` path components, keeps dictionary keys in parameter names,
  and rejects an unknown `source` even when a `torch_model` is given.

## [2.7.0] - 2026-10-26

### Added

- `equimo.core.ops` exports `softmax`, `log_softmax`, `softmax_cross_entropy_with_integer_labels`, and
  `softmax_cross_entropy_with_logit_targets`, following "A Fix for Softmax and Cross-Entropy". They compute in at least
  float32, return the input dtype, and keep the dominant logit's small gradient at high confidence. The logit-target
  loss, for distillation, also preserves near-equality gradients, stops target gradients, and supports higher-order
  derivatives.
- Experimental fused attention: `equimo.core.layers.with_attention_implementation(model, "cudnn")` runs core,
  prefix-tuned, and tabular attention through cuDNN's fused kernel for bfloat16 or float16 models on CUDA GPUs, and
  attention modules accept the same choice as an `implementation` argument. On an RTX 4080, it shortened ViT and EoMT
  training steps by 7-22% and reduced their temporary memory by 17-56%. It does not support attention dropout or
  jax2onnx export; the default `"xla"` implementation is unchanged.
- `semantic_crop_origins` places the fewest evenly spaced crops that cover a scaled image, for sliding-window evaluation
  with `merge_semantic_crops`. With the shorter side scaled to the crop size, it matches the EoMT reference's windows,
  except that its last crop always ends at the image edge: the reference's floating-point spacing stops a pixel short
  for some sizes, such as a 1,347-pixel side with 448-pixel crops.

### Changed

- Equimo requires JAX and jaxlib 0.11.1 or newer. With it, a compiled step that captures both a frozen encoder and its
  images as constants matches eager execution, which JAX 0.8.1 did not.
- Attention pooling, attention-pooling heads, adapter fusion, the tabular decoder, and the `"softmax"` activation
  compute softmax in at least float32 with the corrected derivative of `equimo.core.ops.softmax`, returning the model
  dtype. Tabular attention computes its softmax in at least float32. Attention logits are cast before scaling, avoiding
  a second bfloat16 rounding when the square root of the head dimension is not a power of two. Float32 forward results
  and checkpoint structure are unchanged.

### Fixed

- Query classification uses stable cross-entropy, so confident correct predictions retain nonzero losses and target
  gradients.
- `selective_scan` returns the input dtype. Its float32 scan state leaked into bfloat16 outputs, unlike `ssd`.
- `merge_semantic_crops` raises a `ValueError` when the crops leave part of the scaled image uncovered. It returned NaN
  scores there instead, and any final resize spread them to every output pixel, so the argmax labelled the whole image
  class 0.

## [2.6.0] - 2026-10-17

### Fixed

- `anneal_mask_state` and `anneal_pmt_mask_state` return exactly zero mask probability from the declared end step. On
  GPUs, the float32 progress quotient could round just below one (600 / 600 is 0.99999994 on an H100), which left a
  probability near 3e-7 at that step and made `mask_free_eomt` and `mask_free_pmt` refuse a model whose annealing had
  ended.
- Masked attention in EoMT and PMT keeps each query mask with exactly the annealed probability. A query kept its mask
  when its uniform draw was at most the probability, so at probability zero a draw of exactly 0.0 (about one in 8.4
  million per query) still applied it. Only draws exactly equal to the probability change outcome.

## [2.5.2] - 2026-10-16

### Fixed

- The EoMT and PMT mask-head `ScaleBlock` accumulates its upscaling matmul in the input precision when that exceeds
  float32. In 2.5.1, float64 models computed the upscale in float32 on CPU and failed on GPU, where cuBLAS has no
  float64-input, float32-output GEMM.

## [2.5.1] - 2026-10-16

### Changed

- The EoMT and PMT mask-head `ScaleBlock` computes its 2 × 2, stride-2 transposed convolution as a matmul followed by
  depth-to-space. This avoids an untuned cuDNN fallback for the bfloat16 weight gradient that made GPU training steps
  several times slower at batch sizes of 12 and above. Parameters and checkpoints are unchanged; outputs match the
  previous implementation within floating-point rounding.

### Fixed

- `match_queries` and the query-segmentation losses no longer rely on dropping out-of-range scatter updates. Under
  `vmap` with `--xla_gpu_deterministic_ops` or `--xla_gpu_exclude_nondeterministic_ops`, jaxlib 0.11.2 and earlier write
  such updates into the next batch row (openxla/xla#49380), which silently produced non-optimal query assignments and
  wrong classification targets.

## [2.5.0] - 2026-10-15

### Changed

- Model forward and feature endpoints default `key` to `None` instead of a fixed `jax.random.PRNGKey(42)`. Deterministic
  inference (`inference=True`) needs no key; a stochastic forward pass without a key raises a `ValueError` instead of
  silently reusing the same randomness on every call.

### Fixed

- `extract_features`, `DenseProbe`, and the other fine-tuning wrappers no longer fail with their default `key=None` on
  ViT-family models (including DINOv2, DINOv3, SigLIP2, EUPE, and LingBot-Vision), VisionParcae, MobileNetV3, AST, the
  text encoder, TabPFN, and T0, whose feature endpoints required a PRNG key even in inference mode.
- VisionParcae with `state_init="zero"` runs deterministic inference without a key. Key-dependent configurations,
  including the default `state_init="like-init"`, raise an actionable error when the key is missing.

## [2.4.0] - 2026-09-24

### Added

- JAX-native query-segmentation assignment, validity-aware point sampling, class/mask/Dice losses, auxiliary-output
  composition, and inspectable batch/device reductions, with pinned upstream numerical references.
- Padding-aware PMT BatchNorm and configurable collective axes for synchronized statistics, preserving default model
  checkpoint layouts.

## [2.3.0] - 2026-09-24

### Added

- Exact spatial and intermediate ViT feature contracts, including patch grids, prefix-token order, normalization stage,
  positional metadata, and executable `FeatureSpec` endpoint options.
- A pointwise spatial linear probe with explicit feature geometry, ten-class pooled-probe qualification, and tested
  head-only and final-block fine-tuning plans.
- Native LingBot-Vision Small support with strict checkpoint conversion, pinned source and weight identities, and
  intermediate-feature reference checks.
- Native EoMT query segmentation with encoder-block query insertion, mask annealing, auxiliary predictions, semantic
  score reduction, and a full-encoder fine-tuning plan.
- A reusable plain mask decoder and frozen-encoder PMT compositions for DINOv3 Small and LingBot-Vision Small, with
  explicit lateral normalization state, encoder-bound feature caches, and full or decoder-only checkpoints.

### Changed

- Checkpoint readers accept caller-selected resource limits and validate array declarations before allocation.
- Pretrained loading verifies pinned archive identities. Selected probes have offline numerical and ONNX qualification
  records; EoMT and PMT have pinned numerical references.

### Fixed

- `MBConv` no longer fails when its pre-pointwise activation is `None`; a missing activation is applied as identity.

## [2.2.0] - 2026-09-05

### Added

- Expanded ConvNeXt model factories, including ConvNeXt V2 with Global Response Normalization, RMS-normalized variants,
  and overlapping stems.
- Pretrained weights for 66 ConvNeXt checkpoints: 40 V1 and 26 V2 variants, including FCMAE backbones and fine-tuned
  classifiers. Public factories support `pretrained=True` and named upstream checkpoint variants.
- Trusted timm reference fixtures for ConvNeXt Atto, ConvNeXt Zepto RMS with an overlapping stem, and ConvNeXt V2 Atto.
  Feature and classifier-logit parity runs through the same reference suite as DINOv3, with elementwise `atol=1e-4` and
  `rtol=1e-5`; direct Torch conversion tests also cover V2 blocks with overlapping stems.
- Bundled upstream license snapshots, a pretrained-model license index, and conversion attribution notices in source and
  wheel distributions. ConvNeXt V2 weights retain their upstream CC BY-NC 4.0 terms. T0 source provenance is documented
  separately from its checkpoint license.
- A reproducible CPU performance benchmark and [performance audit](docs/performance.md).

### Changed

- Pinned the pretrained Hugging Face repository to `6916a4a3d460cfa804419454baf3d153885f3b6a` and registered trusted
  SHA-256 digests for all new ConvNeXt archives.
- ConvNeXt conversion now uses pinned upstream revisions, strict parameter mapping, native-resolution feature and logit
  comparisons for two deterministic inputs, and an exact archive-reload check. The checked-in conversion report records
  source revisions, archive digests, and measured errors for all 66 checkpoints.
- Reduced tabular attention work by projecting keys and values only for training rows, and replaced PartialFormer's
  second permutation sort with an integer scatter.
- Reduced fine-tuning setup and merge/unmerge overhead through ancestor-based selector matching, batched PEFT wrapper
  replacement, and triangular solves in RegMean's Cholesky solver.
- Consolidated shared feature-stage execution, tabular registry registration, adapter forwarding, and LoRA lifecycle
  helpers while retaining their existing behavior.

### Fixed

- Global Response Normalization now has finite gradients for zero-valued channels while preserving its forward values.
- Pretrained ConvNeXt models use exact GELU, including the activated overlapping stem, to match upstream checkpoint
  numerics. Existing randomly initialized model defaults retain their approximate GELU behavior.

## [2.1.0] - 2026-08-10

### Added

- Layout-aware `RotaryFactors` and canonical rotary generation/application helpers under `equimo.core.layers`.
- An experimental `equimo.timeseries` namespace with the raw T0/T0-alpha patch-transformer backbone, converted
  pretrained weights, and a documented tensor, scaling, padding, and output contract.
- Apache-2.0 licensing and upstream attribution for the T0-derived modules, alongside Equimo's MIT-licensed original
  code.

### Removed

- **Breaking:** raw `(sin, cos)` rotary plumbing (`get_sincos()` and `rope_sincos=`), the general `qk_transform`
  attention callback, and rotary helper re-exports from attention modules. Rotary producers now return `RotaryFactors`
  from `get_factors()`, and attention accepts `rotary=`.
- **Breaking:** unused fine-tuning API surface identified by a code audit (nothing removed was exercised by
  documentation, examples, or tests beyond its own definition): the method-profile layer (`profiles.py`,
  `MethodProfile`, `FineTunePlan.profile`), the `*Recipe` shells duplicating the real `*Config` classes (`LoRARecipe`,
  `DoRARecipe`, `AdapterRecipe`, `VPTShallowRecipe`, `VPTDeepRecipe`, `LinearProbeRecipe`, `LinearProbeConfig`,
  `FineTuneRecipe`, `HeadSpec`, `SAMMetadata`), the `equimo.finetune.integrations` package, the
  `equimo.finetune.tabular` package and other one-line aliases (`partition_for_training`, `locked_tower`,
  `linear_probe`, `attention_pool_probe`, `adapter_transformer_strong`, `merge_and_save`), the unused
  `MergeMethod`/`MergePlan`/`KnOTSMerging` and `PEFTModuleMixin` protocols, and `CompactLeafMap`,
  `TokenClassificationHead`, `TokenIndexPool`, `is_layer_norm`. Method fidelity notes moved to
  `docs/finetuning/method_defaults.md`.
- Constructor parameters that were accepted but silently ignored: `C3(n)`, `FasterNetBlock(kernel_size, padding)`,
  `DoubleConvBlock(norm_max_group)`, `LinearAngularAttention(qk_norm)`, `RFAttentionBlock(residual_mbconv)`,
  `ConvAttention(norm_kwargs)`, `Vssd(d_state, d_conv)`, and `interpolate_antialias` on `FasterViT`/`PartialFormer`.
- `equimo.catalog`'s runtime descriptor-validation framework and `create_model` remain; the authoring contract is now
  enforced by tests.

### Changed

- **Breaking:** `save_delta` and `load_delta` accept a single, documented call order:
  `save_delta(model, path, *, base_model=None, spec=None, ...)` and `load_delta(base_model, path_or_bundle)`. The
  on-disk bundle format is unchanged.
- `replace_head` always validates the replacement head; the `validate_shape` and `preserve_old_head_metadata` flags are
  removed.
- Internal consolidation with no behavioral or checkpoint impact: shared registry factories, model-variant factory,
  drop-path and layer-scale helpers, PEFT micro-helpers and wrapper walkers, entry-based delta codec drivers,
  feature-forward mixins, and shared ViT/Parcae embedding builders. Saved-checkpoint compatibility is guarded by a new
  structure-signature test (`tests/test_checkpoint_signature_stability.py`).
- Core attention accepts leading batch axes and optional Q/K transforms. Nonzero masks identify allowed pairs, and fully
  masked query rows now contribute zero attention probability mass.

### Fixed

- Corrected ViT-5 and direct vision RoPE feature pairing, T0 XPos low-precision dtypes, rectangular MLLA RoPE grids, and
  TabPFN custom `rope_base` isolation from Equinox's theta-blind global factor cache.
- Deterministic built-in model and layer paths no longer stage dead JAX PRNG operations when `inference=True`, enabling
  direct export through converters that do not lower randomness primitives while preserving training key schedules.
  VisionParcae's explicitly stochastic state initializers remain key-dependent; `state_init="zero"` provides its
  PRNG-free export path.

## [2.0.0] - 2026-07-15

### Added

- Public modality namespaces for vision, language, audio, and tabular models, with shared layers under `equimo.core`.
- The `equimo.finetune` subsystem, including trainability plans, PEFT methods, feature extraction, calibration, merging,
  and portable delta bundles.
- Versioned model-checkpoint metadata with model-structure and SHA-256 validation. Newly written model, delta, and
  calibration archives are staged atomically and read with explicit resource limits.
- An experimental, read-only model catalog in `equimo.catalog`.

### Changed

- Python support is 3.12 through 3.14. The declared JAX and Equinox minima now match the effective requirements of the
  runtime dependency graph.
- Model loading uses a constructed model plus `equimo.serialization.load_weights`. The built-in Hugging Face repository
  points to an immutable revision, and every uploaded archive is verified against its pinned Git LFS SHA-256 digest.
- Fine-tuning paths now escape dots, backslashes, and integer-looking string keys, keeping mapping keys distinct from
  sequence indices.
- Language pooling and positional/mask operations preserve low-precision model dtypes while accumulating sensitive
  reductions in float32.

### Fixed

- Corrected the state-space duality scan recurrence, chunk transitions, and output dtype.
- Corrected the DINO projection head by removing the activation after its final linear layer.
- Corrected convolutional patch-embedding output shapes for odd image sizes.
- Made `DropPath` and `DropPathAdd` accept scalar JAX probabilities and handle a probability of one deterministically.
- Preserved unknown token ID zero instead of treating every zero token as padding.
- Forwarded `key` and `inference` independently through feature extractors and heads.
- Preserved unmatched destination parameters during non-strict PyTorch conversion and handled CPU, conjugate/negative,
  bfloat16, and destination dtype conversion safely.
- Made AdaLoRA, LoRA-FA, FourierFT, and ordinary trainable leaves round-trip through fine-tuning bundles; merge,
  unmerge, and strip now cover the complete supported LoRA family.
- Rejected non-finite calibration statistics.

### Security and reliability

- Archive extraction no longer replaces a caller-owned sibling directory.
- Model, delta, and calibration readers reject duplicate, unexpected, non-regular, oversized, truncated, or
  checksum-mismatched members.
- Archive extraction locks work on both POSIX and Windows.

### Removed

- The v1 top-level `equimo.models`, `equimo.layers`, `equimo.io`, `equimo.implicit`, and `equimo.experimental` layouts.
- The v1 metadata-driven `load_model` constructor. Equimo v1 archives are not part of the v2 compatibility contract.

Existing model archives uploaded for the v2 alpha releases remain loadable and do not need to be regenerated. See the
[v2 migration guide](docs/migration-v2.md) and [stability policy](docs/stability.md).
