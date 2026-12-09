# Changelog

All notable changes to Meristax (formerly Equimo) are documented here. The library follows Semantic Versioning from
version 2.0.0 onward.

## [3.0.0] - 2026-12-08

### Added

- `meristax.from_pretrained(source, ...)` and `meristax.from_pretrained_with_state` build the registered architecture a
  checkpoint's `config.json` names and load its weights, from a published variant, any Hugging Face repository
  (`org/name`, with optional `subfolder=` and `revision=`) or a local directory. `import meristax` still imports neither
  JAX nor `huggingface_hub`.
- `meristax.serialization.push_to_hub` saves and uploads a checkpoint in one commit, replacing the checkpoint already in
  the target folder, and `meristax.finetune.push_bundle_to_hub` does the same for a fine-tuning bundle, refusing one
  whose tensor files changed after the save. Their model cards set `library_name: meristax` and show how to load the
  upload.
- `load_weights` and `from_pretrained` take `dtype=` (floating leaves only), `device=` (a device or sharding),
  `strict=False`, `ignore_mismatched_head=True` (keeps a resized head's initialization), `state=` (returns
  `(model, state)`), `ignore_state=`, `verify=` and `expected_model_config=`. Loading reads one tensor at a time into
  aligned host buffers, so a model traced with `eqx.filter_eval_shape` allocates only its loaded weights.
- `verify=` and the `MERISTAX_VERIFY` environment variable (`auto`, `fast`, `strict`) choose whether cached Hub files
  are hashed again on each load; `auto` hashes checkpoints up to 1 GiB and trusts the recorded size and modification
  time of larger ones.
- `meristax.finetune.save_delta(model_state=state)` stores the `eqx.nn.State` of a stateful model, such as BatchNorm
  statistics from `FineTunePlan.model_state`, in `state.safetensors`, and `load_delta(base, path, state=template)`
  returns `(model, state)` bound to the state of a fresh process.
- `meristax.core.paths` names model and state arrays the way checkpoints and bundles store them: `tensor_name`,
  `named_arrays`, `state_index_paths`, `state_arrays`, `bind_state` and `is_state_index`, besides the path helpers
  `meristax.finetune.paths` re-exports.
- `models/hub_publish.py`, the maintainer CLI that publishes converted checkpoints to `RhizomeResearch` and is the only
  writer of `meristax/_hub_manifest.json`, with repositories, licenses, citations and card notes listed as data in
  `models/huggingface/repositories.toml`. It reads its token only from `MERISTAX_PUBLISH_HF_TOKEN`, checks the account
  and its write access before any write, resumes interrupted runs, and renders every card offline with `--dry-run`.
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
- `VisionTransformer(reg_tokens_after_patches=...)` and the static `num_suffix_tokens` place register tokens after the
  patches, as ViT-5 does. `feature_metadata` lists such tokens under a new `suffix_tokens` key, carried by
  `FeatureLevelMetadata.suffix_tokens`. `MeanPatchPool` and `CLSPatchMeanPool` take `num_suffix_tokens` (default 0) to
  skip them, and `make_attention_pool_input_from_intermediates` takes `num_suffix_tokens` to drop them.
  `forward_features` returns them normalized as `x_norm_suffix_tokens` (empty for other layouts).
- `EoMT` exposes `num_prefix_tokens` (the backbone's), `num_suffix_tokens` (the backbone's registers after the patches),
  `num_leading_tokens` (its queries) and `has_cls_token`. `PMT` exposes `num_suffix_tokens` and `has_cls_token`, and
  `PromptedModel` exposes `has_cls_token`, `num_suffix_tokens` and `has_dist_token` (whether the base has a distillation
  token after its class token, as AST does), so feature extraction can locate the class, distillation, register and
  patch tokens. None of them is a PyTree leaf.
- `PMTFeatures.suffix_tokens` (static, default `()`) names the encoder tokens after the patches, and
  `PlainMaskDecoder(num_suffix_tokens=0)` decodes features whose registers follow the patches. Neither is a PyTree leaf.
- `VisionTransformer(pos_embed_init_std=0.02, cls_token_init_std=1e-6, reg_tokens_init_std=1e-6)` set the
  random-initialization standard deviations of the learned position table and of the class and register tokens;
  `pos_embed_init_std=None` uses `dim ** -0.5`. `pos_embed_prefix_init_std` (default `None`, the table's std) sets the
  std of the table's rows for prefix tokens.
- `meristax.core.layers.weight_init` provides reference initialization schemes for linear and patch-convolution layers:
  `"default"` (the Equinox draw, which is PyTorch's uniform), `"timm"` (timm `init_weights_vit_timm`), `"jax"` (the
  big_vision and TIPS Scenic Flax recipe), `"torch_mha"` (PyTorch defaults with `nn.MultiheadAttention`),
  `"trunc_normal"` (every linear, convolution and transposed-convolution weight from `trunc_normal_(std=0.02)` with zero
  biases, as timm and the official ConvNeXt, iFormer, AttNet and EfficientViT's `init_modules` do) and
  `"torchvision_mobilenet"` (kaiming-normal fan-out convolutions and `normal(0.01)` linears with zero biases). Select
  one with the new `weight_init` argument on `Attention`, `Mlp`, `SwiGlu`, `SwiGluFused`, `AttentionBlock`,
  `make_transformer_block_chunk`, `PatchEmbedding`, `TransformerEncoderStack`, `VisionTransformer`,
  `AudioSpectrogramTransformer`, `TextTransformerEncoder` and `CausalTextTransformer`; an unknown name raises
  `ValueError`. A `weight_init` entry in `AttentionBlock`'s `ffn_kwargs` gives the feed-forward layer its own scheme,
  and a layer subclass that takes `**kwargs` and forwards them to such a layer receives the scheme too. `init_linear`
  and `init_conv` redraw one layer (`init_conv` also takes `ConvTranspose` layers, which only `"trunc_normal"` redraws);
  `init_weights(tree, weight_init, *, key)` redraws every linear and convolution layer of a module, including those of
  user-supplied modules, as PyTorch's `self.apply(_init_weights)` does; and `xavier_uniform` is PyTorch's
  `xavier_uniform_` for one `(out, in)` array. A scheme redraws weights at construction only: leaf structure, shapes,
  dtypes and checkpoint signatures are unchanged.
- `PromptConfig.base_mode` (`"auto"` by default, `"inference"`, or `"caller"`) sets the mode in which a `PromptedModel`
  runs its wrapped base, and `PromptConfig.init` accepts `"vpt_xavier_uniform"` (VPT's `U(-v, v)` with
  `v = sqrt(6 / (in_channels * prod(patch_size) + dim))`) and `"auto"`.
- `DEQBlock(z0_init=...)` and `DEQ(fpi_z0_init=...)` (also accepted by `deq_convnext_t`) select the solver start state:
  `"zeros"` (default), `"ones"`, `"random"` (`N(0, 0.01^2)` noise) or `"mixed"` (the previous noisy training start). The
  noisy modes draw noise only in training, which already requires `key=`; under static inference every mode starts from
  zeros (or the given `z0`) and needs no key. It is a static field, so checkpoint leaves and signatures are unchanged.
- `PromptedModel.intermediate_features(..., indices=None, n_last_blocks=None, apply_norm=False)` returns the prompted
  transformer-layer outputs with prompts in place. With `apply_norm=True` it maps the base's final norm over them, as
  ViT's `intermediate_features` does. `AttentionPoolingProbe` and `make_attention_pool_probe` with `n_last_blocks`, and
  `FeatureSpec("intermediate_features", ...)`, now accept prompted backbones (`apply_prompts`) and read each layer at
  the prompted token layout. A ViT chunk with a positional embedding or downsampler between its layers raises
  `ValueError`.
- `AudioSpectrogramTransformer.embed_tokens(x, *, key=None, inference=None)` is the documented embedding stage: class,
  distillation and patch tokens plus the position table and its dropout. `features`, `intermediate_features` and prompt
  tuning all use it. It replaces the private `_prepare_tokens`, which prompt tuning used to call by name. Prompt tuning
  takes this stage only for an AST-like base (a callable `embed_tokens` with `patch_embed` and `cls_token`), so a token
  model whose `embed_tokens` is an embedding table, as in Hugging Face models, embeds through `token_embed`.
- `LinearHead` and `DenseFeatureAdapter` accept `weight_init="normal_0.01"`: DINOv2/v3 linear evaluation's
  `normal(0.01)` weights with a zero bias (facebookresearch/dinov2 @ 7764ea0 `dinov2/eval/linear.py:195-197`;
  facebookresearch/dinov3 @ 6876159 `dinov3/eval/linear.py:173-174`).
- `VisionTransformer.features(..., token_transform=None, token_transform_key=None)` documents the hook prompt tuning
  uses: `token_transform(tokens, rotary, layer_index, H, W, key, inference) -> (tokens, rotary)` runs before every
  transformer layer, with one key per layer split from `token_transform_key`. Prompted outputs are unchanged.
- `PMT` accepts dynamic-size ViT encoders without RoPE (learned position embedding only), as the reference does for its
  default timm DINOv2 encoder, and rotates the decoder's patch rows with its own theta-100 DINOv3 RoPE (tue-mps/pmt
  `image/models/pmt.py` lines 49-55 at 0e80372). The encoder must still be built with `dynamic_img_size=True` and have a
  square power-of-two patch of at least 8, so the shipped `dinov2_*` presets (patch 14, fixed size) do not qualify
  as-is; the reference resamples DINOv2 to patch 16. `PlainMaskDecoder(..., decoder_rope=True)` builds that RoPE as a
  `rope` field with no array leaves, so existing decoder checkpoints load unchanged.
- `SEModule(rd_channels=...)` sets the squeeze width directly, overriding `rd_ratio` and `rd_divisor`, as timm's
  `SEModule` does. `PWSEDownsampler(act_layer=...)` (default `"relu"`) sets the activation of its FFNs and of its
  `SEPatchMerging`.
- `Vssd(d_state=64)` sets the state size of its Mamba2 mixers; VSSD-Micro uses `d_state=48`.

### Changed

- **Breaking:** Renamed the package and library from `Equimo` (`equimo`) to `meristax` (Meristax, from *meristem*—a
  plant's reservoir of undifferentiated stem cells). `Equimo 2.8.2` is the final release under the old PyPI package and
  emits a `FutureWarning` on import. All top-level imports move from `equimo.*` to `meristax.*`, environment variables
  rename from `EQUIMO_*` to `MERISTAX_*`, fine-tuning bundles record `FineTuneBundle.meristax_version`, and parameter
  tag/registry keys use the `meristax.` prefix. Checkpoints, bundles and pretrained weights also change format and
  location (below). See `docs/migration-v3.md`.

- **Breaking:** Checkpoints are directories: `config.json` (format `meristax.checkpoint` version 1, with the registered
  `architecture`, `model_config`, `input_spec`, `provenance` and writing versions) beside `model.safetensors` (or 4 GiB
  `model-0000i-of-0000N.safetensors` shards with `model.safetensors.index.json`) and, for models with
  `eqx.nn.StateIndex` leaves, `state.safetensors`. Tensors are named by their PyTree path and state by the path of its
  `StateIndex`; Python scalars such as `Dropout.p` are configuration and are not stored. Saves are byte-identical for
  the same model.
  `save_model(path, model, model_config, *, state=None, variant=None, provenance=None, input_spec=None, max_shard_bytes=...)`
  writes at exactly `path` (no `.tar.lz4` suffix), refuses a directory that holds files other than checkpoint files,
  requires `state=` exactly for models with `StateIndex` leaves, and rejects models built with `eqx.filter_eval_shape`.
  Loading an earlier `.tar.lz4` archive raises `FileNotFoundError` saying it is no longer read.

- **Breaking:** Pretrained weights are published as Meristax checkpoints under the
  [`RhizomeResearch`](https://huggingface.co/RhizomeResearch) Hugging Face organization, one repository per variant,
  instead of `.tar.lz4` archives in `poiretclement/equimo`, and download into the Hugging Face cache instead of
  `~/.cache/meristax/`. Each release pins every repository's commit and every file's SHA-256 in
  `meristax/_hub_manifest.json`; downloads are hashed in full against those digests (or, for other repositories, the
  SHA-256 the Hub records) and refused without one. Each checkpoint's provenance records its upstream source and the
  Equimo archive it was converted from, and every conversion was checked for equal outputs.

- **Breaking:** `load_weights(model, source=None, *, path=None, subfolder=None, revision=None, state=None, ...)` takes a
  published variant, a Hub `org/name` repository or a local directory as `source`, instead of `identifier=` and a
  repository URL. It matches tensors to the template by name, so a missing, unexpected or reshaped leaf is named in the
  error; options are checked before anything is downloaded, and the model and state before any tensor is read.
  `expected_sha256` is a digest of `model.safetensors` or a mapping by file name, and `expected_model_config` mismatches
  name the differing top-level keys.
  `inspect_checkpoint(path, *, model=None, state=None, expected_model_config=None, limits=None)` reads a checkpoint
  directory, and `CheckpointInfo` reports `architecture`, `modality`, `variant`, `model_config`, `input_spec`,
  `provenance`, `has_state`, `model_signature`, `weight_files` and `total_weight_bytes` (the on-disk size of the weight
  and state files). `CheckpointLimits` bounds `max_file_bytes`, `max_shard_count`, `max_metadata_bytes` and tensor
  counts, ranks, dimensions and bytes, checked against file sizes and `safetensors` headers before any tensor is read.

- **Breaking:** Fine-tuning bundles are directories holding `adapter_config.json` (format `meristax.finetune.bundle`,
  with the SHA-256 of every tensor file) beside `adapter_model.safetensors` and, for stateful models,
  `state.safetensors`; calibration artifacts hold `calibration.json` and `calibration.safetensors`. Tensor files larger
  than `max_shard_bytes` (4 GiB; settable on `save_delta` and `save_finetune_bundle`) are split into numbered shards.
  Saving hashes each tensor file as it is written. Loading an `.eqft` archive raises `FineTuneBundleError` saying it is
  no longer read. A stored delta entry without a field raises `FineTuneBundleError` naming its place, for example
  `peft_config.entries.0 lacks the field 'alpha'`.

- **Breaking:** PMT checkpoints (`save_pmt_checkpoint`, `save_pmt_decoder`) are checkpoint directories written at
  exactly the path given. A BatchNorm PMT saved or loaded without `state=` fails with
  `BatchNorm PMT checkpoints hold the model state; pass state=.`, and the loaders name the configuration keys that
  differ (for example `kind`, `base_digest`, `class_ontology`) before reading any tensor instead of reporting a
  configuration or base identity mismatch.

- Storing a typed PRNG key (`jax.random.key`) in a checkpoint or bundle raises a `TypeError` naming its path and
  suggesting `jax.random.key_data`, and passing a `state=` that is not an `eqx.nn.State` to `save_model`, `load_weights`
  or the state helpers raises a `TypeError`.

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

- **Breaking:** `SentencePieceTokenizer` takes exactly one of `identifier=`, `url=` or `path=`. An `identifier` such as
  `sentencepiece_tips` downloads the file this release pins (`text/sentencepiece.model` in
  `RhizomeResearch/tips-vitb14-hr`) into the Hugging Face cache and checks the bytes it loads against the pinned
  SHA-256; `expected_sha256=` is rejected with it. A `url` file must match a new `expected_sha256` argument (also on
  `download`) or the server's SHA-256, is cached under `~/.cache/meristax/tokenizers/`, and is fetched with `httpx`,
  imported on first use, instead of `requests`. A tokenizer cached by an earlier version from another URL has no
  checksum record and needs `expected_sha256` or a new download. A cached tokenizer that does not match the given
  digest, or exceeds 64 MiB, is downloaded again when a digest is given; without one, an oversized cached file raises
  `ValueError` asking to delete it. Downloads and `path=` files are limited to 64 MiB, and the tokenizer loads exactly
  the bytes it verified.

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
  GroupNorms, and SHViT's `BasicBlock` to its `DoubleConvBlock` FFN and `SHSA` mixer, including the mixer's qkv and
  projection norms; before, those ignored it. `ConvAttention`, `DoubleConvBlock`, `MBConv`, `DSConv`, `RFAttention`,
  `RFAttentionBlock`, and `PWSEDownsampler` take `norm_max_group`, where several of them accepted it through `**kwargs`
  and dropped it, as `LowFormer`, `ReduceFormer`, and `SHViT` did. With the default 32 nothing changes. A model built
  with another value computes different outputs, and its 2.8.1 checkpoints still load without error, since group counts
  are not part of the checkpoint.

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

- **Breaking:** Without `base_model=`, `meristax.finetune.save_delta` requires `spec=` to be the `TrainableSpec` or
  `FineTunePlan` the model was trained with, selecting only leaves that the chosen `method`'s delta stores, and a
  wrapper built with `train_base=True` always requires `base_model=`. Otherwise it raises `ValueError`
  (`spec selects leaves the '<method>' delta does not store: ...`) before writing anything. Without a base model it
  cannot tell a trained head, norm or bias from an untouched one, and it used to write an adapters-only bundle that
  silently dropped them whenever `spec` was omitted, was a `TargetSpec` or method config, or was a peft-mode spec whose
  `target` reached past the adapters (`TrainableSpec(mode="peft")` trains the head by default), and to drop another
  method's adapters, such as trained prompts saved with the default `method="lora"`. The dropped leaves surfaced later
  as a misleading base-checkpoint mismatch in `load_delta` or, for PiSSA, as silently restored untrained values. Pass
  the pretrained model as `base_model=` (recommended), or declare an adapters-only run with
  `spec=TrainableSpec(mode="peft", method_name=..., train_head=False)`.

- **Breaking:** Named `cls`, `mean_patch` and `cls_patch_mean` pooling in `extract_features`, `FeatureExtractor`,
  `LinearProbe` and `make_linear_probe` follows the model's token layout, as `FeatureSpec` does. Register and
  distillation tokens are excluded for models that publish prefix metadata, now including `PMT`, which exposes its
  encoder's class and register token count as `num_prefix_tokens` (its structure and checkpoint signatures are
  unchanged). On `PromptedModel`, `prepend_to` and `exclude_prompt_tokens_from_pool` are honoured: with
  `before_all`/`input` the CLS token is the real class token, not the first prompt, and with
  `exclude_prompt_tokens_from_pool=False` the prompts and patches are averaged without the registers. ViT-like models
  without prefix tokens (for example FasterViT) no longer drop their first patch, and `cls` and `cls_patch_mean` on them
  raise `ValueError`. On prompted models without a prefix token, the first input token, which `after_cls` prompts
  follow, is kept as a patch token in both the named and the `FeatureSpec` patch reductions. Named `cls_patch_mean` on
  `VisionTransformer` and `AudioSpectrogramTransformer` reads the normalized CLS and patch tokens instead of the
  pre-norm ones, following the DINOv2 linear-evaluation convention. On their feature dicts, pooling modules (for example
  `MeanPatchPool(num_prefix_tokens=...)`) and the names without a normalized entry (`gem`, `mean_token`, `last_token`,
  `attention`), also through `pool_features`, now pool the final-norm token sequence (CLS, distillation, register, then
  patch tokens; for ViT-5, whose registers follow the patches, the model's own order, which `pool_features` reads from
  the dict's `x_norm_suffix_tokens`) instead of `x_prenorm`, so they match the named readouts; dicts without
  `x_norm_patchtokens` still fall back to `x_prenorm`. A pool module with a `num_suffix_tokens` attribute (default 0 on
  `MeanPatchPool` and `CLSPatchMeanPool`) must match the dict's register count in both `pool_features` and
  `extract_features`, or `ValueError` is raised. Linear heads trained on the previous readouts see different inputs.
  Raw-array `pool_features` keeps its one-prefix-token default.

- **Breaking:** `PromptedModel` reads out like the reference VPT (Jia et al. 2022): `__call__` applies the base's final
  norm and then the base's `global_pool` at the prompt layout. `"token"` reads the real class token, also under
  `prepend_to="before_all"`/`"input"` where it follows the prompts. `avg`/`max`/`avgmax`/`cls_patch_mean` reduce the
  patch tokens without the registers, and include the prompts only when `exclude_prompt_tokens_from_pool=False`. A new
  `PromptedModel.forward_features()` returns the final-norm prompted tokens, and a `global_pool` property exposes the
  readout. `extract_features`, `FeatureExtractor`, `LinearProbe` and `make_linear_probe` therefore pool prompted ViTs on
  normalized tokens instead of the pre-norm `features()` output, as for an unprompted ViT. On prompted models,
  `pool="auto"` gives the same readout as `__call__` (for example, the first input token for `SoftPromptConfig`), and
  `FeatureSpec(pooling="native")` now works. Heads trained on the previous prompted readouts see different inputs.

- **Breaking:** `apply_prompts` raises `ValueError` up front for bases without a prompted token path: hierarchical
  backbones such as FasterViT, MLLA, Vssd, PartialFormer and SHViT, and models without transformer `blocks`, including
  the Meristax `TextTransformerEncoder` and `CausalTextTransformer`. `SoftPromptConfig` applies to token models with
  `blocks` and a `token_embed`.

- **Breaking:** `pretrained=True` is accepted exactly for the variants this release publishes in
  `meristax/_hub_manifest.json`. Any other variant (plain `vit_*`, `vit5_*`, MobileNetV3, LowFormer, ReduceFormer,
  AttNet, DEQ, IFormer, and variants in user registries) fails with
  `Pretrained weights for '<variant>' are not published in this release of Meristax 3.0.0.`, followed by the family's
  published variants, before anything is built or downloaded, instead of attempting a download that fails with an HTTP
  error. Pretrained factories trace the model with `eqx.filter_eval_shape` instead of initializing it, so only the
  loaded weights are allocated; they always load the files this release pins and accept `dtype=`, `device=`, `verify=`,
  `revision=`, `limits=` and `ignore_mismatched_head=` (for example
  `convnext_tiny(pretrained=True, num_classes=10, ignore_mismatched_head=True)`); without `pretrained=True` these
  options raise `ValueError`.

- `meristax.catalog.PretrainedWeights` describes where a published checkpoint lives: `identifier`, `repo_id`,
  `subfolder` and `license` from the release manifest, built with `PretrainedWeights.from_manifest(identifier)`.
  `available` is a read-only property, and variants without published weights report all fields as `None`.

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

- **Breaking:** `vit5_*` order their tokens as upstream ViT-5 does (wangf3014/ViT-5 `models_vit5.py` at b7b0796): class
  token, patches, then the four registers, in `features`, `prepare_tokens`, `intermediate_features` and the rotary
  factors. Their `num_prefix_tokens` is 1 (the tokens before the patches, was 5) and `num_suffix_tokens` is 4, and
  `forward_features` reads the registers from the end of the sequence. Random-init token outputs are a permutation of
  the previous ones. `extract_features` pools their feature dicts in the model's order, so `pool="last_token"` returns
  the last register. A pool module built from `num_prefix_tokens` alone averages the registers of raw tokens as patches:
  pass `num_suffix_tokens=model.num_suffix_tokens` too. `pool_features` reads a ViT-5 feature dict in the model order
  from its `x_norm_suffix_tokens` for every pool, string pools included. `pool_features` and `extract_features` raise
  `ValueError` when a pool module's `num_suffix_tokens` (default 0) differs from the dict's, instead of averaging the
  registers as patches.

- **Breaking:** `vit5_*` default to `global_pool="token"`: the classifier and `pool="auto"` read the normalized class
  token, as the upstream head does, instead of the patch mean. With `global_pool=""`, a ViT whose registers follow the
  patches keeps every token, as timm's `global_pool_nlc` does.

- **Breaking:** `VisionTransformer(class_token=False)` rejects `global_pool="token"` and `"cls_patch_mean"` with
  `ValueError`, as timm does.

- These built-in core and vision layers default `key` to `None`: `Attention`, `AttentionBlock`, `Mlp`, `SwiGlu`,
  `SwiGluFused`, `Residual`, `BlockChunk.__call__` and `BlockChunk.intermediate_features`, `Mamba2Mixer`,
  `WindowedAttention`, `HATBlock`, `SHMA`, `SHMABlock`, `MMSA`, `SQA`, `LinearAngularAttention`, `RFAttention`,
  `RFAttentionBlock`, `PWSEDownsampler`, `HWDConv`, `PosCNN2D` and `DinoRoPE.get_factors`, and in
  `meristax.core.implicit` `DEQBlock.__call__`, `DEQCell.prepare` and `DEQCell.__call__`, the `prepare` and `__call__`
  methods of the injectors and stabilizers, the stack strategies' `__call__`, and the `BlockChunk` stages of `DEQ`.
  Deterministic `inference=True` calls no longer need a key. Outside inference, layers that split keys raise
  `ValueError` without one instead of `TypeError`, and `HWDConv` with active dropout raises Equinox's dropout
  `RuntimeError`. `Mamba2Mixer`, and `HWDConv` without dropout, draw no randomness and so run without a key. Parameter
  order is unchanged, so positional callers keep working.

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

- **Breaking:** Random initialization follows each family's reference. Pretrained weights, PyTree structure and
  checkpoint signatures are unchanged; models built from scratch start from a different point.

  - `VisionTransformer` defaults to `weight_init="timm"`: block linears and the head (when `num_classes > 0`) draw
    `normal(0.02)` weights with zero biases instead of `uniform(±1/sqrt(fan_in))`, as timm, DINOv2, DINOv3, EUPE,
    LingBot-Vision and ViT-5 do. This covers `vit_*`, `dinov2_*`, `dinov3_*`, `eupe_*`, `lingbot_*`, `vit5_*` and direct
    constructions such as the EoMT and PMT backbones. Patch convolutions keep the PyTorch default draw.
  - `VisionTransformer` and its presets draw learned tokens and position tables like each family's reference instead of
    from a unit-variance normal. The defaults follow timm and DINOv2: position table std 0.02, class and register tokens
    std 1e-6. DINOv3, LingBot-Vision and EUPE use std 0.02 for class and register tokens. SigLIP2 draws its position
    table with std 1/sqrt(width), as big_vision does. ViT-5 uses std 0.02 for all three. TIPS follows the Scenic code
    its checkpoints were trained with: position table std 1/sqrt(width), with a zero class row (Scenic adds positions to
    the patches only), class and register tokens zero, and a layer scale of 1.0 instead of 1e-5 (Scenic has none). The
    mask token stays zero.
  - The `siglip2_*` and `tips_*` presets use `weight_init="jax"`: xavier-uniform kernels with q, k and v drawn as
    separate projections, zero attention biases, `normal(1e-6)` MLP biases, a zero head and a `lecun_normal` patch
    convolution with a zero bias (big_vision `models/vit.py` at 7f662ce; TIPS `scenic/models/vit.py` at bf10a73).
  - `AudioSpectrogramTransformer` defaults to `weight_init="timm"` for its block linears; its head and patch convolution
    keep the PyTorch default, as the AST reference replaces both after the DeiT init. `cls_token`, `dist_token` and
    `pos_embed` draw with std 0.02 instead of 1, as the AST reference and its timm 0.4.5 DeiT backbone do.
  - `TextTransformerEncoder` uses the TIPS Scenic text init: `weight_init="jax"` blocks and token embeddings from
    `normal(dim ** -0.5)` instead of `normal(1)`.
  - `CausalTextTransformer` (`sam31_text`) defaults to `weight_init="torch_mha"`: xavier-uniform over the fused qkv
    weight with zero qkv and projection biases, as the SAM 3 text encoder's `nn.MultiheadAttention`.
  - `ConvNeXt` (V1/V2), `IFormer`, `AttNet`, `LowFormer` and `ReduceFormer` follow the reference
    `trunc_normal_(std=0.02)` recipe for every convolution and linear layer, with zero biases. LowFormer and
    ReduceFormer also zero the last norm weight of every residual MBConv/DSConv branch (EfficientViT's
    `zero_last_gamma`). The redraw covers every layer of the model, including a custom ConvNeXt `stem` and custom
    IFormer `modules`/`downsamplers`.
  - `FasterViT`, `Mlla` and `Vssd` draw every linear weight from `trunc_normal_(std=0.02)` with a zero bias, including
    those of custom `attn_layer`/`attentions_layers`/`ffn_layer`/`block` modules. Convolutions keep the PyTorch default,
    matching the official `_init_weights`.
  - `MobileNetv3` follows torchvision's MobileNetV3 init recipe: kaiming-normal fan-out convolutions, `normal(0.01)`
    weights for both classifier layers, zero biases.
  - `SHViT` follows the official init: a `normal(0.02)` head with a zero bias; no convolution biases outside the SE
    layers, as the official `Conv2d_BN`; and zero norm weights at the end of each block's depthwise convolution, `SHSA`
    projection and FFN, including the FFNs inside `PWSEDownsampler` (`Conv2d_BN(bn_weight_init=0)`). `SHSA` and
    `PWSEDownsampler` zero these norm weights at construction for every user.
  - Random-weight SAM 3.1 models (`Sam3`, `sam31_multiplex(pretrained=False)`) initialize as `facebookresearch/sam3` at
    `f1647e8` does. Trunk linears draw `trunc_normal_(std=0.02)` with zero biases. Geometry-encoder and
    segmentation-head attention draw q, k and v as one fused `xavier_uniform` matrix with zero biases and keep the
    default out-projection. Fusion-encoder and decoder attention also draw q, k and v as one fused `xavier_uniform`
    matrix with zero biases, and redraw the out-projection from `xavier_uniform`. Their feed-forward layers,
    `position_proj`, `relative_bias`, `presence_head` and the presence token draw from `xavier_uniform`, with default
    biases. Memory-attention projections and feed-forward layers each draw `xavier_uniform` with their own fans and keep
    default biases. The decoder's last box-head layer starts at zero. `memory_time_embed`, `no_object_memory`,
    `valid_embed`, `invalid_embed` and `no_memory_embed` draw `trunc_normal_(std=0.02)`. Transposed convolutions use
    PyTorch's default bound, whose fan-in counts output channels. As in the reference's cloned layers, the three neck
    pyramids, the geometry-encoder blocks and the memory-fuser blocks start identical, and the blocks of the fusion
    encoder, decoder and memory attention share their initial biases and norms.
  - TabPFN layers follow TabPFN v3's init (`tabpfn_v3.py` at tabpfn 10.3.0). Tabular attention draws q, k and v from
    `xavier_uniform` and zeroes the out-projection. The blocks' feed-forward zeroes `fc2`, so every block starts as the
    identity. `SoftmaxScaling` zeroes the output layer of `query_mlp`. `LabelEmbedding` rows are orthonormal, with
    unit-norm random rows added when there are more classes than dimensions (`TrainableOrthogonalEmbedding`).
  - `PlainMaskDecoder` attention draws its query and value biases from `uniform(±1/sqrt(dim))` instead of starting them
    at zero, as the reference's default `nn.Linear` q and v projections do (tue-mps/pmt `image/models/layers.py` lines
    169-172 at 0e80372). Its random q/k/v and output weights also come from a different key. EoMT and the rest of the
    PMT decoder already used the references' PyTorch defaults and are unchanged.

- **Breaking:** `PromptedModel` trains prompts against a frozen patch base in inference mode, because VPT's
  `PromptedTransformer.train()` keeps its embeddings and encoder in eval mode (KMnP/vpt `src/models/vit_prompt/vit.py`
  lines 89-100 at 4410440). With the default `base_mode="auto"`, a ViT or AST base without other PEFT wrappers no longer
  runs its dropout, drop-path, AST positional dropout or train-time RoPE coordinate augmentation (shift, jitter and
  rescale, such as DINOv3's `rescale_coords`) under `inference=False`. Prompt dropout and the head still follow the
  call. Text bases keep running in the call's mode, as in P-Tuning v2 and Lester et al.'s prompt tuning, and so do bases
  stacked with LoRA, adapters or other PEFT wrappers. VPT keeps a prompted encoder in eval mode whatever else trains
  (prompt+bias, cls+prompt), as it does for its partial-k baseline; its encoder trains in train mode only in end2end
  fine-tuning, which has no prompts (KMnP/vpt `src/models/vit_prompt/vit.py` lines 89-100 and `src/models/vit_models.py`
  lines 33-38 and 173-174 at 4410440). `prepare_finetune` switches a prompted model to `base_mode="caller"` only when
  its plan trains the whole base, Meristax's counterpart of end2end fine-tuning: every base leaf except the head, AST's
  `head_norm` and the patch embedding, which `full_ft_llrd` may freeze. `TrainableSpec(mode="full")` and `full_ft_llrd`
  qualify. Partial plans keep the base in inference: `"bias"`, `"norm"`, `"head_plus_norm"`, `"partial"`, `train_norm`,
  BitFit, the class token, and `mode="full"` with other freeze targets. Pass `"caller"` yourself for a partly trained
  base's dropout, which was the previous behavior, and `"inference"` for VPT's eval-mode encoder with any training.
  Prompt keys no longer depend on the base's mode, a frozen base needs no key, and prompted-ViT inference no longer
  splits a key.

- **Breaking:** `PromptConfig.init` defaults to `"auto"`. Bases with a patch embedding (ViT and AST, including a
  PEFT-wrapped patch projection) draw prompts with VPT's xavier-uniform init, using the patch projection's real input
  channels: 3 for RGB ViTs, as in VPT, and 1 for AST spectrograms. Other bases keep `normal` with `init_std=0.02`.
  `VPTShallowConfig`, `VPTDeepConfig` and `PTuningV2Config` inherit the new default; `SoftPromptConfig` keeps
  `from_embedding_if_available`. Prompt shapes and dtypes are unchanged, so saved prompts and bundles still load.

- **Breaking:** `meristax.core.implicit.DEQBlock` (and so `DEQ` / `deq_convnext_t`) starts the fixed-point solver from
  zeros (or the caller's `z0`) during training, as the reference DEQ implementations do (locuslab/deq at 1fb7059,
  `MDEQ-Vision/lib/models/mdeq_core.py` line 414 and `DEQ-Sequence/models/deq_transformer.py` line 338), instead of
  swapping the start state for `N(0, 0.1^2)` noise half the time. Inference outputs are unchanged.

- **Breaking:** `DEQ.readout` runs the stages after the fixed point, `dropout` and the head in the caller's `inference`
  mode and splits `key` like `DEQ.features`. So `readout(aux["z_star"], key=k, inference=False)` gives the logits of
  `DEQ(x, key=k, inference=False)`, as MDEQ runs its classification head in the model's train/eval mode (locuslab/deq
  `MDEQ-Vision/lib/models/mdeq.py` lines 137-157 at 1fb7059). It used to force `inference=True` on those stages, pass
  one key to all of them and skip `dropout`. A call without `key` now needs `inference=True`. It also applies the
  fixed-point stage's downsampler when the model uses `downsample_last=True`, which it used to skip.

- **Breaking:** `ConvNeXt` and `IFormer` apply `dropout` to the pooled, normalized features right before the head, as
  timm's ConvNeXt head does (pool, norm, dropout, linear; pytorch-image-models v1.0.26 `layers/classifier.py` lines
  211-216). They used to apply it to the feature map, so `features()` no longer applies dropout. Inference and
  `dropout=0.0` outputs are unchanged.

- **Breaking:** `make_linear_probe` and `vision.make_dense_probe` without `head=` now build
  `LinearHead(..., weight_init="normal_0.01")`: weights from `normal(0.01)` and a zero bias, as in DINOv2 and DINOv3
  linear evaluation and their linear segmentation heads (DINOv2's mmseg v0.27.0 `decode_head.py` lines 72-73; DINOv3
  6876159 `eval/segmentation/models/heads/linear_head.py` lines 32-33). Saved probes still load because leaf shapes are
  unchanged. `mxft.audio.linear_probe_ast` inherits this head; AST defines no linear probe. `LinearHead`'s own default
  stays timm's `normal(0.02)`.

- **Breaking:** `ReduceFormer` defaults to `residual=True`, so its stem blocks and the stride-1 convolutional-stage
  blocks that keep their width get identity shortcuts, as the official backbone wraps them in `ResidualBlock`s
  (NVIDIA/DL4AGX `Models/ReduceFormer/reduceformer/backbone.py` lines 221 and 240 at 9f7b2910). Outputs change; leaves
  do not, and no pretrained ReduceFormer weights are published. Pass `residual=False` for the previous network.

- **Breaking:** `MobileNetv3` is torchvision's MobileNetV3 (v0.20.1), with GroupNorm in place of BatchNorm.
  `layers_config` rows now list torchvision's columns
  `(in_channels, kernel_size, expanded_channels, out_channels, use_se, activation, stride)`. The presets copy
  torchvision's default tables, which were previously shifted by one row. Blocks skip the expansion when they do not
  expand, apply squeeze-and-excite after the depthwise activation with `_make_divisible(expanded // 4, 8)` channels, and
  pad stride-2 convolutions symmetrically without biases. A 1x1 hardswish convolution widens the last block six times.
  The classifier is `pre_logits` -> hardswish -> `Dropout(0.2)` -> `classifier`, with `last_channels` 1024 (small) or
  1280 (large). `pre_logits` (torchvision's `classifier[0]`) is kept when `num_classes` is 0 and, as timm's `conv_head`,
  is not tagged as head, so head-only training leaves it frozen. `dropout` defaults to 0.2. `features` returns the
  widened last convolution (576 or 960 channels), and `intermediate_features` also returns it. `mobilenetv3_small` and
  `mobilenetv3_large` have torchvision's 2,542,856 and 5,483,032 parameters. torchvision's `dilated` variant cannot be
  built, since rows have no dilation column. Checkpoints saved from earlier MobileNetV3 models no longer load.

- **Breaking:** `MBConv(se=True)` applies torchvision MobileNetV3's squeeze-and-excite (v0.20.1 `mobilenetv3.py` lines
  81-97) to the activated depthwise (or fused) output instead of before the activation, squeezing to
  `make_divisible(mid_channels // 4, 8)` channels instead of `mid_channels` rounded to a multiple of 4. Its `se_conv`
  leaf shapes and outputs change; no built-in model sets `se=True`.

- **Breaking:** `SHViT` matches the official architecture (ysj9909/SHViT at 6a729cc). Block FFNs are `2 * dim` wide
  instead of `dim ** 2`. `SHSA` normalizes its qkv projection. `SEPatchMerging` reduces with a depthwise convolution.
  The `PWSEDownsampler` FFNs apply ReLU between their convolutions. Convolutions outside the SE layers have no bias.
  Each downsampler now opens the next stage, so `intermediate_features` returns every stage at its own width and stride.
  Without classes, the head norm is dropped as in the official `Identity` head, so the model returns the raw pooled
  features. With classes, `norm` (the official head's BatchNorm1d) stays at the top-level path `norm` and is not tagged
  as head, so head-only training leaves it frozen. The official S1-S4 configurations (`model/build.py`), passed as
  constructor arguments, reach the official 6,330,808, 11,483,072, 14,245,273 and 16,588,484 parameters. `SHSA`,
  `SEPatchMerging` and `PWSEDownsampler` change the same way for direct users. Checkpoints saved from earlier SHViT
  models no longer load.

- **Breaking:** `Mamba2Mixer` is VSSD's non-causal SSD mixer, as in YuHengsss/VSSD at `c10de2f`. A depthwise `Conv2d`
  over the square token grid replaces the 1D convolution: `conv` goes from `eqx.nn.Conv` `(C, 1, 4)` to `eqx.nn.Conv2d`
  `(C, 1, 3, 3)`, and `d_conv` defaults to 3 and must be odd. `d_state` defaults to 64 instead of 128. Tokens enter one
  state shared by all heads, weighted by `+dt * exp(A_log)` (VSSD's `ssd_positve_dA`). With `n_groups > 1`, B and C form
  one `n_groups * d_state` wide shared state instead of one state per head group, and the groups no longer need to
  divide the heads. The normalized output is multiplied by `z` without SiLU; `RMSNormGated` keeps Mamba2's `SiLU(z)`
  gate. Sequences must form a square grid, and other lengths raise `ValueError`. Outputs and leaf shapes change.

- **Breaking:** `meristax.core.ops.non_causal_linear_attn` drops its `n_groups` parameter. Like VSSD, it treats B and C
  of any width as one state shared by every head.

- **Breaking:** `Vssd` matches the official VSSD. The attention stage has no qkv bias (`attn.qkv.bias` is removed), the
  default `act_layer` is exact GELU (`"exactgelu"`), `expand` reaches the mixers, and `drop_rate` also sets the MLP
  dropouts and the dropout on attention probabilities. The micro, tiny, small and base configurations listed in its
  docstring have the reference parameter counts (13,512,964 / 24,270,724 / 40,075,650 / 88,823,151).

- **Breaking:** `Mlla` matches the official MLLA (LeapLabTHU/MLLA at 66b6d29). `MllaBlock` gates its attention branch
  with a fixed SiLU, as MLLA does, and applies `act_layer` only in its MLP; `MllaBlock` and `Mlla` default `act_layer`
  to exact GELU (`"exactgelu"`) instead of SiLU, and `Mlla` passes `drop_rate` to the MLP dropouts, so outputs change.
  With the `PatchMerging` change below, the tiny, small and base configurations listed in its docstring have the
  reference parameter counts (24,392,200 / 43,015,048 / 95,983,960).

- **Breaking:** `Mlla` and `Vssd` raise `TypeError` on unknown keyword arguments instead of ignoring them.

- **Breaking:** `PatchMerging` (used by `Mlla`, `Vssd` and `PartialFormer`) ends with a 1x1 convolution followed by a
  norm and no activation, as in MLLA and VSSD. GroupNorm stands in for BatchNorm and adds `conv3.norm` leaves. Outputs
  and checkpoint signatures of `Mlla`, `Vssd` and `PartialFormer` change. Checkpoints of these models saved before this
  release no longer load, including MLLA checkpoints from before Equimo 2.8.

- **Breaking:** `FasterViT` and `HATBlock` follow the official implementation (NVlabs/FasterViT
  `fastervit/models/faster_vit.py` at 22154cc). Outputs and leaves change, and earlier `FasterViT` checkpoints do not
  load; no pretrained FasterViT weights are published:

  - `HATBlock.__call__(x, carrier_tokens, key, inference)` takes every window of one image (`x` is
    `[windows, window_size**2, dim]`; `carrier_tokens` is `[(ct_size * sr_ratio)**2, dim]` in window order). Each window
    attends with its own `ct_size**2` carrier tokens placed before its tokens, so the attention's front-padded position
    bias lands on the window tokens. The block returns the carrier tokens from after that joint attention, so they carry
    window information to the next block. Before, every window got all carrier tokens, appended after its tokens, and
    the block returned them from before the window attention. With `sr_ratio == 1` the carrier tokens skip the block and
    come back unchanged. `ct_window` returns the tokens grouped by window.
  - The last block of a stage with `do_propagation=True` adds the carrier tokens scaled by `hat_ls1` (the reference's
    `gamma1`), upsampled as PyTorch's nearest mode does (source index `floor(i * ct_size / window_size)`); `hat_ls3` is
    removed.
  - Each window draws dropout and drop-path from its own key, as timm's `DropPath` draws per row of the reference's
    windowed batch; before, all windows shared the block's key. A PEFT dropout wrapper on a HAT position-bias MLP
    (`pos_emb_funct.cpb_mlp`) now also draws once per window.
  - Stages downsample with the new `fastervit.Downsample` (`LayerNorm2d`, then a bias-free stride-2 3x3 convolution)
    instead of a norm-free `ConvNormDownsampler`. `BlockChunk` calls its downsampler as
    `downsampler(in_channels=..., key=...)`.
  - Convolution stages keep their convolution biases, and `FasterViT` and `HATBlock` default `act_layer` to
    `"exactgelu"` (the reference `nn.GELU`).
  - `PosEmbMLPSwinv2D` normalizes its relative coordinates by `pretrained_window_size - 1` (or `window_size - 1`), as
    Swin-V2 and FasterViT do, instead of dividing by the size and subtracting 1. `PosEmbMLPSwinv1D` with `rank=2` feeds
    its MLP each token's (row, column) instead of (column, row). Every `WindowedAttention` and HAT position bias
    changes. Checkpoints from before 2.8 that stored these coordinate tables (for example a standalone
    `WindowedAttention` or `HATBlock`, or a custom model using `PosEmbMLPSwinv1D` with `rank=2` or `PosEmbMLPSwinv2D`)
    now fail `load_weights` with `ValueError`, because the stored tables follow the old formulas.
  - The parameter count of each reference configuration `faster_vit_0_224` to `faster_vit_6_224` now equals the official
    implementation's. `norm_layer` (LayerNorm, GroupNorm) still stands in for the official BatchNorm.

- **Breaking:** `AttNet` follows the official implementation (price112/Attentive-Convolution `models/AttNet.py` at
  ffbc46d), so its outputs change and earlier AttNet checkpoints no longer load; no pretrained AttNet weights are
  published. The `attnet_*` presets have the official parameter counts:

  - `ATConvBlock` (also used by `atconvblock` stages in `DEQ`) sizes its GLU hidden layer as
    `int(2 * int(channels * exp_rate) / 3)` (lines 171-172) instead of rounding it to a multiple of 32, so
    `channel_mixer` leaf shapes change (for 64 channels at `exp_rate=4`, 170 hidden channels instead of 160).
  - The stem runs `act_layer` between its two strided convolutions, and `act_layer` defaults to exact GELU
    (`"exactgelu"`). The second stem convolution and its norm move from `blocks[0].downsample.downsampler.layers[2]` and
    `[3]` to `[3]` and `[4]`.

- **Breaking:** TabPFN's norms carried a trainable `bias` leaf, always zero, that TabPFN v3's weight-only `nn.RMSNorm`
  lacks (`tabpfn_v3.py` at tabpfn 10.3.0, lines 521-537). They are now `meristax.tabular.layers.TabularRMSNorm`, an
  `eqx.nn.RMSNorm` with a scale and no shift. It is registered as the tabular layer `"tabularrmsnorm"` and is the
  default `norm_layer` of `TabPFN`, every `tabpfn*` factory, and the tabular blocks and encoders, which resolve norm
  names from the tabular layer registry before the core norms. Each default classifier and regressor loses 74 leaves
  (the default classifier now has upstream's 53,153,144 parameters minus the 8 RoPE frequencies Meristax computes, the
  regressor 58,274,944 minus 8), and checkpoint signatures change. Outputs do not. The published TabPFN checkpoints were
  converted without the bias; checkpoints and fine-tuning bundles that store it no longer load, so load them with the
  version that saved them. Scale/shift adapters on TabPFN norms can no longer be merged with a nonzero shift, as with
  any bias-free layer: keep the wrapper unmerged, or adapt the norms with a scale only. Pass `norm_layer="rmsnorm"` to
  build the previous layout.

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

- A PartialFormer or FasterViT `BlockChunk` hands a downsampler with dropout its own key instead of the chunk's or one
  of its blocks', and `ReduceFormer.features` and `intermediates` give the stem block a key of its own instead of the
  stem conv's. Training outputs for a given key change where those layers draw randomness; inference outputs do not.

- `RFAttention` with several scales initialises each scale's aggregation conv from its own key instead of one shared
  key. Random initialisation changes for multi-scale modules only; single-scale ones and pretrained weights do not.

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

- Tokenizer `url=` downloads read the SHA-256 that Hugging Face sends as `X-Linked-Etag` on its redirect. Before, they
  read the CDN's `ETag`, a different hash, so a file with no pinned digest failed with a checksum mismatch.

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

- **Breaking:** Feature extraction on `EoMT` read a query token as the class token and averaged the queries and prefix
  tokens into the patch mean. `pool="cls"` and `"auto"` now return the backbone's class token, which follows the queries
  as in the reference (tue-mps/eomt `models/eomt.py`), `"mean_patch"` and `"cls_patch_mean"` average only the patches,
  and `FeatureSpec` class and patch selection follow the same layout.

- **Breaking:** For models without a class token (for example `VisionTransformer(class_token=False)` with registers, or
  a PMT or prompted model over one), `pool="cls"`, `"cls_patch_mean"`, `FeatureSpec` class-token selection and token
  readouts raise `ValueError` instead of returning the first register or patch. `pool="auto"` falls back to the patch
  mean, as timm's class-token-free ViTs do, also for a class-token-free ViT with `global_pool=""` (which returned its
  first patch), and `"mean_patch"` excludes the registers.

- `EoMT` and `PMT` support backbones whose registers follow the patches, such as `vit5_*`, instead of reading the
  registers as patches. Query attention masks cover only the patches, and prefix and suffix tokens stay visible to every
  query, as the references' prefix tokens are (tue-mps/eomt `models/eomt.py` at 7bd19dd, tue-mps/pmt
  `image/models/pmd.py` at 0e80372). Backbones without trailing registers give the same results as before.
  `encoder_array_digest`, and so `PMT.backbone_digest`, also hashes a nonzero `num_suffix_tokens`, so cached features of
  the same weights in the other token order are rejected; digests of encoders without trailing registers are unchanged.

- **Breaking:** `PlainMaskDecoder` applies rotary positions only to the patch rows, leaving queries and class and
  register tokens unrotated, as the reference decoder does (tue-mps/pmt `image/models/utils.py` lines 107-121 at
  0e80372). Encoders that rotate their registers, such as `vit5_*`, keep that rotation in the encoder only. `PMT` reuses
  the encoder's patch RoPE in the decoder only when it is DINOv3's (period strategy, theta 100, per-axis coordinates:
  DINOv3, EUPE, LingBot-Vision). For any other encoder it gives the decoder its own DINOv3 patch RoPE of theta 100, as
  the reference does (`image/models/pmt.py` lines 49-55 and 158-166, `layers.py` lines 102-155). In training its
  coordinates are rescaled by up to 2x, drawn once per example because the decoder is unbatched, where the reference
  draws once per batch. Decoder outputs change for those encoders. Their PMT checkpoints record the decoder RoPE
  (`decoder_rope`), so artifacts saved while the decoder reused such an encoder's RoPE no longer load. DINOv3, EUPE and
  LingBot-Vision results and records are unchanged. Rotary factors whose length disagrees with the feature tokens now
  raise `ValueError`.

- `VisionTransformer` applies `pos_drop` (`pos_drop_rate`) to the embedded tokens, prefix tokens included, right after
  the position embedding, as timm does (v1.0.26 `vision_transformer.py:1075`). Models without a global position
  embedding apply it too, like timm's Eva-based DINOv3 (`eva.py:894`). The layer was built but never applied. Default
  (`pos_drop_rate=0.0`) and inference outputs are unchanged.

- **Breaking:** `RFAttentionBlock` (ReduceFormer) runs its local MBConv on the output of the attention branch, as
  ReduceFormer does (NVIDIA/DL4AGX `reduceformer/backbone.py` lines 182-185 at 9f7b2910), instead of on the block input;
  with `residual=False` it returned the local branch alone and discarded the attention. Outputs change; leaves do not.

- **Breaking:** `PartialFormerBlock` follows Fig. 3 of the PartialFormer paper: its convolutional position encoding
  updates the residual stream, which goes through `norm1` (built but unused before) ahead of the token ranking and
  partial attention. `PartialFormerBlock` and `PartialFormer` default `act_layer` to exact GELU (`"exactgelu"`; they
  used SiLU and tanh GELU). Tokens are ranked by the channel mean of the normed tokens (Eq. 3), which is zero up to
  rounding while `norm1` keeps its identity init, so a freshly built model's output depends on the execution mode
  (eager, `jit`, `vmap`, dtype) until `norm1` is trained. Outputs change; leaves do not, and no PartialFormer weights
  are published.

- **Breaking:** TabPFN's RMSNorms used `eps=1e-5`. TabPFN v3 builds them without an eps, so PyTorch uses the float32
  machine epsilon, 1.19e-7 (`tabpfn_v3.py` at tabpfn 10.3.0, lines 1705-1710). `TabPFN`, every `tabpfn*` factory and the
  tabular block and encoder defaults now use that epsilon. Against upstream on the seed-42 reference fixtures, the
  default regressor's mean absolute error falls from 2.3e-4 to 1.5e-6, and the default classifier's four class logits
  match within 6e-7 (3.6e-4 with the old eps); its other 156 outputs, a constant floor that `TabPFNClassifier` discards
  (`classifier.py` lines 2302-2305), match exactly. Weights are unchanged.

- `SHViT` runs stages with `block_type="i"`, which every official preset uses for its first stage. They previously
  raised `TypeError` on every forward endpoint.

- bfloat16 attention logits accumulate in float32 instead of being rounded to bfloat16 before the float32 cast. This
  covers core `Attention` and `CrossAttention` (and every family built on them), `WindowedAttention` (FasterViT), `SHSA`
  (SHViT), `SHMA` (iFormer), `MMSA` and `SQA` (PartialFormer), the sparse branch of `LinearAngularAttention`
  (Castling-ViT), `ConvAttention` (LowFormer), tabular attention and `AttentionDecoder` (TabPFN), and the normaliser of
  `LinearAttention` (MLLA), plus SAM 3.1 tracker memory attention, the fine-tuning `AttentionPool`,
  `AttentionPoolingClassifierHead`, `PrefixAttention` and AdapterFusion scores. float32 and float64 outputs are
  unchanged; bfloat16 outputs move closer to float32.

- `AudioSpectrogramTransformer.intermediate_features` takes `apply_norm=False`, as `VisionTransformer` does.
  `apply_norm`, passed directly or through `FeatureSpec` endpoint options, was previously ignored.

- `save_delta(spec=plan)` uses the `FineTunePlan`'s own `trainable_mask`: leaves selected under the plan's custom tagger
  are stored, a plan's trained head no longer raises "not selected by spec" when `base_model` is given, an adapters-only
  plan saves without `base_model`, and a plan prepared for a different model raises a clear `ValueError`. The bundle
  records `plan.report.to_dict()` as `metadata["spec"]` instead of an unusable dump of the plan's trees, and
  `plan.labels` as its trainable labels.

- `PromptedModel` over `AudioSpectrogramTransformer` runs and reads out as AST does; before, the patch embedding
  crashed. Prompts are inserted after AST's own embedding. For `global_pool="token"`, `__call__` averages the normalized
  CLS and distillation tokens; otherwise it applies AST's `global_pool`. It then applies `head_norm` and `head`, as the
  reference AST does (YuanGongND/ast `ast_models.py`). `extract_features(pool="auto")` and
  `FeatureSpec(pooling="native")` use the same readout.

- **Breaking:** VPT-deep prompts on AST are created and replaced before every transformer layer, as in VPT, instead of
  once per block chunk, so `apply_prompts(ast, VPTDeepConfig())` holds one prompt array per layer. A deep
  `PromptedModel` without `share_across_layers` raises `ValueError` at construction (including `load_delta`) when it
  does not hold one prompt per transformer layer, instead of silently reusing its last prompt for the remaining layers;
  a shallow or shared one must hold exactly one prompt.

- `PromptedModel.__call__` mirrors the base readout: `"mean"` reads the patch mean, and a ViT with `global_pool=""`
  returns per-token logits for its non-prompt tokens instead of crashing. It applies the base head with the call's `key`
  and `inference`, as the base models do. A base readout the prompted token layout cannot apply raises `ValueError`.

- `AttentionPoolingProbe` and `make_attention_pool_probe` without `n_last_blocks` accept a `PromptedModel` backbone,
  zero prompts included. They read the class and patch tokens of the normalized prompted sequence at its token layout,
  and add the prompts to the patches only with `exclude_prompt_tokens_from_pool=False`.

- **Breaking:** The fine-tuning heads (`LinearHead`, `MLPHead`, `AttentionPoolingClassifierHead` including its
  `query_token`, `DenseFeatureAdapter`) and TabPFN's `InducedAttentionBlock.inducing_vectors` and
  `ColumnAggregator.cls_tokens` truncated `trunc_normal_(std=0.02)` at two standard deviations, which gave std about
  0.0176. They now use the references' absolute bounds, which never bind, and draw with std 0.02. The heads follow
  timm's `init_weights_vit_timm`; TabPFN follows `tabpfn_v3.py` (tabpfn 10.3.0).

- The TIPS checkpoints and tokenizer are published under Apache 2.0, the license Google's `google/tipsv1-*` model cards
  declare, instead of CC BY 4.0, which the TIPS README states for non-software materials;
  `LICENSES/pretrained/tips-Apache-2.0.txt` replaces `tips-CC-BY-4.0.txt`.

### Removed

- **Breaking:** Removed the `.tar.lz4` checkpoint and `.eqft` bundle readers, including the `equimo.model.checkpoint`
  and schema-less Equimo 2.0-alpha archive readers and the older-layout readers for pre-2.8 computed tables and TabPFN's
  zero norm bias; `save_model(torch_hub_cfg=..., timm_cfg=..., compression=...)`,
  `load_weights(identifier=..., repository=...)`, `inspect_checkpoint(allow_legacy=..., expected_weights_sha256=...)`,
  `meristax.serialization.download`, `DEFAULT_REPOSITORY_URL` and `DEFAULT_REPOSITORY_REVISION`; and the
  `CheckpointLimits` archive and NPY-header fields `max_archive_bytes`, `max_expanded_bytes`, `max_member_count`,
  `max_member_bytes` and `max_tensor_header_bytes`. The published weights were converted to the new format.
- **Breaking:** Removed `meristax.core.factory.build_model_variant(pretrained_variants=...)`; the manifest of published
  checkpoints is the only allow-list. Removed `SentencePieceTokenizer(repository=...)` and
  `meristax.language.tokenizers.DEFAULT_TOKENIZER_REPOSITORY`.
- **Breaking:** The runtime dependencies `lz4` and `requests` are replaced by `huggingface-hub>=1.8.0` and
  `httpx>=0.28.1`; Meristax reads and writes `safetensors` files itself.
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
