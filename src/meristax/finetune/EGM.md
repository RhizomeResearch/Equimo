# meristax.finetune

## Overview

Equinox-native fine-tuning scaffolding for Meristax models. The package turns a model into a `FineTunePlan`: a
trainable/frozen partition with optimizer-group labels, layer-wise learning-rate decay metadata, stable parameter
identities, and a fingerprinted report. Around that core it provides semantic parameter tagging and `TargetSpec`
selection, feature extraction and probes, task heads and pooling, model surgery, recipe presets, regularization losses,
calibration statistics, model merging, and a safe on-disk format for PEFT deltas and calibration artifacts. PEFT
wrappers live in `peft`; modality presets live in `audio`, `language`, and `vision`. The package does not ship an
optimizer or training loop: plans expose labels and masks for the caller's optimizer.

## Interface

### Planning, selection, and inspection

- Config and schema types: `TargetSpec`, `TrainableSpec` (modes `frozen`, `head`, `head_plus_norm`, `norm`, `bias`,
  `scale_shift`, `partial`, `surgical`, `full`, `peft`), `StatePolicy`, `WeightLayout`, `ProjectionSegment`,
  `ParamIdentity`, `FeatureSpec`, `CalibrationArtifact`, `AuxLossSpec`, `ModelLineage`, `LLRDConfig` (presets `uniform`,
  `vit_base`, `vit_large_or_huge`, `audio_transformer`), `ParamInfo`, `GroupSpec`, `ParameterReport`, `TrainableReport`
  (`to_dict()` returns its JSON-compatible form), `FineTunePlan` (`combine()`), `FineTuneBundle`, `FineTuneBundleError`
  [config.py:TargetSpec] [config.py:TrainableSpec] [config.py:FeatureSpec] [config.py:LLRDConfig]
  [config.py:TrainableReport] [config.py:FineTunePlan] [config.py:FineTuneBundle]
- Typing aliases `Path` (from `meristax.core.tags`), `PyTree`, `FilterSpec`, `LeafPredicate` [../core/tags.py:Path]
  [\_typing.py:PyTree], the `Literal` aliases `TrainableMode`, `DepthAxis`, and `TargetKind` [config.py:TrainableMode]
  [config.py:DepthAxis] [config.py:TargetKind], `CalibrationCollectorKind` and `CovarianceNormalization`
  [calibration.py:CalibrationCollectorKind] [calibration.py:CovarianceNormalization], the callable aliases `LeafFilter`
  [paths.py:LeafFilter] and `SelectorPredicate` [selectors.py:SelectorPredicate], and the `Literal` aliases
  `IdentityStability` (`ModelLineage.identity_stability`), `UnfreezePolicy`
  (`ContinuedSSLAdaptationConfig.unfreeze_policy`), and `ActivationName` (the `activation` of `MLPHead`,
  `ProjectionHead`, `ContrastiveProjectionHead`, and `DenseFeatureAdapter`), which are in no `__all__`
  [config.py:IdentityStability] [continued_ssl.py:UnfreezePolicy] [\_typing.py:ActivationName]
- Paths: `key_path_to_path`, `path_to_str`, `str_to_path`, `is_path_prefix`, `iter_param_leaves`, `iter_param_paths`,
  `extract_param_paths`, `make_path_tree`, `make_param_info_tree` [paths.py:path_to_str] [paths.py:str_to_path]
  (re-exported from `meristax.core.paths`)
- Tags: `CANONICAL_TAGS`, `Tagger`, `canonical_tags_for_path`, `infer_depth`, `infer_depth_from_tags`, and
  `resolve_tagger` (re-exported from `meristax.core.tags`), `make_tag_tree`, `iter_param_infos`, `make_param_info`,
  `infer_role`, `merge_taggers` [../core/tags.py:canonical_tags_for_path] [../core/tags.py:infer_depth_from_tags]
  [../core/tags.py:resolve_tagger] [tags.py:make_param_info]
- Selection: `resolve_target(model, target, *, allow_empty=False, tagger=None)`, `resolve_target_paths`, `is_linear`
  [selectors.py:resolve_target]
- Masks and labels: `make_trainable_filter`, `resolve_trainable_paths`, `make_param_labels`,
  `make_labeled_param_info_tree` [masks.py:make_trainable_filter] [masks.py:resolve_trainable_paths]
  [labels.py:make_param_labels] [labels.py:make_labeled_param_info_tree]
- Surgery: `prepare_finetune(model, *, trainable, labels=None, model_state=None, ...) -> FineTunePlan`, `replace_head`,
  `transfer_head`, `set_stochastic_depth_rate`, `disable_stochastic_depth`, `set_dropout_rate`, `disable_dropout`,
  `extract_subtree` [surgery.py:prepare_finetune] [surgery.py:replace_head]
- Inspection: `inspect_trainables`, `inspect_plan`, `make_trainable_report`,
  `validate_plan(plan, *, expected_fingerprint=None)` [inspection.py:make_trainable_report]
  [inspection.py:validate_plan]

### Features, heads, pooling, and recipes

- Feature extraction: `extract_features(model, *args, pool="auto", feature_spec=None, key=None, inference=True, ...)`,
  `FeatureLevelMetadata`, `FeatureResult`, `FeatureExtractor`, `LinearProbe`, `AttentionPoolingProbe`,
  `make_linear_probe`, `make_attention_pool_probe`, `make_attention_pool_input_from_forward_features`,
  `make_attention_pool_input_from_intermediates` [feature_extraction.py:extract_features]
  [feature_extraction.py:make_linear_probe] [feature_extraction.py:AttentionPoolingProbe]. `FeatureLevelMetadata` and
  `FeatureResult` are re-exported by the package but are not in `feature_extraction.__all__`
  [feature_extraction.py:\_\_all\_\_]
- Heads: `IdentityHead`, `LinearHead`, `LayerNormReadoutHead`, `MultiLabelHead`, `MLPHead`,
  `AttentionPoolingClassifierHead`, `ProjectionHead`, `ContrastiveProjectionHead`, `CTCHead`, `DenseFeatureAdapter`
  [heads.py:LinearHead] [heads.py:AttentionPoolingClassifierHead]. Every head but `IdentityHead` is called as
  `head(x, ..., *, key=None, inference=True)`; `LinearHead`, `MultiLabelHead`, and `CTCHead` take these keywords too,
  for the layers they wrap [heads.py:LinearHead.\_\_call\_\_] [heads.py:MultiLabelHead.\_\_call\_\_]
  [heads.py:CTCHead.\_\_call\_\_]. Heads initialized with `weight_init="trunc_normal_0.02"`, and
  `AttentionPoolingClassifierHead.query_token`, draw `normal(0, 0.02)` with zero biases, following timm's
  `init_weights_vit_timm` (whose absolute truncation bounds never bind). The heads' `weight_init` takes
  `"trunc_normal_0.02"`, `"normal_0.01"` (DINOv2/v3 linear evaluation: facebookresearch/dinov2 @ 7764ea0
  dinov2/eval/linear.py:195-197, dinov3 @ 6876159 dinov3/eval/linear.py:173-174) or `"zeros"`, not the
  `meristax.core.layers.weight_init` scheme names. `make_linear_probe` and `vision.make_dense_probe` without `head=`
  build `LinearHead(..., weight_init="normal_0.01")`, as DINOv2/v3 linear evaluation and linear segmentation heads do
  [feature_extraction.py:\_linear_probe_head] [heads.py:\_scaled_normal] [heads.py:\_init_linear]
  [feature_extraction.py:make_linear_probe]
- Pooling: `PoolName`, `CLSPool`, `MeanTokenPool`, `MeanPatchPool`, `CLSPatchMeanPool`, `MeanFramePool`,
  `AttentionPool`, `GeMPool`, `LastTokenPool`, `GlobalAveragePool`, `IdentityPool`, `pool_features`
  [pooling.py:pool_features] [pooling.py:AttentionPool]. `MeanPatchPool` and `CLSPatchMeanPool` take static
  `num_prefix_tokens`, `num_prompt_tokens` and `num_suffix_tokens` (tokens after the patches, ViT-5 registers)
  [pooling.py:MeanPatchPool]
- Recipes: `HeadPlusNormConfig` (`trainable_spec()`), `PartialUnfreezeConfig`, `StagePolicy`, `FineTuneStage`,
  `LPFTRecipe` (`prepare_stage1` and `prepare_stage2` return a `FineTuneStage`, `stage1_plan` and `stage2_plan` a
  `FineTunePlan`; the stage-2 methods raise `ValueError` when `preserve_trained_head=False`), `lpft`,
  `prepare_lpft_stage1_model`, `prepare_lpft_stage2_model`, `head_plus_norm`, `full_ft_llrd`,
  `partial_ft_last_k_blocks`, `partial_unfreeze`, `adapter_transformer`, `adaptformer_transformer`, `lora_transformer`,
  `lora_transformer_all_linear`, `vpt_deep`, `task_adapter_bank` [recipes.py:LPFTRecipe] [recipes.py:full_ft_llrd]
  [recipes.py:task_adapter_bank]
- Continued self-supervised adaptation: `ContinuedSSLAdaptationConfig`, `SupervisedAfterSSLConfig`, `ContinuedSSLPlan`
  (`combine()` delegates to the wrapped `FineTunePlan`), `continued_ssl_trainable_spec`,
  `supervised_after_ssl_trainable_spec`, `continued_ssl_adaptation`, `supervised_after_ssl`
  [continued_ssl.py:ContinuedSSLPlan] [continued_ssl.py:continued_ssl_adaptation]
  [continued_ssl.py:supervised_after_ssl]

### Losses, calibration, merging, and serialization

- Regularization: `L2SPConfig`, `FeatureDistillationConfig` (`dense()` preset), `DELTAAttentionConfig`, `EWCConfig`,
  `MixoutConfig`, `l2_sp_loss`, `adapter_norm_loss`, `adalora_orthogonality_loss`,
  `adalora_orthogonality_aux_loss_spec`, `delta_attention_aux_loss_spec`, `task_vector_norm_loss`,
  `delta_attention_loss`, `ewc_loss`, `feature_distillation_loss`, `select_feature_taps`,
  `feature_distillation_loss_from_taps`, `mixout_leaf`, `mixout_tree` [regularization.py:l2_sp_loss]
  [regularization.py:mixout_tree]
- Calibration: `CalibrationCollectorState`, `initialize_calibration_collector`, `update_calibration_collector`,
  `combine_calibration_collectors`, `finalize_calibration_collector`, `validate_calibration_artifacts`,
  `input_covariance_from_artifact` [calibration.py:initialize_calibration_collector]
  [calibration.py:finalize_calibration_collector]
- Merging: `WiSEFTConfig`, `UniformSoupConfig`, `GreedySoupConfig`, `TaskVectorConfig`, `TaskVector`, `TIESConfig`,
  `DARETransform`, `BreadcrumbsConfig`, `FisherMergeConfig`, `RegMeanConfig`, `KnOTSConfig`, `interpolate_models`,
  `uniform_soup`, `greedy_soup`, `task_vector`, `apply_task_vector`, `ties_merge`, `dare_task_vector`,
  `breadcrumbs_task_vector`, `fisher_merge`, `regmean_merge`, `knots_task_vector`, `task_vector_bundle`
  [merging.py:task_vector] [merging.py:ties_merge] [merging.py:regmean_merge]. `task_vector_bundle` builds an in-memory
  `FineTuneBundle` whose `delta_tree` is the vector's delta. A delta with a module layout, as every vector taken from an
  Equinox model has, makes `save_finetune_bundle` raise `TypeError`. Delta loading raises `FineTuneBundleError` whatever
  the `method` when the vector records a logical-ID hash, because the bundle has no entries or target paths and fails
  the lineage check before any codec lookup, and otherwise for a `method` without a registered codec
  [merging.py:task_vector_bundle] [serialization.py:\_encode_value]
  [serialization.py:\_check_bundle_lineage_consistency] [serialization.py:\_codec_for_load]
- Serialization: `save_delta(model, path, *, base_model=None, spec=None, method="lora", ...)` (without `base_model`,
  `spec` must be a `TrainableSpec` or the `FineTunePlan` the model was trained with, every leaf it selects must be one
  that the chosen `method`'s `strip_to_base` removes, which are the leaves its bundle stores, and no wrapper may have
  `train_base=True`; a selected head, norm, or another method's adapter, such as prompts under `method="lora"`, raises
  `ValueError`). A `FineTunePlan` spec must be the plan prepared for this model: its `trainable_mask` must have the
  model's leaves, or `ValueError` is raised. It selects the mask's paths as resolved under the plan's tagger, records
  `plan.report.to_dict()` as `metadata["spec"]` and stores `plan.labels` as `trainable_labels`. A `TrainableSpec` is
  resolved with `tagger` [serialization.py:\_selected_trainable_paths]
  [serialization.py:\_require_base_for_unrepresented_trainables].
  `save_delta(..., model_state=None, ..., max_shard_bytes=4 GiB)` also stores an `eqx.nn.State` (or a mapping) given as
  `model_state`. `load_delta(base_model, path_or_bundle, *, state=None, limits=None)` returns the adapted model, or
  `(model, state)` with the stored state bound to it when `state=` is given (typed by overloads)
  [serialization.py:\_restore_model_state]. `save_finetune_bundle(path, bundle, *, max_shard_bytes)`,
  `load_finetune_bundle`, `save_calibration_artifacts`, `load_calibration_artifacts`, and
  `push_bundle_to_hub(repo_id, path_or_bundle, *, base_model=None, subfolder=None, private=None, token=None, commit_message=..., card_metadata=None, limits=None)`,
  which uploads a bundle in one commit through `meristax._hub.push_artifact_to_hub(kind="bundle", digests=)` after
  checking the SHA-256 each tensor file's document records, with a card linking `base_model`
  [serialization.py:save_delta] [serialization.py:load_delta] [serialization.py:load_finetune_bundle]
  [serialization.py:push_bundle_to_hub]. The private `_serialization_codecs.py` defines the `DeltaCodec` descriptor and
  the registry builder that `serialization.py` uses for its built-in codecs, and `supported_methods_text` formats the
  method names for the save error [\_serialization_codecs.py:DeltaCodec]
  [\_serialization_codecs.py:build_codec_registry] [\_serialization_codecs.py:supported_methods_text]. Public path
  parameters take `str | os.PathLike[str]`.
- Package surface: `__init__.py` eagerly re-exports the symbols above and the PEFT exports, except
  `make_trainable_report`, `resolve_trainable_paths`, `make_labeled_param_info_tree`, `key_path_to_path`,
  `is_path_prefix`, `Tagger`, `infer_role`, `make_param_info`, `merge_taggers`, `resolve_tagger`, `PoolName`,
  `TrainableMode`, `DepthAxis`, `TargetKind`, `LeafFilter`, `SelectorPredicate`, `CalibrationCollectorKind`,
  `CovarianceNormalization`, `IdentityStability`, `UnfreezePolicy`, and `ActivationName`, which are public only through
  their modules (`resolve_tagger` as `meristax.core.tags.resolve_tagger` or `meristax.finetune.tags.resolve_tagger`).
  `__all__` lists the `audio`, `language`, `recipes`, and `vision` submodules; `peft` is importable as
  `meristax.finetune.peft` but is not in `__all__` [\_\_init\_\_.py:\_\_all\_\_]

### Subpackages

- [peft](./peft/EGM.md): PEFT wrapper modules (LoRA family, DoRA, adapters, OFT/BOFT, IA3, VeRA, scale/shift, prefix and
  prompt tuning, BitFit) with apply/merge/strip and delta extract/load
- [audio](./audio/EGM.md): audio semantic tags and AST-style probe, head, adapter, and LoRA presets
- [language](./language/EGM.md): text semantic tags and LoRA, prefix, and projection-head presets
- [vision](./vision/EGM.md): dense patch probe, dense adapter and distillation presets, and EoMT/PMT fine-tuning plans

## Invariants

- Only inexact (floating) array leaves are parameters; trainable masks are `False` and labels `None` for every other
  leaf [masks.py:make_trainable_filter] [labels.py:make_labeled_param_info_tree]
- `prepare_finetune` switches a `PromptedModel` whose `config.base_mode` is `"auto"` to `"caller"` (a static config
  change, applied before partitioning) only when its plan trains the whole base: `"auto"` becomes `"caller"` only when
  the resolved trainable paths include every base leaf except leaves tagged `head`, `embedding.patch` (which
  `full_ft_llrd` may freeze; its patch projection runs no dropout), `buffer` or `peft.metadata`, and leaves under
  `base.head_norm` (AST's head norm, part of the reference `mlp_head`, applied after the base). Freeze targets elsewhere
  make the plan partial, so `TrainableSpec(mode="full")` and `full_ft_llrd` qualify while `bias`, `norm`,
  `head_plus_norm`, `partial`, `train_norm`, BitFit, the class token and `mode="full"` with other freeze targets keep
  the base in inference. VPT keeps every prompted encoder in eval mode (KMnP/vpt @ 4410440 vit_prompt/vit.py:89-100);
  only its end2end baseline, which has no prompts, trains the encoder in train mode (vit_models.py:33-38,173-174), so
  switching a fully trained prompted base is Meristax's counterpart of end2end. An explicit `base_mode` is kept
  [surgery.py:\_run_fully_trained_prompt_bases_in_call_mode]
- `prepare_finetune` uses the resolved trainable paths for the partition, optimizer labels and parameter report
  [surgery.py:prepare_finetune].
- Trainable paths are resolved from the mode, then `train_head`/`train_norm`/`train_bias`, then wrapper bases with
  `train_base=True` in `peft` mode, minus `freeze` targets and leaves tagged `peft.metadata` or `buffer` (fields
  declared with `meristax.core.parameters.buffer`, such as VeRA bases or a fixed AdaptFormer `scale`), in every mode. A
  `freeze` target that matches nothing raises `ValueError` unless it sets `allow_empty`, as the `embedding.patch` freeze
  that `full_ft_llrd` and `partial_ft_last_k_blocks` apply by default (`freeze_patch_embed=True`) does, so those recipes
  run on models without a patch embedding. An empty selection raises `ValueError` unless the mode is `frozen`;
  `TrainableSpec.expected_logical_ids` must match the selection exactly [masks.py:resolve_trainable_paths]
  [masks.py:\_base_trainable_paths] [masks.py:\_target_paths] [recipes.py:full_ft_llrd]
  [recipes.py:partial_ft_last_k_blocks]
- `TrainableSpec.method_name` matters only without a `target`. In `peft` mode it adds `method_name` and
  `peft.<method_name>` to the selected tags (`peft` and every PEFT method tag of the wrapper table in `peft/merge.py`)
  [peft/merge.py:\_MERGEABLE] [peft/merge.py:\_UNMERGEABLE]. In `surgical` mode it names the shift, default `output`:
  `input` selects the first block depth and `embedding.patch` leaves, `corruption` the `norm` and `block` leaves of the
  first depth, `feature` and `subpopulation` the middle depth (index `len(depths) // 2`), and `output` and `label_space`
  the last depth; any other value raises `ValueError` [masks.py:\_base_trainable_paths] [masks.py:\_surgical_paths]
- `partial` mode with `depth_range=None` selects the last block depth; an explicit `(start, stop)` is half-open, must
  name existing depths (`ValueError` otherwise), and is intersected with `target` when one is set. Without block depths,
  `partial` raises `ValueError` if a range is given and otherwise selects nothing, as `surgical` does without a `target`
  [masks.py:\_paths_in_depth_range] [masks.py:\_surgical_paths]
- `partial_ft_last_k_blocks` and `partial_unfreeze` train the selected block depths, the head when `train_head`, and,
  when `train_norm`, only the `norm` leaves that come after the last depth-bearing leaf in PyTree order (module field
  order, with dictionary keys sorted) and carry no `head` or `embedding`/`embedding.*` tag, such as a final `norm` or
  `ln_final`. They never train the norms of frozen blocks or norms before the first block (SAM 3 `ln_pre`). In a
  dictionary-keyed graph, a final norm whose key sorts before the block keys (`encoder.layer_norm` beside
  `encoder.layers.N`) is not added. In a model with several block stacks, only norms after the last stack count (in SAM
  3, the tracker mask-decoder norms). Both recipes build a `surgical` `TrainableSpec` whose `info_predicate` selects
  these leaves and leave its `train_norm` at `False`, unlike `TrainableSpec(train_norm=True)`, which adds every `norm`
  leaf [recipes.py:partial_ft_last_k_blocks] [recipes.py:partial_unfreeze] [recipes.py:\_block_selector]
  [recipes.py:\_trailing_norm_paths]
- `ParamInfo` records built from a model (`iter_param_infos`, `make_tag_tree`, selectors, masks, labels) combine path
  tags with the tags modules give a leaf (`meristax.core.parameters.module_tags`): `norm` for leaves of registered
  normalization layers, `block.layer_scale` and `ssm` from field declarations, and `buffer`. `make_param_info` adds
  module tags only through its `module_tags` argument [tags.py:\_model_param_info] [tags.py:make_param_info]. The masks
  built by `HeadPlusNormConfig.trainable_spec()`, `partial_ft_last_k_blocks`, `partial_unfreeze`,
  `continued_ssl_trainable_spec`, and `bitfit_trainable_spec` select through `TargetSpec.info_predicate`, so they read
  these records (module tags and depth included) under the tagger the spec is resolved with, and `head_plus_norm()` and
  `TrainableSpec(mode="head_plus_norm")` select the same `norm` leaves. `HeadPlusNormConfig.trainable_spec()` takes no
  tagger: the one given to `prepare_finetune` or `head_plus_norm`, plus the tags modules declare, decides which leaves
  are heads and norms. BitFit tells conv biases by the resolved `conv` tag alone, so under a custom tagger only that
  tagger's `conv` tag counts; the canonical tagger gives it to any path part containing `conv` in any case (`Conv_0`,
  `DepthwiseConv`) [recipes.py:HeadPlusNormConfig.trainable_spec] [recipes.py:partial_ft_last_k_blocks]
  [recipes.py:partial_unfreeze] [continued_ssl.py:continued_ssl_trainable_spec] [peft/bitfit.py:\_bitfit_predicate]
  [../core/tags.py:\_add_conv_stage_tags]. `continued_ssl_trainable_spec`, `continued_ssl_adaptation`,
  `supervised_after_ssl`, and `save_delta` take a `tagger` for the specs they resolve
  [continued_ssl.py:continued_ssl_adaptation] [serialization.py:save_delta]
- Every public `tagger` parameter defaults to `None`: the tagger the model declares with a `parameter_tags(path, leaf)`
  method, else `canonical_tags_for_path`. Only the object passed is read, so a `PromptedModel` or `PrefixTunedModel`
  root, or a tuple of models, uses the canonical tagger unless one is passed. `_model_param_info`, which builds every
  `ParamInfo`, resolves it, so selectors, masks, labels, recipes, PEFT targets, and surgery agree
  [tags.py:\_model_param_info] [../core/tags.py:resolve_tagger]
- `LLRDConfig.no_weight_decay_tags` defaults to `meristax.core.parameters.DEFAULT_NO_DECAY_TAGS`, the same policy as
  `meristax.core.parameters.weight_decay_mask` for the leaves a plan trains. `make_param_labels` without
  `trainable_paths` treats every floating leaf except buffers as trainable and gives buffers the label `None`
  [config.py:LLRDConfig] [labels.py:make_labeled_param_info_tree]
- `TargetSpec` resolution is the union of `tags_all`, `tags_any`, `include`, `predicate`, and `info_predicate` (all
  inexact leaves when none is set), filtered by depth bounds and `exclude`. `predicate` is also called on whole `eqx.nn`
  `Linear`, `LayerNorm`, `Embedding`, and `Conv` (any spatial rank) modules, and a matching module selects every leaf
  under it. `include` and `exclude` globs match the escaped path and the plain dot-joined path, so `*blocks.0.*` also
  matches a dictionary key `"blocks.0.attn"` [selectors.py:\_matches_pattern]. An empty result raises `ValueError`
  unless `allow_empty`; `expected_logical_ids` must match exactly [selectors.py:resolve_target]
  [selectors.py:\_resolve_predicate_paths] [selectors.py:\_check_expected_ids]
- `path_to_str` escapes `\` and `.` and prefixes integer-looking string parts with `\s`, so `str_to_path` round-trips
  paths unambiguously [paths.py:\_format_path_part] [paths.py:\_decode_path_part]
- Canonical tags (`attention.qkv`, `attention.proj`, `attention.q/k/v`, `mlp.fc1`, `mlp.fc2`, `mlp.hidden`, `head`,
  `block.N`, `bias` for `bias` and `*_bias` leaves, `weight`) are derived from path parts, and `vector` from the leaf:
  any array with at most one axis, so PEFT vectors (DoRA magnitudes, AdaLoRA singular values, VeRA and RandLoRA scales,
  IA3 vectors, FourierFT coefficients, scale/shift, adapter scales) get `*_no_decay` labels by default. Meristax ViT
  block depth uses execution order across chunks, including in the masks of `continued_ssl_trainable_spec`,
  `partial_ft_last_k_blocks`, and `partial_unfreeze`; `model_block_depth` maps a parameter path to the depth of the
  block containing it [../core/tags.py:canonical_tags_for_path] [tags.py:make_param_info]
  [\_blocks.py:vision_block_depths] [\_blocks.py:model_block_depth] [continued_ssl.py:continued_ssl_trainable_spec]
  [recipes.py:partial_ft_last_k_blocks] [recipes.py:partial_unfreeze]
- `ParamInfo.depth` is the model's block depth, else the path depth (`infer_depth`), else the index of the tagger's
  `block.N` tags, else of its `stage.N` tags (`infer_depth_from_tags`), so models whose paths carry no index (flat
  dotted layer names) get depths from their tagger; tags naming two indices raise `ValueError`. LLRD depth follows
  `LLRDConfig.depth_axis`: `block` uses the model's block depth or the path's innermost block index, `stage` the first
  stage index, and both fall back to the matching tag index only when the path has neither a block nor a stage index,
  because the canonical tagger writes `block.N` from a stage index for stage-only paths; `module` has no tag form
  [tags.py:make_param_info] [labels.py:\_llrd_depth]
- Labels are `<base>_decay` or `<base>_no_decay`, and leaves sharing a label must agree on multiplier and weight decay.
  PEFT leaves use the method as base (`lora_A`, `vera`, ...); unless every multiplier below is 1.0, the base also names
  the location, as other leaves are labeled (`lora_A_block_03`, `lora_B_head`), so each label keeps one rate. LLRD
  multipliers: head leaves use `head_lr_multiplier`; block leaves use
  `top_block_lr_multiplier * decay ** (max_depth - depth)`; embedding leaves use `embedding_lr_multiplier`, or
  `top_block_lr_multiplier * decay ** (max_depth + 1)` when it is `None`; other leaves use 1.0. `max_depth` is the
  deepest trainable block with `rebase_selected_depth=True` and the deepest block otherwise [labels.py:\_label_base]
  [labels.py:\_uniform_learning_rates] [labels.py:\_lr_multiplier] [labels.py:\_merge_group_spec]
- `GroupSpec.tags` is the intersection of the group's leaf tags and `tags_all` their union; `role` is the first leaf's
  role and `roles` every leaf's role [labels.py:\_merge_group_spec]
- `validate_plan` recomputes the report from `plan.combine()` and raises `ValueError` on any mismatch in fingerprint,
  partitions, labels, identities, mask, or group specs. Fingerprints are `sha256:` hashes of sorted compact JSON
  [inspection.py:validate_plan] [peft/\_compat.py:hash_json]
- `TrainableReport.adapter_params` counts trainable leaves tagged with a PEFT method: `lora`, `lora_fa`, `randlora`,
  `fourierft`, `adalora`, `orthogonal`, `dora`, `ia3`, `vera`, `scale_shift` (methods whose wrappers `merge_peft`
  folds), or `adapter`, `prompt`, `prefix`. `TrainableReport.mergeable` is true when a trainable leaf carries one of the
  first set, none carries one of the second, and `merge_peft` accepts the model's wrappers, flags, and bases whatever
  their values, checked by tracing it with `eqx.filter_eval_shape`. It is false for a wrapper built with
  `mergeable=False`, for scale/shift on a base that cannot fold it, and for scale/shift on a bias-free layer, whose
  shift folds only while it is zero (a traced shift cannot be known to be zero, so the fold raises `ValueError`, which
  counts as not mergeable). Both tag sets come from the wrapper table in `peft/merge.py`, which pairs each wrapper type
  with its method tag [inspection.py:\_is_adapter_leaf] [inspection.py:\_is_mergeable_plan] [peft/merge.py:\_MERGEABLE]
  [peft/merge.py:\_UNMERGEABLE]
- All config and spec dataclasses are frozen. `FeatureSpec.__post_init__` validates layout, token selection, pooling,
  mask field, layer aggregation, and endpoint options; `TrainableSpec` and `LLRDConfig` values are not validated at
  construction [config.py:FeatureSpec] [config.py:TrainableSpec] [config.py:LLRDConfig]
- Modules take unbatched inputs (use `jax.vmap`); `extract_features` accepts each layout at its declared rank or one
  less. Forward methods default to `inference=True`, and dropout with `inference` false or `None` requires a key
  [feature_extraction.py:\_compile_feature_spec] [heads.py:MLPHead] [heads.py:AttentionPoolingClassifierHead]
- Heads hand their key, mode, and distinct site numbers to the linears they wrap, so LoRA or DoRA dropout inside a head
  trains with a key and evaluates with `inference=True`. Each head exposes `_needs_key` (its own dropout above 0, or an
  inner layer that needs a key), so a model calling it through `meristax.core.layers._apply`, as `model.head` after
  `replace_head`, hands it the model's key and mode: a head with dropout then requires a key outside inference. Heads
  without dropout keep `_needs_key` false, and their programs are unchanged. `LayerNormReadoutHead` splits its key
  between norm and head only when the norm needs one [heads.py:MLPHead.\_needs_key]
  [heads.py:LayerNormReadoutHead.\_\_call\_\_] [peft/\_common.py:apply_last_axis]
- `LinearHead`, `MultiLabelHead`, `MLPHead`, `AttentionPoolingClassifierHead`, and `CTCHead` return raw logits, and
  `LayerNormReadoutHead` returns its wrapped head's output. `IdentityHead`, `ProjectionHead`, and `DenseFeatureAdapter`
  return features, and `ContrastiveProjectionHead` returns features that are L2-normalized by default
  [heads.py:LinearHead] [heads.py:LayerNormReadoutHead] [heads.py:IdentityHead] [heads.py:ProjectionHead]
  [heads.py:DenseFeatureAdapter] [heads.py:ContrastiveProjectionHead]
- Masked means and generalized means accumulate in at least float32 and return the feature dtype. A fully masked finite
  sequence gives zero with zero input gradient. Contrastive heads, feature distillation and L2-normalized readouts clamp
  the denominator with a defined derivative at zero [\_reductions.py:weighted_mean] [\_reductions.py:generalized_mean]
  [\_reductions.py:l2_normalize].
- Attention pooling softmaxes go through `meristax.core.ops.softmax` with `where=mask` and logits of at least float32.
  `AttentionPoolingClassifierHead` and `FeatureSpec(pooling="attention")` cast the probabilities back to the value
  dtype, and `AttentionPool` (float32 query) returns the pooled features in the feature dtype
  [heads.py:AttentionPoolingClassifierHead] [pooling.py:AttentionPool] [feature_extraction.py:\_attention_pool_explicit]
- The two mask conventions are opposite: the endpoint argument named by `FeatureSpec.mask_field` is a padding mask (True
  marks padding), while the `mask` argument of `pool_features` modules and heads marks valid tokens (True keeps the
  token) [feature_extraction.py:\_masked_mean] [feature_extraction.py:\_attention_pool_explicit]
  [pooling.py:MeanTokenPool] [pooling.py:AttentionPool] [pooling.py:LastTokenPool]
- `extract_features` with `FeatureSpec(pooling="attention")` raises `ValueError` without a key and draws a fresh random
  query from the key on every call [feature_extraction.py:\_pool_declared_features]
  [feature_extraction.py:\_attention_pool_explicit]
- Keys in feature extraction: attention pooling (a `FeatureSpec` query or `pool="attention"` weights) uses the caller's
  `key` unchanged in every mode, with `separate` levels splitting it per level whatever the mode, so pooled features do
  not depend on `inference`. The model or endpoint gets `site_key(key, 0)` and the `LinearProbe` head
  `site_key(key, 1)`, independent of the pooling key outside static inference (under it, `site_key` returns `key`
  unused) [feature_extraction.py:extract_features] [feature_extraction.py:\_extract_with_policy]
  [feature_extraction.py:LinearProbe] [../core/\_prng.py:site_key]
- With a `FeatureSpec`, `extract_features` raises `ValueError` for a pool module or a `pool` name that contradicts
  `FeatureSpec.pooling`. When `preprocessing_fingerprint` is set, it also raises unless the fingerprint equals
  `observed_preprocessing_fingerprint`, or `model.preprocessing_fingerprint` when none is passed
  [feature_extraction.py:\_validate_explicit_pool] [feature_extraction.py:\_check_preprocessing_fingerprint]
- Without a `FeatureSpec`, `extract_features` calls the first of `forward_features` (unless unpooled), `features`,
  `forward_features`, or the model itself. `pool="auto"` is inferred from the model: audio-like (`ast` or `audio` in the
  class name, a `dist_token` attribute, or `modality="audio"`) and ViT-like (`patch_embed` and `blocks`) models use
  their native `global_pool`. For array features, text models use `cls` with a `pooler` or `cls_token` and mean tokens
  otherwise, ConvNets (`stem` and `stages`, no `patch_embed`) global average, MAE-like models mean patches, features of
  at most one axis no pooling, and anything else `cls`. For array features of ViT-like or prefix-metadata models (for
  example `PMT`, which forwards its backbone's `num_prefix_tokens`), named `cls`, `mean_patch` and `cls_patch_mean`
  resolve to the model's token layout, the same one `FeatureSpec` uses: `num_leading_tokens` (EoMT queries), the CLS,
  distillation and register prefix from `prefix_token_count`, `num_suffix_tokens` trailing tokens (ViT-5 registers), and
  prompts placed by `prepend_to` (`after_cls` prompts follow the first token even without a prefix token), pooled only
  when `exclude_prompt_tokens_from_pool=False`. A model has a class token per `has_cls_token`, else its `cls_token`,
  else (for models declaring a layout) a nonzero prefix count; `_reads_cls_token` additionally reads token 0 of models
  that declare no layout, while `AttentionPoolingProbe(prepend_cls_token=True)` requires a declared class token. Without
  one, `cls`, `cls_patch_mean`, FeatureSpec CLS selection and token readouts raise `ValueError`. For array features of
  layout-declaring models, `pool="auto"` uses a declared `global_pool`, else the CLS, or the patch mean without one
  (timm's `global_pool='avg'`). `prefix_token_count` excludes leading tokens; only `_token_layout` adds
  `num_leading_tokens`. For array features of a prompted model (any model declaring `num_prompt_tokens`, zero included),
  `pool="auto"` resolves to the model's `global_pool` readout at that layout, the readout `PromptedModel.__call__` uses;
  `token` averages CLS and the distillation token, found after any `after_cls` prompts, when the base has one. A pooled
  feature is one vector, so for prompted models and for ViT-like models that declare prefix metadata, `pool="auto"`
  reads the CLS token, or the patch mean without one, when `global_pool` is `""` or a readout the token layout cannot
  apply, instead of the first token. Dict outputs keep the pool name, so ViT/AST read the normalized `x_norm_*` entries.
  Pool modules and names without such an entry pool the final-norm sequence rebuilt as CLS, distillation, register, then
  patch tokens, or in the model order when the dict holds `x_norm_suffix_tokens` (ViT-5: CLS, patches, then registers).
  A pool module's `num_suffix_tokens` (default 0) must match the dict's register count in `pool_features` and in
  `extract_features`, or `ValueError` is raised [pooling.py:\_model_order_tokens] [pooling.py:\_check_suffix_tokens].
  The sequence falls back to `x_prenorm` only without `x_norm_patchtokens`. For a model with `num_suffix_tokens`
  (ViT-5), `extract_features` raises `ValueError` unless the dict's `x_norm_suffix_tokens` count matches the model's,
  then pools the dict through `pool_features`, which reads that order from the dict
  [feature_extraction.py:extract_features] [pooling.py:\_check_suffix_tokens] [feature_extraction.py:\_resolve_pool]
  [feature_extraction.py:\_layout_aware_pool] [feature_extraction.py:\_token_layout]
  [feature_extraction.py:\_LayoutReadoutPool] [feature_extraction.py:\_has_cls_token]
  [feature_extraction.py:\_reads_cls_token] [feature_extraction.py:\_pooled_readout_type]
  [feature_extraction.py:\_has_dist_token] [pooling.py:\_model_order_tokens] [pooling.py:\_normalized_token_sequence]
- Without `n_last_blocks`, `AttentionPoolingProbe` reads `x_norm_patchtokens` (and `x_norm_cls_token` with
  `prepend_cls_token=True`) from `forward_features()`. For a prompted backbone (declares `num_prompt_tokens`, zero
  included) whose `forward_features()` returns an array (`PromptedModel`), it first splits that normalized sequence at
  the token layout: CLS at the layout's index, and patches without prefix, suffix or prompt tokens, with the prompts
  placed before the patches only when `exclude_prompt_tokens_from_pool=False`
  [feature_extraction.py:AttentionPoolingProbe] [feature_extraction.py:\_prompted_feature_dict]
  [feature_extraction.py:\_has_prompt_layout]. With `n_last_blocks` it calls `intermediate_features`. For a prompted
  backbone whose base has a `norm`, it passes `apply_norm=True` and splits each output with `_prompted_feature_dict` at
  the same layout before concatenating CLS and patch tokens across layers [feature_extraction.py:AttentionPoolingProbe]
- Surgery and recipes return new trees through `eqx.tree_at`; `prepare_finetune` splits with `eqx.partition` and
  `FineTunePlan.combine` rejoins with `eqx.combine` [surgery.py:prepare_finetune] [config.py:FineTunePlan]
- `extract_subtree` returns the `trainable` partition of a `peft`-mode plan with `train_head=False`: the leaves `target`
  selects, minus buffers and `peft.metadata` leaves, plus the bases of wrappers with `train_base=True`
  [surgery.py:extract_subtree] [masks.py:\_trainable_peft_base_paths]
- `set_dropout_rate` and `disable_dropout` change `eqx.nn.Dropout.p` and the static dropout rate of every fine-tuning
  module that has one, nested ones included, outside `exclude`: `LoRALinear` (with `LoRAMergedLinear` and PiSSA
  wrappers), `DoRALinear`, `BottleneckAdapter`, `AdapterFusion`, `PrefixAttention.prefix_dropout`,
  `PrefixTunedModel.config.prefix_dropout` (which a saved prefix bundle rebuilds its wrappers from),
  `PromptedModel.config.prompt_dropout`, `MLPHead`, `AttentionPoolingClassifierHead`, and `DenseFeatureAdapter`. A rate
  above 0 therefore turns on dropout in modules built without it, which then need a key in training
  [surgery.py:\_DROPOUT_RATES]. `set_dropout_rate`, `disable_dropout`, `set_stochastic_depth_rate`, and
  `disable_stochastic_depth` return the model unchanged, without resolving `exclude`, when it has no module of the types
  they change. `replace_head` and `transfer_head` compare only the input widths of the old and new heads, read from each
  head's first `eqx.nn.Linear` or `eqx.nn.Conv` layer, because a replacement head defines its own outputs;
  `replace_head` checks `sample_features` on axis 0 for a conv head and on the last axis otherwise. Output widths, read
  from the last such layer, are checked only against declared dimensions: `make_linear_probe` and
  `vision.make_dense_probe` compare a given head with their `in_features` and `out_features`
  [surgery.py:\_set_module_probability] [surgery.py:\_head_layer] [surgery.py:\_validate_head_replacement]
  [surgery.py:\_validate_declared_head_dimensions] [feature_extraction.py:\_linear_probe_head]
  [vision/dense.py:make_dense_probe]
- `adapter_transformer`, `adaptformer_transformer`, `lora_transformer`, `lora_transformer_all_linear`,
  `task_adapter_bank`, and `inspect_trainables` take a `tagger` like the other recipes; `vpt_deep` does not, as
  `apply_prompts` uses none. `lora_transformer_all_linear` wraps every `eqx.nn.Linear` except those holding a leaf the
  resolved tagger tags `head`, the same leaves `train_head` selects [recipes.py:lora_transformer]
  [recipes.py:lora_transformer_all_linear] [inspection.py:inspect_trainables]
- Merging touches only inexact leaves. `interpolate_models`, `uniform_soup`, and `task_vector` skip head leaves unless
  `include_head` (`True` by default for `uniform_soup`) or, for `interpolate_models` with a config, `head_policy` says
  otherwise; `fisher_merge` and `regmean_merge` have no such option and merge head leaves. `apply_task_vector` checks
  the architecture, checkpoint, and logical-ID hashes a vector records, and `ties_merge` and `knots_task_vector` compare
  them across vectors. `interpolate_models`, `uniform_soup`, `task_vector`, and `regmean_merge` compare architecture
  only when a config enables it, and `fisher_merge` never does. DARE requires exactly one PRNG source
  [merging.py:\_mergeable] [merging.py:\_soup_leaf] [merging.py:fisher_merge] [merging.py:regmean_merge]
  [merging.py:\_check_task_vector_base] [merging.py:\_check_vector_compatibility] [merging.py:dare_task_vector]
- Head leaves for merging are those on a `head` or `classifier` path part, or, when `interpolate_models`,
  `uniform_soup`, `task_vector`, or `apply_task_vector` receive a `tagger` or the (first) base model declares one, those
  it tags `head`. The architecture, checkpoint, and logical-ID hashes skip head leaves by the same rule, and also the
  RoPE and Swin settings they hash in place of computed values when that rule, asked about the module's path with
  `leaf=None`, gives it to the head, so a vector extracted with a tagger fails the hash check unless applied with it;
  without a tagger, hashes match earlier versions [merging.py:interpolate_models] [peft/\_compat.py:is_head_leaf]
  [peft/\_compat.py:hash_inexact_pytree] [peft/\_compat.py:\_head_value_modules]
- Accepted but currently unused: `WiSEFTConfig.mask`, `UniformSoupConfig.mask`, `TaskVectorConfig.mask`,
  `BreadcrumbsConfig.require_same_base_hash`, `FisherMergeConfig.require_statistics`,
  `RegMeanConfig.require_input_covariances`, `HeadPlusNormConfig.norm_types`, `HeadPlusNormConfig.bn_stats_policy`,
  `LPFTRecipe.external_ft_lr_scale_hint`, `L2SPConfig.anchor`, `L2SPConfig.library_variant`,
  `L2SPConfig.coefficient_hint`, `L2SPConfig.sweep_hint`, `FeatureDistillationConfig.coefficient_hint`,
  `DELTAAttentionConfig.attention`, `DELTAAttentionConfig.teacher`, `EWCConfig.coefficient_hint`, `EWCConfig.anchor`,
  `MixoutConfig.anchor`, and `MixoutConfig.target`. Every built-in codec sets `DeltaCodec.merge_for_save`, and nothing
  calls it [merging.py:WiSEFTConfig] [merging.py:UniformSoupConfig] [merging.py:TaskVectorConfig]
  [merging.py:BreadcrumbsConfig] [merging.py:FisherMergeConfig] [merging.py:RegMeanConfig]
  [recipes.py:HeadPlusNormConfig] [recipes.py:LPFTRecipe] [regularization.py:L2SPConfig]
  [regularization.py:FeatureDistillationConfig] [regularization.py:DELTAAttentionConfig] [regularization.py:EWCConfig]
  [regularization.py:MixoutConfig] [\_serialization_codecs.py:DeltaCodec]
- Calibration collectors keep int32 counts and accumulate means and centered sums in float32 (float64 only with
  `jax_enable_x64`), combine with Chan's update only when every provenance field matches, and refuse to finalize with
  zero samples [calibration.py:initialize_calibration_collector] [calibration.py:combine_calibration_collectors]
  [calibration.py:finalize_calibration_collector]
- Bundles are directories: `adapter_config.json` (format `meristax.finetune.bundle` version 1, `has_state`, `files` with
  the SHA-256 of every tensor file, and exactly the `FineTuneBundle` fields, some renamed: `base_model`, `base_digest`,
  `peft_config`, `trainable_spec`) beside `adapter_model.safetensors` and, for a `model_state`, `state.safetensors`;
  never pickled [serialization.py:\_BUNDLE] [serialization.py:\_Layout]. Each tensor file (stems `adapter_model`,
  `state`, `calibration`) is written whole or as `<stem>-0000i-of-0000N.safetensors` shards past `max_shard_bytes`,
  byte-identical across saves [serialization.py:\_write_artifact] [serialization.py:\_tensor_files]. The reader requires
  one whole file or a complete shard set per stem [serialization.py:\_files_by_stem], and the shards of a stem together
  hold exactly the tensors the document refers to [serialization.py:\_open_artifact]. A path that is a file raises
  `FineTuneBundleError` saying `.tar.lz4` archives are no longer read. An `eqx.nn.State` `model_state` is stored as
  `{tensor_name(StateIndex path + subpath): array}` [../core/paths.py:state_arrays] and restored with `bind_state`.
  Delta entries are read through `_Entry` views, so a missing field raises `FineTuneBundleError` naming its place
  [serialization.py:\_with_checked_entries]. `load_delta` runs the codec loader, which checks the architecture hash,
  before `_check_base_checkpoint`. The document is parsed with `meristax._io.parse_document`, and the lineage,
  `FeatureSpec` and calibration objects with `meristax._io.require_fields`. Size limits, file digests, schema version,
  architecture hash, `sha256:` base-checkpoint hash, and the lineage's logical-ID table hash, quantization fingerprint,
  and preprocessing fingerprint (against `feature_spec`) are checked on load and raise `FineTuneBundleError`
  [serialization.py:\_open_artifact] [serialization.py:\_encode_value] [serialization.py:\_check_schema]
  [serialization.py:\_check_base_checkpoint] [serialization.py:\_check_bundle_lineage_consistency]
  [serialization.py:\_apply_trainable_delta]
- `l2_sp_loss`, `adapter_norm_loss`, `task_vector_norm_loss`, and `ewc_loss` read each leaf's `ParamInfo` tags (the
  tagger's, else the declared tagger's, plus module tags) and leave buffers out, so buffers are never penalized.
  `l2_sp_loss` describes *reference* with the tags of *model*; `ewc_loss` still pairs every inexact leaf of the model,
  anchor, and Fisher trees, skipping the model's buffers. One list of PEFT method tags, the union of the mergeable and
  unmergeable tag sets of `peft/merge.py`, is the default `tags` of `adapter_norm_loss` and what the `l2_sp_loss` shared
  mask (`backbone`, `transferred_trainable`) leaves out besides `head`, so every PEFT method's leaves count as adapters.
  The `l2_sp_loss` new-head penalty (`new_mask` `head` or `newly_initialized`) takes only leaves whose resolved tags
  include `head`, the same rule as the shared mask, so fields such as `iou_head` are not pulled toward zero without that
  tag [regularization.py:\_trainable_entries] [regularization.py:ewc_loss] [regularization.py:adapter_norm_loss]
  [regularization.py:\_PEFT_TAGS] [regularization.py:\_include_l2_new_path]
- Calibration directories use the same layout and checks, with `calibration.json` (format
  `meristax.finetune.calibration` version 1, the encoded artifacts under `artifacts`) and `calibration.safetensors`.
  `load_calibration_artifacts` raises `FineTuneBundleError` on another format or version and validates the loaded
  artifacts [serialization.py:save_calibration_artifacts] [serialization.py:load_calibration_artifacts]
- Delta method dispatch uses the codec registry (`lora`, `dora`, `adapter`, `prompt`, `prefix`, `scale_shift`, `ia3`,
  `vera`); the registered config types must equal `peft.PEFTConfig`. `save_delta` without `base_model` raises
  `ValueError` when any wrapper has `train_base=True` (checked first, whatever the spec), when `spec` is neither a
  `TrainableSpec` nor a `FineTunePlan` (None, a `TargetSpec`, or a config cannot show whether the head, norms, or biases
  were trained), when a `TrainableSpec`'s mode trains base leaves (any mode but `peft` and `frozen`) or it has a truthy
  `train_head`, `train_norm`, or `train_bias`, or when a selected trainable leaf is one the codec's `strip_to_base`
  keeps, so the bundle would not store it (e.g. a peft `target` reaching the head, or prompts under `method="lora"`; the
  message "spec selects leaves the '<method>' delta does not store: ..." lists up to 8 paths plus ", and N more"). The
  check relies on every codec's strip keeping the leaves it does not own as the same array objects. With `base_model`,
  `save_delta` rebuilds both the trained model and `reference = codec.load(base_model, bundle)` through the same codec
  round trip (`codec.load(codec.strip_to_base(tree), bundle)`). The round trip refreshes call-time caches such as
  `PrefixAttention.state`, and the unmerge/re-merge rounding of merged wrappers cancels, because `codec.load` reproduces
  the recorded merged state. `save_delta` then raises `ValueError` naming the paths when an inexact leaf outside the
  resolved trainable paths differs between the two in value, shape, or dtype, or is missing. With `base_model` and
  `spec=None` the resolved paths are the adapter parameters and `train_base=True` wrapper bases, so a trained head needs
  `spec=` [serialization.py:\_CODECS] [serialization.py:\_validate_codec_config_families]
  [serialization.py:\_require_base_for_unrepresented_trainables] [serialization.py:\_reject_unselected_changes]
- Bundle `metadata["trainable_params"]` counts the trainable parameters the bundle restores: the inexact
  `adapter_config` arrays, except an entry field whose model leaf `<entry path>.<field>` is tagged `buffer` or
  `peft.metadata` (VeRA and RandLoRA bases, PiSSA `base_weight_delta`, LoRA-FA `frozen_A`/`correction_matrix`; the same
  tags `resolve_trainable_paths` drops), plus every `delta_tree` entry. A selected leaf that equals `base_model` is not
  stored and not counted. The value is informational: no hash, fingerprint, or load check reads it
  [serialization.py:\_delta_param_count] [serialization.py:\_bundle_stats]
- Loading a scale/shift or IA3 delta sizes the target layer with the rules the method applies with (a scale/shift
  layer's width from `out_features`, `shape`, `weight` or `scale`; IA3 segments within the output rows) and raises
  `FineTuneBundleError` when they fail [serialization.py:\_build_scale_shift_wrapper]
  [serialization.py:\_build_ia3_wrapper] [peft/scale_shift.py:\_infer_output_dim] [peft/ia3.py:\_ia3_dim]

## Side Effects

- Disk I/O only in `serialization.py`: saves write the directory through `meristax._io.atomic_directory`, replacing only
  a missing, empty or same-artifact directory (`meristax._io.require_replaceable`); loads read the document and stream
  each tensor file once [serialization.py:save_finetune_bundle] [serialization.py:\_write_artifact]
  [serialization.py:\_open_artifact]. `push_bundle_to_hub` uploads to the Hugging Face Hub (network), and stages an
  in-memory bundle in a `tempfile.TemporaryDirectory()` first [serialization.py:push_bundle_to_hub]
- Importing `serialization` builds the codec registry and can raise `RuntimeError` if it disagrees with `PEFTConfig`;
  bundle enrichment reads installed package metadata for the Meristax version
  [serialization.py:\_validate_codec_config_families] [serialization.py:\_meristax_version]
- Importing the package eagerly imports every submodule, including `audio`, `language`, `recipes`, and `vision`
  [\_\_init\_\_.py:\_\_all\_\_]
- Randomness only from caller-supplied keys: head and adapter initialization, Mixout, DARE (or `config.seed`), and
  `pool_features(pool="attention")` and `extract_features` with `FeatureSpec(pooling="attention")`, which draw a fresh
  random query on every call, the same in training and evaluation for a given key [regularization.py:mixout_tree]
  [merging.py:dare_task_vector] [pooling.py:pool_features] [feature_extraction.py:\_attention_pool_explicit]
- `greedy_soup` calls the user's `score_fn` `n` times for `n` models without a config (the first model, then one
  proposal per remaining model, in input order) and `2n-1` times with one (every model, then one proposal per model
  after the best, in score order) [merging.py:greedy_soup] [merging.py:\_greedy_soup_from_best]
- Host synchronization that is not jit-traceable: calibration finalize and validation, and full-value hashing of base
  models during bundle enrichment and merge checks [calibration.py:finalize_calibration_collector]
  [serialization.py:\_checkpoint_hash] [merging.py:\_checkpoint_hash]. These value hashes also cover the static fields
  of modules that compute values from their configuration (RoPE and Swin position embeddings), so base models that
  differ only in RoPE settings do not match [peft/\_compat.py:hash_inexact_pytree]
  [../core/paths.py:computed_value_settings]

## Verification

- Run: `devenv shell -- uv run pytest tests/finetune -q`
