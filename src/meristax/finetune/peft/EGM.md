# meristax.finetune.peft

## Overview

Parameter-efficient fine-tuning (PEFT) methods implemented as Equinox wrapper modules. Each method has a frozen config
dataclass, an `apply_*` function that resolves a `TargetSpec` against canonical parameter tags and swaps target modules
for wrappers with `eqx.tree_at`, and, where the math allows, merge/unmerge functions that fold the learned delta back
into the base weights. LoRA-family and adapter methods also produce and consume portable `FineTuneBundle` deltas, which
the parent package's `serialization.py` writes to disk. Methods: LoRA (plus rsLoRA, PiSSA, static rank masks, AdaLoRA,
LoRA-FA, RandLoRA, EVA init, FourierFT), DoRA, bottleneck/parallel adapters, AdaptFormer, adapter banks and
AdapterFusion, OFT/BOFT orthogonal adapters, IA3, VeRA, scale/shift (SSF), prefix tuning, prompt tuning (soft prompts,
VPT, P-Tuning v2), and BitFit.

## Interface

- `PEFTConfig`: union alias of
  `LoRAConfig | DoRAConfig | AdapterConfig | OrthogonalAdapterConfig | FourierFTConfig | PromptConfig | PrefixConfig | ScaleShiftConfig | IA3Config | VeRAConfig`
  (excludes `BitFitConfig`, `AdaptFormerConfig`, `AdapterBankConfig`, `AdapterFusionConfig`, `EVAInitializerConfig`, and
  `CalibrationSpec`) [\_\_init\_\_.py:PEFTConfig]
- Package exports: public names of `adapters`, `bitfit`, `dora`, `ia3`, `lora`, `merge`, `prefix`, `prompts`,
  `scale_shift`, and `vera`. `architecture_hash`, `lora_config_to_dict`, `iter_dora_modules`, `strip_prefixes`, and
  `iter_prefix_attentions` are only in their module `__all__`; `base`, `_common`, and `_compat` are not re-exported
  [\_\_init\_\_.py:\_\_all\_\_]
- Private helpers in `_common.py`, besides `inside_wrapper` and `dropout`: `apply_last_axis` applies a vector module
  over the last axis through `meristax.core.layers._apply`, handing a module that needs them its key, mode and a site
  number; `call_with_mode` and `accepts_keyword` call a wrapped layer with the keywords it accepts; `needs_key`,
  `call_base` and `wrapper_keys` route a wrapper's key and mode to its base; `require_linear_base` rejects a merge into
  a base that is another method's wrapper; `replace_fields` copies a module with static fields replaced;
  `target_spec_to_dict` records a `TargetSpec` as plain data (callables by name) for `lora_config_to_dict` and bundle
  selector specs; `resolve_module_targets` resolves a target to the modules owning matched leaves
  (`ModuleTargets.paths`) and lists the modules tagged `attention.qkv` (`fused_qkv`; `ModuleTargets.is_fused_qkv` also
  accepts a `qkv` path part); and `target_mentions_qkv_segment` and `selected_qkv_segment_names` read Q, K and V
  segments from a target's tags [\_common.py:apply_last_axis] [\_common.py:call_with_mode] [\_common.py:call_base]
  [\_common.py:wrapper_keys] [\_common.py:require_linear_base] [\_common.py:replace_fields]
  [\_common.py:target_spec_to_dict] [\_common.py:resolve_module_targets] [\_common.py:target_mentions_qkv_segment]
  [\_common.py:selected_qkv_segment_names]
- Private helpers in `_compat.py`, besides `hash_inexact_pytree` (whose `tagger` parameter decides through
  `is_head_leaf` which head leaves a hash without `include_head` skips): `bundle_get_path` resolves a delta path with
  the stable bundle error, `hash_json` hashes a JSON payload into the `sha256:` fingerprints that plans and bundles
  store, `is_head_path` recognizes classifier-head paths, `is_head_leaf` gives a leaf to the head by its tagger's `head`
  tag (by `is_head_path` without a tagger), `is_linear_like`, `linear_weight` and `linear_bias` validate linear-like
  modules, `linear_state` and `linear_from_state` encode and decode the stable Equinox linear-layer state, and
  `validate_logical_parameter_schema` canonicalizes a logical-ID to feature-width schema
  [\_compat.py:hash_inexact_pytree] [\_compat.py:bundle_get_path] [\_compat.py:hash_json] [\_compat.py:is_head_path]
  [\_compat.py:is_head_leaf] [\_compat.py:is_linear_like] [\_compat.py:linear_weight] [\_compat.py:linear_bias]
  [\_compat.py:linear_state] [\_compat.py:linear_from_state] [\_compat.py:validate_logical_parameter_schema]
- Wrapper traversal: `get_path`, `iter_wrappers(model, wrapper_types)` returning `(Path, module)` pairs,
  `map_wrappers(model, wrapper_types, fn)` applying one `eqx.tree_at`, and `map_wrappers_innermost_first`, which also
  maps matched wrappers nested in a match's `base` before the match itself [base.py:iter_wrappers]
  [base.py:map_wrappers] [base.py:map_wrappers_innermost_first]

### LoRA family (`lora.py`)

- Configs: `LoRAConfig` (rank 8, alpha 16, target tags `attention.qkv`/`attention.proj`), `RsLoRAConfig`, `PiSSAConfig`,
  `StaticRankMaskedLoRAConfig`, `AdaLoRAConfig`, `LoRAFAConfig`, `RandLoRAConfig`, `AdaLoRAMetadata`, `CalibrationSpec`,
  `EVAInitializerConfig`, `FourierFTConfig` (target tags `attention.qkv`/`attention.proj`, like `LoRAConfig`)
  [lora.py:LoRAConfig] [lora.py:RsLoRAConfig] [lora.py:EVAInitializerConfig] [lora.py:FourierFTConfig]
- Wrappers: `LoRALinear` (`lora_A (rank, in)`, `lora_B (out, rank)`, optional `rank_mask`, `base_weight_delta`,
  `projection_segments`), `LoRAMergedLinear` (fused QKV marker), `LoRAFALinear`, `RandLoRALinear`, `FourierFTLinear`,
  `AdaLoRAModule` (with `orthogonality_loss`) [lora.py:LoRALinear] [lora.py:LoRAFALinear] [lora.py:RandLoRALinear]
  [lora.py:FourierFTLinear] [lora.py:AdaLoRAModule]
- `apply_lora`, `apply_adalora`, `apply_lora_fa`, `apply_randlora`,
  `apply_eva_lora(model, config, *, activation_artifacts, key, ...)`, `apply_fourierft` [lora.py:apply_lora]
  [lora.py:apply_eva_lora] [lora.py:apply_fourierft]
- `merge_lora` / `unmerge_lora` (all LoRA-family wrappers, listed once in `_LORA_FAMILY_TAGS`) and per-family
  `merge_lora_fa`, `unmerge_lora_fa`, `merge_randlora`, `unmerge_randlora`, `merge_fourierft`, `unmerge_fourierft`
  [lora.py:merge_lora] [lora.py:unmerge_lora] [lora.py:\_LORA_FAMILY_TAGS]
- `extract_lora_delta(model, ...) -> FineTuneBundle`, `load_lora_delta(base_model, bundle)`, `strip_lora(model)`
  [lora.py:extract_lora_delta] [lora.py:load_lora_delta] [lora.py:strip_lora]
- `iter_lora_modules`, `iter_adalora_modules`, `iter_lora_fa_modules`, `iter_fourierft_modules`,
  `iter_randlora_modules`, `lora_rank_groups`,
  `apply_lora_rank_pattern(model, rank_pattern, *, strict=True, final=False)` [lora.py:lora_rank_groups]
  [lora.py:apply_lora_rank_pattern]
- `architecture_hash(model) -> str` (SHA-256 over inexact-leaf paths, shapes, dtypes) and `lora_config_to_dict`, which
  records every `TargetSpec` field, `expected_logical_ids` included [lora.py:architecture_hash]
  [lora.py:lora_config_to_dict] [\_common.py:target_spec_to_dict].
  `check_architecture_hash(base_model, bundle, method_name)` raises `FineTuneBundleError` when a recorded hash differs
  from the base model's and skips bundles built by hand without one; it is module-level only, outside `lora.__all__`
  [lora.py:check_architecture_hash]. `hash_inexact_pytree` hashes a contiguous byte view of each leaf's host copy
  [\_compat.py:hash_inexact_pytree], and `_common.metadata_strings` converts wrapper metadata
  [\_common.py:metadata_strings]

### Other methods

- DoRA: `DoRAConfig`, `DoRALinear`, `DoRAMergedLinear`, `apply_dora`, `merge_dora`, `iter_dora_modules`
  [dora.py:DoRALinear] [dora.py:apply_dora] [dora.py:merge_dora]
- Adapters: `AdapterConfig`, `ParallelAdapterConfig`, `AdaptFormerConfig` (presets `safe_default` and `paper_chen2022`,
  the latter with `activation="relu"`, `scale_init=0.1` and `scale_trainable=False`), `AdapterBankConfig`,
  `AdapterFusionConfig`, `OrthogonalAdapterConfig`; modules `BottleneckAdapter`, `AdaptFormerAdapter`,
  `SerialAdapterBlock`, `OutputAdapterModule`, `ParallelAdapterBlock`, `AdaptFormerBlock`, `AdapterFusion`,
  `OrthogonalLinear` [adapters.py:AdapterConfig] [adapters.py:OrthogonalLinear] [adapters.py:AdapterFusion]. Only delta
  loading constructs `SerialAdapterBlock` [adapters.py:\_wrapper_from_entry]
- Adapter functions: `apply_adapters`, `add_adapter`, `set_active_adapter`, `configure_adapter_bank`,
  `apply_adapter_fusion`, `adapter_fusion_trainable_spec`, `apply_adaptformer`, `apply_orthogonal_adapters`,
  `merge_orthogonal_adapters`, `unmerge_orthogonal_adapters`, `extract_adapter_delta`, `load_adapter_delta`,
  `strip_adapters`, `iter_adapter_wrappers`, `iter_orthogonal_adapters` [adapters.py:apply_adapters]
  [adapters.py:add_adapter] [adapters.py:configure_adapter_bank] [adapters.py:extract_adapter_delta]
  [adapters.py:load_adapter_delta]. With one active adapter at a site, `apply_adapter_fusion` stores every adapter name
  at that site as active, dropping the earlier selection. Sites match on path parts only, so a `SerialAdapterBlock` at a
  block path never matches `after_mlp`, and no matching site raises `ValueError` [adapters.py:apply_adapter_fusion]
  [adapters.py:\_fusion_active_names]
- IA3: `IA3Config`, `IA3Linear`, `apply_ia3`, `merge_ia3`, `iter_ia3_modules` [ia3.py:IA3Linear] [ia3.py:apply_ia3]. The
  forward pass takes the output width from its base's output, so segmented IA3 runs over a base another method wrapped;
  the public `scale_vector()` still reads the 2-D weight of a linear-like base and raises `TypeError` for a wrapped base
  [ia3.py:IA3Linear.\_\_call\_\_] [ia3.py:IA3Linear.scale_vector]
- VeRA: `VeRAConfig`, `VeRALinear`, `apply_vera`, `merge_vera`, `strip_vera`, `iter_vera_modules` [vera.py:VeRALinear]
  [vera.py:apply_vera]
- Scale/shift: `ScaleShiftConfig` (presets `safe_default`, `paper_lian2022_vit` with `axis="channel"` so the Conv patch
  embedding is scaled per embedding channel as SSF does, `convnet`), `ScaleShift`, `ScaleShiftWrapper`,
  `apply_scale_shift`, `merge_scale_shift`, `iter_scale_shift_wrappers` [scale_shift.py:ScaleShiftConfig]
  [scale_shift.py:apply_scale_shift] [scale_shift.py:merge_scale_shift]. `apply_scale_shift` raises `ValueError` before
  wrapping when `config.axis` contradicts the axis a selected layer's type was registered with in
  `register_affine_output` (the `"feature"` default on convs and 2-D norms); `merge_scale_shift` keeps the same check
  for directly built or bundle-loaded wrappers, through the shared MRO lookup `_registered_affine_type`
  [scale_shift.py:\_check_output_axis] [scale_shift.py:\_registered_affine_type]
- Prefix tuning: `PrefixConfig`, `PrefixTunedModel`, `PrefixAttention`, `PrefixProjection`, `apply_prefixes`,
  `strip_prefixes`, `iter_prefix_attentions` [prefix.py:PrefixTunedModel] [prefix.py:apply_prefixes]
- Prompt tuning: `PromptConfig`, `SoftPromptConfig`, `VPTShallowConfig`, `VPTDeepConfig`, `PTuningV2Config`,
  `PromptedModel` (`features`, `intermediate_features`, `forward_features`, `global_pool`, `__call__`), `apply_prompts`;
  `PromptConfig.base_mode` (`"auto"` default, `"inference"`, `"caller"`) and `init` (`"auto"` default,
  `"vpt_xavier_uniform"`, `"normal"`, `"from_embedding_if_available"`) [prompts.py:PromptConfig]
  [prompts.py:PromptedModel] [prompts.py:apply_prompts]
- BitFit: `BitFitConfig`, `bitfit_trainable_spec(config=None) -> TrainableSpec` (no wrapper; trainability only)
  [bitfit.py:bitfit_trainable_spec]

## Invariants

- Hyperparameters on wrappers (rank, alpha, scaling mode, dropout, `train_base`, `mergeable`, `merged`, projection
  segments, adapter names, active adapter) are `eqx.field(static=True)`, so changing one changes the treedef. Array
  leaves are factors and masks plus `OrthogonalLinear.unmerged_weight` (a full weight copy once merged),
  `FourierFTLinear.frequency_indices` (int32), `BottleneckAdapter.residual_scale`, and `AdaptFormerAdapter.scale`
  [lora.py:LoRALinear] [dora.py:DoRALinear] [adapters.py:SerialAdapterBlock] [adapters.py:OrthogonalLinear]
  [lora.py:FourierFTLinear] [adapters.py:BottleneckAdapter] [adapters.py:AdaptFormerAdapter]
- Every `apply_*`, `merge_*`, `unmerge_*`, and `strip_*` returns a new PyTree; inputs are not mutated. Module swaps use
  `eqx.tree_at`; `apply_prompts` instead wraps the whole model in `PromptedModel`, and `apply_prefixes` swaps attentions
  and then wraps the result in `PrefixTunedModel` [lora.py:apply_lora] [base.py:map_wrappers] [prompts.py:apply_prompts]
  [prefix.py:apply_prefixes]
- Fan-in/fan-out LoRA, AdaLoRA and RandLoRA apply low-rank factors directly during training. Their `delta_weight()`
  methods reconstruct the dense update in the base weight layout for merging [lora.py:LoRALinear]
  [lora.py:AdaLoRAModule] [lora.py:RandLoRALinear].
- Delta starts at zero: LoRA `lora_B`, DoRA `lora_B`, RandLoRA `basis_scales`, FourierFT coefficients, AdaLoRA
  `singular`, VeRA `vera_output_scale` (`trainable_output_scale_init=0.0`), bottleneck adapter up projections and
  biases, and OFT skew parameters are zero-initialized; AdapterFusion starts with zero query/key and identity value
  [lora.py:apply_lora] [lora.py:RandLoRALinear] [lora.py:AdaLoRAModule] [lora.py:\_init_lora] [vera.py:VeRAConfig]
  [adapters.py:\_init_linear] [adapters.py:\_cayley] [adapters.py:\_adapter_fusion_from_state]
- PiSSA is the exception: `lora_B` holds the principal singular vectors and is nonzero. With
  `residual_handling="freeze_residual"` the base weight compensates; with `"none"` nothing does, so the wrapped model's
  output differs from the base at initialization [lora.py:\_pissa_init] [lora.py:\_pissa_prepare]
- LoRA scaling is `alpha / rank` for `alpha_over_r` and `alpha / sqrt(rank)` for `alpha_over_sqrt_r`; any other mode
  raises `ValueError`. Every LoRA-family wrapper, DoRA included, computes it on the host as a Python float from its
  static `rank`, `alpha`, and mode, so wrappers trace under `jit` and `eqx.filter_eval_shape`. `LoRALinear`,
  `LoRAFALinear`, `RandLoRALinear`, and `AdaLoRAModule` reject ranks below 1. `apply_adalora` applies the configured
  scaling mode, raises `ValueError` for a nonzero `config.dropout`, since `AdaLoRAModule` has no dropout path, and does
  not read `fan_in_fan_out`. `apply_lora_fa` and `apply_randlora` do not read `config.dropout`. LoRA-FA with
  `A_init="orthonormal_rows"` (the default) raises `ValueError` for a rank above the input width, which has fewer
  orthonormal rows [lora.py:\_scaling] [dora.py:DoRALinear] [lora.py:LoRALinear] [lora.py:LoRAFALinear]
  [lora.py:RandLoRALinear] [lora.py:AdaLoRAModule] [lora.py:apply_adalora] [lora.py:apply_lora_fa]
  [lora.py:apply_randlora] [lora.py:\_init_lora_fa_A]
- RandLoRA with `seed` set builds every wrapper's bases from `jr.PRNGKey(seed)`, so same-shape modules share bases; with
  `seed=None` each module uses its split subkey [lora.py:RandLoRALinear]
- Unsupported options raise `ValueError`: `apply_lora` with an init other than `kaiming_A_zero_B` or `pissa`,
  `apply_dora` with an init other than `kaiming_A_zero_B`, `apply_ia3` with an `axis` other than `"feature"`,
  `apply_lora_fa` and `apply_randlora` with `fan_in_fan_out=True`, `apply_prompts` with
  `PTuningV2Config(reparameterizer="mlp")`, and `apply_scale_shift` with a `config.axis` that contradicts the axis a
  selected layer's type was registered with in `register_affine_output` (checked before any wrapping)
  [lora.py:apply_lora] [dora.py:apply_dora] [ia3.py:apply_ia3] [lora.py:apply_lora_fa] [lora.py:apply_randlora]
  [prompts.py:\_validate_prompt_config] [scale_shift.py:\_check_output_axis]
- Every `apply_*` that takes a `TargetSpec` resolves it with the tagger it receives, else the one the model declares.
  The LoRA family, DoRA, IA3, VeRA, OFT, and scale/shift resolve it to the modules owning a selected `weight` or `bias`
  leaf (or `scale` for scale/shift), so a selected loose array is skipped; when no module is left, they raise
  `ValueError` unless empty targets are allowed. A module holding a leaf tagged `buffer` among those its merge rewrites
  (`weight`; `weight` and `bias` for IA3 and scale/shift) is never wrapped, and a target selecting only such modules
  raises `ValueError` unless `allow_empty`. `DoRALinear` and `OrthogonalLinear` compute with their base's weight array
  (`_reads_base_weight`), so a target selecting a module inside one raises `ValueError` when another of these methods is
  applied, and is skipped when DoRA or OFT itself is applied again [\_common.py:resolve_module_targets]
  [\_common.py:\_check_base_is_free]
- `apply_adapters`, `add_adapter`, and `apply_adaptformer` instead map every selected leaf to its enclosing block (the
  path through the part after the innermost `blocks` or `block` part, else the leaf's parent) and check neither the
  leaf's owning module nor buffers; when every selected leaf maps to the model root, they raise `ValueError` unless
  `target.allow_empty` [adapters.py:\_target_block_paths] [adapters.py:\_block_path]. `apply_prefixes`, `apply_prompts`,
  and `apply_adapter_fusion` take no `TargetSpec` and no tagger: they select supported attentions, wrap the whole model,
  or match adapter sites by path parts [prefix.py:apply_prefixes] [prompts.py:apply_prompts]
  [adapters.py:apply_adapter_fusion]
- A target that is not linear raises `TypeError`. `apply_dora`, `apply_ia3`, and `apply_vera` require exactly
  `eqx.nn.Linear`; the LoRA family and `apply_orthogonal_adapters` accept any linear-like module (callable, with a
  two-dimensional inexact `weight`); `apply_scale_shift` wraps any module with a `weight`, `bias`, or `scale` leaf whose
  type's registered output axis, if any, matches `config.axis` (a mismatch raises `ValueError`). Paths are processed in
  sorted order with one split subkey each; `apply_ia3` and `apply_orthogonal_adapters` take no key, and
  `apply_scale_shift` uses one only with `init="normal"` [lora.py:apply_lora] [dora.py:apply_dora] [ia3.py:apply_ia3]
  [vera.py:apply_vera] [adapters.py:apply_orthogonal_adapters] [\_compat.py:is_linear_like]
  [ia3.py:\_target_linear_specs] [scale_shift.py:\_target_module_paths] [scale_shift.py:\_module_keys]
  [scale_shift.py:\_check_output_axis]
- Re-applying a method does not nest wrappers: the LoRA family, DoRA, VeRA, IA3, orthogonal adapters, and scale/shift
  skip a target that names or lies inside their own wrapper type, `apply_adapters` skips block wrappers and existing
  `OutputAdapterModule` sites, and `apply_adaptformer` skips `AdaptFormerBlock`s. `add_adapter` deliberately stacks: it
  adds a named adapter next to those already at a site [\_common.py:inside_wrapper] [vera.py:apply_vera]
  [scale_shift.py:apply_scale_shift] [adapters.py:apply_adapters] [adapters.py:apply_adaptformer]
  [adapters.py:add_adapter] [adapters.py:\_add_output_adapter_at_path]
- In `apply_lora` and `apply_dora`, a path containing `qkv` or a module whose leaves are tagged `attention.qkv` selects
  `LoRAMergedLinear` / `DoRAMergedLinear` [\_common.py:ModuleTargets]; `apply_eva_lora` always builds `LoRALinear`. QKV
  segment targeting respects the target's depth and exclusions. Segment widths use the logical output dimension,
  including for transposed base weights. Fused output width must be divisible by three. Separate Q, K and V modules
  train their full selected projections. `LoRALinear` and `RandLoRALinear` zero delta rows outside the selected q/k/v
  segments, only with `target_kind="projection_segment"`. IA3 ignores `target_kind`: it builds segments whenever the
  target names q, k, or v, and leaves the other rows at scale 1. LoRA-FA, AdaLoRA, FourierFT, EVA, DoRA, VeRA, and OFT
  build no segments and change every row [lora.py:apply_lora] [lora.py:apply_eva_lora] [lora.py:LoRALinear]
  [lora.py:RandLoRALinear] [lora.py:\_projection_segments_for_target] [lora.py:\_mask_projection_segments]
  [\_common.py:qkv_projection_segments] [ia3.py:IA3Linear] [dora.py:apply_dora] [vera.py:apply_vera]
  [adapters.py:apply_orthogonal_adapters]
- Merge contract: `merge` raises `ValueError` if the wrapper is not mergeable or already merged, adds the delta cast to
  the base weight dtype, and sets `merged=True`; `unmerge` of an unmerged wrapper returns it unchanged; a merged wrapper
  returns `base(x)` [lora.py:AdaLoRAModule] [lora.py:\_merge_additive_lora] [adapters.py:OrthogonalLinear]
- `merge_lora`, `merge_lora_fa`, `merge_randlora`, `merge_fourierft`, and `merge_orthogonal_adapters` take
  `unwrap=False`; with `unwrap=True` each wrapper, merged already or not, becomes its base with the merged weight
  (PiSSA: residual plus trained update; OFT drops `unmerged_weight`) [\_common.py:unwrap_merged]
- `merge_lora`, `unmerge_lora`, and `strip_lora` handle stacks of LoRA-family wrappers innermost first: since each
  family delta adds to its base's output, a merge folds it into the innermost linear through any LoRA-family wrappers
  above it, and the per-family merges do the same over a LoRA-family base [lora.py:merge_lora] [lora.py:\_fold_delta]
  [base.py:map_wrappers_innermost_first]
- `merge_dora`, `merge_ia3`, `merge_vera`, and `merge_scale_shift` replace each wrapper with its folded base module:
  there is no `merged` flag and no unmerge. They raise `ValueError` for `mergeable=False` [dora.py:\_fold_dora]
  [ia3.py:\_fold_ia3] [vera.py:\_fold_vera]. A per-method merge whose wrapper's base is another method's wrapper (LoRA
  over DoRA included, since DoRA has no 2-D weight) raises `ValueError` pointing to `merge_peft`
  [\_common.py:require_linear_base]. `merge_scale_shift` folds into types declared with
  `register_affine_output(type, axis=...)`: `eqx.nn.Linear`, `LayerNorm`, `RMSNorm`, `DyT`, and `SimpleNorm` (vector
  outputs, `axis=None`, either wrapper axis), `eqx.nn.Conv`, `GroupNorm`, `LayerNorm2d`, `RMSNorm2d`, and `SimpleNorm2d`
  (`"channel"`), scaling `weight` and `bias` along their first axis. It raises `ValueError` for an unregistered type
  (`GRN`, `LayerScale`), a wrapper axis other than the registered one, a missing weight, a multi-axis norm weight, or a
  shift into a bias-free base that is not known to be zero: a nonzero eager shift, or any traced one (under `jax.jit` or
  `eqx.filter_eval_shape`); an eager zero shift folds [scale_shift.py:\_fold_scale_shift]
  [scale_shift.py:register_affine_output]
- `merge_peft(model)` raises `ValueError` on `SerialAdapterBlock`, `OutputAdapterModule`, `ParallelAdapterBlock`,
  `AdaptFormerBlock`, `PromptedModel`, `PrefixTunedModel`, or `PrefixAttention`, then replaces every wrapper in
  `MERGEABLE_PEFT_WRAPPERS` (the ten types with a `base`) by its folded base, folding a wrapper's base first, including
  mergeable wrappers nested deeper inside a matched wrapper's base, so stacks of any methods unwrap to the pre-PEFT tree
  structure. One table lists each wrapper type with its method tag and fold, built from `_LORA_FAMILY_TAGS` and
  `adapters._ADAPTER_BLOCKS`, and with the adapter, prompt and prefix wrappers that do not fold [merge.py:merge_peft]
  [merge.py:\_fold] [merge.py:\_MERGEABLE] [merge.py:\_UNMERGEABLE] [base.py:map_wrappers_innermost_first]
- Every linear wrapper (`LoRALinear`, `LoRAFALinear`, `RandLoRALinear`, `FourierFTLinear`, `AdaLoRAModule`,
  `DoRALinear`, `IA3Linear`, `VeRALinear`, `OrthogonalLinear`) is called as `wrapper(x, *, key=None, inference=...)`;
  those without dropout ignore both. Each returns `x.dtype` for a floating `x`, merged or not, so float32 parameters run
  under float16 activations [\_common.py:as_activation]. `ScaleShiftWrapper` returns its base's output dtype
  [scale_shift.py:ScaleShiftWrapper]
- Dropout runs only when `dropout > 0` and `not inference`, and then requires a PRNG key (otherwise a `ValueError`
  naming the layer whose dropout lacked one, raised by `_common.dropout` for every adapter, prompt, prefix and head
  layer). The linear wrappers, adapter block wrappers and `PrefixAttention` default to `inference=None`, which counts as
  training; the other adapter modules default to `inference=True`.
- `LoRALinear` (unmerged) and `DoRALinear` with `dropout > 0` set `_needs_key`, so the model layers calling them through
  `meristax.core.layers._apply` hand them one key per input vector and their `inference` flag. Every other linear
  wrapper (`LoRAFALinear`, `RandLoRALinear`, `FourierFTLinear`, `AdaLoRAModule`, `IA3Linear`, `VeRALinear`,
  `OrthogonalLinear`) and `ScaleShiftWrapper` has no dropout, exposes its base's `_needs_key` as its own, and calls its
  base through `call_base`, which hands key and mode only to a base that needs them and calls any other base as before,
  so wrapping adds no key requirement and models without key-needing layers trace the same program. A LoRA wrapper
  splits its key between its dropout and its base only when both use one [lora.py:LoRALinear.\_needs_key]
  [dora.py:DoRALinear.\_needs_key] [ia3.py:IA3Linear.\_needs_key] [vera.py:VeRALinear.\_needs_key]
  [adapters.py:OrthogonalLinear.\_needs_key] [scale_shift.py:ScaleShiftWrapper.\_needs_key] [\_common.py:call_base]
  [\_common.py:wrapper_keys]. Called outside `inference=True` without a key, as by a host that does not forward them
  (`eqx.nn.Sequential`, `eqx.nn.MLP`), they raise a `ValueError` that suggests `inference=True` or
  `meristax.finetune.disable_dropout` [\_common.py:wrapper_dropout]. `set_dropout_rate` and `disable_dropout` set the
  static dropout rate of every fine-tuning module that has one outside `exclude`, `LoRALinear` and `DoRALinear` included
  [../surgery.py:\_DROPOUT_RATES] [\_common.py:replace_fields]. `ScaleShiftWrapper` also defaults to `inference=None`
  but has no dropout [lora.py:LoRALinear] [\_common.py:dropout] [adapters.py:BottleneckAdapter]
  [adapters.py:SerialAdapterBlock] [prefix.py:PrefixAttention] [scale_shift.py:ScaleShiftWrapper]
- `BottleneckAdapter`, `AdaptFormerAdapter`, `AdapterFusion`, and the adapter block wrappers expose `_needs_key` (own
  dropout, or an inner layer or base that needs a key) and hand their key, mode, and distinct site numbers to their
  inner linears through `apply_last_axis`. `AdapterFusion.attention_weights` takes keyword-only `key=None` and
  `inference=True` [adapters.py:BottleneckAdapter] [adapters.py:AdapterFusion.attention_weights]
  [adapters.py:SerialAdapterBlock]
- Wrappers around arbitrary layers (ScaleShift, adapter blocks, prefix models, and the blocks of a simple token model
  under `PromptedModel`) call them through `call_with_mode`: each of `key` and `inference` is passed when the layer's
  signature accepts it (a signature that cannot be read counts as accepting it), `key` even when it is `None` since many
  layers declare it without a default, `inference` only when it is not `None`, and neither when the caller's positional
  arguments already fill it; the layer runs once even when it raises [\_common.py:call_with_mode]
  [\_common.py:accepts_keyword] [prompts.py:\_run_prompted_blocks]. Dropping `inference=None` applies to wrapped layers
  only: `LinearProbe` and `LayerNormReadoutHead` pass `inference=None` on to their head
  (`call_with_mode(..., keep_none=True)`), which reads it as training, as in 2.8.1 [../heads.py:\_call_head]. For a
  Meristax ViT-like base, `PromptedModel` calls `base.features(..., token_transform=..., token_transform_key=...)` with
  `key` and `inference`, and `__call__` applies `base.head` through `_apply_linear` with `key` and `inference`; an AST
  base is embedded through its public `embed_tokens` at site 1 of the key [prompts.py:\_meristax_vit_features]
  [prompts.py:\_simple_token_features] [prompts.py:PromptedModel]
- Precision: AdapterFusion and prefix-attention logits are computed in at least float32 and the probabilities cast back
  to the activation dtype; LoRA-FA correction matrices, AdaLoRA orthogonality loss, and OFT orthogonality error are
  computed in float32 [adapters.py:AdapterFusion] [prefix.py:PrefixAttention] [lora.py:LoRAFALinear]
  [lora.py:AdaLoRAModule] [adapters.py:OrthogonalLinear]. The LoRA-FA custom-VJP update casts A, B, `x`, the scaling,
  and the correction matrix to at least float32 (the hand-written cotangents need one dtype, and the corrected gradient
  divides by `scaling**2`), DoRA row norms and the initial magnitude are computed in at least float32 and returned in
  the magnitude dtype (so a wrapper is its base at initialization in bfloat16). DoRA divides magnitude by guarded norm
  in wide precision before scaling projected activations or merged weights. Unchanged rows reproduce the native
  low-precision dot and bias rounding while retaining adapter and magnitude gradients. Base-norm initialization stores
  the magnitude in the base dtype, so initial row norms must fit that dtype. Zero rows have a finite norm derivative.
  The OFT Cayley solve runs in at least float32 and is cast back to the skew dtype. `RandLoRALinear.delta_weight` and
  `FourierFTLinear.delta_weight` (whose inverse DFT runs in at least complex64, cast back to the coefficient dtype) keep
  the adapter's dtype, and `OrthogonalLinear.effective_weight` multiplies the base weight by the rotation without a
  cast, so it returns their promoted dtype (float32 for a bfloat16 skew over a float32 base); merges cast to the base
  weight dtype [lora.py:LoRAFALinear] [dora.py:DoRALinear] [dora.py:\_init_magnitude] [adapters.py:\_cayley]
  [lora.py:RandLoRALinear.delta_weight] [lora.py:FourierFTLinear.delta_weight]
  [adapters.py:OrthogonalLinear.effective_weight]
- When the base attention has `implementation == "cudnn"`, `PrefixAttention` calls `_fused_attention` instead of the
  float32-logit softmax path and rejects active attention dropout [prefix.py:PrefixAttention]
- Adapter linears, bottleneck `residual_scale`, AdaptFormer `scale`, and `ScaleShift` scale and shift are float32
  parameters; `BottleneckAdapter`, `AdaptFormerAdapter`, and `ScaleShift` cast their output back to the activation dtype
  [adapters.py:BottleneckAdapter] [adapters.py:AdaptFormerAdapter] [scale_shift.py:ScaleShift]
  [scale_shift.py:\_init_parameter]
- LoRA-FA with `custom_vjp=True` returns a zero gradient for A; `frozen_A` and `corrected_v3` define the B gradient
  [lora.py:\_lora_fa_update_corrected_bwd]
- Frozen arrays are declared with `meristax.core.parameters.buffer`: VeRA `vera_A`/`vera_B`, LoRA-FA
  `frozen_A`/`correction_matrix`, RandLoRA `random_A`/`random_B`, PiSSA `base_weight_delta`, OFT `unmerged_weight`, and
  AdaptFormer `scale` when `scale_trainable=False`. Trainability plans, `trainable_mask`, and `weight_decay_mask`
  exclude them. Those the forward pass reads get zero gradients: the VeRA and RandLoRA bases and a fixed AdaptFormer
  `scale` through `jax.lax.stop_gradient`, LoRA-FA `frozen_A` through it with `custom_vjp=False` and otherwise through a
  VJP that returns zero for it and `correction_matrix`. The forward pass never reads PiSSA `base_weight_delta` (saving,
  loading, and stripping do) or OFT `unmerged_weight` (only `unmerge` does) [vera.py:VeRALinear] [lora.py:LoRAFALinear]
  [lora.py:RandLoRALinear] [lora.py:LoRALinear] [adapters.py:OrthogonalLinear] [adapters.py:AdaptFormerAdapter]
- VeRA with `shared=True` reuses one basis pair across modules with the same rank, shape, dtype, and init
  [vera.py:\_shared_vera_bases]
- PiSSA with `freeze_residual` stores `-scaling * B0 @ A0` in `base_weight_delta`; `strip_lora` and the loader undo or
  reapply it [lora.py:\_pissa_prepare] [lora.py:strip_lora] [lora.py:load_lora_delta]
- Delta loading: `load_lora_delta` and `load_adapter_delta` raise `FineTuneBundleError` on a wrong `bundle.method`, on a
  non-empty `architecture_hash` that differs from the base model's (`check_architecture_hash`), on a missing entry field
  (`load_lora_delta` indexes every field its extractor writes), and (LoRA) on base weight or bias shape mismatch. The
  stored hash is computed on the stripped model [lora.py:load_lora_delta] [lora.py:extract_lora_delta]
  [lora.py:check_architecture_hash] [adapters.py:load_adapter_delta]
- Adapter banks: more than one active adapter requires `allow_multiple_active=True`; `missing_adapter_policy` is `error`
  or `ignore`; `add_adapter` raises `ValueError` for an empty name, parallel placement, a block already wrapped in
  `ParallelAdapterBlock`, duplicate names, and banks that already have fusion [adapters.py:\_normalize_active_adapter]
  [adapters.py:configure_adapter_bank] [adapters.py:add_adapter]
- Prefix tuning supports only attentions with `eqx.nn.Linear` `qkv` and `proj`, rejects targets other than
  `{attention.k, attention.v}` and `direct_kv=True`, and prepends an all-ones mask of width `num_prefix_tokens`. Rotary
  embedding is applied only to base tokens. Q, K and V come from the wrapped attention's own `_project_qkv` when it has
  one, so `PMDAttention` keeps its query and value biases and `MaskedKeyAttention` drops its key bias; other attentions
  project with `qkv` [prefix.py:\_validate_prefix_config] [prefix.py:\_is_supported_attention] [prefix.py:\_extend_mask]
  [prefix.py:PrefixAttention] [prefix.py:\_project_qkv]
- `PrefixConfig(depth="shallow")` wraps only the first supported attention [prefix.py:apply_prefixes].
  `PrefixAttention.state` is a float array leaf not declared as a buffer; `PrefixTunedModel` overwrites it from
  `prefixes` and `prefix_projections` on every `__call__` and `features()` [prefix.py:PrefixTunedModel]
  [prefix.py:\_sync_prefixes]
- Prompt tuning supports Meristax ViT-like models (a callable `features` with a `token_transform` parameter
  [prompts.py:\_is_meristax_vit_like]; insertion logic is shared in [prompts.py:\_prompt_layer_input]) and token models
  with `blocks` and either `token_embed` or `patch_embed` with `cls_token` (AST); `apply_prompts` and `features()` raise
  `ValueError` otherwise, so hierarchical backbones (FasterViT, MLLA, Vssd, PartialFormer, SHViT) and the Meristax
  `TextTransformerEncoder`/`CausalTextTransformer` (no `blocks`/`token_embed`) are rejected up front
  [prompts.py:\_check_supported_base]. Prompts are cast to the token dtype at use. `init="auto"` (the `PromptConfig`
  default, inherited by the VPT and P-Tuning v2 configs) resolves to `"vpt_xavier_uniform"` when the base's
  `patch_embed` has a `patch_size` and a `proj` (unwrapped through PEFT wrappers' `base`) with `in_channels` (ViT, AST),
  and to `"normal"` otherwise. `"vpt_xavier_uniform"` draws float32 `U(-v, v)`,
  `v = sqrt(6 / (in_channels * prod(patch_size) + dim))`, independently per layer (KMnP/vpt vit_prompt/vit.py:56-70 at
  4410440; VPT's 3 is its RGB patch conv's `in_channels`, so AST uses 1), and raises `ValueError` without a patch
  projection. `"normal"` draws float32 `N(0, init_std**2)`. `"from_embedding_if_available"` (the `SoftPromptConfig`
  default) copies `token_embed.weight` rows in the embedding dtype, with the same rows for every layer, and falls back
  to `normal` when there is no token embedding [prompts.py:PromptedModel] [prompts.py:\_init_prompts]
  [prompts.py:\_patch_fan_in] [prompts.py:\_prompt_from_embedding]
- `PromptedModel.__check_init__` raises `ValueError` unless a shallow or `share_across_layers` model holds one prompt
  and a deep one holds one prompt per transformer layer (counted as `_prompt_count`, chunks unrolled), as VPT-deep's
  `num_layers - 1` extra arrays plus the first (vit_prompt/vit.py:66-68). `load_delta` therefore rejects a stale prompt
  bundle, and `_prompt_for_layer` indexes prompts without clamping. `eqx.tree_at`, partitioning and unflattening do not
  rerun the check [prompts.py:PromptedModel.\_\_check_init\_\_] [prompts.py:\_uses_one_prompt]
- `PromptedModel.features()` returns the prompted tokens as the base's `features()` would: before the final norm on
  ViT-like bases (`features` with `token_transform`) and on AST-like bases with `forward_features`, after it on other
  token bases. An AST-like base, one with a callable `embed_tokens` plus `patch_embed` and `cls_token`, embeds through
  `embed_tokens(x, key=site_key(key, 1), inference=...)`; a text model's `embed_tokens` table is not taken for this
  stage [prompts.py:\_has_patch_embedding_stage]. The embedding runs in the base's mode, so prompts follow the embedding
  as in VPT; site 0 of the call key stays reserved for the head that `__call__` applies with the same key. Block chunks
  unroll into their blocks, so deep prompts are counted and replaced per transformer layer; a chunk with a positional
  embedding or downsampler raises `ValueError` (shared check: [prompts.py:\_check_chunk_runs_layer_by_layer]).
  `forward_features()` returns the whole normalized sequence, prompts included (VPT's encoder output), as an array for
  every base. `global_pool` is the base's `global_pool`, or `"token"` without one. `__call__` resolves it with
  `_prompted_readout_type` (`"mean"`/`"mean_patch"` → `"avg"`, `""` keeps every non-prompt token, any other readout
  outside `token`/`cls_patch_mean`/`avg`/`avgmax`/`max` raises `ValueError` rather than classify a readout the base
  never applies) and applies it to `forward_features()` at the prompt layout shared with
  `meristax.finetune.feature_extraction` (`_token_layout`, `_layout_readout_pool`): `token` reads the CLS token (which
  follows the prompts under `before_all`/`input`) and averages it with the distillation token when the base has one
  (AST); patch readouts never include registers or the distillation token, and include prompts only when
  `exclude_prompt_tokens_from_pool=False`. It then applies `base.head_norm` when present and `base.head` through
  `_apply_linear` with the call's `key` and `inference`, and raises `ValueError` when the base has no head; use
  `features()` or `forward_features()` for headless bases. Prompt dropout (also inside the ViT `token_transform`, which
  ignores the mode `features` passes it) and the head, which runs outside the base, follow the call's `inference`. The
  base's `features` (ViT-like) or `embed_tokens` and token-model blocks run in the mode `_base_inference` resolves from
  `config.base_mode`. `"inference"` forces `inference=True`, which turns off the base's dropout, drop-path, AST
  positional dropout and train-time RoPE coordinate shift, jitter and rescale. This follows VPT's `train()`, which keeps
  the frozen embeddings and encoder of its prompt transfer types (including prompt+bias) in eval mode (KMnP/vpt
  vit_prompt/vit.py:89-100, vit_models.py:108-111 at 4410440); VPT's end2end baseline builds no prompted encoder and
  trains it in train mode (vit_models.py:28-38,173-174). `"caller"` passes the call's flag. `"auto"` (default) picks
  `"inference"` only for a base with a `patch_embed` that holds no wrapper from merge.py's mergeable or unmergeable PEFT
  wrapper lists, and `"caller"` otherwise. Text bases follow the call because P-Tuning v2 (THUDM/P-tuning-v2
  model/sequence_classification.py:110-111,226-227 at b1520c9) and Lester et al.'s prompt tuning (T5 dropout 0.1) train
  against the frozen encoder in train mode. The mode is resolved at every call, so wrappers added after `apply_prompts`
  count. Base leaves that a `TrainableSpec` trains without a wrapper are invisible to the model, so `prepare_finetune`
  switches an `"auto"` prompted model to `"caller"` only when its plan trains the whole base (rules in
  [../EGM.md](../EGM.md)) [../surgery.py:\_run_fully_trained_prompt_bases_in_call_mode]. Keys are split in the call's
  mode, so prompt-dropout masks do not depend on `base_mode`. A frozen base needs no key, and inference hands
  `token_transform` no prompt key, so prompted-ViT inference stages no PRNG primitives [prompts.py:PromptedModel]
  [prompts.py:\_base_inference]
- `PromptedModel.intermediate_features(..., indices=None, n_last_blocks=None, apply_norm=False)` returns the outputs of
  the selected transformer layers (chunks unrolled, counted by `_num_layers`) with prompts in place. They are before any
  norm unless `apply_norm=True`, which maps `base.norm` over each output and raises `ValueError` if the base has none.
  On ViT each output is the tokens the next layer's `token_transform` receives, plus the final output, so a chunk with a
  non-identity `posemb` or a `downsample` raises `ValueError` [prompts.py:PromptedModel.intermediate_features]
  [prompts.py:\_meristax_vit_features] [prompts.py:\_check_chunk_runs_layer_by_layer] [prompts.py:\_holds_peft_wrappers]
  [prompts.py:\_simple_token_features] [prompts.py:\_token_layers] [../feature_extraction.py:\_layout_readout_pool]
  [../feature_extraction.py:\_prompted_readout_type]
- `PEFTConfig` must equal the set of config types registered by the parent package's serialization codecs, which is
  checked at import time [\_\_init\_\_.py:PEFTConfig] [../serialization.py:\_validate_codec_config_families]
- Accepted but currently unused: `VeRAConfig.seed_required`, `DoRAConfig.magnitude_axis`, `LoRAConfig.weight_layout`,
  `init` on `AdaLoRAConfig`, `LoRAFAConfig`, and `RandLoRAConfig`, `EVAInitializerConfig.svd` and `allocation`,
  `ParallelAdapterConfig.branch` and `fusion`, `AdaptFormerConfig.placement`, and `OrthogonalAdapterConfig.eps`.
  `PiSSAConfig.svd` and `niter` are only validated and recorded in metadata, and PiSSA always runs a full SVD. No
  `apply_*` reads `train_head` on `IA3Config`, `ScaleShiftConfig`, `PrefixConfig`, `PromptConfig`, or
  `AdaptFormerConfig`; `save_delta` reads it only when such a config is passed as `spec` with `base_model` (without
  `base_model` it rejects any `spec` that is not a `TrainableSpec`) [lora.py:AdaLoRAConfig] [vera.py:VeRAConfig]
  [dora.py:DoRAConfig] [ia3.py:IA3Config] [scale_shift.py:ScaleShiftConfig] [prefix.py:PrefixConfig]
  [prompts.py:PromptConfig] [adapters.py:AdaptFormerConfig] [../serialization.py:\_trainable_spec]
  [../serialization.py:\_require_base_for_unrepresented_trainables]

## Side Effects

- Randomness only from explicit keys passed to `apply_*`. Fixed `jr.PRNGKey(0)` (or a configured seed) is used for
  RandLoRA seeds, FourierFT without a key, PiSSA fallback, and placeholder construction during delta loading, where
  stored factors overwrite the random values [lora.py:RandLoRALinear] [lora.py:apply_fourierft]
  [lora.py:load_lora_delta] [adapters.py:\_bottleneck_from_state]
- Host transfers that are not jit-traceable: EVA rank allocation (`float(s[i] ** 2)`), VeRA key data stored in static
  fields, `merge_scale_shift` and `merge_peft` checking `bool(jnp.any(shift != 0))` for an eager shift into a bias-free
  base (a traced one is refused with `ValueError` before that check), and value hashing via `np.asarray` in
  `_compat.hash_inexact_pytree` [lora.py:\_eva_rank_allocation] [vera.py:\_key_data_tuple]
  [scale_shift.py:\_fold_scale_shift] [\_compat.py:hash_inexact_pytree]
- PiSSA and EVA catch any `Exception` from SVD initialization and fall back without a warning. PiSSA falls back only
  when `fallback_init == "kaiming_A_zero_B"` (otherwise it re-raises) and records the fallback in metadata
  [lora.py:\_pissa_prepare] [lora.py:\_eva_lora_A]
- No disk or network I/O; bundles are in-memory `FineTuneBundle` objects [lora.py:extract_lora_delta]
  [adapters.py:extract_adapter_delta]

## Verification

- Run:
  `devenv shell -- uv run pytest tests/finetune/test_lora.py tests/finetune/test_labels.py tests/finetune/test_pissa.py tests/finetune/test_rank_masked_lora.py tests/finetune/test_dora.py tests/finetune/test_adapters.py tests/finetune/test_ia3.py tests/finetune/test_vera.py tests/finetune/test_scale_shift.py tests/finetune/test_prefix.py tests/finetune/test_prompts.py tests/finetune/test_peft_methods.py tests/finetune/test_peft_invariants.py tests/finetune/test_peft_wrapper_mapping.py tests/finetune/test_peft_compatibility_primitives.py tests/finetune/test_masks.py -q`
