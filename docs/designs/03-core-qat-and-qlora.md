# Core Quantization: QAT, QLoRA/QDoRA/LoftQ, and Packed Safetensors Checkpoints

- **Author:** clementpoiret
- **Status:** Draft
- **Date:** 2026-12-11

______________________________________________________________________

## Overview

This specification integrates `lignax` (`v0.1.1`) into `meristax` (`v3.0.0`, JAX and Equinox multimodal models across
vision, language, audio, tabular, and time-series) and aligns Meristax's parameter metadata and fine-tuning plans with
`auxinax` (`v3.0.0`, Meristax's companion optimizer and training-step library). In `lignax`, `QSpec` describes a
quantization format and range rule, `QuantPlan` defines path and module targeting rules, `PlanManifest` records the
concrete per-path encodings extracted from a converted model, `QArray` stores frozen quantized tensors (`values`,
`scale`, optional `zero_point`, and optional second-level `global_scale`), and `FakeQuantized` pairs a trainable
floating-point master weight with a `LearnedQuantizer` or `StaticQuantizer` for quantization-aware training (QAT).
Throughout this document, `mxq` denotes `meristax.quantize` and `mxft` denotes `meristax.finetune`.

The design spans five connected surfaces:

- **Core dependency and stateless parameter metadata:** Adds `lignax>=0.1.1,<0.2.0` to Meristax's core dependencies
  while keeping top-level `import meristax` and pure-float `meristax.core` imports free of eager `lignax` loading.
  Delegates Lignax PyTree tag lookup lazily to `lignax.leaf_roles`, separates optimizer routing into five disjoint
  non-PEFT parameter families alongside parameter-efficient fine-tuning (PEFT) adapter groups, and adds scale-only QAT
  selection for EfficientQAT end-to-end quantizer-parameter tuning (E2E-QP).
- **Quantization-aware PEFT, QDoRA, LoftQ, accounting conservation, and lineage:** Introduces a physical-vs.-logical
  PyTree boundary in `meristax.core._quantize` so compatible PEFT methods operate over `QArray` and `FakeQuantized`
  weights. Adds host-to-device layer-streamed `mxq.apply_loftq` alternating quantization and singular-value
  decomposition (SVD) initialization, fails fast with `ValueError` on mathematically invalid operations (PiSSA
  initialization, quantized adapter folding, and model soups), enforces `TrainableReport` conservation
  (`trainable_params + sum(frozen_by_label.values()) == total_params`), and validates canonical sub-byte PyTree hashes
  and `ModelLineage.quantization_fingerprint` on adapter reload.
- **Per-layer weight-rematerialized forward resolution (`mxq.call_resolved`):** Keeps one canonical Equinox PyTree
  structure (`eqx.nn.Linear(weight=QArray)` and `FakeQuantized`) without refactoring modality forward loops, requiring
  two local introspection hooks in `meristax.vision`. Under `checkpoint=True`, ephemeral `eqx.tree_at` layer wrappers
  pair dynamic-array scheduling barriers with a single named-intermediate save contract so XLA materializes one
  projection weight at a time without hoisting forward dequantizations, persisting `(out, in)` adapter products
  (`OrthogonalLinear`), or recomputing base matmuls on QDoRA, while staying orthogonal to block-level activation
  checkpointing.
- **Pure-NumPy host-streamed packed `safetensors` checkpoints:** Extends the `format_version = 1` `config.json` and
  sharded `safetensors` format in [02-pretrained-weights.md](02-pretrained-weights.md) with an optional
  `config.json["quantization"]` metadata object (omitted on float checkpoints so float outputs stay byte-identical),
  64-byte aligned pure-NumPy host sub-byte `U8` packing, unpacking, and code-range validation (`lignax.packing`),
  path-aware `dtype=` compute casting, `strict=False` and `ignore_mismatched_head=True` support, and a class-marker
  guard in `save_model` rejecting quantized models with unmerged PEFT wrappers without importing `meristax.finetune`.
- **Three-function `meristax.quantize` (`mxq`) API:** Exports `weight_plan`, `call_resolved`, and `apply_loftq`
  uniformly across all five Meristax modalities, delegating pure-JAX 4-bit NormalFloat (NF4) presets, compute-dtype
  switching, dry-run plan audits, and physical byte accounting to `lignax v0.1.1`.

Three planned companion specifications build on this foundation without changing its PyTree or checkpoint contracts:
activation quantization sites and ONNX export (`04-activation-quantization-and-onnx.md`), calibration collectors and
cross-layer post-training quantization (PTQ, `05-calibration-and-ptq.md`), and low-precision hardware compute wrappers
(`06-low-precision-compute.md`).

## The Problem

Meristax currently assumes every model weight is a dense floating-point `jax.Array` stored directly on an Equinox module
field. Quantizing, running QAT on, or QLoRA-fine-tuning a Meristax model with `lignax` triggers five concrete failures:

- **Single-GPU memory wall on large multimodal backbones:** Meristax's largest shipped backbone, `dinov3_vit7b16` (6.71B
  linear parameters across 40 transformer blocks), requires 26.84 GB for FP32 weights (13.42 GB in BF16) plus 53.68 GB
  for FP32 AdamW optimizer moments—over 80.5 GB before activations. Engineers cannot fine-tune or initialize 7B models
  on a single 16–24 GB GPU without 4-bit QLoRA/QDoRA, host-to-GPU streamed LoftQ, or scale-only E2E-QP QAT, and cannot
  save or load compact 4-bit/8-bit checkpoints in Meristax's `safetensors` format.
- **Silent optimizer, weight-decay, and exponential moving average (EMA) corruption on wrapped weights:**
  `meristax.core.parameters` only reads dataclass field metadata declared on Meristax modules. Replacing `linear.weight`
  with `lignax.FakeQuantized` or `lignax.QArray` shifts array leaves down one or two path levels:
  - `QArray.scale` ends in `.scale`, which `meristax.core.tags` classifies as `"weight"`, making frozen quantization
    scales appear trainable and subject to weight decay.
  - Floating-point quantized payloads (`ml_dtypes.float8_e4m3fn`, `float8_e5m2`, `float8_e8m0fnu` microscaling scales)
    and `LearnedQuantizer.base_scale` satisfy `eqx.is_inexact_array`. As a result, `trainable_mask`,
    `weight_decay_mask`, `meristax.core.emamodel.update_ema_model`, and `meristax.finetune.regularization.mixout_tree`
    silently update, mix, or upcast frozen tensors.
  - Learned quantizer parameters (`LearnedQuantizer.raw_scale` for learned step-size quantization, LSQ, plus
    `raw_zero_point` for asymmetric LSQ+) receive weight decay unless tagged as no-decay. Sharing one optimizer group
    label between `raw_scale` and `raw_zero_point` causes group-tag intersection in `meristax.finetune.labels` to drop
    both `"quant.scale"` and `"quant.zero_point"` before `auxinax` compiles its routing rules, while grouping
    `FakeQuantized.weight` with unquantized float heads and embeddings prevents ParetoQ zero-decay rules from targeting
    only quantized latents.
- **Broken PEFT targeting, merge guards, parameter accounting, and adapter lineage:**
  - Module target discovery in `meristax.finetune.peft` and `meristax.finetune.surgery` infers owning modules by popping
    one path segment (`path[:-1]`) from inexact leaves ending in `("weight", "bias")`. On bias-free quantized linears
    (DINOv2/v3, SAM 3.1 trunk, VSSD, SwiGLU, TabPFN), `QArray.scale` ends in `"scale"` and is ignored, selecting zero
    modules; on `FakeQuantized` (`...weight.weight`), `path[:-1]` returns the `FakeQuantized` container instead of the
    owning `eqx.nn.Linear`.
  - Direct `.weight.{shape,dtype,ndim}` reads across PEFT modules (`lora`, `dora`, `ia3`, `vera`, `adapters`,
    `scale_shift`, `prefix`, `prompts`) and delta serialization fail on `QArray` and `FakeQuantized`. Meanwhile, DoRA's
    factored norm path upcasts the entire base weight matrix to FP32 during BF16 forward passes.
  - `PiSSAConfig` wraps its SVD initializer in a broad `try ... except Exception:` fallback that silently switches to
    Kaiming initialization on quantized weights; PEFT fold/unmerge routines and all 12 `meristax.finetune.merging` soup
    functions lack quantized `ValueError` guards (and raising `TypeError` instead of `ValueError` breaks
    `prepare_finetune`'s mergeability probe).
  - `count_params` (`eqx.is_array`) counts physical array leaves rather than logical quantized weights—over-counting
    unpacked `QArray` models by including scale and zero-point tensors—while `TrainableReport` (`eqx.is_inexact_array`)
    skips integer `QArray.values` (under-counting INT4/NF4 models by >98% at `g >= 64`), over-counts FP8
    `values + scale`, breaks `trainable_params + sum(frozen_by_label.values()) == total_params`, and omits quantization
    encodings from `TrainableReport.model_signature` and `plan_fingerprint`.
  - PyTree value hashing (`hash_inexact_pytree`, `encoder_array_digest`) skips integer `QArray.values` and static
    encodings. In `meristax.finetune.serialization`, `save_delta` omits `quantization_fingerprint` when
    `base_model=None`, bundle lineage consistency fails when codecs omit per-entry quantization metadata, bundle
    `mergeable` metadata stays `True` on quantized adapters, and `load_delta` runs codec application before validating
    the base checkpoint.
- **Unbounded dequantization memory, XLA hoisting, or activation-recomputation coupling during training:** Calling
  `lignax.resolve(model)` once before a `jax.grad` forward pass retains dequantized weights across all 40 blocks of
  `dinov3_vit7b16` until backward finishes (+13.42 GB in BF16 or +26.84 GB in FP32). Conversely, checkpointing entire
  transformer blocks couples weight dequantization to full intra-block activation recomputation (~33% extra matmul and
  attention FLOPs even when activations fit in device memory), double-checkpoints models that already enable
  `BlockChunk(checkpoint=True)` or `checkpoint_trunk=True`, and misses weights outside standard block tuples. Even with
  per-layer `jax.checkpoint`, JAX inlines the primal forward pass into the top-level JAXpr, allowing XLA to hoist
  parameter-only `dequantize(Q)` calls across all layers unless guarded by a scheduling barrier.
- **Device-staging hazards and missing packed quantized `safetensors` support:** `meristax.serialization` rejects
  non-array containers, enforces fixed `config.json` keys, casts every floating tensor to `dtype=` on load (corrupting
  FP8 payloads and FP32 scales), and cannot store sub-byte (`int2`/`int4`/`fp4`) arrays in `safetensors` without `U8`
  bit-packing. Using `lignax v0.1.0`'s JAX-device `pack_values` / `unpack_values` during `safetensors` I/O allocates 8x
  `int32` temporaries on GPU 0, breaks `device=cpu` and multi-GPU `NamedSharding`, and defeats `meristax._safetensors`'s
  64-byte aligned zero-copy CPU buffer adoption.

## Goals

- **Core packaging without import-time regression:**
  - Depend on `lignax>=0.1.1,<0.2.0` in `pyproject.toml` `[project.dependencies]`. Keep top-level `import meristax` and
    pure-float `meristax.core` imports free of eager `lignax` loading.
  - Preserve a strict one-way package import DAG: `meristax.serialization` never imports `meristax.finetune`,
    `meristax.finetune` never imports `meristax.quantize`, and `meristax.quantize` imports `meristax.finetune` helpers
    lazily inside functions.
- **Stateless lazy tagging, disjoint LLRD optimizer routing, and scale-only QAT:**
  - Delegate tag lookup for Lignax PyTree nodes lazily and race-free to `lignax.leaf_roles(node)` inside
    `meristax.core.parameters` without mutable global registries.
  - Emit `"quant.latent"` on `FakeQuantized.weight` (in `CANONICAL_TAGS` only, never in `DEFAULT_NO_DECAY_TAGS`),
    `"quant.scale"` and `"quant.zero_point"` on learned quantizer parameters (in both `CANONICAL_TAGS` and
    `DEFAULT_NO_DECAY_TAGS`), and `{"buffer", "quant.frozen"}` on all frozen quantization payloads (adding
    `"quant.frozen"` to `NEVER_TRAINABLE_TAGS` and gating `meristax.finetune.regularization.mixout_tree` on
    `trainable_mask`).
  - Route parameters into five disjoint, layer-wise learning-rate decay (LLRD)-safe non-PEFT families (`quant_scale`,
    `quant_zero_point`, `quant_latent`, unquantized float `weight`, and `bias`/`norm` `no_decay`) alongside PEFT adapter
    groups, prioritizing `"quant.scale"` and `"quant.zero_point"` ahead of PEFT tags so learned quantizer scales never
    lose their tags during group merging.
  - Ship `mxft.quant_scales_trainable_spec(*, train_head=False, train_norm=False, train_bias=False)` for EfficientQAT
    E2E-QP alongside orthogonal `TrainableSpec.train_quant_scales: bool = False` for hybrid PEFT + learned scales.
- **PEFT compatibility over quantized weights, QDoRA, single-GPU 7B LoftQ, accounting conservation, and lineage:**
  - Support all 13 PEFT methods (LoRA, RsLoRA, LoRA-FA, RandLoRA, FourierFT, AdaLoRA, DoRA/QDoRA, IA3, VeRA, ScaleShift,
    Orthogonal, Prefix, Prompt) plus surgical, head, norm, and BitFit tuning on bias-free and biased quantized backbones
    across all five modalities.
  - Support QDoRA with `compute_dtype`-aligned step-0 row-norm initialization, BF16 `preferred_element_type=jnp.float32`
    factored norm accumulation, and `DoRAConfig.norm_impl = "auto"` defaulting to `"factored"` on quantized bases and
    `"dense"` on float bases.
  - Ship host-to-device layer-streamed float32 `mxq.apply_loftq(..., num_iters=1, svd="lowrank" | "full", device=...)`
    (analytically ~5.1 GB peak GPU memory on 7B from CPU-loaded weights), verified against a reference fixture generated
    from `huggingface/peft` `loftq_init` and committed with implementation.
  - Fail fast with `ValueError` (never `TypeError`) on PiSSA initialization, quantized adapter merging/unmerging (while
    keeping the unmerge check inside `strip_lora` a no-op on unmerged wrappers and preserving 4D `Conv` / 1D norm
    ScaleShift merges), `merge_peft`, and all 12 `meristax.finetune.merging` routines so `prepare_finetune` sets
    `TrainableReport.mergeable = False`.
  - Preserve `eqx.is_array` semantics on non-quantized leaves in `meristax.utils.count_params`, maintain
    `trainable_params + sum(frozen_by_label.values()) == total_params` and quantization-aware `model_signature` /
    `plan_fingerprint` in `TrainableReport`, canonicalize sub-byte `QArray` values in PyTree hashing (keeping float
    digests byte-identical), and enforce `ModelLineage.quantization_fingerprint` unconditionally before adapter codec
    application in `load_delta` across all 8 `DeltaCodec`s covering 13 PEFT methods.
- **Per-layer weight rematerialization with two local `meristax.vision` introspection hooks:**
  - Ship `mxq.call_resolved(model, fn, *, key=None, partition_axes=None, checkpoint=False)` using ephemeral
    `eqx.tree_at` per-layer wrapping with dynamic-array scheduling barriers and a generic named-intermediate save policy
    when `checkpoint=True`. Preserve bit-identical stochastic QAT RNG draws against `checkpoint=False`, skip inside deep
    equilibrium (DEQ) `DEQBlock`/`DEQCell` fixed-point loops, and bound transient weight memory to one projection matrix
    (analytically ~0.05–0.13 GB on 7B BF16) while staying orthogonal to block activation checkpointing.
  - Guard direct unwrapped calls to `extract_features` and `AttentionPoolingProbe` with an actionable `TypeError` naming
    `mxq.call_resolved` while allowing probe wrappers inside `mxq.call_resolved(..., checkpoint=True)`. Trace quantized
    models directly in `meristax.utils.cost_analysis` without constant-folding weights, and render `mxq.call_resolved`
    usage snippets in quantized Hub model cards.
- **Pure-NumPy host-streamed packed `safetensors` checkpoints with byte-identical float output:**
  - Persist `QArray` models in `format_version = 1` `config.json` and sharded `safetensors` with optional
    `config.json["quantization"] = {"schema_version": 1, "weights": manifest.to_dict(), "fingerprint": manifest.fingerprint()}`
    (bound to every shard by existing `__metadata__["config_sha256"]`). Omit `"quantization"` on float checkpoints so
    float artifacts stay byte-identical to [02-pretrained-weights.md](02-pretrained-weights.md).
  - Pack and unpack sub-byte tensors one leaf at a time in 64-byte aligned pure-NumPy host buffers without staging onto
    GPU 0, validate narrow-integer, codebook, and widened sub-byte zero-point ranges across all bit widths (`2..16`) on
    host, and apply uniform replicated `NamedSharding` strictly to logical unpacked shapes.
  - Cast only unquantized float leaves while updating `QArray.compute_dtype` on `dtype=` loads (including kept leaves),
    support float and pre-quantized targets under `strict=False` and `ignore_mismatched_head=True`, expose
    `CheckpointInfo.quantization` (validating headers even when `model=None`), and reject unconverted `FakeQuantized`,
    0D sub-byte `QArray`, already-packed `QArray(packed=True)`, and quantized models holding unmerged PEFT wrappers in
    `save_model` without importing `meristax.finetune`.
- **Three-function `meristax.quantize` surface and offline CI verification:**
  - Export `apply_loftq`, `call_resolved`, and `weight_plan` from `meristax.quantize`, delegating Equinox-independent
    presets, plan audits, byte accounting, compute-dtype switching, host codecs, and prefix-aware resolution to
    `lignax v0.1.1`.
  - Run all quantization tests offline across the existing `finetune` and `other` CI shards (`tests/ci_shards.py`, \<4
    GB per `pytest-xdist` worker) and keep `docs/finetuning/` API reference synced.

## Non-Goals

- **Activation quantization sites and ONNX export:** Unfused XLA attention consolidation, named
  `StaticQuantizer`/`DynamicQuantizer` activation sites, `config.json["quantization"]["activations"]`, and `jax2onnx`
  ONNX Q/DQ export belong to planned spec `04-activation-quantization-and-onnx.md`.
- **Calibration collectors, mixed-precision allocation, and cross-layer PTQ:** Streaming calibration collectors
  (min-max, histogram, $H = X^\top X$, Fisher diagonal), Conv-BN folding, SmoothQuant, AWQ, RepQ-ViT, calibrated CLoQ
  QLoRA initialization, mixed-precision `TargetSpec` rule helpers, and model-side drivers for GPTQ / AdaRound / Fisher
  allocation belong to planned spec `05-calibration-and-ptq.md`.
- **Low-precision hardware compute wrappers:** Batched 2D token hooks, `QuantizedLinear` compute wrappers over Lignax
  `dot_general` (FP8, MXFP8, microscaling FP4 (MXFP4), and 4-bit floating-point two-level microscaling (NVFP4) with
  local inner-dimension Random Hadamard Transforms and unbiased stochastic backward rounding),
  `config.json["quantization"]["compute"]`, and delayed-scaling `amax` observers belong to planned spec
  `06-low-precision-compute.md`.
- **Excluded or parked quantization algorithms:** Cross-Layer Weight Equalization (CLE, requires piecewise-linear ReLU
  homogeneity and fails on GELU/SiLU backbones), full-graph residual-stream rotations (QuaRot, SpinQuant, OstQuant,
  FlatQuant, which do not commute with `LayerScale` and 2D rotary position embeddings (RoPE) in DINOv2/v3, SAM 3.1, and
  ConvNeXt), $\log_2$ ONNX softmax grids (no native ONNX Q/DQ operator), block-wise gradient ApiQ initialization (high
  calibration cost superseded by closed-form CLoQ and EfficientQAT), and autoregressive KV-cache quantization (Meristax
  currently ships no causal KV-cache decoder).
- **Legacy `.tar.lz4` / `.eqx` / `.npy` archive support:** Quantized checkpoint I/O targets strictly the `safetensors`
  format in [02-pretrained-weights.md](02-pretrained-weights.md).

## Open Questions

- **Question 1 (Resolved — Forward execution and rematerialization granularity):** Keep one canonical
  `eqx.nn.Linear(weight=QArray)` / `FakeQuantized` PyTree with per-layer rematerialized wrapping (dynamic-array
  scheduling barriers plus a single named-intermediate save policy) inside `mxq.call_resolved`. See
  [Technical Plan §4](#4-per-layer-weight-rematerialized-forward-resolution-mxqcall_resolved),
  [Alternative A](#alternative-a-zero-field-quantizedlinear--quantizedconv-subclasses-for-direct-modelx-calls), and
  [Alternative B](#alternative-b-per-block-blocks--layers--stages-rematerialization-or-contextvar-modality-hooks).
- **Question 2 (Resolved — Cross-library `lignax v0.1.1` boundary):** Upstream pure-NumPy host packing and code
  validation, NF4 presets, tree byte accounting, compute-dtype switching, prefix-aware resolution, and internal $O(1)$
  exact-path `Or` indexing into `lignax v0.1.1`, keeping `meristax.quantize` focused on Equinox integration
  (`weight_plan`, `call_resolved`, `apply_loftq`). See
  [Technical Plan §1](#1-cross-library-packaging-and-one-way-import-dag) and
  [Alternative E](#alternative-e-hosting-nf4_spec-model_nbytes-rule_from_target-and-preset-plan-wrappers-in-meristaxquantize).
- **Question 3 (Resolved — Scale-only E2E-QP selection):** Expose
  `mxft.quant_scales_trainable_spec(*, train_head=False, ...)` (mirroring `bitfit_trainable_spec`) plus orthogonal
  `TrainableSpec.train_quant_scales: bool = False`. See
  [Technical Plan §2 (Scale-Only E2E-QP Selection)](#scale-only-e2e-qp-selection-meristaxfinetuneconfig-meristaxfinetunemasks)
  and [Alternative F](#alternative-f-adding-modequant_scales-to-trainablemode).
- **Question 4 (Resolved — Quantized PEFT save contract):** Reject unmerged PEFT wrappers in `save_model` via
  `_is_peft_wrapper` class markers (without importing `meristax.finetune`) strictly when quantized nodes are present,
  saving quantized PEFT / LoftQ models as `(q_base via save_model after stripping adapters, adapter via save_delta)`.
  See [Technical Plan §5](#5-pure-numpy-host-streamed-packed-safetensors-checkpoints).
- **Question 5 (Resolved — `config.json` versioning):** Keep `format_version = 1` (Meristax `3.0.0` is unreleased); omit
  `"quantization"` on float checkpoints and validate it as an optional `dict` field when present. See
  [Technical Plan §5](#5-pure-numpy-host-streamed-packed-safetensors-checkpoints) and
  [Alternative J](#alternative-j-bumping-configjson-to-format_version--2).

## Critical User Journeys (CUJs)

### CUJ 1: 4-Bit Quantization-Aware Training (LSQ / LSQ+ / ParetoQ) with Disjoint Optimizer Routing

- **Given:** An engineer has a pretrained Meristax model (such as `dinov2_vits14_reg` or `convnext_tiny`) and wants to
  run 4-bit symmetric LSQ, asymmetric LSQ+, or zero-latent-decay ParetoQ QAT with `auxinax` (`v3.0.0`) and LLRD.
- **When:** The engineer builds `plan = mxq.weight_plan(model, spec)` using `lignax.presets.w4_per_channel` (LSQ) or an
  asymmetric `lignax.QSpec` with `symmetric=False` and `range=lignax.learned()` (LSQ+), wraps weights via
  `qat_model = lignax.prepare(model, plan, compute_dtype=jnp.bfloat16)`, prepares a `FineTunePlan` with
  `mxft.prepare_finetune(qat_model, ...)` and LLRD enabled, evaluates forward and loss passes inside
  `mxq.call_resolved(qat_model, lambda m: m(x, key=fwd_key), key=quant_key, checkpoint=True)`, and passes the plan to
  `auxinax`.
- **Then:**
  - `LearnedQuantizer.base_scale` lands in `plan.frozen` (`{"buffer", "quant.frozen"}`) and is skipped by optimizers,
    `update_ema_model`, and `mixout_tree`.
  - `raw_scale` and `raw_zero_point` land in separate LLRD-aware `quant_scale` and `quant_zero_point` `GroupSpec`
    buckets with `weight_decay=False`, retaining both tags across group merging.
  - `FakeQuantized.weight` lands in LLRD-aware `quant_latent` groups with default `weight_decay=True`, allowing Auxinax
    ParetoQ rules to zero decay strictly on quantized latents without touching float heads, embeddings, or norms.
  - After training, `lignax.convert(qat_model)` produces a checkpoint-ready `QArray` model.

### CUJ 2: Scale-Only End-to-End QAT (EfficientQAT E2E-QP) Without Sweeping Large Heads

- **Given:** A researcher has a `FakeQuantized` multi-component model such as `Sam3` (whose `detector.head` holds 20M+
  parameters tagged `"head"`) or `dinov3_vit7b16` (`g = 64` learned scales) and wants to tune only learned quantization
  scales and zero-points while keeping all latent weights frozen.
- **When:** The researcher calls `mxft.prepare_finetune(qat_model, trainable=mxft.quant_scales_trainable_spec())`.
- **Then:**
  - Only `"quant.scale"` and `"quant.zero_point"` leaves enter `plan.trainable` (`weight_decay=False`; analytically
    ~0.84 GB of FP32 AdamW moments for symmetric LSQ or ~1.68 GB for asymmetric LSQ+ on 7B instead of 53.68 GB).
  - `FakeQuantized.weight`, `LearnedQuantizer.base_scale`, and `Sam3.detector.head` remain in `plan.frozen`.
  - Opting in to head tuning is explicit via `quant_scales_trainable_spec(train_head=True)`.

### CUJ 3: Single-GPU 7B NF4 QLoRA / QDoRA Fine-Tuning with Per-Layer Weight Rematerialization

- **Given:** An engineer has a single 24 GB GPU and loads or quantizes `dinov3_vit7b16` (40 blocks, bias-free linears)
  into 4-bit NormalFloat (`lignax.presets.nf4`, block size 64, single-level FP32 scales, `compute_dtype=jnp.bfloat16`).
- **When:** The engineer applies `mxft.apply_lora` or `mxft.apply_dora` (where `DoRAConfig.norm_impl="auto"` selects
  `"factored"` automatically on quantized bases), prepares a fine-tuning plan with `mxft.prepare_finetune`, and
  evaluates training losses inside `mxq.call_resolved(peft_model, loss_fn, checkpoint=True)` (including when composed
  inside `mxft.LinearProbe` or `mxft.AttentionPoolingProbe`).
- **Then:**
  - Module target discovery matches all bias-free quantized linears across all 40 blocks.
  - QDoRA initializes `magnitude` from dequantized `compute_dtype` row norms (matching step-0 base outputs within
    floating-point rounding tolerance) and accumulates BF16 factored row norms in float32 without a full FP32 matrix
    copy.
  - `QArray` weights and scales stay frozen (`plan.frozen`, analytically ~3.77 GB in GPU memory); `TrainableReport`
    satisfies `trainable_params + sum(frozen_by_label.values()) == total_params` (~6.75B base + adapter) with
    `mergeable = False`.
  - Probe wrappers execute inside `call_resolved` without triggering `extract_features`'s unwrapped-quantized
    `TypeError`.
  - `checkpoint=True` materializes one projection weight at a time (analytically ~0.05–0.13 GB transient device memory)
    without XLA forward hoisting or base-matmul recomputation on QLoRA/QDoRA.

### CUJ 4: Single-GPU 7B Data-Free LoftQ Initialization and Reproducible Adapter Save/Reload

- **Given:** A researcher has a single 16–24 GB GPU, loads a 7B floating-point checkpoint into host CPU RAM via
  `meristax.from_pretrained(source, device=cpu_device)`, and wants quantization-error-minimizing LoftQ initialization
  (`num_iters=1` for a shared PTQ base, or `num_iters=5` for alternating low-bit recovery).
- **When:** The researcher calls
  `loftq_model = mxq.apply_loftq(float_model, plan, lora_config, num_iters=T, device=gpu_device, key=key)` (using
  randomized low-rank SVD by default, or `svd="full"` for deterministic small-model parity), fine-tunes the adapter,
  extracts `q_base = mxft.strip_lora(loftq_model)`, saves `q_base` with
  `meristax.serialization.save_model(path, q_base, model_config)` (required when `T >= 2`), and saves the adapter delta
  with `mxft.save_delta(..., base_model=q_base)` (or `base_model=None`).
- **Then:**
  - `apply_loftq` streams one matrix at a time onto `gpu_device` for float32 SVD and `lignax.quantize` (analytically
    ~5.1 GB peak GPU memory), moves all remaining unquantized leaves onto `gpu_device`, and wraps any
    `lora_config.target` linears left unquantized by `plan` as standard float `LoRALinear` layers.
  - Under `svd="full"`, quantized weights and effective deltas `s * B @ A` match the reference fixture generated from
    `huggingface/peft` `loftq_init` and committed with implementation (with raw `(A, B)` parity at `alpha == rank`).
  - The unmerge check inside `strip_lora` is a no-op on unmerged quantized wrappers, allowing `strip_lora` to remove the
    LoRA wrappers and return `q_base` without error.
  - `save_delta` records `ModelLineage.quantization_fingerprint` from the stripped base even when `base_model=None`;
    `mxft.load_delta` restores the adapter onto `q_base` (including across `lignax.with_compute_dtype(...)` changes or
    `from_pretrained(..., dtype=...)` when unquantized float leaves already have that dtype) and rejects float or
    differently quantized base checkpoints prior to codec application.

### CUJ 5: Host-Streamed Packed `safetensors` Save, Multi-GPU Sharded Reload, and `dtype=` Compute Casting

- **Given:** A maintainer or user holds a converted `QArray` model (NF4, INT4, FP8, MXFP4, or NVFP4, with or without
  `eqx.nn.State`).
- **When:** The user saves with `meristax.serialization.save_model(path, q_model, model_config)` (or uploads via
  `meristax.serialization.push_to_hub`), inspects with `meristax.serialization.inspect_checkpoint(path)` and
  `meristax.serialization.inspect_checkpoint(path, model=q_model)`, reloads with
  `meristax.from_pretrained(path, dtype=jnp.bfloat16, device=replicated_sharding)` (using a uniform replicated
  `NamedSharding` with `PartitionSpec()`) or
  `meristax.from_pretrained(path, num_classes=10, ignore_mismatched_head=True)`, and saves a standard float model to
  `float_path`.
- **Then:**
  - `save_model` writes `format_version = 1` `config.json` with `"quantization"` (while `float_path` omits
    `"quantization"` and stays byte-identical to float checkpoints) and packs sub-byte tensors in pure NumPy on host
    with zero extra device allocations.
  - `inspect_checkpoint` populates `CheckpointInfo.quantization`, cross-validates `PlanManifest` against packed shard
    headers and `CheckpointLimits` even when `model=None`, and matches packed wire headers against either a float or
    pre-quantized `QArray` model.
  - `from_pretrained` traces shapes via `eqx.filter_eval_shape`, enforces `CheckpointLimits` on unpacked dimensions and
    bytes, unpacks one leaf at a time into 64-byte aligned host buffers while validating trailing pad bits and format
    code ranges across all bit widths (`2..16`), places logical unpacked shapes directly onto `replicated_sharding`
    without staging onto GPU 0, casts only unquantized float leaves while setting `QArray.compute_dtype = "bfloat16"`,
    and re-initializes resized heads without casting kept `QArray` scales.

### CUJ 6: Fail-Fast Diagnostics on Incompatible Operations

- **Given:** A user holds a `QArray` model, a `QArray` + PEFT model, an already-packed `QArray(packed=True)` model, or
  an unconverted `FakeQuantized` model.
- **When:**
  - The user calls `mxft.extract_features(q_model, x)` or `AttentionPoolingProbe(q_model, ...)(x)` directly outside
    `mxq.call_resolved`.
  - The user passes `PiSSAConfig` (or `init="pissa"`) to `mxft.apply_lora`, calls `mxft.merge_peft`, any per-method
    merge (or unmerge on a merged wrapper), or any `meristax.finetune.merging` soup function, or calls `apply_loftq`
    with `key=None` when `svd="lowrank"` or `target \ plan` is non-empty.
  - The user passes `QArray(packed=True)` to `save_model`, `call_resolved`, `cost_analysis`, PEFT, or hashing, or calls
    `save_model` on unconverted `FakeQuantized`, a 0D sub-byte `QArray`, or a quantized model holding unmerged PEFT
    wrappers.
- **Then:**
  - Direct unwrapped `extract_features` and `AttentionPoolingProbe` calls raise an immediate `TypeError` naming
    `mxq.call_resolved`.
  - Every invalid initialization, merge, soup, packed-input, or checkpoint call raises a `ValueError` naming the
    supported workflow (`lignax.convert`, `lignax.unpack_tree`, `mxq.apply_loftq`, or `strip_lora` + `save_model` +
    `save_delta`).

## Technical Plan (Architecture)

End-to-end quantized training and deployment lifecycle:

```text
float model ─► mxq.weight_plan(model, spec) ─► lignax.QuantPlan
                    │
                    ├── QAT: lignax.prepare ─► FakeQuantized model ─► mxft.prepare_finetune ─► auxinax (5+1 groups)
                    │         └─ mxq.call_resolved(..., checkpoint=True) ─► lignax.convert ─► QArray (packed=False)
                    │
                    └── QLoRA / QDoRA / LoftQ:
                              lignax.convert / mxq.apply_loftq ─► PEFT over QArray ─► mxq.call_resolved(..., checkpoint=True)
                                        └─ mxft.strip_lora + meristax.serialization.save_model (host U8 pack) + mxft.save_delta
                                                    └─ meristax.from_pretrained (host U8 unpack) + mxft.load_delta
```

### 1. Cross-Library Packaging and One-Way Import DAG

The companion `lignax v0.1.1` point release (developed in `lignax`, testable locally via editable installs prior to PyPI
publication and `uv.lock` relocking) provides five Equinox-independent primitives (plus an internal $O(1)$ `Or`
exact-path index) to the shared quantization core:

1. `lignax.packing.pack_values_host`, `unpack_values_host`, and `validate_codes_host` (exported in `lignax.__all__`):
   pure-NumPy + `ml_dtypes` 8-bit lane codecs operating on `.view(np.uint8)` bit patterns with optional 64-byte output
   alignment, bit-identical to `lignax.pack_tree` / `unpack_tree` with zero JAX device calls. `validate_codes_host`
   accepts any `Format` ($O(1)$ no-op on `FloatFormat` and full-range integer dtypes) and fails closed (`ValueError`) on
   narrow `IntFormat` codes outside `[fmt.qmin, fmt.qmax]` across all bit widths (`2..16`) and on `CodebookFormat`
   indices outside `[0, len(fmt.levels) - 1]`. `unpack_values_host` validates zero trailing `pad_last` high bits and
   delegates to `validate_codes_host`.
1. `lignax.presets.nf4` and `lignax.presets.make_nf4(block_size=64, *, two_level_scale=False)`: 4-bit NormalFloat
   `QSpec` using single-level `float32` block scales (`two_level_scale=False`, `nf4` default) or a two-level
   `(Block(-1, block_size), "float8_e4m3fn") + (Tensor(), "float32")` scale hierarchy (`two_level_scale=True`).
1. `lignax.tree_nbytes(tree, *, packed=False) -> int`: physical byte accounting across mixed float, `QArray`, and
   `FakeQuantized` PyTrees.
1. `lignax.resolve(..., prefix: str = "")` and `lignax.Or` exact-path indexing: `resolve` prepends `prefix` to leaf
   paths when deriving stochastic keys so per-layer rematerialized wrappers call `lignax.resolve` directly, and
   `lignax.Or` pre-indexes exact literal `Pattern` children into an internal `frozenset[str]` (preserving
   `QuantPlan.to_dict()` JSON unchanged) so grouped `weight_plan` rules match in $O(1)$ per leaf.
1. `lignax.with_compute_dtype(tree, compute_dtype) -> Any`: switches `compute_dtype` on every `QArray` and
   `FakeQuantized` node in a PyTree without casting unquantized floating-point leaves (such as FP32 norms, embeddings,
   or heads).

`meristax` adds `"lignax>=0.1.1,<0.2.0"` to `[project.dependencies]` in `pyproject.toml`. Top-level `import meristax`
(unchanged; `meristax.quantize` is imported directly like `meristax.finetune`) and pure-float `meristax.core` imports
remain lazy and load neither `jax` nor `lignax`. Shared quantization inspection lives in `meristax.core._quantize`
(short-circuiting in $O(1)$ whenever `"lignax" not in sys.modules`), preserving a strict one-way import DAG where every
arrow `A ──► B` means *"A imports B"*:

```text
meristax.quantize (mxq: apply_loftq, call_resolved, weight_plan; imported directly like meristax.finetune)
  ├──(lazy)──► meristax.finetune.peft.{_common, lora}
  └──► meristax.core._quantize ──(lazy)──► lignax

meristax.finetune.{tags, labels, masks, selectors, inspection, surgery, regularization,
                   merging, serialization, feature_extraction, peft/*}
  └──► meristax.core.{parameters, tags, _quantize}          (NEVER imports quantize)

meristax.serialization / _safetensors / _hub / utils
  └──► meristax.core.{paths, tags, _quantize}               (NEVER imports finetune)

meristax.vision.{_encoder_identity, layers.attention, models.sam3.detector}
  └──► meristax.core._quantize                              (2 introspection hooks + digest)
```

### 2. Stateless Lazy Tag Delegation, Disjoint LLRD Groups, and Scale-Only QAT

Quantization parameter routing flows from stateless tag delegation in `meristax.core.parameters` into disjoint optimizer
groups in `meristax.finetune.labels` and scale-only selection in `meristax.finetune.masks`.

#### Stateless Lazy Tag Delegation (`meristax.core.parameters`, `meristax.core.tags`)

When resolving declared tags for a module field, `meristax.core.parameters` checks dataclass field metadata first. If
none is declared, it tests `type(node).__module__.startswith("lignax.")`—an $O(1)$ string prefix check that executes
zero `lignax` imports on pure-float models and is race-free because an instance of `lignax.*` cannot exist in memory
before `lignax` is imported. Matching nodes delegate to `lignax.leaf_roles(node).get(name)`:

| Lignax Node Class  | Child Field (`GetAttrKey`)                      | `lignax.leaf_roles`  | Emitted Meristax Tags        | `DEFAULT_NO_DECAY_TAGS`  | `NEVER_TRAINABLE_TAGS` | Optimizer / EMA Behavior                                                               |
| :----------------- | :---------------------------------------------- | :------------------- | :--------------------------- | :----------------------- | :--------------------- | :------------------------------------------------------------------------------------- |
| `FakeQuantized`    | `weight`                                        | `"latent_weight"`    | `{"quant.latent"}`           | No                       | No                     | Trainable master weight; decays by default, targetable by ParetoQ zero-decay rules.    |
| `LearnedQuantizer` | `raw_scale`                                     | `"quant.scale"`      | `{"quant.scale"}`            | Yes                      | No                     | Trainable step size; zero decay; routed to FP32 AdamW in `auxinax`.                    |
| `LearnedQuantizer` | `raw_zero_point`                                | `"quant.zero_point"` | `{"quant.zero_point"}`       | Yes                      | No                     | Trainable offset (LSQ+); zero decay; separate group from `raw_scale`.                  |
| `LearnedQuantizer` | `base_scale`                                    | `"quant.frozen"`     | `{"buffer", "quant.frozen"}` | No (excluded via buffer) | Yes                    | Frozen calibration anchor; skipped by optimizers, EMA, and `mixout_tree`.              |
| `StaticQuantizer`  | `scale`, `zero_point`, `global_scale`           | `"quant.frozen"`     | `{"buffer", "quant.frozen"}` | No (excluded via buffer) | Yes                    | Frozen PTQ scales; skipped by optimizers, EMA, and `mixout_tree`.                      |
| `QArray`           | `values`, `scale`, `zero_point`, `global_scale` | `"quant.frozen"`     | `{"buffer", "quant.frozen"}` | No (excluded via buffer) | Yes                    | Frozen quantized payload and scales (INT/NF4/FP4/FP8); never updated or upcast by EMA. |
| `DynamicQuantizer` | *(none)*                                        | `{}`                 | `{}`                         | N/A                      | N/A                    | Stateless; no dynamic leaves.                                                          |

- `meristax.core.tags.CANONICAL_TAGS` adds `"quant.latent"`, `"quant.scale"`, `"quant.zero_point"`, and
  `"quant.frozen"`.
- `meristax.core.parameters.DEFAULT_NO_DECAY_TAGS` adds strictly `"quant.scale"` and `"quant.zero_point"` (never
  `"quant.latent"`).
- `meristax.finetune.masks.NEVER_TRAINABLE_TAGS` adds `"quant.frozen"` alongside `"peft.metadata"` and `"buffer"`.
  Consequently, `LoRAConfig(train_base=True)` over a `QArray` base keeps quantized weights frozen and unfreezes only
  floating biases if present.
- `meristax.core.parameters` and `meristax.finetune.tags` evaluate custom taggers on the logical owner slot
  `(owning_module_path, field_name)` alongside physical child paths so exact-path custom `"head"` and `"buffer"` taggers
  apply consistently to quantized weights and their quantizer leaves.
- Because `lignax.leaf_roles(node)` checks each non-`None` child independently and JAX PyTree traversals visit only
  non-`None` leaves, tag lookup remains exact on `eqx.partition`-split trees as well as full models.

`meristax.core.emamodel.update_ema_model` requires no modification because it already skips every leaf carrying the
`"buffer"` tag via `meristax.core.parameters.buffer_mask`. By contrast, `meristax.finetune.regularization.mixout_tree`
currently checks only `eqx.is_inexact_array` and is updated to gate updates on `trainable_mask` so frozen FP8 `QArray`
leaves and `LearnedQuantizer.base_scale` are never promoted or mixed.

#### Disjoint LLRD-Safe Optimizer Groups (`meristax.finetune.tags`, `meristax.finetune.labels`)

- **Role precedence (`meristax.finetune.tags`):** In `infer_role`, prioritize `"quant.scale"` and `"quant.zero_point"`
  **first** (ahead of PEFT adapter tags so quantizer scales inside manually quantized PEFT modules such as
  `BottleneckAdapter` or `PrefixProjection` never route into PEFT groups), followed by PEFT adapter tags, then standard
  structural roles (`"head"`, `"attention.*"`, `"mlp.*"`, `"norm"`, `"embedding.*"`, `"block"`), with `"quant.latent"`
  as the final fallback before `""`. Keeping structural roles ahead of `"quant.latent"` in `infer_role` ensures frozen
  `FakeQuantized` weights in E2E-QP report the same granular structural `frozen_by_label` buckets as `QArray` weights,
  while `auxinax.finetune.compile_groups` still matches `"quant.latent"` via `GroupSpec.tags`. Head learning-rate
  scaling and LLRD multipliers depend on structural location labels (`head`, `stem`, `block{i}`), not on the inferred
  role string.
- **Disjoint group labels (`meristax.finetune.labels`):** When labeling all leaves without an explicit trainable path
  set, exclude `"quant.frozen"` alongside `"buffer"`. In `_label_base`, route `"quant.scale"` and `"quant.zero_point"`
  **before** `_peft_label(info)` (collapsing to a single group under uniform learning rates and appending location
  suffixes whenever LLRD or head/backbone LR multipliers are active), prefix `"quant.latent"` on quantized PEFT leaves
  (`quant_latent_<peft_label>`), and partition non-PEFT base labels into **five disjoint parameter families**—
  `quant_scale`, `quant_zero_point`, `quant_latent` (always keeping its structural location suffix for block-depth
  LLRD), unquantized float `weight`, and `bias`/`norm` `no_decay`. Because group merging intersects tags across all
  leaves sharing a label, keeping these families disjoint guarantees `"quant.scale"`, `"quant.zero_point"`, and
  `"quant.latent"` survive intact into `auxinax.finetune.compile_groups`.

#### Scale-Only E2E-QP Selection (`meristax.finetune.config`, `meristax.finetune.masks`)

- `TrainableSpec` adds `train_quant_scales: bool = False`. Whenever `spec.mode not in {"full", "frozen"}` and
  `train_quant_scales` is `True`, trainable path selection unions all `"quant.scale"` and `"quant.zero_point"` leaves
  (supporting hybrid `TrainableSpec(mode="peft", train_quant_scales=True)`), and `meristax.finetune.serialization`
  persists and validates `train_quant_scales` when checking unrepresented trainable leaves.
- `meristax.finetune` exports
  `quant_scales_trainable_spec(*, train_head=False, train_norm=False, train_bias=False) -> TrainableSpec` (mirroring
  `bitfit_trainable_spec` in `meristax.finetune.peft.bitfit`), returning a `"surgical"` spec targeting
  `TargetSpec(tags_any=("quant.scale", "quant.zero_point"))` with `train_head=False` by default so large task heads are
  not swept into scale-only QAT unless requested.

### 3. Two-Level Physical vs. Logical PEFT, QDoRA, LoftQ, Accounting, and Lineage

Replacing a dense weight tensor with `QArray` or `FakeQuantized` introduces one or two child levels beneath `.weight`.
Meristax separates **physical** leaf operations from **logical** module-slot operations across
`meristax.core._quantize`:

```text
eqx.nn.Linear at path P = ("blocks", 0, "blocks", 0, "attn", "qkv")
  └── .weight  ──► QArray(values=u4(3D, D), scale=f32(3D, D//64))
                   ├── Physical leaves (eqx.partition, masks, labels, ParameterReport, safetensors):
                   │     (*P, "weight", "values")  tags={"buffer", "quant.frozen", ...}
                   │     (*P, "weight", "scale")   tags={"buffer", "quant.frozen", ...}
                   └── Logical slot (target discovery, surgery, count_params, hashing):
                         (*P, "weight") -> owning module P, shape=(3D, D), dtype=compute_dtype
```

#### Logical Module Discovery and Weight Accessors (`meristax.finetune.peft`, `meristax.finetune.surgery`)

1. **Logical owner resolution:** Every `QArray` stores a floating `scale` leaf (all `lignax` scale dtypes, including
   `float8_e8m0fnu` for MXFP4, satisfy `eqx.is_inexact_array`), and every `FakeQuantized` stores a floating master
   `weight` leaf, so both already appear in parameter-info iteration. Mapping physical leaf paths back to their logical
   owning slot walks up through an enclosing `QArray` or `FakeQuantized` stored directly on an owner attribute
   (`"weight"`, `"bias"`, `"scale"`) to yield `(P, attr_name)`. In `meristax.finetune.selectors`, `TargetSpec`
   `include`/`exclude` globs match `"quant.frozen"` child leaves strictly against their logical slot path
   `(*P, attr_name)` (so patterns such as `exclude=("*.scale",)` target `LayerScale` without accidentally excluding
   INT4/NF4 `QArray.scale` linears), while non-frozen QAT leaves match against either physical or logical slot paths.
   PEFT writability checks reject `"buffer"`-tagged slots only when the slot value is a module-declared constant buffer
   rather than a `QArray` or `FakeQuantized` weight container.
1. **Centralized weight helpers and PEFT class markers:**
   - Linear/convolution weight inspection helpers (`is_linear_like`, `linear_weight_shape`, `linear_weight_dtype`, and
     `require_dense_linear_weight` raising `ValueError` on `QArray`/`FakeQuantized`) replace direct
     `.weight.{shape,dtype,ndim}` assumptions across all PEFT modules—specifically `lora`, `dora`, `ia3`, `vera`,
     `adapters`, `scale_shift` (including quantized `eqx.nn.Conv` output-dimension inference), `prefix` (prefix dtype
     initialization from `qkv.weight`), `prompts` (`token_embed` dimension inference and row sampling via
     dequantization), and `meristax.finetune.serialization`.
   - Every PEFT wrapper class declares `_is_peft_wrapper: ClassVar[bool] = True` so `meristax.serialization.save_model`
     detects unmerged wrappers on quantized models without importing `meristax.finetune`. (Meristax already declares
     `_reads_base_weight: ClassVar[bool] = True` on `DoRALinear` and `OrthogonalLinear` to identify wrappers whose
     forward pass reads `self.base.weight` directly rather than calling `self.base(x)`.)

#### QDoRA Numerics and Auto-Factored Defaults (`meristax.finetune.peft.dora`)

- `DoRAConfig.norm_impl` widens to `Literal["auto", "dense", "factored"] = "auto"`. Inside `apply_dora`, `"auto"`
  resolves to `"dense"` on float weights (preserving existing float behavior and bundle metadata) and `"factored"`
  automatically on `QArray` and `FakeQuantized` weights, while `DoRALinear.norm_impl` continues to store the concrete
  `"dense" | "factored"` string.
- Magnitude initialization materializes `QArray` (`dequantize()`) or `FakeQuantized` (evaluating with deterministic
  `"nearest"` rounding when the quantizer uses `rounding="stochastic"`, avoiding key errors during `apply_dora`),
  computes row L2 norms in `float32`, and casts to `linear_weight_dtype(base)` (`compute_dtype`) for step-0 output
  parity within floating-point rounding tolerance.
- Factored row norms keep `(out, in)` base weights in their working dtype (avoiding full-matrix FP32 upcasting while
  casting the smaller `(r, in)` `lora_A` factor to match `weight.dtype` and accumulating reductions in at least
  `float32`, preserving `float64` when enabled). `DoRALinear` tags its small scalar/activation intermediates
  (`projected` on both standard and dropout paths, `base_cross`, and `base_sq`) with the shared rematerialization save
  tag (`REMAT_SAVE_NAME`) defined in `meristax.core._quantize`.

#### Host-to-Device Layer-Streamed LoftQ (`meristax.quantize.apply_loftq`)

```python
Placement = jax.Device | jax.sharding.Sharding | None
Tagger = Callable[[Path, Any], Iterable[str]]

def apply_loftq[M: eqx.Module](
    model: M,
    plan: lignax.QuantPlan,
    lora_config: LoRAConfig,
    *,
    num_iters: int = 1,
    svd: Literal["lowrank", "full"] = "lowrank",
    compute_dtype: DTypeLike | None = None,
    device: Placement = None,
    key: PRNGKeyArray | None = None,
    tagger: Tagger | None = None,
) -> M: ...
```

- **Validation:** Fails fast upfront with `ValueError` on `num_iters < 1`, `lora_config.rank < 1`, invalid `svd`, any
  config whose exact type is not in `{LoRAConfig, RsLoRAConfig}` or whose `init != "kaiming_A_zero_B"` (rejecting
  `PiSSAConfig`, `AdaLoRAConfig`, `LoRAFAConfig`, `RandLoRAConfig`, `StaticRankMaskedLoRAConfig`, and `init="pissa"`),
  `lora_config.alpha <= 0`, `lora_config.rank > min(out_features, in_features)` on any matched layer, `key is None`
  whenever `svd == "lowrank"` **or** $\text{target} \setminus \text{plan}$ is non-empty, models already holding
  `QArray`/`FakeQuantized` leaves or `_is_peft_wrapper` modules, matched `QSpec`s using non-dynamic ranges (`Fixed` or
  `Learned`) or non-`"nearest"` rounding, and plans whose intersection $\text{target} \cap \text{plan}$ is empty; raises
  `TypeError` on non-linear modules matched in $\text{target} \cap \text{plan}$ or $\text{target} \setminus \text{plan}$
  (matching `apply_lora`).
- **Four-partition host-to-device streaming:** Callers may load `model` onto host CPU
  (`from_pretrained(..., device=cpu)`) and pass `device=gpu` (when `device is None`, leaves remain on their existing
  devices; when `compute_dtype is None`, each linear preserves its float dtype, and initialized `lora_A`/`lora_B` use
  that `compute_dtype`):
  1. **$\text{target} \cap \text{plan}$ (LoftQ alternating initialization):** Transfers one weight matrix
     $W_{\text{phys}}$ at a time onto `device` and resolves `projection_segments` row masks prior to the loop. Runs
     $T = \text{num\_iters}$ steps in `float32` keeping quantization in physical layout:
     $\Delta_{\text{phys}} = (s B_{t-1} A_{t-1})^\top$ when `fan_in_fan_out=True` else $s B_{t-1} A_{t-1}$,
     $Q_t = \text{lignax.quantize}(W_{\text{phys}} - \Delta_{\text{phys}}, \text{spec}, \text{compute\_dtype}=\text{eff\_cd})$,
     logical `(out_features, in_features)` residual $R_t = (W_{\text{phys}} - \text{dequantize}(Q_t))^\top$ when
     `fan_in_fan_out=True` else $W_{\text{phys}} - \text{dequantize}(Q_t)$ with unselected segment rows zeroed, rank-$r$
     SVD $U_r \Sigma_r V_r^\top \approx R_t$ (key-seeded randomized subspace iteration for `svd="lowrank"`, or exact
     `jnp.linalg.svd` for `svd="full"`), and symmetric scaling split $B_t = (U_r \sqrt{\Sigma_r}) / \sqrt{s}$,
     $A_t = (\sqrt{\Sigma_r} V_r^\top) / \sqrt{s}$ where $s = \alpha / r$ (or $\alpha / \sqrt{r}$ for `RsLoRAConfig`),
     zeroing unselected rows of $B_t$ at every iteration. Effective deltas $s B_t A_t$ and quantized weights match
     `huggingface/peft` `loftq_init` for arbitrary $\alpha > 0$ (with raw `(A, B)` parity at $\alpha = r$, where
     $s = 1$). Delegates `LoRALinear` / `LoRAMergedLinear` wrapping to `meristax.finetune.peft.lora`'s shared builder on
     `device` and drops the dense float temporary (analytically ~5.1 GB peak GPU memory on 7B).
  1. **$\text{plan} \setminus \text{target}$ (quantized without LoRA):** Quantizes one matrix at a time onto `device`
     via `lignax.quantize` with effective `compute_dtype`.
  1. **$\text{target} \setminus \text{plan}$ (LoRA targets skipped by `plan`):** Wraps in standard float `LoRALinear`
     (`kaiming_A_zero_B`, preserving step-0 float outputs) on `device`.
  1. **Remaining unquantized leaves (embeddings, norms, biases, heads, index buffers):** Places every remaining array
     leaf onto `device` when `device is not None` so the returned model lives on a single coherent placement.

#### Centralized Fail-Fast `ValueError` Guards (`meristax.finetune.peft`, `meristax.finetune.merging`)

- **PiSSA initialization:** Checks the base weight with `require_dense_linear_weight` before entering the SVD `try:`
  fallback block, raising `ValueError` naming `meristax.quantize.apply_loftq`.
- **PEFT fold and unmerge:** Centralized in `meristax.finetune.peft._common.require_linear_base` across all linear PEFT
  wrappers (`LoRA`, `LoRA-FA`, `RandLoRA`, `FourierFT`, `AdaLoRA`, `DoRA`, `IA3`, `VeRA`, `OrthogonalLinear`). Invoked
  on `merge` and on additive `unmerge` **strictly when `module.merged` is `True`**, so the unmerge check inside
  `strip_lora` and bundle stripping is a no-op on unmerged quantized wrappers and stripping removes the wrapper without
  error. `ScaleShift` folding uses a rank-agnostic `is_quantized_weight(weight)` check so 4D `Conv` and 1D norm
  ScaleShift merges remain functional on dense modules.
- **Model soups and task vectors (`meristax.finetune.merging`):** All 12 public routines reject quantized inputs at
  entry with `ValueError`.

#### Parameter Accounting Conservation, Canonical Hashing, and Bundle Lineage (`meristax.utils`, `meristax.finetune`)

- **`count_params` and `TrainableReport` conservation:**
  - Logical counting preserves `eqx.is_array` filtering on plain arrays inside `meristax.utils.count_params` (keeping
    existing float counts including integer buffers such as `FourierFT.frequency_indices`) and `eqx.is_inexact_array`
    filtering inside `meristax.finetune.serialization`. Each `QArray` counts `math.prod(q.logical_shape)` once, and each
    `FakeQuantized` counts `fq.weight.size` plus any learned `raw_scale` / `raw_zero_point` leaf sizes (`0` for
    `StaticQuantizer` and `LearnedQuantizer.base_scale`).
  - In `meristax.finetune.inspection.make_trainable_report`, `parameters` remains 1-to-1 with physical inexact leaves so
    `meristax.finetune.inspection.validate_plan` partition checks pass unchanged (note that
    `sum(math.prod(p.shape) for p in report.parameters) != report.total_params` on `QArray` models because `parameters`
    tracks physical inexact leaves while `total_params` counts logical weights). Meanwhile, `frozen_by_label` credits
    each `QArray`'s `math.prod(q.logical_shape)` once to its frozen role bucket and `0` to `QArray` auxiliary/scale
    leaves and frozen `FakeQuantized` calibration scales, guaranteeing
    `trainable_params + sum(frozen_by_label.values()) == total_params` across float, FP8, QAT, and INT4/NF4 models.
- **Four-state quantization fingerprinting (`extract_quantization_fingerprint`):**
  - `extract_quantization_fingerprint(model, *, include_compute_dtype: bool = False) -> str | None` returns `None` for
    dense float models and otherwise computes a SHA-256 over sorted per-path entries tagged explicitly by
    `"kind": "qarray"` vs. `"kind": "fake_quantized"` (handling float, `QArray`-only, `FakeQuantized`-only, and mixed
    trees uniformly without invoking `QArray`-only `lignax.extract_manifest` on `FakeQuantized`).
  - `make_trainable_report` passes `include_compute_dtype=True` and folds the non-`None` fingerprint into both
    `model_signature` and `plan_fingerprint` (omitted when `None` so float fingerprints stay byte-identical), letting
    `meristax.finetune.inspection.validate_plan(..., expected_fingerprint=...)` distinguish INT4, NF4, INT8, FP8, and
    compute-dtype changes.
- **Canonical PyTree hashing (`hash_inexact_pytree`, `encoder_array_digest`):** Traverses with
  `is_leaf=is_quantized_weight`, leaving plain arrays on their exact existing byte path.
  - Both `QArray` (rejecting `packed=True` with `ValueError`) and `FakeQuantized` encode canonical metadata plus
    length-prefixed host array bytes extracted through Meristax's shared non-caching host reader (preventing GPU
    host-copy cache leaks during `save_delta`/`load_delta`). Sub-byte `ml_dtypes` payloads (including 0D scalar
    `zero_point` leaves) mask unused upper bits directly on host `uint8` views so unused bits never drift across
    devices.
  - Both records omit runtime `compute_dtype`, so `architecture_hash` and `base_value_hash` remain invariant across
    `lignax.with_compute_dtype(...)` (or `from_pretrained(..., dtype=...)` when unquantized float leaves already have
    that dtype), while recasting unquantized float leaves via `from_pretrained(..., dtype=...)` intentionally updates
    base hashes as on float checkpoints.
- **Bundle lineage and metadata (`meristax.finetune.serialization`):**
  - `save_delta` computes
    `ModelLineage.quantization_fingerprint = extract_quantization_fingerprint(metadata_base, include_compute_dtype=False)`
    as the single authoritative source from the stripped base model (working identically when `base_model=None` or
    explicit), sets bundle `mergeable` metadata to `False` whenever the stripped base holds quantized weights, accounts
    for all `QArray` children (`values`, `scale`, `zero_point`, `global_scale`) in bundle dtype summaries, and includes
    integer `QArray.values` and `QArray.zero_point` in unselected-change validation.
  - `load_delta` validates
    `bundle.lineage.quantization_fingerprint == extract_quantization_fingerprint(base_model, include_compute_dtype=False)`
    **unconditionally prior to applying the adapter codec** across all 8 `DeltaCodec`s covering 13 PEFT methods.

### 4. Per-Layer Weight-Rematerialized Forward Resolution (`mxq.call_resolved`)

```python
def call_resolved[M: eqx.Module, R](
    model: M,
    fn: Callable[[M], R],
    *,
    key: PRNGKeyArray | None = None,
    partition_axes: tuple[str, ...] | Callable[[str, Any], tuple[str, ...]] | None = None,
    checkpoint: bool = False,
) -> R: ...
```

`partition_axes` forwards directly to `lignax.resolve` so sharded stochastic QAT folds device mesh axes per leaf and
keeps tensor-parallel replicas bit-identical. On a pure-float model with no quantized nodes, `call_resolved` executes
`fn(model)` directly with no rewriting. Any already-packed `QArray(packed=True)` fails fast with `ValueError`.

```text
call_resolved(model, fn, key=quant_key, partition_axes=..., checkpoint=...)
   │
   ├── no quantized leaves ──► fn(model)
   ├── checkpoint=False    ──► fn(lignax.resolve(model, key=key, partition_axes=partition_axes))
   │
   └── checkpoint=True
         │
         ├── 1. Collect quantized callable projection paths (stop recursion inside DEQBlock / DEQCell):
         │      - If an enclosing wrapper declares _reads_base_weight = True (DoRALinear,
         │        OrthogonalLinear) and holds a quantized descendant, select that wrapper;
         │      - Otherwise select every eqx.nn.Linear / eqx.nn.Conv holding a QArray
         │        or FakeQuantized child.
         │
         ├── 2. Resolve only quantized leaves outside those selected projection prefixes once at their
         │      root paths via lignax.resolve (covering DEQBlock/DEQCell internals, direct-indexed
         │      eqx.nn.Embedding weights, and bare parameter arrays).
         │
         ├── 3. Ephemerally replace each selected projection node at root path prefix (encoded via
         │      Lignax's canonical path encoder) with _ResolvedLayer:
         │      - Partitions dynamic array leaves from static arguments (keeping Python bool inference
         │        static), runs jax.checkpoint with policy save_only_these_names(REMAT_SAVE_NAME),
         │        applies jax.lax.optimization_barrier strictly to dynamic arrays, and calls
         │        lignax.resolve(layer, key=quant_key, partition_axes=partition_axes, prefix=prefix).
         │
         └── 4. Execute fn(temp_model); reverse-mode autodiff flows back to unmodified model.
```

Key architectural properties:

- **Preventing XLA forward hoisting and base-matmul recomputation:** Because `jax.checkpoint` inlines the primal forward
  pass into the top-level JAXpr, XLA's scheduler otherwise hoists parameter-only `dequantize(Q)` calls across all layers
  to the start of the step. Tying dynamic array inputs through `jax.lax.optimization_barrier` (after partitioning out
  static Python arguments such as `inference: bool`) pins weight materialization to layer execution (verified in
  pre-implementation CPU XLA `temp_size_in_bytes` prototype traces on 16 `2048x2048` BF16/4-bit layers, unbatched QLoRA
  `r=16`: `273.0 MB -> 29.6 MB`). Pairing that barrier uniformly with a single shared rematerialization save contract
  (`REMAT_SAVE_NAME = "meristax.remat_save"` in `meristax.core._quantize`) decouples `meristax.quantize` from adapter
  internals while saving explicitly tagged small intermediates (`DoRALinear`'s `projected`, `base_cross`, and `base_sq`)
  and discarding every `(out, in)` dequantized, fake-quantized, or adapter-transformed matrix across `Linear`, `Conv`,
  `DoRALinear`, `OrthogonalLinear`, and any future `_reads_base_weight` wrapper (verified in pre-implementation CPU XLA
  `temp_size_in_bytes` and `cost_analysis()` prototype traces on 16 `2048x2048` BF16/4-bit layers, `r=16`, `batch=4`,
  `seq=32` vmapped QDoRA: `468.2 MB -> 84.3 MB` on `exact` and `67.8 MB` on `detached` at `+1.2%` / `+0.4%`
  dequantize-only FLOPs, vs. `94.2 MB` / `75.4 MB` under `dots_saveable` and `+51.0%` FLOPs under `nothing_saveable`).
  `OrthogonalLinear` recomputes its Cayley solve and `weight @ R` product in backward under `checkpoint=True` without
  modifying float numerical behavior. Users who also need activation checkpointing enable `BlockChunk(checkpoint=True)`
  or `encode_image(..., checkpoint_trunk=True)` orthogonally without double checkpointing.
- **RNG parity, `vmap` purity, and DEQ safety:**
  - Calling `lignax.resolve(..., prefix=self.prefix)` with each wrapper's full root path (encoded with Lignax's path
    encoder) yields bit-identical stochastic QAT draws between `checkpoint=False` and `checkpoint=True`.
  - Partitioning `quant_key` alongside dynamic layer arrays keeps `call_resolved` compatible with `jax.vmap` without
    closed-over tracer leaks.
  - Stopping wrapper recursion at `DEQBlock`/`DEQCell` (located in `meristax.core.implicit`—already inside `core`,
    respecting the DAG) resolves DEQ weights once outside fixed-point `lax.while_loop` solvers so implicit
    differentiation remains valid.
- **Wrapper-aware introspection and utilities:**
  - `_ResolvedLayer` delegates `_needs_key` (forwarding `(key, inference)` to wrappers with active dropout such as
    `DoRALinear`) and forwards strictly static dataclass fields in `__getattr__`, never exposing dynamic PyTree children
    through attribute proxying.
  - Two local hooks in `meristax.vision` preserve parity on modules that inspect projection internals directly before
    calling them: `meristax.vision.layers.attention` preserves `_ResolvedLayer` while masking key biases and checks the
    unwrapped inner module for `.base` during zero-input shift subtraction, and `meristax.vision.models.sam3.detector`
    infers `logical_weight_dtype` across quantized and wrapped submodules.
  - Direct unwrapped calls to `mxft.extract_features` and `mxft.AttentionPoolingProbe` raise an immediate `TypeError`
    naming `mxq.call_resolved`, while probes execute inside `mxq.call_resolved(..., checkpoint=True)` without raising
    `TypeError`.
  - `meristax.utils.cost_analysis` rejects `QArray(packed=True)` with `ValueError`; for quantized models it partitions
    dynamic array leaves with `eqx.partition` and traces `@jax.jit` (returning public `jax.stages.Compiled` and
    resolving inside the traced function with a split deterministic PRNG key so stochastic `FakeQuantized` models trace
    without error) so XLA measures live dequantization FLOPs and quantized memory traffic instead of constant-folding
    closed-over `QArray` leaves.

### 5. Pure-NumPy Host-Streamed Packed `safetensors` Checkpoints

Quantized checkpoints extend [02-pretrained-weights.md](02-pretrained-weights.md) under `format_version = 1` without
modifying float checkpoints. In Meristax's checkpoint loader, **kept leaves** are target-model leaves not populated from
the checkpoint (either retained from a live target model in `load_weights`, or freshly initialized from an abstract
template in `from_pretrained`) when `strict=False` or `ignore_mismatched_head=True`:

```text
SAVE: live QArray model (packed=False)
  1. Reject FakeQuantized, 0D sub-byte QArray, QArray(packed=True), and quantized models holding
     _is_peft_wrapper nodes (ValueError). Validate array concreteness and aliasing before proxy wrapping,
     and verify exact Meristax-to-Lignax key-path bijection.
  2. Extract PlanManifest -> write config.json["quantization"] = {schema_version: 1, weights, fingerprint}
     (float models omit "quantization" -> byte-identical config.json & safetensors shards).
  3. Wrap sub-byte QArray.values (pure-NumPy U8 packing proxy) & sub-byte QArray.zero_point
     (I8/U8 host widening proxy), then validate storable wire dtypes and transfer non-CPU arrays
     through Meristax's shared non-caching host-array helper.
  4. Shard & stream to disk: pack/widen one leaf at a time on host (~1x unpacked model size in host RAM,
     0 extra device memory).

LOAD: from_pretrained / from_pretrained_with_state / load_weights / inspect_checkpoint
  1. Validate config.json, shard headers (bound to config.json via __metadata__["config_sha256"]),
     packed wire headers vs. PlanManifest, and unpacked CheckpointLimits (including when model=None).
  2. Build or inspect target template in a single pass:
     - Prune mismatched "head" entries (if ignore_mismatched_head=True) and missing/unexpected non-head
       names (if strict=False; shape-mismatched non-head weights still raise) from PlanManifest.
     - Convert float leaves at manifest paths (after shape validation) and validate any pre-existing
       QArray(packed=False) leaves in place against (entry.encoding, entry.logical_shape).
     - Enforce CheckpointLimits against unpacked abstract template shapes and byte counts before reading bytes.
  3. Match shard headers against packed wire (shape, dtype); enforce exact dtype equality on every QArray leaf.
  4. Stream shard reads one leaf at a time on host:
     - sub-byte QArray.values (bits <= 4): unpack into 64-byte aligned host buffers (validating zero pad bits
       and code bounds via Lignax's host codec), then jax.device_put.
     - sub-byte QArray.zero_point (bits <= 4, widened I8/U8): bounds-check [fmt.qmin, fmt.qmax] in I8/U8
       before casting to native sub-byte dtype on host, then jax.device_put.
     - non-sub-byte QArray.values & zero_point (bits >= 5): validate via lignax.packing.validate_codes_host,
       then jax.device_put.
     - any QArray leaf (loaded or kept): never cast with dtype=; update QArray.compute_dtype = dtype.
     - unquantized float leaf: cast with dtype= per 02-pretrained-weights.md.
  5. Apply uniform replicated NamedSharding (PartitionSpec()) strictly to logical unpacked shapes;
     initialize abstract kept leaves under jit.
```

- **Schema and integrity (`meristax._io`, `meristax.serialization`):** Top-level config validation accepts optional
  `"quantization"` while still rejecting unknown keys. Quantization config parsing enforces exact keys
  `{"schema_version", "weights", "fingerprint"}` (reserving `"activations"` and `"compute"` for planned specs `04` and
  `06`), `schema_version == 1`, and `PlanManifest.from_dict(weights).fingerprint() == fingerprint`. Existing shard
  `__metadata__["config_sha256"]` cryptographically binds every shard to `config.json` without duplicating quantization
  fields in shard headers. One shared header-validation path runs across `inspect_checkpoint(path, model=None)`,
  `inspect_checkpoint(path, model=m)`, and checkpoint loading. `CheckpointInfo` adds
  `quantization: dict[str, Any] | None = None`.
- **Zero-GPU-staging host codec and placement:** Pure-NumPy host packing, unpacking (64-byte aligned for zero-copy CPU
  adoption), and code-range validation place logical unpacked shapes directly from host RAM onto uniform replicated
  `NamedSharding` (`PartitionSpec()`, matching [02-pretrained-weights.md](02-pretrained-weights.md); per-leaf sharding
  PyTrees remain out of scope) without staging onto GPU 0. On save, array alias validation runs prior to proxy wrapping,
  and Meristax's shared host-array conversion helper transfers non-CPU arrays directly to host (falling back safely when
  no CPU backend is registered) so live GPU arrays retain neither duplicate GPU buffers nor cached host copies.
- **PEFT save guard without importing `meristax.finetune`:** Checking `getattr(node, "_is_peft_wrapper", False)`
  strictly when quantized nodes are present prevents `save_model` from writing unreloadable `.base.weight`
  `PlanManifest` paths while leaving non-quantized `save_model` behavior unchanged.

### 6. Modality-Agnostic `meristax.quantize` (`mxq`) API and Cross-Module Summary

The public `meristax.quantize` package exports three Equinox-specific entry points (`weight_plan`, `call_resolved`, and
`apply_loftq`) alongside the cross-package surface summarized below.

#### `weight_plan` Safety and Adaptation Rules (`meristax.quantize`)

```python
def weight_plan(
    model: eqx.Module,
    spec: lignax.QSpec,
    *,
    target: TargetSpec | None = None,
    min_in_features: int = 64,
    allow_conv: bool = False,
    include_head: bool = False,
    include_embeddings: bool = False,
    tagger: Tagger | None = None,
) -> lignax.QuantPlan: ...
```

- Rejects models already holding `QArray` or `FakeQuantized` weights upfront with `ValueError` (directing multi-rule
  callers to compose `lignax.QuantPlan(rules=[...])` over the unquantized model).
- Matches `owner.weight` strictly on `eqx.nn.Linear` by default, plus `eqx.nn.Conv` with `groups == 1` when
  `allow_conv=True` (excluding depthwise convolutions, `eqx.nn.ConvTranspose`, `WeightNormLinear`, 3D `Conv2d.bias`,
  `pos_embed`, `cls_token`/`reg_tokens`, SAM 3.1 queries/boxes, TabPFN inducing vectors, and any module nested under a
  `_is_peft_wrapper` ancestor).
- Encodes matched leaf paths with Lignax's canonical path encoder (escaping literal glob metacharacters) and groups
  paths by adapted `QSpec` into one `lignax.Rule` per distinct spec (keeping every plan to ~1–4 JSON-serializable rules
  well below Lignax's 1,000-rule ceiling, with $O(1)$ per-leaf matching via `lignax.Or`'s exact-path index).
- When `allow_conv=True` matches an `eqx.nn.Conv` weight with `ndim > 2` (shape
  `(out_channels, in_channels, *spatial)`):
  - Automatically adapts 1D per-output-channel linear granularity (`Channel(reduce_axes=(-1,))`, such as
    `lignax.presets.w4_per_channel` and `w8_per_channel`) to per-output-channel convolution granularity across all
    non-output axes, so one preset applies without per-layer overrides on hybrid Conv+Linear models (`ConvNeXt`,
    `FasterViT`, `MobileNetv3`, `AST`, `SAM 3.1`).
  - Skips any `Block` or `Block2D` scale level whose axis or reduction axes target a spatial kernel tap (`axis >= 2`,
    such as `Block(axis=-1, ...)` or `nvfp4_2d`).
- Excludes leaves carrying `"norm"`, `"bias"`, `"ssm"`, `"block.layer_scale"`, `"buffer"`, `"quant.frozen"`, PEFT
  adapter tags, `"head"` (unless `include_head=True`), or `"embedding"` / `"embedding.*"` (unless
  `include_embeddings=True`).
- Requires `in_features >= min_in_features` (or `in_channels >= min_in_features` for `Conv`) and verifies
  `spec.encoding.layout` succeeds on the weight shape (skipping projections below `min_in_features` or with
  block-indivisible shapes). Callers inspect rule coverage, skipped leaves, and byte savings via
  `lignax.explain(model, plan)` and `lignax.tree_nbytes(model, packed=False | True)`.
- Intersects candidate owners with target module discovery when `target: TargetSpec` is passed, and raises `ValueError`
  summarizing filter reasons if zero weights match.

#### Consolidated Public API Surface Across Packages

| Package                            | Public Addition / Change                                                                                                                                                                     | Responsibility                                                                                                                                                             |
| :--------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lignax` (`v0.1.1`)                | `pack_values_host`, `unpack_values_host`, `validate_codes_host`, `presets.nf4`, `presets.make_nf4`, `tree_nbytes`, `with_compute_dtype`, `resolve(..., prefix="")` (+ `Or` exact-path index) | Pure-NumPy 64-byte aligned host packing and code validation, NF4 preset, byte accounting, compute-dtype switching, prefix-aware resolution, and $O(1)$ `Or` path matching. |
| `meristax.quantize` (`mxq`)        | `weight_plan`, `call_resolved`, `apply_loftq`                                                                                                                                                | Modality-agnostic `QuantPlan` construction, per-layer rematerialized forward execution, and host-to-device LoftQ initialization.                                           |
| `meristax.finetune` (`mxft`)       | `quant_scales_trainable_spec`, `TrainableSpec.train_quant_scales`, `DoRAConfig.norm_impl="auto"`                                                                                             | E2E-QP scale-only selection, hybrid PEFT+scale training, and auto-factored QDoRA defaults.                                                                                 |
| `meristax.serialization`           | Optional `config.json["quantization"]`, `CheckpointInfo.quantization`                                                                                                                        | Host-streamed packed `safetensors` checkpoint I/O with path-aware `dtype=` compute casting.                                                                                |
| `meristax.core.{tags, parameters}` | `"quant.latent"`, `"quant.scale"`, `"quant.zero_point"`, `"quant.frozen"`; lazy `lignax.leaf_roles` delegation                                                                               | Canonical quantization tags and stateless parameter metadata synchronized with `auxinax` `01-quantization-routing-and-steps.md`.                                           |

## Alternatives Considered

### Alternative A: Zero-Field `QuantizedLinear` / `QuantizedConv` Subclasses for Direct `model(x)` Calls

- **Pros:** A `from_pretrained(...)` quantized model could be invoked directly as `model(x)` without
  `mxq.call_resolved`.
- **Cons:** `lignax.prepare` and `lignax.convert` produce plain `eqx.nn.Linear(weight=QArray)`, so substituting
  subclasses during `from_pretrained` splits `PyTreeDef` identity (`Linear != QuantizedLinear`) across `tree_map`,
  `load_weights`, and `lignax.Rule(type_qualname=...)`. Direct per-layer calls without rematerialization also retain all
  dequantized weights across backward (+13.42–26.84 GB on 7B), and the class name collides with the low-precision
  `dot_general` `QuantizedLinear` wrapper planned in `06-low-precision-compute.md`.
- **Reason for Rejection:** Keeping one canonical Equinox PyTree across `lignax.convert`, `from_pretrained`, and PEFT
  avoids `PyTreeDef` divergence and class-name collisions with future hardware compute wrappers.

### Alternative B: Per-Block `.blocks` / `.layers` / `.stages` Rematerialization or `ContextVar` Modality Hooks

- **Pros:** Block-level checkpointing creates fewer `jax.checkpoint` scopes (~40 vs. ~200 on a 7B backbone).
- **Cons:** Checkpointing entire transformer/conv blocks discards all intra-block activations (~33% extra matmul and
  attention recomputation FLOPs even when activations fit in GPU memory), stacks `jax.checkpoint` inside
  `jax.checkpoint` when combined with `BlockChunk(checkpoint=True)` or `encode_image(..., checkpoint_trunk=True)`,
  relies on hardcoded container attribute names (`.blocks`, `.layers`, `.stages`) that miss stems, necks, SAM 3.1
  decoders, and custom user modules, and breaks named block methods. Manual `ContextVar` hooks across Meristax's 22+
  block loops corrupt `layer_index` on backward re-trace and leak tracers under `jax.vmap`.
- **Reason for Rejection:** Per-layer `_ResolvedLayer` wrapping with dynamic-array scheduling barriers and the shared
  `REMAT_SAVE_NAME` policy recomputes only elementwise dequantization (analytically ~0.05–0.13 GB transient device
  memory on 7B BF16), covers all `Linear` and `Conv` projections outside DEQ fixed-point loops without container-name
  predicates, and stays orthogonal to block activation checkpointing.

### Alternative C: Public Mutable `register_foreign_node_tags` Registry in `meristax.core.parameters`

- **Pros:** Could register arbitrary non-Lignax third-party PyTree containers at runtime.
- **Cons:** Pre-registering Lignax classes when `meristax.core.parameters` loads eagerly imports `lignax` on every
  pure-float model (via `meristax.core.layers.norm`), duplicates `lignax.leaf_roles(node)` across 4 classes and 11
  fields, introduces global cache-invalidation state hazards in parallel tests, and has no second consumer (imported
  models already use `parameter_tags` / `tagger=`).
- **Reason for Rejection:** Checking `type(node).__module__.startswith("lignax.")` and delegating lazily to
  `lignax.leaf_roles(node)` is stateless, race-free, and adds zero `lignax` import overhead on float models.

### Alternative D: Optional `meristax[quantize]` Extra

- **Pros:** Keeps `lignax` out of `[project.dependencies]`.
- **Cons:** `lignax` is ~60 KB of pure Python with zero dependencies beyond `jax` and `ml_dtypes` (matching sibling
  `banax>=0.1.5`). Making it optional creates guard boilerplate, type-checker ignore entries for optional imports, extra
  CI matrix permutations, and missing-extra `from_pretrained` failures when loading quantized Hub checkpoints.
- **Reason for Rejection:** Making `lignax>=0.1.1,<0.2.0` a core dependency (kept lazy at import time, with `scipy`
  optional in future Lignax calibration releases) removes optional-extra failure modes at negligible install cost.

### Alternative E: Hosting `nf4_spec`, `model_nbytes`, `rule_from_target`, and Preset Plan Wrappers in `meristax.quantize`

- **Pros:** Bundles general quantization helpers alongside `weight_plan` without a `lignax` point release.
- **Cons:** `nf4` and `tree_nbytes` have zero Equinox dependency and belong in `lignax` so `lignax`, `auxinax`, and
  `meristax` share one implementation; `return_skipped` / `PlanSkip` duplicates `lignax.explain(model, plan)`;
  `rule_from_target` has no caller prior to mixed-precision search in `05-calibration-and-ptq.md`; and preset plan
  wrappers (`w4_qat_plan`, `nf4_qlora_plan`) duplicate `lignax.presets`.
- **Reason for Rejection:** Upstreaming `pack_values_host`, `unpack_values_host`, `validate_codes_host`, `presets.nf4` /
  `make_nf4`, `tree_nbytes`, `with_compute_dtype`, `resolve(..., prefix=...)`, and `Or` exact-path indexing into
  `lignax v0.1.1` keeps `meristax.quantize` to three Equinox-specific functions with zero cross-library duplication.

### Alternative F: Adding `mode="quant_scales"` to `TrainableMode`

- **Pros:** Expresses scale-only QAT as a `TrainableMode` literal.
- **Cons:** `TrainableSpec.train_head` defaults to `True`, which would silently sweep 20M+ head parameters (such as
  `Sam3.detector.head`) into `plan.trainable` during E2E-QP, and allows contradictory combinations such as
  `mode="quant_scales", train_quant_scales=False`.
- **Reason for Rejection:** `mxft.quant_scales_trainable_spec(*, train_head=False, ...)` plus orthogonal
  `TrainableSpec.train_quant_scales: bool = False` matches `bitfit_trainable_spec` and protects large heads by default.

### Alternative G: Device-Side `lignax.packing.pack_values` / `unpack_values` or Whole-Tree `pack_tree` Barriers

- **Pros:** Calls existing `lignax v0.1.0` packing functions without host NumPy helpers.
- **Cons:** `pack_values` / `unpack_values` allocate 8x `jnp.int32` buffers on JAX's default device (GPU 0), breaking
  `device=cpu`, exhausting GPU 0 memory under multi-GPU replicated `NamedSharding`, compiling XLA per shape, and
  defeating 64-byte aligned zero-copy CPU adoption; whole-tree `pack_tree` / `unpack_tree` holds packed and unpacked
  trees simultaneously (analytically ~7.5–11 GB peak on 7B) and leaves sub-byte `zero_point` arrays unwidened.
- **Reason for Rejection:** Per-leaf pure-NumPy host streaming via `pack_values_host` /
  `unpack_values_host(..., align_bytes=64)` operates in 8-bit host buffers at ~1x unpacked model size (the sum of
  unpacked tensor bytes) with direct host-to-sharding placement.

### Alternative H: Shared `*_quant_params` Optimizer Label or Adding `"quant.latent"` to `DEFAULT_NO_DECAY_TAGS`

- **Pros:** Fewer label branches in `meristax.finetune.labels`.
- **Cons:** Group merging intersects tags across leaves sharing a label, so combining `raw_scale` and `raw_zero_point`
  drops both tags on asymmetric LSQ+ models; adding `"quant.latent"` to `DEFAULT_NO_DECAY_TAGS` disables weight decay on
  all standard QAT master weights instead of keeping ParetoQ zero-decay opt-in.
- **Reason for Rejection:** Five disjoint LLRD-safe non-PEFT label families preserve every quantizer tag and keep
  standard QAT decay defaults intact.

### Alternative I: Hosting LoftQ in `meristax.finetune.peft.lora` Without Host-to-Device Streaming

- **Pros:** Co-locates LoftQ with `apply_lora`.
- **Cons:** Reverses the `quantize -> finetune` package DAG, and running `apply_loftq` on an already GPU-resident dense
  7B model exceeds 16–24 GB single-GPU memory (26.84 GB FP32 or 13.42 GB BF16 + LoRA + SVD workspace) while pure-CPU
  execution runs ~1,000 SVDs on unaccelerated host CPUs.
- **Reason for Rejection:** Hosting `apply_loftq(..., device=...)` in `meristax.quantize` preserves the one-way DAG and
  streams a CPU-loaded float model one matrix at a time through GPU float32 SVD and `lignax.quantize` within an analytic
  ~5.1 GB peak GPU memory budget.

### Alternative J: Bumping `config.json` to `format_version = 2`

- **Pros:** Distinguishes quantized checkpoints via a top-level integer schema bump.
- **Cons:** Meristax `3.0.0` is unreleased, so introducing `format_version = 2` creates permanent dual-version parsing
  branches before the first `3.0.0` release.
- **Reason for Rejection:** Keeping `format_version = 1` with an optional `"quantization"` object (omitted on float
  checkpoints so float artifacts stay byte-identical) avoids pre-release format fragmentation.

### Alternative K: Implementing Excluded or Parked Quantization Algorithms in Core Quantization

- **Pros:** Covers additional quantization literature inside the initial release.
- **Cons:** Each excluded algorithm listed in [Non-Goals](#non-goals) (CLE, global residual rotations, $\log_2$ ONNX
  softmax grids, gradient-based ApiQ, and KV-cache quantization) either conflicts mathematically with Meristax's
  GELU/SiLU/`LayerScale`/2D RoPE backbones, lacks a native ONNX Q/DQ operator or causal decoder target, or is superseded
  by closed-form CLoQ (planned in `05-calibration-and-ptq.md`) and EfficientQAT.
- **Reason for Rejection:** Scope core quantization strictly to architecture-compatible methods with clear numerical
  contracts and upstream parity fixtures where applicable (`LoftQ`).

## Risks & Mitigations

- **XLA compile-time scaling across ~200 per-layer checkpoint boundaries on 7B models:** Wrapping every quantized
  `Linear` and `Conv` in `_ResolvedLayer` creates ~200 `jax.checkpoint` scopes on a 40-block model, which could increase
  JIT compilation time relative to `checkpoint=False`. *Mitigation:* Measure compile time serially on a synthetic
  12-block ViT qualification check (`<= 2.5x` `checkpoint=False` target, outside parallel `pytest-xdist` runs per
  `docs/performance.md`), assert deterministic `temp_size_in_bytes` and FLOPs in unit tests, and retain
  `checkpoint=False` as the default for inference and smaller backbones.
- **Eager root-level resolution fallback for DEQ and non-`Linear`/`Conv` leaves:** Stopping `_ResolvedLayer` recursion
  inside `DEQBlock`/`DEQCell` and resolving quantized `eqx.nn.Embedding` or bare parameter arrays once at root paths
  means those specific weights remain materialized across backward. *Mitigation:* `weight_plan` excludes embeddings and
  non-`Linear`/`Conv` parameters by default, and DEQ cells reuse a single shared block rather than 40 distinct layers.
- **Custom third-party wrappers omitting class markers:** A user-authored PEFT wrapper that reads `self.base.weight`
  without setting `_reads_base_weight = True` would hit an unresolved `QArray` under `checkpoint=True`; one omitting
  `_is_peft_wrapper = True` could bypass `save_model`'s quantized PEFT guard. *Mitigation:* Document both class-marker
  contracts in `src/meristax/finetune/peft/EGM.md` and `docs/quantization.md`, and note that `QArray`'s
  `_NoDirectOpsMixin` still fails fast with an explicit error rather than silently corrupting math.
- **Host-RAM footprint and `T >= 2` base divergence for 7B LoftQ:** Streaming CPU-loaded 7B weights into GPU SVD fits
  within an analytic ~5.1 GB GPU memory target but still requires analytically ~14 GB (BF16) to ~27 GB (FP32) of host
  RAM, and `num_iters >= 2` alters the quantized base weights so they no longer match standard PTQ checkpoints.
  *Mitigation:* Document the host-RAM prerequisite and the `T = 1` shared-base vs. `T >= 2` stripped-base save contract
  in `docs/quantization.md`, enforced at reload time by `ModelLineage.quantization_fingerprint` and `base_value_hash`.
- **Untrusted quantized checkpoint wire payloads and schema inputs:** Crafted `safetensors` shards or `config.json`
  manifests could declare oversized unpacked shapes, inject non-zero trailing pad bits, supply out-of-range narrow-int
  or codebook indices (triggering out-of-bounds table gathers in `CodebookFormat`), or mismatch packed headers against
  `PlanManifest`. *Mitigation:* Enforce `CheckpointLimits` on both packed wire headers and abstract unpacked templates
  prior to reading payload bytes, cross-validate `PlanManifest` against shard headers via shared header validation
  (including in `inspect_checkpoint(path)` without `model=`), and fail closed on host via `unpack_values_host` and
  `validate_codes_host` (see
  [Security, Validation, and Supply-Chain Integrity](#security-validation-and-supply-chain-integrity)).
- **`lignax v0.1.1` release and lockfile sequencing:** `lignax v0.1.1` lives in the companion `lignax` repository and
  must be published to PyPI before relocking `uv.lock` for GitLab CI. *Mitigation:* Develop and qualify locally via
  `uv run --with-editable <lignax-checkout>` first, then publish `lignax v0.1.1` before locking `uv.lock`.
- **Forward compatibility under `format_version = 1`:** A Meristax `3.0.0` reader implementing this specification will
  fail closed if asked to open a future checkpoint whose `config.json["quantization"]` includes `"activations"` (`04`)
  or `"compute"` (`06`) keys. *Mitigation:* Fail-closed unknown-key rejection is the intended safety contract,
  preventing silent omission of activation quantizers or hardware compute wrappers until the reader is upgraded.

______________________________________________________________________

## Non-Functional Requirements

### Performance and Memory Budgets

Analytic decimal-GB projections (`1 GB = 10^9 bytes`) for `dinov3_vit7b16` (6.71B linear parameters across 40 blocks,
`104.86M` groups at `g = 64`, `r = 16` LoRA = `39.32M` params; to be verified on hardware):

| Workload / Configuration                                                    | On-Disk Size                | Peak Load / Init GPU Memory                                      | Persistent GPU Memory                                                   | FP32 AdamW Moment Memory           | Transient Forward/Backward Weight Dequant Memory               |
| :-------------------------------------------------------------------------- | :-------------------------- | :--------------------------------------------------------------- | :---------------------------------------------------------------------- | :--------------------------------- | :------------------------------------------------------------- |
| **FP32 Full Fine-Tune (baseline)**                                          | 26.84 GB                    | ≤ 31.1 GB                                                        | 26.84 GB                                                                | 53.68 GB                           | 0 GB                                                           |
| **BF16 Full Fine-Tune (baseline)**                                          | 13.42 GB                    | ≤ 17.7 GB                                                        | 13.42 GB                                                                | 53.68 GB                           | 0 GB                                                           |
| **NF4 QLoRA (`g=64` FP32 scales, `r=16`, BF16 compute, `checkpoint=True`)** | **3.77 GB** (`U8` packed)   | **~4.0 GB** (per-leaf host->GPU; 7.13 GB host unpacked RAM)      | **3.93 GB** (`3.77 GB` GPU `PjRtBuffer` `u4` + scales + `0.16 GB` LoRA) | **0.31 GB**                        | **+0.05–0.13 GB** (1 linear at a time; dequantize-only remat)  |
| **NF4 QDoRA (`norm_impl="auto"`, BF16, `checkpoint=True`)**                 | 3.77 GB                     | ~4.0 GB                                                          | 3.93 GB                                                                 | 0.31 GB                            | **+0.05–0.13 GB** (`REMAT_SAVE_NAME` + float32 `einsum` norms) |
| **7B LoftQ (`T=5`, `svd="lowrank"`, CPU float -> `device=gpu`)**            | 3.77 GB                     | **~5.1 GB GPU** (incl. 0.7–1.2 GB SVD workspace; ~14–27 GB host) | 3.93 GB                                                                 | 0.31 GB                            | **+0.05–0.13 GB** (same runtime graph as NF4 QLoRA)            |
| **7B `FakeQuantized` E2E-QP (`g=64`, `checkpoint=True`)**                   | N/A (`convert` before save) | N/A                                                              | 26.84 GB (FP32) / 13.42 GB (BF16) + **0.84 GB** LSQ / **1.26 GB** LSQ+  | **0.84 GB** LSQ / **1.68 GB** LSQ+ | +0.05–0.26 GB (1 linear at a time)                             |

Float peak load follows [02-pretrained-weights.md](02-pretrained-weights.md): 1× the target-dtype model plus at most one
4 GiB shard of pending stored-dtype transfers while a shard is placed (`save_model` shards at 4 GiB; the published
`dinov3_vit7b16` checkpoint is 26.86 GB of float32 in 7 shards).

- **Startup latency:** `import meristax` and pure-float model workflows (`prepare_finetune`, `apply_lora`, `save_model`,
  `count_params`, `extract_features`) must not import `lignax` (verified by subprocess import tests).
- **Compiler memory, FLOP, and compile-time verification:** Unit tests must verify deterministically via
  `compiled.memory_analysis()` and `compiled.cost_analysis()` that `call_resolved(..., checkpoint=True)` keeps transient
  weight memory bounded by a single projection layer across multi-block `QLoRA`, `QDoRA`, and `OrthogonalLinear` models
  without extra base-matmul recomputation on `QLoRA`/`QDoRA`. A standalone serial qualification check (outside parallel
  `pytest-xdist` workers per `docs/performance.md`) verifies JIT compile time stays `<= 2.5x` `checkpoint=False` on a
  synthetic 12-block ViT.
- **CI worker memory:** Every offline test runs inside `pytest-xdist`'s ~4 GB per-worker budget on synthetic backbones
  within the existing `finetune` and `other` CI shards.
- **CPU vs. GPU numerical tolerances:** Tests never assert bit-identity between eager and `jit`/`vmap` outputs on CPU,
  and LoftQ reference parity checks run in `float32` (`JAX_DEFAULT_MATMUL_PRECISION=highest` on GPU).

### Security, Validation, and Supply-Chain Integrity

- **Bounded fail-closed checkpoint header validation:** Every quantized checkpoint validates `CheckpointLimits` on
  `config.json`, packed `safetensors` headers, and abstract unpacked template leaves before reading tensor bytes;
  cross-validates `PlanManifest` against packed shard headers via shared header validation (including in
  `inspect_checkpoint(path)` with `model=None`); rejects unknown keys in `config.json["quantization"]` fail-closed;
  binds every shard to `config.json` via `__metadata__["config_sha256"]`; and verifies exact
  `tensor_name(key_path) == lignax_path` bijection on save.
- **Strict wire dtype and code-range verification:** Every `QArray` leaf requires exact dtype equality on load;
  `lignax.packing.unpack_values_host` rejects non-zero trailing pad bits on sub-byte `values`; widened sub-byte
  (`bits <= 4`) `QArray.zero_point` leaves are bounds-checked against `[int(fmt.qmin), int(fmt.qmax)]` directly in
  `int8`/`uint8` before casting to their native sub-byte dtype; and `lignax.packing.validate_codes_host` validates
  `[fmt.qmin, fmt.qmax]` (for narrow `IntFormat`) and `[0, len(fmt.levels) - 1]` (for `CodebookFormat`) on `bits >= 5`
  `QArray.values` and `bits >= 5` `QArray.zero_point` leaves on host before device placement.
- **Unconditional adapter lineage verification:** `load_delta` validates
  `bundle.lineage.quantization_fingerprint == extract_quantization_fingerprint(base_model, include_compute_dtype=False)`
  unconditionally *prior to* applying the adapter codec, alongside canonical `base_value_hash` verification, across all
  8 `DeltaCodec`s covering 13 PEFT methods.

### Compatibility and Rollout

- **Zero regression on float checkpoints and models:** Float checkpoints omit `config.json["quantization"]` and remain
  byte-identical to [02-pretrained-weights.md](02-pretrained-weights.md). Float `count_params`, `TrainableReport`
  fingerprints, `hash_inexact_pytree`, and `encoder_array_digest` outputs remain byte-identical.
- **Documentation and API reference sync:** Public `meristax.finetune` additions (`quant_scales_trainable_spec`,
  `TrainableSpec.train_quant_scales`, `DoRAConfig.norm_impl="auto"`) regenerate `docs/finetuning/api/` via
  `docs/finetuning/generate_api_reference.py`, and all `README.md` / `docs/` snippets use `mxq` / `mxft` aliases and run
  offline under `tests/test_docs_snippets.py`.

______________________________________________________________________

## Additional Resources

- Package contracts and verification suites: [src/meristax/EGM.md](../../src/meristax/EGM.md),
  [src/meristax/core/EGM.md](../../src/meristax/core/EGM.md),
  [src/meristax/finetune/EGM.md](../../src/meristax/finetune/EGM.md), and
  [src/meristax/finetune/peft/EGM.md](../../src/meristax/finetune/peft/EGM.md).
- Meristax design and policy docs: [docs/designs/02-pretrained-weights.md](02-pretrained-weights.md),
  [docs/stability.md](../stability.md), [docs/testing.md](../testing.md), and [docs/performance.md](../performance.md).
- Companion repository specifications (external repositories): `lignax` `docs/designs/01-core-spine.md` and `auxinax`
  `docs/designs/01-quantization-routing-and-steps.md`.
- Reference papers:
  - Esser et al., *Learned Step Size Quantization (LSQ)*, ICLR 2020
    ([arXiv:1902.08153](https://arxiv.org/abs/1902.08153)).
  - Bhalgat et al., *LSQ+: Improving Low-Bit Quantization Through Learnable Offsets and Better Initialization*, CVPRW
    2020 ([arXiv:2004.09576](https://arxiv.org/abs/2004.09576)).
  - Liu et al., *ParetoQ: Scaling Laws in Extremely Low-Bit LLM Quantization*, 2025
    ([arXiv:2502.02631](https://arxiv.org/abs/2502.02631)).
  - Chen et al., *EfficientQAT: Efficient Quantization-Aware Training for Large Language Models* (E2E-QP), ACL 2025
    ([arXiv:2407.11062](https://arxiv.org/abs/2407.11062)).
  - Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023
    ([arXiv:2305.14314](https://arxiv.org/abs/2305.14314)).
  - Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation*, ICML 2024
    ([arXiv:2402.09353](https://arxiv.org/abs/2402.09353)).
  - Li et al., *LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models*, ICLR 2024
    ([arXiv:2310.08659](https://arxiv.org/abs/2310.08659), reference `huggingface/peft` `loftq_init`).

## Future Improvements

- **Activation sites and ONNX export (`04-activation-quantization-and-onnx.md`, planned):** Extends
  `config.json["quantization"]` with an `"activations"` key while reusing this spec's `QArray` PyTree and checkpoint
  loading pipeline.
- **Calibration collectors and cross-layer PTQ (`05-calibration-and-ptq.md`, planned):** Reuses `apply_loftq`'s stripped
  base + delta lineage contract for closed-form calibrated CLoQ initialization and builds mixed-precision `QuantPlan`
  rule helpers atop `mxq.weight_plan`.
- **Low-precision hardware compute wrappers (`06-low-precision-compute.md`, planned):** Extends
  `config.json["quantization"]` with a `"compute"` key and introduces hardware-native `QuantizedLinear` compute wrappers
  without colliding with this spec's canonical `eqx.nn.Linear(weight=QArray)` PyTree.

______________________________________________________________________

## Detailed Implementation Plan

### Prerequisite: `lignax v0.1.1` Point Release

`lignax v0.1.1` lives in the companion `lignax` repository and must be published to PyPI before relocking `uv.lock` for
GitLab CI (local development runs against `uv run --with-editable <lignax-checkout>`). See
[Technical Plan §1](#1-cross-library-packaging-and-one-way-import-dag) for functional rationale; implementation-level
signatures and preconditions are:

- `lignax.packing.pack_values_host(values: np.ndarray, fmt: Format) -> tuple[np.ndarray, bool, int]`: returns
  `(packed_or_original, did_pack, pad_last)` via pure-NumPy `np.uint8` lane shifts and sub-byte `ml_dtypes` host dtype
  views (`_SUBBYTE_HOST_DTYPES[fmt.native_dtype]`) with zero JAX device calls.
- `lignax.packing.unpack_values_host(packed_values: np.ndarray, fmt: Format, pad_last: int, *, align_bytes: int = 64) -> np.ndarray`:
  rejects non-zero trailing pad bits and delegates to `validate_codes_host`.
- `lignax.packing.validate_codes_host(codes: np.ndarray, fmt: Format) -> None`: requires
  `codes.dtype == np.dtype(jnp.dtype(fmt.native_dtype))`.
- `lignax.presets.nf4` and `lignax.presets.make_nf4(block_size: int = 64, *, two_level_scale: bool = False) -> QSpec`.
- `lignax.tree_nbytes(tree: Any, *, packed: bool = False) -> int`.
- `lignax.resolve(..., prefix: str = "") -> Any` and internal `frozenset[str]` exact-path index on `lignax.Or`.
- `lignax.with_compute_dtype(tree: Any, compute_dtype: DTypeLike) -> Any`.

### Target Files and Incremental Delivery Order

Each numbered increment below is independently buildable and verifiable against its checkpoint command. Increments 1–5
pass `--with-editable <lignax-checkout>` to `uv run` until Increment 6 locks `"lignax>=0.1.1,<0.2.0"` in `uv.lock`.

#### 1. Core Bridge, Tagging, Selectors, Labels, Masks, Inspection, and Vision Hooks

- **Files:** `src/meristax/core/_quantize.py` (Create), `src/meristax/core/tags.py` (Modify),
  `src/meristax/core/parameters.py` (Modify), `src/meristax/utils.py` (Modify),
  `src/meristax/vision/_encoder_identity.py` (Modify), `src/meristax/vision/layers/attention.py` (Modify),
  `src/meristax/vision/models/sam3/detector.py` (Modify), `src/meristax/finetune/config.py` (Modify),
  `src/meristax/finetune/selectors.py` (Modify), `src/meristax/finetune/masks.py` (Modify),
  `src/meristax/finetune/__init__.py` (Modify), `src/meristax/finetune/tags.py` (Modify),
  `src/meristax/finetune/labels.py` (Modify), `src/meristax/finetune/regularization.py` (Modify),
  `src/meristax/finetune/inspection.py` (Modify), `src/meristax/finetune/surgery.py` (Modify),
  `src/meristax/finetune/feature_extraction.py` (Modify), `tests/quantize/__init__.py` (Create),
  `tests/quantize/test_tags_and_groups.py` (Create).

- **Proposed Changes:**

  - `src/meristax/core/_quantize.py` (Create):

    - Keep all `lignax` imports strictly lazy; short-circuit predicates and scans in $O(1)$ whenever
      `"lignax" not in sys.modules` (checking `type(node).__module__.startswith("lignax.")` before importing `lignax`).

    - Define `REMAT_SAVE_NAME = "meristax.remat_save"` as the shared checkpoint-name token between
      `meristax.finetune.peft.dora` and `meristax.quantize._resolve`.

    - Implement node/wrapper predicates `is_qarray(node) -> bool`, `is_fake_quantized(node) -> bool`,
      `is_quantized_weight(node) -> bool`, `is_resolution_wrapper(node) -> bool`
      (`getattr(node, "_is_resolution_wrapper", False)`), `is_peft_wrapper(node) -> bool`
      (`getattr(node, "_is_peft_wrapper", False)`), `has_peft_wrappers(tree) -> bool`, and
      `has_unwrapped_quantized_nodes(tree) -> bool` (traversing with `is_leaf=is_resolution_wrapper`).

    - Implement validator `require_unpacked_qarray(tree) -> None` raising `ValueError` naming `lignax.unpack_tree` on
      `QArray(packed=True)`.

    - Implement logical metadata, ownership, and tagger helpers:

      - `logical_weight_shape(weight: Any) -> tuple[int, ...]`: return `tuple(weight.logical_shape)` on `QArray` (after
        `require_unpacked_qarray`), `tuple(weight.weight.shape)` on `FakeQuantized`, `tuple(weight.shape)` on
        `jax.Array`, else raise `TypeError`.
      - `logical_weight_dtype(weight: Any) -> jnp.dtype`: return `jnp.dtype(weight.compute_dtype)` on `QArray`,
        `jnp.dtype(weight.compute_dtype or weight.weight.dtype)` on `FakeQuantized`, `jnp.dtype(weight.dtype)` on
        `jax.Array`, else raise `TypeError`.
      - `logical_owner_slot(root: Any, leaf_path: Path, *, fields: Collection[str] | None = ("weight", "bias", "scale")) -> tuple[Path, str] | None`:
        walk up one segment from `QArray.*` or `FakeQuantized.weight` (two segments from `FakeQuantized.quantizer.*`)
        when the enclosing container is a `QArray`/`FakeQuantized` stored on an attribute in `fields` (or any field when
        `fields is None`), returning `(owning_module_path, field_name)` or `None`.
      - `evaluate_tagger(root: Any, path: Path, leaf: Any, tagger: Tagger) -> frozenset[str]`: when
        `logical_owner_slot(root, path, fields=None)` resolves `(owner_path, field_name)`, construct
        `logical_proxy = jax.ShapeDtypeStruct(logical_weight_shape(container), logical_weight_dtype(container))` at
        `logical_path = (*owner_path, field_name)` and return `canonical_tags_for_path(logical_path, logical_proxy)`
        when `tagger is canonical_tags_for_path`, or
        `frozenset(tagger(logical_path, logical_proxy)) | frozenset(tagger(path, leaf))` for custom taggers; otherwise
        return `frozenset(tagger(path, leaf))`.

    - Implement `materialize_weight_deterministic(weight: Any, *, out_dtype: jnp.dtype | None = None) -> jax.Array`
      (shared by `meristax.finetune.peft.dora._init_magnitude` and
      `meristax.finetune.peft.prompts._prompt_from_embedding`):

      - On `QArray`: call `require_unpacked_qarray(weight)` then `weight.dequantize(out_dtype)`.
      - On `FakeQuantized`: replace `rounding="nearest"` via `dataclasses.replace` when
        `getattr(weight.quantizer, "spec", None)` has `rounding == "stochastic"`, apply
        `lignax.with_compute_dtype(fq, out_dtype)` when `out_dtype is not None` (preserving `float32`/`float64` without
        intermediate downcasting), and delegate to `lignax.resolve(fq)` (running Lignax's `PartitionedNodeError` check).
      - On plain `jax.Array`: return `weight` if `out_dtype is None` else `weight.astype(out_dtype)`; else raise
        `TypeError`.

    - Implement `logical_param_count(tree: Any, *, inexact_only: bool = False) -> int`: filter plain arrays with
      `eqx.is_inexact_array` when `inexact_only=True` else `eqx.is_array`, count `math.prod(q.logical_shape)` once per
      `QArray`, `0` for `StaticQuantizer` and `LearnedQuantizer.base_scale`, and `.size` for `FakeQuantized.weight` and
      `LearnedQuantizer.{raw_scale, raw_zero_point}`.

    - Implement `canonical_quantized_bytes(node: Any, *, include_values: bool) -> bytes`:

      - Reject `QArray(packed=True)` (`ValueError`) and non-serializable `CustomRangeEstimator`
        (`TypeError`/`ValueError` from `.to_dict()`).

      - Frame a canonical JSON header (`sort_keys=True, separators=(",", ":")`) with an 8-byte little-endian unsigned
        length prefix, followed by 8-byte length-prefixed binary chunks when `include_values=True` (omitting runtime
        `compute_dtype`):

        ```json
        {"kind": "qarray", "encoding": "<q.encoding.to_dict()>", "logical_shape": [768, 768]}
        ```

        ```json
        {
          "kind": "fake_quantized",
          "quantizer": "<type(fq.quantizer).__name__>",
          "spec": "<fq.quantizer.spec.to_dict()>",
          "weight": [[768, 768], "float32"],
          "leaves": [["<format_key_path(kp)>", [768, 1], "float32"]]
        }
        ```

      - Extract payload chunks via shared `meristax._safetensors._host_array(arr)` (avoiding retained device buffers and
        JAX's internal `_npy_value` host cache on the source array). Mask sub-byte `ml_dtypes` arrays via
        `arr.view(np.uint8) & np.uint8((1 << container_bits) - 1)` where `container_bits = 2` for `{"int2", "uint2"}`
        and `4` for `{"int4", "uint4", "float4_e2m1fn"}` (handling 0D scalars, ND arrays, and `int3`'s 4-bit sign bit);
        emit raw little-endian bytes for full-byte arrays.

    - Implement `extract_quantization_fingerprint(model: Any, *, include_compute_dtype: bool = False) -> str | None`:
      return `None` for float models; otherwise return `"sha256:" + sha256(json_bytes).hexdigest()` over sorted per-path
      entries (including `"compute_dtype"` only when `include_compute_dtype=True`):

      ```json
      [
        {"path": "...", "kind": "qarray", "encoding": "...", "logical_shape": [768, 768]},
        {
          "path": "...",
          "kind": "fake_quantized",
          "quantizer": "LearnedQuantizer",
          "spec": "...",
          "weight_shape": [768, 768],
          "weight_dtype": "float32"
        }
      ]
      ```

  - `src/meristax/core/tags.py` (Modify): Add `"quant.latent"`, `"quant.scale"`, `"quant.zero_point"`, and
    `"quant.frozen"` to `CANONICAL_TAGS`.

  - `src/meristax/core/parameters.py` (Modify):

    - Append `"quant.scale"` and `"quant.zero_point"` (never `"quant.latent"`) to `DEFAULT_NO_DECAY_TAGS`.

    - Delegate tagger evaluation in `_leaf_tags` through `meristax.core._quantize.evaluate_tagger`.

    - In `_declared_tags(node, name)`, check `type(node).__module__.startswith("lignax.")` and map
      `lignax.leaf_roles(node).get(name)` as:

      ```text
      "latent_weight"    -> frozenset({"quant.latent"})
      "quant.scale"      -> frozenset({"quant.scale"})
      "quant.zero_point" -> frozenset({"quant.zero_point"})
      "quant.frozen"     -> frozenset({"buffer", "quant.frozen"})
      ```

  - `src/meristax/utils.py` (Modify):

    - Delegate `count_params(model)` to `logical_param_count(model, inexact_only=False) / 1_000_000`.
    - In `cost_analysis(model, input_example)`, reject `QArray(packed=True)` via `require_unpacked_qarray(model)`; leave
      pure-float models on the existing single-key `jr.PRNGKey(42)` `@jax.jit` path; when
      `has_unwrapped_quantized_nodes(model)` is `True`, partition `dyn, stat = eqx.partition(model, eqx.is_array)`,
      split `jr.PRNGKey(42)` into `(fwd_key, quant_key)`, and lower/compile
      `@jax.jit def fpass(d, x): return lignax.resolve(eqx.combine(d, stat), key=quant_key)(x, inference=True, key=fwd_key)`
      so `fpass.lower(dyn, input_example).compile().cost_analysis()` operates directly on public `jax.stages.Compiled`
      while tracing live dequantization and stochastic `FakeQuantized` nodes.

  - `src/meristax/vision/_encoder_identity.py` (Modify): Traverse with `is_leaf=is_quantized_weight` in
    `encoder_array_digest`, feeding `canonical_quantized_bytes(..., include_values=True)` for quantized weights while
    leaving float digests byte-identical.

  - `src/meristax/vision/layers/attention.py` (Modify): In module-level `_without_key_bias(module, width)`, check
    `is_resolution_wrapper(module)` before `hasattr(module, "base")` and preserve `_ResolvedLayer` via
    `eqx.tree_at(lambda w: w.layer, module, _without_key_bias(module.layer, width))`; in
    `MaskedKeyAttention._project_qkv`, unwrap `inner = qkv.layer if is_resolution_wrapper(qkv) else qkv` strictly for
    the `hasattr(inner, "base")` check while invoking wrapped `qkv`.

  - `src/meristax/vision/models/sam3/detector.py` (Modify): In module-level `_parameter_dtype(module)`, traverse
    `jax.tree_util.tree_leaves(module, is_leaf=is_quantized_weight)`, filter to
    `[leaf for leaf in leaves if is_quantized_weight(leaf) or eqx.is_inexact_array(leaf)]`, and return
    `logical_weight_dtype(leaf)` on the first matching leaf.

  - `src/meristax/finetune/config.py` (Modify): Add `train_quant_scales: bool = False` to `TrainableSpec`.

  - `src/meristax/finetune/selectors.py` (Modify): Resolve physical leaves inside `QArray`/`FakeQuantized` via
    `logical_owner_slot`. Match `TargetSpec` `include`/`exclude` globs strictly against the logical owner-slot path
    (`...qkv.weight`) for `"quant.frozen"` leaves (keeping `LayerScale.scale` disjoint from INT4/NF4 `QArray.scale`
    linears), and against either physical `info.path` or logical owner-slot path for non-frozen leaves
    (`FakeQuantized.weight`, `raw_scale`, `raw_zero_point`).

  - `src/meristax/finetune/masks.py` (Modify): Add `"quant.frozen"` to `NEVER_TRAINABLE_TAGS`; union
    `{"quant.scale", "quant.zero_point"}` in `_flag_trainable_paths` when
    `spec.mode not in {"full", "frozen"} and spec.train_quant_scales`; implement
    `quant_scales_trainable_spec(*, train_head=False, train_norm=False, train_bias=False) -> TrainableSpec` returning a
    `TrainableSpec` with `mode="surgical"`, `target=TargetSpec(tags_any=("quant.scale", "quant.zero_point"))`,
    `train_head=train_head`, `train_norm=train_norm`, `train_bias=train_bias`, and `train_quant_scales=False`.

  - `src/meristax/finetune/__init__.py` (Modify): Export `quant_scales_trainable_spec` in `__all__`.

  - `src/meristax/finetune/tags.py` (Modify):

    - Delegate tagger evaluation in `_model_param_info` through `meristax.core._quantize.evaluate_tagger`.
    - In `infer_role`, prioritize `"quant.scale"` and `"quant.zero_point"` ahead of PEFT tags, followed by PEFT tags,
      then structural roles (`"head"`, `"attention.*"`, `"mlp.*"`, `"norm"`, `"embedding.*"`, `"block"`), with
      `"quant.latent"` as final fallback before `""`.

  - `src/meristax/finetune/labels.py` (Modify):

    - In `make_labeled_param_info_tree`: exclude `"quant.frozen"` leaves whenever `trainable_paths is None`.
    - In `_label_base`: route `"quant.scale"` to `base = "quant_scale"`, `"quant.zero_point"` to
      `base = "quant_zero_point"` before `_peft_label(info)`, and quantized PEFT `"quant.latent"` to
      `base = f"quant_latent_{peft_label}"`, returning
      `base if _uniform_learning_rates(config) else f"{base}_{_location_label(info, config)}"`; emit
      `f"quant_latent_{location}"` for non-PEFT `"quant.latent"` leaves while leaving float `f"{location}_decay"` and
      `f"{location}_no_decay"` labels unchanged.

  - `src/meristax/finetune/regularization.py` (Modify): Gate `mixout_tree` on
    `meristax.core.parameters.trainable_mask(tree, tagger=tagger)` (adding optional `tagger: Tagger | None = None`).

  - `src/meristax/finetune/inspection.py` (Modify):

    - Keep `report.parameters` 1-to-1 with physical `iter_param_leaves` and set
      `report.total_params = logical_param_count(model, inexact_only=True)`.
    - In `frozen_by_label`: skip `"quant.frozen"` leaves belonging to `FakeQuantized.quantizer.*` (`StaticQuantizer.*`,
      `LearnedQuantizer.base_scale`), and credit each `QArray`'s `math.prod(q.logical_shape)` once per container PyTree
      path `info.path[:-1]` under `_frozen_label(info)` (omitting zero-count entries so `defaultdict(int)` inserts no
      phantom `0` keys and `trainable_params + sum(frozen_by_label.values()) == total_params` holds across float, FP8,
      QAT, and INT4/NF4 models).
    - Compute `qfp = extract_quantization_fingerprint(model, include_compute_dtype=True)`: when `qfp is not None`, hash
      `model_signature` over `{"parameters": rows, "quantization_fingerprint": qfp}` and include
      `"quantization_fingerprint": qfp` in `plan_fingerprint`; when `qfp is None`, keep existing float `list` and `dict`
      payloads byte-identical.

  - `src/meristax/finetune/surgery.py` (Modify): Resolve logical owning modules via `logical_owner_slot` in
    `_resolve_single_module_path`.

  - `src/meristax/finetune/feature_extraction.py` (Modify): Check `has_unwrapped_quantized_nodes(model)` at entry to
    `extract_features` and `AttentionPoolingProbe.__call__`, raising `TypeError` naming
    `meristax.quantize.call_resolved` on direct unwrapped calls while permitting wrapped probes inside
    `call_resolved(..., checkpoint=True)`.

  - `tests/quantize/__init__.py` (Create) and `tests/quantize/test_tags_and_groups.py` (Create):

    - Assert `"lignax" not in sys.modules` in a subprocess after `import meristax` and pure-float `prepare_finetune` /
      `save_model` / `load_weights(..., dtype=jnp.bfloat16)`.
    - Verify lazy `lignax.leaf_roles` delegation (including `eqx.partition` trees), `"quant.frozen"` exclusion across
      masks / `update_ema_model` / `mixout_tree`, `evaluate_tagger` exact-path custom `"head"` and `FLAT_GRAPH_BUFFERS`
      matching, and `selectors.py` `LayerScale` `exclude=("*.scale",)` / `include=("*.scale",)` non-collision.
    - Verify role/label precedence, LLRD (`decay < 1.0`) and `head_lr_multiplier != 1.0` group splitting without
      `ValueError`, five disjoint non-PEFT `GroupSpec` families on asymmetric LSQ+, `quant_scales_trainable_spec` /
      `train_quant_scales`, and `TrainableReport` conservation
      (`trainable + sum(frozen_by_label.values()) == total_params` with zero phantom keys) across float, FP8, NF4, and
      LSQ+ models.

- **Checkpoint:**

  ```bash
  devenv shell -- uv run --with-editable <lignax-checkout> ty check src && \
  devenv shell -- uv run --with-editable <lignax-checkout> pytest tests/quantize/test_tags_and_groups.py tests/finetune tests/test_utils.py -q
  ```

#### 2. Quantization-Aware PEFT, QDoRA, Merge/Soup Guards, and Bundle Lineage

- **Files:** `src/meristax/finetune/peft/_compat.py` (Modify), `src/meristax/finetune/peft/_common.py` (Modify),
  `src/meristax/finetune/peft/lora.py` (Modify), `src/meristax/finetune/peft/dora.py` (Modify),
  `src/meristax/finetune/peft/ia3.py` (Modify), `src/meristax/finetune/peft/vera.py` (Modify),
  `src/meristax/finetune/peft/adapters.py` (Modify), `src/meristax/finetune/peft/scale_shift.py` (Modify),
  `src/meristax/finetune/peft/prefix.py` (Modify), `src/meristax/finetune/peft/prompts.py` (Modify),
  `src/meristax/finetune/merging.py` (Modify), `src/meristax/finetune/serialization.py` (Modify),
  `tests/quantize/test_peft.py` (Create).

- **Proposed Changes:**

  - `src/meristax/finetune/peft/_compat.py` (Modify):
    - Support 2D `QArray`/`FakeQuantized` (rejecting `QArray(packed=True)`) in `is_linear_like`, `linear_weight_shape`,
      and `linear_weight_dtype`.
    - Keep `linear_weight(module)` dense-only, backed by `require_dense_linear_weight(weight)` raising `ValueError` on
      `QArray`/`FakeQuantized`.
    - Update `hash_inexact_pytree`: traverse with `is_leaf=is_quantized_weight`; hash `path_to_str(path).encode()`; when
      `logical_ids_only` is `True`, hash `b"\0"` and `continue`; otherwise hash
      `canonical_quantized_bytes(leaf, include_values=include_values)`. When `include_head=False`, pass a
      `jax.ShapeDtypeStruct(logical_weight_shape(leaf), logical_weight_dtype(leaf))` proxy into `is_head_leaf`.
  - `src/meristax/finetune/peft/_common.py` (Modify): Update `resolve_module_targets` to resolve physical leaves via
    `logical_owner_slot(..., fields=owners)` (inheriting `meristax.finetune.selectors`'s `LayerScale`-safe matching),
    allow `QArray`/`FakeQuantized` containers in `writable(path)`, and guard `require_linear_base` with
    `require_dense_linear_weight` (`ValueError`).
  - PEFT wrapper marker `_is_peft_wrapper: ClassVar[bool] = True`:
    - Declare on all 17 base wrapper classes matching `MERGEABLE_PEFT_WRAPPERS + _UNMERGEABLE_PEFT_WRAPPERS`:
      `LoRALinear`, `LoRAFALinear`, `RandLoRALinear`, `FourierFTLinear`, `AdaLoRAModule`, `OrthogonalLinear`,
      `DoRALinear`, `IA3Linear`, `VeRALinear`, `ScaleShiftWrapper`, `SerialAdapterBlock`, `OutputAdapterModule`,
      `ParallelAdapterBlock`, `AdaptFormerBlock`, `PromptedModel`, `PrefixTunedModel`, and `PrefixAttention` (subclasses
      `LoRAMergedLinear` and `DoRAMergedLinear` inherit it). Exclude non-wrapper adapter submodules
      (`BottleneckAdapter`, `AdaptFormerAdapter`, `AdapterFusion`, `ScaleShift`, `PrefixProjection`).
  - Metadata read migrations across
    `meristax.finetune.peft.{lora, dora, ia3, vera, adapters, scale_shift, prefix, prompts}` and
    `meristax.finetune.serialization`:
    - Migrate all read-only `_compat.linear_weight(base)` calls (including bare validation in `LoRALinear.__init__`,
      `apply_fourierft`, `ia3.py`, and `OrthogonalLinear.__init__` / `_orthogonal_serialization_metadata` in
      `adapters.py`, while retaining runtime `_linear_weight(self.base)` inside `OrthogonalLinear`'s `_forward`,
      `effective_weight`, and `delta_weight`) to `linear_weight_shape(base)` and `linear_weight_dtype(base)`.
    - Migrate direct `.weight` / `eqx.is_array` reads in `scale_shift._infer_output_dim` (`logical_weight_shape`),
      `vera.py`, `ia3.py`, `lora.py`, `prefix._init_prefix`, `prompts._infer_dim` (`logical_weight_shape`),
      `prompts._prompt_from_embedding` (`materialize_weight_deterministic`), `prompts._holds_peft_wrappers` (delegate to
      shared `meristax.core._quantize.has_peft_wrappers`), and the 6 codec helpers in `meristax.finetune.serialization`
      (`_ia3_entry`, `_build_ia3_wrapper`, `_vera_entry`, `_build_vera_wrapper`, `_dora_entry`, `_build_dora_wrapper`).
  - `src/meristax/finetune/peft/lora.py` (Modify):
    - Allow `key: jax.Array | None = None` in `LoRALinear.__init__` when both `lora_A` and `lora_B` are supplied,
      raising `ValueError` when `key is None` and either factor is `None`.
    - Expose internal `_build_lora_wrapper` shared by `apply_lora` and `apply_loftq`, accepting `(base, config)` plus
      keyword-only `lora_A=None`, `lora_B=None`, `key=None`, `merged_qkv=False`, `projection_segments=()`, `rank=None`,
      `rank_mask=None`, `base_weight_delta=None`, and `metadata=()`.
    - Guard `_pissa_prepare` with `require_dense_linear_weight` before its `try:` block; in `load_lora_delta`, check
      `is_quantized_weight(getattr(module, "weight", None))` and raise `FineTuneBundleError` before calling
      `_linear_weight(module)` (noting `_unmerge_additive_lora` already short-circuits when `not module.merged`).
  - `src/meristax/finetune/peft/dora.py` (Modify):
    - Widen `DoRAConfig.norm_impl` to `Literal["auto", "dense", "factored"] = "auto"` and resolve `"auto"` per-module in
      `apply_dora` (`"factored"` on quantized bases, `"dense"` on float bases; `DoRALinear.__init__` continues
      validating `{"dense", "factored"}`).
    - In `_init_magnitude`, compute `base_dtype = linear_weight_dtype(base)` and
      `acc_dtype = jnp.promote_types(base_dtype, jnp.float32)`, materialize via
      `materialize_weight_deterministic(base.weight, out_dtype=acc_dtype)`, and return `norm.astype(base_dtype)`.
    - In `_direction_norm`, move FP32 upcasting into the `"dense"` branch and compute
      `acc_dtype = jnp.promote_types(weight.dtype, jnp.float32)` (preserving `float64` under `jax_enable_x64=True`).
    - On `"factored"`, compute `base_sq = jnp.einsum("ij,ij->i", weight, weight, preferred_element_type=acc_dtype)` and
      `base_cross` with `lora_A.astype(weight.dtype)` + `preferred_element_type=acc_dtype` (keeping small `(r, r)`
      `gram`, `cross`, `delta_sq` in `acc_dtype`).
    - Tag `projected` in both `DoRALinear.__call__` and `DoRALinear._dropout_weight_projection`, plus `base_cross` and
      `base_sq`, via `jax.ad_checkpoint.checkpoint_name(..., REMAT_SAVE_NAME)`.
    - Add `_common.require_linear_base(module.base, "DoRA")` to `_fold_dora`.
  - `src/meristax/finetune/peft/adapters.py` (Modify): Add `_common.require_linear_base(self.base, "Orthogonal")` to
    `OrthogonalLinear.merge` and to `OrthogonalLinear.unmerge` strictly after `if not self.merged: return self`.
  - `src/meristax/finetune/peft/scale_shift.py` (Modify): Add a rank-agnostic `is_quantized_weight(weight)` `ValueError`
    guard to `_fold_scale_shift`.
  - `src/meristax/finetune/merging.py` (Modify): Reject quantized model inputs (and quantized `vector.delta` on
    `TaskVector` routines) with `ValueError` at entry to all 12 public functions (`apply_task_vector`,
    `breadcrumbs_task_vector`, `dare_task_vector`, `fisher_merge`, `greedy_soup`, `interpolate_models`,
    `knots_task_vector`, `regmean_merge`, `task_vector`, `task_vector_bundle`, `ties_merge`, `uniform_soup`).
  - `src/meristax/finetune/serialization.py` (Modify):
    - Delete the unused `_bundle_quantization_fingerprint` placeholder; use `linear_weight_shape` in codec checks,
      `logical_param_count(..., inexact_only=True)` in `_param_count`, and add `spec.train_quant_scales` to
      `_trainable_spec` and `_require_base_for_unrepresented_trainables`.
    - In `save_delta`: set
      `ModelLineage.quantization_fingerprint = extract_quantization_fingerprint(metadata_base, include_compute_dtype=False)`
      and pass `metadata_base` into `_is_mergeable(bundle, base_model=metadata_base)` returning `False` when quantized.
    - In `_dtype_summary` and `_reject_unselected_changes`: traverse with `is_leaf=is_qarray`; accumulate physical
      `.size` across all non-`None` `QArray` children (`values`, `scale`, `zero_point`, `global_scale`) in
      `_dtype_summary` (keeping unrelated integer arrays such as `FourierFT.frequency_indices` excluded via
      `eqx.is_inexact_array` on non-`QArray` leaves), and check both `QArray.values` and integer `QArray.zero_point` in
      `_reject_unselected_changes`.
    - In `_check_bundle_lineage_consistency(bundle)`: verify `expected_quantization` is `None` or a `"sha256:"`-prefixed
      `str` matching `bundle.metadata.get("quantization_fingerprint")` when present.
    - In `load_delta`: enforce
      `bundle.lineage.quantization_fingerprint == extract_quantization_fingerprint(base_model, include_compute_dtype=False)`
      unconditionally prior to `_codec_for_load(...).load(...)` across all 8 `DeltaCodec`s, raising
      `FineTuneBundleError` on mismatch.
  - `tests/quantize/test_peft.py` (Create):
    - Verify finite forward outputs and gradients on bias-free (including `MXFP4` `float8_e8m0fnu`) and biased quantized
      PEFT across all 13 PEFT methods (`Prefix`, `ScaleShift` on `Conv`, `Prompt` on quantized `token_embed`), and
      assert `_is_peft_wrapper` class parity against `MERGEABLE_PEFT_WRAPPERS + _UNMERGEABLE_PEFT_WRAPPERS`.
    - Verify QDoRA `norm_impl="auto"`, step-0 output equivalence (`atol=1e-5` FP32, `atol=1e-2` BF16), deterministic
      stochastic `FakeQuantized` init, `float64` preservation under `jax_enable_x64=True`, and BF16 float32 `einsum`
      norms.
    - Verify merge/soup/unmerge guards: no-op unmerge in `strip_lora` and `OrthogonalLinear.unmerge`; `ValueError` on
      `merge_peft`, `merge_dora`, `OrthogonalLinear.merge`, `_fold_scale_shift`, `_pissa_prepare`, and all 12
      `meristax.finetune.merging` functions (including `TaskVector.delta`); `FineTuneBundleError` on direct
      `load_lora_delta` PiSSA load.
    - Verify bundle lineage across all 8 `DeltaCodec`s: `save_delta`/`load_delta` (`base_model=None` and explicit),
      pre-codec `FineTuneBundleError` on `quantization_fingerprint` mismatch, `lignax.with_compute_dtype` reload
      invariance vs. float-leaf recast rejection, `architecture_hash` invariance across quantized value updates,
      `FakeQuantized` `hash_inexact_pytree` / `encoder_array_digest` mutation sensitivity, `_is_mergeable is False`,
      `_dtype_summary` covering all `QArray` children, `_reject_unselected_changes` catching `values`/`zero_point`
      edits, and four-state `extract_quantization_fingerprint` sensitivity.

- **Checkpoint:**

  ```bash
  devenv shell -- uv run --with-editable <lignax-checkout> ty check src && \
  devenv shell -- uv run --with-editable <lignax-checkout> pytest tests/quantize/test_peft.py tests/finetune -q
  ```

#### 3. Public `meristax.quantize` Package

- **Package exposure:** `src/meristax/__init__.py` remains unchanged; callers import `import meristax.quantize as mxq`
  directly (matching `meristax.finetune`) so `import meristax` never imports `lignax`.

- **Files:** `src/meristax/quantize/__init__.py` (Create), `src/meristax/quantize/_plan.py` (Create),
  `src/meristax/quantize/_resolve.py` (Create), `src/meristax/quantize/_loftq.py` (Create),
  `src/meristax/quantize/EGM.md` (Create), `tests/data/loftq_peft_reference.json` (Create),
  `tests/quantize/test_weight_plan.py` (Create), `tests/quantize/test_call_resolved.py` (Create),
  `tests/quantize/test_loftq.py` (Create).

- **Proposed Changes:**

  - `src/meristax/quantize/__init__.py` (Create): Export `__all__ = ["apply_loftq", "call_resolved", "weight_plan"]`.
  - `src/meristax/quantize/_plan.py` (Create):
    - Validate `type(min_in_features) is int and min_in_features >= 1` and reject models already holding any
      `QArray`/`FakeQuantized` leaf with `ValueError` (naming `lignax.QuantPlan(rules=[...])` for multi-rule
      composition).
    - Walk `eqx.nn.Linear.weight` (plus `groups == 1` `eqx.nn.Conv.weight` when `allow_conv=True`), excluding modules
      under `_is_peft_wrapper` ancestors (via `is_peft_wrapper`, without importing `meristax.finetune`), leaves tagged
      `"norm"`, `"bias"`, `"ssm"`, `"block.layer_scale"`, `"buffer"`, `"quant.frozen"`, PEFT adapter tags, `"head"`
      (unless `include_head=True`), or `"embedding"` / `"embedding.*"` (unless `include_embeddings=True`) resolved via
      `meristax.core.tags` and `meristax.core.parameters`, as well as `eqx.nn.ConvTranspose` and
      `meristax.core.layers.ffn.WeightNormLinear`.
    - On `ndim > 2` `Conv`, inspect `gran = level.granularity` across every `ScaleLevel` in `spec.encoding.scales`:
      adapt `Channel((-1,))` on `spec.encoding.scales[0].granularity` to `Channel(tuple(range(-(ndim - 1), 0)))` via
      nested `dataclasses.replace` on `ScaleLevel`, `Encoding`, and `QSpec`; skip `Block2D` when
      `any(ndim + a >= 2 for a in gran.axes)` and skip `Block` when `ndim + gran.axis >= 2` or any axis in
      `gran.reduce_axes` satisfies `ndim + a >= 2`.
    - Check `min_in_features` and `adapted_spec.encoding.layout(weight.shape, weight.dtype)` (after `Conv` adaptation);
      intersect optional `TargetSpec` via lazy `resolve_module_targets`; encode leaf paths via
      `lignax.errors.format_key_path` with per-segment `glob.escape`.
    - Group paths by adapted `QSpec` into
      `Rule(predicate=Pattern(paths[0]) if len(paths) == 1 else Or(tuple(Pattern(p) for p in paths)), spec=adapted_spec)`;
      raise `ValueError` summarizing filter reasons if empty.
  - `src/meristax/quantize/_resolve.py` (Create):
    - Pass through `fn(model)` on pure-float models; reject `QArray(packed=True)` (`ValueError`); call `lignax.resolve`
      directly when `checkpoint=False`.
    - Under `checkpoint=True`:
      - Collect selected projection key-paths (`(eqx.nn.Linear, eqx.nn.Conv)` or enclosing `_reads_base_weight = True`
        PEFT wrappers containing quantized weights), stopping recursion inside `meristax.core.implicit.DEQBlock` and
        `meristax.core.implicit.DEQCell`.
      - Resolve quantized leaves outside those selected prefixes once at root paths via `lignax.resolve`.
      - Replace each selected node with
        `_ResolvedLayer(layer=node, quant_key=key, partition_axes=partition_axes, prefix=format_key_path(key_path))`.
    - Implement `_ResolvedLayer`:
      - Declare `_is_resolution_wrapper: ClassVar[bool] = True`; delegate `_needs_key` and static dataclass fields
        (`f.metadata.get("static", False)`) in `__getattr__`.
      - In `__call__(*args, **kwargs)`, partition
        `dyn, stat = eqx.partition((self.layer, self.quant_key, args, kwargs), eqx.is_array)` and run
        `jax.checkpoint(fn, policy=jax.checkpoint_policies.save_only_these_names(REMAT_SAVE_NAME))(dyn)`.
      - Inside `fn(d)`, apply `d = jax.lax.optimization_barrier(d)`, recombine
        `lyr, qk, c_args, c_kwargs = eqx.combine(d, stat)`, and return
        `lignax.resolve(lyr, key=qk, partition_axes=self.partition_axes, prefix=self.prefix)(*c_args, **c_kwargs)`.
  - `src/meristax/quantize/_loftq.py` (Create):
    - Upfront validation: raise `ValueError` on `num_iters < 1`, `lora_config.rank < 1`, invalid `svd`, models holding
      any `QArray`/`FakeQuantized` leaf or `_is_peft_wrapper` module (`has_peft_wrappers`),
      non-`{LoRAConfig, RsLoRAConfig}` configs (`init != "kaiming_A_zero_B"`, `alpha <= 0`,
      `rank > min(out_features, in_features)`), non-dynamic range (`Fixed`/`Learned`), `rounding != "nearest"`, empty
      $\text{target} \cap \text{plan}$, or `key is None` when `svd == "lowrank"` or
      $\text{target} \setminus \text{plan}$ is non-empty; raise `TypeError` on non-linear modules in
      $\text{target} \cap \text{plan}$ or $\text{target} \setminus \text{plan}$.
    - PRNG schedule: sort paths lexicographically; split `key` across $\text{target} \cap \text{plan}$ (sub-split per
      `(layer_idx, iter_idx)` when `svd="lowrank"`) and $\text{target} \setminus \text{plan}$.
    - `svd="lowrank"`: QR-stabilized subspace iteration (`oversampling = 8`, `n_iter = 2` in `float32`, matching PyTorch
      `torch.svd_lowrank`), falling back to exact `jnp.linalg.svd` whenever
      `rank + oversampling >= min(out_features, in_features)`.
    - Four partitions (with `eff_cd = orig_weight.dtype if compute_dtype is None else compute_dtype`):
      - $\text{target} \cap \text{plan}$: derive
        `s = lora._scaling(lora_config.scaling, lora_config.alpha, lora_config.rank)`,
        `merged_qkv = targets.is_fused_qkv(path)`, and
        `projection_segments = lora._projection_segments_for_target(...)`; stream one matrix onto `device` for `float32`
        alternating quantization `lignax.quantize(W_phys - delta_phys, spec, compute_dtype=eff_cd)` in physical layout
        (`delta_phys = (s * B @ A).T` when `fan_in_fan_out=True`) plus SVD on logical `(out_features, in_features)`
        residual $R_t$ with `projection_segments` row masking; wrap via
        `meristax.finetune.peft.lora._build_lora_wrapper(..., metadata=(("method", "loftq"), ("num_iters", str(num_iters)), ("svd", svd)))`
        casting `lora_A` and `lora_B` to `eff_cd`.
      - $\text{plan} \setminus \text{target}$: quantize via `lignax.quantize(..., compute_dtype=eff_cd)`, placed on
        `device`.
      - $\text{target} \setminus \text{plan}$: wrap via `_build_lora_wrapper` matching float base weight dtype, placed
        on `device`.
      - Remaining unmatched array leaves (`eqx.is_array`): place on `device` when `device is not None`.
  - `src/meristax/quantize/EGM.md` (Create): Document `meristax.quantize` exports (`weight_plan`, `call_resolved`,
    `apply_loftq`), one-way import DAG invariants, `_ResolvedLayer` / `_reads_base_weight` rematerialization contract,
    and package verification command.
  - `tests/data/loftq_peft_reference.json` (Create): Deterministic float32 JSON fixture (`metadata`: `peft_version`,
    `seed=0`, `format="nf4"`, `rank=4`; `cases`: `num_iters` in `{1, 5}` with `weight`, `q_dequant`, `lora_A`, `lora_B`,
    `reconstruction_mse`) generated from `huggingface/peft` `loftq_init` (document provenance in
    `tests/data/README.md`).
  - `tests/quantize/test_weight_plan.py` (Create):
    - Verify all five modalities, `allow_conv=True` per-channel `Conv` adaptation, `Block2D` and spatial-axis `Block` /
      `reduce_axes` skip across multi-level `ScaleLevel`s, `len(plan.rules) <= 4` on >1,000-leaf models, literal
      glob-character escaping, `_is_peft_wrapper` exclusion with `"meristax.finetune" not in sys.modules` when
      `target is None`, `ConvTranspose` / `WeightNormLinear` exclusions, and `ValueError` on already-quantized models,
      empty matched plans, and invalid `min_in_features`.
  - `tests/quantize/test_call_resolved.py` (Create):
    - Verify `checkpoint=False` vs. `checkpoint=True` forward/gradient equivalence (`atol=1e-5` FP32, `atol=1e-2` BF16)
      and bit-identical stochastic QAT draws across all five modalities (including `MaskedKeyAttention`, `Sam3`
      `_parameter_dtype` with nested `_ResolvedLayer`, `DoRALinear(dropout > 0, inference=False)` under `jax.vmap`,
      `OrthogonalLinear`, `DEQ` exclusion, `BlockChunk(checkpoint=True)`, and probes inside `call_resolved`).
    - Lower via `eqx.partition` + `@jax.jit` to assert `compiled.memory_analysis().temp_size_in_bytes` under
      `checkpoint=True` stays invariant across depth doubling ($N \to 2N$, `< 1.15x`) and `< 0.35x` `checkpoint=False`
      on multi-block `QLoRA`, `QDoRA`, and `OrthogonalLinear`, and `compiled.cost_analysis()["flops"]` stays `<= 1.05x`
      `checkpoint=False` on `QLoRA`/`QDoRA`.
    - Verify `TypeError` on direct `extract_features` / `AttentionPoolingProbe`, positive non-constant-folded
      `cost_analysis` FLOPs/bytes on quantized and stochastic `FakeQuantized` models, and `ValueError` on
      `QArray(packed=True)`.
  - `tests/quantize/test_loftq.py` (Create):
    - Verify `svd="full"` matches `loftq_peft_reference.json` (`atol=1e-4` on reconstructed `dequant(Q) + s * B @ A` for
      both `LoRAConfig` and `RsLoRAConfig` at arbitrary `alpha > 0`, plus raw `(A, B)` `atol=1e-4` parity at
      `alpha == rank`).
    - Verify `svd="lowrank"` achieves reconstruction MSE `<= 1.05x` of `svd="full"`, plus `projection_segments`,
      physical-layout `fan_in_fan_out=True`, partial overlap ($\text{target} \setminus \text{plan}$ with and without
      `key`), `compute_dtype` preservation on BF16 models, `device=` placement of all `eqx.is_array` leaves, and every
      upfront `ValueError` / `TypeError` guard.

- **Checkpoint:**

  ```bash
  devenv shell -- uv run --with-editable <lignax-checkout> ty check src && \
  devenv shell -- uv run --with-editable <lignax-checkout> pytest tests/quantize/test_weight_plan.py tests/quantize/test_call_resolved.py tests/quantize/test_loftq.py -q
  ```

#### 4. Host-Streamed Packed `safetensors` Checkpoints and Hub Cards

- **Files:** `src/meristax/_io.py` (Modify), `src/meristax/_safetensors.py` (Modify), `src/meristax/serialization.py`
  (Modify), `src/meristax/finetune/serialization.py` (Modify), `src/meristax/_hub.py` (Modify),
  `tests/quantize/test_quantized_checkpoints.py` (Create).

- **Proposed Changes:**

  - `src/meristax/_io.py` (Modify): Add `optional_fields: Collection[str] = ()` to `parse_document` and
    `require_fields`.
  - `src/meristax/_safetensors.py` (Modify):
    - Centralize host extraction in `_host_array(tensor)`: return `np.ascontiguousarray(tensor.to_host_array())` when
      present; for `jax.Array` with `any(d.platform != "cpu" for d in tensor.devices())`, wrap `jax.devices("cpu")` in
      `try ... except RuntimeError` and transfer via `jax.device_put(tensor, cpu[0])` when a CPU backend is available
      else `jnp.copy(tensor)` (retaining neither duplicate device buffers nor JAX `_npy_value` host-cache entries on the
      source array: zero extra device allocation with a CPU backend, single-leaf transient copy under CUDA-only
      `JAX_PLATFORMS=cuda`); preserve the zero-copy CPU fast path and return `np.ascontiguousarray(...)`. Host-encoder
      proxies delegate raw extraction to `_host_array`.
    - Unify private `read_tensors`'s callback signature to `put(name: str, array: np.ndarray)` across its two internal
      callers (`meristax.serialization._Checkpoint.read` and `meristax.finetune.serialization._Artifact.fields`).
  - `src/meristax/finetune/serialization.py` (Modify): Update `_Artifact.fields`'s internal
    `_adopt(name: str, array: np.ndarray) -> jax.Array` callback alongside `read_tensors`.
  - `src/meristax/serialization.py` (Modify):
    - Add `quantization: dict[str, Any] | None = None` to `CheckpointInfo`; pass `optional_fields=("quantization",)` in
      `_parse_config` (leaving `_CONFIG_FIELDS` unchanged); validate optional `config.json["quantization"]`
      (`{"schema_version": 1, "weights": ..., "fingerprint": ...}`), rejecting explicit `"quantization": null` and any
      unknown keys with `ValueError`; rely on shard `__metadata__["config_sha256"]` without repeating quantization
      fields in shard headers.
    - Share `_validate_quantization_headers(manifest, headers, limits)` across `inspect_checkpoint(path, model=None)`,
      `inspect_checkpoint(path, model=m)`, and `_restore`: reject empty `manifest.entries`, 0D sub-byte entries, stray
      extra headers under `f"{path}."` or bare `path`, mismatched packed wire shapes/dtypes, and unpacked
      `CheckpointLimits` violations prior to reading tensor bytes.
    - In `save_model`:
      - Reject `FakeQuantized`, 0D sub-byte `QArray`, `QArray(packed=True)`, and quantized models holding any
        `_is_peft_wrapper` submodule (`has_peft_wrappers`) with `ValueError`.
      - Split `_require_storable` into `_require_concrete_unaliased(tensors | (state_tensors or {}))` on original arrays
        before proxy wrapping, then `require_storable_dtype` on `wire_tensors | (state_tensors or {})`, passing
        `wire_tensors` into `_weights_metadata`, `plan_shards`, `tensor_bytes`, and `write_safetensors`.
      - Encode sub-byte `values` via `lignax.packing.pack_values_host` and widened sub-byte `zero_point` as `np.int8`
        (signed `IntFormat`) or `np.uint8` (unsigned `IntFormat`); verify `tensor_name(key_path) == lignax_path`
        bijection from `lignax.paths.iter_tree_leaves`; omit `"quantization"` on float models.
    - In `_restore` and `inspect_checkpoint(..., model=m)`:
      - Share `_prepare_quantized_template` and `_wire_expected(expected, manifest)`: evaluate custom-tagger `is_head`
        on logical manifest paths, prune mismatched `"head"` entries (when `ignore_mismatched_head=True`) and
        missing/unexpected non-head names (when `not strict`), check `tuple(leaf.shape) == entry.logical_shape` on float
        leaves before converting via `entry.encoding.layout(..., packed=False)`, validate existing
        `QArray(packed=False)` leaves in place, and reject `FakeQuantized` / `QArray(packed=True)` templates
        (`ValueError`).
      - Enforce `CheckpointLimits` on unpacked abstract template shapes and byte counts before `read_tensors`.
      - Pass wire-projected `wire_expected`, `exact_dtype_names` (requiring exact wire dtype equality on every `QArray`
        leaf), and `logical_parents` (mapping unpruned physical child tensor names to
        `(entry.path, ShapeDtypeStruct(entry.logical_shape, jnp.dtype(entry.compute_dtype)))` for custom-tagger
        `is_head`) into `_match`, retaining unpacked `expected` for `_kept_values`.
      - Collect `kept_qarray_names` from all `QArray` leaves in the finalized template; update
        `_Placement.put(name, value)` and `_kept_values` to pass `(name, value)` and skip `dtype=` casting for
        `name in kept_qarray_names`.
      - Stream host unpack via
        `lignax.packing.unpack_values_host(packed_values=arr, fmt=fmt, pad_last=pad_last, align_bytes=64)` (`bits <= 4`
        `values`), bounds-check widened `bits <= 4` `zero_point` directly in `int8`/`uint8` via
        `bool(np.any((arr < int(fmt.qmin)) | (arr > int(fmt.qmax))))` before casting via
        `np.dtype(jnp.dtype(fmt.native_dtype))`, and validate `bits >= 5` `QArray.values` and `bits >= 5`
        `QArray.zero_point` via `lignax.packing.validate_codes_host` before `jax.device_put(..., device)` (uniform
        replicated `NamedSharding` `PartitionSpec()`; per-leaf sharding PyTrees out of scope).
      - Call `lignax.with_compute_dtype(model, dtype)` strictly when `dtype is not None and kept_qarray_names` (keeping
        pure-float `dtype=` loads free of `lignax` imports).
  - `src/meristax/_hub.py` (Modify): Add `"quantized"` tag in `render_model_card` when `config.get("quantization")` is
    present, emitting `meristax.quantize.call_resolved(loaded, ...)` for stateless checkpoints and
    `model, state = meristax.from_pretrained_with_state(...)` followed by `meristax.quantize.call_resolved(model, ...)`
    when `config["has_state"]` is `True`.
  - `tests/quantize/test_quantized_checkpoints.py` (Create):
    - Verify pure-NumPy host pack/unpack bit-identity vs. `lignax.pack_tree` / `unpack_tree`, 64-byte output alignment,
      and byte-identical float checkpoints.
    - Verify exact leaf round-trips across NF4, INT4 (symmetric and asymmetric sub-byte `zero_point`), INT5–7, INT8,
      FP8, MXFP4, NVFP4, sharded, and stateful models; pre-quantized `load_weights(q_model)`; `inspect_checkpoint(path)`
      with `model=None`, float `model`, and quantized `model`.
    - Verify pre-proxy `_require_concrete_unaliased` `ValueError`, 4-CPU virtual mesh replicated `NamedSharding`,
      `strict=False` and `ignore_mismatched_head=True` with custom-tagger `is_head` on pruned quantized head children,
      and `dtype=jnp.bfloat16` updating `compute_dtype` without casting payloads or scales.
    - Verify fail-closed `ValueError` on unpacked `CheckpointLimits` violations, key-path bijection mismatches, empty
      `PlanManifest`, explicit `"quantization": null`, 0D sub-byte entries, stray extra shard headers,
      `QArray(packed=True)`, out-of-range widened `bits <= 4` `zero_point`, out-of-range `bits >= 5` narrow-int /
      codebook codes, non-zero trailing pad bits, and `_is_peft_wrapper` quantized saves.

- **Checkpoint:**

  ```bash
  devenv shell -- uv run --with-editable <lignax-checkout> ty check src && \
  devenv shell -- uv run --with-editable <lignax-checkout> pytest tests/quantize/test_quantized_checkpoints.py tests/test_serialization.py tests/test_stateful_serialization.py tests/test_checkpoint_expectations.py tests/finetune/test_serialization_bundle.py tests/finetune/test_serialization_deltas.py -q
  ```

#### 5. Documentation, Distribution Smoke Tests, and Blueprint Sync

- **Files:** `tests/data/README.md` (Modify), `tests/test_distribution.py` (Modify), `docs/quantization.md` (Create),
  `README.md` (Modify), `docs/index.md` (Modify), `docs/checkpoints.md` (Modify), `docs/precision.md` (Modify),
  `docs/finetuning/lora.md` (Modify), `docs/finetuning/serialization.md` (Modify), `docs/finetuning/with_auxinax.md`
  (Modify), `docs/finetuning/api/` (Modify), `src/meristax/EGM.md` (Modify), `src/meristax/core/EGM.md` (Modify),
  `src/meristax/finetune/EGM.md` (Modify), `src/meristax/finetune/peft/EGM.md` (Modify), `src/meristax/vision/EGM.md`
  (Modify), `src/meristax/vision/layers/EGM.md` (Modify), `src/meristax/vision/models/sam3/EGM.md` (Modify).

- **Proposed Changes:**

  - `docs/quantization.md` (Create): Document QAT (LSQ / LSQ+ / ParetoQ / E2E-QP), QLoRA, QDoRA, LoftQ, mixed-precision
    `lignax.QuantPlan(rules=(*plan_a.rules, *plan_b.rules))` composition, packed `safetensors` checkpoints, custom PEFT
    wrapper `_reads_base_weight` / `_is_peft_wrapper` class-marker contracts, 7B LoftQ host-RAM prerequisites, and
    `T = 1` shared-base vs. `T >= 2` stripped-base save contracts.
  - `README.md` (Modify), `docs/index.md` (Modify), `docs/checkpoints.md` (Modify), `docs/precision.md` (Modify),
    `docs/finetuning/lora.md` (Modify), `docs/finetuning/serialization.md` (Modify), `docs/finetuning/with_auxinax.md`
    (Modify), `docs/finetuning/api/` (Modify): Use `mxq` / `mxft` aliases throughout; keep untagged `python` fences
    offline and tiny for `tests/test_docs_snippets.py`, tagging Auxinax snippets in `docs/finetuning/with_auxinax.md`
    with `docs-test:requires=optax,auxinax`; regenerate `docs/finetuning/api/` via
    `docs/finetuning/generate_api_reference.py`.
  - `tests/data/README.md` (Modify): Document `tests/data/loftq_peft_reference.json` schema and generation command.
  - `tests/test_distribution.py` (Modify): Add built-wheel smoke check asserting `import meristax` does not import
    `lignax`.
  - Per-directory `EGM.md` blueprints (Modify): Sync `src/meristax/EGM.md`, `src/meristax/core/EGM.md`,
    `src/meristax/finetune/EGM.md`, `src/meristax/finetune/peft/EGM.md`, `src/meristax/vision/EGM.md`,
    `src/meristax/vision/layers/EGM.md`, and `src/meristax/vision/models/sam3/EGM.md`.

- **Checkpoint:**

  ```bash
  devenv shell -- uv run --with-editable <lignax-checkout> pytest tests/quantize tests/finetune tests/test_docs_snippets.py -q && \
  devenv shell -- uv run --with-editable <lignax-checkout> python docs/finetuning/generate_api_reference.py --check
  ```

#### 6. Packaging, Lockfile, and Minimum-Dependency CI Checks

- **Files:** `pyproject.toml` (Modify), `uv.lock` (Modify), `.gitlab-ci.yml` (Modify).

- **Proposed Changes (after `lignax v0.1.1` PyPI release):**

  - `pyproject.toml` (Modify): Add `"lignax>=0.1.1,<0.2.0"` to `[project.dependencies]` in alphabetical order.
  - `uv.lock` (Modify): Relock via `.devenv/profile/bin/uv lock`.
  - `.gitlab-ci.yml` (Modify): Extend `test:minimum-dependencies` to verify
    `importlib.metadata.version("lignax") == "0.1.1"`. Keep `tests/ci_shards.py` unchanged (`tests/finetune/*` runs in
    `"finetune"` and `tests/quantize/*` runs in `"other"`).

- **Checkpoint:**

  ```bash
  devenv shell -- uv run python tests/ci_shards.py validate && \
  devenv shell -- uv build --clear --no-sources && \
  devenv shell -- uv run pytest tests/test_distribution.py tests/test_package_metadata.py -n 0 -q
  ```

### Verification Plan

- **Static & Docs Checks:**

  ```bash
  devenv shell -- uv run ruff check src tests examples models
  devenv shell -- uv run ruff format --check src tests examples models
  devenv shell -- uv run mdformat --check --wrap 120 ./*.md LICENSES docs examples models src tests
  devenv shell -- uv run ty check src
  devenv shell -- uv run python tests/ci_shards.py validate
  devenv shell -- uv run python docs/finetuning/generate_api_reference.py --check
  ```

- **Offline & Virtual-Mesh Test Suites:**

  ```bash
  devenv shell -- uv run pytest tests/quantize tests/finetune tests/test_serialization.py \
    tests/test_stateful_serialization.py tests/test_checkpoint_expectations.py \
    tests/test_utils.py tests/test_docs_snippets.py -q
  XLA_FLAGS=--xla_force_host_platform_device_count=4 \
    devenv shell -- uv run pytest tests/quantize/test_quantized_checkpoints.py -k sharding -n 0 -q
  ```

- **Packaging & Distribution** (requires `lignax>=0.1.1` on PyPI or a local `--find-links` wheelhouse):

  ```bash
  devenv shell -- uv build --clear --no-sources
  devenv shell -- uv run pytest tests/test_distribution.py tests/test_package_metadata.py -n 0 -q
  ```

- **Serial Compile-Time Qualification** (run outside parallel `pytest-xdist` workers per `docs/performance.md`): measure
  cold-compile median across 3 fresh-process lowers of `call_resolved(..., checkpoint=True)` vs. `checkpoint=False` on a
  synthetic 12-block ViT (`img_size=224`, `patch_size=16`, `dim=384`, `num_heads=6`, `depth=12`, NF4 QLoRA `r=16`),
  confirming the ratio stays `<= 2.5x`.

- **Isolated Cross-Library Smoke Loop:** Create a clean temporary environment (`uv venv <tmp-venv>` followed by
  `uv pip install --python <tmp-venv> -e <lignax-checkout> -e <auxinax-checkout> -e .`) and verify ViT 4-bit QAT (LSQ+,
  ParetoQ, E2E-QP) and NF4 QLoRA end-to-end against `auxinax.finetune.validate_plan` and
  `auxinax.finetune.compile_groups`; also verify `RNGStreams.quantization` (when testing against an `auxinax` checkout
  implementing `docs/designs/01-quantization-routing-and-steps.md`) and
  `auxinax.integrations.lignax.make_trainable_clip_latent` (when testing against `auxinax`
  `docs/designs/02-lignax-integration-and-qat.md`).

______________________________________________________________________

*Drafted with EGM*
