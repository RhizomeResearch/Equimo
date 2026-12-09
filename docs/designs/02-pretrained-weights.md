# Pretrained Weights, Checkpoint Format, and Hugging Face Hub Organization for Meristax

- **Author:** clementpoiret
- **Status:** Draft
- **Date:** 2026-12-08

______________________________________________________________________

## Overview

This design defines the checkpoint format, Hugging Face Hub organization, download and loading runtime, and one-time
migration from `poiretclement/equimo` for `meristax`. It covers four connected surfaces:

- **Checkpoint format:** An uncompressed directory layout (`config.json` plus named `model.safetensors`, sharded past 4
  GiB) used uniformly across pretrained Hub repositories, local `save_model` checkpoints, stateful Equinox models
  (`eqx.nn.State`), PMT checkpoints, and `meristax.finetune` delta and calibration artifacts.
- **Hugging Face Hub organization:** The `RhizomeResearch` organization (`https://huggingface.co/RhizomeResearch`)
  hosting ungated per-variant repositories (with component subfolders for multi-component systems such as SAM 3.1 and
  TIPS), curated through pinned Hub Collections, linked to upstream repositories with `base_model`, and registered under
  `library_name: meristax`.
- **Loading and verification runtime:** Zero-allocation template tracing (`eqx.filter_eval_shape`), streamed `mmap`
  loading straight to caller-selected `dtype` and `device`/`sharding`, lazy-imported `huggingface_hub` (`hf-xet`)
  transport, per-repository commit and SHA-256 manifest pinning, and configurable warm-cache verification.
- **Cross-account migration:** A one-time migration path that reads the 136 verified checkpoints and tokenizer from
  frozen `poiretclement/equimo`, re-exports them without older-layout stored leaves (pre-2.8 computed tables and
  TabPFN's always-zero norm biases), publishes them under a potentially separate Hugging Face login with explicit token
  preflight checks, records source provenance in each `config.json`, and deletes the temporary migration script once
  verification passes.

## The Problem

The current pretrained-weight distribution in `poiretclement/equimo` and its `.tar.lz4` + `weights.eqx` checkpoint
format create operational, legal, performance, and developer-experience failures as the library moves to `meristax`:

- **Single-repository license collision:** All 136 checkpoints across 12 families sit in one personal repository
  declared `license: other`, even though those families carry distinct terms (Apache 2.0, BSD 3-Clause, CC BY 4.0, CC
  BY-NC 4.0, FAIR Noncommercial Research License v1, DINOv3 License, SAM License, and TABPFN-3 License v1.0). Hub
  license badges, per-model attribution, and per-model compliance cannot be expressed accurately in one repository.
- **No Hub discoverability or community symmetry:** Models inside `models/default/<family>/` do not appear in Hugging
  Face model search, lack per-model cards and download counts, do not show up on upstream model pages via `base_model`,
  and cannot use `library_name` code snippets or the Safetensors tensor viewer. Users who fine-tune a model cannot push
  their checkpoint in the same root-level layout that official models use.
- **High I/O and memory amplification on load:**
  - Packing float32/bfloat16 weights into `.tar.lz4` achieves minimal compression while doubling on-disk cache size
    (cached `.tar.lz4` plus `.tar.lz4.extracted/weights.eqx`) and breaking Hub Xet chunk deduplication and `mmap`.
  - Every warm cached load hashes the full `.tar.lz4` archive, copies `weights.eqx` into a `SpooledTemporaryFile` in
    `/tmp` past 64 MiB while hashing it again, scans NPY headers, and reads the copy again into memory. Loading a 28 GB
    `dinov3_vit7b16` checkpoint performs roughly 70–85 GB of sequential I/O before tensors reach an accelerator.
  - Pretrained factories currently allocate and randomly initialize all parameters (`model_cls(**cfg, key=key)`) before
    deserializing weights, causing 2× peak device memory and wasted initialization compute.
- **Fragile positional weight streams:** `eqx.tree_serialise_leaves` writes unnamed arrays strictly by PyTree traversal
  order. Removing computed buffers (RoPE frequencies and Swin coordinate tables) and TabPFN's always-zero norm `bias`
  broke positional compatibility across checkpoints and required `_legacy_layouts.py` plus CPU recomputation and zero
  checks. Positional streams also prevent head-mismatch loading (for example, loading a pretrained ConvNeXt backbone
  with `num_classes=10`) and bind stateful `eqx.nn.State` entries to implicit order rather than stable module paths.
- **Coupled revisions and raw HTTP transport:** One global `DEFAULT_REPOSITORY_REVISION` couples all 136 checkpoints and
  tokenizers, so updating one model bumps the revision for everything. Downloading via raw `requests.get` cannot use
  `HF_TOKEN` for private or gated repositories, `HF_HUB_OFFLINE`, `HF_ENDPOINT`, shared Hugging Face caches, or `hf-xet`
  chunked transfers.

## Goals

- **Unified uncompressed checkpoint format:** Store all `meristax` base checkpoints, stateful models (`eqx.nn.State`),
  PMT checkpoints, and fine-tuning/calibration artifacts using JSON metadata plus named `safetensors` files (sharded at
  4 GiB max per shard), eliminating `lz4` and positional `.eqx` streams across the package.
- **Cross-process stateful model support:** Save and reload Equinox modules paired with `eqx.nn.State` (including
  `ReferenceBatchNorm` in `PMT` and user-defined stateful modules) deterministically across separate Python processes
  and enclosing wrapper classes without coupling to Equinox's internal `State._state` markers or positional
  `FlattenedIndexKey` order.
- **Low-memory, low-latency loading:**
  - Pretrained factory calls trace shapes with `eqx.filter_eval_shape` and stream tensors from `mmap` directly to the
    target `dtype` and `device`/`sharding`, keeping peak accelerator memory at 1× the target-dtype model size (for
    example, loading a 28 GB fp32 checkpoint with `dtype=jnp.bfloat16` allocates at most ~14 GB on device).
  - Warm cached loads avoid archive decompression and `/tmp` staging copies, keeping on-disk cache overhead at 1× weight
    size.
  - `import meristax` pays zero `huggingface_hub` import latency (lazy import on Hub operations only).
- **Symmetric, forgiving developer API:** Support both factory-first (`dinov2_vits14_reg(pretrained=True)`) and
  Hub-first (`from_pretrained(...)`) loading across short variant IDs, `RhizomeResearch/<slug>` repos, third-party
  repos, `subfolder=` multi-component repos, and local paths; support controlled partial loading (head mismatch /
  `strict=False`) and `push_to_hub(...)`.
- **`RhizomeResearch` HF Organization with accurate metadata:** Host all 136 pretrained models under `RhizomeResearch/*`
  (`https://huggingface.co/RhizomeResearch`, ungated, with per-repo `LICENSE`, `NOTICE`, `base_model`,
  `library_name: meristax`, and pinned HF Collections), keeping `poiretclement/equimo` frozen for existing `equimo==2.x`
  users.
- **Supply-chain integrity with configurable warm checks:** Pin every built-in model in
  `src/meristax/_hub_manifest.json` by `repo_id`, optional `subfolder`, 40-character immutable commit SHA, and per-file
  SHA-256. Verify SHA-256 on every download, enforce `CheckpointLimits` on `safetensors` headers before array
  allocation, and provide configurable warm-cache verification (`fast` vs `strict`).
- **Safe cross-account migration with full cleanup:** Migrate all 136 checkpoints and the TIPS SentencePiece tokenizer
  under an explicit target HF login/token (never ambient CLI credentials), drop older-layout stored leaves (pre-2.8
  computed tables and TabPFN's always-zero norm biases, rejecting any stored value that differs from what Meristax
  computes) and v2-alpha compatibility code, record source archive provenance in every migrated `config.json`, verify
  bit-exact output parity between each source checkpoint, as current Meristax loads it, and its re-export, and delete
  the temporary migration script once migration finishes.

## Non-Goals

- **Backward compatibility with `equimo` `.tar.lz4` / v2-alpha / older-layout checkpoints at runtime:** `meristax`
  starts without `_legacy_layouts.py` (which reads pre-2.8 computed tables and the always-zero TabPFN norm bias) or
  `.tar.lz4` archive readers. Legacy `equimo` checkpoints are read only during the one-time migration.
- **Distributed multi-host training checkpoints (Orbax / TensorStore):** Multi-host optimizer-state and async Zarr
  checkpointing remain outside scope; `safetensors` targets single-host/sharded model weight distribution and local
  fine-tuning artifacts.
- **Re-converting upstream PyTorch weights from scratch where verified Equimo archives already exist:** Migration
  re-exports directly from the pinned, parity-verified `poiretclement/equimo@8add307d...` archives rather than
  re-running all upstream PyTorch conversion scripts. (Maintainer scripts in `models/` are updated to write the new
  format for future conversions.)
- **Gating repositories on Hugging Face Hub (`gated: auto`):** Free organizations cannot manage Gating Group
  Collections, and per-repo click-through gating across 20+ repos breaks anonymous `pretrained=True` workflows without
  being required by upstream redistribution terms.
- **Adding new model architectures or weights beyond the existing 136 checkpoints and TIPS tokenizer.**

## Open Questions

- **Question 1 (Resolved — Stateful model API & `StateIndex` storage):** Adopted Option A. `save_model` and
  `load_weights` take an optional `state: eqx.nn.State | None = None` parameter (`@overload`-typed on `load_weights`),
  Hub-first stateful loading uses `from_pretrained_with_state`, and state arrays are written to a companion
  `state.safetensors` file keyed by relative `StateIndex` path inside the model tree. Shared or model-external
  `StateIndex` instances are rejected with `ValueError`.
- **Question 2 (Resolved — Default warm-cache verification mode):** Adopted Option C. `verify` defaults to `"auto"`
  (`"strict"` full-byte SHA-256 verification on checkpoints up to 1 GiB total weight size; `"fast"` `(size, mtime_ns)`
  plus `safetensors` header checks above 1 GiB), with explicit `"fast"` or `"strict"` overrides via `verify=` or
  `MERISTAX_VERIFY`.

## Critical User Journeys (CUJs)

### CUJ 1: Pretrained Factory Loading at Target Precision and Device

- **Given:** A user installs `meristax` (Python 3.12–3.14) with no Hugging Face login or `HF_TOKEN` configured and has a
  single 16 GB GPU.
- **When:** The user calls `dinov3_vit7b16_pretrain_lvd1689m(pretrained=True, dtype=jnp.bfloat16, device=gpu0)`.
- **Then:** `meristax` lazily imports `huggingface_hub`, downloads the sharded `safetensors` files at the pinned
  40-character commit SHA from `RhizomeResearch/dinov3-vit7b16-pretrain-lvd1689m`, verifies every shard's SHA-256
  against `_hub_manifest.json`, traces the model with `eqx.filter_eval_shape`, streams each tensor via `mmap` directly
  to `bfloat16` on `gpu0` without allocating a random fp32 copy or writing to `/tmp`, and returns an inference-mode
  model using ~14 GB VRAM. Subsequent warm runs load directly from the Hugging Face cache without archive extraction.

### CUJ 2: Hub-First Loading of Official Multi-Component and Third-Party Repositories

- **Given:** `RhizomeResearch/sam3.1` hosts `multiplex/` and `text/` subfolders, and a community user has pushed a
  fine-tuned ConvNeXt model to `alice/convnext-tiny-plants` via `push_to_hub`.
- **When:** A user calls `meristax.from_pretrained("RhizomeResearch/sam3.1", subfolder="text")` or
  `meristax.from_pretrained("alice/convnext-tiny-plants")`, or calls
  `convnext_tiny(pretrained=True, num_classes=10, ignore_mismatched_head=True)`.
- **Then:** `from_pretrained` reads `config.json`, resolves the registered architecture class, enforces
  `CheckpointLimits` on the `safetensors` header before reading tensor payloads, validates keys/shapes, and returns the
  loaded model. Partial head-mismatch loading keeps the pretrained backbone weights, leaves the newly sized head
  initialized, and logs the skipped keys.

### CUJ 3: Saving and Reloading Stateful Models Across Processes

- **Given:** A user trains a stateful model such as a BatchNorm-enabled `PMT` (or custom `eqx.nn.StatefulLayer` model)
  holding an `eqx.nn.State` in Python process A.
- **When:** The user saves `(model, state)` to disk (or pushes to Hub) and reloads it in a fresh Python process B (or
  reloads a saved `PMT.head` decoder substate into a standalone `PlainMaskDecoder` whose Equinox `StateIndex.marker`
  class prefix differs from process A).
- **Then:** Reloading maps every stored state array back to process B's live `StateIndex` entries by deterministic
  module path, preserves exact array values and dtypes, and fails with an explicit error if state entries are missing,
  extra, or shape-mismatched.

### CUJ 4: Fine-Tuning Adapter Save, Load, and Publish

- **Given:** A user trains a LoRA adapter or PMT decoder head on top of a frozen `meristax` backbone.
- **When:** The user saves the fine-tuning bundle locally (`adapter_config.json` + `adapter_model.safetensors`) and
  optionally publishes it with `push_to_hub("alice/dinov3-lora-crops")`.
- **Then:** The saved directory contains no `.tar.lz4` or `.eqx` files, validates `base_digest` and `CheckpointLimits`
  on reload, and displays `base_model` and `library_name: meristax` metadata on Hugging Face Hub.

### CUJ 5: Cross-Account Migration and Script Removal

- **Given:** `poiretclement/equimo` is frozen at commit `8add307d131813078a1707eaa0923b32eac7ba27` under one Hugging
  Face account, and the `RhizomeResearch` organization is managed by a different Hugging Face account with a
  fine-grained token in `MERISTAX_PUBLISH_HF_TOKEN`.
- **When:** The maintainer runs the temporary migration script, which downloads the 136 Equimo archives anonymously,
  validates their digests, loads them and strips older-layout stored leaves (pre-2.8 computed tables and TabPFN's
  always-zero norm biases, each checked against the value Meristax computes), re-exports `config.json` (recording source
  archive SHA-256 and commit) + `model.safetensors`, verifies forward-pass output parity, publishes to
  `RhizomeResearch/*` after confirming `HfApi(token=...).whoami()`, updates Collections, and writes
  `src/meristax/_hub_manifest.json`; and then deletes the temporary migration script once the manifest verification test
  passes.
- **Then:** All 136 models and the TIPS tokenizer load directly from `RhizomeResearch/*` with pinned digests,
  `poiretclement/equimo` remains untouched for `equimo==2.x` users, no personal `poiretclement` git or HF credentials
  were used on `RhizomeResearch/*`, and the temporary migration script is removed from the repository.

## Technical Plan (Architecture)

### High-Level Architecture and Loading Flow

Every pretrained download, local checkpoint save/load, stateful model save/load, PMT checkpoint, and fine-tuning
artifact flows through one `safetensors` + JSON I/O layer under `meristax.serialization` and `meristax._hub`.

```text
Caller: dinov3_vit7b16(pretrained=True, dtype=bf16, device=gpu0)
     or meristax.from_pretrained("RhizomeResearch/sam3.1", subfolder="text")
     or meristax.from_pretrained_with_state(local_dir)
                                │
                                ▼
             ┌──────────────────────────────────────┐
             │  1. Source & Manifest Resolution     │
             │  - Local Path -> directory           │
             │  - Built-in ID / org slug ->         │
             │    _hub_manifest.json (repo, rev,    │
             │    subfolder, file SHA-256s)         │
             │  - Third-party repo -> Hub API       │
             └──────────────────┬───────────────────┘
                                │ (lazy import huggingface_hub only on Hub miss/fetch)
                                ▼
             ┌──────────────────────────────────────┐
             │  2. Cold Fetch & Digest Pinning      │
             │  - hf_hub_download (hf-xet) at       │
             │    40-char commit SHA                │
             │  - Hash downloaded file vs pinned    │
             │    SHA-256 / server ETag -> write    │
             │    atomic .sha256 {sha256,size,mtime}│
             └──────────────────┬───────────────────┘
                                │
                                ▼
             ┌──────────────────────────────────────┐
             │  3. Zero-Alloc Template & Limits     │
             │  - Parse config.json (schema v1)     │
             │  - eqx.filter_eval_shape(cls, **cfg) │
             │    (or make_with_state if stateful)  │
             │  - Scan safetensors header JSON      │
             │    against CheckpointLimits (<1 ms)  │
             └──────────────────┬───────────────────┘
                                │
         ┌──────────────────────┴──────────────────────┐
         │ verify resolves to "strict"                 │ verify resolves to "fast"
         │ (explicit strict, OR auto & <= 1 GiB)       │ (explicit fast, OR auto & > 1 GiB)
         ▼                                             ▼
┌─────────────────────────────────┐     ┌──────────────────────────────────┐
│ Read 1 shard via single open fd │     │ Check (size, mtime_ns) vs record │
│ + HashingReader -> check SHA256 │     │ Open shard via safetensors mmap  │
│ Parse verified buffer in memory │     │ (zero extraction, zero /tmp copy)│
└────────────────┬────────────────┘     └────────────────┬─────────────────┘
                 └──────────────────────┬────────────────┘
                                        ▼
             ┌──────────────────────────────────────┐
             │  4. Streamed Placement & Validation  │
             │  - Match canonical keypaths & shapes │
             │  - Cast floating leaves only to dtype│
             │  - jax.device_put(arr, device)       │
             │  - Reconstruct eqx.nn.State if needed│
             │  - Apply inference_mode              │
             └──────────────────────────────────────┘
```

### 1. Unified Checkpoint Format

Every Hugging Face repository root (or component `subfolder`) and every local `save_model()` output uses the same
uncompressed directory structure:

```text
<checkpoint-dir>/
├── config.json                       # Schema-versioned model config, input spec, provenance
├── model.safetensors                 # Single weight file when total weight bytes <= 4 GiB
│   # OR when > 4 GiB:
├── model.safetensors.index.json      # Standard HF weight_map + metadata.total_size
├── model-00001-of-0000N.safetensors  # Shards capped at 4 GiB each
├── state.safetensors                 # Present only when has_state=true (eqx.nn.State)
├── [tokenizer files]                 # Optional companion files (e.g. sentencepiece.model)
├── README.md                         # Hub repos: generated model card
├── LICENSE                           # Hub repos: exact upstream license text
└── NOTICE                            # Hub repos: attribution and conversion notice
```

#### `config.json` Schema

Canonical JSON (`sort_keys=True, separators=(",", ":"), allow_nan=False`), validated on read under
`CheckpointLimits.max_metadata_bytes` (default 16 MiB):

```json
{
  "format": "meristax.checkpoint",
  "format_version": 1,
  "modality": "vision",
  "architecture": "vit",
  "variant": "dinov3_vitl16_pretrain_lvd1689m",
  "has_state": false,
  "model_config": { "...": "..." },
  "input_spec": { "...": "..." },
  "provenance": {
    "upstream_repo": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "upstream_revision": "...",
    "equimo_repo": "poiretclement/equimo",
    "equimo_revision": "8add307d131813078a1707eaa0923b32eac7ba27",
    "equimo_archive_sha256": "...",
    "validation": { "...": "..." }
  },
  "meristax_version": "3.0.0",
  "jax_version": "0.11.2",
  "equinox_version": "0.13.3"
}
```

- `architecture` stores the registered modality-scoped model key (resolved through `meristax.registry.get_model_cls`),
  decoupling checkpoints from internal Python module refactorings.
- `model_config` holds JSON-primitive constructor kwargs used by Hub-first `from_pretrained`.
- Each `.safetensors` file also embeds `__metadata__` string headers (`format`, `format_version`, `architecture`,
  `model_signature`, `config_sha256`, and for sharded files `shard_index`/`shard_count`), keeping standalone
  `.safetensors` files self-identifying.

#### Canonical Tensor Keypaths and Leaf Validation

- Move `path_to_str` and `str_to_path` from `meristax.finetune.paths` into `meristax.core.paths` (re-exported by
  `meristax.finetune.paths` for compatibility), so root `meristax.serialization` does not import `meristax.finetune`.
- Walk the model with `jtu.tree_leaves_with_path(model, is_leaf=lambda x: isinstance(x, eqx.nn.StateIndex))`:
  - Skip `eqx.nn.StateIndex` leaves (handled by state serialization) and static/None leaves.
  - Require every remaining leaf to satisfy `eqx.is_array(leaf)`. Raise `TypeError` on accidental non-static bare Python
    `int`, `float`, or `bool` leaves, directing the author to mark static fields with `eqx.field(static=True)` or wrap
    trainable scalars with `jnp.asarray`.
  - Reject complex dtypes (`complex64`, `complex128`) with `TypeError` because `safetensors` stores real numeric and
    boolean dtypes only (`bool`, `int*`, `uint*`, `float16`, `bfloat16`, `float32`, `float64`, `float8_*`).
  - Reject duplicate key strings and shared/aliased array references (same underlying array object at two paths) with
    `ValueError`.
  - Sort tensor keys lexicographically before writing to `safetensors` so repeated saves of the same model and metadata
    produce byte-identical files.
  - All stored arrays—both trainable parameters and `buffer()` arrays—are saved in their native dtype. Computed
    `@property` tables (RoPE frequencies, coordinate grids) are not PyTree leaves and are never written.

#### Stateful Model Serialization (`eqx.nn.State` — Option A)

Equinox's `make_with_state` sets `StateIndex.marker` to `f"{cls.__name__}{jtu.keystr(path)}"`, while
`jtu.tree_leaves_with_path(state)` hides those markers behind positional `FlattenedIndexKey` indices. To keep state
files portable across processes and across enclosing wrapper classes (such as saving a `PMT` decoder substate and
reloading it into a standalone `PlainMaskDecoder`):

1. **On save (`save_model(..., state=state)`):**
   - Walk `model` with `is_leaf=lambda x: isinstance(x, eqx.nn.StateIndex)` to collect `(rel_path, state_index)` pairs.
   - Verify a strict 1:1 bijection between `model`'s `StateIndex` leaves and `state._state`:
     - Raise `ValueError` if two paths in `model` hold the same `StateIndex` (`marker` seen twice).
     - Raise `ValueError` if any `StateIndex` in `model` is missing from `state._state`.
     - Raise `ValueError` if `state._state` contains any marker not reachable in `model` (orphan `StateIndex`).
     - Raise `ValueError` if `model` has `StateIndex` leaves while `state is None` (unless the caller passes
       `allow_missing_state=True`), or if `state` is non-empty while `model` has no `StateIndex` leaves.
   - For each `(rel_path, state_index)`, read `value = state.get(state_index)` and flatten with
     `jtu.tree_leaves_with_path(value)`:
     - Single array leaf (`subpath == ()`) -> key `path_to_str(rel_path)`.
     - Nested PyTree of arrays (for example `eqx.nn.BatchNorm`'s `(running_mean, running_var)` tuple) -> key
       `path_to_str(rel_path + key_path_to_path(subpath))`.
     - Reject non-array leaves inside state values.
   - Write sorted state tensors to `state.safetensors` with `__metadata__` recording `format="meristax.state"`,
     `format_version="1"`, and `state_signature`, and set `"has_state": true` in `config.json`.
1. **On load (`load_weights(model, ..., state=template_state)` / `from_pretrained_with_state(...)`):**
   - If `config.json` declares `"has_state": true` and `state is None`, raise `ValueError` unless `ignore_state=True`.
   - If `state is not None` and `state.safetensors` is absent, raise `ValueError`.
   - Walk `template_model` to collect its live `(rel_path, state_index)` pairs in the current process and validate 1:1
     correspondence with `template_state._state`.
   - For each `StateIndex`, read its expected template leaf shapes/dtypes from `template_state.get(state_index)`, stream
     the matching named tensors from `state.safetensors` (preserving exact integer/bool dtypes; only casting floating
     state tensors if `dtype` is requested), and rebuild the new `eqx.nn.State` bound to `template_model`'s live
     `StateIndex.marker` keys via `jtu.tree_unflatten` without mutating `template_state`.

#### PMT, Fine-Tuning, and Calibration Checkpoints

- **PMT checkpoints (`meristax.vision.pmt_checkpoint`):** `_FullCheckpoint(model, mask_state)` and
  `_DecoderCheckpoint(head, mask_state)` drop the embedded `state` field and delegate directly to
  `save_model(..., state=state)` and `load_weights(..., state=state)`. Relative `StateIndex` paths resolve cleanly for
  both full PMT and decoder-only artifacts.
- **Fine-tuning / PEFT bundles (`meristax.finetune.serialization`):** Directory containing `adapter_config.json` (format
  `"meristax.finetune.bundle"`, version `1`, `base_model`, `base_digest`, `peft_config` / `trainable_spec`, `has_state`)
  plus `adapter_model.safetensors` (named delta tensors via `meristax.core.paths`) and optional `state.safetensors` when
  adapting a stateful model.
- **Calibration artifacts (`meristax.finetune.serialization`):** Directory containing `calibration.json` (format
  `"meristax.finetune.calibration"`, version `1`) plus `calibration.safetensors`.

### 2. Public Python API and Zero-Allocation Loading

```python
# meristax.serialization
def save_model(
    path: Path,
    model: eqx.Module,
    model_config: dict[str, Any],
    *,
    state: eqx.nn.State | None = None,
    provenance: dict[str, Any] | None = None,
    input_spec: dict[str, Any] | None = None,
    max_shard_bytes: int = 4 * 1024**3,
) -> Path: ...

@overload
def load_weights[M: eqx.Module](
    model: M,
    identifier_or_repo: str | None = None,
    *,
    path: Path | None = None,
    subfolder: str | None = None,
    revision: str | None = None,
    state: None = None,
    inference_mode: bool = True,
    dtype: DTypeLike | None = None,
    device: jax.Device | jax.sharding.Sharding | None = None,
    strict: bool = True,
    ignore_mismatched_head: bool = False,
    ignore_state: bool = False,
    key: PRNGKeyArray | None = None,
    verify: Literal["auto", "fast", "strict"] | None = None,
    expected_sha256: Mapping[str, str] | str | None = None,
    expected_model_config: dict[str, Any] | None = None,
    limits: CheckpointLimits | None = None,
) -> M: ...

@overload
def load_weights[M: eqx.Module](
    model: M,
    identifier_or_repo: str | None = None,
    *,
    path: Path | None = None,
    subfolder: str | None = None,
    revision: str | None = None,
    state: eqx.nn.State,
    ...
) -> tuple[M, eqx.nn.State]: ...

def from_pretrained(
    source: str | Path,
    *,
    subfolder: str | None = None,
    revision: str | None = None,
    inference_mode: bool = True,
    dtype: DTypeLike | None = None,
    device: jax.Device | jax.sharding.Sharding | None = None,
    strict: bool = True,
    ignore_mismatched_head: bool = False,
    key: PRNGKeyArray | None = None,
    verify: Literal["auto", "fast", "strict"] | None = None,
    limits: CheckpointLimits | None = None,
    **config_overrides: Any,
) -> eqx.Module: ...

def from_pretrained_with_state(
    source: str | Path,
    *,
    subfolder: str | None = None,
    revision: str | None = None,
    inference_mode: bool = True,
    dtype: DTypeLike | None = None,
    device: jax.Device | jax.sharding.Sharding | None = None,
    strict: bool = True,
    ignore_mismatched_head: bool = False,
    key: PRNGKeyArray | None = None,
    verify: Literal["auto", "fast", "strict"] | None = None,
    limits: CheckpointLimits | None = None,
    **config_overrides: Any,
) -> tuple[eqx.Module, eqx.nn.State]: ...

def inspect_checkpoint(
    path: Path,
    *,
    model: eqx.Module | None = None,
    state: eqx.nn.State | None = None,
    expected_model_config: dict[str, Any] | None = None,
    limits: CheckpointLimits | None = None,
) -> CheckpointInfo: ...

def push_to_hub(
    repo_id: str,
    model: eqx.Module,
    model_config: dict[str, Any],
    *,
    state: eqx.nn.State | None = None,
    subfolder: str | None = None,
    private: bool | None = None,
    token: str | None = None,
    commit_message: str = "Upload Meristax checkpoint",
    card_metadata: dict[str, Any] | None = None,
) -> str: ...
```

#### Performance and Placement Rules

- **Zero-allocation factory construction (`meristax.core.factory.build_model_variant`):**
  - When `pretrained=True`, trace the model template via `eqx.filter_eval_shape(model_cls, **cfg, key=key)` (or
    `eqx.filter_eval_shape(eqx.nn.make_with_state(model_cls), **cfg, key=key)` for stateful factories) instead of
    instantiating random arrays on device.
  - Forward `dtype`, `device`, `ignore_mismatched_head`, `verify`, `revision`, and `limits` from every factory to
    `load_weights`.
- **Streamed placement and dtype casting:**
  - Read one tensor slice at a time from `safetensors`, cast only floating arrays
    (`jnp.issubdtype(arr.dtype, jnp.floating)`) when `dtype` is supplied (never cast integer or boolean
    buffers/counters), and transfer directly via `jax.device_put(arr, device=device)` (or `jax.device_put(arr)` when
    `device is None`).
  - For sharded checkpoints, open and close one shard at a time so host memory stays bounded to at most one shard.
- **Partial / head-mismatch loading:**
  - `strict=True` (default) requires exact key and shape equality across every leaf.
  - `ignore_mismatched_head=True` checks each missing or shape-mismatched key against `canonical_tags_for_path` /
    `resolve_tagger` (`meristax.core.tags`): if the leaf carries the `"head"` tag, only that head leaf is initialized
    with `key` on `device`/`dtype` and logged; any non-head mismatch still raises `ValueError`.
  - `strict=False` skips and logs missing or unexpected keys anywhere while still rejecting shape mismatches on loaded
    keys.
- **Lazy Hub imports:**
  - `safetensors>=0.8.0` and `huggingface_hub>=1.8.0` (with `hf-xet`) replace `lz4` and `requests` in `pyproject.toml`.
  - All `huggingface_hub` imports sit inside `meristax._hub` helper functions, never at package import time.
  - `SentencePieceTokenizer` in `meristax.language.tokenizers` resolves `"sentencepiece_tips"` from `_hub_manifest.json`
    via `meristax._hub` and uses lazy `httpx` (already a transitive dependency of `huggingface_hub`) for arbitrary
    explicit `url=` downloads.

### 3. Verification and Security Model (`verify="auto" | "fast" | "strict"`)

- **Precedence:** Explicit `verify=` argument overrides `MERISTAX_VERIFY` env var, which overrides the default `"auto"`.
- **Cold downloads (always verified):**
  - Built-in manifest identifiers pass the pinned 40-character commit SHA to
    `hf_hub_download(repo_id=..., filename=..., revision=...)`.
  - Every newly downloaded file is hashed in full against the manifest's per-file SHA-256 (or caller `expected_sha256`,
    or Hub `X-Linked-Etag`/`ETag` SHA-256 for unpinned third-party repositories; downloads with no trusted SHA-256 raise
    `ValueError`).
  - After passing, an atomic `.sha256` sidecar JSON (`{"sha256": ..., "size": ..., "mtime_ns": ...}`) is written under a
    file lock alongside the cached path.
- **Warm cached loads:**
  - Compute `total_weight_bytes` from `stat().st_size` of all weight and state `.safetensors` files.
  - Resolve `"auto"` -> `"strict"` when `total_weight_bytes <= 1 GiB` (`1024**3` bytes), else `"fast"`.
  - **`"strict"` path:** For each file sequentially, open one binary file descriptor, read up to
    `CheckpointLimits.max_member_bytes` through `HashingReader`, verify the SHA-256 against the trusted digest (pinned
    manifest digest, `expected_sha256`, or recorded `.sha256`), scan header bounds against `CheckpointLimits`, and parse
    arrays directly from the verified in-memory byte buffer via `safetensors.numpy.load(data)` (zero TOCTOU gap).
  - **`"fast"` path:** Verify that the file's `(size, mtime_ns)` matches its `.sha256` record and that the record's
    digest matches any pinned/expected digest (re-downloading on mismatch for pinned files, raising `ValueError` for
    unpinned mismatches). Read the 8-byte header length and JSON header under `CheckpointLimits` (header byte limit,
    tensor count, rank, dimension, dtype allowlist, total array bytes), then stream tensors via `safetensors.safe_open`
    (`mmap`).
- **Local paths (`path=`):** `inspect_checkpoint` validates `config.json` and `safetensors` headers without loading
  weight payloads; `load_weights(path=...)` enforces `CheckpointLimits` and checks `expected_sha256` when provided.

### 4. Hugging Face Hub Organization and Manifest (`_hub_manifest.json`)

- **Organization:** `https://huggingface.co/RhizomeResearch`
- **Repository topology (129 model repositories + 1 dataset repository, all ungated):**
  - **122 standalone single-model repositories** (`RhizomeResearch/<kebab-slug>`):
    - `ast` (2), `convnext` (40), `convnextv2` (26), `dinov2` (8), `dinov3` (12), `eupe` (6), `lingbot` (4), `siglip2`
      (15), `t0` (1), `tabpfn` (8).
  - **7 multi-component repositories** using `subfolder`:
    - `RhizomeResearch/sam3.1` with `multiplex/` (`sam31_multiplex`) and `text/` (`sam31_text`).
    - 6 TIPS repos (`RhizomeResearch/tips-{vits14,vitb14,vitl14,vitso400m14,vitg14}-hr`,
      `RhizomeResearch/tips-vitg14-lr`), each with `vision/` and `text/` (bundling `sentencepiece.model` inside
      `text/`).
  - **1 dataset repository (`RhizomeResearch/meristax-test-fixtures`, `repo_type="dataset"`):** Hosts
    `sam31/sam31_video_reference.safetensors` (replacing `sam31_video_reference.tar.lz4` on `poiretclement/equimo`),
    keeping test fixtures separate from model repositories and removing `lz4` from test code.
- **Pinned HF Collections on `RhizomeResearch` org page:**
  - *Vision — DINOv2 & DINOv3*, *Vision — SigLIP 2 & TIPS*, *Vision — SAM 3.1*, *Vision — ConvNeXt V1 & V2*, *Vision —
    EUPE & LingBot-Vision*, *Audio (AST)*, *Tabular (TabPFN v3)*, and *Time Series (T0)*.
- **Model card YAML frontmatter (generated per repo):**
  - `library_name: meristax` (registered via PR to `huggingface/huggingface.js` once initial repos are live)
  - `base_model: <upstream-org/repo>` (1:1 link to upstream HF repos where available)
  - `license:` (SPDX ID for Apache-2.0 / BSD-3-Clause / CC-BY-4.0 / CC-BY-NC-4.0, or `license: other` + `license_name:`
    \+ `license_link: LICENSE` for DINOv3, SAM, TabPFN-3, and EUPE)
  - `pipeline_tag:` (per modality/task) and `tags: [jax, equinox, meristax, <modality>, <family>]`.
- **In-package manifest (`src/meristax/_hub_manifest.json`):**

```json
{
  "schema_version": 1,
  "models": {
    "sam31_text": {
      "repo_id": "RhizomeResearch/sam3.1",
      "subfolder": "text",
      "revision": "<40-char-commit-sha>",
      "modality": "language",
      "family": "sam31",
      "license": "sam-license",
      "total_weight_bytes": 123456789,
      "files": {
        "text/config.json": "<sha256>",
        "text/model.safetensors": "<sha256>"
      }
    }
  },
  "tokenizers": {
    "sentencepiece_tips": {
      "repo_id": "RhizomeResearch/tips-vitb14-hr",
      "subfolder": "text",
      "revision": "<40-char-commit-sha>",
      "files": {
        "text/sentencepiece.model": "<sha256>"
      }
    }
  }
}
```

- **Source resolution order in `meristax._hub`:**
  1. Existing local path (`Path` or string path on disk).
  1. Exact variant key in `_hub_manifest.json["models"]` (e.g. `"dinov2_vits14_reg"`).
  1. Unique matching `(repo_id, subfolder)` in `_hub_manifest.json["models"]` when `revision is None` (e.g.
     `"RhizomeResearch/dinov2-vits14-reg"` uses the pinned commit and SHA-256 automatically).
  1. Arbitrary Hub `repo_id` (or built-in repo with explicit custom `revision=`), resolved via `hf_hub_download`.

### 5. Cross-Account Migration and Publishing Pipeline

Two separate tools keep ongoing publishing cleanly separated from one-time Equimo legacy conversion:

1. **Permanent publisher (`models/hub_publish.py`):**
   - Idempotent CLI for ongoing model releases and updates.
   - **Zero ambient credentials:** Never reads `~/.cache/huggingface/token`. Requires `--token-env` (default
     `MERISTAX_PUBLISH_HF_TOKEN`) and `--expected-user <account>` (or `--org RhizomeResearch`). Calls
     `HfApi(token=token).whoami()` before any mutation and aborts if the token belongs to the wrong account or lacks
     write access to `RhizomeResearch`.
   - Generates `README.md` from a template + `LICENSES/pretrained/`, copies `LICENSE` and `NOTICE`, diffs local file
     SHA-256s against `_hub_manifest.json` so unchanged repos are skipped, uploads via `HfApi.upload_folder` /
     `create_commit` (HTTP API only—never local `git push`, preventing local `~/.gitconfig` identity leakage), applies
     exponential backoff on HTTP `429` rate limits, updates pinned HF Collections, and writes the returned 40-char
     commit SHAs and file SHA-256s atomically back into `src/meristax/_hub_manifest.json`.
1. **Temporary one-shot migration script (`models/migrate_equimo_to_meristax.py` — deleted after completion):**
   - Reads the 136 `.tar.lz4` archives and `sentencepiece_tips.model` from frozen
     `poiretclement/equimo@8add307d131813078a1707eaa0923b32eac7ba27` with **`token=False`** (anonymous public download,
     verified against the frozen Equimo SHA-256 table). Accepts an optional `--source-token-env` only if a raw upstream
     PyTorch file must ever be re-fetched under the old login.
   - Runs in an isolated staging directory under `artifact-staging/meristax-migration/` (outside git and Syncthing):
     extracts each verified Equimo archive, deserializes using a self-contained legacy reader inside the temporary
     script (handling v2-alpha archives and both kinds of older-layout `_legacy_stored_leaves` so none of that legacy
     code stays in `src/meristax/`: pre-2.8 computed tables, checked against their recomputed values, and the
     always-zero `bias` of every TabPFN norm, checked to be zero), constructs the clean `meristax` model from the
     current factory configuration (not the archive's recorded `model_config`, which for TabPFN still names
     `norm_layer="rmsnorm"` and `eps=1e-5`), writes that configuration to `config.json` (recording `equimo_repo`,
     `equimo_revision`, and `equimo_archive_sha256` in `provenance`) + `model.safetensors`, and asserts exact float32
     forward-pass equality before and after reload.
   - Invokes `models/hub_publish.py` in resumable batches to publish all 129 repos and populate
     `src/meristax/_hub_manifest.json`.
   - Runs an end-to-end verification pass downloading fresh checkpoints from `RhizomeResearch/*` into an empty cache and
     checking every manifest entry and representative parity fixture.
   - **Cleanup:** Once the verification pass succeeds and `_hub_manifest.json` is committed,
     `models/migrate_equimo_to_meristax.py` and `artifact-staging/meristax-migration/` are deleted.
1. **Optional old-account redirect:** Independently, under the `poiretclement` login, add a single README-only commit on
   `poiretclement/equimo` (`main`) pointing new users to `https://huggingface.co/RhizomeResearch`, leaving commit
   `8add307d...` untouched for existing `equimo==2.x` users.

## Alternatives Considered

### Alternative A: Single Hugging Face Monorepo (`RhizomeResearch/meristax-models`)

- **Pros:** One repository to manage, a single global revision pin, and no multi-repository publishing script.
- **Cons:** Forces `license: other` across 12 families with distinct legal terms, prevents Hugging Face Hub model search
  visibility, eliminates 1:1 `base_model` links on upstream pages and per-model download counts, couples all 136
  checkpoints to one commit hash, and creates a directory layout that differs from root-level community fine-tunes.
- **Reason for Rejection:** Rejected by author: prevents accurate per-model licensing, Hub discoverability, and
  independent checkpoint versioning.

### Alternative B: One Repository per Model Family (12 Repositories with Subfolders)

- **Pros:** Matches all 12 current license boundaries using only 12 repositories and keeps family-level assets together
  without managing 129 repositories.
- **Cons:** Breaks Hub per-model parameter count badges and 1:1 `base_model` links on upstream pages; a standard
  `git clone` pulls entire model families (30+ GB for DINOv3 or ConvNeXt); creates `subfolder=` asymmetry between
  official models and community single-model repositories.
- **Reason for Rejection:** Rejected by author: sacrifices per-model Hub discoverability, accurate parameter metadata,
  and root-level layout symmetry with community checkpoints.

### Alternative C: Retaining `.tar.lz4` + Positional `weights.eqx`, or Adopting Orbax / TensorStore

- **Pros:** Keeping `.tar.lz4` + `weights.eqx` avoids migrating existing archives; Orbax / TensorStore provides async
  multi-host distributed checkpointing for large TPU pods.
- **Cons:** `.tar.lz4` compresses float32/bfloat16 weights poorly while doubling disk cache usage, triggering `/tmp`
  staging copies, breaking Hub Xet chunk deduplication and tensor viewers, and preserving positional PyTree fragility
  that prevents head-mismatch loading. Orbax / TensorStore pulls a heavy dependency stack (`orbax-checkpoint`,
  `tensorstore`, `protobuf`, `absl-py`) and writes Zarr chunk directories that fit git-backed Hugging Face repositories
  poorly.
- **Reason for Rejection:** Rejected by author: `.tar.lz4` + `weights.eqx` fails warm-load performance and structural
  resilience requirements, while Orbax / TensorStore adds multi-host dependencies poorly suited to Hub distribution.

### Alternative D: Gated Repositories (`gated: auto`) for Restricted Upstream Families

- **Pros:** Requires users to click through license acceptance on Hugging Face Hub before downloading `dinov3`, `sam31`,
  `tabpfn`, or `eupe`.
- **Cons:** Free Hugging Face Organizations do not include Gating Group Collections (Team/Enterprise only), so per-repo
  gating forces users to approve 20–30 separate web pages and configure `HF_TOKEN` before `pretrained=True` works in CI,
  Colab, or Docker. None of the upstream redistribution licenses mandates technical click-through gating—they require
  bundling license text and attribution notices.
- **Reason for Rejection:** Rejected by author: imposes high developer-experience friction on a free organization
  without being legally required by upstream terms.

### Alternative E: Separate Stateful API with `__state__.` Prefix in `model.safetensors`, or Equinox Marker-Keyed `state.safetensors`

- **Pros:** A `__state__.` prefix keeps one `.safetensors` file per checkpoint and avoids `@overload` return types;
  keying `state.safetensors` directly by Equinox's `StateIndex.marker` supports shared or model-external `StateIndex`
  objects with minimal code.
- **Cons:** Embedding running statistics inside `model.safetensors` inflates Hub parameter counters and doubles
  top-level serialization entry points. Keying by `StateIndex.marker` bakes the enclosing root class name into keys
  (breaking substate reloads such as `PMT.head` into a standalone `PlainMaskDecoder`) and ties the checkpoint format to
  Equinox's internal `State._state` dictionary.
- **Reason for Rejection:** Rejected by author: companion `state.safetensors` keyed by relative `StateIndex` path
  (Option A) keeps `model.safetensors` limited to model weights and keeps substates portable across enclosing classes.

### Alternative F: Always-`"fast"` or Always-`"strict"` Default Warm-Cache Verification

- **Pros:** Identical verification rules regardless of checkpoint size—either minimum warm-load latency everywhere
  (`"fast"`) or full local-TOCTOU protection everywhere (`"strict"`).
- **Cons:** Always-`"fast"` gives up full-byte warm checks even on small checkpoints where SHA-256 takes milliseconds;
  always-`"strict"` adds 10–30 seconds of sequential I/O and hashing on every warm load of multi-GB models like
  `dinov3_vit7b16`.
- **Reason for Rejection:** Rejected by author: size-threshold `"auto"` (`"strict"` up to 1 GiB, `"fast"` above 1 GiB)
  with explicit `"fast"`/`"strict"` overrides (Option C) preserves full verification for most checkpoints without
  penalizing multi-GB warm starts.

### Alternative G: On-the-Fly Runtime Conversion from Upstream Hugging Face Repositories

- **Pros:** Avoids re-hosting converted checkpoints and inherits upstream gating directly.
- **Cons:** Cannot read upstream PyTorch `.pt` / pickle checkpoints (`sam3.1_multiplex.pt`, DINOv3 ViTs, `tabpfn_3`)
  without adding `torch` as a core runtime dependency, moves fragile key-remapping code into runtime loaders, slows
  first loads, and prevents pinning post-conversion parity-verified weights.
- **Reason for Rejection:** Rejected by author: breaks pure-JAX zero-`torch` runtime loading and digest pinning of
  parity-verified weights.

### Alternative H: Keeping the Temporary Migration Script Permanently in `models/`

- **Pros:** Retains an executable Equimo-to-Meristax archive converter in the repository permanently.
- **Cons:** Leaves dead `.tar.lz4`, v2-alpha, and older-layout `_legacy_stored_leaves` code (pre-2.8 computed tables,
  the pre-3.0 TabPFN norm bias) and `lz4` tooling dependencies in the repository once migration finishes.
- **Reason for Rejection:** Rejected by author: recording `equimo_repo`, `equimo_revision`, and `equimo_archive_sha256`
  in each migrated `config.json` preserves provenance without retaining legacy migration code.

______________________________________________________________________

## Non-Functional Requirements

### Security and Privacy

- **Zero-pickle deserialization and strict bounds:** All weight, state, fine-tuning, and calibration files use
  `safetensors` plus canonical JSON. `CheckpointLimits` validates file sizes, header byte length, tensor count, rank,
  dimensions, dtype allowlist, and total array bytes before allocating arrays.
- **Supply-chain pinning:** Every built-in model and tokenizer pins an immutable 40-character commit SHA and per-file
  SHA-256 digests in `src/meristax/_hub_manifest.json`. Cold downloads fail closed if no trusted SHA-256 exists or if
  the digest mismatches. Warm loads follow `verify="auto" | "fast" | "strict"` (default `"auto"`, 1 GiB threshold), with
  `"strict"` reading and hashing each shard from a single open file descriptor before parsing from memory to prevent
  local TOCTOU.
- **Cross-account publishing isolation:** `models/hub_publish.py` never consumes ambient `~/.cache/huggingface/token`
  credentials. It requires an explicit fine-grained token (`MERISTAX_PUBLISH_HF_TOKEN`) scoped to `RhizomeResearch/*`,
  checks `HfApi(token=...).whoami()` against `--expected-user` and org write membership before any write, and commits
  through the Hub HTTP API so local `~/.gitconfig` identity never leaks into Hub commits.

### Performance and Latency

- **Peak device memory:** Pretrained factories use `eqx.filter_eval_shape` and stream one tensor at a time to target
  `dtype` and `device`/`sharding`, capping peak accelerator memory at 1× the target-dtype model size (halving peak VRAM
  compared to eager init + full-dict load, and halving again when casting fp32 weights to bf16 on load).
- **Disk and host memory footprint:** Eliminating `.tar.lz4` removes extraction directories (1× cache disk usage instead
  of 2×) and removes `/tmp` `SpooledTemporaryFile` copies. Sharding at 4 GiB max bounds host staging memory to at most
  one shard even when `verify="strict"` is forced on a 28 GB checkpoint.
- **Import and download latency:** `huggingface_hub` (and its transitive `typer`, `rich`, `httpx`, `fsspec`, `pyyaml`
  deps) is imported strictly lazily so `import meristax` incurs no Hub import overhead. Cold downloads use `hf-xet`
  chunked transfers through `huggingface_hub>=1.8.0` (which ships `abi3` / `cp314` wheels for Python 3.12–3.14).

### Rollout and Rollback

- **Zero impact on `equimo==2.x`:** `poiretclement/equimo` remains frozen at `8add307d131813078a1707eaa0923b32eac7ba27`
  under the original account; any deprecation banner is added as a README-only commit on `main` after `meristax` is
  verified.
- **Resumable rollout:** `models/hub_publish.py` diffs local SHA-256s against `_hub_manifest.json` and backs off on HTTP
  `429` rate limits, so partial migration runs resume without re-uploading completed repositories.
- **Rollback:** Rolling back a single broken model release requires only reverting its `revision` and `files` entry in
  `src/meristax/_hub_manifest.json` to the prior 40-character commit SHA (commits on HF Hub remain immutable).

______________________________________________________________________

### Additional Resources

- `src/meristax/EGM.md` (package topology and serialization invariants)
- `LICENSES/pretrained/README.md` (upstream model family licenses, checked dates, and attribution notices)
- `docs/stability.md` (checkpoint format stability and integrity contract)
- `docs/model_catalog.md` (model variant catalog authorities and input specs)
- `docs/designs/01-sam3.md` (SAM 3.1 component split and provenance requirements)

### Future Improvements

- **On-the-fly upstream `safetensors` adapter loader:** Add an optional loader for future models published upstream as
  `safetensors` whose license prohibits third-party weight redistribution.
- **Official Hugging Face Hub library registration:** Submit the `library_name: meristax` metadata entry to
  `huggingface/huggingface.js` after the first batch of `RhizomeResearch/*` repositories is public.
- **Parallel shard prefetching and multi-device sharding helpers:** Overlap host-to-device transfers across shards and
  provide preset `jax.sharding.NamedSharding` policies for multi-GPU models exceeding single-device memory.

______________________________________________________________________

## Detailed Implementation Plan

Execute the items in order so the new runtime and publisher exist before running the one-time migration and deleting the
temporary migration script.

### Target Files to Create, Modify, or Delete

#### 1. `pyproject.toml` (Modify) and `uv.lock` (Modify)

- **Type / Scope:** Package build configuration and dependency lockfile.
- **Proposed Changes:** Replace `lz4>=4.4.3` and `requests>=2.32.3` in `[project].dependencies` with
  `safetensors>=0.8.0` and `huggingface-hub>=1.8.0`. Verify `uv_build` packages `src/meristax/_hub_manifest.json` inside
  the wheel and update `[tool.uv.build-backend].source-include` for any updated `models/huggingface/` metadata files.
  Relock with `.devenv/profile/bin/uv lock`.

#### 2. `.gitlab-ci.yml` (Modify)

- **Type / Scope:** CI configuration.
- **Proposed Changes:** Update the `test:minimum-dependencies` version assertion to check `safetensors == 0.8.0` and
  `huggingface-hub == 1.8.0` alongside `jax`, `jaxlib`, and `equinox`.

#### 3. `src/meristax/core/paths.py` (Create) and `src/meristax/finetune/paths.py` (Modify)

- **Type / Scope:** Core PyTree path codec and computed-table identity helper.
- **Proposed Changes:** Move `path_to_str`, `str_to_path`, and `is_path_prefix` from `src/meristax/finetune/paths.py`
  into `src/meristax/core/paths.py` so root serialization does not import `meristax.finetune`. Add
  `computed_value_settings(model)` (checking `_has_computed_tables: ClassVar[bool] = True` on modules that compute
  static tables such as RoPE frequencies and Swin coordinate grids) to replace the legacy helper from
  `_legacy_layouts.py`. Re-export `path_to_str`, `str_to_path`, and `is_path_prefix` from
  `src/meristax/finetune/paths.py`.

#### 4. `src/meristax/_checkpoint_limits.py` (Modify)

- **Type / Scope:** Checkpoint resource-limit validation.
- **Proposed Changes:** Remove tar/NPY stream helpers (`LimitedReader`, `scan_array_stream`) and archive-only limit
  fields (`max_archive_bytes`, `max_expanded_bytes`, `max_member_count`). Replace them with `max_file_bytes`,
  `max_shard_count`, `max_metadata_bytes`, `max_tensor_count`, `max_tensor_rank`, `max_tensor_dimension`,
  `max_tensor_bytes`, `max_total_array_bytes`, and `scan_safetensors_header(source, limits, *, expected=None)` that
  reads the 8-byte header size and JSON header, validates non-overlapping byte offsets, allowed real/bool dtypes, and
  optional expected shapes/dtypes without allocating tensor buffers.

#### 5. `src/meristax/_io.py` (Modify)

- **Type / Scope:** Low-level atomic file, locking, and checksum utilities.
- **Proposed Changes:** Retain `HashingReader`, `sha256_file`, `validate_sha256`, `require_sha256`,
  `sha256_record_path`, `read_sha256_record`, `write_sha256_record`, `verify_cached_file`, `atomic_file`,
  `atomic_directory`, `file_lock`, `read_limited`, and `copy_limited`. Adapt `response_sha256` and `copy_response` to
  accept lazy `httpx` streaming responses instead of `requests.Response`.

#### 6. `src/meristax/_hub_manifest.json` (Create) and `src/meristax/_hub.py` (Create)

- **Type / Scope:** Pinned Hub manifest and lazy Hugging Face Hub transport layer.
- **Proposed Changes:**
  - Create `src/meristax/_hub_manifest.json` with `schema_version: 1`, `models` (populated during migration for all 136
    variants across 129 repos), and `tokenizers` (`sentencepiece_tips`).
  - Create `src/meristax/_hub.py` implementing:
    - lazy `huggingface_hub` import inside download/push calls only (zero import-time cost);
    - `load_manifest()`, `resolve_source(source, *, subfolder, revision)` (local path -> manifest variant key ->
      manifest `(repo_id, subfolder)` when `revision is None` -> third-party Hub repo);
    - `resolve_verify_mode(verify, total_weight_bytes)` implementing `verify` arg > `MERISTAX_VERIFY` env var > `"auto"`
      (`"strict"` when `total_weight_bytes <= 1 GiB`, else `"fast"`);
    - `download_checkpoint_files(...)` and `download_single_file(...)` using `hf_hub_download` at 40-char commit SHAs,
      verifying cold downloads against pinned SHA-256 / server ETag, and recording atomic `.sha256` sidecars under
      `file_lock`;
    - `push_checkpoint_to_hub(...)` using `HfApi(token=token).upload_folder(...)`.

#### 7. `src/meristax/_pretrained.py` (Delete) and `src/meristax/_legacy_layouts.py` (Delete)

- **Type / Scope:** Obsolete monorepo digest table and older-layout compatibility module (pre-2.8 Equimo computed tables
  and the always-zero TabPFN norm `bias` that pre-3.0 checkpoints store).
- **Proposed Changes:** Delete both files. All pinned digests move to `src/meristax/_hub_manifest.json`, and both kinds
  of older stored leaves (pre-2.8 computed tables and TabPFN's zero norm `bias`) are handled strictly inside the
  temporary migration script before deletion.

#### 8. `src/meristax/serialization.py` (Modify) and `src/meristax/__init__.py` (Modify)

- **Type / Scope:** Core checkpoint serialization, loading, inspection, and Hub upload API.
- **Proposed Changes:**
  - Rewrite `src/meristax/serialization.py` on `safetensors` + `config.json` + companion `state.safetensors`:
    - `save_model(path, model, model_config, *, state=None, provenance=None, input_spec=None, max_shard_bytes=4 GiB)`:
      validates leaves (`eqx.is_array`, rejects bare Python scalars, complex dtypes, duplicate keys, aliased arrays),
      sorts keys via `meristax.core.paths.path_to_str`, shards above `max_shard_bytes` with
      `model.safetensors.index.json`, writes `state.safetensors` with 1:1 relative `StateIndex` path bijection (Option
      A), embeds `__metadata__` headers, and commits via `atomic_directory`.
    - `@overload` `load_weights(...)`: supports `state=None` and `state=eqx.nn.State`, `dtype`, `device`, `strict`,
      `ignore_mismatched_head` (using `meristax.core.tags` `"head"` tag so only mismatched head leaves are initialized
      with `key`), `ignore_state`, `verify`, `expected_sha256`, `expected_model_config`, and `limits`. Implements
      single-fd `"strict"` shard reading (`HashingReader` -> `safetensors.numpy.load`) and `"fast"` stat+header+`mmap`
      streaming (`safetensors.safe_open` -> floating-only `dtype` cast -> `jax.device_put`), plus cross-process
      `eqx.nn.State` reconstruction bound to the target template's live `StateIndex.marker` keys.
    - `from_pretrained(...)` and `from_pretrained_with_state(...)`: read `config.json`, resolve registered class via
      `meristax.registry.get_model_cls`, trace with `eqx.filter_eval_shape` (or `make_with_state`), and delegate to
      `load_weights`.
    - `inspect_checkpoint(...)`: validates `config.json`, `safetensors` headers, `state.safetensors` presence/headers,
      and optional `model`/`state` structural signatures without loading weight payloads.
    - `push_to_hub(...)`: stages via `save_model` into a temporary directory, renders model card metadata, and calls
      `meristax._hub.push_checkpoint_to_hub`.
  - Update `src/meristax/__init__.py` to export `from_pretrained` and `from_pretrained_with_state` (without importing
    `huggingface_hub`).

#### 9. `src/meristax/core/factory.py` (Modify)

- **Type / Scope:** Shared variant factory builder.
- **Proposed Changes:** Update `build_model_variant` so `pretrained=True` traces the model template via
  `eqx.filter_eval_shape(model_cls, **cfg, key=key)` (or `make_with_state` for stateful factories) instead of allocating
  random arrays on device, forwards `dtype`, `device`, `ignore_mismatched_head`, `verify`, `revision`, and `limits` to
  `load_weights`, and passes `key` only for initializing mismatched head leaves when `ignore_mismatched_head=True`.
  Derive the default `pretrained_variants` (variants whose `pretrained_identifiers`-mapped identifier is published) from
  `meristax._hub.load_manifest()["models"]` instead of `meristax._pretrained.PRETRAINED_ARCHIVE_SHA256`.

#### 10. `src/meristax/vision/layers/posemb.py`, `src/meristax/tabular/layers/blocks.py`, and `src/meristax/vision/_encoder_identity.py` (Modify)

- **Type / Scope:** Position-embedding computed-table markers, TabPFN norm older-layout hooks, and frozen-encoder
  content digest.
- **Proposed Changes:** Replace `_legacy_stored_leaves` on the five position-embedding classes in `posemb.py` with
  `_has_computed_tables: ClassVar[bool] = True`. Remove `_legacy_stored_leaves`, `_legacy_stored_value`, and the
  `meristax._legacy_layouts` docstring reference from `TabularRMSNorm` in `blocks.py`; it computes no table, so it gets
  no `_has_computed_tables` marker. Update `_encoder_identity.py` to import `computed_value_settings` from
  `meristax.core.paths` and drop the `legacy_layout` parameter and branch.

#### 11. `src/meristax/vision/pmt_checkpoint.py` (Modify)

- **Type / Scope:** Stateful PMT full and decoder-only native checkpoints.
- **Proposed Changes:** Remove `state` from `_FullCheckpoint(model, mask_state)` and
  `_DecoderCheckpoint(head, mask_state)`, pass `state=state` directly to `save_model` and `load_weights`, read
  `config.json` instead of `metadata.json`, and remove `_matching_base_digest`'s legacy fallback.

#### 12. Modality Factory Modules (Modify)

- **Files:** `src/meristax/vision/models/convnext.py`, `src/meristax/vision/models/vit.py`,
  `src/meristax/vision/models/sam3/model.py`, `src/meristax/audio/models/ast.py`,
  `src/meristax/tabular/models/tabpfn.py`, `src/meristax/timeseries/models/t0.py`, `src/meristax/language/models.py`.
- **Type / Scope:** Public model variant constructors.
- **Proposed Changes:** Derive `_CONVNEXT_PRETRAINED_VARIANTS` from `meristax._hub.load_manifest()` instead of
  `PRETRAINED_ARCHIVE_SHA256`. Ensure all pretrained variant constructors accept and forward `dtype`, `device`,
  `verify`, `revision`, `limits`, and (for classification/head-bearing vision/audio factories) `ignore_mismatched_head`
  through `build_model_variant`.

#### 13. `src/meristax/language/tokenizers.py` (Modify) and `src/meristax/catalog.py` (Modify)

- **Type / Scope:** SentencePiece tokenizer downloader and model variant catalog.
- **Proposed Changes:**
  - Update `SentencePieceTokenizer` to resolve `"sentencepiece_tips"` via `meristax._hub.download_single_file` from
    `_hub_manifest.json` (bundled in `RhizomeResearch/tips-vitb14-hr` under `text/sentencepiece.model`), replace
    `requests.get` with lazy `httpx.stream` for explicit `url=` downloads, and remove `DEFAULT_TOKENIZER_REPOSITORY`.
  - Update `src/meristax/catalog.py` to surface Hub `repo_id`, `subfolder`, and `license` metadata from
    `_hub_manifest.json` in `PretrainedWeights`.

#### 14. `src/meristax/finetune/serialization.py` (Modify) and `src/meristax/finetune/peft/_compat.py` (Modify)

- **Type / Scope:** Fine-tuning delta bundles, calibration artifacts, and PEFT compatibility hashes.
- **Proposed Changes:**
  - Migrate `FineTuneBundle` save/load/inspect to uncompressed directories containing `adapter_config.json`,
    `adapter_model.safetensors`, and optional `state.safetensors` (for stateful adapted models such as BatchNorm PMT),
    removing `lz4`, `tarfile`, `arrays.eqx`, and `is_legacy_stored_leaf` checks. Add `push_bundle_to_hub` (writing
    `base_model` and `library_name: meristax` YAML frontmatter).
  - Migrate `CalibrationArtifact` save/load to `calibration.json` + `calibration.safetensors`.
  - Remove the `legacy_layout` parameter and the `_head_value_modules` older-layout branch from
    `src/meristax/finetune/peft/_compat.py` and import `computed_value_settings` from `meristax.core.paths`. Drop the
    older-layout fallbacks of its callers: the `_checkpoint_hash(base_model, legacy_layout=True)` retry in
    `_check_base_checkpoint` (`src/meristax/finetune/serialization.py`) and the `legacy_layout` loop of
    `matches_architecture_hash` / `_architecture_hash` in `src/meristax/finetune/peft/lora.py`.

#### 15. `models/hub_publish.py` (Create — Permanent)

- **Type / Scope:** Maintainer Hugging Face publishing and collection-sync CLI.
- **Proposed Changes:** Implement an idempotent publisher that:
  - requires explicit `--token-env` (default `MERISTAX_PUBLISH_HF_TOKEN`) and `--expected-user` /
    `--org RhizomeResearch`, never reading `~/.cache/huggingface/token`;
  - runs `HfApi(token=token).whoami()` preflight verification before creating repos or committing;
  - renders per-repo `README.md` (with `library_name: meristax`, `base_model`, SPDX or `other` + `license_name` /
    `license_link`, `pipeline_tag`, `tags`, usage snippet, and validation summary) and copies family `LICENSE` and
    `NOTICE` files from `LICENSES/pretrained/`;
  - diffs local file SHA-256s against `src/meristax/_hub_manifest.json` to skip unchanged repos;
  - uploads via `HfApi.upload_folder` / `create_commit` (HTTP API only, avoiding `~/.gitconfig` author leakage) with
    exponential backoff on HTTP `429`;
  - creates/updates pinned HF Collections on the `RhizomeResearch` org;
  - writes updated 40-char commit SHAs and file SHA-256s atomically back into `src/meristax/_hub_manifest.json`.

#### 16. `models/migrate_equimo_to_meristax.py` (Create -> Execute -> Delete)

- **Type / Scope:** Temporary one-shot migration script (must be deleted before concluding migration).
- **Proposed Changes:**
  - **Create:** Build a self-contained script (holding a minimal local Equimo `.tar.lz4` reader and its own table of
    older stored leaves, namely the pre-2.8 computed tables and the always-zero `TabularRMSNorm` `bias` stored after
    `weight`, so zero legacy code enters `src/meristax/`) that:
    1. Downloads all 136 archives, `sentencepiece_tips.model`, and `sam31_video_reference.tar.lz4` anonymously
       (`token=False`) from `poiretclement/equimo@8add307d131813078a1707eaa0923b32eac7ba27`, checking every Equimo
       SHA-256 digest (accepting `--source-token-env` only if gated raw upstream files must ever be re-fetched).
    1. Deserializes each archive into its clean `meristax` model (stripping and validating older stored leaves: pre-2.8
       computed tables must match recomputed CPU values, and every TabPFN `norm` / `norm_q` / `norm_kv` / `norm_mlp`
       `bias` must be exactly zero), builds the model and its `config.json` `model_config` from the current factory
       configuration rather than the archive's recorded `model_config` (the TabPFN archives record
       `norm_layer="rmsnorm"` and `eps=1e-5`), writes `config.json` (recording `equimo_repo`, `equimo_revision`, and
       `equimo_archive_sha256` under `provenance`) + `model.safetensors` (sharded at 4 GiB) into
       `artifact-staging/meristax-migration/`, and asserts exact float32 forward-pass output equality on reload.
    1. Converts `sam31_video_reference.tar.lz4` to `sam31/sam31_video_reference.safetensors` and uploads it to
       `RhizomeResearch/meristax-test-fixtures` (`repo_type="dataset"`) under `MERISTAX_PUBLISH_HF_TOKEN`.
    1. Invokes `models/hub_publish.py` in resumable batches to publish all 129 model repositories, sync Collections, and
       populate `src/meristax/_hub_manifest.json`.
    1. Runs a clean-cache end-to-end verification pass fetching from `RhizomeResearch/*` and validating every manifest
       entry and reference parity fixture.
  - **Delete (Mandatory Final Migration Step):** Once the end-to-end verification pass succeeds and
    `src/meristax/_hub_manifest.json` + `tests/cases/sam31_video_fixture.py` pins are committed, **delete
    `models/migrate_equimo_to_meristax.py` and `artifact-staging/meristax-migration/`** and verify no temporary
    migration files or `lz4` imports remain in the repository.
  - *(Optional post-migration manual step under old `poiretclement` login: push one README-only deprecation banner
    commit on `poiretclement/equimo` `main`, leaving commit `8add307d...` intact.)*

#### 17. Existing Maintainer Conversion & Qualification Scripts (Modify)

- **Files:** `models/ast.py`, `models/convnext.py`, `models/dinov2.py`, `models/dinov3.py`, `models/eupe.py`,
  `models/lingbot.py`, `models/sam31.py`, `models/siglip2.py`, `models/t0.py`, `models/tabpfn3.py`, `models/tips.py`,
  `models/tips_text.py`, `models/torch_models.py`, `models/prefetch_reference_checkpoints.py`,
  `models/validate_references.py`, `models/qualify_lingbot.py`, `models/qualify_lingbot_onnx.py`,
  `models/qualify_vit_probes.py`, `models/huggingface/README.md`, `models/huggingface/NOTICE`.
- **Type / Scope:** Maintainer conversion, prefetch, qualification, and Hub card templates.
- **Proposed Changes:** Update all converter and qualification scripts to write/read uncompressed `safetensors`
  checkpoint directories with `provenance=` (removing `compression=True` and `.tar.lz4` suffix assumptions). Update
  `models/prefetch_reference_checkpoints.py` to prefetch via `meristax._hub` and
  `RhizomeResearch/meristax-test-fixtures`. Convert `models/huggingface/README.md` and `models/huggingface/NOTICE` to
  organization-level templates/sources consumed by `models/hub_publish.py` and `tests/test_pretrained_licenses.py`.

#### 18. Tests (Create / Modify / Delete)

- **`tests/test_stateful_serialization.py` (Create):** Test Option A stateful save/load/inspect (`eqx.nn.BatchNorm`,
  `ReferenceBatchNorm`, nested PyTree state tuples, cross-process / remapped `StateIndex.marker` reload, `PMT.head`
  substate -> standalone `PlainMaskDecoder` reload, shared/orphan `StateIndex` rejection, `from_pretrained_with_state`,
  `ignore_state=True`, and floating-only `dtype` cast preserving `int32`/`bool` state counters).
- **`tests/test_hub_manifest.py` (Create):** Validate `_hub_manifest.json` schema, 40-char commit SHAs, 64-hex SHA-256s,
  exact 136-model + 1-tokenizer coverage across 129 repos, and `models/hub_publish.py` `whoami()` preflight rejection +
  dry-run card rendering.
- **`tests/cases/sam31_video_fixture.py` (Modify):** Load `sam31/sam31_video_reference.safetensors` from
  `RhizomeResearch/meristax-test-fixtures` (`repo_type="dataset"`) pinned by 40-char commit SHA and SHA-256; remove
  `lz4`.
- **`tests/test_serialization.py` (Modify):** Replace `.tar.lz4` / `requests` tests with `safetensors` sharding,
  `CheckpointLimits` header scanning, `from_pretrained` / `push_to_hub` (mocked `hf_hub_download` / `HfApi`), zero-alloc
  `filter_eval_shape` + `dtype`/`device` placement, `ignore_mismatched_head`, `strict=False`, and lazy import assertion
  (`"huggingface_hub" not in sys.modules` after `import meristax`); remove the v2-alpha and `_ScaleOnly` /
  `_StoredShift` older-layout tests and the `legacy_leaves_with_path` import.
- **`tests/test_checkpoint_expectations.py` (Modify):** Test `verify="strict"` single-fd buffer TOCTOU defense,
  `verify="fast"` stat+header reuse, `verify="auto"` 1 GiB threshold switching, `MERISTAX_VERIFY` override, and
  `safetensors` header limit rejections; remove `.tar.lz4` / v2-alpha / pre-2.8 legacy tests.
- **`tests/test_checkpoint_signature_stability.py` (Modify):** Update expected signature assertions for `safetensors`
  keypath signatures and regenerate `tests/data/model_structure_signatures.json`. Delete `PRE_2_8_SIGNATURES` and
  `test_pre_2_8_signature_is_still_accepted`, since `serialization._layout_for_signature` and its older-layout matching
  are removed.
- **Additional existing test updates (Modify):** `tests/test_pretrained_coverage.py`,
  `tests/test_pretrained_licenses.py`, `tests/core/test_factory.py`, `tests/test_catalog.py`,
  `tests/test_model_variant_inventory.py`, `tests/language/test_tokenizers.py`, `tests/vision/test_pmt.py`,
  `tests/vision/test_query_training.py`, `tests/conversion/test_cli.py`, `tests/test_reference_parity.py`,
  `tests/vision/test_sam3_reference.py`, `tests/test_distribution.py`, `tests/test_package_metadata.py`,
  `tests/finetune/test_serialization_bundle.py`, `tests/finetune/test_serialization_deltas.py`,
  `tests/finetune/test_serialization_codecs.py`, `tests/finetune/test_calibration.py`,
  `tests/finetune/test_peft_compatibility_primitives.py`, `tests/conversion/test_optional.py`,
  `tests/finetune/test_dense_probe.py`, `tests/timeseries/test_t0.py`, `tests/vision/test_models.py`, and
  `tests/vision/test_pmt_reference.py`.
- **`tests/tabular/test_tabpfn.py` (Modify):** Remove the older-layout TabPFN norm-bias tests (zero-bias drop,
  older-layout hashes, trained-bias rejection in `load_weights` and `load_delta`); reference parity covers the migrated
  TabPFN weights.
- **`tests/support/checkpoints.py` (Delete):** Its v2-alpha `drop_versioned_metadata` helper has no remaining users.
- **`tests/ci_shards.py` (No change):** Shards are test directories and file patterns, so
  `tests/test_stateful_serialization.py` and `tests/test_hub_manifest.py` join the `other` shard without edits; run
  `tests/ci_shards.py validate` to confirm every test file belongs to exactly one shard.

#### 19. Documentation and Per-Directory `EGM.md` Blueprints (Modify)

- **User & maintainer docs:** `README.md`, `docs/getting-started.md`, `docs/pretrained.md`, `docs/checkpoints.md`
  (including its "Legacy Archives" section), `docs/migration-v3.md`, `docs/stability.md`, `docs/model_catalog.md`,
  `docs/vision.md`, `docs/language.md`, `docs/segmentation.md`, `docs/testing.md`, `docs/sam3.md`,
  `docs/finetuning/serialization.md`, `docs/finetuning/pmt.md`, `docs/finetuning/dense_probe.md`,
  `docs/finetuning/generate_api_reference.py` (regenerate `docs/finetuning/api/serialization.md`),
  `tests/data/README.md`, `LICENSES/pretrained/README.md`, and `AGENTS.md`.
- **EGM contracts (sync after checks pass):** `src/meristax/EGM.md`, `src/meristax/core/EGM.md`,
  `src/meristax/vision/EGM.md`, `src/meristax/vision/layers/EGM.md`, `src/meristax/vision/models/EGM.md`,
  `src/meristax/language/EGM.md`, `src/meristax/audio/models/EGM.md`, `src/meristax/tabular/layers/EGM.md`,
  `src/meristax/tabular/models/EGM.md`, `src/meristax/timeseries/models/EGM.md`, `src/meristax/finetune/EGM.md`, and
  `src/meristax/finetune/peft/EGM.md`.

### Verification Plan

- **Static Analysis, Formatting, and Docs Sync:**
  - `devenv shell -- uv run ruff check src tests examples models`
  - `devenv shell -- uv run ruff format --check src tests examples models`
  - `devenv shell -- uv run mdformat --check --wrap 120 ./*.md LICENSES docs examples models src tests`
  - `devenv shell -- uv run ty check src`
  - `devenv shell -- uv run python tests/ci_shards.py validate`
  - `devenv shell -- uv run python docs/finetuning/generate_api_reference.py --check`
- **Focused Unit & Contract Tests:**
  - `devenv shell -- uv run pytest tests/test_serialization.py tests/test_checkpoint_expectations.py tests/test_checkpoint_signature_stability.py tests/test_stateful_serialization.py tests/test_hub_manifest.py tests/test_pretrained_coverage.py tests/test_pretrained_licenses.py tests/language/test_tokenizers.py tests/vision/test_pmt.py tests/tabular/test_tabpfn.py tests/finetune/test_serialization_bundle.py tests/finetune/test_calibration.py -q`
- **Full Offline Suite & Minimum-Dependency Matrix:**
  - `devenv shell -- uv run pytest -q` (Python 3.12, 3.13, 3.14)
  - `uv pip install --resolution lowest-direct -e .` check validating `safetensors==0.8.0` and `huggingface-hub==1.8.0`.
- **Performance & Lazy-Import Checks:**
  - Assert `"huggingface_hub" not in sys.modules` immediately after importing `meristax` and `meristax.serialization`.
  - Measure peak device memory during `dinov3_vit7b16_pretrain_lvd1689m(pretrained=True, dtype=jnp.bfloat16)` to confirm
    ~1× bf16 VRAM (~14 GB) and zero `/tmp` staging writes.
- **Post-Migration End-to-End Parity & Cleanup Verification:**
  - With `HF_HOME` set to a fresh empty directory, run `models/prefetch_reference_checkpoints.py` so every pinned
    checkpoint is fetched from `RhizomeResearch/*`, then run
    `MERISTAX_REQUIRE_REFERENCE_CACHE=1 uv run pytest -m reference_parity tests/test_reference_parity.py tests/vision/test_sam3_reference.py tests/audio/test_preprocessing_parity.py`.
  - Confirm `models/migrate_equimo_to_meristax.py` and `artifact-staging/meristax-migration/` are deleted and absent
    from VCS status, and confirm
    `rg -n "lz4|legacy_layout|_legacy_stored|_layout_for_signature|PRE_2_8|poiretclement/equimo" src/ tests/` returns
    zero hits outside historical design/doc references.

______________________________________________________________________

*Drafted with EGM*
