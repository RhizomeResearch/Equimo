# Pretrained Weights, Checkpoint Format, and Hugging Face Hub Organization for Meristax

- **Author:** clementpoiret
- **Status:** Draft
- **Date:** 2026-12-08

______________________________________________________________________

## Overview

This design defines the checkpoint format, Hugging Face Hub organization, download and loading runtime, and one-time
migration from `poiretclement/equimo` for `meristax`. It covers four connected surfaces:

- **Checkpoint format:** An uncompressed directory layout (`config.json` plus named `model.safetensors`, sharded past
  `max_shard_bytes`, 4 GiB by default) used uniformly across pretrained Hub repositories, local `save_model`
  checkpoints, stateful Equinox models (`eqx.nn.State`), PMT checkpoints, and `meristax.finetune` delta and calibration
  artifacts.
- **Hugging Face Hub organization:** The `RhizomeResearch` organization (`https://huggingface.co/RhizomeResearch`)
  hosting ungated per-variant repositories (with component subfolders for multi-component systems such as SAM 3.1 and
  TIPS), curated through Hub Collections, linked to upstream repositories with `base_model`, and registered under
  `library_name: meristax`, plus one dataset repository for test fixtures (`RhizomeResearch/meristax-test-fixtures`).
- **Loading and verification runtime:** Zero-allocation template tracing (`eqx.filter_eval_shape`), Meristax's own
  bounded `safetensors` reader and writer (`meristax._safetensors`), loading one tensor at a time through aligned host
  buffers straight to caller-selected `dtype` and `device`/`sharding`, lazy-imported `huggingface_hub` (`hf-xet`)
  transport, per-repository commit and SHA-256 manifest pinning, and configurable warm-cache verification.
- **Cross-account migration:** A one-time migration path that reads the 136 verified checkpoints, the tokenizer, and the
  SAM 3.1 video fixture from frozen `poiretclement/equimo`, re-exports them without older-layout stored leaves (pre-2.8
  computed tables and TabPFN's always-zero norm biases), publishes them with an explicit organization-scoped token whose
  account and write access are checked before any write, records source provenance in each `config.json`, and deletes
  the temporary migration script once verification passes.

## The Problem

The current pretrained-weight distribution in `poiretclement/equimo` and its `.tar.lz4` + `weights.eqx` checkpoint
format create operational, legal, performance, and developer-experience failures as the library moves to `meristax`:

- **Single-repository license collision:** All 136 checkpoints across 12 families sit in one personal repository
  declared `license: other`, even though those families carry distinct terms (Apache 2.0, BSD 3-Clause, CC BY-NC 4.0,
  FAIR Noncommercial Research License v1, DINOv3 License, SAM License, and TABPFN-3 License v1.0). Hub license badges,
  per-model attribution, and per-model compliance cannot be expressed accurately in one repository.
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
  PMT checkpoints, and fine-tuning/calibration artifacts using JSON metadata plus named `safetensors` files (shards of
  at most `max_shard_bytes`, 4 GiB by default, except that a larger tensor gets a shard of its own), eliminating `lz4`
  and positional `.eqx` streams across the package.
- **Cross-process stateful model support:** Save and reload Equinox modules paired with `eqx.nn.State` (including
  `ReferenceBatchNorm` in `PMT` and user-defined stateful modules) deterministically across separate Python processes
  and enclosing wrapper classes without coupling to Equinox's internal `State._state` markers or positional
  `FlattenedIndexKey` order.
- **Low-memory, low-latency loading:**
  - Pretrained factory calls trace shapes with `eqx.filter_eval_shape` and read tensors one at a time into aligned host
    buffers placed directly on the target `device`/`sharding` and cast to the target `dtype`, keeping peak accelerator
    memory at 1× the target-dtype model size plus the stored-dtype transfers still pending for the file being placed,
    bounded by its shard size (one tensor on CPU); the host buffers of those pending transfers are bounded the same way.
    For example, loading a 28 GB fp32 checkpoint with `dtype=jnp.bfloat16` leaves about 14 GB on device, and peaks at
    most one 4 GiB shard above that while a shard is placed.
  - Warm cached loads avoid archive decompression and `/tmp` staging copies, so the Hugging Face cache holds one
    uncompressed copy of the weights; the `hf-xet` chunk cache can hold another, up to its size cap, unless
    `HF_XET_CHUNK_CACHE_SIZE_BYTES` is lowered.
  - `import meristax` pays zero `huggingface_hub` (or JAX) import latency (lazy import on Hub operations only).
- **Symmetric, forgiving developer API:** Support both factory-first (`dinov2_vits14_reg(pretrained=True)`) and
  Hub-first (`from_pretrained(...)`) loading across short variant IDs, `RhizomeResearch/<slug>` repos, third-party
  repos, `subfolder=` multi-component repos, and local paths; support controlled partial loading (head mismatch /
  `strict=False`) and `push_to_hub(...)`.
- **`RhizomeResearch` HF Organization with accurate metadata:** Host all 136 pretrained models under `RhizomeResearch/*`
  (`https://huggingface.co/RhizomeResearch`, ungated, with per-repo `LICENSE`, `NOTICE`, `base_model`,
  `library_name: meristax`, and HF Collections), keeping `poiretclement/equimo` frozen for existing `equimo==2.x` users.
- **Supply-chain integrity with configurable warm checks:** Pin every built-in model in
  `src/meristax/_hub_manifest.json` by `repo_id`, optional `subfolder`, 40-character immutable commit SHA, and per-file
  SHA-256. Verify SHA-256 on every download, enforce `CheckpointLimits` on `safetensors` headers before array
  allocation, and provide configurable warm-cache verification (`fast` vs `strict`).
- **Safe cross-account migration with full cleanup:** Migrate all 136 checkpoints and the TIPS SentencePiece tokenizer
  under an explicit target HF login/token (never ambient CLI credentials), drop older-layout stored leaves (pre-2.8
  computed tables and TabPFN's always-zero norm biases, rejecting any stored value that differs from what Meristax
  computes beyond floating-point rounding) and v2-alpha compatibility code, record source archive provenance in every
  migrated `config.json`, verify bit-exact output parity between each source checkpoint, as current Meristax loads it,
  and its re-export, and delete the temporary migration script once migration finishes.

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
  single 24 GB GPU.
- **When:** The user calls `dinov3_vit7b16_pretrain_lvd1689m(pretrained=True, dtype=jnp.bfloat16, device=gpu0)`.
- **Then:** `meristax` lazily imports `huggingface_hub`, downloads the sharded `safetensors` files at the pinned
  40-character commit SHA from `RhizomeResearch/dinov3-vit7b16-pretrain-lvd1689m`, verifies every shard's SHA-256
  against `_hub_manifest.json`, traces the model with `eqx.filter_eval_shape`, reads each tensor through one file handle
  into an aligned host buffer, places it on `gpu0` and casts it to `bfloat16` without allocating a random fp32 copy or
  writing to `/tmp`, and returns an inference-mode model holding ~14 GB of VRAM (while a shard is placed, its pending
  float32 transfers can add up to that shard's size, at most 4 GiB). Subsequent warm runs load directly from the Hugging
  Face cache without archive extraction.

### CUJ 2: Hub-First Loading of Official Multi-Component and Third-Party Repositories

- **Given:** `RhizomeResearch/sam3.1` hosts `multiplex/` and `text/` subfolders, and a community user has pushed a
  fine-tuned ConvNeXt model to `alice/convnext-tiny-plants` via `push_to_hub`.
- **When:** A user calls `meristax.from_pretrained("RhizomeResearch/sam3.1", subfolder="text")` or
  `meristax.from_pretrained("alice/convnext-tiny-plants")`, or calls
  `convnext_tiny(pretrained=True, num_classes=10, ignore_mismatched_head=True)`.
- **Then:** `from_pretrained` reads `config.json`, resolves the registered architecture class, enforces
  `CheckpointLimits` on the `safetensors` header before reading tensor payloads, validates keys/shapes, and returns the
  loaded model. Partial head-mismatch loading keeps the pretrained backbone weights, initializes only the newly sized
  head leaves from the factory's `key`, and logs the skipped keys.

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
  optionally publishes it with
  `push_bundle_to_hub("alice/dinov3-lora-crops", path, base_model="RhizomeResearch/dinov3-vitl16-pretrain-lvd1689m")`.
- **Then:** The saved directory contains no `.tar.lz4` or `.eqx` files, validates `base_digest`, the SHA-256 of every
  tensor file recorded in `adapter_config.json`, and `CheckpointLimits` on reload, and displays `base_model` and
  `library_name: meristax` metadata on Hugging Face Hub.

### CUJ 5: Cross-Account Migration and Script Removal

- **Given:** `poiretclement/equimo` is frozen at commit `8add307d131813078a1707eaa0923b32eac7ba27`, and the maintainer's
  own Hugging Face account, a member of the `RhizomeResearch` organization with the write role, holds a fine-grained
  token scoped to `RhizomeResearch` (`repo.write` and `collection.write`) in `MERISTAX_PUBLISH_HF_TOKEN`.
- **When:** The maintainer runs
  `models/migrate_equimo_to_meristax.py run --staging artifact-staging/meristax-migration --expected-user <hf-user>`,
  which first checks the token with `HfApi(token=...).whoami()` (it must belong to `--expected-user`, not be read-only,
  hold the `write` or `admin` role in `RhizomeResearch`, and, if fine-grained, grant `repo.write` and `collection.write`
  there), then, one repository at a time, downloads its Equimo archives anonymously, validates their digests, loads them
  into the model the current pretrained factory builds (or, for TIPS text encoders, which have no factory, a
  `TextTransformerEncoder` traced from the archive's recorded `model_config`) and strips older-layout stored leaves
  (pre-2.8 computed tables and TabPFN's always-zero norm biases, each checked against the value Meristax computes),
  re-exports `config.json` (recording source archive SHA-256 and commit) + `model.safetensors` (or an index and shards
  past 4 GiB), plus `sentencepiece.model` for TIPS text components, verifies bit-identical leaves and exact output
  parity, publishes to `RhizomeResearch/*`, pins the commit in `src/meristax/_hub_manifest.json`, and adds the
  repository to its Collection. After pinning the fixture dataset's commit by hand as `REVISION` in
  `tests/cases/sam31_video_fixture.py`, the maintainer runs
  `models/migrate_equimo_to_meristax.py verify --staging artifact-staging/meristax-migration` from an empty cache, and
  deletes the temporary migration script once it passes.
- **Then:** All 136 models and the TIPS tokenizer load directly from `RhizomeResearch/*` with pinned digests, the SAM
  3.1 video fixture loads from the dataset `RhizomeResearch/meristax-test-fixtures` at its pinned commit,
  `poiretclement/equimo` remains untouched for `equimo==2.x` users, every write to `RhizomeResearch/*` used only the
  token in `MERISTAX_PUBLISH_HF_TOKEN` (never a saved login, `HF_TOKEN`, or `git`), and the temporary migration script
  is removed from the repository.

## Technical Plan (Architecture)

### High-Level Architecture and Loading Flow

Every pretrained download, local checkpoint save/load, stateful model save/load, PMT checkpoint, and fine-tuning
artifact flows through one `safetensors` + JSON I/O layer under `meristax.serialization`, `meristax._safetensors`, and
`meristax._hub`.

```text
Caller: dinov3_vit7b16_pretrain_lvd1689m(pretrained=True, dtype=bf16, device=gpu0)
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
             │  - Unpinned repo -> Hub model_info   │
             │    (files_metadata) on every load    │
             └──────────────────┬───────────────────┘
    ┌── Local directory ────────┤ Hub source (lazy import huggingface_hub)
    │   (no fetch, .sha256      │
    │   record, or verify)      ▼
    │        ┌──────────────────────────────────────┐
    │        │  2. Fetch & Cache Record (Hub only)  │
    │        │  - hf_hub_download (hf-xet) at       │
    │        │    40-char commit SHA                │
    │        │  - (size, mtime_ns) matches .sha256  │
    │        │    record: trust its digest if it    │
    │        │    equals pinned / Hub-stated SHA-256│
    │        │  - Else hash in full; re-download    │
    │        │    once on mismatch; write atomic    │
    │        │    record {sha256,size,mtime_ns}     │
    │        └──────────────────┬───────────────────┘
    └───────────────────────────┤
                                ▼
             ┌──────────────────────────────────────┐
             │  3. Headers, Template & Matching     │
             │  - Parse config.json (schema v1)     │
             │  - Read safetensors headers vs       │
             │    CheckpointLimits before payloads  │
             │  - eqx.filter_eval_shape(make)       │
             │    (make_with_state if stateful;     │
             │    load_weights takes the model)     │
             │  - Match canonical keypaths, shapes  │
             │    and dtypes before any read        │
             └──────────────────┬───────────────────┘
                                │
         ┌──────────────────────┴──────────────────────┐
         │ Hub source; verify resolves to "strict"     │ Hub source; verify resolves to "fast"
         │ (explicit strict, OR auto & <= 1 GiB)       │ (explicit fast, OR auto & > 1 GiB),
         │                                             │ or a local directory (verify ignored)
         ▼                                             ▼
┌─────────────────────────────────┐     ┌──────────────────────────────────┐
│ Read each tensor via 1 open fd  │     │ Read each tensor via 1 open fd   │
│ into aligned buffers, hash every│     │ (no hashing, extraction or /tmp; │
│ byte, check SHA-256 at EOF (not │     │ files named in expected_sha256   │
│ files this fetch just hashed)   │     │ always hashed as read)           │
└────────────────┬────────────────┘     └────────────────┬─────────────────┘
                 └──────────────────────┬────────────────┘
                                        ▼
             ┌──────────────────────────────────────┐
             │  4. Streamed Placement               │
             │  - jax.device_put(arr, device)       │
             │  - Cast floating leaves to dtype     │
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
├── model.safetensors                 # Single weight file when the tensors fit one shard
│   # OR when they need more than one (max_shard_bytes, 4 GiB by default):
├── model.safetensors.index.json      # Standard HF weight_map + metadata.total_size
├── model-00001-of-0000N.safetensors  # Shards of <= max_shard_bytes; a larger tensor gets its own
├── state.safetensors                 # Present only when has_state=true (eqx.nn.State)
├── [tokenizer files]                 # Hub repos only (e.g. sentencepiece.model): staged by the publisher,
│                                     # fetched through the manifest's tokenizers table, never by checkpoint loads
├── README.md                         # Hub repos: generated model card
├── LICENSE                           # Hub repos: exact upstream license text
└── NOTICE                            # Hub repos: attribution and conversion notice
```

#### `config.json` Schema

Canonical JSON (`sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False`), read under
`CheckpointLimits.max_metadata_bytes` (default 16 MiB) and validated to hold exactly these fields with their JSON types
(a newer `format_version` asks the user to upgrade Meristax):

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
    "equimo_version": "...",
    "validation": { "...": "..." }
  },
  "meristax_version": "3.0.0",
  "jax_version": "0.11.2",
  "equinox_version": "0.13.6"
}
```

- `architecture` and `modality` store the registered modality-scoped model key (`meristax.registry.registered_key` on
  save, resolved through `meristax.registry.get_model_cls` on load), decoupling checkpoints from internal Python module
  refactorings. An unregistered class records `null`, and `from_pretrained` then refuses to rebuild it. `load_weights`
  and `inspect_checkpoint(model=...)` require the template's registered key to equal the recorded one.
- `model_config` holds JSON-primitive constructor kwargs used by Hub-first `from_pretrained`.
- Each weight `.safetensors` file also embeds `__metadata__` string headers (`format`, `format_version`, `architecture`
  when registered, `model_signature` (SHA-256 of the sorted tensor names and shapes, independent of dtype),
  `config_sha256`, and for sharded files `shard_index`/`shard_count`), keeping standalone `.safetensors` files
  self-identifying; loading checks them so files saved with another `config.json` are rejected.

#### Canonical Tensor Keypaths and Leaf Validation

- Move `path_to_str`, `str_to_path`, and `is_path_prefix` from `meristax.finetune.paths` into `meristax.core.paths`
  (re-exported by `meristax.finetune.paths` for compatibility), so root `meristax.serialization` does not import
  `meristax.finetune`. `meristax.core.paths` also names arrays the way checkpoints and bundles store them:
  `tensor_name`, `named_arrays`, `state_index_paths`, `state_arrays`, `bind_state`, and `is_state_index`.
- `named_arrays` walks the model with `jtu.tree_leaves_with_path(model, is_leaf=is_state_index)`:
  - Skip `eqx.nn.StateIndex` leaves (handled by state serialization).
  - Name only array leaves (`eqx.is_array`, or `jax.ShapeDtypeStruct` in `eqx.filter_eval_shape` templates). Other
    leaves, such as functions and the Python `p` and `inference` of `eqx.nn.Dropout`, are configuration the constructor
    rebuilds from `model_config`; they are not stored and raise no error.
  - Raise `ValueError` when two leaves get the same tensor name.
- On save, `save_model` (through `serialization._require_storable`) checks every named model and state array; the bundle
  and calibration writers apply the same dtype check (`meristax._safetensors.require_storable_dtype`):
  - Reject complex dtypes (`complex64`, `complex128`) with `TypeError` because `safetensors` stores real numeric and
    boolean dtypes only (`bool`, `int8`–`int64`, `uint8`–`uint64`, `float16`, `bfloat16`, `float32`, `float64`, and the
    `float8` formats `e4m3fn`, `e5m2`, `e4m3fnuz`, `e5m2fnuz`, `e8m0fnu`); typed PRNG key arrays raise `TypeError`
    suggesting `jax.random.key_data`.
  - Reject shared/aliased array references (same underlying array object at two paths) and abstract
    `jax.ShapeDtypeStruct` leaves with `ValueError`.
- On load, the errors are `ValueError`: a header dtype outside `SAFETENSORS_DTYPES` is rejected while the header is
  parsed, and a stored dtype that does not fit the template leaf (equal dtypes, or both floating) is a mismatch.
- `meristax._safetensors.write_safetensors` writes tensors in a fixed order (widest item size first, then by name, as
  the reference implementation orders them, so every tensor is aligned to its item size), with key-sorted `__metadata__`
  and an 8-byte-aligned data section, so repeated saves of the same model and metadata produce byte-identical files.
  Shards are filled in tensor-name order (`plan_shards`).
- All stored arrays—both trainable parameters and `buffer()` arrays—are saved in their native dtype. Computed
  `@property` tables (RoPE frequencies, coordinate grids) are not PyTree leaves and are never written.

#### Stateful Model Serialization (`eqx.nn.State` — Option A)

Equinox's `make_with_state` sets `StateIndex.marker` to `f"{cls.__name__}{jtu.keystr(path)}"`, while
`jtu.tree_leaves_with_path(state)` hides those markers behind positional `FlattenedIndexKey` indices. To keep state
files portable across processes and across enclosing wrapper classes (such as saving a `PMT` decoder substate and
reloading it into a standalone `PlainMaskDecoder`):

1. **On save (`save_model(..., state=state)`):**
   - Walk `model` with `is_leaf=is_state_index` to collect the key path of each `StateIndex` by marker
     (`meristax.core.paths.state_index_paths`).
   - Verify a strict 1:1 bijection between `model`'s `StateIndex` leaves and the entries of `state`
     (`state.tree_flatten()`):
     - Raise `ValueError` if two paths in `model` hold the same `StateIndex` (`marker` seen twice).
     - Raise `ValueError` if any `StateIndex` in `model` is missing from `state`.
     - Raise `ValueError` if `state` contains any marker not reachable in `model` (orphan `StateIndex`), pointing to
       `state.substate(model)`.
     - Raise `ValueError` if `model` has `StateIndex` leaves while `state is None`, or if `state` is given while `model`
       has no `StateIndex` leaves; when `model` has `StateIndex` leaves, raise `TypeError` if `state` is not an
       `eqx.nn.State`.
   - For each `StateIndex`, name the arrays of its value with `named_arrays(value, prefix=rel_path)`
     (`meristax.core.paths.state_arrays`):
     - Single array leaf (`subpath == ()`) -> key `path_to_str(rel_path)`.
     - Nested PyTree of arrays (for example `eqx.nn.BatchNorm`'s `(running_mean, running_var)` tuple) -> key
       `path_to_str(rel_path + key_path_to_path(subpath))`.
     - State arrays pass the same dtype and aliasing checks as model leaves.
   - Write state tensors to `state.safetensors` with `__metadata__` recording `format="meristax.state"`,
     `format_version="1"`, `state_signature`, and `config_sha256`, and set `"has_state": true` in `config.json`.
1. **On load (`load_weights(model, ..., state=template_state)` / `from_pretrained_with_state(...)`):**
   - If `config.json` declares `"has_state": true` and `state is None`, raise `ValueError` unless `ignore_state=True`.
   - If `state is not None` and the checkpoint stores no state, raise `ValueError`; `has_state` must agree with the
     presence of `state.safetensors`.
   - Walk `template_model` to collect its live `StateIndex` paths in the current process and match the state tensors
     `template_state` names against the `state.safetensors` header exactly (names, shapes, and dtypes, where any
     floating dtype fits another) before any tensor is read.
   - Read the tensors of `state.safetensors` (preserving exact integer/bool dtypes; only casting floating state tensors
     if `dtype` is requested), and rebuild a new `eqx.nn.State` bound to `template_model`'s live `StateIndex.marker`
     keys via `eqx.nn.State.tree_unflatten` (`meristax.core.paths.bind_state`) without mutating `template_state`.

#### PMT, Fine-Tuning, and Calibration Checkpoints

- **PMT checkpoints (`meristax.vision.pmt_checkpoint`):** `_FullCheckpoint(model, mask_state)` and
  `_DecoderCheckpoint(head, mask_state)` drop the embedded `state` field and delegate directly to
  `save_model(..., state=state)` and `load_weights(..., state=state)`. The PMT configuration (`kind`, `base_digest`,
  `class_ontology`, ...) is the checkpoint's `model_config`, checked through `expected_model_config` before any tensor
  is read; a full checkpoint's recorded `base_digest` is then checked against the loaded encoder arrays. Relative
  `StateIndex` paths resolve cleanly for both full PMT and decoder-only artifacts.
- **Fine-tuning / PEFT bundles (`meristax.finetune.serialization`):** Directory containing `adapter_config.json` (format
  `"meristax.finetune.bundle"`, version `1`, `base_model`, `base_digest`, `peft_config` / `trainable_spec`, `has_state`,
  and `files`, the SHA-256 of every tensor file) plus `adapter_model.safetensors` (named delta tensors via
  `meristax.core.paths`) and optional `state.safetensors` when adapting a stateful model
  (`save_delta(..., model_state=state)`, `load_delta(base, path, state=template)`). Tensor files larger than
  `max_shard_bytes` (4 GiB by default) are split into numbered shards such as
  `adapter_model-00001-of-00002.safetensors`.
- **Calibration artifacts (`meristax.finetune.serialization`):** Directory containing `calibration.json` (format
  `"meristax.finetune.calibration"`, version `1`) plus `calibration.safetensors`.

### 2. Public Python API and Zero-Allocation Loading

```python
# meristax.serialization
type Placement = jax.Device | jax.sharding.Sharding
VerifyMode = Literal["auto", "fast", "strict"]  # meristax._hub
DEFAULT_MAX_SHARD_BYTES = 4 * 1024**3  # meristax._safetensors

def save_model(
    path: str | os.PathLike[str],
    model: eqx.Module,
    model_config: dict[str, Any],
    *,
    state: eqx.nn.State | None = None,
    variant: str | None = None,
    provenance: dict[str, Any] | None = None,
    input_spec: dict[str, Any] | None = None,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
) -> Path: ...

@overload
def load_weights[M: eqx.Module](
    model: M,
    source: str | os.PathLike[str] | None = None,
    *,
    path: str | os.PathLike[str] | None = None,
    subfolder: str | None = None,
    revision: str | None = None,
    state: None = None,
    inference_mode: bool = True,
    dtype: DTypeLike | None = None,
    device: Placement | None = None,
    strict: bool = True,
    ignore_mismatched_head: bool = False,
    ignore_state: bool = False,
    verify: VerifyMode | None = None,
    expected_sha256: Mapping[str, str] | str | None = None,
    expected_model_config: dict[str, Any] | None = None,
    limits: CheckpointLimits | None = None,
) -> M: ...

@overload
def load_weights[M: eqx.Module](
    model: M,
    source: str | os.PathLike[str] | None = None,
    *,
    path: str | os.PathLike[str] | None = None,
    subfolder: str | None = None,
    revision: str | None = None,
    state: eqx.nn.State,
    ...
) -> tuple[M, eqx.nn.State]: ...

def from_pretrained(
    source: str | os.PathLike[str],
    *,
    subfolder: str | None = None,
    revision: str | None = None,
    inference_mode: bool = True,
    dtype: DTypeLike | None = None,
    device: Placement | None = None,
    strict: bool = True,
    ignore_mismatched_head: bool = False,
    key: PRNGKeyArray | None = None,
    verify: VerifyMode | None = None,
    limits: CheckpointLimits | None = None,
    **config_overrides: Any,
) -> eqx.Module: ...

def from_pretrained_with_state(
    source: str | os.PathLike[str],
    *,
    subfolder: str | None = None,
    revision: str | None = None,
    inference_mode: bool = True,
    dtype: DTypeLike | None = None,
    device: Placement | None = None,
    strict: bool = True,
    ignore_mismatched_head: bool = False,
    key: PRNGKeyArray | None = None,
    verify: VerifyMode | None = None,
    limits: CheckpointLimits | None = None,
    **config_overrides: Any,
) -> tuple[eqx.Module, eqx.nn.State]: ...

def inspect_checkpoint(
    path: str | os.PathLike[str],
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
    variant: str | None = None,
    provenance: dict[str, Any] | None = None,
    input_spec: dict[str, Any] | None = None,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    subfolder: str | None = None,
    private: bool | None = None,
    token: str | None = None,
    commit_message: str = "Upload Meristax checkpoint",
    card_metadata: dict[str, Any] | None = None,
) -> str: ...

# meristax.finetune
def push_bundle_to_hub(
    repo_id: str,
    path_or_bundle: str | os.PathLike[str] | FineTuneBundle,
    *,
    base_model: str | None = None,  # Hub repository id of the adapted model
    subfolder: str | None = None,
    private: bool | None = None,
    token: str | None = None,
    commit_message: str = "Upload Meristax fine-tuning bundle",
    card_metadata: dict[str, Any] | None = None,
    limits: CheckpointLimits | None = None,
) -> str: ...
```

- `load_weights` takes no `key`: it keeps the template's own values for leaves it does not load, so loading into an
  abstract `eqx.filter_eval_shape` template with leaves to keep raises `ValueError`. `from_pretrained`,
  `from_pretrained_with_state`, and the pretrained factories pass their constructor `key` (default
  `PRNGKey(DEFAULT_SEED)`, 42) to initialize only those leaves.
- `push_to_hub` and `push_bundle_to_hub` upload through `meristax._hub.push_artifact_to_hub` in one
  `HfApi.create_commit` that replaces the artifact already in the target folder (deleting its stale files, such as the
  shards of a larger model) and refuses a folder holding the other kind of artifact. A root upload writes a `README.md`
  whose front matter sets `library_name: meristax` and lists its tags as `jax`, `equinox`, `meristax`, then the
  checkpoint's modality (or the bundle's method), then any `card_metadata` tags, without repeats; passing
  `card_metadata` (or `base_model`) with `subfolder` raises `ValueError`, since a subfolder upload writes no card.
  `push_bundle_to_hub` uploads a saved bundle's files as they are and refuses ones whose SHA-256 no longer matches
  `adapter_config.json`.
- `import meristax` imports neither JAX nor `huggingface_hub`: `meristax.from_pretrained` and
  `meristax.from_pretrained_with_state` are resolved lazily through the package's module `__getattr__`.

#### Performance and Placement Rules

- **Zero-allocation factory construction (`meristax.core.factory.build_model_variant`):**
  - When `pretrained=True`, trace the model template via `eqx.filter_eval_shape` of the factory's constructor call
    (`model_cls(**cfg, key=key)`) instead of instantiating random arrays on device, and load the variant's pinned files
    (`meristax._hub.pinned_source`, never a local path) through `meristax.serialization._load_built`. Leaves the
    checkpoint does not provide (a resized head) are computed by running only their part of the constructor under
    `eqx.filter_jit`. Factories load stateless checkpoints; stateful checkpoints load through
    `from_pretrained_with_state`, which traces `eqx.nn.make_with_state`.
  - Forward `dtype`, `device`, `ignore_mismatched_head`, `verify`, `revision`, and `limits` from every factory to the
    loader; passing any of them without `pretrained=True` raises `ValueError` before the model is built.
- **Streamed placement and dtype casting:**
  - Read one tensor at a time through one open file handle (`meristax._safetensors.read_tensors`, using `readinto`) into
    a new 64-byte-aligned host buffer owned by that read alone, place it with
    `jax.device_put(arr, device, may_alias=True)` (JAX's default device when `device is None`; on CPU the placed array
    adopts the buffer without a copy), then cast only floating arrays (`jnp.issubdtype(arr.dtype, jnp.floating)`) when
    `dtype` is supplied (never cast integer or boolean buffers/counters; a non-floating `dtype=` raises `ValueError`).
  - For sharded checkpoints, read and place one shard at a time (`jax.block_until_ready` per file) so host memory stays
    bounded to at most one shard.
- **Partial / head-mismatch loading:**
  - `strict=True` (default) requires exact key and shape equality across every leaf (and equal dtypes, except that any
    floating dtype fits another).
  - `ignore_mismatched_head=True` checks each missing, unexpected, or shape- or dtype-mismatched key (dtypes mismatch
    unless both are floating) against `canonical_tags_for_path` / `resolve_tagger` (`meristax.core.tags`): if the leaf
    carries the `"head"` tag, the template keeps its own value for that leaf and the skip is logged; for an abstract
    template, `from_pretrained`, `from_pretrained_with_state`, and the factories initialize it from the constructor
    `key`, while `load_weights` raises `ValueError`; any non-head mismatch still raises `ValueError`.
  - `strict=False` skips and logs missing or unexpected keys anywhere while still rejecting shape mismatches and
    non-floating dtype mismatches on loaded keys.
- **Lazy Hub imports:**
  - `huggingface-hub>=1.8.0` (which installs `hf-xet` on x86-64 and ARM64) and `httpx>=0.28.1` replace `lz4` and
    `requests` in `[project].dependencies`. Meristax reads and writes `safetensors` files itself
    (`meristax._safetensors`, on `numpy` and `ml_dtypes` dtypes through JAX), so the `safetensors` package is only a
    `dev` dependency, used by tests as the reference reader and writer; `lz4` moves to the `dev` group for the migration
    script.
  - All `huggingface_hub` imports sit inside `meristax._hub` helper functions, never at package import time.
  - `SentencePieceTokenizer` in `meristax.language.tokenizers` resolves `"sentencepiece_tips"` from `_hub_manifest.json`
    via `meristax._hub.download_single_file`, hashing the bytes it reads against the pinned SHA-256 again
    (`meristax._io.read_verified`), and uses lazy `httpx` for arbitrary explicit `url=` downloads.

### 3. Verification and Security Model (`verify="auto" | "fast" | "strict"`)

- **Precedence:** Explicit `verify=` argument overrides `MERISTAX_VERIFY` env var, which overrides the default `"auto"`
  (`meristax._hub.resolve_verify_mode`); an invalid value raises `ValueError` before anything is fetched.
- **Cold downloads (always verified):**
  - Built-in manifest identifiers pass the pinned 40-character commit SHA to
    `hf_hub_download(repo_id, filename, revision=...)`, fetching only checkpoint files (`config.json`, weights, index,
    `state.safetensors`).
  - Every newly downloaded `.safetensors` file is hashed in full against the manifest's per-file SHA-256, or, for
    repositories the manifest does not pin (and pinned ones at an explicit `revision=`), against the LFS SHA-256 the Hub
    states in `HfApi.model_info(files_metadata=True)`. A `.safetensors` file without a stated SHA-256 (not stored in
    LFS) raises `ValueError`, and for these sources the file sizes the Hub states are checked against `CheckpointLimits`
    before anything is downloaded (a pinned source needs no Hub API call; an unpinned one queries `model_info` on every
    load, warm or cold). Small JSON files the Hub stores in git are checked against their git blob ID when read.
  - A cached file whose trusted digest is a SHA-256 and does not match it is downloaded again once
    (`force_download=True`); a second mismatch raises `ValueError`. A git-stored JSON file checked against its git blob
    ID is not downloaded again: a mismatch raises `ValueError` when it is read.
  - After passing, a `.sha256` sidecar JSON (`{"sha256": ..., "size": ..., "mtime_ns": ...}`) is written beside the
    cached path by atomic replace (`meristax._io.atomic_file`), without a file lock; a read-only cache only warns and
    stays loadable.
- **Warm cached loads:**
  - Compute `total_weight_bytes` from `stat().st_size` of all weight and state `.safetensors` files.
  - Resolve `"auto"` -> `"strict"` when `total_weight_bytes <= 1 GiB` (`1024**3` bytes), else `"fast"`
    (`meristax._hub.hashes_on_load`).
  - Every load reads the 8-byte header length and JSON header of each file under `CheckpointLimits` (file bytes, header
    bytes, shard count, tensor count, rank, dimension, per-tensor bytes, total array bytes, dtype allowlist) and
    requires the tensors to tile the data section exactly (no overlap, gap, or trailing bytes) before any payload is
    read. JSON files are read whole and hashed against their trusted digest.
  - **Cache record check (every fetch, every mode):** `meristax._hub.fetch_checkpoint` trusts a cached `.safetensors`
    file whose `(size, mtime_ns)` matches its `.sha256` record when the record's digest matches the pinned or Hub-stated
    digest, and downloads it again when that digest differs. A file without a current record, or whose size or mtime
    changed, is hashed in full and downloaded again only if that hash does not match; its record is then rewritten.
  - **`"strict"` path:** For each file sequentially, open one file descriptor, re-check that it still starts with the
    header read before and has the same size, read every tensor through it into aligned buffers while hashing every byte
    (header included), and compare the digest with the trusted one (pinned manifest digest, Hub-stated digest, or
    `expected_sha256`) at end of file, raising `ValueError` on mismatch, so the bytes checked are the bytes used. Files
    this fetch just downloaded and hashed are not hashed twice.
  - **`"fast"` path:** After the cache record check, read tensors the same way without hashing; files named in
    `expected_sha256` are always hashed as they are read.
- **Local paths (`path=`):** `inspect_checkpoint` validates `config.json`, the weight index, and every `safetensors`
  header without loading weight payloads; `load_weights(path=...)` never reaches the network, enforces
  `CheckpointLimits`, and hashes the files named in `expected_sha256` as it reads them (`verify` does not apply).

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
- **HF Collections on the `RhizomeResearch` org (described in `[collections]` of
  `models/huggingface/repositories.toml`):**
  - *Vision — DINOv2 & DINOv3*, *Vision — SigLIP 2 & TIPS*, *Vision — SAM 3.1*, *Vision — ConvNeXt V1 & V2*, *Vision —
    EUPE & LingBot-Vision*, *Audio (AST)*, *Tabular (TabPFN v3)*, and *Time Series (T0)*.
  - The publisher creates them and adds repositories with `--collections`; the Hub API cannot pin collections, so
    pinning them on the organization page is a manual step.
- **Model card YAML frontmatter (generated per repo):**
  - `library_name: meristax` (registered via PR to `huggingface/huggingface.js` once initial repos are live)
  - `base_model: <upstream-org/repo>` (1:1 link to upstream HF repos where available)
  - `license:` (SPDX ID for Apache-2.0 / BSD-3-Clause / CC-BY-NC-4.0, or `license: other` + `license_name:` +
    `license_link: LICENSE` for DINOv3, SAM, TabPFN-3, and EUPE)
  - `pipeline_tag:` (per family, overridable per repository) and `tags: [jax, equinox, meristax, <modality>, ...]`
    followed by the family's tags.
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

- Model entries hold exactly `repo_id`, `subfolder` (`null` for a root checkpoint), `revision`, `modality`, `family`,
  `license`, `total_weight_bytes` (on-disk size of the weight and state files), and `files`, which pins only checkpoint
  files by repository path; `license` is the family's `license_name` from `repositories.toml`, or else its SPDX
  `license`. Tokenizer entries hold `repo_id`, `subfolder`, `revision`, and `files`. The publisher writes the file with
  sorted keys.
- **Source resolution order in `meristax._hub`:**
  1. Existing local path (`Path` or string path on disk).
  1. Exact variant key in `_hub_manifest.json["models"]` (e.g. `"dinov2_vits14_reg"`).
  1. Unique matching `(repo_id, subfolder)` in `_hub_manifest.json["models"]` when `revision is None` (e.g.
     `"RhizomeResearch/dinov2-vits14-reg"` uses the pinned commit and SHA-256 automatically).
  1. Arbitrary Hub `repo_id` (or built-in repo with explicit custom `revision=`), resolved via `hf_hub_download`.

### 5. Cross-Account Migration and Publishing Pipeline

Two separate tools keep ongoing publishing cleanly separated from one-time Equimo legacy conversion:

1. **Permanent publisher (`models/hub_publish.py`):**
   - Idempotent CLI for ongoing model releases and updates:
     `MERISTAX_PUBLISH_HF_TOKEN=... python models/hub_publish.py [--staging <dir>] --expected-user <hf-user> [--only <repo-or-variant> ...] [--collections] [--private] [--force] [--dry-run]`.
     A run needs `--staging`, `--collections`, or both. `--staging` holds one `save_model` directory per variant
     (`<staging>/<variant>/`, with companion files such as `sentencepiece.model`) and one directory per dataset
     repository. Repositories, families, licenses, citations, collections, and tokenizer files are data in
     `models/huggingface/repositories.toml`.
   - **Zero ambient credentials:** Reads the token only from the environment variable `--token-env` names (default
     `MERISTAX_PUBLISH_HF_TOKEN`), never a saved Hugging Face login or `HF_TOKEN`. Requires `--expected-user <account>`
     (unless `--dry-run`); `--org` defaults to `RhizomeResearch`. Calls `HfApi(token=token).whoami()` before any write
     and aborts unless the token belongs to `--expected-user`, is not read-only, its account holds the `write` or
     `admin` role in `--org` (unless `--org` is that account's own namespace), and, for a fine-grained token, it grants
     `repo.write` (and `collection.write` with `--collections`) scoped to `--org`. It does not require a dedicated
     publishing account: a maintainer's own account that is a member of the organization, with an organization-scoped
     write token, passes these checks.
   - Renders `README.md` from `models/huggingface/README.md` and the family data, copies the family's license snapshot
     from `LICENSES/pretrained/` as `LICENSE`, renders `NOTICE` from `models/huggingface/NOTICE`, compares the staged
     files' SHA-256s against `_hub_manifest.json` so repositories it already pins are skipped (`--force` commits anyway;
     a dataset repository, which the manifest does not pin, is committed on every run and its file digests printed), and
     commits via `HfApi.create_commit` (`CommitOperationAdd` plus `CommitOperationDelete` for every file the repository
     held besides `.gitattributes`; HTTP API only—never local `git push`, preventing local `~/.gitconfig` identity
     leakage). Where `hf-xet` is installed, LFS uploads go through it, so its cache directory (`HF_XET_CACHE`, by
     default under `HF_HOME`) must be writable when publishing. It backs off exponentially on HTTP `429` rate limits (up
     to 6 attempts, at least as long as the Hub asks), writes the returned 40-char commit SHAs and file SHA-256s
     atomically back into `src/meristax/_hub_manifest.json` after each commit, and then, with `--collections`, adds the
     selected repositories that are staged or already pinned in the manifest to their family's Collection (creating it
     when missing). Without `--staging` a run only syncs Collections, so one the Hub's daily Collection-creation limit
     stopped can be rerun alone. `--dry-run` hashes, checks, and renders everything without a token or network.
1. **Temporary one-shot migration script (`models/migrate_equimo_to_meristax.py` — deleted after completion):**
   - `run --staging <dir> --expected-user <hf-user>` checks the token in `MERISTAX_PUBLISH_HF_TOKEN`
     (`hub_publish.authenticated_api`, with `collection.write`) before any conversion, then reads each repository's
     `.tar.lz4` archives (and `models/tokenizers/sentencepiece_tips.model` and `sam31_video_reference.tar.lz4`) from
     frozen `poiretclement/equimo@8add307d131813078a1707eaa0923b32eac7ba27` with **`token=False`** (anonymous public
     download, verified against the script's `ARCHIVE_SHA256` table and, for the tokenizer, `TOKENIZER_SHA256` in
     `models/tips_text.py`). `--convert-only` converts and checks without publishing or a token (`--expected-user` is
     required otherwise), `--keep-staged` keeps staged checkpoints after publishing, and `--only` limits the run. The
     script sets `HF_XET_CHUNK_CACHE_SIZE_BYTES=0` unless already set, so `hf-xet` keeps no second copy of the weights
     it downloads.
   - Runs in an isolated staging directory such as `artifact-staging/meristax-migration/` (Syncthing-ignored; the
     repository does not ignore `artifact-staging/`, so it is kept out of git and pytest locally, for example by an
     `artifact-staging/.gitignore` holding `*` and a `conftest.py` with `collect_ignore_glob`), with `downloads/`,
     `staged/<variant>/`, and `hub-cache/`; archives are deleted once read and staged checkpoints once published, so the
     disk holds about one repository at a time. It builds the abstract template by running the current pretrained
     factory with its `build_model_variant` call traced (TIPS text encoders, which have no factory, use the archive's
     recorded `model_config`), so `config.json` records the current factory configuration rather than the archive's
     (which for TabPFN still names `norm_layer="rmsnorm"` and `eps=1e-5`). A self-contained legacy reader reads the
     positional `weights.eqx` stream after matching its leaf paths and shapes to the current or the older layout
     (`OLDER_STORED_LEAVES`, so none of that legacy code stays in `src/meristax/`): pre-2.8 computed tables must match
     the values Meristax recomputes on the CPU within four machine epsilons (relative and absolute; integer tables
     exactly), and every TabPFN norm `bias` must be exactly zero; both are then dropped.
   - Saves through `models/_conversion.save_converted` (recording `equimo_repo`, `equimo_revision`,
     `equimo_archive_sha256`, `equimo_version`, and upstream fields in `provenance`), which moves the checkpoint into
     `staged/<variant>/` only once the model `from_pretrained` rebuilds from `config.json` has bit-identical leaves and
     exactly equal outputs on a fixed input.
   - Publishes each repository as soon as it is staged through `hub_publish.plan_uploads` / `publish_uploads` (with
     collections), which pins it in `src/meristax/_hub_manifest.json`; repositories the manifest already pins are
     skipped and checked staged checkpoints reused, so an interrupted run resumes. The fixture dataset's commit is
     pinned by hand as `REVISION` in `tests/cases/sam31_video_fixture.py`.
   - `verify --staging <dir>` refuses to start until every selected repository is published, which for the fixture
     dataset (selected unless `--only` leaves it out) means its `REVISION` is pinned, then downloads every published
     checkpoint, tokenizer, and the fixture into an empty cache per repository (deleted once checked), loads each
     checkpoint with `from_pretrained(variant, verify="strict")`, requires its pretrained factory to compute exactly the
     same outputs, then runs `models/prefetch_reference_checkpoints.py` and `pytest -m reference_parity` on the
     reference parity tests with `MERISTAX_REQUIRE_REFERENCE_CACHE=1`; `verify --only` checks the named repositories and
     skips the parity tests.
   - **Cleanup:** Once the verification pass succeeds and `_hub_manifest.json` is committed,
     `models/migrate_equimo_to_meristax.py` and `artifact-staging/meristax-migration/` are deleted, and `lz4` leaves the
     `dev` dependency group (relocking `uv.lock`).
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
  `safetensors` plus canonical JSON, read by Meristax's own parser. `CheckpointLimits` validates file sizes, shard
  count, header byte length, tensor count, rank, dimensions, per-tensor and total array bytes, and the dtype allowlist
  before allocating arrays; each limit error from those checks (`meristax._checkpoint_limits.limit_error`) names the
  `CheckpointLimits` field to raise for a trusted source. A `config.json` or weight index larger than
  `max_metadata_bytes` is refused by `meristax._io.read_verified`, whose error states only the byte limit; for an
  unpinned Hub source, the size the Hub states is checked first, before download, through `limit_error`, which names
  `max_metadata_bytes`.
- **Supply-chain pinning:** Every built-in model and tokenizer pins an immutable 40-character commit SHA and per-file
  SHA-256 digests in `src/meristax/_hub_manifest.json`. Cold downloads fail closed if no trusted SHA-256 exists or if
  the digest mismatches. Warm loads follow `verify="auto" | "fast" | "strict"` (default `"auto"`, 1 GiB threshold), with
  `"strict"` hashing every byte it places through the same file descriptor it reads them from, so the bytes checked are
  the bytes used (no local TOCTOU window).
- **Cross-account publishing isolation:** `models/hub_publish.py` never consumes a saved Hugging Face login or
  `HF_TOKEN`. It requires an explicit token in `MERISTAX_PUBLISH_HF_TOKEN` (or the variable `--token-env` names), checks
  `HfApi(token=...).whoami()` against `--expected-user`, the `write`/`admin` role in the organization (when it is not
  the account's own namespace), and (for fine-grained tokens) organization-scoped `repo.write` / `collection.write`
  before any write, and commits through the Hub HTTP API so local `~/.gitconfig` identity never leaks into Hub commits.
  The migration publishes with a maintainer's own account, a member of `RhizomeResearch`, using a fine-grained token
  scoped to the organization; no dedicated publishing account is needed, since these checks bind every write to the
  account named by `--expected-user`.

### Performance and Latency

- **Peak device memory:** Pretrained factories use `eqx.filter_eval_shape` and stream one tensor at a time to target
  `dtype` and `device`/`sharding`, capping peak accelerator memory at 1× the target-dtype model size plus at most one
  shard of pending stored-dtype transfers (halving peak VRAM compared to eager init + full-dict load, and halving again
  when casting fp32 weights to bf16 on load).
- **Disk and host memory footprint:** Eliminating `.tar.lz4` removes extraction directories (one copy in the Hugging
  Face cache instead of two, besides the `hf-xet` chunk cache) and removes `/tmp` `SpooledTemporaryFile` copies.
  Sharding at 4 GiB max bounds host staging memory to at most one shard even when `verify="strict"` is forced on a 28 GB
  checkpoint.
- **Import and download latency:** `huggingface_hub` (and its transitive `typer`, `httpx`, `fsspec`, `pyyaml`, `hf-xet`
  deps) is imported strictly lazily so `import meristax` incurs no Hub import overhead. Cold downloads use `hf-xet`
  chunked transfers through `huggingface_hub>=1.8.0` where `hf-xet` is installed (x86-64 and ARM64; elsewhere
  `huggingface_hub` falls back to plain HTTP downloads). `huggingface_hub` is a pure-Python wheel, and `hf-xet` ships
  `abi3` wheels covering Python 3.12–3.14.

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
  `huggingface-hub>=1.8.0` and `httpx>=0.28.1`. Add `safetensors>=0.8.0` (reference reader/writer for tests) and
  `lz4>=4.4.3` (Equimo archives read by the migration script) to the `dev` dependency group only. Verify `uv_build`
  packages `src/meristax/_hub_manifest.json` inside the wheel and add `models/huggingface/repositories.toml` to
  `[tool.uv.build-backend].source-include`. Set `[tool.pytest.ini_options].pythonpath = ["."]` so tests import the
  maintainer helpers as `models.*`. Relock with `.devenv/profile/bin/uv lock`.

#### 2. `.gitlab-ci.yml` (Modify)

- **Type / Scope:** CI configuration.
- **Proposed Changes:** In `test:minimum-dependencies`, install `safetensors>=0.8.0` beside the test tools and extend
  the version assertion to check `huggingface-hub == 1.8.0` alongside `jax`, `jaxlib`, and `equinox`.

#### 3. `src/meristax/core/paths.py` (Create) and `src/meristax/finetune/paths.py` (Modify)

- **Type / Scope:** Core PyTree path codec, checkpoint tensor naming, and computed-table identity helper.
- **Proposed Changes:** Move `path_to_str`, `str_to_path`, and `is_path_prefix` from `src/meristax/finetune/paths.py`
  into `src/meristax/core/paths.py` so root serialization does not import `meristax.finetune`. Add `tensor_name`,
  `named_arrays`, `state_index_paths`, `state_arrays`, `bind_state`, and `is_state_index`, which name model and state
  arrays for checkpoints and bundles. Add `computed_value_settings(model)` (checking
  `_has_computed_tables: ClassVar[bool] = True` on modules that compute static tables such as RoPE frequencies and Swin
  coordinate grids) to replace the legacy helper from `_legacy_layouts.py`. Re-export `path_to_str`, `str_to_path`, and
  `is_path_prefix` from `src/meristax/finetune/paths.py`.

#### 4. `src/meristax/_checkpoint_limits.py` (Modify) and `src/meristax/_safetensors.py` (Create)

- **Type / Scope:** Checkpoint resource-limit validation and Meristax's own `safetensors` reader and writer.
- **Proposed Changes:**
  - In `_checkpoint_limits.py`, remove the tar/NPY stream helpers (`SeekableReader`, `LimitedReader`, `array_template`,
    `scan_array_stream`) and archive-only limit fields (`max_archive_bytes`, `max_member_bytes`, `max_member_count`,
    `max_expanded_bytes`, `max_tensor_header_bytes`). `CheckpointLimits` holds `max_file_bytes`, `max_shard_count`,
    `max_metadata_bytes`, `max_tensor_count`, `max_tensor_rank`, `max_tensor_dimension`, `max_tensor_bytes`, and
    `max_total_array_bytes`; `limit_error(label, field, actual, limit)` builds the `ValueError` naming the
    `CheckpointLimits` field to raise, and `resolve_limits` applies defaults.
  - Create `_safetensors.py` with `DEFAULT_MAX_SHARD_BYTES` (4 GiB), the dtype table `SAFETENSORS_DTYPES`,
    `read_safetensors_header(path, limits, *, label)` (reads the 8-byte header size and JSON header, rejects duplicate
    keys, validates dtypes, shapes, exact tiling of the data section, and every limit without reading payloads),
    `read_tensors(path, header, put, *, label, names=None, expected_digest="")` (one handle, `readinto` into
    64-byte-aligned buffers, optional whole-file hashing), `write_safetensors` (deterministic, aligned, optional digest
    fed while writing), `plan_shards`, `tensor_bytes`, `require_within_limits`, and `require_storable_dtype`. The
    `safetensors` package is never imported at runtime.

#### 5. `src/meristax/_io.py` (Modify)

- **Type / Scope:** Low-level atomic file, bounded read, JSON document, and checksum utilities.
- **Proposed Changes:** Delete `HashingReader`, `sha256_stream`, `read_limited`, `copy_limited`, and `file_lock`. Retain
  `sha256_file`, `validate_sha256`, `require_sha256`, `sha256_record_path`, `read_sha256_record`, `write_sha256_record`,
  `verify_cached_file`, `atomic_file`, and `atomic_directory`. Add `read_verified` (whole-file read through one handle,
  checked against a SHA-256 or git blob ID), `readinto_exact`, `require_exhausted`, `require_digest`, `new_digest`,
  `canonical_json`, `unique_json_object`, `parse_json_object`, `parse_document`, `require_fields`, `preview`, and
  `require_replaceable` (a save refuses a directory holding foreign files). Adapt `response_sha256` and `copy_response`
  to accept lazy `httpx` streaming responses instead of `requests.Response`.

#### 6. `src/meristax/_hub_manifest.json` (Create) and `src/meristax/_hub.py` (Create)

- **Type / Scope:** Pinned Hub manifest and lazy Hugging Face Hub transport layer.
- **Proposed Changes:**
  - Create `src/meristax/_hub_manifest.json` with `schema_version: 1`, `models` (populated during migration for all 136
    variants across 129 repos), and `tokenizers` (`sentencepiece_tips`). The migration fills it as it publishes: when
    this design was last revised, it pinned 10 of the 136 variants (the 2 AST variants, 7 ConvNeXt variants, and
    `t0_alpha`) and no tokenizer, and the fixture's `REVISION` was still `None`. Until the migration finishes,
    `pretrained=True`, `SentencePieceTokenizer("sentencepiece_tips")`, and the SAM 3.1 video fixture work only for
    pinned entries; the others raise that they are not published in this release (the fixture raises
    `FixtureUnavailable`).
  - Create `src/meristax/_hub.py` implementing:
    - lazy `huggingface_hub` import inside download/push calls only (zero import-time cost);
    - `load_manifest()`, `resolve_source(source, *, subfolder, revision)` (local path -> manifest variant key ->
      manifest `(repo_id, subfolder)` when `revision is None` -> third-party Hub repo),
      `pinned_source(variant, revision)` for factories, and `local_source`;
    - `resolve_verify_mode(verify)` implementing `verify` arg > `MERISTAX_VERIFY` env var > `"auto"`, and
      `hashes_on_load(mode, total_weight_bytes)` (`"strict"` when `total_weight_bytes <= 1 GiB`, else `"fast"`);
    - `fetch_checkpoint(source, limits) -> FetchedCheckpoint` and `download_single_file(name)` using `hf_hub_download`
      at 40-char commit SHAs, verifying cold downloads against the pinned SHA-256 or the LFS SHA-256 the Hub states
      (`model_info(files_metadata=True)`), and recording `.sha256` sidecars by atomic replace;
    - checkpoint and bundle file patterns (`CHECKPOINT_PATTERNS`, `shard_name`, `tensor_file_names`), model card
      rendering (`render_card`, `render_model_card`, `require_root_card`), and
      `push_artifact_to_hub(repo_id, files, *, kind, digests=None, subfolder, private, token, commit_message)` using
      `HfApi.create_commit` with stale-file deletions.

#### 7. `src/meristax/_pretrained.py` (Delete) and `src/meristax/_legacy_layouts.py` (Delete)

- **Type / Scope:** Obsolete monorepo digest table and older-layout compatibility module (pre-2.8 Equimo computed tables
  and the always-zero TabPFN norm `bias` that pre-3.0 checkpoints store).
- **Proposed Changes:** Delete both files. All pinned digests move to `src/meristax/_hub_manifest.json`, and both kinds
  of older stored leaves (pre-2.8 computed tables and TabPFN's zero norm `bias`) are handled strictly inside the
  temporary migration script before deletion.

#### 8. `src/meristax/serialization.py` (Modify), `src/meristax/registry.py` (Modify), and `src/meristax/__init__.py` (Modify)

- **Type / Scope:** Core checkpoint serialization, loading, inspection, and Hub upload API.
- **Proposed Changes:**
  - Rewrite `src/meristax/serialization.py` on `safetensors` + `config.json` + companion `state.safetensors`:
    - `save_model(path, model, model_config, *, state=None, variant=None, provenance=None, input_spec=None, max_shard_bytes=DEFAULT_MAX_SHARD_BYTES)`:
      names array leaves with `meristax.core.paths.named_arrays` (non-array leaves are configuration and are not
      stored), rejects unstorable dtypes (`TypeError`), abstract leaves, and aliased arrays (`ValueError`), shards above
      `max_shard_bytes` with `model.safetensors.index.json`, writes `state.safetensors` with 1:1 relative `StateIndex`
      path bijection (Option A), embeds `__metadata__` headers, refuses a target directory holding non-checkpoint files,
      and commits via `atomic_directory`.
    - `@overload` `load_weights(model, source=None, *, path=None, ...)`: supports `state=None` and `state=eqx.nn.State`,
      `dtype`, `device`, `strict`, `ignore_mismatched_head` (using the `meristax.core.tags` `"head"` tag so only
      mismatched head leaves keep the template's values), `ignore_state`, `verify`, `expected_sha256`,
      `expected_model_config`, and `limits`, with no `key`. Validates every option before anything is fetched and
      matches model and state against the headers before any tensor is read; reads each file through
      `meristax._safetensors.read_tensors` (hashing it when `"strict"` or a trusted digest applies) and places tensors
      with floating-only `dtype` casts, plus cross-process `eqx.nn.State` reconstruction bound to the target template's
      live `StateIndex.marker` keys.
    - `from_pretrained(...)` and `from_pretrained_with_state(...)`: read `config.json`, resolve registered class via
      `meristax.registry.get_model_cls`, trace with `eqx.filter_eval_shape` (or `make_with_state`), and load into the
      template, initializing leaves the checkpoint does not provide from `key`. `_load_built` serves the pretrained
      factories.
    - `inspect_checkpoint(...)`: validates `config.json`, the weight index, `safetensors` headers, `state.safetensors`
      presence/headers, and optional `model`/`state` tensors without loading weight payloads, returning `CheckpointInfo`
      (`path`, `architecture`, `modality`, `variant`, `model_config`, `input_spec`, `provenance`, `has_state`,
      `model_signature`, `meristax_version`, `weight_files`, `total_weight_bytes`).
    - `push_to_hub(...)`: stages via `save_model` into a temporary directory, renders the model card with
      `meristax._hub.render_model_card` for root uploads, and calls `meristax._hub.push_artifact_to_hub`.
    - Remove the archive API: `download`, `DEFAULT_REPOSITORY_URL`,
      `save_model(torch_hub_cfg=..., timm_cfg=..., compression=...)`, `load_weights(identifier=..., repository=...)`,
      and `inspect_checkpoint(allow_legacy=..., expected_weights_sha256=...)`, with the `.tar.lz4`,
      `equimo.model.checkpoint`, and v2-alpha readers; loading a file path raises `FileNotFoundError` saying earlier
      archives are no longer read.
  - Add `registered_key(cls)` to `src/meristax/registry.py`, which `save_model` records as `architecture`/`modality`.
  - Update `src/meristax/__init__.py` to export `from_pretrained` and `from_pretrained_with_state` lazily through a
    module `__getattr__`, so `import meristax` imports neither JAX nor `huggingface_hub`.

#### 9. `src/meristax/core/factory.py` (Modify)

- **Type / Scope:** Shared variant factory builder.
- **Proposed Changes:** Update `build_model_variant` so `pretrained=True` traces the model template via
  `eqx.filter_eval_shape` of `model_cls(**cfg, key=key)` instead of allocating random arrays on device, loads it through
  `meristax.serialization._load_built` (pinned files only), forwards `dtype`, `device`, `ignore_mismatched_head`,
  `verify`, `revision`, and `limits`, and uses `key` only for computing mismatched head leaves when
  `ignore_mismatched_head=True`. Remove the `pretrained_variants` parameter: `pretrained=True` is accepted exactly for
  registry variants whose `pretrained_identifiers`-mapped identifier is in `meristax._hub.load_manifest()["models"]`,
  instead of `meristax._pretrained.PRETRAINED_ARCHIVE_SHA256`. Loading options without `pretrained=True` raise
  `ValueError`. Add `DEFAULT_SEED` (42), the seed of the default `key`.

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
  `_DecoderCheckpoint(head, mask_state)`, pass `state=state` directly to `save_model` and `load_weights`, record the PMT
  configuration as the checkpoint's `model_config` in `config.json` instead of `metadata.json` (checked through
  `expected_model_config`; a full checkpoint's `base_digest` is checked against the loaded encoder arrays), and remove
  `_matching_base_digest` with its legacy fallback.

#### 12. Modality Factory Modules (Modify)

- **Files:** `src/meristax/vision/models/convnext.py`, `src/meristax/vision/models/vit.py`,
  `src/meristax/audio/models/ast.py`, `src/meristax/tabular/models/tabpfn.py`, `src/meristax/timeseries/models/t0.py`.
- **Type / Scope:** Public model variant constructors.
- **Proposed Changes:** Delete the hard-coded pretrained-variant sets (`_CONVNEXT_PRETRAINED_VARIANTS` from
  `PRETRAINED_ARCHIVE_SHA256`, `_AST_PRETRAINED_VARIANTS`) and the `pretrained_variants=` arguments of the ConvNeXt,
  AST, and T0 factories, so availability comes from the manifest; build the ViT, AST, TabPFN, and T0 catalog entries
  with `PretrainedWeights.from_manifest(...)`; map only `t0` to `t0_alpha` in `_T0_PRETRAINED_IDENTIFIERS`; and label
  TabPFN errors (`pretrained_label="TabPFN"`). The factories forward `dtype`, `device`, `verify`, `revision`, `limits`,
  and `ignore_mismatched_head` through their `**overrides` to `build_model_variant` (the SAM 3.1 and language factories,
  unchanged, do the same).

#### 13. `src/meristax/language/tokenizers.py` (Modify) and `src/meristax/catalog.py` (Modify)

- **Type / Scope:** SentencePiece tokenizer downloader and model variant catalog.
- **Proposed Changes:**
  - Update `SentencePieceTokenizer` to resolve `"sentencepiece_tips"` via `meristax._hub.download_single_file` from
    `_hub_manifest.json` (bundled in `RhizomeResearch/tips-vitb14-hr` under `text/sentencepiece.model`), replace
    `requests.get` with lazy `httpx.stream` for explicit `url=` downloads, and remove the `repository=` parameter and
    `DEFAULT_TOKENIZER_REPOSITORY`. Exactly one of `identifier`, `url`, and `path` is accepted, and `expected_sha256`
    applies to `url=` and `path=` only.
  - Update `src/meristax/catalog.py` so `PretrainedWeights` holds `identifier`, `repo_id`, `subfolder`, and `license`
    from `_hub_manifest.json` (built with `PretrainedWeights.from_manifest(identifier)`), with `available` a property
    that is true exactly when the manifest publishes the identifier.

#### 14. `src/meristax/finetune/serialization.py`, `src/meristax/finetune/__init__.py`, `src/meristax/finetune/peft/_compat.py`, `src/meristax/finetune/peft/lora.py`, `src/meristax/finetune/peft/adapters.py`, `src/meristax/finetune/peft/_common.py`, and `src/meristax/core/tags.py` (Modify)

- **Type / Scope:** Fine-tuning delta bundles, calibration artifacts, and PEFT compatibility hashes.
- **Proposed Changes:**
  - Migrate `FineTuneBundle` save/load/inspect to uncompressed directories containing `adapter_config.json` (recording
    the SHA-256 of every tensor file), `adapter_model.safetensors`, and optional `state.safetensors` (for stateful
    adapted models such as BatchNorm PMT, via `save_delta(model_state=...)` and `load_delta(..., state=...)`), sharded
    above `max_shard_bytes`, removing `lz4`, `tarfile`, `arrays.eqx`, and `is_legacy_stored_leaf` checks. Add
    `push_bundle_to_hub(repo_id, path_or_bundle, *, base_model: str | None = None, ...)`, exported from
    `meristax.finetune`, whose card writes the `base_model` repository id and `library_name: meristax` YAML front
    matter. Stored delta entries are read through checked views (`_Entry`), so an entry without a field raises
    `FineTuneBundleError` naming its place instead of falling back to a default.
  - Migrate `CalibrationArtifact` save/load to `calibration.json` + `calibration.safetensors`.
  - Remove the `legacy_layout` parameter and the `_head_value_modules` older-layout branch from
    `src/meristax/finetune/peft/_compat.py` and import `computed_value_settings` from `meristax.core.paths`. Drop the
    older-layout fallbacks of its callers: the `_checkpoint_hash(base_model, legacy_layout=True)` retry in
    `_check_base_checkpoint` (`src/meristax/finetune/serialization.py`) and the `legacy_layout` loop of
    `_architecture_hash` in `src/meristax/finetune/peft/lora.py`, where `check_architecture_hash` replaces
    `matches_architecture_hash` (used by `peft/adapters.py`). Add `metadata_strings` to `peft/_common.py`, and document
    in `core/tags.py` that taggers also receive a module path with `leaf=None` when hashes ask whether a module that
    computes tables belongs to the head.

#### 15. `models/hub_publish.py` (Create — Permanent) and `models/huggingface/repositories.toml` (Create)

- **Type / Scope:** Maintainer Hugging Face publishing and collection-sync CLI, and the data it publishes from.
- **Proposed Changes:**
  - `repositories.toml` lists `[collections]`, `[families.<id>]` (card text, citation, license id or `other` +
    `license_name`, `license_file` snapshot in `LICENSES/pretrained/`, `license_url`, notice, `pipeline_tag`, tags,
    collection), `[repositories.<name>]` (`family`, `base_model`, a root `variant` or subfolder `components`, optional
    `pipeline_tag`), `[tokenizers.<name>]` (`repository`, `file`), and `[datasets.<name>]` (`family`, `description`).
  - Implement an idempotent publisher that:
    - reads its token only from the variable `--token-env` names (default `MERISTAX_PUBLISH_HF_TOKEN`), never a saved
      login or `HF_TOKEN`, and requires `--expected-user` (unless `--dry-run`), with `--org` defaulting to
      `RhizomeResearch`;
    - runs `HfApi(token=token).whoami()` preflight verification (`check_token`: account equals `--expected-user`, not
      read-only, `write`/`admin` role in the org unless it is the account's own namespace, fine-grained `repo.write`
      and, with `--collections`, `collection.write` scoped to the org) before creating repos or committing;
    - renders per-repo `README.md` (with `library_name: meristax`, `base_model`, SPDX or `other` + `license_name` /
      `license_link`, `pipeline_tag`, `tags`, usage snippet, and validation summary) from
      `models/huggingface/README.md`, copies the family `LICENSE` from `LICENSES/pretrained/`, and renders `NOTICE` from
      `models/huggingface/NOTICE`;
    - compares staged file SHA-256s against `src/meristax/_hub_manifest.json` to skip repos it already pins (`--force`
      overrides);
    - uploads via `HfApi.create_commit`, deleting stale files (HTTP API only, avoiding `~/.gitconfig` author leakage;
      `hf-xet` needs a writable `HF_XET_CACHE`), with exponential backoff on HTTP `429`;
    - writes updated 40-char commit SHAs and file SHA-256s atomically back into `src/meristax/_hub_manifest.json` after
      each commit, its only writer;
    - with `--collections`, creates missing Collections on the org and then adds the selected repositories that are
      staged or already published (pinning them on the org page stays manual, since the Hub API cannot pin collections);
      without `--staging`, it only syncs Collections.

#### 16. `models/migrate_equimo_to_meristax.py` (Create -> Execute -> Delete)

- **Type / Scope:** Temporary one-shot migration script (must be deleted before concluding migration).
- **Proposed Changes:**
  - **Create:** Build a self-contained script (holding a minimal local Equimo `.tar.lz4` reader and its own table of
    older stored leaves, `OLDER_STORED_LEAVES`, namely the pre-2.8 computed tables and the always-zero `TabularRMSNorm`
    `bias` stored after `weight`, so zero legacy code enters `src/meristax/`) with `run` and `verify` subcommands.
    `run --staging <dir> --expected-user <hf-user> [--only ...] [--convert-only] [--keep-staged]` checks the token in
    `MERISTAX_PUBLISH_HF_TOKEN` first (unless `--convert-only`, which needs no `--expected-user`), then, one repository
    at a time:
    1. Downloads its archives (and `models/tokenizers/sentencepiece_tips.model` for TIPS text components, and
       `sam31_video_reference.tar.lz4` for the fixture dataset) anonymously (`token=False`) from
       `poiretclement/equimo@8add307d131813078a1707eaa0923b32eac7ba27`, checking every Equimo SHA-256 digest, and
       deletes each archive once read.
    1. Deserializes each archive into its clean `meristax` model (stripping and validating older stored leaves: pre-2.8
       computed tables must match recomputed CPU values within four machine epsilons, integer tables exactly, and every
       TabPFN `norm` / `norm_q` / `norm_kv` / `norm_mlp` `bias` must be exactly zero), builds the model and its
       `config.json` `model_config` from the current factory configuration rather than the archive's recorded
       `model_config` (the TabPFN archives record `norm_layer="rmsnorm"` and `eps=1e-5`; the TIPS text encoders, which
       have no factory, keep the recorded one), and saves it with `models/_conversion.save_converted` (recording
       `equimo_repo`, `equimo_revision`, `equimo_archive_sha256`, and `equimo_version` under `provenance`) into
       `<staging>/staged/<variant>/`, which it moves into place only once the reloaded model has bit-identical leaves
       and exactly equal outputs on a fixed input.
    1. Converts `sam31_video_reference.tar.lz4` to `sam31/sam31_video_reference.safetensors`, checked against the
       SHA-256 pinned in `tests/cases/sam31_video_fixture.py`, for `RhizomeResearch/meristax-test-fixtures`
       (`repo_type="dataset"`).
    1. Publishes the repository through `hub_publish.plan_uploads` / `publish_uploads` with Collections, which pins it
       in `src/meristax/_hub_manifest.json`, then deletes its staged checkpoints; repositories already pinned are
       skipped, so a rerun resumes. The dataset's commit is pinned by hand as `REVISION` in
       `tests/cases/sam31_video_fixture.py`.
  - **Verify:** `verify --staging <dir>` downloads each published repository into an empty cache, loads every checkpoint
    with `from_pretrained(variant, verify="strict")`, requires its pretrained factory to compute exactly the same
    outputs, downloads the tokenizer and fixture, and then runs `models/prefetch_reference_checkpoints.py` and
    `pytest -m reference_parity` on `tests/test_reference_parity.py`, `tests/vision/test_sam3_reference.py`, and
    `tests/audio/test_preprocessing_parity.py` with `MERISTAX_REQUIRE_REFERENCE_CACHE=1`. It refuses to start until
    every selected repository is published (and, when the fixture dataset is selected, its `REVISION` is pinned), uses a
    fresh cache per repository, deleted once checked, and with `--only` checks only the named repositories and skips the
    parity tests.
  - **Delete (Mandatory Final Migration Step):** Once the end-to-end verification pass succeeds and
    `src/meristax/_hub_manifest.json` + `tests/cases/sam31_video_fixture.py` pins are committed, **delete
    `models/migrate_equimo_to_meristax.py` and `artifact-staging/meristax-migration/`**, remove `lz4` (which only the
    script imports) from the `dev` dependency group in `pyproject.toml` and relock `uv.lock` with
    `.devenv/profile/bin/uv lock`, and verify no temporary migration files or `lz4` imports remain in the repository.
  - *(Optional post-migration manual step under old `poiretclement` login: push one README-only deprecation banner
    commit on `poiretclement/equimo` `main`, leaving commit `8add307d...` intact.)*

#### 17. Existing Maintainer Conversion & Qualification Scripts and Benchmarks (Modify), and `models/_conversion.py` (Create)

- **Files:** `models/_conversion.py` (Create), `models/ast.py`, `models/convnext.py`, `models/dinov2.py`,
  `models/dinov3.py`, `models/eupe.py`, `models/lingbot.py`, `models/sam31.py`, `models/siglip2.py`, `models/t0.py`,
  `models/tabpfn3.py`, `models/tips.py`, `models/tips_text.py`, `models/torch_models.py`,
  `models/prefetch_reference_checkpoints.py`, `models/validate_references.py`, `models/qualify_lingbot.py`,
  `models/qualify_lingbot_onnx.py`, `models/qualify_vit_probes.py`, `models/huggingface/README.md`,
  `models/huggingface/NOTICE`, `benchmarks/sam3_image.py`, `benchmarks/sam3_video.py`.
- **Type / Scope:** Maintainer conversion, prefetch, qualification, Hub card templates, and benchmarks.
- **Proposed Changes:** Add `models/_conversion.py`, the helpers the converters share (`variant_config`,
  `fill_template`, `save_converted`, `Tolerance`, `checkpoint_digests`, argument helpers), writing to
  `artifact-staging/converted` by default. Update all converter and qualification scripts to write/read uncompressed
  `safetensors` checkpoint directories with `provenance=` through `save_converted` (removing `compression=True` and
  `.tar.lz4` suffix assumptions). Update `models/prefetch_reference_checkpoints.py` to prefetch through
  `meristax._hub.fetch_checkpoint(_hub.pinned_source(variant), ...)` and the fixture from
  `RhizomeResearch/meristax-test-fixtures`. Convert `models/huggingface/README.md` and `models/huggingface/NOTICE` to
  organization-level templates consumed by `models/hub_publish.py` (and its card tests in `tests/test_hub_manifest.py`).
  Make the SAM 3.1 benchmarks load the published checkpoints instead of `--archive-dir` archives.

#### 18. Tests (Create / Modify / Delete)

- **`tests/test_stateful_serialization.py` (Create):** Test Option A stateful save/load/inspect (`eqx.nn.BatchNorm`,
  `ReferenceBatchNorm`, nested PyTree state tuples, cross-process / remapped `StateIndex.marker` reload, `PMT.head`
  substate -> standalone `PlainMaskDecoder` reload, shared/orphan `StateIndex` rejection, `from_pretrained_with_state`,
  `ignore_state=True`, and floating-only `dtype` cast preserving `int32`/`bool` state counters).
- **`tests/test_hub_manifest.py` (Create):** Validate `_hub_manifest.json` schema (exact entry keys), 40-char commit
  SHAs, 64-hex SHA-256s, that every manifest entry is the variant or tokenizer `repositories.toml` places in that
  repository, and that `repositories.toml` publishes the 136 variants once across 129 repos; test
  `models/hub_publish.py` `whoami()` preflight rejection, token-variable-only credentials, dry-run card rendering,
  publishing that pins commits, deletes stale files and skips reruns, Collections, and rate-limit back-off.
- **Test support and conversion helper tests (Create):** `tests/support/hub.py` (an in-memory Hugging Face Hub stand-in,
  so Hub tests need no network), `tests/support/publisher.py` (the publisher catalog),
  `tests/support/reference_cache.py` (skips, or with `MERISTAX_REQUIRE_REFERENCE_CACHE=1` fails, reference tests whose
  pinned files are not cached), and `tests/conversion/test_conversion_helpers.py` (tests of `models/_conversion.py`).
- **`tests/cases/sam31_video_fixture.py` (Modify):** Load `sam31/sam31_video_reference.safetensors` from
  `RhizomeResearch/meristax-test-fixtures` (`repo_type="dataset"`) pinned by SHA-256 and by the dataset commit
  (`REVISION`, set once the fixture is published; the fixture is unavailable until then); remove `lz4`.
- **`tests/test_serialization.py` (Modify):** Replace `.tar.lz4` / `requests` tests with `safetensors` sharding,
  `CheckpointLimits` header scanning, `from_pretrained` / `push_to_hub` (through the in-memory Hub of
  `tests/support/hub.py`), zero-alloc `filter_eval_shape` + `dtype`/`device` placement, `ignore_mismatched_head`,
  `strict=False`, and lazy import assertion (`"huggingface_hub" not in sys.modules` after `import meristax`); remove the
  v2-alpha and `_ScaleOnly` / `_StoredShift` older-layout tests and the `legacy_leaves_with_path` import.
- **`tests/test_checkpoint_expectations.py` (Modify):** Test `verify="strict"` single-fd hash-as-read TOCTOU defense,
  `verify="fast"` trusting the size/mtime record, re-hashing a file whose stat changed and re-fetching it when its bytes
  no longer match, `verify="auto"` 1 GiB threshold switching, `MERISTAX_VERIFY` override, and `safetensors` header limit
  rejections; remove `.tar.lz4` / v2-alpha / pre-2.8 legacy tests.
- **`tests/test_checkpoint_signature_stability.py` (Modify):** Update expected signature assertions for `safetensors`
  keypath signatures and regenerate `tests/data/model_structure_signatures.json` (and
  `tests/data/reference_provenance.json`). Delete `PRE_2_8_SIGNATURES` and `test_pre_2_8_signature_is_still_accepted`,
  since `serialization._layout_for_signature` and its older-layout matching are removed.
- **Additional existing test updates (Modify):** `tests/test_pretrained_coverage.py`,
  `tests/test_pretrained_licenses.py`, `tests/core/test_factory.py`, `tests/core/test_attention.py`,
  `tests/test_catalog.py`, `tests/test_model_variant_inventory.py`, `tests/cases/pretrained_cases.py`,
  `tests/language/test_tokenizers.py`, `tests/audio/test_ast.py`, `tests/audio/test_preprocessing_parity.py`,
  `tests/vision/test_pmt.py`, `tests/vision/test_query_training.py`, `tests/vision/test_eomt.py`,
  `tests/vision/test_posemb.py`, `tests/conversion/test_cli.py`, `tests/test_reference_parity.py`,
  `tests/vision/test_sam3_reference.py`, `tests/test_distribution.py`, `tests/test_package_metadata.py`,
  `tests/finetune/test_serialization_bundle.py`, `tests/finetune/test_serialization_deltas.py`,
  `tests/finetune/test_serialization_codecs.py`, `tests/finetune/test_calibration.py`,
  `tests/finetune/test_adapters.py`, `tests/finetune/test_peft_methods.py`, `tests/finetune/test_pissa.py`,
  `tests/finetune/test_prefix.py`, `tests/finetune/test_prompts.py`, `tests/finetune/test_rank_masked_lora.py`,
  `tests/conversion/test_optional.py`, `tests/finetune/test_dense_probe.py`, `tests/timeseries/test_t0.py`,
  `tests/vision/test_models.py`, and `tests/vision/test_pmt_reference.py`.
- **`tests/tabular/test_tabpfn.py` (Modify):** Remove the older-layout TabPFN norm-bias tests (zero-bias drop,
  older-layout hashes, trained-bias rejection in `load_weights` and `load_delta`); reference parity covers the migrated
  TabPFN weights.
- **`tests/support/checkpoints.py` (Delete):** Its v2-alpha `drop_versioned_metadata` helper has no remaining users.
- **`tests/ci_shards.py` (No change):** Shards are test directories and file patterns, so
  `tests/test_stateful_serialization.py` and `tests/test_hub_manifest.py` join the `other` shard without edits; run
  `tests/ci_shards.py validate` to confirm every test file belongs to exactly one shard.

#### 19. Documentation and Per-Directory `EGM.md` Blueprints (Modify)

- **User & maintainer docs:** `README.md`, `CHANGELOG.md`, `docs/index.md`, `docs/getting-started.md`,
  `docs/pretrained.md`, `docs/checkpoints.md` (replacing its "Legacy Archives" section with "Earlier Archive Formats"),
  `docs/migration-v2.md`, `docs/migration-v3.md`, `docs/stability.md`, `docs/model_catalog.md`, `docs/performance.md`,
  `docs/vision.md`, `docs/language.md`, `docs/segmentation.md`, `docs/tabular.md`, `docs/testing.md`, `docs/sam3.md`,
  `docs/finetuning/serialization.md`, `docs/finetuning/pmt.md`, `docs/finetuning/dense_probe.md`,
  `docs/finetuning/eomt.md`, `docs/finetuning/lora.md`, `docs/finetuning/tutorial.md`,
  `docs/finetuning/calibration_collectors.md`, `docs/finetuning/with_auxinax.md`,
  `docs/finetuning/generate_api_reference.py` (regenerate `docs/finetuning/api/index.md`,
  `docs/finetuning/api/selectors-tags.md`, and `docs/finetuning/api/serialization.md`), `tests/data/README.md`,
  `LICENSES/pretrained/README.md`, and `AGENTS.md`.
- **EGM contracts (sync after checks pass):** `src/meristax/EGM.md`, `src/meristax/core/EGM.md`,
  `src/meristax/conversion/EGM.md`, `src/meristax/vision/EGM.md`, `src/meristax/vision/layers/EGM.md`,
  `src/meristax/vision/models/EGM.md`, `src/meristax/vision/models/sam3/EGM.md`, `src/meristax/language/EGM.md`,
  `src/meristax/audio/models/EGM.md`, `src/meristax/tabular/layers/EGM.md`, `src/meristax/tabular/models/EGM.md`,
  `src/meristax/timeseries/models/EGM.md`, `src/meristax/finetune/EGM.md`, and `src/meristax/finetune/peft/EGM.md`.

### Verification Plan

- **Static Analysis, Formatting, and Docs Sync:**
  - `devenv shell -- uv run ruff check src tests examples models`
  - `devenv shell -- uv run ruff format --check src tests examples models`
  - `devenv shell -- uv run mdformat --check --wrap 120 ./*.md LICENSES docs examples models src tests`
  - `devenv shell -- uv run ty check src`
  - `devenv shell -- uv run python tests/ci_shards.py validate`
  - `devenv shell -- uv run python docs/finetuning/generate_api_reference.py --check`
- **Focused Unit & Contract Tests:**
  - `devenv shell -- uv run pytest tests/test_serialization.py tests/test_checkpoint_expectations.py tests/test_checkpoint_signature_stability.py tests/test_stateful_serialization.py tests/test_hub_manifest.py tests/test_pretrained_coverage.py tests/test_pretrained_licenses.py tests/language/test_tokenizers.py tests/vision/test_pmt.py tests/tabular/test_tabpfn.py tests/finetune/test_serialization_bundle.py tests/finetune/test_calibration.py tests/conversion/test_conversion_helpers.py -q`
- **Full Offline Suite & Minimum-Dependency Matrix:**
  - `devenv shell -- uv run pytest -q` (Python 3.12, 3.13, 3.14)
  - `uv pip install --resolution lowest-direct -e .` check (CI `test:minimum-dependencies`) asserting `jax==0.11.1`,
    `jaxlib==0.11.1`, `equinox==0.13.3`, and `huggingface-hub==1.8.0`, with `safetensors>=0.8.0` installed beside the
    test tools.
- **Performance & Lazy-Import Checks:**
  - Assert `"huggingface_hub" not in sys.modules` after importing `meristax`, `meristax.serialization`, and
    `meristax.vision.models` (`tests/test_serialization.py`), and after loading the packaged manifest from the built
    wheel (`tests/test_distribution.py`).
  - Measure peak device memory during `dinov3_vit7b16_pretrain_lvd1689m(pretrained=True, dtype=jnp.bfloat16)` to confirm
    ~1× bf16 VRAM (~14 GB, plus at most one shard of pending float32 transfers while a shard is placed) and zero `/tmp`
    staging writes.
- **Post-Migration End-to-End Parity & Cleanup Verification:**
  - Run `models/migrate_equimo_to_meristax.py verify --staging artifact-staging/meristax-migration`, which fetches every
    published checkpoint, tokenizer, and the fixture from `RhizomeResearch/*` into an empty cache and loads each, then,
    with `HF_HUB_CACHE` set to a fresh empty directory, runs `models/prefetch_reference_checkpoints.py` and
    `MERISTAX_REQUIRE_REFERENCE_CACHE=1 pytest -m reference_parity tests/test_reference_parity.py tests/vision/test_sam3_reference.py tests/audio/test_preprocessing_parity.py`.
  - Confirm `models/migrate_equimo_to_meristax.py` and `artifact-staging/meristax-migration/` are deleted and absent
    from VCS status, that `lz4` is gone from `pyproject.toml` and `uv.lock`, and confirm
    `rg -n "import lz4|legacy_layout|_legacy_stored|_layout_for_signature|PRE_2_8" src/ tests/` returns zero hits. The
    remaining `.tar.lz4` mentions in `src/` and `tests/` are the errors that reject earlier checkpoint and bundle
    archives, the `EGM.md` contracts that describe them, and a test of the checkpoint error, and `poiretclement/equimo`
    appears in `tests/test_hub_manifest.py` only as recorded provenance and the card text rendered from it.

______________________________________________________________________

*Drafted with EGM*
