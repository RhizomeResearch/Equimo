# Pretrained Weights, Checkpoint Format, and Hugging Face Hub Organization for Meristax

- **Author:** clementpoiret
- **Status:** Accepted
- **Date:** 2026-12-08

______________________________________________________________________

## Overview

This design defines the checkpoint format, the Hugging Face Hub organization, and the download and loading runtime of
`meristax`, and records the one-time migration of its pretrained weights from `poiretclement/equimo`. It covers four
connected surfaces:

- **Checkpoint format:** An uncompressed directory layout (`config.json` plus named `model.safetensors`, sharded past
  `max_shard_bytes`, 4 GiB by default) used uniformly across pretrained Hub repositories, local `save_model`
  checkpoints, stateful Equinox models (`eqx.nn.State`), PMT checkpoints, and `meristax.finetune` delta and calibration
  artifacts.
- **Hugging Face Hub organization:** The `RhizomeResearch` organization (`https://huggingface.co/RhizomeResearch`)
  hosting ungated per-variant repositories (with component subfolders for multi-component systems such as SAM 3.1 and
  TIPS), curated through Hub Collections, linked to upstream repositories with `base_model`, and registered under
  `library_name: meristax`, plus one dataset repository for test fixtures (`RhizomeResearch/meristax-test-fixtures`).
- **Loading and verification runtime:** Zero-allocation template tracing (`eqx.filter_eval_shape`), Meristax's own
  bounded `safetensors` reader and writer, loading one tensor at a time through aligned host buffers straight to
  caller-selected `dtype` and `device`/`sharding`, lazy-imported `huggingface_hub` (`hf-xet`) transport, per-repository
  commit and SHA-256 manifest pinning, and configurable warm-cache verification.
- **Cross-account migration (completed):** A one-time migration read the 136 verified checkpoints, the tokenizer, and
  the SAM 3.1 video fixture from frozen `poiretclement/equimo`, re-exported them without older-layout stored leaves
  (pre-2.8 computed tables and TabPFN's always-zero norm biases), published them with an explicit organization-scoped
  token whose account and write access were checked before any write, and recorded source provenance in each
  `config.json`. Its temporary script was deleted once verification passed.

The per-directory `EGM.md` contracts describe the code that implements this design (see
[Implementation Contracts](#implementation-contracts)); this document keeps the decisions, formats, and guarantees.

## The Problem

The pretrained-weight distribution in `poiretclement/equimo` and its `.tar.lz4` + `weights.eqx` checkpoint format
created operational, legal, performance, and developer-experience failures as the library moved to `meristax`:

- **Single-repository license collision:** All 136 checkpoints across 12 families sat in one personal repository
  declared `license: other`, even though those families carry distinct terms (Apache 2.0, BSD 3-Clause, CC BY-NC 4.0,
  FAIR Noncommercial Research License v1, DINOv3 License, SAM License, and TABPFN-3 License v1.0). Hub license badges,
  per-model attribution, and per-model compliance could not be expressed accurately in one repository.
- **No Hub discoverability or community symmetry:** Models inside `models/default/<family>/` did not appear in Hugging
  Face model search, lacked per-model cards and download counts, did not show up on upstream model pages via
  `base_model`, and could not use `library_name` code snippets or the Safetensors tensor viewer. Users who fine-tuned a
  model could not push their checkpoint in the same root-level layout that official models use.
- **High I/O and memory amplification on load:**
  - Packing float32/bfloat16 weights into `.tar.lz4` achieved minimal compression while doubling on-disk cache size
    (cached `.tar.lz4` plus `.tar.lz4.extracted/weights.eqx`) and breaking Hub Xet chunk deduplication and `mmap`.
  - Every warm cached load hashed the full `.tar.lz4` archive, copied `weights.eqx` into a `SpooledTemporaryFile` in
    `/tmp` past 64 MiB while hashing it again, scanned NPY headers, and read the copy again into memory. Loading a 28 GB
    `dinov3_vit7b16` checkpoint performed roughly 70–85 GB of sequential I/O before tensors reached an accelerator.
  - Pretrained factories allocated and randomly initialized all parameters (`model_cls(**cfg, key=key)`) before
    deserializing weights, causing 2× peak device memory and wasted initialization compute.
- **Fragile positional weight streams:** `eqx.tree_serialise_leaves` writes unnamed arrays strictly by PyTree traversal
  order. Removing computed buffers (RoPE frequencies and Swin coordinate tables) and TabPFN's always-zero norm `bias`
  broke positional compatibility across checkpoints and required `_legacy_layouts.py` plus CPU recomputation and zero
  checks. Positional streams also prevented head-mismatch loading (for example, loading a pretrained ConvNeXt backbone
  with `num_classes=10`) and bound stateful `eqx.nn.State` entries to implicit order rather than stable module paths.
- **Coupled revisions and raw HTTP transport:** One global `DEFAULT_REPOSITORY_REVISION` coupled all 136 checkpoints and
  tokenizers, so updating one model bumped the revision for everything. Downloading via raw `requests.get` could not use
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

- **Backward compatibility with `equimo` `.tar.lz4` / v2-alpha / older-layout checkpoints at runtime:** `meristax` has
  no `_legacy_layouts.py` (which read pre-2.8 computed tables and the always-zero TabPFN norm bias) and no `.tar.lz4`
  archive readers. Legacy `equimo` checkpoints were read only by the one-time migration.
- **Distributed multi-host training checkpoints (Orbax / TensorStore):** Multi-host optimizer-state and async Zarr
  checkpointing remain outside scope; `safetensors` targets single-host/sharded model weight distribution and local
  fine-tuning artifacts.
- **Re-converting upstream PyTorch weights from scratch where verified Equimo archives already exist:** The migration
  re-exported directly from the pinned, parity-verified `poiretclement/equimo@8add307d...` archives rather than
  re-running all upstream PyTorch conversion scripts. (Maintainer scripts in `models/` write the new format for future
  conversions.)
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

### CUJ 5: Publishing a Converted Checkpoint

- **Given:** A maintainer has converted a checkpoint with a `models/` script into
  `artifact-staging/converted/<variant>/` (checked against upstream outputs, with the upstream repository and revision
  recorded in its `config.json`), and the maintainer's own Hugging Face account, a member of the `RhizomeResearch`
  organization with the write role, holds a fine-grained token scoped to `RhizomeResearch` (`repo.write` and
  `collection.write`) in `MERISTAX_PUBLISH_HF_TOKEN`.
- **When:** The maintainer runs
  `models/hub_publish.py --staging artifact-staging/converted --only <variant> --expected-user <hf-user> --collections`.
- **Then:** The publisher checks the token before any write, commits the checkpoint with its generated card, `LICENSE`,
  and `NOTICE` to its `RhizomeResearch/*` repository in one commit, pins that commit and the file SHA-256s in
  `src/meristax/_hub_manifest.json`, and adds the repository to its family's Collection. Once that manifest ships,
  `pretrained=True` and `from_pretrained(<variant>)` load the variant at the pinned commit. Every write used only the
  token in `MERISTAX_PUBLISH_HF_TOKEN` (never a saved login, `HF_TOKEN`, or `git`).

## Technical Plan (Architecture)

### Implementation Contracts

The per-directory `EGM.md` contracts describe the code that implements this design: signatures, error types, private
helper modules, and the checks each function makes. This document does not repeat them.

- [src/meristax/EGM.md](../../src/meristax/EGM.md): `meristax.serialization` (`save_model`, `load_weights`,
  `from_pretrained`, `from_pretrained_with_state`, `inspect_checkpoint`, `push_to_hub`), the checkpoint format
  invariants, the download trust rules of `meristax._hub`, the `meristax._safetensors` reader and writer,
  `meristax._io`, `CheckpointLimits`, and `_hub_manifest.json`.
- [src/meristax/core/EGM.md](../../src/meristax/core/EGM.md): pretrained factory loading (`build_model_variant`) and
  tensor names and state binding (`meristax.core.paths`).
- [src/meristax/finetune/EGM.md](../../src/meristax/finetune/EGM.md): fine-tuning bundles, calibration artifacts, and
  `push_bundle_to_hub`.
- [src/meristax/vision/EGM.md](../../src/meristax/vision/EGM.md): PMT checkpoints.
- [src/meristax/language/EGM.md](../../src/meristax/language/EGM.md): the manifest-pinned SentencePiece tokenizer.
- [src/meristax/conversion/EGM.md](../../src/meristax/conversion/EGM.md): the maintainer conversion helpers
  (`models/_conversion.py`) and the publisher (`models/hub_publish.py`).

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

Canonical JSON (sorted keys, no NaN), read under `CheckpointLimits.max_metadata_bytes` (default 16 MiB) and validated to
hold exactly these fields with their JSON types (a newer `format_version` asks the user to upgrade Meristax):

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

- `architecture` and `modality` store the registered modality-scoped model key, decoupling checkpoints from internal
  Python module refactorings. An unregistered class records `null`, and `from_pretrained` then refuses to rebuild it;
  `load_weights` requires the template's registered key to equal the recorded one.
- `model_config` holds the JSON-primitive constructor arguments Hub-first `from_pretrained` rebuilds the model from.
- `provenance` records where a published checkpoint comes from: the upstream repository and revision (or checkpoint file
  and SHA-256), the comparison with upstream outputs, and, for checkpoints the migration re-exported, the Equimo
  archive. The publisher renders it into the model card.
- Each weight `.safetensors` file also embeds `__metadata__` naming the format, the architecture, a model signature (the
  SHA-256 of the sorted tensor names and shapes, independent of dtype), the SHA-256 of its `config.json`, and for
  sharded files `shard_index`/`shard_count`, keeping standalone `.safetensors` files self-identifying; loading checks
  them all, so files saved with another `config.json` or shards renamed out of order are rejected.

#### Tensor Names and Stored Leaves

- Tensors are named by their PyTree path, so loading matches by name rather than position: a resized head or a missing
  leaf is reported by name, and partial loading becomes possible.
- Only array leaves are stored, each in its native dtype, whether a trainable parameter or a `buffer()` array. Computed
  `@property` tables (RoPE frequencies, coordinate grids) are not leaves and are never written; other non-array leaves
  are configuration the constructor rebuilds from `model_config`.
- A checkpoint holds only what `safetensors` stores: real numeric and boolean dtypes, including the `float8` formats.
  Complex dtypes, typed PRNG keys, one array held by two leaves, and abstract `eqx.filter_eval_shape` templates are
  refused on save.
- Writes are deterministic: the same model and metadata produce byte-identical files, which keeps digests and Hub
  deduplication stable across re-exports.

#### Stateful Model Serialization (`eqx.nn.State` — Option A)

Equinox's `make_with_state` sets `StateIndex.marker` to `f"{cls.__name__}{jtu.keystr(path)}"`, while
`jtu.tree_leaves_with_path(state)` hides those markers behind positional `FlattenedIndexKey` indices. To keep state
files portable across processes and across enclosing wrapper classes (such as saving a `PMT` decoder substate and
reloading it into a standalone `PlainMaskDecoder`), state arrays go to a companion `state.safetensors`, named by the
path of their `StateIndex` inside the model (extended by the path inside a nested value, such as `eqx.nn.BatchNorm`'s
running mean and variance), and `config.json` sets `"has_state": true`.

- **Saving** requires a one-to-one match between the model's `StateIndex` leaves and the state's entries: a `StateIndex`
  reached at two paths, one missing from the state, and state entries outside the model (pass `state.substate(model)`)
  are refused, as is `state=` for a model without `StateIndex` leaves or its absence for one with them.
- **Loading** matches the state template against the `state.safetensors` header by name, shape, and dtype before any
  tensor is read, keeps integer and boolean state dtypes exactly, and binds the arrays to the current process's live
  `StateIndex` markers in a new `eqx.nn.State`, leaving the template untouched. A stateful checkpoint loaded without
  `state=` is refused unless `ignore_state=True`, and `state=` for a checkpoint without state is refused.

#### PMT, Fine-Tuning, and Calibration Checkpoints

- **PMT checkpoints (`meristax.vision.pmt_checkpoint`):** A full model or a decoder head is saved with its state through
  `save_model`, with the PMT configuration (`kind`, `base_digest`, `class_ontology`, ...) as the checkpoint's
  `model_config`, checked before any tensor is read; a full checkpoint's recorded `base_digest` is then checked against
  the loaded encoder arrays.
- **Fine-tuning / PEFT bundles (`meristax.finetune.serialization`):** A directory containing `adapter_config.json`
  (format `"meristax.finetune.bundle"`, version `1`, `base_model`, `base_digest`, `peft_config` / `trainable_spec`,
  `has_state`, and `files`, the SHA-256 of every tensor file) plus `adapter_model.safetensors` (delta tensors named by
  path) and an optional `state.safetensors` when adapting a stateful model. Tensor files larger than `max_shard_bytes`
  (4 GiB by default) are split into numbered shards such as `adapter_model-00001-of-00002.safetensors`.
- **Calibration artifacts (`meristax.finetune.serialization`):** A directory containing `calibration.json` (format
  `"meristax.finetune.calibration"`, version `1`) plus `calibration.safetensors`.

### 2. Public API and Zero-Allocation Loading

The public entry points are `meristax.serialization.save_model`, `load_weights` (into a given model template, returning
`(model, state)` when `state=` is given), `from_pretrained` and `from_pretrained_with_state` (rebuilding the registered
architecture from `config.json`), `inspect_checkpoint` (documents and headers only, without tensors), and `push_to_hub`,
plus `meristax.finetune.push_bundle_to_hub`. Every pretrained factory takes `pretrained=True` with the loading options
`dtype`, `device`, `ignore_mismatched_head`, `verify`, `revision`, and `limits`, and passing any of them without
`pretrained=True` is an error. Every load checks all of its options, including `expected_model_config` and the type of
`state=`, before anything is fetched, so a bad argument never costs a download; the model and state are then matched
against the headers before any tensor is read.

- **Zero-allocation construction:** With `pretrained=True`, a factory traces its model with `eqx.filter_eval_shape`
  instead of initializing random arrays, then loads the variant's pinned files (never a local path). Leaves the
  checkpoint does not provide (a resized head) are computed by running only their part of the constructor. Factories
  load stateless checkpoints; stateful ones load through `from_pretrained_with_state`, which traces
  `eqx.nn.make_with_state`.
- **Keys:** `load_weights` takes no `key`: it keeps the template's own values for leaves it does not load, so loading
  into an abstract template that has leaves to keep is an error. `from_pretrained`, `from_pretrained_with_state`, and
  the factories initialize those leaves from their constructor `key` (default `PRNGKey(42)`).
- **Streamed placement and dtype casting:** Tensors are read one at a time through one open file handle into
  64-byte-aligned host buffers owned by that read alone, placed on the target `device` or sharding (JAX's default device
  when none is given; on CPU the placed array adopts the buffer without a copy), and cast to `dtype` only when floating;
  integer and boolean leaves keep their dtype, and a non-floating `dtype=` is an error. Sharded checkpoints are placed
  one file at a time, so pending transfers and their host buffers stay within one shard.
- **Partial / head-mismatch loading:**
  - `strict=True` (default) requires exact key and shape equality across every leaf (and equal dtypes, except that any
    floating dtype fits another).
  - `ignore_mismatched_head=True` lets missing, unexpected, or mismatched leaves through only when they carry the
    `"head"` tag (`meristax.core.tags`): the template keeps its own value for them and the skip is logged. Any other
    mismatch is still an error.
  - `strict=False` skips and logs missing or unexpected keys anywhere while still rejecting shape mismatches and
    non-floating dtype mismatches on loaded keys.
- **Hub uploads:** `push_to_hub` and `push_bundle_to_hub` upload in one commit that replaces the artifact already in the
  target folder (deleting its stale files, such as the shards of a larger model) and refuse a folder holding the other
  kind of artifact, checked before anything is hashed or created. A root upload writes a model card whose front matter
  sets `library_name: meristax` and the tags `jax`, `equinox`, `meristax`, and the modality (or the bundle's method).
- **Lazy Hub imports and dependencies:** `import meristax` imports neither JAX nor `huggingface_hub`; Hub code imports
  `huggingface_hub` only when a Hub operation runs. `huggingface-hub>=1.8.0` (which installs `hf-xet` on x86-64 and
  ARM64) and `httpx>=0.28.1` replaced `lz4` and `requests` as dependencies. Meristax reads and writes `safetensors`
  files itself, so the `safetensors` package is only a `dev` dependency that tests use as the reference reader and
  writer. The TIPS SentencePiece tokenizer resolves through the manifest's `tokenizers` table, and arbitrary `url=`
  tokenizers download through lazy `httpx`.

### 3. Verification and Security Model (`verify="auto" | "fast" | "strict"`)

- **Precedence:** An explicit `verify=` argument overrides the `MERISTAX_VERIFY` environment variable, which overrides
  the default `"auto"`; an invalid value is an error before anything is fetched.
- **Cold downloads (always verified):**
  - Built-in identifiers download only checkpoint files (`config.json`, weights, index, `state.safetensors`) at the
    pinned 40-character commit.
  - Every newly downloaded `.safetensors` file is hashed in full against the manifest's per-file SHA-256, or, for
    repositories the manifest does not pin (and pinned ones at an explicit `revision=`), against the LFS SHA-256 the Hub
    states. A `.safetensors` file without a stated SHA-256 is refused, and for these unpinned sources the file sizes the
    Hub states are checked against `CheckpointLimits` before anything is downloaded (a pinned source needs no Hub API
    call; an unpinned one queries the Hub on every load, warm or cold). Small JSON files the Hub stores in git are
    checked against their git blob ID when read.
  - A cached file whose SHA-256 does not match is downloaded again once; a second mismatch is an error. This heals a
    corrupted cache without user action.
  - A verified file gets a `.sha256` record (`{"sha256", "size", "mtime_ns"}`) beside it, written by atomic replace; a
    read-only cache only warns and stays loadable.
- **Warm cached loads:**
  - Every load reads each file's header under `CheckpointLimits` (file bytes, header bytes, shard count, tensor count,
    rank, dimension, per-tensor bytes, total array bytes, dtype allowlist) and requires the tensors to tile the data
    section exactly (no overlap, gap, or trailing bytes) before any payload is read. JSON files are read whole and
    hashed against their trusted digest.
  - **Cache record check (every fetch, every mode):** A cached `.safetensors` file whose size and mtime match its
    `.sha256` record is trusted when the record's digest equals the pinned or Hub-stated one; a file without a current
    record is hashed in full before it is trusted.
  - `"auto"` resolves to `"strict"` when the weight and state files total at most 1 GiB, and to `"fast"` otherwise.
  - **`"strict"`:** Each file is read through one file descriptor that also hashes every byte, header included, and the
    digest is compared with the trusted one at end of file, so the bytes checked are the bytes used. Files this load
    just downloaded and hashed are not hashed twice.
  - **`"fast"`:** After the cache record check, tensors are read the same way without hashing, except that files named
    in `expected_sha256` are always hashed as they are read.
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
    keeping test fixtures separate from model repositories; its commit is pinned as `REVISION` in
    `tests/cases/sam31_video_fixture.py`.
- **HF Collections on the `RhizomeResearch` org (described in `[collections]` of
  `models/huggingface/repositories.toml`):**
  - *Vision — DINOv2 & DINOv3*, *Vision — SigLIP 2 & TIPS*, *Vision — SAM 3.1*, *Vision — ConvNeXt V1 & V2*, *Vision —
    EUPE & LingBot-Vision*, *Audio (AST)*, *Tabular (TabPFN v3)*, and *Time Series (T0)*.
  - The publisher creates them and adds repositories with `--collections`; the Hub API cannot pin collections, so
    pinning them on the organization page is a manual step.
- **Model card YAML frontmatter (generated per repo):**
  - `library_name: meristax` (to be registered with `huggingface/huggingface.js`; see
    [Future Improvements](#future-improvements))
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
  sorted keys. A variant is published exactly when the manifest lists it: `pretrained=True` accepts it, and the model
  catalog reports it as available.
- **Source resolution order:**
  1. Existing local path (`Path` or string path on disk).
  1. Exact variant key in `_hub_manifest.json["models"]` (e.g. `"dinov2_vits14_reg"`).
  1. Unique matching `(repo_id, subfolder)` in `_hub_manifest.json["models"]` when `revision is None` (e.g.
     `"RhizomeResearch/dinov2-vits14-reg"` uses the pinned commit and SHA-256 automatically).
  1. Arbitrary Hub `repo_id` (or built-in repo with explicit custom `revision=`), checked against the digests the Hub
     states.

### 5. Publishing Pipeline and the Completed Migration

1. **Permanent publisher (`models/hub_publish.py`):** An idempotent CLI for model releases and updates, and the only
   writer of `src/meristax/_hub_manifest.json`:
   `MERISTAX_PUBLISH_HF_TOKEN=... python models/hub_publish.py [--staging <dir>] --expected-user <hf-user> [--only <repo-or-variant> ...] [--collections] [--private] [--force] [--dry-run]`.
   A run needs `--staging`, `--collections`, or both; `--staging` holds one `save_model` directory per variant and one
   directory per dataset repository. Repositories, families, licenses, citations, collections, and tokenizer files are
   data in `models/huggingface/repositories.toml`. Its design rests on these properties, which
   [src/meristax/conversion/EGM.md](../../src/meristax/conversion/EGM.md) details:
   - **Zero ambient credentials:** The token comes only from an explicit environment variable, never a saved Hugging
     Face login or `HF_TOKEN`, and is checked with `whoami` before any write: it must belong to `--expected-user`, not
     be read-only, hold the `write` or `admin` role in the organization, and, if fine-grained, grant organization-scoped
     `repo.write` (and `collection.write` with `--collections`). A maintainer's own account that is a member of the
     organization passes these checks; no dedicated publishing account is needed.
   - **One commit per repository through the HTTP API:** Each repository gets its card, `LICENSE` snapshot, and `NOTICE`
     in one `create_commit` that also deletes the files the new version no longer holds, never through local `git`, so
     the local `~/.gitconfig` identity never reaches Hub commits.
   - **Idempotent and resumable:** Repositories whose staged files match the manifest are skipped (`--force` commits
     anyway), and the manifest is rewritten atomically after each commit, so an interrupted run resumes where it
     stopped.
   - **Rate limits:** HTTP `429` responses are retried with exponential back-off, waiting at least as long as the Hub
     asks, but a run stops at once when the Hub asks for more than 15 minutes, such as its daily limit of 100 collection
     creations. Without `--staging`, a run only syncs Collections, so it can be rerun alone once the limit resets.
   - **Offline dry run:** `--dry-run` hashes, checks, and renders everything without a token or network.
1. **One-time migration (completed; its script is deleted):** `models/migrate_equimo_to_meristax.py` migrated every
   repository one at a time under the same token checks. It downloaded the `.tar.lz4` archives (and the TIPS tokenizer
   and the SAM 3.1 video fixture) anonymously from frozen
   `poiretclement/equimo@8add307d131813078a1707eaa0923b32eac7ba27`, checking every pinned digest, and built each model
   from the current pretrained factory, so `config.json` records the current factory configuration rather than the
   archive's (which for TabPFN still named `norm_layer="rmsnorm"` and `eps=1e-5`; TIPS text encoders, which have no
   factory, kept the recorded one). Its self-contained legacy reader dropped older-layout stored leaves only after
   checking them: pre-2.8 computed tables had to match the values Meristax recomputes within four machine epsilons
   (integer tables exactly), and every TabPFN norm `bias` had to be exactly zero. Each re-export recorded `equimo_repo`,
   `equimo_revision`, `equimo_archive_sha256`, and `equimo_version` in its `provenance`, was staged only once its reload
   had bit-identical leaves and exactly equal outputs, and was published through the publisher. A final pass reloaded
   every published checkpoint, the tokenizer, and the fixture from empty caches with `verify="strict"` and ran the
   reference parity tests. The script, its staging directory, and the `lz4` dependency were then deleted. The Equimo AST
   archives did not record their upstream revision, so both AST checkpoints were later converted again from the pinned
   MIT revisions with `models/ast.py`, giving bit-identical tensors, and republished with `upstream_revision` in their
   provenance.
1. **Optional old-account redirect:** Independently, under the `poiretclement` login, a single README-only commit on
   `poiretclement/equimo` (`main`) can point new users to `https://huggingface.co/RhizomeResearch`, leaving commit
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
  before allocating arrays; each limit error names the `CheckpointLimits` field to raise for a trusted source. A
  `config.json` or weight index larger than `max_metadata_bytes` is refused before it is parsed, and for an unpinned Hub
  source, the size the Hub states is checked before download.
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
  A maintainer publishes with their own account, a member of `RhizomeResearch`, using a fine-grained token scoped to the
  organization; no dedicated publishing account is needed, since these checks bind every write to the account named by
  `--expected-user`.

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
  released.
- **Resumable publishing:** `models/hub_publish.py` diffs local SHA-256s against `_hub_manifest.json` and backs off on
  HTTP `429` rate limits, so an interrupted run resumes without re-uploading completed repositories.
- **Rollback:** Rolling back a single broken model release requires only reverting its `revision` and `files` entry in
  `src/meristax/_hub_manifest.json` to the prior 40-character commit SHA (commits on HF Hub remain immutable).

______________________________________________________________________

### Additional Resources

- The `EGM.md` contracts listed under [Implementation Contracts](#implementation-contracts) (signatures, errors, and
  invariants of the code implementing this design)
- `LICENSES/pretrained/README.md` (upstream model family licenses, checked dates, and attribution notices)
- `docs/stability.md` (checkpoint format stability and integrity contract)
- `docs/model_catalog.md` (model variant catalog authorities and input specs)
- `docs/designs/01-sam3.md` (SAM 3.1 component split and provenance requirements)

### Future Improvements

- **On-the-fly upstream `safetensors` adapter loader:** Add an optional loader for future models published upstream as
  `safetensors` whose license prohibits third-party weight redistribution.
- **Official Hugging Face Hub library registration:** Submit the `library_name: meristax` metadata entry to
  `huggingface/huggingface.js` now that the `RhizomeResearch/*` repositories are public, so the Hub shows Meristax code
  snippets and counts downloads.
- **Parallel shard prefetching and multi-device sharding helpers:** Overlap host-to-device transfers across shards and
  provide preset `jax.sharding.NamedSharding` policies for multi-GPU models exceeding single-device memory.

______________________________________________________________________

*Drafted with EGM*
