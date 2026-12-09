# meristax Blueprint

## System Overview

`meristax` is the installable package of a JAX/Equinox research library for multimodal models. The package root holds
the infrastructure that every modality shares: a modality-scoped model-class registry, an experimental model-variant
catalog, digest-pinned checkpoint save/download/load with resource limits, and general model and visualization helpers.
`__init__.py` defines only `__version__`, so callers import from submodules (`meristax.serialization`,
`meristax.vision.models`, ...).

The subpackages layer as follows:

- `core` is the shared base: layers with string-keyed registries, numerical kernels, PRNG helpers that allow key-free
  inference, the config-registry model factory, Deep Equilibrium layers, and parameter tags with the `buffer`/`tagged`
  field markers and the trainable and weight-decay masks built on them.
- `vision`, `language`, `audio`, `tabular` and `timeseries` are modalities. Each one builds models from `core` layers
  plus its own `layers` subpackage (`language` has none and uses `core` blocks directly,
  `[language/models.py:TransformerEncoderStack]`), and registers them in the root registry under its modality name.
- `finetune` operates on any of those models: trainable selection, PEFT wrappers, heads, merging, and delta
  serialization.
- `conversion` ports PyTorch weights into Equinox models for the maintainer scripts in the repository's `models/`
  directory.

Pretrained loading always flows the same way: a modality factory calls `core/factory.py:build_model_variant`. That
function rejects variants outside its pretrained allow-list (by default, those with a pinned archive digest), then calls
`serialization.py:load_weights`, which downloads into `~/.cache/meristax/` when needed.

## Local Interface & Invariants

### Interface

- `[__init__.py:__version__]`: the package version string. `save_model` records it as `meristax_version` in checkpoint
  metadata.
- `[registry.py:register_model]`: `register_model(name=None, force=False, modality=None)`, a class decorator that stores
  an `eqx.Module` subclass under a lowercased `(name, modality)` key. Every modality's model classes use it.
- `[registry.py:get_model_cls]`: `get_model_cls(cls, modality=None)` resolves a registry key to a class. Non-string
  values pass through unchanged.
- `[catalog.py:__all__]` (experimental): `MetadataStatus`, the frozen dataclasses `ModelInput`, `PretrainedWeights`,
  `ModelProvenance` and `ModelVariant` (each with `to_dict()`), `list_models(*, modality, family, pretrained)`,
  `model_info(key)` and `create_model(key, **kwargs)`. Variants come from the `_catalog_model_variants()` hooks of the
  modules listed in `[catalog.py:_CATALOG_PROVIDERS]` (ViT, AST, TabPFN, T0).
- `[serialization.py:save_model]`:
  `save_model(path, model, model_config, torch_hub_cfg=None, timm_cfg=None, compression=True) -> Path` writes a
  deterministic `.tar.lz4` archive, or a directory when `compression=False`. `save_model`, `load_weights`, and
  `inspect_checkpoint` accept `str | os.PathLike[str]` paths. `save_model` converts its path to `Path` itself,
  `[serialization.py:_resolve_weights_dir]` converts it for `load_weights`, and `[serialization.py:_inspect_checkpoint]`
  for `inspect_checkpoint`; the helpers below them take `Path`. `CheckpointInfo.path` is the caller's path as a `Path`.
- `[serialization.py:download]`:
  `download(identifier, repository, timeout=60, expected_sha256=None, *, limits=None) -> Path` fetches
  `{repository}/{model}/{identifier}.tar.lz4` into the cache, where `{model}` is the identifier's first `_`-separated
  segment.
- `[serialization.py:inspect_checkpoint]`: returns a `[serialization.py:CheckpointInfo]` (format, version, weights
  digest, model class and signature, Meristax version, verified/legacy flags) without loading weights.
- `[serialization.py:load_weights]`: loads a checkpoint (by identifier from `repository`, which defaults to
  `DEFAULT_REPOSITORY_URL`, or by local path) into a model template, with optional expected digests, expected config and
  `CheckpointLimits`. It returns `eqx.nn.inference_mode(model, inference_mode)` (default `inference_mode=True`), so the
  flag is set in both directions.
- `[serialization.py:DEFAULT_REPOSITORY_URL]`: the Hugging Face `poiretclement/equimo` repository, pinned to
  `[_pretrained.py:DEFAULT_REPOSITORY_REVISION]`.
- `[utils.py]`: `normalize`, `make_divisible`, `make_2tuple`, `to_list`, `nearest_power_of_2_divisor`,
  `make_drop_path_schedule`, `pool_sd` (jitted token pooling), `count_params`, `cost_analysis`, `PCAVisualizer` and
  `plot_image_and_feature_map`. `[utils.py:normalize]`, `[utils.py:count_params]`, `[utils.py:cost_analysis]`,
  `[utils.py:PCAVisualizer]` and `[utils.py:plot_image_and_feature_map]` have no importers elsewhere in the package and
  are for direct use; modules across the package import the others.
- Private modules that other packages import:
  - `[_checkpoint_limits.py:CheckpointLimits]`, `resolve_limits`, `LimitedReader`, `array_template` and
    `scan_array_stream` are used by `serialization.py` and `finetune/serialization.py`, and the
    `[_checkpoint_limits.py:SeekableReader]` protocol types the stream those functions read. `vision/pmt_checkpoint.py`
    imports only `CheckpointLimits` and `[_checkpoint_limits.py:resolve_limits]`.
  - `[_io.py:atomic_file]`, `sha256_file`, `sha256_stream`, `validate_sha256`, `read_limited` and `copy_limited` are
    used by `serialization.py` and `finetune/serialization.py`. `serialization.py` also uses `[_io.py:atomic_directory]`
    and `[_io.py:file_lock]`. Downloads of archives (`serialization.download`) and tokenizers (`language/tokenizers.py`)
    share the cache-trust helpers: `[_io.py:response_sha256]` reads the server's digest, `[_io.py:copy_response]`
    streams a body under a byte limit while hashing it, `[_io.py:require_sha256]` raises the
    `<label> checksum mismatch: expected X, got Y.` error, and `[_io.py:verify_cached_file]`,
    `[_io.py:read_sha256_record]`, `[_io.py:write_sha256_record]` and `[_io.py:sha256_record_path]` check and keep the
    `.sha256` record beside a cached file.
  - `[_pretrained.py:PRETRAINED_ARCHIVE_SHA256]` maps 136 pretrained identifiers to archive digests. It is used by
    `serialization.download`, `core/factory.py` (the default pretrained allow-list) and `vision/models/convnext.py`.
    `[_pretrained.py:PRETRAINED_TOKENIZER_SHA256]` maps tokenizer identifiers to file digests for
    `language/tokenizers.py`. `[_pretrained.py:pinned_sha256]` looks a digest up only for the default repository (a
    trailing `/` ignored), for `serialization.py` and `language/tokenizers.py`.
    `[_pretrained.py:DEFAULT_REPOSITORY_REVISION]` is used by `serialization.py` and `language/tokenizers.py`.
  - `[_legacy_layouts.py:legacy_leaves_with_path]`, `legacy_layout` and `restore_layout` describe older layouts: values
    computed since Equimo 2.8 (such as RoPE frequencies) and the always-zero norm `bias` that TabPFN checkpoints stored
    before Meristax 3.0 (`meristax.tabular.layers.TabularRMSNorm`). `serialization.py` imports all three.
    `finetune/peft/_compat.py` (bundle hashes) and `vision/_encoder_identity.py` (PMT encoder digests) import
    `legacy_leaves_with_path` and `[_legacy_layouts.py:computed_value_settings]`, and `finetune/serialization.py`
    imports `[_legacy_layouts.py:is_legacy_stored_leaf]`.

### Invariants

- `[registry.py:register_model]` raises `TypeError` for a class that is not an `eqx.Module` subclass, and `ValueError`
  for an already registered `(name, modality)` pair unless `force=True`.
- `[registry.py:get_model_cls]` raises `ValueError` for an unknown key, for an unknown modality on that key, and for an
  ambiguous key when `modality=None` and several modalities share the name.
- `[registry.py:_SAFE_IDENTIFIER_RE]` and `[serialization.py:_validate_identifier]` allow only `[a-zA-Z0-9_-]` in
  identifiers, which prevents path traversal and URL injection.
- `[catalog.py:_load_catalog]` raises `ValueError` on duplicate keys. `[catalog.py:_resolve_model]` accepts an exact key
  or a unique bare variant name, and otherwise raises `ValueError` with suggestions.
- Checkpoint format (`[serialization.py:_CHECKPOINT_FORMAT]`, `[serialization.py:_LEGACY_CHECKPOINT_FORMAT]`,
  `[serialization.py:_CHECKPOINT_FORMAT_VERSION]`):
  - an archive holds exactly `metadata.json` and `weights.eqx`, written with format `meristax.model.checkpoint` version
    1 and `meristax_version`; readers also accept legacy `equimo.model.checkpoint` version 1 archives (with
    `equimo_version` and `equimo.<subpath>` mapped to `meristax.<subpath>` in
    `[serialization.py:_model_class_matches]`); `[serialization.py:_write_deterministic_archive]` writes them in that
    order, but extraction does not check the order (`[serialization.py:_extract_model_archive]`);
  - unexpected, duplicate, non-file, oversized and truncated members are rejected
    (`[serialization.py:_extract_model_archive]`);
  - the archive is read through one open handle, and each read hashes the bytes it consumes: the pass that extracts it,
    or, when the sentinel of an existing extraction matches the archive's size and modification time, one read that also
    applies a lowered expanded-byte limit, after which the sentinel's digest must equal the hash for the extraction to
    be reused. The archive is thus hashed once per load, except when such a sentinel's digest differs from the hash, in
    which case the extracting pass reads and hashes it again. A trusted digest (`expected_sha256`, the pinned one, or
    the one the download or its checksum record verified; `load_weights` passes one, `inspect_checkpoint` none) must
    match each hash before the extraction is committed or reused, so the bytes extracted are the bytes verified;
    otherwise it raises `ValueError` (`Checkpoint archive checksum mismatch`) and leaves no extraction
    (`[serialization.py:_decompress_archive]`, `[serialization.py:_OpenArchive]`);
  - `inspect_checkpoint` rejects schema-less v2-alpha (legacy) checkpoints unless `allow_legacy=True`, while
    `load_weights` always allows them and emits a `RuntimeWarning` when neither the weights nor the archive checksum
    could be verified (`[serialization.py:_inspect_checkpoint_directory]`, `[serialization.py:load_weights]`);
  - a supplied model must match the recorded class (`module.qualname`, allowing `equimo.<subpath>` →
    `meristax.<subpath>` only for legacy `equimo.model.checkpoint` archives) and either its own signature or that of its
    older layout (`sha256:` over the array keypaths and shapes in PyTree traversal order; `sort_keys=True` orders only
    the keys inside each entry) (`[serialization.py:_model_class]`, `[serialization.py:_model_class_matches]`,
    `[serialization.py:_model_signature]`);
  - older checkpoints also stored values that modules no longer store (classes naming them in `_legacy_stored_leaves`:
    RoPE frequencies computed since Equimo 2.8, and TabPFN's always-zero norm bias). A class that defines
    `_legacy_stored_value(name)` supplies through it the stored value of every name in its `_legacy_stored_leaves` (for
    attributes it no longer holds); otherwise `[_legacy_layouts.py:_computed_value]` reads the attribute.
    `legacy_layout` expands every legacy module at once, so a model mixing modules from different eras would need
    per-era layouts; no current model does. The `ValueError` advises loading with the version that saved the checkpoint.
    When the signature (versioned) or the weight stream (schema-less) matches that older layout, `load_weights` reads it
    through `[_legacy_layouts.py:legacy_layout]` and drops the values, raising `ValueError` unless each stored value
    passes `np.allclose` against the computed one with `rtol = atol = 4 * finfo(dtype).eps` (exact match for
    non-floating dtypes) (`[serialization.py:_layout_for_signature]`, `[serialization.py:_layout_for_stream]`,
    `[_legacy_layouts.py:restore_layout]`). `inspect_checkpoint` accepts the older layout too but compares no values, so
    it can succeed on a checkpoint that `load_weights` rejects. The computed values, which `restore_layout` compares
    against and older bundle and PMT hashes include, are recomputed on the CPU backend when one is available (the
    published checkpoints match its results bit for bit), otherwise on the default device
    (`[_legacy_layouts.py:_stored_value]`). Current bundle and PMT hashes cover the static fields of those modules
    instead (`[_legacy_layouts.py:computed_value_settings]`).
- Download trust (`[serialization.py:download]`):
  - the expected archive digest is `expected_sha256` if given, otherwise the pinned `PRETRAINED_ARCHIVE_SHA256` entry
    for the default repository, otherwise the SHA-256 the server sends, read by `[_io.py:response_sha256]` from an
    `X-Linked-Etag` on any redirect or the final response (Hugging Face sends it on the redirect to its CDN, whose own
    `ETag` is another 64-digit hash), then from the final response's `ETag`;
  - a mismatch raises `ValueError` (`[_io.py:require_sha256]`), and leaves an existing cached archive and its record
    untouched;
  - when none of the three yields a digest (another `repository` or an unpinned identifier, and no SHA-256 ETag), it
    raises `ValueError` before reading the body;
  - a cached archive is checked by `[_io.py:verify_cached_file]`: one that does not match `expected_sha256` or the
    pinned digest is downloaded again, so a wrong `expected_sha256` for a good cache costs a full download (or a network
    error offline) before the mismatch is raised. Without either digest it must match its `.sha256` record: a mismatch
    raises `ValueError` (`Cached file checksum mismatch ... Delete the file to download it again.`), and a missing
    record raises `ValueError`
    (`No trusted SHA-256 digest for cached file ... Pass expected_sha256 or delete the file to download it again.`);
  - a trailing `/` on `repository` is ignored;
  - size is capped at `min(64 GiB, limits.max_archive_bytes)`, checked against both `Content-Length` and the streamed
    byte count;
  - TLS verification is always on.
- `[_checkpoint_limits.py:CheckpointLimits]` fields must be positive `int`s. `[_checkpoint_limits.py:scan_array_stream]`
  accepts only NPY header versions 1-3 and rejects Fortran order, object, structured and subarray dtypes, dtype kinds
  outside `biufcV` (such as datetime and string), and void dtypes other than 1 or 2 bytes wide. It enforces tensor
  count, header byte, rank, dimension, per-tensor and total byte limits, and requires every stored array to match the
  template's shape and dtype with no trailing data.
- `[_io.py:validate_sha256]` requires exactly 64 hex characters. `[_io.py:read_limited]` and `[_io.py:copy_limited]`
  raise `ValueError` past `max_bytes`.
- `[serialization.py:load_weights]` stages the weights in a spooled temporary file and re-hashes them, raising
  `ValueError` if the bytes changed during loading.
- `[serialization.py:_resolve_weights_dir]` raises `ValueError` when both or neither of `identifier` and `path` are
  given, and when `expected_sha256` is combined with a directory or a path whose name does not end in `.tar.lz4`.
- `[utils.py:pool_sd]` raises `ValueError` for an unknown `pool_type`, and for `cls_patch_mean` without prefix tokens.
  `[utils.py:PCAVisualizer]` and `[utils.py:plot_image_and_feature_map]` raise `ImportError` without the `extras` extra.

### Side effects

- `[serialization.py:download]` makes a GET request to `repository` (HTTPS by default) and writes
  `~/.cache/meristax/{model}/{identifier}.tar.lz4` for the default repository, and
  `~/.cache/meristax/{model}/{sha256(repository)[:16]}/{identifier}.tar.lz4` for any other, plus a JSON `.sha256` record
  (`{sha256, size, mtime_ns}`). The record is written from the staged file, after the checksum passes and before the
  archive is renamed into place, and writing it first deletes the cached file it replaces
  (`[_io.py:write_sha256_record]`). An interruption before that point leaves any cached archive and its old record
  untouched; one after it leaves a record without a file, and the next call downloads again. Either way no cached file
  sits beside a record of another file. `[_io.py:verify_cached_file]` rewrites the record only when a verified file has
  none, its recorded size and modification time no longer match, or it is in the older plain-hex format, which records
  neither and is rewritten as JSON after the file is re-hashed (`[_io.py:read_sha256_record]`). It warns if the cache is
  read-only.
- `[serialization.py:_decompress_archive]` extracts to a sibling `<archive>.extracted/` directory with a `.complete`
  sentinel recording the archive's `archive_size`, `archive_mtime_ns`, and `archive_sha256`, under a file lock on
  `<archive>.extracted.lock`. `[serialization.py:_inspect_checkpoint]` calls it too, so `inspect_checkpoint` on an
  archive writes those files beside it.
- `[_io.py:atomic_file]`/`[_io.py:atomic_directory]` write through hidden temporaries in the target's parent directory
  and commit with `os.replace`. `[serialization.py:save_model]` uses `atomic_directory` when `compression=False`. With
  `compression=True` it first writes `weights.eqx` and `metadata.json` to a system `tempfile.TemporaryDirectory()`, and
  only the final archive goes through `atomic_file`. `[_io.py:file_lock]` creates lock files and uses `flock` on POSIX
  or `msvcrt.locking` on Windows.
- `[serialization.py]` logs through `loguru`.
- `[registry.py:register_model]` mutates the global `_MODEL_REGISTRY`. `[registry.py:_import_builtin_models]`, called by
  `get_model_cls`, imports the modality `models` packages, which register their classes.
- `[catalog.py:_load_catalog]` and `[catalog.py:create_model]` import provider and factory modules dynamically, and
  `create_model(..., pretrained=True)` can download weights.
- `[utils.py:PCAVisualizer]` samples with the global NumPy RNG. `[utils.py:plot_image_and_feature_map]` writes a figure
  to `save_path`. `[utils.py:cost_analysis]` JIT-compiles the forward pass with a fixed `PRNGKey(42)`.

## Subdirectories & System Boundaries

- core: [./core/EGM.md](./core/EGM.md) - shared layers with string-keyed registries (attention with XLA and opt-in cuDNN
  paths, rotary, FFNs, norms, drop-path, Mamba2), float32-safe softmax/cross-entropy, `inverse_sigmoid` and SSM kernels,
  PRNG mode helpers, the EMA update, `build_model_variant`, Deep Equilibrium layers, and parameter tags, field markers
  and masks.
- vision: [./vision/EGM.md](./vision/EGM.md) - registered image architectures (ViT family with DINOv2/v3, SigLIP2, TIPS,
  EUPE, LingBot and ViT-5 presets, ConvNeXt with timm/DINOv3/EUPE presets, EoMT, PMT, SAM 3.1, and others), vision
  layers and registries, query-segmentation training losses, image loading, segmentation post-processing, PMT
  checkpoints, and the `vision.ops` operations (`roi_align`, `grid_sample`, `resize_bilinear`,
  `resize_bilinear_antialias`).
- language: [./language/EGM.md](./language/EGM.md) - `TextTransformerEncoder`, `CausalTextTransformer` with its
  `sam31_text` factory, the SentencePiece tokenizer, which downloads its tokenizer files, and `ClipBpeTokenizer`, which
  ships its vocabulary.
- audio: [./audio/EGM.md](./audio/EGM.md) - the Audio Spectrogram Transformer and its layers, plus host-side,
  checkpoint-pinned waveform-to-fbank preprocessing.
- tabular: [./tabular/EGM.md](./tabular/EGM.md) - TabPFN v3 in-context classifier and regressor, and their layers.
- timeseries: [./timeseries/EGM.md](./timeseries/EGM.md) - the T0 patch-transformer quantile forecaster with its
  `predict` rollout adapter.
- finetune: [./finetune/EGM.md](./finetune/EGM.md) - fine-tuning plans, `TargetSpec` selection, PEFT wrappers, heads and
  probes, recipes, regularization, calibration, model merging, and delta and bundle serialization.
- conversion: [./conversion/EGM.md](./conversion/EGM.md) - PyTorch-to-Equinox weight conversion helpers.

## Global Invariants

- Modules are unbatched: models and layers process one example, and callers batch with `jax.vmap`. The exception is
  `T0`: `__call__` takes `(variates, time)` arrays of flattened samples told apart by `group_ids`, and `predict` takes
  batched contexts (`[timeseries/models/t0.py:T0.__call__]`, `[timeseries/models/t0.py:T0.predict]`). See the
  per-package Invariants in [./core/layers/EGM.md](./core/layers/EGM.md) and
  [./vision/models/EGM.md](./vision/models/EGM.md).
- Forward and feature endpoints take `key=None` and split keys with `core/_prng.py:split_for_mode`, so they run without
  a key only under static `inference=True` ([./core/EGM.md](./core/EGM.md)). The exceptions are masked-attention
  EoMT/PMT ([./vision/models/EGM.md](./vision/models/EGM.md)), the vision convolution blocks that fall back to a fixed
  key through `default_key_for_mode` ([./vision/layers/EGM.md](./vision/layers/EGM.md)), the tabular attention blocks,
  which turn a `None` key into `None` subkeys (`[core/_prng.py:split_optional_key]`) and give their MLPs a fixed key
  (`[tabular/layers/mlp.py:_call_mlp]`), and PEFT prompt features on Meristax ViTs, which use a fixed model key when
  none is given (`[finetune/peft/prompts.py:_meristax_vit_features]`).
- Numerically sensitive operations (attention logits, softmax, norms, scan exponents, pooling accumulators) compute in
  at least float32 and cast back to the input dtype. Token attention uses `jax.nn.softmax`, while other softmaxes and
  the classification losses use `meristax.core.ops` ([./core/ops/EGM.md](./core/ops/EGM.md)).
- Arrays a module stores but never trains are declared `meristax.core.parameters.buffer()`, which keeps them out of the
  trainable and weight-decay masks; values that follow from static configuration (RoPE frequencies, coordinate tables)
  are computed, not stored ([./core/EGM.md](./core/EGM.md), [./vision/layers/EGM.md](./vision/layers/EGM.md)).
- Layers and models are resolved by lowercased string names through per-family registries built from
  `core/layers/_registry.py` (tabular has its own implementation, `[tabular/layers/registry.py:_register_module]` and
  `[tabular/layers/registry.py:_resolve_from_registry]`), and models through `[registry.py:register_model]`. Registering
  a duplicate name raises unless `force=True`.
- Pretrained weights load only through `[serialization.py:load_weights]`, with digest pinning and `CheckpointLimits`.
  `finetune` bundles use their own format (`manifest.json` plus `arrays.eqx`, also never pickled) and the same limit and
  I/O helpers ([./finetune/EGM.md](./finetune/EGM.md)).

## Global Side Effects

- Network: by default the Hugging Face repository `poiretclement/equimo` at a pinned revision, for model archives
  (`[serialization.py:download]`) and tokenizer files (`language/tokenizers.py`). The `repository=` arguments and the
  tokenizer `url=` reach any host, and `[language/tokenizers.py:SentencePieceTokenizer.download]` accepts `http://`.
  `conversion` may also call `torch.hub` or `timm`.
- Disk: the cache under `~/.cache/meristax/` (archives, sidecars, extracted directories, lock files, tokenizers), plus
  checkpoints and bundles written by `save_model`, `vision/pmt_checkpoint.py` and `finetune/serialization.py`.
- Import-time global state: importing `meristax.language` (`[language/__init__.py:__all__]`), or the `models` and
  `layers` subpackages of the other modalities, fills the layer registries and the root model registry. The other
  modality package roots register nothing.
- Optional dependencies are imported lazily and raise `ImportError` that names the extra: `extras` (Pillow,
  scikit-learn, matplotlib), `audio` (torch, torchaudio), `language` (tensorflow, tensorflow-text), `clip` (regex, ftfy)
  and `torch` (torch, timm).
- Cross-device collectives: `vision/query_training` (`psum`, `pmin`) when an `axis_name` is given
  (`[vision/query_training/_loss.py:reduce_query_losses]`), and PMT's `ReferenceBatchNorm` (`psum`) on every
  non-inference call, over its `axis_name`, which defaults to `pmt_batch`
  (`[vision/models/pmd.py:ReferenceBatchNorm.__call__]`).

## System Verification

- Run: `devenv shell -- uv run pytest -q`
- Focused root-module tests:
  `devenv shell -- uv run pytest tests/test_serialization.py tests/test_registry.py tests/test_checkpoint_expectations.py tests/test_checkpoint_signature_stability.py tests/test_catalog.py tests/test_pretrained_coverage.py -q`
