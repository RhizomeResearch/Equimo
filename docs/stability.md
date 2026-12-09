# Meristax stability policy

Meristax (formerly Equimo) follows Semantic Versioning beginning with 2.0.0. A stable release means the library contract
is versioned; it does not imply that every research model is suitable for production use.

## Stable public surface

The following are covered by the v3 compatibility contract:

- documented, non-underscore exports from `meristax.core`, `meristax.vision`, `meristax.language`, `meristax.audio`,
  `meristax.tabular`, `meristax.finetune`, `meristax.serialization`, and `meristax.conversion`;
- public constructor and call signatures, including keyword names;
- documented tensor shapes, axis conventions, output dtypes, explicit PRNG-key behavior, and Equinox PyTree structure;
- model-checkpoint format `meristax.checkpoint` version 1 (`config.json` beside named `safetensors` files), fine-tuning
  bundle format `meristax.finetune.bundle` version 1, and calibration format `meristax.finetune.calibration` version 1;
- the commit and file digests each release pins for its published checkpoints.

Backward-incompatible changes to that surface require a new major release. Features may be deprecated in a minor release
and removed in the next major release. Correctness, security, and data-loss fixes may change erroneous behavior in a
minor or patch release and will be called out in the changelog.

## Explicitly experimental surface

`meristax.catalog` is a bounded prototype and remains experimental until its coverage and descriptor contract are
declared stable. Its module and catalog documentation identify this exception. Private names beginning with an
underscore, maintainer scripts under `models/`, tests, generated reference artifacts, and repository-internal registries
are not public API.

The entire `meristax.timeseries` namespace is experimental, including the `T0.predict()` forecasting adapter and its
`Forecast` result. Its public exports, constructor and call signatures, tensor contract, and Equinox PyTree structure
may change in a minor release. Such changes will be recorded in the changelog. Published T0 checkpoints remain covered
by the checkpoint integrity and loading commitments below; this exception applies to the Python and raw-array API around
them.

Fused cuDNN attention, selected with `meristax.core.layers.with_attention_implementation` or `implementation="cudnn"`,
is experimental. Its supported dtypes, masks, and module coverage follow cuDNN and `jax.nn.dot_product_attention` and
may change in a minor release. The default `implementation="xla"` is stable.

SAM 3.1 is covered in two tiers. The image endpoints (`Sam3.features`, `encode_image`, `detect`, `predict_interactive`,
`decode_concepts`, `encode_concept`), the `sam31_text` model and `ClipBpeTokenizer` are stable. `TrackerState`,
`CommitPlan`, `propagate`, `associate`, `commit`, and the video driver and policy in `meristax.vision.models.sam3.video`
are experimental and may change in a minor release.

Optional integrations remain optional. Their public Meristax wrappers are stable, but the supported Python range may be
narrower when an upstream dependency does not publish wheels. Meristax documents and tests those exceptions explicitly.

## Checkpoint compatibility and integrity

A model checkpoint is a directory holding `config.json` (format `meristax.checkpoint`, version 1, with the registered
`architecture`, its `model_config`, provenance and the writing versions) and named `safetensors` weights, sharded past 4
GiB, plus `state.safetensors` for models with `eqx.nn.State`. Tensors are named by their PyTree path, so a checkpoint
stays loadable as long as the model keeps the paths and shapes of its arrays; the `model_signature` digest covers
exactly those names and shapes. Fine-tuning bundles and calibration artifacts use the same layout with their own
documents (`meristax.finetune.bundle` and `meristax.finetune.calibration`, version 1), which record the SHA-256 of every
tensor file. Readers validate the documents and every `safetensors` header against `CheckpointLimits` and the template
before reading any tensor. Saves are byte-identical for the same model, metadata, and Meristax/JAX/Equinox versions.

Meristax 3.0 reads only this format. The `.tar.lz4` archives of Equimo 2.x and earlier Meristax versions, including the
schema-less Equimo 2.0-alpha archives and the pre-2.8 layouts that stored computed tables, are outside this contract,
and so are Equimo v1 archives and the removed v1 `load_model` API. The published checkpoints were converted to the
current format, without the older stored values (pre-2.8 computed tables and TabPFN's always-zero norm bias), and each
conversion was checked for exactly equal outputs.

Each Meristax release pins its published checkpoints in `meristax/_hub_manifest.json`: the `RhizomeResearch` Hugging
Face repository and subfolder, an immutable 40-character commit, and the SHA-256 of every file. Downloads are hashed in
full against the pinned digest, or, for other repositories, against the SHA-256 the Hub records, and are refused without
one. A cached file that no longer matches its pinned digest is downloaded again. `verify=` and `MERISTAX_VERIFY` choose
whether cached files are hashed again on each load (`strict`), trusted while their size and modification time match the
record written by their verified download (`fast`), or chosen by size (`auto`, the default: strict up to 1 GiB).
`expected_sha256` pins local and third-party files. `SentencePieceTokenizer` files follow the same rules.

## Supported environments

Core CI runs the complete suite on Python 3.12, 3.13, and 3.14, plus a lowest-direct-dependency environment on Python
3.12. Optional extras are tested on every supported Python version with upstream binary wheels. The authoritative
commands and job matrix are in `.gitlab-ci.yml`.
