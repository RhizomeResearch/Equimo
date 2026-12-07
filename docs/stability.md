# Equimo stability policy

Equimo follows Semantic Versioning beginning with 2.0.0. A stable release means the library contract is versioned; it
does not imply that every research model is suitable for production use.

## Stable public surface

The following are covered by the v2 compatibility contract:

- documented, non-underscore exports from `equimo.core`, `equimo.vision`, `equimo.language`, `equimo.audio`,
  `equimo.tabular`, `equimo.finetune`, `equimo.serialization`, and `equimo.conversion`;
- public constructor and call signatures, including keyword names;
- documented tensor shapes, axis conventions, output dtypes, explicit PRNG-key behavior, and Equinox PyTree structure;
- model-checkpoint format version 1, fine-tuning bundle schema version 1, and calibration format version 1;
- existing model archives uploaded for the Equimo 2.0 alpha series.

Backward-incompatible changes to that surface require a new major release. Features may be deprecated in a minor release
and removed in the next major release. Correctness, security, and data-loss fixes may change erroneous behavior in a
minor or patch release and will be called out in the changelog.

## Explicitly experimental surface

`equimo.catalog` is a bounded prototype and remains experimental until its coverage and descriptor contract are declared
stable. Its module and catalog documentation identify this exception. Private names beginning with an underscore,
maintainer scripts under `models/`, tests, generated reference artifacts, and repository-internal registries are not
public API.

The entire `equimo.timeseries` namespace is experimental in v2. Its public exports, constructor and call signatures,
tensor contract, and Equinox PyTree structure may change in a minor release while a checkpoint-faithful forecasting
adapter is developed. Such changes will be recorded in the changelog. Existing T0 archives remain covered by the
checkpoint integrity and loading commitments below; this exception applies to the Python and raw-array API around them.

Fused cuDNN attention, selected with `equimo.core.layers.with_attention_implementation` or `implementation="cudnn"`, is
experimental. Its supported dtypes, masks, and module coverage follow cuDNN and `jax.nn.dot_product_attention` and may
change in a minor release. The default `implementation="xla"` is stable.

SAM 3.1 is covered in two tiers. The image endpoints (`Sam3.features`, `encode_image`, `detect`, `predict_interactive`,
`decode_concepts`, `encode_concept`), the `sam31_text` model and `ClipBpeTokenizer` are stable. `TrackerState`,
`CommitPlan`, `propagate`, `associate`, `commit`, and the video driver and policy in `equimo.vision.models.sam3.video`
are experimental and may change in a minor release.

Optional integrations remain optional. Their public Equimo wrappers are stable, but the supported Python range may be
narrower when an upstream dependency does not publish wheels. Equimo documents and tests those exceptions explicitly.

## Checkpoint compatibility and integrity

New model archives contain a format/version marker, model class and structural signature, and SHA-256 weight digest.
Readers validate these fields before deserializing. Fine-tuning and calibration archives likewise validate their
manifest and serialized-array digest. All archive readers enforce member and size limits.

Compressed model saves are byte-identical for the same model, metadata, and Equimo/JAX/Equinox versions. The complete
archive digest identifies packaging; the embedded weight digest identifies Equinox's serialized parameter stream.
`inspect_checkpoint` validates local archives or directories without deserializing weights. Its `verified` flag covers
versioned metadata and parameter-stream integrity; model compatibility is additionally checked when a model is supplied.

Schema-less model and fine-tuning archives created during the 2.0 alpha series remain readable throughout the v2 release
line. Their internal checksum cannot be reconstructed, so readers identify that compatibility path. Public inspection
rejects them by default and returns an explicitly unverified result only when `allow_legacy=True`; `load_weights`
continues to read them with a warning. Equimo v1 archives and the removed v1 `load_model` API are outside this contract.

Before Equimo 2.8, RoPE and Swin position embeddings stored values that follow from their configuration, such as RoPE
frequencies, as PyTree leaves. They are now computed when used, which changes the structural signature of the affected
models; this is a correctness fix, since optimizers could change those values through weight decay. Model archives saved
before 2.8 remain readable throughout the v2 release line: `load_weights` recognizes the older layout and raises
`ValueError` if a stored value differs from the computed one by more than four machine epsilons of its dtype, while
`inspect_checkpoint` accepts the older signature without comparing values. Fine-tuning bundle and PMT hashes or digests
that covered those values are accepted when they match the older layout, but loading a bundle whose trained delta
changed one of them raises `FineTuneBundleError`.

Each Equimo release pins its built-in Hugging Face model repository to an immutable revision and embeds the Git LFS
SHA-256 of every uploaded archive. An explicit archive SHA-256 can also be supplied to `load_weights` for deployments
that maintain their own digest manifest. A remote archive must match a trusted digest: the explicit one, the pinned one,
or the SHA-256 the server sends as its ETag. With none of them, `load_weights` raises instead of downloading. A cached
archive that does not match the explicit or pinned digest is downloaded again; without either, it must match the
checksum file written by its verified download, and `load_weights` rejects a cached archive that has none. Archives from
repositories other than the built-in one are cached per repository. `SentencePieceTokenizer` files follow the same
rules.

## Supported environments

Core CI runs the complete suite on Python 3.12, 3.13, and 3.14, plus a lowest-direct-dependency environment on Python
3.12. Optional extras are tested on every supported Python version with upstream binary wheels. The authoritative
commands and job matrix are in `.gitlab-ci.yml`.
