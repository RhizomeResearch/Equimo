# Checkpoints

`meristax.serialization` saves Equinox models to deterministic archives, inspects them without loading weights, and
loads them back into a model template with digest and structure checks. Use it to checkpoint your own models, to restore
weights into a model you built yourself, and to verify that an archive is the one you expect. Pretrained factories use
the same loader; [pretrained models](pretrained.md) covers identifiers, the repository, and the cache.

## Save a Model

`save_model(path, model, model_config, torch_hub_cfg=None, timm_cfg=None, compression=True)` writes the model's array
leaves with `eqx.tree_serialise_leaves` together with a `metadata.json`. With `compression=True` (the default) it writes
an LZ4-compressed tar archive and appends `.tar.lz4` to the name when missing; with `compression=False` it writes a
directory holding the same two files. It returns the exact path written.

```python
import hashlib
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr

import meristax.vision.models as mxvm
from meristax.serialization import (
    CheckpointLimits,
    inspect_checkpoint,
    load_weights,
    save_model,
)

config = {
    "img_size": 32,
    "in_channels": 3,
    "dim": 32,
    "patch_size": 8,
    "num_heads": [2],
    "depths": [1],
    "num_classes": 10,
}
model = mxvm.VisionTransformer(**config, key=jr.PRNGKey(0))

archive = save_model(Path("tiny_vit"), model, model_config=config)
directory = save_model(Path("tiny_vit_dir"), model, model_config=config, compression=False)
print(archive, directory)  # tiny_vit.tar.lz4 tiny_vit_dir
```

`save_model`, `inspect_checkpoint`, and `load_weights` accept a `str` or any `os.PathLike` path; `save_model` returns a
`Path`. `model_config` is recorded in the metadata so the checkpoint documents how to rebuild its model, and it can be
checked at load time (below); it must be JSON-serializable. Loading never reads it to construct anything: you always
provide the model. `torch_hub_cfg` and `timm_cfg` are free-form provenance fields; Meristax's conversion scripts store
the upstream source, revision, and parity measurements there.

Saving preserves dtypes: a `bfloat16` model is stored and reloaded as `bfloat16`. Writes are atomic, through a temporary
file or directory renamed into place.

### Deterministic archives

Compressed saves of the same model and metadata with the same Meristax, JAX, and Equinox versions are byte-identical:
the archive uses canonical JSON, fixed tar member metadata, and fixed LZ4 frame options. The archive's SHA-256 therefore
identifies the checkpoint, and `weights_sha256` (below) identifies the parameter stream inside it.

```python
again = save_model(Path("tiny_vit_again"), model, model_config=config)
assert again.read_bytes() == archive.read_bytes()
archive_sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
```

## Inspect a Checkpoint

`inspect_checkpoint(path, *, model=None, allow_legacy=False, expected_weights_sha256=None, expected_model_config=None, limits=None)`
validates a local archive or directory without deserializing its weights and returns a frozen `CheckpointInfo`. It never
downloads. For an archive it extracts to a sibling `<archive>.extracted/` directory, which later loads reuse.

```python
info = inspect_checkpoint(archive, model=model)
assert info.verified and not info.legacy
print(info.format, info.format_version)  # meristax.model.checkpoint 1
print(info.model_class)  # meristax.vision.models.vit.VisionTransformer
print(info.weights_sha256, info.meristax_version)
```

| Field                      | Meaning                                                                             |
| -------------------------- | ----------------------------------------------------------------------------------- |
| `path`                     | The path you passed, as a `Path`                                                    |
| `format`, `format_version` | `meristax.model.checkpoint` version 1 (or the legacy Equimo format, below)          |
| `weights_sha256`           | SHA-256 of the serialized parameter stream (`weights.eqx`), not of the archive file |
| `model_class`              | Module path and qualified name of the saved model's class                           |
| `model_signature`          | `sha256:` digest of the array key paths and shapes                                  |
| `meristax_version`         | Meristax version that wrote the checkpoint                                          |
| `verified`                 | The versioned metadata and the parameter digest were validated                      |
| `legacy`                   | The checkpoint is a schema-less v2-alpha archive (only with `allow_legacy=True`)    |

Passing `model=` also checks that the template's class and array-leaf structure match the checkpoint; without it, only
the checkpoint's internal consistency is checked.

## Load Weights

`load_weights(model, identifier=None, path=None, ...)` deserializes a checkpoint into `model`, a template with the same
class and array shapes, typically built from the same configuration with any key. Give exactly one of `identifier` (a
published checkpoint, downloaded and cached) or `path` (a local archive or directory).

```python
template = mxvm.VisionTransformer(**config, key=jr.PRNGKey(1))
restored = load_weights(template, path=archive)

image = jr.normal(jr.PRNGKey(2), (3, 32, 32))
assert jnp.allclose(restored(image, inference=True), model(image, inference=True))

from_directory = load_weights(template, path=directory)
```

The checkpoint's class and structure are validated against the template before any array is read, and each stored array
must match the template leaf's shape and dtype. The returned model is the template with the stored arrays and
`eqx.nn.inference_mode(model, inference_mode)` applied; `inference_mode=True` is the default, so pass
`inference_mode=False` when you resume training with layers that read their own `inference` field.

Constructor parameters that are not stored as arrays come from the template, so build it with the options you want:

```python
wide_inputs = mxvm.VisionTransformer(**config, dynamic_img_size=True, key=jr.PRNGKey(1))
wide_inputs = load_weights(wide_inputs, path=archive)
print(wide_inputs(jr.normal(jr.PRNGKey(3), (3, 48, 48)), inference=True).shape)  # (10,)
```

Published checkpoints load the same way by identifier:

```python docs-test:network
import meristax.vision.models as mxvm
from meristax.serialization import load_weights

model = mxvm.siglip2_vitb16_256(pretrained=False, dynamic_img_size=True)
model = load_weights(model, identifier="siglip2_vitb16_256")
```

### Expected digests and configuration

Three optional arguments pin what a load accepts; each mismatch raises `ValueError` before the weights are returned:

| Argument                  | Checks                                                                                                 |
| ------------------------- | ------------------------------------------------------------------------------------------------------ |
| `expected_sha256`         | SHA-256 of the complete `.tar.lz4` archive, local or downloaded; not valid for directories             |
| `expected_weights_sha256` | SHA-256 of `weights.eqx` (`CheckpointInfo.weights_sha256`), for archives and directories               |
| `expected_model_config`   | Exact equality with the recorded `model_config`, compared as JSON (key order ignored, tuples as lists) |

```python
verified = load_weights(
    template,
    path=archive,
    expected_sha256=archive_sha256,
    expected_weights_sha256=info.weights_sha256,
    expected_model_config=config,
)

try:
    load_weights(template, path=archive, expected_model_config=config | {"num_classes": 5})
except ValueError as error:
    print(error)
```

`inspect_checkpoint` accepts `expected_weights_sha256` and `expected_model_config` too. `expected_model_config` checks
the recorded configuration, not the template: build the template from the same configuration you pass.

### Resource limits

`CheckpointLimits` bounds what a reader may consume: archive and metadata bytes, member count and size, expanded bytes,
tensor count, header size, rank, dimensions, per-tensor bytes, and total array bytes. Every field must be a positive
`int`; the defaults allow checkpoints up to about 64 GiB. Tensor headers are checked against the limits and the template
before any array is allocated. Pass tighter limits when loading checkpoints from sources you do not control:

```python
limits = CheckpointLimits(max_archive_bytes=16 * 2**20, max_total_array_bytes=64 * 2**20)
model = load_weights(template, path=archive, limits=limits)

try:
    load_weights(template, path=archive, limits=CheckpointLimits(max_tensor_bytes=1024))
except ValueError as error:
    print(error)  # Checkpoint tensor allocation exceeds its limit.
```

`load_weights`, `inspect_checkpoint`, and `download` all accept `limits=`.

## Download Archives

`download(identifier, repository, timeout=60, expected_sha256=None, *, limits=None)` fetches
`{repository}/{prefix}/{identifier}.tar.lz4` into `~/.cache/meristax/` and returns the cached archive path, without
extracting or loading it. `load_weights(identifier=...)` calls it for you.

```python docs-test:network
from meristax.serialization import DEFAULT_REPOSITORY_URL, download, inspect_checkpoint

archive = download("dinov2_vits14_reg", DEFAULT_REPOSITORY_URL)
# The published archives predate versioned metadata; see "Legacy Archives" below.
info = inspect_checkpoint(archive, allow_legacy=True)
print(info.legacy, info.weights_sha256)
```

The archive must match a trusted SHA-256: `expected_sha256` if given, else the digest pinned in Meristax for the default
repository, else the SHA-256 the server reports as an ETag. With none of the three the download is refused. For a
repository of your own, pass `repository=` (to `download` or `load_weights`) and `expected_sha256=`. The cache layout is
described in [pretrained models](pretrained.md#repository-digest-pinning-and-cache).

## Legacy Archives

Meristax 3 writes `meristax.model.checkpoint` archives and reads two older forms:

- Versioned Equimo 2.x archives (`equimo.model.checkpoint`). Their recorded `equimo.<module>` class paths are matched
  against the corresponding `meristax.<module>` classes, so local Equimo checkpoints and the published archives load
  without conversion.
- Schema-less archives from the Equimo 2.0 alpha series. `load_weights` accepts them and emits a `RuntimeWarning` when
  neither the weights nor the archive digest could be verified (pass `expected_weights_sha256` or `expected_sha256` to
  verify them). `inspect_checkpoint` rejects them unless `allow_legacy=True`, and then returns `legacy=True`,
  `verified=False`, with a computed but unverified `weights_sha256`.

Checkpoints written before Equimo 2.8 also stored values that modules now compute from configuration, such as RoPE
frequencies. `load_weights` detects that layout, checks each stored value against the computed one, and drops it; saving
the loaded model again writes the current layout. TabPFN checkpoints from earlier Meristax versions, the published
archives included, likewise store an always-zero norm `bias` that TabPFN v3 lacks: `load_weights` drops it, and raises
`ValueError` when a stored bias is nonzero.

Equimo 1.x archives and the removed metadata-driven `load_model` API are not supported.

## Trust Model

Loading a checkpoint never executes code from it:

- Archives hold exactly `metadata.json` and `weights.eqx`. Unexpected, duplicate, non-file, oversized, and truncated
  members are rejected. Arrays are read as NumPy headers and raw data into your template, never unpickled; object,
  structured, and other non-numeric dtypes are rejected.
- The template decides what is loaded. Class, structure, and every tensor's shape and dtype must match before data is
  read, within the `CheckpointLimits` in force.
- The bytes extracted are the bytes verified. A trusted archive digest (supplied, pinned, or verified at download) must
  match before an extraction is used, and the weights are staged and re-hashed during loading.
- Downloads always verify TLS certificates and require a trusted digest, and identifiers are restricted to letters,
  digits, `_`, and `-`, so they cannot escape the repository or cache directory.

What these checks cannot tell you is whether an archive is the one you meant to load. Supply `expected_sha256` or
`expected_weights_sha256` from a source you trust when the archive comes from elsewhere. `inspect_checkpoint` does not
compare the older stored values that `load_weights` checks, so it can accept a checkpoint that `load_weights` rejects.

## Fine-Tuning Deltas and Bundles

`meristax.finetune` saves PEFT deltas and fine-tuning bundles in a separate pickle-free format (`save_delta`,
`load_delta`, `save_finetune_bundle`) that records the base-model lineage; see
[fine-tuning serialization](finetuning/serialization.md). Use `save_model` for complete models, including merged
fine-tuned models.
