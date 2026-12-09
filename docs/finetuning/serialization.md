# Serialization

Fine-tuning produces two kinds of artifacts. A PEFT run (LoRA, DoRA, adapters, prompts, prefixes, scale/shift, IA3,
VeRA) is best stored as a small delta bundle that is applied to a base model at load time. Probes and full or partial
fine-tunes change base weights or add new heads, and are stored as complete models with `meristax.serialization`. Both
formats are pickle-free archives with bounded readers.

## Save and load a PEFT delta

`save_delta` writes a `FineTuneBundle` to an `.eqft` file: an LZ4-compressed tar holding `manifest.json` (method,
adapter config, architecture hash, target paths, lineage, metadata) and `arrays.eqx` (the trained arrays). `load_delta`
rebuilds the wrappers on a fresh base model and fills in the arrays.

```python
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm
from meristax.serialization import CheckpointLimits, load_weights, save_model

vit_config = dict(img_size=32, in_channels=3, dim=32, patch_size=8, num_heads=2, depths=[2], num_classes=10)
base_model = mxvm.VisionTransformer(**vit_config, key=jr.PRNGKey(0))
image = jr.normal(jr.PRNGKey(1), (3, 32, 32))  # one unbatched (C, H, W) image

spec = mxft.TrainableSpec(mode="peft", method_name="lora")
lora_model = mxft.apply_lora(base_model, mxft.LoRAConfig(rank=4, alpha=8.0), key=jr.PRNGKey(2))
# Stand-in for training: LoRA B starts at zero, so move it away from the identity.
lora_model = eqx.tree_at(
    lambda m: m.blocks[0].blocks[0].attn.qkv.lora_B, lora_model, replace_fn=lambda b: b + 0.01
)

bundle = mxft.save_delta(lora_model, "delta.eqft", base_model=base_model, spec=spec)
restored = mxft.load_delta(base_model, "delta.eqft")

assert jnp.allclose(restored(image, inference=True), lora_model(image, inference=True))
print(bundle.method, bundle.metadata["trainable_params"])
```

`method` defaults to `"lora"`; the supported delta methods are `lora`, `dora`, `adapter`, `prompt`, `prefix`,
`scale_shift`, `ia3`, and `vera`. `base_model` and `spec` also record lineage and metadata (parameter counts, dtype
summary, target paths, base-checkpoint hash, mergeability). `metadata["trainable_params"]` counts the trainable
parameters the bundle restores: the adapter parameters (not the frozen bases some methods store to rebuild the wrapper,
such as VeRA's random matrices or PiSSA's residual) plus every stored head, norm, bias, or base-weight difference.
`spec` selects which non-adapter leaves (head, norms, biases, trained base weights) are stored as differences from
`base_model`. Pass the `TrainableSpec` used for training, or the `FineTunePlan` prepared for this model, whose
`trainable_mask` already holds the leaves its tagger selected, so a custom tagger need not be passed again. Without
`spec`, only the adapter parameters and wrapper bases built with `train_base=True` are stored. A leaf that differs from
`base_model` but that `spec` does not select (for example a trained head saved without `spec`) makes `save_delta` raise
`ValueError` naming it, instead of writing a bundle that would drop it: pass the training spec, reset the leaf to its
base value to leave it out deliberately, or save the whole model with `save_model`.

Without `base_model`, nothing tells a trained head, norm, or bias from an untouched one, so the bundle can hold only
what `method` stores (its adapters; trained prompts need `method="prompt"`). `spec` must then be the `FineTunePlan` or
`TrainableSpec` used for training and select nothing else. `save_delta` raises `ValueError` without a spec, for a
`TargetSpec` (which does not record what was trained), for a wrapper built with `train_base=True`, and for a spec with a
non-PEFT mode, a truthy `train_head` (the default), `train_norm`, or `train_bias`, or a `target` that reaches past the
adapters. To store adapters only, declare it with
`spec=mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False)`.

Loading checks the architecture hash, the base-checkpoint hash, and target shapes, and raises `FineTuneBundleError` on a
mismatch:

```python
wider = mxvm.VisionTransformer(**{**vit_config, "dim": 48}, key=jr.PRNGKey(0))
try:
    mxft.load_delta(wider, "delta.eqft")
except mxft.FineTuneBundleError as error:
    print("rejected:", error)
```

Bundles saved before Equimo 2.8, whose hashes also covered values Meristax now computes (RoPE frequencies, coordinate
tables), still load, unless their trained delta changed one of those values (for example through weight decay in a full
fine-tune); such bundles raise `FineTuneBundleError` and need `equimo<2.8`. TabPFN bundles saved before Meristax 3.0
whose delta trained a norm bias, which TabPFN v3 does not have and 3.0 no longer stores, raise the same error and need
the version that saved them.

## Work with bundles directly

`load_finetune_bundle(path)` returns the `FineTuneBundle` without applying it, for inspection or re-saving;
`load_finetune_bundle(path, base_model)` applies it like `load_delta`. `save_finetune_bundle(path, bundle)` writes a
bundle you already hold:

```python
loaded_bundle = mxft.load_finetune_bundle("delta.eqft")
print(loaded_bundle.method, loaded_bundle.architecture_hash, loaded_bundle.lineage.base_checkpoint_hash)

mxft.save_finetune_bundle("delta-copy.eqft", loaded_bundle)
from_copy = mxft.load_finetune_bundle("delta-copy.eqft", base_model)
```

A bundle from `mxft.task_vector_bundle` keeps an Equinox module layout in its delta and cannot be saved this way; save
the merged model with `save_model` instead (see [model merging](model_merging.md)).

## Store the feature contract

Pass an executable [`FeatureSpec`](feature_specs.md) to `save_delta` to store how features are extracted with the delta.
Its `preprocessing_fingerprint`, when set, is bound into the bundle lineage and checked on load:

```python
feature_spec = mxft.FeatureSpec(
    endpoint="forward_features",
    output_layout="BNC",
    token_selection="cls",
    pooling=None,
)
bundle = mxft.save_delta(lora_model, "delta-with-spec.eqft", base_model=base_model, feature_spec=feature_spec)
assert mxft.load_finetune_bundle("delta-with-spec.eqft").feature_spec == feature_spec
```

The feature-spec codec is versioned and rejects unknown fields or values instead of silently changing extraction.

## Full-model checkpoints

Linear probes, spatial probes, and full or partially tuned backbones change base weights or add heads, so store them as
complete models with `meristax.serialization.save_model`. Rebuild the same architecture as a template before
`load_weights`, and pass `expected_model_config` so a checkpoint recorded for another configuration is rejected:

```python
checkpoint = save_model(Path("tuned_vit"), base_model, vit_config)  # appends .tar.lz4
template = mxvm.VisionTransformer(**vit_config, key=jr.PRNGKey(42))
tuned = load_weights(template, path=checkpoint, expected_model_config=vit_config)
```

Record everything the template depends on in the config: backbone constructor arguments, feature specification, head
dimensions and initialization, output layout, base-checkpoint digest, and trainability report. The
[spatial linear probe guide](dense_probe.md) has a complete example. See [checkpoints](../checkpoints.md) for the
format.

## Calibration artifacts

Calibration statistics use a separate versioned archive with the same pickle-free array encoding; see
[calibration collectors](calibration_collectors.md):

```python
state = mxft.initialize_calibration_collector(
    kind="input_covariance",
    logical_parameter_dims={"head.weight": 32},
    base_checkpoint_hash=bundle.lineage.base_checkpoint_hash,
    data_fingerprint="sha256:calibration-data",
)
state = mxft.update_calibration_collector(
    state, {"head.weight": jr.normal(jr.PRNGKey(3), (16, 32))}, sample_count=16
)
mxft.save_calibration_artifacts("calibration.eqft", mxft.finalize_calibration_collector(state))
artifacts = mxft.load_calibration_artifacts("calibration.eqft")
```

## Bound what a reader allocates

Model, delta, bundle, and calibration readers accept `limits=` with a `CheckpointLimits` value. Its ceilings cover
archive bytes, metadata, members, tensor count and shape, and total array allocation, and are checked before arrays are
deserialized. The defaults allow large checkpoints; lower them for untrusted files:

```python
limits = replace(
    CheckpointLimits(),
    max_archive_bytes=1 << 20,
    max_member_bytes=1 << 20,
    max_expanded_bytes=1 << 20,
    max_total_array_bytes=1 << 20,
)
restored = mxft.load_delta(base_model, "delta.eqft", limits=limits)
tuned = load_weights(template, path=checkpoint, expected_model_config=vit_config, limits=limits)

try:
    mxft.load_delta(base_model, "delta.eqft", limits=replace(limits, max_total_array_bytes=16))
except mxft.FineTuneBundleError as error:
    print("rejected:", error)
```

Limits protect the reader; they do not establish where an archive came from. Check an independently obtained digest
(`load_weights(..., expected_sha256=...)`) before trusting a checkpoint's contents.
