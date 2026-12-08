# Serialization

`save_delta` writes a `FineTuneBundle` containing method metadata, architecture hash, schema version, target paths,
shapes, and method state. The `.eqft` file is a pickle-free LZ4-compressed archive containing JSON metadata and
Equinox-serialized array leaves.

```python
bundle = eqft.save_delta(model, "delta.eqft", method="lora")
loaded = eqft.load_delta(base_model, "delta.eqft")
```

Attach base-model lineage and the applied spec as metadata:

```python
bundle = eqft.save_delta(model, "delta.eqft", base_model=base_model, spec=spec)
```

Loading checks architecture hashes and target shapes. Incompatible bases raise a method-specific error. Bundles saved
before Equimo 2.8, whose architecture and base-checkpoint hashes also covered values Meristax now computes (RoPE
frequencies, coordinate tables), still load, unless their trained delta changed one of those values (for example through
weight decay in a full fine-tune): that raises `FineTuneBundleError`, and such bundles need `equimo<2.8`.

Use `save_finetune_bundle` and `load_finetune_bundle` when you already have a `FineTuneBundle`. Bundle metadata includes
parameter counts, dtype summary, target paths, a base checkpoint hash, mergeability, and optional user metadata.

An executable [`FeatureSpec`](feature_specs.md) can be stored with the delta:

```python
bundle = eqft.save_delta(
    model,
    "delta.eqft",
    method="lora",
    feature_spec=feature_spec,
)
```

The versioned feature-spec codec preserves preprocessing identity and rejects unknown fields or values instead of
silently changing extraction behavior.

Calibration artifact sets use a separate versioned format with the same pickle-free array encoding:

```python
eqft.save_calibration_artifacts("calibration.eqft", artifacts)
artifacts = eqft.load_calibration_artifacts("calibration.eqft")
```

Saving and loading validate logical IDs, statistic shapes, checkpoint hashes, data fingerprints, accumulation dtypes,
and reduction metadata. See [Calibration collectors](calibration_collectors.md) for the numerical contracts.

Supported delta methods: `lora`, `dora`, `adapter`, `prompt`, `prefix`, `scale_shift`, `ia3`, and `vera`.

Ordinary linear probes, spatial probes, and partially tuned backbones should be stored as full models with
`meristax.serialization.save_model`. Reconstruct the same wrapper before `load_weights` and pass an
`expected_model_config` that records the backbone constructor, executable feature specification, head dimensions and
initialization, output layout, base checkpoint digest, trainability report, and evaluated parameter view. The
[spatial linear probe guide](dense_probe.md) contains a complete configuration example.

All model, delta, and calibration readers accept `limits=` with an `meristax.serialization.CheckpointLimits` value. A
caller can set lower ceilings for archive bytes, metadata, members, tensor count and shape, and total array allocation.
Limits are checked before arrays are deserialized and also apply to cached archives. Defaults retain the existing
large-checkpoint byte ceilings. For example:

```python
from dataclasses import replace
from meristax.serialization import CheckpointLimits, load_weights

limits = replace(
    CheckpointLimits(),
    max_archive_bytes=1 << 30,
    max_member_bytes=1 << 30,
    max_expanded_bytes=1 << 30,
    max_total_array_bytes=1 << 30,
)
restored = load_weights(
    template,
    path=checkpoint_archive,
    expected_sha256=trusted_archive_sha256,
    expected_model_config=recorded_config,
    limits=limits,
)
```

Use an independently admitted archive or weights digest to establish content identity. Checkpoint integrity and model
compatibility do not grant permission to use a particular artifact. For local `.eqft` files, pass the same `limits`
value to `load_delta`, `load_finetune_bundle`, or `load_calibration_artifacts`.
