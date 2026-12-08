# Migrating from Equimo 2.x to Meristax 3.0

Equimo has been renamed to **Meristax** (`meristax`, from *meristem*—a plant's reservoir of undifferentiated stem
cells), beginning with release **3.0.0**. `Equimo 2.8.2` is the final release published under the `Equimo` PyPI package
and emits a `FutureWarning` on import.

## Package installation

Replace `equimo` with `meristax` in your environment and dependency declarations:

```bash
pip uninstall equimo
pip install meristax
```

Optional extras keep the same names under the new distribution:

```bash
pip install "meristax[extras]"
pip install "meristax[audio]"
pip install "meristax[language]"
pip install "meristax[clip]"
pip install "meristax[torch]"
```

## Import paths

Every top-level import moves from `equimo` to `meristax` without changing the modality subpackage layout introduced in
v2:

| Equimo 2.x import      | Meristax 3.0 import      |
| ---------------------- | ------------------------ |
| `equimo`               | `meristax`               |
| `equimo.core`          | `meristax.core`          |
| `equimo.vision`        | `meristax.vision`        |
| `equimo.language`      | `meristax.language`      |
| `equimo.audio`         | `meristax.audio`         |
| `equimo.tabular`       | `meristax.tabular`       |
| `equimo.timeseries`    | `meristax.timeseries`    |
| `equimo.finetune`      | `meristax.finetune`      |
| `equimo.serialization` | `meristax.serialization` |
| `equimo.registry`      | `meristax.registry`      |
| `equimo.catalog`       | `meristax.catalog`       |
| `equimo.conversion`    | `meristax.conversion`    |

There is no compatibility shim under `equimo` inside `meristax`. In practice, the rename is a prefix substitution:

| Equimo 2.x                             | Meristax 3.0                             |
| -------------------------------------- | ---------------------------------------- |
| `import equimo.vision.models as vm`    | `import meristax.vision.models as vm`    |
| `from equimo.core.layers import ...`   | `from meristax.core.layers import ...`   |
| `from equimo.serialization import ...` | `from meristax.serialization import ...` |
| `from equimo.finetune import ...`      | `from meristax.finetune import ...`      |

Code still on the Equimo 1.x top-level entry points (removed in 2.0) maps as follows; the
[v2 migration guide](migration-v2.md) covers that upgrade in detail:

| Equimo 1.x                                 | Meristax 3.0                                                                                                  |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------- |
| `from equimo.models import ...`            | `from meristax.vision.models import ...`                                                                      |
| `from equimo.layers import ...`            | `from meristax.vision.layers import ...` for vision layers, `from meristax.core.layers import ...` for shared |
| `from equimo.io import save_model`         | `from meristax.serialization import save_model`                                                               |
| `from equimo.io import load_image`         | `from meristax.vision.io import load_image`                                                                   |
| `from equimo.experimental.text import ...` | `from meristax.language import SentencePieceTokenizer`                                                        |

## Cache directory and environment variables

- **Cache directory:** Pretrained archives and tokenizers now cache under `~/.cache/meristax/` (previously
  `~/.cache/equimo/`).
- **Environment variables:** Replace the `EQUIMO_` prefix with `MERISTAX_` (for example,
  `MERISTAX_REQUIRE_REFERENCE_CACHE`, `MERISTAX_TEST_OPTIONAL_EXTRA`, `MERISTAX_LINGBOT_ARCHIVE_DIR`, and
  `MERISTAX_DINOV3_RESUME`).

## Checkpoints and fine-tuning bundles

- **Model checkpoints (`meristax.serialization`):**
  - `save_model` now writes `"format": "meristax.model.checkpoint"`, `"meristax_version"`, and `"meristax.*"`
    `model_class` entries.
  - `CheckpointInfo.equimo_version` is renamed to `CheckpointInfo.meristax_version`.
  - `inspect_checkpoint` and `load_weights` continue to accept existing versioned `"equimo.model.checkpoint"` archives
    (mapping `"equimo.<subpath>"` to `"meristax.<subpath>"`) as well as schema-less v2-alpha archives, so existing
    pretrained checkpoints from `poiretclement/equimo` and local Equimo 2.x checkpoints remain readable.
- **Fine-tuning bundles and calibration artifacts (`meristax.finetune.serialization`):**
  - Bundles now use `"format": "meristax.finetune.bundle"`, `"calibration": "meristax.finetune.calibration"`,
    `FineTuneBundle.meristax_version`, and `meristax_source_revision` metadata.
  - Parameter tag metadata keys and auxiliary-loss registry keys now use the `meristax.` prefix (`meristax.tags`,
    `meristax.adalora_orthogonality_loss`, `meristax.delta_attention_loss`).

## Other breaking changes in 3.0.0

Beyond the rename, 3.0.0 includes the breaking API and behavioral changes accumulated since `2.8.1` (see
[CHANGELOG.md](../CHANGELOG.md) for the complete list):

- Removed `VisionParcae` and its presets/registry entry.
- Aligned `LowFormer` and its `b0`–`b3` presets with the official architecture (earlier `LowFormer` checkpoints do not
  load).
- Enforced PRNG keys when training with active dropout in LoRA/DoRA wrappers, fine-tuning heads installed via
  `replace_head`, and SAM 3 endpoints; `set_dropout_rate` and `disable_dropout` also apply to fine-tuning modules.
- Required a trusted SHA-256 digest (pinned digest, explicit `expected_sha256`, or server SHA-256 ETag) for remote
  archive and `SentencePieceTokenizer` downloads.
- Updated custom `Attention._project_qkv`, `TabPFN` label embedding/decoder hooks, `HeadPlusNormConfig.trainable_spec`,
  and empty-target PEFT validation.

The full compatibility contract is documented in the [stability policy](stability.md).
