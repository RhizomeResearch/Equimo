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
- Removed `LoRAPlusLabelConfig`; LoRA plans label the factors `lora_A_*` and `lora_B_*`, which optimizer LoRA+ rules
  match directly.
- Changed fine-tuning recipe defaults: `FourierFTConfig` targets `attention.qkv` and `attention.proj` (pass a `target`
  for models without attention tags), `lora_transformer_all_linear` leaves `head`-tagged linears unwrapped (to load full
  checkpoints adapted the earlier way, build the template with
  `apply_lora(model, LoRAConfig(rank=rank, alpha=alpha, target=TargetSpec(predicate=is_linear)), key=key)`), and
  `partial_ft_last_k_blocks` and `partial_unfreeze` train only the norms after the last block (use
  `TrainableSpec(mode="partial", depth_range=..., train_norm=True)` to train every norm).
- Made silent fine-tuning mistakes raise `ValueError`: `apply_scale_shift` with an `axis` that contradicts the layer's
  registered output axis (use `axis="channel"` or `ScaleShiftConfig.convnet()` on convolutions and 2-D norms), and
  `save_delta` with `base_model` when changed leaves are not selected by `spec` (pass the training `TrainableSpec` as
  `spec=`), and `save_delta` without `base_model` unless `spec` is the `TrainableSpec` or `FineTunePlan` the model was
  trained with and selects only the adapter parameters that `method` stores (pass `base_model=`, or
  `spec=TrainableSpec(mode="peft", method_name=..., train_head=False)` for an adapters-only delta; a `TargetSpec` is
  rejected, and so are trained prompts saved under `method="lora"`).
- Aligned feature readouts with the reference conventions: named `cls`, `mean_patch`, and `cls_patch_mean` pooling
  follows the model's prefix and prompt layout and reads normalized ViT and AST tokens, and `PromptedModel` reads out
  like VPT. `make_linear_probe` draws its default head from `normal(0.01)` with a zero bias, as DINOv2/v3 linear
  evaluation does. Retrain linear probes and heads fitted on earlier readouts.
- Restricted `build_model_variant(pretrained_variants=None)`, and so `pretrained=True`, to variants with a published
  archive.
- Rebuilt the non-pretrained AST factories (`ast_tiny_patch16_224`, `ast_small_patch16_224`, `ast_base_patch16_224`,
  `ast_base_patch16_384`) as the reference AST; checkpoints saved from them with the earlier defaults no longer load.
- Resampled `LearnedPosEmbed` tables at non-native sizes as each family's PyTorch reference does, removing the
  `interpolation` and `dim` keywords of `resample` and `__call__` (set `interpolation` on the module or
  `interpolate_mode` on `VisionTransformer`). The recorded `positional_configuration` of `vit_*`, `dinov2_*`, and
  `tips_*` encoders changes, so re-record PMT artifacts and feature caches made against them.
- Initialized random weights as each family's reference does: timm's `normal(0.02)` linears with zero biases for
  `VisionTransformer` (ViT, DINOv2, DINOv3, EUPE, LingBot-Vision, ViT-5) and AST blocks, the Flax recipe for SigLIP2,
  TIPS and `TextTransformerEncoder`, PyTorch's `nn.MultiheadAttention` defaults for `CausalTextTransformer`, std 0.02
  instead of unit-variance learned tokens and position tables, and untruncated `normal(0.02)` fine-tuning heads and
  TabPFN tokens. TIPS starts with a zero class position row and a layer scale of 1.0. Convolutional and hybrid backbones
  (ConvNeXt, IFormer, AttNet, LowFormer, ReduceFormer, FasterViT, MLLA, VSSD, MobileNetV3, SHViT), SAM 3.1, TabPFN and
  the PMT decoder follow their references' init too. Pretrained weights, PyTree structure and checkpoint signatures are
  unchanged; models trained from scratch start from a different point.
- Rebuilt `ReduceFormer` as the official backbone: its local MBConv runs on the attention output, and `residual=True`
  (now the default) adds the reference's identity shortcuts; pass `residual=False` for the earlier shortcut-free
  network.
- Fixed TabPFN's RMSNorm epsilon to the float32 machine epsilon TabPFN v3 uses, which moves pretrained outputs closer to
  upstream.
- Trained prompts against a frozen ViT or AST base in inference mode, as VPT does (`PromptConfig(base_mode="auto")`),
  with VPT's xavier-uniform prompt init on patch bases (`init="auto"`); pass `base_mode="caller"` and `init="normal"`
  for the earlier behavior. Training base biases alone (`mode="bias"`, `train_bias`, BitFit) keeps that inference base,
  as VPT's `prompt+bias` does; other base training switches to `"caller"`. A deep `PromptedModel` must hold one prompt
  per layer.
- Started `DEQBlock` solves from zeros in training as well as inference, as locuslab/deq does; pass
  `DEQ(fpi_z0_init="mixed")` or `DEQBlock(z0_init="mixed")` for the earlier noisy training start. `DEQ.readout` runs in
  the mode you pass and needs `inference=True` without a key.

The full compatibility contract is documented in the [stability policy](stability.md).
