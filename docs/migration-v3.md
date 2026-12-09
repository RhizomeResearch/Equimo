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

## Pretrained weights, cache, and environment variables

- **Pretrained weights:** checkpoints are published under the Hugging Face organization
  [`RhizomeResearch`](https://huggingface.co/RhizomeResearch), one repository per variant (SAM 3.1 and TIPS keep their
  components in subfolders), instead of the single `poiretclement/equimo` repository. Factory names and identifiers are
  unchanged: `dinov2_vits14_reg(pretrained=True)` loads `RhizomeResearch/dinov2-vits14-reg` at the commit the release
  pins. `poiretclement/equimo` stays frozen for `equimo==2.x`.
- **Cache directory:** checkpoints and the TIPS tokenizer are downloaded into the Hugging Face cache
  (`~/.cache/huggingface/hub`, or `HF_HOME`), so `HF_HUB_OFFLINE`, `HF_TOKEN` and `HF_ENDPOINT` apply. Only
  `SentencePieceTokenizer(url=...)` downloads still cache under `~/.cache/meristax/tokenizers/`. The archives cached
  under `~/.cache/equimo/` and `~/.cache/meristax/` are no longer read and can be deleted.
- **Environment variables:** replace the `EQUIMO_` prefix with `MERISTAX_` (for example
  `MERISTAX_REQUIRE_REFERENCE_CACHE` and `MERISTAX_TEST_OPTIONAL_EXTRA`). `MERISTAX_VERIFY` (`auto`, `fast`, `strict`)
  chooses how cached checkpoints are re-checked on load.

## Checkpoints and fine-tuning bundles

- **Breaking: checkpoint format.** `save_model` writes a checkpoint directory: `config.json` (format
  `meristax.checkpoint`, the registered `architecture`, `model_config`, `provenance`) beside `model.safetensors` (or 4
  GiB shards with an index) and, for stateful models, `state.safetensors`. Tensors are named by their PyTree path, so
  loading matches leaves by name. The `.tar.lz4` archives of Equimo and earlier Meristax versions (`metadata.json` with
  a positional `weights.eqx`, including schema-less 2.0-alpha archives) are no longer read. The published checkpoints
  were converted for you; load your own archives with the release that wrote them, or save again with Meristax 3.
- **Breaking: serialization API.**
  - `save_model(path, model, model_config, *, state=None, variant=None, provenance=None, input_spec=None, max_shard_bytes=...)`
    replaces `torch_hub_cfg=`, `timm_cfg=` and `compression=`; `path` is used exactly, without a `.tar.lz4` suffix, and
    must be new, empty, or an earlier checkpoint.
  - `load_weights(model, source=None, *, path=None, ...)` replaces `identifier=` with `source` (a published variant, a
    Hub `org/name` repository, or a local directory) and adds `dtype=`, `device=`, `strict=`, `ignore_mismatched_head=`,
    `state=`, `ignore_state=` and `verify=`. `expected_weights_sha256` is replaced by `expected_sha256` keyed by file
    name.
  - `inspect_checkpoint` no longer takes `allow_legacy=` or `expected_weights_sha256=`; `CheckpointInfo` reports
    `architecture`, `modality`, `variant`, `model_config`, `has_state`, `model_signature`, `weight_files` and
    `total_weight_bytes`.
  - Removed `meristax.serialization.download`, `DEFAULT_REPOSITORY_URL` and `DEFAULT_REPOSITORY_REVISION`, and the
    `CheckpointLimits` archive and NPY-header fields (`max_archive_bytes`, `max_expanded_bytes`, `max_member_count`,
    `max_member_bytes`, `max_tensor_header_bytes`); use `max_file_bytes` and `max_shard_count`.
  - New: `meristax.from_pretrained` and `from_pretrained_with_state` build a model from a checkpoint's `config.json`,
    and `push_to_hub` uploads one. See [checkpoints](checkpoints.md).
- **Breaking: fine-tuning bundles and calibration artifacts (`meristax.finetune`)** are directories too:
  `adapter_config.json` (format `meristax.finetune.bundle`) beside `adapter_model.safetensors` and, for stateful models,
  `state.safetensors`; calibration artifacts are `calibration.json` beside `calibration.safetensors`. `.eqft` archives
  are no longer read. `push_bundle_to_hub` uploads a bundle. Parameter tag metadata keys and auxiliary-loss registry
  keys use the `meristax.` prefix (`meristax.tags`, `meristax.adalora_orthogonality_loss`,
  `meristax.delta_attention_loss`).

## Other breaking changes in 3.0.0

Beyond the rename, 3.0.0 includes the breaking API and behavioral changes accumulated since `2.8.1` (see
[CHANGELOG.md](../CHANGELOG.md) for the complete list):

- Removed `VisionParcae` and its presets/registry entry.
- Aligned `LowFormer` and its `b0`–`b3` presets with the official architecture (earlier `LowFormer` checkpoints do not
  load).
- Enforced PRNG keys when training with active dropout in LoRA/DoRA wrappers, fine-tuning heads installed via
  `replace_head`, and SAM 3 endpoints; `set_dropout_rate` and `disable_dropout` also apply to fine-tuning modules.
- Required a trusted SHA-256 digest for every download: the digest the release pins for published checkpoints and the
  TIPS tokenizer, the SHA-256 the Hub records for other repositories, and `expected_sha256` or the server's SHA-256 ETag
  for `SentencePieceTokenizer(url=...)`. `SentencePieceTokenizer` takes exactly one of `identifier=`, `url=` or `path=`;
  its `repository=` argument and `meristax.language.tokenizers.DEFAULT_TOKENIZER_REPOSITORY` are removed.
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
  like VPT. `make_linear_probe` and `vision.make_dense_probe` draw their default head from `normal(0.01)` with a zero
  bias, as DINOv2/v3 linear evaluation and linear segmentation heads do. A ViT-5 feature dict is pooled in the model
  order, and a pool module whose `num_suffix_tokens` differs from the model's registers raises `ValueError`. Retrain
  linear probes and heads fitted on earlier readouts.
- Removed `build_model_variant(pretrained_variants=...)`: `pretrained=True` is accepted exactly for the variants the
  release manifest publishes, and fails for others before anything is built or downloaded. Pretrained factories trace
  the model instead of initializing it and accept `dtype=`, `device=`, `verify=`, `revision=`, `limits=` and
  `ignore_mismatched_head=`.
- Rebuilt the non-pretrained AST factories (`ast_tiny_patch16_224`, `ast_small_patch16_224`, `ast_base_patch16_224`,
  `ast_base_patch16_384`) as the reference AST; checkpoints saved from them with the earlier defaults no longer load.
- Rebuilt `Vssd` and its `Mamba2Mixer` as the official VSSD (YuHengsss/VSSD `c10de2f`): a depthwise 3x3 `Conv2d` over a
  square token grid (odd `d_conv` only), `d_state=64`, positive `dt * exp(A_log)` token weights, one state shared by all
  heads (also with `n_groups > 1`), `norm(y) * z` gating, no qkv bias in the attention stage, and exact GELU.
  `meristax.core.ops.non_causal_linear_attn` no longer takes `n_groups`. `PatchMerging` ends with a 1x1 convolution and
  a norm, as in MLLA and VSSD. Checkpoints of `Vssd`, `Mlla` and `PartialFormer` saved before this release no longer
  load, including `Mlla` checkpoints from before 2.8.
- Rebuilt `MobileNetv3` as torchvision's MobileNetV3 and `SHViT` as the official SHViT. MobileNetV3 has a new
  `layers_config` row format, a last convolution, a two-layer classifier whose hidden `pre_logits` layer is not
  head-tagged, and dropout 0.2. SHViT has 2x FFNs, a qkv norm, depthwise patch merging, ReLU downsampler FFNs, bias-free
  convolutions, downsampling at the start of each later stage, and no head norm without classes; with classes its head
  norm stays at the untagged path `norm`. Checkpoints saved from either no longer load, and MobileNetV3 `features` now
  have 576 (small) or 960 (large) channels.
- Aligned `FasterViT` and `HATBlock` with the official implementation (NVlabs/FasterViT 22154cc): `HATBlock.__call__`
  takes every window of one image (`[windows, window_size**2, dim]`) with window-ordered carrier tokens and drops
  `hat_ls3`, and FasterViT stages downsample with `LayerNorm2d` and a bias-free stride-2 convolution (earlier
  `FasterViT` checkpoints do not load). The `PosEmbMLPSwinv1D`/`PosEmbMLPSwinv2D` coordinates follow the reference, so
  checkpoints from before 2.8 that stored those tables (standalone `WindowedAttention` or `HATBlock`) no longer load.
- Aligned `AttNet` with the official implementation (price112/Attentive-Convolution ffbc46d): the `ATConvBlock` GLU is
  sized `int(2 * hidden / 3)` without rounding to a multiple of 32, the stem runs `act_layer` (now exact GELU by
  default) between its two strided convolutions, and the second stem convolution and norm move from
  `blocks[0].downsample.downsampler.layers[2]`/`[3]` to `[3]`/`[4]`. `AttNet` checkpoints saved before this release no
  longer load.
- Changed activation defaults to the references': `PartialFormer` and `PartialFormerBlock` use exact GELU (previously
  tanh GELU and SiLU), and `Mlla` and `MllaBlock` use exact GELU for `act_layer`, which now applies only to the MLP
  while the attention branch is gated by a fixed SiLU, as in MLLA. `Mlla` and `Vssd` raise `TypeError` on unknown
  keyword arguments instead of ignoring them.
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
  the PMT decoder follow their references' init too. The init change alone leaves pretrained weights, PyTree structure
  and checkpoint signatures unchanged, and models trained from scratch start from a different point; see the
  architecture rebuilds above for the families whose structure changed.
- Rebuilt `ReduceFormer` as the official backbone: its local MBConv runs on the attention output, and `residual=True`
  (now the default) adds the reference's identity shortcuts; pass `residual=False` for the earlier shortcut-free
  network.
- Fixed TabPFN's RMSNorm epsilon to the float32 machine epsilon TabPFN v3 uses, which moves pretrained outputs closer to
  upstream.
- TabPFN norms are weight-only `TabularRMSNorm` (`norm_layer="tabularrmsnorm"`), matching TabPFN v3's `nn.RMSNorm`. The
  published TabPFN checkpoints were converted without the old always-zero bias; checkpoints and bundles that store it no
  longer load, and scale/shift adapters on these norms cannot be merged with a nonzero shift.
- Gave the PMT decoder its own theta-100 DINOv3 patch RoPE for encoders whose RoPE is not DINOv3's (or that have none),
  as the reference does; DINOv3, EUPE and LingBot-Vision encoders are unchanged. PMT artifacts saved while the decoder
  reused another encoder's RoPE no longer load.
- Trained prompts against a frozen ViT or AST base in inference mode, as VPT does (`PromptConfig(base_mode="auto")`),
  with VPT's xavier-uniform prompt init on patch bases (`init="auto"`); pass `base_mode="caller"` and `init="normal"`
  for the earlier behavior. Partial base training (biases, norms, `head_plus_norm`, the last blocks) keeps that
  inference base, as VPT does; only a plan that trains the whole base (`TrainableSpec(mode="full")`, `full_ft_llrd`)
  switches to `"caller"`. Pass `base_mode="caller"` to keep the earlier dropout and drop-path for partial plans. A deep
  `PromptedModel` must hold one prompt per layer.
- Started `DEQBlock` solves from zeros in training as well as inference, as locuslab/deq does; pass
  `DEQ(fpi_z0_init="mixed")` or `DEQBlock(z0_init="mixed")` for the earlier noisy training start. `DEQ.readout` runs in
  the mode you pass and needs `inference=True` without a key.

The full compatibility contract is documented in the [stability policy](stability.md).
