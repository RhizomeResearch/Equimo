# Pretrained Models

Meristax publishes converted weights for vision, language, audio, tabular, and time-series models. This page lists every
pinned checkpoint identifier with the factory that loads it and its license, then explains how loading works: the
Hugging Face repository, digest pinning, the local cache, tokenizer files, and the experimental model catalog. Use it to
find the right factory for a checkpoint, or to load weights that have no factory.

## Licenses

Pretrained weights are not covered by Meristax's MIT/Apache-2.0 source license. Each family keeps its upstream terms,
and several are non-commercial (ConvNeXt V2, EUPE) or carry use restrictions (DINOv3, SAM, TabPFN-3). Before using any
checkpoint, review the [pretrained-model license index](../LICENSES/pretrained/README.md). It links the current upstream
terms, attribution notices, and the date each bundled snapshot was last checked. Upstream licenses can change, so the
copies in this repository may be outdated; always check the latest upstream version, and report stale terms as an issue
or pull request.

## Load a Checkpoint

Every identifier below except the TIPS text encoders has a factory function of the same name. Pass `pretrained=True`:

```python docs-test:network
import meristax.vision.models as mxvm

backbone = mxvm.dinov2_vits14_reg(pretrained=True)
classifier = mxvm.convnext_atto(pretrained=True)

# Tagged ConvNeXt factories select their checkpoint's architecture and class count.
fcmae_backbone = mxvm.convnextv2_atto_fcmae(pretrained=True)
```

A factory builds the model from its registered configuration, then calls
`meristax.serialization.load_weights(model, identifier=...)`. Keyword overrides are applied before loading, so overrides
that keep parameter shapes (for example `dynamic_img_size=True` on a ViT) work with `pretrained=True`, while overrides
that change shapes fail when the checkpoint is checked against the model. The SAM 3.1, `sam31_text`, and T0 factories
reject every override when `pretrained=True`. `pretrained=True` on a variant without published weights fails: the
ConvNeXt, AST, and T0 factories raise `ValueError` before downloading, and the others fail at download.

Loading returns the model in inference mode (`eqx.nn.inference_mode(model, True)`); pass `inference_mode=False` to the
factory to keep training defaults for layers that read their own `inference` field. The
[getting-started guide](getting-started.md#load-pretrained-weights) explains how this interacts with the `inference`
call argument.

The modality guides show each family in use: [vision](vision.md), [SAM 3.1](sam3.md), [language](language.md),
[audio](audio.md), [tabular](tabular.md), [time series](timeseries.md).

## Checkpoint Identifiers

Each table lists the identifiers of one family. The factory has the same name as the identifier and lives in the
namespace given above the table.

### DINOv2

Vision, `meristax.vision.models` (`VisionTransformer`), [Apache 2.0](../LICENSES/pretrained/dinov2-Apache-2.0.txt).
[Paper](https://arxiv.org/abs/2304.07193).

| Identifier          | Description                            |
| ------------------- | -------------------------------------- |
| `dinov2_vitb14`     | DINOv2 ViT-B/14 (no register tokens)   |
| `dinov2_vitb14_reg` | DINOv2 ViT-B/14 with 4 register tokens |
| `dinov2_vitg14`     | DINOv2 ViT-g/14 (no register tokens)   |
| `dinov2_vitg14_reg` | DINOv2 ViT-g/14 with 4 register tokens |
| `dinov2_vitl14`     | DINOv2 ViT-L/14 (no register tokens)   |
| `dinov2_vitl14_reg` | DINOv2 ViT-L/14 with 4 register tokens |
| `dinov2_vits14`     | DINOv2 ViT-S/14 (no register tokens)   |
| `dinov2_vits14_reg` | DINOv2 ViT-S/14 with 4 register tokens |

### DINOv3

Vision, `meristax.vision.models` (`VisionTransformer` and `ConvNeXt`),
[DINOv3 License](../LICENSES/pretrained/dinov3-License.md). [Paper](https://arxiv.org/abs/2508.10104).

| Identifier                                | Description                                                                   |
| ----------------------------------------- | ----------------------------------------------------------------------------- |
| `dinov3_convnext_base_pretrain_lvd1689m`  | DINOv3 ConvNeXt-Base (LVD-1689M pretrained backbone, no classification head)  |
| `dinov3_convnext_large_pretrain_lvd1689m` | DINOv3 ConvNeXt-Large (LVD-1689M pretrained backbone, no classification head) |
| `dinov3_convnext_small_pretrain_lvd1689m` | DINOv3 ConvNeXt-Small (LVD-1689M pretrained backbone, no classification head) |
| `dinov3_convnext_tiny_pretrain_lvd1689m`  | DINOv3 ConvNeXt-Tiny (LVD-1689M pretrained backbone, no classification head)  |
| `dinov3_vit7b16_pretrain_lvd1689m`        | DINOv3 ViT-7B/16 with SwiGLU FFN (LVD-1689M)                                  |
| `dinov3_vit7b16_pretrain_sat493m`         | DINOv3 ViT-7B/16 with SwiGLU FFN (SAT-493M)                                   |
| `dinov3_vitb16_pretrain_lvd1689m`         | DINOv3 ViT-B/16 (LVD-1689M)                                                   |
| `dinov3_vith16plus_pretrain_lvd1689m`     | DINOv3 ViT-H/16+ with SwiGLU FFN (LVD-1689M)                                  |
| `dinov3_vitl16_pretrain_lvd1689m`         | DINOv3 ViT-L/16 (LVD-1689M)                                                   |
| `dinov3_vitl16_pretrain_sat493m`          | DINOv3 ViT-L/16 (SAT-493M)                                                    |
| `dinov3_vits16_pretrain_lvd1689m`         | DINOv3 ViT-S/16 (LVD-1689M)                                                   |
| `dinov3_vits16plus_pretrain_lvd1689m`     | DINOv3 ViT-S/16+ with SwiGLU FFN (LVD-1689M)                                  |

### SigLIP 2

Vision, `meristax.vision.models` (`VisionTransformer`), [Apache 2.0](../LICENSES/pretrained/siglip2-Apache-2.0.txt).
[Paper](https://arxiv.org/abs/2502.14786). These are the image towers.

| Identifier                  | Description                        |
| --------------------------- | ---------------------------------- |
| `siglip2_vitb16_224`        | SigLIP2 ViT-B/16 at 224×224        |
| `siglip2_vitb16_256`        | SigLIP2 ViT-B/16 at 256×256        |
| `siglip2_vitb16_384`        | SigLIP2 ViT-B/16 at 384×384        |
| `siglip2_vitb16_512`        | SigLIP2 ViT-B/16 at 512×512        |
| `siglip2_vitb32_256`        | SigLIP2 ViT-B/32 at 256×256        |
| `siglip2_vitgiantopt16_256` | SigLIP2 ViT-giantopt/16 at 256×256 |
| `siglip2_vitgiantopt16_384` | SigLIP2 ViT-giantopt/16 at 384×384 |
| `siglip2_vitl16_256`        | SigLIP2 ViT-L/16 at 256×256        |
| `siglip2_vitl16_384`        | SigLIP2 ViT-L/16 at 384×384        |
| `siglip2_vitl16_512`        | SigLIP2 ViT-L/16 at 512×512        |
| `siglip2_vitso400m14_224`   | SigLIP2 ViT-SO400M/14 at 224×224   |
| `siglip2_vitso400m14_378`   | SigLIP2 ViT-SO400M/14 at 378×378   |
| `siglip2_vitso400m16_256`   | SigLIP2 ViT-SO400M/16 at 256×256   |
| `siglip2_vitso400m16_384`   | SigLIP2 ViT-SO400M/16 at 384×384   |
| `siglip2_vitso400m16_512`   | SigLIP2 ViT-SO400M/16 at 512×512   |

### TIPS

Vision image encoders in `meristax.vision.models` (`VisionTransformer`) and paired text encoders for
`meristax.language.TextTransformerEncoder`, [CC BY 4.0](../LICENSES/pretrained/tips-CC-BY-4.0.txt).
[Paper](https://arxiv.org/abs/2410.16512).

| Identifier            | Description                           |
| --------------------- | ------------------------------------- |
| `tips_vitb14_hr`      | TIPS ViT-B/14 high-res (448×448)      |
| `tips_vitg14_hr`      | TIPS ViT-g/14 high-res (448×448)      |
| `tips_vitg14_lr`      | TIPS ViT-g/14 low-res (224×224)       |
| `tips_vitl14_hr`      | TIPS ViT-L/14 high-res (448×448)      |
| `tips_vits14_hr`      | TIPS ViT-S/14 high-res (448×448)      |
| `tips_vitso400m14_hr` | TIPS ViT-SO400M/14 high-res (448×448) |

The text encoders have no factory; build a `TextTransformerEncoder` with the configuration below and load it with
`load_weights` ([next section](#load-weights-without-a-factory)). All six use `vocab_size=32000`,
`scale_sqrt_depth=True`, and `act_layer="relu"`, and pair with the image encoder whose identifier they extend.

| Identifier                 | `dim` | `num_heads` | `depth` | `mlp_ratio`   | `temperature`          |
| -------------------------- | ----: | ----------: | ------: | ------------- | ---------------------- |
| `tips_vits14_hr_text`      |   384 |           6 |      12 | `4.0`         | `0.005497702397406101` |
| `tips_vitb14_hr_text`      |   768 |          12 |      12 | `4.0`         | `0.00397537462413311`  |
| `tips_vitl14_hr_text`      |  1024 |          16 |      12 | `4.0`         | `0.004205586854368448` |
| `tips_vitso400m14_hr_text` |  1152 |          16 |      27 | `4304 / 1152` | `0.002699660835787654` |
| `tips_vitg14_hr_text`      |  1536 |          24 |      12 | `4.0`         | `0.003517505945637822` |
| `tips_vitg14_lr_text`      |  1536 |          24 |      12 | `4.0`         | `0.003806645981967449` |

### EUPE

Vision, `meristax.vision.models` (`VisionTransformer` and `ConvNeXt`),
[FAIR Noncommercial Research License](../LICENSES/pretrained/eupe-FAIR-Noncommercial-Research-License.md).
[Paper](https://arxiv.org/abs/2603.22387). All six are backbones without a classification head.

| Identifier            | Description         |
| --------------------- | ------------------- |
| `eupe_convnext_base`  | EUPE ConvNeXt-Base  |
| `eupe_convnext_small` | EUPE ConvNeXt-Small |
| `eupe_convnext_tiny`  | EUPE ConvNeXt-Tiny  |
| `eupe_vitb16`         | EUPE ViT-B/16       |
| `eupe_vits16`         | EUPE ViT-S/16       |
| `eupe_vitt16`         | EUPE ViT-T/16       |

### LingBot-Vision

Vision, `meristax.vision.models` (`VisionTransformer`),
[Apache 2.0](../LICENSES/pretrained/lingbot-vision-Apache-2.0.txt) (see also the
[LingBot-Vision notes](../LICENSES/pretrained/README.md#lingbot-vision)). [Paper](https://arxiv.org/abs/2607.05247).

| Identifier       | Description                                                   |
| ---------------- | ------------------------------------------------------------- |
| `lingbot_vitb16` | LingBot-Vision Base backbone with 16-pixel patches            |
| `lingbot_vitg16` | LingBot-Vision Giant backbone with SwiGLU feed-forward layers |
| `lingbot_vitl16` | LingBot-Vision Large backbone with 16-pixel patches           |
| `lingbot_vits16` | LingBot-Vision Small backbone with 16-pixel patches           |

### ConvNeXt

Vision, `meristax.vision.models` (`ConvNeXt`), [Apache 2.0](../LICENSES/pretrained/convnext-Apache-2.0.txt). Converted
from [timm](https://huggingface.co/timm) checkpoints; [paper](https://arxiv.org/abs/2201.03545).

Identifiers follow timm's checkpoint tags. A plain size identifier (`convnext_tiny`) is the default ImageNet-1k
classifier; `_ols` selects the overlapping-convolution stem; `_in12k` and `_fb_in22k` heads have 11,821 and 21,841
classes; `_ft_in1k` checkpoints are fine-tuned to ImageNet-1k (1,000 classes), and a trailing `_384` or an `_r384` tag
marks 384-pixel training. Each factory selects its checkpoint's class count, and every pretrained ConvNeXt factory uses
exact GELU. Each archive records the upstream preprocessing configuration and the measured conversion parity in its
`metadata.json`.

| Size      | Identifiers                                                                                                                                                                                                       |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| zepto_rms | `convnext_zepto_rms`, `convnext_zepto_rms_ols`                                                                                                                                                                    |
| atto      | `convnext_atto`, `convnext_atto_ols`                                                                                                                                                                              |
| femto     | `convnext_femto`, `convnext_femto_ols`                                                                                                                                                                            |
| pico      | `convnext_pico`, `convnext_pico_ols`                                                                                                                                                                              |
| nano      | `convnext_nano`, `convnext_nano_in12k`, `convnext_nano_in12k_ft_in1k`, `convnext_nano_ols`, `convnext_nano_r384_ad_in12k`, `convnext_nano_r384_in12k`, `convnext_nano_r384_in12k_ft_in1k`                         |
| tiny      | `convnext_tiny`, `convnext_tiny_fb_in22k`, `convnext_tiny_fb_in22k_ft_in1k`, `convnext_tiny_fb_in22k_ft_in1k_384`, `convnext_tiny_in12k`, `convnext_tiny_in12k_ft_in1k`, `convnext_tiny_in12k_ft_in1k_384`        |
| small     | `convnext_small`, `convnext_small_fb_in22k`, `convnext_small_fb_in22k_ft_in1k`, `convnext_small_fb_in22k_ft_in1k_384`, `convnext_small_in12k`, `convnext_small_in12k_ft_in1k`, `convnext_small_in12k_ft_in1k_384` |
| base      | `convnext_base`, `convnext_base_fb_in22k`, `convnext_base_fb_in22k_ft_in1k`, `convnext_base_fb_in22k_ft_in1k_384`                                                                                                 |
| large     | `convnext_large`, `convnext_large_fb_in22k`, `convnext_large_fb_in22k_ft_in1k`, `convnext_large_fb_in22k_ft_in1k_384`                                                                                             |
| xlarge    | `convnext_xlarge`, `convnext_xlarge_fb_in22k`, `convnext_xlarge_fb_in22k_ft_in1k_384`                                                                                                                             |

### ConvNeXt V2

Vision, `meristax.vision.models` (`ConvNeXt` with GRN),
[CC BY-NC 4.0](../LICENSES/pretrained/convnextv2-CC-BY-NC-4.0.txt) (non-commercial). Converted from timm checkpoints;
[paper](https://arxiv.org/abs/2301.00808).

`_fcmae` identifiers are the self-supervised FCMAE backbones without a classification head (`num_classes=0`);
`_fcmae_ft_in22k_in1k` checkpoints are ImageNet-1k classifiers, with a trailing `_384` or `_512` for the training
resolution. Plain size identifiers are the default ImageNet-1k classifiers.

| Size  | Identifiers                                                                                                                      |
| ----- | -------------------------------------------------------------------------------------------------------------------------------- |
| atto  | `convnextv2_atto`, `convnextv2_atto_fcmae`                                                                                       |
| femto | `convnextv2_femto`, `convnextv2_femto_fcmae`                                                                                     |
| pico  | `convnextv2_pico`, `convnextv2_pico_fcmae`                                                                                       |
| nano  | `convnextv2_nano`, `convnextv2_nano_fcmae`, `convnextv2_nano_fcmae_ft_in22k_in1k`, `convnextv2_nano_fcmae_ft_in22k_in1k_384`     |
| tiny  | `convnextv2_tiny`, `convnextv2_tiny_fcmae`, `convnextv2_tiny_fcmae_ft_in22k_in1k`, `convnextv2_tiny_fcmae_ft_in22k_in1k_384`     |
| base  | `convnextv2_base`, `convnextv2_base_fcmae`, `convnextv2_base_fcmae_ft_in22k_in1k`, `convnextv2_base_fcmae_ft_in22k_in1k_384`     |
| large | `convnextv2_large`, `convnextv2_large_fcmae`, `convnextv2_large_fcmae_ft_in22k_in1k`, `convnextv2_large_fcmae_ft_in22k_in1k_384` |
| huge  | `convnextv2_huge`, `convnextv2_huge_fcmae`, `convnextv2_huge_fcmae_ft_in22k_in1k_384`, `convnextv2_huge_fcmae_ft_in22k_in1k_512` |

### SAM 3.1

[SAM License](../LICENSES/pretrained/sam-License.md). [Paper](https://arxiv.org/abs/2511.16719). See the
[SAM 3.1 guide](sam3.md).

| Identifier        | Modality | Factory                                  | Description                                    |
| ----------------- | -------- | ---------------------------------------- | ---------------------------------------------- |
| `sam31_multiplex` | Vision   | `meristax.vision.models.sam31_multiplex` | SAM 3.1 image and video model                  |
| `sam31_text`      | Language | `meristax.language.sam31_text`           | SAM 3.1 text encoder (`CausalTextTransformer`) |

### AST

Audio, `meristax.audio.models` (`AudioSpectrogramTransformer`),
[BSD 3-Clause](../LICENSES/pretrained/ast-BSD-3-Clause.txt). [Paper](https://arxiv.org/abs/2104.01778). See the
[audio guide](audio.md) for the checkpoint-pinned waveform preprocessing.

| Identifier                                        | Description                                                                  |
| ------------------------------------------------- | ---------------------------------------------------------------------------- |
| `ast_base_patch16_audioset_10_10_0_4593`          | AST-B/16 fine-tuned on AudioSet, 10x10 strides, weight-averaged (0.4593 mAP) |
| `ast_base_patch16_speechcommands_v2_10_10_0_9812` | AST-B/16 fine-tuned on SpeechCommands V2-35, 10x10 strides (98.12%)          |

### TabPFN-3

Tabular, `meristax.tabular.models` (`TabPFN`), [TabPFN-3 License v1.0](../LICENSES/pretrained/tabpfn-3-License-v1.0.txt)
(also review the [attribution notice](../LICENSES/pretrained/README.md#tabpfn-3)).
[Paper](https://arxiv.org/abs/2605.13986). The generic factories `tabpfn(pretrained=True)` and
`tabpfn_regressor(pretrained=True)` load `tabpfn_v3_classifier_default` and `tabpfn_v3_regressor_default`.

| Identifier                        | Description                                         |
| --------------------------------- | --------------------------------------------------- |
| `tabpfn_v3_classifier_binary`     | Classifier tuned for binary tasks                   |
| `tabpfn_v3_classifier_default`    | Default classifier                                  |
| `tabpfn_v3_classifier_multiclass` | Classifier tuned for multiclass tasks               |
| `tabpfn_v3_classifier_ood`        | Classifier tuned for out-of-distribution robustness |
| `tabpfn_v3_regressor_default`     | Default regressor                                   |
| `tabpfn_v3_regressor_mediumdata`  | Regressor for medium-data tasks                     |
| `tabpfn_v3_regressor_ood`         | Regressor tuned for out-of-distribution robustness  |
| `tabpfn_v3_regressor_timeseries`  | Regressor for time-series tasks                     |

### T0

Time series (experimental), `meristax.timeseries.models` (`T0`),
[Apache 2.0](../LICENSES/pretrained/t0-alpha-Apache-2.0.txt).
[Model card](https://huggingface.co/theforecastingcompany/t0-alpha). `t0(pretrained=True)` also loads it.

| Identifier | Description                   |
| ---------- | ----------------------------- |
| `t0_alpha` | Published T0-alpha forecaster |

## Load Weights Without a Factory

`meristax.serialization.load_weights(model, identifier=...)` loads a published checkpoint into any model template whose
class and array shapes match it. The TIPS text encoders use this path:

```python docs-test:network
import jax.random as jr

from meristax.language import TextTransformerEncoder
from meristax.serialization import load_weights

text_encoder = TextTransformerEncoder(
    dim=384,
    mlp_ratio=4.0,
    depth=12,
    num_heads=6,
    vocab_size=32000,
    scale_sqrt_depth=True,
    act_layer="relu",
    temperature=0.005497702397406101,
    key=jr.PRNGKey(0),
)
text_encoder = load_weights(text_encoder, identifier="tips_vits14_hr_text")
```

The [language guide](language.md) pairs it with `tips_vits14_hr` for zero-shot classification. The same call loads a
factory-backed identifier into a model you built yourself, and [checkpoints](checkpoints.md) covers local paths,
expected digests, and resource limits.

## Repository, Digest Pinning, and Cache

Published archives live in the Hugging Face repository
[`poiretclement/equimo`](https://huggingface.co/poiretclement/equimo/tree/8add307d131813078a1707eaa0923b32eac7ba27/models/default)
(the name predates the rename to Meristax). Meristax downloads from one pinned revision of it:
`meristax.serialization.DEFAULT_REPOSITORY_URL` resolves files at `DEFAULT_REPOSITORY_REVISION`, so a published
identifier always refers to the same bytes. The archive for an identifier is
`{repository}/{prefix}/{identifier}.tar.lz4`, where `prefix` is the identifier's first `_`-separated segment
(`dinov2_vits14_reg` lives in `dinov2/`).

```python
from meristax.serialization import DEFAULT_REPOSITORY_REVISION, DEFAULT_REPOSITORY_URL

print(DEFAULT_REPOSITORY_URL)
print(DEFAULT_REPOSITORY_REVISION)
```

Every identifier on this page has a SHA-256 digest pinned in the installed package. A download from the default
repository must match it, and a cached archive that does not match is downloaded again. For another `repository=`, pass
`expected_sha256=`, or the download falls back to the SHA-256 the server sends as an ETag and fails when there is none.

Downloads are cached under `~/.cache/meristax/`:

| Path                                                         | Contents                                                                           |
| ------------------------------------------------------------ | ---------------------------------------------------------------------------------- |
| `~/.cache/meristax/{prefix}/{identifier}.tar.lz4`            | Archive from the default repository                                                |
| `~/.cache/meristax/{prefix}/{identifier}.tar.lz4.sha256`     | Digest record checked before the archive is reused                                 |
| `~/.cache/meristax/{prefix}/{identifier}.tar.lz4.extracted/` | Extracted `metadata.json` and `weights.eqx`, reused while the archive is unchanged |
| `~/.cache/meristax/{prefix}/{repository hash}/...`           | Archives from another `repository=`, keyed by a hash of its URL                    |
| `~/.cache/meristax/tokenizers/{url hash}/{file}`             | Tokenizer files                                                                    |

Once an archive is cached, loading it again needs no network. To force a fresh download, delete the archive and its
`.sha256` record. Upgrading from Equimo does not migrate `~/.cache/equimo/`; see the
[v3 migration guide](migration-v3.md).

## Tokenizer Files

`meristax.language.SentencePieceTokenizer(identifier="sentencepiece_tips")` downloads the TIPS SentencePiece model from
the same pinned revision, checked against a pinned digest, and caches it under `~/.cache/meristax/tokenizers/`. It
requires the `language` extra. The CLIP tokenizer, `ClipBpeTokenizer`, ships its vocabulary in the package and downloads
nothing.

```python docs-test:requires=tensorflow_text docs-test:network
from meristax.language import SentencePieceTokenizer

tokenizer = SentencePieceTokenizer(identifier="sentencepiece_tips")
ids, paddings = tokenizer.encode(["a photo of a dog"], max_length=64)
```

## Experimental Model Catalog

`meristax.catalog` describes model variants without instantiating them: the input contract, checkpoint identifier,
conversion provenance, and notes. Keys use an explicit `<modality>/<variant>` namespace, and a bare variant name is
accepted when it is unambiguous. Discovery never downloads; `create_model` delegates to the variant's factory and loads
weights only when passed `pretrained=True`.

```python
from meristax.catalog import create_model, list_models, model_info

vision_models = list_models(modality="vision", pretrained=True)
info = model_info("vision/dinov2_vits14_reg")
print(info.constructor)  # meristax.vision.models.vit.dinov2_vits14_reg
print(info.inputs[0].shape, info.inputs[0].axes)  # (3, 518, 518) ('channels', 'height', 'width')
print(info.to_dict()["pretrained"])  # {'available': True, 'identifier': 'dinov2_vits14_reg'}

model = create_model(info.key, img_size=56, depths=[1])  # random init, with overrides
```

`list_models(*, modality=None, family=None, pretrained=None)` filters by modality, family, and checkpoint availability
and returns `ModelVariant` descriptors in key order. `model_info(key)` raises `ValueError` with suggestions for an
unknown key. Descriptors are frozen dataclasses with a JSON-serializable `to_dict()`.

The catalog API and its coverage are experimental: it covers one representative model per modality. The
[catalog decision record](model_catalog.md) explains the design. Catalog-covered pretrained identifiers:

<!-- model-catalog:begin -->

- `ast_base_patch16_audioset_10_10_0_4593`
- `tabpfn_v3_classifier_default`
- `t0_alpha`
- `dinov2_vits14_reg`

<!-- model-catalog:end -->

Every other identifier on this page loads through its factory or `load_weights` but has no catalog descriptor yet.
