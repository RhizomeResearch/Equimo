# Meristax: Modern Multimodal Models in JAX/Equinox

Meristax (formerly Equimo) is a research library of recent model architectures implemented in pure JAX and Equinox, with
converted pretrained weights for vision, language, audio, tabular, and time-series models, and model-side fine-tuning
tools that work on any Equinox model. The name comes from *meristem*, a plant's reservoir of undifferentiated stem
cells.

Implementations follow the papers and the released checkpoints, and many are verified against upstream reference
outputs. They are not guaranteed to be exact replicas; validate them for your use case before relying on them in
production.

![SAM 3.1 tracking the concept "person" through a film scene](https://rhizome-labs.com/equimo/sam31-video-tracking.gif)

*SAM 3.1 video tracking from the text prompt `"person"`, with
[the code in the guide](docs/sam3.md#tracking-a-film-clip). Excerpt from* Pulp Fiction *(1994, Miramax), which belongs
to its rights holders and is not covered by Meristax's licenses.*

## Highlights

- **Pure JAX/Equinox models.** Every model is an `eqx.Module` that processes one unbatched example; batch with
  `jax.vmap`, compile with `jax.jit`, and run most models' inference without PRNG keys.
- **Pretrained weights across modalities.** DINOv2, DINOv3, SigLIP2, TIPS, EUPE, LingBot, ConvNeXt, SAM 3.1, AST,
  TabPFN-3, and T0, downloaded on demand with pinned digests ([pretrained models](docs/pretrained.md)).
- **Segmentation.** EoMT and PMT mask transformers, query-segmentation losses, and SAM 3.1 concept segmentation,
  interactive prompts, and video tracking ([segmentation](docs/segmentation.md), [SAM 3.1](docs/sam3.md)).
- **Fine-tuning on any Equinox model.** Trainability plans, layer-wise learning-rate decay, LoRA, DoRA, adapters,
  prompts and other PEFT methods, heads and probes, regularizers, model merging, and delta checkpoints
  ([fine-tuning](docs/finetuning/index.md)).
- **Bring your own optimizer.** Plans compile to [Optax](docs/finetuning/with_optax.md) or
  [Auxinax](docs/finetuning/with_auxinax.md) optimizers with per-group learning rates and weight decay.
- **Composable building blocks.** String-keyed registries for attention, feed-forward, normalization, and model classes,
  plus `BlockChunk` for staged architectures ([customization](docs/customization.md)).
- **Numerically careful.** Softmax, norms, and losses compute in float32 under `bfloat16`, with opt-in cuDNN attention
  ([mixed precision](docs/precision.md)).
- **Safe, shareable checkpoints.** `config.json` plus named `safetensors`, streamed to any dtype and device, verified
  against pinned digests within resource limits, and pushed to or loaded from the Hugging Face Hub
  ([checkpoints](docs/checkpoints.md)); ONNX export of feature extractors ([export](docs/export.md)).

## Supported Models

| Modality     | Architectures                                                                                                                                                                              | Pretrained weights                                     | Guide                                                         |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------ | ------------------------------------------------------------- |
| Vision       | ViT (DINOv2, DINOv3, SigLIP2, TIPS, EUPE, LingBot, ViT-5), ConvNeXt / ConvNeXt V2, FasterViT, IFormer, LowFormer, MLLA, VSSD, SHViT, ReduceFormer, PartialFormer, AttNet, MobileNetV3, DEQ | DINOv2, DINOv3, SigLIP2, TIPS, EUPE, LingBot, ConvNeXt | [Vision](docs/vision.md)                                      |
| Segmentation | EoMT, PMT, SAM 3.1                                                                                                                                                                         | SAM 3.1                                                | [Segmentation](docs/segmentation.md), [SAM 3.1](docs/sam3.md) |
| Language     | Text transformer encoders, causal text transformer, SentencePiece and CLIP BPE tokenizers                                                                                                  | TIPS text towers, SAM 3.1 text encoder                 | [Language](docs/language.md)                                  |
| Audio        | Audio Spectrogram Transformer (AST)                                                                                                                                                        | AudioSet, Speech Commands V2                           | [Audio](docs/audio.md)                                        |
| Tabular      | TabPFN-3 classifier and regressor                                                                                                                                                          | 8 TabPFN-3 checkpoints                                 | [Tabular](docs/tabular.md)                                    |
| Time series  | T0 quantile forecaster (experimental)                                                                                                                                                      | T0-alpha                                               | [time-series guide](docs/timeseries.md)                       |

Pretrained weights keep their upstream licenses, which vary by family. Check the
[pretrained-model license index](LICENSES/pretrained/README.md) before using them.

## Installation

```bash
pip install meristax
```

Meristax supports Python 3.12 to 3.14. Optional extras add features that need heavier dependencies:

| Extra      | Installs                         | Enables                                              |
| ---------- | -------------------------------- | ---------------------------------------------------- |
| `extras`   | Pillow, scikit-learn, matplotlib | Image loading and feature-map visualization          |
| `audio`    | torch, torchaudio                | AST waveform preprocessing                           |
| `language` | tensorflow, tensorflow-text      | `SentencePieceTokenizer` (Python 3.12 and 3.13 only) |
| `clip`     | ftfy, regex                      | `ClipBpeTokenizer` for the SAM 3.1 text encoder      |
| `torch`    | torch, timm                      | Converting PyTorch checkpoints                       |

```bash
pip install "meristax[extras,audio]"
```

To install from source:

```bash
git clone https://github.com/RhizomeResearch/meristax.git
cd meristax
pip install -e .
```

## Quickstart

Models take one example at a time. Batch with `jax.vmap` and pass `inference=True` for deterministic, key-free calls:

```python
import equinox as eqx
import jax
import jax.random as jr
import meristax.vision.models as mxvm

model = mxvm.VisionTransformer(
    img_size=64,
    in_channels=3,
    dim=64,
    patch_size=8,
    num_heads=[2],
    depths=[2],
    num_classes=10,
    key=jr.key(0),
)


@eqx.filter_jit
def classify(model, images):
    return jax.vmap(lambda image: model(image, inference=True))(images)


images = jr.normal(jr.key(1), (4, 3, 64, 64))  # (batch, channels, height, width)
logits = classify(model, images)  # (4, 10)
```

Pretrained weights are published under [`RhizomeResearch`](https://huggingface.co/RhizomeResearch) on the Hugging Face
Hub. Factories download and verify them on first use, then load them from the Hugging Face cache:

```python docs-test:network
import jax.random as jr
import meristax.vision.models as mxvm

dinov2 = mxvm.dinov2_vits14_reg(pretrained=True)
image = jr.normal(jr.key(0), (3, 518, 518))  # use a normalized RGB image
features = dinov2.forward_features(image, inference=True)
cls_token = features["x_norm_cls_token"]  # (384,)
patch_tokens = features["x_norm_patchtokens"]  # (1369, 384)
```

`meristax.from_pretrained` builds any checkpoint from its `config.json`: a published variant, a Hub repository, or a
local directory written by `save_model`. Loading streams tensors straight to the requested `dtype=` and `device=`, and
`verify=` (or `MERISTAX_VERIFY`) chooses whether cached files are hashed again on each load:

```python docs-test:network
import jax.numpy as jnp
import meristax

backbone = meristax.from_pretrained("dinov3_vits16_pretrain_lvd1689m", dtype=jnp.bfloat16)
text_encoder = meristax.from_pretrained("RhizomeResearch/tips-vits14-hr", subfolder="text")
```

[Getting started](docs/getting-started.md) covers these conventions in depth.

## Documentation

| Topic          | Guides                                                                                                                                                                                                             |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Start here     | [Documentation index](docs/index.md), [Getting started](docs/getting-started.md), [Pretrained models](docs/pretrained.md)                                                                                          |
| Modalities     | [Vision](docs/vision.md), [Segmentation](docs/segmentation.md), [SAM 3.1](docs/sam3.md), [Language](docs/language.md), [Audio](docs/audio.md), [Tabular](docs/tabular.md), [time-series guide](docs/timeseries.md) |
| Fine-tuning    | [Overview](docs/finetuning/index.md), [Tutorial](docs/finetuning/tutorial.md), [PEFT methods](docs/finetuning/peft_methods.md), [Optax](docs/finetuning/with_optax.md), [Auxinax](docs/finetuning/with_auxinax.md) |
| Infrastructure | [Checkpoints](docs/checkpoints.md), [Customization and registries](docs/customization.md), [Mixed precision](docs/precision.md), [ONNX export](docs/export.md)                                                     |
| Upgrading      | [v3 migration guide](docs/migration-v3.md) (Equimo 2.x to Meristax 3.0), [v2 migration guide](docs/migration-v2.md), [stability policy](docs/stability.md), [changelog](CHANGELOG.md)                              |

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup and verification workflow,
and open an issue before starting a major change.

## License

Meristax source and pretrained weights have separate terms. Meristax's original code is licensed under the
[MIT License](LICENSE.md). Some utilities and the T0-derived modules incorporate Apache-2.0-licensed upstream work; see
[NOTICE](NOTICE), the [Apache-2.0 license](LICENSES/Apache-2.0.txt), the
[T0 Apache-2.0 license](LICENSES/tfc-t0-APACHE-2.0.txt), and the
[T0 source-provenance audit](docs/licensing/t0-source-provenance.md). The package metadata therefore reports the
combined expression `MIT AND Apache-2.0`.

Pretrained-model terms vary by family. The [pretrained-model license index](LICENSES/pretrained/README.md) contains
bundled snapshots, current upstream links, attribution notices, and last-checked dates. Those snapshots may become
outdated; check the latest upstream license before using pretrained weights.

If you use Meristax in your research, please [cite it](docs/index.md#citing-meristax).
