# Meristax Documentation

Meristax implements recent vision, language, audio, tabular, and time-series architectures in JAX and Equinox, ships
converted pretrained weights for many of them, and provides model-side fine-tuning tools that work on any Equinox model.
This page maps the guides by task. Every Python example in these guides runs as part of the test suite.

## Start Here

- [Getting started](getting-started.md): installation and extras, the unbatched-module and PRNG-key conventions, `jit`
  and `vmap`, and loading a first pretrained model.
- [Pretrained models](pretrained.md): every checkpoint identifier, the factory that loads it, its license, the Hub
  repositories and cache, and the experimental model catalog.

## Models by Modality

| Guide                           | Covers                                                                                                                                |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| [Vision](vision.md)             | ViT backbones (DINOv2, DINOv3, SigLIP2, TIPS, EUPE, LingBot, ViT-5), ConvNeXt, efficient backbones, DEQ, feature endpoints, image ops |
| [Segmentation](segmentation.md) | EoMT and PMT mask transformers, semantic and panoptic post-processing                                                                 |
| [SAM 3.1](sam3.md)              | Concept and box-exemplar segmentation, interactive prompts, video tracking                                                            |
| [Language](language.md)         | Text encoders, the causal text transformer, SentencePiece and CLIP tokenizers, TIPS zero-shot classification                          |
| [Audio](audio.md)               | Audio Spectrogram Transformer and checkpoint-pinned waveform preprocessing                                                            |
| [Tabular](tabular.md)           | TabPFN-3 in-context classification and regression                                                                                     |
| [Time series](timeseries.md)    | T0 quantile forecasting with `predict()` and the raw patch-transformer contract (experimental)                                        |

## Fine-Tuning

Start with the [fine-tuning overview](finetuning/index.md) and the end-to-end [tutorial](finetuning/tutorial.md), then
pick a method:

- [Choosing a PEFT method](finetuning/peft_methods.md), [LoRA](finetuning/lora.md), [adapters](finetuning/adapters.md),
  and [prompts](finetuning/prompts.md).
- [Linear probes](finetuning/linear_probe.md), [spatial probes](finetuning/dense_probe.md), and
  [heads and pooling](finetuning/heads.md).
- [Recipes](finetuning/recipes.md), [LP-FT](finetuning/lpft.md), [LLRD](finetuning/llrd.md), and
  [full and partial fine-tuning](finetuning/partial_full.md).
- [Regularization](finetuning/regularization.md) and [model merging](finetuning/model_merging.md).
- Optimizers: [Optax](finetuning/with_optax.md) and [Auxinax](finetuning/with_auxinax.md).
- The generated [`meristax.finetune` API reference](finetuning/api/index.md).

## Infrastructure

- [Checkpoints](checkpoints.md): saving, inspecting, and loading models with digest verification and resource limits.
- [Customization and registries](customization.md): registering custom layers and models, `BlockChunk`, and model
  variants.
- [Mixed precision](precision.md): `bfloat16` inference and training, EMA, numerically sensitive operations, and cuDNN
  attention.
- [ONNX export](export.md): exporting feature extractors with `jax2onnx`.

## Project Policies

- [Stability policy](stability.md): what Semantic Versioning covers and which surfaces are experimental.
- [v3 migration guide](migration-v3.md) (Equimo 2.x to Meristax 3.0) and the historical
  [v2 migration guide](migration-v2.md).
- [Changelog](../CHANGELOG.md) and [contributing guide](../CONTRIBUTING.md).
- [Pretrained-model license index](../LICENSES/pretrained/README.md).

## Maintainer Notes

These pages record design decisions and verification evidence rather than usage:

- [Testing strategy](testing.md): test tiers, reference parity, and the documentation snippet tests.
- [Performance notes](performance.md): softmax precision, fused attention, and benchmark measurements.
- [Model catalog decision record](model_catalog.md) and [audio preprocessing contract](audio_preprocessing.md).
- Licensing audits: [T0 source provenance](licensing/t0-source-provenance.md) and
  [SAM 3.1 provenance](licensing/sam3-provenance.md).
- Design specifications: [design sitemap](designs/SITEMAP.md).

## Citing Meristax

If you use Meristax in your research, please cite:

```bibtex
@software{meristax2026,
  author = {Clément POIRET},
  title = {Meristax: Modern Multimodal Models in JAX/Equinox},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/RhizomeResearch/meristax}
}
```

Please also cite the papers behind the models you use; the modality guides link each architecture's paper, and the
[tabular guide](tabular.md#citing-tabpfn) lists the TabPFN references.
