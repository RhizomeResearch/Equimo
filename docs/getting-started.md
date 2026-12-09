# Getting Started

This page covers the conventions every Meristax model shares: installation and optional extras, where each modality
lives, the unbatched-module contract, PRNG keys and the `inference` flag, compilation with `eqx.filter_jit`, and loading
pretrained weights. Read it once before the modality guides; they assume these conventions.

## Install

Meristax supports Python 3.12 to 3.14 and installs from PyPI:

```bash
pip install meristax
```

The core install depends only on JAX, Equinox, and a few small libraries. Features that need heavier packages are
optional extras, imported lazily: using one without its extra raises an `ImportError` that names the extra to install.

| Extra      | Installs                         | Needed for                                                                                    |
| ---------- | -------------------------------- | --------------------------------------------------------------------------------------------- |
| `extras`   | Pillow, scikit-learn, matplotlib | `meristax.vision.io.load_image`, `meristax.utils.PCAVisualizer`, `plot_image_and_feature_map` |
| `audio`    | torch, torchaudio                | Checkpoint-faithful AST waveform preprocessing (`meristax.audio`)                             |
| `language` | tensorflow, tensorflow-text      | `meristax.language.SentencePieceTokenizer`; no Python 3.14 wheels upstream yet                |
| `clip`     | ftfy, regex                      | `meristax.language.ClipBpeTokenizer`                                                          |
| `torch`    | torch, timm                      | Converting PyTorch checkpoints with `meristax.conversion`                                     |

```bash
pip install "meristax[extras,language]"
```

To work on Meristax itself, clone the [repository](https://github.com/RhizomeResearch/meristax) and run
`uv sync --locked --group dev`; [CONTRIBUTING.md](../CONTRIBUTING.md) describes the full development setup.

## Import Layout

Meristax is organized by modality. Each modality has a `models` package for full architectures and a `layers` package
for its building blocks; shared layers live in `meristax.core`.

| Namespace                | Contents                                                                                       |
| ------------------------ | ---------------------------------------------------------------------------------------------- |
| `meristax.core`          | Shared layers and registries, float32-safe ops, Deep Equilibrium layers, EMA, parameter masks  |
| `meristax.vision`        | Vision models (`meristax.vision.models`), vision layers, image loading, segmentation utilities |
| `meristax.language`      | Text encoders, the causal text transformer, and tokenizers                                     |
| `meristax.audio`         | Audio Spectrogram Transformer, audio layers, and AST waveform preprocessing                    |
| `meristax.tabular`       | TabPFN-3 models and tabular layers                                                             |
| `meristax.timeseries`    | The T0 forecaster and its layers (experimental)                                                |
| `meristax.finetune`      | Trainability plans, heads, PEFT methods, model merging, and fine-tuning recipes                |
| `meristax.serialization` | Checkpoint saving, inspection, download, and loading                                           |
| `meristax.registry`      | The modality-aware model-class registry                                                        |
| `meristax.catalog`       | Experimental model-variant discovery                                                           |
| `meristax.utils`         | Parameter counting, cost analysis, feature visualization helpers                               |

The package root defines only `meristax.__version__`; import from the submodules. The examples in these guides use these
aliases:

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.vision.models as mxvm
from meristax.utils import cost_analysis, count_params
```

## Build a Model

Every published variant has a factory function, such as `mxvm.vit_small_patch16_224` or `mxvm.dinov2_vits14_reg`, that
builds the model with its canonical configuration; keyword arguments override any configuration entry. Model classes can
also be instantiated directly, which is convenient for small experiments. Constructors take a keyword-only `key` for
parameter initialization (factories default to `jax.random.PRNGKey(42)`).

```python
key = jr.PRNGKey(0)
model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=[2],
    depths=[2],
    num_classes=10,
    drop_path_rate=0.1,
    key=key,
)

image = jr.normal(key, (3, 32, 32))  # one image: (channels, height, width)
logits = model(image, inference=True)  # (10,)
tokens = model.features(image, inference=True)  # (1 + 4 + 16, 32): class, registers, patches
print(logits.shape, tokens.shape)
```

Models are Equinox modules, so they are PyTrees: `eqx.filter`, `eqx.partition`, `eqx.tree_at`, and `jax.tree_util` work
on them directly.

## Unbatched Modules and `jax.vmap`

Meristax models and layers process one example. A vision model takes `(channels, height, width)`, not
`(batch, channels, height, width)`; a token layer takes `(sequence, dim)`. Batch with `jax.vmap`:

```python
images = jr.normal(key, (8, 3, 32, 32))
batch_logits = jax.vmap(lambda x: model(x, inference=True))(images)
print(batch_logits.shape)  # (8, 10)
```

The modality guides state the per-example input contract of each model. Two models differ: TabPFN takes a whole table
(rows of one task) per call, and T0's direct call takes flattened `(variates, time)` arrays while `T0.predict` takes
batched contexts; see the [tabular](tabular.md) and [time-series](timeseries.md) guides.

## PRNG Keys and the `inference` Flag

Forward and feature methods take `key: PRNGKeyArray | None = None` and `inference: bool | None = None`:

- `inference=True` disables every stochastic layer (dropout, drop-path). The key is then optional: the model runs
  without one, and a key passed anyway is reused rather than split, so no PRNG operations are staged.
- `inference=False` enables stochastic layers for training and requires a key. Split a fresh key per example when you
  `vmap`.
- `inference=None` (the default) counts as stochastic, so a call without a key raises.

```python
try:
    model(image)  # inference=None and no key
except ValueError as error:
    print(error)  # A PRNG key is required for stochastic forward passes; ...

key, step_key = jr.split(key)
keys = jr.split(step_key, images.shape[0])
train_logits = jax.vmap(lambda x, k: model(x, key=k, inference=False))(images, keys)
```

The key-free path is selected in Python, so `inference` must be the literal `True`, not a JAX array or a traced value.
Under `eqx.filter_jit` a Python `bool` argument is static, which keeps the guarantee. This matters for exporters such as
jax2onnx, which cannot lower JAX random primitives; see [ONNX export](export.md). Layers you register yourself are
responsible for their own handling of `inference` and `key` ([customization](customization.md)).

## Compile with `eqx.filter_jit`

Use `eqx.filter_jit` rather than `jax.jit`: it traces array leaves of the model and treats everything else (static
configuration, Python booleans) as static, so the model can be passed as an argument.

```python
@eqx.filter_jit
def predict(model, images):
    return jax.vmap(lambda x: model(x, inference=True))(images)


print(predict(model, images).shape)  # (8, 10)
```

Calling the compiled function with a model of the same structure reuses the compiled program. Changing a static value
(for example `inference`, or switching attention implementation with
[`with_attention_implementation`](precision.md#fused-attention-on-gpu)) recompiles.

## Load Pretrained Weights

Factories with published checkpoints accept `pretrained=True`; other factories raise `ValueError` when given it. They
trace the model without allocating random weights, download the checkpoint from its `RhizomeResearch` repository on the
Hugging Face Hub at the commit this release pins, verify every file's SHA-256 digest, and stream the weights in. Files
are cached in the Hugging Face cache, so later calls work offline. `dtype=` and `device=` load straight to the precision
and device you need. [Pretrained models](pretrained.md) lists every identifier and the factory that loads it.

```python docs-test:network
import jax.random as jr

import meristax.vision.models as mxvm

# DINOv2 is trained at 518 px; dynamic_img_size=True accepts other multiples of the patch size.
model = mxvm.dinov2_vits14_reg(pretrained=True, dynamic_img_size=True)
image = jr.normal(jr.PRNGKey(0), (3, 224, 224))  # replace with a normalized image
tokens = model.features(image, inference=True)  # (1 + 4 + 256, 384)
```

Configuration overrides that do not change parameter shapes, such as `dynamic_img_size=True`, can be combined with
`pretrained=True` (the SAM 3.1, `sam31_text`, and T0 factories reject overrides with `pretrained=True`). A pretrained
model comes back with `eqx.nn.inference_mode(model, True)` applied, so Equinox layers that read their own `inference`
field (such as `eqx.nn.Dropout`) default to deterministic; an explicit `inference=` argument still takes precedence.
Factories accept `inference_mode=False` to skip this.

Pretrained weights carry their upstream licenses, which differ by family and include non-commercial terms. Review the
[pretrained-model license index](../LICENSES/pretrained/README.md) before using a checkpoint, and check the current
upstream license it links: the bundled snapshots can become outdated.

## Inspect Size and Cost

`meristax.utils.count_params` returns the number of array parameters in millions. `cost_analysis` compiles one
`inference=True` forward pass for an example input and reports XLA's estimates of bytes accessed (MiB) and GFLOPs.

```python
print(f"{count_params(model):.3f} M parameters")
print(cost_analysis(model, image))  # {'memory_mib': ..., 'gflops': ..., 'mparams': ...}
```

## Discover Models

The experimental `meristax.catalog` describes model variants without building them: input contracts, checkpoint
identifiers, and provenance. It covers one representative model per modality today.

```python
from meristax.catalog import list_models, model_info

print([info.key for info in list_models()])
info = model_info("vision/dinov2_vits14_reg")
print(info.constructor, info.inputs[0].shape)
```

See [pretrained models](pretrained.md#experimental-model-catalog) for the full catalog API.

## Where Next

- Models by modality: [vision](vision.md), [segmentation](segmentation.md), [SAM 3.1](sam3.md), [language](language.md),
  [audio](audio.md), [tabular](tabular.md), [time series](timeseries.md).
- [Pretrained models](pretrained.md): identifiers, factories, licenses, and the download cache.
- [Fine-tuning](finetuning/index.md): trainability plans, PEFT, heads, and optimizer integration.
- [Checkpoints](checkpoints.md): saving and loading your own models.
- [Customization](customization.md): registering layers and models, and building new architectures.
- [Mixed precision](precision.md): `bfloat16` inference and training, EMA, and GPU attention kernels.
- [ONNX export](export.md) and the [stability policy](stability.md).
