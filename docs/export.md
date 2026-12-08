# Exporting to ONNX

Meristax models are pure JAX functions of their inputs, so [jax2onnx](https://github.com/enpasos/jax2onnx) can convert
an inference call to an ONNX graph that runs in [ONNX Runtime](https://onnxruntime.ai/) or any other ONNX backend. This
page shows how to export a feature extractor with a dynamic batch dimension, check it against JAX, and which model
families and options export. Use it when you deploy a backbone outside JAX.

jax2onnx and ONNX Runtime are not Meristax dependencies or extras; Meristax tests exports with them as development
dependencies. Install them next to Meristax (jax2onnx 0.19.0 or newer):

```bash
pip install jax2onnx onnxruntime
```

## Export a feature extractor

Export a function of arrays only: close over the model, call one endpoint with the Python value `inference=True`, and
batch with `jax.vmap`. A static `inference=True` keeps the graph free of PRNG operations, which ONNX cannot express, so
the call needs no key. A string in an input shape, such as `"B"`, makes that dimension dynamic in the ONNX graph.

```python docs-test:requires=jax2onnx,onnxruntime
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import onnxruntime as ort
from jax2onnx import to_onnx

import meristax.finetune as mxft
import meristax.vision.models as mxvm
from meristax.core.layers import with_attention_implementation

model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=0,
    key=jr.PRNGKey(0),
)


def extract(images):  # (B, 3, 32, 32) -> (B, tokens, dim)
    return jax.vmap(lambda image: model.features(image, inference=True))(images)


onnx_model = to_onnx(
    extract,
    inputs=[("B", 3, 32, 32)],
    opset=18,
    input_names=["images"],
    output_names=["features"],
)
with open("vit_features.onnx", "wb") as file:
    file.write(onnx_model.SerializeToString())
```

`to_onnx` returns an `onnx.ModelProto`; `return_mode="file", output_path=...` writes the file directly instead.

## Check the export against JAX

Run the graph in ONNX Runtime on the CPU and compare it with the JAX function on the same inputs, at more than one batch
size to exercise the dynamic dimension. Float32 outputs agree to about `1e-6`; compare with a tolerance rather than
exactly.

```python docs-test:requires=jax2onnx,onnxruntime
session = ort.InferenceSession("vit_features.onnx", providers=["CPUExecutionProvider"])

for batch_size in (1, 4):
    images = np.asarray(jr.normal(jr.PRNGKey(batch_size), (batch_size, 3, 32, 32)))
    (actual,) = session.run(["features"], {"images": images})
    expected = np.asarray(extract(jnp.asarray(images)))
    assert actual.shape == (batch_size, 1 + 4 + 16, 32)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
```

## Export an embedding with a feature specification

To export a pooled embedding rather than raw tokens, wrap `mxft.extract_features` with a `FeatureSpec`. The spec fixes
the endpoint, token selection and pooling, so the exported graph matches what your training code extracted (see
[Feature specifications](finetuning/feature_specs.md)):

```python docs-test:requires=jax2onnx,onnxruntime
spec = mxft.FeatureSpec(
    endpoint="forward_features",
    output_layout="BNC",
    token_selection="cls",
    pooling=None,
)


def embed(images):  # (B, 3, 32, 32) -> (B, dim)
    return jax.vmap(lambda image: mxft.extract_features(model, image, feature_spec=spec, inference=True))(images)


onnx_model = to_onnx(embed, inputs=[("B", 3, 32, 32)], opset=18, input_names=["images"], output_names=["embedding"])
session = ort.InferenceSession(onnx_model.SerializeToString(), providers=["CPUExecutionProvider"])
images = np.asarray(jr.normal(jr.PRNGKey(5), (3, 3, 32, 32)))
(embedding,) = session.run(["embedding"], {"images": images})
np.testing.assert_allclose(embedding, np.asarray(embed(jnp.asarray(images))), rtol=1e-4, atol=1e-5)
```

## Attention implementation

`with_attention_implementation(model, "cudnn")` switches attention to NVIDIA cuDNN's fused kernel, which jax2onnx cannot
export. Switch a model back to the default XLA implementation before exporting it; parameters do not change:

```python docs-test:requires=jax2onnx,onnxruntime
exportable = with_attention_implementation(model, "xla")
onnx_model = to_onnx(
    lambda images: jax.vmap(lambda image: exportable.features(image, inference=True))(images),
    inputs=[("B", 3, 32, 32)],
    opset=18,
)
```

See [Performance](performance.md) for when the cuDNN kernel helps.

## Model coverage

The test suite (`tests/test_onnx_export.py`) exports a tiny instance of every registered model family through
`mxft.extract_features`, batched with `jax.vmap`, and checks ONNX Runtime outputs against JAX with `rtol=1e-4` and
`atol=1e-5`:

| Modality    | Families                                                                                                                                                                |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Vision      | `vit`, `convnext`, `deq`, `attnet`, `fastervit`, `iformer`, `lowformer`, `mlla`, `mobilenetv3`, `partialformer`, `reduceformer`, `shvit`, `vssd`, `eomt`, `pmt`, `sam3` |
| Language    | `text_transformer_encoder`, `causal_text_transformer`                                                                                                                   |
| Audio       | `ast`                                                                                                                                                                   |
| Tabular     | `tabpfn`                                                                                                                                                                |
| Time series | `t0`                                                                                                                                                                    |

MLLA, batched PartialFormer, SAM 3.1, and the `RoPE` and Swin position-embedding tables need jax2onnx 0.19.0 or newer;
earlier releases fail inside jax2onnx ([enpasos/jax2onnx#291](https://github.com/enpasos/jax2onnx/issues/291)).

Limits to keep in mind:

- The tests cover feature endpoints, not segmentation predictions: EoMT's joint tokens with masked attention off and
  PMT's frozen encoder features. Masked attention draws random masks and needs a key, so to export class and mask logits
  use a mask-free model (`masked_attention=False`, or `mask_free_eomt` / `mask_free_pmt` after training; see
  [Segmentation](segmentation.md)).
- Export a ViT with a learned absolute position embedding (DINOv2, SigLIP2, TIPS, ViT-5, plain ViT, and models built
  with the defaults) at its `img_size`, even with `dynamic_img_size=True`. At other sizes the embedding is resized with
  a bicubic ONNX `Resize` that ONNX Runtime 1.28 rejects at run time. RoPE-only backbones (DINOv3, EUPE, LingBot-Vision)
  export at any size that is a multiple of the patch size.
- Training-mode calls (`inference=False`) and traced `inference` values do not export, because they stage PRNG
  operations.

For how the test inventory is organized, see [Testing](testing.md).
