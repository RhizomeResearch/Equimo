# Meristax: Modern Multimodal Models in JAX/Equinox

**WARNING**: This is a research library implementing recent model architectures. The implementations are based on paper
descriptions and may not be exact replicas of the original implementations. Use with caution in production environments.

Meristax (formerly Equimo; named after *meristem*—a plant's reservoir of undifferentiated stem cells) provides
JAX/Equinox implementations of recent architectures across modalities. Vision is the most complete modality today;
language has first-class text encoders/tokenizers, audio includes AST spectrogram models, tabular includes TabPFN-3 core
models, and the experimental time-series namespace includes the raw T0 backbone.

![SAM 3.1 tracking the concept "person" through a film scene](https://rhizome-labs.com/equimo/sam31-video-tracking.gif)

*SAM 3.1 video tracking from the text prompt `"person"`, with
[the code in the guide](docs/sam3.md#tracking-a-film-clip). Excerpt from* Pulp Fiction *(1994, Miramax), which belongs
to its rights holders and is not covered by Meristax's licenses.*

## Features

- Pure JAX/Equinox implementations
- Focus on recent architectures (2023-2026 papers)
- **Registry system** — register custom attention, FFN, norm, and model classes by name
- **`BlockChunk`** — universal building block for staged architectures; supports string-based layer resolution,
  positional embeddings, downsampling, and stochastic depth
- String-based layer resolution everywhere — pass `"layernorm"` instead of `eqx.nn.LayerNorm`
- Modular design for easy experimentation
- Extensive documentation and type hints
- Modality-specific namespaces: `meristax.vision`, `meristax.language`, `meristax.audio`, `meristax.tabular`,
  `meristax.timeseries`
- Generic serialization utilities in `meristax.serialization`
- Equinox-native fine-tuning utilities in `meristax.finetune`

## Installation

### From PyPI

```bash
pip install meristax
```

### From Source

```bash
git clone https://github.com/RhizomeResearch/meristax.git
cd meristax
pip install -e .
```

### Development

To contribute, sync the locked development dependencies and install the repository hooks:

```bash
uv sync --locked --group dev
uv run pre-commit install
```

See the [testing strategy](docs/testing.md) for model/layer inventories, fine-tuning integration coverage, ONNX checks,
and scheduled upstream parity.

## Package Layout

Meristax is organized by modality, with reusable building blocks separated from modality-specific code:

| Namespace                | Purpose                                                                                 |
| ------------------------ | --------------------------------------------------------------------------------------- |
| `meristax.core`          | Shared layers, scan ops, implicit/DEQ utilities, EMA helpers, parameter tags and masks  |
| `meristax.vision`        | Vision models, vision layers, and image IO                                              |
| `meristax.language`      | Text encoders and tokenizers                                                            |
| `meristax.audio`         | Audio models, layers, and checkpoint-linked AST waveform preprocessing                  |
| `meristax.tabular`       | Tabular models and tabular layers                                                       |
| `meristax.timeseries`    | Experimental time-series models and layers, currently the raw T0 backbone               |
| `meristax.finetune`      | Trainability plans, heads, PEFT modules, deltas, model merging, and fine-tuning recipes |
| `meristax.serialization` | Checkpoint save/load, weight loading, archive download/decompression                    |
| `meristax.registry`      | Modality-aware model registry                                                           |

Meristax 3.0 renames the package from `equimo` to `meristax` while preserving the modality layout introduced in v2 (the
legacy Equimo v1 top-level `models`, `layers`, `io`, `implicit`, and `experimental` entrypoints remain removed).

For the complete upgrade checklists and compatibility boundary, see the [v3 migration guide](docs/migration-v3.md)
(Equimo 2.x → Meristax 3.0), the historical [v2 migration guide](docs/migration-v2.md), and the
[stability policy](docs/stability.md).

### Migration Cheat Sheet

| Equimo import                                     | Meristax 3.0 import                                                                                              |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `import equimo.vision.models as vm`               | `import meristax.vision.models as vm`                                                                            |
| `from equimo.core.layers import ...`              | `from meristax.core.layers import ...`                                                                           |
| `from equimo.serialization import ...`            | `from meristax.serialization import ...`                                                                         |
| `from equimo.finetune import ...`                 | `from meristax.finetune import ...`                                                                              |
| `from equimo.models import ...` *(v1)*            | `from meristax.vision.models import ...`                                                                         |
| `from equimo.layers import ...` *(v1)*            | `from meristax.vision.layers import ...` for vision layers, or `from meristax.core.layers import ...` for shared |
| `from equimo.io import save_model` *(v1)*         | `from meristax.serialization import save_model`                                                                  |
| `from equimo.io import load_image` *(v1)*         | `from meristax.vision.io import load_image`                                                                      |
| `from equimo.experimental.text import ...` *(v1)* | `from meristax.language import SentencePieceTokenizer`                                                           |

## Implemented Vision Models

Beyond a standard ViT (e.g., DINOv2 or SigLIP), Meristax provides other SotA architectures:

| Model          | Paper                                                                                                                                                           | Year | Status    |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- | --------- |
| FasterViT      | [FasterViT: Fast Vision Transformers with Hierarchical Attention](https://arxiv.org/abs/2306.06189)                                                             | 2023 | ✅        |
| Castling-ViT   | [Castling-ViT: Compressing Self-Attention via Switching Towards Linear-Angular Attention During Vision Transformer Inference](https://arxiv.org/abs/2211.10526) | 2023 | Partial\* |
| MLLA           | [Mamba-like Linear Attention](https://arxiv.org/abs/2405.16605)                                                                                                 | 2024 | ✅        |
| PartialFormer  | [Efficient Vision Transformers with Partial Attention](https://eccv.ecva.net/virtual/2024/poster/1877)                                                          | 2024 | ✅        |
| SHViT          | [SHViT: Single-Head Vision Transformer with Memory Efficient Macro Design](https://arxiv.org/abs/2401.16456)                                                    | 2024 | ✅        |
| VSSD           | [VSSD: Vision Mamba with Non-Causal State Space Duality](https://arxiv.org/abs/2407.18559)                                                                      | 2024 | ✅        |
| ReduceFormer   | [ReduceFormer: Attention with Tensor Reduction by Summation](https://arxiv.org/abs/2406.07488)                                                                  | 2024 | ✅        |
| LowFormer      | [LowFormer: Hardware Efficient Design for Convolutional Transformer Backbones](https://arxiv.org/abs/2409.03460)                                                | 2024 | ✅        |
| DINOv3         | [DINOv3](https://arxiv.org/abs/2508.10104)                                                                                                                      | 2025 | ✅†       |
| FreeNet        | [FreeNet: Liberating Depth-Wise Separable Operations for Building Faster Mobile Vision Architectures](https://ojs.aaai.org/index.php/AAAI/article/view/33041)   | 2025 | ✅‡       |
| EUPE           | [Efficient Universal Perception Encoder](https://arxiv.org/abs/2603.22387)                                                                                      | 2026 | ✅        |
| LingBot-Vision | [Vision Pretraining for Dense Spatial Perception](https://arxiv.org/abs/2607.05247)                                                                             | 2026 | ✅§       |
| SAM 3.1        | [SAM 3: Segment Anything with Concepts](https://arxiv.org/abs/2511.16719)                                                                                       | 2025 | ✅¶       |
| ViT-5          | [ViT-5: Vision Transformers for The Mid-2020s](https://arxiv.org/abs/2602.08071)                                                                                | 2026 | ✅        |

\*: Only contains the Linear Angular Attention module. It is straightforward to build a ViT around it, but may require
an additional `__call__` kwarg to control the `sparse_reg` bool.

†: DINOv3 provides `VisionTransformer` configurations (RoPE positional embeddings and MLP/SwiGLU FFN) as well as
`ConvNeXt` configurations (Tiny, Small, Base, and Large). Pretrained weights are available — see
[pretrained models](#list-of-pretrained-models).

‡: FreeNet building blocks (`FreeNetBlock`, `S2Mixer`, `ShiftNeck`) are implemented in `meristax.vision.layers` and
registered in the convolution registry. There is no standalone `FreeNet` model class; use `BlockChunk` to compose a full
network from these blocks.

§: LingBot-Vision is a `VisionTransformer` configuration using DINOv3-style RoPE positional embeddings, four register
tokens, and self-attention without a key bias; the Giant variant uses a SwiGLU FFN. Pretrained Small, Base, Large, and
Giant backbones are available — see [pretrained models](#list-of-pretrained-models).

¶: SAM 3.1 finds every instance of a concept in an image, segments objects from clicks, and tracks through video
(experimental). See the [SAM 3.1 guide](docs/sam3.md). Its weights are under the SAM License.

## Implemented Audio Models

| Model | Paper                                                                  | Year | Status |
| ----- | ---------------------------------------------------------------------- | ---- | ------ |
| AST   | [AST: Audio Spectrogram Transformer](https://arxiv.org/abs/2104.01778) | 2021 | ✅     |

## Implemented Tabular Models

| Model    | Paper                                                          | Year | Status |
| -------- | -------------------------------------------------------------- | ---- | ------ |
| TabPFN-3 | [TabPFN-3: Technical Report](https://arxiv.org/abs/2605.13986) | 2026 | ✅     |

Meristax implements the core TabPFN-3 classifier and regressor architecture in JAX/Equinox, with Meristax-native
converted weights. TabPFN-3 is a transformer foundation model from Prior Labs that uses in-context learning to solve
tabular prediction tasks in a single forward pass. The upstream model card describes it as intended for structured
classification and regression tasks up to 1M samples and 2000 features, trained purely on synthetic tabular tasks.

Meristax exposes the model core directly: `x` and `y` are unbatched arrays, while `n_train` is a Python integer that
determines the context/test slice boundary. When JIT-compiling a call, `n_train` must be static. This is not the
upstream `TabPFNClassifier`/`TabPFNRegressor` sklearn-style preprocessing and ensembling API. Classification variants
return test-row log probabilities over the class vocabulary; regression variants return raw 5000-bucket logits.

Available constructors:

- Classifier: `tabpfn()`, `tabpfn_v3_classifier_default()`, `tabpfn_v3_classifier_binary()`,
  `tabpfn_v3_classifier_multiclass()`, `tabpfn_v3_classifier_ood()`
- Regressor: `tabpfn_regressor()`, `tabpfn_v3_regressor_default()`, `tabpfn_v3_regressor_mediumdata()`,
  `tabpfn_v3_regressor_ood()`, `tabpfn_v3_regressor_timeseries()`

The specialized checkpoint names mirror the Prior Labs release: binary and multiclass classifier variants, OOD
classifier/regressor variants, a medium-data regressor, and a time-series regressor. Upstream TabPFN-3 weights are
released under `tabpfn-3-license-v1.0`; review the
[current terms and bundled snapshot](LICENSES/pretrained/README.md#tabpfn-3) before using them.

## Implemented Time-Series Models

| Model    | Source                                                                           | Status          |
| -------- | -------------------------------------------------------------------------------- | --------------- |
| T0-alpha | [The Forecasting Company](https://huggingface.co/theforecastingcompany/t0-alpha) | ✅ Experimental |

`meristax.timeseries` exposes T0's raw patch-transformer forward pass, converted T0-alpha weights, and a JAX-native
`predict()` adapter with upstream scaling, quantile interpolation, forecast selection, and long-horizon rollout. See the
[time-series guide](docs/timeseries.md) for the complete contract.

## Vision Usage

```python
import jax
import meristax.vision.models as em

key = jax.random.PRNGKey(0)
model = em.VisionTransformer(
    img_size=224,
    in_channels=3,
    dim=384,
    patch_size=14,
    num_heads=[6],
    depths=[12],
    num_classes=1000,
    key=key,
)

x = jax.random.normal(key, (3, 224, 224))

# Inference (dropout disabled)
logits = model(x, key=key, inference=True)

# Feature extraction
features = model.features(x, key=key, inference=True)
```

## Examples

See [`docs/usage.md`](./docs/usage.md) for a compact non-fine-tuning usage guide covering model construction, feature
extraction, text encoders, TabPFN, the experimental T0 backbone, serialization, and registries.

Runnable examples live under [`examples/`](./examples):

| Script                                                                             | Covers                                                                         |
| ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| [`examples/vision_feature_extraction.py`](./examples/vision_feature_extraction.py) | Local ViT construction, inference logits, and feature extraction               |
| [`examples/language_encoder.py`](./examples/language_encoder.py)                   | Text transformer encoding from token IDs and padding masks                     |
| [`examples/finetuning/`](./examples/finetuning)                                    | Linear probing, LoRA, adapters, WiSE-FT, Optax, and Rollfast fine-tuning flows |

## Fine-Tuning

`meristax.finetune` provides Equinox-native model-side fine-tuning primitives: trainability masks, parameter labels,
LLRD metadata, head replacement, feature pooling, LoRA, adapters, prompts, scale/shift, IA3, DoRA, model deltas, and
model-merging utilities.

Meristax intentionally does not provide optimizers, schedules, dataloaders, or training loops. The core abstraction is a
`FineTunePlan`, which partitions a model into trainable and frozen PyTrees and provides labels/group metadata for
external optimizers such as Optax or Rollfast.

Minimal example:

```python
import jax
import meristax.finetune as eqft
import meristax.vision.models as em
from meristax.core.ops import softmax_cross_entropy_with_integer_labels

key = jax.random.PRNGKey(0)
model = em.vit_tiny_patch16_224(num_classes=10, key=key)

plan = eqft.prepare_finetune(
    model,
    trainable=eqft.TrainableSpec(
        mode="full",
        freeze=eqft.TargetSpec(tags_any=("embedding.patch",)),
    ),
    labels=eqft.LLRDConfig(decay=0.75),
)

trainable = plan.trainable
frozen = plan.frozen


def loss_fn(trainable, batch):
    model = plan.combine(trainable)
    logits = jax.vmap(lambda x: model(x, key=key, inference=False))(batch["x"])
    return softmax_cross_entropy_with_integer_labels(logits, batch["y"]).mean()
```

Frozen leaves are absent from `plan.trainable`; they are not assigned a zero learning rate. `plan.labels` and
`plan.group_specs` are ready for an external optimizer partition.

Rollfast example:

```python
import rollfast.finetune as rfft

optim = rfft.adamw_from_plan(
    plan,
    total_steps=20_000,
    base_lr=5e-4,
    schedule="warmup_cosine",
    weight_decay=0.05,
    clip_global_norm=1.0,
    accumulation_steps=4,
)
opt_state = optim.init(plan.trainable)
```

For Rollfast Schedule-Free optimizers, combine `optim.eval_params(trainable, opt_state)` with `plan.frozen` for
validation or checkpointing. For EMA/SWA, request named views such as `view="ema"` or `view="swa"` from the same method.
For optimizer-state memory savings, `rfft.adamw8_from_plan` can quantize large, eligible AdamW moment groups while
Meristax still emits the same plan metadata. For sharpness-aware updates, `rfft.make_sam_step`, `rfft.SAMConfig`, and
`rfft.ASAMConfig` wrap a Rollfast base optimizer with an explicit two-pass SAM/ASAM step. For AdaLoRA-style runs,
`rfft.make_adalora_controller` emits fixed-shape rank support masks for Meristax AdaLoRA adapters; use
`eqft.lora_rank_groups` to build controller groups and `eqft.apply_lora_rank_pattern` to apply emitted masks. For LP-FT
or gradual unfreezing, `rfft.reconfigure_optimizer` can migrate compatible optimizer state between two Meristax plans
and report what changed. After optimizer initialization, `rfft.optimizer_state_memory_summary` reports measured state
bytes, including 8-bit state and Kron preconditioner factors. Before initialization,
`rfft.estimate_optimizer_state_memory` can estimate optimizer-family moment state and Kron preconditioner factors from
the Meristax plan without materializing optimizer state. Structured Rollfast optimizers use the same plan:
`rfft.hybrid_aurora_adam_from_plan`, `rfft.hybrid_prism_adam_from_plan`, and `rfft.hybrid_kron_adam_from_plan` compile
Aurora/PRISM/Kron groups without adding a Rollfast dependency to Meristax core. Use `rfft.make_state_checkpoint(...)`
for Rollfast optimizer state; Meristax model and delta serialization remain separate.

PEFT example:

```python
lora_model = eqft.apply_lora(
    model,
    eqft.LoRAConfig(rank=8, alpha=16.0),
    key=key,
)
lora_plan = eqft.prepare_finetune(
    lora_model,
    trainable=eqft.TrainableSpec(mode="peft", method_name="lora"),
)

eqft.save_delta(lora_model, "my_lora.eqft", method="lora")
```

See [docs/finetuning](./docs/finetuning/index.md) for selectors, linear probing, LP-FT, LLRD, PEFT methods,
serialization, and Optax/Rollfast integration examples.

## Predefined Model Variants

Every model family ships convenience constructors that encode the canonical hyperparameters for each published variant.
Under the hood each constructor resolves through a two-level registry: a shared **base config** (e.g. `in_channels=3`)
and a **variant config** (depths, widths, …) that are merged before the model is instantiated. Any key can be overridden
at call time via `**kwargs`.

```python
import jax
import meristax.vision.models as em

key = jax.random.PRNGKey(0)

# Build a predefined variant with default config
model = em.vit_base_patch16_224(key=key)

# Override specific parameters — e.g. fine-tune head size or disable the class token
model = em.vit_small_patch16_224(num_classes=10, key=key)

# Models with pretrained weights accept a `pretrained` flag
model = em.dinov2_vitb14(pretrained=True)
```

### Available variants

| Family                        | Constructors                                                                                                                                                                             |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `VisionTransformer`           | `vit_tiny/small/base/large/huge_patch{16,32}_224`, `vit_huge_patch14_224`, `dinov2_vit{s,b,l,g}14{_reg}`, `dinov3_vit*`, `siglip2_vit*`, `tips_vit*`, `vit5_*`, `lingbot_vit{s,b,l,g}16` |
| `ConvNeXt`                    | `convnext_*`, `convnextv2_*`, `dinov3_convnext_{tiny,small,base,large}_pretrain_lvd1689m`, `eupe_convnext_tiny/small/base`                                                               |
| `AttNet`                      | `attnet_{xxs,xs,s,t1,t2,t3,t4}`                                                                                                                                                          |
| `IFormer`                     | `iformer_{t,s,m,m_faster,l,l_faster}`                                                                                                                                                    |
| `LowFormer`                   | `lowformer_backbone_{b0,b1,b15,b2,b3}`                                                                                                                                                   |
| `ReduceFormer`                | `reduceformer_backbone_{b1,b2,b3}`                                                                                                                                                       |
| `MobileNetv3`                 | `mobilenetv3_{small,large}`                                                                                                                                                              |
| `AudioSpectrogramTransformer` | `ast_{tiny,small,base}_patch16_224`, `ast_base_patch16_384`, `ast_base_patch16_audioset_10_10_0_4593`, `ast_base_patch16_speechcommands_v2_10_10_0_9812`                                 |
| `TabPFN`                      | `tabpfn`, `tabpfn_v3_classifier_*`, `tabpfn_regressor`, `tabpfn_v3_regressor_*`                                                                                                          |
| `T0`                          | `t0`, `t0_alpha`                                                                                                                                                                         |

The LingBot-Vision `lingbot_vit{s,b,l,g}16` constructors accept `pretrained=True` to load the corresponding checkpoint
from Meristax's Hugging Face repository. The source checkpoints and converted weights are subject to the
[LingBot-Vision license](LICENSES/pretrained/README.md#lingbot-vision).

### Extending the variant registry

Each family exposes its internal registry dict and `_build_*` function. You can add your own variants without
subclassing:

```python
from meristax.vision.models.attnet import (
    _ATTNET_REGISTRY,
    _ATTNET_BASE_CFG,
    _build_attnet,
)

_ATTNET_REGISTRY["attnet_custom"] = (
    _ATTNET_BASE_CFG,
    {"depths": [3, 3, 9, 3], "dims": [56, 112, 224, 448], "drop_path_rate": 0.15},
)

model = _build_attnet("attnet_custom", key=jax.random.PRNGKey(0))
```

## Registry System

Meristax exposes registries for layer families and full model classes. Each layer registry follows the same pattern: a
`register_*` decorator and a `get_*` resolver. All model and layer constructors accept string names wherever a class
would normally be passed.

### Available registries

| Registry function      | Layer family           | Exported from                                    |
| ---------------------- | ---------------------- | ------------------------------------------------ |
| `register_attn`        | Attention modules      | `meristax.core.layers`, `meristax.vision.layers` |
| `register_attn_block`  | Transformer blocks     | `meristax.core.layers`, `meristax.vision.layers` |
| `register_ffn`         | Feed-forward networks  | `meristax.core.layers`                           |
| `register_norm`        | Normalisation layers   | `meristax.core.layers`                           |
| `register_act`         | Activation functions   | `meristax.core.layers`                           |
| `register_conv`        | Convolution blocks     | `meristax.vision.layers.convolution`             |
| `register_patch`       | Patch embedding layers | `meristax.vision.layers`                         |
| `register_posemb`      | Positional embeddings  | `meristax.vision.layers`                         |
| `register_downsampler` | Downsampling layers    | `meristax.vision.layers`                         |
| `register_dropout`     | Dropout variants       | `meristax.core.layers`                           |
| `register_mixer`       | SSM / mixer blocks     | `meristax.core.layers`                           |
| `register_se`          | Squeeze-and-excitation | `meristax.vision.layers`                         |
| `register_wavelet`     | Wavelet transforms     | `meristax.vision.layers`                         |
| `register_model`       | Full model classes     | `meristax.registry` or modality model packages   |

Layer resolution is scoped by modality. `meristax.core.layers.get_layer` searches only core registries.
`meristax.vision.layers.get_layer` composes vision registries with the shared core FFN, normalization, dropout, and
mixer families; when a name such as `"attention"` exists in both scopes, the vision resolver deliberately returns the
vision class. Choose the resolver for the intended modality, or use a family resolver such as `get_attn` to avoid
cross-family ambiguity.

Model registration is modality-aware:

```python
from meristax.registry import get_model_cls, register_model


@register_model("mynet", modality="vision")
class MyVisionModel(eqx.Module): ...


assert get_model_cls("mynet", modality="vision") is MyVisionModel
```

If a name exists in more than one modality, pass `modality=` to disambiguate.

### Example: register a custom attention and build a ViT with it

```python
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from jaxtyping import Array, Float, PRNGKeyArray

import meristax.vision.models as em
from meristax.vision.layers import register_attn, register_attn_block

# ── 1. Define and register the attention module ───────────────────────────────


@register_attn("myattn")
class MyAttention(eqx.Module):
    """Minimal scaled dot-product attention (single-head demo)."""

    qkv: eqx.nn.Linear
    proj: eqx.nn.Linear
    dim: int = eqx.field(static=True)

    def __init__(self, dim: int, *, key: PRNGKeyArray, **kwargs):
        self.dim = dim
        k1, k2 = jr.split(key)
        self.qkv = eqx.nn.Linear(dim, 3 * dim, use_bias=False, key=k1)
        self.proj = eqx.nn.Linear(dim, dim, use_bias=False, key=k2)

    def __call__(
        self,
        x: Float[Array, "seq dim"],
        *,
        key: PRNGKeyArray,
        inference: bool = False,
    ) -> Float[Array, "seq dim"]:
        seq, d = x.shape
        qkv = jax.vmap(self.qkv)(x)  # (seq, 3*dim)
        q, k, v = jnp.split(qkv, 3, axis=-1)  # each (seq, dim)
        scale = d**-0.5
        attn = jax.nn.softmax((q @ k.T * scale).astype(jnp.float32), axis=-1).astype(
            x.dtype
        )
        return jax.vmap(self.proj)(attn @ v)


# ── 2. Wrap it in a transformer block and register it ────────────────────────


@register_attn_block("myattnblock")
class MyAttentionBlock(eqx.Module):
    norm1: eqx.nn.LayerNorm
    norm2: eqx.nn.LayerNorm
    attn: MyAttention
    mlp: eqx.nn.MLP

    def __init__(
        self,
        dim: int,
        num_heads: int,  # accepted for API compatibility; ignored here
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ):
        k1, k2 = jr.split(key)
        self.norm1 = eqx.nn.LayerNorm(dim)
        self.norm2 = eqx.nn.LayerNorm(dim)
        self.attn = MyAttention(dim=dim, key=k1)
        self.mlp = eqx.nn.MLP(
            in_size=dim,
            out_size=dim,
            width_size=int(dim * mlp_ratio),
            depth=1,
            key=k2,
        )

    def __call__(
        self,
        x: Float[Array, "seq dim"],
        *,
        key: PRNGKeyArray,
        inference: bool = False,
        **kwargs,
    ) -> Float[Array, "seq dim"]:
        x = x + self.attn(jax.vmap(self.norm1)(x), key=key, inference=inference)
        x = x + jax.vmap(self.mlp)(jax.vmap(self.norm2)(x))
        return x


# ── 3. Plug it into VisionTransformer via its string name ────────────────────

key = jr.PRNGKey(0)
model = em.VisionTransformer(
    img_size=224,
    in_channels=3,
    dim=384,
    patch_size=16,
    num_heads=[6],
    depths=[6],
    num_classes=1000,
    block="myattnblock",  # ← resolved from the registry
    key=key,
)

x = jax.random.normal(key, (3, 224, 224))
logits = model(x, key=key, inference=True)
print(logits.shape)  # (1000,)
```

Re-registering an existing name raises a `ValueError` by default. Pass `force=True` to override:

```python
@register_attn("myattn", force=True)
class MyImprovedAttention(eqx.Module): ...
```

## BlockChunk

`BlockChunk` (from `meristax.vision.layers` or `meristax.core.layers`) is the canonical building block for multi-stage
vision architectures. It groups a sequence of identical blocks with optional positional embedding and downsampling, and
handles stochastic depth scheduling automatically.

```python
from meristax.vision.layers import BlockChunk, get_layer
from meristax.vision.layers.attention import AttentionBlock
from meristax.vision.layers.downsample import ConvNormDownsampler
import jax.random as jr

key = jr.PRNGKey(0)

stage = BlockChunk(
    depth=4,
    in_channels=96,
    out_channels=192,
    module="attentionblock",  # resolved from _ATTN_BLOCK_REGISTRY
    module_kwargs={"dim": 96, "num_heads": 3, "mlp_ratio": 4.0},
    downsampler="convnormdownsampler",  # resolved from _DOWNSAMPLER_REGISTRY
    downsampler_kwargs={},  # in_channels/out_channels injected automatically
    downsample_last=True,  # blocks run first, then downsample
    drop_path=0.1,
    layer_resolver=get_layer,  # resolve strings in the vision scope
    key=key,
)
```

Passing a list of drop-path rates of length `depth` applies them per block. Any list-valued entry in `module_kwargs`
whose length equals `depth` is also spread across blocks (e.g. per-block attention types).

## Language Usage

`meristax.language` provides text encoders and tokenizers. Text tokenization relies on `tensorflow_text`; install
Meristax with the `language` extra:

```bash
pip install "meristax[language,extras]"
```

Zero-shot classification example using TIPS:

```python
import jax
from einops import rearrange

from meristax.language import SentencePieceTokenizer, TextTransformerEncoder
from meristax.serialization import load_weights
from meristax.vision.io import load_image
from meristax.vision.models import tips_vits14_hr
from meristax.utils import PCAVisualizer, normalize, plot_image_and_feature_map

key = jax.random.PRNGKey(42)
image = load_image("./demo.jpg", size=448)
text = [
    "A baby discovering happiness",
    "A computer",
]

image_encoder = tips_vits14_hr(pretrained=True)
text_encoder = TextTransformerEncoder(
    dim=384,
    mlp_ratio=4.0,
    depth=12,
    num_heads=6,
    vocab_size=32000,
    scale_sqrt_depth=True,
    act_layer="relu",
    temperature=0.005497702397406101,
    key=key,
)
text_encoder = load_weights(text_encoder, identifier="tips_vits14_hr_text")

ids, paddings = SentencePieceTokenizer(identifier="sentencepiece_tips").encode(
    text, max_length=64
)

text_embedding = normalize(
    jax.vmap(text_encoder, in_axes=(0, 0, None))(ids, paddings, key)
)
image_embedding = jax.vmap(image_encoder.norm)(image_encoder.features(image, key))
cls_token = normalize(image_embedding[0])
spatial_features = rearrange(
    image_embedding[2:], "(h w) d -> h w d", h=int(448 / 14), w=int(448 / 14)
)

cos_sim = jax.nn.softmax(
    ((cls_token[None, :] @ text_embedding.T) / text_encoder.temperature), axis=-1
)

label_idxs = jax.numpy.argmax(cos_sim, axis=-1)
cos_sim_max = jax.numpy.max(cos_sim, axis=-1)
label_predicted = text[label_idxs[0]]
similarity = cos_sim_max[0]
pca_obj = PCAVisualizer(spatial_features)
image_pca = pca_obj(spatial_features)

plot_image_and_feature_map(
    image.transpose(1, 2, 0),
    image_pca,
    "./out.png",
    "Input Image",
    f"{label_predicted}, prob: {similarity * 100:.2f}%",
)
```

Resulting in such a wonderful result:

![Output of TIPS 0-shot classification](./docs/assets/0-shot.png)

## Saving and Loading Models

Meristax provides utilities for saving models locally and loading pre-trained models from the
[official repository](https://huggingface.co/poiretclement/equimo).

### Saving Models Locally

```python
import hashlib
from pathlib import Path

from meristax.serialization import inspect_checkpoint, save_model

# Save model with compression (creates .tar.lz4 file)
checkpoint_path = save_model(
    Path("path/to/save/model"),
    model,
    model_config,
    torch_hub_cfg,  # can be an empty list; used to track weight provenance
    compression=True,
)

# Save model without compression (creates directory)
save_model(
    Path("path/to/save/model"),
    model,
    model_config,
    torch_hub_cfg,
    compression=False,
)

# Inspect integrity and model compatibility without deserializing weights.
checkpoint = inspect_checkpoint(checkpoint_path, model=model)
assert checkpoint.verified and not checkpoint.legacy
print(checkpoint.weights_sha256)

# The complete archive digest is a distinct packaging identity.
archive_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
```

`save_model` returns the exact path written, including an automatically appended `.tar.lz4` suffix. Given the same
model, metadata, and Meristax/JAX/Equinox versions, compressed saves are byte-identical. The archive uses canonical
metadata JSON, fixed PAX member metadata, and fixed streaming LZ4 frame options; the Equinox-owned parameter stream and
its dtype are unchanged.

### Loading Weights

```python
from pathlib import Path

from meristax.serialization import load_weights
from meristax.vision.models import dinov2_vits14_reg, siglip2_vitb16_256

# Load a pre-trained vision model from the official repository.
model = dinov2_vits14_reg(pretrained=True, dynamic_img_size=True)

# Load a local model (compressed).
model = dinov2_vits14_reg(pretrained=False, dynamic_img_size=True)
model = load_weights(model, path=Path("path/to/model.tar.lz4"))

# Load a local model (uncompressed directory).
model = dinov2_vits14_reg(pretrained=False, dynamic_img_size=True)
model = load_weights(model, path=Path("path/to/model/"))
```

New v2 archives validate their version, model structure, and SHA-256 digest before deserialization. Existing archives
uploaded during the v2 alpha series remain loadable without being regenerated. Meristax v1 archives and the removed
metadata-driven `load_model` API are not part of the v2 compatibility contract. Built-in downloads are also checked
against the SHA-256 digest recorded at the pinned Hugging Face repository revision.

`inspect_checkpoint` accepts a local archive or uncompressed directory and never downloads. Its `weights_sha256` is the
digest of Equinox's serialized parameter stream, not the digest of the complete `.tar.lz4` file.
`CheckpointInfo.verified` means the versioned metadata and parameter digest were validated; passing `model=`
additionally validates its class and array-leaf structure. Schema-less v2-alpha checkpoints fail inspection by default.
An explicit `allow_legacy=True` returns `legacy=True, verified=False` with a computed—but not
metadata-verified—parameter digest. `load_weights` continues to accept those v2-alpha checkpoints with a warning as
required by the v2 compatibility policy.

Constructor parameters are controlled when building the target model:

```python
model = siglip2_vitb16_256(
    pretrained=False,
    dynamic_img_size=True,  # forwarded to VisionTransformer.__init__
)
model = load_weights(model, identifier="siglip2_vitb16_256")
```

Custom models are restored the same way:

```python
class MyNet(eqx.Module): ...


model = MyNet(..., key=key)
model = load_weights(model, path=Path("mynet.tar.lz4"))
```

## List of Pretrained Models

The following models have pretrained weights available in Meristax:

- [ConvNeXt](https://arxiv.org/abs/2201.03545) and [ConvNeXt V2](https://arxiv.org/abs/2301.00808) (66 timm checkpoints)
- [DINOv2](https://arxiv.org/abs/2304.07193)
- [DINOv3](https://arxiv.org/abs/2508.10104) (both ViT and ConvNeXt variants)
- [SigLIP2](https://arxiv.org/abs/2502.14786)
- [TIPS](https://arxiv.org/abs/2410.16512)
- [EUPE](https://arxiv.org/abs/2603.22387) (both ViT and ConvNeXt variants)
- [AST](https://arxiv.org/abs/2104.01778)
- [TabPFN-3](https://arxiv.org/abs/2605.13986)
- [T0-alpha](https://huggingface.co/theforecastingcompany/t0-alpha)
- [LingBot-Vision](https://arxiv.org/abs/2607.05247) (Small, Base, Large, and Giant)
- [SAM 3.1](https://arxiv.org/abs/2511.16719) (the `sam31_multiplex` vision and `sam31_text` text models)

Before using any pretrained weights, review the [pretrained-model license index](LICENSES/pretrained/README.md). It
links the current upstream terms and records when each bundled license snapshot was last checked. Upstream licenses can
change, so the copies in this repository may be outdated; always check the latest upstream version. Reports of stale
terms are welcome as issues or pull requests.

Model identifiers map to filenames in Meristax's
[Hugging Face repository](https://huggingface.co/poiretclement/equimo/tree/8add307d131813078a1707eaa0923b32eac7ba27/models/default).

Published ConvNeXt size factories load the default classifier with `pretrained=True`:

```python
from meristax.vision.models import convnext_atto, convnextv2_atto_fcmae

classifier = convnext_atto(pretrained=True)

# Tagged factories select their checkpoint's architecture and class count.
backbone = convnextv2_atto_fcmae(pretrained=True)
```

All 66 identifiers have named factories. Pretrained factories select exact GELU; tagged factories also select their
classifier size or headless FCMAE configuration. The conversion inventory in [models/convnext.py](models/convnext.py)
maps every identifier to its size and class count. Each archive records its upstream preprocessing configuration and
parity measurements in `metadata.json`.

The experimental catalog currently covers one representative model per modality. Catalog keys use an explicit
`<modality>/<variant>` namespace:

```python
from meristax.catalog import create_model, list_models, model_info

vision_models = list_models(modality="vision", pretrained=True)
info = model_info("vision/dinov2_vits14_reg")
model = create_model(info.key, pretrained=False)
```

Discovery only reports checkpoint availability. It does not download weights; `create_model` does that only when passed
`pretrained=True`. This catalog API and its coverage are experimental during the incremental registry migration.

Catalog-covered pretrained identifiers (validated against catalog data):

<!-- model-catalog:begin -->

- `ast_base_patch16_audioset_10_10_0_4593`
- `tabpfn_v3_classifier_default`
- `t0_alpha`
- `dinov2_vits14_reg`

<!-- model-catalog:end -->

The remaining advertised identifiers are legacy entries not yet covered by the catalog prototype:

- `dinov2_vitb14`
- `dinov3_vits16_pretrain_lvd1689m`
- `dinov3_vitb16_pretrain_lvd1689m`
- `dinov3_vitl16_pretrain_lvd1689m`
- `dinov3_vits16plus_pretrain_lvd1689m`
- `dinov3_vith16plus_pretrain_lvd1689m`
- `dinov3_vit7b16_pretrain_lvd1689m`
- `dinov3_vitl16_pretrain_sat493m`
- `dinov3_vit7b16_pretrain_sat493m`
- `dinov3_convnext_tiny_pretrain_lvd1689m`
- `dinov3_convnext_small_pretrain_lvd1689m`
- `dinov3_convnext_base_pretrain_lvd1689m`
- `dinov3_convnext_large_pretrain_lvd1689m`
- `siglip2_vitl16_512`
- `siglip2_vitso400m16_384`
- `tips_vitg14_lr`
- `lingbot_vits16`
- `lingbot_vitb16`
- `lingbot_vitl16`
- `lingbot_vitg16`
- `ast_base_patch16_speechcommands_v2_10_10_0_9812`
- `tabpfn_v3_classifier_binary`
- `tabpfn_v3_classifier_multiclass`
- `tabpfn_v3_classifier_ood`
- `tabpfn_v3_regressor_default`
- `tabpfn_v3_regressor_mediumdata`
- `tabpfn_v3_regressor_ood`
- `tabpfn_v3_regressor_timeseries`

## Audio

`meristax.audio` provides AST spectrogram models and reusable audio layers. AST inputs are single log-mel spectrograms
shaped `(time, frequency)`, and batch inference can be done with `jax.vmap`.

For the two pretrained variants below, install the checkpoint-faithful waveform path with
`pip install "meristax[audio]"`. It accepts normalized float32 mono or channel-first waveform arrays, resamples them to
16 kHz, and returns the exact `(time, frequency)` input expected by the checkpoint:

```python
import jax
import numpy as np
import meristax.audio.models as am
from meristax.audio import get_ast_preprocessing_spec, preprocess_ast_waveform

variant = "ast_base_patch16_audioset_10_10_0_4593"
spec = get_ast_preprocessing_spec(variant)
waveform = np.zeros(48_000, dtype=np.float32)  # normalized mono at 48 kHz
x = preprocess_ast_waveform(waveform, 48_000, spec=spec)

model = am.ast_base_patch16_audioset_10_10_0_4593(pretrained=True)
logits = model(x, key=jax.random.PRNGKey(0), inference=True)
```

`load_ast_wav(path, spec=spec)` is a thin adapter for local, uncompressed 16-bit PCM WAV files. Multi-channel arrays and
files are averaged to mono. Decoding and preprocessing run on CPU through TorchAudio and are not JAX jittable; model
inference remains JAX-native. Precomputed log-mel inputs remain fully supported without the optional dependency:

```python
import jax
import jax.numpy as jnp
import meristax.audio.models as am

key = jax.random.PRNGKey(0)
model = am.ast_base_patch16_audioset_10_10_0_4593(pretrained=True)

x = jnp.ones((1024, 128))  # (time, frequency)
logits = model(x, key=key, inference=True)
features = model.forward_features(x, key=key, inference=True)
```

Pretrained AST checkpoints currently available:

- `ast_base_patch16_audioset_10_10_0_4593`: Full AudioSet, 10x10 strides, weight-averaged checkpoint.
- `ast_base_patch16_speechcommands_v2_10_10_0_9812`: SpeechCommands V2-35, 10x10 strides, non-averaged checkpoint.

The preprocessing contracts, upstream revisions, dependency comparison, and measured parity tolerances are recorded in
[`docs/audio_preprocessing.md`](./docs/audio_preprocessing.md). Other AST variants intentionally have no raw-waveform
helper until independently pinned.

## Tabular

`meristax.tabular` provides TabPFN-3 models and reusable tabular layers.

```python
import jax
import jax.numpy as jnp
import meristax.tabular.models as tm

key = jax.random.PRNGKey(42)
model = tm.tabpfn_v3_classifier_default(pretrained=True)

x = jnp.ones((12, 5))  # (rows, columns)
y = jnp.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0])
n_train = 8  # Python integer; static context/test slice boundary

predict = jax.jit(
    lambda x, y, n_train: model(x, y, n_train, key=key, inference=True),
    static_argnums=2,
)
log_probs = predict(x, y, n_train)
features = model.forward_features(x, y, n_train, key=key, inference=True)
```

For regression, use `tm.tabpfn_v3_regressor_default(pretrained=True)` or one of the specialized regressor variants. The
regressor returns raw bucket logits; any post-processing to scalar predictions should follow the chosen downstream
regression decoding strategy.

## Time Series

`meristax.timeseries` is experimental and exposes the raw T0 patch-transformer backbone plus `model.predict()` for
upstream-style forecasting. Direct calls accept four arrays shaped `(variates, time)` and return native quantiles shaped
`(variates, ceil(time / patch_size), patch_size, quantiles)`.

```python
import jax.numpy as jnp
import jax.random as jr

import meristax.timeseries.models as tm

key = jr.PRNGKey(0)
model = tm.t0_alpha(pretrained=True, key=key)

values_scaled = jnp.zeros((1, 96), dtype=jnp.float32)
mask = jnp.zeros((1, 96), dtype=jnp.int8)
group_ids = jnp.zeros((1, 96), dtype=jnp.int32)
variate_type = jnp.zeros((1, 96), dtype=jnp.int32)

raw_quantiles = model(
    values_scaled,
    mask,
    group_ids,
    variate_type,
    key=key,
    inference=True,
)
```

Direct backbone calls consume values as supplied. Use `model.predict(context, horizon, quantiles)` for preprocessing,
inverse scaling, forecast extraction, quantile interpolation, and rollout. The [time-series guide](docs/timeseries.md)
defines the input and output contracts.

## Mixed Precision

Meristax follows a strict WYSIWYG policy — modules never silently cast inputs or weights. Cast your model before running
inference:

```python
import jax
import jax.numpy as jnp
import equinox as eqx


def to_bfloat16(tree):
    return jax.tree_util.tree_map(
        lambda leaf: leaf.astype(jnp.bfloat16) if eqx.is_inexact_array(leaf) else leaf,
        tree,
    )


model_bf16 = to_bfloat16(model_fp32)
```

For training, keep float32 parameters and cast inside the loss. Gradients then return in float32 and the optimizer
updates float32 values; bfloat16 parameters drop updates smaller than about 0.4% of their magnitude.

```python
from meristax.core.ops import softmax_cross_entropy_with_integer_labels


@eqx.filter_value_and_grad
def loss_and_grads(model_fp32, images, labels, key):
    model = to_bfloat16(model_fp32)
    keys = jax.random.split(key, images.shape[0])
    logits = jax.vmap(lambda x, k: model(x, key=k, inference=False))(images, keys)
    return softmax_cross_entropy_with_integer_labels(logits, labels).mean()
```

Give the optimizer only the trainable leaves and Meristax's weight-decay mask. `trainable_mask` leaves out buffers, such
as frozen PEFT bases, which weight decay would otherwise change; `weight_decay_mask` leaves biases, norms, layer scales,
state-space dynamics, every other array with at most one axis, position embeddings, and learned class, register,
distillation, and mask tokens undecayed:

```python
import optax
from meristax.core.parameters import trainable_mask, weight_decay_mask

params, static = eqx.partition(model_fp32, trainable_mask(model_fp32))
optimizer = optax.adamw(3e-4, weight_decay=0.05, mask=weight_decay_mask)
opt_state = optimizer.init(params)
```

Differentiate with respect to `params` and rebuild the model with `eqx.combine(params, static)`. Fine-tuning plans apply
the same policy.

Numerically sensitive operations cast locally to float32 and return the model dtype: normalization statistics, rotary
factors, and every softmax. Attention between tokens applies `jax.nn.softmax` to float32 logits. Other softmaxes
(attention pooling, attention-pooling heads, adapter fusion, the tabular decoder, and the `"softmax"` activation) use
`meristax.core.ops.softmax`, whose derivative also stays accurate for highly confident distributions. For the same
reason, use the [`meristax.core.ops` classification losses](docs/finetuning/classification_losses.md). The
[performance notes](docs/performance.md#softmax-precision) give the measurements behind these choices.

On NVIDIA GPUs with TF32 tensor cores (Ampere and newer), JAX's default precision may run float32 matrix multiplications
as TF32. For float32 reference accuracy, run the computation under `jax.default_matmul_precision("highest")`.

On CUDA GPUs, bfloat16 and float16 models can run attention through cuDNN's fused kernel, which saves memory and time on
long sequences. This is experimental, requires inactive attention dropout, and cannot be exported with jax2onnx:

```python
from meristax.core.layers import with_attention_implementation

model = with_attention_implementation(model_bf16, "cudnn")  # "xla" switches back
```

See the [fused-attention measurements](docs/performance.md#fused-attention).

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, verification workflow, and
contributor conventions. For major changes, please open an issue first to discuss what you would like to change.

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

## Citation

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

If you use TabPFN models through Meristax, please also cite the relevant TabPFN work:

```bibtex
@misc{grinsztajn2026tabpfn3technicalreport,
  title = {TabPFN-3: Technical Report},
  author = {L{\'e}o Grinsztajn and Klemens Fl{\"o}ge and Oscar Key and Felix Birkel and Philipp Jund and Brendan Roof and Mihir Manium and Shi Bin and Hoo and Magnus B{\"u}hler and Anurag Garg and Dominik Safaric and Jake Robertson and Benjamin J{\"a}ger and Simone Alessi and Adrian Hayler and Vladyslav Moroshan and Lennart Purucker and Philipp Singer and Alan Arazi and Julien Siems and Jan Hendrik Metzen and Georg Grab and Nick Erickson and Siyuan Guo and Eliott Kalfon and Simon Bing and David Salinas and Clara Cornu and Lilly Charlotte Wehrhahn and Diana Kriuchkova and Kursat Kaya and Lydia Sidhoum and Marie Salmon and Jerry Chen and Madelon Hulsebos and Yann LeCun and Samuel M{\"u}ller and Bernhard Sch{\"o}lkopf and Sauraj Gambhir and Noah Hollmann and Frank Hutter},
  year = {2026},
  eprint = {2605.13986},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2605.13986},
}

@inproceedings{hollmann2023tabpfn,
  title = {TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second},
  author = {Noah Hollmann and Samuel M{\"u}ller and Katharina Eggensperger and Frank Hutter},
  booktitle = {International Conference on Learning Representations},
  year = {2023},
  url = {https://arxiv.org/abs/2207.01848},
}
```
