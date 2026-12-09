# Customization and Registries

Meristax models are assembled from layers that are looked up by name in per-family registries, so a custom attention,
block, or norm can be plugged into an existing architecture by registering it and passing its name. This page covers the
model and layer registries, building staged networks with `BlockChunk`, defining model variants, and the conventions a
custom module should follow (keys, `inference`, precision, buffers). Read it when you want to change an architecture
rather than only its hyperparameters.

## Register a Model Class

`meristax.registry.register_model(name=None, force=False, modality=None)` is a class decorator that stores an
`eqx.Module` subclass under a lowercased `(name, modality)` key; without `name` it uses the lowercased class name.
`get_model_cls(name, modality=None)` resolves it, and passes a class through unchanged. Every built-in model class is
registered under its modality (`"vit"` and `"convnext"` under `"vision"`, `"ast"` under `"audio"`, and so on).

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

import meristax.vision.models as mxvm
from meristax.core.factory import build_model_variant
from meristax.core.parameters import buffer, trainable_mask, weight_decay_mask
from meristax.registry import get_model_cls, register_model
from meristax.vision.layers import BlockChunk, get_layer, register_attn, register_attn_block


@register_model("tinynet", modality="vision")
class TinyNet(eqx.Module):
    linear: eqx.nn.Linear

    def __init__(self, in_features: int, out_features: int, *, key: PRNGKeyArray):
        self.linear = eqx.nn.Linear(in_features, out_features, key=key)

    def __call__(self, x, key=None, inference=None):
        return self.linear(x)


assert get_model_cls("tinynet", modality="vision") is TinyNet
assert get_model_cls("vit", modality="vision") is mxvm.VisionTransformer
```

Registering a class that is not an `eqx.Module` raises `TypeError`, and registering an existing `(name, modality)` pair
raises `ValueError` unless `force=True`. When the same name exists under several modalities, `get_model_cls` without
`modality=` raises `ValueError`; pass `modality=` to choose. Names may contain only letters, digits, `_`, and `-`.

## Layer Registries

Each layer family has a `register_*` decorator and a `get_*` resolver. Registration stores the class under its
lowercased name (or the class name), and a duplicate name raises `ValueError` unless `force=True`. Resolvers are
case-insensitive, pass classes through unchanged, and raise `ValueError` listing the available names for an unknown
string.

| Module                               | Registries                                                                                                                                                                                                                                                  |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `meristax.core.layers`               | `register_attn`, `register_attn_block`, `register_ffn`, `register_norm`, `register_act`, `register_dropout`, `register_mixer`                                                                                                                               |
| `meristax.vision.layers`             | Vision `register_attn` and `register_attn_block`, `register_patch`, `register_posemb`, `register_downsampler`, `register_se`, `register_wavelet`; re-exports the core `register_ffn`, `register_norm`, `register_act`, `register_dropout`, `register_mixer` |
| `meristax.vision.layers.convolution` | `register_conv` (convolution blocks and stems)                                                                                                                                                                                                              |
| `meristax.audio.layers`              | `register_patch` (spectrogram patch embeddings), `register_layer` (generic audio layers)                                                                                                                                                                    |
| `meristax.tabular.layers`            | Tabular `register_attn` and `register_attn_block`, `register_preprocessor`, `register_embedding`, `register_decoder`, `register_layer`; re-exports the core `register_ffn`                                                                                  |
| `meristax.timeseries.layers`         | `register_layer`                                                                                                                                                                                                                                            |
| `meristax.core.implicit`             | `injectors.register_injector`, `stabilizers.register_stabilizer`, `strategies.register_strategy` (Deep Equilibrium components)                                                                                                                              |

The vision and tabular attention registries are separate from the core ones: `meristax.vision.layers.register_attn`
writes to the vision registry, which vision models such as `VisionTransformer` read. Register a layer in the registry of
the model family that will resolve it.

### String-based layer resolution

Constructors accept a registered name wherever they take a layer class: `norm_layer="layernorm"`,
`act_layer="exactgelu"`, `block="attentionblock"`. Each modality also has a `get_layer` that searches several registries
at once, scoped to that modality:

- `meristax.core.layers.get_layer` searches only core registries.
- `meristax.vision.layers.get_layer` searches the vision registries, then the shared core families. When a name exists
  in both, the vision entry wins.
- The audio, tabular, and time-series `get_layer` search their own registry first, then the core registries.

Pick the resolver of the modality you build for, or a family resolver such as `get_attn` or `get_norm` to target one
registry.

```python
print(get_layer("convnextblock"))  # a vision-only convolution block
try:
    get_layer("not-a-layer")
except ValueError as error:
    print(str(error)[:60])  # Layer 'not-a-layer' not found in the vision layer scope. ...
```

## Plug a Custom Attention into a ViT

A registered attention can replace the default inside the standard `AttentionBlock` through `attn_layer=`, and a
registered block can replace the whole block through `block=`. `VisionTransformer` resolves both names in the vision
registries.

An attention module receives the block's keyword arguments (`dim`, `num_heads`, `qkv_bias`, `proj_bias`, `qk_norm`,
`attn_drop`, `proj_drop`, `norm_layer`, `eps`, `key`) and is called on `(sequence, dim)` tokens with `key`, `inference`,
and optionally `mask` and `rotary`. Accept what you do not use with `**kwargs`. A layer whose constructor declares
`weight_init`, or that subclasses such a layer (for example `meristax.core.layers.Attention`) and forwards `**kwargs` to
it, also receives the model's initialization scheme (`"timm"` for `VisionTransformer`). Other layers, like the one
below, keep their own initialization. `ffn_kwargs={"weight_init": ...}` gives the feed-forward layer its own scheme.
This applies to `VisionTransformer`-family models. Convolutional and hybrid backbones whose reference initializes with
`self.apply(_init_weights)` (ConvNeXt, IFormer, AttNet, FasterViT, Mlla, Vssd, LowFormer, ReduceFormer, MobileNetv3)
redraw every linear and convolution layer after construction, including those of custom stems, modules and attention
layers. This one is single-head for brevity, and accumulates its logits and computes its softmax in float32 as
Meristax's own attention does, so bfloat16 query-key products are not rounded before the cast:

```python
@register_attn("myattn")
class MyAttention(eqx.Module):
    qkv: eqx.nn.Linear
    proj: eqx.nn.Linear

    def __init__(self, dim: int, *, key: PRNGKeyArray, **kwargs):
        key_qkv, key_proj = jr.split(key)
        self.qkv = eqx.nn.Linear(dim, 3 * dim, use_bias=False, key=key_qkv)
        self.proj = eqx.nn.Linear(dim, dim, use_bias=False, key=key_proj)

    def __call__(
        self,
        x: Float[Array, "seq dim"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ) -> Float[Array, "seq dim"]:
        q, k, v = jnp.split(jax.vmap(self.qkv)(x), 3, axis=-1)
        logits = jnp.matmul(q, k.T, preferred_element_type=jnp.float32) * x.shape[-1] ** -0.5
        weights = jax.nn.softmax(logits, axis=-1).astype(x.dtype)
        return jax.vmap(self.proj)(weights @ v)


key = jr.PRNGKey(0)
image = jr.normal(key, (3, 32, 32))
vit_config = dict(img_size=32, in_channels=3, dim=32, patch_size=8, num_heads=[2], depths=[2], num_classes=10)

model = mxvm.VisionTransformer(**vit_config, attn_layer="myattn", key=key)
print(model(image, inference=True).shape)  # (10,)
```

A custom block receives the ViT's block arguments (`dim`, `num_heads`, `mlp_ratio`, `drop_path`, the resolved
`attn_layer`, `ffn_layer`, `norm_layer`, `act_layer`, and more) and is called with `key`, `inference`, and keyword
extras such as `rotary` and `mask`:

```python
@register_attn_block("myattnblock")
class MyAttentionBlock(eqx.Module):
    norm1: eqx.nn.LayerNorm
    norm2: eqx.nn.LayerNorm
    attn: MyAttention
    mlp: eqx.nn.MLP

    def __init__(self, dim: int, mlp_ratio: float = 4.0, *, key: PRNGKeyArray, **kwargs):
        key_attn, key_mlp = jr.split(key)
        self.norm1 = eqx.nn.LayerNorm(dim)
        self.norm2 = eqx.nn.LayerNorm(dim)
        self.attn = MyAttention(dim, key=key_attn)
        self.mlp = eqx.nn.MLP(dim, dim, width_size=int(dim * mlp_ratio), depth=1, key=key_mlp)

    def __call__(
        self,
        x: Float[Array, "seq dim"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ) -> Float[Array, "seq dim"]:
        x = x + self.attn(jax.vmap(self.norm1)(x), key=key, inference=inference)
        return x + jax.vmap(self.mlp)(jax.vmap(self.norm2)(x))


model = mxvm.VisionTransformer(**vit_config, block="myattnblock", key=key)
print(model(image, inference=True).shape)  # (10,)
```

Registration is global to the process. Re-registering a name raises `ValueError`; pass `force=True` to replace the entry
on purpose, for example when re-running a notebook cell:

```python
@register_attn("myattn", force=True)
class MyAttention(MyAttention):
    pass
```

Your layers own their `key` and `inference` handling: follow the [conventions below](#write-a-custom-module) so they
keep working with `inference=True` and no key.

## Build Stages with `BlockChunk`

`BlockChunk` (from `meristax.vision.layers` or `meristax.core.layers`; the same class) is the building block of staged
architectures. It runs `posemb -> downsampler -> depth blocks`, or the blocks first with `downsample_last=True`, and
schedules stochastic depth across its blocks.

- `module` and `module_kwargs` build `depth` blocks. Transformer blocks take `dim` in `module_kwargs`, convolution
  blocks `channels`.
- `downsampler` and `downsampler_kwargs` build the downsampler; `in_channels` and `out_channels` are injected into its
  arguments.
- `drop_path` is one rate for every block or a list of length `depth`. Any other list-valued `module_kwargs` entry of
  length `depth` is also spread one value per block (for example per-block attention types).
- `init_values`, when not `None`, is passed to every block as its layer-scale initialization.
- String layer names are resolved by `layer_resolver`, which defaults to the core `get_layer`; pass the vision
  `get_layer` to use vision layers.

```python
stage = BlockChunk(
    depth=2,
    in_channels=8,
    out_channels=16,
    module="convnextblock",
    module_kwargs={"channels": 16},
    downsampler="convnormdownsampler",
    drop_path=[0.0, 0.1],
    layer_resolver=get_layer,
    key=key,
)

features = jr.normal(key, (8, 16, 16))  # (channels, height, width)
out = stage(features, key=key, inference=True)
print(out.shape)  # (16, 8, 8)

checkpointed = stage(features, key=key, inference=True, checkpoint=True)
selected, outputs = stage.intermediate_features(features, key=key, inference=True, indices=[0])
```

`BlockChunk.__call__` and `intermediate_features` take keyword-only `key=None`, which is valid only under
`inference=True`; training calls need a key. `checkpoint=True` wraps each block in `eqx.filter_checkpoint` to trade
compute for activation memory, and extra keywords such as `rotary` or `mask` are forwarded to every block.
`intermediate_features` returns the final output and the selected block outputs.

## Model Variants

Each published variant has a factory function that builds its canonical configuration. Factories merge three levels: a
family base configuration, the variant's configuration, then your keyword overrides, which win. Pass overrides to adapt
a variant without copying it:

```python
shallow = mxvm.convnext_atto(depths=[1, 1, 1, 1], dims=[8, 16, 32, 64], num_classes=5, key=key)
print(shallow(image, inference=True).shape)  # (5,)
```

To define a named variant of your own, call the factory machinery directly.
`build_model_variant(model_cls, registry, variant, *, pretrained=False, key=None, **overrides)` takes a mapping of
variant names to `(base_cfg, variant_cfg)` pairs and builds
`model_cls(**(base_cfg | variant_cfg | overrides), key=key)`; with `pretrained=True` it then loads the published
checkpoint named after the variant (or its `pretrained_identifiers` entry), and raises `ValueError` before construction
when no such checkpoint is published. Variants you define yourself therefore build only with `pretrained=False`.

```python
MY_VARIANTS = {
    "convnext_shallow": (
        {"in_channels": 3},
        {"depths": [1, 1, 2, 1], "dims": [8, 16, 32, 64], "drop_path_rate": 0.05},
    ),
}


def convnext_shallow(**overrides):
    return build_model_variant(mxvm.ConvNeXt, MY_VARIANTS, "convnext_shallow", **overrides)


model = convnext_shallow(num_classes=10, key=key)
print(model(image, inference=True).shape)  # (10,)
```

The merged configuration shares nested lists with the registry; pass `deepcopy_cfg=True` if your model mutates them.
Factories that also accept `pretrained=True` are listed with their identifiers in [pretrained models](pretrained.md).

| Model class                   | Factories                                                                                                                                                                                              |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `VisionTransformer`           | `vit_{tiny,small,base,large}_patch{16,32}_224`, `vit_huge_patch{14,16}_224`, `vit5_{small,base,large,xlarge}`, `dinov2_*`, `dinov3_vit*`, `siglip2_*`, `tips_*`, `eupe_vit*`, `lingbot_vit{s,b,l,g}16` |
| `ConvNeXt`                    | `convnext_*`, `convnextv2_*`, `dinov3_convnext_*`, `eupe_convnext_{tiny,small,base}`                                                                                                                   |
| `AttNet`                      | `attnet_{xxs,xs,s,t1,t2,t3,t4}`                                                                                                                                                                        |
| `IFormer`                     | `iformer_{t,s,m,m_faster,l,l_faster}`                                                                                                                                                                  |
| `LowFormer`                   | `lowformer_backbone_{b0,b1,b15,b2,b3}`                                                                                                                                                                 |
| `ReduceFormer`                | `reduceformer_backbone_{b1,b2,b3}`                                                                                                                                                                     |
| `MobileNetv3`                 | `mobilenetv3_{small,large}`                                                                                                                                                                            |
| `DEQ`                         | `deq_convnext_t`                                                                                                                                                                                       |
| `Sam3`                        | `sam31_multiplex`                                                                                                                                                                                      |
| `CausalTextTransformer`       | `meristax.language.sam31_text`                                                                                                                                                                         |
| `AudioSpectrogramTransformer` | `ast_{tiny,small,base}_patch16_224`, `ast_base_patch16_384`, `ast_base_patch16_audioset_10_10_0_4593`, `ast_base_patch16_speechcommands_v2_10_10_0_9812`                                               |
| `TabPFN`                      | `tabpfn`, `tabpfn_regressor`, `tabpfn_v3_classifier_*`, `tabpfn_v3_regressor_*`                                                                                                                        |
| `T0`                          | `t0`, `t0_alpha`                                                                                                                                                                                       |

Vision factories live in `meristax.vision.models`, AST in `meristax.audio.models`, TabPFN in `meristax.tabular.models`,
and T0 in `meristax.timeseries.models`. Some families have no factory, such as `FasterViT`, `Mlla`, `Vssd`, `SHViT`,
`PartialFormer`, `EoMT`, and `PMT`; build them from their class (see the [vision guide](vision.md)).

## Write a Custom Module

Modules you register become part of models that the rest of Meristax (fine-tuning, serialization, mixed precision,
export) operates on. Follow the same conventions as the built-in layers:

- **Unbatched inputs.** Process one example; callers batch with `jax.vmap`.
- **Keys and `inference`.** Accept `key=None` and `inference=None`. When `inference is True` use no randomness and do
  not require a key; otherwise split the key you receive for each stochastic sublayer. Raise a clear error when a key is
  needed and missing rather than substituting a fixed key.
- **Precision.** Compute numerically sensitive operations (attention logits and softmax, normalization statistics,
  pooling accumulators) in at least float32 and cast back to the input dtype; see [mixed precision](precision.md).
- **Static tables are computed, not stored.** Values that follow from static configuration (rotary frequencies,
  coordinate grids, sinusoidal tables) belong in a property that recomputes them, so they never become parameters and
  never drift under weight decay.
- **Stored arrays that are not trained are buffers.** Declare them with `meristax.core.parameters.buffer()` and read
  them through `jax.lax.stop_gradient`. Optimizers update every inexact array leaf they are given, and weight decay
  moves a leaf even when its gradient is stopped; `trainable_mask` and `weight_decay_mask` exclude buffers.

```python
class RandomFourierFeatures(eqx.Module):
    projection: Float[Array, "features dim"] = buffer()  # fixed at init, never trained
    scale: Float[Array, " features"]
    dim: int = eqx.field(static=True)

    def __init__(self, dim: int, features: int, *, key: PRNGKeyArray):
        self.dim = dim
        self.projection = jr.normal(key, (features, dim))
        self.scale = jnp.ones(features)

    @property
    def phases(self) -> Float[Array, " features"]:
        # Follows from the static shape, so it is recomputed rather than stored.
        return jnp.linspace(0.0, jnp.pi, self.projection.shape[0])

    def __call__(self, x: Float[Array, " dim"], key=None, inference=None) -> Float[Array, " features"]:
        projection = jax.lax.stop_gradient(self.projection)
        return self.scale * jnp.cos(projection @ x + self.phases)


rff = RandomFourierFeatures(dim=4, features=6, key=key)
print(trainable_mask(rff))  # projection=False, scale=True
print(weight_decay_mask(rff))  # projection=False; scale is a vector, so it is not decayed either
```

Partition with `eqx.partition(model, trainable_mask(model))` before building an optimizer state, as shown in
[mixed precision](precision.md#train-with-float32-master-weights).
