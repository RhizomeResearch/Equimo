# Recipes

Recipes are one-call presets over the fine-tuning primitives. Some return a `FineTunePlan` that selects which existing
parameters train (head plus norms, full fine-tuning with layer-wise learning-rate decay, the last blocks); others return
a model with PEFT wrappers applied, which you then plan with `TrainableSpec(mode="peft")`. This page lists every recipe
in `meristax.finetune` and its `audio`, `language`, and `vision` namespaces with a runnable call on a tiny model. Use a
recipe as a baseline, then drop to `prepare_finetune` and the [selectors](selectors.md) when you need a different mask.

## Catalogue

| Recipe                                             | Returns               | Trainable                                                           | Typical use                                          |
| -------------------------------------------------- | --------------------- | ------------------------------------------------------------------- | ---------------------------------------------------- |
| `head_plus_norm(model, config=None)`               | `FineTunePlan`        | head and normalization layers (`HeadPlusNormConfig`)                | cheap baseline above a linear probe                  |
| `full_ft_llrd(model, decay=0.75)`                  | `FineTunePlan`        | everything but the patch embedding, LLRD labels                     | full fine-tuning of a ViT                            |
| `partial_ft_last_k_blocks(model, k="one_third")`   | `FineTunePlan`        | last `k` blocks, head, final norm, LLRD labels                      | small data, limited compute                          |
| `partial_unfreeze(model, config=None)`             | `FineTunePlan`        | last fraction of blocks, head, final norm (`PartialUnfreezeConfig`) | as above, sized by a fraction                        |
| `lpft(...)`                                        | `LPFTRecipe`          | stage 1: head; stage 2: everything (with the trained head)          | linear probe, then fine-tune ([LP-FT](lpft.md))      |
| `lora_transformer(model, key=...)`                 | model                 | LoRA on `attention.qkv` and `attention.proj`                        | default PEFT for transformers                        |
| `lora_transformer_all_linear(model, key=...)`      | model                 | LoRA on every linear layer outside the head                         | higher-capacity LoRA                                 |
| `adapter_transformer(model, key=...)`              | model                 | bottleneck adapters after each block MLP                            | adapter tuning                                       |
| `adaptformer_transformer(model, key=...)`          | model                 | AdaptFormer branches beside each MLP                                | adapter tuning for vision                            |
| `vpt_deep(model, key=...)`                         | `PromptedModel`       | 10 prompt tokens before every block                                 | visual prompt tuning                                 |
| `task_adapter_bank(model, key=..., names=...)`     | model                 | one named adapter per task at each block                            | several tasks on one backbone                        |
| `continued_ssl_adaptation(model, key=...)`         | `ContinuedSSLPlan`    | LoRA, last block, norms                                             | self-supervised adaptation to a new domain           |
| `continued_ssl_trainable_spec(model)`              | `TrainableSpec`       | the mask of `continued_ssl_adaptation`                              | custom continued-SSL plans                           |
| `supervised_after_ssl(model)`                      | `ContinuedSSLPlan`    | LoRA and head                                                       | supervised stage after continued SSL                 |
| `supervised_after_ssl_trainable_spec()`            | `TrainableSpec`       | the mask of `supervised_after_ssl`                                  | custom supervised plans                              |
| `audio.lora_ast`, `audio.adapter_ast`              | model                 | LoRA or adapters on an AST-like encoder                             | audio PEFT                                           |
| `audio.linear_probe_ast`                           | `LinearProbe`         | a linear head (normal(0.01), zero bias) over mean-pooled frames     | audio linear probe                                   |
| `audio.multilabel_tagging_head`, `audio.ctc_head`  | head                  | the new head                                                        | audio tagging, CTC                                   |
| `language.lora_encoder`, `language.prefix_encoder` | model                 | LoRA on attention, or prefixes                                      | text-encoder PEFT                                    |
| `language.projection_head`                         | `ProjectionHead`      | the new head                                                        | text embeddings                                      |
| `vision.make_dense_probe`                          | `DenseProbe`          | a per-patch linear head (normal(0.01), zero bias)                   | segmentation probing ([dense probe](dense_probe.md)) |
| `vision.dense_feature_adapter`                     | `DenseFeatureAdapter` | the adapter                                                         | dense feature projection                             |
| `vision.dense_distillation_config`                 | config                | n/a: four-tap feature distillation preset                           | dense-task distillation                              |
| `vision.eomt_full_finetune(model)`                 | `FineTunePlan`        | the EoMT system except unused backbone leaves, LLRD 0.8             | [EoMT segmentation](eomt.md)                         |
| `vision.pmt_head_finetune(model)`                  | `FineTunePlan`        | PMT decoder and laterals; the ViT stays frozen                      | [PMT segmentation](pmt.md)                           |

## Setup

The examples use a tiny random-init ViT with four blocks. It takes one unbatched `(3, 32, 32)` float image; `jax.vmap`
batches it, and `inference=True` makes calls key-free. `show` prints how many parameters a plan trains.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.audio.models as mxam
import meristax.finetune as mxft
import meristax.language.models as lm
import meristax.vision.models as mxvm

key = jr.PRNGKey(0)
model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=[2],
    depths=[4],
    num_classes=10,
    key=key,
)
image = jr.normal(jr.PRNGKey(1), (3, 32, 32))


def show(name, plan):
    report = plan.report
    print(f"{name}: {report.trainable_params} of {report.total_params} parameters")
```

## Plans over the existing parameters

`head_plus_norm` trains the head and every normalization layer. `HeadPlusNormConfig` toggles the head, norm scales and
biases, all biases (`train_bias`), embeddings, and positional parameters.

```python
show("head + norm", mxft.head_plus_norm(model))
show("head + norm + biases", mxft.head_plus_norm(model, mxft.HeadPlusNormConfig(train_bias=True)))
```

`full_ft_llrd` trains everything except the patch embedding (`freeze_patch_embed=True`) and labels each block for
layer-wise learning-rate decay (`decay=0.75`); the labels feed per-group learning rates in your optimizer (see
[LLRD](llrd.md) and [Optax integration](with_optax.md)). Pass `labels=mxft.LLRDConfig(...)` for other multipliers;
`LLRDConfig.vit_base()` (decay 0.65), `vit_large_or_huge()`, and `audio_transformer()` (0.75) are presets.

```python
plan = mxft.full_ft_llrd(model, decay=0.75)
show("full FT + LLRD", plan)
print(sorted(plan.group_specs))  # one label per depth, decay and no-decay groups
```

`partial_ft_last_k_blocks` trains the last `k` blocks (an integer, or `"one_third"`) plus the head (`train_head`) and
the normalization layers after the last block, such as the final `norm` (`train_norm`), with LLRD labels. As in MAE
partial fine-tuning, the other blocks stay frozen, norms included. `partial_unfreeze` selects the last `fraction` of
blocks (at least `min_blocks`) and can also train the patch and positional embeddings:

```python
show("last 2 blocks", mxft.partial_ft_last_k_blocks(model, k=2))
show("last half", mxft.partial_unfreeze(model, mxft.PartialUnfreezeConfig(fraction=0.5)))
```

`lpft()` returns an `LPFTRecipe`. Stage 1 freezes the backbone, disables its dropout and stochastic depth, and trains
the head; stage 2 copies the trained head into the original model and trains everything. See [LP-FT](lpft.md).

```python
recipe = mxft.lpft()
stage1 = recipe.prepare_stage1(model)
show("LP-FT stage 1", stage1.plan)
# ... train stage1.model's head ...
stage2 = recipe.prepare_stage2(model, stage1.model)
show("LP-FT stage 2", stage2.plan)
```

`prepare_lpft_stage1_model` and `prepare_lpft_stage2_model` return the two stage models without plans.

## PEFT recipes

These return the model with wrappers applied. Plan it with `TrainableSpec(mode="peft", method_name=...)`; the head
trains too unless `train_head=False`. See [PEFT methods](peft_methods.md) for each method.

```python
def peft_plan(adapted, method_name):
    return mxft.prepare_finetune(
        adapted, trainable=mxft.TrainableSpec(mode="peft", method_name=method_name)
    )


keys = jr.split(jr.PRNGKey(2), 6)
lora = mxft.lora_transformer(model, key=keys[0], rank=4)  # alpha=16
show("LoRA qkv/proj", peft_plan(lora, "lora"))

lora_all = mxft.lora_transformer_all_linear(model, key=keys[1], rank=4)
show("LoRA all linears", peft_plan(lora_all, "lora"))
assert type(lora_all.head) is eqx.nn.Linear  # the head trains in full under mode="peft"

adapters = mxft.adapter_transformer(model, key=keys[2], bottleneck=8)  # placement="after_mlp"
show("adapters", peft_plan(adapters, "adapter"))

adaptformer = mxft.adaptformer_transformer(model, key=keys[3], bottleneck=8)
show("AdaptFormer", peft_plan(adaptformer, "adapter"))

prompted = mxft.vpt_deep(model, key=keys[4], num_tokens=4)
show("VPT-deep", peft_plan(prompted, "prompt"))
```

`lora_transformer` takes `target=` (canonical tags, default `("attention.qkv", "attention.proj")`) and `alpha=`.
`adapter_transformer` sizes the bottleneck from the width when `bottleneck=None` (`AdapterConfig` defaults: width / 16,
clamped to 16–64, rounded up to a multiple of 8).

`task_adapter_bank` adds one named serial adapter per task at every block; `set_active_adapter` picks the one used in
the forward pass:

```python
bank = mxft.task_adapter_bank(model, key=keys[5], names=("classify", "count"), bottleneck=8)
count_model = mxft.set_active_adapter(bank, "count")
assert count_model(image, inference=True).shape == (10,)
```

See [adapters](adapters.md) for banks and AdapterFusion.

## Continued self-supervised adaptation

`continued_ssl_adaptation` prepares a target-domain self-supervised stage: by default it applies LoRA (rank 8, alpha 16)
and trains it with the last block and the norms, without the head. It returns a `ContinuedSSLPlan` that wraps the
`FineTunePlan` (`.plan`, `.combine()`) and records the stage name and configuration for saving. `supervised_after_ssl`
then plans the supervised stage on the adapted model, training the LoRA factors and the head.

```python
ssl = mxft.continued_ssl_adaptation(
    model,
    mxft.ContinuedSSLAdaptationConfig(unfreeze_blocks=1),
    key=jr.PRNGKey(3),
)
show("continued SSL", ssl.plan)
print(ssl.stage, dict(ssl.metadata)["unfreeze_policy"])  # continued_ssl_delta last

adapted = ssl.combine()  # after the SSL stage, with its trained leaves
supervised = mxft.supervised_after_ssl(adapted)
show("supervised after SSL", supervised.plan)
```

`continued_ssl_trainable_spec(model, config)` and `supervised_after_ssl_trainable_spec(config)` return the two masks as
`TrainableSpec`s for your own `prepare_finetune` call. `SupervisedAfterSSLConfig(reuse_ssl_delta=False)` applies a new
LoRA instead and then needs a `key`.

## Modality namespaces

### Audio

`mxft.audio` holds presets for AST-like encoders. The tiny Audio Spectrogram Transformer below takes one unbatched
`(time, frequency)` spectrogram, here `(32, 16)`:

```python
ast = mxam.AudioSpectrogramTransformer(
    input_fdim=16,
    input_tdim=32,
    dim=32,
    patch_size=8,
    fstride=8,
    tstride=8,
    num_heads=[2],
    depths=[2],
    num_classes=5,
    key=key,
)
spectrogram = jr.normal(jr.PRNGKey(4), (32, 16))
audio_keys = jr.split(jr.PRNGKey(5), 5)

lora_audio = mxft.audio.lora_ast(ast, key=audio_keys[0], rank=4)
adapter_audio = mxft.audio.adapter_ast(ast, key=audio_keys[1], bottleneck=8)
assert lora_audio(spectrogram, inference=True).shape == (5,)

probe = mxft.audio.linear_probe_ast(ast, in_features=32, out_features=5, key=audio_keys[2])
assert probe(spectrogram).shape == (5,)  # pool="mean_frame" by default

tagging_head = mxft.audio.multilabel_tagging_head(32, 527, key=audio_keys[3])
ctc_head = mxft.audio.ctc_head(32, 30, key=audio_keys[4], blank_id=0)
```

`mxft.audio.mean_frame_pool()` returns a `MeanFramePool`. See [heads and pooling](heads.md) for the heads.

### Language

`mxft.language` holds presets for text encoders. The tiny `TextTransformerEncoder` takes one unbatched sequence of token
IDs and a padding mask of the same length:

```python
text_encoder = lm.TextTransformerEncoder(
    dim=32, mlp_ratio=2.0, depth=2, num_heads=2, vocab_size=100, key=key
)
token_ids = jnp.arange(8)
padding = jnp.zeros(8)

lora_text = mxft.language.lora_encoder(text_encoder, key=jr.PRNGKey(6), rank=4)
prefix_text = mxft.language.prefix_encoder(text_encoder, key=jr.PRNGKey(7), num_prefix_tokens=4)
assert lora_text(token_ids, padding, inference=True).shape == (32,)
assert prefix_text(token_ids, padding, inference=True).shape == (32,)

text_projection = mxft.language.projection_head(32, 16, key=jr.PRNGKey(8))
```

### Vision

`mxft.vision` holds dense-prediction presets and the plans for the two segmentation models. `make_dense_probe` needs an
unpooled patch-token `FeatureSpec` (see [spatial linear probe](dense_probe.md)):

```python
dense_probe = mxft.vision.make_dense_probe(
    model,
    in_features=32,
    out_features=3,
    key=jr.PRNGKey(9),
    feature_spec=mxft.FeatureSpec(
        endpoint="forward_features",
        output_layout="BNC",
        token_selection="patches",
        pooling=None,
        return_metadata=True,
    ),
)
assert dense_probe(image).shape == (3, 4, 4)  # (classes, grid_h, grid_w)

dense_adapter = mxft.vision.dense_feature_adapter(32, 16, key=jr.PRNGKey(10))
distillation = mxft.vision.dense_distillation_config()  # taps 25%, 50%, 75%, 100%
```

`eomt_full_finetune` and `pmt_head_finetune` build the plans for [EoMT](eomt.md) and [PMT](pmt.md). Both models need a
ViT built with `dynamic_img_size=True`:

```python
def segmentation_backbone(local_rope):
    return mxvm.VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=32,
        patch_size=8,
        num_heads=2,
        depths=[2],
        num_classes=0,
        dynamic_img_size=True,
        use_local_pos_embed=local_rope,
        global_pos_embed_reg=True,
        key=key,
    )


eomt = mxvm.EoMT(segmentation_backbone(False), num_classes=3, num_queries=4, num_blocks=1, key=key)
show("EoMT full", mxft.vision.eomt_full_finetune(eomt))  # decay=0.8

pmt = mxvm.PMT(
    segmentation_backbone(True),
    num_classes=3,
    key=key,
    config=mxvm.PMTConfig(dim=32, num_heads=2, hidden_dim=32, taps=(0, 1), num_queries=4, num_blocks=1),
    backbone_id="tiny-example",
)
show("PMT decoder", mxft.vision.pmt_head_finetune(pmt))
```

## Models without block tags: the `tagger` argument

Recipes find heads, norms, attention projections, and block depths through parameter tags. The canonical tagger reads
them from Meristax's path names (`blocks.3.attn.qkv`). A model whose paths carry no such structure, such as an imported
graph with flat dotted layer names, needs a tagger. Every generic recipe that resolves tags takes `tagger=`
(`LPFTRecipe` on its `prepare_*` and `*_plan` methods); 3.0 added it to `lora_transformer`,
`lora_transformer_all_linear`, `adapter_transformer`, `adaptformer_transformer`, `task_adapter_bank`, and the
continued-SSL recipes. `vpt_deep` takes none, as prompts select no parameters, and neither do the `audio` and `language`
presets.

```python
class FlatEncoder(eqx.Module):
    layers: dict[str, eqx.nn.Linear]

    def __init__(self, *, key):
        keys = iter(jr.split(key, 5))
        self.layers = {
            "layer0.attn.qkv": eqx.nn.Linear(16, 48, key=next(keys)),
            "layer0.attn.proj": eqx.nn.Linear(16, 16, key=next(keys)),
            "layer1.attn.qkv": eqx.nn.Linear(16, 48, key=next(keys)),
            "layer1.attn.proj": eqx.nn.Linear(16, 16, key=next(keys)),
            "head": eqx.nn.Linear(16, 3, key=next(keys)),
        }

    def __call__(self, x):
        for depth in range(2):
            q, k, v = jnp.split(self.layers[f"layer{depth}.attn.qkv"](x), 3)
            x = x + self.layers[f"layer{depth}.attn.proj"](q * jax.nn.sigmoid(k) * v)
        return self.layers["head"](x)


def flat_tagger(path, leaf=None):
    """Tag `("layers", "layer1.attn.qkv", "weight")` like `blocks.1.attn.qkv.weight`."""
    parts = []
    for part in path:
        for piece in str(part).split("."):
            if piece.startswith("layer") and piece[5:].isdigit():
                parts += ["blocks", int(piece[5:])]
            else:
                parts.append(piece)
    return mxft.canonical_tags_for_path(tuple(parts), leaf)


flat = FlatEncoder(key=jr.PRNGKey(11))
try:
    mxft.partial_ft_last_k_blocks(flat, k=1)  # the canonical tagger finds no blocks
except ValueError as error:
    print(error)

show("flat, last block", mxft.partial_ft_last_k_blocks(flat, k=1, tagger=flat_tagger))
flat_lora = mxft.lora_transformer(flat, key=jr.PRNGKey(12), rank=2, tagger=flat_tagger)
assert flat_lora(jnp.ones(16)).shape == (3,)
```

Pass the same tagger to `prepare_finetune`, `save_delta`, and the other calls on that model, or declare it once on the
model with a `parameter_tags(path, leaf)` method, which every `tagger=None` default reads (see
[selectors](selectors.md)).

Full signatures: [recipes API reference](api/recipes-profiles.md) and [modality namespaces](api/integrations.md).
