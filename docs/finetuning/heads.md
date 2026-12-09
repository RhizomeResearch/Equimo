# Heads and pooling

`meristax.finetune` provides task heads (linear, MLP, multi-label, CTC, projection, attention-pooling) and pooling
modules that turn token or frame features into one vector. This page shows each head and pooling choice on a tiny model,
how to install a head on a backbone with `replace_head` or copy one with `transfer_head`, how heads receive the model's
key and mode, and how head tags decide what `TrainableSpec(mode="head")` trains. For frozen-backbone probes built from
these pieces, see [linear probe](linear_probe.md) and [spatial linear probe](dense_probe.md).

## Setup

The examples use a tiny random-init ViT. It takes one unbatched `(3, 32, 32)` float image; `jax.vmap` batches it.
`model.features(image, inference=True)` returns the `(tokens, dim)` sequence before the final norm, and
`model.forward_features(...)` returns a dictionary with the normalized CLS token `(dim,)`, register tokens, and patch
tokens `(16, dim)`. This ViT has one CLS token and four register tokens (`model.num_prefix_tokens == 5`).

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm

key = jr.PRNGKey(0)
model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=[2],
    depths=[2],
    num_classes=10,
    key=key,
)
image = jr.normal(jr.PRNGKey(1), (3, 32, 32))

tokens = model.features(image, inference=True)  # (21, 32): CLS, 4 registers, 16 patches
outputs = model.forward_features(image, inference=True)
cls = outputs["x_norm_cls_token"]  # (32,)
patches = outputs["x_norm_patchtokens"]  # (16, 32)
keys = jr.split(jr.PRNGKey(2), 8)
```

## Heads

Every head takes one example and returns raw logits or features for it. All heads but `IdentityHead` are called as
`head(x, *, key=None, inference=True)`, so evaluation needs no key; heads with dropout need a key when called with
`inference=False`.

| Head                             | Input                     | Output                              | Notes                                                                                                    |
| -------------------------------- | ------------------------- | ----------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `IdentityHead()`                 | any                       | its input                           | removes a backbone's head                                                                                |
| `LinearHead(in, out)`            | `(..., in)`               | logits `(..., out)`                 | normal(0.02) weights (timm), zero bias; `weight_init="normal_0.01"` (DINOv2/v3 linear eval) or `"zeros"` |
| `MLPHead(in, out)`               | `(..., in)`               | logits `(..., out)`                 | 2 layers, GELU, `hidden_dim` defaults to `in`, `dropout`                                                 |
| `MultiLabelHead(in, out)`        | `(..., in)`               | logits `(..., out)`, one per label  | `bias_prior=p` sets the bias to `logit(p)`                                                               |
| `CTCHead(in, vocab_size)`        | frames `(T, in)`          | per-frame logits `(T, vocab_size)`  | `blank_id` (default 0) records the CTC blank                                                             |
| `ProjectionHead(in, out)`        | `(..., in)`               | features `(..., out)`               | MLP for embedding tasks                                                                                  |
| `ContrastiveProjectionHead(...)` | `(..., in)`               | L2-normalized features `(..., out)` | `l2_normalize=False` keeps the raw projection                                                            |
| `AttentionPoolingClassifierHead` | tokens `(N, in)`, `mask=` | logits `(out,)`                     | learned multi-head query over tokens (`embed_dim=512`)                                                   |
| `LayerNormReadoutHead(in, head)` | `(..., in)`               | the wrapped head's output           | LayerNorm, then `head`                                                                                   |
| `DenseFeatureAdapter(in, out)`   | `(..., in)`               | features `(..., out)`               | last-axis projection for dense features                                                                  |

`LinearHead`'s default, `weight_init="trunc_normal_0.02"`, is timm's head init. timm truncates at -2 and 2, a hundred
standard deviations, so the draw is a plain normal(0.02).

```python
linear = mxft.LinearHead(32, 10, key=keys[0])
mlp = mxft.MLPHead(32, 10, key=keys[1], hidden_dim=64, dropout=0.1)
multilabel = mxft.MultiLabelHead(32, 5, key=keys[2], bias_prior=0.01)
ctc = mxft.CTCHead(32, 30, key=keys[3], blank_id=0)
projection = mxft.ContrastiveProjectionHead(32, 16, key=keys[4])
readout = mxft.LayerNormReadoutHead(32, mxft.LinearHead(32, 10, key=keys[5]))

assert linear(cls).shape == (10,)
assert mlp(cls).shape == (10,)  # inference=True: no dropout, no key
assert mlp(cls, key=keys[6], inference=False).shape == (10,)  # dropout active
assert multilabel(cls).shape == (5,)  # apply jax.nn.sigmoid for probabilities
assert ctc(patches).shape == (16, 30)  # one row per frame
assert jnp.allclose(jnp.linalg.norm(projection(cls)), 1.0, atol=1e-5)
assert readout(tokens[0]).shape == (10,)  # pre-norm CLS token
```

`AttentionPoolingClassifierHead` reads a token matrix rather than a pooled vector. Its `mask` marks valid tokens (`True`
keeps a token), and its attention softmax is computed in at least float32:

```python
attention_head = mxft.AttentionPoolingClassifierHead(
    32, 10, key=keys[7], embed_dim=32, num_heads=4
)
valid = jnp.ones(patches.shape[0], dtype=bool).at[-2:].set(False)  # drop two padded tokens
assert attention_head(patches, mask=valid).shape == (10,)
```

`mxft.make_attention_pool_probe` builds a frozen-backbone probe around this head; see [linear probe](linear_probe.md).

## Pooling

`pool_features(features, pool)` reduces a `(tokens, dim)` array to `(dim,)` by name, or calls a pooling module. The
names and their modules:

| Name               | Module                                  | Result                                                        |
| ------------------ | --------------------------------------- | ------------------------------------------------------------- |
| `"cls"`            | `CLSPool(index=0)`                      | token at `index`                                              |
| `"mean_token"`     | `MeanTokenPool()`                       | mean over all tokens; `mask=` averages valid tokens only      |
| `"mean_patch"`     | `MeanPatchPool(num_prefix_tokens=1)`    | mean over tokens after the prefix (and prompt) tokens         |
| `"cls_patch_mean"` | `CLSPatchMeanPool(num_prefix_tokens=1)` | CLS token concatenated with the patch mean, `(2 * dim,)`      |
| `"mean_frame"`     | `MeanFramePool()`                       | mean over frames, as `MeanTokenPool`, for audio               |
| `"global_avg"`     | `GlobalAveragePool()`                   | mean of a `(C, H, W)` map over space, of `(N, C)` over tokens |
| `"gem"`            | `GeMPool(p=3.0)`                        | generalized mean `mean(clip(x, eps) ** p) ** (1 / p)`         |
| `"last_token"`     | `LastTokenPool()`                       | last token, or the last valid token under `mask=`             |
| `"attention"`      | `AttentionPool(dim, key=...)`           | softmax-weighted mean with a single query vector              |
| `"none"`           | `IdentityPool()`                        | features unchanged                                            |

`"auto"` picks the first token of a `(tokens, dim)` array and leaves a vector unchanged. On raw arrays `pool_features`
has no model, so the named forms use the default arguments and `"mean_patch"` assumes one prefix token. Pass a module
when the tokens carry register tokens. `extract_features`, `FeatureExtractor`, `LinearProbe`, and `make_linear_probe`
instead resolve `"cls"`, `"mean_patch"` and `"cls_patch_mean"` from the model's CLS, distillation, register, and prompt
layout. On the feature dicts of Meristax ViT and AST, every pool reads the final-norm tokens: the names through the
`x_norm_*` entries, and modules and the other names through the normalized sequence (CLS, distillation, register, then
patch tokens, or the model's own order for ViT-5, whose registers follow the patches). So
`MeanPatchPool(num_prefix_tokens=model.num_prefix_tokens, num_suffix_tokens=model.num_suffix_tokens)` matches
`"mean_patch"` on both feature dicts and raw tokens (`num_suffix_tokens` is 0 except on ViT-5). A ViT-5 dict records its
registers as `x_norm_suffix_tokens`, so `pool_features` reads it in the model order for every pool, string pools
included. A pool module's `num_suffix_tokens` (default 0) must match the model's register count: `pool_features` and
`extract_features` raise `ValueError` otherwise, instead of averaging the registers as patches. Models without a class
token raise for `"cls"` and `"cls_patch_mean"`, and their `"auto"` readout is the patch mean. On a raw array, pass the
module yourself:

```python
mean_patch = mxft.MeanPatchPool(num_prefix_tokens=model.num_prefix_tokens)
assert mxft.pool_features(tokens, mean_patch).shape == (32,)
assert mxft.pool_features(tokens, "cls").shape == (32,)
assert mxft.pool_features(tokens, "cls_patch_mean").shape == (64,)
assert mxft.pool_features(tokens, "last_token", mask=jnp.ones(21, dtype=bool)).shape == (32,)

# GeM assumes non-negative features (it clips at eps), as after a ReLU.
assert mxft.GeMPool(p=3.0)(jax.nn.relu(patches)).shape == (32,)
```

`AttentionPool` holds a trainable float32 query. The name `"attention"` instead draws a fresh random query from `key=`
on every call, so it is a fixed random projection rather than a learned pool:

```python
attention_pool = mxft.AttentionPool(32, key=keys[0])  # trainable query
assert attention_pool(patches, mask=valid).shape == (32,)
assert mxft.pool_features(patches, "attention", key=keys[1]).shape == (32,)
```

`pool_features` also accepts the dictionary that `forward_features` returns: `"auto"` and `"cls"` pick the normalized
CLS token (`"auto"` averages it with the distillation token when the dict has one, as AST does), and `"mean_patch"` the
mean of the normalized patch tokens.

```python
assert jnp.allclose(mxft.pool_features(outputs, "auto"), cls)
```

Two mask conventions coexist: the `mask` of pooling modules and heads marks valid tokens, while the padding mask named
by `FeatureSpec.mask_field` marks padding (see [feature specifications](feature_specs.md)).

## Installing a head with `replace_head`

`replace_head(model, head)` swaps the module that the selector resolves to, by default the attribute `head` (or the
single module whose leaves are tagged `head`). It returns a new model and checks that the new head's input width matches
the old head's. With `sample_features=`, it also checks the width of a feature sample and calls the head on it once. On
the ViT, `model.head` receives the pooled `(dim,)` feature, so any head that maps `(dim,)` fits:

```python
classifier = mxft.replace_head(
    model,
    mxft.MLPHead(32, 3, key=keys[2], dropout=0.1),
    sample_features=cls,
)
assert classifier(image, inference=True).shape == (3,)
```

The model hands its `key` and `inference` flag to a head that needs them (a head with dropout above 0, or one wrapping a
layer that needs a key, such as a LoRA wrapper with dropout). The head's dropout therefore runs in training, and a
training call needs a key:

```python
train_a = classifier(image, key=keys[3], inference=False)
train_b = classifier(image, key=keys[4], inference=False)
assert not jnp.allclose(train_a, train_b)  # the head's dropout mask follows the key

try:
    classifier(image, inference=False)  # training mode without a key
except ValueError as error:
    print(error)
```

Since Meristax 3.0, a head with dropout installed this way trains with its dropout. Up to 2.8.1 the model did not pass
its key and mode to the head, which silently skipped its dropout; heads without dropout compute the same program as
before. `mxft.set_dropout_rate` and `mxft.disable_dropout` change the dropout of `MLPHead`,
`AttentionPoolingClassifierHead`, and `DenseFeatureAdapter` along with the model's other dropout layers.

To remove a head and expose pooled features, install `IdentityHead()`:

```python
backbone = mxft.replace_head(model, mxft.IdentityHead())
assert backbone(image, inference=True).shape == (32,)
```

## Copying a head with `transfer_head`

`transfer_head(target_model, source_model)` copies the selected head from one model into another. LP-FT uses it to carry
a head trained on a frozen backbone into the full fine-tuning model ([LP-FT](lpft.md)):

```python
probe_model = mxft.replace_head(model, mxft.LinearHead(32, 3, key=keys[4]))
# ... train probe_model's head ...
stage2_model = mxft.transfer_head(model, probe_model)
assert isinstance(stage2_model.head, mxft.LinearHead)
```

Both functions take `selector=` (an attribute name, a tag, or a `TargetSpec` that resolves to exactly one module) and
`tagger=` for models whose head is not on a `head` path.

## Head tags and `TrainableSpec(mode="head")`

The canonical tagger gives the tag `head` to every leaf under a path part named `head` or `classifier` (and
`class_head`, `mask_head`, `upscale`, `projection_head`). `TrainableSpec(mode="head")` trains exactly those leaves, so a
head installed at `model.head` is selected whatever its type:

```python
plan = mxft.prepare_finetune(classifier, trainable=mxft.TrainableSpec(mode="head"))
assert all(path.startswith("head.") for path in plan.report.target_paths)
print(plan.report.trainable_params, "of", plan.report.total_params)
```

The other modes add head leaves through `train_head=True` (the `TrainableSpec` default): a PEFT plan, for instance,
trains the adapters and the new head together unless you pass `train_head=False`. The same tag decides which leaves
L2-SP treats as new (see [regularization](regularization.md)) and which leaves model merging skips by default (see
[model merging](model_merging.md)). For a model whose head lives elsewhere, pass a `tagger` that tags it `head`, or
declare one on the model with a `parameter_tags(path, leaf)` method (see [selectors](selectors.md)).

Full signatures: [heads and pooling API reference](api/heads-pooling.md).
