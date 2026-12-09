# Linear Probe

Linear probing freezes a pretrained backbone and trains only a new head on its features. It is the cheapest transfer
baseline and the first stage of [LP-FT](lpft.md). This page builds probes with `make_linear_probe` (pooled features and
a linear or custom head) and `make_attention_pool_probe` (a trainable attention-pooling classifier over tokens). For a
per-patch readout that keeps the spatial grid, use the [spatial linear probe](dense_probe.md).

## Building a probe

`make_linear_probe` replaces the backbone's head with an identity head and attaches a `LinearHead`, so
`TrainableSpec(mode="head")` selects only the new head. Pass an executable [`FeatureSpec`](feature_specs.md) to fix the
endpoint, token selection, and pooling; without one, the heuristic route infers them from the model.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm
from meristax.core.ops import softmax_cross_entropy_with_integer_labels

key = jr.PRNGKey(0)
backbone = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=10,
    key=key,
)
images = jr.normal(jr.PRNGKey(1), (4, 3, 32, 32))  # (batch, C, H, W)
labels = jnp.array([0, 1, 2, 3])

cls_features = mxft.FeatureSpec(
    endpoint="forward_features",
    output_layout="BNC",
    token_selection="cls",
    pooling=None,
)
probe = mxft.make_linear_probe(
    backbone,
    in_features=backbone.dim,
    out_features=10,
    key=jr.PRNGKey(2),
    feature_spec=cls_features,
)
plan = mxft.prepare_finetune(probe, trainable=mxft.TrainableSpec(mode="head"))
print(plan.report.target_paths)  # ('head.linear.weight', 'head.linear.bias')

logits = jax.vmap(probe)(images)  # (4, 10); inference=True by default
```

A probe call takes one example and `key=None, inference=True` keywords; batch it with `jax.vmap`.

## Training the head

Differentiate only `plan.trainable`. This plain-JAX SGD step needs no optimizer library; see
[Optax integration](with_optax.md) for per-group learning rates and weight decay:

```python
def loss_fn(trainable, frozen, images, labels):
    model = eqx.combine(trainable, frozen)
    logits = jax.vmap(model)(images)
    return softmax_cross_entropy_with_integer_labels(logits, labels).mean()


@eqx.filter_jit
def sgd_step(trainable, frozen, images, labels, learning_rate=0.1):
    loss, grads = eqx.filter_value_and_grad(loss_fn)(trainable, frozen, images, labels)
    trainable = jax.tree.map(lambda p, g: p - learning_rate * g, trainable, grads)
    return trainable, loss


trainable = plan.trainable
for _ in range(5):
    trainable, loss = sgd_step(trainable, plan.frozen, images, labels)
trained_probe = plan.combine(trainable)
```

Because the backbone is frozen and deterministic, you can also cache features once with `mxft.FeatureExtractor` and
train a head on the cached arrays.

## Pooling choices and custom heads

For ViT-like backbones, `pool="cls_patch_mean"` concatenates the class token with the mean of the patch tokens, so the
head input width is `2 * dim`. Register and distillation tokens are excluded from the patch mean when the model
publishes that metadata. It raises `ValueError` for a backbone without a class token. On Meristax ViT and AST the
readout uses the normalized CLS and patch tokens, as in DINOv2 linear evaluation. Pooling modules passed as `pool=` read
the same normalized tokens, and a prompted ViT (`apply_prompts`) is probed on its normalized `forward_features()`.
Without `head=`, the probe's head is `LinearHead(..., weight_init="normal_0.01")`: `normal(0.01)` weights with a zero
bias, as in DINOv2 and DINOv3 linear evaluation. A bare `LinearHead` keeps timm's `normal(0.02)`. To train a fresh
normalization layer for the concatenated readout, wrap the head with `LayerNormReadoutHead`:

```python
head = mxft.LayerNormReadoutHead(
    2 * backbone.dim,
    mxft.LinearHead(2 * backbone.dim, 10, key=jr.PRNGKey(3)),
)
probe = mxft.make_linear_probe(
    backbone,
    in_features=2 * backbone.dim,
    out_features=10,
    key=jr.PRNGKey(3),
    pool="cls_patch_mean",
    head=head,
)
print(probe(images[0]).shape)  # (10,)
```

When a custom head exposes inspectable linear widths, `make_linear_probe` checks them against `in_features` and
`out_features` and raises `ValueError` on a mismatch, instead of producing logits of an undeclared width.

## Attention-pooling probe

`AttentionPoolingClassifierHead` is a FINO-style classifier for token features: an input projection, `LayerNorm`, a
learned multi-head query attending over projected keys and values, dropout, and a final classifier. It differs from the
`AttentionPool` pooling policy, which is a lightweight readout without a classifier. The head consumes one example's
tokens, with an optional `mask` that marks valid tokens:

```python
tokens = jr.normal(jr.PRNGKey(4), (16, 2 * backbone.dim))  # (num_tokens, features)
attention_head = mxft.AttentionPoolingClassifierHead(
    in_features=2 * backbone.dim,
    out_features=10,
    key=jr.PRNGKey(5),
    embed_dim=32,
    num_heads=4,
)
print(attention_head(tokens, inference=True).shape)  # (10,)
```

`make_attention_pool_probe` builds the token matrix from the backbone. With `n_last_blocks=n` it calls
`intermediate_features(...)` and concatenates the patch tokens of the last `n` blocks along the feature axis, so
`in_features = n * dim`. A prompted backbone (`apply_prompts`) works too: each layer output is normalized with the
base's final norm (`intermediate_features(..., apply_norm=True)`) and read at the prompt layout, like the final
features. Without `n_last_blocks` it reads `x_norm_patchtokens` from `forward_features()`; for a prompted backbone
(`apply_prompts`), whose `forward_features()` is the normalized prompted sequence, it reads the same CLS and patch
tokens at the prompt layout, adding the prompts to the patches only with `exclude_prompt_tokens_from_pool=False`:

```python
deep_probe = mxft.make_attention_pool_probe(
    backbone,
    in_features=2 * backbone.dim,
    out_features=10,
    key=jr.PRNGKey(6),
    n_last_blocks=2,
    embed_dim=32,
    num_heads=4,
)
final_layer_probe = mxft.make_attention_pool_probe(
    backbone,
    in_features=backbone.dim,
    out_features=10,
    key=jr.PRNGKey(7),
    embed_dim=32,
    num_heads=4,
    prepend_cls_token=True,
)
plan = mxft.prepare_finetune(deep_probe, trainable=mxft.TrainableSpec(mode="head"))
print(deep_probe(images[0]).shape, final_layer_probe(images[0]).shape)  # (10,) (10,)
```

`prepend_cls_token=True` prepends the (concatenated) class token before the patch tokens, and `l2_normalize_cls=True`
L2-normalizes it first, matching FINO's optional class-token normalization. `embed_dim` and `num_heads` default to 512
and 8.

## Pretrained backbones

The same calls apply to a pretrained backbone. DINOv2 weights are distributed under their own license; see
[pretrained licenses](../../LICENSES/pretrained/README.md).

```python docs-test:network
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm

backbone = mxvm.dinov2_vits14_reg(pretrained=True)
probe = mxft.make_linear_probe(
    backbone,
    in_features=backbone.dim,
    out_features=10,
    key=jr.PRNGKey(0),
    feature_spec=mxft.FeatureSpec("forward_features", "BNC", "cls", None),
)
logits = probe(jr.normal(jr.PRNGKey(1), (3, 518, 518)))  # normalized RGB image
plan = mxft.prepare_finetune(probe, trainable=mxft.TrainableSpec(mode="head"))
```

A complete offline script is in
[`examples/finetuning/linear_probe_vit.py`](../../examples/finetuning/linear_probe_vit.py).
