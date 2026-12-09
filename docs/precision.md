# Mixed Precision and Performance

Meristax models run in whatever dtype their parameters and inputs have: modules never cast weights or inputs behind your
back. This page shows how to run `bfloat16` inference, train with float32 master weights and `bfloat16` compute, build
optimizer masks, keep an EMA copy, and use the GPU-specific knobs: TF32 control, the cuDNN fused-attention kernel, and
gradient checkpointing. Read it before training or serving a model in reduced precision.

## Run Inference in `bfloat16`

Cast every floating-point array of the model, then feed inputs of the same dtype. Integer leaves and static
configuration are left alone.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.vision.models as mxvm
from meristax.core import update_ema_model
from meristax.core.layers import with_attention_implementation
from meristax.core.ops import softmax_cross_entropy_with_integer_labels
from meristax.core.parameters import trainable_mask, weight_decay_mask


def to_bfloat16(tree):
    return jax.tree_util.tree_map(
        lambda leaf: leaf.astype(jnp.bfloat16) if eqx.is_inexact_array(leaf) else leaf,
        tree,
    )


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
model_bf16 = to_bfloat16(model)

images = jr.normal(key, (4, 3, 32, 32))
logits = jax.vmap(lambda x: model_bf16(x, inference=True))(images.astype(jnp.bfloat16))
print(logits.dtype)  # bfloat16
```

Checkpoints load in the dtype they were saved in, so apply the same cast after loading a pretrained model. `save_model`
stores the dtype as it is.

## Train with Float32 Master Weights

For training, keep the parameters in float32 and cast inside the loss. Gradients then arrive in float32 and the
optimizer updates float32 values; `bfloat16` parameters would drop updates smaller than about 0.4% of their magnitude.

Partition the model with `meristax.core.parameters.trainable_mask` first. It selects the floating-point arrays that are
not buffers, so fixed tables and frozen bases never reach the optimizer:

```python
params, static = eqx.partition(model, trainable_mask(model))


@eqx.filter_jit
@eqx.filter_value_and_grad
def loss_and_grads(params, static, images, labels, key):
    model = to_bfloat16(eqx.combine(params, static))
    keys = jr.split(key, images.shape[0])
    logits = jax.vmap(lambda x, k: model(x, key=k, inference=False))(images.astype(jnp.bfloat16), keys)
    return softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), labels).mean()


labels = jnp.array([0, 1, 2, 3])
loss, grads = loss_and_grads(params, static, images, labels, key)
print(loss.dtype, grads.head.weight.dtype)  # float32 float32
```

### Optimizer masks

`weight_decay_mask(tree)` returns `True` for leaves that should decay and can be passed directly as an Optax `mask`. It
leaves undecayed biases, norms, layer scales, state-space dynamics, every array with at most one axis, position
embeddings, and learned class, register, distillation, and mask tokens (`DEFAULT_NO_DECAY_TAGS`); buffers never decay.
Pass `no_decay_tags=` to change the policy.

```python docs-test:requires=optax
import optax

optimizer = optax.adamw(3e-4, weight_decay=0.05, mask=weight_decay_mask)
opt_state = optimizer.init(params)


@eqx.filter_jit
def train_step(params, opt_state, images, labels, key):
    loss, grads = loss_and_grads(params, static, images, labels, key)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return eqx.apply_updates(params, updates), opt_state, loss


params, opt_state, loss = train_step(params, opt_state, images, labels, key)
model = eqx.combine(params, static)
```

Fine-tuning plans from `meristax.finetune` apply the same trainability and weight-decay policy; see
[fine-tuning with Optax](finetuning/with_optax.md).

## Keep an EMA Copy

`meristax.core.update_ema_model(ema_model, current_params, decay=0.9999)` returns a new model whose trainable leaves are
`decay * ema + (1 - decay) * current`. Pass the training model's arrays as `eqx.filter(model, eqx.is_array)`. Buffers
and integer arrays take the current value instead of being averaged, and static fields are kept.

```python
ema_model = model
for step in range(3):
    key, step_key = jr.split(key)
    loss, grads = loss_and_grads(params, static, images, labels, step_key)
    params = jax.tree_util.tree_map(lambda p, g: p - 1e-2 * g, params, grads)
    model = eqx.combine(params, static)
    ema_model = update_ema_model(ema_model, eqx.filter(model, eqx.is_array), decay=0.99)
```

Evaluate the EMA model like any other, with `inference=True`.

## Numerically Sensitive Operations

Meristax computes numerically sensitive operations in at least float32 and casts the result back to the model dtype:
normalization statistics, rotary factors, pooling accumulators, and every softmax. Attention between tokens accumulates
its logits in float32 (`preferred_element_type`, so bfloat16 query-key products are never rounded first) and applies
`jax.nn.softmax` to them. The other softmaxes (attention pooling, attention-pooling heads, adapter fusion, the tabular
decoder, and the `"softmax"` activation) use `meristax.core.ops.softmax`, whose derivative stays accurate for highly
confident distributions. Masks are passed through `where=`, so fully masked rows return zeros instead of NaNs.

Use the [`meristax.core.ops` classification losses](finetuning/classification_losses.md)
(`softmax_cross_entropy_with_integer_labels`, `softmax_cross_entropy_with_logit_targets`) for training objectives, for
the same reason: they keep small losses and gradients that the usual formulas round to zero. The
[performance notes](performance.md#softmax-precision) give the measurements behind these choices. Custom layers should
follow the same rule ([customization](customization.md#write-a-custom-module)).

## Control TF32 on NVIDIA GPUs

On NVIDIA GPUs with TF32 tensor cores (Ampere and newer), JAX's default precision may run float32 matrix multiplications
as TF32, with about three significant digits. For float32 reference accuracy, for example when comparing against
PyTorch, raise the precision for a computation or for the whole process:

```python
with jax.default_matmul_precision("highest"):
    reference = model(images[0], inference=True)
```

Setting the environment variable `JAX_DEFAULT_MATMUL_PRECISION=highest` before starting Python has the same effect
globally. Neither changes results on CPU.

## Fused Attention on GPU

`meristax.core.layers.with_attention_implementation(model, implementation)` returns the model with every attention
module switched to `"cudnn"` or back to `"xla"` (the default). The cuDNN path runs core `Attention`, prefix-tuned
attention, and the tabular attention layers through NVIDIA cuDNN's fused kernel via `jax.nn.dot_product_attention`,
which saves memory and time on long sequences. Parameters and checkpoints are unchanged; the setting is static, so
compiled functions retrace after a switch.

```python
cudnn_model = with_attention_implementation(model_bf16, "cudnn")
xla_model = with_attention_implementation(cudnn_model, "xla")  # switch back, for example before ONNX export
```

The cuDNN kernel is experimental and requires a CUDA GPU, `bfloat16` or `float16` inputs, and inactive attention
dropout. It cannot be exported with jax2onnx. Call the switched model as usual on a GPU:

```python docs-test:skip
@eqx.filter_jit
def predict(model, images):
    return jax.vmap(lambda x: model(x, inference=True))(images)


logits = predict(cudnn_model, images.astype(jnp.bfloat16))
```

The [fused-attention measurements](performance.md#fused-attention) list the covered layers and the measured speedups.

## Gradient Checkpointing

Staged convolutional backbones (`ConvNeXt`, `IFormer`) accept a keyword-only `checkpoint=True` in `__call__`,
`features`, and `intermediate_features`. It wraps every block in `eqx.filter_checkpoint`, so activations are recomputed
in the backward pass instead of stored. `BlockChunk` accepts the same flag for custom architectures
([customization](customization.md#build-stages-with-blockchunk)).

```python
convnet = mxvm.ConvNeXt(depths=[1, 1, 1, 1], dims=[8, 16, 32, 64], num_classes=10, key=key)


def convnet_loss(convnet, image, label, key):
    logits = convnet(image, key=key, inference=False, checkpoint=True)
    return softmax_cross_entropy_with_integer_labels(logits, label)


convnet_grads = eqx.filter_jit(eqx.filter_grad(convnet_loss))(convnet, images[0], labels[0], key)
```

Checkpointing does not change results, only the memory and compute trade-off of the backward pass.
