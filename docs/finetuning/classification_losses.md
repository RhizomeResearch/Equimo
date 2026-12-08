# Classification losses and numerical stability

`meristax.core.ops` provides optimizer-independent softmax, log-softmax, and cross-entropy operations based on
[A Fix for Softmax and Cross-Entropy](https://arxiv.org/html/2610.31642v1). Use them for classification and distillation
losses when predictions become confident: they keep small losses and gradients that the usual formulas round to zero.
They support `jit`, `jax.vmap`, and forward, reverse, and higher-order differentiation, compute in at least float32
(float64 when JAX's 64-bit mode is enabled), and return the input floating-point dtype.

## Integer labels

`softmax_cross_entropy_with_integer_labels(logits, labels)` takes logits shaped `(..., classes)` and integer labels
shaped `(...)`, and returns one loss per label:

```python
import jax
import jax.numpy as jnp

from meristax.core.ops import (
    log_softmax,
    softmax,
    softmax_cross_entropy_with_integer_labels,
    softmax_cross_entropy_with_logit_targets,
)

logits = jnp.array([[30.0, 0.0, -5.0], [1.0, 2.0, 3.0]])
labels = jnp.array([0, 2])

loss = softmax_cross_entropy_with_integer_labels(logits, labels)
naive = -jnp.take_along_axis(jax.nn.log_softmax(logits), labels[:, None], axis=-1)[:, 0]
print(loss)  # [9.42e-14, 0.4076]: the confident example keeps a positive loss
print(naive)  # [0.0, 0.4076]: rounded to zero

grads = jax.grad(lambda x: softmax_cross_entropy_with_integer_labels(x, labels).mean())(logits)
assert grads[0, 0] < 0  # the target logit still receives a gradient
```

The loss excludes the target from the exponential sum and combines the non-target log-sum-exp with softplus, so it keeps
a small positive loss and a negative target gradient where ordinary cross-entropy rounds both to zero.
[Query-segmentation training](query_training.md) uses this operation for its classification term.

Reductions and weighting belong to the caller. Edge cases:

- Labels outside `[0, classes)` give NaN instead of wrapping like indices. To ignore such entries, mask their losses
  (for example with `jnp.where`), which also gives them zero gradients.
- A label on a `-inf` logit, such as a class masked out of the logits, gives an infinite loss with the finite gradient
  `softmax(logits) - one_hot(labels)`. A slice whose logits are all `-inf` gives NaN, which masking handles the same
  way.
- `+inf` logits, such as an overflow, share the probability evenly: a label on one of them gives `log(count)`, any other
  label an infinite loss, both with the gradient of that limiting softmax.

## Teacher-logit distillation

`softmax_cross_entropy_with_logit_targets(logits, target_logits)` takes finite student and teacher logits of the same
shape `(..., classes)` and returns a loss of shape `(...)`. Gradients to the target logits are stopped:

```python
student_logits = jnp.array([[2.0, 0.5, -1.0], [0.0, 0.0, 0.0]])
teacher_logits = jnp.array([[2.0, 0.5, -1.0], [3.0, -1.0, 0.0]])

temperature = 4.0
distillation = temperature**2 * softmax_cross_entropy_with_logit_targets(
    student_logits / temperature,
    teacher_logits / temperature,
).mean()

student_grads = jax.grad(lambda s: softmax_cross_entropy_with_logit_targets(s, teacher_logits).sum())(
    student_logits
)
assert jnp.all(student_grads[0] == 0.0)  # identical logits: exactly zero gradient
```

The gradient is exactly zero for identical logits. Near equality, the derivative computes probability differences from
logit differences with `expm1` and `log1p` instead of subtracting separately rounded probabilities; widely separated
logits use a log-ratio form that cannot overflow. The forward value is cross-entropy, so at equality it equals the
teacher's entropy rather than zero.

Pass the teacher's logits, not its probabilities: rounded probabilities cannot recover the lost information. Feature
distillation with MSE or cosine distance (`mxft.feature_distillation_loss`) serves a different objective.

## Softmax and log-softmax

```python
probabilities = softmax(logits, axis=-1)
log_probabilities = log_softmax(logits, axis=-1)

valid = jnp.array([[True, True, False], [True, True, True]])
masked = softmax(logits, axis=-1, where=valid)
assert masked[0, 2] == 0.0
```

`softmax` accepts the axes of `jax.nn.softmax`; `log_softmax` takes one axis. Both accept `where`: masked softmax
entries are zero, masked log-softmax entries are negative infinity, and an entirely masked slice has those outputs and
zero gradients.

`softmax` computes `jax.nn.softmax` in at least float32 and returns the input dtype; only its derivative changes. When
one probability exceeds 3/4, the derivative works with logit differences from that entry, retaining its small gradient
instead of rounding `1 - p` to zero. The correction applies whenever the function is differentiated, including in
modules called with `inference=True`.

Meristax uses it for softmaxes outside token-to-token attention: attention pooling, attention-pooling heads, adapter
fusion, the tabular decoder, and the `"softmax"` activation. Attention between tokens computes `jax.nn.softmax` in
float32, because there the correction costs 5-10% of a ViT training step. The
[performance notes](../performance.md#softmax-precision) give the measurements.

`log_softmax` excludes one maximum from the exponential sum and uses `log1p` for normalization. For probability labels
such as label smoothing, use `-(labels * log_softmax(logits)).sum(axis=-1)`; this does not provide the teacher-logit
cancellation correction:

```python
smoothed = jax.nn.one_hot(labels, 3) * 0.9 + 0.1 / 3
smoothed_loss = -(smoothed * log_softmax(logits)).sum(axis=-1)
```

These operations remain limited by the input dtype's resolution and exponent range: they cannot recover logit
differences already lost during model computation, or gradients that underflow.

## Inference and ONNX export

Softmax's custom derivative adds no operations to a forward-only graph: for float32 inputs, jax2onnx exports the same
graph as for `jax.nn.softmax`, and lower-precision inputs add a cast on each side. The correction needs no
training/inference flag or checkpoint change.

Exporting stable log-softmax or the losses needs separate numerical qualification: jax2onnx 0.15.1 lowers `log1p` to
`Log(Add(x, 1))` and `expm1` to `Sub(Exp(x), 1)`, which lose small-value accuracy. See [Export](../export.md).
