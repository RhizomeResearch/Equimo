# meristax.core.ops

## Overview

Pure-JAX numerical kernels.

- `scan.py` holds the state-space kernels: a selective scan, segment-sum, chunked SSD for Mamba2, and VSSD non-causal
  linear attention. These kernels take a single example without a batch axis, so callers batch them with `jax.vmap`.
- `probability.py` holds softmax, log-softmax, two cross-entropy losses and a clamped inverse sigmoid. The softmaxes and
  losses compute in at least float32 and use custom JVPs that stay accurate at high confidence.

## Interface

All of the following are re-exported by `meristax.core.ops` ([`__init__.py`](./__init__.py)).

- `[scan.py:selective_scan]`:
  `selective_scan(u (d, l), delta (d, l), A (d, n), B (n, l), C (n, l), D (d,), delta_bias=None, delta_softplus=False) -> (d, l)`
  in `u.dtype`. Scans the decay, drive and readout in sequence order. The recurrence and skip addition use at least
  float32.
- `[_norm.py:l2_norm]` computes Euclidean norms in at least float32 and uses zero as the derivative at an exactly zero
  vector.
- `[scan.py:segsum]`: `segsum(x (..., T)) -> (..., T, T)`, a stable segment-sum matrix. Entries above the diagonal are
  `-inf`.
- `[scan.py:ssd]`:
  `ssd(x (l, h, p), A (l, h), B (l, h, n), C (l, h, n), chunk_size, initial_states=None) -> (Y (l, h, p), final_state (h, p, n))`.
  Chunked structured state-space duality.
- `[scan.py:non_causal_linear_attn]`:
  `non_causal_linear_attn(x (l, h, d), dt (l, h), A (h,), B (l, n), C (l, n), D (h,)) -> (l, h, d)`. VSSD non-causal
  attention duality, used by `Mamba2Mixer` ([../layers/EGM.md](../layers/EGM.md)). Every head reads one state shared by
  all tokens, `C @ (B^T @ (x * dt * A))`, plus `D * x`. `Mamba2Mixer` passes A = exp(A_log) (VSSD's positive token
  weights) and B/C of width `n_groups * d_state`, which, as in VSSD c10de2f `mamba2.py` lines 417-473, form one wider
  shared state.
- `[probability.py:inverse_sigmoid]`: `inverse_sigmoid(x)` in float32, with `x` and `1 - x` at least 1e-3, so the result
  stays within about +/-6.9 and is finite at 0 and 1.
- `[probability.py:softmax]`: `softmax(x, axis=-1, where=None)`. Same signature as `jax.nn.softmax`, computed in at
  least float32, returned in the input's float dtype.
- `[probability.py:log_softmax]`: `log_softmax(x, axis=-1, where=None)`. `axis` must be a single axis. Masked positions
  return `-inf`.
- `[probability.py:softmax_cross_entropy_with_integer_labels]`: `(logits (..., C), labels (...)) -> loss (...)`,
  unreduced, in the logits' dtype.
- `[probability.py:softmax_cross_entropy_with_logit_targets]`:
  `(logits (..., C), target_logits (..., C)) -> loss (...)`, unreduced. Gradients do not flow into the targets
  (`stop_gradient`). For distillation at temperature `T`, divide both inputs by `T` and multiply the loss by `T**2` (per
  the docstring).

## Invariants

- `[probability.py:_softmax_jvp]`: `softmax` has a `custom_jvp`.
  - At most one probability per slice can exceed 0.75. That entry is the anchor, and it is excluded from the centered
    tangent, so its gradient is rebuilt from the other entries rather than computed by subtracting two numbers near 1.
  - Slices without an anchor use the ordinary derivative.
  - Masked entries have probability 0, and fully masked rows return zeros.
- `[probability.py:softmax]`, `[probability.py:log_softmax]` and
  `[probability.py:softmax_cross_entropy_with_integer_labels]` follow the same dtype rule: they compute in
  `result_type(dtype, float32)` and return the input's float dtype. Integer inputs are promoted to float.
  `[probability.py:softmax_cross_entropy_with_logit_targets]` applies that rule to the common dtype of its two inputs,
  `result_type(logits.dtype, target_logits.dtype, 0.0)`, and returns that dtype.
- `[probability.py:_log_softmax_parts]`: exactly one maximum, the first argmax, is left out of the exponential sum and
  added back through `log1p`.
- `[probability.py:softmax_cross_entropy_with_integer_labels]`: input and output contract.
  - It raises `ValueError` unless `labels` is an integer array with shape `logits.shape[:-1]`.
  - Labels outside `[0, classes)` give `NaN` loss. They are evaluated as class 0, so the gradient stays finite once
    those losses are masked, and negative labels never wrap around to another class.
  - A slice whose only finite logit is the label's gives zero loss and zero gradient. A label on a `-inf` logit gives
    `+inf` loss with the finite gradient `softmax(logits) - one_hot(labels)`; a slice whose logits are all `-inf` gives
    `NaN`, and masking that loss leaves zero gradients.
  - In a slice with `+inf` logits, those logits share the probability evenly: they are mapped to `0` and the others to
    `-inf` through `[probability.py:_zero_with_unit_derivative]`, whose unit derivative keeps the gradient
    `p - one_hot(labels)` for that limiting `p`. The loss is `log(count)` for a label on a `+inf` logit and `+inf`
    otherwise.
- `[probability.py:softmax_cross_entropy_with_logit_targets]`: raises `ValueError` if the two inputs have different
  shapes.
- `[probability.py:_cross_entropy_with_logit_targets_jvp]`: this `custom_jvp` takes its tangent from
  `_probability_difference`. The gradient is exactly zero when the logits equal the targets and stays accurate near
  equality.
- `[scan.py:selective_scan]`, `[scan.py:ssd]`: `exp` arguments (`delta * A` and the cumulative sums of `A`) are promoted
  to float32, and outputs are cast back to the input dtype (`u.dtype` or `x.dtype`).
- `[scan.py:ssd]`: raises `ValueError` in these cases:
  - `chunk_size <= 0`;
  - the inputs do not have the documented ranks or matching leading shapes, or `B.shape != C.shape`;
  - the sequence length is not divisible by `chunk_size`;
  - `initial_states` is neither `(h, p, n)` nor `(1, h, p, n)`.
- `[scan.py:non_causal_linear_attn]`: retains the shared state and readout contraction in at least float32 and returns
  the common input dtype.

## Side Effects

- None. Every function is pure JAX, with no global state, randomness, or I/O.

## Verification

- Run:
  `devenv shell -- uv run pytest tests/core/test_probability.py tests/core/test_scan.py tests/core/test_activation.py tests/core/test_mamba.py -q`
- `tests/core/test_mamba.py` exercises `non_causal_linear_attn` through `Mamba2Mixer`.
