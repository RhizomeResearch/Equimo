# meristax.core.layers

## Overview

This directory holds the shared building blocks that the vision, language, audio, and tabular models assemble.

- **Attention:** multi-head self- and cross-attention, with an XLA path and an opt-in cuDNN fused path, and a pre-norm
  transformer block.
- **Rotary embeddings:** sin/cos factors applied to queries and keys.
- **Feed-forward layers:** `Mlp`, the SwiGLU variants, and a DINO projection head.
- **Normalization:** norms and layer scale.
- **Stochastic depth:** drop-path layers.
- **Mamba2 / VSSD mixer.**
- **Generic containers:** residual wrappers, windowed sequences, and block chunks.
- **Initialization schemes** (`weight_init.py`) that redraw linear and convolution leaves at construction.

Each layer family has a string-keyed registry, so models can name layers in their configs. `get_layer` resolves a name
across the core registries other than activation.

## Interface

The public package surface is `meristax.core.layers.__all__` ([`__init__.py`](./__init__.py)). The entries below mark
names that are not re-exported there.

### Registries

- `[_registry.py:make_register]`: builds `register(name=None, force=False)`, a decorator that stores a class under
  `name.lower()`, or under `cls.__name__.lower()` when no name is given. Not re-exported.
- `[_registry.py:make_get]`: builds `get(module)`, a case-insensitive name lookup. A class passed in is returned
  unchanged. Not re-exported.
- `[_registry.py:_resolve_from_registries]`: an internal helper used across modalities. It looks a name up in several
  `[_registry.py:NamedLayerRegistry]` pairs, optionally with `collision_policy="first"`.
- The per-family registry pairs, listed with the names registered at import:
  - `[activation.py:register_act]` / `[activation.py:get_act]`: any callable. Built-ins: `relu`, `gelu`, `exactgelu`,
    `silu`, `elu`, `sigmoid`, `hard_sigmoid`, `hard_swish`, `softmax` (which is `meristax.core.ops.softmax`), `relu6`.
  - `[attention.py:register_attn]` / `[attention.py:get_attn]`: `attention`.
  - `[attention.py:register_attn_block]` / `[attention.py:get_attn_block]`: `attentionblock`.
  - `[ffn.py:register_ffn]` / `[ffn.py:get_ffn]`: `weightnormlinear`, `dinohead`, `mlp`, `swiglu`, `swiglufused`.
  - `[norm.py:register_norm]` / `[norm.py:get_norm]`: `rmsnormgated`, `layerscale`, `dynamictanh` (`DyT`), `rmsnorm2d`,
    `simplenorm`, `simplenorm2d`, `grn`, `layernorm2d`, plus the Equinox built-ins `layernorm`, `rmsnorm`, `groupnorm`.
  - `[dropout.py:register_dropout]` / `[dropout.py:get_dropout]`: `droppath`, `droppathadd`.
  - `[mamba.py:register_mixer]` / `[mamba.py:get_mixer]`: `mamba2mixer`.
- `[generic.py:get_layer]`: resolves a name across the core registries in this order: attention block, mixer, attention,
  normalization, feed-forward, dropout (`[generic.py:_core_layer_registries]`).

### Attention and rotary

- `[attention.py:Attention]`: multi-head self-attention.
  - Constructor:
    `Attention(dim, num_heads, *, key, qkv_bias, proj_bias, qk_norm, attn_drop, proj_drop, norm_layer, eps, implementation="xla", weight_init="default")`.
  - Call: `__call__(x (..., seq, dim), key=None, inference=None, mask=None, rotary=None)`. `key=None` is valid only
    under `inference=True`.
  - Rotary factors are applied after the optional q/k norms.
- `[attention.py:CrossAttention]`: multi-head attention from query tokens to separate context tokens. Not registered.
  - Constructor: `CrossAttention(dim, num_heads, *, key, kv_dim=dim, internal_dim=dim, implementation="xla")`. Linear
    fields `q` (`dim -> internal_dim`), `k` and `v` (`kv_dim -> internal_dim`) and `proj` (`internal_dim -> dim`), all
    with biases. `head_dim` is a property, `internal_dim // num_heads`.
  - Call:
    `__call__(x (query, dim), context (key, kv_dim), *, values=None, rotary=None, key_rotary=None, key_mask=None, bias=None, key=None, inference=True) -> (query, dim)`.
    Unbatched; batch with `vmap`. `context` holds the keys and `values` defaults to it. `rotary` rotates the projected
    queries and `key_rotary` the projected keys, each unscaled. `key_mask` uses `True` for keys to attend to and `bias`
    is an additive logit bias; both broadcast to `(heads, query, key)`. It has no dropout; `key` and `inference` go to
    the four projections and reach only those replaced by layers that need them.
- `[attention.py:AttentionBlock]`: pre-norm transformer block that computes
  `x + drop_path(ls1(postnorm(attn(prenorm(x)))))`, then `x + drop_path(ls2(mlp(norm(x))))`. `postnorm` is a norm only
  when `post_attention_norm=True`, and `Identity` otherwise.
  - Constructor:
    `AttentionBlock(dim, num_heads, *, key, mlp_ratio=4.0, drop_path=0.0, qkv_bias=True, proj_bias=True, qk_norm=False, attn_drop=0.0, proj_drop=0.0, act_layer="gelu", attn_layer="attention", ffn_layer="mlp", ffn_bias=True, ffn_norm=False, ffn_kwargs={}, norm_layer="layernorm", post_attention_norm=False, init_values=None, eps=1e-5, weight_init="default")`.
  - Call: `__call__(x (seqlen, dim), key=None, inference=None, *, mask=None, attn_mask=None, ffn_mask=None, **kwargs)`.
    `key=None` is valid only under `inference=True`. `rotary` is read from `**kwargs`.
  - Its sublayers are resolved by name through `get_attn`, `get_ffn`, `get_norm` and `get_act`.
- `[attention.py:with_attention_implementation]`: returns the model with every module that has an `implementation` field
  switched to `"xla"` or `"cudnn"`. Parameters are unchanged.
- `[attention.py:AttentionImplementation]`: `Literal["xla", "cudnn"]`. Not re-exported.
- `[attention.py:_fused_attention]`: internal cuDNN path, a wrapper around `jax.nn.dot_product_attention`. Instead of a
  mask, `key_value_seq_lengths` (broadcast to the leading shape `q.shape[:-3]`, a scalar for unbatched inputs) gives the
  number of valid keys packed at the front of each entry, so a variable key count needs no dense mask. `bias` is an
  additive logit bias that broadcasts to `(..., heads, query, key)`.
- `[rotary.py:RotaryFactors]`: holds `sin` and `cos` of shape `(sequence, feature)`, an optional `scale`, and a static
  `layout` (`[rotary.py:RotaryLayout]`: `"split_half"` or `"interleaved"`).
- `[rotary.py:apply_rotary]`: applies unscaled factors to one tensor along `sequence_axis=-2`.
- `[rotary.py:apply_rotary_qk]`: rotates queries and keys together. When `scale` is set, it multiplies `q` and divides
  `k` by it.
- `[rotary.py:make_1d_rotary_factors]`: builds factors with frequencies `1 / theta^(2i/F)`.
- `[rotary.py:insert_rotary_identity]`: inserts `count` identity rows (`sin=0`, `cos=1`) at `index`, for example for
  prefix tokens.

### Feed-forward

- `[ffn.py:Mlp]`:
  `Mlp(in_dim, *, key, out_dim, hidden_dim, act_layer="gelu", norm_layer=None, dropout_rate, bias, eps, weight_init="default")`.
  It computes `fc1 -> act -> optional norm -> dropout -> fc2 -> dropout`, with an optional `mask` of shape
  `(seqlen, 1)`.
- `[ffn.py:LinearStack]`:
  `LinearStack(in_features, hidden_features, out_features, num_layers, *, key, act_layer="relu")`. Linear layers in
  `layers`, with the activation between them, applied over the last axis of an input of any rank. It has no dropout or
  norm and is not registered, because it does not take the `ffn_layer` arguments.
  `LinearStack.__call__(x, *, key=None, inference=None)` applies layer `i` through `[_apply.py:_apply_module_last_dim]`
  at site `i` of `key`, so a layer that needs them (a PEFT wrapper with dropout) gets its key and mode; a caller hands
  each stack its own key `[ffn.py:LinearStack.__call__]`. `layer_norm` reaches any rank through `_apply_module_last_dim`
  without a key.
- `[ffn.py:SwiGlu]` and `[ffn.py:SwiGluFused]`: SwiGLU FFNs. The hidden width is `int(hidden_dim * 2 / 3)`, rounded up
  to a multiple of `align_to` (default 8). The fused variant uses a single `w12` projection and matches the DINOv2 giant
  model. Both take `weight_init="default"`; `w12` is redrawn as 2 chunks.
- `[ffn.py:DINOHead]`: `fc1 -> act -> fc2 -> act -> fc3 -> L2 normalize -> WeightNormLinear`. Its `key` and `inference`
  reach only `fc1`, `fc2` and `fc3` when they are replaced by layers that need them.
- `[ffn.py:WeightNormLinear]`: weight-normalized linear layer `x @ (g * v / ||v||).T`.

### Initialization

Not re-exported from `meristax.core.layers.__all__`; import from `meristax.core.layers.weight_init`.

- `[weight_init.py:WeightInit]`:
  `Literal["default", "timm", "jax", "torch_mha", "trunc_normal", "torchvision_mobilenet"]`.
  - `default`: the Equinox draw, PyTorch's `uniform(±1/sqrt(fan_in))`.
  - `timm`: `normal(0.02)` weights and zero biases for every linear role (timm `init_weights_vit_timm`, whose absolute
    `trunc_normal_` bounds never bind).
  - `jax`: `xavier_uniform` kernels, zero qkv/proj biases, `normal(1e-6)` MLP biases, a zero head, and `lecun_normal`
    convolutions with zero bias (big_vision and TIPS Scenic).
  - `torch_mha`: `xavier_uniform` over the fused qkv weight and zero qkv/proj biases (`nn.MultiheadAttention`).
  - `trunc_normal`: `timm` extended to convolutions and transposed convolutions: `normal(0.02)` weights and zero biases
    (timm/official ConvNeXt, iFormer, AttNet, EfficientViT `init_modules` as copied by LowFormer 661dd34 and used by
    ReduceFormer at EfficientViT 5375cf9).
  - `torchvision_mobilenet`: `kaiming_normal_(mode="fan_out")` convolutions (fan-out `out * prod(kernel)`, ignoring
    groups), `normal(0.01)` linears, zero biases; transposed convolutions keep the default (torchvision MobileNetV3
    init).
- `[weight_init.py:init_linear]`: `init_linear(linear, weight_init, role, *, key, chunks=1)`, `role` in
  `qkv`/`proj`/`mlp`/`head`. Under `jax` each of the `chunks` row blocks is drawn as its own xavier projection.
- `[weight_init.py:make_linear]`:
  `make_linear(in_features, out_features, weight_init, role, *, use_bias=True, key, chunks=1)` equals
  `init_linear(eqx.nn.Linear(in_features, out_features, use_bias=use_bias, key=key), weight_init, role, key=key, chunks=chunks)`.
  It draws the Equinox `Linear` only for `default`, and for `torch_mha` outside the `qkv` role, the only cases where
  `init_linear` keeps any of its leaves; otherwise it builds an `eqx.filter_eval_shape` `Linear` and skips that draw.
  `Attention` (qkv, proj) and `Mlp`/`SwiGlu`/`SwiGluFused` build their linears with it.
- `[weight_init.py:init_conv]`: takes `Conv` or `ConvTranspose`; `trunc_normal` redraws either, `jax` (`lecun_normal`)
  and `torchvision_mobilenet` redraw `Conv` only, each with a zero bias; the other schemes keep the default draw.
  Equinox's `ConvTranspose` draw bounds by `in_channels / groups` where PyTorch uses `out_channels / groups`, so a port
  that keeps PyTorch's transposed-conv default with unequal channel counts redraws it itself (SAM 3.1's
  `sam3/_reference_init.py:conv_transpose`).
- `[weight_init.py:init_weights]`: `init_weights(tree, weight_init, *, key)` redraws every `Linear`, `Conv` and
  `ConvTranspose` in a tree, user-supplied modules included, each from its own split key, with linears in the `mlp`
  role. It is the PyTorch `self.apply(_init_weights)` counterpart; unlike `weight_init_kwargs`, it does not spare custom
  layers. Use `init_linear` for the role-dependent `jax`/`torch_mha` schemes.
- `[weight_init.py:xavier_uniform]`: PyTorch's `xavier_uniform_` for one `(out, in)` array, shared by the tabular
  attention projections and SAM 3.1's reference init.
- `[weight_init.py:weight_init_kwargs]`: returns `{"weight_init": ...}` when the layer's constructor declares
  `weight_init`, or when it takes `**kwargs` and a base Module class declares it; otherwise `{}`.
- `[weight_init.py:check_weight_init]`: raises `ValueError` for an unknown scheme name.

### Normalization

- `[norm.py:LayerScale]`: per-channel `gamma` applied along `axis`. `gamma` is tagged `block.layer_scale`, which keeps
  it out of weight decay by default.
- `[norm.py:maybe_layer_scale]`: returns `Identity` when `init_values is None`. Not re-exported.
- `[norm.py:RMSNormGated]`: RMS norm with an optional gate `z` multiplied in before normalizing.
- `[norm.py:DyT]`: dynamic tanh, `tanh(alpha * x) * weight + bias`.
- Channel-first `(C, H, W)` norms that normalize over axis 0 at each pixel: `[norm.py:RMSNorm2d]`,
  `[norm.py:LayerNorm2d]`, `[norm.py:SimpleNorm2d]`.
- `[norm.py:layer_norm]`: `layer_norm(norm, x)` applies an `eqx.nn.LayerNorm` over the last axis of an input of any rank
  in float32 and returns the input dtype. Not re-exported.
- `[norm.py:SimpleNorm]`: uncentered norm that uses the Bessel-corrected variance.
- `[norm.py:GRN]`: global response normalization. It is the identity at initialization.
- `SimpleNorm`, `SimpleNorm2d` and `GRN` are registered but not re-exported.

### Drop-path, mixer, and containers

- `[dropout.py:DropPath]`: stochastic depth for one unbatched example: a single draw zeroes the whole input with
  probability `p`, otherwise it is rescaled by `1 / (1 - p)`.
- `[dropout.py:DropPathAdd]`: returns `x1 + x2`, or `x1` alone when the branch is dropped. `x2` is not rescaled.
- `[dropout.py:split_drop_path]`: maps a float or a 1- or 2-element list to two rates. Any other list length raises
  `AssertionError`. Not re-exported.
- `[mamba.py:Mamba2Mixer]`: VSSD's non-causal SSD Mamba2 mixer (YuHengsss/VSSD c10de2f) over a square token grid
  `(h*w, dim)`: an odd `d_conv`x`d_conv` depthwise Conv2d (default 3) over x, B and C, and one state shared by every
  token and head, weighted by `dt * exp(A_log)` (`n_groups` only widens B and C to `n_groups * d_state`, as in VSSD),
  followed by `norm(y) * z` (`RMSNormGated` applies `SiLU(z)` before normalizing). It uses
  `meristax.core.ops.non_causal_linear_attn` ([../ops/EGM.md](../ops/EGM.md)). `dt_bias`, `A_log` and `D` are tagged
  `ssm`, which keeps them out of weight decay by default. The softplus time steps and exponential decay factors stay in
  float32 through their product; the mixer restores the activation dtype before normalization.
- `[generic.py:Residual]`: computes `drop_path(x, ls(module(x)))`. The wrapped module receives `key` and `inference`
  only when `pass_args=True`.
- `[generic.py:WindowedSequence]`: pads a `(C, H, W)` input to a multiple of `window_size`, runs the blocks on each
  window with `vmap`, then crops back.
- `[generic.py:BlockChunk]`: `posemb -> optional downsample -> blocks -> optional downsample_last`.
  - String layer types are resolved through `layer_resolver`, which defaults to `get_layer`. Its type,
    `[generic.py:LayerResolver]`, maps a name or class to a class and is not re-exported.
  - `intermediate_features(...)` returns `(x, selected block outputs)`.
  - `__call__` and `intermediate_features` take keyword-only `key=None` (valid only under `inference=True`) and accept
    keyword-only `checkpoint=False`, wrapping each block in `eqx.filter_checkpoint` when `True`, and pass extra keywords
    to every block, which is how `rotary` and `mask` reach them.
- `[generic.py:make_transformer_block_chunk]`: builds a transformer `BlockChunk`, or returns `None` when `depth <= 0`.
  Takes `weight_init="default"`. Not re-exported.
- `[generic.py:count_chunk_blocks]`: total number of blocks in a sequence of chunks. Not re-exported.

## Invariants

### Registries

- `[_registry.py:make_register]`: names are stored lowercased. A duplicate name raises `ValueError` unless `force=True`,
  which overwrites the entry silently. Registering a class that does not subclass `eqx.Module` raises `TypeError`.
  `[activation.py:register_act]` accepts any callable, without a type check.
- `[_registry.py:make_get]`, `[activation.py:get_act]`: an unknown name raises `ValueError` listing the available names.
- `[_registry.py:_resolve_from_registries]`: the same applies across registries. A name found in several of them raises
  `ValueError` ("ambiguous") unless `collision_policy="first"`, and `[generic.py:get_layer]` passes no policy. A name
  with no match raises `ValueError`.
- `[norm.py:_NORM_REGISTRY]`, `[activation.py:_ACT_REGISTRY]`: the built-in entries are assigned straight into the dict,
  so the duplicate check does not run for them.

### Attention

- `[attention.py:Attention.__init__]`: `dim` must be divisible by `num_heads` (an `assert`).
  `[attention.py:_check_implementation]` raises `ValueError` unless the implementation is `"xla"` or `"cudnn"`.
- `[attention.py:Attention]`: `dim`, `num_heads`, `head_dim` and `implementation` are static fields. Changing
  `implementation` triggers a retrace. `eqx.tree_at` cannot change it, so `[attention.py:with_attention_implementation]`
  rebuilds modules with `object.__new__`.
- `[attention.py:Attention.__call__]`: the XLA path is the reference behavior for attention numerics.
  - Logits accumulate in float32 (`preferred_element_type=jnp.float32`, so bfloat16 q·k is never rounded) before they
    are scaled by `1 / sqrt(head_dim)`.
  - The softmax is `jax.nn.softmax(..., where=allowed)`. It does not use `meristax.core.ops.softmax`.
  - Probabilities are cast back to `x.dtype`, so fully masked rows get zero probability mass.
  - `rotary.feature_dim` must equal `head_dim`, or `ValueError` is raised.
- `[attention.py:CrossAttention.__call__]`: follows the `Attention` XLA numerics: float32-accumulated logits
  (`preferred_element_type`) scaled by `1 / sqrt(head_dim)`, then `bias` added in float32, then
  `jax.nn.softmax(..., where=key_mask)` and a cast back to `x.dtype`. Fully masked query rows attend to nothing and
  return `proj`'s bias. With `implementation="cudnn"`, `mask` and `bias` go to `_fused_attention`. `internal_dim` must
  be divisible by `num_heads`, or `ValueError` is raised.
- `[attention.py:_broadcast_attention_mask]`: any nonzero mask entry counts as allowed. A mask with the same rank as `x`
  gets a head axis inserted at `-3`. A mask that cannot broadcast raises `ValueError`.
- `[attention.py:_fused_attention]` (cuDNN path) has these requirements:
  - Query and key/value sequence lengths are zero-padded to multiples of 64 (`_CUDNN_SEQUENCE_MULTIPLE`), because the
    backward kernel needs it. The output is sliced back to the query length.
  - Masks and biases are expanded to every head, because a broadcast head axis fails under `vmap` (jax-ml/jax#34920).
    The padding is filled with `False` and zeros.
  - The kernels add `bias` in the dtype of `q`, so the cuDNN path rounds it to bfloat16 or float16 first, where the XLA
    path of `CrossAttention` adds it in float32.
  - Fully masked rows are zeroed, because cuDNN returns the mean value for them. Entries whose `key_value_seq_lengths`
    is 0 are zeroed too. Passing both a mask and lengths raises `ValueError`.
  - Inputs must be bfloat16 or float16, or `ValueError` is raised.
  - The kernel needs head widths that are multiples of 8 and at most 128. The code does not validate this.
  - `[attention.py:_check_cudnn_dropout]` rejects attention dropout that is active.
  - The cuDNN path cannot be exported with jax2onnx (per the `with_attention_implementation` docstring).
- `[attention.py:AttentionBlock.__init__]`: does not pass `implementation` to `attn_layer`, so a newly built block uses
  the XLA path. Use `with_attention_implementation` to switch it afterwards.
- `[attention.py:AttentionBlock.__call__]`: `attn_mask` and `ffn_mask` default to `mask`. A non-`None` `ffn_mask` is
  passed to the feed-forward layer, so it raises `TypeError` with `[ffn.py:SwiGlu.__call__]` or
  `[ffn.py:SwiGluFused.__call__]`, which take no `mask`. Of its other keywords it forwards only `rotary`, when not
  `None`, to the attention layer, and silently drops the rest.

### Initialization

- Schemes redraw `qkv` (3 chunks), `proj`, `fc1`/`fc2`, `w1`/`w2`/`w3` and `w12` (2 chunks) once in the constructor,
  from the key that built each linear. No key splits are added, so `"default"` is bit-identical to the plain Equinox
  draw, and shapes, dtypes and tree structure are unchanged under every scheme.
- `[attention.py:AttentionBlock.__init__]` and `[generic.py:make_transformer_block_chunk]` pass `weight_init` only to
  layers that declare it, or that take `**kwargs` and subclass a layer that declares it; any other layer keeps its own
  init. In `AttentionBlock`, a `weight_init` entry in `ffn_kwargs` overrides the block's scheme for the feed-forward
  layer. An unknown name raises `ValueError`.

### PRNG keys and drop-path

- Layers called on vectors go through `[_apply.py:_apply_linear]` (nested `vmap`) or
  `[_apply.py:_apply_module_last_dim]` (leading axes flattened), which keep the program each call site traced before. A
  layer with a truthy `_needs_key` attribute is instead called as `module(v, key=k, inference=inference)` with one key
  per vector, split from `site_key(key, site, inference=inference)` where `key` is the calling method's own key; without
  a key, or under `inference=True`, it gets only `inference`. Threaded hosts: `Attention` (`qkv` site 0 through
  `_project_qkv(x, *, key=None, inference=None)`, `proj` site 1), `CrossAttention` (`q`, `k`, `v`, `proj`: 0 to 3),
  `Mlp`, `SwiGlu`, `SwiGluFused`, `DINOHead`, `Mamba2Mixer` and `LinearStack` (layer `i` at site `i`).
  `[_apply.py:_apply_layers]` applies a layer, or each layer of an `eqx.nn.Sequential`, through `_apply_linear` with
  layer `i` at site `i`, for hosts holding small position MLPs or projection stacks. The `meristax.finetune` heads,
  adapter modules and PEFT wrappers set `_needs_key` when they or a layer they wrap use dropout, so these hosts hand
  them the key and mode to pass on.
- `[attention.py:CrossAttention.__call__]` takes `key=None` and uses it only for projections that need it.
- `[attention.py:Attention.__call__]`, `[attention.py:AttentionBlock.__call__]`, `[ffn.py:Mlp.__call__]`,
  `[ffn.py:SwiGlu.__call__]`, `[ffn.py:SwiGluFused.__call__]`, `[generic.py:Residual.__call__]`,
  `[generic.py:BlockChunk.__call__]`, `[generic.py:BlockChunk.intermediate_features]` and
  `[generic.py:WindowedSequence.__call__]` default `key=None` and split keys with `meristax.core._prng.split_for_mode`.
  - `key=None` is valid only under static `inference=True`. Otherwise `ValueError` is raised.
- `[dropout.py:DropPath]`, `[dropout.py:DropPathAdd]`: both are declared `strict=True`. `inference=None` falls back to
  `self.inference`, and `p == 0` acts as inference. At `p == 1` in training, they return zeros and `x1` respectively
  without a key. Otherwise, in training they raise `RuntimeError` without a key. `[dropout.py:_drop_probability]`
  requires `p` to be a concrete scalar in `[0, 1]`.

### Normalization

- `[norm.py:RMSNormGated]`, `[norm.py:DyT]`, `[norm.py:RMSNorm2d]`, `[norm.py:SimpleNorm]`, `[norm.py:SimpleNorm2d]`,
  `[norm.py:GRN]`, `[norm.py:LayerNorm2d]`: compute in at least float32 (`LayerNorm2d` uses
  `promote_types(x.dtype, float32)` and casts affine parameters to that dtype) and return the input dtype. `eps` is a
  static field on all of them except `DyT`, which accepts and ignores `eps` so it can be built as
  `norm_layer(dim, eps=eps)`. `RMSNormGated` promotes `x` before multiplying by `z` so large FP16 gate products remain
  finite.
- `[norm.py:LayerScale.__call__]`: raises `ValueError` on a channel mismatch, and casts `gamma` to `x.dtype`.
- `[norm.py:GRN.__call__]`: guards the `sqrt` gradient at 0 with `jnp.where`.
- `[ffn.py:DINOHead.__call__]`: L2-normalizes in float32 with `+1e-12` in the denominator, then casts back.
  `[ffn.py:WeightNormLinear.__call__]` uses the same finite norm derivative at zero. A zero weight row uses a unit
  divisor so it can receive a gradient.

### Rotary

- `[rotary.py:RotaryFactors.__init__]`: raises `ValueError` unless `sin` and `cos` are 2-D with the same shape and
  dtype, the feature dim is even and nonzero, the layout is valid, and `scale` (when set) has the same shape.
- `[rotary.py:apply_rotary]`: rejects scaled factors, since scaled factors must be applied to Q and K together.
- `[rotary.py:_apply_rotary_unscaled]`: raises `ValueError` if `x` does not match the factors' feature dim or sequence
  length. The computation runs in the factors' dtype. `[rotary.py:apply_rotary]` and `[rotary.py:apply_rotary_qk]` cast
  the result back to the input dtype.
- `[rotary.py:make_1d_rotary_factors]`, `[rotary.py:insert_rotary_identity]`: validate their arguments and raise
  `ValueError` on invalid input.

### Mixer and containers

- `[mamba.py:Mamba2Mixer.__init__]`: `int(dim * expand)` must be a multiple of `head_dim`, or `ValueError` is raised. An
  even `d_conv` raises `ValueError`, because VSSD's `(d_conv - 1) // 2` padding keeps the grid only for odd kernels.
- `[mamba.py:Mamba2Mixer.__call__]`: the length must be a perfect square (h = w = isqrt(l)), else `ValueError`, as
  `PosCNN` does. It computes `A = exp(A_log)` (VSSD's `ssd_positve_dA`) and `softplus(dt + dt_bias)` in float32, then
  casts both back to the input dtype. Its `key` and `inference` reach only `in_proj` (site 0) and `out_proj` (site 1),
  and only when they are replaced by layers that need them. `key` defaults to `None` and `inference` to `False`; it
  draws no randomness itself, so a keyless call runs in either mode unless a replaced projection needs a key.
- `[generic.py:BlockChunk.__init__]`: requires `module` or `downsampler` (an `assert`). A `drop_path` sequence whose
  length is not `depth` raises `ValueError`. List-valued `module_kwargs` entries of length `depth` are spread across the
  blocks.
  - `downsample_last` and `downsampler_needs_key` are static fields.
- `[generic.py:WindowedSequence.__init__]`: a `drop_path` list whose length is not `depth` raises `ValueError`. Inner
  blocks are always built with `window_size=0`.

### Constructor keywords

- `[attention.py:Attention.__init__]`, `[attention.py:AttentionBlock.__init__]`, `[ffn.py:DINOHead.__init__]`,
  `[ffn.py:Mlp.__init__]`, `[ffn.py:SwiGlu.__init__]`, `[ffn.py:SwiGluFused.__init__]` and
  `[mamba.py:Mamba2Mixer.__init__]`: unknown keywords are accepted through `**kwargs` and silently ignored.

## Side Effects

- Importing the package fills the module-global registries listed under Interface:

  - `[activation.py:_ACT_REGISTRY]`
  - `[attention.py:_ATTN_REGISTRY]`
  - `[attention.py:_ATTN_BLOCK_REGISTRY]`
  - `[ffn.py:_FFN_REGISTRY]`
  - `[norm.py:_NORM_REGISTRY]`
  - `[dropout.py:_DROPOUT_REGISTRY]`
  - `[mamba.py:_MIXER_REGISTRY]`

  The `register_*` decorators mutate these registries at runtime. Other modalities depend on these names. Membership in
  `_NORM_REGISTRY` also gives the leaves an instance holds directly the `norm` tag in `meristax.core.parameters` masks
  and fine-tuning tags, unless their field declares tags; the registry is read when the tags are computed.

- `[generic.py:_core_layer_registries]`: imports the attention, ffn and mamba modules when it is called rather than when
  `generic.py` is imported, which already imports the dropout and norm modules.

- Randomness comes only from keys the caller passes in: dropout in `[attention.py:Attention]`, `[ffn.py:Mlp]`,
  `[ffn.py:SwiGlu]` and `[ffn.py:SwiGluFused]`, `[dropout.py:DropPath]` / `[dropout.py:DropPathAdd]` masks, and
  parameter initialization in constructors such as `[mamba.py:Mamba2Mixer.__init__]`.

- There is no I/O, no printing and no host callback.

## Verification

- Run:
  `devenv shell -- uv run pytest tests/core/test_attention.py tests/vision/test_attention.py tests/core/test_weight_init.py tests/core/test_activation.py tests/core/test_dropout.py tests/core/test_ffn.py tests/core/test_generic.py tests/core/test_norm.py tests/core/test_mamba.py tests/core/test_rotary.py tests/core/test_apply.py tests/core/test_registry.py tests/test_registry.py -q`
