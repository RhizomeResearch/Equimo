# meristax.vision.layers

## Overview

Vision-specific Equinox layers: attention variants and attention blocks, convolution blocks, patch embeddings, stems and
downsamplers, positional embeddings (learned, Swin MLP, RoPE, depthwise-conv), squeeze-and-excitation, and Haar wavelet
downsampling. Each family owns a name-keyed registry so models can name layers by string. `get_layer` resolves a name
across the vision registries and the shared `meristax.core.layers` registries. The package `__init__.py` also re-exports
shared core layers (activation, dropout, FFN, generic, Mamba mixer, norm) so models can import everything from
`meristax.vision.layers`.

## Interface

### Registries and resolution

- `get_layer(name_or_cls)`: resolves a string through, in order, vision attention blocks, core attention blocks,
  convolution, mixer, positional embedding, downsampler, patch, vision attention, core attention, normalization,
  feed-forward, dropout, squeeze-and-excitation, and wavelet registries; classes pass through unchanged.
  `[registry.py:get_layer]`
- Per-family `register_*` decorators (`register_x(name=None, force=False)`, default name `cls.__name__.lower()`) and
  `get_*` resolvers (case-insensitive string lookup, classes pass through), built with
  `meristax.core.layers._registry.make_register` / `make_get`:
  - `register_attn` / `get_attn` / `_ATTN_REGISTRY` and `register_attn_block` / `get_attn_block` /
    `_ATTN_BLOCK_REGISTRY` `[attention.py:register_attn]`, `[attention.py:register_attn_block]`
  - `register_conv` / `get_conv` / `_CONV_REGISTRY` `[convolution.py:register_conv]`
  - `register_patch` / `get_patch` `[patch.py:register_patch]`; `register_downsampler` / `get_downsampler`
    `[downsample.py:register_downsampler]`; `register_posemb` / `get_posemb` `[posemb.py:register_posemb]`;
    `register_se` / `get_se` `[squeeze_excite.py:register_se]`; `register_wavelet` / `get_wavelet`
    `[wavelet.py:register_wavelet]`
- `__all__` re-exports the vision classes plus core `get_act`, `register_act`, `get_dropout`, `register_dropout`,
  `get_ffn`, `register_ffn`, `get_mixer`, `register_mixer`, `get_norm`, `register_norm`, `DropPath`, `DropPathAdd`,
  `Mlp`, `SwiGlu`, `SwiGluFused`, `DINOHead`, `WeightNormLinear`, `BlockChunk`, `Residual`, `WindowedSequence`,
  `Mamba2Mixer`, `DyT`, `LayerNorm2d`, `LayerScale`, `RMSNorm2d`, and `RMSNormGated`. It holds no `_*_REGISTRY` dict.
  Convolution classes, `get_conv`, `register_conv`, `update_ghostnet`, `finalize_ghostnet`, `upsample_twofold`,
  `MaskedKeyAttention`, `ConvNeXtOverlapStem`, the Haar functions, and the position-encoding functions
  `sine_coordinates`, `sine_position_encoding`, `fourier_encoding`, and `dense_fourier_encoding` are not re-exported;
  import them from their module or resolve registered classes by name. `[__init__.py:__all__]`

### Attention (`attention.py`)

- `Attention`, `AttentionBlock`: imported from `meristax.core.layers.attention` and registered here as `attention` and
  `attentionblock`. `[attention.py:Attention]`, `[attention.py:AttentionBlock]`
- `MaskedKeyAttention`: core `Attention` whose `_project_qkv(x, *, key=None, inference=None)` zeroes the key slice of
  the fused qkv bias and accepts leading batch axes. A PEFT wrapper on `qkv` is supported: the key bias is dropped from
  the innermost linear found through the `base` chain, and the projection goes through `_apply_module_last_dim`, so the
  wrapper's update and key/inference handling apply as in core `Attention`. When `qkv` is wrapped, the wrapper's
  response to a zero input (taken with `inference=True`, so no key is needed) is also subtracted from the keys, so keys
  carry no constant term: a scale/shift's shift never reaches them, and `merge_peft` or `merge_scale_shift` keep the
  outputs. For LoRA, DoRA, IA3, VeRA and OFT that response is zero; for other non-affine wrappers it removes their
  zero-input constant from the keys too. An unwrapped `qkv` skips that extra call. `[attention.py:MaskedKeyAttention]`,
  `[attention.py:MaskedKeyAttention._project_qkv]`, `[attention.py:_without_key_bias]`
- Token-sequence (`[seqlen, dim]`) attention: `WindowedAttention` (Swin-v2 MLP relative position bias), `MMSA` (mixed
  multi-head self-attention with head-mixing projections), `SQA` (single-query attention,
  `__call__(x, q, key, inference)`), `LinearAngularAttention` (Castling-ViT, optional sparse softmax term),
  `LinearAttention` (Mlla linear attention with 2D RoPE and LePE). `[attention.py:WindowedAttention]`,
  `[attention.py:MMSA]`, `[attention.py:SQA]`, `[attention.py:LinearAngularAttention]`, `[attention.py:LinearAttention]`
- Channel-first (`[C, H, W]`) attention: `SHSA` (SHViT single-head attention on the first `pdim` channels), `SHMA`
  (iFormer single-head multi-scale attention with optional windowing), `RFAttention` (ReduceFormer ReLU linear
  attention), `ConvAttention` (LowFormer attention on a strided grid with transposed-conv upsampling,
  `head_dim_mul`-narrowed heads with contiguous query, key and value channels, output cropped to the input size).
  `[attention.py:SHSA]`, `[attention.py:SHMA]`, `[attention.py:RFAttention]`, `[attention.py:ConvAttention]`. `SHSA`
  starts its output projection norm at zero weight (SHViT `Conv2d_BN(bn_weight_init=0)`). Its qkv is a bias-free
  `SingleConvBlock` with GroupNorm and its projection conv is bias-free (SHViT `Conv2d_BN`). Its q·k logits are computed
  in float32 (`preferred_element_type`) and the softmax is cast back to the input dtype.
- Blocks: `HATBlock` (FasterViT hierarchical attention over all windows of one image;
  `__call__(x, carrier_tokens, key, inference) -> (x, ct)` with `x` `[windows, window_size**2, dim]` and
  `carrier_tokens` `[(ct_size * sr_ratio)**2, dim]` in window order. The carrier tokens run their own attention and MLP
  once per image; then each window attends with its own `ct_size**2` carrier tokens placed first, where
  `PosEmbMLPSwinv2D` front-pads the bias, and the returned `ct` is from after that joint attention (NVlabs/FasterViT
  `faster_vit.py` lines 662-701 at 22154cc). With `sr_ratio == 1` the carrier tokens skip the block and come back
  unchanged (they may be `None`). With `last` and `do_propagation`, the window tokens add `hat_ls1` times the carrier
  tokens, upsampled with PyTorch nearest indexing `floor(i * in / out)`. Windows draw dropout and drop-path from
  per-window keys (`jr.split` of a `split_for_mode` key), keyless under static inference. `act_layer` defaults to exact
  GELU; its reference behavior is tested in `tests/vision/test_fastervit.py`), `SHMABlock`, `MllaBlock`,
  `PartialFormerBlock` (`__call__(x, qa, inference, key) -> (x, qa)`), `RFAttentionBlock` (ReduceFormer block: the
  RF-attention context branch, then the local `MBConv` on its output, each residual unless `residual=False`),
  `LowFormerBlock` (official LowFormer block: residual `ConvAttention` and pointwise GELU MLP after single-group
  GroupNorms, then a residual local `MBConv`, fused below 256 channels). `[attention.py:HATBlock]`,
  `[attention.py:SHMABlock]`, `[attention.py:MllaBlock]`, `[attention.py:PartialFormerBlock]`,
  `[attention.py:RFAttentionBlock]`, `[attention.py:LowFormerBlock]`
- `Mamba2Mixer` (from `meristax.core.layers.mamba`) is also reachable as attention name `mamba2mixer`.
  `[attention.py:_ATTN_REGISTRY]`

### Convolution (`convolution.py`, all `[C, H, W]`)

- Basic units: `SingleConvBlock` (conv or transposed conv, norm, act, dropout), `DoubleConvBlock` (two convs with
  LayerScale and drop-path residual), `Stem` (ViT image-to-token stem returning `(h*w, c)`).
  `[convolution.py:SingleConvBlock]`, `[convolution.py:DoubleConvBlock]`, `[convolution.py:Stem]`
- YOLO CSP blocks: `ConvBottleneck`, `C2f`, `C3k`, `C3`, `C3k2`. `[convolution.py:C2f]`, `[convolution.py:C3k2]`
- MobileNet-family blocks: `MBConv` (fused or unfused inverted residual), `DSConv`, `UIB`. `[convolution.py:MBConv]`,
  `[convolution.py:DSConv]`, `[convolution.py:UIB]`. `zero_last_norm(block)` returns an `MBConv`/`DSConv` with its
  `point_conv` norm weight zeroed (EfficientViT `zero_last_gamma`); it is not re-exported.
  `[convolution.py:zero_last_norm]`. `MBConv(se=True)` follows torchvision v0.20.1 MobileNetV3 (`mobilenetv3.py` lines
  81-97): an `SEModule` on the activated depthwise or fused output, squeezing to `make_divisible(mid_channels // 4, 8)`
  channels with a ReLU and gating with a hard sigmoid. LowFormer's MBConv has no SE.
- Model-specific blocks: `IFormerStem`, `IFormerBlock`, `ConvNeXtBlock` (V1 by default, V2 with
  `use_grn=True, init_values=None`), `PartialConv2d`, `FasterNetBlock`, `GLUConv`, `ATConv`, `ATConvBlock`, `S2Mixer`,
  `ShiftNeck`, `ShiftFFN`, `FreeNetBlock`. `[convolution.py:ConvNeXtBlock]`, `[convolution.py:FasterNetBlock]`,
  `[convolution.py:ATConvBlock]`, `[convolution.py:FreeNetBlock]`. `ATConvBlock`'s GLU is
  `int(2 * int(channels * exp_rate) / 3)` wide, as the official AttNet block (price112/Attentive-Convolution
  `models/AttNet.py` lines 171-172 at ffbc46d).
- GhostNetV3 reparameterizable blocks: `GenericGhostModule`, `GhostBottleneck`; `update_ghostnet(model)` writes fused
  inference kernels while keeping training branches, `finalize_ghostnet(model)` fuses, drops training branches, and sets
  `inference=True`. `[convolution.py:GenericGhostModule]`, `[convolution.py:GhostBottleneck]`,
  `[convolution.py:update_ghostnet]`, `[convolution.py:finalize_ghostnet]`
- `upsample_twofold(conv, x)`: a 2x2 stride-2 `ConvTranspose2d` applied as a per-pixel matmul, equal to the transposed
  convolution, in the input dtype. `conv` must have a bias, otherwise this raises `AssertionError`.
  `[convolution.py:upsample_twofold]`

### Patch embedding, stems, and downsamplers

- `PatchEmbedding(in_channels, embed_dim, patch_size, *, img_size, flatten, dynamic_img_size, dynamic_img_pad, weight_init="default", ...)`:
  conv with kernel = stride = patch size; returns `(num_patches, embed_dim)` or `(embed_dim, gh, gw)`;
  `dynamic_feat_size(img_size)` gives the grid. Under `weight_init="jax"` (`lecun_normal`), `"trunc_normal"`
  (`normal(0.02)`) or `"torchvision_mobilenet"` (kaiming-normal fan-out), `proj` is redrawn with a zero bias; other
  schemes keep the Equinox (PyTorch) draw. `[patch.py:PatchEmbedding]`
- `ConvPatchEmbed`, `PatchMerging` (tokens `(seqlen, in_dim) -> (seqlen/4, out_dim)`), `SEPatchMerging`.
  `[patch.py:ConvPatchEmbed]`, `[patch.py:PatchMerging]`, `[patch.py:SEPatchMerging]`. `PatchMerging` follows the
  MLLA/VSSD PatchMerging: conv1 (1x1 + ReLU), conv2 (3x3 depthwise stride 2 + ReLU) and conv3 (1x1 + GroupNorm, no
  activation), with GroupNorm standing in for BatchNorm. `SEPatchMerging` is SHViT's PatchMerging: 1x1 expand, 3x3
  stride-2 depthwise, SE, 1x1 project, with no bias on those convolutions (only the SE convs keep theirs).
- `ConvNormDownsampler` (`simple` 2x or `double` 4x), `PWSEDownsampler`, `ConvNeXtStem`, `ConvNeXtOverlapStem` (timm
  `_ols` stems), `ConvNeXtDownsampler`. `[downsample.py:ConvNormDownsampler]`, `[downsample.py:PWSEDownsampler]`,
  `[downsample.py:ConvNeXtStem]`, `[downsample.py:ConvNeXtOverlapStem]`, `[downsample.py:ConvNeXtDownsampler]`.
  `PWSEDownsampler` starts the last norm of its two `DoubleConvBlock` FFNs at zero weight; its depthwise convs keep unit
  norms. Those FFNs and SHViT's `BasicBlock.ffn` come from the private `_shvit_ffn` (hidden width `2 * channels`, last
  norm zeroed as SHViT's `Conv2d_BN(bn_weight_init=0)`). `[downsample.py:_shvit_ffn]` It runs `act_layer` (default ReLU)
  between the convs of its two FFNs and in its `SEPatchMerging`, and its depthwise convs are bias-free.

### Positional embeddings (`posemb.py`)

- `LearnedPosEmbed`: learned table with three prefix-token modes, static `antialias` (default `True`), `interpolation`
  (`"bicubic"` or `"bilinear"`) and `interpolate_offset` (`[0, 1)`, checked in `__check_init__`);
  `resample(*, new_size, num_embedded_prefix_tokens=None, old_size=None)` and
  `__call__(x, *, cls_token, reg_tokens, dynamic_img_size)`. Off the native grid the patch table is resized in float32
  like PyTorch CPU `F.interpolate(align_corners=False)` with `scale_factor=(new + offset) / old`: plain bicubic is JAX
  `cubic-pytorch` (A=-0.75, replicated borders); antialiased bicubic and bilinear renormalize in-bounds taps and copy an
  axis whose size does not change. Prefix rows are kept and the result is cast back to the table dtype; at the native
  square grid the table is returned unchanged. The resampling uses `jax.image.scale_and_translate`, which jax2onnx
  exports as dense contractions (no ONNX `Resize`). `[posemb.py:LearnedPosEmbed]`, `[posemb.py:_resample_grid]`
- `PosEmbMLPSwinv1D`, `PosEmbMLPSwinv2D` (Swin-v2 continuous relative position bias; their coordinates follow
  NVlabs/FasterViT `faster_vit.py` at 22154cc: `PosEmbMLPSwinv2D` divides offsets by `pretrained_window_size - 1` (or
  `window_size - 1`) before the log spacing (lines 226-240), and `PosEmbMLPSwinv1D` with `rank=2` gives each raster
  token its (row, column), centred and scaled by half the side (meshgrid "ij", lines 355-362)), called as
  `PosEmbMLPSwinv1D(x, *, key=None, inference=None)` and
  `PosEmbMLPSwinv2D(x, local_window_size, *, key=None, inference=None)`. They apply the layers of `cpb_mlp` one by one
  through `_apply_layers`, layer `i` at site `i`, so a replaced layer (a PEFT wrapper with dropout) gets the key and
  mode; the coordinate tables stay static constants, and programs without such layers are unchanged. `WindowedAttention`
  passes them site 2 of its key (sites 0 and 1 are its `qkv` and `proj`), and `HATBlock` passes sites 0 and 1 of its key
  to `pos_embed` and `hat_pos_embed`. `[../../core/layers/_apply.py:_apply_layers]`, `[posemb.py:PosEmbMLPSwinv2D]`,
  `[attention.py:WindowedAttention]`, `[attention.py:HATBlock]`
- RoPE: `RoPE(shape, base)` (interleaved), `DinoRoPE` (`get_factors(H, W, key, inference) -> RotaryFactors`,
  `split_half` layout), `VisionRoPE(strategy="period" | "mode", ...)` with `layout`,
  `get_factors(H, W, num_prefix_tokens, key, inference)` and `__call__`,
  `CompositeVisionRoPE(patch_rope, reg_rope, num_prefix_tokens, num_registers, reg_grid)` for
  `[CLS | registers | patches]` layouts, whose `get_factors(*, H, W, key=None, inference=True)` gives identity rows for
  prefix tokens, and for registers when `reg_rope` is `None`. `[posemb.py:RoPE]`, `[posemb.py:DinoRoPE]`,
  `[posemb.py:VisionRoPE]`, `[posemb.py:CompositeVisionRoPE]`
- `PosCNN` (tokens, square grid), `PosCNN2D` (`[C, H, W]`). `[posemb.py:PosCNN]`, `[posemb.py:PosCNN2D]`
- `VisionRoPE.width_first_factors(grid)`: factors for a square grid that rotate width before height, evaluated while
  tracing. `[posemb.py:VisionRoPE.width_first_factors]`
- Functions, all in float32: `sine_coordinates(coords, num_features, *, temperature=10000.0)` (DETR sines on even
  features and cosines on odd ones), `sine_position_encoding(height, width, num_features, *, temperature=10000.0)`
  (`[2 * num_features, H, W]`, y channels first, evaluated while tracing), `fourier_encoding(matrix, coords)` and
  `dense_fourier_encoding(matrix, grid, dtype)` (random-frequency encoding, returned in `dtype` for the grid).
  `[posemb.py:sine_coordinates]`, `[posemb.py:sine_position_encoding]`, `[posemb.py:fourier_encoding]`,
  `[posemb.py:dense_fourier_encoding]`

### Squeeze-and-excitation and wavelets

- `SEModule`, `EffectiveSEModule`: channel gating on `[C, H, W]`. `SEModule(rd_channels=...)` overrides the
  `rd_ratio`/`rd_divisor` width, as in timm. `[squeeze_excite.py:SEModule]`, `[squeeze_excite.py:EffectiveSEModule]`
- `haar_dwt_split(x, dtype)` and `haar_dwt_split_conv` return `(LL, HL, LH, HH)` at half resolution; `haar_dwt_split`
  zero-pads odd `H`/`W` on the bottom/right, so each band is `ceil(H/2) x ceil(W/2)`;
  `inverse_haar_dwt_split(LL, HL, LH, HH, *, orig_h, orig_w, dtype)` inverts it, cropping to `orig_h`/`orig_w`;
  `HWDConv(in_channels, out_channels, *, mode="h_discard" | "band_grouped" | "accurate", ...)` is a Haar wavelet
  downsampling conv. `[wavelet.py:haar_dwt_split]`, `[wavelet.py:inverse_haar_dwt_split]`, `[wavelet.py:HWDConv]`

## Invariants

- Modules are unbatched. Token modules take `[seqlen, dim]`; convolutional modules take channel-first `[C, H, W]`; batch
  with `jax.vmap`. `[convolution.py:SingleConvBlock]`, `[attention.py:WindowedAttention]`
- Registration lowercases names, raises `ValueError` on a duplicate name unless `force=True`, and raises `TypeError` for
  non-`eqx.Module` classes; `get_*` raises `ValueError` listing available names for unknown strings.
  `[attention.py:register_attn]`, `[convolution.py:register_conv]`, `[posemb.py:register_posemb]`
- `get_layer` uses `collision_policy="first"` in the registry order listed above, so a vision attention block shadows a
  same-named entry in a later registry. `[registry.py:get_layer]`
- Names registered only in vision registries are unknown to `WindowedSequence`, which always uses the core `get_layer`,
  and to `BlockChunk` unless the caller passes `layer_resolver=meristax.vision.layers.get_layer`.
  `[../../core/layers/generic.py:WindowedSequence]`, `[../../core/layers/generic.py:BlockChunk]`
- `mamba2mixer` is inserted with a direct dict assignment, bypassing `register_attn` collision checks.
  `[attention.py:_ATTN_REGISTRY]`
- Forward passes split keys with `split_for_mode(key, n, inference=...)`: with `inference=True` a `None` key is allowed;
  otherwise a missing key raises `ValueError`. `[attention.py:MMSA]`, `[downsample.py:PWSEDownsampler]`
- Many convolution blocks instead call `default_key_for_mode`, which substitutes `jr.PRNGKey(0)` when `key is None` and
  `inference` is not `True`, so stochastic layers run with a fixed key rather than raising. `SingleConvBlock`
  substitutes a key only when `dropout.p > 0`. `[convolution.py:SingleConvBlock]`, `[convolution.py:MBConv]`,
  `[convolution.py:FasterNetBlock]`
- `WindowedAttention`, `MMSA`, `HATBlock`, `SHMA`, `SHMABlock`, `SQA`, `LinearAngularAttention`, `RFAttention`,
  `RFAttentionBlock`, `PWSEDownsampler`, `SHSA`, `LinearAttention`, `MllaBlock`, `PartialFormerBlock`, `ConvAttention`,
  `LowFormerBlock` and `HWDConv` (keyword-only) default `key=None`, so a keyless `inference=True` call runs
  deterministically. Outside inference, layers that split with `split_for_mode` raise `ValueError` without a key;
  `RFAttention` reaches randomness only through its `SingleConvBlock` projection, which substitutes a fixed key, and
  `HWDConv` (default `inference=False`) passes the key straight to its dropout, so it raises Equinox's dropout
  `RuntimeError` only when that dropout is active. `PosCNN2D` and `DinoRoPE.get_factors` (keyword-only) default
  `key=None, inference=False`; `DinoRoPE` raises `ValueError` without a key outside inference. `VisionRoPE` and
  `CompositeVisionRoPE` default `key=None, inference=True`. `[attention.py:WindowedAttention]`, `[attention.py:MMSA]`,
  `[downsample.py:PWSEDownsampler]`, `[posemb.py:PosCNN2D]`, `[wavelet.py:HWDConv]`, `[posemb.py:VisionRoPE]`,
  `[posemb.py:CompositeVisionRoPE]`, `[posemb.py:DinoRoPE]`
- Attention logits accumulate in float32 (`preferred_element_type`, so bfloat16 q·k is never rounded first) before
  softmax or sigmoid, and probabilities are cast back to the input dtype; `LinearAttention` computes its normaliser
  `1 / (q · mean(k) + 1e-6)` from a float32 key mean and a float32 dot; `LinearAngularAttention` accumulates `k^T v` and
  norms in float32 with `1e-6` guards; `RFAttention` sums in float32 with denominator `max(sum_q * sum_k, eps)`.
  `[attention.py:WindowedAttention]`, `[attention.py:SHSA]`, `[attention.py:SHMA]`, `[attention.py:MMSA]`,
  `[attention.py:SQA]`, `[attention.py:ConvAttention]`, `[attention.py:LinearAttention]`,
  `[attention.py:LinearAngularAttention]`, `[attention.py:RFAttention]`
- Head divisibility is asserted (`head_dim * num_heads == dim`). `[attention.py:WindowedAttention]`,
  `[attention.py:MMSA]`, `[attention.py:SQA]`, `[attention.py:LinearAngularAttention]`
- Several token modules assume a square grid (`h = w = int(l**0.5)`) without an explicit check; `LinearAttention` raises
  `ValueError` if `n != h * w`, and `PosCNN` and `Mamba2Mixer` raise if the length is not a perfect square.
  `[attention.py:MllaBlock]`, `[attention.py:PartialFormerBlock]`, `[patch.py:PatchMerging]`,
  `[attention.py:LinearAttention]`, `[posemb.py:PosCNN]`, `[../../core/layers/mamba.py:Mamba2Mixer]`
- `MllaBlock` follows the MLLA/VSSD block: the residual stream is `x + cpe1(x)`, the attention branch runs on `norm1` of
  that stream, and with `use_dwc=True` the output projection is `out_proj(attn_output * act_res)`. The attention branch
  is gated with a fixed SiLU; `act_layer` (default exact GELU) applies only in the MLP (LeapLabTHU/MLLA `models/mlla.py`
  lines 179 and 186 at 66b6d29). `[attention.py:MllaBlock]`
- `PartialFormerBlock` follows Fig. 3 of the paper: the residual `posemb` (CPVT, `x + conv(x)`) output updates the token
  stream, which goes through `norm1` before token ranking and partial attention, and the MLP defaults to exact GELU.
  Tokens are ranked by the channel mean of the normed tokens (Eq. 3). That mean is zero up to rounding while `norm1`
  keeps its identity init, so a fresh block's foreground split, and hence its output, can differ across eager, `jit`,
  `vmap` and dtype; tests that snapshot PartialFormer perturb `norm1.weight` with `support.init_signal.with_signal`.
  `[attention.py:PartialFormerBlock]`
- `PatchEmbedding` raises on non-positive spatial size. When `img_size` is set, it asserts the input matches `img_size`
  unless `dynamic_img_size`, and with `dynamic_img_size` asserts divisibility by the patch size unless
  `dynamic_img_pad`. With `img_size=None` neither check runs and the strided conv drops leftover pixels unless
  `dynamic_img_pad`. With `dynamic_img_pad` it pads right/bottom by `(p - H % p) % p`. Its geometry fields are static.
  `[patch.py:PatchEmbedding]`
- `MBConv`, `DSConv`, and `UIB` enable the residual only when `residual=True` (default `False`), `stride == 1`, and
  `in_channels == out_channels`; tuple arguments must have length 3 (`MBConv`) or 2 (`DSConv`). `MBConv` fuses when
  `fuse` is set and `in_channels <= fuse_threshold` (always with `fuse_threshold=None`), and `padding` (default
  `"SAME"`) applies to its spatial conv only. `[convolution.py:MBConv]`, `[convolution.py:DSConv]`,
  `[convolution.py:UIB]`
- `DoubleConvBlock` adds its residual only at `stride == 1`. `[convolution.py:DoubleConvBlock]`
- `RFAttentionBlock` feeds its local `MBConv` the context branch's output, as ReduceFormer does (NVIDIA/DL4AGX
  `reduceformer/backbone.py` lines 182-185 at 9f7b2910); with `residual=False` it returns `local(context(x))` without
  shortcuts. `[attention.py:RFAttentionBlock]`
- Where a block exposes `norm_max_group`, GroupNorm group counts use
  `nearest_power_of_2_divisor(channels, norm_max_group)`; `HWDConv` has no such argument and uses 32, and the `SHSA` and
  `LowFormerBlock` pre-norms always use one group. `SHSA` passes it to its qkv and projection norms, `MBConv` and
  `DSConv` pass it to each of their conv blocks, `PWSEDownsampler` to its two depthwise convs, two `DoubleConvBlock`s
  and `SEPatchMerging`, `RFAttention` to its output projection, `RFAttentionBlock` to its `RFAttention` and local
  `MBConv`, and `LowFormerBlock` to its `ConvAttention` and `MBConv`. `ConvNormDownsampler`, `GenericGhostModule`,
  `GhostBottleneck`, `FreeNetBlock`, `UIB`, `SHMA` and `SHMABlock` take no `norm_max_group` and keep 32.
  `[convolution.py:SingleConvBlock]`, `[convolution.py:DoubleConvBlock]`, `[convolution.py:DSConv]`,
  `[convolution.py:MBConv]`, `[downsample.py:PWSEDownsampler]`, `[patch.py:SEPatchMerging]`, `[wavelet.py:HWDConv]`,
  `[attention.py:SHSA]`, `[attention.py:RFAttention]`, `[attention.py:RFAttentionBlock]`,
  `[attention.py:LowFormerBlock]`
- `RFAttention` initialises the aggregation conv of its first scale from `key_aggreg` and that of scale `i >= 1` from
  `jr.fold_in(key_aggreg, i)`, so each scale starts from its own weights and single-scale modules initialise as before.
  `[attention.py:RFAttention]`
- Ghost blocks pick paths with a Python `if` when `inference` is a Python bool (required after `finalize_ghostnet`
  removes branches) and with `jax.lax.cond` otherwise; reparameterization fuses kernels only (no bias) and keeps the
  shared GroupNorms. `[convolution.py:GenericGhostModule]`, `[convolution.py:_update_ghostmodule]`
- `PartialConv2d` requires `1 <= channels // n_dim <= channels` and `SAME` or centered odd integer padding.
  `[convolution.py:PartialConv2d]`
- `S2Mixer` raises when the sampled branch channels exceed the channel count. `[convolution.py:S2Mixer]`
- `ATConv` averages the flattened `(C, H*W)` kernel map into `kernel_size**2` windows `[floor(i*L/n), ceil((i+1)*L/n))`,
  the `torch.nn.AdaptiveAvgPool1d` rule the reference implementation uses. Windows may overlap, so maps with fewer than
  `kernel_size**2` positions are valid; the mean accumulates bfloat16 in float32 and returns the input dtype.
  `[convolution.py:ATConv]`, `[convolution.py:_adaptive_avg_pool1d]`
- `HWDConv` with `band_grouped` requires `out_channels % 4 == 0`; the `LL, HL, LH, HH` band order must stay contiguous
  for grouped norms and convs. `[wavelet.py:HWDConv]`
- RoPE: `RoPE` requires `feature_dim % (2 * len(position_axes)) == 0`; `DinoRoPE` and period `VisionRoPE` require
  `dim % (4 * num_heads) == 0` and exactly one of `base` or `(min_period, max_period)`; periods are computed in
  `periods_dtype` (float32 by default); coordinate augmentations run only when `inference` is false.
  `CompositeVisionRoPE` requires matching patch and register layouts, raises when `num_registers > 0` is not a perfect
  square and `reg_grid` is omitted, and its `__call__` raises when `H * W` differs from the patch-token count.
  `[posemb.py:RoPE]`, `[posemb.py:DinoRoPE]`, `[posemb.py:VisionRoPE]`, `[posemb.py:CompositeVisionRoPE]`
- `VisionRoPE.freqs`, `DinoRoPE.periods`, `RoPE.rotations`, and the `PosEmbMLPSwinv1D`/`PosEmbMLPSwinv2D` coordinate and
  index tables are properties computed from static fields, not PyTree leaves, so optimizers never see them and
  `eqx.tree_at` cannot replace them: build a module with other constructor arguments (`base`, `min_period`,
  `max_period`, `periods_dtype`, or the mode fields) instead. `VisionRoPE(custom_freqs=...)` stores the values as a
  static tuple, so they must be concrete at construction. Each class names the tables in `_legacy_stored_leaves`;
  checkpoints written before Equimo 2.8 stored them and load through `meristax._legacy_layouts`, which raises
  `ValueError` when a stored value differs from the computed one by more than rounding (for example after weight decay).
  Pre-2.8 Swin coordinate tables follow the old formulas, so checkpoints that stored them now fail `load_weights`.
  `[posemb.py:VisionRoPE]`, `[posemb.py:PosEmbMLPSwinv2D]`
- `[posemb.py:_static_table]` evaluates those tables even while tracing, so `jax.jit` programs and ONNX exports hold
  them as constants; `tests/interop/test_onnx_export.py::test_posemb_tables_export_as_constants` checks that each table
  exports as a constant. Exporting `RoPE` and the Swin tables needs jax2onnx 0.19.0 or newer (enpasos/jax2onnx#291).
  `LinearAttention` applies its `RoPE` to queries and keys in one call, so programs hold one table per block.
  `[attention.py:LinearAttention]`
- jax2onnx (0.19.0 to 0.19.2) lowers `nearest`, `linear` and `cubic` `jax.image.resize` calls to an ONNX `Resize`, and
  only `nearest`, and `linear` with `antialias=False`, come out correct. `cubic` on a tensor that is not 2-D or 4-D is
  rejected by ONNX Runtime 1.28 at run time. On 4-D NCHW it runs, but jax2onnx omits `exclude_outside=1`, so border
  values differ from JAX by up to about 0.1. Any `antialias=True` linear or cubic resize (the `jax.image.resize`
  default) raises `NotImplementedError` at export, even when upsampling. `cubic-pytorch` and `area` (with or without
  antialias) instead lower to an exact dense `MatMul`, but only while the whole tensor's input elements times output
  elements stay at or below 1e6. Above that, `cubic-pytorch` falls back to the failing cubic `Resize`, and `area` raises
  `NotImplementedError`. `lanczos3` and `lanczos5` do not export. The layers here resize only with `nearest`
  (`[attention.py]`, `[convolution.py]`). `LearnedPosEmbed` resamples with `jax.image.scale_and_translate`, which
  jax2onnx exports as dense contractions. Do not reshape to NCHW to get past ONNX Runtime; the fix belongs in jax2onnx.
  `tests/interop/test_onnx_export.py::test_image_resize_exports_with_runtime_parity` holds a strict xfail for each
  failure, so a jax2onnx fix turns them into failures that prompt removing this note and the matching docs/export.md
  limitation.
- `LearnedPosEmbed` validates `cls_token` and `reg_tokens` shapes and resamples the grid part only, leaving prefix rows
  unchanged. `[posemb.py:LearnedPosEmbed]`

## Side Effects

- Importing each module mutates its module-global registry through the `@register_*` decorators; registering an existing
  name again without `force=True` raises. `[attention.py:_ATTN_REGISTRY]`, `[convolution.py:_CONV_REGISTRY]`,
  `[posemb.py:_POSEMB_REGISTRY]`, `[patch.py:_PATCH_REGISTRY]`, `[downsample.py:_DOWNSAMPLER_REGISTRY]`,
  `[squeeze_excite.py:_SE_REGISTRY]`, `[wavelet.py:_WAVELET_REGISTRY]`
- Training-mode forwards consume PRNG keys for dropout, drop-path, and RoPE coordinate augmentation.
  `[attention.py:MMSA]`, `[convolution.py:ATConvBlock]`, `[posemb.py:DinoRoPE]`
- `PosEmbMLPSwinv2D` builds gather indices with host-side Python loops at trace time when `ct_correct` is set and global
  tokens are present. `[posemb.py:PosEmbMLPSwinv2D]`
- `update_ghostnet` and `finalize_ghostnet` return new pytrees; nothing mutates in place. No module performs file or
  network IO or uses `eqx.nn.State`. `[convolution.py:update_ghostnet]`, `[convolution.py:finalize_ghostnet]`

## Verification

- Run:
  `devenv shell -- uv run pytest tests/vision/test_attention.py tests/vision/test_fastervit.py tests/vision/test_shvit.py tests/vision/test_convolution.py tests/vision/test_downsample.py tests/vision/test_patch.py tests/vision/test_posemb.py tests/vision/test_squeeze_excite.py tests/vision/test_wavelet.py tests/test_registry.py tests/core/test_generic.py tests/vision/test_eomt.py::test_scale_block_matches_its_transposed_convolution -q`
- `upsample_twofold` and `ConvNeXtOverlapStem` have no direct test. `MaskedKeyAttention` is covered by
  `tests/vision/test_attention.py::TestAttentionLayers::test_masked_key_attention_drops_only_the_key_bias`, and PEFT on
  its `qkv` by the `masked_key` tests in `tests/finetune/test_real_model_strategy_coverage.py`. EoMT's `ScaleBlock` test
  checks `upsample_twofold` against the transposed convolution, but its `AssertionError` is untested;
  `tests/conversion/test_optional.py` builds a `ConvNeXtOverlapStem` only when the `torch` extra is installed.
- The computed position-embedding tables are also covered by
  `devenv shell -- uv run pytest tests/interop/test_onnx_export.py::test_posemb_tables_export_as_constants tests/test_serialization.py tests/test_checkpoint_signature_stability.py -q`
  (constant export, which needs jax2onnx 0.19.0 or newer, and loading pre-2.8 checkpoints).
  `tests/vision/test_posemb.py::TestLearnedPosEmbed::test_resample_matches_torch_interpolate` checks
  `LearnedPosEmbed.resample` against a NumPy transcription of PyTorch's CPU `F.interpolate` kernels for every
  interpolation, antialias and offset combination, and
  `tests/interop/test_onnx_export.py::test_learned_pos_embed_vit_exports_at_native_and_resampled_sizes` guards
  Resize-free ONNX export of a dynamic learned-APE ViT.
  `tests/interop/test_onnx_export.py::test_image_resize_exports_with_runtime_parity` exports `jax.image.resize` for the
  methods these layers use (`nearest`, and `linear` without antialias) and for jax2onnx's exact-MatMul methods below
  their size cap (`cubic-pytorch`, `area`). It holds strict xfails for the cubic, antialiased and above-cap lowerings
  that jax2onnx gets wrong.
- `ATConv` pooling is pinned against the torch window rule by
  `tests/vision/test_convolution.py::test_atconv_pool_matches_torch_adaptive_avg_pool1d`, and keyless `inference=True`
  calls of the vision attention layers (with dropout configured) by
  `tests/vision/test_attention.py::test_layer_runs_without_a_key_under_inference`; the re-exported core `Attention` and
  `AttentionBlock` are covered by `tests/core/test_attention.py::test_attention_runs_without_a_key_under_inference`.
- `tests/vision/test_attention.py::test_attention_takes_bfloat16_logits_in_float32` pins float32 logit accumulation for
  `WindowedAttention`, `MMSA`, `SQA`, `SHMA`, `ConvAttention`, `SHSA` and `LinearAngularAttention` with inputs from
  `tests/support/bf16_logits.py`. `LinearAttention`'s normaliser has no such test: q and k are positive (`elu + 1`), so
  `q · mean(k)` has no cancellation and rounding it to bfloat16 changes it by a bounded relative amount only.
