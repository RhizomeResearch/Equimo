# meristax.audio.models

## Overview

Audio model families. The package `__init__` auto-imports every sibling module and re-exports its `__all__`, so adding a
model module here makes it visible through `meristax.audio.models` and the modality-scoped model registry. The only
family today is the Audio Spectrogram Transformer (AST).

## Interface

- `AudioSpectrogramTransformer(input_fdim, input_tdim, dim, patch_size, fstride, tstride, num_heads, depths, *, key, ...)`
  \[ast.py:AudioSpectrogramTransformer\]: registered as model `"ast"` with `modality="audio"`. Consumes one
  `(time, frequency)` spectrogram.
  - `features(x, key=None, inference=None)` returns pre-norm tokens `(2 + num_patches, dim)`
    [ast.py:AudioSpectrogramTransformer.features].
  - `intermediate_features(x, key=None, inference=None, indices=None, n_last_blocks=None, apply_norm=False)` returns a
    tuple of selected block outputs; `apply_norm=True` applies the final norm to each selected output, as
    `VisionTransformer` does [ast.py:AudioSpectrogramTransformer.intermediate_features].
  - `embed_tokens(x, *, key=None, inference=None)` returns the embedded sequence `(2 + num_patches, dim)`: CLS,
    distillation, then patch tokens, plus `pos_embed` and its dropout (YuanGongND/ast @ 31088be ast_models.py:175-180).
    `features` and `intermediate_features` run their blocks on it, and prompt tuning inserts prompts into it
    [ast.py:AudioSpectrogramTransformer.embed_tokens].
  - `forward_features(...)` returns a dict with `x_norm_cls_token`, `x_norm_dist_token`, `x_norm_patchtokens`,
    `x_prenorm` [ast.py:AudioSpectrogramTransformer.forward_features].
  - `__call__(...)` returns classification logits `(num_classes,)` (or pooled features when the head is `Identity`)
    [ast.py:AudioSpectrogramTransformer.\_\_call\_\_].
  - Random initialization draws `cls_token`, `dist_token` and `pos_embed` from N(0, 0.02²), as the AST reference
    (YuanGongND/ast `ast_models.py` line 113) and its timm 0.4.5 distilled DeiT backbone do
    [ast.py:AudioSpectrogramTransformer].
  - `weight_init="timm"` (default) redraws the block linears only, with `normal(0.02)` weights and zero biases (timm
    0.4.5 `_init_weights`); the head and `patch_embed.proj` keep the PyTorch default draw, as AST replaces both after
    the DeiT init (`ast_models.py` lines 73 and 84) [ast.py:AudioSpectrogramTransformer].
- Variant factories, each `(**kwargs) -> AudioSpectrogramTransformer` accepting `pretrained`, `inference_mode`, `key`,
  and config overrides \[ast.py:ast_tiny_patch16_224, ast.py:ast_small_patch16_224, ast.py:ast_base_patch16_224,
  ast.py:ast_base_patch16_384, ast.py:ast_base_patch16_audioset_10_10_0_4593,
  ast.py:ast_base_patch16_speechcommands_v2_10_10_0_9812\]. Configs live in `_AST_REGISTRY` [ast.py:\_AST_REGISTRY].
- Re-exported registry helpers `get_model_cls`, `register_model` from `meristax.registry` [\_\_init\_\_.py].
- Internal catalog hook `_catalog_model_variants()` describing `audio/ast_base_patch16_audioset_10_10_0_4593`
  [ast.py:\_catalog_model_variants], consumed by `meristax.catalog`.

## Invariants

- Two prefix tokens (CLS then distillation) precede the patch tokens: `num_prefix_tokens = 2`, and `pos_embed` has shape
  `(num_patches + 2, dim)` [ast.py:AudioSpectrogramTransformer.\_\_init\_\_]. Prefix tokens are cast to the patch
  embedding's output dtype before concatenation, and positional embeddings are cast to that dtype and added afterwards
  [ast.py:AudioSpectrogramTransformer.embed_tokens].
- `global_pool="token"` averages the normalized CLS and distillation tokens; other modes go through
  `meristax.utils.pool_sd`. `"avg"`, `"avgmax"` and `"max"` exclude prefix tokens, while `"cls_patch_mean"` concatenates
  the CLS token with the patch-token mean and doubles the head input width to `2 * dim`
  \[ast.py:AudioSpectrogramTransformer.\_\_call\_\_, ast.py:AudioSpectrogramTransformer.\_\_init\_\_,
  src/meristax/utils.py:pool_sd\].
- The constructor accepts and discards extra `**kwargs`, so a mistyped factory override is ignored
  [ast.py:AudioSpectrogramTransformer.\_\_init\_\_, ast.py:\_build_ast].
- `num_classes=None` or `<= 0` replaces the head with `eqx.nn.Identity`; `head_norm_layer=None` gives an identity head
  norm, and `head_norm_eps=None` gives the head norm the shared `eps` [ast.py:AudioSpectrogramTransformer.\_\_init\_\_].
  The constructor defaults (`act_layer="gelu"`, the tanh approximation; `eps=1e-5`; no head norm) are not the reference
  AST; the factories set their own [ast.py:\_AST_REGISTRY].
- Keys are split with `split_for_mode`, so forward methods run without a key only when `inference=True`
  [ast.py:AudioSpectrogramTransformer.features].
- `pretrained=True` is accepted for the variants the release manifest publishes,
  `ast_base_patch16_audioset_10_10_0_4593` and `ast_base_patch16_speechcommands_v2_10_10_0_9812` \[ast.py:\_build_ast,
  ../../core/factory.py:build_model_variant\]. These two variants use `exactgelu`, a LayerNorm head norm, and
  `eps=1e-12`; the SpeechCommands variant uses `input_tdim=128` and 35 classes [ast.py:\_AST_REGISTRY].
- `ast_tiny_patch16_224`, `ast_small_patch16_224`, `ast_base_patch16_224`, and `ast_base_patch16_384` use
  `_AST_REFERENCE_CFG`, the reference AST (YuanGongND/ast: a timm 0.4.5 DeiT backbone plus `mlp_head`): `exactgelu`,
  `eps=1e-6` in the blocks and final norm, and a LayerNorm head norm with `head_norm_eps=1e-5` (PyTorch's default eps in
  the upstream `mlp_head`) [ast.py:\_AST_REFERENCE_CFG]. The pretrained variants do not inherit these settings, so that
  they stay identical to the converted Hugging Face checkpoints.
- Model modules may export public names only through `__all__`; the auto-importer skips a module named `registry`
  [\_\_init\_\_.py].

## Side Effects

- Importing the package imports every model module and registers `AudioSpectrogramTransformer` in the global model
  registry via `@register_model("ast", modality="audio")` [ast.py:AudioSpectrogramTransformer].
- `pretrained=True` makes `meristax.core.factory.build_model_variant` load weights through
  `meristax.serialization.load_weights`, which downloads the checkpoint \[ast.py:\_build_ast,
  src/meristax/core/factory.py:build_model_variant\].

## Verification

- Run: `devenv shell -- uv run pytest tests/audio/test_ast.py -q`
