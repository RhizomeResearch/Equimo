# Prompts and Prefixes

Prompt tuning learns extra input tokens and leaves every backbone weight frozen. Visual prompt tuning
[(VPT; Jia et al. 2022)](references.md) inserts trainable tokens before the transformer blocks of a ViT-like model;
prefix tuning (Li and Liang 2021) prepends trainable key/value prefixes inside each attention layer. Both wrap the model
rather than its layers, and train through `TrainableSpec(mode="peft")` like the other [PEFT methods](peft_methods.md).

## Visual prompt tuning

`apply_prompts` returns a `PromptedModel` whose `base` is the original model and whose `prompts` are the trainable
tokens. `VPTDeepConfig` inserts a fresh set of tokens before every block; `PromptConfig` defaults to shallow prompts
inserted once:

```python
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm

model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=10,
    key=jr.PRNGKey(0),
)
image = jr.normal(jr.PRNGKey(1), (3, 32, 32))

prompted = mxft.apply_prompts(model, mxft.VPTDeepConfig(num_tokens=4), key=jr.PRNGKey(2))
plan = mxft.prepare_finetune(prompted, trainable=mxft.TrainableSpec(mode="peft", method_name="prompt"))
print(plan.report.target_paths)  # ('base.head.weight', 'base.head.bias', 'prompts.0', 'prompts.1')
print(prompted(image, inference=True).shape)  # (10,)

shallow = mxft.apply_prompts(model, mxft.PromptConfig(num_tokens=4), key=jr.PRNGKey(3))
```

The wrapper is called like the model, with `key=None, inference=True` keywords. As in VPT, the call applies the base's
final norm and reads out the base's `global_pool` before the head: `"token"` reads the CLS token, which follows the
prompts with `prepend_to="before_all"` or `"input"`, and `"avg"` (the `VisionTransformer` default) averages the patch
tokens. On an `AudioSpectrogramTransformer` base the call mirrors AST's readout: `"token"` (its default) averages the
normalized CLS and distillation tokens, as the reference AST does, and `head_norm` runs before the head. `VPTDeepConfig`
gives every transformer layer its own prompts. A base `global_pool` the prompted layout cannot apply makes the call
raise `ValueError`, and bases without a token sequence (hierarchical backbones such as FasterViT or SHViT) raise
`ValueError` in `apply_prompts`. `prompted.forward_features(image)` returns the normalized prompted tokens, which
`extract_features` and `LinearProbe` pool, and which `make_attention_pool_probe` splits into CLS and patch tokens at the
prompt layout, while `features()` stops before the norm. The default `pool="auto"` gives the same readout as the call,
except that it always returns one vector: for a base with `global_pool=""` it reads the CLS token, or the patch mean
without one. Prompt tokens are excluded from patch pooling by default (`exclude_prompt_tokens_from_pool=True`), so the
readout sees only the image tokens. With `False`, average readouts and named `mean_patch`/`cls_patch_mean` average the
prompt and patch tokens, never the registers. `PromptConfig` exposes `num_tokens` (10), `depth` (`shallow`, `deep`, or
`all`), `init` (`auto`: VPT's xavier-uniform `U(-v, v)`, `v = sqrt(6 / (in_channels * patch_area + dim))`, on ViT and
AST bases, otherwise `normal` with `init_std` 0.02), `prepend_to` (`after_cls`, `before_all`, or `input`),
`prompt_dropout`, `train_head`, and `base_mode`. As in VPT, a frozen ViT or AST base runs in inference mode while the
prompts train, so its dropout, drop-path and train-time RoPE coordinate augmentation stay off; only prompt dropout and
the head follow `inference`. With the default `base_mode="auto"`, text bases (as in P-Tuning v2 and soft prompt tuning)
and bases holding other PEFT wrappers (LoRA, adapters, ...) run in the call's mode instead. When you also train base
layers of a ViT or AST directly (full or partial fine-tuning, norms, `head_plus_norm`), `prepare_finetune` switches the
model to `base_mode="caller"` so their dropout runs. VPT itself keeps the encoder in eval mode for every prompted
transfer, so pass `base_mode="inference"` to reproduce it. Training only biases (`mode="bias"`, `train_bias`, BitFit)
keeps the base in inference, as VPT's `prompt+bias` transfer does; pass `base_mode="caller"` yourself when you partition
the model without `prepare_finetune`. A deep model must hold one prompt per transformer layer (a shallow or shared one
exactly one), which `PromptedModel` and `load_delta` check. `SoftPromptConfig` is the soft-prompt preset (20 tokens
prepended to the input embeddings) for token models with `blocks` and a `token_embed`; the Meristax
`TextTransformerEncoder` and `CausalTextTransformer` are not supported yet, and `apply_prompts` raises `ValueError` for
them. `mxft.vpt_deep(model, key=..., num_tokens=10)` applies deep VPT in one call.

## Prefix tuning

`apply_prefixes` wraps supported attention modules with trainable K/V prefixes and returns a `PrefixTunedModel`. By
default each layer's prefixes come from a small projection network (`prefix_projection=True`); unsupported attention
shapes raise a clear error:

```python
prefixed = mxft.apply_prefixes(model, mxft.PrefixConfig(num_prefix_tokens=4), key=jr.PRNGKey(4))
plan = mxft.prepare_finetune(prefixed, trainable=mxft.TrainableSpec(mode="peft", method_name="prefix"))
print(prefixed(image, inference=True).shape)  # (10,)
```

`PrefixConfig` defaults to 16 prefix tokens at every depth (`depth="deep"`). For text encoders,
`meristax.finetune.language.prefix_encoder(model, key=..., num_prefix_tokens=16)` applies it in one call.

## Scale/shift and IA3

Scale/shift (SSF) and IA3 also learn only vectors, but they wrap individual layers and fold into the base weights
afterwards. Both start at the identity and use the same `peft` trainability path:

```python
ssf = mxft.apply_scale_shift(model)
ia3 = mxft.apply_ia3(model)
plan = mxft.prepare_finetune(ia3, trainable=mxft.TrainableSpec(mode="peft", method_name="ia3"))
print(plan.report.target_paths[0], plan.report.mergeable)  # blocks.0.blocks.0.attn.qkv.ia3 True
```

See [PEFT methods](peft_methods.md) for their targets and merging. Prompts and prefixes cannot be folded into weights:
save them as deltas with `method="prompt"` or `method="prefix"` (see [serialization](serialization.md)).
