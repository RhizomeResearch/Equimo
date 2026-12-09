# Language models and tokenizers

`meristax.language` provides text encoders and the tokenizers that feed them: a bidirectional `TextTransformerEncoder`
(used by TIPS), a CLIP-style `CausalTextTransformer` (used by SAM 3.1), the block stack both are built on, a
padding-aware average pool, and SentencePiece and CLIP BPE tokenizers. Use this page to encode text into embeddings, to
pair the TIPS text towers with their image towers for zero-shot classification, or to build a randomly initialized text
encoder for your own training.

## Install

The encoders need only the base package. Each tokenizer has its own optional extra:

| Extra      | Installs                               | Needed for                                  |
| ---------- | -------------------------------------- | ------------------------------------------- |
| `language` | `tensorflow`, `tensorflow-text`        | `SentencePieceTokenizer` (TIPS)             |
| `clip`     | `ftfy`, `regex`                        | `ClipBpeTokenizer` (SAM 3.1)                |
| `extras`   | `matplotlib`, `pillow`, `scikit-learn` | image loading and plots in the TIPS example |

```bash
pip install "meristax[language,clip,extras]"
```

Without the extra, constructing the tokenizer raises an `ImportError` that names the extra to install.

## Encode token ids with `TextTransformerEncoder`

`TextTransformerEncoder(dim, mlp_ratio, depth, num_heads, vocab_size, *, key, scale_sqrt_depth=True, act_layer=jax.nn.gelu, temperature=-1.0, weight_init="jax")`
embeds token ids, multiplies them by `sqrt(dim)` when `scale_sqrt_depth` is set, adds sinusoidal position embeddings,
and runs a stack of pre-norm attention blocks. Its input contract, for one unbatched sequence of length `L`:

| Argument       | Shape  | Meaning                                                            |
| -------------- | ------ | ------------------------------------------------------------------ |
| `ids`          | `(L,)` | Integer token ids.                                                 |
| `padding_mask` | `(L,)` | `1` (or `True`) marks padding, `0` marks a real token.             |
| `key`          | -      | PRNG key; optional when `inference=True` (a Python bool).          |
| `inference`    | -      | `True` disables dropout and drop-path and makes the call key-free. |

Padding is excluded from attention, from the feed-forward mask, and from the final pool. The endpoints are:

| Endpoint                                                             | Returns                                      |
| -------------------------------------------------------------------- | -------------------------------------------- |
| `model(ids, padding_mask)`                                           | `(dim,)` mean of the non-padded final tokens |
| `model.features(ids, padding_mask)`                                  | `(L, dim)` final-LayerNorm tokens            |
| `model.intermediate_features(..., indices=None, n_last_blocks=None)` | tuple of selected block outputs `(L, dim)`   |

Random weights follow the references. `TextTransformerEncoder` uses the TIPS Scenic init (`weight_init="jax"`:
xavier-uniform kernels, zero attention biases, `normal(1e-6)` feed-forward biases, and token embeddings from
`normal(dim ** -0.5)`), and `CausalTextTransformer` uses PyTorch's `nn.MultiheadAttention` defaults
(`weight_init="torch_mha"`). `TransformerEncoderStack` keeps the Equinox default unless you pass `weight_init`.

```python
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from meristax.language import (
    CausalTextTransformer,
    ClipBpeTokenizer,
    SentencePieceTokenizer,
    TextTransformerEncoder,
    TransformerEncoderStack,
    global_avg_pooling,
)
from meristax.serialization import load_weights

key = jr.PRNGKey(0)
encoder = TextTransformerEncoder(
    dim=32, mlp_ratio=2.0, depth=2, num_heads=4, vocab_size=100, key=key
)

ids = jnp.array([5, 17, 42, 8, 0, 0, 0, 0])
padding_mask = jnp.array([0, 0, 0, 0, 1, 1, 1, 1])  # 1 = padding

pooled = encoder(ids, padding_mask, inference=True)
tokens = encoder.features(ids, padding_mask, inference=True)
last_two = encoder.intermediate_features(
    ids, padding_mask, inference=True, n_last_blocks=2
)
print(pooled.shape, tokens.shape, len(last_two))  # (32,) (8, 32) 2
```

The modules are unbatched. Batch sequences of the same length with `jax.vmap`:

```python
batch_ids = jnp.stack([ids, jnp.array([3, 9, 0, 0, 0, 0, 0, 0])])
batch_mask = jnp.stack([padding_mask, jnp.array([0, 0, 1, 1, 1, 1, 1, 1])])

embeddings = jax.vmap(lambda i, m: encoder(i, m, inference=True))(
    batch_ids, batch_mask
)
print(embeddings.shape)  # (2, 32)
```

`temperature` is stored on the module for callers that need a contrastive logit scale (the TIPS example below divides
similarities by it); the forward pass does not read it.

## Pool and stack building blocks

`global_avg_pooling(inputs, compatible_paddings, pooling_dims, epsilon=1e-8)` averages the tokens whose padding value is
`0`. It accumulates `bfloat16` and `float16` inputs in `float32` and returns the input dtype. The pooled
`TextTransformerEncoder` output is exactly this pool over `features`:

```python
manual = global_avg_pooling(tokens, padding_mask[:, None], pooling_dims=[0])
print(jnp.allclose(manual, pooled))  # True
```

`TransformerEncoderStack(dim, depth, num_heads, mlp_ratio, *, key, act_layer=jax.nn.gelu)` is the modality-neutral stack
of core `AttentionBlock`s used by both encoders. It maps `(L, dim)` tokens to `(L, dim)`. Its masks use the opposite
convention to `padding_mask`: `True` means "may attend" (`attn_mask`) or "keep" (`ffn_mask`); `mask` sets both.

```python
stack = TransformerEncoderStack(dim=32, depth=2, num_heads=4, mlp_ratio=2.0, key=key)
x = jr.normal(key, (8, 32))
valid = padding_mask == 0

y = stack(
    x,
    inference=True,
    attn_mask=valid[None, None, :],  # (heads, queries, keys), broadcast
    ffn_mask=valid[:, None],
)
print(y.shape)  # (8, 32)
```

## Per-token features with `CausalTextTransformer`

`CausalTextTransformer(dim, mlp_ratio, depth, num_heads, vocab_size, context_length, *, key, out_dim=None, act_layer=jax.nn.gelu, weight_init="torch_mha")`
is a CLIP-style text transformer with learned position embeddings and a causal attention mask. Inputs must have length
`context_length`. Both `model(token_ids, padding_mask)` and `model.features(...)` return per-token features
`(context_length, out_dim)`, or `(context_length, dim)` when `out_dim=None`. `inference` defaults to `True` here.

Tokens are padded on the right, so the causal mask alone keeps padding away from real tokens: `padding_mask` (`True` for
padding) is not used by the computation. Padded output rows are not zeroed; use the mask to ignore them.

```python
causal = CausalTextTransformer(
    dim=16,
    mlp_ratio=2.0,
    depth=2,
    num_heads=2,
    vocab_size=64,
    context_length=6,
    out_dim=8,
    act_layer="exactgelu",
    key=key,
)
token_ids = jnp.array([5, 7, 11, 13, 0, 0])
causal_padding = jnp.array([False, False, False, False, True, True])

per_token = causal(token_ids, causal_padding)
print(per_token.shape)  # (6, 8)
real_tokens = per_token[~causal_padding]
```

`sam31_text(pretrained=False, inference_mode=True, **kwargs)` builds the SAM 3.1 text encoder: 32 tokens, width 1024, 24
blocks, exact GELU, and a projection to 256. Its weights are under the SAM License, and `pretrained=True` rejects config
overrides. See the [SAM 3.1 guide](sam3.md) for how its features drive concept segmentation.

## Tokenize text

Both tokenizers return a NumPy `(token_ids, padding_mask)` pair shaped `(len(texts), length)`, ready for `jax.vmap` over
the encoders above.

### `ClipBpeTokenizer` (SAM 3.1)

`ClipBpeTokenizer(context_length=32, path=None)` reads the packaged MIT CLIP vocabulary (or a gzip-compressed vocabulary
at `path`, a `str` or `os.PathLike`) and never touches the network. `encode(texts)` takes a list of strings (a single
`str` raises `TypeError`), lower-cases and cleans them, adds the start and end tokens, pads with id `0`, and truncates
while keeping the end token. It returns `int32` ids and a `bool` mask where `True` marks padding. Id `0` is a real CLIP
token, so only the mask identifies padding.

```python docs-test:requires=ftfy,regex
clip_tokenizer = ClipBpeTokenizer()
clip_ids, clip_padding = clip_tokenizer.encode(["a photo of a cat", "a dog"])

print(clip_ids.shape, clip_ids.dtype, clip_padding.dtype)  # (2, 32) int32 bool
print(clip_ids[0, :7].tolist())  # [49406, 320, 1125, 539, 320, 2368, 49407]
```

With the pretrained SAM 3.1 text encoder:

```python docs-test:network docs-test:requires=ftfy,regex
import jax

from meristax.language import ClipBpeTokenizer, sam31_text

text_model = sam31_text(pretrained=True)
ids, padding = ClipBpeTokenizer().encode(["a red car", "person"])

features = jax.vmap(text_model)(ids, padding)
print(features.shape)  # (2, 32, 256)
```

### `SentencePieceTokenizer` (TIPS)

`SentencePieceTokenizer(identifier=None, url=None, path=None, repository=DEFAULT_TOKENIZER_REPOSITORY, expected_sha256=None)`
loads a SentencePiece model from one of three sources (first match wins): a Meristax tokenizer `identifier` such as
`"sentencepiece_tips"`, an `http(s)://` `url`, or a local `path` (`str` or `os.PathLike`). Downloads are cached under
`~/.cache/meristax/tokenizers/` and verified against a pinned or supplied SHA-256 digest.

`encode(input_text, max_length=64, lowercase=True)` tokenizes a list of strings without adding BOS/EOS tokens, pads or
truncates to `max_length` with id `0`, and returns integer ids and an integer mask where `1` marks padding, matching
`TextTransformerEncoder`.

```python docs-test:network docs-test:requires=tensorflow,tensorflow_text
from meristax.language import SentencePieceTokenizer

tokenizer = SentencePieceTokenizer(identifier="sentencepiece_tips")
ids, padding = tokenizer.encode(["A baby discovering happiness", "A computer"])
print(ids.shape, padding.shape)  # (2, 64) (2, 64)
```

## TIPS text encoders

[TIPS](https://github.com/google-deepmind/tips) pairs each image tower in `meristax.vision.models` (`tips_vits14_hr`,
`tips_vitb14_hr`, ...) with a text tower. The text towers are published as `TextTransformerEncoder` archives but have no
factory function: build the encoder with the configuration below, then load the archive with
`meristax.serialization.load_weights(model, identifier=...)`. Every TIPS text tower uses `vocab_size=32000`,
`scale_sqrt_depth=True`, `act_layer="relu"`, and the `"sentencepiece_tips"` tokenizer.

| Weights identifier         | Image tower           | `dim` | `num_heads` | `depth` | `mlp_ratio`   | `temperature`          |
| -------------------------- | --------------------- | ----: | ----------: | ------: | ------------- | ---------------------- |
| `tips_vits14_hr_text`      | `tips_vits14_hr`      |   384 |           6 |      12 | `4.0`         | `0.005497702397406101` |
| `tips_vitb14_hr_text`      | `tips_vitb14_hr`      |   768 |          12 |      12 | `4.0`         | `0.00397537462413311`  |
| `tips_vitl14_hr_text`      | `tips_vitl14_hr`      |  1024 |          16 |      12 | `4.0`         | `0.004205586854368448` |
| `tips_vitso400m14_hr_text` | `tips_vitso400m14_hr` |  1152 |          16 |      27 | `4304 / 1152` | `0.002699660835787654` |
| `tips_vitg14_hr_text`      | `tips_vitg14_hr`      |  1536 |          24 |      12 | `4.0`         | `0.003517505945637822` |
| `tips_vitg14_lr_text`      | `tips_vitg14_lr`      |  1536 |          24 |      12 | `4.0`         | `0.003806645981967449` |

`load_weights` checks the archive's structural signature against the model you pass, so the configuration must match the
table. The TIPS weights are under CC BY 4.0; see the
[pretrained-model license index](../LICENSES/pretrained/README.md#tips).

```python docs-test:network
import jax.random as jr

from meristax.language import TextTransformerEncoder
from meristax.serialization import load_weights

text_encoder = TextTransformerEncoder(
    dim=768,
    mlp_ratio=4.0,
    depth=12,
    num_heads=12,
    vocab_size=32000,
    scale_sqrt_depth=True,
    act_layer="relu",
    temperature=0.00397537462413311,
    key=jr.PRNGKey(0),
)
text_encoder = load_weights(text_encoder, identifier="tips_vitb14_hr_text")
```

The random-init configuration is identical, so you can check shapes offline with the same constructor:

```python
tips_s_text = TextTransformerEncoder(
    dim=384,
    mlp_ratio=4.0,
    depth=12,
    num_heads=6,
    vocab_size=32000,
    scale_sqrt_depth=True,
    act_layer="relu",
    temperature=0.005497702397406101,
    key=key,
)
tips_ids = np.zeros((64,), dtype=np.int32)
tips_padding = np.ones((64,), dtype=np.int32)
tips_ids[:3], tips_padding[:3] = [12, 345, 678], 0
print(tips_s_text(tips_ids, tips_padding, inference=True).shape)  # (384,)
```

## Zero-shot image classification with TIPS

This example scores an image against free-form captions with the TIPS ViT-S/14 image and text towers, then shows a PCA
of the patch features next to the image. It reads the repository's sample image
([`docs/assets/demo.jpg`](assets/demo.jpg)) from a checkout's root directory; point `image_path` at any RGB image. The
image tower takes a `(3, 448, 448)` image in `[0, 1]` and returns one CLS token, one register token, and `32 x 32` patch
tokens.

```python docs-test:network docs-test:requires=tensorflow,tensorflow_text,PIL,matplotlib,sklearn
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.vision.models as mxvm
from meristax.language import SentencePieceTokenizer, TextTransformerEncoder
from meristax.serialization import load_weights
from meristax.utils import PCAVisualizer, normalize, plot_image_and_feature_map
from meristax.vision.io import load_image

image_path = "docs/assets/demo.jpg"
image = load_image(image_path, size=448)
captions = ["A baby discovering happiness", "A computer"]

image_encoder = mxvm.tips_vits14_hr(pretrained=True)
text_encoder = TextTransformerEncoder(
    dim=384,
    mlp_ratio=4.0,
    depth=12,
    num_heads=6,
    vocab_size=32000,
    scale_sqrt_depth=True,
    act_layer="relu",
    temperature=0.005497702397406101,
    key=jr.PRNGKey(0),
)
text_encoder = load_weights(text_encoder, identifier="tips_vits14_hr_text")

ids, padding = SentencePieceTokenizer(identifier="sentencepiece_tips").encode(
    captions, max_length=64
)
text_embedding = normalize(
    jax.vmap(lambda i, m: text_encoder(i, m, inference=True))(ids, padding)
)

out = image_encoder.forward_features(image, inference=True)
cls_token = normalize(out["x_norm_cls_token"])
patches = out["x_norm_patchtokens"].reshape(448 // 14, 448 // 14, -1)

probs = jax.nn.softmax((cls_token @ text_embedding.T) / text_encoder.temperature)
best = int(jnp.argmax(probs))
print(f"{captions[best]}: {float(probs[best]):.2%}")

pca = PCAVisualizer(patches)
plot_image_and_feature_map(
    image.transpose(1, 2, 0),
    pca(patches),
    "zero_shot.png",
    "Input Image",
    f"{captions[best]}, prob: {float(probs[best]) * 100:.2f}%",
)
```

The saved figure looks like this:

![Output of TIPS zero-shot classification](assets/0-shot.png)

## Other text towers

SigLIP 2 checkpoints in Meristax are vision towers only (`siglip2_*` in [the vision guide](vision.md)); no SigLIP 2 text
encoder is provided. Text encoders with pretrained weights are therefore the six TIPS towers above and `sam31_text`. For
saving, loading, and verifying archives, see [checkpoints](checkpoints.md); for the full list of pretrained identifiers,
see [pretrained models](pretrained.md).
