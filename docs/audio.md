# Audio models

`meristax.audio` provides the Audio Spectrogram Transformer ([AST](https://arxiv.org/abs/2104.01778)) and a
checkpoint-faithful CPU adapter that turns raw waveforms or WAV files into the exact log-mel inputs the two pretrained
AST checkpoints expect. Use this page to classify audio clips with the pretrained AudioSet or SpeechCommands models,
extract AST features, or build a randomly initialized AST for your own spectrograms.

## Input contract

AST models consume one unbatched log-mel spectrogram shaped `(time, frequency)`, for example `(1024, 128)`. The input
size is fixed at construction (`input_tdim`, `input_fdim`); any other shape raises `AssertionError`. Batch clips with
`jax.vmap`. Every endpoint takes `key=None` and `inference=None`; pass `inference=True` (a Python bool) to disable
dropout and drop-path and run without a key.

| Endpoint                                                                             | Returns                                                                                                            |
| ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------ |
| `model(x)`                                                                           | `(num_classes,)` logits, or pooled features when `num_classes` is `None` or `<= 0`                                 |
| `model.features(x)`                                                                  | `(2 + num_patches, dim)` pre-norm tokens: CLS, distillation, then patches                                          |
| `model.embed_tokens(x, *, key=None, inference=None)`                                 | `(2 + num_patches, dim)` embedded tokens: CLS, distillation, then patches, plus the position table and its dropout |
| `model.forward_features(x)`                                                          | dict with `x_norm_cls_token`, `x_norm_dist_token`, `x_norm_patchtokens`, `x_prenorm`                               |
| `model.intermediate_features(x, indices=None, n_last_blocks=None, apply_norm=False)` | tuple of selected block outputs `(2 + num_patches, dim)`, after the final norm with `apply_norm=True`              |

With the default `global_pool="token"`, the classifier averages the normalized CLS and distillation tokens. Patches are
`16 x 16` with a stride of `fstride` along frequency and `tstride` along time; `model.grid_size` gives the
`(frequency, time)` patch grid.

## Run a small AST offline

Factories accept config overrides, so a small randomly initialized AST runs in milliseconds on CPU. This one takes
`(64, 32)` spectrograms:

```python
import jax
import jax.numpy as jnp
import jax.random as jr

import meristax.audio.models as mxam
from meristax.audio import get_ast_preprocessing_spec

key = jr.PRNGKey(0)
model = mxam.ast_tiny_patch16_224(
    input_tdim=64,
    input_fdim=32,
    dim=32,
    fstride=16,
    tstride=16,
    num_heads=4,
    depths=[1],
    num_classes=10,
    key=key,
)
spectrogram = jr.normal(key, (64, 32))  # (time, frequency)

logits = model(spectrogram, inference=True)
tokens = model.features(spectrogram, inference=True)
aux = model.forward_features(spectrogram, inference=True)
print(logits.shape, tokens.shape, model.grid_size)  # (10,) (10, 32) (2, 4)
print(aux["x_norm_patchtokens"].shape)  # (8, 32)

batch = jr.normal(key, (3, 64, 32))
batch_logits = jax.vmap(lambda x: model(x, inference=True))(batch)
print(batch_logits.shape)  # (3, 10)
```

## Variants and pretrained checkpoints

All factories live in `meristax.audio.models` and take `pretrained=False`, `inference_mode=True`, `key=None`, and config
overrides. Defaults are a `(1024, 128)` input, `fstride=tstride=10`, and 527 AudioSet classes.

| Factory                                           | Width / heads / blocks | Input         | Classes | Pretrained weights                    |
| ------------------------------------------------- | ---------------------- | ------------- | ------: | ------------------------------------- |
| `ast_tiny_patch16_224`                            | 192 / 3 / 12           | `(1024, 128)` |     527 | no                                    |
| `ast_small_patch16_224`                           | 384 / 6 / 12           | `(1024, 128)` |     527 | no                                    |
| `ast_base_patch16_224`                            | 768 / 12 / 12          | `(1024, 128)` |     527 | no                                    |
| `ast_base_patch16_384`                            | 768 / 12 / 12          | `(1024, 128)` |     527 | no (same architecture as `_224`)      |
| `ast_base_patch16_audioset_10_10_0_4593`          | 768 / 12 / 12          | `(1024, 128)` |     527 | AudioSet, 10x10 strides, 0.4593 mAP   |
| `ast_base_patch16_speechcommands_v2_10_10_0_9812` | 768 / 12 / 12          | `(128, 128)`  |      35 | SpeechCommands V2-35, 98.12% accuracy |

`pretrained=True` is accepted only for the last two factories; the others raise `ValueError`. The four randomly
initialized factories follow the reference AST (a DeiT backbone plus a LayerNorm-and-linear head): exact GELU,
`eps=1e-6` in the blocks and final norm, and a LayerNorm head norm with `eps=1e-5`. Their class, distillation and
position tokens start from a normal with standard deviation 0.02, as in the reference, and their block linear layers use
timm's `trunc_normal_(std=0.02)` weights with zero biases; the head and patch convolution keep the PyTorch default. The
pretrained AudioSet checkpoint is the weight-averaged release and the SpeechCommands checkpoint the non-averaged one;
both use exact GELU, a LayerNorm head norm, and `eps=1e-12` throughout. AST weights are under the BSD 3-Clause license;
see the [pretrained-model license index](../LICENSES/pretrained/README.md).

Logit indices follow the upstream checkpoints' class order. Meristax does not ship class-name lists: read the `id2label`
mapping from the upstream model configuration
([`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593),
[`MIT/ast-finetuned-speech-commands-v2`](https://huggingface.co/MIT/ast-finetuned-speech-commands-v2)).

## Preprocess waveforms for the pretrained checkpoints

The pretrained checkpoints expect Kaldi log-mel filter banks computed exactly as upstream, normalized with
checkpoint-specific statistics. `meristax.audio` reproduces that pipeline for both checkpoints:

| Function or class                                           | Purpose                                                                                                                |
| ----------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `get_ast_preprocessing_spec(variant)`                       | Returns the frozen `AudioPreprocessingSpec` for one of the two pretrained variants.                                    |
| `preprocess_ast_waveform(waveform, sampling_rate, *, spec)` | Mono `(samples,)` or channel-first `(channels, samples)` float waveform to `(max_frames, num_mel_bins)` float32 NumPy. |
| `load_ast_wav(path, *, spec)`                               | Decodes a local, uncompressed 16-bit PCM WAV file and calls `preprocess_ast_waveform`.                                 |
| `AudioPreprocessingSpec`                                    | Immutable record of the checkpoint, revision, resampler, filter-bank, and normalization settings.                      |

The spec itself is plain Python and needs no optional dependency:

```python
spec = get_ast_preprocessing_spec("ast_base_patch16_audioset_10_10_0_4593")
print(spec.sample_rate, spec.max_frames, spec.num_mel_bins)  # 16000 1024 128
print(spec.normalization_mean, spec.normalization_std)  # -4.2677393 4.5689974

speech_spec = get_ast_preprocessing_spec(
    "ast_base_patch16_speechcommands_v2_10_10_0_9812"
)
print(speech_spec.max_frames)  # 128
```

Computing features needs the `audio` extra (`torch` and `torchaudio`):

```bash
pip install "meristax[audio]"
```

Waveforms must be float amplitudes in `[-1, 1]`. Channels are averaged to mono, other sample rates are resampled to 16
kHz, and the result is truncated or end-padded to `spec.max_frames` frames. Preprocessing is a host-side NumPy and
TorchAudio step and is not jittable; run it before handing arrays to JAX. This example builds a one-second stereo tone
at 44.1 kHz, preprocesses it directly, and also writes and reloads it as a WAV file:

```python docs-test:requires=torch,torchaudio
import wave

import numpy as np

from meristax.audio import load_ast_wav, preprocess_ast_waveform

rate = 44_100
t = np.arange(rate) / rate
tone = 0.3 * np.sin(2 * np.pi * 440.0 * t)
stereo = np.stack([tone, tone]).astype(np.float32)  # (channels, samples)

fbank = preprocess_ast_waveform(stereo, rate, spec=spec)
print(fbank.shape, fbank.dtype)  # (1024, 128) float32

with wave.open("tone.wav", "wb") as wav:
    wav.setnchannels(2)
    wav.setsampwidth(2)  # 16-bit PCM
    wav.setframerate(rate)
    wav.writeframes((stereo.T * 32767).astype("<i2").tobytes())
print(load_ast_wav("tone.wav", spec=spec).shape)  # (1024, 128)
```

`load_ast_wav` reads only local, uncompressed 16-bit PCM WAV files. Other AST variants have no waveform helper because
their preprocessing contract is not pinned; feed them spectrograms you compute yourself. The pinned upstream revisions,
dependency choice, and measured parity are documented in [AST waveform preprocessing](audio_preprocessing.md).

## Classify a clip end to end

Preprocess the waveform with the spec that matches the checkpoint, then call the model:

```python docs-test:network docs-test:requires=torch,torchaudio
import jax
import numpy as np

import meristax.audio.models as mxam
from meristax.audio import get_ast_preprocessing_spec, preprocess_ast_waveform

variant = "ast_base_patch16_audioset_10_10_0_4593"
spec = get_ast_preprocessing_spec(variant)
rate = 48_000
waveform = (0.3 * np.sin(2 * np.pi * 440.0 * np.arange(rate) / rate)).astype(np.float32)
x = preprocess_ast_waveform(waveform, rate, spec=spec)  # (1024, 128)

model = mxam.ast_base_patch16_audioset_10_10_0_4593(pretrained=True)
logits = model(x, inference=True)  # (527,)
top5 = jax.numpy.argsort(logits)[::-1][:5]
print(top5.tolist())  # AudioSet class indices; see upstream id2label
```

Precomputed log-mel inputs need no optional dependency. Use the same normalization as the checkpoint
(`(fbank - spec.normalization_mean) / (spec.normalization_std * spec.normalization_scale)`) for meaningful outputs:

```python docs-test:network
import jax.numpy as jnp

import meristax.audio.models as mxam

model = mxam.ast_base_patch16_speechcommands_v2_10_10_0_9812(pretrained=True)
x = jnp.zeros((128, 128))  # (time, frequency), already normalized

logits = model(x, inference=True)  # (35,)
features = model.forward_features(x, inference=True)
print(features["x_norm_cls_token"].shape)  # (768,)
```

For fine-tuning AST on your own labels, see the [fine-tuning guide](finetuning/index.md); for reduced-precision
inference, see [precision](precision.md).
