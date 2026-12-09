"""Prompt tuning wrappers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from meristax.core._prng import (
    default_key_for_mode,
    site_key,
    split_for_mode,
    split_optional_key,
)
from meristax.core.intermediates import intermediate_indices
from meristax.core.layers._apply import _apply_linear
from meristax.core.layers.generic import BlockChunk
from meristax.core.layers.rotary import RotaryFactors, insert_rotary_identity

from .._blocks import prefix_token_count
from .._typing import PyTree
from . import _common
from .base import iter_wrappers


@dataclass(frozen=True)
class PromptConfig:
    """Configuration for visual/soft prompt tuning.

    ``init`` draws the prompts. ``"vpt_xavier_uniform"`` is VPT's
    ``U(-v, v)`` with ``v = sqrt(6 / (fan_in + dim))``, where ``fan_in`` is the
    patch projection's input channels times its patch area; ``"normal"`` draws
    ``N(0, init_std**2)``; ``"from_embedding_if_available"`` copies
    token-embedding rows. ``"auto"`` resolves to ``"vpt_xavier_uniform"`` for
    bases whose ``patch_embed`` has a ``patch_size`` and a ``proj`` with
    ``in_channels`` (ViT, AST), and to ``"normal"`` otherwise.

    ``base_mode`` sets the mode the wrapped base's embedding and blocks run
    in; prompt dropout and the head, which runs outside the base, always follow
    the call. ``"inference"`` runs the base with ``inference=True`` whatever the
    call passes, as VPT keeps its frozen encoder in eval mode. ``"caller"``
    hands the base the call's ``inference`` flag, so the dropout and drop-path
    of base layers that train with the prompts run as the call asks.
    ``"auto"`` picks ``"inference"`` for a patch base (one with a
    ``patch_embed``, such as ViT or AST) holding no other PEFT wrappers. It
    picks ``"caller"`` for a base holding PEFT wrappers, whose leaves train
    under ``TrainableSpec(mode="peft")``, and for token-embedding (text) bases,
    whose soft-prompt and P-Tuning v2 references keep the frozen encoder's
    dropout. In inference mode the base skips its dropout, drop-path and
    train-time coordinate augmentation (RoPE shift, jitter and rescale). Base
    leaves trained without a wrapper are chosen outside the model:
    ``prepare_finetune`` switches ``"auto"`` to ``"caller"`` when its
    ``TrainableSpec`` trains base leaves other than the head and biases
    (``norm``, ``head_plus_norm``, ``partial``, ``full``, ...); pass
    ``"caller"`` when partitioning without it. Bias-only training (``bias``
    mode, ``train_bias``, BitFit) keeps the base in inference, as VPT's
    ``prompt+bias`` transfer keeps its encoder in eval mode. VPT keeps every
    prompted encoder in eval mode, including when it trains the class token
    (``cls+prompt``); the switch for other base leaves is Meristax's own, so
    their dropout and drop-path run. Pass ``base_mode="inference"`` to keep
    VPT's eval-mode encoder for them too.
    """

    num_tokens: int = 10
    depth: Literal["shallow", "deep", "all"] = "shallow"
    init: str = "auto"
    init_std: float = 0.02
    prepend_to: Literal["after_cls", "before_all", "input"] = "after_cls"
    prompt_dropout: float = 0.0
    exclude_prompt_tokens_from_pool: bool = True
    train_head: bool = True
    base_mode: Literal["auto", "inference", "caller"] = "auto"

    def __post_init__(self) -> None:
        if self.base_mode not in {"auto", "inference", "caller"}:
            raise ValueError(
                f"Unsupported prompt base_mode {self.base_mode!r}; expected "
                "auto, inference, or caller."
            )


@dataclass(frozen=True)
class SoftPromptConfig(PromptConfig):
    """Soft prompt tuning defaults: prompts prepended to the input embeddings.

    It applies to token models with ``blocks`` and a ``token_embed``; the
    Meristax ``TextTransformerEncoder`` and ``CausalTextTransformer`` have
    neither, so ``apply_prompts`` rejects them.
    """

    num_tokens: int = 20
    depth: Literal["shallow", "deep", "all"] = "shallow"
    init: str = "from_embedding_if_available"
    prepend_to: Literal["after_cls", "before_all", "input"] = "input"


@dataclass(frozen=True)
class VPTShallowConfig(PromptConfig):
    """Visual Prompt Tuning shallow configuration."""

    num_tokens: int = 50
    depth: Literal["shallow"] = "shallow"
    prompt_dropout: float = 0.0


@dataclass(frozen=True)
class VPTDeepConfig(PromptConfig):
    """Visual Prompt Tuning deep configuration."""

    num_tokens: int = 10
    depth: Literal["deep"] = "deep"
    prompt_dropout: float = 0.0
    prepend_to: Literal["after_cls"] = "after_cls"


@dataclass(frozen=True)
class PTuningV2Config(PromptConfig):
    """P-tuning v2-style deep prompt defaults for language encoders."""

    num_tokens: int = 10
    depth: Literal["shallow", "deep", "all"] = "all"
    share_across_layers: bool = False
    reparameterizer: Literal["none", "mlp"] = "none"


class PromptedModel(eqx.Module):
    """Model wrapper that inserts trainable prompt tokens into feature sequences."""

    base: PyTree
    prompts: tuple[jax.Array, ...]
    config: PromptConfig = eqx.field(static=True)

    def __check_init__(self) -> None:
        one_prompt = _uses_one_prompt(self.config)
        if not one_prompt:
            _check_supported_base(self.base)
        expected = _prompt_count(self.base, self.config)
        if len(self.prompts) != expected:
            layout = "one prompt" if one_prompt else "one prompt per transformer layer"
            raise ValueError(
                f"PromptedModel with depth={self.config.depth!r} needs {layout} "
                f"({expected}); got {len(self.prompts)}."
            )

    @property
    def num_prompt_tokens(self) -> int:
        return self.config.num_tokens

    @property
    def exclude_prompt_tokens_from_pool(self) -> bool:
        return self.config.exclude_prompt_tokens_from_pool

    @property
    def num_base_prefix_tokens(self) -> int:
        return prefix_token_count(self.base)

    @property
    def num_suffix_tokens(self) -> int:
        """Base tokens after the patches, such as ViT-5 registers."""
        return int(getattr(self.base, "num_suffix_tokens", 0))

    @property
    def has_cls_token(self) -> bool:
        """Whether the base sequence starts with a class token.

        A base that declares no token layout, such as a text encoder, reads its
        first token as the class token.
        """
        from ..feature_extraction import _reads_cls_token

        return _reads_cls_token(self.base)

    @property
    def has_dist_token(self) -> bool:
        """Whether a distillation token follows the base's class token."""
        from ..feature_extraction import _has_dist_token

        return _has_dist_token(self.base)

    def features(
        self,
        *args,
        key: jax.Array | None = None,
        inference: bool | None = True,
        **kwargs,
    ) -> jax.Array:
        return self._prompted_tokens(*args, key=key, inference=inference, **kwargs)

    def intermediate_features(
        self,
        *args,
        key: jax.Array | None = None,
        inference: bool | None = True,
        indices: Sequence[int] | None = None,
        n_last_blocks: int | None = None,
        apply_norm: bool = False,
        **kwargs,
    ) -> tuple[jax.Array, ...]:
        """Return selected prompted transformer-layer outputs.

        Layers are counted with block chunks unrolled, as for deep prompts.
        Every output keeps the prompts where ``features()`` places them, so
        readouts split it at the same token layout. With ``apply_norm`` each
        output goes through the base's final ``norm``, as ViT's
        ``intermediate_features(apply_norm=True)`` does.
        """

        norm = getattr(self.base, "norm", None) if apply_norm else None
        if apply_norm and norm is None:
            raise ValueError(
                "apply_norm=True requires a base with a norm; "
                f"{type(self.base).__name__} has none."
            )
        layer_outputs: list[jax.Array] = []
        self._prompted_tokens(
            *args,
            key=key,
            inference=inference,
            layer_outputs=layer_outputs,
            **kwargs,
        )
        wanted = intermediate_indices(
            _num_layers(self.base), indices=indices, n_last_blocks=n_last_blocks
        )
        outputs = (layer_outputs[index] for index in sorted(wanted))
        if norm is None:
            return tuple(outputs)
        return tuple(_map_tokens(norm, output) for output in outputs)

    def _prompted_tokens(
        self,
        *args,
        key: jax.Array | None,
        inference: bool | None,
        layer_outputs: list[jax.Array] | None = None,
        **kwargs,
    ) -> jax.Array:
        if _is_meristax_vit_like(self.base):
            return _meristax_vit_features(
                self.base,
                self.prompts,
                self.config,
                *args,
                key=key,
                inference=inference,
                layer_outputs=layer_outputs,
                **kwargs,
            )
        _check_supported_base(self.base)
        return _simple_token_features(
            self.base,
            self.prompts,
            self.config,
            *args,
            key=key,
            inference=inference,
            layer_outputs=layer_outputs,
            **kwargs,
        )

    @property
    def global_pool(self) -> str:
        """The base's ``global_pool``, else ``"token"`` (its CLS token).

        ``__call__`` and ``extract_features(pool="auto")`` resolve aliases such
        as ``"mean"``. ``__call__`` raises ``ValueError`` for readouts the
        token layout cannot apply; ``extract_features(pool="auto")`` reads
        the CLS token, or the patch mean without one, for those and for ``""``.
        """

        return getattr(self.base, "global_pool", "token")

    def forward_features(
        self,
        *args,
        key: jax.Array | None = None,
        inference: bool | None = True,
        **kwargs,
    ) -> jax.Array:
        """Return the prompted token sequence after the base model's final norm.

        This is the whole sequence, prompts included, as VPT's prompted encoder
        returns it; readouts and probes locate the CLS, prompt, and patch
        tokens through the shared token layout.
        """

        x = self.features(*args, key=key, inference=inference, **kwargs)
        # VPT reads out the encoder-normed sequence. Meristax ViT and AST
        # ``features`` stop before the norm; other token bases end in it.
        if _norms_in_forward_features(self.base):
            x = jax.vmap(self.base.norm)(x)
        return x

    def __call__(
        self,
        *args,
        key: jax.Array | None = None,
        inference: bool | None = True,
        **kwargs,
    ):
        if not hasattr(self.base, "head"):
            raise ValueError(
                "PromptedModel.__call__ reads out prompted features through the base "
                "model's `head`; this base has none, so call `features()` instead."
            )
        from ..feature_extraction import _layout_readout_pool, _prompted_readout_type

        x = self.forward_features(*args, key=key, inference=inference, **kwargs)
        # The base's own readout, at the prompted layout: AST averages its class
        # and distillation tokens, then applies its LayerNorm-and-linear head
        # (YuanGongND/ast src/models/ast_models.py:183-186 at 31088be).
        x = _layout_readout_pool(
            self,
            _prompted_readout_type(self),
            average_distillation_tokens=self.has_dist_token,
        )(x)
        if hasattr(self.base, "head_norm"):
            x = self.base.head_norm(x)
        # VPT trains its head outside the eval-mode encoder, so the head follows
        # the call's mode whatever ``config.base_mode`` is.
        return _apply_linear(self.base.head, x, key=key, inference=inference)


def apply_prompts(
    model: PyTree,
    config: PromptConfig | None = None,
    *,
    key: jax.Array,
) -> PromptedModel:
    """Wrap a model with trainable prompt tokens."""

    config = PromptConfig() if config is None else config
    _validate_prompt_config(config)
    _check_supported_base(model)
    dim = _infer_dim(model)
    prompt_count = _prompt_count(model, config)
    prompts = _init_prompts(model, config, dim, prompt_count, key)
    return PromptedModel(model, prompts, config)


def _prompt_count(model: PyTree, config: PromptConfig) -> int:
    if _uses_one_prompt(config):
        return 1
    return max(1, _num_layers(model))


def _num_layers(model: PyTree) -> int:
    """Transformer layers of a prompted base, with block chunks unrolled."""

    if hasattr(model, "_num_block_layers"):
        return model._num_block_layers()
    return _num_token_layers(model.blocks)


def _infer_dim(model: PyTree) -> int:
    if hasattr(model, "dim"):
        return int(model.dim)
    if hasattr(model, "pos_embed"):
        return int(model.pos_embed.shape[-1])
    if hasattr(model, "token_embed") and hasattr(model.token_embed, "weight"):
        return int(model.token_embed.weight.shape[-1])
    raise ValueError(
        "Could not infer prompt dimension; pass a model with dim metadata."
    )


def _init_prompts(
    model: PyTree,
    config: PromptConfig,
    dim: int,
    prompt_count: int,
    key: jax.Array,
) -> tuple[jax.Array, ...]:
    init = config.init
    if init == "auto":
        init = "normal" if _patch_fan_in(model) is None else "vpt_xavier_uniform"
    shape = (config.num_tokens, dim)
    if init == "vpt_xavier_uniform":
        fan_in = _patch_fan_in(model)
        if fan_in is None:
            raise ValueError(
                "init='vpt_xavier_uniform' needs a base whose patch_embed has a "
                "patch_size and a proj with in_channels; use init='normal'."
            )
        # VPT draws U(-v, v), v = sqrt(6 / (3 * prod(patch_size) + prompt_dim))
        # (KMnP/vpt src/models/vit_prompt/vit.py:56-70 at 4410440): xavier
        # uniform with the fan-in of its RGB patch convolution (in_channels=3,
        # src/models/vit_backbones/vit.py:143,162). Reading the base's channels
        # keeps that fan-in for other inputs, such as AST's mono spectrograms.
        bound = math.sqrt(6.0 / (fan_in + dim))
        return tuple(
            jr.uniform(prompt_key, shape, jnp.float32, -bound, bound)
            for prompt_key in jr.split(key, prompt_count)
        )
    if init == "from_embedding_if_available":
        prompt = _prompt_from_embedding(model, config.num_tokens)
        if prompt is not None:
            return tuple(prompt for _ in range(prompt_count))
        init = "normal"
    if init == "normal":
        return tuple(
            jr.normal(prompt_key, shape, dtype=jnp.float32) * config.init_std
            for prompt_key in jr.split(key, prompt_count)
        )
    raise ValueError(
        f"Unsupported prompt init {config.init!r}; expected auto, "
        "vpt_xavier_uniform, normal, or from_embedding_if_available."
    )


def _patch_fan_in(model: PyTree) -> int | None:
    """Input channels times patch area of the base's patch projection."""

    patch_embed = getattr(model, "patch_embed", None)
    patch_size = getattr(patch_embed, "patch_size", None)
    proj = getattr(patch_embed, "proj", None)
    # PEFT wrappers, such as scale-shift on the patch convolution, keep the
    # wrapped projection as ``base``.
    while hasattr(proj, "base"):
        proj = proj.base
    in_channels = getattr(proj, "in_channels", None)
    if patch_size is None or in_channels is None:
        return None
    return int(in_channels) * math.prod(patch_size)


def _prompt_from_embedding(model: PyTree, num_tokens: int) -> jax.Array | None:
    token_embed = getattr(model, "token_embed", None)
    weight = getattr(token_embed, "weight", None)
    if weight is None:
        return None
    indices = jnp.arange(num_tokens) % weight.shape[0]
    return weight[indices]


def _meristax_vit_features(
    model,
    prompts: tuple[jax.Array, ...],
    config: PromptConfig,
    x: jax.Array,
    *,
    key: jax.Array | None,
    inference: bool | None,
    layer_outputs: list[jax.Array] | None = None,
    **kwargs,
) -> jax.Array:
    base_inference = _base_inference(config, model, inference)
    # The split follows the call's mode, not the base's, so the prompt key and
    # its dropout masks are the same whichever mode the base runs in. Without
    # dropout to draw, no prompt key keeps ``_run_blocks`` from splitting one.
    if key is None or inference is True:
        model_key = default_key_for_mode(key, inference=base_inference)
        prompt_key = None
    else:
        model_key, prompt_key = jr.split(key, 2)
    if layer_outputs is not None:
        # A layer's output is read as the tokens the next layer's transform
        # receives, which only holds when nothing runs between the two.
        for block in model.blocks:
            if isinstance(block, BlockChunk):
                _check_chunk_runs_layer_by_layer(block)
    mask = kwargs.pop("mask", None)
    key_pos = split_for_mode(
        model_key, len(model.blocks) + 1, inference=base_inference
    )[0]
    prepared = model._prepare_tokens(
        x,
        key=key_pos,
        mask=mask,
        inference=base_inference,
    )

    def inject_prompt(
        tokens,
        rotary,
        index,
        height,
        width,
        layer_key,
        layer_inference,
    ):
        # ``_run_blocks`` passes the base's mode; prompt dropout follows the call.
        del height, width, layer_inference
        if layer_outputs is not None and index > 0:
            layer_outputs.append(tokens)
        rotary_needs_prompt = rotary is not None and (
            index == 0 or rotary.sequence_length != tokens.shape[0]
        )
        if config.depth == "shallow":
            prompt = prompts[0].astype(tokens.dtype)
            if index == 0:
                prompt = _prompt_for_layer(
                    prompts,
                    config,
                    0,
                    tokens,
                    layer_key,
                    inference=inference,
                )
                tokens = _insert_prompt(tokens, prompt, config)
            if rotary_needs_prompt:
                rotary = _insert_prompt_rotary(rotary, prompt, config)
            return tokens, rotary

        prompt = _prompt_for_layer(
            prompts,
            config,
            index,
            tokens,
            layer_key,
            inference=inference,
        )
        tokens = (
            _insert_prompt(tokens, prompt, config)
            if index == 0
            else _replace_prompt(tokens, prompt, config)
        )
        if rotary_needs_prompt:
            rotary = _insert_prompt_rotary(rotary, prompt, config)
        return tokens, rotary

    x = model._run_blocks(
        prepared,
        key=model_key,
        inference=base_inference,
        token_transform=inject_prompt,
        token_transform_key=prompt_key,
        **kwargs,
    )
    if layer_outputs is not None and _num_layers(model):
        layer_outputs.append(x)
    return x


def _simple_token_features(
    model,
    prompts: tuple[jax.Array, ...],
    config: PromptConfig,
    x: jax.Array,
    *,
    key: jax.Array | None,
    inference: bool | None,
    layer_outputs: list[jax.Array] | None = None,
    **kwargs,
) -> jax.Array:
    del kwargs
    base_inference = _base_inference(config, model, inference)
    if _has_patch_embedding_stage(model):
        # VPT inserts prompts after its embeddings module (KMnP/vpt
        # src/models/vit_prompt/vit.py:79-84 at 4410440), here AST's
        # ``embed_tokens``, which its own ``features`` runs too. A site key
        # leaves the splits below unchanged; site 0 of this key belongs to the
        # head in ``PromptedModel.__call__``, so the embedding takes site 1.
        x = model.embed_tokens(
            x,
            key=site_key(key, 1, inference=base_inference),
            inference=base_inference,
        )
    else:
        x = _embed_input_tokens(model, x)
        prefix = _simple_prefix_tokens(model)
        x = jnp.concatenate([*prefix, x], axis=0) if prefix else x
        if hasattr(model, "pos_embed"):
            x = x + model.pos_embed[: x.shape[0]]
    num_blocks = len(model.blocks)
    num_prompt_keys = max(_num_token_layers(model.blocks), 1)
    # Split in the call's mode so the prompt keys do not depend on the base's.
    subkeys = split_optional_key(key, num_prompt_keys + num_blocks, inference=inference)
    prompt_keys = subkeys[:num_prompt_keys]
    layers = _token_layers(
        model.blocks, subkeys[num_prompt_keys:], inference=base_inference
    )
    x = _run_prompted_blocks(
        layers,
        x,
        prompts,
        config,
        prompt_keys=prompt_keys,
        inference=inference,
        base_inference=base_inference,
        layer_outputs=layer_outputs,
    )
    if hasattr(model, "norm") and not _norms_in_forward_features(model):
        x = _map_tokens(model.norm, x)
    return x


def _num_token_layers(blocks) -> int:
    return sum(
        len(block.blocks or ()) if isinstance(block, BlockChunk) else 1
        for block in blocks
    )


def _token_layers(blocks, block_keys, *, inference: bool | None) -> list[tuple]:
    """Pair every transformer layer with its key, unrolling block chunks.

    Deep prompts are replaced before every layer (KMnP/vpt
    src/models/vit_prompt/vit.py:109-124 at 4410440), so a chunk contributes
    its blocks, keyed as ``BlockChunk.__call__`` keys them.
    """

    layers = []
    for block, block_key in zip(blocks, block_keys, strict=True):
        if not isinstance(block, BlockChunk):
            layers.append((block, block_key))
            continue
        _check_chunk_runs_layer_by_layer(block)
        chunk_blocks = block.blocks or ()
        _, *layer_keys = split_optional_key(
            block_key, len(chunk_blocks) + 2, inference=inference
        )
        layers.extend(zip(chunk_blocks, layer_keys, strict=False))
    return layers


def _check_chunk_runs_layer_by_layer(chunk: BlockChunk) -> None:
    if not isinstance(chunk.posemb, eqx.nn.Identity) or chunk.downsample is not None:
        raise ValueError(
            "PromptedModel runs or reads a BlockChunk's blocks one by one and "
            "cannot apply its positional embedding or downsampler."
        )


def _run_prompted_blocks(
    layers: list[tuple],
    x: jax.Array,
    prompts: tuple[jax.Array, ...],
    config: PromptConfig,
    *,
    prompt_keys,
    inference: bool | None,
    base_inference: bool | None,
    layer_outputs: list[jax.Array] | None = None,
) -> jax.Array:
    if not layers:
        prompt = _prompt_for_layer(
            prompts,
            config,
            0,
            x,
            prompt_keys[0],
            inference=inference,
        )
        return _insert_prompt(x, prompt, config)

    if config.depth == "shallow":
        prompt = _prompt_for_layer(
            prompts,
            config,
            0,
            x,
            prompt_keys[0],
            inference=inference,
        )
        x = _insert_prompt(x, prompt, config)

    for index, (block, block_key) in enumerate(layers):
        if _uses_deep_prompts(config):
            prompt = _prompt_for_layer(
                prompts,
                config,
                index,
                x,
                prompt_keys[index],
                inference=inference,
            )
            if index == 0:
                x = _insert_prompt(x, prompt, config)
            else:
                x = _replace_prompt(x, prompt, config)
        x = _common.call_with_mode(
            block,
            x,
            key=block_key,
            inference=base_inference,
        )
        if layer_outputs is not None:
            layer_outputs.append(x)
    return x


def _prompt_for_layer(
    prompts: tuple[jax.Array, ...],
    config: PromptConfig,
    index: int,
    x: jax.Array,
    prompt_key: jax.Array | None,
    *,
    inference: bool | None,
) -> jax.Array:
    # ``PromptedModel`` checks at construction that a deep, unshared model
    # holds one prompt per layer.
    prompt = prompts[0 if _uses_one_prompt(config) else index]
    prompt = prompt.astype(x.dtype)
    if config.prompt_dropout > 0.0 and not inference:
        prompt = _common.dropout(
            prompt, config.prompt_dropout, prompt_key, name="prompt"
        )
    return prompt


def _insert_prompt(x: jax.Array, prompt: jax.Array, config: PromptConfig) -> jax.Array:
    if _prepends_before_all(config):
        return jnp.concatenate([prompt, x], axis=0)
    return jnp.concatenate([x[:1], prompt, x[1:]], axis=0)


def _insert_prompt_rotary(
    rotary: RotaryFactors | None,
    prompt: jax.Array,
    config: PromptConfig,
) -> RotaryFactors | None:
    if rotary is None:
        return None

    prompt_rows = prompt.shape[0]
    insert_at = 0 if _prepends_before_all(config) else 1
    return insert_rotary_identity(
        rotary,
        index=insert_at,
        count=prompt_rows,
    )


def _replace_prompt(x: jax.Array, prompt: jax.Array, config: PromptConfig) -> jax.Array:
    n = prompt.shape[0]
    if x.shape[0] >= n and _prepends_before_all(config):
        return jnp.concatenate([prompt, x[n:]], axis=0)
    if x.shape[0] >= n + 1 and config.prepend_to == "after_cls":
        return jnp.concatenate([x[:1], prompt, x[1 + n :]], axis=0)
    return _insert_prompt(x, prompt, config)


def _is_meristax_vit_like(model) -> bool:
    return hasattr(model, "_prepare_tokens") and hasattr(model, "_run_blocks")


def _is_simple_token_model(model) -> bool:
    # Patch models qualify with a class token only: hierarchical backbones
    # (FasterViT, MLLA, SHViT) embed patches into feature maps, not a sequence.
    return hasattr(model, "blocks") and (
        hasattr(model, "token_embed")
        or (hasattr(model, "patch_embed") and hasattr(model, "cls_token"))
    )


def _norms_in_forward_features(model) -> bool:
    # Meristax ViT and AST ``features`` stop before the final norm that their
    # ``forward_features`` applies.
    embeds_before_blocks = _is_meristax_vit_like(model) or _has_patch_embedding_stage(
        model
    )
    return embeds_before_blocks and hasattr(model, "forward_features")


def _has_patch_embedding_stage(model) -> bool:
    # AST's documented ``embed_tokens(x, *, key, inference)``. The patch
    # embedding and class token keep a text model's ``embed_tokens`` (often a
    # token-embedding table) from being taken for this stage.
    return (
        callable(getattr(model, "embed_tokens", None))
        and hasattr(model, "patch_embed")
        and hasattr(model, "cls_token")
    )


def _check_supported_base(model) -> None:
    if _is_meristax_vit_like(model) or _is_simple_token_model(model):
        return
    raise ValueError(
        "PromptedModel supports Meristax ViT-like models and token models with "
        "blocks and either a token_embed or a patch_embed with a cls_token "
        f"(such as AST); got {type(model).__name__}."
    )


def _embed_input_tokens(model, x: jax.Array) -> jax.Array:
    if hasattr(model, "token_embed"):
        return jax.vmap(model.token_embed)(x)
    return _map_tokens(model.patch_embed, x)


def _simple_prefix_tokens(model) -> list[jax.Array]:
    tokens: list[jax.Array] = []
    for name in ("cls_token", "dist_token", "reg_tokens"):
        token = getattr(model, name, None)
        if token is not None:
            tokens.append(token)
    return tokens


def _map_tokens(fn, x: jax.Array) -> jax.Array:
    return fn(x) if x.ndim == 1 else jax.vmap(fn)(x)


def _prepends_before_all(config: PromptConfig) -> bool:
    return config.prepend_to in {"before_all", "input"}


def _uses_deep_prompts(config: PromptConfig) -> bool:
    return config.depth in {"deep", "all"}


def _uses_one_prompt(config: PromptConfig) -> bool:
    """Shallow prompts, and deep prompts shared by every layer, are one array."""

    return config.depth == "shallow" or getattr(config, "share_across_layers", False)


def _base_inference(
    config: PromptConfig, base: PyTree, inference: bool | None
) -> bool | None:
    """The mode the base runs in: inference for a frozen patch base, as in VPT.

    VPT's ``PromptedTransformer.train`` keeps its embeddings and encoder in
    eval mode and trains only the prompt projection and dropout (KMnP/vpt
    src/models/vit_prompt/vit.py:89-100 at 4410440). Text prompt tuning does
    not: P-Tuning v2 freezes BERT with ``requires_grad=False`` alone and trains
    it in train mode (THUDM/P-tuning-v2 model/sequence_classification.py:
    110-111,226-227 at b1520c9), and Lester et al.'s runs keep T5's 0.1
    dropout (google-research/prompt-tuning prompt_tuning/configs/runs/
    prompt_finetune.gin:35 at 72285ee, which includes t5x configs/runs/
    finetune.gin:49). A base holding other PEFT wrappers trains them, so
    ``"auto"`` lets their dropout follow the call.
    """

    base_mode = config.base_mode
    if base_mode == "auto":
        frozen_patch_base = hasattr(base, "patch_embed") and not (
            _holds_peft_wrappers(base)
        )
        base_mode = "inference" if frozen_patch_base else "caller"
    return True if base_mode == "inference" else inference


def _holds_peft_wrappers(base: PyTree) -> bool:
    # ``merge`` imports this module, so its wrapper registry is read lazily.
    from .merge import _UNMERGEABLE_PEFT_WRAPPERS, MERGEABLE_PEFT_WRAPPERS

    return bool(
        iter_wrappers(base, (*MERGEABLE_PEFT_WRAPPERS, *_UNMERGEABLE_PEFT_WRAPPERS))
    )


def _validate_prompt_config(config: PromptConfig) -> None:
    if isinstance(config, PTuningV2Config) and config.reparameterizer != "none":
        raise ValueError(
            "PTuningV2Config.reparameterizer='mlp' is declared but not implemented."
        )


__all__ = (
    "PTuningV2Config",
    "PromptConfig",
    "PromptedModel",
    "SoftPromptConfig",
    "VPTDeepConfig",
    "VPTShallowConfig",
    "apply_prompts",
)
