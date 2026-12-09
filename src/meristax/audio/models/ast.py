__all__ = [
    "AudioSpectrogramTransformer",
    "ast_base_patch16_224",
    "ast_base_patch16_384",
    "ast_base_patch16_audioset_10_10_0_4593",
    "ast_base_patch16_speechcommands_v2_10_10_0_9812",
    "ast_small_patch16_224",
    "ast_tiny_patch16_224",
]

from collections.abc import Callable, Sequence
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.audio.layers.patch import SpectrogramPatchEmbedding
from meristax.core._prng import split_for_mode
from meristax.core.factory import build_model_variant
from meristax.core.intermediates import intermediate_indices
from meristax.core.layers._apply import _apply_linear
from meristax.core.layers.activation import get_act
from meristax.core.layers.attention import get_attn, get_attn_block
from meristax.core.layers.ffn import get_ffn
from meristax.core.layers.generic import (
    BlockChunk,
    count_chunk_blocks,
    make_transformer_block_chunk,
)
from meristax.core.layers.norm import get_norm
from meristax.core.layers.weight_init import WeightInit
from meristax.registry import register_model
from meristax.utils import make_drop_path_schedule, pool_sd, to_list


@register_model("ast", modality="audio")
class AudioSpectrogramTransformer(eqx.Module):
    """Audio Spectrogram Transformer (AST).

    Native Equinox implementation of the AST architecture for single
    spectrograms shaped ``(time, frequency)``. Batch inputs can be handled with
    ``jax.vmap``.

    ``weight_init`` redraws the linear layers of the blocks (see
    :mod:`meristax.core.layers.weight_init`). Its default ``"timm"`` is timm
    0.4.5's ``VisionTransformer._init_weights`` (``vision_transformer.py``
    lines 335-341), which builds AST's DeiT blocks. AST replaces the patch
    convolution and the head with new PyTorch layers (YuanGongND/ast at
    31088be, ``src/models/ast_models.py`` lines 84 and 73), so both keep the
    PyTorch default draw that Equinox shares.
    """

    patch_embed: SpectrogramPatchEmbedding
    pos_embed: jax.Array
    cls_token: jax.Array
    dist_token: jax.Array
    blocks: tuple[BlockChunk, ...]
    pos_drop: eqx.nn.Dropout
    norm: eqx.Module
    head_norm: eqx.Module
    head: eqx.Module

    dim: int = eqx.field(static=True)
    input_fdim: int = eqx.field(static=True)
    input_tdim: int = eqx.field(static=True)
    patch_size: tuple[int, int] = eqx.field(static=True)
    fstride: int = eqx.field(static=True)
    tstride: int = eqx.field(static=True)
    grid_size: tuple[int, int] = eqx.field(static=True)
    num_patches: int = eqx.field(static=True)
    num_prefix_tokens: int = eqx.field(static=True)
    global_pool: str = eqx.field(static=True)

    def __init__(
        self,
        input_fdim: int,
        input_tdim: int,
        dim: int,
        patch_size: int | tuple[int, int],
        fstride: int,
        tstride: int,
        num_heads: int | list[int],
        depths: list[int],
        *,
        key: PRNGKeyArray,
        pos_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        drop_path_uniform: bool = False,
        block: str | type[eqx.Module] = "attentionblock",
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        act_layer: str | Callable = "gelu",
        attn_layer: str | type[eqx.Module] = "attention",
        ffn_layer: str | type[eqx.Module] = "mlp",
        ffn_bias: bool = True,
        ffn_kwargs: dict | None = None,
        norm_layer: str | type[eqx.Module] = "layernorm",
        head_norm_layer: str | type[eqx.Module] | None = None,
        head_norm_eps: float | None = None,
        init_values: float | None = None,
        global_pool: Literal[
            "token", "cls_patch_mean", "avg", "avgmax", "max"
        ] = "token",
        num_classes: int | None = 527,
        eps: float = 1e-5,
        weight_init: WeightInit = "timm",
        **kwargs,
    ):
        ffn_kwargs = {} if ffn_kwargs is None else ffn_kwargs
        depth = sum(depths)
        key_patch, key_pos, key_cls, key_dist, key_head, *block_subkeys = jr.split(
            key, 5 + len(depths)
        )

        self.dim = dim
        self.input_fdim = input_fdim
        self.input_tdim = input_tdim
        self.fstride = fstride
        self.tstride = tstride
        self.num_prefix_tokens = 2
        self.global_pool = global_pool

        block = get_attn_block(block)
        attn_layer = get_attn(attn_layer)
        ffn_layer = get_ffn(ffn_layer)
        norm_layer = get_norm(norm_layer)
        act_layer = get_act(act_layer)

        self.patch_embed = SpectrogramPatchEmbedding(
            embed_dim=dim,
            patch_size=patch_size,
            input_fdim=input_fdim,
            input_tdim=input_tdim,
            fstride=fstride,
            tstride=tstride,
            key=key_patch,
        )
        self.patch_size = self.patch_embed.patch_size
        self.grid_size = self.patch_embed.grid_size
        self.num_patches = self.patch_embed.num_patches

        # AST builds on timm 0.4.5's distilled DeiT, which draws the class and
        # distillation tokens from trunc_normal_(std=.02) (vision_transformer.py
        # lines 334 and 394), and draws its own position table the same way
        # (YuanGongND/ast src/models/ast_models.py line 113). The absolute
        # bounds a=-2, b=2 lie beyond any float32 normal draw at this std.
        self.cls_token = 0.02 * jr.normal(key_cls, (1, dim))
        self.dist_token = 0.02 * jr.normal(key_dist, (1, dim))
        self.pos_embed = 0.02 * jr.normal(key_pos, (self.num_patches + 2, dim))
        self.pos_drop = eqx.nn.Dropout(pos_drop_rate)

        dpr = make_drop_path_schedule(
            drop_path_rate, [depth], uniform=drop_path_uniform
        )

        n_chunks = len(depths)
        num_heads = to_list(num_heads, n_chunks)
        attn_layer = to_list(attn_layer, n_chunks)
        self.blocks = tuple(
            chunk
            for i in range(n_chunks)
            if (
                chunk := make_transformer_block_chunk(
                    depth=depths[i],
                    dim=dim,
                    num_heads=num_heads[i],
                    block=block,
                    attn_layer=attn_layer[i],
                    ffn_layer=ffn_layer,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    qk_norm=qk_norm,
                    attn_drop=attn_drop,
                    proj_drop=proj_drop,
                    act_layer=act_layer,
                    ffn_bias=ffn_bias,
                    ffn_kwargs=ffn_kwargs,
                    norm_layer=norm_layer,
                    eps=eps,
                    drop_path=dpr[sum(depths[:i]) : sum(depths[: i + 1])],
                    init_values=init_values,
                    weight_init=weight_init,
                    key=block_subkeys[i],
                )
            )
            is not None
        )

        self.norm = norm_layer(dim, eps=eps)
        head_in_features = 2 * dim if global_pool == "cls_patch_mean" else dim
        self.head_norm = (
            get_norm(head_norm_layer)(
                head_in_features, eps=eps if head_norm_eps is None else head_norm_eps
            )
            if head_norm_layer is not None
            else eqx.nn.Identity()
        )
        self.head = (
            eqx.nn.Linear(head_in_features, num_classes, key=key_head)
            if num_classes is not None and num_classes > 0
            else eqx.nn.Identity()
        )

    def features(
        self,
        x: Float[Array, "time frequency"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ) -> Float[Array, "seqlen dim"]:
        key_pos, *block_subkeys = split_for_mode(
            key, len(self.blocks) + 1, inference=inference
        )
        x = self.embed_tokens(x, key=key_pos, inference=inference)

        for blk, key_block in zip(self.blocks, block_subkeys):
            x = blk(x, inference=inference, key=key_block, **kwargs)

        return x

    def intermediate_features(
        self,
        x: Float[Array, "time frequency"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        indices: Sequence[int] | None = None,
        n_last_blocks: int | None = None,
        apply_norm: bool = False,
        **kwargs,
    ) -> tuple[Float[Array, "seqlen dim"], ...]:
        """Return selected token outputs, optionally after the final norm.

        With ``apply_norm`` every output goes through the final ``norm``, as
        ``VisionTransformer.intermediate_features(apply_norm=True)`` does.
        """

        total = count_chunk_blocks(self.blocks)
        wanted = intermediate_indices(
            total, indices=indices, n_last_blocks=n_last_blocks
        )
        key_pos, *block_subkeys = split_for_mode(
            key, len(self.blocks) + 1, inference=inference
        )
        x = self.embed_tokens(x, key=key_pos, inference=inference)

        outputs = []
        offset = 0
        for blk, key_block in zip(self.blocks, block_subkeys):
            blocks = blk.blocks
            n_blocks = 0 if blocks is None else len(blocks)
            local_indices = tuple(
                i - offset for i in sorted(wanted) if offset <= i < offset + n_blocks
            )
            if local_indices:
                x, chunk_outputs = blk.intermediate_features(
                    x,
                    inference=inference,
                    key=key_block,
                    indices=local_indices,
                    **kwargs,
                )
                outputs.extend(
                    jax.vmap(self.norm)(output) if apply_norm else output
                    for output in chunk_outputs
                )
            else:
                x = blk(x, inference=inference, key=key_block, **kwargs)
            offset += n_blocks

        return tuple(outputs)

    def embed_tokens(
        self,
        x: Float[Array, "time frequency"],
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "seqlen dim"]:
        """Embed a spectrogram into the token sequence the blocks consume.

        The sequence is class, distillation, then patch tokens, plus the
        position table and its dropout. ``features`` and
        ``intermediate_features`` run their blocks on this output, and prompt
        tuning inserts its prompts into it, so both see the same embedding.
        """

        x = self.patch_embed(x)
        prefix = [
            self.cls_token.astype(x.dtype),
            self.dist_token.astype(x.dtype),
        ]
        x = jnp.concatenate(prefix + [x], axis=0)
        x = x + self.pos_embed.astype(x.dtype)
        return self.pos_drop(x, inference=inference, key=key)

    def forward_features(
        self,
        x: Float[Array, "time frequency"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ) -> dict:
        x = self.features(x, inference=inference, key=key, **kwargs)
        x_norm = jax.vmap(self.norm)(x)

        return {
            "x_norm_cls_token": x_norm[0],
            "x_norm_dist_token": x_norm[1],
            "x_norm_patchtokens": x_norm[self.num_prefix_tokens :],
            "x_prenorm": x,
        }

    def __call__(
        self,
        x: Float[Array, "time frequency"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        **kwargs,
    ) -> Float[Array, "num_classes"]:  # noqa: F821
        x = self.features(x, inference=inference, key=key, **kwargs)
        x = jax.vmap(self.norm)(x)

        if self.global_pool == "token":
            x = 0.5 * (x[0] + x[1])
        else:
            x = pool_sd(
                x,
                num_prefix_tokens=self.num_prefix_tokens,
                pool_type=self.global_pool,
                reduce_include_prefix=False,
            )

        x = self.head_norm(x)
        return _apply_linear(self.head, x, key=key, inference=inference)


_AST_BASE_CFG: dict = {
    "input_fdim": 128,
    "input_tdim": 1024,
    "patch_size": 16,
    "fstride": 10,
    "tstride": 10,
    "num_classes": 527,
}

# Reference AST (YuanGongND/ast) without ImageNet or AudioSet weights: a timm
# DeiT backbone (exact GELU, LayerNorm eps 1e-6) plus an ``mlp_head`` whose
# LayerNorm keeps PyTorch's default eps 1e-5.
_AST_REFERENCE_CFG: dict = _AST_BASE_CFG | {
    "act_layer": "exactgelu",
    "eps": 1e-6,
    "head_norm_layer": "layernorm",
    "head_norm_eps": 1e-5,
}

_AST_REGISTRY: dict[str, tuple[dict, dict]] = {
    "ast_tiny_patch16_224": (
        _AST_REFERENCE_CFG,
        {"dim": 192, "num_heads": [3], "depths": [12]},
    ),
    "ast_small_patch16_224": (
        _AST_REFERENCE_CFG,
        {"dim": 384, "num_heads": [6], "depths": [12]},
    ),
    "ast_base_patch16_224": (
        _AST_REFERENCE_CFG,
        {"dim": 768, "num_heads": [12], "depths": [12]},
    ),
    "ast_base_patch16_384": (
        _AST_REFERENCE_CFG,
        {"dim": 768, "num_heads": [12], "depths": [12]},
    ),
    "ast_base_patch16_audioset_10_10_0_4593": (
        _AST_BASE_CFG,
        {
            "dim": 768,
            "num_heads": [12],
            "depths": [12],
            "act_layer": "exactgelu",
            "head_norm_layer": "layernorm",
            "eps": 1e-12,
        },
    ),
    "ast_base_patch16_speechcommands_v2_10_10_0_9812": (
        _AST_BASE_CFG,
        {
            "input_tdim": 128,
            "dim": 768,
            "num_heads": [12],
            "depths": [12],
            "num_classes": 35,
            "act_layer": "exactgelu",
            "head_norm_layer": "layernorm",
            "eps": 1e-12,
        },
    ),
}

_AST_PRETRAINED_VARIANTS = {
    "ast_base_patch16_audioset_10_10_0_4593",
    "ast_base_patch16_speechcommands_v2_10_10_0_9812",
}


def _catalog_model_variants():
    """Derive the representative catalog entry from the AST authority."""
    from meristax.catalog import (
        ModelInput,
        ModelProvenance,
        ModelVariant,
        PretrainedWeights,
    )

    variant = "ast_base_patch16_audioset_10_10_0_4593"
    base_cfg, variant_cfg = _AST_REGISTRY[variant]
    cfg = base_cfg | variant_cfg
    return (
        ModelVariant(
            key=f"audio/{variant}",
            modality="audio",
            family="ast",
            variant=variant,
            model_registry_key="ast",
            constructor=f"{__name__}.{variant}",
            inputs=(
                ModelInput(
                    name="x",
                    shape=(cfg["input_tdim"], cfg["input_fdim"]),
                    axes=("time", "frequency"),
                    dtype="float32",
                    description=(
                        "One log-mel spectrogram, precomputed by the caller or "
                        "by meristax.audio.preprocess_ast_waveform."
                    ),
                ),
            ),
            pretrained=PretrainedWeights(
                available=variant in _AST_PRETRAINED_VARIANTS,
                identifier=variant if variant in _AST_PRETRAINED_VARIANTS else None,
            ),
            provenance=ModelProvenance(
                conversion="models/ast.py",
                reference=(
                    "tests/data/reference_provenance.json#"
                    "ast_base_patch16_audioset_10_10_0_4593_reference.npz"
                ),
            ),
            notes=("The model consumes spectrograms; waveform IO is a CPU adapter.",),
            field_status=(
                ("inputs", "complete"),
                ("pretrained", "complete"),
                ("provenance", "complete"),
                ("notes", "complete"),
            ),
        ),
    )


def _build_ast(
    variant: str,
    pretrained: bool = False,
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    **overrides,
) -> AudioSpectrogramTransformer:
    return build_model_variant(
        AudioSpectrogramTransformer,
        _AST_REGISTRY,
        variant,
        pretrained=pretrained,
        inference_mode=inference_mode,
        key=key,
        pretrained_variants=frozenset(_AST_PRETRAINED_VARIANTS),
        pretrained_label="AST",
        **overrides,
    )


def ast_tiny_patch16_224(**kwargs) -> AudioSpectrogramTransformer:
    """AST-Ti/16 - 192-dim, 3 heads, 12 blocks, patch 16."""
    return _build_ast("ast_tiny_patch16_224", **kwargs)


def ast_small_patch16_224(**kwargs) -> AudioSpectrogramTransformer:
    """AST-S/16 - 384-dim, 6 heads, 12 blocks, patch 16."""
    return _build_ast("ast_small_patch16_224", **kwargs)


def ast_base_patch16_224(**kwargs) -> AudioSpectrogramTransformer:
    """AST-B/16 - 768-dim, 12 heads, 12 blocks, patch 16."""
    return _build_ast("ast_base_patch16_224", **kwargs)


def ast_base_patch16_384(**kwargs) -> AudioSpectrogramTransformer:
    """AST-B/16 - base architecture matching the reference ``base384`` size."""
    return _build_ast("ast_base_patch16_384", **kwargs)


def ast_base_patch16_audioset_10_10_0_4593(
    **kwargs,
) -> AudioSpectrogramTransformer:
    """AST-B/16 fine-tuned on AudioSet with 10x10 strides (0.4593 mAP)."""
    return _build_ast("ast_base_patch16_audioset_10_10_0_4593", **kwargs)


def ast_base_patch16_speechcommands_v2_10_10_0_9812(
    **kwargs,
) -> AudioSpectrogramTransformer:
    """AST-B/16 fine-tuned on SpeechCommands V2 with 10x10 strides (98.12%)."""
    return _build_ast("ast_base_patch16_speechcommands_v2_10_10_0_9812", **kwargs)
