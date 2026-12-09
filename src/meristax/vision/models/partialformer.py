__all__ = ["PartialFormer"]

from collections.abc import Callable, Sequence
from typing import Literal, overload

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from einops import reduce
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core._prng import split_for_mode
from meristax.core.intermediates import intermediate_indices
from meristax.core.layers._apply import _apply_layers, _apply_linear
from meristax.core.layers.activation import get_act
from meristax.core.layers.ffn import get_ffn
from meristax.core.layers.norm import get_norm
from meristax.registry import register_model
from meristax.utils import make_drop_path_schedule, to_list
from meristax.vision.layers import get_layer
from meristax.vision.layers.attention import get_attn_block
from meristax.vision.layers.convolution import Stem
from meristax.vision.layers.posemb import PosCNN


class BlockChunk(eqx.Module):
    """A chunk of processing blocks with query attention and downsampling support.

    Processes input features through a sequence of attention blocks while
    maintaining and updating a query attention token. Includes positional
    embeddings, downsampling, and QA token projection capabilities.

    Attributes:
        reshape: Whether to reshape inputs for processing
        downsampler_contains_dropout: If downsampler has dropout
        posemb: Positional embedding layer
        blocks: List of processing blocks
        downsample: Downsampling layer
        qa_proj: Query attention projection layer
        qa_drop: Dropout for query attention
    """

    reshape: bool = eqx.field(static=True)
    downsampler_contains_dropout: bool = eqx.field(static=True)

    posemb: eqx.Module
    blocks: tuple[eqx.Module, ...]
    downsample: eqx.Module
    qa_proj: eqx.Module
    qa_drop: eqx.Module

    def __init__(
        self,
        depth: int,
        *,
        key: PRNGKeyArray,
        block: str | type[eqx.Module] = "partialformerblock",
        use_cpe: bool = False,
        qa_act_layer: str | Callable = "relu",
        qa_norm_layer: str | type[eqx.Module] = "layernorm",
        qa_drop: float = 0.0,
        downsampler: str | type[eqx.Module] = eqx.nn.Identity,
        downsampler_contains_dropout: bool = False,
        downsampler_kwargs: dict | None = None,
        **kwargs,
    ):
        downsampler_kwargs = {} if downsampler_kwargs is None else downsampler_kwargs
        key_ds, key_pos, key_qaproj, *block_subkeys = jr.split(key, depth + 3)
        block = get_layer(block)
        if isinstance(downsampler, str):
            downsampler = get_layer(downsampler)
        qa_act_layer = get_act(qa_act_layer)
        qa_norm_layer = get_norm(qa_norm_layer)
        if (not isinstance(downsampler, eqx.nn.Identity) or use_cpe) and kwargs.get(
            "dim"
        ) is None:
            raise ValueError(
                "Using a downsampler or a CPE requires passing a `dim` argument."
            )

        self.reshape = True
        self.downsampler_contains_dropout = downsampler_contains_dropout

        keys_to_spread = [
            k for k, v in kwargs.items() if isinstance(v, list) and len(v) == depth
        ]

        dim = kwargs["dim"]
        self.posemb = (
            PosCNN(
                dim,
                dim,
                key=key_pos,
            )
            if use_cpe
            else eqx.nn.Identity()
        )

        blocks = []
        for i in range(depth):
            config = kwargs | {k: kwargs[k][i] for k in keys_to_spread}
            blocks.append(
                block(**config, key=block_subkeys[i]),
            )
        self.blocks = tuple(blocks)

        self.downsample = downsampler(in_dim=dim, **downsampler_kwargs, key=key_ds)
        self.qa_proj = (
            eqx.nn.Sequential(
                [
                    eqx.nn.Linear(
                        dim,
                        dim * 2 if downsampler is not eqx.nn.Identity else dim,
                        key=key_qaproj,
                    ),
                    qa_norm_layer(dim * 2),
                    eqx.nn.Lambda(qa_act_layer),
                ]
            )
            if downsampler is not eqx.nn.Identity
            else eqx.nn.Identity()
        )
        self.qa_drop = eqx.nn.Dropout(qa_drop)

    def __call__(
        self,
        x: Float[Array, "seqlen dim"],
        qa: Float[Array, "1 dim"],
        *,
        key: PRNGKeyArray,
        inference: bool | None = None,
        **kwargs,
    ) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
        """Process input features and query attention token.

        Args:
            x: Input feature tensor
            qa: Query attention token
            inference: Whether to run stochastic layers in inference mode;
                True disables dropout and drop-path.
            key: PRNG key for random operations

        Returns:
            Tuple of (processed features, updated query attention token)
        """
        key_qadrop, *keys, key_downsample = split_for_mode(
            key, len(self.blocks) + 2, inference=inference
        )

        x = self.posemb(x)

        for blk, key_block in zip(self.blocks, keys):
            x, qa = blk(x, qa=qa, inference=inference, key=key_block, **kwargs)

        if self.downsampler_contains_dropout:
            x = self.downsample(x, inference=inference, key=key_downsample)
        else:
            x = self.downsample(x)
        qa = self.qa_drop(
            _apply_layers(self.qa_proj, qa, key=key, inference=inference),
            inference=inference,
            key=key_qadrop,
        )

        return x, qa


@register_model("partialformer", modality="vision")
class PartialFormer(eqx.Module):
    """PartialFormer implementation with a Partial Attention mechanism[1].

    A vision transformer that processes images through patches while using
    a query attention token to guide feature extraction. Combines hierarchical
    feature processing with query-based attention mechanisms.

    Attributes:
        num_features: Number of features in final layer
        qa_token: Query attention token
        patch_embed: Patch embedding layer
        pos_drop: Positional dropout
        blocks: Processing blocks
        norm: Normalization layer
        head: Classification head

    Notes:
        WARNING, the original paper[1] does not provide an official
        implementation. This implementation if an interpretation of the paper.
        Although I made my best to follow what I read, it may not be a 1:1
        replica.

        Blocks rank tokens by the channel mean of their layer-normed input, as
        in the paper; with the norms at their identity init this score is zero
        up to rounding, so the outputs of a freshly built model depend on the
        execution mode (eager, ``jit``, ``vmap``, dtype) until trained.

    References:
        [1]: Vo, et al., 2024. https://eccv.ecva.net/virtual/2024/poster/1877
    """

    num_features: int = eqx.field(static=True)

    qa_token: jnp.ndarray
    patch_embed: Stem
    pos_drop: eqx.nn.Dropout
    blocks: tuple[eqx.Module, ...]
    norm: eqx.Module
    head: eqx.Module

    def __init__(
        self,
        img_size: int,
        in_channels: int,
        dim: int,
        num_heads: int | list[int],
        depths: list[int],
        foreground_ratios: tuple[float, float] | float,
        *,
        key: PRNGKeyArray,
        patch_size: int = 7,
        pos_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        drop_path_uniform: bool = False,
        block: str | type[eqx.Module] = "partialformerblock",
        head_expand_ratio: float = 4.0,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        proj_ratio: float = 4.0,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        act_layer: str | Callable = "exactgelu",
        ffn_layer: str | type[eqx.Module] = "mlp",
        ffn_bias: bool = True,
        norm_layer: str | type[eqx.Module] = "layernorm",
        init_values: float | None = None,
        num_classes: int | None = 1000,
        **kwargs,
    ):
        block = get_attn_block(block)
        act_layer = get_act(act_layer)
        ffn_layer = get_ffn(ffn_layer)
        norm_layer = get_norm(norm_layer)

        depth = sum(depths)
        key_qa, key_stem, key_head, *block_subkeys = jr.split(key, 3 + len(depths))

        self.qa_token = jr.uniform(key_qa, (1, dim))

        self.patch_embed = Stem(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=dim,
            key=key_stem,
        )

        self.pos_drop = eqx.nn.Dropout(pos_drop_rate)

        dpr = make_drop_path_schedule(
            drop_path_rate, [depth], uniform=drop_path_uniform
        )

        if isinstance(foreground_ratios, float):
            f_ratios = [foreground_ratios] * depth
        elif isinstance(foreground_ratios, tuple):
            f_ratios = np.linspace(*foreground_ratios, depth).tolist()
        else:
            raise ValueError("Unknown type for forefround_ratios, got:")

        n_chunks = len(depths)
        num_heads = to_list(num_heads, n_chunks)
        self.num_features = int(dim * 2 ** (n_chunks - 1))
        self.blocks = tuple(
            BlockChunk(
                block=block,
                dim=int(dim * 2**i),
                depth=depth,
                use_cpe=False,
                downsampler="patchmerging" if (i < n_chunks - 1) else eqx.nn.Identity,
                downsampler_contains_dropout=False,
                foreground_ratio=f_ratios[i],
                patch_size=patch_size,
                num_heads=num_heads[i],
                head_expand_ratio=head_expand_ratio,
                mlp_ratio=mlp_ratio,
                drop_path=dpr[sum(depths[:i]) : sum(depths[: i + 1])],
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                qk_norm=qk_norm,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                proj_ratio=proj_ratio,
                act_layer=act_layer,
                ffn_layer=ffn_layer,
                ffn_bias=ffn_bias,
                norm_layer=norm_layer,
                init_values=init_values,
                key=block_subkeys[i],
            )
            for i, depth in enumerate(depths)
        )

        self.norm = norm_layer(self.num_features)
        self.head = (
            eqx.nn.Linear(self.num_features, num_classes, key=key_head)
            if num_classes is not None and num_classes > 0
            else eqx.nn.Identity()
        )

    @overload
    def features(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = ...,
        inference: bool | None = ...,
        return_qa: Literal[False] = ...,
    ) -> Float[Array, "seqlen dim"]: ...

    @overload
    def features(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = ...,
        inference: bool | None = ...,
        *,
        return_qa: Literal[True],
    ) -> tuple[Float[Array, "seqlen dim"], Float[Array, "..."]]: ...

    def features(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        return_qa: bool = False,
    ) -> (
        Float[Array, "seqlen dim"]
        | tuple[Float[Array, "seqlen dim"], Float[Array, "..."]]
    ):
        """Extract features from input image using partial attention.

        Args:
            x: Input image tensor
            inference: Whether to run stochastic layers in inference mode;
                True disables dropout and drop-path.
            key: PRNG key for random operations

        Returns:
            Processed features, or a tuple of (processed features, final query
            attention token) when ``return_qa`` is True.
        """
        key_posdrop, *block_subkeys = split_for_mode(
            key, len(self.blocks) + 1, inference=inference
        )
        x = self.patch_embed(x)
        x = self.pos_drop(x, inference=inference, key=key_posdrop)

        qa = self.qa_token
        for blk, key_block in zip(self.blocks, block_subkeys):
            x, qa = blk(
                x,
                qa=qa,
                inference=inference,
                key=key_block,
            )

        if return_qa:
            return x, qa
        return x

    def intermediate_features(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        indices: Sequence[int] | None = None,
        n_last_blocks: int | None = None,
    ) -> tuple[Float[Array, "seqlen dim"], ...]:
        """Return selected native patch/stage outputs."""

        total = len(self.blocks) + 1
        wanted = intermediate_indices(
            total, indices=indices, n_last_blocks=n_last_blocks
        )
        key_posdrop, *block_subkeys = split_for_mode(
            key, len(self.blocks) + 1, inference=inference
        )
        outputs = []

        x = self.patch_embed(x)
        x = self.pos_drop(x, inference=inference, key=key_posdrop)
        if 0 in wanted:
            outputs.append(x)

        qa = self.qa_token
        for i, blk in enumerate(self.blocks, start=1):
            x, qa = blk(
                x,
                qa=qa,
                inference=inference,
                key=block_subkeys[i - 1],
            )
            if i in wanted:
                outputs.append(x)

        return tuple(outputs)

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "num_classes"]:  # noqa: F821
        """Process input image through the full network.

        Args:
            x: Input image tensor
            inference: Whether to run stochastic layers in inference mode;
                True disables dropout and drop-path.
            key: PRNG key for random operations

        Returns:
            Classification logits for each class
        """
        x = self.features(x, inference=inference, key=key)
        x = jax.vmap(self.norm)(x)
        x = reduce(x, "n c -> c", "mean")

        x = _apply_linear(self.head, x, key=key, inference=inference)

        return x
