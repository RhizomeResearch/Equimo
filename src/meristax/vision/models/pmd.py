"""Plain mask decoder for frozen vision features."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import lax

from meristax.core._prng import site_key, split_for_mode
from meristax.core.layers._apply import _apply_linear
from meristax.core.layers.attention import Attention, AttentionBlock
from meristax.core.layers.rotary import RotaryFactors, insert_rotary_identity
from meristax.core.parameters import tagged
from meristax.utils import nearest_power_of_2_divisor
from meristax.vision.layers.posemb import VisionRoPE
from meristax.vision.models.eomt import (
    MaskEmbedding,
    MaskPrediction,
    ScaleBlock,
    _build_upscale,
    _predict_query_masks,
)
from meristax.vision.models.vit import _DINOV3_LOCAL_ROPE_CFG
from meristax.vision.segmentation import (
    _anneal_mask_probabilities,
    _query_attention_mask,
)

_MISSING = object()
NormOption = float | bool | str | tuple[str, ...]


@dataclass(frozen=True)
class PMTConfig:
    """PMD architecture and lateral normalization.

    ``small()`` is the default. ``base()`` and ``large()`` reproduce the
    respective encoder widths, attention heads, and taps of the author image
    configurations. All presets use six blocks and 100 semantic queries;
    ``PMTConfig.small(num_queries=200)`` selects the author COCO query count.

    The lateral normalization defaults to GroupNorm. For each feature level,
    its group count is ``nearest_power_of_2_divisor(dim, norm_max_group)``;
    the default maximum is 32. This normalizes one image independently and
    needs no mutable model state. Use ``norm_layer="batchnorm"`` for the
    original PMT architecture and its published decoder weights. That route
    requires explicit ``equinox.nn.State`` and a named ``pmt_batch`` vmap axis
    during training. Changing normalization creates a different architecture.
    """

    dim: int = 384
    num_heads: int = 6
    hidden_dim: int = 384
    taps: tuple[int, ...] = (2, 5, 8, 11)
    num_queries: int = 100
    num_blocks: int = 6
    norm_layer: str = "groupnorm"
    norm_max_group: int = 32
    norm_kwargs: tuple[tuple[str, NormOption], ...] | Mapping[str, NormOption] = ()
    masked_attention: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.norm_kwargs, Mapping):
            object.__setattr__(
                self, "norm_kwargs", tuple(sorted(self.norm_kwargs.items()))
            )
        if (
            self.dim <= 0
            or self.num_heads <= 0
            or self.dim % self.num_heads
            or self.dim // self.num_heads % 4
            or self.hidden_dim <= 0
            or self.num_queries <= 0
            or self.num_blocks <= 0
            or self.norm_max_group <= 0
        ):
            raise ValueError(
                "Invalid PMT width, heads, depth, queries, or norm groups."
            )
        if (
            not self.taps
            or tuple(sorted(set(self.taps))) != self.taps
            or self.taps[0] < 0
        ):
            raise ValueError(
                "PMT taps must be sorted, unique nonnegative block indices."
            )
        if self.norm_layer not in {
            "groupnorm",
            "batchnorm",
            "layernorm",
            "rmsnorm",
            "none",
        }:
            raise ValueError("Unsupported PMT lateral norm_layer.")
        allowed = {
            "groupnorm": {"eps", "channelwise_affine"},
            "batchnorm": {"eps", "momentum", "axis_name"},
            "layernorm": {"eps", "use_weight", "use_bias"},
            "rmsnorm": {"eps", "use_weight", "use_bias"},
            "none": set(),
        }[self.norm_layer]
        options = dict(self.norm_kwargs)
        if len(options) != len(self.norm_kwargs) or options.keys() - allowed:
            raise ValueError("Unsupported or repeated PMT normalization option.")

    @classmethod
    def small(cls, **overrides) -> PMTConfig:
        """Build the Small configuration; defaults to 100 semantic queries."""
        return replace(cls(), **overrides)

    @classmethod
    def base(cls, **overrides) -> PMTConfig:
        """Build the Base width, heads, and four 12-block taps."""
        return replace(cls(dim=768, num_heads=12, hidden_dim=768), **overrides)

    @classmethod
    def large(cls, **overrides) -> PMTConfig:
        """Build the Large width, heads, and four 24-block taps."""
        return replace(
            cls(dim=1024, num_heads=16, hidden_dim=1024, taps=(5, 11, 17, 23)),
            **overrides,
        )


class PMTFeatures(eqx.Module):
    """Cached encoder output before all trainable lateral normalization.

    Levels contain normalized encoder tokens in the encoder's order: the
    ``prefix_tokens``, the patches, then the ``suffix_tokens`` (ViT-5 registers).
    The encoder digest, input view, and static geometry identify the feature
    source; a cache must be discarded if any of them changes.
    """

    levels: tuple[jax.Array, ...]
    rotary: RotaryFactors | None
    grid_size: tuple[int, int] = eqx.field(static=True)
    patch_size: tuple[int, int] = eqx.field(static=True)
    prefix_tokens: tuple[str, ...] = eqx.field(static=True)
    taps: tuple[int, ...] = eqx.field(static=True)
    positional_configuration: tuple[tuple[str, str], ...] = eqx.field(static=True)
    backbone_id: str = eqx.field(static=True)
    backbone_digest: str = eqx.field(static=True)
    input_view: str = eqx.field(static=True)
    suffix_tokens: tuple[str, ...] = eqx.field(static=True, default=())


class PMTOutput(eqx.Module):
    """Final and intermediate class/mask logits in decoder execution order."""

    final: MaskPrediction
    auxiliary: tuple[MaskPrediction, ...]


class PMTMaskState(eqx.Module):
    """Explicit per-block mask-retention probabilities and optimizer step."""

    probabilities: jax.Array
    step: jax.Array

    def __init__(self, probabilities: jax.Array, step: int | jax.Array = 0):
        probabilities = jnp.asarray(probabilities, dtype=jnp.float32)
        if probabilities.ndim != 1:
            raise ValueError("PMT mask probabilities must be one-dimensional.")
        self.probabilities = probabilities
        self.step = jnp.asarray(step, dtype=jnp.int32)


def anneal_pmt_mask_state(
    step: int | jax.Array,
    start_steps: tuple[int, ...],
    end_steps: tuple[int, ...],
    *,
    power: float = 0.9,
) -> PMTMaskState:
    """Return author-style polynomial mask retention at an optimizer step."""
    return PMTMaskState(
        _anneal_mask_probabilities(step, start_steps, end_steps, power), step
    )


class ReferenceBatchNorm(eqx.nn.StatefulLayer):
    """Padding-aware counterpart of the author's lateral SyncBatchNorm.

    Call over one image inside ``jax.vmap(..., axis_name="pmt_batch")`` in
    training. Statistics cover batch and tokens, including prefix tokens.
    Inference uses the stored running mean and unbiased running variance.
    Supply multiple axis names to synchronize over a local batch and devices.
    False ``example_valid`` excludes an image from moments and counts. A global
    batch with no valid observations returns zeros and leaves state unchanged.
    """

    weight: jax.Array
    bias: jax.Array
    mean_index: eqx.nn.StateIndex
    variance_index: eqx.nn.StateIndex
    count_index: eqx.nn.StateIndex
    eps: float = eqx.field(static=True)
    momentum: float = eqx.field(static=True)
    axis_name: str | tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-5,
        momentum: float = 0.1,
        axis_name: str | tuple[str, ...] = "pmt_batch",
    ):
        if dim <= 0 or eps <= 0 or not 0 < momentum <= 1:
            raise ValueError("Invalid reference BatchNorm dimensions or options.")
        self.weight = jnp.ones((dim,), dtype=jnp.float32)
        self.bias = jnp.zeros((dim,), dtype=jnp.float32)
        self.mean_index = eqx.nn.StateIndex(jnp.zeros((dim,), dtype=jnp.float32))
        self.variance_index = eqx.nn.StateIndex(jnp.ones((dim,), dtype=jnp.float32))
        self.count_index = eqx.nn.StateIndex(jnp.asarray(0, dtype=jnp.int32))
        self.eps = eps
        self.momentum = momentum
        names = (axis_name,) if isinstance(axis_name, str) else axis_name
        if (
            not isinstance(names, tuple)
            or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(
                "BatchNorm axis_name requires nonempty distinct axis names."
            )
        self.axis_name = axis_name

    def __call__(
        self,
        x: jax.Array,
        state: eqx.nn.State,
        *,
        inference: bool,
        example_valid: bool | jax.Array = True,
    ) -> tuple[jax.Array, eqx.nn.State]:
        if x.ndim != 2 or x.shape[0] != self.weight.shape[0]:
            raise ValueError("Reference BatchNorm expects (channels, tokens).")
        valid = jnp.asarray(example_valid)
        if valid.shape != () or valid.dtype != jnp.bool_:
            raise ValueError("BatchNorm example_valid must be a boolean scalar.")
        value = jnp.where(valid, x, 0).astype(jnp.float32)
        if inference:
            mean = state.get(self.mean_index)
            variance = state.get(self.variance_index)
        else:
            local_sum = jnp.sum(value, axis=1)
            if example_valid is True:
                observations = x.shape[1] * lax.axis_size(self.axis_name)
                if observations < 2:
                    raise ValueError("BatchNorm requires at least two observations.")
                count = jnp.asarray(observations, dtype=jnp.float32)
                total = lax.psum(local_sum, self.axis_name)
            else:
                count, total = lax.psum(
                    (valid.astype(jnp.float32) * x.shape[1], local_sum), self.axis_name
                )
                count = eqx.error_if(
                    count,
                    count == 1,
                    "BatchNorm requires at least two valid observations.",
                )
            denominator = jnp.maximum(count, 1)
            mean = total / denominator
            centered = jnp.where(valid, value - mean[:, None], 0)
            variance = (
                lax.psum(jnp.sum(jnp.square(centered), axis=1), self.axis_name)
                / denominator
            )
            unbiased = variance * count / jnp.maximum(count - 1, 1)
            old_mean = state.get(self.mean_index)
            old_variance = state.get(self.variance_index)
            mean_update = (1 - self.momentum) * old_mean + self.momentum * mean
            variance_update = (
                1 - self.momentum
            ) * old_variance + self.momentum * unbiased
            state = state.set(
                self.mean_index, jnp.where(count > 0, mean_update, old_mean)
            )
            state = state.set(
                self.variance_index, jnp.where(count > 0, variance_update, old_variance)
            )
            state = state.set(
                self.count_index,
                state.get(self.count_index) + (count > 0).astype(jnp.int32),
            )
        normalized = (value - mean[:, None]) * lax.rsqrt(variance[:, None] + self.eps)
        return jnp.where(
            valid, normalized * self.weight[:, None] + self.bias[:, None], 0
        ).astype(x.dtype), state


class PMDAttention(Attention):
    """Fused QKV weights with trainable Q/V bias and no key-bias leaf."""

    query_bias: jax.Array
    value_bias: jax.Array

    def __init__(self, dim: int, num_heads: int, *, key: jax.Array, **kwargs):
        kwargs.pop("qkv_bias", None)
        key, query_key, value_key = jr.split(key, 3)
        super().__init__(dim, num_heads, key=key, qkv_bias=False, **kwargs)
        # The reference's separate q_proj and v_proj are default nn.Linear(dim,
        # dim) layers, whose biases draw uniform(+-1/sqrt(dim)) (tue-mps/pmt
        # image/models/layers.py:169-172 at 0e80372).
        bound = dim**-0.5
        self.query_bias = jr.uniform(query_key, (dim,), minval=-bound, maxval=bound)
        self.value_bias = jr.uniform(value_key, (dim,), minval=-bound, maxval=bound)

    def _project_qkv(
        self,
        x: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool | None = None,
    ) -> jax.Array:
        result = super()._project_qkv(x, key=key, inference=inference)
        bias = jnp.concatenate(
            (self.query_bias, jnp.zeros_like(self.query_bias), self.value_bias)
        )
        return result + bias.astype(result.dtype)


class Lateral(eqx.Module):
    """One trainable normalization, residual MLP, and output scale."""

    norm: eqx.Module
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    # A per-channel residual output scale, which is what a layer scale is.
    scale: jax.Array = tagged("block.layer_scale")
    norm_layer: str = eqx.field(static=True)

    def __init__(self, config: PMTConfig, *, key: jax.Array):
        dim = config.dim
        options: dict[str, Any] = dict(config.norm_kwargs)
        if config.norm_layer == "groupnorm":
            self.norm = eqx.nn.GroupNorm(
                nearest_power_of_2_divisor(dim, config.norm_max_group), dim, **options
            )
        elif config.norm_layer == "batchnorm":
            self.norm = ReferenceBatchNorm(dim, **options)
        elif config.norm_layer == "layernorm":
            self.norm = eqx.nn.LayerNorm(dim, **options)
        elif config.norm_layer == "rmsnorm":
            self.norm = eqx.nn.RMSNorm(dim, **options)
        else:
            self.norm = eqx.nn.Identity()
        first, second = jr.split(key)
        self.fc1 = eqx.nn.Linear(dim, dim // 2, key=first)
        self.fc2 = eqx.nn.Linear(dim // 2, dim, key=second)
        self.scale = jnp.ones((dim,))
        self.norm_layer = config.norm_layer

    def __call__(
        self,
        tokens: jax.Array,
        state: eqx.nn.State | None,
        *,
        inference: bool,
        example_valid: bool | jax.Array = True,
        key: jax.Array | None = None,
    ) -> tuple[jax.Array, eqx.nn.State | None]:
        if self.norm_layer == "batchnorm":
            assert state is not None
            normalized, state = self.norm(
                tokens.T, state, inference=inference, example_valid=example_valid
            )
            normalized = normalized.T
        elif self.norm_layer in ("groupnorm", "none"):
            normalized = self.norm(tokens.T).T
        else:
            normalized = jax.vmap(self.norm)(tokens)
        mode = {"key": key, "inference": inference}
        projected = _apply_linear(self.fc1, normalized, site=0, **mode)
        projected = jax.nn.gelu(projected, approximate=False)
        projected = _apply_linear(self.fc2, projected, site=1, **mode)
        return (normalized + projected) * self.scale.astype(tokens.dtype), state


class PlainMaskDecoder(eqx.Module):
    """Decode retained frozen ViT features into query class and mask logits.

    GroupNorm (the default) has no normalization state: omit ``state`` to
    receive an output, or supply it to receive ``(output, state)``. Reference
    BatchNorm requires ``eqx.nn.make_with_state`` and a named training vmap.

    The decoder rotates its patch rows with the encoder's ``features.rotary``
    by default. ``decoder_rope=True`` instead gives it its own DINOv3 patch
    RoPE (theta 100, coordinates rescaled by up to 2x in training), which PMT
    selects for encoders whose RoPE is not DINOv3's or that have none. The
    decoder is unbatched, so training draws one rescale factor per example
    (shared by all decoder blocks); the reference draws one per batch.
    """

    lateral: tuple[Lateral, ...]
    queries: jax.Array
    blocks: tuple[AttentionBlock, ...]
    decoder_norm: eqx.nn.LayerNorm
    class_head: eqx.nn.Linear
    mask_head: MaskEmbedding
    upscale: tuple[ScaleBlock, ...]
    rope: VisionRoPE | None
    masked_attention: bool
    config: PMTConfig = eqx.field(static=True)
    num_prefix_tokens: int = eqx.field(static=True)
    num_suffix_tokens: int = eqx.field(static=True)
    patch_size: tuple[int, int] = eqx.field(static=True)

    def __init__(
        self,
        config: PMTConfig,
        *,
        num_classes: int,
        num_prefix_tokens: int,
        num_suffix_tokens: int = 0,
        patch_size: tuple[int, int],
        decoder_rope: bool = False,
        key: jax.Array,
    ):
        if (
            num_classes <= 0
            or num_prefix_tokens < 0
            or num_suffix_tokens < 0
            or min(patch_size) < 8
        ):
            raise ValueError("Invalid PMD classes, prefixes, or patch geometry.")
        if patch_size[0] != patch_size[1] or patch_size[0] & (patch_size[0] - 1):
            raise ValueError("PMD requires a square power-of-two patch size.")
        keys = jr.split(key, 5 + len(config.taps) + config.num_blocks)
        self.config = config
        self.masked_attention = config.masked_attention
        self.num_prefix_tokens = num_prefix_tokens
        self.num_suffix_tokens = num_suffix_tokens
        self.patch_size = patch_size
        self.lateral = tuple(
            Lateral(config, key=keys[i]) for i in range(len(config.taps))
        )
        offset = len(config.taps)
        self.queries = jr.normal(keys[offset], (config.num_queries, config.dim))
        self.blocks = tuple(
            AttentionBlock(
                config.dim,
                config.num_heads,
                key=keys[offset + 1 + i],
                mlp_ratio=config.hidden_dim / config.dim,
                init_values=1.0,
                qkv_bias=False,
                attn_layer=PMDAttention,
                eps=1e-5,
                act_layer="exactgelu",
            )
            for i in range(config.num_blocks)
        )
        tail = offset + 1 + config.num_blocks
        self.decoder_norm = eqx.nn.LayerNorm(config.dim, eps=1e-5)
        self.class_head = eqx.nn.Linear(config.dim, num_classes + 1, key=keys[tail])
        self.mask_head = MaskEmbedding(config.dim, key=keys[tail + 1])
        self.upscale = _build_upscale(config.dim, patch_size[0], key=keys[tail + 2])
        # The reference builds this RoPE with transformers' DINOv3 defaults
        # (tue-mps/pmt image/models/pmt.py:49-55, layers.py:102-155 at 0e80372).
        self.rope = (
            VisionRoPE(
                dim=config.dim, num_heads=config.num_heads, **_DINOV3_LOCAL_ROPE_CFG
            )
            if decoder_rope
            else None
        )

    def is_stateful(self) -> bool:
        """Whether lateral BatchNorm requires mutable running statistics."""
        return self.config.norm_layer == "batchnorm"

    def _predict(
        self,
        tokens: jax.Array,
        grid: tuple[int, int],
        *,
        key: jax.Array | None,
        inference: bool,
    ) -> MaskPrediction:
        return _predict_query_masks(
            tokens,
            grid,
            key=key,
            inference=inference,
            norm=self.decoder_norm,
            class_head=self.class_head,
            mask_head=self.mask_head,
            upscale=self.upscale,
            num_queries=self.config.num_queries,
            num_prefix_tokens=self.num_prefix_tokens,
            num_suffix_tokens=self.num_suffix_tokens,
        )

    def __call__(
        self,
        features: PMTFeatures,
        state: eqx.nn.State | None | object = _MISSING,
        *,
        inference: bool = True,
        key: jax.Array | None = None,
        mask_state: PMTMaskState | None = None,
        example_valid: bool | jax.Array = True,
    ) -> PMTOutput | tuple[PMTOutput, eqx.nn.State | None]:
        """Run PMD; explicit state gives the same tuple interface for every norm."""
        supplied = state is not _MISSING
        if self.is_stateful() and not isinstance(state, eqx.nn.State):
            raise ValueError("BatchNorm PMD needs state from eqx.nn.make_with_state.")
        if supplied and state is not None and not isinstance(state, eqx.nn.State):
            raise TypeError("PMD state must be an eqx.nn.State or None.")
        if not inference and key is None:
            raise ValueError("PMD training requires an explicit PRNG key.")
        if self.masked_attention and key is None:
            raise ValueError("Masked PMD attention requires an explicit PRNG key.")
        active_mask_state: PMTMaskState = (
            PMTMaskState(jnp.ones((self.config.num_blocks,)))
            if mask_state is None
            else mask_state
        )
        if active_mask_state.probabilities.shape != (self.config.num_blocks,):
            raise ValueError("PMD mask-state length must equal decoder depth.")
        if (
            len(features.levels) != len(self.lateral)
            or features.taps != self.config.taps
            or features.patch_size != self.patch_size
            or len(features.prefix_tokens) != self.num_prefix_tokens
            or len(features.suffix_tokens) != self.num_suffix_tokens
        ):
            raise ValueError("PMD retained features disagree with decoder geometry.")
        grid = features.grid_size
        expected_shape = (
            self.num_prefix_tokens + grid[0] * grid[1] + self.num_suffix_tokens,
            self.config.dim,
        )
        if any(level.shape != expected_shape for level in features.levels) or (
            features.rotary is not None
            and features.rotary.sequence_length != expected_shape[0]
        ):
            raise ValueError("PMD feature shape disagrees with prefix/grid metadata.")
        running_state: eqx.nn.State | None = (
            state if isinstance(state, eqx.nn.State) else None
        )
        lateral = []
        for site, (layer, tokens) in enumerate(
            zip(self.lateral, features.levels, strict=True)
        ):
            result, running_state = layer(
                tokens,
                running_state,
                inference=inference,
                example_valid=example_valid,
                key=site_key(key, site, inference=inference),
            )
            lateral.append(result)
        tokens = jnp.sum(jnp.stack(lateral), axis=0)
        tokens = jnp.concatenate((self.queries.astype(tokens.dtype), tokens), axis=0)
        rotary = features.rotary
        if self.rope is not None:
            # Rescaled in training, as the reference's module is
            # (tue-mps/pmt image/models/layers.py:138-144 at 0e80372).
            rotary = self.rope.get_factors(
                H=grid[0],
                W=grid[1],
                key=site_key(key, len(self.lateral) + 1, inference=inference),
                inference=inference,
            )
        elif rotary is not None:
            # The reference decoder rotates only the patch rows (tue-mps/pmt
            # image/models/utils.py:107-121 at 0e80372), so class and register
            # rows stay unrotated even when the encoder rotates its registers
            # (ViT-5).
            patches = slice(
                self.num_prefix_tokens, self.num_prefix_tokens + grid[0] * grid[1]
            )
            rotary = jax.tree.map(lambda rows: rows[patches], rotary)
        if rotary is not None:
            rotary = insert_rotary_identity(
                rotary,
                index=0,
                count=self.config.num_queries + self.num_prefix_tokens,
            )
            rotary = insert_rotary_identity(
                rotary, index=rotary.sequence_length, count=self.num_suffix_tokens
            )
        keys = split_for_mode(
            key,
            self.config.num_blocks,
            inference=inference and not self.masked_attention,
        )
        auxiliary = []
        for index, block in enumerate(self.blocks):
            mask = None
            if self.masked_attention:
                prediction = self._predict(
                    tokens, grid, key=keys[index], inference=inference
                )
                auxiliary.append(prediction)
                mask = _query_attention_mask(
                    prediction.mask_logits,
                    grid,
                    active_mask_state.probabilities[index],
                    keys[index],
                    num_prefix_tokens=self.num_prefix_tokens,
                    num_suffix_tokens=self.num_suffix_tokens,
                )
            tokens = block(
                tokens,
                key=keys[index],
                inference=inference,
                rotary=rotary,
                attn_mask=mask,
            )
        final = self._predict(
            tokens,
            grid,
            key=site_key(key, len(self.lateral), inference=inference),
            inference=inference,
        )
        output = PMTOutput(final, tuple(auxiliary))
        return (output, running_state) if supplied else output


__all__ = [
    "PMTConfig",
    "PMTFeatures",
    "PMTMaskState",
    "PMTOutput",
    "PlainMaskDecoder",
    "ReferenceBatchNorm",
    "anneal_pmt_mask_state",
]
