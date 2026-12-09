"""Plain mask transformer with a deterministic frozen vision encoder."""

from __future__ import annotations

import equinox as eqx
import jax

from meristax.registry import register_model
from meristax.vision._encoder_identity import encoder_array_digest
from meristax.vision.models.pmd import (
    _MISSING,
    PlainMaskDecoder,
    PMTConfig,
    PMTFeatures,
    PMTMaskState,
    PMTOutput,
)
from meristax.vision.models.vit import _DINOV3_LOCAL_ROPE_CFG, VisionTransformer


def _has_dinov3_rope(backbone: VisionTransformer) -> bool:
    """Whether the encoder's patch RoPE is the DINOv3 RoPE the reference reuses.

    The reference decoder reuses the encoder RoPE only for DINOv3 encoders and
    otherwise builds its own (tue-mps/pmt image/models/pmt.py:49-55, :158-166
    at 0e80372). Encoder features are always computed at inference, where a
    patch RoPE equals DINOv3's when it has the same periods and coordinate
    normalization; EUPE's bfloat16-rounded periods are its checkpoint values.
    """
    if backbone.local_pos_embed is None:
        return False
    rope = backbone.local_pos_embed.patch_rope
    return all(
        getattr(rope, name) == _DINOV3_LOCAL_ROPE_CFG[name]
        for name in ("strategy", "base", "normalize_coords")
    )


@register_model("pmt", modality="vision")
class PMT(eqx.Module):
    """Compose a frozen ViT with a trainable plain mask decoder.

    The default ``PMTConfig.small()`` uses 384-wide Small features, six
    decoder blocks, 100 queries, and lateral GroupNorm with at most 32
    power-of-two groups. GroupNorm is independent of batch size: a direct
    ``model(image, key=key)`` call returns ``PMTOutput`` without model state.
    ``PMTConfig.base()``, ``PMTConfig.large()``, and configuration overrides
    select other source architectures.

    The backbone must be headless and built with ``dynamic_img_size=True``,
    with a square power-of-two patch of at least 8; RoPE is optional. The
    decoder reuses the encoder's patch RoPE when it is DINOv3's (DINOv3,
    EUPE, LingBot-Vision). For any other encoder, with a different RoPE or
    only a learned position embedding, it rotates the patches with its own
    DINOv3 RoPE of theta 100, as the reference does. Shipped ``vit5_*`` and
    ``dinov2_*`` presets are not dynamic-size, and DINOv2's patch 14 is not a
    power of two: the reference resamples DINOv2 to patch 16 for PMT.

    ``norm_layer="batchnorm"`` reproduces the author's lateral architecture.
    Construct that model with ``eqx.nn.make_with_state(PMT)`` and pass its state
    on each call. Training uses a named batch axis (default ``pmt_batch``).
    Pass ``example_valid=False`` for padding; ``norm_kwargs['axis_name']`` may
    include device axes for synchronized statistics. Normalization runs after
    ``encode`` so cached frozen features can be reused while the decoder learns.
    """

    backbone: VisionTransformer
    head: PlainMaskDecoder
    backbone_id: str = eqx.field(static=True)
    backbone_digest: str
    input_view: str = eqx.field(static=True)
    class_ontology: tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self,
        backbone: VisionTransformer,
        num_classes: int,
        *,
        key: jax.Array,
        config: PMTConfig | None = None,
        backbone_id: str = "unbound",
        input_view: str = "native",
        class_ontology: tuple[str, ...] | None = None,
    ):
        if not isinstance(backbone, VisionTransformer):
            raise TypeError("PMT requires a VisionTransformer backbone.")
        config = PMTConfig.small() if config is None else config
        if num_classes <= 0 or config.dim != backbone.dim:
            raise ValueError(
                "PMT class count and encoder width must agree with config."
            )
        if config.taps[-1] != backbone.num_blocks - 1:
            raise ValueError("PMT final tap must select the last encoder block.")
        if not backbone.dynamic_img_size:
            raise ValueError("PMT requires a dynamic-size ViT backbone.")
        if not isinstance(backbone.head, eqx.nn.Identity):
            raise ValueError("PMT requires a feature-only backbone.")
        if any(chunk.downsample is not None for chunk in backbone.blocks):
            raise ValueError("PMT requires a plain transformer backbone.")
        attention = backbone.block_at(0).attn
        if attention.num_heads != config.num_heads:
            raise ValueError("PMT attention heads disagree with the backbone.")
        if not backbone_id or not input_view:
            raise ValueError("PMT backbone_id and input_view must be nonempty.")
        ontology = (
            tuple(str(index) for index in range(num_classes))
            if class_ontology is None
            else tuple(class_ontology)
        )
        if len(ontology) != num_classes or len(set(ontology)) != num_classes:
            raise ValueError("PMT class ontology must have unique ordered class names.")
        self.backbone = backbone
        self.head = PlainMaskDecoder(
            config,
            num_classes=num_classes,
            num_prefix_tokens=backbone.num_prefix_tokens,
            num_suffix_tokens=backbone.num_suffix_tokens,
            patch_size=backbone.patch_embed.patch_size,
            decoder_rope=not _has_dinov3_rope(backbone),
            key=key,
        )
        self.backbone_id = backbone_id
        self.backbone_digest = encoder_array_digest(backbone)
        self.input_view = input_view
        self.class_ontology = ontology

    @property
    def num_prefix_tokens(self) -> int:
        """Class and register tokens before the patches in ``features``.

        Fine-tuning pools read this so patch means skip every prefix token.
        """
        return self.backbone.num_prefix_tokens

    @property
    def num_suffix_tokens(self) -> int:
        """Register tokens after the patches in ``features``, as in ViT-5."""
        return self.backbone.num_suffix_tokens

    @property
    def has_cls_token(self) -> bool:
        """Whether the backbone puts a class token first in ``features``."""
        return self.backbone.cls_token is not None

    def is_stateful(self) -> bool:
        """Whether the selected lateral normalization has mutable state."""
        return self.head.is_stateful()

    def encode(self, image: jax.Array) -> PMTFeatures:
        """Return reusable, encoder-normalized features before lateral layers.

        The encoder always runs with stochastic operations disabled. Inputs
        must already use the selected backbone's channel-first preprocessing.
        """
        if image.ndim != 3:
            raise ValueError("PMT expects one (channels, height, width) image.")
        config = self.head.config
        metadata = self.backbone.feature_metadata(
            image,
            endpoint="intermediate_features",
            endpoint_options={"indices": config.taps, "apply_norm": True},
        )
        levels = self.backbone.intermediate_features(
            image, key=None, inference=True, indices=config.taps, apply_norm=True
        )
        _, height, width, rotary = self.backbone.prepare_tokens(
            image, key=None, inference=True
        )
        if metadata["grid_size"] != (height, width):
            raise ValueError("PMT patch-grid metadata disagrees with encoder output.")
        return PMTFeatures(
            levels=tuple(jax.lax.stop_gradient(level) for level in levels),
            rotary=rotary,
            grid_size=metadata["grid_size"],
            patch_size=metadata["patch_size"],
            prefix_tokens=metadata["prefix_tokens"],
            suffix_tokens=metadata["suffix_tokens"],
            taps=metadata["layer_indices"],
            positional_configuration=metadata["positional_configuration"],
            backbone_id=self.backbone_id,
            backbone_digest=self.backbone_digest,
            input_view=self.input_view,
        )

    def encoder_features(self, image: jax.Array) -> jax.Array:
        """Return the last normalized frozen-encoder tap in prefix/patch/suffix order."""
        return self.encode(image).levels[-1]

    def features(
        self,
        image: jax.Array,
        *,
        key: jax.Array | None = None,
        inference: bool = True,
    ) -> jax.Array:
        """Return frozen encoder tokens; use ``encoder_features`` explicitly."""
        del key, inference
        return self.encoder_features(image)

    def decode(
        self,
        features: PMTFeatures,
        state: eqx.nn.State | None | object = _MISSING,
        *,
        inference: bool = True,
        key: jax.Array | None = None,
        mask_state: PMTMaskState | None = None,
        example_valid: bool | jax.Array = True,
    ) -> PMTOutput | tuple[PMTOutput, eqx.nn.State | None]:
        """Decode retained features with the selected normalization state."""
        if (
            features.backbone_id != self.backbone_id
            or features.backbone_digest != self.backbone_digest
            or features.input_view != self.input_view
            or features.positional_configuration
            != self.backbone._feature_position_configuration()
        ):
            raise ValueError("PMT features disagree with encoder or input view.")
        return self.head(
            features,
            state,
            inference=inference,
            key=key,
            mask_state=mask_state,
            example_valid=example_valid,
        )

    def __call__(
        self,
        image: jax.Array,
        state: eqx.nn.State | None | object = _MISSING,
        *,
        inference: bool = True,
        key: jax.Array | None = None,
        mask_state: PMTMaskState | None = None,
        example_valid: bool | jax.Array = True,
    ) -> PMTOutput | tuple[PMTOutput, eqx.nn.State | None]:
        """Return mask/class predictions; state is optional with GroupNorm."""
        return self.decode(
            self.encode(image),
            state,
            inference=inference,
            key=key,
            mask_state=mask_state,
            example_valid=example_valid,
        )


def mask_free_pmt(model: PMT, mask_state: PMTMaskState) -> PMT:
    """Disable intermediate mask predictions after all masks anneal away."""
    if mask_state.probabilities.shape != (model.head.config.num_blocks,):
        raise ValueError("PMT mask-state length must equal decoder depth.")
    if not bool(jax.numpy.all(mask_state.probabilities == 0)):
        raise ValueError("Mask-free PMT requires terminal mask probabilities.")
    return eqx.tree_at(lambda candidate: candidate.head.masked_attention, model, False)


__all__ = ["PMT", "mask_free_pmt"]
