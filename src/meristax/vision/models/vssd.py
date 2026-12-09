__all__ = ["Vssd"]

from collections.abc import Callable, Sequence

import equinox as eqx
from jaxtyping import PRNGKeyArray

from meristax.registry import register_model
from meristax.utils import to_list
from meristax.vision.models._features import TokenStemFeatures
from meristax.vision.models.mlla import build_mlla_stack


@register_model("vssd", modality="vision")
class Vssd(TokenStemFeatures, eqx.Module):
    """Vision Mamba with Non-Causal State Space Duality (VSSD)[1].

    A hybrid vision architecture that combines Mamba state space models with attention
    mechanisms in a hierarchical structure. Features progressive spatial reduction
    and channel expansion through multiple stages.

    The model processes images through:
    1. Patch embedding using a stem layer
    2. Multiple stages of Mamba/Attention blocks with downsampling
    3. Global pooling and classification head

    The official configurations (YuHengsss/VSSD at c10de2f,
    ``classification/configs/vssd/*_e300.yaml``) are, with the default mixer
    and attention stages:

    - micro: ``dim=48, depths=(2, 2, 8, 4), num_heads=(2, 4, 8, 16), d_state=48``
    - tiny: ``dim=64, depths=(2, 4, 8, 4), num_heads=(2, 4, 8, 16)``
    - small: ``dim=64, depths=(3, 4, 21, 5), num_heads=(2, 4, 8, 16)``
    - base: ``dim=96, depths=(3, 4, 21, 5), num_heads=(3, 6, 12, 24)``

    Attributes:
        num_features: Number of features in final stage
        patch_embed: Initial patch embedding stem
        pos_drop: Positional dropout layer
        blocks: List of processing blocks with downsampling
        head: Classification head with normalization

    References:
        [1]: Shi, et al., 2024. https://arxiv.org/abs/2407.18559
    """

    num_features: int = eqx.field(static=True)

    patch_embed: eqx.Module
    pos_drop: eqx.Module
    blocks: tuple[eqx.Module, ...]
    norm: eqx.Module
    head: eqx.Module

    def __init__(
        self,
        img_size: int,
        in_channels: int,
        *,
        key: PRNGKeyArray,
        dim: int = 64,
        expand: int = 2,
        d_state: int = 64,
        patch_size: int = 4,
        depths: Sequence[int] = (2, 4, 12, 4),
        num_heads: Sequence[int] = (2, 4, 8, 16),
        attentions_layers: tuple[str | type[eqx.Module], ...]
        | str
        | type[eqx.Module] = (
            "mamba2mixer",
            "mamba2mixer",
            "mamba2mixer",
            "attention",
        ),
        act_layer: str | Callable = "exactgelu",
        ffn_layer: str | type[eqx.Module] = "mlp",
        norm_layer: str | type[eqx.Module] = "layernorm",
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        drop_path_uniform: bool = False,
        mlp_ratio: float = 4.0,
        eps: float = 1e-5,
        num_classes: int | None = 1000,
    ):
        """Initialize VSSD model.

        Args:
            img_size: Input image size
            in_channels: Number of input channels
            key: PRNG key for initialization
            dim: Initial model dimension
            expand: Expansion of the Mamba2 mixers' inner width
            d_state: State size of the Mamba2 mixers
            patch_size: Size of image patches
            depths: Number of blocks in each stage
            num_heads: Number of attention heads in each stage
            attentions_layers: Types of attention/mixing layers per stage (names or
                classes). Every stage receives ``qkv_bias=False``, as VSSD's
                attention has no qkv bias.
            act_layer: Activation function (name or callable)
            ffn_layer: FFN block type (name or class)
            norm_layer: Normalization layer type (name or class)
            drop_rate: Dropout rate after the stem, in the MLPs and on the
                attention probabilities
            drop_path_rate: Stochastic depth rate
            drop_path_uniform: Whether to use uniform drop path rate
            mlp_ratio: MLP expansion ratio
            eps: Epsilon for normalization layers
            num_classes: Number of classification classes
        """
        n_chunks = len(depths)
        num_heads = to_list(num_heads, n_chunks)
        stage_kwargs = [
            {
                # VSSD gives each stage's mixer as many heads as its attention.
                "head_dim": int(dim * 2**i) * expand // num_heads[i],
                "expand": expand,
                "d_state": d_state,
                "qkv_bias": False,
                "attn_drop": drop_rate,
            }
            for i in range(n_chunks)
        ]
        (
            self.num_features,
            self.patch_embed,
            self.pos_drop,
            self.blocks,
            self.norm,
            self.head,
        ) = build_mlla_stack(
            img_size=img_size,
            in_channels=in_channels,
            key=key,
            dim=dim,
            patch_size=patch_size,
            depths=depths,
            num_heads=num_heads,
            attentions_layers=attentions_layers,
            act_layer=act_layer,
            ffn_layer=ffn_layer,
            norm_layer=norm_layer,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            drop_path_uniform=drop_path_uniform,
            mlp_ratio=mlp_ratio,
            eps=eps,
            num_classes=num_classes,
            use_dwc=False,
            stage_kwargs=stage_kwargs,
        )
