from collections.abc import Callable, Sequence
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from einops import rearrange, reduce
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core._prng import site_key, split_for_mode
from meristax.core.layers._apply import _apply_linear, _apply_module_last_dim
from meristax.core.layers._registry import make_get, make_register
from meristax.core.layers.activation import get_act
from meristax.core.layers.attention import Attention, AttentionBlock
from meristax.core.layers.dropout import DropPathAdd, split_drop_path
from meristax.core.layers.ffn import get_ffn
from meristax.core.layers.mamba import Mamba2Mixer
from meristax.core.layers.norm import LayerScale, get_norm, maybe_layer_scale
from meristax.core.ops._norm import l2_norm
from meristax.utils import nearest_power_of_2_divisor
from meristax.vision.layers.convolution import (
    DoubleConvBlock,
    MBConv,
    SingleConvBlock,
)
from meristax.vision.layers.posemb import (
    PosCNN2D,
    PosEmbMLPSwinv1D,
    PosEmbMLPSwinv2D,
    RoPE,
)

_ATTN_REGISTRY: dict[str, type[eqx.Module]] = {}
_ATTN_BLOCK_REGISTRY: dict[str, type[eqx.Module]] = {}


register_attn = make_register(_ATTN_REGISTRY)


get_attn = make_get(_ATTN_REGISTRY)


register_attn_block = make_register(_ATTN_BLOCK_REGISTRY)


get_attn_block = make_get(_ATTN_BLOCK_REGISTRY)


register_attn()(Attention)
register_attn_block()(AttentionBlock)


@register_attn()
class MaskedKeyAttention(Attention):
    """Self-attention with no additive key bias in a fused QKV projection.

    When a fine-tuning wrapper replaces ``qkv``, the key bias is dropped from
    the linear it wraps, and the wrapper applies its update as usual. A
    constant the wrapper adds on top, such as a scale/shift's shift, is
    removed from the keys too: the keys hold the wrapper's response to a zero
    input subtracted out, so merging the wrapper, which folds that constant
    into the bias, leaves the outputs unchanged.
    """

    def _project_qkv(
        self,
        x: jax.Array,
        *,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> jax.Array:
        qkv = _without_key_bias(self.qkv, self.dim)
        y = _apply_module_last_dim(qkv, x, key=key, inference=inference)
        if not hasattr(qkv, "base"):
            return y
        # Taken in inference mode, the constant needs no key and does not
        # depend on dropout.
        constant = _apply_module_last_dim(
            qkv, jnp.zeros((1, x.shape[-1]), x.dtype), inference=True
        )[0]
        keys = slice(self.dim, 2 * self.dim)
        return y.at[..., keys].subtract(constant[keys].astype(y.dtype))


def _without_key_bias(module: eqx.Module, width: int) -> eqx.Module:
    # Fine-tuning wrappers keep the projection they replace as ``base``, so
    # masking the innermost linear's bias keeps each wrapper's own update.
    if hasattr(module, "base"):
        return eqx.tree_at(
            lambda wrapper: wrapper.base, module, _without_key_bias(module.base, width)
        )
    bias = getattr(module, "bias", None)
    if bias is None:
        return module
    masked = jnp.concatenate(
        (bias[:width], jnp.zeros_like(bias[width : 2 * width]), bias[2 * width :])
    )
    return eqx.tree_at(lambda linear: linear.bias, module, masked)


@register_attn()
class WindowedAttention(eqx.Module):
    """Windowed multi-head self attention module.

    Applies self-attention within local windows of the input sequence.
    Includes relative position embeddings within each window.

    Attributes:
        dim: Total dimension of the input/output
        num_heads: Number of attention heads
        head_dim: Dimension of each attention head (dim // num_heads)
        resolution: Size of each attention window (window_size)
    """

    dim: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    resolution: int = eqx.field(static=True)

    qkv: eqx.nn.Linear
    proj: eqx.nn.Linear
    q_norm: eqx.Module
    k_norm: eqx.Module
    attn_drop: eqx.nn.Dropout
    proj_drop: eqx.nn.Dropout
    pos_emb_funct: PosEmbMLPSwinv2D

    def __init__(
        self,
        dim: int,
        num_heads: int,
        resolution: int,
        seq_len: int,
        *,
        key: PRNGKeyArray,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: str | type[eqx.Module] = "layernorm",
        eps: float = 1e-5,
        **kwargs,
    ):
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dim = dim
        self.resolution = resolution

        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"

        key_qkv, key_proj, key_posemb = jr.split(key, 3)
        norm_layer = get_norm(norm_layer)
        self.qkv = eqx.nn.Linear(dim, dim * 3, use_bias=qkv_bias, key=key_qkv)
        self.proj = eqx.nn.Linear(dim, dim, use_bias=proj_bias, key=key_proj)

        self.pos_emb_funct = PosEmbMLPSwinv2D(
            window_size=(resolution, resolution),
            pretrained_window_size=(resolution, resolution),
            num_heads=num_heads,
            seq_len=seq_len,
            key=key_posemb,
        )

        self.q_norm = (
            norm_layer(dim // num_heads, eps=eps) if qk_norm else eqx.nn.Identity()
        )
        self.k_norm = (
            norm_layer(dim // num_heads, eps=eps) if qk_norm else eqx.nn.Identity()
        )

        self.attn_drop = eqx.nn.Dropout(attn_drop)
        self.proj_drop = eqx.nn.Dropout(proj_drop)

    def __call__(
        self,
        x: Float[Array, "seqlen dim"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "seqlen dim"]:
        key1, key2 = split_for_mode(key, 2, inference=inference)

        qkv = _apply_linear(self.qkv, x, key=key, inference=inference, site=0)
        qkv = rearrange(
            qkv,
            "s (n h d) -> n h s d",
            n=3,
            h=self.num_heads,
            d=self.dim // self.num_heads,
        )
        q, k, v = qkv
        q = jax.vmap(jax.vmap(self.q_norm))(q)
        k = jax.vmap(jax.vmap(self.k_norm))(k)

        attn = jnp.einsum(
            "hqd,hkd->hqk", q, k, preferred_element_type=jnp.float32
        ) / jnp.sqrt(self.head_dim)
        attn = self.pos_emb_funct(
            attn,
            self.resolution**2,
            key=site_key(key, 2, inference=inference),
            inference=inference,
        )
        attn = jax.nn.softmax(attn, axis=-1).astype(x.dtype)
        attn = self.attn_drop(attn, inference=inference, key=key1)

        x = jnp.einsum("hqk,hkd->hqd", attn, v)
        x = rearrange(x, "h s d -> s (h d)")
        x = _apply_linear(self.proj, x, key=key, inference=inference, site=1)
        x = self.proj_drop(x, inference=inference, key=key2)

        return x


@register_attn_block()
class HATBlock(eqx.Module):
    """Hierarchical Attention Transformer block.

    Implements hierarchical attention with:
    - Local window attention
    - Carrier tokens for global interaction
    - Optional token propagation in final layer
    - Hierarchical structure with different spatial resolutions

    Attributes:
        do_propagation: Whether to propagate carrier token info in last layer
        sr_ratio: Spatial reduction ratio for hierarchical structure
        window_size: Size of local attention windows
        ct_size: Size of carrier token grid
        last: Whether this is the last block of its stage
    """

    do_propagation: bool = eqx.field(static=True)
    sr_ratio: int = eqx.field(static=True)
    window_size: int = eqx.field(static=True)
    ct_size: int = eqx.field(static=True)
    last: bool = eqx.field(static=True)

    norm1: eqx.Module
    norm2: eqx.Module
    ls1: LayerScale
    ls2: LayerScale
    attn: eqx.Module
    mlp: eqx.Module
    drop_path1: DropPathAdd
    drop_path2: DropPathAdd
    pos_embed: PosEmbMLPSwinv1D

    hat_norm1: eqx.Module | None = eqx.field(default=None)
    hat_norm2: eqx.Module | None = eqx.field(default=None)
    hat_attn: eqx.Module | None = eqx.field(default=None)
    hat_mlp: eqx.Module | None = eqx.field(default=None)
    hat_drop_path: DropPathAdd | None = eqx.field(default=None)
    hat_pos_embed: PosEmbMLPSwinv1D | None = eqx.field(default=None)
    hat_ls1: LayerScale | None = eqx.field(default=None)
    hat_ls2: LayerScale | None = eqx.field(default=None)

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        *,
        key: PRNGKeyArray,
        mlp_ratio: float = 4.0,
        drop_path: float | list[float] = 0.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        act_layer: str | Callable = "exactgelu",
        attn_layer: str | type[eqx.Module] = "windowedattention",
        ffn_layer: str | type[eqx.Module] = "mlp",
        ffn_bias: bool = True,
        norm_layer: str | type[eqx.Module] = "layernorm",
        init_values: float | None = None,
        sr_ratio: int = 1,
        ct_size: int = 1,
        last: bool = False,
        do_propagation: bool = False,
        eps: float = 1e-5,
        **kwargs,
    ):
        key_posemb, key_hatposemb, key_attn, key_hatattn, key_mlp, key_hatmlp = (
            jr.split(key, 6)
        )
        act_layer = get_act(act_layer)
        ffn_layer = get_ffn(ffn_layer)
        norm_layer = get_norm(norm_layer)
        self.do_propagation = do_propagation
        self.sr_ratio = sr_ratio
        self.window_size = window_size
        self.ct_size = ct_size
        self.last = last

        dr1, dr2 = split_drop_path(drop_path)

        self.pos_embed = PosEmbMLPSwinv1D(
            dim, rank=2, seq_len=window_size**2, key=key_posemb
        )
        self.norm1 = norm_layer(dim, eps=eps)
        self.norm2 = norm_layer(dim, eps=eps)

        self.ls1 = maybe_layer_scale(dim, axis=1, init_values=init_values)
        self.ls2 = maybe_layer_scale(dim, axis=1, init_values=init_values)

        # number of carrier tokens per every window
        cr_tokens_per_window = self.ct_size**2 if self.sr_ratio > 1 else 0
        cr_tokens_total = cr_tokens_per_window * self.sr_ratio * self.sr_ratio

        attn_layer = get_attn(attn_layer)
        self.attn = attn_layer(
            resolution=self.window_size,
            seq_len=self.window_size**2 + cr_tokens_per_window,
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
            eps=eps,
            key=key_attn,
        )

        self.mlp = ffn_layer(
            in_dim=dim,
            hidden_dim=int(dim * mlp_ratio),
            act_layer=act_layer,
            dropout_rate=proj_drop,
            bias=ffn_bias,
            eps=eps,
            key=key_mlp,
        )

        self.drop_path1 = DropPathAdd(dr1)
        self.drop_path2 = DropPathAdd(dr2)

        if self.sr_ratio > 1:
            # If hierarchical attention, this part is for carrier tokens
            self.hat_norm1 = norm_layer(dim, eps=eps)
            self.hat_norm2 = norm_layer(dim, eps=eps)

            self.hat_attn = attn_layer(
                resolution=int(cr_tokens_total**0.5),
                seq_len=cr_tokens_total,
                dim=dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                qk_norm=qk_norm,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                norm_layer=norm_layer,
                eps=eps,
                key=key_hatattn,
            )

            self.hat_mlp = ffn_layer(
                in_dim=dim,
                hidden_dim=int(dim * mlp_ratio),
                act_layer=act_layer,
                dropout_rate=proj_drop,
                bias=ffn_bias,
                eps=eps,
                key=key_hatmlp,
            )

            self.hat_drop_path = DropPathAdd(dr2)

            self.hat_pos_embed = PosEmbMLPSwinv1D(
                dim, rank=2, seq_len=cr_tokens_total, key=key_hatposemb
            )
            self.hat_ls1 = maybe_layer_scale(dim, axis=1, init_values=init_values)
            self.hat_ls2 = maybe_layer_scale(dim, axis=1, init_values=init_values)

    def ct_window(self, ct, H, W, window_size):
        """Group raster-ordered carrier tokens by the window they belong to."""
        return rearrange(
            ct,
            "(h h1 w w1) d -> (h w) (h1 w1) d",
            h=H,
            w=W,
            h1=window_size,
            w1=window_size,
        )

    def ct_dewindow(self, ct, H, W, window_size):
        """Put window-ordered carrier tokens back in raster order."""
        return rearrange(
            ct,
            "(h w h1 w1) d -> (h h1 w w1) d",
            h=H,
            w=W,
            h1=window_size,
            w1=window_size,
        )

    def _propagate(
        self, ct: Float[Array, "ct_tokens dim"]
    ) -> Float[Array, "window_tokens dim"]:
        """Spread a window's carrier tokens over its tokens.

        The reference uses ``nn.Upsample(mode="nearest")``, which reads source
        pixel ``floor(i * in / out)``; ``jax.image.resize`` samples pixel
        centres instead and picks other pixels.
        """
        image = rearrange(ct, "(h w) d -> h w d", h=self.ct_size)
        index = jnp.arange(self.window_size) * self.ct_size // self.window_size
        return rearrange(image[index][:, index], "h w d -> (h w) d")

    def _attend_window(
        self,
        x: Float[Array, "window_tokens dim"],
        ct: Float[Array, "ct_tokens dim"] | None,
        *,
        key: PRNGKeyArray | None,
        inference: bool | None,
    ) -> tuple[Float[Array, "window_tokens dim"], Float[Array, "ct_tokens dim"] | None]:
        key_attn, key_dr1, key_dr2, key_mlp = split_for_mode(
            key, 4, inference=inference
        )
        if ct is not None:
            # Carrier tokens go first: the attention's position bias is padded
            # at the front, so it lands on the window tokens.
            x = jnp.concatenate((ct, x), axis=0)

        x = self.drop_path1(
            x,
            self.ls1(
                self.attn(
                    jax.vmap(self.norm1)(x),
                    inference=inference,
                    key=key_attn,
                )
            ),
            inference=inference,
            key=key_dr1,
        )
        x = self.drop_path2(
            x,
            self.ls2(
                self.mlp(
                    jax.vmap(self.norm2)(x),
                    inference=inference,
                    key=key_mlp,
                )
            ),
            inference=inference,
            key=key_dr2,
        )

        if ct is None:
            return x, None

        ct, x = jnp.split(x, [ct.shape[0]], axis=0)
        if self.last and self.do_propagation:
            assert self.hat_ls1 is not None
            # The reference scales the propagated tokens by the carrier-token
            # attention's layer scale (gamma1).
            x = x + self.hat_ls1(self._propagate(ct))
        return x, ct

    def __call__(
        self,
        x: Float[Array, "windows window_tokens dim"],
        carrier_tokens: Float[Array, "ct_tokens dim"] | None,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> tuple[
        Float[Array, "windows window_tokens dim"], Float[Array, "ct_tokens dim"] | None
    ]:
        """Run the block on every window of one image.

        Args:
            x: Window tokens, one row per window in raster window order.
            carrier_tokens: The image's carrier tokens grouped by window
                (``ct_size ** 2`` consecutive tokens per window, in window
                order). With ``sr_ratio == 1`` they skip the block and come
                back unchanged, so they may be ``None``.
            key: PRNG key; every window draws dropout and drop-path from its
                own key, as the reference batches windows.
            inference: Whether to disable dropout and drop-path.

        Returns:
            The window tokens and the carrier tokens after the joint window
            attention (``carrier_tokens`` itself when ``sr_ratio == 1``), in
            the input layouts.
        """
        key_hattn, key_hdr1, key_hdr2, key_hmlp, key_windows = split_for_mode(
            key, 5, inference=inference
        )

        x = self.pos_embed(
            x, key=site_key(key, 0, inference=inference), inference=inference
        )
        # Without hierarchical attention the reference returns the carrier
        # tokens untouched and leaves them out of the window attention.
        ct = None

        if self.sr_ratio > 1:
            # do hierarchical attention via carrier tokens
            assert (
                carrier_tokens is not None
                and self.hat_pos_embed is not None
                and self.hat_drop_path is not None
                and self.hat_attn is not None
                and self.hat_mlp is not None
                and self.hat_ls1 is not None
                and self.hat_ls2 is not None
                and self.hat_norm1 is not None
                and self.hat_norm2 is not None
            )
            ct = self.ct_dewindow(
                carrier_tokens, self.sr_ratio, self.sr_ratio, self.ct_size
            )
            ct = self.hat_pos_embed(
                ct, key=site_key(key, 1, inference=inference), inference=inference
            )
            ct = self.hat_drop_path(
                ct,
                self.hat_ls1(
                    self.hat_attn(
                        jax.vmap(self.hat_norm1)(ct),
                        inference=inference,
                        key=key_hattn,
                    )
                ),
                inference=inference,
                key=key_hdr1,
            )
            ct = self.hat_drop_path(
                ct,
                self.hat_ls2(
                    self.hat_mlp(
                        jax.vmap(self.hat_norm2)(ct),
                        inference=inference,
                        key=key_hmlp,
                    )
                ),
                inference=inference,
                key=key_hdr2,
            )
            # each window attends to its own ct_size**2 carrier tokens
            ct = self.ct_window(ct, self.sr_ratio, self.sr_ratio, self.ct_size)

        if inference is True:
            window_keys, key_axis = key_windows, None
        else:
            window_keys, key_axis = jr.split(key_windows, x.shape[0]), 0
        x, ct = jax.vmap(
            lambda xw, ctw, kw: self._attend_window(
                xw, ctw, key=kw, inference=inference
            ),
            in_axes=(0, 0, key_axis),
        )(x, ct, window_keys)

        if ct is None:
            return x, carrier_tokens
        return x, rearrange(ct, "n t d -> (n t) d")


@register_attn()
class SHSA(eqx.Module):
    """Single-Head Self-Attention module from the SHViT paper.

    "In SHSA, self-attention with a single head is applied to just a subset of
    the input channels, while the others remain unchanged. SHSA layer not only
    eliminates the computational redundancy derived from multi-head mechanism
    but also reduces memory access cost by processing partial channels"

    Attributes:
        scale: Scaling factor for attention scores
        qk_dim: Dimension of query/key projections
        pdim: Dimension of primary features
    """

    scale: float = eqx.field(static=True)
    qk_dim: int = eqx.field(static=True)
    pdim: int = eqx.field(static=True)

    pre_norm: eqx.Module
    qkv: SingleConvBlock
    proj: eqx.Module

    def __init__(
        self,
        dim: int,
        qk_dim: int,
        pdim: int,
        *,
        key: PRNGKeyArray,
        norm_max_group: int = 32,
        **kwargs,
    ):
        key_conv1, key_conv2 = jr.split(key, 2)

        self.scale = qk_dim**-0.5
        self.qk_dim = qk_dim
        self.pdim = pdim

        self.pre_norm = eqx.nn.GroupNorm(1, pdim)
        # The official qkv and proj are bias-free Conv2d_BN layers
        # (ysj9909/SHViT model/shvit.py at 6a729cc, lines 132-134).
        self.qkv = SingleConvBlock(
            pdim,
            qk_dim * 2 + pdim,
            kernel_size=1,
            stride=1,
            padding=0,
            use_bias=False,
            norm_max_group=norm_max_group,
            key=key_conv1,
        )
        num_groups = nearest_power_of_2_divisor(dim, norm_max_group)
        self.proj = eqx.nn.Sequential(
            [
                eqx.nn.Lambda(jax.nn.relu),
                eqx.nn.Conv(
                    num_spatial_dims=2,
                    in_channels=dim,
                    out_channels=dim,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    use_bias=False,
                    key=key_conv2,
                ),
                # The official SHSA builds this projection with
                # Conv2d_BN(bn_weight_init=0), so the mixer starts at zero.
                eqx.tree_at(
                    lambda norm: norm.weight,
                    eqx.nn.GroupNorm(num_groups, dim),
                    replace_fn=jnp.zeros_like,
                ),
            ]
        )

    def flatten(self, x: Float[Array, "channels height width"]):
        return rearrange(x, "c h w -> c (h w)")

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        _C, H, W = x.shape
        x1, x2 = jnp.split(x, [self.pdim], axis=0)
        x1 = self.pre_norm(x1)
        qkv = self.qkv(x1)
        q, k, v = jnp.split(qkv, [self.qk_dim, self.qk_dim * 2], axis=0)
        q, k, v = self.flatten(q), self.flatten(k), self.flatten(v)

        attn = (
            jnp.einsum("dq,dk->qk", q, k, preferred_element_type=jnp.float32)
            * self.scale
        )
        attn = jax.nn.softmax(attn, axis=-1).astype(x.dtype)

        x1 = jnp.einsum("qk,dk->qd", attn, v)
        x1 = rearrange(x1, "(h w) d -> d h w", h=H, w=W, d=self.pdim)

        x = jnp.concat([x1, x2], axis=0)
        x = self.proj(x)

        return x


@register_attn()
class SHMA(eqx.Module):
    """Single-Head Multi-Scale Attention (SHMA) module.

    Reproduces the logic of the SHMA class used in iFormer, including:
    - Window-based attention (optional)
    - Gated Value branch (v_gate)
    - Separate Q/K projections
    """

    dim: int = eqx.field(static=True)
    dim_attn: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    dim_head: int = eqx.field(static=True)
    scale: float = eqx.field(static=True)
    window_size: int = eqx.field(static=True)

    q: SingleConvBlock
    kv_fused: SingleConvBlock
    proj: SingleConvBlock
    attn_drop: eqx.nn.Dropout

    def __init__(
        self,
        dim: int,
        num_heads: int = 1,
        attn_drop: float = 0.0,
        ratio: float = 4.0,
        q_kernel: int = 1,
        kv_kernel: int = 1,
        kv_stride: int = 1,
        head_dim_reduce_ratio: int = 4,
        window_size: int = 0,
        norm_layer: str | type[eqx.Module] = "groupnorm",
        *,
        key: jax.Array,
        **kwargs,
    ):
        keys = jr.split(key, 4)
        norm_layer = get_norm(norm_layer)

        mid_dim = int(dim * ratio)
        self.dim_attn = dim // head_dim_reduce_ratio

        self.dim = dim
        self.num_heads = num_heads
        self.dim_head = self.dim_attn // num_heads
        self.scale = self.dim_head**-0.5
        self.window_size = window_size

        common_cfg: dict[str, Any] = {
            "norm_layer": norm_layer,
            "act_layer": None,
            "padding": "SAME",
        }

        self.q = SingleConvBlock(
            in_channels=dim,
            out_channels=self.dim_attn,
            kernel_size=q_kernel,
            stride=1,
            key=keys[0],
            **common_cfg,
        )

        # self.dim_attn (for K) + 2 * mid_dim (for V + Gate)
        fused_channels = self.dim_attn + (2 * mid_dim)
        self.kv_fused = SingleConvBlock(
            in_channels=dim,
            out_channels=fused_channels,
            kernel_size=kv_kernel,
            stride=kv_stride,
            key=keys[1],
            **common_cfg,
        )

        self.proj = SingleConvBlock(
            in_channels=mid_dim,
            out_channels=dim,
            kernel_size=1,
            key=keys[3],
            **common_cfg,
        )

        self.attn_drop = eqx.nn.Dropout(attn_drop)

    def _calculate_attention(
        self, x, key: PRNGKeyArray | None, inference: bool | None = None
    ):
        """Core attention logic applied to a single spatial map (image or window).

        Args:
            x: Input tensor of shape (C, H, W)
        """
        key_q, key_kvg, key_drop, key_proj = split_for_mode(key, 4, inference=inference)
        _C, H, W = x.shape

        q = self.q(x, inference=inference, key=key_q)
        kvg = self.kv_fused(x, inference=inference, key=key_kvg)

        k, vg = jnp.split(kvg, [self.dim_attn], axis=0)
        vg = jax.nn.sigmoid(vg)
        v, gate = jnp.split(vg, 2, axis=0)

        # Flatten spatial: (heads * d_head, H, W) -> (heads, d_head, N)
        q = rearrange(q, "(h d) ht wt -> h d (ht wt)", h=self.num_heads)
        k = rearrange(k, "(h d) ht wt -> h d (ht wt)", h=self.num_heads)
        v = rearrange(v, "(h d) ht wt -> h d (ht wt)", h=self.num_heads)
        gate = rearrange(gate, "(h d) ht wt -> h d (ht wt)", h=self.num_heads)

        attn = (
            jnp.einsum(
                "h d i, h d j -> h i j", q, k, preferred_element_type=jnp.float32
            )
            * self.scale
        )
        attn = jax.nn.softmax(attn, axis=-1).astype(x.dtype)

        attn = self.attn_drop(attn, key=key_drop, inference=inference)

        x_attn = jnp.einsum("h d j, h i j -> h d i", v, attn)
        x_attn = x_attn * gate
        x_attn = rearrange(x_attn, "h d (ht wt) -> (h d) ht wt", ht=H, wt=W)

        return self.proj(x_attn, inference=inference, key=key_proj)

    def __call__(
        self,
        x: jax.Array,
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ):
        """
        Args:
            x: Input of shape (C, H, W)
        """
        _C, H, W = x.shape
        if self.window_size > 0:
            pad_h = (self.window_size - H % self.window_size) % self.window_size
            pad_w = (self.window_size - W % self.window_size) % self.window_size

            x_padded = x
            if pad_h > 0 or pad_w > 0:
                x_padded = jnp.pad(x, ((0, 0), (0, pad_h), (0, pad_w)))

            H_pad, W_pad = x_padded.shape[1], x_padded.shape[2]

            x_windows = rearrange(
                x_padded,
                "c (nh ws_h) (nw ws_w) -> (nh nw) c ws_h ws_w",
                ws_h=self.window_size,
                ws_w=self.window_size,
            )

            # Attention to all windows in parallel
            attn_fn = lambda w, k: self._calculate_attention(
                w, inference=inference, key=k
            )
            window_keys = split_for_mode(key, x_windows.shape[0], inference=inference)
            x_windows = eqx.filter_vmap(attn_fn)(
                x_windows, None if key is None else jnp.stack(window_keys)
            )

            x_out = rearrange(
                x_windows,
                "(nh nw) c ws_h ws_w -> c (nh ws_h) (nw ws_w)",
                nh=H_pad // self.window_size,
                nw=W_pad // self.window_size,
            )

            if pad_h > 0 or pad_w > 0:
                x_out = x_out[:, :H, :W]

            return x_out

        else:
            return self._calculate_attention(x, inference=inference, key=key)


@register_attn_block()
class SHMABlock(eqx.Module):
    """SHViT-style block with single-head mixed attention and a convolutional FFN."""

    posemb: PosCNN2D
    attn: SHMA
    ffn: DoubleConvBlock
    ls1: LayerScale | eqx.nn.Identity
    ls2: LayerScale | eqx.nn.Identity
    drop_path1: DropPathAdd
    drop_path2: DropPathAdd

    def __init__(
        self,
        dim: int,
        *,
        num_heads: int = 1,
        attn_drop: float = 0.0,
        dropout: float = 0.0,
        attn_ratio: float = 4.0,
        ffn_ratio: float = 4.0,
        q_kernel: int = 1,
        kv_kernel: int = 1,
        kv_stride: int = 1,
        head_dim_reduce_ratio: int = 4,
        window_size: int = 0,
        act_layer: str | Callable = "gelu",
        norm_layer: str | type[eqx.Module] = "groupnorm",
        drop_path: float | list[float] = 0.0,
        init_values: float | None = None,
        key: PRNGKeyArray,
        **kwargs,
    ):
        key_pe, key_attn, key_ffn = jr.split(key, 3)
        act_layer = get_act(act_layer)
        norm_layer = get_norm(norm_layer)

        dr1, dr2 = split_drop_path(drop_path)

        self.posemb = PosCNN2D(dim, key=key_pe)
        self.attn = SHMA(
            dim=dim,
            num_heads=num_heads,
            attn_drop=attn_drop,
            ratio=attn_ratio,
            q_kernel=q_kernel,
            kv_kernel=kv_kernel,
            kv_stride=kv_stride,
            head_dim_reduce_ratio=head_dim_reduce_ratio,
            window_size=window_size,
            norm_layer=norm_layer,
            key=key_attn,
        )
        self.ffn = DoubleConvBlock(
            channels=dim,
            hidden_channels=int(dim * ffn_ratio),
            kernel_size=1,
            stride=1,
            padding=0,
            act_layer=act_layer,
            dropout=dropout,
            drop_path=0.0,
            init_values=None,  # handle in this block explicitely
            key=key_ffn,
        )

        self.ls1 = maybe_layer_scale(dim, axis=0, init_values=init_values)
        self.ls2 = maybe_layer_scale(dim, axis=0, init_values=init_values)
        self.drop_path1 = DropPathAdd(dr1)
        self.drop_path2 = DropPathAdd(dr2)

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        key_pe, key_attn, key_ffn, key_dr1, key_dr2 = split_for_mode(
            key, 5, inference=inference
        )

        x = self.posemb(x, inference=inference, key=key_pe)

        x = self.drop_path1(
            x,
            self.ls1(
                self.attn(
                    x,
                    inference=inference,
                    key=key_attn,
                )
            ),
            inference=inference,
            key=key_dr1,
        )
        x = self.drop_path2(
            x,
            self.ls2(
                self.ffn(
                    x,
                    inference=inference,
                    key=key_ffn,
                )
            ),
            inference=inference,
            key=key_dr2,
        )

        return x


@register_attn()
class LinearAttention(eqx.Module):
    """Linear attention with rotary position encoding.

    Implements efficient linear attention with:
    - Linear complexity in sequence length
    - Rotary position embeddings
    - Learnable position encoding (LePE)
    - Multi-head structure

    Attributes:
        num_heads: Number of attention heads
    """

    num_heads: int = eqx.field(static=True)

    qk: eqx.Module
    lepe: eqx.Module
    rope: RoPE

    def __init__(
        self,
        input_resolution: tuple[int, int],
        dim: int,
        num_heads: int,
        *,
        key: PRNGKeyArray,
        **kwargs,
    ):
        key_fc1, key_conv = jr.split(key, 2)
        self.num_heads = num_heads

        self.qk = eqx.nn.Linear(dim, dim * 2, key=key_fc1)
        self.lepe = eqx.nn.Conv(
            num_spatial_dims=2,
            in_channels=dim,
            out_channels=dim,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dim,
            key=key_conv,
        )
        self.rope = RoPE((input_resolution[0], input_resolution[1], dim))

    def __call__(
        self,
        x: Float[Array, "seqlen dim"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "seqlen dim"]:
        n, _c = x.shape
        h, w = self.rope.shape[:2]
        if n != h * w:
            raise ValueError(
                f"Input sequence length {n} does not match configured grid {h}x{w}."
            )

        qk = rearrange(
            _apply_linear(self.qk, x, key=key, inference=inference, site=0),
            "n (qk h d) -> qk h n d",
            qk=2,
            h=self.num_heads,
        )
        v = rearrange(x, "n (h d) -> h n d", h=self.num_heads)

        qk = jax.nn.elu(qk) + 1.0
        q, k = qk

        # One RoPE call for q and k builds its rotation table once, which
        # keeps a single copy of it in compiled and exported programs.
        qk_2d = rearrange(qk, "qk h (x y) d -> qk x y (h d)", x=h, y=w)
        q_rope, k_rope = rearrange(
            jax.vmap(self.rope)(qk_2d),
            "qk x y (h d) -> qk h (x y) d",
            h=self.num_heads,
        )

        # Compute attention
        k_mean = reduce(
            k.astype(jnp.promote_types(k.dtype, jnp.float32)), "h n d -> h d", "mean"
        )
        z = 1 / (
            jnp.einsum("hnd,hd->hn", q, k_mean, preferred_element_type=jnp.float32)
            + 1e-6
        )
        state_dtype = jnp.result_type(q_rope, v, jnp.float32)
        kv = jnp.einsum(
            "hnd,hne->hde",
            k_rope * (n**-0.5),
            v * (n**-0.5),
            preferred_element_type=state_dtype,
        )
        output = jnp.einsum(
            "hnd,hde->hne", q_rope, kv, preferred_element_type=state_dtype
        )
        x = (output * z[..., None]).astype(x.dtype)

        # Reshape output
        x = rearrange(x, "h n d -> n (h d)")

        # Apply LePE
        v_2d = rearrange(v, "h (x y) d -> (h d) x y", x=h, y=w)
        lepe_out = self.lepe(v_2d)

        lepe_out = rearrange(lepe_out, "(h d) x y -> (x y) (h d)", h=self.num_heads)

        # Combine attention output and LePE
        x = x + lepe_out

        return x


@register_attn_block()
class MllaBlock(eqx.Module):
    """Mamba-like Linear Attention block.

    Implements a transformer block using linear attention that:
    - Uses convolutional position encoding
    - Optionally includes depthwise convolution
    - Has residual connections and layer norms
    - Includes MLP feed-forward network

    Attributes:
        use_dwc: Whether to use depthwise convolution
    """

    use_dwc: bool = eqx.field(static=True)

    act: Callable
    cpe1: eqx.nn.Conv2d
    cpe2: eqx.nn.Conv2d
    norm1: eqx.Module
    norm2: eqx.Module
    in_proj: eqx.nn.Linear | eqx.nn.Identity
    act_proj: eqx.nn.Linear | eqx.nn.Identity
    out_proj: eqx.nn.Linear | eqx.nn.Identity
    dwc: eqx.nn.Conv2d | eqx.nn.Identity
    attn: eqx.Module
    mlp: eqx.Module
    drop_path1: DropPathAdd
    drop_path2: DropPathAdd
    ls1: LayerScale | eqx.nn.Identity
    ls2: LayerScale | eqx.nn.Identity

    def __init__(
        self,
        dim: int,
        *,
        key: PRNGKeyArray,
        act_layer: str | Callable = "exactgelu",
        norm_layer: str | type[eqx.Module] = "layernorm",
        use_dwc: bool = True,  # For Mlla but not VMamba-2
        attn_layer: str | type[eqx.Module] = "linearattention",
        drop_path: list[float] | float = 0.0,
        mlp_ratio: float = 4.0,
        ffn_layer: str | type[eqx.Module] = "mlp",
        ffn_bias: bool = True,
        proj_drop: float = 0.0,
        init_values: float | None = None,
        eps: float = 1e-5,
        **kwargs,
    ):
        act_layer = get_act(act_layer)
        ffn_layer = get_ffn(ffn_layer)
        norm_layer = get_norm(norm_layer)
        (
            key_conv1,
            key_conv2,
            key_conv3,
            key_fc1,
            key_fc2,
            key_fc3,
            key_attn,
            key_mlp,
        ) = jr.split(key, 8)
        self.use_dwc = use_dwc
        # MLLA gates its attention branch with a fixed SiLU; act_layer only
        # reaches the MLP (LeapLabTHU/MLLA@66b6d29 models/mlla.py L179, L186).
        self.act = jax.nn.silu

        self.cpe1 = eqx.nn.Conv2d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dim,
            use_bias=True,
            key=key_conv1,
        )
        self.norm1 = norm_layer(dim, eps=eps)

        if use_dwc:
            self.in_proj = eqx.nn.Linear(dim, dim, key=key_fc1)
            self.act_proj = eqx.nn.Linear(dim, dim, key=key_fc2)
            self.dwc = eqx.nn.Conv2d(
                in_channels=dim,
                out_channels=dim,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=dim,
                use_bias=True,
                key=key_conv2,
            )
            self.out_proj = eqx.nn.Linear(dim, dim, key=key_fc3)
        else:
            self.in_proj = self.act_proj = self.dwc = self.out_proj = eqx.nn.Identity()

        config = {"dim": dim}

        attn_layer = get_attn(attn_layer)
        self.attn = attn_layer(
            **(kwargs | config),
            key=key_attn,
        )

        dr1, dr2 = split_drop_path(drop_path)

        self.cpe2 = eqx.nn.Conv2d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dim,
            use_bias=True,
            key=key_conv3,
        )

        self.norm2 = norm_layer(dim, eps=eps)
        self.mlp = ffn_layer(
            in_dim=dim,
            hidden_dim=int(dim * mlp_ratio),
            act_layer=act_layer,
            dropout_rate=proj_drop,
            bias=ffn_bias,
            key=key_mlp,
        )

        self.drop_path1 = DropPathAdd(dr1)
        self.drop_path2 = DropPathAdd(dr2)
        self.ls1 = maybe_layer_scale(dim, axis=1, init_values=init_values)
        self.ls2 = maybe_layer_scale(dim, axis=1, init_values=init_values)

    def __call__(
        self,
        x: Float[Array, "seqlen dim"],
        inference: bool | None = None,
        key: PRNGKeyArray | None = None,
    ) -> Float[Array, "seqlen dim"]:
        key_attn, key_dr1, key_dr2, key_mlp = split_for_mode(
            key, 4, inference=inference
        )
        l, _ = x.shape
        h = w = int(l**0.5)

        x = x + rearrange(
            self.cpe1(rearrange(x, "(h w) c -> c h w", h=h, w=w)),
            "c h w -> (h w) c",
        )
        x1 = jax.vmap(self.norm1)(x)

        if self.use_dwc:
            act_res = self.act(
                _apply_linear(self.act_proj, x1, key=key, inference=inference, site=0)
            )

            x1 = rearrange(
                _apply_linear(self.in_proj, x1, key=key, inference=inference, site=1),
                "(h w) c -> c h w",
                h=h,
                w=w,
            )
            x1 = self.act(rearrange(self.dwc(x1), "c h w -> (h w) c"))

        x1 = self.attn(x1, inference=inference, key=key_attn)

        if self.use_dwc:
            x1 = _apply_linear(
                self.out_proj, x1 * act_res, key=key, inference=inference, site=2
            )

        x = self.drop_path1(x, self.ls1(x1), inference=inference, key=key_dr1)

        x += rearrange(
            self.cpe2(rearrange(x, "(h w) c -> c h w", h=h, w=w)),
            "c h w -> (h w) c",
        )

        return self.drop_path2(
            x,
            self.ls2(
                self.mlp(jax.vmap(self.norm2)(x), inference=inference, key=key_mlp)
            ),
            inference=inference,
            key=key_dr2,
        )


@register_attn()
class MMSA(eqx.Module):
    """Mixed Multi-head Self Attention.

    Implements attention with:
    - Multi-head structure
    - Attention score projection for multi-scale interaction
    - Normalized query/key processing
    - eqx.nn.Dropout regularization

    Attributes:
        dim: Total dimension of input/output
        num_heads: Number of attention heads
        head_dim: Dimension per attention head
    """

    dim: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)

    qkv: eqx.nn.Linear
    proj: eqx.nn.Linear
    attn_proj1: eqx.nn.Linear
    attn_proj2: eqx.nn.Linear
    q_norm: eqx.Module
    k_norm: eqx.Module
    attn_drop: eqx.nn.Dropout
    proj_drop: eqx.nn.Dropout

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        key: PRNGKeyArray,
        head_expand_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: str | type[eqx.Module] = "layernorm",
        eps: float = 1e-5,
        **kwargs,
    ):
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dim = dim

        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"

        norm_layer = get_norm(norm_layer)

        key_qkv, key_proj, key_attnproj1, key_attnproj2 = jr.split(key, 4)
        self.qkv = eqx.nn.Linear(dim, dim * 3, use_bias=qkv_bias, key=key_qkv)
        self.proj = eqx.nn.Linear(dim, dim, use_bias=proj_bias, key=key_proj)
        self.attn_proj1 = eqx.nn.Linear(
            num_heads,
            int(num_heads * head_expand_ratio),
            key=key_attnproj1,
        )
        self.attn_proj2 = eqx.nn.Linear(
            int(num_heads * head_expand_ratio),
            num_heads,
            key=key_attnproj2,
        )

        self.q_norm = (
            norm_layer(dim // num_heads, eps=eps) if qk_norm else eqx.nn.Identity()
        )
        self.k_norm = (
            norm_layer(dim // num_heads, eps=eps) if qk_norm else eqx.nn.Identity()
        )

        self.attn_drop = eqx.nn.Dropout(attn_drop)
        self.proj_drop = eqx.nn.Dropout(proj_drop)

    def __call__(
        self,
        x: Float[Array, "seqlen dim"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "seqlen dim"]:
        key1, key2 = split_for_mode(key, 2, inference=inference)

        qkv = _apply_linear(self.qkv, x, key=key, inference=inference, site=0)
        qkv = rearrange(
            qkv,
            "s (n h d) -> n h s d",
            n=3,
            h=self.num_heads,
            d=self.dim // self.num_heads,
        )
        q, k, v = qkv
        q = jax.vmap(jax.vmap(self.q_norm))(q)
        k = jax.vmap(jax.vmap(self.k_norm))(k)

        attn = jnp.einsum(
            "hqd,hkd->hqk", q, k, preferred_element_type=jnp.float32
        ) / jnp.sqrt(self.head_dim)
        attn = _apply_linear(
            self.attn_proj1,
            rearrange(attn, "h q k -> q k h"),
            key=key,
            inference=inference,
            site=1,
        )
        attn = jax.nn.softmax(attn.astype(jnp.float32), axis=1).astype(x.dtype)
        attn = rearrange(
            _apply_linear(self.attn_proj2, attn, key=key, inference=inference, site=2),
            "q k h -> h q k",
        )
        attn = self.attn_drop(attn, inference=inference, key=key1)

        x = jnp.einsum("hqk,hkd->hqd", attn, v)
        x = rearrange(x, "h s d -> s (h d)")
        x = _apply_linear(self.proj, x, key=key, inference=inference, site=3)
        x = self.proj_drop(x, inference=inference, key=key2)

        return x


@register_attn()
class SQA(eqx.Module):
    """Single Query Attention module.

    Implements efficient attention where:
    - Only one query is used against many keys/values
    - Includes projection layers for dimension reduction
    - Uses normalized attention computation
    - Includes residual connection

    Attributes:
        dim: Total dimension of input/output
        num_heads: Number of attention heads
        head_dim: Dimension per attention head
    """

    dim: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)

    kv: eqx.nn.Linear
    proj1: eqx.nn.Linear
    proj2: eqx.nn.Linear
    proj_norm: eqx.Module
    q_norm: eqx.Module
    k_norm: eqx.Module
    attn_drop: eqx.nn.Dropout
    proj_drop: eqx.nn.Dropout

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        key: PRNGKeyArray,
        kv_bias: bool = True,
        proj_bias: bool = True,
        proj_ratio: float = 4.0,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: str | type[eqx.Module] = "layernorm",
        eps: float = 1e-5,
        **kwargs,
    ):
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dim = dim

        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"

        norm_layer = get_norm(norm_layer)

        key_kv, key_proj1, key_proj2 = jr.split(key, 3)
        self.kv = eqx.nn.Linear(dim, dim * 2, use_bias=kv_bias, key=key_kv)
        self.proj1 = eqx.nn.Linear(
            dim, int(dim // proj_ratio), use_bias=proj_bias, key=key_proj1
        )
        self.proj2 = eqx.nn.Linear(
            int(dim // proj_ratio), dim, use_bias=proj_bias, key=key_proj2
        )
        self.proj_norm = norm_layer(int(dim // proj_ratio), eps=eps)

        self.q_norm = (
            norm_layer(dim // num_heads, eps=eps) if qk_norm else eqx.nn.Identity()
        )
        self.k_norm = (
            norm_layer(dim // num_heads, eps=eps) if qk_norm else eqx.nn.Identity()
        )

        self.attn_drop = eqx.nn.Dropout(attn_drop)
        self.proj_drop = eqx.nn.Dropout(proj_drop)

    def __call__(
        self,
        x: Float[Array, "seqlen dim"],
        q: Float[Array, "1 dim"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "seqlen_x dim"]:
        key1, key2 = split_for_mode(key, 2, inference=inference)

        q = rearrange(
            q,
            "1 (h d) -> h 1 d",
            h=self.num_heads,
            d=self.dim // self.num_heads,
        )
        kv = _apply_linear(self.kv, x, key=key, inference=inference, site=0)
        kv = rearrange(
            kv,
            "s (n h d) -> n h s d",
            n=2,
            h=self.num_heads,
            d=self.dim // self.num_heads,
        )
        k, v = kv
        q = jax.vmap(jax.vmap(self.q_norm))(q)
        k = jax.vmap(jax.vmap(self.k_norm))(k)

        attn = jnp.einsum(
            "hqd,hkd->hqk", q, k, preferred_element_type=jnp.float32
        ) / jnp.sqrt(self.head_dim)
        attn = jax.nn.softmax(attn, axis=-1).astype(x.dtype)
        attn = self.attn_drop(attn, inference=inference, key=key1)

        x1 = jnp.einsum("hqk,hkd->hqd", attn, v)
        x1 = rearrange(x1, "h s d -> s (h d)")
        x1 = jax.vmap(self.proj_norm)(
            _apply_linear(self.proj1, x1, key=key, inference=inference, site=1)
        )
        x1 = _apply_linear(
            self.proj2, jax.nn.relu(x1), key=key, inference=inference, site=2
        )

        x = self.proj_drop(x + x1, inference=inference, key=key2)

        return x


@register_attn_block()
class PartialFormerBlock(eqx.Module):
    """Partial Transformer block with foreground/background separation.

    Implements a specialized transformer that:
    - Separates input into foreground/background regions
    - Uses different attention mechanisms for each region
    - Includes positional encoding and MLP layers
    - Has layer scaling and dropout paths

    As in Fig. 3 and Eq. 3 of the paper, tokens are ranked by the channel mean
    of their ``norm1`` output. While ``norm1`` keeps its identity init, that
    mean is zero up to rounding for every token, so the foreground split of a
    freshly built block follows rounding noise and can differ between eager,
    ``jit``, ``vmap`` and lower-precision runs until ``norm1``'s affine is
    trained.

    Attributes:
        foreground_ratio: Ratio of tokens treated as foreground
        patch_size: Size of input patches
    """

    foreground_ratio: float = eqx.field(static=True)
    patch_size: float = eqx.field(static=True)

    act: Callable
    posemb: PosCNN2D
    norm1: eqx.Module
    norm2: eqx.Module
    mmsa: eqx.Module
    sqa: eqx.Module
    ls1: eqx.Module
    ls2: eqx.Module
    drop_path1: eqx.Module
    drop_path2: eqx.Module
    mlp: eqx.Module

    def __init__(
        self,
        dim: int,
        num_heads: int,
        foreground_ratio: int,
        patch_size: int,
        *,
        key: PRNGKeyArray,
        head_expand_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        proj_ratio: float = 4.0,
        act_layer: str | Callable = "exactgelu",
        norm_layer: str | type[eqx.Module] = "layernorm",
        drop_path: list[float] | float = 0.0,
        mlp_ratio: float = 4.0,
        ffn_layer: str | type[eqx.Module] = "mlp",
        ffn_bias: bool = True,
        init_values: float | None = None,
        eps: float = 1e-5,
        **kwargs,
    ):
        (
            key_posemb,
            key_mmsa,
            key_sqa,
            key_mlp,
        ) = jr.split(key, 4)
        act_layer = get_act(act_layer)
        norm_layer = get_norm(norm_layer)
        ffn_layer = get_ffn(ffn_layer)
        self.act = act_layer
        self.foreground_ratio = foreground_ratio
        self.patch_size = patch_size

        dr1, dr2 = split_drop_path(drop_path)

        self.norm1 = norm_layer(dim, eps=eps)
        self.norm2 = norm_layer(dim, eps=eps)

        self.ls1 = maybe_layer_scale(dim, axis=1, init_values=init_values)
        self.ls2 = maybe_layer_scale(dim, axis=1, init_values=init_values)

        self.posemb = PosCNN2D(dim, norm_layer=None, key=key_posemb)

        self.mmsa = MMSA(
            dim=dim,
            num_heads=num_heads,
            head_expand_ratio=head_expand_ratio,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
            eps=eps,
            key=key_mmsa,
        )
        self.sqa = SQA(
            dim=dim,
            num_heads=num_heads,
            kv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_bias=proj_bias,
            proj_ratio=proj_ratio,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
            eps=eps,
            key=key_sqa,
        )

        self.mlp = ffn_layer(
            in_dim=dim,
            hidden_dim=int(dim * mlp_ratio),
            act_layer=act_layer,
            dropout_rate=proj_drop,
            bias=ffn_bias,
            eps=eps,
            key=key_mlp,
        )

        self.drop_path1 = DropPathAdd(dr1)
        self.drop_path2 = DropPathAdd(dr2)

    def __call__(
        self,
        x: Float[Array, "seqlen dim"],
        qa: Float[Array, "1 dim"],
        inference: bool | None = None,
        key: PRNGKeyArray | None = None,
    ) -> tuple[Float[Array, "seqlen dim"], Float[Array, "1 dim"]]:
        key_mmsa, key_sqa, key_dr1, key_dr2, key_mlp, key_posemb = split_for_mode(
            key, 6, inference=inference
        )
        l, _ = x.shape
        h = w = int(l**0.5)

        # Fig. 3 of the paper: the residual CPVT updates the token stream, which
        # is layer-normed before the partial attention.
        x = rearrange(
            self.posemb(
                rearrange(x, "(h w) c -> c h w", h=h, w=w),
                inference=inference,
                key=key_posemb,
            ),
            "c h w -> (h w) c",
        )
        x1 = rearrange(
            jax.vmap(self.norm1)(x),
            "(h h1 w w1) c -> (h w) (h1 w1) c",
            h=h // self.patch_size,
            h1=self.patch_size,
            w1=self.patch_size,
        )

        n = x1.shape[0]
        nf = int(n * self.foreground_ratio)

        # Context score of Eq. 3: the channel mean of the normed tokens.
        idx = jnp.argsort(reduce(x1, "n s c -> n", "mean"), descending=True)
        nf_idx, nb_idx = jnp.split(idx, [nf])

        f, b = x1[nf_idx], x1[nb_idx]

        f = rearrange(f, "n s c -> (n s) c")
        b = rearrange(b, "n s c -> (n s) c")

        qf = self.mmsa(jnp.concat([qa, f], axis=0), inference=inference, key=key_mmsa)
        qa, f = jnp.split(qf, [1], axis=0)
        b = self.sqa(b, qa, inference=inference, key=key_sqa)

        # Invert the sort permutation to restore 2D spatial layout before residual add.
        # Concatenating sorted [foreground, background] directly onto x would map the
        # highest-attention background token to the top-left spatial coordinate.
        x1_out = jnp.concat([f, b], axis=0)
        x1_out = rearrange(x1_out, "(n s) c -> n s c", n=n)

        # Sorting guarantees unique indices; invert in linear work without a second sort.
        inv_idx = (
            jnp.zeros_like(idx)
            .at[idx]
            .set(jnp.arange(n, dtype=idx.dtype), unique_indices=True)
        )
        x1_out = x1_out[inv_idx]

        x1_out = rearrange(
            x1_out,
            "(gh gw) (h1 w1) c -> (gh h1 gw w1) c",
            gh=h // self.patch_size,
            gw=w // self.patch_size,
            h1=self.patch_size,
            w1=self.patch_size,
        )
        x1_out = self.ls1(x1_out)
        x = self.drop_path1(x, x1_out, inference=inference, key=key_dr1)

        qa, x1 = jnp.split(
            self.mlp(
                jax.vmap(self.norm2)(jnp.concat([qa, x])),
                inference=inference,
                key=key_mlp,
            ),
            [1],
            axis=0,
        )
        x = self.drop_path2(
            x,
            self.ls2(x1),
            inference=inference,
            key=key_dr2,
        )

        return x, qa


@register_attn()
class LinearAngularAttention(eqx.Module):
    """Linear Angular Attention with optional sparsity.

    This is the base attention module to be included in a ViT to replicate
    Castling-ViT[1].
    Implements an efficient attention variant that:
    - Uses normalized vectors for computing attention
    - Applies optional sparsity regularization
    - Includes depthwise convolution for local mixing
    - Has linear complexity in sequence length

    Attributes:
        dim: Total dimension of input/output
        num_heads: Number of attention heads
        head_dim: Dimension per attention head
        sparse_reg: Whether to use sparsity regularization
        sparsity_threshold: Threshold for sparse attention

    References:
        [1]: You, et al., 2023. https://arxiv.org/abs/2211.10526
    """

    dim: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    sparse_reg: bool = eqx.field(static=True)
    sparsity_threshold: float = eqx.field(static=True)

    qkv: eqx.nn.Linear
    proj: eqx.nn.Linear
    attn_drop: eqx.nn.Dropout
    proj_drop: eqx.nn.Dropout
    dconv: eqx.nn.Conv

    def __init__(
        self,
        dim: int,
        num_heads: int,
        sparse_reg: bool = False,
        *,
        key: PRNGKeyArray,
        sparsity_threshold: float = 0.2,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        res_kernel_size: int = 9,
        **kwargs,
    ):
        self.sparse_reg = sparse_reg
        self.sparsity_threshold = sparsity_threshold
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dim = dim

        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"

        key_qkv, key_proj, key_dconv = jr.split(key, 3)
        self.qkv = eqx.nn.Linear(dim, dim * 3, use_bias=qkv_bias, key=key_qkv)
        self.proj = eqx.nn.Linear(dim, dim, use_bias=proj_bias, key=key_proj)

        self.dconv = eqx.nn.Conv(
            num_spatial_dims=2,
            in_channels=num_heads,
            out_channels=num_heads,
            kernel_size=(res_kernel_size, 1),
            stride=1,
            padding=(res_kernel_size // 2, 0),
            groups=num_heads,
            use_bias=False,
            key=key_dconv,
        )

        self.attn_drop = eqx.nn.Dropout(attn_drop)
        self.proj_drop = eqx.nn.Dropout(proj_drop)

    def __call__(
        self,
        x: Float[Array, "seqlen dim"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "seqlen dim"]:
        key1, key2 = split_for_mode(key, 2, inference=inference)

        qkv = _apply_linear(self.qkv, x, key=key, inference=inference, site=0)
        qkv = rearrange(
            qkv,
            "s (n h d) -> n h s d",
            n=3,
            h=self.num_heads,
            d=self.dim // self.num_heads,
        )
        q, k, v = qkv

        if self.sparse_reg:
            attn = jnp.einsum(
                "hqd,hkd->hqk", q, k, preferred_element_type=jnp.float32
            ) / jnp.sqrt(self.head_dim)
            attn = jax.nn.softmax(attn, axis=-1).astype(x.dtype)
            attn = self.attn_drop(attn, inference=inference, key=key1)
            sparse = jnp.where(attn > self.sparsity_threshold, attn, 0)

        q, k = q.astype(jnp.float32), k.astype(jnp.float32)
        q = q / (l2_norm(q, axis=-1, keepdims=True) + 1e-6)
        k = k / (l2_norm(k, axis=-1, keepdims=True) + 1e-6)
        q, k = q.astype(x.dtype), k.astype(x.dtype)
        dconv_v = self.dconv(v)

        # Upcast to float32 to prevent overflow when accumulating over long sequences.
        attn_kv = jnp.einsum(
            "hqk,hqv->hkv", k.astype(jnp.float32), v.astype(jnp.float32)
        )

        if self.sparse_reg:
            x_out = (
                (sparse @ v)
                + 0.5 * v
                + (1.0 / jnp.pi) * (q.astype(jnp.float32) @ attn_kv)
            )
        else:
            x_out = 0.5 * v + (1.0 / jnp.pi) * (q.astype(jnp.float32) @ attn_kv)

        x = x_out / (l2_norm(x_out, axis=-1, keepdims=True) + 1e-6)
        x = x.astype(v.dtype)
        x += dconv_v

        x = rearrange(x, "h s d -> s (h d)")
        x = _apply_linear(self.proj, x, key=key, inference=inference, site=1)
        x = self.proj_drop(x, inference=inference, key=key2)

        return x


@register_attn()
class RFAttention(eqx.Module):
    """Attention with Tensor Reduction by Summation[1].

    A ReLU Linear Attention mechanism replacing matmuls with global
    summation and element-wise multiplications.

    Attributes:
        dim: Total dimension of the input/output
        num_heads: Number of attention heads
        head_dim: Dimension of each attention head (dim // num_heads)

    References:
        [1]. Yang, J., An, L., & Park, S. I. (2024). ReduceFormer: Attention
            with Tensor Reduction by Summation (No. arXiv:2406.07488). arXiv.
            https://doi.org/10.48550/arXiv.2406.07488
    """

    total_dim: int = eqx.field(static=True)
    kernel_func: Callable = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    qkv: eqx.nn.Conv2d
    aggreg: tuple[eqx.nn.Conv2d, ...]
    proj: SingleConvBlock

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        key: PRNGKeyArray,
        num_heads: int | None = None,
        head_dim: int = 8,
        heads_ratio: float = 1.0,
        scales: Sequence[int] = (5,),
        use_bias: bool = False,
        kernel_func: Callable = jax.nn.relu,
        proj_drop: float = 0.0,
        norm_layer: str | type[eqx.Module] = "groupnorm",
        norm_max_group: int = 32,
        norm_kwargs: dict | None = None,
        eps: float = 1e-15,
        **kwargs,
    ):
        norm_kwargs = {} if norm_kwargs is None else norm_kwargs
        key_qkv, key_aggreg, key_proj = jr.split(key, 3)

        self.kernel_func = kernel_func
        self.eps = eps
        num_heads = num_heads or int(in_channels // head_dim * heads_ratio)
        total_dim = num_heads * head_dim
        self.total_dim = total_dim * (1 + len(scales))

        self.qkv = eqx.nn.Conv2d(
            in_channels=in_channels,
            out_channels=3 * total_dim,
            kernel_size=1,
            padding="SAME",
            use_bias=use_bias,
            key=key_qkv,
        )
        # The first scale keeps ``key_aggreg``, so single-scale modules (the
        # default) initialise as before for a given key.
        aggreg_keys = [key_aggreg] + [
            jr.fold_in(key_aggreg, i) for i in range(1, len(scales))
        ]
        self.aggreg = tuple(
            eqx.nn.Conv2d(
                in_channels=3 * total_dim,
                out_channels=3 * total_dim,
                kernel_size=scale,
                padding="SAME",
                groups=3 * total_dim,
                key=aggreg_key,
                use_bias=use_bias,
            )
            for scale, aggreg_key in zip(scales, aggreg_keys)
        )
        self.proj = SingleConvBlock(
            in_channels=self.total_dim,
            out_channels=out_channels,
            kernel_size=1,
            use_bias=use_bias,
            norm_layer=norm_layer,
            norm_max_group=norm_max_group,
            norm_kwargs=norm_kwargs,
            dropout=proj_drop,
            key=key_proj,
        )

    def __call__(
        self,
        x: Float[Array, "dim height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "dim height width"]:
        qkv_base = self.qkv(x)

        aggregated_qkvs = [op(qkv_base) for op in self.aggreg]
        all_qkvs = [qkv_base] + aggregated_qkvs

        rearranged_qkvs = [
            rearrange(qkv, "(n d) h w -> n d h w", n=3) for qkv in all_qkvs
        ]
        multiscale_qkv = jnp.concatenate(rearranged_qkvs, axis=1)

        q, k, v = multiscale_qkv

        q = self.kernel_func(q)
        k = self.kernel_func(k)

        # Use float32 for summation stability
        k_f32 = k.astype(jnp.float32)
        v_f32 = v.astype(jnp.float32)
        q_f32 = q.astype(jnp.float32)

        sum_k = jnp.sum(k_f32, axis=(-1, -2), keepdims=True)
        sum_v = jnp.sum(v_f32 * sum_k, axis=(-1, -2), keepdims=True)
        sum_kv = jnp.sum(k_f32 * sum_v, axis=(-1, -2), keepdims=True)
        sum_q = jnp.sum(q_f32, axis=0, keepdims=True)

        out = ((q_f32 * sum_kv) / jnp.maximum(sum_q * sum_k, self.eps)).astype(x.dtype)
        out = self.proj(out, inference=inference, key=key)

        return out


@register_attn_block()
class RFAttentionBlock(eqx.Module):
    """ReduceFormer block combining RF attention with an MBConv local branch."""

    residual: bool = eqx.field(static=True)

    context_module: RFAttention
    local_module: MBConv
    ls1: LayerScale | eqx.nn.Identity
    ls2: LayerScale | eqx.nn.Identity
    drop_path1: DropPathAdd
    drop_path2: DropPathAdd

    def __init__(
        self,
        in_channels: int,
        *,
        key,
        head_dim: int = 32,
        heads_ratio: float = 1.0,
        scales: Sequence[int] = (5,),
        rfattn_norm_layer: str | type[eqx.Module] = "groupnorm",
        norm_max_group: int = 32,
        norm_kwargs: dict | None = None,
        expand_ratio: float = 4.0,
        mbconv_norm_layers: tuple = (None, None, "groupnorm"),
        mbconv_act_layers: tuple = ("hard_swish", "hard_swish", None),
        fuse_mbconv: bool = False,
        context_drop: float = 0.0,
        local_drop: float = 0.0,
        drop_path: float | list[float] = 0.0,
        init_values: float | None = None,
        residual: bool = True,
        **kwargs,
    ):
        norm_kwargs = {} if norm_kwargs is None else norm_kwargs
        key_context, key_local = jr.split(key, 2)
        self.residual = residual

        dr1, dr2 = split_drop_path(drop_path)

        self.context_module = RFAttention(
            in_channels=in_channels,
            out_channels=in_channels,
            head_dim=head_dim,
            heads_ratio=heads_ratio,
            scales=scales,
            norm_layer=rfattn_norm_layer,
            norm_max_group=norm_max_group,
            norm_kwargs=norm_kwargs,
            proj_drop=context_drop,
            key=key_context,
        )
        self.local_module = MBConv(
            in_channels=in_channels,
            out_channels=in_channels,
            expand_ratio=expand_ratio,
            norm_layer=mbconv_norm_layers,
            norm_max_group=norm_max_group,
            act_layer=mbconv_act_layers,
            use_bias=(True, True, False),
            fuse=fuse_mbconv,
            dropout=local_drop,
            drop_path=dr1,
            residual=False,
            key=key_local,
        )

        self.ls1 = maybe_layer_scale(in_channels, axis=0, init_values=init_values)
        self.ls2 = maybe_layer_scale(in_channels, axis=0, init_values=init_values)
        self.drop_path1 = DropPathAdd(dr1)
        self.drop_path2 = DropPathAdd(dr2)

    def __call__(
        self,
        x: Float[Array, "dim height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ):
        key_context, key_local, key_dr1, key_dr2 = split_for_mode(
            key, 4, inference=inference
        )

        x1 = self.context_module(x, inference=inference, key=key_context)
        if self.residual:
            x1 = self.drop_path1(x, self.ls1(x1), inference=inference, key=key_dr1)

        # ReduceFormer runs the local MBConv on the context branch's output
        # (NVIDIA/DL4AGX Models/ReduceFormer reduceformer/backbone.py lines
        # 182-185 at 9f7b2910).
        x2 = self.local_module(x1, inference=inference, key=key_local)
        if self.residual:
            x2 = self.drop_path2(x1, self.ls2(x2), inference=inference, key=key_dr2)

        return x2


@register_attn()
class ConvAttention(eqx.Module):
    """Convolutional attention from LowFormer [1].

    A strided depthwise convolution (followed by ``norm_layer``) and a
    pointwise convolution compute queries, keys and values on a downsampled
    map; a transposed convolution brings the attended values back to the
    input resolution. As in the official implementation, a head is
    ``head_dim_mul`` times narrower than ``in_channels / num_heads``, with one
    head per 30 channels of ``in_channels * head_dim_mul``, and each head's
    query, key and value channels are contiguous.

    References:
        [1]: Nottebaum, M., Dunnhofer, M., & Micheloni, C. (2025). LowFormer:
        Hardware Efficient Design for Convolutional Transformer Backbones.
        WACV. https://doi.org/10.48550/arXiv.2409.03460
    """

    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    attention_type: Literal["softmax", "sigmoid"] = eqx.field(static=True)

    qkv: eqx.nn.Sequential
    out_proj: eqx.nn.Conv2d | eqx.nn.Identity
    upsample: eqx.nn.ConvTranspose2d

    def __init__(
        self,
        in_channels: int,
        *,
        key: PRNGKeyArray,
        att_kernel: int = 7,
        att_stride: int = 4,
        head_dim_mul: float = 0.5,
        fuse: bool = True,
        attention_type: Literal["softmax", "sigmoid"] = "softmax",
        norm_layer: str | type[eqx.Module] | None = "groupnorm",
        norm_max_group: int = 32,
        **kwargs,
    ):
        key_qkv1, key_qkv2, key_oproj, key_upsampling = jr.split(key, 4)

        self.attention_type = attention_type
        self.num_heads = max(1, int(in_channels * head_dim_mul // 30))
        self.head_dim = int(in_channels // self.num_heads * head_dim_mul)
        inner_dim = self.head_dim * self.num_heads

        self.qkv = eqx.nn.Sequential(
            [
                SingleConvBlock(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    kernel_size=att_kernel,
                    stride=att_stride,
                    padding=att_kernel // 2,
                    groups=in_channels,
                    use_bias=False,
                    norm_layer=norm_layer,
                    norm_max_group=norm_max_group,
                    act_layer=None,
                    key=key_qkv1,
                ),
                eqx.nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=3 * inner_dim,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    use_bias=False,
                    key=key_qkv2,
                ),
            ]
        )

        kernel_size = 3 if att_stride == 1 else att_stride * 2
        padding = 1 if att_stride == 1 else att_stride // 2
        if fuse:
            self.out_proj = eqx.nn.Identity()
            self.upsample = eqx.nn.ConvTranspose2d(
                inner_dim,
                in_channels,
                kernel_size=kernel_size,
                stride=att_stride,
                padding=padding,
                key=key_upsampling,
            )
        else:
            self.out_proj = eqx.nn.Conv2d(
                inner_dim, in_channels, kernel_size=1, key=key_oproj
            )
            self.upsample = eqx.nn.ConvTranspose2d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                stride=att_stride,
                padding=padding,
                groups=in_channels,
                key=key_upsampling,
            )

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "channels height width"]:
        qkv = self.qkv(x)
        _, h, w = qkv.shape
        q, k, v = rearrange(
            qkv,
            "(h n d) s1 s2 -> n h (s1 s2) d",
            n=3,
            h=self.num_heads,
            d=self.head_dim,
        )

        attn_logits = jnp.matmul(
            q, rearrange(k, "h s d -> h d s"), preferred_element_type=jnp.float32
        )
        attn_logits /= self.head_dim**0.5

        if self.attention_type == "softmax":
            attn = jax.nn.softmax(attn_logits, axis=-1).astype(x.dtype)
        elif self.attention_type == "sigmoid":
            attn = jax.nn.sigmoid(attn_logits).astype(x.dtype)

        v = attn @ v

        out = self.out_proj(rearrange(v, "h (s1 s2) d -> (h d) s1 s2", s1=h, s2=w))
        out = self.upsample(out)

        # An odd input size upsamples one pixel too far.
        return out[:, : x.shape[1], : x.shape[2]]


@register_attn_block()
class LowFormerBlock(eqx.Module):
    """LowFormer stage block [1].

    Three residual branches, as in the official implementation:
    ``ConvAttention`` after a single-group ``GroupNorm``, a pointwise MLP
    (convolution, exact GELU, convolution) after another, and a local
    ``MBConv``. The MBConv is fused below 256 channels when ``fuse_mbconv`` is
    set. ``norm_layer`` (with ``norm_max_group``) is Meristax's stand-in for the
    BatchNorm of the attention's depthwise convolution and of the MBConv.

    References:
        [1]: Nottebaum, M., Dunnhofer, M., & Micheloni, C. (2025). LowFormer:
        Hardware Efficient Design for Convolutional Transformer Backbones.
        WACV. https://doi.org/10.48550/arXiv.2409.03460
    """

    attn_norm: eqx.nn.GroupNorm
    attn: ConvAttention
    mlp_norm: eqx.nn.GroupNorm
    mlp_fc1: eqx.nn.Conv2d
    mlp_act: Callable
    mlp_fc2: eqx.nn.Conv2d
    local: MBConv
    ls1: LayerScale | eqx.nn.Identity
    ls2: LayerScale | eqx.nn.Identity
    ls3: LayerScale | eqx.nn.Identity
    drop_path1: DropPathAdd
    drop_path2: DropPathAdd
    drop_path3: DropPathAdd

    def __init__(
        self,
        dim: int,
        *,
        key: PRNGKeyArray,
        att_stride: int = 1,
        mlp_ratio: float = 4.0,
        expand_ratio: float = 4.0,
        attention_type: Literal["softmax", "sigmoid"] = "softmax",
        fuse_attention: bool = True,
        fuse_mbconv: bool = True,
        drop_path: float = 0.0,
        act_layer: str | Callable = "hard_swish",
        mlp_act_layer: str | Callable = "exactgelu",
        norm_layer: str | type[eqx.Module] = "groupnorm",
        norm_max_group: int = 32,
        init_values: float | None = None,
        eps: float = 1e-5,
        **kwargs,
    ):
        key_attn, key_fc1, key_fc2, key_local = jr.split(key, 4)
        hidden_dim = int(dim * mlp_ratio)

        self.attn_norm = eqx.nn.GroupNorm(1, dim, eps=eps)
        self.attn = ConvAttention(
            in_channels=dim,
            att_kernel=5 if att_stride > 1 else 3,
            att_stride=att_stride,
            fuse=fuse_attention,
            attention_type=attention_type,
            norm_layer=norm_layer,
            norm_max_group=norm_max_group,
            key=key_attn,
        )
        self.mlp_norm = eqx.nn.GroupNorm(1, dim, eps=eps)
        self.mlp_fc1 = eqx.nn.Conv2d(dim, hidden_dim, kernel_size=1, key=key_fc1)
        self.mlp_act = get_act(mlp_act_layer)
        self.mlp_fc2 = eqx.nn.Conv2d(hidden_dim, dim, kernel_size=1, key=key_fc2)

        fused = fuse_mbconv and dim < 256
        self.local = MBConv(
            in_channels=dim,
            out_channels=dim,
            expand_ratio=expand_ratio,
            # A fused MBConv normalizes both its convolutions; an unfused one
            # only its last.
            norm_layer=(norm_layer, None, norm_layer)
            if fused
            else (None, None, norm_layer),
            norm_max_group=norm_max_group,
            act_layer=(act_layer, act_layer, None),
            use_bias=(True, True, False),
            fuse=fused,
            fuse_threshold=None,
            key=key_local,
        )

        self.ls1 = maybe_layer_scale(dim, axis=0, init_values=init_values)
        self.ls2 = maybe_layer_scale(dim, axis=0, init_values=init_values)
        self.ls3 = maybe_layer_scale(dim, axis=0, init_values=init_values)
        self.drop_path1 = DropPathAdd(drop_path)
        self.drop_path2 = DropPathAdd(drop_path)
        self.drop_path3 = DropPathAdd(drop_path)

    def __call__(
        self,
        x: Float[Array, "dim height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "dim height width"]:
        key_attn, key_local, key_dr1, key_dr2, key_dr3 = split_for_mode(
            key, 5, inference=inference
        )

        attn = self.attn(self.attn_norm(x), inference=inference, key=key_attn)
        x = self.drop_path1(x, self.ls1(attn), inference=inference, key=key_dr1)

        mlp = self.mlp_fc2(self.mlp_act(self.mlp_fc1(self.mlp_norm(x))))
        x = self.drop_path2(x, self.ls2(mlp), inference=inference, key=key_dr2)

        local = self.local(x, inference=inference, key=key_local)
        return self.drop_path3(x, self.ls3(local), inference=inference, key=key_dr3)


_ATTN_REGISTRY["mamba2mixer"] = Mamba2Mixer
