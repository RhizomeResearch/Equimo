"""Tests for meristax.vision.layers.posemb."""

import math
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from meristax.core.layers.rotary import apply_rotary
from meristax.core.paths import computed_value_settings
from meristax.vision.layers.posemb import (
    CompositeVisionRoPE,
    DinoRoPE,
    LearnedPosEmbed,
    PosCNN,
    PosCNN2D,
    PosEmbMLPSwinv1D,
    PosEmbMLPSwinv2D,
    RoPE,
    VisionRoPE,
    dense_fourier_encoding,
    fourier_encoding,
    get_posemb,
    sine_coordinates,
    sine_position_encoding,
)

# Shared fixtures

KEY = jr.PRNGKey(0)
DIM = 64
NUM_HEADS = 4
H, W = 8, 8
SEQLEN = H * W  # 64
DATA = Path(__file__).parents[1] / "data"


def _factor_arrays(factors):
    return factors.sin, factors.cos


def _torch_cubic(distance, a):
    distance = np.abs(distance)
    near = ((a + 2) * distance - (a + 3)) * distance**2 + 1
    far = ((a * distance - 5 * a) * distance + 8 * a) * distance - 4 * a
    return np.where(distance < 1, near, np.where(distance < 2, far, 0.0))


def _torch_interpolate_matrix(old, new, *, mode, antialias, offset):
    """(new, old) weights of ``F.interpolate(align_corners=False)`` on one axis.

    Written from PyTorch's CPU kernels: ``scale_factor=(new + offset) / old``
    (or ``size=new`` without an offset); the plain bicubic kernel (A=-0.75)
    reads clamped indices; plain bilinear clamps the source position at 0;
    the antialiased filters (bicubic A=-0.5, triangle) widen by the downscale
    factor and renormalize over in-bounds taps; and the bilinear and
    antialiased kernels copy an axis whose size does not change.
    """
    weights = np.zeros((new, old))
    if new == old and (antialias or mode == "bilinear"):
        return np.eye(old)
    inv_scale = old / (new + offset)
    for i in range(new):
        if antialias:
            support_scale = max(inv_scale, 1.0)
            radius = (2.0 if mode == "bicubic" else 1.0) * support_scale
            center = (i + 0.5) * inv_scale
            lo = max(int(center - radius + 0.5), 0)
            hi = min(int(center + radius + 0.5), old)
            taps = np.arange(lo, hi)
            x = (taps + 0.5 - center) / support_scale
            w = (
                _torch_cubic(x, -0.5)
                if mode == "bicubic"
                else np.maximum(0.0, 1.0 - np.abs(x))
            )
            weights[i, taps] += w / w.sum()
        elif mode == "bicubic":
            source = (i + 0.5) * inv_scale - 0.5
            base = math.floor(source)
            for tap in range(base - 1, base + 3):
                weights[i, min(max(tap, 0), old - 1)] += _torch_cubic(
                    source - tap, -0.75
                )
        else:
            source = max((i + 0.5) * inv_scale - 0.5, 0.0)
            base = math.floor(source)
            upper = min(base + 1, old - 1)
            fraction = source - base
            weights[i, base] += 1.0 - fraction
            weights[i, upper] += fraction
    return weights


# LearnedPosEmbed


class TestLearnedPosEmbed:
    def _make(self, num_patches=64, dim=DIM, embed_size=8, **kwargs):
        options = {
            "num_prefix_tokens": 0,
            "num_embedded_prefix_tokens": 0,
            "global_pos_embed_cls": False,
            "global_pos_embed_reg": False,
        }
        options.update(kwargs)
        return LearnedPosEmbed(
            weight=jr.normal(KEY, (num_patches, dim)),
            dim=dim,
            embed_size=embed_size,
            **options,
        )

    @pytest.mark.parametrize("dtype", (jnp.float32, jnp.bfloat16))
    def test_patch_only_table_is_added_to_the_tokens(self, dtype):
        pe = self._make()
        x = jr.normal(KEY, (SEQLEN, DIM)).astype(dtype)
        out = pe(x, cls_token=None, reg_tokens=None, dynamic_img_size=False)
        assert out.shape == (SEQLEN, DIM)
        assert jnp.all(jnp.isfinite(out))

    def test_class_token_is_prepended(self):
        pe = self._make(num_prefix_tokens=1)
        x = jr.normal(KEY, (SEQLEN, DIM))
        cls = jr.normal(KEY, (1, DIM))
        out = pe(x, cls_token=cls, reg_tokens=None, dynamic_img_size=False)
        assert out.shape == (SEQLEN + 1, DIM)

    @pytest.mark.parametrize(("side", "tokens"), [(H, SEQLEN), (4, 16)])
    def test_dynamic_img_size_flattens_and_resamples_spatial_input(self, side, tokens):
        pe = self._make(num_patches=64, embed_size=8)
        x = jr.normal(KEY, (DIM, side, side))
        out = pe(x, cls_token=None, reg_tokens=None, dynamic_img_size=True)
        assert out.shape == (tokens, DIM)

    def test_channel_mismatch_raises(self):
        pe = self._make()
        x = jr.normal(KEY, (DIM + 4, H, W))
        with pytest.raises(ValueError, match="Channel dim mismatch"):
            pe(x, cls_token=None, reg_tokens=None, dynamic_img_size=True)

    def test_reg_without_cls_raises(self):
        pe = self._make(global_pos_embed_cls=True)
        x = jr.normal(KEY, (SEQLEN, DIM))
        reg = jr.normal(KEY, (2, DIM))
        with pytest.raises(ValueError, match="reg_tokens without cls_token"):
            pe(x, cls_token=None, reg_tokens=reg, dynamic_img_size=False)

    def test_resample_returns_table_unchanged_at_native_size(self):
        pe = self._make(num_patches=64, embed_size=8)
        resampled = pe.resample(new_size=(8, 8), old_size=(8, 8))
        np.testing.assert_array_equal(resampled, pe.weight)

    @pytest.mark.parametrize(
        ("mode", "antialias", "offset"),
        [
            ("bicubic", False, 0.0),  # Hugging Face SigLIP, ViT-5
            ("bicubic", False, 0.1),  # DINOv2 without registers
            ("bicubic", True, 0.0),  # timm, DINOv2 with registers
            ("bilinear", True, 0.0),  # TIPS
            ("bilinear", False, 0.0),
            ("bicubic", True, 0.1),
            ("bilinear", False, 0.1),
        ],
    )
    # From the 6x4 table: shrink one axis while growing the other, keep one axis,
    # or keep both (where only an offset changes the table).
    @pytest.mark.parametrize("new_size", [(5, 11), (12, 3), (6, 11), (6, 4)])
    def test_resample_matches_torch_interpolate(
        self, mode, antialias, offset, new_size
    ):
        old_h, old_w = 6, 4
        pe = LearnedPosEmbed(
            weight=jr.normal(KEY, (1 + old_h * old_w, 3)),
            dim=3,
            embed_size=old_h,
            num_prefix_tokens=1,
            num_embedded_prefix_tokens=1,
            global_pos_embed_cls=True,
            global_pos_embed_reg=False,
            antialias=antialias,
            interpolation=mode,
            interpolate_offset=offset,
        )
        grid = np.asarray(pe.weight[1:], np.float64).reshape(old_h, old_w, 3)
        rows = _torch_interpolate_matrix(
            old_h, new_size[0], mode=mode, antialias=antialias, offset=offset
        )
        columns = _torch_interpolate_matrix(
            old_w, new_size[1], mode=mode, antialias=antialias, offset=offset
        )
        expected = np.einsum("ip,jq,pqd->ijd", rows, columns, grid)

        resampled = pe.resample(new_size=new_size, old_size=(old_h, old_w))

        np.testing.assert_array_equal(resampled[0], pe.weight[0])
        np.testing.assert_allclose(
            resampled[1:], expected.reshape(-1, 3), rtol=1e-5, atol=1e-5
        )

    def test_resample_computes_in_float32_and_keeps_table_dtype(self):
        pe = self._make()
        low = eqx.tree_at(lambda m: m.weight, pe, pe.weight.astype(jnp.bfloat16))
        widened = eqx.tree_at(lambda m: m.weight, pe, low.weight.astype(jnp.float32))

        resampled = low.resample(new_size=(5, 7), old_size=(8, 8))

        assert resampled.dtype == jnp.bfloat16
        np.testing.assert_array_equal(
            resampled,
            widened.resample(new_size=(5, 7), old_size=(8, 8)).astype(jnp.bfloat16),
        )

    @pytest.mark.parametrize(
        ("options", "match"),
        [
            ({"interpolation": "nearest"}, "interpolation"),
            ({"interpolate_offset": 1.0}, "interpolate_offset"),
            ({"interpolate_offset": -0.1}, "interpolate_offset"),
        ],
    )
    def test_rejects_unsupported_interpolation_options(self, options, match):
        with pytest.raises(ValueError, match=match):
            self._make(**options)


# PosEmbMLPSwinv1D


class TestPosEmbMLPSwinv1D:
    @pytest.mark.parametrize(
        ("rank", "table_shape"), [(1, (SEQLEN, 1)), (2, (2, H, W))]
    )
    def test_adds_a_finite_bias_from_the_coordinate_table(self, rank, table_shape):
        layer = PosEmbMLPSwinv1D(DIM, rank=rank, seq_len=SEQLEN, key=KEY)
        assert layer.relative_coords_table.shape == table_shape
        x = jr.normal(KEY, (SEQLEN, DIM))
        out = layer(x)
        assert out.shape == (SEQLEN, DIM)
        assert jnp.all(jnp.isfinite(out))
        assert not jnp.allclose(out, x)

    def test_rank_two_table_gives_each_token_its_row_then_column(self):
        # NVlabs/FasterViT faster_vit.py lines 355-362 at 22154cc stack
        # torch.meshgrid([h, w]) ("ij") and centre each axis on half its side.
        layer = PosEmbMLPSwinv1D(DIM, rank=2, seq_len=SEQLEN, key=KEY)
        centred = (np.arange(H) - H // 2) / (H // 2)

        rows, cols = layer.relative_coords_table

        np.testing.assert_array_equal(rows, np.repeat(centred[:, None], W, 1))
        np.testing.assert_array_equal(cols, np.repeat(centred[None, :], H, 0))

    def test_bfloat16_input_finite(self):
        """pos_emb is cast to input dtype before addition."""
        layer = PosEmbMLPSwinv1D(DIM, rank=1, seq_len=SEQLEN, key=KEY)
        out = layer(jr.normal(KEY, (SEQLEN, DIM)).astype(jnp.bfloat16))
        assert out.dtype == jnp.bfloat16
        assert jnp.all(jnp.isfinite(out))


# PosEmbMLPSwinv2D


class TestPosEmbMLPSwinv2D:
    WINDOW = 4 * 4

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            # A zero pretrained window falls back to normalizing by the window.
            {"pretrained_window_size": (0, 0)},
            {"no_log": True},
        ],
        ids=["default", "no_pretrained_window", "no_log"],
    )
    def test_adds_a_finite_relative_position_bias(self, kwargs):
        options = {"pretrained_window_size": (4, 4), **kwargs}
        layer = PosEmbMLPSwinv2D(
            window_size=(4, 4), num_heads=NUM_HEADS, seq_len=16, key=KEY, **options
        )
        assert layer.relative_position_index.shape == (self.WINDOW, self.WINDOW)
        x = jr.normal(KEY, (NUM_HEADS, self.WINDOW, self.WINDOW))
        out = layer(x, local_window_size=self.WINDOW)
        assert out.shape == x.shape
        assert jnp.all(jnp.isfinite(out))

    @pytest.mark.parametrize(
        ("pretrained_window_size", "no_log", "scale"),
        [((3, 3), True, 2), ((5, 5), True, 4), ((0, 0), True, 2), ((3, 3), False, 2)],
    )
    def test_coordinates_are_offsets_over_window_minus_one(
        self, pretrained_window_size, no_log, scale
    ):
        # Swin-V2 normalization as in NVlabs/FasterViT faster_vit.py lines
        # 226-240 at 22154cc: offsets -(w - 1)..(w - 1) divided by
        # (pretrained_w - 1), or by (w - 1) without a pretrained window, then
        # optionally log-spaced as sign(8c) * log2(8|c| + 1) / log2(8).
        layer = PosEmbMLPSwinv2D(
            (3, 3), pretrained_window_size, NUM_HEADS, 9, no_log=no_log, key=KEY
        )
        offsets = np.arange(-2, 3) / scale
        if not no_log:
            offsets = np.sign(offsets) * np.log2(8 * np.abs(offsets) + 1) / 3

        table = np.asarray(layer.relative_coords_table)

        assert table.shape == (1, 5, 5, 2)
        for axis in range(2):
            np.testing.assert_allclose(np.unique(table[..., axis]), offsets, rtol=1e-6)

    def test_bias_of_each_query_key_pair_comes_from_their_row_and_column_offsets(self):
        # Reference lines 241-251 and 277-292: head 0 reads the row offset and
        # head 1 the column offset of query minus key (raster tokens), and the
        # bias is 16 * sigmoid(cpb_mlp(offset / (w - 1))).
        side = 3
        layer = PosEmbMLPSwinv2D(
            (side, side), (side, side), 2, side**2, no_log=True, key=KEY
        )
        layer = eqx.tree_at(
            lambda p: p.cpb_mlp, layer, eqx.nn.Sequential([eqx.nn.Identity()])
        )
        rows, cols = np.divmod(np.arange(side**2), side)
        offsets = np.stack(
            [rows[:, None] - rows[None, :], cols[:, None] - cols[None, :]]
        ) / (side - 1)

        bias = layer(jnp.zeros((2, side**2, side**2)), local_window_size=side**2)

        np.testing.assert_allclose(bias, 16 / (1 + np.exp(-offsets)), rtol=1e-6)

    def test_bfloat16_input_finite(self):
        """bias is cast to input dtype before addition."""
        layer = PosEmbMLPSwinv2D((4, 4), (4, 4), NUM_HEADS, 16, key=KEY)
        x = jr.normal(KEY, (NUM_HEADS, self.WINDOW, self.WINDOW)).astype(jnp.bfloat16)
        out = layer(x, local_window_size=self.WINDOW)
        assert out.dtype == jnp.bfloat16
        assert jnp.all(jnp.isfinite(out))


class _KeyedNoise(eqx.Module):
    """Linear layer that adds key-dependent noise outside inference."""

    linear: eqx.nn.Linear
    _needs_key = True

    def __call__(self, x, *, key=None, inference=None):
        y = self.linear(x)
        if inference is True or key is None:
            return y
        return y + jr.normal(key, y.shape, y.dtype)


@pytest.mark.parametrize(
    "layer, x, extra",
    (
        (
            PosEmbMLPSwinv1D(DIM, rank=1, seq_len=SEQLEN, key=KEY),
            jr.normal(KEY, (SEQLEN, DIM)),
            (),
        ),
        (
            PosEmbMLPSwinv1D(DIM, rank=2, seq_len=SEQLEN, key=KEY),
            jr.normal(KEY, (SEQLEN, DIM)),
            (),
        ),
        (
            PosEmbMLPSwinv2D((4, 4), (4, 4), NUM_HEADS, 16, key=KEY),
            jr.normal(KEY, (NUM_HEADS, 16, 16)),
            (16,),
        ),
    ),
    ids=("v1-rank1", "v1-rank2", "v2"),
)
def test_position_bias_mlp_passes_key_and_mode_to_replaced_layers(layer, x, extra):
    noisy = eqx.tree_at(
        lambda module: (module.cpb_mlp.layers[0], module.cpb_mlp.layers[2]),
        layer,
        (_KeyedNoise(layer.cpb_mlp.layers[0]), _KeyedNoise(layer.cpb_mlp.layers[2])),
    )

    first = noisy(x, *extra, key=jr.PRNGKey(1), inference=False)

    assert not jnp.allclose(first, layer(x, *extra))
    assert not jnp.allclose(first, noisy(x, *extra, key=jr.PRNGKey(2), inference=False))
    assert jnp.array_equal(first, noisy(x, *extra, key=jr.PRNGKey(1), inference=False))
    evaluated = noisy(x, *extra, key=jr.PRNGKey(1), inference=True)
    assert jnp.allclose(evaluated, layer(x, *extra), rtol=1e-6, atol=1e-6)


# RoPE


class TestRoPE:
    @pytest.mark.parametrize("shape", [(SEQLEN, DIM), (H, W, DIM)], ids=["1d", "2d"])
    def test_rotates_the_input(self, shape):
        rope = RoPE(shape=shape)
        x = jr.normal(KEY, shape)
        out = rope(x)
        assert out.shape == shape
        assert jnp.all(jnp.isfinite(out))
        assert not jnp.allclose(out, x)

    @pytest.mark.parametrize(
        "dtype", (jnp.bfloat16, jnp.float16), ids=("bfloat16", "float16")
    )
    def test_dtype_preserved(self, dtype):
        rope = RoPE(shape=(SEQLEN, DIM))
        rope = jax.tree_util.tree_map(
            lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf,
            rope,
        )
        x = jr.normal(KEY, (SEQLEN, DIM)).astype(dtype)
        out = rope(x)
        assert out.dtype == dtype
        assert jnp.all(jnp.isfinite(out))

    def test_rotations_shape(self):
        rope = RoPE(shape=(H, W, DIM))
        # angles: concat of len(channel_dims) tensors of shape (H, W, k_max) → (H, W, 2*k_max)
        # rotations: stack(re, im) → (H, W, 2*k_max, 2)
        k_max = DIM // (2 * 2)  # feature_dim // (2 * num_channel_dims)
        assert rope.rotations.shape == (H, W, 2 * k_max, 2)

    def test_feature_dim_not_divisible_raises(self):
        with pytest.raises(ValueError, match="divisible"):
            # shape (4, 5) → k_max = 5 // (2*1) = 2, but 5 % 2 != 0
            RoPE(shape=(4, 5))


# DinoRoPE


class TestDinoRoPE:
    def _make(self, **kwargs):
        return DinoRoPE(DIM, num_heads=NUM_HEADS, **kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"base": None, "min_period": 1.0, "max_period": 100.0},
            {"normalize_coords": "min"},
            {"normalize_coords": "max"},
            {"normalize_coords": "separate"},
        ],
        ids=["base", "periods", "min", "max", "separate"],
    )
    def test_factors_are_bounded_per_head(self, kwargs):
        rope = self._make(**kwargs)
        d_head = DIM // NUM_HEADS
        assert rope.periods.shape == (d_head // 4,)
        sin, cos = _factor_arrays(rope.get_factors(H=H, W=W, key=KEY, inference=True))
        assert sin.shape == cos.shape == (H * W, d_head)
        assert jnp.all(jnp.abs(sin) <= 1.0 + 1e-5)
        assert jnp.all(jnp.abs(cos) <= 1.0 + 1e-5)

    def test_inference_ignores_the_key_and_needs_none(self):
        """No augmentations in inference; output must be key-independent."""
        rope = self._make(shift_coords=0.1, jitter_coords=1.5, rescale_coords=1.5)
        sin, cos = _factor_arrays(rope.get_factors(H=H, W=W, inference=True))
        for key in (jr.PRNGKey(1), jr.PRNGKey(2)):
            keyed_sin, keyed_cos = _factor_arrays(
                rope.get_factors(H=H, W=W, key=key, inference=True)
            )
            assert jnp.array_equal(keyed_sin, sin)
            assert jnp.array_equal(keyed_cos, cos)

    def test_training_without_key_raises(self):
        rope = self._make(shift_coords=0.5)
        with pytest.raises(ValueError, match="PRNG key is required"):
            rope.get_factors(H=H, W=W, inference=False)

    @pytest.mark.parametrize(
        "augmentation",
        [{"shift_coords": 0.5}, {"jitter_coords": 2.0}, {"rescale_coords": 2.0}],
        ids=["shift", "jitter", "rescale"],
    )
    def test_training_augmentations_depend_on_the_key(self, augmentation):
        rope = self._make(**augmentation)
        sin1, _ = _factor_arrays(
            rope.get_factors(H=H, W=W, key=jr.PRNGKey(10), inference=False)
        )
        sin2, _ = _factor_arrays(
            rope.get_factors(H=H, W=W, key=jr.PRNGKey(20), inference=False)
        )
        assert not jnp.allclose(sin1, sin2)

    @pytest.mark.parametrize(
        ("args", "kwargs", "match"),
        [
            ((65,), {"num_heads": 4}, "4 \\* num_heads"),
            (
                (DIM,),
                {
                    "num_heads": NUM_HEADS,
                    "base": 100.0,
                    "min_period": 1.0,
                    "max_period": 10.0,
                },
                "mutually exclusive",
            ),
            ((DIM,), {"num_heads": NUM_HEADS, "base": None}, "mutually exclusive"),
            (
                (DIM,),
                {"num_heads": NUM_HEADS, "normalize_coords": "invalid"},
                "Unknown normalize_coords",
            ),
        ],
        ids=["indivisible_dim", "base_and_periods", "no_frequencies", "normalize"],
    )
    def test_rejects_invalid_configuration(self, args, kwargs, match):
        with pytest.raises(ValueError, match=match):
            DinoRoPE(*args, **kwargs)


# VisionRoPE


class TestVisionRoPE:
    """Tests for the unified VisionRoPE module."""

    def _make_period(self, **kwargs):
        defaults = {"strategy": "period", "dim": DIM, "num_heads": NUM_HEADS}
        defaults.update(kwargs)
        return VisionRoPE(**defaults)

    def _make_mode(self, **kwargs):
        defaults = {"strategy": "mode", "dim": DIM // 2}
        defaults.update(kwargs)
        return VisionRoPE(**defaults)

    # -- strategy="period" ----------------------------------------------------

    @pytest.mark.parametrize("normalize_coords", ["min", "max", "separate"])
    @pytest.mark.parametrize("grid", [(H, W), (4, 16)], ids=["square", "wide"])
    def test_period_factors_are_bounded_per_head(self, normalize_coords, grid):
        rope = self._make_period(normalize_coords=normalize_coords)
        d_head = DIM // NUM_HEADS
        assert rope.freqs.shape == (d_head // 4,)
        height, width = grid
        sin, cos = _factor_arrays(
            rope.get_factors(H=height, W=width, key=KEY, inference=True)
        )
        assert sin.shape == cos.shape == (height * width, d_head)
        assert jnp.all(jnp.abs(sin) <= 1.0 + 1e-5)
        assert jnp.all(jnp.abs(cos) <= 1.0 + 1e-5)

    def test_period_call_uses_split_half_layout(self):
        rope = self._make_period()
        factors = rope.get_factors(H=H, W=W, key=KEY, inference=True)
        x = jr.normal(KEY, (H * W, NUM_HEADS, DIM // NUM_HEADS))
        half = x.shape[-1] // 2
        rotated = jnp.concatenate((-x[..., half:], x[..., :half]), axis=-1)
        expected = x * factors.cos[:, None] + rotated * factors.sin[:, None]

        assert factors.layout == "split_half"
        assert jnp.allclose(rope(x, key=KEY, inference=True), expected)

    def test_period_deterministic_in_inference(self):
        rope = self._make_period(
            shift_coords=0.1, jitter_coords=1.5, rescale_coords=1.5
        )
        sin1, cos1 = _factor_arrays(
            rope.get_factors(H=H, W=W, key=jr.PRNGKey(1), inference=True)
        )
        sin2, cos2 = _factor_arrays(
            rope.get_factors(H=H, W=W, key=jr.PRNGKey(2), inference=True)
        )
        assert jnp.allclose(sin1, sin2)
        assert jnp.allclose(cos1, cos2)

    @pytest.mark.parametrize(
        "augmentation",
        [{"shift_coords": 0.5}, {"jitter_coords": 2.0}, {"rescale_coords": 2.0}],
        ids=["shift", "jitter", "rescale"],
    )
    def test_period_training_augmentations_depend_on_the_key(self, augmentation):
        rope = self._make_period(**augmentation)
        sin1, _ = _factor_arrays(
            rope.get_factors(H=H, W=W, key=jr.PRNGKey(10), inference=False)
        )
        sin2, _ = _factor_arrays(
            rope.get_factors(H=H, W=W, key=jr.PRNGKey(20), inference=False)
        )
        assert not jnp.allclose(sin1, sin2)

    def test_period_training_requires_key(self):
        rope = self._make_period()
        with pytest.raises(ValueError, match="PRNG key is required"):
            rope.get_factors(H=H, W=W, key=None, inference=False)

    # -- strategy="mode" ------------------------------------------------------

    @pytest.mark.parametrize("grid", [(H, W), (4, 16)], ids=["square", "wide"])
    def test_mode_factors_concatenate_both_axes(self, grid):
        dim = 32
        rope = self._make_mode(dim=dim)
        height, width = grid
        sin, cos = _factor_arrays(rope.get_factors(H=height, W=width))
        # Height and width frequencies are concatenated.
        assert sin.shape == cos.shape == (height * width, 2 * dim)
        assert jnp.all(jnp.abs(sin) <= 1.0 + 1e-5)
        assert jnp.all(jnp.abs(cos) <= 1.0 + 1e-5)

    def test_mode_call_uses_interleaved_layout(self):
        dim = 32
        rope = self._make_mode(dim=dim)
        factors = rope.get_factors(H=H, W=W)
        x = jr.normal(KEY, (H * W, NUM_HEADS, 2 * dim))
        pairs = x.reshape(*x.shape[:-1], -1, 2)
        rotated = jnp.stack((-pairs[..., 1], pairs[..., 0]), axis=-1).reshape(x.shape)
        expected = x * factors.cos[:, None] + rotated * factors.sin[:, None]

        assert factors.layout == "interleaved"
        assert jnp.allclose(rope(x), expected)

    @pytest.mark.parametrize(
        ("kwargs", "num_freqs"),
        [
            ({"dim": 32, "freqs_for": "lang"}, 16),
            ({"dim": 32, "freqs_for": "pixel"}, 16),
            ({"freqs_for": "constant", "num_freqs": 7}, 7),
            ({"custom_freqs": jnp.array([1.0, 2.0, 3.0, 4.0])}, 4),
        ],
        ids=["lang", "pixel", "constant", "custom"],
    )
    def test_mode_frequency_families(self, kwargs, num_freqs):
        rope = VisionRoPE(strategy="mode", **kwargs)
        assert rope.freqs.shape == (num_freqs,)
        sin, _ = _factor_arrays(rope.get_factors(H=H, W=W))
        # Each frequency is repeated for its pair, per axis.
        assert sin.shape == (H * W, 4 * num_freqs)
        assert jnp.all(jnp.isfinite(sin))

    def test_mode_pt_seq_len_scaling(self):
        """Different pt_seq_len should produce different embeddings."""
        rope_a = self._make_mode(pt_seq_len=14)
        rope_b = self._make_mode(pt_seq_len=28)
        sin_a, _ = _factor_arrays(rope_a.get_factors(H=H, W=W))
        sin_b, _ = _factor_arrays(rope_b.get_factors(H=H, W=W))
        assert not jnp.allclose(sin_a, sin_b)

    def test_mode_matches_the_official_vit5_interleaved_reference(self):
        reference = np.load(DATA / "vit5_rope_reference.npz")
        rope = VisionRoPE(
            strategy="mode",
            dim=int(reference["dim"]),
            pt_seq_len=int(reference["pt_seq_len"]),
            theta=float(reference["theta"]),
        )

        factors = rope.get_factors(
            H=int(reference["height"]),
            W=int(reference["width"]),
        )
        output = apply_rotary(
            jnp.asarray(reference["x"]),
            factors,
            sequence_axis=-3,
        )

        assert factors.layout == "interleaved"
        np.testing.assert_allclose(np.asarray(factors.sin), reference["sin"], atol=1e-6)
        np.testing.assert_allclose(np.asarray(factors.cos), reference["cos"], atol=1e-6)
        np.testing.assert_allclose(np.asarray(output), reference["output"], atol=1e-6)

    # -- validation errors ---------------------------------------------------

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"strategy": "unknown", "dim": DIM}, "Unknown strategy"),
            (
                {"strategy": "period", "num_heads": NUM_HEADS},
                "requires `dim` and `num_heads`",
            ),
            ({"strategy": "period", "dim": DIM}, "requires `dim` and `num_heads`"),
            ({"strategy": "period", "dim": 65, "num_heads": 4}, "4 \\* num_heads"),
            (
                {
                    "strategy": "period",
                    "dim": DIM,
                    "num_heads": NUM_HEADS,
                    "base": 100.0,
                    "min_period": 1.0,
                    "max_period": 10.0,
                },
                "Exactly one of",
            ),
            (
                {
                    "strategy": "period",
                    "dim": DIM,
                    "num_heads": NUM_HEADS,
                    "base": None,
                },
                "Exactly one of",
            ),
            ({"strategy": "mode", "freqs_for": "lang"}, "requires `dim`"),
            ({"strategy": "mode", "freqs_for": "pixel"}, "requires `dim`"),
            (
                {"strategy": "mode", "dim": DIM, "freqs_for": "invalid"},
                "Unknown modality",
            ),
        ],
        ids=[
            "strategy",
            "period_without_dim",
            "period_without_heads",
            "period_indivisible_dim",
            "period_base_and_periods",
            "period_no_frequencies",
            "lang_without_dim",
            "pixel_without_dim",
            "modality",
        ],
    )
    def test_rejects_invalid_configuration(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            VisionRoPE(**kwargs)

    # -- parity with DinoRoPE -----------------------------------------------

    @pytest.mark.parametrize(
        ("config", "inference"),
        [
            ({"base": 100.0}, True),
            # Augmented outputs must also match for the same key.
            ({"shift_coords": 0.5, "jitter_coords": 2.0, "rescale_coords": 1.5}, False),
            ({"base": None, "min_period": 1.0, "max_period": 100.0}, True),
        ],
        ids=["base", "augmented_training", "periods"],
    )
    def test_period_matches_dinorope(self, config, inference):
        """VisionRoPE(strategy='period') must match DinoRoPE for the same config."""
        dino = DinoRoPE(DIM, num_heads=NUM_HEADS, **config)
        vision = self._make_period(**config)
        key = jr.PRNGKey(42)

        sin_d, cos_d = _factor_arrays(
            dino.get_factors(H=H, W=W, key=key, inference=inference)
        )
        sin_v, cos_v = _factor_arrays(
            vision.get_factors(H=H, W=W, key=key, inference=inference)
        )
        assert jnp.allclose(sin_d, sin_v, atol=1e-6)
        assert jnp.allclose(cos_d, cos_v, atol=1e-6)

    @pytest.mark.parametrize("strategy", ["period", "mode"])
    def test_dtype_propagated(self, strategy):
        if strategy == "period":
            rope = self._make_period(dtype=jnp.bfloat16)
            factors = rope.get_factors(H=H, W=W, key=KEY, inference=True)
        else:
            factors = self._make_mode(dtype=jnp.bfloat16).get_factors(H=H, W=W)
        sin, cos = _factor_arrays(factors)
        assert sin.dtype == jnp.bfloat16
        assert cos.dtype == jnp.bfloat16


def test_width_first_factors_exchange_the_grid_axes():
    rope = VisionRoPE(
        "mode", dim=16, num_heads=2, freqs_for="lang", theta=10000, pt_seq_len=2
    )
    factors = rope.width_first_factors(3)
    original = rope.get_factors(H=3, W=3)
    assert jnp.array_equal(factors.sin[0 * 3 + 1], original.sin[1 * 3 + 0])
    assert jnp.array_equal(factors.cos[2 * 3 + 1], original.cos[1 * 3 + 2])
    assert factors.layout == original.layout


# PosCNN


class TestPosCNN:
    def test_stride_one_keeps_the_token_grid(self):
        layer = PosCNN(DIM, DIM, key=KEY, s=1)
        out = layer(jr.normal(KEY, (SEQLEN, DIM)))
        assert out.shape == (SEQLEN, DIM)
        assert jnp.all(jnp.isfinite(out))

    def test_no_residual_when_stride2(self):
        """stride > 1 returns only the projection (no residual)."""
        layer = PosCNN(DIM, DIM, key=KEY, s=2)
        # With stride=2, spatial dims halve: H/2 * W/2 = 16 tokens
        assert layer(jr.normal(KEY, (SEQLEN, DIM))).shape == (SEQLEN // 4, DIM)

    def test_non_square_seqlen_raises(self):
        layer = PosCNN(DIM, DIM, key=KEY)
        x = jr.normal(KEY, (15, DIM))  # 15 is not a perfect square
        with pytest.raises(ValueError, match="perfect square"):
            layer(x)

    def test_bfloat16_input_finite(self):
        layer = PosCNN(DIM, DIM, key=KEY)
        dtype = jnp.bfloat16
        layer = jax.tree_util.tree_map(
            lambda leaf: leaf.astype(dtype) if eqx.is_inexact_array(leaf) else leaf,
            layer,
        )
        x = jr.normal(KEY, (SEQLEN, DIM)).astype(dtype)
        assert jnp.all(jnp.isfinite(layer(x)))


# PosCNN2D


class TestPosCNN2D:
    @pytest.mark.parametrize("norm_layer", ["default", None])
    def test_adds_the_convolutional_encoding(self, norm_layer):
        kwargs = {} if norm_layer == "default" else {"norm_layer": norm_layer}
        layer = PosCNN2D(DIM, key=KEY, **kwargs)
        x = jr.normal(KEY, (DIM, H, W))
        out = layer(x, key=KEY, inference=True)
        assert out.shape == (DIM, H, W)
        assert jnp.all(jnp.isfinite(out))
        assert not jnp.allclose(out, x)

    def test_residual_only_when_channels_match(self):
        assert PosCNN2D(DIM, key=KEY).residual is True
        assert PosCNN2D(DIM, out_channels=DIM // 2, key=KEY).residual is False

    def test_inference_ignores_the_key_and_needs_none(self):
        layer = PosCNN2D(DIM, key=KEY)
        x = jr.normal(KEY, (DIM, H, W))
        keyless = layer(x, inference=True)
        for key in (jr.PRNGKey(1), jr.PRNGKey(2)):
            assert jnp.array_equal(layer(x, key=key, inference=True), keyless)


# CompositeVisionRoPE


class TestCompositeVisionRoPE:
    """Tests for CompositeVisionRoPE: prefix + register + patch token layout."""

    D_HEAD = DIM // NUM_HEADS

    def _make_patch_rope(self, **kwargs):
        defaults = {"strategy": "period", "dim": DIM, "num_heads": NUM_HEADS}
        defaults.update(kwargs)
        return VisionRoPE(**defaults)

    @pytest.mark.parametrize(
        ("num_prefix_tokens", "num_registers", "reg_rope"),
        [(0, 0, False), (1, 0, False), (1, 4, False), (1, 4, True)],
        ids=["patches", "prefix", "registers", "register_rope"],
    )
    def test_factors_cover_every_token(
        self, num_prefix_tokens, num_registers, reg_rope
    ):
        rope = CompositeVisionRoPE(
            self._make_patch_rope(),
            reg_rope=self._make_patch_rope() if reg_rope else None,
            num_prefix_tokens=num_prefix_tokens,
            num_registers=num_registers,
        )
        assert rope.num_prefix_tokens == num_prefix_tokens
        assert rope.num_registers == num_registers
        sin, cos = _factor_arrays(rope.get_factors(H=H, W=W, key=KEY, inference=True))
        length = num_prefix_tokens + num_registers + H * W
        assert sin.shape == cos.shape == (length, self.D_HEAD)
        assert jnp.all(jnp.abs(sin) <= 1.0 + 1e-5)
        assert jnp.all(jnp.abs(cos) <= 1.0 + 1e-5)

    def test_prefix_and_registers_are_identity_without_reg_rope(self):
        """Prefix and register rows must be sin=0, cos=1 (identity rotation)."""
        rope = CompositeVisionRoPE(
            self._make_patch_rope(),
            num_prefix_tokens=2,
            num_registers=4,
        )
        sin, cos = _factor_arrays(rope.get_factors(H=H, W=W, key=KEY, inference=True))
        assert jnp.allclose(sin[:6], jnp.zeros_like(sin[:6]))
        assert jnp.allclose(cos[:6], jnp.ones_like(cos[:6]))

    def test_registers_non_identity_with_reg_rope(self):
        """Register rows must NOT be identity when reg_rope is provided."""
        rope = CompositeVisionRoPE(
            self._make_patch_rope(),
            reg_rope=self._make_patch_rope(),
            num_prefix_tokens=1,
            num_registers=4,
        )
        sin, _ = _factor_arrays(rope.get_factors(H=H, W=W, key=KEY, inference=True))
        assert not jnp.allclose(sin[1:5], jnp.zeros_like(sin[1:5]))

    def test_patch_rows_match_standalone_rope(self):
        """Patch portion of factors must equal standalone VisionRoPE output."""
        patch_rope = self._make_patch_rope()
        comp = CompositeVisionRoPE(
            patch_rope,
            num_prefix_tokens=1,
            num_registers=4,
        )
        sin_comp, cos_comp = _factor_arrays(
            comp.get_factors(H=H, W=W, key=KEY, inference=True)
        )
        sin_patch, cos_patch = _factor_arrays(
            patch_rope.get_factors(H=H, W=W, key=KEY, inference=True)
        )
        # patch rows start at index 1 + 4 = 5
        assert jnp.allclose(sin_comp[5:], sin_patch, atol=1e-6)
        assert jnp.allclose(cos_comp[5:], cos_patch, atol=1e-6)

    def test_call_rotates_only_patch_tokens(self):
        rope = CompositeVisionRoPE(
            self._make_patch_rope(),
            num_prefix_tokens=1,
            num_registers=4,
        )
        x = jr.normal(KEY, (1 + 4 + H * W, NUM_HEADS, self.D_HEAD))
        out = rope(x, H=H, W=W, key=KEY, inference=True)
        assert out.shape == x.shape
        assert jnp.all(jnp.isfinite(out))
        assert jnp.allclose(out[:5], x[:5])
        assert not jnp.allclose(out[5:], x[5:])

    def test_call_infers_hw_from_seqlen(self):
        """When H and W are omitted, they are inferred as sqrt(n_patches)."""
        rope = CompositeVisionRoPE(
            self._make_patch_rope(),
            num_prefix_tokens=1,
            num_registers=0,
        )
        x = jr.normal(KEY, (1 + H * W, NUM_HEADS, self.D_HEAD))
        out = rope(x, key=KEY, inference=True)
        assert jnp.allclose(out, rope(x, H=H, W=W, key=KEY, inference=True))

    @pytest.mark.parametrize(
        ("num_registers", "reg_grid", "expected"),
        [(4, None, (2, 2)), (6, (2, 3), (2, 3))],
        ids=["square_inferred", "explicit"],
    )
    def test_register_grid(self, num_registers, reg_grid, expected):
        rope = CompositeVisionRoPE(
            self._make_patch_rope(),
            num_prefix_tokens=1,
            num_registers=num_registers,
            reg_grid=reg_grid,
        )
        assert rope.reg_grid == expected

    def test_non_square_registers_without_grid_raises(self):
        with pytest.raises(ValueError, match="not a perfect square"):
            CompositeVisionRoPE(
                self._make_patch_rope(),
                num_prefix_tokens=1,
                num_registers=6,
            )

    def test_mixed_patch_and_register_layouts_are_rejected(self):
        with pytest.raises(ValueError, match="same rotary layout"):
            CompositeVisionRoPE(
                self._make_patch_rope(),
                reg_rope=VisionRoPE(strategy="mode", dim=8),
                num_prefix_tokens=1,
                num_registers=4,
            )


# Computed tables


@pytest.mark.parametrize(
    ("make", "changed"),
    [
        (lambda **kw: RoPE((H, W, DIM), **kw), {"base": 100}),
        (lambda **kw: DinoRoPE(DIM, num_heads=NUM_HEADS, **kw), {"base": 1000.0}),
        (
            lambda **kw: VisionRoPE("period", dim=DIM, num_heads=NUM_HEADS, **kw),
            {"base": 1000.0},
        ),
        (lambda **kw: VisionRoPE("mode", dim=DIM, **kw), {"theta": 100.0}),
        (
            lambda seq_len=SEQLEN: PosEmbMLPSwinv1D(DIM, 2, seq_len, key=KEY),
            {"seq_len": 16},
        ),
        (
            lambda **kw: PosEmbMLPSwinv2D((4, 4), (4, 4), NUM_HEADS, 16, key=KEY, **kw),
            {"no_log": True},
        ),
    ],
    ids=[
        "rope",
        "dinorope",
        "visionrope-period",
        "visionrope-mode",
        "swinv1",
        "swinv2",
    ],
)
def test_layers_with_equal_arrays_but_other_tables_report_other_settings(make, changed):
    # Computed tables are not leaves, so identity hashes over arrays need
    # these settings to tell such layers apart.
    default, other = make(), make(**changed)
    default_leaves = jax.tree.leaves(eqx.filter(default, eqx.is_array))
    other_leaves = jax.tree.leaves(eqx.filter(other, eqx.is_array))
    assert all(
        jnp.array_equal(a, b) for a, b in zip(default_leaves, other_leaves, strict=True)
    )
    assert computed_value_settings(default) != computed_value_settings(other)


# get_posemb


class TestGetPosemb:
    @pytest.mark.parametrize(
        "name, expected",
        [
            ("learnedposembed", LearnedPosEmbed),
            ("posembmlpswinv1d", PosEmbMLPSwinv1D),
            ("posembmlpswinv2d", PosEmbMLPSwinv2D),
            ("rope", RoPE),
            ("dinorope", DinoRoPE),
            ("visionrope", VisionRoPE),
            ("compositevisionrope", CompositeVisionRoPE),
            ("poscnn", PosCNN),
            ("poscnn2d", PosCNN2D),
        ],
    )
    def test_string_resolution(self, name, expected):
        assert get_posemb(name) is expected

    def test_unknown_string_raises(self):
        with pytest.raises(ValueError, match="unknown module string"):
            get_posemb("nonexistent_posemb")


# Sine and Fourier tables


def test_sine_coordinates_alternate_sines_and_cosines():
    encoded = sine_coordinates(jnp.asarray([0.25]), 4, temperature=1.0)
    angle = 2.0 * jnp.pi * 0.25
    expected = [jnp.sin(angle), jnp.cos(angle), jnp.sin(angle), jnp.cos(angle)]
    assert jnp.allclose(encoded[0], jnp.stack(expected), atol=1e-6)


def test_sine_position_encoding_lists_y_channels_before_x():
    table = sine_position_encoding(2, 3, 4)
    assert table.shape == (8, 2, 3)
    assert jnp.array_equal(table[0, 0, 0], table[0, 0, 2])
    assert jnp.array_equal(table[4, 0, 0], table[4, 1, 0])


def test_dense_fourier_encoding_evaluates_cell_centers():
    matrix = jr.normal(KEY, (2, 4))
    table = dense_fourier_encoding(matrix, 2, jnp.bfloat16)
    assert table.shape == (8, 2, 2)
    assert table.dtype == jnp.bfloat16
    center = fourier_encoding(matrix, jnp.asarray([0.75, 0.25]))
    assert jnp.allclose(table[:, 0, 1], center.astype(jnp.bfloat16))
