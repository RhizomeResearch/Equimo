"""Tests for meristax.core.layers.generic: Residual, WindowedSequence, BlockChunk."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jaxtyping import Array, PRNGKeyArray

from meristax.core.layers.generic import BlockChunk, Residual, WindowedSequence
from meristax.core.layers.norm import LayerScale
from meristax.vision.layers import get_layer as get_vision_layer
from meristax.vision.layers.attention import LowFormerBlock
from support.jaxpr import assert_prng_free_jaxpr

KEY = jr.PRNGKey(0)
DIM = 16
SHAPE = (DIM, 8, 8)  # (C, H, W) — spatial feature map


class _IdentityBlock(eqx.Module):
    def __call__(self, x: Array, *, key=None, inference: bool = False) -> Array:
        return x


class _ModeBlock(eqx.Module):
    """Doubles its input in inference mode and triples it otherwise."""

    def __call__(self, x: Array, *, key=None, inference: bool = False) -> Array:
        return x * (2.0 if inference else 3.0)


class TestResidual:
    def test_adds_the_module_output_to_its_input(self):
        x = jr.normal(KEY, SHAPE)
        out = Residual(_IdentityBlock(), drop_path=0.0)(x, KEY)
        assert jnp.allclose(out, 2 * x, atol=1e-5)

    def test_drop_path_is_inactive_at_zero_and_in_inference(self):
        x = jr.normal(KEY, SHAPE)
        never = Residual(_IdentityBlock(), drop_path=0.0)
        assert jnp.array_equal(never(x, jr.PRNGKey(1)), never(x, jr.PRNGKey(2)))

        layer = Residual(_IdentityBlock(), drop_path=0.5)
        expected = layer(x, jr.PRNGKey(1), inference=True)
        assert jnp.array_equal(layer(x, jr.PRNGKey(2), inference=True), expected)
        assert jnp.array_equal(layer(x, inference=True), expected)
        with pytest.raises(ValueError, match="PRNG key is required"):
            layer(x)

    def test_pass_args_forwards_key_and_inference_to_the_module(self):
        x = jr.normal(KEY, SHAPE)
        layer = Residual(_ModeBlock(), drop_path=0.0)

        # Without pass_args the module runs with its own default (training) mode.
        assert jnp.allclose(layer(x, KEY, inference=True), 4 * x)
        assert jnp.allclose(layer(x, KEY, pass_args=True, inference=True), 3 * x)
        assert jnp.allclose(layer(x, KEY, pass_args=True, inference=False), 4 * x)

    def test_layer_scale_needs_dim_axis_and_init_values(self):
        assert isinstance(Residual(_IdentityBlock()).ls, eqx.nn.Identity)
        # axis=0 must NOT be treated as falsy.
        layer = Residual(
            _IdentityBlock(), dim=DIM, axis=0, init_values=0.5, drop_path=0.0
        )
        assert isinstance(layer.ls, LayerScale)
        x = jr.normal(KEY, SHAPE)
        assert jnp.allclose(layer(x, KEY), 1.5 * x, atol=1e-6)


class _WindowMeanBlock(eqx.Module):
    """Subtracts the spatial mean, which exposes how inputs are windowed.

    It accepts ``window_size=0`` as WindowedSequence injects it.
    """

    window_size: int = eqx.field(static=True)

    def __init__(self, in_channels, drop_path=0.0, window_size=0, key=None, **_kw):
        self.window_size = window_size

    def __call__(self, x: Array, *, key: PRNGKeyArray, inference: bool = False):
        return x - jnp.mean(x, axis=(1, 2), keepdims=True)


def _windowed_mean_reference(x, window):
    """Zero-pad to whole windows, center each window, then crop."""
    c, h, w = x.shape
    padded = np.zeros((c, -(-h // window) * window, -(-w // window) * window))
    padded[:, :h, :w] = np.asarray(x, np.float64)
    for i in range(0, padded.shape[1], window):
        for j in range(0, padded.shape[2], window):
            tile = padded[:, i : i + window, j : j + window]
            tile -= tile.mean(axis=(1, 2), keepdims=True)
    return padded[:, :h, :w]


class TestWindowedSequence:
    @pytest.mark.parametrize("shape", [(DIM, 8, 8), (DIM, 7, 9)], ids=str)
    def test_blocks_see_each_zero_padded_window_independently(self, shape):
        layer = WindowedSequence(
            in_channels=DIM,
            depth=1,
            block_type=_WindowMeanBlock,
            block_kwargs={},
            window_size=4,
            key=KEY,
        )
        x = jr.normal(KEY, shape)

        assert layer.blocks[0].window_size == 0
        np.testing.assert_allclose(
            layer(x, KEY), _windowed_mean_reference(x, 4), rtol=1e-5, atol=1e-6
        )

    def test_inference_is_prng_free_and_runs_without_a_key(self):
        layer = WindowedSequence(
            in_channels=DIM,
            depth=2,
            block_type=_WindowMeanBlock,
            block_kwargs={},
            window_size=4,
            key=KEY,
        )
        x = jr.normal(KEY, SHAPE)
        assert_prng_free_jaxpr(lambda value: layer(value, KEY, inference=True), x)
        assert jnp.array_equal(layer(x, None, inference=True), layer(x, KEY))

    def test_drop_path_list_wrong_length_raises(self):
        with pytest.raises(ValueError, match="depth"):
            WindowedSequence(
                in_channels=DIM,
                depth=3,
                block_type=_WindowMeanBlock,
                block_kwargs={},
                window_size=4,
                drop_path=[0.1, 0.2],
                key=KEY,
            )


class _ScaleBlock(eqx.Module):
    """Scales its input; records the per-block settings BlockChunk hands it."""

    scale: float = eqx.field(static=True)
    drop_path: float = eqx.field(static=True)

    def __init__(self, dim, scale=2.0, drop_path=0.0, key=None, **_kw):
        self.scale = scale
        self.drop_path = drop_path

    def __call__(self, x: Array, *, key: PRNGKeyArray, inference=False, **_kw):
        return x * self.scale


class _ShiftDownsampler(eqx.Module):
    def __init__(self, in_channels: int, out_channels: int, key: PRNGKeyArray):
        pass

    def __call__(self, x: Array) -> Array:
        return x[:, ::2, ::2] + 1.0


class TestBlockChunk:
    @pytest.mark.parametrize(
        "depth, downsample_last, expected",
        [
            (3, None, lambda x: 8 * x),
            (0, False, lambda x: x[:, ::2, ::2] + 1),
            (2, True, lambda x: 4 * x[:, ::2, ::2] + 1),
            (2, False, lambda x: 4 * (x[:, ::2, ::2] + 1)),
        ],
        ids=("blocks_only", "downsampler_only", "blocks_first", "downsampler_first"),
    )
    def test_runs_blocks_and_downsampler_in_the_configured_order(
        self, depth, downsample_last, expected
    ):
        downsampler = {}
        if downsample_last is not None:
            downsampler = {
                "in_channels": DIM,
                "out_channels": DIM,
                "downsampler": _ShiftDownsampler,
                "downsample_last": downsample_last,
            }
        chunk = BlockChunk(
            depth=depth,
            module=_ScaleBlock,
            module_kwargs={"dim": DIM},
            key=KEY,
            **downsampler,
        )
        x = jr.normal(KEY, SHAPE)

        if depth == 0:
            assert chunk.blocks is None
        assert jnp.allclose(chunk(x, key=KEY), expected(x))

    def test_spreads_per_block_settings(self):
        chunk = BlockChunk(
            depth=2,
            module=_ScaleBlock,
            module_kwargs={"dim": DIM, "scale": [2.0, 5.0]},
            drop_path=[0.1, 0.2],
            key=KEY,
        )

        assert [block.scale for block in chunk.blocks] == [2.0, 5.0]
        assert [block.drop_path for block in chunk.blocks] == [0.1, 0.2]

    def test_rejects_missing_layers_and_mismatched_drop_path(self):
        with pytest.raises(AssertionError):
            BlockChunk(depth=2, key=KEY)
        with pytest.raises(ValueError, match="drop_path length"):
            BlockChunk(
                depth=3,
                module=_ScaleBlock,
                module_kwargs={"dim": DIM},
                drop_path=[0.1, 0.2],
                key=KEY,
            )

    def test_explicit_vision_resolver_constructs_vision_block(self):
        # "lowformerblock" is registered only in the vision registry, so the
        # default core resolver cannot supply it.
        chunk = eqx.filter_eval_shape(
            BlockChunk,
            depth=1,
            module="lowformerblock",
            module_kwargs={"dim": DIM},
            layer_resolver=get_vision_layer,
            key=KEY,
        )

        assert isinstance(chunk.blocks[0], LowFormerBlock)

    def test_inference_is_prng_free(self):
        chunk = BlockChunk(
            depth=2, module=_ScaleBlock, module_kwargs={"dim": DIM}, key=KEY
        )
        x = jr.normal(KEY, SHAPE)
        assert_prng_free_jaxpr(lambda value: chunk(value, key=KEY, inference=True), x)

    def test_runs_without_a_key_under_inference(self):
        chunk = BlockChunk(
            depth=2,
            module="attentionblock",
            module_kwargs={"dim": DIM, "num_heads": 2},
            drop_path=0.1,
            key=KEY,
        )
        x = jr.normal(KEY, (8, DIM))
        keyed_key = jr.PRNGKey(1)

        assert jnp.array_equal(
            chunk(x, inference=True), chunk(x, key=keyed_key, inference=True)
        )
        final, outs = chunk.intermediate_features(x, inference=True, indices=[0])
        ref_final, ref_outs = chunk.intermediate_features(
            x, key=keyed_key, inference=True, indices=[0]
        )
        assert jnp.array_equal(final, ref_final)
        assert len(outs) == len(ref_outs) == 1
        assert jnp.array_equal(outs[0], ref_outs[0])

        with pytest.raises(ValueError, match="PRNG key is required"):
            chunk(x)
        with pytest.raises(ValueError, match="PRNG key is required"):
            chunk.intermediate_features(x, inference=False, indices=[0])

    def test_checkpoint_matches_uncheckpointed_outputs_and_gradients(self):
        chunk = BlockChunk(
            depth=2,
            in_channels=DIM,
            out_channels=DIM,
            module="convnextblock",
            module_kwargs={"channels": DIM, "act_layer": "exactgelu"},
            layer_resolver=get_vision_layer,
            key=KEY,
        )
        x = jr.normal(jr.PRNGKey(1), SHAPE)

        def call_loss(module, value, *, checkpoint):
            return jnp.sum(
                module(value, key=KEY, inference=True, checkpoint=checkpoint) ** 2
            )

        def inter_loss(module, value, *, checkpoint):
            final, outs = module.intermediate_features(
                value,
                key=KEY,
                inference=True,
                indices=(0, 1),
                checkpoint=checkpoint,
            )
            return jnp.sum(final**2) + sum(jnp.sum(o**2) for o in outs)

        for loss_fn in (call_loss, inter_loss):
            val_ref, grad_ref = eqx.filter_jit(
                eqx.filter_value_and_grad(
                    lambda m, v, loss_fn=loss_fn: loss_fn(m, v, checkpoint=False)
                )
            )(chunk, x)
            val_ckpt, grad_ckpt = eqx.filter_jit(
                eqx.filter_value_and_grad(
                    lambda m, v, loss_fn=loss_fn: loss_fn(m, v, checkpoint=True)
                )
            )(chunk, x)
            assert jnp.allclose(val_ckpt, val_ref, rtol=1e-5, atol=1e-5)
            for g_ckpt, g_ref in zip(
                jax.tree.leaves(eqx.filter(grad_ckpt, eqx.is_array)),
                jax.tree.leaves(eqx.filter(grad_ref, eqx.is_array)),
                strict=True,
            ):
                assert jnp.allclose(g_ckpt, g_ref, rtol=1e-5, atol=1e-5)
