"""Tests for meristax.core.layers.generic: Residual, WindowedSequence, BlockChunk."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from jaxtyping import Array, PRNGKeyArray

from meristax.core.layers._registry import _resolve_from_registries
from meristax.core.layers.generic import BlockChunk, Residual, WindowedSequence
from meristax.core.layers.norm import LayerScale
from meristax.vision.layers import get_layer as get_vision_layer
from meristax.vision.layers.attention import LowFormerBlock
from _jaxpr_utils import assert_prng_free_jaxpr

KEY = jr.PRNGKey(0)
DIM = 16
SHAPE = (DIM, 8, 8)  # (C, H, W) — spatial feature map


# A minimal block for testing composition layers


class _IdentityBlock(eqx.Module):
    """Passes input through unchanged; optionally accepts key/inference kwargs."""

    def __call__(
        self, x: Array, *, key: PRNGKeyArray = None, inference: bool = False
    ) -> Array:
        return x


class _ScaleBlock(eqx.Module):
    """Scales input by a fixed constant for verifying data flow."""

    scale: float = eqx.field(static=True)

    def __init__(self, scale: float = 2.0, **_kwargs):
        self.scale = scale

    def __call__(
        self, x: Array, *, key: PRNGKeyArray, inference: bool = False
    ) -> Array:
        return x * self.scale


class _WindowBlock(eqx.Module):
    """Block that accepts window_size=0 (as WindowedSequence injects it)."""

    window_size: int = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        drop_path: float = 0.0,
        window_size: int = 0,
        key: PRNGKeyArray = None,
        **_kw,
    ):
        self.window_size = window_size

    def __call__(
        self, x: Array, *, key: PRNGKeyArray, inference: bool = False
    ) -> Array:
        return x


class TestLayerRegistryHelper:
    def test_class_passthrough_and_case_normalization(self):
        registries = (("test", {"identity": _IdentityBlock}),)

        assert (
            _resolve_from_registries(_ScaleBlock, registries, scope="test layer")
            is _ScaleBlock
        )
        assert (
            _resolve_from_registries("IDENTITY", registries, scope="test layer")
            is _IdentityBlock
        )

    def test_collision_requires_an_explicit_policy(self):
        registries = (
            ("first", {"shared": _IdentityBlock}),
            ("second", {"shared": _ScaleBlock}),
        )

        with pytest.raises(ValueError, match="ambiguous.*first.*second"):
            _resolve_from_registries("shared", registries, scope="test layer")

        assert (
            _resolve_from_registries(
                "shared",
                registries,
                scope="test layer",
                collision_policy="first",
            )
            is _IdentityBlock
        )

    def test_unknown_name_lists_only_supplied_registries(self):
        registries = (
            ("first", {"alpha": _IdentityBlock}),
            ("second", {"beta": _ScaleBlock}),
        )

        with pytest.raises(ValueError, match=r"Available: \['alpha', 'beta'\]"):
            _resolve_from_registries("missing", registries, scope="test layer")


# Residual


class TestResidual:
    def test_identity_module_output_equals_2x(self):
        """x + identity(x) == 2*x when p=0."""
        layer = Residual(_IdentityBlock(), drop_path=0.0)
        x = jr.normal(KEY, SHAPE)
        out = layer(x, KEY)
        assert out.shape == SHAPE
        assert jnp.allclose(out, 2 * x, atol=1e-5)

    def test_drop_path_zero_is_deterministic(self):
        layer = Residual(_IdentityBlock(), drop_path=0.0)
        x = jr.normal(KEY, SHAPE)
        out1 = layer(x, jr.PRNGKey(1))
        out2 = layer(x, jr.PRNGKey(2))
        assert jnp.array_equal(out1, out2)

    def test_inference_passthrough(self):
        layer = Residual(_IdentityBlock(), drop_path=0.5)
        x = jr.normal(KEY, SHAPE)
        out1 = layer(x, jr.PRNGKey(1), inference=True)
        out2 = layer(x, jr.PRNGKey(2), inference=True)
        assert jnp.array_equal(out1, out2)

    def test_runs_without_a_key_under_inference(self):
        layer = Residual(_IdentityBlock(), drop_path=0.5)
        x = jr.normal(KEY, SHAPE)
        assert jnp.array_equal(
            layer(x, inference=True), layer(x, jr.PRNGKey(1), inference=True)
        )
        with pytest.raises(ValueError, match="PRNG key is required"):
            layer(x)

    def test_pass_args_true_forwards_key_inference(self):
        """pass_args=True should forward key and inference to the wrapped module."""
        layer = Residual(_IdentityBlock(), drop_path=0.0)
        x = jr.normal(KEY, SHAPE)
        out = layer(x, KEY, pass_args=True)
        assert out.shape == SHAPE

    def test_layer_scale_not_activated_without_args(self):
        layer = Residual(_IdentityBlock())
        assert isinstance(layer.ls, eqx.nn.Identity)

    def test_layer_scale_activated_with_axis_zero(self):
        """axis=0 must NOT be treated as falsy — LayerScale must activate."""
        layer = Residual(
            _IdentityBlock(), dim=DIM, axis=0, init_values=1e-6, drop_path=0.0
        )
        assert isinstance(layer.ls, LayerScale), (
            "axis=0 was treated as falsy — use_ls bug not fixed"
        )

    def test_output_finite(self):
        layer = Residual(_IdentityBlock(), drop_path=0.3)
        x = jr.normal(KEY, SHAPE)
        assert jnp.all(jnp.isfinite(layer(x, KEY)))


# WindowedSequence


class TestWindowedSequence:
    def test_identity_blocks_passthrough(self):
        """With identity blocks, output must equal input."""
        layer = WindowedSequence(
            in_channels=DIM,
            depth=2,
            block_type=_WindowBlock,
            block_kwargs={},
            window_size=4,
            key=KEY,
        )
        x = jr.normal(KEY, (DIM, 8, 8))
        assert jnp.array_equal(layer(x, KEY), x)

    def test_padding_then_crop(self):
        """Spatial dims not divisible by window_size must be padded then cropped."""
        layer = WindowedSequence(
            in_channels=DIM,
            depth=1,
            block_type=_WindowBlock,
            block_kwargs={},
            window_size=4,
            key=KEY,
        )
        x = jr.normal(KEY, (DIM, 7, 9))
        assert layer(x, KEY).shape == (DIM, 7, 9)

    def test_drop_path_list_wrong_length_raises(self):
        with pytest.raises(ValueError, match="depth"):
            WindowedSequence(
                in_channels=DIM,
                depth=3,
                block_type=_WindowBlock,
                block_kwargs={},
                window_size=4,
                drop_path=[0.1, 0.2],
                key=KEY,
            )

    def test_inference_mode(self):
        layer = WindowedSequence(
            in_channels=DIM,
            depth=2,
            block_type=_WindowBlock,
            block_kwargs={},
            window_size=4,
            key=KEY,
        )
        x = jr.normal(KEY, (DIM, 8, 8))
        assert_prng_free_jaxpr(lambda value: layer(value, KEY, inference=True), x)
        assert layer(x, KEY, inference=True).shape == (DIM, 8, 8)

    def test_runs_without_a_key_under_inference(self):
        layer = WindowedSequence(
            in_channels=DIM,
            depth=2,
            block_type=_WindowBlock,
            block_kwargs={},
            window_size=4,
            key=KEY,
        )
        x = jr.normal(KEY, (DIM, 8, 8))
        assert layer(x, None, inference=True).shape == (DIM, 8, 8)


# BlockChunk


class _SimpleBlock(eqx.Module):
    """Simple block that accepts the standard BlockChunk interface."""

    scale: float = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        drop_path: float = 0.0,
        init_values: float | None = None,
        key: PRNGKeyArray = None,
        **_kw,
    ):
        self.scale = 1.0

    def __call__(
        self, x: Array, *, key: PRNGKeyArray, inference: bool = False, **_kw
    ) -> Array:
        return x


class _SimpleDownsampler(eqx.Module):
    def __init__(self, in_channels: int, out_channels: int, key: PRNGKeyArray):
        pass

    def __call__(self, x: Array) -> Array:
        # Fake downsampler: squeeze spatial dims by 2
        return x[:, ::2, ::2]


class TestBlockChunk:
    def test_explicit_vision_resolver_constructs_vision_block(self):
        # "lowformerblock" is registered only in the vision registry, so the
        # default core resolver cannot supply it.
        chunk = BlockChunk(
            depth=1,
            module="lowformerblock",
            module_kwargs={"dim": DIM},
            layer_resolver=get_vision_layer,
            key=KEY,
        )

        assert isinstance(chunk.blocks[0], LowFormerBlock)

    def test_blocks_only(self):
        chunk = BlockChunk(
            depth=3,
            module=_SimpleBlock,
            module_kwargs={"dim": DIM},
            key=KEY,
        )
        x = jr.normal(KEY, SHAPE)
        out = chunk(x, key=KEY)
        assert out.shape == SHAPE

    def test_downsampler_only(self):
        chunk = BlockChunk(
            depth=0,
            in_channels=DIM,
            out_channels=DIM,
            downsampler=_SimpleDownsampler,
            key=KEY,
        )
        x = jr.normal(KEY, SHAPE)
        out = chunk(x, key=KEY)
        assert out.shape == (DIM, 4, 4)

    def test_blocks_then_downsampler(self):
        chunk = BlockChunk(
            depth=2,
            in_channels=DIM,
            out_channels=DIM,
            module=_SimpleBlock,
            module_kwargs={"dim": DIM},
            downsampler=_SimpleDownsampler,
            downsample_last=True,
            key=KEY,
        )
        x = jr.normal(KEY, SHAPE)
        out = chunk(x, key=KEY)
        assert out.shape == (DIM, 4, 4)

    def test_downsampler_then_blocks(self):
        chunk = BlockChunk(
            depth=2,
            in_channels=DIM,
            out_channels=DIM,
            module=_SimpleBlock,
            module_kwargs={"dim": DIM},
            downsampler=_SimpleDownsampler,
            downsample_last=False,
            key=KEY,
        )
        x = jr.normal(KEY, SHAPE)
        out = chunk(x, key=KEY)
        assert out.shape == (DIM, 4, 4)

    def test_no_module_no_downsampler_raises(self):
        with pytest.raises(AssertionError):
            BlockChunk(depth=2, key=KEY)

    def test_drop_path_list_wrong_length_raises(self):
        with pytest.raises(ValueError, match="drop_path length"):
            BlockChunk(
                depth=3,
                module=_SimpleBlock,
                module_kwargs={"dim": DIM},
                drop_path=[0.1, 0.2],
                key=KEY,
            )

    def test_depth_zero_no_blocks(self):
        chunk = BlockChunk(
            depth=0,
            in_channels=DIM,
            out_channels=DIM,
            downsampler=_SimpleDownsampler,
            key=KEY,
        )
        assert chunk.blocks is None

    def test_output_finite(self):
        chunk = BlockChunk(
            depth=2,
            module=_SimpleBlock,
            module_kwargs={"dim": DIM},
            drop_path=0.1,
            key=KEY,
        )
        x = jr.normal(KEY, SHAPE)
        assert jnp.all(jnp.isfinite(chunk(x, key=KEY)))

    def test_inference_flag_forwarded(self):
        chunk = BlockChunk(
            depth=2,
            module=_SimpleBlock,
            module_kwargs={"dim": DIM},
            key=KEY,
        )
        x = jr.normal(KEY, SHAPE)
        assert_prng_free_jaxpr(lambda value: chunk(value, key=KEY, inference=True), x)
        out = chunk(x, key=KEY, inference=True)
        assert out.shape == SHAPE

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

    def test_requires_a_key_outside_inference(self):
        chunk = BlockChunk(
            depth=2,
            module="attentionblock",
            module_kwargs={"dim": DIM, "num_heads": 2},
            drop_path=0.1,
            key=KEY,
        )
        x = jr.normal(KEY, (8, DIM))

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
            val_ref, grad_ref = eqx.filter_value_and_grad(
                lambda m, v: loss_fn(m, v, checkpoint=False)
            )(chunk, x)
            val_ckpt, grad_ckpt = eqx.filter_value_and_grad(
                lambda m, v: loss_fn(m, v, checkpoint=True)
            )(chunk, x)
            assert jnp.allclose(val_ckpt, val_ref, rtol=1e-5, atol=1e-5)
            for g_ckpt, g_ref in zip(
                jax.tree.leaves(eqx.filter(grad_ckpt, eqx.is_array)),
                jax.tree.leaves(eqx.filter(grad_ref, eqx.is_array)),
                strict=True,
            ):
                assert jnp.allclose(g_ckpt, g_ref, rtol=1e-5, atol=1e-5)
