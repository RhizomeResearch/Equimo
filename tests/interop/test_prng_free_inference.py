"""Regression coverage for PRNG-free deterministic inference."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import meristax.finetune as mxft
from cases.model_cases import MODEL_CASES, extract_features
from meristax.core._prng import fold_in_for_mode, site_key, split_for_mode
from meristax.vision.models import (
    dinov3_convnext_tiny_pretrain_lvd1689m,
    dinov3_vits16_pretrain_lvd1689m,
    mobilenetv3_small,
)
from support.jaxpr import assert_prng_free_jaxpr, prng_primitive_names


def _legacy_mobilenet_call(model, image, *, key, inference):
    """MobileNetV3's key schedule before static-inference elision."""

    key_features, key_dropout = jr.split(key, 2)
    key_stem, key_layers = jr.split(key_features, 2)
    x = model.conv1(image, key=key_stem, inference=inference)
    for index, layer in enumerate(model.layers):
        x = layer(
            x,
            key=jr.fold_in(key_layers, index),
            inference=inference,
        )
    x = jnp.mean(x, axis=(1, 2))
    x = model.dropout(x, key=key_dropout, inference=inference)
    return model.classifier(x)


def test_mode_helpers_preserve_training_schedule_and_elide_static_inference():
    key = jr.PRNGKey(17)

    expected = tuple(jr.split(key, 4))
    actual_false = split_for_mode(key, 4, inference=False)
    actual_none = split_for_mode(key, 4, inference=None)
    assert all(jnp.array_equal(x, y) for x, y in zip(actual_false, expected))
    assert all(jnp.array_equal(x, y) for x, y in zip(actual_none, expected))
    assert jnp.array_equal(
        fold_in_for_mode(key, 3, inference=False),
        jr.fold_in(key, 3),
    )

    assert_prng_free_jaxpr(
        lambda runtime_key: jnp.stack(split_for_mode(runtime_key, 4, inference=True)),
        key,
    )
    assert_prng_free_jaxpr(
        lambda runtime_key: fold_in_for_mode(runtime_key, 3, inference=True),
        key,
    )


def _compiled_init(factory, *, seed, **kwargs):
    """Build a model in one compiled program instead of hundreds of eager ops.

    These contracts compare a model with itself, so its exact initial values
    do not matter.
    """
    return eqx.filter_jit(lambda key: factory(key=key, **kwargs))(jr.PRNGKey(seed))


@pytest.fixture(scope="module")
def mobilenet():
    # Classifier dropout is active only in training, so one model serves both
    # the inference and the training key-schedule contracts.
    return _compiled_init(mobilenetv3_small, num_classes=10, dropout=0.5, seed=0)


def test_mobilenetv3_exact_export_contract_is_prng_free_and_value_preserving(
    mobilenet,
):
    key = jr.PRNGKey(1)
    image = jr.normal(jr.PRNGKey(4), (3, 64, 64))

    def inference(images):
        # The export wraps the model like this: one broadcast key per sample.
        keys = jnp.broadcast_to(key, (images.shape[0], *key.shape))
        return jax.vmap(
            lambda image, image_key: mobilenet(image, key=image_key, inference=True)
        )(images, keys)

    logits = mobilenet(image, key=key, inference=True)
    assert logits.shape == (10,)
    assert logits.dtype == jnp.float32
    assert jnp.array_equal(
        logits, _legacy_mobilenet_call(mobilenet, image, key=key, inference=True)
    )
    assert_prng_free_jaxpr(inference, image[None])
    assert_prng_free_jaxpr(
        lambda image: mobilenet.features(image, key=key, inference=True), image
    )
    assert_prng_free_jaxpr(
        lambda image: mobilenet.intermediate_features(
            image, key=key, inference=True, n_last_blocks=1
        ),
        image,
    )


def test_mobilenetv3_training_retains_legacy_key_schedule(mobilenet):
    key = jr.PRNGKey(3)
    image = jr.normal(jr.PRNGKey(4), (3, 64, 64))

    actual = mobilenet(image, key=key, inference=False)
    expected = _legacy_mobilenet_call(mobilenet, image, key=key, inference=False)

    assert jnp.array_equal(actual, expected)
    assert prng_primitive_names(
        jax.make_jaxpr(
            lambda x, runtime_key: mobilenet(x, key=runtime_key, inference=False)
        )(image, key)
    )


def test_named_dinov3_vits16_static_inference_is_prng_free():
    # Two blocks keep every DINOv3 component while skipping ten identical ones.
    model = _compiled_init(
        dinov3_vits16_pretrain_lvd1689m, pretrained=False, depths=[2], seed=9
    )
    image = jnp.zeros((3, 64, 64), dtype=jnp.float32)

    def inference(value, runtime_key):
        return model.forward_features(value, key=runtime_key, inference=True)

    assert_prng_free_jaxpr(inference, image, jr.PRNGKey(10))
    compiled = jax.jit(inference)
    output1 = compiled(image, jr.PRNGKey(10))
    output2 = compiled(image, jr.PRNGKey(11))
    assert output1["x_norm_cls_token"].shape == (384,)
    assert output1["x_norm_patchtokens"].shape == (16, 384)
    assert all(
        jnp.array_equal(left, right)
        for left, right in zip(
            jax.tree.leaves(output1),
            jax.tree.leaves(output2),
            strict=True,
        )
    )


def test_named_dinov3_convnext_tiny_static_inference_is_prng_free():
    model = _compiled_init(
        dinov3_convnext_tiny_pretrain_lvd1689m,
        pretrained=False,
        depths=[1, 1, 1, 1],
        dims=[16, 32, 64, 128],
        seed=9,
    )
    image = jnp.zeros((3, 32, 32), dtype=jnp.float32)

    def inference(value, runtime_key):
        return model(value, key=runtime_key, inference=True)

    assert_prng_free_jaxpr(inference, image, jr.PRNGKey(10))
    compiled = jax.jit(inference)
    output1 = compiled(image, jr.PRNGKey(10))
    output2 = compiled(image, jr.PRNGKey(11))
    keyless = jax.jit(lambda value: model(value, inference=True))(image)
    assert output1.shape == (128,)
    assert jnp.array_equal(output1, output2)
    # The keyless call is a separately compiled program, so XLA may fuse it
    # differently.
    assert jnp.allclose(output1, keyless, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("case", MODEL_CASES, ids=lambda case: case.registry_name)
def test_every_deterministic_builtin_model_family_has_prng_free_inference(case):
    invocation = case.build(jr.PRNGKey(5))

    def inference(*args_and_key):
        *args, runtime_key = args_and_key
        return extract_features(invocation, *args, key=runtime_key)

    assert_prng_free_jaxpr(
        inference,
        *invocation.args,
        invocation.key,
    )
    # Compiled: both programs run the same operations, and eager dispatch
    # costs several times the compilation.
    keyed = jax.jit(inference)(*invocation.args, invocation.key)
    keyless = jax.jit(lambda *args: extract_features(invocation, *args, key=None))(
        *invocation.args
    )
    # Two separately compiled programs, so XLA may fuse them differently.
    assert jnp.allclose(keyless, keyed, rtol=1e-5, atol=1e-5)


def test_site_keys_differ_from_the_keys_a_method_splits_and_folds():
    key = jr.PRNGKey(3)
    others = {
        tuple(jr.key_data(child).tolist())
        for n in range(1, 17)
        for child in jr.split(key, n)
    } | {tuple(jr.key_data(jr.fold_in(key, data)).tolist()) for data in range(64)}

    sites = {
        tuple(jr.key_data(site_key(key, s, inference=False)).tolist()) for s in range(8)
    }

    assert len(sites) == 8
    assert sites.isdisjoint(others)
    assert site_key(key, 0, inference=True) is key


def test_lora_dropout_keeps_static_inference_prng_free():
    invocation = next(
        case for case in MODEL_CASES if case.registry_name == "vit"
    ).build(jr.PRNGKey(5))
    adapted = replace(
        invocation,
        model=mxft.apply_lora(
            invocation.model,
            mxft.LoRAConfig(rank=2, dropout=0.5),
            key=jr.PRNGKey(6),
        ),
    )

    assert_prng_free_jaxpr(
        lambda *args: extract_features(adapted, *args[:-1], key=args[-1]),
        *adapted.args,
        adapted.key,
    )
