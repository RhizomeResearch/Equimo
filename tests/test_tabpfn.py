import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from meristax.registry import get_model_cls
from meristax.tabular import layers
from meristax.tabular.models import (
    TabPFN,
    tabpfn,
    tabpfn_regressor,
    tabpfn_v3_classifier_default,
    tabpfn_v3_regressor_default,
)

KEY = jr.PRNGKey(0)


def _tiny(*, key=KEY, **overrides):
    cfg = dict(
        num_classes=4,
        dim=16,
        depths=(1, 2, 2),
        num_heads=(2, 2, 2),
        num_inducing_points=4,
        feature_group_size=3,
        num_cls_tokens=2,
        num_kv_heads_test=1,
        decoder_head_dim=8,
        decoder_num_heads=2,
        mlp_ratio=2.0,
    )
    cfg.update(overrides)
    return TabPFN(**cfg, key=key)


def _tiny_regressor(*, key=KEY, **overrides):
    cfg = dict(
        task_type="regression",
        num_classes=0,
        num_buckets=16,
        dim=16,
        depths=(1, 2, 2),
        num_heads=(2, 2, 2),
        num_inducing_points=4,
        feature_group_size=3,
        num_cls_tokens=2,
        num_kv_heads_test=1,
        decoder_head_dim=8,
        decoder_num_heads=2,
        decoder_use_softmax_scaling=False,
        mlp_ratio=2.0,
        label_embedding_layer="linearlabelembedding",
        decoder_layer="regressiondecoder",
    )
    cfg.update(overrides)
    return TabPFN(**cfg, key=key)


def _inputs():
    rows, columns, n_train = 12, 5, 8
    x = jr.normal(jr.PRNGKey(1), (rows, columns))
    y = jr.randint(jr.PRNGKey(2), (rows,), 0, 4)
    return x, y, n_train


def test_forward_shape_and_finite():
    model = _tiny()
    x, y, n_train = _inputs()
    out = model(x, y, n_train, key=KEY, inference=True)
    assert out.shape == (x.shape[0] - n_train, 4)
    assert bool(jnp.all(jnp.isfinite(out)))


def test_jit_forward_with_static_n_train():
    model = _tiny()
    x, y, n_train = _inputs()
    predict = jax.jit(
        lambda x, y, n_train: model(x, y, n_train, key=KEY, inference=True),
        static_argnums=2,
    )

    out = predict(x, y, n_train)

    assert out.shape == (x.shape[0] - n_train, 4)
    assert bool(jnp.all(jnp.isfinite(out)))


def test_singleton_forward_and_input_gradients_are_finite():
    model = _tiny(
        dim=8,
        depths=(1, 1, 1),
        num_inducing_points=2,
        feature_group_size=2,
        decoder_head_dim=4,
    )
    x = jnp.array(
        [
            [1.0, 2.0, 3.0],
            [2.0, 2.0, 4.0],
            [3.0, 2.0, 5.0],
            [4.0, 2.0, 6.0],
        ]
    )
    y = jnp.array([0, 1, 2, 3])

    def loss(inputs):
        return model(inputs, y, n_train=1, key=KEY, inference=True).sum()

    out = model(x, y, n_train=1, key=KEY, inference=True)
    gradients = jax.grad(loss)(x)

    assert bool(jnp.all(jnp.isfinite(out)))
    assert bool(jnp.all(jnp.isfinite(gradients)))


def test_regressor_forward_shape_and_finite():
    model = _tiny_regressor()
    x, _, n_train = _inputs()
    y = jr.normal(jr.PRNGKey(3), (x.shape[0],))
    out = model(x, y, n_train, key=KEY, inference=True)
    assert out.shape == (x.shape[0] - n_train, 16)
    assert bool(jnp.all(jnp.isfinite(out)))


def test_features_and_forward_features_shapes():
    model = _tiny()
    x, y, n_train = _inputs()
    features = model.features(x, y, n_train, key=KEY, inference=True)
    forward = model.forward_features(x, y, n_train, key=KEY, inference=True)

    assert features.shape == (x.shape[0], model.context_dim)
    assert forward["x_prenorm"].shape == features.shape
    assert forward["x_norm_train"].shape == (n_train, model.context_dim)
    assert forward["x_norm_test"].shape == (x.shape[0] - n_train, model.context_dim)
    assert bool(jnp.all(jnp.isfinite(features)))
    assert bool(jnp.all(jnp.isfinite(forward["x_norm_test"])))


def test_intermediate_features_shapes():
    model = _tiny()
    x, y, n_train = _inputs()

    intermediates = model.intermediate_features(
        x,
        y,
        n_train,
        key=KEY,
        inference=True,
        n_last_blocks=2,
    )

    assert len(intermediates) == 2
    assert intermediates[-1].shape == (x.shape[0], model.context_dim)
    assert bool(jnp.all(jnp.isfinite(intermediates[-1])))


def test_forward_handles_nan_and_inf():
    model = _tiny()
    x, y, n_train = _inputs()
    x = np.array(x)
    x[0, 0], x[3, 2], x[5, 1] = np.nan, np.inf, -np.inf
    out = model(jnp.asarray(x), y, n_train, key=KEY, inference=True)
    assert bool(jnp.all(jnp.isfinite(out)))


def test_factory_and_registry():
    model = tabpfn(
        num_classes=4,
        dim=16,
        depths=(1, 1, 1),
        num_heads=(2, 2, 2),
        num_inducing_points=4,
        num_cls_tokens=2,
        decoder_head_dim=8,
        decoder_num_heads=2,
        key=KEY,
    )
    assert isinstance(model, TabPFN)
    assert get_model_cls("tabpfn", modality="tabular") is TabPFN


def test_regressor_factory():
    model = tabpfn_regressor(
        dim=16,
        depths=(1, 1, 1),
        num_heads=(2, 2, 2),
        num_inducing_points=4,
        num_cls_tokens=2,
        num_buckets=16,
        key=KEY,
    )
    assert isinstance(model, TabPFN)
    assert model.task_type == "regression"
    assert isinstance(model.column_label_embedding, layers.LinearLabelEmbedding)
    assert isinstance(model.context_label_embedding, layers.LinearLabelEmbedding)
    assert isinstance(model.head, layers.RegressionDecoder)


def test_v3_variant_factories_accept_overrides():
    classifier = tabpfn_v3_classifier_default(
        num_classes=4,
        dim=16,
        depths=(1, 1, 1),
        num_heads=(2, 2, 2),
        num_inducing_points=4,
        num_cls_tokens=2,
        decoder_head_dim=8,
        decoder_num_heads=2,
        key=KEY,
    )
    regressor = tabpfn_v3_regressor_default(
        dim=16,
        depths=(1, 1, 1),
        num_heads=(2, 2, 2),
        num_inducing_points=4,
        num_cls_tokens=2,
        num_buckets=16,
        key=KEY,
    )

    assert classifier.task_type == "classification"
    assert regressor.task_type == "regression"


def test_constructor_resolves_tabular_layer_names():
    model = _tiny(
        context_block="incontextattentionblock",
        preprocessor_layer="preprocessor",
        label_embedding_layer="labelembedding",
        decoder_layer="attentiondecoder",
    )

    assert isinstance(model.preprocessor, layers.Preprocessor)
    assert isinstance(model.column_label_embedding, layers.LabelEmbedding)
    assert isinstance(model.context_label_embedding, layers.LabelEmbedding)
    assert isinstance(model.head, layers.AttentionDecoder)
    assert isinstance(model.blocks[0].blocks[0], layers.InContextAttentionBlock)
    assert not hasattr(model, "column_target_embedding")
    assert not hasattr(model, "context_target_embedding")


def test_constructor_resolves_regression_layers():
    model = _tiny_regressor()
    assert isinstance(model.column_label_embedding, layers.LinearLabelEmbedding)
    assert isinstance(model.context_label_embedding, layers.LinearLabelEmbedding)
    assert isinstance(model.head, layers.RegressionDecoder)


_RECEIVED_MODES: list[tuple[str, object, object]] = []


@layers.register_embedding("recording_linear_label_embedding", force=True)
class _RecordingLabelEmbedding(layers.LinearLabelEmbedding):
    def __call__(self, y, *, key, inference):
        _RECEIVED_MODES.append(("embedding", key, inference))
        return super().__call__(y, key=key, inference=inference)


@layers.register_decoder("recording_regression_decoder", force=True)
class _RecordingDecoder(layers.RegressionDecoder):
    def __call__(
        self, train_embeddings, test_embeddings, targets, n_train, *, key, inference
    ):
        _RECEIVED_MODES.append(("decoder", key, inference))
        return super().__call__(
            train_embeddings,
            test_embeddings,
            targets,
            n_train,
            key=key,
            inference=inference,
        )


@pytest.mark.parametrize("inference, key", ((True, None), (False, KEY), (None, KEY)))
def test_registered_label_embedding_and_decoder_receive_key_and_mode(inference, key):
    # Same parameters and arithmetic as the built-in regression layers, but
    # ``key`` and ``inference`` are required, as the registry contract allows.
    builtin = _tiny_regressor()
    custom = _tiny_regressor(
        label_embedding_layer="recording_linear_label_embedding",
        decoder_layer="recording_regression_decoder",
    )
    x, _, n_train = _inputs()
    y = jr.normal(jr.PRNGKey(3), (x.shape[0],))

    _RECEIVED_MODES.clear()
    actual = custom(x, y, n_train, key=key, inference=inference)
    received = list(_RECEIVED_MODES)
    _RECEIVED_MODES.clear()

    assert isinstance(custom.column_label_embedding, _RecordingLabelEmbedding)
    assert isinstance(custom.head, _RecordingDecoder)
    assert [name for name, _, _ in received] == ["embedding", "embedding", "decoder"]
    assert all(mode is inference for _, _, mode in received)
    keys = [layer_key for _, layer_key, _ in received]
    if key is None:
        assert all(layer_key is None for layer_key in keys)
    else:
        # Each layer draws from its own key.
        raw = [tuple(np.asarray(jr.key_data(layer_key)).ravel()) for layer_key in keys]
        assert len(set(raw)) == 3
    expected = builtin(x, y, n_train, key=key, inference=inference)
    assert jnp.allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_context_drop_path_schedule():
    model = _tiny(depths=(1, 1, 3), drop_path_rate=0.3)
    blocks = model.blocks[0].blocks

    assert [block.drop_path1.p for block in blocks] == pytest.approx([0.0, 0.15, 0.3])
    assert [block.drop_path2.p for block in blocks] == pytest.approx([0.0, 0.15, 0.3])

    uniform = _tiny(depths=(1, 1, 3), drop_path_rate=0.3, drop_path_uniform=True)
    assert [block.drop_path1.p for block in uniform.blocks[0].blocks] == pytest.approx(
        [0.3, 0.3, 0.3]
    )
