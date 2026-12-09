import re

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import meristax.finetune as mxft
from meristax.finetune.peft.lora import architecture_hash, matches_architecture_hash
from meristax.finetune.serialization import _checkpoint_hash
from meristax.registry import get_model_cls
from meristax.serialization import load_weights, save_model
from meristax.tabular import layers
from meristax.tabular.models import (
    TabPFN,
    tabpfn,
    tabpfn_regressor,
    tabpfn_v3_classifier_default,
    tabpfn_v3_regressor_default,
)
from support.checkpoints import drop_versioned_metadata
from support.parameters import num_parameters
from support.tabpfn import with_signal

KEY = jr.PRNGKey(0)


def _tiny(*, key=KEY, **overrides):
    cfg = {
        "num_classes": 4,
        "dim": 16,
        "depths": (1, 2, 2),
        "num_heads": (2, 2, 2),
        "num_inducing_points": 4,
        "feature_group_size": 3,
        "num_cls_tokens": 2,
        "num_kv_heads_test": 1,
        "decoder_head_dim": 8,
        "decoder_num_heads": 2,
        "mlp_ratio": 2.0,
    }
    cfg.update(overrides)
    return with_signal(TabPFN(**cfg, key=key))


def _tiny_regressor(*, key=KEY, **overrides):
    cfg = {
        "task_type": "regression",
        "num_classes": 0,
        "num_buckets": 16,
        "dim": 16,
        "depths": (1, 2, 2),
        "num_heads": (2, 2, 2),
        "num_inducing_points": 4,
        "feature_group_size": 3,
        "num_cls_tokens": 2,
        "num_kv_heads_test": 1,
        "decoder_head_dim": 8,
        "decoder_num_heads": 2,
        "decoder_use_softmax_scaling": False,
        "mlp_ratio": 2.0,
        "label_embedding_layer": "linearlabelembedding",
        "decoder_layer": "regressiondecoder",
    }
    cfg.update(overrides)
    return with_signal(TabPFN(**cfg, key=key))


def _inputs():
    rows, columns, n_train = 12, 5, 8
    x = jr.normal(jr.PRNGKey(1), (rows, columns))
    y = jr.randint(jr.PRNGKey(2), (rows,), 0, 4)
    return x, y, n_train


def _regression_targets(rows):
    return jr.normal(jr.PRNGKey(3), (rows,))


# Models are immutable PyTrees, so one instance per configuration is shared.
@pytest.fixture(scope="module")
def classifier():
    return _tiny()


@pytest.fixture(scope="module")
def regressor():
    return _tiny_regressor()


# One jit compiles per model structure and static ``n_train``/``inference``: the
# model is a traced argument, so tests that only change parameter or input values
# reuse the compiled forward. Jit compiles TabPFN far faster than eager dispatch.
@eqx.filter_jit
def _forward(model, x, y, n_train, key=KEY, inference=True):
    return model(x, y, n_train, key=key, inference=inference)


def test_forward_with_static_n_train_returns_finite_test_row_logits(classifier):
    x, y, n_train = _inputs()

    out = _forward(classifier, x, y, n_train)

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
    # A single training row and a constant column.
    x = jnp.array(
        [
            [1.0, 2.0, 3.0],
            [2.0, 2.0, 4.0],
            [3.0, 2.0, 5.0],
            [4.0, 2.0, 6.0],
        ]
    )
    y = jnp.array([0, 1, 2, 3])

    def forward(inputs):
        return model(inputs, y, n_train=1, key=KEY, inference=True)

    out, gradients = jax.jit(
        lambda inputs: (forward(inputs), jax.grad(lambda v: forward(v).sum())(inputs))
    )(x)

    assert bool(jnp.all(jnp.isfinite(out)))
    assert bool(jnp.all(jnp.isfinite(gradients)))


def test_norms_match_tabpfn_v3_weight_only_rmsnorm(classifier):
    # TabPFN v3 builds nn.RMSNorm without eps (tabpfn 10.3.0, tabpfn_v3.py lines
    # 1705-1710), which torch resolves to torch.finfo(torch.float32).eps for
    # float32 and lower-precision inputs; nn.RMSNorm has no bias (lines 521-537).
    factory_built = tabpfn_v3_regressor_default(
        dim=16,
        depths=(1, 1, 1),
        num_heads=(2, 2, 2),
        num_inducing_points=4,
        num_cls_tokens=2,
        num_buckets=16,
        key=KEY,
    )
    for model in (classifier, factory_built):
        norms = [
            node
            for node in jax.tree.leaves(
                model, is_leaf=lambda node: isinstance(node, eqx.nn.RMSNorm)
            )
            if isinstance(node, eqx.nn.RMSNorm)
        ]
        assert norms
        assert {norm.eps for norm in norms} == {float(np.finfo(np.float32).eps)}
        assert all(norm.bias is None for norm in norms)


# Parameters of the upstream default checkpoints (Prior-Labs/tabpfn_3 at
# e923ba9b, tabpfn-v3-{classifier,regressor}-v3_default.ckpt, sha256 d0d865d5...
# and 311ce18d...), counted after tabpfn 8.1.0's load_model. Each includes the
# column aggregator's 8 RoPE frequencies, which Meristax computes; the
# regression_borders buffer is not a parameter.
@pytest.mark.parametrize(
    "factory, upstream_parameters",
    [
        (tabpfn_v3_classifier_default, 53_153_144),
        (tabpfn_v3_regressor_default, 58_274_944),
    ],
    ids=["classifier", "regressor"],
)
def test_default_models_have_the_reference_parameter_count(
    factory, upstream_parameters
):
    model = eqx.filter_eval_shape(factory)
    assert num_parameters(model) == upstream_parameters - 8


_NORM_BIAS = re.compile(r"\.norm(_q|_kv|_mlp)?\.bias$")


def _load_older_layout(path, *, versioned):
    # Earlier versions built the norms as eqx.nn.RMSNorm, whose bias stayed zero.
    stored = _tiny(norm_layer="rmsnorm")
    save_model(path, stored, {}, compression=False)
    if not versioned:
        # The published TabPFN archives are schema-less weight streams.
        drop_versioned_metadata(path)
    return stored, load_weights(_tiny(key=jr.PRNGKey(1)), path=path)


@pytest.mark.filterwarnings("ignore:.*v2-alpha checkpoint:RuntimeWarning")
@pytest.mark.parametrize("versioned", [True, False], ids=["versioned", "schema_less"])
def test_load_weights_drops_the_zero_norm_biases_older_checkpoints_store(
    tmp_path, versioned
):
    stored, loaded = _load_older_layout(tmp_path / "model", versioned=versioned)

    kept = [
        leaf
        for path, leaf in jax.tree.leaves_with_path(stored)
        if eqx.is_array(leaf) and not _NORM_BIAS.search(jax.tree_util.keystr(path))
    ]
    restored = jax.tree.leaves(eqx.filter(loaded, eqx.is_array))
    assert len(restored) == len(kept)
    for expected, actual in zip(kept, restored, strict=True):
        assert jnp.array_equal(actual, expected)
    x, y, n_train = _inputs()
    np.testing.assert_allclose(
        _forward(loaded, x, y, n_train),
        _forward(stored, x, y, n_train),
        rtol=1e-6,
        atol=1e-6,
    )


def test_hashes_of_the_older_layout_still_identify_the_model(tmp_path):
    # Fine-tuning bundles and adapters record these hashes of their base model.
    stored, loaded = _load_older_layout(tmp_path / "model", versioned=True)

    assert _checkpoint_hash(loaded) != _checkpoint_hash(stored)
    assert _checkpoint_hash(loaded, legacy_layout=True) == _checkpoint_hash(stored)
    assert architecture_hash(loaded) != architecture_hash(stored)
    assert matches_architecture_hash(architecture_hash(stored), loaded)


def test_load_weights_rejects_a_trained_norm_bias(tmp_path):
    stored = _tiny(norm_layer="rmsnorm")
    stored = eqx.tree_at(
        lambda model: model.norm.bias, stored, replace_fn=lambda b: b + 0.5
    )
    save_model(tmp_path / "model", stored, {}, compression=False)

    with pytest.raises(ValueError, match=r"\.norm\.bias differs"):
        load_weights(_tiny(), path=tmp_path / "model")


def test_load_delta_rejects_a_trained_norm_bias(tmp_path):
    old_base, base = _load_older_layout(tmp_path / "model", versioned=True)
    old_trained = eqx.tree_at(
        lambda model: model.norm.bias, old_base, replace_fn=lambda b: b + 0.5
    )
    path = tmp_path / "full.eqft"
    mxft.save_delta(
        old_trained, path, base_model=old_base, spec=mxft.TrainableSpec(mode="full")
    )

    with pytest.raises(
        mxft.FineTuneBundleError,
        match=r"changes norm\.bias, which Meristax no longer stores",
    ):
        mxft.load_delta(base, path)


def test_regressor_forward_shape_and_finite(regressor):
    x, _, n_train = _inputs()
    out = _forward(regressor, x, _regression_targets(x.shape[0]), n_train)
    assert out.shape == (x.shape[0] - n_train, 16)
    assert bool(jnp.all(jnp.isfinite(out)))


def test_regressor_exposes_regression_borders(classifier, regressor):
    borders = regressor.regression_borders

    assert borders.shape == (17,)
    assert jnp.array_equal(borders, layers.regression_borders(16))
    assert (borders[0], borders[-1]) == (-128.0, 128.0)
    with pytest.raises(ValueError, match="regression"):
        _ = classifier.regression_borders


def test_regressor_logits_decode_to_raw_target_values(regressor):
    x, _, n_train = _inputs()
    y_train = 3.0 + 2.0 * jr.normal(jr.PRNGKey(3), (n_train,))
    y_mean, y_std = y_train.mean(), y_train.std() + 1e-20
    borders = regressor.regression_borders * y_std + y_mean

    logits = _forward(regressor, x, (y_train - y_mean) / y_std, n_train, key=None)
    mean = layers.bar_distribution_mean(logits, borders)
    low = layers.bar_distribution_quantile(logits, 0.1, borders)
    high = layers.bar_distribution_quantile(logits, 0.9, borders)

    assert mean.shape == low.shape == high.shape == (x.shape[0] - n_train,)
    assert bool(jnp.all(jnp.isfinite(mean)))
    assert bool(jnp.all(low < high))


def test_features_and_forward_features_shapes(classifier):
    x, y, n_train = _inputs()

    @eqx.filter_jit
    def endpoints(model, x, y):
        return (
            model.features(x, y, n_train, key=KEY, inference=True),
            model.forward_features(x, y, n_train, key=KEY, inference=True),
        )

    features, forward = endpoints(classifier, x, y)

    assert features.shape == (x.shape[0], classifier.context_dim)
    assert forward["x_prenorm"].shape == features.shape
    assert forward["x_norm_train"].shape == (n_train, classifier.context_dim)
    assert forward["x_norm_test"].shape == (
        x.shape[0] - n_train,
        classifier.context_dim,
    )
    assert bool(jnp.all(jnp.isfinite(features)))
    assert bool(jnp.all(jnp.isfinite(forward["x_norm_test"])))


def test_intermediate_features_shapes(classifier):
    x, y, n_train = _inputs()

    intermediates = eqx.filter_jit(
        lambda model, x, y: model.intermediate_features(
            x, y, n_train, key=KEY, inference=True, n_last_blocks=2
        )
    )(classifier, x, y)

    assert len(intermediates) == 2
    assert intermediates[-1].shape == (x.shape[0], classifier.context_dim)
    assert bool(jnp.all(jnp.isfinite(intermediates[-1])))


def test_forward_handles_nan_and_inf(classifier):
    x, y, n_train = _inputs()
    x = np.array(x)
    x[0, 0], x[3, 2], x[5, 1] = np.nan, np.inf, -np.inf
    out = _forward(classifier, jnp.asarray(x), y, n_train)
    assert bool(jnp.all(jnp.isfinite(out)))


@pytest.mark.parametrize(
    ("task_type", "y", "expected"),
    [
        # TabPFN-3 imputes the mean of the finite training targets.
        ("regression", [0.0, np.nan, 3.0, np.inf], [0.0, 1.5, 3.0, 1.5]),
        # Classification rounds imputed positions up.
        ("classification", [0.0, np.nan, 3.0, -np.inf], [0.0, 2.0, 3.0, 2.0]),
        # No finite target falls back to zero.
        ("regression", [np.nan, np.inf, -np.inf], [0.0, 0.0, 0.0]),
    ],
)
def test_train_target_imputation_matches_tabpfn3(task_type, y, expected):
    from meristax.tabular.models.tabpfn import _impute_train_targets

    out = _impute_train_targets(jnp.asarray(y, dtype=jnp.float32), task_type)

    np.testing.assert_array_equal(np.asarray(out), np.asarray(expected, np.float32))


def test_integer_train_labels_pass_through_imputation():
    from meristax.tabular.models.tabpfn import _impute_train_targets

    labels = jnp.array([0, 3, 1], dtype=jnp.int32)
    out = _impute_train_targets(labels, "classification")

    assert out.dtype == jnp.int32
    assert jnp.array_equal(out, labels)


def test_regressor_imputes_non_finite_train_targets_with_their_mean(regressor):
    x, _, n_train = _inputs()
    y = np.asarray(_regression_targets(x.shape[0]))
    y_bad = y.copy()
    y_bad[1], y_bad[4], y_bad[6] = np.nan, np.inf, -np.inf
    y_bad[n_train:] = np.nan
    finite_train = np.isfinite(y_bad[:n_train])
    y_imputed = y_bad.copy()
    y_imputed[:n_train][~finite_train] = y_bad[:n_train][finite_train].mean()

    out = _forward(regressor, x, jnp.asarray(y_bad), n_train)
    expected = _forward(regressor, x, jnp.asarray(y_imputed), n_train)

    assert bool(jnp.all(jnp.isfinite(out)))
    assert jnp.allclose(out, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("task_type", ["classification", "regression"])
def test_forward_replaces_non_finite_outputs_like_tabpfn3(
    task_type, classifier, regressor
):
    x, y, n_train = _inputs()
    if task_type == "classification":
        # A NaN query bias turns every decoder logit into NaN.
        model = eqx.tree_at(
            lambda m: m.head.q_proj.bias,
            classifier,
            jnp.full_like(classifier.head.q_proj.bias, jnp.nan),
        )
        expected_first = jnp.zeros((model.num_classes,))
    else:
        y = _regression_targets(x.shape[0])
        bias = regressor.head.fc2.bias.at[0].set(jnp.nan).at[1].set(jnp.inf)
        model = eqx.tree_at(
            lambda m: m.head.fc2.bias, regressor, bias.at[2].set(-jnp.inf)
        )
        info = jnp.finfo(jnp.float32)
        expected_first = jnp.array([0.0, info.max, info.min])

    out = _forward(model, x, y, n_train)

    # torch.nan_to_num(out, nan=0.0): NaN -> 0, +/-inf -> dtype max/min.
    assert bool(jnp.all(jnp.isfinite(out)))
    width = expected_first.shape[0]
    assert jnp.array_equal(
        out[:, :width], jnp.broadcast_to(expected_first, (out.shape[0], width))
    )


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


def test_constructor_resolves_tabular_layer_names(regressor):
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
    # ``_tiny_regressor`` names the regression layers explicitly.
    assert isinstance(regressor.column_label_embedding, layers.LinearLabelEmbedding)
    assert isinstance(regressor.context_label_embedding, layers.LinearLabelEmbedding)
    assert isinstance(regressor.head, layers.RegressionDecoder)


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
def test_registered_label_embedding_and_decoder_receive_key_and_mode(
    inference, key, regressor
):
    # Same parameters and arithmetic as the built-in regression layers, but
    # ``key`` and ``inference`` are required, as the registry contract allows.
    custom = _tiny_regressor(
        label_embedding_layer="recording_linear_label_embedding",
        decoder_layer="recording_regression_decoder",
    )
    x, _, n_train = _inputs()
    y = _regression_targets(x.shape[0])

    # A fresh jit per case retraces, so the recording layers always run; the keys
    # they receive leave the trace as outputs.
    def run(x, y, key):
        _RECEIVED_MODES.clear()
        out = custom(x, y, n_train, key=key, inference=inference)
        return out, [layer_key for _, layer_key, _ in _RECEIVED_MODES]

    actual, keys = jax.jit(run)(x, y, key)
    received = list(_RECEIVED_MODES)
    _RECEIVED_MODES.clear()

    assert isinstance(custom.column_label_embedding, _RecordingLabelEmbedding)
    assert isinstance(custom.head, _RecordingDecoder)
    assert [name for name, _, _ in received] == ["embedding", "embedding", "decoder"]
    assert all(mode is inference for _, _, mode in received)
    if key is None:
        assert all(layer_key is None for layer_key in keys)
    else:
        # Each layer draws from its own key.
        raw = [tuple(np.asarray(jr.key_data(layer_key)).ravel()) for layer_key in keys]
        assert len(set(raw)) == 3
    expected = _forward(regressor, x, y, n_train, key=key, inference=inference)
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
