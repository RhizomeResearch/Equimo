"""Model merging tests: interpolation, soups, task vectors, and statistic merges."""

from __future__ import annotations

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import numpy as np
import pytest

import meristax.finetune as mxft
from meristax.finetune.merging import _solve_regmean_system

from finetune.fixtures import assert_tree_allclose, flat_graph_tagger


def _shift_head(model, value: float):
    return eqx.tree_at(
        lambda m: m.head.weight,
        model,
        model.head.weight + value,
    )


def test_wise_ft_endpoints(tiny_vision_transformer):
    tuned = _shift_head(tiny_vision_transformer, 1.0)

    alpha0 = mxft.interpolate_models(
        tiny_vision_transformer,
        tuned,
        alpha=0.0,
        include_head=True,
    )
    alpha1 = mxft.interpolate_models(
        tiny_vision_transformer,
        tuned,
        alpha=1.0,
        include_head=True,
    )

    assert_tree_allclose(alpha0, tiny_vision_transformer)
    assert_tree_allclose(alpha1, tuned)


def test_uniform_soup_arithmetic_mean(tiny_vision_transformer):
    model_a = _shift_head(tiny_vision_transformer, 1.0)
    model_b = _shift_head(tiny_vision_transformer, 3.0)

    soup = mxft.uniform_soup([model_a, model_b], include_head=True)

    expected = tiny_vision_transformer.head.weight + 2.0
    assert jnp.allclose(soup.head.weight, expected)


def test_greedy_soup_uses_score_function(tiny_vision_transformer):
    calls = []

    def score_fn(model):
        calls.append(model)
        return float(jnp.sum(model.head.weight))

    models = [
        tiny_vision_transformer,
        _shift_head(tiny_vision_transformer, 1.0),
        _shift_head(tiny_vision_transformer, -10.0),
    ]

    _, selected = mxft.greedy_soup(models, score_fn)

    assert selected == (0, 1)
    assert len(calls) == 3


def test_greedy_soup_preserves_equal_model_weights():
    models = [jnp.array(0.0), jnp.array(1.0), jnp.array(2.0)]

    soup, selected = mxft.greedy_soup(models, lambda model: float(model))

    assert selected == (0, 1, 2)
    assert float(soup) == 1.0


def test_greedy_soup_config_starts_from_best_model(tiny_vision_transformer):
    models = [
        tiny_vision_transformer,
        _shift_head(tiny_vision_transformer, 10.0),
        _shift_head(tiny_vision_transformer, 5.0),
    ]

    _, selected = mxft.greedy_soup(
        models,
        lambda model: float(jnp.sum(model.head.weight)),
        config=mxft.GreedySoupConfig(),
    )

    assert selected == (1,)


def test_greedy_soup_config_preserves_equal_model_weights():
    models = [jnp.array(1.0), jnp.array(-2.0), jnp.array(2.5)]

    soup, selected = mxft.greedy_soup(
        models,
        lambda model: -abs(float(model)),
        config=mxft.GreedySoupConfig(),
    )

    assert selected == (0, 1, 2)
    assert float(soup) == 0.5


def test_task_vector_reconstructs_tuned_model(tiny_vision_transformer):
    tuned = _shift_head(tiny_vision_transformer, 1.0)
    vector = mxft.task_vector(tiny_vision_transformer, tuned, include_head=True)

    reconstructed = mxft.apply_task_vector(tiny_vision_transformer, vector, scale=1.0)

    assert_tree_allclose(reconstructed, tuned)


def test_wise_ft_config_controls_alpha_and_head_inclusion(tiny_vision_transformer):
    tuned = _shift_head(tiny_vision_transformer, 4.0)

    merged = mxft.interpolate_models(
        tiny_vision_transformer,
        tuned,
        config=mxft.WiSEFTConfig(alpha=0.25, include_head=True),
    )

    assert jnp.allclose(
        merged.head.weight,
        tiny_vision_transformer.head.weight + 1.0,
    )


def test_wise_ft_head_policy_controls_classifier_leaves(tiny_vision_transformer):
    tuned = _shift_head(tiny_vision_transformer, 4.0)

    zero_shot_head = mxft.interpolate_models(
        tiny_vision_transformer,
        tuned,
        config=mxft.WiSEFTConfig(
            alpha=1.0,
            include_head=True,
            head_policy="use_zero_shot",
        ),
    )
    finetuned_head = mxft.interpolate_models(
        tiny_vision_transformer,
        tuned,
        config=mxft.WiSEFTConfig(alpha=0.0, head_policy="use_finetuned"),
    )

    assert jnp.allclose(zero_shot_head.head.weight, tiny_vision_transformer.head.weight)
    assert jnp.allclose(finetuned_head.head.weight, tuned.head.weight)

    with pytest.raises(ValueError, match="head_policy"):
        mxft.interpolate_models(
            tiny_vision_transformer,
            tuned,
            config=mxft.WiSEFTConfig(head_policy="unknown"),
        )


def test_wise_ft_non_strict_shapes_skip_incompatible_leaves(tiny_vision_transformer):
    tuned = eqx.tree_at(
        lambda model: model.head.weight,
        tiny_vision_transformer,
        jnp.ones((3, 4), dtype=tiny_vision_transformer.head.weight.dtype),
    )

    with pytest.raises(ValueError, match="different shapes"):
        mxft.interpolate_models(
            tiny_vision_transformer,
            tuned,
            include_head=True,
        )

    merged = mxft.interpolate_models(
        tiny_vision_transformer,
        tuned,
        config=mxft.WiSEFTConfig(
            alpha=1.0,
            include_head=True,
            strict_shapes=False,
            require_same_architecture_hash=False,
        ),
    )

    assert jnp.array_equal(merged.head.weight, tiny_vision_transformer.head.weight)


def test_uniform_soup_config_controls_weights(tiny_vision_transformer):
    model_a = _shift_head(tiny_vision_transformer, 1.0)
    model_b = _shift_head(tiny_vision_transformer, 3.0)

    soup = mxft.uniform_soup(
        [model_a, model_b],
        include_head=True,
        config=mxft.UniformSoupConfig(weights=(1.0, 3.0)),
    )

    assert jnp.allclose(soup.head.weight, tiny_vision_transformer.head.weight + 2.5)


def test_task_vector_rejects_different_base_checkpoint(tiny_vision_transformer):
    tuned = _shift_head(tiny_vision_transformer, 1.0)
    vector = mxft.task_vector(tiny_vision_transformer, tuned, include_head=True)
    other_base = tiny_vision_transformer.__class__(key=jr.PRNGKey(123))

    with pytest.raises(ValueError, match="base checkpoint mismatch"):
        mxft.apply_task_vector(other_base, vector)


def test_task_vector_records_logical_id_lineage(tiny_vision_transformer):
    tuned = _shift_head(tiny_vision_transformer, 1.0)
    vector = mxft.task_vector(tiny_vision_transformer, tuned, include_head=True)
    bundle = mxft.task_vector_bundle(vector, method="task_vector")

    assert vector.logical_id_table_hash
    assert bundle.lineage.logical_id_table_hash == vector.logical_id_table_hash
    assert bundle.lineage.base_value_hash == vector.base_checkpoint_hash

    incompatible = mxft.TaskVector(
        delta=vector.delta,
        include_head=vector.include_head,
        base_architecture_hash=vector.base_architecture_hash,
        base_checkpoint_hash=vector.base_checkpoint_hash,
        logical_id_table_hash="different-logical-id-table",
    )
    with pytest.raises(ValueError, match="logical-ID table mismatch"):
        mxft.apply_task_vector(tiny_vision_transformer, incompatible)


def test_uniform_soup_rejects_declared_base_hash_mismatch():
    model_a = {
        "w": jnp.array([1.0]),
        "metadata": {"base_checkpoint_hash": "base-a"},
    }
    model_b = {
        "w": jnp.array([2.0]),
        "metadata": {"base_checkpoint_hash": "base-b"},
    }

    with pytest.raises(ValueError, match="same base checkpoint"):
        mxft.uniform_soup([model_a, model_b], config=mxft.UniformSoupConfig())


def test_ties_merge_rejects_different_base_checkpoints(tiny_vision_transformer):
    other_base = tiny_vision_transformer.__class__(key=jr.PRNGKey(123))
    vector_a = mxft.task_vector(
        tiny_vision_transformer,
        _shift_head(tiny_vision_transformer, 1.0),
        include_head=True,
    )
    vector_b = mxft.task_vector(
        other_base,
        _shift_head(other_base, 1.0),
        include_head=True,
    )

    with pytest.raises(ValueError, match="same base checkpoint"):
        mxft.ties_merge([vector_a, vector_b])


def _shifted(model, value):
    return jtu.tree_map(
        lambda leaf: leaf + value if eqx.is_inexact_array(leaf) else leaf, model
    )


def test_merges_read_heads_from_the_tagger(flat_graph_model):
    tuned = _shifted(flat_graph_model, 1.0)

    mixed = mxft.interpolate_models(
        flat_graph_model, tuned, alpha=0.5, tagger=flat_graph_tagger
    )
    soup = mxft.uniform_soup(
        [flat_graph_model, tuned], include_head=False, tagger=flat_graph_tagger
    )
    by_path = mxft.interpolate_models(flat_graph_model, tuned, alpha=0.5)

    for merged in (mixed, soup):
        assert jnp.array_equal(
            merged.modules["head.fc"].weight, flat_graph_model.modules["head.fc"].weight
        )
        assert jnp.allclose(
            merged.modules["norm"].weight, flat_graph_model.modules["norm"].weight + 0.5
        )
    # The path ``head.fc`` is one key, which the path rule does not read as a head.
    assert jnp.allclose(
        by_path.modules["head.fc"].weight,
        flat_graph_model.modules["head.fc"].weight + 0.5,
    )


def test_task_vectors_apply_only_with_the_tagger_they_were_extracted_with(
    flat_graph_model,
):
    tuned = _shifted(flat_graph_model, 1.0)
    vector = mxft.task_vector(flat_graph_model, tuned, tagger=flat_graph_tagger)

    applied = mxft.apply_task_vector(flat_graph_model, vector, tagger=flat_graph_tagger)

    assert jnp.allclose(applied.modules["norm"].bias, tuned.modules["norm"].bias)
    assert jnp.array_equal(
        applied.modules["head.fc"].bias, flat_graph_model.modules["head.fc"].bias
    )
    with pytest.raises(ValueError, match="architecture mismatch"):
        mxft.apply_task_vector(flat_graph_model, vector)


def test_task_vectors_read_heads_from_the_tagger_a_model_declares(
    flat_graph_model, declared_flat_graph_model
):
    declared = mxft.task_vector(
        declared_flat_graph_model, _shifted(declared_flat_graph_model, 1.0)
    )
    explicit = mxft.task_vector(
        flat_graph_model, _shifted(flat_graph_model, 1.0), tagger=flat_graph_tagger
    )

    applied = mxft.apply_task_vector(declared_flat_graph_model, declared)

    assert declared.base_architecture_hash == explicit.base_architecture_hash
    assert declared.base_checkpoint_hash == explicit.base_checkpoint_hash
    assert jnp.array_equal(
        applied.modules["head.fc"].weight,
        declared_flat_graph_model.modules["head.fc"].weight,
    )


@pytest.mark.parametrize("ridge", (0.01, 1.0))
def test_regmean_cholesky_residual_and_gradients(ridge):
    a = jr.normal(jr.PRNGKey(0), (8, 8))
    system = a @ a.T + ridge * jnp.eye(8)
    rhs = jr.normal(jr.PRNGKey(1), (3, 8))
    solve = lambda s, w: _solve_regmean_system(s, w, solver="cholesky")

    def reference(s, w):
        factor = jnp.linalg.cholesky(s)
        return jnp.linalg.solve(factor.T, jnp.linalg.solve(factor, w.T)).T

    expected_solution = reference(system, rhs)
    actual = jax.jit(solve)(system, rhs)
    assert actual.dtype == rhs.dtype
    assert jnp.allclose(actual, expected_solution, rtol=1e-5, atol=1e-5)
    residual = jnp.linalg.norm(actual @ system - rhs)
    scale = jnp.linalg.norm(actual) * jnp.linalg.norm(system) + jnp.linalg.norm(rhs)
    assert residual / scale < 1e-6
    grads = jax.grad(lambda s, w: jnp.square(solve(s, w)).mean(), argnums=(0, 1))(
        system, rhs
    )
    # Different float32 solve algorithms lose different low-order bits through
    # cancellation in the ill-conditioned case. Use an independent float64
    # derivative of X S = W and compare the full gradient norms instead.
    system64 = np.asarray(system, dtype=np.float64)
    rhs64 = np.asarray(rhs, dtype=np.float64)
    solution64 = np.linalg.solve(system64.T, rhs64.T).T
    grad_rhs64 = np.linalg.solve(system64, (2 * solution64 / solution64.size).T).T
    grad_system64 = -solution64.T @ grad_rhs64
    # Cholesky symmetrizes its input, so its system gradient is symmetric.
    grad_system64 = (grad_system64 + grad_system64.T) / 2
    for value, expected in zip(grads, (grad_system64, grad_rhs64), strict=True):
        assert value.dtype == rhs.dtype
        assert jnp.all(jnp.isfinite(value))
        error = np.linalg.norm(np.asarray(value, dtype=np.float64) - expected)
        assert error / np.linalg.norm(expected) < 1e-5

    grad_system, grad_rhs = (np.asarray(value, dtype=np.float64) for value in grads)
    solution = np.asarray(actual, dtype=np.float64)
    loss_gradient = 2 * solution / solution.size
    residual = np.linalg.norm(grad_rhs @ system64.T - loss_gradient)
    scale = np.linalg.norm(grad_rhs) * np.linalg.norm(system64) + np.linalg.norm(
        loss_gradient
    )
    assert residual / scale < 1e-6
    product = solution.T @ grad_rhs
    residual = np.linalg.norm(grad_system + (product + product.T) / 2)
    scale = np.linalg.norm(grad_system) + np.linalg.norm(solution) * np.linalg.norm(
        grad_rhs
    )
    assert residual / scale < 1e-6
    batched = jax.vmap(solve)(jnp.stack((system, system)), jnp.stack((rhs, rhs)))
    assert jnp.allclose(batched, expected_solution[None], rtol=1e-5, atol=1e-5)


def test_regmean_cholesky_non_positive_definite_remains_nan():
    system = jnp.diag(jnp.array([-1.0, 1.0]))
    actual = _solve_regmean_system(system, jnp.ones((1, 2)), solver="cholesky")
    assert jnp.all(jnp.isnan(actual))


def test_task_vector_transforms_trace_and_keep_head_deltas(tiny_vision_transformer):
    """TIES, DARE, and Breadcrumbs trace as one program and keep the head deltas.

    Value semantics of each transform are pinned by the dedicated tests below.
    One jit compiles the chain once instead of once per eager op and leaf shape.
    """
    vector = mxft.task_vector(
        tiny_vision_transformer, tiny_vision_transformer, include_head=True
    )

    @eqx.filter_jit
    def transform(delta):
        traced = replace(vector, delta=delta)
        ties = mxft.ties_merge([traced, traced], density=1.0)
        dare = mxft.dare_task_vector(ties, drop_rate=0.0, key=jr.PRNGKey(0))
        breadcrumbs = mxft.breadcrumbs_task_vector(dare)
        return breadcrumbs.delta, breadcrumbs.include_head

    delta, include_head = transform(vector.delta)

    assert include_head is True
    assert jtu.tree_structure(delta) == jtu.tree_structure(vector.delta)
    assert delta.head.weight.shape == tiny_vision_transformer.head.weight.shape


def test_ties_default_global_density_scope_differs_from_per_tensor():
    vector = mxft.TaskVector(
        delta={
            "large": jnp.array([100.0, 1.0]),
            "small": jnp.array([0.9, 0.8]),
        },
        include_head=True,
        base_architecture_hash="arch",
        base_checkpoint_hash="base",
    )

    global_merged = mxft.ties_merge([vector], config=mxft.TIESConfig(density=0.5))
    per_tensor_merged = mxft.ties_merge(
        [vector],
        config=mxft.TIESConfig(density=0.5, density_scope="per_tensor"),
    )

    assert jnp.allclose(global_merged.delta["large"], jnp.array([100.0, 1.0]))
    assert jnp.allclose(global_merged.delta["small"], jnp.array([0.0, 0.0]))
    assert jnp.allclose(per_tensor_merged.delta["large"], jnp.array([100.0, 0.0]))
    assert jnp.allclose(per_tensor_merged.delta["small"], jnp.array([0.9, 0.0]))


def test_dare_config_seed_matches_explicit_key():
    vector = mxft.TaskVector(
        delta=(jnp.arange(6.0),),
        include_head=True,
        base_architecture_hash="arch",
        base_checkpoint_hash="base",
    )

    from_config = mxft.dare_task_vector(
        vector,
        config=mxft.DARETransform(drop_rate=0.5, seed=7),
    )
    from_key = mxft.dare_task_vector(vector, drop_rate=0.5, key=jr.PRNGKey(7))

    assert jnp.array_equal(from_config.delta[0], from_key.delta[0])


def test_dare_global_scope_uses_one_flat_mask():
    vector = mxft.TaskVector(
        delta=(jnp.arange(1.0, 5.0), jnp.arange(5.0, 9.0)),
        include_head=True,
        base_architecture_hash="arch",
        base_checkpoint_hash="base",
    )

    masked = mxft.dare_task_vector(
        vector,
        config=mxft.DARETransform(
            drop_rate=0.5,
            rescale=False,
            seed=11,
            scope="global",
        ),
    )
    mask = jr.bernoulli(jr.PRNGKey(11), 0.5, (8,))

    assert jnp.array_equal(masked.delta[0], jnp.where(mask[:4], vector.delta[0], 0))
    assert jnp.array_equal(masked.delta[1], jnp.where(mask[4:], vector.delta[1], 0))


def test_dare_requires_key_or_config_seed():
    vector = mxft.TaskVector(delta=(jnp.arange(3.0),))

    with pytest.raises(ValueError, match="key or DARETransform.seed"):
        mxft.dare_task_vector(vector)


def test_breadcrumbs_masks_middle_magnitudes_and_validates_config():
    vector = mxft.TaskVector(delta=jnp.array([0.1, 0.2, 1.0, 100.0]))

    masked = mxft.breadcrumbs_task_vector(
        vector,
        bottom_fraction=0.25,
        top_fraction=0.25,
    )

    assert jnp.allclose(masked.delta, jnp.array([0.0, 0.2, 1.0, 0.0]))
    with pytest.raises(ValueError, match="rescale"):
        mxft.breadcrumbs_task_vector(
            vector,
            config=mxft.BreadcrumbsConfig(rescale=True),
        )
    with pytest.raises(ValueError, match="less than 1"):
        mxft.breadcrumbs_task_vector(
            vector,
            config=mxft.BreadcrumbsConfig(bottom_fraction=0.5, top_fraction=0.5),
        )


def test_fisher_and_regmean_require_external_statistics(tiny_vision_transformer):
    with pytest.raises(ValueError, match="Fisher statistics"):
        mxft.fisher_merge([tiny_vision_transformer])

    with pytest.raises(ValueError, match="covariance statistics"):
        mxft.regmean_merge([tiny_vision_transformer])


def test_fisher_merge_uses_supplied_diagonal_statistics():
    merged = mxft.fisher_merge(
        [jnp.array([1.0, 3.0]), jnp.array([3.0, 5.0])],
        [jnp.array([1.0, 3.0]), jnp.array([3.0, 1.0])],
    )

    assert jnp.allclose(merged, jnp.array([2.5, 3.5]))


def test_fisher_merge_normalizes_fisher_trees_when_configured():
    models = [
        {"w": jnp.array([0.0]), "b": jnp.array([0.0])},
        {"w": jnp.array([10.0]), "b": jnp.array([10.0])},
    ]
    fishers = [
        {"w": jnp.array([100.0]), "b": jnp.array([0.0])},
        {"w": jnp.array([1.0]), "b": jnp.array([0.0])},
    ]

    normalized = mxft.fisher_merge(models, fishers)
    raw = mxft.fisher_merge(
        models,
        fishers,
        config=mxft.FisherMergeConfig(normalize_fisher=False),
    )

    assert jnp.allclose(normalized["w"], jnp.array([5.0]))
    assert jnp.allclose(normalized["b"], jnp.array([0.0]))
    assert jnp.allclose(raw["w"], jnp.array([10.0 / 101.0]))


def test_regmean_merge_uses_input_covariances():
    model_a = jnp.array([[1.0, 2.0]])
    model_b = jnp.array([[3.0, 4.0]])
    covariance_a = jnp.eye(2) * 2.0
    covariance_b = jnp.eye(2)

    merged = mxft.regmean_merge(
        [model_a, model_b],
        [covariance_a, covariance_b],
        ridge=0.0,
    )

    assert jnp.allclose(merged, jnp.array([[5.0 / 3.0, 8.0 / 3.0]]))


def test_regmean_alternate_solvers_match_solve():
    model_a = jnp.array([[1.0, 2.0]])
    model_b = jnp.array([[3.0, 4.0]])
    covariance_a = jnp.array([[2.0, 0.2], [0.2, 1.5]])
    covariance_b = jnp.array([[1.0, 0.1], [0.1, 1.0]])

    expected = mxft.regmean_merge(
        [model_a, model_b],
        [covariance_a, covariance_b],
        config=mxft.RegMeanConfig(solver="solve"),
    )

    for solver in ("cholesky", "svd"):
        merged = mxft.regmean_merge(
            [model_a, model_b],
            [covariance_a, covariance_b],
            config=mxft.RegMeanConfig(solver=solver),
        )
        assert jnp.allclose(merged, expected, atol=1e-5)


def test_regmean_non_matrix_leaves_use_mean_policy():
    merged = mxft.regmean_merge(
        [
            {"bias": jnp.array([1.0, 3.0])},
            {"bias": jnp.array([3.0, 5.0])},
        ],
        [
            {"bias": jnp.array([1.0, 100.0])},
            {"bias": jnp.array([100.0, 1.0])},
        ],
    )

    assert jnp.allclose(merged["bias"], jnp.array([2.0, 4.0]))


def test_regmean_rejects_unsupported_config_variants():
    model = jnp.array([[1.0, 2.0]])
    covariance = jnp.eye(2)

    with pytest.raises(ValueError, match="covariance_normalization"):
        mxft.regmean_merge(
            [model, model],
            [covariance, covariance],
            config=mxft.RegMeanConfig(covariance_normalization="sample_mean"),
        )

    with pytest.raises(ValueError, match="covariance leaves"):
        mxft.regmean_merge(
            [model, model],
            [model, model],
            config=mxft.RegMeanConfig(non_matrix_policy="error"),
        )


def _vector(delta, *, logical_id_table_hash: str = "logical-ids"):
    return mxft.TaskVector(
        delta=delta,
        include_head=True,
        base_architecture_hash="arch",
        base_checkpoint_hash="base",
        logical_id_table_hash=logical_id_table_hash,
    )


def test_modern_merges_reject_logical_id_table_mismatch():
    vector_a = _vector({"w": jnp.array([1.0])})
    vector_b = _vector(
        {"w": jnp.array([2.0])},
        logical_id_table_hash="other-logical-ids",
    )

    with pytest.raises(ValueError, match="logical-ID table"):
        mxft.knots_task_vector([vector_a, vector_b])


def test_knots_shared_left_basis_merge_and_metadata():
    vector_a = _vector({"w": jnp.array([[1.0, 0.0], [0.0, 0.0]])})
    vector_b = _vector({"w": jnp.array([[2.0, 0.0], [0.0, 0.0]])})

    merged = mxft.knots_task_vector(
        [vector_a, vector_b],
        config=mxft.KnOTSConfig(rank=1),
    )

    assert jnp.allclose(merged.delta["w"], jnp.array([[1.5, 0.0], [0.0, 0.0]]))
    assert merged.metadata["basis_policy"] == "shared_left_svd"
    assert merged.metadata["orientation"] == "out_in"


def test_knots_rejects_unsupported_orientation():
    vector = _vector({"w": jnp.eye(2)})

    with pytest.raises(ValueError, match="orientation"):
        mxft.knots_task_vector(
            [vector],
            config=mxft.KnOTSConfig(orientation="in_out"),
        )
