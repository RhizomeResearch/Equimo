import itertools

import jax.numpy as jnp
import numpy as np
import pytest

from meristax.utils import (
    PCAVisualizer,
    make_drop_path_schedule,
    plot_image_and_feature_map,
    pool_sd,
)
from support.optional import require_extra


def test_pool_sd_cls_patch_mean_excludes_prefix_tokens():
    tokens = jnp.arange(24, dtype=jnp.float32).reshape(6, 4)

    pooled = pool_sd(tokens, pool_type="cls_patch_mean", num_prefix_tokens=2)

    expected = jnp.concatenate([tokens[0], jnp.mean(tokens[2:], axis=0)], axis=0)
    assert pooled.shape == (8,)
    assert jnp.array_equal(pooled, expected)


def test_pool_sd_cls_patch_mean_requires_prefix_token():
    tokens = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)

    with pytest.raises(ValueError, match="requires at least one prefix token"):
        pool_sd(tokens, pool_type="cls_patch_mean", num_prefix_tokens=0)


def test_pca_visualizer_projects_features_and_plot_writes_a_figure(tmp_path):
    matplotlib = require_extra("matplotlib", "extras")
    require_extra("sklearn", "extras")
    matplotlib.use("Agg")
    features = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    projected = PCAVisualizer(features, n_samples=8, n_components=2)(features)

    assert projected.shape == (4, 2)
    assert np.isfinite(projected).all()
    plot_path = tmp_path / "feature-map.png"
    plot_image_and_feature_map(np.zeros((3, 4, 3)), projected, plot_path)
    assert plot_path.stat().st_size > 0


def test_make_drop_path_schedule_uniform():
    schedule = make_drop_path_schedule(0.1, [2, 3, 4], uniform=True)
    assert schedule == [0.1] * 9
    assert len(schedule) == 9


def test_make_drop_path_schedule_linear():
    schedule = make_drop_path_schedule(0.1, [2, 2], uniform=False)
    assert len(schedule) == 4
    assert schedule[0] == pytest.approx(0.0)
    assert schedule[-1] == pytest.approx(0.1)
    # Monotonically increasing
    assert all(a <= b for a, b in itertools.pairwise(schedule))


def test_make_drop_path_schedule_zero_rate():
    schedule = make_drop_path_schedule(0.0, [2, 3])
    assert all(v == pytest.approx(0.0) for v in schedule)
