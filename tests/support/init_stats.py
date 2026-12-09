"""Statistical checks that a random draw follows a reference initializer.

Each check allows six standard errors, so a correct draw fails with
probability about 1e-9, while a wrong scale or distribution fails for the
array sizes the init tests use.
"""

import math

import numpy as np

# Share of a normal's draws beyond two standard deviations, 2 * (1 - Phi(2)).
_NORMAL_TAIL = math.erfc(math.sqrt(2))
# Standard deviation of a unit normal truncated to [-2, 2].
_TRUNCATED_UNIT_STD = 0.87962566103423978


def _flat(leaf) -> np.ndarray:
    return np.asarray(leaf, dtype=np.float64).ravel()


def _assert_moments(values, std, kurtosis):
    n = values.size
    assert abs(values.mean()) < 6 * std / np.sqrt(n)
    # The sample std has relative standard error sqrt((kurtosis - 1) / (4 n)).
    assert abs(values.std() / std - 1) < 6 * np.sqrt((kurtosis - 1) / (4 * n))


def assert_uniform(leaf, bound):
    """Check a draw against ``uniform(-bound, bound)``."""
    values = _flat(leaf)
    assert np.abs(values).max() <= bound
    # The largest of n draws falls below (1 - 20 / n) * bound with probability
    # e^-20.
    assert np.abs(values).max() > (1 - 20 / values.size) * bound
    # A uniform's kurtosis is 9 / 5.
    _assert_moments(values, bound / np.sqrt(3), 9 / 5)


def assert_normal(leaf, std):
    """Check a draw against ``normal(0, std**2)``.

    A draw truncated far in its tails, as ``trunc_normal_(std=0.02)`` is by
    PyTorch's absolute bounds of -2 and 2, passes too.
    """
    values = _flat(leaf)
    _assert_moments(values, std, 3)
    # Lighter tails with the right std reveal the wrong distribution: a uniform
    # puts no draws beyond two standard deviations, and a normal truncated near
    # there (see assert_lecun_normal) about 3.5% instead of 4.6%. No reference
    # initializer has heavier tails than a normal, so the check is one-sided,
    # where the binomial's Chernoff bound keeps it sound for every n; it binds
    # from about 800 draws.
    tail = np.mean(np.abs(values) > 2 * std)
    n = values.size
    assert tail > _NORMAL_TAIL - 6 * np.sqrt(_NORMAL_TAIL * (1 - _NORMAL_TAIL) / n)


def assert_lecun_normal(leaf, fan_in):
    """Check a draw against Flax's ``lecun_normal`` for ``fan_in`` inputs.

    ``variance_scaling(1, "fan_in", "truncated_normal")`` draws a unit normal
    truncated to [-2, 2], divided by its own std, so the draw keeps the std
    ``1 / sqrt(fan_in)`` but no value beyond ``2 / 0.8796`` stds.
    """
    values = _flat(leaf)
    std = fan_in**-0.5
    assert np.abs(values).max() <= 2 * std / _TRUNCATED_UNIT_STD * (1 + 1e-6)
    # About 3.5% of the draws lie beyond two stds, so all of n draws fall short
    # with probability 0.965^n, below e^-20 from 600 draws on; a uniform of the
    # same std has none there.
    assert np.abs(values).max() > 2 * std
    # Truncation lowers the kurtosis from 3 to about 2.37.
    _assert_moments(values, std, 2.37)
