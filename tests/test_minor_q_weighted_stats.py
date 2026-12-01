"""Unit-free singularity test of the Mahalanobis distance; finite quantiles."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.stats.weighted import (
    mahalanobis_distance_squared,
    posterior_summary,
    weighted_quantile,
)


def _correlated_draws(size: int = 20000) -> np.ndarray:
    rng = np.random.default_rng(21)
    covariance = np.array(
        [
            [1.0, 0.6, -0.2],
            [0.6, 1.0, 0.3],
            [-0.2, 0.3, 1.0],
        ]
    )

    return rng.multivariate_normal(np.zeros(3), covariance, size=size)


@pytest.mark.parametrize(
    "scales",
    [(1e4, 1e-4, 0.01), (1e6, 1e-3, 0.01), (300.0, 1e-6, 1e-6), (1.0, 1.0, 1.0)],
)
def test_the_distance_does_not_depend_on_parameter_units(
    scales: tuple[float, float, float],
) -> None:
    draws = _correlated_draws()
    weights = np.full(draws.shape[0], 1.0 / draws.shape[0])
    reference = np.array([1.0, -0.5, 0.25])
    scale = np.asarray(scales)

    unit = mahalanobis_distance_squared(draws, weights, reference)
    scaled = mahalanobis_distance_squared(draws * scale, weights, reference * scale)

    assert scaled == pytest.approx(unit, rel=1e-9)


def test_independent_parameters_of_very_different_scales_are_accepted() -> None:
    rng = np.random.default_rng(22)
    scale = np.array([1e4, 1e-4, 0.01])
    draws = rng.normal(size=(20000, 3)) * scale
    weights = np.full(draws.shape[0], 1.0 / draws.shape[0])
    reference = draws.mean(axis=0) + np.array([1e4, 0.0, 0.0])

    distance = mahalanobis_distance_squared(draws, weights, reference)

    assert distance == pytest.approx(1.0, rel=0.05)


@pytest.mark.parametrize("value", [3.0, 3e-20, 3e20])
def test_a_fixed_parameter_is_refused_at_any_scale(value: float) -> None:
    rng = np.random.default_rng(23)
    draws = np.column_stack([rng.normal(size=2000), np.full(2000, value)])
    weights = np.full(draws.shape[0], 1.0 / draws.shape[0])

    with pytest.raises(ValueError, match="singular"):
        mahalanobis_distance_squared(draws, weights, np.array([0.0, value]))


@pytest.mark.parametrize("scale", [1.0, 1e-8, 1e8])
def test_degenerate_parameters_are_refused_at_any_scale(scale: float) -> None:
    first = np.random.default_rng(24).normal(size=2000)
    draws = np.column_stack([first, scale * first])
    weights = np.full(draws.shape[0], 1.0 / draws.shape[0])

    with pytest.raises(ValueError, match="singular"):
        mahalanobis_distance_squared(draws, weights, np.array([1.0, scale]))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_non_finite_value_is_refused(bad: float) -> None:
    values = np.array([1.0, bad, 3.0, 4.0, 5.0])
    weights = np.ones(values.size)

    with pytest.raises(ValueError, match="Values must be finite"):
        weighted_quantile(values, 0.5, weights)

    with pytest.raises(ValueError, match="Values must be finite"):
        posterior_summary(values, weights)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_non_finite_weight_is_refused(bad: float) -> None:
    values = np.array([1.0, 2.0, 3.0])
    weights = np.array([1.0, bad, 1.0])

    with pytest.raises(ValueError, match="Weights must be finite"):
        weighted_quantile(values, 0.5, weights)


def test_an_infinite_total_weight_is_refused() -> None:
    values = np.array([1.0, 2.0, 3.0])
    weights = np.array([1e308, 1e308, 1e308])

    with pytest.raises(ValueError, match="overflows"):
        weighted_quantile(values, 0.5, weights)


def test_valid_quantiles_follow_the_midpoint_rule() -> None:
    values = np.array([4.0, 1.0, 3.0, 2.0])
    weights = np.array([0.1, 0.4, 0.2, 0.3])
    order = np.argsort(values)
    levels = np.cumsum(weights[order]) - 0.5 * weights[order]

    for level, value in zip(levels, values[order], strict=True):
        assert weighted_quantile(values, level, weights) == pytest.approx(
            value, abs=1e-15
        )
