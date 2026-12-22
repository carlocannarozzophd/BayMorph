from __future__ import annotations

import numpy as np
from scipy.stats import norm

from baymorph.stats import (
    posterior_summary,
    weighted_quantile,
)


def test_posterior_summary():

    values = np.array(
        [1, 2, 3, 4, 5]
    )

    weights = np.ones(5) / 5

    summary = posterior_summary(
        values,
        weights,
    )

    assert np.isclose(
        summary["median"],
        3.0,
    )


def test_weighted_quantile_equal_weights_match_hazen():
    """Equal weights give the order statistics and numpy's Hazen rule.

    Independent answers: with ``N`` equal weights the ``i``-th smallest value
    sits at the level ``(i - 0.5) / N``, so the quantile there is that order
    statistic; at every level the quantile is
    ``numpy.quantile(values, q, method="hazen")``, which returns the smallest
    value below ``0.5 / N`` and the largest above ``1 - 0.5 / N``. Equal
    weights of any common scale give the same answers. Tolerance: ``1e-12``
    times the range of the values. For ``N = 1`` the range is zero and the
    comparison is exact, because every point of the interpolation carries the
    one value.
    """
    rng = np.random.default_rng(20261130)

    for n in (1, 2, 5, 10, 101):
        values = rng.normal(loc=2.0, scale=3.0, size=n)
        ordered = np.sort(values)
        tolerance = 1.0e-12 * float(np.ptp(values))
        levels = np.concatenate(
            (
                [0.0, 0.1 / n, 0.4 / n, 1.0 - 0.4 / n, 1.0 - 0.1 / n, 1.0],
                np.linspace(0.0, 1.0, 401),
            )
        )

        for weights in (np.full(n, 1.0 / n), np.full(n, 3.7)):
            for i in range(1, n + 1):
                result = weighted_quantile(values, (i - 0.5) / n, weights)
                assert abs(result - ordered[i - 1]) <= tolerance, (n, i)

            for level in levels:
                result = weighted_quantile(values, level, weights)
                expected = np.quantile(values, level, method="hazen")
                assert abs(result - expected) <= tolerance, (n, level)


def test_weighted_quantile_hand_computed_unequal_weights():
    """Three unequal weights against quantiles computed by hand.

    Independent answer: sorted, the values 1, 2, 4 carry the weights 0.2, 0.5,
    0.3, so they sit at the levels 0.1, 0.45, 0.85. Linear interpolation gives
    Q(0.16) = 1 + 0.06 / 0.35 = 41/35, Q(0.5) = 2 + 2 * 0.05 / 0.40 = 9/4 and
    Q(0.84) = 2 + 2 * 0.39 / 0.40 = 79/20; levels up to 0.1 give the smallest
    value, 1, and levels from 0.85 the largest, 4. Multiplying every weight by
    7 changes nothing. Tolerance: ``1e-12``.
    """
    values = np.array([4.0, 1.0, 2.0])
    weights = np.array([0.3, 0.2, 0.5])
    answers = {
        0.0: 1.0,
        0.05: 1.0,
        0.16: 41.0 / 35.0,
        0.5: 9.0 / 4.0,
        0.84: 79.0 / 20.0,
        0.9: 4.0,
        1.0: 4.0,
    }

    for scale in (1.0, 7.0):
        for level, answer in answers.items():
            result = weighted_quantile(values, level, scale * weights)
            assert abs(result - answer) <= 1.0e-12, (scale, level)


def test_weighted_quantile_reflection_identity():
    """Reflecting the samples reflects the quantile function.

    Independent answer: ``Q(x; q) + Q(-x; 1 - q) = 0`` at every level. A
    sample of weight ``w`` and cumulative weight ``F`` sits at the level
    ``F - w / 2``; after ``x -> -x`` the order reverses and the same sample
    sits at ``1 - (F - w / 2)``, while the end points at the levels 0 and 1
    swap. Tolerance: ``1e-12`` in absolute value, on standard-normal values;
    only the rounding of the cumulative weights, summed in opposite orders,
    separates the two sides.
    """
    rng = np.random.default_rng(20261131)
    values = rng.standard_normal(500)
    weights = rng.lognormal(mean=0.0, sigma=1.5, size=500)
    levels = np.concatenate(
        (
            [0.0, 0.01, 0.16, 0.5, 0.84, 0.99, 1.0],
            rng.uniform(0.0, 1.0, size=20),
        )
    )

    for level in levels:
        direct = weighted_quantile(values, level, weights)
        reflected = weighted_quantile(-values, 1.0 - level, weights)
        assert abs(direct + reflected) <= 1.0e-12, level


def test_weighted_quantile_zero_weight_samples():
    """Zero-weight samples, like nested-sampling dead points.

    Call ``p_1 < ... < p_n`` the samples of positive weight and ``m_j`` their
    levels, ``m_j = F_j - w_j / 2`` with ``F_j`` the cumulative weight through
    ``p_j``. A zero-weight sample ``z`` between ``p_j`` and ``p_(j+1)`` adds
    one point at the level ``F_j``, inside ``(m_j, m_(j+1))``, with a value
    inside ``[p_j, p_(j+1)]``. Samples outside ``[p_1, p_n]`` add points only
    at the level 0 and at ``F_n``, both outside ``[m_1, m_n]``. No other point
    moves.

    Independent answers: (a) with zero-weight samples inside the range, for
    ``m_j <= q <= m_(j+1)`` both quantiles lie in ``[p_j, p_(j+1)]``, so they
    differ by at most the local spacing ``p_(j+1) - p_j``, which is the
    tolerance; (b) with zero-weight samples only outside the range, every
    quantile in ``[m_1, m_n]`` is bit-identical. Bit identity needs the same
    total weight with and without them: the weights are multiples of
    ``2**-20``, whose sums are exact in any order, and the test asserts it.
    """
    rng = np.random.default_rng(20261132)
    positive = rng.standard_normal(200)
    grid = 2.0**-20
    weights = grid * np.ceil(rng.lognormal(mean=0.0, sigma=1.5, size=200) / grid)

    order = np.argsort(positive)
    ordered = positive[order]
    normalized = weights[order] / np.sum(weights)
    points = np.cumsum(normalized) - 0.5 * normalized
    levels = np.concatenate(
        ([0.16, 0.5, 0.84], np.linspace(points[0], points[-1], 513))
    )
    assert np.all((levels >= points[0]) & (levels <= points[-1]))
    reference = [weighted_quantile(positive, level, weights) for level in levels]

    # (a) Zero-weight samples inside [p_1, p_n], shuffled among the others.
    shuffle = rng.permutation(250)
    inside = rng.uniform(ordered[0], ordered[-1], size=50)
    values_in = np.concatenate((positive, inside))[shuffle]
    weights_in = np.concatenate((weights, np.zeros(50)))[shuffle]
    assert np.sum(weights_in) == np.sum(weights)

    for level, expected in zip(levels, reference, strict=True):
        j = min(int(np.searchsorted(points, level, side="right")) - 1, 198)
        spacing = ordered[j + 1] - ordered[j]
        result = weighted_quantile(values_in, level, weights_in)
        assert abs(result - expected) <= spacing, level

    # (b) Zero-weight samples only outside [p_1, p_n]: bit-identical results.
    outside = np.array([-15.0, -12.0, 12.0, 15.0])
    assert outside[1] < ordered[0] and ordered[-1] < outside[2]
    shuffle = rng.permutation(204)
    values_out = np.concatenate((positive, outside))[shuffle]
    weights_out = np.concatenate((weights, np.zeros(4)))[shuffle]
    assert np.sum(weights_out) == np.sum(weights)

    for level, expected in zip(levels, reference, strict=True):
        assert weighted_quantile(values_out, level, weights_out) == expected, level


def test_weighted_quantile_large_gaussian_sample():
    """Equal-weight quantiles of a large Gaussian sample.

    Independent answer: the standard-normal quantile ``Phi^-1(q)``.
    Tolerance: five times the asymptotic standard error of a sample quantile,
    ``sqrt(q (1 - q) / N) / phi(Phi^-1(q))``, an explicit Monte Carlo tolerance
    for ``N = 100000`` draws with a fixed seed.
    """
    rng = np.random.default_rng(20261133)
    n = 100_000
    values = rng.standard_normal(n)
    weights = np.full(n, 1.0 / n)

    for level in (0.025, 0.16, 0.5, 0.84, 0.975):
        truth = norm.ppf(level)
        tolerance = 5.0 * np.sqrt(level * (1.0 - level) / n) / norm.pdf(truth)
        result = weighted_quantile(values, level, weights)
        assert abs(result - truth) <= tolerance, level


def test_weighted_quantile_keeps_the_order_of_equal_samples():
    """Equal samples of different weight are taken in the order given.

    Independent answer, by hand: the samples are 0, 1, 0, 1, ... with the
    weights 1, 2, 3, ..., so that the level of the total weight of the zeros
    falls between the last zero, of weight ``count - 1``, and the first one, of
    weight 2. Their points sit at half their weight below and above that level,
    where the interpolation gives ``(count - 1) / (count + 1)``. Another order
    of the equal samples puts other weights beside the level. Tolerance:
    ``1e-9``, the rounding of a cumulative sum of 4096 terms.
    """
    for count in (18, 64, 1000, 4096):
        values = np.arange(count) % 2.0
        weights = np.arange(1.0, count + 1.0)
        level = np.sum(weights[values == 0.0]) / np.sum(weights)
        result = weighted_quantile(values, level, weights)

        assert abs(result - (count - 1.0) / (count + 1.0)) <= 1.0e-9, count
