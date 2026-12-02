"""The median of a periodic summary stays in the declared range at its end.

The summary brings the median of the branch back into ``[lower, lower +
period)`` with a modulo. For an unwrapped median a rounding error below
``lower`` the remainder rounds to the period itself, so the median would land
on ``lower + period``, outside the range, and a guard moves it back by one
period. The branch the summary builds never goes below ``lower``, so no
sample reaches the guard by itself: the test hands the summary such a median
through the quantiles of the branch.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

import baymorph.stats.weighted as weighted
from baymorph.stats import posterior_summary

LOWER = -0.5 * np.pi
PERIOD = np.pi


def test_a_median_a_rounding_error_below_lower_stays_in_the_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    below = float(np.nextafter(LOWER, -np.inf))

    # The remainder of a value a rounding error below lower is the period.
    assert float(np.mod(below - LOWER, PERIOD)) == PERIOD
    assert LOWER + float(np.mod(below - LOWER, PERIOD)) == LOWER + PERIOD

    original = weighted.weighted_quantile
    calls: list[float] = []
    offsets = {0.16: -0.2, 0.5: 0.0, 0.84: 0.2}

    def branch_quantiles_below_lower(values, quantile, weights):
        if np.max(values) > LOWER + PERIOD:
            # A quantile of the branch, which runs past the end of the range.
            calls.append(quantile)

            return below + offsets[quantile]

        return original(values, quantile, weights)

    monkeypatch.setattr(weighted, "weighted_quantile", branch_quantiles_below_lower)

    raw = 0.5 * np.pi - 0.01 + 0.2 * norm.ppf((np.arange(4_000) + 0.5) / 4_000)
    values = LOWER + np.mod(raw - LOWER, PERIOD)
    summary = posterior_summary(
        values, np.ones(values.size), period=PERIOD, lower=LOWER
    )

    # The posterior crosses the end of the range, so the branch was summarized.
    assert calls == [0.5, 0.16, 0.84]
    assert LOWER <= summary["median"] < LOWER + PERIOD
    assert summary["median"] == LOWER
    assert summary["q16"] <= summary["median"] <= summary["q84"]
