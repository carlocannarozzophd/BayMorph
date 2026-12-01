"""The median of a periodic summary stays in the declared range at its end.

The summary brings the median of the branch back into ``[lower, lower +
period)`` with a modulo. For an unwrapped median a rounding error below
``lower`` the remainder rounds to the period itself, so the median would land
on ``lower + period``, outside the range, and a guard moves it back by one
period. The branch the summary builds never goes below ``lower``, so no
sample reaches the guard by itself: the test hands the summary such a median
through the summary of the branch.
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

    original = weighted.posterior_summary
    calls: list[dict] = []

    def branch_median_below_lower(values, weights, **options):
        summary = original(values, weights, **options)
        calls.append(summary)

        if len(calls) == 2:
            # The second call summarizes the branch of the posterior.
            summary = {"q16": below - 0.2, "median": below, "q84": below + 0.2}

        return summary

    monkeypatch.setattr(weighted, "posterior_summary", branch_median_below_lower)

    raw = 0.5 * np.pi - 0.01 + 0.2 * norm.ppf((np.arange(4_000) + 0.5) / 4_000)
    values = LOWER + np.mod(raw - LOWER, PERIOD)
    summary = posterior_summary(
        values, np.ones(values.size), period=PERIOD, lower=LOWER
    )

    # The posterior crosses the end of the range, so the branch was summarized.
    assert len(calls) == 2
    assert LOWER <= summary["median"] < LOWER + PERIOD
    assert summary["median"] == LOWER
    assert summary["q16"] <= summary["median"] <= summary["q84"]
