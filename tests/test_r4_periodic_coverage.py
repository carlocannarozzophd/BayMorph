"""The coverage of a periodic parameter treats its interval as an arc.

A periodic interval may lie on the declared range (the linear quantiles of a
posterior spread over the period) or on the branch of the posterior (a bound
beyond the range). Either way it contains the truth when one representative
of the truth, the truth plus a whole number of periods, lies in it.
"""

from __future__ import annotations

import math

import pytest

from baymorph.validation.calibration import ParameterCalibration
from baymorph.validation.metrics import interval_contains_truth
from baymorph.validation.recovery import ParameterRecovery

PERIOD = math.pi


def test_a_linear_interval_holding_the_truth_covers_it_whatever_the_estimate():
    # The linear quantiles of a spread posterior: the truth -0.9 lies inside
    # [-1.0, 1.45], but the representative next to the median 1.2 is 2.24.
    recovery = ParameterRecovery(
        parameter="theta",
        truth=-0.9,
        estimate=1.2,
        lower=-1.0,
        upper=1.45,
        period=PERIOD,
    )

    assert recovery.covered is True


def test_an_interval_beyond_the_range_covers_a_truth_at_the_other_end():
    # A branch interval around +pi/2 covers a truth near -pi/2.
    recovery = ParameterRecovery(
        parameter="theta",
        truth=-1.55,
        estimate=1.56,
        lower=1.45,
        upper=1.70,
        period=PERIOD,
    )

    assert recovery.covered is True


def test_a_truth_outside_the_arc_is_not_covered():
    recovery = ParameterRecovery(
        parameter="theta",
        truth=0.3,
        estimate=1.2,
        lower=1.0,
        upper=1.45,
        period=PERIOD,
    )

    assert recovery.covered is False


def test_the_calibration_68_interval_is_an_arc_too():
    calibration = ParameterCalibration(
        parameter="theta",
        truth=-0.9,
        posterior_mean=0.1,
        posterior_median=1.2,
        posterior_rank=0.5,
        interval_68=(-1.0, 1.45),
        interval_95=(-1.5, 1.5),
        period=PERIOD,
        constrained=False,
    )

    assert calibration.covered_68 is True


def test_the_calibration_95_interval_is_an_arc_too():
    calibration = ParameterCalibration(
        parameter="theta",
        truth=-1.4,
        posterior_mean=1.4,
        posterior_median=1.4,
        posterior_rank=0.5,
        interval_68=(1.2, 1.6),
        interval_95=(0.9, 1.9),
        period=PERIOD,
        constrained=True,
    )

    assert calibration.covered_95 is True
    assert calibration.mean_error == pytest.approx(1.4 - (PERIOD - 1.4))


@pytest.mark.parametrize(
    ("lower", "upper", "truth", "expected"),
    [
        (0.0, 1.0, 1.0, True),
        (0.0, 1.0, 1.0 + PERIOD, True),
        (0.0, 1.0, -PERIOD, True),
        (0.0, 1.0, 1.0 + 1e-9, False),
        (-1.0, -1.0 + PERIOD, 7.0, True),
    ],
)
def test_the_arc_membership(lower, upper, truth, expected):
    assert interval_contains_truth(lower, upper, truth, period=PERIOD) is expected


def test_without_a_period_the_membership_stays_linear():
    assert interval_contains_truth(0.0, 1.0, 1.0 + PERIOD) is False


@pytest.mark.parametrize("period", [0.0, -1.0, math.inf, math.nan])
def test_a_bad_period_is_refused(period):
    with pytest.raises(ValueError, match="period"):
        interval_contains_truth(0.0, 1.0, 0.5, period=period)
