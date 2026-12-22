"""The ``constrained`` flag of periodic summaries and circular differences.

Every summary of a periodic parameter says whether it locates the posterior:
``constrained`` is False when the resultant length is below 0.5, and True
otherwise. It is a flag only: the summary is taken on the branch of the
posterior either way. The flag reaches the summaries of the results and the
metadata of the validation adapter. A truth is compared with the estimate of
a periodic parameter on the branch of the posterior: it is moved by whole
periods next to the estimate, so the difference lies within half a period, in
the recovery summary and in the calibration diagnostics as in the recovery of
one case.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from baymorph.results import InferenceResult
from baymorph.results.samples import PosteriorSamples
from baymorph.stats import posterior_summary, weighted_quantile
from baymorph.stats.weighted import (
    PERIODIC_SUMMARY_MIN_RESULTANT,
    periodic_branch_values,
)
from baymorph.validation.baymorph_adapter import recovery_fit_from_inference_result
from baymorph.validation.calibration import (
    calibration_from_inference_result,
    summarize_calibration,
)
from baymorph.validation.metrics import (
    periodic_representative,
    weighted_credible_interval,
)
from baymorph.validation.recovery import ParameterRecovery, RecoveryResult
from baymorph.validation.report import summarize_recovery

HALF = 0.5 * np.pi
PERIODIC = {"theta": {"period": np.pi, "lower": -HALF}}


def _wrapped(centre: float, width: float, size: int = 4_000) -> np.ndarray:
    """Deterministic wrapped-normal sample on [-pi/2, pi/2)."""
    raw = centre + width * norm.ppf((np.arange(size) + 0.5) / size)

    return -HALF + np.mod(raw + HALF, np.pi)


def _summary(values: np.ndarray, weights: np.ndarray | None = None) -> dict:
    weights = np.ones(values.size) if weights is None else weights

    return posterior_summary(values, weights, period=np.pi, lower=-HALF)


def test_a_posterior_spread_over_the_period_is_not_constrained() -> None:
    values = np.linspace(-HALF, HALF, 2_001)[:-1]
    summary = _summary(values)

    assert summary["resultant_length"] < PERIODIC_SUMMARY_MIN_RESULTANT
    assert summary["constrained"] is False
    assert -HALF <= summary["median"] < HALF
    assert summary["q16"] <= summary["median"] <= summary["q84"]


def test_a_spread_posterior_across_the_end_is_still_cut_on_its_branch() -> None:
    """Two equal modes, one across the end: unconstrained, yet on the branch.

    Turned by 0.4 rad, the same posterior lies inside the range, where its
    linear quantiles are its branch; turned back, the summary must agree.
    """
    values = np.concatenate((_wrapped(-HALF, 0.1), _wrapped(-HALF + 1.2, 0.1)))
    summary = _summary(values)
    turned = _summary(-HALF + np.mod(values + 0.4 + HALF, np.pi))
    linear = posterior_summary(values, np.ones(values.size))

    assert summary["resultant_length"] < PERIODIC_SUMMARY_MIN_RESULTANT
    assert summary["constrained"] is False
    assert summary["median"] == pytest.approx(turned["median"] - 0.4, abs=1e-9)
    assert summary["q16"] == pytest.approx(turned["q16"] - 0.4, abs=1e-9)
    assert summary["q84"] == pytest.approx(turned["q84"] - 0.4, abs=1e-9)
    assert summary["median"] != pytest.approx(linear["median"], abs=0.1)


def test_a_posterior_inside_the_range_is_constrained_and_linear() -> None:
    values = _wrapped(0.2, 0.1)
    summary = _summary(values)
    linear = posterior_summary(values, np.ones(values.size))

    assert summary["constrained"] is True
    assert {key: summary[key] for key in linear} == linear


def test_a_posterior_across_the_end_is_constrained_on_its_branch() -> None:
    summary = _summary(_wrapped(HALF - 0.01, 0.2))

    assert summary["constrained"] is True
    assert -HALF <= summary["median"] < HALF
    assert summary["q16"] <= summary["median"] <= summary["q84"]


@pytest.mark.parametrize(("weight", "constrained"), [(0.75, True), (0.74, False)])
def test_the_flag_turns_at_a_resultant_length_of_one_half(
    weight: float, constrained: bool
) -> None:
    """Two opposite phases: the resultant length is |2 w - 1|."""
    summary = _summary(np.array([-HALF, 0.0]), np.array([weight, 1.0 - weight]))

    assert summary["resultant_length"] == pytest.approx(2.0 * weight - 1.0)
    assert summary["constrained"] is constrained


def test_a_linear_summary_has_no_flag() -> None:
    values = _wrapped(0.2, 0.1)

    assert set(posterior_summary(values, np.ones(values.size))) == {
        "q16",
        "median",
        "q84",
    }


def _result(values: np.ndarray, periodic: dict | None = PERIODIC) -> InferenceResult:
    other = np.linspace(1.0, 3.0, values.size)

    return InferenceResult(
        posterior=PosteriorSamples(
            samples=np.column_stack([values, other]),
            weights=np.ones(values.size),
            parameter_names=["theta", "n"],
        ),
        diagnostics={} if periodic is None else {"periodic_parameters": periodic},
    )


def test_the_flag_passes_through_the_summaries_of_the_results() -> None:
    values = _wrapped(HALF - 0.01, 0.2)
    result = _result(values)

    assert result.summary("theta")["constrained"] is True
    assert "constrained" not in result.summary("n")
    assert result.posterior.summary("theta", period=np.pi, lower=-HALF)[
        "constrained"
    ] is True
    assert result.median_parameters["theta"] == result.summary("theta")["median"]


@pytest.mark.parametrize(
    ("values", "flag"),
    [
        (_wrapped(HALF - 0.01, 0.2), True),
        (np.linspace(-HALF, HALF, 2_001)[:-1], False),
    ],
)
def test_the_adapter_records_the_flag_beside_the_periods(
    values: np.ndarray, flag: bool
) -> None:
    metadata = recovery_fit_from_inference_result(_result(values)).metadata

    assert metadata["periods"] == {"theta": np.pi}
    assert metadata["constrained"] == {"theta": flag}


def test_without_a_periodic_parameter_the_adapter_records_no_flag() -> None:
    metadata = recovery_fit_from_inference_result(
        _result(_wrapped(0.2, 0.1), periodic=None)
    ).metadata

    assert "periods" not in metadata
    assert "constrained" not in metadata


def test_the_recovery_summary_compares_a_periodic_truth_on_the_branch() -> None:
    truth = -HALF + 0.01
    results = [
        RecoveryResult(
            case_id=f"case{index}",
            truth={"theta": truth},
            estimates={"theta": estimate},
            intervals={"theta": (estimate - 0.035, estimate + 0.035)},
            metadata={"periods": {"theta": np.pi}},
        )
        for index, estimate in enumerate((HALF - 0.01, HALF - 0.03, HALF - 0.02))
    ]

    summary = summarize_recovery(results)["theta"]
    errors = np.array([-0.02, -0.04, -0.03])
    spread = np.sqrt(np.mean((errors + 0.03) ** 2))

    assert summary["bias"] == pytest.approx(-0.03)
    assert summary["scatter"] == pytest.approx(spread)
    assert summary["coverage"] == pytest.approx(2.0 / 3.0)


def test_the_calibration_compares_a_periodic_truth_on_the_branch() -> None:
    values = _wrapped(HALF - 0.01, 0.2)
    result = _result(values)
    truth = {"theta": -HALF + 0.01, "n": 2.0}
    case = calibration_from_inference_result(case_id="c", result=result, truth=truth)
    theta = case.parameters["theta"]
    n = case.parameters["n"]
    summary = result.summary("theta")
    weights = result.posterior.weights

    assert theta.period == np.pi
    assert theta.constrained is True
    assert theta.posterior_median == summary["median"]
    assert theta.interval_68 == (summary["q16"], summary["q84"])
    assert theta.truth_on_branch == pytest.approx(HALF + 0.01)
    assert abs(theta.median_error) < 0.05
    assert theta.covered_68 is True
    # The mean and the 95 % interval are taken on the branch of the summary.
    branch = periodic_branch_values(values, weights, period=np.pi, lower=-HALF)
    assert theta.posterior_mean == float(np.sum(weights * branch))
    assert theta.posterior_mean == pytest.approx(HALF - 0.01, abs=0.02)
    assert theta.mean_error == theta.posterior_mean - theta.truth_on_branch
    assert abs(theta.mean_error) < 0.05
    assert theta.interval_95 == weighted_credible_interval(
        branch, weights, probability=0.95
    )
    assert theta.interval_95[0] < theta.posterior_median < theta.interval_95[1]
    assert theta.covered_95 is True
    # A linear parameter is unchanged.
    column = result.posterior.samples[:, 1]
    assert (n.period, n.constrained) == (None, None)
    assert n.posterior_median == weighted_quantile(column, 0.5, weights)
    assert n.interval_68 == weighted_credible_interval(
        column, weights, probability=0.68
    )
    assert abs(summarize_calibration([case])["theta"]["median_error_mean"]) < 0.05


@pytest.mark.parametrize("turns", [0, 1, -2])
def test_the_rank_does_not_depend_on_the_turn_of_the_truth(turns: int) -> None:
    """A posterior on the truth has it at its median, however it is written."""
    centre = 2.0 - np.pi
    result = _result(_wrapped(centre, 0.05))
    truth = {"theta": centre + turns * np.pi}
    case = calibration_from_inference_result(case_id="c", result=result, truth=truth)

    assert case.parameters["theta"].posterior_rank == pytest.approx(0.5, abs=1.0e-3)
    assert case.parameters["theta"].truth == truth["theta"]


def test_the_representative_lies_within_half_a_period_of_the_reference() -> None:
    rng = np.random.default_rng(5)

    for value, reference in rng.uniform(-10.0, 10.0, size=(500, 2)):
        moved = periodic_representative(value, reference, np.pi)
        periods = (moved - value) / np.pi

        assert -HALF <= moved - reference < HALF
        assert periods == pytest.approx(round(periods), abs=1e-9)

    assert periodic_representative(-HALF + 0.01, HALF - 0.01, np.pi) == pytest.approx(
        HALF + 0.01
    )

    with pytest.raises(ValueError, match="period"):
        periodic_representative(0.0, 0.0, 0.0)


def test_a_remainder_rounded_up_to_the_period_is_brought_back() -> None:
    """(value - reference + P/2) % P rounds to P: the guard moves it to 0."""
    value = -1.5707963267948968

    assert (value + HALF) % np.pi == np.pi
    assert periodic_representative(value, 0.0, np.pi) == -HALF
    recovery = ParameterRecovery("theta", value, 0.0, period=np.pi)

    assert recovery.truth_on_branch == -HALF
