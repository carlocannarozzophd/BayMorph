"""Posterior calibration diagnostics for repeated validation experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from baymorph.results import InferenceResult
from baymorph.stats import weighted_quantile
from baymorph.stats.weighted import periodic_branch_values
from baymorph.validation.metrics import (
    interval_contains_truth,
    periodic_representative,
    weighted_credible_interval,
    weighted_posterior_rank,
)


@dataclass(frozen=True)
class ParameterCalibration:
    """Calibration diagnostics for one parameter in one posterior.

    For a periodic parameter, ``period`` is its period. Its median and its
    68 % interval are those of its summary on the branch of the posterior
    (:func:`baymorph.stats.posterior_summary`), whose flag is
    ``constrained``; its mean and its 95 % interval are taken on the same
    branch (:func:`baymorph.stats.weighted.periodic_branch_values`). The
    mean and median errors use the truth moved by whole periods next to the
    median, ``truth_on_branch``, and both coverages treat the interval as an
    arc of the circle, which contains the truth when one of its
    representatives lies in it. The rank is taken on the declared range, where
    it is a valid calibration statistic for any fixed cut, with the truth moved
    by whole periods onto that range.
    """

    parameter: str
    truth: float
    posterior_mean: float
    posterior_median: float
    posterior_rank: float
    interval_68: tuple[float, float]
    interval_95: tuple[float, float]
    period: float | None = None
    constrained: bool | None = None

    @property
    def truth_on_branch(self) -> float:
        """float : The truth, moved by whole periods next to the median."""
        if self.period is None:
            return self.truth

        return periodic_representative(
            self.truth, self.posterior_median, self.period
        )

    @property
    def mean_error(self) -> float:
        """Return posterior-mean signed error, on the branch when periodic."""
        return float(self.posterior_mean - self.truth_on_branch)

    @property
    def median_error(self) -> float:
        """Return posterior-median signed error."""
        return float(self.posterior_median - self.truth_on_branch)

    @property
    def covered_68(self) -> bool:
        """Return whether the 68% interval contains the truth.

        For a periodic parameter the interval is an arc of the circle, which
        contains the truth when one of its representatives lies in it.
        """
        return interval_contains_truth(
            *self.interval_68,
            self.truth,
            period=self.period,
        )

    @property
    def covered_95(self) -> bool:
        """Return whether the 95% interval contains the truth.

        For a periodic parameter the interval is an arc of the circle, as for
        the 68 % interval.
        """
        return interval_contains_truth(
            *self.interval_95,
            self.truth,
            period=self.period,
        )


@dataclass(frozen=True)
class CalibrationCase:
    """Posterior calibration diagnostics for one validation case."""

    case_id: str
    parameters: Mapping[str, ParameterCalibration]


def calibration_from_inference_result(
    *,
    case_id: str,
    result: InferenceResult,
    truth: Mapping[str, float],
) -> CalibrationCase:
    """Build posterior calibration diagnostics from one inference result.

    A parameter recorded under ``diagnostics["periodic_parameters"]`` of the
    result is summarized on the branch of its posterior, as
    :class:`ParameterCalibration` describes.
    """
    posterior = result.posterior
    names = posterior.parameter_names
    periodic = result.diagnostics.get("periodic_parameters") or {}

    missing = set(truth).difference(names)
    if missing:
        missing_names = ", ".join(sorted(missing))
        raise ValueError(
            "Posterior is missing truth parameters: "
            f"{missing_names}."
        )

    weights = np.asarray(
        posterior.weights,
        dtype=float,
    )

    parameters: dict[str, ParameterCalibration] = {}

    for name, truth_value in truth.items():
        column = names.index(name)
        samples = np.asarray(
            posterior.samples[:, column],
            dtype=float,
        )

        entry = periodic.get(name)
        # The samples of the mean and of the 95 % interval, and the truth of
        # the rank.
        located = samples
        ranked_truth = float(truth_value)

        if entry is None:
            posterior_median = weighted_quantile(
                samples,
                0.5,
                weights,
            )
            interval_68 = weighted_credible_interval(
                samples,
                weights,
                probability=0.68,
            )
            period = None
            constrained = None
        else:
            summary = result.summary(name)
            posterior_median = float(summary["median"])
            interval_68 = (float(summary["q16"]), float(summary["q84"]))
            period = float(entry["period"])
            constrained = bool(summary["constrained"])
            lower = float(entry["lower"])
            # The mean and the 95 % interval on the branch of the summary.
            located = periodic_branch_values(
                samples,
                weights,
                period=period,
                lower=lower,
            )
            # The samples lie on the declared range, and so must the truth,
            # whichever turn it is written on.
            ranked_truth -= period * np.floor((ranked_truth - lower) / period)

        posterior_mean = float(
            np.sum(weights * located)
        )

        parameters[name] = ParameterCalibration(
            parameter=name,
            truth=float(truth_value),
            posterior_mean=posterior_mean,
            posterior_median=posterior_median,
            posterior_rank=weighted_posterior_rank(
                samples,
                weights,
                ranked_truth,
            ),
            interval_68=interval_68,
            interval_95=weighted_credible_interval(
                located,
                weights,
                probability=0.95,
            ),
            period=period,
            constrained=constrained,
        )

    return CalibrationCase(
        case_id=str(case_id),
        parameters=parameters,
    )


def summarize_calibration(
    cases: Sequence[CalibrationCase],
) -> dict[str, dict[str, float | int]]:
    """Summarize calibration diagnostics across repeated cases.

    The mean and median errors and both coverages of a periodic parameter
    are taken on the branch of each posterior; see
    :class:`ParameterCalibration`.
    """
    if not cases:
        raise ValueError(
            "At least one calibration case is required."
        )

    common = set(cases[0].parameters)
    for case in cases[1:]:
        common &= set(case.parameters)

    summary: dict[str, dict[str, float | int]] = {}

    for name in cases[0].parameters:
        if name not in common:
            continue

        values = [
            case.parameters[name]
            for case in cases
        ]

        mean_errors = np.asarray(
            [value.mean_error for value in values],
            dtype=float,
        )
        median_errors = np.asarray(
            [value.median_error for value in values],
            dtype=float,
        )
        ranks = np.asarray(
            [value.posterior_rank for value in values],
            dtype=float,
        )

        summary[name] = {
            "count": len(values),
            "mean_error_mean": float(
                np.mean(mean_errors)
            ),
            "median_error_mean": float(
                np.mean(median_errors)
            ),
            "median_error_scatter": float(
                np.std(
                    median_errors,
                    ddof=1,
                )
                if len(values) > 1
                else 0.0
            ),
            "coverage_68": float(
                np.mean(
                    [
                        value.covered_68
                        for value in values
                    ]
                )
            ),
            "coverage_95": float(
                np.mean(
                    [
                        value.covered_95
                        for value in values
                    ]
                )
            ),
            "rank_mean": float(np.mean(ranks)),
            "rank_min": float(np.min(ranks)),
            "rank_max": float(np.max(ranks)),
        }

    return summary
