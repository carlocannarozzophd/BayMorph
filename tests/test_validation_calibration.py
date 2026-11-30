"""Tests for posterior calibration diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.results import InferenceResult, PosteriorSamples
from baymorph.stats import weighted_quantile
from baymorph.validation.calibration import (
    calibration_from_inference_result,
    summarize_calibration,
)


def _result() -> InferenceResult:
    samples = np.array(
        [
            [0.0, 10.0],
            [1.0, 20.0],
            [2.0, 30.0],
            [3.0, 40.0],
        ]
    )
    weights = np.full(4, 0.25)

    return InferenceResult(
        posterior=PosteriorSamples(
            samples=samples,
            weights=weights,
            parameter_names=["x", "y"],
        ),
        diagnostics={},
        provenance={"backend": "test"},
    )


def test_calibration_from_inference_result():
    case = calibration_from_inference_result(
        case_id="case-000",
        result=_result(),
        truth={
            "x": 1.5,
            "y": 25.0,
        },
    )

    assert case.case_id == "case-000"

    x = case.parameters["x"]

    assert x.truth == 1.5
    assert x.posterior_mean == pytest.approx(1.5)
    assert x.posterior_rank == pytest.approx(0.5)
    assert x.mean_error == pytest.approx(0.0)


def test_calibration_reports_credible_interval_coverage():
    case = calibration_from_inference_result(
        case_id="case-000",
        result=_result(),
        truth={
            "x": 1.5,
            "y": 25.0,
        },
    )

    assert case.parameters["x"].covered_68
    assert case.parameters["x"].covered_95
    assert case.parameters["y"].covered_68
    assert case.parameters["y"].covered_95


def test_calibration_uses_posterior_summary_quantiles():
    """Median and intervals follow the quantile rule of the posterior summaries.

    With unequal weights the posterior median equals the median of
    ``PosteriorSamples.summary`` bit for bit, and each interval equals the pair
    of ``weighted_quantile`` values at its own levels. The 68 percent interval
    uses the level ``0.5 * (1 - 0.68)``, which is not the float ``0.16`` of the
    summary, so it is compared with the quantiles at that level.
    """
    rng = np.random.default_rng(20261135)
    result = InferenceResult(
        posterior=PosteriorSamples(
            samples=rng.normal(loc=1.0, scale=2.0, size=(300, 2)),
            weights=rng.lognormal(mean=0.0, sigma=1.0, size=300),
            parameter_names=["x", "y"],
        ),
        diagnostics={},
        provenance={"backend": "test"},
    )
    posterior = result.posterior

    case = calibration_from_inference_result(
        case_id="case-000",
        result=result,
        truth={
            "x": 1.0,
            "y": 1.0,
        },
    )

    for column, name in enumerate(posterior.parameter_names):
        samples = posterior.samples[:, column]
        calibration = case.parameters[name]

        assert calibration.posterior_median == posterior.summary(name)["median"]

        for interval, probability in (
            (calibration.interval_68, 0.68),
            (calibration.interval_95, 0.95),
        ):
            tail = 0.5 * (1.0 - probability)

            assert interval == (
                weighted_quantile(samples, tail, posterior.weights),
                weighted_quantile(samples, 1.0 - tail, posterior.weights),
            )


def test_calibration_requires_truth_parameters_in_posterior():
    with pytest.raises(
        ValueError,
        match="missing truth parameters",
    ):
        calibration_from_inference_result(
            case_id="case-000",
            result=_result(),
            truth={
                "missing": 1.0,
            },
        )


def test_summarize_calibration():
    first = calibration_from_inference_result(
        case_id="case-000",
        result=_result(),
        truth={
            "x": 1.5,
            "y": 25.0,
        },
    )
    second = calibration_from_inference_result(
        case_id="case-001",
        result=_result(),
        truth={
            "x": 1.5,
            "y": 25.0,
        },
    )

    summary = summarize_calibration(
        [first, second]
    )

    assert summary["x"]["count"] == 2
    assert summary["x"]["mean_error_mean"] == pytest.approx(0.0)
    assert summary["x"]["coverage_68"] == pytest.approx(1.0)
    assert summary["x"]["coverage_95"] == pytest.approx(1.0)
    assert summary["x"]["rank_mean"] == pytest.approx(0.5)
    assert summary["x"]["rank_min"] == pytest.approx(0.5)
    assert summary["x"]["rank_max"] == pytest.approx(0.5)


def test_summarize_calibration_requires_cases():
    with pytest.raises(
        ValueError,
        match="At least one calibration case",
    ):
        summarize_calibration([])
