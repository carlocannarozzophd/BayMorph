"""A periodic truth is compared on the branch of the recovered estimate."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.results import InferenceResult
from baymorph.results.samples import PosteriorSamples
from baymorph.validation.baymorph_adapter import recovery_fit_from_inference_result
from baymorph.validation.recovery import RecoveryResult

HALF = 0.5 * np.pi


def _result(metadata):
    return RecoveryResult(
        case_id="case",
        truth={"theta": -HALF + 0.01},
        estimates={"theta": HALF - 0.01},
        intervals={"theta": (HALF - 0.2, HALF + 0.18)},
        metadata=metadata,
    )


def test_a_truth_across_the_end_of_the_range_is_compared_on_the_branch():
    recovery = _result({"periods": {"theta": np.pi}}).parameter("theta")

    assert recovery.truth_on_branch == pytest.approx(HALF + 0.01)
    assert recovery.bias == pytest.approx(-0.02)
    assert recovery.covered is True


def test_without_a_period_the_comparison_stays_linear():
    recovery = _result(None).parameter("theta")

    assert recovery.bias == pytest.approx(np.pi - 0.02)
    assert recovery.covered is False


def test_the_adapter_records_the_periods_of_the_result():
    rng = np.random.default_rng(2)
    angle = -HALF + np.mod(rng.normal(HALF - 0.01, 0.2, 3000) + HALF, np.pi)
    result = InferenceResult(
        posterior=PosteriorSamples(
            samples=angle[:, None],
            weights=np.ones(angle.size),
            parameter_names=["theta"],
        ),
        diagnostics={
            "periodic_parameters": {"theta": {"period": np.pi, "lower": -HALF}}
        },
    )
    fit = recovery_fit_from_inference_result(result)
    recovery = RecoveryResult(
        case_id="case",
        truth={"theta": -HALF + 0.01},
        estimates=dict(fit.estimates),
        intervals=dict(fit.intervals),
        metadata=dict(fit.metadata),
    ).parameter("theta")

    assert fit.metadata["periods"] == {"theta": np.pi}
    assert abs(recovery.bias) < 0.05
    assert recovery.covered is True
