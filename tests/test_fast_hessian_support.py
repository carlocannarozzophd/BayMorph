"""A fast fit whose curvature leaves the posterior support ends flagged."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.fitting import make_sampler
from baymorph.fitting.fast import (
    FAST_BACKEND_NAME,
    FLAG_HESSIAN_SUPPORT,
    UNRELIABLE_FLAGS,
)
from baymorph.fitting.problem import InferenceProblem


class BoxProblem(InferenceProblem):
    """Uniform priors on the unit box and an analytic log-likelihood."""

    def __init__(self, ndim, log_likelihood):
        self._ndim = int(ndim)
        self._log_likelihood = log_likelihood

    @property
    def ndim(self) -> int:
        return self._ndim

    @property
    def parameter_names(self) -> list[str]:
        return [f"p{index}" for index in range(self._ndim)]

    def prior_transform(self, cube):
        return np.asarray(cube, dtype=float)

    def log_likelihood(self, theta) -> float:
        return float(self._log_likelihood(np.asarray(theta, dtype=float)))


def _fit(problem):
    config = {
        "name": FAST_BACKEND_NAME,
        "execution": {"processes": 1, "progress": False},
    }

    return make_sampler(config, problem=problem).fit()


def _wall(edge):
    """A Gaussian in two parameters cut by a hard wall at p0 = edge."""

    def log_likelihood(theta):
        if theta[0] > edge:
            return -np.inf

        return (
            -0.5 * ((theta[0] - 0.3) / 0.02) ** 2 - 0.5 * ((theta[1] - 0.5) / 0.1) ** 2
        )

    return log_likelihood


@pytest.mark.parametrize(
    ("ndim", "log_likelihood"),
    [
        (2, _wall(0.3)),
        (1, lambda theta: 1.0e14 * (theta[0] - 1.0)),
    ],
    ids=["hard_wall_at_the_mode", "extreme_pile_up_on_an_upper_bound"],
)
def test_curvature_outside_the_support_gives_a_flagged_unreliable_fit(
    ndim, log_likelihood
):
    result = _fit(BoxProblem(ndim, log_likelihood))
    diagnostics = result.diagnostics

    assert FLAG_HESSIAN_SUPPORT in UNRELIABLE_FLAGS
    assert FLAG_HESSIAN_SUPPORT in diagnostics["flags"]
    assert diagnostics["reliable"] is False
    assert any(mode["hessian_outside_support"] for mode in diagnostics["modes"])
    assert np.all(np.isfinite(result.samples))
    assert np.sum(result.weights) > 0.0


def test_a_wall_beyond_the_mode_is_not_flagged():
    result = _fit(BoxProblem(2, _wall(0.305)))
    diagnostics = result.diagnostics

    assert FLAG_HESSIAN_SUPPORT not in diagnostics["flags"]
    assert not any(mode["hessian_outside_support"] for mode in diagnostics["modes"])
