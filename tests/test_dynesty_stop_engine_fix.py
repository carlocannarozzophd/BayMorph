"""A Dynesty run stopped before its convergence target is refused."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.fitting.dynesty import DynestyFitter, DynestyIncompleteRunError
from baymorph.fitting.problem import InferenceProblem
from baymorph.results import InferenceResult


class GaussianProblem(InferenceProblem):
    """Two-dimensional Gaussian likelihood under a uniform prior on [-5, 5]."""

    @property
    def ndim(self) -> int:
        return 2

    @property
    def parameter_names(self) -> list[str]:
        return ["x", "y"]

    def prior_transform(self, cube: np.ndarray) -> np.ndarray:
        return 10.0 * np.asarray(cube, dtype=float) - 5.0

    def log_likelihood(self, theta: np.ndarray) -> float:
        values = np.asarray(theta, dtype=float)

        return float(-0.5 * np.sum(values**2))


def _run(mode: str, run_kwargs: dict) -> InferenceResult:
    """Run a small seeded fit without progress output."""
    return DynestyFitter(problem=GaussianProblem()).run(
        mode=mode,
        init_kwargs={"nlive": 50},
        run_kwargs={"print_progress": False, **run_kwargs},
        seed=1,
    )


@pytest.mark.parametrize(
    "run_kwargs",
    [{"maxiter": 60}, {"maxcall": 200}, {"logl_max": -2.0}],
    ids=["maxiter", "maxcall", "logl_max"],
)
def test_a_capped_static_run_is_refused(run_kwargs: dict) -> None:
    """A static run cut by a limit raises and creates no result."""
    with pytest.raises(DynestyIncompleteRunError) as caught:
        _run("static", run_kwargs)

    error = caught.value

    assert error.status == "INCOMPLETE"
    assert error.reason_code == "DYNESTY_INCOMPLETE"
    assert error.mode == "static"
    assert "dlogz" in error.reason
    assert "No posterior or evidence result was created." in str(error)


def test_a_converged_static_run_is_returned() -> None:
    """A static run that reaches dlogz gives a result, with or without a cap."""
    result = _run("static", {"maxiter": 100_000})

    assert isinstance(result, InferenceResult)
    assert np.isfinite(result.evidence.logz)


def test_a_capped_dynamic_run_is_refused() -> None:
    """A dynamic run cut by maxiter raises and creates no result."""
    with pytest.raises(DynestyIncompleteRunError) as caught:
        _run("dynamic", {"maxiter": 60})

    assert caught.value.mode == "dynamic"
    assert "maxiter = 60" in caught.value.reason


def test_a_dynamic_run_ended_by_its_stopping_rule_is_returned() -> None:
    """A dynamic run whose stopping rule is met gives a result."""
    result = _run("dynamic", {"n_effective": 200, "maxbatch": 50})

    assert isinstance(result, InferenceResult)
