"""The timing wrapper keeps what the problem it wraps declares to backends."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.fitting.problem import InferenceProblem
from baymorph.validation.benchmark import TimedInferenceProblem


class _Problem(InferenceProblem):
    def __init__(self, cyclic):
        self._cyclic = tuple(cyclic)

    @property
    def ndim(self) -> int:
        return 3

    @property
    def parameter_names(self) -> list[str]:
        return ["x", "theta", "y"]

    @property
    def cyclic_coordinates(self) -> tuple[int, ...]:
        return self._cyclic

    def prior_transform(self, cube):
        return np.asarray(cube, dtype=float)

    def log_likelihood(self, theta) -> float:
        return 0.0


@pytest.mark.parametrize("cyclic", [(1,), (0, 2), ()])
def test_wrapped_problem_reports_the_cyclic_coordinates_it_declares(cyclic):
    wrapped = TimedInferenceProblem(_Problem(cyclic))

    assert wrapped.cyclic_coordinates == cyclic


class _DeclaringProblem(_Problem):
    def extension_domain(self, samples, weights):
        return {"inside": True, "count": int(np.shape(samples)[0])}


def test_wrapped_problem_reports_the_extension_domain_it_declares():
    samples, weights = np.zeros((4, 3)), np.full(4, 0.25)

    assert TimedInferenceProblem(_DeclaringProblem(())).extension_domain(
        samples, weights
    ) == {"inside": True, "count": 4}
    plain = TimedInferenceProblem(_Problem(()))

    assert plain.extension_domain(samples, weights) is None
