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


class _GaussianProblem(_Problem):
    """A problem that answers every hook a backend may ask."""

    def whitened_residuals(self, theta):
        return np.asarray(theta, dtype=float), 2.0

    def signal_to_noise(self):
        return np.array([1.0, 2.0, 3.0])

    def whitened_derivatives(self, theta, displaced):
        return (np.asarray(displaced) - theta).T, np.zeros(len(displaced))

    def starting_points(self, rng, count):
        return list(rng.uniform(size=(count, 3)))

    def alternatives(self, cube, rng):
        return [1.0 - np.asarray(cube), rng.uniform(size=3)]


HOOKS = {
    "whitened_residuals": lambda problem: problem.whitened_residuals(np.ones(3)),
    "signal_to_noise": lambda problem: problem.signal_to_noise(),
    "whitened_derivatives": lambda problem: problem.whitened_derivatives(
        np.ones(3), np.ones((2, 3)) + 0.5 * np.eye(2, 3)
    ),
    "starting_points": lambda problem: problem.starting_points(
        np.random.default_rng(4), 2
    ),
    "alternatives": lambda problem: problem.alternatives(
        np.full(3, 0.25), np.random.default_rng(5)
    ),
}


@pytest.mark.parametrize("hook", HOOKS)
def test_wrapped_problem_answers_the_hooks_of_a_backend(hook):
    ask = HOOKS[hook]
    answer = ask(TimedInferenceProblem(_GaussianProblem(())))
    expected = ask(_GaussianProblem(()))
    silent = ask(TimedInferenceProblem(_Problem(())))

    assert type(answer) is type(expected)
    assert len(answer) == len(expected) > 0
    assert all(
        np.array_equal(one, other) for one, other in zip(answer, expected, strict=True)
    )
    assert silent == ask(_Problem(())) == ([] if hook == "alternatives" else None)


def test_every_method_of_the_interface_is_forwarded():
    # The base class defines each hook with a default, which attribute
    # delegation never passes: a hook added later must be forwarded too.
    public = {name for name in vars(InferenceProblem) if not name.startswith("_")}

    assert public <= set(vars(TimedInferenceProblem))


def test_whitened_residuals_count_as_likelihood_calls():
    wrapped = TimedInferenceProblem(_GaussianProblem(()))
    wrapped.whitened_residuals(np.ones(3))
    wrapped.log_likelihood(np.ones(3))
    wrapped.whitened_derivatives(np.ones(3), np.ones((2, 3)))

    assert wrapped.likelihood_calls == 2
    assert wrapped.likelihood_seconds > 0.0

    silent = TimedInferenceProblem(_Problem(()))
    silent.whitened_residuals(np.ones(3))

    assert silent.likelihood_calls == 0
