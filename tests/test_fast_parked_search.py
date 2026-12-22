"""A fast fit keeps its curvature inside the support of the logit coordinates.

In double precision ``expit(z)`` rounds to exactly 1 from ``z = 36.737``. A
local search that stalls on a flat stretch of the posterior can drift there,
and a finite-difference step taken from a degenerate quasi-Newton inverse
Hessian can cross that edge. The steps of the Laplace Hessian are capped, and
a search parked beyond ``PARKED_LOGIT`` is set aside before its curvature is
measured, so it no longer flags the fit through a mode that its mass would
drop anyway. A parked search better than the kept modes flags the fit
(``test_fast_search.py``). The diagnostics count both rules,
``hessian_steps_capped`` and ``starts_parked``: a fit with both at 0 is the one
computed without them.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.special import expit

import baymorph.fitting.fast as fast
import baymorph.fitting.search as search
from baymorph.fitting import make_sampler
from baymorph.fitting.fast import (
    FAST_BACKEND_NAME,
    FLAG_HESSIAN_SUPPORT,
    LARGEST_HESSIAN_STEP,
    PARKED_LOGIT,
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


class SersicLikeProblem(InferenceProblem):
    """A synthetic posterior shaped like a single-Sérsic fit, without images.

    Gaussian in (ln flux, ln re, n, x0, y0, background) with the degeneracy
    of flux, size and index, and Gaussian in the ellipticity vector, whose
    funnel at q = 1 is that of a round galaxy. The values are one draw of a
    population of such fits in which a start stalls at the edge of the logit
    coordinates.
    """

    LOWER = np.array(
        [np.log(1.3e3), np.log(1.0), 0.5, 0.2, -np.pi / 2, 201.2, 201.2, -918.0]
    )
    UPPER = np.array(
        [np.log(8.4e11), np.log(571.0), 6.0, 1.0, np.pi / 2, 224.8, 224.8, 918.0]
    )
    CENTRE = np.array(
        [
            14.770425339831743,
            2.0768657271134683,
            0.5867553999451522,
            213.00677602524019,
            212.99915484036464,
            -0.039722095197466306,
        ]
    )
    DEVIATIONS = np.array(
        [
            0.006470870214746853,
            0.012941740429493706,
            0.006338605563117636,
            0.004044293884216783,
            0.004044293884216783,
            0.49502157142813424,
        ]
    )
    ELLIPTICITY = np.array([-0.024163397527517085, -0.03589502818351561])
    ELLIPTICITY_DEVIATION = 0.0024265763305300696
    SEED = 1930445854

    def __init__(self):
        correlation = np.eye(6)
        correlation[0, 1] = correlation[1, 0] = 0.85
        correlation[0, 2] = correlation[2, 0] = 0.80
        correlation[1, 2] = correlation[2, 1] = 0.90
        correlation[0, 5] = correlation[5, 0] = -0.5
        correlation[1, 5] = correlation[5, 1] = -0.5
        correlation[2, 5] = correlation[5, 2] = -0.4
        covariance = correlation * np.outer(self.DEVIATIONS, self.DEVIATIONS)
        self._precision = np.linalg.inv(covariance)

    ndim = 8
    parameter_names = ["flux", "re", "n", "q", "theta", "x0", "y0", "background"]
    cyclic_coordinates = (4,)

    def prior_transform(self, cube):
        return self.LOWER + (self.UPPER - self.LOWER) * np.asarray(cube)

    def log_likelihood(self, theta) -> float:
        linear = np.array(
            [theta[0], theta[1], theta[2], theta[5], theta[6], theta[7]]
        )
        offset = linear - self.CENTRE
        shear = (1.0 - theta[3]) / (1.0 + theta[3])
        ellipticity = shear * np.array(
            [np.cos(2.0 * theta[4]), np.sin(2.0 * theta[4])]
        )
        residual = ellipticity - self.ELLIPTICITY

        return float(
            -0.5 * offset @ self._precision @ offset
            - 0.5 * (residual @ residual) / self.ELLIPTICITY_DEVIATION**2
        )


def _fit(problem, seed=None):
    config = {
        "name": FAST_BACKEND_NAME,
        "execution": {"processes": 1, "progress": False},
    }

    if seed is not None:
        config["seed"] = seed

    return make_sampler(config, problem=problem).fit()


def test_the_steps_are_capped_and_ordinary_steps_kept_bit_for_bit():
    steps = np.array([np.inf, np.nan, 316.2, 4.4e-3, 2.0])
    z = np.array([0.0, 0.0, 0.0, 1.5, 29.9])
    capped = fast._capped_steps(steps, z)

    assert np.array_equal(capped, [3.0, 3.0, 3.0, 4.4e-3, 2.0])
    assert capped[3] == steps[3]
    assert LARGEST_HESSIAN_STEP == 3.0

    # At the largest |z| a kept search can have, no point reaches the edge.
    edge = np.array([PARKED_LOGIT, -PARKED_LOGIT])
    largest = fast._capped_steps(np.full(2, 10.0), edge)

    assert np.all(largest == 3.0)
    assert np.all(expit(edge + largest) < 1.0)
    assert np.all(expit(edge - largest) > 0.0)


class _Recorder:
    """An evaluator that records every point it is asked for."""

    def __init__(self, evaluate):
        self._evaluate = evaluate
        self.points = []

    def __call__(self, z):
        z = np.atleast_2d(np.asarray(z, dtype=float))
        self.points.append(z.copy())

        return self._evaluate(z)


def test_a_degenerate_inverse_hessian_keeps_the_curvature_inside_the_support():
    """A diagonal of 1e7 used to send the first pass 316 away in z."""
    problem = BoxProblem(2, lambda theta: -0.5 * ((theta[1] - 0.5) / 0.1) ** 2)
    evaluate = _Recorder(fast._Evaluator(problem, None, 1))
    search = fast._Search(
        z=np.zeros(2),
        log_posterior=float(evaluate(np.zeros((1, 2)))[0][0]),
        scales=np.ones(2),
        converged=True,
        iterations=1,
        message="",
        inverse_hessian=np.diag([1.0e7, 1.0]),
    )
    evaluate.points.clear()

    covariance, positive_definite, change, outside, capped = fast._geometry(
        evaluate, search
    )
    requested = np.concatenate(evaluate.points)

    # Only the first step of the first pass, 316, was shortened.
    assert capped == 1
    assert outside is False
    assert positive_definite is True
    assert np.all(np.isfinite(covariance))
    assert np.all((expit(requested) > 0.0) & (expit(requested) < 1.0))
    assert np.max(np.abs(requested)) <= LARGEST_HESSIAN_STEP + 1e-12


def _stalling(monkeypatch, stalls):
    """Make the climbs whose number satisfies ``stalls`` end at the edge."""
    real_climb = search.climb
    ends = []

    def stalled(problem, start, **options):
        end = real_climb(problem, start, **options)
        ends.append(end)

        if not stalls(len(ends)):
            return end

        y = end.y.copy()
        y[0] = 33.0 - 0.01 * len(ends)
        value = search.SearchTarget(problem)(y)

        return dataclasses.replace(
            end,
            y=y,
            log_posterior=value,
            scales=np.ones(y.size),
            inverse_hessian=np.eye(y.size),
            message="stalled at the edge",
        )

    monkeypatch.setattr(search, "climb", stalled)


def test_a_search_parked_at_the_edge_is_set_aside_without_a_flag(monkeypatch):
    """One climb stalls at the edge; the fit keeps its one mode, unflagged."""
    _stalling(monkeypatch, lambda number: number == 3)
    diagnostics = _fit(SersicLikeProblem(), seed=SersicLikeProblem.SEED).diagnostics

    assert diagnostics["starts_parked"] == 1
    assert diagnostics["hessian_steps_capped"] == 0
    assert len(diagnostics["modes"]) == 1
    assert FLAG_HESSIAN_SUPPORT not in diagnostics["flags"]
    assert not any(mode["hessian_outside_support"] for mode in diagnostics["modes"])
    assert diagnostics["reliable"] is True


def test_when_every_search_is_parked_the_best_is_kept_and_flagged(monkeypatch):
    """A posterior piled beyond what the logit coordinates represent."""
    _stalling(monkeypatch, lambda number: True)
    result = _fit(BoxProblem(1, lambda theta: 30.0 * theta[0]))
    diagnostics = result.diagnostics

    assert diagnostics["starts_parked"] >= 1
    assert len(diagnostics["modes"]) == 1
    assert diagnostics["modes"][0]["hessian_outside_support"] is True
    assert FLAG_HESSIAN_SUPPORT in diagnostics["flags"]
    assert diagnostics["reliable"] is False
    assert np.all(np.isfinite(result.samples))


def _gaussian(theta):
    return -0.5 * ((theta[0] - 0.4) / 0.05) ** 2 - 0.5 * ((theta[1] - 0.6) / 0.08) ** 2


def _without_the_rules(monkeypatch):
    """Undo the cap of the steps and the parking of searches."""
    monkeypatch.setattr(fast, "_capped_steps", lambda steps, z: steps)
    monkeypatch.setattr(fast, "_parked", lambda end, cyclic: False)


def test_with_both_counters_at_zero_the_draws_are_those_without_the_rules(
    monkeypatch,
):
    problem = BoxProblem(2, _gaussian)
    result = _fit(problem, seed=7)

    assert result.diagnostics["hessian_steps_capped"] == 0
    assert result.diagnostics["starts_parked"] == 0

    _without_the_rules(monkeypatch)
    reference = _fit(problem, seed=7)

    assert np.array_equal(result.samples, reference.samples)
    assert np.array_equal(result.weights, reference.weights)


def test_a_fit_whose_steps_were_capped_says_so_and_differs(monkeypatch):
    """A climb that misjudges its scales keeps its curvature only with the cap."""
    real_climb = search.climb

    def misjudged(problem, start, **options):
        end = real_climb(problem, start, **options)

        return dataclasses.replace(
            end, scales=np.array([1.0e5]), inverse_hessian=np.eye(1)
        )

    monkeypatch.setattr(search, "climb", misjudged)
    problem = BoxProblem(1, lambda theta: -0.5 * ((theta[0] - 0.4) / 0.05) ** 2)
    result = _fit(problem)
    diagnostics = result.diagnostics

    assert diagnostics["hessian_steps_capped"] == 1
    assert diagnostics["starts_parked"] == 0
    assert sum(mode["hessian_steps_capped"] for mode in diagnostics["modes"]) == 1

    _without_the_rules(monkeypatch)
    reference = _fit(problem)

    assert FLAG_HESSIAN_SUPPORT in reference.diagnostics["flags"]
    assert FLAG_HESSIAN_SUPPORT not in diagnostics["flags"]
    assert not np.array_equal(result.weights, reference.weights)
