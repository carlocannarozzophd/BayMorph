"""Fast approximate posterior inference, without evidence (AD-057).

The fast backend approximates the posterior of one :class:`InferenceProblem`
in minutes instead of the hours a nested sampler may need, and computes no
Bayesian evidence.

Every BayMorph prior is defined by its unit-cube transform ``theta = T(u)``,
under which ``u`` is uniform. The posterior of ``u`` is therefore
``L(T(u))`` on the cube, whatever the prior. The backend works in the
unconstrained coordinates ``z = logit(u)``, where

``log p(z) = log L(T(sigmoid(z))) + sum_i log[sigmoid(z_i) (1 - sigmoid(z_i))]``

up to a constant. The prior is preserved exactly and a posterior pressed on a
bound keeps a finite mode in ``z``. The steps are:

1. a scrambled Sobol scan of the cube chooses the starting points;
2. BFGS with central-difference gradients finds the local maxima of
   ``log p(z)``, in coordinates scaled by a probe of the curvature;
3. maxima closer than three standard deviations are merged;
4. the Hessian at each distinct mode gives a Student-t component of an
   importance proposal, beside a defensive component equal to the prior.
   The component is drawn in the cube coordinates ``u`` for every
   coordinate that is not cyclic and whose curvature the likelihood
   dominates: by the chain rule, the curvature and the gradient of
   ``log p`` at the mode in ``z`` give the Gaussian approximation of the
   likelihood in ``u``, whose centre may lie beyond a face of the cube, and
   the draws that leave the cube are discarded before any likelihood call.
   A posterior pressed on a bound is then approximated in the coordinates
   in which it is smooth, and a degeneracy straight in the cube stays
   straight. Beside each mode, a share of its mass goes to components in
   which one cyclic coordinate is drawn from its prior, uniform over its
   period, which cover a position angle that a nearly round shape leaves
   free;
5. draws from the proposal are weighted by the exact posterior and the
   weights are Pareto-smoothed; when the Pareto shape exceeds 0.5 the
   proposal is adapted once, each component keeping half its mass beside a
   component moment-matched to the weighted draws, and the components
   uniform in a cyclic coordinate keeping their mass;
6. a bootstrap of the weighted draws estimates the Monte Carlo error of the
   ends of the 68 % and 95 % credible intervals of the quantities that the
   problem declares, by default every parameter; when an error exceeds the
   precision rule, or when the draws are flagged without being catastrophic
   and inside the domain that the problem declares, step 5 is repeated once
   with four times the draws, from the same proposal and the same state of
   the generator.

The products are weighted draws with their exact log-likelihoods, and
diagnostics whose flags state when the approximation is unreliable. The
precision rule bounds the Monte Carlo error of the interval ends, not their
bias: a bias of the approximation, such as near a prior bound, is outside it.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logit, logsumexp, ndtr
from scipy.stats import qmc

from baymorph.fitting.backend import InferenceBackend
from baymorph.fitting.execution import (
    SamplerExecution,
    resolve_sampler_execution,
    sampler_pool,
)
from baymorph.fitting.problem import InferenceProblem, PrecisionQuantities
from baymorph.results import InferenceResult, PosteriorSamples
from baymorph.stats.importance import pareto_smoothed_log_weights
from baymorph.stats.weighted import periodic_branch_values

FloatArray = NDArray[np.float64]

FAST_BACKEND_NAME = "fast"
FAST_METHOD = "cube_laplace_psis_v4"

FAST_DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "starts": 4,
    "scan": 256,
    "draws": 2000,
    "max_iterations": 500,
    "execution": {"processes": "auto", "progress": True},
}

# Fixed numerical choices of the method (AD-057). They are not
# configuration: changing one changes the method.
STUDENT_DEGREES_OF_FREEDOM = 5.0
DEFENSIVE_FRACTION = 0.02
PARETO_K_ADAPT = 0.5
PARETO_K_UNRELIABLE = 0.7
CATASTROPHIC_EFFECTIVE_SAMPLE_SIZE = 100.0
"""Effective sample size at or below which a fit is unreliable and not extended."""
MINIMUM_DRAWS = 400
"""Smallest ``fit.fast.draws``. The ends of the credible intervals need several
hundred effective draws to meet the precision rule, and the effective sample
size of weighted draws cannot exceed their number."""
PRECISION_TOLERANCE = 0.10
"""Largest calibrated Monte Carlo error of an interval end, in units of the
half-width of its interval. A decision of the method, never tuned to a result."""
PRECISION_CALIBRATION = 1.25
"""Factor applied to the bootstrap error of an end before it is compared."""
PRECISION_RESAMPLES = 200
"""Resamples of the bootstrap of the weighted draws."""
PRECISION_LEVELS: tuple[float, ...] = tuple(
    float(level) for level in ndtr(np.array([-2.0, -1.0, 1.0, 2.0]))
)
"""Levels of the ends of the 95 % and 68 % intervals, those of a normal
distribution at -2, -1, 1 and 2 standard deviations."""
EXTENSION_FACTOR = 4
"""Multiple of ``fit.fast.draws`` with which an imprecise fit repeats its draws."""
PARETO_K_CATASTROPHIC = 0.9
"""Pareto shape of the first draws above which a fit is never drawn again."""
FLAGGED_EFFECTIVE_SAMPLE_SIZE = 400.0
"""Effective sample size below which the first draws of a fit are flagged and
drawn again; it is no longer a flag of the fit."""
EXTEND_PARETO_FLAGGED = True
"""Whether a fit whose first draws have a Pareto shape above 0.7, and at most
:data:`PARETO_K_CATASTROPHIC`, is drawn again. When False it is unreliable and
is not drawn again."""
EXTENSION_DOMAIN_GATE = True
"""Whether a fit whose first draws are flagged, by a Pareto shape above 0.7 or an
effective sample size below :data:`FLAGGED_EFFECTIVE_SAMPLE_SIZE`, is drawn
again only inside the domain that its problem declares
(:meth:`InferenceProblem.extension_domain`). Outside it, or when the problem
declares no domain, such a fit is unreliable and is not drawn again."""
MODE_MAHALANOBIS_DISTANCE = 3.0
MODE_LOG_MASS_WINDOW = 20.0
GRADIENT_STEP = 1e-2
GRADIENT_TOLERANCE = 1e-2
CONVERGED_GRADIENT = 0.1
HESSIAN_STEP = 0.1
EIGENVALUE_FLOOR = 1e-8
LARGEST_HESSIAN_STEP = 3.0
"""Largest finite-difference step of the Laplace Hessian, in logit coordinates."""
LOGIT_SUPPORT_EDGE = 36.0
"""|z| below the float64 edge of the logit coordinates, where expit(z) rounds to
exactly 1 (from z = 36.737); no finite-difference step reaches past it."""
PARKED_LOGIT = 30.0
"""|z| beyond which a local search is parked at the edge of the logit coordinates.

A search that stalls there ran along flat directions of the posterior: a real
mode so far out would need a derivative of the log-likelihood of about e^30
with respect to the cube coordinate at a prior bound. Such a search is set
aside, not given a covariance."""
RESCALE_FACTOR = 3.0
PROBE_ROUNDS = 8
PROBE_LARGEST_STEP = 3.0
PROBE_SMALLEST_STEP = 1e-9
PRIOR_DOMINATED_SHARE = 0.9
"""Share of the curvature of ``log p(z)`` in one coordinate at a mode, carried
by the Jacobian of the logit, above which the coordinate is drawn in ``z``.

The likelihood then contributes less than a tenth of that curvature, and its
curvature in the cube, the difference of the two, would be dominated by the
error of the finite differences."""
CENTRE_BEYOND_FACE = 3.0
"""Largest distance of the centre of a component beyond a face of the cube, in
scale units of the component, in a coordinate drawn in the cube.

A centre further out, where the likelihood peaks beyond the face, is moved
back to that distance along the regression of the other coordinates on the
moved ones, so that the shape of the component at the face is kept."""
SMALLEST_ACCEPTANCE = 1e-3
"""Smallest share of the draws of a component that fall inside the cube.

Below it, the coordinate drawn in the cube that its draws leave most often is
drawn in ``z`` instead, and the component is built again. The draws outside
the cube cost no likelihood call: this guard bounds the work of discarding
them, not the statistics, since the weights of the mixture compensate the
share discarded."""
ACCEPTANCE_DRAWS = 20000
"""Draws of a component alone that estimate the share of its draws inside the
cube, with no likelihood call."""
ACCEPTANCE_SEED = 20261205
"""Seed of those draws: the estimate depends on the component only, and draws
nothing from the generator of the fit."""
UNIFORM_ANGLE_FRACTION = 0.10
"""Share of the mass of each mode given to its components in which one cyclic
coordinate is drawn from its prior, split equally over the cyclic coordinates.

A position angle loses its constraint as a shape becomes round, so its spread
grows with the axis ratio and no component centred at the mode covers it;
these components do, and keep their mass in the adaptation."""
SAMPLING_CHUNK = 65536
"""Largest number of draws of the proposal made at once, before those outside
the cube are discarded."""

_FAST_KEYS = {"name", "seed", "starts", "scan", "draws", "max_iterations", "execution"}

FLAG_PARETO = "pareto_k_above_0.7"
FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC = "effective_sample_size_at_most_100"
FLAG_SEVERAL_MODES = "several_modes"
FLAG_HESSIAN = "hessian_not_positive_definite"
FLAG_OPTIMIZER = "optimizer_not_converged"
FLAG_HESSIAN_SUPPORT = "hessian_outside_support"
FLAG_INTERVALS_IMPRECISE = "interval_ends_imprecise"
FLAG_OUTSIDE_EXTENSION_DOMAIN = "outside_extension_domain"
REASON_EFFECTIVE_SAMPLE_SIZE = "effective_sample_size_below_400"
"""Reason recorded when first draws are drawn again for their effective sample
size; not a flag."""

# The Pareto shape and the effective sample size are those of the draws the
# fit returns. A fit whose returned draws have a Pareto shape above 0.7 or an
# effective sample size of at most 100 is unreliable.
# A posterior with several modes is unreliable too: the starts may miss a
# mode, and the masses the mixture gives to the modes it finds can be far
# from the true ones while the Pareto shape and the effective sample size
# stay within their limits.
# A mode whose curvature could not be measured inside the posterior support
# has a fallback Laplace covariance, of unknown quality: unreliable too.
# A fit whose interval ends stay imprecise after the extension is unreliable,
# and so is a fit with flagged first draws outside the extension domain.
UNRELIABLE_FLAGS = (
    FLAG_PARETO,
    FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC,
    FLAG_SEVERAL_MODES,
    FLAG_HESSIAN_SUPPORT,
    FLAG_INTERVALS_IMPRECISE,
    FLAG_OUTSIDE_EXTENSION_DOMAIN,
)


@dataclass(frozen=True)
class FastSettings:
    """Validated settings of the fast backend."""

    seed: int
    starts: int
    scan: int
    draws: int
    max_iterations: int
    execution: SamplerExecution
    requested_execution: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return the settings as a configuration mapping."""
        return {
            "name": FAST_BACKEND_NAME,
            "seed": self.seed,
            "starts": self.starts,
            "scan": self.scan,
            "draws": self.draws,
            "max_iterations": self.max_iterations,
            "execution": dict(self.requested_execution),
        }


def _positive_integer(value: Any, name: str, minimum: int = 1, reason: str = "") -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"fit.fast.{name} must be an integer.")

    if int(value) < minimum:
        raise ValueError(f"fit.fast.{name} must be at least {minimum}{reason}.")

    return int(value)


def resolve_fast_settings(config: Mapping[str, Any] | None = None) -> FastSettings:
    """Validate the fast-backend configuration and fill its defaults.

    Parameters
    ----------
    config : mapping, optional
        Entries of ``fit.fast``. ``name``, when present, must be ``"fast"``.

    Returns
    -------
    FastSettings
        The validated settings.

    Raises
    ------
    ValueError
        If an entry is unknown or out of its domain.
    TypeError
        If an entry has the wrong type.
    """
    raw = {} if config is None else dict(config)
    unknown = sorted(set(raw) - _FAST_KEYS)

    if unknown:
        raise ValueError(
            f"Unknown fit.fast option(s): {', '.join(unknown)}. "
            f"Available options: {', '.join(sorted(_FAST_KEYS - {'name'}))}."
        )

    name = str(raw.get("name", FAST_BACKEND_NAME)).strip().lower()

    if name != FAST_BACKEND_NAME:
        raise ValueError(f"The fast backend cannot be named {name!r}.")

    merged = {**FAST_DEFAULTS, **{k: v for k, v in raw.items() if k != "name"}}
    execution = merged.get("execution") or {}

    if not isinstance(execution, Mapping):
        raise TypeError("fit.fast.execution must be a mapping.")

    execution = {**FAST_DEFAULTS["execution"], **dict(execution)}

    seed = _positive_integer(merged["seed"], "seed", minimum=0)
    starts = _positive_integer(merged["starts"], "starts")
    scan = _positive_integer(merged["scan"], "scan")
    draws = _positive_integer(
        merged["draws"],
        "draws",
        minimum=MINIMUM_DRAWS,
        reason=(
            ": the ends of the credible intervals of a fast fit need several "
            "hundred effective draws to be precise, and the effective sample "
            "size of the weighted draws cannot exceed their number"
        ),
    )
    max_iterations = _positive_integer(merged["max_iterations"], "max_iterations")

    if scan < starts:
        raise ValueError("fit.fast.scan must be at least fit.fast.starts.")

    return FastSettings(
        seed=seed,
        starts=starts,
        scan=scan,
        draws=draws,
        max_iterations=max_iterations,
        execution=resolve_sampler_execution(execution),
        requested_execution=execution,
    )


# ---------------------------------------------------------------------------
# Evaluation of the posterior in logit-cube coordinates
# ---------------------------------------------------------------------------

_FAST_WORKER_PROBLEM: InferenceProblem | None = None


def _initialize_fast_worker(problem: InferenceProblem) -> None:
    """Install one inference problem in a worker process."""
    global _FAST_WORKER_PROBLEM

    _FAST_WORKER_PROBLEM = problem


def _cube_evaluation(
    problem: InferenceProblem,
    cube: FloatArray,
) -> tuple[FloatArray, float]:
    """Return the physical parameters and the log-likelihood at one cube point."""
    theta = np.asarray(problem.prior_transform(np.asarray(cube, dtype=float)))
    value = float(problem.log_likelihood(theta))

    if np.isnan(value) or np.isposinf(value):
        raise RuntimeError(
            "The log-likelihood returned NaN or +inf at parameters "
            f"{theta.tolist()}; the fast backend cannot continue."
        )

    return theta, value


def _worker_cube_evaluation(cube: FloatArray) -> tuple[FloatArray, float]:
    if _FAST_WORKER_PROBLEM is None:
        raise RuntimeError("The fast worker inference problem was not initialized.")

    return _cube_evaluation(_FAST_WORKER_PROBLEM, cube)


def log_jacobian(z: FloatArray) -> FloatArray:
    """Return ``sum_i log[sigmoid(z_i) (1 - sigmoid(z_i))]`` for each row."""
    z = np.atleast_2d(np.asarray(z, dtype=float))

    return -np.sum(np.logaddexp(0.0, -z) + np.logaddexp(0.0, z), axis=1)


def _log_jacobian_terms(z: FloatArray) -> FloatArray:
    """Return ``log[sigmoid(z) (1 - sigmoid(z))]`` element by element."""
    z = np.asarray(z, dtype=float)

    return -(np.logaddexp(0.0, -z) + np.logaddexp(0.0, z))


class _Evaluator:
    """Evaluate ``log p(z)`` in batches, serially or on a process pool."""

    def __init__(self, problem: InferenceProblem, pool: Any, processes: int) -> None:
        self.problem = problem
        self.pool = pool
        self.processes = processes
        self.count = 0
        self.best_log_likelihood = -np.inf
        self.best_theta: FloatArray | None = None
        self.cyclic = np.zeros(problem.ndim, dtype=bool)
        self.cyclic[list(problem.cyclic_coordinates)] = True
        # Cyclic shift of the cube, in cube units, of the cyclic coordinates.
        self.shift = np.zeros(problem.ndim)

    def cube(self, z: FloatArray) -> FloatArray:
        """Return the cube coordinates of ``z``, shifted on cyclic coordinates."""
        cube = expit(np.atleast_2d(np.asarray(z, dtype=float)))

        if np.any(self.cyclic):
            cube[:, self.cyclic] = np.mod(
                cube[:, self.cyclic] + self.shift[self.cyclic], 1.0
            )

        return cube

    def recentre(self, z: FloatArray) -> FloatArray:
        """Shift the cyclic coordinates so that ``z`` sits at the cube centre.

        The prior of a cyclic coordinate is uniform over one period of a
        likelihood periodic in it, so the shift leaves the posterior
        unchanged; it moves the cut of the period away from the mode. Returns
        ``z`` in the new coordinates.
        """
        z = np.asarray(z, dtype=float).copy()

        if not np.any(self.cyclic):
            return z

        actual = self.cube(z[None, :])[0]
        self.shift[self.cyclic] = actual[self.cyclic] - 0.5
        z[self.cyclic] = 0.0

        return z

    def to_current(self, cube: FloatArray) -> FloatArray:
        """Return the ``z`` of unshifted cube points in the current coordinates."""
        cube = np.atleast_2d(np.asarray(cube, dtype=float)).copy()

        if np.any(self.cyclic):
            cube[:, self.cyclic] = np.mod(
                cube[:, self.cyclic] - self.shift[self.cyclic], 1.0
            )

        return logit(np.clip(cube, 1e-12, 1.0 - 1e-12))

    def __call__(self, z: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return ``log p(z)``, ``log L`` and the physical parameters."""
        z = np.atleast_2d(np.asarray(z, dtype=float))
        count, ndim = z.shape
        raw = expit(z)
        inside = np.all((raw > 0.0) & (raw < 1.0) & np.isfinite(z), axis=1)
        cube = self.cube(z)
        log_likelihood = np.full(count, -np.inf)
        theta = np.full((count, ndim), np.nan)
        indices = np.flatnonzero(inside)

        if indices.size:
            tasks = [cube[index] for index in indices]

            if self.pool is None:
                results = [_cube_evaluation(self.problem, task) for task in tasks]
            else:
                chunk = max(1, len(tasks) // (4 * self.processes))
                results = self.pool.map(_worker_cube_evaluation, tasks, chunksize=chunk)

            self.count += len(tasks)

            for index, (point, value) in zip(indices, results, strict=True):
                theta[index] = point
                log_likelihood[index] = value

                if value > self.best_log_likelihood:
                    self.best_log_likelihood = value
                    self.best_theta = np.asarray(point, dtype=float).copy()

        log_posterior = np.where(
            np.isfinite(log_likelihood),
            log_likelihood + log_jacobian(z),
            -np.inf,
        )

        return log_posterior, log_likelihood, theta


# ---------------------------------------------------------------------------
# Search for the modes
# ---------------------------------------------------------------------------


def _curvature_scales(evaluate: _Evaluator, centre: FloatArray) -> FloatArray:
    """Return a diagonal estimate of the posterior standard deviations in ``z``.

    Each coordinate's step is adjusted until the second difference of
    ``log p`` is of order one, so that the step is of the order of one local
    standard deviation. A coordinate that stays flat or convex up to the
    largest step gets that step.
    """
    ndim = centre.size
    centre_value = evaluate(centre[None, :])[0][0]
    steps = np.full(ndim, 0.1)
    scales = np.full(ndim, np.nan)
    identity = np.eye(ndim)

    for _ in range(PROBE_ROUNDS):
        pending = np.flatnonzero(~np.isfinite(scales))

        if pending.size == 0:
            break

        offsets = identity[pending] * steps[pending, None]
        points = np.concatenate([centre + offsets, centre - offsets])
        values = evaluate(points)[0]
        upper = values[: pending.size]
        lower = values[pending.size :]
        second = upper - 2.0 * centre_value + lower

        for position, index in enumerate(pending):
            curvature = -second[position]

            if not np.isfinite(curvature):
                # A step that leaves the support is too long.
                if steps[index] <= PROBE_SMALLEST_STEP:
                    scales[index] = PROBE_SMALLEST_STEP
                else:
                    steps[index] = max(PROBE_SMALLEST_STEP, 0.1 * steps[index])
                continue

            if curvature <= 0.0:
                # Flat or convex: look further out.
                if steps[index] >= PROBE_LARGEST_STEP:
                    scales[index] = PROBE_LARGEST_STEP
                else:
                    steps[index] = min(PROBE_LARGEST_STEP, 10.0 * steps[index])
                continue

            estimate = steps[index] / np.sqrt(curvature)

            if 0.25 <= curvature <= 4.0:
                scales[index] = estimate
            else:
                steps[index] = float(
                    np.clip(estimate, PROBE_SMALLEST_STEP, PROBE_LARGEST_STEP)
                )

                if steps[index] in (PROBE_SMALLEST_STEP, PROBE_LARGEST_STEP):
                    scales[index] = steps[index]

    unresolved = ~np.isfinite(scales)
    scales[unresolved] = steps[unresolved]

    return scales


@dataclass
class _Search:
    """One local maximization of ``log p(z)``."""

    z: FloatArray
    log_posterior: float
    scales: FloatArray
    converged: bool
    iterations: int
    message: str
    inverse_hessian: FloatArray | None = None
    merged: bool = False


class _EnteredKnownMode(Exception):
    """A local search entered the basin of a mode already found."""


def _maximize(
    evaluate: _Evaluator,
    start: FloatArray,
    scales: FloatArray,
    *,
    max_iterations: int,
    known: list[_Mode] | None = None,
) -> _Search:
    """Maximize ``log p(z)`` by BFGS in coordinates ``z = start + scales * y``.

    A search that comes within ``MODE_MAHALANOBIS_DISTANCE`` of a mode in
    ``known`` stops there: it would converge to that mode, which is merged
    with it anyway.
    """
    ndim = start.size
    cache: dict[bytes, float] = {}
    identity = np.eye(ndim)
    precisions = [np.linalg.inv(mode.covariance) for mode in (known or [])]
    centres = [mode.z for mode in (known or [])]

    def value_at(y: FloatArray) -> float:
        key = np.asarray(y, dtype=float).tobytes()

        if key not in cache:
            cache[key] = float(evaluate((start + scales * y)[None, :])[0][0])

        return cache[key]

    def negative(y: FloatArray) -> float:
        value = value_at(y)

        return -value if np.isfinite(value) else np.inf

    def gradient(y: FloatArray) -> FloatArray:
        centre = value_at(y)
        offsets = GRADIENT_STEP * identity
        points = np.concatenate([y + offsets, y - offsets])
        values = evaluate(start + scales * points)[0]
        upper, lower = values[:ndim], values[ndim:]
        result = np.zeros(ndim)

        for index in range(ndim):
            if np.isfinite(upper[index]) and np.isfinite(lower[index]):
                result[index] = (upper[index] - lower[index]) / (2.0 * GRADIENT_STEP)
            elif np.isfinite(upper[index]) and np.isfinite(centre):
                result[index] = (upper[index] - centre) / GRADIENT_STEP
            elif np.isfinite(lower[index]) and np.isfinite(centre):
                result[index] = (centre - lower[index]) / GRADIENT_STEP

        return -result

    def callback(intermediate_result) -> None:
        z = start + scales * intermediate_result.x

        for centre, precision in zip(centres, precisions, strict=True):
            difference = z - centre

            if difference @ precision @ difference < MODE_MAHALANOBIS_DISTANCE**2:
                raise _EnteredKnownMode()

    try:
        outcome = minimize(
            negative,
            np.zeros(ndim),
            jac=gradient,
            method="BFGS",
            callback=callback if centres else None,
            options={"gtol": GRADIENT_TOLERANCE, "maxiter": max_iterations},
        )
    except _EnteredKnownMode:
        return _Search(
            z=start,
            log_posterior=-np.inf,
            scales=scales,
            converged=True,
            iterations=0,
            message="entered the basin of a mode already found",
            merged=True,
        )

    final_gradient = gradient(outcome.x)
    converged = bool(outcome.success) or bool(
        np.max(np.abs(final_gradient)) <= CONVERGED_GRADIENT
    )
    inverse_hessian = np.asarray(getattr(outcome, "hess_inv", np.eye(ndim)))

    return _Search(
        z=start + scales * outcome.x,
        log_posterior=-float(outcome.fun),
        scales=scales,
        converged=converged,
        iterations=int(outcome.nit),
        message=str(outcome.message),
        inverse_hessian=inverse_hessian,
    )


def _hessian(
    evaluate: _Evaluator,
    centre: FloatArray,
    steps: FloatArray,
) -> FloatArray:
    """Return the Hessian of ``-log p(z)`` by central differences."""
    ndim = centre.size
    points = [centre]
    offsets = np.diag(steps)

    for index in range(ndim):
        points.append(centre + offsets[index])
        points.append(centre - offsets[index])

    pairs = [(i, j) for i in range(ndim) for j in range(i + 1, ndim)]

    for i, j in pairs:
        for sign_i in (1.0, -1.0):
            for sign_j in (1.0, -1.0):
                points.append(centre + sign_i * offsets[i] + sign_j * offsets[j])

    values = evaluate(np.asarray(points))[0]

    if not np.all(np.isfinite(values)):
        raise _HessianOutsideSupport(
            "A finite-difference point of the Hessian left the posterior support."
        )

    centre_value = values[0]
    hessian = np.empty((ndim, ndim))

    for index in range(ndim):
        upper = values[1 + 2 * index]
        lower = values[2 + 2 * index]
        hessian[index, index] = (
            -(upper - 2.0 * centre_value + lower) / steps[index] ** 2
        )

    cursor = 1 + 2 * ndim

    for i, j in pairs:
        pp, pm, mp, mm = values[cursor : cursor + 4]
        cursor += 4
        hessian[i, j] = hessian[j, i] = -(pp - pm - mp + mm) / (
            4.0 * steps[i] * steps[j]
        )

    return hessian


class _HessianOutsideSupport(RuntimeError):
    """A finite-difference point of the Hessian left the posterior support."""


def _capped_steps(steps: FloatArray, z: FloatArray) -> FloatArray:
    """Return finite-difference steps that keep every point inside the support.

    Each step is at most ``LARGEST_HESSIAN_STEP`` and half the room left to
    ``LOGIT_SUPPORT_EDGE``; a step that is not finite, from a degenerate
    quasi-Newton inverse Hessian, becomes the largest step. For a search
    within ``PARKED_LOGIT`` the room is at least that largest step, so no
    point passes ``|z| = PARKED_LOGIT + LARGEST_HESSIAN_STEP``. Steps below
    the cap, those of every ordinary mode, are returned unchanged.
    """
    room = 0.5 * (LOGIT_SUPPORT_EDGE - np.abs(z))
    steps = np.where(np.isfinite(steps), steps, LARGEST_HESSIAN_STEP)

    return np.minimum(steps, np.minimum(LARGEST_HESSIAN_STEP, room))


def _parked(search: "_Search") -> bool:
    """Return whether a search stalled beyond ``PARKED_LOGIT``."""
    return bool(np.max(np.abs(search.z)) > PARKED_LOGIT)


@dataclass
class _Mode:
    """A distinct mode with its Laplace geometry."""

    z: FloatArray
    log_posterior: float
    covariance: FloatArray
    positive_definite: bool
    converged: bool
    iterations: int
    message: str
    hessian_step_change: float | None = 0.0
    hessian_outside_support: bool = False
    hessian_steps_capped: int = 0

    @property
    def log_mass(self) -> float:
        sign, log_determinant = np.linalg.slogdet(2.0 * np.pi * self.covariance)

        return float(self.log_posterior + 0.5 * log_determinant)


def _laplace_covariance(hessian: FloatArray) -> tuple[FloatArray, bool]:
    """Return the inverse of a Hessian, with its eigenvalues floored."""
    symmetric = 0.5 * (hessian + hessian.T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    largest = float(np.max(np.abs(eigenvalues)))
    positive_definite = bool(np.all(eigenvalues > 0.0))
    floor = EIGENVALUE_FLOOR * (largest if largest > 0.0 else 1.0)
    eigenvalues = np.maximum(eigenvalues, floor)
    covariance = (eigenvectors / eigenvalues) @ eigenvectors.T

    return 0.5 * (covariance + covariance.T), positive_definite


def _geometry(
    evaluate: _Evaluator, search: _Search
) -> tuple[FloatArray, bool, float | None, bool, int]:
    """Return the Laplace covariance at a mode, from two Hessian passes.

    The third value is the largest relative change of the standard deviations
    between the two passes, whose steps differ: a check of the step size.

    Every step is capped by :func:`_capped_steps`. A pass whose
    finite-difference points leave the posterior support is retried once
    with steps ten times smaller. When the retry leaves it too,
    the covariance of the first pass is kept, or, in the first pass, the
    inverse Hessian of the optimizer is used, and the fourth value is True:
    the mode then has a fallback covariance and the fit is flagged
    unreliable instead of stopping.

    The fifth value is the number of finite-difference steps that the cap of
    :func:`_capped_steps` changed, over the passes made: 0 when the cap did
    not bind, and the Hessian is then the one the steps give uncapped.
    """
    has_inverse = (
        search.inverse_hessian is not None
        and search.inverse_hessian.shape == (search.z.size, search.z.size)
    )

    if has_inverse:
        rough = np.sqrt(np.clip(np.diag(search.inverse_hessian), 1e-12, 1e12))
    else:
        rough = np.ones(search.z.size)

    steps = HESSIAN_STEP * search.scales * rough
    changes: list[FloatArray] = []
    covariance = None
    positive_definite = False
    capped = 0

    for _ in range(2):
        bounded = _capped_steps(steps, search.z)
        capped += int(np.count_nonzero(bounded != steps))
        steps = bounded

        try:
            try:
                hessian = _hessian(evaluate, search.z, steps)
            except _HessianOutsideSupport:
                steps = 0.1 * steps
                hessian = _hessian(evaluate, search.z, steps)
        except _HessianOutsideSupport:
            if covariance is None:
                covariance = _optimizer_covariance(search, has_inverse)
                positive_definite = False

            return covariance, positive_definite, None, True, capped

        covariance, positive_definite = _laplace_covariance(hessian)
        deviations = np.sqrt(np.diag(covariance))
        changes.append(deviations)
        steps = HESSIAN_STEP * deviations

    change = float(np.max(np.abs(changes[1] / changes[0] - 1.0)))

    return covariance, positive_definite, change, False, capped


def _optimizer_covariance(search: _Search, has_inverse: bool) -> FloatArray:
    """Return a fallback covariance at a mode from the optimizer's curvature.

    The quasi-Newton inverse Hessian of the search, mapped from its scaled
    coordinates, with its eigenvalues floored as in a Laplace covariance;
    without it, the squared scales of the search.
    """
    scales = np.asarray(search.scales, dtype=float)

    if not has_inverse:
        return np.diag(scales**2)

    covariance = scales[:, None] * np.asarray(search.inverse_hessian) * scales[None, :]
    symmetric = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    largest = float(np.max(np.abs(eigenvalues)))
    floor = EIGENVALUE_FLOOR * (largest if largest > 0.0 else 1.0)
    eigenvalues = np.maximum(eigenvalues, floor)
    covariance = (eigenvectors * eigenvalues) @ eigenvectors.T

    return 0.5 * (covariance + covariance.T)


def _distinct(
    candidate: FloatArray,
    modes: list[_Mode],
) -> bool:
    for mode in modes:
        difference = candidate - mode.z
        distance = float(difference @ np.linalg.solve(mode.covariance, difference))

        if distance < MODE_MAHALANOBIS_DISTANCE**2:
            return False

    return True


# ---------------------------------------------------------------------------
# Importance proposal
# ---------------------------------------------------------------------------


def _symmetric(matrix: FloatArray) -> FloatArray:
    """Return the symmetric part of a square matrix."""
    matrix = np.asarray(matrix, dtype=float)

    return 0.5 * (matrix + matrix.T)


class _Component:
    """One Student-t component of the importance proposal.

    Each coordinate is drawn in one of three ways: in the cube coordinate
    ``u = sigmoid(z)``, in ``z``, or from its prior, ``u`` uniform and
    independent of the other coordinates. The Student-t, of
    :data:`STUDENT_DEGREES_OF_FREEDOM` degrees of freedom, has ``location``
    and ``scale`` over the coordinates not drawn from their prior, each in its
    own coordinate, ``u`` or ``z``. A draw whose cube coordinates leave
    ``(0, 1)`` has no ``z`` and is discarded, so the density of the component
    in ``z``, the density in its own coordinates times the Jacobian of the
    logit of the coordinates drawn in the cube or from their prior,
    integrates to its acceptance, the share of its draws inside the cube.

    Parameters
    ----------
    location : ndarray
        Centre, shape ``(ndim,)``; its entries for the coordinates drawn from
        their prior are not used.
    scale : ndarray
        Scale matrix, shape ``(ndim, ndim)``; its block over the coordinates
        not drawn from their prior must be positive definite, and the rest is
        not used.
    cube : ndarray of bool
        Coordinates drawn in the cube.
    uniform : ndarray of bool
        Coordinates drawn from their prior.
    acceptance : float, optional
        Share of the draws inside the cube, in ``(0, 1]``. Without it, it is
        estimated from :data:`ACCEPTANCE_DRAWS` draws of the component, and may
        then be 0, or is 1 when no coordinate is drawn in the cube.
    """

    def __init__(
        self,
        location: FloatArray,
        scale: FloatArray,
        cube: NDArray[np.bool_],
        uniform: NDArray[np.bool_],
        acceptance: float | None = None,
    ) -> None:
        self.location = np.array(location, dtype=float)
        self.scale = _symmetric(scale)
        self.cube = np.array(cube, dtype=bool)
        self.uniform = np.array(uniform, dtype=bool)

        if np.any(self.cube & self.uniform):
            raise ValueError(
                "A coordinate cannot be drawn both in the cube and from its prior."
            )

        self.free = ~self.uniform
        dimension = int(np.count_nonzero(self.free))
        nu = STUDENT_DEGREES_OF_FREEDOM
        self.cholesky = np.linalg.cholesky(self.scale[np.ix_(self.free, self.free)])
        self.log_determinant = 2.0 * float(np.sum(np.log(np.diag(self.cholesky))))
        self.constant = float(
            gammaln(0.5 * (nu + dimension))
            - gammaln(0.5 * nu)
            - 0.5 * dimension * np.log(nu * np.pi)
        )
        self.marginal_acceptance = np.ones(self.ndim)

        if acceptance is not None:
            if not 0.0 < float(acceptance) <= 1.0:
                raise ValueError(
                    "The acceptance of a component must lie in (0, 1], got "
                    f"{acceptance!r}."
                )

            self.acceptance = float(acceptance)
        elif np.any(self.cube):
            self.acceptance, self.marginal_acceptance = self._inside_shares()
        else:
            self.acceptance = 1.0

    @property
    def ndim(self) -> int:
        return int(self.location.size)

    def _student(self, rng: np.random.Generator, count: int) -> FloatArray:
        """Return ``count`` Student-t draws of the coordinates not drawn
        from their prior, in their own coordinates."""
        nu = STUDENT_DEGREES_OF_FREEDOM
        normal = rng.standard_normal((count, self.cholesky.shape[0]))
        chi = rng.chisquare(nu, size=count) / nu

        return self.location[self.free] + (normal @ self.cholesky.T) / np.sqrt(chi)[
            :, None
        ]

    def _inside_shares(self) -> tuple[float, FloatArray]:
        """Return the share of the draws inside the cube, and that share in
        each coordinate alone, from draws that do not touch the fit's
        generator."""
        draws = self._student(
            np.random.default_rng(ACCEPTANCE_SEED), ACCEPTANCE_DRAWS
        )
        values = draws[:, self.cube[self.free]]
        within = (values > 0.0) & (values < 1.0)
        marginal = np.ones(self.ndim)
        marginal[self.cube] = np.mean(within, axis=0)

        return float(np.mean(np.all(within, axis=1))), marginal

    def with_uniform(self, index: int) -> "_Component":
        """Return the component with coordinate ``index`` drawn from its prior."""
        uniform = self.uniform.copy()
        uniform[index] = True

        return _Component(
            self.location, self.scale, self.cube, uniform, acceptance=self.acceptance
        )

    def coordinates(self, z: FloatArray) -> FloatArray:
        """Return the points ``z`` in the coordinates of the component."""
        values = np.array(np.atleast_2d(z), dtype=float)
        values[:, self.cube] = expit(values[:, self.cube])

        return values

    def draw(
        self, rng: np.random.Generator, count: int
    ) -> tuple[FloatArray, NDArray[np.bool_]]:
        """Return ``count`` draws in ``z`` and whether each lies in the cube.

        A draw outside the cube gets the placeholder ``z = 0`` in the
        coordinates it leaves and must be discarded.
        """
        z = np.empty((count, self.ndim))
        z[:, self.free] = self._student(rng, count)

        if np.any(self.uniform):
            uniform = rng.random((count, int(np.count_nonzero(self.uniform))))
            z[:, self.uniform] = logit(
                np.clip(uniform, np.finfo(float).tiny, 1.0 - np.finfo(float).epsneg)
            )

        inside = np.ones(count, dtype=bool)

        if np.any(self.cube):
            values = z[:, self.cube]
            within = (values > 0.0) & (values < 1.0)
            inside = np.all(within, axis=1)
            z[:, self.cube] = logit(np.where(within, values, 0.5))

        return z, inside

    def log_density(self, z: FloatArray) -> FloatArray:
        """Return the log-density of the component in ``z``."""
        z = np.atleast_2d(np.asarray(z, dtype=float))
        values = self.coordinates(z)[:, self.free]
        whitened = solve_triangular(
            self.cholesky, (values - self.location[self.free]).T, lower=True
        ).T
        distance = np.sum(whitened**2, axis=1)
        nu = STUDENT_DEGREES_OF_FREEDOM
        dimension = self.cholesky.shape[0]
        result = (
            self.constant
            - 0.5 * self.log_determinant
            - 0.5 * (nu + dimension) * np.log1p(distance / nu)
        )
        jacobian = self.cube | self.uniform

        if np.any(jacobian):
            result = result + np.sum(_log_jacobian_terms(z[:, jacobian]), axis=1)

        return result


class _Proposal:
    """Mixture of Student-t components and the prior, in ``z`` coordinates.

    ``weights`` are the shares of the components among the draws kept, which
    the defensive share :data:`DEFENSIVE_FRACTION` of the prior joins. The
    draws come from the mixture whose weights divide those shares by the
    acceptance of each component, and the draws outside the cube, or outside
    the coordinates that double precision represents, are discarded, so
    that the kept draws carry those shares on average. Their density is that
    of the mixture restricted to the support, up to a constant that cancels
    in normalized importance weights. The acceptance only chooses the
    weights of the mixture, so its error changes the efficiency of the draws,
    not their density.
    """

    def __init__(self, components: list[_Component], weights: FloatArray) -> None:
        self.components = list(components)
        weights = np.asarray(weights, dtype=float)

        if (
            not self.components
            or weights.shape != (len(self.components),)
            or not np.all(np.isfinite(weights))
            or not np.all(weights > 0.0)
        ):
            raise ValueError(
                "A proposal needs one positive finite weight per component."
            )

        acceptances = np.array([component.acceptance for component in self.components])

        if not np.all(acceptances > 0.0):
            raise ValueError(
                "A proposal needs components some of whose draws fall inside the "
                "cube."
            )

        self.design_weights = weights / np.sum(weights)
        drawn = (1.0 - DEFENSIVE_FRACTION) * self.design_weights / acceptances
        total = float(np.sum(drawn)) + DEFENSIVE_FRACTION
        self.component_weights = drawn / total
        self.defensive_weight = DEFENSIVE_FRACTION / total
        self.acceptance = float(
            np.sum(self.component_weights * acceptances) + self.defensive_weight
        )
        self.raw_draws = 0

    @property
    def ndim(self) -> int:
        return self.components[0].ndim

    def _draw(
        self, rng: np.random.Generator, count: int
    ) -> tuple[FloatArray, NDArray[np.bool_]]:
        """Return ``count`` draws of the mixture and whether each is kept."""
        choices = rng.choice(
            len(self.components) + 1,
            size=count,
            p=np.append(self.component_weights, self.defensive_weight),
        )
        z = np.empty((count, self.ndim))
        inside = np.ones(count, dtype=bool)

        for index, component in enumerate(self.components):
            rows = np.flatnonzero(choices == index)

            if rows.size:
                z[rows], inside[rows] = component.draw(rng, rows.size)

        rows = np.flatnonzero(choices == len(self.components))

        if rows.size:
            uniform = rng.random((rows.size, self.ndim))
            z[rows] = logit(
                np.clip(uniform, np.finfo(float).tiny, 1.0 - np.finfo(float).epsneg)
            )

        cube = expit(z)

        return z, inside & np.all((cube > 0.0) & (cube < 1.0), axis=1)

    def sample(self, rng: np.random.Generator, count: int) -> FloatArray:
        """Draw ``count`` points inside the support."""
        pieces = []
        kept = 0

        while kept < count:
            need = count - kept
            size = int(min(SAMPLING_CHUNK, np.ceil(1.1 * need / self.acceptance) + 16))
            z, inside = self._draw(rng, size)
            self.raw_draws += size
            pieces.append(z[inside])
            kept += int(np.count_nonzero(inside))

        return np.concatenate(pieces)[:count]

    def log_density(self, z: FloatArray) -> FloatArray:
        """Return the log-density of the proposal, up to a constant."""
        z = np.atleast_2d(np.asarray(z, dtype=float))

        return np.logaddexp(
            logsumexp(self.component_terms(z), axis=0),
            np.log(self.defensive_weight) + log_jacobian(z),
        )

    def component_terms(self, z: FloatArray) -> FloatArray:
        """Return ``log w_k + log q_k(z)`` for every Student-t component."""
        z = np.atleast_2d(np.asarray(z, dtype=float))

        return np.stack(
            [
                np.log(weight) + component.log_density(z)
                for component, weight in zip(
                    self.components, self.component_weights, strict=True
                )
            ]
        )


def _curvature_measured(mode: "_Mode") -> bool:
    """Return whether the covariance of a mode inverts a finite-difference
    Hessian, inside the support, none of whose eigenvalues was floored."""
    if not mode.positive_definite or mode.hessian_outside_support:
        return False

    eigenvalues = np.linalg.eigvalsh(_symmetric(mode.covariance))

    # A floored eigenvalue of the Hessian makes the ratio of the extreme
    # eigenvalues of the covariance equal EIGENVALUE_FLOOR.
    return bool(
        eigenvalues[0] > 0.0
        and eigenvalues[0] > (1.0 + 1e-6) * EIGENVALUE_FLOOR * eigenvalues[-1]
    )


def _capped_centre(
    centre: FloatArray, scale: FloatArray, cube: NDArray[np.bool_]
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Return a centre no further than :data:`CENTRE_BEYOND_FACE` beyond a face.

    A coordinate drawn in the cube whose centre lies further beyond a face of
    the cube, in scale units of the component, is moved back to that
    distance, and every other coordinate moves along its regression on the
    moved ones, as the conditional mean of the component does. The second
    value marks the moved coordinates.
    """
    centre = np.array(centre, dtype=float)
    deviation = np.sqrt(np.diag(scale))
    lower = -CENTRE_BEYOND_FACE * deviation
    upper = 1.0 + CENTRE_BEYOND_FACE * deviation
    capped = np.zeros(centre.size, dtype=bool)

    for _ in range(centre.size):
        beyond = cube & ~capped & ((centre < lower) | (centre > upper))

        if not np.any(beyond):
            break

        capped |= beyond
        moved = np.flatnonzero(capped)
        target = np.clip(centre[moved], lower[moved], upper[moved])
        centre = centre + scale[:, moved] @ np.linalg.solve(
            scale[np.ix_(moved, moved)], target - centre[moved]
        )

    return centre, capped


def _cube_component(
    mode: "_Mode", cyclic: NDArray[np.bool_]
) -> tuple[_Component, dict[str, Any]]:
    """Return the component of one mode and the record of how it was built.

    Let ``log p(z) = l(u(z)) + sum_i log J_i(z_i)``, with ``u = sigmoid(z)``
    and ``J_i = sigmoid(z_i) (1 - sigmoid(z_i))``, and let ``H`` be the
    inverse of the Laplace covariance of the mode in ``z``. At the mode the
    gradient in ``z`` vanishes, so the gradient of the likelihood in ``u`` is
    ``g_i = -(1 - 2 sigmoid_i) / J_i``, and its curvature, in the mixed
    coordinates that take ``u`` in the set ``S`` and ``z`` elsewhere, is
    ``A (H - D_S) A``, with ``A`` the diagonal of ``1 / J_i`` in ``S`` and 1
    elsewhere and ``D_S`` that of ``1 - 2 sigmoid_i + 2 sigmoid_i^2``, the
    curvature of the logit's Jacobian, in ``S``. The component is the
    Student-t at the Newton centre of that Gaussian approximation, which may
    lie beyond a face of the cube.

    ``S`` holds the coordinates that are not cyclic and whose share
    ``D_ii / H_ii`` of the curvature is at most
    :data:`PRIOR_DOMINATED_SHARE`. While the curvature in the mixed
    coordinates is not positive definite, the coordinate of ``S`` with the
    largest share is drawn in ``z`` instead. The centre is then held within
    :data:`CENTRE_BEYOND_FACE` of the faces, and while fewer than
    :data:`SMALLEST_ACCEPTANCE` of the draws fall inside the cube, the
    coordinate that the draws leave most often is drawn in ``z`` instead. A
    mode whose curvature is a fallback, or a floored Hessian, keeps the
    Student-t of its Laplace covariance in ``z``, as does a mode whose set
    ``S`` empties.
    """
    ndim = mode.z.size
    covariance = _symmetric(mode.covariance)
    none = np.zeros(ndim, dtype=bool)
    in_z = _Component(mode.z, covariance, none, none)
    record: dict[str, Any] = {
        "curvature_measured": False,
        "cube": [],
        "prior_dominated": [],
        "released": [],
        "capped": [],
        "acceptance": 1.0,
    }

    if not _curvature_measured(mode):
        return in_z, record

    record["curvature_measured"] = True
    precision = _symmetric(np.linalg.inv(covariance))
    sigmoid = expit(mode.z)
    jacobian = sigmoid * (1.0 - sigmoid)
    logit_curvature = 1.0 - 2.0 * sigmoid + 2.0 * sigmoid**2
    share = logit_curvature / np.diag(precision)
    cube = ~cyclic & (share <= PRIOR_DOMINATED_SHARE)
    record["prior_dominated"] = np.flatnonzero(~cyclic & ~cube).tolist()
    released: list[int] = []

    while np.any(cube):
        factor = np.where(cube, 1.0 / jacobian, 1.0)
        mixed_precision = _symmetric(
            factor[:, None]
            * (precision - np.diag(np.where(cube, logit_curvature, 0.0)))
            * factor[None, :]
        )

        if not np.all(np.linalg.eigvalsh(mixed_precision) > 0.0):
            candidates = np.flatnonzero(cube)
            worst = int(candidates[np.argmax(share[candidates])])
            cube[worst] = False
            released.append(worst)
            continue

        scale = _symmetric(np.linalg.inv(mixed_precision))
        gradient = np.where(cube, -(1.0 - 2.0 * sigmoid) / jacobian, 0.0)
        centre = np.where(cube, sigmoid, mode.z) + scale @ gradient
        centre, capped = _capped_centre(centre, scale, cube)
        component = _Component(centre, scale, cube, none)

        if component.acceptance >= SMALLEST_ACCEPTANCE:
            record.update(
                cube=np.flatnonzero(cube).tolist(),
                released=released,
                capped=np.flatnonzero(capped).tolist(),
                acceptance=float(component.acceptance),
            )
            return component, record

        candidates = np.flatnonzero(cube)
        worst = int(candidates[np.argmin(component.marginal_acceptance[candidates])])
        cube[worst] = False
        released.append(worst)

    record["released"] = released

    return in_z, record


def _initial_proposal(
    modes: list["_Mode"], cyclic: NDArray[np.bool_]
) -> tuple[_Proposal, list[dict[str, Any]]]:
    """Return the proposal of the modes and the records of their components.

    Each mode has the share of its Laplace mass among the modes. Of it,
    :data:`UNIFORM_ANGLE_FRACTION` goes to one component per cyclic
    coordinate, the component of the mode with that coordinate drawn from its
    prior, in equal parts, and the rest to the component of the mode.
    """
    log_masses = np.array([mode.log_mass for mode in modes])
    masses = np.exp(log_masses - np.max(log_masses))
    masses = masses / np.sum(masses)
    angles = np.flatnonzero(cyclic)
    uniform_share = UNIFORM_ANGLE_FRACTION if angles.size else 0.0
    components: list[_Component] = []
    weights: list[float] = []
    records = []

    for mode, mass in zip(modes, masses, strict=True):
        component, record = _cube_component(mode, cyclic)
        components.append(component)
        weights.append((1.0 - uniform_share) * float(mass))

        for angle in angles:
            components.append(component.with_uniform(int(angle)))
            weights.append(uniform_share * float(mass) / angles.size)

        records.append(record)

    return _Proposal(components, np.asarray(weights)), records


def _adapted_proposal(batch: "_Batch", proposal: _Proposal) -> _Proposal | None:
    """Return the proposal adapted to the weighted draws, or None.

    Every component that draws no coordinate from its prior takes, in
    proportion to its responsibility for the draws, their weighted mean and
    covariance in its own coordinates; the adapted proposal holds it at half
    the mass it takes beside the moment-matched component at the other half,
    so that the coverage of the first is kept. A component with fewer than
    five effective draws per dimension, or whose moment-matched component
    would keep fewer than :data:`SMALLEST_ACCEPTANCE` of its draws inside the
    cube, is kept whole, with the mass it takes, and a covariance that is not
    positive definite cancels the adaptation.
    The components that draw a coordinate from its prior are kept with their
    share of the proposal.
    """
    weights = np.exp(batch.log_weights)
    kept = weights > 0.0
    z = batch.z[kept]
    weights = weights[kept]
    terms = proposal.component_terms(z)
    responsibilities = np.exp(terms - logsumexp(terms, axis=0))
    ndim = proposal.ndim
    adapted: list[_Component] = []
    masses: list[float] = []
    uniform: list[_Component] = []
    uniform_weights: list[float] = []

    for index, component in enumerate(proposal.components):
        if np.any(component.uniform):
            uniform.append(component)
            uniform_weights.append(float(proposal.design_weights[index]))
            continue

        share = weights * responsibilities[index]
        total = float(np.sum(share))
        effective = total**2 / float(np.sum(share**2)) if total > 0 else 0.0

        if effective < 5.0 * ndim:
            adapted.append(component)
            masses.append(max(total, 1e-12))
            continue

        values = component.coordinates(z)
        mean = share @ values / total
        centred = values - mean
        covariance = _symmetric((share[:, None] * centred).T @ centred / total)

        if not np.all(np.linalg.eigvalsh(covariance) > 0.0):
            return None

        matched = _Component(mean, covariance, component.cube, np.zeros(ndim, dtype=bool))

        if matched.acceptance < SMALLEST_ACCEPTANCE:
            adapted.append(component)
            masses.append(total)
            continue

        adapted.extend([component, matched])
        masses.extend([0.5 * total, 0.5 * total])

    masses_array = np.asarray(masses)
    masses_array = (1.0 - float(np.sum(uniform_weights))) * masses_array / np.sum(
        masses_array
    )

    return _Proposal(
        adapted + uniform, np.concatenate([masses_array, uniform_weights])
    )


@dataclass
class _Batch:
    """One batch of weighted importance draws."""

    z: FloatArray
    theta: FloatArray
    log_likelihood: FloatArray
    log_weights: FloatArray
    pareto_k: float
    effective_sample_size: float
    raw_log_weights: FloatArray


def _weighted_batch(
    evaluate: _Evaluator,
    proposal: _Proposal,
    rng: np.random.Generator,
    count: int,
) -> _Batch:
    z = proposal.sample(rng, count)
    log_posterior, log_likelihood, theta = evaluate(z)
    log_weights = log_posterior - proposal.log_density(z)
    smoothed = pareto_smoothed_log_weights(log_weights)

    return _Batch(
        z=z,
        theta=theta,
        log_likelihood=log_likelihood,
        log_weights=smoothed.log_weights,
        pareto_k=smoothed.pareto_k,
        effective_sample_size=smoothed.effective_sample_size,
        raw_log_weights=log_weights,
    )


@dataclass
class _Stage:
    """The importance draws of one fit: a first batch and one adaptation.

    ``raw_draws`` counts the draws of the proposals before those outside the
    support were discarded; they cost no likelihood call.
    """

    batch: _Batch
    adapted: bool
    pareto_k_before_adaptation: float
    raw_draws: int = 0


def _importance_stage(
    evaluate: _Evaluator,
    proposal: _Proposal,
    rng: np.random.Generator,
    count: int,
) -> _Stage:
    """Draw ``count`` weighted points, adapting the proposal once if needed."""
    started = proposal.raw_draws
    batch = _weighted_batch(evaluate, proposal, rng, count)
    raw_draws = proposal.raw_draws - started
    first_pareto_k = batch.pareto_k
    adapted = False

    # One adaptation of the components, each kept at half its mass beside its
    # moment-matched update.
    if batch.pareto_k > PARETO_K_ADAPT:
        adapted_proposal = _adapted_proposal(batch, proposal)

        if adapted_proposal is not None:
            batch = _weighted_batch(evaluate, adapted_proposal, rng, count)
            raw_draws += adapted_proposal.raw_draws
            adapted = True

    return _Stage(
        batch=batch,
        adapted=adapted,
        pareto_k_before_adaptation=first_pareto_k,
        raw_draws=int(raw_draws),
    )


# ---------------------------------------------------------------------------
# The precision rule
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IntervalPrecision:
    """Monte Carlo precision of the credible-interval ends of weighted draws.

    Attributes
    ----------
    levels : tuple of float
        The levels of the four ends, :data:`PRECISION_LEVELS`.
    ends : ndarray
        The ends of every quantity, shape ``(ndim, 4)``.
    half_widths : ndarray
        The half-widths of the 68 % and of the 95 % interval of every
        quantity, shape ``(ndim, 2)``.
    errors : ndarray
        The bootstrap standard deviation of every end, without the
        calibration, shape ``(ndim, 4)``; NaN when a resample has no weight.
    ratios : ndarray
        The calibrated error of every end over the half-width of its
        interval, shape ``(ndim, 4)``; infinite when the error is not finite,
        or when it is positive and the half-width is 0.
    worst : float
        The largest ratio.
    names : tuple of str or None
        The names of the quantities, in the order of the columns, when given.
    """

    levels: tuple[float, ...]
    ends: FloatArray
    half_widths: FloatArray
    errors: FloatArray
    ratios: FloatArray
    worst: float
    names: tuple[str, ...] | None = None

    @property
    def precise(self) -> bool:
        """Whether every ratio is at most :data:`PRECISION_TOLERANCE`."""
        return bool(self.worst <= PRECISION_TOLERANCE)


def _weighted_ends(values: FloatArray, weights: FloatArray) -> FloatArray:
    """Return the ends of every column at :data:`PRECISION_LEVELS`.

    The formula is that of :func:`baymorph.stats.weighted.weighted_quantile`:
    each sorted value sits at the middle of its normalized weight in the
    cumulative distribution, between the points ``(0, smallest)`` and
    ``(1, largest)``, and the ends are linear interpolations.
    """
    order = np.argsort(values, axis=0, kind="stable")
    levels = np.asarray(PRECISION_LEVELS)
    ends = np.empty((values.shape[1], levels.size))

    for column in range(values.shape[1]):
        sorted_values = values[order[:, column], column]
        sorted_weights = weights[order[:, column]]
        normalized = sorted_weights / np.sum(sorted_weights)
        cumulative = np.cumsum(normalized) - 0.5 * normalized
        ends[column] = np.interp(
            levels,
            np.concatenate(([0.0], cumulative, [1.0])),
            np.concatenate(([sorted_values[0]], sorted_values, [sorted_values[-1]])),
        )

    return ends


def interval_precision(
    samples: FloatArray,
    weights: FloatArray,
    *,
    periodic: Mapping[int, tuple[float, float]] | None = None,
    seed: int = 0,
    names: Sequence[str] | None = None,
) -> IntervalPrecision:
    """Estimate the Monte Carlo error of the credible-interval ends.

    The ends of the 68 % and 95 % intervals of every quantity, a column of
    ``samples``, are the weighted quantiles at :data:`PRECISION_LEVELS`. Their
    errors are the standard deviations over :data:`PRECISION_RESAMPLES`
    resamples of the pairs of draws and weights, drawn with replacement, the
    same draws for every quantity. The error of an end, times
    :data:`PRECISION_CALIBRATION`, is divided by the half-width of its
    interval. The estimate measures how much the ends would move with other
    draws from the same approximation; it says nothing of a bias of the
    approximation itself.

    Parameters
    ----------
    samples : ndarray
        Draws of the quantities, shape ``(count, ndim)``, such as the
        parameters of a fit.
    weights : ndarray
        Non-negative weights of the draws, shape ``(count,)``, with a
        positive finite sum.
    periodic : mapping, optional
        ``{column: (period, lower)}`` for periodic quantities. Their draws are
        first moved onto the branch of their weighted median
        (:func:`baymorph.stats.weighted.periodic_branch_values`), and the ends
        are taken on that branch.
    seed : int, optional
        Seed of the bootstrap, whose generator is
        ``numpy.random.default_rng((seed, 1))``; the fast backend passes the
        seed of the fit.
    names : sequence of str, optional
        Distinct names of the quantities, one per column, recorded in the
        result.

    Returns
    -------
    IntervalPrecision
        The ends, half-widths, errors, ratios, the largest ratio and the
        names.

    Raises
    ------
    ValueError
        If the shapes do not match or there is no quantity, a draw or a
        weight is not finite, a weight is negative, the weights do not have a
        positive finite sum, a periodic column is not the integer index of a
        quantity, or the names are not one distinct string per column.
    """
    values = np.array(samples, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if (
        values.ndim != 2
        or weights.ndim != 1
        or values.shape[0] != weights.size
        or values.shape[1] < 1
    ):
        raise ValueError(
            "samples must have shape (count, ndim), with ndim at least 1, and "
            "weights shape (count,)."
        )

    if names is not None:
        names = tuple(names)

        if (
            len(names) != values.shape[1]
            or not all(isinstance(name, str) for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(
                f"names must hold one distinct string for each of the "
                f"{values.shape[1]} columns of samples."
            )

    if values.shape[0] < 2:
        raise ValueError("The precision of interval ends needs at least two draws.")

    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(weights)):
        raise ValueError("Draws and weights must be finite.")

    if np.any(weights < 0.0):
        raise ValueError("Weights must be non-negative.")

    with np.errstate(over="ignore"):
        total = float(np.sum(weights))

    if not (np.isfinite(total) and total > 0.0):
        raise ValueError("Weights must have a positive finite sum.")

    # Normalized, so that no sum of resampled weights can overflow.
    weights = weights / total
    count, ndim = values.shape

    for column, (period, lower) in (periodic or {}).items():
        if (
            isinstance(column, bool)
            or not isinstance(column, (int, np.integer))
            or not 0 <= column < ndim
        ):
            raise ValueError(
                f"A periodic column must be an integer index of the {ndim} "
                f"quantities, got {column!r}."
            )

        values[:, column] = periodic_branch_values(
            values[:, column], weights, period=float(period), lower=float(lower)
        )

    ends = _weighted_ends(values, weights)
    rng = np.random.default_rng((int(seed), 1))
    replicates = np.empty((PRECISION_RESAMPLES, ndim, len(PRECISION_LEVELS)))

    for resample in range(PRECISION_RESAMPLES):
        index = rng.integers(0, count, count)
        resampled = weights[index]

        if not np.sum(resampled) > 0.0:
            replicates[resample] = np.nan
            continue

        replicates[resample] = _weighted_ends(values[index], resampled)

    errors = np.std(replicates, axis=0, ddof=1)
    half_widths = np.stack(
        [0.5 * (ends[:, 2] - ends[:, 1]), 0.5 * (ends[:, 3] - ends[:, 0])], axis=1
    )
    # The 2.275 and 97.725 % ends are compared with the 95 % half-width, the
    # 15.87 and 84.13 % ends with the 68 % half-width.
    matching = half_widths[:, [1, 0, 0, 1]]

    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(
            matching > 0.0,
            PRECISION_CALIBRATION * errors / matching,
            np.where(errors > 0.0, np.inf, 0.0),
        )

    ratios = np.where(np.isfinite(errors), ratios, np.inf)

    return IntervalPrecision(
        levels=PRECISION_LEVELS,
        ends=ends,
        half_widths=half_widths,
        errors=errors,
        ratios=ratios,
        worst=float(np.max(ratios)),
        names=names,
    )


def _cyclic_ranges(problem: InferenceProblem) -> dict[int, tuple[float, float]]:
    """Return ``{index: (period, lower)}`` of the periodic coordinates.

    The prior of a periodic coordinate is uniform over one period, so the
    prior transform maps the cube coordinate 0 to the lower end of the range
    and 1 to its upper end. The transform is checked to be linear at 0.5.

    Raises
    ------
    ValueError
        If the prior transform of a periodic coordinate is not uniform over a
        finite positive range.
    """
    ranges: dict[int, tuple[float, float]] = {}

    for index in problem.cyclic_coordinates:
        values = []

        for position in (0.0, 0.5, 1.0):
            cube = np.full(problem.ndim, 0.5)
            cube[index] = position
            theta = np.asarray(problem.prior_transform(cube), dtype=float)
            values.append(float(theta[index]))

        lower, middle, upper = values
        period = upper - lower

        if not (
            np.isfinite(lower)
            and np.isfinite(period)
            and period > 0.0
            and abs(middle - (lower + 0.5 * period)) <= 1e-9 * period
        ):
            name = problem.parameter_names[index]
            raise ValueError(
                f"The prior of the periodic parameter {name!r} must be uniform "
                "over one finite period for the precision of its interval ends."
            )

        ranges[int(index)] = (period, lower)

    return ranges


def _reliability(
    *,
    pareto_k: float,
    effective_sample_size: float,
    modes: int,
    hessian_outside_support: bool,
    positive_definite: bool,
    converged: bool,
    precise: bool | None = None,
) -> tuple[list[str], bool]:
    """Return the flags of a fit and whether it is reliable.

    ``pareto_k`` and ``effective_sample_size`` are those of the draws the fit
    returns; ``precise`` is the verdict of the precision rule on them, or
    None when the rule did not run.
    """
    flags: list[str] = []

    if not pareto_k <= PARETO_K_UNRELIABLE:
        flags.append(FLAG_PARETO)

    if not effective_sample_size > CATASTROPHIC_EFFECTIVE_SAMPLE_SIZE:
        flags.append(FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC)

    if modes > 1:
        flags.append(FLAG_SEVERAL_MODES)

    if not positive_definite:
        flags.append(FLAG_HESSIAN)

    if not converged:
        flags.append(FLAG_OPTIMIZER)

    if hessian_outside_support:
        flags.append(FLAG_HESSIAN_SUPPORT)

    if precise is False:
        flags.append(FLAG_INTERVALS_IMPRECISE)

    return flags, not any(flag in UNRELIABLE_FLAGS for flag in flags)


def _precision_record(
    problem: InferenceProblem, precision: IntervalPrecision | None
) -> dict[str, Any]:
    """Return the record of the precision rule for the diagnostics.

    ``quantities`` maps the name of every judged quantity to its four ratios.
    """

    def encoded(value: float) -> float | None:
        return float(value) if np.isfinite(value) else None

    record: dict[str, Any] = {
        "tolerance": float(PRECISION_TOLERANCE),
        "calibration": float(PRECISION_CALIBRATION),
        "resamples": int(PRECISION_RESAMPLES),
        "levels": [float(level) for level in PRECISION_LEVELS],
        "worst": None,
        "precise": None,
        "quantities": None,
    }

    if precision is not None:
        names = (
            problem.parameter_names if precision.names is None else precision.names
        )
        record["worst"] = encoded(precision.worst)
        record["precise"] = precision.precise
        record["quantities"] = {
            name: [encoded(value) for value in ratios]
            for name, ratios in zip(names, precision.ratios, strict=True)
        }

    return record


def _precision_inputs(
    problem: InferenceProblem,
    samples: FloatArray,
    ranges: Mapping[int, tuple[float, float]],
) -> tuple[tuple[str, ...], FloatArray, dict[int, tuple[float, float]]]:
    """Return the names, the draws and the periods of the judged quantities.

    The problem declares them (:meth:`InferenceProblem.precision_quantities`);
    a problem that declares none has every parameter judged, a cyclic one on
    the branch of its posterior.

    Raises
    ------
    TypeError
        If the declaration is neither None nor a :class:`PrecisionQuantities`.
    ValueError
        If it does not hold one row per draw.
    """
    quantities = problem.precision_quantities(samples)

    if quantities is None:
        return tuple(problem.parameter_names), samples, dict(ranges)

    if not isinstance(quantities, PrecisionQuantities):
        raise TypeError(
            "The precision quantities of a problem must be a PrecisionQuantities "
            "or None."
        )

    if quantities.values.shape[0] != samples.shape[0]:
        raise ValueError(
            "The precision quantities of a problem must hold one row per draw: "
            f"{quantities.values.shape[0]} rows for {samples.shape[0]} draws."
        )

    return quantities.names, quantities.values, dict(quantities.periodic)


def _declared_domain(
    problem: InferenceProblem, posterior: PosteriorSamples
) -> dict[str, Any]:
    """Return the problem's record of the domain of the first draws.

    The problem knows what its parameters mean and declares the domain; the
    backend only asks. A problem that declares none lies outside.

    Raises
    ------
    TypeError
        If the record is not a mapping with a boolean ``inside``.
    """
    record = problem.extension_domain(posterior.samples, posterior.weights)

    if record is None:
        return {"declared": False, "inside": False}

    if not isinstance(record, Mapping) or not isinstance(record.get("inside"), bool):
        raise TypeError(
            "The extension domain of a problem must be a mapping with a "
            "boolean 'inside'."
        )

    return dict(record)


def _extension_reason(
    *,
    pareto_k: float,
    effective_sample_size: float,
    geometry: Mapping[str, Any],
    precision: IntervalPrecision | None,
) -> str | None:
    """Return why the first draws of a fit are drawn again, or None.

    A fit whose first draws are catastrophic, with a Pareto shape above
    :data:`PARETO_K_CATASTROPHIC`, an effective sample size of at most
    :data:`CATASTROPHIC_EFFECTIVE_SAMPLE_SIZE`, several modes or a fallback
    curvature, is never drawn again. Otherwise flagged first draws, with a
    Pareto shape above 0.7 (when :data:`EXTEND_PARETO_FLAGGED` is True) or an
    effective sample size below :data:`FLAGGED_EFFECTIVE_SAMPLE_SIZE`, are
    drawn again, and so are unflagged first draws whose interval ends are
    imprecise.
    """
    if (
        not pareto_k <= PARETO_K_CATASTROPHIC
        or not effective_sample_size > CATASTROPHIC_EFFECTIVE_SAMPLE_SIZE
        or geometry["modes"] > 1
        or geometry["hessian_outside_support"]
    ):
        return None

    if not pareto_k <= PARETO_K_UNRELIABLE:
        return FLAG_PARETO if EXTEND_PARETO_FLAGGED else None

    if not effective_sample_size >= FLAGGED_EFFECTIVE_SAMPLE_SIZE:
        return REASON_EFFECTIVE_SAMPLE_SIZE

    if precision is not None and not precision.precise:
        return FLAG_INTERVALS_IMPRECISE

    return None


# ---------------------------------------------------------------------------
# The backend
# ---------------------------------------------------------------------------


def _named(problem: InferenceProblem, theta: FloatArray | None) -> dict[str, float]:
    if theta is None:
        return {}

    return {
        name: float(value)
        for name, value in zip(problem.parameter_names, theta, strict=True)
    }


def _judged_stage(
    problem: InferenceProblem,
    stage: _Stage,
    geometry: Mapping[str, Any],
    ranges: Mapping[int, tuple[float, float]],
    seed: int,
) -> tuple[PosteriorSamples, list[str], bool, IntervalPrecision | None]:
    """Return the posterior of a stage, its flags, reliability and precision.

    The precision rule runs only on draws that no other flag makes
    unreliable, on the quantities that the problem declares from the draws
    of the posterior that the fit returns, with its normalized weights.
    """
    batch = stage.batch
    kept = np.isfinite(batch.log_weights) & np.all(np.isfinite(batch.theta), axis=1)
    weights = np.exp(batch.log_weights[kept])

    if not np.any(weights > 0.0):
        raise RuntimeError("Every fast importance draw has zero weight.")

    posterior = PosteriorSamples(
        samples=batch.theta[kept],
        weights=weights,
        parameter_names=problem.parameter_names,
        log_likelihood=batch.log_likelihood[kept],
    )
    sampling = {
        "pareto_k": batch.pareto_k,
        "effective_sample_size": batch.effective_sample_size,
        **geometry,
    }
    flags, reliable = _reliability(**sampling)
    precision = None

    if reliable:
        names, values, periodic = _precision_inputs(
            problem, posterior.samples, ranges
        )
        precision = interval_precision(
            values, posterior.weights, periodic=periodic, seed=seed, names=names
        )
        flags, reliable = _reliability(**sampling, precise=precision.precise)

    return posterior, flags, reliable, precision


def run_fast_inference(
    problem: InferenceProblem,
    settings: FastSettings,
    *,
    progress_label: str | None = None,
) -> InferenceResult:
    """Approximate the posterior of one problem with the fast method.

    Parameters
    ----------
    problem : InferenceProblem
        Complete backend-neutral problem.
    settings : FastSettings
        Validated settings.
    progress_label : str, optional
        Label printed with the progress messages.

    Returns
    -------
    InferenceResult
        Weighted draws without evidence, with diagnostics and flags.
    """
    if not isinstance(problem, InferenceProblem):
        raise TypeError("problem must be an InferenceProblem instance.")

    ndim = problem.ndim
    rng = np.random.default_rng(settings.seed)
    talk = progress_label is not None and settings.execution.progress
    started = time.perf_counter()
    counts: dict[str, int] = {}

    # The periods are read before any likelihood call, so that a periodic
    # coordinate whose prior is not uniform is refused at once.
    ranges = _cyclic_ranges(problem)

    if talk:
        print()
        print("────────────────────────────────────────────────────")
        print(f"Running fast fit: {progress_label}")
        print(f"ndim={ndim}")
        print("────────────────────────────────────────────────────")

    with sampler_pool(
        settings.execution.processes,
        initializer=_initialize_fast_worker,
        initargs=(problem,),
    ) as pool:
        evaluate = _Evaluator(problem, pool, settings.execution.processes)

        # 1. Scan of the cube.
        exponent = int(np.ceil(np.log2(settings.scan)))
        sobol = qmc.Sobol(ndim, scramble=True, seed=rng)
        cube = sobol.random_base2(exponent)[: settings.scan]
        cube = np.concatenate([np.full((1, ndim), 0.5), cube])
        cube = np.clip(cube, 1e-12, 1.0 - 1e-12)
        scan_z = logit(cube)
        scan_values = evaluate(scan_z)[0]
        counts["scan"] = evaluate.count

        if not np.any(np.isfinite(scan_values)):
            raise RuntimeError(
                "Every point of the scan has zero posterior density; the "
                "fast backend cannot find a starting point."
            )

        order = np.argsort(-np.where(np.isfinite(scan_values), scan_values, -np.inf))
        start_cubes = [cube[index] for index in order[: settings.starts]]

        # 2-4. Local maxima, merged into distinct modes with their geometry.
        modes: list[_Mode] = []
        merged = 0
        parked: list[_Search] = []
        recentred = False

        for start_cube in start_cubes:
            start = evaluate.to_current(start_cube)[0]
            scales = _curvature_scales(evaluate, start)
            search = _maximize(
                evaluate,
                start,
                scales,
                max_iterations=settings.max_iterations,
                known=modes,
            )

            if not search.merged:
                new_scales = _curvature_scales(evaluate, search.z)
                ratio = new_scales / search.scales

                if np.any((ratio > RESCALE_FACTOR) | (ratio < 1.0 / RESCALE_FACTOR)):
                    search = _maximize(
                        evaluate,
                        search.z,
                        new_scales,
                        max_iterations=settings.max_iterations,
                        known=modes,
                    )

            if search.merged or (modes and not _distinct(search.z, modes)):
                merged += 1
                continue

            if not np.isfinite(search.log_posterior):
                continue

            if _parked(search):
                parked.append(search)
                continue

            if not recentred and np.any(evaluate.cyclic):
                # Move the cut of every cyclic coordinate half a period away
                # from the first mode, then polish the mode in the new
                # coordinates, where the Jacobian of the logit has changed.
                centre = evaluate.recentre(search.z)
                recentred = True
                search = _maximize(
                    evaluate,
                    centre,
                    _curvature_scales(evaluate, centre),
                    max_iterations=settings.max_iterations,
                )

                if not np.isfinite(search.log_posterior):
                    continue

                if _parked(search):
                    parked.append(search)
                    continue

            covariance, positive_definite, change, outside, capped = _geometry(
                evaluate, search
            )
            modes.append(
                _Mode(
                    z=search.z,
                    log_posterior=search.log_posterior,
                    covariance=covariance,
                    positive_definite=positive_definite,
                    converged=search.converged,
                    iterations=search.iterations,
                    message=search.message,
                    hessian_step_change=change,
                    hessian_outside_support=outside,
                    hessian_steps_capped=capped,
                )
            )

        counts["optimization"] = evaluate.count - counts["scan"]

        if not modes and parked:
            # Every search stalled at the edge, as on a posterior piled
            # against a bound beyond what the logit coordinates represent:
            # the best is kept with the optimizer's curvature, flagged.
            search = max(parked, key=lambda item: item.log_posterior)
            has_inverse = search.inverse_hessian is not None and (
                search.inverse_hessian.shape == (search.z.size, search.z.size)
            )
            modes.append(
                _Mode(
                    z=search.z,
                    log_posterior=search.log_posterior,
                    covariance=_optimizer_covariance(search, has_inverse),
                    positive_definite=False,
                    converged=search.converged,
                    iterations=search.iterations,
                    message=search.message,
                    hessian_step_change=None,
                    hessian_outside_support=True,
                )
            )

        if not modes:
            raise RuntimeError("The fast backend found no finite posterior mode.")

        # A fallback covariance is of unknown quality, and so is the Laplace
        # mass computed from it: the flag is taken over every mode found,
        # before a mode can be dropped for its mass.
        outside_support = any(mode.hessian_outside_support for mode in modes)

        # Like the flag, the steps that the cap changed are counted over every
        # mode found: a dropped mode's mass decided which modes the draws use.
        steps_capped = sum(mode.hessian_steps_capped for mode in modes)

        # A mode whose Laplace mass is negligible beside the best is dropped.
        best_log_mass = max(mode.log_mass for mode in modes)
        modes = sorted(
            (
                mode
                for mode in modes
                if best_log_mass - mode.log_mass <= MODE_LOG_MASS_WINDOW
            ),
            key=lambda mode: -mode.log_mass,
        )

        # 5. Importance draws, with one adaptation. Building the proposal
        # draws nothing from the generator and calls no likelihood.
        proposal, component_records = _initial_proposal(modes, evaluate.cyclic)
        # The extension repeats the draws from this state of the generator, so
        # that an extended fit is the fit of that many draws with this seed.
        state = copy.deepcopy(rng.bit_generator.state)
        stage = _importance_stage(evaluate, proposal, rng, settings.draws)
        raw_draws = stage.raw_draws
        counts["draws"] = evaluate.count - counts["scan"] - counts["optimization"]
        counts["extension"] = 0
        geometry = {
            "modes": len(modes),
            "hessian_outside_support": outside_support,
            "positive_definite": all(mode.positive_definite for mode in modes),
            "converged": all(mode.converged for mode in modes),
        }
        posterior, flags, reliable, precision = _judged_stage(
            problem, stage, geometry, ranges, settings.seed
        )
        extension = None
        domain = None
        reason = _extension_reason(
            pareto_k=stage.batch.pareto_k,
            effective_sample_size=stage.batch.effective_sample_size,
            geometry=geometry,
            precision=precision,
        )
        flagged = not (
            stage.batch.pareto_k <= PARETO_K_UNRELIABLE
            and stage.batch.effective_sample_size >= FLAGGED_EFFECTIVE_SAMPLE_SIZE
        )

        # Flagged first draws are drawn again only inside the extension
        # domain; outside it the fit is unreliable.
        if EXTENSION_DOMAIN_GATE and flagged and reason is not None:
            domain = _declared_domain(problem, posterior)

            if not domain["inside"]:
                reason = None
                flags = [*flags, FLAG_OUTSIDE_EXTENSION_DOMAIN]
                reliable = False

        # 6. Flagged first draws that are not catastrophic, and imprecise
        # interval ends of a fit that is otherwise reliable, repeat step 5
        # once, with more draws.
        if reason is not None:
            first = stage
            first_worst = None if precision is None else precision.worst
            extension_rng = np.random.Generator(type(rng.bit_generator)())
            extension_rng.bit_generator.state = state
            before = evaluate.count
            stage = _importance_stage(
                evaluate,
                proposal,
                extension_rng,
                EXTENSION_FACTOR * settings.draws,
            )
            raw_draws += stage.raw_draws
            counts["extension"] = evaluate.count - before
            posterior, flags, reliable, precision = _judged_stage(
                problem, stage, geometry, ranges, settings.seed
            )
            extension = {
                "draws": int(EXTENSION_FACTOR * settings.draws),
                "reason": reason,
                "first_run": {
                    "pareto_k": float(first.batch.pareto_k),
                    "pareto_k_before_adaptation": float(
                        first.pareto_k_before_adaptation
                    ),
                    "adapted": bool(first.adapted),
                    "effective_sample_size": float(first.batch.effective_sample_size),
                    "precision_worst": (
                        float(first_worst)
                        if first_worst is not None and np.isfinite(first_worst)
                        else None
                    ),
                },
            }

        batch = stage.batch
        best_theta = evaluate.best_theta
        best_log_likelihood = evaluate.best_log_likelihood
        total = evaluate.count

    seconds = time.perf_counter() - started
    configuration = settings.as_dict()
    configuration["execution"] = settings.execution.as_dict()

    mode_records = []

    for mode in modes:
        cube = evaluate.cube(mode.z[None, :])[0]
        theta = np.asarray(problem.prior_transform(np.clip(cube, 0.0, 1.0)))
        mode_records.append(
            {
                "parameters": _named(problem, theta),
                "log_posterior_logit_cube": float(mode.log_posterior),
                "standard_deviations_logit_cube": np.sqrt(
                    np.diag(mode.covariance)
                ).tolist(),
                "log_laplace_mass_logit_cube": float(mode.log_mass),
                "hessian_step_change": (
                    None
                    if mode.hessian_step_change is None
                    else float(mode.hessian_step_change)
                ),
                "hessian_outside_support": bool(mode.hessian_outside_support),
                "hessian_steps_capped": int(mode.hessian_steps_capped),
                "positive_definite": bool(mode.positive_definite),
                "converged": bool(mode.converged),
                "iterations": int(mode.iterations),
                "message": mode.message,
            }
        )

    names = problem.parameter_names

    def named(indices: list[int]) -> list[str]:
        return [names[index] for index in indices]

    proposal_record = {
        "uniform_fraction": (
            float(UNIFORM_ANGLE_FRACTION) if problem.cyclic_coordinates else 0.0
        ),
        "modes": [
            {
                "curvature_measured": bool(record["curvature_measured"]),
                "cube_parameters": named(record["cube"]),
                "prior_dominated": named(record["prior_dominated"]),
                "released": named(record["released"]),
                "capped": named(record["capped"]),
                "acceptance": float(record["acceptance"]),
            }
            for record in component_records
        ],
        "raw_draws": int(raw_draws),
    }
    diagnostics = {
        "backend": FAST_BACKEND_NAME,
        "method": FAST_METHOD,
        "evidence": None,
        "calls": int(total),
        "evaluations": {key: int(value) for key, value in counts.items()},
        "draws": int(settings.draws),
        "draws_total": int(batch.theta.shape[0]),
        "draws_with_weight": int(np.count_nonzero(posterior.weights > 0.0)),
        "extension": extension,
        "extension_domain": domain,
        "pareto_k": float(batch.pareto_k),
        "pareto_k_before_adaptation": float(stage.pareto_k_before_adaptation),
        "adapted": bool(stage.adapted),
        "effective_sample_size": float(batch.effective_sample_size),
        "ess": float(batch.effective_sample_size),
        "precision": _precision_record(problem, precision),
        "modes": mode_records,
        "proposal": proposal_record,
        "starts_merged": int(merged),
        "starts_parked": int(len(parked)),
        "hessian_steps_capped": int(steps_capped),
        "cyclic_parameters": [
            problem.parameter_names[index] for index in problem.cyclic_coordinates
        ],
        "cyclic_shift_cube": [
            float(evaluate.shift[index]) for index in problem.cyclic_coordinates
        ],
        "raw_log_weights": [
            float(value) if np.isfinite(value) else None
            for value in batch.raw_log_weights
        ],
        "maximum_log_likelihood_found": float(best_log_likelihood),
        "maximum_likelihood_parameters_found": _named(problem, best_theta),
        "flags": flags,
        "reliable": bool(reliable),
        "seconds": float(seconds),
        "seed": int(settings.seed),
    }

    if talk:
        print("────────────────────────────────────────────────────")
        print(f"Completed fast fit: {progress_label}")
        print(f"pareto_k={batch.pareto_k:.3g}  ESS={batch.effective_sample_size:.4g}")
        print(f"ncall={total}  modes={len(modes)}  seconds={seconds:.1f}")

        if extension is not None:
            print(f"draws repeated with {extension['draws']} ({extension['reason']})")

        if precision is not None:
            print(
                f"interval-end precision={precision.worst:.3g} "
                f"(at most {PRECISION_TOLERANCE:g})"
            )
        print(
            "reliable=yes"
            if reliable
            else "reliable=NO: run the evidence mode for this target"
        )

        if flags:
            print(f"flags={', '.join(flags)}")

        print("────────────────────────────────────────────────────")

    return InferenceResult(
        posterior=posterior,
        evidence=None,
        diagnostics=diagnostics,
        provenance={
            "backend": FAST_BACKEND_NAME,
            "method": FAST_METHOD,
            "sampler": configuration,
        },
    )


class FastBackend(InferenceBackend):
    """Backend of the fast mode: an approximate posterior without evidence.

    Parameters
    ----------
    problem : InferenceProblem
        Complete backend-neutral problem.
    config : mapping, optional
        Entries of ``fit.fast``: ``seed``, ``starts``, ``scan``, ``draws``,
        ``max_iterations`` and ``execution``.

    Notes
    -----
    The backend writes no evidence, so its results cannot enter a model
    comparison. See AD-057 and :func:`run_fast_inference`.
    """

    def __init__(
        self,
        *,
        problem: InferenceProblem,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        settings = resolve_fast_settings(config)
        super().__init__(problem=problem, config=settings.as_dict())
        self.settings = settings

    @property
    def name(self) -> str:
        """Return the stable backend identifier."""
        return FAST_BACKEND_NAME

    def fit(self, *, progress_label: str | None = None) -> InferenceResult:
        """Approximate the posterior and return weighted draws without evidence."""
        return run_fast_inference(
            self.problem,
            self.settings,
            progress_label=progress_label,
        )


__all__ = [
    "FAST_BACKEND_NAME",
    "FAST_DEFAULTS",
    "FAST_METHOD",
    "FastBackend",
    "FastSettings",
    "IntervalPrecision",
    "UNRELIABLE_FLAGS",
    "interval_precision",
    "resolve_fast_settings",
    "run_fast_inference",
]
