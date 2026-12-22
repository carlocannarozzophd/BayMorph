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

1. rounds of independent climbs, from points read from the data and from points
   of the prior, find the local maxima (:mod:`baymorph.fitting.search`): on the
   whitened residuals of a Gaussian likelihood, or by BFGS without them;
2. every distinct maximum is challenged, and a rule stops the climbs when enough
   of them agree on the best one, and says whether the search is sure;
3. maxima closer than three standard deviations are merged;
4. the Hessian at each distinct mode gives a Student-t component of an
   importance proposal, beside a defensive component equal to the prior;
5. draws from the proposal are weighted by the exact posterior and the
   weights are Pareto-smoothed; one moment-matched adaptation follows when
   the Pareto shape exceeds 0.5;
6. a bootstrap of the weighted draws estimates the Monte Carlo error of the
   ends of the 68 % and 95 % credible intervals of every parameter; when an
   error exceeds the precision rule, or when the draws are flagged without
   being catastrophic and inside the domain that the problem declares, step
   5 is repeated once with four times the draws, from the same proposal and
   the same state of the generator.

The products are weighted draws with their exact log-likelihoods, and
diagnostics whose flags state when the approximation is unreliable. A fit is
never reliable when the rule on the climbs is not met, when any evaluated
point, of the search or of the draws, is better than the modes it kept by more
than :data:`~baymorph.fitting.search.BETTER_POINT_MARGIN` in ``log p``, or when
its proposal was adapted to too few effective draws. The precision rule bounds
the Monte Carlo error of the interval ends, not their bias: a bias of the
approximation, such as near a prior bound, is outside it.
"""

from __future__ import annotations

import copy
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit, gammaln, logit, logsumexp, ndtr

from baymorph.fitting.backend import InferenceBackend
from baymorph.fitting.execution import (
    SamplerExecution,
    resolve_sampler_execution,
    sampler_pool,
)
from baymorph.fitting.problem import InferenceProblem
from baymorph.fitting.search import (
    BETTER_POINT_MARGIN,
    ORIGIN_DATA,
    ORIGIN_PRIOR,
    ROUND_CLIMBS,
    SAME_MODE_DISTANCE,
    Climb,
    SearchResult,
    SeenPoint,
    StartsRule,
    initialize_worker,
    missed_share,
    search_log_prior,
    search_modes,
    search_to_cube,
    worker_problem,
)
from baymorph.results import InferenceResult, PosteriorSamples
from baymorph.stats.importance import pareto_smoothed_log_weights
from baymorph.stats.weighted import periodic_branch_values

FloatArray = NDArray[np.float64]

FAST_BACKEND_NAME = "fast"
FAST_METHOD = "multistart_logit_laplace_psis_v4"

FAST_DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "starts": 64,
    "scan": 256,
    "draws": 2000,
    "max_iterations": 500,
    "execution": {"processes": "auto", "progress": True},
}

# The default of ``starts`` is the largest number of climbs. The rule of the
# search needs 24 that converged and 4 that agree on the best mode; the climbs
# from 24 to 64 are for the posteriors in which few climbs reach it.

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
MODE_MAHALANOBIS_DISTANCE = SAME_MODE_DISTANCE
MODE_LOG_MASS_WINDOW = 20.0
MODE_LOG_MASS_SCREEN = 2.0 * MODE_LOG_MASS_WINDOW
"""An end of the search whose mass, estimated with the curvature of its climb, is
below the best by more than this is dropped before its Hessian is measured. Twice
the window of the measured masses, since the estimate is rough."""
HESSIAN_STEP = 0.1
EIGENVALUE_FLOOR = 1e-8
LARGEST_HESSIAN_STEP = 3.0
"""Largest finite-difference step of the Laplace Hessian, in logit coordinates."""
LOGIT_SUPPORT_EDGE = 36.0
"""|z| below the float64 edge of the logit coordinates, where expit(z) rounds to
exactly 1 (from z = 36.737); no finite-difference step reaches past it."""
PARKED_LOGIT = 30.0
"""|z| beyond which the end of a climb is set aside, parked at the edge of the
logit coordinates.

A climb that stalls there ran along flat directions of the posterior: a real
mode so far out would need a derivative of the log-likelihood of about e^30
with respect to the cube coordinate at a prior bound. Such an end is not given a
covariance."""
ADAPTATION_DRAWS_PER_PARAMETER = 10.0
"""Effective draws per parameter that the first draws of the proposal need for the
adaptation made from them to be trusted. With fewer, the adapted proposal can miss a
part of the posterior that its own draws never show. On three simulated galaxies,
adaptations to 2 or 3 effective draws per parameter left the widths of some parameters
at 0.25 to 0.56 of those of a better sampling, with Pareto shapes of 0.33 to 0.58. A
first value, not calibrated."""

_FAST_KEYS = {"name", "seed", "starts", "scan", "draws", "max_iterations", "execution"}

FLAG_PARETO = "pareto_k_above_0.7"
FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC = "effective_sample_size_at_most_100"
FLAG_SEVERAL_MODES = "several_modes"
FLAG_HESSIAN = "hessian_not_positive_definite"
FLAG_OPTIMIZER = "optimizer_not_converged"
FLAG_HESSIAN_SUPPORT = "hessian_outside_support"
FLAG_INTERVALS_IMPRECISE = "interval_ends_imprecise"
FLAG_OUTSIDE_EXTENSION_DOMAIN = "outside_extension_domain"
FLAG_BETTER_POINT = "better_point_than_modes"
FLAG_SEARCH_UNSURE = "search_not_sure"
FLAG_ADAPTATION = "adapted_from_few_draws"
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
# A fit is unreliable when any point it evaluated, in the search or in the draws,
# exceeds the kept modes by more than BETTER_POINT_MARGIN: a better solution
# exists. It is unreliable too when the climbs ended before the rule of the search
# was met: a better solution may exist.
# A fit whose proposal was adapted to too few effective draws is unreliable: the
# Pareto shape of such draws can look good while they miss a part of the posterior.
UNRELIABLE_FLAGS = (
    FLAG_PARETO,
    FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC,
    FLAG_SEVERAL_MODES,
    FLAG_HESSIAN_SUPPORT,
    FLAG_INTERVALS_IMPRECISE,
    FLAG_OUTSIDE_EXTENSION_DOMAIN,
    FLAG_BETTER_POINT,
    FLAG_SEARCH_UNSURE,
    FLAG_ADAPTATION,
)


@dataclass(frozen=True)
class FastSettings:
    """Validated settings of the fast backend.

    ``starts`` is the largest number of climbs of the search, which stops
    earlier when its rule is met. The rule needs 24 climbs that converged
    (:class:`baymorph.fitting.search.StartsRule`): with fewer allowed, every fit
    is unreliable, and says so when it starts. ``scan`` is the number of points of
    the prior examined in every round of climbs.
    """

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

    if scan < min(starts, ROUND_CLIMBS):
        raise ValueError(
            "fit.fast.scan must be at least the number of climbs of one round, "
            f"min(fit.fast.starts, {ROUND_CLIMBS})."
        )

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
    return _cube_evaluation(worker_problem(), cube)


def log_jacobian(z: FloatArray) -> FloatArray:
    """Return ``sum_i log[sigmoid(z_i) (1 - sigmoid(z_i))]`` for each row."""
    z = np.atleast_2d(np.asarray(z, dtype=float))

    return -np.sum(np.logaddexp(0.0, -z) + np.logaddexp(0.0, z), axis=1)


class _Evaluator:
    """Evaluate ``log p(z)`` in batches, serially or on a process pool."""

    def __init__(self, problem: InferenceProblem, pool: Any, processes: int) -> None:
        self.problem = problem
        self.pool = pool
        self.processes = processes
        self.count = 0
        self.best_log_likelihood = -np.inf
        self.best_theta: FloatArray | None = None
        # The best point in the log posterior of the search coordinates, in which
        # a cyclic coordinate has a flat prior whatever its shift.
        self.best_seen: SeenPoint | None = None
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

    def include(self, found: SearchResult) -> None:
        """Take over the evaluations of a search and the best points it saw."""
        self.count += found.scan_evaluations + found.climb_evaluations
        self.best_seen = found.best
        self.best_log_likelihood = found.best_likelihood.log_likelihood
        self.best_theta = found.best_likelihood.theta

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
        self._remember(np.where(self.cyclic, cube, z), log_likelihood, theta)

        return log_posterior, log_likelihood, theta

    def _remember(
        self, y: FloatArray, log_likelihood: FloatArray, theta: FloatArray
    ) -> None:
        """Keep the best point in the log posterior of the search coordinates."""
        finite = np.flatnonzero(np.isfinite(log_likelihood))

        if not finite.size:
            return

        values = log_likelihood[finite] + search_log_prior(y[finite], self.cyclic)
        top = int(np.argmax(values))
        index = finite[top]

        if self.best_seen is None or values[top] > self.best_seen.log_posterior:
            self.best_seen = SeenPoint(
                y[index].copy(),
                theta[index].copy(),
                float(log_likelihood[index]),
                float(values[top]),
            )


# ---------------------------------------------------------------------------
# Geometry of the modes
# ---------------------------------------------------------------------------


@dataclass
class _Search:
    """One local maximum of ``log p(z)``, as a climb left it."""

    z: FloatArray
    log_posterior: float
    scales: FloatArray
    converged: bool
    iterations: int
    message: str
    inverse_hessian: FloatArray | None = None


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


def _parked(end: Climb, cyclic: NDArray[np.bool_]) -> bool:
    """Return whether a climb stalled beyond ``PARKED_LOGIT``."""
    return bool(np.any(np.abs(end.y[~cyclic]) > PARKED_LOGIT))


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


def _search_of_climb(evaluate: _Evaluator, end: Climb) -> _Search:
    """Return the end of a climb in the logit coordinates of the draws.

    A cyclic coordinate goes from the cube coordinate of the search to the logit
    of the shifted cube, and its scale is multiplied by the derivative of the
    second with respect to the first. At the mode on which the period was
    recentred the logit terms of the cyclic coordinates are stationary, so the
    maximum of one density is the maximum of the other.
    """
    z = evaluate.to_current(search_to_cube(end.y, evaluate.cyclic))[0]
    z = np.where(evaluate.cyclic, z, end.y)
    fraction = expit(z)
    stretch = np.where(evaluate.cyclic, 1.0 / (fraction * (1.0 - fraction)), 1.0)

    return _Search(
        z=z,
        log_posterior=float(evaluate(z[None, :])[0][0]),
        scales=end.scales * stretch,
        converged=end.converged,
        iterations=end.iterations,
        message=end.message,
        inverse_hessian=end.inverse_hessian,
    )


def _modes_of_search(
    evaluate: _Evaluator, found: SearchResult
) -> tuple[list[_Mode], int, int]:
    """Return the distinct modes of a search with their Laplace geometry.

    The highest end that is not parked is the first mode; the cut of every
    cyclic coordinate is moved half a period away from it. The other ends follow
    in decreasing ``log p``. An end whose mass, estimated with the curvature of
    its climb, is negligible beside the best is dropped before its Hessian is
    measured, and an end within three standard deviations of a mode already
    kept, in the measured curvature, is merged with it.

    Returns
    -------
    tuple
        The modes, the number of climbs merged into a mode that another climb
        had reached, and the number of climbs parked at the edge.
    """
    modes: list[_Mode] = []
    ends = [mode for mode in found.modes if not _parked(mode.end, evaluate.cyclic)]
    parked = [mode for mode in found.modes if _parked(mode.end, evaluate.cyclic)]
    merged = sum(len(mode.climbs) - 1 for mode in ends)

    if ends:
        floor = max(mode.log_mass for mode in ends) - MODE_LOG_MASS_SCREEN
        cube = search_to_cube(ends[0].end.y, evaluate.cyclic)
        evaluate.recentre(evaluate.to_current(cube)[0])

        for position, mode in enumerate(ends):
            if position and mode.log_mass < floor:
                continue

            search = _search_of_climb(evaluate, mode.end)

            if modes and not _distinct(search.z, modes):
                merged += 1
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
    elif parked:
        # Every climb stalled at the edge, as on a posterior piled against a
        # bound beyond what the logit coordinates represent: the best is kept
        # with the curvature of its climb, flagged.
        search = _search_of_climb(evaluate, parked[0].end)
        modes.append(
            _Mode(
                z=search.z,
                log_posterior=search.log_posterior,
                covariance=_optimizer_covariance(search, True),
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

    return modes, merged, sum(len(mode.climbs) for mode in parked)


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


class _Proposal:
    """Mixture of Student-t components and the prior, in ``z`` coordinates."""

    def __init__(
        self,
        locations: FloatArray,
        covariances: FloatArray,
        component_weights: FloatArray,
    ) -> None:
        self.locations = np.atleast_2d(np.asarray(locations, dtype=float))
        self.scales = np.asarray(covariances, dtype=float).reshape(
            (self.locations.shape[0],) + (self.locations.shape[1],) * 2
        )
        weights = np.asarray(component_weights, dtype=float)
        self.component_weights = weights / np.sum(weights)
        self.cholesky = np.stack([np.linalg.cholesky(scale) for scale in self.scales])
        self.log_determinants = 2.0 * np.sum(
            np.log(np.diagonal(self.cholesky, axis1=1, axis2=2)), axis=1
        )

    @property
    def ndim(self) -> int:
        return int(self.locations.shape[1])

    def sample(self, rng: np.random.Generator, count: int) -> FloatArray:
        """Draw ``count`` points."""
        nu = STUDENT_DEGREES_OF_FREEDOM
        defensive = rng.random(count) < DEFENSIVE_FRACTION
        components = rng.choice(
            self.component_weights.size, size=count, p=self.component_weights
        )
        normal = rng.standard_normal((count, self.ndim))
        chi = rng.chisquare(nu, size=count) / nu
        uniform = rng.random((count, self.ndim))
        tiny = np.finfo(float).tiny
        prior_draws = logit(np.clip(uniform, tiny, 1.0 - np.finfo(float).epsneg))
        student = (
            self.locations[components]
            + np.einsum("kij,kj->ki", self.cholesky[components], normal)
            / np.sqrt(chi)[:, None]
        )

        return np.where(defensive[:, None], prior_draws, student)

    def log_density(self, z: FloatArray) -> FloatArray:
        """Return the log-density of the proposal."""
        z = np.atleast_2d(np.asarray(z, dtype=float))

        return np.logaddexp(
            np.log1p(-DEFENSIVE_FRACTION) + logsumexp(self.component_terms(z), axis=0),
            np.log(DEFENSIVE_FRACTION) + log_jacobian(z),
        )

    def component_terms(self, z: FloatArray) -> FloatArray:
        """Return ``log w_k + log t_k(z)`` for every Student-t component."""
        z = np.atleast_2d(np.asarray(z, dtype=float))
        nu = STUDENT_DEGREES_OF_FREEDOM
        ndim = self.ndim
        constant = (
            gammaln(0.5 * (nu + ndim))
            - gammaln(0.5 * nu)
            - 0.5 * ndim * np.log(nu * np.pi)
        )
        terms = []

        for location, cholesky, log_determinant, weight in zip(
            self.locations,
            self.cholesky,
            self.log_determinants,
            self.component_weights,
            strict=True,
        ):
            whitened = np.linalg.solve(cholesky, (z - location).T).T
            distance = np.sum(whitened**2, axis=1)
            terms.append(
                np.log(weight)
                + constant
                - 0.5 * log_determinant
                - 0.5 * (nu + ndim) * np.log1p(distance / nu)
            )

        return np.stack(terms)


def _adapted_proposal(batch: "_Batch", proposal: _Proposal) -> _Proposal | None:
    """Return the proposal moment-matched to the weighted draws, or None.

    Every Student-t component takes the weighted mean and covariance of the
    draws in proportion to its responsibility for them. A component with
    fewer than five effective draws per dimension keeps its location, scale
    and weight, and a covariance that is not positive definite cancels the
    adaptation.
    """
    weights = np.exp(batch.log_weights)
    kept = weights > 0.0
    z = batch.z[kept]
    weights = weights[kept]
    terms = proposal.component_terms(z)
    responsibilities = np.exp(terms - logsumexp(terms, axis=0))
    ndim = proposal.ndim
    locations, scales, masses = [], [], []

    for index in range(responsibilities.shape[0]):
        component = weights * responsibilities[index]
        total = float(np.sum(component))
        effective = total**2 / float(np.sum(component**2)) if total > 0 else 0.0

        if effective < 5.0 * ndim:
            locations.append(proposal.locations[index])
            scales.append(proposal.scales[index])
            masses.append(max(total, 1e-12))
            continue

        mean = component @ z / total
        centred = z - mean
        covariance = (component[:, None] * centred).T @ centred / total
        covariance = 0.5 * (covariance + covariance.T)

        if not np.all(np.linalg.eigvalsh(covariance) > 0.0):
            return None

        locations.append(mean)
        scales.append(covariance)
        masses.append(total)

    return _Proposal(np.stack(locations), np.stack(scales), np.asarray(masses))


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

    The values before the adaptation are those of the first batch.
    """

    batch: _Batch
    adapted: bool
    pareto_k_before_adaptation: float
    effective_sample_size_before_adaptation: float

    @property
    def few_adaptation_draws(self) -> bool:
        """Whether the proposal was adapted to too few effective draws."""
        needed = ADAPTATION_DRAWS_PER_PARAMETER * self.batch.z.shape[1]

        return self.adapted and not (
            self.effective_sample_size_before_adaptation >= needed
        )


def _importance_stage(
    evaluate: _Evaluator,
    proposal: _Proposal,
    rng: np.random.Generator,
    count: int,
) -> _Stage:
    """Draw ``count`` weighted points, adapting the proposal once if needed."""
    batch = _weighted_batch(evaluate, proposal, rng, count)
    first = batch
    adapted = False

    # One moment-matched adaptation of every component.
    if batch.pareto_k > PARETO_K_ADAPT:
        adapted_proposal = _adapted_proposal(batch, proposal)

        if adapted_proposal is not None:
            batch = _weighted_batch(evaluate, adapted_proposal, rng, count)
            adapted = True

    return _Stage(
        batch=batch,
        adapted=adapted,
        pareto_k_before_adaptation=first.pareto_k,
        effective_sample_size_before_adaptation=first.effective_sample_size,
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
        The ends of every parameter, shape ``(ndim, 4)``.
    half_widths : ndarray
        The half-widths of the 68 % and of the 95 % interval of every
        parameter, shape ``(ndim, 2)``.
    errors : ndarray
        The bootstrap standard deviation of every end, without the
        calibration, shape ``(ndim, 4)``; NaN when a resample has no weight.
    ratios : ndarray
        The calibrated error of every end over the half-width of its
        interval, shape ``(ndim, 4)``; infinite when the error is not finite,
        or when it is positive and the half-width is 0.
    worst : float
        The largest ratio.
    """

    levels: tuple[float, ...]
    ends: FloatArray
    half_widths: FloatArray
    errors: FloatArray
    ratios: FloatArray
    worst: float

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
) -> IntervalPrecision:
    """Estimate the Monte Carlo error of the credible-interval ends.

    The ends of the 68 % and 95 % intervals of every parameter are the
    weighted quantiles at :data:`PRECISION_LEVELS`. Their errors are the
    standard deviations over :data:`PRECISION_RESAMPLES` resamples of the
    pairs of draws and weights, drawn with replacement, the same draws for
    every parameter. The error of an end, times
    :data:`PRECISION_CALIBRATION`, is divided by the half-width of its
    interval. The estimate measures how much the ends would move with other
    draws from the same approximation; it says nothing of a bias of the
    approximation itself.

    Parameters
    ----------
    samples : ndarray
        Draws, shape ``(count, ndim)``.
    weights : ndarray
        Non-negative weights of the draws, shape ``(count,)``, with a
        positive finite sum.
    periodic : mapping, optional
        ``{column: (period, lower)}`` for periodic parameters. Their draws are
        first moved onto the branch of their weighted median
        (:func:`baymorph.stats.weighted.periodic_branch_values`), and the ends
        are taken on that branch.
    seed : int, optional
        Seed of the bootstrap, whose generator is
        ``numpy.random.default_rng((seed, 1))``; the fast backend passes the
        seed of the fit.

    Returns
    -------
    IntervalPrecision
        The ends, half-widths, errors, ratios and the largest ratio.

    Raises
    ------
    ValueError
        If the shapes do not match or there is no parameter, a draw or a
        weight is not finite, a weight is negative, the weights do not have a
        positive finite sum, or a periodic column is not the integer index of
        a parameter.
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
                f"parameters, got {column!r}."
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
    sure: bool = True,
    better_point: bool = False,
    few_adaptation_draws: bool = False,
) -> tuple[list[str], bool]:
    """Return the flags of a fit and whether it is reliable.

    ``pareto_k`` and ``effective_sample_size`` are those of the draws the fit
    returns; ``precise`` is the verdict of the precision rule on them, or
    None when the rule did not run. ``sure`` is the verdict of the rule of the
    search, and ``better_point`` says whether an evaluated point exceeds the
    kept modes by more than :data:`BETTER_POINT_MARGIN`. ``few_adaptation_draws``
    says whether the proposal was adapted to fewer than
    :data:`ADAPTATION_DRAWS_PER_PARAMETER` effective draws per parameter.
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

    if better_point:
        flags.append(FLAG_BETTER_POINT)

    if not sure:
        flags.append(FLAG_SEARCH_UNSURE)

    if few_adaptation_draws:
        flags.append(FLAG_ADAPTATION)

    return flags, not any(flag in UNRELIABLE_FLAGS for flag in flags)


def _precision_record(
    problem: InferenceProblem, precision: IntervalPrecision | None
) -> dict[str, Any]:
    """Return the record of the precision rule for the diagnostics."""

    def encoded(value: float) -> float | None:
        return float(value) if np.isfinite(value) else None

    record: dict[str, Any] = {
        "tolerance": float(PRECISION_TOLERANCE),
        "calibration": float(PRECISION_CALIBRATION),
        "resamples": int(PRECISION_RESAMPLES),
        "levels": [float(level) for level in PRECISION_LEVELS],
        "worst": None,
        "precise": None,
        "parameters": None,
    }

    if precision is not None:
        record["worst"] = encoded(precision.worst)
        record["precise"] = precision.precise
        record["parameters"] = {
            name: [encoded(value) for value in ratios]
            for name, ratios in zip(
                problem.parameter_names, precision.ratios, strict=True
            )
        }

    return record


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
    :data:`CATASTROPHIC_EFFECTIVE_SAMPLE_SIZE`, several modes, a fallback
    curvature, a search that is not sure or a better point than the kept modes,
    is never drawn again: no number of draws would make it reliable. Otherwise
    flagged first draws, with a Pareto shape above 0.7 (when
    :data:`EXTEND_PARETO_FLAGGED` is True) or an effective sample size below
    :data:`FLAGGED_EFFECTIVE_SAMPLE_SIZE`, are drawn again, and so are unflagged
    first draws whose interval ends are imprecise.
    """
    if (
        not pareto_k <= PARETO_K_CATASTROPHIC
        or not effective_sample_size > CATASTROPHIC_EFFECTIVE_SAMPLE_SIZE
        or geometry["modes"] > 1
        or geometry["hessian_outside_support"]
        or not geometry["sure"]
        or geometry["better_point"]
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


def _excess(evaluate: _Evaluator, modes: list[_Mode]) -> float:
    """Return how much the best point seen exceeds the best kept mode.

    Both are values of ``log p`` in the coordinates of the search. In them the
    draws of a mode lie below its maximum, so an excess above the numerical
    tolerance of the climbs, :data:`BETTER_POINT_MARGIN`, is another, better
    solution.
    """
    z = np.stack([mode.z for mode in modes])
    likelihood = np.array([mode.log_posterior for mode in modes]) - log_jacobian(z)
    values = likelihood + search_log_prior(z, evaluate.cyclic)

    return float(evaluate.best_seen.log_posterior - np.max(values))


def _search_record(
    problem: InferenceProblem,
    found: SearchResult,
    best: SeenPoint,
    excess: float,
) -> dict[str, Any]:
    """Return the record of the search for the diagnostics.

    Every ``log_posterior`` is that of the search coordinates, in which a
    cyclic parameter has a flat prior. ``ends`` holds one entry for every climb,
    with its round and its origin, the climbs of the challenges and those from the
    best point seen included. ``maxima_not_challenged`` counts the distinct maxima
    that no challenge started from.
    """
    mode_of = {
        index: number
        for number, mode in enumerate(found.modes)
        for index in mode.climbs
    }

    def encoded(value: float) -> float | None:
        return float(value) if np.isfinite(value) else None

    return {
        "method": found.ends[0].method,
        "climbs": len(found.climbs),
        "ceiling": int(found.ceiling),
        "converged": int(found.converged),
        "converged_data": int(found.converged_from(ORIGIN_DATA)),
        "converged_prior": int(found.converged_from(ORIGIN_PRIOR)),
        "hits": int(found.hits),
        "hits_credited": int(found.modes[0].credited),
        "modes": len(found.modes),
        "rounds": int(found.rounds),
        "challenges": len(found.challenges),
        "challenges_gained": sum(
            challenge.gained is not None for challenge in found.challenges
        ),
        "challenge_climbs": sum(challenge.climbs for challenge in found.challenges),
        "maxima_not_challenged": int(found.unchallenged),
        "sure": bool(found.verdict.sure),
        "reason": found.verdict.reason,
        "missed_share": missed_share(found.converged),
        "kept_log_posterior": encoded(found.modes[0].log_posterior),
        "best_point": {
            "log_posterior": float(best.log_posterior),
            "log_likelihood": float(best.log_likelihood),
            "excess_over_modes": float(excess),
            "margin": float(BETTER_POINT_MARGIN),
            "parameters": _named(problem, best.theta),
        },
        "ends": [
            {
                "origin": end.origin,
                "round": int(end.round),
                "log_posterior": encoded(end.log_posterior),
                "mode": mode_of.get(index),
                "converged": bool(end.converged),
                "iterations": int(end.iterations),
                "evaluations": int(end.evaluations),
                "message": end.message,
            }
            for index, end in enumerate(found.ends)
        ],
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
    unreliable, on the draws and normalized weights of the posterior that
    the fit returns.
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
        "few_adaptation_draws": stage.few_adaptation_draws,
        **geometry,
    }
    flags, reliable = _reliability(**sampling)
    precision = None

    if reliable:
        precision = interval_precision(
            posterior.samples, posterior.weights, periodic=ranges, seed=seed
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

    needed = StartsRule().minimum_climbs

    if settings.starts < needed:
        warnings.warn(
            f"fit.fast.starts is {settings.starts}: the search of the fast mode "
            f"needs at least {needed} climbs to be sure of its solution, so this "
            f"fit will be flagged {FLAG_SEARCH_UNSURE} and is not reliable. The "
            f"default is {FAST_DEFAULTS['starts']}.",
            UserWarning,
            stacklevel=2,
        )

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
        initializer=initialize_worker,
        initargs=(problem,),
    ) as pool:
        evaluate = _Evaluator(problem, pool, settings.execution.processes)

        # 1-2. Rounds of independent climbs, until the rule of the search is met.
        found = search_modes(
            problem,
            seed=settings.seed,
            starts=settings.starts,
            scan=settings.scan,
            max_iterations=settings.max_iterations,
            pool=pool,
        )
        evaluate.include(found)
        counts["scan"] = found.scan_evaluations

        # 3-4. Distinct modes with their geometry.
        modes, merged, parked = _modes_of_search(evaluate, found)
        counts["optimization"] = evaluate.count - counts["scan"]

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

        # 5. Importance draws, with one adaptation.
        log_masses = np.array([mode.log_mass for mode in modes])
        proposal = _Proposal(
            np.stack([mode.z for mode in modes]),
            np.stack([mode.covariance for mode in modes]),
            np.exp(log_masses - np.max(log_masses)),
        )
        # The extension repeats the draws from this state of the generator, so
        # that an extended fit is the fit of that many draws with this seed.
        state = copy.deepcopy(rng.bit_generator.state)
        stage = _importance_stage(evaluate, proposal, rng, settings.draws)
        counts["draws"] = evaluate.count - sum(counts.values())
        counts["extension"] = 0
        geometry = {
            "modes": len(modes),
            "hessian_outside_support": outside_support,
            "positive_definite": all(mode.positive_definite for mode in modes),
            "converged": all(mode.converged for mode in modes),
            "sure": found.verdict.sure,
            "better_point": _excess(evaluate, modes) > BETTER_POINT_MARGIN,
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
            stage = _importance_stage(
                evaluate,
                proposal,
                extension_rng,
                EXTENSION_FACTOR * settings.draws,
            )
            counts["extension"] = evaluate.count - sum(counts.values())
            geometry["better_point"] = _excess(evaluate, modes) > BETTER_POINT_MARGIN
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
        search_record = _search_record(
            problem, found, evaluate.best_seen, _excess(evaluate, modes)
        )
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
        "effective_sample_size_before_adaptation": float(
            stage.effective_sample_size_before_adaptation
        ),
        "adapted": bool(stage.adapted),
        "effective_sample_size": float(batch.effective_sample_size),
        "ess": float(batch.effective_sample_size),
        "precision": _precision_record(problem, precision),
        "modes": mode_records,
        "starts_merged": int(merged),
        "starts_parked": int(parked),
        "search": search_record,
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
        print(
            f"climbs={search_record['climbs']}  "
            f"search {'sure' if search_record['sure'] else 'NOT SURE'}: "
            f"{search_record['reason']}"
        )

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
