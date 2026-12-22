"""Search for the modes of a posterior with many independent climbs.

The fast backend needs the modes of ``log p`` before it can draw around them.
The search has four parts:

1. :func:`climb` goes from one point to one local maximum;
2. a round of :data:`ROUND_CLIMBS` climbs starts from points that the problem
   reads from its data and from points of the prior;
3. a challenge climbs from the points where the problem thinks that a better
   maximum may hide behind the one it is shown, for every maximum found;
4. :class:`StartsRule` stops the climbs and says whether the search is sure.

:func:`search_modes` runs the rounds, on a process pool or in the calling
process, and merges the ends of the climbs into distinct modes.

Search coordinates
------------------
A point ``y`` holds, for every sampled parameter, the logit of its unit-cube
coordinate. For a cyclic parameter, an angle whose prior covers one whole
period, it holds the cube coordinate itself, any real number taken modulo 1:
the period then has no cut for a climb to run into. The search maximizes

``log p(y) = log L(T(u(y))) + sum_i log[u_i (1 - u_i)]``

with the sum over the parameters that are not cyclic. The prior of a cyclic
parameter is uniform in its search coordinate and adds a constant only.

The climb
---------
For a Gaussian likelihood ``log L = -0.5 w.w + c``, with ``w`` the whitened
residuals (:meth:`InferenceProblem.whitened_residuals`), the climb is a
Gauss-Newton iteration: every evaluation returns the whole residual vector
instead of one number, so one gradient and one curvature matrix cost ``ndim``
evaluations, or none when the problem gives its derivatives
(:meth:`InferenceProblem.whitened_derivatives`). Every step minimizes the
quadratic model exactly inside a box, one side for each coordinate: a direction
that the data do not constrain, such as the angle of a round component, stops at
its own side and leaves the others whole. The climb has two stages:

1. in the unit cube, where the edges of the prior are plain bounds, with every
   datum weighted by ``1 / sqrt(1 + (0.1 S/N)^2)``, so that the brightest data
   do not decide alone while the model is still wrong. It chooses only where the
   second stage starts;
2. in the search coordinates, on the true ``log p``, to the end.

A problem without whitened residuals is climbed by BFGS on central differences
of ``log p``.

A Gauss-Newton matrix is never negative, so the climb does not see that a point
where the slope vanishes is a saddle. On nearly round galaxies such points lie at
a position angle far from the best one. Every climb therefore ends with a look at
its cyclic coordinates turned by a quarter, a half and three quarters of their
period, and goes on from there when one of them is higher (:func:`climb`).

A whole climb is one task: a start in, an end out. Every climb has its own
random generator and the size of a round is fixed, so the result does not depend
on the number of processes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, logit

from baymorph.fitting.problem import InferenceProblem

FloatArray = NDArray[np.float64]

METHOD_GAUSS_NEWTON = "gauss_newton"
METHOD_BFGS = "bfgs"

ORIGIN_DATA = "data"
ORIGIN_PRIOR = "prior"
ORIGIN_CHALLENGE = "challenge"
ORIGIN_BEST_POINT = "best_point"

ROUND_CLIMBS = 8
"""Climbs of one round. The rule is asked after every round, never inside one,
and the size does not follow the number of processes: the result must not."""

SAME_MODE_DISTANCE = 3.0
"""Two ends closer than this many standard deviations are the same mode."""

BETTER_POINT_MARGIN = 0.5
"""Excess in ``log p`` over the kept mode that is still put down to the numerics.

A converged climb stands on the top of its mode: in 543 pairs of climbs that ended
on one maximum the heights differ by at most 0.051, a tenth of this margin. A
greater excess belongs to another, better solution. The margin must be small,
because the posterior grows with the exponential of the excess: a second mode of
equal curvature that is higher by 4.5, the fall of a Gaussian over
:data:`SAME_MODE_DISTANCE`, holds 98.9 percent of the mass, and one higher by 0.5
holds 62 percent."""

SAME_MAXIMUM = 0.1
"""Difference in ``log p`` below which two ends are equally high. The ends of
climbs to one maximum differ by less, except at maxima thousands below the best,
where the model is wrong and they scatter by a few tenths. A point seen above the
kept mode by more than this gets a climb of its own."""

CHALLENGED_MAXIMA = 8
"""Largest number of distinct maxima that a search challenges, the kept mode
first. Only a mode that becomes the kept one later is challenged beyond it, since
the rule asks for that."""

CHALLENGES_IN_A_ROW = 4
"""Largest number of times that one round replaces the kept mode by a challenge."""

CONTINUATIONS = 3
"""Times that a climb which ended above the kept mode without converging is
taken up again."""

# Climb on whitened residuals.
GAUSS_NEWTON_ITERATIONS = 60
"""Largest number of Jacobians of the second stage of one climb."""
FIRST_STAGE_ITERATIONS = 25
"""Largest number of Jacobians of the first stage of one climb."""
FIRST_STAGE_SOFTENING = 0.1
"""Share of the signal added to the noise of a datum in the first stage."""
FIRST_STAGE_SETTLED = 0.01
"""The first stage ends when a step gains less than this share of its objective."""
GAIN_TOLERANCE = 1e-2
"""A climb has converged when a step gains less than this in ``log p`` and its
quadratic model promised less than ten times as much."""
UNMET_PROMISE = 1.0
"""Largest gain in ``log p`` that the quadratic model may still promise, in the
whole box, at an end called converged although no step there gains. The promise is
not zero at a maximum, because the derivatives are finite differences: where the
model fits badly it reached 0.55 at true maxima tens of thousands below the best. A
climb that an edge or a rough likelihood has stopped promises hundreds."""
STEP_CAP = 1.5
"""Largest change of a logit coordinate in one step, at a radius of 1."""
CUBE_STEP_CAP = 0.3
"""Largest change of a cube coordinate in one step of the first stage."""
CYCLIC_STEP_CAP = 0.12
"""Largest change of a cyclic coordinate in one step, in periods."""
LARGEST_RADIUS = 2.0
SMALLEST_RADIUS = 1e-4
STEP_TRIALS = 12
CORRECTED_STEPS = 3
"""Steps taken on one Jacobian, corrected with what the steps before showed,
before a new one is taken. One evaluation each."""
EXACT_ITERATIONS = 2
"""Least number of Jacobians measured on the exact residuals at the end of a climb
that used the derivatives of the problem."""
TURNS = (0.25, 0.5, 0.75)
"""Shares of a period by which the end of a climb turns every cyclic coordinate, to
see whether it stands on a saddle."""
TURNED_CLIMBS = 3
"""Times that a climb goes on from a turned coordinate that is higher."""
DERIVATIVE_STEP = 1e-5
"""Displacement at which the problem is asked for its derivatives."""
DIFFERENCE_STEP = 1e-2
LARGEST_DIFFERENCE_STEP = 0.03
CUBE_DIFFERENCE_STEP = 1e-3
LARGEST_CUBE_DIFFERENCE_STEP = 3e-3
CYCLIC_DIFFERENCE_STEP = 1e-3
LARGEST_CYCLIC_DIFFERENCE_STEP = 1e-3
DIFFERENCE_FRACTION = 0.05
"""Finite-difference step in units of the conditional standard deviation."""
CUBE_EDGE = 1e-9
"""Distance from the faces of the unit cube at which the first stage evaluates a
point on a face."""
NORMAL_BLOCK = 4096
"""Rows of the Jacobian multiplied at once. Small blocks stay in one thread of
the linear-algebra library, so the sums, and the climb, do not depend on it."""

# Climb by BFGS.
GRADIENT_STEP = 1e-2
GRADIENT_TOLERANCE = 1e-2
CONVERGED_GRADIENT = 0.1
RESCALE_FACTOR = 3.0
PROBE_ROUNDS = 8
PROBE_SMALLEST_STEP = 1e-9
PROBE_FIRST_STEP = 0.1
PROBE_LARGEST_STEP = 3.0
CYCLIC_PROBE_FIRST_STEP = 0.025
CYCLIC_PROBE_LARGEST_STEP = 0.25


# ---------------------------------------------------------------------------
# The posterior in search coordinates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeenPoint:
    """One evaluated point of the posterior.

    Attributes
    ----------
    y : ndarray
        Search coordinates.
    theta : ndarray
        Physical parameters.
    log_likelihood : float
        Log-likelihood.
    log_posterior : float
        ``log p(y)`` of the module.
    """

    y: FloatArray
    theta: FloatArray
    log_likelihood: float
    log_posterior: float


def _better(
    first: SeenPoint | None, second: SeenPoint | None, attribute: str
) -> SeenPoint | None:
    """Return the point with the larger ``attribute``, the first on a tie."""
    if first is None or second is None:
        return second if first is None else first

    return second if getattr(second, attribute) > getattr(first, attribute) else first


def cyclic_mask(problem: InferenceProblem) -> NDArray[np.bool_]:
    """Return a boolean mask of the cyclic coordinates of a problem."""
    mask = np.zeros(problem.ndim, dtype=bool)
    mask[list(problem.cyclic_coordinates)] = True

    return mask


def search_log_prior(y: FloatArray, cyclic: NDArray[np.bool_]) -> FloatArray:
    """Return ``sum_i log[u_i (1 - u_i)]`` of each row, without the cyclic ones."""
    y = np.where(cyclic, 0.0, np.atleast_2d(np.asarray(y, dtype=float)))
    terms = np.logaddexp(0.0, -y) + np.logaddexp(0.0, y)

    return -np.sum(np.where(cyclic, 0.0, terms), axis=1)


def cube_to_search(cube: FloatArray, cyclic: NDArray[np.bool_]) -> FloatArray:
    """Return the search coordinates of unit-cube points."""
    cube = np.asarray(cube, dtype=float)

    return np.where(cyclic, cube, logit(np.clip(cube, 1e-12, 1.0 - 1e-12)))


def search_to_cube(y: FloatArray, cyclic: NDArray[np.bool_]) -> FloatArray:
    """Return the unit-cube point of search coordinates."""
    y = np.asarray(y, dtype=float)

    return np.where(cyclic, np.mod(y, 1.0), expit(y))


def search_difference(
    first: FloatArray, second: FloatArray, cyclic: NDArray[np.bool_]
) -> FloatArray:
    """Return ``first - second``, the short way round on cyclic coordinates."""
    difference = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)

    return np.where(cyclic, difference - np.round(difference), difference)


class SearchTarget:
    """``log p(y)`` of one problem, counting and remembering its evaluations.

    Parameters
    ----------
    problem : InferenceProblem
        The problem whose posterior is searched.

    Attributes
    ----------
    evaluations : int
        Evaluations of the likelihood made through this object.
    best : SeenPoint or None
        The point of highest ``log p(y)`` evaluated so far.
    best_likelihood : SeenPoint or None
        The point of highest log-likelihood evaluated so far.
    """

    def __init__(self, problem: InferenceProblem) -> None:
        self.problem = problem
        self.cyclic = cyclic_mask(problem)
        self.evaluations = 0
        self.best: SeenPoint | None = None
        self.best_likelihood: SeenPoint | None = None

    @property
    def ndim(self) -> int:
        """Return the number of sampled parameters."""
        return self.problem.ndim

    def theta(self, y: FloatArray) -> FloatArray | None:
        """Return the physical parameters, or None outside the coordinates.

        The logit of a double reaches 0 or 1 exactly at a finite distance.
        Beyond it the density is taken as zero, as for the importance draws.
        """
        cube = search_to_cube(y, self.cyclic)
        inside = self.cyclic | ((cube > 0.0) & (cube < 1.0))

        if not (np.all(np.isfinite(y)) and np.all(inside)):
            return None

        return np.asarray(self.problem.prior_transform(cube), dtype=float)

    def _record(self, y: FloatArray, theta: FloatArray, value: float) -> float:
        """Count one evaluation, remember it when it is the best, return ``log p``."""
        self.evaluations += 1

        if np.isnan(value) or np.isposinf(value):
            raise RuntimeError(
                "The log-likelihood returned NaN or +inf at parameters "
                f"{theta.tolist()}; the fast backend cannot continue."
            )

        if not np.isfinite(value):
            return -np.inf

        log_posterior = value + float(search_log_prior(y, self.cyclic)[0])

        if self.best is None or log_posterior > self.best.log_posterior:
            self.best = SeenPoint(y.copy(), theta.copy(), value, log_posterior)

        if self.best_likelihood is None or value > self.best_likelihood.log_likelihood:
            self.best_likelihood = SeenPoint(
                y.copy(), theta.copy(), value, log_posterior
            )

        return log_posterior

    def __call__(self, y: FloatArray) -> float:
        """Return ``log p(y)``, ``-inf`` outside the support."""
        y = np.asarray(y, dtype=float)
        theta = self.theta(y)

        if theta is None:
            return -np.inf

        return self._record(y, theta, float(self.problem.log_likelihood(theta)))

    def residuals(self, y: FloatArray) -> tuple[FloatArray, float] | None:
        """Return ``(w, c)`` at ``y``, or None where the posterior density is zero.

        The problem must have whitened residuals.
        """
        y = np.asarray(y, dtype=float)
        theta = self.theta(y)

        if theta is None:
            return None

        pair = self.problem.whitened_residuals(theta)

        if pair is None:
            raise RuntimeError(
                "The problem gave whitened residuals at one point and none at "
                f"parameters {theta.tolist()}."
            )

        values = np.asarray(pair[0], dtype=float)
        constant = float(pair[1])
        value = -0.5 * float(values @ values) + constant

        if not np.isfinite(self._record(y, theta, value)):
            return None

        return values, constant

    def changes(
        self, points: Sequence[FloatArray]
    ) -> tuple[FloatArray, FloatArray] | None:
        """Return the changes of ``w`` and ``c`` from the first point to the others.

        They are the fast derivatives of the problem
        (:meth:`InferenceProblem.whitened_derivatives`), first-order in the
        displacements, one column for every displaced point. None when the
        problem has none.
        """
        vectors = [self.theta(point) for point in points]

        if any(vector is None for vector in vectors):
            return None

        pair = self.problem.whitened_derivatives(vectors[0], np.array(vectors[1:]))

        if pair is None:
            return None

        values, constants = (np.asarray(part, dtype=float) for part in pair)

        if not (np.all(np.isfinite(values)) and np.all(np.isfinite(constants))):
            return None

        return values, constants


# ---------------------------------------------------------------------------
# 1. One climb
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Climb:
    """The end of one climb and what it saw on the way.

    Attributes
    ----------
    start, y : ndarray
        Search coordinates of the starting point and of the end.
    log_posterior : float
        ``log p(y)`` at the end; ``-inf`` when the climb found no finite point.
    converged : bool
        Whether the end meets the convergence criterion of the method.
    iterations, evaluations : int
        Iterations and evaluations of the likelihood.
    precision : ndarray
        Curvature of ``-log p`` at the end, with which other ends are compared:
        the Gauss-Newton matrix, or for BFGS the diagonal of the inverse
        squared scales, which never understates a distance along a degeneracy.
    scales, inverse_hessian : ndarray
        Rough standard deviations at the end, and the inverse Hessian of the
        climb in coordinates divided by them.
    method, message : str
        The kind of climb, and why it ended.
    best, best_likelihood : SeenPoint or None
        The points of highest ``log p(y)`` and highest log-likelihood that the
        climb evaluated, its end or not.
    origin : str
        Where the start came from: ``"data"``, ``"prior"``, ``"challenge"``, or
        ``"best_point"`` for the climb from the best point that the search saw.
    scan_evaluations : int
        Evaluations of the points among which the start was chosen, not
        included in ``evaluations``.
    round : int
        Round of the search in which the climb ran, counted from 1.
    """

    start: FloatArray
    y: FloatArray
    log_posterior: float
    converged: bool
    iterations: int
    evaluations: int
    precision: FloatArray
    scales: FloatArray
    inverse_hessian: FloatArray
    method: str
    message: str
    best: SeenPoint | None = None
    best_likelihood: SeenPoint | None = None
    origin: str = ORIGIN_PRIOR
    scan_evaluations: int = 0
    round: int = 0

    @property
    def independent(self) -> bool:
        """Return whether the start owes nothing to the other climbs."""
        return self.origin in (ORIGIN_DATA, ORIGIN_PRIOR)


def climb(
    problem: InferenceProblem,
    start: FloatArray,
    *,
    max_iterations: int = 500,
    first_stage: bool = True,
) -> Climb:
    """Climb from one point to one local maximum of ``log p(y)``.

    Where the climb stops, every cyclic coordinate is turned by each of
    :data:`TURNS`, the others fixed. When the highest of these points stands above
    the end by more than :data:`GAIN_TOLERANCE`, the end was no maximum, and the
    climb goes on from that point without its first stage, at most
    :data:`TURNED_CLIMBS` times. An end that is still lower than a turned point has
    not converged.

    Parameters
    ----------
    problem : InferenceProblem
        The problem whose posterior is climbed.
    start : ndarray
        Starting point, in search coordinates.
    max_iterations : int, optional
        Largest number of iterations between two looks at the turned
        coordinates. A climb on whitened residuals takes at most
        :data:`GAUSS_NEWTON_ITERATIONS` whatever this value, after its first stage.
    first_stage : bool, optional
        Whether a climb on whitened residuals begins with its first stage. False
        for a start that is already close to a maximum.

    Returns
    -------
    Climb
        The end, its curvature, and the best points seen on the way.

    Raises
    ------
    RuntimeError
        If the log-likelihood is NaN or ``+inf`` at an evaluated point.
    """
    target = SearchTarget(problem)
    start = np.array(start, dtype=float)
    theta = target.theta(start)
    whitened = theta is not None and problem.whitened_residuals(theta) is not None

    if whitened:
        # The look that asked whether there are residuals counts as an evaluation.
        target.evaluations += 1

    def ascend(point: FloatArray, first: bool) -> Climb:
        if not whitened:
            return _bfgs_climb(target, point, max_iterations=max_iterations)

        return _gauss_newton_climb(
            target,
            point,
            max_iterations=min(int(max_iterations), GAUSS_NEWTON_ITERATIONS),
            first_stage=first,
        )

    end = ascend(start, first_stage)
    iterations = end.iterations

    for turned in range(TURNED_CLIMBS + 1):
        higher = _higher_turned(target, end)

        if higher is None:
            break

        if turned == TURNED_CLIMBS:
            end = replace(
                end, converged=False, message="a turned coordinate is still higher"
            )
            break

        end = ascend(higher, False)
        iterations += end.iterations

    return replace(
        end,
        start=start,
        iterations=iterations,
        evaluations=target.evaluations,
        best=target.best,
        best_likelihood=target.best_likelihood,
    )


def _higher_turned(target: SearchTarget, end: Climb) -> FloatArray | None:
    """Return the highest point one turn away from an end, None unless higher."""
    if not np.isfinite(end.log_posterior):
        return None

    highest = None
    height = end.log_posterior + GAIN_TOLERANCE

    for index in np.flatnonzero(target.cyclic):
        for turn in TURNS:
            point = end.y.copy()
            point[index] += turn
            value = target(point)

            if value > height:
                highest, height = point, value

    return highest


def _box_step(
    matrix: FloatArray,
    gradient: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> tuple[FloatArray, NDArray[np.int64]]:
    """Return the minimum of ``g.d + d.H.d / 2`` inside a box that holds zero.

    A primal active-set method on the matrix scaled to a unit diagonal, which must
    be positive definite up to rounding. The second array says at which side each
    coordinate stops: 1 the upper, -1 the lower, 0 none.
    """
    size = gradient.size
    scale = 1.0 / np.sqrt(np.diag(matrix))
    scaled = matrix * scale * scale[:, None]
    scaled[np.diag_indices(size)] += 1e-9
    slope = gradient * scale
    sides = lower, upper
    lower, upper = lower / scale, upper / scale
    step = np.zeros(size)
    side = np.zeros(size, dtype=int)
    side[(upper <= 0.0) & (slope < 0.0)] = 1
    side[(lower >= 0.0) & (slope > 0.0)] = -1

    for _ in range(20 * size):
        free = side == 0

        if np.any(free):
            move = np.zeros(size)
            factor = cho_factor(scaled[np.ix_(free, free)])
            move[free] = -cho_solve(factor, (slope + scaled @ step)[free])
            wall = np.where(move > 0.0, upper, lower)
            moving = move != 0.0
            room = np.full(size, np.inf)
            room[moving] = (wall - step)[moving] / move[moving]
            index = int(np.argmin(room))

            if room[index] < 1.0:
                step = step + max(room[index], 0.0) * move
                step[index] = wall[index]
                side[index] = 1 if move[index] > 0.0 else -1
                continue

            step = step + move

        # A side is left when the model falls towards the inside of the box.
        push = (slope + scaled @ step) * side
        index = int(np.argmax(push))

        if push[index] <= 1e-12 * (1.0 + float(np.max(np.abs(slope)))):
            break

        side[index] = 0

    # The sides themselves, free of the rounding of the scales.
    inside = np.clip(step * scale, *sides)

    return np.where(side > 0, sides[1], np.where(side < 0, sides[0], inside)), side


def _normal_equations(
    jacobian: FloatArray, residuals: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return ``J.T @ J`` and ``J.T @ w``, summed over blocks of rows."""
    ndim = jacobian.shape[1]
    matrix = np.zeros((ndim, ndim))
    vector = np.zeros(ndim)

    for first in range(0, jacobian.shape[0], NORMAL_BLOCK):
        block = jacobian[first : first + NORMAL_BLOCK]
        matrix += block.T @ block
        vector += block.T @ residuals[first : first + NORMAL_BLOCK]

    return 0.5 * (matrix + matrix.T), vector


@dataclass(frozen=True)
class _Stage:
    """One stage of a climb: its coordinates, its objective and its limits.

    The objective is ``0.5 w.w + e`` with ``(w, e) = look(x)``, None where the
    posterior density is zero, plus the first value of ``prior(x)``, whose other
    two are its gradient and its curvature.
    """

    look: Callable[[FloatArray], tuple[FloatArray, float] | None]
    caps: FloatArray
    lower: FloatArray
    upper: FloatArray
    first_steps: FloatArray
    largest_steps: FloatArray
    prior: Callable[[FloatArray], tuple[float, FloatArray, FloatArray]] | None = None
    settled: float = 0.0


@dataclass(frozen=True)
class _Descent:
    """Where a stage ended."""

    x: FloatArray
    objective: float
    matrix: FloatArray
    gradient: FloatArray
    iterations: int
    converged: bool


def _differences(
    stage: _Stage,
    x: FloatArray,
    residuals: FloatArray,
    offset: float,
    steps: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Return the derivatives of ``w`` and ``e`` by one-sided differences.

    A step that leaves the box or the support is taken on the other side; a
    coordinate without a point on either side gets a derivative of zero.
    """
    jacobian = np.zeros((residuals.size, x.size))
    slope = np.zeros(x.size)

    for index, step in enumerate(steps):
        for signed in (step, -step):
            point = x.copy()
            point[index] += signed

            if not stage.lower[index] <= point[index] <= stage.upper[index]:
                continue

            probe = stage.look(point)

            if probe is not None:
                jacobian[:, index] = (probe[0] - residuals) / signed
                slope[index] = (probe[1] - offset) / signed
                break

    return jacobian, slope


def _descend(
    stage: _Stage,
    start: FloatArray,
    *,
    iterations: int,
    derivatives: Callable[[FloatArray], tuple[FloatArray, FloatArray] | None]
    | None = None,
    least_iterations: int = 1,
) -> _Descent | None:
    """Take Gauss-Newton steps in a box trust region until a stage settles.

    Parameters
    ----------
    stage : _Stage
        What is minimized, and where.
    start : ndarray
        Starting point, in the coordinates of the stage.
    iterations : int
        Largest number of Jacobians.
    derivatives : callable, optional
        Derivatives of ``w`` and ``e`` at a point. None measures them by finite
        differences. Either way up to :data:`CORRECTED_STEPS` steps are taken on
        each Jacobian, corrected by Broyden's formula. The descent stops,
        unconverged, at a point without them.
    least_iterations : int, optional
        Jacobians taken before the descent may say that it has converged.

    Returns
    -------
    _Descent or None
        The end, or None when the start has zero posterior density.
    """
    x = start.copy()
    here = stage.look(x)

    if here is None:
        return None

    residuals, offset = here
    diagonal = np.diag_indices(x.size)

    def objective(point: FloatArray, look: tuple[FloatArray, float]) -> float:
        value = 0.5 * float(look[0] @ look[0]) + look[1]

        return value if stage.prior is None else value + stage.prior(point)[0]

    def promised(point: FloatArray) -> float:
        # What the quadratic model promises in the whole box. The trials may have
        # shrunk the box: what a tiny step promises says nothing of the point.
        whole, _ = _box_step(
            matrix,
            gradient,
            np.maximum(-stage.caps, stage.lower - point),
            np.minimum(stage.caps, stage.upper - point),
        )

        return -float(gradient @ whole + 0.5 * whole @ matrix @ whole)

    value = objective(x, here)
    steps = stage.first_steps
    matrix, gradient = np.eye(x.size), np.zeros(x.size)
    radius = 1.0
    measured = 0
    age = -1  # Steps taken on the present Jacobian; -1 when it must be measured.
    converged = False

    while age >= 0 or measured < iterations:
        if age < 0:
            pair = (
                _differences(stage, x, residuals, offset, steps)
                if derivatives is None
                else derivatives(x)
            )

            if pair is None:
                break

            jacobian, slope = pair
            age = 0
            measured += 1

        matrix, gradient = _normal_equations(jacobian, residuals)
        gradient = gradient + slope
        matrix[diagonal] += 1e-10 * (1.0 + np.diag(matrix))

        if stage.prior is not None:
            _, pull, curvature = stage.prior(x)
            # A coordinate pushed against an edge of its prior: ``J.T J`` does not
            # hold the curvature of the logit, taken here as the secant to the
            # point where the push and the prior balance.
            push = np.maximum(-gradient * pull, 1e-12)
            strong = np.maximum(push, 1.001)
            matrix[diagonal] += curvature + np.where(
                push > 1.001, (strong - 1.0) / np.log(strong), push
            )
            gradient = gradient + pull

        if age == 0:
            steps = np.clip(
                DIFFERENCE_FRACTION / np.sqrt(np.diag(matrix)),
                1e-3 * stage.largest_steps,
                stage.largest_steps,
            )

        moved = False

        for _ in range(STEP_TRIALS):
            step, side = _box_step(
                matrix,
                gradient,
                np.maximum(-radius * stage.caps, stage.lower - x),
                np.minimum(radius * stage.caps, stage.upper - x),
            )
            expected = -float(gradient @ step + 0.5 * step @ matrix @ step)

            if expected < 1e-9 or (age > 0 and expected < 0.1 * GAIN_TOLERANCE):
                break

            trial = stage.look(x + step)
            after = np.inf if trial is None else objective(x + step, trial)

            if after < value - (0.1 * expected if age > 0 else 0.0):
                moved = True
                break

            if age > 0:
                break

            radius = 0.25 * min(radius, float(np.max(np.abs(step) / stage.caps)))

        if not moved:
            if age > 0 and expected >= 0.1 * GAIN_TOLERANCE:
                age = -1
                continue

            settled = promised(x) < UNMET_PROMISE

            if settled and measured < least_iterations:
                age = -1
                continue

            converged = settled
            break

        gain = value - after
        ratio = gain / expected
        repeated = age > 0
        age = age + 1 if ratio > 0.5 and age < CORRECTED_STEPS else -1

        if age > 0:
            direction = step / stage.caps**2
            direction = direction / float(step @ direction)
            miss = trial[0] - residuals - np.einsum("ij,j->i", jacobian, step)
            jacobian = jacobian + np.outer(miss, direction)
            slope = slope + (trial[1] - offset - slope @ step) * direction

        settled = (
            gain < GAIN_TOLERANCE
            and expected < 10.0 * GAIN_TOLERANCE
            and (radius >= 1.0 or promised(x) < UNMET_PROMISE)
        )
        x = x + step
        residuals, offset = trial
        value = after

        if ratio < 0.25:
            length = float(np.max(np.abs(step) / stage.caps))
            radius = max(0.5 * min(radius, length), SMALLEST_RADIUS)
        elif ratio > 0.75 and np.any(side) and not repeated:
            radius = min(2.0 * radius, LARGEST_RADIUS)

        if settled or gain < stage.settled * value:
            if measured >= least_iterations:
                converged = True
                break

            age = -1

    return _Descent(x, value, matrix, gradient, measured, converged)


def _problem_derivatives(
    target: SearchTarget,
    to_search: Callable[[FloatArray], FloatArray],
    upper: FloatArray,
    weight: FloatArray | None,
    sign: float,
) -> Callable[[FloatArray], tuple[FloatArray, FloatArray] | None]:
    """Return the derivatives of a stage from the fast ones of the problem.

    ``to_search`` maps the coordinates of the stage to the search coordinates,
    ``weight`` multiplies the residuals, and ``sign`` the change of ``c``.
    """

    def derivatives(x: FloatArray) -> tuple[FloatArray, FloatArray] | None:
        signed = np.where(
            x + DERIVATIVE_STEP <= upper, DERIVATIVE_STEP, -DERIVATIVE_STEP
        )
        points = [x, *(x + np.diag(signed))]
        pair = target.changes([to_search(point) for point in points])

        if pair is None:
            return None

        jacobian = pair[0] / signed

        if weight is not None:
            jacobian = jacobian * weight[:, None]

        return jacobian, sign * pair[1] / signed

    return derivatives


def _first_stage(
    target: SearchTarget, start: FloatArray, fast: bool
) -> _Descent | None:
    """Descend in the unit cube on softened weights, from search coordinates.

    The end is in search coordinates. A coordinate at a face of the cube enters
    the second stage where the pull of the logit balances the push of the data.
    """
    cyclic = target.cyclic
    ratio = target.problem.signal_to_noise()
    weight = (
        None
        if ratio is None
        else 1.0
        / np.sqrt(1.0 + (FIRST_STAGE_SOFTENING * np.asarray(ratio, dtype=float)) ** 2)
    )

    def to_search(cube: FloatArray) -> FloatArray:
        inside = np.clip(cube, CUBE_EDGE, 1.0 - CUBE_EDGE)

        return np.where(cyclic, cube, logit(np.where(cyclic, 0.5, inside)))

    def look(cube: FloatArray) -> tuple[FloatArray, float] | None:
        pair = target.residuals(to_search(cube))

        if pair is None:
            return None

        return (pair[0] if weight is None else weight * pair[0]), 0.0

    stage = _Stage(
        look=look,
        caps=np.where(cyclic, CYCLIC_STEP_CAP, CUBE_STEP_CAP),
        lower=np.where(cyclic, -np.inf, 0.0),
        upper=np.where(cyclic, np.inf, 1.0),
        first_steps=np.where(cyclic, CYCLIC_DIFFERENCE_STEP, CUBE_DIFFERENCE_STEP),
        largest_steps=np.full(start.size, LARGEST_CUBE_DIFFERENCE_STEP),
        settled=FIRST_STAGE_SETTLED,
    )
    end = _descend(
        stage,
        np.where(cyclic, start, np.clip(expit(start), 1e-6, 1.0 - 1e-6)),
        iterations=FIRST_STAGE_ITERATIONS,
        derivatives=(
            _problem_derivatives(target, to_search, stage.upper, weight, 0.0)
            if fast
            else None
        ),
    )

    if end is None:
        return None

    edge = np.clip(1.0 / np.maximum(np.abs(end.gradient), 1.0), 1e-5, 2e-2)
    inside = np.where(cyclic, 0.5, np.clip(end.x, edge, 1.0 - edge))

    return replace(end, x=np.where(cyclic, end.x, logit(inside)))


def _gauss_newton_climb(
    target: SearchTarget,
    start: FloatArray,
    *,
    max_iterations: int,
    first_stage: bool,
) -> Climb:
    """Climb on the whitened residuals, in the two stages of the module.

    With the fast derivatives of the problem the last Jacobians, at least
    :data:`EXACT_ITERATIONS`, are measured on the exact residuals; beyond those the
    fast and the exact ones of the second stage share ``max_iterations``. The height
    of a point is always the exact ``log p``.
    """
    cyclic = target.cyclic
    ndim = start.size
    infinite = np.full(ndim, np.inf)

    def look(y: FloatArray) -> tuple[FloatArray, float] | None:
        pair = target.residuals(y)

        return None if pair is None else (pair[0], -pair[1])

    def prior(y: FloatArray) -> tuple[float, FloatArray, FloatArray]:
        pull = np.where(cyclic, 0.0, np.tanh(0.5 * y))

        return (
            -float(search_log_prior(y, cyclic)[0]),
            pull,
            np.where(cyclic, 0.0, 0.5 * (1.0 - pull**2)),
        )

    stage = _Stage(
        look=look,
        caps=np.where(cyclic, CYCLIC_STEP_CAP, STEP_CAP),
        lower=-infinite,
        upper=infinite,
        first_steps=np.where(cyclic, CYCLIC_DIFFERENCE_STEP, DIFFERENCE_STEP),
        largest_steps=np.where(
            cyclic, LARGEST_CYCLIC_DIFFERENCE_STEP, LARGEST_DIFFERENCE_STEP
        ),
        prior=prior,
    )
    derivatives = _problem_derivatives(target, lambda y: y, infinite, None, -1.0)
    fast = derivatives(start) is not None
    y = start
    iterations = 0

    if first_stage:
        first = _first_stage(target, start, fast)

        if first is not None:
            y = first.x
            iterations += first.iterations

    least = 1
    left = max_iterations

    if fast:
        least = EXACT_ITERATIONS
        end = _descend(stage, y, iterations=max_iterations, derivatives=derivatives)

        if end is not None:
            y = end.x
            iterations += end.iterations
            left = max(least, max_iterations - end.iterations)

    # Without fast derivatives the whole stage, with them its last iterations.
    end = _descend(stage, y, iterations=left, least_iterations=least)

    if end is None:
        return Climb(
            start=start,
            y=np.where(cyclic, np.mod(y, 1.0), y),
            log_posterior=-np.inf,
            converged=False,
            iterations=iterations,
            evaluations=target.evaluations,
            precision=np.eye(ndim),
            scales=np.ones(ndim),
            inverse_hessian=np.eye(ndim),
            method=METHOD_GAUSS_NEWTON,
            message="the starting point has zero posterior density",
            best=target.best,
            best_likelihood=target.best_likelihood,
        )

    unit = 1.0 / np.sqrt(np.diag(end.matrix))
    scaled = end.matrix * unit * unit[:, None] + 1e-12 * np.eye(ndim)
    covariance = np.linalg.inv(scaled) * unit * unit[:, None]
    scales = np.sqrt(np.clip(np.diag(covariance), 1e-300, None))

    return Climb(
        start=start,
        y=np.where(cyclic, np.mod(end.x, 1.0), end.x),
        log_posterior=-end.objective,
        converged=end.converged,
        iterations=iterations + end.iterations,
        evaluations=target.evaluations,
        precision=end.matrix,
        scales=scales,
        inverse_hessian=covariance / np.outer(scales, scales),
        method=METHOD_GAUSS_NEWTON,
        message=(
            "the last step gained less than the tolerance"
            if end.converged
            else "the climb stopped before it settled"
        ),
        best=target.best,
        best_likelihood=target.best_likelihood,
    )


def curvature_scales(target: SearchTarget, centre: FloatArray) -> FloatArray:
    """Return a diagonal estimate of the posterior standard deviations.

    Each coordinate's step is adjusted until the second difference of
    ``log p`` is of order one, so that the step is of the order of one local
    standard deviation. A coordinate that stays flat or convex up to the
    largest step gets that step.
    """
    ndim = centre.size
    centre_value = target(centre)
    largest = np.where(target.cyclic, CYCLIC_PROBE_LARGEST_STEP, PROBE_LARGEST_STEP)
    steps = np.where(target.cyclic, CYCLIC_PROBE_FIRST_STEP, PROBE_FIRST_STEP)
    scales = np.full(ndim, np.nan)
    identity = np.eye(ndim)

    for _ in range(PROBE_ROUNDS):
        for index in np.flatnonzero(~np.isfinite(scales)):
            offset = steps[index] * identity[index]
            curvature = -(
                target(centre + offset) - 2.0 * centre_value + target(centre - offset)
            )

            if not np.isfinite(curvature):
                # A step that leaves the support is too long.
                if steps[index] <= PROBE_SMALLEST_STEP:
                    scales[index] = PROBE_SMALLEST_STEP
                else:
                    steps[index] = max(PROBE_SMALLEST_STEP, 0.1 * steps[index])
                continue

            if curvature <= 0.0:
                # Flat or convex: look further out.
                if steps[index] >= largest[index]:
                    scales[index] = largest[index]
                else:
                    steps[index] = min(largest[index], 10.0 * steps[index])
                continue

            estimate = steps[index] / np.sqrt(curvature)

            if 0.25 <= curvature <= 4.0:
                scales[index] = estimate
            else:
                steps[index] = np.clip(estimate, PROBE_SMALLEST_STEP, largest[index])

                if steps[index] in (PROBE_SMALLEST_STEP, largest[index]):
                    scales[index] = steps[index]

    return np.where(np.isfinite(scales), scales, steps)


def _bfgs(
    target: SearchTarget,
    start: FloatArray,
    scales: FloatArray,
    max_iterations: int,
) -> tuple[FloatArray, float, bool, int, str, FloatArray]:
    """Maximize ``log p`` by BFGS in the coordinates ``start + scales * x``."""
    ndim = start.size
    identity = np.eye(ndim)
    cache: dict[bytes, float] = {}

    def value_at(x: FloatArray) -> float:
        key = np.asarray(x, dtype=float).tobytes()

        if key not in cache:
            cache[key] = target(start + scales * x)

        return cache[key]

    def negative(x: FloatArray) -> float:
        value = value_at(x)

        return -value if np.isfinite(value) else np.inf

    def gradient(x: FloatArray) -> FloatArray:
        centre = value_at(x)
        result = np.zeros(ndim)

        for index in range(ndim):
            offset = GRADIENT_STEP * identity[index]
            upper = target(start + scales * (x + offset))
            lower = target(start + scales * (x - offset))

            if np.isfinite(upper) and np.isfinite(lower):
                result[index] = (upper - lower) / (2.0 * GRADIENT_STEP)
            elif np.isfinite(upper) and np.isfinite(centre):
                result[index] = (upper - centre) / GRADIENT_STEP
            elif np.isfinite(lower) and np.isfinite(centre):
                result[index] = (centre - lower) / GRADIENT_STEP

        return -result

    outcome = minimize(
        negative,
        np.zeros(ndim),
        jac=gradient,
        method="BFGS",
        options={"gtol": GRADIENT_TOLERANCE, "maxiter": int(max_iterations)},
    )
    converged = bool(outcome.success) or bool(
        np.max(np.abs(gradient(outcome.x))) <= CONVERGED_GRADIENT
    )

    return (
        start + scales * outcome.x,
        -float(outcome.fun),
        converged,
        int(outcome.nit),
        str(outcome.message),
        np.asarray(getattr(outcome, "hess_inv", np.eye(ndim)), dtype=float),
    )


def _bfgs_climb(
    target: SearchTarget, start: FloatArray, *, max_iterations: int
) -> Climb:
    """Climb by BFGS with central differences, scaled by a probe of the curvature.

    The curvature is probed again at the end; when a scale changed by more than
    :data:`RESCALE_FACTOR`, the climb goes on once in the new scales.
    """
    scales = curvature_scales(target, start)
    y, value, converged, iterations, message, inverse = _bfgs(
        target, start, scales, max_iterations
    )
    final = curvature_scales(target, y)
    ratio = final / scales

    if np.any((ratio > RESCALE_FACTOR) | (ratio < 1.0 / RESCALE_FACTOR)):
        scales = final
        y, value, converged, more, message, inverse = _bfgs(
            target, y, scales, max_iterations
        )
        iterations += more
        final = curvature_scales(target, y)

    return Climb(
        start=start,
        y=np.where(target.cyclic, np.mod(y, 1.0), y),
        log_posterior=value,
        converged=converged,
        iterations=iterations,
        evaluations=target.evaluations,
        precision=np.diag(1.0 / final**2),
        scales=scales,
        inverse_hessian=inverse,
        method=METHOD_BFGS,
        message=message,
        best=target.best,
        best_likelihood=target.best_likelihood,
    )


# ---------------------------------------------------------------------------
# 2. The rule on the climbs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    """The answer of the rule on the climbs: whether it is met, and why."""

    sure: bool
    reason: str


def missed_share(climbs: int) -> float:
    """Return the share of climbs that the best mode, if missed, may still have.

    A mode that a climb reaches with probability ``p`` is missed by ``n``
    independent climbs with probability ``(1 - p)**n``. The value returned is the
    ``p`` for which this is 0.05: 0.12 for 24 climbs, 0.05 for 64. It holds for one
    mode fixed beforehand, the best one, and not for all the missed modes together.
    """
    return 1.0 if climbs < 1 else float(1.0 - 0.05 ** (1.0 / climbs))


@dataclass(frozen=True)
class StartsRule:
    """Say whether enough independent climbs agree on the best mode.

    The search is sure when at least ``minimum_climbs`` climbs converged, at least
    ``minimum_hits`` of them led to the kept mode, the kept mode was challenged
    without gain, and no point was seen above it by more than
    :data:`BETTER_POINT_MARGIN`. A climb that did not converge counts for nothing.

    The number of climbs bounds what the search may miss
    (:func:`missed_share`): a better mode that one climb in five reaches is missed
    by 24 climbs with probability 0.005, one that one climb in ten reaches with
    probability 0.08, one that one climb in twenty reaches with probability 0.29.
    The hits do another job: they ask that the kept mode be no lucky find.

    Attributes
    ----------
    minimum_climbs : int
        Climbs that must have converged.
    minimum_hits : int
        Converged climbs that must end on the kept mode.
    """

    minimum_climbs: int = 24
    minimum_hits: int = 4

    def verdict(
        self, *, converged: int, hits: int, challenged: bool, excess: float
    ) -> Verdict:
        """Judge a search.

        Parameters
        ----------
        converged : int
            Independent climbs that converged.
        hits : int
            Those that ended on the kept mode, or on a mode whose challenge leads to
            the kept one.
        challenged : bool
            Whether the kept mode was challenged without gain.
        excess : float
            Excess in ``log p`` of the best point seen over the kept mode.
        """
        if excess > BETTER_POINT_MARGIN:
            return Verdict(
                False, f"a point was seen {excess:.1f} above the kept mode in log p"
            )

        if converged < self.minimum_climbs:
            return Verdict(
                False,
                f"{converged} climb(s) converged, fewer than {self.minimum_climbs}",
            )

        if hits < self.minimum_hits:
            return Verdict(
                False,
                f"{hits} converged climb(s) of {converged} led to the kept mode, "
                f"fewer than {self.minimum_hits}",
            )

        if not challenged:
            return Verdict(False, "the kept mode was not challenged to the end")

        return Verdict(
            True, f"{hits} of {converged} converged climbs led to the kept mode"
        )


# ---------------------------------------------------------------------------
# 3. The search
# ---------------------------------------------------------------------------


@dataclass
class FoundMode:
    """One distinct maximum of the search.

    ``climbs`` holds the indices of the ends that lie on it, the best first,
    ``hits`` counts the independent climbs that converged among them, and
    ``credited`` those of the lower modes whose challenge led here.
    """

    end: Climb
    climbs: list[int]
    hits: int = 0
    credited: int = 0

    @property
    def log_posterior(self) -> float:
        """Return ``log p(y)`` of the mode."""
        return self.end.log_posterior

    @property
    def log_mass(self) -> float:
        """Return the Laplace mass with the curvature of the climb, a rough one."""
        sign, log_determinant = np.linalg.slogdet(self.end.precision / (2.0 * np.pi))

        return float(self.log_posterior - 0.5 * log_determinant)


@dataclass(frozen=True)
class Challenge:
    """One challenge of a mode: the end challenged and the higher one it led to.

    Both are indices of ends; ``gained`` is None when no climb ended higher.
    ``climbs`` counts the climbs of the challenge: 0 when the problem proposed no
    alternative to the mode, so that nothing was tried against it.
    """

    origin: int
    gained: int | None
    climbs: int = 0


@dataclass
class SearchResult:
    """What a search found and how sure it is.

    Attributes
    ----------
    modes : list of FoundMode
        The distinct modes, the highest ``log p(y)`` first. The first is the kept
        mode. A climb that did not converge ended on no mode, unless none did.
    ends : list of Climb
        The end of every climb, independent or not, in the order in which they
        started.
    challenges : list of Challenge
        The challenges, in their order.
    rounds : int
        Rounds of climbs made.
    best, best_likelihood : SeenPoint
        The points of highest ``log p(y)`` and highest log-likelihood among all
        the evaluations of the search.
    verdict : Verdict
        The answer of the rule on the climbs.
    ceiling : int
        Largest number of independent climbs that the search was allowed.
    proposal_evaluations : int
        Renders of the model that the problem spent on proposing starts, where it
        says them.
    """

    modes: list[FoundMode]
    ends: list[Climb]
    challenges: list[Challenge]
    rounds: int
    best: SeenPoint
    best_likelihood: SeenPoint
    verdict: Verdict
    ceiling: int
    proposal_evaluations: int = 0

    @property
    def climbs(self) -> list[Climb]:
        """Return the independent climbs: from the data and from the prior."""
        return [end for end in self.ends if end.independent]

    @property
    def converged(self) -> int:
        """Return the number of independent climbs that converged."""
        return sum(end.converged for end in self.climbs)

    def converged_from(self, origin: str) -> int:
        """Return the number of climbs of one origin that converged."""
        return sum(end.converged and end.origin == origin for end in self.ends)

    @property
    def hits(self) -> int:
        """Return the climbs that reached the kept mode, credited ones included."""
        return self.modes[0].hits + self.modes[0].credited if self.modes else 0

    @property
    def unchallenged(self) -> int:
        """Return the number of distinct maxima that were never challenged."""
        return len(_unchallenged(self.modes, self.challenges))

    @property
    def scan_evaluations(self) -> int:
        """Return the evaluations and renders spent on choosing the starts."""
        return self.proposal_evaluations + sum(
            end.scan_evaluations for end in self.ends
        )

    @property
    def climb_evaluations(self) -> int:
        """Return the evaluations of all the climbs."""
        return sum(end.evaluations for end in self.ends)


def merge_ends(ends: Sequence[Climb], cyclic: NDArray[np.bool_]) -> list[FoundMode]:
    """Merge the ends of climbs into distinct modes, the highest first.

    An end belongs to the first mode, in decreasing ``log p``, that lies within
    :data:`SAME_MODE_DISTANCE` of it in the curvature of the mode. Only the ends of
    converged climbs are maxima; when no climb converged, all the ends with a
    finite posterior density are taken.
    """
    finite = [index for index, end in enumerate(ends) if np.isfinite(end.log_posterior)]
    maxima = [index for index in finite if ends[index].converged] or finite
    modes: list[FoundMode] = []

    for index in sorted(maxima, key=lambda index: (-ends[index].log_posterior, index)):
        end = ends[index]
        hit = int(end.converged and end.independent)

        for mode in modes:
            difference = search_difference(end.y, mode.end.y, cyclic)
            distance = float(difference @ mode.end.precision @ difference)

            if distance < SAME_MODE_DISTANCE**2:
                mode.climbs.append(index)
                mode.hits += hit
                break
        else:
            modes.append(FoundMode(end=end, climbs=[index], hits=hit))

    return modes


def _unchallenged(
    modes: Sequence[FoundMode], challenges: Sequence[Challenge]
) -> list[FoundMode]:
    """Return the maxima that no challenge started from, the highest first."""
    shown = {challenge.origin for challenge in challenges}

    return [
        mode for mode in modes if mode.end.converged and shown.isdisjoint(mode.climbs)
    ]


def _credit(modes: list[FoundMode], challenges: Sequence[Challenge]) -> None:
    """Credit the climbs of a mode to the one where its challenge leads.

    A challenge is a fixed function of the mode it starts from: every climb that
    ended there would have been led to the same better mode.
    """
    mode_of = {index: rank for rank, mode in enumerate(modes) for index in mode.climbs}
    onward: dict[int, int] = {}

    for challenge in challenges:
        origin, gained = mode_of.get(challenge.origin), mode_of.get(challenge.gained)

        # A mode of lower rank is a higher one, so that no chain can be closed.
        if origin is not None and gained is not None and gained < origin:
            onward[origin] = gained

    for rank, mode in enumerate(modes):
        last = rank

        while last in onward:
            last = onward[last]

        if last != rank:
            modes[last].credited += mode.hits


_WORKER_PROBLEM: InferenceProblem | None = None


def initialize_worker(problem: InferenceProblem) -> None:
    """Install one inference problem in a worker process of a pool."""
    global _WORKER_PROBLEM

    _WORKER_PROBLEM = problem


def worker_problem() -> InferenceProblem:
    """Return the problem installed in this worker process.

    Raises
    ------
    RuntimeError
        If :func:`initialize_worker` was not called in this process.
    """
    if _WORKER_PROBLEM is None:
        raise RuntimeError("The fast worker inference problem was not initialized.")

    return _WORKER_PROBLEM


def _proposed(
    problem: InferenceProblem, points: Sequence[FloatArray] | None
) -> list[FloatArray]:
    """Return the search coordinates of points that a problem proposed.

    Raises
    ------
    ValueError
        If a point does not lie in the unit cube of the problem.
    """
    cyclic = cyclic_mask(problem)
    proposed = []

    for point in [] if points is None else points:
        cube = np.asarray(point, dtype=float)

        if cube.shape != (problem.ndim,) or not np.all((cube >= 0.0) & (cube <= 1.0)):
            raise ValueError(
                "A point proposed by the problem must lie in its unit cube, of "
                f"{problem.ndim} coordinates."
            )

        proposed.append(cube_to_search(cube, cyclic))

    return proposed


@dataclass(frozen=True)
class _Starts:
    """Starts that a problem proposed, and the renders that they cost it."""

    points: list[FloatArray]
    evaluations: int


def _ask(
    problem: InferenceProblem,
    question: Callable[[], Sequence[FloatArray] | None],
) -> _Starts:
    """Ask a problem for points, counting its renders where it says them.

    A problem may read its data once, at the first request. No point is asked for
    before the count begins, so that the count does not depend on the process.
    """
    problem.starting_points(np.random.default_rng(0), 0)
    before = int(getattr(problem, "proposal_renders", 0))
    points = _proposed(problem, question())

    return _Starts(points, int(getattr(problem, "proposal_renders", 0)) - before)


def _data_starts(problem: InferenceProblem, key: Sequence[int], count: int) -> _Starts:
    """Return at most ``count`` starts that the problem reads from its data."""
    rng = np.random.default_rng(key)
    found = _ask(problem, lambda: problem.starting_points(rng, count))

    return replace(found, points=found.points[:count])


def _challenge_starts(
    problem: InferenceProblem, y: FloatArray, key: Sequence[int]
) -> _Starts:
    """Return the starts from which a climb may leave the maximum at ``y``."""
    rng = np.random.default_rng(key)
    cube = np.clip(search_to_cube(y, cyclic_mask(problem)), 1e-12, 1.0 - 1e-12)

    return _ask(problem, lambda: problem.alternatives(cube, rng))


def _prior_climb(
    problem: InferenceProblem,
    key: Sequence[int],
    points: int,
    choose: bool,
    max_iterations: int,
) -> Climb:
    """Climb from one of the points that this climb draws from the prior.

    The best of them, or, with ``choose`` False, the first with a finite posterior
    density, whatever its value.
    """
    target = SearchTarget(problem)
    cubes = np.random.default_rng(key).uniform(size=(points, problem.ndim))
    candidates = cube_to_search(cubes, target.cyclic)
    values = []

    for point in candidates:
        values.append(target(point))

        if not choose and np.isfinite(values[-1]):
            break

    start = candidates[int(np.argmax(values))]

    if not np.any(np.isfinite(values)):
        size = problem.ndim

        return Climb(
            start=start,
            y=start,
            log_posterior=-np.inf,
            converged=False,
            iterations=0,
            evaluations=0,
            precision=np.eye(size),
            scales=np.ones(size),
            inverse_hessian=np.eye(size),
            method=METHOD_BFGS,
            message="every point drawn from the prior has zero posterior density",
            scan_evaluations=target.evaluations,
        )

    end = climb(problem, start, max_iterations=max_iterations)

    return replace(
        end,
        scan_evaluations=target.evaluations,
        best=_better(target.best, end.best, "log_posterior"),
        best_likelihood=_better(
            target.best_likelihood, end.best_likelihood, "log_likelihood"
        ),
    )


def _continued(problem: InferenceProblem, end: Climb, max_iterations: int) -> Climb:
    """Take up again a climb that stopped before it converged."""
    more = climb(problem, end.y, max_iterations=max_iterations, first_stage=False)
    top = more if more.log_posterior >= end.log_posterior else end

    return replace(
        top,
        start=end.start,
        origin=end.origin,
        round=end.round,
        iterations=end.iterations + more.iterations,
        evaluations=end.evaluations + more.evaluations,
        scan_evaluations=end.scan_evaluations,
        best=_better(end.best, more.best, "log_posterior"),
        best_likelihood=_better(
            end.best_likelihood, more.best_likelihood, "log_likelihood"
        ),
    )


def _task(problem: InferenceProblem, item: tuple[Any, ...]) -> Any:
    """Run one task of the search: its name, then its arguments."""
    name, *arguments = item

    if name == "climb":
        start, origin, max_iterations = arguments
        # The best point that the search saw is already close to a maximum.
        first = {"first_stage": False} if origin == ORIGIN_BEST_POINT else {}
        end = climb(problem, start, max_iterations=max_iterations, **first)

        return replace(end, origin=origin)

    return {
        "data": _data_starts,
        "challenge": _challenge_starts,
        "prior": _prior_climb,
        "continue": _continued,
    }[name](problem, *arguments)


def _worker_task(item: tuple[Any, ...]) -> Any:
    return _task(worker_problem(), item)


@dataclass
class _Search:
    """The state of a search between its tasks."""

    problem: InferenceProblem
    seed: int
    max_iterations: int
    pool: Any
    ends: list[Climb] = field(default_factory=list)
    challenges: list[Challenge] = field(default_factory=list)
    continued: dict[int, int] = field(default_factory=dict)
    proposal_evaluations: int = 0
    rounds: int = 0
    best: SeenPoint | None = None
    best_likelihood: SeenPoint | None = None
    followed: SeenPoint | None = None

    def __post_init__(self) -> None:
        self.cyclic = cyclic_mask(self.problem)

    @property
    def converged(self) -> int:
        """Return the number of independent climbs that converged."""
        return sum(end.converged for end in self.ends if end.independent)

    def run(self, items: Sequence[tuple[Any, ...]]) -> list[Any]:
        """Run tasks on the pool, or in this process without one, in order."""
        if self.pool is None:
            return [_task(self.problem, item) for item in items]

        return self.pool.map(_worker_task, items, chunksize=1)

    def see(self, end: Climb) -> None:
        """Remember the best points that a climb saw."""
        self.best = _better(self.best, end.best, "log_posterior")
        self.best_likelihood = _better(
            self.best_likelihood, end.best_likelihood, "log_likelihood"
        )

    def add(self, ends: Sequence[Climb]) -> None:
        """Add the ends of new climbs, with the present round."""
        for end in ends:
            self.see(end)
            self.ends.append(replace(end, round=self.rounds))

    def modes(self) -> list[FoundMode]:
        """Return the distinct modes, with the credit of the challenges."""
        modes = merge_ends(self.ends, self.cyclic)
        _credit(modes, self.challenges)

        return modes

    def finish_climbs(self) -> None:
        """Take up again the best climb while it stands unconverged above the rest.

        A climb that stopped above every maximum is on its way to a better one. The
        others wait: they matter only if they stand above that one too.
        """
        while True:
            top = max(
                (end.log_posterior for end in self.ends if end.converged),
                default=-np.inf,
            )
            stopped = [
                index
                for index, end in enumerate(self.ends)
                if not end.converged and np.isfinite(end.log_posterior)
            ]
            index = max(
                stopped, key=lambda index: self.ends[index].log_posterior, default=None
            )

            if (
                index is None
                or self.ends[index].log_posterior <= top + SAME_MAXIMUM
                or self.continued.get(index, 0) >= CONTINUATIONS
            ):
                return

            self.continued[index] = self.continued.get(index, 0) + 1
            task = ("continue", self.ends[index], self.max_iterations)
            self.ends[index] = self.run([task])[0]
            self.see(self.ends[index])

    def follow_best(self) -> None:
        """Climb once from the best point seen when it stands above the kept mode.

        It may be a start, a point of a first stage or one that a climb passed on
        its way to a lower maximum: a better solution begins there.
        """
        modes = self.modes()
        top = modes[0].log_posterior if modes else -np.inf

        if (
            self.best is None
            or self.best is self.followed
            or self.best.log_posterior <= top + SAME_MAXIMUM
        ):
            return

        task = ("climb", self.best.y, ORIGIN_BEST_POINT, self.max_iterations)
        self.add(self.run([task]))
        self.finish_climbs()
        # Another climb needs a better point still, seen by some other climb.
        self.followed = self.best

    def challenged(self, mode: FoundMode) -> bool:
        """Return whether a mode was challenged without gain."""
        return any(
            challenge.gained is None and challenge.origin in mode.climbs
            for challenge in self.challenges
        )

    def challenge(self, every: bool) -> None:
        """Challenge the kept mode and, with ``every``, the other maxima, once each.

        The kept mode comes first, then the others from the highest, up to
        :data:`CHALLENGED_MAXIMA` maxima in one search. A higher end becomes the
        kept mode and comes first in turn.
        """
        replaced = 0

        while replaced < CHALLENGES_IN_A_ROW:
            modes = self.modes()

            if not modes or not modes[0].end.converged:
                return

            mode = modes[0]

            if self.challenged(mode):
                others = _unchallenged(modes, self.challenges)

                if not every or not others or len(self.challenges) >= CHALLENGED_MAXIMA:
                    return

                mode = others[0]

            self._challenge(mode)
            self.follow_best()
            replaced += self.modes()[0].log_posterior > (
                modes[0].log_posterior + SAME_MAXIMUM
            )

    def _challenge(self, mode: FoundMode) -> None:
        """Climb from every alternative to one mode and record what was gained."""
        # The generator is always the same one, so that the challenge depends on the
        # mode and not on the round.
        task = ("challenge", mode.end.y, (self.seed, 0, 1))
        starts = self.run([task])[0]
        self.proposal_evaluations += starts.evaluations
        first = len(self.ends)
        self.add(
            self.run(
                [
                    ("climb", start, ORIGIN_CHALLENGE, self.max_iterations)
                    for start in starts.points
                ]
            )
        )
        self.finish_climbs()
        gains = [
            index
            for index in range(first, len(self.ends))
            if self.ends[index].converged
            and self.ends[index].log_posterior > mode.log_posterior + SAME_MAXIMUM
        ]
        gained = max(
            gains, key=lambda index: self.ends[index].log_posterior, default=None
        )
        self.challenges.append(Challenge(mode.climbs[0], gained, len(starts.points)))


def search_modes(
    problem: InferenceProblem,
    *,
    seed: int,
    starts: int,
    scan: int,
    max_iterations: int = 500,
    pool: Any = None,
    rule: StartsRule | None = None,
) -> SearchResult:
    """Find the modes of a posterior with rounds of independent climbs.

    Half of the climbs of a round start from points that the problem reads from
    its data (:meth:`InferenceProblem.starting_points`), a new batch every round;
    the others, or all of them when the problem reads nothing, start from the prior.
    Of these, half start from one point each, whatever its height, and half from the
    best of their own points, which share the ``scan`` of the round: the best point
    of a few tens lies in a wide basin, and a narrow mode that the data do not
    suggest is entered only by chance. Climb ``k`` of round ``r``, both counted from
    1, draws from its own generator, ``default_rng((seed, r, k))``: the rule counts
    climbs that are independent.

    After every round

    - a climb that ended above the kept mode without converging is taken up again;
    - when the best point seen, by whatever climb, still stands above the kept mode,
      one climb starts from it;
    - once enough climbs converged for the rule, every distinct maximum is challenged
      once, the kept mode first and then the others from the highest
      (:data:`CHALLENGED_MAXIMA`): one climb from each point that the problem
      proposes for it (:meth:`InferenceProblem.alternatives`). A higher end becomes
      the kept mode and is challenged in turn. The climbs that ended on a maximum are
      credited to the one where its challenge leads. After the last round the kept
      mode is challenged even if too few climbs converged;
    - the rule is asked, and the search stops when it is met or when ``starts``
      climbs have run.

    The climbs from the best point seen and those of the challenges are not
    independent and do not count among the climbs of the rule.

    Parameters
    ----------
    problem : InferenceProblem
        The problem whose posterior is searched.
    seed : int
        Seed of every generator of the search.
    starts : int
        Largest number of independent climbs.
    scan : int
        Points of the prior examined in every round, shared by the climbs that
        start from the best of theirs.
    max_iterations : int, optional
        Largest number of iterations of one climb.
    pool : optional
        Process pool whose workers ran :func:`initialize_worker` with the same
        problem. None runs everything in the calling process. The result does
        not depend on the pool.
    rule : StartsRule, optional
        The rule on the climbs; the default one when None.

    Returns
    -------
    SearchResult
        The distinct modes, every climb, the best points seen and the verdict.

    Raises
    ------
    RuntimeError
        If no point of the first round has a finite posterior density, or if a
        log-likelihood is NaN or ``+inf``.
    ValueError
        If the problem proposes a point outside its unit cube.
    """
    rule = StartsRule() if rule is None else rule
    search = _Search(problem, int(seed), int(max_iterations), pool)
    counts = [
        min(ROUND_CLIMBS, starts - done) for done in range(0, starts, ROUND_CLIMBS)
    ]
    # The rounds that no rule can spare are proposed together.
    least = min(len(counts), max(1, -(-rule.minimum_climbs // ROUND_CLIMBS)))
    batches: list[_Starts] = []
    modes: list[FoundMode] = []
    verdict = Verdict(False, "no climb has run")

    while search.rounds < len(counts) and not verdict.sure:
        if search.rounds == len(batches):
            wanted = range(search.rounds, max(search.rounds + 1, least))
            # The points of one batch keep a least distance from each other. That
            # distance is part of what lets the rule count them as independent:
            # without it the starts of a batch fall into the same basin together, and
            # 24 climbs are worth fewer.
            batches += search.run(
                [
                    (
                        "data",
                        (search.seed, index + 1, ROUND_CLIMBS + 1),
                        counts[index] // 2,
                    )
                    for index in wanted
                ]
            )

        batch, count = batches[search.rounds], counts[search.rounds]
        begin = batch.points
        search.proposal_evaluations += batch.evaluations
        search.rounds += 1
        items: list[tuple[Any, ...]] = [
            ("climb", start, ORIGIN_DATA, search.max_iterations) for start in begin
        ]
        drawn = count - len(items)

        if drawn:
            choosing = drawn - drawn // 2
            points = max(1, scan // choosing)
            items += [
                (
                    "prior",
                    (search.seed, search.rounds, number),
                    points,
                    number > count - choosing,
                    search.max_iterations,
                )
                for number in range(len(begin) + 1, count + 1)
            ]

        search.add(search.run(items))

        if search.best is None:
            raise RuntimeError(
                "Every point of the scan has zero posterior density; the "
                "fast backend cannot find a starting point."
            )

        search.finish_climbs()
        search.follow_best()
        enough = search.converged >= rule.minimum_climbs

        if enough or search.rounds == len(counts):
            search.challenge(every=enough)

        modes = search.modes()
        verdict = rule.verdict(
            converged=search.converged,
            hits=modes[0].hits + modes[0].credited if modes else 0,
            challenged=bool(modes) and search.challenged(modes[0]),
            excess=(
                search.best.log_posterior - modes[0].log_posterior if modes else np.inf
            ),
        )

        if verdict.sure and not any(one.climbs for one in search.challenges):
            verdict = Verdict(
                True, f"{verdict.reason}; the problem proposed no alternative to it"
            )

    return SearchResult(
        modes=modes,
        ends=search.ends,
        challenges=search.challenges,
        rounds=search.rounds,
        best=search.best,
        best_likelihood=search.best_likelihood,
        verdict=verdict,
        ceiling=int(starts),
        proposal_evaluations=search.proposal_evaluations,
    )


__all__ = [
    "BETTER_POINT_MARGIN",
    "Challenge",
    "Climb",
    "FoundMode",
    "ROUND_CLIMBS",
    "SearchResult",
    "SearchTarget",
    "SeenPoint",
    "StartsRule",
    "Verdict",
    "climb",
    "initialize_worker",
    "merge_ends",
    "missed_share",
    "search_modes",
    "worker_problem",
]
