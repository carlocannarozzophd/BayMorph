"""Uncertainty that a large-scale sky field adds to a fit of one image.

The noise model of a real image holds the correlation of the sky up to lag 8.
When that correlation is estimated with the field-separated estimator, a
large-scale field of the sky is separated from the noise and left out of the
likelihood, so the posterior of the fit does not see it. Its effect on a
reported value is propagated to the maximum-likelihood estimate by the
sandwich covariance

``V = F^-1 + F^-1 J^T C^-1 K C^-1 J F^-1``, with ``F = J^T C^-1 J``,

where ``J`` is the Jacobian of the expected image at the estimate on the
likelihood support, the residual background included, ``C`` the covariance
of the likelihood at the estimate, through its nearest-neighbour
factorization, and ``K`` the covariance ``v s^2 exp(-r / l)`` of a stationary
Gaussian field, ``s`` the sky scale of the region on which the field is
estimated. The width of a value is the square root of the diagonal of ``V``:
it describes the scatter of the maximum-likelihood estimate over skies that
differ in the field, not a posterior interval, and the posterior of the fit
is unchanged.

The amplitude ``v``, the length ``l`` and an offset ``c`` are fitted to the
sky correlation of a region about the target: one plane is removed from its
sky pixels, the correlation is averaged in bins of 1 px of the lag length
over the lags whose larger component exceeds the reach of the noise kernel
and that have at least ``SKY_FIELD_MINIMUM_PAIRS`` pixel pairs, up to a
quarter of the smaller side of the region, and ``v exp(-r / l) + c`` is
fitted to the means by bounded least squares.

The widths hold for a likelihood whose sky correlation was estimated with the
field-separated estimator. The autocovariance estimator keeps the variance of
the field, and its correlation up to lag 8, inside the noise of the
likelihood, so adding ``K`` would count the field twice; such a likelihood is
refused.

The estimate is found by :func:`maximum_likelihood_estimate`, started at the
posterior median of the fit. An estimate on a bound of its prior, or within
``PRIOR_BOUND_TOLERANCE`` of it on the support of the prior, linear or, for a
log-uniform prior, logarithmic, has no sandwich: the expansion about it does
not describe a value that cannot cross the bound.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import metadata
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares, minimize
from scipy.sparse import csr_matrix

from baymorph.core.correlated_noise import (
    CORRELATION_MAX_LAG,
    FIELD_SEPARATED_ESTIMATOR,
    CorrelatedGaussianNoiseCalibration,
    _masked_sky_autocovariance,
)
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.fitting.parameters import Parameter
from baymorph.fitting.priors import BetaPrior, LogUniformPrior, UniformPrior
from baymorph.likelihood.vecchia_gaussian import (
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.results.samples import PosteriorSamples
from baymorph.stats.weighted import periodic_branch_values, posterior_summary

FloatArray = NDArray[np.float64]

SKY_FIELD_SCHEMA_VERSION = 1
"""Version of the record written by :meth:`SkyFieldUncertainty.as_dict`."""

SKY_FIELD_INNER_LAG = CORRELATION_MAX_LAG
"""The field is fitted to the lags whose larger component exceeds this, the
reach of the noise kernel of the likelihood: 8 px."""

SKY_FIELD_MINIMUM_PAIRS = 1000
"""Fewest sky pixel pairs of a lag that enters the fit of the field."""

SKY_FIELD_LENGTH_BOUNDS = (16.0, 1000.0)
"""Bounds of the length ``l`` of the field, in pixels."""

SKY_FIELD_START_LENGTH = 30.0
"""Length from which the fit of the field starts, in pixels."""

SKY_FIELD_REACH_DIVISOR = 4
"""The default reach of the fit is the smaller side of the region divided by
this: a quarter of it."""

JACOBIAN_RELATIVE_STEP = 1.0e-5
"""Central differences of the expected image step each parameter by this
times its absolute value, and by at least this."""

PRIOR_BOUND_TOLERANCE = 1.0e-3
"""An estimate whose position on the support of its prior, linear or, for a
log-uniform prior, logarithmic, lies within this of 0 or 1 is on a bound of
its prior and has no sandwich."""

ML_GRADIENT_STEP = 1.0e-2
"""Step of the central differences of the log-likelihood, in units of the
posterior standard deviation of each parameter."""

ML_GRADIENT_TOLERANCE = 1.0e-3
"""Gradient tolerance of the optimizer, in nats per posterior standard
deviation."""

ML_CONVERGED_GRADIENT = 1.0e-2
"""An estimate is converged when its largest projected gradient is at most
this, in nats per posterior standard deviation."""

ML_MAX_ITERATIONS = 200
"""Largest number of iterations of the optimizer."""

ML_METHOD = (
    "L-BFGS-B in the coordinates (theta - start) / scales, with central "
    "differences of step 0.01 in those coordinates"
)
"""The optimizer of the maximum-likelihood estimate, recorded with it."""

_LENGTH_BOUND_RELATIVE_TOLERANCE = 1.0e-6


# ---------------------------------------------------------------------------
# The field
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SkyField:
    """A stationary exponential field fitted to the sky of a region.

    Attributes
    ----------
    amplitude : float
        ``v``, the variance of the field as a fraction of the sky variance.
    length : float
        ``l``, the length of the exponential covariance, in pixels.
    offset : float
        ``c``, the constant of the fit.
    sky_scale : float
        ``s``, the sky scale of the preparation of the region, in image units.
    reach : int
        Largest lag length of the fit, in pixels.
    region_shape : tuple of int
        Shape of the region.
    sky_pixels : int
        Number of sky pixels of the region.
    radial_bins : int
        Number of bins of the lag length fitted.
    rms_misfit : float
        Root mean square of the residuals of the fit.
    length_at_bound : bool
        Whether ``l`` ended on one of ``SKY_FIELD_LENGTH_BOUNDS``.
    """

    amplitude: float
    length: float
    offset: float
    sky_scale: float
    reach: int
    region_shape: tuple[int, int]
    sky_pixels: int
    radial_bins: int
    rms_misfit: float
    length_at_bound: bool

    @property
    def variance(self) -> float:
        """Return ``v s^2``, the variance of the field in image units squared."""
        return self.amplitude * self.sky_scale**2

    def as_dict(self) -> dict[str, Any]:
        """Return the field as a JSON-compatible mapping."""
        return {
            "model": "v exp(-r / l) + c",
            "amplitude": float(self.amplitude),
            "length_px": float(self.length),
            "offset": float(self.offset),
            "sky_scale": float(self.sky_scale),
            "variance": float(self.variance),
            "reach_px": int(self.reach),
            "region_shape": [int(side) for side in self.region_shape],
            "sky_pixels": int(self.sky_pixels),
            "radial_bins": int(self.radial_bins),
            "rms_misfit": float(self.rms_misfit),
            "length_at_bound": bool(self.length_at_bound),
            "length_bounds_px": [float(bound) for bound in SKY_FIELD_LENGTH_BOUNDS],
            "inner_lag_px": int(SKY_FIELD_INNER_LAG),
            "minimum_pairs": int(SKY_FIELD_MINIMUM_PAIRS),
            "region_lengths": float(min(self.region_shape) / self.length),
            "reach_lengths": float(self.reach / self.length),
        }


def _radial_sky_correlation(
    image: FloatArray,
    sky_region: NDArray[np.bool_],
    reach: int,
) -> tuple[FloatArray, FloatArray]:
    """Return the radii and means of the sky correlation fitted by the field."""
    covariance, pairs = _masked_sky_autocovariance(image, sky_region, max_lag=reach)
    zero_lag = covariance[reach, reach]

    if not (np.isfinite(zero_lag) and zero_lag > 0.0):
        raise ValueError("The sky residual of the region has no variance.")

    correlation = covariance / zero_lag
    lags = np.arange(-reach, reach + 1)
    larger = np.maximum(np.abs(lags[:, None]), np.abs(lags[None, :]))
    length = np.hypot(lags[:, None], lags[None, :])
    selected = (
        (larger > SKY_FIELD_INNER_LAG)
        & (length <= reach)
        & (pairs >= SKY_FIELD_MINIMUM_PAIRS)
    )
    bins = np.rint(length[selected]).astype(int)
    radii = np.unique(bins)
    values = correlation[selected]
    means = np.array([np.mean(values[bins == radius]) for radius in radii])

    return radii.astype(float), means


def estimate_sky_field(
    image: NDArray[np.floating],
    sky_region: NDArray[np.bool_],
    *,
    sky_scale: float,
    reach: int | None = None,
) -> SkyField:
    """Fit a stationary exponential field to the sky of a region.

    Parameters
    ----------
    image : ndarray
        Two-dimensional image of the region, in image units.
    sky_region : ndarray of bool
        ``True`` for the sky pixels of the region, those of its sky
        correlation; same shape as ``image``.
    sky_scale : float
        Sky scale of the preparation of the region, in image units: the
        variance of the field is ``v`` times its square.
    reach : int, optional
        Largest lag length fitted, in pixels; by default a quarter of the
        smaller side of the region.

    Returns
    -------
    SkyField
        The fitted field.

    Raises
    ------
    ValueError
        If the image is not two-dimensional, the region does not match it, a
        sky pixel is not finite, the sky scale is not finite and positive, the
        reach does not exceed the reach of the noise kernel or does not fit in
        the region, or fewer than three bins of the lag length can be fitted.
    """
    data = np.asarray(image, dtype=float)
    sky = np.asarray(sky_region, dtype=bool)

    if data.ndim != 2:
        raise ValueError("The image of the region must be two-dimensional.")

    if sky.shape != data.shape:
        raise ValueError("The sky region must have the shape of the image.")

    if not np.all(np.isfinite(data[sky])):
        raise ValueError("Every sky pixel of the region must be finite.")

    scale = float(sky_scale)

    if not (np.isfinite(scale) and scale > 0.0):
        raise ValueError("The sky scale must be finite and positive.")

    if reach is None:
        reach = min(data.shape) // SKY_FIELD_REACH_DIVISOR

    if isinstance(reach, bool) or not isinstance(reach, (int, np.integer)):
        raise ValueError("The reach must be an integer number of pixels.")

    reach = int(reach)

    if reach <= SKY_FIELD_INNER_LAG or reach >= min(data.shape):
        raise ValueError(
            f"The reach must exceed {SKY_FIELD_INNER_LAG} px and be smaller than "
            f"the region, {data.shape}; got {reach} px."
        )

    radii, means = _radial_sky_correlation(data, sky, reach)

    if radii.size < 3:
        raise ValueError(
            "Fewer than three lag lengths of the region have enough sky pixel "
            "pairs to fit the field."
        )

    def residual(parameters: FloatArray) -> FloatArray:
        amplitude, scale_length = parameters[:2]

        return amplitude * np.exp(-radii / scale_length) + parameters[2] - means

    start = np.array(
        [
            max(float(means[0] - means[-1]), 1.0e-3),
            SKY_FIELD_START_LENGTH,
            float(means[-1]),
        ]
    )
    lower = np.array([0.0, SKY_FIELD_LENGTH_BOUNDS[0], -1.0])
    upper = np.array([1.0, SKY_FIELD_LENGTH_BOUNDS[1], 1.0])
    result = least_squares(residual, start, bounds=(lower, upper))
    amplitude, length, offset = (float(value) for value in result.x)
    tolerance = _LENGTH_BOUND_RELATIVE_TOLERANCE

    return SkyField(
        amplitude=amplitude,
        length=length,
        offset=offset,
        sky_scale=scale,
        reach=reach,
        region_shape=(int(data.shape[0]), int(data.shape[1])),
        sky_pixels=int(np.count_nonzero(sky)),
        radial_bins=int(radii.size),
        rms_misfit=float(np.sqrt(np.mean(result.fun**2))),
        length_at_bound=bool(
            length <= SKY_FIELD_LENGTH_BOUNDS[0] * (1.0 + tolerance)
            or length >= SKY_FIELD_LENGTH_BOUNDS[1] * (1.0 - tolerance)
        ),
    )


def exponential_field_spectrum(
    shape: tuple[int, int],
    variance: float,
    length: float,
) -> tuple[NDArray[np.complex128], tuple[int, int]]:
    """Return the spectrum of ``variance exp(-r / length)`` on a grid without wrap.

    The grid is twice the image along each axis, so that a convolution of two
    images of ``shape`` on it involves only lags shorter than the image.
    """
    grid = (2 * int(shape[0]), 2 * int(shape[1]))
    dy = np.minimum(np.arange(grid[0]), grid[0] - np.arange(grid[0]))
    dx = np.minimum(np.arange(grid[1]), grid[1] - np.arange(grid[1]))
    kernel = variance * np.exp(-np.hypot(dy[:, None], dx[None, :]) / length)

    return np.fft.rfft2(kernel), grid


# ---------------------------------------------------------------------------
# The sandwich
# ---------------------------------------------------------------------------


def _vecchia_likelihood(problem: Any) -> VecchiaCorrelatedGaussianImageLikelihood:
    """Return the likelihood of a single-image problem of the noise model."""
    if not isinstance(problem, ImageInferenceProblem):
        raise TypeError(
            "The sky-field widths are defined for the fit of one image, an "
            "ImageInferenceProblem."
        )

    likelihood = problem.likelihood

    if not isinstance(likelihood, VecchiaCorrelatedGaussianImageLikelihood):
        raise TypeError(
            "The sky-field widths need the correlated Gaussian likelihood with "
            "its nearest-neighbour factorization."
        )

    return likelihood


def _require_field_separated(
    likelihood: VecchiaCorrelatedGaussianImageLikelihood,
    noise_calibration: CorrelatedGaussianNoiseCalibration,
) -> None:
    """Refuse a likelihood whose sky correlation keeps the field."""
    if not isinstance(noise_calibration, CorrelatedGaussianNoiseCalibration):
        raise TypeError(
            "noise_calibration must be the sky-correlation calibration of the "
            "likelihood."
        )

    estimator = noise_calibration.metadata.get("estimator")

    if estimator != FIELD_SEPARATED_ESTIMATOR:
        raise ValueError(
            "The sky-field widths hold only for a sky correlation estimated by "
            "the field-separated estimator (preparation.noise.sky_correlation: "
            f"field_separated); this calibration records {estimator!r}. The "
            "autocovariance estimator keeps the variance of the field in the "
            "noise of the likelihood, so the field would be counted twice."
        )

    if not np.array_equal(
        np.asarray(noise_calibration.correlation_kernel, dtype=float),
        np.asarray(likelihood.correlation_kernel, dtype=float),
    ):
        raise ValueError(
            "The correlation kernel of the likelihood is not the kernel of the "
            "given calibration."
        )


def _sandwich(
    likelihood: VecchiaCorrelatedGaussianImageLikelihood,
    columns: Sequence[FloatArray],
    source: FloatArray,
    spectrum: NDArray[np.complex128],
    grid: tuple[int, int],
) -> tuple[FloatArray, FloatArray, int]:
    """Return ``F^-1``, the sandwich covariance and the valid pixel count.

    ``C^-1`` is applied through the factorization of the likelihood at the
    marginal scale of ``source``, and ``K`` by a convolution on ``grid``.
    """
    factorization = likelihood.factorization
    count = likelihood.n_valid_pixels
    operator = csr_matrix(
        (
            factorization.weights,
            factorization.neighbor_indices,
            factorization.neighbor_indptr,
        ),
        shape=(count, count),
    )
    conditional = factorization.conditional_variances
    scale = likelihood.marginal_scale(source)
    mask = likelihood.mask
    shape = likelihood.image_shape
    valid = (
        np.ones(shape, dtype=bool)
        if mask is None
        else ~np.asarray(mask, dtype=bool)
    )
    whitened = []
    precision_applied = []

    for column in columns:
        standardized = likelihood.prepare_model(column) / scale
        innovations = standardized - operator @ standardized
        whitened.append(innovations / np.sqrt(conditional))
        weighted = innovations / conditional
        back = (weighted - operator.T @ weighted) / scale
        full = np.zeros(shape)
        full[valid] = back
        precision_applied.append(full)

    whitened_matrix = np.stack(whitened, axis=1)
    fisher = whitened_matrix.T @ whitened_matrix
    inverse = np.linalg.inv(fisher)
    spectra = []

    for full in precision_applied:
        padded = np.zeros(grid)
        padded[: shape[0], : shape[1]] = full
        spectra.append(np.fft.rfft2(padded))

    size = len(columns)
    field = np.empty((size, size))

    for b in range(size):
        convolved = np.fft.irfft2(spectra[b] * spectrum, s=grid)[: shape[0], : shape[1]]

        for a in range(size):
            field[a, b] = float(np.sum(precision_applied[a] * convolved))

    field = 0.5 * (field + field.T)
    total = inverse + inverse @ field @ inverse

    return inverse, total, int(np.count_nonzero(valid))


def expected_image_jacobian(
    problem: ImageInferenceProblem,
    theta: NDArray[np.floating],
    *,
    step: float = JACOBIAN_RELATIVE_STEP,
) -> list[FloatArray]:
    """Return the central differences of the expected image, one per parameter.

    Parameter ``i`` is stepped by ``step * max(abs(theta[i]), 1)``; the expected
    image is the full model, residual background included.
    """
    values = np.asarray(theta, dtype=float)
    columns = []

    for index in range(values.size):
        delta = step * max(abs(values[index]), 1.0)
        up = values.copy()
        down = values.copy()
        up[index] += delta
        down[index] -= delta
        columns.append(
            (problem.render_model(up) - problem.render_model(down)) / (2.0 * delta)
        )

    return columns


# ---------------------------------------------------------------------------
# Prior bounds
# ---------------------------------------------------------------------------


def _sampled_parameters(problem: ImageInferenceProblem) -> list[Parameter]:
    """Return the sampled parameters of a problem, in sampling order."""
    parameters = list(problem.parameters.parameters)

    if [parameter.name for parameter in parameters] != list(problem.parameter_names):
        raise RuntimeError("The parameters of the problem are not in sampling order.")

    return parameters


def _unit_position(parameter: Parameter, value: float) -> float | None:
    """Return the position of a value on the support of its prior.

    The position is 0 at the lower bound and 1 at the upper one: linear for a
    uniform or a beta prior, logarithmic for a log-uniform one. A beta prior
    takes the linear position, not its cumulative distribution, so that the
    zone counted as a bound does not widen as the prior grows more peaked.
    Returns None for a prior without bounds.
    """
    prior = parameter.prior

    if isinstance(prior, (UniformPrior, BetaPrior)):
        return float((value - prior.lower) / (prior.upper - prior.lower))

    if isinstance(prior, LogUniformPrior):
        if value <= 0.0:
            return -np.inf

        return float(np.log(value / prior.lower) / np.log(prior.upper / prior.lower))

    return None


def _support(parameter: Parameter) -> tuple[float | None, float | None]:
    """Return the finite bounds of the prior of a parameter, None where open."""
    prior = parameter.prior

    if isinstance(prior, (UniformPrior, LogUniformPrior, BetaPrior)):
        return float(prior.lower), float(prior.upper)

    return None, None


def prior_bound_contacts(
    problem: ImageInferenceProblem,
    theta: NDArray[np.floating],
    *,
    tolerance: float = PRIOR_BOUND_TOLERANCE,
) -> dict[str, dict[str, Any]]:
    """Return the parameters of an estimate on or near a bound of their prior.

    A parameter is on a bound when the position of its value on the support
    of its prior, linear for a uniform or a beta prior and logarithmic for a
    log-uniform one, lies within ``tolerance`` of 0 or 1. A normal prior has
    no bound, and a periodic parameter has none either.

    Returns
    -------
    dict
        ``{name: {"side": "lower" or "upper", "unit_position": u}}`` for each
        parameter on a bound; empty when there is none.
    """
    values = np.asarray(theta, dtype=float)
    parameters = _sampled_parameters(problem)
    cyclic = set(problem.cyclic_coordinates)
    contacts: dict[str, dict[str, Any]] = {}

    if values.shape != (len(parameters),):
        raise ValueError("The estimate must hold one value per sampled parameter.")

    for index, parameter in enumerate(parameters):
        if index in cyclic:
            continue

        position = _unit_position(parameter, float(values[index]))

        if position is None:
            continue

        if position <= tolerance:
            contacts[parameter.name] = {"side": "lower", "unit_position": position}
        elif position >= 1.0 - tolerance:
            contacts[parameter.name] = {"side": "upper", "unit_position": position}

    return contacts


# ---------------------------------------------------------------------------
# The maximum-likelihood estimate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MaximumLikelihoodEstimate:
    """The maximum-likelihood estimate of a problem and how it was found.

    Attributes
    ----------
    parameter_names : tuple of str
        Names of the parameters, in sampling order.
    theta : ndarray
        The estimate; a periodic parameter is returned to its prior range.
    start : ndarray
        The point the optimizer started from.
    scales : ndarray
        The unit of each parameter in the optimizer.
    log_likelihood : float
        The log-likelihood at the estimate.
    converged : bool
        Whether the largest projected gradient is at most
        ``ML_CONVERGED_GRADIENT``.
    largest_gradient : float
        The largest projected gradient, in nats per unit of ``scales``.
    iterations : int
        Iterations of the optimizer.
    evaluations : int
        Distinct evaluations of the log-likelihood.
    message : str
        The message of the optimizer.
    """

    parameter_names: tuple[str, ...]
    theta: FloatArray
    start: FloatArray
    scales: FloatArray
    log_likelihood: float
    converged: bool
    largest_gradient: float
    iterations: int
    evaluations: int
    message: str

    def as_dict(self) -> dict[str, Any]:
        """Return the estimate as a JSON-compatible mapping."""
        return {
            "method": ML_METHOD,
            "estimate": _named(self.parameter_names, self.theta),
            "start": _named(self.parameter_names, self.start),
            "scales": _named(self.parameter_names, self.scales),
            "log_likelihood": float(self.log_likelihood),
            "converged": bool(self.converged),
            "largest_gradient": float(self.largest_gradient),
            "converged_gradient": float(ML_CONVERGED_GRADIENT),
            "iterations": int(self.iterations),
            "evaluations": int(self.evaluations),
            "message": str(self.message),
        }


def _named(names: Sequence[str], values: NDArray[np.floating]) -> dict[str, float]:
    return {name: float(value) for name, value in zip(names, values, strict=True)}


def maximum_likelihood_estimate(
    problem: ImageInferenceProblem,
    start: NDArray[np.floating],
    scales: NDArray[np.floating],
    *,
    max_iterations: int = ML_MAX_ITERATIONS,
) -> MaximumLikelihoodEstimate:
    """Maximize the log-likelihood of a problem within the support of its prior.

    The optimizer is L-BFGS-B in the coordinates ``(theta - start) / scales``,
    with central differences of step ``ML_GRADIENT_STEP``, one-sided at a
    bound. A parameter with a uniform, log-uniform or beta prior is bounded by
    its support; a periodic parameter is not bounded and its estimate is
    returned to its prior range.

    Parameters
    ----------
    problem : ImageInferenceProblem
        The problem of the fit.
    start : ndarray
        The starting point, inside the support, such as the posterior median.
    scales : ndarray
        A positive unit per parameter, such as the posterior standard
        deviation.
    max_iterations : int, default=ML_MAX_ITERATIONS
        Largest number of iterations.

    Returns
    -------
    MaximumLikelihoodEstimate
        The estimate, with its log-likelihood and the state of the optimizer.

    Raises
    ------
    ValueError
        If ``start`` or ``scales`` does not hold one finite value per
        parameter, a scale is not positive, or ``start`` lies outside the
        support of the prior.
    """
    if not isinstance(problem, ImageInferenceProblem):
        raise TypeError("The estimate is defined for an ImageInferenceProblem.")

    parameters = _sampled_parameters(problem)
    names = tuple(parameter.name for parameter in parameters)
    ndim = len(parameters)
    origin = np.asarray(start, dtype=float)
    unit = np.asarray(scales, dtype=float)

    if origin.shape != (ndim,) or unit.shape != (ndim,):
        raise ValueError("start and scales must hold one value per parameter.")

    if not (np.all(np.isfinite(origin)) and np.all(np.isfinite(unit))):
        raise ValueError("start and scales must be finite.")

    if np.any(unit <= 0.0):
        raise ValueError("Every scale must be positive.")

    if isinstance(max_iterations, bool) or int(max_iterations) < 1:
        raise ValueError("max_iterations must be a positive integer.")

    cyclic = set(problem.cyclic_coordinates)
    lower = np.full(ndim, -np.inf)
    upper = np.full(ndim, np.inf)

    for index, parameter in enumerate(parameters):
        if index in cyclic:
            continue

        low, high = _support(parameter)

        if low is not None:
            lower[index] = (low - origin[index]) / unit[index]
            upper[index] = (high - origin[index]) / unit[index]

    if np.any(lower > 0.0) or np.any(upper < 0.0):
        raise ValueError("The starting point lies outside the support of the prior.")

    steps = np.minimum(ML_GRADIENT_STEP, 0.25 * (upper - lower))
    cache: dict[bytes, float] = {}

    def negative(y: FloatArray) -> float:
        point = np.clip(np.asarray(y, dtype=float), lower, upper)
        key = point.tobytes()

        if key not in cache:
            value = float(problem.log_likelihood(origin + unit * point))
            cache[key] = -value if np.isfinite(value) else np.inf

        return cache[key]

    def gradient(y: FloatArray) -> FloatArray:
        point = np.clip(np.asarray(y, dtype=float), lower, upper)
        centre = negative(point)
        result = np.zeros(ndim)

        for index in range(ndim):
            step = steps[index]
            up = point.copy()
            down = point.copy()
            up[index] += step
            down[index] -= step
            above = up[index] <= upper[index]
            below = down[index] >= lower[index]

            if above and below:
                result[index] = (negative(up) - negative(down)) / (2.0 * step)
            elif above:
                result[index] = (negative(up) - centre) / step
            else:
                result[index] = (centre - negative(down)) / step

        return result

    bounds = [
        (None if np.isinf(low) else low, None if np.isinf(high) else high)
        for low, high in zip(lower, upper, strict=True)
    ]
    outcome = minimize(
        negative,
        np.zeros(ndim),
        jac=gradient,
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "maxiter": int(max_iterations),
            "gtol": ML_GRADIENT_TOLERANCE,
            "ftol": 1.0e-15,
        },
    )
    final = np.clip(np.asarray(outcome.x, dtype=float), lower, upper)
    final_gradient = gradient(final)
    projected = final_gradient.copy()
    at_lower = final <= lower
    at_upper = final >= upper
    projected[at_lower] = np.minimum(final_gradient[at_lower], 0.0)
    projected[at_upper] = np.maximum(final_gradient[at_upper], 0.0)
    largest = float(np.max(np.abs(projected)))
    theta = origin + unit * final

    for index in cyclic:
        period = float(parameters[index].period)
        low = float(parameters[index].prior.lower)
        theta[index] = low + np.mod(theta[index] - low, period)

    log_likelihood = float(problem.log_likelihood(theta))

    return MaximumLikelihoodEstimate(
        parameter_names=names,
        theta=theta,
        start=origin.copy(),
        scales=unit.copy(),
        log_likelihood=log_likelihood,
        converged=bool(np.isfinite(largest) and largest <= ML_CONVERGED_GRADIENT),
        largest_gradient=largest,
        iterations=int(outcome.nit),
        evaluations=len(cache),
        message=str(outcome.message),
    )


# ---------------------------------------------------------------------------
# The widths
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SkyFieldWidths:
    """The widths of an estimate without and with the sky field.

    Attributes
    ----------
    parameter_names : tuple of str
        Names of the parameters, in sampling order.
    theta : ndarray
        The estimate at which the widths are computed.
    likelihood_covariance : ndarray
        ``F^-1``, the covariance the likelihood alone gives the estimate.
    covariance : ndarray
        The sandwich covariance with the field.
    field : SkyField
        The field.
    valid_pixels : int
        Pixels of the likelihood support.
    step : float
        Relative step of the Jacobian.
    """

    parameter_names: tuple[str, ...]
    theta: FloatArray
    likelihood_covariance: FloatArray
    covariance: FloatArray
    field: SkyField
    valid_pixels: int
    step: float

    @property
    def likelihood_widths(self) -> dict[str, float]:
        """Return the widths the likelihood alone gives, by name."""
        return _named(
            self.parameter_names, np.sqrt(np.diag(self.likelihood_covariance))
        )

    @property
    def widths(self) -> dict[str, float]:
        """Return the widths with the field, by name."""
        return _named(self.parameter_names, np.sqrt(np.diag(self.covariance)))

    def as_dict(self) -> dict[str, Any]:
        """Return the widths as a JSON-compatible mapping."""
        return {
            "estimate": _named(self.parameter_names, self.theta),
            "likelihood_widths": self.likelihood_widths,
            "widths": self.widths,
            "field_over_likelihood": {
                name: self.widths[name] / self.likelihood_widths[name]
                for name in self.parameter_names
            },
            "valid_pixels": int(self.valid_pixels),
            "jacobian_relative_step": float(self.step),
        }


def sky_field_widths(
    problem: ImageInferenceProblem,
    theta: NDArray[np.floating],
    field: SkyField,
    *,
    noise_calibration: CorrelatedGaussianNoiseCalibration,
    step: float = JACOBIAN_RELATIVE_STEP,
) -> SkyFieldWidths:
    """Return the sandwich widths of an estimate with a sky field.

    Parameters
    ----------
    problem : ImageInferenceProblem
        The problem of the fit, whose likelihood is the correlated Gaussian
        with its nearest-neighbour factorization.
    theta : ndarray
        The maximum-likelihood estimate, in sampling order.
    field : SkyField
        The field, from :func:`estimate_sky_field`.
    noise_calibration : CorrelatedGaussianNoiseCalibration
        The sky-correlation calibration whose kernel the likelihood holds; it
        must record the field-separated estimator.
    step : float, default=JACOBIAN_RELATIVE_STEP
        Relative step of the central differences of the expected image.

    Returns
    -------
    SkyFieldWidths
        ``F^-1`` and the sandwich covariance, with their widths.

    Raises
    ------
    ValueError
        If the calibration is not field-separated or is not that of the
        likelihood, the estimate is on a bound of its prior, or the
        covariance is not finite with a positive diagonal.
    """
    likelihood = _vecchia_likelihood(problem)
    _require_field_separated(likelihood, noise_calibration)

    if not isinstance(field, SkyField):
        raise TypeError("field must be a SkyField.")

    values = np.asarray(theta, dtype=float)

    if values.shape != (problem.ndim,) or not np.all(np.isfinite(values)):
        raise ValueError("The estimate must hold one finite value per parameter.")

    if not (np.isfinite(step) and step > 0.0):
        raise ValueError("The step must be finite and positive.")

    contacts = prior_bound_contacts(problem, values)

    if contacts:
        raise ValueError(
            "The estimate lies on a bound of the prior of "
            f"{sorted(contacts)}, where the sandwich does not hold."
        )

    columns = expected_image_jacobian(problem, values, step=step)
    _, source = problem.render_prediction(values)
    spectrum, grid = exponential_field_spectrum(
        likelihood.image_shape,
        field.variance,
        field.length,
    )
    inverse, total, valid_pixels = _sandwich(
        likelihood,
        columns,
        source,
        spectrum,
        grid,
    )

    for matrix in (inverse, total):
        if not (np.all(np.isfinite(matrix)) and np.all(np.diag(matrix) > 0.0)):
            raise ValueError(
                "The covariance of the estimate is not finite with a positive "
                "diagonal: the expected image does not constrain every parameter."
            )

    return SkyFieldWidths(
        parameter_names=tuple(problem.parameter_names),
        theta=values.copy(),
        likelihood_covariance=inverse,
        covariance=total,
        field=field,
        valid_pixels=valid_pixels,
        step=float(step),
    )


# ---------------------------------------------------------------------------
# From the posterior of a fit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SkyFieldUncertainty:
    """The sky-field widths of a fit, from its posterior to its estimate.

    Attributes
    ----------
    status : str
        ``"computed"``, or ``"at_prior_bound"`` when the estimate lies on a
        bound of its prior and has no sandwich.
    estimate : MaximumLikelihoodEstimate
        The estimate and how it was found.
    posterior_medians, posterior_standard_deviations : dict
        The posterior summaries by name; a periodic parameter is summarized
        on the branch of its median.
    prior_bound_contacts : dict
        The parameters of the estimate on a bound of their prior.
    widths : SkyFieldWidths or None
        The widths, or None at a bound.
    field : SkyField
        The field.
    noise_estimator : str
        The estimator recorded by the sky-correlation calibration.
    """

    status: str
    estimate: MaximumLikelihoodEstimate
    posterior_medians: dict[str, float]
    posterior_standard_deviations: dict[str, float]
    prior_bound_contacts: dict[str, dict[str, Any]]
    widths: SkyFieldWidths | None
    field: SkyField
    noise_estimator: str

    @property
    def flags(self) -> list[str]:
        """Return what limits the record, an empty list when nothing does.

        ``estimate_not_converged`` when the optimizer did not reach
        ``ML_CONVERGED_GRADIENT``, and ``field_length_at_bound`` when the
        length of the field ended on one of ``SKY_FIELD_LENGTH_BOUNDS``. The
        widths are still given with either flag.
        """
        flags = []

        if not self.estimate.converged:
            flags.append("estimate_not_converged")

        if self.field.length_at_bound:
            flags.append("field_length_at_bound")

        return flags

    def as_dict(self) -> dict[str, Any]:
        """Return the record as a JSON-compatible mapping."""
        flags = self.flags
        record: dict[str, Any] = {
            "schema_version": SKY_FIELD_SCHEMA_VERSION,
            "baymorph_version": _package_version(),
            "status": self.status,
            "flags": flags,
            "noise_estimator": self.noise_estimator,
            "posterior_medians": dict(self.posterior_medians),
            "posterior_standard_deviations": dict(
                self.posterior_standard_deviations
            ),
            "maximum_likelihood": self.estimate.as_dict(),
            "prior_bound_tolerance": float(PRIOR_BOUND_TOLERANCE),
            "prior_bound_contacts": {
                name: {
                    "side": contact["side"],
                    "unit_position": float(contact["unit_position"]),
                }
                for name, contact in self.prior_bound_contacts.items()
            },
            "field": self.field.as_dict(),
            "widths": None,
        }

        if self.widths is not None:
            widths = self.widths.as_dict()
            widths["over_posterior"] = {
                name: widths["widths"][name]
                / self.posterior_standard_deviations[name]
                for name in self.widths.parameter_names
            }
            record["widths"] = widths

        return record


def _package_version() -> str:
    try:
        return metadata.version("baymorph")
    except metadata.PackageNotFoundError:
        return "uninstalled"


def _posterior_summaries(
    problem: ImageInferenceProblem,
    posterior: PosteriorSamples,
) -> tuple[FloatArray, FloatArray]:
    """Return the posterior medians and standard deviations, in sampling order."""
    parameters = _sampled_parameters(problem)
    cyclic = set(problem.cyclic_coordinates)
    weights = np.asarray(posterior.weights, dtype=float)
    medians = np.empty(len(parameters))
    deviations = np.empty(len(parameters))

    for index, parameter in enumerate(parameters):
        values = np.asarray(posterior.samples[:, index], dtype=float)

        if index in cyclic:
            period = float(parameter.period)
            low = float(parameter.prior.lower)
            medians[index] = float(
                posterior_summary(values, weights, period=period, lower=low)["median"]
            )
            values = periodic_branch_values(values, weights, period=period, lower=low)
        else:
            medians[index] = float(posterior_summary(values, weights)["median"])

        mean = float(np.sum(weights * values) / np.sum(weights))
        variance = float(np.sum(weights * (values - mean) ** 2) / np.sum(weights))
        deviations[index] = np.sqrt(variance)

    if not np.all(np.isfinite(deviations)) or np.any(deviations <= 0.0):
        raise ValueError(
            "Every parameter needs a positive posterior standard deviation to "
            "scale the search for the estimate."
        )

    return medians, deviations


def sky_field_uncertainty(
    problem: ImageInferenceProblem,
    posterior: PosteriorSamples,
    field: SkyField,
    *,
    noise_calibration: CorrelatedGaussianNoiseCalibration,
    max_iterations: int = ML_MAX_ITERATIONS,
    step: float = JACOBIAN_RELATIVE_STEP,
) -> SkyFieldUncertainty:
    """Return the sky-field widths of a fit of one image.

    The maximum-likelihood estimate is found by
    :func:`maximum_likelihood_estimate`, started at the posterior median and
    scaled by the posterior standard deviation; when it lies on a bound of
    its prior it has no sandwich and the record says so. Otherwise
    :func:`sky_field_widths` gives its widths with the field.

    Parameters
    ----------
    problem : ImageInferenceProblem
        The problem of the fit.
    posterior : PosteriorSamples
        The weighted posterior of the fit, with the parameters of the problem
        in sampling order.
    field : SkyField
        The field, from :func:`estimate_sky_field`.
    noise_calibration : CorrelatedGaussianNoiseCalibration
        The sky-correlation calibration of the likelihood, field-separated.
    max_iterations : int, default=ML_MAX_ITERATIONS
        Largest number of iterations of the optimizer.
    step : float, default=JACOBIAN_RELATIVE_STEP
        Relative step of the Jacobian.

    Returns
    -------
    SkyFieldUncertainty
        The record of the estimate and its widths.
    """
    likelihood = _vecchia_likelihood(problem)
    _require_field_separated(likelihood, noise_calibration)

    if not isinstance(posterior, PosteriorSamples):
        raise TypeError("posterior must be PosteriorSamples.")

    if list(posterior.parameter_names) != list(problem.parameter_names):
        raise ValueError(
            "The posterior must hold the parameters of the problem in sampling "
            "order."
        )

    medians, deviations = _posterior_summaries(problem, posterior)
    estimate = maximum_likelihood_estimate(
        problem,
        medians,
        deviations,
        max_iterations=max_iterations,
    )
    contacts = prior_bound_contacts(problem, estimate.theta)
    widths = None

    if not contacts:
        widths = sky_field_widths(
            problem,
            estimate.theta,
            field,
            noise_calibration=noise_calibration,
            step=step,
        )

    names = tuple(problem.parameter_names)

    return SkyFieldUncertainty(
        status="at_prior_bound" if contacts else "computed",
        estimate=estimate,
        posterior_medians=_named(names, medians),
        posterior_standard_deviations=_named(names, deviations),
        prior_bound_contacts=contacts,
        widths=widths,
        field=field,
        noise_estimator=str(noise_calibration.metadata["estimator"]),
    )


__all__ = [
    "JACOBIAN_RELATIVE_STEP",
    "MaximumLikelihoodEstimate",
    "PRIOR_BOUND_TOLERANCE",
    "SKY_FIELD_LENGTH_BOUNDS",
    "SKY_FIELD_MINIMUM_PAIRS",
    "SkyField",
    "SkyFieldUncertainty",
    "SkyFieldWidths",
    "estimate_sky_field",
    "expected_image_jacobian",
    "exponential_field_spectrum",
    "maximum_likelihood_estimate",
    "prior_bound_contacts",
    "sky_field_uncertainty",
    "sky_field_widths",
]
