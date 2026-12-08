"""Ratio of the exact width of every parameter of a fit to its reported width.

The likelihood of a real image is the correlated Gaussian of the noise model,
of covariance ``C = S R S``: ``S`` the marginal scale of every valid pixel and
``R`` the correlation of the sky, the kernel of the likelihood up to lag 8.
The likelihood evaluates it through its nearest-neighbour factorization,
which replaces ``R`` by ``Q^-1``, with ``Q = T^T D^-1 T``, ``T = I - W``,
``W`` the weights of the factorization over the valid pixels in row-major
order and ``D`` its conditional variances. With ``J`` the Jacobian of the
expected image on the likelihood support, residual background included, and
``t = S^-1 J``, the factorized likelihood reports the covariance ``F^-1``,
``F = t^T Q t``. Under the exact correlation ``R`` its maximum-likelihood
estimate scatters with the sandwich covariance

``V = F^-1 M F^-1``, with ``M = u^T R u`` and ``u = Q t``.

The factor of a parameter is ``sqrt(V_kk / (F^-1)_kk)``: the ratio of its
true width, under the exact correlation of the likelihood's kernel, up to
lag 8, to the width that the factorized likelihood reports. Above 1 the
reported width is too narrow, below 1 too wide. The noise stage chooses the
order of the factorization on templates, whose factors do not bound those of
every direction of the parameters; this check, made after each fit on the
parameters of the fit, is the guard.

``Q`` is applied as the sky-field widths apply it,
``baymorph.analysis.sky_field._sandwich``: the same operator, the innovations
``t - W t``, divided by ``D``, then less ``W^T`` of the result, implemented
here. ``R u`` is ``u`` placed on the image, zero on the excluded pixels,
convolved with the kernel by Fourier transforms and read on the valid pixels,
as :func:`baymorph.preparation.noise.order_factors` does for the templates:
it does not depend on the factorization.

The check is the linear expansion of the widths about one point, the
posterior median (the sky-field widths expand about the maximum-likelihood
estimate instead). With an effective gain the scale ``S`` depends on the
source part of the model; the check takes ``S`` at the point and leaves out
the information that this dependence adds, the variance term
``tr(C^-1 dC/da C^-1 dC/db) / 2`` of the Fisher information of a Gaussian,
from ``F`` and from ``V`` alike. It measures the factorization against the
kernel of the likelihood only: neither the correlation beyond lag 8 nor the
error of the estimated kernel enters it. The widths of the fit are never
corrected by the factors.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.signal import fftconvolve
from scipy.sparse import csr_matrix

from baymorph.analysis.sky_field import (
    JACOBIAN_RELATIVE_STEP,
    PRIOR_BOUND_TOLERANCE,
    _sampled_parameters,
    expected_image_jacobian,
    prior_bound_contacts,
)
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.likelihood.vecchia_gaussian import (
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.results.samples import PosteriorSamples
from baymorph.stats.weighted import posterior_summary

FloatArray = NDArray[np.float64]

FACTORIZATION_CHECK_SCHEMA_VERSION = 1
"""Version of the record that :func:`factorization_check` returns."""

FACTORIZATION_CHECK_STATEMENT = (
    "Each factor is the ratio of the width of a parameter under the exact "
    "correlation of the likelihood's kernel, up to lag 8, to the width that the "
    "nearest-neighbour factorization of the likelihood reports, from the "
    "sandwich covariance of the estimate expanded at the posterior median; the "
    "widths of the fit are not corrected by these factors."
)
"""The statement of every record of :func:`factorization_check`."""

FACTORIZATION_CHECK_STATUSES = ("computed", "at_prior_bound", "not_computed")
"""The states of a record of :func:`factorization_check`."""


class FactorizationWidthsError(ValueError):
    """The factors are undefined at the point, a condition of the data.

    Raised only when the curvature ``F`` of the factorized likelihood or the
    covariance ``M`` of its score under the exact correlation of the
    likelihood's kernel is not finite, when ``F`` is not positive definite,
    so that the expected image does not constrain every parameter on the
    likelihood support, or when the covariances are not finite with a
    positive diagonal.
    """


@dataclass(frozen=True)
class FactorizationWidths:
    """The reported and the true widths of the parameters at one point.

    Attributes
    ----------
    parameter_names : tuple of str
        Names of the parameters, in sampling order.
    theta : ndarray
        The point of the expansion, in sampling order.
    reported_covariance : ndarray
        ``F^-1``, the covariance that the factorized likelihood reports.
    true_covariance : ndarray
        ``F^-1 M F^-1``, the covariance of the estimate under the exact
        correlation of the likelihood's kernel, up to lag 8.
    factors : ndarray
        The ratio of the true width of each parameter to its reported width,
        in sampling order.
    max_neighbors : int
        The order of the factorization.
    valid_pixels : int
        Pixels of the likelihood support.
    step : float
        Relative step of the Jacobian.
    """

    parameter_names: tuple[str, ...]
    theta: FloatArray
    reported_covariance: FloatArray
    true_covariance: FloatArray
    factors: FloatArray
    max_neighbors: int
    valid_pixels: int
    step: float

    @property
    def reported_widths(self) -> dict[str, float]:
        """Return the widths that the factorized likelihood reports, by name."""
        return _by_name(
            self.parameter_names, np.sqrt(np.diag(self.reported_covariance))
        )

    @property
    def true_widths(self) -> dict[str, float]:
        """Return the widths under the exact correlation of the kernel, by name."""
        return _by_name(self.parameter_names, np.sqrt(np.diag(self.true_covariance)))

    def as_dict(self) -> dict[str, Any]:
        """Return the widths as a JSON-compatible mapping."""
        return {
            "point": _by_name(self.parameter_names, self.theta),
            "factors": _by_name(self.parameter_names, self.factors),
            "reported_widths": self.reported_widths,
            "true_widths": self.true_widths,
            "reported_covariance": self.reported_covariance.tolist(),
            "true_covariance": self.true_covariance.tolist(),
            "max_neighbors": int(self.max_neighbors),
            "valid_pixels": int(self.valid_pixels),
            "jacobian_relative_step": float(self.step),
        }


def _by_name(names: Sequence[str], values: NDArray[np.floating]) -> dict[str, float]:
    return {name: float(value) for name, value in zip(names, values, strict=True)}


def _factorized_likelihood(
    problem: Any,
) -> VecchiaCorrelatedGaussianImageLikelihood:
    """Return the likelihood of a single-image problem of the noise model."""
    if not isinstance(problem, ImageInferenceProblem):
        raise TypeError(
            "The factorization check is defined for the fit of one image, an "
            "ImageInferenceProblem."
        )

    likelihood = problem.likelihood

    if not isinstance(likelihood, VecchiaCorrelatedGaussianImageLikelihood):
        raise TypeError(
            "The factorization check needs the correlated Gaussian likelihood "
            "with its nearest-neighbour factorization."
        )

    return likelihood


def _information(
    likelihood: VecchiaCorrelatedGaussianImageLikelihood,
    columns: Sequence[FloatArray],
    source: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Return ``F = t^T Q t`` and ``M = u^T R u``, ``u = Q t``.

    ``t`` holds the columns of the Jacobian on the valid pixels divided by the
    marginal scale of ``source``. ``Q`` is applied through the factorization
    of the likelihood, and ``R`` by a convolution of the image with its
    kernel.
    """
    factorization = likelihood.factorization
    count = factorization.n_valid_pixels
    weights = csr_matrix(
        (
            factorization.weights,
            factorization.neighbor_indices,
            factorization.neighbor_indptr,
        ),
        shape=(count, count),
    )
    transposed = weights.T.tocsr()
    conditional = factorization.conditional_variances
    scale = likelihood.marginal_scale(source)
    shape = likelihood.image_shape
    valid = (
        np.ones(shape, dtype=bool)
        if likelihood.mask is None
        else ~np.asarray(likelihood.mask, dtype=bool)
    )
    kernel = np.asarray(likelihood.correlation_kernel, dtype=float)
    whitened = []
    responses = []
    correlated = []

    for column in columns:
        standardized = likelihood.prepare_model(column) / scale
        innovations = standardized - weights @ standardized
        whitened.append(innovations / np.sqrt(conditional))
        scaled = innovations / conditional
        response = scaled - transposed @ scaled
        placed = np.zeros(shape)
        placed[valid] = response
        responses.append(response)
        correlated.append(fftconvolve(placed, kernel, mode="same")[valid])

    whitened_matrix = np.stack(whitened, axis=1)
    fisher = whitened_matrix.T @ whitened_matrix
    middle = np.stack(responses, axis=1).T @ np.stack(correlated, axis=1)

    return fisher, 0.5 * (middle + middle.T)


def _covariances(
    fisher: FloatArray, middle: FloatArray, names: Sequence[str]
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return ``F^-1``, ``F^-1 M F^-1`` and the factors.

    ``F`` is first scaled to a unit diagonal, which changes neither the
    factors nor the covariances, and inverted through its Cholesky factor.

    Raises
    ------
    FactorizationWidthsError
        If ``F`` or ``M`` is not finite, ``F`` is not positive definite, or
        a covariance is not finite with a positive diagonal.
    """
    if not (np.all(np.isfinite(fisher)) and np.all(np.isfinite(middle))):
        raise FactorizationWidthsError(
            "The curvature of the factorized likelihood, or the covariance of "
            "its score under the exact correlation of the likelihood's kernel, is "
            "not finite at this point."
        )

    diagonal = np.diag(fisher)
    flat = [name for name, value in zip(names, diagonal, strict=True) if value <= 0.0]

    if flat:
        raise FactorizationWidthsError(
            f"The expected image does not change with {flat} on the likelihood "
            "support at this point, so the curvature of the factorized "
            "likelihood is not positive definite and their widths are undefined."
        )

    unit = 1.0 / np.sqrt(diagonal)

    try:
        factor = cho_factor(
            unit[:, None] * fisher * unit[None, :], lower=True, check_finite=False
        )
    except np.linalg.LinAlgError as error:
        raise FactorizationWidthsError(
            "The curvature of the factorized likelihood is not positive definite "
            "at this point: the expected image does not constrain every "
            "parameter on the likelihood support, so their widths are undefined."
        ) from error

    reported = cho_solve(factor, np.eye(diagonal.size), check_finite=False)
    reported = 0.5 * (reported + reported.T)
    true = reported @ (unit[:, None] * middle * unit[None, :]) @ reported
    true = 0.5 * (true + true.T)
    reported_diagonal = np.diag(reported)
    true_diagonal = np.diag(true)

    if not (
        np.all(np.isfinite(reported))
        and np.all(np.isfinite(true))
        and np.all(reported_diagonal > 0.0)
        and np.all(true_diagonal > 0.0)
    ):
        raise FactorizationWidthsError(
            "The reported or the true covariance of the parameters is not finite "
            "with a positive diagonal at this point."
        )

    factors = np.sqrt(true_diagonal / reported_diagonal)

    return (
        unit[:, None] * reported * unit[None, :],
        unit[:, None] * true * unit[None, :],
        factors,
    )


def factorization_widths(
    problem: ImageInferenceProblem,
    theta: NDArray[np.floating],
    *,
    step: float = JACOBIAN_RELATIVE_STEP,
) -> FactorizationWidths:
    """Return the reported and the true widths of the parameters at a point.

    The factor of a parameter is the ratio of its true width, under the exact
    correlation of the likelihood kernel up to lag 8, to the width that the
    factorized likelihood reports: ``sqrt(V_kk / (F^-1)_kk)``, with ``F`` and
    ``V`` as the module states them, from the central differences of the
    expected image at ``theta`` and the marginal scale of its source part
    there. The variance term of the source variance is left out of ``F`` and
    of ``V``. ``Q`` is the operator of
    ``baymorph.analysis.sky_field._sandwich``, implemented here.

    Parameters
    ----------
    problem : ImageInferenceProblem
        The problem of the fit, whose likelihood is the correlated Gaussian
        with its nearest-neighbour factorization.
    theta : ndarray
        The point, one value per sampled parameter, in sampling order.
    step : float, default=JACOBIAN_RELATIVE_STEP
        Relative step of the central differences of the expected image.

    Returns
    -------
    FactorizationWidths
        The two covariances and the factors.

    Raises
    ------
    TypeError
        If the problem is not an ``ImageInferenceProblem`` with that
        likelihood, or the step is not a real number.
    ValueError
        If ``theta`` does not hold one finite value per parameter or the step
        is not finite and positive.
    FactorizationWidthsError
        If the curvature of the factorized likelihood is not finite or not
        positive definite at ``theta``, or a covariance is not finite with a
        positive diagonal: a condition of the data.
    """
    likelihood = _factorized_likelihood(problem)
    values = np.asarray(theta, dtype=float)

    if values.shape != (problem.ndim,) or not np.all(np.isfinite(values)):
        raise ValueError(
            "The point must hold one finite value per parameter, in sampling "
            "order."
        )

    step = _checked_step(step)
    names = tuple(problem.parameter_names)
    columns = expected_image_jacobian(problem, values, step=step)
    _, source = problem.render_prediction(values)
    fisher, middle = _information(likelihood, columns, source)
    reported, true, factors = _covariances(fisher, middle, names)

    return FactorizationWidths(
        parameter_names=names,
        theta=values.copy(),
        reported_covariance=reported,
        true_covariance=true,
        factors=factors,
        max_neighbors=int(likelihood.factorization.max_neighbors),
        valid_pixels=int(likelihood.n_valid_pixels),
        step=float(step),
    )


def _checked_step(step: Any) -> float:
    """Return the relative step of the Jacobian, finite and positive."""
    if isinstance(step, bool) or not isinstance(step, Real):
        raise TypeError(f"The step must be a real number; got {step!r}.")

    if not (math.isfinite(float(step)) and float(step) > 0.0):
        raise ValueError(f"The step must be finite and positive; got {step!r}.")

    return float(step)


def _checked_tolerance(tolerance: Any) -> float:
    """Return the tolerance of the factors, a finite real of at least 1."""
    if isinstance(tolerance, bool) or not isinstance(tolerance, Real):
        raise TypeError(
            f"The tolerance of the factors must be a real number; got {tolerance!r}."
        )

    value = float(tolerance)

    if not (math.isfinite(value) and value >= 1.0):
        raise ValueError(
            "The factors are checked within [1 / tolerance, tolerance], so the "
            f"tolerance must be finite and at least 1; got {tolerance!r}."
        )

    return value


def _posterior_medians(
    problem: ImageInferenceProblem, posterior: PosteriorSamples
) -> FloatArray:
    """Return the weighted posterior medians, in sampling order.

    A periodic parameter takes the median of the branch of its posterior, in
    its prior range, as :func:`baymorph.stats.weighted.posterior_summary`
    gives it.
    """
    parameters = _sampled_parameters(problem)
    cyclic = set(problem.cyclic_coordinates)
    weights = np.asarray(posterior.weights, dtype=float)
    medians = np.empty(len(parameters))

    for index, parameter in enumerate(parameters):
        values = np.asarray(posterior.samples[:, index], dtype=float)

        if index in cyclic:
            summary = posterior_summary(
                values,
                weights,
                period=float(parameter.period),
                lower=float(parameter.prior.lower),
            )
        else:
            summary = posterior_summary(values, weights)

        medians[index] = float(summary["median"])

    return medians


def factorization_check(
    problem: ImageInferenceProblem,
    posterior: PosteriorSamples,
    *,
    tolerance: float,
    step: float = JACOBIAN_RELATIVE_STEP,
) -> dict[str, Any]:
    """Return the record of the factorization check of a fit.

    The factors of :func:`factorization_widths` are computed at the posterior
    median, a periodic parameter on the branch of its posterior. A median on
    a bound of its prior, as
    :func:`~baymorph.analysis.sky_field.prior_bound_contacts` finds it, has no
    linear expansion: the record then has the status ``"at_prior_bound"`` and
    lists the contacts, without factors. A median at which the factors are
    undefined, a :class:`FactorizationWidthsError`, gives the status
    ``"not_computed"`` with its reason. Any other error propagates.

    Parameters
    ----------
    problem : ImageInferenceProblem
        The problem of the fit, whose likelihood is the correlated Gaussian
        with its nearest-neighbour factorization.
    posterior : PosteriorSamples
        The weighted posterior of the fit, with the parameters of the problem
        in sampling order.
    tolerance : float
        The factors outside ``[1 / tolerance, tolerance]`` are listed under
        ``outside``; at least 1.
    step : float, default=JACOBIAN_RELATIVE_STEP
        Relative step of the Jacobian.

    Returns
    -------
    dict
        A JSON-compatible record: ``status``, one of
        :data:`FACTORIZATION_CHECK_STATUSES`; ``statement``; ``point``, the
        kind of point and its values by name; ``tolerance``; the order of the
        factorization, ``max_neighbors``; ``valid_pixels``;
        ``jacobian_relative_step``; ``factors``, ``reported_widths`` and
        ``true_widths`` by name, None unless computed; ``outside``, the names
        whose factor lies outside the tolerance; ``prior_bound_tolerance``
        and ``prior_bound_contacts``; and ``reason``, None unless not
        computed.

    Raises
    ------
    TypeError
        If the problem or the posterior is not of its type, or the tolerance
        or the step is not a real number.
    ValueError
        If the tolerance is not finite and at least 1, the step is not finite
        and positive, or the posterior does not hold the parameters of the
        problem in sampling order.
    """
    likelihood = _factorized_likelihood(problem)
    limit = _checked_tolerance(tolerance)
    step = _checked_step(step)

    if not isinstance(posterior, PosteriorSamples):
        raise TypeError("posterior must be PosteriorSamples.")

    names = tuple(problem.parameter_names)

    if tuple(posterior.parameter_names) != names:
        raise ValueError(
            "The posterior must hold the parameters of the problem in sampling "
            "order."
        )

    medians = _posterior_medians(problem, posterior)
    contacts = prior_bound_contacts(problem, medians)
    record: dict[str, Any] = {
        "schema_version": FACTORIZATION_CHECK_SCHEMA_VERSION,
        "status": "computed",
        "statement": FACTORIZATION_CHECK_STATEMENT,
        "point": {"kind": "posterior_median", "values": _by_name(names, medians)},
        "tolerance": limit,
        "max_neighbors": int(likelihood.factorization.max_neighbors),
        "valid_pixels": int(likelihood.n_valid_pixels),
        "jacobian_relative_step": float(step),
        "factors": None,
        "reported_widths": None,
        "true_widths": None,
        "outside": [],
        "prior_bound_tolerance": float(PRIOR_BOUND_TOLERANCE),
        "prior_bound_contacts": {
            name: {
                "side": str(contact["side"]),
                "unit_position": float(contact["unit_position"]),
            }
            for name, contact in contacts.items()
        },
        "reason": None,
    }

    if contacts:
        record["status"] = "at_prior_bound"

        return record

    try:
        widths = factorization_widths(problem, medians, step=step)
    except FactorizationWidthsError as error:
        record["status"] = "not_computed"
        record["reason"] = str(error)

        return record

    factors = _by_name(names, widths.factors)
    record["factors"] = factors
    record["reported_widths"] = widths.reported_widths
    record["true_widths"] = widths.true_widths
    record["outside"] = [
        name
        for name, factor in factors.items()
        if not 1.0 / limit <= factor <= limit
    ]

    return record


__all__ = [
    "FACTORIZATION_CHECK_SCHEMA_VERSION",
    "FACTORIZATION_CHECK_STATEMENT",
    "FACTORIZATION_CHECK_STATUSES",
    "FactorizationWidths",
    "FactorizationWidthsError",
    "factorization_check",
    "factorization_widths",
]
