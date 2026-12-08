"""Tests of the ratio of the exact width of every parameter to its reported width.

The covariances and the factors of
:mod:`baymorph.analysis.factorization_widths` are checked against a dense
computation on a small domain, equal to 1 where the factorization is exact,
and against the widths of fast fits of one image at two orders of the
factorization. The record of a fit is checked at a bound of the prior, where
the factors are undefined, for a periodic parameter, and as JSON.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.signal import convolve2d

from baymorph.analysis.factorization_widths import (
    FACTORIZATION_CHECK_STATEMENT,
    FactorizationWidths,
    FactorizationWidthsError,
    factorization_check,
    factorization_widths,
)
from baymorph.analysis.sky_field import JACOBIAN_RELATIVE_STEP, expected_image_jacobian
from baymorph.core.effective_gain import EffectiveGain
from baymorph.fitting import make_sampler
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.fitting.model_factories import ObservedModelFactory
from baymorph.fitting.parameters import Parameter, ParameterSet
from baymorph.likelihood.vecchia_gaussian import (
    VecchiaCorrelatedGaussianImageLikelihood,
    build_vecchia_factorization,
)
from baymorph.pipeline import real_fit
from baymorph.pipeline.vecchia_factorization import DEFAULT_MIN_CONDITIONAL_VARIANCE
from baymorph.results.samples import PosteriorSamples
from baymorph.simulation.psf import GaussianPSF
from baymorph.stats.weighted import periodic_branch_values

DENSE_TOLERANCE = 1.0e-10
"""Largest relative difference between the module and the dense computation,
for the factors and for both covariances, a covariance entry relative to the
square root of the product of its two diagonal entries. The two computations
reach ``F`` and ``M`` through different sums, sparse against dense products
and Fourier transforms against a dense product, and invert ``F`` along
different routes. To first order the innovations ``t - W t`` carry about
``c_e`` times the machine epsilon, 2.2e-16, with ``c_e`` the norm of
``|t| + |W| |t|`` over that of ``t - W t`` (weighted by ``D^-1``), the
precision step ``u = D^-1 e - W^T D^-1 e`` about ``c_u`` times it (its
bound over its value, in the norm of ``R``), the products ``u^T R u`` about
``c_M = |u_a|^T |R| |u_b| / sqrt(M_aa M_bb)`` times it, and the inversion
of ``F``, scaled to a unit diagonal, multiplies the errors of ``F`` and
``M`` by at most its condition number ``kappa``. On the four cases of the
test ``c_e`` reaches 206, ``c_u`` 192.5, ``c_M`` 120 and ``kappa`` 132.5,
all on the band-limited kernel without the source variance: a bound of
``eps kappa (2 c_e + 2 c_u + c_M)`` = 2.7e-11. The tolerance is twice the
bound, rounded up. Measured, the two computations differ by at most 3.9e-14,
and by at most 2.2e-13 when the pixels of the dense computation are taken
in 200 random orders per case and ``F`` is inverted by a solve in half of
them. Of the errors of the computation tried on the band-limited kernel
with the source variance, ``W`` in place of ``W^T`` in the precision step
moves every factor by at least 1.3e-3 and the scale left out by at least
4.6e-3; the kernel read transposed moves every factor of the anisotropic
kernel by at least 8.0e-3."""

WHITE_TOLERANCE = 1.0e-12
"""Largest difference of a factor from 1 under a white kernel. The weights of
the factorization are then exactly zero and its conditional variances 1, so
``u = t`` and ``M`` differs from ``F`` only by the rounding of the Fourier
convolution with a unit kernel, a few times the machine epsilon relative to
the diagonal of ``F``, which the inversion multiplies by at most the
condition number of ``F`` scaled to a unit diagonal, 1.5e2 here: about
1e-13. Measured, at most 2.0e-15."""

EXACT_TOLERANCE = 1.0e-10
"""Largest difference of a factor from 1 when every valid pixel conditions
on all the earlier ones, so that ``Q = R^-1`` and ``M = F``. The
factorization then solves systems of the correlation of up to 255 pixels,
whose rounding leaves ``Q R`` off the identity by about the condition number
of ``R`` times the machine epsilon, at most 6.5e4 for the band-limited kernel
of width 0.85 px on these domains: 1.4e-11. The rounding of the check itself
adds ``eps kappa (2 c_e + 2 c_u + c_M)``, as :data:`DENSE_TOLERANCE`
defines it, at most 1.9e-11. The tolerance is twice their sum, rounded up.
Measured, at most 1.6e-14."""

FIT_TOLERANCE = 0.01
"""Largest relative difference between the ratio of the posterior standard
deviations of two fast fits, at 48 and at 24 neighbours, and the ratio of
the widths that the factorization reports at the two orders, for every
parameter. Measured on the image of
:func:`test_the_reported_widths_follow_fast_fits_at_two_orders` with the
data seeds 1 to 4 and the fit seeds 7, 11 and 13, twelve pairs of fits: at
most 6.3e-3, on the background, and 2.9e-3 for the seeds of the test. The
tolerance is 1.6 times the largest. In every fit the Pareto shape of the
first draws stayed below zero, so neither order adapted its draws and the
two fits drew the same numbers."""

TRUTH = {
    "flux": 400.0,
    "re": 2.5,
    "n": 1.5,
    "q": 0.7,
    "theta": 0.4,
    "x0": 9.6,
    "y0": 10.3,
    "background_level": 0.3,
}
"""The point of the small problems, at which the factors are computed."""

BOUNDS = {
    "flux": (10.0, 1.0e4),
    "re": (0.5, 8.0),
    "n": (0.5, 6.0),
    "q": (0.2, 1.0),
    "theta": (-np.pi / 2, np.pi / 2),
    "x0": (6.0, 14.0),
    "y0": (6.0, 14.0),
    "background_level": (-5.0, 5.0),
}
"""The uniform priors of the small problems."""

SKY_SCALE = 1.0
"""The marginal scale of the sky of the small problems."""

GAIN = 4.0
"""The effective gain of the small problems with the source variance."""

ANISOTROPIC_WEIGHTS = np.array(
    [[0.02, 0.05, 0.02], [0.15, 0.44, 0.15], [0.02, 0.05, 0.02]]
)
"""The weights of a resampling wider along x, the columns, than along y."""


def _band_limited_kernel(sigma: float) -> np.ndarray:
    """Return the correlation kernel, 17 x 17, of a resampling by a 9 x 9
    Gaussian of width ``sigma`` pixels: its autocorrelation, bitwise
    symmetric, with an exactly unit centre."""
    rows, columns = np.mgrid[-4:5, -4:5]
    weights = np.exp(-0.5 * (columns * columns + rows * rows) / sigma**2)
    kernel = convolve2d(weights, weights[::-1, ::-1])
    kernel = 0.5 * (kernel + kernel[::-1, ::-1])
    kernel = 0.5 * (kernel + kernel.T)

    return kernel / kernel[8, 8]


def _resampling_kernel(weights: np.ndarray) -> np.ndarray:
    """Return the correlation kernel, 17 x 17, of a resampling by 3 x 3
    weights: their autocorrelation, bitwise symmetric, with an exactly unit
    centre."""
    kernel = np.zeros((17, 17))
    kernel[6:11, 6:11] = convolve2d(weights, weights[::-1, ::-1])
    kernel = 0.5 * (kernel + kernel[::-1, ::-1])

    return kernel / kernel[8, 8]


def _white_kernel() -> np.ndarray:
    """Return the kernel of uncorrelated noise, 17 x 17."""
    kernel = np.zeros((17, 17))
    kernel[8, 8] = 1.0

    return kernel


def _domain_with_holes() -> np.ndarray:
    """Return a mask of 20 x 20 pixels with a few excluded: a block, a piece of
    a row and two single pixels; 388 valid pixels."""
    mask = np.zeros((20, 20), dtype=bool)
    mask[4:6, 12:15] = True
    mask[11, 0:4] = True
    mask[15, 7] = True
    mask[2, 18] = True

    return mask


def _problem(
    kernel: np.ndarray,
    mask: np.ndarray,
    *,
    gain: float | None,
    neighbors: int = 24,
    truth: dict | None = None,
    bounds: dict | None = None,
) -> tuple[ImageInferenceProblem, np.ndarray]:
    """Return a single Sérsic problem with a constant background and its point."""
    truth = dict(TRUTH if truth is None else truth)
    bounds = dict(BOUNDS if bounds is None else bounds)
    factory = ObservedModelFactory(
        "single_sersic", background_model="constant", psf=GaussianPSF(fwhm=2.5)
    )
    names = list(factory.parameter_names)
    model, _ = factory(**truth).render_prediction(mask.shape)
    data = model + SKY_SCALE * np.random.default_rng(3).standard_normal(mask.shape)
    likelihood = VecchiaCorrelatedGaussianImageLikelihood(
        data,
        np.full(mask.shape, SKY_SCALE),
        kernel,
        mask,
        max_neighbors=neighbors,
        include_normalization=True,
        effective_gain=gain,
    )
    parameters = ParameterSet(
        [
            Parameter(name, *bounds[name], period=np.pi if name == "theta" else None)
            for name in names
        ]
    )
    problem = ImageInferenceProblem(
        model_factory=factory, parameters=parameters, likelihood=likelihood
    )

    return problem, np.array([truth[name] for name in names])


def _dense(
    problem: ImageInferenceProblem, theta: np.ndarray, gain: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``F^-1``, ``F^-1 M F^-1`` and the factors from dense matrices.

    ``W`` is filled row by row from the arrays of the factorization and applied
    in turn with ``D^-1`` and ``W^T``, never forming the precision; ``R`` holds
    the kernel at every pair of valid pixels, read ``[dy, dx]``; the scale is
    computed here from the source part of the model, the sky scale and the
    gain; ``F`` is inverted by ``numpy.linalg.inv``. The Jacobian is the one
    the module uses.
    """
    likelihood = problem.likelihood
    factorization = likelihood.factorization
    kernel = np.asarray(likelihood.correlation_kernel)
    valid = ~np.asarray(likelihood.mask)
    rows, columns = np.nonzero(valid)
    size = rows.size
    half = kernel.shape[0] // 2
    dy = rows[:, None] - rows[None, :]
    dx = columns[:, None] - columns[None, :]
    near = (np.abs(dy) <= half) & (np.abs(dx) <= half)
    correlation = np.zeros((size, size))
    correlation[near] = kernel[dy[near] + half, dx[near] + half]
    weights = np.zeros((size, size))
    indptr = factorization.neighbor_indptr

    for row in range(size):
        for link in range(indptr[row], indptr[row + 1]):
            weights[row, factorization.neighbor_indices[link]] = (
                factorization.weights[link]
            )

    step = np.eye(size) - weights
    variances = factorization.conditional_variances
    jacobian = np.stack(
        [column[valid] for column in expected_image_jacobian(problem, theta)], axis=1
    )
    _, source = problem.render_prediction(theta)
    variance = np.full(size, SKY_SCALE**2)

    if gain is not None:
        variance = variance + np.clip(source[valid], 0.0, None) / gain

    standardized = jacobian / np.sqrt(variance)[:, None]
    innovations = step @ standardized
    scaled = innovations / variances[:, None]
    response = step.T @ scaled
    reported = np.linalg.inv(innovations.T @ scaled)
    true = reported @ (response.T @ correlation @ response) @ reported

    return reported, true, np.sqrt(np.diag(true) / np.diag(reported))


def _relative(computed: np.ndarray, reference: np.ndarray) -> float:
    """Return the largest difference of two covariances, each entry relative to
    the square root of the product of the two diagonal entries of the
    reference."""
    diagonal = np.diag(reference)

    return float(
        np.max(np.abs(computed - reference) / np.sqrt(np.outer(diagonal, diagonal)))
    )


# --- The computation ----------------------------------------------------------


def test_the_factors_and_the_covariances_equal_their_dense_computation():
    # Independent answer: dense matrices of W, D and R, a scale computed from
    # the source part of the model, and a dense inverse of F, at 24
    # neighbours on 388 valid pixels, for a band-limited kernel of width 1 px
    # and an anisotropic resampling kernel, each without and with the source
    # variance. The factorization at 24 is far from exact on the first, whose
    # factors lie in [1.09, 1.28] here, and the second tells the two axes of
    # the kernel apart. Tolerance: DENSE_TOLERANCE.
    mask = _domain_with_holes()

    for kernel in (_band_limited_kernel(1.0), _resampling_kernel(ANISOTROPIC_WEIGHTS)):
        for gain in (None, GAIN):
            problem, theta = _problem(kernel, mask, gain=gain)
            widths = factorization_widths(problem, theta)
            reported, true, factors = _dense(problem, theta, gain)

            assert isinstance(widths, FactorizationWidths)
            assert widths.parameter_names == tuple(problem.parameter_names)
            assert widths.valid_pixels == int(np.count_nonzero(~mask)) == 388
            assert widths.max_neighbors == 24
            assert widths.step == JACOBIAN_RELATIVE_STEP
            assert np.array_equal(widths.theta, theta)
            assert _relative(widths.reported_covariance, reported) <= DENSE_TOLERANCE
            assert _relative(widths.true_covariance, true) <= DENSE_TOLERANCE
            np.testing.assert_allclose(widths.factors, factors, rtol=DENSE_TOLERANCE)


def test_the_factors_are_one_where_the_factorization_is_exact():
    # Independent answer: 1, the factor of a factorization that is exact.
    # Under a white kernel the weights are exactly zero and the conditional
    # variances 1. When every valid pixel conditions on all the earlier ones,
    # here with 255 neighbours, the most that build_vecchia_factorization
    # accepts, on 256 and on 247 valid pixels, the factorization is exact for
    # a band-limited kernel of width 0.85 px, whose factors at 24 neighbours
    # on the same domains depart from 1 by more than 1e-2. Tolerances:
    # WHITE_TOLERANCE and EXACT_TOLERANCE.
    white = _white_kernel()

    for gain in (None, GAIN):
        problem, theta = _problem(white, _domain_with_holes(), gain=gain)
        factorization = problem.likelihood.factorization

        assert np.all(factorization.weights == 0.0)
        assert np.all(factorization.conditional_variances == 1.0)
        assert np.max(
            np.abs(factorization_widths(problem, theta).factors - 1.0)
        ) <= WHITE_TOLERANCE

    kernel = _band_limited_kernel(0.85)
    holes = np.zeros((16, 16), dtype=bool)
    holes[3:5, 9:12] = True
    holes[10, 0:2] = True
    holes[13, 6] = True
    truth = dict(TRUTH, x0=7.6, y0=8.3, re=2.0)
    bounds = dict(BOUNDS, x0=(4.0, 12.0), y0=(4.0, 12.0))

    for mask in (np.zeros((16, 16), dtype=bool), holes):
        count = int(np.count_nonzero(~mask))

        assert count in (256, 247)

        for gain in (None, GAIN):
            exact, theta = _problem(
                kernel, mask, gain=gain, neighbors=255, truth=truth, bounds=bounds
            )
            counts = np.diff(exact.likelihood.factorization.neighbor_indptr)
            inexact, _ = _problem(kernel, mask, gain=gain, truth=truth, bounds=bounds)

            assert np.array_equal(counts, np.arange(count))
            assert np.max(
                np.abs(factorization_widths(exact, theta).factors - 1.0)
            ) <= EXACT_TOLERANCE
            assert np.max(
                np.abs(factorization_widths(inexact, theta).factors - 1.0)
            ) > 1.0e-2


# --- Fast fits at two orders ----------------------------------------------------

FIT_SHAPE = (40, 40)
"""Shape of the image of the fast fits."""

FIT_KERNEL_WIDTH = 0.75
"""Width, in pixels, of the Gaussian whose resampling gives the kernel of the
fast fits."""


def _weighted_deviations(result, problem) -> np.ndarray:
    """Return the posterior standard deviations of a fit, in sampling order, a
    periodic parameter on the branch of its median."""
    posterior = result.posterior
    weights = posterior.weights
    deviations = []

    for index, parameter in enumerate(problem.parameters.parameters):
        values = posterior.samples[:, index]

        if index in problem.cyclic_coordinates:
            values = periodic_branch_values(
                values,
                weights,
                period=float(parameter.period),
                lower=float(parameter.prior.lower),
            )

        mean = np.sum(weights * values)
        deviations.append(np.sqrt(np.sum(weights * (values - mean) ** 2)))

    return np.array(deviations)


def test_the_reported_widths_follow_fast_fits_at_two_orders():
    # The fit at each order reports the width of the factorized likelihood at
    # that order, so the ratio of the posterior standard deviations of two
    # fast fits, at 48 and at 24 neighbours, on the same image with the same
    # seed, follows the ratio of the widths that the factorization reports at
    # the two orders. The image: a single Sérsic of flux 3e4 and radius 3 px
    # with a constant background, on 40 x 40 pixels, under noise of unit scale
    # with exactly the correlation of the kernel, white noise convolved with
    # the Gaussian of width 0.75 px normalized to a unit sum of squares, on a
    # padded grid, then cropped. The priors are narrow, so that the optimizer
    # of the fast mode is short, yet their bounds lie more than 32 posterior
    # standard deviations from the posterior median, so that the posterior is
    # close to its Laplace approximation; the fast mode then draws the same
    # numbers at both orders, and most of its Monte Carlo error cancels in the
    # ratio. The reported widths are taken at a common point, the posterior
    # median of the fit at 24. Tolerance: FIT_TOLERANCE. The factors at 24
    # reach 1.044 here, more than four times the tolerance from 1, and the
    # reported widths change between the orders by up to 6.6 per cent, so the
    # test tells an error of the reported widths apart.
    rows, columns = np.mgrid[-4:5, -4:5]
    gaussian = np.exp(
        -0.5 * (columns * columns + rows * rows) / FIT_KERNEL_WIDTH**2
    )
    kernel = _band_limited_kernel(FIT_KERNEL_WIDTH)
    target = ((FIT_SHAPE[1] - 1) / 2 + 0.3, (FIT_SHAPE[0] - 1) / 2 - 0.2)
    truth = {
        "flux": 3.0e4,
        "re": 3.0,
        "n": 1.5,
        "q": 0.7,
        "theta": 0.4,
        "x0": target[0] + 0.1,
        "y0": target[1] - 0.15,
        "background_level": 0.2,
    }
    priors = {
        "single_sersic": {
            "flux": {"type": "log_uniform", "lower": 2.0e4, "upper": 4.5e4},
            "re": {"type": "log_uniform", "lower": 2.0, "upper": 4.5},
            "n": {"type": "uniform", "lower": 1.0, "upper": 2.0},
            "q": {"type": "uniform", "lower": 0.55, "upper": 0.85},
            "theta": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
            "x0": {
                "type": "uniform",
                "lower": -0.5,
                "upper": 0.5,
                "relative_to": "target_x",
            },
            "y0": {
                "type": "uniform",
                "lower": -0.5,
                "upper": 0.5,
                "relative_to": "target_y",
            },
        }
    }
    background = {
        "model": "constant",
        "priors": {
            "background_level": {"type": "uniform", "lower": -2.3, "upper": 2.7}
        },
    }
    _, parameters = real_fit._build_parameter_set(
        "single_sersic",
        prior_cfg=priors,
        background_cfg=background,
        references={"target_x": target[0], "target_y": target[1]},
    )
    factory = real_fit._make_model_factory(
        "single_sersic", GaussianPSF(fwhm=2.5), background_cfg=background
    )
    model, _ = factory(**truth).render_prediction(FIT_SHAPE)
    white = np.random.default_rng(1).standard_normal(
        (FIT_SHAPE[0] + 16, FIT_SHAPE[1] + 16)
    )
    noise = convolve2d(
        white, gaussian / np.sqrt(np.sum(gaussian**2)), mode="same"
    )[8:-8, 8:-8]
    data = model + noise
    mask = np.zeros(FIT_SHAPE, dtype=bool)
    problems = {}
    results = {}

    for order in (24, 48):
        problems[order] = real_fit._build_image_inference_problem(
            model_factory=factory,
            model_name="single_sersic",
            parameters=parameters,
            likelihood_cfg={
                "type": "correlated_gaussian",
                "include_normalization": True,
                "effective_gain": {"source": "absent"},
                "factorization": {"type": "nearest_neighbor", "max_neighbors": order},
            },
            data_fit=data,
            noise_fit=np.ones(FIT_SHAPE),
            mask_fit=mask,
            correlation_kernel_fit=kernel,
            vecchia_factorization=build_vecchia_factorization(
                mask,
                kernel,
                max_neighbors=order,
                min_conditional_variance=DEFAULT_MIN_CONDITIONAL_VARIANCE,
            ),
            effective_gain=EffectiveGain(
                source="absent", value=None, sky_level=None, sky_scale=1.0
            ),
        )
        backend = make_sampler(
            {
                "name": "fast",
                "seed": 7,
                "starts": 1,
                "scan": 16,
                "draws": 400,
                "execution": {"processes": 1, "progress": False},
            },
            problem=problems[order],
        )
        results[order] = backend.fit(progress_label=None)

    record = factorization_check(
        problems[24], results[24].posterior, tolerance=1.05
    )
    point = np.array(
        [record["point"]["values"][name] for name in problems[24].parameter_names]
    )
    at = {order: factorization_widths(problems[order], point) for order in (24, 48)}
    reported = np.sqrt(
        np.diag(at[48].reported_covariance) / np.diag(at[24].reported_covariance)
    )
    fitted = _weighted_deviations(results[48], problems[48]) / _weighted_deviations(
        results[24], problems[24]
    )

    assert record["status"] == "computed"
    assert record["factors"] == pytest.approx(
        dict(zip(problems[24].parameter_names, at[24].factors, strict=True)),
        rel=1e-12,
    )
    assert np.max(np.abs(fitted / reported - 1.0)) <= FIT_TOLERANCE
    assert np.max(np.abs(at[24].factors - 1.0)) > 4.0 * FIT_TOLERANCE
    assert np.max(np.abs(reported - 1.0)) > 6.0 * FIT_TOLERANCE


# --- The record of a fit ------------------------------------------------------------


def _posterior(problem, centre, widths, seed: int = 5) -> PosteriorSamples:
    """Return 2000 equally weighted Gaussian draws about ``centre``."""
    rng = np.random.default_rng(seed)
    draws = centre + widths * rng.standard_normal((2000, centre.size))

    return PosteriorSamples(
        samples=draws,
        weights=np.ones(len(draws)),
        parameter_names=list(problem.parameter_names),
    )


WIDTHS = np.array([8.0, 0.05, 0.05, 0.01, 0.02, 0.02, 0.02, 0.05])
"""Standard deviations of the drawn posteriors, in sampling order."""


def test_the_record_of_a_fit_is_json_and_lists_the_factors_outside():
    # The point of the record is the posterior median, here of equal weights,
    # numpy's median; its factors are those of factorization_widths there. A
    # tolerance between the smallest and the largest departure of the factors
    # from 1 leaves some inside and some outside, and the record lists exactly
    # the latter.
    problem, theta = _problem(
        _band_limited_kernel(1.0), _domain_with_holes(), gain=GAIN
    )
    posterior = _posterior(problem, theta, WIDTHS)
    names = list(problem.parameter_names)
    medians = np.median(posterior.samples, axis=0)
    first = factorization_check(problem, posterior, tolerance=1.05)
    point = np.array([first["point"]["values"][name] for name in names])
    widths = factorization_widths(problem, point)
    departure = np.abs(np.log(widths.factors))
    tolerance = float(np.exp(0.5 * (departure.min() + departure.max())))
    record = factorization_check(problem, posterior, tolerance=tolerance)
    outside = [
        name
        for name, factor in zip(names, widths.factors, strict=True)
        if not 1.0 / tolerance <= factor <= tolerance
    ]

    assert json.loads(json.dumps(record)) == record
    assert record["status"] == "computed"
    assert record["statement"] == FACTORIZATION_CHECK_STATEMENT
    assert record["point"]["kind"] == "posterior_median"
    assert record["point"]["values"] == pytest.approx(
        dict(zip(names, medians, strict=True)), rel=1e-12
    )
    assert record["factors"] == pytest.approx(
        dict(zip(names, widths.factors, strict=True)), rel=1e-12
    )
    assert record["reported_widths"] == pytest.approx(widths.reported_widths, rel=1e-12)
    assert record["true_widths"] == pytest.approx(widths.true_widths, rel=1e-12)
    assert 0 < len(outside) < len(names)
    assert record["outside"] == outside
    assert record["tolerance"] == tolerance
    assert record["max_neighbors"] == 24
    assert record["valid_pixels"] == 388
    assert record["jacobian_relative_step"] == JACOBIAN_RELATIVE_STEP
    assert record["prior_bound_contacts"] == {}
    assert record["reason"] is None
    assert json.loads(json.dumps(widths.as_dict()))["factors"] == pytest.approx(
        record["factors"], rel=1e-12
    )

    for name in names:
        assert record["factors"][name] == pytest.approx(
            record["true_widths"][name] / record["reported_widths"][name], rel=1e-12
        )


def test_a_periodic_parameter_takes_the_median_of_its_branch():
    # A posterior of theta about 1.55 rad, of width 0.05 rad, that crosses the
    # end of its range, pi / 2: the draws beyond it return to the range, near
    # -pi / 2, and the median of the branch is about 1.55, while the linear
    # median of the returned draws lies about one width lower, 1.50.
    truth = dict(TRUTH, theta=1.55)
    problem, theta = _problem(
        _band_limited_kernel(1.0), _domain_with_holes(), gain=None, truth=truth
    )
    widths = WIDTHS.copy()
    widths[4] = 0.05
    posterior = _posterior(problem, theta, widths)
    samples = posterior.samples.copy()
    samples[:, 4] = (samples[:, 4] + np.pi / 2) % np.pi - np.pi / 2
    wrapped = PosteriorSamples(
        samples=samples,
        weights=posterior.weights,
        parameter_names=posterior.parameter_names,
    )
    record = factorization_check(problem, wrapped, tolerance=1.05)

    assert np.any(samples[:, 4] < 0.0)
    assert abs(np.median(samples[:, 4]) - 1.55) > 0.03
    assert record["status"] == "computed"
    assert record["point"]["values"]["theta"] == pytest.approx(1.55, abs=0.01)


def test_a_posterior_median_on_a_prior_bound_has_no_factors():
    # A median of n within PRIOR_BOUND_TOLERANCE of its upper bound, on the
    # support of its prior: the record lists the contact and gives no factor.
    bounds = dict(BOUNDS, n=(0.5, 2.0))
    truth = dict(TRUTH, n=2.0 - 1.0e-4)
    problem, theta = _problem(
        _band_limited_kernel(1.0),
        _domain_with_holes(),
        gain=GAIN,
        truth=truth,
        bounds=bounds,
    )
    widths = WIDTHS.copy()
    widths[2] = 1.0e-6
    record = factorization_check(
        problem, _posterior(problem, theta, widths), tolerance=1.05
    )

    assert json.loads(json.dumps(record)) == record
    assert record["status"] == "at_prior_bound"
    assert list(record["prior_bound_contacts"]) == ["n"]
    assert record["prior_bound_contacts"]["n"]["side"] == "upper"
    assert record["factors"] is None
    assert record["reported_widths"] is None
    assert record["true_widths"] is None
    assert record["outside"] == []
    assert record["reason"] is None


class _IgnoringFactory:
    """The production factory of a single Sérsic with one more parameter,
    ``unused``, that it ignores."""

    def __init__(self) -> None:
        self.factory = ObservedModelFactory(
            "single_sersic", background_model="constant", psf=GaussianPSF(fwhm=2.5)
        )

    def __call__(self, *, unused: float, **values: float):
        return self.factory(**values)


def test_factors_that_the_image_cannot_define_are_not_computed():
    # A parameter that does not change the expected image leaves the
    # curvature of the factorized likelihood singular: the factors are
    # undefined, a condition of the data, and the record says why.
    problem, theta = _problem(
        _band_limited_kernel(1.0), _domain_with_holes(), gain=GAIN
    )
    parameters = ParameterSet(
        list(problem.parameters.parameters) + [Parameter("unused", 0.0, 1.0)]
    )
    ignoring = ImageInferenceProblem(
        model_factory=_IgnoringFactory(),
        parameters=parameters,
        likelihood=problem.likelihood,
    )
    point = np.append(theta, 0.5)

    with pytest.raises(FactorizationWidthsError, match=r"\['unused'\]"):
        factorization_widths(ignoring, point)

    record = factorization_check(
        ignoring, _posterior(ignoring, point, np.append(WIDTHS, 0.1)), tolerance=1.05
    )

    assert issubclass(FactorizationWidthsError, ValueError)
    assert json.loads(json.dumps(record)) == record
    assert record["status"] == "not_computed"
    assert "does not change with ['unused']" in record["reason"]
    assert record["factors"] is None
    assert record["outside"] == []


@pytest.mark.parametrize(
    ("tolerance", "error", "words"),
    [
        (0.99, ValueError, "at least 1"),
        (float("nan"), ValueError, "at least 1"),
        (True, TypeError, "real number"),
        ("1.05", TypeError, "real number"),
    ],
)
def test_a_tolerance_that_bounds_no_factor_is_refused(tolerance, error, words):
    problem, theta = _problem(_white_kernel(), _domain_with_holes(), gain=None)

    with pytest.raises(error, match=words):
        factorization_check(
            problem, _posterior(problem, theta, WIDTHS), tolerance=tolerance
        )


def test_the_problem_and_the_posterior_are_checked():
    problem, theta = _problem(_white_kernel(), _domain_with_holes(), gain=None)
    posterior = _posterior(problem, theta, WIDTHS)
    reordered = PosteriorSamples(
        samples=posterior.samples[:, ::-1],
        weights=posterior.weights,
        parameter_names=posterior.parameter_names[::-1],
    )

    with pytest.raises(ValueError, match="sampling order"):
        factorization_check(problem, reordered, tolerance=1.05)

    with pytest.raises(TypeError, match="PosteriorSamples"):
        factorization_check(problem, posterior.samples, tolerance=1.05)

    with pytest.raises(TypeError, match="ImageInferenceProblem"):
        factorization_check(object(), posterior, tolerance=1.05)

    with pytest.raises(ValueError, match="one finite value per parameter"):
        factorization_widths(problem, theta[:-1])
