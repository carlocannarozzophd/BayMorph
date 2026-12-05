"""Tests of the sky-field widths of a fit of one image.

Every problem is small and synthetic. The sandwich is checked against its
dense form, with a factorization that conditions every pixel on all the
previous ones, so that the likelihood covariance is exact.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from baymorph.analysis.sky_field import (
    PRIOR_BOUND_TOLERANCE,
    SKY_FIELD_LENGTH_BOUNDS,
    SkyField,
    estimate_sky_field,
    expected_image_jacobian,
    maximum_likelihood_estimate,
    prior_bound_contacts,
    sky_field_uncertainty,
    sky_field_widths,
)
from baymorph.core.correlated_noise import (
    CORRELATION_ESTIMATOR,
    FIELD_SEPARATED_ESTIMATOR,
    CorrelatedGaussianNoiseCalibration,
)
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.fitting.model_factories import ObservedModelFactory
from baymorph.fitting.parameters import Parameter, ParameterSet
from baymorph.fitting.priors import (
    BetaPrior,
    LogUniformPrior,
    NormalPrior,
    UniformPrior,
)
from baymorph.likelihood.vecchia_gaussian import (
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR
from baymorph.results.samples import PosteriorSamples
from baymorph.simulation.psf import EmpiricalPSF

_TRUTH = {
    "flux": 3000.0,
    "re": 3.0,
    "n": 1.5,
    "q": 0.7,
    "theta": 0.4,
    "x0": 10.2,
    "y0": 9.7,
    "background_level": 0.0,
}

_BOUNDS = {
    "flux": (100.0, 1.0e5),
    "re": (0.5, 12.0),
    "n": (0.5, 6.0),
    "q": (0.3, 1.0),
    "theta": (-np.pi / 2, np.pi / 2),
    "x0": (6.0, 14.0),
    "y0": (6.0, 14.0),
    "background_level": (-5.0, 5.0),
}


def _psf(half: int = 6, sigma: float = 1.2) -> EmpiricalPSF:
    """An effective PSF with Gaussian sub-pixel kernels."""
    factor = SUBPIXEL_FACTOR
    middle = (factor - 1) // 2
    offsets = np.arange(-half, half + 1, dtype=float)
    kernels = np.empty((factor, factor, offsets.size, offsets.size))

    for row in range(factor):
        for column in range(factor):
            x = offsets[None, :] + (column - middle) / factor
            y = offsets[:, None] + (row - middle) / factor
            values = np.exp(-0.5 * (x**2 + y**2) / sigma**2)
            kernels[row, column] = values / values.sum()

    return EmpiricalPSF(
        kernel_array=kernels[middle, middle].copy(),
        subpixel_kernels=kernels,
    )


def _kernel(reach: int = 2, base: float = 0.45) -> np.ndarray:
    rows, columns = np.indices((2 * reach + 1, 2 * reach + 1)) - reach

    return base ** np.hypot(rows, columns)


def _problem(
    *,
    shape: tuple[int, int] = (21, 21),
    noise_scale: float = 2.0,
    neighbors: int = 24,
    seed: int = 3,
    bounds: dict | None = None,
    truth: dict | None = None,
    mask: np.ndarray | None = None,
):
    bounds = dict(_BOUNDS if bounds is None else bounds)
    truth = dict(_TRUTH if truth is None else truth)
    factory = ObservedModelFactory("single_sersic", psf=_psf())
    names = list(factory.parameter_names)
    model, _ = factory(**truth).render_prediction(shape)
    rng = np.random.default_rng(seed)
    data = model + noise_scale * rng.standard_normal(shape)
    mask = np.zeros(shape, dtype=bool) if mask is None else mask
    kernel = _kernel()
    likelihood = VecchiaCorrelatedGaussianImageLikelihood(
        data,
        np.full(shape, noise_scale),
        kernel,
        mask,
        max_neighbors=neighbors,
        include_normalization=True,
        effective_gain=4.0,
    )
    parameters = ParameterSet(
        [
            Parameter(name, *bounds[name], period=np.pi if name == "theta" else None)
            for name in names
        ]
    )
    problem = ImageInferenceProblem(
        model_factory=factory,
        parameters=parameters,
        likelihood=likelihood,
    )
    calibration = CorrelatedGaussianNoiseCalibration(
        correlation_kernel=kernel,
        metadata={"estimator": FIELD_SEPARATED_ESTIMATOR},
    )

    return problem, calibration, np.array([truth[name] for name in names])


def _field(variance: float = 1.5, length: float = 12.0, sky_scale: float = 2.0):
    return SkyField(
        amplitude=variance / sky_scale**2,
        length=length,
        offset=0.0,
        sky_scale=sky_scale,
        reach=40,
        region_shape=(160, 160),
        sky_pixels=160 * 160,
        radial_bins=30,
        rms_misfit=0.0,
        length_at_bound=False,
    )


def _posterior(problem, centre, widths, seed: int = 5) -> PosteriorSamples:
    rng = np.random.default_rng(seed)
    draws = centre + widths * rng.standard_normal((4000, centre.size))

    return PosteriorSamples(
        samples=draws,
        weights=np.ones(len(draws)),
        parameter_names=list(problem.parameter_names),
    )


def _exponential_field(shape, variance, length, rng) -> np.ndarray:
    """A stationary Gaussian field of exponential covariance, by circulant embedding."""
    grid = (2 * shape[0], 2 * shape[1])
    dy = np.minimum(np.arange(grid[0]), grid[0] - np.arange(grid[0]))
    dx = np.minimum(np.arange(grid[1]), grid[1] - np.arange(grid[1]))
    covariance = variance * np.exp(-np.hypot(dy[:, None], dx[None, :]) / length)
    spectrum = np.clip(np.fft.fft2(covariance).real, 0.0, None)
    white = rng.standard_normal(grid)
    field = np.fft.ifft2(np.sqrt(spectrum) * np.fft.fft2(white)).real

    return field[: shape[0], : shape[1]]


def test_the_sandwich_equals_its_dense_form():
    shape = (13, 13)
    mask = np.zeros(shape, dtype=bool)
    mask[2, 3] = mask[10, 11] = mask[6, 0] = True
    truth = dict(_TRUTH, x0=6.2, y0=5.8, re=2.0)
    bounds = dict(_BOUNDS, x0=(3.0, 10.0), y0=(3.0, 10.0))
    count = int(np.count_nonzero(~mask))
    problem, calibration, theta = _problem(
        shape=shape,
        neighbors=count - 1,
        mask=mask,
        truth=truth,
        bounds=bounds,
    )
    field = _field(variance=0.8, length=6.0)

    result = sky_field_widths(problem, theta, field, noise_calibration=calibration)

    likelihood = problem.likelihood
    columns = expected_image_jacobian(problem, theta)
    jacobian = np.stack([column[~mask] for column in columns], axis=1)
    _, source = problem.render_prediction(theta)
    scale = likelihood.marginal_scale(source)
    rows, cols = np.nonzero(~mask)
    kernel = _kernel()
    reach = kernel.shape[0] // 2
    dy = rows[:, None] - rows[None, :]
    dx = cols[:, None] - cols[None, :]
    inside = (np.abs(dy) <= reach) & (np.abs(dx) <= reach)
    correlation = np.where(
        inside,
        kernel[np.clip(dy + reach, 0, 2 * reach), np.clip(dx + reach, 0, 2 * reach)],
        0.0,
    )
    precision = np.linalg.inv(scale[:, None] * correlation * scale[None, :])
    fisher = jacobian.T @ precision @ jacobian
    inverse = np.linalg.inv(fisher)
    k_matrix = field.variance * np.exp(-np.hypot(dy, dx) / field.length)
    middle = jacobian.T @ precision @ k_matrix @ precision @ jacobian
    total = inverse + inverse @ middle @ inverse

    np.testing.assert_allclose(result.likelihood_covariance, inverse, rtol=1e-8)
    np.testing.assert_allclose(result.covariance, total, rtol=1e-8)
    assert result.valid_pixels == count


def test_without_a_field_the_widths_are_those_of_the_likelihood():
    problem, calibration, theta = _problem()

    result = sky_field_widths(
        problem, theta, _field(variance=0.0), noise_calibration=calibration
    )

    for name in problem.parameter_names:
        assert result.widths[name] == pytest.approx(
            result.likelihood_widths[name], rel=1e-12
        )


def test_a_field_widens_every_width_and_most_the_background():
    problem, calibration, theta = _problem()

    result = sky_field_widths(problem, theta, _field(), noise_calibration=calibration)
    ratio = {
        name: result.widths[name] / result.likelihood_widths[name]
        for name in problem.parameter_names
    }

    assert all(value >= 1.0 for value in ratio.values())
    assert ratio["background_level"] > 1.5
    assert ratio["background_level"] == max(ratio.values())


def test_an_autocovariance_calibration_is_refused():
    problem, calibration, theta = _problem()
    autocovariance = CorrelatedGaussianNoiseCalibration(
        correlation_kernel=calibration.correlation_kernel,
        metadata={"estimator": CORRELATION_ESTIMATOR},
    )

    with pytest.raises(ValueError, match="field-separated estimator"):
        sky_field_widths(problem, theta, _field(), noise_calibration=autocovariance)


def test_a_calibration_of_another_kernel_is_refused():
    problem, calibration, theta = _problem()
    other = CorrelatedGaussianNoiseCalibration(
        correlation_kernel=_kernel(base=0.3),
        metadata={"estimator": FIELD_SEPARATED_ESTIMATOR},
    )

    with pytest.raises(ValueError, match="not the kernel"):
        sky_field_widths(problem, theta, _field(), noise_calibration=other)


def test_an_independent_gaussian_likelihood_is_refused():
    problem, calibration, theta = _problem()
    problem.likelihood = object()

    with pytest.raises(TypeError, match="nearest-neighbour"):
        sky_field_widths(problem, theta, _field(), noise_calibration=calibration)


def test_the_field_estimate_recovers_an_exponential_field():
    shape = (320, 320)
    variance, length = 0.12, 20.0
    estimates = []

    for seed in (11, 12, 13):
        rng = np.random.default_rng(seed)
        image = 5.0 + rng.standard_normal(shape)
        image += _exponential_field(shape, variance, length, rng)
        sky = np.ones(shape, dtype=bool)
        sky[100:140, 150:200] = False
        field = estimate_sky_field(image, sky, sky_scale=1.0)
        estimates.append((field.amplitude, field.length))

        assert field.reach == 80
        assert field.sky_pixels == int(sky.sum())
        assert not field.length_at_bound
        assert field.variance == pytest.approx(field.amplitude)

    amplitude, fitted = np.mean(estimates, axis=0)

    # v is the field's share of the sky variance: 0.12 / 1.12.
    assert amplitude == pytest.approx(variance / (1.0 + variance), rel=0.25)
    assert fitted == pytest.approx(length, rel=0.25)


def test_the_field_length_is_bounded():
    rng = np.random.default_rng(4)
    image = rng.standard_normal((160, 160))

    field = estimate_sky_field(image, np.ones(image.shape, dtype=bool), sky_scale=1.0)

    assert SKY_FIELD_LENGTH_BOUNDS[0] <= field.length <= SKY_FIELD_LENGTH_BOUNDS[1]
    assert 0.0 <= field.amplitude <= 1.0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"reach": 8}, "reach must exceed"),
        ({"reach": 160}, "reach must exceed"),
        ({"sky_scale": 0.0}, "sky scale"),
        ({"sky_region": np.ones((10, 10), dtype=bool)}, "shape of the image"),
    ],
)
def test_the_region_and_the_reach_are_checked(change, message):
    rng = np.random.default_rng(2)
    image = rng.standard_normal((160, 160))
    arguments = {
        "sky_region": np.ones(image.shape, dtype=bool),
        "sky_scale": 1.0,
        "reach": None,
    }
    arguments.update(change)

    with pytest.raises(ValueError, match=message):
        estimate_sky_field(image, **arguments)


def test_a_sky_pixel_that_is_not_finite_is_refused():
    image = np.zeros((160, 160))
    image[5, 5] = np.nan

    with pytest.raises(ValueError, match="finite"):
        estimate_sky_field(image, np.ones(image.shape, dtype=bool), sky_scale=1.0)


def test_the_estimate_maximizes_the_likelihood():
    problem, _, theta = _problem(noise_scale=1.0)
    widths = np.array([60.0, 0.1, 0.06, 0.02, 0.05, 0.03, 0.03, 0.2])
    start = theta + 1.5 * widths * np.array([1, -1, 1, -1, 1, 1, -1, 1])

    estimate = maximum_likelihood_estimate(problem, start, widths)

    assert estimate.converged
    assert not prior_bound_contacts(problem, estimate.theta)
    assert estimate.log_likelihood >= problem.log_likelihood(start)
    assert estimate.log_likelihood >= problem.log_likelihood(theta)
    assert estimate.log_likelihood == problem.log_likelihood(estimate.theta)

    for index in range(theta.size):
        for sign in (-1.0, 1.0):
            moved = estimate.theta.copy()
            moved[index] += sign * 0.2 * widths[index]
            assert problem.log_likelihood(moved) <= estimate.log_likelihood


def test_a_periodic_estimate_returns_to_its_range():
    truth = dict(_TRUTH, theta=1.55, q=0.5)
    problem, _, theta = _problem(truth=truth, noise_scale=1.0)
    widths = np.array([40.0, 0.05, 0.03, 0.01, 0.02, 0.02, 0.02, 0.1])
    start = theta.copy()
    start[4] = -np.pi / 2 + 0.02

    estimate = maximum_likelihood_estimate(problem, start, widths)
    angle = estimate.theta[4]

    assert -np.pi / 2 <= angle < np.pi / 2
    assert min(abs(angle - 1.55), abs(angle - 1.55 + np.pi)) < 0.05
    assert "theta" not in prior_bound_contacts(problem, estimate.theta)


def test_an_estimate_on_a_prior_bound_has_no_sandwich():
    truth = dict(_TRUTH, n=2.2)
    bounds = dict(_BOUNDS, n=(0.5, 2.0))
    problem, calibration, theta = _problem(
        truth=truth, bounds=bounds, noise_scale=0.5
    )
    centre = theta.copy()
    centre[2] = 1.95
    widths = np.array([20.0, 0.02, 0.02, 0.005, 0.01, 0.01, 0.01, 0.05])
    posterior = _posterior(problem, centre, widths)

    record = sky_field_uncertainty(
        problem, posterior, _field(), noise_calibration=calibration
    )

    assert record.status == "at_prior_bound"
    assert record.widths is None
    assert record.prior_bound_contacts["n"]["side"] == "upper"

    with pytest.raises(ValueError, match="bound of the prior"):
        sky_field_widths(
            problem,
            record.estimate.theta,
            _field(),
            noise_calibration=calibration,
        )


def test_the_record_of_a_fit_is_json():
    problem, calibration, theta = _problem(noise_scale=1.0)
    widths = np.array([60.0, 0.1, 0.06, 0.02, 0.05, 0.03, 0.03, 0.2])
    posterior = _posterior(problem, theta, widths)

    record = sky_field_uncertainty(
        problem, posterior, _field(), noise_calibration=calibration
    )
    payload = json.loads(json.dumps(record.as_dict()))

    assert record.status == "computed"
    assert payload["status"] == "computed"
    assert payload["noise_estimator"] == FIELD_SEPARATED_ESTIMATOR
    assert payload["prior_bound_tolerance"] == PRIOR_BOUND_TOLERANCE
    assert set(payload["widths"]["widths"]) == set(problem.parameter_names)
    assert payload["maximum_likelihood"]["converged"] is True
    assert payload["field"]["variance"] == pytest.approx(_field().variance)
    assert payload["flags"] == record.flags == []


def test_prior_bound_contacts_follow_the_measure_of_each_prior():
    shape = (21, 21)
    factory = ObservedModelFactory("single_sersic", psf=_psf())
    priors = {
        "flux": LogUniformPrior(100.0, 1.0e5),
        "re": UniformPrior(0.5, 12.0),
        "n": BetaPrior(2.0, 2.0, 0.5, 6.0),
        "q": UniformPrior(0.3, 1.0),
        "theta": UniformPrior(-np.pi / 2, np.pi / 2),
        "x0": NormalPrior(10.0, 1.0),
        "y0": UniformPrior(6.0, 14.0),
        "background_level": UniformPrior(-5.0, 5.0),
    }
    parameters = ParameterSet(
        [
            Parameter(
                name,
                prior=priors[name],
                period=np.pi if name == "theta" else None,
            )
            for name in factory.parameter_names
        ]
    )
    problem, _, _ = _problem(shape=shape)
    problem.parameters = parameters
    values = np.array([100.5, 6.0, 0.505, 0.65, np.pi / 2 - 1e-9, 40.0, 10.0, 0.0])

    contacts = prior_bound_contacts(problem, values)

    # log(100.5 / 100) / log(1000) = 7.2e-4; for the beta prior the linear
    # position 0.005 / 5.5 = 9.1e-4.
    assert contacts["flux"]["side"] == "lower"
    assert contacts["n"]["side"] == "lower"
    assert set(contacts) == {"flux", "n"}


def test_a_beta_prior_is_bounded_by_the_linear_position_on_its_support():
    shape = (21, 21)
    factory = ObservedModelFactory("single_sersic", psf=_psf())
    priors = {
        "flux": LogUniformPrior(100.0, 1.0e5),
        "re": UniformPrior(0.5, 12.0),
        "n": UniformPrior(0.5, 6.0),
        "q": BetaPrior(2.0, 2.0, 0.25, 1.0),
        "theta": UniformPrior(-np.pi / 2, np.pi / 2),
        "x0": UniformPrior(6.0, 14.0),
        "y0": UniformPrior(6.0, 14.0),
        "background_level": UniformPrior(-5.0, 5.0),
    }
    parameters = ParameterSet(
        [
            Parameter(
                name,
                prior=priors[name],
                period=np.pi if name == "theta" else None,
            )
            for name in factory.parameter_names
        ]
    )
    problem, _, _ = _problem(shape=shape)
    problem.parameters = parameters
    values = np.array([1000.0, 6.0, 2.0, 0.99, 0.0, 10.0, 10.0, 0.0])

    # q = 0.99 lies at 0.74 / 0.75 = 0.9867 of the support, 1.3e-2 from the
    # bound, although 1 minus the CDF of Beta(2, 2) there is 5.3e-4.
    assert prior_bound_contacts(problem, values) == {}

    values[3] = 0.9995

    # 0.7495 / 0.75 = 0.99933, within 1e-3 of the upper bound.
    contacts = prior_bound_contacts(problem, values)

    assert set(contacts) == {"q"}
    assert contacts["q"]["side"] == "upper"
    assert contacts["q"]["unit_position"] == pytest.approx(0.7495 / 0.75)
