"""Tests of the whitened residuals of the likelihoods and of the problems.

They write a Gaussian log-likelihood as ``-0.5 * w @ w + c``.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import convolve2d

from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.fitting.multi_observation import (
    MultiObservationParameterLayout,
    MultiObservationParameterSpec,
)
from baymorph.fitting.multi_observation_problem import (
    MultiObservationInferenceProblem,
)
from baymorph.fitting.parameters import Parameter, ParameterSet
from baymorph.fitting.problem import InferenceProblem
from baymorph.fitting.representations import RepresentationFactory
from baymorph.likelihood import (
    CashImageLikelihood,
    CorrelatedGaussianImageLikelihood,
    GaussianImageLikelihood,
    PoissonGaussianImageLikelihood,
)
from baymorph.likelihood.multi_observation import MultiObservationLikelihood
from baymorph.likelihood.vecchia_gaussian import (
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.models import SersicModel
from baymorph.observation.background import (
    BackgroundAppliedModel,
    ConstantBackground,
)

SHAPE = (9, 11)
NOISE = np.linspace(1.5, 2.5, 99).reshape(SHAPE)
GAIN = 4.0
KERNEL = np.array(
    [
        [0.02, 0.10, 0.02],
        [0.15, 1.00, 0.15],
        [0.02, 0.10, 0.02],
    ]
)
MASK = np.zeros(SHAPE, dtype=bool)
MASK[0, 0] = True
MASK[4, 3:6] = True


def _vecchia(data, mask, **options) -> VecchiaCorrelatedGaussianImageLikelihood:
    return VecchiaCorrelatedGaussianImageLikelihood(
        data,
        NOISE,
        KERNEL,
        mask,
        **{"max_neighbors": 8, **options},
    )


GAUSSIAN = {
    "gaussian": lambda data, mask: GaussianImageLikelihood(data, NOISE, mask),
    "gaussian without normalization": lambda data, mask: GaussianImageLikelihood(
        data, NOISE, mask, include_normalization=False
    ),
    "vecchia": _vecchia,
    "vecchia without normalization": lambda data, mask: _vecchia(
        data, mask, include_normalization=False
    ),
    "vecchia with a gain": lambda data, mask: _vecchia(data, mask, effective_gain=GAIN),
}

OTHERS = {
    "cash": lambda data: CashImageLikelihood(data),
    "poisson-gaussian": lambda data: PoissonGaussianImageLikelihood(data, 2.0),
    "correlated gaussian without a factorization": (
        lambda data: CorrelatedGaussianImageLikelihood(data, 2.0, KERNEL)
    ),
}


def _scene():
    """Return data, a model with a residual background, and its source.

    One pixel of the source is negative.
    """
    rng = np.random.default_rng(7)
    source = rng.uniform(0.0, 40.0, size=SHAPE)
    source[2, 5] = -3.0
    model = source - 1.2
    data = model + 3.0 * rng.normal(size=SHAPE)

    return data, model, source


def _value(residuals, normalization) -> float:
    return float(-0.5 * residuals @ residuals + normalization)


@pytest.mark.parametrize("mask", [None, MASK], ids=["no mask", "mask"])
@pytest.mark.parametrize("name", GAUSSIAN)
def test_the_residuals_give_the_value_of_the_likelihood(name, mask):
    data, model, source = _scene()
    likelihood = GAUSSIAN[name](data, mask)

    assert likelihood.has_whitened_residuals

    for factor in (1.0, 0.5, 100.0):
        residuals, normalization = likelihood.whitened_residuals(
            factor * model, source=factor * source
        )

        assert residuals.shape == (likelihood.n_valid_pixels,)
        assert isinstance(normalization, float)
        assert _value(residuals, normalization) == pytest.approx(
            likelihood(factor * model, source=factor * source), rel=1e-10, abs=0.0
        )


def test_with_all_predecessors_they_are_the_residuals_over_the_cholesky_factor():
    """The factorization is then exact, and the dense covariance the reference."""
    data, model, source = _scene()
    likelihood = _vecchia(data, MASK, max_neighbors=99, effective_gain=GAIN)
    valid = ~MASK
    rows, columns = np.nonzero(valid)
    down = np.subtract.outer(rows, rows)
    across = np.subtract.outer(columns, columns)
    correlation = np.where(
        (np.abs(down) <= 1) & (np.abs(across) <= 1),
        KERNEL[np.clip(down, -1, 1) + 1, np.clip(across, -1, 1) + 1],
        0.0,
    )
    scale = np.sqrt(NOISE[valid] ** 2 + np.maximum(source[valid], 0.0) / GAIN)
    covariance = scale[:, None] * correlation * scale
    expected = np.linalg.solve(np.linalg.cholesky(covariance), (data - model)[valid])

    residuals, normalization = likelihood.whitened_residuals(model, source=source)

    np.testing.assert_allclose(residuals, expected, rtol=0.0, atol=1e-10)
    assert normalization == pytest.approx(
        -0.5 * np.linalg.slogdet(2.0 * np.pi * covariance)[1], rel=1e-12
    )


def test_a_pixel_of_negative_source_has_the_variance_of_the_sky_alone():
    data, model, source = _scene()
    likelihood = GAUSSIAN["vecchia with a gain"](data, None)
    residuals, normalization = likelihood.whitened_residuals(model, source=source)

    for value, same in ((-30.0, True), (0.0, True), (1.0, False)):
        changed = np.where(source < 0.0, value, source)
        others = likelihood.whitened_residuals(model, source=changed)

        assert np.array_equal(others[0], residuals) is same
        assert (others[1] == normalization) is same


def test_the_residuals_are_refused_where_the_value_is():
    data, model, source = _scene()
    with_gain = GAUSSIAN["vecchia with a gain"](data, None)

    for evaluate in (with_gain, with_gain.whitened_residuals):
        with pytest.raises(ValueError, match="source part"):
            evaluate(model)

    for name, build in GAUSSIAN.items():
        likelihood = build(data, None)

        with pytest.raises(ValueError, match="same shape"):
            likelihood.whitened_residuals(model[:, 1:], source=source)

        if name.startswith("vecchia"):
            for evaluate in (likelihood, likelihood.whitened_residuals):
                with np.errstate(over="ignore"):
                    with pytest.raises(RuntimeError, match="finite"):
                        evaluate(np.full(SHAPE, 1e200), source=source)


@pytest.mark.parametrize("name", OTHERS)
def test_a_likelihood_without_this_form_has_no_residuals(name):
    counts = np.random.default_rng(3).poisson(20.0, size=SHAPE).astype(float)
    problem, renders = _image_problem(OTHERS[name](counts))
    theta = np.array([2.0, 8.0])

    assert not problem.likelihood.has_whitened_residuals
    assert problem.likelihood.whitened_residuals(np.full(SHAPE, 20.0)) is None
    assert problem.whitened_residuals(theta) is None
    assert renders == []
    assert np.isfinite(problem.log_likelihood(theta))


def test_a_problem_that_does_not_say_has_no_residuals():
    class Problem(InferenceProblem):
        ndim = 1
        parameter_names = ["a"]

        def prior_transform(self, cube):
            return cube

        def log_likelihood(self, theta):
            return 0.0

    assert Problem().whitened_residuals(np.zeros(1)) is None


class _Ramp:
    """A source image proportional to the sum of the pixel indices, minus 3."""

    def __init__(self, amplitude: float, renders: list) -> None:
        self.amplitude = amplitude
        self.renders = renders

    def render(self, shape):
        self.renders.append(shape)

        return self.amplitude * (
            np.add.outer(np.arange(shape[0]), np.arange(shape[1])) - 3.0
        )


def _image_problem(likelihood):
    """Return a problem of a ramp over a background, and the list of its renders."""
    renders = []

    def factory(amplitude, level):
        return BackgroundAppliedModel(
            model=_Ramp(amplitude, renders),
            background=ConstantBackground(level=level),
        )

    problem = ImageInferenceProblem(
        model_factory=factory,
        parameters=ParameterSet(
            [
                Parameter("amplitude", 0.0, 5.0),
                Parameter("level", -10.0, 10.0),
            ]
        ),
        likelihood=likelihood,
    )

    return problem, renders


@pytest.mark.parametrize("name", GAUSSIAN)
def test_the_image_problem_gives_its_residuals_in_one_render(name):
    data, _, _ = _scene()
    likelihood = GAUSSIAN[name](data, MASK)
    problem, renders = _image_problem(likelihood)
    theta = np.array([2.0, 7.0])
    source = _Ramp(2.0, []).render(SHAPE)
    expected = likelihood.whitened_residuals(source + 7.0, source=source)

    residuals, normalization = problem.whitened_residuals(theta)

    assert len(renders) == 1
    assert source.min() < 0.0
    np.testing.assert_array_equal(residuals, expected[0])
    assert normalization == expected[1]
    assert _value(residuals, normalization) == pytest.approx(
        problem.log_likelihood(theta), rel=1e-10, abs=0.0
    )


def _joint_problem(likelihoods):
    """Return a joint problem with one shared and one independent parameter."""
    renders = []

    def factory(amplitude, level):
        return BackgroundAppliedModel(
            model=_Ramp(amplitude, renders),
            background=ConstantBackground(level=level),
        )

    layout = MultiObservationParameterLayout(
        observations=list(likelihoods),
        specifications=[
            MultiObservationParameterSpec.shared_parameter(
                Parameter("amplitude", 0.0, 5.0)
            ),
            MultiObservationParameterSpec.independent(
                name="level",
                parameters={
                    name: Parameter("level", -10.0, 10.0) for name in likelihoods
                },
            ),
        ],
    )
    problem = MultiObservationInferenceProblem(
        representation_factory=RepresentationFactory(
            factory=factory,
            fixed_kwargs={name: {} for name in likelihoods},
        ),
        parameter_layout=layout,
        likelihood=MultiObservationLikelihood(likelihoods),
    )

    return problem, renders


@pytest.mark.parametrize("second", ["vecchia with a gain", "vecchia"])
def test_the_joint_problem_puts_its_observations_one_after_the_other(second):
    data, _, _ = _scene()
    likelihoods = {
        "r": GaussianImageLikelihood(data[:5, :7], 2.0),
        "g": GAUSSIAN[second](data, MASK),
    }
    problem, renders = _joint_problem(likelihoods)
    theta = np.array([1.5, 4.0, -2.0])
    parts = []

    for likelihood, level in zip(likelihoods.values(), theta[1:], strict=True):
        source = _Ramp(1.5, []).render(likelihood.image_shape)
        parts.append(likelihood.whitened_residuals(source + level, source=source))

    residuals, normalization = problem.whitened_residuals(theta)

    assert problem.parameter_names == ["amplitude", "level__r", "level__g"]
    assert len(renders) == 2
    assert residuals.shape == (5 * 7 + np.count_nonzero(~MASK),)
    np.testing.assert_array_equal(residuals, np.concatenate([w for w, _ in parts]))
    assert normalization == pytest.approx(sum(c for _, c in parts), rel=1e-15)
    assert _value(residuals, normalization) == pytest.approx(
        problem.log_likelihood(theta), rel=1e-10, abs=0.0
    )


@pytest.mark.parametrize("order", [("r", "g"), ("g", "r")])
def test_a_joint_problem_has_no_residuals_when_an_observation_has_none(order):
    data, _, _ = _scene()
    counts = np.random.default_rng(3).poisson(20.0, size=SHAPE).astype(float)
    likelihoods = {
        "r": GAUSSIAN["vecchia with a gain"](data, None),
        "g": CashImageLikelihood(counts),
    }
    problem, renders = _joint_problem({name: likelihoods[name] for name in order})
    theta = np.array([1.5, 8.0, 8.0])
    images = {name: np.full(SHAPE, 20.0) for name in order}

    assert problem.likelihood.whitened_residuals(images, images) is None
    assert problem.whitened_residuals(theta) is None
    assert renders == []
    assert np.isfinite(problem.log_likelihood(theta))


def test_the_joint_likelihood_refuses_the_images_of_other_observations():
    data, model, source = _scene()
    joint = MultiObservationLikelihood({"g": GAUSSIAN["gaussian"](data, None)})

    for evaluate in (joint, joint.whitened_residuals):
        with pytest.raises(ValueError, match="Model images"):
            evaluate({"r": model})

        with pytest.raises(ValueError, match="Source images"):
            evaluate({"g": model}, source_images={"r": source})


def test_the_residuals_at_the_truth_are_white_with_unit_variance():
    """A galaxy with the noise of AD-047 and noise correlated between pixels."""
    shape = (101, 101)
    sky = 0.05
    gain = 300.0
    rng = np.random.default_rng(20261222)
    smoothing = np.array([[0.02, 0.1, 0.02], [0.1, 1.0, 0.1], [0.02, 0.1, 0.02]])
    smoothing /= np.sqrt(np.sum(smoothing**2))
    kernel = convolve2d(smoothing, smoothing[::-1, ::-1])
    kernel = (kernel + kernel[::-1, ::-1]) / (2.0 * kernel[2, 2])
    noise = convolve2d(rng.normal(size=(103, 103)), smoothing, mode="valid")
    mask = np.zeros(shape, dtype=bool)
    mask[20:28, 60:75] = True

    def factory(flux, level):
        return BackgroundAppliedModel(
            model=SersicModel(
                flux=flux, re=9.0, n=1.5, q=0.7, theta=0.4, x0=50.3, y0=49.6
            ),
            background=ConstantBackground(level=level),
        )

    truth = np.array([3000.0, 0.02])
    model, source = factory(*truth).render_prediction(shape)
    data = model + noise * np.sqrt(sky**2 + np.maximum(source, 0.0) / gain)
    likelihood = VecchiaCorrelatedGaussianImageLikelihood(
        data, sky, kernel, mask, max_neighbors=12, effective_gain=gain
    )
    problem = ImageInferenceProblem(
        model_factory=factory,
        parameters=ParameterSet(
            [Parameter("flux", 100.0, 1e4), Parameter("level", -1.0, 1.0)]
        ),
        likelihood=likelihood,
    )

    def next_pixel_product(image):
        return np.nanmean(image[:, 1:] * image[:, :-1])

    residuals, normalization = problem.whitened_residuals(truth)
    image = np.full(shape, np.nan)
    image[~mask] = residuals
    size = residuals.size

    # Four standard errors of each statistic of `size` standard normal draws.
    assert np.mean(residuals) == pytest.approx(0.0, abs=4.0 / np.sqrt(size))
    assert np.mean(residuals**2) == pytest.approx(1.0, abs=4.0 * np.sqrt(2.0 / size))
    assert next_pixel_product(image) == pytest.approx(0.0, abs=4.0 / np.sqrt(size))
    assert _value(residuals, normalization) == pytest.approx(
        problem.log_likelihood(truth), rel=1e-10, abs=0.0
    )
    # The same residuals before the whitening are correlated.
    assert next_pixel_product(
        likelihood.marginal_standardized_residual(model, source)
    ) == pytest.approx(kernel[2, 3], abs=0.05)
    # Without the variance of the source they are too large for the same limit.
    without_gain = VecchiaCorrelatedGaussianImageLikelihood(
        data, sky, kernel, mask, max_neighbors=12
    )
    excess = np.mean(without_gain.whitened_residuals(model)[0] ** 2) - 1.0
    assert excess > 4.0 * np.sqrt(2.0 / size)
