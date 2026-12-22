"""Tests of the fast derivatives of the whitened residuals of an image.

The reference is the central difference of the exact residuals, which renders the
whole source twice for each parameter.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from conftest import gaussian_subpixel_psf

from baymorph.fitting import derivatives
from baymorph.fitting.derivatives import whitened_derivatives
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.fitting.model_factories import (
    ObservedModelFactory,
    resolve_model_factory,
)
from baymorph.fitting.parameters import Parameter, ParameterSet
from baymorph.fitting.priors import UniformPrior
from baymorph.fitting.problem import InferenceProblem
from baymorph.likelihood import GaussianImageLikelihood
from baymorph.likelihood.vecchia_gaussian import (
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.models import (
    CompositeModel,
    PointSourceModel,
    SersicModel,
    registered_models,
)
from baymorph.observation.background import (
    BackgroundAppliedModel,
    ConstantBackground,
    make_background_effect,
)
from baymorph.observation.composite import ObservedCompositeModel
from baymorph.observation.convolved import ConvolvedModel
from baymorph.simulation.psf import GaussianPSF

SHAPE = (35, 37)
SKY = 0.3
GAIN = 50.0
KERNEL = np.array(
    [
        [0.02, 0.10, 0.02],
        [0.15, 1.00, 0.15],
        [0.02, 0.10, 0.02],
    ]
)
MASK = np.zeros(SHAPE, dtype=bool)
MASK[:4, :9] = True
MASK[20:23, 21:26] = True

CENTRE = {"x0": 17.3, "y0": 16.8}
PLANE = {
    "background_level": 0.02,
    "background_gradient_x": 1.0e-3,
    "background_gradient_y": -2.0e-3,
}
BULGE = {
    "flux_bulge": 400.0,
    "re_bulge": 2.2,
    "n_bulge": 2.5,
    "q_bulge": 0.8,
    "theta_bulge": 0.4,
}
DISK = {"flux_disk": 900.0, "re_disk": 7.0, "q_disk": 0.6, "theta_disk": -0.7}
MODELS = {
    "single_sersic": {"flux": 1.0e3, "re": 4.0, "n": 2.5, "q": 0.6, "theta": 0.5},
    "double_sersic": {**BULGE, **DISK, "n_disk": 1.2},
    "sersic_point_source": {
        "flux_sersic": 1.0e3,
        "re": 4.0,
        "n": 1.8,
        "q": 0.7,
        "theta": 0.5,
        "flux_point_source": 150.0,
    },
    "bulge_disk": {**BULGE, **DISK},
    "boxy_sersic": {
        "flux": 1.0e3,
        "re": 4.0,
        "n": 2.0,
        "q": 0.6,
        "c0": 0.5,
        "theta": 0.5,
    },
    "core_sersic": {
        "flux": 1.0e3,
        "re": 5.0,
        "n": 3.0,
        "rb": 1.5,
        "gamma": 0.3,
        "alpha": 1.5,
        "q": 0.7,
        "theta": 0.5,
    },
    "bulge_broken_disk": {
        **BULGE,
        "flux_disk": 900.0,
        "h_in_disk": 6.0,
        "h_out_disk": 2.5,
        "rb_disk": 9.0,
        "wb_disk": 1.5,
        "q_disk": 0.6,
        "theta_disk": -0.7,
    },
    "bulge_disk_bar": {
        **BULGE,
        **DISK,
        "flux_bar": 200.0,
        "a_bar": 8.0,
        "alpha_bar": 3.0,
        "c0_bar": 1.0,
        "q_bar": 0.4,
        "theta_bar": 1.0,
    },
    "bulge_disk_ring": {
        **BULGE,
        **DISK,
        "flux_ring": 200.0,
        "r_ring": 9.0,
        "sigma_ring": 2.0,
        "q_ring": 0.7,
        "theta_ring": 0.3,
    },
    "bulge_disk_spiral": {
        **BULGE,
        **DISK,
        "re_disk": 10.0,
        "amplitude_spiral": 0.5,
        "winding_spiral": 2.0,
        "phase_spiral": 1.0,
        "r_in_spiral": 4.0,
    },
}


def _likelihood(data, *, mask=MASK, gain=GAIN, sky=SKY):
    return VecchiaCorrelatedGaussianImageLikelihood(
        data,
        np.broadcast_to(sky, SHAPE),
        KERNEL,
        mask,
        max_neighbors=8,
        effective_gain=gain,
    )


def _problem(factory, names, likelihood, **options) -> ImageInferenceProblem:
    parameters = ParameterSet(
        [Parameter(name, prior=UniformPrior(-1.0e6, 1.0e6)) for name in names]
    )

    return ImageInferenceProblem(
        model_factory=factory,
        parameters=parameters,
        likelihood=likelihood,
        **options,
    )


def _case(model, *, psf=None, **options):
    """Return a problem on noisy data of a registered model, and its truth."""
    factory = ObservedModelFactory(
        model, background_model="plane", psf=psf or GaussianPSF(fwhm=2.4)
    )

    return _noisy(factory, {**MODELS[model], **CENTRE, **PLANE}, **options)


def _noisy(factory, values, *, likelihood=_likelihood, **options):
    """Return a problem on noisy data of a model, and the values that made them."""
    image, source = factory(**values).render_prediction(SHAPE)
    noise = np.random.default_rng(3).normal(size=SHAPE)
    data = image + np.sqrt(SKY**2 + np.maximum(source, 0.0) / GAIN) * noise
    problem = _problem(factory, list(values), likelihood(data, **options))
    theta = np.array(list(values.values()))

    return problem, theta


def _steps(theta):
    """Return the size of a small change of each parameter."""
    return np.where(np.abs(theta) < 1.0, 1.0, np.abs(theta))


def _fast(problem, theta, step=1.0e-6):
    """Return the derivatives for a change of ``_steps``, by the fast rule."""
    steps = step * _steps(theta)
    changes, constants = problem.whitened_derivatives(theta, theta + np.diag(steps))

    return changes / step, constants / step


def _exact(problem, theta, step=1.0e-3):
    """Return the same by central differences of the exact residuals."""
    columns, constants = [], []

    for shift in np.diag(step * _steps(theta)):
        (up, high), (down, low) = (
            problem.whitened_residuals(theta + sign * shift) for sign in (1.0, -1.0)
        )
        columns.append((up - down) / (2.0 * step))
        constants.append((high - low) / (2.0 * step))

    return np.array(columns).T, np.array(constants)


def _kind(name):
    """Return what a parameter does to the image: scale, move or shape a part."""
    if name.startswith("background"):
        return "background"

    if name.startswith(tuple(CENTRE)):
        return "centre"

    if name.startswith(("flux", "amplitude")):
        return "amount"

    return "shape"


# Largest error of a column, over the norm of the column. The changes come from
# a fixed rule that approximates the exact render, so they are not equal to it.
# About twice the largest error measured on these images, for either PSF:
# - background (7e-6): its image is exact; only the scale of the noise, which the
#   source sets, comes from the fixed rule;
# - amount (2e-4): the image of one component by the fixed rule, whose sub-pixel
#   kernels are cut at 1e-4 of the largest singular value;
# - centre (2e-4): the light that crosses the edges of the cells; the reference
#   itself is known to 1e-4, because the exact render integrates adaptively;
# - shape (1.0e-3, the index of the bulge): the change of a cusp in the fine cells,
#   by a fixed set of nodes where the exact render integrates adaptively.
TOLERANCES = {"background": 2e-5, "amount": 5e-4, "centre": 5e-4, "shape": 2e-3}


def _assert_close(problem, theta, fast, exact):
    """Compare the two derivatives, each parameter with its own tolerance."""
    size = np.linalg.norm(exact[0], axis=0)
    columns = np.linalg.norm(fast[0] - exact[0], axis=0) / size
    # An error of the constant moves the maximum along the parameter by that
    # error over the squared norm of the column; over the norm, in units of
    # the standard deviation.
    constants = np.abs(fast[1] - exact[1]) / size

    assert np.all(size > 0.0)

    for name, column, constant in zip(
        problem.parameter_names, columns, constants, strict=True
    ):
        assert column < TOLERANCES[_kind(name)], name
        assert constant < 2e-4, name


def test_every_registered_model_has_a_case():
    assert set(MODELS) == set(registered_models())


@pytest.mark.parametrize("model", MODELS)
def test_they_follow_the_differences_of_the_exact_residuals(model):
    problem, theta = _case(model)

    _assert_close(problem, theta, _fast(problem, theta), _exact(problem, theta))


@pytest.mark.parametrize("model", ["bulge_disk", "sersic_point_source"])
def test_they_follow_them_with_an_empirical_psf(model):
    problem, theta = _case(model, psf=gaussian_subpixel_psf())

    _assert_close(problem, theta, _fast(problem, theta), _exact(problem, theta))


def test_masked_pixels_take_no_part():
    """One row for each valid pixel, whatever the data and the noise under the mask."""
    problem, theta = _case("bulge_disk")
    changes, constants = _fast(problem, theta)
    spoiled = np.where(MASK, 1.0e4, 0.0)
    data = np.zeros(SHAPE)
    data[~MASK] = problem.likelihood.data_values
    other = _problem(
        problem.model_factory,
        problem.parameter_names,
        _likelihood(data + spoiled, sky=SKY + spoiled),
    )

    assert changes.shape == (np.count_nonzero(~MASK), theta.size)
    assert constants.shape == (theta.size,)

    for one, two in zip((changes, constants), _fast(other, theta), strict=True):
        np.testing.assert_array_equal(one, two)


def test_the_source_sets_the_scale_only_with_a_gain():
    """The normalization then changes by minus that of the sum of ln scale."""
    problem, theta = _case("single_sersic")
    fast = _fast(problem, theta)
    flux = problem.parameter_names.index("flux")
    source = problem.render_prediction(theta)[1][~MASK]
    # A flux scales the source, so the scale of each pixel is known exactly.
    expected = -np.sum(0.5 * source / GAIN / (SKY**2 + source / GAIN))

    assert fast[1][flux] == pytest.approx(expected, rel=1e-3)
    assert np.all(fast[1][-3:] == 0.0), "the background is no part of the source"

    problem, theta = _case("single_sersic", gain=None)
    fast = _fast(problem, theta)

    assert np.all(fast[1] == 0.0)
    _assert_close(problem, theta, fast, _exact(problem, theta))


def test_they_are_of_first_order_in_the_displacement():
    """They add up over the parameters, and vanish without a displacement."""
    problem, theta = _case("sersic_point_source")
    steps = 1.0e-6 * _steps(theta)
    single = problem.whitened_derivatives(theta, theta + np.diag(steps))
    joint = problem.whitened_derivatives(
        theta, np.array([theta, theta + steps, theta + 2.0 * steps])
    )
    total, constant = single[0].sum(axis=1), single[1].sum()
    size = np.linalg.norm(total)

    assert np.all(joint[0][:, 0] == 0.0) and joint[1][0] == 0.0
    assert np.linalg.norm(joint[0][:, 1] - total) < 1e-4 * size
    assert np.linalg.norm(joint[0][:, 2] - 2.0 * total) < 1e-4 * size
    assert joint[1][1] == pytest.approx(constant, abs=1e-4 * size)


def test_an_amplitude_of_zero_still_has_the_derivative_of_its_arms():
    problem, theta = _case("bulge_disk_spiral")
    names = problem.parameter_names
    amplitude, winding = names.index("amplitude_spiral"), names.index("winding_spiral")
    full = _fast(problem, theta)[0][:, amplitude]
    theta[amplitude] = 0.0
    changes = _fast(problem, theta)[0]

    # Not equal: the scale of the noise holds the arms in one case only.
    assert np.linalg.norm(changes[:, amplitude]) == pytest.approx(
        np.linalg.norm(full), rel=0.2
    )
    assert np.all(changes[:, winding] == 0.0)


def test_the_kernels_kept_give_the_others_to_the_tolerance():
    convolution = gaussian_subpixel_psf().fine_convolution()
    state = set(vars(convolution))
    coefficients, spectra = derivatives._leading_kernels(convolution)
    count = len(convolution._spectra)
    given = coefficients.T @ spectra.reshape(len(spectra), -1)
    error = np.linalg.norm(given - convolution._spectra)

    assert len(spectra) < count
    assert error < 1.0e-3 * np.linalg.norm(convolution._spectra)
    assert derivatives._leading_kernels(convolution)[1] is spectra
    assert set(vars(convolution)) == state, "the PSF is left as it was"


class _Sum:
    """A model from outside the package: several observed sources added up."""

    def __init__(self, sources):
        self.sources = sources

    def observed_sources(self):
        return self.sources

    def render(self, shape):
        return np.sum([one.render(shape) for one in self.sources], axis=0)


GALAXIES = {
    "bulge_disk": CENTRE,
    "single_sersic": {"x0": 9.6, "y0": 25.2},
    "sersic_point_source": {"x0": 27.4, "y0": 8.9},
}


def _several(models, *, psf=None, add=_Sum, **options):
    """Return a problem on the noisy image of several galaxies, and its truth.

    Each galaxy is a registered model about its own centre. Its parameters end
    with its number.
    """
    psf = psf or GaussianPSF(fwhm=2.4)
    galaxies = [{**MODELS[model], **GALAXIES[model]} for model in models]

    def factory(**values):
        plane = [values.pop(name) for name in PLANE]
        sources = [
            resolve_model_factory(model)(
                psf=psf, **{name: values.pop(f"{name}_{index}") for name in galaxy}
            )
            for index, (model, galaxy) in enumerate(
                zip(models, galaxies, strict=True)
            )
        ]
        assert not values

        return BackgroundAppliedModel(
            model=add(sources),
            background=make_background_effect(
                "plane", level=plane[0], gradient_x=plane[1], gradient_y=plane[2]
            ),
        )

    values = {
        f"{name}_{index}": value
        for index, galaxy in enumerate(galaxies)
        for name, value in galaxy.items()
    }

    return _noisy(factory, {**values, **PLANE}, **options)


@pytest.mark.parametrize(
    "models",
    [("bulge_disk", "single_sersic"), tuple(GALAXIES)],
    ids=["two galaxies", "three galaxies"],
)
@pytest.mark.parametrize("empirical", [False, True], ids=["gaussian", "empirical"])
def test_galaxies_with_their_own_centres_follow_the_exact_residuals(
    models, empirical
):
    psf = gaussian_subpixel_psf() if empirical else None
    problem, theta = _several(models, psf=psf)

    _assert_close(problem, theta, _fast(problem, theta), _exact(problem, theta))


def test_a_sum_may_hold_another_sum():
    """The sources count, not the way they are grouped."""

    def nested(sources):
        return _Sum([sources[0], _Sum(sources[1:])])

    flat, theta = _several(tuple(GALAXIES))
    grouped, _ = _several(tuple(GALAXIES), add=nested)

    for one, two in zip(_fast(flat, theta), _fast(grouped, theta), strict=True):
        np.testing.assert_allclose(one, two, rtol=0.0, atol=1e-9 * np.max(np.abs(one)))


def test_a_neighbour_leaves_the_derivatives_of_a_galaxy_as_they_are():
    """Without a gain the scale of the noise does not depend on the sources."""
    alone, theta = _case("bulge_disk", gain=None)
    count = theta.size - len(PLANE)
    both, joint = _several(("bulge_disk", "single_sersic"), gain=None)
    one, two = _fast(alone, theta)[0], _fast(both, joint)[0]

    np.testing.assert_array_equal(joint[:count], theta[:count])
    np.testing.assert_allclose(
        two[:, :count], one[:, :count], rtol=0.0, atol=1e-9 * np.max(np.abs(one))
    )
    np.testing.assert_array_equal(two[:, -len(PLANE) :], one[:, -len(PLANE) :])


def test_a_point_source_may_have_a_centre_of_its_own():
    psf = GaussianPSF(fwhm=2.4)

    def factory(*, flux_point, x0_point, y0_point, background_level, **values):
        return BackgroundAppliedModel(
            model=ObservedCompositeModel(
                extended_model=SersicModel(**values),
                point_sources={
                    "star": PointSourceModel(flux=flux_point, x0=x0_point, y0=y0_point)
                },
                psf=psf,
            ),
            background=ConstantBackground(background_level),
        )

    star = {"flux_point": 150.0, "x0_point": 9.6, "y0_point": 25.2}
    problem, theta = _noisy(
        factory,
        {**MODELS["single_sersic"], **CENTRE, **star, "background_level": 0.02},
    )

    _assert_close(problem, theta, _fast(problem, theta), _exact(problem, theta))


class _OtherSersic(SersicModel):
    """A profile from outside the package, which may draw anything."""


class _OpticalPSF:
    """A PSF without sub-pixel kernels, which does not hold the pixel response."""

    includes_pixel_response = False

    def kernel(self):
        return GaussianPSF(fwhm=2.4).kernel(size=15)


def _sersic(kind=SersicModel):
    return kind(flux=1.0e3, re=4.0, n=2.0, q=0.6, theta=0.5, x0=17.3, y0=16.8)


def _background(source, psf=None):
    return BackgroundAppliedModel(
        model=ConvolvedModel(source, psf or GaussianPSF(fwhm=2.4)),
        background=ConstantBackground(0.02),
    )


NOT_COVERED = {
    "a component from outside the package": lambda: _background(_sersic(_OtherSersic)),
    "one of several components from outside": lambda: _background(
        CompositeModel({"one": _sersic(), "two": _sersic(_OtherSersic)})
    ),
    "a level inside the source": lambda: _background(
        CompositeModel({"one": _sersic()}, sky=0.1)
    ),
    "two centres": lambda: _background(
        CompositeModel({"one": _sersic(), "two": replace(_sersic(), x0=12.0)})
    ),
    "a psf without sub-pixel kernels": lambda: _background(_sersic(), _OpticalPSF()),
    "a source that is not convolved": lambda: BackgroundAppliedModel(
        model=_sersic(), background=ConstantBackground(0.02)
    ),
    "a source without a background": lambda: ConvolvedModel(
        _sersic(), GaussianPSF(fwhm=2.4)
    ),
}


@pytest.mark.parametrize("name", NOT_COVERED)
def test_a_model_that_cannot_be_split_has_none(name):
    problem = _problem(
        lambda level: NOT_COVERED[name](), ["level"], _likelihood(np.zeros(SHAPE))
    )

    assert problem.whitened_derivatives(np.zeros(1), np.ones((1, 1))) is None


def test_the_same_model_from_the_package_has_them():
    """The one difference from the first cases above is the origin of the parts."""
    for source in (_sersic(), CompositeModel({"one": _sersic(), "two": _sersic()})):
        problem = _problem(
            lambda level, source=source: _background(source),
            ["level"],
            _likelihood(np.zeros(SHAPE)),
        )

        assert problem.whitened_derivatives(np.zeros(1), np.ones((1, 1))) is not None


def _listed(*sources):
    """Return a model whose list of sources may be another than what it draws."""
    model = _Sum([ConvolvedModel(_sersic(), GaussianPSF(fwhm=2.4))])
    model.observed_sources = lambda: sources[0] if sources else None

    return model


def _registered(model):
    """Return the observed source of a registered model."""
    return resolve_model_factory(model)(**MODELS[model], **CENTRE, psf=FIXED_PSF)


FIXED_PSF = GaussianPSF(fwhm=2.4)
NOT_LISTED = {
    "a model that does not say": lambda level: _listed(),
    "an empty list": lambda level: _listed([]),
    "a source from outside the package that does not say": lambda level: _listed(
        [ConvolvedModel(_sersic(), FIXED_PSF), _sersic()]
    ),
    "a source with a component from outside the package": lambda level: _Sum(
        [
            ConvolvedModel(_sersic(), FIXED_PSF),
            ConvolvedModel(_sersic(_OtherSersic), FIXED_PSF),
        ]
    ),
    "another number of sources at the displaced point": lambda level: _Sum(
        [ConvolvedModel(_sersic(), FIXED_PSF)] * (1 + int(level))
    ),
    "another profile at the displaced point": lambda level: _Sum(
        [_registered("boxy_sersic" if level else "single_sersic")]
    ),
    "another psf at the displaced point": lambda level: _Sum(
        [ConvolvedModel(_sersic(), GaussianPSF(fwhm=2.4 + 0.1 * level))]
    ),
    "an empirical psf made again at every point": lambda level: _Sum(
        [ConvolvedModel(_sersic(), gaussian_subpixel_psf())]
    ),
}


@pytest.mark.parametrize("name", NOT_LISTED)
def test_a_sum_that_cannot_be_split_has_none(name):
    problem = _problem(
        lambda level: BackgroundAppliedModel(
            model=NOT_LISTED[name](level), background=ConstantBackground(0.02)
        ),
        ["level"],
        _likelihood(np.zeros(SHAPE)),
    )

    assert problem.whitened_derivatives(np.zeros(1), np.ones((1, 1))) is None


def test_a_list_that_misses_a_source_is_refused():
    """Its derivatives would be those of another model, and nothing would show it."""

    class Short(_Sum):
        def observed_sources(self):
            return self.sources[:1]

    with pytest.raises(ValueError, match="Short.observed_sources.* not add up"):
        _fast(*_several(("bulge_disk", "single_sersic"), add=Short))


def test_the_list_is_compared_with_the_image_once_for_each_problem():
    drawn = []

    class Counted(_Sum):
        def render(self, shape):
            drawn.append(shape)

            return super().render(shape)

    problem, theta = _several(("bulge_disk", "single_sersic"), add=Counted)
    drawn.clear()
    first, second = _fast(problem, theta), _fast(problem, theta)

    assert drawn == [SHAPE]
    np.testing.assert_array_equal(first[0], second[0])


def test_a_likelihood_of_another_kind_has_none():
    class Other(VecchiaCorrelatedGaussianImageLikelihood):
        """A subclass, which may change the value of the likelihood."""

    def independent(data):
        return GaussianImageLikelihood(data, np.full(SHAPE, SKY), MASK)

    def other(data):
        return Other(data, np.full(SHAPE, SKY), KERNEL, MASK, max_neighbors=8)

    for likelihood in (independent, other):
        problem, theta = _case("single_sersic", likelihood=likelihood)

        assert problem.whitened_derivatives(theta, theta[None, :]) is None


def test_a_problem_that_convolves_the_image_itself_has_none():
    problem, theta = _case("single_sersic")
    other = _problem(
        problem.model_factory,
        problem.parameter_names,
        problem.likelihood,
        psf=_OpticalPSF(),
    )

    assert whitened_derivatives(other, theta, theta[None, :]) is None


def test_a_problem_that_does_not_say_has_none():
    class Silent(InferenceProblem):
        ndim = 1
        parameter_names = ["a"]

        def prior_transform(self, cube):
            return cube

        def log_likelihood(self, theta):
            return 0.0

    assert Silent().whitened_derivatives(np.zeros(1), np.zeros((1, 1))) is None


def test_the_value_of_the_likelihood_does_not_come_from_them():
    problem, theta = _case("bulge_disk")
    before = problem.log_likelihood(theta)
    _fast(problem, theta)

    assert problem.log_likelihood(theta) == before
