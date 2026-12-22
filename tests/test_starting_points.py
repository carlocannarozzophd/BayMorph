"""Tests of the starting points read from the image and of their declaration."""

from __future__ import annotations

import pickle
from dataclasses import replace

import numpy as np
import pytest

from baymorph.fitting import starting_points
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.fitting.model_factories import ObservedModelFactory
from baymorph.fitting.multi_observation_problem import (
    MultiObservationInferenceProblem,
)
from baymorph.fitting.parameters import Parameter, ParameterSet
from baymorph.fitting.priors import LogUniformPrior, NormalPrior, UniformPrior
from baymorph.fitting.problem import InferenceProblem
from baymorph.likelihood import (
    CashImageLikelihood,
    GaussianImageLikelihood,
)
from baymorph.likelihood.multi_observation import MultiObservationLikelihood
from baymorph.likelihood.vecchia_gaussian import (
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.models import ComponentRoles, get_model, registered_models
from baymorph.models.definition import ModelDefinition
from baymorph.models.geometry import parameter_periods
from baymorph.simulation.psf import GaussianPSF

SIDE = 41
CENTRE = 20.0
NOISE = 0.02
GAIN = 200.0
KERNEL = np.array([[0.02, 0.1, 0.02], [0.1, 1.0, 0.1], [0.02, 0.1, 0.02]])

GALAXY = {
    "flux": 200.0,
    "flux_sersic": 200.0,
    "flux_point_source": 40.0,
    "flux_bulge": 80.0,
    "flux_disk": 200.0,
    "flux_bar": 40.0,
    "flux_ring": 60.0,
    "re": 5.0,
    "re_bulge": 2.0,
    "re_disk": 7.0,
    "n": 1.5,
    "n_bulge": 2.0,
    "n_disk": 1.0,
    "q": 0.6,
    "q_bulge": 0.85,
    "q_disk": 0.55,
    "q_bar": 0.4,
    "q_ring": 0.6,
    "theta": 0.6,
    "theta_bulge": 0.2,
    "theta_disk": 0.7,
    "theta_bar": -0.5,
    "theta_ring": 0.7,
    "c0": 0.3,
    "rb": 1.0,
    "gamma": 0.2,
    "alpha": 1.5,
    "h_in_disk": 5.0,
    "h_out_disk": 2.5,
    "rb_disk": 8.0,
    "wb_disk": 1.0,
    "a_bar": 7.0,
    "alpha_bar": 3.0,
    "c0_bar": 0.5,
    "r_ring": 8.0,
    "sigma_ring": 1.5,
    "amplitude_spiral": 0.4,
    "winding_spiral": 2.0,
    "phase_spiral": 0.8,
    "r_in_spiral": 3.0,
    "x0": CENTRE + 0.3,
    "y0": CENTRE - 0.4,
    "background_level": 0.003,
    "background_gradient_x": 1.0e-4,
    "background_gradient_y": -1.0e-4,
}

PRIORS = {
    "q": UniformPrior(0.2, 1.0),
    "n": UniformPrior(0.5, 6.0),
    "theta": UniformPrior(-0.5 * np.pi, 0.5 * np.pi),
    "x0": UniformPrior(CENTRE - 3.0, CENTRE + 3.0),
    "y0": UniformPrior(CENTRE - 3.0, CENTRE + 3.0),
    "c0": UniformPrior(-0.5, 2.0),
    "alpha": UniformPrior(1.0, 5.0),
    "gamma": UniformPrior(0.0, 0.8),
    "wb": UniformPrior(0.5, 4.0),
    "sigma": UniformPrior(1.0, 6.0),
    "amplitude": UniformPrior(0.0, 1.0),
    "winding": UniformPrior(-6.0, 6.0),
    "phase": UniformPrior(0.0, np.pi),
}


def _prior(name: str):
    """Return a wide prior, from the first part of the name."""
    if name.startswith("flux"):
        return LogUniformPrior(1.0, 1.0e4)

    if name.startswith("background"):
        return UniformPrior(-0.1, 0.1) if "level" in name else UniformPrior(-1e-3, 1e-3)

    return PRIORS.get(name, PRIORS.get(name.split("_")[0], LogUniformPrior(0.5, 60.0)))


def _likelihood(data, mask=None, kind="vecchia"):
    if kind == "vecchia":
        return VecchiaCorrelatedGaussianImageLikelihood(
            data,
            np.full(data.shape, NOISE),
            KERNEL,
            np.zeros(data.shape, dtype=bool) if mask is None else mask,
            max_neighbors=8,
            effective_gain=GAIN,
        )

    if kind == "gaussian":
        return GaussianImageLikelihood(data, NOISE, mask)

    return CashImageLikelihood(np.maximum(np.rint(data), 0.0))


def _problem(
    model="bulge_disk",
    *,
    priors=None,
    mask=None,
    kind="vecchia",
    data=None,
    factory=None,
    **options,
) -> ImageInferenceProblem:
    """Return the problem of one synthetic galaxy of a registered model."""
    factory = factory or ObservedModelFactory(
        model, background_model="plane", psf=GaussianPSF(fwhm=2.0)
    )
    names = factory.parameter_names
    periods = parameter_periods(model)

    if data is None:
        rng = np.random.default_rng(5)
        total, source = factory(
            **{name: GALAXY[name] for name in names}
        ).render_prediction((SIDE, SIDE))
        scale = np.sqrt(NOISE**2 + np.maximum(source, 0.0) / GAIN)
        data = total + scale * rng.normal(size=total.shape)

    return ImageInferenceProblem(
        model_factory=factory,
        parameters=ParameterSet(
            [
                Parameter(
                    name,
                    prior=(priors or {}).get(name, _prior(name)),
                    period=periods.get(name),
                )
                for name in names
            ]
        ),
        likelihood=_likelihood(data, mask, kind),
        **options,
    )


def _log_posterior(problem, cube) -> float:
    free = np.setdiff1d(np.arange(problem.ndim), problem.cyclic_coordinates)

    return problem.log_likelihood(problem.prior_transform(cube)) + float(
        np.sum(np.log(cube[free] * (1.0 - cube[free])))
    )


def _check_points(problem, points) -> None:
    for point in points:
        assert point.shape == (problem.ndim,)
        assert np.all((point > 0.0) & (point < 1.0))
        assert np.isfinite(_log_posterior(problem, point))


# The declaration of the models


def _render(model, values):
    return ObservedModelFactory(model, psf=GaussianPSF(fwhm=2.0))(
        background_level=0.0, **values
    ).render_components((SIDE, SIDE))


@pytest.mark.parametrize("model", registered_models())
def test_declaration_matches_the_images_of_the_model(model):
    """Every parameter moves its component only, and a flux scales it."""
    definition = get_model(model)
    values = {name: GALAXY[name] for name in definition.parameter_names}
    base = _render(model, values)

    assert set(base) == {one.name for one in definition.components}

    for one in definition.components:
        doubled = _render(model, {**values, one.amplitude: 2.0 * values[one.amplitude]})
        np.testing.assert_allclose(
            doubled[one.name], 2.0 * base[one.name], rtol=1.0e-9, atol=1.0e-13
        )

        for name in one.parameters:
            moved = _render(model, {**values, name: 1.05 * values[name]})

            for key in base:
                same = np.allclose(moved[key], base[key], rtol=1.0e-9, atol=1.0e-13)
                assert same == (key != one.name), (name, key)

        for name in one.centre:
            moved = _render(model, {**values, name: values[name] + 0.2})
            assert not np.allclose(moved[one.name], base[one.name], rtol=1.0e-6)


def _intrinsic(model, values, one, side=241):
    """Return the image of a component on a wide grid, in a sharp PSF."""
    middle = (side - 1) / 2.0
    values = {**values, one.centre[0]: middle, one.centre[1]: middle}

    return (
        ObservedModelFactory(model, psf=GaussianPSF(fwhm=0.5))(
            background_level=0.0, **values
        ).render_components((side, side))[one.name],
        middle,
    )


def _half_light(image, middle, axis_ratio, angle, flux) -> float:
    """Return the major semi-axis of the ellipse that holds half of the flux."""
    rows, columns = np.indices(image.shape)
    dx, dy = columns - middle, rows - middle
    major = dx * np.cos(angle) + dy * np.sin(angle)
    minor = -dx * np.sin(angle) + dy * np.cos(angle)
    radius = np.hypot(major, minor / axis_ratio).ravel()
    order = np.argsort(radius)
    growth = np.cumsum(image.ravel()[order])

    return float(np.interp(0.5 * flux, growth, radius[order]))


@pytest.mark.parametrize("model", registered_models())
def test_lengths_scale_the_size_and_give_the_half_light_radius(model):
    definition = get_model(model)
    values = {name: GALAXY[name] for name in definition.parameter_names}

    for one in definition.components:
        if not one.lengths:
            continue

        # A profile without a core, without a break and with a thin ring.
        plain = {**values, "gamma": 0.0, "rb": 0.05, "sigma_ring": 1.0}
        plain = {name: plain[name] for name in values}
        plain[one.index] = 1.0 if one.index else None
        plain.pop(None, None)

        if "h_out_disk" in one.lengths:
            plain["h_out_disk"] = plain["h_in_disk"]

        sizes = []

        for factor in (1.0, 1.6):
            scaled = {
                **plain,
                **{name: 2.0 * factor * plain[name] for name in one.lengths},
            }
            image, middle = _intrinsic(model, scaled, one)
            sizes.append(
                _half_light(
                    image,
                    middle,
                    plain[one.axis_ratio],
                    plain[one.position_angle],
                    plain[one.amplitude],
                )
            )

        assert sizes[1] / sizes[0] == pytest.approx(1.6, rel=0.05)
        assert sizes[0] == pytest.approx(
            2.0 * plain[one.lengths[0]] * one.half_light, rel=0.08
        )


def test_declaration_must_account_for_every_parameter_once():
    definition = get_model("bulge_disk")
    bulge, disk = definition.components

    with pytest.raises(ValueError, match="every parameter"):
        replace(definition, components=(bulge,))

    with pytest.raises(ValueError, match="every parameter"):
        replace(definition, components=(bulge, replace(disk, others=("typo",))))

    with pytest.raises(ValueError, match="one name"):
        replace(definition, components=(bulge, replace(disk, name="bulge")))

    with pytest.raises(ValueError, match="one role"):
        replace(bulge, others=("re_bulge",))

    with pytest.raises(ValueError, match="half-light"):
        replace(bulge, half_light=0.0)

    assert replace(definition, components=()).components == ()


def test_components_may_have_centres_of_their_own():
    one = ComponentRoles("one", "f1", ("r1",), centre=("x1", "y1"))
    two = ComponentRoles("two", "f2", ("r2",), centre=("x2", "y2"))
    names = ["f1", "r1", "x1", "y1", "f2", "r2", "x2", "y2"]
    model = ModelDefinition("pair", names, names, "Pair", components=(one, two))

    assert model.components == (one, two)
    assert one.parameters == ("f1", "r1")


# The starting points


@pytest.mark.parametrize(
    "model", ["single_sersic", "sersic_point_source", "bulge_disk", "bulge_disk_ring"]
)
@pytest.mark.parametrize("kind", ["vecchia", "gaussian"])
def test_starting_points_are_finite_deterministic_and_inside(model, kind):
    problem = _problem(model, kind=kind)
    points = problem.starting_points(np.random.default_rng(3), 2)
    again = _problem(model, kind=kind).starting_points(np.random.default_rng(3), 2)

    assert len(points) == 2
    _check_points(problem, points)
    np.testing.assert_array_equal(points, again)

    other = problem.starting_points(np.random.default_rng(4), 2)
    assert not np.array_equal(points, other)

    # The best first, and better than as many random points of the prior.
    values = [_log_posterior(problem, point) for point in points]
    rng = np.random.default_rng(8)
    scan = [
        _log_posterior(problem, rng.uniform(1.0e-9, 1.0, size=problem.ndim))
        for _ in range(32)
    ]
    assert values[0] > max(scan)


def test_starting_points_stay_inside_the_edge():
    problem = _problem()
    points = np.array(problem.starting_points(np.random.default_rng(1), 4))
    free = np.setdiff1d(np.arange(problem.ndim), problem.cyclic_coordinates)
    edge = starting_points.EDGE

    assert np.all((points[:, free] >= edge) & (points[:, free] <= 1.0 - edge))


def test_fluxes_are_solved_at_the_shapes_of_a_point():
    """At the true shapes the solved fluxes are at least as good as the truth."""
    problem = _problem("bulge_disk_ring")
    reader = starting_points.ImageStartingPoints.of(problem, problem.components)
    truth = np.array([GALAXY[name] for name in problem.parameter_names])
    cube = reader._unit_cube(truth)
    np.testing.assert_allclose(problem.prior_transform(cube), truth, rtol=1.0e-9)

    solved, value = reader._solve(cube)
    assert value == pytest.approx(_log_posterior(problem, solved), abs=1.0e-6)
    assert value > _log_posterior(problem, cube) - 0.05
    np.testing.assert_allclose(
        solved[reader._shapes], cube[reader._shapes], atol=1.0e-12
    )


def test_memory_of_the_images_is_bounded(monkeypatch):
    problem = _problem("bulge_disk")
    problem.starting_points(np.random.default_rng(1), 4)
    full = problem.proposal_renders
    pixels = problem.likelihood.n_valid_pixels
    monkeypatch.setattr(starting_points, "MAX_MEMORY", 10 * 4 * 2 * pixels)

    points = problem.starting_points(np.random.default_rng(1), 4)

    assert problem.proposal_renders - full == 10 + 8
    assert len(points) == 4
    _check_points(problem, points)


def test_a_random_sample_of_the_combinations_is_enough(monkeypatch):
    monkeypatch.setattr(starting_points, "MAX_COMBINATIONS", 500)
    problem = _problem("bulge_disk_ring")
    points = problem.starting_points(np.random.default_rng(1), 2)

    assert len(points) == 2
    _check_points(problem, points)


def test_priors_that_exclude_what_the_image_says():
    problem = _problem(
        priors={
            "x0": UniformPrior(CENTRE + 8.0, CENTRE + 9.0),
            "re_disk": LogUniformPrior(40.0, 60.0),
            "q_disk": UniformPrior(0.9, 1.0),
            "theta_disk": UniformPrior(-1.2, -0.9),
            "flux_disk": LogUniformPrior(5.0e3, 1.0e4),
            "n_bulge": NormalPrior(2.0, 0.3),
        }
    )
    points = problem.starting_points(np.random.default_rng(2), 3)

    assert len(points) == 3
    _check_points(problem, points)
    _check_points(
        problem, problem.alternatives(points[0], np.random.default_rng(2))
    )


@pytest.mark.parametrize(
    "case", ["masked centre", "empty", "negative", "one pixel left", "noise"]
)
def test_images_that_say_little(case):
    mask = np.zeros((SIDE, SIDE), dtype=bool)
    data = None

    if case == "masked centre":
        mask[16:25, 16:25] = True
    elif case == "empty":
        data = np.zeros((SIDE, SIDE))
    elif case == "negative":
        data = np.full((SIDE, SIDE), -1.0)
        data[18:23, 18:23] = -2.0
    elif case == "one pixel left":
        mask[:] = True
        mask[4, 5] = False
    else:
        data = np.random.default_rng(1).normal(0.0, NOISE, (SIDE, SIDE))

    problem = _problem(mask=mask, data=data)
    points = problem.starting_points(np.random.default_rng(2), 2)

    assert points
    _check_points(problem, points)
    _check_points(
        problem, problem.alternatives(points[0], np.random.default_rng(2))
    )


# The alternatives to a maximum


@pytest.mark.parametrize(
    ("model", "pairs"),
    [
        ("bulge_disk", 1),
        ("double_sersic", 1),
        ("bulge_broken_disk", 1),
        ("bulge_disk_bar", 3),
        ("bulge_disk_ring", 3),
        ("sersic_point_source", 0),
    ],
)
def test_the_exchange_is_its_own_inverse(model, pairs):
    problem = _problem(model)
    reader = starting_points.ImageStartingPoints.of(problem, problem.components)
    truth = np.array([GALAXY[name] for name in problem.parameter_names])
    cube = reader._unit_cube(truth)
    points = reader.exchanges(cube)

    assert len(points) == pairs

    for index, point in enumerate(points):
        assert not np.allclose(point, cube, atol=1.0e-3)
        np.testing.assert_allclose(reader.exchanges(point)[index], cube, atol=1.0e-9)


def test_the_exchange_swaps_flux_size_and_shape():
    problem = _problem("bulge_broken_disk")
    names = problem.parameter_names
    reader = starting_points.ImageStartingPoints.of(problem, problem.components)
    truth = np.array([GALAXY[name] for name in names])
    (point,) = reader.exchanges(reader._unit_cube(truth))
    new = dict(zip(names, problem.prior_transform(point), strict=True))
    factor = problem.components[1].half_light

    assert new["flux_bulge"] == pytest.approx(GALAXY["flux_disk"])
    assert new["flux_disk"] == pytest.approx(GALAXY["flux_bulge"])
    assert new["re_bulge"] == pytest.approx(factor * GALAXY["h_in_disk"])
    assert new["h_in_disk"] == pytest.approx(GALAXY["re_bulge"] / factor)
    assert new["q_bulge"] == pytest.approx(GALAXY["q_disk"])
    assert new["theta_disk"] == pytest.approx(GALAXY["theta_bulge"])

    # Only the bulge has a Sérsic index, and only the disc has a break.
    for name in ("n_bulge", "h_out_disk", "rb_disk", "wb_disk", "x0", "y0"):
        assert new[name] == pytest.approx(GALAXY[name])


def test_the_exchange_stops_inside_the_prior():
    problem = _problem(priors={"re_bulge": LogUniformPrior(1.0, 3.0)})
    reader = starting_points.ImageStartingPoints.of(problem, problem.components)
    truth = np.array([GALAXY[name] for name in problem.parameter_names])
    (point,) = reader.exchanges(reader._unit_cube(truth))
    index = problem.parameter_names.index("re_bulge")

    assert point[index] == pytest.approx(1.0 - starting_points.EXCHANGE_EDGE)


def test_alternatives_are_the_best_exchange_and_the_faintest_redrawn():
    problem = _problem("bulge_disk_ring")
    names = problem.parameter_names
    reader = starting_points.ImageStartingPoints.of(problem, problem.components)
    truth = np.array([GALAXY[name] for name in names])
    cube = reader._unit_cube(truth)
    points = problem.alternatives(cube, np.random.default_rng(6))
    again = problem.alternatives(cube, np.random.default_rng(6))

    assert len(points) == 2
    _check_points(problem, points)
    np.testing.assert_array_equal(points, again)

    values = [_log_posterior(problem, one) for one in reader.exchanges(cube)]
    assert _log_posterior(problem, points[0]) == pytest.approx(max(values))

    # The ring is the faintest: only its shape, the fluxes and the plane move.
    moved = {names[k] for k in np.flatnonzero(~np.isclose(points[1], cube))}
    assert {"r_ring", "sigma_ring", "q_ring", "theta_ring"} <= moved
    assert not moved & {"re_bulge", "n_bulge", "re_disk", "q_disk", "x0", "y0"}


def test_the_faintest_redrawn_leaves_a_ring_spent_on_noise():
    problem = _problem("bulge_disk_ring")
    names = problem.parameter_names
    reader = starting_points.ImageStartingPoints.of(problem, problem.components)
    truth = np.array([GALAXY[name] for name in names])
    truth[names.index("flux_ring")] = 1.5
    truth[names.index("r_ring")] = 40.0
    cube = reader._unit_cube(truth)
    point = reader.faintest_redrawn(cube, np.random.default_rng(2))

    assert _log_posterior(problem, point) > _log_posterior(problem, cube) + 100.0


# Where the defaults apply


class _Undeclared:
    """A model factory that BayMorph's registry does not know."""

    model_name = "bulge_disk_neighbour"

    def __init__(self):
        self._factory = ObservedModelFactory("bulge_disk", psf=GaussianPSF(fwhm=2.0))
        self.parameter_names = self._factory.parameter_names

    def __call__(self, **values):
        return self._factory(**values)


class _Whole(_Undeclared):
    """The declared model, whose factory renders the whole source only."""

    model_name = "bulge_disk"

    def __call__(self, **values):
        model = super().__call__(**values)

        class Source:
            render = staticmethod(model.render)
            render_prediction = staticmethod(model.render_prediction)

        return Source()


@pytest.mark.parametrize(
    "options",
    [
        {"factory": _Undeclared(), "data": np.ones((SIDE, SIDE))},
        {"factory": _Whole(), "data": np.ones((SIDE, SIDE))},
        {"components": ()},
        {"kind": "cash"},
        {"components": get_model("bulge_disk_ring").components},
    ],
    ids=["not registered", "no components", "empty", "cash", "of another model"],
)
def test_defaults_where_the_model_or_the_likelihood_says_nothing(options):
    problem = _problem(**options)
    cube = np.full(problem.ndim, 0.5)

    assert problem.starting_points(np.random.default_rng(1), 4) is None
    assert problem.alternatives(cube, np.random.default_rng(1)) == []
    assert problem.proposal_renders == 0


def test_a_model_of_one_component_has_no_alternatives():
    problem = _problem("single_sersic")
    cube = np.full(problem.ndim, 0.5)

    assert problem.alternatives(cube, np.random.default_rng(1)) == []


def test_a_problem_says_nothing_by_default():
    class Problem(InferenceProblem):
        ndim = 1
        parameter_names = ["x"]

        def prior_transform(self, cube):
            return cube

        def log_likelihood(self, theta):
            return 0.0

    problem = Problem()
    rng = np.random.default_rng(1)

    assert problem.starting_points(rng, 4) is None
    assert problem.alternatives(np.array([0.5]), rng) == []
    assert problem.signal_to_noise() is None


def test_a_joint_problem_says_nothing():
    for hook in ("starting_points", "alternatives"):
        assert getattr(MultiObservationInferenceProblem, hook) is getattr(
            InferenceProblem, hook
        )


def test_a_pickle_does_not_carry_what_was_read():
    problem = _problem()
    points = problem.starting_points(np.random.default_rng(1), 2)
    copy = pickle.loads(pickle.dumps(problem))

    assert copy.proposal_renders == 0
    np.testing.assert_array_equal(
        copy.starting_points(np.random.default_rng(1), 2), points
    )


# The likelihoods


def test_signal_to_noise_of_the_likelihoods():
    problem = _problem()
    likelihood = problem.likelihood
    data = likelihood.data_values
    expected = np.abs(data) / np.sqrt(NOISE**2 + np.maximum(data, 0.0) / GAIN)

    np.testing.assert_allclose(problem.signal_to_noise(), expected, rtol=1.0e-12)
    np.testing.assert_allclose(
        problem.signal_to_noise(),
        np.abs(data) / likelihood.marginal_scale(np.maximum(likelihood.data, 0.0)),
        rtol=1.0e-12,
    )

    plain = _likelihood(likelihood.data, kind="gaussian")
    np.testing.assert_allclose(plain.signal_to_noise(), np.abs(data) / NOISE)

    joint = MultiObservationLikelihood({"g": likelihood, "r": plain})
    np.testing.assert_array_equal(
        joint.signal_to_noise(),
        np.concatenate([likelihood.signal_to_noise(), plain.signal_to_noise()]),
    )

    cash = _likelihood(likelihood.data, kind="cash")
    assert cash.signal_to_noise() is None
    assert MultiObservationLikelihood({"g": cash, "r": plain}).signal_to_noise() is None


@pytest.mark.parametrize("kind", ["vecchia", "gaussian"])
def test_whitened_images_are_the_changes_of_the_residuals(kind):
    mask = np.zeros((SIDE, SIDE), dtype=bool)
    mask[3:6, 7:9] = True
    problem = _problem(mask=mask, kind=kind)
    likelihood = problem.likelihood
    truth = np.array([GALAXY[name] for name in problem.parameter_names])
    model, source = problem.render_prediction(truth)
    images = np.stack(list(problem.render_components(truth).values()))
    before, _ = likelihood.whitened_residuals(model, source=source)
    whitened = likelihood.whitened_images(images, source=source)

    assert whitened.shape == (likelihood.n_valid_pixels, len(images))

    for column, image in zip(whitened.T, images, strict=True):
        after, _ = likelihood.whitened_residuals(model + image, source=source)
        np.testing.assert_allclose(before - after, column, atol=1.0e-9)

    assert _likelihood(likelihood.data, kind="cash").whitened_images(images) is None
