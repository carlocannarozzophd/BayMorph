"""The two-component models of the JAX likelihood against today's objects.

``double_sersic`` and ``bulge_disk``: their contracts and refusals, the disc's
``b_n``, the native samples and fine boxes of each component and their sums,
the images and the likelihood end to end, the priors and the status bits. With
``r_core`` of each component equal to today's stop ring of that component and
the Gauss-Legendre rule of order 4, the graph is today's rendering: images
within 1e-12 of the peak and of the flux, log-likelihoods within 1e-6 nat.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402
from scipy.special import gammaincinv  # noqa: E402

from baymorph.experimental.jax_likelihood import (  # noqa: E402
    build_jax_likelihood,
    builder,
    effective,
    noise,
    sersic,
)
from baymorph.fitting import Parameter, ParameterSet  # noqa: E402
from baymorph.fitting.image_problem import ImageInferenceProblem  # noqa: E402
from baymorph.fitting.model_factories import ObservedModelFactory  # noqa: E402
from baymorph.fitting.priors import (  # noqa: E402
    BetaPrior,
    FixedPrior,
    LogUniformPrior,
    NormalPrior,
    UniformPrior,
)
from baymorph.likelihood.vecchia_gaussian import (  # noqa: E402
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.models.exponential import ExponentialComponent  # noqa: E402
from baymorph.rendering import sersic_hybrid  # noqa: E402
from baymorph.rendering.effective_psf import fine_box_origin  # noqa: E402
from baymorph.simulation.psf import EmpiricalPSF, GaussianPSF  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _release_compiled_graphs():
    """Free the graphs compiled here once the module is done."""
    yield
    jax.clear_caches()


SIDE = 27
MODELS = ("double_sersic", "bulge_disk")
FAMILIES = (
    "boxy_sersic",
    "core_sersic",
    "bulge_broken_disk",
    "bulge_disk_bar",
    "bulge_disk_ring",
    "bulge_disk_spiral",
)
# The most compact profile of the validated domain as the bulge, an extended
# disc of index 1: today's stop rings are 3 and 1 at every centre below.
BULGE = [3000.0, 1.0, 6.0, 0.25, 0.0]
DISK = {
    "double_sersic": [5000.0, 6.0, 1.0, 0.4, 1.1],
    "bulge_disk": [5000.0, 6.0, 0.4, 1.1],
}
CENTRES = {
    "pixel centre": (13.0, 13.0),
    "native corner": (13.5, 12.5),
    "near the edge": (1.0, SIDE - 2.4),
    "generic": (13.37, 12.81),
}
CENTRE_PRIOR = (0.5, SIDE - 1.5)
BACKGROUND = {"constant": [0.3], "plane": [0.3, 0.01, -0.02]}
# Background, gain and noise of the problem of each model and PSF path; the
# problems of the Gaussian path also take normal priors where they may.
SETTINGS = {
    ("double_sersic", "empirical"): ("plane", 2.0, True),
    ("double_sersic", "gaussian"): ("constant", None, False),
    ("bulge_disk", "empirical"): ("constant", 2.0, False),
    ("bulge_disk", "gaussian"): ("plane", None, True),
}


def _empirical_psf() -> EmpiricalPSF:
    """An empirical PSF whose kernels are an exact effective PSF."""
    gaussian = GaussianPSF(fwhm=2.6)

    return EmpiricalPSF(
        kernel_array=gaussian.kernel(size=15),
        subpixel_kernels=gaussian.subpixel_kernels(size=15),
    )


PSFS = {"empirical": _empirical_psf, "gaussian": lambda: GaussianPSF(fwhm=3.0)}


def _correlation_kernel() -> np.ndarray:
    """The autocorrelation of a Gaussian of 0.6 px, symmetric, centre 1."""
    yy, xx = np.mgrid[-8:9, -8:9]
    smooth = np.exp(-(xx**2 + yy**2) / (2 * 0.6**2))
    kernel = fftconvolve(smooth, smooth[::-1, ::-1], mode="same")
    kernel = kernel / kernel[8, 8]
    kernel = 0.5 * (kernel + kernel[::-1, ::-1])
    kernel[8, 8] = 1.0

    return kernel


def _theta(model, centre, background="constant"):
    return np.array(BULGE + DISK[model] + list(centre) + BACKGROUND[background])


def _prior(name, centre=CENTRE_PRIOR):
    if name.startswith("flux"):
        return LogUniformPrior(10.0, 1e6)
    if name.startswith("re"):
        return LogUniformPrior(1.0, 20.0)
    if name.startswith("n"):
        return UniformPrior(0.2, 6.0)
    if name.startswith("q"):
        return UniformPrior(0.25, 1.0)
    if name.startswith("theta"):
        return UniformPrior(-np.pi / 2, np.pi / 2)
    if name in ("x0", "y0"):
        return UniformPrior(*centre)
    if name == "background_level":
        return UniformPrior(-3.0, 3.0)

    return UniformPrior(-0.1, 0.1)


def _parameters(names, **overrides):
    return ParameterSet(
        [
            Parameter(
                name,
                prior=overrides.get(name, _prior(name)),
                period=np.pi if name.startswith("theta") else None,
            )
            for name in names
        ]
    )


def _problem(model, path, *, background, gain, correlated):
    factory = ObservedModelFactory(model, background_model=background, psf=PSFS[path]())
    truth = _theta(model, CENTRES["generic"], background)
    image = factory(**dict(zip(factory.parameter_names, truth))).render((SIDE, SIDE))
    data = image + np.random.default_rng(23).normal(size=image.shape)
    mask = None

    if correlated:
        mask = np.zeros(image.shape, dtype=bool)
        mask[3:7, 4:14] = True

    likelihood = VecchiaCorrelatedGaussianImageLikelihood(
        data,
        1.0,
        _correlation_kernel() if correlated else np.ones((1, 1)),
        mask,
        max_neighbors=24,
        effective_gain=gain,
    )

    overrides = {}

    if path == "gaussian":
        overrides = {
            "flux_disk": NormalPrior(5000.0, 300.0),
            "background_level": NormalPrior(0.3, 2.0),
        }

    return ImageInferenceProblem(
        model_factory=factory,
        parameters=_parameters(factory.parameter_names, **overrides),
        likelihood=likelihood,
    )


def _stop_ring(component) -> int:
    """Today's stop ring of one component, as its semi-analytic refinement finds it."""
    model = component.scaled(11)
    centre_x, centre_y = np.floor(model.x0 + 0.5), np.floor(model.y0 + 0.5)
    origin = (float(centre_y - 22), float(centre_x - 22))
    block = sersic_hybrid._render_outer_fixed_fast(
        model, (45, 45), origin=origin, integration_order=4
    )
    _, stop, _, _ = sersic_hybrid._apply_automatic_semianalytic_region(
        model,
        block,
        origin=origin,
        unit_flux_pixel_tolerance=1e-4,
        guard_rings=2,
        max_half_width=16,
        epsabs=1e-13,
        epsrel=1e-12,
    )

    return int(stop)


def _today(problem, theta):
    """Today's observed model at ``theta``: the ConvolvedModel."""
    factory = problem.model_factory

    return factory(**dict(zip(factory.parameter_names, theta))).model


def _rings(problem, theta) -> dict[str, int]:
    morphology = _today(problem, theta).model

    return {"bulge": _stop_ring(morphology.bulge), "disk": _stop_ring(morphology.disk)}


@pytest.fixture(scope="module")
def identity_builds():
    """The problem of each model and PSF path, and its identity graphs by rings.

    The graphs of the Gaussian path stay for the tests of the priors and the
    status; those of the empirical path are released when another problem is
    built, so that the graphs of at most three problems are alive at once.
    """
    built = {}

    def get(model, path, rings):
        key = (model, path)

        if key not in built:
            for other in [other for other in built if other[1] == "empirical"]:
                del built[other]

            background, gain, correlated = SETTINGS[key]
            built[key] = (
                _problem(
                    model,
                    path,
                    background=background,
                    gain=gain,
                    correlated=correlated,
                ),
                {},
            )

        problem, graphs = built[key]
        rings_key = tuple(sorted(rings.items()))

        if rings_key not in graphs:
            graphs[rings_key] = build_jax_likelihood(problem, r_core=rings, gl_order=4)

        return problem, graphs[rings_key]

    return get


# ----------------------------------------------------------------- contracts


def test_the_table_of_models_is_today_s_contract() -> None:
    indices = {
        "single_sersic": (2,),
        "double_sersic": (2, 7),
        "sersic_point_source": (2,),
        "bulge_disk": (2,),
    }
    kinds = {
        "single_sersic": ["sersic"],
        "double_sersic": ["sersic", "sersic"],
        "sersic_point_source": ["sersic", "point_source"],
        "bulge_disk": ["sersic", "exponential"],
    }

    assert tuple(builder.MODELS) == tuple(indices)

    for name, spec in builder.MODELS.items():
        factory = ObservedModelFactory(name, psf=GaussianPSF(fwhm=2.5))

        assert spec.morphology == tuple(factory.morphology_parameter_names), name
        assert spec.index_positions == indices[name], name
        assert [component.kind for component in spec.components] == kinds[name]


def _bare_problem(model, parameters=None, **overrides):
    """A problem built without rendering, for the refusals."""
    factory = ObservedModelFactory(model, psf=GaussianPSF(fwhm=2.5))
    likelihood = VecchiaCorrelatedGaussianImageLikelihood(
        np.zeros((SIDE, SIDE)), 1.0, np.ones((1, 1)), effective_gain=2.0
    )

    if parameters is None:
        parameters = _parameters(factory.parameter_names, **overrides)

    return ImageInferenceProblem(
        model_factory=factory,
        parameters=parameters,
        likelihood=likelihood,
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_the_other_families_are_refused(family) -> None:
    names = ObservedModelFactory(family, psf=GaussianPSF(fwhm=2.5)).parameter_names
    problem = _bare_problem(
        family, ParameterSet([Parameter(name, 0.5, 2.0) for name in names])
    )

    with pytest.raises(ValueError, match=family) as raised:
        build_jax_likelihood(problem)

    for model in builder.MODELS:
        assert repr(model) in str(raised.value)


def _shape_names(model):
    names = []

    for component in builder.MODELS[model].extended:
        names += [name for name in (component.n, component.re, component.q) if name]

    return names


PRIOR_REFUSALS = []

for _model in MODELS:
    for _name in _shape_names(_model):
        PRIOR_REFUSALS += [
            (_model, _name, FixedPrior(0.5), "fixed prior"),
            (_model, _name, BetaPrior(2.0, 2.0, 0.3, 0.9), "beta prior"),
            (_model, _name, NormalPrior(0.6, 0.05), "normal prior"),
        ]
        _low, _high = {"n": (0.1, 6.0), "r": (0.5, 20.0), "q": (0.1, 1.0)}[_name[0]]
        PRIOR_REFUSALS.append(
            (_model, _name, UniformPrior(_low, _high), f"prior of {_name}")
        )

        if _name[0] == "n":
            PRIOR_REFUSALS.append(
                (_model, _name, UniformPrior(0.5, 6.5), r"\[0.2, 6\]")
            )


@pytest.mark.parametrize(
    ("model", "name", "prior", "message"),
    PRIOR_REFUSALS,
    ids=[f"{case[0]}-{case[1]}-{case[3]}" for case in PRIOR_REFUSALS],
)
def test_priors_the_graph_does_not_implement_are_refused(
    model, name, prior, message
) -> None:
    with pytest.raises(ValueError, match=message):
        build_jax_likelihood(_bare_problem(model, **{name: prior}))


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(
    ("r_core", "error", "message"),
    [
        ({"bulge": 2}, ValueError, r"missing \['disk'\]"),
        ({"bulge": 2, "disk": 1, "bar": 1}, ValueError, r"unknown \['bar'\]"),
        ({"sersic": 2}, ValueError, "missing"),
        ({"bulge": -1, "disk": 1}, ValueError, "r_core of 'bulge'"),
        ({"bulge": 2, "disk": 23}, ValueError, "r_core of 'disk'"),
        ({"bulge": True, "disk": 1}, TypeError, "r_core of 'bulge'"),
        ({1: 2, "disk": 1}, TypeError, "component names"),
        (2.0, TypeError, "r_core"),
    ],
)
def test_a_mapping_of_r_core_must_name_every_component(
    model, r_core, error, message
) -> None:
    with pytest.raises(error, match=message):
        build_jax_likelihood(_bare_problem(model), r_core=r_core)


# ------------------------------------------------------------------- the disc


def test_the_disc_bn_is_today_s_bit_for_bit(identity_builds) -> None:
    theta = _theta("bulge_disk", CENTRES["generic"], "plane")
    problem, likelihood = identity_builds(
        "bulge_disk", "gaussian", _rings(_bare_problem("bulge_disk"), theta)
    )
    today = ExponentialComponent(flux=1.0, re=1.0, q=1.0, theta=0.0, x0=0.0, y0=0.0)
    record = likelihood.identity["disc_bn"]

    assert record["hex"] == float(today.bn).hex()
    assert record["hex"] == float(gammaincinv(2.0, 0.5)).hex()
    assert float.fromhex(record["hex"]) == record["value"]
    assert _today(problem, theta).model.disk.bn == record["value"]
    assert likelihood.identity["free_indices"] == ["n_bulge"]
    assert [component["kind"] for component in likelihood.identity["components"]] == [
        "sersic",
        "exponential, n = 1",
    ]


# -------------------------------------------------------------------- stages


@pytest.mark.parametrize(
    ("model", "path"), [("double_sersic", "empirical"), ("bulge_disk", "gaussian")]
)
def test_the_samples_and_boxes_of_each_component_and_their_sums_match_today(
    model, path
) -> None:
    background, gain, correlated = SETTINGS[(model, path)]
    problem = _problem(
        model, path, background=background, gain=gain, correlated=correlated
    )
    theta = _theta(model, CENTRES["generic"], background)
    convolved = _today(problem, theta)
    morphology = convolved.model
    rings = _rings(problem, theta)
    spec = builder.MODELS[model]
    kind = "gaussian" if path == "gaussian" else "empirical"
    constants, _ = builder._render_constants(convolved, kind, (SIDE, SIDE), 0)
    renderers = {
        name: effective.make_component_renderer(
            constants, r_core=rings[name], gl_order=4, edge_nodes=16
        )
        for name in rings
    }
    index = {name: position for position, name in enumerate(spec.morphology)}
    disc_bn = float(morphology.disk.bn)

    @jax.jit
    def arrays(values):
        x0, y0 = values[index["x0"]], values[index["y0"]]
        position = effective.box_position(
            x0, y0, jnp.floor(y0 + 0.5), jnp.floor(x0 + 0.5)
        )
        natives, fines = {}, {}

        for component in spec.extended:
            if component.n is None:
                n, bn = 1.0, disc_bn
            else:
                n = values[index[component.n]]
                bn = sersic.sersic_bn(n)

            quantities = effective.sersic_quantities(
                values[index[component.flux]],
                values[index[component.re]],
                n,
                values[index[component.q]],
                values[index[component.angle]],
                bn,
            )
            natives[component.name] = renderers[component.name].native(
                quantities, x0, y0
            )
            fines[component.name] = renderers[component.name].fine(quantities, position)

        return natives, fines

    natives, fines = arrays(jnp.asarray(theta[: len(spec.morphology)]))
    x, y = morphology.centre()
    fine_origin = tuple(float(value) for value in fine_box_origin(x, y))
    box = (sersic.FINE_BOX, sersic.FINE_BOX)
    extended_shape, extended_origin, _, _ = convolved._extended_domain((SIDE, SIDE))

    for name in ("bulge", "disk"):
        component = getattr(morphology, name)
        today = sersic_hybrid.render_sersic_cusp_hybrid(
            component.scaled(11), box, origin=fine_origin
        )

        assert np.max(np.abs(np.asarray(fines[name]) - today)) <= 1e-14 * component.flux

    summed_fine = np.asarray(effective.sum_in_order([fines["bulge"], fines["disk"]]))
    today_fine = morphology.scaled(11).render(
        box, origin=fine_origin, renderer="hybrid_cusp"
    )
    summed_native = np.asarray(
        effective.sum_in_order([natives["bulge"], natives["disk"]])
    )
    today_native = morphology.render(
        extended_shape, origin=extended_origin, renderer="point"
    )

    assert np.max(np.abs(summed_fine - today_fine)) <= 1e-14 * np.max(today_fine)
    assert summed_native.shape == today_native.shape
    assert np.max(np.abs(summed_native - today_native)) <= 1e-14 * np.max(today_native)


# ---------------------------------------------------------------- end to end


@pytest.mark.parametrize("centre", list(CENTRES))
@pytest.mark.parametrize("path", list(PSFS))
@pytest.mark.parametrize("model", MODELS)
def test_the_identity_settings_reproduce_today(
    identity_builds, model, path, centre
) -> None:
    background = SETTINGS[(model, path)][0]
    theta = _theta(model, CENTRES[centre], background)
    rings = _rings(_bare_problem(model), theta)
    problem, likelihood = identity_builds(model, path, rings)
    flux = theta[0] + theta[5]

    # The two components keep different stop rings.
    assert rings == {"bulge": 3, "disk": 1}

    model_image, source = (
        np.asarray(image) for image in likelihood.render_prediction(theta)
    )
    today_model, today_source = problem.render_prediction(theta)

    for image, today in ((model_image, today_model), (source, today_source)):
        assert np.max(np.abs(image - today)) <= 1e-12 * np.max(today)
        assert abs(np.sum(image - today)) <= 1e-12 * flux

    components = likelihood.render_components(theta)
    today_components = _today(problem, theta).render_components((SIDE, SIDE))

    assert sorted(components) == sorted(today_components) == ["bulge", "disk"]

    for name, today in today_components.items():
        image = np.asarray(components[name])

        assert np.max(np.abs(image - today)) <= 1e-12 * np.max(today), name

    assert int(likelihood.status(theta)) == 0
    assert abs(
        float(likelihood.log_likelihood(theta)) - problem.log_likelihood(theta)
    ) <= 1e-6


# ---------------------------------------------------------------- likelihood


@pytest.mark.parametrize(
    ("gain", "background", "correlated"),
    [(2.0, "plane", True), (None, "constant", False), (2.0, "constant", False),
     (None, "plane", True)],
)
@pytest.mark.parametrize("model", MODELS)
def test_the_likelihood_alone_takes_the_whole_source(
    model, gain, background, correlated
) -> None:
    problem = _problem(
        model, "gaussian", background=background, gain=gain, correlated=correlated
    )
    theta = _theta(model, CENTRES["generic"], background)
    model_image, source = problem.render_prediction(theta)
    components = _today(problem, theta).render_components((SIDE, SIDE))
    constants = noise.noise_constants(problem.likelihood)
    value, valid = jax.jit(
        lambda m, s: noise.log_likelihood(constants, m, s)
    )(model_image, source)
    expected = problem.likelihood(model_image, source=source)
    tolerance = 1e-9 * max(1.0, problem.likelihood.n_valid_pixels / 53161)

    # The source of the variance is both components.
    assert np.max(np.abs(source - components["bulge"] - components["disk"])) <= (
        1e-12 * np.max(source)
    )
    assert bool(valid)
    assert abs(float(value) - expected) <= tolerance


# -------------------------------------------------------- priors and status


@pytest.mark.parametrize("model", MODELS)
def test_the_prior_transforms_match_today(identity_builds, model) -> None:
    theta = _theta(model, CENTRES["generic"], SETTINGS[(model, "gaussian")][0])
    problem, likelihood = identity_builds(
        model, "gaussian", _rings(_bare_problem(model), theta)
    )
    kinds = {prior["kind"] for prior in likelihood.identity["priors"]}
    units = np.random.default_rng(5).random((10_000, problem.ndim))
    values = np.asarray(jax.jit(jax.vmap(likelihood.prior_transform))(units))
    expected = np.array([problem.prior_transform(unit) for unit in units])

    assert kinds == {"uniform", "log_uniform", "normal"}
    assert np.all(np.abs(values - expected) <= 1e-15 * np.maximum(np.abs(expected), 1))


INVALID = {
    "double_sersic": [
        ({"flux_bulge": np.nan}, builder.STATUS_NONFINITE_PARAMETER),
        ({"n_disk": np.inf}, builder.STATUS_NONFINITE_PARAMETER),
        ({"flux_disk": -5.0}, builder.STATUS_INVALID_PARAMETER),
        ({"re_disk": 0.0}, builder.STATUS_INVALID_PARAMETER),
        ({"n_bulge": 0.0}, builder.STATUS_INVALID_PARAMETER),
        ({"q_disk": 1.2}, builder.STATUS_INVALID_PARAMETER),
        ({"n_disk": 0.15}, builder.STATUS_OUTSIDE_RANGE),
        ({"n_bulge": 6.5}, builder.STATUS_OUTSIDE_RANGE),
        ({"re_bulge": 0.6}, builder.STATUS_OUTSIDE_RANGE),
        ({"q_disk": 0.15}, builder.STATUS_OUTSIDE_RANGE),
        ({"x0": 500.0}, builder.STATUS_OUTSIDE_RANGE),
        ({"background_level": 1e200}, builder.STATUS_INVALID_QUADRATIC),
        ({"flux_bulge": 1e308}, builder.STATUS_NONFINITE_PIXEL),
    ],
    "bulge_disk": [
        ({"flux_disk": np.nan}, builder.STATUS_NONFINITE_PARAMETER),
        ({"flux_bulge": 0.0}, builder.STATUS_INVALID_PARAMETER),
        ({"re_disk": -1.0}, builder.STATUS_INVALID_PARAMETER),
        ({"q_bulge": 0.0}, builder.STATUS_INVALID_PARAMETER),
        ({"n_bulge": 0.1}, builder.STATUS_OUTSIDE_RANGE),
        ({"re_disk": 0.6}, builder.STATUS_OUTSIDE_RANGE),
        ({"q_disk": 0.1}, builder.STATUS_OUTSIDE_RANGE),
        ({"y0": -400.0}, builder.STATUS_OUTSIDE_RANGE),
        ({"flux_bulge": 1e308}, builder.STATUS_NONFINITE_PIXEL),
    ],
}


@pytest.mark.parametrize("model", MODELS)
def test_invalid_parameters_of_each_component_give_nan_and_their_bits(
    identity_builds, model
) -> None:
    background = SETTINGS[(model, "gaussian")][0]
    valid = _theta(model, CENTRES["generic"], background)
    problem, likelihood = identity_builds(
        model, "gaussian", _rings(_bare_problem(model), valid)
    )
    names = problem.parameter_names

    assert int(likelihood.status(valid)) == 0
    assert np.isfinite(float(likelihood.log_likelihood(valid)))

    for values, bit in INVALID[model]:
        theta = valid.copy()

        for name, value in values.items():
            theta[names.index(name)] = value

        value, gradient = likelihood.value_and_grad(theta)
        log_likelihood = float(likelihood.log_likelihood(theta))

        assert int(likelihood.status(theta)) & bit, (values, bit)
        assert np.isnan(log_likelihood) and log_likelihood != -np.inf
        assert np.isnan(float(value))
        assert np.all(np.isnan(np.asarray(gradient)))

        if bit not in (
            builder.STATUS_NONFINITE_PIXEL,
            builder.STATUS_INVALID_QUADRATIC,
        ):
            assert np.all(np.isnan(np.asarray(likelihood.render_prediction(theta)[0])))

            for image in likelihood.render_components(theta).values():
                assert np.all(np.isnan(np.asarray(image)))
