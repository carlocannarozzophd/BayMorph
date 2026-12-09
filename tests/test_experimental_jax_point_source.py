"""The point source of the JAX likelihood against today's objects.

``sersic_point_source``: the point source is drawn through the PSF and added
to the Sérsic image after its convolutions, as today. Its kernel is today's
``kernel_at``: scipy's cubic spline on scipy's coefficient array for an
empirical PSF, the pixel-integrated Gaussian for a Gaussian PSF. The kernels
and the placed images match today within 1e-14 of their peak; the model end to
end within 1e-12 of the peak and of the flux, and 1e-6 nat.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402

from baymorph.experimental.jax_likelihood import (  # noqa: E402
    build_jax_likelihood,
    builder,
    effective,
    noise,
    point_source,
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
from baymorph.models.sersic import SersicModel  # noqa: E402
from baymorph.observation.effects import render_shifted_psf  # noqa: E402
from baymorph.observation.point_source import PSFPointSourceRenderer  # noqa: E402
from baymorph.rendering import sersic_hybrid  # noqa: E402
from baymorph.simulation.psf import EmpiricalPSF, GaussianPSF  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _release_compiled_graphs():
    """Free the graphs compiled here once the module is done."""
    yield
    jax.clear_caches()


SIDE = 27
MODEL = "sersic_point_source"
SWITCH = 5.0 / 11.0
# Offsets per axis whose phases are 0, -+(5/11 - 1e-9), -+(5/11 + 1e-9) and
# 0.5 or -0.5: the 64 signed pairs.
MAGNITUDES = (0.0, SWITCH - 1e-9, SWITCH + 1e-9, 0.5)
PAIRS = [
    (sign_x * magnitude_x, sign_y * magnitude_y)
    for magnitude_x in MAGNITUDES
    for magnitude_y in MAGNITUDES
    for sign_x in (1.0, -1.0)
    for sign_y in (1.0, -1.0)
]
RANDOM_PAIRS = [
    tuple(pair) for pair in np.random.default_rng(41).uniform(-0.5, 0.5, (20, 2))
]
CENTRES = {
    "pixel centre": (13.0, 13.0),
    "native corner": (13.5, 12.5),
    "near the edge": (1.0, SIDE - 2.4),
    "generic": (13.37, 12.81),
}
CENTRE_PRIOR = (0.5, SIDE - 1.5)
# A compact Sérsic whose stop ring is 1 at every centre above, and a bright
# point source.
SERSIC = [3000.0, 2.0, 1.5, 0.6, 0.4]
POINT_FLUX = 2000.0
BACKGROUND = {"constant": [0.3], "plane": [0.3, 0.01, -0.02]}


def _moffat_psf(size, fwhm=3.0, beta=2.5, zero_ring=False) -> EmpiricalPSF:
    """An EmpiricalPSF of a point-sampled Moffat at each sub-pixel phase.

    A test array, not a PSF model: its outer ring is not zero, unless
    ``zero_ring`` sets it to zero at every phase, as on the library kernels.
    Each phase has unit sum.
    """
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    offsets = np.arange(size, dtype=float) - size // 2
    kernels = np.empty((11, 11, size, size))

    for row in range(11):
        for column in range(11):
            y = offsets[:, None] + (row - 5) / 11.0
            x = offsets[None, :] + (column - 5) / 11.0
            kernel = (1.0 + (x * x + y * y) / alpha**2) ** (-beta)

            if zero_ring:
                kernel[[0, -1], :] = 0.0
                kernel[:, [0, -1]] = 0.0

            kernels[row, column] = kernel / kernel.sum()

    return EmpiricalPSF(kernel_array=kernels[5, 5].copy(), subpixel_kernels=kernels)


KERNELS = {
    "zero ring": lambda: _moffat_psf(25, zero_ring=True),
    "non-zero ring": lambda: _moffat_psf(25),
    "side 211": lambda: _moffat_psf(211, fwhm=2.34),
}
GAUSSIANS = {f"gaussian {fwhm}": fwhm for fwhm in (2.0, 3.5, 6.0)}


def _constants(psf):
    if isinstance(psf, GaussianPSF):
        return point_source.point_source_constants(psf, "gaussian", 25)[0]

    side = psf.subpixel_kernels.shape[-1]

    return point_source.point_source_constants(psf, "empirical", side)[0]


def _today_kernel(psf, phase_x, phase_y):
    if isinstance(psf, GaussianPSF):
        return psf.kernel_at(phase_x, phase_y, size=25)

    return psf.kernel_at(phase_x, phase_y)


def _peak(psf, x0, y0):
    """The peak of the point source's image, wherever it falls: the flux times
    the largest value of today's kernel at the source's phases."""
    phase_x = -(x0 - np.floor(x0 + 0.5))
    phase_y = -(y0 - np.floor(y0 + 0.5))

    return POINT_FLUX * np.max(_today_kernel(psf, phase_x, phase_y))


# ------------------------------------------------------------------ kernels


def test_the_kernels_of_the_tests_have_the_rings_they_claim() -> None:
    def outer_ring(psf):
        kernels = psf.subpixel_kernels

        return max(
            np.max(kernels[:, :, [0, -1], :]),
            np.max(kernels[:, :, :, [0, -1]]),
        )

    assert outer_ring(KERNELS["zero ring"]()) == 0.0
    assert outer_ring(KERNELS["non-zero ring"]()) > 1e-5

    # Across |phase| = 5/11 the outermost samples switch to zero: a jump of
    # the order of the outer ring, which only the second kernel shows.
    for name, jump in (("zero ring", False), ("non-zero ring", True)):
        psf = KERNELS[name]()
        inside = psf.kernel_at(SWITCH - 1e-9, 0.0)
        outside = psf.kernel_at(SWITCH + 1e-9, 0.0)
        change = np.max(np.abs(outside - inside)) / np.max(inside)

        assert (change > 1e-5) == jump, (name, change)


@pytest.mark.parametrize("name", list(KERNELS) + list(GAUSSIANS))
def test_the_kernel_matches_today_at_every_phase(name) -> None:
    psf = KERNELS[name]() if name in KERNELS else GaussianPSF(fwhm=GAUSSIANS[name])
    kernel_at = jax.jit(point_source.make_kernel_at(_constants(psf)))

    for phase_x, phase_y in PAIRS + RANDOM_PAIRS:
        today = _today_kernel(psf, phase_x, phase_y)
        values = np.asarray(kernel_at(phase_x, phase_y))

        assert np.max(np.abs(values - today)) <= 1e-14 * np.max(today), (
            phase_x,
            phase_y,
        )


def _cubic_bspline(distance):
    distance = np.abs(distance)

    return np.where(
        distance < 1.0,
        2.0 / 3.0 - distance**2 + 0.5 * distance**3,
        np.where(distance < 2.0, (2.0 - distance) ** 3 / 6.0, 0.0),
    )


def _rule(coefficients, rows, columns):
    """The evaluation the graph reproduces, in NumPy: a sample outside
    [0, n - 1] on either axis is zero; inside, the cubic B-spline over the
    taps floor(x) - 1 to floor(x) + 2, a tap beyond the edge folded by the
    whole-sample mirror."""
    values = np.zeros(rows.shape)

    def fold(index, length):
        index = np.where(index < 0, -index, index)

        return np.where(index > length - 1, 2 * (length - 1) - index, index)

    for position, (row, column) in enumerate(zip(rows, columns, strict=True)):
        if not (
            0.0 <= row <= coefficients.shape[0] - 1
            and 0.0 <= column <= coefficients.shape[1] - 1
        ):
            continue

        row_taps = np.floor(row) - 1 + np.arange(4)
        column_taps = np.floor(column) - 1 + np.arange(4)
        weights = np.outer(
            _cubic_bspline(row - row_taps),
            _cubic_bspline(column - column_taps),
        )
        block = coefficients[
            fold(row_taps.astype(int), coefficients.shape[0])[:, None],
            fold(column_taps.astype(int), coefficients.shape[1])[None, :],
        ]
        values[position] = np.sum(weights * block)

    return values


def test_scipy_evaluates_the_spline_by_the_rule_the_graph_reproduces() -> None:
    """Pins scipy's map_coordinates (constant mode, no prefilter): if its
    boundary handling changed, today's kernel and the graph would part."""
    rng = np.random.default_rng(43)
    coefficients = rng.normal(size=(7, 10))
    edges = np.array([-1.0, -0.5, 0.0, 6.0, 6.5, 7.0])
    near = np.concatenate([edges, edges - 1e-9, edges + 1e-9])
    columns_near = near * (9.0 / 6.0)
    rows = np.concatenate([rng.uniform(-2.0, 8.0, 2000), np.repeat(near, near.size)])
    columns = np.concatenate(
        [rng.uniform(-2.0, 11.0, 2000), np.tile(columns_near, near.size)]
    )
    today = map_coordinates(
        coefficients,
        [rows, columns],
        order=3,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )

    assert np.max(np.abs(_rule(coefficients, rows, columns) - today)) <= 1e-14 * (
        np.max(np.abs(today))
    )


def _positions(shape, side, seed):
    """Random positions, the anchor switch and positions near and beyond the
    edges of the stamp."""
    rows, columns = shape
    rng = np.random.default_rng(seed)
    centre = (0.5 * (columns - 1), 0.5 * (rows - 1))
    positions = [tuple(rng.uniform(2.0, (columns - 3, rows - 3))) for _ in range(10)]

    for offset in (0.5, 0.5 - 1e-12):
        positions += [
            (centre[0] + offset, centre[1] + 0.21),
            (centre[0] - 0.33, centre[1] + offset),
        ]

    for offset in (-0.49, 0.0, 0.3, 2.0, 5.0):
        positions += [(offset, centre[1] + 0.17), (centre[0] - 0.29, offset)]
        positions += [
            (columns - 1 - offset, centre[1] - 0.13),
            (centre[0] + 0.11, rows - 1 - offset),
        ]

    beyond = 0.5 * side - 2.0
    positions += [
        (-0.99, -0.99),
        (columns - 0.01, rows - 0.01),
        (-beyond, centre[1]),
        (centre[0], rows - 1 + beyond),
    ]

    return positions


@pytest.mark.parametrize(
    ("name", "side"),
    [("zero ring", 31), ("non-zero ring", 31), ("side 211", 101)]
    + [(name, 31) for name in GAUSSIANS],
)
def test_the_placed_image_matches_render_shifted_psf(name, side) -> None:
    psf = KERNELS[name]() if name in KERNELS else GaussianPSF(fwhm=GAUSSIANS[name])
    constants = _constants(psf)
    shape = (side, side)
    positions = _positions(shape, constants.side, seed=len(name))
    xs = [x for x, _ in positions]
    ys = [y for _, y in positions]
    margin = effective.required_margin(shape, (min(ys), max(ys)), (min(xs), max(xs)))
    render = jax.jit(point_source.make_point_source_renderer(constants, shape, margin))

    for x0, y0 in positions:
        today = render_shifted_psf(
            psf=psf, flux=POINT_FLUX, x0=x0, y0=y0, shape=shape, kernel_size=25
        )
        image = np.asarray(render(POINT_FLUX, x0, y0))

        assert np.max(np.abs(image - today)) <= 1e-14 * _peak(psf, x0, y0), (x0, y0)
        # The flux beyond the stamp is lost alike.
        assert abs(np.sum(image) - np.sum(today)) <= 1e-14 * POINT_FLUX, (x0, y0)


def test_a_kernel_larger_than_the_stamp_is_placed_as_today() -> None:
    psf = _moffat_psf(41)
    constants = _constants(psf)
    shape = (25, 25)
    positions = [(12.0, 12.0), (0.3, 24.6), (-3.2, 7.7), (12.51, 11.49)]
    margin = effective.required_margin(shape, (-3.2, 24.6), (-3.2, 24.6))
    render = jax.jit(point_source.make_point_source_renderer(constants, shape, margin))

    assert constants.side > shape[0]

    for x0, y0 in positions:
        today = render_shifted_psf(psf=psf, flux=POINT_FLUX, x0=x0, y0=y0, shape=shape)
        image = np.asarray(render(POINT_FLUX, x0, y0))

        assert np.max(np.abs(image - today)) <= 1e-14 * _peak(psf, x0, y0), (x0, y0)
        assert abs(np.sum(image) - np.sum(today)) <= 1e-14 * POINT_FLUX


def test_the_kernel_derivative_is_the_same_jitted_and_eager() -> None:
    """At the anchor switch and at a phase of 5/11, exact positions."""
    constants = _constants(KERNELS["non-zero ring"]())
    render = point_source.make_point_source_renderer(constants, (31, 31), 16)
    weights = np.random.default_rng(47).normal(size=(31, 31))

    def weighted(centre):
        return jnp.sum(weights * render(POINT_FLUX, centre[0], centre[1]))

    for centre in ((15.5, 14.0), (15.0 + SWITCH, 14.0 - SWITCH)):
        centre = jnp.asarray(centre)
        jitted = np.asarray(jax.jit(jax.grad(weighted))(centre))

        with jax.disable_jit():
            eager = np.asarray(jax.grad(weighted)(centre))

        assert np.all(np.isfinite(jitted))
        assert np.max(np.abs(jitted - eager)) <= 1e-12 * np.max(np.abs(eager))


# ----------------------------------------------------------------- problems


def _correlation_kernel() -> np.ndarray:
    yy, xx = np.mgrid[-8:9, -8:9]
    smooth = np.exp(-(xx**2 + yy**2) / (2 * 0.6**2))
    kernel = fftconvolve(smooth, smooth[::-1, ::-1], mode="same")
    kernel = kernel / kernel[8, 8]
    kernel = 0.5 * (kernel + kernel[::-1, ::-1])
    kernel[8, 8] = 1.0

    return kernel


PSFS = {
    "empirical": lambda: KERNELS["non-zero ring"](),
    "gaussian": lambda: GaussianPSF(fwhm=3.0),
}


def _theta(centre, background="constant"):
    return np.array(SERSIC + [POINT_FLUX] + list(centre) + BACKGROUND[background])


def _prior(name, centre=CENTRE_PRIOR):
    if name.startswith("flux"):
        return LogUniformPrior(10.0, 1e6)
    if name == "re":
        return LogUniformPrior(1.0, 20.0)
    if name == "n":
        return UniformPrior(0.2, 6.0)
    if name == "q":
        return UniformPrior(0.25, 1.0)
    if name == "theta":
        return UniformPrior(-np.pi / 2, np.pi / 2)
    if name in ("x0", "y0"):
        return UniformPrior(*centre)
    if name == "background_level":
        return NormalPrior(0.3, 2.0)

    return UniformPrior(-0.1, 0.1)


def _problem(
    path,
    *,
    background="constant",
    gain=2.0,
    correlated=False,
    psf=None,
    side=SIDE,
    centre=CENTRE_PRIOR,
    truth=None,
    **overrides,
):
    psf = PSFS[path]() if psf is None else psf
    factory = ObservedModelFactory(MODEL, background_model=background, psf=psf)
    names = factory.parameter_names
    truth = _theta(CENTRES["generic"], background) if truth is None else truth
    image = factory(**dict(zip(names, truth))).render((side, side))
    data = image + np.random.default_rng(31).normal(size=image.shape)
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
    parameters = ParameterSet(
        [
            Parameter(
                name,
                prior=overrides.get(name, _prior(name, centre)),
                period=np.pi if name == "theta" else None,
            )
            for name in names
        ]
    )

    return ImageInferenceProblem(
        model_factory=factory,
        parameters=parameters,
        likelihood=likelihood,
    )


def _stop_ring(theta) -> int:
    model = SersicModel(*theta[:5], *theta[6:8]).scaled(11)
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
    factory = problem.model_factory

    return factory(**dict(zip(factory.parameter_names, theta))).model


# ---------------------------------------------------------------- refusals


def test_the_contract_is_today_s() -> None:
    spec = builder.MODELS[MODEL]
    factory = ObservedModelFactory(MODEL, psf=GaussianPSF(fwhm=2.5))

    assert spec.morphology == tuple(factory.morphology_parameter_names)
    assert spec.point_source.flux == "flux_point_source"
    assert spec.index_positions == (2,)


@pytest.mark.parametrize(
    ("name", "prior", "message"),
    [
        ("n", FixedPrior(2.0), "fixed prior"),
        ("re", BetaPrior(2.0, 2.0, 1.0, 5.0), "beta prior"),
        ("q", NormalPrior(0.6, 0.05), "normal prior"),
        ("n", UniformPrior(0.1, 6.0), r"\[0.2, 6\]"),
        ("re", LogUniformPrior(0.5, 20.0), "prior of re"),
        ("q", UniformPrior(0.1, 1.0), "prior of q"),
        ("flux_point_source", FixedPrior(10.0), "fixed prior"),
    ],
)
def test_priors_the_graph_does_not_implement_are_refused(name, prior, message) -> None:
    problem = _problem("gaussian", **{name: prior})

    with pytest.raises(ValueError, match=message):
        build_jax_likelihood(problem)


def test_a_gaussian_point_source_kernel_of_another_side_is_refused(
    monkeypatch,
) -> None:
    problem = _problem("gaussian")
    original = PSFPointSourceRenderer.__init__

    def other_side(self, psf, *, kernel_size=25):
        original(self, psf, kernel_size=31)

    monkeypatch.setattr(PSFPointSourceRenderer, "__init__", other_side)

    with pytest.raises(ValueError, match="side 25"):
        build_jax_likelihood(problem)


@pytest.mark.parametrize(
    ("r_core", "message"),
    [({"bulge": 1}, "missing"), ({"sersic": 1, "point_source": 1}, "unknown")],
)
def test_r_core_maps_the_one_sersic_component(r_core, message) -> None:
    with pytest.raises(ValueError, match=message):
        build_jax_likelihood(_problem("gaussian"), r_core=r_core)


# ---------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def identity():
    """The problem of each PSF path and its identity graph, built once."""
    built = {}

    def get(path):
        if path not in built:
            background = "plane" if path == "empirical" else "constant"
            problem = _problem(
                path,
                background=background,
                gain=2.0 if path == "empirical" else None,
                correlated=path == "empirical",
            )
            rings = {_stop_ring(_theta(centre)) for centre in CENTRES.values()}

            assert rings == {1}

            built[path] = (
                problem,
                build_jax_likelihood(problem, r_core={"sersic": 1}, gl_order=4),
                background,
            )

        return built[path]

    return get


@pytest.mark.parametrize("centre", list(CENTRES))
@pytest.mark.parametrize("path", list(PSFS))
def test_the_identity_settings_reproduce_today(identity, path, centre) -> None:
    problem, likelihood, background = identity(path)
    theta = _theta(CENTRES[centre], background)
    flux = theta[0] + theta[5]
    model_image, source = (
        np.asarray(image) for image in likelihood.render_prediction(theta)
    )
    today_model, today_source = problem.render_prediction(theta)

    for image, today in ((model_image, today_model), (source, today_source)):
        assert np.max(np.abs(image - today)) <= 1e-12 * np.max(today)
        assert abs(np.sum(image - today)) <= 1e-12 * flux

    # Each component alone, the point source included, as today's.
    components = likelihood.render_components(theta)
    today_components = _today(problem, theta).render_components((SIDE, SIDE))

    assert sorted(components) == sorted(today_components) == [
        "point_source",
        "sersic",
    ]

    for name, today in today_components.items():
        image = np.asarray(components[name])

        assert np.max(np.abs(image - today)) <= 1e-12 * np.max(today), name

    assert int(likelihood.status(theta)) == 0
    assert abs(
        float(likelihood.log_likelihood(theta)) - problem.log_likelihood(theta)
    ) <= 1e-6


def test_a_kernel_larger_than_the_stamp_is_accepted_end_to_end() -> None:
    side = 25
    truth = np.array(SERSIC + [POINT_FLUX, 12.37, 11.81, 0.3])
    problem = _problem(
        "empirical", psf=_moffat_psf(41), side=side, centre=(9.0, 15.0), truth=truth
    )
    likelihood = build_jax_likelihood(
        problem, r_core={"sersic": _stop_ring(truth)}, gl_order=4
    )
    model_image = np.asarray(likelihood.render_prediction(truth)[0])
    today = problem.render_prediction(truth)[0]

    assert likelihood.identity["point_source"]["kernel_side"] == 41 > side
    assert np.max(np.abs(model_image - today)) <= 1e-12 * np.max(today)
    assert abs(np.sum(model_image - today)) <= 1e-12 * (truth[0] + truth[5])
    assert abs(
        float(likelihood.log_likelihood(truth)) - problem.log_likelihood(truth)
    ) <= 1e-6

    del likelihood
    gc.collect()


# ---------------------------------------------------------------- likelihood


@pytest.mark.parametrize(
    ("gain", "background", "correlated"),
    [(2.0, "plane", True), (None, "constant", False), (2.0, "constant", False),
     (None, "plane", True)],
)
def test_the_likelihood_alone_takes_the_point_source_in_the_source(
    gain, background, correlated
) -> None:
    problem = _problem(
        "gaussian", background=background, gain=gain, correlated=correlated
    )
    theta = _theta(CENTRES["generic"], background)
    model_image, source = problem.render_prediction(theta)
    components = _today(problem, theta).render_components((SIDE, SIDE))
    constants = noise.noise_constants(problem.likelihood)
    value, valid = jax.jit(
        lambda m, s: noise.log_likelihood(constants, m, s)
    )(model_image, source)
    expected = problem.likelihood(model_image, source=source)
    tolerance = 1e-9 * max(1.0, problem.likelihood.n_valid_pixels / 53161)

    # The source of the variance is the Sérsic and the point source.
    assert np.max(
        np.abs(source - components["sersic"] - components["point_source"])
    ) <= 1e-12 * np.max(source)
    assert bool(valid)
    assert abs(float(value) - expected) <= tolerance


# ----------------------------------------------------------------- gradients


def _steps(names, theta):
    steps = 1e-5 * np.maximum(np.abs(theta), 1.0)
    steps[[names.index("x0"), names.index("y0")]] = 1e-5

    return steps


def _gradient(likelihood, theta):
    return np.asarray(likelihood.value_and_grad(theta)[1])


def _qualifies(names, theta, steps) -> bool:
    """At least 1e-3 px from every native pixel centre; more than ten steps
    from every fine-cell edge line of the centre and from the lines
    k -+ 5/11 where the outermost samples of the empirical kernel switch."""
    x0, y0 = theta[names.index("x0")], theta[names.index("y0")]

    if np.hypot(x0 - np.round(x0), y0 - np.round(y0)) < 1e-3:
        return False

    for name in ("x0", "y0"):
        value = theta[names.index(name)]
        step = steps[names.index(name)]
        fine = sersic.SUBPIXEL_FACTOR * (value + 0.5) - 0.5
        anchor = np.floor(value + 0.5)

        if abs(fine - np.floor(fine) - 0.5) / sersic.SUBPIXEL_FACTOR <= 10.0 * step:
            return False

        if min(abs(value - anchor - SWITCH), abs(value - anchor + SWITCH)) <= (
            10.0 * step
        ):
            return False

    return True


POINTS = [
    _theta((13.27, 12.81)),
    _theta((13.27, 12.81)) * np.array([1.01, 0.98, 1.03, 1.02, 1.1, 0.97, 1, 1, 0.5])
    + np.array([0, 0, 0, 0, 0, 0, 0.012, -0.014, 0]),
]


class TestGradients:
    """The candidate and identity graphs with an empirical PSF whose outer
    ring is not zero."""

    @pytest.fixture(scope="class")
    def problem(self):
        return _problem("empirical", centre=(10.0, 16.0))

    @pytest.fixture(scope="class")
    def candidate(self, problem):
        likelihood = build_jax_likelihood(problem)
        yield likelihood
        del likelihood
        gc.collect()

    @pytest.fixture(scope="class")
    def sigma(self, problem, candidate):
        names = problem.parameter_names
        theta = POINTS[0]
        columns = []

        for index, step in enumerate(_steps(names, theta)):
            offset = np.zeros(theta.size)
            offset[index] = step
            difference = _gradient(candidate, theta + offset) - _gradient(
                candidate, theta - offset
            )
            columns.append(difference / (2.0 * step))

        hessian = np.array(columns)
        variances = np.diag(np.linalg.inv(-0.5 * (hessian + hessian.T)))

        assert np.all(variances > 0.0)

        return np.sqrt(variances)

    @pytest.mark.parametrize("point", range(len(POINTS)))
    def test_the_gradient_matches_richardson_differences(
        self, problem, candidate, sigma, point
    ) -> None:
        """Every parameter, the point-source flux and the centre included."""
        names = problem.parameter_names
        theta = POINTS[point]
        steps = _steps(names, theta)

        assert _qualifies(names, theta, steps)

        gradient = _gradient(candidate, theta)

        def value(offset):
            return float(candidate.log_likelihood(theta + offset))

        for index, step in enumerate(steps):
            offset = np.zeros(theta.size)
            offset[index] = step
            wide = (value(offset) - value(-offset)) / (2.0 * step)
            narrow = (value(offset / 2) - value(-offset / 2)) / step
            scaled = (4.0 * narrow - wide) / 3.0 * sigma[index]

            assert abs(gradient[index] * sigma[index] - scaled) <= 1e-6 * max(
                abs(scaled), 1.0
            ), names[index]

    def test_the_identity_gradient_matches_today_central_differences(
        self, problem, sigma
    ) -> None:
        names = problem.parameter_names
        theta = POINTS[0]
        steps = _steps(names, theta)
        stop = _stop_ring(theta)
        likelihood = build_jax_likelihood(problem, r_core=stop, gl_order=4)
        gradient = _gradient(likelihood, theta)

        assert _qualifies(names, theta, steps)

        for index, step in enumerate(steps):
            offset = np.zeros(theta.size)
            offset[index] = step

            # Today's stop ring is the same over the stencil.
            assert _stop_ring(theta + offset) == stop, names[index]
            assert _stop_ring(theta - offset) == stop, names[index]

            difference = problem.log_likelihood(
                theta + offset
            ) - problem.log_likelihood(theta - offset)
            scaled = difference / (2.0 * step) * sigma[index]

            assert abs(gradient[index] * sigma[index] - scaled) <= 1e-5 * max(
                abs(scaled), 1.0
            ), names[index]

        del likelihood
        gc.collect()

    @pytest.mark.parametrize(
        "position",
        [(13.0, 13.0), (13.5, 12.5), (13.0 + SWITCH, 12.0 - SWITCH)],
        ids=["pixel centre", "native corner", "phase switch"],
    )
    def test_the_gradient_is_finite_at_exact_positions(
        self, problem, candidate, position
    ) -> None:
        theta = POINTS[0].copy()
        names = problem.parameter_names
        theta[[names.index("x0"), names.index("y0")]] = position
        value, gradient = candidate.value_and_grad(theta)

        assert np.isfinite(float(value))
        assert np.all(np.isfinite(np.asarray(gradient)))

    @pytest.mark.parametrize(
        ("flux", "bit"),
        [
            (0.0, builder.STATUS_INVALID_PARAMETER),
            (-5.0, builder.STATUS_INVALID_PARAMETER),
            (np.nan, builder.STATUS_NONFINITE_PARAMETER),
        ],
    )
    def test_an_invalid_point_source_flux_gives_nan_and_its_bit(
        self, problem, candidate, flux, bit
    ) -> None:
        theta = POINTS[0].copy()
        theta[problem.parameter_names.index("flux_point_source")] = flux
        value, gradient = candidate.value_and_grad(theta)
        log_likelihood = float(candidate.log_likelihood(theta))

        assert int(candidate.status(theta)) & bit
        assert np.isnan(log_likelihood) and log_likelihood != -np.inf
        assert np.isnan(float(value))
        assert np.all(np.isnan(np.asarray(gradient)))
        assert np.all(np.isnan(np.asarray(candidate.render_prediction(theta)[0])))

        for image in candidate.render_components(theta).values():
            assert np.all(np.isnan(np.asarray(image)))

    def test_the_point_source_flux_has_no_range(self, problem, candidate) -> None:
        theta = POINTS[0].copy()
        theta[problem.parameter_names.index("flux_point_source")] = 1e-6

        assert int(candidate.status(theta)) == 0
        assert np.isfinite(float(candidate.log_likelihood(theta)))
