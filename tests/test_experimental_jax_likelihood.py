"""The JAX likelihood, its priors and its refusals against today's objects."""

from __future__ import annotations

import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402
from scipy.stats import norm  # noqa: E402

from baymorph.experimental.jax_likelihood import (  # noqa: E402
    build_jax_likelihood,
    builder,
    noise,
)
from baymorph.fitting import Parameter, ParameterSet  # noqa: E402
from baymorph.fitting.fast import _Evaluator  # noqa: E402
from baymorph.fitting.image_problem import ImageInferenceProblem  # noqa: E402
from baymorph.fitting.model_factories import ObservedModelFactory  # noqa: E402
from baymorph.fitting.priors import (  # noqa: E402
    BetaPrior,
    FixedPrior,
    LogUniformPrior,
    NormalPrior,
    UniformPrior,
)
from baymorph.likelihood import GaussianImageLikelihood  # noqa: E402
from baymorph.likelihood.vecchia_gaussian import (  # noqa: E402
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.models.sersic import SersicModel  # noqa: E402
from baymorph.observation.convolved import ConvolvedModel  # noqa: E402
from baymorph.rendering import sersic_hybrid  # noqa: E402
from baymorph.simulation.psf import EmpiricalPSF, GaussianPSF  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _release_compiled_graphs():
    """Free the graphs compiled here once the module is done."""
    yield
    jax.clear_caches()


SIDE = 25
TRUTH = np.array([2500.0, 1.5, 2.5, 0.6, 0.4, 12.3, 11.8, 0.2])
PLANE_TRUTH = np.concatenate([TRUTH, [0.02, -0.01]])


def _correlation_kernel() -> np.ndarray:
    yy, xx = np.mgrid[-8:9, -8:9]
    smooth = np.exp(-(xx**2 + yy**2) / (2 * 0.6**2))
    kernel = fftconvolve(smooth, smooth[::-1, ::-1], mode="same")
    kernel = kernel / kernel[8, 8]
    kernel = 0.5 * (kernel + kernel[::-1, ::-1])
    kernel[8, 8] = 1.0

    return kernel


def _priors(background="constant", **overrides):
    priors = {
        "flux": LogUniformPrior(10.0, 1e6),
        "re": LogUniformPrior(1.0, 20.0),
        "n": UniformPrior(0.5, 6.0),
        "q": UniformPrior(0.25, 1.0),
        "theta": UniformPrior(-np.pi / 2, np.pi / 2),
        "x0": UniformPrior(9.0, 15.0),
        "y0": UniformPrior(9.0, 15.0),
        "background_level": UniformPrior(-3.0, 3.0),
    }

    if background == "plane":
        priors["background_gradient_x"] = UniformPrior(-0.1, 0.1)
        priors["background_gradient_y"] = UniformPrior(-0.1, 0.1)

    priors.update(overrides)

    return priors


def _problem(
    *,
    background="constant",
    gain=2.0,
    correlated=False,
    masked=False,
    psf=None,
    priors=None,
    truth=None,
    include_normalization=True,
):
    psf = GaussianPSF(fwhm=2.5) if psf is None else psf
    factory = ObservedModelFactory(
        "single_sersic", background_model=background, psf=psf
    )
    priors = _priors(background) if priors is None else priors
    parameters = ParameterSet(
        [
            Parameter(name, prior=prior, period=np.pi if name == "theta" else None)
            for name, prior in priors.items()
        ]
    )

    if truth is None:
        truth = PLANE_TRUTH if background == "plane" else TRUTH

    image = factory(**dict(zip(factory.parameter_names, truth))).render(
        (SIDE, SIDE)
    )
    data = image + np.random.default_rng(11).normal(size=image.shape)
    mask = None

    if masked:
        mask = np.zeros(image.shape, dtype=bool)
        mask[2:6, 3:13] = True

    likelihood = VecchiaCorrelatedGaussianImageLikelihood(
        data,
        1.0,
        _correlation_kernel() if correlated else np.ones((1, 1)),
        mask,
        max_neighbors=24,
        effective_gain=gain,
        include_normalization=include_normalization,
    )

    return ImageInferenceProblem(
        model_factory=factory,
        parameters=parameters,
        likelihood=likelihood,
    )


def _today_stop_ring(theta) -> int:
    model = SersicModel(*theta[:7]).scaled(11)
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


@pytest.fixture(scope="module")
def mixed():
    """A problem with every implemented prior, and its JAX likelihood."""
    priors = _priors(
        x0=NormalPrior(12.0, 0.4),
        background_level=NormalPrior(0.5, 2.0),
    )
    problem = _problem(priors=priors, correlated=True, masked=True)

    return problem, build_jax_likelihood(problem, r_core=2, gl_order=4, chunk=2)


# ---------------------------------------------------------------- likelihood


@pytest.mark.parametrize("gain", [None, 2.0])
@pytest.mark.parametrize("background", ["constant", "plane"])
@pytest.mark.parametrize("correlated", [False, True])
def test_the_likelihood_alone_matches_today(gain, background, correlated) -> None:
    problem = _problem(
        background=background,
        gain=gain,
        correlated=correlated,
        masked=correlated,
    )
    theta = PLANE_TRUTH if background == "plane" else TRUTH
    model, source = problem.render_prediction(theta * 1.01)
    constants = noise.noise_constants(problem.likelihood)
    value, valid = jax.jit(
        lambda m, s: noise.log_likelihood(constants, m, s)
    )(model, source)
    expected = problem.likelihood(model, source=source)
    tolerance = 1e-9 * max(1.0, problem.likelihood.n_valid_pixels / 53161)

    assert bool(valid)
    assert abs(float(value) - expected) <= tolerance
    # A delta kernel has links of zero weight only, which cost nothing.
    assert (constants.links > 0) == correlated


def test_the_padded_links_keep_the_csr_order_without_zero_weights() -> None:
    indptr = np.array([0, 3, 3, 5])
    indices = np.array([4, 1, 2, 0, 7])
    weights = np.array([0.5, 0.0, -0.25, 0.0, 0.0])
    padded_indices, padded_weights = noise.padded_links(indptr, indices, weights)

    np.testing.assert_array_equal(padded_indices, [[4, 2], [0, 0], [0, 0]])
    np.testing.assert_array_equal(padded_weights, [[0.5, -0.25], [0, 0], [0, 0]])
    assert padded_indices.dtype == np.int32


# -------------------------------------------------------------------- priors


def test_the_prior_transforms_match_today(mixed) -> None:
    problem, likelihood = mixed
    units = np.random.default_rng(5).random((10_000, problem.ndim))
    values = np.asarray(jax.jit(jax.vmap(likelihood.prior_transform))(units))
    expected = np.array([problem.prior_transform(unit) for unit in units])

    assert np.all(np.abs(values - expected) <= 1e-15 * np.maximum(np.abs(expected), 1))


@pytest.mark.parametrize(
    "end",
    [0.0, np.nextafter(0.0, 1.0), 1.0, np.nextafter(1.0, 0.0)],
)
def test_the_clip_ends_of_the_normal_prior_match_today(mixed, end) -> None:
    problem, likelihood = mixed
    unit = np.full(problem.ndim, end)
    values = np.asarray(likelihood.prior_transform(unit))
    expected = problem.prior_transform(unit)

    assert np.all(np.abs(values - expected) <= 1e-15 * np.maximum(np.abs(expected), 1))


def test_a_subnormal_coordinate_of_a_normal_prior_gives_the_lower_clip_end(
    mixed,
) -> None:
    problem, likelihood = mixed
    position = problem.parameter_names.index("background_level")
    unit = np.full(problem.ndim, 0.5)
    unit[position] = 1e-320
    value = float(likelihood.prior_transform(unit)[position])

    assert value == 0.5 + 2.0 * float(norm.ppf(np.nextafter(0.0, 1.0)))


@pytest.mark.parametrize("bad", [-0.1, 1.1, np.nan, np.inf])
def test_a_coordinate_outside_the_cube_gives_nan(mixed, bad) -> None:
    problem, likelihood = mixed
    unit = np.full(problem.ndim, 0.5)
    unit[3] = bad
    values = np.asarray(likelihood.prior_transform(unit))

    assert np.isnan(values[3])
    assert np.all(np.isfinite(np.delete(values, 3)))


# ------------------------------------------------------- fast mode and batch


def test_the_logit_posterior_matches_the_fast_mode() -> None:
    problem = _problem(background="plane", correlated=True, masked=True)
    evaluator = _Evaluator(problem, None, 1)
    evaluator.shift[problem.cyclic_coordinates[0]] = 0.3
    z = np.array([-0.08, -1.86, -0.56, -0.13, 0.7, 0.2, -0.13, 0.13, 0.4, -0.2])
    expected, _, theta = evaluator(z[None, :])
    likelihood = build_jax_likelihood(
        problem, r_core=_today_stop_ring(theta[0]), gl_order=4
    )
    value, gradient = likelihood.log_posterior_logit(z, evaluator.shift)

    assert abs(float(value) - expected[0]) <= 1e-6
    assert np.all(np.isfinite(np.asarray(gradient)))

    outside = z.copy()
    outside[0] = 40.0
    value, gradient = likelihood.log_posterior_logit(outside, evaluator.shift)

    assert evaluator(outside[None, :])[0][0] == -np.inf
    assert float(value) == -np.inf
    assert np.all(np.isnan(np.asarray(gradient)))


def test_a_batch_is_padded_chunked_and_trimmed(mixed) -> None:
    problem, likelihood = mixed
    rows = np.array(
        [problem.prior_transform(np.full(problem.ndim, value)) for value in
         (0.3, 0.4, 0.5, 0.6, 0.7)]
    )
    rows[3, 0] = -1.0
    values = np.asarray(likelihood.batch_log_likelihood(rows))
    single = np.array([float(likelihood.log_likelihood(row)) for row in rows])

    assert values.shape == (5,)
    assert np.isnan(values[3]) and np.isnan(single[3])
    assert np.allclose(np.delete(values, 3), np.delete(single, 3), rtol=1e-13, atol=0)
    assert likelihood.batch_log_likelihood(np.zeros((0, problem.ndim))).shape == (0,)


# ------------------------------------------------------------------ failure


def test_invalid_parameters_give_nan_and_their_status_bits(mixed) -> None:
    problem, likelihood = mixed
    names = problem.parameter_names
    valid = np.asarray(problem.prior_transform(np.full(problem.ndim, 0.5)))

    def changed(**values):
        theta = valid.copy()

        for name, value in values.items():
            theta[names.index(name)] = value

        return theta

    cases = [
        (changed(flux=np.nan), builder.STATUS_NONFINITE_PARAMETER),
        (changed(flux=-5.0), builder.STATUS_INVALID_PARAMETER),
        (changed(q=1.2), builder.STATUS_INVALID_PARAMETER),
        (changed(n=0.15), builder.STATUS_OUTSIDE_RANGE),
        (changed(n=6.5), builder.STATUS_OUTSIDE_RANGE),
        (changed(re=0.6), builder.STATUS_OUTSIDE_RANGE),
        (changed(q=0.15), builder.STATUS_OUTSIDE_RANGE),
        (changed(x0=500.0), builder.STATUS_OUTSIDE_RANGE),
        (changed(background_level=1e200), builder.STATUS_INVALID_QUADRATIC),
        (changed(flux=1e308), builder.STATUS_NONFINITE_PIXEL),
    ]

    assert int(likelihood.status(valid)) == 0
    assert np.isfinite(float(likelihood.log_likelihood(valid)))

    for theta, bit in cases:
        value, gradient = likelihood.value_and_grad(theta)

        assert int(likelihood.status(theta)) & bit, (theta, bit)
        assert np.isnan(float(likelihood.log_likelihood(theta)))
        assert np.isnan(float(value))
        assert np.all(np.isnan(np.asarray(gradient)))
        assert np.all(np.isnan(np.asarray(likelihood.render_prediction(theta)[0]))) or (
            bit in (builder.STATUS_NONFINITE_PIXEL, builder.STATUS_INVALID_QUADRATIC)
        )


def test_inputs_of_another_dtype_or_shape_are_refused(mixed) -> None:
    problem, likelihood = mixed
    theta = np.asarray(problem.prior_transform(np.full(problem.ndim, 0.5)))

    with pytest.raises(TypeError, match="float64"):
        likelihood.log_likelihood(theta.astype(np.float32))

    with pytest.raises(ValueError, match="shape"):
        likelihood.log_likelihood(theta[:-1])

    with pytest.raises(ValueError, match="shape"):
        likelihood.batch_log_likelihood(theta)


def test_double_precision_is_required(mixed) -> None:
    problem, likelihood = mixed
    theta = np.asarray(problem.prior_transform(np.full(problem.ndim, 0.5)))

    with jax.enable_x64(False):
        with pytest.raises(RuntimeError, match="jax_enable_x64"):
            build_jax_likelihood(problem)

        with pytest.raises(RuntimeError, match="jax_enable_x64"):
            likelihood.log_likelihood(theta)


def test_the_identity_record_names_the_graph(mixed) -> None:
    problem, likelihood = mixed
    identity = likelihood.identity

    assert (identity["r_core"], identity["gl_order"], identity["edge_nodes"]) == (
        2,
        4,
        16,
    )
    assert identity["hessian_step_relative"] == 1e-5
    assert "central differences" in identity["hessian_method"]
    assert identity["rendering_convention"]
    assert identity["n_range"] == [0.2, 6.0]
    assert all(len(value) == 64 for value in identity["constants_sha256"].values())
    assert {"kernel_transform", "polyphase_spectra", "data"} <= set(
        identity["constants_sha256"]
    )


# ------------------------------------------------------------------ refusals


class _PlainPSF:
    """A PSF without the pixel response, as a problem may apply it."""

    includes_pixel_response = False

    def kernel(self, size=None):
        return np.ones((3, 3)) / 9.0


def _bare_problem(factory, parameters, likelihood=None, psf=None):
    """A problem built without rendering, for the refusals."""
    if likelihood is None:
        likelihood = VecchiaCorrelatedGaussianImageLikelihood(
            np.zeros((SIDE, SIDE)), 1.0, np.ones((1, 1)), effective_gain=2.0
        )

    return ImageInferenceProblem(
        model_factory=factory,
        parameters=parameters,
        likelihood=likelihood,
        psf=psf,
    )


def _factory(model_name="single_sersic", psf=None):
    psf = GaussianPSF(fwhm=2.5) if psf is None else psf

    return ObservedModelFactory(model_name, psf=psf)


def _sersic_parameters(**overrides):
    priors = _priors(**overrides)

    return ParameterSet(
        [Parameter(name, prior=prior) for name, prior in priors.items()]
    )


def _uniform_parameters(names):
    return ParameterSet([Parameter(name, 0.5, 2.0) for name in names])


def _renamed():
    priors = _priors()
    priors["flux_total"] = priors.pop("flux")

    return ParameterSet(
        [Parameter(name, prior=prior) for name, prior in priors.items()]
    )


REFUSALS = {
    "model": (
        lambda: _bare_problem(
            _factory("double_sersic"),
            _uniform_parameters(_factory("double_sersic").parameter_names),
        ),
        "single_sersic",
    ),
    "psf without sub-pixel kernels": (
        lambda: _bare_problem(
            _factory(psf=EmpiricalPSF(GaussianPSF(fwhm=2.5).kernel(size=15))),
            _sersic_parameters(),
        ),
        "sub-pixel kernels",
    ),
    "problem psf": (
        lambda: _bare_problem(_factory(), _sersic_parameters(), psf=_PlainPSF()),
        "its own PSF",
    ),
    "likelihood": (
        lambda: _bare_problem(
            _factory(),
            _sersic_parameters(),
            GaussianImageLikelihood(
                data=np.zeros((SIDE, SIDE)), noise=np.ones((SIDE, SIDE))
            ),
        ),
        "VecchiaCorrelatedGaussianImageLikelihood",
    ),
    "normalization": (
        lambda: _bare_problem(
            _factory(),
            _sersic_parameters(),
            VecchiaCorrelatedGaussianImageLikelihood(
                np.zeros((SIDE, SIDE)),
                1.0,
                np.ones((1, 1)),
                include_normalization=False,
            ),
        ),
        "normalization",
    ),
    "beta prior": (
        lambda: _bare_problem(
            _factory(), _sersic_parameters(n=BetaPrior(2.0, 2.0, 0.5, 6.0))
        ),
        "beta prior",
    ),
    "fixed prior": (
        lambda: _bare_problem(_factory(), _sersic_parameters(theta=FixedPrior(0.3))),
        "fixed prior",
    ),
    "n below the range": (
        lambda: _bare_problem(_factory(), _sersic_parameters(n=UniformPrior(0.1, 6.0))),
        r"\[0.2, 6\]",
    ),
    "n above the range": (
        lambda: _bare_problem(_factory(), _sersic_parameters(n=UniformPrior(0.5, 6.5))),
        r"\[0.2, 6\]",
    ),
    "normal prior on n": (
        lambda: _bare_problem(_factory(), _sersic_parameters(n=NormalPrior(3.0, 0.1))),
        "normal prior",
    ),
    "re below 1 px": (
        lambda: _bare_problem(
            _factory(), _sersic_parameters(re=LogUniformPrior(0.5, 20.0))
        ),
        "prior of re",
    ),
    "q below the range": (
        lambda: _bare_problem(_factory(), _sersic_parameters(q=UniformPrior(0.1, 1.0))),
        "prior of q",
    ),
    "unknown name": (lambda: _bare_problem(_factory(), _renamed()), "flux_total"),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_what_the_graph_does_not_implement_is_refused(case) -> None:
    make, message = REFUSALS[case]

    with pytest.raises(ValueError, match=message):
        build_jax_likelihood(make())


def test_another_background_is_refused() -> None:
    problem = _problem()
    problem.model_factory.background_model = "spline"

    with pytest.raises(ValueError, match="constant and plane"):
        build_jax_likelihood(problem)


def test_a_gaussian_kernel_of_another_side_is_refused(monkeypatch) -> None:
    problem = _problem()
    monkeypatch.setattr(ConvolvedModel, "kernel_size", property(lambda self: 31))

    with pytest.raises(ValueError, match="side 25"):
        build_jax_likelihood(problem)


def test_the_ends_of_the_range_of_n_are_accepted() -> None:
    likelihood = build_jax_likelihood(
        _bare_problem(_factory(), _sersic_parameters(n=UniformPrior(0.2, 6.0)))
    )

    assert likelihood.identity["n_range"] == [0.2, 6.0]


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"r_core": -1}, ValueError),
        ({"r_core": 23}, ValueError),
        ({"r_core": True}, TypeError),
        ({"gl_order": 0}, ValueError),
        ({"edge_nodes": 0}, ValueError),
        ({"chunk": 0}, ValueError),
        ({"chunk": 2.0}, TypeError),
    ],
)
def test_invalid_settings_are_refused(options, error) -> None:
    with pytest.raises(error):
        build_jax_likelihood(_problem(), **options)


def test_only_an_image_inference_problem_is_accepted() -> None:
    with pytest.raises(TypeError, match="ImageInferenceProblem"):
        build_jax_likelihood(object())


def test_a_missing_jax_raises_an_import_error_that_names_jax(monkeypatch) -> None:
    import baymorph

    monkeypatch.setattr(baymorph, "experimental", None, raising=False)

    for name in list(sys.modules):
        if name == "baymorph.experimental" or name.startswith(
            "baymorph.experimental."
        ):
            monkeypatch.delitem(sys.modules, name)

    monkeypatch.setitem(sys.modules, "jax", None)

    from baymorph.experimental.jax_likelihood import build_jax_likelihood as fresh

    with pytest.raises(ImportError, match="needs JAX"):
        fresh(_problem())


def test_the_float64_constants_stay_float64() -> None:
    likelihood = build_jax_likelihood(_problem(), r_core=1, gl_order=1)
    theta = jnp.asarray(TRUTH)

    assert likelihood.log_likelihood(theta).dtype == jnp.float64
    assert likelihood.status(theta).dtype == jnp.int32
