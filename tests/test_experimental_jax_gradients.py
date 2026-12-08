"""Gradients of the JAX likelihood against finite differences.

Gradients are compared in nat per posterior standard deviation,
``g_k sigma_k``, with ``sigma`` from the inverse of the negative Hessian at the
truth. Steps: ``1e-5 max(|theta_k|, 1)`` for every parameter but the centre,
``1e-5`` px for ``x0`` and ``y0``; every point lies more than ten steps from
the fine-cell edge lines of the centre, across which the graph jumps.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402

from baymorph.experimental.jax_likelihood import (  # noqa: E402
    build_jax_likelihood,
    sersic,
)
from baymorph.fitting import Parameter, ParameterSet  # noqa: E402
from baymorph.fitting.image_problem import ImageInferenceProblem  # noqa: E402
from baymorph.fitting.model_factories import ObservedModelFactory  # noqa: E402
from baymorph.fitting.priors import LogUniformPrior, UniformPrior  # noqa: E402
from baymorph.likelihood.vecchia_gaussian import (  # noqa: E402
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.models.sersic import SersicModel  # noqa: E402
from baymorph.rendering import sersic_hybrid  # noqa: E402
from baymorph.simulation.psf import GaussianPSF  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _release_compiled_graphs():
    """Free the graphs compiled here once the module is done."""
    yield
    jax.clear_caches()


SIDE = 27
NAMES = (
    "flux", "re", "n", "q", "theta", "x0", "y0",
    "background_level", "background_gradient_x", "background_gradient_y",
)
TRUTH = np.array([4000.0, 1.6, 2.7, 0.55, 0.35, 13.27, 12.81, 0.2, 0.01, -0.02])
POINTS = [
    TRUTH,
    TRUTH * np.array([1.01, 0.98, 1.03, 1.02, 1.1, 1, 1, 0.5, 1.5, 0.7])
    + np.array([0, 0, 0, 0, 0, 0.012, -0.014, 0, 0, 0]),
]


def _correlation_kernel() -> np.ndarray:
    yy, xx = np.mgrid[-8:9, -8:9]
    smooth = np.exp(-(xx**2 + yy**2) / (2 * 0.6**2))
    kernel = fftconvolve(smooth, smooth[::-1, ::-1], mode="same")
    kernel = kernel / kernel[8, 8]
    kernel = 0.5 * (kernel + kernel[::-1, ::-1])
    kernel[8, 8] = 1.0

    return kernel


@pytest.fixture(scope="module")
def problem():
    factory = ObservedModelFactory(
        "single_sersic", background_model="plane", psf=GaussianPSF(fwhm=2.8)
    )
    priors = [
        Parameter("flux", prior=LogUniformPrior(10.0, 1e6)),
        Parameter("re", prior=LogUniformPrior(1.0, 20.0)),
        Parameter("n", prior=UniformPrior(0.5, 6.0)),
        Parameter("q", prior=UniformPrior(0.25, 1.0)),
        Parameter("theta", prior=UniformPrior(-np.pi / 2, np.pi / 2), period=np.pi),
        Parameter("x0", prior=UniformPrior(10.0, 16.0)),
        Parameter("y0", prior=UniformPrior(10.0, 16.0)),
        Parameter("background_level", prior=UniformPrior(-3.0, 3.0)),
        Parameter("background_gradient_x", prior=UniformPrior(-0.1, 0.1)),
        Parameter("background_gradient_y", prior=UniformPrior(-0.1, 0.1)),
    ]
    image = factory(**dict(zip(NAMES, TRUTH))).render((SIDE, SIDE))
    data = image + np.random.default_rng(17).normal(size=image.shape)
    mask = np.zeros(image.shape, dtype=bool)
    mask[2:6, 15:25] = True
    likelihood = VecchiaCorrelatedGaussianImageLikelihood(
        data, 1.0, _correlation_kernel(), mask, max_neighbors=24, effective_gain=2.0
    )

    return ImageInferenceProblem(
        model_factory=factory,
        parameters=ParameterSet(priors),
        likelihood=likelihood,
    )


@pytest.fixture(scope="module")
def candidate(problem):
    return build_jax_likelihood(problem)


def _steps(theta):
    steps = 1e-5 * np.maximum(np.abs(theta), 1.0)
    steps[[NAMES.index("x0"), NAMES.index("y0")]] = 1e-5

    return steps


def _gradient(likelihood, theta):
    return np.asarray(likelihood.value_and_grad(theta)[1])


@pytest.fixture(scope="module")
def sigma(candidate):
    """Posterior standard deviations from the Hessian at the truth.

    The Hessian is the central difference of the exact gradient, symmetrized.
    """
    steps = _steps(TRUTH)
    columns = []

    for index, step in enumerate(steps):
        offset = np.zeros(TRUTH.size)
        offset[index] = step
        columns.append(
            (
                _gradient(candidate, TRUTH + offset)
                - _gradient(candidate, TRUTH - offset)
            )
            / (2.0 * step)
        )

    hessian = np.array(columns)
    covariance = np.linalg.inv(-0.5 * (hessian + hessian.T))
    variances = np.diag(covariance)

    assert np.all(variances > 0.0)

    return np.sqrt(variances)


def _far_from_fine_edges(theta, steps):
    for name in ("x0", "y0"):
        fine = sersic.SUBPIXEL_FACTOR * (theta[NAMES.index(name)] + 0.5) - 0.5
        distance = abs(fine - np.floor(fine) - 0.5) / sersic.SUBPIXEL_FACTOR

        if distance <= 10.0 * steps[NAMES.index(name)]:
            return False

    return True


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


@pytest.mark.parametrize("point", range(len(POINTS)))
def test_the_gradient_matches_richardson_differences_of_the_value(
    candidate, sigma, point
) -> None:
    theta = POINTS[point]
    steps = _steps(theta)

    assert _far_from_fine_edges(theta, steps)

    gradient = _gradient(candidate, theta)

    def value(offset):
        return float(candidate.log_likelihood(theta + offset))

    for index, step in enumerate(steps):
        offset = np.zeros(theta.size)
        offset[index] = step
        wide = (value(offset) - value(-offset)) / (2.0 * step)
        narrow = (value(offset / 2) - value(-offset / 2)) / step
        difference = (4.0 * narrow - wide) / 3.0
        scaled = difference * sigma[index]

        assert abs(gradient[index] * sigma[index] - scaled) <= 1e-6 * max(
            abs(scaled), 1.0
        ), NAMES[index]


@pytest.mark.parametrize("point", range(len(POINTS)))
def test_the_identity_gradient_matches_today_central_differences(
    problem, sigma, point
) -> None:
    theta = POINTS[point]
    stop = _today_stop_ring(theta)
    steps = _steps(theta)
    gradient = _gradient(build_jax_likelihood(problem, r_core=stop, gl_order=4), theta)

    for index, step in enumerate(steps):
        offset = np.zeros(theta.size)
        offset[index] = step

        # Today's stop ring must not change over the stencil.
        assert _today_stop_ring(theta + offset) == stop
        assert _today_stop_ring(theta - offset) == stop

        difference = (
            problem.log_likelihood(theta + offset)
            - problem.log_likelihood(theta - offset)
        ) / (2.0 * step)
        scaled = difference * sigma[index]

        assert abs(gradient[index] * sigma[index] - scaled) <= 1e-5 * max(
            abs(scaled), 1.0
        ), NAMES[index]


# Exact positions: a native pixel centre, a native corner (also a fine edge
# line and vertex), and a fine vertex inside a native pixel (as close as a
# double can place it).
EXACT = {
    "pixel centre": (13.0, 13.0),
    "native corner": (13.5, 12.5),
    "fine vertex": ((150 + 1) / 11 - 0.5, (139 + 1) / 11 - 0.5),
}


@pytest.mark.parametrize("position", list(EXACT))
def test_the_gradient_is_finite_at_exact_positions(candidate, position) -> None:
    theta = TRUTH.copy()
    theta[[5, 6]] = EXACT[position]
    value, gradient = candidate.value_and_grad(theta)

    assert np.isfinite(float(value))
    assert np.all(np.isfinite(np.asarray(gradient)))


def test_the_jitted_gradient_equals_the_eager_one_at_a_native_corner(
    candidate, sigma
) -> None:
    theta = TRUTH.copy()
    theta[[5, 6]] = EXACT["native corner"]
    jitted = _gradient(candidate, theta)

    with jax.disable_jit():
        eager = _gradient(candidate, theta)

    assert np.all(
        np.abs((jitted - eager) * sigma)
        <= 1e-12 * np.maximum(np.abs(eager * sigma), 1.0)
    )


@pytest.mark.parametrize("position", list(EXACT))
def test_the_exact_cells_have_the_same_gradient_jitted_and_eager(position) -> None:
    nodes, weights = (
        jnp.asarray(values) for values in np.polynomial.legendre.leggauss(16)
    )
    x0, y0 = (sersic.SUBPIXEL_FACTOR * (value + 0.5) - 0.5 for value in EXACT[position])
    centre_x, centre_y = np.floor(x0 + 0.5), np.floor(y0 + 0.5)
    random_weights = np.random.default_rng(3).normal(size=(9, 9))

    def weighted_sum(parameters):
        flux, re, n, q, angle, x, y = parameters
        cells = sersic.core_cells(
            x, y, re, n, q, jnp.cos(angle), jnp.sin(angle), sersic.sersic_bn(n),
            flux, centre_x, centre_y, 4, nodes, weights,
        )

        return jnp.sum(random_weights * cells)

    parameters = jnp.asarray([1.0, 17.6, 2.7, 0.55, 0.35, x0, y0])
    jitted = np.asarray(jax.jit(jax.grad(weighted_sum))(parameters))

    with jax.disable_jit():
        eager = np.asarray(jax.grad(weighted_sum)(parameters))

    assert np.all(np.isfinite(jitted))
    assert np.all(np.abs(jitted - eager) <= 1e-12 * np.maximum(np.abs(eager), 1e-300))
