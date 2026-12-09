"""Gradients and the Hessian of the two-component models of the JAX likelihood.

``double_sersic`` and ``bulge_disk``. Gradients are compared in nat per
posterior standard deviation, ``g_k sigma_k``; Hessian entries on
``H_kl sigma_k sigma_l``. Steps: ``1e-5 max(|theta_k|, 1)`` for every
parameter but the centre, ``1e-5`` px for ``x0`` and ``y0``. Every point of a
difference lies at least 1e-3 px from every native pixel centre, where the
window leaves a cusp of the profile, and more than ten steps from the
fine-cell edge lines of the centre, across which the graph jumps.

The Hessian of ``double_sersic`` has two free indices: the row and column of
each are differences of the exact gradient in that index alone, and the entry
between them is the mean of its two estimates.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

from scipy.signal import fftconvolve  # noqa: E402

from baymorph.experimental.jax_likelihood import (  # noqa: E402
    build_jax_likelihood,
    builder,
    noise,
    sersic,
)
from baymorph.fitting import Parameter, ParameterSet  # noqa: E402
from baymorph.fitting.image_problem import ImageInferenceProblem  # noqa: E402
from baymorph.fitting.model_factories import ObservedModelFactory  # noqa: E402
from baymorph.fitting.priors import LogUniformPrior, UniformPrior  # noqa: E402
from baymorph.likelihood.vecchia_gaussian import (  # noqa: E402
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.rendering import sersic_hybrid  # noqa: E402
from baymorph.simulation.psf import EmpiricalPSF, GaussianPSF  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _release_compiled_graphs():
    """Free the graphs compiled here once the module is done."""
    yield
    jax.clear_caches()


SIDE = 27
STEP = builder.HESSIAN_STEP
LOWEST, HIGHEST = builder.N_RANGE
TRUTH = {
    "double_sersic": np.array(
        [3000.0, 1.6, 3.5, 0.55, 0.35, 5000.0, 5.0, 1.2, 0.45, 1.0, 13.27, 12.81]
        + [0.2, 0.01, -0.02]
    ),
    "bulge_disk": np.array(
        [3000.0, 1.6, 3.5, 0.55, 0.35, 5000.0, 5.0, 0.45, 1.0, 13.27, 12.81, 0.2]
    ),
}
# Exact positions: a native pixel centre, a native corner (also a fine edge
# line and vertex), and a fine vertex inside a native pixel.
EXACT = {
    "pixel centre": (13.0, 13.0),
    "native corner": (13.5, 12.5),
    "fine vertex": ((150 + 1) / 11 - 0.5, (139 + 1) / 11 - 0.5),
}


def _correlation_kernel() -> np.ndarray:
    yy, xx = np.mgrid[-8:9, -8:9]
    smooth = np.exp(-(xx**2 + yy**2) / (2 * 0.6**2))
    kernel = fftconvolve(smooth, smooth[::-1, ::-1], mode="same")
    kernel = kernel / kernel[8, 8]
    kernel = 0.5 * (kernel + kernel[::-1, ::-1])
    kernel[8, 8] = 1.0

    return kernel


def _prior(name):
    if name.startswith("flux"):
        return LogUniformPrior(10.0, 1e6)
    if name.startswith("re"):
        return LogUniformPrior(1.0, 20.0)
    if name.startswith("n"):
        return UniformPrior(LOWEST, HIGHEST)
    if name.startswith("q"):
        return UniformPrior(0.25, 1.0)
    if name.startswith("theta"):
        return UniformPrior(-np.pi / 2, np.pi / 2)
    if name in ("x0", "y0"):
        return UniformPrior(10.0, 16.0)
    if name == "background_level":
        return UniformPrior(-3.0, 3.0)

    return UniformPrior(-0.1, 0.1)


def _problem(model):
    """double_sersic: Gaussian PSF, plane, correlated noise with a mask;
    bulge_disk: empirical PSF, constant background, white noise."""
    if model == "double_sersic":
        psf, background, correlated = GaussianPSF(fwhm=2.8), "plane", True
    else:
        gaussian = GaussianPSF(fwhm=2.6)
        psf = EmpiricalPSF(
            kernel_array=gaussian.kernel(size=15),
            subpixel_kernels=gaussian.subpixel_kernels(size=15),
        )
        background, correlated = "constant", False

    factory = ObservedModelFactory(model, background_model=background, psf=psf)
    names = factory.parameter_names
    image = factory(**dict(zip(names, TRUTH[model]))).render((SIDE, SIDE))
    data = image + np.random.default_rng(29).normal(size=image.shape)
    mask = None

    if correlated:
        mask = np.zeros(image.shape, dtype=bool)
        mask[2:6, 15:25] = True

    likelihood = VecchiaCorrelatedGaussianImageLikelihood(
        data,
        1.0,
        _correlation_kernel() if correlated else np.ones((1, 1)),
        mask,
        max_neighbors=24,
        effective_gain=2.0,
    )
    parameters = ParameterSet(
        [
            Parameter(
                name,
                prior=_prior(name),
                period=np.pi if name.startswith("theta") else None,
            )
            for name in names
        ]
    )

    return ImageInferenceProblem(
        model_factory=factory,
        parameters=parameters,
        likelihood=likelihood,
    )


def _steps(names, theta):
    steps = 1e-5 * np.maximum(np.abs(theta), 1.0)
    steps[[names.index("x0"), names.index("y0")]] = 1e-5

    return steps


def _gradient(likelihood, theta):
    return np.asarray(likelihood.value_and_grad(theta)[1])


def _qualifies(names, theta, steps) -> bool:
    """Whether a point may carry a difference: at least 1e-3 px from every
    native pixel centre, and more than ten steps from every fine-cell edge
    line of the centre."""
    x0, y0 = theta[names.index("x0")], theta[names.index("y0")]

    if np.hypot(x0 - np.round(x0), y0 - np.round(y0)) < 1e-3:
        return False

    for name in ("x0", "y0"):
        fine = sersic.SUBPIXEL_FACTOR * (theta[names.index(name)] + 0.5) - 0.5
        distance = abs(fine - np.floor(fine) - 0.5) / sersic.SUBPIXEL_FACTOR

        if distance <= 10.0 * steps[names.index(name)]:
            return False

    return True


def _points(model):
    truth = TRUTH[model]
    factors = np.ones(truth.size)
    factors[:9] = [1.01, 0.98, 1.03, 1.02, 1.1, 0.99, 1.02, 0.97, 1.05]
    moved = truth * factors
    names = ObservedModelFactory(
        model,
        background_model="plane" if model == "double_sersic" else "constant",
        psf=GaussianPSF(fwhm=2.8),
    ).parameter_names
    moved[names.index("x0")] += 0.012
    moved[names.index("y0")] -= 0.014

    return [truth, moved]


_RINGS: dict[tuple, int] = {}


def _stop_ring(component) -> int:
    """Today's stop ring of one component, which depends on its own profile
    and centre only; kept once computed."""
    key = (
        type(component).__name__,
        component.flux,
        component.re,
        component.n,
        component.q,
        component.theta,
        component.x0,
        component.y0,
    )

    if key in _RINGS:
        return _RINGS[key]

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
    _RINGS[key] = int(stop)

    return _RINGS[key]


def _rings(problem, theta) -> dict[str, int]:
    factory = problem.model_factory
    morphology = factory(**dict(zip(factory.parameter_names, theta))).model.model

    return {"bulge": _stop_ring(morphology.bulge), "disk": _stop_ring(morphology.disk)}


def _richardson(likelihood, theta, sigma, steps, names) -> None:
    gradient = _gradient(likelihood, theta)

    def value(offset):
        return float(likelihood.log_likelihood(theta + offset))

    for index, step in enumerate(steps):
        offset = np.zeros(theta.size)
        offset[index] = step
        wide = (value(offset) - value(-offset)) / (2.0 * step)
        narrow = (value(offset / 2) - value(-offset / 2)) / step
        scaled = (4.0 * narrow - wide) / 3.0 * sigma[index]

        assert abs(gradient[index] * sigma[index] - scaled) <= 1e-6 * max(
            abs(scaled), 1.0
        ), names[index]


def _difference_sigma(likelihood, names, theta):
    """Posterior standard deviations from central differences of the exact
    gradient, symmetrized."""
    columns = []

    for index, step in enumerate(_steps(names, theta)):
        offset = np.zeros(theta.size)
        offset[index] = step
        difference = _gradient(likelihood, theta + offset) - _gradient(
            likelihood, theta - offset
        )
        columns.append(difference / (2.0 * step))

    hessian = np.array(columns)
    variances = np.diag(np.linalg.inv(-0.5 * (hessian + hessian.T)))

    assert np.all(variances > 0.0)

    return np.sqrt(variances)


def _identity_against_today(problem, identity, sigma) -> None:
    """The gradient of the identity graph, whose rings are today's stop rings
    at the truth, against today's central differences."""
    names = problem.parameter_names
    theta = TRUTH[problem.model_factory.model_name]
    steps = _steps(names, theta)
    rings = _rings(problem, theta)
    gradient = _gradient(identity, theta)

    assert identity.identity["components"][0]["r_core"] == rings["bulge"]
    assert identity.identity["components"][1]["r_core"] == rings["disk"]

    assert _qualifies(names, theta, steps)

    for index, step in enumerate(steps):
        offset = np.zeros(theta.size)
        offset[index] = step

        # Every component's stop ring is the same over the stencil.
        assert _rings(problem, theta + offset) == rings, names[index]
        assert _rings(problem, theta - offset) == rings, names[index]

        difference = problem.log_likelihood(theta + offset) - problem.log_likelihood(
            theta - offset
        )
        scaled = difference / (2.0 * step) * sigma[index]

        assert abs(gradient[index] * sigma[index] - scaled) <= 1e-5 * max(
            abs(scaled), 1.0
        ), names[index]


def _one_sided_column(likelihood, theta, index, step, side):
    """The derivative at the index of the parabola through the exact
    gradients at it and at two nodes on one side, the nodes as rounded."""
    here = theta[index]

    if side == "backward":
        first, second = here - step, here - 2.0 * step
    else:
        first, second = here + step, here + 2.0 * step

    gradients = []

    for value in (here, first, second):
        point = theta.copy()
        point[index] = value
        gradients.append(_gradient(likelihood, point))

    weight_here = (2.0 * here - first - second) / ((here - first) * (here - second))
    weight_first = (here - second) / ((first - here) * (first - second))
    weight_second = (here - first) / ((second - here) * (second - first))

    return (
        weight_here * gradients[0]
        + weight_first * gradients[1]
        + weight_second * gradients[2]
    )


# ------------------------------------------------------------ double_sersic


class TestDoubleSersic:
    """The candidate graph of double_sersic: gradients and the Hessian."""

    @pytest.fixture(scope="class")
    def problem(self):
        return _problem("double_sersic")

    @pytest.fixture(scope="class")
    def candidate(self, problem):
        likelihood = build_jax_likelihood(problem)
        yield likelihood
        del likelihood
        gc.collect()
        jax.clear_caches()

    @pytest.fixture(scope="class")
    def hessian(self, candidate):
        matrix = np.asarray(candidate.hessian(TRUTH["double_sersic"]))
        sigma = np.sqrt(np.diag(np.linalg.inv(-matrix)))

        assert np.all(np.isfinite(sigma))

        return matrix, sigma

    @pytest.fixture(scope="class")
    def indices(self, problem):
        names = problem.parameter_names

        return names.index("n_bulge"), names.index("n_disk")

    @pytest.mark.parametrize("point", [0, 1])
    def test_the_gradient_matches_richardson_differences(
        self, problem, candidate, hessian, point
    ) -> None:
        names = problem.parameter_names
        theta = _points("double_sersic")[point]
        steps = _steps(names, theta)

        assert _qualifies(names, theta, steps)

        _richardson(candidate, theta, hessian[1], steps, names)

    @pytest.mark.parametrize("position", list(EXACT))
    def test_the_gradient_is_finite_at_exact_positions(
        self, problem, candidate, position
    ) -> None:
        theta = TRUTH["double_sersic"].copy()
        names = problem.parameter_names
        theta[[names.index("x0"), names.index("y0")]] = EXACT[position]
        value, gradient = candidate.value_and_grad(theta)

        assert np.isfinite(float(value))
        assert np.all(np.isfinite(np.asarray(gradient)))

    def test_the_exact_block_is_symmetric(self, hessian, indices) -> None:
        matrix, sigma = hessian
        scaled = matrix * np.outer(sigma, sigma)
        block = np.delete(np.delete(scaled, indices, axis=0), indices, axis=1)

        assert np.max(np.abs(block - block.T)) <= 1e-12

        for index in indices:
            assert np.array_equal(matrix[index], matrix[:, index])

    def test_each_index_row_matches_the_differences_of_its_derivative(
        self, problem, candidate, hessian, indices
    ) -> None:
        """Row k against the difference, along every other parameter, of the
        derivative in index k; between the two indices, the second estimate
        of their entry."""
        matrix, sigma = hessian
        theta = TRUTH["double_sersic"]
        names = problem.parameter_names
        steps = _steps(names, theta)

        assert _qualifies(names, theta, steps)

        for index, step in enumerate(steps):
            offset = np.zeros(theta.size)
            offset[index] = step
            transposed = (
                _gradient(candidate, theta + offset)
                - _gradient(candidate, theta - offset)
            ) / (2.0 * step)

            for row in indices:
                if row == index:
                    continue

                assert abs(
                    (matrix[row, index] - transposed[row]) * sigma[row] * sigma[index]
                ) <= 1e-4, (names[row], names[index])

    def test_the_entry_between_the_indices_is_the_mean_of_its_estimates(
        self, candidate, hessian, indices
    ) -> None:
        matrix, sigma = hessian
        theta = TRUTH["double_sersic"]
        bulge, disk = indices
        estimates = {}

        for index, other in ((bulge, disk), (disk, bulge)):
            here = theta[index]
            rule, first, second = builder._n_stencil(here, STEP * here)

            assert int(rule) == builder._STENCIL_CENTRAL

            nodes = []

            for node in (first, second):
                point = theta.copy()
                point[index] = float(node)
                nodes.append(_gradient(candidate, point)[other])

            estimates[index] = (nodes[0] - nodes[1]) / float(first - second)

        mean = 0.5 * (estimates[bulge] + estimates[disk])
        scale = sigma[bulge] * sigma[disk]
        print(
            "the two estimates of the entry between the indices differ by "
            f"{abs(estimates[bulge] - estimates[disk]) * scale:.3e} on H~; the "
            f"entry against their mean: {abs(matrix[bulge, disk] / mean - 1):.3e}"
        )

        assert abs(estimates[bulge] - estimates[disk]) * scale <= 1e-4
        assert matrix[bulge, disk] == matrix[disk, bulge]
        np.testing.assert_allclose(matrix[bulge, disk], mean, rtol=1e-9, atol=0)

    def test_the_entry_between_the_indices_matches_its_exact_value(
        self, problem, candidate, hessian, indices
    ) -> None:
        """The components are summed before every linear operation, so the
        image has no second derivative across the two indices and the entry
        is exactly J_bulge^T (d^2 log L / dy^2) J_disk, y = (model, source),
        with J_k the derivative of y in index k alone."""
        matrix, sigma = hessian
        theta = jax.numpy.asarray(TRUTH["double_sersic"])
        bulge, disk = indices
        constants = noise.noise_constants(problem.likelihood)

        def tangent(index):
            direction = np.zeros(theta.size)
            direction[index] = 1.0

            return jax.jvp(
                candidate.render_prediction,
                (theta,),
                (jax.numpy.asarray(direction),),
            )

        (model, source), bulge_tangent = tangent(bulge)
        _, disk_tangent = tangent(disk)

        def log_likelihood(model, source):
            return noise.log_likelihood(constants, model, source)[0]

        def along_disk(model, source):
            return jax.jvp(log_likelihood, (model, source), disk_tangent)[1]

        exact = float(jax.jvp(along_disk, (model, source), bulge_tangent)[1])
        agreement = abs(matrix[bulge, disk] - exact) * sigma[bulge] * sigma[disk]
        print(f"entry between the indices against its exact value: {agreement:.3e}")

        assert agreement <= 1e-4

    @pytest.mark.parametrize(
        "ends",
        [
            {"n_bulge": HIGHEST},
            {"n_bulge": LOWEST},
            {"n_disk": HIGHEST},
            {"n_disk": LOWEST},
            {"n_bulge": HIGHEST, "n_disk": LOWEST},
            {"n_bulge": LOWEST, "n_disk": HIGHEST},
        ],
        ids=["bulge upper", "bulge lower", "disk upper", "disk lower", "both",
             "both reversed"],
    )
    def test_the_index_columns_at_the_ends_of_the_range(
        self, problem, candidate, hessian, ends
    ) -> None:
        """At an end the column of the index is the one-sided difference: the
        test's own formula from the exact gradient, with the step h and with
        h / 2, agrees with it; with both indices at an end, the entry between
        them is the mean of their two one-sided estimates.

        The gradients at the nodes inside the Hessian are a separate
        compilation of the same gradient, so they differ from
        ``value_and_grad`` in their last bits, which the one-sided weights,
        of order 1 / h, amplify: up to 5e-7 relative at n = 0.2."""
        _, sigma = hessian
        names = problem.parameter_names
        theta = TRUTH["double_sersic"].copy()

        for name, value in ends.items():
            theta[names.index(name)] = value

        matrix = np.asarray(candidate.hessian(theta))
        at_step = {}

        scaled = matrix * np.outer(sigma, sigma)

        assert np.all(np.isfinite(matrix))
        assert np.max(np.abs(scaled - scaled.T)) <= 1e-12

        for name in ("n_bulge", "n_disk"):
            index = names.index(name)

            assert np.array_equal(matrix[index], matrix[:, index])

        for name, value in ends.items():
            index = names.index(name)
            side = "backward" if value == HIGHEST else "forward"

            for factor in (1.0, 0.5):
                expected = _one_sided_column(
                    candidate, theta, index, factor * STEP * value, side
                )
                column = matrix[:, index].copy()

                for other_name in ("n_bulge", "n_disk"):
                    other = names.index(other_name)

                    if other != index:
                        # Between the two indices the matrix holds the mean of
                        # two estimates, checked below and in the interior.
                        column[other] = expected[other]

                if factor == 1.0:
                    at_step[index] = expected

                assert (
                    np.max(np.abs((column - expected) * sigma * sigma[index])) <= 1e-4
                ), (name, factor)

        if len(at_step) == 2:
            bulge, disk = (names.index(name) for name in ("n_bulge", "n_disk"))
            scale = sigma[bulge] * sigma[disk]
            mean = 0.5 * (at_step[bulge][disk] + at_step[disk][bulge])

            assert abs(at_step[bulge][disk] - at_step[disk][bulge]) * scale <= 1e-4
            assert abs(matrix[bulge, disk] - mean) * scale <= 1e-4

    def test_the_identity_gradient_matches_today_central_differences(
        self, problem
    ) -> None:
        theta = TRUTH["double_sersic"]
        identity = build_jax_likelihood(
            problem, r_core=_rings(problem, theta), gl_order=4
        )
        sigma = _difference_sigma(identity, problem.parameter_names, theta)

        _identity_against_today(problem, identity, sigma)
        del identity
        gc.collect()

    @pytest.mark.parametrize(
        "values",
        [{"n_bulge": 6.5}, {"n_disk": 0.15}, {"q_disk": 1.5}],
        ids=["bulge above", "disk below", "invalid"],
    )
    def test_the_hessian_is_nan_where_a_parameter_fails(
        self, problem, candidate, values
    ) -> None:
        names = problem.parameter_names
        theta = TRUTH["double_sersic"].copy()

        for name, value in values.items():
            theta[names.index(name)] = value

        assert np.all(np.isnan(np.asarray(candidate.hessian(theta))))


# --------------------------------------------------------------- bulge_disk


class TestBulgeDisk:
    """The identity graph of bulge_disk, whose disc has no index."""

    @pytest.fixture(scope="class")
    def problem(self):
        return _problem("bulge_disk")

    @pytest.fixture(scope="class")
    def identity(self, problem):
        theta = TRUTH["bulge_disk"]
        likelihood = build_jax_likelihood(
            problem, r_core=_rings(problem, theta), gl_order=4
        )
        yield likelihood
        del likelihood
        gc.collect()
        jax.clear_caches()

    @pytest.fixture(scope="class")
    def sigma(self, problem, identity):
        return _difference_sigma(
            identity, problem.parameter_names, TRUTH["bulge_disk"]
        )

    @pytest.mark.parametrize("point", [0, 1])
    def test_the_gradient_matches_richardson_differences(
        self, problem, identity, sigma, point
    ) -> None:
        names = problem.parameter_names
        theta = _points("bulge_disk")[point]
        steps = _steps(names, theta)

        assert _qualifies(names, theta, steps)

        _richardson(identity, theta, sigma, steps, names)

    def test_the_identity_gradient_matches_today_central_differences(
        self, problem, identity, sigma
    ) -> None:
        _identity_against_today(problem, identity, sigma)

    @pytest.mark.parametrize("position", list(EXACT))
    def test_the_gradient_is_finite_at_exact_positions(
        self, problem, identity, position
    ) -> None:
        theta = TRUTH["bulge_disk"].copy()
        names = problem.parameter_names
        theta[[names.index("x0"), names.index("y0")]] = EXACT[position]
        value, gradient = identity.value_and_grad(theta)

        assert np.isfinite(float(value))
        assert np.all(np.isfinite(np.asarray(gradient)))

    def test_the_jitted_gradient_equals_the_eager_one_at_a_native_corner(
        self, problem, identity, sigma
    ) -> None:
        theta = TRUTH["bulge_disk"].copy()
        names = problem.parameter_names
        theta[[names.index("x0"), names.index("y0")]] = EXACT["native corner"]
        jitted = _gradient(identity, theta) * sigma

        with jax.disable_jit():
            eager = _gradient(identity, theta) * sigma

        assert np.max(np.abs(jitted - eager)) <= 1e-12 * np.max(np.abs(eager))
