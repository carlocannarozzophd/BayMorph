"""The Hessian of the JAX likelihood: exact block, and the row of n.

Entries are compared on ``H_kl sigma_k sigma_l``, with ``sigma`` from the
inverse of the negative Hessian itself. The block of every parameter but
``n`` is exact; the row and column of ``n`` are central differences of the
exact gradient in ``n``, and second-order one-sided differences of it where
``n - h`` or ``n + h`` leaves the range of ``n``, as at its ends.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

from baymorph.experimental.jax_likelihood import (  # noqa: E402
    build_jax_likelihood,
    builder,
)
from baymorph.fitting import Parameter, ParameterSet  # noqa: E402
from baymorph.fitting.image_problem import ImageInferenceProblem  # noqa: E402
from baymorph.fitting.model_factories import ObservedModelFactory  # noqa: E402
from baymorph.fitting.priors import LogUniformPrior, UniformPrior  # noqa: E402
from baymorph.likelihood.vecchia_gaussian import (  # noqa: E402
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.simulation.psf import EmpiricalPSF, GaussianPSF  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _release_compiled_graphs():
    """Free the graphs compiled here once the module is done."""
    yield
    jax.clear_caches()


SIDE = 27
NAMES = ("flux", "re", "n", "q", "theta", "x0", "y0", "background_level")
N_INDEX = NAMES.index("n")
TRUTH = np.array([4000.0, 1.6, 2.7, 0.55, 0.35, 13.27, 12.81, 0.2])
STEP = builder.HESSIAN_STEP
LOWEST, HIGHEST = builder.N_RANGE
ENDS = pytest.mark.parametrize(
    ("value", "side"),
    [(HIGHEST, "backward"), (LOWEST, "forward")],
    ids=["upper end", "lower end"],
)


@pytest.fixture(scope="module")
def problem():
    gaussian = GaussianPSF(fwhm=2.8)
    psf = EmpiricalPSF(
        kernel_array=gaussian.kernel(size=15),
        subpixel_kernels=gaussian.subpixel_kernels(size=15),
    )
    factory = ObservedModelFactory("single_sersic", psf=psf)
    priors = [
        Parameter("flux", prior=LogUniformPrior(10.0, 1e6)),
        Parameter("re", prior=LogUniformPrior(1.0, 20.0)),
        Parameter("n", prior=UniformPrior(0.2, 6.0)),
        Parameter("q", prior=UniformPrior(0.25, 1.0)),
        Parameter("theta", prior=UniformPrior(-np.pi / 2, np.pi / 2), period=np.pi),
        Parameter("x0", prior=UniformPrior(10.0, 16.0)),
        Parameter("y0", prior=UniformPrior(10.0, 16.0)),
        Parameter("background_level", prior=UniformPrior(-3.0, 3.0)),
    ]
    image = factory(**dict(zip(NAMES, TRUTH))).render((SIDE, SIDE))
    data = image + np.random.default_rng(19).normal(size=image.shape)
    likelihood = VecchiaCorrelatedGaussianImageLikelihood(
        data, 1.0, np.ones((1, 1)), max_neighbors=24, effective_gain=2.0
    )

    return ImageInferenceProblem(
        model_factory=factory,
        parameters=ParameterSet(priors),
        likelihood=likelihood,
    )


@pytest.fixture(scope="module")
def likelihood(problem):
    return build_jax_likelihood(problem)


@pytest.fixture(scope="module")
def hessian(likelihood):
    matrix = np.asarray(likelihood.hessian(TRUTH))
    sigma = np.sqrt(np.diag(np.linalg.inv(-matrix)))

    assert np.all(np.isfinite(sigma))

    return matrix, sigma


def _steps(theta):
    steps = 1e-5 * np.maximum(np.abs(theta), 1.0)
    steps[[NAMES.index("x0"), NAMES.index("y0")]] = 1e-5

    return steps


def _gradient(likelihood, theta):
    return np.asarray(likelihood.value_and_grad(theta)[1])


def _stencil(value, step):
    rule, first, second = builder._n_stencil(value, step)

    return int(rule), float(first), float(second)


def _lower_switch():
    """Return the smallest n whose rounded ``n - h`` lies in the range, and
    the float just below it, whose rounded ``n - h`` does not."""
    value = np.float64(LOWEST / (1.0 - STEP))

    while value - STEP * value >= LOWEST:
        value = np.nextafter(value, 0.0)

    while value - STEP * value < LOWEST:
        value = np.nextafter(value, np.inf)

    return value, np.nextafter(value, 0.0)


def _upper_switch():
    """Return the largest n whose rounded ``n + h`` lies in the range, and
    the float just above it, whose rounded ``n + h`` does not."""
    value = np.float64(HIGHEST / (1.0 + STEP))

    while value + STEP * value <= HIGHEST:
        value = np.nextafter(value, np.inf)

    while value + STEP * value > HIGHEST:
        value = np.nextafter(value, 0.0)

    return value, np.nextafter(value, np.inf)


def _one_sided_column(likelihood, theta, step, side):
    """Return the derivative at n of the parabola through the exact gradients
    at n and at two nodes on one side, from ``value_and_grad``, with the
    nodes as rounded: ``n - h`` and ``n - 2h`` backward, ``n + h`` and
    ``n + 2h`` forward."""
    here = theta[N_INDEX]

    if side == "backward":
        first, second = here - step, here - 2.0 * step
    else:
        first, second = here + step, here + 2.0 * step

    gradients = []

    for value in (here, first, second):
        point = theta.copy()
        point[N_INDEX] = value
        gradients.append(_gradient(likelihood, point))

    weight_here = (2.0 * here - first - second) / ((here - first) * (here - second))
    weight_first = (here - second) / ((first - here) * (first - second))
    weight_second = (here - first) / ((second - here) * (second - first))

    return (
        weight_here * gradients[0]
        + weight_first * gradients[1]
        + weight_second * gradients[2]
    )


def _at_n(value):
    theta = TRUTH.copy()
    theta[N_INDEX] = value

    return theta


def test_the_exact_block_is_symmetric(hessian) -> None:
    matrix, sigma = hessian
    scaled = matrix * np.outer(sigma, sigma)
    block = np.delete(np.delete(scaled, N_INDEX, axis=0), N_INDEX, axis=1)

    assert np.max(np.abs(block - block.T)) <= 1e-12


def test_the_row_of_n_matches_the_differences_of_the_derivative_in_n(
    likelihood, hessian
) -> None:
    """The column of n differences the gradient in n; the row, transposed,
    differences the derivative in n along every other parameter."""
    matrix, sigma = hessian
    steps = _steps(TRUTH)

    for index, step in enumerate(steps):
        if index == N_INDEX:
            continue

        offset = np.zeros(TRUTH.size)
        offset[index] = step
        transposed = (
            _gradient(likelihood, TRUTH + offset)[N_INDEX]
            - _gradient(likelihood, TRUTH - offset)[N_INDEX]
        ) / (2.0 * step)

        assert abs(
            (matrix[N_INDEX, index] - transposed) * sigma[N_INDEX] * sigma[index]
        ) <= 1e-4, NAMES[index]


def test_the_hessian_matches_central_differences_of_the_gradient(
    likelihood, hessian
) -> None:
    matrix, sigma = hessian
    steps = _steps(TRUTH)
    columns = []

    for index, step in enumerate(steps):
        offset = np.zeros(TRUTH.size)
        offset[index] = step
        columns.append(
            (
                _gradient(likelihood, TRUTH + offset)
                - _gradient(likelihood, TRUTH - offset)
            )
            / (2.0 * step)
        )

    differences = np.array(columns).T

    assert np.max(np.abs((matrix - differences) * np.outer(sigma, sigma))) <= 1e-4


def test_the_stencil_of_n_is_central_wherever_its_nodes_lie_in_the_range() -> None:
    """The rule changes exactly where the rounded ``n - h`` or ``n + h``
    leaves the range, so every n whose central nodes lie in it keeps the
    central difference."""
    low_inside, low_outside = _lower_switch()
    high_inside, high_outside = _upper_switch()

    assert np.nextafter(low_outside, np.inf) == low_inside
    assert low_inside - STEP * low_inside >= LOWEST
    assert low_outside - STEP * low_outside < LOWEST
    assert np.nextafter(high_inside, np.inf) == high_outside
    assert high_inside + STEP * high_inside <= HIGHEST
    assert high_outside + STEP * high_outside > HIGHEST

    cases = (
        (LOWEST, builder._STENCIL_FORWARD),
        (low_outside, builder._STENCIL_FORWARD),
        (low_inside, builder._STENCIL_CENTRAL),
        (TRUTH[N_INDEX], builder._STENCIL_CENTRAL),
        (high_inside, builder._STENCIL_CENTRAL),
        (high_outside, builder._STENCIL_BACKWARD),
        (HIGHEST, builder._STENCIL_BACKWARD),
    )

    for value, rule in cases:
        step = STEP * value
        nodes = {
            builder._STENCIL_CENTRAL: (value + step, value - step),
            builder._STENCIL_BACKWARD: (value - step, value - 2.0 * step),
            builder._STENCIL_FORWARD: (value + step, value + 2.0 * step),
        }[rule]

        assert _stencil(value, step) == (rule, *nodes), value
        assert LOWEST <= min(nodes) and max(nodes) <= HIGHEST, value


@ENDS
def test_the_row_of_n_is_the_one_sided_difference_at_the_ends_of_the_range(
    likelihood, hessian, value, side
) -> None:
    _, sigma = hessian
    theta = _at_n(value)
    matrix = np.asarray(likelihood.hessian(theta))
    expected = _one_sided_column(likelihood, theta, STEP * value, side)
    scaled = matrix * np.outer(sigma, sigma)

    assert np.all(np.isfinite(matrix))
    assert np.array_equal(matrix[N_INDEX], matrix[:, N_INDEX])
    assert np.max(np.abs(scaled - scaled.T)) <= 1e-12
    np.testing.assert_allclose(
        matrix[:, N_INDEX],
        expected,
        rtol=1e-9,
        atol=1e-9 * np.max(np.abs(expected)),
    )


@pytest.mark.parametrize(
    ("value", "side"),
    [
        (HIGHEST - 3.0 * STEP * HIGHEST, "backward"),
        (LOWEST + 3.0 * STEP * LOWEST, "forward"),
    ],
    ids=["near the upper end", "near the lower end"],
)
def test_one_sided_and_central_differences_agree_near_the_ends(
    likelihood, hessian, value, side
) -> None:
    _, sigma = hessian
    theta = _at_n(value)
    matrix = np.asarray(likelihood.hessian(theta))
    one_sided = _one_sided_column(likelihood, theta, STEP * value, side)

    assert _stencil(value, STEP * value)[0] == builder._STENCIL_CENTRAL
    assert (
        np.max(np.abs((matrix[:, N_INDEX] - one_sided) * sigma * sigma[N_INDEX]))
        <= 1e-4
    )


@ENDS
def test_one_sided_differences_with_the_step_and_its_half_agree_at_the_ends(
    likelihood, hessian, value, side
) -> None:
    _, sigma = hessian
    theta = _at_n(value)
    matrix = np.asarray(likelihood.hessian(theta))
    half = _one_sided_column(likelihood, theta, 0.5 * STEP * value, side)

    assert (
        np.max(np.abs((matrix[:, N_INDEX] - half) * sigma * sigma[N_INDEX])) <= 1e-4
    )


@pytest.mark.parametrize("value", [0.15, 6.5], ids=["below", "above"])
def test_the_hessian_is_nan_where_n_leaves_the_range(likelihood, value) -> None:
    assert np.all(np.isnan(np.asarray(likelihood.hessian(_at_n(value)))))


def test_an_invalid_point_has_a_nan_hessian(likelihood) -> None:
    theta = TRUTH.copy()
    theta[NAMES.index("q")] = 1.5

    assert np.all(np.isnan(np.asarray(likelihood.hessian(theta))))
