"""The Hessian of the JAX likelihood: exact block, and the row of n.

Entries are compared on ``H_kl sigma_k sigma_l``, with ``sigma`` from the
inverse of the negative Hessian itself. The block of every parameter but
``n`` is exact; the row and column of ``n`` are central differences of the
exact gradient in ``n``.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

from baymorph.experimental.jax_likelihood import build_jax_likelihood  # noqa: E402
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
        Parameter("n", prior=UniformPrior(0.5, 6.0)),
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


def test_the_row_of_n_is_nan_where_its_stencil_leaves_the_range(likelihood) -> None:
    theta = TRUTH.copy()
    theta[N_INDEX] = 6.0
    matrix = np.asarray(likelihood.hessian(theta))
    rest = np.delete(np.delete(matrix, N_INDEX, axis=0), N_INDEX, axis=1)

    assert np.all(np.isnan(matrix[N_INDEX])) and np.all(np.isnan(matrix[:, N_INDEX]))
    assert np.all(np.isfinite(rest))


def test_an_invalid_point_has_a_nan_hessian(likelihood) -> None:
    theta = TRUTH.copy()
    theta[NAMES.index("q")] = 1.5

    assert np.all(np.isnan(np.asarray(likelihood.hessian(theta))))
