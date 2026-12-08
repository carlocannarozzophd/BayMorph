"""The JAX rendering against today's ``ConvolvedModel``, stage by stage.

With ``r_core`` equal to today's stop ring and the Gauss-Legendre rule of
order 4, the JAX graph is today's rendering: images within 1e-12 of the peak
and of the flux, log-likelihoods within 1e-6 nat.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

from scipy.signal import fftconvolve  # noqa: E402

from baymorph.experimental.jax_likelihood import (  # noqa: E402
    build_jax_likelihood,
    effective,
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
from baymorph.simulation.psf import (  # noqa: E402
    EmpiricalPSF,
    GaussianPSF,
    _PaddedKernelTransform,
)


@pytest.fixture(scope="module", autouse=True)
def _release_compiled_graphs():
    """Free the graphs compiled here once the module is done."""
    yield
    jax.clear_caches()


SIDE = 29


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


def _problem(psf, background, truth, *, gain, correlated, masked, centre):
    factory = ObservedModelFactory(
        "single_sersic", background_model=background, psf=psf
    )
    parameters = [
        Parameter("flux", prior=LogUniformPrior(10.0, 1e6)),
        Parameter("re", prior=LogUniformPrior(1.0, 20.0)),
        Parameter("n", prior=UniformPrior(0.5, 6.0)),
        Parameter("q", prior=UniformPrior(0.25, 1.0)),
        Parameter("theta", prior=UniformPrior(-np.pi / 2, np.pi / 2), period=np.pi),
        Parameter("x0", prior=UniformPrior(*centre)),
        Parameter("y0", prior=UniformPrior(*centre)),
        Parameter("background_level", prior=UniformPrior(-3.0, 3.0)),
    ]

    if background == "plane":
        parameters += [
            Parameter("background_gradient_x", prior=UniformPrior(-0.1, 0.1)),
            Parameter("background_gradient_y", prior=UniformPrior(-0.1, 0.1)),
        ]

    image = factory(**dict(zip(factory.parameter_names, truth))).render(
        (SIDE, SIDE)
    )
    data = image + np.random.default_rng(7).normal(size=image.shape)
    mask = None

    if masked:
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

    return ImageInferenceProblem(
        model_factory=factory,
        parameters=ParameterSet(parameters),
        likelihood=likelihood,
    )


def _today_stop_ring(theta) -> int:
    """Today's stop ring at ``theta``, as the semi-analytic refinement finds it."""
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


@pytest.mark.parametrize("path", list(PSFS))
def test_native_convolution_matches_the_padded_kernel_transform(path) -> None:
    psf = PSFS[path]()
    kernel = psf.kernel(size=25) if path == "gaussian" else psf.kernel()
    kernel = kernel / kernel.sum()
    side = kernel.shape[0]
    shape = (SIDE + side - 1, SIDE + side - 1)
    image = np.random.default_rng(1).gamma(2.0, size=shape)
    transform = _PaddedKernelTransform(kernel, shape)
    expected = transform(image)
    values = np.asarray(
        effective.native_convolution(
            image, transform.kernel_transform, transform.fft_shape,
            (side - 1) // 2, shape,
        )
    )

    assert np.max(np.abs(values - expected)) <= 1e-14 * np.max(expected)


@pytest.mark.parametrize("path", list(PSFS))
def test_polyphase_samples_match_the_polyphase_convolution(path) -> None:
    psf = PSFS[path]()
    convolution = (
        psf.fine_convolution(size=25) if path == "gaussian" else psf.fine_convolution()
    )
    fine = np.random.default_rng(2).gamma(2.0, size=(319, 319))
    expected = convolution(fine)
    values = np.asarray(
        effective.polyphase_samples(
            fine, convolution._spectra, convolution._length, convolution.samples
        )
    )

    assert np.max(np.abs(values - expected)) <= 1e-14 * np.max(expected)


# Centres: a native pixel centre, a native corner (also a fine edge line and
# vertex), 1 px from the stamp edge with a centre prior that reaches it, and a
# generic one; each with its own profile, background and noise model.
CASES = {
    "pixel centre": dict(
        theta=[3000.0, 1.0, 6.0, 0.25, 0.0, 14.0, 14.0, 0.3],
        background="constant", gain=2.0, correlated=False, masked=False,
        centre=(10.0, 18.0),
    ),
    "native corner": dict(
        theta=[3000.0, 1.0, 3.0, 0.25, 0.3, 14.5, 13.5, 0.3, 0.01, -0.02],
        background="plane", gain=2.0, correlated=True, masked=True,
        centre=(10.0, 18.0),
    ),
    "near the edge": dict(
        theta=[3000.0, 2.0, 2.0, 0.7, 1.0, 1.0, 26.6, 0.3],
        background="constant", gain=None, correlated=True, masked=False,
        centre=(0.5, SIDE - 1.5),
    ),
    "generic": dict(
        theta=[3000.0, 1.5, 0.5, 0.4, np.pi / 4, 14.37, 13.81, 0.3, -0.01, 0.03],
        background="plane", gain=None, correlated=False, masked=True,
        centre=(10.0, 18.0),
    ),
}


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("path", list(PSFS))
def test_the_identity_settings_reproduce_today(path, case) -> None:
    settings = dict(CASES[case])
    theta = np.asarray(settings.pop("theta"))
    problem = _problem(PSFS[path](), truth=theta, **settings)
    likelihood = build_jax_likelihood(
        problem, r_core=_today_stop_ring(theta), gl_order=4
    )
    model, source = (np.asarray(image) for image in likelihood.render_prediction(theta))
    today_model, today_source = problem.render_prediction(theta)

    for image, today in ((model, today_model), (source, today_source)):
        assert np.max(np.abs(image - today)) <= 1e-12 * np.max(today)
        assert abs(np.sum(image - today)) <= 1e-12 * theta[0]

    assert int(likelihood.status(theta)) == 0
    assert abs(
        float(likelihood.log_likelihood(theta)) - problem.log_likelihood(theta)
    ) <= 1e-6
