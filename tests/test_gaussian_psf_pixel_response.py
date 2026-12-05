"""A Gaussian PSF is seen through square pixels.

A pixel records the integral of the image over its area, so a model drawn
through a Gaussian PSF must be the Gaussian integrated over the pixels. The
references are exact: the integral of a Gaussian over a pixel is a
difference of error functions, a point source and an n = 0.5 Sérsic profile
aligned with the axes stay separable Gaussians through the PSF, and their
images are products of such differences.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import erf

from baymorph.fitting import Parameter, ParameterSet
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.likelihood import GaussianImageLikelihood
from baymorph.models import PointSourceModel, SersicModel
from baymorph.observation.convolved import ConvolvedModel
from baymorph.observation.point_source import PSFPointSourceRenderer
from baymorph.pipeline.checkpoint_signing import runtime_psf_checkpoint_signature
from baymorph.rendering.effective_psf import RENDERING_CONVENTION
from baymorph.simulation import SyntheticSersic, make_observation
from baymorph.simulation.psf import EmpiricalPSF, GaussianPSF

SHAPE = (61, 61)
CENTRE = 30.0
PHASES = ((0.0, 0.0), (0.3, -0.2), (0.5, 0.5), (-0.45, 0.17))


def _pixel_integral(offsets: np.ndarray, sigma: float) -> np.ndarray:
    scale = sigma * np.sqrt(2.0)

    return 0.5 * (erf((offsets + 0.5) / scale) - erf((offsets - 0.5) / scale))


def _separable(sigma_x: float, sigma_y: float, x0: float, y0: float) -> np.ndarray:
    pixels = np.arange(SHAPE[0], dtype=float)

    return np.outer(
        _pixel_integral(pixels - y0, sigma_y),
        _pixel_integral(pixels - x0, sigma_x),
    )


@pytest.mark.parametrize(("dx", "dy"), PHASES)
def test_a_point_source_is_the_gaussian_integrated_over_the_pixels(dx, dy):
    psf = GaussianPSF(fwhm=2.5)
    x0, y0 = CENTRE + dx, CENTRE + dy

    image = PSFPointSourceRenderer(psf).render(
        PointSourceModel(flux=1.0, x0=x0, y0=y0), SHAPE
    )
    reference = _separable(psf.sigma, psf.sigma, x0, y0)
    rows, columns = np.indices(SHAPE, dtype=float)
    total = image.sum()
    centroid_x = float(np.sum(image * columns) / total)
    centroid_y = float(np.sum(image * rows) / total)
    variance_x = float(np.sum(image * (columns - centroid_x) ** 2) / total)
    variance_y = float(np.sum(image * (rows - centroid_y) ** 2) / total)

    assert np.abs(image - reference).max() <= 1e-12 * reference.max()
    assert centroid_x == pytest.approx(x0, abs=1e-10)
    assert centroid_y == pytest.approx(y0, abs=1e-10)
    # The pixel adds the variance of a uniform distribution, 1/12 px^2.
    assert variance_x == pytest.approx(psf.sigma**2 + 1.0 / 12.0, abs=1e-6)
    assert variance_y == pytest.approx(psf.sigma**2 + 1.0 / 12.0, abs=1e-6)


def test_the_peak_of_a_centred_point_source_includes_the_pixel():
    psf = GaussianPSF(fwhm=2.5)

    image = PSFPointSourceRenderer(psf).render(
        PointSourceModel(flux=1.0, x0=CENTRE, y0=CENTRE), SHAPE
    )

    # (erf(0.5 / (sigma sqrt 2)))^2 = 0.131286 for sigma = 1.06165 px; the
    # Gaussian sampled at the pixel centre would give 0.141207.
    assert image.max() == pytest.approx(0.131286, abs=1e-6)


@pytest.mark.parametrize("fwhm", (2.2, 2.5, 3.5))
def test_a_gaussian_profile_is_drawn_exactly(fwhm):
    psf = GaussianPSF(fwhm=fwhm)
    worst = 0.0
    worst_flux = 0.0

    for re in (1.0, 3.0, 8.0):
        for q in (1.0, 0.5, 0.25):
            for theta in (0.0, np.pi / 2):
                for dx, dy in PHASES:
                    x0, y0 = CENTRE + dx, CENTRE + dy
                    major = re / np.sqrt(2.0 * np.log(2.0))
                    sigma_x, sigma_y = (
                        (major, q * major) if theta == 0.0 else (q * major, major)
                    )
                    reference = _separable(
                        np.hypot(sigma_x, psf.sigma),
                        np.hypot(sigma_y, psf.sigma),
                        x0,
                        y0,
                    )
                    model = SersicModel(
                        flux=1.0, re=re, n=0.5, q=q, theta=theta, x0=x0, y0=y0
                    )
                    image = ConvolvedModel(model, psf).render(SHAPE)
                    worst = max(
                        worst, np.abs(image - reference).max() / reference.max()
                    )
                    worst_flux = max(worst_flux, abs(image.sum() - reference.sum()))

    assert worst <= 1e-4
    assert worst_flux <= 2e-5


@pytest.mark.parametrize(("n", "re"), ((1.0, 5.0), (4.0, 20.0)))
def test_the_flux_of_a_thin_component_does_not_follow_its_phase(n, re):
    psf = GaussianPSF(fwhm=2.5)
    fluxes = []

    for phase in np.linspace(0.0, 0.5, 6):
        model = SersicModel(
            flux=1.0, re=re, n=n, q=0.25, theta=0.0, x0=100.0, y0=100.0 + phase
        )
        fluxes.append(ConvolvedModel(model, psf).render((201, 201)).sum())

    assert (max(fluxes) - min(fluxes)) / np.mean(fluxes) <= 1e-5


def test_a_simulated_observation_is_drawn_as_a_fit_draws_it():
    galaxy = SyntheticSersic(
        flux=2000.0, re=4.0, n=2.0, q=0.6, theta=0.5, x0=25.3, y0=24.8
    )

    observation = make_observation(
        galaxy,
        (51, 51),
        sky=0.0,
        psf_fwhm=2.5,
        poisson_noise=False,
        read_noise_sigma=None,
    )
    expected = ConvolvedModel(galaxy, GaussianPSF(fwhm=2.5)).render((51, 51))

    assert np.abs(observation.image - expected).max() <= 1e-12 * expected.max()
    np.testing.assert_array_equal(observation.psf_kernel, GaussianPSF(2.5).kernel())


def test_the_kernels_are_the_effective_psf_and_its_phases():
    psf = GaussianPSF(fwhm=2.5)
    cube = psf.subpixel_kernels()

    assert psf.includes_pixel_response
    assert psf.has_subpixel_kernels
    assert cube.shape == (11, 11, 25, 25)
    np.testing.assert_array_equal(cube[5, 5], psf.kernel())
    np.testing.assert_allclose(cube.sum(axis=(-2, -1)), 1.0, rtol=0, atol=1e-12)
    # It is the layout of an empirical PSF, which accepts it.
    EmpiricalPSF(kernel_array=psf.kernel(), subpixel_kernels=cube)
    np.testing.assert_array_equal(cube[5, 8], psf.kernel_at(3 / 11, 0.0))


def test_the_rendering_convention_enters_the_checkpoint_signature():
    signature = runtime_psf_checkpoint_signature(GaussianPSF(fwhm=2.5))
    state = signature["state"]

    # The PSF of an earlier version had the FWHM alone in its state, so its
    # checkpoints do not match.
    assert set(state) == {"fwhm", "rendering_convention"}
    assert state["fwhm"] == 2.5
    assert state["rendering_convention"] == RENDERING_CONVENTION


def test_a_changed_fwhm_renders_with_the_new_gaussian():
    model = SersicModel(flux=1.0, re=2.0, n=4.0, q=0.8, theta=0.3, x0=30.2, y0=29.7)
    psf = GaussianPSF(fwhm=2.0)
    ConvolvedModel(model, psf).render(SHAPE)

    psf.fwhm = 3.0
    changed = ConvolvedModel(model, psf).render(SHAPE)
    fresh = ConvolvedModel(model, GaussianPSF(fwhm=3.0)).render(SHAPE)

    np.testing.assert_array_equal(changed, fresh)


def test_the_problem_refuses_a_psf_that_includes_the_pixel():
    data = np.zeros((21, 21))
    likelihood = GaussianImageLikelihood(data=data, noise=np.ones(data.shape))

    for psf in (
        GaussianPSF(fwhm=2.5),
        EmpiricalPSF(kernel_array=GaussianPSF(fwhm=2.5).kernel()),
    ):
        with pytest.raises(ValueError, match="pixel twice"):
            ImageInferenceProblem(
                model_factory=lambda *, flux: None,
                parameters=ParameterSet([Parameter("flux", 1.0, 10.0)]),
                likelihood=likelihood,
                psf=psf,
            )
