"""Tests for Dynesty fits with PSF convolution."""

import numpy as np
import pytest

from baymorph.core import make_constant_noise_map
from baymorph.fitting import (
    DynestyFitter,
    Parameter,
    ParameterSet,
)
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.likelihood import GaussianImageLikelihood
from baymorph.models import SersicModel
from baymorph.simulation import GaussianPSF


class _OpticalPSF:
    """A PSF whose kernel does not include the pixel response.

    The problem convolves the rendered image with such a kernel; the
    Gaussian PSF of BayMorph includes the pixel, so it is refused there.
    """

    includes_pixel_response = False

    def kernel(self, size=None):
        del size
        offsets = np.arange(25) - 12
        sigma = 3.0 / 2.354820045
        kernel = np.exp(
            -0.5 * (offsets[:, None] ** 2 + offsets[None, :] ** 2) / sigma**2
        )

        return kernel / kernel.sum()



def test_dynesty_uses_image_problem_psf():
    """Dynesty should use PSF convolution owned by ImageInferenceProblem."""
    data = SersicModel(
        flux=1000.0,
        re=8.0,
        n=2.0,
        q=0.8,
        theta=0.0,
        x0=30.0,
        y0=30.0,
    ).render(
        shape=(60, 60)
    )

    noise = make_constant_noise_map(
        data.shape,
        sigma=1.0,
    )

    likelihood = GaussianImageLikelihood(
        data=data,
        noise=noise,
    )

    parameters = ParameterSet(
        [
            Parameter(
                name="flux",
                lower=100.0,
                upper=2000.0,
            ),
        ]
    )

    psf = _OpticalPSF()

    def model_factory(
        *,
        flux,
    ):
        return SersicModel(
            flux=flux,
            re=8.0,
            n=2.0,
            q=0.8,
            theta=0.0,
            x0=30.0,
            y0=30.0,
        )

    problem = ImageInferenceProblem(
        model_factory=model_factory,
        parameters=parameters,
        likelihood=likelihood,
        psf=psf,
    )
    fitter = DynestyFitter(
        problem=problem,
    )

    theta = np.array(
        [
            1000.0,
        ]
    )

    model_image = fitter.render_model(
        theta
    )

    unconvolved_image = model_factory(
        flux=1000.0,
    ).render(
        shape=data.shape
    )

    assert model_image.shape == data.shape
    assert np.all(np.isfinite(model_image))
    assert not np.allclose(
        model_image,
        unconvolved_image,
    )


def test_the_problem_refuses_a_gaussian_psf():
    """A Gaussian PSF includes the pixel, so the problem must not convolve with it."""
    data = np.zeros((20, 20))
    likelihood = GaussianImageLikelihood(
        data=data,
        noise=make_constant_noise_map(data.shape, sigma=1.0),
    )

    with pytest.raises(ValueError, match="pixel twice"):
        ImageInferenceProblem(
            model_factory=lambda *, flux: None,
            parameters=ParameterSet([Parameter(name="flux", lower=1.0, upper=2.0)]),
            likelihood=likelihood,
            psf=GaussianPSF(fwhm=3.0),
        )
