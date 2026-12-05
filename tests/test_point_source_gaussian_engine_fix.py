"""A point source under a Gaussian PSF is the Gaussian integrated over the pixels."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import erf

from baymorph.observation.effects import render_shifted_psf
from baymorph.simulation.psf import GaussianPSF

KERNEL_SIZE = 25
SHAPE = (41, 41)


def _pixel_integrated(x0: float, y0: float, sigma: float) -> np.ndarray:
    """Independent reference: the Gaussian integrated over every pixel.

    The kernel covers the 25 x 25 pixels around the pixel nearest the centre
    and holds unit flux; image pixel ``[j, i]`` spans ``i +- 1/2`` and
    ``j +- 1/2``.
    """
    reference = np.zeros(SHAPE)
    half = KERNEL_SIZE // 2
    anchor_x = int(np.floor(x0 + 0.5))
    anchor_y = int(np.floor(y0 + 0.5))
    columns = np.arange(anchor_x - half, anchor_x + half + 1)
    rows = np.arange(anchor_y - half, anchor_y + half + 1)
    scale = sigma * np.sqrt(2.0)

    def integral(offsets: np.ndarray) -> np.ndarray:
        return 0.5 * (erf((offsets + 0.5) / scale) - erf((offsets - 0.5) / scale))

    block = np.outer(integral(rows - y0), integral(columns - x0))
    reference[np.ix_(rows, columns)] = block / block.sum()

    return reference


@pytest.mark.parametrize("fwhm", [1.6, 1.7, 2.35, 3.0])
def test_a_point_source_under_a_gaussian_psf_is_the_pixel_integrated_gaussian(
    fwhm: float,
) -> None:
    """At every sub-pixel phase the image matches the closed form to 1e-12."""
    psf = GaussianPSF(fwhm=fwhm)
    phases = np.linspace(-0.5, 0.5, 9)

    for phase_x in phases:
        for phase_y in phases:
            x0 = 20.0 + phase_x
            y0 = 20.0 + phase_y
            image = render_shifted_psf(
                psf=psf,
                flux=1.0,
                x0=x0,
                y0=y0,
                shape=SHAPE,
                kernel_size=KERNEL_SIZE,
            )
            reference = _pixel_integrated(x0, y0, psf.sigma)

            assert np.max(np.abs(image - reference)) <= 1.0e-12 * reference.max()


@pytest.mark.parametrize("fwhm", [1.6, 2.35, 3.0])
def test_a_point_source_on_a_pixel_centre_is_the_gaussian_kernel(fwhm: float) -> None:
    psf = GaussianPSF(fwhm=fwhm)
    image = render_shifted_psf(
        psf=psf,
        flux=2.5,
        x0=20.0,
        y0=20.0,
        shape=SHAPE,
        kernel_size=KERNEL_SIZE,
    )
    half = KERNEL_SIZE // 2

    assert np.array_equal(
        image[20 - half : 20 + half + 1, 20 - half : 20 + half + 1],
        psf.kernel(KERNEL_SIZE) * 2.5,
    )
