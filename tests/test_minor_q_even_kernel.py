"""A PSF kernel without a central pixel is refused before any convolution."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.models.sersic import SersicModel
from baymorph.observation.convolved import ConvolvedModel
from baymorph.observation.effects import PSFEffect
from baymorph.simulation.psf import EmpiricalPSF, convolve_with_psf


class _KernelPSF:
    """A custom PSF object whose kernel excludes the pixel response."""

    includes_pixel_response = False

    def __init__(self, kernel: np.ndarray) -> None:
        self._kernel = kernel

    def kernel(self) -> np.ndarray:
        return self._kernel


def _delta_kernel(rows: int, columns: int) -> np.ndarray:
    kernel = np.zeros((rows, columns))
    kernel[rows // 2, columns // 2] = 1.0

    return kernel


def _delta_image() -> np.ndarray:
    image = np.zeros((21, 25))
    image[10, 12] = 1.0

    return image


@pytest.mark.parametrize("shape", [(6, 6), (64, 64), (5, 8), (8, 5)])
def test_convolution_refuses_a_kernel_with_an_even_side(
    shape: tuple[int, int],
) -> None:
    kernel = _delta_kernel(*shape)

    with pytest.raises(ValueError, match="must be odd"):
        convolve_with_psf(_delta_image(), EmpiricalPSF(kernel))

    with pytest.raises(ValueError, match="must be odd"):
        PSFEffect(_KernelPSF(kernel)).apply(_delta_image())


def test_a_convolved_model_refuses_an_even_kernel_before_rendering() -> None:
    model = SersicModel(flux=1.0, re=3.0, n=1.0, q=0.8, theta=0.3, x0=12.0, y0=10.0)

    # The PSF effect of the model refuses the kernel at construction.
    with pytest.raises(ValueError, match="must be odd"):
        ConvolvedModel(model, _KernelPSF(_delta_kernel(6, 6)))

    # A kernel that turns even after construction is refused at rendering.
    psf = _KernelPSF(_delta_kernel(5, 5))
    convolved = ConvolvedModel(model, psf)
    psf._kernel = _delta_kernel(6, 6)

    with pytest.raises(ValueError, match="must be odd"):
        convolved.render((21, 25))

    with pytest.raises(ValueError, match="must be odd"):
        convolved.render_components((21, 25))


@pytest.mark.parametrize("shape", [(5, 5), (5, 7), (25, 25)])
def test_an_odd_kernel_keeps_the_image_in_place(shape: tuple[int, int]) -> None:
    convolved = convolve_with_psf(_delta_image(), EmpiricalPSF(_delta_kernel(*shape)))

    assert np.unravel_index(np.argmax(convolved), convolved.shape) == (10, 12)
    assert convolved.sum() == pytest.approx(1.0, abs=1e-12)
