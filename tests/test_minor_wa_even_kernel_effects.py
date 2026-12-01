"""The PSF effect and the point-source placement refuse a kernel with an even side.

The convolution already refuses such a kernel, which has no central pixel; the
normalized kernel of a PSF effect and the placement of a point source refuse it
too, so a point source cannot be drawn one pixel away from the extended
components convolved with the same PSF.
"""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.observation.effects import (
    PSFEffect,
    normalized_psf_kernel,
    render_shifted_psf,
)


class _KernelPSF:
    """A custom PSF object whose kernel excludes the pixel response."""

    includes_pixel_response = False

    def __init__(self, kernel: np.ndarray) -> None:
        self._kernel = kernel

    def kernel(self) -> np.ndarray:
        return self._kernel


class _SubpixelPSF(_KernelPSF):
    """A custom PSF giving its effective kernel at sub-pixel offsets."""

    includes_pixel_response = True
    has_subpixel_kernels = True

    def kernel_at(self, dx: float, dy: float) -> np.ndarray:
        return self._kernel


def _delta_kernel(rows: int, columns: int) -> np.ndarray:
    kernel = np.zeros((rows, columns))
    kernel[rows // 2, columns // 2] = 1.0

    return kernel


EVEN_SHAPES = [(6, 6), (64, 64), (5, 8), (8, 5)]


@pytest.mark.parametrize("shape", EVEN_SHAPES)
def test_the_normalized_kernel_refuses_an_even_side(shape) -> None:
    psf = _KernelPSF(_delta_kernel(*shape))

    with pytest.raises(ValueError, match="must be odd"):
        normalized_psf_kernel(psf)

    with pytest.raises(ValueError, match="must be odd"):
        PSFEffect(psf)


@pytest.mark.parametrize("psf_type", [_KernelPSF, _SubpixelPSF])
@pytest.mark.parametrize("shape", EVEN_SHAPES)
def test_a_point_source_refuses_a_kernel_with_an_even_side(psf_type, shape) -> None:
    with pytest.raises(ValueError, match="must be odd"):
        render_shifted_psf(
            psf=psf_type(_delta_kernel(*shape)),
            flux=1.0,
            x0=12.0,
            y0=10.0,
            shape=(21, 25),
        )


@pytest.mark.parametrize("psf_type", [_KernelPSF, _SubpixelPSF])
@pytest.mark.parametrize("shape", [(5, 5), (5, 7), (7, 5)])
def test_an_odd_kernel_places_the_point_source_on_its_pixel(psf_type, shape) -> None:
    image = render_shifted_psf(
        psf=psf_type(_delta_kernel(*shape)),
        flux=2.0,
        x0=12.0,
        y0=10.0,
        shape=(21, 25),
    )

    assert np.unravel_index(np.argmax(image), image.shape) == (10, 12)
    assert image.sum() == pytest.approx(2.0, abs=1e-12)
