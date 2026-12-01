"""Deterministic observation effects."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import shift

from baymorph.simulation.psf import (
    GaussianPSF,
    convolve_with_psf,
    validate_finite_nonnegative_kernel,
    validate_odd_kernel_shape,
)

FloatArray = NDArray[np.float64]

PSF_SHIFT_RINGING_TOLERANCE = 1.0e-2
"""Maximum tolerated negative-flux fraction after sub-pixel PSF shifting.

Cubic-spline (``order=3``) sub-pixel shifting of an already valid (finite,
non-negative, centred) PSF kernel can introduce small negative "ringing"
values as a pure numerical artifact, not as evidence of an invalid input
kernel. The fraction is not monotonic in the width of the kernel: for a
point-sampled Gaussian kernel of 25 px shifted by half a pixel on both axes
it is 0.13 at FWHM = 1.2 px, 3.7e-3 at 1.5 px, 1.1e-2 at 1.6 px, 1.3e-2 at
1.7 px, 9.8e-3 at 1.8 px, 1.1e-3 at 2.0 px and 7e-7 at 2.5 px, so the
tolerance rejects such a kernel at FWHM 1.6-1.7 px for some sub-pixel
positions only. The shift is used only by PSFs that have no sub-pixel
kernels and are not Gaussian: a Gaussian PSF places a point source by
evaluating the shifted Gaussian exactly at the pixel centres.
"""


def normalized_psf_kernel(
    psf: Any,
    *,
    kernel_size: int = 25,
) -> FloatArray:
    """Return a finite, non-negative, unit-normalized PSF kernel.

    Parameters
    ----------
    psf : object
        PSF object exposing a ``kernel()`` method.
    kernel_size : int, default=25
        Kernel size used for analytic Gaussian PSFs.

    Returns
    -------
    ndarray
        Unit-normalized two-dimensional PSF kernel.

    Raises
    ------
    TypeError
        If ``psf`` does not expose a ``kernel()`` method.
    ValueError
        If the kernel is not 2D, contains non-finite or negative values, has
        an even side (no central pixel), or has non-positive total flux.
        Invalid kernels are rejected, not repaired.
    """
    if not hasattr(psf, "kernel"):
        raise TypeError(
            "PSFEffect requires a PSF object exposing kernel()."
        )

    if (
        not isinstance(kernel_size, (int, np.integer))
        or kernel_size <= 0
        or kernel_size % 2 == 0
    ):
        raise ValueError(
            "PSF kernel_size must be a positive odd integer."
        )

    if isinstance(psf, GaussianPSF):
        kernel = psf.kernel(
            size=int(kernel_size),
        )
    else:
        kernel = psf.kernel()

    kernel_array = validate_finite_nonnegative_kernel(
        kernel,
        label="PSF",
    )
    validate_odd_kernel_shape(
        kernel_array,
        label="PSF",
    )

    total = float(kernel_array.sum())

    if total <= 0.0:
        raise ValueError(
            "PSF kernel must have positive sum."
        )

    return np.asarray(
        kernel_array / total,
        dtype=float,
    )


def render_shifted_psf(
    *,
    psf: Any,
    flux: float,
    x0: float,
    y0: float,
    shape: tuple[int, int],
    origin: tuple[float, float] = (0.0, 0.0),
    kernel_size: int = 25,
) -> FloatArray:
    """Render a flux-scaled PSF at an arbitrary sub-pixel position.

    The shifted kernel is normalized before placement on the requested
    footprint. Flux falling outside the footprint is therefore lost rather
    than redistributed into the retained pixels.

    A Gaussian PSF places the source by evaluating the Gaussian, centred at
    the sub-pixel position, at the centres of the pixels of a
    ``kernel_size`` kernel normalized to unit sum. This is the point-sampled
    convention of :meth:`GaussianPSF.kernel`, with which extended components
    are convolved, so a point source and a very compact component are drawn
    alike; at a pixel centre the kernel equals ``GaussianPSF.kernel()``.

    Numerical approximation
    ------------------------
    For any other PSF without sub-pixel kernels, sub-pixel positioning uses
    cubic-spline interpolation
    (:func:`scipy.ndimage.shift`, ``order=3``), which can introduce small
    negative "ringing" values even for an already valid input kernel. This
    is treated as a declared, bounded numerical approximation, not as
    evidence of an invalid kernel: the negative flux introduced by shifting
    is clipped and the kernel renormalized only if its fraction of the
    total shifted flux stays within ``PSF_SHIFT_RINGING_TOLERANCE``.
    Exceeding that tolerance raises, since it signals a pathologically
    undersampled input kernel or an excessive shift rather than benign
    interpolation noise.

    Parameters
    ----------
    psf : object
        PSF object exposing a ``kernel()`` method.
    flux : float
        Total pre-clipping point-source flux.
    x0, y0 : float
        Point-source centre in global pixel coordinates.
    shape : tuple of int
        Requested output shape as ``(height, width)``.
    origin : tuple of float, default=(0.0, 0.0)
        Global coordinate of the output pixel at local index ``(0, 0)``,
        ordered as ``(y_origin, x_origin)``.
    kernel_size : int, default=25
        Kernel size used for analytic Gaussian PSFs.

    Returns
    -------
    ndarray
        Point-source image on the requested footprint.

    Raises
    ------
    ValueError
        If the shifted kernel's negative-flux fraction exceeds
        ``PSF_SHIFT_RINGING_TOLERANCE``, if it has non-positive total
        flux, or if a side of the kernel is even (it has no central pixel).
    """
    if (
        len(shape) != 2
        or any(
            not isinstance(size, (int, np.integer))
            or size <= 0
            for size in shape
        )
    ):
        raise ValueError(
            "Point-source render shape must contain two positive integers."
        )

    if not np.isfinite(flux) or flux <= 0.0:
        raise ValueError(
            "Point-source flux must be finite and positive."
        )

    if not np.isfinite(x0) or not np.isfinite(y0):
        raise ValueError(
            "Point-source coordinates must be finite."
        )

    y_origin, x_origin = origin
    local_x = float(x0) - float(x_origin)
    local_y = float(y0) - float(y_origin)

    anchor_x = int(np.floor(local_x + 0.5))
    anchor_y = int(np.floor(local_y + 0.5))

    shift_x = local_x - anchor_x
    shift_y = local_y - anchor_y

    if getattr(psf, "has_subpixel_kernels", False):
        # AD-046: the effective PSF is known at sub-pixel offsets, so the
        # source is placed by interpolating between them instead of
        # shifting the native kernel.
        shifted_kernel = psf.kernel_at(-shift_x, -shift_y) * float(flux)
        return _place_kernel(shifted_kernel, shape, anchor_x, anchor_y)

    if getattr(psf, "includes_pixel_response", False):
        raise ValueError(
            "A PSF that already includes the pixel response must provide "
            "the effective PSF at sub-pixel offsets to place a point source "
            "(AD-046)."
        )

    if isinstance(psf, GaussianPSF):
        # A Gaussian centred at a sub-pixel offset is evaluated exactly at
        # the pixel centres, instead of shifting the point-sampled kernel by
        # spline interpolation.
        shifted_kernel = _shifted_gaussian_kernel(
            psf.sigma,
            shift_x,
            shift_y,
            kernel_size,
        ) * float(flux)
        return _place_kernel(shifted_kernel, shape, anchor_x, anchor_y)

    kernel = normalized_psf_kernel(
        psf,
        kernel_size=kernel_size,
    )

    shifted_kernel = shift(
        kernel,
        shift=(shift_y, shift_x),
        order=3,
        mode="constant",
        cval=0.0,
        prefilter=True,
    )

    shifted_total_signed = float(
        shifted_kernel.sum()
    )

    if shifted_total_signed <= 0.0:
        raise ValueError(
            "Shifted PSF kernel has non-positive flux."
        )

    negative_flux = float(
        -shifted_kernel[shifted_kernel < 0.0].sum()
    )
    negative_flux_fraction = negative_flux / shifted_total_signed

    if negative_flux_fraction > PSF_SHIFT_RINGING_TOLERANCE:
        raise ValueError(
            "Sub-pixel PSF shift produced negative flux of "
            f"{negative_flux_fraction:.3e} of total, exceeding the "
            "declared cubic-spline ringing tolerance of "
            f"{PSF_SHIFT_RINGING_TOLERANCE:.3e}. This indicates an "
            "undersampled or pathological kernel, or an excessive shift, "
            "not a benign interpolation artifact."
        )

    shifted_kernel = np.clip(
        shifted_kernel,
        a_min=0.0,
        a_max=None,
    )

    shifted_total = float(
        shifted_kernel.sum()
    )

    shifted_kernel /= shifted_total
    shifted_kernel *= float(flux)

    return _place_kernel(shifted_kernel, shape, anchor_x, anchor_y)


def _shifted_gaussian_kernel(
    sigma: float,
    shift_x: float,
    shift_y: float,
    kernel_size: int,
) -> FloatArray:
    """Return a Gaussian kernel centred at a sub-pixel offset.

    Parameters
    ----------
    sigma : float
        Standard deviation of the circular Gaussian, in pixels.
    shift_x, shift_y : float
        Offset of the centre of the Gaussian from the centre of the kernel,
        in pixels.
    kernel_size : int
        Side of the square kernel, a positive odd integer.

    Returns
    -------
    ndarray
        Kernel whose pixel ``[b, a]`` is the Gaussian evaluated at the centre
        of the pixel at offset ``(a - h, b - h)`` from the centre of the
        kernel, ``h = kernel_size // 2``, normalized to unit sum. With no
        offset it equals ``GaussianPSF.kernel(kernel_size)`` bit for bit.
    """
    if (
        not isinstance(kernel_size, (int, np.integer))
        or kernel_size <= 0
        or kernel_size % 2 == 0
    ):
        raise ValueError(
            "Gaussian PSF kernel size must be a positive odd integer."
        )

    center = kernel_size // 2
    y, x = np.mgrid[0:kernel_size, 0:kernel_size]

    radius_squared = (
        (x - center - float(shift_x)) ** 2
        + (y - center - float(shift_y)) ** 2
    )

    kernel = np.exp(
        -0.5 * radius_squared / float(sigma) ** 2
    )

    return kernel / kernel.sum()


def _place_kernel(
    shifted_kernel: FloatArray,
    shape: tuple[int, int],
    anchor_x: int,
    anchor_y: int,
) -> FloatArray:
    """Place a flux-scaled kernel centred on a pixel of a footprint.

    The kernel centre falls on the local pixel ``(anchor_y, anchor_x)``;
    the part of the kernel outside the footprint is lost. A kernel with an
    even side has no central pixel and is refused, as in the convolution.
    """
    validate_odd_kernel_shape(
        shifted_kernel,
        label="Point-source PSF",
    )

    image = np.zeros(
        shape,
        dtype=float,
    )

    kernel_height, kernel_width = shifted_kernel.shape
    half_height = kernel_height // 2
    half_width = kernel_width // 2

    image_y_min = max(
        0,
        anchor_y - half_height,
    )
    image_y_max = min(
        shape[0],
        anchor_y - half_height + kernel_height,
    )
    image_x_min = max(
        0,
        anchor_x - half_width,
    )
    image_x_max = min(
        shape[1],
        anchor_x - half_width + kernel_width,
    )

    if (
        image_y_min >= image_y_max
        or image_x_min >= image_x_max
    ):
        return image

    kernel_y_min = image_y_min - (
        anchor_y - half_height
    )
    kernel_y_max = kernel_y_min + (
        image_y_max - image_y_min
    )
    kernel_x_min = image_x_min - (
        anchor_x - half_width
    )
    kernel_x_max = kernel_x_min + (
        image_x_max - image_x_min
    )

    image[
        image_y_min:image_y_max,
        image_x_min:image_x_max,
    ] = shifted_kernel[
        kernel_y_min:kernel_y_max,
        kernel_x_min:kernel_x_max,
    ]

    return image


class PSFEffect:
    """Convolve a finite expected image with a normalized PSF kernel."""

    def __init__(
        self,
        psf: Any,
        *,
        kernel_size: int = 25,
    ) -> None:
        normalized_psf_kernel(
            psf,
            kernel_size=kernel_size,
        )

        self.psf = psf
        self.kernel_size = int(kernel_size)

    def normalized_kernel(self) -> FloatArray:
        """Return the finite unit-normalized PSF kernel."""
        return normalized_psf_kernel(
            self.psf,
            kernel_size=self.kernel_size,
        )

    def apply(
        self,
        image: ArrayLike,
    ) -> FloatArray:
        """Convolve the finite input image with the configured PSF.

        The kernel was validated when this effect was constructed and cannot
        have changed since, so it is not revalidated here.
        """
        return np.asarray(
            convolve_with_psf(
                np.asarray(
                    image,
                    dtype=float,
                ),
                self.psf,
                kernel_size=self.kernel_size,
            ),
            dtype=float,
        )
