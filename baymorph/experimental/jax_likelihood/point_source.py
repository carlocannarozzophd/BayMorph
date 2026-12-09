"""The image of an unresolved point source through the PSF, in JAX.

The operations of ``render_shifted_psf`` for the two PSFs the graph
implements, on static shapes. The source at ``(x0, y0)`` is anchored on the
native pixel ``floor(x0 + 0.5)``, ``floor(y0 + 0.5)``; the kernel is the
effective PSF at the phase ``anchor - x0`` on each axis, which lies in
``(-0.5, 0.5]``; the kernel times the flux is placed centred on the anchor,
and the part outside the stamp is lost, not redistributed.

- An empirical PSF with sub-pixel kernels: the kernel of
  ``EmpiricalPSF.kernel_at``. scipy's cubic spline is evaluated on scipy's own
  coefficient array, ``spline_filter(interleave(subpixel_kernels), order=3,
  mode="constant")``, computed once when the graph is built. Sample ``a`` of
  an axis sits at the coordinate ``(11 a + 5) + 11 phase`` of the interleaved
  grid, rounded as today rounds it; the four taps about it take the weights
  of the centred cubic B-spline at its own distance from them, and a tap
  beyond the edge of the array takes the value of the tap mirrored about the
  edge sample (``np.pad(..., mode="reflect")``). A sample whose coordinate
  lies outside ``[0, 11 K - 1]`` on either axis is zero, as scipy's
  ``map_coordinates`` gives the constant beyond the edges. Negative values
  are set to zero and the kernel is divided by its sum.
- A Gaussian PSF: the kernel of ``GaussianPSF.kernel_at``, the outer product
  of the integrals of the Gaussian over the pixels, divided by its sum.

The kernel has the side of the native kernel, so it is placed on the zero
canvas of the stamp extended by half that side and by the static margin of
the graph, and cropped as the Sérsic image is: no slice start is clamped for
any centre the graph accepts, and a kernel larger than the stamp is cropped
to it, as today.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import ndtr
from scipy.ndimage import spline_filter

from baymorph.experimental.jax_likelihood._backend import constant, keep_rounded
from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR, interleave

__all__ = [
    "EMPIRICAL_RULE",
    "GAUSSIAN_RULE",
    "PointSourceConstants",
    "cubic_bspline",
    "make_kernel_at",
    "make_point_source_renderer",
    "point_source_constants",
]

EMPIRICAL_RULE = (
    "cubic B-spline on scipy's coefficient array of the interleaved sub-pixel "
    "kernels, taps folded by the whole-sample mirror, a sample outside "
    "[0, 11K - 1] on either axis set to zero, clip at zero, unit sum"
)
"""The evaluation of the empirical kernel, in words, for the identity record."""

GAUSSIAN_RULE = "pixel-integrated Gaussian, side 25, unit sum"
"""The Gaussian kernel, in words, for the identity record."""

_OFFSET = (SUBPIXEL_FACTOR - 1) / 2
"""Coordinate, on the interleaved grid, of the zero phase of native pixel 0."""


@dataclass(frozen=True)
class PointSourceConstants:
    """Constants of the point-source kernel of one PSF.

    Attributes
    ----------
    kind : str
        ``"empirical"`` or ``"gaussian"``.
    side : int
        Side ``K`` of the kernel, odd.
    coefficients : jax.Array or None
        Empirical PSF: scipy's spline coefficients of the interleaved
        sub-pixel kernels, padded by two samples on every side by the
        whole-sample mirror.
    sigma : float or None
        Gaussian PSF: its standard deviation in native pixels.
    """

    kind: str
    side: int
    coefficients: jax.Array | None
    sigma: float | None


def point_source_constants(
    psf: Any,
    kind: str,
    side: int,
) -> tuple[PointSourceConstants, dict[str, np.ndarray]]:
    """Return the constants of the point-source kernel of a PSF.

    Parameters
    ----------
    psf : EmpiricalPSF or GaussianPSF
        Today's PSF object.
    kind : str
        ``"empirical"`` (with sub-pixel kernels) or ``"gaussian"``.
    side : int
        Side of the kernel: that of the sub-pixel kernels for an empirical
        PSF, the kernel size of the point-source renderer for a Gaussian.

    Returns
    -------
    PointSourceConstants
        The constants of the graph.
    dict of ndarray
        The arrays to fingerprint: the unpadded spline coefficients of an
        empirical PSF; none for a Gaussian.

    Raises
    ------
    ValueError
        If the side is not odd, or differs from that of the sub-pixel
        kernels of an empirical PSF.
    """
    side = int(side)

    if side % 2 != 1:
        raise ValueError(
            f"The point-source kernel needs an odd side; got {side}."
        )

    if kind == "gaussian":
        return (
            PointSourceConstants(
                kind=kind,
                side=side,
                coefficients=None,
                sigma=float(psf.sigma),
            ),
            {},
        )

    if kind != "empirical":
        raise ValueError(f"Unknown point-source kernel {kind!r}.")

    kernels = np.asarray(psf.subpixel_kernels, dtype=np.float64)

    if kernels.shape != (SUBPIXEL_FACTOR, SUBPIXEL_FACTOR, side, side):
        raise ValueError(
            "The sub-pixel kernels of this PSF have shape "
            f"{kernels.shape}; the point source needs "
            f"{(SUBPIXEL_FACTOR, SUBPIXEL_FACTOR, side, side)}."
        )

    coefficients = np.asarray(
        spline_filter(interleave(kernels), order=3, mode="constant"),
        dtype=np.float64,
    )
    padded = np.pad(coefficients, 2, mode="reflect")

    return (
        PointSourceConstants(
            kind=kind,
            side=side,
            coefficients=constant(padded, name="point-source spline coefficients"),
            sigma=None,
        ),
        {"point_source_coefficients": coefficients},
    )


def cubic_bspline(distance: jax.Array) -> jax.Array:
    """Return the centred cubic B-spline at ``distance``; zero from 2 on."""
    distance = jnp.abs(distance)
    inner = 2.0 / 3.0 - distance * distance + 0.5 * distance * distance * distance
    outer = (2.0 - distance) ** 3 / 6.0

    return jnp.where(
        distance < 1.0,
        inner,
        jnp.where(distance < 2.0, outer, 0.0),
    )


def _empirical_kernel_at(
    constants: PointSourceConstants,
) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """Return ``kernel_at(phase_x, phase_y)`` of an empirical PSF."""
    factor = SUBPIXEL_FACTOR
    side = constants.side
    padded = constants.coefficients
    padded_side = int(padded.shape[1])
    length = factor * side
    span = factor * (side - 1) + 1
    # Today's coordinates of the samples at the zero phase, 11 a + 5, and the
    # node of the first tap of sample a less that of sample 0, 11 a: exact.
    indices = factor * np.arange(side, dtype=np.float64) + _OFFSET
    strides = factor * np.arange(side, dtype=np.float64)

    def axis(phase):
        # Today: indices + factor * phase, the product rounded on its own.
        coordinates = indices + keep_rounded(factor * phase)
        base = jnp.floor(coordinates[0])
        # The distance of each sample from its second tap, 11 a + base: an
        # exact difference, in [0, 1] up to rounding of the coordinate.
        fraction = coordinates - (strides + base)
        weights = jnp.stack(
            [cubic_bspline(fraction + 1.0 - tap) for tap in range(4)],
            axis=-1,
        )
        inside = (coordinates >= 0.0) & (coordinates <= length - 1.0)
        # Tap s of sample a is node 11 a + base - 1 + s, padded row
        # 11 a + base + 1 + s: one slice of every eleventh row per tap. The
        # start lies in [0, 14], so the slice never runs off the array.
        first = (base + 1.0).astype(jnp.int32)

        return weights, first, inside

    def kernel_at(phase_x, phase_y):
        weights_y, first_y, inside_y = axis(phase_y)
        weights_x, first_x, inside_x = axis(phase_x)
        zero = jnp.int32(0)
        raw = jnp.zeros((side, side), dtype=jnp.float64)

        for row_tap in range(4):
            rows = lax.dynamic_slice(
                padded,
                (first_y + row_tap, zero),
                (span, padded_side),
            )[::factor]
            along_x = jnp.zeros((side, side), dtype=jnp.float64)

            for column_tap in range(4):
                block = lax.dynamic_slice(
                    rows,
                    (zero, first_x + column_tap),
                    (side, span),
                )[:, ::factor]
                along_x = along_x + weights_x[:, column_tap][None, :] * block

            raw = raw + weights_y[:, row_tap][:, None] * along_x

        raw = jnp.where(inside_y[:, None] & inside_x[None, :], raw, 0.0)
        # The derivative of the clip is zero at an exact zero.
        clipped = jnp.where(raw > 0.0, raw, 0.0)

        return clipped / jnp.sum(clipped)

    return kernel_at


def _gaussian_kernel_at(
    constants: PointSourceConstants,
) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """Return ``kernel_at(phase_x, phase_y)`` of a Gaussian PSF."""
    offsets = np.arange(constants.side, dtype=np.float64) - constants.side // 2
    sigma = constants.sigma

    def integrals(phase):
        # The integral over each pixel, taken at -|u| in the lower tail.
        distance = -jnp.abs(offsets + phase)

        return ndtr((distance + 0.5) / sigma) - ndtr((distance - 0.5) / sigma)

    def kernel_at(phase_x, phase_y):
        kernel = integrals(phase_y)[:, None] * integrals(phase_x)[None, :]

        return kernel / jnp.sum(kernel)

    return kernel_at


def make_kernel_at(
    constants: PointSourceConstants,
) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """Return ``kernel_at(phase_x, phase_y)``, today's normalized kernel.

    Pixel ``[b, a]`` of the kernel is the effective PSF at offset
    ``(a - K // 2 + phase_x, b - K // 2 + phase_y)``; the phases lie within
    half a pixel.
    """
    if constants.kind == "empirical":
        return _empirical_kernel_at(constants)

    return _gaussian_kernel_at(constants)


def make_point_source_renderer(
    constants: PointSourceConstants,
    shape: tuple[int, int],
    margin: int,
) -> Callable[[jax.Array, jax.Array, jax.Array], jax.Array]:
    """Return the function that renders a point source on a stamp.

    Parameters
    ----------
    constants : PointSourceConstants
        Constants of the kernel.
    shape : tuple of int
        Stamp shape ``(rows, columns)``.
    margin : int
        Static margin of the canvas: the anchor must lie between ``-margin``
        and ``rows + margin - 1`` (columns likewise), which every centre the
        graph accepts does.

    Returns
    -------
    callable
        ``render(flux, x0, y0)`` returning the image of the point source on
        the stamp.
    """
    rows, columns = shape
    pad = constants.side // 2
    padded_shape = (rows + 2 * pad + 2 * margin, columns + 2 * pad + 2 * margin)
    kernel_at = make_kernel_at(constants)

    def render(flux, x0, y0):
        anchor_x = jnp.floor(x0 + 0.5)
        anchor_y = jnp.floor(y0 + 0.5)
        kernel = kernel_at(-(x0 - anchor_x), -(y0 - anchor_y)) * flux
        # Kernel pixel [j, i] lands on stamp pixel (anchor - K // 2 + j, ...),
        # canvas pixel (anchor + margin + j, ...).
        canvas = jnp.zeros(padded_shape, dtype=jnp.float64)
        canvas = lax.dynamic_update_slice(
            canvas,
            kernel,
            (
                (anchor_y + margin).astype(jnp.int32),
                (anchor_x + margin).astype(jnp.int32),
            ),
        )

        return canvas[
            margin + pad:margin + pad + rows,
            margin + pad:margin + pad + columns,
        ]

    return render
