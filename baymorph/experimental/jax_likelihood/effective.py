"""The effective-PSF rendering of a Sérsic source, in JAX.

The operations of ``ConvolvedModel._render_effective`` for one Sérsic
component, on static shapes:

- the profile sampled at the native pixel centres of the extended domain,
  weighted by one minus the window within the native box of the window, and
  convolved with the native kernel by today's padded transform;
- the cells of the fine box (:mod:`.sersic`), weighted by the window,
  convolved with the sub-pixel kernels by today's polyphase spectra and read
  at the native pixel centres;
- both cropped to the stamp and added.

Every constant (kernel transform, polyphase spectra, shapes) comes from
today's objects. The boxes move with the centre through dynamic slices on
arrays padded by a static margin, computed by the builder so that no slice
start is ever clamped for the centres the graph accepts; a clamped slice
would move a box near an edge instead of clipping it as today does.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import erfc

from baymorph.experimental.jax_likelihood import sersic
from baymorph.rendering.effective_psf import (
    SUBPIXEL_FACTOR,
    WINDOW_HALF,
    WINDOW_RADIUS,
    WINDOW_WIDTH,
)

__all__ = [
    "RenderConstants",
    "make_source_renderer",
    "native_convolution",
    "native_point_samples",
    "polyphase_samples",
    "required_margin",
    "smooth_window",
]

NATIVE_BOX = 2 * WINDOW_HALF + 1
"""Side, in native pixels, of the box that holds the window."""


@dataclass(frozen=True)
class RenderConstants:
    """Constants of the rendering of one stamp through one PSF.

    Attributes
    ----------
    shape : tuple of int
        Stamp shape ``(rows, columns)``.
    kernel_side : int
        Side ``K`` of the native kernel, odd.
    margin : int
        Static padding, in native pixels, of the arrays the boxes move in.
    fft_shape : tuple of int
        Shape of the padded transform of the native convolution.
    native_transform : jax.Array
        Transform of the zero-padded native kernel, complex128.
    polyphase_spectra : jax.Array
        Transforms of the corrected sub-pixel kernels, complex128, one row
        per fine cell position.
    polyphase_length : int
        Side of the transforms of the polyphase convolution.
    polyphase_samples : int
        Side of the native samples it returns, ``2 * WINDOW_HALF + K``.
    """

    shape: tuple[int, int]
    kernel_side: int
    margin: int
    fft_shape: tuple[int, int]
    native_transform: jax.Array
    polyphase_spectra: jax.Array
    polyphase_length: int
    polyphase_samples: int

    @property
    def pad(self) -> int:
        """Return the extension of the stamp on every side, ``K // 2``."""
        return self.kernel_side // 2

    @property
    def extended_shape(self) -> tuple[int, int]:
        """Return the shape of the PSF-extended domain."""
        return (
            self.shape[0] + 2 * self.pad,
            self.shape[1] + 2 * self.pad,
        )

    def centre_range(self) -> tuple[int, int, int, int]:
        """Return the native rows and columns the box centre may take.

        Returns
        -------
        tuple of int
            ``(lowest row, highest row, lowest column, highest column)`` of
            ``floor(y + 0.5)`` and ``floor(x + 0.5)`` for which every
            dynamic slice of the graph stays inside its padded array.
        """
        rows, columns = self.shape
        lowest = WINDOW_HALF - self.margin
        upper = self.margin - WINDOW_HALF - 1

        return lowest, rows + upper, lowest, columns + upper


def required_margin(
    shape: tuple[int, int],
    rows: tuple[float, float],
    columns: tuple[float, float],
) -> int:
    """Return the static margin the boxes need for a range of centres.

    Parameters
    ----------
    shape : tuple of int
        Stamp shape ``(rows, columns)``.
    rows, columns : tuple of float
        Lowest and highest ``y0`` and ``x0`` the graph must accept.

    Returns
    -------
    int
        The smallest margin ``M >= 0`` for which the polyphase samples and
        the native box of every such centre lie inside the padded arrays:
        ``WINDOW_HALF - M <= floor(c + 0.5) <= L + M - WINDOW_HALF - 1`` on
        each axis.
    """
    margin = 0

    for (lowest, highest), side in ((rows, shape[0]), (columns, shape[1])):
        first = int(np.floor(float(lowest) + 0.5))
        last = int(np.floor(float(highest) + 0.5))
        margin = max(margin, WINDOW_HALF - first, last + WINDOW_HALF + 1 - side)

    return int(margin)


def smooth_window(dx: jax.Array, dy: jax.Array) -> jax.Array:
    """Return the window of ``smooth_window`` at offsets from the centre.

    The radius is guarded at zero, where its derivative is set to zero, so
    that the gradient stays finite when a sample lies on the centre.
    """
    squared = dx * dx + dy * dy
    positive = squared > 0.0
    radius = jnp.where(positive, jnp.sqrt(jnp.where(positive, squared, 1.0)), 0.0)
    window = 0.5 * erfc((radius - WINDOW_RADIUS) / (np.sqrt(2.0) * WINDOW_WIDTH))

    return jnp.where(radius < WINDOW_HALF, window, 0.0)


def native_point_samples(
    log_intensity: jax.Array,
    bn: jax.Array,
    re: jax.Array,
    n: jax.Array,
    q: jax.Array,
    cos_theta: jax.Array,
    sin_theta: jax.Array,
    x0: jax.Array,
    y0: jax.Array,
    shape: tuple[int, int],
    origin_y: float,
    origin_x: float,
) -> jax.Array:
    """Return the profile at pixel centres, as ``SersicModel._point_sample``.

    A sample exactly on the centre takes the central intensity through a
    guarded branch, so that the gradient stays finite there.
    """
    rows, columns = shape
    dx = jnp.arange(columns, dtype=jnp.float64) + origin_x - x0
    dy = jnp.arange(rows, dtype=jnp.float64) + origin_y - y0
    x_rotated = (dx * cos_theta)[None, :] + (dy * sin_theta)[:, None]
    y_rotated = ((-dx * sin_theta)[None, :] + (dy * cos_theta)[:, None]) / q
    squared = x_rotated * x_rotated + y_rotated * y_rotated
    positive = squared > 0.0
    radius = jnp.sqrt(jnp.where(positive, squared, 1.0))
    exponent = (radius / re) ** (1.0 / n) * bn

    return jnp.where(
        positive,
        jnp.exp(log_intensity - exponent),
        jnp.exp(log_intensity),
    )


def native_convolution(
    image: jax.Array,
    transform: jax.Array,
    fft_shape: tuple[int, int],
    start: int,
    shape: tuple[int, int],
) -> jax.Array:
    """Return the linear convolution by a padded kernel transform, cropped.

    The operations of ``_PaddedKernelTransform.__call__`` (zero padding to
    ``fft_shape``, real transforms, product with the kernel transform),
    cropped at ``start`` to ``shape``.
    """
    spectrum = jnp.fft.rfft2(image, s=fft_shape) * transform
    full = jnp.fft.irfft2(spectrum, s=fft_shape)

    return full[start:start + shape[0], start:start + shape[1]]


def polyphase_samples(
    fine: jax.Array,
    spectra: jax.Array,
    length: int,
    samples: int,
) -> jax.Array:
    """Return the native samples of a fine box convolved by sub-pixel kernels.

    The operations of ``PolyphaseConvolution.__call__``: the box is split by
    the position of the fine cell within its native pixel, each part
    transformed, multiplied by the transform of its sub-pixel kernel, summed
    and transformed back. Sample ``[i, j]`` lies ``K // 2`` native pixels
    before the first pixel of the box plus ``(i, j)``.
    """
    factor = SUBPIXEL_FACTOR
    box = NATIVE_BOX
    cells = fine.reshape(box, factor, box, factor).transpose(1, 3, 0, 2)
    spectrum = jnp.fft.fft(
        jnp.fft.rfft(cells, n=length, axis=-1),
        n=length,
        axis=-2,
    ).reshape(factor * factor, -1)
    combined = jnp.einsum("ij,ij->j", spectrum, spectra).reshape(
        length,
        length // 2 + 1,
    )

    return jnp.fft.irfft2(combined, s=(length, length))[:samples, :samples]


def make_source_renderer(
    constants: RenderConstants,
    *,
    r_core: int,
    gl_order: int,
    edge_nodes: int,
) -> Callable[..., jax.Array]:
    """Return the function that renders the Sérsic source of one stamp.

    Parameters
    ----------
    constants : RenderConstants
        Constants of the stamp and the PSF.
    r_core, gl_order, edge_nodes : int
        Static settings of the fine cells (:func:`.sersic.fine_box`).

    Returns
    -------
    callable
        ``render(flux, re, n, q, theta, x0, y0)`` returning the source image
        of the stamp, without background. The centre must lie in
        :meth:`RenderConstants.centre_range`; the caller checks it.
    """
    rows, columns = constants.shape
    pad = constants.pad
    margin = constants.margin
    kernel_half = constants.kernel_side // 2
    extended_rows, extended_columns = constants.extended_shape
    padded_shape = (extended_rows + 2 * margin, extended_columns + 2 * margin)
    native_start = (constants.kernel_side - 1) // 2 + pad
    factor = SUBPIXEL_FACTOR
    box = sersic.FINE_BOX
    nodes_np, weights_np = np.polynomial.legendre.leggauss(edge_nodes)
    nodes = jnp.asarray(nodes_np)
    weights = jnp.asarray(weights_np)
    fine_index = jnp.arange(box, dtype=jnp.float64)
    native_box_index = jnp.arange(NATIVE_BOX, dtype=jnp.float64)

    def render(flux, re, n, q, theta, x0, y0):
        bn = sersic.sersic_bn(n)
        cos_theta = jnp.cos(theta)
        sin_theta = jnp.sin(theta)
        row = jnp.floor(y0 + 0.5)
        column = jnp.floor(x0 + 0.5)

        # Native part: samples on the extended domain plus the margin, one
        # minus the window on the native box, the native convolution.
        log_intensity = sersic.log_central_intensity(flux, re, n, q, bn)
        native = native_point_samples(
            log_intensity,
            bn,
            re,
            n,
            q,
            cos_theta,
            sin_theta,
            x0,
            y0,
            padded_shape,
            float(-pad - margin),
            float(-pad - margin),
        )
        top = (row - WINDOW_HALF + pad + margin).astype(jnp.int32)
        left = (column - WINDOW_HALF + pad + margin).astype(jnp.int32)
        native_box = lax.dynamic_slice(native, (top, left), (NATIVE_BOX, NATIVE_BOX))
        box_x = column - WINDOW_HALF + native_box_index
        box_y = row - WINDOW_HALF + native_box_index
        outer_weight = 1.0 - smooth_window(
            box_x[None, :] - x0,
            box_y[:, None] - y0,
        )
        native = lax.dynamic_update_slice(
            native,
            native_box * outer_weight,
            (top, left),
        )
        native = native[margin:margin + extended_rows, margin:margin + extended_columns]
        convolved = native_convolution(
            native,
            constants.native_transform,
            constants.fft_shape,
            native_start,
            (rows, columns),
        )

        # Fine part: the cells of the fine box, the window, the polyphase
        # convolution, the samples placed and cropped.
        re_fine = re * factor
        x0_fine = sersic.fine_coordinate(x0)
        y0_fine = sersic.fine_coordinate(y0)
        first_row = factor * (row - WINDOW_HALF)
        first_column = factor * (column - WINDOW_HALF)
        log_intensity_fine = sersic.log_central_intensity(flux, re_fine, n, q, bn)
        fine = sersic.fine_box(
            flux,
            re_fine,
            n,
            q,
            cos_theta,
            sin_theta,
            bn,
            log_intensity_fine,
            x0_fine,
            y0_fine,
            first_row,
            first_column,
            r_core=r_core,
            gl_order=gl_order,
            nodes=nodes,
            weights=weights,
        )
        window = smooth_window(
            ((fine_index + first_column + 0.5) / factor - 0.5)[None, :] - x0,
            ((fine_index + first_row + 0.5) / factor - 0.5)[:, None] - y0,
        )
        local = polyphase_samples(
            fine * window,
            constants.polyphase_spectra,
            constants.polyphase_length,
            constants.polyphase_samples,
        )
        canvas = jnp.zeros(padded_shape, dtype=jnp.float64)
        canvas = lax.dynamic_update_slice(
            canvas,
            local,
            (
                (row - WINDOW_HALF - kernel_half + pad + margin).astype(jnp.int32),
                (column - WINDOW_HALF - kernel_half + pad + margin).astype(jnp.int32),
            ),
        )
        placed = canvas[
            margin + pad:margin + pad + rows,
            margin + pad:margin + pad + columns,
        ]

        return convolved + placed

    return render
