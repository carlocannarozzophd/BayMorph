"""The sky of the preparation: the estimators of the sky stage, on arrays.

The sky stage measures, on a sky region about the target, the level of the
sky subtracted from the cutout and the scale ``s`` of its noise. This module
holds the estimators it is built on, each on arrays:

- :func:`sky_box`, the square about the target pixel in which the sky region
  is taken, doubled until it holds enough pixels of the region, so that the
  statistics of the sky stay local;
- :func:`preliminary_sky`, a plane and a scale fitted with sigma clipping to
  the raw pixels of the region;
- :func:`negative_outliers`, the pixels below that plane by more than a
  number of its scales (AD-043);
- :func:`positive_spikes`, the single-pixel positive outliers of the region,
  such as cosmic rays or hot pixels: far above the plane, with no
  neighbour that shares their light;
- :func:`sky_scale`, the level, scale and plane of the final region: the
  scale is the truncation-corrected scale about a plane (AD-040, AD-041), the
  level the plane fitted with sigma clipping, read at the target position;
- :func:`light_left`, a lower bound of the light of the galaxy left in the
  sky region, read on the non-increasing fit of the profile of the galaxy.

The sky region is given as a boolean array whose ``True`` marks the pixels of
the region, the reverse of the masks of the package, whose ``True`` marks the
pixels excluded. Every position is in pixels of the array the functions
receive, ``x`` along the columns; the centre of the pixel ``[j, i]`` is
``(i, j)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import maximum_filter

from baymorph.core.background import estimate_background_constant
from baymorph.preparation.detection import fit_sky_plane, plane_image
from baymorph.preparation.profile import (
    MINIMUM_REFERENCE_PIXELS,
    Ellipse,
    Profile,
    reference_sky,
)

SKY_STAGE = "sky"
"""Name of the stage in the product store."""

SKY_VERSION = 1
"""Version of the rules of the stage; raising it changes every identity."""

SKY_BOX_SIDE = 1024
"""Side, in pixels, of the square about the target pixel in which the sky
region is taken, doubled until the square holds enough pixels of the region
(:func:`sky_box`). The statistics of the sky stay local, so that a change of
depth across a large working region, as in a mosaic, does not enter the
scale. A square of 1024 pixels holds about ten times the 100 000 pixels that
the noise region of the cutout stage needs at least, so it is doubled only
when sources or the galaxy cover most of it."""

SPIKE_SIGMA = 5.0
"""Smallest excess above the preliminary plane, in preliminary scales, of a
positive single-pixel outlier (:func:`positive_spikes`): the five scales of
the negative outliers of AD-043. Gaussian noise exceeds it in 2.9e-7 of the
pixels."""

SPIKE_NEIGHBOUR_SHARE = 0.3
"""Largest share of its own excess that the brightest of the eight
neighbours of a positive outlier may exceed the preliminary plane by for the
outlier to count as a single-pixel event (:func:`positive_spikes`). A
circular Gaussian star centred on a pixel, integrated over the pixels, has
its brightest neighbour at 0.59 of its peak for a FWHM of 2.2 pixels
(:data:`SPIKE_MINIMUM_FWHM`), at 0.32 for 1.4 pixels and at 0.28 for 1.3
pixels (computed), so the share leaves stars of a core FWHM of 2.2 pixels or
more alone and flags the cores of sharper stars."""

SPIKE_MINIMUM_FWHM = 2.2
"""Smallest core FWHM, in pixels, for which the rule of the positive outliers
leaves the cores of stars alone: there the brightest neighbour of a star
centred on a pixel is 0.59 of its peak, about twice
:data:`SPIKE_NEIGHBOUR_SHARE`, against 0.28 for a FWHM of 1.3 pixels
(computed), as on native short-wavelength NIRCam or Roman pixels. Below it
the rule flags star cores, which the sky stage records and warns about."""

LIGHT_LEFT_LIMIT = 0.1
"""Light of the galaxy, in sky scales, at which the record of the light left
in the sky region reads the radius of the non-increasing fit of the profile,
and counts the pixels of the region beyond it (:func:`light_left`). It
decides nothing and raises no warning. It is a third of the light at which
the noise region begins by default (0.3 sky scales): galaxy light below it
shifts the level of the sky by less than a tenth of the scale."""


# --- The square of the sky ----------------------------------------------------


@dataclass(frozen=True)
class SkyBox:
    """The square about the target pixel in which the sky region is taken.

    Parameters
    ----------
    slices : tuple of slice
        The rows and the columns of the square, ``(rows, columns)``, cut
        where the square crosses an edge of the array.
    side : int
        The side of the square, in pixels, before any cut.
    pixels : int
        The pixels of the sky region inside the square.
    """

    slices: tuple[slice, slice]
    side: int
    pixels: int

    def as_dict(self) -> dict[str, Any]:
        """Return the square for a record, JSON-serializable.

        The rows and the columns are half-open bounds in pixels of the array.
        """
        rows, columns = self.slices

        return {
            "rows": [int(rows.start), int(rows.stop)],
            "columns": [int(columns.start), int(columns.stop)],
            "side": self.side,
            "pixels": self.pixels,
        }


def sky_box(
    region: NDArray[np.bool_],
    row: int,
    column: int,
    *,
    minimum: int,
    side: int = SKY_BOX_SIDE,
) -> SkyBox:
    """Return the square about the target pixel that holds enough sky.

    The square of ``side`` pixels about the target pixel, whose pixel
    ``side // 2`` along each axis is the target pixel, cut at the edges of
    the array, is doubled in side until it holds at least ``minimum`` pixels
    of the sky region or covers the whole array.

    Parameters
    ----------
    region : ndarray of bool
        The pixels of the sky region, ``True`` = in the region.
    row, column : int
        The target pixel, ``[row, column]`` of the array.
    minimum : int
        The fewest pixels of the region that the square must hold; the stage
        passes the fewest pixels of its noise region.
    side : int, default=SKY_BOX_SIDE
        The side of the first square, in pixels.

    Returns
    -------
    SkyBox
        The square, its side and the pixels of the region it holds.

    Raises
    ------
    TypeError
        If ``region`` is not a boolean array.
    ValueError
        If ``region`` is not two-dimensional, the target pixel lies outside
        the array, ``minimum`` or ``side`` is not a positive integer, or the
        whole array holds fewer than ``minimum`` pixels of the region.
    """
    inside = _region(region)
    height, width = inside.shape

    for name, value, size in (("row", row, height), ("column", column, width)):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or not 0 <= value < size
        ):
            raise ValueError(
                f"The {name} of the target pixel is an integer in [0, {size}); "
                f"got {value!r}."
            )

    for name, value in (("minimum", minimum), ("side", side)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(
                f"The {name} of the square of the sky is a positive integer; got "
                f"{value!r}."
            )

    current = int(side)

    while True:
        half = current // 2
        rows = slice(max(int(row) - half, 0), min(int(row) - half + current, height))
        columns = slice(
            max(int(column) - half, 0), min(int(column) - half + current, width)
        )
        pixels = int(np.count_nonzero(inside[rows, columns]))

        if pixels >= minimum:
            return SkyBox(slices=(rows, columns), side=current, pixels=pixels)

        covers = (rows.start, rows.stop, columns.start, columns.stop) == (
            0,
            height,
            0,
            width,
        )

        if covers:
            raise ValueError(
                f"The sky region holds {pixels} pixels in the whole array, fewer "
                f"than the {int(minimum)} that the sky needs. Open more of the "
                "image about the target, with a larger data.region or "
                "data.region: whole, or use an image that extends further from "
                "the galaxy."
            )

        current *= 2


# --- The preliminary sky and its outliers -------------------------------------


def preliminary_sky(
    image: ArrayLike, region: NDArray[np.bool_]
) -> tuple[tuple[float, float, float], float]:
    """Fit the preliminary plane and scale of the sky region.

    The plane is fitted with sigma clipping to the raw pixels of the region
    by :func:`baymorph.preparation.detection.fit_sky_plane`, which the
    detection uses on the smoothed image. Its scale is the standard
    deviation of the kept residuals, without a correction for the clipping:
    for Gaussian noise it lies about 1.5 % below the scale of the noise, the
    fixed point of a clipping repeated at three scales (computed).

    Parameters
    ----------
    image : array-like
        The two-dimensional image.
    region : ndarray of bool
        The pixels of the sky region, ``True`` = in the region; they must be
        finite.

    Returns
    -------
    plane : tuple of float
        ``(level, gradient_x, gradient_y)``, with the level at the centre of
        the array, ``((nx - 1) / 2, (ny - 1) / 2)``, and the gradients per
        pixel.
    scale : float
        The clipped scale about the plane, or 0.0 when it lies within the
        rounding of the fit: the region then holds no noise, and the stage
        stops.

    Raises
    ------
    TypeError
        If ``region`` is not a boolean array.
    ValueError
        If the image is not two-dimensional, the region does not have its
        shape, a pixel of the region is not finite, or the region holds fewer
        than three pixels.
    """
    data, inside = _image_and_region(image, region)

    return fit_sky_plane(data, ~inside)


def negative_outliers(
    image: ArrayLike,
    plane: Sequence[float],
    scale: float,
    *,
    threshold_sigma: float,
) -> NDArray[np.bool_]:
    """Return the pixels below the sky plane by more than a number of scales.

    The rule of AD-043, measured against a plane, so that a tilted sky does
    not make one side of the image an outlier: a pixel is a negative outlier
    when it lies below the plane by more than ``threshold_sigma`` times
    ``scale``. It is applied to every pixel of the array given; a pixel that
    is not finite is never an outlier, since it holds no data.

    Parameters
    ----------
    image : array-like
        The two-dimensional image.
    plane : sequence of float
        ``(level, gradient_x, gradient_y)`` about the centre of the array, as
        :func:`preliminary_sky` returns it.
    scale : float
        The scale of the sky, positive.
    threshold_sigma : float
        The depth below the plane, in scales, beyond which a pixel is an
        outlier; the stage passes
        ``preparation.masking.negative_threshold_sigma``.

    Returns
    -------
    ndarray of bool
        The negative outliers, ``True`` = excluded.

    Raises
    ------
    ValueError
        If the image is not two-dimensional, the plane is not three finite
        numbers, or ``scale`` or ``threshold_sigma`` is not a positive finite
        number.
    """
    data = _image(image)
    level = _plane(plane)
    spread = _positive("scale", scale)
    depth = _positive("threshold_sigma", threshold_sigma)
    residual = data - plane_image(level, data.shape)
    finite = np.isfinite(residual)

    return finite & (np.where(finite, residual, 0.0) < -depth * spread)


def positive_spikes(
    image: ArrayLike,
    plane: Sequence[float],
    scale: float,
    region: NDArray[np.bool_],
    *,
    sigma: float = SPIKE_SIGMA,
    share: float = SPIKE_NEIGHBOUR_SHARE,
) -> NDArray[np.bool_]:
    """Return the single-pixel positive outliers of the sky region.

    A pixel of the region is a positive single-pixel outlier when it lies
    above the plane by more than ``sigma`` times ``scale``, and the brightest
    of its eight neighbours exceeds the plane by less than ``share`` of the
    pixel's own excess: a cosmic ray or a hot pixel, whose light no
    neighbour shares, while every pixel of a star of a core FWHM of at least
    :data:`SPIKE_MINIMUM_FWHM` has a neighbour above that share. Every finite
    neighbour inside the array is compared, in the region or not. A spike
    spread over several pixels, as resampling spreads it, is not found.

    Parameters
    ----------
    image : array-like
        The two-dimensional image.
    plane : sequence of float
        ``(level, gradient_x, gradient_y)`` about the centre of the array, as
        :func:`preliminary_sky` returns it.
    scale : float
        The scale of the sky, positive.
    region : ndarray of bool
        The pixels of the sky region, ``True`` = in the region; they must be
        finite.
    sigma : float, default=SPIKE_SIGMA
        The smallest excess of an outlier, in scales.
    share : float, default=SPIKE_NEIGHBOUR_SHARE
        The largest share of its excess that its brightest neighbour may
        exceed the plane by, in (0, 1].

    Returns
    -------
    ndarray of bool
        The positive single-pixel outliers, all inside the region.

    Raises
    ------
    TypeError
        If ``region`` is not a boolean array.
    ValueError
        If the image is not two-dimensional, the region does not have its
        shape or holds a pixel that is not finite, the plane is not three
        finite numbers, ``scale`` or ``sigma`` is not a positive finite
        number, or ``share`` does not lie in (0, 1].
    """
    data, inside = _image_and_region(image, region)
    level = _plane(plane)
    spread = _positive("scale", scale)
    height = _positive("sigma", sigma)
    fraction = _positive("share", share)

    if fraction > 1.0:
        raise ValueError(
            f"The share of the brightest neighbour lies in (0, 1]; got {share!r}."
        )

    excess = data - plane_image(level, data.shape)
    excess = np.where(np.isfinite(excess), excess, -np.inf)
    neighbours = np.ones((3, 3), dtype=bool)
    neighbours[1, 1] = False
    brightest = maximum_filter(
        excess, footprint=neighbours, mode="constant", cval=-np.inf
    )

    return inside & (excess > height * spread) & (brightest < fraction * excess)


# --- The final sky -------------------------------------------------------------


def sky_scale(
    image: ArrayLike,
    region: NDArray[np.bool_],
    *,
    x0: float | None = None,
    y0: float | None = None,
) -> tuple[float, float, tuple[float, float], tuple[float, float, float]]:
    """Measure the level, the scale and the plane of the sky region.

    - The scale ``s`` is the truncation-corrected scale about a plane of
      :func:`baymorph.core.background.estimate_background_constant` with
      ``noise_method="corrected_std"`` and ``detrend=True`` (AD-040,
      AD-041): the standard deviation of the residuals about a plane fitted
      with sigma clipping, corrected for the truncation of the clipping.
    - The plane is fitted with sigma clipping to the pixels of the region by
      :func:`baymorph.preparation.profile.reference_sky`, the estimator of
      the far sky of the cutout stage, about the target position; the level
      is that plane at the target position. The median of the pixels is not
      a level of the sky: it ignores the gradient across the region.

    Parameters
    ----------
    image : array-like
        The two-dimensional image.
    region : ndarray of bool
        The pixels of the sky region, ``True`` = in the region; they must be
        finite, and at least
        :data:`~baymorph.preparation.profile.MINIMUM_REFERENCE_PIXELS`.
    x0, y0 : float, optional
        The target position, at which the level is read and about which the
        plane is given; by default the centre of the array.

    Returns
    -------
    level : float
        The plane at ``(x0, y0)``, in the units of the image.
    scale : float
        The scale ``s``, in the units of the image.
    gradient : tuple of float
        ``(gradient_x, gradient_y)`` of the plane, per pixel: a diagnostic.
    plane : tuple of float
        ``(level, gradient_x, gradient_y)`` about ``(x0, y0)``.

    Raises
    ------
    TypeError
        If ``region`` is not a boolean array.
    ValueError
        If the image is not two-dimensional, the region does not have its
        shape, holds a pixel that is not finite or too few pixels, the target
        position is not finite, or the scale lies within the rounding of the
        fit, as for an image without noise.
    """
    data, inside = _image_and_region(image, region)
    height, width = data.shape
    centre_x = (width - 1) / 2.0 if x0 is None else _finite("x0", x0)
    centre_y = (height - 1) / 2.0 if y0 is None else _finite("y0", y0)
    pixels = int(np.count_nonzero(inside))

    if pixels < MINIMUM_REFERENCE_PIXELS:
        raise ValueError(
            f"The sky region holds {pixels} pixels, fewer than the "
            f"{MINIMUM_REFERENCE_PIXELS} that its plane needs."
        )

    scale = float(
        estimate_background_constant(
            data, mask=~inside, noise_method="corrected_std", detrend=True
        ).sigma
    )
    rounding = np.finfo(float).eps * pixels * float(np.max(np.abs(data[inside])))

    if not scale > rounding:
        raise ValueError(
            f"The sky region holds no noise: its scale about the plane, {scale:.3g}, "
            "lies within the rounding of the fit, which a sky with noise never "
            "does. Add noise to a mock image."
        )

    reference = reference_sky(
        data, ~inside, Ellipse(x0=centre_x, y0=centre_y, q=1.0, theta=0.0), radius=0.0
    )
    plane = reference.plane

    return plane[0], scale, (plane[1], plane[2]), plane


# --- The light of the galaxy left in the sky region ---------------------------


def light_left(
    profile: Profile,
    fitted: ArrayLike,
    ellipse: Ellipse,
    region: NDArray[np.bool_],
    *,
    limit: float = LIGHT_LEFT_LIMIT,
) -> dict[str, Any]:
    """Return a lower bound of the light of the galaxy left in the sky region.

    Every pixel of the region is read on the non-increasing fit of the
    profile of the galaxy at its annulus, and the lower bound is the mean of
    these readings over the pixels of the region: the fit read on the annuli
    of the region, weighted by their pixel counts. A pixel beyond the last
    complete annulus is read at the fitted value of that annulus; a pixel of
    a complete annulus without a fitted value takes that of the nearest
    annulus outward with one, which the fit, non-increasing, never exceeds
    there. The profile is measured against the far sky of the cutout stage,
    which may itself hold galaxy light, so the reading is a lower bound. It
    is recorded, never subtracted, and the region is not moved.

    Parameters
    ----------
    profile : Profile
        The profile of the galaxy, whose annuli the pixels are read on.
    fitted : array-like
        The non-increasing fit of the profile in sky scales, one value per
        annulus, NaN on the annuli that do not count, as
        :func:`~baymorph.preparation.profile.monotone_fit` returns it.
    ellipse : Ellipse
        The ellipse of the annuli of the profile.
    region : ndarray of bool
        The pixels of the sky region, ``True`` = in the region, on the array
        whose pixels the ellipse measures.
    limit : float, default=LIGHT_LEFT_LIMIT
        The light, in sky scales, at which the radius of the fit is read.

    Returns
    -------
    dict
        JSON-serializable: ``lower_bound``, the lower bound in sky scales;
        ``limit``; ``radius``, the inner edge of the first annulus whose
        fitted value lies below ``limit``, as
        :func:`~baymorph.preparation.profile.monotone_radius` reads it, or
        None when no fitted value does; ``pixels_beyond_radius``, the pixels
        of the region at that radius or beyond (0 without a radius);
        ``region_pixels``; ``complete_radius``, the outer edge of the last
        complete annulus; ``pixels_beyond_complete_radius``, the pixels of
        the region read at ``last_fitted``, the fitted value of the last
        complete annulus that has one; and ``unit``.

    Raises
    ------
    TypeError
        If ``profile`` is not a Profile, ``ellipse`` is not an Ellipse, or
        ``region`` is not a boolean array.
    ValueError
        If ``fitted`` does not hold one value per annulus, no complete
        annulus has a fitted value, ``region`` is not two-dimensional or holds
        no pixel, or ``limit`` is not a positive finite number.
    """
    if not isinstance(profile, Profile):
        raise TypeError(f"light_left reads a Profile, not {type(profile).__name__}.")

    if not isinstance(ellipse, Ellipse):
        raise TypeError(
            f"light_left reads the annuli of an Ellipse, not {type(ellipse).__name__}."
        )

    values = np.asarray(fitted, dtype=float)

    if values.shape != profile.value.shape:
        raise ValueError(
            f"The fit holds {values.size} values for {profile.value.size} annuli."
        )

    inside = _region(region)
    level = _positive("limit", limit)
    held = np.asarray(profile.complete, dtype=bool) & np.isfinite(values)

    if not np.any(held):
        raise ValueError(
            "No complete annulus of the profile has a fitted value, so the light "
            "left in the sky region cannot be read."
        )

    count = values.size
    last_fitted = float(values[np.flatnonzero(held)[-1]])
    # The reading of each annulus, and in the last place that of the pixels
    # beyond the last complete annulus: its own fitted value, or that of the
    # nearest annulus outward that has one.
    reading = np.empty(count + 1)
    reading[count] = last_fitted

    for number in range(count - 1, -1, -1):
        reading[number] = values[number] if held[number] else reading[number + 1]

    rows, columns = np.nonzero(inside)

    if rows.size == 0:
        raise ValueError("The sky region holds no pixel.")

    radius, _ = ellipse.coordinates(inside.shape)
    radii = radius[rows, columns]
    edges = np.append(profile.inner, profile.outer[-1])
    index = np.minimum(np.searchsorted(edges, radii, side="right") - 1, count)
    last_complete = int(np.flatnonzero(profile.complete)[-1])
    beyond = index > last_complete
    index[beyond] = count
    below = np.flatnonzero(held & (values < level))
    crossing = None if below.size == 0 else float(profile.inner[below[0]])

    return {
        "lower_bound": float(np.mean(reading[index])),
        "unit": "sky scales",
        "limit": level,
        "radius": crossing,
        "pixels_beyond_radius": (
            0 if crossing is None else int(np.count_nonzero(radii >= crossing))
        ),
        "region_pixels": int(rows.size),
        "complete_radius": profile.complete_radius,
        "pixels_beyond_complete_radius": int(np.count_nonzero(beyond)),
        "last_fitted": last_fitted,
    }


# --- Validation ----------------------------------------------------------------


def _image(image: ArrayLike) -> NDArray[np.float64]:
    """Return the validated two-dimensional image in float64."""
    data = np.asarray(image, dtype=float)

    if data.ndim != 2 or data.size == 0:
        raise ValueError("The image of the sky must be two-dimensional.")

    return data


def _region(region: Any, shape: tuple[int, ...] | None = None) -> NDArray[np.bool_]:
    """Return the validated sky region.

    Only a boolean array is accepted: a region of integers would read 0 and 1
    as pixels without saying so.
    """
    inside = np.asarray(region)

    if inside.dtype != bool:
        raise TypeError(
            "The sky region must be a boolean array, True for its pixels; got "
            f"dtype {inside.dtype}. Convert it explicitly, for example with "
            "region != 0."
        )

    if inside.ndim != 2:
        raise ValueError("The sky region must be two-dimensional.")

    if shape is not None and inside.shape != tuple(shape):
        raise ValueError(
            f"The sky region has the shape {inside.shape}, the image {tuple(shape)}."
        )

    return inside


def _image_and_region(
    image: ArrayLike, region: Any
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return the validated image and sky region, finite on the region."""
    data = _image(image)
    inside = _region(region, data.shape)
    bad = int(np.count_nonzero(inside & ~np.isfinite(data)))

    if bad:
        raise ValueError(
            f"The sky region holds {bad} pixels that are not finite: pixels "
            "without data never belong to it."
        )

    return data, inside


def _plane(plane: Any) -> tuple[float, float, float]:
    """Return a validated plane ``(level, gradient_x, gradient_y)``."""
    values = tuple(plane)

    if len(values) != 3 or not all(
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
        for value in values
    ):
        raise ValueError(
            "A sky plane is three finite numbers (level, gradient_x, gradient_y); "
            f"got {plane!r}."
        )

    return (float(values[0]), float(values[1]), float(values[2]))


def _positive(name: str, value: Any) -> float:
    """Return a validated positive finite number."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be a positive finite number; got {value!r}.")

    return float(value)


def _finite(name: str, value: Any) -> float:
    """Return a validated finite number."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")

    return float(value)


__all__ = [
    "LIGHT_LEFT_LIMIT",
    "SKY_BOX_SIDE",
    "SKY_STAGE",
    "SKY_VERSION",
    "SPIKE_MINIMUM_FWHM",
    "SPIKE_NEIGHBOUR_SHARE",
    "SPIKE_SIGMA",
    "SkyBox",
    "light_left",
    "negative_outliers",
    "positive_spikes",
    "preliminary_sky",
    "sky_box",
    "sky_scale",
]
