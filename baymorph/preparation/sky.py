"""The sky of the preparation: the sky stage and its estimators on arrays.

The sky stage measures, on a sky region about the target, the level of the
sky subtracted from the cutout and the scale ``s`` of its noise. This module
holds the stage and the estimators it is built on, each on arrays:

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

:func:`measure_sky` is the stage. Its sky region is the noise region of the
cutout stage, beyond the radius where the galaxy falls below
``preparation.noise.light_threshold`` sky scales and outside every source
grown by :data:`~baymorph.preparation.cutout.MASK_GROWTH_PIXELS` pixels, the
pixels without data, the zeros and the curated mask,
less the excluded pixels of the masks stage, within the square of the sky
about the target pixel. On it the stage makes one pass: a preliminary plane
and scale; the negative outliers, taken out of the region and marked on the
cutout for the fitting mask (AD-043); the positive single-pixel outliers,
taken out of the region only; then the final level, scale and gradient. The
record compares the level with the mean of the region and with the far sky of
the cutout stage, and holds the light of the galaxy left in the region, which
is never subtracted.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import maximum_filter

from baymorph.core.background import estimate_background_constant
from baymorph.preparation.cutout import (
    MINIMUM_NOISE_PIXELS,
    Cutout,
    noise_region,
    source_mask,
)
from baymorph.preparation.detection import fit_sky_plane, plane_image
from baymorph.preparation.identity import stage_identity
from baymorph.preparation.masks import ExcludedPixels
from baymorph.preparation.opening import OpenedObservation
from baymorph.preparation.profile import (
    MINIMUM_REFERENCE_PIXELS,
    Ellipse,
    Profile,
    reference_sky,
)
from baymorph.preparation.store import StageProduct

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


# --- The stage -------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Sky:
    """The product of the sky stage.

    Parameters
    ----------
    level : float
        The plane of the sky at the target position, in the units of the
        image: the level that a script subtracts from the pixels of the
        cutout.
    scale : float
        The scale ``s`` of the noise of the sky, in the units of the image.
    gradient : tuple of float
        ``(gradient_x, gradient_y)`` of the plane, per pixel: a diagnostic,
        never subtracted.
    plane : tuple of float
        ``(level, gradient_x, gradient_y)`` about the target position.
    box : SkyBox
        The square of the sky, in pixels of the working region.
    region : ndarray of bool
        The final sky region on the square, ``True`` = in the region;
        read-only.
    region_negative_outliers : ndarray of bool
        The negative outliers taken out of the region, on the square;
        read-only.
    spikes : ndarray of bool
        The positive single-pixel outliers taken out of the region, on the
        square; read-only.
    negative_outliers : ndarray of bool
        The negative outliers of the cutout, ``True`` = excluded, which the
        fitting mask excludes; read-only.
    negative_threshold_sigma : float or None
        ``preparation.masking.negative_threshold_sigma``; None when the
        negative outliers are not sought.
    cutout_identity : str
        Identity of the cutout whose noise region was read.
    excluded_identity : str
        Identity of the excluded pixels taken out of the region.
    identity : str
        Identity of the product.
    warnings : tuple of str
        What the stage records and shows.
    record : Mapping
        What the stage measured, JSON-serializable.
    """

    level: float
    scale: float
    gradient: tuple[float, float]
    plane: tuple[float, float, float]
    box: SkyBox
    region: NDArray[np.bool_] = field(repr=False)
    region_negative_outliers: NDArray[np.bool_] = field(repr=False)
    spikes: NDArray[np.bool_] = field(repr=False)
    negative_outliers: NDArray[np.bool_] = field(repr=False)
    negative_threshold_sigma: float | None
    cutout_identity: str
    excluded_identity: str
    identity: str
    warnings: tuple[str, ...]
    record: Mapping[str, Any] = field(repr=False)

    def product(self) -> StageProduct:
        """Return the product of the stage, for the product store.

        The arrays are the final sky region, the negative outliers and the
        spikes taken out of it, on the square of the sky, whose bounds the
        record gives, and the negative outliers of the cutout. The region
        before the outliers is their union.
        """
        return StageProduct(
            stage=SKY_STAGE,
            version=SKY_VERSION,
            identity=self.identity,
            record=dict(self.record),
            arrays={
                "sky_region": self.region,
                "region_negative_outliers": self.region_negative_outliers,
                "spikes": self.spikes,
                "cutout_negative_outliers": self.negative_outliers,
            },
        )


def rule() -> dict[str, Any]:
    """Return the rules of the sky stage, as its identity and record hold them."""
    return {
        "sky_box_side": SKY_BOX_SIDE,
        "minimum_pixels": MINIMUM_NOISE_PIXELS,
        "spike_sigma": SPIKE_SIGMA,
        "spike_neighbour_share": SPIKE_NEIGHBOUR_SHARE,
        "spike_minimum_fwhm": SPIKE_MINIMUM_FWHM,
        "light_left_limit": LIGHT_LEFT_LIMIT,
        "region": (
            "the noise region of the cutout stage less the excluded pixels, within "
            "the square of the sky about the target pixel"
        ),
        "preliminary": (
            "the plane fitted with sigma clipping to the raw pixels of the region, "
            "and the standard deviation of its kept residuals"
        ),
        "scale": (
            "the truncation-corrected scale about a plane, corrected_std with "
            "detrend (AD-040, AD-041)"
        ),
        "level": "the plane fitted with sigma clipping, read at the target position",
    }


def measure_sky(
    opened: OpenedObservation,
    cutout: Cutout,
    excluded: ExcludedPixels,
    *,
    negative_threshold_sigma: float | None = 5.0,
) -> Sky:
    """Measure the level and the scale of the sky about the target, as the sky
    stage.

    1. The sky region is the noise region of the cutout stage, rebuilt from
       its product: the pixels of the working region at its noise radius and
       beyond, outside every segment grown by
       :data:`~baymorph.preparation.cutout.MASK_GROWTH_PIXELS` pixels, the
       pixels without data, the zeros and the curated mask; less the
       excluded pixels; within the square of :func:`sky_box` about the target
       pixel, doubled until it holds
       :data:`~baymorph.preparation.cutout.MINIMUM_NOISE_PIXELS` pixels of
       the region. The statistics of the sky thus stay local.
    2. A preliminary plane and scale are fitted to the region
       (:func:`preliminary_sky`).
    3. The negative outliers, below that plane by more than
       ``negative_threshold_sigma`` preliminary scales (AD-043), are taken
       out of the region and marked on the cutout, where the fitting mask
       excludes them.
    4. The positive single-pixel outliers (:func:`positive_spikes`) are taken
       out of the region only: they are counted there and in the target
       support, the target segment inside the cutout less the excluded
       pixels, and the fitting mask does not change. The rule assumes a core
       FWHM of at least :data:`SPIKE_MINIMUM_FWHM` pixels; a usable PSF FWHM
       of the header below it is warned about.
    5. The level, the scale ``s`` and the gradient come from the final region
       (:func:`sky_scale`); the level is the plane at the target position.

    The record holds the square, the pixels at each step, the preliminary and
    final planes, the level against the mean of the region and against the
    far sky of the cutout stage at the target position, the gradient and the
    tilt of the far sky across the cutout in sky scales, and the light of the
    galaxy left in the region: the lower bound of :func:`light_left` and the
    level less the far sky in sky scales, with the error of the far sky. The
    light left is recorded, never subtracted.

    Parameters
    ----------
    opened : OpenedObservation
        The product of the opening.
    cutout : Cutout
        The product of the cutout stage on the same pixels.
    excluded : ExcludedPixels
        The excluded pixels of the same opening and cutout
        (:func:`baymorph.preparation.masks.excluded_pixels`).
    negative_threshold_sigma : float or None, default=5.0
        ``preparation.masking.negative_threshold_sigma``, positive; None does
        not seek the negative outliers.

    Returns
    -------
    Sky
        The level, the scale, the gradient, the regions and the outlier maps,
        with the identity and the record.

    Raises
    ------
    TypeError
        If an input is not the product of its stage.
    ValueError
        If the products were made on different pixels or cutouts, the
        threshold is not valid, the noise region of the cutout cannot be
        rebuilt, the sky region holds too few pixels, or it holds no noise.
    """
    if not isinstance(opened, OpenedObservation):
        raise TypeError(
            "measure_sky takes the OpenedObservation of the opening stage, not "
            f"{type(opened).__name__}."
        )

    if not isinstance(cutout, Cutout):
        raise TypeError(
            f"measure_sky takes the Cutout of the cutout stage, not "
            f"{type(cutout).__name__}."
        )

    if not isinstance(excluded, ExcludedPixels):
        raise TypeError(
            "measure_sky takes the ExcludedPixels of excluded_pixels, not "
            f"{type(excluded).__name__}."
        )

    if cutout.record.get("image_identity") != opened.image_identity:
        raise ValueError(
            "The cutout was measured on other pixels than those of this opening: "
            "run the cutout stage on this opening."
        )

    if (
        excluded.opening_identity != opened.identity
        or excluded.cutout_identity != cutout.identity
    ):
        raise ValueError(
            "The excluded pixels were found on another opening or cutout: run "
            "excluded_pixels on this opening and this cutout."
        )

    threshold = (
        None
        if negative_threshold_sigma is None
        else _positive(
            "preparation.masking.negative_threshold_sigma", negative_threshold_sigma
        )
    )
    image = np.asarray(opened.pixels, dtype=float)
    no_data = np.asarray(opened.no_data, dtype=bool)
    curated = cutout.curated
    left_out = excluded.zeros if curated is None else curated.pixels | excluded.zeros
    noise = noise_region(
        source_mask(cutout.detection.labels, no_data, left_out),
        cutout.ellipse,
        cutout.noise_radius,
    )
    noise_pixels = int(np.count_nonzero(noise))

    if noise_pixels != cutout.noise_pixels:
        raise ValueError(
            f"The noise region rebuilt from the cutout holds {noise_pixels} pixels, "
            f"and the cutout stage counted {cutout.noise_pixels}: the cutout was "
            "made under other rules than those of this stage, such as a version "
            "that left the zeros in its noise region. Run the cutout stage again."
        )

    region = noise & ~excluded.pixels
    region_pixels = int(np.count_nonzero(region))

    if region_pixels < MINIMUM_NOISE_PIXELS:
        raise ValueError(
            f"The sky region, the noise region of the cutout stage less the "
            f"excluded pixels, holds {region_pixels} pixels, fewer than the "
            f"{MINIMUM_NOISE_PIXELS} that the sky needs: the excluded pixels take "
            f"{noise_pixels - region_pixels} of its {noise_pixels}. "
            + _more_image(opened)
        )

    left, bottom = cutout.origin
    # The cutout holds side // 2 pixels before the target pixel on each axis.
    column = cutout.xmin + (cutout.xmax - cutout.xmin) // 2 - left
    row = cutout.ymin + (cutout.ymax - cutout.ymin) // 2 - bottom
    box = sky_box(region, row, column, minimum=MINIMUM_NOISE_PIXELS, side=SKY_BOX_SIDE)
    box_rows, box_columns = box.slices
    on_box = np.asarray(image[box.slices])
    in_box = region[box.slices]
    preliminary, first_scale = preliminary_sky(on_box, in_box)

    if not first_scale > 0.0:
        raise ValueError(
            "The sky region holds no noise: its preliminary scale about the plane "
            "lies within the rounding of the fit, which a sky with noise never "
            "does. Add noise to a mock image."
        )

    rows = slice(cutout.ymin - bottom, cutout.ymax - bottom)
    columns = slice(cutout.xmin - left, cutout.xmax - left)
    on_cutout = np.asarray(image[rows, columns])
    box_centre = (
        box_columns.start + (on_box.shape[1] - 1) / 2.0,
        box_rows.start + (on_box.shape[0] - 1) / 2.0,
    )
    cutout_centre = (
        columns.start + (on_cutout.shape[1] - 1) / 2.0,
        rows.start + (on_cutout.shape[0] - 1) / 2.0,
    )
    for_cutout = _moved(preliminary, box_centre, cutout_centre)

    if threshold is None:
        region_negatives = np.zeros(in_box.shape, dtype=bool)
        cutout_negatives = np.zeros(on_cutout.shape, dtype=bool)
    else:
        region_negatives = in_box & negative_outliers(
            on_box, preliminary, first_scale, threshold_sigma=threshold
        )
        cutout_negatives = ~no_data[rows, columns] & negative_outliers(
            on_cutout, for_cutout, first_scale, threshold_sigma=threshold
        )

    spikes = positive_spikes(
        on_box, preliminary, first_scale, in_box & ~region_negatives
    )
    final = in_box & ~region_negatives & ~spikes
    target_x = cutout.ellipse.x0 - box_columns.start
    target_y = cutout.ellipse.y0 - box_rows.start
    level, scale, gradient, plane = sky_scale(on_box, final, x0=target_x, y0=target_y)
    support = (cutout.detection.labels[rows, columns] == cutout.selection.label) & (
        ~excluded.pixels[rows, columns]
    )
    support_spikes = int(
        np.count_nonzero(positive_spikes(on_cutout, for_cutout, first_scale, support))
    )
    fwhm, fwhm_record = _psf_fwhm_in_pixels(opened)
    warnings = []

    if fwhm is not None and fwhm < SPIKE_MINIMUM_FWHM:
        warnings.append(
            f"The PSF FWHM of the header, {fwhm:.2f} pixels, lies below the "
            f"{SPIKE_MINIMUM_FWHM:g} pixels for which the rule of the positive "
            "single-pixel outliers leaves the cores of stars alone: cores of stars "
            f"may be among the {int(np.count_nonzero(spikes))} pixels taken out of "
            f"the sky region and the {support_spikes} counted in the target support."
        )

    reference = cutout.reference
    far_level = float(reference.plane[0])
    side_x = cutout.xmax - cutout.xmin
    side_y = cutout.ymax - cutout.ymin
    shifted = replace(cutout.ellipse, x0=target_x, y0=target_y)
    lower_bound = light_left(cutout.profile, cutout.fitted, shifted, final)
    region_mean = float(np.mean(on_box[final]))
    settings = {"negative_threshold_sigma": threshold, "rule": rule()}
    identity = stage_identity(
        stage=SKY_STAGE,
        version=SKY_VERSION,
        settings=settings,
        upstream={"cutout": cutout.identity, "excluded_pixels": excluded.identity},
    )

    def across(gradient_x: float, gradient_y: float) -> dict[str, Any]:
        """Return a gradient across the cutout, in sky scales."""
        return {
            "per_pixel": [gradient_x, gradient_y],
            "across_cutout": [gradient_x * side_x / scale, gradient_y * side_y / scale],
            "magnitude_across_cutout": math.hypot(
                gradient_x * side_x, gradient_y * side_y
            )
            / scale,
        }

    record = {
        "stage": SKY_STAGE,
        "version": SKY_VERSION,
        "settings": settings,
        "box": {
            **box.as_dict(),
            "frame": "pixels of the working region",
            "origin": {"x": left, "y": bottom},
            "target_pixel": {"x": column + left, "y": row + bottom},
        },
        "pixels": {
            "noise_region": noise_pixels,
            "excluded_in_noise_region": noise_pixels - region_pixels,
            "region": region_pixels,
            "box": box.pixels,
            "negative_outliers": int(np.count_nonzero(region_negatives)),
            "spikes": int(np.count_nonzero(spikes)),
            "final": int(np.count_nonzero(final)),
            "minimum": MINIMUM_NOISE_PIXELS,
            "rule": (
                "the region of the box less the negative outliers and the spikes "
                "gives the final region; the arrays of the product hold all three"
            ),
        },
        "preliminary": {
            "plane": list(preliminary),
            "about": {
                "x": box_centre[0] + left,
                "y": box_centre[1] + bottom,
                "centre": "the centre of the box, in pixels of the whole image",
            },
            "scale": first_scale,
            "scale_rule": (
                "the standard deviation of the kept residuals, about 1.5 % below "
                "the scale of Gaussian noise"
            ),
        },
        "negative_outliers": {
            "threshold_sigma": threshold,
            "sought": threshold is not None,
            "region": int(np.count_nonzero(region_negatives)),
            "cutout": int(np.count_nonzero(cutout_negatives)),
            "rule": (
                "pixels with data below the preliminary plane by more than "
                "threshold_sigma preliminary scales (AD-043)"
            ),
        },
        "spikes": {
            "sigma": SPIKE_SIGMA,
            "neighbour_share": SPIKE_NEIGHBOUR_SHARE,
            "region": int(np.count_nonzero(spikes)),
            "target_support": support_spikes,
            "target_support_pixels": int(np.count_nonzero(support)),
            "fitting_mask": "unchanged: the spikes of the target support are counted",
            "minimum_fwhm": SPIKE_MINIMUM_FWHM,
            "psf_fwhm": fwhm_record,
            "fwhm_note": _fwhm_note(fwhm),
        },
        "final": {
            "plane": list(plane),
            "about": "the target position",
            "level": level,
            "scale": scale,
            "gradient": list(gradient),
        },
        "level": {
            "value": level,
            "at": {
                "x": cutout.ellipse.x0 + left,
                "y": cutout.ellipse.y0 + bottom,
                "position": "the target position, in pixels of the whole image",
            },
            "subtracted": "from the pixels of the cutout, by the caller",
            "region_mean": region_mean,
            "minus_region_mean": (level - region_mean) / scale,
            "far_sky": far_level,
            "far_sky_error": _finite_or_none(reference.error),
            "minus_far_sky": (level - far_level) / scale,
            "far_sky_error_in_sky_scales": _finite_or_none(reference.error / scale),
            "unit": "sky scales, s, for the differences",
        },
        "gradient": {
            "sky": across(float(gradient[0]), float(gradient[1])),
            "far_sky": across(float(reference.plane[1]), float(reference.plane[2])),
            "unit": "sky scales across the side of the cutout",
            "note": "a diagnostic: the gradient is not subtracted",
        },
        "light_left": {
            "lower_bound": lower_bound,
            "model_free": {
                "value": (level - far_level) / scale,
                "error": _finite_or_none(reference.error / scale),
                "unit": "sky scales",
                "rule": (
                    "the level of the sky region less the far sky of the cutout "
                    "stage at the target position, with the error of the far sky"
                ),
            },
            "subtracted": False,
        },
        "cutout_identity": cutout.identity,
        "excluded_identity": excluded.identity,
        "warnings": list(warnings),
        "identity": identity,
    }

    for array in (final, region_negatives, spikes, cutout_negatives):
        array.flags.writeable = False

    return Sky(
        level=level,
        scale=scale,
        gradient=(float(gradient[0]), float(gradient[1])),
        plane=(float(plane[0]), float(plane[1]), float(plane[2])),
        box=box,
        region=final,
        region_negative_outliers=region_negatives,
        spikes=spikes,
        negative_outliers=cutout_negatives,
        negative_threshold_sigma=threshold,
        cutout_identity=cutout.identity,
        excluded_identity=excluded.identity,
        identity=identity,
        warnings=tuple(warnings),
        record=MappingProxyType(record),
    )


def _moved(
    plane: Sequence[float], centre: tuple[float, float], to: tuple[float, float]
) -> tuple[float, float, float]:
    """Return a plane about ``centre`` as a plane about ``to``."""
    level, gradient_x, gradient_y = plane

    return (
        level + gradient_x * (to[0] - centre[0]) + gradient_y * (to[1] - centre[1]),
        gradient_x,
        gradient_y,
    )


def _psf_fwhm_in_pixels(
    opened: OpenedObservation,
) -> tuple[float | None, dict[str, Any]]:
    """Return the usable PSF FWHM of the header in pixels, and its record.

    The FWHM counts when its status is usable; a value in arcseconds is
    divided by the pixel scale of the opening, when it has one; a value in
    pixels is taken as it is. Any other case gives None, and the record says
    why.
    """
    quantity = opened.reading.quantities.get("psf_fwhm")
    record: dict[str, Any] = {
        "status": None if quantity is None else quantity.status,
        "value": None if quantity is None else quantity.value,
        "unit": None if quantity is None else quantity.unit,
        "pixel_scale": opened.pixel_scale.value,
        "pixels": None,
    }

    if quantity is None or not quantity.usable:
        record["why"] = "the header gives no usable PSF FWHM"

        return None, record

    value = quantity.value

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            f"The PSF FWHM read as usable is {value!r}, not a positive finite number."
        )

    if quantity.unit == "pixels":
        pixels = float(value)
    elif quantity.unit == "arcsec" and opened.pixel_scale.value is not None:
        pixels = float(value) / float(opened.pixel_scale.value)
    elif quantity.unit == "arcsec":
        record["why"] = "the FWHM is in arcseconds and the opening has no pixel scale"

        return None, record
    else:
        record["why"] = f"the unit of the FWHM, {quantity.unit!r}, is not known"

        return None, record

    record.update(pixels=pixels, why="usable")

    return pixels, record


def _fwhm_note(fwhm: float | None) -> str:
    """Return what the record says of the FWHM that the spike rule assumes."""
    assumption = (
        f"The rule of the positive single-pixel outliers assumes a core FWHM of at "
        f"least {SPIKE_MINIMUM_FWHM:g} pixels"
    )

    if fwhm is None:
        return f"{assumption}; the header gives no usable PSF FWHM to check it."

    if fwhm < SPIKE_MINIMUM_FWHM:
        return f"{assumption}; the header gives {fwhm:.2f} pixels, below it."

    return f"{assumption}; the header gives {fwhm:.2f} pixels."


def _finite_or_none(value: float) -> float | None:
    """Return a finite number for a record, or None."""
    return float(value) if math.isfinite(value) else None


def _more_image(opened: OpenedObservation) -> str:
    """Return the remedy of a stop for want of sky."""
    if opened.region is None:
        return "Use an image that extends further from the galaxy."

    return (
        "Open more of the image about the target, with a larger data.region or "
        "data.region: whole, or use an image that extends further from the galaxy."
    )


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
    "Sky",
    "SkyBox",
    "light_left",
    "measure_sky",
    "negative_outliers",
    "positive_spikes",
    "preliminary_sky",
    "rule",
    "sky_box",
    "sky_scale",
]
