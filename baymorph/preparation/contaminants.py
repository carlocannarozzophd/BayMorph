"""Which detected segments hold a source above the light of the target (AD-050).

The detection compares the smoothed image with one threshold above the sky.
Over the wings of a bright galaxy its light lifts peaks of the noise above
that threshold, and the deblending splits the galaxy itself into pieces; each
becomes a segment, and masking them all takes light of the galaxy and positive
noise out of the measurement. This module repeats the test of the detection
inside each segment with the threshold raised by the light of the target:

- the light level is the median of the smoothed image in elliptical annuli
  1 pixel wide about the target position, without the masked pixels, placed
  at the middle radius of each annulus and read at the radius of each pixel
  by linear interpolation; annuli without pixels are skipped. It is the sky
  plus the smooth light of the target, and far from the target the sky alone;
- the local excess is ``n_sigma`` times the larger of the noise of the
  detection and the robust scale of the smoothed image less the level, in
  bins of annuli of at least :data:`EXCESS_BIN_PIXELS` pixels. On the body of
  a bright galaxy it follows the local noise, the photon noise of the galaxy
  and the structure of its isophotes, so that a lower threshold does not turn
  the peaks of that noise into sources; far from the target it is the excess
  of the detection, so there the test is the detection itself;
- a segment holds a source when at least ``n_pixels`` of its pixels,
  connected along edges or corners as in the detection, exceed the level by
  the local excess; those pixels are its footprint. A segment that holds no
  source is released.

The target segment is never released, but compact sources inside it are
found (target sources): the groups of its pixels above the level by the local
excess, of at least ``n_pixels`` pixels, whose largest excess lies at least
``r_in`` from the target position, is a local maximum, and is compact or
bright (:class:`TargetSources`). They are departures from an elliptically
symmetric level, so a likelihood that leaves them out is conditional on that
selection, which also removes compact structure that is not elliptical, such
as part of a bar, an arm or a ring.

It ports :func:`baymorph.core.detection.segments_above_level` and the light
level of 0.6, with the annuli about the target position (AD-055), and adds
three options to the release:

- the light level of the first pass may leave out only the segments of the
  other detections, so that the pieces of the target's own detection enter
  its medians: when the target segment is a small piece of the galaxy, the
  annuli that its other pieces cover are otherwise left empty, and the level
  interpolated across them falls below the light of the galaxy;
- beyond the last complete annulus the level may be the plane of the far sky
  instead of the median of the short arcs of the annuli that the edges of the
  image cut, which follow the large-scale field of the sky in the corners;
- a second pass: the ellipse is measured again on the target segment together
  with the released pieces of its own detection, the level again with only the
  segments that the first pass kept, and the test is repeated once; or the
  second pass keeps the first ellipse, and so its far sky, and its level
  leaves out the masks of the first pass and the segments that the first pass
  kept, so that the light of a source kept inside the detection of the target
  does not lift the level about it.

A target segment without any other segment makes no pass; its target sources
still come from a level and a local excess measured on its own ellipse.

Every position is in pixels of the arrays the functions receive, ``x`` along
the columns.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import find_objects, label

from baymorph.preparation.detection import SMOOTHING_SIGMA, Detection
from baymorph.preparation.profile import (
    Ellipse,
    ReferenceSky,
    ellipse_of_segment,
    grown,
)
from baymorph.stats.robust import MAD_TO_SIGMA

CONNECTIVITY = np.ones((3, 3), dtype=bool)
"""Pixels connect along edges or corners, as in the detection."""

EVERY_OTHER_SEGMENT = "every other segment"
"""The light level of the first pass leaves out every segment but the target,
as in 0.6."""

OTHER_DETECTIONS = "the other detections"
"""The light level of the first pass leaves out only the segments of the other
detections: the pieces of the target's own detection enter its medians."""

LEVEL_MASKS = (EVERY_OTHER_SEGMENT, OTHER_DETECTIONS)
"""What the light level of the first pass may leave out, besides the excluded
pixels."""

FIRST_PASS_MASKS_AND_KEPT = "the masks of the first pass and the segments it kept"
"""The light level of the second pass that keeps the first ellipse leaves out
the masks of the first pass and the segments that the first pass kept, so that
the light of a source kept inside the detection of the target does not lift the
level about it."""

NO_PASS_MADE = "no pass made"
"""What the record of a release says when the target segment is the only
segment: no segment is tested, and the level of its target sources leaves out
only the excluded pixels."""

EXCESS_BIN_PIXELS = 200
"""Fewest pixels of a bin of the robust scale of the local excess. Consecutive
annuli 1 pixel wide are merged outward from the centre until each bin holds
this many pixels, and a last bin with fewer joins the one before. On smoothed
white noise, bins of 200 pixels gave the scale a scatter of 11-17 per cent per
bin and 0.81 false groups of 20 pixels above 3 scales per 100 000 pixels,
against 0.61 with the true scale; bins of 1000 pixels gave 9-12 per cent and
0.76, with a coarser resolution in radius."""

COMPACT_AREA_FACTOR = 4.0
"""Largest area of a compact group, in units of ``2 pi sigma_w**2 ln(P /
E_p)``, the area that a point source of peak excess ``P`` above the local
excess ``E_p`` covers in the smoothed image, ``sigma_w`` its width there as a
Gaussian standard deviation. Four such areas take sources up to twice the
width of a point source; on synthetic S0 and edge-on bodies the groups of
the structure of the disc covered five to eleven such areas."""

BRIGHT_EXCESS_FACTOR = 3.0
"""Smallest ratio of the peak excess of a group to the local excess at its peak
for which the group is a target source whatever its area: stars and the spikes
of stars. The groups of the structure of a disc that reach beyond the core of
synthetic S0 and edge-on bodies barely cleared the excess, with ratios of 1.0
to 1.4."""

R_IN_WIDTHS = 3.0
"""Radius about the target position, in widths of a point source in the
smoothed image, inside which no peak makes a target source. The departure of
the core of a galaxy from elliptical annuli is largest there; the circle,
unlike an ellipse of the same semi-major axis, also covers the tips of the
minor axis of a flat cuspy galaxy, where an elliptical inner radius left two
false sources in every one of 20 noise realizations of a synthetic n = 4,
q = 0.2 body, and the circle none."""

TARGET_SOURCE_GROWTH_WIDTHS = 2.0
"""Growth of the mask of a target source, in widths ``w_d`` of a point source
in the smoothed image, limited to the radii beyond ``r_in`` (the pixels of the
source itself are masked whole): 11.5 pixels for an ACS-like PSF of 0.10
arcseconds on 0.03 arcsecond pixels, 12.6 for a DECam-like PSF of 1.1
arcseconds on 0.262 arcsecond pixels, and 9.42 without a usable PSF FWHM in
the header, whatever the true PSF. A target source lies on the body of the
galaxy, where every masked pixel removes light of the target: on a synthetic
n = 4 body of effective radius 40 pixels and an n = 2.5 body of 10 pixels,
both at q = 0.7 under a PSF of 3 pixels, a compact source 2 pixels beyond
``r_in``, masked whole with its growth limited to ``r_in``, masked 2.5 and 3.9
per cent of the flux with a growth of 11.2 pixels, against 4.9 and 6.5 per
cent with the 20 pixels of the kept segments (AD-051), which were set for
sources beside the target on 0.21 arcsecond pixels."""

INSIDE_R_IN = "its largest excess lies inside r_in"
"""Why a group is not a target source: its largest excess lies closer to the
target position than ``r_in``."""

NOT_A_LOCAL_MAXIMUM = "its largest excess is not a local maximum"
"""Why a group is not a target source: a neighbour of its largest excess
exceeds the level by more, so the group rises into light outside it, as a
group that continues the light inside ``r_in`` does."""

NOT_COMPACT_NOR_BRIGHT = "it is neither compact nor bright"
"""Why a group is not a target source: its area exceeds
:data:`COMPACT_AREA_FACTOR` areas of a point source of its peak, and its peak
excess is below :data:`BRIGHT_EXCESS_FACTOR` times the local excess."""

TARGET_SOURCE_REASONS = (INSIDE_R_IN, NOT_A_LOCAL_MAXIMUM, NOT_COMPACT_NOR_BRIGHT)
"""Why a group of the target segment is not a target source, in the order in
which the conditions are checked."""

WIDTH_FROM_HEADER = "the PSF FWHM of the header, widened by the smoothing"
"""The width of a point source in the smoothed image taken from the PSF FWHM of
the header: ``sqrt(psf_fwhm**2 + (2 sqrt(2 ln 2) SMOOTHING_SIGMA)**2)``."""

WIDTH_FROM_IMAGE = "the half-maximum width of the peak of the target"
"""The width taken from the image: the diameter of the circle of the area of
the connected region about the pixel of the target position where the
smoothed image exceeds half its value there."""

WIDTH_FROM_SMOOTHING = "the smoothing alone"
"""The width of a point source in the smoothed image without a usable PSF
FWHM: ``2 sqrt(2 ln 2) SMOOTHING_SIGMA``, a lower bound of the width of any
point source there, which makes the area of a compact group smaller and so
takes fewer target sources."""

_FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))
"""The full width at half maximum of a Gaussian over its standard deviation."""


# --- The light level -----------------------------------------------------------


def light_level(
    smoothed: ArrayLike,
    ellipse: Ellipse,
    masked: ArrayLike,
    *,
    sky: tuple[float, float, float] | None = None,
    sky_radius: float | None = None,
) -> NDArray[np.float64]:
    """Return the light level of every pixel about the centre of an ellipse.

    The annuli are 1 pixel wide in the semi-major axis of ``ellipse``, the
    annulus of a pixel being the integer part of its elliptical radius. The
    median of the unmasked pixels of ``smoothed`` in each annulus ``k`` is
    placed at its middle radius, ``k + 0.5``, and the level of a pixel is
    read at its own elliptical radius by linear interpolation between those
    medians; annuli without unmasked pixels are skipped, and inside the
    middle of the first annulus with pixels, and beyond that of the last, the
    nearest median holds. A level that steps from annulus to annulus would
    leave a sawtooth of half the radial gradient of the light, which on the
    bright body of a galaxy exceeds its noise. With ``sky`` and
    ``sky_radius``, the pixels at ``sky_radius`` and beyond take the plane
    ``sky`` instead, and only the pixels inside it enter the medians.

    Parameters
    ----------
    smoothed : array-like
        The smoothed image of the detection, less its sky plane.
    ellipse : Ellipse
        The annuli, about the target position.
    masked : array-like of bool
        Pixels left out of the medians, ``True`` = excluded.
    sky : tuple of float, optional
        A plane ``(level, gradient_x, gradient_y)`` about the centre of
        ``ellipse``, in the units of ``smoothed``: the sky beyond
        ``sky_radius``, such as the plane of the far sky less that of the
        detection.
    sky_radius : float, optional
        The semi-major axis from which the level is ``sky``, such as the
        outer edge of the last complete annulus. Given with ``sky`` only.

    Returns
    -------
    ndarray
        The level of every pixel, of the shape of ``smoothed``.

    Raises
    ------
    ValueError
        If the arrays do not share one two-dimensional shape, an unmasked
        pixel is not finite, every pixel is masked, or ``sky`` and
        ``sky_radius`` are not given together, finite, with a radius of at
        least 0.
    """
    data = np.asarray(smoothed, dtype=float)
    out = np.asarray(masked, dtype=bool)

    if data.ndim != 2:
        raise ValueError("The image of a light level must be two-dimensional.")

    if out.shape != data.shape:
        raise ValueError(
            f"The masked pixels have the shape {out.shape}, the image {data.shape}."
        )

    if not np.all(np.isfinite(data[~out])):
        raise ValueError("A light level reads only finite pixels.")

    if (sky is None) != (sky_radius is None):
        raise ValueError("The sky of a light level needs its plane and its radius.")

    plane = None if sky is None else tuple(float(value) for value in sky)

    if plane is not None and (
        len(plane) != 3
        or not all(math.isfinite(value) for value in plane)
        or not math.isfinite(float(sky_radius))
        or float(sky_radius) < 0.0
    ):
        raise ValueError(
            "The sky of a light level is a finite plane (level, gradient_x, "
            "gradient_y) and a finite radius of at least 0; got "
            f"{sky!r} and {sky_radius!r}."
        )

    radius, _ = ellipse.coordinates(data.shape)
    beyond = (
        np.zeros(data.shape, dtype=bool)
        if plane is None
        else radius >= float(sky_radius)
    )
    index = np.floor(radius).astype(np.int64)
    read = ~out & ~beyond
    bins = index[read]

    if bins.size == 0 and not np.all(beyond):
        raise ValueError("The light level has no unmasked pixel to read.")

    if bins.size:
        held, medians = _medians(data[read], bins, int(index.max()) + 1)
        # Each median at the middle radius of its annulus, read at the radius
        # of each pixel; np.interp holds the nearest median beyond the ends.
        level = np.interp(radius, held + 0.5, medians)
    else:
        level = np.zeros(data.shape)

    if plane is not None and np.any(beyond):
        rows, columns = np.nonzero(beyond)
        level[rows, columns] = (
            plane[0]
            + plane[1] * (columns - ellipse.x0)
            + plane[2] * (rows - ellipse.y0)
        )

    return level


def _medians(
    values: NDArray[np.float64], bins: NDArray[np.int64], count: int
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Return the bins, of ``count``, that hold values, and the median of each
    as :func:`numpy.median` gives it."""
    order = np.argsort(bins, kind="stable")
    bins = bins[order]
    values = values[order]
    starts = np.searchsorted(bins, np.arange(count + 1))
    held = np.flatnonzero(np.diff(starts) > 0)
    medians = np.array(
        [np.median(values[starts[k] : starts[k + 1]]) for k in held], dtype=float
    )

    return held, medians


# --- The local excess -------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LocalExcess:
    """The excess above the light level that a pixel of a source exceeds.

    Parameters
    ----------
    values : ndarray of float64
        The excess ``E`` of every pixel, read-only.
    radii : ndarray of float64
        The mean elliptical radius of the pixels of each bin, read-only.
    scales : ndarray of float64
        The robust scale ``sigma_r`` of each bin: :data:`MAD_TO_SIGMA
        <baymorph.stats.robust.MAD_TO_SIGMA>` times the median absolute
        deviation of the smoothed image less the level about its median,
        read-only.
    pixels : ndarray of int64
        The pixels of each bin, read-only.
    at_sky_radius : float or None
        The excess just inside the radius of the far sky, where it changes to
        ``n_sigma * noise``; None without a far sky.
    noise : float
        The noise of the detection, the clipped scale of its smoothed image.
    n_sigma : float
        The threshold of the detection, in noise scales.
    sky_radius : float or None
        The radius of the far sky, beyond which the excess is
        ``n_sigma * noise``; None without a far sky.
    """

    values: NDArray[np.float64] = field(repr=False)
    radii: NDArray[np.float64] = field(repr=False)
    scales: NDArray[np.float64] = field(repr=False)
    pixels: NDArray[np.int64] = field(repr=False)
    at_sky_radius: float | None
    noise: float
    n_sigma: float
    sky_radius: float | None

    def as_dict(self) -> dict[str, Any]:
        """Return the profile of the excess for a record, without the array of
        every pixel, JSON-serializable."""
        excess = [
            self.n_sigma * max(self.noise, float(scale)) for scale in self.scales
        ]

        return {
            "radii": [float(value) for value in self.radii],
            "scales": [float(value) for value in self.scales],
            "pixels": [int(value) for value in self.pixels],
            "excess": excess,
            "noise": self.noise,
            "n_sigma": self.n_sigma,
            "bin_pixels": EXCESS_BIN_PIXELS,
            "sky_radius": self.sky_radius,
            "at_sky_radius": self.at_sky_radius,
            "beyond_the_sky_radius": (
                None if self.sky_radius is None else self.n_sigma * self.noise
            ),
            "rule": (
                "n_sigma times the larger of the noise of the detection and the "
                "robust scale of the smoothed image less the level, in bins of "
                "annuli of at least bin_pixels pixels interpolated in radius, "
                "inside the radius of the far sky or everywhere without one; "
                "n_sigma times the noise beyond that radius"
            ),
        }


def local_excess(
    smoothed: ArrayLike,
    level: ArrayLike,
    masked: ArrayLike,
    ellipse: Ellipse,
    *,
    noise: float,
    n_sigma: float,
    sky_radius: float | None = None,
) -> LocalExcess:
    """Return the excess above the light level that a pixel of a source exceeds.

    The excess is ``E = n_sigma * max(noise, sigma_r)``, where ``sigma_r`` is
    the robust scale of the smoothed image less the level: consecutive annuli
    1 pixel wide about ``ellipse`` are merged outward from the centre into
    bins of at least :data:`EXCESS_BIN_PIXELS` unmasked pixels inside
    ``sky_radius``, a last bin with fewer joining the one before; the scale of
    each bin is :data:`MAD_TO_SIGMA <baymorph.stats.robust.MAD_TO_SIGMA>`
    times the median absolute deviation about its median, placed at the mean
    elliptical radius of its pixels and interpolated linearly in radius, with
    the nearest value beyond the ends. Beyond ``sky_radius``, where the level
    is the plane of the far sky, ``E = n_sigma * noise``, the excess of the
    detection; without a far sky ``sigma_r`` is used at every radius.

    On the body of a bright galaxy ``sigma_r`` follows the local noise: the
    photon noise of the galaxy and the structure of its isophotes. A pattern
    that fills the annuli, such as the dipole of a centring error or the
    quadrupole of a mismatched axis ratio, raises ``sigma_r`` with itself: for
    ``A cos(phi)`` the robust scale is about ``1.05 A``, so ``E`` exceeds the
    peak of the pattern for ``n_sigma`` above 1. A pattern confined to a small
    part of the annuli is not covered by that argument.

    Parameters
    ----------
    smoothed : array-like
        The smoothed image of the detection, less its sky plane.
    level : array-like
        The light level, of the shape of ``smoothed``.
    masked : array-like of bool
        Pixels left out of the scale, ``True`` = excluded: those that the
        level left out of its medians.
    ellipse : Ellipse
        The annuli of the level.
    noise : float
        The noise of the detection, finite and positive.
    n_sigma : float
        The threshold of the detection, in noise scales, finite and positive.
    sky_radius : float, optional
        The radius of the far sky of the level, finite and at least 0.

    Returns
    -------
    LocalExcess
        The excess of every pixel and the profile of the scale.

    Raises
    ------
    ValueError
        If the arrays do not share one two-dimensional shape, an unmasked
        pixel is not finite, ``noise``, ``n_sigma`` or ``sky_radius`` is not
        valid, or no unmasked pixel lies inside ``sky_radius``, where some
        pixels lie.
    """
    data = np.asarray(smoothed, dtype=float)
    light = np.asarray(level, dtype=float)
    out = np.asarray(masked, dtype=bool)

    if data.ndim != 2:
        raise ValueError("The image of a local excess must be two-dimensional.")

    if light.shape != data.shape or out.shape != data.shape:
        raise ValueError(
            "The smoothed image, the level and the masked pixels of a local excess "
            f"must have one shape; got {data.shape}, {light.shape} and {out.shape}."
        )

    if not np.all(np.isfinite(data[~out])) or not np.all(np.isfinite(light[~out])):
        raise ValueError("A local excess reads only finite unmasked pixels.")

    for name, value in (("noise", noise), ("n_sigma", n_sigma)):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value <= 0.0
        ):
            raise ValueError(
                f"The {name} of a local excess must be finite and positive; got "
                f"{value!r}."
            )

    if sky_radius is not None and (
        isinstance(sky_radius, bool)
        or not isinstance(sky_radius, Real)
        or not math.isfinite(sky_radius)
        or sky_radius < 0.0
    ):
        raise ValueError(
            "The radius of the far sky of a local excess must be finite and at "
            f"least 0; got {sky_radius!r}."
        )

    noise, n_sigma = float(noise), float(n_sigma)
    radius, _ = ellipse.coordinates(data.shape)
    inside = (
        np.ones(data.shape, dtype=bool)
        if sky_radius is None
        else radius < float(sky_radius)
    )
    used = ~out & inside

    if not np.any(used):
        if np.any(inside):
            raise ValueError(
                "The local excess has no unmasked pixel inside the radius of the "
                "far sky to measure its scale."
            )

        # Every pixel lies beyond the radius of the far sky.
        radii = np.zeros(0)
        scales = np.zeros(0)
        pixels = np.zeros(0, dtype=np.int64)
        values = np.full(data.shape, n_sigma * noise)
        at_sky_radius = n_sigma * noise
    else:
        distances = radius[used]
        residual = (data - light)[used]
        annuli = np.floor(distances).astype(np.int64)
        bin_of = _excess_bins(np.bincount(annuli))
        bins = bin_of[annuli]
        count = int(bin_of.max()) + 1
        held, medians = _medians(residual, bins, count)
        centres = medians[np.searchsorted(held, bins)]
        _, deviations = _medians(np.abs(residual - centres), bins, count)
        scales = MAD_TO_SIGMA * deviations
        pixels = np.bincount(bins, minlength=count)[held].astype(np.int64)
        radii = np.bincount(bins, weights=distances, minlength=count)[held] / pixels
        values = n_sigma * np.maximum(noise, np.interp(radius, radii, scales))
        at_sky_radius = None

        if sky_radius is not None:
            values[~inside] = n_sigma * noise
            at_sky_radius = n_sigma * max(
                noise, float(np.interp(float(sky_radius), radii, scales))
            )

    for array in (values, radii, scales, pixels):
        array.flags.writeable = False

    return LocalExcess(
        values=values,
        radii=radii,
        scales=scales,
        pixels=pixels,
        at_sky_radius=None if at_sky_radius is None else float(at_sky_radius),
        noise=noise,
        n_sigma=n_sigma,
        sky_radius=None if sky_radius is None else float(sky_radius),
    )


def _excess_bins(counts: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return the bin of each annulus: consecutive annuli merged outward until
    each bin holds :data:`EXCESS_BIN_PIXELS` pixels, a last bin with fewer
    joining the one before."""
    bin_of = np.zeros(counts.size, dtype=np.int64)
    number = 0
    held = 0

    for annulus, size in enumerate(counts):
        bin_of[annulus] = number
        held += int(size)

        if held >= EXCESS_BIN_PIXELS and annulus < counts.size - 1:
            number += 1
            held = 0

    if held < EXCESS_BIN_PIXELS and number > 0:
        bin_of[bin_of == number] = number - 1

    return bin_of


# --- The test of a segment ------------------------------------------------------


def segments_above_level(
    smoothed: ArrayLike,
    labels: ArrayLike,
    tested: ArrayLike,
    *,
    level: ArrayLike,
    excess: float | ArrayLike,
    n_pixels: int,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return which segments still hold a source above a level, and where.

    A segment holds a source when at least ``n_pixels`` of its pixels,
    connected along edges or corners as in the detection, exceed ``level``
    by more than ``excess``. Those groups of pixels are its footprint.

    Parameters
    ----------
    smoothed : array-like
        The smoothed image of the detection.
    labels : array-like of int
        The map of segments, 0 where there is no source.
    tested : array-like of int
        Positive labels of the segments to test.
    level : array-like
        The level each pixel is compared with, such as the sky plus the
        smooth light of the target; the shape of ``smoothed``.
    excess : float or array-like
        The excess above ``level`` that a pixel must exceed: a positive
        finite number, such as the detection threshold above its sky, or a
        positive finite array of the shape of ``smoothed``, such as the local
        excess (:func:`local_excess`).
    n_pixels : int
        The fewest connected pixels above the level, as in the detection.

    Returns
    -------
    holds : ndarray of bool
        For each entry of ``tested``, whether the segment holds a source.
    footprint : ndarray of bool
        The pixels of the footprints of the tested segments that hold one.

    Raises
    ------
    ValueError
        If the arrays do not share one two-dimensional shape, an array is not
        finite, ``excess`` is not a positive finite number or array of that
        shape, ``n_pixels`` is not a positive integer, or a label is not a
        segment of ``labels``.
    """
    image = np.asarray(smoothed, dtype=float)
    segments = np.asarray(labels)
    local_level = np.asarray(level, dtype=float)
    candidates = np.asarray(tested)

    if image.ndim != 2:
        raise ValueError("The smoothed image must be two-dimensional.")

    if segments.shape != image.shape or local_level.shape != image.shape:
        raise ValueError(
            "The smoothed image, the map of segments and the level must have the "
            "same shape."
        )

    if not np.issubdtype(segments.dtype, np.integer):
        raise ValueError("The map of segments must hold integer labels.")

    if not np.all(np.isfinite(image)) or not np.all(np.isfinite(local_level)):
        raise ValueError(
            "The smoothed image and the level must contain only finite values."
        )

    limit = _checked_excess(excess, image.shape)

    if isinstance(n_pixels, bool) or not isinstance(n_pixels, Integral) or n_pixels < 1:
        raise ValueError(f"n_pixels must be a positive integer; got {n_pixels!r}.")

    if candidates.ndim != 1 or not (
        candidates.size == 0 or np.issubdtype(candidates.dtype, np.integer)
    ):
        raise ValueError("The tested labels must be a one-dimensional integer array.")

    holds = np.zeros(candidates.shape, dtype=bool)
    footprint = np.zeros(image.shape, dtype=bool)

    if candidates.size == 0:
        return holds, footprint

    windows = find_objects(segments)
    above = (image - local_level) > limit

    for position, value in enumerate(candidates):
        number = int(value)

        if number < 1 or number > len(windows) or windows[number - 1] is None:
            raise ValueError(f"Label {number} is not a segment of the map.")

        window = windows[number - 1]
        inside = above[window] & (segments[window] == number)

        if np.count_nonzero(inside) < n_pixels:
            continue

        groups, count = label(inside, structure=CONNECTIVITY)
        sizes = np.bincount(groups.ravel(), minlength=count + 1)
        large = sizes >= n_pixels
        large[0] = False

        if np.any(large):
            holds[position] = True
            footprint[window] |= large[groups]

    return holds, footprint


def _checked_excess(
    excess: Any, shape: tuple[int, ...]
) -> float | NDArray[np.float64]:
    """Return the validated excess: a positive finite number, or a positive
    finite array of the shape of the image."""
    if isinstance(excess, bool) or (
        np.ndim(excess) == 0 and not isinstance(excess, Real)
    ):
        raise ValueError(
            f"The excess must be a finite and positive number or array; got {excess!r}."
        )

    if np.ndim(excess) == 0:
        if not math.isfinite(excess) or excess <= 0.0:
            raise ValueError(
                f"The excess must be finite and positive; got {excess!r}."
            )

        return float(excess)

    values = np.asarray(excess)

    if values.dtype == bool or not np.issubdtype(values.dtype, np.number):
        raise ValueError(f"The excess must be numeric; got dtype {values.dtype}.")

    if values.shape != shape:
        raise ValueError(
            f"The excess has the shape {values.shape}, the smoothed image {shape}."
        )

    values = values.astype(float)

    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("The excess must be finite and positive at every pixel.")

    return values


# --- The target sources ---------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TargetSources:
    """The compact sources inside the target segment.

    A group of pixels of the target segment above the light level by the
    local excess, connected along edges or corners, of at least ``n_pixels``
    pixels, is a target source when its largest excess ``P``, at the pixel
    ``p``, lies at least ``r_in`` from the target position, is a local
    maximum over the 8 neighbours of ``p`` that are neither excluded nor
    outside the image, and the group is compact, of an area of at most
    :data:`COMPACT_AREA_FACTOR` times ``2 pi sigma_w**2 ln(P / E_p)``, or
    bright, ``P >= BRIGHT_EXCESS_FACTOR * E_p``, where ``E_p`` is the local
    excess at ``p`` and ``sigma_w = w_d / (2 sqrt(2 ln 2))``.

    Parameters
    ----------
    pixels : ndarray of bool
        The pixels of the target sources, ungrown, read-only: each group
        whole, so that a source whose largest excess lies just beyond
        ``r_in`` keeps its pixels inside ``r_in`` too.
    groups : tuple of dict
        One record per group of at least ``n_pixels`` pixels, in the order of
        their first pixel by row, then by column: ``x`` and ``y``, the pixel
        of its largest excess; ``radius``, its distance from the target
        position; ``area``, in pixels; ``peak_over_excess``, ``P / E_p``;
        ``taken``, whether it is a target source; and ``reason``, why not,
        one of :data:`TARGET_SOURCE_REASONS`, or None when it is.
    r_in : float
        The radius of the circle about the target position inside which no
        peak makes a target source: :data:`R_IN_WIDTHS` times the larger of
        ``w_header`` and ``w_image``.
    w_header : float or None
        The width of a point source in the smoothed image from the PSF FWHM
        of the header; None without a usable one.
    w_image : float
        The half-maximum width of the peak of the target in the smoothed
        image (:data:`WIDTH_FROM_IMAGE`).
    w_d : float
        The width of a point source in the smoothed image that sets the area
        of a compact group and, times :data:`TARGET_SOURCE_GROWTH_WIDTHS`,
        the growth of the mask of a target source: ``w_header``, or the
        smoothing alone without it.
    r_in_source : str
        The width that sets ``r_in``: :data:`WIDTH_FROM_HEADER` or
        :data:`WIDTH_FROM_IMAGE`.
    w_d_source : str
        The source of ``w_d``: :data:`WIDTH_FROM_HEADER` or
        :data:`WIDTH_FROM_SMOOTHING`.
    x0, y0 : float
        The target position.
    """

    pixels: NDArray[np.bool_] = field(repr=False)
    groups: tuple[dict[str, Any], ...]
    r_in: float
    w_header: float | None
    w_image: float
    w_d: float
    r_in_source: str
    w_d_source: str
    x0: float
    y0: float

    @property
    def count(self) -> int:
        """int : The number of target sources."""
        return sum(1 for group in self.groups if group["taken"])

    @property
    def growth(self) -> float:
        """float : The growth of their mask in pixels,
        :data:`TARGET_SOURCE_GROWTH_WIDTHS` times ``w_d``."""
        return TARGET_SOURCE_GROWTH_WIDTHS * self.w_d

    def mask(self, growth: float) -> NDArray[np.bool_]:
        """Return the pixels of the target sources, whole, and their growth.

        Parameters
        ----------
        growth : float
            The growth, in pixels, finite and at least 0; the stages pass
            :attr:`growth`.

        Returns
        -------
        ndarray of bool
            The pixels of the target sources, whole, and the pixels within
            ``growth`` of them at distance ``r_in`` or more from the target
            position: a source is masked whole, as a source beside the
            target is, and only its growth stops at the circle where the
            light of the galaxy is brightest.

        Raises
        ------
        ValueError
            If ``growth`` is not a finite number of at least 0.
        """
        if (
            isinstance(growth, bool)
            or not isinstance(growth, Real)
            or not math.isfinite(growth)
            or growth < 0.0
        ):
            raise ValueError(
                f"The growth of the target sources must be finite and at least 0; "
                f"got {growth!r}."
            )

        distance = _distance(self.pixels.shape, self.x0, self.y0)

        growth_beyond = grown(self.pixels, float(growth)) & (distance >= self.r_in)

        return self.pixels | growth_beyond

    def as_dict(self) -> dict[str, Any]:
        """Return the target sources for a record, JSON-serializable."""
        return {
            "count": self.count,
            "pixels": int(np.count_nonzero(self.pixels)),
            "groups": [dict(group) for group in self.groups],
            "r_in": self.r_in,
            "r_in_source": self.r_in_source,
            "w_header": self.w_header,
            "w_image": self.w_image,
            "w_d": self.w_d,
            "w_d_source": self.w_d_source,
            "growth": self.growth,
            "growth_widths": TARGET_SOURCE_GROWTH_WIDTHS,
            "x0": self.x0,
            "y0": self.y0,
            "r_in_widths": R_IN_WIDTHS,
            "compact_area_factor": COMPACT_AREA_FACTOR,
            "bright_excess_factor": BRIGHT_EXCESS_FACTOR,
            "rule": (
                "a group of pixels of the target segment above the level by the "
                "local excess, connected along edges or corners, of at least "
                "n_pixels pixels, is a target source when its largest excess lies "
                "at r_in or beyond, is a local maximum over its 8 neighbours, and "
                "the group is compact (an area of at most compact_area_factor "
                "times 2 pi sigma_w^2 ln(P / E_p), sigma_w = w_d / (2 sqrt(2 ln "
                "2))) or bright (P at least bright_excess_factor times E_p)"
            ),
        }


def _target_sources(
    smoothed: NDArray[np.float64],
    level: NDArray[np.float64],
    excess: NDArray[np.float64],
    target: NDArray[np.bool_],
    excluded: NDArray[np.bool_],
    *,
    x0: float,
    y0: float,
    n_pixels: int,
    psf_fwhm: float | None,
) -> TargetSources:
    """Return the target sources of the last level of a release."""
    smoothing_width = _FWHM_PER_SIGMA * SMOOTHING_SIGMA
    w_header = None if psf_fwhm is None else math.hypot(psf_fwhm, smoothing_width)
    w_image = _peak_width(smoothed, target, x0, y0)

    if w_header is not None and w_header >= w_image:
        r_in, r_in_source = R_IN_WIDTHS * w_header, WIDTH_FROM_HEADER
    else:
        r_in, r_in_source = R_IN_WIDTHS * w_image, WIDTH_FROM_IMAGE

    if w_header is None:
        w_d, w_d_source = smoothing_width, WIDTH_FROM_SMOOTHING
    else:
        w_d, w_d_source = w_header, WIDTH_FROM_HEADER

    point_area = 2.0 * math.pi * (w_d / _FWHM_PER_SIGMA) ** 2
    residual = smoothed - level
    distance = _distance(smoothed.shape, x0, y0)
    groups, count = label(target & (residual > excess), structure=CONNECTIVITY)
    sizes = np.bincount(groups.ravel(), minlength=count + 1)
    windows = find_objects(groups)
    taken = np.zeros(smoothed.shape, dtype=bool)
    records = []

    for number in range(1, count + 1):
        if sizes[number] < n_pixels:
            continue

        window = windows[number - 1]
        inside = groups[window] == number
        # The first pixel of the largest excess, by row, then by column.
        flat = int(np.argmax(np.where(inside, residual[window], -np.inf)))
        row, column = np.unravel_index(flat, inside.shape)
        row, column = int(row) + window[0].start, int(column) + window[1].start
        peak = float(residual[row, column])
        local = float(excess[row, column])
        area = int(sizes[number])
        compact = area <= COMPACT_AREA_FACTOR * point_area * math.log(peak / local)
        bright = peak >= BRIGHT_EXCESS_FACTOR * local

        if distance[row, column] < r_in:
            reason = INSIDE_R_IN
        elif not _local_maximum(residual, excluded, row, column):
            reason = NOT_A_LOCAL_MAXIMUM
        elif not (compact or bright):
            reason = NOT_COMPACT_NOR_BRIGHT
        else:
            reason = None
            taken[window] |= inside

        records.append(
            {
                "x": column,
                "y": row,
                "radius": float(distance[row, column]),
                "area": area,
                "peak_over_excess": peak / local,
                "taken": reason is None,
                "reason": reason,
            }
        )

    pixels = taken
    pixels.flags.writeable = False

    return TargetSources(
        pixels=pixels,
        groups=tuple(records),
        r_in=float(r_in),
        w_header=None if w_header is None else float(w_header),
        w_image=float(w_image),
        w_d=float(w_d),
        r_in_source=r_in_source,
        w_d_source=w_d_source,
        x0=float(x0),
        y0=float(y0),
    )


def _peak_width(
    smoothed: NDArray[np.float64], target: NDArray[np.bool_], x0: float, y0: float
) -> float:
    """Return the half-maximum width of the peak of the target.

    The reference pixel is the pixel of the target position when it lies in
    the target segment, else the pixel of the target segment nearest to the
    target position, the first by row, then by column, among equals. The
    width is the diameter of the circle of the area of the connected region
    about it where the smoothed image exceeds half its value there.
    """
    height, width = smoothed.shape
    row = min(max(int(round(y0)), 0), height - 1)
    column = min(max(int(round(x0)), 0), width - 1)

    if not target[row, column]:
        rows, columns = np.nonzero(target)
        nearest = int(np.argmin((columns - x0) ** 2 + (rows - y0) ** 2))
        row, column = int(rows[nearest]), int(columns[nearest])

    peak = float(smoothed[row, column])

    if not peak > 0.0:
        raise ValueError(
            f"The smoothed image at the reference pixel of the target, ({column}, "
            f"{row}), is {peak!r}, not above its sky, so the peak of the target "
            "has no half-maximum width."
        )

    regions, _ = label(smoothed > 0.5 * peak, structure=CONNECTIVITY)

    return 2.0 * math.sqrt(np.count_nonzero(regions == regions[row, column]) / math.pi)


def _local_maximum(
    residual: NDArray[np.float64], excluded: NDArray[np.bool_], row: int, column: int
) -> bool:
    """Return whether no neighbour of a pixel, among the 8 that are neither
    excluded nor outside the image, exceeds it."""
    rows = slice(max(row - 1, 0), row + 2)
    columns = slice(max(column - 1, 0), column + 2)
    compared = ~excluded[rows, columns]

    return bool(np.all(residual[rows, columns][compared] <= residual[row, column]))


def _distance(shape: tuple[int, ...], x0: float, y0: float) -> NDArray[np.float64]:
    """Return the distance of every pixel from a position."""
    rows, columns = np.indices(shape, dtype=float)

    return np.hypot(columns - x0, rows - y0)


# --- The release ------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Release:
    """Which segments hold a source above the light of the target.

    Parameters
    ----------
    target : int
        The label of the target segment, which is never tested.
    kept : tuple of int
        The other segments that hold a source, in increasing order.
    released : tuple of int
        The other segments that hold none, in increasing order.
    footprint : ndarray of bool
        The footprints of the kept segments: their pixels above the light
        level by the local excess, in connected groups of at least
        ``n_pixels``.
    ellipse : Ellipse
        The annuli of the light level of the last pass.
    first_released : tuple of int
        The segments that the first pass released.
    siblings : tuple of int
        The other segments of the detection of the target before the
        deblending.
    passes : int
        The number of passes, 1 or 2; 0 when the target segment is the only
        segment, so that no segment is tested.
    excess : float
        The excess of the detection threshold above its sky,
        ``n_sigma * noise``, which the local excess takes beyond the radius
        of the far sky.
    n_pixels : int
        The fewest connected pixels of a source.
    level_masks : str, default=EVERY_OTHER_SEGMENT
        What the light level of the first pass left out, one of
        :data:`LEVEL_MASKS`.
    sky_radius : float or None, default=None
        The radius beyond which the light level of the last pass was the
        plane of the far sky; None when the level was the median of the
        annuli everywhere.
    first_ellipse : Ellipse or None, default=None
        The annuli of the light level of the first pass; ``ellipse`` itself
        with one pass, or none.
    first_kept : tuple of int, default=()
        The segments that the first pass kept, in increasing order.
    second_level_adds : tuple of int, default=()
        The segments that the light level of the second pass left out and
        that of the first pass did not, in increasing order.
    level_mask : ndarray of bool or None, default=None
        The pixels that the light level of the last pass left out of its
        medians, the excluded pixels included; with no pass, the excluded
        pixels, which the level of the target sources leaves out. With
        ``ellipse``, ``sky_plane`` and ``sky_radius``, :func:`light_level` on
        the smoothed image of the detection rebuilds that level,
        :func:`local_excess` its excess, and :func:`segments_above_level` the
        kept segments.
    sky_plane : tuple of float or None, default=None
        The plane of the far sky in the light level of the last pass, in the
        units of the smoothed image, about the centre of ``ellipse``; None
        when the level was the median of the annuli everywhere.
    kept_first_ellipse : bool, default=False
        With two passes, whether the second pass kept the first ellipse, and
        so its far sky, and left out of its light level the masks of the
        first pass and the segments that the first pass kept, instead of
        measuring the ellipse again with the released siblings; False with
        fewer than two passes.
    excess_profile : dict or None, default=None
        The profile of the local excess of the last pass, or of the level of
        the target sources with no pass (:meth:`LocalExcess.as_dict`).
    target_sources : TargetSources or None, default=None
        The compact sources inside the target segment, found with the level
        and the local excess of the last pass; None when not asked. They do
        not change the kept and released segments or the footprint.
    """

    target: int
    kept: tuple[int, ...]
    released: tuple[int, ...]
    footprint: NDArray[np.bool_] = field(repr=False)
    ellipse: Ellipse
    first_released: tuple[int, ...]
    siblings: tuple[int, ...]
    passes: int
    excess: float
    n_pixels: int
    level_masks: str = EVERY_OTHER_SEGMENT
    sky_radius: float | None = None
    first_ellipse: Ellipse | None = None
    first_kept: tuple[int, ...] = ()
    second_level_adds: tuple[int, ...] = ()
    level_mask: NDArray[np.bool_] | None = field(default=None, repr=False)
    sky_plane: tuple[float, float, float] | None = None
    kept_first_ellipse: bool = field(default=False, repr=False)
    excess_profile: dict[str, Any] | None = field(default=None, repr=False)
    target_sources: TargetSources | None = field(default=None, repr=False)

    @property
    def changed(self) -> bool:
        """bool : Whether the second pass changed the released segments."""
        if self.passes != 2:
            # Without a second pass nothing was changed by one.
            return False

        return self.first_released != self.released

    @property
    def released_siblings(self) -> tuple[int, ...]:
        """tuple of int : The released segments of the detection of the target."""
        siblings = set(self.siblings)

        return tuple(number for number in self.released if number in siblings)

    def kept_segments(self, labels: ArrayLike) -> NDArray[np.bool_]:
        """Return the pixels of the kept segments of a map of segments."""
        return np.isin(np.asarray(labels), np.asarray(self.kept, dtype=np.int64))

    def as_dict(self) -> dict[str, Any]:
        """Return the release for a record, JSON-serializable."""
        first = self.level_masks

        if self.passes == 0:
            source = "the target segment"
            first = (
                f"{NO_PASS_MADE}: the target segment is the only segment, and the "
                "level of its target sources leaves out the excluded pixels"
            )
            second = None
        elif self.passes == 1:
            source = "the target segment"
            second = None
        elif self.kept_first_ellipse:
            source = "the target segment, kept in both passes"
            second = FIRST_PASS_MASKS_AND_KEPT
        else:
            source = "the target segment and its released siblings"
            second = "the segments that the first pass kept"

        return {
            "target": self.target,
            "kept": len(self.kept),
            "released": len(self.released),
            "released_labels": list(self.released),
            "siblings": len(self.siblings),
            "siblings_released": len(self.released_siblings),
            "footprint_pixels": int(np.count_nonzero(self.footprint)),
            "passes": self.passes,
            "second_pass_changed": self.changed,
            "ellipse": {
                "q": self.ellipse.q,
                "theta": self.ellipse.theta,
                "from": source,
            },
            "first_ellipse": (
                None
                if self.first_ellipse is None
                else {"q": self.first_ellipse.q, "theta": self.first_ellipse.theta}
            ),
            "first_pass_kept_labels": list(self.first_kept),
            "excess": self.excess,
            "n_pixels": self.n_pixels,
            "level": {
                "first_pass_leaves_out": first,
                "beyond_the_last_complete_annulus": (
                    "the median of the annuli"
                    if self.sky_radius is None
                    else "the plane of the far sky"
                ),
                "sky_radius": self.sky_radius,
                "second_pass_leaves_out": second,
                "second_pass_adds_labels": list(self.second_level_adds),
            },
            "excess_profile": self.excess_profile,
            "target_sources": (
                None if self.target_sources is None else self.target_sources.as_dict()
            ),
            "rule": (
                "a segment holds a source when at least n_pixels of its pixels, "
                "connected along edges or corners, exceed the light level of the "
                "target by the local excess: n_sigma times the larger of the noise "
                "of the detection and the robust scale of the smoothed image less "
                "the level, inside the radius of the far sky, and n_sigma times "
                "the noise beyond it"
            ),
        }


def release_segments(
    detection: Detection,
    target_label: int,
    image: ArrayLike,
    *,
    x0: float,
    y0: float,
    passes: int = 2,
    level_masks: str = EVERY_OTHER_SEGMENT,
    far_sky: Callable[[Ellipse], ReferenceSky] | None = None,
    keep_first_ellipse: bool = False,
    target_sources: bool = True,
    psf_fwhm: float | None = None,
) -> Release:
    """Test every segment but the target against the light of the target.

    The first pass measures the ellipse of the target segment and the light
    level without the segments that ``level_masks`` names, and tests every
    other segment against the level and the local excess of that level
    (:func:`local_excess`, with the noise and ``n_sigma`` of the detection).
    The second pass measures the ellipse and the light level again and tests
    every other segment again; its result is final. Its ellipse is that of
    the target segment together with the released segments of its own
    detection, and its level leaves out only the segments that the first pass
    kept, besides the excluded pixels.

    With ``keep_first_ellipse``, the second pass instead keeps the first
    ellipse, and so the far sky of the first pass, and its level leaves out
    the masks of the first pass and the segments that the first pass kept
    (:data:`FIRST_PASS_MASKS_AND_KEPT`), so that the light of a source kept
    inside the detection of the target does not lift the level about it.
    When the first pass keeps no segment that its level did not already leave
    out, the second pass repeats it exactly.

    With ``far_sky``, the level of each pass is the plane of the far sky of
    its ellipse beyond the radius of that far sky, the last complete annulus,
    and the local excess there is ``n_sigma * noise``.

    With ``target_sources``, the target segment is tested for compact sources
    with the level and the local excess of the last pass
    (:class:`TargetSources`); they do not change the kept and released
    segments. A target segment without any other segment makes no pass and
    records 0 passes, whatever ``passes`` asks; its target sources come from a
    level and a local excess measured on its own ellipse, which leave out the
    excluded pixels, with the far sky as in a pass.

    Parameters
    ----------
    detection : Detection
        The sources of the image, with the smoothed image, its noise, its
        threshold and the map before the deblending.
    target_label : int
        The label of the target segment.
    image : array-like
        The image whose moments give the ellipse.
    x0, y0 : float
        The target position, in pixels of the arrays, the centre of the
        annuli (AD-055).
    passes : {1, 2}, default=2
        The number of passes.
    level_masks : str, default=EVERY_OTHER_SEGMENT
        What the level of the first pass leaves out besides the excluded
        pixels: :data:`EVERY_OTHER_SEGMENT`, as in 0.6, or
        :data:`OTHER_DETECTIONS`.
    far_sky : callable, optional
        A function that returns the far sky of an ellipse, a
        :class:`~baymorph.preparation.profile.ReferenceSky` whose radius is
        the outer edge of the last complete annulus and whose plane is given
        about the centre of the ellipse, in the units of ``image``. A plane
        is unchanged by the smoothing of the detection, up to its edges, so
        the level beyond that radius is the plane less that of the
        detection.
    keep_first_ellipse : bool, default=False
        With two passes, whether the second pass keeps the first ellipse and
        its far sky and leaves out of its level the masks of the first pass
        and the segments that the first pass kept, instead of measuring the
        ellipse again on the target segment with its released siblings and
        leaving out only the kept segments.
    target_sources : bool, default=True
        Whether to find the compact sources inside the target segment.
    psf_fwhm : float, optional
        The FWHM of the PSF in pixels, when the header gives a usable one;
        it sets the width of a point source in the smoothed image (see
        :class:`TargetSources`).

    Returns
    -------
    Release
        The kept and released segments, the footprints, the ellipse, the
        profile of the local excess and the target sources.

    Raises
    ------
    ValueError
        If ``passes`` is not 1 or 2, ``level_masks`` is not one of
        :data:`LEVEL_MASKS`, ``keep_first_ellipse`` is not a bool or is asked
        with one pass, ``target_sources`` is not a bool, ``psf_fwhm`` is not
        None or a finite positive number, the target label is not a segment,
        or the image does not have the shape of the detection.
    """
    if passes not in (1, 2) or isinstance(passes, bool):
        raise ValueError(f"The release makes 1 or 2 passes; got {passes!r}.")

    if level_masks not in LEVEL_MASKS:
        raise ValueError(
            f"The light level of the first pass leaves out one of {LEVEL_MASKS}; "
            f"got {level_masks!r}."
        )

    if not isinstance(keep_first_ellipse, bool):
        raise ValueError(
            f"keep_first_ellipse must be True or False; got {keep_first_ellipse!r}."
        )

    if keep_first_ellipse and passes != 2:
        raise ValueError(
            "keep_first_ellipse keeps the ellipse of the first pass in the second "
            f"pass, so it needs 2 passes; got passes={passes!r}."
        )

    if not isinstance(target_sources, bool):
        raise ValueError(
            f"target_sources must be True or False; got {target_sources!r}."
        )

    if psf_fwhm is not None and (
        isinstance(psf_fwhm, bool)
        or not isinstance(psf_fwhm, Real)
        or not math.isfinite(psf_fwhm)
        or psf_fwhm <= 0.0
    ):
        raise ValueError(
            f"psf_fwhm must be None or a finite positive number of pixels; got "
            f"{psf_fwhm!r}."
        )

    data = np.asarray(image, dtype=float)
    labels = detection.labels

    if data.shape != labels.shape:
        raise ValueError(
            f"The image has the shape {data.shape}, the detection {labels.shape}."
        )

    target = labels == int(target_label)

    if not np.any(target):
        raise ValueError(f"Label {target_label} is not a segment of the detection.")

    n_pixels = int(detection.settings["n_pixels"])
    n_sigma = float(detection.settings["n_sigma"])
    noise = float(detection.noise)
    excess = float(detection.threshold)
    others = np.unique(labels[(labels > 0) & ~target]).astype(np.int64)
    parent = int(detection.parents[target][0])
    detected = detection.parents == parent
    siblings = np.unique(labels[detected & (labels > 0) & ~target]).astype(np.int64)
    ellipse = ellipse_of_segment(data, target, x0=x0, y0=y0)
    first_ellipse = ellipse

    def measured(
        masked: NDArray[np.bool_], annuli: Ellipse, sky: Any, sky_radius: Any
    ) -> tuple[NDArray[np.float64], LocalExcess]:
        """Return the level of a pass and its local excess."""
        level = light_level(
            detection.smoothed, annuli, masked, sky=sky, sky_radius=sky_radius
        )
        local = local_excess(
            detection.smoothed,
            level,
            masked,
            annuli,
            noise=noise,
            n_sigma=n_sigma,
            sky_radius=sky_radius,
        )

        return level, local

    def found(level: NDArray[np.float64], local: LocalExcess) -> TargetSources | None:
        """Return the target sources of the last level, when asked."""
        if not target_sources:
            return None

        return _target_sources(
            detection.smoothed,
            level,
            local.values,
            target,
            detection.excluded,
            x0=float(x0),
            y0=float(y0),
            n_pixels=n_pixels,
            psf_fwhm=None if psf_fwhm is None else float(psf_fwhm),
        )

    if others.size == 0:
        # No other segment: no pass is made, and the level of the target
        # sources leaves out only the excluded pixels.
        masked = np.array(detection.excluded, dtype=bool)
        sky, sky_radius = _sky_of(far_sky, ellipse, detection)
        level, local = measured(masked, ellipse, sky, sky_radius)
        footprint = np.zeros(labels.shape, dtype=bool)
        footprint.flags.writeable = False
        masked.flags.writeable = False

        return Release(
            target=int(target_label),
            kept=(),
            released=(),
            footprint=footprint,
            ellipse=ellipse,
            first_released=(),
            siblings=(),
            passes=0,
            excess=excess,
            n_pixels=n_pixels,
            level_masks=level_masks,
            sky_radius=sky_radius,
            first_ellipse=first_ellipse,
            level_mask=masked,
            sky_plane=(
                None if sky is None else (float(sky[0]), float(sky[1]), float(sky[2]))
            ),
            kept_first_ellipse=False,
            excess_profile=local.as_dict(),
            target_sources=found(level, local),
        )

    if level_masks == EVERY_OTHER_SEGMENT:
        masked = ((labels > 0) & ~target) | detection.excluded
    else:
        masked = ((labels > 0) & (detection.parents != parent)) | detection.excluded

    sky, sky_radius = _sky_of(far_sky, ellipse, detection)
    level, local = measured(masked, ellipse, sky, sky_radius)
    holds, footprint = segments_above_level(
        detection.smoothed,
        labels,
        others,
        level=level,
        excess=local.values,
        n_pixels=n_pixels,
    )
    first_kept = others[holds]
    first_released = others[~holds]
    adds: tuple[int, ...] = ()

    if passes == 2:
        first_masks = masked

        if keep_first_ellipse:
            # The ellipse, and so the far sky, stay those of the first pass.
            leaves_out = first_kept
            masked = first_masks | np.isin(labels, leaves_out)
        else:
            body = target | np.isin(labels, np.intersect1d(siblings, first_released))
            ellipse = ellipse_of_segment(data, body, x0=x0, y0=y0)
            leaves_out = first_kept
            masked = np.isin(labels, first_kept) | detection.excluded

        adds = _left_in(labels, leaves_out, first_masks)

        if not keep_first_ellipse:
            sky, sky_radius = _sky_of(far_sky, ellipse, detection)

        level, local = measured(masked, ellipse, sky, sky_radius)
        holds, footprint = segments_above_level(
            detection.smoothed,
            labels,
            others,
            level=level,
            excess=local.values,
            n_pixels=n_pixels,
        )

    footprint.flags.writeable = False
    masked.flags.writeable = False

    return Release(
        target=int(target_label),
        kept=tuple(int(number) for number in others[holds]),
        released=tuple(int(number) for number in others[~holds]),
        footprint=footprint,
        ellipse=ellipse,
        first_released=tuple(int(number) for number in first_released),
        siblings=tuple(int(number) for number in siblings),
        passes=passes,
        excess=excess,
        n_pixels=n_pixels,
        level_masks=level_masks,
        sky_radius=sky_radius,
        first_ellipse=first_ellipse,
        first_kept=tuple(int(number) for number in first_kept),
        second_level_adds=adds,
        level_mask=masked,
        sky_plane=(
            None if sky is None else (float(sky[0]), float(sky[1]), float(sky[2]))
        ),
        kept_first_ellipse=keep_first_ellipse,
        excess_profile=local.as_dict(),
        target_sources=found(level, local),
    )


def _left_in(
    labels: NDArray[np.integer],
    numbers: NDArray[np.int64],
    masked: NDArray[np.bool_],
) -> tuple[int, ...]:
    """Return the labels of ``numbers`` whose pixels ``masked`` leaves in."""
    if numbers.size == 0:
        return ()

    free = np.unique(labels[~masked & np.isin(labels, numbers)])

    return tuple(int(number) for number in free)


def _sky_of(
    far_sky: Callable[[Ellipse], ReferenceSky] | None,
    ellipse: Ellipse,
    detection: Detection,
) -> tuple[tuple[float, float, float] | None, float | None]:
    """Return the plane of the far sky of an ellipse in the units of the
    smoothed image, about the centre of the ellipse, and its radius."""
    if far_sky is None:
        return None, None

    reference = far_sky(ellipse)

    if not isinstance(reference, ReferenceSky):
        raise TypeError(
            "far_sky returns the ReferenceSky of an ellipse, not "
            f"{type(reference).__name__}."
        )

    height, width = detection.labels.shape
    level, gradient_x, gradient_y = detection.plane
    # The plane of the detection is given about the centre of the image.
    at_centre = (
        level
        + gradient_x * (ellipse.x0 - (width - 1) / 2.0)
        + gradient_y * (ellipse.y0 - (height - 1) / 2.0)
    )
    sky = (
        reference.plane[0] - at_centre,
        reference.plane[1] - gradient_x,
        reference.plane[2] - gradient_y,
    )

    return sky, float(reference.radius)


__all__ = [
    "BRIGHT_EXCESS_FACTOR",
    "COMPACT_AREA_FACTOR",
    "CONNECTIVITY",
    "EVERY_OTHER_SEGMENT",
    "EXCESS_BIN_PIXELS",
    "FIRST_PASS_MASKS_AND_KEPT",
    "INSIDE_R_IN",
    "LEVEL_MASKS",
    "NOT_A_LOCAL_MAXIMUM",
    "NOT_COMPACT_NOR_BRIGHT",
    "NO_PASS_MADE",
    "OTHER_DETECTIONS",
    "R_IN_WIDTHS",
    "TARGET_SOURCE_GROWTH_WIDTHS",
    "TARGET_SOURCE_REASONS",
    "WIDTH_FROM_HEADER",
    "WIDTH_FROM_IMAGE",
    "WIDTH_FROM_SMOOTHING",
    "LocalExcess",
    "Release",
    "TargetSources",
    "light_level",
    "local_excess",
    "release_segments",
    "segments_above_level",
]
