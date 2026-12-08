"""Where the sky begins: the light of the galaxy against a far sky (D1).

The sky begins where the light of the galaxy falls below a declared fraction
of the sky scale ``s``. This module measures that light and that radius:

- the annuli are ellipses about the target position, with the axis ratio and
  the position angle of the target segment;
- an annulus counts only when it is complete: at least
  :data:`COMPLETE_FRACTION` of its pixels on an unbounded grid lie in the
  image and hold data, so the cut corners of an image and the areas without
  data of a mosaic never enter the profile. An area without data that the
  data enclose, one whose pixels, connected along their edges, touch no
  border of the array, such as the zeroed core of a saturated star, counts
  as masked instead of outside the image, as long as it takes at most
  :data:`ENCLOSED_NO_DATA_SHARE` of the annulus; beyond that share the
  annulus is incomplete. An area that touches the border, such as a chip gap
  that crosses the galaxy, stays outside the image;
- the reference sky is a plane fitted with sigma clipping to the pixels far
  from the galaxy, beyond a radius, with every source masked; its level
  carries an error from the scatter among angular sectors, which holds the
  large-scale field of the sky, and its inner half must not be brighter than
  its outer half beyond their errors and a floor of the sky scale;
- the profile is the clipped mean of each annulus less the reference plane,
  in units of the scale of the reference sky;
- the radius at which the profile falls below a fraction ``f`` is where the
  non-increasing least-squares fit of the profile crosses ``f``; the fit
  weights each annulus by the inverse square of its error
  (:func:`fit_errors`): by default its sector error, or the median of the
  others where it has none; under the calibrated rule, at least the error of
  a mean of its pixels, with the error per pixel calibrated on the sector
  errors of the annuli nearest in radius.

Under a large-scale field of the sky, galaxy light left on the reference sky
at the level of the field is invisible to every check on the reference sky
itself; the products that use it record this limitation.

Every position is in pixels of the array the functions receive, ``x`` along
the columns; the centre of the pixel ``[j, i]`` is ``(i, j)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import distance_transform_edt, label

from baymorph.stats.robust import rounding_tolerance, truncated_gaussian_sigma

COMPLETE_FRACTION = 0.98
"""Smallest fraction of the pixels of an annulus on an unbounded grid that
must lie in the image for the annulus to count."""

ENCLOSED_NO_DATA_SHARE = 0.25
"""Largest share of the pixels of an annulus on an unbounded grid that areas
without data enclosed by data may take for the annulus to count: up to it
they count as masked, beyond it the annulus is incomplete. A zeroed core of a
saturated star stays well inside it: for an axis ratio of 0.85, a compact
core of 270 pixels whose centre lies 50 to 300 pixels from the centre along
an axis takes at most 7 % to 1 % of the annuli it crosses, and one of 1168
pixels 16 % to 2 % (computed on the annuli of :func:`annulus_edges`)."""

LINEAR_BINS_UNTIL = 50
"""Radius, in pixels, up to which the annuli are 1 pixel wide."""

BIN_GROWTH = 1.02
"""Ratio of the outer to the inner radius of an annulus beyond
:data:`LINEAR_BINS_UNTIL`."""

CLIP_SIGMA = 3.0
"""Clipping, in standard deviations, of the means of the profile and of the
fit of the reference plane."""

CLIP_ITERATIONS = 10
"""Largest number of clipping passes."""

SECTORS = 8
"""Number of angular sectors that give the errors of the profile and of the
reference sky."""

MINIMUM_SECTOR_PIXELS = 3
"""Smallest number of pixels of a sector of the profile that enters the error
of its annulus, by default: the floor of the profile used under the
median-weight rule (:data:`MEDIAN_WEIGHT`). The calibrated rule is used with
:data:`CALIBRATED_SECTOR_PIXELS`; the reference sky has its own floor,
:data:`FAR_SKY_SECTOR_PIXELS`."""

CALIBRATED_SECTOR_PIXELS = 10
"""Smallest number of pixels of a sector of the profile that enters the error
of its annulus under the calibrated rule (:data:`CALIBRATED_ERROR`). The
scatter of the sector means weighs every sector alike, so sectors of a few
pixels make it noisy. The value is a choice, not derived; it matters little,
because under that rule every annulus also takes at least its calibrated
pixel error."""

FAR_SKY_SECTOR_PIXELS = 3
"""Smallest number of pixels of a sector of the reference sky that enters the
error of its level and the comparison of its halves."""

MINIMUM_REFERENCE_PIXELS = 10_000
"""Smallest number of pixels of a reference sky."""

AGREEMENT_SIGMA = 3.0
"""Largest difference, in combined errors, between the inner and the outer
halves of the reference sky."""

FAR_SKY_FLOOR = 0.05
"""Smallest difference, in sky scales, by which the inner half of the
reference sky must be brighter than the outer half, beside its significance
(:data:`AGREEMENT_SIGMA`), for the light of the galaxy to count as reaching
it. Where the light of the galaxy falls across the far sky at least as
steeply as the radius to the power -2.5, as a Sérsic profile with n up to 10
does there, a difference below it leaves at most about three times the floor
of that light in the plane; an envelope that falls more slowly leaves more.
The significance alone, on a large far sky, flags differences of a few
hundredths of the sky scale as often as not."""

SECTOR_HALF_SHARE = 0.1
"""Smallest share of the pixels of a sector of the reference sky that each of
its halves, inner and outer, must hold for the sector to enter the comparison
of the two halves. A sector whose outer half holds a few pixels against
thousands in its inner one, as a nearly round ellipse can leave at the edge
of an image, gives a noisy difference that would weigh as much as any other."""

MEDIAN_WEIGHT = "the median weight"
"""The rule of the weights of the non-increasing fit by which an annulus
without a sector error takes the median of the sector errors of the others
(:func:`fit_errors`); the default of the functions of this module."""

CALIBRATED_ERROR = "the calibrated pixel error"
"""The rule of the weights of the non-increasing fit by which every annulus
takes at least the error of a mean of its pixels, with the error per pixel
calibrated on the sector errors of the annuli nearest in radius
(:func:`fit_errors`)."""

WEIGHT_RULES = (MEDIAN_WEIGHT, CALIBRATED_ERROR)
"""The rules of the weights of the non-increasing fit."""

CALIBRATION_ANNULI = 10
"""Number of annuli with a sector error, the nearest in radius, that calibrate
the error per pixel of an annulus under :data:`CALIBRATED_ERROR`; all of them
when fewer have one. The inflation of the variance of a mean by the
correlation of the noise grows with the width of the annulus, so the
calibration is local in radius."""


# --- The ellipse of the annuli ------------------------------------------------


@dataclass(frozen=True)
class Ellipse:
    """The centre, axis ratio and position angle of the annuli.

    Parameters
    ----------
    x0, y0 : float
        The centre, in pixels of the array.
    q : float
        The axis ratio, ``0 < q <= 1``.
    theta : float
        The position angle of the major axis, in radians, counter-clockwise
        from the ``x`` axis.
    """

    x0: float
    y0: float
    q: float
    theta: float

    def __post_init__(self) -> None:
        """Refuse an ellipse that is not valid."""
        values = (self.x0, self.y0, self.q, self.theta)

        if not all(math.isfinite(value) for value in values):
            raise ValueError("The centre and the shape of an ellipse are finite.")

        if not 0.0 < self.q <= 1.0:
            raise ValueError(f"The axis ratio must lie in (0, 1]; got {self.q!r}.")

    def coordinates(
        self, shape: tuple[int, int]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the radius and the angle of every pixel of an array.

        The radius is the semi-major axis of the ellipse through the pixel;
        the angle, in ``(-pi, pi]``, is measured in the frame in which the
        ellipse is a circle.
        """
        rows, columns = np.indices(shape, dtype=float)
        dx = columns - self.x0
        dy = rows - self.y0
        cosine, sine = math.cos(self.theta), math.sin(self.theta)
        along = dx * cosine + dy * sine
        across = (-dx * sine + dy * cosine) / self.q

        return np.hypot(along, across), np.arctan2(across, along)

    def half_extent(self, radius: float) -> tuple[float, float]:
        """Return the half-widths along ``x`` and ``y`` of the ellipse of a
        semi-major axis."""
        cosine, sine = math.cos(self.theta), math.sin(self.theta)

        return (
            radius * math.sqrt(cosine**2 + (self.q * sine) ** 2),
            radius * math.sqrt(sine**2 + (self.q * cosine) ** 2),
        )

    def inscribed_radius(self, shape: tuple[int, int]) -> float:
        """Return the largest semi-major axis whose ellipse lies in an array."""
        height, width = shape
        unit_x, unit_y = self.half_extent(1.0)

        return max(
            min(
                (self.x0 + 0.5) / unit_x,
                (width - 0.5 - self.x0) / unit_x,
                (self.y0 + 0.5) / unit_y,
                (height - 0.5 - self.y0) / unit_y,
            ),
            0.0,
        )


def ellipse_of_segment(
    image: ArrayLike, segment: ArrayLike, *, x0: float, y0: float
) -> Ellipse:
    """Return the ellipse of a segment about a given centre.

    The axis ratio and the position angle come from the second moments of the
    segment about ``(x0, y0)``, weighted by the light above the median of the
    segment, as in 0.6; without such light, from the moments of the segment
    alone.

    Parameters
    ----------
    image : array-like
        The image.
    segment : array-like of bool
        The pixels of the segment.
    x0, y0 : float
        The centre, the target position in pixels of the array (AD-055).

    Returns
    -------
    Ellipse
        The ellipse about ``(x0, y0)``.

    Raises
    ------
    ValueError
        If the segment holds fewer than three finite pixels.
    """
    data = np.asarray(image, dtype=float)
    pixels = np.asarray(segment, dtype=bool) & np.isfinite(data)
    rows, columns = np.nonzero(pixels)

    if rows.size < 3:
        raise ValueError("The ellipse of a segment needs at least three pixels.")

    values = data[rows, columns]
    weights = np.clip(values - np.median(values), 0.0, None)

    if not np.sum(weights) > 0.0:
        weights = np.ones_like(values)

    dx = columns - float(x0)
    dy = rows - float(y0)
    total = float(np.sum(weights))
    xx = float(np.sum(weights * dx * dx)) / total
    yy = float(np.sum(weights * dy * dy)) / total
    xy = float(np.sum(weights * dx * dy)) / total
    eigenvalues, eigenvectors = np.linalg.eigh(np.array([[xx, xy], [xy, yy]]))
    major, minor = float(eigenvalues[1]), float(eigenvalues[0])

    if major <= 0.0:
        return Ellipse(x0=float(x0), y0=float(y0), q=1.0, theta=0.0)

    q = float(np.clip(math.sqrt(max(minor, 0.0) / major), 1.0e-3, 1.0))
    axis = eigenvectors[:, 1]

    return Ellipse(
        x0=float(x0), y0=float(y0), q=q, theta=float(math.atan2(axis[1], axis[0]))
    )


# --- The annuli and the profile ----------------------------------------------


def annulus_edges(maximum: float) -> NDArray[np.float64]:
    """Return the edges of the annuli out to at least ``maximum`` pixels.

    The annuli are 1 pixel wide out to :data:`LINEAR_BINS_UNTIL` pixels and
    then grow by :data:`BIN_GROWTH` in radius.
    """
    edges = [float(value) for value in range(LINEAR_BINS_UNTIL + 1)]

    while edges[-1] < maximum:
        edges.append(edges[-1] * BIN_GROWTH)

    return np.asarray(edges)


@dataclass(frozen=True, eq=False)
class Profile:
    """The light of each annulus, less the reference plane.

    Parameters
    ----------
    inner, outer : ndarray
        The edges of the annuli, in pixels.
    value : ndarray
        The clipped mean of each annulus less the reference plane, in the
        units of the image; NaN where no pixel is used.
    error : ndarray
        Its error, from the scatter of the means of the angular sectors that
        hold at least ``sector_pixels`` pixels; NaN where fewer than four
        sectors do.
    used : ndarray of int
        The pixels each mean uses, after the masks and the clipping.
    in_image, unbounded : ndarray of int
        The pixels of each annulus in the image that hold data, and on an
        unbounded grid.
    complete : ndarray of bool
        The annuli that count: complete, and inside every incomplete one. An
        annulus is complete when its pixels that hold data and its pixels
        without data in enclosed areas (``enclosed``) make at least
        :data:`COMPLETE_FRACTION` of its unbounded count, and the enclosed
        ones at most :data:`ENCLOSED_NO_DATA_SHARE` of it.
    scatter : ndarray or None, default=None
        The standard deviation (``ddof=0``) of the pixels each mean uses,
        after the masks and the clipping, in the units of the image; NaN where
        no pixel is used. None when the profile was built without it.
    sector_pixels : int, default=MINIMUM_SECTOR_PIXELS
        The smallest number of pixels of a sector that entered the errors.
    enclosed : ndarray of int or None, default=None
        The pixels of each annulus without data in areas that the data
        enclose (:func:`enclosed_no_data`), which the completeness counts as
        masked; they are not among ``in_image``. None when the profile was
        built without it.
    """

    inner: NDArray[np.float64] = field(repr=False)
    outer: NDArray[np.float64] = field(repr=False)
    value: NDArray[np.float64] = field(repr=False)
    error: NDArray[np.float64] = field(repr=False)
    used: NDArray[np.int64] = field(repr=False)
    in_image: NDArray[np.int64] = field(repr=False)
    unbounded: NDArray[np.int64] = field(repr=False)
    complete: NDArray[np.bool_] = field(repr=False)
    scatter: NDArray[np.float64] | None = field(default=None, repr=False)
    sector_pixels: int = MINIMUM_SECTOR_PIXELS
    enclosed: NDArray[np.int64] | None = field(default=None, repr=False)

    @property
    def complete_radius(self) -> float:
        """float : The outer edge of the last annulus that counts."""
        indices = np.flatnonzero(self.complete)

        return 0.0 if indices.size == 0 else float(self.outer[indices[-1]])


def elliptical_profile(
    image: ArrayLike,
    masked: ArrayLike,
    ellipse: Ellipse,
    *,
    plane: tuple[float, float, float] = (0.0, 0.0, 0.0),
    no_data: ArrayLike | None = None,
    sector_pixels: int = MINIMUM_SECTOR_PIXELS,
) -> Profile:
    """Return the profile of an image on complete elliptical annuli.

    Parameters
    ----------
    image : array-like
        The image.
    masked : array-like of bool
        Pixels left out of the means, ``True`` = excluded; non-finite pixels
        must be among them, or among ``no_data``.
    ellipse : Ellipse
        The annuli.
    plane : tuple of float, default=(0, 0, 0)
        The reference plane ``(level, gradient_x, gradient_y)`` about the
        centre of the ellipse, subtracted from every pixel.
    no_data : array-like of bool, optional
        Pixels without data. They are left out of the means. When the
        completeness of an annulus is measured, an area without data that
        touches a border of the array counts as outside the image, so an
        annulus that crosses it stops the profile as an edge of the image
        does; an area that the data enclose (:func:`enclosed_no_data`) counts
        as masked, up to :data:`ENCLOSED_NO_DATA_SHARE` of the annulus,
        beyond which the annulus is incomplete.
    sector_pixels : int, default=MINIMUM_SECTOR_PIXELS
        The smallest number of pixels of a sector that enters the error of an
        annulus. The calibrated rule of :func:`fit_errors` is used with
        :data:`CALIBRATED_SECTOR_PIXELS`.

    Returns
    -------
    Profile
        The profile out to the last annulus that holds pixels of the image.

    Raises
    ------
    ValueError
        If ``sector_pixels`` is not a positive integer, the mask or the pixels
        without data do not have the shape of the image, or a pixel left in
        the means is not finite.
    """
    if (
        isinstance(sector_pixels, bool)
        or not isinstance(sector_pixels, Integral)
        or sector_pixels < 1
    ):
        raise ValueError(
            "The smallest number of pixels of a sector is a positive integer; "
            f"got {sector_pixels!r}."
        )

    data = np.asarray(image, dtype=float)
    out = np.asarray(masked, dtype=bool)

    if out.shape != data.shape:
        raise ValueError("The mask of a profile has the shape of the image.")

    missing = _no_data(no_data, data.shape)
    out = out | missing

    if np.any(~out & ~np.isfinite(data)):
        raise ValueError("A profile reads only finite pixels.")

    radius, angle = ellipse.coordinates(data.shape)
    edges, index, in_image, enclosed, unbounded, complete = _completeness(
        ellipse, radius, missing
    )
    count = edges.size - 1
    inside = index < count
    level, gradient_x, gradient_y = plane
    rows, columns = np.nonzero(inside & ~out & complete[np.minimum(index, count - 1)])
    values = (
        data[rows, columns]
        - level
        - gradient_x * (columns - ellipse.x0)
        - gradient_y * (rows - ellipse.y0)
    )
    bins = index[rows, columns]
    sectors = _sector(angle[rows, columns])
    value = np.full(count, np.nan)
    error = np.full(count, np.nan)
    scatter = np.full(count, np.nan)
    used = np.zeros(count, dtype=np.int64)
    order = np.argsort(bins, kind="stable")
    starts = np.searchsorted(bins[order], np.arange(count + 1))

    for number in range(count):
        members = order[starts[number] : starts[number + 1]]

        if members.size == 0:
            continue

        keep = _clipped(values[members])
        kept = values[members][keep]
        value[number] = float(np.mean(kept))
        scatter[number] = float(np.std(kept))
        used[number] = int(kept.size)
        error[number] = _sector_error(kept, sectors[members][keep], sector_pixels)

    return Profile(
        inner=edges[:-1].copy(),
        outer=edges[1:].copy(),
        value=value,
        error=error,
        used=used,
        in_image=in_image.astype(np.int64),
        unbounded=unbounded.astype(np.int64),
        complete=complete,
        scatter=scatter,
        sector_pixels=int(sector_pixels),
        enclosed=enclosed.astype(np.int64),
    )


def complete_radius(
    shape: tuple[int, int], ellipse: Ellipse, *, no_data: ArrayLike | None = None
) -> float:
    """Return the outer edge of the last complete annulus of an array.

    Parameters
    ----------
    shape : tuple of int
        The shape of the array, ``(ny, nx)``.
    ellipse : Ellipse
        The annuli.
    no_data : array-like of bool, optional
        Pixels without data. An area of them that touches a border of the
        array counts as outside the array; an area that the data enclose
        counts as masked, up to :data:`ENCLOSED_NO_DATA_SHARE` of an annulus,
        as in :func:`elliptical_profile`.

    Returns
    -------
    float
        The radius within which every annulus is complete; 0 when none is.
    """
    radius, _ = ellipse.coordinates(shape)
    edges, _, _, _, _, complete = _completeness(
        ellipse, radius, _no_data(no_data, tuple(shape))
    )
    counted = np.flatnonzero(complete)

    return 0.0 if counted.size == 0 else float(edges[counted[-1] + 1])


def _no_data(value: ArrayLike | None, shape: tuple[int, int]) -> NDArray[np.bool_]:
    """Return the validated pixels without data, none by default."""
    if value is None:
        return np.zeros(shape, dtype=bool)

    missing = np.asarray(value, dtype=bool)

    if missing.shape != tuple(shape):
        raise ValueError(
            f"The pixels without data have the shape {missing.shape}, the image "
            f"{tuple(shape)}."
        )

    return missing


def enclosed_no_data(no_data: ArrayLike) -> NDArray[np.bool_]:
    """Return the pixels without data of the areas that the data enclose.

    An area without data is a component of the pixels without data connected
    along their edges. It is enclosed when none of its pixels lies on a
    border of the array: the zeroed core of a saturated star inside the
    image, not a chip gap or the unexposed edge of a mosaic that reaches the
    border. The completeness of the annuli counts the enclosed pixels as
    masked, up to :data:`ENCLOSED_NO_DATA_SHARE` of an annulus, and the other
    pixels without data as outside the image. In the cutout stage the array
    is the working region.

    Parameters
    ----------
    no_data : array-like of bool
        The pixels without data of a two-dimensional array.

    Returns
    -------
    ndarray of bool
        The pixels without data whose area touches no border of the array.

    Raises
    ------
    ValueError
        If ``no_data`` is not two-dimensional.
    """
    missing = np.asarray(no_data, dtype=bool)

    if missing.ndim != 2:
        raise ValueError(
            "The pixels without data form a two-dimensional array; got "
            f"{missing.ndim} dimensions."
        )

    if not np.any(missing):
        return np.zeros(missing.shape, dtype=bool)

    # The default structure of scipy.ndimage.label in two dimensions connects
    # a pixel to its four edge neighbours.
    areas, count = label(missing)
    touching = np.zeros(count + 1, dtype=bool)

    for border in (areas[0, :], areas[-1, :], areas[:, 0], areas[:, -1]):
        touching[border] = True

    # Label 0 is the pixels that hold data.
    touching[0] = True

    return ~touching[areas]


def _completeness(
    ellipse: Ellipse, radius: NDArray[np.float64], no_data: NDArray[np.bool_]
) -> tuple:
    """Return the annuli of an array and which of them are complete.

    Returns the edges, the annulus of every pixel, the pixels of each annulus
    in the array that hold data, its pixels without data in enclosed areas
    (:func:`enclosed_no_data`), its pixels on an unbounded grid, and the
    annuli that count: complete, and inside every incomplete one. An annulus
    is complete when its pixels that hold data and its enclosed pixels make
    at least :data:`COMPLETE_FRACTION` of its unbounded count, and its
    enclosed pixels at most :data:`ENCLOSED_NO_DATA_SHARE` of it; the other
    pixels without data count as outside the array. An annulus that holds no
    pixel centre even on the unbounded grid, as the innermost annuli of a
    flat ellipse can, is neither complete nor incomplete: it does not count
    and does not end the annuli that count.
    """
    reach = min(1.1 * ellipse.inscribed_radius(radius.shape) + 2.0, float(radius.max()))
    edges = annulus_edges(max(reach, 1.0))
    count = edges.size - 1
    index = np.searchsorted(edges, radius, side="right") - 1
    within = index < count
    held = index[within & ~no_data]
    in_image = np.bincount(held, minlength=count)[:count]
    surrounded = within & enclosed_no_data(no_data)
    enclosed = np.bincount(index[surrounded], minlength=count)[:count]
    unbounded = _unbounded_counts(ellipse, edges)
    empty = unbounded == 0
    passes = (enclosed <= ENCLOSED_NO_DATA_SHARE * unbounded) & (
        in_image + enclosed >= COMPLETE_FRACTION * unbounded
    )
    complete = ~empty & passes
    first_incomplete = np.flatnonzero(~empty & ~passes)

    if first_incomplete.size:
        complete[first_incomplete[0] :] = False

    return edges, index, in_image, enclosed, unbounded, complete


def _unbounded_counts(ellipse: Ellipse, edges: NDArray[np.float64]) -> NDArray:
    """Return the pixels of each annulus on an unbounded grid.

    The grid has its pixel centres on the integers, as the image, so the
    counts follow the same sub-pixel position of the centre.
    """
    half_x, half_y = ellipse.half_extent(float(edges[-1]))
    first_column = math.floor(ellipse.x0 - half_x) - 1
    first_row = math.floor(ellipse.y0 - half_y) - 1
    width = math.ceil(ellipse.x0 + half_x) + 2 - first_column
    height = math.ceil(ellipse.y0 + half_y) + 2 - first_row
    shifted = Ellipse(
        x0=ellipse.x0 - first_column,
        y0=ellipse.y0 - first_row,
        q=ellipse.q,
        theta=ellipse.theta,
    )
    radius, _ = shifted.coordinates((height, width))
    count = edges.size - 1
    index = np.searchsorted(edges, radius, side="right") - 1

    return np.bincount(index[index < count], minlength=count)[:count]


def _clipped(values: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Return the values kept by iterative clipping about the median."""
    keep = np.ones(values.size, dtype=bool)

    for _ in range(CLIP_ITERATIONS):
        kept = values[keep]

        if kept.size < 3:
            break

        scale = float(np.std(kept))

        if scale == 0.0:
            break

        updated = np.abs(values - float(np.median(kept))) < CLIP_SIGMA * scale

        if np.array_equal(updated, keep) or np.count_nonzero(updated) < 3:
            break

        keep = updated

    return keep


def _sector(angle: NDArray[np.float64]) -> NDArray[np.int64]:
    """Return the angular sector of each angle."""
    return np.minimum(
        ((angle + math.pi) / (2.0 * math.pi) * SECTORS).astype(np.int64), SECTORS - 1
    )


def _sector_error(
    values: NDArray[np.float64], sectors: NDArray[np.int64], minimum: int
) -> float:
    """Return the error of a mean from the scatter of its sector means.

    Only the sectors that hold at least ``minimum`` values enter; with fewer
    than four of them the error is NaN.
    """
    counts = np.bincount(sectors, minlength=SECTORS)
    sums = np.bincount(sectors, weights=values, minlength=SECTORS)
    held = counts >= minimum

    if np.count_nonzero(held) < 4:
        return math.nan

    means = sums[held] / counts[held]

    return float(np.std(means, ddof=1) / math.sqrt(means.size))


# --- The reference sky --------------------------------------------------------


@dataclass(frozen=True)
class ReferenceSky:
    """The sky far from the galaxy, against which its light is measured.

    Parameters
    ----------
    radius : float
        The radius beyond which the pixels belong to the reference sky.
    plane : tuple of float
        The plane ``(level, gradient_x, gradient_y)`` about the centre of the
        ellipse, in the units of the image.
    error : float
        The error of the level, from the scatter of the plane-subtracted
        means of the angular sectors that hold at least
        :data:`FAR_SKY_SECTOR_PIXELS` pixels.
    scale : float
        The scale of the sky about the plane, corrected for the clipping; 0.0
        when the standard deviation of the kept residuals does not exceed the
        tolerance for the rounding of the fit
        (:func:`baymorph.stats.robust.rounding_tolerance`), as for a sky
        without noise, whose rounding is never clipped.
    pixels : int
        The pixels of the fit, after the masks.
    inner_minus_outer : float
        The plane-subtracted mean of the inner half of the pixels, split by
        radius, less that of the outer half.
    inner_outer_error : float
        Its error, from the sectors.
    compared_sectors : int, default=0
        The sectors whose halves entered the comparison; 0 when not counted.
    """

    radius: float
    plane: tuple[float, float, float]
    error: float
    scale: float
    pixels: int
    inner_minus_outer: float
    inner_outer_error: float
    compared_sectors: int = 0

    @property
    def consistent(self) -> bool:
        """bool : Whether the two halves agree within :data:`AGREEMENT_SIGMA`."""
        return bool(
            math.isfinite(self.inner_outer_error)
            and abs(self.inner_minus_outer) <= AGREEMENT_SIGMA * self.inner_outer_error
        )

    @property
    def difference_in_scales(self) -> float:
        """float : The difference of the two halves in sky scales; NaN when
        either is not finite or the scale is not positive."""
        if not (
            math.isfinite(self.inner_minus_outer)
            and math.isfinite(self.scale)
            and self.scale > 0.0
        ):
            return math.nan

        return self.inner_minus_outer / self.scale

    @property
    def inner_half_brighter(self) -> bool:
        """bool : Whether the inner half is brighter than the outer half by
        more than :data:`AGREEMENT_SIGMA` combined errors and by more than
        :data:`FAR_SKY_FLOOR` sky scales: the light of the galaxy reaches the
        reference sky."""
        difference = self.difference_in_scales

        return bool(
            not self.consistent
            and math.isfinite(difference)
            and difference > FAR_SKY_FLOOR
        )

    def as_dict(self) -> dict[str, Any]:
        """Return the reference sky for a record."""
        return {
            "radius": self.radius,
            "plane": list(self.plane),
            "error": self.error,
            "scale": self.scale,
            "pixels": self.pixels,
            "inner_minus_outer": self.inner_minus_outer,
            "inner_outer_error": self.inner_outer_error,
            "consistent": self.consistent,
            "compared_sectors": self.compared_sectors,
            "difference_in_sky_scales": self.difference_in_scales,
            "floor_in_sky_scales": FAR_SKY_FLOOR,
            "inner_half_brighter": self.inner_half_brighter,
        }


def reference_sky(
    image: ArrayLike,
    masked: ArrayLike,
    ellipse: Ellipse,
    *,
    radius: float,
    half_share: float = 0.0,
) -> ReferenceSky:
    """Fit the reference sky beyond a radius.

    Parameters
    ----------
    image : array-like
        The image.
    masked : array-like of bool
        Pixels left out, ``True`` = excluded: every source with its growth,
        the target's included, and the pixels without data.
    ellipse : Ellipse
        The ellipse whose radius selects the pixels.
    radius : float
        The pixels at this radius and beyond belong to the reference sky.
    half_share : float, default=0.0
        A sector enters the comparison of the inner and outer halves only
        when each of its halves holds at least this share of its pixels, and
        at least :data:`FAR_SKY_SECTOR_PIXELS`; the cutout stage uses
        :data:`SECTOR_HALF_SHARE`. With 0 every sector with enough pixels
        enters, as in version 1 of the stage.

    Returns
    -------
    ReferenceSky
        The plane, its error and its checks.

    Raises
    ------
    ValueError
        If fewer than :data:`MINIMUM_REFERENCE_PIXELS` pixels are left, or
        ``half_share`` does not lie in [0, 0.5].
    """
    if (
        isinstance(half_share, bool)
        or not isinstance(half_share, Real)
        or not 0.0 <= half_share <= 0.5
    ):
        raise ValueError(
            f"The share of each half of a sector lies in [0, 0.5]; got {half_share!r}."
        )

    data = np.asarray(image, dtype=float)
    out = np.asarray(masked, dtype=bool)
    radii, angle = ellipse.coordinates(data.shape)
    rows, columns = np.nonzero((radii >= float(radius)) & ~out)

    if rows.size < MINIMUM_REFERENCE_PIXELS:
        raise ValueError(
            f"The reference sky beyond a radius of {radius:.0f} pixels holds "
            f"{rows.size} unmasked pixels, fewer than {MINIMUM_REFERENCE_PIXELS}."
        )

    values = data[rows, columns]
    dx = columns - ellipse.x0
    dy = rows - ellipse.y0
    design = np.column_stack([np.ones(values.size), dx, dy])
    keep = np.ones(values.size, dtype=bool)
    threshold = math.inf
    coefficients = np.zeros(3)

    for _ in range(CLIP_ITERATIONS):
        coefficients, *_ = np.linalg.lstsq(design[keep], values[keep], rcond=None)
        residual = values - design @ coefficients
        scale = float(np.std(residual[keep]))

        if scale <= rounding_tolerance(values[keep]):
            # Only the rounding of the fit is left, which is not noise and is
            # never clipped.
            break

        updated = np.abs(residual) < CLIP_SIGMA * scale

        if np.array_equal(updated, keep) or np.count_nonzero(updated) < 3:
            break

        keep = updated
        threshold = CLIP_SIGMA * scale

    residual = values - design @ coefficients
    kept = residual[keep]
    # A sky without noise leaves its plane only the rounding of the fit, and
    # its scale is 0.
    scale = (
        0.0
        if float(np.std(kept)) <= rounding_tolerance(values[keep])
        else float(truncated_gaussian_sigma(kept, threshold, center=0.0))
    )
    sectors = _sector(angle[rows, columns])[keep]
    outer = radii[rows, columns][keep] >= float(np.median(radii[rows, columns][keep]))
    differences = []

    for sector in range(SECTORS):
        inner_part = kept[(sectors == sector) & ~outer]
        outer_part = kept[(sectors == sector) & outer]
        smallest = max(
            float(FAR_SKY_SECTOR_PIXELS),
            float(half_share) * (inner_part.size + outer_part.size),
        )

        if inner_part.size >= smallest and outer_part.size >= smallest:
            differences.append(float(np.mean(inner_part) - np.mean(outer_part)))

    if len(differences) >= 4:
        difference = float(np.mean(differences))
        difference_error = float(
            np.std(differences, ddof=1) / math.sqrt(len(differences))
        )
    else:
        difference, difference_error = math.nan, math.nan

    return ReferenceSky(
        radius=float(radius),
        plane=(float(coefficients[0]), float(coefficients[1]), float(coefficients[2])),
        error=_sector_error(kept, sectors, FAR_SKY_SECTOR_PIXELS),
        scale=scale,
        pixels=int(kept.size),
        inner_minus_outer=difference,
        inner_outer_error=difference_error,
        compared_sectors=len(differences),
    )


# --- The radius at which the sky begins --------------------------------------


def fit_errors(
    profile: Profile, excess: ArrayLike, *, weights: str = MEDIAN_WEIGHT
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Return the error each annulus takes in the non-increasing fit.

    The annuli that enter the fit are the complete annuli with a finite
    profile; each weighs the inverse square of its error, which follows one of
    the rules of :data:`WEIGHT_RULES`:

    - :data:`MEDIAN_WEIGHT`, the default: an annulus keeps its sector error
      when it is finite and positive; otherwise it takes the median of those
      errors, or 1 when no annulus has one.
    - :data:`CALIBRATED_ERROR`: the error per pixel is calibrated, for each
      annulus ``k``, on the :data:`CALIBRATION_ANNULI` annuli with a finite
      and positive sector error nearest to it in radius, all of them when
      fewer have one, ties going to the lower index. Its calibrated error is
      ``c_k = median_j(e_j sqrt(n_j)) / sqrt(n_k)``, where ``e_j`` is the
      sector error, ``n_j`` the pixels the mean uses and the radius of an
      annulus the middle of its edges. An annulus with a sector error takes
      the larger of the two: from four independent Gaussian sector means, a
      sector error falls below half the true error with probability 0.139
      (the chi-squared distribution with three degrees of freedom). The two
      are compared per pixel, ``e_k sqrt(n_k)`` against the median, so an
      annulus at the median keeps ``e_k`` exactly. An annulus without one
      takes ``c_k``. When no annulus has a sector error, each takes the
      white-noise error of its pixels, their scatter over ``sqrt(n_k)``,
      which ignores the correlation of the noise; an annulus whose
      white-noise error is not finite and positive takes the median of the
      others, and with none every annulus takes 1.

    Parameters
    ----------
    profile : Profile
        The profile, whose complete annuli are read.
    excess : array-like
        The profile in units of the sky scale, one value per annulus.
    weights : str, default=MEDIAN_WEIGHT
        The rule, one of :data:`WEIGHT_RULES`.

    Returns
    -------
    errors : ndarray
        The error of each annulus in the units of the image, as the errors of
        the profile, or 1 on every annulus when none is available; NaN on the
        annuli that do not enter the fit. Only their ratios weigh in the fit.
    record : dict
        How the errors were set, serializable as JSON; every count is a
        number of annuli. Both rules record ``rule``, ``annuli`` (those that
        enter the fit), ``with_sector_error`` (those of them with a finite and
        positive sector error) and ``sector_pixels`` (the floor of the
        sectors of the profile). :data:`MEDIAN_WEIGHT` adds
        ``median_weight``, the annuli that took the median.
        :data:`CALIBRATED_ERROR` adds ``calibration_annuli``
        (:data:`CALIBRATION_ANNULI`); ``calibrated``, the annuli without a
        sector error that took their calibrated error; ``raised_to_calibrated``,
        those whose error per pixel lay below the median of their window;
        ``white_noise`` and ``white_noise_median``, the annuli that took their
        white-noise error and those that took the median of the others; and
        ``equal_weights``, whether every annulus took 1.

    Raises
    ------
    ValueError
        If the rule is unknown or ``excess`` does not hold one value per
        annulus; under :data:`CALIBRATED_ERROR`, if an annulus that enters the
        fit uses no pixel, or if no annulus has a sector error and the profile
        holds no scatter.
    """
    if not isinstance(weights, str) or weights not in WEIGHT_RULES:
        raise ValueError(
            f"The weights of the fit follow one of the rules {WEIGHT_RULES}; got "
            f"{weights!r}."
        )

    values = np.asarray(excess, dtype=float)

    if values.shape != profile.value.shape:
        raise ValueError(
            f"The excess holds {values.size} values for {profile.value.size} annuli."
        )

    chosen = np.full(values.shape, np.nan)
    indices = _usable(profile, values)
    errors = profile.error[indices]
    finite = np.isfinite(errors) & (errors > 0.0)
    record: dict[str, Any] = {
        "rule": weights,
        "annuli": int(indices.size),
        "with_sector_error": int(np.count_nonzero(finite)),
    }

    if weights == MEDIAN_WEIGHT:
        typical = float(np.median(errors[finite])) if np.any(finite) else 1.0
        chosen[indices] = np.where(finite, errors, typical)
        record["median_weight"] = int(indices.size - np.count_nonzero(finite))
    else:
        chosen[indices], calibration = _calibrated_errors(
            profile, indices, errors, finite
        )
        record.update(calibration)

    record["sector_pixels"] = int(profile.sector_pixels)

    return chosen, record


def _calibrated_errors(
    profile: Profile,
    indices: NDArray[np.int64],
    errors: NDArray[np.float64],
    finite: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Return the errors of the calibrated rule on the annuli of the fit.

    ``indices`` are the annuli that enter the fit, ``errors`` their sector
    errors and ``finite`` those that are finite and positive; the rule and
    the record are those of :func:`fit_errors`.
    """
    record: dict[str, Any] = {
        "calibration_annuli": CALIBRATION_ANNULI,
        "calibrated": 0,
        "raised_to_calibrated": 0,
        "white_noise": 0,
        "white_noise_median": 0,
        "equal_weights": False,
    }

    if indices.size == 0:
        return np.empty(0), record

    used = np.asarray(profile.used, dtype=float)[indices]
    empty = np.flatnonzero(~(used >= 1.0))

    if empty.size:
        raise ValueError(
            "The calibrated pixel error divides by the pixels each annulus uses; "
            f"annulus {int(indices[empty[0]])} enters the fit with "
            f"{used[empty[0]]:g} pixels."
        )

    root = np.sqrt(used)
    calibrating = np.flatnonzero(finite)

    if calibrating.size:
        middle = (profile.inner[indices] + profile.outer[indices]) / 2.0
        per_pixel = errors[calibrating] * root[calibrating]
        size = min(CALIBRATION_ANNULI, calibrating.size)
        median = np.empty(indices.size)
        calibrated = np.empty(indices.size)

        for position in range(indices.size):
            # A stable sort of the calibrating annuli, in the order of their
            # index, gives a tie in radius to the lower index.
            distance = np.abs(middle[calibrating] - middle[position])
            window = np.argsort(distance, kind="stable")[:size]
            median[position] = float(np.median(per_pixel[window]))
            calibrated[position] = median[position] / root[position]

        # An annulus is raised when its own error per pixel lies below the
        # median of its window. Compared per pixel, an annulus at the median
        # is not raised by the rounding of the division, and one that is not
        # raised keeps its sector error exactly.
        raised = np.zeros(indices.size, dtype=bool)
        raised[calibrating] = per_pixel < median[calibrating]
        chosen = calibrated.copy()
        chosen[finite & ~raised] = errors[finite & ~raised]
        record["calibrated"] = int(indices.size - calibrating.size)
        record["raised_to_calibrated"] = int(np.count_nonzero(raised))

        return chosen, record

    if profile.scatter is None:
        raise ValueError(
            "No annulus that enters the fit has a sector error, so the calibrated "
            "pixel error takes the white-noise error of each annulus, which needs "
            "the scatter of its pixels (Profile.scatter, measured by "
            "elliptical_profile); this profile holds none."
        )

    scatter = np.asarray(profile.scatter, dtype=float)

    if scatter.shape != profile.value.shape:
        raise ValueError(
            f"The scatter of a profile holds {scatter.size} values for "
            f"{profile.value.size} annuli."
        )

    white = scatter[indices] / root
    positive = np.isfinite(white) & (white > 0.0)

    if not np.any(positive):
        record["equal_weights"] = True

        return np.ones(indices.size), record

    record["white_noise"] = int(np.count_nonzero(positive))
    record["white_noise_median"] = int(indices.size - np.count_nonzero(positive))

    return np.where(positive, white, float(np.median(white[positive]))), record


def monotone_fit(
    profile: Profile, excess: ArrayLike, *, weights: str = MEDIAN_WEIGHT
) -> NDArray[np.float64]:
    """Return the non-increasing fit of a profile on its complete annuli.

    The fit is the weighted least-squares non-increasing sequence through the
    complete annuli with a finite profile, each weighted by the inverse square
    of the error :func:`fit_errors` gives it under the rule ``weights``; by
    default an annulus without a finite error takes the median weight.

    Parameters
    ----------
    profile : Profile
        The profile, whose complete annuli are read.
    excess : array-like
        The profile in units of the sky scale, one value per annulus.
    weights : str, default=MEDIAN_WEIGHT
        The rule of the weights, one of :data:`WEIGHT_RULES`.

    Returns
    -------
    ndarray
        The fitted value of each annulus; NaN on the annuli that do not count.

    Raises
    ------
    ValueError
        As :func:`fit_errors`: if the rule is unknown, if ``excess`` does not
        hold one value per annulus, or if the rule cannot set an error.
    """
    errors, _ = fit_errors(profile, excess, weights=weights)
    values = np.asarray(excess, dtype=float)
    fitted = np.full(values.shape, np.nan)
    indices = _usable(profile, values)

    if indices.size == 0:
        return fitted

    fitted[indices] = nonincreasing_fit(values[indices], 1.0 / errors[indices] ** 2)

    return fitted


def monotone_radius(
    profile: Profile,
    excess: ArrayLike,
    level: float,
    *,
    weights: str = MEDIAN_WEIGHT,
) -> float | None:
    """Return the radius at which the non-increasing fit crosses ``level``.

    Parameters
    ----------
    profile : Profile
        The profile, whose complete annuli are read.
    excess : array-like
        The profile in units of the sky scale.
    level : float
        The fraction of the sky scale.
    weights : str, default=MEDIAN_WEIGHT
        The rule of the weights of the fit, one of :data:`WEIGHT_RULES`.

    Returns
    -------
    float or None
        The inner edge of the first annulus whose fitted value
        (:func:`monotone_fit`) lies below ``level``, or None when the fit at
        the last complete annulus does not.
    """
    below = np.flatnonzero(
        monotone_fit(profile, excess, weights=weights) < float(level)
    )

    if below.size == 0:
        return None

    return float(profile.inner[below[0]])


def nonincreasing_fit(values: ArrayLike, weights: ArrayLike) -> NDArray[np.float64]:
    """Return the weighted least-squares non-increasing fit of a sequence.

    The pool-adjacent-violators algorithm merges neighbouring blocks that
    increase until none does.
    """
    means: list[float] = []
    totals: list[float] = []
    sizes: list[int] = []

    for value, weight in zip(np.asarray(values, float), np.asarray(weights, float)):
        means.append(float(value))
        totals.append(float(weight))
        sizes.append(1)

        while len(means) > 1 and means[-2] < means[-1]:
            weight_sum = totals[-2] + totals[-1]
            means[-2] = (means[-2] * totals[-2] + means[-1] * totals[-1]) / weight_sum
            totals[-2] = weight_sum
            sizes[-2] += sizes[-1]
            del means[-1], totals[-1], sizes[-1]

    return np.repeat(np.asarray(means), sizes)


def _usable(profile: Profile, excess: ArrayLike) -> NDArray[np.int64]:
    """Return the complete annuli with a finite profile."""
    values = np.asarray(excess, dtype=float)

    return np.flatnonzero(profile.complete & np.isfinite(values))


# --- Masks --------------------------------------------------------------------


def grown(mask: ArrayLike, pixels: float) -> NDArray[np.bool_]:
    """Return a mask grown by ``pixels`` in every direction."""
    base = np.asarray(mask, dtype=bool)

    if not np.any(base) or pixels <= 0:
        return base.copy()

    return distance_transform_edt(~base) <= float(pixels)


__all__ = [
    "AGREEMENT_SIGMA",
    "BIN_GROWTH",
    "CALIBRATED_ERROR",
    "CALIBRATED_SECTOR_PIXELS",
    "CALIBRATION_ANNULI",
    "CLIP_ITERATIONS",
    "CLIP_SIGMA",
    "COMPLETE_FRACTION",
    "ENCLOSED_NO_DATA_SHARE",
    "FAR_SKY_FLOOR",
    "FAR_SKY_SECTOR_PIXELS",
    "LINEAR_BINS_UNTIL",
    "MEDIAN_WEIGHT",
    "MINIMUM_REFERENCE_PIXELS",
    "MINIMUM_SECTOR_PIXELS",
    "SECTORS",
    "SECTOR_HALF_SHARE",
    "WEIGHT_RULES",
    "Ellipse",
    "Profile",
    "ReferenceSky",
    "annulus_edges",
    "complete_radius",
    "elliptical_profile",
    "ellipse_of_segment",
    "enclosed_no_data",
    "fit_errors",
    "grown",
    "monotone_fit",
    "monotone_radius",
    "nonincreasing_fit",
    "reference_sky",
]
