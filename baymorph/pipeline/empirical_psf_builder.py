"""Empirical PSF builder of AD-046: phase-regression core and measured wings.

The builder turns the stars selected for the PSF into the effective PSF at
integer offsets and at the ``SUBPIXEL_FACTOR`` sub-pixel phases of each axis.

* The sky of each star is the sigma-clipped median of a ring far beyond its
  light, with the other detected sources masked.
* The core is a weighted least-squares quadratic in the sub-pixel phase of
  the stars, fitted pixel by pixel to the stars normalized by their flux in
  the common footprint and moved by whole pixels only, so no star is
  interpolated.
* The wings are the inverse-variance mean of the stars' azimuthal profiles,
  in rings about their windowed centroids out to the support of the kernel,
  with the other sources masked and negative rings set to zero.
* At every phase the core, evaluated there, is blended into the wings,
  evaluated at the radius from the displaced centre, between ``WING_START``
  and ``WING_START + WING_BLEND``; negative pixels are set to zero and the
  kernel is normalized.

The algorithm is the candidate W1 of the bench of builders with extended
wings, validated with the rendering of AD-046 on synthetic fields; its fixed
constants are those of that validation, and its radii are configuration.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from astropy.stats import sigma_clipped_stats
from numpy.typing import NDArray
from scipy.ndimage import binary_dilation

from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR

FloatArray = NDArray[np.float64]

WINDOW_SIGMA = 1.2
CENTROID_MAX_ITERATIONS = 100
CENTROID_TOLERANCE = 1e-5
WING_START = 6.0
WING_BLEND = 2.0
SIGMA_CLIP = 3.0
MIN_RING_PIXELS = 3

WINDOW_CUTS = (
    "cutout_off_image",
    "window_shift",
    "window_off_image",
    "window_excluded",
    "window_isolation",
    "window_flux",
)
"""The cuts of :func:`star_window`, in the order in which it checks them."""

WINDOW_RULE = (
    "the window centroid of each star is measured in its own cutout of 2 half_size "
    "+ 1 pixels about the pixel nearest its listed position; its window of 2 half + "
    "1 pixels, half the smallest half-size of the stars, is cut about the pixel "
    "nearest that centroid from the image less the sky of the star, and may reach "
    "one pixel beyond the cutout, not more; a star is left out, the cut named and "
    "recorded, when its cutout leaves the image (cutout_off_image), its window would "
    "reach more than one pixel beyond its cutout (window_shift), leaves the image "
    "(window_off_image), holds an excluded pixel (window_excluded) or, beyond its "
    "cutout, a pixel of another detected source (window_isolation), or holds no "
    "finite positive flux above the sky (window_flux)"
)
"""The words of the rule by which a star is cut on the common footprint, which
the identities of the products made from the stars hold."""


class StarWindowCut(Exception):
    """A star that cannot be cut on the common footprint, and why.

    Parameters
    ----------
    cut : str
        The name of the cut, one of ``WINDOW_CUTS``.
    reason : str
        Why, in words, without positions.
    """

    def __init__(self, cut: str, reason: str) -> None:
        if cut not in WINDOW_CUTS:
            raise ValueError(f"Unknown cut of a star window: {cut!r}.")

        super().__init__(cut, reason)
        self.cut = cut
        self.reason = reason

    def __str__(self) -> str:
        return self.reason


@dataclass(frozen=True)
class BuilderSettings:
    """Radii of the builder, in pixels.

    Attributes
    ----------
    sky_inner_radius, sky_outer_radius : float
        Ring in which the sky of each star is measured. It must lie beyond
        the light of the star.
    mask_growth_pixels : int
        Growth of the detected segments of other sources before masking.
    support_half_size : int
        Half-size of the kernel support; the wings are measured out to it.
    """

    sky_inner_radius: float = 80.0
    sky_outer_radius: float = 160.0
    mask_growth_pixels: int = 5
    support_half_size: int = 64

    def __post_init__(self) -> None:
        if not (
            0 < self.support_half_size < self.sky_inner_radius < self.sky_outer_radius
        ):
            raise ValueError(
                "The PSF builder needs 0 < support_half_size < "
                "sky_inner_radius < sky_outer_radius."
            )

        if int(self.mask_growth_pixels) != self.mask_growth_pixels or (
            self.mask_growth_pixels < 0
        ):
            raise ValueError("mask_growth_pixels must be a non-negative integer.")

    @property
    def ring_edges(self) -> FloatArray:
        """Return the ring edges: finer near the core, wider in the wings."""
        return np.concatenate(
            [
                np.arange(0.0, 8.0, 0.5),
                np.arange(8.0, 20.0, 1.0),
                np.arange(20.0, 40.0, 2.0),
                np.arange(40.0, self.support_half_size + 4.0, 4.0),
            ]
        )


@dataclass(frozen=True)
class EmpiricalPSFBuild:
    """Result of the builder.

    Attributes
    ----------
    native : ndarray
        The effective PSF at integer offsets, the zero phase.
    subpixel_kernels : ndarray
        The effective PSF at every sub-pixel phase, shaped
        ``(f, f, size, size)`` as :class:`baymorph.simulation.psf.EmpiricalPSF`
        expects.
    wing_profile : dict
        Ring radius, value and standard error of the combined wing profile,
        before negative rings are set to zero.
    stars : list of dict
        For each star used: position, centroid, sky, noise, flux in the
        common footprint and sub-pixel phase.
    windows : list of ndarray
        The normalized star windows on the common footprint.
    dropped : list of dict
        For each star left out because it could not be cut on the common
        footprint: its ``label``, ``x``, ``y`` (its listed position, in the
        pixels of the image given to the builder), ``half_size``, ``cut`` (one
        of ``WINDOW_CUTS``) and ``reason``.
    """

    native: FloatArray
    subpixel_kernels: FloatArray
    wing_profile: dict = field(repr=False)
    stars: list = field(repr=False)
    windows: list = field(repr=False)
    dropped: list = field(default_factory=list, repr=False)


def window_centroid(
    stamp: FloatArray, x: float, y: float, *, sigma: float = WINDOW_SIGMA
) -> tuple[float, float]:
    """Iterate a Gaussian-windowed centroid on a sky-subtracted stamp.

    The window follows the estimate, so for a profile symmetric about its
    centre the fixed point is that centre; there is no pedestal.
    """
    data = np.asarray(stamp, dtype=float)
    yy, xx = np.indices(data.shape, dtype=float)

    for _ in range(CENTROID_MAX_ITERATIONS):
        weights = data * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma**2))
        total = weights.sum()

        if not np.isfinite(total) or total <= 0.0:
            raise ValueError("The windowed flux of a star is not positive.")

        new_x = float((weights * xx).sum() / total)
        new_y = float((weights * yy).sum() / total)
        converged = np.hypot(new_x - x, new_y - y) < CENTROID_TOLERANCE
        x, y = new_x, new_y

        if converged:
            return x, y

    raise RuntimeError("The windowed centroid of a star did not converge.")


def window_holds(
    mask: NDArray[np.bool_], *, x: float, y: float, half_size: int
) -> bool:
    """Return whether the square window about ``(x, y)`` holds a pixel of ``mask``.

    The window spans ``2 * half_size + 1`` pixels about the pixel nearest
    ``(x, y)``, clipped to the image.
    """
    x0 = int(round(x))
    y0 = int(round(y))
    rows = slice(max(0, y0 - half_size), max(0, y0 + half_size + 1))
    columns = slice(max(0, x0 - half_size), max(0, x0 + half_size + 1))

    return bool(np.any(mask[rows, columns]))


def _disk(radius: int) -> NDArray[np.bool_]:
    """Return a boolean disk of ``radius`` pixels."""
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    return xx**2 + yy**2 <= radius**2


def other_sources(
    labels: NDArray[np.integer],
    x: float,
    y: float,
    reach: float,
    growth: int,
    no_data: NDArray[np.bool_] | None = None,
) -> tuple[slice, slice, NDArray[np.bool_]]:
    """Return a region about ``(x, y)`` and the mask of other sources in it.

    The detected segment under the pixel nearest ``(x, y)`` is the star; every
    other segment is grown by ``growth`` pixels. The pixels without data
    ``no_data`` (AD-053) are masked too, without growth.
    """
    rows, columns = labels.shape
    top = max(0, int(np.floor(y - reach)) - growth)
    bottom = min(rows, int(np.ceil(y + reach)) + growth + 1)
    left = max(0, int(np.floor(x - reach)) - growth)
    right = min(columns, int(np.ceil(x + reach)) + growth + 1)
    region = labels[top:bottom, left:right]
    own = labels[int(round(y)), int(round(x))]
    others = (region > 0) & (region != own)

    if growth > 0:
        others = binary_dilation(others, structure=_disk(growth))

    if no_data is not None:
        others = others | no_data[top:bottom, left:right]

    return slice(top, bottom), slice(left, right), others


def far_sky(
    image: FloatArray,
    labels: NDArray[np.integer],
    x: float,
    y: float,
    settings: BuilderSettings,
    no_data: NDArray[np.bool_] | None = None,
) -> tuple[float, float]:
    """Return the sigma-clipped sky and noise in the far ring of a star.

    Other sources and the pixels without data ``no_data`` are left out.
    """
    rows, columns, masked = other_sources(
        labels, x, y, settings.sky_outer_radius, settings.mask_growth_pixels, no_data
    )
    yy, xx = np.mgrid[rows, columns]
    radius = np.hypot(xx - x, yy - y)
    ring = (
        (radius >= settings.sky_inner_radius)
        & (radius < settings.sky_outer_radius)
        & ~masked
    )

    if ring.sum() < MIN_RING_PIXELS:
        raise ValueError(
            f"The sky ring of the star at ({x:.1f}, {y:.1f}) has no free " "pixels."
        )

    _, median, deviation = sigma_clipped_stats(
        np.asarray(image[rows, columns], dtype=float)[ring], sigma=SIGMA_CLIP
    )

    return float(median), float(deviation)


def star_window(
    image: FloatArray,
    candidate: dict,
    half: int,
    sky: tuple[float, float],
    *,
    excluded: NDArray[np.bool_] | None,
    labels: NDArray[np.integer] | None = None,
) -> dict:
    """Return one star on the common footprint.

    The window centroid of the star is measured in its own cutout of
    ``2 * half_size + 1`` pixels about the pixel nearest its listed position.
    The window of ``2 * half + 1`` pixels, less the sky, is cut about the
    pixel nearest that centroid: from the cutout when it lies inside it,
    otherwise from the image, so that a star whose centroid falls in a pixel
    next to that of its listed position keeps its window. The window may
    reach one pixel beyond the cutout, not more: it then stays within
    ``half_size + 1`` pixels of the listed position, inside the square that
    the selections screen for other sources and excluded pixels whenever
    their isolation margin is at least one pixel.

    Parameters
    ----------
    image : ndarray
        The image, sky included.
    candidate : dict
        The star: ``x`` and ``y``, its listed position in 0-based pixels of
        ``image``, and ``half_size``, the half-size of its cutout.
    half : int
        The half-size of the common footprint. The window may reach one pixel
        beyond the cutout, not more, so a star whose window would reach
        further, as when ``half`` exceeds ``half_size + 1``, is cut
        (``window_shift``).
    sky : tuple of float
        The sky level and noise of the star, as :func:`far_sky` returns them.
    excluded : ndarray of bool or None
        The excluded pixels of ``image``, ``True`` = excluded, or None when
        it has none. The callers check that the cutout holds none; a window
        that holds one is cut.
    labels : ndarray of int, optional
        The segmentation of the detected sources. When given, the pixels of a
        window beyond the cutout must hold no pixel of a source other than
        the one under the pixel nearest the listed position; the cutout is
        judged as for every star.

    Returns
    -------
    dict
        ``window``, the window less the sky; ``flux``, its sum; ``noise`` and
        ``sky``; ``phase``, the pixel of the centre of the window less the
        window centroid; ``x`` and ``y``, the window centroid in pixels of
        ``image``.

    Raises
    ------
    StarWindowCut
        When the star cannot be cut on the footprint, with the cut that
        names why: ``cutout_off_image``, ``window_shift``,
        ``window_off_image``, ``window_excluded``, ``window_isolation`` or
        ``window_flux``.
    ValueError, RuntimeError
        When the window centroid fails, from :func:`window_centroid`.
    """
    centre = int(candidate["half_size"])
    x_pixel = int(round(candidate["x"]))
    y_pixel = int(round(candidate["y"]))

    if (
        x_pixel - centre < 0
        or y_pixel - centre < 0
        or x_pixel + centre >= image.shape[1]
        or y_pixel + centre >= image.shape[0]
    ):
        raise StarWindowCut(
            "cutout_off_image",
            f"its cutout of half-size {centre} px leaves the image, so its window "
            "centroid cannot be measured",
        )

    stamp = (
        np.asarray(
            image[
                y_pixel - centre : y_pixel + centre + 1,
                x_pixel - centre : x_pixel + centre + 1,
            ],
            dtype=float,
        )
        - sky[0]
    )
    x, y = window_centroid(
        stamp, centre + candidate["x"] - x_pixel, centre + candidate["y"] - y_pixel
    )
    window_x = int(round(x))
    window_y = int(round(y))
    shift = max(abs(window_x - centre), abs(window_y - centre))
    room = centre - half

    if shift > room + 1:
        raise StarWindowCut(
            "window_shift",
            f"the pixel of its window centroid lies {shift} px from the pixel of its "
            f"listed position, so its window would reach {shift - room} px beyond "
            "its cutout, more than 1",
        )

    top = y_pixel - centre + window_y - half
    left = x_pixel - centre + window_x - half
    side = 2 * half + 1

    if (
        top < 0
        or left < 0
        or top + side > image.shape[0]
        or left + side > image.shape[1]
    ):
        raise StarWindowCut(
            "window_off_image",
            "its window, one pixel beyond its cutout, leaves the image",
        )

    rows = slice(top, top + side)
    columns = slice(left, left + side)

    if excluded is not None and np.any(excluded[rows, columns]):
        raise StarWindowCut(
            "window_excluded",
            "its window holds excluded pixels: "
            f"{int(np.count_nonzero(excluded[rows, columns]))}",
        )

    if shift <= room:
        # Inside the cutout: the window is the slice of the cutout, as it has
        # always been, so the stars that fit in their cutout are unchanged.
        window = stamp[
            window_y - half : window_y + half + 1, window_x - half : window_x + half + 1
        ]
    else:
        if labels is not None:
            # Only the pixels beyond the cutout: the cutout itself is judged as
            # for every star, so the cut does not depend on the phase.
            own = labels[y_pixel, x_pixel]
            region = np.asarray(labels[rows, columns])
            beyond = (
                np.abs(np.arange(top, top + side) - y_pixel)[:, None] > centre
            ) | (np.abs(np.arange(left, left + side) - x_pixel)[None, :] > centre)
            others = int(np.count_nonzero(beyond & (region > 0) & (region != own)))

            if others:
                raise StarWindowCut(
                    "window_isolation",
                    "beyond its cutout, its window holds pixels of another detected "
                    f"source: {others}",
                )

        window = np.asarray(image[rows, columns], dtype=float) - sky[0]

    flux = float(window.sum())

    if not (math.isfinite(flux) and flux > 0.0):
        raise StarWindowCut(
            "window_flux",
            f"its window holds no finite positive flux above the sky: {flux!r}",
        )

    return {
        "window": window,
        "flux": flux,
        "noise": float(sky[1]),
        "sky": float(sky[0]),
        "phase": (window_x - x, window_y - y),
        "x": x_pixel - centre + x,
        "y": y_pixel - centre + y,
    }


def phase_coefficients(phases: FloatArray, weights: FloatArray) -> FloatArray:
    """Return the star weights of the six coefficients of a local quadratic.

    Row ``k`` combines the stars into the coefficient of
    ``(1, dx, dy, dx**2, dx * dy, dy**2)[k]`` of the weighted least-squares
    quadratic in the sub-pixel phase.
    """
    dx = phases[:, 0]
    dy = phases[:, 1]
    design = np.column_stack([np.ones_like(dx), dx, dy, dx**2, dx * dy, dy**2])
    normal = design.T @ (weights[:, None] * design)

    return np.linalg.solve(normal, design.T * weights)


def ring_profile(
    image: FloatArray,
    labels: NDArray[np.integer],
    star: dict,
    settings: BuilderSettings,
    no_data: NDArray[np.bool_] | None = None,
) -> dict[str, FloatArray]:
    """Return one star's normalized azimuthal profile.

    Each ring of ``settings.ring_edges`` holds the sigma-clipped mean of the
    sky-subtracted pixels divided by the star's flux in the common
    footprint, the mean radius of its pixels and the standard error of the
    mean; a ring with fewer than ``MIN_RING_PIXELS`` free pixels is NaN.
    Other sources and the pixels without data ``no_data`` are left out.
    """
    edges = settings.ring_edges
    x = float(star["x"])
    y = float(star["y"])
    rows, columns, masked = other_sources(
        labels, x, y, edges[-1], settings.mask_growth_pixels, no_data
    )
    yy, xx = np.mgrid[rows, columns]
    radius = np.hypot(xx - x, yy - y)
    values = (np.asarray(image[rows, columns], dtype=float) - star["sky"]) / star[
        "flux"
    ]
    noise = star["noise"] / star["flux"]
    count = len(edges) - 1
    result = {
        "radius": np.full(count, np.nan),
        "value": np.full(count, np.nan),
        "error": np.full(count, np.nan),
    }

    for index in range(count):
        ring = (radius >= edges[index]) & (radius < edges[index + 1]) & ~masked

        if ring.sum() < MIN_RING_PIXELS:
            continue

        mean, _, _ = sigma_clipped_stats(values[ring], sigma=SIGMA_CLIP)
        result["radius"][index] = radius[ring].mean()
        result["value"][index] = mean
        result["error"][index] = noise / np.sqrt(ring.sum())

    return result


def combine_profiles(profiles: list[dict]) -> dict[str, FloatArray]:
    """Return the inverse-variance mean of star profiles.

    Rings that no star measures, the innermost ones, are left out.
    """
    radius = np.array([profile["radius"] for profile in profiles])
    value = np.array([profile["value"] for profile in profiles])
    measured = np.isfinite(value)
    weight = np.where(
        measured, 1.0 / np.array([profile["error"] for profile in profiles]) ** 2, 0.0
    )
    total = weight.sum(axis=0)
    rings = total > 0.0
    radius = np.where(measured, radius, 0.0)[:, rings]
    value = np.where(measured, value, 0.0)[:, rings]
    weight = weight[:, rings]
    total = total[rings]

    return {
        "radius": (weight * radius).sum(axis=0) / total,
        "value": (weight * value).sum(axis=0) / total,
        "error": 1.0 / np.sqrt(total),
    }


def subpixel_kernels(
    coefficients: FloatArray,
    profile: dict[str, FloatArray],
    settings: BuilderSettings,
    *,
    factor: int = SUBPIXEL_FACTOR,
) -> FloatArray:
    """Return the kernels at every sub-pixel phase.

    At each phase the core is the phase quadratic evaluated there,
    normalized, on the ``2 * support_half_size + 1`` px grid; it is blended
    into the wing profile, interpolated at the radius from the displaced
    centre, between ``WING_START`` and ``WING_START + WING_BLEND`` px;
    negative pixels are set to zero and the kernel is normalized. The wing
    profile is set to zero where negative and beyond its last ring.
    """
    core_size = coefficients.shape[1]
    core_half = core_size // 2
    half = int(settings.support_half_size)
    size = 2 * half + 1

    if core_half > half:
        raise ValueError(
            "The common footprint of the stars exceeds the kernel support."
        )

    start = half - core_half
    yy, xx = np.indices((size, size), dtype=float)
    centre = (factor - 1) // 2
    ring_radius = profile["radius"]
    ring_value = np.clip(profile["value"], 0.0, None)
    end = settings.ring_edges[-1]
    kernels = np.empty((factor, factor, size, size))

    for j in range(factor):
        dy = (j - centre) / factor

        for i in range(factor):
            dx = (i - centre) / factor
            quadratic = (
                coefficients[0]
                + dx * coefficients[1]
                + dy * coefficients[2]
                + dx**2 * coefficients[3]
                + dx * dy * coefficients[4]
                + dy**2 * coefficients[5]
            )
            total = quadratic.sum()

            if not np.isfinite(total) or total <= 0.0:
                raise ValueError(
                    "The phase regression has no positive flux at phase "
                    f"({dx:+.3f}, {dy:+.3f})."
                )

            core = np.zeros((size, size))
            core[start : start + core_size, start : start + core_size] = (
                quadratic / total
            )
            distance = np.hypot(xx - half + dx, yy - half + dy)
            wings = np.where(
                distance < end, np.interp(distance, ring_radius, ring_value), 0.0
            )
            blend = np.clip((distance - WING_START) / WING_BLEND, 0.0, 1.0)
            kernel = np.clip((1.0 - blend) * core + blend * wings, 0.0, None)
            kernels[j, i] = kernel / kernel.sum()

    return kernels


def build_empirical_psf(
    image: FloatArray,
    candidates: list[dict],
    labels: NDArray[np.integer],
    settings: BuilderSettings,
    no_data: NDArray[np.bool_] | None = None,
) -> EmpiricalPSFBuild:
    """Build the effective PSF from the stars selected for it.

    Parameters
    ----------
    image : ndarray
        The science image, sky included.
    candidates : list of dict
        Stars with ``x``, ``y`` and ``half_size``, the half-size of their
        cutout; the smallest half-size sets the common footprint.
    labels : ndarray of int
        Segmentation of the detected sources of the image, zero where
        nothing is detected.
    settings : BuilderSettings
        Radii of the builder.
    no_data : ndarray of bool, optional
        Pixels without data of the image (AD-053), left out of the sky and
        of the wings of every star. The cutout of a star must hold none.

    Returns
    -------
    EmpiricalPSFBuild
        The kernels, with the stars used and, in ``dropped``, each star left
        out because :func:`star_window` could not cut it on the common
        footprint, with its cut and the reason.

    Raises
    ------
    ValueError
        If fewer than six stars are usable, too few to fit the quadratic,
        naming the cuts of the stars left out, or the cutout of a star holds
        a pixel without data.
    """
    data = np.asarray(image, dtype=float)

    if no_data is not None:
        no_data = np.asarray(no_data, dtype=bool)

        if no_data.shape != data.shape:
            raise ValueError(
                "The mask of the pixels without data does not have the shape "
                "of the image."
            )

        if not np.any(no_data):
            no_data = None

    if not candidates:
        raise ValueError("No stars are available for the empirical PSF.")

    half = min(int(candidate["half_size"]) for candidate in candidates)
    stars = []
    windows = []
    profiles = []
    dropped = []

    for candidate in candidates:
        if no_data is not None and window_holds(
            no_data,
            x=float(candidate["x"]),
            y=float(candidate["y"]),
            half_size=int(candidate["half_size"]),
        ):
            raise ValueError(
                f"The cutout of the star at ({float(candidate['x']):.1f}, "
                f"{float(candidate['y']):.1f}) holds pixels without data."
            )

        sky = far_sky(
            data,
            labels,
            float(candidate["x"]),
            float(candidate["y"]),
            settings,
            no_data,
        )
        try:
            star = star_window(
                data, candidate, half, sky, excluded=no_data, labels=labels
            )
        except StarWindowCut as cut:
            dropped.append(
                {
                    "label": candidate.get("label"),
                    "x": float(candidate["x"]),
                    "y": float(candidate["y"]),
                    "half_size": int(candidate["half_size"]),
                    "cut": cut.cut,
                    "reason": cut.reason,
                }
            )
            continue

        windows.append(star["window"] / star["flux"])
        profiles.append(ring_profile(data, labels, star, settings, no_data))
        stars.append(
            {
                "label": candidate.get("label"),
                "x": float(candidate["x"]),
                "y": float(candidate["y"]),
                "centroid_x": float(star["x"]),
                "centroid_y": float(star["y"]),
                "sky": star["sky"],
                "noise": star["noise"],
                "flux": star["flux"],
                "phase": [float(value) for value in star["phase"]],
            }
        )

    if len(stars) < 6:
        counts = Counter(item["cut"] for item in dropped)
        left_out = (
            ""
            if not dropped
            else " Left out by the cut of their windows: "
            + ", ".join(
                f"{counts[name]} by {name}" for name in WINDOW_CUTS if name in counts
            )
            + "."
        )
        raise ValueError(
            f"Only {len(stars)} stars are usable for the empirical PSF; the "
            f"phase regression needs at least six.{left_out}"
        )

    phases = np.array([star["phase"] for star in stars])
    weights = np.array([(star["flux"] / star["noise"]) ** 2 for star in stars])
    coefficients = np.tensordot(
        phase_coefficients(phases, weights), np.asarray(windows), axes=1
    )
    profile = combine_profiles(profiles)
    kernels = subpixel_kernels(coefficients, profile, settings)
    centre = (SUBPIXEL_FACTOR - 1) // 2

    return EmpiricalPSFBuild(
        native=kernels[centre, centre],
        subpixel_kernels=kernels,
        wing_profile=profile,
        stars=stars,
        windows=windows,
        dropped=dropped,
    )
