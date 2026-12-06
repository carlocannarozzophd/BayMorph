"""The stars of an image for its PSF: the selection of the way from the stars.

The way from the stars makes the effective PSF of an image from the stars of
the same image (:mod:`baymorph.preparation.psf.builder`). This module selects
them, with :func:`select_psf_stars`:

1. the sources come from the segmentation of the detection: a Photutils
   source catalogue on the image less its sky level gives their positions,
   areas, peaks, eccentricities, elongations and second moments;
2. the shape, edge, exclusion-box, isolation and no-data cuts of the earlier
   selection of PSF candidates, imported unchanged, with the same defaults;
3. the peak in units of the noise of the sky: at least ``min_peak_sigma``
   times the sky scale, and at most the declared maximum peak or the
   saturation limit less the sky level;
4. with a coverage map, such as the weight map of a mosaic: the coverage of
   each candidate against the mode of the map, holes in the cores of the
   stars, and a flag for a star whose coverage changes across it;
5. with a map of the size of the PSF, such as the ``psfsize`` map of a survey
   coadd, the stars of the size class of the target, ordered by their
   distance to it; without one, the stars within a declared radius of the
   target, ordered by distance;
6. the point-source screen ``size_sequence_v1``, imported unchanged, which
   keeps the stars of the stellar sequence of their sizes, or no screen;
7. the selection, :class:`StarSelection`: the kept stars, the fate of every
   candidate with the cut that dropped it, and the record of the screen.

Positions are 0-based pixel coordinates of the image, ``x`` along the
columns. Every stop is a
:class:`~baymorph.preparation.psf.product.PSFStageError` that carries the
cause, the numbers, the remedy and the record built so far; the errors of the
caller's arguments are plain :class:`TypeError` or :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from photutils.segmentation import SegmentationImage, SourceCatalog

from baymorph.pipeline.empirical_psf_builder import window_holds
from baymorph.pipeline.psf_candidate_screen import (
    POINT_SOURCE_SCREEN_RULES,
    PointSourceScreenError,
    screen_psf_candidates,
)
from baymorph.pipeline.psf_candidates import (
    PSFCandidate,
    candidate_row_passes_quality_cuts,
    estimate_candidate_half_size_from_sigmas,
    is_isolated_candidate,
    source_catalog_to_candidate_rows,
)
from baymorph.preparation.identity import canonical_json, canonical_value, sha256_hex
from baymorph.preparation.psf.product import PSFStageError

FloatArray = NDArray[np.float64]

COVERAGE_BOX = 5
"""Side, in pixels, of the box about a candidate whose median is its
coverage, and about which the holes of its core are measured."""

COVERAGE_BINS = 256
"""Number of bins of the histogram of the positive values of a coverage map
whose most populated bin gives the mode of the map."""

CORE_HOLE_RADIUS = 2.0
"""Radius, in units of the equivalent width ``F_eq`` of a candidate, within
which the smallest coverage is compared with the median of its box: a hole
in the coverage of the core of a star, such as a saturated or flagged input
pixel of a mosaic, leaves a deficit that the median of the box hides."""

COVERAGE_RATIO_RADIUS = 3.0
"""Radius, in units of ``F_eq``, within which the ratio of the largest to the
smallest coverage of a star is compared with ``coverage_ratio_limit``: a
star whose coverage changes across it, as at the edge of an exposure, is
flagged."""

FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))
"""Full width at half maximum of a Gaussian per unit of its standard
deviation: the equivalent width of a candidate is
``F_eq = FWHM_PER_SIGMA * sqrt(a b)``, ``a`` and ``b`` the semi-major and
semi-minor standard deviations of its segment in the source catalogue."""

PSFSIZE_SIZE_SLOPE = 0.66
"""Slope of the logarithm of the size of the PSF on the logarithm of the
``psfsize`` map, measured on the coadds of the Dark Energy Camera: a
tolerance ``t`` of the size class in ``ln psfsize`` means about
``0.66 t`` in ``ln s``. Recorded in words when the class is used."""

SCREENS = POINT_SOURCE_SCREEN_RULES
"""The screens of the candidates: ``size_sequence_v1``, the point-source
screen of the stellar sequence, or ``none``, the shape cuts only."""

_SHAPE_CUTS = (
    ("edge", ("edge_margin",)),
    ("exclusion_box", ("galaxy_exclusion_box",)),
    ("area", ("min_area", "max_area")),
    ("eccentricity", ("max_eccentricity",)),
    ("elongation", ("max_elongation",)),
)
"""The cuts of the earlier selection, in the order in which a dropped
candidate is given its cut, with the settings each reads."""

_RELAXED: Mapping[str, Any] = MappingProxyType(
    {
        "min_area": -math.inf,
        "max_area": math.inf,
        "min_peak": -math.inf,
        "max_peak": math.inf,
        "max_eccentricity": math.inf,
        "max_elongation": math.inf,
        "edge_margin": -math.inf,
        "galaxy_exclusion_box": None,
    }
)
"""Arguments of the cuts of the earlier selection that let every measured
candidate pass: the peak is always relaxed, since the peak is cut in units of
the noise, and the others are relaxed one at a time to name a cut."""

_MEASURED = ("x", "y", "area", "max_value", "eccentricity", "elongation")
"""Fields of a row of the catalogue that the cuts read."""

_BOX_KEYS = ("xmin", "xmax", "ymin", "ymax")

_STAR_KEYS = ("label", "x", "y", "half_size")
"""Fields of a selected star that the way from the stars reads."""


# --- The settings ---------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class StarSelectionSettings:
    """The settings of the selection of the stars.

    The defaults are interim values, to be calibrated on synthetic fields.
    The shape, edge and isolation cuts keep the defaults of the earlier
    selection of PSF candidates: an area of 10 to 800 pixels, an
    eccentricity below 0.8 and an elongation below 2.5, a margin of 30 pixels
    from the edges, a cutout half-size of ``ceil(4 sigma) + 4`` pixels from
    the larger standard deviation of the segment, clipped to 12-30 pixels,
    an isolation margin of 2 pixels beyond it, and 30 stars kept.

    Parameters
    ----------
    min_peak_sigma : float, default=30.0
        Smallest peak of a star above the sky, in units of the sky scale; the
        same threshold is the peak signal-to-noise that the point-source
        screen demands.
    max_peak : float or None, default=None
        Largest peak above the sky, in the units of the image. None takes the
        saturation limit less the sky level.
    no_saturation_limit_declared : bool, default=False
        Declare that the image has no saturation limit and accept stars of
        any peak without a declared ``max_peak``; the record keeps it as a
        limitation.
    min_area, max_area : float, default=10.0, 800.0
        Range of the area of the segment, in pixels.
    max_eccentricity : float, default=0.8
        Eccentricity of the segment must lie below it.
    max_elongation : float, default=2.5
        Elongation of the segment must lie below it.
    edge_margin : int, default=30
        Smallest distance of a candidate from the edges of the image, in
        pixels.
    sigma_factor : float, default=4.0
        Factor of the larger standard deviation of the segment in the
        half-size of the cutout of a candidate.
    size_margin : int, default=4
        Pixels added to that half-size.
    min_half_size, max_half_size : int, default=12, 30
        Range of the half-size of the cutout, in pixels.
    isolation_margin : int, default=2
        Pixels beyond the half-size within which no other source and no
        excluded pixel may lie.
    galaxy_exclusion_box : Mapping or None, default=None
        ``xmin``, ``xmax``, ``ymin`` and ``ymax`` of a box, in pixels of the
        image, inside which no candidate is taken.
    target_n_candidates : int, default=30
        Number of stars kept, the nearest to the target first.
    radius : float or None, default=None
        Largest distance of a star from the target, in pixels; None takes the
        whole image.
    min_coverage : float or None, default=None
        Smallest coverage of a candidate, the median of the coverage map in
        its box of 5 x 5 pixels, as a fraction of the mode of the map; needs
        a coverage map.
    core_coverage_fraction : float or None, default=None
        Smallest coverage within ``2 F_eq`` of a candidate as a fraction of
        the median of its box, in ``(0, 1]``; needs a coverage map.
    coverage_ratio_limit : float or None, default=None
        Largest ratio of the largest to the smallest coverage within
        ``3 F_eq`` of a star above which it is flagged, not dropped; at least
        1, and needs a coverage map.
    psfsize_tolerance : float or None, default=None
        Largest ``|ln(psfsize_star / psfsize_target)|`` of a star of the size
        class of the target; needs a map of the size of the PSF. For the
        coadds of the Dark Energy Camera 0.005, about 0.33 per cent in the
        size of the PSF.
    screen : {"size_sequence_v1", "none"}, default="size_sequence_v1"
        The point-source screen of the candidates, unchanged, or none; the
        record keeps the choice.

    Raises
    ------
    TypeError
        If a setting has the wrong type.
    ValueError
        If a setting is outside its range or contradicts another.
    """

    min_peak_sigma: float = 30.0
    max_peak: float | None = None
    no_saturation_limit_declared: bool = False
    min_area: float = 10.0
    max_area: float = 800.0
    max_eccentricity: float = 0.8
    max_elongation: float = 2.5
    edge_margin: int = 30
    sigma_factor: float = 4.0
    size_margin: int = 4
    min_half_size: int = 12
    max_half_size: int = 30
    isolation_margin: int = 2
    galaxy_exclusion_box: Mapping[str, float] | None = field(
        default=None, hash=False
    )
    target_n_candidates: int = 30
    radius: float | None = None
    min_coverage: float | None = None
    core_coverage_fraction: float | None = None
    coverage_ratio_limit: float | None = None
    psfsize_tolerance: float | None = None
    screen: str = "size_sequence_v1"

    def __post_init__(self) -> None:
        name = "StarSelectionSettings"
        positive = (
            "min_peak_sigma",
            "max_area",
            "max_eccentricity",
            "max_elongation",
            "sigma_factor",
        )

        for key in positive:
            object.__setattr__(
                self, key, _positive(f"{name}.{key}", getattr(self, key))
            )

        for key in ("max_peak", "radius", "min_coverage", "psfsize_tolerance"):
            value = getattr(self, key)

            if value is not None:
                object.__setattr__(self, key, _positive(f"{name}.{key}", value))

        area = _finite(f"{name}.min_area", self.min_area)

        if not 0.0 <= area < self.max_area:
            raise ValueError(
                f"{name}.min_area must be non-negative and below max_area "
                f"{self.max_area!r}; got {area!r}."
            )

        object.__setattr__(self, "min_area", area)

        if self.max_eccentricity > 1.0:
            raise ValueError(
                f"{name}.max_eccentricity must not exceed 1; got "
                f"{self.max_eccentricity!r}."
            )

        if self.max_elongation <= 1.0:
            raise ValueError(
                f"{name}.max_elongation must exceed 1, the elongation of a circular "
                f"source; got {self.max_elongation!r}."
            )

        for key in ("edge_margin", "size_margin", "isolation_margin"):
            object.__setattr__(
                self, key, _count(f"{name}.{key}", getattr(self, key), least=0)
            )

        for key in ("min_half_size", "max_half_size", "target_n_candidates"):
            object.__setattr__(
                self, key, _count(f"{name}.{key}", getattr(self, key), least=1)
            )

        if self.min_half_size > self.max_half_size:
            raise ValueError(
                f"{name}.min_half_size, {self.min_half_size}, exceeds "
                f"max_half_size, {self.max_half_size}."
            )

        if not isinstance(self.no_saturation_limit_declared, bool):
            raise TypeError(f"{name}.no_saturation_limit_declared must be a bool.")

        if self.core_coverage_fraction is not None:
            fraction = _positive(
                f"{name}.core_coverage_fraction", self.core_coverage_fraction
            )

            if fraction > 1.0:
                raise ValueError(
                    f"{name}.core_coverage_fraction must lie in (0, 1]; got "
                    f"{fraction!r}."
                )

            object.__setattr__(self, "core_coverage_fraction", fraction)

        if self.coverage_ratio_limit is not None:
            limit = _finite(f"{name}.coverage_ratio_limit", self.coverage_ratio_limit)

            if limit < 1.0:
                raise ValueError(
                    f"{name}.coverage_ratio_limit must be at least 1; got {limit!r}."
                )

            object.__setattr__(self, "coverage_ratio_limit", limit)

        if not isinstance(self.screen, str) or self.screen not in SCREENS:
            raise ValueError(
                f"{name}.screen must be one of {SCREENS}; got {self.screen!r}."
            )

        if self.galaxy_exclusion_box is not None:
            object.__setattr__(
                self,
                "galaxy_exclusion_box",
                _exclusion_box(self.galaxy_exclusion_box),
            )

    def as_record(self) -> dict[str, Any]:
        """Return the settings as JSON-compatible data."""
        return {
            "min_peak_sigma": self.min_peak_sigma,
            "max_peak": self.max_peak,
            "no_saturation_limit_declared": self.no_saturation_limit_declared,
            "min_area": self.min_area,
            "max_area": self.max_area,
            "max_eccentricity": self.max_eccentricity,
            "max_elongation": self.max_elongation,
            "edge_margin": self.edge_margin,
            "sigma_factor": self.sigma_factor,
            "size_margin": self.size_margin,
            "min_half_size": self.min_half_size,
            "max_half_size": self.max_half_size,
            "isolation_margin": self.isolation_margin,
            "galaxy_exclusion_box": (
                None
                if self.galaxy_exclusion_box is None
                else dict(self.galaxy_exclusion_box)
            ),
            "target_n_candidates": self.target_n_candidates,
            "radius": self.radius,
            "min_coverage": self.min_coverage,
            "core_coverage_fraction": self.core_coverage_fraction,
            "coverage_ratio_limit": self.coverage_ratio_limit,
            "psfsize_tolerance": self.psfsize_tolerance,
            "screen": self.screen,
        }


def _exclusion_box(box: Any) -> Mapping[str, float]:
    """Return a validated, read-only exclusion box."""
    if not isinstance(box, Mapping):
        raise TypeError(
            "StarSelectionSettings.galaxy_exclusion_box must be a mapping of "
            f"{_BOX_KEYS}; got {type(box).__name__}."
        )

    if sorted(box) != sorted(_BOX_KEYS):
        raise ValueError(
            "StarSelectionSettings.galaxy_exclusion_box must hold exactly "
            f"{_BOX_KEYS}; got {sorted(box)}."
        )

    values = {
        key: _finite(f"galaxy_exclusion_box[{key!r}]", box[key]) for key in _BOX_KEYS
    }

    if values["xmin"] > values["xmax"] or values["ymin"] > values["ymax"]:
        raise ValueError(
            "StarSelectionSettings.galaxy_exclusion_box must have xmin <= xmax and "
            f"ymin <= ymax; got {values}."
        )

    return MappingProxyType(values)


# --- The rules ------------------------------------------------------------------


def rule() -> dict[str, Any]:
    """Return the rules of the selection of the stars, as identities hold them.

    Returns
    -------
    dict
        JSON-serializable: the constants of the module, the cuts of the
        earlier selection in the order in which they name a dropped
        candidate, and the words of each step.
    """
    return {
        "coverage_box": COVERAGE_BOX,
        "coverage_bins": COVERAGE_BINS,
        "core_hole_radius": CORE_HOLE_RADIUS,
        "coverage_ratio_radius": COVERAGE_RATIO_RADIUS,
        "fwhm_per_sigma": FWHM_PER_SIGMA,
        "psfsize_size_slope": PSFSIZE_SIZE_SLOPE,
        "shape_cuts": [name for name, _ in _SHAPE_CUTS],
        "screens": list(SCREENS),
        "sources": (
            "a Photutils source catalogue on the image less the sky level, with "
            "the labels of the detection and the excluded pixels masked"
        ),
        "cuts": (
            "the cuts of the earlier selection of PSF candidates, unchanged: "
            "edge, exclusion box, area, eccentricity and elongation, the "
            "half-size of the cutout from the larger standard deviation of the "
            "segment, isolation and excluded pixels within the half-size plus the "
            "isolation margin; the peak is cut in units of the noise instead"
        ),
        "peak": (
            "min_peak_sigma s <= peak <= the declared max_peak, or the saturation "
            "limit less the sky level, the peak being the largest value of the "
            "segment less the sky level and s the sky scale"
        ),
        "coverage": (
            "the median of the coverage map in the box of coverage_box pixels "
            "about a candidate, over the mode of the map, the centre of the most "
            "populated of coverage_bins bins of its positive values; the core "
            "hole, the smallest coverage within core_hole_radius F_eq over the "
            "median of the box; the ratio of the largest to the smallest coverage "
            "within coverage_ratio_radius F_eq, flagged above its limit; F_eq = "
            "fwhm_per_sigma sqrt(a b)"
        ),
        "class": (
            "with a map of the size of the PSF, the candidates with |ln(psfsize / "
            "psfsize_target)| <= psfsize_tolerance, read at the nearest pixel; "
            "within radius of the target when it is declared; ordered by the "
            "distance to the target"
        ),
        "screen": (
            "size_sequence_v1, the point-source screen of the stellar sequence, "
            "unchanged, on the image less the sky level with min_peak_sigma as its "
            "peak signal-to-noise, keeping the first target_n_candidates members; "
            "or none, the first target_n_candidates candidates"
        ),
    }


# --- The selection --------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class StarSelection:
    """The stars selected for the PSF of an image.

    Selections are not compared with ``==``: compare their digests.

    Parameters
    ----------
    stars : tuple of Mapping
        The kept stars, the nearest to the target first, each a read-only
        mapping with ``label``, ``x``, ``y`` (the centroid of the catalogue,
        in pixels of the image), ``half_size`` (of its cutout, in pixels),
        ``peak`` (above the sky, in the units of the image), ``peak_sigma``
        (in units of the sky scale), ``distance`` (to the target, in pixels),
        ``coverage`` (a mapping, or None without a coverage map),
        ``psf_size`` and ``psf_size_exposures`` (None without the maps).
    record : Mapping
        The settings, the sky, the target, the maximum peak and where it
        comes from, the coverage and the size class, every candidate with
        its fate and the cut that dropped it, the counts of the cuts, the
        record of the screen and the limitations; JSON-compatible, stored
        read-only.
    warnings : tuple of str
        What the selection records and shows.

    Raises
    ------
    TypeError
        If a field has the wrong type.
    ValueError
        If a star lacks a field the way from the stars reads.
    """

    stars: tuple[Mapping[str, Any], ...]
    record: Mapping[str, Any] = field(repr=False)
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.stars, tuple):
            raise TypeError("StarSelection.stars must be a tuple of mappings.")

        stars = []

        for index, star in enumerate(self.stars):
            if not isinstance(star, Mapping):
                raise TypeError(f"StarSelection.stars[{index}] must be a mapping.")

            missing = [key for key in _STAR_KEYS if key not in star]

            if missing:
                raise ValueError(
                    f"StarSelection.stars[{index}] lacks {missing}, which the way "
                    "from the stars reads."
                )

            stars.append(
                MappingProxyType(
                    canonical_value(dict(star), where=f"StarSelection.stars[{index}]")
                )
            )

        if not isinstance(self.record, Mapping):
            raise TypeError("StarSelection.record must be a mapping.")

        if not isinstance(self.warnings, tuple) or not all(
            isinstance(item, str) for item in self.warnings
        ):
            raise TypeError("StarSelection.warnings must be a tuple of strings.")

        object.__setattr__(self, "stars", tuple(stars))
        object.__setattr__(
            self,
            "record",
            MappingProxyType(canonical_value(self.record, where="selection.record")),
        )

    def digest(self) -> str:
        """Return the digest of the selection, as identities hold it.

        Returns
        -------
        str
            The SHA-256 digest of the label, position and half-size of every
            kept star, in order, and of the record of the screen (None when
            no screen ran).
        """
        screen = self.record.get("screen")

        return sha256_hex(
            canonical_json(
                {
                    "stars": [
                        [star["label"], star["x"], star["y"], star["half_size"]]
                        for star in self.stars
                    ],
                    "screen": (
                        None if screen is None else sha256_hex(canonical_json(screen))
                    ),
                }
            )
        )


def select_psf_stars(
    image: ArrayLike,
    *,
    labels: ArrayLike,
    excluded: ArrayLike,
    sky_level: float,
    sky_scale: float,
    target: Sequence[float],
    saturation_limit: float | None,
    settings: StarSelectionSettings,
    coverage: ArrayLike | None = None,
    psf_size: ArrayLike | None = None,
    psf_size_exposures: ArrayLike | None = None,
) -> StarSelection:
    """Select the stars of an image for its PSF.

    The steps, in this order, are those of the module docstring. Every
    candidate of the catalogue is recorded with its fate: ``kept``, or the
    cut that dropped it, one of ``not_measured``, ``edge``,
    ``exclusion_box``, ``area``, ``eccentricity``, ``elongation``,
    ``half_size``, ``isolation``, ``excluded_pixels``, ``peak_below_minimum``,
    ``peak_above_maximum``, ``coverage``, ``core_coverage``,
    ``psf_size_unknown``, ``psf_size_class``, ``radius``, ``screen`` and
    ``beyond_target_n_candidates``.

    Parameters
    ----------
    image : array-like
        The image of the working region, sky included; finite outside the
        excluded pixels.
    labels : array-like of int
        The segmentation of the detection, the shape of ``image``: 0 where no
        source was detected, the label of a source elsewhere.
    excluded : array-like of bool
        The excluded pixels, ``True`` = excluded, the shape of ``image``.
    sky_level : float
        The level of the sky, in the units of the image.
    sky_scale : float
        The scale ``s`` of the noise of the sky, in the units of the image.
    target : tuple of float
        ``(x, y)`` of the target, in pixels of the image.
    saturation_limit : float or None
        The level at or above which a pixel is saturated, in the units of the
        image, or None without one.
    settings : StarSelectionSettings
        The settings.
    coverage : array-like, optional
        A coverage map of the image, such as a weight or exposure-time map,
        the shape of ``image``; needed by the settings of the coverage.
    psf_size : array-like, optional
        A map of the size of the PSF, the shape of ``image``; needed with
        ``psfsize_tolerance``, and refused without it.
    psf_size_exposures : array-like, optional
        The number of exposures at each pixel of the map of the size of the
        PSF, recorded at each star and at the target; needs ``psf_size``.

    Returns
    -------
    StarSelection
        The kept stars, the record and the warnings.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If an argument is outside its range, an array has the wrong shape, or
        a setting needs a map that is not given.
    PSFStageError
        If no source is detected, no candidate is left after a cut, the
        maximum peak is neither declared nor given by a saturation limit, or
        the point-source screen stops; its record holds the record built so
        far, and the record of the screen when it stopped.
    """
    if not isinstance(settings, StarSelectionSettings):
        raise TypeError(
            "select_psf_stars takes StarSelectionSettings, not "
            f"{type(settings).__name__}."
        )

    data = _image(image)
    shape = data.shape
    segments = _labels(labels, shape)
    mask = _mask(excluded, shape)
    level = _finite("sky_level", sky_level)
    scale = _positive("sky_scale", sky_scale)
    target_x, target_y = _pair("target", target)
    limit = None if saturation_limit is None else _positive(
        "saturation_limit", saturation_limit
    )
    coverage_map = _optional_map("coverage", coverage, shape)
    size_map = _optional_map("psf_size", psf_size, shape)
    exposures = _optional_map("psf_size_exposures", psf_size_exposures, shape)
    _check_maps(settings, coverage_map, size_map, exposures)
    bad = int(np.count_nonzero(~np.isfinite(data) & ~mask))

    if bad:
        raise ValueError(
            f"The image holds {bad} values that are not finite outside the excluded "
            "pixels; exclude them, the stage never repairs pixels."
        )

    warnings: list[str] = []
    limitations: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    record: dict[str, Any] = {
        "settings": settings.as_record(),
        "sky": {"level": level, "scale": scale},
        "target": [target_x, target_y],
        "image_shape": list(shape),
        "candidates": candidates,
        "limitations": limitations,
        "screen": None,
    }

    # The maximum peak: declared, or the saturation limit less the sky level.
    record["maximum_peak"] = _maximum_peak(settings, limit, level, scale, record)
    maximum = record["maximum_peak"]["value"]

    if maximum is None:
        limitations.append(
            {
                "declaration": "no_saturation_limit_declared",
                "reason": "no maximum peak: the image has no saturation limit",
            }
        )
        warnings.append(
            "The image has no saturation limit and no max_peak was declared: "
            "stars of any peak are taken, as no_saturation_limit_declared says."
        )
        maximum = math.inf

    if limit is not None and settings.max_peak is not None:
        if settings.max_peak > limit - level:
            warnings.append(
                f"The declared max_peak, {settings.max_peak:.4g}, exceeds the "
                f"saturation limit less the sky level, {limit - level:.4g}: stars "
                "with saturated pixels may be taken."
            )

    # 1. The sources of the detection.
    rows = _catalogue(data - level, segments, mask)
    record["counts"] = {"sources": len(rows)}

    if not rows:
        raise PSFStageError(
            "The segmentation holds no source, so no star can be selected. Detect "
            "the sources of the image first, or select a larger region.",
            record=record,
        )

    # 2. The cuts of the earlier selection.
    pool: list[dict[str, Any]] = []

    for row in rows:
        entry = _entry(row, target_x, target_y, scale)
        candidates.append(entry)
        cut, half_size = _shape_cut(row, shape, settings, segments, mask)
        entry["half_size"] = half_size

        if cut is not None:
            _drop(entry, cut)
            continue

        pool.append(entry)

    _stop_if_empty(pool, "the shape, edge, isolation and no-data cuts", record)

    # 3. The peak in units of the noise of the sky.
    lowest = settings.min_peak_sigma * scale
    low = high = 0

    for entry in pool:
        if entry["peak"] < lowest:
            _drop(entry, "peak_below_minimum")
            low += 1
        elif entry["peak"] > maximum:
            _drop(entry, "peak_above_maximum")
            high += 1

    pool = _kept(pool)

    if not pool:
        top = (
            "no maximum"
            if math.isinf(maximum)
            else f"{maximum:.4g} = {maximum / scale:.4g} s"
        )
        raise PSFStageError(
            "No candidate is left after the cuts of the peak in units of the noise: "
            "the peak above the sky must lie between "
            f"{settings.min_peak_sigma:g} s = {lowest:.4g} and {top} in the units "
            f"of the image (s = {scale:.4g}); {low} candidates lie below and {high} "
            "above. Select a larger region, lower min_peak_sigma, or declare the "
            "maximum peak (max_peak) if the saturation limit is too low.",
            record=_counted(record),
        )

    # 4. The coverage.
    if coverage_map is not None:
        record["coverage"] = _coverage(
            pool, coverage_map, mask, settings, (target_x, target_y), warnings
        )
        pool = _kept(pool)
        _stop_if_empty(pool, "the cuts of the coverage", record)
    else:
        record["coverage"] = None

    # 5. The size class and the order.
    record["psf_size"] = _size_class(
        pool, size_map, exposures, settings, (target_x, target_y), record
    )

    if settings.radius is not None:
        for entry in pool:
            if entry["fate"] == "pool" and entry["distance"] > settings.radius:
                _drop(entry, "radius")

    pool = sorted(_kept(pool), key=lambda entry: (entry["distance"], entry["label"]))
    _stop_if_empty(pool, "the size class and the radius", record)

    # 6. The screen.
    kept = _screen(data - level, pool, settings, record)
    stars = tuple(_star(entry) for entry in kept)
    record = _counted(record)
    record["warnings"] = list(warnings)

    return StarSelection(stars=stars, record=record, warnings=tuple(warnings))


# --- Steps ----------------------------------------------------------------------


def _catalogue(
    data: FloatArray, segments: NDArray[np.int64], mask: NDArray[np.bool_]
) -> list[dict[str, Any]]:
    """Return the rows of the source catalogue of the segmentation."""
    if not np.any(segments > 0):
        return []

    catalogue = SourceCatalog(
        data,
        SegmentationImage(segments),
        mask=mask if np.any(mask) else None,
    )

    return source_catalog_to_candidate_rows(catalogue)


def _entry(
    row: Mapping[str, Any], target_x: float, target_y: float, scale: float
) -> dict[str, Any]:
    """Return the record of one candidate of the catalogue."""
    x = _finite_or_none(row["x"])
    y = _finite_or_none(row["y"])
    peak = _finite_or_none(row["max_value"])
    distance = (
        None if x is None or y is None else math.hypot(x - target_x, y - target_y)
    )

    return {
        "label": int(row["label"]),
        "x": x,
        "y": y,
        "area": _finite_or_none(row["area"]),
        "peak": peak,
        "peak_sigma": None if peak is None else peak / scale,
        "eccentricity": _finite_or_none(row["eccentricity"]),
        "elongation": _finite_or_none(row["elongation"]),
        "semimajor_sigma": _finite_or_none(row["semimajor_sigma"]),
        "semiminor_sigma": _finite_or_none(row["semiminor_sigma"]),
        "flux": _finite_or_none(row["flux"]),
        "distance": distance,
        "half_size": None,
        "fate": "pool",
        "cut": None,
    }


def _shape_cut(
    row: Mapping[str, Any],
    shape: tuple[int, int],
    settings: StarSelectionSettings,
    segments: NDArray[np.int64],
    mask: NDArray[np.bool_],
) -> tuple[str | None, int | None]:
    """Return the cut of the earlier selection that drops a row, and its size.

    The decision is that of the functions of the earlier selection; when a
    row fails, each cut is applied alone, the others relaxed, to name it.
    """
    if not all(math.isfinite(float(row[key])) for key in _MEASURED):
        return "not_measured", None

    actual = {
        "min_area": settings.min_area,
        "max_area": settings.max_area,
        "max_eccentricity": settings.max_eccentricity,
        "max_elongation": settings.max_elongation,
        "edge_margin": settings.edge_margin,
        "galaxy_exclusion_box": (
            None
            if settings.galaxy_exclusion_box is None
            else dict(settings.galaxy_exclusion_box)
        ),
    }
    passes = candidate_row_passes_quality_cuts(dict(row), shape, **_RELAXED | actual)

    if not passes:
        for name, keys in _SHAPE_CUTS:
            alone = {**_RELAXED, **{key: actual[key] for key in keys}}

            if not candidate_row_passes_quality_cuts(dict(row), shape, **alone):
                return name, None

        return "shape", None

    try:
        half_size = estimate_candidate_half_size_from_sigmas(
            float(row["semimajor_sigma"]),
            float(row["semiminor_sigma"]),
            sigma_factor=settings.sigma_factor,
            size_margin=settings.size_margin,
            min_half_size=settings.min_half_size,
            max_half_size=settings.max_half_size,
        )
    except ValueError:
        return "half_size", None

    reach = half_size + settings.isolation_margin
    x, y = float(row["x"]), float(row["y"])

    if not is_isolated_candidate(
        segments, label=int(row["label"]), x=x, y=y, half_size=reach
    ):
        return "isolation", half_size

    if window_holds(mask, x=x, y=y, half_size=reach):
        return "excluded_pixels", half_size

    return None, half_size


def _maximum_peak(
    settings: StarSelectionSettings,
    limit: float | None,
    level: float,
    scale: float,
    record: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the largest peak of a star above the sky, and where it comes from."""
    section: dict[str, Any] = {
        "saturation_limit": limit,
        "sky_level": level,
        "declared_max_peak": settings.max_peak,
    }

    if settings.max_peak is not None:
        value, source = settings.max_peak, "declared max_peak"
    elif limit is not None:
        value, source = limit - level, "the saturation limit less the sky level"

        if value <= 0.0:
            raise PSFStageError(
                f"The saturation limit, {limit:.4g}, lies at or below the sky level, "
                f"{level:.4g}: every star would count as saturated. Check the "
                "saturation limit and the sky level, or declare max_peak.",
                record={**record, "maximum_peak": section},
            )
    elif settings.no_saturation_limit_declared:
        value, source = None, "none: no_saturation_limit_declared"
    else:
        raise PSFStageError(
            "The image has no saturation limit and no maximum peak was declared, "
            "so a saturated star could enter the PSF. Declare max_peak, the largest "
            "peak above the sky in the units of the image, or declare "
            "no_saturation_limit_declared for an image that cannot saturate, which "
            "the record keeps as a limitation.",
            record={**record, "maximum_peak": section},
        )

    section.update(
        value=value,
        value_sigma=None if value is None else value / scale,
        source=source,
    )

    return section


def _coverage(
    pool: list[dict[str, Any]],
    coverage: FloatArray,
    mask: NDArray[np.bool_],
    settings: StarSelectionSettings,
    target: tuple[float, float],
    warnings: list[str],
) -> dict[str, Any]:
    """Apply the cuts of the coverage and return the section of the record."""
    usable = coverage[~mask]
    positive = usable[np.isfinite(usable) & (usable > 0.0)]

    if positive.size == 0:
        raise ValueError(
            "The coverage map holds no positive value outside the excluded pixels."
        )

    lowest, highest = float(positive.min()), float(positive.max())

    if highest == lowest:
        mode, width = highest, 0.0
    else:
        counts, edges = np.histogram(
            positive, bins=COVERAGE_BINS, range=(lowest, highest)
        )
        top = int(np.argmax(counts))
        mode = float(0.5 * (edges[top] + edges[top + 1]))
        width = float(edges[1] - edges[0])

    target_median = _box_median(coverage, *target)
    section: dict[str, Any] = {
        "mode": mode,
        "bins": COVERAGE_BINS,
        "bin_width": width,
        "range": [lowest, highest],
        "target": {
            "box_median": target_median,
            "fraction": None if target_median is None else target_median / mode,
        },
        "rule": (
            "coverage of a candidate = the median of the map in its box of "
            f"{COVERAGE_BOX} x {COVERAGE_BOX} pixels over the mode of the map"
        ),
    }
    fraction = section["target"]["fraction"]

    if settings.min_coverage is not None and (
        fraction is None or fraction < settings.min_coverage
    ):
        fraction_text = "unknown" if fraction is None else f"{fraction:.3f}"
        warnings.append(
            f"The target lies below min_coverage ({fraction_text} of the mode, "
            f"against {settings.min_coverage:g}): the way from the stars needs "
            "stars of the coverage class of the target, which the cut of the "
            "coverage does not keep."
        )

    for entry in pool:
        x, y = entry["x"], entry["y"]
        median = _box_median(coverage, x, y)
        width_eq = FWHM_PER_SIGMA * math.sqrt(
            entry["semimajor_sigma"] * entry["semiminor_sigma"]
        )
        hole = _disc_values(coverage, x, y, CORE_HOLE_RADIUS * width_eq)
        span = _disc_values(coverage, x, y, COVERAGE_RATIO_RADIUS * width_eq)
        numbers: dict[str, Any] = {
            "box_median": median,
            "fraction": None if median is None else median / mode,
            "f_eq": width_eq,
            "core_fraction": (
                None
                if median is None or median <= 0.0 or hole.size == 0
                else float(hole.min()) / median
            ),
            "ratio": (
                None
                if span.size == 0 or float(span.min()) <= 0.0
                else float(span.max()) / float(span.min())
            ),
            "ratio_flag": False,
        }
        entry["coverage"] = numbers

        if settings.min_coverage is not None and (
            numbers["fraction"] is None or numbers["fraction"] < settings.min_coverage
        ):
            _drop(entry, "coverage")
            continue

        if settings.core_coverage_fraction is not None and (
            numbers["core_fraction"] is None
            or numbers["core_fraction"] < settings.core_coverage_fraction
        ):
            _drop(entry, "core_coverage")
            continue

        ratio = numbers["ratio"]
        ratio_limit = settings.coverage_ratio_limit

        if ratio_limit is not None and (ratio is None or ratio > ratio_limit):
            numbers["ratio_flag"] = True
            ratio_text = "unbounded" if ratio is None else f"{ratio:.3f}"
            warnings.append(
                f"The coverage of the star of label {entry['label']} at ({x:.1f}, "
                f"{y:.1f}) changes across it: the ratio of its largest to its "
                f"smallest coverage within {COVERAGE_RATIO_RADIUS:g} F_eq is "
                f"{ratio_text}, above {ratio_limit:g}. It is kept and flagged."
            )

    return section


def _size_class(
    pool: list[dict[str, Any]],
    size_map: FloatArray | None,
    exposures: FloatArray | None,
    settings: StarSelectionSettings,
    target: tuple[float, float],
    record: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Apply the size class of the target and return the section of the record."""
    for entry in pool:
        entry["psf_size"] = None
        entry["psf_size_exposures"] = None

    if size_map is None:
        return None

    tolerance = settings.psfsize_tolerance
    at_target = _pixel_value(size_map, *target)

    if at_target is None or not at_target > 0.0:
        raise PSFStageError(
            f"The map of the size of the PSF holds no positive value at the target "
            f"({target[0]:.1f}, {target[1]:.1f}), so its size class is unknown. "
            "Supply a map that covers the target.",
            record={**record, "psf_size": {"target": at_target}},
        )

    section = {
        "target": at_target,
        "target_exposures": (
            None if exposures is None else _pixel_value(exposures, *target)
        ),
        "tolerance": tolerance,
        "rule": (
            f"stars of the size class of the target: |ln(psfsize / psfsize_target)| "
            f"<= {tolerance:g}, read at the nearest pixel of the map; the class "
            "reads the map of the size of the PSF only, never the sizes of the "
            f"stars; with the slope {PSFSIZE_SIZE_SLOPE:g} of ln s on ln psfsize "
            "measured on the coadds of the Dark Energy Camera, it means about "
            f"+/-{100.0 * PSFSIZE_SIZE_SLOPE * tolerance:.2f} per cent in the size s "
            "of the PSF"
        ),
    }

    for entry in pool:
        value = _pixel_value(size_map, entry["x"], entry["y"])
        entry["psf_size"] = value

        if exposures is not None:
            entry["psf_size_exposures"] = _pixel_value(
                exposures, entry["x"], entry["y"]
            )

        if value is None or not value > 0.0:
            _drop(entry, "psf_size_unknown")
        elif abs(math.log(value / at_target)) > tolerance:
            _drop(entry, "psf_size_class")

    return section


def _screen(
    data: FloatArray,
    pool: list[dict[str, Any]],
    settings: StarSelectionSettings,
    record: dict[str, Any],
) -> list[dict[str, Any]]:
    """Apply the point-source screen, or none, and return the kept candidates."""
    wanted = settings.target_n_candidates

    if settings.screen == "none":
        record["screen"] = None
        record["screen_rule"] = "none"
        kept = pool[:wanted]

        for entry in pool[wanted:]:
            _drop(entry, "beyond_target_n_candidates")
    else:
        record["screen_rule"] = settings.screen
        candidates = [
            PSFCandidate(
                x=entry["x"],
                y=entry["y"],
                label=entry["label"],
                area=entry["area"],
                max_value=entry["peak"],
                flux=entry["flux"],
                eccentricity=entry["eccentricity"],
                elongation=entry["elongation"],
                semimajor_sigma=entry["semimajor_sigma"],
                semiminor_sigma=entry["semiminor_sigma"],
                half_size=entry["half_size"],
            )
            for entry in pool
        ]

        try:
            screened = screen_psf_candidates(
                data,
                candidates,
                min_peak_snr=settings.min_peak_sigma,
                target_n_candidates=wanted,
            )
        except PointSourceScreenError as error:
            raise PSFStageError(
                str(error), record={**_counted(record), "screen": error.record}
            ) from error

        record["screen"] = screened.record
        rows = screened.record["candidates"]
        kept = []

        for entry, row in zip(pool, rows, strict=True):
            if row["kept"]:
                kept.append(entry)
            elif row["reason"] == "member":
                _drop(entry, "beyond_target_n_candidates")
            else:
                _drop(entry, "screen")
                entry["screen_reason"] = row["reason"]

    for entry in kept:
        entry["fate"] = "kept"

    return kept


# --- Helpers --------------------------------------------------------------------


def _drop(entry: dict[str, Any], cut: str) -> None:
    """Record that a cut dropped a candidate."""
    entry["fate"] = "dropped"
    entry["cut"] = cut


def _kept(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the candidates of a pool that no cut dropped."""
    return [entry for entry in pool if entry["fate"] == "pool"]


def _counted(record: dict[str, Any]) -> dict[str, Any]:
    """Return the record with the counts of the fates and of the cuts."""
    counts: dict[str, int] = {"sources": len(record["candidates"])}

    for entry in record["candidates"]:
        key = entry["fate"] if entry["cut"] is None else entry["cut"]
        counts[key] = counts.get(key, 0) + 1

    return {**record, "counts": counts}


def _stop_if_empty(
    pool: list[dict[str, Any]], step: str, record: dict[str, Any]
) -> None:
    """Stop when no candidate is left after a step."""
    if pool:
        return

    counted = _counted(record)
    cuts = {
        key: value
        for key, value in counted["counts"].items()
        if key not in ("sources", "pool")
    }
    raise PSFStageError(
        f"No candidate is left after {step}: of {counted['counts']['sources']} "
        f"sources, the cuts dropped {cuts}. Select a larger region, or relax the "
        "cut that dropped the most candidates; the record holds every candidate "
        "with its cut.",
        record=counted,
    )


def _star(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Return a kept star as the selection holds it."""
    return {
        "label": entry["label"],
        "x": entry["x"],
        "y": entry["y"],
        "half_size": entry["half_size"],
        "peak": entry["peak"],
        "peak_sigma": entry["peak_sigma"],
        "distance": entry["distance"],
        "coverage": entry.get("coverage"),
        "psf_size": entry.get("psf_size"),
        "psf_size_exposures": entry.get("psf_size_exposures"),
    }


def _nearest(x: float, y: float) -> tuple[int, int]:
    """Return the column and the row of the pixel nearest ``(x, y)``."""
    return int(math.floor(x + 0.5)), int(math.floor(y + 0.5))


def _pixel_value(values: FloatArray, x: float, y: float) -> float | None:
    """Return the finite value of a map at the pixel nearest ``(x, y)``."""
    column, row = _nearest(x, y)

    if not (0 <= row < values.shape[0] and 0 <= column < values.shape[1]):
        return None

    return _finite_or_none(values[row, column])


def _box_median(values: FloatArray, x: float, y: float) -> float | None:
    """Return the median of a map in the coverage box about ``(x, y)``."""
    column, row = _nearest(x, y)
    half = COVERAGE_BOX // 2
    box = values[
        max(0, row - half) : max(0, row + half + 1),
        max(0, column - half) : max(0, column + half + 1),
    ]
    finite = box[np.isfinite(box)]

    return float(np.median(finite)) if finite.size else None


def _disc_values(values: FloatArray, x: float, y: float, radius: float) -> FloatArray:
    """Return the finite values of a map at pixels within ``radius`` of ``(x, y)``."""
    reach = int(math.ceil(radius)) + 1
    column, row = _nearest(x, y)
    rows = slice(max(0, row - reach), min(values.shape[0], row + reach + 1))
    columns = slice(max(0, column - reach), min(values.shape[1], column + reach + 1))
    yy, xx = np.mgrid[rows, columns]
    inside = np.hypot(xx - x, yy - y) <= radius
    chosen = values[rows, columns][inside]

    return chosen[np.isfinite(chosen)]


def _check_maps(
    settings: StarSelectionSettings,
    coverage: FloatArray | None,
    size_map: FloatArray | None,
    exposures: FloatArray | None,
) -> None:
    """Check that every setting that needs a map has it, and every map a use."""
    for key in ("min_coverage", "core_coverage_fraction", "coverage_ratio_limit"):
        if getattr(settings, key) is not None and coverage is None:
            raise ValueError(f"settings.{key} needs a coverage map; none was given.")

    if (settings.psfsize_tolerance is None) != (size_map is None):
        raise ValueError(
            "A map of the size of the PSF and settings.psfsize_tolerance go "
            "together: the map selects the stars of the size class of the target "
            "only with a tolerance."
        )

    if exposures is not None and size_map is None:
        raise ValueError(
            "psf_size_exposures goes with a map of the size of the PSF (psf_size)."
        )


def _image(image: ArrayLike) -> FloatArray:
    """Return the image as a float64 array."""
    data = np.asarray(image)

    if data.dtype.kind not in "iuf":
        raise TypeError(f"The image must hold real numbers; got dtype {data.dtype}.")

    if data.ndim != 2 or min(data.shape) < 1:
        raise ValueError(f"The image must be two-dimensional; got {data.shape}.")

    return np.asarray(data, dtype=np.float64)


def _labels(labels: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.int64]:
    """Return the segmentation as an integer array of the shape of the image."""
    values = np.asarray(labels)

    if values.dtype.kind not in "iu":
        raise TypeError(f"labels must hold integers; got dtype {values.dtype}.")

    if values.shape != shape:
        raise ValueError(
            f"labels must have the shape of the image, {shape}; got {values.shape}."
        )

    if np.any(values < 0):
        raise ValueError("labels must not be negative: 0 is the background.")

    return np.asarray(values, dtype=np.int64)


def _mask(excluded: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.bool_]:
    """Return the excluded pixels as a boolean array of the shape of the image."""
    values = np.asarray(excluded)

    if values.dtype != np.bool_:
        raise TypeError(f"excluded must hold booleans; got dtype {values.dtype}.")

    if values.shape != shape:
        raise ValueError(
            f"excluded must have the shape of the image, {shape}; got {values.shape}."
        )

    return values


def _optional_map(
    name: str, values: ArrayLike | None, shape: tuple[int, ...]
) -> FloatArray | None:
    """Return an optional map of the shape of the image as float64."""
    if values is None:
        return None

    array = np.asarray(values)

    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must hold real numbers; got dtype {array.dtype}.")

    if array.shape != shape:
        raise ValueError(
            f"{name} must have the shape of the image, {shape}; got {array.shape}."
        )

    return np.asarray(array, dtype=np.float64)


def _finite_or_none(value: Any) -> float | None:
    """Return a finite float, or None."""
    number = float(value)

    return number if math.isfinite(number) else None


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
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(
        value
    ):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")

    return float(value)


def _count(name: str, value: Any, *, least: int) -> int:
    """Return a validated integer of at least ``least``."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer; got {value!r}.")

    if value < least:
        raise ValueError(f"{name} must be at least {least}; got {value!r}.")

    return int(value)


def _pair(name: str, value: Any) -> tuple[float, float]:
    """Return a validated pair ``(x, y)`` of finite numbers."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a pair (x, y) of numbers.")

    if len(value) != 2:
        raise ValueError(f"{name} must be a pair (x, y); got {len(value)} values.")

    return (_finite(f"{name}[0]", value[0]), _finite(f"{name}[1]", value[1]))


__all__ = [
    "CORE_HOLE_RADIUS",
    "COVERAGE_BINS",
    "COVERAGE_BOX",
    "COVERAGE_RATIO_RADIUS",
    "FWHM_PER_SIGMA",
    "PSFSIZE_SIZE_SLOPE",
    "SCREENS",
    "StarSelection",
    "StarSelectionSettings",
    "rule",
    "select_psf_stars",
]
