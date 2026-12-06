"""The cutout stage of the preparation: where the sky begins.

The stage measures once, on the whole working region, how far the light of
the galaxy reaches, and reads two radii from it:

- the cutout, the pixels of the likelihood, reaches the radius at which the
  galaxy falls below ``data.cutout.light_threshold`` sky scales, 1 by
  default, plus ``data.cutout.sky_margin`` pixels; a fixed cutout keeps its
  declared side, ``data.cutout.size``, and is checked against that radius;
- the noise region, where the sky level, the sky scale and the sky
  correlation are measured, is the working region beyond the radius at which
  the galaxy falls below ``preparation.noise.light_threshold`` sky scales,
  0.3 by default, outside the masks of the sources.

The measurement is the same in both modes:

1. the sources of the working region are detected on the image less a sky
   plane (:func:`baymorph.preparation.detection.detect`), in one pass: the
   plane and the threshold are measured on the whole working region, so the
   light of a galaxy that fills it raises the threshold
   (:data:`DETECTION_THRESHOLD_PASSES`). The detection leaves out the pixels
   without data, those of the curated mask, ``data.mask_path``, and the exact
   zeros of an image whose stored values are continuous, which hold no data
   whatever the size of their area (:func:`baymorph.preparation.masks.zero_pixels`).
   The target segment is selected, with its warnings
   (:func:`baymorph.preparation.target.select_target_segment`), and a warning
   when the target position lies on an exact zero;
2. every other segment is tested against the light of the target (AD-050,
   :func:`baymorph.preparation.contaminants.release_segments`): a segment
   that holds no source above the light level of the target by the local
   excess, ``n_sigma`` times the larger of the noise of the detection and the
   scatter of the smoothed image about the level in bins of radius, is
   released: a piece of the galaxy that the deblending split from it, or a
   peak of the noise that its wings lift above the threshold. The release
   takes two passes (:data:`RELEASE_KEPT_OUT`), both with the ellipse of the
   target segment. The level of the first pass leaves out only the segments
   of the other detections (:data:`RELEASE_LEVEL_MASKS`), so the pieces of
   the target's own detection enter its medians; the second pass keeps the
   ellipse, and so the far sky, of the first, leaves out of its level the
   masks of the first pass and the segments that the first pass kept, so that
   a source kept inside the detection of the target does not lift the level
   about it, and tests every other segment again, finally. Beyond the last
   complete annulus the level of each pass is the plane of the far sky. A
   target segment without any other segment makes no pass. With
   ``preparation.masking.target_sources``, true by default, the last level
   also gives the target sources: compact or bright sources inside the
   target segment, beyond an inner radius about the target position of a few
   widths of a point source in the smoothed image
   (:class:`~baymorph.preparation.contaminants.TargetSources`); the width
   takes the FWHM of the PSF of the header when the header gives a usable
   one, in pixels, or in arcseconds with a pixel scale;
3. the annuli are ellipses about the target position, with the axis ratio and
   the position angle of the release;
4. the far sky is the working region beyond the last complete annulus, with
   every source masked, the released ones included, and its mask grown by
   :data:`MASK_GROWTH_PIXELS` pixels; the plane fitted to it is the reference
   of the profile, its scale is the sky scale of the thresholds, and its inner
   and outer halves must agree, over the angular sectors in which each half
   holds at least :data:`~baymorph.preparation.profile.SECTOR_HALF_SHARE` of
   the pixels: the inner half must not be brighter beyond their errors and
   beyond :data:`~baymorph.preparation.profile.FAR_SKY_FLOOR` sky scales,
   and a difference beyond the errors that does not stop the stage is
   warned. The far sky of the ellipse of each pass gives the level of that
   pass beyond its radius, and that of the last pass is checked: it must
   also hold noise, a scatter between horizontally adjacent pixels of at
   least :data:`NOISE_FREE_RATIO` times its scale about the plane;
5. the profile is the clipped mean of each complete annulus less that plane,
   with the segments that hold a source masked and grown, and the target
   sources masked and grown by
   :data:`~baymorph.preparation.contaminants.TARGET_SOURCE_GROWTH_WIDTHS`
   widths of a point source in the smoothed image, each whole and its growth
   never inside their inner radius, and
   the error of each annulus from its sectors of at least
   :data:`~baymorph.preparation.profile.CALIBRATED_SECTOR_PIXELS` pixels; each
   radius is where the non-increasing fit of the profile crosses its
   threshold, the fit weighing each annulus by the inverse square of its
   error, which is at least the error of a mean of its pixels, with the error
   per pixel calibrated on the sector errors of the annuli nearest in radius
   (:data:`~baymorph.preparation.profile.CALIBRATED_ERROR`,
   :mod:`baymorph.preparation.profile`).

The rules of version 2 of the stage stay as alternatives, reachable through
two keywords of :func:`resolve_cutout`, whose defaults are the rules above,
and through no key of the configuration: the release may make one pass
(:data:`RELEASE_ONE_PASS`), and the non-increasing fit may weigh each annulus
by its sector error, with the median of the others where it has none
(:data:`~baymorph.preparation.profile.MEDIAN_WEIGHT`), with sectors of at
least :data:`~baymorph.preparation.profile.MINIMUM_SECTOR_PIXELS` pixels in
the profile. A rule other than the stage's enters the identity and the record,
and :func:`rule` describes the rules that a call takes.

The pixels of the curated mask and the exact zeros are left out of the
detection, of the profile, of the far sky and of the noise region, not grown,
whatever ``data.mask_mode`` declares, since the modes govern the support of
the likelihood; in the completeness of the annuli they count as masked, not
as outside the image. The profile uses the release whatever
``preparation.masking.contaminant_rule`` declares, since that key, too,
governs the support of the likelihood, while this stage measures where the
light of the galaxy ends.

The stage stops, with the remedy, when the image holds no noise (the
detection finds no scatter about its sky plane, or the far sky no scatter
between adjacent pixels: a mock needs noise added, and an image quantized
more coarsely than its noise, or whose noise is correlated over more than
about 12 pixels, needs the image before that step), when no annulus about the
target is complete, when the far sky is too small or does not spread over
enough directions, when its inner half is brighter than its outer half beyond
both their errors and the floor, when the masks of the other sources leave
the profile no pixel, when the light of the galaxy does not fall below a
threshold within the last complete annulus (the sky is not reached), when the
noise region holds fewer than :data:`MINIMUM_NOISE_PIXELS` pixels, or when the
cutout, centred on the pixel of the target position, exceeds
``data.cutout.max_size`` or leaves the working region.

Two limitations follow from the rule, and every product records them. Under a
large-scale field of the sky (AD-052) the far sky may hold galaxy light at the
level of the field, which no check on the far sky can see. And the release
compares each segment with one median level about one ellipse, and keeps or
releases it whole: isophotes that twist or change their ellipticity keep some
pieces of the galaxy masked, and a source on the envelope of the galaxy stays
masked over its whole segment, which the deblending may extend over the
envelope behind it, out to the edge of the detection.

Positions are zero-based pixels of the whole image, ``x`` along the columns;
the bounds of a cutout are half-open, like those of a working region.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from baymorph.preparation.contaminants import (
    BRIGHT_EXCESS_FACTOR,
    COMPACT_AREA_FACTOR,
    EXCESS_BIN_PIXELS,
    FIRST_PASS_MASKS_AND_KEPT,
    OTHER_DETECTIONS,
    R_IN_WIDTHS,
    TARGET_SOURCE_GROWTH_WIDTHS,
    Release,
    release_segments,
)
from baymorph.preparation.detection import (
    PLANE_CLIP_SIGMA,
    PLANE_MAX_ITERATIONS,
    SMOOTHING_SIGMA,
    Detection,
    check_detection_settings,
    detect,
)
from baymorph.preparation.identity import stage_identity
from baymorph.preparation.masks import CuratedMask, ZeroPixels, zero_pixels
from baymorph.preparation.opening import (
    OpenedObservation,
    psf_fwhm_in_pixels,
    remedy_for_more_image,
)
from baymorph.preparation.profile import (
    AGREEMENT_SIGMA,
    BIN_GROWTH,
    CALIBRATED_ERROR,
    CALIBRATED_SECTOR_PIXELS,
    CALIBRATION_ANNULI,
    CLIP_ITERATIONS,
    CLIP_SIGMA,
    COMPLETE_FRACTION,
    ENCLOSED_NO_DATA_SHARE,
    FAR_SKY_FLOOR,
    FAR_SKY_SECTOR_PIXELS,
    LINEAR_BINS_UNTIL,
    MINIMUM_REFERENCE_PIXELS,
    MINIMUM_SECTOR_PIXELS,
    SECTOR_HALF_SHARE,
    SECTORS,
    WEIGHT_RULES,
    Ellipse,
    Profile,
    ReferenceSky,
    complete_radius,
    elliptical_profile,
    fit_errors,
    grown,
    monotone_fit,
    monotone_radius,
    reference_sky,
)
from baymorph.preparation.store import StageProduct
from baymorph.preparation.target import Target, TargetSegment, select_target_segment
from baymorph.stats.robust import robust_sigma

CUTOUT_STAGE = "cutout"
"""Name of the stage in the product store."""

CUTOUT_VERSION = 4
"""Version of the rules of the stage; raising it changes every identity.
Version 2 releases the segments that hold no source above the light of the
target from the masks of the profile, and leaves the curated mask out of the
detection. Version 3 adds to the release a second pass that keeps the ellipse
of the first and leaves out of its level the segments that the first pass
kept (:data:`RELEASE_KEPT_OUT`), and weighs the non-increasing fit by the
calibrated pixel error, with sectors of at least
:data:`~baymorph.preparation.profile.CALIBRATED_SECTOR_PIXELS` pixels in the
profile (:data:`~baymorph.preparation.profile.CALIBRATED_ERROR`). Version 4
leaves the exact zeros of an image whose stored values are continuous out of
the detection, the far sky, the noise region and the profile, tests the
segments with the local excess, masks the target sources in the profile,
counts the areas without data that the data enclose as masked in the
completeness of the annuli, and stops on an image that holds no noise
(:data:`NOISE_FREE_RATIO`); its detection keeps the threshold of one pass
(:data:`DETECTION_THRESHOLD_PASSES`)."""

DETECTION_THRESHOLD_PASSES = 1
"""Passes of the threshold of the detection
(:func:`~baymorph.preparation.detection.detect`): one, the sky plane and its
scale fitted to the whole smoothed working region, the excluded pixels left
out. The light of a galaxy that fills the region raises that scale, and with
it the threshold and the floor of the local excess of the release: faint
sources about the galaxy may stay undetected, or inside the target segment
without being taken as target sources, and a source on its outskirts may be
detected apart from the target segment. The second pass of the detection,
which measures the threshold on the sky alone, is not taken: it finds more
sources and more pieces of the galaxy, each masked whole and grown by a fixed
number of pixels, and on synthetic galaxies of known parameters injected into
survey images it masked more of the light of small or faint galaxies and
their intervals held the true effective radius less often. It stays an option
of the detection, for masks whose growth follows the light of each source."""

NOISE_FREE_RATIO = 0.1
"""Smallest ratio of the scatter between neighbouring pixels of the far sky to
its scale about its plane: the robust scale (1.4826 times the median absolute
deviation) of the differences of horizontally adjacent pixels, over
``sqrt(2)``, against the scale. Below it the image holds no noise and the
stage stops. For stationary noise of correlation ``rho_1`` between
neighbours the ratio is ``sqrt(1 - rho_1)``: 1 for white noise, 0.86 for a
correlation of 0.254, and below 0.1 only for noise smoothed by a Gaussian
of at least about 5 pixels (``rho_1 = exp(-1 / (4 sigma**2))``). A smooth
image without noise gives a ratio near 0. Noise quantized so coarsely that
more than half of the differences are zero, such as Poisson counts below
about 0.44 per pixel, stops as well."""

_HOLDS_NO_NOISE = "The image holds no noise: add noise to the mock."
"""The start of the message of the stops of an image without noise."""

_COARSELY_QUANTIZED = "The image is quantized more coarsely than its noise."
"""The start of the message of the stop of an image whose far sky holds no
noise because more than half of the differences between its horizontally
adjacent pixels are exactly 0."""

_CROSSING_REMEDY = (
    "Or cover a structure that crosses the galaxy, such as a bad column or a "
    "trail, with a curated mask (data.mask_path)."
)
"""The remedy that the stops of the far sky and of a sky not reached add to
that of more image."""

RELEASE_PASSES = 1
"""Passes of the release of the segments (AD-050) under :data:`RELEASE_ONE_PASS`,
the rule of version 2: one, with the ellipse of the target segment. A second
pass, which measures the ellipse and the light level again with the released
pieces of the detection of the target (the second pass of
:data:`RELEASE_KEPT_OUT` keeps the first ellipse instead), made the radii no
more accurate on synthetic galaxies and cost about 1.4 times the first."""

RELEASE_KEPT_OUT_PASSES = 2
"""Passes of the release of the segments under :data:`RELEASE_KEPT_OUT`, the rule
of the stage: the first, and a second that keeps the ellipse of the first."""

RELEASE_LEVEL_MASKS = OTHER_DETECTIONS
"""What the light level of the first pass of the release leaves out: only the
segments of the other detections. When the target segment is a small piece of
the galaxy, masking its other pieces too leaves the annuli they cover empty,
and the level interpolated across them falls below the light of the galaxy."""

RELEASE_ONE_PASS = "one pass"
"""The rule of the release of version 2, an alternative that
:func:`resolve_cutout` takes: one pass (:data:`RELEASE_PASSES`), with the
ellipse of the target segment and the light level of
:data:`RELEASE_LEVEL_MASKS`."""

RELEASE_KEPT_OUT = "two passes, the second with the kept segments out of its level"
"""The rule of the release of the stage, the default of :func:`resolve_cutout`:
the pass of :data:`RELEASE_ONE_PASS`, then a second pass that keeps its ellipse
and its far sky, leaves out of its light level the masks of the first pass and
the segments that the first pass kept, so that a source kept inside the
detection of the target does not lift the level about it, and tests every
other segment again, finally (:data:`RELEASE_KEPT_OUT_PASSES` passes,
:func:`~baymorph.preparation.contaminants.release_segments` with
``keep_first_ellipse``)."""

RELEASE_RULES = (RELEASE_ONE_PASS, RELEASE_KEPT_OUT)
"""The rules of the release that :func:`resolve_cutout` takes."""

CUTOUT_LIGHT_THRESHOLD = 1.0
"""Default light of the galaxy at the edge of an automatic cutout, in sky
scales: ``data.cutout.light_threshold``."""

NOISE_LIGHT_THRESHOLD = 0.3
"""Default light of the galaxy below which the noise region begins, in sky
scales: ``preparation.noise.light_threshold``."""

MASK_GROWTH_PIXELS = 20.0
"""Growth, in pixels, of the masks of the sources in the profile, the far sky
and the noise region."""

MINIMUM_NOISE_PIXELS = 100_000
"""Fewest pixels of the noise region. On resampled VST-like noise the kernel
sum of the sky correlation scatters by about 5 per cent at this size."""

DEBLEND_CONTRAST = 0.001
"""Smallest fraction of the flux of a detection that a deblended segment
holds."""

WITHOUT_EFFECT = {
    "data.cutout.initial_factor": (
        "the automatic cutout follows the light of the galaxy, measured once on "
        "the working region, with no preliminary cutout"
    ),
}
"""Keys that 0.6 used and that have no effect here, with the reason."""

FAR_SKY_LIMITATION = (
    "The far sky lies beyond the last complete annulus. Galaxy light left there "
    "at the level of the large-scale field of the sky (AD-052) is invisible to "
    "every check on the far sky, and the profile, the radii and the noise region "
    "are measured against it. Galaxy light that leaves the inner half of the far "
    "sky brighter than its outer half by less than the floor of the check passes "
    "it; an envelope that falls more slowly than the radius to the power -2.5 "
    "leaves more than about three times that floor in the plane of the far sky."
)
"""The limitation that every product of the stage records."""

RELEASE_LIMITATION = (
    "The masks of the profile hold the segments that hold a source above the "
    "light of the target, a median level about one ellipse (AD-050): isophotes "
    "that twist or change their ellipticity keep some pieces of the galaxy "
    "masked, and a source on the envelope of the galaxy is masked over its whole "
    "segment, which the deblending may extend over the envelope behind it, out "
    "to the edge of the detection."
)
"""The limitation of the release that every product of the stage records."""

AUTOMATIC_CUTOUT_LIMITATION = (
    "The automatic cutout holds the galaxy out to where its light falls below the "
    "threshold of the cutout, plus the margin: a model fitted to it is "
    "constrained by the light within it, and the light of an envelope beyond it "
    "does not constrain the model."
)
"""The limitation that the products of an automatic cutout record."""


def rule(
    release_rule: str = RELEASE_KEPT_OUT, weight_rule: str = CALIBRATED_ERROR
) -> dict[str, Any]:
    """Return the constants of the rules of the stage, as its records give them.

    Parameters
    ----------
    release_rule : str, default=RELEASE_KEPT_OUT
        The rule of the release, one of :data:`RELEASE_RULES`.
    weight_rule : str, default=CALIBRATED_ERROR
        The rule of the weights of the non-increasing fit, one of
        :data:`~baymorph.preparation.profile.WEIGHT_RULES`.

    Returns
    -------
    dict
        The rules that a call of :func:`resolve_cutout` with these rules
        takes, which its record holds and its identity covers: with the
        defaults, the rules of version 4 of the stage. A rule of version 2
        changes the entries of its own rule: :data:`RELEASE_ONE_PASS` makes
        :data:`RELEASE_PASSES` passes and no second pass, and
        :data:`~baymorph.preparation.profile.MEDIAN_WEIGHT` takes sectors of
        at least :data:`~baymorph.preparation.profile.MINIMUM_SECTOR_PIXELS`
        pixels and no calibration.

    Raises
    ------
    ValueError
        If a rule is not one of the stage.
    """
    _check_rules(release_rule, weight_rule)
    kept_out = release_rule == RELEASE_KEPT_OUT
    calibrated = weight_rule == CALIBRATED_ERROR

    return {
        "detection_threshold": (
            "one pass: the plane and the scale of the whole smoothed working "
            "region, the excluded pixels left out"
        ),
        "detection_threshold_passes": DETECTION_THRESHOLD_PASSES,
        "detection_leaves_out": (
            "the pixels without data, the curated mask and the exact zeros of an "
            "image of continuous values or quantized with subtractive dither (the "
            "zeros of an image of integers, of counts or quantized without dither "
            "stay data)"
        ),
        "far_sky": "beyond the last complete annulus",
        "radius": "where the non-increasing fit of the profile crosses a threshold",
        "profile_masks": (
            "the segments that hold a source above the light level of the target, "
            "whole, grown; the target sources, whole, grown, their growth never "
            "inside their inner radius; the curated mask and the zeros, not grown"
        ),
        "release_passes": RELEASE_KEPT_OUT_PASSES if kept_out else RELEASE_PASSES,
        "release_level_first_pass_leaves_out": RELEASE_LEVEL_MASKS,
        "release_second_pass_keeps": (
            "the ellipse of the first pass and its far sky" if kept_out else None
        ),
        "release_level_second_pass_leaves_out": (
            FIRST_PASS_MASKS_AND_KEPT if kept_out else None
        ),
        "release_level_beyond_the_last_complete_annulus": "the plane of the far sky",
        "release_excess": (
            "the local excess: n_sigma times the larger of the noise of the "
            "detection and the robust scale of the smoothed image less the level, "
            "in bins of radius, inside the radius of the far sky, and n_sigma times "
            "the noise beyond it"
        ),
        "release_excess_bin_pixels": EXCESS_BIN_PIXELS,
        "target_sources": (
            "the compact or bright sources inside the target segment beyond an "
            "inner radius about the target position, when "
            "preparation.masking.target_sources is true"
        ),
        "target_source_inner_radius_widths": R_IN_WIDTHS,
        "target_source_compact_area_factor": COMPACT_AREA_FACTOR,
        "target_source_bright_excess_factor": BRIGHT_EXCESS_FACTOR,
        "target_source_growth_widths": TARGET_SOURCE_GROWTH_WIDTHS,
        "far_sky_sector_half_share": SECTOR_HALF_SHARE,
        "far_sky_minimum_sector_pixels": FAR_SKY_SECTOR_PIXELS,
        "mask_growth_pixels": MASK_GROWTH_PIXELS,
        "minimum_noise_pixels": MINIMUM_NOISE_PIXELS,
        "minimum_far_sky_pixels": MINIMUM_REFERENCE_PIXELS,
        "agreement_sigma": AGREEMENT_SIGMA,
        "far_sky_floor_sky_scales": FAR_SKY_FLOOR,
        "noise_free_check": (
            "in the far sky, the robust scale of the differences of horizontally "
            "adjacent pixels over sqrt(2), against the scale about its plane"
        ),
        "noise_free_ratio": NOISE_FREE_RATIO,
        "complete_fraction": COMPLETE_FRACTION,
        "enclosed_no_data_share": ENCLOSED_NO_DATA_SHARE,
        "linear_bins_until": LINEAR_BINS_UNTIL,
        "bin_growth": BIN_GROWTH,
        "clip_sigma": CLIP_SIGMA,
        "clip_iterations": CLIP_ITERATIONS,
        "sectors": SECTORS,
        "minimum_sector_pixels": (
            CALIBRATED_SECTOR_PIXELS if calibrated else MINIMUM_SECTOR_PIXELS
        ),
        "fit_weights": weight_rule,
        "calibration_annuli": CALIBRATION_ANNULI if calibrated else None,
        "deblend_contrast": DEBLEND_CONTRAST,
        "smoothing_sigma": SMOOTHING_SIGMA,
        "plane_clip_sigma": PLANE_CLIP_SIGMA,
        "plane_max_iterations": PLANE_MAX_ITERATIONS,
    }


# --- The product --------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Cutout:
    """The product of the cutout stage.

    Parameters
    ----------
    mode : {"auto", "fixed"}
        How the side was set: from the light of the galaxy, or declared.
    xmin, xmax, ymin, ymax : int
        The bounds of the cutout, half-open, in pixels of the whole image.
    origin : tuple of int
        The pixel ``(x, y)`` of the whole image at the first element of the
        arrays of the working region.
    ellipse : Ellipse
        The annuli, about the target position, in pixels of the working
        region.
    detection : Detection
        The sources of the working region.
    selection : TargetSegment
        The target segment and how it was selected.
    release : Release
        The segments that hold a source above the light of the target, which
        the profile masks, those it releases, and the target sources.
    curated : CuratedMask or None
        The curated mask on the working region, when one is declared.
    reference : ReferenceSky
        The far sky, whose plane is given about the target position.
    profile : Profile
        The light of the galaxy on the annuli, less the plane of the far sky.
    excess : ndarray
        The profile in sky scales, the scale of the far sky.
    fitted : ndarray
        The non-increasing fit of ``excess``; NaN on the annuli that do not
        count.
    cutout_radius : float or None
        The radius at which the fit falls below the threshold of the cutout;
        None only for a fixed cutout of a galaxy whose light does not fall
        below it.
    noise_radius : float
        The radius at which the fit falls below the threshold of the noise
        region.
    noise_pixels : int
        The pixels of the noise region.
    warnings : tuple of str
        What the stage records and shows.
    identity : str
        Identity of the product.
    record : Mapping
        What the stage measured and decided, JSON-serializable.
    release_rule : str, default=RELEASE_KEPT_OUT
        The rule of the release, one of :data:`RELEASE_RULES`; the default is
        the stage's.
    weight_rule : str, default=CALIBRATED_ERROR
        The rule of the weights of the non-increasing fit, one of
        :data:`~baymorph.preparation.profile.WEIGHT_RULES`; the default is the
        stage's.
    """

    mode: str
    xmin: int
    xmax: int
    ymin: int
    ymax: int
    origin: tuple[int, int]
    ellipse: Ellipse
    detection: Detection = field(repr=False)
    selection: TargetSegment = field(repr=False)
    release: Release = field(repr=False)
    curated: CuratedMask | None = field(repr=False)
    reference: ReferenceSky = field(repr=False)
    profile: Profile = field(repr=False)
    excess: NDArray[np.float64] = field(repr=False)
    fitted: NDArray[np.float64] = field(repr=False)
    cutout_radius: float | None
    noise_radius: float
    noise_pixels: int
    warnings: tuple[str, ...]
    identity: str
    record: Mapping[str, Any] = field(repr=False)
    release_rule: str = field(default=RELEASE_KEPT_OUT, repr=False)
    weight_rule: str = field(default=CALIBRATED_ERROR, repr=False)

    @property
    def shape(self) -> tuple[int, int]:
        """tuple of int : Shape of the cutout as ``(ny, nx)``."""
        return (self.ymax - self.ymin, self.xmax - self.xmin)

    @property
    def bounds(self) -> dict[str, int]:
        """dict : The bounds of the cutout in pixels of the whole image."""
        return {
            "xmin": self.xmin,
            "xmax": self.xmax,
            "ymin": self.ymin,
            "ymax": self.ymax,
        }

    def product(self) -> StageProduct:
        """Return the product of the stage, for the product store.

        The profile is saved as arrays and the map of the sources of the
        working region as an image, ``segments``; the pixels follow from the
        file, whose content the identity covers. Under the calibrated pixel
        error, the arrays also hold the scatter of the pixels of each annulus,
        ``profile_scatter``.
        """
        profile = self.profile
        arrays = {
            "profile_inner": profile.inner,
            "profile_outer": profile.outer,
            "profile_value": profile.value,
            "profile_error": profile.error,
            "profile_used": profile.used,
            "profile_in_image": profile.in_image,
            "profile_unbounded": profile.unbounded,
            "profile_complete": profile.complete,
            "profile_excess": self.excess,
            "profile_fit": self.fitted,
        }

        if self.weight_rule == CALIBRATED_ERROR:
            arrays["profile_scatter"] = profile.scatter

        return StageProduct(
            stage=CUTOUT_STAGE,
            version=CUTOUT_VERSION,
            identity=self.identity,
            record=dict(self.record),
            arrays=arrays,
            images={"segments": self.detection.labels},
        )


# --- The masks of the sky -----------------------------------------------------


def source_mask(
    labels: ArrayLike, no_data: ArrayLike, curated: ArrayLike | None = None
) -> NDArray[np.bool_]:
    """Return every source with its mask grown, and the pixels left out.

    Parameters
    ----------
    labels : array-like of int
        A map of segments, 0 where there is no source.
    no_data : array-like of bool
        The pixels without data, of the same shape.
    curated : array-like of bool, optional
        The pixels left out like the curated mask, of the same shape: the
        cutout stage passes the curated mask together with the exact zeros
        (:func:`baymorph.preparation.masks.zero_pixels`).

    Returns
    -------
    ndarray of bool
        The pixels left out of the far sky and of the noise region: every
        segment grown by :data:`MASK_GROWTH_PIXELS`, and the pixels without
        data and those of ``curated``, which are not grown.
    """
    sources = np.asarray(labels) > 0
    missing = np.asarray(no_data, dtype=bool)

    if missing.shape != sources.shape:
        raise ValueError(
            f"The pixels without data have the shape {missing.shape}, the map of "
            f"segments {sources.shape}."
        )

    masked = grown(sources, MASK_GROWTH_PIXELS) | missing

    if curated is not None:
        declared = np.asarray(curated, dtype=bool)

        if declared.shape != sources.shape:
            raise ValueError(
                f"The curated mask has the shape {declared.shape}, the map of "
                f"segments {sources.shape}."
            )

        masked |= declared

    return masked


def noise_region(
    masked: ArrayLike, ellipse: Ellipse, radius: float
) -> NDArray[np.bool_]:
    """Return the noise region: the pixels at ``radius`` and beyond, unmasked.

    Parameters
    ----------
    masked : array-like of bool
        The pixels left out, as :func:`source_mask` gives them.
    ellipse : Ellipse
        The annuli, in pixels of the array.
    radius : float
        The radius at which the noise region begins, along the major axis.

    Returns
    -------
    ndarray of bool
        The pixels of the noise region.
    """
    out = np.asarray(masked, dtype=bool)
    radii, _ = ellipse.coordinates(out.shape)

    return (radii >= float(radius)) & ~out


# --- The stage ----------------------------------------------------------------


def resolve_cutout(
    opened: OpenedObservation,
    target: Target,
    *,
    mode: str,
    size: int | None = None,
    min_size: int | None = None,
    max_size: int | None = None,
    sky_margin: float = 20.0,
    cutout_threshold: float = CUTOUT_LIGHT_THRESHOLD,
    noise_threshold: float = NOISE_LIGHT_THRESHOLD,
    n_sigma: float = 3.0,
    n_pixels: int = 20,
    n_levels: int = 32,
    without_effect: Sequence[str] = (),
    curated: CuratedMask | None = None,
    release_rule: str = RELEASE_KEPT_OUT,
    weight_rule: str = CALIBRATED_ERROR,
    target_sources: bool = True,
) -> Cutout:
    """Measure where the sky begins and set the cutout, as the cutout stage.

    Parameters
    ----------
    opened : OpenedObservation
        The product of the opening.
    target : Target
        The product of the target stage, checked against the same pixels.
    mode : {"auto", "fixed"}
        ``data.cutout.mode``: the side from the light of the galaxy, or the
        declared side.
    size : int, optional
        ``data.cutout.size``, the side of a fixed cutout, in pixels.
    min_size, max_size : int, optional
        ``data.cutout.min_size`` and ``data.cutout.max_size``, the smallest
        and the largest side of an automatic cutout, in pixels.
    sky_margin : float, default=20.0
        ``data.cutout.sky_margin``, the pixels of sky beyond the radius of the
        cutout.
    cutout_threshold : float, default=CUTOUT_LIGHT_THRESHOLD
        ``data.cutout.light_threshold``, in sky scales.
    noise_threshold : float, default=NOISE_LIGHT_THRESHOLD
        ``preparation.noise.light_threshold``, in sky scales.
    n_sigma, n_pixels, n_levels : float, int, int
        ``preparation.detection``, the settings of the detection.
    without_effect : sequence of str, default=()
        Keys of :data:`WITHOUT_EFFECT` that the configuration declares; each
        is warned and recorded.
    curated : CuratedMask, optional
        The curated mask of the observation, read on the same working region
        (:func:`baymorph.preparation.masks.read_curated_mask`).
    release_rule : str, default=RELEASE_KEPT_OUT
        The rule of the release, one of :data:`RELEASE_RULES`; the default is
        the rule of the stage. :data:`RELEASE_KEPT_OUT` makes a first pass,
        then a second pass that keeps its ellipse and its far sky and leaves
        out of its level the masks of the first pass and the segments that
        the first pass kept; :data:`RELEASE_ONE_PASS`, the rule of version 2,
        makes the first pass alone. No key of the configuration sets it.
    weight_rule : str, default=CALIBRATED_ERROR
        The rule of the weights of the non-increasing fit of the profile, one
        of :data:`~baymorph.preparation.profile.WEIGHT_RULES`
        (:func:`~baymorph.preparation.profile.fit_errors`); the default is the
        rule of the stage. Under
        :data:`~baymorph.preparation.profile.CALIBRATED_ERROR`, the sectors of
        the profile hold at least
        :data:`~baymorph.preparation.profile.CALIBRATED_SECTOR_PIXELS` pixels,
        the fit and both radii weigh each annulus by its calibrated pixel
        error, and the product holds ``profile_scatter``. Under
        :data:`~baymorph.preparation.profile.MEDIAN_WEIGHT`, the rule of
        version 2, the sectors hold at least
        :data:`~baymorph.preparation.profile.MINIMUM_SECTOR_PIXELS` pixels and
        an annulus without a sector error takes the median of the others. The
        far sky keeps its own floor under either rule. No key of the
        configuration sets it.
    target_sources : bool, default=True
        ``preparation.masking.target_sources``: whether the release finds the
        compact sources inside the target segment, beyond an inner radius
        about the target position, which the profile masks
        (:class:`~baymorph.preparation.contaminants.TargetSources`). The
        width of a point source takes the FWHM of the PSF of the header,
        ``psf_fwhm``, when it is usable and in pixels, or in arcseconds with a
        pixel scale of the opening; otherwise the inner radius takes the width
        of the peak of the target alone, and the compactness the width of the
        smoothing.

    Returns
    -------
    Cutout
        The cutout, the two radii, the measurement behind them, the identity
        and the record. ``target_sources`` and the FWHM of the PSF in pixels
        that the release took enter the identity; a rule other than the
        stage's enters it by its name, besides its constants in :func:`rule`.
        The record states both rules and how the weights of the fit were
        set, the threshold of the detection, the zeros, the FWHM of the PSF
        and why it was or was not taken, and the check of the noise.

    Raises
    ------
    TypeError
        If ``opened``, ``target`` or ``curated`` is not the product of its
        stage.
    ValueError
        If a setting or a rule is not valid, the target or the curated mask
        was checked against other pixels, the image holds no noise, no source
        lies at the target position, or the stage stops (see the module
        docstring).
    """
    if not isinstance(opened, OpenedObservation):
        raise TypeError(
            "resolve_cutout takes the OpenedObservation of the opening stage, not "
            f"{type(opened).__name__}."
        )

    if not isinstance(target, Target):
        raise TypeError(
            "resolve_cutout takes the Target of the target stage, not "
            f"{type(target).__name__}."
        )

    if target.image_identity != opened.image_identity:
        raise ValueError(
            "The target position was checked against other pixels than those of "
            "this opening: run the target stage on this opening."
        )

    if curated is not None:
        if not isinstance(curated, CuratedMask):
            raise TypeError(
                "resolve_cutout takes the CuratedMask of read_curated_mask, not "
                f"{type(curated).__name__}."
            )

        if curated.region != opened.region or curated.pixels.shape != (
            opened.pixels.shape
        ):
            raise ValueError(
                "The curated mask was read on another working region than that of "
                "this opening: read it on this opening."
            )

    settings = _checked_settings(
        mode=mode,
        size=size,
        min_size=min_size,
        max_size=max_size,
        sky_margin=sky_margin,
        cutout_threshold=cutout_threshold,
        noise_threshold=noise_threshold,
        n_sigma=n_sigma,
        n_pixels=n_pixels,
        n_levels=n_levels,
        target_sources=target_sources,
    )
    declared = _checked_without_effect(without_effect)
    _check_rules(release_rule, weight_rule)
    image = opened.pixels
    no_data = opened.no_data
    region = opened.region
    origin = (0, 0) if region is None else (region.xmin, region.ymin)
    area = _area(opened)
    remedy = remedy_for_more_image(opened)
    # The stops for want of sky state the share of the pixels without data,
    # and name a structure across the galaxy beside the want of image.
    sky_area = (
        f"{area} ({100.0 * np.count_nonzero(no_data) / no_data.size:.1f} % of its "
        "pixels hold no data)"
    )
    sky_remedy = f"{remedy} {_CROSSING_REMEDY}"

    if settings["mode"] == "fixed":
        # A declared side that cannot fit stops before the detection.
        _check_inside(settings, settings["size"], None, target, opened)

    curated_pixels = None if curated is None else curated.pixels
    zeros = zero_pixels(opened)
    on_zero = bool(zeros.pixels[target.row - origin[1], target.column - origin[0]])
    zero_target = (
        f"The target position lies on an exact zero of the image, ({target.column}, "
        f"{target.row}), which the detection leaves out as a pixel without data: "
        "the target segment is the nearest one, and the width of the peak of the "
        "target, which sets the inner radius of the target sources, is read at its "
        "nearest pixel."
    )
    # The curated mask and the zeros are left out of the detection, the far
    # sky, the noise region and the profile, not grown; in the completeness
    # of the annuli they count as masked, not as outside the image.
    left_out = zeros.pixels if curated_pixels is None else curated_pixels | zeros.pixels
    detection = detect(
        image,
        excluded=no_data | left_out,
        n_sigma=settings["detection"]["n_sigma"],
        n_pixels=settings["detection"]["n_pixels"],
        n_levels=settings["detection"]["n_levels"],
        contrast=DEBLEND_CONTRAST,
        threshold_passes=DETECTION_THRESHOLD_PASSES,
    )

    if not detection.noise > 0.0:
        # Before the target segment is selected, so that a flat image without
        # noise stops with the same message as a galaxy without noise.
        raise ValueError(
            f"{_HOLDS_NO_NOISE} The detection finds no scatter about the sky "
            f"plane in {area}, and so no source, while a sky with noise always "
            "scatters."
        )

    on_curated = curated_pixels is not None and bool(
        curated_pixels[target.row - origin[1], target.column - origin[0]]
    )
    curated_target = (
        f"The target position lies on a pixel of the curated mask (data.mask_path), "
        f"({target.column}, {target.row}), which the detection leaves out: the "
        "non-zero pixels of a curated mask are excluded, so a mask whose 1 marks "
        "the good pixels must be inverted."
    )

    try:
        selection = select_target_segment(
            detection.labels,
            target.position,
            parents=detection.parents,
            flux=detection.smoothed,
            origin=origin,
        )
    except ValueError as error:
        causes = [
            cause
            for cause, holds in ((curated_target, on_curated), (zero_target, on_zero))
            if holds
        ]

        if causes:
            raise ValueError(" ".join([str(error), *causes])) from error

        raise

    labels = detection.labels
    masked = source_mask(labels, no_data, left_out)
    skies: dict[Ellipse, tuple[ReferenceSky, NDArray[np.bool_]]] = {}

    def far_sky(ellipse: Ellipse) -> ReferenceSky:
        # The far sky of each ellipse is measured once: the release reads its
        # plane for the light level, the profile its plane and its scale.
        if ellipse not in skies:
            skies[ellipse] = _far_sky(
                image, masked, ellipse, no_data, target, sky_area, sky_remedy
            )

        return skies[ellipse][0]

    psf = psf_fwhm_in_pixels(opened)

    if release_rule == RELEASE_ONE_PASS:
        release = release_segments(
            detection,
            selection.label,
            image,
            x0=target.x - origin[0],
            y0=target.y - origin[1],
            passes=RELEASE_PASSES,
            level_masks=RELEASE_LEVEL_MASKS,
            far_sky=far_sky,
            target_sources=settings["target_sources"],
            psf_fwhm=psf["pixels"],
        )
    else:
        # The rule of the stage: the first pass is that of RELEASE_ONE_PASS;
        # the second keeps its ellipse, and so its far sky, and leaves the
        # kept segments out of its level.
        release = release_segments(
            detection,
            selection.label,
            image,
            x0=target.x - origin[0],
            y0=target.y - origin[1],
            passes=RELEASE_KEPT_OUT_PASSES,
            level_masks=RELEASE_LEVEL_MASKS,
            far_sky=far_sky,
            keep_first_ellipse=True,
            target_sources=settings["target_sources"],
            psf_fwhm=psf["pixels"],
        )

    ellipse = release.ellipse
    others = grown(release.kept_segments(labels), MASK_GROWTH_PIXELS) | left_out
    sources = 0 if release.target_sources is None else release.target_sources.count

    if release.target_sources is not None:
        # Whole, and grown, but the growth never inside their inner radius.
        others |= release.target_sources.mask(release.target_sources.growth)

    reference = far_sky(ellipse)
    far_region = skies[ellipse][1]
    far_pixels = int(np.count_nonzero(far_region))
    far_radius = reference.radius
    # A far sky without noise stops here, before any check that its scale
    # would mislead.
    noise_check = _check_noise(image, far_region, reference.scale, far_radius)
    far_sky_warning = _check_far_sky(reference, far_radius, remedy)
    # The far sky keeps its own floor of the sectors under either rule of the
    # weights; the profile takes the floor of the rule.
    profile = elliptical_profile(
        image,
        others,
        ellipse,
        plane=reference.plane,
        no_data=no_data,
        sector_pixels=(
            CALIBRATED_SECTOR_PIXELS
            if weight_rule == CALIBRATED_ERROR
            else MINIMUM_SECTOR_PIXELS
        ),
    )
    excess = profile.value / reference.scale
    fitted = monotone_fit(profile, excess, weights=weight_rule)

    if not np.any(np.isfinite(fitted)):
        raise ValueError(
            "The profile of the galaxy holds no pixel on its complete annuli: the "
            f"masks of the {len(release.kept)} segments that hold a source above "
            f"the light of the galaxy, grown by {MASK_GROWTH_PIXELS:g} pixels"
            + ("" if sources == 0 else f", those of the {sources} target sources")
            + ("" if not np.any(zeros.pixels) else ", the zeros")
            + (
                ""
                if curated_pixels is None
                else ", and the curated mask (data.mask_path)"
            )
            + f", cover them. {remedy}"
        )

    _, weighting = fit_errors(profile, excess, weights=weight_rule)
    cutout_radius = monotone_radius(
        profile, excess, settings["cutout_threshold"], weights=weight_rule
    )
    noise_radius = monotone_radius(
        profile, excess, settings["noise_threshold"], weights=weight_rule
    )

    if noise_radius is None:
        raise ValueError(
            _sky_not_reached(
                "noise region",
                "preparation.noise.light_threshold",
                settings["noise_threshold"],
                far_radius,
                fitted,
                sky_area,
                sky_remedy,
            )
        )

    if settings["mode"] == "auto" and cutout_radius is None:
        raise ValueError(
            _sky_not_reached(
                "automatic cutout",
                "data.cutout.light_threshold",
                settings["cutout_threshold"],
                far_radius,
                fitted,
                sky_area,
                sky_remedy,
            )
        )

    noise_pixels = int(np.count_nonzero(noise_region(masked, ellipse, noise_radius)))

    if noise_pixels < MINIMUM_NOISE_PIXELS:
        raise ValueError(
            f"The noise region, the pixels of {area} beyond {noise_radius:.0f} "
            "pixels from the target position along the major axis, where the "
            f"galaxy falls below {settings['noise_threshold']:g} sky scales "
            f"(preparation.noise.light_threshold), holds {noise_pixels} pixels "
            f"outside the masks of the sources, fewer than the "
            f"{MINIMUM_NOISE_PIXELS} that the sky scale and the sky correlation "
            f"need. {remedy}"
        )

    warnings = list(selection.warnings)

    if detection.threshold_warning is not None:
        warnings.append(detection.threshold_warning)

    if zeros.warning is not None:
        warnings.append(zeros.warning)

    if curated is not None:
        warnings.extend(curated.warnings)

    if on_curated:
        warnings.append(curated_target)

    if on_zero:
        warnings.append(zero_target)

    if far_sky_warning is not None:
        warnings.append(far_sky_warning)

    margin = settings["sky_margin"]
    needed = (
        None if cutout_radius is None else 2 * math.ceil(cutout_radius + margin) + 1
    )

    if settings["mode"] == "auto":
        side = (
            needed
            if settings["min_size"] is None
            else max(needed, settings["min_size"])
        )

        if settings["max_size"] is not None and needed > settings["max_size"]:
            raise ValueError(
                f"The automatic cutout needs a side of {needed} pixels: the galaxy "
                f"falls below {settings['cutout_threshold']:g} sky scales "
                f"{cutout_radius:.1f} pixels from the target position along the "
                f"major axis, and the margin adds {margin:g} pixels. "
                f"data.cutout.max_size allows {settings['max_size']}: raise it, "
                "or declare a fixed cutout, data.cutout.size."
            )
    else:
        side = settings["size"]

        if needed is None:
            warnings.append(
                "The light of the galaxy does not fall below "
                f"{settings['cutout_threshold']:g} sky scales "
                "(data.cutout.light_threshold) within the last complete annulus, so "
                f"the fixed cutout of {side} pixels is not checked against it."
            )
        elif side < needed:
            warnings.append(
                f"The fixed cutout of {side} pixels is smaller than the {needed} "
                "pixels that hold the galaxy out to where it falls below "
                f"{settings['cutout_threshold']:g} sky scales, {cutout_radius:.1f} "
                "pixels from the target position along the major axis, plus the "
                f"margin of {margin:g} pixels: it cuts light of the galaxy above "
                "that level."
            )

    xmin, xmax, ymin, ymax = _check_inside(settings, side, needed, target, opened)

    for key in declared:
        warnings.append(
            f"{key} has no effect: {WITHOUT_EFFECT[key]}. Remove it from the "
            "configuration; a later version will refuse it."
        )

    rows = slice(ymin - origin[1], ymax - origin[1])
    columns = slice(xmin - origin[0], xmax - origin[0])
    upstream = {"image": opened.image_identity, "target": target.identity}

    if curated is not None:
        upstream["curated_mask"] = curated.identity

    # The FWHM of the PSF that the release took follows from the header, the
    # header conventions and the pixel scale, which the identity of the
    # pixels does not cover.
    identity_settings = {
        **settings,
        "rule": rule(release_rule, weight_rule),
        "without_effect": list(declared),
        "psf_fwhm_pixels": psf["pixels"],
    }

    # A rule other than the stage's enters the identity by its name too, so
    # that no two combinations of the rules share an identity; the rules of
    # the stage add no name to it.
    if release_rule != RELEASE_KEPT_OUT:
        identity_settings["release_rule"] = release_rule

    if weight_rule != CALIBRATED_ERROR:
        identity_settings["weight_rule"] = weight_rule

    identity = stage_identity(
        stage=CUTOUT_STAGE,
        version=CUTOUT_VERSION,
        settings=identity_settings,
        upstream=upstream,
    )
    record = _record(
        settings=settings,
        declared=declared,
        opened=opened,
        target=target,
        origin=origin,
        bounds={"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax},
        side=side,
        needed=needed,
        no_data_in_cutout=int(np.count_nonzero(no_data[rows, columns])),
        detection=detection,
        selection=selection,
        release=release,
        curated=curated,
        ellipse=ellipse,
        reference=reference,
        profile=profile,
        fitted=fitted,
        cutout_radius=cutout_radius,
        noise_radius=noise_radius,
        noise_pixels=noise_pixels,
        far_pixels=far_pixels,
        warnings=warnings,
        release_rule=release_rule,
        weight_rule=weight_rule,
        weighting=weighting,
        zeros=zeros,
        psf=psf,
        noise_check=noise_check,
    )

    for array in (excess, fitted):
        array.flags.writeable = False

    return Cutout(
        mode=settings["mode"],
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        origin=origin,
        ellipse=ellipse,
        detection=detection,
        selection=selection,
        release=release,
        curated=curated,
        reference=reference,
        profile=profile,
        excess=excess,
        fitted=fitted,
        cutout_radius=cutout_radius,
        noise_radius=noise_radius,
        noise_pixels=noise_pixels,
        warnings=tuple(warnings),
        identity=identity,
        record=record,
        release_rule=release_rule,
        weight_rule=weight_rule,
    )


def cutout_from_settings(
    settings: Any,
    opened: OpenedObservation,
    target: Target,
    curated: CuratedMask | None = None,
) -> Cutout:
    """Run the cutout stage with the settings of a configuration.

    Parameters
    ----------
    settings : PreparationSettings
        The configuration as :func:`baymorph.preparation.schema.
        read_preparation_settings` reads it.
    opened : OpenedObservation
        The product of the opening.
    target : Target
        The product of the target stage.
    curated : CuratedMask, optional
        The curated mask that ``data.mask_path`` declares, as
        :func:`baymorph.preparation.masks.curated_from_settings` reads it.

    Returns
    -------
    Cutout
        As :func:`resolve_cutout`; a key of :data:`WITHOUT_EFFECT` that the
        configuration declares is warned and recorded.

    Raises
    ------
    ValueError
        As :func:`resolve_cutout`, or if the curated mask is missing while the
        configuration declares one, or given while it declares none.
    """
    declared = tuple(
        key for key in WITHOUT_EFFECT if settings.sources.get(key) == "user"
    )
    path = settings.get("data.mask_path")

    if path is not None and curated is None:
        raise ValueError(
            f"The configuration declares a curated mask, data.mask_path: {path}. "
            "Read it with baymorph.preparation.masks.curated_from_settings and pass "
            "it to the cutout stage."
        )

    if path is None and curated is not None:
        raise ValueError(
            "A curated mask was given to the cutout stage, but the configuration "
            "declares none in data.mask_path."
        )

    return resolve_cutout(
        opened,
        target,
        mode=settings.get("data.cutout.mode"),
        size=settings.get("data.cutout.size"),
        min_size=settings.get("data.cutout.min_size"),
        max_size=settings.get("data.cutout.max_size"),
        sky_margin=settings.get("data.cutout.sky_margin"),
        cutout_threshold=settings.get("data.cutout.light_threshold"),
        noise_threshold=settings.get("preparation.noise.light_threshold"),
        n_sigma=settings.get("preparation.detection.n_sigma"),
        n_pixels=settings.get("preparation.detection.n_pixels"),
        n_levels=settings.get("preparation.detection.n_levels"),
        without_effect=declared,
        curated=curated,
        target_sources=settings.get("preparation.masking.target_sources"),
    )


# --- Checks and messages ------------------------------------------------------


def _checked_settings(
    *,
    mode: Any,
    size: Any,
    min_size: Any,
    max_size: Any,
    sky_margin: Any,
    cutout_threshold: Any,
    noise_threshold: Any,
    n_sigma: Any,
    n_pixels: Any,
    n_levels: Any,
    target_sources: Any,
) -> dict[str, Any]:
    """Return the settings of the stage, checked, in canonical form."""
    if mode not in ("auto", "fixed"):
        raise ValueError(f"data.cutout.mode is 'auto' or 'fixed'; got {mode!r}.")

    sides = {"size": size, "min_size": min_size, "max_size": max_size}

    for name, value in sides.items():
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, Integral) or value < 1
        ):
            raise ValueError(
                f"data.cutout.{name} must be null or a positive integer; got "
                f"{value!r}."
            )

    if mode == "fixed" and size is None:
        raise ValueError(
            "A fixed cutout needs data.cutout.size in pixels; or set "
            "data.cutout.mode: auto."
        )

    if min_size is not None and max_size is not None and min_size > max_size:
        raise ValueError("data.cutout.min_size must not exceed data.cutout.max_size.")

    if _number(sky_margin, "data.cutout.sky_margin") < 0.0:
        raise ValueError(
            f"data.cutout.sky_margin must be at least 0 pixels; got {sky_margin!r}."
        )

    for name, value in (
        ("data.cutout.light_threshold", cutout_threshold),
        ("preparation.noise.light_threshold", noise_threshold),
    ):
        if not _number(value, name) > 0.0:
            raise ValueError(f"{name} must be greater than 0; got {value!r}.")

    check_detection_settings(n_sigma, n_pixels, n_levels, DEBLEND_CONTRAST)

    if not isinstance(target_sources, bool):
        raise ValueError(
            "preparation.masking.target_sources must be true or false; got "
            f"{target_sources!r}."
        )

    return {
        "mode": mode,
        **{
            name: None if value is None else int(value) for name, value in sides.items()
        },
        "sky_margin": float(sky_margin),
        "cutout_threshold": float(cutout_threshold),
        "noise_threshold": float(noise_threshold),
        "detection": {
            "n_sigma": float(n_sigma),
            "n_pixels": int(n_pixels),
            "n_levels": int(n_levels),
        },
        "target_sources": target_sources,
    }


def _number(value: Any, name: str) -> float:
    """Return a finite number, or refuse it."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")

    return float(value)


def _checked_without_effect(keys: Sequence[str]) -> tuple[str, ...]:
    """Return the declared keys without effect, sorted, or refuse an unknown one."""
    if isinstance(keys, str):
        raise ValueError("without_effect is a sequence of keys, not one string.")

    unknown = sorted(str(key) for key in keys if key not in WITHOUT_EFFECT)

    if unknown:
        raise ValueError(
            f"Keys without effect must be among {sorted(WITHOUT_EFFECT)}; got "
            f"{unknown}."
        )

    return tuple(sorted(set(keys)))


def _check_rules(release_rule: Any, weight_rule: Any) -> None:
    """Refuse a rule of the release or of the weights that the stage lacks."""
    if not isinstance(release_rule, str) or release_rule not in RELEASE_RULES:
        raise ValueError(
            f"The rule of the release is one of {RELEASE_RULES}; got "
            f"{release_rule!r}."
        )

    if not isinstance(weight_rule, str) or weight_rule not in WEIGHT_RULES:
        raise ValueError(
            f"The rule of the weights of the fit is one of {WEIGHT_RULES}; got "
            f"{weight_rule!r}."
        )


def _area(opened: OpenedObservation) -> str:
    """Return how a message names the pixels the stage measures."""
    region = opened.region

    if region is None:
        height, width = opened.pixels.shape

        return f"the image of {width} x {height} pixels"

    return (
        f"the working region x {region.xmin}-{region.xmax}, y "
        f"{region.ymin}-{region.ymax}"
    )


def _far_sky(
    image: NDArray[np.float64],
    masked: NDArray[np.bool_],
    ellipse: Ellipse,
    no_data: NDArray[np.bool_],
    target: Target,
    area: str,
    remedy: str,
) -> tuple[ReferenceSky, NDArray[np.bool_]]:
    """Return the far sky of an ellipse and its pixels before the clipping, or
    stop when it cannot be measured."""
    far_radius = complete_radius(image.shape, ellipse, no_data=no_data)

    if far_radius <= 0.0:
        raise ValueError(
            f"No annulus about the target position ({target.x:g}, {target.y:g}) is "
            f"complete in {area}: the target lies too close to its edge, or to "
            f"pixels without data, to measure the light of the galaxy. {remedy}"
        )

    region = noise_region(masked, ellipse, far_radius)
    far_pixels = int(np.count_nonzero(region))

    if far_pixels < MINIMUM_REFERENCE_PIXELS:
        raise ValueError(
            f"The far sky, the pixels of {area} beyond the last complete annulus, "
            f"{far_radius:.0f} pixels from the target position along the major "
            f"axis, holds {far_pixels} pixels outside the masks of the sources, "
            f"fewer than the {MINIMUM_REFERENCE_PIXELS} that its plane needs. "
            f"{remedy}"
        )

    reference = reference_sky(
        image, masked, ellipse, radius=far_radius, half_share=SECTOR_HALF_SHARE
    )

    return reference, region


def _check_noise(
    image: NDArray[np.float64],
    region: NDArray[np.bool_],
    scale: float,
    far_radius: float,
) -> dict[str, Any]:
    """Return the check of the noise of the far sky, or stop when it holds none.

    The scatter between neighbouring pixels is the robust scale of the
    differences of the horizontally adjacent pixels of the far sky, over
    ``sqrt(2)``; the image holds no noise when it falls below
    :data:`NOISE_FREE_RATIO` times the scale of the far sky about its plane,
    or when that scale does not exceed the rounding of the values of the far
    sky, the machine epsilon times their number times their largest absolute
    value, the rounding below which the plane of the detection has no scale
    either: a far sky of constant pixels, as in a mock without noise, leaves
    its plane only that rounding. The differences leave out the
    gradient of the plane, a constant offset that the median absolute
    deviation does not see. The share of the differences that are exactly 0
    is recorded: when it exceeds one half, the robust scale is 0 and the
    message names a quantization coarser than the noise, or a mock without
    noise whose faint wings step by the precision of its pixels; otherwise it
    names smooth light, or noise correlated over many pixels.
    """
    data = np.asarray(image, dtype=float)
    pairs = region[:, 1:] & region[:, :-1]
    differences = (data[:, 1:] - data[:, :-1])[pairs]

    if differences.size == 0:
        raise ValueError(
            f"The far sky beyond {far_radius:.0f} pixels from the target position "
            "holds no two horizontally adjacent pixels, so the stage cannot check "
            "that the image holds noise."
        )

    neighbours = float(robust_sigma(differences)) / math.sqrt(2.0)
    zero_share = float(np.mean(differences == 0.0))
    values = data[region & np.isfinite(data)]
    rounding = (
        np.finfo(float).eps * values.size * float(np.max(np.abs(values)))
        if values.size
        else 0.0
    )
    measured = math.isfinite(scale) and scale > rounding
    ratio = neighbours / scale if measured else None

    if ratio is None:
        raise ValueError(
            f"{_HOLDS_NO_NOISE} The far sky beyond {far_radius:.0f} pixels from the "
            "target position has no scatter about its plane."
        )

    if not ratio >= NOISE_FREE_RATIO:
        if zero_share > 0.5:
            raise ValueError(
                f"{_COARSELY_QUANTIZED} In the far sky beyond {far_radius:.0f} "
                f"pixels from the target position, {100.0 * zero_share:.0f} % of the "
                "differences between horizontally adjacent pixels are exactly 0, so "
                f"their robust scale is {ratio:.3g} times the scale about its plane: "
                "the values step by a quantization coarser than about twice the "
                "noise, as in an image of fewer than about 0.4 counts per pixel or "
                "one quantized coarsely without dither, for which the Gaussian "
                "noise model of the fit does not hold. Use the image before its "
                "quantization. A mock without noise stops here too when the faint "
                "wings of its galaxy reach the far sky in steps of the precision of "
                "its pixels: add noise to the mock."
            )

        raise ValueError(
            f"{_HOLDS_NO_NOISE} In the far sky beyond {far_radius:.0f} pixels from "
            "the target position, the scatter between horizontally adjacent "
            "pixels, the robust scale of their differences over sqrt(2), is "
            f"{ratio:.3g} times the scale about its plane, below "
            f"{NOISE_FREE_RATIO:g}: that scale measures smooth light, not noise. "
            "An image whose noise is correlated over more than about 12 pixels "
            "(FWHM), as heavy resampling or the matching of PSFs makes it, stops "
            "here too: use the image before that step."
        )

    return {
        "ratio": ratio,
        "limit": NOISE_FREE_RATIO,
        "neighbour_scale": neighbours,
        "sky_scale": float(scale),
        "pairs": int(differences.size),
        "zero_differences": zero_share,
        "rule": (
            "the robust scale of the differences of horizontally adjacent pixels "
            "of the far sky, over sqrt(2), against the scale of the far sky about "
            "its plane; below the limit the image holds no noise"
        ),
    }


def _check_far_sky(
    reference: ReferenceSky, far_radius: float, remedy: str
) -> str | None:
    """Stop when the far sky cannot serve as the reference of the profile.

    The stage stops when the inner half of the far sky is brighter than the
    outer half beyond their errors and beyond :data:`FAR_SKY_FLOOR` sky
    scales. Returns the warning of a difference beyond the errors that does
    not stop the stage, a brighter inner half within the floor or a brighter
    outer half, or None.
    """
    if not (math.isfinite(reference.scale) and reference.scale > 0.0):
        raise ValueError(
            "The far sky has no scatter about its plane, so the light of the "
            "galaxy cannot be measured in sky scales: its pixels are constant, "
            "which a sky with noise never is. Check the image."
        )

    if not math.isfinite(reference.inner_outer_error):
        raise ValueError(
            f"The far sky beyond {far_radius:.0f} pixels from the target position "
            "does not spread over enough directions about it to compare its inner "
            f"and outer halves. {remedy}"
        )

    if reference.consistent:
        return None

    difference = reference.inner_minus_outer
    error = reference.inner_outer_error
    brighter = "inner" if difference > 0.0 else "outer"
    measured = (
        "The inner and outer halves of the far sky, beyond "
        f"{far_radius:.0f} pixels from the target position along the major axis, "
        f"differ by {abs(reference.difference_in_scales):.3g} sky scales, the "
        f"{brighter} half the brighter ({difference:.3g} ± {error:.2g} in the "
        f"units of the image, {abs(difference) / error:.1f} times the error, more "
        f"than {AGREEMENT_SIGMA:g})"
    )
    measured_against = (
        "The profile, the radii and the noise region are measured against this "
        "far sky."
    )

    if reference.inner_half_brighter:
        raise ValueError(
            f"{measured}, more than the floor of {FAR_SKY_FLOOR:g} sky scales: "
            f"light of the galaxy or of a large neighbour reaches the far sky. "
            f"{remedy} Check also the image for a background that the reduction "
            "left."
        )

    if difference > 0.0:
        return (
            f"{measured}, below the floor of {FAR_SKY_FLOOR:g} sky scales at which "
            "the stage stops: light of the galaxy or of a large neighbour faintly "
            "reaches the far sky, so the radii may come out slightly small. "
            f"{measured_against}"
        )

    return (
        f"{measured}: the sky is not a plane over the far sky, or a large "
        "neighbour lies near the edges of the image, which data.mask_path can "
        f"mask. {measured_against}"
    )


def _sky_not_reached(
    what: str,
    key: str,
    threshold: float,
    far_radius: float,
    fitted: NDArray[np.float64],
    area: str,
    remedy: str,
) -> str:
    """Return the message of a threshold that the light of the galaxy never meets."""
    counted = np.flatnonzero(np.isfinite(fitted))
    last = (
        ""
        if counted.size == 0
        else f" The fitted profile ends there at {fitted[counted[-1]]:.2f} sky scales."
    )

    return (
        "The sky is not reached: the light of the galaxy does not fall below "
        f"{threshold:g} sky scales within the last complete annulus, "
        f"{far_radius:.0f} pixels from the target position along the major axis, "
        f"in {area}.{last} The {what} needs the radius at which it does ({key}). "
        f"{remedy}"
    )


def _check_inside(
    settings: Mapping[str, Any],
    side: int,
    needed: int | None,
    target: Target,
    opened: OpenedObservation,
) -> tuple[int, int, int, int]:
    """Return the bounds of the cutout about the target pixel, or stop.

    The cutout of ``side`` pixels holds ``side // 2`` pixels before the
    target pixel on each axis, so an odd side is centred on it.
    """
    xmin = target.column - side // 2
    ymin = target.row - side // 2
    xmax, ymax = xmin + side, ymin + side
    height, width = opened.pixels.shape
    region = opened.region
    left, bottom = (0, 0) if region is None else (region.xmin, region.ymin)

    if (
        left <= xmin
        and xmax <= left + width
        and bottom <= ymin
        and ymax <= bottom + height
    ):
        return xmin, xmax, ymin, ymax

    raise ValueError(
        _leaves_the_region(
            settings, side, needed, (xmin, xmax, ymin, ymax), target, opened
        )
    )


def _leaves_the_region(
    settings: Mapping[str, Any],
    side: int,
    needed: int | None,
    box: tuple[int, int, int, int],
    target: Target,
    opened: OpenedObservation,
) -> str:
    """Return the message of a cutout that leaves the working region."""
    xmin, xmax, ymin, ymax = box
    height, width = opened.pixels.shape
    region = opened.region
    left, bottom = (0, 0) if region is None else (region.xmin, region.ymin)
    room = min(
        target.column - left,
        left + width - 1 - target.column,
        target.row - bottom,
        bottom + height - 1 - target.row,
    )
    fits = 2 * max(room, 0) + 1
    automatic = settings["mode"] == "auto"
    message = (
        f"The {'automatic' if automatic else 'fixed'} cutout of {side} pixels about "
        f"the pixel ({target.column}, {target.row}) of the target position, x "
        f"{xmin}-{xmax} and y {ymin}-{ymax} of the whole image, leaves "
        f"{_area(opened)}: at most {fits} pixels fit about the target."
    )

    if not automatic:
        return (
            f"{message} Declare a smaller data.cutout.size. "
            f"{remedy_for_more_image(opened)}"
        )

    if needed is not None and needed <= fits:
        return (
            f"{message} data.cutout.min_size sets the side: lower it to at most "
            f"{fits}."
        )

    return (
        f"{message} The galaxy needs {needed} pixels, out to where it falls below "
        f"{settings['cutout_threshold']:g} sky scales plus the margin. "
        f"{remedy_for_more_image(opened)}"
    )


def _finite(value: float) -> float | None:
    """Return a finite number for a record, or None."""
    return float(value) if math.isfinite(value) else None


def _record(
    *,
    settings: Mapping[str, Any],
    declared: tuple[str, ...],
    opened: OpenedObservation,
    target: Target,
    origin: tuple[int, int],
    bounds: Mapping[str, int],
    side: int,
    needed: int | None,
    no_data_in_cutout: int,
    detection: Detection,
    selection: TargetSegment,
    release: Release,
    curated: CuratedMask | None,
    ellipse: Ellipse,
    reference: ReferenceSky,
    profile: Profile,
    fitted: NDArray[np.float64],
    cutout_radius: float | None,
    noise_radius: float,
    noise_pixels: int,
    far_pixels: int,
    warnings: Sequence[str],
    release_rule: str,
    weight_rule: str,
    weighting: Mapping[str, Any],
    zeros: ZeroPixels,
    psf: Mapping[str, Any],
    noise_check: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the record of the stage."""
    counted = np.flatnonzero(np.isfinite(fitted))
    far_sky = {
        key: (_finite(value) if isinstance(value, float) else value)
        for key, value in reference.as_dict().items()
    }
    far_sky["plane_about"] = "the target position"
    far_sky["pixels_before_clipping"] = far_pixels
    far_sky["error_in_sky_scales"] = _finite(reference.error / reference.scale)
    limitations = [FAR_SKY_LIMITATION, RELEASE_LIMITATION]

    if settings["mode"] == "auto":
        limitations.append(AUTOMATIC_CUTOUT_LIMITATION)

    masks = f"every source grown by {MASK_GROWTH_PIXELS:g} pixels and, not grown, " + (
        "the pixels without data and the excluded zeros"
        if curated is None
        else "the pixels without data, the excluded zeros and the curated mask"
    )

    return {
        "stage": CUTOUT_STAGE,
        "version": CUTOUT_VERSION,
        "mode": settings["mode"],
        "settings": dict(settings),
        "without_effect": list(declared),
        "cutout": {
            "bounds": dict(bounds),
            "side": side,
            "needed_side": needed,
            "centre_pixel": {"x": target.column, "y": target.row},
            "no_data_pixels": no_data_in_cutout,
        },
        "radii": {
            "cutout": {
                "key": "data.cutout.light_threshold",
                "threshold": settings["cutout_threshold"],
                "radius": cutout_radius,
            },
            "noise": {
                "key": "preparation.noise.light_threshold",
                "threshold": settings["noise_threshold"],
                "radius": noise_radius,
            },
            "along": "the major axis of the ellipse",
        },
        "noise_region": {
            "radius": noise_radius,
            "pixels": noise_pixels,
            "minimum": MINIMUM_NOISE_PIXELS,
            "masks": masks,
        },
        "release": release.as_dict(),
        "curated_mask": None if curated is None else dict(curated.record),
        "zeros": zeros.as_dict(),
        "psf_fwhm": dict(psf),
        "ellipse": {
            "x0": ellipse.x0 + origin[0],
            "y0": ellipse.y0 + origin[1],
            "q": ellipse.q,
            "theta": ellipse.theta,
            "centre": "the target position, in pixels of the whole image",
        },
        "far_sky": far_sky,
        "noise_free_check": dict(noise_check),
        "profile": {
            "annuli": int(np.count_nonzero(profile.complete)),
            "complete_radius": profile.complete_radius,
            "last_fit": None if counted.size == 0 else float(fitted[counted[-1]]),
            "arrays": "profile_* arrays of the product",
        },
        "detection": {
            "segments": detection.count,
            "plane": [_finite(value) for value in detection.plane],
            "noise": _finite(detection.noise),
            "threshold": _finite(detection.threshold),
            "settings": dict(detection.settings),
            "threshold_measurement": detection.threshold_record(),
            "map": "segments image of the product, on the working region",
        },
        "target_segment": selection.as_dict(),
        "working_region": None if opened.region is None else opened.region.as_dict(),
        "origin": {"x": origin[0], "y": origin[1]},
        "target": {
            "position": {"x": target.x, "y": target.y},
            "pixel": {"x": target.column, "y": target.row},
        },
        "rule": rule(release_rule, weight_rule),
        "release_rule": release_rule,
        "weight_rule": weight_rule,
        "fit_errors": dict(weighting),
        "warnings": list(warnings),
        "limitations": limitations,
        "image_identity": opened.image_identity,
        "target_identity": target.identity,
    }


__all__ = [
    "AUTOMATIC_CUTOUT_LIMITATION",
    "CUTOUT_LIGHT_THRESHOLD",
    "CUTOUT_STAGE",
    "CUTOUT_VERSION",
    "DEBLEND_CONTRAST",
    "DETECTION_THRESHOLD_PASSES",
    "FAR_SKY_LIMITATION",
    "MASK_GROWTH_PIXELS",
    "MINIMUM_NOISE_PIXELS",
    "NOISE_FREE_RATIO",
    "NOISE_LIGHT_THRESHOLD",
    "RELEASE_KEPT_OUT",
    "RELEASE_KEPT_OUT_PASSES",
    "RELEASE_LIMITATION",
    "RELEASE_ONE_PASS",
    "RELEASE_PASSES",
    "RELEASE_RULES",
    "WITHOUT_EFFECT",
    "Cutout",
    "cutout_from_settings",
    "noise_region",
    "resolve_cutout",
    "rule",
    "source_mask",
]
