"""The detection of sources for the preparation.

The detection smooths the image with a Gaussian kernel, sets a threshold of
``n_sigma`` noise scales above the sky of the smoothed image, keeps the
connected areas of at least ``n_pixels`` pixels above it, and splits blended
sources by multi-threshold deblending (AD-003, Photutils). It ports
:func:`baymorph.core.detection.detect_sources_segmentation` with three
changes:

- the sky of the smoothed image is a plane fitted with sigma clipping, not a
  constant, and the threshold is measured on the image less that plane, so a
  sky gradient no longer raises the threshold and hides faint sources;
- on request, the threshold is measured on the sky alone: a second pass
  leaves out of the fit of the plane and of its scale the segments of the
  first pass, each grown in proportion to its size, so the light of a bright
  galaxy no longer raises the threshold and hides the faint sources about it.
  The detection makes one pass unless two are asked, and the cutout stage
  makes one (:data:`baymorph.preparation.cutout.DETECTION_THRESHOLD_PASSES`);
- the map of segments before the deblending is kept beside the deblended
  map, so that a segment can be traced to the detection it was split from
  (:func:`baymorph.preparation.target.select_target_segment`).

Pixels of the excluded mask, such as the pixels without data, take no part in
the detection: the smoothing averages the other pixels only, the plane and
the threshold are measured without them, and no segment holds them.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import deblend_sources, detect_sources
from photutils.utils.exceptions import NoDetectionsWarning
from scipy.ndimage import find_objects, gaussian_filter

from baymorph.preparation.profile import grown

SMOOTHING_SIGMA = 2.0
"""Width, in pixels, of the Gaussian kernel that smooths the image."""

PLANE_CLIP_SIGMA = 3.0
"""Clipping, in scales of the residual, of the fit of the sky plane."""

PLANE_MAX_ITERATIONS = 10
"""Largest number of clipping passes of the fit of the sky plane."""

MINIMUM_GROWTH_PIXELS = 20.0
"""Smallest growth, in pixels, of a segment of the first pass that the second
pass leaves out of the fit of its plane: the growth of the masks of the sources
in the cutout stage (``MASK_GROWTH_PIXELS``, AD-051). This module cannot import
that constant, since the cutout stage imports this module; a test checks that
the two agree."""

MINIMUM_THRESHOLD_PIXELS = 10_000
"""Fewest pixels that the second pass must leave to the fit of its plane and
scale. The relative standard error of the scale of white noise smoothed by the
kernel of :data:`SMOOTHING_SIGMA` is ``sqrt(pi * SMOOTHING_SIGMA**2 / N)`` for
``N`` pixels, clipping aside: about 3.5 per cent at this count."""

MESH_BOX_PIXELS = 32
"""Side, in pixels, of the boxes of the median background of the mesh
diagnostic. On a synthetic galaxy of n = 4 and R_e = 150 px filling a region of
1451 px, the clipped scale of the smoothed image less a median of boxes of 32,
64 and 128 px was 1.002, 1.021 and 1.085 times that of the sky alone: the
smallest box removes the light of the galaxy best. The diagnostic is recorded
and used by nothing."""

THRESHOLD_ONE_PASS = "one pass"
"""The rule of the threshold when one pass is asked: the plane and the scale
of the whole smoothed image, the excluded pixels left out."""

THRESHOLD_AREA_SCALED = "area-scaled"
"""The rule of the threshold of the second pass: each segment of the first
pass, of ``A`` pixels, grown by the larger of :data:`MINIMUM_GROWTH_PIXELS` and
``sqrt(A / pi)``, is left out of the fit of the plane and of its scale. The
wings of a galaxy reach beyond its segment by a distance that grows with the
segment, and a fixed growth leaves them in the fit."""

THRESHOLD_FIXED = "fixed"
"""The rule of the threshold of the second pass when the area-scaled growth
leaves fewer than :data:`MINIMUM_THRESHOLD_PIXELS` pixels: every segment of the
first pass grown by :data:`MINIMUM_GROWTH_PIXELS`."""

THRESHOLD_FIRST_PASS_KEPT = "pass 1 kept"
"""The rule of the threshold when two passes are asked and the first is kept:
the image has no noise, or even the fixed growth leaves fewer than
:data:`MINIMUM_THRESHOLD_PIXELS` pixels, as in a crowded field or when the
target fills the image; the threshold then errs high."""

THRESHOLD_RULES = (
    THRESHOLD_ONE_PASS,
    THRESHOLD_AREA_SCALED,
    THRESHOLD_FIXED,
    THRESHOLD_FIRST_PASS_KEPT,
)
"""The rules by which the threshold of a detection was measured."""

_TOO_FEW_BOXES = "All boxes contain "
"""The start of the message of the error by which Photutils refuses a
background whose boxes all hold too few usable pixels: «All boxes contain <=
N good pixels» in Photutils 3.0, «All boxes contain fewer than N unmasked or
finite pixels or are completely masked» in 3.1."""


@dataclass(frozen=True, eq=False)
class Detection:
    """The sources detected on an image.

    Parameters
    ----------
    labels : ndarray of int32
        The map of segments after the deblending, 0 where there is no source.
    parents : ndarray of int32
        The map of segments before the deblending; every segment of
        ``labels`` lies inside one segment of it.
    smoothed : ndarray of float64
        The smoothed image less the sky plane, on which the sources were
        detected; the excluded pixels hold 0.
    plane : tuple of float
        The sky plane of the smoothed image, ``(level, gradient_x,
        gradient_y)``, with the level at the centre of the image and the
        gradients per pixel.
    noise : float
        The clipped scale of the smoothed image about the plane; 0.0 for an
        image without noise, which then has no sources.
    threshold : float
        The detection threshold above the plane, ``n_sigma * noise``.
    excluded : ndarray of bool
        The pixels left out of the detection.
    settings : dict
        The settings of the detection.
    noise_first_pass : float, optional
        The clipped scale of the first pass, about the plane of the whole
        smoothed image; ``noise`` itself when not given, as for a detection
        of one pass.
    plane_first_pass : tuple of float, optional
        The sky plane of the first pass; ``plane`` itself when not given.
    threshold_passes : int, default=1
        The passes asked of the threshold, 1 or 2.
    threshold_rule : str, default=THRESHOLD_ONE_PASS
        How the plane, the noise and the threshold were measured, one of
        :data:`THRESHOLD_RULES`.
    threshold_pixels : int, default=0
        The pixels that entered the fit of the final plane and scale, before
        the clipping: those that the excluded pixels, and in a second pass
        the grown segments of the first, leave; 0 when not counted.
    noise_mesh : float or None, default=None
        The mesh diagnostic: the clipped scale of the smoothed image less a
        median background of boxes of :data:`MESH_BOX_PIXELS` pixels, over
        the pixels of the second pass. It is used by nothing; None when it
        was not measured, for the reason given by ``noise_mesh_reason``.
    threshold_warning : str or None, default=None
        Why the threshold may err high, when the first pass was kept for
        want of pixels; None otherwise.
    noise_mesh_reason : str or None, default=None
        Why ``noise_mesh`` is None; None when it was measured, or when the
        detection was built from its parts.
    threshold_reason : str or None, default=None
        Why the second pass used the fixed growth or the first pass was
        kept; None otherwise.
    """

    labels: NDArray[np.int32] = field(repr=False)
    parents: NDArray[np.int32] = field(repr=False)
    smoothed: NDArray[np.float64] = field(repr=False)
    plane: tuple[float, float, float]
    noise: float
    threshold: float
    excluded: NDArray[np.bool_] = field(repr=False)
    settings: dict[str, Any]
    noise_first_pass: float | None = None
    plane_first_pass: tuple[float, float, float] | None = None
    threshold_passes: int = 1
    threshold_rule: str = THRESHOLD_ONE_PASS
    threshold_pixels: int = 0
    noise_mesh: float | None = None
    threshold_warning: str | None = None
    noise_mesh_reason: str | None = None
    threshold_reason: str | None = None

    def __post_init__(self) -> None:
        """Take the first pass to be the detection itself when not given."""
        if self.noise_first_pass is None:
            object.__setattr__(self, "noise_first_pass", float(self.noise))

        if self.plane_first_pass is None:
            object.__setattr__(
                self,
                "plane_first_pass",
                tuple(float(value) for value in self.plane),
            )

    @property
    def count(self) -> int:
        """int : The number of segments after the deblending."""
        return int(np.unique(self.labels[self.labels > 0]).size)

    def threshold_record(self) -> dict[str, Any]:
        """Return how the threshold was measured, JSON-serializable.

        Returns
        -------
        dict
            The passes asked, the rule used and why, the warning, the final
            plane, noise and threshold and the pixels of their fit, those of
            the first pass, the mesh diagnostic and the constants of the
            rule. A threshold is ``n_sigma`` times its noise, or None when
            the settings do not record ``n_sigma``.
        """
        n_sigma = self.settings.get("n_sigma")

        def threshold_of(noise: float | None) -> float | None:
            if noise is None or n_sigma is None:
                return None

            return float(n_sigma) * float(noise)

        return {
            "passes": int(self.threshold_passes),
            "rule": self.threshold_rule,
            "reason": self.threshold_reason,
            "warning": self.threshold_warning,
            "plane": [float(value) for value in self.plane],
            "noise": float(self.noise),
            "threshold": float(self.threshold),
            "pixels": int(self.threshold_pixels),
            "pixels_counted": "before the clipping",
            "first_pass": {
                "plane": [float(value) for value in self.plane_first_pass],
                "noise": float(self.noise_first_pass),
                "threshold": threshold_of(self.noise_first_pass),
            },
            "mesh": {
                "noise": self.noise_mesh,
                "threshold": threshold_of(self.noise_mesh),
                "box_pixels": MESH_BOX_PIXELS,
                "reason": self.noise_mesh_reason,
                "use": "a diagnostic, used by nothing",
            },
            "minimum_growth_pixels": MINIMUM_GROWTH_PIXELS,
            "minimum_threshold_pixels": MINIMUM_THRESHOLD_PIXELS,
        }


def detect(
    image: ArrayLike,
    *,
    excluded: ArrayLike | None = None,
    n_sigma: float = 3.0,
    n_pixels: int = 20,
    n_levels: int = 32,
    contrast: float = 0.001,
    threshold_passes: int = 1,
) -> Detection:
    """Detect and deblend the sources of an image.

    The first pass fits a plane with sigma clipping to the smoothed image,
    the excluded pixels left out, and takes the clipped scale about it as the
    noise; the threshold is ``n_sigma`` times the noise above the plane. On an
    image dominated by a galaxy, the light of its wings raises that scale.
    With two passes, the second measures the threshold on the sky alone: the
    segments of the first pass, before the deblending, are each grown by
    the larger of :data:`MINIMUM_GROWTH_PIXELS` and ``sqrt(A / pi)``, ``A``
    the pixels of the segment, and left out with the excluded pixels; the
    plane and the noise are fitted again on the other pixels
    (:data:`THRESHOLD_AREA_SCALED`). When the grown segments leave fewer
    than :data:`MINIMUM_THRESHOLD_PIXELS` pixels, every segment is grown by
    :data:`MINIMUM_GROWTH_PIXELS` instead (:data:`THRESHOLD_FIXED`); when
    that too leaves fewer, or the image has no noise, the first pass is kept
    (:data:`THRESHOLD_FIRST_PASS_KEPT`), with a warning in the first case.
    The sources are then detected and deblended on the smoothed image less
    the final plane, whose excluded pixels hold 0.

    The second pass also records the mesh diagnostic, the clipped scale of
    the smoothed image less a Photutils median background of boxes of
    :data:`MESH_BOX_PIXELS` pixels, over the pixels of that pass; it is used
    by nothing.

    Parameters
    ----------
    image : array-like
        Two-dimensional image, finite on every pixel that is not excluded.
    excluded : array-like of bool, optional
        Pixels left out of the detection, ``True`` = excluded.
    n_sigma : float, default=3.0
        Detection threshold, in noise scales of the smoothed image.
    n_pixels : int, default=20
        Smallest segment, in connected pixels, of the detection and of the
        deblending.
    n_levels : int, default=32
        Number of levels of the deblending.
    contrast : float, default=0.001
        Smallest fraction of the flux of a detection that a deblended segment
        holds.
    threshold_passes : {1, 2}, default=1
        The passes of the threshold: 1, the rule of the cutout stage, measures
        it on the whole image, the excluded pixels left out; 2 measures it on
        the sky alone, an option that the cutout stage does not take.

    Returns
    -------
    Detection
        The maps of segments, before and after the deblending, and how they
        were obtained. Without any source both maps hold only zeros.

    Raises
    ------
    ValueError
        If the image is not two-dimensional, a pixel that is not excluded is
        not finite, every pixel is excluded, or a setting is not valid.
    """
    data = np.asarray(image, dtype=float)

    if data.ndim != 2 or data.size == 0:
        raise ValueError("The image of a detection must be two-dimensional.")

    out = _excluded(excluded, data)
    check_detection_settings(n_sigma, n_pixels, n_levels, contrast)
    _check_threshold_passes(threshold_passes)

    weights = gaussian_filter((~out).astype(float), sigma=SMOOTHING_SIGMA)
    smoothed = gaussian_filter(np.where(out, 0.0, data), sigma=SMOOTHING_SIGMA)
    smoothed = np.divide(
        smoothed, weights, out=np.zeros_like(smoothed), where=weights > 0.0
    )
    plane, noise = fit_sky_plane(smoothed, out)
    residual = smoothed - plane_image(plane, data.shape)
    residual[out] = 0.0
    threshold = float(n_sigma) * noise
    settings = {
        "n_sigma": float(n_sigma),
        "n_pixels": int(n_pixels),
        "n_levels": int(n_levels),
        "contrast": float(contrast),
        "smoothing_sigma": SMOOTHING_SIGMA,
        "plane_clip_sigma": PLANE_CLIP_SIGMA,
        "threshold_passes": int(threshold_passes),
    }
    found = None

    if noise > 0.0:
        # An image without sources gives empty maps, not a warning.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NoDetectionsWarning)
            found = detect_sources(
                residual, threshold, n_pixels=int(n_pixels), mask=out
            )

    first_plane, first_noise = plane, noise
    rule = THRESHOLD_ONE_PASS
    reason = None
    warning = None
    pixels = int(np.count_nonzero(~out))
    mesh = None
    mesh_reason = f"no second pass ({THRESHOLD_ONE_PASS})"

    if threshold_passes == 2:
        if noise == 0.0:
            rule = THRESHOLD_FIRST_PASS_KEPT
            reason = "no noise: the image has no noise, and so no sources"
        else:
            left_out, rule, reason = _left_out(found, out)

            if left_out is None:
                warning = (
                    "The detection threshold is that of the first pass, which the "
                    "light of the sources raises, so it may err high: the "
                    f"segments of the first pass, grown by {MINIMUM_GROWTH_PIXELS:g} "
                    f"pixels, leave fewer than {MINIMUM_THRESHOLD_PIXELS} pixels "
                    "to measure it on the sky alone, as in a crowded field or "
                    "when the target fills the image."
                )
            else:
                plane, noise = fit_sky_plane(smoothed, left_out)
                residual = smoothed - plane_image(plane, data.shape)
                residual[out] = 0.0
                threshold = float(n_sigma) * noise
                pixels = int(np.count_nonzero(~left_out))
                mesh, mesh_reason = _mesh_noise(smoothed, left_out)
                found = None

                if noise > 0.0:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", NoDetectionsWarning)
                        found = detect_sources(
                            residual, threshold, n_pixels=int(n_pixels), mask=out
                        )

        if rule == THRESHOLD_FIRST_PASS_KEPT:
            mesh_reason = f"no second pass ({THRESHOLD_FIRST_PASS_KEPT})"

    if found is None:
        parents = np.zeros(data.shape, dtype=np.int32)
        labels = np.zeros(data.shape, dtype=np.int32)
    else:
        parents = np.asarray(found.data, dtype=np.int32)
        deblended = deblend_sources(
            residual,
            found,
            n_pixels=int(n_pixels),
            n_levels=int(n_levels),
            contrast=float(contrast),
            progress_bar=False,
        )
        labels = np.asarray(deblended.data, dtype=np.int32)

    for array in (labels, parents, residual, out):
        array.flags.writeable = False

    return Detection(
        labels=labels,
        parents=parents,
        smoothed=residual,
        plane=plane,
        noise=noise,
        threshold=threshold,
        excluded=out,
        settings=settings,
        noise_first_pass=first_noise,
        plane_first_pass=first_plane,
        threshold_passes=int(threshold_passes),
        threshold_rule=rule,
        threshold_pixels=pixels,
        noise_mesh=mesh,
        threshold_warning=warning,
        noise_mesh_reason=mesh_reason,
        threshold_reason=reason,
    )


def fit_sky_plane(
    image: ArrayLike,
    excluded: ArrayLike | None = None,
    *,
    clip: float = PLANE_CLIP_SIGMA,
    max_iterations: int = PLANE_MAX_ITERATIONS,
) -> tuple[tuple[float, float, float], float]:
    """Fit a sky plane to an image with iterative sigma clipping.

    Each pass fits the plane by least squares to the kept pixels and keeps
    those within ``clip`` standard deviations of it, until the kept pixels do
    not change. Sources lie above the sky, so they are clipped first. On an
    image without noise, such as a flat image, the residuals are only the
    rounding of the fit, a few units of the last place on some platforms and
    none on others; a scale within that rounding is zero and ends the passes.

    Parameters
    ----------
    image : array-like
        Two-dimensional image.
    excluded : array-like of bool, optional
        Pixels left out of the fit.
    clip : float, default=PLANE_CLIP_SIGMA
        Clipping, in standard deviations of the residual.
    max_iterations : int, default=PLANE_MAX_ITERATIONS
        Largest number of passes.

    Returns
    -------
    plane : tuple of float
        ``(level, gradient_x, gradient_y)``, with the level at the centre of
        the image, ``((nx - 1) / 2, (ny - 1) / 2)``.
    scale : float
        The standard deviation of the kept residuals, or 0.0 when it does not
        exceed their rounding: the machine epsilon times the number of kept
        pixels times their largest absolute value, the tolerance of
        :func:`numpy.linalg.matrix_rank`.

    Raises
    ------
    ValueError
        If fewer than three pixels are left to fit.
    """
    data = np.asarray(image, dtype=float)
    out = (
        np.zeros(data.shape, dtype=bool)
        if excluded is None
        else np.asarray(excluded, dtype=bool)
    )
    rows, columns = np.nonzero(~out & np.isfinite(data))

    if rows.size < 3:
        raise ValueError("A sky plane needs at least three pixels.")

    x = columns - (data.shape[1] - 1) / 2.0
    y = rows - (data.shape[0] - 1) / 2.0
    values = data[rows, columns]
    design = np.column_stack([np.ones_like(x), x, y])
    keep = np.ones(values.size, dtype=bool)
    coefficients = np.zeros(3)
    scale = 0.0

    for _ in range(int(max_iterations)):
        kept = values[keep]
        coefficients, *_ = np.linalg.lstsq(design[keep], kept, rcond=None)
        residual = values - design @ coefficients
        scale = float(np.std(residual[keep]))

        if scale <= np.finfo(float).eps * kept.size * np.max(np.abs(kept)):
            # Only rounding is left: the image has no noise.
            scale = 0.0
            break

        updated = np.abs(residual) < float(clip) * scale

        if np.count_nonzero(updated) < 3 or np.array_equal(updated, keep):
            break

        keep = updated

    return (
        float(coefficients[0]),
        float(coefficients[1]),
        float(coefficients[2]),
    ), scale


def plane_image(
    plane: tuple[float, float, float], shape: tuple[int, int]
) -> NDArray[np.float64]:
    """Return the image of a sky plane given about the centre of the image."""
    level, gradient_x, gradient_y = plane
    rows, columns = np.indices(shape, dtype=float)

    return (
        level
        + gradient_x * (columns - (shape[1] - 1) / 2.0)
        + gradient_y * (rows - (shape[0] - 1) / 2.0)
    )


def _left_out(
    found: Any, excluded: NDArray[np.bool_]
) -> tuple[NDArray[np.bool_] | None, str, str | None]:
    """Return the pixels that the second pass leaves out, its rule and why.

    The pixels are the segments of the first pass, grown by the area-scaled
    growth, and the excluded pixels; with the fixed growth when the
    area-scaled one leaves fewer than :data:`MINIMUM_THRESHOLD_PIXELS`; None
    when the fixed one does too, and the first pass is kept.
    """
    segments = (
        np.zeros(excluded.shape, dtype=np.int32)
        if found is None
        else np.asarray(found.data, dtype=np.int32)
    )
    scaled, any_larger = _grown_segments(segments, area_scaled=True)
    left_out = scaled | excluded
    left = int(np.count_nonzero(~left_out))

    if left >= MINIMUM_THRESHOLD_PIXELS:
        return left_out, THRESHOLD_AREA_SCALED, None

    why = (
        f"the segments of the first pass grown by the area-scaled growth leave "
        f"{left} pixels, fewer than {MINIMUM_THRESHOLD_PIXELS}"
    )

    if any_larger:
        fixed, _ = _grown_segments(segments, area_scaled=False)
        left_out = fixed | excluded
        left = int(np.count_nonzero(~left_out))

        if left >= MINIMUM_THRESHOLD_PIXELS:
            return left_out, THRESHOLD_FIXED, why

    why += (
        f"; grown by {MINIMUM_GROWTH_PIXELS:g} pixels they leave {left}, fewer "
        f"than {MINIMUM_THRESHOLD_PIXELS}"
    )

    return None, THRESHOLD_FIRST_PASS_KEPT, why


def _grown_segments(
    segments: NDArray[np.int32], *, area_scaled: bool
) -> tuple[NDArray[np.bool_], bool]:
    """Return the segments of a map grown by their growth, and whether any
    segment grows by more than :data:`MINIMUM_GROWTH_PIXELS`.

    With ``area_scaled``, a segment of ``A`` pixels grows by the larger of
    :data:`MINIMUM_GROWTH_PIXELS` and ``sqrt(A / pi)``; otherwise every
    segment grows by :data:`MINIMUM_GROWTH_PIXELS`. The segments of the
    smallest growth are grown together; each larger one inside its bounding
    box padded by its growth, which holds every pixel within that distance.
    """
    if not np.any(segments):
        return np.zeros(segments.shape, dtype=bool), False

    areas = np.bincount(segments.ravel())
    radii = np.sqrt(areas / math.pi)
    larger = np.flatnonzero(radii > MINIMUM_GROWTH_PIXELS)
    larger = larger[larger > 0]

    if not area_scaled or larger.size == 0:
        return grown(segments > 0, MINIMUM_GROWTH_PIXELS), larger.size > 0

    left_out = grown(
        (segments > 0) & ~np.isin(segments, larger), MINIMUM_GROWTH_PIXELS
    )
    windows = find_objects(segments)
    height, width = segments.shape

    for number in larger:
        growth = float(radii[number])
        pad = int(math.floor(growth))
        rows, columns = windows[int(number) - 1]
        rows = slice(max(rows.start - pad, 0), min(rows.stop + pad, height))
        columns = slice(max(columns.start - pad, 0), min(columns.stop + pad, width))
        left_out[rows, columns] |= grown(segments[rows, columns] == number, growth)

    return left_out, True


def _mesh_noise(
    smoothed: NDArray[np.float64], left_out: NDArray[np.bool_]
) -> tuple[float | None, str | None]:
    """Return the mesh diagnostic of the second pass, or None and why."""
    height, width = smoothed.shape

    if height < MESH_BOX_PIXELS or width < MESH_BOX_PIXELS:
        # Photutils would shrink the box to the image without a word.
        return None, (
            f"the image, of {height} x {width} pixels, is smaller than a box of "
            f"{MESH_BOX_PIXELS} pixels"
        )

    try:
        background = Background2D(
            smoothed,
            MESH_BOX_PIXELS,
            mask=left_out,
            filter_size=3,
            bkg_estimator=MedianBackground(),
        )
    except ValueError as error:
        if not str(error).startswith(_TOO_FEW_BOXES):
            raise

        return None, f"Photutils refused the boxes of the median background: {error}"

    _, scale = fit_sky_plane(smoothed - background.background, left_out)

    return float(scale), None


def _excluded(value: ArrayLike | None, data: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Return the validated excluded pixels."""
    if value is None:
        out = np.zeros(data.shape, dtype=bool)
    else:
        out = np.asarray(value)

        if out.shape != data.shape:
            raise ValueError(
                f"The excluded pixels have the shape {out.shape}, the image "
                f"{data.shape}."
            )

        out = out.astype(bool)

    bad = ~out & ~np.isfinite(data)

    if np.any(bad):
        raise ValueError(
            f"The image holds {int(np.count_nonzero(bad))} non-finite pixels that "
            "are not excluded from the detection."
        )

    if np.all(out):
        raise ValueError("The detection excludes every pixel of the image.")

    return out


def _check_threshold_passes(value: Any) -> None:
    """Refuse a number of passes of the threshold other than 1 or 2."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value not in (1, 2)
    ):
        raise ValueError(f"threshold_passes must be 1 or 2; got {value!r}.")


def check_detection_settings(
    n_sigma: Any, n_pixels: Any, n_levels: Any, contrast: Any
) -> None:
    """Refuse settings of the detection that are not valid.

    Raises
    ------
    ValueError
        If ``n_sigma`` is not a positive number, ``n_pixels`` or ``n_levels``
        is not a positive integer, or ``contrast`` does not lie in [0, 1].
    """
    if (
        isinstance(n_sigma, bool)
        or not isinstance(n_sigma, Real)
        or not math.isfinite(n_sigma)
        or n_sigma <= 0.0
    ):
        raise ValueError(f"n_sigma must be a positive number; got {n_sigma!r}.")

    for name, value in (("n_pixels", n_pixels), ("n_levels", n_levels)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer; got {value!r}.")

    if (
        isinstance(contrast, bool)
        or not isinstance(contrast, Real)
        or not 0.0 <= contrast <= 1.0
    ):
        raise ValueError(f"contrast must lie between 0 and 1; got {contrast!r}.")


__all__ = [
    "MESH_BOX_PIXELS",
    "MINIMUM_GROWTH_PIXELS",
    "MINIMUM_THRESHOLD_PIXELS",
    "PLANE_CLIP_SIGMA",
    "PLANE_MAX_ITERATIONS",
    "SMOOTHING_SIGMA",
    "THRESHOLD_AREA_SCALED",
    "THRESHOLD_FIRST_PASS_KEPT",
    "THRESHOLD_FIXED",
    "THRESHOLD_ONE_PASS",
    "THRESHOLD_RULES",
    "Detection",
    "check_detection_settings",
    "detect",
    "fit_sky_plane",
    "plane_image",
]
