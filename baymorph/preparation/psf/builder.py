"""The PSF of an image from its stars: the way from the stars.

The PSF stage delivers the effective PSF of an image at the 11 x 11 sub-pixel
phases that the fit reads. This module makes it from the stars of the image
that :func:`~baymorph.preparation.psf.stars.select_psf_stars` selected, with
:func:`build_psf_from_stars`:

1. every star is cut on a common footprint, the smallest half-size of the
   selection, about the pixel nearest its window centroid, less the sky of a
   ring far beyond its light, with the functions of the empirical PSF
   builder (``far_sky``, ``star_window``), and normalised by its flux in the
   footprint; the window may reach one pixel beyond the cutout of the star,
   and a star that cannot be cut on the footprint is left out, its cut and
   the reason in the record and in a warning; a footprint smaller than the
   blend radius of 8 pixels is refused, since the core would be lost between
   the footprint and 8 pixels;
2. one weight per star, the inverse of the trace over the core (the pixels
   within 8 pixels of the centre of the footprint) of the variance of its
   normalised pixels: the sky, the light of the source through the declared
   gain, and a floor ``eps`` proportional to the kernel. The floor is solved
   first, before any clipping, from a bounded Gaussian score of ``eps**2``
   on the residuals of the weighted phase regression, standardised by their
   exact variance, so that no pixel weighs more than ``clip_sigma**2`` and
   the pixels where the floor does not enter the variance weigh about
   nothing; the weights, the hat matrix and the kernel are computed again at
   each step;
3. the leverage of every star in the regression; a star of leverage above
   ``max_leverage`` stops the build;
4. the robust regression of the core: at each pixel, the star whose residual
   lies farthest beyond ``clip_sigma`` standard deviations, by the exact
   variance of the residual, leaves the fit at that pixel, one star per pixel
   in each of at most six passes; at a pixel of the windows beyond the core,
   the star whose residual from the fitted kernel lies farthest beyond
   ``clip_sigma`` standard deviations, by the same exact variance, is
   flagged, one star per pixel and pass as well; a pixel is tested only
   where at least eight stars are left, two more than the coefficients of
   the phase quadratic, and a residual whose standardised value is not
   defined is not tested, both recorded, with a warning that counts the
   pixels of the core left with fewer than eight stars, all of them when
   fewer stars are kept; the flux of a star with
   clipped or flagged pixels is restored from the share of the kernel that
   its other pixels hold; the floor is solved again on the pixels left after
   each pass; a star with more than ``max_clipped_share`` of its core clipped
   is dropped, and the steps run again from the original fluxes;
5. the coverage of the phases: the weighted spread of the phases, the
   inflation of the variance of the kernel at each of the 121 phases over
   that of a weighted stack of the same stars, and the effective number of
   stars;
6. the kernel at every phase: the phase quadratic of the core, normalised on
   the footprint, blended into the azimuthal profile of the stars between 6
   and 8 pixels from the displaced centre, negative values set to zero, each
   phase normalised, as the ``subpixel_kernels`` function of the empirical
   PSF builder does; the share of the sum of each phase that setting its
   negative values to zero removes, and its lowest value over its peak, are
   recorded, with a warning when a share exceeds ``CLIPPED_WARNING``;
7. the azimuthal profile of the stars (:func:`star_profile`), with its
   azimuthal modes, the uncertainty of its encircled energy and the flux that
   setting its negative rings to zero adds;
8. the record, with the interval of the floor from a parametric bootstrap
   of steps 2 to 4, which draws the noise of the pixels with the declared
   correlation and is conditional on the stars;
9. the identity, which holds the settings, the selection, the rules of this
   way, of the wings and of the checks, the profile of the stars and the
   digests of the image, the labels and the excluded pixels;
10. the checks common to both ways
    (:func:`~baymorph.preparation.psf.product.assemble_psf`).

The quadratic model in the phase has an error of its own: without noise,
with stars at uniform phases, it misses the exact kernel by about one per cent
of the peak at the extreme phases for the widths of the validated domain, and
the floor absorbs it. In practice the bounds on the leverage and on the
inflation of the variance need at least 16 stars of similar weight, 20 to 24
with skewed weights.

Positions are 0-based pixel coordinates of the image, ``x`` along the
columns. The phase of a star is ``(window_x - x, window_y - y)``, the pixel
of the centre of its window less its window centroid, so that a star is the
kernel at its phase: the convention of the cube. Every stop is a
:class:`~baymorph.preparation.psf.product.PSFStageError` that carries the
cause, the numbers, the remedy and the record built so far; the errors of the
caller's arguments are plain :class:`TypeError` or :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any
from warnings import warn

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats
from scipy.fft import next_fast_len
from scipy.optimize import brentq

from baymorph.pipeline.empirical_psf_builder import (
    CENTROID_MAX_ITERATIONS,
    CENTROID_TOLERANCE,
    MIN_RING_PIXELS,
    SIGMA_CLIP,
    WINDOW_RULE,
    WINDOW_SIGMA,
    WING_BLEND,
    WING_START,
    BuilderSettings,
    StarWindowCut,
    combine_profiles,
    far_sky,
    other_sources,
    ring_profile,
    star_window,
    window_holds,
)
from baymorph.preparation.identity import array_sha256, stage_identity
from baymorph.preparation.psf import stars as selection_rules
from baymorph.preparation.psf.from_file import (
    ENCIRCLED_RADII,
    NEGATIVE_RINGS_LIMIT,
    _negative_rings_warning,
    wings_rule,
)
from baymorph.preparation.psf.product import (
    DEFAULT_SUPPORT,
    FLUX_WITHIN_SUPPORT,
    PSF_STAGE,
    PSF_VERSION,
    ImagePSF,
    PSFStageError,
    StarProfile,
    assemble_psf,
    checks_rule,
    profile_settings,
)
from baymorph.preparation.psf.stars import StarSelection
from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR

FloatArray = NDArray[np.float64]

CORE_RADIUS = WING_START + WING_BLEND
"""Radius, in pixels from the centre of the footprint, of the core: the
pixels where the phase regression makes the kernel, and on which the
weights, the floor and the clipping are measured. Beyond it the kernel is the
azimuthal profile of the stars."""

REGRESSION_TERMS = 6
"""Number of coefficients of the quadratic in the phase,
``(1, p_x, p_y, p_x**2, p_x p_y, p_y**2)``: the fewest stars that the
regression needs."""

TESTABLE_STARS = REGRESSION_TERMS + 2
"""Fewest stars left at a pixel of the footprint at which their standardised
residuals are tested for an outlier. With six stars the phase quadratic
passes through every star, so their residuals are rounding; with seven, one
degree of freedom, the residuals are one vector times a number, so every
standardised residual has the same size and the outlier cannot be told from
the other stars. A pixel with fewer stars left, and a residual whose
standardised value is not defined, is not tested, and the record of the
clipping lists it."""

FLOOR_TOLERANCE = 1.0e-4
"""Change of the floor between two steps of the fixed point of the floor and
the weights below which it has converged."""

FLOOR_ITERATIONS = 20
"""Largest number of steps of that fixed point; the record says whether it
converged."""

FLOOR_START = 1.0e-3
"""First upper end of the search for the root of the equation of the floor,
doubled until the root is bracketed."""

FLOOR_LIMIT = 1.0
"""Largest floor that the search brackets. The score of the floor is bounded,
so one outlier, such as a cosmic ray, adds at most ``clip_sigma**2`` to it and
does not reach this limit; when the score stays positive up to it, the floor
is held at the limit, recorded as capped, the clipping runs, and the floor is
solved again on the pixels left. A floor still capped after the clipping, a
scatter of the stars about the phase model as large as the kernel itself,
means that they do not share one PSF, and the build stops."""

FLOOR_INTERVAL = (0.05, 0.95)
"""Quantiles of the bootstrap replicates of the floor that bound its
interval."""

CLIP_PASSES = 6
"""Largest number of passes of the clipping. Each pass takes out, at each
pixel of the core, only the star whose residual lies farthest beyond
``clip_sigma`` standard deviations: a strong outlier pushes the residuals of
the other stars at its pixel outward through the regression, and clipping
every star beyond the bound at once would take them out with it. Six passes
clear six outlying stars at one pixel."""

MODES = (1, 2, 3, 4, 5, 6, 7, 8)
"""Azimuthal modes ``m`` whose amplitude in the profile of the stars is
recorded: the spikes of the Hubble Space Telescope are ``m = 4`` and ``8``,
the pattern of the James Webb Space Telescope ``m = 6``."""

MODE_REACH = 30.0
"""Radius, in pixels, out to which the azimuthal modes are recorded."""

MODE_MINIMUM_PIXELS = 2 * MODES[-1] + 1
"""Fewest free pixels of a ring of one star in which its modes are
measured: enough to separate the cosine and the sine of the highest mode."""

CLIPPED_WARNING = 5.0e-3
"""Share of the sum of a phase that setting the negative values of its kernel
to zero may remove without a warning. The level is interim, the tolerance of
the wing mode of the comparison with the stars; no share stops the build."""

PRACTICAL_MINIMUM = (
    "at least 16 stars of similar weight, 20-24 with skewed weights: with fewer, "
    "the bounds on the leverage and on the inflation of the variance refuse most "
    "geometries of the phases"
)
"""The practical minimum of stars for the bounds of the regression, in words:
with 12 stars of equal weight the two bounds together refuse 28 per cent of
uniform random phase geometries, 4.4 per cent with 16; with log-normal
weights of unit scatter, 19 per cent with 16 and 2.8 per cent with 24."""

LEVERAGE_WORDS = (
    "a star of leverage h shows a pixel outlier at clip_sigma standard deviations "
    "of its residual only from clip_sigma / sqrt(1 - h) standard deviations of the "
    "pixel up: from 22 at h = 0.95 and clip_sigma = 5"
)
"""Why the leverage is bounded, in words."""

_FACTOR = SUBPIXEL_FACTOR
_CENTRE = (SUBPIXEL_FACTOR - 1) // 2
_PHASES = (np.arange(SUBPIXEL_FACTOR) - _CENTRE) / SUBPIXEL_FACTOR
_GRID = np.array([(px, py) for py in _PHASES for px in _PHASES])
"""The 121 phases of the cube, ``(p_x, p_y)``, row by row of the cube."""


def _design(phases: FloatArray) -> FloatArray:
    """Return the rows ``(1, p_x, p_y, p_x**2, p_x p_y, p_y**2)`` of phases."""
    dx, dy = phases[:, 0], phases[:, 1]

    return np.column_stack([np.ones_like(dx), dx, dy, dx**2, dx * dy, dy**2])


_GRID_DESIGN = _design(_GRID)


# --- The settings ---------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class StarsBuildSettings:
    """The settings of the build of the PSF from the stars.

    The defaults are interim values, to be calibrated on synthetic fields.
    ``gain`` has no default: declare it, or declare ``gain=None`` with
    ``source_variance_absent=True``. ``noise_correlation`` has no default
    either: declare the correlation of the noise of the image, or ``None``
    for white noise.

    Parameters
    ----------
    support : int, default=DEFAULT_SUPPORT
        Side, in pixels, of the kernel and of every phase; odd, and large
        enough to hold the footprint of the stars.
    gain : float or None
        The effective gain ``g``, such that the variance of the light of a
        source ``m`` is ``m / g`` in the units of the image squared; None
        only with ``source_variance_absent``.
    gain_source : str or None, default=None
        Where the gain comes from, recorded; required with a gain.
    source_variance_absent : bool, default=False
        Declare that the light of the sources adds no variance, so that the
        weights hold the sky and the floor only; the record keeps it as a
        limitation.
    min_effective_stars : float, default=6.0
        Smallest effective number of stars, Kish's ``1 / sum(w_hat**2)``.
    max_leverage : float, default=0.95
        Largest leverage of a star in the phase regression, in ``(0, 1]``.
    max_vif : float, default=1000.0
        Largest inflation of the variance of the kernel at a phase over that
        of the weighted stack of the same stars, at least 1.
    min_phase_spread : float, default=0.1
        Smallest weighted standard deviation of the phases along each axis,
        in pixels.
    clip_sigma : float, default=5.0
        Residuals beyond this many standard deviations are clipped, one star
        per pixel in each of at most :data:`CLIP_PASSES` passes; it also
        bounds the score of the floor and flags the pixels of the windows
        beyond the core.
    max_clipped_share : float, default=0.01
        Largest share of the core of a star that may be clipped before the
        star is dropped, in ``[0, 1)``.
    floor_bootstrap : int, default=200
        Number of bootstrap replicates of the interval of the floor; 0 skips
        the interval.
    seed : int or None, default=None
        Seed of the bootstrap; required when ``floor_bootstrap`` is positive.
    noise_correlation : array-like or None
        The stationary correlation of the noise of the image on a square grid
        of lags of odd side, 1 at its centre and symmetric under the
        inversion of the lags, with a sum of at least 1; ``None`` declares
        white noise, which the record keeps. No default, as for the gain: the
        noise of a resampled image, drizzled or interpolated, is correlated,
        and taken as white it would make the errors that the stage derives
        from the noise too small, those of the profile of the stars, of the
        interval of the floor, of the centring and of the comparison with the
        stars. Its sum multiplies the variances of sums of pixels: the errors
        of the profile of the stars are multiplied by its square root.
    accept_outside_domain : bool, default=False
        Accept a PSF whose width lies outside the domain where the rendering
        was validated; the record keeps it.
    sky_inner_radius, sky_outer_radius : float, default=80.0, 160.0
        The ring of the sky of each star, in pixels, beyond its light and
        beyond the half-side of the support.
    mask_growth_pixels : int, default=5
        Growth, in pixels, of the segments of the other sources masked in
        the sky ring and in the profile of each star.

    Raises
    ------
    TypeError
        If a setting has the wrong type.
    ValueError
        If a setting is outside its range or contradicts another.
    """

    support: int = DEFAULT_SUPPORT
    gain: float | None
    gain_source: str | None = None
    source_variance_absent: bool = False
    min_effective_stars: float = 6.0
    max_leverage: float = 0.95
    max_vif: float = 1000.0
    min_phase_spread: float = 0.1
    clip_sigma: float = 5.0
    max_clipped_share: float = 0.01
    floor_bootstrap: int = 200
    seed: int | None = None
    noise_correlation: tuple[tuple[float, ...], ...] | None = field(repr=False)
    accept_outside_domain: bool = False
    sky_inner_radius: float = 80.0
    sky_outer_radius: float = 160.0
    mask_growth_pixels: int = 5

    def __post_init__(self) -> None:
        name = "StarsBuildSettings"
        support = _count(f"{name}.support", self.support, least=1)

        if support % 2 != 1 or support < 2 * int(CORE_RADIUS) + 1:
            raise ValueError(
                f"{name}.support must be odd and at least {2 * int(CORE_RADIUS) + 1} "
                f"px, so that the core fits; got {support}."
            )

        object.__setattr__(self, "support", support)

        for key in ("source_variance_absent", "accept_outside_domain"):
            if not isinstance(getattr(self, key), bool):
                raise TypeError(f"{name}.{key} must be a bool.")

        if self.gain is None:
            if not self.source_variance_absent:
                raise ValueError(
                    f"{name}.gain is None: declare the gain, or declare "
                    "source_variance_absent=True to build without the variance of "
                    "the light of the sources, which the record keeps."
                )

            if self.gain_source is not None:
                raise ValueError(f"{name}.gain_source goes with a gain.")
        else:
            object.__setattr__(self, "gain", _positive(f"{name}.gain", self.gain))

            if self.source_variance_absent:
                raise ValueError(
                    f"{name} declares a gain and source_variance_absent together."
                )

            if not isinstance(self.gain_source, str) or not self.gain_source.strip():
                raise ValueError(
                    f"{name}.gain_source must say where the gain comes from."
                )

        object.__setattr__(
            self,
            "min_effective_stars",
            _positive(f"{name}.min_effective_stars", self.min_effective_stars),
        )
        leverage = _positive(f"{name}.max_leverage", self.max_leverage)

        if leverage > 1.0:
            raise ValueError(f"{name}.max_leverage must lie in (0, 1]; got {leverage}.")

        object.__setattr__(self, "max_leverage", leverage)
        vif = _positive(f"{name}.max_vif", self.max_vif)

        if vif < 1.0:
            raise ValueError(f"{name}.max_vif must be at least 1; got {vif}.")

        object.__setattr__(self, "max_vif", vif)
        spread = _finite(f"{name}.min_phase_spread", self.min_phase_spread)

        if spread < 0.0:
            raise ValueError(f"{name}.min_phase_spread must not be negative.")

        object.__setattr__(self, "min_phase_spread", spread)
        object.__setattr__(
            self, "clip_sigma", _positive(f"{name}.clip_sigma", self.clip_sigma)
        )
        share = _finite(f"{name}.max_clipped_share", self.max_clipped_share)

        if not 0.0 <= share < 1.0:
            raise ValueError(
                f"{name}.max_clipped_share must lie in [0, 1); got {share}."
            )

        object.__setattr__(self, "max_clipped_share", share)
        object.__setattr__(
            self,
            "floor_bootstrap",
            _count(f"{name}.floor_bootstrap", self.floor_bootstrap, least=0),
        )

        if self.seed is not None:
            object.__setattr__(self, "seed", _count(f"{name}.seed", self.seed, least=0))

        if self.floor_bootstrap > 0 and self.seed is None:
            raise ValueError(
                f"{name}.seed is required for the bootstrap interval of the floor; "
                "declare a seed, or floor_bootstrap=0 to skip the interval."
            )

        if self.noise_correlation is not None:
            object.__setattr__(
                self,
                "noise_correlation",
                _correlation_kernel(self.noise_correlation),
            )

        inner = _positive(f"{name}.sky_inner_radius", self.sky_inner_radius)
        outer = _positive(f"{name}.sky_outer_radius", self.sky_outer_radius)

        if not support // 2 < inner < outer:
            raise ValueError(
                f"{name} needs the half-side of the support, {support // 2} px, below "
                f"sky_inner_radius, {inner} px, below sky_outer_radius, {outer} px."
            )

        object.__setattr__(self, "sky_inner_radius", inner)
        object.__setattr__(self, "sky_outer_radius", outer)
        object.__setattr__(
            self,
            "mask_growth_pixels",
            _count(f"{name}.mask_growth_pixels", self.mask_growth_pixels, least=0),
        )

    @property
    def correlation(self) -> FloatArray | None:
        """The kernel of the noise correlation as an array, or None if white."""
        if self.noise_correlation is None:
            return None

        return np.array(self.noise_correlation, dtype=np.float64)

    @property
    def correlation_factor(self) -> float:
        """The square root of the sum of the noise correlation; 1 if white."""
        kernel = self.correlation

        return 1.0 if kernel is None else math.sqrt(float(kernel.sum()))

    def builder_settings(self) -> BuilderSettings:
        """Return the radii of the empirical PSF builder for these settings."""
        return BuilderSettings(
            sky_inner_radius=self.sky_inner_radius,
            sky_outer_radius=self.sky_outer_radius,
            mask_growth_pixels=self.mask_growth_pixels,
            support_half_size=self.support // 2,
        )

    def as_record(self) -> dict[str, Any]:
        """Return the settings as JSON-compatible data, the correlation by digest."""
        kernel = self.correlation

        return {
            "support": self.support,
            "gain": self.gain,
            "gain_source": self.gain_source,
            "source_variance_absent": self.source_variance_absent,
            "min_effective_stars": self.min_effective_stars,
            "max_leverage": self.max_leverage,
            "max_vif": self.max_vif,
            "min_phase_spread": self.min_phase_spread,
            "clip_sigma": self.clip_sigma,
            "max_clipped_share": self.max_clipped_share,
            "floor_bootstrap": self.floor_bootstrap,
            "seed": self.seed,
            "noise_correlation": (
                None
                if kernel is None
                else {
                    "side": int(kernel.shape[0]),
                    "sum": float(kernel.sum()),
                    "digest": array_sha256(kernel),
                }
            ),
            "accept_outside_domain": self.accept_outside_domain,
            "sky_inner_radius": self.sky_inner_radius,
            "sky_outer_radius": self.sky_outer_radius,
            "mask_growth_pixels": self.mask_growth_pixels,
        }


def _correlation_kernel(value: Any) -> tuple[tuple[float, ...], ...]:
    """Return a validated kernel of the noise correlation as nested tuples."""
    kernel = np.asarray(value)

    if kernel.dtype.kind not in "iuf":
        raise TypeError(
            "StarsBuildSettings.noise_correlation must hold real numbers; got dtype "
            f"{kernel.dtype}."
        )

    kernel = np.asarray(kernel, dtype=np.float64)

    if (
        kernel.ndim != 2
        or kernel.shape[0] != kernel.shape[1]
        or kernel.shape[0] % 2 != 1
    ):
        raise ValueError(
            "StarsBuildSettings.noise_correlation must be a square grid of lags of "
            f"odd side; got the shape {kernel.shape}."
        )

    if not np.all(np.isfinite(kernel)):
        raise ValueError("StarsBuildSettings.noise_correlation must be finite.")

    centre = kernel.shape[0] // 2

    if kernel[centre, centre] != 1.0:
        raise ValueError(
            "StarsBuildSettings.noise_correlation must be 1 at its centre, the "
            f"correlation of a pixel with itself; got {kernel[centre, centre]!r}."
        )

    if np.max(np.abs(kernel - kernel[::-1, ::-1])) > 1.0e-12:
        raise ValueError(
            "StarsBuildSettings.noise_correlation must be symmetric under the "
            "inversion of the lags, rho(-k) = rho(k), as a stationary correlation is."
        )

    total = float(kernel.sum())

    if total < 1.0:
        raise ValueError(
            f"StarsBuildSettings.noise_correlation sums to {total:.6g}, below 1: the "
            "errors of the profile of the stars are multiplied by the square root "
            "of the sum, which may not lower them below those of white noise."
        )

    return tuple(tuple(float(item) for item in row) for row in kernel)


# --- The rules ------------------------------------------------------------------


def rule() -> dict[str, Any]:
    """Return the rules of the way from the stars, as identities hold them.

    Returns
    -------
    dict
        JSON-serializable: the constants of this module and of the empirical
        PSF builder that the way uses, the words of the weights, the floor,
        the leverage, the clipping, the coverage of the phases, the kernels
        and the profile, the practical minimum, and the rules of the
        selection, :func:`baymorph.preparation.psf.stars.rule`. The rules of
        the wings and of the checks common to both ways enter the identity
        beside them.
    """
    return {
        "subpixel_factor": SUBPIXEL_FACTOR,
        "core_radius": CORE_RADIUS,
        "wing_start": WING_START,
        "wing_blend": WING_BLEND,
        "regression_terms": REGRESSION_TERMS,
        "window_sigma": WINDOW_SIGMA,
        "window_centroid_tolerance": CENTROID_TOLERANCE,
        "window_centroid_iterations": CENTROID_MAX_ITERATIONS,
        "sky_clip_sigma": SIGMA_CLIP,
        "min_ring_pixels": MIN_RING_PIXELS,
        "floor_tolerance": FLOOR_TOLERANCE,
        "floor_iterations": FLOOR_ITERATIONS,
        "floor_start": FLOOR_START,
        "floor_limit": FLOOR_LIMIT,
        "floor_interval": list(FLOOR_INTERVAL),
        "clip_passes": CLIP_PASSES,
        "testable_stars": TESTABLE_STARS,
        "modes": list(MODES),
        "mode_reach": MODE_REACH,
        "mode_minimum_pixels": MODE_MINIMUM_PIXELS,
        "negative_rings_limit": NEGATIVE_RINGS_LIMIT,
        "clipped_warning": CLIPPED_WARNING,
        "encircled_radii": list(ENCIRCLED_RADII),
        "stars": (
            "the window of 2 half + 1 pixels about the pixel nearest the window "
            "centroid of each star (Gaussian window of window_sigma px, iterated), "
            "half the smallest half-size of the selection, less the sigma-clipped "
            "median of its sky ring, divided by its sum F; the noise s of the star "
            "is the sigma-clipped standard deviation of the ring; the phase is the "
            "pixel of the centre of the window less the window centroid; "
            + WINDOW_RULE
        ),
        "weights": (
            "V_ik = s_i^2 / F_i^2 + max(K_ik, 0) / (g F_i) + eps^2 K_ik^2 on the "
            "pixels within core_radius of the centre of the window, K the current "
            "kernel at the phase of star i, started from the weighted mean of the "
            "stars; w_i = 1 / sum_k V_ik; the coefficients of the phase quadratic "
            "A = (X^T W X)^-1 X^T W, the hat matrix H = X A"
        ),
        "floor": (
            "theta = eps^2 >= 0 solves the bounded Gaussian score sum (B / Var) "
            "[min(z^2, c^2) - beta(c)] = 0 over the pixels of the core not "
            "clipped, r = (I - H) p, Var(r_ik) = A + theta B = sum_j ((I - H)_ij)^2 "
            "V_jk(eps), A its part at eps = 0 and B = sum_j ((I - H)_ij)^2 K_jk^2, "
            "z^2 = r^2 / Var, c = clip_sigma and beta(c) = E[min(Z^2, c^2)] = "
            "2 Phi(c) - 1 - 2 c phi(c) + 2 c^2 (1 - Phi(c)) for a standard normal "
            "Z: no pixel adds more than c^2, and the pixels where the floor does "
            "not enter the variance weigh about nothing; H, w and K are held at "
            "the current step; the weights and the kernel are computed again and "
            "the equation solved again until eps moves by less than "
            "floor_tolerance, in at most floor_iterations steps; eps = 0 when the "
            "score is not positive at eps = 0; eps = floor_limit, capped, when it "
            "stays positive up to it; a floor still capped after the clipping "
            "stops the build"
        ),
        "leverage": (
            "h_i = H_ii; refused above max_leverage; " + LEVERAGE_WORDS
        ),
        "clip": (
            "z_ik = r_ik / sqrt(Var(r_ik)), r = (I - H) p and Var(r_ik) = sum_j "
            "((I - H)_ij)^2 V_jk(eps), with the hat matrix H of pixel k, at every "
            "pixel of the footprint; a pixel is tested only where at least "
            "testable_stars stars are left, and a star there only where its z is "
            "defined, the others listed as untested; in each pass, at each "
            "tested pixel k of the core, only the star not yet clipped of the "
            "largest |z| beyond clip_sigma leaves the fit at pixel k, where the "
            "coefficients are computed again with w_i = 0, and stays out; at each "
            "tested pixel k of the windows beyond the core, only the star not yet "
            "out of the largest |z| beyond clip_sigma, by the same z, is flagged "
            "in a pass and stays out too; "
            "then the flux of every star with clipped or flagged pixels is F_i = "
            "sum_(k kept) y_ik / (1 - sum_(k out) K_ik), K_i the fitted kernel at "
            "star i of unit sum on the window, fitted without those pixels, so "
            "taken there from the other stars, which sets p_i, s_i^2 / F_i^2, 1 / "
            "(g F_i), V and the weights again; the floor is solved again on the "
            "pixels left, removed from both sides; at most clip_passes passes; a "
            "star with more than max_clipped_share of its core clipped is dropped "
            "and the steps run again from the floor and the original fluxes; the "
            "pixels of the core where fewer than testable_stars stars are left "
            "at the end, at which no outlier is tested any more, all of them "
            "with fewer stars kept, are counted and warned of"
        ),
        "coverage": (
            "the spread of the phases along each axis, the standard deviation "
            "weighted by w / sum w, at least min_phase_spread; VIF(p) = (sum w) "
            "x(p)^T (X^T W X)^-1 x(p) at the 121 phases at most max_vif; "
            "sigma_K(p) = sqrt(x(p)^T (X^T W X)^-1 x(p)); N_eff = 1 / sum (w / sum "
            "w)^2 at least min_effective_stars; the leverage is checked again on "
            "the final weights"
        ),
        "kernels": (
            "at each phase p the quadratic x(p)^T A p on the footprint, with the "
            "coefficients of the clipped pixels, normalised on the footprint, "
            "blended into the profile of the stars interpolated at the distance "
            "from the displaced centre with the weight clip((d - wing_start) / "
            "wing_blend, 0, 1), negative values set to zero, normalised; the "
            "share of the sum of each phase before the clip that setting them "
            "to zero removes and its lowest value over its peak recorded, with "
            "a warning when a share exceeds clipped_warning; the profile is set "
            "to zero where negative and beyond the last ring edge"
        ),
        "profile": (
            "the sigma-clipped mean of each ring of each star over its flux F, the "
            "inverse-variance mean over the stars, the errors multiplied by the "
            "square root of the sum of the noise correlation; rings of 0.5 px out "
            "to 8 px, 1 px to 20 px, 2 px to 40 px and 4 px beyond"
        ),
        "bootstrap": (
            "replicates p* = the fitted kernel at the phase of each star plus "
            "Gaussian noise n_k = sqrt(V_k(eps_hat)) (g * xi)_k on the core, xi "
            "white and g of spectrum sqrt(max(rho_hat, 0)), the square root of the "
            "spectrum of the declared correlation, so that g correlated with "
            "itself is rho (g the identity when the noise is white); each repeats "
            "the floor and the clipping on the kept stars; the interval is the "
            "floor_interval quantiles of the replicates, conditional on the stars: "
            "it redraws the noise of the pixels, not the scatter of the stars"
        ),
        "practical_minimum": PRACTICAL_MINIMUM,
        "selection": selection_rules.rule(),
    }


# --- The products ---------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class StarsFit:
    """The state of the regression of the stars that the checks of a PSF read.

    It is kept in memory beside the product and never stored. Every array is
    a read-only float64 copy, except ``clipped`` and ``core`` (bool) and
    ``labels`` (int64). ``N`` is the number of stars kept and ``S`` the side
    of their footprint, ``2 half + 1``.

    Parameters
    ----------
    windows : ndarray
        The normalised windows ``p_i``, shaped ``(N, S, S)``: the windows less
        their sky, each divided by its flux ``F_i``.
    variances : ndarray
        The variance ``V_ik`` of every pixel of every window at the final
        floor, shaped ``(N, S, S)``; its sum over the core is ``1 / w_i``.
    phases : ndarray
        The phase of every star, ``(N, 2)``, ``(p_x, p_y)`` in pixels.
    positions : ndarray
        The window centroid of every star, ``(N, 2)``, ``(x, y)`` in pixels of
        the image.
    fluxes, skies, noises : ndarray
        The flux ``F_i`` of each window less its sky, the sky and the noise
        ``s_i`` of its far ring, each ``(N,)``, in the units of the image.
        ``F_i`` is the sum of the window, or, for a star with clipped or
        flagged pixels, the sum of its other pixels over the share of the
        fitted kernel they hold.
    labels : ndarray
        The labels of the stars in the segmentation, ``(N,)``.
    design : ndarray
        The rows ``(1, p_x, p_y, p_x**2, p_x p_y, p_y**2)`` of the stars,
        ``(N, 6)``.
    weights : ndarray
        The weights ``w_i = 1 / sum_core V_ik``, not normalised, ``(N,)``.
    clipped : ndarray of bool
        The pixels that left the fit of each star, ``(N, S, S)``: the pixels
        of the core clipped by the robust regression and the pixels of the
        window beyond the core flagged by the same standardised residual,
        its deviation from the fitted kernel over the exact standard
        deviation of that residual. Both are out of the regression at those
        pixels and out of the flux of the star.
    coefficients : ndarray
        The coefficients of the phase quadratic at every pixel,
        ``(6, N, S, S)``: the weight of star ``i`` in the kernel at phase
        ``p`` and pixel ``k`` is ``sum_m x_m(p) coefficients[m, i, k]``,
        which sums to 1 over the stars at every phase and pixel.
    hat : ndarray
        The hat matrix of the regression without the clipped pixels,
        ``(N, N)``.
    leverages : ndarray
        Its diagonal, ``(N,)``.
    floor : float
        The floor ``eps``.
    half : int
        The half-size of the footprint, in pixels.
    core : ndarray of bool
        The pixels of the footprint within the core radius of its centre,
        ``(S, S)``.
    ring_edges : ndarray
        The edges of the rings of the profiles, ``(R + 1,)``, in pixels.
    ring_radius, ring_value, ring_error : ndarray
        The ring profile of every star, ``(N, R)``: the mean radius, the mean
        over the flux of the star and its standard error of every ring, NaN
        where the star does not measure the ring.
    profile : StarProfile
        The azimuthal profile of the stars, for the wings.
    noise_correlation : ndarray or None
        The declared kernel of the noise correlation, or None for white
        noise.
    gain : float or None
        The declared gain, or None.

    Raises
    ------
    ValueError
        If the shapes of the arrays do not agree.
    """

    windows: FloatArray = field(repr=False)
    variances: FloatArray = field(repr=False)
    phases: FloatArray = field(repr=False)
    positions: FloatArray = field(repr=False)
    fluxes: FloatArray = field(repr=False)
    skies: FloatArray = field(repr=False)
    noises: FloatArray = field(repr=False)
    labels: NDArray[np.int64] = field(repr=False)
    design: FloatArray = field(repr=False)
    weights: FloatArray = field(repr=False)
    clipped: NDArray[np.bool_] = field(repr=False)
    coefficients: FloatArray = field(repr=False)
    hat: FloatArray = field(repr=False)
    leverages: FloatArray = field(repr=False)
    floor: float
    half: int
    core: NDArray[np.bool_] = field(repr=False)
    ring_edges: FloatArray = field(repr=False)
    ring_radius: FloatArray = field(repr=False)
    ring_value: FloatArray = field(repr=False)
    ring_error: FloatArray = field(repr=False)
    profile: StarProfile = field(repr=False)
    noise_correlation: FloatArray | None = field(repr=False)
    gain: float | None

    def __post_init__(self) -> None:
        count = len(self.windows)
        side = 2 * int(self.half) + 1
        shapes = {
            "windows": (count, side, side),
            "variances": (count, side, side),
            "phases": (count, 2),
            "positions": (count, 2),
            "fluxes": (count,),
            "skies": (count,),
            "noises": (count,),
            "labels": (count,),
            "design": (count, REGRESSION_TERMS),
            "weights": (count,),
            "clipped": (count, side, side),
            "coefficients": (REGRESSION_TERMS, count, side, side),
            "hat": (count, count),
            "leverages": (count,),
            "core": (side, side),
        }

        for name, shape in shapes.items():
            array = np.asarray(getattr(self, name))

            if array.shape != shape:
                raise ValueError(
                    f"StarsFit.{name} must have the shape {shape}; got {array.shape}."
                )

            if array.dtype == np.bool_:
                kind = np.bool_
            elif name == "labels":
                kind = np.int64
            else:
                kind = np.float64

            copy = np.array(array, dtype=kind, copy=True)
            copy.setflags(write=False)
            object.__setattr__(self, name, copy)

        rings = len(self.ring_edges) - 1

        for name in ("ring_radius", "ring_value", "ring_error"):
            array = np.array(getattr(self, name), dtype=np.float64, copy=True)

            if array.shape != (count, rings):
                raise ValueError(
                    f"StarsFit.{name} must have the shape {(count, rings)}; got "
                    f"{array.shape}."
                )

            array.setflags(write=False)
            object.__setattr__(self, name, array)

        edges = np.array(self.ring_edges, dtype=np.float64, copy=True)
        edges.setflags(write=False)
        object.__setattr__(self, "ring_edges", edges)

        if self.noise_correlation is not None:
            kernel = np.array(self.noise_correlation, dtype=np.float64, copy=True)
            kernel.setflags(write=False)
            object.__setattr__(self, "noise_correlation", kernel)


@dataclass(frozen=True, eq=False)
class StarsBuild:
    """The PSF made from the stars of an image, with the state of its fit.

    Parameters
    ----------
    psf : ImagePSF
        The product of the stage, of the route ``"stars"``.
    fit : StarsFit
        The state of the regression of the stars, which the checks of a PSF
        against the stars read; kept in memory, never stored.
    """

    psf: ImagePSF
    fit: StarsFit


# --- The stars on the footprint ---------------------------------------------------


def _footprint_core(half: int) -> NDArray[np.bool_]:
    """Return the pixels of a footprint within the core radius of its centre."""
    offsets = np.arange(-half, half + 1, dtype=float)

    return np.hypot(offsets[None, :], offsets[:, None]) <= CORE_RADIUS


def _extract(
    data: FloatArray,
    segments: NDArray[np.int64],
    mask: NDArray[np.bool_],
    stars: Sequence[Mapping[str, Any]],
    half: int,
    radii: BuilderSettings,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the usable stars on the footprint and the entry of every star."""
    no_data = mask if np.any(mask) else None
    usable: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []

    for index, star in enumerate(stars):
        x, y = float(star["x"]), float(star["y"])
        half_size = int(star["half_size"])
        entry: dict[str, Any] = {
            "index": index,
            "label": int(star["label"]),
            "x": x,
            "y": y,
            "half_size": half_size,
            "fate": "kept",
        }
        entries.append(entry)

        if window_holds(mask, x=x, y=y, half_size=half_size):
            raise PSFStageError(
                f"The cutout of the star of label {entry['label']} at ({x:.1f}, "
                f"{y:.1f}) holds excluded pixels: the selection was made with "
                "another mask of excluded pixels. Select the stars again with the "
                "mask of this build.",
                record={"stars": entries},
            )

        try:
            sky = far_sky(data, segments, x, y, radii, no_data)
        except ValueError as error:
            entry.update(fate="dropped", cut="sky_ring", reason=str(error))
            continue

        entry["sky"], entry["noise"] = sky

        if not sky[1] > 0.0:
            entry.update(
                fate="dropped",
                cut="no_sky_noise",
                reason="the sky ring of the star holds no noise",
            )
            continue

        try:
            window = star_window(
                data, star, half, sky, excluded=no_data, labels=segments
            )
        except StarWindowCut as cut:
            entry.update(fate="dropped", cut=cut.cut, reason=cut.reason)
            continue
        except (ValueError, RuntimeError) as error:
            entry.update(fate="dropped", cut="centroid", reason=str(error))
            continue

        entry.update(
            centroid=[window["x"], window["y"]],
            phase=[float(value) for value in window["phase"]],
            flux=window["flux"],
        )
        usable.append({**window, "entry": entry})

    return usable, entries


def _left_out_words(entries: Sequence[Mapping[str, Any]]) -> str | None:
    """Return the words that name every star left out on the footprint.

    Parameters
    ----------
    entries : sequence of Mapping
        The entries of the stars, with ``fate`` and, for a star left out,
        ``label``, ``cut`` and ``reason``.

    Returns
    -------
    str or None
        How many stars were left out and, for each, its label, its cut and the
        reason; None when none was.
    """
    dropped = [entry for entry in entries if entry.get("fate") == "dropped"]

    if not dropped:
        return None

    named = "; ".join(
        f"label {entry['label']}, {entry['cut']}: {entry['reason']}"
        for entry in dropped
    )

    return (
        "the stars left out because they could not be cut on the footprint, "
        f"{len(dropped)} of {len(entries)}: {named}"
    )


def _ring_profiles(
    data: FloatArray,
    segments: NDArray[np.int64],
    mask: NDArray[np.bool_],
    usable: Sequence[Mapping[str, Any]],
    radii: BuilderSettings,
) -> list[dict[str, FloatArray]]:
    """Return the ring profile of every usable star."""
    no_data = mask if np.any(mask) else None

    return [ring_profile(data, segments, star, radii, no_data) for star in usable]


def _combined_profile(
    profiles: Sequence[Mapping[str, FloatArray]],
    edges: FloatArray,
    half: int,
    factor: float,
) -> StarProfile:
    """Return the azimuthal profile of the stars from their ring profiles."""
    combined = combine_profiles(list(profiles))
    measured = np.isfinite(np.array([profile["value"] for profile in profiles]))
    rings = np.flatnonzero(measured.any(axis=0))

    return StarProfile(
        radius=combined["radius"],
        value=combined["value"],
        error=combined["error"] * factor,
        window_half_size=half,
        correlation_factor=factor,
        n_stars=len(profiles),
        inner=edges[rings],
        outer=edges[rings + 1],
    )


def star_profile(
    image: ArrayLike,
    stars: Sequence[Mapping[str, Any]],
    *,
    labels: ArrayLike,
    excluded: ArrayLike,
    half: int,
    settings: StarsBuildSettings,
) -> StarProfile:
    """Return the azimuthal profile of stars, for the wings of a PSF.

    Each star is cut on the footprint of half-size ``half`` about the pixel
    nearest its window centroid, less the sky of its far ring, as the way
    from the stars cuts it; its profile is the sigma-clipped mean of each ring
    about its window centroid divided by its flux in the footprint, the sum
    of its window, the other sources and the excluded pixels left out; the
    profiles of the stars are combined by their inverse variances, and the
    errors multiplied by the square root of the sum of the noise
    correlation. A star that the way from the stars cannot use is left out,
    and a ``UserWarning`` names each star left out, its cut and the reason;
    ``n_stars`` counts the stars in the profile.
    The build of the way from the stars divides each star it keeps by its
    flux after the clipping instead, which differs from the sum of its
    window for a star with clipped or flagged pixels.

    Parameters
    ----------
    image : array-like
        The image, sky included; finite outside the excluded pixels.
    stars : sequence of Mapping
        The stars, each with ``label``, ``x``, ``y`` and ``half_size``, as
        :class:`~baymorph.preparation.psf.stars.StarSelection` holds them.
    labels : array-like of int
        The segmentation of the detection, the shape of ``image``.
    excluded : array-like of bool
        The excluded pixels, ``True`` = excluded.
    half : int
        The half-size of the footprint in which the flux of each star is
        measured, in pixels.
    settings : StarsBuildSettings
        The radii of the sky ring, the growth of the masks, the support,
        which sets the reach of the rings, and the noise correlation.

    Returns
    -------
    StarProfile
        The profile per unit flux in the footprint, the sum of each window.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If an array has the wrong shape or ``half`` is not a positive integer.
    PSFStageError
        If no star can be used, or a cutout holds excluded pixels.
    """
    if not isinstance(settings, StarsBuildSettings):
        raise TypeError(
            f"star_profile takes StarsBuildSettings, not {type(settings).__name__}."
        )

    data, segments, mask = _arrays(image, labels, excluded)
    half = _count("half", half, least=1)
    stars = _stars(stars)
    radii = settings.builder_settings()
    usable, entries = _extract(data, segments, mask, stars, half, radii)

    if not usable:
        raise PSFStageError(
            "No star can be used for the profile of the stars: every star was "
            "dropped by its sky ring, its centroid or its window. Select other "
            "stars.",
            record={"stars": entries},
        )

    left_out = _left_out_words(entries)

    if left_out is not None:
        warn(f"The profile of the stars: {left_out}.", UserWarning, stacklevel=2)

    profiles = _ring_profiles(data, segments, mask, usable, radii)

    return _combined_profile(
        profiles, radii.ring_edges, half, settings.correlation_factor
    )


# --- The regression of the core ---------------------------------------------------


class _NumericalStop(Exception):
    """A numerical failure of the regression, made a stop where the record is.

    Parameters
    ----------
    message : str
        The cause and the remedy.
    numbers : Mapping
        The numbers of the failure, JSON-compatible.
    """

    def __init__(self, message: str, numbers: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.numbers = dict(numbers)


class _Regression:
    """The weighted phase regression of one step, pixel by pixel.

    The pixels of a star that were clipped take no part in the regression at
    those pixels: the pixels are grouped by the set of stars clipped there,
    and each group has its own coefficients ``A`` and hat matrix ``H``.
    """

    def __init__(
        self, design: FloatArray, weights: FloatArray, clip: NDArray[np.bool_]
    ) -> None:
        count = design.shape[0]
        patterns, inverse = np.unique(clip.T, axis=0, return_inverse=True)
        self.inverse = np.asarray(inverse).reshape(-1)
        self.patterns = patterns
        self.coefficients = np.empty((len(patterns), REGRESSION_TERMS, count))
        self.hats = np.empty((len(patterns), count, count))

        for index, pattern in enumerate(patterns):
            self.coefficients[index] = _coefficients(design, weights, pattern)
            self.hats[index] = design @ self.coefficients[index]

        self.global_coefficients = _coefficients(
            design, weights, np.zeros(count, dtype=bool)
        )
        self.hat = design @ self.global_coefficients
        self._groups = [
            (index, np.flatnonzero(self.inverse == index))
            for index in range(len(self.patterns))
        ]
        self._complements: dict[int, FloatArray] = {}

    def groups(self) -> list[tuple[int, NDArray[np.intp]]]:
        """Return each group of pixels with the index of its coefficients."""
        return self._groups

    def complement(self, index: int) -> FloatArray:
        """Return ``((I - H)_ij)^2`` of a group, elementwise."""
        if index not in self._complements:
            count = self.hat.shape[0]
            self._complements[index] = (np.eye(count) - self.hats[index]) ** 2

        return self._complements[index]

    def fitted(self, values: FloatArray) -> FloatArray:
        """Return the fitted values of every star at every pixel, ``H p``."""
        result = np.empty_like(values)

        for index, pixels in self.groups():
            result[:, pixels] = self.hats[index] @ values[:, pixels]

        return result

    def residual_variance(
        self, variances: FloatArray, pixels: NDArray[np.bool_]
    ) -> FloatArray:
        """Return ``sum_j ((I - H)_ij)^2 V_jk`` at the chosen pixels, else NaN."""
        result = np.full_like(variances, np.nan)

        for index, group in self.groups():
            chosen = group[pixels[group]]

            if chosen.size:
                result[:, chosen] = self.complement(index) @ variances[:, chosen]

        return result

    def per_pixel(self) -> FloatArray:
        """Return the coefficients of every pixel, ``(6, N, P)``."""
        count = self.hat.shape[0]
        result = np.empty((REGRESSION_TERMS, count, self.inverse.size))

        for index, pixels in self.groups():
            result[:, :, pixels] = self.coefficients[index][:, :, None]

        return result


def _coefficients(
    design: FloatArray, weights: FloatArray, clipped: NDArray[np.bool_]
) -> FloatArray:
    """Return the coefficients ``(X^T W X)^-1 X^T W`` without the clipped stars."""
    used = np.where(clipped, 0.0, weights)
    left = int(np.count_nonzero(used > 0.0))

    if left < REGRESSION_TERMS:
        raise _NumericalStop(
            f"At a pixel of the footprint only {left} stars are left after the "
            "clipping of the core and the flags beyond it, fewer than the "
            f"{REGRESSION_TERMS} coefficients of the phase quadratic. Use more "
            "stars, or the PSF from a file.",
            {"stars_left": left},
        )

    normal = design.T @ (used[:, None] * design)

    try:
        return np.linalg.solve(normal, design.T * used)
    except np.linalg.LinAlgError as error:
        raise _NumericalStop(
            "The phase regression is singular: the phases of the stars do not "
            "determine the six coefficients of the quadratic. Use stars of more "
            "varied phases, more stars, or the PSF from a file.",
            {"stars_left": left},
        ) from error


@dataclass
class _Step:
    """The state of the regression at one floor."""

    floor: float
    bound: str
    iterations: int
    converged: bool
    history: list[float]
    weights: FloatArray
    regression: _Regression
    kernel: FloatArray
    fitted: FloatArray
    variances: FloatArray
    residual_variance: FloatArray
    z: FloatArray


def _start_kernel(
    values: FloatArray, sky: FloatArray, poisson: FloatArray, core: NDArray[np.bool_]
) -> tuple[FloatArray, FloatArray]:
    """Return the weighted mean of the stars, the kernel of the first step.

    The weights are those of the mean of the stars without a floor; they are
    returned with the kernel.
    """
    mean = values.mean(axis=0)
    variances = sky[:, None] + poisson[:, None] * np.clip(mean, 0.0, None)[None, :]
    weights = 1.0 / variances[:, core].sum(axis=1)
    stack = (weights / weights.sum()) @ values

    return np.broadcast_to(stack, values.shape).copy(), weights


def _variances(
    kernel: FloatArray, sky: FloatArray, poisson: FloatArray, floor: float
) -> FloatArray:
    """Return ``V_ik`` for the kernel at the phase of each star."""
    return (
        sky[:, None]
        + poisson[:, None] * np.clip(kernel, 0.0, None)
        + floor**2 * kernel**2
    )


def _score_offset(clip_sigma: float) -> float:
    """Return ``beta(c) = E[min(Z**2, c**2)]`` for a standard normal ``Z``.

    ``2 Phi(c) - 1 - 2 c phi(c) + 2 c**2 (1 - Phi(c))``, written with the
    upper tail ``1 - Phi(c)`` so that it keeps its precision: ``1 - 1.1e-6``
    at ``c = 5``. It centres the bounded score of the floor, so that the
    score has zero mean for Gaussian residuals of the right variance.
    """
    tail = float(stats.norm.sf(clip_sigma))
    density = float(stats.norm.pdf(clip_sigma))

    return 1.0 - 2.0 * tail - 2.0 * clip_sigma * density + 2.0 * clip_sigma**2 * tail


def _floor_root(
    residuals: FloatArray,
    regression: _Regression,
    kernel: FloatArray,
    sky: FloatArray,
    poisson: FloatArray,
    used: NDArray[np.bool_],
    core: NDArray[np.bool_],
    clip_sigma: float,
) -> tuple[float, str]:
    """Return the floor and how it was found.

    With ``theta = eps**2``, the exact variance of a residual is
    ``Var = A + theta B``, ``A = sum_j ((I - H)_ij)**2 V_jk(0)`` and
    ``B = sum_j ((I - H)_ij)**2 K_jk**2``. The floor solves the bounded
    Gaussian score of ``theta`` over the pixels of the core that are used,

        ``sum (B / Var) [min(z**2, c**2) - beta(c)] = 0``,  ``z**2 = r**2 / Var``,

    ``c = clip_sigma`` and ``beta(c)`` of :func:`_score_offset`: the score of
    the Gaussian likelihood of ``theta`` with each squared standardised
    residual bounded at ``c**2``. A bounded score, so that no pixel
    contributes more than ``c**2``, and pixels where the floor does not enter
    the variance, ``B`` small beside ``A``, weigh about nothing.

    ``"root"``, a root of the equation; ``"truncated_at_zero"``, zero when the
    score is not positive at zero; ``"capped_at_limit"``, :data:`FLOOR_LIMIT`
    when it stays positive up to it.
    """
    base = _variances(kernel, sky, poisson, 0.0)
    slope = kernel**2
    base_spread = regression.residual_variance(base, core)
    slope_spread = regression.residual_variance(slope, core)
    chosen = used & core[None, :]
    squared = residuals[chosen] ** 2
    fixed = base_spread[chosen]
    rise = slope_spread[chosen]
    cap = clip_sigma**2
    offset = _score_offset(clip_sigma)

    def balance(floor: float) -> float:
        spread = fixed + floor * floor * rise

        return float(
            np.sum(rise / spread * (np.minimum(squared / spread, cap) - offset))
        )

    if balance(0.0) <= 0.0:
        return 0.0, "truncated_at_zero"

    low, high = 0.0, FLOOR_START

    while balance(high) > 0.0:
        if high >= FLOOR_LIMIT:
            return FLOOR_LIMIT, "capped_at_limit"

        low, high = high, min(2.0 * high, FLOOR_LIMIT)

    return float(brentq(balance, low, high, xtol=1.0e-12)), "root"


def _solve_floor(
    values: FloatArray,
    sky: FloatArray,
    poisson: FloatArray,
    design: FloatArray,
    clip: NDArray[np.bool_],
    core: NDArray[np.bool_],
    *,
    floor: float,
    kernel: FloatArray,
    clip_sigma: float,
) -> _Step:
    """Solve the fixed point of the floor and the weights, the clip held."""
    history: list[float] = []
    converged = False
    bound = "root"
    iterations = 0

    for iterations in range(1, FLOOR_ITERATIONS + 1):
        variances = _variances(kernel, sky, poisson, floor)
        weights = 1.0 / variances[:, core].sum(axis=1)
        regression = _Regression(design, weights, clip)
        fitted = regression.fitted(values)
        residuals = values - fitted
        new, bound = _floor_root(
            residuals, regression, kernel, sky, poisson, ~clip, core, clip_sigma
        )
        history.append(new)
        kernel = fitted
        moved = abs(new - floor)
        floor = new

        if moved < FLOOR_TOLERANCE:
            converged = True
            break

    variances = _variances(kernel, sky, poisson, floor)
    weights = 1.0 / variances[:, core].sum(axis=1)
    regression = _Regression(design, weights, clip)
    fitted = regression.fitted(values)
    spread = regression.residual_variance(variances, core)
    z = np.where(core[None, :], (values - fitted) / np.sqrt(spread), np.nan)

    return _Step(
        floor=floor,
        bound=bound,
        iterations=iterations,
        converged=converged,
        history=history,
        weights=weights,
        regression=regression,
        kernel=kernel,
        fitted=fitted,
        variances=variances,
        residual_variance=spread,
        z=z,
    )


@dataclass
class _Light:
    """The windows of the stars in the units of the image, for their fluxes."""

    values: FloatArray
    fluxes: FloatArray
    noises: FloatArray
    gain: float | None


@dataclass
class _Clipped:
    """The state of the regression after the clipping.

    ``undefined`` marks the standardised residuals of the stars that were not
    defined when their pixel was tested, ``(N, P)``.
    """

    step: _Step
    clip: NDArray[np.bool_]
    converged: bool
    values: FloatArray
    sky: FloatArray
    poisson: FloatArray
    fluxes: FloatArray | None
    undefined: NDArray[np.bool_]


def _clip_passes(
    step: _Step,
    values: FloatArray,
    sky: FloatArray,
    poisson: FloatArray,
    design: FloatArray,
    core: NDArray[np.bool_],
    settings: StarsBuildSettings,
    passes: list[dict[str, Any]] | None,
    light: _Light | None = None,
) -> _Clipped:
    """Clip the outlying pixels, solving the floor again after each pass.

    In each pass, at each pixel of the core where at least
    :data:`TESTABLE_STARS` stars are left, only the star not yet clipped
    whose standardised residual lies farthest beyond ``clip_sigma`` leaves
    the fit there; a residual that is not defined is not tested, and is
    marked. With the windows in the units of the image, ``light``, the
    pixels of the windows beyond the core whose standardised residual lies
    beyond ``clip_sigma`` are flagged in the same way
    (:func:`_window_outliers`), and the flux of every star with clipped or
    flagged pixels is restored before the floor is solved again
    (:func:`_restored_fluxes`); without them, as in the bootstrap, the
    fluxes are held. Each pass is appended to ``passes``, the windows being
    footprints flattened row by row, before the floor is solved again, so
    that a stop carries the passes that led to it; ``passes`` is None in the
    bootstrap, whose windows hold the core alone and whose passes are not
    kept.
    """
    clip = np.zeros(values.shape, dtype=bool)
    undefined = np.zeros(values.shape, dtype=bool)
    fluxes = None if light is None else light.fluxes.copy()

    for number in range(1, CLIP_PASSES + 1):
        new, unset = _outliers(step, clip, core, settings)
        flagged, deviation, unflagged = _window_outliers(
            step, values, light, clip, core, settings
        )
        undefined |= unset | unflagged

        if not (new.any() or flagged.any()):
            return _Clipped(step, clip, True, values, sky, poisson, fluxes, undefined)

        clip |= new | flagged
        current: dict[str, Any] = {"pass": number}

        if passes is not None:
            current.update(
                clipped=_listed_pixels(new, step.z),
                flagged=_listed_pixels(flagged, deviation),
            )
            passes.append(current)

        if light is not None and fluxes is not None:
            regression = _Regression(design, step.weights, clip)
            before = fluxes
            fluxes = _restored_fluxes(light, regression.fitted(values), clip)
            values = light.values / fluxes[:, None]
            sky = (light.noises / fluxes) ** 2
            poisson = (
                np.zeros(fluxes.size)
                if light.gain is None
                else 1.0 / (light.gain * fluxes)
            )
            current["fluxes"] = [
                [int(star), float(before[star]), float(fluxes[star])]
                for star in np.flatnonzero(fluxes != before)
            ]

        step = _solve_floor(
            values,
            sky,
            poisson,
            design,
            clip,
            core,
            floor=step.floor,
            kernel=step.kernel,
            clip_sigma=settings.clip_sigma,
        )
        current["floor"] = step.floor

    new, unset = _outliers(step, clip, core, settings)
    flagged, _, unflagged = _window_outliers(step, values, light, clip, core, settings)
    undefined |= unset | unflagged
    left = bool(new.any() or flagged.any())

    return _Clipped(step, clip, not left, values, sky, poisson, fluxes, undefined)


def _testable(clip: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return the pixels where at least :data:`TESTABLE_STARS` stars are left.

    ``clip`` marks the pixels that left the fit of each star, ``(N, P)``; the
    result is ``(P,)``.
    """
    return np.count_nonzero(~clip, axis=0) >= TESTABLE_STARS


def _outliers(
    step: _Step,
    clip: NDArray[np.bool_],
    core: NDArray[np.bool_],
    settings: StarsBuildSettings,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return, at each pixel of the core, the star to clip in this pass.

    At each pixel of the core where at least :data:`TESTABLE_STARS` stars are
    left, the star not yet clipped there whose standardised residual has the
    largest size, when it exceeds ``clip_sigma``; no star elsewhere. A
    residual whose standardised value is not defined is not tested, never
    read as a residual of zero: the second array marks it.
    """
    tested = core[None, :] & _testable(clip)[None, :] & ~clip
    defined = np.isfinite(step.z)
    size = np.where(tested & defined, np.abs(np.where(defined, step.z, 0.0)), 0.0)
    worst = np.argmax(size, axis=0)
    pixels = np.flatnonzero(size[worst, np.arange(size.shape[1])] > settings.clip_sigma)
    new = np.zeros(size.shape, dtype=bool)
    new[worst[pixels], pixels] = True

    return new, tested & ~defined


def _window_outliers(
    step: _Step,
    values: FloatArray,
    light: _Light | None,
    clip: NDArray[np.bool_],
    core: NDArray[np.bool_],
    settings: StarsBuildSettings,
) -> tuple[NDArray[np.bool_], FloatArray, NDArray[np.bool_]]:
    """Return the pixels of the windows beyond the core to flag, and their z.

    A pixel ``k`` of star ``i`` beyond the core, not yet out, where at least
    :data:`TESTABLE_STARS` stars are left, is tested by the standardised
    residual of the core, ``z_ik = r_ik / sqrt(Var(r_ik))``: ``r = p - H p``
    the residual of the normalised window ``values`` from the fitted kernel,
    ``step.fitted``, and ``Var(r_ik) = sum_j ((I - H)_ij)**2 V_jk`` its exact
    variance, with the hat matrix of the pixel. The weights and the floor
    are measured on the core, but these pixels enter the flux of the star. An
    outlier of one star enters the fitted kernel of every other star at its
    pixel through the regression; the exact variance, ``(1 - h_i)**2 V_ik +
    sum_(j != i) H_ij**2 V_jk``, holds that noise of the kernel and the share
    of the star's own variance that its residual keeps, so that the outlier
    stands out on its own star. As in the core, only the star of the largest
    ``|z|`` beyond ``clip_sigma`` is flagged at each pixel in a pass. ``z``
    is zero where nothing is tested; a ``z`` that is not defined is not
    tested, and the third array marks it. Without the windows in the units
    of the image, as in the bootstrap, nothing is flagged.
    """
    if light is None:
        nothing = np.zeros(clip.shape, dtype=bool)

        return nothing, np.zeros(clip.shape), nothing

    beyond = ~core
    tested = beyond[None, :] & _testable(clip)[None, :] & ~clip
    spread = step.regression.residual_variance(step.variances, beyond)

    with np.errstate(divide="ignore", invalid="ignore"):
        deviation = np.where(
            tested,
            (values - step.fitted) / np.sqrt(np.where(tested, spread, 1.0)),
            0.0,
        )

    undefined = tested & ~np.isfinite(deviation)
    deviation = np.where(undefined, 0.0, deviation)
    size = np.abs(deviation)
    worst = np.argmax(size, axis=0)
    pixels = np.flatnonzero(size[worst, np.arange(size.shape[1])] > settings.clip_sigma)
    flagged = np.zeros(clip.shape, dtype=bool)
    flagged[worst[pixels], pixels] = True

    return flagged, deviation, undefined


def _restored_fluxes(
    light: _Light, fitted: FloatArray, clip: NDArray[np.bool_]
) -> FloatArray:
    """Return the fluxes of the stars with their clipped pixels restored.

    For a star with pixels out, ``F_i = sum_(k kept) y_ik / (1 - sum_(k out)
    K_ik)``, ``K_i`` the fitted kernel at the star of unit sum on the window,
    fitted without the pixels out, so taken there from the other stars; the
    other stars keep the sum of their windows. Each call starts from the
    windows in the units of the image, so the fluxes of one run never drift.
    """
    fluxes = light.fluxes.copy()

    for star in np.flatnonzero(clip.any(axis=1)):
        total = float(fitted[star].sum())
        kept = 1.0 - float(fitted[star, clip[star]].sum()) / total if total else 0.0

        if not total > 0.0 or not kept > 0.0:
            raise _NumericalStop(
                "The clipped and flagged pixels of a star hold all of the fitted "
                "kernel at its phase, so its flux cannot be restored. Check the "
                "selection; the record holds the passes of the clipping.",
                {"star": int(star), "kept_kernel_share": kept},
            )

        fluxes[star] = float(light.values[star, ~clip[star]].sum()) / kept

    return fluxes


_PIXEL_WORDS = (
    "a pixel of the footprint is (dx, dy), its offset in pixels from the central "
    "pixel of the footprint, dx along the columns: [dx, dy, z] in the clipped "
    "pixels of a star, [star, dx, dy, z] in the passes of the clipping, star the "
    "position of the star among the stars of its run, z its standardised "
    "residual; [dx, dy, stars left] and [star, dx, dy] in the pixels and the "
    "residuals that the clipping did not test"
)
"""How the record of the way from the stars lists a pixel, in words."""


def _untested(clip: NDArray[np.bool_], undefined: NDArray[np.bool_]) -> dict[str, Any]:
    """Return the record of the pixels and the residuals not tested.

    ``clip`` marks the pixels out of the fit of each star at the end of the
    clipping and ``undefined`` the standardised residuals that were not
    defined when tested, both ``(N, P)``, the windows being footprints
    flattened row by row. Since a pixel only loses stars, one with fewer than
    :data:`TESTABLE_STARS` stars left at the end was not tested since it
    fell below them.
    """
    side = math.isqrt(clip.shape[1])
    half = side // 2
    left = np.count_nonzero(~clip, axis=0)
    stars, pixels = np.nonzero(undefined)

    return {
        "pixels": [
            [int(pixel % side - half), int(pixel // side - half), int(left[pixel])]
            for pixel in np.flatnonzero(left < TESTABLE_STARS)
        ],
        "residuals": [
            [int(star), int(pixel % side - half), int(pixel // side - half)]
            for star, pixel in zip(stars, pixels, strict=True)
        ],
        "testable_stars": TESTABLE_STARS,
        "rule": (
            "pixels: the pixels of the footprint where fewer than testable_stars "
            "stars are left after the clipping, at which no outlier is tested any "
            "more, with the stars left; residuals: the standardised residuals of "
            "a star at a tested pixel that were not defined, never read as zero"
        ),
    }


def _untested_core(clip: NDArray[np.bool_], core: NDArray[np.bool_]) -> int:
    """Return the number of pixels of the core where fewer than
    :data:`TESTABLE_STARS` stars are left at the end of the clipping.

    ``clip`` marks the pixels out of the fit of each star, ``(N, P)``, and
    ``core`` the pixels of the core, ``(P,)``. No outlier is tested at such a
    pixel any more; with fewer than :data:`TESTABLE_STARS` stars kept, at
    none of the core.
    """
    left = np.count_nonzero(~clip, axis=0)

    return int(np.count_nonzero(core & (left < TESTABLE_STARS)))


def _listed_pixels(
    chosen: NDArray[np.bool_], sizes: FloatArray
) -> list[list[float | int]]:
    """Return the chosen pixels as ``[star, dx, dy, size]``.

    The windows are footprints of side ``S`` flattened row by row, and
    ``(dx, dy)`` is the offset of a pixel from the central pixel, ``dx``
    along the columns, as ``_PIXEL_WORDS`` says.
    """
    side = math.isqrt(chosen.shape[1])

    if side * side != chosen.shape[1] or side % 2 != 1:
        raise ValueError(
            f"The {chosen.shape[1]} pixels of a window are not a footprint of odd "
            "side flattened row by row."
        )

    half = side // 2
    stars, pixels = np.nonzero(chosen)

    return [
        [
            int(star),
            int(pixel % side - half),
            int(pixel // side - half),
            float(sizes[star, pixel]),
        ]
        for star, pixel in zip(stars, pixels, strict=True)
    ]


def _phase_coverage(
    design: FloatArray, phases: FloatArray, weights: FloatArray
) -> dict[str, Any]:
    """Return the spread, the inflation of the variance and ``N_eff``."""
    shares = weights / weights.sum()
    mean = shares @ phases
    spread = np.sqrt(shares @ (phases - mean) ** 2)
    normal = design.T @ (weights[:, None] * design)

    try:
        inverse = np.linalg.solve(normal, np.eye(REGRESSION_TERMS))
    except np.linalg.LinAlgError:
        inverse = None

    if inverse is None:
        quadratic = np.full(len(_GRID), np.inf)
    else:
        quadratic = np.einsum("pi,ij,pj->p", _GRID_DESIGN, inverse, _GRID_DESIGN)

    finite = np.all(np.isfinite(quadratic)) and np.all(quadratic > 0.0)
    vif = weights.sum() * quadratic

    return {
        "spread": [float(value) for value in spread],
        "vif": [float(value) for value in vif] if finite else None,
        "vif_max": float(vif.max()) if finite else None,
        "sigma_k": [float(value) for value in np.sqrt(quadratic)] if finite else None,
        "n_effective": float(1.0 / np.sum(shares**2)),
        "phases": "the 121 phases of the cube, row by row: p_y outer, p_x inner",
    }


def _check_leverage(
    leverages: FloatArray,
    labels: Sequence[int],
    settings: StarsBuildSettings,
    record: Mapping[str, Any],
    when: str,
) -> None:
    """Stop when the largest leverage exceeds its bound."""
    worst = int(np.argmax(leverages))

    if leverages[worst] > settings.max_leverage:
        raise PSFStageError(
            f"The star of label {labels[worst]} has a leverage of "
            f"{leverages[worst]:.4f} in the phase regression {when}, above "
            f"max_leverage = {settings.max_leverage:g}: {LEVERAGE_WORDS}. Use more "
            f"stars ({PRACTICAL_MINIMUM}), or the PSF from a file.",
            record=record,
        )


def _check_coverage(
    coverage: Mapping[str, Any],
    settings: StarsBuildSettings,
    record: Mapping[str, Any],
) -> None:
    """Stop when the phases do not cover the cube, or too few stars count."""
    spread = coverage["spread"]

    if min(spread) < settings.min_phase_spread:
        raise PSFStageError(
            f"The weighted spread of the phases of the stars is ({spread[0]:.3f}, "
            f"{spread[1]:.3f}) px, below min_phase_spread = "
            f"{settings.min_phase_spread:g} px along an axis: the stars do not "
            "sample the sub-pixel phases. Use more stars "
            f"({PRACTICAL_MINIMUM}), or the PSF from a file.",
            record=record,
        )

    vif = coverage["vif_max"]

    if vif is None or vif > settings.max_vif:
        shown = "not finite" if vif is None else f"{vif:.3g}"
        raise PSFStageError(
            f"The variance of the kernel at a phase is {shown} times that of a "
            f"weighted stack of the same stars, above max_vif = "
            f"{settings.max_vif:g}: the phases of the stars do not determine the "
            "phase quadratic there. Use more stars "
            f"({PRACTICAL_MINIMUM}), or the PSF from a file.",
            record=record,
        )

    if coverage["n_effective"] < settings.min_effective_stars:
        raise PSFStageError(
            f"The effective number of stars is {coverage['n_effective']:.2f}, below "
            f"min_effective_stars = {settings.min_effective_stars:g}: a few stars "
            "carry most of the weight. Select a larger region with more stars, or "
            "use the PSF from a file.",
            record=record,
        )


@dataclass
class _CoreFit:
    """The result of the robust regression of the core.

    ``values``, ``fluxes``, ``sky`` and ``poisson`` are those of the stars
    kept, ``active``, after the clipping: the normalised windows and the
    fluxes with the clipped and flagged pixels restored.
    """

    active: NDArray[np.intp]
    step: _Step
    clip: NDArray[np.bool_]
    floor_before_clip: float
    passes: list[dict[str, Any]]
    clip_converged: bool
    coverage: dict[str, Any]
    runs: list[dict[str, Any]]
    values: FloatArray
    fluxes: FloatArray
    sky: FloatArray
    poisson: FloatArray


def _fit_core(
    windows: FloatArray,
    fluxes: FloatArray,
    noises: FloatArray,
    phases: FloatArray,
    labels: Sequence[int],
    core: NDArray[np.bool_],
    gain: float | None,
    settings: StarsBuildSettings,
    record: dict[str, Any],
) -> _CoreFit:
    """Run steps 2 to 5 on the normalised windows of the stars.

    ``windows`` is ``(N, P)``, the normalised windows flattened, and ``core``
    ``(P,)``. The runs of the regression, one per set of stars, are appended
    to ``record["runs"]`` as they go, so that every stop carries them.
    """
    try:
        return _runs(
            windows, fluxes, noises, phases, labels, core, gain, settings, record
        )
    except _NumericalStop as error:
        raise PSFStageError(
            str(error), record={**record, "stop": error.numbers}
        ) from error


def _runs(
    windows: FloatArray,
    fluxes: FloatArray,
    noises: FloatArray,
    phases: FloatArray,
    labels: Sequence[int],
    core: NDArray[np.bool_],
    gain: float | None,
    settings: StarsBuildSettings,
    record: dict[str, Any],
) -> _CoreFit:
    """Run the regression again on the stars left until no star is dropped."""
    runs: list[dict[str, Any]] = record.setdefault("runs", [])
    active = np.arange(len(windows))
    labels = [int(label) for label in labels]

    while True:
        names = [labels[index] for index in active]

        if active.size < REGRESSION_TERMS:
            raise PSFStageError(
                f"Only {active.size} stars are left, fewer than the "
                f"{REGRESSION_TERMS} coefficients of the phase quadratic. Use more "
                f"stars ({PRACTICAL_MINIMUM}), or the PSF from a file.",
                record=record,
            )

        # Each run starts from the original fluxes, the sums of the windows.
        values = windows[active]
        original = fluxes[active]
        sky = (noises[active] / original) ** 2
        poisson = np.zeros(active.size) if gain is None else 1.0 / (gain * original)
        light = _Light(
            values=values * original[:, None],
            fluxes=original,
            noises=noises[active],
            gain=gain,
        )
        design = _design(phases[active])
        start, start_weights = _start_kernel(values, sky, poisson, core)
        empty = np.zeros(values.shape, dtype=bool)
        current: dict[str, Any] = {
            "stars": names,
            "coverage_start": _phase_coverage(design, phases[active], start_weights),
            "score_offset": _score_offset(settings.clip_sigma),
        }
        runs.append(current)
        step = _solve_floor(
            values,
            sky,
            poisson,
            design,
            empty,
            core,
            floor=0.0,
            kernel=start,
            clip_sigma=settings.clip_sigma,
        )
        current["floor"] = _floor_record(step)
        leverages = np.diag(step.regression.hat)
        current["leverages"] = [float(value) for value in leverages]
        current["coverage_before_clip"] = _phase_coverage(
            design, phases[active], step.weights
        )
        _check_leverage(leverages, names, settings, record, "before the clipping")
        floor_before = step.floor
        passes: list[dict[str, Any]] = []
        current["clip"] = {"passes": passes, "floor_before": floor_before}
        clipped = _clip_passes(
            step, values, sky, poisson, design, core, settings, passes, light
        )
        step, clip, converged = clipped.step, clipped.clip, clipped.converged
        restored = original if clipped.fluxes is None else clipped.fluxes
        current["clip"].update(
            converged=converged,
            floor_after=step.floor,
            floor_after_record=_floor_record(step),
            fluxes_before=[float(value) for value in original],
            fluxes_after=[float(value) for value in restored],
            flagged=[int(value) for value in (clip & ~core[None, :]).sum(axis=1)],
            untested=_untested(clip, clipped.undefined),
        )
        shares = clip[:, core].sum(axis=1) / core.sum()
        dropped = np.flatnonzero(shares > settings.max_clipped_share)
        current["clipped_shares"] = [float(value) for value in shares]

        if dropped.size:
            current["dropped"] = [names[index] for index in dropped]
            active = np.delete(active, dropped)
            continue

        if step.bound == "capped_at_limit":
            raise PSFStageError(
                "The scatter of the stars about the phase model needs a floor of at "
                f"least {FLOOR_LIMIT:g} of the kernel even after the clipping: the "
                "stars do not share one PSF, or a source among them is not a star. "
                "Check the selection; the record holds the residuals of each star.",
                record=record,
            )

        coverage = _phase_coverage(design, phases[active], step.weights)
        current["coverage"] = coverage
        leverages = np.diag(step.regression.hat)
        current["leverages_final"] = [float(value) for value in leverages]
        _check_leverage(leverages, names, settings, record, "after the clipping")
        _check_coverage(coverage, settings, record)

        return _CoreFit(
            active=active,
            step=step,
            clip=clip,
            floor_before_clip=floor_before,
            passes=passes,
            clip_converged=converged,
            coverage=coverage,
            runs=runs,
            values=clipped.values,
            fluxes=np.array(restored, dtype=np.float64),
            sky=clipped.sky,
            poisson=clipped.poisson,
        )


def _floor_record(step: _Step) -> dict[str, Any]:
    """Return the record of one solution of the floor."""
    return {
        "value": step.floor,
        "truncated_at_zero": step.bound == "truncated_at_zero",
        "capped_at_limit": step.bound == "capped_at_limit",
        "iterations": step.iterations,
        "converged": step.converged,
        "history": list(step.history),
    }


def _noise_filter(
    correlation: FloatArray, side: int
) -> tuple[FloatArray, dict[str, Any]]:
    """Return the transfer function that gives white noise a correlation.

    On a periodic grid of ``M >= side + L`` pixels, ``L`` the half-side of the
    kernel of the correlation ``rho``, the filter ``g`` has the transfer
    function ``g_hat = sqrt(max(rho_hat, 0))``, the square root of the
    spectrum of ``rho``, so that ``g`` correlated with itself is ``rho``:
    white noise of unit variance convolved by ``g`` has the correlation
    ``rho`` between any two pixels of a window of ``side`` pixels, whose lags
    never wrap onto the kernel. A kernel whose spectrum is negative
    somewhere is not the correlation of a stationary noise; its negative part
    is set to zero, and its share recorded.

    Returns
    -------
    filter : ndarray
        ``g_hat`` on the grid, ``(M, M)``.
    record : dict
        ``grid``, the side ``M`` of the grid, and
        ``negative_spectrum_share``, the sum of the negative part of
        ``rho_hat`` over the sum of its absolute values.
    """
    reach = correlation.shape[0] // 2
    size = int(next_fast_len(side + reach))
    grid = np.zeros((size, size))
    lags = np.arange(-reach, reach + 1) % size
    grid[np.ix_(lags, lags)] = correlation
    spectrum = np.real(np.fft.fft2(grid))
    negative = float(np.sum(np.clip(-spectrum, 0.0, None)))

    return np.sqrt(np.clip(spectrum, 0.0, None)), {
        "grid": size,
        "negative_spectrum_share": negative / float(np.sum(np.abs(spectrum))),
    }


def _bootstrap_noise(
    generator: np.random.Generator,
    count: int,
    core: NDArray[np.bool_],
    side: int,
    colour: FloatArray | None,
) -> FloatArray:
    """Return unit-variance noise on the core of ``count`` windows, ``(N, C)``.

    White when ``colour`` is None; otherwise white noise on the periodic grid
    of the filter convolved by it (:func:`_noise_filter`), cut to the window.
    """
    if colour is None:
        return generator.standard_normal((count, int(core.sum())))

    size = colour.shape[0]
    white = generator.standard_normal((count, size, size))
    coloured = np.real(np.fft.ifft2(np.fft.fft2(white) * colour))

    return coloured[:, :side, :side].reshape(count, -1)[:, core]


def _bootstrap(
    fit: _CoreFit,
    phases: FloatArray,
    core: NDArray[np.bool_],
    side: int,
    settings: StarsBuildSettings,
) -> dict[str, Any]:
    """Return the bootstrap interval of the floor.

    Each replicate draws the normalised windows of the kept stars on the core
    as the fitted kernel at their phases plus Gaussian noise ``n_k =
    sqrt(V_k(eps_hat)) (g * xi)_k``, ``xi`` white and ``g`` the filter of the
    declared correlation (:func:`_noise_filter`; none when the noise is
    white), and repeats the floor and the clipping, the fluxes held at their
    values after the clipping. The interval is conditional on the stars: it
    redraws the noise of the pixels about the fitted kernel, not the scatter
    of the stars about the phase model.
    """
    active = fit.active
    design = _design(phases[active])
    model = fit.step.fitted[:, core]
    scale = np.sqrt(fit.step.variances[:, core])
    whole = np.ones(model.shape[1], dtype=bool)
    generator = np.random.default_rng(settings.seed)
    correlation = settings.correlation
    colour, colour_record = (
        (None, None) if correlation is None else _noise_filter(correlation, side)
    )
    replicates: list[float] = []
    failed = 0
    capped = 0

    for _ in range(settings.floor_bootstrap):
        noise = _bootstrap_noise(generator, active.size, core, side, colour)
        values = model + scale * noise
        start, _ = _start_kernel(values, fit.sky, fit.poisson, whole)

        try:
            step = _solve_floor(
                values,
                fit.sky,
                fit.poisson,
                design,
                np.zeros(values.shape, dtype=bool),
                whole,
                floor=0.0,
                kernel=start,
                clip_sigma=settings.clip_sigma,
            )
            step = _clip_passes(
                step, values, fit.sky, fit.poisson, design, whole, settings, None
            ).step
        except _NumericalStop:
            failed += 1
            continue

        capped += int(step.bound == "capped_at_limit")
        replicates.append(step.floor)

    section: dict[str, Any] = {
        "replicates": settings.floor_bootstrap,
        "failed": failed,
        "capped_at_limit": capped,
        "seed": settings.seed,
        "quantiles": list(FLOOR_INTERVAL),
        "noise": (
            "Gaussian noise of variance V(eps_hat) at every pixel of the core, "
            + (
                "independent between the pixels: the noise is declared white"
                if correlation is None
                else "with the declared correlation: sqrt(V) times white noise "
                "convolved by the filter whose spectrum is the square root of the "
                "spectrum of the correlation"
            )
        ),
        "correlation": colour_record,
        "conditional": (
            "conditional on the stars: the replicates redraw the noise of the "
            "pixels about the fitted kernel, with the fluxes held; they do not "
            "resample the scatter of the stars about the phase model"
        ),
    }

    if replicates:
        values = np.array(replicates)
        section.update(
            interval=[float(value) for value in np.quantile(values, FLOOR_INTERVAL)],
            truncated_at_zero=int(np.count_nonzero(values == 0.0)),
            median=float(np.median(values)),
        )
    else:
        section.update(interval=None, truncated_at_zero=0, median=None)

    return section


# --- The profile and its diagnostics -----------------------------------------------


def _azimuthal_modes(
    data: FloatArray,
    segments: NDArray[np.int64],
    mask: NDArray[np.bool_],
    usable: Sequence[Mapping[str, Any]],
    radii: BuilderSettings,
    profile: StarProfile,
) -> list[dict[str, Any]]:
    """Return the amplitudes of the azimuthal modes of the stack, ring by ring.

    Each pixel of a ring of a star is divided by the azimuthal profile of the
    stars at its own distance from the window centroid of the star,
    interpolated linearly in radius, so that the steep fall of the profile
    across a ring, sampled by pixels at uneven angles, does not leak into the
    modes; ``a_m`` and ``b_m`` are the means of the relative deviation from
    the profile times ``cos(m theta)`` and ``sin(m theta)``, with their
    variances from the noise of the star, for the modes that the free pixels
    of the star in the ring resolve, ``2 m + 1`` pixels or more. The stars are
    combined by their inverse variances; the amplitude of mode ``m`` relative
    to the azimuthal mean is ``2 sqrt(a_m**2 + b_m**2)``, and its error, by
    the linear propagation, holds while the amplitude is well above it, and
    is multiplied by the correlation factor of the profile. A mode that no
    star resolves in a ring is None; pixels where the profile is not positive
    are left out.
    """
    no_data = mask if np.any(mask) else None
    edges = radii.ring_edges
    edges = edges[edges <= MODE_REACH]
    orders = np.array(MODES, dtype=float)
    count = len(edges) - 1
    sums = {name: np.zeros((count, len(MODES))) for name in ("a", "b", "wa", "wb")}
    mean_sum = np.zeros(count)
    mean_weight = np.zeros(count)
    radius_sum = np.zeros(count)
    pixels = np.zeros(count, dtype=int)

    for star in usable:
        x, y = float(star["x"]), float(star["y"])
        rows, columns, masked = other_sources(
            segments, x, y, MODE_REACH, radii.mask_growth_pixels, no_data
        )
        yy, xx = np.mgrid[rows, columns]
        distance = np.hypot(xx - x, yy - y)
        angle = np.arctan2(yy - y, xx - x)
        values = (data[rows, columns] - star["sky"]) / star["flux"]
        expected = np.interp(distance, profile.radius, profile.value)
        noise = star["noise"] / star["flux"]

        for ring in range(count):
            inside = (
                (distance >= edges[ring])
                & (distance < edges[ring + 1])
                & ~masked
                & (expected > 0.0)
            )
            n = int(inside.sum())

            if n == 0:
                continue

            v = values[inside]
            scale = expected[inside]
            deviation = v / scale - 1.0
            weight = n / noise**2
            mean_sum[ring] += v.mean() * weight
            mean_weight[ring] += weight
            radius_sum[ring] += distance[inside].mean() * weight
            pixels[ring] += n
            resolved = 2.0 * orders + 1.0 <= n

            if not resolved.any():
                continue

            phase = orders[resolved, None] * angle[inside][None, :]
            cosine, sine = np.cos(phase), np.sin(phase)
            relative = (noise / scale) ** 2
            var_a = (cosine**2 * relative).sum(axis=1) / n**2
            var_b = (sine**2 * relative).sum(axis=1) / n**2
            sums["a"][ring, resolved] += (cosine * deviation).mean(axis=1) / var_a
            sums["wa"][ring, resolved] += 1.0 / var_a
            sums["b"][ring, resolved] += (sine * deviation).mean(axis=1) / var_b
            sums["wb"][ring, resolved] += 1.0 / var_b

    factor = profile.correlation_factor
    result = []

    for ring in range(count):
        if mean_weight[ring] <= 0.0:
            continue

        modes: list[list[Any]] = []

        for index, order in enumerate(MODES):
            weight_a = sums["wa"][ring, index]
            weight_b = sums["wb"][ring, index]

            if weight_a <= 0.0 or weight_b <= 0.0:
                modes.append([order, None, None])
                continue

            a = sums["a"][ring, index] / weight_a
            b = sums["b"][ring, index] / weight_b
            sigma_a = factor / math.sqrt(weight_a)
            sigma_b = factor / math.sqrt(weight_b)
            power = math.hypot(a, b)
            spread = (
                math.sqrt((a * sigma_a) ** 2 + (b * sigma_b) ** 2) / power
                if power > 0.0
                else max(sigma_a, sigma_b)
            )
            modes.append([order, 2.0 * power, 2.0 * spread])

        result.append(
            {
                "inner": float(edges[ring]),
                "outer": float(edges[ring + 1]),
                "radius": float(radius_sum[ring] / mean_weight[ring]),
                "mean": float(mean_sum[ring] / mean_weight[ring]),
                "pixels": int(pixels[ring]),
                "modes": modes,
            }
        )

    return result


def _profile_diagnostics(
    cube: FloatArray,
    coefficients: FloatArray,
    profile: StarProfile,
    radii: BuilderSettings,
) -> tuple[dict[str, Any], list[str]]:
    """Return the encircled energy with its uncertainty and the negative rings."""
    side = cube.shape[-1]
    half = side // 2
    offsets = np.arange(side, dtype=float) - half
    distance = np.hypot(offsets[None, :], offsets[:, None])
    blend = np.clip((distance - WING_START) / WING_BLEND, 0.0, 1.0)
    end = float(radii.ring_edges[-1])
    inside = distance < end
    negative = _negative_rings(coefficients, profile.radius, profile.value, half, end)

    if negative is None:
        raise ValueError(
            "The zero phase of the kernels has no positive sum, so the flux that "
            "the negative rings of the profile of the stars hold cannot be "
            "measured."
        )

    added, total = negative
    zero = cube[_CENTRE, _CENTRE]
    rings = len(profile.radius)
    weights = np.empty((rings, side, side))

    for ring in range(rings):
        unit = np.zeros(rings)
        unit[ring] = 1.0
        weights[ring] = blend * np.where(
            inside, np.interp(distance, profile.radius, unit), 0.0
        )

    whole = weights.sum(axis=(1, 2))
    energy = {}

    for radius in ENCIRCLED_RADII:
        within = distance <= radius
        value = float(zero[within].sum())
        gradient = (weights[:, within].sum(axis=1) - value * whole) / total
        energy[f"{radius:g}"] = {
            "value": value,
            "error": float(np.sqrt(np.sum((gradient * profile.error) ** 2))),
        }

    warnings = []

    if added > NEGATIVE_RINGS_LIMIT:
        warnings.append(_negative_rings_warning(added))

    return (
        {
            "encircled_energy": energy,
            "negative_rings_flux": added,
            "negative_rings_limit": NEGATIVE_RINGS_LIMIT,
            "rule": (
                "the encircled energy of the zero phase within each radius, with the "
                "error that the errors of the rings give it through the wings, the "
                "normalisation included; the flux that setting the negative rings to "
                "zero adds to the zero phase, as a share of its flux"
            ),
        },
        warnings,
    )


def _unclipped_kernels(
    images: FloatArray, wings: Mapping[str, Any], radii: BuilderSettings
) -> FloatArray:
    """Return the kernels of the 121 phases before their negative values are zeroed.

    The one blend of the way from the stars, from which the cube of a build
    and of each of its variants is made (:func:`_clipped_cube`) and their
    clip recorded (:func:`_clip_record`): from the coefficient images ``(6,
    S, S)``, at each phase the phase quadratic of the core, normalised on the
    footprint, blended into the profile of the stars, zero where negative and
    beyond the last ring edge, with the weight ``clip((d - WING_START) /
    WING_BLEND, 0, 1)`` at the distance ``d`` from the displaced centre. The
    blend of ``subpixel_kernels`` of the empirical PSF builder, which the
    earlier pipeline keeps: the same inputs, constants and order of the
    operations, so that the cube is the same to the last bit.

    Raises
    ------
    ValueError
        If the footprint is larger than the support, or the quadratic of a
        phase has no positive finite sum, as ``subpixel_kernels`` refuses
        them.
    """
    core_side = images.shape[-1]
    core_half = core_side // 2
    half = int(radii.support_half_size)

    if core_half > half:
        raise ValueError(
            "The common footprint of the stars exceeds the kernel support."
        )

    side = 2 * half + 1
    start = half - core_half
    yy, xx = np.indices((side, side), dtype=float)
    ring_radius = wings["radius"]
    ring_value = np.clip(wings["value"], 0.0, None)
    end = radii.ring_edges[-1]
    kernels = np.empty((_FACTOR, _FACTOR, side, side))

    for j in range(_FACTOR):
        dy = (j - _CENTRE) / _FACTOR

        for i in range(_FACTOR):
            dx = (i - _CENTRE) / _FACTOR
            quadratic = (
                images[0]
                + dx * images[1]
                + dy * images[2]
                + dx**2 * images[3]
                + dx * dy * images[4]
                + dy**2 * images[5]
            )
            total = quadratic.sum()

            if not np.isfinite(total) or total <= 0.0:
                raise ValueError(
                    "The phase regression has no positive flux at phase "
                    f"({dx:+.3f}, {dy:+.3f})."
                )

            core = np.zeros((side, side))
            core[start : start + core_side, start : start + core_side] = (
                quadratic / total
            )
            distance = np.hypot(xx - half + dx, yy - half + dy)
            profile = np.where(
                distance < end, np.interp(distance, ring_radius, ring_value), 0.0
            )
            blend = np.clip((distance - WING_START) / WING_BLEND, 0.0, 1.0)
            kernels[j, i] = (1.0 - blend) * core + blend * profile

    return kernels


def _clipped_cube(kernels: FloatArray) -> FloatArray:
    """Return the cube: each phase with its negative values set to zero, of unit sum.

    Phase by phase, as ``subpixel_kernels`` of the empirical PSF builder does,
    so that the cube made from :func:`_unclipped_kernels` is that of
    ``subpixel_kernels`` to the last bit. ``kernels`` are the phases before
    the clip, which :func:`_clip_record` has checked: every phase finite, with
    a positive peak and sum.
    """
    cube = np.empty(kernels.shape)

    for j in range(kernels.shape[0]):
        for i in range(kernels.shape[1]):
            kept = np.clip(kernels[j, i], 0.0, None)
            cube[j, i] = kept / kept.sum()

    return cube


def _negative_rings(
    images: FloatArray, radius: ArrayLike, value: ArrayLike, half: int, end: float
) -> tuple[float, float] | None:
    """Return the flux that setting the negative rings of a profile to zero adds.

    At the zero phase of the blend of :func:`_unclipped_kernels`, on the
    support of half-side ``half``: the core ``images[0]`` normalised on the
    footprint, blended into the profile ``W`` interpolated linearly at the
    distance ``d`` from the centre, with the weight ``b = clip((d -
    WING_START) / WING_BLEND, 0, 1)``, zero beyond the last ring edge
    ``end``. The flux that setting the negative rings of ``W`` to zero adds
    is ``sum b (W_+ - W)``, ``W_+`` the profile set to zero where negative,
    and its share the flux over the sum of the zero phase made with ``W_+``,
    its negative values set to zero, before the normalisation. This is the
    ``negative_rings_flux`` of a build, of its variants and of the kernels
    without each star of the comparison with the stars, one definition.

    Returns
    -------
    tuple of float or None
        The share and that sum; None when the core or the zero phase has no
        positive finite sum.
    """
    side = 2 * half + 1
    offsets = np.arange(side, dtype=float) - half
    distance = np.hypot(offsets[None, :], offsets[:, None])
    blend = np.clip((distance - WING_START) / WING_BLEND, 0.0, 1.0)
    inside = distance < end
    radius = np.asarray(radius, dtype=np.float64)
    value = np.asarray(value, dtype=np.float64)
    raw = np.where(inside, np.interp(distance, radius, value), 0.0)
    clipped = np.where(
        inside, np.interp(distance, radius, np.clip(value, 0.0, None)), 0.0
    )
    quadratic = images[0]
    norm = float(quadratic.sum())

    if not (math.isfinite(norm) and norm > 0.0):
        return None

    core_side = images.shape[-1]
    start = half - core_side // 2
    core = np.zeros((side, side))
    core[start : start + core_side, start : start + core_side] = (
        quadratic / quadratic.sum()
    )
    kernel = np.clip((1.0 - blend) * core + blend * clipped, 0.0, None)
    total = float(kernel.sum())

    if not (math.isfinite(total) and total > 0.0):
        return None

    return float((blend * (clipped - raw)).sum()) / total, total


def _clip_record(kernels: FloatArray, what: str) -> tuple[dict[str, Any], list[str]]:
    """Return the record of setting the negative values of the kernels to zero.

    ``kernels`` are the 121 phases before the clip, ``(11, 11, S, S)``. Per
    phase ``[j][i]``: ``clipped_share``, the share of its sum that setting its
    negative values to zero removes, and ``lowest``, its lowest value over its
    peak, as the way from a file records its own clip; their extremes,
    ``largest_clipped_share`` and ``most_negative``; and a warning when the
    largest share exceeds :data:`CLIPPED_WARNING`. ``what`` names the kernels
    in the messages.

    Raises
    ------
    ValueError
        If a phase holds a value that is not finite, or has no positive peak
        or sum: it is not a kernel.
    """
    finite = np.isfinite(kernels).all(axis=(-2, -1))

    if not finite.all():
        j, i = (int(index) for index in np.argwhere(~finite)[0])
        raise ValueError(
            f"A phase of {what} holds values that are not finite before its "
            f"negative values are set to zero: {int(np.count_nonzero(~finite))} "
            f"of the {finite.size} phases, the first at the phase "
            f"({(i - _CENTRE) / _FACTOR:+.3f}, {(j - _CENTRE) / _FACTOR:+.3f})."
        )

    peaks = kernels.max(axis=(-2, -1))
    sums = kernels.sum(axis=(-2, -1))

    if not (np.all(peaks > 0.0) and np.all(sums > 0.0)):
        raise ValueError(
            f"A phase of {what} has no positive peak or sum before its negative "
            "values are set to zero."
        )

    share = np.where(kernels < 0.0, -kernels, 0.0).sum(axis=(-2, -1)) / sums
    depth = kernels.min(axis=(-2, -1)) / peaks
    largest = float(share.max())
    warnings = []

    if largest > CLIPPED_WARNING:
        warnings.append(
            f"Setting the negative values of {what} to zero removes up to "
            f"{largest:.2e} of the sum of a phase, more than {CLIPPED_WARNING:g}; "
            "the record holds the share and the lowest value of every phase."
        )

    return (
        {
            "lowest": depth.tolist(),
            "clipped_share": share.tolist(),
            "most_negative": float(depth.min()),
            "largest_clipped_share": largest,
            "warning_limit": CLIPPED_WARNING,
            "unit": (
                "lowest value over the peak of its phase; clipped share of the sum "
                "of the phase before the clipping; per phase [j][i]"
            ),
        },
        warnings,
    )


# --- The route ------------------------------------------------------------------


def build_psf_from_stars(
    image: ArrayLike,
    selection: StarSelection,
    *,
    labels: ArrayLike,
    excluded: ArrayLike,
    settings: StarsBuildSettings,
) -> StarsBuild:
    """Make the PSF of an image from its stars.

    The steps, in this order, are those of the module docstring. The record
    holds the selection, every star with its position, phase, flux before and
    after the clipping, sky, noise, weight, share of the weight, leverage,
    clipped pixels, number of flagged pixels beyond the core, the standard
    deviation and the largest value of its standardised residuals over the
    core, and its fate; every run of the regression with the floor before
    and after the clipping, the passes of the clipping with the fluxes they
    restored, the pixels and the residuals that the clipping did not test,
    and the stars dropped; every star left out on the footprint, by its sky
    ring, its centroid or its window, with its cut and the reason, which a
    warning names too; the floor with its bootstrap interval; the effective
    number of stars, the spread of the phases, the inflation of the variance
    and the standard deviation of the kernel at the 121 phases; the
    footprint; the share of the sum of every phase that setting its negative
    values to zero removed, with its lowest value over its peak
    (``negatives``); the profile of the stars with its azimuthal modes and the
    uncertainty of its encircled energy; the gain and its source, or the
    declaration; the noise correlation by its sum and digest; and the flux
    convention, ``flux_convention``, which declares no reference aperture
    (:data:`~baymorph.preparation.psf.product.FLUX_WITHIN_SUPPORT`): the
    flux of a fit is the flux within the support.

    Parameters
    ----------
    image : array-like
        The image of the working region, sky included; finite outside the
        excluded pixels.
    selection : StarSelection
        The stars selected on the same image.
    labels : array-like of int
        The segmentation of the detection, the shape of ``image``.
    excluded : array-like of bool
        The excluded pixels, ``True`` = excluded, the shape of ``image``.
    settings : StarsBuildSettings
        The settings.

    Returns
    -------
    StarsBuild
        The product, of the route ``"stars"``, and the state of the fit.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If an array has the wrong shape or holds values that are not finite
        outside the excluded pixels.
    PSFStageError
        If a rule of the stage stops the build: a footprint smaller than the
        blend radius or larger than the support, a cutout with excluded
        pixels, fewer than six usable stars, a floor that cannot be bracketed,
        a leverage, a spread of the phases, an inflation of the variance or an
        effective number of stars beyond its bound, or a check common to both
        ways; its record holds the record built so far.
    """
    if not isinstance(selection, StarSelection):
        raise TypeError(
            "build_psf_from_stars takes a StarSelection, not "
            f"{type(selection).__name__}."
        )

    if not isinstance(settings, StarsBuildSettings):
        raise TypeError(
            "build_psf_from_stars takes StarsBuildSettings, not "
            f"{type(settings).__name__}."
        )

    data, segments, mask = _arrays(image, labels, excluded)
    stars = _stars(selection.stars)
    radii = settings.builder_settings()
    factor = settings.correlation_factor
    warnings: list[str] = list(selection.warnings)
    limitations: list[dict[str, Any]] = []
    record: dict[str, Any] = {
        "stage": PSF_STAGE,
        "version": PSF_VERSION,
        "selection": {**dict(selection.record), "digest": selection.digest()},
        "limitations": limitations,
        "noise": {
            "gain": settings.gain,
            "gain_source": settings.gain_source,
            "source_variance_absent": settings.source_variance_absent,
            "correlation": settings.as_record()["noise_correlation"],
            "white_noise_declared": settings.noise_correlation is None,
            "correlation_factor": factor,
        },
    }

    if settings.source_variance_absent:
        limitations.append(
            {
                "declaration": "source_variance_absent",
                "reason": (
                    "no variance of the light of the sources: the weights and the "
                    "floor hold the sky and the floor only"
                ),
            }
        )
        warnings.append(
            "The variance of the light of the sources is declared absent: the "
            "weights of the stars hold the noise of the sky and the floor only."
        )

    if not stars:
        raise PSFStageError(
            "The selection holds no star. Select the stars first.", record=record
        )

    # 1. The stars on the common footprint.
    half = min(int(star["half_size"]) for star in stars)
    record["footprint"] = {
        "half_size": half,
        "side": 2 * half + 1,
        "core_radius": CORE_RADIUS,
        "support": settings.support,
        "pixels": _PIXEL_WORDS,
    }

    if half < CORE_RADIUS:
        raise PSFStageError(
            f"The common footprint of the stars has a half-size of {half} px, "
            f"smaller than the blend radius of {CORE_RADIUS:g} px: the core would be "
            "lost between the footprint and the blend radius. Select the stars with "
            f"min_half_size of at least {int(CORE_RADIUS)} px.",
            record=record,
        )

    if half > settings.support // 2:
        raise PSFStageError(
            f"The common footprint of the stars has a half-size of {half} px, larger "
            f"than the half-side of the support, {settings.support // 2} px. Use a "
            "larger support, or select the stars with a smaller max_half_size.",
            record=record,
        )

    try:
        usable, entries = _extract(data, segments, mask, stars, half, radii)
    except PSFStageError as error:
        raise PSFStageError(
            str(error), record={**record, **dict(error.record)}
        ) from error

    record["stars"] = entries
    left_out = _left_out_words(entries)

    if left_out is not None:
        warnings.append(f"{left_out[0].upper()}{left_out[1:]}.")

    core = _footprint_core(half)
    record["footprint"]["core_pixels"] = int(core.sum())

    if len(usable) < REGRESSION_TERMS:
        raise PSFStageError(
            f"Only {len(usable)} of the {len(stars)} selected stars can be cut on "
            f"the footprint, fewer than the {REGRESSION_TERMS} coefficients of the "
            "phase quadratic; the record holds why each was dropped. Select more "
            "stars, or use the PSF from a file.",
            record=record,
        )

    windows = np.array([star["window"] / star["flux"] for star in usable])
    fluxes = np.array([star["flux"] for star in usable])
    noises = np.array([star["noise"] for star in usable])
    skies = np.array([star["sky"] for star in usable])
    phases = np.array([star["phase"] for star in usable], dtype=float)
    positions = np.array([[star["x"], star["y"]] for star in usable])
    names = [star["entry"]["label"] for star in usable]
    flat = windows.reshape(len(usable), -1)
    flat_core = core.reshape(-1)

    # 2-5. The floor, the leverage, the robust regression and the coverage.
    fit = _fit_core(
        flat, fluxes, noises, phases, names, flat_core, settings.gain, settings, record
    )
    active = fit.active
    step = fit.step
    count = active.size
    side = 2 * half + 1

    kept_set = {int(index) for index in active}

    for index, star in enumerate(usable):
        if index not in kept_set:
            star["entry"].update(
                fate="dropped",
                cut="clipped",
                reason=(
                    "more than max_clipped_share of its core was clipped; the record "
                    "of the runs says in which run"
                ),
            )

    shares = step.weights / step.weights.sum()
    leverages = np.diag(step.regression.hat)
    z = step.z

    for position, index in enumerate(active):
        entry = usable[index]["entry"]
        star_clip = fit.clip[position] & flat_core
        kept = flat_core & ~fit.clip[position]
        entry.update(
            weight=float(step.weights[position]),
            weight_share=float(shares[position]),
            leverage=float(leverages[position]),
            clipped=[
                [
                    int(pixel % side - half),
                    int(pixel // side - half),
                    float(z[position, pixel]),
                ]
                for pixel in np.flatnonzero(star_clip)
            ],
            flagged_pixels=int(np.count_nonzero(fit.clip[position] & ~flat_core)),
            flux_after_clipping=float(fit.fluxes[position]),
            z_rms=float(np.sqrt(np.mean(z[position, kept] ** 2))),
            z_max=float(np.max(np.abs(z[position, kept]))),
        )

    if not step.converged:
        warnings.append(
            f"The floor did not converge in {FLOOR_ITERATIONS} steps of the fixed "
            "point with the weights; the record holds its history."
        )

    if not fit.clip_converged:
        warnings.append(
            f"The clipping had not converged after {CLIP_PASSES} passes: some "
            f"residuals of the core, or pixels of the windows beyond it, still "
            f"exceed {settings.clip_sigma:g} standard deviations."
        )

    # A pixel of the core with fewer than TESTABLE_STARS stars left is not
    # tested for an outlier any more: with fewer stars kept, none of the core
    # is, and an outlier of one star enters the kernel unseen.
    untested = _untested_core(fit.clip, flat_core)
    core_pixels = record["footprint"]["core_pixels"]

    if untested:
        reason = (
            f"only {count} stars are kept, fewer than {TESTABLE_STARS}, so the "
            "clipping tested none of the core"
            if count < TESTABLE_STARS
            else f"the clipping left fewer than {TESTABLE_STARS} stars there, so it "
            "tested them only until then"
        )
        warnings.append(
            f"No outlier is tested any more at {untested} of the {core_pixels} "
            f"pixels of the core: {reason}. A cosmic ray or a companion in one star "
            "would enter the kernel there unseen; the record of the clipping lists "
            f"those pixels. Use more stars ({PRACTICAL_MINIMUM})."
        )

    record["floor"] = {
        **_floor_record(step),
        "before_clip": fit.floor_before_clip,
        "after_clip": step.floor,
        "score_offset": _score_offset(settings.clip_sigma),
        "bootstrap": None,
    }

    if settings.floor_bootstrap > 0:
        bootstrap = _bootstrap(fit, phases, flat_core, side, settings)
        record["floor"]["bootstrap"] = bootstrap
        record["floor"]["interval"] = bootstrap["interval"]

        if bootstrap["failed"]:
            warnings.append(
                f"{bootstrap['failed']} of {bootstrap['replicates']} bootstrap "
                "replicates of the floor stopped; the interval holds the others."
            )
    else:
        record["floor"]["interval"] = None

    record["regression"] = {
        "n_stars": int(count),
        "n_effective": fit.coverage["n_effective"],
        "spread": fit.coverage["spread"],
        "vif": fit.coverage["vif"],
        "vif_max": fit.coverage["vif_max"],
        "sigma_k": fit.coverage["sigma_k"],
        "leverage_max": float(leverages.max()),
        "phases": fit.coverage["phases"],
        "practical_minimum": PRACTICAL_MINIMUM,
        "clip_converged": fit.clip_converged,
        "untested_core_pixels": untested,
    }

    # 7. The profile of the stars, from the stars kept, each over its flux
    # after the clipping.
    kept_stars = [
        {**usable[index], "flux": float(fit.fluxes[position])}
        for position, index in enumerate(active)
    ]
    profiles = _ring_profiles(data, segments, mask, kept_stars, radii)
    profile = _combined_profile(profiles, radii.ring_edges, half, factor)

    # 6. The kernels at the 121 phases, from the windows over their fluxes
    # after the clipping.
    per_pixel = step.regression.per_pixel()
    values = fit.values
    images = np.einsum("mik,ik->mk", per_pixel, values).reshape(
        REGRESSION_TERMS, side, side
    )

    wings = {"radius": profile.radius, "value": profile.value}

    try:
        unclipped = _unclipped_kernels(images, wings, radii)
        negatives, clip_warnings = _clip_record(unclipped, "the kernels")
    except ValueError as error:
        raise PSFStageError(
            f"The kernels of the phases cannot be made: {error} The stars do not "
            "determine the core at that phase; use more stars or the PSF from a "
            "file.",
            record=record,
        ) from error

    cube = _clipped_cube(unclipped)
    record["negatives"] = negatives
    warnings.extend(clip_warnings)
    kernel_variance = _kernel_variance(
        per_pixel, step.variances, images, cube, record
    )
    diagnostics, profile_warnings = _profile_diagnostics(cube, images, profile, radii)
    warnings.extend(profile_warnings)
    record["profile"] = {
        **profile.as_record(),
        **diagnostics,
        "azimuthal_modes": _azimuthal_modes(
            data, segments, mask, kept_stars, radii, profile
        ),
        "modes_rule": (
            f"in each ring out to {MODE_REACH:g} px, the amplitude 2 sqrt(a^2 + "
            "b^2) of cos(m theta) and sin(m theta) in the deviation of each pixel "
            "of each star from the azimuthal profile of the stars at its distance "
            "from the window centroid, relative to that profile, with its error, "
            "the stars combined by their inverse variances; a mode that no star "
            "resolves in a ring, with fewer than 2 m + 1 pixels, is None"
        ),
    }
    # The way from the stars declares no reference aperture of the flux: the
    # flux of a fit with this kernel is the flux within the support.
    record["flux_convention"] = dict(FLUX_WITHIN_SUPPORT)

    # 9. The identity.
    identity_settings = {
        "route": "stars",
        "settings": settings.as_record(),
        "selection": selection.digest(),
        "rule": rule(),
        "checks": checks_rule(),
        "wings": wings_rule(),
        "star_profile": profile_settings(profile),
    }
    inputs = {
        "image": array_sha256(data),
        "labels": array_sha256(segments),
        "excluded": array_sha256(mask),
    }
    identity = stage_identity(
        stage=PSF_STAGE,
        version=PSF_VERSION,
        settings=identity_settings,
        upstream=inputs,
    )
    record["inputs"] = inputs
    record["settings"] = identity_settings
    record["identity"] = identity

    rings = np.array([item["radius"] for item in profiles])
    fit_state = StarsFit(
        windows=fit.values.reshape(count, side, side),
        variances=step.variances.reshape(count, side, side),
        phases=phases[active],
        positions=positions[active],
        fluxes=fit.fluxes,
        skies=skies[active],
        noises=noises[active],
        labels=np.array([names[index] for index in active], dtype=np.int64),
        design=_design(phases[active]),
        weights=step.weights,
        clipped=fit.clip.reshape(count, side, side),
        coefficients=per_pixel.reshape(REGRESSION_TERMS, count, side, side),
        hat=step.regression.hat,
        leverages=leverages,
        floor=float(step.floor),
        half=half,
        core=core,
        ring_edges=radii.ring_edges,
        ring_radius=rings,
        ring_value=np.array([item["value"] for item in profiles]),
        ring_error=np.array([item["error"] for item in profiles]),
        profile=profile,
        noise_correlation=settings.correlation,
        gain=settings.gain,
    )

    # 10. The checks common to both ways, the centring with the variance of
    # the kernel and the noise correlation.
    psf = assemble_psf(
        cube[_CENTRE, _CENTRE],
        cube,
        route="stars",
        identity=identity,
        record=record,
        warnings=tuple(warnings),
        accept_outside_domain=settings.accept_outside_domain,
        kernel_variance=kernel_variance,
        noise_correlation=settings.correlation,
    )

    return StarsBuild(psf=psf, fit=fit_state)


def _kernel_variance(
    per_pixel: FloatArray,
    variances: FloatArray,
    images: FloatArray,
    cube: FloatArray,
    record: Mapping[str, Any],
) -> FloatArray:
    """Return the variance of the kernel at every phase, on the footprint.

    ``Var K_k(p) = sum_i a_ik(p)**2 V_ik``, ``a_ik(p) = sum_m x_m(p)
    per_pixel[m, i, k]`` the weight of star ``i`` at pixel ``k`` (with the
    coefficients of the clipped pixels), in the normalisation of the cube:
    the core of a phase is the quadratic divided by its sum on the footprint
    and by the sum of the blended kernel, one factor per phase, read at the
    central pixel of the footprint, which lies within the blend radius of the
    displaced centre at every phase. ``per_pixel`` is ``(6, N, P)``,
    ``variances`` ``(N, P)`` and ``images`` ``(6, S, S)``; the result is
    ``(11, 11, S, S)``.
    """
    count = per_pixel.shape[1]
    side = images.shape[-1]
    half = side // 2
    middle = cube.shape[-1] // 2
    flat = per_pixel.reshape(REGRESSION_TERMS, count * side * side)
    result = np.empty((_FACTOR, _FACTOR, side, side))

    for index, row in enumerate(_GRID_DESIGN):
        j, i = divmod(index, _FACTOR)
        weights = (row @ flat).reshape(count, side * side)
        centre = float(row @ images[:, half, half])

        if not centre > 0.0:
            px, py = _GRID[index]
            raise PSFStageError(
                f"The core of the kernel at the phase ({px:+.3f}, {py:+.3f}) is "
                f"{centre:.3e} at its central pixel, not positive: the stars do not "
                "determine the core there. Use more stars, or the PSF from a file.",
                record=record,
            )

        scale = float(cube[j, i, middle, middle]) / centre
        result[j, i] = (scale**2 * np.sum(weights**2 * variances, axis=0)).reshape(
            side, side
        )

    return result


# --- Validation helpers ------------------------------------------------------------


def _arrays(
    image: ArrayLike, labels: ArrayLike, excluded: ArrayLike
) -> tuple[FloatArray, NDArray[np.int64], NDArray[np.bool_]]:
    """Return the image, the labels and the excluded pixels, validated."""
    data = np.asarray(image)

    if data.dtype.kind not in "iuf":
        raise TypeError(f"The image must hold real numbers; got dtype {data.dtype}.")

    if data.ndim != 2:
        raise ValueError(f"The image must be two-dimensional; got {data.shape}.")

    data = np.asarray(data, dtype=np.float64)
    segments = np.asarray(labels)

    if segments.dtype.kind not in "iu":
        raise TypeError(f"labels must hold integers; got dtype {segments.dtype}.")

    if segments.shape != data.shape or np.any(segments < 0):
        raise ValueError(
            "labels must be non-negative integers of the shape of the image, "
            f"{data.shape}; got the shape {segments.shape}."
        )

    mask = np.asarray(excluded)

    if mask.dtype != np.bool_:
        raise TypeError(f"excluded must hold booleans; got dtype {mask.dtype}.")

    if mask.shape != data.shape:
        raise ValueError(
            f"excluded must have the shape of the image, {data.shape}; got "
            f"{mask.shape}."
        )

    bad = int(np.count_nonzero(~np.isfinite(data) & ~mask))

    if bad:
        raise ValueError(
            f"The image holds {bad} values that are not finite outside the excluded "
            "pixels; exclude them, the stage never repairs pixels."
        )

    return data, np.asarray(segments, dtype=np.int64), mask


def _stars(stars: Any) -> list[Mapping[str, Any]]:
    """Return the stars as a list of mappings with the fields the way reads."""
    if isinstance(stars, (str, bytes)) or not isinstance(stars, Sequence):
        raise TypeError("The stars must be a sequence of mappings.")

    result = []

    for index, star in enumerate(stars):
        if not isinstance(star, Mapping):
            raise TypeError(f"Star {index} must be a mapping.")

        for key in ("label", "x", "y", "half_size"):
            if key not in star:
                raise ValueError(f"Star {index} lacks {key!r}.")

        result.append(star)

    return result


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


__all__ = [
    "CLIPPED_WARNING",
    "CLIP_PASSES",
    "CORE_RADIUS",
    "FLOOR_INTERVAL",
    "FLOOR_ITERATIONS",
    "FLOOR_LIMIT",
    "FLOOR_START",
    "FLOOR_TOLERANCE",
    "MODES",
    "MODE_MINIMUM_PIXELS",
    "MODE_REACH",
    "NEGATIVE_RINGS_LIMIT",
    "PRACTICAL_MINIMUM",
    "REGRESSION_TERMS",
    "TESTABLE_STARS",
    "StarsBuild",
    "StarsBuildSettings",
    "StarsFit",
    "build_psf_from_stars",
    "rule",
    "star_profile",
]
