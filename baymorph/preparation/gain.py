"""The gain stage of the preparation: the effective gain of the noise model.

The noise model of the likelihood gives each pixel the variance
``s**2 + max(m, 0) / g``: ``s`` is the scale of the noise of the sky, ``m``
the source part of the model and ``g`` the effective gain, the inverse of the
variance per unit signal of the source, in the units of the image. The gain
is a fixed input of the likelihood: it is never fitted, it has no default,
and its uncertainty is not propagated. This module finds it from every route
that the image allows, and compares them:

- :func:`measured_gain`, the gain measured from the photon noise of the
  sources of the image: the variance of their fourth differences grows with
  the signal as ``Q_h m / g``. Its core, below the test of applicability, is
  public: :func:`difference_factor`, :func:`filtered_windows`,
  :func:`clipped_variance` and :func:`fit_variance_slope`;
- :func:`sky_level_gain`, the witness of a sky level subtracted before the
  image reached BayMorph, ``g = B / (s**2 - D)``, and the witness of the sky
  level that the sky stage measured, which :func:`measure_gain` computes;
  both bound the gain from below, except on a coadd of exposures;
- :func:`decide_gain`, the comparison of the routes: the routes that vote
  agree, disagree or are inconclusive, a witness may veto the gain they
  give by its own rule, a single route that votes is unconfirmed, and a
  declaration settles the gain in every state;
- :func:`source_variance_absent`, whether the source variance is negligible
  at the brightest pixel of the target under a lower bound of the gain.

:func:`measure_gain` is the stage; it takes the product of the noise stage,
whose kernel gives the correlation of the noise. The routes that read the
gain from what a product records about the exposures it was made from are in
:mod:`baymorph.preparation.gain_routes`: a script computes them and passes
them in. Every route gives ``g`` in the units of the image and ``sigma``, the
standard deviation of ``ln g``.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import (
    distance_transform_edt,
    find_objects,
    gaussian_filter,
    median_filter,
)

from baymorph.core.correlated_noise import CORRELATION_MAX_LAG
from baymorph.core.effective_gain import SKY_LEVEL_GUARD, resolve_effective_gain
from baymorph.preparation.cutout import Cutout
from baymorph.preparation.gain_routes import (
    ROUTE_NAMES,
    ROUTE_RANKING,
    SDSS_FRAME_DOCUMENTATION,
    VETO_RULES,
    VOTING_SIGMA,
    GainRoute,
)
from baymorph.preparation.identity import array_sha256, is_digest, stage_identity
from baymorph.preparation.masks import ExcludedPixels
from baymorph.preparation.noise import (
    ESTIMATORS,
    Noise,
    kernel_amplitude,
    simulation_side,
    stationary_replicas,
)
from baymorph.preparation.opening import OpenedObservation, psf_fwhm_in_pixels
from baymorph.preparation.profile import grown
from baymorph.preparation.sky import Sky
from baymorph.preparation.store import StageProduct
from baymorph.stats.robust import robust_sigma, truncated_variance_ratio

GAIN_STAGE = "gain"
"""Name of the stage in the product store."""

GAIN_VERSION = 1
"""Version of the rules of the stage; raising it changes every identity."""

GAIN_SEED = 271_828
"""Seed of the parametric bootstrap of the measured gain, a fixed integer; the
stage records the seed it used."""

MEASURED_BOOTSTRAP = 200
"""Replicates of the parametric bootstrap of the measured gain. A choice: the
standard deviation of ``ln g`` over 200 replicates has a relative standard
error of about 5 per cent, ``1 / sqrt(2 * 199)``."""

MINIMUM_BOOTSTRAP = 20
"""Fewest replicates of the bootstrap. A choice: the standard deviation over 20
replicates has a relative standard error of about 16 per cent."""

FOURTH_DIFFERENCE = (1.0, -4.0, 6.0, -4.0, 1.0)
"""The fourth difference along one axis, the binomial coefficients of
``(1 - z)**4``. It vanishes on any cubic, so the smooth part of a source
leaves it only through its fourth derivative, where adjacent differences keep
its gradient."""

SIXTH_DIFFERENCE = (1.0, -6.0, 15.0, -20.0, 15.0, -6.0, 1.0)
"""The sixth difference, the binomial coefficients of ``(1 - z)**6``, which
vanishes on any polynomial of degree five: the check of the structure that
the fourth difference leaves."""

CLIP_SIGMA = 4.0
"""Half-width, in standard deviations, of the symmetric clipping of the
differences of one bin (:func:`clipped_variance`)."""

CLIP_KEPT_VARIANCE = truncated_variance_ratio(CLIP_SIGMA)
"""The variance that a Gaussian clipped at ``CLIP_SIGMA`` standard deviations
keeps, ``1 - 2 k phi(k) / (2 Phi(k) - 1)`` at ``k = 4``: 0.99893, computed by
:func:`baymorph.stats.robust.truncated_variance_ratio`. The clipped variance
is divided by it."""

CLIP_MAX_ITERATIONS = 100
"""Most iterations of the clipping of one bin; a clipping that has not settled
by then makes the fit fail, never the stage."""

SMOOTHING_SIGMA = 2.0
"""Width, in pixels, of the Gaussian that smooths the image whose window means
select and bin the windows of the measured gain. The detector of compact
structure takes its residual from the same smoothing: what the smoothing
removes is what the gradient test, which reads the smoothed image, cannot
see."""

ISOLATION_FWHM = 2.0
"""Distance, in FWHM of the PSF, within which another source leaves out a
window of the measured gain, by which the target is grown when its pixels are
not used, by which the sources are grown to find the windows of the sky, and
by which the compact structure that the measured gain detects is grown to
leave out the windows of its second pass."""

COMPACT_INNER_SIGMA = 1.0
"""Width, in pixels, of the inner Gaussian of the band-pass with which the
measured gain detects compact structure on the scale of the PSF, such as
knots, star clusters or a nucleus. Fixed in pixels, as the fourth difference
is."""

COMPACT_OUTER_SIGMA = 4.0
"""Width, in pixels, of the outer Gaussian of the band-pass of the detector of
compact structure, fixed in pixels as the fourth difference is. The detector
is the difference of the inner and outer Gaussians, each normalized over the
usable pixels, applied to the residual of the smoothing by
:data:`SMOOTHING_SIGMA`, so that it vanishes on any cubic, as the fourth
difference does."""

COMPACT_SIGMAS = 5.0
"""The threshold of the detector of compact structure, in standard deviations
of its noise, on either side: brighter or darker than its surroundings.
Gaussian noise exceeds it, on one side or the other, in about 5.7e-7 of the
pixels."""

COMPACT_FLOOR = 0.02
"""Smallest share of the local smooth light, ``max(M, 0)`` with ``M`` the
smoothed image, that the response of the detector of compact structure must
exceed for it to fire, so that the exclusion on a smooth body converges as the
signal to noise grows. A choice: in a noise-free emulation, with 0.05,
structure of a contrast of 0.1 to 0.2 still lowers the gain by 0.2 to 0.7 per
cent at 3000 to 30000 times the sky variance, or on undersampled images; with
0.02, by at most 0.13 per cent."""

WEIGHT_TOLERANCE = 0.10
"""Largest relative departure from the median weight of a pixel that a window
of the measured gain may hold, when a weight map is given; the weights are
read through the median filter of :data:`WEIGHT_FILTER_PIXELS`."""

WEIGHT_FILTER_PIXELS = 5
"""Side, in pixels, of the square median filter through which the measured
gain reads the weight map. A choice: the length of the window of the fourth
difference, so that a pattern of the weights on the scale of one or two
pixels, as the weight map of a drizzled image may show, does not leave out
windows whose depth is the same, while the filtered weight still follows the
depth of the coverage, which changes on larger scales."""

GRADIENT_SHARE = 0.01
"""Largest share of the expected variance of a difference, ``Q_h (s**2 +
max(m, 0) / g)``, that the square of the filtered smoothed image may reach in
a window of the measured gain (the gradient test)."""

BIN_FLOOR = 0.3
"""The smallest window mean of the smoothed image that the measured gain
bins, in units of ``s**2 g``: the windows whose source variance is at least
0.3 times the sky variance."""

BINS = 12
"""Geometric bins of the window mean of the smoothed image, between its
extremes over the windows selected."""

MINIMUM_BIN_WINDOWS = 30
"""Fewest windows of a bin that the fit keeps."""

MINIMUM_BINS = 3
"""Fewest bins of the fit. A choice: the quadratic term has two parameters and
needs one degree of freedom more."""

MINIMUM_SOURCE_PIXELS = 10_000
"""Fewest pixels of the sources, after the selection, whose source variance at
the hint of the gain reaches the sky variance, ``m / g >= s**2``, for the
measured gain to apply. They are counted as the windows that the first pass
selects over the two axes, divided by two: once as selected, and once more
after the exclusion of compact structure, without the windows whose centre
it leaves out."""

MINIMUM_SKY_WINDOWS = 1_000
"""Fewest windows of the sky that anchor the fit, over the two axes. A choice:
their clipped variance then has a relative standard error of about 4.5 per
cent for independent windows, which the slope dilutes by ``s**2 / (m / g)``,
and the bootstrap counts."""

QUADRATIC_Z = 2.576
"""Bootstrap standard deviations beyond which the quadratic term of the
variance flags the measured gain: the two-sided 99 per cent point of the
standard normal, 2.5758, as the rule rounds it."""

STRUCTURE_SIGMAS = 1.0
"""The check of the structure of the measured gain passes when the logarithms
of the gains of the fourth and of the sixth differences, both corrected for
their bias, differ by at most this many standard deviations of the logarithm
of the gain of the sixth. A rule of materiality, a choice: the difference
matters when it reaches the uncertainty of the gain of the sixth itself. It
is not a test of significance, whose limit would be the smaller standard
deviation of the paired difference, which the record gives too."""

FIT_TOLERANCE = 1e-12
"""Relative change of the slope at which the reweighted fit stops."""

FIT_MAX_ITERATIONS = 100
"""Most iterations of the reweighted fit; a fit that has not converged by then
fails."""

AGREEMENT_RATIO = 1.10
"""Two routes agree when the 90 per cent interval of their log ratio lies
inside ``+- ln AGREEMENT_RATIO``: within 10 per cent."""

AGREEMENT_Z = 1.645
"""Half-width, in combined standard deviations, of the 90 per cent interval of
the log ratio of two routes: the 95th percentile of the standard normal,
1.6449, as the rule rounds it."""

DISAGREEMENT_SIGMA = 3.0
"""Two routes disagree when their log ratio exceeds ``ln AGREEMENT_RATIO`` and
this many combined standard deviations."""

VETO_SIGMA = 3.0
"""A witness vetoes the gain of the routes that vote when it differs from it
by more than this many combined standard deviations, on the side that the
veto rule of the witness names (:data:`VETO_RULES`)."""

DECLARATION_SIGMA = 3.0
"""A declaration warns for every route that applies and that it contradicts by
more than this many combined standard deviations, on the side that the veto
rule of a witness names; a route that votes is compared on both sides."""

ABSENT_SHARE = 0.01
"""The source variance is absent when, at the brightest pixel of the target
and under a lower bound of the gain, it is below this share of the sky
variance."""

DECISION_STATES = (
    "agree",
    "stop",
    "inconclusive",
    "veto",
    "unconfirmed",
    "declaration_required",
    "declared",
)
"""The states of the comparison of the routes (:func:`decide_gain`)."""

SETTLED_STATES = ("agree", "unconfirmed", "declared")
"""The states in which the comparison gives the gain."""

GAIN_STATES = (*SETTLED_STATES, "absent")
"""The states of the product of the stage: a gain, or the source variance
absent."""

COMPUTED_ROUTES = ("measured", "measured_sky")
"""The routes that :func:`measure_gain` computes itself."""

SKY_LEVEL_ROUTES = ("sky_level", "measured_sky")
"""The witnesses of a sky level: lower bounds of the gain, whose comparison
with a gain records ``1 - g_w / g``, the share of the sky variance that the
gain implies is not the Poisson noise of the level; on a coadd of exposures
they bound nothing and never stop a gain."""

FIXED_INPUT = (
    "The effective gain is a fixed input of the noise model of the likelihood: it "
    "is never fitted, and its uncertainty is not propagated."
)
"""What the record of the stage states of the gain."""

_NOISE_KERNEL_ORDER = ("field_separated", "autocovariance")

# The weight of the usable pixels under the smoothing below which a detection
# of compact structure counts as near pixels that are not usable.
_NEAR_UNUSABLE_WEIGHT = 0.99

_QUADRATIC_MEANING = (
    "a variance that is not linear in the signal, as saturation, a non-linear "
    "detector or the brighter-fatter effect make it; the linear variance law of "
    "the noise model of the likelihood may then fail at the brightest pixels"
)

_MEASURED_SKY_WITNESS = (
    "A witness: the measured sky level B gives g = B / s**2 when the variance of "
    "the sky is the Poisson noise of its level and the sky and the source went "
    "through the same linear resampling, if any; read noise, dark current or any "
    "other variance of the sky make it low, so it bounds the gain from below; it "
    "never votes."
)

_SKY_LEVEL_WITNESS = (
    "A witness: the sky level B subtracted before the image reached BayMorph gives "
    "g = B / (s**2 - D) when the variance of the sky is the Poisson noise of its "
    "level plus the dark variance D and the sky and the source went through the "
    "same linear resampling, if any; any other variance of the sky makes it low, "
    "so it bounds the gain from below; it never votes."
)

_COADD_SKY_LEVEL = (
    "On a coadd of exposures with unequal skies and inverse-variance weights, the "
    "gain from a sky level is not even a bound of the gain, so this witness never "
    "stops a gain."
)


# --- Validation ------------------------------------------------------------------


def _positive_number(value: Any, name: str) -> float:
    """Return ``value`` as a float, or raise unless a positive finite number."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be a positive finite number; got {value!r}.")

    return float(value)


def _finite_number(value: Any, name: str) -> float:
    """Return ``value`` as a float, or raise unless a finite number."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(
        value
    ):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")

    return float(value)


def _numeric_array(value: Any, name: str) -> NDArray[Any]:
    """Return ``value`` as an array, or raise unless it holds real numbers."""
    array = np.asarray(value)

    if (
        array.dtype == bool
        or not np.issubdtype(array.dtype, np.number)
        or np.iscomplexobj(array)
    ):
        raise TypeError(f"{name} must be an array of real numbers; got {array.dtype}.")

    return array


def _checked_image(image: ArrayLike, name: str = "image") -> NDArray[np.float64]:
    """Return a two-dimensional image in float64; pixels may be non-finite."""
    data = np.asarray(_numeric_array(image, name), dtype=float)

    if data.ndim != 2 or data.size == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional array.")

    return data


def _checked_kernel(noise_kernel: ArrayLike) -> NDArray[np.float64]:
    """Return the validated noise kernel, read-only.

    The kernel is a correlation indexed ``[dy, dx]`` from ``-L`` to ``L``,
    ``L`` the largest lag of the kernels of the package, with exactly 1 at its
    centre, finite, and symmetric within the tolerance of the simulation of
    stationary noise of the noise stage, which the bootstrap of the measured
    gain uses: ``1e-12`` relative and ``1e-15`` absolute.
    """
    array = _numeric_array(noise_kernel, "The noise kernel")
    side = 2 * CORRELATION_MAX_LAG + 1

    if array.shape != (side, side):
        raise ValueError(
            f"The noise kernel must be a {side} x {side} array of the lags "
            f"-{CORRELATION_MAX_LAG} to {CORRELATION_MAX_LAG} along each axis, "
            f"centred; got the shape {array.shape}."
        )

    kernel = np.array(array, dtype=float)

    if not np.all(np.isfinite(kernel)):
        raise ValueError("The noise kernel must hold finite numbers only.")

    centre = CORRELATION_MAX_LAG

    if kernel[centre, centre] != 1.0:
        raise ValueError(
            "The noise kernel must be exactly 1 at its centre, the correlation at "
            f"lag zero; got {kernel[centre, centre]!r}."
        )

    if not np.allclose(kernel, kernel[::-1, ::-1], rtol=1.0e-12, atol=1.0e-15):
        raise ValueError(
            "The noise kernel must be symmetric, R(-dy, -dx) = R(dy, dx), as a "
            "correlation is."
        )

    kernel.setflags(write=False)

    return kernel


def _checked_coefficients(coefficients: ArrayLike) -> NDArray[np.float64]:
    """Return the coefficients of a filter along one axis."""
    values = np.asarray(_numeric_array(coefficients, "A filter"), dtype=float)

    if values.ndim != 1 or values.size < 1:
        raise ValueError("A filter is a one-dimensional sequence of coefficients.")

    if not np.all(np.isfinite(values)):
        raise ValueError("The coefficients of a filter must be finite.")

    return values


def _checked_axis(axis: Any) -> int:
    """Return the axis: 1 along x, the columns, or 0 along y, the rows."""
    if isinstance(axis, bool) or not isinstance(axis, Integral) or axis not in (0, 1):
        raise ValueError(
            f"axis is 1, along x (the columns), or 0, along y (the rows); got {axis!r}."
        )

    return int(axis)


def _checked_mask(value: Any, shape: tuple[int, ...], name: str) -> NDArray[np.bool_]:
    """Return a boolean array of ``shape``."""
    mask = np.asarray(value)

    if mask.dtype != bool:
        raise TypeError(
            f"{name} must be a boolean array, True = excluded; got dtype {mask.dtype}."
        )

    if mask.shape != tuple(shape):
        raise ValueError(f"{name} has the shape {mask.shape}, the image {shape}.")

    return mask


def _checked_labels(value: Any, shape: tuple[int, ...]) -> NDArray[np.int64]:
    """Return a map of segments of ``shape``, 0 where there is no source."""
    labels = np.asarray(value)

    if labels.dtype == bool or not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(
            "sources must be a map of segments of integers, 0 where there is no "
            f"source; got dtype {labels.dtype}."
        )

    if labels.shape != tuple(shape):
        raise ValueError(f"sources has the shape {labels.shape}, the image {shape}.")

    if labels.size and int(labels.min()) < 0:
        raise ValueError("The labels of sources must not be negative.")

    return labels.astype(np.int64)


def _checked_seed(seed: Any) -> int:
    """Return a seed, a non-negative integer."""
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer; got {seed!r}.")

    return int(seed)


def _checked_bootstrap(bootstrap: Any) -> int:
    """Return the number of replicates of the bootstrap."""
    if (
        isinstance(bootstrap, bool)
        or not isinstance(bootstrap, Integral)
        or bootstrap < MINIMUM_BOOTSTRAP
    ):
        raise ValueError(
            f"bootstrap must be an integer of at least {MINIMUM_BOOTSTRAP}; got "
            f"{bootstrap!r}."
        )

    return int(bootstrap)


def _checked_routes(
    routes: Any, *, reserved: Sequence[str] = ()
) -> tuple[GainRoute, ...]:
    """Return the routes, GainRoute instances with distinct names, none of
    them among ``reserved``, the routes that the stage computes."""
    if not isinstance(routes, (list, tuple)):
        raise TypeError(
            "routes must be a list or a tuple of GainRoute instances; got "
            f"{type(routes).__name__}."
        )

    for route in routes:
        if not isinstance(route, GainRoute):
            raise TypeError(
                "Every route must be a GainRoute of "
                f"baymorph.preparation.gain_routes, not {type(route).__name__}."
            )

    names = [route.name for route in routes]
    repeated = sorted({name for name in names if names.count(name) > 1})

    if repeated:
        raise ValueError(
            f"The routes {', '.join(repeated)} are given more than once: give each "
            "route once."
        )

    refused = [name for name in names if name in reserved]

    if refused:
        raise ValueError(
            f"The routes {', '.join(refused)} cannot be given here: the stage "
            "computes the measured route and the measured sky itself."
        )

    return tuple(routes)


def _checked_declaration(declaration: Any) -> dict[str, Any] | None:
    """Return the declaration, ``{"route", "reason"}`` or ``{"gain", "reason"}``."""
    if declaration is None:
        return None

    if not isinstance(declaration, Mapping):
        raise TypeError(
            'A declaration is a mapping, {"route": name, "reason": text} or '
            f'{{"gain": value, "reason": text}}; got {type(declaration).__name__}.'
        )

    keys = set(declaration)

    if keys not in ({"route", "reason"}, {"gain", "reason"}):
        raise ValueError(
            'A declaration is {"route": name, "reason": text} or {"gain": value, '
            '"reason": text}, with exactly one of route and gain; got the keys '
            f"{sorted(str(key) for key in keys)}."
        )

    reason = declaration["reason"]

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "A declaration needs its reason: a non-empty text that says why the "
            "declared gain is right."
        )

    if "route" in keys:
        route = declaration["route"]

        if not isinstance(route, str) or route not in ROUTE_NAMES:
            raise ValueError(
                f"The declared route {route!r} is not one of {', '.join(ROUTE_NAMES)}."
            )

        return {"route": route, "reason": reason.strip()}

    gain = _positive_number(declaration["gain"], "The declared gain")

    return {"gain": gain, "reason": reason.strip()}


def _checked_bound(gain_lower_bound: Any) -> dict[str, Any] | None:
    """Return the lower bound of the gain, ``{"value", "reason"}``, or None."""
    if gain_lower_bound is None:
        return None

    if not isinstance(gain_lower_bound, Mapping) or set(gain_lower_bound) != {
        "value",
        "reason",
    }:
        raise ValueError(
            'gain_lower_bound is {"value": g, "reason": text}: the lower bound of '
            "the gain in the units of the image, and how it was obtained."
        )

    reason = gain_lower_bound["reason"]

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "gain_lower_bound needs its reason: a non-empty text that says how the "
            "bound was obtained."
        )

    return {
        "value": _positive_number(gain_lower_bound["value"], "gain_lower_bound value"),
        "reason": reason.strip(),
    }


def _checked_fwhm(psf_fwhm: Any) -> dict[str, Any] | None:
    """Return the declared FWHM of the PSF, ``{"pixels", "reason"}``, or None."""
    if psf_fwhm is None:
        return None

    if not isinstance(psf_fwhm, Mapping) or set(psf_fwhm) != {"pixels", "reason"}:
        raise ValueError(
            'psf_fwhm is {"pixels": value, "reason": text}: the FWHM of the PSF in '
            "pixels, and where it comes from (the PSF product, a measurement)."
        )

    reason = psf_fwhm["reason"]

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "psf_fwhm needs its reason: a non-empty text that says where the FWHM "
            "of the PSF comes from."
        )

    return {
        "pixels": _positive_number(psf_fwhm["pixels"], "psf_fwhm pixels"),
        "reason": reason.strip(),
    }


def _rank(route: GainRoute) -> int:
    """Return the place of a route in :data:`ROUTE_RANKING`."""
    return ROUTE_RANKING.index(route.name)


def _can_vote(route: GainRoute) -> bool:
    """Return whether a route votes: it applies, says it votes, and its sigma
    of ``ln g`` is at most :data:`VOTING_SIGMA`."""
    return route.applicable and route.voting and route.sigma <= VOTING_SIGMA


def _sum_of_squares(kernel: NDArray[np.float64]) -> float:
    """Return the sum of the squares of a correlation kernel, over every lag."""
    return float(np.sum(kernel**2))


# --- The core of the measured gain -----------------------------------------------


def difference_factor(
    noise_kernel: ArrayLike, coefficients: ArrayLike, *, axis: int
) -> float:
    """Return the variance of a filtered noise over the variance of the noise.

    For a stationary noise of correlation ``rho`` along the axis, the filter
    ``h`` gives differences of variance ``Q_h`` times the variance of the
    noise, with::

        Q_h = sum_k sum_l h_k h_l rho(k - l)

    ``rho(j)`` is ``kernel[c, c + j]`` along x and ``kernel[c + j, c]`` along
    y, ``c`` the centre, and zero beyond the kernel. For white noise ``Q_h``
    is the sum of the squares of the coefficients: 70 for the fourth
    difference and 924 for the sixth.

    Parameters
    ----------
    noise_kernel : array-like
        The correlation of the noise, indexed ``[dy, dx]`` from ``-8`` to
        ``8``, exactly 1 at its centre and symmetric: the noise part of the
        sky correlation.
    coefficients : array-like
        The coefficients of the filter along the axis.
    axis : {1, 0}
        1 along x, the columns; 0 along y, the rows.

    Returns
    -------
    float
        ``Q_h``, positive.

    Raises
    ------
    TypeError
        If the kernel or the coefficients are not arrays of real numbers.
    ValueError
        If the kernel is not valid, the coefficients are not finite, the axis
        is not 0 or 1, or the factor is not positive.
    """
    kernel = _checked_kernel(noise_kernel)
    filter_ = _checked_coefficients(coefficients)
    along = _checked_axis(axis)
    centre = kernel.shape[0] // 2
    positions = np.arange(filter_.size)
    lags = positions[:, None] - positions[None, :]
    inside = np.abs(lags) <= centre
    rho = np.zeros(lags.shape)

    if along == 1:
        rho[inside] = kernel[centre, centre + lags[inside]]
    else:
        rho[inside] = kernel[centre + lags[inside], centre]

    factor = float(filter_ @ rho @ filter_)

    if not factor > 0.0:
        raise ValueError(
            f"The filter gives the noise of this kernel no variance (Q_h = "
            f"{factor:.6g}): the kernel is not a correlation."
        )

    return factor


def filtered_windows(
    image: ArrayLike, coefficients: ArrayLike, *, axis: int
) -> NDArray[np.float64]:
    """Return the image filtered along one axis, on the windows it fills.

    The window of the pixel ``[j, i]`` along x holds the columns ``i - a`` to
    ``i - a + L - 1`` of row ``j``, with ``L`` the length of the filter and
    ``a = (L - 1) // 2``: for an odd length the window is centred on the
    pixel. The value is ``sum_k h_k image[j, i - a + k]``, and the same along
    y on the rows. A window that holds a pixel that is not finite, or that
    leaves the image, is NaN: give the pixels that must not enter as NaN.

    Parameters
    ----------
    image : array-like
        The two-dimensional image.
    coefficients : array-like
        The coefficients ``h`` of the filter, such as
        :data:`FOURTH_DIFFERENCE`, or ``L`` times ``1 / L`` for the window
        means.
    axis : {1, 0}
        1 along x, the columns; 0 along y, the rows.

    Returns
    -------
    ndarray of float64
        The filtered image, of the shape of ``image``, indexed by the pixel
        of each window; NaN where the window is not filled.

    Raises
    ------
    TypeError
        If the image or the coefficients are not arrays of real numbers.
    ValueError
        If the image is not two-dimensional, the coefficients are not finite,
        or the axis is not 0 or 1.
    """
    data = _checked_image(image)
    filter_ = _checked_coefficients(coefficients)
    along = _checked_axis(axis)
    before = (filter_.size - 1) // 2
    padding = [(0, 0), (0, 0)]
    padding[along] = (before, filter_.size - 1 - before)
    padded = np.pad(data, padding, mode="constant", constant_values=np.nan)
    size = data.shape[along]
    result = np.zeros(data.shape)

    for offset, coefficient in enumerate(filter_):
        index = [slice(None), slice(None)]
        index[along] = slice(offset, offset + size)
        result += coefficient * padded[tuple(index)]

    return result


@dataclass(frozen=True)
class ClippedVariance:
    """The variance of a sample clipped symmetrically, corrected for the clip.

    Parameters
    ----------
    variance : float
        The variance of the values kept, with ``ddof = 1``, divided by
        :data:`CLIP_KEPT_VARIANCE`: unbiased for a Gaussian sample.
    kept : ndarray of bool
        The values kept, in the order given; read-only.
    iterations : int
        The iterations of the clipping.
    converged : bool
        Whether the values kept stopped changing within
        :data:`CLIP_MAX_ITERATIONS` iterations.
    """

    variance: float
    kept: NDArray[np.bool_] = field(repr=False)
    iterations: int
    converged: bool


def clipped_variance(values: ArrayLike) -> ClippedVariance:
    """Return the variance of a sample clipped at four standard deviations.

    The clipping starts from the median and the scaled median absolute
    deviation, keeps the values within :data:`CLIP_SIGMA` scales of the
    centre, and repeats with the mean of the values kept and the scale
    ``sqrt(var / CLIP_KEPT_VARIANCE)`` until the values kept no longer
    change. The variance of the values kept, with ``ddof = 1``, is divided by
    :data:`CLIP_KEPT_VARIANCE`, the variance that a Gaussian clipped at four
    standard deviations keeps, so that it is unbiased for a Gaussian sample;
    the scale of each iteration carries the same correction, so the clip
    sits at four standard deviations of the parent and the correction is
    consistent with it.

    :func:`baymorph.stats.robust.truncated_gaussian_sigma` solves the same
    relation of a truncated Gaussian for a clip of any width, on the variance
    with ``ddof = 0``. Given the values kept, ``m`` of them, and the final
    clip, ``CLIP_SIGMA sqrt(v)``, its square times ``m / (m - 1)`` equals the
    variance ``v`` here to second order: the clip that sits at exactly four
    of the scales here sits at ``4 sqrt(m / (m - 1))`` of its own, which
    moves the variance by about ``0.008 / m`` relative. Both exist because
    the variance here is taken in bins of a few tens of windows, where the
    degree of freedom matters (3.4 per cent at ``m = 30``), and its fixed
    factor is exact at the settled clip, which the clipping here guarantees.

    Parameters
    ----------
    values : array-like
        At least two finite values.

    Returns
    -------
    ClippedVariance
        The corrected variance, the values kept, the iterations and whether
        the clipping converged.

    Raises
    ------
    TypeError
        If the values are not real numbers.
    ValueError
        If there are fewer than two values or a value is not finite.
    """
    sample = np.asarray(_numeric_array(values, "values"), dtype=float).ravel()

    if sample.size < 2:
        raise ValueError("The clipped variance needs at least two values.")

    if not np.all(np.isfinite(sample)):
        raise ValueError("The values of a clipped variance must be finite.")

    centre = float(np.median(sample))
    scale = robust_sigma(sample, center=centre)

    if not scale > 0.0:
        # A sample of mostly equal values has no median absolute deviation.
        scale = float(np.std(sample, ddof=1))

    if not scale > 0.0:
        kept = np.ones(sample.size, dtype=bool)
        kept.setflags(write=False)

        return ClippedVariance(variance=0.0, kept=kept, iterations=0, converged=True)

    kept = np.abs(sample - centre) <= CLIP_SIGMA * scale

    for iteration in range(1, CLIP_MAX_ITERATIONS + 1):
        variance, centre = _kept_moments(sample, kept)
        updated = np.abs(sample - centre) <= CLIP_SIGMA * math.sqrt(variance)

        if np.array_equal(updated, kept):
            kept.setflags(write=False)

            return ClippedVariance(
                variance=variance, kept=kept, iterations=iteration, converged=True
            )

        kept = updated

    variance, _ = _kept_moments(sample, kept)
    kept.setflags(write=False)

    return ClippedVariance(
        variance=variance,
        kept=kept,
        iterations=CLIP_MAX_ITERATIONS,
        converged=False,
    )


def _kept_moments(
    sample: NDArray[np.float64], kept: NDArray[np.bool_]
) -> tuple[float, float]:
    """Return the corrected variance and the mean of the values kept."""
    values = sample[kept]

    return (
        float(np.var(values, ddof=1)) / CLIP_KEPT_VARIANCE,
        float(np.mean(values)),
    )


@dataclass(frozen=True)
class VarianceSlope:
    """The binned fit of the variance of differences against the signal.

    The differences, divided by ``sqrt(Q_h)``, have the variance
    ``s**2 + m / g``. In each bin of the binning signal, ``v_b`` is their
    clipped variance and ``m_b`` the mean of the signal of the windows kept;
    the line ``v_b - v_s = a m_b`` through the origin, with ``v_s`` the
    variance of the same differences on the sky, gives ``a = 1 / g``.

    Parameters
    ----------
    slope : float or None
        ``a``, the inverse of the gain; None when the fit failed.
    linear, quadratic : float or None
        ``a2`` and ``c`` of ``v_b - v_s = a2 m_b + c m_b**2``, fitted with the
        same anchor and the final weights of the line; None when the fit
        failed.
    sky_variance : float
        ``v_s``, the anchor.
    edges : tuple of float
        The edges of the geometric bins of the binning signal.
    signal, variance : tuple of float
        ``m_b`` and ``v_b`` of the bins kept.
    windows : tuple of int
        The windows kept in each bin kept, ``n_b``.
    weights : tuple of float
        The final weights, ``n_b / (2 (v_s + a m_b)**2)``.
    dropped_bins : int
        The bins with windows that held fewer than the minimum.
    iterations : int
        The iterations of the reweighted fit.
    reason : str
        Why the fit failed; empty when it worked.
    """

    slope: float | None
    linear: float | None
    quadratic: float | None
    sky_variance: float
    edges: tuple[float, ...]
    signal: tuple[float, ...]
    variance: tuple[float, ...]
    windows: tuple[int, ...]
    weights: tuple[float, ...]
    dropped_bins: int
    iterations: int
    reason: str

    @property
    def gain(self) -> float | None:
        """float or None : The gain ``1 / a``, or None when the fit failed."""
        return None if self.slope is None else 1.0 / self.slope

    def record(self) -> dict[str, Any]:
        """Return the fit for a record, JSON-serializable."""
        return {
            "slope": self.slope,
            "gain": self.gain,
            "linear": self.linear,
            "quadratic": self.quadratic,
            "sky_variance": self.sky_variance,
            "edges": list(self.edges),
            "signal": list(self.signal),
            "variance": list(self.variance),
            "windows": list(self.windows),
            "weights": list(self.weights),
            "dropped_bins": self.dropped_bins,
            "iterations": self.iterations,
            "reason": self.reason,
        }


def fit_variance_slope(
    differences: ArrayLike,
    signal: ArrayLike,
    binning: ArrayLike,
    *,
    sky_variance: float,
    bins: int = BINS,
    minimum_windows: int = MINIMUM_BIN_WINDOWS,
) -> VarianceSlope:
    """Fit the growth of the variance of the differences with the signal.

    1. The windows are binned in ``bins`` geometric bins of ``binning``
       between its extremes; a bin of fewer than ``minimum_windows`` windows
       is dropped.
    2. In each bin, ``v_b`` is the clipped variance of the differences
       (:func:`clipped_variance`), ``m_b`` the mean of ``signal`` over the
       windows kept and ``n_b`` their number.
    3. The line ``y_b = v_b - v_s = a m_b`` through the origin is fitted by
       reweighted least squares: the weights ``n_b / (2 (v_s + a m_b)**2)``,
       the inverse variance of a sample variance of ``n_b`` Gaussian values
       about the fitted line, are recomputed from the slope until it changes
       by less than :data:`FIT_TOLERANCE` relative; the first slope is the
       unweighted one.
    4. ``v_b - v_s = a2 m_b + c m_b**2`` is fitted with the final weights of
       the line, for the quadratic term.

    The fit fails, and says why, when fewer than :data:`MINIMUM_BINS` bins
    are kept, the slope is not positive (the variance does not grow with the
    signal), a clipping or the reweighting does not converge, or the fitted
    variance of a bin is not positive. It never raises on the data.

    Parameters
    ----------
    differences : array-like
        The differences of the windows, divided by ``sqrt(Q_h)`` of their
        axis, so that their variance is ``s**2 + m / g``.
    signal : array-like
        The abscissa of each window: the mean of the observed image over it.
    binning : array-like
        The binning signal of each window, positive: the mean of the smoothed
        image over it.
    sky_variance : float
        ``v_s``, the clipped variance of the same differences on the sky,
        positive.
    bins : int, default=BINS
        The geometric bins.
    minimum_windows : int, default=MINIMUM_BIN_WINDOWS
        The fewest windows of a bin kept.

    Returns
    -------
    VarianceSlope
        The slope, the quadratic term, the bins and the weights, or the
        reason of the failure.

    Raises
    ------
    TypeError
        If an input is not an array of real numbers.
    ValueError
        If the three arrays are not one-dimensional of the same length, a
        value is not finite, a binning value is not positive, the anchor is
        not a positive finite number, or ``bins`` or ``minimum_windows`` is
        not a positive integer.
    """
    d = np.asarray(_numeric_array(differences, "differences"), dtype=float)
    m_obs = np.asarray(_numeric_array(signal, "signal"), dtype=float)
    m_bin = np.asarray(_numeric_array(binning, "binning"), dtype=float)

    if not (d.ndim == m_obs.ndim == m_bin.ndim == 1) or not (
        d.size == m_obs.size == m_bin.size
    ):
        raise ValueError(
            "differences, signal and binning must be one-dimensional arrays of the "
            "same length, one value per window."
        )

    for name, values in (("differences", d), ("signal", m_obs), ("binning", m_bin)):
        if not np.all(np.isfinite(values)):
            raise ValueError(f"The {name} of the windows must be finite.")

    if np.any(m_bin <= 0.0):
        raise ValueError(
            "The binning signal must be positive, since the bins are geometric: "
            "select the windows above a positive floor."
        )

    anchor = _positive_number(sky_variance, "sky_variance")

    for name, value in (("bins", bins), ("minimum_windows", minimum_windows)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer; got {value!r}.")

    def failed(reason: str, edges: tuple[float, ...] = (), dropped: int = 0):
        return VarianceSlope(
            slope=None,
            linear=None,
            quadratic=None,
            sky_variance=anchor,
            edges=edges,
            signal=(),
            variance=(),
            windows=(),
            weights=(),
            dropped_bins=dropped,
            iterations=0,
            reason=reason,
        )

    if d.size == 0:
        return failed("no window was selected")

    edges = np.geomspace(m_bin.min(), m_bin.max() * (1.0 + 1.0e-6), int(bins) + 1)
    edge_values = tuple(float(edge) for edge in edges)
    index = np.digitize(m_bin, edges) - 1
    rows = []
    dropped = 0

    for number in range(int(bins)):
        members = index == number
        count = int(np.count_nonzero(members))

        if count == 0:
            continue

        if count < minimum_windows:
            dropped += 1
            continue

        clipped = clipped_variance(d[members])

        if not clipped.converged:
            return failed(
                f"the clipping of bin {number} did not settle within "
                f"{CLIP_MAX_ITERATIONS} iterations",
                edge_values,
                dropped,
            )

        rows.append(
            (
                float(np.mean(m_obs[members][clipped.kept])),
                clipped.variance,
                int(np.count_nonzero(clipped.kept)),
            )
        )

    if len(rows) < MINIMUM_BINS:
        return failed(
            f"only {len(rows)} bins hold at least {minimum_windows} windows, fewer "
            f"than the {MINIMUM_BINS} the fit needs",
            edge_values,
            dropped,
        )

    m, v, n = (np.array(column, dtype=float) for column in zip(*rows))
    y = v - anchor
    slope = float(np.sum(m * y) / np.sum(m * m))
    not_growing = (
        "the variance does not grow with the signal: the slope of the variance of "
        "the differences against the signal is not positive"
    )

    if not slope > 0.0:
        return failed(not_growing, edge_values, dropped)

    iterations = 0

    for iterations in range(1, FIT_MAX_ITERATIONS + 1):
        model = anchor + slope * m

        if np.any(model <= 0.0):
            return failed(
                "the fitted variance of a bin is not positive", edge_values, dropped
            )

        weights = n / (2.0 * model**2)
        updated = float(np.sum(weights * m * y) / np.sum(weights * m * m))

        if not updated > 0.0:
            return failed(not_growing, edge_values, dropped)

        converged = abs(updated - slope) <= FIT_TOLERANCE * slope
        slope = updated

        if converged:
            break
    else:
        return failed(
            f"the reweighted fit did not converge in {FIT_MAX_ITERATIONS} iterations",
            edge_values,
            dropped,
        )

    weights = n / (2.0 * (anchor + slope * m) ** 2)
    # The quadratic term on a signal scaled to its largest bin, for the
    # conditioning of the normal equations.
    reach = float(np.max(np.abs(m)))
    x = m / reach
    basis = np.column_stack([x, x * x])
    normal = basis.T @ (weights[:, None] * basis)
    linear_scaled, quadratic_scaled = np.linalg.solve(normal, basis.T @ (weights * y))

    return VarianceSlope(
        slope=slope,
        linear=float(linear_scaled) / reach,
        quadratic=float(quadratic_scaled) / reach**2,
        sky_variance=anchor,
        edges=edge_values,
        signal=tuple(float(value) for value in m),
        variance=tuple(float(value) for value in v),
        windows=tuple(int(value) for value in n),
        weights=tuple(float(value) for value in weights),
        dropped_bins=dropped,
        iterations=iterations,
        reason="",
    )


# --- The measured route --------------------------------------------------------------


@dataclass(frozen=True)
class _Filter:
    """One filter of the measured route on its domain: its factors by axis
    and its windows of the sky."""

    name: str
    coefficients: NDArray[np.float64]
    mean: NDArray[np.float64]
    factors: Mapping[int, float]
    sky: Mapping[int, NDArray[np.bool_]]


@dataclass(frozen=True)
class _Domain:
    """The fixed geometry and numbers of the measured route on one image,
    with the noise factor of the detector of compact structure and the radius
    by which its detections are grown."""

    usable: NDArray[np.bool_]
    centres: NDArray[np.bool_]
    variance: float
    filters: tuple[_Filter, _Filter]
    compact_factor: float
    compact_radius: float


@dataclass(frozen=True)
class _Filtered:
    """One filter applied to one image, by axis: the differences, the window
    means of the observed and of the smoothed image, and the filtered
    smoothed image when the filter has the gradient test."""

    values: Mapping[int, NDArray[np.float64]]
    observed: Mapping[int, NDArray[np.float64]]
    mean: Mapping[int, NDArray[np.float64]]
    structure: Mapping[int, NDArray[np.float64]] | None


@dataclass(frozen=True)
class _Windows:
    """The windows of one filter selected on one image, and their counts;
    ``compact_left_out``, the candidates that passed the other tests and that
    the exclusion of compact structure left out, is None when the selection
    had no exclusion."""

    differences: NDArray[np.float64]
    signal: NDArray[np.float64]
    binning: NDArray[np.float64]
    chosen: Mapping[int, NDArray[np.bool_]]
    hint: float
    floor: float
    candidates: int
    left_out: int
    pixels: int
    compact_left_out: int | None = None

    def record(self, left_out: str) -> dict[str, Any]:
        """Return the selection for a record, ``left_out`` naming why the
        candidates left out were left out, and the windows that the exclusion
        of compact structure left out when it applied."""
        record = {
            "hint": self.hint,
            "floor": self.floor,
            "candidates": self.candidates,
            left_out: self.left_out,
            "windows": int(self.differences.size),
            "pixels": self.pixels,
        }

        if self.compact_left_out is not None:
            record["compact_left_out"] = self.compact_left_out

        return record


@dataclass(frozen=True)
class _Compact:
    """The compact structure that the detector found on one image: the pixels
    detected, the centres it leaves out, the detections near pixels that are
    not usable, and the gain of its threshold."""

    detected: NDArray[np.bool_]
    excluded: NDArray[np.bool_]
    near_unusable: int
    gain: float


@dataclass(frozen=True)
class _Estimate:
    """The estimator of the measured route on one image: both passes of the
    fourth differences, the exclusion of compact structure between them, the
    sixth differences on the windows of the second, their anchors, and why it
    stopped, empty when it is complete. On the data, ``unexcluded`` is the
    second pass selected without the exclusion and ``pixels_after_compact``
    the count of the applicability after it."""

    smoothed: NDArray[np.float64]
    first: _Windows
    reason: str = ""
    anchor: ClippedVariance | None = None
    sky_windows: int = 0
    first_fit: VarianceSlope | None = None
    compact: _Compact | None = None
    unexcluded: _Windows | None = None
    pixels_after_compact: int | None = None
    second: _Windows | None = None
    second_fit: VarianceSlope | None = None
    sixth: _Windows | None = None
    sixth_anchor: ClippedVariance | None = None
    sixth_sky_windows: int = 0
    sixth_fit: VarianceSlope | None = None


def _isolated_pixels(labels: NDArray[np.int64], radius: float) -> NDArray[np.bool_]:
    """Return the pixels of segments farther than ``radius`` from any other."""
    isolated = np.zeros(labels.shape, dtype=bool)
    reach = int(math.ceil(radius)) + 1
    height, width = labels.shape

    for number, found in enumerate(find_objects(labels), start=1):
        if found is None:
            continue

        rows = slice(max(found[0].start - reach, 0), min(found[0].stop + reach, height))
        columns = slice(
            max(found[1].start - reach, 0), min(found[1].stop + reach, width)
        )
        box = labels[rows, columns]
        own = box == number
        other = (box > 0) & ~own

        if np.any(other):
            # An other pixel outside the box lies more than ``reach`` away.
            own &= distance_transform_edt(~other) > radius

        isolated[rows, columns] |= own

    return isolated


def _usable_weight(usable: NDArray[np.bool_], sigma: float) -> NDArray[np.float64]:
    """Return the weight of the usable pixels under a Gaussian of ``sigma``
    pixels: 1 far from the pixels that are not usable and from the edges of
    the image, less near them."""
    return gaussian_filter(usable.astype(float), sigma, mode="constant", cval=0.0)


def _normalized(
    image: NDArray[np.float64], usable: NDArray[np.bool_], sigma: float
) -> NDArray[np.float64]:
    """Return the image smoothed by a Gaussian of ``sigma`` pixels over its
    usable pixels, NaN elsewhere.

    The Gaussian is normalized by its own weight on the usable pixels, so that
    the pixels left out and the edges of the image do not pull the smoothed
    image down.
    """
    filled = np.where(usable, image, 0.0)
    numerator = gaussian_filter(filled, sigma, mode="constant", cval=0.0)
    weight = _usable_weight(usable, sigma)
    smoothed = np.full(image.shape, np.nan)
    smoothed[usable] = numerator[usable] / weight[usable]

    return smoothed


def _smoothed(
    image: NDArray[np.float64], usable: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Return the image smoothed over its usable pixels, NaN elsewhere.

    The Gaussian of :data:`SMOOTHING_SIGMA` pixels is normalized by its own
    weight on the usable pixels, so that the pixels left out and the edges of
    the image do not pull the smoothed image down.
    """
    return _normalized(image, usable, SMOOTHING_SIGMA)


def _compact_factor(kernel: NDArray[np.float64]) -> float:
    """Return ``F_e``, the variance of the detector of compact structure on a
    stationary noise of unit variance whose correlation is ``kernel``.

    Far from the pixels that are not usable, the detector is the linear filter
    ``b' = (G_inner - G_outer)(delta - G_smooth)``, the Gaussians of
    :data:`COMPACT_INNER_SIGMA`, :data:`COMPACT_OUTER_SIGMA` and
    :data:`SMOOTHING_SIGMA` pixels truncated as
    :func:`scipy.ndimage.gaussian_filter` truncates them, at four widths. Its
    response to a unit delta is built on a grid on which no Gaussian is cut,
    and::

        F_e = sum_u sum_v b'_u b'_v rho(u - v)

    over the lags of the kernel, beyond which the noise has no correlation.
    For white noise ``F_e`` is the sum of the squares of ``b'``.
    """
    lag = kernel.shape[0] // 2
    # The response vanishes beyond the reach of the wider Gaussian of the
    # band-pass plus that of the smoothing, each truncated at four widths.
    widest = max(COMPACT_INNER_SIGMA, COMPACT_OUTER_SIGMA)
    reach = math.ceil(4.0 * widest) + math.ceil(4.0 * SMOOTHING_SIGMA) + 1
    side = 2 * reach + 1
    delta = np.zeros((side, side))
    delta[reach, reach] = 1.0
    residual = delta - gaussian_filter(delta, SMOOTHING_SIGMA, mode="constant")
    response = gaussian_filter(
        residual, COMPACT_INNER_SIGMA, mode="constant"
    ) - gaussian_filter(residual, COMPACT_OUTER_SIGMA, mode="constant")
    padded = np.pad(response, lag)
    factor = 0.0

    for dy in range(-lag, lag + 1):
        for dx in range(-lag, lag + 1):
            correlation = float(kernel[lag + dy, lag + dx])

            if correlation != 0.0:
                shifted = padded[lag + dy : lag + dy + side, lag + dx : lag + dx + side]
                factor += correlation * float(np.sum(response * shifted))

    if not factor > 0.0:
        raise ValueError(
            "The detector of compact structure gives the noise of this kernel no "
            f"variance (F_e = {factor:.6g}): the kernel is not a correlation."
        )

    return factor


def _compact_structure(
    image: NDArray[np.float64],
    smoothed: NDArray[np.float64],
    usable: NDArray[np.bool_],
    *,
    variance: float,
    gain: float,
    factor: float,
    radius: float,
) -> _Compact:
    """Return the compact structure of an image and the centres it leaves out.

    1. ``u = x - M`` on the usable pixels and 0 elsewhere, with ``M`` the
       image smoothed over its usable pixels (:func:`_smoothed`).
    2. ``e = N_inner(u) - N_outer(u)``, ``N`` the Gaussians of
       :data:`COMPACT_INNER_SIGMA` and :data:`COMPACT_OUTER_SIGMA` pixels
       normalized over the usable pixels as ``M`` is, NaN elsewhere.
    3. A usable pixel is detected when ``|e| > max(COMPACT_SIGMAS sd,
       COMPACT_FLOOR max(M, 0))``, ``sd = sqrt(F_e (s**2 + max(M, 0) /
       g))``, with ``F_e`` the variance of the detector on noise of unit
       variance (:func:`_compact_factor`), ``s**2`` the ``variance`` of the
       sky and ``g`` the ``gain`` of the threshold.
    4. The detected pixels, grown by ``radius`` pixels, are the centres left
       out.

    Where the weight of the usable pixels under the smoothing is below 0.99,
    near pixels that are not usable or the edges of the image, ``M`` is
    biased on a steep profile and the detector may fire on it: such
    detections only leave windows out, and they are counted.
    """
    with np.errstate(invalid="ignore"):
        residual = np.where(usable, image - smoothed, 0.0)
        source = np.where(usable, np.maximum(smoothed, 0.0), 0.0)

    response = _normalized(residual, usable, COMPACT_INNER_SIGMA) - _normalized(
        residual, usable, COMPACT_OUTER_SIGMA
    )
    deviation = np.sqrt(factor * (variance + source / gain))
    limit = np.maximum(COMPACT_SIGMAS * deviation, COMPACT_FLOOR * source)

    with np.errstate(invalid="ignore"):
        detected = usable & (np.abs(response) > limit)

    near = detected & (
        _usable_weight(usable, SMOOTHING_SIGMA) < _NEAR_UNUSABLE_WEIGHT
    )

    return _Compact(
        detected=detected,
        excluded=grown(detected, radius),
        near_unusable=int(np.count_nonzero(near)),
        gain=float(gain),
    )


def _weight_selection(
    weights: NDArray[np.float64], usable: NDArray[np.bool_]
) -> tuple[NDArray[np.bool_], dict[str, Any], str]:
    """Return the usable pixels whose filtered weight lies near the median.

    The weight map is read through a square median filter of
    :data:`WEIGHT_FILTER_PIXELS` pixels, with the edges of the map repeated;
    weights that are not positive or not finite enter it as zeros, and their
    own pixels are never usable. A usable pixel stays when its filtered
    weight lies within :data:`WEIGHT_TOLERANCE` of the median of the
    filtered weights of the usable pixels with a positive weight. Returns
    the pixels kept, the record, and why none can be kept, empty otherwise.
    """
    with np.errstate(invalid="ignore"):
        positive = np.isfinite(weights) & (weights > 0.0)

    considered = usable & positive

    if not np.any(considered):
        return considered, {}, "no usable pixel of the image has a positive weight"

    filtered = median_filter(
        np.where(positive, weights, 0.0), size=WEIGHT_FILTER_PIXELS, mode="nearest"
    )
    median = float(np.median(filtered[considered]))
    record: dict[str, Any] = {
        "weight_filter_pixels": WEIGHT_FILTER_PIXELS,
        "weight_median": median,
    }

    if not median > 0.0:
        return (
            np.zeros(usable.shape, dtype=bool),
            record,
            "the median of the weights, read through the median filter of "
            f"{WEIGHT_FILTER_PIXELS} x {WEIGHT_FILTER_PIXELS} pixels, is not positive "
            "over the usable pixels: most of them lie where the weights are not "
            "positive",
        )

    kept = considered & (np.abs(filtered - median) <= WEIGHT_TOLERANCE * median)
    record["weight_pixels"] = int(np.count_nonzero(kept))

    return kept, record, ""


def _domain(
    kernel: NDArray[np.float64],
    usable: NDArray[np.bool_],
    centres: NDArray[np.bool_],
    sky_pixels: NDArray[np.bool_],
    *,
    variance: float,
    radius: float,
) -> _Domain:
    """Return the domain of the measured route: its factors and sky windows,
    the noise factor of the detector of compact structure, and ``radius``,
    the growth of its detections in pixels."""
    sky_map = np.where(sky_pixels, 1.0, np.nan)
    filters = []

    for name, coefficients in (
        ("fourth", FOURTH_DIFFERENCE),
        ("sixth", SIXTH_DIFFERENCE),
    ):
        values = np.asarray(coefficients, dtype=float)
        mean = np.full(values.size, 1.0 / values.size)
        filters.append(
            _Filter(
                name=name,
                coefficients=values,
                mean=mean,
                factors={
                    axis: difference_factor(kernel, values, axis=axis)
                    for axis in (1, 0)
                },
                sky={
                    axis: np.isfinite(filtered_windows(sky_map, mean, axis=axis))
                    for axis in (1, 0)
                },
            )
        )

    return _Domain(
        usable=usable,
        centres=centres,
        variance=variance,
        filters=(filters[0], filters[1]),
        compact_factor=_compact_factor(kernel),
        compact_radius=float(radius),
    )


def _filtered(
    image: NDArray[np.float64],
    smoothed: NDArray[np.float64],
    filter_: _Filter,
    *,
    structure: bool,
) -> _Filtered:
    """Return one filter applied to one image along both axes; with
    ``structure``, the filtered smoothed image of the gradient test too."""
    values, observed, mean, shape = {}, {}, {}, {}

    for axis in (1, 0):
        values[axis] = filtered_windows(image, filter_.coefficients, axis=axis)
        observed[axis] = filtered_windows(image, filter_.mean, axis=axis)
        mean[axis] = filtered_windows(smoothed, filter_.mean, axis=axis)

        if structure:
            shape[axis] = filtered_windows(smoothed, filter_.coefficients, axis=axis)

    return _Filtered(
        values=values,
        observed=observed,
        mean=mean,
        structure=shape if structure else None,
    )


def _select(
    filtered: _Filtered,
    domain: _Domain,
    filter_: _Filter,
    *,
    hint: float,
    along: Mapping[int, NDArray[np.bool_]] | None = None,
    exclude: NDArray[np.bool_] | None = None,
) -> _Windows:
    """Return the windows of one filter that the measured route uses.

    A window of a source has its pixel isolated in a segment, every pixel
    usable and a mean of the smoothed image of at least :data:`BIN_FLOOR`
    ``s**2 hint``. Without ``along`` it must pass the gradient test at
    ``hint``; with ``along``, the centres that another filter chose on each
    axis, it must be one of them, and no gradient test applies. With
    ``exclude``, the centres that the exclusion of compact structure leaves
    out on both axes, a window centred there is left out and counted. The
    pixels counted are those whose mean reaches ``s**2 hint``, over the two
    axes, divided by two.
    """
    floor = BIN_FLOOR * domain.variance * hint
    level = domain.variance * hint
    differences, signal, binning = [], [], []
    chosen_by_axis: dict[int, NDArray[np.bool_]] = {}
    candidates = left_out = strong = compact_left_out = 0

    for axis in (1, 0):
        factor = filter_.factors[axis]
        values = filtered.values[axis]
        mean = filtered.mean[axis]

        with np.errstate(invalid="ignore"):
            candidate = np.isfinite(values) & domain.centres & (mean >= floor)

            if along is None:
                kept = filtered.structure[axis] ** 2 <= GRADIENT_SHARE * factor * (
                    domain.variance + np.maximum(mean, 0.0) / hint
                )
            else:
                kept = along[axis]

        chosen = candidate & kept

        if exclude is not None:
            compact_left_out += int(np.count_nonzero(chosen & exclude))
            chosen = chosen & ~exclude

        chosen_by_axis[axis] = chosen
        differences.append(values[chosen] / math.sqrt(factor))
        signal.append(filtered.observed[axis][chosen])
        binning.append(mean[chosen])
        candidates += int(np.count_nonzero(candidate))
        left_out += int(np.count_nonzero(candidate & ~kept))
        strong += int(np.count_nonzero(mean[chosen] >= level))

    return _Windows(
        differences=np.concatenate(differences),
        signal=np.concatenate(signal),
        binning=np.concatenate(binning),
        chosen=chosen_by_axis,
        hint=float(hint),
        floor=float(floor),
        candidates=candidates,
        left_out=left_out,
        pixels=strong // 2,
        compact_left_out=None if exclude is None else compact_left_out,
    )


def _anchor(
    filtered: _Filtered, filter_: _Filter
) -> tuple[ClippedVariance | None, int, str]:
    """Return the clipped variance of the differences of one filter on the
    windows of the sky, their number, and why they cannot anchor a fit."""
    sky = np.concatenate(
        [
            filtered.values[axis][
                filter_.sky[axis] & np.isfinite(filtered.values[axis])
            ]
            / math.sqrt(filter_.factors[axis])
            for axis in (1, 0)
        ]
    )
    count = int(sky.size)

    if count < MINIMUM_SKY_WINDOWS:
        return (
            None,
            count,
            f"only {count} windows of the sky anchor the fit, fewer than the "
            f"{MINIMUM_SKY_WINDOWS} it needs: the sky about the sources is too small "
            "or excluded",
        )

    anchor = clipped_variance(sky)

    if not anchor.converged:
        return anchor, count, "the clipping of the windows of the sky did not settle"

    if not anchor.variance > 0.0:
        return anchor, count, "the windows of the sky hold no noise"

    return anchor, count, ""


def _fit(windows: _Windows, anchor: ClippedVariance) -> VarianceSlope:
    """Return the fit of the windows of one filter, anchored on the sky."""
    return fit_variance_slope(
        windows.differences,
        windows.signal,
        windows.binning,
        sky_variance=anchor.variance,
    )


def _estimate(
    image: NDArray[np.float64],
    domain: _Domain,
    hint: float,
    *,
    gate: bool,
    compact: _Compact | None = None,
) -> _Estimate:
    """Run the estimator of the measured route on one image.

    1. The first pass selects the windows of the fourth differences with
       ``hint`` and fits them; with ``gate``, it stops before the fit when
       it counts fewer than :data:`MINIMUM_SOURCE_PIXELS` pixels.
    2. Without ``compact``, as on the data, the compact structure of the
       image is detected at the raw gain of the first pass
       (:func:`_compact_structure`), and the second pass is selected once
       without its exclusion too, for the record; with ``compact``, as on a
       replicate of the bootstrap, that exclusion is used as it is. With
       ``gate``, it stops when the first pass, without the windows whose
       centre the exclusion holds, counts fewer than
       :data:`MINIMUM_SOURCE_PIXELS` pixels.
    3. The second pass selects the windows again with the raw gain of the
       first, which sets the floor, the gradient test and so the bins,
       leaves out those whose centre the exclusion holds, and fits them.
    4. The sixth differences are taken on the windows of the second pass
       whose window of seven pixels is usable and whose mean of the smoothed
       image reaches the floor of the second pass, and fitted.

    Each fit is anchored by the windows of the sky of its filter. The
    estimator stops at the first step that fails, and says why.
    """
    fourth, sixth = domain.filters
    smoothed = _smoothed(image, domain.usable)
    filtered4 = _filtered(image, smoothed, fourth, structure=True)
    first = _select(filtered4, domain, fourth, hint=hint)
    found: dict[str, Any] = {"smoothed": smoothed, "first": first}

    if gate and first.pixels < MINIMUM_SOURCE_PIXELS:
        return _Estimate(
            **found,
            reason=(
                f"only {first.pixels} pixels of the sources have a source variance "
                f"of at least the sky variance at the hint g = {hint:.6g}, fewer "
                f"than the {MINIMUM_SOURCE_PIXELS} the measured route needs"
            ),
        )

    anchor, sky_windows, why = _anchor(filtered4, fourth)
    found.update(anchor=anchor, sky_windows=sky_windows)

    if why:
        return _Estimate(**found, reason=f"the fourth differences give no gain: {why}")

    first_fit = _fit(first, anchor)
    found["first_fit"] = first_fit

    if first_fit.slope is None:
        return _Estimate(
            **found, reason=f"the fourth differences give no gain: {first_fit.reason}"
        )

    second_hint = 1.0 / first_fit.slope

    if compact is None:
        compact = _compact_structure(
            image,
            smoothed,
            domain.usable,
            variance=domain.variance,
            gain=second_hint,
            factor=domain.compact_factor,
            radius=domain.compact_radius,
        )
        found["unexcluded"] = _select(filtered4, domain, fourth, hint=second_hint)

    excluded = compact.excluded
    second = _select(filtered4, domain, fourth, hint=second_hint, exclude=excluded)
    found.update(compact=compact, second=second)

    if gate:
        remaining = _select(filtered4, domain, fourth, hint=hint, exclude=excluded)
        found["pixels_after_compact"] = remaining.pixels

        if remaining.pixels < MINIMUM_SOURCE_PIXELS:
            return _Estimate(
                **found,
                reason=(
                    "compact structure on the scale of the PSF leaves "
                    f"{remaining.pixels} pixels of the sources with a source "
                    "variance of at least the sky variance at the hint g = "
                    f"{hint:.6g}, of the {first.pixels} without it, fewer than the "
                    f"{MINIMUM_SOURCE_PIXELS} the measured route needs"
                ),
            )

    second_fit = _fit(second, anchor)
    found["second_fit"] = second_fit
    del filtered4

    if second_fit.slope is None:
        return _Estimate(
            **found,
            reason=(
                "the second pass of the fourth differences, with the gain of the "
                f"first pass, {second_hint:.6g}, gives no gain: {second_fit.reason}"
            ),
        )

    filtered6 = _filtered(image, smoothed, sixth, structure=False)
    windows6 = _select(filtered6, domain, sixth, hint=second_hint, along=second.chosen)
    anchor6, sky_windows6, why6 = _anchor(filtered6, sixth)
    found.update(sixth=windows6, sixth_anchor=anchor6, sixth_sky_windows=sky_windows6)

    if why6:
        return _Estimate(
            **found,
            reason=f"the sixth differences, the check of the structure, give no gain: "
            f"{why6}",
        )

    sixth_fit = _fit(windows6, anchor6)
    found["sixth_fit"] = sixth_fit

    if sixth_fit.slope is None:
        return _Estimate(
            **found,
            reason=f"the sixth differences, the check of the structure, give no gain: "
            f"{sixth_fit.reason}",
        )

    return _Estimate(**found)


def _not_applicable(
    reason: str,
    inputs: Mapping[str, Any],
    witnesses: Mapping[str, Any] | None = None,
) -> GainRoute:
    """Return the measured route that does not apply, with its reason."""
    return GainRoute(
        name="measured",
        applicable=False,
        value=None,
        sigma=None,
        voting=False,
        reason=reason[0].upper() + reason[1:] + ("" if reason.endswith(".") else "."),
        inputs=dict(inputs),
        witnesses=dict(witnesses or {}),
    )


def _fisher(binning: NDArray[np.float64], variance: float, gain: float) -> dict:
    """Return the Fisher information of ``ln g`` that the windows hold."""
    source = binning / gain
    share = source / (variance + source)
    total = float(np.sum(share**2))

    return {
        "sum_f2": total,
        "gain": gain,
        "sigma_independent_windows": (
            None if not total > 0.0 else math.sqrt(2.0 / total)
        ),
        "rule": (
            "f = (m / g) / (s**2 + m / g) for each window, m its mean of the "
            "smoothed image; one Gaussian difference of variance s**2 + m / g holds "
            "f**2 / 2 of Fisher information on ln g, so independent windows would "
            "give a sigma of ln g of sqrt(2 / sum f**2); the windows overlap and "
            "the sigma of the bootstrap is larger"
        ),
    }


def _relative_quadratic(fit: VarianceSlope) -> float | None:
    """Return ``c m_b / a2`` at the largest bin of a fit, the quadratic term
    over the linear one; None unless ``a2`` is positive."""
    if fit.linear is None or fit.quadratic is None or not fit.linear > 0.0:
        return None

    return fit.quadratic * max(fit.signal) / fit.linear


def _estimate_record(
    estimate: _Estimate, witnesses: dict[str, Any], variance: float
) -> None:
    """Write the passes, the anchor and the fits that ``estimate`` reached
    into ``witnesses``; ``variance`` is ``s**2``."""
    selection = witnesses["selection"]
    passes = witnesses["passes"]

    if estimate.anchor is not None:
        witnesses["anchor"] = {
            "sky_variance": estimate.anchor.variance,
            "sky_scale_squared": variance,
            "ratio": estimate.anchor.variance / variance,
            "windows": estimate.sky_windows,
            "rule": (
                "the clipped variance of the fourth differences, over sqrt(Q_h), on "
                "the windows of the sky; near 1 times s**2 when the kernel describes "
                "the noise of the sky"
            ),
        }

    if estimate.first_fit is not None:
        passes["first"]["gain"] = estimate.first_fit.gain
        passes["first"]["fit"] = estimate.first_fit.record()

    if estimate.second is not None and estimate.second_fit is not None:
        passes["second"] = estimate.second.record("gradient_rejected")
        passes["second"]["gain"] = estimate.second_fit.gain
        witnesses["fourth"] = {"fit": estimate.second_fit.record()}

    if estimate.sixth is not None:
        selection["sixth"] = {
            **estimate.sixth.record("outside_the_fourth"),
            "sky_windows": estimate.sixth_sky_windows,
            "rule": (
                "the centres and axes that the second pass of the fourth differences "
                "chose, whose window of seven pixels is usable and whose mean of the "
                "smoothed image reaches the floor of the second pass"
            ),
        }

    if estimate.sixth_fit is not None:
        witnesses["sixth"] = {"fit": estimate.sixth_fit.record()}


def _compact_fisher(
    estimate: _Estimate, variance: float, gain: float
) -> dict[str, float]:
    """Return ``sum f**2`` of the second pass of the data selected without and
    with the exclusion of compact structure, at ``gain``."""
    return {
        "without": _fisher(estimate.unexcluded.binning, variance, gain)["sum_f2"],
        "with": _fisher(estimate.second.binning, variance, gain)["sum_f2"],
    }


def _compact_record(
    estimate: _Estimate, domain: _Domain, fwhm: float, variance: float
) -> dict[str, Any]:
    """Return the record of the exclusion of compact structure on the data,
    its information at the raw gain of the first pass; :func:`measured_gain`
    gives it at the value of the route once the route has one."""
    compact = estimate.compact
    left_out = int(estimate.second.compact_left_out)
    windows = int(estimate.second.differences.size)

    return {
        "detected_pixels": int(np.count_nonzero(compact.detected)),
        "near_unusable": compact.near_unusable,
        "excluded_pixels": int(np.count_nonzero(compact.excluded & domain.usable)),
        "excluded_centres": int(np.count_nonzero(compact.excluded & domain.centres)),
        "left_out_windows": left_out,
        "share": None if left_out + windows == 0 else left_out / (left_out + windows),
        "gain": compact.gain,
        "factor": domain.compact_factor,
        "fwhm": fwhm,
        "radius": domain.compact_radius,
        "compact_inner_sigma": COMPACT_INNER_SIGMA,
        "compact_outer_sigma": COMPACT_OUTER_SIGMA,
        "compact_sigmas": COMPACT_SIGMAS,
        "compact_floor": COMPACT_FLOOR,
        "smoothing_sigma": SMOOTHING_SIGMA,
        "fisher": _compact_fisher(estimate, variance, compact.gain),
        "fisher_gain": "g1",
        "rule": (
            "e = N_inner(u) - N_outer(u), u = x - M the residual of the image "
            "smoothed by a Gaussian of smoothing_sigma pixels, N_inner and N_outer "
            "the Gaussians of compact_inner_sigma and compact_outer_sigma pixels, "
            "all normalized over the usable pixels; a usable pixel is detected when "
            "|e| > max(compact_sigmas sd, compact_floor max(M, 0)), sd = sqrt(factor "
            "(s**2 + max(M, 0) / gain)), factor the variance of the detector on "
            "noise of unit variance with the correlation of the noise kernel and "
            "gain g1, the raw gain of the first pass; the detected pixels, grown by "
            "radius = isolation_fwhm fwhm pixels, leave out every window of the "
            "second pass whose centre they hold, and so of the sixth differences "
            "and of the count of the applicability after the exclusion, the same "
            "exclusion in every replicate of the bootstrap; near_unusable counts "
            "the detections where the weight of the usable pixels under the "
            f"smoothing is below {_NEAR_UNUSABLE_WEIGHT:g}, near pixels that are not "
            "usable or the edges, where M is biased on a steep profile; "
            "excluded_pixels and excluded_centres are the usable pixels and the "
            "centres of isolated sources within the growth; share is "
            "left_out_windows over them and the windows of the second pass; fisher "
            "holds sum f**2 of the second pass selected without and with the "
            "exclusion, at the value of the route, or at g1 when fisher_gain is g1 "
            "because the route stopped before its value"
        ),
    }


def measured_gain(
    image: ArrayLike,
    *,
    sky_scale: float,
    noise_kernel: ArrayLike,
    sources: ArrayLike,
    excluded: ArrayLike,
    fwhm: float | None,
    weight: ArrayLike | None = None,
    g_hint: float | None = None,
    seed: int = GAIN_SEED,
    bootstrap: int = MEASURED_BOOTSTRAP,
) -> GainRoute:
    """Measure the effective gain from the photon noise of the sources.

    The noise of a pixel of signal ``m`` has the variance ``s**2 + m / g``.
    The fourth differences along x and along y, divided by ``sqrt(Q_h)``
    (:func:`difference_factor`) of their axis, have that variance wherever
    the source is smooth on the scale of the window, so their variance grows
    with the signal with the slope ``1 / g``.

    1. **Domain.** A window, of 5 pixels for the fourth difference and 7
       for the sixth, uses only pixels that are finite and not excluded and,
       with a weight map, whose weight, read through a square median filter
       of :data:`WEIGHT_FILTER_PIXELS` pixels, lies within
       :data:`WEIGHT_TOLERANCE` of the median of the filtered weights of
       those pixels. Weights that are not positive or not finite leave their
       own pixel out and enter the filter as zeros, so a pixel whose box
       they fill for the most part fails the test: the filter errs towards
       leaving pixels out. A window of a source has its pixel in a
       segment of ``sources`` farther than :data:`ISOLATION_FWHM` FWHM from
       any other segment; a window of the sky has every pixel farther than
       :data:`ISOLATION_FWHM` FWHM from every segment.
    2. **First pass.** The image is smoothed by a Gaussian of
       :data:`SMOOTHING_SIGMA` pixels over its usable pixels. A window of a
       source enters when the mean of the smoothed image over it, ``Mb``, is
       at least :data:`BIN_FLOOR` ``s**2 g_hint``, and when it passes the
       gradient test: the filtered smoothed image, the structure of the
       source that the difference leaves, satisfies ``(h * m)**2 <=
       GRADIENT_SHARE Q_h (s**2 + max(Mb, 0) / g_hint)``. The fit of these
       windows gives a raw gain.
    3. **Applicability.** At least :data:`MINIMUM_SOURCE_PIXELS` pixels with
       ``Mb / g_hint >= s**2`` must remain in the first pass, counted as the
       windows over the two axes divided by two, both as selected and
       without the windows that step 4 leaves out; otherwise the route does
       not apply, and says why. Without ``g_hint`` there is no gain to test
       the route against, and without ``fwhm`` no other source can be kept
       away: the route does not apply.
    4. **Compact structure.** Structure of a source on the scale of the PSF,
       such as knots, star clusters, a nucleus or a dark spot, adds its own
       fourth differences to those of the noise, and the gradient test, which
       reads the smoothed image, does not see it: left in, it would lower the
       gain. After the fit of the first pass, the residual of the smoothing,
       ``u = x - M`` with ``x`` the image and ``M`` the smoothed image, is
       filtered by the difference of the Gaussians of
       :data:`COMPACT_INNER_SIGMA` and :data:`COMPACT_OUTER_SIGMA` pixels,
       each normalized over the usable pixels: the detector ``e``, which
       vanishes on any cubic, as the fourth difference does. A usable pixel is
       detected when ``|e| > max(COMPACT_SIGMAS sd_e, COMPACT_FLOOR max(M,
       0))``, on either side, with ``sd_e = sqrt(F_e (s**2 + max(M, 0) /
       g1))``, ``F_e`` the variance of the detector on noise of unit variance
       with the correlation of ``noise_kernel`` and ``g1`` the raw gain of the
       first pass. The detections, grown by :data:`ISOLATION_FWHM` FWHM, leave
       out of the second pass every window whose centre they hold, and so out
       of the sixth differences and out of the count of the applicability
       after the exclusion. The exclusion is found once, on the data, and
       every replicate of the bootstrap uses it as it is.
    5. **Second pass.** The windows are selected again with the raw gain of
       the first pass in place of ``g_hint``, which sets the floor, the
       gradient test and so the bins: a hint far below the gain would admit
       structure in proportion to their ratio. The windows that step 4
       leaves out do not enter. The fit of these windows is the gain of the
       fourth differences, ``g_hat``. When the second pass leaves too few
       windows or bins for a fit, the route does not apply.
    6. **Fits.** Each fit is :func:`fit_variance_slope`, binned by ``Mb``
       with the mean of the observed image over the window as the abscissa,
       anchored by the clipped variance of the same differences on the
       windows of the sky, ``v_s``, which the record compares with ``s**2``
       as a check of the kernel.
    7. **Sixth differences.** The check of the structure takes the sixth
       differences at the centres and along the axes that the second pass
       chose, where their window of seven pixels is usable and its mean of
       the smoothed image reaches the floor of the second pass, so that both
       filters see the same pixels.
    8. **Bootstrap.** A parametric bootstrap of ``bootstrap`` replicates: the
       smoothed image as the source, plus Gaussian noise of variance
       ``s**2 + max(m, 0) / g_hat`` per pixel with the correlation of
       ``noise_kernel``, simulated by circulant embedding on the periodic
       grid of :func:`~baymorph.preparation.noise.simulation_side` for the
       reach of the kernel, where the embedding is exact
       (:func:`~baymorph.preparation.noise.kernel_amplitude`,
       :func:`~baymorph.preparation.noise.stationary_replicas`); every
       replicate comes from one generator seeded with ``seed``, two from
       each complex Fourier transform. The whole estimator runs again on
       each replicate, both passes with the bins, the sixth differences and
       the quadratic term, with the exclusion of step 4 found on the data,
       and only its numbers are kept. The replicates are drawn at
       ``g_hat``, so the bias of the logarithm of the gain of either filter
       is the mean over the replicates less ``ln g_hat``: the value is
       ``ln g = ln g_hat - (mean(ln g4*) - ln g_hat)``, the sixth is
       corrected by ``mean(ln g6*) - ln g_hat``, and ``sigma`` is the
       standard deviation of ``ln g4*``. A replicate whose fit fails makes
       the route not apply: the distribution of the gain is then not
       defined.
    9. **Votes.** The route votes only when ``sigma <= VOTING_SIGMA``, the
       fourth and sixth differences agree, ``|ln g4 - ln g6| <=
       STRUCTURE_SIGMAS sigma(ln g6)`` with both corrected for their bias,
       and the quadratic term of ``v_b - v_s = a m_b + c m_b**2``, fitted on
       the fourth differences of the second pass with the same anchor and
       weights, lies within :data:`QUADRATIC_Z` bootstrap standard
       deviations of zero once corrected for the bias the bootstrap gives
       it (its replicates have no quadratic term). Otherwise the route is a
       witness, and the reason says why. A witness that the check of the
       structure refuses, or that the quadratic term flags, never stops a
       gain, its veto rule ``"none"``: its own checks find its value
       suspect. One that does not vote only because of its sigma keeps the
       rule ``"two_sided"``.

    The record states the information of the windows used as ``sum f**2``,
    ``f = (m / g) / (s**2 + m / g)``, with the sigma it implies for
    independent windows, besides the pixels counted, and both passes. Its
    block ``compact``, written once the detector has run, gives the pixels
    detected and excluded, the windows left out and their share, ``sum
    f**2`` of the second pass without and with the exclusion, and the
    numbers of the detector; a route that stops before the detector runs
    has no such block.

    On simulated galaxies of Sérsic index 4 and an effective radius of 15
    pixels, 300 times the sky variance at 6 pixels from the centre, on
    resampled noise with a PSF of FWHM 3 pixels, knots about the size of the
    PSF at 1.6 times the local light lowered the gain by about 3 per cent
    without the exclusion: the check of the structure refused 147 of 200
    images, and the 17 that voted were 3.1 per cent low. With the exclusion the
    route applied in 400 of 400 images and voted in 396, with a mean
    ``ln(g / g_true)`` of -0.004 (standard error 0.001), as on the same
    galaxies without knots, and a standard deviation of
    ``ln(g / g_true) / sigma`` of 1.01. With 30 point sources inside the
    galaxy, from a ``g_hint`` of a tenth of the gain, the images that voted
    gave -0.004. On the same galaxies without knots on native pixels, without
    resampling, with a PSF of FWHM 2.5 pixels, the cusp lowers the gain of the
    fourth differences by about 3.4 per cent without the exclusion, and the
    route voted in none of 12 images, the check of the structure refusing 11;
    with the exclusion the route voted in 389 of 400 images, with a mean of
    -0.006 (standard error 0.001). With a PSF of FWHM 5 pixels the mean was
    -0.007 on the smooth galaxy and -0.006 on one with knots of the size of
    that PSF (standard errors 0.002), on which the route applied in 96 of 100
    images and voted in 93.

    In a noise-free emulation of the estimator, the exclusion takes the bias
    of the gain from -1.0, -2.3 and -3.6 per cent, for knots of 0.4, 0.8 and
    1.6 times the local light at 300 times the sky variance, to within 0.03
    per cent. Only noise-free emulations have checked the exclusion with a PSF
    of FWHM 1.5 to 2 pixels, with Airy PSFs and on dust lanes. The default path
    of :func:`measure_gain`, with the target left out and compact neighbours
    as the sources, has not been tested on simulations.

    What remains: structure whose filtered signal stays below
    :data:`COMPACT_FLOOR` of the local smooth light still lowers the gain at
    very high signal to noise; the haloes of bright point sources beyond the
    growth, such as the diffraction rings of an HST PSF, lower it by about 0.2
    per cent at a contrast of 100 and 3000 times the sky variance (emulated);
    unmasked columns and charge-transfer trails act along one axis, and the
    isotropic detector misses the trails and faint columns. Near pixels that
    are not usable the detector may leave extra windows out. At 100 and 30
    times the sky variance, from a ``g_hint`` of a tenth of the gain, the route
    voted in 99 and 64 of 100 images of the galaxies with knots above, with
    gains 1.0 and 2.4 per cent low on average. With a PSF of FWHM about 5
    pixels, as on images from the ground, the growth of the exclusion leaves
    out 35 to 44 per cent of the information of a galaxy with compact structure
    (emulated; 42 per cent on the simulated galaxy with knots and that PSF
    above, which still voted in 93 of 100 images), and on the default path
    compact neighbours lose much of theirs. On fainter galaxies with such a
    PSF, and on the default path, the route will often not vote, and the routes
    from what the product records, or a declaration, carry the gain. On a
    galaxy of Sérsic index 4 and an effective radius of 15 pixels at 300 times
    the sky variance, with a PSF of FWHM 3 pixels, the detector fires out to
    about the effective radius, and the growth leaves out the windows within
    about 1.4 effective radii (emulated). Leaving the inner part of a bright
    galaxy out also takes away its brightest windows, where a variance that is
    not linear in the signal shows most, so the quadratic term flags less
    often: on simulated galaxies whose source variance in the brightest bin of
    the core exceeded the linear law by 40 and 60 per cent, it flagged 7 and 13
    of 100 images, against 63 and 91 without the exclusion, while the images
    that voted gave gains 1.3 and 1.7 per cent low on average.

    Parameters
    ----------
    image : array-like
        The two-dimensional image, sky subtracted, in the units of the image;
        a pixel that is not finite is left out.
    sky_scale : float
        ``s``, the scale of the noise of the sky.
    noise_kernel : array-like
        The noise part of the sky correlation, 17 x 17 for the lags -8 to 8,
        exactly 1 at its centre and symmetric: the field-separated kernel of
        the noise stage when that was accepted.
    sources : array-like of int
        A map of segments, 0 where there is no source: the segments whose
        pixels the route uses.
    excluded : array-like of bool
        The pixels excluded, ``True`` = excluded.
    fwhm : float or None
        The FWHM of the PSF, in pixels; None when it is not known.
    weight : array-like, optional
        A weight map of the shape of the image.
    g_hint : float, optional
        A gain, in the units of the image, from another route or a lower
        bound, that decides the applicability and selects the windows of the
        first pass.
    seed : int, default=GAIN_SEED
        The seed of the bootstrap.
    bootstrap : int, default=MEASURED_BOOTSTRAP
        The replicates of the bootstrap, at least :data:`MINIMUM_BOOTSTRAP`.

    Returns
    -------
    GainRoute
        The route ``"measured"``: the value, its sigma, whether it votes and
        its veto rule, or why it does not apply.

    Raises
    ------
    TypeError
        If an input is of the wrong type: an image or kernel that does not
        hold real numbers, sources that are not integers, excluded pixels
        that are not booleans.
    ValueError
        If an input is invalid: shapes that differ, a kernel that is not a
        correlation, a scale, FWHM or hint that is not a positive finite
        number, a seed that is negative, or fewer replicates than the
        minimum. Data that do not support the route never raise.
    """
    data = _checked_image(image)
    scale = _positive_number(sky_scale, "sky_scale")
    kernel = _checked_kernel(noise_kernel)
    labels = _checked_labels(sources, data.shape)
    left_out = _checked_mask(excluded, data.shape, "excluded")
    width = None if fwhm is None else _positive_number(fwhm, "fwhm")
    weights = (
        None
        if weight is None
        else np.asarray(_checked_image(weight, "weight"), dtype=float)
    )

    if weights is not None and weights.shape != data.shape:
        raise ValueError(
            f"weight has the shape {weights.shape}, the image {data.shape}."
        )

    hint = None if g_hint is None else _positive_number(g_hint, "g_hint")
    seed = _checked_seed(seed)
    replicates = _checked_bootstrap(bootstrap)
    variance = scale**2
    inputs: dict[str, Any] = {
        "sky_scale": scale,
        "g_hint": hint,
        "fwhm": width,
        "isolation_radius": None if width is None else ISOLATION_FWHM * width,
        "weight_map": weights is not None,
        "seed": seed,
        "bootstrap": replicates,
        "noise_kernel_sum": float(np.sum(kernel)),
        "image_shape": [int(size) for size in data.shape],
    }

    if hint is None:
        return _not_applicable(
            "there is no gain to test the measured route against: give another "
            "route that applies, or a lower bound of the gain",
            inputs,
        )

    if width is None:
        return _not_applicable(
            "the FWHM of the PSF is not known, so the pixels within "
            f"{ISOLATION_FWHM:g} FWHM of other sources cannot be left out: declare "
            "the FWHM of the PSF in pixels, with its source, when the header "
            "records none",
            inputs,
        )

    radius = ISOLATION_FWHM * width
    usable = np.isfinite(data) & ~left_out
    selection: dict[str, Any] = {"usable_pixels": int(np.count_nonzero(usable))}

    if weights is not None:
        usable, weighted, why = _weight_selection(weights, usable)
        selection.update(weighted)

        if why:
            return _not_applicable(why, inputs, {"selection": selection})

    centres = _isolated_pixels(labels, radius) & usable
    sky_pixels = usable & ~grown(labels > 0, radius)
    selection["isolated_pixels"] = int(np.count_nonzero(centres))
    selection["sky_pixels"] = int(np.count_nonzero(sky_pixels))
    domain = _domain(
        kernel, usable, centres, sky_pixels, variance=variance, radius=radius
    )
    inputs["difference_factors"] = {
        filter_.name: {"x": filter_.factors[1], "y": filter_.factors[0]}
        for filter_ in domain.filters
    }
    inputs["filters"] = {
        "fourth": list(FOURTH_DIFFERENCE),
        "sixth": list(SIXTH_DIFFERENCE),
    }
    observed = np.where(usable, data, np.nan)
    estimate = _estimate(observed, domain, hint, gate=True)
    first = estimate.first
    witnesses: dict[str, Any] = {
        "selection": selection,
        "applicability": {
            "pixels": first.pixels,
            "pixels_after_compact": estimate.pixels_after_compact,
            "minimum": MINIMUM_SOURCE_PIXELS,
            "fisher_at_hint": _fisher(first.binning, variance, hint),
            "rule": (
                "the windows of the fourth differences selected in the first pass, "
                "over the two axes, whose mean of the smoothed image reaches s**2 "
                "g_hint, divided by two: pixels as selected, and "
                "pixels_after_compact without the windows whose centre the "
                "exclusion of compact structure leaves out, None when the route "
                "stopped before the detector ran; both must reach the minimum"
            ),
        },
        "passes": {
            "first": first.record("gradient_rejected"),
            "rule": (
                "the first pass selects the windows of the fourth differences with "
                "the hint and decides the applicability by its pixels; at its raw "
                "gain, compact structure on the scale of the PSF is detected and "
                "grown, and the windows whose centre it holds are left out of the "
                "second pass and of the count of the applicability after it; the "
                "second pass selects them again with the raw gain of the first, "
                "which sets the floor, the gradient test and so the bins, and gives "
                "the fit of the fourth differences; the sixth differences are taken "
                "on the windows of the second pass; the bootstrap repeats all of it "
                "on every replicate, with the exclusion found on the data"
            ),
        },
    }
    _estimate_record(estimate, witnesses, variance)

    if estimate.compact is not None:
        witnesses["compact"] = _compact_record(estimate, domain, width, variance)

    if estimate.reason:
        return _not_applicable(estimate.reason, inputs, witnesses)

    fit4 = estimate.second_fit
    fit6 = estimate.sixth_fit
    gain4 = 1.0 / fit4.slope
    quadratic = float(fit4.quadratic)
    source = np.where(usable, estimate.smoothed, 0.0)
    deviation = np.sqrt(variance + np.maximum(source, 0.0) / gain4)
    side = simulation_side(data.shape, reach=CORRELATION_MAX_LAG)
    amplitude, embedding = kernel_amplitude(kernel, side)
    logs4, logs6, quadratics = [], [], []
    failures: list[str] = []
    skies = stationary_replicas(
        amplitude, data.shape, replicates, np.random.default_rng(seed)
    )

    for sky_noise in skies:
        replica = np.where(usable, source + deviation * sky_noise, np.nan)
        result = _estimate(
            replica, domain, hint, gate=False, compact=estimate.compact
        )

        if result.reason:
            failures.append(result.reason)
            continue

        logs4.append(-math.log(result.second_fit.slope))
        logs6.append(-math.log(result.sixth_fit.slope))
        quadratics.append(float(result.second_fit.quadratic))

    bootstrap_record: dict[str, Any] = {
        "replicates": replicates,
        "failed": len(failures),
        "seed": seed,
        "embedding": embedding,
        "model": (
            "the smoothed image as the source, plus Gaussian noise of variance "
            "s**2 + max(m, 0) / g_hat per pixel with the correlation of the noise "
            "kernel, simulated by circulant embedding on a periodic grid exact for "
            "the reach of the kernel, every replicate from one generator seeded "
            "with the seed, two from each complex Fourier transform; g_hat the raw "
            "gain of the second pass of the fourth differences; both passes, the "
            "first with the hint, and the sixth differences run again on each "
            "replicate, with the exclusion of compact structure found on the data, "
            "which no replicate detects again"
        ),
        "bias_rule": (
            "the replicates are drawn at g_hat, so the bias of ln g of either "
            "filter is the mean of its replicates less ln g_hat"
        ),
    }
    witnesses["bootstrap"] = bootstrap_record

    if failures:
        bootstrap_record["first_failure"] = failures[0]

        return _not_applicable(
            f"{len(failures)} of the {replicates} replicates of the bootstrap give "
            f"no gain ({failures[0]}), so the distribution of the measured gain is "
            "not defined",
            inputs,
            witnesses,
        )

    log4 = np.array(logs4)
    log6 = np.array(logs6)
    bootstrap_record["log_gains"] = {
        "fourth": [float(value) for value in log4],
        "sixth": [float(value) for value in log6],
    }
    boot_quadratics = np.array(quadratics)
    raw4 = math.log(gain4)
    raw6 = -math.log(fit6.slope)
    bias4 = float(np.mean(log4)) - raw4
    bias6 = float(np.mean(log6)) - raw4
    corrected4 = raw4 - bias4
    corrected6 = raw6 - bias6
    sigma4 = float(np.std(log4, ddof=1))
    sigma6 = float(np.std(log6, ddof=1))
    difference = abs(corrected4 - corrected6)
    limit = STRUCTURE_SIGMAS * sigma6
    structure_passes = difference <= limit
    quadratic_sd = float(np.std(boot_quadratics, ddof=1))
    quadratic_corrected = quadratic - float(np.mean(boot_quadratics))
    z_corrected = None if not quadratic_sd > 0.0 else quadratic_corrected / quadratic_sd
    flagged = z_corrected is None or abs(z_corrected) > QUADRATIC_Z
    value = math.exp(corrected4)
    witnesses["fourth"] = {
        "gain": gain4,
        "gain_corrected": value,
        "sigma": sigma4,
        "bias": bias4,
        "fit": fit4.record(),
    }
    witnesses["sixth"] = {
        "gain": math.exp(raw6),
        "gain_corrected": math.exp(corrected6),
        "sigma": sigma6,
        "bias": bias6,
        "fit": fit6.record(),
    }
    witnesses["structure"] = {
        "difference": difference,
        "limit": limit,
        "passes": bool(structure_passes),
        "paired_sd": float(np.std(log4 - log6, ddof=1)),
        "rule": (
            "|ln g4 - ln g6| <= structure_sigmas sigma(ln g6), both corrected for "
            "their bias, the sixth on the windows of the second pass of the fourth: "
            "the replicates are drawn at the gain of the fourth, so the bias of "
            "either is the mean of its replicates less ln g4, and the difference is "
            "|(ln g4 - ln g6) - mean(ln g4* - ln g6*)|; paired_sd is the bootstrap "
            "standard deviation of ln g4* - ln g6*"
        ),
    }
    witnesses["quadratic"] = {
        "c": quadratic,
        "c_corrected": quadratic_corrected,
        "sd": quadratic_sd,
        "z": z_corrected,
        "z_uncorrected": None if not quadratic_sd > 0.0 else quadratic / quadratic_sd,
        "threshold": QUADRATIC_Z,
        "flagged": bool(flagged),
        "relative_at_largest_bin": _relative_quadratic(fit4),
        "relative_rule": (
            "c m_b / a2 at the largest bin, the quadratic over the linear; None "
            "unless a2 is positive"
        ),
        "meaning": f"a flag means {_QUADRATIC_MEANING}",
    }
    witnesses["fisher"] = _fisher(estimate.second.binning, variance, value)
    witnesses["compact"]["fisher"] = _compact_fisher(estimate, variance, value)
    witnesses["compact"]["fisher_gain"] = "value"
    reasons = []
    notes = []
    suspect = False

    if not sigma4 <= VOTING_SIGMA:
        reasons.append(
            f"its sigma of ln g, {sigma4:.3g}, exceeds the voting limit of "
            f"{100.0 * VOTING_SIGMA:g} per cent"
        )

    if not structure_passes:
        suspect = True
        reasons.append(
            f"the fourth and sixth differences give gains whose logarithms differ "
            f"by {difference:.3g}, more than {STRUCTURE_SIGMAS:g} sigma of the "
            f"sixth, {limit:.3g}: the structure of the sources may bias the fourth "
            "differences"
        )
        notes.append(
            "The measured gain fails the check of the structure: the gains of the "
            f"fourth and sixth differences are {value:.6g} and "
            f"{math.exp(corrected6):.6g}."
        )

    if flagged:
        suspect = True
        reasons.append(
            "the quadratic term of the variance lies "
            + (
                "at an undefined distance"
                if z_corrected is None
                else f"{abs(z_corrected):.2f} bootstrap sigma"
            )
            + f" from zero, beyond {QUADRATIC_Z:g}: {_QUADRATIC_MEANING}"
        )
        notes.append(
            f"The measured gain flags {_QUADRATIC_MEANING}; it is a witness only."
        )

    voting = not reasons

    if suspect:
        reasons.append(
            "its own checks find its value suspect, so it never stops a gain"
        )

    return GainRoute(
        name="measured",
        applicable=True,
        value=value,
        sigma=sigma4,
        voting=voting,
        veto="none" if suspect else "two_sided",
        reason=(
            ""
            if voting
            else "The measured gain does not vote: " + "; ".join(reasons) + "."
        ),
        inputs=inputs,
        witnesses=witnesses,
        notes=tuple(notes),
    )


# --- The witnesses of a sky level --------------------------------------------------


def _scale_error(kernel: NDArray[np.float64], pixels: int) -> float:
    """Return ``SE(s) / s`` of a sky scale measured on ``pixels`` pixels.

    For stationary Gaussian noise of correlation ``rho`` the sample variance
    of ``N`` pixels has the variance ``(2 s**4 / N) sum rho**2`` over every
    lag, from the fourth moments of a Gaussian, the edges of the region
    neglected; so ``SE(s**2) / s**2 = sqrt(2 sum rho**2 / N)`` and ``SE(s) /
    s = sqrt(sum rho**2 / (2 N))``. A large-scale field of the sky, beyond the
    kernel, is ignored: the error is a lower bound when the sky holds one.
    """
    return math.sqrt(_sum_of_squares(kernel) / (2.0 * pixels))


def sky_level_gain(
    sky_level: float,
    *,
    sky_scale: float,
    pixels: int,
    noise_kernel: ArrayLike,
    dark_variance: float = 0.0,
) -> GainRoute:
    """Return the witness of a sky level subtracted before the image reached
    BayMorph.

    When the noise of the sky is the Poisson noise of its level ``B`` and a
    dark variance ``D``, ``s**2 = B / g + D``, so::

        g = B / (s**2 - D)

    with ``D`` in the units of the image squared: for an SDSS frame,
    ``darkVariance`` times ``nMgyPerCount**2``, from the data model of the
    frame files, :data:`SDSS_FRAME_DOCUMENTATION`, which gives the error of a
    pixel in counts as ``dn_err = sqrt(dn / gain + darkVariance)``.
    The level must pass the guard of
    :func:`baymorph.core.effective_gain.resolve_effective_gain`, at least
    :data:`~baymorph.core.effective_gain.SKY_LEVEL_GUARD` times the scale.
    The route is a witness: it never votes. Read noise or any other variance
    of the sky beyond ``D`` raises ``s**2`` and lowers ``g``, so on a native
    frame, or on a product whose sky and source went through the same linear
    resampling, the witness bounds the gain from below: its veto rule is
    ``"lower_bound"``, and it stops only a gain below it (:func:`decide_gain`).
    On a coadd of exposures with unequal skies it bounds nothing, and the gain
    stage takes its veto away when a route named ``"coadd"`` is given.

    ``sigma`` comes from the standard error of the scale alone, ``sigma(ln
    g) = 2 (SE(s) / s) s**2 / (s**2 - D)``, with ``SE(s) / s = sqrt(sum
    rho**2 / (2 N))`` over the noise kernel and ``N`` the pixels on which the
    scale was measured: an approximation that ignores the large-scale field
    of the sky and the error of the level.

    Parameters
    ----------
    sky_level : float
        ``B``, the level subtracted, in the units of the image, positive.
    sky_scale : float
        ``s``, the scale of the noise of the sky.
    pixels : int
        ``N``, the pixels on which the scale was measured.
    noise_kernel : array-like
        The correlation of the noise of the sky, 17 x 17, exactly 1 at its
        centre and symmetric.
    dark_variance : float, default=0.0
        ``D``, the variance of the sky that is not the Poisson noise of its
        level, in the units of the image squared; zero or positive.

    Returns
    -------
    GainRoute
        The route ``"sky_level"``, a witness and a lower bound of the gain,
        or why it does not apply: a level below the guard, or a dark variance
        that leaves the sky no Poisson variance.

    Raises
    ------
    TypeError
        If the kernel does not hold real numbers.
    ValueError
        If the level or the scale is not a positive finite number, the
        pixels are not a positive integer, the dark variance is negative or
        not finite, or the kernel is not valid.
    """
    level = _positive_number(sky_level, "sky_level")
    scale = _positive_number(sky_scale, "sky_scale")

    if isinstance(pixels, bool) or not isinstance(pixels, Integral) or pixels < 1:
        raise ValueError(f"pixels must be a positive integer; got {pixels!r}.")

    dark = _finite_number(dark_variance, "dark_variance")

    if dark < 0.0:
        raise ValueError(f"dark_variance must not be negative; got {dark!r}.")

    kernel = _checked_kernel(noise_kernel)
    inputs = {
        "sky_level": level,
        "sky_scale": scale,
        "pixels": int(pixels),
        "dark_variance": dark,
        "sky_level_guard": SKY_LEVEL_GUARD,
    }

    try:
        resolve_effective_gain(
            {"source": "sky_level", "sky_level": level}, sky_scale=scale
        )
    except ValueError as error:
        # The level and the scale were checked above: the guard refused them.
        return GainRoute(
            name="sky_level",
            applicable=False,
            value=None,
            sigma=None,
            voting=False,
            reason=str(error),
            inputs=inputs,
        )

    poisson = scale**2 - dark

    if not poisson > 0.0:
        return GainRoute(
            name="sky_level",
            applicable=False,
            value=None,
            sigma=None,
            voting=False,
            reason=(
                f"The dark variance {dark:.6g} is not below the sky variance "
                f"{scale**2:.6g}: it leaves the sky no Poisson variance of its level."
            ),
            inputs=inputs,
        )

    relative = _scale_error(kernel, int(pixels))

    return GainRoute(
        name="sky_level",
        applicable=True,
        value=level / poisson,
        sigma=2.0 * relative * scale**2 / poisson,
        voting=False,
        veto="lower_bound",
        reason=_SKY_LEVEL_WITNESS,
        inputs=inputs,
        witnesses={
            "level_over_scale": level / scale,
            "gain_without_dark_variance": level / scale**2,
            "scale_relative_error": relative,
            "kernel_sum_of_squares": _sum_of_squares(kernel),
            "sigma_rule": (
                "2 SE(s) / s times s**2 / (s**2 - D), SE(s) / s = sqrt(sum rho**2 / "
                "(2 N)); the large-scale field and the error of the level are "
                "ignored"
            ),
        },
    )


def _measured_sky_route(sky: Sky, kernel: NDArray[np.float64]) -> GainRoute:
    """Return the witness of the sky level that the sky stage measured, a
    lower bound of the gain."""
    pixels = int(np.count_nonzero(sky.region))
    inputs = {
        "sky_level": float(sky.level),
        "sky_scale": float(sky.scale),
        "pixels": pixels,
        "sky_level_guard": SKY_LEVEL_GUARD,
    }

    try:
        resolved = resolve_effective_gain(
            {"source": "measured_sky"},
            sky_scale=sky.scale,
            measured_sky_level=sky.level,
        )
    except ValueError as error:
        # The guard of the level refused the measured sky.
        return GainRoute(
            name="measured_sky",
            applicable=False,
            value=None,
            sigma=None,
            voting=False,
            reason=str(error),
            inputs=inputs,
        )

    relative = _scale_error(kernel, pixels)

    return GainRoute(
        name="measured_sky",
        applicable=True,
        value=float(resolved.value),
        sigma=2.0 * relative,
        voting=False,
        veto="lower_bound",
        reason=_MEASURED_SKY_WITNESS,
        inputs=inputs,
        witnesses={
            "level_over_scale": float(sky.level / sky.scale),
            "scale_relative_error": relative,
            "kernel_sum_of_squares": _sum_of_squares(kernel),
            "sigma_rule": (
                "2 SE(s) / s, SE(s) / s = sqrt(sum rho**2 / (2 N)) with N the pixels "
                "of the sky region; the large-scale field and the error of the level "
                "are ignored"
            ),
        },
    )


# --- The comparison of the routes ----------------------------------------------------


@dataclass(frozen=True)
class GainDecision:
    """The comparison of the routes to the effective gain.

    Parameters
    ----------
    state : str
        One of :data:`DECISION_STATES`.
    value : float or None
        The gain, in the units of the image, in the states ``agree``,
        ``unconfirmed`` and ``declared``; None otherwise.
    sigma : float or None
        The sigma of ``ln g`` of the route that gives the gain; None without
        a gain and for a declared gain, which states none.
    route : str or None
        The route that gives the gain, ``"declared"`` for a declared gain;
        None without a gain.
    routes_state : str
        The state that the routes give by themselves, before a declaration.
    pairs : tuple of Mapping
        Every pair of routes that vote, compared.
    vetoes : tuple of Mapping
        Every witness compared with the gain of the routes that vote by its
        veto rule, in the states ``agree`` and ``unconfirmed`` of the routes.
    declaration : Mapping or None
        The declaration, its value and sigma, and every route that applies
        compared with it by the same rules; None without one.
    warnings : tuple of str
        What the comparison records and shows.
    voting : tuple of str
        The routes that vote, in the order of preference.
    witnesses : tuple of str
        The routes that apply and do not vote.
    proposed : Mapping or None
        The route, value and sigma that the routes that vote propose, in the
        states ``agree``, ``unconfirmed`` and ``veto`` of the routes.
    """

    state: str
    value: float | None
    sigma: float | None
    route: str | None
    routes_state: str
    pairs: tuple[Mapping[str, Any], ...]
    vetoes: tuple[Mapping[str, Any], ...]
    declaration: Mapping[str, Any] | None
    warnings: tuple[str, ...]
    voting: tuple[str, ...] = ()
    witnesses: tuple[str, ...] = ()
    proposed: Mapping[str, Any] | None = None

    def record(self) -> dict[str, Any]:
        """Return the comparison as a JSON-serializable mapping."""
        return {
            "state": self.state,
            "value": self.value,
            "sigma": self.sigma,
            "route": self.route,
            "routes_state": self.routes_state,
            "voting": list(self.voting),
            "witnesses": list(self.witnesses),
            "proposed": None if self.proposed is None else _plain(self.proposed),
            "pairs": [_plain(pair) for pair in self.pairs],
            "vetoes": [_plain(veto) for veto in self.vetoes],
            "declaration": (
                None if self.declaration is None else _plain(self.declaration)
            ),
            "warnings": list(self.warnings),
        }


def _plain(value: Any) -> Any:
    """Return mappings and sequences of a record as plain dicts and lists."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]

    return value


def _frozen(value: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a read-only copy of a mapping of a record."""
    return MappingProxyType(dict(value))


def _compare(
    value: float, sigma: float, other: float, other_sigma: float
) -> tuple[float, float]:
    """Return ``ln(other / value)`` and the combined sigma."""
    return math.log(other / value), math.hypot(sigma, other_sigma)


def _pair(first: GainRoute, second: GainRoute) -> Mapping[str, Any]:
    """Return the comparison of two routes that vote."""
    ratio, combined = _compare(second.value, second.sigma, first.value, first.sigma)
    limit = math.log(AGREEMENT_RATIO)

    if abs(ratio) + AGREEMENT_Z * combined <= limit:
        state = "agree"
    elif abs(ratio) > limit and abs(ratio) > DISAGREEMENT_SIGMA * combined:
        state = "stop"
    else:
        state = "inconclusive"

    return _frozen(
        {
            "routes": [first.name, second.name],
            "values": [first.value, second.value],
            "sigmas": [first.sigma, second.sigma],
            "log_ratio": ratio,
            "sigma": combined,
            "interval": [
                ratio - AGREEMENT_Z * combined,
                ratio + AGREEMENT_Z * combined,
            ],
            "state": state,
        }
    )


def _against(
    route: GainRoute,
    value: float,
    sigma: float,
    *,
    rule: str,
    limit: float,
    key: str,
) -> Mapping[str, Any]:
    """Return a route compared with a gain by a veto rule.

    ``log_ratio`` is ``ln(g_r / g)`` and ``key`` says whether the gain lies
    beyond ``limit`` combined sigma on the side the rule names: on either
    side for ``"two_sided"``; below the route, ``ln(g / g_r) < -limit
    sigma``, for ``"lower_bound"``; above it for ``"upper_bound"``; never
    for ``"none"``, whose ``z`` is recorded all the same. The comparison of a
    witness of a sky level records ``1 - g_r / g``, the share of the sky
    variance that the gain implies is not the Poisson noise of its level.
    """
    ratio, combined = _compare(value, sigma, route.value, route.sigma)
    reach = limit * combined

    if rule == "two_sided":
        beyond = abs(ratio) > reach
    elif rule == "lower_bound":
        beyond = ratio > reach
    elif rule == "upper_bound":
        beyond = -ratio > reach
    elif rule == "none":
        beyond = False
    else:
        raise ValueError(
            f"Unknown veto rule {rule!r}; expected one of {', '.join(VETO_RULES)}."
        )

    record: dict[str, Any] = {
        "route": route.name,
        "value": route.value,
        "sigma": route.sigma,
        "rule": rule,
        "log_ratio": ratio,
        "sigma_combined": combined,
        "z": None if not combined > 0.0 else abs(ratio) / combined,
        key: bool(beyond),
    }

    if route.name in SKY_LEVEL_ROUTES:
        record["non_poisson_share"] = 1.0 - route.value / value

    return _frozen(record)


def _veto_warning(veto: Mapping[str, Any], chosen: GainRoute) -> str:
    """Return the warning of a witness that vetoes the gain."""
    if veto["rule"] == "lower_bound":
        where = (
            f"The gain of {chosen.name} ({chosen.value:.6g}) lies below the lower "
            f"bound {veto['route']} ({veto['value']:.6g}) by {veto['log_ratio']:.4f} "
            "in ln g"
        )
    elif veto["rule"] == "upper_bound":
        where = (
            f"The gain of {chosen.name} ({chosen.value:.6g}) lies above the upper "
            f"bound {veto['route']} ({veto['value']:.6g}) by "
            f"{-veto['log_ratio']:.4f} in ln g"
        )
    else:
        where = (
            f"The witness {veto['route']} ({veto['value']:.6g}) differs from the "
            f"gain of {chosen.name} ({chosen.value:.6g}) by "
            f"{veto['log_ratio']:+.4f} in ln g"
        )

    return (
        f"{where}, more than {VETO_SIGMA:g} combined sigma "
        f"({veto['sigma_combined']:.4f}): the witness vetoes the gain."
    )


def _contradiction_warning(value: float, comparison: Mapping[str, Any]) -> str:
    """Return the warning of a declared gain that contradicts a route."""
    side = {
        "lower_bound": ", a lower bound of the gain",
        "upper_bound": ", an upper bound of the gain",
    }.get(comparison["rule"], "")

    return (
        f"The declared gain {value:.6g} contradicts the route "
        f"{comparison['route']} ({comparison['value']:.6g}, sigma of ln g "
        f"{comparison['sigma']:.3g}{side}) by {comparison['log_ratio']:+.4f} in ln "
        f"g, more than {DECLARATION_SIGMA:g} combined sigma."
    )


def decide_gain(
    routes: Sequence[GainRoute], *, declaration: Mapping[str, Any] | None = None
) -> GainDecision:
    """Compare the routes to the effective gain and give its state.

    The routes that vote are those that apply, vote and have ``sigma <=
    VOTING_SIGMA``, in the order of :data:`ROUTE_RANKING`; the witnesses are
    the other routes that apply. For each pair of routes that vote, ``d =
    ln(g_a / g_b)`` and ``sigma = sqrt(sigma_a**2 + sigma_b**2)``:

    - **agree** when the 90 per cent interval ``d +- 1.645 sigma`` lies
      inside ``+- ln 1.10``;
    - **stop** when ``|d| > ln 1.10`` and ``|d| > 3 sigma``;
    - **inconclusive** otherwise.

    With two or more routes that vote, the state is ``stop`` if a pair
    stops, else ``inconclusive`` if a pair is inconclusive, else ``agree``,
    with the value and sigma of the first route that votes. With one route
    that votes it is ``unconfirmed``, its value proposed with a warning; with
    none, ``declaration_required``.

    In the states ``agree`` and ``unconfirmed`` each witness is compared
    with the gain ``g`` by its veto rule (:data:`VETO_RULES`), with ``sigma
    = sqrt(sigma_w**2 + sigma_g**2)``: ``"two_sided"`` vetoes when
    ``|ln(g_w / g)| > 3 sigma``; ``"lower_bound"``, as the witnesses of a sky
    level are, only when the gain lies below the bound, ``ln(g / g_w) < -3
    sigma``; ``"upper_bound"`` only when it lies above, ``ln(g / g_w) > 3
    sigma``; ``"none"`` never, its comparison recorded with its ``z``. A veto
    makes the state ``veto``, which stops as a disagreement does. The
    comparison of a witness of a sky level records ``1 - g_w / g``, the share
    of the sky variance that the gain implies is not the Poisson noise of its
    level.

    A declaration, ``{"route": name, "reason": text}`` or ``{"gain": value,
    "reason": text}``, is applied in every state, as a declared gain is in
    the noise model of the likelihood: the state becomes ``declared``, with
    the value of the route, or the gain and the route ``"declared"``; the
    state of the routes is recorded, and a warning names every route that
    applies and that the declared value contradicts by more than three
    combined sigma, by the veto rule of a witness and on both sides for a
    route that votes (the sigma of a declared gain is zero). A declared route
    must be one of the routes and must apply.

    The comparison never raises on a disagreement: it returns the state.

    Parameters
    ----------
    routes : sequence of GainRoute
        The routes, with distinct names; a declared gain goes in
        ``declaration``, since ``"declared"`` names no route.
    declaration : mapping, optional
        The declaration and its reason.

    Returns
    -------
    GainDecision
        The state, the gain when there is one, and the record of every
        comparison.

    Raises
    ------
    TypeError
        If ``routes`` is not a list or tuple of GainRoute, or the
        declaration is not a mapping.
    ValueError
        If two routes share a name, or the declaration is not valid: both or
        neither of route and gain, an empty reason, a gain that is not a
        positive finite number, or a route that is not among the routes or
        does not apply.
    """
    given = _checked_routes(routes)
    declared = _checked_declaration(declaration)
    ordered = sorted(given, key=_rank)
    voting = [route for route in ordered if _can_vote(route)]
    voting_names = {route.name for route in voting}
    witnesses = [
        route
        for route in ordered
        if route.applicable and route.name not in voting_names
    ]
    warnings = [
        f"The route {route.name} votes by itself, but its sigma of ln g, "
        f"{route.sigma:.3g}, exceeds the voting limit of {VOTING_SIGMA:g}: it is a "
        "witness."
        for route in witnesses
        if route.voting
    ]
    pairs = tuple(
        _pair(first, second)
        for index, first in enumerate(voting)
        for second in voting[index + 1 :]
    )
    proposed = None

    if len(voting) >= 2:
        states = {pair["state"] for pair in pairs}
        state = (
            "stop"
            if "stop" in states
            else "inconclusive"
            if "inconclusive" in states
            else "agree"
        )

        for pair in pairs:
            if pair["state"] != "agree":
                first, second = pair["routes"]
                warnings.append(
                    f"The routes {first} and {second} "
                    + ("disagree" if pair["state"] == "stop" else "are inconclusive")
                    + f": ln({first} / {second}) = {pair['log_ratio']:+.4f} with a "
                    f"combined sigma of {pair['sigma']:.4f}."
                )
    elif len(voting) == 1:
        state = "unconfirmed"
        warnings.append(
            f"Only the route {voting[0].name} votes: its gain {voting[0].value:.6g} "
            f"(sigma of ln g {voting[0].sigma:.3g}) is proposed unconfirmed, with no "
            "second route to check it."
        )
    else:
        state = "declaration_required"
        warnings.append(
            "No route votes: the gain must be declared, with its reason."
        )

    if state in ("agree", "unconfirmed"):
        chosen = voting[0]
        proposed = _frozen(
            {"route": chosen.name, "value": chosen.value, "sigma": chosen.sigma}
        )
        vetoes = tuple(
            _against(
                witness,
                chosen.value,
                chosen.sigma,
                rule=witness.veto,
                limit=VETO_SIGMA,
                key="vetoes",
            )
            for witness in witnesses
        )

        for veto in vetoes:
            if veto["vetoes"]:
                state = "veto"
                warnings.append(_veto_warning(veto, chosen))
            elif (
                veto["rule"] == "none"
                and veto["z"] is not None
                and veto["z"] > VETO_SIGMA
            ):
                warnings.append(
                    f"The witness {veto['route']} ({veto['value']:.6g}) differs from "
                    f"the gain of {chosen.name} ({chosen.value:.6g}) by "
                    f"{veto['log_ratio']:+.4f} in ln g, more than {VETO_SIGMA:g} "
                    f"combined sigma ({veto['sigma_combined']:.4f}), and does not "
                    "veto it: its own checks found its value suspect."
                )
    else:
        vetoes = ()

    routes_state = state
    value = sigma = name = None
    record = None

    if declared is not None:
        if "route" in declared:
            matches = [route for route in given if route.name == declared["route"]]

            if not matches:
                raise ValueError(
                    f"The declared route {declared['route']} is not among the routes "
                    f"given: {', '.join(route.name for route in ordered) or 'none'}."
                )

            if not matches[0].applicable:
                raise ValueError(
                    f"The declared route {declared['route']} does not apply: "
                    f"{matches[0].reason} Declare a route that applies, or a gain."
                )

            value, sigma, name = matches[0].value, matches[0].sigma, matches[0].name
        else:
            value, sigma, name = declared["gain"], None, "declared"

        comparisons = tuple(
            _against(
                route,
                value,
                sigma or 0.0,
                rule="two_sided" if route.name in voting_names else route.veto,
                limit=DECLARATION_SIGMA,
                key="contradicts",
            )
            for route in ordered
            if route.applicable and route.name != name
        )
        warnings.append(
            f"The gain {value:.6g} is declared ({declared['reason']}); the routes by "
            f"themselves give the state {routes_state}."
        )

        for comparison in comparisons:
            if comparison["contradicts"]:
                warnings.append(_contradiction_warning(value, comparison))

        record = _frozen(
            {
                **declared,
                "value": value,
                "sigma": sigma,
                "route": name,
                "comparisons": [dict(comparison) for comparison in comparisons],
            }
        )
        state = "declared"
    elif state in ("agree", "unconfirmed"):
        value, sigma, name = voting[0].value, voting[0].sigma, voting[0].name

    return GainDecision(
        state=state,
        value=value,
        sigma=sigma,
        route=name,
        routes_state=routes_state,
        pairs=pairs,
        vetoes=vetoes,
        declaration=record,
        warnings=tuple(warnings),
        voting=tuple(route.name for route in voting),
        witnesses=tuple(route.name for route in witnesses),
        proposed=proposed,
    )


# --- The source variance absent ----------------------------------------------------


def source_variance_absent(
    peak: float, *, sky_scale: float, gain_lower_bound: float | None
) -> dict[str, Any]:
    """Tell whether the source variance is negligible at the brightest pixel.

    The source variance of the noise model, ``max(m, 0) / g``, is largest at
    the brightest pixel of the target and for the smallest gain. It is
    absent when, there and under a lower bound ``g_min`` of the gain, it is
    below :data:`ABSENT_SHARE` of the sky variance::

        max(peak, 0) / g_min < 0.01 s**2

    The bound is the caller's, never a guess: ``B / s**2`` when the sky level
    ``B`` is known, since read noise and dark current only add to ``s**2``;
    else the shortest exposure of a single input times the native gain of
    its detector; never the exposure time of a tile, which can count
    exposures that do not cover the target. Without a bound the answer is
    that the gain must be declared.

    Parameters
    ----------
    peak : float
        The brightest pixel of the target, sky subtracted, in the units of
        the image.
    sky_scale : float
        ``s``, the scale of the noise of the sky.
    gain_lower_bound : float or None
        ``g_min``, in the units of the image; None when there is no bound.

    Returns
    -------
    dict
        JSON-serializable: the ``state``, ``"absent"``, ``"present"`` or
        ``"declaration_required"``; the ``ratio`` ``max(peak, 0) / (g_min
        s**2)``, None without a bound; the ``share``; the ``bound``; the
        ``peak`` and the ``sky_scale``; the ``rule``.

    Raises
    ------
    ValueError
        If the peak is not finite, the scale is not a positive finite
        number, or the bound is given and is not a positive finite number.
    """
    top = _finite_number(peak, "peak")
    scale = _positive_number(sky_scale, "sky_scale")
    bound = (
        None
        if gain_lower_bound is None
        else _positive_number(gain_lower_bound, "gain_lower_bound")
    )
    record: dict[str, Any] = {
        "peak": top,
        "sky_scale": scale,
        "bound": bound,
        "share": ABSENT_SHARE,
        "rule": (
            "absent when max(peak, 0) / g_min < share s**2, g_min the lower bound of "
            "the gain given by the caller: B / s**2 with a known sky level, else the "
            "shortest single-input exposure times the native gain, never the "
            "exposure time of a tile; without a bound the gain must be declared"
        ),
    }

    if bound is None:
        return {**record, "state": "declaration_required", "ratio": None}

    ratio = max(top, 0.0) / (bound * scale**2)

    return {
        **record,
        "state": "absent" if ratio < ABSENT_SHARE else "present",
        "ratio": ratio,
    }


# --- The stage -----------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Gain:
    """The product of the gain stage.

    Parameters
    ----------
    value : float or None
        The effective gain, in the units of the image; None when the source
        variance is absent.
    state : str
        One of :data:`GAIN_STATES`.
    route : str or None
        The route that gives the gain, ``"declared"`` for a declared gain;
        None when the source variance is absent.
    sigma : float or None
        The sigma of ``ln g`` of that route; None for a declared gain and
        when the source variance is absent.
    routes : tuple of GainRoute
        Every route, given and computed, in the order of preference.
    decision : GainDecision
        The comparison of the routes.
    absent : Mapping or None
        The record of :func:`source_variance_absent`, when it was run.
    sky_scale : float
        ``s``, the scale of the sky stage.
    sky_identity : str
        Identity of the sky product.
    noise_identity : str
        Identity of the noise product whose kernel was used.
    identity : str
        Identity of the product.
    warnings : tuple of str
        What the stage records and shows.
    record : Mapping
        What the stage computed and decided, JSON-serializable.
    seconds : Mapping of str to float
        The durations of the measured route and of the stage, in seconds,
        read-only. They lie outside the record, the product and the identity,
        so that the same inputs give the same record and the same bytes in
        the store; empty when not measured.
    """

    value: float | None
    state: str
    route: str | None
    sigma: float | None
    routes: tuple[GainRoute, ...]
    decision: GainDecision = field(repr=False)
    absent: Mapping[str, Any] | None = field(repr=False)
    sky_scale: float
    sky_identity: str
    noise_identity: str
    identity: str
    warnings: tuple[str, ...]
    record: Mapping[str, Any] = field(repr=False)
    seconds: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType({}), repr=False, compare=False
    )

    def product(self) -> StageProduct:
        """Return the product of the stage, for the product store.

        The product holds no arrays: the routes, the comparison and the
        check of the source variance are in the record; the durations of
        :attr:`seconds` are not part of it.
        """
        return StageProduct(
            stage=GAIN_STAGE,
            version=GAIN_VERSION,
            identity=self.identity,
            record=dict(self.record),
        )


def rule() -> dict[str, Any]:
    """Return the rules of the gain stage, as its identity and record hold them.

    Returns
    -------
    dict
        JSON-serializable: the constants of the comparison of the routes, of
        the source variance absent and of the measured route, and the words
        of each rule.
    """
    return {
        "voting_sigma": VOTING_SIGMA,
        "ranking": list(ROUTE_RANKING),
        "veto_rules": list(VETO_RULES),
        "sky_level_routes": list(SKY_LEVEL_ROUTES),
        "noise_kernel_order": list(_NOISE_KERNEL_ORDER),
        "agreement_ratio": AGREEMENT_RATIO,
        "agreement_z": AGREEMENT_Z,
        "disagreement_sigma": DISAGREEMENT_SIGMA,
        "veto_sigma": VETO_SIGMA,
        "declaration_sigma": DECLARATION_SIGMA,
        "absent_share": ABSENT_SHARE,
        "measured": {
            "fourth_difference": list(FOURTH_DIFFERENCE),
            "sixth_difference": list(SIXTH_DIFFERENCE),
            "clip_sigma": CLIP_SIGMA,
            "clip_kept_variance": CLIP_KEPT_VARIANCE,
            "smoothing_sigma": SMOOTHING_SIGMA,
            "isolation_fwhm": ISOLATION_FWHM,
            "compact_inner_sigma": COMPACT_INNER_SIGMA,
            "compact_outer_sigma": COMPACT_OUTER_SIGMA,
            "compact_sigmas": COMPACT_SIGMAS,
            "compact_floor": COMPACT_FLOOR,
            "weight_tolerance": WEIGHT_TOLERANCE,
            "weight_filter_pixels": WEIGHT_FILTER_PIXELS,
            "gradient_share": GRADIENT_SHARE,
            "bin_floor": BIN_FLOOR,
            "bins": BINS,
            "minimum_bin_windows": MINIMUM_BIN_WINDOWS,
            "minimum_bins": MINIMUM_BINS,
            "minimum_source_pixels": MINIMUM_SOURCE_PIXELS,
            "minimum_sky_windows": MINIMUM_SKY_WINDOWS,
            "quadratic_z": QUADRATIC_Z,
            "structure_sigmas": STRUCTURE_SIGMAS,
            "minimum_bootstrap": MINIMUM_BOOTSTRAP,
            "fit_tolerance": FIT_TOLERANCE,
        },
        "words": {
            "votes": (
                "a route votes when it applies, says it votes and has a sigma of ln "
                "g of at most voting_sigma; the other routes that apply are "
                "witnesses"
            ),
            "pairs": (
                "two routes that vote agree when ln(g_a / g_b) +- agreement_z sigma "
                "lies inside +- ln agreement_ratio, stop when |ln(g_a / g_b)| "
                "exceeds ln agreement_ratio and disagreement_sigma sigma, and are "
                "inconclusive otherwise; sigma = sqrt(sigma_a**2 + sigma_b**2)"
            ),
            "states": (
                "stop if a pair stops, else inconclusive if a pair is inconclusive, "
                "else agree with the first route that votes in the ranking; one "
                "route that votes is unconfirmed; none requires a declaration"
            ),
            "veto": (
                "in the states agree and unconfirmed, each witness is compared with "
                "the gain by its veto rule: two_sided vetoes when |ln(g_w / g)| "
                "exceeds veto_sigma combined sigma, lower_bound when ln(g / g_w) "
                "lies below -veto_sigma combined sigma, upper_bound when it lies "
                "above veto_sigma combined sigma, none never; a veto stops the "
                "stage; the witnesses of a sky level are lower bounds, recorded with "
                "1 - g_w / g, the share of the sky variance that is not the Poisson "
                "noise of its level, and never stop a gain when a route named coadd "
                "is given; the measured route never stops a gain when its check of "
                "the structure refuses it or its quadratic term flags it"
            ),
            "declaration": (
                "a declared route that applies, or a declared gain, with its reason, "
                "is applied in every state; the state of the routes is recorded and "
                "every route that applies and that it contradicts by more than "
                "declaration_sigma combined sigma is warned about, a witness by its "
                "veto rule and a route that votes on both sides"
            ),
            "noise_kernel": (
                "the first kernel of the noise product in noise_kernel_order: the "
                "field-separated kernel, the noise part of the sky correlation, or "
                "the autocovariance kernel when the field-separated estimator "
                "rejected the sky"
            ),
            "target": (
                "with use_target the pixels of the target enter the measured route, "
                "which is then a witness while another route votes"
            ),
            "absent": (
                "with no route that applies and no declaration, the source variance "
                "is absent when, at the brightest pixel of the target, max(m, 0) / "
                "g_min < absent_share s**2 under the lower bound g_min given"
            ),
            "measured": (
                "fourth differences along x and y over sqrt(Q_h) from the noise "
                "kernel; windows of isolated sources, binned by the mean of the "
                "smoothed image, the abscissa the mean of the observed image, the "
                "weights read through a median filter of weight_filter_pixels; a "
                "first pass at the hint decides the applicability and gives a raw "
                "gain, with which a second pass selects again and gives the gain; "
                "compact structure on the scale of the PSF, where |e| > "
                "max(compact_sigmas sd_e, compact_floor M) on either side, e the "
                "difference of the Gaussians of compact_inner_sigma and "
                "compact_outer_sigma pixels applied to the residual of the "
                "smoothing, M the smoothed image and sd_e the noise of e at the raw "
                "gain, grown by isolation_fwhm FWHM, leaves its windows out of the "
                "second pass and of the count of the applicability, the same in "
                "every replicate of the bootstrap; "
                "clipped variances; a line through the origin anchored by the sky "
                "windows and fitted with reweighted least squares; the gain "
                "corrected for the bias of a parametric bootstrap drawn at it; it "
                "votes only within voting_sigma, with the sixth differences on the "
                "windows of the second pass within structure_sigmas sigma of the "
                "sixth and no quadratic term beyond quadratic_z"
            ),
            "sky_level": (
                "B / (s**2 - D) from a sky level that passes the guard, a witness "
                "that never votes and bounds the gain from below, its sigma from "
                "the standard error of s alone"
            ),
            "fixed_input": FIXED_INPUT,
        },
    }


def _describe(route: GainRoute) -> str:
    """Return one line on a route for a message."""
    if not route.applicable:
        return f"- {route.name}: does not apply. {route.reason}"

    role = "votes." if route.voting else route.reason.rstrip()

    if not role.endswith("."):
        role += "."

    return (
        f"- {route.name}: g = {route.value:.6g}, sigma of ln g {route.sigma:.3g}; "
        f"{role} Inputs: {json.dumps(dict(route.inputs), sort_keys=True)}."
    )


def _unsettled(
    decision: GainDecision,
    routes: Sequence[GainRoute],
    absent: Mapping[str, Any] | None,
) -> str:
    """Return the message of a stage that cannot give the gain."""
    if absent is not None and absent["state"] == "present":
        opening = (
            "No route to the effective gain applies, and the source variance is "
            f"present: at the brightest pixel of the target, {absent['peak']:.6g} "
            f"over the lower bound {absent['bound']:.6g} of the gain is "
            f"{absent['ratio']:.3g} s**2, not below {ABSENT_SHARE:g} s**2."
        )
    elif absent is not None:
        opening = (
            "No route to the effective gain applies, and there is no lower bound of "
            "the gain to tell whether the source variance is negligible."
        )
    else:
        opening = {
            "stop": "The routes that vote disagree.",
            "inconclusive": (
                "The routes that vote neither agree within 10 per cent nor disagree "
                "beyond three sigma."
            ),
            "veto": "A witness vetoes the gain of the routes that vote.",
            "declaration_required": "No route votes.",
        }[decision.state]

    lines = [opening, "The routes:"]
    lines.extend(_describe(route) for route in routes)
    lines.extend(decision.warnings)
    remedy = (
        'Declare the gain, with the reason: declaration={"route": "<name>", '
        '"reason": "<why>"} for a route that applies, or declaration={"gain": '
        '<value in the units of the image>, "reason": "<why>"}'
    )

    if absent is not None and absent["state"] == "declaration_required":
        remedy += (
            ', or give gain_lower_bound={"value": <g_min>, "reason": "<how>"} to '
            "test whether the source variance is absent"
        )

    lines.append(remedy + ".")

    return "\n".join(lines)


def _target_peak(
    image: NDArray[np.float64],
    labels: NDArray[Any],
    excluded: NDArray[np.bool_],
    target: int,
) -> float:
    """Return the brightest pixel of the target that is not excluded."""
    support = (labels == target) & ~excluded & np.isfinite(image)

    if not np.any(support):
        raise ValueError(
            "The target segment holds no pixel with data, not excluded, in the "
            "square of the sky: the source variance cannot be checked. Declare the "
            "gain."
        )

    return float(np.max(image[support]))


def _stage_kernel(noise: Noise) -> tuple[NDArray[np.float64], str]:
    """Return the kernel of the noise product that the stage uses, and its
    estimator: the first of :data:`_NOISE_KERNEL_ORDER` that the noise stage
    accepted."""
    kernels = noise.kernels

    if not isinstance(kernels, Mapping) or any(
        name not in kernels for name in ESTIMATORS
    ):
        raise ValueError(
            "The noise product must give the kernel of each estimator, "
            f"{' and '.join(ESTIMATORS)}, None for one that rejected the sky: run "
            "measure_noise again."
        )

    for estimator in _NOISE_KERNEL_ORDER:
        if kernels[estimator] is not None:
            return _checked_kernel(kernels[estimator]), estimator

    raise ValueError(
        "The noise product holds no kernel: both estimators rejected the sky. Run "
        "measure_noise again on this sky."
    )


def _without_sky_veto(route: GainRoute) -> GainRoute:
    """Return a witness of a sky level that never stops a gain, for a coadd."""
    if not route.applicable:
        return route

    return dataclasses.replace(
        route, veto="none", reason=f"{route.reason.rstrip()} {_COADD_SKY_LEVEL}"
    )


def _finite_positive(value: Any) -> bool:
    """Return whether ``value`` is a positive finite real number."""
    return (
        not isinstance(value, bool)
        and isinstance(value, Real)
        and math.isfinite(value)
        and value > 0.0
    )


def _source_correlation(
    noise: Noise, routes: Sequence[GainRoute]
) -> dict[str, Any] | None:
    """Return the sum of the kernel of the fit over the resampling factor of
    the drizzle route, when one is given, with why it is recorded; None
    without a drizzle route."""
    drizzle = next((route for route in routes if route.name == "drizzle"), None)

    if drizzle is None:
        return None

    factor = drizzle.inputs.get("resampling_factor")
    resampling = factor.get("value") if isinstance(factor, Mapping) else None
    record: dict[str, Any] = {
        "what": (
            "The noise of the sources carries the correlation of the drizzle, whose "
            "sum is its resampling factor, while the kernel of the likelihood is "
            "the correlation of the sky: the ratio of the two sums is recorded "
            "only."
        ),
        "kernel_estimator": noise.estimator,
        "kernel_sum": None,
        "resampling_factor": None,
        "ratio": None,
        "reason": "",
    }

    if not _finite_positive(noise.kernel_sum):
        record["reason"] = "the noise product gives no positive finite kernel sum"

        return record

    record["kernel_sum"] = float(noise.kernel_sum)

    if not _finite_positive(resampling):
        record["reason"] = "the drizzle route records no resampling factor"

        return record

    record["resampling_factor"] = float(resampling)
    record["ratio"] = float(noise.kernel_sum) / float(resampling)

    return record


def measure_gain(
    opened: OpenedObservation,
    cutout: Cutout,
    excluded: ExcludedPixels,
    sky: Sky,
    noise: Noise,
    *,
    declaration: Mapping[str, Any] | None = None,
    routes: Sequence[GainRoute] = (),
    use_target: bool = False,
    weight: ArrayLike | None = None,
    gain_lower_bound: Mapping[str, Any] | None = None,
    psf_fwhm: Mapping[str, Any] | None = None,
    seed: int = GAIN_SEED,
    bootstrap: int = MEASURED_BOOTSTRAP,
) -> Gain:
    """Find the effective gain of the image, as the gain stage.

    1. The inputs are checked first: the products of the same opening and
       cutout, the noise product of the same sky and its kernel, the routes
       given, the declaration, the lower bound and the declared FWHM.
    2. The kernel of the noise is the field-separated kernel of the noise
       product, the noise part of the sky correlation, or its autocovariance
       kernel when the field-separated estimator rejected the sky; the
       record gives its estimator and its digest, and the identity of the
       noise product enters the identity of the gain.
    3. The measured route works on the square of the sky, where the sky
       stage measured ``s`` and the level and the noise stage the kernel: the
       pixels of the opening there, less the sky level, with the sources of
       the cutout stage and the excluded pixels. Unless ``use_target``, the
       target segment is taken out of the sources and, grown by
       :data:`ISOLATION_FWHM` FWHM of the PSF, added to the excluded pixels,
       so that no pixel near the target enters. With ``use_target``, the
       declaration that the pixels of the target may enter, the target stays
       a source, and the route is a witness while another route votes,
       applying with a sigma within :data:`VOTING_SIGMA`. The FWHM of the
       PSF is ``psf_fwhm`` when declared, else that of the header; without
       either the route does not apply.
    4. The hint of the measured route is the value of the first route that
       applies, in the order of :data:`ROUTE_RANKING`, among the routes
       given and the measured sky; else the lower bound of the gain; else
       none, and the route does not apply.
    5. The routes given, the witness of the measured sky level (through
       :func:`baymorph.core.effective_gain.resolve_effective_gain`, which
       applies only when the level passes its guard) and the measured route
       are compared by :func:`decide_gain`. The witnesses of a sky level are
       lower bounds of the gain; when a route named ``"coadd"`` is given
       they never stop a gain, since on a coadd of exposures with unequal
       skies and inverse-variance weights the gain from a sky level is not
       even a bound.
    6. In the states ``agree``, ``unconfirmed`` and ``declared`` the product
       holds the gain. With no route that applies and no declaration,
       :func:`source_variance_absent` checks the brightest pixel of the
       target that is not excluded, under the lower bound given; ``absent``
       gives a product without a gain. Otherwise the stage stops with every
       route's number, inputs and sigma, and the remedy.

    When a route named ``"drizzle"`` is given, the record holds the sum of
    the kernel of the fit over the resampling factor of the route, recorded
    only: the noise of the sources carries the correlation of the drizzle,
    the kernel that of the sky. The durations of the steps are the
    attribute ``seconds`` of the product, outside its record and its
    identity.

    The gain is a fixed input of the noise model of the likelihood: never
    fitted, its uncertainty not propagated.

    Parameters
    ----------
    opened : OpenedObservation
        The product of the opening.
    cutout : Cutout
        The product of the cutout stage on the same pixels.
    excluded : ExcludedPixels
        The excluded pixels of the same opening and cutout.
    sky : Sky
        The sky of the same cutout and excluded pixels.
    noise : Noise
        The product of the noise stage on the same sky.
    declaration : mapping, optional
        ``{"route": name, "reason": text}`` or ``{"gain": value, "reason":
        text}``, applied in every state (:func:`decide_gain`).
    routes : sequence of GainRoute, default=()
        The routes of the products that a script computed
        (:mod:`baymorph.preparation.gain_routes`), with distinct names; never
        ``"measured"`` or ``"measured_sky"``, which the stage computes.
    use_target : bool, default=False
        Whether the pixels of the target may enter the measured route.
    weight : array-like, optional
        A weight map of the shape of the pixels of the opening.
    gain_lower_bound : mapping, optional
        ``{"value": g_min, "reason": text}``, a lower bound of the gain in the
        units of the image and how it was obtained: the hint of the measured
        route when no other route applies, and the bound of
        :func:`source_variance_absent`.
    psf_fwhm : mapping, optional
        ``{"pixels": value, "reason": text}``, the FWHM of the PSF in pixels
        and where it comes from, used instead of the FWHM of the header, as
        for a drizzled HST tile, whose header records none.
    seed : int, default=GAIN_SEED
        The seed of the bootstrap of the measured route.
    bootstrap : int, default=MEASURED_BOOTSTRAP
        The replicates of that bootstrap.

    Returns
    -------
    Gain
        The gain, its route and state, every route, the comparison, the
        identity and the record.

    Raises
    ------
    TypeError
        If an input is not the product of its stage, a route is not a
        GainRoute, or the declaration is not a mapping.
    ValueError
        If the products were made on different pixels, cutouts or skies, the
        noise product holds no valid kernel or its identity is not a digest,
        a route name, the declaration, the bound, the declared FWHM, the
        weight map, the seed or the replicates are not valid, or the routes
        do not give the gain: they disagree, are inconclusive, a witness
        vetoes, none votes, or none applies and the source variance is
        present or has no bound.
    """
    started = time.perf_counter()

    for value, kind, name in (
        (opened, OpenedObservation, "the OpenedObservation of the opening stage"),
        (cutout, Cutout, "the Cutout of the cutout stage"),
        (excluded, ExcludedPixels, "the ExcludedPixels of excluded_pixels"),
        (sky, Sky, "the Sky of measure_sky"),
        (noise, Noise, "the Noise of measure_noise"),
    ):
        if not isinstance(value, kind):
            raise TypeError(f"measure_gain takes {name}, not {type(value).__name__}.")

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

    if sky.cutout_identity != cutout.identity or sky.excluded_identity != (
        excluded.identity
    ):
        raise ValueError(
            "The sky was measured on another cutout or other excluded pixels: run "
            "measure_sky on this cutout and these excluded pixels."
        )

    if noise.sky_identity != sky.identity:
        raise ValueError(
            "The noise product was measured on another sky: run measure_noise on "
            "this sky."
        )

    if not is_digest(noise.identity):
        raise ValueError(
            "The identity of the noise product must be a SHA-256 digest; got "
            f"{noise.identity!r}: give the Noise of measure_noise."
        )

    kernel, estimator = _stage_kernel(noise)
    given = tuple(sorted(_checked_routes(routes, reserved=COMPUTED_ROUTES), key=_rank))
    declared = _checked_declaration(declaration)
    bound = _checked_bound(gain_lower_bound)
    declared_fwhm = _checked_fwhm(psf_fwhm)

    if not isinstance(use_target, bool):
        raise TypeError(f"use_target must be True or False; got {use_target!r}.")

    seed = _checked_seed(seed)
    replicates = _checked_bootstrap(bootstrap)
    weights = None

    if weight is not None:
        weights = _checked_image(weight, "weight")

        if weights.shape != opened.pixels.shape:
            raise ValueError(
                f"weight has the shape {weights.shape}, the pixels of the opening "
                f"{opened.pixels.shape}."
            )

    box = sky.box.slices
    image = np.asarray(opened.pixels[box], dtype=float) - sky.level
    labels = np.asarray(cutout.detection.labels[box])
    left_out = np.asarray(excluded.pixels[box], dtype=bool)
    target = int(cutout.selection.label)
    header_psf = psf_fwhm_in_pixels(opened)

    if declared_fwhm is None:
        fwhm = header_psf["pixels"]
        psf_record = {"pixels": fwhm, "from": "header", "why": header_psf["why"]}
    else:
        fwhm = declared_fwhm["pixels"]
        psf_record = {
            "pixels": fwhm,
            "from": "declared",
            "reason": declared_fwhm["reason"],
            "header": {"pixels": header_psf["pixels"], "why": header_psf["why"]},
        }

    sky_route = _measured_sky_route(sky, kernel)
    compared = given

    if any(route.name == "coadd" for route in given):
        sky_route = _without_sky_veto(sky_route)
        compared = tuple(
            _without_sky_veto(route) if route.name in SKY_LEVEL_ROUTES else route
            for route in given
        )

    hint = None
    hint_source = None

    for route in sorted((*compared, sky_route), key=_rank):
        if route.applicable:
            hint, hint_source = route.value, route.name
            break

    if hint is None and bound is not None:
        hint, hint_source = bound["value"], "gain_lower_bound"

    sources = labels.astype(np.int64)
    route_excluded = left_out

    if not use_target:
        sources[sources == target] = 0

        if fwhm is not None:
            route_excluded = left_out | grown(labels == target, ISOLATION_FWHM * fwhm)

    measured_started = time.perf_counter()
    measured = measured_gain(
        image,
        sky_scale=sky.scale,
        noise_kernel=kernel,
        sources=sources,
        excluded=route_excluded,
        fwhm=fwhm,
        weight=None if weights is None else weights[box],
        g_hint=hint,
        seed=seed,
        bootstrap=replicates,
    )
    measured_seconds = time.perf_counter() - measured_started
    others = any(_can_vote(route) for route in (*compared, sky_route))

    if use_target and measured.applicable and others:
        why = (
            "The pixels of the target enter the measured route by declaration, so "
            "it is a witness while another route votes."
        )
        measured = dataclasses.replace(
            measured,
            voting=False,
            reason=why if measured.voting else f"{measured.reason} {why}",
        )

    every = tuple(sorted((*compared, sky_route, measured), key=_rank))
    decision = decide_gain(every, declaration=declared)
    absent = None

    if decision.state in SETTLED_STATES:
        state = decision.state
        value, sigma, route_name = decision.value, decision.sigma, decision.route
    elif declared is None and not any(route.applicable for route in every):
        absent = source_variance_absent(
            _target_peak(image, labels, left_out, target),
            sky_scale=sky.scale,
            gain_lower_bound=None if bound is None else bound["value"],
        )

        if absent["state"] != "absent":
            raise ValueError(_unsettled(decision, every, absent))

        state = "absent"
        value = sigma = route_name = None
    else:
        raise ValueError(_unsettled(decision, every, None))

    warnings = list(decision.warnings)

    for route in every:
        if route.applicable:
            warnings.extend(route.notes)

    if absent is not None:
        warnings.append(
            f"The source variance is absent: at the brightest pixel of the target it "
            f"is {absent['ratio']:.3g} times the sky variance under the lower bound "
            f"{absent['bound']:.6g} of the gain, below {ABSENT_SHARE:g}."
        )

    settings = {
        "declaration": declared,
        "use_target": use_target,
        "seed": seed,
        "bootstrap": replicates,
        "gain_lower_bound": bound,
        "psf_fwhm": declared_fwhm,
        "routes": [route.record() for route in given],
        "noise_kernel": {"estimator": estimator, "sha256": array_sha256(kernel)},
        "weight": None if weights is None else array_sha256(weights),
        "rule": rule(),
    }
    identity = stage_identity(
        stage=GAIN_STAGE,
        version=GAIN_VERSION,
        settings=settings,
        upstream={
            "cutout": cutout.identity,
            "excluded_pixels": excluded.identity,
            "sky": sky.identity,
            "noise": noise.identity,
        },
    )
    record = {
        "stage": GAIN_STAGE,
        "version": GAIN_VERSION,
        "settings": settings,
        "state": state,
        "value": value,
        "sigma": sigma,
        "route": route_name,
        "routes": [route.record() for route in every],
        "decision": decision.record(),
        "absent": absent,
        "hint": {"value": hint, "from": hint_source},
        "domain": {
            "box": sky.box.as_dict(),
            "frame": "pixels of the working region",
            "sky_level": float(sky.level),
            "sky_scale": float(sky.scale),
            "psf_fwhm": psf_record,
            "target_label": target,
            "use_target": use_target,
            "target_exclusion_radius": (
                None if use_target or fwhm is None else ISOLATION_FWHM * fwhm
            ),
        },
        "source_correlation": _source_correlation(noise, given),
        "fixed_input": FIXED_INPUT,
        "warnings": list(warnings),
        "cutout_identity": cutout.identity,
        "excluded_identity": excluded.identity,
        "sky_identity": sky.identity,
        "noise_identity": noise.identity,
        "identity": identity,
    }
    seconds = {
        "measured_route": measured_seconds,
        "stage": time.perf_counter() - started,
    }

    return Gain(
        value=value,
        state=state,
        route=route_name,
        sigma=sigma,
        routes=every,
        decision=decision,
        absent=None if absent is None else MappingProxyType(absent),
        sky_scale=float(sky.scale),
        sky_identity=sky.identity,
        noise_identity=noise.identity,
        identity=identity,
        warnings=tuple(warnings),
        record=MappingProxyType(record),
        seconds=MappingProxyType(seconds),
    )


__all__ = [
    "ABSENT_SHARE",
    "AGREEMENT_RATIO",
    "AGREEMENT_Z",
    "BINS",
    "BIN_FLOOR",
    "CLIP_KEPT_VARIANCE",
    "CLIP_MAX_ITERATIONS",
    "CLIP_SIGMA",
    "COMPACT_FLOOR",
    "COMPACT_INNER_SIGMA",
    "COMPACT_OUTER_SIGMA",
    "COMPACT_SIGMAS",
    "COMPUTED_ROUTES",
    "DECISION_STATES",
    "DECLARATION_SIGMA",
    "DISAGREEMENT_SIGMA",
    "FIT_MAX_ITERATIONS",
    "FIT_TOLERANCE",
    "FIXED_INPUT",
    "FOURTH_DIFFERENCE",
    "GAIN_SEED",
    "GAIN_STAGE",
    "GAIN_STATES",
    "GAIN_VERSION",
    "GRADIENT_SHARE",
    "ISOLATION_FWHM",
    "MEASURED_BOOTSTRAP",
    "MINIMUM_BINS",
    "MINIMUM_BIN_WINDOWS",
    "MINIMUM_BOOTSTRAP",
    "MINIMUM_SKY_WINDOWS",
    "MINIMUM_SOURCE_PIXELS",
    "QUADRATIC_Z",
    "SDSS_FRAME_DOCUMENTATION",
    "SETTLED_STATES",
    "SIXTH_DIFFERENCE",
    "SKY_LEVEL_ROUTES",
    "SMOOTHING_SIGMA",
    "STRUCTURE_SIGMAS",
    "VETO_SIGMA",
    "WEIGHT_FILTER_PIXELS",
    "WEIGHT_TOLERANCE",
    "ClippedVariance",
    "Gain",
    "GainDecision",
    "VarianceSlope",
    "clipped_variance",
    "decide_gain",
    "difference_factor",
    "filtered_windows",
    "fit_variance_slope",
    "measure_gain",
    "measured_gain",
    "rule",
    "sky_level_gain",
    "source_variance_absent",
]
