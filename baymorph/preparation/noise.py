"""The noise of the preparation: the sky correlation and its Vecchia order.

The noise model of the likelihood is a Gaussian whose covariance is
``C = S R S``: ``S`` is diagonal, from the sky scale of the sky stage and the
source part of the model, and ``R`` is the stationary correlation of the sky,
with unit diagonal, which the fit evaluates through a Vecchia factorization.
The noise stage fixes ``R`` and the order of that factorization for one
image, after the sky stage and the fitting mask. This module holds the stage
and the estimators it is built on, each on arrays:

- :func:`calibrate_both_estimators`, the two estimators of the sky
  correlation of :mod:`baymorph.core.correlated_noise` on one sky region: the
  autocovariance estimator, whose kernel keeps the correlation of the sky up
  to lag 8, and the field-separated estimator, which first subtracts a
  large-scale field fitted to the correlation beyond the kernel;
- :func:`region_at_growth`, the noise region of the cutout stage with the
  segments grown by another number of pixels;
- :func:`short_lag_sum`, :func:`stability_change` and
  :func:`stability_state`, the stability check: the sum of the sky
  correlation over the lags up to 2 on three nested sky regions, judged
  against its null;
- :func:`plateau_statistic` and :func:`plateau_test`, the plateau test: the
  mean sky correlation at the lags 9 to 16, beyond the kernel, judged against
  its null;
- :func:`rank_p_value`, the Monte Carlo rank p-value by which both tests
  judge the data against their nulls;
- :func:`simulation_side`, :func:`kernel_amplitude`,
  :func:`exponential_amplitude` and :func:`stationary_replicas`, the
  stationary Gaussian skies of the nulls, simulated by circulant embedding;
- :func:`choose_kernel`, the kernel that the fit uses;
- :func:`block_bootstrap`, a cross-check of the uncertainty of the kernel
  sum;
- :func:`order_templates`, :func:`order_factors` and
  :func:`choose_vecchia_order`, the order of the Vecchia factorization.

A sky region is a boolean array whose ``True`` marks the pixels of the
region, as in :mod:`baymorph.preparation.sky`; a mask of the fit is a boolean
array whose ``True`` marks the pixels excluded. Every position is in pixels of
the array the functions receive, ``x`` along the columns; the centre of the
pixel ``[j, i]`` is ``(i, j)``.

:func:`measure_noise` is the stage. Its numbers are fixed inputs of the
likelihood: never fitted, and their uncertainty is not propagated. When it
chooses the field-separated kernel, the widths of the large-scale sky field
are mandatory for a fit of the image.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import fft2, irfft2, next_fast_len, rfft2
from scipy.signal import fftconvolve
from scipy.sparse import csr_matrix
from scipy.special import gammaincinv

from baymorph.core.correlated_noise import (
    CORRELATION_MAX_LAG,
    CorrelatedGaussianNoiseCalibration,
    calibrate_correlated_gaussian_noise,
    masked_sky_correlation,
)
from baymorph.likelihood.vecchia_gaussian import (
    VecchiaFactorization,
    build_vecchia_factorization,
)
from baymorph.pipeline.vecchia_factorization import PRODUCTION_VECCHIA_NEIGHBORS
from baymorph.preparation.cutout import MASK_GROWTH_PIXELS, Cutout, noise_region
from baymorph.preparation.identity import stage_identity
from baymorph.preparation.masks import ExcludedPixels, FittingMask
from baymorph.preparation.opening import OpenedObservation, remedy_for_more_image
from baymorph.preparation.profile import Ellipse, grown
from baymorph.preparation.sky import Sky
from baymorph.preparation.store import StageProduct

NOISE_STAGE = "noise"
"""Name of the stage in the product store."""

NOISE_VERSION = 2
"""Version of the rules of the stage; raising it changes every identity."""

KERNEL_REPLICAS = 199
"""Default number of simulated skies of each null, with and without the
large-scale field: a choice. The data then rank among 200 values, and the
rank tests of the stability check and of the plateau test reject exactly
:data:`NULL_SIZE` of the ranks under their null hypothesis: 10 of the 200,
the 5 at each end for the two-sided test and the 10 at the top for the
one-sided one. The standard deviation of the kernel sum over the replicas is
then known to about 5 per cent, ``1 / sqrt(2 (n - 1))`` for Gaussian
values."""

MINIMUM_REPLICAS = 39
"""Fewest simulated skies of each null that the stage accepts. With ``n``
replicas the smallest two-sided rank p-value is ``2 / (n + 1)``, which
exceeds :data:`NULL_SIZE` below 39 replicas: the stability check could then
never find the data outside its null. At 39 the two-sided test rejects the
2 most extreme of the 40 ranks and the one-sided test the 2 at the top, each
exactly 5 per cent of them."""

STABILITY_GROWTHS = (10.0, 20.0, 40.0)
"""Growths, in pixels, of the segments of the three nested sky regions of the
stability check: a choice, half, once and twice the growth of the sky stage,
:data:`~baymorph.preparation.cutout.MASK_GROWTH_PIXELS`."""

STABILITY_LAG = 2
"""Largest lag, along each axis, of the sum of the stability check: the sum
runs over the 25 lags with ``|dx|, |dy| <= 2``. A choice: on a stationary sky
of 23 000 pixels this sum changes between nested regions with a standard
deviation of a few per cent, while the sum to lag 8 changes by about 16 per
cent (computed on simulated skies)."""

STABILITY_TOLERANCE = 0.10
"""Largest relative change of the sum of the stability check between the
growth of the sky stage and the largest growth for the check to pass: a
choice."""

NULL_SIZE = 0.05
"""Size of the Monte Carlo rank tests, two-sided for the stability check and
one-sided for the plateau test: a test rejects when the p-value of
:func:`rank_p_value` is at most this size, a choice. Under the null
hypothesis the data and the ``n`` replicas are exchangeable, so for a
statistic without ties the rank of the data among the ``n + 1`` values is
uniform, and the size of a test is exactly the share of the ranks that it
rejects. With ``alpha`` this size, that share is
``2 floor(alpha (n + 1) / 2) / (n + 1)`` for the two-sided test and
``floor(alpha (n + 1)) / (n + 1)`` for the one-sided one: at most ``alpha``,
and equal to it when ``alpha (n + 1) / 2`` is an integer, as at
:data:`KERNEL_REPLICAS` and :data:`MINIMUM_REPLICAS`."""

NULL_RANGE = (2.5, 97.5)
"""Percentiles of the null of the stability check that its record gives, a
central range of 95 per cent: descriptive only, since the check is judged by
its rank test."""

PLATEAU_LAGS = (9, 16)
"""Smallest and largest of the larger lag component, ``max(|dx|, |dy|)``, of
the 800 lags of the plateau test: the lags beyond the kernel of the
autocovariance estimator, up to the lag of its truncation diagnostic, as in
:mod:`baymorph.core.correlated_noise`."""

PLATEAU_PERCENTILE = 95.0
"""Percentile of the null of the plateau test that its record gives:
descriptive only, since the test is judged by its one-sided rank test."""

RANK_ALTERNATIVES = ("two_sided", "greater")
"""The alternatives of :func:`rank_p_value`: a statistic of the data far from
its null on either side, as for the stability check, or above it, as for the
plateau test."""

BLOCK_SIDE = 64
"""Side, in pixels, of the non-overlapping blocks of the block bootstrap of
the kernel sum, a cross-check of its uncertainty: a choice."""

BLOCK_RESAMPLES = 200
"""Number of resamples of the block bootstrap: a choice."""

BLOCK_MINIMUM_PIXELS = 200
"""Fewest pixels of the sky region that a block of the block bootstrap must
hold to enter it: a choice, which keeps out the blocks at the edges of the
region whose few pairs would only add scatter."""

VECCHIA_ORDERS = (24, 48, 64, 96)
"""Orders of the Vecchia factorization that the stage tries, in this order;
the first that passes is chosen. The fit path of this version builds the
factorization with
:data:`~baymorph.pipeline.vecchia_factorization.PRODUCTION_VECCHIA_NEIGHBORS`
neighbours, 24: when the order chosen is higher, the stage warns and its
record says so."""

VECCHIA_TOLERANCE = 1.05
"""Bound on the calibration factors of an order on the kernel, on both sides:
every factor must lie within ``[1 / VECCHIA_TOLERANCE, VECCHIA_TOLERANCE]``.
A factor is the ratio of the true standard deviation of the
maximum-likelihood amplitude of a template to the width that the factorized
likelihood reports. A choice: at 1.05, where the true width is 5 per cent
larger than the reported one, a reported 68.3 per cent interval covers 65.9
per cent and a 95 per cent interval 93.8 per cent; at 1 / 1.05, where the
reported width is 5 per cent larger than the true one, they cover 70.6 and
96.0 per cent (computed for a Gaussian). The replica kernels of an order take
the upper bound alone; :data:`ORDER_SHARE` says why."""

ORDER_REPLICAS = 20
"""Default number of simulated kernels on which an order must also pass: the
kernels of the first replicas of the null with the field."""

ORDER_SHARE = 0.9
"""Smallest share of the accepted simulated kernels on which an order must
pass, its largest factor at most :data:`VECCHIA_TOLERANCE`: a choice. The
simulated kernels take the upper bound alone. They are estimates of the
kernel on simulated skies of the same region, and their estimation noise can
push a factor below the lower bound, ``1 / VECCHIA_TOLERANCE``. Such a factor
only makes the reported widths too wide, the safe side, and it comes from the
noise of the estimates, not from the image, so it does not count against the
order."""

ORDER_ACCEPTED_SHARE = 0.5
"""Smallest share of the simulated kernels of an order that must be accepted
kernels, returned by their estimator and accepted by the factorization, for
the order to be judged on them: a choice. The share of :data:`ORDER_SHARE`
is taken over the accepted kernels only; the others are counted apart."""

ORDER_DOMAIN_SIDE = 128
"""Side, in pixels, of the window of the fitting mask about the target pixel
on which the orders are tried: a choice, which keeps the exact correlation of
the factors cheap."""

TEMPLATE_GAUSSIAN_SIGMAS = (8.0, 16.0, 32.0)
"""Widths, in pixels, of the circular Gaussian templates of the factors."""

TEMPLATE_SERSIC_PROFILES = ((1.0, 20.0), (1.0, 60.0), (4.0, 20.0), (4.0, 60.0))
"""Index ``n`` and effective radius ``R_e``, in pixels, of the circular
Sérsic templates of the factors."""

TEMPLATE_DERIVATIVE_PROFILE = (4.0, 20.0)
"""Index and effective radius of the Sérsic profile whose derivatives with
respect to ``R_e`` and to ``n`` are templates of the factors."""

TEMPLATE_DERIVATIVE_STEP = 1.0e-3
"""Relative step of the centred differences of the derivative templates."""

KERNEL_SUM_SD_WARNING = 0.10
"""Share of the kernel sum above which its standard deviation over the
replicas is warned about: a choice."""

REJECTED_REPLICAS_WARNING = 0.10
"""Share above which the stage warns of the simulated skies with the field
that an estimator rejects, and of the simulated kernels of the Vecchia order
chosen that their estimator rejected or the factorization refused: a
choice."""

NOISE_SEED = 104_729
"""Default seed of the simulated skies and of the block bootstrap."""

ESTIMATORS = ("autocovariance", "field_separated")
"""The two estimators of the sky correlation, as
:func:`~baymorph.core.correlated_noise.calibrate_correlated_gaussian_noise`
names them."""

STABILITY_STATES = ("pass", "fail", "inconclusive", "not_computable")
"""The states of the stability check."""

FIXED_INPUTS = (
    "The kernel of the sky correlation and the order of its Vecchia "
    "factorization are fixed inputs of the likelihood: they are never fitted, "
    "and their uncertainty, recorded here, is not propagated into the fit."
)
"""The statement of every record of the stage."""

FIELD_WIDTHS = (
    "The fit of this image uses the field-separated kernel: the widths of the "
    "large-scale sky field are mandatory for it."
)
"""The statement of a record whose fit uses the field-separated kernel."""


# --- The two kernels ----------------------------------------------------------


def calibrate_both_estimators(
    image: ArrayLike, region: NDArray[np.bool_]
) -> tuple[dict[str, CorrelatedGaussianNoiseCalibration | None], dict[str, Any]]:
    """Calibrate the sky correlation with both estimators on one sky region.

    Each estimator of
    :func:`~baymorph.core.correlated_noise.calibrate_correlated_gaussian_noise`
    is called unchanged on the same pixels. An estimator that rejects the
    region, by a ``ValueError``, is recorded as rejected with its message, and
    the other is still calibrated.

    Parameters
    ----------
    image : array-like
        The two-dimensional image; the plane that the estimators remove
        absorbs its level.
    region : ndarray of bool
        The pixels of the sky region, ``True`` = in the region; they must be
        finite.

    Returns
    -------
    calibrations : dict
        For each name of :data:`ESTIMATORS`, its calibration, or None when it
        was rejected.
    records : dict
        JSON-serializable, for each name: ``{"status": "accepted",
        "metadata": ...}`` with the metadata of the calibration, or
        ``{"status": "rejected", "message": ...}``.

    Raises
    ------
    TypeError
        If ``region`` is not a boolean array.
    ValueError
        If the image is not two-dimensional, the region does not have its
        shape or holds a pixel that is not finite.
    """
    data, inside = _image_and_region(image, region)
    calibrations: dict[str, CorrelatedGaussianNoiseCalibration | None] = {}
    records: dict[str, Any] = {}

    for name in ESTIMATORS:
        try:
            calibration = calibrate_correlated_gaussian_noise(
                data, inside, estimator=name
            )
        except ValueError as error:
            calibrations[name] = None
            records[name] = {"status": "rejected", "message": str(error)}
        else:
            calibrations[name] = calibration
            records[name] = {
                "status": "accepted",
                "metadata": _record_value(calibration.metadata),
            }

    return calibrations, records


# --- The Monte Carlo rank tests -----------------------------------------------


def rank_p_value(statistic: float, null: ArrayLike, *, alternative: str) -> float:
    """Return the Monte Carlo rank p-value of a statistic against its null.

    With ``n`` values of the statistic on simulated skies, its null, and
    ``statistic`` its value on the data:

    - ``"greater"``, one-sided: ``(1 + #{null >= statistic}) / (n + 1)``;
    - ``"two_sided"``: ``min(1, 2 min(b, a) / (n + 1))``, with
      ``b = 1 + #{null <= statistic}`` and ``a = 1 + #{null >= statistic}``.

    The data count as one of the ``n + 1`` values, so the p-value never
    reaches zero. Under the null hypothesis the data and the replicas are
    exchangeable and, for a statistic without ties, the rank of the data among
    the ``n + 1`` values is uniform. A test that rejects when the p-value is
    at most ``alpha`` rejects a fixed set of ranks, so its size is exactly the
    share of those ranks, at most ``alpha`` (:data:`NULL_SIZE` gives that
    share for both alternatives). A value of the null equal to the statistic
    counts on both sides, which can only raise the p-value.

    Parameters
    ----------
    statistic : float
        The value of the statistic on the data.
    null : array-like
        The values of the statistic on the simulated skies, at least two,
        finite.
    alternative : str
        One of :data:`RANK_ALTERNATIVES`.

    Returns
    -------
    float
        The p-value, in ``(0, 1]``.

    Raises
    ------
    ValueError
        If the statistic is not finite, the null holds fewer than two values
        or a value that is not finite, or the alternative is not one of
        :data:`RANK_ALTERNATIVES`.
    """
    value = _finite("The statistic of a rank test", statistic)
    values = _null(null)

    if alternative not in RANK_ALTERNATIVES:
        raise ValueError(
            f"The alternative of a rank test is one of {RANK_ALTERNATIVES}; got "
            f"{alternative!r}."
        )

    above = 1 + int(np.count_nonzero(values >= value))
    replicas = int(values.size)

    if alternative == "greater":
        return above / (replicas + 1)

    below = 1 + int(np.count_nonzero(values <= value))

    return min(1.0, 2.0 * min(below, above) / (replicas + 1))


# --- The stability check ------------------------------------------------------


def region_at_growth(
    labels: ArrayLike,
    left_out: NDArray[np.bool_],
    ellipse: Ellipse,
    radius: float,
    *,
    growth: float,
) -> NDArray[np.bool_]:
    """Return the noise region of the cutout stage with the segments grown by
    ``growth`` pixels.

    The pixels at ``radius`` and beyond along the annuli of ``ellipse``,
    outside every segment of ``labels`` grown by ``growth`` pixels
    (:func:`baymorph.preparation.profile.grown`) and outside ``left_out``,
    which is not grown: the noise region of
    :func:`baymorph.preparation.cutout.noise_region`, whose
    :func:`~baymorph.preparation.cutout.source_mask` grows the segments by
    :data:`~baymorph.preparation.cutout.MASK_GROWTH_PIXELS` only.

    Parameters
    ----------
    labels : array-like of int
        A map of segments, 0 where there is no source.
    left_out : ndarray of bool
        The pixels left out without growth, ``True`` = left out: the stage
        passes the pixels without data, the exact zeros and the curated mask.
    ellipse : Ellipse
        The annuli, in pixels of the array.
    radius : float
        The radius at which the region begins, along the major axis.
    growth : float
        The growth of the segments, in pixels, at least 0.

    Returns
    -------
    ndarray of bool
        The pixels of the region, ``True`` = in the region.

    Raises
    ------
    TypeError
        If ``left_out`` is not a boolean array.
    ValueError
        If ``left_out`` does not have the shape of ``labels``, or ``growth``
        is not a finite number of at least 0.
    """
    sources = np.asarray(labels) > 0
    out = np.asarray(left_out)

    if out.dtype != bool:
        raise TypeError(
            "The pixels left out must be a boolean array, True for the pixels "
            f"left out; got dtype {out.dtype}."
        )

    if out.shape != sources.shape:
        raise ValueError(
            f"The pixels left out have the shape {out.shape}, the map of "
            f"segments {sources.shape}."
        )

    if (
        isinstance(growth, bool)
        or not isinstance(growth, Real)
        or not math.isfinite(growth)
        or growth < 0.0
    ):
        raise ValueError(
            f"The growth of the segments is a finite number of pixels of at least "
            f"0; got {growth!r}."
        )

    return noise_region(grown(sources, float(growth)) | out, ellipse, radius)


def short_lag_sum(
    image: ArrayLike, region: NDArray[np.bool_], *, lag: int = STABILITY_LAG
) -> float:
    """Return the sum of the sky correlation over the lags up to ``lag``.

    The sum, over the ``(2 lag + 1)**2`` lags with ``|dx|, |dy| <= lag``, of
    the correlation of the sky residual about a plane,
    :func:`~baymorph.core.correlated_noise.masked_sky_correlation`, lag zero
    included.

    Parameters
    ----------
    image : array-like
        The two-dimensional image.
    region : ndarray of bool
        The pixels of the sky region, ``True`` = in the region; they must be
        finite.
    lag : int, default=STABILITY_LAG
        The largest lag along each axis, a positive integer.

    Returns
    -------
    float
        The sum.

    Raises
    ------
    TypeError
        If ``region`` is not a boolean array.
    ValueError
        If the image is not two-dimensional, the region does not have its
        shape or holds a pixel that is not finite, ``lag`` is not a positive
        integer, or the correlation cannot be computed: too few pixels for a
        plane, a lag without a pixel pair, or a residual without variance.
    """
    data, inside = _image_and_region(image, region)
    reach = _positive_integer("lag", lag)
    correlation, _ = masked_sky_correlation(data, inside, max_lag=reach)

    return float(np.sum(correlation))


def stability_change(sums: Mapping[float, float]) -> tuple[float, float]:
    """Return the changes of the short-lag sum between nested sky regions.

    Parameters
    ----------
    sums : Mapping of float to float
        The sum of :func:`short_lag_sum` on each sky region, keyed by the
        growth of its segments in pixels. It holds the growth of the sky
        stage, :data:`~baymorph.preparation.cutout.MASK_GROWTH_PIXELS`, and a
        larger one.

    Returns
    -------
    change : float
        ``S(g_sky) / S(g_max) - 1``, the statistic of the stability check:
        the sum at the growth of the sky stage against the sum at the largest
        growth.
    smallest_change : float
        ``S(g_min) / S(g_max) - 1``, the same for the smallest growth; it is
        recorded and decides nothing.

    Raises
    ------
    ValueError
        If ``sums`` lacks the growth of the sky stage or a larger one, or a
        sum is not finite, or the sum at the largest growth is not positive.
    """
    values = {float(growth): float(value) for growth, value in sums.items()}
    largest = max(values, default=None)

    if MASK_GROWTH_PIXELS not in values or largest is None or (
        largest <= MASK_GROWTH_PIXELS
    ):
        raise ValueError(
            "The sums of the stability check hold the growth of the sky stage, "
            f"{MASK_GROWTH_PIXELS:g} pixels, and a larger growth; got the growths "
            f"{sorted(values)}."
        )

    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError(f"A sum of the stability check is not finite: {values}.")

    if not values[largest] > 0.0:
        raise ValueError(
            f"The short-lag sum at the largest growth, {largest:g} pixels, is "
            f"{values[largest]:.3g}: a change against it has no meaning."
        )

    reference = values[largest]

    return (
        values[MASK_GROWTH_PIXELS] / reference - 1.0,
        values[min(values)] / reference - 1.0,
    )


def stability_state(
    change: float,
    null: ArrayLike,
    *,
    tolerance: float = STABILITY_TOLERANCE,
    size: float = NULL_SIZE,
) -> str:
    """Return the state of the stability check.

    The change lies inside its null when its two-sided Monte Carlo rank
    p-value, :func:`rank_p_value`, exceeds ``size``, and outside otherwise:

    - ``"pass"`` when ``|change| <= tolerance`` and the change lies inside
      its null;
    - ``"fail"`` when ``|change| > tolerance`` and it lies outside;
    - ``"inconclusive"`` otherwise: a change beyond the tolerance that the
      null holds, or one within the tolerance that the null does not.

    Parameters
    ----------
    change : float
        The change of the data, :func:`stability_change`.
    null : array-like
        The same change on the simulated skies, at least two finite values.
        With ``n`` of them the change can lie outside only when
        ``2 / (n + 1) <= size``: from :data:`MINIMUM_REPLICAS` replicas at
        the default size.
    tolerance : float, default=STABILITY_TOLERANCE
        The largest absolute change that passes, positive.
    size : float, default=NULL_SIZE
        The size of the rank test, in (0, 1).

    Returns
    -------
    str
        ``"pass"``, ``"fail"`` or ``"inconclusive"``.

    Raises
    ------
    ValueError
        If the change is not finite, the null holds fewer than two values or
        a value that is not finite, the tolerance is not positive, or the size
        does not lie in (0, 1).
    """
    value = _finite("The change of the stability check", change)
    limit = _positive("The tolerance of the stability check", tolerance)
    level = _size("The size of the stability check", size)
    inside = rank_p_value(value, null, alternative="two_sided") > level
    small = abs(value) <= limit

    if small and inside:
        return "pass"

    if not small and not inside:
        return "fail"

    return "inconclusive"


# --- The plateau test ---------------------------------------------------------


def plateau_statistic(
    image: ArrayLike,
    region: NDArray[np.bool_],
    *,
    lags: tuple[int, int] = PLATEAU_LAGS,
) -> float:
    """Return the mean sky correlation over the lags of the plateau.

    The mean, over the lags whose larger component ``max(|dx|, |dy|)`` lies
    in ``lags``, of the correlation of the sky residual about a plane,
    :func:`~baymorph.core.correlated_noise.masked_sky_correlation`. With the
    default, the 800 lags beyond the kernel of the autocovariance estimator
    up to lag 16: the mean whose sum the calibration records as
    ``beyond_kernel_sum``.

    Parameters
    ----------
    image : array-like
        The two-dimensional image.
    region : ndarray of bool
        The pixels of the sky region, ``True`` = in the region; they must be
        finite.
    lags : tuple of int, default=PLATEAU_LAGS
        The smallest and the largest larger component, positive integers in
        increasing order.

    Returns
    -------
    float
        The mean correlation.

    Raises
    ------
    TypeError
        If ``region`` is not a boolean array.
    ValueError
        If the image is not two-dimensional, the region does not have its
        shape or holds a pixel that is not finite, ``lags`` are not two
        increasing positive integers, or the correlation cannot be computed.
    """
    data, inside = _image_and_region(image, region)
    inner, outer = _lag_range(lags)
    correlation, _ = masked_sky_correlation(data, inside, max_lag=outer)

    return float(np.mean(correlation[_ring(inner, outer)]))


def plateau_test(
    statistic: float,
    null: ArrayLike,
    *,
    size: float = NULL_SIZE,
) -> dict[str, Any]:
    """Return the plateau test of a statistic against its null.

    The plateau is significant when the one-sided Monte Carlo rank p-value of
    :func:`rank_p_value`, ``(1 + #{null >= statistic}) / (n + 1)`` with ``n``
    replicas, is at most ``size``. The :data:`PLATEAU_PERCENTILE` percentile
    of the null, that of :func:`numpy.percentile` with its default linear
    interpolation, is recorded to describe the null: it judges nothing.

    Parameters
    ----------
    statistic : float
        The statistic of the data, :func:`plateau_statistic`.
    null : array-like
        The statistic on the simulated skies without the field, at least two
        finite values.
    size : float, default=NULL_SIZE
        The size of the rank test, in (0, 1).

    Returns
    -------
    dict
        JSON-serializable: ``statistic``; ``significant``; ``p_value``;
        ``size``; ``test``, the words of the test; ``replicas``;
        ``null_mean`` and ``null_sd`` (with one degree of freedom removed);
        ``z``, ``(statistic - null_mean) / null_sd``, and ``in_null_sd``,
        ``statistic / null_sd``, both None when the null has no spread; and
        ``null_percentile``, the ``percentile`` of the null and its
        ``value``, descriptive only.

    Raises
    ------
    ValueError
        If the statistic is not finite, the null holds fewer than two values
        or a value that is not finite, or the size does not lie in (0, 1).
    """
    value = _finite("The statistic of the plateau test", statistic)
    values = _null(null)
    level = _size("The size of the plateau test", size)
    p_value = rank_p_value(value, values, alternative="greater")
    mean = float(np.mean(values))
    spread = float(np.std(values, ddof=1))

    return {
        "statistic": value,
        "significant": bool(p_value <= level),
        "p_value": p_value,
        "size": level,
        "test": "one-sided Monte Carlo rank test",
        "replicas": int(values.size),
        "null_mean": mean,
        "null_sd": spread,
        "z": (value - mean) / spread if spread > 0.0 else None,
        "in_null_sd": value / spread if spread > 0.0 else None,
        "null_percentile": {
            "percentile": PLATEAU_PERCENTILE,
            "value": float(np.percentile(values, PLATEAU_PERCENTILE)),
            "use": "descriptive only",
        },
    }


# --- The stationary skies of the nulls ---------------------------------------


def simulation_side(shape: tuple[int, int], *, reach: int | None = None) -> int:
    """Return the side of the periodic grid of the simulated skies.

    Without ``reach``: the smallest fast length of
    :func:`scipy.fft.next_fast_len` of at least twice the larger side ``n`` of
    the square, the minimal circulant embedding of a stationary correlation on
    the square. On that grid the distance along the periodic grid between two
    pixels of the square is their distance in the plane, so a correlation that
    never reaches zero, as the exponential field ``exp(-r / l)`` of the
    stage, is embedded exactly wherever no eigenvalue has to be set to zero.
    The skies of the stage carry that field and use this grid.

    With ``reach``, the half-width of a finite kernel, zero beyond ``reach``
    pixels along each axis: the smallest fast length of at least
    ``n + 2 reach``. Every lag of the square, at most ``n - 1`` along each
    axis, then lies more than ``reach`` pixels from the periodic images of the
    kernel, so the correlation of the skies on the square is the kernel
    exactly, as long as no eigenvalue has to be set to zero; none has for a
    positive-definite kernel, whose spectrum the eigenvalues sample.

    Parameters
    ----------
    shape : tuple of int
        The shape of the square, ``(ny, nx)``.
    reach : int, optional
        The half-width of a finite kernel, in pixels, a non-negative integer;
        without it the grid embeds a correlation of any reach.

    Returns
    -------
    int
        The side of the grid, in pixels.

    Raises
    ------
    ValueError
        If ``shape`` is not two positive integers, or ``reach`` is given and
        is not a non-negative integer.
    """
    height, width = _shape(shape)

    if reach is None:
        return int(next_fast_len(2 * max(height, width)))

    if isinstance(reach, bool) or not isinstance(reach, Integral) or reach < 0:
        raise ValueError(
            "The reach of a finite kernel is a non-negative integer of pixels; "
            f"got {reach!r}."
        )

    return int(next_fast_len(max(height, width) + 2 * int(reach)))


def kernel_amplitude(
    kernel: ArrayLike, side: int
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Return the amplitude of the circulant embedding of a finite kernel.

    The kernel, indexed ``[dy, dx]`` from ``-lag`` to ``lag``, is placed on a
    periodic grid of ``side`` pixels, zero beyond its lags; the eigenvalues
    of the circulant matrix are the real part of its Fourier transform. The
    amplitude is ``sqrt(max(eigenvalue, 0) / side**2)``, so that
    :func:`stationary_replicas` draws skies of that correlation; a negative
    eigenvalue is set to zero, and the record gives their share.

    Parameters
    ----------
    kernel : array-like
        A two-dimensional correlation kernel of odd sides, finite, with unit
        zero-lag correlation and symmetric under ``[dy, dx] -> [-dy, -dx]``.
    side : int
        The side of the grid, at least the larger side of the kernel.

    Returns
    -------
    amplitude : ndarray
        The amplitude on the grid, ``(side, side)``, read-only.
    record : dict
        JSON-serializable: ``side``; ``negative_share``, the share of the
        eigenvalues that were negative and set to zero; and
        ``variance_after_clipping``, the variance of the simulated skies,
        which is 1 when nothing was set to zero.

    Raises
    ------
    ValueError
        If the kernel is not a valid correlation kernel or the grid is
        smaller than the kernel.
    """
    values = _correlation_kernel(kernel)
    size = _positive_integer("The side of the grid", side)
    half_y, half_x = values.shape[0] // 2, values.shape[1] // 2

    if size < max(values.shape):
        raise ValueError(
            f"The grid of {size} pixels is smaller than the kernel of shape "
            f"{values.shape}."
        )

    grid = np.zeros((size, size))
    rows = np.arange(-half_y, half_y + 1)[:, None] % size
    columns = np.arange(-half_x, half_x + 1)[None, :] % size
    grid[rows, columns] = values

    return _circulant_amplitude(grid)


def exponential_amplitude(
    length: float, side: int
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Return the amplitude of the circulant embedding of ``exp(-r / l)``.

    The correlation ``exp(-r / length)`` of a field of unit variance, with
    ``r`` the distance on the periodic grid of ``side`` pixels, is embedded
    as in :func:`kernel_amplitude`: the amplitude is
    ``sqrt(max(eigenvalue, 0) / side**2)``, and the record gives the share of
    the negative eigenvalues set to zero, which grows with the length of the
    field against the side of the grid.

    Parameters
    ----------
    length : float
        The length ``l`` of the field, in pixels, positive.
    side : int
        The side of the grid, a positive integer.

    Returns
    -------
    amplitude : ndarray
        The amplitude on the grid, ``(side, side)``, read-only.
    record : dict
        JSON-serializable: ``side``, ``negative_share`` and
        ``variance_after_clipping``, as in :func:`kernel_amplitude`.

    Raises
    ------
    ValueError
        If ``length`` is not a positive finite number or ``side`` is not a
        positive integer.
    """
    scale = _positive("The length of the field", length)
    size = _positive_integer("The side of the grid", side)
    lag = np.minimum(np.arange(size), size - np.arange(size)).astype(float)

    return _circulant_amplitude(np.exp(-np.hypot(lag[:, None], lag[None, :]) / scale))


def stationary_replicas(
    noise_amplitude: NDArray[np.float64],
    shape: tuple[int, int],
    count: int,
    rng: np.random.Generator,
    *,
    field_amplitude: NDArray[np.float64] | None = None,
    field_variance: float = 0.0,
    noise_fraction: float = 1.0,
) -> Iterator[NDArray[np.float64]]:
    """Yield stationary Gaussian skies on a square, one at a time.

    Each sky is ``x = sqrt(noise_fraction) n + sqrt(field_variance) f``, with
    ``n`` and ``f`` independent stationary Gaussian fields of unit variance
    whose correlations are embedded in ``noise_amplitude`` and
    ``field_amplitude``; without a field amplitude, ``x = n``. A field is
    drawn by circulant embedding: the Fourier transform of complex white
    noise times the amplitude, whose real and imaginary parts are two
    independent fields with the embedded correlation (Wood & Chan 1994,
    J. Comput. Graph. Stat. 3, 409; Dietrich & Newsam 1997, SIAM J. Sci.
    Comput. 18, 1088). One complex draw thus gives two skies: the real parts
    the first, the imaginary parts the second. The skies are cut from the
    corner of the grid, ``[:ny, :nx]``. Only the draws of the current pair
    are held in memory.

    Parameters
    ----------
    noise_amplitude : ndarray
        The amplitude of the noise, from :func:`kernel_amplitude`.
    shape : tuple of int
        The shape of the square, ``(ny, nx)``, within the grid.
    count : int
        The number of skies, a positive integer.
    rng : numpy.random.Generator
        The generator of the white noise.
    field_amplitude : ndarray, optional
        The amplitude of the field, from :func:`exponential_amplitude`, on a
        grid of the same side.
    field_variance : float, default=0.0
        The variance ``v`` of the field, at least 0.
    noise_fraction : float, default=1.0
        The share of the variance left to the noise, positive.

    Yields
    ------
    ndarray
        One sky of the given shape.

    Raises
    ------
    TypeError
        If ``rng`` is not a :class:`numpy.random.Generator`.
    ValueError
        If an amplitude is not a square array, the two amplitudes differ in
        side, the shape does not fit in the grid, ``count`` is not a positive
        integer, or a variance is not valid.
    """
    noise = _amplitude_array("noise", noise_amplitude)
    side = noise.shape[0]
    height, width = _shape(shape)
    number = _positive_integer("The number of skies", count)

    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            f"The skies are drawn by a numpy.random.Generator, not "
            f"{type(rng).__name__}."
        )

    if max(height, width) > side:
        raise ValueError(
            f"The square of shape {(height, width)} does not fit in the grid of "
            f"{side} pixels."
        )

    if field_amplitude is None:
        field_values = None
    else:
        field_values = _amplitude_array("field", field_amplitude)

        if field_values.shape != noise.shape:
            raise ValueError(
                f"The amplitude of the field lies on a grid of {field_values.shape}, "
                f"that of the noise on {noise.shape}."
            )

    variance = _finite("The variance of the field", field_variance)
    fraction = _positive("The share of the variance left to the noise", noise_fraction)

    if variance < 0.0:
        raise ValueError(
            f"The variance of the field is at least 0; got {field_variance!r}."
        )

    noise_weight = math.sqrt(fraction)
    field_weight = math.sqrt(variance)
    produced = 0

    while produced < number:
        noise_draw = _complex_draw(noise, rng)
        field_draw = None if field_values is None else _complex_draw(field_values, rng)

        for part in (np.real, np.imag):
            if produced == number:
                break

            sky = noise_weight * part(noise_draw)[:height, :width]

            if field_draw is not None:
                sky = sky + field_weight * part(field_draw)[:height, :width]

            produced += 1

            yield np.ascontiguousarray(sky, dtype=float)


# --- The kernel that the fit uses ---------------------------------------------


def choose_kernel(
    stability: str,
    plateau_significant: bool,
    calibrations: Mapping[str, Mapping[str, Any]],
    *,
    remedy: str = "",
) -> tuple[str, tuple[str, ...]]:
    """Return the estimator whose kernel the fit uses, and the trigger.

    The field-separated kernel when the stability check does not pass, its
    state ``"fail"``, ``"inconclusive"`` or ``"not_computable"``, or when the
    plateau test is significant; the trigger names the cause,
    ``("stability",)``, ``("plateau",)`` or ``("stability", "plateau")``.
    The autocovariance kernel otherwise, with the trigger ``()``. A kernel
    that the rule needs and that its estimator rejected stops the stage.

    Parameters
    ----------
    stability : str
        The state of the stability check, one of :data:`STABILITY_STATES`.
    plateau_significant : bool
        Whether the plateau test is significant.
    calibrations : Mapping
        The records of :func:`calibrate_both_estimators`, keyed by the names
        of :data:`ESTIMATORS`.
    remedy : str, default=""
        What to do when the kernel needed was rejected, added to the message.

    Returns
    -------
    estimator : str
        ``"field_separated"`` or ``"autocovariance"``.
    trigger : tuple of str
        The causes of the field-separated kernel, empty for the
        autocovariance kernel.

    Raises
    ------
    ValueError
        If the state is not one of :data:`STABILITY_STATES`, a record is
        missing, or the estimator of the kernel needed was rejected: the
        message names the trigger, the messages of both estimators and the
        remedy.
    """
    if stability not in STABILITY_STATES:
        raise ValueError(
            f"The state of the stability check is one of {STABILITY_STATES}; got "
            f"{stability!r}."
        )

    if not isinstance(plateau_significant, (bool, np.bool_)):
        raise ValueError(
            "Whether the plateau test is significant is a boolean; got "
            f"{plateau_significant!r}."
        )

    missing = [name for name in ESTIMATORS if name not in calibrations]

    if missing:
        raise ValueError(f"The records of the estimators {missing} are missing.")

    trigger = tuple(
        cause
        for cause, fired in (
            ("stability", stability != "pass"),
            ("plateau", bool(plateau_significant)),
        )
        if fired
    )
    estimator = "field_separated" if trigger else "autocovariance"

    if calibrations[estimator].get("status") == "accepted":
        return estimator, trigger

    def rejection(name: str) -> str:
        """Return the message of a rejected estimator, ending with a period."""
        message = str(calibrations[name].get("message", "no message recorded"))
        message = message.strip()

        return message if message.endswith(".") else f"{message}."

    other = "autocovariance" if trigger else "field_separated"
    other_outcome = (
        "accepted its kernel"
        if calibrations[other].get("status") == "accepted"
        else f"rejected it too: {rejection(other)}"
    )

    if trigger:
        causes = _causes(trigger, stability)
        message = (
            f"{causes[0].upper()}{causes[1:]} (trigger: {', '.join(trigger)}), so "
            "the fit needs the field-separated kernel of the sky correlation, and "
            "the field-separated estimator rejected the sky region: "
            f"{rejection(estimator)} The autocovariance estimator {other_outcome}"
            + ("." if other_outcome == "accepted its kernel" else "")
        )
    else:
        message = (
            "The stability check passes and the plateau test is not significant "
            "(trigger: none), so the fit needs the autocovariance kernel of the "
            "sky correlation, and the autocovariance estimator rejected the sky "
            f"region: {rejection(estimator)} The field-separated estimator "
            f"{other_outcome}"
            + ("." if other_outcome == "accepted its kernel" else "")
            + " The fit uses the field-separated kernel only when the stability "
            "check does not pass or the plateau test is significant."
        )

    if remedy:
        message = f"{message} {remedy}"

    raise ValueError(message)


# --- The block bootstrap ------------------------------------------------------


def block_bootstrap(
    image: ArrayLike,
    region: NDArray[np.bool_],
    rng: np.random.Generator,
    *,
    side: int = BLOCK_SIDE,
    resamples: int = BLOCK_RESAMPLES,
    minimum_pixels: int = BLOCK_MINIMUM_PIXELS,
) -> dict[str, Any]:
    """Return the block-bootstrap standard deviation of the kernel sum.

    A cross-check of the uncertainty of the kernel sum of the autocovariance
    estimator. One plane is fitted by least squares to the pixels of the
    region and removed. The square is cut into non-overlapping blocks of
    ``side`` pixels, from its first row and column; a block whose part of the
    region holds fewer than ``minimum_pixels`` pixels is left out. In each
    block the products of the residual and the pair counts are summed at
    every lag up to :data:`~baymorph.core.correlated_noise.CORRELATION_MAX_LAG`
    along each axis, by zero-padded Fourier transforms, so that the pairs
    that cross the edge of a block are left out. A set of blocks gives the
    pooled correlation, the summed products over the summed pairs divided by
    their value at lag zero, and its kernel sum. The blocks are resampled
    with replacement ``resamples`` times; a resample with a lag that holds no
    pair is skipped and counted. Block bootstraps underestimate the scatter
    of a correlation estimate when the blocks are few or correlated with
    each other, so the stage only records the result beside the simulated
    standard deviation.

    Parameters
    ----------
    image : array-like
        The two-dimensional image.
    region : ndarray of bool
        The pixels of the sky region, ``True`` = in the region; they must be
        finite.
    rng : numpy.random.Generator
        The generator of the resamples.
    side : int, default=BLOCK_SIDE
        The side of the blocks, a positive integer.
    resamples : int, default=BLOCK_RESAMPLES
        The number of resamples, a positive integer.
    minimum_pixels : int, default=BLOCK_MINIMUM_PIXELS
        The fewest pixels of the region in a block, a positive integer.

    Returns
    -------
    dict
        JSON-serializable: ``computed``; ``blocks``, the blocks used;
        ``block_side``, ``minimum_pixels`` and ``resamples``; with at least
        two blocks, ``kernel_sum``, the pooled kernel sum of all the blocks,
        ``sd``, the standard deviation of the kernel sum over the resamples
        (with one degree of freedom removed), and ``skipped_resamples``;
        otherwise ``reason``.

    Raises
    ------
    TypeError
        If ``region`` is not a boolean array or ``rng`` is not a
        :class:`numpy.random.Generator`.
    ValueError
        If the image is not two-dimensional, the region does not have its
        shape, holds a pixel that is not finite or does not determine a
        plane, or a setting is not a positive integer.
    """
    data, inside = _image_and_region(image, region)
    block = _positive_integer("The side of the blocks", side)
    number = _positive_integer("The number of resamples", resamples)
    fewest = _positive_integer("The fewest pixels of a block", minimum_pixels)

    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            f"The resamples are drawn by a numpy.random.Generator, not "
            f"{type(rng).__name__}."
        )

    residual = _plane_residual(data, inside)
    reach = CORRELATION_MAX_LAG
    padded = int(next_fast_len(block + reach + 1, real=True))
    lags = np.r_[padded - reach:padded, 0:reach + 1]
    products = []
    pairs = []

    for top in range(0, data.shape[0], block):
        for left in range(0, data.shape[1], block):
            part = inside[top:top + block, left:left + block]

            if np.count_nonzero(part) < fewest:
                continue

            values = residual[top:top + block, left:left + block]
            spectrum = rfft2(values, s=(padded, padded))
            counts = rfft2(part.astype(float), s=(padded, padded))
            power = irfft2(np.abs(spectrum) ** 2, s=(padded, padded))
            overlap = irfft2(np.abs(counts) ** 2, s=(padded, padded))
            products.append(power[np.ix_(lags, lags)])
            pairs.append(np.rint(overlap[np.ix_(lags, lags)]))

    record: dict[str, Any] = {
        "blocks": len(products),
        "block_side": block,
        "minimum_pixels": fewest,
        "resamples": number,
    }

    if len(products) < 2:
        return {
            **record,
            "computed": False,
            "reason": (
                f"{len(products)} blocks of {block} pixels hold at least {fewest} "
                "pixels of the sky region; a bootstrap needs two"
            ),
        }

    summed = np.asarray(products)
    counted = np.asarray(pairs)

    def pooled(weights: NDArray[np.float64]) -> float | None:
        """Return the pooled kernel sum of blocks weighted by ``weights``."""
        total = np.tensordot(weights, counted, axes=1)

        if np.any(total <= 0.0):
            return None

        correlation = np.tensordot(weights, summed, axes=1) / total

        return float(np.sum(correlation / correlation[reach, reach]))

    blocks = summed.shape[0]
    everything = pooled(np.ones(blocks))
    values = []
    skipped = 0

    for _ in range(number):
        chosen = rng.integers(0, blocks, blocks)
        value = pooled(np.bincount(chosen, minlength=blocks).astype(float))

        if value is None:
            skipped += 1
        else:
            values.append(value)

    spread = float(np.std(values, ddof=1)) if len(values) >= 2 else None

    return {
        **record,
        "computed": spread is not None,
        "kernel_sum": everything,
        "sd": spread,
        "skipped_resamples": skipped,
    }


# --- The Vecchia order --------------------------------------------------------


def order_templates(
    shape: tuple[int, int], x0: float, y0: float
) -> dict[str, NDArray[np.float64]]:
    """Return the templates whose amplitudes calibrate a Vecchia order.

    Every template is centred on ``(x0, y0)`` and evaluated at the pixel
    centres: a constant; circular Gaussians of the widths
    :data:`TEMPLATE_GAUSSIAN_SIGMAS`; the circular Sérsic profiles
    ``exp(-b_n ((r / R_e)**(1 / n) - 1))`` of
    :data:`TEMPLATE_SERSIC_PROFILES`, with ``b_n`` from
    ``gammaincinv(2 n, 0.5)``, so that ``R_e`` holds half of the light; and
    the derivatives of the profile of :data:`TEMPLATE_DERIVATIVE_PROFILE`
    with respect to ``R_e`` and to ``n``, by centred differences of relative
    step :data:`TEMPLATE_DERIVATIVE_STEP`.

    Parameters
    ----------
    shape : tuple of int
        The shape of the array, ``(ny, nx)``.
    x0, y0 : float
        The centre, in pixels of the array.

    Returns
    -------
    dict
        The templates by name, each of the given shape, in a fixed order.

    Raises
    ------
    ValueError
        If ``shape`` is not two positive integers or the centre is not
        finite.
    """
    height, width = _shape(shape)
    centre_x = _finite("x0", x0)
    centre_y = _finite("y0", y0)
    rows, columns = np.indices((height, width), dtype=float)
    radius = np.hypot(columns - centre_x, rows - centre_y)
    templates = {"constant": np.ones((height, width))}

    for sigma in TEMPLATE_GAUSSIAN_SIGMAS:
        templates[f"gaussian_sigma{sigma:g}"] = np.exp(-0.5 * (radius / sigma) ** 2)

    for index, effective in TEMPLATE_SERSIC_PROFILES:
        templates[f"sersic_n{index:g}_re{effective:g}"] = _sersic(
            radius, index, effective
        )

    index, effective = TEMPLATE_DERIVATIVE_PROFILE
    step = TEMPLATE_DERIVATIVE_STEP
    name = f"sersic_n{index:g}_re{effective:g}"
    templates[f"d_{name}_d_re"] = (
        _sersic(radius, index, effective * (1.0 + step))
        - _sersic(radius, index, effective * (1.0 - step))
    ) / (2.0 * effective * step)
    templates[f"d_{name}_d_n"] = (
        _sersic(radius, index * (1.0 + step), effective)
        - _sersic(radius, index * (1.0 - step), effective)
    ) / (2.0 * index * step)

    return templates


def order_factors(
    mask: NDArray[np.bool_],
    kernel: ArrayLike,
    templates: Mapping[str, ArrayLike],
    *,
    max_neighbors: int,
) -> tuple[dict[str, float], VecchiaFactorization]:
    """Return the calibration factors of one Vecchia order on one mask.

    The factorization is
    :func:`~baymorph.likelihood.vecchia_gaussian.build_vecchia_factorization`
    called unchanged. With ``W`` the sparse matrix of its weights over the
    valid pixels in row-major order, ``T = I - W`` and ``D`` its conditional
    variances, the precision of the factorized likelihood is
    ``Q = T^T D^-1 T``. For a template ``t`` on the valid pixels, the
    maximum-likelihood amplitude of ``t`` under ``Q`` has the reported
    variance ``1 / (t^T Q t)``, and its true variance under the exact
    correlation ``R`` is ``u^T R u / (t^T Q t)**2`` with ``u = Q t``. The
    factor is the ratio of the two standard deviations,
    ``f = sqrt(u^T R u / t^T Q t)``, the exact sandwich. ``R u`` is ``u``
    placed on the mask, zero on the excluded pixels, convolved with the
    kernel by Fourier transforms and read on the valid pixels: it does not
    depend on the factorization.

    The factors are computed for the templates under ``R`` alone. The
    covariance of the likelihood is ``S R S``, so the template that matters
    for the amplitude of a model ``t`` is ``t / sigma_pix``, the model divided
    by the marginal standard deviation of each pixel. Where the source adds
    variance that template is flatter than ``t``: where the source dominates
    the variance, a Gaussian of width ``sigma`` becomes a Gaussian of width
    ``sigma sqrt(2)``. The broad templates of the set, the constant, the
    widest Gaussian and the profiles at the larger radius, are there to reach
    the scales on which the factorization errs most. Their largest factor is a
    lower bound of the largest factor over all templates, ``sqrt`` of the
    largest eigenvalue of ``Q R``, and not a bound on the factor of
    ``t / sigma_pix``; neither of the two is computed.

    Parameters
    ----------
    mask : ndarray of bool
        The mask of the domain, ``True`` = excluded, with at least one valid
        pixel.
    kernel : array-like
        The correlation kernel, with exactly unit zero-lag correlation and
        bitwise symmetric, as the factorization requires.
    templates : Mapping of str to array-like
        The templates by name, each of the shape of the mask, finite and not
        zero on every valid pixel.
    max_neighbors : int
        The order of the factorization.

    Returns
    -------
    factors : dict
        The factor of each template, by name.
    factorization : VecchiaFactorization
        The factorization.

    Raises
    ------
    TypeError
        If ``mask`` is not a boolean array.
    ValueError
        If the mask is not two-dimensional or has no valid pixel, a template
        does not have its shape, is not finite or is zero on every valid
        pixel, or the factorization refuses the kernel or the order.
    """
    window = np.asarray(mask)

    if window.dtype != bool:
        raise TypeError(
            f"The mask of the domain must be a boolean array, True = excluded; got "
            f"dtype {window.dtype}."
        )

    if window.ndim != 2:
        raise ValueError("The mask of the domain must be two-dimensional.")

    if not np.any(~window):
        raise ValueError("The mask of the domain has no valid pixel.")

    factorization = build_vecchia_factorization(
        window, kernel, max_neighbors=max_neighbors
    )
    size = factorization.n_valid_pixels
    weights = csr_matrix(
        (
            factorization.weights,
            factorization.neighbor_indices,
            factorization.neighbor_indptr,
        ),
        shape=(size, size),
    )
    transposed = weights.T.tocsr()
    variances = factorization.conditional_variances
    valid = ~window
    values_of_kernel = np.asarray(kernel, dtype=float)
    factors = {}

    for name, template in templates.items():
        values = np.asarray(template, dtype=float)

        if values.shape != window.shape:
            raise ValueError(
                f"The template {name!r} has the shape {values.shape}, the mask "
                f"{window.shape}."
            )

        on_valid = values[valid]

        if not np.all(np.isfinite(on_valid)):
            raise ValueError(f"The template {name!r} is not finite on the domain.")

        innovation = on_valid - weights @ on_valid
        scaled = innovation / variances
        precision = float(np.dot(innovation, scaled))

        if not precision > 0.0:
            raise ValueError(
                f"The template {name!r} is zero on every valid pixel of the domain."
            )

        response = scaled - transposed @ scaled
        placed = np.zeros(window.shape)
        placed[valid] = response
        correlated = fftconvolve(placed, values_of_kernel, mode="same")[valid]
        factors[name] = math.sqrt(float(np.dot(response, correlated)) / precision)

    return factors, factorization


def choose_vecchia_order(
    mask: NDArray[np.bool_],
    kernel: ArrayLike,
    templates: Mapping[str, ArrayLike],
    replica_kernels: Sequence[ArrayLike | None],
    *,
    orders: Sequence[int] = VECCHIA_ORDERS,
    tolerance: float = VECCHIA_TOLERANCE,
    share: float = ORDER_SHARE,
) -> tuple[int, dict[str, Any], dict[str, float]]:
    """Return the first Vecchia order that passes on a kernel and its replicas.

    For each order in turn, the factors of :func:`order_factors` on the
    kernel. The kernel passes when every factor lies within
    ``[1 / tolerance, tolerance]``, both bounds included: a factor above the
    upper bound means that the fit reports widths narrower than the true ones,
    and one below the lower bound widths wider than them. Only when the kernel
    passes are the same factors computed on each replica kernel, which passes
    on the upper bound alone, its largest factor at most ``tolerance``: its
    smallest factor is recorded and judges nothing, as :data:`ORDER_SHARE`
    explains. A replica kernel that its estimator rejected, given as None, or
    that the factorization refuses is not an accepted kernel: it is counted
    apart, and the share of the order is the share of the accepted kernels
    that pass. At least :data:`ORDER_ACCEPTED_SHARE` of the replica kernels
    must be accepted kernels for an order to be judged on them. The order is
    the first whose kernel passes and whose share is at least ``share``.

    Parameters
    ----------
    mask : ndarray of bool
        The mask of the domain, ``True`` = excluded.
    kernel : array-like
        The correlation kernel of the fit.
    templates : Mapping of str to array-like
        The templates, :func:`order_templates`.
    replica_kernels : sequence of array-like or None
        The kernels of the same estimator on simulated skies, at least one.
    orders : sequence of int, default=VECCHIA_ORDERS
        The orders to try, in this order.
    tolerance : float, default=VECCHIA_TOLERANCE
        The bound of the factors, at least 1: on the kernel every factor must
        lie within ``[1 / tolerance, tolerance]``, and on a replica kernel the
        largest must be at most ``tolerance``.
    share : float, default=ORDER_SHARE
        The smallest share of the accepted replica kernels on which the order
        must pass, in (0, 1].

    Returns
    -------
    order : int
        The order chosen.
    record : dict
        JSON-serializable: by order, the factor of each template, the
        smallest, ``smallest``, and the largest, ``largest``, whether the
        kernel passes, and, when the replica kernels were tried, their
        smallest factors, ``replica_smallest``, and their largest,
        ``replica_largest`` (None for a kernel not accepted), the share over
        the accepted kernels, the counts of the accepted, passing, rejected
        and refused kernels, the positions in ``replica_kernels`` of the
        rejected and of the refused ones and the first messages of the
        refusals; the order chosen; the smallest share of accepted kernels;
        and the fingerprints of the factorization of the order chosen on the
        kernel.
    seconds : dict
        The seconds of the factorization of the kernel and of the replica
        kernels at each order tried.

    Raises
    ------
    ValueError
        If no replica kernel is given, a setting is not valid, fewer than
        :data:`ORDER_ACCEPTED_SHARE` of the replica kernels are accepted at
        an order whose kernel passes (the message names the rejected and the
        refused kernels), or no order passes: the message gives every factor
        by order and template, the side on which the kernel fails, and the
        shares computed.
    """
    replicas = list(replica_kernels)

    if not replicas:
        raise ValueError("The order needs at least one replica kernel.")

    limit = _positive("The tolerance of the factors", tolerance)
    fraction = _positive("The share of the replica kernels", share)

    if limit < 1.0:
        raise ValueError(
            "The tolerance of the factors bounds them on both sides, within "
            f"[1 / tolerance, tolerance], so it must be at least 1; got "
            f"{tolerance!r}."
        )

    if fraction > 1.0:
        raise ValueError(
            f"The share of the replica kernels lies in (0, 1]; got {share!r}."
        )

    lower = 1.0 / limit
    tried: dict[str, Any] = {}
    seconds: dict[str, float] = {}
    chosen = None
    fingerprint: dict[str, Any] = {}

    for order in orders:
        start = time.perf_counter()
        factors, factorization = order_factors(
            mask, kernel, templates, max_neighbors=order
        )
        seconds[f"build_{order}"] = time.perf_counter() - start
        smallest = min(factors.values())
        largest = max(factors.values())
        passes = lower <= smallest and largest <= limit
        entry: dict[str, Any] = {
            "factors": factors,
            "smallest": smallest,
            "largest": largest,
            "passes": passes,
            "replica_share": None,
        }

        if passes:
            start = time.perf_counter()
            passed = 0
            rejected: list[int] = []
            refused: list[int] = []
            refusals: list[str] = []
            replica_smallest: list[float | None] = []
            replica_largest: list[float | None] = []

            for position, replica in enumerate(replicas):
                if replica is None:
                    rejected.append(position)
                    replica_smallest.append(None)
                    replica_largest.append(None)
                    continue

                try:
                    replica_factors, _ = order_factors(
                        mask, replica, templates, max_neighbors=order
                    )
                except ValueError as error:
                    refused.append(position)
                    replica_smallest.append(None)
                    replica_largest.append(None)

                    if len(refusals) < 3:
                        refusals.append(str(error))

                    continue

                # A replica kernel passes on the upper bound alone; its
                # smallest factor is recorded only (ORDER_SHARE).
                biggest = max(replica_factors.values())
                replica_smallest.append(min(replica_factors.values()))
                replica_largest.append(biggest)
                passed += int(biggest <= limit)

            seconds[f"replicas_{order}"] = time.perf_counter() - start
            accepted = len(replicas) - len(rejected) - len(refused)

            if accepted < ORDER_ACCEPTED_SHARE * len(replicas):
                raise ValueError(
                    f"At the Vecchia order {order} the accepted replica kernels are "
                    f"{accepted} of {len(replicas)}, below the "
                    f"{ORDER_ACCEPTED_SHARE:.0%} on which an order is judged: the "
                    f"estimator rejected {_positions(rejected)}, and the "
                    f"factorization refused {_positions(refused)}"
                    + (f" ({refusals[0].rstrip('.')})" if refusals else "")
                    + ". The replica kernels are counted from 0 in the order of "
                    "the simulated skies; the order cannot be judged on them."
                )

            entry.update(
                {
                    "replica_share": passed / accepted,
                    "replica_smallest": replica_smallest,
                    "replica_largest": replica_largest,
                    "replicas": len(replicas),
                    "replicas_accepted": accepted,
                    "replicas_passed": passed,
                    "replicas_rejected": len(rejected),
                    "replicas_refused": len(refused),
                    "rejected_replicas": rejected,
                    "refused_replicas": refused,
                    "refusal_messages": refusals,
                }
            )

        tried[str(order)] = entry

        if entry["replica_share"] is not None and entry["replica_share"] >= fraction:
            chosen = int(order)
            fingerprint = {
                "valid_pixels": factorization.n_valid_pixels,
                "unique_patterns": factorization.n_unique_patterns,
                "correlation_logdet": factorization.correlation_logdet,
                "correlation_kernel_sha256": factorization.correlation_kernel_sha256,
                "valid_mask_sha256": factorization.valid_mask_sha256,
            }
            break

    if chosen is None:
        lines = []

        for order, entry in tried.items():
            factors = ", ".join(
                f"{name} {value:.4f}" for name, value in entry["factors"].items()
            )

            if entry["passes"]:
                kernel_text = "the kernel passes"
            else:
                sides = []

                if not entry["largest"] <= limit:
                    sides.append(f"above {limit:g}")

                if not lower <= entry["smallest"]:
                    sides.append(f"below 1/{limit:g}")

                kernel_text = "the kernel has factors " + " and ".join(sides)

            share_text = (
                "not tried"
                if entry["replica_share"] is None
                else f"{entry['replica_share']:.2f}"
            )
            lines.append(
                f"order {order}: {factors}; {kernel_text}; share of the accepted "
                f"replica kernels {share_text}"
            )

        raise ValueError(
            "No Vecchia order passes: an order passes when every calibration "
            f"factor of the templates on the kernel lies within [1/{limit:g}, "
            f"{limit:g}], and the largest factor of at least {fraction:.0%} of "
            f"its accepted replica kernels is at most {limit:g}. "
            + "; ".join(lines)
            + f". A factor above {limit:g} means that the fit would report widths "
            f"narrower than the true ones, and a factor below 1/{limit:g} that it "
            "would report them wider: the fit cannot report honest widths with "
            "the orders tried."
        )

    return (
        chosen,
        _record_value(
            {
                "orders": tried,
                "chosen": chosen,
                "tolerance": limit,
                "share": fraction,
                "accepted_share": ORDER_ACCEPTED_SHARE,
                "factorization": fingerprint,
            }
        ),
        seconds,
    )


# --- The stage ------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Noise:
    """The product of the noise stage.

    Parameters
    ----------
    kernel : ndarray
        The correlation kernel that the fit uses, indexed ``[dy, dx]`` from
        ``-8`` to ``8``, with unit zero-lag correlation; read-only.
    estimator : str
        The estimator of that kernel, ``"autocovariance"`` or
        ``"field_separated"``.
    trigger : tuple of str
        Why the field-separated kernel is used: ``("stability",)``,
        ``("plateau",)`` or ``("stability", "plateau")``; empty with the
        autocovariance kernel.
    field_widths_mandatory : bool
        Whether the widths of the large-scale sky field are mandatory for a
        fit of the image: True with the field-separated kernel.
    kernels : Mapping
        The kernel of each estimator, or None when it was rejected;
        read-only.
    kernel_sum : float
        The sum of the kernel that the fit uses.
    kernel_sum_sd : float
        Its standard deviation over the simulated skies with the field.
    stability : Mapping
        The stability check: its state, its statistics and its null.
    plateau : Mapping
        The plateau test: its statistic, its significance and its null.
    vecchia_order : int
        The order of the Vecchia factorization chosen.
    vecchia_factor : float
        The largest calibration factor of the templates at that order, on
        the kernel that the fit uses.
    vecchia_replica_share : float
        The share of the accepted replica kernels on which that order passes.
    sky_scale : float
        The sky scale of the sky stage, the ``S`` of ``C = S R S`` on the
        sky.
    sky_identity : str
        Identity of the sky whose region was read.
    mask_identity : str
        Identity of the fitting mask whose window was read.
    identity : str
        Identity of the product.
    warnings : tuple of str
        What the stage records and shows.
    record : Mapping
        What the stage measured and decided, JSON-serializable.
    seconds : Mapping of str to float
        The durations of the steps of the stage, in seconds, read-only. They
        lie outside the record, the product and the identity, so that the same
        inputs give the same record and the same bytes in the store; empty
        when not measured.
    """

    kernel: NDArray[np.float64] = field(repr=False)
    estimator: str
    trigger: tuple[str, ...]
    field_widths_mandatory: bool
    kernels: Mapping[str, NDArray[np.float64] | None] = field(repr=False)
    kernel_sum: float
    kernel_sum_sd: float
    stability: Mapping[str, Any] = field(repr=False)
    plateau: Mapping[str, Any] = field(repr=False)
    vecchia_order: int
    vecchia_factor: float
    vecchia_replica_share: float
    sky_scale: float
    sky_identity: str
    mask_identity: str
    identity: str
    warnings: tuple[str, ...]
    record: Mapping[str, Any] = field(repr=False)
    seconds: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType({}), repr=False, compare=False
    )

    def product(self) -> StageProduct:
        """Return the product of the stage, for the product store.

        The arrays are the kernel that the fit uses, ``kernel``, and the
        kernel of each estimator that accepted the sky region,
        ``kernel_autocovariance`` and ``kernel_field_separated``. The record
        is :attr:`record`; the durations of :attr:`seconds` are not part of
        the product.
        """
        arrays = {"kernel": self.kernel}

        for name in ESTIMATORS:
            kernel = self.kernels.get(name)

            if kernel is not None:
                arrays[f"kernel_{name}"] = kernel

        return StageProduct(
            stage=NOISE_STAGE,
            version=NOISE_VERSION,
            identity=self.identity,
            record=dict(self.record),
            arrays=arrays,
        )


def rule() -> dict[str, Any]:
    """Return the rules of the noise stage, as its identity and record hold them.

    Returns
    -------
    dict
        JSON-serializable: the constants of the module that the stage
        applies, and the words of the rules of the ``kernels``, the
        ``stability`` check, the ``plateau`` test, the ``choice`` of the
        kernel, the ``replicas``, the ``uncertainty`` of the kernel sum, the
        ``cross_check``, the ``model_checks`` and the ``order``.
    """
    return {
        "minimum_replicas": MINIMUM_REPLICAS,
        "null_size": NULL_SIZE,
        "stability_growths": list(STABILITY_GROWTHS),
        "sky_stage_growth": MASK_GROWTH_PIXELS,
        "stability_lag": STABILITY_LAG,
        "stability_tolerance": STABILITY_TOLERANCE,
        "null_range": list(NULL_RANGE),
        "plateau_lags": list(PLATEAU_LAGS),
        "plateau_percentile": PLATEAU_PERCENTILE,
        "block_side": BLOCK_SIDE,
        "block_resamples": BLOCK_RESAMPLES,
        "block_minimum_pixels": BLOCK_MINIMUM_PIXELS,
        "vecchia_orders": list(VECCHIA_ORDERS),
        "vecchia_tolerance": VECCHIA_TOLERANCE,
        "order_share": ORDER_SHARE,
        "order_accepted_share": ORDER_ACCEPTED_SHARE,
        "fit_path_neighbors": PRODUCTION_VECCHIA_NEIGHBORS,
        "order_domain_side": ORDER_DOMAIN_SIDE,
        "template_gaussian_sigmas": list(TEMPLATE_GAUSSIAN_SIGMAS),
        "template_sersic_profiles": [list(pair) for pair in TEMPLATE_SERSIC_PROFILES],
        "template_derivative_profile": list(TEMPLATE_DERIVATIVE_PROFILE),
        "template_derivative_step": TEMPLATE_DERIVATIVE_STEP,
        "kernel_sum_sd_warning": KERNEL_SUM_SD_WARNING,
        "rejected_replicas_warning": REJECTED_REPLICAS_WARNING,
        "kernels": (
            "both estimators of the sky correlation, autocovariance and "
            "field_separated, on the final sky region of the sky stage within its "
            "square, on the raw pixels"
        ),
        "stability": (
            "the sum of the sky correlation over the lags |dx|, |dy| <= "
            "stability_lag on the sky regions whose segments are grown by each of "
            "stability_growths; the change of the sum at the growth of the sky "
            "stage against the largest growth lies inside its null when its "
            "two-sided Monte Carlo rank p-value exceeds null_size; the check "
            "passes when the change is at most stability_tolerance and lies "
            "inside its null, fails when neither holds, and is inconclusive "
            "otherwise; inconclusive and not computable count as a failed check; "
            "the null_range percentiles of the null are recorded as a description"
        ),
        "plateau": (
            "the mean sky correlation over the lags whose larger component lies "
            "in plateau_lags, on the sky region; significant when its one-sided "
            "Monte Carlo rank p-value against its null is at most null_size; the "
            "plateau_percentile percentile of the null is recorded as a "
            "description"
        ),
        "choice": (
            "the field-separated kernel when the stability check does not pass or "
            "the plateau test is significant, the autocovariance kernel otherwise; "
            "a kernel needed and rejected stops the stage"
        ),
        "replicas": (
            "stationary Gaussian skies on the square, by circulant embedding on a "
            "periodic grid of at least twice its larger side: the null of the "
            "stability check holds the noise kernel and the large-scale field of "
            "the field-separated estimator, without its offset; the null of the "
            "plateau test holds the noise kernel only; the noise kernel is the "
            "field-separated kernel when it was accepted, the autocovariance "
            "kernel otherwise"
        ),
        "uncertainty": (
            "the standard deviation of the kernel sum of the estimator used over "
            "the skies of the null of the stability check"
        ),
        "cross_check": (
            "a bootstrap of non-overlapping blocks of the kernel sum of the "
            "autocovariance estimator, recorded only"
        ),
        "model_checks": (
            "recorded only, they judge nothing: the kernel sum of the "
            "autocovariance estimator and the plateau statistic of the data, as "
            "its calibration records them, placed among the same on the skies of "
            "the null of the stability check by their two-sided rank p-values "
            "and z; and the mean kernel sum of the field-separated estimator over "
            "those skies less the sum of the noise kernel that simulated them"
        ),
        "order": (
            "the first of vecchia_orders whose calibration factors over the "
            "templates all lie within [1 / vecchia_tolerance, vecchia_tolerance] "
            "on the kernel used, on the window of order_domain_side pixels of the "
            "fitting mask about the target pixel, and whose largest factor is at "
            "most vecchia_tolerance, the upper bound alone, on at least "
            "order_share of the accepted kernels of the same estimator on the "
            "first skies of the null of the stability check, those that the "
            "estimator returned and the factorization accepted, which must be at "
            "least order_accepted_share of them; the smallest factors of those "
            "kernels are recorded only; the fit path of this version builds the "
            "factorization with fit_path_neighbors neighbours, and an order "
            "chosen above it is warned about"
        ),
    }


def measure_noise(
    opened: OpenedObservation,
    cutout: Cutout,
    excluded: ExcludedPixels,
    sky: Sky,
    mask: FittingMask,
    *,
    replicas: int = KERNEL_REPLICAS,
    order_replicas: int = ORDER_REPLICAS,
    seed: int = NOISE_SEED,
) -> Noise:
    """Measure the sky correlation and the Vecchia order, as the noise stage.

    The data are the raw pixels of the square of the sky,
    ``opened.pixels[sky.box.slices]``, and the sky region is the final region
    of the sky stage on that square.

    1. Both estimators of the sky correlation calibrate the region
       (:func:`calibrate_both_estimators`). One that rejects it is recorded;
       when both reject it, the stage stops at once.
    2. The stability check. The sky region is rebuilt with the segments grown
       by each of :data:`STABILITY_GROWTHS` pixels instead of the growth of
       the sky stage (:func:`region_at_growth`), less the excluded pixels, on
       the square, less the negative outliers and the spikes of the sky
       stage; the region at the growth of the sky stage must be the region of
       the sky, else the products do not belong together. The pixels of the
       region at the smallest growth that the region of the sky stage leaves
       out were never searched for negative outliers or spikes, which is why
       its change is only recorded. The statistic is the change of
       :func:`short_lag_sum` between the growth of the sky stage and the
       largest (:func:`stability_change`), judged by
       :func:`stability_state`, with the tolerance and a two-sided Monte Carlo
       rank test, against the same change on the skies with the field; a
       region whose correlation cannot be computed makes the state
       ``"not_computable"``.
    3. The plateau test: :func:`plateau_statistic` on the sky region, judged
       by :func:`plateau_test`, a one-sided Monte Carlo rank test, against the
       same on the skies without the field.
    4. The simulated skies (:func:`stationary_replicas`), ``replicas`` with
       the field and ``replicas`` without, on the square: the noise kernel is
       the field-separated kernel when it was accepted, the autocovariance
       kernel otherwise; the field is that of the field-separated
       estimator, of variance ``field_amplitude``, length ``field_length`` and
       noise share ``noise_fraction`` from its metadata, its offset, an
       artefact of the removal of the plane, not simulated. When the
       field-separated estimator was rejected, the skies with the field hold
       the noise alone and the record says that the field is unknown. Each
       sky with the field is calibrated by both estimators, whose kernel
       sums give the uncertainty of the kernel sum, and its short-lag sums on
       the three regions give the null of the stability check; each sky
       without the field gives the null of the plateau test. The generator
       ``numpy.random.default_rng(seed)`` spawns one child for the skies with
       the field, one for those without, and one for the block bootstrap.
    5. The kernel (:func:`choose_kernel`): the field-separated kernel when the
       stability check does not pass or the plateau test is significant, the
       widths of the large-scale sky field then mandatory for a fit of the
       image; the autocovariance kernel otherwise.
    6. The uncertainty of the kernel sum: its standard deviation over the
       skies with the field, with one degree of freedom removed, for the
       estimator used; :func:`block_bootstrap` is recorded as a cross-check.
       Two checks of the model of the simulated skies are recorded too, and
       judge nothing: the kernel sum of the autocovariance estimator and the
       plateau statistic of the data, both as the calibration of the data
       records them, placed among the same on the skies with the field by
       their two-sided rank p-values and z; and the mean kernel sum of the
       field-separated estimator over those skies less the sum of the noise
       kernel that simulated them, its bias under its own model.
    7. The Vecchia order (:func:`choose_vecchia_order`) on the window of
       :data:`ORDER_DOMAIN_SIDE` pixels of the fitting mask about the target
       pixel, clipped to the cutout, with :data:`ORDER_DOMAIN_SIDE` ``// 2``
       pixels before the target pixel along each axis, and the templates of
       :func:`order_templates` centred on the target position; the replica
       kernels are the kernels of the estimator used on the first
       ``order_replicas`` skies with the field. The order chosen is the first
       whose factors on the kernel all lie within
       ``[1 / VECCHIA_TOLERANCE, VECCHIA_TOLERANCE]`` and whose largest factor
       is at most :data:`VECCHIA_TOLERANCE` on at least :data:`ORDER_SHARE` of
       the accepted replica kernels, which take the upper bound alone. The fit
       path of this version builds the factorization with
       :data:`~baymorph.pipeline.vecchia_factorization.PRODUCTION_VECCHIA_NEIGHBORS`
       neighbours: an order chosen above it is warned about, with the largest
       factor found there.

    The record holds both calibrations, the stability check and the plateau
    test with their nulls, the simulated skies, the uncertainty of the kernel
    sum and its cross-check, the checks of the model of the simulated skies,
    the kernel used and its trigger, the orders tried, the identities, the
    warnings and the statement that the numbers are fixed inputs of the
    likelihood. The durations of the steps are the attribute ``seconds`` of
    the product, outside its record and its identity.

    Parameters
    ----------
    opened : OpenedObservation
        The product of the opening.
    cutout : Cutout
        The product of the cutout stage on the same pixels.
    excluded : ExcludedPixels
        The excluded pixels of the same opening and cutout.
    sky : Sky
        The product of the sky stage on the same cutout and excluded pixels.
    mask : FittingMask
        The fitting mask of the same cutout, excluded pixels and sky.
    replicas : int, default=KERNEL_REPLICAS
        The number of simulated skies of each null, at least
        :data:`MINIMUM_REPLICAS`.
    order_replicas : int, default=ORDER_REPLICAS
        The number of replica kernels of the order, in ``[1, replicas]``.
    seed : int, default=NOISE_SEED
        The seed of the simulated skies and of the block bootstrap, a
        non-negative integer.

    Returns
    -------
    Noise
        The kernels, the kernel used and its trigger, the uncertainty of its
        sum, the stability check, the plateau test, the Vecchia order, the
        identity and the record.

    Raises
    ------
    TypeError
        If an input is not the product of its stage.
    ValueError
        If the products do not belong together, a setting is not valid, both
        estimators reject the sky region, the kernel needed was rejected,
        fewer than two simulated skies give a kernel of the estimator used,
        the window of the order has no valid pixel, too few replica kernels
        of the order are accepted, or no Vecchia order passes.
    """
    started = time.perf_counter()
    _check_products(opened, cutout, excluded, sky, mask)
    count = _replica_count(replicas)
    kept = _order_replica_count(order_replicas, count)
    seed_value = _seed(seed)
    box_image = np.asarray(opened.pixels[sky.box.slices], dtype=float)
    region = np.asarray(sky.region)

    if region.dtype != bool or region.shape != box_image.shape:
        raise ValueError(
            f"The sky region has the shape {region.shape} and dtype {region.dtype}, "
            f"the square of the sky {box_image.shape}: run measure_sky again."
        )

    regions = _stability_regions(opened, cutout, excluded, sky)
    window, window_record, templates = _order_domain(cutout, mask)
    seconds: dict[str, float] = {}

    # 1. The two kernels.
    start = time.perf_counter()
    calibrations, calibration_records = calibrate_both_estimators(box_image, region)
    seconds["calibrations"] = time.perf_counter() - start

    if all(calibrations[name] is None for name in ESTIMATORS):
        raise ValueError(
            "Both estimators of the sky correlation rejected the sky region, so no "
            "kernel is left to fit or to simulate. The autocovariance estimator: "
            f"{calibration_records['autocovariance']['message']} The "
            "field-separated estimator: "
            f"{calibration_records['field_separated']['message']} "
            + remedy_for_more_image(opened)
        )

    # 2. and 3. The statistics of the data.
    growths = sorted(regions)
    sums: dict[float, float] = {}
    stability_error = None

    try:
        for growth in growths:
            sums[growth] = short_lag_sum(box_image, regions[growth])

        change, smallest_change = stability_change(sums)
    except ValueError as error:
        stability_error = str(error)
        change = smallest_change = None

    plateau_value = plateau_statistic(box_image, region)

    # 4. The simulated skies.
    field_separated = calibrations["field_separated"]
    field_rng, null_rng, block_rng = np.random.default_rng(seed_value).spawn(3)
    skies = _simulated_skies(
        box_image,
        region,
        regions,
        calibrations,
        count=count,
        kept=kept,
        field_rng=field_rng,
        null_rng=null_rng,
        stability_computable=stability_error is None,
    )
    seconds.update(skies.seconds)

    # The states of the tests and the kernel.
    if stability_error is None:
        state = stability_state(change, skies.changes)
        stability_p_value = rank_p_value(
            change, skies.changes, alternative="two_sided"
        )
    else:
        state = "not_computable"
        stability_p_value = None

    plateau = plateau_test(plateau_value, skies.plateau_null)
    estimator, trigger = choose_kernel(
        state,
        plateau["significant"],
        calibration_records,
        remedy=remedy_for_more_image(opened),
    )
    # choose_kernel stops on a rejected kernel, so this one was accepted.
    used = calibrations[estimator]
    kernel_sum = float(used.metadata["kernel_sum"])

    # 6. The uncertainty of the kernel sum and its cross-check.
    spreads = {}

    for name in ESTIMATORS:
        values = skies.sums[name]
        spread = float(np.std(values, ddof=1)) if len(values) >= 2 else None
        data_sum = (
            None
            if calibrations[name] is None
            else float(calibrations[name].metadata["kernel_sum"])
        )
        spreads[name] = {
            "sd": spread,
            "relative_sd": (
                None if spread is None or not data_sum else spread / abs(data_sum)
            ),
            "kernel_sum": data_sum,
            "replica_mean": float(np.mean(values)) if values else None,
            "replicas_accepted": len(values),
            "replicas_rejected": skies.rejected[name],
            "rejection_messages": skies.messages[name],
        }

    kernel_sum_sd = spreads[estimator]["sd"]

    if kernel_sum_sd is None:
        raise ValueError(
            f"Only {spreads[estimator]['replicas_accepted']} of the {count} "
            f"simulated skies give a kernel of the {_label(estimator)} estimator, "
            "so the uncertainty of its kernel sum cannot be stated. "
            + remedy_for_more_image(opened)
        )

    start = time.perf_counter()
    bootstrap = block_bootstrap(box_image, region, block_rng)
    seconds["block_bootstrap"] = time.perf_counter() - start
    autocovariance_sd = spreads["autocovariance"]["sd"]
    bootstrap["parametric_sd"] = autocovariance_sd
    bootstrap["ratio_to_parametric_sd"] = (
        bootstrap["sd"] / autocovariance_sd
        if bootstrap.get("sd") is not None and autocovariance_sd
        else None
    )

    # The checks of the model of the simulated skies, recorded only.
    model_checks = _model_checks(calibrations, skies)

    # 7. The Vecchia order.
    start = time.perf_counter()
    order, order_record, order_seconds = choose_vecchia_order(
        window, used.correlation_kernel, templates, skies.kept_kernels[estimator]
    )
    seconds.update({f"order_{key}": value for key, value in order_seconds.items()})
    seconds["order_total"] = time.perf_counter() - start
    chosen = order_record["orders"][str(order)]
    fit_path = _fit_path(order_record)

    warnings = _noise_warnings(
        kernel_sum=kernel_sum,
        kernel_sum_sd=kernel_sum_sd,
        count=count,
        rejected=skies.rejected,
        estimator=estimator,
        trigger=trigger,
        state=state,
        field_separated=field_separated,
        order=order,
        chosen=chosen,
        fit_path=fit_path,
    )
    settings = {
        "replicas": count,
        "order_replicas": kept,
        "seed": seed_value,
        "rule": rule(),
    }
    identity = stage_identity(
        stage=NOISE_STAGE,
        version=NOISE_VERSION,
        settings=settings,
        upstream={
            "cutout": cutout.identity,
            "excluded_pixels": excluded.identity,
            "sky": sky.identity,
            "fitting_mask": mask.identity,
        },
    )
    stability: dict[str, Any] = {
        "state": state,
        "statistic": (
            f"S({MASK_GROWTH_PIXELS:g}) / S({growths[-1]:g}) - 1, S the sum of the "
            "sky correlation over the lags up to the lag of the check, at the "
            "growth of the segments in pixels"
        ),
        "change": change,
        "p_value": stability_p_value,
        "size": NULL_SIZE,
        "test": (
            "the tolerance on the change, and a two-sided Monte Carlo rank test "
            "of the change against its null"
        ),
        "smallest_change": smallest_change,
        "smallest_change_note": (
            "recorded only: the pixels of the region at the smallest growth that "
            "the region of the sky stage leaves out were never searched for "
            "negative outliers or spikes"
        ),
        "sums": {f"{growth:g}": sums.get(growth) for growth in growths},
        "pixels": {
            f"{growth:g}": int(np.count_nonzero(regions[growth])) for growth in growths
        },
        "lag": STABILITY_LAG,
        "tolerance": STABILITY_TOLERANCE,
        "error": stability_error,
        "null": _null_summary(skies.changes),
        "smallest_change_null": _null_summary(skies.smallest_changes),
    }
    plateau_record = {
        **plateau,
        "lags": list(PLATEAU_LAGS),
        "lag_count": int(np.count_nonzero(_ring(*PLATEAU_LAGS))),
        "region_pixels": int(np.count_nonzero(region)),
    }
    seconds["total"] = time.perf_counter() - started
    record = {
        "stage": NOISE_STAGE,
        "version": NOISE_VERSION,
        "settings": settings,
        "data": {
            "square": {
                **sky.box.as_dict(),
                "frame": "pixels of the working region",
                "origin": {"x": cutout.origin[0], "y": cutout.origin[1]},
            },
            "region_pixels": int(np.count_nonzero(region)),
            "pixels": (
                "the raw pixels of the square; the plane that the estimators "
                "remove absorbs the level"
            ),
        },
        "calibrations": calibration_records,
        "stability": stability,
        "plateau": plateau_record,
        "replicas": {
            "seed": seed_value,
            "children": [
                "skies with the field",
                "skies without the field",
                "block bootstrap",
            ],
            "count": count,
            "grid_side": skies.side,
            "noise_estimator": skies.noise_estimator,
            "noise_embedding": skies.noise_embedding,
            "field": skies.field,
            "rejected": dict(skies.rejected),
            "pairing": (
                "the real and the imaginary parts of one complex draw give two "
                "independent skies"
            ),
        },
        "uncertainty": {
            "estimators": spreads,
            "used": estimator,
            "kernel_sum": kernel_sum,
            "kernel_sum_sd": kernel_sum_sd,
            "ddof": 1,
        },
        "cross_check": bootstrap,
        "model_checks": model_checks,
        "kernel": {
            "estimator": estimator,
            "trigger": list(trigger),
            "field_widths_mandatory": bool(trigger),
            "kernel_sum": kernel_sum,
        },
        "order": {
            **order_record,
            "domain": window_record,
            "templates": list(templates),
            "replica_kernels": kept,
            "replica_kernels_estimator": estimator,
            "fit_path": fit_path,
        },
        "statement": {
            "fixed_inputs": FIXED_INPUTS,
            "field_widths": FIELD_WIDTHS if trigger else None,
        },
        "sky_scale": float(sky.scale),
        "cutout_identity": cutout.identity,
        "excluded_identity": excluded.identity,
        "sky_identity": sky.identity,
        "mask_identity": mask.identity,
        "warnings": list(warnings),
        "identity": identity,
    }
    record = _record_value(record)
    kernels = {
        name: (
            None
            if calibrations[name] is None
            else _read_only(calibrations[name].correlation_kernel)
        )
        for name in ESTIMATORS
    }

    return Noise(
        kernel=_read_only(used.correlation_kernel),
        estimator=estimator,
        trigger=trigger,
        field_widths_mandatory=bool(trigger),
        kernels=MappingProxyType(kernels),
        kernel_sum=kernel_sum,
        kernel_sum_sd=float(kernel_sum_sd),
        stability=MappingProxyType(record["stability"]),
        plateau=MappingProxyType(record["plateau"]),
        vecchia_order=order,
        vecchia_factor=float(chosen["largest"]),
        vecchia_replica_share=float(chosen["replica_share"]),
        sky_scale=float(sky.scale),
        sky_identity=sky.identity,
        mask_identity=mask.identity,
        identity=identity,
        warnings=tuple(warnings),
        record=MappingProxyType(record),
        seconds=MappingProxyType({key: float(value) for key, value in seconds.items()}),
    )


# --- The steps of the stage ----------------------------------------------------


def _check_products(
    opened: OpenedObservation,
    cutout: Cutout,
    excluded: ExcludedPixels,
    sky: Sky,
    mask: FittingMask,
) -> None:
    """Check that the inputs are the products of their stages and belong
    together."""
    for value, kind, source in (
        (opened, OpenedObservation, "the opening stage"),
        (cutout, Cutout, "the cutout stage"),
        (excluded, ExcludedPixels, "excluded_pixels"),
        (sky, Sky, "measure_sky"),
        (mask, FittingMask, "fitting_mask"),
    ):
        if not isinstance(value, kind):
            raise TypeError(
                f"measure_noise takes the {kind.__name__} of {source}, not "
                f"{type(value).__name__}."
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

    if sky.cutout_identity != cutout.identity or (
        sky.excluded_identity != excluded.identity
    ):
        raise ValueError(
            "The sky was measured on another cutout or other excluded pixels: run "
            "measure_sky on this cutout and these excluded pixels."
        )

    record = mask.record

    if (
        record.get("cutout_identity") != cutout.identity
        or record.get("excluded_identity") != excluded.identity
        or record.get("sky_identity") != sky.identity
    ):
        raise ValueError(
            "The fitting mask was made from another cutout, other excluded pixels "
            "or another sky: run fitting_mask on this cutout, these excluded "
            "pixels and this sky."
        )

    if mask.pixels.shape != cutout.shape:
        raise ValueError(
            f"The fitting mask has the shape {mask.pixels.shape}, the cutout "
            f"{cutout.shape}: run fitting_mask on this cutout."
        )


def _stability_regions(
    opened: OpenedObservation,
    cutout: Cutout,
    excluded: ExcludedPixels,
    sky: Sky,
) -> dict[float, NDArray[np.bool_]]:
    """Return the sky regions of the stability check on the square, by growth.

    Each region is rebuilt as the sky stage rebuilds its own, with the
    segments grown by the growth. The region at the growth of the sky stage
    must be the region of the sky.
    """
    no_data = np.asarray(opened.no_data, dtype=bool)
    curated = cutout.curated
    left_out = excluded.zeros if curated is None else curated.pixels | excluded.zeros
    left = no_data | np.asarray(left_out, dtype=bool)
    keep_out = ~np.asarray(sky.region_negative_outliers) & ~np.asarray(sky.spikes)
    regions = {}

    for growth in sorted({*STABILITY_GROWTHS, MASK_GROWTH_PIXELS}):
        region = region_at_growth(
            cutout.detection.labels,
            left,
            cutout.ellipse,
            cutout.noise_radius,
            growth=growth,
        )
        regions[growth] = (region & ~excluded.pixels)[sky.box.slices] & keep_out

    differing = int(np.count_nonzero(regions[MASK_GROWTH_PIXELS] != sky.region))

    if differing:
        raise ValueError(
            "The sky region rebuilt from the cutout, the excluded pixels and the "
            "outliers of the sky, with the segments grown by the "
            f"{MASK_GROWTH_PIXELS:g} pixels of the sky stage, differs from the "
            f"region of the sky in {differing} pixels: the products do not belong "
            "together. Run measure_sky on this cutout and these excluded pixels."
        )

    return regions


def _order_domain(
    cutout: Cutout, mask: FittingMask
) -> tuple[NDArray[np.bool_], dict[str, Any], dict[str, NDArray[np.float64]]]:
    """Return the window of the order, its record and its templates."""
    pixels = np.asarray(mask.pixels, dtype=bool)
    height, width = pixels.shape
    # The cutout holds side // 2 pixels before the target pixel on each axis.
    row = (cutout.ymax - cutout.ymin) // 2
    column = (cutout.xmax - cutout.xmin) // 2
    half = ORDER_DOMAIN_SIDE // 2
    rows = slice(max(row - half, 0), min(row - half + ORDER_DOMAIN_SIDE, height))
    columns = slice(
        max(column - half, 0), min(column - half + ORDER_DOMAIN_SIDE, width)
    )
    window = np.array(pixels[rows, columns], dtype=bool)
    valid = int(np.count_nonzero(~window))

    if valid == 0:
        raise ValueError(
            f"The window of {ORDER_DOMAIN_SIDE} pixels of the fitting mask about the "
            "target pixel holds no pixel that the fit uses, so no Vecchia order can "
            "be calibrated: check the fitting mask."
        )

    left, bottom = cutout.origin
    x0 = cutout.ellipse.x0 - (cutout.xmin - left) - columns.start
    y0 = cutout.ellipse.y0 - (cutout.ymin - bottom) - rows.start
    record = {
        "rows": [rows.start, rows.stop],
        "columns": [columns.start, columns.stop],
        "frame": "pixels of the cutout",
        "side": ORDER_DOMAIN_SIDE,
        "target_pixel": {"x": column, "y": row},
        "template_centre": {"x": x0, "y": y0, "frame": "pixels of the window"},
        "valid_pixels": valid,
        "excluded_pixels": int(window.size - valid),
    }

    return window, record, order_templates(window.shape, x0, y0)


@dataclass(frozen=True)
class _Skies:
    """The simulated skies of the stage: how they were made and what was
    measured on them."""

    noise_estimator: str
    noise_kernel_sum: float
    side: int
    noise_embedding: dict[str, Any]
    field: dict[str, Any]
    sums: dict[str, list[float]]
    rejected: dict[str, int]
    messages: dict[str, list[str]]
    kept_kernels: dict[str, list[NDArray[np.float64] | None]]
    beyond_sums: list[float]
    changes: list[float]
    smallest_changes: list[float]
    plateau_null: list[float]
    seconds: dict[str, float]


def _simulated_skies(
    box_image: NDArray[np.float64],
    region: NDArray[np.bool_],
    regions: Mapping[float, NDArray[np.bool_]],
    calibrations: Mapping[str, CorrelatedGaussianNoiseCalibration | None],
    *,
    count: int,
    kept: int,
    field_rng: np.random.Generator,
    null_rng: np.random.Generator,
    stability_computable: bool,
) -> _Skies:
    """Simulate the skies of both nulls and measure them, step 4 of
    :func:`measure_noise`.

    On each sky with the field: the kernel sum of each estimator, the sum
    beyond the kernel that the calibration of the autocovariance estimator
    records, the kernels of the first ``kept`` skies and, when the stability
    check of the data was computed, the changes of the short-lag sum; on each
    sky without the field: the plateau statistic.
    """
    field_separated = calibrations["field_separated"]
    autocovariance = calibrations["autocovariance"]

    if field_separated is not None:
        noise_estimator = "field_separated"
        noise_kernel = field_separated.correlation_kernel
    else:
        noise_estimator = "autocovariance"
        noise_kernel = autocovariance.correlation_kernel

    side = simulation_side(box_image.shape)
    noise_amplitude, noise_embedding = kernel_amplitude(noise_kernel, side)

    if field_separated is None:
        field_amplitude = None
        field_variance = 0.0
        noise_fraction = 1.0
        field_record: dict[str, Any] = {
            "simulated": False,
            "status": "field unknown",
            "reason": (
                "the field-separated estimator rejected the sky region, so the "
                "skies of the null of the stability check hold the noise alone"
            ),
        }
    else:
        metadata = field_separated.metadata
        field_variance = float(metadata["field_amplitude"])
        field_length = float(metadata["field_length"])
        noise_fraction = float(metadata["noise_fraction"])
        field_amplitude, field_embedding = exponential_amplitude(field_length, side)
        field_record = {
            "simulated": True,
            "status": "field of the field-separated estimator",
            "variance": field_variance,
            "length": field_length,
            "noise_fraction": noise_fraction,
            "offset": float(metadata["field_offset"]),
            "offset_simulated": False,
            "embedding": field_embedding,
            "model": "x = sqrt(noise_fraction) n + sqrt(variance) f, f ~ exp(-r / l)",
        }

    growths = sorted(regions)
    sums: dict[str, list[float]] = {name: [] for name in ESTIMATORS}
    rejected = {name: 0 for name in ESTIMATORS}
    messages: dict[str, list[str]] = {name: [] for name in ESTIMATORS}
    kept_kernels: dict[str, list[NDArray[np.float64] | None]] = {
        name: [] for name in ESTIMATORS
    }
    beyond_sums: list[float] = []
    changes: list[float] = []
    smallest_changes: list[float] = []
    seconds: dict[str, float] = {}
    start = time.perf_counter()

    for index, replica in enumerate(
        stationary_replicas(
            noise_amplitude,
            box_image.shape,
            count,
            field_rng,
            field_amplitude=field_amplitude,
            field_variance=field_variance,
            noise_fraction=noise_fraction,
        )
    ):
        for name in ESTIMATORS:
            try:
                calibration = calibrate_correlated_gaussian_noise(
                    replica, region, estimator=name
                )
            except ValueError as error:
                kernel = None
                rejected[name] += 1

                if len(messages[name]) < 3:
                    messages[name].append(str(error))
            else:
                kernel = calibration.correlation_kernel
                sums[name].append(float(np.sum(kernel)))

                if name == "autocovariance":
                    beyond_sums.append(float(calibration.metadata["beyond_kernel_sum"]))

            if index < kept:
                kept_kernels[name].append(kernel)

        if stability_computable:
            replica_change, replica_smallest = stability_change(
                {growth: short_lag_sum(replica, regions[growth]) for growth in growths}
            )
            changes.append(replica_change)
            smallest_changes.append(replica_smallest)

    seconds["replicas_with_field"] = time.perf_counter() - start
    start = time.perf_counter()
    plateau_null = [
        plateau_statistic(replica, region)
        for replica in stationary_replicas(
            noise_amplitude, box_image.shape, count, null_rng
        )
    ]
    seconds["replicas_without_field"] = time.perf_counter() - start

    return _Skies(
        noise_estimator=noise_estimator,
        noise_kernel_sum=float(np.sum(noise_kernel)),
        side=side,
        noise_embedding=noise_embedding,
        field=field_record,
        sums=sums,
        rejected=rejected,
        messages=messages,
        kept_kernels=kept_kernels,
        beyond_sums=beyond_sums,
        changes=changes,
        smallest_changes=smallest_changes,
        plateau_null=plateau_null,
        seconds=seconds,
    )


def _model_checks(
    calibrations: Mapping[str, CorrelatedGaussianNoiseCalibration | None],
    skies: _Skies,
) -> dict[str, Any]:
    """Return the two checks of the model of the simulated skies, recorded
    only: they judge nothing and warn of nothing."""
    autocovariance = calibrations["autocovariance"]
    against: dict[str, Any] = {
        "what": (
            "the kernel sum of the autocovariance estimator and the plateau "
            "statistic of the data, the latter as the mean correlation beyond "
            "the kernel that the calibration records, placed among the same on "
            "the skies of the null of the stability check: the two-sided Monte "
            "Carlo rank p-value and the z of each"
        ),
        "field_simulated": bool(skies.field["simulated"]),
    }

    if autocovariance is None:
        against.update(
            {
                "computed": False,
                "reason": (
                    "the autocovariance estimator rejected the sky region of the "
                    "data"
                ),
            }
        )
    elif len(skies.beyond_sums) < 2:
        against.update(
            {
                "computed": False,
                "reason": (
                    f"{len(skies.beyond_sums)} of the simulated skies give a kernel "
                    "of the autocovariance estimator; the check needs two"
                ),
            }
        )
    else:
        metadata = autocovariance.metadata
        # The lags beyond the kernel up to the lag of the truncation
        # diagnostic: the 800 lags of the plateau.
        lags = (2 * int(metadata["diagnostic_max_lag"]) + 1) ** 2 - (
            2 * int(metadata["max_lag"]) + 1
        ) ** 2
        against.update(
            {
                "computed": True,
                "lags": lags,
                "kernel_sum": _placed(
                    float(metadata["kernel_sum"]), skies.sums["autocovariance"]
                ),
                "plateau": _placed(
                    float(metadata["beyond_kernel_sum"]) / lags,
                    [value / lags for value in skies.beyond_sums],
                ),
            }
        )

    bias: dict[str, Any] = {
        "what": (
            "the mean kernel sum of the field-separated estimator over the skies "
            "of the null of the stability check less the sum of the noise kernel "
            "that simulated them, absolute and relative: the bias of the "
            "estimator under its own model"
        ),
    }
    fitted = skies.sums["field_separated"]

    if skies.noise_estimator != "field_separated":
        bias.update(
            {
                "computed": False,
                "reason": (
                    "the field-separated estimator rejected the sky region of the "
                    "data, so the skies were not simulated from its model"
                ),
            }
        )
    elif not fitted:
        bias.update(
            {
                "computed": False,
                "reason": (
                    "no simulated sky gives a kernel of the field-separated "
                    "estimator"
                ),
            }
        )
    else:
        mean = float(np.mean(fitted))
        simulated = skies.noise_kernel_sum
        difference = mean - simulated
        bias.update(
            {
                "computed": True,
                "replicas": len(fitted),
                "replica_mean": mean,
                "simulated_kernel_sum": simulated,
                "bias": difference,
                "relative_bias": difference / simulated if simulated > 0.0 else None,
            }
        )

    return {
        "what": (
            "two checks of the model of the simulated skies, recorded only: they "
            "judge nothing and warn of nothing"
        ),
        "data_against_simulated_skies": against,
        "field_separated_bias": bias,
    }


def _placed(value: float, null: Sequence[float]) -> dict[str, Any]:
    """Return a value of the data placed among its null: its two-sided rank
    p-value and its z."""
    values = np.asarray(null, dtype=float)
    mean = float(np.mean(values))
    spread = float(np.std(values, ddof=1))

    return {
        "data": value,
        "p_value": rank_p_value(value, values, alternative="two_sided"),
        "z": (value - mean) / spread if spread > 0.0 else None,
        "replicas": int(values.size),
        "null_mean": mean,
        "null_sd": spread,
    }


def _fit_path(order_record: Mapping[str, Any]) -> dict[str, Any]:
    """Return the order chosen against the order of the fit path, with the
    words of the warning when it is higher."""
    chosen = int(order_record["chosen"])
    neighbors = PRODUCTION_VECCHIA_NEIGHBORS
    entry = order_record["orders"].get(str(neighbors))
    largest = None if entry is None else entry["largest"]
    share = None if entry is None else entry["replica_share"]
    statement = None

    if chosen > neighbors:
        tolerance = float(order_record["tolerance"])
        smallest = None if entry is None else entry.get("smallest")

        if entry is None:
            found = f"the order {neighbors} was not tried"
        elif share is None and smallest is not None and smallest < 1.0 / tolerance:
            found = (
                f"at {neighbors} neighbours the calibration factors of the "
                f"templates on the kernel lie in [{smallest:.3f}, {largest:.3f}], "
                f"outside [1/{tolerance:g}, {tolerance:g}]"
            )
        elif share is None:
            found = (
                f"at {neighbors} neighbours the largest calibration factor of the "
                f"templates on the kernel is {largest:.3f}, above the tolerance of "
                f"{tolerance:g}, so a fit with {neighbors} neighbours reports "
                "widths narrower than the true ones by up to that factor"
            )
        else:
            found = (
                f"at {neighbors} neighbours the largest calibration factor on the "
                f"kernel, {largest:.3f}, is within the tolerance of {tolerance:g}, "
                f"but only {share:.0%} of the accepted replica kernels pass, fewer "
                f"than the {float(order_record['share']):.0%} needed"
            )

        statement = (
            f"The Vecchia order chosen is {chosen}, but the fit path of this "
            f"version builds the factorization with {neighbors} neighbours: "
            f"{found}."
        )

    return {
        "neighbors": neighbors,
        "chosen": chosen,
        "chosen_above": chosen > neighbors,
        "largest_factor": largest,
        "replica_share": share,
        "statement": statement,
    }


def _noise_warnings(
    *,
    kernel_sum: float,
    kernel_sum_sd: float,
    count: int,
    rejected: Mapping[str, int],
    estimator: str,
    trigger: tuple[str, ...],
    state: str,
    field_separated: CorrelatedGaussianNoiseCalibration | None,
    order: int,
    chosen: Mapping[str, Any],
    fit_path: Mapping[str, Any],
) -> list[str]:
    """Return the warnings of the stage, in a fixed order."""
    warnings = []

    if kernel_sum_sd > KERNEL_SUM_SD_WARNING * abs(kernel_sum):
        warnings.append(
            f"The kernel sum of the sky correlation, {kernel_sum:.3f}, has a "
            f"standard deviation of {kernel_sum_sd:.3f} over the simulated skies, "
            f"{kernel_sum_sd / abs(kernel_sum):.0%} of it, above the "
            f"{KERNEL_SUM_SD_WARNING:.0%} beyond which the stage warns: the kernel "
            "is a fixed input of the likelihood, and its uncertainty is not "
            "propagated into the fit."
        )

    for name in ESTIMATORS:
        if rejected[name] > REJECTED_REPLICAS_WARNING * count:
            warnings.append(
                f"The {_label(name)} estimator rejected {rejected[name]} of "
                f"the {count} simulated skies with the field, above the "
                f"{REJECTED_REPLICAS_WARNING:.0%} beyond which the stage warns"
                + (
                    "; the fit uses its kernel."
                    if name == estimator
                    else "; the fit uses the other kernel."
                )
            )

    if trigger:
        warnings.append(
            f"The fit of this image uses the field-separated kernel because "
            f"{_causes(trigger, state)} (trigger: {', '.join(trigger)}): the widths "
            "of the large-scale sky field are mandatory for it."
        )

    if field_separated is not None and field_separated.metadata.get(
        "field_length_at_lower_bound"
    ):
        warnings.append(
            "The length of the large-scale sky field fitted by the field-separated "
            f"estimator, {float(field_separated.metadata['field_length']):.1f} "
            "pixels, lies at its lower bound: the field and the noise are hard to "
            "tell apart at the lags beyond the kernel."
        )

    not_accepted = int(chosen["replicas_rejected"]) + int(chosen["replicas_refused"])

    if not_accepted > REJECTED_REPLICAS_WARNING * int(chosen["replicas"]):
        warnings.append(
            f"At the Vecchia order chosen, {order}, the estimator rejected "
            f"{chosen['replicas_rejected']} and the factorization refused "
            f"{chosen['replicas_refused']} of the {chosen['replicas']} replica "
            f"kernels, above the {REJECTED_REPLICAS_WARNING:.0%} beyond which the "
            "stage warns: the share of the order is taken over the "
            f"{chosen['replicas_accepted']} accepted kernels."
        )

    if fit_path["statement"] is not None:
        warnings.append(fit_path["statement"])

    return warnings


def _null_summary(values: Sequence[float]) -> dict[str, Any]:
    """Return the mean, the spread and the range of a null, for a record."""
    array = np.asarray(values, dtype=float)

    if array.size < 2:
        return {"replicas": int(array.size), "mean": None, "sd": None, "range": None}

    low, high = np.percentile(array, NULL_RANGE)

    return {
        "replicas": int(array.size),
        "mean": float(np.mean(array)),
        "sd": float(np.std(array, ddof=1)),
        "range": [float(low), float(high)],
        "percentiles": list(NULL_RANGE),
        "range_use": "descriptive only",
    }


def _label(estimator: str) -> str:
    """Return the name of an estimator in words."""
    return estimator.replace("_", "-")


def _positions(positions: Sequence[int]) -> str:
    """Return the count and the positions of replica kernels in words."""
    if not positions:
        return "none of them"

    return f"{len(positions)}, at the positions {list(positions)}"


def _causes(trigger: tuple[str, ...], stability: str) -> str:
    """Return the causes of a trigger in words."""
    words = {
        "fail": "the stability check fails",
        "inconclusive": "the stability check is inconclusive",
        "not_computable": "the stability check could not be computed",
    }
    causes = []

    if "stability" in trigger:
        causes.append(words.get(stability, f"the stability check is {stability}"))

    if "plateau" in trigger:
        causes.append("the plateau test is significant")

    return " and ".join(causes)


def _sersic(
    radius: NDArray[np.float64], index: float, effective: float
) -> NDArray[np.float64]:
    """Return a circular Sérsic profile of unit light at ``R_e``."""
    b = float(gammaincinv(2.0 * index, 0.5))

    return np.exp(-b * ((radius / effective) ** (1.0 / index) - 1.0))


def _circulant_amplitude(
    grid: NDArray[np.float64],
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Return the amplitude of a correlation on a periodic grid, lag 0 at
    ``[0, 0]``, and the record of its eigenvalues."""
    spectrum = fft2(grid).real
    total = spectrum.size
    negative = int(np.count_nonzero(spectrum < 0.0))
    clipped = np.maximum(spectrum, 0.0)
    amplitude = np.sqrt(clipped / total)
    amplitude.flags.writeable = False

    return amplitude, {
        "side": int(grid.shape[0]),
        "negative_share": negative / total,
        "variance_after_clipping": float(np.sum(clipped) / total),
    }


def _complex_draw(
    amplitude: NDArray[np.float64], rng: np.random.Generator
) -> NDArray[np.complex128]:
    """Return the Fourier transform of complex white noise times ``amplitude``."""
    side = amplitude.shape[0]
    white = rng.standard_normal((side, side, 2)).view(np.complex128)[..., 0]
    white *= amplitude

    return fft2(white, overwrite_x=True)


def _plane_residual(
    data: NDArray[np.float64], inside: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Return the residual about a plane fitted to the region, zero outside."""
    rows, columns = np.nonzero(inside)

    if rows.size < 3:
        raise ValueError("At least three pixels of the region are needed for a plane.")

    design = np.column_stack(
        [np.ones(rows.size), columns.astype(float), rows.astype(float)]
    )

    if np.linalg.matrix_rank(design) < 3:
        raise ValueError("The pixels of the region do not determine a plane.")

    coefficients = np.linalg.lstsq(design, data[inside], rcond=None)[0]
    residual = np.zeros(data.shape)
    residual[inside] = data[inside] - design @ coefficients

    return residual


def _ring(inner: int, outer: int) -> NDArray[np.bool_]:
    """Return the lags of ``[-outer, outer]**2`` whose larger component lies in
    ``[inner, outer]``."""
    offsets = np.arange(-outer, outer + 1)
    larger = np.maximum(np.abs(offsets[:, None]), np.abs(offsets[None, :]))

    return (larger >= inner) & (larger <= outer)


def _read_only(array: ArrayLike) -> NDArray[np.float64]:
    """Return a read-only copy of an array of floats."""
    copied = np.array(array, dtype=float, copy=True)
    copied.flags.writeable = False

    return copied


def _record_value(value: Any) -> Any:
    """Return ``value`` for a record: finite numbers only, a number that is
    not finite as None, tuples as lists and NumPy scalars as Python ones."""
    if isinstance(value, Mapping):
        return {str(key): _record_value(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_record_value(item) for item in value]

    if isinstance(value, np.generic):
        value = value.item()

    if value is None or isinstance(value, (bool, str, int)):
        return value

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    raise TypeError(f"A record cannot hold a value of type {type(value).__name__}.")


# --- Validation ----------------------------------------------------------------


def _image_and_region(
    image: ArrayLike, region: Any
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return the validated image and sky region, finite on the region."""
    data = np.asarray(image, dtype=float)

    if data.ndim != 2 or data.size == 0:
        raise ValueError("The image must be two-dimensional.")

    inside = np.asarray(region)

    if inside.dtype != bool:
        raise TypeError(
            "The sky region must be a boolean array, True for its pixels; got "
            f"dtype {inside.dtype}. Convert it explicitly, for example with "
            "region != 0."
        )

    if inside.shape != data.shape:
        raise ValueError(
            f"The sky region has the shape {inside.shape}, the image {data.shape}."
        )

    bad = int(np.count_nonzero(inside & ~np.isfinite(data)))

    if bad:
        raise ValueError(
            f"The sky region holds {bad} pixels that are not finite: pixels "
            "without data never belong to it."
        )

    return data, inside


def _amplitude_array(name: str, amplitude: Any) -> NDArray[np.float64]:
    """Return a validated amplitude of a circulant embedding."""
    values = np.asarray(amplitude, dtype=float)

    if values.ndim != 2 or values.shape[0] != values.shape[1] or values.size == 0:
        raise ValueError(f"The amplitude of the {name} must be a square array.")

    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError(
            f"The amplitude of the {name} must be finite and non-negative."
        )

    return values


def _correlation_kernel(kernel: Any) -> NDArray[np.float64]:
    """Return a validated correlation kernel."""
    values = np.asarray(kernel, dtype=float)

    if values.ndim != 2 or any(size < 1 or size % 2 == 0 for size in values.shape):
        raise ValueError(
            "A correlation kernel is a two-dimensional array of odd sides."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError("A correlation kernel must be finite.")

    centre = (values.shape[0] // 2, values.shape[1] // 2)

    if not math.isclose(float(values[centre]), 1.0, rel_tol=1.0e-12, abs_tol=0.0):
        raise ValueError(
            "A correlation kernel has unit zero-lag correlation; got "
            f"{float(values[centre])!r}."
        )

    if not np.allclose(values, values[::-1, ::-1], rtol=1.0e-12, atol=1.0e-15):
        raise ValueError(
            "A correlation kernel is symmetric under [dy, dx] -> [-dy, -dx]."
        )

    return values


def _null(null: ArrayLike) -> NDArray[np.float64]:
    """Return a validated null: at least two finite values."""
    values = np.asarray(null, dtype=float).ravel()

    if values.size < 2:
        raise ValueError(f"A null holds at least two values; got {values.size}.")

    if not np.all(np.isfinite(values)):
        raise ValueError("A null holds finite values only.")

    return values


def _lag_range(lags: Any) -> tuple[int, int]:
    """Return a validated range of lags: two increasing positive integers."""
    values = tuple(lags)

    if (
        len(values) != 2
        or not all(
            isinstance(value, Integral) and not isinstance(value, bool)
            for value in values
        )
        or not 1 <= values[0] <= values[1]
    ):
        raise ValueError(
            f"The lags of the plateau are two increasing positive integers; got "
            f"{lags!r}."
        )

    return int(values[0]), int(values[1])


def _shape(shape: Any) -> tuple[int, int]:
    """Return a validated shape of two positive integers."""
    values = tuple(shape)

    if len(values) != 2 or not all(
        isinstance(value, Integral) and not isinstance(value, bool) and value >= 1
        for value in values
    ):
        raise ValueError(f"A shape is two positive integers; got {shape!r}.")

    return int(values[0]), int(values[1])


def _positive_integer(name: str, value: Any) -> int:
    """Return a validated positive integer."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} is a positive integer; got {value!r}.")

    return int(value)


def _replica_count(replicas: Any) -> int:
    """Return the validated number of simulated skies of each null."""
    if (
        isinstance(replicas, bool)
        or not isinstance(replicas, Integral)
        or replicas < MINIMUM_REPLICAS
    ):
        raise ValueError(
            f"The number of simulated skies of each null is an integer of at least "
            f"{MINIMUM_REPLICAS}; got {replicas!r}."
        )

    return int(replicas)


def _order_replica_count(order_replicas: Any, replicas: int) -> int:
    """Return the validated number of replica kernels of the order."""
    if (
        isinstance(order_replicas, bool)
        or not isinstance(order_replicas, Integral)
        or not 1 <= order_replicas <= replicas
    ):
        raise ValueError(
            f"The number of replica kernels of the order is an integer in [1, "
            f"{replicas}], the number of simulated skies; got {order_replicas!r}."
        )

    return int(order_replicas)


def _seed(seed: Any) -> int:
    """Return a validated seed: a non-negative integer."""
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError(f"The seed is a non-negative integer; got {seed!r}.")

    return int(seed)


def _finite(name: str, value: Any) -> float:
    """Return a validated finite number."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")

    return float(value)


def _positive(name: str, value: Any) -> float:
    """Return a validated positive finite number."""
    number = _finite(name, value)

    if number <= 0.0:
        raise ValueError(f"{name} must be positive; got {value!r}.")

    return number


def _size(name: str, value: Any) -> float:
    """Return a validated size of a test: a number in (0, 1)."""
    number = _finite(name, value)

    if not 0.0 < number < 1.0:
        raise ValueError(f"{name} must lie in (0, 1); got {value!r}.")

    return number


__all__ = [
    "BLOCK_MINIMUM_PIXELS",
    "BLOCK_RESAMPLES",
    "BLOCK_SIDE",
    "ESTIMATORS",
    "FIELD_WIDTHS",
    "FIXED_INPUTS",
    "KERNEL_REPLICAS",
    "KERNEL_SUM_SD_WARNING",
    "MINIMUM_REPLICAS",
    "NOISE_SEED",
    "NOISE_STAGE",
    "NOISE_VERSION",
    "NULL_RANGE",
    "NULL_SIZE",
    "ORDER_ACCEPTED_SHARE",
    "ORDER_DOMAIN_SIDE",
    "ORDER_REPLICAS",
    "ORDER_SHARE",
    "PLATEAU_LAGS",
    "PLATEAU_PERCENTILE",
    "RANK_ALTERNATIVES",
    "REJECTED_REPLICAS_WARNING",
    "STABILITY_GROWTHS",
    "STABILITY_LAG",
    "STABILITY_STATES",
    "STABILITY_TOLERANCE",
    "TEMPLATE_DERIVATIVE_PROFILE",
    "TEMPLATE_DERIVATIVE_STEP",
    "TEMPLATE_GAUSSIAN_SIGMAS",
    "TEMPLATE_SERSIC_PROFILES",
    "VECCHIA_ORDERS",
    "VECCHIA_TOLERANCE",
    "Noise",
    "block_bootstrap",
    "calibrate_both_estimators",
    "choose_kernel",
    "choose_vecchia_order",
    "exponential_amplitude",
    "kernel_amplitude",
    "measure_noise",
    "order_factors",
    "order_templates",
    "plateau_statistic",
    "plateau_test",
    "rank_p_value",
    "region_at_growth",
    "rule",
    "short_lag_sum",
    "simulation_side",
    "stability_change",
    "stability_state",
    "stationary_replicas",
]
