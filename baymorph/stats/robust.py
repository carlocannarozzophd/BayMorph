"""Robust summary statistics."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


MAD_TO_SIGMA = 1.0 / norm.ppf(0.75)
"""Scale factor converting a median absolute deviation to a Gaussian sigma."""


def rounding_tolerance(values) -> float:
    """Return the largest scatter about a fit to the values that is taken for rounding.

    A least-squares fit to values without noise, such as the pixels of a
    plane, leaves residuals of a few units in the last place of the values,
    from the rounding of the values and of the fit; how many depends on the
    linear-algebra library of the platform. The tolerance here, the machine
    epsilon times the number of values times their largest absolute value,
    of the form of the default tolerance of :func:`numpy.linalg.matrix_rank`,
    lies above that rounding by about the number of values. A scatter that
    does not exceed it is taken for rounding, not noise, even when it is
    noise that small: in a sky of 40 000 pixels, a noise under about 1e-11
    of the largest absolute value, which only values in double precision can
    hold.

    Parameters
    ----------
    values : array-like
        The fitted values; values that are not finite are left out.

    Returns
    -------
    float
        ``eps * n * max(abs(values))``, with ``eps`` the machine epsilon of
        float64 and ``n`` the number of finite values; 0.0 when there are
        none.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return 0.0

    return float(np.finfo(float).eps * values.size * np.max(np.abs(values)))


def robust_sigma(values, *, center=None):
    """Compute a robust Gaussian-equivalent sigma from a scaled MAD.

    Parameters
    ----------
    values : array-like
        Input values.
    center : float, optional
        Reference center for the absolute deviations. Defaults to the
        median of the finite values.

    Returns
    -------
    float
        ``MAD_TO_SIGMA`` times the median absolute deviation from
        ``center``, computed after discarding non-finite values. Returns
        ``NaN`` if no finite values are available.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return np.nan

    if center is None:
        center = np.nanmedian(values)

    return float(
        MAD_TO_SIGMA * np.nanmedian(np.abs(values - center))
    )


def truncated_variance_ratio(
    relative_threshold: float,
) -> float:
    """Return the variance ratio of a symmetrically truncated Gaussian.

    Parameters
    ----------
    relative_threshold : float
        Truncation threshold in units of the parent standard deviation.

    Returns
    -------
    float
        Ratio of the truncated variance to the parent variance, in ``(0, 1]``.

    Notes
    -----
    For a Gaussian truncated symmetrically at ``+/- c`` standard deviations::

        var_truncated / var_parent = 1 - 2 c phi(c) / (2 Phi(c) - 1)

    where ``phi`` and ``Phi`` are the standard normal density and cumulative
    distribution. The ratio tends to one as the threshold grows.
    """
    if not np.isfinite(relative_threshold):
        return 1.0

    if relative_threshold <= 0.0:
        raise ValueError(
            "relative_threshold must be positive."
        )

    mass = 2.0 * norm.cdf(
        relative_threshold
    ) - 1.0

    if mass <= 0.0:
        raise ValueError(
            "relative_threshold leaves no probability mass."
        )

    return float(
        1.0
        - 2.0
        * relative_threshold
        * norm.pdf(
            relative_threshold
        )
        / mass
    )


def truncated_gaussian_sigma(
    values,
    threshold: float,
    *,
    center=None,
) -> float:
    """Estimate the parent Gaussian sigma of a symmetrically clipped sample.

    Parameters
    ----------
    values : array-like
        Sample that survived symmetric clipping about ``center``.
    threshold : float
        Half-width of the clipping interval, in data units. Use ``inf`` when
        no clipping was applied.
    center : float, optional
        Centre of the clipping interval. Defaults to the sample median.

    Returns
    -------
    float
        Estimated standard deviation of the parent distribution. Returns
        ``NaN`` if no finite values are available.

    Raises
    ------
    ValueError
        If ``threshold`` is not positive, if the sample is too wide to come
        from any Gaussian truncated at ``threshold`` (standard deviation at or
        above ``threshold / sqrt(3)``), or if the correction fails to converge
        to a positive finite scale within 1000 iterations.

    Notes
    -----
    Clipping truncates the tails, so the standard deviation of the surviving
    sample estimates the scale of the truncated distribution rather than of
    the parent. This routine inverts that relation.

    The relation is solved rather than applied as a fixed factor, because an
    iterative clipping loop re-estimates its threshold from the already
    clipped sample: the effective truncation point is therefore not exactly
    the nominal number of parent standard deviations.

    The parent distribution is assumed Gaussian. Clipping exists to make the
    surviving core approximately Gaussian, but on data with residual sources
    or gradients that remains an assumption rather than a guarantee.
    """
    values = np.asarray(
        values,
        dtype=float,
    )
    values = values[np.isfinite(values)]

    if values.size == 0:
        return np.nan

    observed = float(
        np.std(values)
    )

    if observed <= 0.0:
        return observed

    if threshold is None or not np.isfinite(threshold):
        return observed

    threshold = float(threshold)

    if threshold <= 0.0:
        raise ValueError(
            "threshold must be positive."
        )

    # A Gaussian of any scale truncated at +/- threshold has a standard
    # deviation below threshold / sqrt(3), the uniform limit, so a wider
    # sample has no Gaussian parent and the relation cannot be inverted.
    if observed >= threshold / np.sqrt(3.0):
        raise ValueError(
            f"The clipped sample has standard deviation {observed:.6g}, at or "
            f"above threshold / sqrt(3) = {threshold / np.sqrt(3.0):.6g}: no "
            "Gaussian truncated at the threshold is that wide, so the "
            "truncation correction has no solution."
        )

    if center is None:
        center = float(
            np.median(values)
        )

    # Fixed-point iteration on sigma = observed / sqrt(ratio(threshold / sigma)).
    # The map is a contraction here because the ratio varies slowly with sigma
    # at the thresholds used for clipping.
    sigma = observed

    # The contraction slows as the truncation tightens: a cut at 3 sigma
    # converges in about 12 steps, one at 0.5 sigma in about 700.
    for _ in range(1000):
        ratio = truncated_variance_ratio(
            threshold / sigma
        )

        if ratio <= 0.0:
            raise ValueError(
                "Truncation correction produced a non-positive variance ratio."
            )

        updated = observed / np.sqrt(
            ratio
        )

        # A relative tolerance, so the estimate scales with the data: an
        # absolute floor stopped the iteration after its first step for
        # images in small units, about 0.17 percent low.
        if abs(updated - sigma) <= 1e-12 * abs(sigma):
            sigma = updated
            break

        sigma = updated
    else:
        raise ValueError(
            "Truncation correction did not converge in 1000 iterations: the "
            f"truncation at {threshold:.6g} is too tight for the clipped "
            f"sample of standard deviation {observed:.6g}; the last iterate, "
            f"{sigma:.6g}, is not a corrected scale."
        )

    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(
            "Truncation correction did not converge to a positive scale."
        )

    return float(sigma)
