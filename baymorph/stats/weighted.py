"""Weighted posterior statistics."""

import numpy as np


def _normalized_weights(
    weights: np.ndarray,
    expected_size: int,
) -> np.ndarray:
    """Return validated weights normalized to unit sum."""
    weights = np.asarray(
        weights,
        dtype=float,
    )

    if weights.shape != (expected_size,):
        raise ValueError(
            "weights must be one-dimensional and match the number of samples."
        )

    if not np.all(np.isfinite(weights)):
        raise ValueError(
            "weights must be finite."
        )

    if np.any(weights < 0):
        raise ValueError(
            "weights must be non-negative."
        )

    total = float(
        weights.sum()
    )

    if total <= 0:
        raise ValueError(
            "weights must have a positive sum."
        )

    return weights / total


def weighted_covariance(
    samples: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute the weighted posterior covariance matrix.

    Parameters
    ----------
    samples : ndarray
        Posterior samples with shape ``(n_samples, n_parameters)``.
    weights : ndarray
        Non-negative sample weights. They are normalized internally.

    Returns
    -------
    ndarray
        Covariance matrix with shape ``(n_parameters, n_parameters)``.

    Raises
    ------
    ValueError
        If the shapes are inconsistent or the weights are invalid.

    Notes
    -----
    This is the weighted second central moment of the posterior. It describes
    the posterior exactly only when the posterior is Gaussian; for a skewed or
    multimodal posterior it remains a summary, not a complete description.
    """
    samples = np.asarray(
        samples,
        dtype=float,
    )

    if samples.ndim != 2:
        raise ValueError(
            "samples must have shape (n_samples, n_parameters)."
        )

    if not np.all(np.isfinite(samples)):
        raise ValueError(
            "samples must be finite."
        )

    normalized = _normalized_weights(
        weights,
        samples.shape[0],
    )

    mean = normalized @ samples
    deviation = samples - mean

    return np.einsum(
        "k,ki,kj->ij",
        normalized,
        deviation,
        deviation,
    )


def mahalanobis_distance_squared(
    samples: np.ndarray,
    weights: np.ndarray,
    reference: np.ndarray,
) -> float:
    """Compute the squared Mahalanobis distance of a reference point.

    The distance measures how far a reference parameter vector lies from the
    posterior while accounting for parameter correlations. Correlated
    parameters must be assessed jointly: marginal per-parameter offsets of a
    correlated posterior double-count one shared displacement.

    Parameters
    ----------
    samples : ndarray
        Posterior samples with shape ``(n_samples, n_parameters)``.
    weights : ndarray
        Non-negative sample weights.
    reference : ndarray
        Reference parameter vector with shape ``(n_parameters,)``.

    Returns
    -------
    float
        Squared Mahalanobis distance.

    Raises
    ------
    ValueError
        If the shapes are inconsistent, the inputs are not finite, or the
        posterior covariance is singular.

    Notes
    -----
    A singular covariance raises rather than falling back to a pseudo-inverse.
    A pseudo-inverted metric returns a plausible number that is not the
    declared quantity, which would hide a fixed or perfectly degenerate
    parameter instead of reporting it.

    The distance does not depend on the units of each parameter, and neither
    does the singularity test: it is applied to the posterior correlation
    matrix, and the distance is solved in standardized coordinates. A
    parameter counts as fixed when its posterior standard deviation does not
    exceed ``n * eps * max|value|``, the rounding error of the weighted mean
    of its ``n`` samples of positive weight.
    """
    samples = np.asarray(
        samples,
        dtype=float,
    )
    reference = np.asarray(
        reference,
        dtype=float,
    )

    if samples.ndim != 2:
        raise ValueError(
            "samples must have shape (n_samples, n_parameters)."
        )

    if reference.shape != (samples.shape[1],):
        raise ValueError(
            "reference must match the number of parameters."
        )

    if not np.all(np.isfinite(reference)):
        raise ValueError(
            "reference must be finite."
        )

    covariance = weighted_covariance(
        samples,
        weights,
    )

    normalized = _normalized_weights(
        weights,
        samples.shape[0],
    )
    delta = (
        normalized @ samples
    ) - reference
    eps = float(
        np.finfo(float).eps
    )

    # The distance is invariant under a rescaling of each parameter, so the
    # test must be too: it works on standardized coordinates. The variance of
    # a fixed parameter is the rounding error of its weighted mean, at most
    # about n_samples * eps times its magnitude, rather than zero, so a spread
    # below that bound is not resolved and the parameter counts as fixed.
    used = samples[normalized > 0.0]
    spread = np.sqrt(
        np.diag(covariance)
    )
    resolution = (
        used.shape[0]
        * eps
        * np.max(
            np.abs(used),
            axis=0,
        )
    )
    unresolved = np.flatnonzero(
        ~(spread > resolution)
    )

    if unresolved.size:
        raise ValueError(
            "Posterior covariance is singular, so a Mahalanobis distance is "
            "undefined: the posterior spread of parameter(s) "
            f"{unresolved.tolist()} is not resolved by floating-point "
            "precision, which means the parameter is fixed."
        )

    correlation = covariance / np.outer(
        spread,
        spread,
    )
    standardized = delta / spread

    # Rank deficiency is detected explicitly rather than by relying on the
    # linear solver to fail. LAPACK implementations disagree: an exactly
    # singular matrix raises under some and returns finite nonsense under
    # others, which would silently produce a distance that is not the declared
    # quantity. The correlation matrix is symmetric positive semi-definite, so
    # its eigenvalues give a deterministic, platform-independent criterion.
    eigenvalues = np.linalg.eigvalsh(
        correlation
    )
    largest = float(
        eigenvalues[-1]
    )

    if not np.isfinite(largest) or largest <= 0.0:
        raise ValueError(
            "Posterior covariance is not positive definite, so a Mahalanobis "
            "distance is undefined."
        )

    tolerance = (
        correlation.shape[0]
        * eps
        * largest
    )

    if float(eigenvalues[0]) <= tolerance:
        raise ValueError(
            "Posterior covariance is singular, so a Mahalanobis distance is "
            "undefined. This usually means a parameter is fixed or perfectly "
            "degenerate with another."
        )

    try:
        solved = np.linalg.solve(
            correlation,
            standardized,
        )
    except np.linalg.LinAlgError as exc:
        # The rank check above is the portable guard; this keeps the declared
        # exception type consistent for any residual numerical failure.
        raise ValueError(
            "Posterior covariance could not be inverted, so a Mahalanobis "
            "distance is undefined."
        ) from exc

    if not np.all(np.isfinite(solved)):
        raise ValueError(
            "Posterior covariance is numerically singular, so a Mahalanobis "
            "distance is undefined."
        )

    return float(
        standardized @ solved
    )


def weighted_quantile(
    values: np.ndarray,
    quantile: float,
    weights: np.ndarray,
) -> float:
    """Compute a weighted quantile.

    Parameters
    ----------
    values : ndarray
        Sample values.
    quantile : float
        Desired quantile in the interval ``[0, 1]``.
    weights : ndarray
        Non-negative sample weights.

    Returns
    -------
    float
        Weighted quantile.

    Raises
    ------
    ValueError
        If the value and weight arrays have different shapes, if a value or a
        weight is not finite, if the quantile lies outside ``[0, 1]``, if any
        weight is negative, or if the total weight is not positive and finite.

    Notes
    -----
    The weights are normalized by their sum and the samples are sorted. Each
    sample is placed at the middle of its own weight in the cumulative
    distribution: the ``i``-th smallest sample sits at the level
    ``F_i - w_i / 2``, where ``w_i`` is its normalized weight and ``F_i`` is
    the cumulative weight up to and including it. The quantile is the linear
    interpolation (:func:`numpy.interp`) between these points, padded with the
    points ``(0, smallest sample)`` and ``(1, largest sample)``. Below the
    level of the smallest sample the result is therefore the smallest sample,
    and above the level of the largest sample it is the largest. With equal
    weights this is the ``"hazen"`` method of :func:`numpy.quantile`. Equal
    samples keep the order in which they are given, so that the result is the
    same on every platform when their weights differ.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if values.shape != weights.shape:
        raise ValueError("Values and weights must have the same shape.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Values must be finite.")

    if not np.all(np.isfinite(weights)):
        raise ValueError("Weights must be finite.")

    if not 0.0 <= quantile <= 1.0:
        raise ValueError("Quantile must be between 0 and 1.")

    if np.any(weights < 0):
        raise ValueError("Weights must be non-negative.")

    with np.errstate(over="ignore"):
        total = np.sum(weights)

    if total <= 0:
        raise ValueError("Weights must have positive total weight.")

    if not np.isfinite(total):
        raise ValueError(
            "The total weight overflows to infinity; rescale the weights."
        )

    weights = weights / total

    # Equal samples keep the order in which they come: their weights may differ,
    # and the default sort leaves them in an order that depends on the platform.
    sorter = np.argsort(values, kind="stable")
    values = values[sorter]
    weights = weights[sorter]

    cumulative = np.cumsum(weights) - 0.5 * weights
    cumulative = np.concatenate(([0.0], cumulative, [1.0]))
    values = np.concatenate(([values[0]], values, [values[-1]]))

    return float(
        np.interp(
            quantile,
            cumulative,
            values,
        )
    )


PERIODIC_SUMMARY_MASS_TOLERANCE = 1.0e-3
"""Weight left outside the arc that locates a periodic posterior.

The summary of a periodic parameter cuts the circle opposite the shortest arc
that holds at least ``1 - PERIODIC_SUMMARY_MASS_TOLERANCE`` of the weight.
Moving a cut across a weight ``delta`` moves the levels of the quantiles by at
most ``delta``, and 1e-3 is well below the statistical error of a quantile,
``sqrt(0.16 * 0.84 / ESS)``, 0.006 for an effective sample size of 4000."""

PERIODIC_SUMMARY_MIN_RESULTANT = 0.5
"""Resultant length below which a periodic posterior is not located.

The resultant length is the modulus of the weighted mean of
``exp(2 pi i (value - lower) / period)``; for a wrapped normal of period pi it
is ``exp(-2 sigma**2)``, so 0.5 means sigma = 0.59 rad. Below it the
summary is still taken on the branch of the posterior, but its flag
``constrained`` is False: the posterior is spread over the period, and its
median and interval locate nothing. A convention, not a calibration."""


def periodic_resultant_length(
    values: np.ndarray,
    weights: np.ndarray,
    *,
    period: float,
    lower: float,
) -> float:
    """Return the resultant length of weighted periodic values, in [0, 1]."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    phase = 2.0 * np.pi * (values - lower) / period

    return float(
        np.abs(np.sum(weights * np.exp(1j * phase))) / np.sum(weights)
    )


def _periodic_cut(
    values: np.ndarray,
    weights: np.ndarray,
    *,
    period: float,
    lower: float,
) -> float | None:
    """Return the phase at which to cut a periodic posterior, or None.

    None means that the shortest arc holding ``1 - tolerance`` of the weight
    does not cross the end of the declared range, so the range is already a
    contiguous branch of the posterior.
    """
    phases = np.mod(np.asarray(values, dtype=float) - lower, period)
    order = np.argsort(phases, kind="stable")
    phases = phases[order]
    weights = np.asarray(weights, dtype=float)[order]
    weights = weights / np.sum(weights)
    size = phases.size

    # Arcs that start at each sample, on the circle unrolled twice.
    unrolled = np.concatenate((phases, phases + period))
    cumulative = np.concatenate(([0.0], np.cumsum(np.concatenate((weights, weights)))))
    needed = 1.0 - PERIODIC_SUMMARY_MASS_TOLERANCE
    ends = np.searchsorted(
        cumulative, cumulative[:size] + needed - 1e-15, side="left"
    )
    ends = np.clip(ends - 1, np.arange(size), np.arange(size) + size - 1)
    lengths = unrolled[ends] - unrolled[:size]
    start = int(np.argmin(lengths))
    end = int(ends[start])

    if unrolled[end] < period:
        return None

    gap_start = unrolled[end]
    gap_stop = unrolled[start] + period

    return float(np.mod(0.5 * (gap_start + gap_stop), period))


def _periodic_branch(
    values: np.ndarray,
    weights: np.ndarray,
    *,
    period: float,
    lower: float,
) -> tuple[np.ndarray, float, float] | None:
    """Return the values on the branch of a periodic posterior, or None.

    The values are unrolled on the contiguous branch that starts at the cut
    of :func:`_periodic_cut`. The second item is the median of the branch
    moved into the declared range, and the third the shift that moves the
    branch onto it. None means that the declared range is already that
    branch.
    """
    cut = _periodic_cut(values, weights, period=period, lower=lower)

    if cut is None:
        return None

    start = lower + cut
    branch = start + np.mod(values - start, period)
    unwrapped = weighted_quantile(branch, 0.50, weights)
    median = lower + float(np.mod(unwrapped - lower, period))

    # The modulo of a value a rounding error below lower gives lower + period.
    if median >= lower + period:
        median -= period

    return branch, median, median - unwrapped


def _require_weighted_samples(values: np.ndarray, weights: np.ndarray) -> None:
    """Apply the checks of :func:`weighted_quantile` to samples and weights."""
    if values.shape != weights.shape:
        raise ValueError("Values and weights must have the same shape.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Values must be finite.")

    if not np.all(np.isfinite(weights)):
        raise ValueError("Weights must be finite.")

    if np.any(weights < 0):
        raise ValueError("Weights must be non-negative.")

    with np.errstate(over="ignore"):
        total = np.sum(weights)

    if not total > 0:
        raise ValueError("Weights must have positive total weight.")

    if not np.isfinite(total):
        raise ValueError(
            "The total weight overflows to infinity; rescale the weights."
        )


def periodic_branch_values(
    values: np.ndarray,
    weights: np.ndarray,
    *,
    period: float,
    lower: float,
) -> np.ndarray:
    """Return periodic samples on the branch of their weighted median.

    The branch is that of :func:`posterior_summary`: the circle is cut
    opposite the shortest arc that holds at least
    ``1 - PERIODIC_SUMMARY_MASS_TOLERANCE`` of the weight, and the samples are
    moved by whole periods onto the contiguous branch whose weighted median
    lies in the declared range ``[lower, lower + period)``. Any linear
    statistic of the returned samples, such as their weighted mean or an
    interval of other levels, is then taken on the same branch as the
    summary, whatever the resultant length.

    Parameters
    ----------
    values : ndarray
        Posterior samples of the periodic parameter.
    weights : ndarray
        Normalized or unnormalized posterior weights.
    period, lower : float
        The period and the lower end of the declared range.

    Returns
    -------
    ndarray
        The samples on the branch. They equal ``values`` when the declared
        range is already that branch.

    Raises
    ------
    ValueError
        If the period is not finite and positive or ``lower`` is not finite,
        or if the samples and weights fail the checks of
        :func:`weighted_quantile`: different shapes, a value or a weight that
        is not finite, a negative weight, or a total weight that is not
        positive and finite.
    """
    if not np.isfinite(period) or period <= 0.0 or not np.isfinite(lower):
        raise ValueError("period must be finite and positive, lower finite.")

    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    _require_weighted_samples(values, weights)
    branch = _periodic_branch(values, weights, period=period, lower=lower)

    if branch is None:
        return values

    unrolled, _, shift = branch

    return unrolled + shift


def posterior_summary(
    values: np.ndarray,
    weights: np.ndarray,
    *,
    period: float | None = None,
    lower: float | None = None,
):
    """Compute standard posterior summary statistics.

    Parameters
    ----------
    values : ndarray
        Posterior samples.
    weights : ndarray
        Normalized or unnormalized posterior weights.
    period, lower : float, optional
        For a periodic parameter whose prior is uniform over one period, the
        period and the lower end of the declared range ``[lower, lower +
        period)``. Both or neither.

    Returns
    -------
    dict
        Dictionary containing the 16th percentile (``q16``), median
        (``median``), and 84th percentile (``q84``). For a periodic
        parameter it also holds ``period``, ``resultant_length`` and the
        boolean ``constrained``.

    Notes
    -----
    A periodic posterior can straddle the end of its declared range, where
    linear quantiles are meaningless. Its circle is then cut opposite the
    shortest arc that holds at least ``1 - PERIODIC_SUMMARY_MASS_TOLERANCE``
    of the weight, and the quantiles are taken on that contiguous branch.
    The median is reported in the declared range, and ``q16`` and ``q84``
    on the branch of the median, so ``q16 <= median <= q84`` always holds and
    a bound may lie outside the declared range by less than one period. When
    that arc does not cross the end of the range, the range is already the
    branch and the linear quantiles on it are reported, unchanged.
    :func:`periodic_branch_values` gives the samples on the same branch, for
    other statistics.

    ``constrained`` is a flag only: it is False exactly when the resultant
    length is below ``PERIODIC_SUMMARY_MIN_RESULTANT``, a posterior spread
    over the period whose median and interval locate nothing, and True
    otherwise. The summary is taken on the branch either way. A linear
    summary has no ``constrained``.
    """
    if (period is None) != (lower is None):
        raise ValueError("Give both period and lower, or neither.")

    if period is not None:
        return _periodic_posterior_summary(
            values, weights, period=float(period), lower=float(lower)
        )

    return {
        "q16": weighted_quantile(
            values,
            0.16,
            weights,
        ),
        "median": weighted_quantile(
            values,
            0.50,
            weights,
        ),
        "q84": weighted_quantile(
            values,
            0.84,
            weights,
        ),
    }


def _periodic_posterior_summary(
    values: np.ndarray,
    weights: np.ndarray,
    *,
    period: float,
    lower: float,
) -> dict[str, float | bool]:
    """Summarize a periodic parameter; see :func:`posterior_summary`."""
    if not np.isfinite(period) or period <= 0.0 or not np.isfinite(lower):
        raise ValueError("period must be finite and positive, lower finite.")

    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    linear = posterior_summary(values, weights)
    resultant = periodic_resultant_length(
        values, weights, period=period, lower=lower
    )
    constrained = not resultant < PERIODIC_SUMMARY_MIN_RESULTANT
    summary = {
        **linear,
        "period": period,
        "resultant_length": resultant,
        "constrained": constrained,
    }

    branch = _periodic_branch(values, weights, period=period, lower=lower)

    if branch is None:
        return summary

    unrolled, median, shift = branch

    return {
        "q16": weighted_quantile(unrolled, 0.16, weights) + shift,
        "median": median,
        "q84": weighted_quantile(unrolled, 0.84, weights) + shift,
        "period": period,
        "resultant_length": resultant,
        "constrained": constrained,
    }
