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
    weights this is the ``"hazen"`` method of :func:`numpy.quantile`.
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

    sorter = np.argsort(values)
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


def posterior_summary(
    values: np.ndarray,
    weights: np.ndarray,
):
    """Compute standard posterior summary statistics.

    Parameters
    ----------
    values : ndarray
        Posterior samples.
    weights : ndarray
        Normalized or unnormalized posterior weights.

    Returns
    -------
    dict
        Dictionary containing the 16th percentile (``q16``), median
        (``median``), and 84th percentile (``q84``).
    """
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