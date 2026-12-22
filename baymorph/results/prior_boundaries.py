"""Posterior diagnostics for contact with declared prior boundaries."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from baymorph.fitting.parameters import Parameter
from baymorph.fitting.priors import (
    LogUniformPrior,
    NormalPrior,
    Prior,
    UniformPrior,
)
from baymorph.results.samples import PosteriorSamples
from baymorph.stats.weighted import weighted_quantile


# Below this posterior half-width in prior-measure coordinates the density
# comparison is not made: such a posterior is a point at the precision of the
# prior measure, and only the edge-mass test applies.
_MINIMUM_MEASURE_WIDTH = 1.0e-12

NORMAL_PRIOR_CONFLICT_SIGMA = 7.0
"""Distance from the mean of a normal prior, in units of its standard
deviation, beyond which posterior weight signals a prior-data conflict.

The unit-cube transform of :class:`~baymorph.fitting.priors.NormalPrior`,
which Nautilus, Dynesty and the fast mode use, reaches only 8.21 standard
deviations above the mean, and above about 8 it attains only a few, coarsely
spaced values. Seven standard deviations lie below that reach, so the flag
fires before the tail where the transform is quantized. Under the prior
itself, the weight beyond 7 standard deviations is 1.3e-12 on each side."""


def _normal_prior_conflict(
    values: np.ndarray,
    weights: np.ndarray,
    prior: NormalPrior,
    *,
    mass_threshold: float,
) -> dict[str, Any] | None:
    """Measure the posterior weight in the far tails of a normal prior.

    Returns the weighted posterior mass below ``mean - k * sigma`` and above
    ``mean + k * sigma``, ``k`` being :data:`NORMAL_PRIOR_CONFLICT_SIGMA`, and
    whether either reaches ``mass_threshold``, or None when no sample has a
    valid value and a positive weight. Samples and weights are kept as in the
    boundary tests.
    """
    samples = np.asarray(values, dtype=float)
    valid = ~np.isnan(samples) & np.isfinite(weights) & (weights >= 0.0)
    valid_weight = float(np.sum(weights[valid]))

    if valid_weight <= 0.0:
        return None

    normalized = weights[valid] / valid_weight
    kept = samples[valid]
    reach = NORMAL_PRIOR_CONFLICT_SIGMA * prior.sigma
    lower_mass = float(np.sum(normalized[kept < prior.mean - reach]))
    upper_mass = float(np.sum(normalized[kept > prior.mean + reach]))

    return {
        "prior_type": "normal",
        "mean": prior.mean,
        "sigma": prior.sigma,
        "lower_tail_mass": lower_mass,
        "upper_tail_mass": upper_mass,
        "prior_data_conflict": bool(
            lower_mass >= mass_threshold or upper_mass >= mass_threshold
        ),
    }


def _parsed_prior(
    parameter_name: str,
    prior: Mapping[str, Any],
) -> Prior:
    """Parse one prior configuration with the parser of the fit."""
    # Imported here: the prior parser belongs to the configuration layer,
    # which itself imports the result containers.
    from baymorph.pipeline.prior_config import parse_prior_config

    try:
        return parse_prior_config(
            prior
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            f"The prior of parameter {parameter_name!r} cannot be audited "
            f"because the fit would not accept it: {error}"
        ) from error


def _prior_measure_positions(
    values: np.ndarray,
    prior: Prior,
) -> np.ndarray | None:
    """Map samples to their position in a supported prior measure.

    Position 0 is the lower bound and position 1 the upper bound. A sample
    below or above the support maps below 0 or above 1; a non-positive sample
    under a log-uniform prior maps to minus infinity.
    """
    samples = np.asarray(
        values,
        dtype=float,
    )

    if isinstance(
        prior,
        UniformPrior,
    ):
        return (
            samples
            - prior.lower
        ) / (
            prior.upper
            - prior.lower
        )

    if isinstance(
        prior,
        LogUniformPrior,
    ):
        positions = np.full(
            samples.shape,
            -np.inf,
            dtype=float,
        )
        positions[
            np.isnan(
                samples
            )
        ] = np.nan

        positive = (
            samples > 0.0
        )

        positions[
            positive
        ] = (
            np.log(
                samples[
                    positive
                ]
                / prior.lower
            )
            / np.log(
                prior.upper
                / prior.lower
            )
        )

        return positions

    return None


def _edge_density_ratios(
    positions: np.ndarray,
    weights: np.ndarray,
) -> tuple[float | None, float | None, float | None]:
    """Compare the posterior density at each bound with its peak density.

    Parameters
    ----------
    positions : ndarray
        Sample positions in prior-measure coordinates.
    weights : ndarray
        Normalized non-negative sample weights.

    Returns
    -------
    tuple
        The lower-edge ratio, the upper-edge ratio and the bin width in
        prior-measure coordinates, or three ``None`` when the posterior inside
        the support is narrower than the precision of the comparison.

    Notes
    -----
    The bin width is half the weighted 16-84 % half-width of the posterior in
    prior-measure coordinates, so it scales with the posterior and not with
    the prior. For each bound the support is cut into bins of that width
    starting at the bound (the last bin absorbs the remainder), and the ratio
    is the weighted density of the bin at the bound divided by the largest
    bin density.
    """
    inside = (
        (
            positions
            >= 0.0
        )
        & (
            positions
            <= 1.0
        )
    )
    inside_weight = float(
        np.sum(
            weights[
                inside
            ]
        )
    )

    if inside_weight <= 0.0:
        return None, None, None

    measure = positions[
        inside
    ]
    measure_weights = (
        weights[
            inside
        ]
        / inside_weight
    )

    half_width = 0.5 * (
        weighted_quantile(
            measure,
            0.84,
            measure_weights,
        )
        - weighted_quantile(
            measure,
            0.16,
            measure_weights,
        )
    )

    if not half_width > _MINIMUM_MEASURE_WIDTH:
        return None, None, None

    bin_width = 0.5 * half_width
    full_bins = int(
        math.floor(
            1.0
            / bin_width
        )
    )
    last_width = (
        1.0
        - (
            full_bins
            - 1
        )
        * bin_width
    )

    ratios = []

    for distance in (
        measure,
        1.0 - measure,
    ):
        index = np.minimum(
            np.floor(
                distance
                / bin_width
            ),
            full_bins - 1,
        ).astype(
            np.int64
        )
        occupied, inverse = np.unique(
            index,
            return_inverse=True,
        )
        density = np.bincount(
            inverse,
            weights=measure_weights,
        ) / np.where(
            occupied
            == full_bins - 1,
            last_width,
            bin_width,
        )
        edge_density = (
            float(
                density[
                    0
                ]
            )
            if occupied[
                0
            ]
            == 0
            else 0.0
        )

        ratios.append(
            edge_density
            / float(
                np.max(
                    density
                )
            )
        )

    return (
        ratios[
            0
        ],
        ratios[
            1
        ],
        float(
            bin_width
        ),
    )


def prior_bounds(
    priors: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[float]]:
    """Return the lower and the upper bound of every prior that has them.

    Parameters
    ----------
    priors : mapping
        Prior configurations keyed by parameter name, those of
        :func:`audit_posterior_prior_boundaries`.

    Returns
    -------
    dict
        ``[lower, upper]`` of each parameter, as the fit reads them. A normal
        prior has no bounds, and those of a prior relative to an unresolved
        reference are not known: neither has an entry.
    """
    bounds = {}

    for name, prior in priors.items():
        if prior.get("relative_to") is not None:
            continue

        parsed = _parsed_prior(name, prior)

        if hasattr(parsed, "lower"):
            bounds[name] = [parsed.lower, parsed.upper]

    return bounds


def audit_posterior_prior_boundaries(
    posterior: PosteriorSamples,
    priors: Mapping[str, Mapping[str, Any]],
    *,
    periods: Mapping[str, float] | None = None,
    edge_fraction: float = 1.0e-3,
    mass_threshold: float = 1.0e-2,
    density_ratio_threshold: float = math.exp(-2.0),
) -> dict[str, Any]:
    """Measure weighted posterior mass near supported prior boundaries.

    Parameters
    ----------
    posterior : PosteriorSamples
        Weighted backend-neutral posterior samples.
    priors : mapping
        Prior configurations keyed by model parameter name. Each prior is
        read by the parser of the fit, so a bound written as a numeric
        string (for instance ``"5e3"`` from YAML) is the number it denotes.
    periods : mapping, optional
        Declared periods of the periodic parameters, keyed by name. A
        parameter whose prior is uniform over exactly one period has no
        boundary and is not audited.
    edge_fraction : float, default=1e-3
        Width of each inspected edge in prior-measure coordinates.
    mass_threshold : float, default=1e-2
        Posterior-mass threshold of the edge-mass test, and of each tail of
        the prior-data-conflict test of a normal prior.
    density_ratio_threshold : float, default=exp(-2)
        Threshold of the edge-density test, on the ratio of the posterior
        density at a bound to its peak density.

    Returns
    -------
    dict
        JSON-compatible overall and per-parameter diagnostics.

    Raises
    ------
    TypeError
        If the posterior is not a :class:`PosteriorSamples` or a supplied
        prior is not a mapping.
    ValueError
        If a threshold is out of range or a prior is one the fit would not
        accept.

    Notes
    -----
    Positions are measured in the coordinates of the prior measure: linear
    for a uniform prior, logarithmic for a log-uniform one. A parameter is
    flagged when posterior mass lies outside the support, when at least
    ``mass_threshold`` of the weighted mass lies within ``edge_fraction`` of
    a bound (the edge-mass test), or when the posterior density next to a
    bound reaches ``density_ratio_threshold`` times its peak density (the
    edge-density test). The density test compares the posterior with itself,
    in bins of half its weighted 16-84 % half-width, so it does not depend on
    how wide the posterior is relative to the prior: a posterior cut by a
    bound, rising towards it, or as broad as the prior is flagged at any
    width. With the default threshold, a Gaussian marginal is flagged when
    its mode lies within about 2.3 standard deviations of a bound (the bins
    average the density over a quarter of a standard deviation).

    A parameter that cannot be audited (no prior, a prior relative to an
    unresolved reference, a full-period prior of a periodic parameter, or a
    prior type without a bounded uniform measure) is listed with the reason
    under ``not_evaluated_parameters``; it is never dropped silently.

    A boundary-contact status does not make the numerical evidence undefined.
    It indicates that posterior summaries and evidence interpretation may be
    sensitive to the declared prior support.

    A normal prior has no bound, so it stays under
    ``not_evaluated_parameters`` for the boundary tests; it gets instead a
    symmetric prior-data-conflict test, reported apart under
    ``prior_data_conflict`` with its own status (``"not_evaluated"`` when no
    normal prior could be tested, ``"clear"``, or ``"prior_data_conflict"``)
    and its own flagged list; a normal prior without a sample of valid value
    and positive weight is listed under its ``not_evaluated_parameters``.
    The weighted posterior mass below
    ``mean - 7 sigma`` and the mass above ``mean + 7 sigma``
    (:data:`NORMAL_PRIOR_CONFLICT_SIGMA`) are recorded, and the parameter is
    flagged when either reaches ``mass_threshold``, the per-side rule of the
    edge-mass test. The test fires before the posterior reaches the end of
    the unit-cube transform of the normal prior, +8.21 standard deviations
    (see :class:`~baymorph.fitting.priors.NormalPrior`), where that transform
    is quantized.
    """
    if not isinstance(
        posterior,
        PosteriorSamples,
    ):
        raise TypeError(
            "posterior must be a PosteriorSamples instance."
        )

    if not (
        0.0
        < edge_fraction
        < 0.5
    ):
        raise ValueError(
            "edge_fraction must lie in (0, 0.5)."
        )

    if not (
        0.0
        < mass_threshold
        <= 1.0
    ):
        raise ValueError(
            "mass_threshold must lie in (0, 1]."
        )

    if not (
        0.0
        < density_ratio_threshold
        <= 1.0
    ):
        raise ValueError(
            "density_ratio_threshold must lie in (0, 1]."
        )

    periods = (
        {}
        if periods is None
        else dict(
            periods
        )
    )

    parameter_diagnostics: dict[str, dict[str, Any]] = {}
    flagged_parameters: list[str] = []
    not_evaluated: dict[str, str] = {}
    conflict_parameters: dict[str, dict[str, Any]] = {}
    conflict_flagged: list[str] = []
    conflict_not_evaluated: dict[str, str] = {}

    for column, parameter_name in enumerate(
        posterior.parameter_names
    ):
        prior_name = parameter_name

        prior = priors.get(
            prior_name
        )

        if prior is None:
            not_evaluated[
                parameter_name
            ] = "no prior was supplied"
            continue

        if not isinstance(
            prior,
            Mapping,
        ):
            raise TypeError(
                f"The prior of parameter {parameter_name!r} must be a "
                "mapping."
            )

        if prior.get(
            "relative_to"
        ) is not None:
            not_evaluated[
                parameter_name
            ] = (
                "the prior is relative to a reference that was not resolved "
                "to absolute coordinates"
            )
            continue

        parsed_prior = _parsed_prior(
            parameter_name,
            prior,
        )

        if (
            parameter_name in periods
            and Parameter(
                parameter_name,
                prior=parsed_prior,
                period=periods[
                    parameter_name
                ],
            ).is_cyclic
        ):
            not_evaluated[
                parameter_name
            ] = (
                "the prior is uniform over one full period of a periodic "
                "parameter, so its bounds are not boundaries"
            )
            continue

        positions = _prior_measure_positions(
            posterior.samples[
                :,
                column,
            ],
            parsed_prior,
        )

        if positions is None:
            if isinstance(parsed_prior, NormalPrior):
                conflict = _normal_prior_conflict(
                    posterior.samples[:, column],
                    posterior.weights,
                    parsed_prior,
                    mass_threshold=mass_threshold,
                )

                if conflict is None:
                    conflict_not_evaluated[parameter_name] = (
                        "no sample has a valid value and a positive weight"
                    )
                else:
                    conflict_parameters[parameter_name] = {
                        "prior_name": prior_name,
                        **conflict,
                    }

                    if conflict["prior_data_conflict"]:
                        conflict_flagged.append(parameter_name)

            not_evaluated[
                parameter_name
            ] = (
                f"a {type(parsed_prior).__name__} has no bounded uniform "
                "measure to audit"
            )
            continue

        valid = (
            ~np.isnan(
                positions
            )
            & np.isfinite(
                posterior.weights
            )
            & (
                posterior.weights
                >= 0.0
            )
        )

        valid_weight = float(
            np.sum(
                posterior.weights[
                    valid
                ]
            )
        )

        if valid_weight <= 0.0:
            not_evaluated[
                parameter_name
            ] = "no sample has a valid value and a positive weight"
            continue

        normalized_weights = (
            posterior.weights[
                valid
            ]
            / valid_weight
        )
        valid_positions = positions[
            valid
        ]

        lower_mass = float(
            np.sum(
                normalized_weights[
                    valid_positions
                    <= edge_fraction
                ]
            )
        )
        upper_mass = float(
            np.sum(
                normalized_weights[
                    valid_positions
                    >= (
                        1.0
                        - edge_fraction
                    )
                ]
            )
        )
        outside_mass = float(
            np.sum(
                normalized_weights[
                    (
                        valid_positions
                        < 0.0
                    )
                    | (
                        valid_positions
                        > 1.0
                    )
                ]
            )
        )

        (
            lower_ratio,
            upper_ratio,
            bin_width,
        ) = _edge_density_ratios(
            valid_positions,
            normalized_weights,
        )

        density_contact = any(
            ratio is not None
            and ratio
            >= density_ratio_threshold
            for ratio in (
                lower_ratio,
                upper_ratio,
            )
        )

        boundary_contact = bool(
            lower_mass
            >= mass_threshold
            or upper_mass
            >= mass_threshold
            or outside_mass
            > 0.0
            or density_contact
        )

        parameter_diagnostics[
            parameter_name
        ] = {
            "prior_name": prior_name,
            "prior_type": str(
                prior.get(
                    "type",
                    "uniform",
                )
            ),
            "lower_edge_mass": lower_mass,
            "upper_edge_mass": upper_mass,
            "outside_prior_mass": outside_mass,
            "lower_edge_density_ratio": lower_ratio,
            "upper_edge_density_ratio": upper_ratio,
            "density_bin_width": bin_width,
            "boundary_contact": boundary_contact,
        }

        if boundary_contact:
            flagged_parameters.append(
                parameter_name
            )

    if not parameter_diagnostics:
        status = "not_evaluated"
    elif flagged_parameters:
        status = "boundary_contact"
    else:
        status = "clear"

    if not conflict_parameters:
        conflict_status = "not_evaluated"
    elif conflict_flagged:
        conflict_status = "prior_data_conflict"
    else:
        conflict_status = "clear"

    return {
        "status": status,
        "edge_fraction": float(
            edge_fraction
        ),
        "mass_threshold": float(
            mass_threshold
        ),
        "density_ratio_threshold": float(
            density_ratio_threshold
        ),
        "flagged_parameters": flagged_parameters,
        "evidence_prior_sensitivity_warning": bool(
            flagged_parameters
        ),
        "parameters": parameter_diagnostics,
        "not_evaluated_parameters": not_evaluated,
        "prior_data_conflict": {
            "status": conflict_status,
            "sigma_multiple": float(NORMAL_PRIOR_CONFLICT_SIGMA),
            "mass_threshold": float(mass_threshold),
            "flagged_parameters": conflict_flagged,
            "parameters": conflict_parameters,
            "not_evaluated_parameters": conflict_not_evaluated,
        },
    }


def prior_boundary_warning_messages(
    diagnostics: Mapping[str, Any],
) -> list[str]:
    """Return the warnings that a fit raises for its prior-boundary audit.

    Parameters
    ----------
    diagnostics : mapping
        Diagnostics returned by :func:`audit_posterior_prior_boundaries`.

    Returns
    -------
    list of str
        The message on contact with a declared prior bound when the status
        is ``"boundary_contact"``, then the message on a prior-data conflict
        of a normal prior when the status under ``prior_data_conflict`` is
        ``"prior_data_conflict"``; each names the flagged parameters. The
        list is empty when neither holds. A fit raises each message as a
        :class:`RuntimeWarning`.
    """
    messages = []

    if diagnostics["status"] == "boundary_contact":
        flagged = ", ".join(diagnostics["flagged_parameters"])

        messages.append(
            "Posterior contact with a declared prior boundary "
            f"was detected for: {flagged}. Posterior summaries "
            "and Bayesian-evidence interpretation may be "
            "sensitive to the declared prior support."
        )

    conflict = diagnostics["prior_data_conflict"]

    if conflict["status"] == "prior_data_conflict":
        flagged = ", ".join(conflict["flagged_parameters"])

        messages.append(
            f"A prior-data conflict was detected for: {flagged}. At "
            f"least {conflict['mass_threshold']:g} of the posterior "
            f"weight lies more than {conflict['sigma_multiple']:g} "
            "standard deviations from the mean of the normal prior, so "
            "the data contradict the declared prior: posterior summaries "
            "and Bayesian-evidence interpretation depend on it. "
            "Nautilus, Dynesty and the fast mode reach no further than "
            "8.21 standard deviations above the mean."
        )

    return messages
