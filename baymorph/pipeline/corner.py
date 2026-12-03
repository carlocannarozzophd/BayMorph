"""Corner-plot diagnostic workflow."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from baymorph.models.geometry import parameter_periods
from baymorph.pipeline.image_preparation import (
    load_image_preparation_products,
)
from baymorph.pipeline.multi_observation_config import (
    build_multi_observation_parameter_layout,
)
from baymorph.pipeline.multi_observation_outputs import (
    multi_observation_paths,
)
from baymorph.pipeline.outputs import (
    pipeline_paths,
    simulation_truth_path,
)
from baymorph.pipeline.diagnostics_common import (
    fit_diagnostic_title as _fit_diagnostic_title,
    posterior_samples,
    resolve_diagnostic_config,
)
from baymorph.pipeline.prior_config import (
    parse_prior_config,
    prior_config_for_parameter,
)
from baymorph.plotting import corner_plot
from baymorph.results.samples import PosteriorSamples


_posterior_samples = posterior_samples

_DEPENDENT_COUPLINGS = (
    "hierarchical",
    "wavelength",
)


def _joint_corner_posterior(
    config: Mapping[str, Any],
    posterior,
) -> PosteriorSamples | None:
    """Return the joint posterior drawn by the corner plot, if it differs.

    A hierarchical or wavelength-coupled parameter is sampled through a
    correlation, ``<name>__rho`` or ``<name>__rstar``, and one latent
    coordinate per image, ``<name>__z__<image>``. The corner plot draws
    instead its value in each image, named ``<name>__<image>`` like an
    independent parameter, in place of those coordinates. The values are
    mapped sample by sample through the routing the likelihood evaluated,
    :meth:`MultiObservationParameterLayout.physical_posterior`, and keep the
    weights of the joint posterior. Every other column is unchanged.

    Returns
    -------
    PosteriorSamples or None
        The weighted posterior to draw, or None when the layout of
        ``config`` has no hierarchical or wavelength-coupled parameter, so
        that the sampled posterior is drawn as it is.
    """
    layout = build_multi_observation_parameter_layout(
        config
    )

    sampled_coordinates = {}

    for specification in layout.specifications:
        if specification.coupling not in _DEPENDENT_COUPLINGS:
            continue

        dependence_name = (
            layout.correlation_name(
                specification.name
            )
            if specification.coupling == "hierarchical"
            else layout.reference_correlation_name(
                specification.name
            )
        )

        sampled_coordinates[
            dependence_name
        ] = specification.name

        for observation in layout.observations:
            sampled_coordinates[
                layout.latent_name(
                    specification.name,
                    observation,
                )
            ] = specification.name

    if not sampled_coordinates:
        return None

    weighted = getattr(
        posterior,
        "posterior",
        posterior,
    )

    physical = layout.physical_posterior(
        weighted
    )

    names = []
    columns = []
    drawn = set()

    for column, name in enumerate(
        weighted.parameter_names
    ):
        parameter = sampled_coordinates.get(
            name
        )

        if parameter is None:
            names.append(
                name
            )
            columns.append(
                weighted.samples[
                    :,
                    column,
                ]
            )
            continue

        if parameter in drawn:
            continue

        drawn.add(
            parameter
        )

        for observation in layout.observations:
            values = physical[
                observation
            ]
            names.append(
                layout.global_name(
                    parameter,
                    observation,
                )
            )
            columns.append(
                values.samples[
                    :,
                    values.parameter_names.index(
                        parameter
                    ),
                ]
            )

    return PosteriorSamples(
        samples=np.column_stack(
            columns
        ),
        weights=weighted.weights,
        parameter_names=names,
        log_likelihood=weighted.log_likelihood,
        log_prior=weighted.log_prior,
    )


def _truth_on_prior_period(
    value: float,
    *,
    name: str,
    period: float,
    priors: Mapping[str, Any],
) -> float:
    """Return a periodic truth on the period that starts at its prior bound.

    A parameter with a declared period, such as a position angle, describes
    the same model at ``value + k * period``; the posterior lies on the
    branch of the declared prior. The truth is moved onto
    ``[lower, lower + period)``, ``lower`` being the lower bound of that
    prior, so that it is marked where the posterior of a correct recovery
    lies. A value already in that interval is returned unchanged, bit for
    bit; a prior without a lower bound leaves the value as given.

    Raises
    ------
    ValueError
        If the prior of the parameter is missing or cannot be parsed.
    """
    try:
        prior = parse_prior_config(
            prior_config_for_parameter(
                name,
                priors,
            )
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            f"The simulation truth of the periodic parameter {name!r} cannot "
            "be placed on the period of its prior: "
            f"{error}"
        ) from error

    lower = getattr(
        prior,
        "lower",
        None,
    )

    if lower is None or lower <= value < lower + period:
        return value

    offset = (value - lower) % period

    # The remainder of a value just below the lower bound can round up to the
    # period itself, which would land on the excluded upper end.
    if offset >= period:
        offset -= period

    return lower + offset


def _simulation_truth_vector(
    config: Mapping[str, Any],
    parameter_names,
    *,
    model_name: str,
) -> list[float | None] | None:
    """Return simulation truth aligned to the sampled parameter order.

    The persisted ``truth.json`` already stores values in fitted parameter
    names and units, so no unit conversion happens here. Two quantities are
    deliberately not mapped onto sampled parameters:

    ``sky``
        The simulated sky plateau is removed during image preparation. The
        sampled ``background_level`` is the residual background of the
        prepared image, not the simulated sky, so marking it with the sky
        truth would be scientifically wrong.

    absent names
        Any sampled parameter without a truth entry stays ``None`` and is
        left unmarked.

    Truth ``x0``/``y0`` are full-image coordinates while sampled positions are
    cutout coordinates, so the prepared cutout origin is subtracted.

    A parameter for which ``model_name`` declares a period, such as a
    position angle, has its truth moved onto the period that starts at the
    lower bound of its prior in ``fit.priors``, where the posterior lies.

    Returns
    -------
    list or None
        Truth values ordered as ``parameter_names``, or None when the run has
        no persisted simulation truth or none of its values are usable.
    """
    truth_path = simulation_truth_path(
        config
    )

    if not truth_path.is_file():
        return None

    with truth_path.open() as stream:
        payload = json.load(
            stream
        )

    truth = payload.get(
        "truth",
        {},
    )

    if not isinstance(
        truth,
        Mapping,
    ):
        raise TypeError(
            f"Simulation truth in {truth_path} must be a mapping."
        )

    truth = {
        key: value
        for key, value in truth.items()
        if key != "sky"
    }

    image_products = load_image_preparation_products(
        config
    )
    cutout_bounds = image_products.cutout_bounds

    if cutout_bounds is None:
        raise ValueError(
            "Prepared products are missing cutout_bounds, so simulation "
            "truth cannot be transformed into fitting coordinates."
        )

    origin = {
        "x0": float(
            cutout_bounds["xmin"]
        ),
        "y0": float(
            cutout_bounds["ymin"]
        ),
    }

    periods = parameter_periods(
        model_name
    )
    model_priors = (
        config.get("fit", {})
        .get("priors", {})
        .get(model_name, {})
    )

    values: list[float | None] = []

    for name in parameter_names:
        if name not in truth:
            values.append(
                None
            )
            continue

        value = float(
            truth[name]
        ) - origin.get(
            name,
            0.0,
        )

        if name in periods:
            value = _truth_on_prior_period(
                value,
                name=name,
                period=periods[name],
                priors=model_priors,
            )

        values.append(
            value
        )

    if all(
        value is None
        for value in values
    ):
        return None

    return values


def _resolve_corner_config(
    config: str | Path | Mapping[str, Any],
    *,
    base_dir: str | Path | None = None,
) -> tuple[dict[str, Any], bool]:
    """Resolve a diagnostic configuration and identify its workflow mode."""
    resolved_config, is_multi_observation, _ = resolve_diagnostic_config(
        config,
        base_dir=base_dir,
    )

    return (
        resolved_config,
        is_multi_observation,
    )


def run_corner_diagnostics(
    config,
    fit_results,
    *,
    base_dir: str | Path | None = None,
):
    """Generate and save corner plots for fitted BayMorph models.

    Single-observation fits use the established pipeline output tree.
    Multi-observation fits write one corner plot for the single joint
    posterior into the joint analysis output tree; a hierarchical or
    wavelength-coupled parameter is drawn as its value in each image,
    ``<name>__<image>``, with the weights of the joint posterior.

    A drawn parameter recorded under ``diagnostics["periodic_parameters"]``
    of the result has its median and its one-sigma interval taken on the
    branch of its posterior; see :func:`baymorph.plotting.corner_plot`.

    Parameters
    ----------
    config : dict, str, or pathlib.Path
        Pipeline or joint multi-observation configuration.
    fit_results : RealFitProducts, MultiObservationFitProducts, or dict
        Fit products associated with the configuration.
    base_dir : str, pathlib.Path, or None, optional
        Folder against which the relative ``config_path`` of each
        observation is resolved when ``config`` is a joint configuration
        given as a mapping, usually the folder of the joint YAML file.
        Required for such a mapping and refused with a configuration path,
        which resolves against its own folder. The corner plot itself
        reads no observation configuration.
    """
    resolved_config, is_multi_observation = (
        _resolve_corner_config(
            config,
            base_dir=base_dir,
        )
    )

    if is_multi_observation:
        paths = multi_observation_paths(
            resolved_config
        )["fits"]
    else:
        paths = pipeline_paths(
            resolved_config
        )["fits"]

    if not isinstance(
        fit_results,
        dict,
    ):
        fit_results = {
            fit_results.model_name: fit_results,
        }

    for model_name, fit in fit_results.items():
        if fit.posterior is None:
            continue

        samples = _posterior_samples(
            fit.posterior
        )
        parameter_names = fit.posterior.parameter_names

        if is_multi_observation:
            drawn = _joint_corner_posterior(
                resolved_config,
                fit.posterior,
            )

            if drawn is not None:
                samples = drawn.equal_weight_samples
                parameter_names = drawn.parameter_names

        fit_paths = paths[
            model_name
        ]

        fit_paths[
            "dir"
        ].mkdir(
            parents=True,
            exist_ok=True,
        )

        corner_kwargs = {
            "parameters": samples.T,
            "parameter_labels": parameter_names,
            "sigma": [
                1,
                2,
                3,
            ],
        }

        corner_kwargs[
            "title"
        ] = _fit_diagnostic_title(
            resolved_config,
            model_name,
        )

        if not is_multi_observation:
            # Multi-observation runs have one cutout origin per observation
            # and no single simulated truth, so they stay unmarked.
            truths = _simulation_truth_vector(
                resolved_config,
                fit.posterior.parameter_names,
                model_name=model_name,
            )

            if truths is not None:
                corner_kwargs[
                    "truths"
                ] = truths

        # The result records the period and the range of each periodic
        # parameter; a posterior without a result records none.
        periodic = (
            getattr(
                fit.posterior,
                "diagnostics",
                None,
            )
            or {}
        ).get(
            "periodic_parameters"
        ) or {}
        periods = [
            periodic.get(
                name
            )
            for name in parameter_names
        ]

        if any(
            period is not None
            for period in periods
        ):
            corner_kwargs[
                "periods"
            ] = periods

        fig, _, _ = corner_plot(
            **corner_kwargs
        )

        fig.savefig(
            fit_paths[
                "corner"
            ],
            bbox_inches="tight",
        )

        plt.close(
            fig
        )
