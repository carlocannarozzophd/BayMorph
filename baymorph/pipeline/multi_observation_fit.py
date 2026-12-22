"""Production workflow for joint multi-observation image inference."""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from baymorph.fitting import make_sampler
from baymorph.fitting.model_factories import ObservedModelFactory
from baymorph.fitting.multi_observation_problem import MultiObservationInferenceProblem
from baymorph.fitting.parameters import periodic_parameter_ranges
from baymorph.fitting.representations import RepresentationFactory
from baymorph.likelihood import ImageLikelihood, make_likelihood
from baymorph.likelihood.multi_observation import MultiObservationLikelihood
from baymorph.models.geometry import get_model_geometry
from baymorph.observation.geometry import slice_wcs_to_cutout
from baymorph.observation.model_parameter_transforms import SkyModelParameterTransform
from baymorph.pipeline.checkpoint_signing import (
    baymorph_source_signature as _baymorph_source_signature,
    canonical_json_sha256 as _canonical_json_sha256,
    checkpoint_array_signature as _checkpoint_array_signature,
    checkpoint_runtime_versions as _checkpoint_runtime_versions,
    checkpoint_signature_value as _checkpoint_signature_value,
    prepare_signed_sampler_checkpoint,
    prior_checkpoint_signature as _prior_checkpoint_signature,
    qualified_class_name as _qualified_class_name,
    runtime_psf_checkpoint_signature as _runtime_psf_checkpoint_signature,
    write_json_atomic as _write_json_atomic,
)
from baymorph.pipeline.config import (
    anchor_project_paths,
    load_config,
    resolve_likelihood_config,
)
from baymorph.pipeline.image_preparation import load_image_preparation_products
from baymorph.pipeline.likelihood_state import (
    RealFitLikelihoodState,
    prepare_real_fit_likelihood_state,
    require_complete_likelihood_normalization,
)
from baymorph.pipeline.multi_observation_noise import (
    estimate_cross_observation_noise_diagnostics,
    print_cross_observation_noise_diagnostics,
)
from baymorph.pipeline.multi_observation_outputs import (
    make_multi_observation_output_tree,
    multi_observation_paths,
)
from baymorph.pipeline.multi_observation_persistence import (
    save_multi_observation_fit_products,
)
from baymorph.pipeline.multi_observation_config import (
    _warn_untested_gaussian_fwhms,
    multi_observation_background_model,
    multi_observation_parameter_frame,
    multi_observation_posterior_priors,
    resolve_multi_observation_config,
)
from baymorph.pipeline.opening import read_observation_metadata
from baymorph.pipeline.outputs import remove_figures
from baymorph.pipeline.real_fit import _compute_fit_statistics, _load_psf_from_config
from baymorph.results import (
    InferenceResult,
    MultiObservationFitProducts,
    ObservationFitProducts,
)
from baymorph.results.prior_boundaries import (
    audit_posterior_prior_boundaries,
    prior_boundary_warning_messages,
    prior_bounds,
)


@dataclass(frozen=True)
class _MultiObservationBuildContext:
    """Internal products required by joint inference and fit diagnostics."""

    problem: MultiObservationInferenceProblem
    image_products: dict[str, Any]
    observation_configs: dict[str, dict[str, Any]]
    psfs: dict[str, Any]
    likelihoods: dict[str, ImageLikelihood]
    likelihood_states: dict[str, RealFitLikelihoodState]
    likelihood_configs: dict[str, dict[str, Any]]


def build_multi_observation_problem_from_config(
    config: str | Path | Mapping[str, Any],
) -> MultiObservationInferenceProblem:
    """Build a production multi-observation inference problem.

    Parameters
    ----------
    config : mapping, str, or pathlib.Path
        Joint multi-observation configuration or path to its YAML file.

    Returns
    -------
    MultiObservationInferenceProblem
        Fully constructed backend-neutral inference problem.

    Notes
    -----
    This function constructs the scientific inference problem but does not
    instantiate or execute an inference backend. It is therefore suitable
    for deterministic validation, likelihood inspection, and testing.
    """
    raw_config, base_dir = _load_multi_observation_config(config)

    return _build_multi_observation_problem(raw_config, base_dir=base_dir)


def _multi_observation_checkpoint_directory(
    raw_config: Mapping[str, Any], *, model_name: str
) -> Path | None:
    """Return the pipeline-managed checkpoint directory, if outputs are configured."""
    if "outputs" not in raw_config:
        return None

    return multi_observation_paths(raw_config)["fits"][model_name]["dir"]


def run_multi_observation_inference_from_config(
    config: str | Path | Mapping[str, Any],
) -> InferenceResult:
    """Run joint multi-observation inference.

    Pre-fit blank-sky cross-observation noise diagnostics are evaluated
    before the configured sampler is instantiated. These diagnostics are
    descriptive and never modify the likelihood automatically.
    """
    raw_config, base_dir = _load_multi_observation_config(config)

    fit_config = raw_config["fit"]
    model_name = fit_config["models"][0]

    context = _build_multi_observation_context(raw_config, base_dir=base_dir)

    _require_evidence_safe_likelihoods(fit_config=fit_config, context=context)

    noise_diagnostics = _estimate_pre_fit_noise_diagnostics(
        context=context, observation_configs=context.observation_configs
    )

    result = _run_multi_observation_inference(
        fit_config=fit_config,
        model_name=model_name,
        context=context,
        checkpoint_directory=_multi_observation_checkpoint_directory(
            raw_config, model_name=model_name
        ),
    )

    result.diagnostics["pre_fit_cross_observation_noise"] = noise_diagnostics

    return result


def run_multi_observation_fit_from_config(
    config: str | Path | Mapping[str, Any],
    *,
    require_outputs: bool = True,
) -> MultiObservationFitProducts:
    """Run a joint multi-observation analysis and build fit products.

    Pre-fit blank-sky cross-observation noise diagnostics are evaluated
    before sampling and stored in the canonical inference diagnostics.

    Parameters
    ----------
    config : str, pathlib.Path, or mapping
        Joint configuration, or the path of its YAML file.
    require_outputs : bool, default=True
        Require a valid ``outputs`` mapping before any work, so that the
        products of the fit are saved with their completion marker. With
        ``False`` a configuration without ``outputs`` is fitted in memory
        only: the products are returned and nothing is written.
    """
    raw_config, base_dir = _load_multi_observation_config(config)

    if require_outputs:
        try:
            multi_observation_paths(raw_config)
        except ValueError as exc:
            raise ValueError(
                f"{exc} Without it the joint fit would sample and save nothing. "
                "Declare outputs.root and outputs.analysis_name, or call "
                "run_multi_observation_fit_from_config with require_outputs=False "
                "to keep the result in memory only."
            ) from exc

    fit_config = raw_config["fit"]
    model_name = fit_config["models"][0]

    context = _build_multi_observation_context(raw_config, base_dir=base_dir)

    _require_evidence_safe_likelihoods(fit_config=fit_config, context=context)

    noise_diagnostics = _estimate_pre_fit_noise_diagnostics(
        context=context, observation_configs=context.observation_configs
    )

    outputs_configured = "outputs" in raw_config
    fit_paths = (
        multi_observation_paths(raw_config)["fits"][model_name]
        if outputs_configured
        else None
    )
    completion_path = None if fit_paths is None else fit_paths["complete"]

    if completion_path is not None:
        outputs_cfg = raw_config.get("outputs", {})

        if completion_path.exists() and not bool(outputs_cfg.get("overwrite", False)):
            raise FileExistsError(
                "A complete multi-observation fit already exists for "
                f"model {model_name!r}: {completion_path}. Use a new "
                "output namespace, or set outputs.overwrite=true "
                "explicitly."
            )

    if outputs_configured:
        _require_recordable_joint_config(raw_config, model_name)

    # The earlier completion marker and figures are removed only after the
    # problem, the signed checkpoint and the backend have been validated, so a
    # refused run leaves the earlier products byte-identical.
    inference_result = _run_multi_observation_inference(
        fit_config=fit_config,
        model_name=model_name,
        context=context,
        checkpoint_directory=(None if fit_paths is None else fit_paths["dir"]),
        before_sampling=(
            None
            if fit_paths is None
            else partial(
                _start_multi_observation_fit_output,
                raw_config,
                fit_paths=fit_paths,
            )
        ),
    )

    inference_result.diagnostics["pre_fit_cross_observation_noise"] = noise_diagnostics

    products = _build_multi_observation_fit_products(
        context=context, inference_result=inference_result, model_name=model_name
    )

    _audit_multi_observation_prior_boundaries(
        raw_config, context=context, products=products
    )

    if outputs_configured:
        save_multi_observation_fit_products(raw_config, products)

        _write_multi_observation_completion_marker(
            completion_path, model_name=model_name, config=raw_config, products=products
        )

    return products


def _audit_multi_observation_prior_boundaries(
    raw_config: Mapping[str, Any],
    *,
    context: _MultiObservationBuildContext,
    products: MultiObservationFitProducts,
) -> None:
    """Audit the joint posterior against its declared priors, as for one image.

    The audited posterior is the one the joint corner plot draws: every
    sampled column as it is, and each hierarchical or wavelength-coupled
    parameter as its value in each image, ``<name>__<image>``, in place of
    its correlation and latent coordinates. Each column is audited against
    its declared prior, with the period of its parameter in the frame of the
    fit (:func:`multi_observation_posterior_priors`). The diagnostics are
    stored under ``prior_boundary_diagnostics`` in the diagnostics of the
    joint posterior, with the bounds of the same priors under
    ``prior_bounds``, and the warnings of the fit of one image are raised.
    """
    layout = context.problem.parameter_layout
    priors, periods = multi_observation_posterior_priors(raw_config, layout)

    diagnostics = audit_posterior_prior_boundaries(
        layout.joint_physical_posterior(products.posterior.posterior),
        priors,
        periods=periods,
    )

    products.posterior.diagnostics["prior_boundary_diagnostics"] = diagnostics
    products.posterior.diagnostics["prior_bounds"] = prior_bounds(priors)

    for message in prior_boundary_warning_messages(diagnostics):
        warnings.warn(message, RuntimeWarning, stacklevel=2)


def _require_recordable_joint_config(
    config: Mapping[str, Any], model_name: str
) -> None:
    """Refuse a joint configuration that the completion marker cannot record.

    The marker records a digest of the whole joint configuration. A value it
    cannot take, such as a Python object passed as a native sampler option,
    would stop the run after the sampling and the saving of the products,
    with no marker; it is refused before any of them changes.
    """
    advice = (
        "Every entry must be a string, a finite number, a boolean, null, a "
        "list or a mapping with string keys. The fit was stopped before any "
        "of its products changed."
    )

    try:
        _checkpoint_signature_value(dict(config))
    except (TypeError, ValueError) as exc:
        raise type(exc)(
            f"The configuration of the joint fit of model {model_name!r} cannot "
            f"be recorded in its completion marker: {exc} {advice}"
        ) from exc

    try:
        yaml.safe_dump(dict(config))
    except yaml.YAMLError as exc:
        raise TypeError(
            f"The configuration of the joint fit of model {model_name!r} cannot "
            f"be written as YAML: {exc}. {advice}"
        ) from exc


def _start_multi_observation_fit_output(
    config: Mapping[str, Any], *, fit_paths: Mapping[str, Any]
) -> None:
    """Remove the marker and figures of an earlier joint fit and make the tree.

    Called after every identity and checkpoint check of the joint fit has
    passed and before the sampler starts. The diagnostic figures drawn from
    the earlier posterior, the corner plot of the model and the residual maps
    and radial profile of each observation, are removed in every figure
    format, as for the fit of one observation.
    """
    completion_path = fit_paths["complete"]

    if completion_path.exists():
        completion_path.unlink()

    remove_figures(
        [
            fit_paths["corner"],
            *(
                observation_paths[key]
                for observation_paths in fit_paths["observations"].values()
                for key in ("residual_plot", "radial_profile")
            ),
        ]
    )
    make_multi_observation_output_tree(config)


_CHECKPOINT_REFUSAL_ADVICE = (
    "outputs.overwrite does not remove a sampler checkpoint, and a checkpoint "
    "is resumed only with the data, priors and sampler settings it was made "
    "with. To fit anew, write the analysis under a new outputs.analysis_name, "
    "or delete the checkpoint and its '.target.json' signature."
)


def _write_multi_observation_completion_marker(
    path: Path,
    *,
    model_name: str,
    config: Mapping[str, Any],
    products: MultiObservationFitProducts,
) -> None:
    """Mark a fully persisted joint multi-observation fit complete."""
    evidence = products.posterior.evidence

    payload = {
        "schema_version": 1,
        "model": model_name,
        "config_sha256": _canonical_json_sha256(
            _checkpoint_signature_value(dict(config))
        ),
        "logz": products.logz,
        "logz_error": products.logz_error,
        "evidence_method": (None if evidence is None else evidence.method),
    }

    _write_json_atomic(path, payload)


def _estimate_pre_fit_noise_diagnostics(
    *,
    context: _MultiObservationBuildContext,
    observation_configs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Estimate blank-sky cross-observation noise coupling before sampling."""
    diagnostics = estimate_cross_observation_noise_diagnostics(
        image_products=context.image_products, observation_configs=observation_configs
    )

    print_cross_observation_noise_diagnostics(diagnostics)

    return diagnostics


def _require_evidence_safe_likelihoods(
    *, fit_config: Mapping[str, Any], context: _MultiObservationBuildContext
) -> None:
    """Require a completely normalized likelihood for every observation.

    The requirement applies whatever the backend: every built-in backend
    produces Bayesian evidence.
    """
    sampler_config = fit_config.get("sampler", {})

    if not isinstance(sampler_config, Mapping):
        raise ValueError(
            "Multi-observation fit configuration requires a " "'sampler' mapping."
        )

    require_complete_likelihood_normalization(context.likelihood_states)


def _coupling_checkpoint_state(layout) -> dict[str, Any]:
    """Return the cross-observation coupling of a joint layout for a signature.

    A hierarchical or wavelength-coupled parameter is sampled through a
    correlation and standard-normal latents, so its declared physical prior,
    its correlation prior and the wavelength coordinates enter the likelihood
    only through the layout's routing. They are signed here, so that a
    checkpoint is never resumed under another physical prior or another
    wavelength of an observation.
    """
    couplings = []

    for specification in layout.specifications:
        couplings.append(
            {
                "name": specification.name,
                "coupling": specification.coupling,
                "physical_prior": (
                    None
                    if specification.physical_prior is None
                    else _prior_checkpoint_signature(specification.physical_prior)
                ),
                "correlation_prior": (
                    None
                    if specification.correlation_prior is None
                    else _prior_checkpoint_signature(specification.correlation_prior)
                ),
            }
        )

    wavelength_coordinates = layout.wavelength_coordinates

    return {
        "parameters": couplings,
        "wavelength_coordinates": (
            None
            if wavelength_coordinates is None
            else {
                name: float(wavelength_coordinates[name])
                for name in sorted(wavelength_coordinates)
            }
        ),
    }


def _sky_transform_checkpoint_state(
    transform: SkyModelParameterTransform,
) -> dict[str, Any]:
    """Return the sky-to-detector transform of one observation for a signature.

    The transform places the model on the pixels of its image, and nothing else
    in the signature holds the astrometry: the same pixels under another WCS
    are another problem. The WCS of the cutout is signed through the FITS file
    that Astropy writes of it, with its SIP terms and its distortion tables.
    """
    stream = BytesIO()
    transform.wcs.to_fits(relax=True).writeto(stream)

    return {
        "class": _qualified_class_name(transform),
        "wcs_sha256": hashlib.sha256(stream.getvalue()).hexdigest(),
        "geometry": _checkpoint_signature_value(asdict(transform.geometry)),
        "step_arcsec": float(transform.step_arcsec),
    }


def _multi_observation_problem_signature(
    *, model_name: str, context: _MultiObservationBuildContext
) -> str:
    """Return a strict signature of one joint multi-observation target.

    Covers the shared global parameter state, the cross-observation couplings
    (physical and correlation priors of hierarchical and wavelength-coupled
    parameters, and the wavelength coordinates), the model factory used across
    observations, and each observation's own PSF, likelihood, data, noise,
    mask, and correlation kernel, and, in the sky frame, its transform from the
    sky to its pixels. One joint problem has one deterministic global parameter
    state; this signature is the multi-observation counterpart of
    ``_real_fit_problem_signature``.
    """
    parameter_state = []

    for parameter in context.problem.parameter_layout.parameter_set.all_parameters:
        parameter_state.append(
            {
                "name": parameter.name,
                "sampled": not parameter.is_fixed,
                "prior": _prior_checkpoint_signature(parameter.prior),
            }
        )

    representation_factory = context.problem.representation_factory

    model_state = {
        "factory_class": _qualified_class_name(representation_factory.factory),
        "background_model": getattr(
            representation_factory.factory, "background_model", None
        ),
        "requested_name": str(model_name),
        # Empty in the detector frame.
        "parameter_transforms": {
            name: _sky_transform_checkpoint_state(transform)
            for name, transform in representation_factory.parameter_transforms.items()
        },
    }

    observation_state = {}

    for observation_name in sorted(context.image_products):
        products = context.image_products[observation_name]
        likelihood_state = context.likelihood_states[observation_name]

        observation_state[observation_name] = {
            "psf": _runtime_psf_checkpoint_signature(context.psfs[observation_name]),
            "likelihood": {
                "class": _qualified_class_name(context.likelihoods[observation_name]),
                "configuration": _checkpoint_signature_value(
                    dict(context.likelihood_configs[observation_name])
                ),
                "data": _checkpoint_array_signature(products.prepared_data),
                "noise": _checkpoint_array_signature(likelihood_state.noise),
                "mask": _checkpoint_array_signature(products.fitting_mask),
                "correlation_kernel": (
                    None
                    if likelihood_state.correlation_kernel is None
                    else _checkpoint_array_signature(
                        likelihood_state.correlation_kernel
                    )
                ),
                "effective_gain": (
                    None
                    if likelihood_state.effective_gain is None
                    else likelihood_state.effective_gain.value
                ),
            },
        }

    payload = {
        "schema": "baymorph_multi_observation_problem_v3",
        "problem_class": _qualified_class_name(context.problem),
        "model": model_state,
        "parameters": parameter_state,
        "couplings": _coupling_checkpoint_state(context.problem.parameter_layout),
        "observations": observation_state,
        "baymorph_source": _baymorph_source_signature(),
        "runtime_versions": _checkpoint_runtime_versions(),
    }

    return "sha256:" + _canonical_json_sha256(payload)


_CHECKPOINT_SCHEMAS = {
    "nautilus": "baymorph_multi_observation_nautilus_checkpoint_target_v1",
}


def _prepare_multi_observation_sampler_checkpoint(
    sampler_cfg,
    *,
    model_name: str,
    context: _MultiObservationBuildContext,
    checkpoint_directory: Path | None,
):
    """Resolve and authenticate the native checkpoint of one joint fit."""
    return prepare_signed_sampler_checkpoint(
        sampler_cfg,
        schemas=_CHECKPOINT_SCHEMAS,
        checkpoint_directory=checkpoint_directory,
        problem_signature=partial(
            _multi_observation_problem_signature, model_name=model_name, context=context
        ),
    )


def _run_multi_observation_inference(
    *,
    fit_config: Mapping[str, Any],
    model_name: str,
    context: _MultiObservationBuildContext,
    checkpoint_directory: Path | None = None,
    before_sampling: Callable[[], None] | None = None,
) -> InferenceResult:
    """Execute the configured inference backend for one joint problem.

    ``before_sampling`` is called once the signed checkpoint and the backend
    are validated, and before the sampler starts. The period and the range of
    every cyclic parameter are recorded in the diagnostics of the result, as
    for the fit of one image.
    """
    sampler_config = fit_config.get("sampler")

    if not isinstance(sampler_config, Mapping):
        raise ValueError(
            "Multi-observation fit configuration requires a " "'sampler' mapping."
        )

    try:
        runtime_sampler_config = _prepare_multi_observation_sampler_checkpoint(
            sampler_config,
            model_name=model_name,
            context=context,
            checkpoint_directory=checkpoint_directory,
        )
    except (FileExistsError, RuntimeError) as exc:
        resume = (
            "Set fit.sampler.init.resume: true to continue the checkpoint. "
            if isinstance(exc, FileExistsError)
            else ""
        )
        raise type(exc)(
            f"{exc}. The joint fit of model {model_name!r} was refused before "
            f"any of its products changed. {resume}{_CHECKPOINT_REFUSAL_ADVICE}"
        ) from exc

    backend = make_sampler(runtime_sampler_config, problem=context.problem)

    if before_sampling is not None:
        before_sampling()

    result = backend.fit(progress_label=(f"multi_observation_{model_name}"))

    # The summaries of a periodic parameter need its period and range.
    periodic = periodic_parameter_ranges(context.problem.parameter_layout.parameter_set)

    if periodic:
        result.diagnostics["periodic_parameters"] = periodic

    return result


def _build_multi_observation_problem(
    raw_config: Mapping[str, Any], *, base_dir: str | Path
) -> MultiObservationInferenceProblem:
    """Build a multi-observation problem from an already loaded config."""
    return _build_multi_observation_context(raw_config, base_dir=base_dir).problem


def _observation_centre_prior(layout, name: str, observation: str):
    """Return the prior of a centre parameter as one observation sees it."""
    for specification in layout.specifications:
        if specification.name != name:
            continue

        if specification.coupling == "shared":
            return specification.shared.prior

        if specification.coupling == "independent":
            return specification.by_observation[observation].prior

        return specification.physical_prior

    return None


def _require_detector_centres_within_priors(layout, image_products) -> None:
    """Stop a detector-frame joint fit whose centre priors miss the target.

    In the detector frame the joint fit samples ``x0`` and ``y0`` in the pixels
    of each prepared cutout. The centre that the preparation measured on the
    target in each cutout must lie within the bounds of their priors, as in a
    fit of one observation; otherwise the model would be confined away from
    the galaxy and the fit would converge on its wings or on the sky. A prior
    without bounds is not checked.
    """
    problems = []

    for observation in layout.observations:
        products = image_products[observation]
        # Products prepared without a measured geometry fall back to the target
        # position, as in a fit of one observation.
        geometry = getattr(products, "geometry", None)
        centre = (
            (float(products.target_x), float(products.target_y))
            if geometry is None
            else (float(geometry.x0), float(geometry.y0))
        )
        origin = (
            float(products.cutout_bounds["xmin"]),
            float(products.cutout_bounds["ymin"]),
        )

        for index, name in enumerate(("x0", "y0")):
            prior = _observation_centre_prior(layout, name, observation)
            lower = getattr(prior, "lower", None)
            upper = getattr(prior, "upper", None)

            if lower is None or upper is None:
                continue

            if float(lower) <= centre[index] <= float(upper):
                continue

            problems.append(
                f"observation {observation!r}: the prior of {name} spans "
                f"[{float(lower):.6g}, {float(upper):.6g}] in cutout pixels, "
                f"while the measured centre is at {centre[index]:.6g} in cutout "
                f"pixels (the cutout starts at {origin[index]:.6g} of the whole "
                f"image, so the prior reads [{float(lower) + origin[index]:.6g}, "
                f"{float(upper) + origin[index]:.6g}] in whole-image pixels)"
            )

    if problems:
        raise ValueError(
            "The centre priors of this joint fit do not contain the target: "
            + "; ".join(problems)
            + ". In the detector frame a joint fit samples x0 and y0 in the "
            "pixels of each prepared cutout: declare their priors in cutout "
            "pixels, the target position minus the cutout origin, or use "
            "fit.multi_observation.parameter_frame: sky. Nothing was written."
        )


def _build_multi_observation_context(
    raw_config: Mapping[str, Any], *, base_dir: str | Path
) -> _MultiObservationBuildContext:
    """Build the inference problem and retain observation data products."""
    _refuse_fast_mode(raw_config)

    observation_configs, parameter_layout = resolve_multi_observation_config(
        raw_config, base_dir=base_dir
    )
    _warn_untested_gaussian_fwhms(observation_configs)

    fit_config = raw_config["fit"]

    models = fit_config["models"]
    model_name = models[0]

    parameter_frame = multi_observation_parameter_frame(raw_config)

    image_products = {}
    psfs = {}

    for observation_name, observation_config in observation_configs.items():
        try:
            image_products[observation_name] = load_image_preparation_products(
                observation_config
            )
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "Image-preparation products are required for "
                f"observation '{observation_name}'."
            ) from exc

        try:
            psfs[observation_name] = _load_psf_from_config(observation_config)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "PSF products are required for observation " f"'{observation_name}'."
            ) from exc

    if parameter_frame == "detector":
        _require_detector_centres_within_priors(parameter_layout, image_products)

    likelihoods = {}
    likelihood_states = {}
    likelihood_configs = {}

    for observation_name, products in image_products.items():
        observation_config = observation_configs[observation_name]

        global_likelihood_config = resolve_likelihood_config(
            fit_config.get("likelihood")
        )

        observation_fit_config = observation_config.get("fit", {})

        likelihood_config = observation_fit_config.get(
            "likelihood", global_likelihood_config
        )

        effective_observation_config = dict(observation_config)
        effective_fit_config = dict(observation_fit_config)
        effective_fit_config["likelihood"] = likelihood_config
        effective_observation_config["fit"] = effective_fit_config

        likelihood_state = prepare_real_fit_likelihood_state(
            effective_observation_config, products
        )

        likelihood_states[observation_name] = likelihood_state
        likelihood_configs[observation_name] = likelihood_config

        likelihoods[observation_name] = make_likelihood(
            likelihood_config,
            data=products.prepared_data,
            noise=likelihood_state.noise,
            mask=products.fitting_mask,
            correlation_kernel=likelihood_state.correlation_kernel,
            vecchia_factorization=likelihood_state.vecchia_factorization,
            effective_gain=likelihood_state.effective_gain,
        )

    likelihood = MultiObservationLikelihood(likelihoods)

    parameter_transforms = None

    if parameter_frame == "sky":
        parameter_transforms = _build_sky_parameter_transforms(
            observation_configs=observation_configs,
            image_products=image_products,
            model_name=model_name,
        )

    representation_factory = RepresentationFactory(
        factory=ObservedModelFactory(
            model_name, background_model=multi_observation_background_model(raw_config)
        ),
        fixed_kwargs={
            observation_name: {"psf": psfs[observation_name]}
            for observation_name in parameter_layout.observations
        },
        parameter_transforms=parameter_transforms,
    )

    problem = MultiObservationInferenceProblem(
        representation_factory=representation_factory,
        parameter_layout=parameter_layout,
        likelihood=likelihood,
    )

    return _MultiObservationBuildContext(
        problem=problem,
        image_products=image_products,
        observation_configs=observation_configs,
        psfs=psfs,
        likelihoods=likelihoods,
        likelihood_states=likelihood_states,
        likelihood_configs=likelihood_configs,
    )


def _build_multi_observation_fit_products(
    *,
    context: _MultiObservationBuildContext,
    inference_result: InferenceResult,
    model_name: str,
) -> MultiObservationFitProducts:
    """Build observation and joint diagnostics at the best posterior sample."""
    problem = context.problem

    best_sample = np.asarray(inference_result.best_sample, dtype=float)

    model_images, source_images = problem.render_predictions(best_sample)

    routed_parameters = problem.routed_parameters(best_sample)

    observation_products = {}

    joint_chi2 = 0.0
    total_valid_pixels = 0

    for observation_name in problem.parameter_layout.observations:
        products = context.image_products[observation_name]

        parameters = dict(routed_parameters[observation_name])

        transform = problem.representation_factory.parameter_transforms.get(
            observation_name
        )

        if transform is not None:
            parameters = dict(transform(parameters))

        likelihood_state = context.likelihood_states[observation_name]

        diagnostics = _compute_fit_statistics(
            data=products.prepared_data,
            model_image=model_images[observation_name],
            noise=likelihood_state.noise,
            mask=products.fitting_mask,
            n_parameters=0,
            likelihood=context.likelihoods[observation_name],
            source_image=source_images[observation_name],
        )

        joint_chi2 += diagnostics["chi2"]
        total_valid_pixels += diagnostics["n_valid_pixels"]

        observation_products[observation_name] = ObservationFitProducts(
            parameters=parameters,
            best_model_image=model_images[observation_name],
            residual=diagnostics["residual"],
            norm_residual=diagnostics["norm_residual"],
            chi2=diagnostics["chi2"],
            n_valid_pixels=diagnostics["n_valid_pixels"],
            noise=likelihood_state.noise,
            likelihood_metadata=(
                None
                if likelihood_state.metadata is None
                else dict(likelihood_state.metadata)
            ),
        )

    ndof = total_valid_pixels - problem.ndim

    reduced_chi2 = float(joint_chi2 / ndof) if ndof > 0 else np.nan

    return MultiObservationFitProducts(
        model_name=model_name,
        posterior=inference_result,
        best_parameters=dict(inference_result.best_parameters),
        observations=observation_products,
        chi2=joint_chi2,
        ndof=ndof,
        reduced_chi2=reduced_chi2,
    )


def _build_sky_parameter_transforms(
    *,
    observation_configs: Mapping[str, Mapping[str, Any]],
    image_products: Mapping[str, Any],
    model_name: str,
) -> dict[str, SkyModelParameterTransform]:
    """Build fitted-grid sky-to-detector transforms for all observations."""
    geometry = get_model_geometry(model_name)

    transforms = {}

    for observation_name, observation_config in observation_configs.items():
        image_path = observation_config.get("data", {}).get("image_path")

        if not image_path:
            raise ValueError(
                "Sky-frame inference requires data.image_path for "
                f"observation '{observation_name}'."
            )

        wcs = read_observation_metadata(image_path).wcs

        if wcs is None:
            raise ValueError(
                "Sky-frame inference requires a valid celestial WCS for "
                f"observation '{observation_name}'."
            )

        bounds = image_products[observation_name].cutout_bounds

        if not isinstance(bounds, Mapping):
            raise ValueError(
                "Sky-frame inference requires saved cutout bounds for "
                f"observation '{observation_name}'."
            )

        required_bounds = {"xmin", "xmax", "ymin", "ymax"}

        if set(bounds) != required_bounds:
            raise ValueError(
                "Sky-frame inference requires cutout bounds containing "
                "exactly xmin, xmax, ymin, and ymax for observation "
                f"'{observation_name}'."
            )

        cutout_wcs = slice_wcs_to_cutout(
            wcs,
            xmin=bounds["xmin"],
            xmax=bounds["xmax"],
            ymin=bounds["ymin"],
            ymax=bounds["ymax"],
        )

        transforms[observation_name] = SkyModelParameterTransform(
            wcs=cutout_wcs, geometry=geometry
        )

    return transforms


def _refuse_fast_mode(raw_config: Mapping[str, Any]) -> None:
    """Refuse the fast mode of AD-057, not yet validated for joint fits."""
    fit_config = raw_config.get("fit")

    if not isinstance(fit_config, Mapping):
        return

    mode = str(fit_config.get("mode", "evidence")).strip().lower()

    if mode != "evidence" or "fast" in fit_config:
        raise ValueError(
            "The fast inference mode is not yet available for joint fits: its "
            "validation covers single observations. Remove fit.mode and "
            "fit.fast from the joint configuration, or fit each observation "
            "on its own."
        )


def _load_multi_observation_config(
    config: str | Path | Mapping[str, Any],
) -> tuple[dict[str, Any], Path]:
    """Load a raw joint configuration and its path-resolution directory.

    The relative output root of a file in a directory called ``configs`` is
    read from the project directory
    (:func:`baymorph.pipeline.config.anchor_project_paths`).
    """
    if isinstance(config, (str, Path)):
        path = Path(config)

        return (anchor_project_paths(load_config(path), path), path.parent)

    if isinstance(config, Mapping):
        return (dict(config), Path.cwd())

    raise TypeError("config must be a path or a mapping.")
