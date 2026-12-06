"""Real-galaxy fitting workflow."""

from __future__ import annotations

import functools
import json
import math
import warnings
from collections.abc import Callable, Mapping
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from baymorph.pipeline.diagnostics_common import (
    diagnostic_title,
    fit_diagnostic_title,
    object_label,
)
from baymorph.core.observation import Observation
from baymorph.fitting import make_sampler
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.fitting.model_factories import ObservedModelFactory
from baymorph.fitting.parameters import Parameter, ParameterSet
from baymorph.likelihood import CorrelatedGaussianImageLikelihood, make_likelihood
from baymorph.likelihood.vecchia_gaussian import (
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.models import get_model
from baymorph.models.geometry import parameter_periods, sampled_ellipses
from baymorph.models.validated_domains import fast_extension_domain
from baymorph.observation.background import background_parameter_names
from baymorph.pipeline.checkpoint_signing import (
    baymorph_source_signature as _baymorph_source_signature,
    canonical_json_sha256 as _canonical_json_sha256,
    checkpoint_array_signature as _checkpoint_array_signature,
    checkpoint_runtime_versions as _checkpoint_runtime_versions,
    checkpoint_signature_value as _checkpoint_signature_value,
    prior_checkpoint_signature as _prior_checkpoint_signature,
    prepare_signed_sampler_checkpoint,
    qualified_class_name as _qualified_class_name,
    runtime_psf_checkpoint_signature as _runtime_psf_checkpoint_signature,
    write_json_atomic as _write_json_atomic,
)
from baymorph.pipeline.config import (
    DEFAULT_CONFIG,
    load_resolved_config,
    resolve_config,
    validate_fit_priors,
)
from baymorph.pipeline.image_preparation import load_image_preparation_products
from baymorph.pipeline.likelihood_state import (
    RealFitLikelihoodState,
    prepare_real_fit_likelihood_state,
    require_complete_likelihood_normalization,
)
from baymorph.pipeline.observation_metadata import observation_metadata_dict
from baymorph.pipeline.opening import open_configured_observation
from baymorph.pipeline.outputs import (
    make_output_tree,
    pipeline_paths,
    remove_diagnostic_figures,
    save_fit_resolved_config,
)
from baymorph.pipeline.prior_config import (
    parse_prior_config,
    prior_config_for_parameter,
)
from baymorph.pipeline.psf_construction import load_empirical_psf
from baymorph.fitting.parameters import periodic_parameter_ranges
from baymorph.results import InferenceResult, RealFitProducts
from baymorph.results.inference import json_compatible_metadata
from baymorph.simulation.psf import GaussianPSF


def run_real_fit_from_config(config: str | Path | dict[str, Any]):
    """Run real-galaxy model fitting from a pipeline configuration."""
    if isinstance(config, (str, Path)):
        resolved = load_resolved_config(config)
    else:
        resolved = resolve_config(config)

    validate_fit_priors(resolved)
    _refuse_fixed_priors(resolved)

    try:
        image_products = load_image_preparation_products(resolved)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "Image-preparation products are required before fitting."
        ) from exc

    try:
        psf = _load_psf_from_config(resolved)
    except FileNotFoundError as exc:
        raise FileNotFoundError("PSF products are required before fitting.") from exc

    try:
        observation = open_configured_observation(resolved["data"])
    except FileNotFoundError:
        observation = None

    preparation_references = _target_reference_coordinates(
        target_position=resolved["data"].get("target_position"),
        cutout_bounds=image_products.cutout_bounds,
        observation=observation,
    )

    prior_references = dict(preparation_references)

    likelihood_cfg = resolved["fit"].get("likelihood", None)
    likelihood_state = prepare_real_fit_likelihood_state(resolved, image_products)
    require_complete_likelihood_normalization(likelihood_state)

    _require_prepared_centre_within_priors(
        resolved,
        image_products=image_products,
        references=prior_references,
        observation=observation,
    )

    # Accepted preparation and PSF products are validated before fit output
    # directories or inference configuration snapshots are written.
    make_output_tree(resolved)

    all_products = {}

    for model_name in resolved["fit"]["models"]:
        model_config = _single_model_fit_config(resolved, model_name)
        model_paths = pipeline_paths(model_config)["fits"][model_name]
        completion_path = model_paths["complete"]

        if completion_path.exists() and not bool(
            model_config["outputs"].get("overwrite", False)
        ):
            # A finished model is reloaded, not fitted again, so a run of
            # several models that was interrupted continues with the models
            # it has not fitted yet.
            all_products[model_name] = _load_completed_model_fit(
                model_config,
                model_name=model_name,
                completion_path=completion_path,
            )
            continue

        _require_recordable_fit_config(model_config, model_name)

        # The earlier marker, figures and configuration of the model are
        # replaced only after the priors, the problem and the checkpoint have
        # been validated, so a refused run leaves the earlier products
        # byte-identical.
        products = _execute_single_model_fit(
            model_name=model_name,
            image_products=image_products,
            psf=psf,
            prior_cfg=model_config["fit"]["priors"],
            background_cfg=model_config["fit"].get(
                "background", DEFAULT_CONFIG["fit"]["background"]
            ),
            references=prior_references,
            likelihood_cfg=likelihood_cfg,
            likelihood_state=likelihood_state,
            sampler_cfg=model_config["fit"]["sampler"],
            checkpoint_directory=model_paths["dir"],
            mode=model_config["fit"].get("mode", "evidence"),
            fast_cfg=model_config["fit"].get("fast"),
            before_sampling=partial(
                _start_model_fit_output,
                model_config,
                model_name=model_name,
                completion_path=completion_path,
            ),
        )

        save_real_fit_products(
            model_config,
            model_name,
            products,
            observation=observation,
            boundary_priors=_resolved_boundary_priors(
                model_name=model_name,
                prior_cfg=model_config["fit"]["priors"],
                background_cfg=model_config["fit"].get(
                    "background", DEFAULT_CONFIG["fit"]["background"]
                ),
                references=prior_references,
            ),
        )

        _write_fit_completion_marker(
            completion_path,
            model_name=model_name,
            config=model_config,
            products=products,
        )

        all_products[model_name] = products

    if len(all_products) == 1:
        return next(iter(all_products.values()))

    comparison_cfg = resolved["fit"]["comparison"]

    if comparison_cfg["enabled"] is True:
        metric = comparison_cfg["metric"]

        if metric != "bayes_factor":
            raise ValueError(
                "Unsupported model-comparison metric "
                f"{metric!r}. Supported metric: 'bayes_factor'."
            )

        comparison = _compute_bayesian_model_comparison(all_products)

        save_bayesian_model_comparison(resolved, comparison)

    return all_products


def _load_completed_model_fit(
    config: dict[str, Any], *, model_name: str, completion_path: Path
) -> RealFitProducts:
    """Reload the finished fit of one model made with this configuration.

    The completion marker must record the same BayMorph source and library
    versions, the pins of a sampler checkpoint, and then the digest of
    :func:`_completion_digest_config` of this model configuration; a fit
    made with other code or another configuration, or whose marker records
    no such pins or cannot be read, is refused, as is a reloaded fit whose
    products cannot be read. A fast fit marked unreliable is reloaded as the
    run that made it returned it.
    """
    advice = "Use a new output namespace, or set outputs.overwrite=true explicitly."
    exists = (
        f"A complete fit already exists for model {model_name!r}: "
        f"{completion_path}."
    )

    try:
        marker = json.loads(completion_path.read_text())
    except (OSError, ValueError) as exc:
        raise FileExistsError(
            f"{exists} Its completion marker cannot be read ({exc}), so it is "
            f"not reused. {advice}"
        ) from exc

    if not isinstance(marker, dict):
        raise FileExistsError(
            f"{exists} Its completion marker cannot be read (it is not a JSON "
            f"object), so it is not reused. {advice}"
        )

    # The code is compared before the digest: which keys the digest covers
    # is defined by the BayMorph source that wrote it, so a marker of other
    # code is refused for that reason rather than for its configuration.
    if "baymorph_source" not in marker or "runtime_versions" not in marker:
        raise FileExistsError(
            f"{exists} Its completion marker records no BayMorph source and "
            f"library versions, as an earlier BayMorph wrote it, so it is not "
            f"reused. {advice}"
        )

    if marker["baymorph_source"] != _baymorph_source_signature() or (
        marker["runtime_versions"] != _checkpoint_runtime_versions()
    ):
        raise FileExistsError(
            f"{exists} It was made with another BayMorph source or other "
            f"library versions, so it is not reused. {advice}"
        )

    expected = _canonical_json_sha256(
        _checkpoint_signature_value(_completion_digest_config(config, model_name))
    )

    if marker.get("config_sha256") != expected:
        raise FileExistsError(
            f"{exists} It was made with another configuration, so it is not "
            f"reused. {advice}"
        )

    try:
        return load_real_fit_products(config, model_name, allow_unreliable=True)
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(
            f"The complete fit of model {model_name!r} in "
            f"{completion_path.parent} was made with this configuration, but "
            f"its products cannot be reloaded: {exc}. {advice}"
        ) from exc


def _require_recordable_fit_config(config: dict[str, Any], model_name: str) -> None:
    """Refuse a configuration that the fit cannot record.

    The completion marker records a digest of the model configuration, and
    ``config_resolved.yaml`` its YAML form. A value that either cannot take,
    such as a Python object passed as a native sampler option, would stop
    the run after the earlier products of the model were removed, or after
    the sampling; it is refused before any of them changes. The whole
    configuration is checked, also the keys that the digest leaves out.
    """
    advice = (
        "Every entry must be a string, a finite number, a boolean, null, a "
        "list or a mapping with string keys. The fit was stopped before any "
        "of its products changed."
    )

    try:
        _checkpoint_signature_value(config)
    except (TypeError, ValueError) as exc:
        raise type(exc)(
            f"The configuration of model {model_name!r} cannot be recorded in "
            f"its completion marker: {exc} {advice}"
        ) from exc

    try:
        yaml.safe_dump(config)
    except yaml.YAMLError as exc:
        raise TypeError(
            f"The configuration of model {model_name!r} cannot be written as "
            f"YAML: {exc}. {advice}"
        ) from exc


def _start_model_fit_output(
    config: dict[str, Any], *, model_name: str, completion_path: Path
) -> None:
    """Replace the completion marker and configuration of a model fit.

    Called after every identity and checkpoint check of the fit has passed
    and before the sampler starts: the earlier marker and the diagnostic
    figures drawn from the earlier posterior are removed, and the
    configuration of this fit is written in their place.
    """
    if completion_path.exists():
        completion_path.unlink()

    remove_diagnostic_figures(config, model_name)
    save_fit_resolved_config(config, model_name)


_CHECKPOINT_REFUSAL_ADVICE = (
    "outputs.overwrite does not remove a sampler checkpoint, and a checkpoint "
    "is resumed only with the data, priors and sampler settings it was made "
    "with. To fit anew, write the analysis under a new object.name, or delete "
    "the checkpoint and its '.target.json' signature."
)


def _single_model_fit_config(config: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Return one model-specific execution configuration."""
    runtime = deepcopy(config)
    runtime["fit"]["models"] = [model_name]
    runtime["fit"]["comparison"] = {"enabled": False, "metric": "bayes_factor"}

    sampler = runtime["fit"]["sampler"]
    sampler_name = str(sampler.get("name", "")).strip().lower()
    init_config = dict(sampler.get("init", {}))
    sampler["init"] = init_config
    fit_directory = pipeline_paths(config)["fits"][model_name]["dir"]

    if (
        sampler_name == "nautilus"
        and str(init_config.get("filepath", "")).strip().lower() == "auto"
    ):
        init_config["filepath"] = str(
            (fit_directory / "nautilus_checkpoint.hdf5").expanduser().resolve()
        )

    return runtime


def _completion_digest_config(
    config: dict[str, Any], model_name: str
) -> dict[str, Any]:
    """Return the part of a model configuration digested by its completion marker.

    A finished fit is reloaded only when this part is unchanged. It is a copy
    of the model configuration without what cannot change the fit: the
    ``diagnostics`` section, ``outputs.overwrite``, the ``progress`` flags of
    ``fit.sampler.execution`` and ``fit.fast.execution``, and the entries of
    ``fit.priors`` of the other models. A sampler checkpoint signs its own
    settings, progress included, and is not affected.
    """
    digested = deepcopy(config)
    digested.pop("diagnostics", None)
    digested.get("outputs", {}).pop("overwrite", None)
    fit = digested.get("fit", {})

    for section in ("sampler", "fast"):
        execution = fit.get(section, {}).get("execution")

        if isinstance(execution, dict):
            execution.pop("progress", None)

    priors = fit.get("priors")

    if isinstance(priors, dict):
        fit["priors"] = {
            name: value for name, value in priors.items() if name == model_name
        }

    return digested


def _resolved_boundary_priors(
    *,
    model_name: str,
    prior_cfg: dict[str, Any],
    background_cfg: dict[str, Any],
    references: dict[str, float],
) -> dict[str, dict[str, Any]]:
    """Resolve every sampled prior into absolute boundary coordinates."""
    model_priors = prior_cfg[model_name]
    resolved_priors: dict[str, dict[str, Any]] = {}

    for parameter_name in get_model(model_name).parameter_names:
        prior = dict(prior_config_for_parameter(parameter_name, model_priors))
        reference_name = prior.pop("relative_to", None)

        if reference_name is not None:
            reference = float(references[str(reference_name)])
            prior["lower"] = float(prior["lower"]) + reference
            prior["upper"] = float(prior["upper"]) + reference

        resolved_priors[parameter_name] = prior

    background_priors = background_cfg.get("priors", {})
    background_names = background_parameter_names(
        background_cfg.get("model", "constant")
    )

    for parameter_name in background_names:
        resolved_priors[parameter_name] = dict(background_priors[parameter_name])

    return resolved_priors


def _write_fit_completion_marker(
    path: Path, *, model_name: str, config: dict[str, Any], products: RealFitProducts
) -> None:
    """Mark a fully persisted model fit complete."""
    posterior = products.posterior
    evidence = None if posterior is None else posterior.evidence
    payload = {
        "schema_version": 2,
        "model": model_name,
        "config_sha256": _canonical_json_sha256(
            _checkpoint_signature_value(_completion_digest_config(config, model_name))
        ),
        # The source and library pins of a sampler checkpoint: a finished fit
        # is reloaded only by the same BayMorph code and libraries.
        "baymorph_source": _baymorph_source_signature(),
        "runtime_versions": _checkpoint_runtime_versions(),
        "logz": (None if posterior is None else posterior.logz),
        "logz_error": (None if posterior is None else posterior.logz_error),
        "evidence_method": (None if evidence is None else evidence.method),
        "mode": str(config.get("fit", {}).get("mode", "evidence")),
        "status": fit_status(products),
    }

    _write_json_atomic(path, payload)


FIT_STATUS_COMPLETE = "complete"
FIT_STATUS_UNRELIABLE = "unreliable"


def fit_status(products: RealFitProducts) -> str:
    """Return ``"unreliable"`` for a fast fit with a reliability flag (AD-057).

    Every other completed fit is ``"complete"``.
    """
    posterior = products.posterior

    if posterior is not None and posterior.diagnostics.get("backend") == "fast":
        if not bool(posterior.diagnostics.get("reliable", False)):
            return FIT_STATUS_UNRELIABLE

    return FIT_STATUS_COMPLETE


def _real_fit_problem_signature(
    *,
    model_name,
    problem,
    likelihood_cfg,
    data_fit,
    noise_fit,
    mask_fit,
    correlation_kernel_fit,
) -> str:
    """Return a strict signature of one real-fit posterior target."""
    parameter_state = []

    for parameter in problem.parameters.all_parameters:
        parameter_state.append(
            {
                "name": parameter.name,
                "sampled": not parameter.is_fixed,
                "prior": _prior_checkpoint_signature(parameter.prior),
            }
        )

    model_factory = problem.model_factory

    model_state = {
        "class": _qualified_class_name(model_factory),
        "model_name": str(model_factory.model_name),
        "background_model": str(model_factory.background_model),
        "morphology_parameter_names": list(model_factory.morphology_parameter_names),
        "psf": _runtime_psf_checkpoint_signature(model_factory.psf),
    }

    payload = {
        "schema": "baymorph_real_fit_problem_v1",
        "problem_class": _qualified_class_name(problem),
        "model": {"requested_name": str(model_name), "runtime": model_state},
        "parameters": parameter_state,
        "likelihood": {
            "class": _qualified_class_name(problem.likelihood),
            "configuration": _checkpoint_signature_value(
                ({} if likelihood_cfg is None else dict(likelihood_cfg))
            ),
            "data": _checkpoint_array_signature(data_fit),
            "noise": _checkpoint_array_signature(noise_fit),
            "mask": _checkpoint_array_signature(mask_fit),
            "correlation_kernel": (
                None
                if correlation_kernel_fit is None
                else _checkpoint_array_signature(correlation_kernel_fit)
            ),
            "effective_gain": getattr(problem.likelihood, "effective_gain", None),
        },
        "baymorph_source": _baymorph_source_signature(),
        "runtime_versions": _checkpoint_runtime_versions(),
    }

    return "sha256:" + _canonical_json_sha256(payload)


_CHECKPOINT_SCHEMAS = {
    "nautilus": "baymorph_nautilus_checkpoint_target_v1",
    "pocomc": "baymorph_pocomc_checkpoint_target_v1",
}


def _prepare_sampler_checkpoint(
    sampler_cfg,
    *,
    model_name,
    problem,
    likelihood_cfg,
    data_fit,
    noise_fit,
    mask_fit,
    correlation_kernel_fit,
    checkpoint_directory,
):
    """Resolve and authenticate the native checkpoint of one real fit."""
    return prepare_signed_sampler_checkpoint(
        sampler_cfg,
        schemas=_CHECKPOINT_SCHEMAS,
        checkpoint_directory=checkpoint_directory,
        problem_signature=partial(
            _real_fit_problem_signature,
            model_name=model_name,
            problem=problem,
            likelihood_cfg=likelihood_cfg,
            data_fit=data_fit,
            noise_fit=noise_fit,
            mask_fit=mask_fit,
            correlation_kernel_fit=correlation_kernel_fit,
        ),
    )


def _execute_single_model_fit(
    *,
    model_name,
    image_products,
    psf,
    prior_cfg,
    background_cfg,
    references,
    likelihood_cfg,
    likelihood_state: RealFitLikelihoodState,
    sampler_cfg,
    checkpoint_directory=None,
    mode="evidence",
    fast_cfg=None,
    before_sampling: Callable[[], None] | None = None,
):
    """Execute one complete Bayesian fit for one morphology model.

    ``mode`` selects the inference of AD-057: ``"evidence"`` runs the nested
    sampler of ``sampler_cfg`` with its signed checkpoint, ``"fast"`` runs the
    fast backend with ``fast_cfg`` and writes no evidence. ``before_sampling``
    is called once the parameters, the problem, the signed checkpoint and the
    backend are all validated, and before the sampler starts.
    """
    parameter_names, parameters = _build_parameter_set(
        model_name,
        prior_cfg=prior_cfg,
        background_cfg=background_cfg,
        references=references,
    )

    model_factory = _make_model_factory(model_name, psf, background_cfg=background_cfg)

    problem = _build_image_inference_problem(
        model_factory=model_factory,
        model_name=model_name,
        parameters=parameters,
        likelihood_cfg=likelihood_cfg,
        data_fit=image_products.prepared_data,
        noise_fit=likelihood_state.noise,
        mask_fit=image_products.fitting_mask,
        correlation_kernel_fit=likelihood_state.correlation_kernel,
        vecchia_factorization=likelihood_state.vecchia_factorization,
        effective_gain=likelihood_state.effective_gain,
    )

    if str(mode).strip().lower() == "fast":
        # The fast backend keeps no checkpoint: it is rerun from the start.
        runtime_sampler_cfg = {
            **({} if fast_cfg is None else dict(fast_cfg)),
            "name": "fast",
        }
    else:
        try:
            runtime_sampler_cfg = _prepare_sampler_checkpoint(
                sampler_cfg,
                model_name=model_name,
                problem=problem,
                likelihood_cfg=likelihood_cfg,
                data_fit=image_products.prepared_data,
                noise_fit=likelihood_state.noise,
                mask_fit=image_products.fitting_mask,
                correlation_kernel_fit=(likelihood_state.correlation_kernel),
                checkpoint_directory=checkpoint_directory,
            )
        except (FileExistsError, RuntimeError) as exc:
            resume = (
                "Set fit.sampler.init.resume: true to continue the checkpoint. "
                if isinstance(exc, FileExistsError)
                else ""
            )
            raise type(exc)(
                f"{exc}. The fit of model {model_name!r} was refused before any "
                f"of its products changed. {resume}{_CHECKPOINT_REFUSAL_ADVICE}"
            ) from exc

    backend = make_sampler(runtime_sampler_cfg, problem=problem)

    if before_sampling is not None:
        before_sampling()

    result = backend.fit(progress_label=model_name)

    # The summaries of a periodic parameter need its period and range.
    periodic = periodic_parameter_ranges(problem.parameters)

    if periodic:
        result.diagnostics["periodic_parameters"] = periodic

    best_model_image, best_parameters, best_source_image = _compute_best_model(
        result=result,
        parameter_names=parameter_names,
        model_factory=model_factory,
        image_shape=image_products.prepared_data.shape,
    )

    stats = _compute_fit_statistics(
        data=image_products.prepared_data,
        model_image=best_model_image,
        noise=likelihood_state.noise,
        mask=image_products.fitting_mask,
        n_parameters=len(parameter_names),
        likelihood=problem.likelihood,
        source_image=best_source_image,
    )

    return RealFitProducts(
        model_name=model_name,
        posterior=result,
        best_parameters=best_parameters,
        best_model_image=best_model_image,
        residual=stats["residual"],
        norm_residual=stats["norm_residual"],
        chi2=stats["chi2"],
        ndof=stats["ndof"],
        reduced_chi2=stats["reduced_chi2"],
        noise=likelihood_state.noise,
        likelihood_metadata=(
            None
            if likelihood_state.metadata is None
            else dict(likelihood_state.metadata)
        ),
    )


def save_real_fit_products(
    config: dict[str, Any],
    model_name: str,
    products: RealFitProducts,
    *,
    observation: Observation | None = None,
    boundary_priors: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Save real-galaxy fit products to disk."""
    paths = pipeline_paths(config)["fits"][model_name]

    paths["dir"].mkdir(parents=True, exist_ok=True)

    np.save(paths["dir"] / "best_model_image.npy", products.best_model_image)
    np.save(paths["dir"] / "residual.npy", products.residual)
    np.save(paths["dir"] / "norm_residual.npy", products.norm_residual)

    noise_path = paths["dir"] / "noise.npy"

    if products.noise is not None:
        np.save(noise_path, np.asarray(products.noise, dtype=float))
    elif noise_path.exists():
        noise_path.unlink()

    prior_boundary_diagnostics = None

    if products.posterior is not None:
        from baymorph.results.prior_boundaries import (
            audit_posterior_prior_boundaries,
            prior_boundary_warning_messages,
        )

        model_priors = (
            boundary_priors
            if boundary_priors is not None
            else (config.get("fit", {}).get("priors", {}).get(model_name, {}))
        )

        prior_boundary_diagnostics = audit_posterior_prior_boundaries(
            products.posterior.posterior,
            model_priors,
            periods=parameter_periods(model_name),
        )

        products.posterior.diagnostics["prior_boundary_diagnostics"] = (
            prior_boundary_diagnostics
        )

        for message in prior_boundary_warning_messages(prior_boundary_diagnostics):
            warnings.warn(message, RuntimeWarning, stacklevel=2)

        products.posterior.save(paths["posterior"])

    with open(paths["dir"] / "best_parameters.json", "w") as f:
        json.dump(
            {key: float(value) for key, value in products.best_parameters.items()},
            f,
            indent=2,
        )

    sampler_cfg = config["fit"]["sampler"]

    if products.posterior is not None:
        runtime_sampler_cfg = products.posterior.provenance.get("sampler")

        if isinstance(runtime_sampler_cfg, dict):
            sampler_cfg = runtime_sampler_cfg

    summary = {
        "observation": (
            observation_metadata_dict(observation) if observation is not None else None
        ),
        "chi2": float(products.chi2),
        "ndof": int(products.ndof),
        "reduced_chi2": float(products.reduced_chi2),
        "logz": (None if products.posterior is None else products.posterior.logz),
        "logzerr": (
            None
            if (products.posterior is None or products.posterior.logz_error is None)
            else products.posterior.logz_error
        ),
        "evidence_method": (
            None
            if products.posterior is None
            else getattr(products.posterior, "evidence_method", None)
        ),
        "evidence_uncertainty_kind": (
            None
            if (
                products.posterior is None
                or getattr(products.posterior, "evidence", None) is None
            )
            else products.posterior.evidence.uncertainty_kind
        ),
        "sampler": json_compatible_metadata(sampler_cfg),
        "inference": json_compatible_metadata(
            _inference_summary(config, products)
        ),
        "likelihood": (
            None
            if products.likelihood_metadata is None
            else json_compatible_metadata(products.likelihood_metadata)
        ),
        "prior_boundary_diagnostics": (
            None
            if prior_boundary_diagnostics is None
            else json_compatible_metadata(prior_boundary_diagnostics)
        ),
    }

    with open(paths["fit_summary"], "w") as f:
        json.dump(summary, f, indent=2)

    save_fit_summary_text(
        paths["fit_summary_text"],
        model_title=_diagnostic_title(config, model_name),
        products=products,
        likelihood_metadata=products.likelihood_metadata,
    )


def _inference_summary(
    config: dict[str, Any], products: RealFitProducts
) -> dict[str, Any]:
    """Return the inference mode of a fit and, for the fast mode, its reliability."""
    mode = str(config.get("fit", {}).get("mode", "evidence"))
    summary: dict[str, Any] = {"mode": mode}

    if products.posterior is not None and mode == "fast":
        diagnostics = products.posterior.diagnostics
        precision = diagnostics.get("precision") or {}
        summary.update(
            {
                "evidence": None,
                "reliable": diagnostics.get("reliable"),
                "flags": list(diagnostics.get("flags", [])),
                "pareto_k": diagnostics.get("pareto_k"),
                "effective_sample_size": diagnostics.get("effective_sample_size"),
                "draws_total": diagnostics.get("draws_total"),
                "extended": diagnostics.get("extension") is not None,
                "interval_precision": precision.get("worst"),
                "calls": diagnostics.get("calls"),
                "seconds": diagnostics.get("seconds"),
            }
        )

    return summary


def _precision_line(diagnostics: Mapping[str, Any]) -> str:
    """Return the line of a fast fit's text summary on the precision rule."""
    precision = diagnostics.get("precision") or {}
    worst = precision.get("worst")
    tolerance = precision.get("tolerance")
    extension = diagnostics.get("extension")
    repeated = (
        ""
        if extension is None
        else f"; draws repeated with {extension.get('draws')}"
    )

    if worst is None:
        return "Interval-end precision: not measured" + repeated

    return (
        f"Interval-end precision = {float(worst):.3g} "
        f"(at most {tolerance:g}){repeated}"
    )


def save_fit_summary_text(
    path: Path,
    *,
    model_title: str,
    products: RealFitProducts,
    likelihood_metadata: dict[str, Any] | None = None,
) -> None:
    """Save a human-readable text summary of a fit."""
    logz = None if products.posterior is None else products.posterior.logz

    logzerr = (
        None
        if (products.posterior is None or products.posterior.logz_error is None)
        else products.posterior.logz_error
    )

    lines = [f"Model: {model_title}"]
    diagnostics = {} if products.posterior is None else products.posterior.diagnostics
    fast = diagnostics.get("backend") == "fast"

    if fast:
        reliable = bool(diagnostics.get("reliable"))
        flags = list(diagnostics.get("flags", []))
        lines.extend(
            [
                "Inference mode: fast (approximate posterior, no Bayesian evidence)",
                (
                    "Posterior approximation reliable: yes"
                    if reliable
                    else "Posterior approximation reliable: NO; run the "
                    "evidence mode for this target"
                ),
                f"Pareto k = {float(diagnostics.get('pareto_k', float('nan'))):.3g}",
                (
                    "Effective sample size = "
                    f"{float(diagnostics.get('effective_sample_size', 0.0)):.4g}"
                ),
                _precision_line(diagnostics),
                f"Flags: {', '.join(flags) if flags else 'none'}",
            ]
        )
    else:
        lines.append("Inference mode: evidence")

    if likelihood_metadata is not None:
        normalization_complete = bool(
            likelihood_metadata.get("normalization_complete", True)
        )

        lines.extend(
            [
                ("Likelihood: " f"{likelihood_metadata.get('type', 'unknown')}"),
                ("Likelihood normalization complete: " f"{normalization_complete}"),
            ]
        )

        if not normalization_complete:
            lines.append(
                "logZ interpretation: relative; a fixed likelihood "
                "normalization constant is omitted"
            )

    lines.extend(
        [
            "",
            "Fit statistics",
            f"chi2 = {products.chi2:.8g}",
            f"ndof = {products.ndof:d}",
            f"reduced_chi2 = {products.reduced_chi2:.8g}",
            (
                f"logZ = {logz:.8g}"
                if logz is not None
                else (
                    "logZ = None (the fast mode computes no evidence)"
                    if fast
                    else "logZ = None"
                )
            ),
            (f"logZerr = {logzerr:.8g}" if logzerr is not None else "logZerr = None"),
            "",
            "Best-fit parameters",
        ]
    )

    for key, value in products.best_parameters.items():
        lines.append(f"{key} = {float(value):.8g}")

    path.write_text("\n".join(lines) + "\n")


def save_bayesian_model_comparison(
    config: dict[str, Any], comparison: dict[str, Any]
) -> None:
    """Save Bayesian model-comparison results."""
    paths = pipeline_paths(config)["model_comparison"]

    paths["dir"].mkdir(parents=True, exist_ok=True)

    with open(paths["bayes_factor"], "w") as f:
        json.dump(comparison, f, indent=2)


def load_real_fit_products(
    config: str | Path | dict[str, Any],
    model_name: str,
    *,
    allow_unreliable: bool = False,
) -> RealFitProducts:
    """Load saved real-galaxy fit products from disk.

    A fast fit whose completion marker records the status ``"unreliable"``
    (AD-057) is refused unless ``allow_unreliable`` is true.
    """
    if isinstance(config, (str, Path)):
        resolved = load_resolved_config(config)
    else:
        resolved = resolve_config(config)

    paths = pipeline_paths(resolved)["fits"][model_name]

    if paths["complete"].exists() and not allow_unreliable:
        marker = json.loads(paths["complete"].read_text())

        if marker.get("status") == FIT_STATUS_UNRELIABLE:
            raise ValueError(
                f"The fast fit of {model_name!r} in {paths['dir']} is marked "
                "unreliable: its posterior approximation failed its checks. "
                "Run the evidence mode for this target, or pass "
                "allow_unreliable=True to read it anyway."
            )

    best_model_image = np.load(paths["dir"] / "best_model_image.npy")
    residual = np.load(paths["dir"] / "residual.npy")
    norm_residual = np.load(paths["dir"] / "norm_residual.npy")

    with open(paths["dir"] / "best_parameters.json", "r") as f:
        best_parameters = json.load(f)

    with open(paths["dir"] / "fit_summary.json", "r") as f:
        summary = json.load(f)

    image_products = load_image_preparation_products(resolved)

    posterior = None

    if paths["posterior"].exists():
        posterior = InferenceResult.load(paths["posterior"])

    noise_path = paths["dir"] / "noise.npy"

    if noise_path.exists():
        noise = np.asarray(np.load(noise_path), dtype=float)
    else:
        noise = np.asarray(image_products.noise, dtype=float)

    if noise.shape != best_model_image.shape:
        raise ValueError(
            "Loaded inference noise shape does not match " "the saved best-model image."
        )

    return RealFitProducts(
        model_name=model_name,
        posterior=posterior,
        best_parameters={key: float(value) for key, value in best_parameters.items()},
        best_model_image=best_model_image,
        residual=residual,
        norm_residual=norm_residual,
        chi2=float(summary["chi2"]),
        ndof=int(summary["ndof"]),
        reduced_chi2=float(summary["reduced_chi2"]),
        noise=noise,
        likelihood_metadata=(summary.get("likelihood")),
    )


def _load_psf_from_config(config: dict[str, Any]):
    """Load the configured PSF model."""
    psf_cfg = config.get("psf", {})

    psf_type = psf_cfg.get("type", "empirical")

    if psf_type == "empirical":
        return load_empirical_psf(config)

    if psf_type == "gaussian":
        gaussian_cfg = psf_cfg.get("gaussian", {})

        return GaussianPSF(fwhm=float(gaussian_cfg["fwhm"]))

    raise ValueError(f"Unsupported PSF type: {psf_type}")


def _target_reference_coordinates(
    *, target_position, cutout_bounds, observation
) -> dict[str, float]:
    """Transform an explicit target seed into cutout coordinates.

    The transformation depends only on the caller-declared detector position
    and the deterministic cutout geometry. Image-derived morphology estimates
    are intentionally excluded from prior construction.
    """
    if target_position == "center":
        if observation is None:
            raise ValueError(
                "Target position 'center' cannot be resolved without the "
                "original observation metadata."
            )

        full_x = float(observation.metadata.center_x)
        full_y = float(observation.metadata.center_y)

    elif isinstance(target_position, dict):
        try:
            full_x = float(target_position["x"])
            full_y = float(target_position["y"])
        except KeyError as exc:
            raise ValueError(
                "Target-position mapping must define 'x' and 'y'."
            ) from exc

    else:
        raise ValueError("Fitting requires an explicit target position or 'center'.")

    if cutout_bounds is None:
        raise ValueError(
            "Prepared observation is missing cutout_bounds. "
            "Explicit cutout geometry is required to transform the target "
            "seed into fitting coordinates."
        )

    try:
        xmin = float(cutout_bounds["xmin"])
        ymin = float(cutout_bounds["ymin"])
    except (KeyError, TypeError) as exc:
        raise ValueError("cutout_bounds must define 'xmin' and 'ymin'.") from exc

    return {"target_x": full_x - xmin, "target_y": full_y - ymin}


def _require_prepared_centre_within_priors(
    resolved: Mapping[str, Any],
    *,
    image_products: Any,
    references: Mapping[str, float],
    observation: Observation | None,
) -> None:
    """Check the centre of the prepared target against every model's priors.

    The priors of the centre stay about the target position (AD-055); the
    centre that the preparation measured on the target must lie within them,
    before any product of the fit is written.
    """
    geometry = image_products.geometry
    centre = (
        (float(image_products.target_x), float(image_products.target_y))
        if geometry is None
        else (float(geometry.x0), float(geometry.y0))
    )
    seed_on_target = position_on_segment(
        image_products.target_segment, references["target_x"], references["target_y"]
    )
    pixel_scale = (
        None
        if observation is None or observation.metadata.pixel_scale is None
        else float(observation.metadata.pixel_scale)
    )
    origin = (
        float(image_products.cutout_bounds["xmin"]),
        float(image_products.cutout_bounds["ymin"]),
    )

    for model_name in resolved["fit"]["models"]:
        require_centre_within_priors(
            centre=centre,
            priors=resolved["fit"]["priors"].get(model_name, {}),
            references=references,
            origin=origin,
            pixel_scale=pixel_scale,
            seed_on_target=seed_on_target,
            model_name=model_name,
        )


def position_on_segment(segment: np.ndarray, x: float, y: float) -> bool:
    """Return whether the pixel nearest to ``(x, y)`` belongs to a segment.

    ``x`` is the column and ``y`` the row of the boolean array ``segment``.
    """
    segment = np.asarray(segment, dtype=bool)
    column = int(round(float(x)))
    row = int(round(float(y)))

    return bool(
        0 <= row < segment.shape[0]
        and 0 <= column < segment.shape[1]
        and segment[row, column]
    )


def require_centre_within_priors(
    *,
    centre: tuple[float, float],
    priors: Mapping[str, Any],
    references: Mapping[str, float],
    origin: tuple[float, float] = (0.0, 0.0),
    pixel_scale: float | None = None,
    seed_on_target: bool = True,
    model_name: str | None = None,
) -> None:
    """Stop when the measured centre of the target lies outside its priors.

    The priors of the centre stay about the target position that the user
    gives, so that no prior depends on the image (AD-055). The centre that
    the preparation measures on the detected target only checks them: when
    it lies outside the support of the prior of ``x0`` or ``y0``, the
    posterior would press on an edge of the prior, away from the galaxy. A
    prior without bounds, such as a normal one, is not checked.

    Parameters
    ----------
    centre : tuple of float
        Measured centre ``(x, y)`` of the target, in the frame of
        ``references``.
    priors : mapping
        Priors of one model, by parameter, as configured; those of ``x0``
        and ``y0`` are checked, and a model without them passes.
    references : mapping
        ``target_x`` and ``target_y``, the target position in the same frame,
        to which the priors may be relative.
    origin : tuple of float, default=(0, 0)
        Pixel of the whole image at which that frame starts, for the message.
    pixel_scale : float, optional
        Pixel scale in arcsec per pixel, for the message.
    seed_on_target : bool, default=True
        Whether the target position lies on the detected target.
    model_name : str, optional
        Model whose priors these are, for the message.

    Raises
    ------
    ValueError
        If the measured centre lies outside the support of the prior of
        ``x0`` or ``y0``.
    """
    origin_x, origin_y = (float(origin[0]), float(origin[1]))
    offsets = {"x0": origin_x, "y0": origin_y}
    spans: dict[str, tuple[float, float]] = {}
    outside = False

    for name, value in (("x0", float(centre[0])), ("y0", float(centre[1]))):
        try:
            config = prior_config_for_parameter(name, priors)
        except ValueError:
            continue

        prior = parse_prior_config(config, references=references)
        lower = getattr(prior, "lower", None)
        upper = getattr(prior, "upper", None)

        if lower is None or upper is None:
            continue

        spans[name] = (float(lower), float(upper))
        outside = outside or not float(lower) <= value <= float(upper)

    if not outside:
        return

    centre_x = float(centre[0]) + origin_x
    centre_y = float(centre[1]) + origin_y
    seed_x = float(references["target_x"]) + origin_x
    seed_y = float(references["target_y"]) + origin_y
    distance = math.hypot(centre_x - seed_x, centre_y - seed_y)
    on_sky = (
        ""
        if pixel_scale is None or not math.isfinite(float(pixel_scale))
        else f" ({distance * float(pixel_scale):.2f} arcsec)"
    )
    windows = " and ".join(
        f"{name} from {lower + offsets[name]:.1f} to {upper + offsets[name]:.1f}"
        for name, (lower, upper) in spans.items()
    )
    lead = (
        ""
        if seed_on_target
        else "No source was detected at the target position, so the target is "
        "the detected source nearest to it. "
    )
    subject = (
        "the priors of the centre"
        if model_name is None
        else f"the priors of the centre of {model_name}"
    )

    raise ValueError(
        f"{lead}The centre of the detected target, x = {centre_x:.1f}, "
        f"y = {centre_y:.1f} in pixels of the whole image, lies outside "
        f"{subject}: {windows}, about the target position x = {seed_x:.1f}, "
        f"y = {seed_y:.1f}, {distance:.1f} pixels{on_sky} from that centre. "
        "BayMorph fits the centre within this window about the position you "
        "give, so the position must be the centre of the galaxy: give its "
        "catalogue position in RA and Dec, or click on its centre. If the "
        "galaxy is centred where you placed it, as a disturbed or blended "
        "system may be, declare wider priors for x0 and y0."
    )


def _is_fixed_prior(prior: Any) -> bool:
    """Return whether a prior configuration declares a fixed value."""
    return (
        isinstance(prior, Mapping)
        and str(prior.get("type", "")).strip().lower() == "fixed"
    )


def _refuse_fixed_priors(config: dict[str, Any]) -> None:
    """Refuse fixed priors, which the fit of one observation cannot yet use.

    The samplers explore the sampled parameters only, and the best model, the
    fit statistics and the products of this fit are built from those alone,
    so a fixed parameter would stop the fit after the sampling. The check runs
    before any product is read or written. The joint fit of several
    observations reconstructs fixed values and is not concerned.
    """
    fit_config = config.get("fit") or {}
    configured_priors = fit_config.get("priors") or {}
    fixed = []

    # A missing prior is reported by validate_fit_priors; only the priors that
    # exist are inspected here.
    for model_name in fit_config.get("models", []):
        model_priors = configured_priors.get(model_name)

        if not isinstance(model_priors, Mapping):
            continue

        for parameter_name in get_model(model_name).parameter_names:
            try:
                prior = prior_config_for_parameter(parameter_name, model_priors)
            except ValueError:
                continue

            if _is_fixed_prior(prior):
                fixed.append(f"{model_name}.{parameter_name}")

    background_cfg = fit_config.get("background") or {}
    background_priors = background_cfg.get("priors") or {}

    for parameter_name in background_parameter_names(
        background_cfg.get("model", "constant")
    ):
        if _is_fixed_prior(background_priors.get(parameter_name)):
            fixed.append(f"background.{parameter_name}")

    if fixed:
        raise ValueError(
            "The fit of a single observation does not yet support fixed "
            f"priors: {', '.join(fixed)}. It builds its results from the "
            "sampled parameters only, so a fixed parameter would stop it "
            "after the sampling. Declare a sampled prior for each."
        )


def _build_parameter_list(
    parameter_names: list[str],
    prior_cfg: dict,
    *,
    references: dict[str, float],
    periods: Mapping[str, float] | None = None,
) -> ParameterSet:
    """Build parameters exclusively from typed scientific priors."""
    parameters = []
    periods = {} if periods is None else dict(periods)

    for name in parameter_names:
        cfg = prior_config_for_parameter(name, prior_cfg)

        parameters.append(
            Parameter(
                name,
                prior=parse_prior_config(cfg, references=references),
                period=periods.get(name),
            )
        )

    return ParameterSet(parameters)


def _build_parameter_set(
    model_name: str,
    *,
    prior_cfg: dict,
    background_cfg: dict,
    references: dict[str, float],
) -> tuple[list[str], ParameterSet]:
    """Build morphology and background parameters from typed priors only."""
    if model_name not in prior_cfg:
        raise ValueError(f"Missing prior configuration for model: {model_name}")

    model_prior_cfg = prior_cfg[model_name]

    model_definition = get_model(model_name)

    morphology_parameter_names = list(model_definition.parameter_names)

    morphology_parameters = _build_parameter_list(
        morphology_parameter_names,
        model_prior_cfg,
        references=references,
        periods=parameter_periods(model_name),
    )

    background_names = list(background_parameter_names(background_cfg["model"]))

    background_parameters = _build_parameter_list(
        background_names, background_cfg["priors"], references=references
    )

    parameter_names = morphology_parameter_names + background_names

    parameters = ParameterSet(
        morphology_parameters.all_parameters + background_parameters.all_parameters
    )

    return (parameter_names, parameters)


def _make_model_factory(model_name, psf, *, background_cfg=None):
    """Build the pickle-safe production model factory of one observation.

    The factory composes the registered morphology with the observation PSF
    and applies the declared residual background (AD-031). The same class
    serves joint multi-observation inference, where each observation injects
    its own PSF at call time instead of binding it here.
    """
    if background_cfg is None:
        background_cfg = DEFAULT_CONFIG["fit"]["background"]

    return ObservedModelFactory(
        model_name, background_model=background_cfg["model"], psf=psf
    )


def _compute_best_model(result, parameter_names, model_factory, image_shape):
    """Render the best-fit model image and its source part (AD-047).

    The source part excludes the residual background; a model without one is
    its own source part.
    """
    best_parameters = {name: result.best_parameters[name] for name in parameter_names}

    best_model = model_factory(**best_parameters)

    render_prediction = getattr(best_model, "render_prediction", None)

    if callable(render_prediction):
        best_model_image, best_source_image = render_prediction(image_shape)
    else:
        best_model_image = best_model.render(image_shape)
        best_source_image = best_model_image

    return (best_model_image, best_parameters, best_source_image)


def _compute_fit_statistics(
    data,
    model_image,
    noise,
    mask,
    n_parameters: int,
    likelihood=None,
    source_image=None,
):
    """Compute residuals and likelihood-consistent fit statistics.

    Under the nearest-neighbour likelihood of AD-047 the residuals are
    standardized by the scale of the model, which depends on its source part
    ``source_image``, and the statistic is the conditional quadratic form.
    """
    residual = data - model_image

    if isinstance(likelihood, VecchiaCorrelatedGaussianImageLikelihood):
        norm_residual = likelihood.marginal_standardized_residual(
            model_image, source_image
        )

        chi2 = float(likelihood.quadratic_form(model_image, source_image))

        n_valid = int(likelihood.n_valid_pixels)
    elif isinstance(likelihood, CorrelatedGaussianImageLikelihood):
        norm_residual = likelihood.marginal_standardized_residual(model_image)

        chi2 = float(likelihood.quadratic_form(model_image))

        n_valid = int(likelihood.n_valid_pixels)
    else:
        valid = (
            (~mask)
            & np.isfinite(data)
            & np.isfinite(model_image)
            & np.isfinite(noise)
            & (noise > 0)
        )

        norm_residual = np.full_like(residual, np.nan, dtype=float)

        norm_residual[valid] = residual[valid] / noise[valid]

        chi2 = float(np.sum(norm_residual[valid] ** 2))

        n_valid = int(np.sum(valid))

    ndof = int(n_valid - n_parameters)

    reduced_chi2 = float(chi2 / ndof) if ndof > 0 else np.nan

    return {
        "residual": residual,
        "norm_residual": norm_residual,
        "chi2": chi2,
        "n_valid_pixels": n_valid,
        "ndof": ndof,
        "reduced_chi2": reduced_chi2,
    }


def _compute_bayesian_model_comparison(products_by_model):
    """Compute Bayesian model-comparison quantities from model evidences."""
    logz = {
        model_name: float(products.posterior.logz)
        for (model_name, products) in products_by_model.items()
    }
    logz_error = {
        model_name: (
            None
            if getattr(products.posterior, "logz_error", None) is None
            else float(products.posterior.logz_error)
        )
        for (model_name, products) in products_by_model.items()
    }
    evidence_method = {}
    uncertainty_kind = {}

    for model_name, products in products_by_model.items():
        evidence = getattr(products.posterior, "evidence", None)
        evidence_method[model_name] = (
            getattr(products.posterior, "evidence_method", None)
            if evidence is None
            else evidence.method
        )
        uncertainty_kind[model_name] = (
            None if evidence is None else evidence.uncertainty_kind
        )

    if "single_sersic" not in logz or "double_sersic" not in logz:
        return {
            "logz": logz,
            "logz_error": logz_error,
            "evidence_method": evidence_method,
            "uncertainty_kind": uncertainty_kind,
            "delta_logz": {},
            "delta_logz_error": {},
            "log_bayes_factor": {},
            "bayes_factor": {},
        }

    delta_logz = logz["double_sersic"] - logz["single_sersic"]

    log_bayes_factor = float(delta_logz)
    single_error = logz_error["single_sersic"]
    double_error = logz_error["double_sersic"]
    delta_logz_error = (
        None
        if (single_error is None or double_error is None)
        else float(np.hypot(single_error, double_error))
    )

    if log_bayes_factor < 700:
        bayes_factor = float(np.exp(log_bayes_factor))
    else:
        bayes_factor = None

    return {
        "logz": logz,
        "logz_error": logz_error,
        "evidence_method": evidence_method,
        "uncertainty_kind": uncertainty_kind,
        "delta_logz": {"double_sersic_minus_single_sersic": delta_logz},
        "delta_logz_error": {
            "double_sersic_minus_single_sersic": delta_logz_error,
            "combination": (
                "quadrature_assuming_independent_estimates"
                if delta_logz_error is not None
                else None
            ),
        },
        "log_bayes_factor": {"double_sersic_over_single_sersic": log_bayes_factor},
        "bayes_factor": {"double_sersic_over_single_sersic": bayes_factor},
    }


def _build_image_inference_problem(
    *,
    model_factory,
    model_name=None,
    parameters,
    likelihood_cfg,
    data_fit,
    noise_fit,
    mask_fit,
    correlation_kernel_fit=None,
    vecchia_factorization=None,
    effective_gain=None,
):
    """Build one backend-neutral image inference problem."""
    likelihood = make_likelihood(
        likelihood_cfg,
        data=data_fit,
        noise=noise_fit,
        mask=mask_fit,
        correlation_kernel=correlation_kernel_fit,
        vecchia_factorization=vecchia_factorization,
        effective_gain=effective_gain,
    )

    # The domain in which the fast mode may draw flagged first draws again is
    # read from the model, the names of its parameters and the shape of the
    # image. The production factory records its model when none is given.
    if model_name is None:
        model_name = getattr(model_factory, "model_name", None)

    # The precision rule of the fast mode judges the two components of the
    # ellipticity of each ellipse of the geometry contract in place of its
    # position angle.
    return ImageInferenceProblem(
        model_factory=model_factory,
        parameters=parameters,
        likelihood=likelihood,
        extension_domain=functools.partial(
            fast_extension_domain,
            model_name=None if model_name is None else str(model_name),
            parameter_names=tuple(parameters.names),
            image_shape=tuple(likelihood.image_shape),
        ),
        ellipses=sampled_ellipses(
            None if model_name is None else str(model_name), parameters.names
        ),
    )


_object_label = object_label


_fit_diagnostic_title = fit_diagnostic_title


_diagnostic_title = diagnostic_title
