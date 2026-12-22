"""Real-galaxy fitting workflow."""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import math
import warnings
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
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
from baymorph.fitting.priors import (
    BetaPrior,
    LogUniformPrior,
    NormalPrior,
    UniformPrior,
)
from baymorph.likelihood import CorrelatedGaussianImageLikelihood, make_likelihood
from baymorph.likelihood.vecchia_gaussian import (
    VecchiaCorrelatedGaussianImageLikelihood,
    VecchiaFactorization,
)
from baymorph.models import get_model, registered_models
from baymorph.models.geometry import parameter_periods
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
    load_config,
    load_resolved_config,
    resolve_config,
    resolve_fit_section,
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
    DIAGNOSTIC_FIGURE_KEYS,
    diagnostic_format,
    make_output_tree,
    model_fit_paths,
    pipeline_paths,
    remove_diagnostic_figures,
    remove_figures,
    remove_model_comparison,
    require_comparison_kept,
    save_fit_resolved_config,
    save_model_comparison,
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

    return _fit_models(
        resolved,
        image_products=image_products,
        psf=psf,
        references=prior_references,
        likelihood_cfg=likelihood_cfg,
        likelihood_state=likelihood_state,
        outputs=_ConfiguredOutputs(observation=observation),
    )


def _fit_models(
    resolved: dict[str, Any],
    *,
    image_products: Any,
    psf: Any,
    references: dict[str, float],
    likelihood_cfg: Any,
    likelihood_state: RealFitLikelihoodState,
    outputs: Any,
):
    """Fit every model of a resolved configuration on inputs already loaded.

    Both entries share this body: :func:`run_real_fit_from_config`, on the
    products of the preparation that the runner makes, and
    :func:`run_real_fit_from_preparation`, on the products of the stages of
    the new preparation. ``outputs`` says where each model's products are,
    how a finished fit is reused, how the products and the completion marker
    are written, and where the comparison of the models goes:
    :class:`_ConfiguredOutputs` or :class:`_PreparedOutputs`.
    """
    models = resolved["fit"]["models"]
    comparison_cfg = resolved["fit"]["comparison"]
    compared = len(models) > 1 and comparison_cfg["enabled"] is True
    overwrite = bool(resolved["outputs"].get("overwrite", False))
    inputs = _input_digests(
        image_products,
        psf=psf,
        likelihood_cfg=likelihood_cfg,
        likelihood_state=likelihood_state,
        preparation=outputs.preparation,
    )
    model_configs = {name: outputs.model_config(resolved, name) for name in models}
    fitted = {}

    # A finished model is reloaded, not fitted again, so a run of several
    # models that was interrupted continues with the models not fitted yet.
    # What cannot be reused, compared or written stops the run here, before
    # any model is sampled.
    for model_name, model_config in model_configs.items():
        completion_path = outputs.paths(model_config, model_name)["complete"]

        if completion_path.exists() and not overwrite:
            fitted[model_name] = outputs.reuse(
                model_config,
                model_name=model_name,
                completion_path=completion_path,
            )
            _require_fit_of_inputs(
                fitted[model_name],
                inputs,
                model_name=model_name,
                completion_path=completion_path,
            )

    if compared:
        metric = comparison_cfg["metric"]

        if metric != "bayes_factor":
            raise ValueError(
                "Unsupported model-comparison metric "
                f"{metric!r}. Supported metric: 'bayes_factor'."
            )

        require_comparison_kept(
            outputs.comparison_file(resolved),
            {
                name: fitted[name].posterior.logz if name in fitted else None
                for name in models
            },
            overwrite=overwrite,
        )
        priors = {
            name: _prior_records(resolved, name, references) for name in models
        }

    for model_name, model_config in model_configs.items():
        if model_name in fitted:
            continue

        model_paths = outputs.paths(model_config, model_name)
        completion_path = model_paths["complete"]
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
            references=references,
            likelihood_cfg=likelihood_cfg,
            likelihood_state=likelihood_state,
            sampler_cfg=model_config["fit"]["sampler"],
            checkpoint_directory=model_paths["dir"],
            mode=model_config["fit"].get("mode", "evidence"),
            fast_cfg=model_config["fit"].get("fast"),
            before_sampling=partial(
                _start_model_fit,
                outputs,
                model_config,
                model_name=model_name,
                completion_path=completion_path,
            ),
            inputs=inputs,
            **outputs.execution_keywords(model_name),
        )

        outputs.save(
            model_config,
            model_name,
            products,
            boundary_priors=_resolved_boundary_priors(
                model_name=model_name,
                prior_cfg=model_config["fit"]["priors"],
                background_cfg=model_config["fit"].get(
                    "background", DEFAULT_CONFIG["fit"]["background"]
                ),
                references=references,
            ),
        )

        outputs.mark(
            completion_path,
            model_name=model_name,
            config=model_config,
            products=products,
        )

        fitted[model_name] = products

    all_products = {name: fitted[name] for name in models}

    if len(all_products) == 1:
        return next(iter(all_products.values()))

    if compared:
        comparison = {
            **_compute_bayesian_model_comparison(all_products),
            "inputs": inputs,
            "priors": priors,
            # The digest that the completion marker of each fit records.
            "config_sha256": {
                name: _completion_digest(config, name, outputs.preparation)
                for name, config in model_configs.items()
            },
            "baymorph_source": _baymorph_source_signature(),
            "runtime_versions": _checkpoint_runtime_versions(),
        }
        save_model_comparison(
            outputs.comparison_file(resolved), comparison, overwrite=overwrite
        )

    return all_products


def _input_digests(
    image_products: Any,
    *,
    psf: Any,
    likelihood_cfg: Any,
    likelihood_state: RealFitLikelihoodState,
    preparation: Mapping[str, Any] | None,
) -> dict[str, str]:
    """Return the digest of each input that the fits of one run share.

    They are the prepared pixels, the mask, the noise, the rest of the
    likelihood, which is its configuration with its normalization, the
    correlation of the noise and the gain, the PSF and, on the path of the new
    preparation, its products. An evidence is the probability of the data
    under a model, so the ratio of two is a Bayes factor only when the fits
    share all of these.
    """
    gain = likelihood_state.effective_gain
    inputs = {
        "data": _checkpoint_signature_value(image_products.prepared_data),
        "mask": _checkpoint_signature_value(image_products.fitting_mask),
        "noise": _checkpoint_signature_value(likelihood_state.noise),
        "likelihood": _checkpoint_signature_value(
            {
                "configuration": likelihood_cfg,
                "correlation_kernel": likelihood_state.correlation_kernel,
                "effective_gain": None if gain is None else gain.value,
            }
        ),
        "psf": _runtime_psf_checkpoint_signature(psf),
    }

    if preparation is not None:
        inputs["preparation"] = _checkpoint_signature_value(dict(preparation))

    return {name: _canonical_json_sha256(value) for name, value in inputs.items()}


def _require_fit_of_inputs(
    products: RealFitProducts,
    inputs: Mapping[str, str],
    *,
    model_name: str,
    completion_path: Path,
) -> None:
    """Refuse to reuse a finished fit that was made on other inputs.

    Its configuration is the same, but the preparation or the PSF was built
    again since: the fit is not one of the present data, and its evidence
    gives no Bayes factor with theirs. A fit whose ``posterior.npz`` is
    missing does not say what it was made on.
    """
    if products.posterior is None:
        reason = "It holds no posterior.npz, which records the inputs of the fit"
    else:
        recorded = products.posterior.provenance.get("inputs", {})
        differing = [name for name in inputs if recorded.get(name) != inputs[name]]

        if not differing:
            return

        reason = (
            "Its posterior.npz does not hold the digest of the present "
            f"{', '.join(differing)}: the preparation or the PSF was built again "
            "since, with another result"
        )

    raise FileExistsError(
        f"A complete fit already exists for model {model_name!r}: "
        f"{completion_path}. {reason}, so the fit is neither reused nor compared "
        "with fits of the present ones. Use a new output namespace, or set "
        "outputs.overwrite=true explicitly."
    )


def _start_model_fit(
    outputs: Any,
    model_config: dict[str, Any],
    *,
    model_name: str,
    completion_path: Path,
) -> None:
    """Remove what the new fit of a model replaces, once its checks have passed.

    An evidence fit also removes the saved comparison that holds the earlier
    evidence of its model. A fast fit gives no evidence and has its own
    folder, so it leaves the comparison as it is.
    """
    if model_config["fit"].get("mode", "evidence") != "fast":
        remove_model_comparison(outputs.comparison_file(model_config), model_name)

    outputs.start(model_config, model_name=model_name, completion_path=completion_path)


@dataclass(frozen=True)
class _ConfiguredOutputs:
    """Where the fit of the preparation that the runner makes writes.

    Every method calls the function that this fit has always called, by its
    name in this module, so that a test which replaces one of them replaces
    it here too.
    """

    observation: Observation | None = None
    preparation: Mapping[str, Any] | None = None

    def model_config(self, resolved: dict[str, Any], model_name: str) -> dict:
        return _single_model_fit_config(resolved, model_name)

    def paths(self, model_config: dict[str, Any], model_name: str) -> dict:
        return pipeline_paths(model_config)["fits"][model_name]

    def reuse(self, model_config, *, model_name, completion_path):
        return _load_completed_model_fit(
            model_config, model_name=model_name, completion_path=completion_path
        )

    def start(self, model_config, *, model_name, completion_path) -> None:
        _start_model_fit_output(
            model_config, model_name=model_name, completion_path=completion_path
        )

    def execution_keywords(self, model_name: str) -> dict[str, Any]:
        return {}

    def save(self, model_config, model_name, products, *, boundary_priors) -> None:
        save_real_fit_products(
            model_config,
            model_name,
            products,
            observation=self.observation,
            boundary_priors=boundary_priors,
        )

    def mark(self, completion_path, *, model_name, config, products) -> None:
        _write_fit_completion_marker(
            completion_path, model_name=model_name, config=config, products=products
        )

    def comparison_file(self, config: dict[str, Any]) -> Path:
        return pipeline_paths(config)["model_comparison"]["bayes_factor"]


def run_real_fit_from_preparation(
    config: str | Path | Mapping[str, Any], *, project_root: str | Path
):
    """Run the fit of one observation on the products of the new preparation.

    A script or a notebook runs the stages of the new preparation and saves
    their products with
    :func:`baymorph.preparation.fit_inputs.save_preparation`. This reads them
    back with :func:`baymorph.preparation.fit_inputs.load_fit_inputs`, which
    checks every byte of them, that they belong together and that the
    configuration describes them, and fits every model of ``fit.models`` in
    the mode of ``fit.mode``, as :func:`run_real_fit_from_config` does on the
    products of the preparation that the runner makes. Every check is made
    before any output is written.

    The nearest-neighbour factorization of the likelihood takes the order
    that the noise stage chose, checked by
    :func:`baymorph.preparation.fit_inputs.fit_vecchia_order`: the
    configuration states no order, and the resolved configuration that the
    fit records holds the likelihood section that the fit built. After the
    fit of each model, in either mode and whatever its reliability, the
    ratio of the width of every parameter under the exact correlation of the
    likelihood's kernel, up to lag 8, to the width that the factorization
    reports is computed at the posterior median by
    :func:`baymorph.analysis.factorization_widths.factorization_check`,
    recorded in its summary as ``factorization_check`` and warned about
    outside the tolerance of the noise stage; it never stops the fit, and
    the widths of the fit are not corrected by it.

    The fit writes into ``<outputs.root>/<object.name>/fits/``, relative to
    the project folder, the products that :func:`run_real_fit_from_config`
    writes, with a section ``preparation`` in its summary that records the
    identity of every product it read; the signature of a sampler checkpoint
    and the completion marker cover those identities and the fingerprint of
    the factorization, so a fit is never resumed or reused on other products
    or with another factorization. The diagnostic figures are not drawn on
    this path: draw them from the products.

    Parameters
    ----------
    config : str, pathlib.Path or Mapping
        The configuration, a YAML file or its mapping. Its sections
        ``object``, ``data``, ``outputs``, ``preparation`` and ``psf`` are read
        by the reader of the new preparation, its ``fit`` section by the rules
        of the fit, with ``fit.likelihood`` read as the configuration states
        it; ``simulation`` and ``diagnostics`` are refused.
    project_root : str or pathlib.Path
        The folder of the project, to which ``data.image_path`` and
        ``outputs.root`` are relative.

    Returns
    -------
    RealFitProducts or dict
        The products of the fit of the model, or of each model by name.

    Raises
    ------
    FileNotFoundError
        If a product, the image or the project folder is missing.
    ValueError
        If a section is refused, the products do not belong together or to
        the configuration, the likelihood section asks for what this path
        does not read or states the order of the factorization, the order
        that the noise stage chose fails its checks, or the centre of the
        target lies outside its priors.
    """
    # The stages of the new preparation import this package, so the adapter
    # is imported here, when the fit runs.
    from baymorph.preparation.fit_inputs import (
        REFUSED_FIT_SECTIONS,
        fit_likelihood,
        load_fit_inputs,
        preparation_namespace,
    )
    from baymorph.preparation.schema import read_preparation_settings

    raw = load_config(config) if isinstance(config, (str, Path)) else deepcopy(config)

    if not isinstance(raw, Mapping):
        raise TypeError("A configuration is a mapping of sections.")

    refused = [name for name in REFUSED_FIT_SECTIONS if name in raw]

    if refused:
        raise ValueError(
            f"A fit of the products of the new preparation does not read the "
            f"section(s) {refused}: it runs no simulation and draws no figure. "
            "Leave them out, and draw the figures from the products of the fit."
        )

    settings = read_preparation_settings(raw)
    resolved = {**settings.as_dict(), "fit": resolve_fit_section(raw)}

    validate_fit_priors(resolved)
    _refuse_fixed_priors(resolved)

    namespace = preparation_namespace(settings, project_root=project_root)
    _refuse_old_products(namespace)
    inputs = load_fit_inputs(settings, project_root=project_root)
    _require_inputs_centre_within_priors(resolved, inputs)
    # The resolved section holds the order of the fit of the runner, 24
    # neighbours, which this fit would refuse: it reads fit.likelihood as the
    # configuration states it, checked by resolve_fit_section, and records the
    # section that it builds, with the order that the noise stage chose.
    likelihood_cfg, likelihood_state = fit_likelihood(
        inputs, raw["fit"].get("likelihood") if "fit" in raw else None
    )
    resolved["fit"]["likelihood"] = deepcopy(likelihood_cfg)
    require_complete_likelihood_normalization(likelihood_state)
    sky_field, field_failure = _estimate_field(inputs)
    outputs = _PreparedOutputs.of(
        resolved,
        inputs,
        namespace=namespace,
        likelihood_state=likelihood_state,
        sky_field=sky_field,
        field_failure=field_failure,
    )

    for message in outputs.notices:
        warnings.warn(message, RuntimeWarning, stacklevel=2)

    outputs.make_tree()

    return _fit_models(
        resolved,
        image_products=_PreparedImage(
            prepared_data=inputs.data, fitting_mask=inputs.fitting_mask
        ),
        psf=inputs.psf,
        references=dict(inputs.references),
        likelihood_cfg=likelihood_cfg,
        likelihood_state=likelihood_state,
        outputs=outputs,
    )


@dataclass(frozen=True)
class _PreparedImage:
    """The arrays of the prepared image that the fit of a model reads."""

    prepared_data: np.ndarray
    fitting_mask: np.ndarray


def _plain(value: Any) -> Any:
    """Return ``value`` with every mapping a dict and every sequence a list."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]

    return value


def _require_inputs_centre_within_priors(
    resolved: Mapping[str, Any], inputs: Any
) -> None:
    """Check the measured centre of the target against every model's priors."""
    references = dict(inputs.references)
    seed_on_target = position_on_segment(
        inputs.target_segment, references["target_x"], references["target_y"]
    )
    origin = (
        float(inputs.cutout_bounds["xmin"]),
        float(inputs.cutout_bounds["ymin"]),
    )

    for model_name in resolved["fit"]["models"]:
        require_centre_within_priors(
            centre=(float(inputs.centre[0]), float(inputs.centre[1])),
            priors=resolved["fit"]["priors"].get(model_name, {}),
            references=references,
            origin=origin,
            pixel_scale=inputs.pixel_scale,
            seed_on_target=seed_on_target,
            model_name=model_name,
        )


def _refuse_old_products(namespace: Path) -> None:
    """Stop when the folder of the object holds products of the old preparation."""
    folder = namespace / "image_preparation"

    if folder.is_dir() and any(path.is_file() for path in folder.rglob("*")):
        raise ValueError(
            f"The folder {namespace} holds products of the preparation that the "
            "runner makes, under image_preparation/. The products of the new "
            "preparation and their fits go into a folder of their own: use a new "
            "object.name."
        )


def _preparation_text_lines(provenance: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the lines of the text summary on the products the fit read."""
    noise = provenance["noise"]
    gain = provenance["gain"]
    psf = provenance["psf"]
    store = provenance["store"]
    chosen = noise["vecchia_order_chosen"]
    factors = noise["vecchia_orders_tried"][str(chosen)]
    lines = [
        f"Preparation: the products of the new stages, in {store['path']}",
        (
            f"Sky: level {provenance['sky']['level']:.8g} subtracted, scale "
            f"{provenance['sky']['scale']:.8g}"
        ),
        (
            f"Sky correlation: the {noise['estimator']} kernel, sum "
            f"{float(noise['kernel_sum']):.6g}; nearest neighbours "
            f"{noise['vecchia_order_used']} (the noise stage chose {chosen}: "
            "calibration factors of the templates on the kernel from "
            f"{float(factors['smallest']):.4f} to {float(factors['largest']):.4f}, "
            f"passing on {float(factors['replica_share']):.0%} of the accepted "
            "replica kernels)"
        ),
        (
            "Effective gain: the source variance is absent"
            if gain["state"] == "absent"
            else f"Effective gain: {float(gain['value']):.8g} ({gain['state']}, "
            f"{gain['route']})"
        ),
        (
            f"PSF: from {'a file' if psf['route'] == 'file' else 'the stars'}, "
            f"half-maximum width {float(psf['width']):.6g} px, bound {psf['bound']}"
        ),
    ]
    convention = psf.get("flux_convention") or {}
    factor = convention.get("factor")

    if factor is not None:
        lines.append(
            f"Flux: the fitted flux is the flux within the support of the PSF; "
            f"divided by {float(factor):.6g} it is the flux in the reference "
            "aperture of the PSF"
        )

    lines.append(
        "These inputs are fixed: never fitted, their uncertainty not propagated"
    )

    return tuple(lines)


SKY_FIELD_FILE = "sky_field_widths.json"
"""The record of the widths of the large-scale sky field of a fit, in the
folder of its model."""

SKY_FIELD_LIMIT = (
    "The widths of a large-scale sky field are validated only for one "
    "simulated galaxy: in a test on real and simulated skies those of the "
    "radius were too narrow, and on real skies those of the flux too."
)
"""The limit of the widths, as the documentation states it."""


def _estimate_field(inputs: Any) -> tuple[Any, str | None]:
    """Return the large-scale sky field of the fit, or why it cannot be fitted.

    The field is fitted once, before any output, when the noise product makes
    its widths mandatory: to the final sky region of the sky stage on its
    square, with the sky scale of the sky stage. A field that the sky of the
    image cannot give, a condition of the data that
    :func:`~baymorph.analysis.sky_field.estimate_sky_field` names, returns its
    reason; without mandatory widths the field is not fitted.
    """
    from baymorph.analysis.sky_field import estimate_sky_field

    if not inputs.field_widths_mandatory:
        return None, None

    try:
        sky_field = estimate_sky_field(
            inputs.sky_square, inputs.sky_region, sky_scale=inputs.sky_scale
        )
    except ValueError as error:
        return None, f"The field cannot be fitted to the sky of the image: {error}"

    return sky_field, None


def _sky_field_widths(
    inputs: Any,
    problem: Any,
    posterior: Any,
    *,
    sky_field: Any = None,
    field_failure: str | None = None,
) -> dict[str, Any]:
    """Return the record of the widths of the large-scale sky field of one fit.

    The widths are computed when the noise product makes them mandatory, the
    fit using the field-separated kernel, from ``sky_field``, the field of
    :func:`_estimate_field`, at the maximum-likelihood estimate that
    :func:`baymorph.analysis.sky_field.sky_field_uncertainty` finds from the
    posterior. What stops them gives the status ``"failed"`` with the
    reason: a field that the sky cannot give (``field_failure``), and every
    ``ValueError`` of the widths, such as a posterior without a positive
    standard deviation or a covariance that the image does not constrain;
    the loader of the fit refuses such a fit unless told otherwise. Any other
    error stops the fit.
    """
    from baymorph.analysis.sky_field import sky_field_uncertainty
    from baymorph.preparation.fit_inputs import field_calibration

    if not inputs.field_widths_mandatory:
        return {
            "status": "not_applicable",
            "reason": (
                f"The fit uses the {inputs.estimator} kernel, which keeps the "
                "variance of a large-scale field in the noise of the likelihood: "
                "the widths of the field would count it twice."
            ),
        }

    if field_failure is not None or sky_field is None:
        return {
            "status": "failed",
            "reason": field_failure or "The field of the sky was not fitted.",
        }

    try:
        uncertainty = sky_field_uncertainty(
            problem,
            posterior,
            sky_field,
            noise_calibration=field_calibration(inputs),
        )
    except ValueError as error:
        return {
            "status": "failed",
            "reason": f"The widths cannot be computed from this fit: {error}",
            "field": sky_field.as_dict(),
        }

    return uncertainty.as_dict()


def _require_field_calibration(inputs: Any, problem: Any) -> None:
    """Check, before sampling, that the widths will accept the likelihood.

    The calibration of the field-separated kernel must be that of the
    likelihood of the problem, which a fit with mandatory widths needs after
    its sampling; a mismatch is an error of the code, so it stops the fit
    before the sampler runs.
    """
    from baymorph.analysis.sky_field import _require_field_separated
    from baymorph.preparation.fit_inputs import field_calibration

    if inputs.field_widths_mandatory:
        _require_field_separated(problem.likelihood, field_calibration(inputs))


def _sky_field_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return the section ``sky_field`` of the summary of a fit."""
    summary: dict[str, Any] = {"status": record["status"]}

    if "reason" in record:
        summary["reason"] = record["reason"]

    if record.get("field") is not None:
        summary["field"] = {
            key: record["field"][key]
            for key in (
                "amplitude",
                "length_px",
                "offset",
                "reach_px",
                "region_lengths",
                "reach_lengths",
                "length_at_bound",
            )
        }

    if "flags" in record:
        summary["flags"] = list(record["flags"])

    if record.get("prior_bound_contacts"):
        summary["prior_bound_contacts"] = record["prior_bound_contacts"]

    widths = record.get("widths")

    if widths is not None:
        summary["widths"] = widths["widths"]
        summary["widths_without_field"] = widths["likelihood_widths"]
        summary["widths_over_posterior"] = widths["over_posterior"]

    if record["status"] != "not_applicable":
        summary["file"] = SKY_FIELD_FILE
        summary["limit"] = SKY_FIELD_LIMIT

    return summary


def _sky_field_text(summary: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the lines of the text summary on the widths of the sky field."""
    status = summary["status"]

    if status == "not_applicable":
        return (
            "Sky-field widths: not applicable; the autocovariance kernel keeps "
            "the field in the noise",
        )

    if status == "computed":
        lines = [
            f"Sky-field widths: mandatory, computed in {SKY_FIELD_FILE}; they are "
            "the intervals of the reported values, the posterior widths beside "
            "them"
        ]
        lines.extend(
            f"  {name}: {float(width):.6g} (posterior x "
            f"{float(summary['widths_over_posterior'][name]):.4g})"
            for name, width in summary["widths"].items()
        )
    elif status == "at_prior_bound":
        lines = [
            "Sky-field widths: mandatory; the maximum-likelihood estimate lies on a "
            f"bound of its prior, so it has no sandwich (see {SKY_FIELD_FILE})"
        ]
    else:
        lines = [
            "Sky-field widths: mandatory and NOT computed; the intervals are those "
            f"of the posterior only: {summary.get('reason')}"
        ]

    flag_words = {
        "estimate_not_converged": (
            "the search for the maximum-likelihood estimate did not converge"
        ),
        "field_length_at_bound": "the length of the field ended on a bound",
    }
    lines.extend(
        f"Flag of the widths: {flag_words.get(flag, flag)}"
        for flag in summary.get("flags", [])
    )
    lines.append(f"Limit: {SKY_FIELD_LIMIT}")

    return tuple(lines)


def _factorization_tolerance() -> float:
    """Return the tolerance of the factors of the check after each fit.

    It is the bound of the noise stage on the calibration factors of the
    order it chooses, ``VECCHIA_TOLERANCE``, imported when a fit is saved
    because the stages of the new preparation import this package.
    """
    from baymorph.preparation.noise import VECCHIA_TOLERANCE

    return float(VECCHIA_TOLERANCE)


def _factorization_check(problem: Any, posterior: Any) -> dict[str, Any]:
    """Return the record of the factorization check of one fit.

    The record of
    :func:`baymorph.analysis.factorization_widths.factorization_check` at the
    posterior median, with the tolerance of :func:`_factorization_tolerance`.
    A median on a bound of its prior, or at which the factors are undefined,
    is a condition of the data that the record states; any other error stops
    the fit before its completion marker.
    """
    from baymorph.analysis.factorization_widths import factorization_check

    return factorization_check(
        problem, posterior, tolerance=_factorization_tolerance()
    )


def _factor_list(record: Mapping[str, Any], names: list[str]) -> str:
    """Return the factors of the named parameters, as ``name factor`` pairs."""
    return ", ".join(f"{name} {float(record['factors'][name]):.4f}" for name in names)


def _factorization_check_text(record: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the lines of the text summary on the factorization check."""
    status = record["status"]

    if status == "at_prior_bound":
        return (
            "Factorization check not made: the posterior median lies on a bound "
            f"of the prior of {sorted(record['prior_bound_contacts'])}",
        )

    if status != "computed":
        return (f"Factorization check not made: {record['reason']}",)

    factors = record["factors"]
    smallest = min(factors, key=factors.get)
    largest = max(factors, key=factors.get)
    tolerance = float(record["tolerance"])
    lines = [
        "Factorization check, at the posterior median: the true width of each "
        "parameter over the width that the factorization reports lies from "
        f"{float(factors[smallest]):.4f} ({smallest}) to "
        f"{float(factors[largest]):.4f} ({largest}), with "
        f"{record['max_neighbors']} nearest neighbours and the tolerance "
        f"[1/{tolerance:.12g}, {tolerance:.12g}]"
    ]

    if record["outside"]:
        lines.append(
            "Factorization check: outside the tolerance, "
            f"{_factor_list(record, record['outside'])}; the widths of the fit "
            "are not corrected"
        )

    return tuple(lines)


def _factorization_check_warning(
    model_name: str, record: Mapping[str, Any]
) -> str | None:
    """Return the warning of the factorization check of one fit, or None.

    A warning names the factors outside the tolerance, or says why the check
    was not made.
    """
    status = record["status"]

    if status == "at_prior_bound":
        return (
            f"The factorization check of {model_name!r} was not made: the "
            "posterior median lies on a bound of the prior of "
            f"{sorted(record['prior_bound_contacts'])}, where the widths have no "
            "linear expansion."
        )

    if status != "computed":
        return (
            f"The factorization check of {model_name!r} was not made: "
            f"{record['reason']}"
        )

    if not record["outside"]:
        return None

    tolerance = float(record["tolerance"])

    return (
        f"The factorization check of {model_name!r} finds factors outside "
        f"[1/{tolerance:.12g}, {tolerance:.12g}] at the posterior median: "
        f"{_factor_list(record, record['outside'])}, the ratio of the true width "
        "of each parameter under the exact correlation of the likelihood's "
        "kernel, up to lag 8, to the width that the factorization reports. The "
        "widths of the fit are not corrected by them."
    )


def _factorization_fingerprint(
    factorization: VecchiaFactorization,
) -> dict[str, Any]:
    """Return what identifies the nearest-neighbour factorization of a fit.

    Its order, its smallest conditional variance, its number of valid pixels,
    the log determinant of the correlation it factorizes, the digests of its
    kernel and of its mask, and its schema and version.
    """
    return {
        "max_neighbors": int(factorization.max_neighbors),
        "min_conditional_variance": float(factorization.min_conditional_variance),
        "valid_pixels": int(factorization.n_valid_pixels),
        "correlation_logdet": float(factorization.correlation_logdet),
        "correlation_kernel_sha256": str(factorization.correlation_kernel_sha256),
        "valid_mask_sha256": str(factorization.valid_mask_sha256),
        "schema": str(factorization.schema),
        "version": int(factorization.version),
    }


@dataclass
class _PreparedOutputs:
    """Where the fit of the products of the new preparation writes.

    The paths are those of the output tree, under the folder of the object
    resolved against the project folder; the identities and the manifest
    digests of the products and the fingerprint of the factorization of the
    likelihood, ``preparation``, enter the signature of a sampler checkpoint
    and the completion marker; ``summary`` is the section ``preparation`` of
    the summary. Before the products of a model are saved, its problem, kept
    when it is built, gives the sections ``sky_field`` and
    ``factorization_check`` of its summary.
    """

    namespace: Path
    model_paths: dict[str, dict[str, Path]]
    comparison_path: Path
    preparation: dict[str, Any]
    summary: dict[str, Any]
    text_lines: tuple[str, ...]
    inputs: Any = None
    sky_field: Any = None
    field_failure: str | None = None
    notices: tuple[str, ...] = ()
    problems: dict[str, Any] = field(default_factory=dict)
    sky_fields: dict[str, str] = field(default_factory=dict)

    @classmethod
    def of(
        cls,
        resolved: Mapping[str, Any],
        inputs: Any,
        *,
        namespace: Path,
        likelihood_state: RealFitLikelihoodState,
        sky_field: Any = None,
        field_failure: str | None = None,
    ) -> _PreparedOutputs:
        """Return the outputs of a fit of these inputs and this configuration."""
        fast = str(resolved["fit"].get("mode", "evidence")) == "fast"
        summary = _plain(inputs.provenance)
        fingerprint = _factorization_fingerprint(likelihood_state.vecchia_factorization)
        summary["noise"]["vecchia_order_used"] = fingerprint["max_neighbors"]
        summary["noise"]["factorization"] = dict(fingerprint)
        # Every warning of the stages is shown. None concerns the order of the
        # factorization: the fit builds the order that the noise stage chose.
        notices = list(inputs.warnings)

        if field_failure is not None:
            notices.append(
                "The widths of the large-scale sky field are mandatory for this "
                f"image and will not be computed: {field_failure}"
            )

        return cls(
            namespace=namespace,
            model_paths=model_fit_paths(
                namespace,
                resolved["fit"]["models"],
                fast=fast,
                plot_format=diagnostic_format(dict(resolved)),
            ),
            comparison_path=namespace / "model_comparison" / "bayes_factor.json",
            preparation={
                "kind": summary["kind"],
                "identities": dict(inputs.identities),
                "manifests": dict(inputs.manifests),
                "factorization": dict(fingerprint),
            },
            summary=summary,
            text_lines=_preparation_text_lines(summary)
            + tuple(f"Warning of the preparation: {notice}" for notice in notices),
            inputs=inputs,
            sky_field=sky_field,
            field_failure=field_failure,
            notices=tuple(dict.fromkeys(notices)),
        )

    def make_tree(self) -> None:
        """Create the folders of the fits and of the comparison of the models."""
        for paths in self.model_paths.values():
            paths["dir"].mkdir(parents=True, exist_ok=True)

        self.comparison_path.parent.mkdir(parents=True, exist_ok=True)

    def model_config(self, resolved: dict[str, Any], model_name: str) -> dict:
        return _single_model_fit_config(
            resolved, model_name, fit_directory=self.model_paths[model_name]["dir"]
        )

    def paths(self, model_config: dict[str, Any], model_name: str) -> dict:
        return self.model_paths[model_name]

    def reuse(self, model_config, *, model_name, completion_path):
        return _load_completed_prepared_fit(
            model_config,
            model_name=model_name,
            completion_path=completion_path,
            preparation=self.preparation,
            paths=self.model_paths[model_name],
        )

    def start(self, model_config, *, model_name, completion_path) -> None:
        if completion_path.exists():
            completion_path.unlink()

        paths = self.model_paths[model_name]
        remove_figures(paths[key] for key in DIAGNOSTIC_FIGURE_KEYS)
        (paths["dir"] / SKY_FIELD_FILE).unlink(missing_ok=True)
        record = {
            **_plain(model_config),
            "preparation_products": _plain(self.preparation),
        }

        with paths["config_resolved"].open("w") as stream:
            yaml.safe_dump(record, stream, sort_keys=False)

    def execution_keywords(self, model_name: str) -> dict[str, Any]:
        return {
            "preparation": self.preparation,
            "on_problem": partial(self._keep_problem, model_name),
        }

    def _keep_problem(self, model_name: str, problem: Any) -> None:
        _require_field_calibration(self.inputs, problem)
        self.problems[model_name] = problem

    def save(self, model_config, model_name, products, *, boundary_priors) -> None:
        paths = self.model_paths[model_name]
        record = _sky_field_widths(
            self.inputs,
            self.problems.get(model_name),
            None if products.posterior is None else products.posterior.posterior,
            sky_field=self.sky_field,
            field_failure=self.field_failure,
        )

        if record["status"] != "not_applicable":
            _write_json_atomic(
                paths["dir"] / SKY_FIELD_FILE, json_compatible_metadata(record)
            )

        sky_field = _sky_field_summary(record)
        self.sky_fields[model_name] = sky_field["status"]

        if sky_field["status"] == "failed":
            warnings.warn(
                f"The widths of the large-scale sky field of {model_name!r} are "
                f"mandatory and were not computed: {sky_field.get('reason')}",
                RuntimeWarning,
                stacklevel=2,
            )

        # The factorization check never stops the fit: only its conditions of
        # the data become a status, and it runs before the completion marker,
        # so an error of its code stops the fit unmarked.
        check = _factorization_check(
            self.problems.get(model_name),
            None if products.posterior is None else products.posterior.posterior,
        )
        warning = _factorization_check_warning(model_name, check)

        if warning is not None:
            warnings.warn(warning, RuntimeWarning, stacklevel=2)

        save_real_fit_products(
            model_config,
            model_name,
            products,
            observation=None,
            boundary_priors=boundary_priors,
            paths=paths,
            summary_extra={
                "preparation": self.summary,
                "sky_field": sky_field,
                "factorization_check": check,
            },
            text_lines=self.text_lines
            + _sky_field_text(sky_field)
            + _factorization_check_text(check),
        )

    def mark(self, completion_path, *, model_name, config, products) -> None:
        _write_fit_completion_marker(
            completion_path,
            model_name=model_name,
            config=config,
            products=products,
            preparation=self.preparation,
            sky_field=self.sky_fields.get(model_name),
        )

    def comparison_file(self, config: dict[str, Any]) -> Path:
        return self.comparison_path


def _load_completed_prepared_fit(
    config: dict[str, Any],
    *,
    model_name: str,
    completion_path: Path,
    preparation: Mapping[str, Any],
    paths: Mapping[str, Path],
) -> RealFitProducts:
    """Reload the finished fit of one model made on the same products.

    As :func:`_load_completed_model_fit`, with the digest of the completion
    marker covering the identities and the manifest digests of the products
    of the new preparation that the fit read and the fingerprint of the
    factorization of its likelihood.
    """
    advice = "Use a new output namespace, or set outputs.overwrite=true explicitly."
    exists = (
        f"A complete fit already exists for model {model_name!r}: {completion_path}."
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

    if marker.get("baymorph_source") != _baymorph_source_signature() or (
        marker.get("runtime_versions") != _checkpoint_runtime_versions()
    ):
        raise FileExistsError(
            f"{exists} It was made with another BayMorph source or other "
            f"library versions, or records none, so it is not reused. {advice}"
        )

    if marker.get("config_sha256") != _completion_digest(
        config, model_name, preparation
    ):
        raise FileExistsError(
            f"{exists} It was made with another configuration or on other "
            f"products of the preparation, so it is not reused. {advice}"
        )

    if marker.get("sky_field") == "failed":
        warnings.warn(
            f"The finished fit of {model_name!r} in {completion_path.parent} is "
            "reused, and the widths of its large-scale sky field, mandatory for "
            f"this image, were not computed ({SKY_FIELD_FILE} says why).",
            RuntimeWarning,
            stacklevel=2,
        )

    try:
        return _read_fit_products(paths, model_name)
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(
            f"The complete fit of model {model_name!r} in "
            f"{completion_path.parent} was made with this configuration and "
            f"these products, but its products cannot be reloaded: {exc}. {advice}"
        ) from exc


def load_prepared_fit_products(
    config: str | Path | Mapping[str, Any],
    model_name: str,
    *,
    project_root: str | Path,
    allow_unreliable: bool = False,
    allow_other_configuration: bool = False,
    allow_without_field_widths: bool = False,
) -> RealFitProducts:
    """Load the saved fit of one model made on the products of the new preparation.

    The sibling of :func:`load_real_fit_products` for the fits of
    :func:`run_real_fit_from_preparation`: it reads the products of the fit
    from the output tree of the configuration, resolved against the project
    folder, and never reads the products of the preparation. It refuses the
    same fits, unless the same arguments are true, and a fit whose mandatory
    widths of the large-scale sky field could not be computed unless
    ``allow_without_field_widths`` is true.
    """
    from baymorph.preparation.fit_inputs import preparation_namespace
    from baymorph.preparation.schema import read_preparation_settings

    raw = load_config(config) if isinstance(config, (str, Path)) else deepcopy(config)
    # The section that a fit adds to the config_resolved.yaml beside it, which
    # is a configuration of that fit too.
    raw.pop("preparation_products", None)
    settings = read_preparation_settings(raw)
    fit = resolve_fit_section(raw)

    if model_name not in fit["models"]:
        raise ValueError(f"Model {model_name!r} is not present in fit.models.")

    paths = model_fit_paths(
        preparation_namespace(settings, project_root=project_root),
        [model_name],
        fast=str(fit.get("mode", "evidence")) == "fast",
        plot_format=diagnostic_format({}),
    )[model_name]
    marker = _finished_fit_marker(paths, model_name, allow_unreliable=allow_unreliable)

    if not isinstance(marker.get("preparation"), dict):
        raise ValueError(
            f"The completion marker of the fit of {model_name!r} in {paths['dir']} "
            "names no products of the new preparation: it is not a fit of "
            "run_real_fit_from_preparation."
        )

    if not allow_other_configuration:
        _require_fit_of_configuration(
            paths, model_name, {**settings.as_dict(), "fit": fit}
        )

    if not allow_without_field_widths:
        if marker.get("sky_field") == "failed":
            raise ValueError(
                f"The fit of {model_name!r} in {paths['dir']} lacks the widths of "
                "the large-scale sky field that its image makes mandatory: they "
                f"could not be computed ({SKY_FIELD_FILE} says why), so its "
                "intervals are the posterior's only. Pass "
                "allow_without_field_widths=True to read it anyway."
            )

    return _read_fit_products(paths, model_name)


def _finished_fit_marker(
    paths: Mapping[str, Path], model_name: str, *, allow_unreliable: bool
) -> dict[str, Any]:
    """Return the completion marker of a saved fit, or refuse to read the fit.

    A fit without a readable marker was not completed. A fast fit that its
    marker records as unreliable is read only when ``allow_unreliable`` is
    true.
    """
    try:
        marker = json.loads(paths["complete"].read_text())

        if not isinstance(marker, dict):
            raise ValueError("it is not a JSON object")
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"The fit of {model_name!r} in {paths['dir']} has no readable "
            f"completion marker ({exc}): it was not completed, so it is not read."
        ) from exc

    if marker.get("status") == FIT_STATUS_UNRELIABLE and not allow_unreliable:
        raise ValueError(
            f"The fast fit of {model_name!r} in {paths['dir']} is marked "
            "unreliable: its posterior approximation failed its checks. Run the "
            "evidence mode for this target, or pass allow_unreliable=True to read "
            "it anyway."
        )

    return marker


def _compared_configuration(
    config: Mapping[str, Any], model_name: str
) -> dict[str, Any]:
    """Return the part of a configuration that tells the fit of a model from another.

    It is the part that the completion marker digests, without the list of
    the models and their comparison, the settings of the inference mode that
    the fit does not use, the places where the analysis writes, and whether a
    checkpoint is resumed.
    """
    compared = _completion_digest_config(_plain(config), model_name)
    compared.pop("outputs", None)
    fit = compared["fit"]
    unused = "sampler" if fit["mode"] == "fast" else "fast"

    for name in ("models", "comparison", unused):
        fit.pop(name, None)

    for name in ("filepath", "resume"):
        fit.get("sampler", {}).get("init", {}).pop(name, None)

    return compared


def _same_file(first: Any, second: Any) -> bool:
    """Return whether two paths, or two missing ones, lead to the same file."""
    if first is None or second is None:
        return first is second

    return Path(first).expanduser().resolve() == Path(second).expanduser().resolve()


def _require_fit_of_configuration(
    paths: Mapping[str, Path], model_name: str, config: Mapping[str, Any]
) -> None:
    """Stop when a saved fit was made with another configuration than ``config``.

    The configuration saved beside the fit is compared, rather than the
    digest of its completion marker, which another version of BayMorph takes
    of other entries. The image and the mask are the same when their paths
    lead to the same file, through a link or not.
    """
    from baymorph.pipeline.advisor import _differences

    remedy = (
        f"Give the configuration of the fit, which {paths['config_resolved']} "
        "records. If you changed it on purpose, or moved the project, pass "
        "allow_other_configuration=True to read the fit anyway."
    )

    try:
        saved = load_config(paths["config_resolved"])

        if saved.pop("preparation_products", None) is None:
            # An earlier version may have saved fewer entries.
            saved = resolve_config(saved)
        else:
            # A fit of the new preparation builds its likelihood section.
            saved["fit"]["likelihood"] = config["fit"]["likelihood"]

        saved = _compared_configuration(saved, model_name)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise ValueError(
            f"The configuration saved with the fit of {model_name!r} in "
            f"{paths['dir']} cannot be read ({exc}). {remedy}"
        ) from exc

    given = _compared_configuration(config, model_name)

    for name in ("image_path", "mask_path"):
        if _same_file(saved["data"].get(name), given["data"].get(name)):
            given["data"][name] = saved["data"].get(name)

    differing = _differences(saved, given, limit=6)

    if differing:
        listed = ", ".join(differing[:5]) + (" and more" if len(differing) > 5 else "")
        raise ValueError(
            f"The fit of {model_name!r} in {paths['dir']} was made with another "
            f"configuration, which differs in {listed}. {remedy}"
        )


def _read_fit_products(
    paths: Mapping[str, Path],
    model_name: str,
    *,
    fallback_noise: Callable[[], Any] | None = None,
) -> RealFitProducts:
    """Read the products of the fit of one model from its folder.

    ``fallback_noise`` gives the noise map when the folder holds none, as a
    fit of an earlier version may; without it such a folder is refused.
    """
    best_model_image = np.load(paths["dir"] / "best_model_image.npy")
    residual = np.load(paths["dir"] / "residual.npy")
    norm_residual = np.load(paths["dir"] / "norm_residual.npy")

    with open(paths["dir"] / "best_parameters.json", "r") as f:
        best_parameters = json.load(f)

    with open(paths["dir"] / "fit_summary.json", "r") as f:
        summary = json.load(f)

    posterior = None

    if paths["posterior"].exists():
        posterior = InferenceResult.load(paths["posterior"])

    noise_path = paths["dir"] / "noise.npy"

    if noise_path.exists():
        noise = np.asarray(np.load(noise_path), dtype=float)
    elif fallback_noise is not None:
        noise = np.asarray(fallback_noise(), dtype=float)
    else:
        raise ValueError(
            f"The fit of {model_name!r} in {paths['dir']} holds no noise map."
        )

    if noise.shape != best_model_image.shape:
        raise ValueError(
            "Loaded inference noise shape does not match the saved best-model image."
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
            "library versions, so it is not reused. To draw its figures again, "
            f"load it with load_real_fit_products. {advice}"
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
        # The digest has just told that the configuration is that of the fit.
        return load_real_fit_products(
            config,
            model_name,
            allow_unreliable=True,
            allow_other_configuration=True,
        )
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


def _single_model_fit_config(
    config: dict[str, Any], model_name: str, *, fit_directory: Path | None = None
) -> dict[str, Any]:
    """Return one model-specific execution configuration.

    ``fit_directory`` is the folder of the products of the model; by default
    it is read from the output tree of the configuration.
    """
    runtime = deepcopy(config)
    runtime["fit"]["models"] = [model_name]
    runtime["fit"]["comparison"] = {"enabled": False, "metric": "bayes_factor"}

    sampler = runtime["fit"]["sampler"]
    sampler_name = str(sampler.get("name", "")).strip().lower()
    init_config = dict(sampler.get("init", {}))
    sampler["init"] = init_config
    if fit_directory is None:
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
    ``fit.priors`` of the other models. A sampler checkpoint has its own list
    (:mod:`baymorph.pipeline.checkpoint_signing`).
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
    path: Path,
    *,
    model_name: str,
    config: dict[str, Any],
    products: RealFitProducts,
    preparation: Mapping[str, Any] | None = None,
    sky_field: str | None = None,
) -> None:
    """Mark a fully persisted model fit complete.

    ``preparation`` holds the identities and the manifest digests of the
    products of the new preparation that the fit read and the fingerprint of
    the factorization of its likelihood: the digest of the marker then covers
    them with the configuration, and the marker records them. ``sky_field``
    is the status of the widths of the large-scale sky field of the fit,
    recorded when given. Without them the marker is the one the fit has
    always written.
    """
    posterior = products.posterior
    evidence = None if posterior is None else posterior.evidence
    payload = {
        "schema_version": 2,
        "model": model_name,
        "config_sha256": _completion_digest(config, model_name, preparation),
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

    if preparation is not None:
        payload["preparation"] = json_compatible_metadata(dict(preparation))

    if sky_field is not None:
        payload["sky_field"] = str(sky_field)

    _write_json_atomic(path, payload)


def _completion_digest(
    config: dict[str, Any],
    model_name: str,
    preparation: Mapping[str, Any] | None = None,
) -> str:
    """Return the digest that a completion marker records.

    It digests the part of the configuration of
    :func:`_completion_digest_config` and, when the fit read the products of
    the new preparation, their identities and manifest digests and the
    fingerprint of the factorization with it.
    """
    configuration = _checkpoint_signature_value(
        _completion_digest_config(config, model_name)
    )

    if preparation is None:
        return _canonical_json_sha256(configuration)

    return _canonical_json_sha256(
        {
            "configuration": configuration,
            "preparation": _checkpoint_signature_value(dict(preparation)),
        }
    )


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
    preparation=None,
) -> str:
    """Return a strict signature of one real-fit posterior target.

    ``preparation``, the identities and the manifest digests of the products
    of the new preparation that the fit read and the fingerprint of the
    factorization of its likelihood, enters the signature when it is given;
    without it the signature is the one the fit has always made.
    """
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

    if preparation is not None:
        payload["preparation"] = _checkpoint_signature_value(dict(preparation))

    return "sha256:" + _canonical_json_sha256(payload)


_CHECKPOINT_SCHEMAS = {
    "nautilus": "baymorph_nautilus_checkpoint_target_v1",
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
    preparation=None,
):
    """Resolve and authenticate the native checkpoint of one real fit."""
    extra = {} if preparation is None else {"preparation": preparation}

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
            **extra,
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
    inputs: Mapping[str, str] | None = None,
    preparation: Mapping[str, Any] | None = None,
    on_problem: Callable[[ImageInferenceProblem], None] | None = None,
):
    """Execute one complete Bayesian fit for one morphology model.

    ``mode`` selects the inference of AD-057: ``"evidence"`` runs the nested
    sampler of ``sampler_cfg`` with its signed checkpoint, ``"fast"`` runs the
    fast backend with ``fast_cfg`` and writes no evidence. ``before_sampling``
    is called once the parameters, the problem, the signed checkpoint and the
    backend are all validated, and before the sampler starts. ``inputs``, the
    digests of :func:`_input_digests`, is recorded in the provenance of the
    result. ``preparation``, the identities of the products of the new preparation
    and the fingerprint of the factorization, enters the signature of the
    checkpoint; ``on_problem`` receives the inference problem once it is
    built.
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

    if on_problem is not None:
        on_problem(problem)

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
                **({} if preparation is None else {"preparation": preparation}),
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

    if inputs is not None:
        result.provenance["inputs"] = dict(inputs)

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
    paths: Mapping[str, Path] | None = None,
    summary_extra: Mapping[str, Any] | None = None,
    text_lines: tuple[str, ...] = (),
) -> None:
    """Save real-galaxy fit products to disk.

    ``paths`` are the paths of the products of the model, by default those of
    the output tree of the configuration; ``summary_extra`` adds sections to
    the summary in JSON and ``text_lines`` lines to the text summary, which
    are otherwise the ones the fit has always written.
    """
    if paths is None:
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
            prior_bounds,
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
        products.posterior.diagnostics["prior_bounds"] = prior_bounds(model_priors)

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

    if summary_extra is not None:
        summary.update(json_compatible_metadata(dict(summary_extra)))

    with open(paths["fit_summary"], "w") as f:
        json.dump(summary, f, indent=2)

    save_fit_summary_text(
        paths["fit_summary_text"],
        model_title=_diagnostic_title(config, model_name),
        products=products,
        likelihood_metadata=products.likelihood_metadata,
        extra_lines=text_lines,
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
    extra_lines: tuple[str, ...] = (),
) -> None:
    """Save a human-readable text summary of a fit.

    ``extra_lines`` follow the lines of the likelihood, before the fit
    statistics.
    """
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

    lines.extend(extra_lines)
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


def load_real_fit_products(
    config: str | Path | dict[str, Any],
    model_name: str,
    *,
    allow_unreliable: bool = False,
    allow_other_configuration: bool = False,
) -> RealFitProducts:
    """Load the saved fit of one model.

    Parameters
    ----------
    config : str, pathlib.Path or dict
        The configuration of the fit, a YAML file or its mapping. The fit is
        read from its output tree; the relative paths of a file in ``configs/``
        are read from its project, as the runner reads them.
    model_name : str
        The model, one of ``fit.models``.
    allow_unreliable : bool, default=False
        Whether to read a fast fit whose completion marker records the status
        ``"unreliable"``.
    allow_other_configuration : bool, default=False
        Whether to read a fit that was made with another configuration, or
        whose configuration cannot be compared with this one, or whose project
        was moved since. Compared are the entries that can change the fit of
        this model.

    Returns
    -------
    RealFitProducts
        The products of the fit.

    Raises
    ------
    ValueError
        If the fit was not completed, or is one of those that the two
        arguments allow.
    RuntimeError
        If the preparation is no longer that of this configuration, for
        example because the image changed; ``allow_other_configuration`` reads
        the fit without it.
    """
    if isinstance(config, (str, Path)):
        resolved = load_resolved_config(config)
    else:
        resolved = resolve_config(config)

    paths = pipeline_paths(resolved)["fits"][model_name]
    _finished_fit_marker(paths, model_name, allow_unreliable=allow_unreliable)

    if not allow_other_configuration:
        _require_fit_of_configuration(paths, model_name, resolved)
        # The image and the mask must still be those of the preparation.
        load_image_preparation_products(resolved)

    return _read_fit_products(
        paths,
        model_name,
        fallback_noise=lambda: load_image_preparation_products(resolved).noise,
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


def _compute_bayesian_model_comparison(
    products_by_model: Mapping[str, RealFitProducts],
) -> dict[str, Any]:
    """Compare the evidences of several models fitted to the same image.

    Every pair of models gets the difference of its log-evidences, the
    logarithm of its Bayes factor, with the two errors added in quadrature. A
    pair appears once, its models in alphabetical order, as
    ``<first>_over_<second>``. ``ranking`` lists the models from the largest
    evidence to the smallest, with the log Bayes factor of the best one over
    each and its error. A Bayes factor above ``exp(700)`` or below its inverse
    is None, and its logarithm holds it. The fits must share their inputs,
    which :func:`_require_fit_of_inputs` checks when a finished fit is reused.
    """
    evidence = {
        model_name: products.posterior.evidence
        for model_name, products in products_by_model.items()
    }
    logz = {name: estimate.logz for name, estimate in evidence.items()}
    logz_error = {name: estimate.uncertainty for name, estimate in evidence.items()}

    def error_of(first: str, second: str) -> float | None:
        errors = (logz_error[first], logz_error[second])

        return None if None in errors else math.hypot(*errors)

    pairs = list(itertools.combinations(sorted(logz), 2))
    delta = {(first, second): logz[first] - logz[second] for first, second in pairs}
    delta_error = {pair: error_of(*pair) for pair in pairs}
    ranking = sorted(logz, key=logz.get, reverse=True)
    best = ranking[0]

    return {
        "logz": logz,
        "logz_error": logz_error,
        "evidence_method": {
            name: estimate.method for name, estimate in evidence.items()
        },
        "uncertainty_kind": {
            name: estimate.uncertainty_kind for name, estimate in evidence.items()
        },
        "delta_logz": {"_minus_".join(pair): delta[pair] for pair in pairs},
        "delta_logz_error": {
            **{"_minus_".join(pair): delta_error[pair] for pair in pairs},
            "combination": (
                None
                if all(error is None for error in delta_error.values())
                else "quadrature_assuming_independent_estimates"
            ),
        },
        "log_bayes_factor": {"_over_".join(pair): delta[pair] for pair in pairs},
        "bayes_factor": {
            "_over_".join(pair): (
                math.exp(delta[pair]) if abs(delta[pair]) < 700 else None
            )
            for pair in pairs
        },
        "ranking": [
            {
                "model": name,
                "log_bayes_factor_of_best": logz[best] - logz[name],
                "log_bayes_factor_error": 0.0 if name == best else error_of(best, name),
            }
            for name in ranking
        ],
    }


_PRIOR_TYPES = {
    BetaPrior: "beta",
    LogUniformPrior: "log_uniform",
    NormalPrior: "normal",
    UniformPrior: "uniform",
}
"""The ``type`` of each prior in a configuration."""


def _prior_records(
    resolved: Mapping[str, Any], model_name: str, references: dict[str, float]
) -> dict[str, dict[str, Any]]:
    """Return the prior of every sampled parameter of a model, with its volume.

    The priors are those that the fit reads: the bounds of the centre are in
    pixels of the cutout. The volume is that of
    :attr:`baymorph.fitting.priors.Prior.volume`.
    """
    _, parameters = _build_parameter_set(
        model_name,
        prior_cfg=resolved["fit"]["priors"],
        background_cfg=resolved["fit"].get(
            "background", DEFAULT_CONFIG["fit"]["background"]
        ),
        references=references,
    )

    return {
        parameter.name: {
            "type": _PRIOR_TYPES[type(parameter.prior)],
            **dataclasses.asdict(parameter.prior),
            "volume": parameter.prior.volume,
        }
        for parameter in parameters.parameters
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
    # image, and its starting points from the components that the model
    # declares. The production factory records its model when none is given.
    if model_name is None:
        model_name = getattr(model_factory, "model_name", None)

    return ImageInferenceProblem(
        model_factory=model_factory,
        parameters=parameters,
        likelihood=likelihood,
        components=(
            get_model(str(model_name)).components
            if str(model_name) in registered_models()
            else None
        ),
        extension_domain=functools.partial(
            fast_extension_domain,
            model_name=None if model_name is None else str(model_name),
            parameter_names=tuple(parameters.names),
            image_shape=tuple(likelihood.image_shape),
        ),
    )


_object_label = object_label


_fit_diagnostic_title = fit_diagnostic_title


_diagnostic_title = diagnostic_title
