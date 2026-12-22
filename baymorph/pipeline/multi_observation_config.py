"""Configuration parsing for production multi-observation inference."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from baymorph.fitting.multi_observation import (
    MultiObservationParameterLayout,
    MultiObservationParameterSpec,
)
from baymorph.fitting.observation_covariates import wavelength_covariate
from baymorph.fitting.parameters import Parameter
from baymorph.likelihood.factory import normalize_likelihood_type
from baymorph.models import get_model
from baymorph.models.geometry import (
    parameter_periods,
    sky_parameter_names,
    sky_parameter_periods,
)
from baymorph.models.validated_domains import psf_validated_domain
from baymorph.observation.background import background_parameter_names
from baymorph.pipeline.config import (
    DEFAULT_CONFIG,
    _refuse_unknown_likelihood_entries,
    _require_psf_validated_support,
    _warn_untested_gaussian_fwhm,
    anchor_project_paths,
    load_config,
    resolve_config,
    validate_sampler_config,
)
from baymorph.pipeline.prior_config import _require_exact_keys, parse_prior_config


def resolve_multi_observation_observation_configs(
    config: Mapping[str, Any], *, base_dir: str | Path | None = None
) -> dict[str, dict[str, Any]]:
    """Load resolved single-observation configurations."""
    observations = config.get("observations")

    if not isinstance(observations, Mapping) or not observations:
        raise ValueError(
            "Multi-observation configuration requires a non-empty "
            "'observations' mapping."
        )

    root = Path(base_dir) if base_dir is not None else Path.cwd()

    fit_config = config.get("fit", {})

    if not isinstance(fit_config, Mapping):
        raise TypeError("Multi-observation fit configuration must be a mapping.")

    global_likelihood = fit_config.get("likelihood")

    if "likelihood" in fit_config and global_likelihood is None:
        raise ValueError("Multi-observation fit.likelihood cannot be null.")

    if global_likelihood is not None and not isinstance(global_likelihood, Mapping):
        raise TypeError("Multi-observation fit.likelihood must be a mapping.")

    if global_likelihood is not None:
        _joint_likelihood(global_likelihood, "Multi-observation fit.likelihood")

        if "effective_gain" in global_likelihood:
            raise ValueError(
                "Multi-observation fit.likelihood cannot define "
                "'effective_gain': BayMorph requires each observation to "
                "declare its own gain in its own fit.likelihood."
            )

        # An unknown entry of the joint block was refused only through an
        # observation that inherits it, and ignored when every observation
        # declares its own block; it is refused here, as in one image.
        _refuse_unknown_likelihood_entries(global_likelihood)

    # The joint sampler is read only when the fit builds it, after every
    # image is prepared; its envelope is validated here, by the rule of the
    # fit of one image. The fit selects Nautilus when no name is given.
    sampler_config = fit_config.get("sampler")

    if sampler_config is not None:
        if not isinstance(sampler_config, Mapping):
            raise TypeError("Multi-observation fit.sampler must be a mapping.")

        validate_sampler_config({"name": "nautilus", **sampler_config})

    background_model = multi_observation_background_model(config)

    resolved: dict[str, dict[str, Any]] = {}
    config_owners: dict[Path, str] = {}

    for observation, observation_config in observations.items():
        if not isinstance(observation, str) or not observation:
            raise ValueError("Observation names must be non-empty strings.")

        if not isinstance(observation_config, Mapping):
            raise TypeError(
                f"Observation '{observation}' configuration " "must be a mapping."
            )

        supplied_keys = set(observation_config)
        allowed_keys = {"config_path", "covariates"}

        if "config_path" not in supplied_keys or not supplied_keys.issubset(
            allowed_keys
        ):
            missing = [] if "config_path" in supplied_keys else ["config_path"]
            extra = sorted(supplied_keys.difference(allowed_keys))

            raise ValueError(
                f"Observation '{observation}' configuration keys "
                f"are invalid. Missing: {missing}. Extra: {extra}."
            )

        config_path = Path(observation_config["config_path"])

        if not config_path.is_absolute():
            config_path = root / config_path

        config_path = config_path.expanduser().resolve(strict=False)
        _claim_path(
            config_path, observation, config_owners, "child configuration paths"
        )

        raw_observation_config = anchor_project_paths(
            load_config(config_path), config_path
        )
        observation_fit = raw_observation_config.get("fit", {})

        if not isinstance(observation_fit, Mapping):
            raise TypeError(
                f"Observation '{observation}' fit configuration " "must be a mapping."
            )

        if "likelihood" in observation_fit:
            child_likelihood = observation_fit["likelihood"]
            if child_likelihood is None:
                raise ValueError(
                    f"Observation '{observation}' fit.likelihood " "cannot be null."
                )
            if not isinstance(child_likelihood, Mapping):
                raise TypeError(
                    f"Observation '{observation}' fit.likelihood " "must be a mapping."
                )
            _joint_likelihood(
                child_likelihood, f"Observation '{observation}' fit.likelihood"
            )
        elif global_likelihood is not None:
            raw_observation_config = deepcopy(raw_observation_config)
            observation_fit = dict(observation_fit)
            observation_fit["likelihood"] = deepcopy(global_likelihood)
            raw_observation_config["fit"] = observation_fit

        _require_consistent_child_background(
            observation_fit, observation=observation, background_model=background_model
        )

        item = resolve_config(raw_observation_config)

        if item["data"].get("hdu") is not None:
            raise ValueError(
                f"Observation '{observation}' declares data.hdu, which joint "
                "inference does not support yet. Its image must be "
                "the one BayMorph selects by default: the primary HDU, or "
                "the single SCI, IMAGE or image extension."
            )

        if item["data"].get("calibration"):
            raise ValueError(
                f"Observation '{observation}' declares data.calibration, which "
                "joint inference does not read yet; remove it, or fit "
                "the observation alone."
            )

        _joint_likelihood(
            item["fit"]["likelihood"],
            f"Observation '{observation}' resolved fit.likelihood",
        )

        if global_likelihood is not None:
            _require_joint_likelihood_used(
                global_likelihood, item["fit"]["likelihood"], observation=observation
            )

        resolved[observation] = item

    _unique_resources(resolved)
    return resolved


def _joint_likelihood(value, context):
    kind = value.get("type")
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError(f"{context} must explicitly define a non-empty 'type'.")
    if "noise" in value:
        raise ValueError(f"{context} cannot define 'noise'.")
    if "calibration" in value:
        raise ValueError(
            f"{context} cannot define 'calibration': BayMorph fixes the "
            "sky-correlation estimator."
        )


def _require_joint_likelihood_used(
    joint: Mapping[str, Any],
    used: Mapping[str, Any],
    *,
    observation: str,
    section: str = "fit.likelihood",
) -> None:
    """Refuse an entry of the joint likelihood that an observation does not use.

    The ``fit.likelihood`` of an observation, which declares its effective
    gain, takes the place of the joint one, so an entry of ``joint`` that
    differs from that of ``used``, the resolved block of the observation, would
    have no effect, without a word. ``section`` names the block in the message.
    """
    for name, value in joint.items():
        own = used.get(name)

        if isinstance(value, Mapping) and isinstance(own, Mapping):
            _require_joint_likelihood_used(
                value, own, observation=observation, section=f"{section}.{name}"
            )
            continue

        if section == "fit.likelihood" and name == "type":
            value = normalize_likelihood_type(value)
            own = normalize_likelihood_type(own)

        if value != own:
            found = f"is {own!r}" if name in used else "is not declared"
            raise ValueError(
                f"{section}.{name} is {value!r} in the joint configuration and "
                f"{found} in that of observation {observation!r}, whose own "
                "fit.likelihood is the one that the fit uses: the joint value "
                "would have no effect. Declare it in the configuration of the "
                "observation, or remove it from the joint configuration."
            )


def multi_observation_background_model(config: Mapping[str, Any]) -> str:
    """Return the residual-background family of one joint configuration.

    The joint ``fit.background`` section declares only the background
    model family shared by every observation. The per-observation
    background priors are declared, like every other sampled parameter,
    under ``fit.multi_observation.parameters`` with independent coupling
    (AD-031, AD-044).
    """
    fit_config = config.get("fit", {})

    if not isinstance(fit_config, Mapping):
        raise TypeError("Multi-observation fit configuration must be a mapping.")

    background = fit_config.get("background")

    if background is None:
        if "background" in fit_config:
            raise TypeError("Multi-observation fit.background must be a mapping.")

        return "constant"

    if not isinstance(background, Mapping):
        raise TypeError("Multi-observation fit.background must be a mapping.")

    unsupported = sorted(set(background).difference({"model"}))

    if unsupported:
        raise ValueError(
            "Multi-observation fit.background accepts only 'model'. "
            "Per-observation background priors belong under "
            "fit.multi_observation.parameters with independent coupling. "
            f"Unsupported entries: {unsupported}."
        )

    model = str(background.get("model", "constant")).strip().lower()

    background_parameter_names(model)

    return model


def _require_consistent_child_background(
    observation_fit: Mapping[str, Any], *, observation: str, background_model: str
) -> None:
    """Reject a child background that the joint fit would not use.

    One joint problem has one background family, declared in the joint
    ``fit.background`` section, and its background priors are declared under
    ``fit.multi_observation.parameters``. A child that declares another family,
    or a background prior that differs from the default (a resolved child
    configuration carries the defaults), is refused: the joint fit would
    ignore it silently.
    """
    background = observation_fit.get("background")

    if background is None:
        return

    if not isinstance(background, Mapping):
        raise TypeError(
            f"Observation '{observation}' fit.background must be a mapping."
        )

    child_priors = background.get("priors")

    if child_priors is not None:
        if not isinstance(child_priors, Mapping):
            raise TypeError(
                f"Observation '{observation}' fit.background.priors must be a "
                "mapping."
            )

        default_priors = DEFAULT_CONFIG["fit"]["background"]["priors"]
        ignored = sorted(
            str(name)
            for name, prior in child_priors.items()
            if not (
                isinstance(prior, Mapping)
                and dict(prior) == default_priors.get(str(name))
            )
        )

        if ignored:
            declared = ", ".join(
                f"fit.background.priors.{name}" for name in ignored
            )
            raise ValueError(
                f"Observation '{observation}' declares {declared}, which a joint "
                "fit does not read. Declare the background priors of a joint fit "
                "under fit.multi_observation.parameters, with coupling "
                "'independent' and one prior per observation."
            )

    child_model = background.get("model")

    if child_model is None:
        return

    child_model = str(child_model).strip().lower()

    if child_model != background_model:
        raise ValueError(
            f"Observation '{observation}' declares fit.background.model "
            f"{child_model!r} but the joint configuration uses "
            f"{background_model!r}. One joint problem has one background "
            "family; declare it in the joint fit.background section."
        )


def _path(value, context):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{context} must be a non-empty path.")
    return Path(value).expanduser().resolve(strict=False)


def _claim_path(path, observation, owners, resource):
    previous = owners.get(path)
    if previous is not None:
        raise ValueError(
            f"Observations must use distinct {resource}; "
            f"'{previous}' and '{observation}' both resolve to {path}."
        )
    owners[path] = observation


def _unique_resources(configs):
    images = {}
    outputs = {}

    for observation, config in configs.items():
        image = _path(
            config["data"]["image_path"], f"Observation '{observation}' data.image_path"
        )
        _claim_path(image, observation, images, "FITS image paths")

        root = _path(
            config["outputs"]["root"], f"Observation '{observation}' outputs.root"
        )
        name = str(config["object"]["name"]).strip()
        if not name:
            raise ValueError(
                f"Observation '{observation}' object.name " "must be non-empty."
            )

        namespace = (root / name).resolve(strict=False)
        _claim_path(namespace, observation, outputs, "preparation output namespaces")


def build_multi_observation_parameter_layout(
    config: Mapping[str, Any],
) -> MultiObservationParameterLayout:
    """Build the production multi-observation parameter layout."""
    observations = _observation_names(config)

    fit_config = config.get("fit")

    if not isinstance(fit_config, Mapping):
        raise ValueError("Multi-observation configuration requires a 'fit' mapping.")

    models = fit_config.get("models")

    if (
        not isinstance(models, list)
        or len(models) != 1
        or not isinstance(models[0], str)
        or not models[0]
    ):
        raise ValueError(
            "The production multi-observation workflow currently "
            "requires exactly one registered model."
        )

    model_name = models[0]

    model_definition = get_model(model_name)

    if model_definition.geometry is None:
        raise ValueError(
            f"Model {model_name!r} has no geometry contract, so the "
            "multi-observation workflow does not support it yet; fit it to "
            "one observation at a time."
        )

    multi_observation_config = _multi_observation_fit_section(fit_config)

    parameters = multi_observation_config.get("parameters")

    if not isinstance(parameters, Mapping):
        raise ValueError(
            "Fit multi-observation configuration requires " "a 'parameters' mapping."
        )

    parameter_frame = multi_observation_parameter_frame(config)

    if parameter_frame == "sky":
        morphology_names = sky_parameter_names(model_name)
    else:
        morphology_names = tuple(model_definition.parameter_names)

    periods = multi_observation_parameter_periods(model_name, parameter_frame)

    background_names = background_parameter_names(
        multi_observation_background_model(config)
    )

    parameter_names = tuple(morphology_names) + background_names

    supplied = set(parameters)
    expected = set(parameter_names)

    if supplied != expected:
        missing = sorted(expected.difference(supplied))
        extra = sorted(supplied.difference(expected))

        hint = ""

        if "sky" in supplied:
            hint = (
                " The legacy 'sky' parameter is no longer supported: "
                "declare the residual background as 'background_level' "
                "with independent coupling."
            )

        raise ValueError(
            "Multi-observation model parameters must be "
            "defined exactly. "
            f"Missing: {missing}. Extra: {extra}." + hint
        )

    specifications = []

    for name in parameter_names:
        specification = _parse_parameter_specification(
            name=name,
            config=parameters[name],
            observations=observations,
            period=periods.get(name),
        )

        if name in background_names and specification.coupling != "independent":
            raise ValueError(
                f"Residual-background parameter '{name}' must use "
                "'independent' coupling: each observation retains its own "
                "residual background."
            )

        specifications.append(specification)

    uses_wavelength_coupling = any(
        specification.coupling == "wavelength" for specification in specifications
    )

    wavelength_coordinates = None

    if uses_wavelength_coupling:
        observation_entries = config.get("observations")

        assert isinstance(observation_entries, Mapping)

        wavelength_coordinates = wavelength_covariate(observation_entries)

    return MultiObservationParameterLayout(
        observations=observations,
        specifications=specifications,
        wavelength_coordinates=wavelength_coordinates,
    )


def resolve_multi_observation_config(
    config: Mapping[str, Any], *, base_dir: str | Path | None = None
) -> tuple[dict[str, dict[str, Any]], MultiObservationParameterLayout]:
    """Resolve observation configurations and parameter coupling.

    A shared or independent prior that leaves a validated domain of the PSF
    of an observation is refused (see
    :func:`validate_multi_observation_psf_domains`).
    """
    observation_configs = resolve_multi_observation_observation_configs(
        config, base_dir=base_dir
    )

    layout = build_multi_observation_parameter_layout(config)

    validate_multi_observation_psf_domains(
        observation_configs, layout, model_name=config["fit"]["models"][0]
    )

    return (observation_configs, layout)


def validate_multi_observation_psf_domains(
    observation_configs: Mapping[str, Mapping[str, Any]],
    layout: MultiObservationParameterLayout,
    *,
    model_name: str,
) -> None:
    """Refuse joint priors that leave a validated domain of an observation's PSF.

    Under an empirical or a Gaussian PSF the axis ratio of a Sérsic-type
    component has a lower bound
    (:func:`baymorph.models.validated_domains.psf_validated_domain`). A shared
    prior states the support of a parameter in every observation, so it must
    keep the bounds of the PSF of each observation; an independent prior
    states it in one observation, and must keep the bounds of that
    observation's PSF.

    A hierarchical or wavelength-coupled parameter takes in every observation
    a value drawn from its physical prior through a Gaussian copula, so each
    value has the support of that prior, which must keep the bounds of the
    PSF of every observation, as a shared prior does.

    Parameters
    ----------
    observation_configs : mapping
        Resolved configuration of each observation, whose ``psf.type`` gives
        its PSF.
    layout : MultiObservationParameterLayout
        Parameter coupling of the joint configuration.
    model_name : str
        The model of the joint fit.

    Raises
    ------
    ValueError
        If a prior leaves such a bound. The message names the prior, the
        observation, the bound and the PSF type.
    """
    psf_types = {
        observation: str(
            (observation_config.get("psf") or {}).get(
                "type", DEFAULT_CONFIG["psf"]["type"]
            )
        )
        .strip()
        .lower()
        for observation, observation_config in observation_configs.items()
    }
    prefix = "fit.multi_observation.parameters"

    for specification in layout.specifications:
        name = specification.name

        if specification.coupling == "shared":
            assert specification.shared is not None
            checks = [
                (
                    observation,
                    specification.shared.prior,
                    f"{prefix}.{name}.prior, which observation {observation!r} "
                    "shares,",
                )
                for observation in layout.observations
            ]
        elif specification.coupling == "independent":
            assert specification.by_observation is not None
            checks = [
                (observation, parameter.prior, f"{prefix}.{name}.priors.{observation}")
                for observation, parameter in specification.by_observation.items()
            ]
        elif specification.coupling in ("hierarchical", "wavelength"):
            assert specification.physical_prior is not None
            checks = [
                (
                    observation,
                    specification.physical_prior,
                    f"{prefix}.{name}.prior, the prior of its value in "
                    f"observation {observation!r},",
                )
                for observation in layout.observations
            ]
        else:
            continue

        for observation, prior, location in checks:
            psf_type = psf_types[observation]
            bounds = psf_validated_domain(model_name, psf_type).get(name)

            if bounds is not None:
                _require_psf_validated_support(
                    prior, bounds, location=location, psf_type=psf_type
                )


def _warn_untested_gaussian_fwhms(
    observation_configs: Mapping[str, Mapping[str, Any]],
) -> None:
    """Warn for each observation whose Gaussian PSF has an untested FWHM.

    Called where a joint configuration is made and where a joint problem is
    built, once each, rather than in the checks that every joint stage runs
    again.

    Warns
    -----
    UserWarning
        For each observation whose Gaussian PSF lies outside the FWHM range
        in which its rendering is tested
        (:data:`baymorph.models.validated_domains.GAUSSIAN_PSF_TESTED_FWHM`).
    """
    for observation, observation_config in observation_configs.items():
        _warn_untested_gaussian_fwhm(
            observation_config.get("psf"),
            location=f"psf.gaussian.fwhm of observation {observation!r}",
        )


def multi_observation_parameter_frame(config: Mapping[str, Any]) -> str:
    """Return the declared multi-observation inferential parameter frame."""
    fit_config = config.get("fit")

    if not isinstance(fit_config, Mapping):
        raise ValueError("Multi-observation configuration requires a 'fit' mapping.")

    section = _multi_observation_fit_section(fit_config)

    frame = str(section.get("parameter_frame", "detector")).strip().lower()

    if frame not in {"detector", "sky"}:
        raise ValueError(
            "fit.multi_observation.parameter_frame must be " "'detector' or 'sky'."
        )

    return frame


def multi_observation_parameter_periods(
    model_name: str, parameter_frame: str
) -> dict[str, float]:
    """Return the declared periods of the joint parameters of a model.

    Parameters
    ----------
    model_name : str
        Registered model of the joint fit.
    parameter_frame : {"detector", "sky"}
        Frame of the joint parameters
        (:func:`multi_observation_parameter_frame`).

    Returns
    -------
    dict of str to float
        Period of each periodic parameter, keyed by its name in that frame:
        :func:`baymorph.models.geometry.parameter_periods` in the detector
        frame, :func:`baymorph.models.geometry.sky_parameter_periods` in the
        sky frame, where ``position_angle`` replaces ``theta`` and
        ``position_angle_<suffix>`` replaces ``theta_<suffix>``. The position
        angle of an ellipse has period pi in both frames.

    Raises
    ------
    ValueError
        If the frame is neither ``"detector"`` nor ``"sky"``, or the model
        has no geometry contract in the sky frame.
    """
    if parameter_frame == "sky":
        return sky_parameter_periods(model_name)

    if parameter_frame == "detector":
        return parameter_periods(model_name)

    raise ValueError(
        "fit.multi_observation.parameter_frame must be 'detector' or 'sky'."
    )


def multi_observation_posterior_priors(
    config: Mapping[str, Any], layout: MultiObservationParameterLayout
) -> tuple[dict[str, Mapping[str, Any]], dict[str, float]]:
    """Return the declared prior and period of each joint posterior column.

    The columns are those of the posterior that the ``joint_physical_posterior``
    method of the layout returns. A shared parameter takes its ``prior``, and
    an independent parameter ``<name>__<observation>`` its
    ``priors[<observation>]``. The value ``<name>__<observation>`` of a
    hierarchical or wavelength-coupled parameter takes its physical
    ``prior``, which is by construction the marginal prior of that value in
    every observation.

    Parameters
    ----------
    config : mapping
        Joint configuration from which ``layout`` was built.
    layout : MultiObservationParameterLayout
        Parameter layout of the joint fit.

    Returns
    -------
    priors : dict of str to mapping
        Prior configuration of each column, as declared under
        ``fit.multi_observation.parameters``. A parameter of the layout that
        the configuration does not declare gives no entry.
    periods : dict of str to float
        Declared period of each column whose parameter has one in the frame
        of the fit (:func:`multi_observation_parameter_periods`).
    """
    fit_config = config["fit"]
    parameters = _multi_observation_fit_section(fit_config)["parameters"]
    declared_periods = multi_observation_parameter_periods(
        fit_config["models"][0], multi_observation_parameter_frame(config)
    )

    priors: dict[str, Mapping[str, Any]] = {}
    periods: dict[str, float] = {}

    for specification in layout.specifications:
        name = specification.name
        declared = parameters.get(name)

        if declared is None:
            continue

        if specification.coupling == "shared":
            columns = {name: declared["prior"]}
        elif specification.coupling == "independent":
            columns = {
                layout.global_name(name, observation): declared["priors"][observation]
                for observation in layout.observations
            }
        else:
            columns = {
                layout.global_name(name, observation): declared["prior"]
                for observation in layout.observations
            }

        priors.update(columns)

        if name in declared_periods:
            periods.update(dict.fromkeys(columns, declared_periods[name]))

    return priors, periods


def _multi_observation_fit_section(fit_config: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the canonical multi-observation fit configuration."""
    section = fit_config.get("multi_observation")

    if not isinstance(section, Mapping):
        raise TypeError("Fit configuration requires a " "'multi_observation' mapping.")

    return section


def _observation_names(config: Mapping[str, Any]) -> tuple[str, ...]:
    """Return validated observation names in configuration order."""
    observations = config.get("observations")

    if not isinstance(observations, Mapping) or not observations:
        raise ValueError(
            "Multi-observation configuration requires a non-empty "
            "'observations' mapping."
        )

    names = tuple(observations)

    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Observation names must be non-empty strings.")

    return names


def _parse_parameter_specification(
    *, name: str, config: Any, observations: tuple[str, ...], period: float | None
) -> MultiObservationParameterSpec:
    """Parse one explicit parameter-coupling specification.

    ``period`` is the declared period of the parameter, or None. It is given
    to the shared parameter and to the parameter of each observation of an
    independent coupling. A hierarchical or wavelength coupling declares a
    physical prior, not a parameter, so it carries no period.
    """
    if not isinstance(config, Mapping):
        raise TypeError(f"Parameter '{name}' configuration must be a mapping.")

    coupling = str(config.get("coupling", "")).strip().lower()

    if coupling == "shared":
        _require_exact_keys(
            config, {"coupling", "prior"}, context=(f"Shared parameter " f"'{name}'")
        )

        return MultiObservationParameterSpec.shared_parameter(
            Parameter(name, prior=parse_prior_config(config["prior"]), period=period)
        )

    if coupling == "independent":
        _require_exact_keys(
            config,
            {"coupling", "priors"},
            context=(f"Independent parameter " f"'{name}'"),
        )

        priors = config["priors"]

        if not isinstance(priors, Mapping):
            raise TypeError(
                f"Independent parameter '{name}' priors " "must be a mapping."
            )

        supplied = set(priors)
        expected = set(observations)

        if supplied != expected:
            raise ValueError(
                f"Independent parameter '{name}' must define "
                "exactly the configured observations."
            )

        return MultiObservationParameterSpec.independent(
            name,
            {
                observation: Parameter(
                    name, prior=parse_prior_config(priors[observation]), period=period
                )
                for observation in observations
            },
        )

    if coupling == "hierarchical":
        _require_exact_keys(
            config,
            {"coupling", "prior"},
            context=(f"Hierarchical parameter " f"'{name}'"),
        )

        return MultiObservationParameterSpec.hierarchical(
            name, prior=parse_prior_config(config["prior"])
        )

    if coupling == "wavelength":
        _require_exact_keys(
            config,
            {"coupling", "prior"},
            context=(f"Wavelength parameter " f"'{name}'"),
        )

        return MultiObservationParameterSpec.wavelength(
            name, prior=parse_prior_config(config["prior"])
        )

    raise ValueError(
        f"Parameter '{name}' coupling must be "
        "'shared', 'independent', 'hierarchical', or "
        "'wavelength'."
    )


__all__ = [
    "build_multi_observation_parameter_layout",
    "multi_observation_background_model",
    "multi_observation_parameter_frame",
    "multi_observation_parameter_periods",
    "multi_observation_posterior_priors",
    "parse_prior_config",
    "resolve_multi_observation_config",
    "resolve_multi_observation_observation_configs",
    "validate_multi_observation_psf_domains",
]
