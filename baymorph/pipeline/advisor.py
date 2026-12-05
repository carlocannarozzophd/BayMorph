"""Evidence-aware observation inspection and configuration guidance."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from baymorph.analysis.prior_predictive import (
    FluxPriorCalibration,
    calibrate_single_sersic_flux_prior,
)
from baymorph.core.header_metadata import (
    DECLARABLE_QUANTITIES,
    IMAGE_UNIT,
    HeaderReading,
    validate_declarations,
)
from baymorph.core.image import read_image_header
from baymorph.core.mask import no_data_mask
from baymorph.core.observation import Observation, ObservationMetadata
from baymorph.models.labels import PARAMETER_KINDS
from baymorph.pipeline.calibration_bridges import (
    BridgeOutcome,
    bridged_declarations,
    consult_bridges,
)
from baymorph.pipeline.config import (
    DEFAULT_CONFIG,
    _untested_gaussian_fwhm_message,
    load_resolved_config,
    resolve_config,
    validate_fit_priors,
)
from baymorph.pipeline.config_maker import (
    _require_target_inside_image,
    make_config_from_fits,
)
from baymorph.pipeline.image_preparation import (
    load_image_preparation_products,
    prepare_real_fits_image,
    prepare_real_image_from_config,
)
from baymorph.pipeline.opening import (
    RegionRequest,
    SkyPosition,
    describe_working_region,
    file_state,
    open_observation,
    read_observation_metadata,
    validate_region,
)
from baymorph.pipeline.prior_proposals import (
    ANGULAR_RANGE_ARCSEC,
    BACKGROUND_SKY_SCALE_MULTIPLE,
    CENTRE_FWHM_MULTIPLE,
    GAIN_RATIO_TOLERANCE,
    MAGNITUDE_RANGE,
    PHYSICAL_LENGTH_MODELS,
    POINT_SOURCE_SNR,
    PSF_PEAK_SATURATION_FRACTION,
    PriorProposal,
    background_priors,
    noise_equivalent_area,
    propose_effective_gain,
    propose_model_priors,
    propose_psf_max_peak,
    propose_psf_min_peak,
)
from baymorph.pipeline.psf_candidate_screen import (
    DEFAULT_POINT_SOURCE_SCREEN,
    SIZE_SEQUENCE_V1_SHA256,
    PointSourceScreenChangeError,
    PointSourceScreenError,
    point_source_screen_rule,
    screen_stop_message,
    screen_summary,
)
from baymorph.pipeline.psf_candidates import (
    load_psf_candidate_screen,
    run_psf_candidate_selection_from_config,
)
from baymorph.pipeline.outputs import pipeline_paths
from baymorph.pipeline.psf_construction import (
    estimate_psf_core_fwhm,
    run_psf_construction_from_config,
)
from baymorph.observation.background import background_parameter_names
from baymorph.pipeline.real_fit import (
    _load_psf_from_config,
    position_on_segment,
    require_centre_within_priors,
)
from baymorph.pipeline.preparation_steps import estimate_target_geometry_from_image
from baymorph.pipeline.segmentation import select_segment_near_position
from baymorph.simulation.psf import GaussianPSF

InputFunction = Callable[[str], str]
TargetPosition = str | Mapping[str, Any] | Sequence[float] | SkyPosition | None


@dataclass(frozen=True, slots=True)
class PriorGuidance:
    """Evidence-aware guidance for one model parameter.

    Data-derived quantities may be exposed as diagnostic numerical scales.
    They never become scientific-prior information automatically.
    """

    parameter: str
    family: str
    rationale: str
    observed_scale: float | None = None
    observed_scale_source: str | None = None
    observed_scale_role: str | None = None
    use_observed_scale_for_prior: bool = False
    evidence_safe: bool | None = None


@dataclass(frozen=True, slots=True)
class ObservationInspection:
    """Non-destructive summary of one astronomical FITS observation.

    ``shape`` is the shape of the whole image. The pixel statistics, the
    background, the noise and the target measurements come from its working
    region when it was read within one (AD-053), whose bounds, in pixels of
    the whole image, are ``working_region``. ``minimum``, ``maximum`` and
    ``median`` leave out the pixels without data (AD-053), a fraction
    ``no_data_fraction`` of the pixels read. ``target_centre_x`` and
    ``target_centre_y`` are the centre of the target measured on its segment,
    in pixels of the whole image, and ``target_seed_on_source`` says whether
    the target position lies on a detected source (AD-055).
    """

    path: Path
    shape: tuple[int, int]

    finite_fraction: float
    minimum: float
    maximum: float
    median: float

    background: float
    noise_sigma: float

    pixel_scale: float | None
    seeing_fwhm: float | None
    saturation: float | None
    bunit: str | None

    target_x: float | None
    target_y: float | None

    target_flux_scale: float | None
    target_half_light_radius: float | None
    target_axis_ratio: float | None
    target_position_angle: float | None
    target_area_pixels: int | None
    seeing_fwhm_unit: str | None = None
    working_region: dict[str, int] | None = None
    region_description: str | None = None
    no_data_fraction: float = 0.0
    target_centre_x: float | None = None
    target_centre_y: float | None = None
    target_seed_on_source: bool | None = None


@dataclass(frozen=True, slots=True)
class FixedInputs:
    """Fixed inputs of the observation model, measured before any prior.

    The prepared sky scale, the cutout and the PSF enter the observation
    model as fixed inputs (AD-046, AD-047). The advisor measures them by
    preparing the image and building its PSF, and derives from them the
    priors of the centre and of the residual background, and of the fluxes
    when no zeropoint is usable (AD-049).

    Parameters
    ----------
    sky_scale : float
        Prepared sky scale, in image units.
    measured_sky_level : float
        Background level that the preparation measured and subtracted.
    cutout_shape : tuple of int
        Shape ``(rows, columns)`` of the prepared cutout.
    cutout_origin : tuple of float
        Pixel ``(x, y)`` of the whole image at which the prepared cutout
        starts, the ``xmin`` and ``ymin`` of its bounds. The fit reads the
        priors of ``x0`` and ``y0`` in pixels of the cutout.
    psf_fwhm_pixels : float
        FWHM of the PSF, in pixels.
    psf_fwhm_source : str
        How the FWHM was obtained.
    psf_noise_equivalent_area : float
        Noise-equivalent area ``1 / sum(p**2)`` of the PSF kernel that the
        fit convolves with, normalized to unit sum, in square pixels.
    stage_identity : str
        Fingerprint of the configuration sections that the preparation and
        the PSF depend on; a proposal accepts only fixed inputs measured for
        its own sections.
    run_directory : str
        Directory of the products of the preparation and of the PSF.
    target_centre : tuple of float
        Centre ``(x, y)`` of the prepared target, measured on its segment, in
        pixels of the whole image; it checks the priors of the centre and
        never sets them (AD-055).
    target_seed : tuple of float
        Target position ``(x, y)`` that the preparation used, in pixels of the
        whole image.
    seed_on_target : bool
        Whether the target position lies on the prepared target.
    psf_star_screen : dict, optional
        What the point-source screen of the PSF stars found: None for a
        Gaussian PSF, ``{"rule": "none"}`` when the stars are selected by
        shape only, otherwise the rule and the digest of its constants, the
        numbers of candidates, members and kept stars, the size of the
        stellar sequence in pixels and arcsec, its scatter, the count of its
        core and its tail probability, the rejections by reason, and the
        path of the record of the screen.
    """

    sky_scale: float
    measured_sky_level: float
    cutout_shape: tuple[int, int]
    cutout_origin: tuple[float, float]
    psf_fwhm_pixels: float
    psf_fwhm_source: str
    psf_noise_equivalent_area: float
    stage_identity: str
    run_directory: str
    target_centre: tuple[float, float]
    target_seed: tuple[float, float]
    seed_on_target: bool
    psf_star_screen: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable description of the fixed inputs."""
        return {
            "sky_scale": float(self.sky_scale),
            "measured_sky_level": float(self.measured_sky_level),
            "cutout_shape": [int(value) for value in self.cutout_shape],
            "cutout_origin": [float(value) for value in self.cutout_origin],
            "psf_fwhm_pixels": float(self.psf_fwhm_pixels),
            "psf_fwhm_source": self.psf_fwhm_source,
            "psf_noise_equivalent_area": float(self.psf_noise_equivalent_area),
            "stage_identity": self.stage_identity,
            "run_directory": self.run_directory,
            "target_centre": [float(value) for value in self.target_centre],
            "target_seed": [float(value) for value in self.target_seed],
            "seed_on_target": bool(self.seed_on_target),
            "psf_star_screen": deepcopy(self.psf_star_screen),
        }


@dataclass(frozen=True, slots=True)
class _SettledCalibration:
    """The calibration that every reading of the advisor uses.

    ``declarations`` are those of the user completed by the calibration
    services, ``sources`` gives for each ``"user"`` or the name of the
    service, and ``key`` the state they were settled for.
    """

    key: tuple[Any, ...]
    declarations: dict[str, Any]
    sources: dict[str, str]
    outcomes: tuple[BridgeOutcome, ...]

    def origin(self, name: str) -> str | None:
        """Return the title of the service that gave a quantity, or None."""
        source = self.sources.get(name)

        return next(
            (outcome.title for outcome in self.outcomes if outcome.name == source), None
        )


_STAGE_SECTIONS = ("object", "data", "preparation", "psf", "outputs")
"""Configuration sections that the preparation and the PSF depend on."""

_NON_STAGE_OPTIONS = ("likelihood", "background", "sampler")
"""Options of the configuration maker that leave the stages unchanged."""


def _stage_identity(resolved: Mapping[str, Any]) -> str:
    """Return the fingerprint of the sections the stages depend on."""
    sections = {name: resolved.get(name) for name in _STAGE_SECTIONS}
    text = json.dumps(sections, sort_keys=True, default=str)

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _baymorph_version() -> str:
    """Return the installed BayMorph version."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("baymorph")
    except PackageNotFoundError:
        from baymorph import __version__

        return __version__


PRIOR_WIDTH_WARNING_DEX = 6.0


def _numeric_prior_bound(value: Any) -> float | None:
    """Resolve numeric and supported symbolic prior bounds."""
    if isinstance(value, (int, float, np.integer, np.floating)):
        result = float(value)

        return result if np.isfinite(result) else None

    symbolic = {
        "-pi": -np.pi,
        "-pi/2": -0.5 * np.pi,
        "0": 0.0,
        "pi/2": 0.5 * np.pi,
        "pi": np.pi,
    }

    return symbolic.get(str(value).strip().lower().replace(" ", ""))


def _prior_volume_position(
    prior: Mapping[str, Any], observed_scale: float | None
) -> float | None:
    """Return an observed scale's position in the declared prior measure."""
    if observed_scale is None:
        return None

    value = float(observed_scale)

    lower = _numeric_prior_bound(prior.get("lower"))
    upper = _numeric_prior_bound(prior.get("upper"))

    if lower is None or upper is None or not np.isfinite(value) or not lower < upper:
        return None

    prior_type = str(prior.get("type", "uniform")).strip().lower()

    if prior_type == "log_uniform":
        if value <= 0.0 or lower <= 0.0:
            return None

        return float(np.log(value / lower) / np.log(upper / lower))

    if prior_type == "uniform":
        return float((value - lower) / (upper - lower))

    return None


def _flux_prior_requires_review(
    prior: Mapping[str, Any],
    observed_scale: float | None,
    *,
    edge_fraction: float = 0.05,
) -> bool:
    """Return whether a flux diagnostic lies near or outside a prior edge."""
    position = _prior_volume_position(prior, observed_scale)

    if position is None:
        return False

    return bool(position <= edge_fraction or position >= (1.0 - edge_fraction))


def _declared_flux_prior_warning(
    prior: Mapping[str, Any],
    flux_text: str,
    position: float,
    *,
    owner: str = "",
) -> str:
    """Say where the measured target flux falls in a declared flux prior.

    ``position`` is the value of :func:`_prior_volume_position`, the prior
    probability below the measured flux; ``owner`` names the model when the
    proposal holds several. The measured flux is a diagnostic of the fitted
    image: it is compared with the prior, never used to change it.
    """
    declared = f"the flux prior declared{owner}, {_format_prior(prior)}"

    if position < 0.0:
        where = f"below the lower bound of {declared}"
    elif position > 1.0:
        where = f"above the upper bound of {declared}"
    elif position <= 0.5:
        where = (
            f"near the lower edge of {declared}: the prior puts "
            f"{100.0 * position:.3g} percent of its probability below it"
        )
    else:
        where = (
            f"near the upper edge of {declared}: the prior puts "
            f"{100.0 * (1.0 - position):.3g} percent of its probability above it"
        )

    return (
        f"The observed target flux diagnostic, {flux_text}, lies {where}. "
        "The prior was kept as declared, and writing is not blocked; review "
        "the posterior boundary diagnostics before interpreting the posterior "
        "or any evidence comparison."
    )


_OBSERVED_SCALE_NOTES = {
    "flux": (
        "The positive flux of the segmented target is a diagnostic scale, "
        "not a prior bound."
    ),
    "re": (
        "The half-light radius of the segmented target is a diagnostic "
        "scale, not a prior bound."
    ),
    "q": "The image-moment estimate of the axis ratio is diagnostic only.",
    "theta": ("The image-moment estimate of the position angle is diagnostic only."),
}
"""Meaning of the scale measured on the target, for each parameter that
describes the whole target."""


def _guidance_rule(name: str, kind: str, *, one_component: bool) -> tuple[str, str]:
    """Return the prior family of a parameter and the rule that proposes it."""
    if kind == "flux":
        return "log_uniform", (
            "A flux is a positive scale. The advisor proposes magnitudes "
            f"{MAGNITUDE_RANGE[0]:g} to {MAGNITUDE_RANGE[1]:g} through the "
            "zeropoint, read, declared or given by a calibration service, "
            "log-uniform in flux; without a "
            "usable zeropoint, from the flux of a point source at "
            f"signal-to-noise {POINT_SOURCE_SNR:g} on the prepared sky to "
            f"{MAGNITUDE_RANGE[1] - MAGNITUDE_RANGE[0]:g} magnitudes above it."
        )

    if kind == "length":
        smallest, largest = ANGULAR_RANGE_ARCSEC

        if one_component:
            return "positive_scale", (
                "A length is a positive scale. The advisor proposes "
                f"{smallest:g} to {largest:g} arcsec through the pixel scale, "
                "log-uniform in pixels, within the validated rendering domain."
            )

        return "positive_scale", (
            "A length is a positive scale. Its reference range tells the "
            "components of the model apart, and the advisor clips it to "
            f"{smallest:g} to {largest:g} arcsec through the pixel scale."
        )

    if kind == "position":
        return "uniform_relative_to_target", (
            f"The centre lies within {CENTRE_FWHM_MULTIPLE:g} times the FWHM "
            "of the PSF of the confirmed target position."
        )

    if kind == "angle":
        if name.startswith("theta"):
            return "uniform_axial", (
                "A position angle is axial: theta == theta + pi. The advisor "
                "keeps the reference prior, the complete axial domain, "
                "rather than bounds read from the image."
            )

        return "uniform_periodic", (
            "A phase is periodic. The advisor keeps the reference prior, "
            "one complete period."
        )

    if name == "q" or name.startswith("q_"):
        return "bounded_0_1", (
            "An axis ratio has physical support 0 < q <= 1. The advisor "
            "keeps the reference prior of BayMorph."
        )

    if name == "c0":
        return "bounded", (
            "A dimensionless shape parameter. The advisor keeps the reference "
            "prior of BayMorph and raises its lower bound, when needed, to the "
            "lowest c0 for which the rendering is validated over the prior of "
            "q; do not derive its bounds from a preliminary fit to the same "
            "image."
        )

    return "bounded", (
        "A dimensionless shape parameter. The advisor keeps the reference "
        "prior of BayMorph; do not derive its bounds from a preliminary fit "
        "to the same image."
    )


def _settle_psf_max_peak(
    reading: HeaderReading, config_options: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None]:
    """Settle the ceiling on the peak of the PSF stars in ``config_options``.

    The ceiling selects the stars of an empirical PSF, so the measurement of
    the fixed inputs and the proposal settle it in the same way before the
    stages run: the value the user declares, else half the saturation level
    when the header gives it in the units of the image or it is declared in
    ``data.calibration``, else the BayMorph default.

    Returns
    -------
    tuple
        The provenance record of the ceiling, or None for a Gaussian PSF,
        and a warning when the BayMorph default applies, or None.
    """
    psf_type = str(config_options.get("psf_type", "empirical")).strip().lower()

    if psf_type != "empirical":
        return None, None

    if config_options.get("psf_max_peak") is not None:
        return {
            "value": float(config_options["psf_max_peak"]),
            "source": "user",
            "detail": "declared by the user",
        }, None

    peak, peak_detail = propose_psf_max_peak(reading)

    if peak is not None:
        config_options["psf_max_peak"] = peak
        source = (
            "declaration" if reading["saturation"].status == "declared" else "header"
        )

        return {"value": peak, "source": source, "detail": peak_detail}, None

    return {"value": None, "source": "default", "detail": peak_detail}, (
        "No empirical-PSF candidate peak ceiling was declared, and the "
        f"header gives none ({peak_detail}). BayMorph will use its default "
        "max_peak, which is not checked against the detector saturation "
        "level or the image units. Declare psf_max_peak=... in "
        "science-image units."
    )


def _settle_psf_min_peak(
    noise_sigma: float, config_options: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None]:
    """Settle the floor on the peak of the PSF stars in ``config_options``.

    The floor is the value the user declares, else the peak signal-to-noise
    that the PSF construction demands of every star times the noise sigma of
    the image, measured where the stars are searched, else the BayMorph
    default. The default is a number in image units, which keeps or rejects
    the stars of an image according to its units: on an HST image in
    electrons per second it rejects nearly every star that is not saturated.

    Returns
    -------
    tuple
        The provenance record of the floor, or None for a Gaussian PSF, and
        a warning when the BayMorph default applies, or None.
    """
    psf_type = str(config_options.get("psf_type", "empirical")).strip().lower()

    if psf_type != "empirical":
        return None, None

    if config_options.get("psf_min_peak") is not None:
        return {
            "value": float(config_options["psf_min_peak"]),
            "source": "user",
            "detail": "declared by the user",
        }, None

    peak, detail = propose_psf_min_peak(noise_sigma)

    if peak is not None:
        config_options["psf_min_peak"] = peak

        return {"value": peak, "source": "image", "detail": detail}, None

    return {"value": None, "source": "default", "detail": detail}, (
        f"No floor on the peak of the PSF stars was declared or proposed "
        f"({detail}). BayMorph will use its default min_peak, which is not "
        "checked against the noise or the units of the image. Declare "
        "psf_min_peak=... in science-image units."
    )


ADVISOR_SCREEN_REMEDY_TERMS = MappingProxyType(
    {
        "larger": "a larger working region, region='whole' or "
        "region={'size': <arcsec>},",
        "smaller": "a smaller working region about the target, "
        "region={'size': <arcsec>},",
        "fallback": (
            "use psf_type='gaussian' with gaussian_fwhm_pixels=..., or "
            "psf_point_source_screen='none', which the proposal records as your "
            "decision, with a warning that galaxies, cosmic rays and hot pixels "
            "can enter the PSF"
        ),
    }
)
"""Remedies of a stop of the PSF-star screen in the options of the advisor."""

PSF_SCREEN_NONE_WARNING = (
    "The stars of the empirical PSF are selected by shape only "
    "(psf_point_source_screen='none', declared by the user): galaxies, cosmic "
    "rays and hot pixels can enter the PSF, and the check of its centroid "
    "does not detect them."
)


def _settle_psf_point_source_screen(
    config_options: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Settle the point-source screen of the PSF stars in ``config_options``.

    The screen selects the stars of an empirical PSF, so the measurement of
    the fixed inputs and the proposal settle it in the same way before the
    stages run: the rule the user declares, recorded with a warning when it
    is ``"none"``, else the BayMorph screen, which the advisor writes. The
    advisor never declares ``"none"`` itself.

    Returns
    -------
    tuple
        The provenance record of the screen, or None for a Gaussian PSF,
        and a warning when the user declares ``"none"``, or None.
    """
    psf_type = str(config_options.get("psf_type", "empirical")).strip().lower()

    if psf_type != "empirical":
        return None, None

    declared = config_options.get("psf_point_source_screen")

    if declared is not None:
        return (
            {"value": declared, "source": "user", "detail": "declared by the user"},
            PSF_SCREEN_NONE_WARNING if declared == "none" else None,
        )

    config_options["psf_point_source_screen"] = DEFAULT_POINT_SOURCE_SCREEN

    return {
        "value": DEFAULT_POINT_SOURCE_SCREEN,
        "source": "advisor",
        "detail": (
            "BayMorph screen of the PSF stars: the stellar sequence of their sizes"
        ),
    }, None


def _chosen_models(
    model_name: str | None,
    models: Sequence[str] | None,
    model_priors: Mapping[str, Any] | None,
) -> tuple[list[str], dict[str, dict[str, dict[str, Any]]]]:
    """Return the chosen models and the priors declared for each.

    ``model_name`` chooses one model, whose ``model_priors`` map parameters to
    priors; ``models`` chooses one or more, whose ``model_priors`` map each
    model to such a mapping. Without either, the model is ``single_sersic``.
    """
    if model_name is not None and models is not None:
        raise ValueError("Supply model_name or models, not both.")

    if models is None:
        chosen = [str("single_sersic" if model_name is None else model_name).strip()]
        keyed = {chosen[0]: model_priors or {}}
    else:
        if isinstance(models, str) or not isinstance(models, Sequence):
            raise TypeError(
                "models must be a sequence of model names, such as "
                "['single_sersic', 'bulge_disk']."
            )

        chosen = [str(name).strip() for name in models]

        if not chosen:
            raise ValueError("models must name at least one model.")

        duplicates = sorted({name for name in chosen if chosen.count(name) > 1})

        if duplicates:
            raise ValueError(f"models names {duplicates} more than once.")

        keyed = dict(model_priors or {})
        foreign = sorted(str(name) for name in set(keyed) - set(chosen))

        if foreign:
            raise ValueError(
                "With models=..., model_priors maps each chosen model to "
                f"its priors; {foreign} are not among the chosen models "
                f"{chosen}."
            )

    declared: dict[str, dict[str, dict[str, Any]]] = {}

    for name in chosen:
        if name not in PARAMETER_KINDS:
            raise ValueError(f"Unknown model: {name}")

        priors = keyed.get(name) or {}

        if not isinstance(priors, Mapping):
            raise TypeError(
                f"The declared priors of {name!r} must map parameters to " "priors."
            )

        unknown = sorted(set(map(str, priors)) - set(PARAMETER_KINDS[name]))

        if unknown:
            raise ValueError(f"Model {name!r} has no parameters {unknown}.")

        declared[name] = {
            str(parameter): dict(prior) for parameter, prior in priors.items()
        }

    return chosen, declared


def _undecided_parameters(
    decided: Mapping[str, Mapping[str, Any]], kind: str
) -> list[str]:
    """Return the parameters of one kind that have no decided prior.

    ``decided`` maps each chosen model to its decided priors. The names are
    qualified by their model, as ``model.parameter``, when several models are
    chosen.
    """
    several = len(decided) > 1

    return [
        f"{model}.{parameter}" if several else parameter
        for model, priors in decided.items()
        for parameter, parameter_kind in PARAMETER_KINDS[model].items()
        if parameter_kind == kind and parameter not in priors
    ]


@dataclass(frozen=True, slots=True)
class ObservationConfigProposal:
    """Human-reviewable proposal for one observed-image configuration.

    Creating a proposal never writes a file. The user must call
    :meth:`write` with ``accept=True`` after reviewing the chosen models,
    the priors with their sources, and the warnings. A proposal of the
    advisor carries the provenance of every proposed value, which
    :meth:`write` records in a JSON report beside the YAML, outside every
    checkpoint signature (AD-049).

    ``starting_model`` is the first of the chosen models, and ``models``
    holds all of them in the order of ``fit.models``; it is empty for a
    proposal built by hand, which then has the starting model only.

    ``requires_flux_review`` blocks :meth:`write`: the flux measured on the
    target lies outside, or within the first or last 5 percent of the prior
    probability of, a flux prior the advisor proposed.
    ``declared_flux_prior_reported`` says that the same comparison fired for
    a flux prior the user declared: the warnings say where the measured flux
    falls in it, the prior is kept as declared, and the write is not blocked.
    """

    config: dict[str, Any]
    output_path: Path
    starting_model: str
    flux_prior: dict[str, Any] | None
    flux_prior_source: str
    requires_flux_review: bool
    warnings: tuple[str, ...] = ()
    provenance: dict[str, Any] | None = None
    models: tuple[str, ...] = ()
    declared_flux_prior_reported: bool = False

    @property
    def chosen_models(self) -> tuple[str, ...]:
        """Return the chosen models, in the order of ``fit.models``."""
        return self.models or (self.starting_model,)

    @property
    def report_path(self) -> Path:
        """Return the path of the provenance report beside the YAML."""
        return self.output_path.with_name(f"{self.output_path.stem}.advisor.json")

    def summary(self) -> str:
        """Return a concise proposal summary for human review."""
        target = self.config["data"]["target_position"]
        sampler_name = (
            str(
                self.config.get("fit", {})
                .get("sampler", {})
                .get("name", "not specified")
            )
            .strip()
            .lower()
        )
        sampler_scope = f"Selected sampler: {sampler_name}."
        comparison_scope = (
            "A preferred model can be established only through "
            "appropriate evidence-producing fits and diagnostics."
        )

        if isinstance(target, Mapping):
            target_text = f"X={float(target['x']):.3f}, " f"Y={float(target['y']):.3f}"
        else:
            target_text = str(target)

        chosen = self.chosen_models
        several = len(chosen) > 1

        lines = [
            "BayMorph Configuration Proposal",
            "",
            f"Output YAML: {self.output_path}",
            (f"FITS: {self.config['data']['image_path']}"),
            f"Confirmed target: {target_text}",
            (
                f"User-selected models: {', '.join(chosen)}"
                if several
                else f"User-selected starting model: {self.starting_model}"
            ),
            (f"Flux prior source: {self.flux_prior_source}"),
        ]

        if self.flux_prior is not None:
            lines.append("Flux prior: " + _format_prior(self.flux_prior))

        if self.requires_flux_review:
            review = "REQUIRED"
        elif self.declared_flux_prior_reported:
            review = "reported for a declared prior, kept as declared (see WARNINGS)"
        else:
            review = "clear"

        lines.extend(["Flux coverage review: " + review, sampler_scope])

        if self.provenance is not None:
            lines.extend(_provenance_summary(self.provenance))

        lines.extend(
            [
                "",
                "MODEL-SCREENING SCOPE",
                (
                    "The models are a user decision, not a pre-fit Bayesian "
                    "model preference. Each model is fitted separately and "
                    "has its own evidence."
                    if several
                    else "The starting model is a user decision, not a "
                    "pre-fit Bayesian model preference."
                ),
                comparison_scope,
            ]
        )

        if self.warnings:
            lines.extend(["", "WARNINGS"])
            lines.extend(f"- {warning}" for warning in self.warnings)

        lines.extend(["", "No file has been written."])

        if self.requires_flux_review:
            lines.extend(
                [
                    (
                        "Writing is blocked until a reviewed scientific "
                        "flux prior is supplied."
                    ),
                    ("Build a new proposal with flux_prior=... " "before writing."),
                ]
            )
        else:
            lines.append("Write only after review with proposal.write(accept=True).")

        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Return a readable notebook representation."""
        from html import escape

        return "<pre>" + escape(self.summary()) + "</pre>"

    def write(self, *, accept: bool = False, overwrite: bool = False) -> Path:
        """Write the proposed YAML after explicit user acceptance.

        Parameters
        ----------
        accept : bool, default=False
            Must be True to confirm that the proposal has been reviewed.
        overwrite : bool, default=False
            Whether an existing file at the destination may be replaced.
            Replacing a configuration does not update products already
            created from the previous one.

        Returns
        -------
        pathlib.Path
            Resolved path of the written YAML.

        Notes
        -----
        Writing the same proposal again is accepted and changes nothing, so a
        notebook can be re-executed. A report that differs only in when a
        calibration service was asked, in the verbatim text of the error a
        failed request met, or in whether the advisor was online, belongs to
        the same proposal and is kept as it is; another reason of failure,
        or another answer, makes another proposal. A destination whose
        content differs otherwise is never replaced without
        ``overwrite=True``, and the refusal names the keys that differ. When
        the proposal carries its provenance, the JSON report
        :attr:`report_path` is written with the YAML, and both destinations
        are checked before either is written.
        """
        if accept is not True:
            raise ValueError("Writing a configuration proposal requires accept=True.")

        if self.requires_flux_review:
            raise ValueError(
                "Writing is blocked because the proposed flux prior "
                "requires review. Build a new proposal with an explicit "
                "scientifically justified flux_prior."
            )

        import yaml

        destination = self.output_path.expanduser()

        documents = [
            (
                destination,
                yaml.safe_dump(self.config, sort_keys=False),
                "Configuration",
                _parsed_yaml,
            )
        ]

        if self.provenance is not None:
            documents.append(
                (
                    self.report_path.expanduser(),
                    json.dumps(self.provenance, indent=2) + "\n",
                    "Provenance report",
                    _comparable_report,
                )
            )

        pending: list[tuple[Path, str]] = []

        for path, text, label, comparable in documents:
            if not path.exists():
                pending.append((path, text))
                continue

            existing = path.read_text(encoding="utf-8")

            if existing == text:
                continue

            old, new = comparable(existing), comparable(text)

            if comparable is _comparable_report and old is not None and old == new:
                continue

            if overwrite is not True:
                keys = [] if old is None else _differences(old, new)
                where = f" at {', '.join(keys)}" if keys else ""

                raise FileExistsError(
                    f"{label} already exists and differs{where}: {path}. "
                    "Choose a new output path, or pass overwrite=True only if "
                    "replacing it is intended; products already created from "
                    "it are not updated."
                )

            pending.append((path, text))

        for path, text in pending:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

        return destination.resolve()


class ObservationAdvisor:
    """Inspect a FITS observation and guide BayMorph configuration.

    Image-derived quantities are diagnostic estimates and numerical scales.
    They are never inserted automatically into scientific priors.

    Configuration generation always delegates to
    :func:`make_config_from_fits`.

    Parameters
    ----------
    fits_path : str or pathlib.Path
        Two-dimensional FITS image.
    target_position : mapping, sequence, {"center"}, or None
        Optional initial target-identification seed: ``(x, y)`` or
        ``{"x": ..., "y": ...}`` in pixels of the whole image, ``"center"``,
        or ``{"ra": ..., "dec": ...}`` on the sky (ICRS), in degrees or as
        texts with their units, which the advisor converts to pixels through
        the celestial WCS of the header (:class:`SkyPosition`). A position
        in pixels outside the image is refused when the advisor is created.
    hdu : int or str, optional
        Index or ``EXTNAME`` of the HDU that holds the image, written to
        ``data.hdu`` of the proposed configuration.
    calibration : mapping, optional
        Calibration quantities declared where the header does not give them,
        or gives them wrongly (AD-053). Every reading of the advisor uses
        them, and the proposed configuration carries them in
        ``data.calibration``.
    online : bool, default=True
        Whether the advisor may ask a calibration service for a quantity
        that neither ``calibration`` nor the header gives usably, such as
        the ACS Zeropoint Calculator of STScI for the zeropoint of a
        drizzled ACS image (AD-054). The answer joins the declarations, with
        the service as its source; the advisor asks at most once per image
        and calibration, and never while it selects the target. Offline, it
        asks nothing and records the request it would have sent.
    region : None, "whole" or mapping, optional
        Working region of the image (AD-053), written to ``data.region`` of
        the proposed configuration: by default the whole image when no side
        exceeds 4096 pixels, otherwise a square of 4096 pixels about the
        target, or about the centre of the image while no target is set;
        ``"whole"`` for the whole image; ``{"size": side}`` for a square of
        ``side`` arcsec. The inspection reads only the region; the
        interactive selection of the target always shows the whole image.
    """

    def __init__(
        self,
        fits_path: str | Path,
        *,
        target_position: TargetPosition = None,
        hdu: int | str | None = None,
        calibration: Mapping[str, Any] | None = None,
        online: bool = True,
        region: str | Mapping[str, Any] | None = None,
    ) -> None:
        self.fits_path = Path(fits_path)

        if not self.fits_path.exists():
            raise FileNotFoundError(f"FITS file not found: {self.fits_path}")

        if not isinstance(online, bool):
            raise TypeError("online must be True or False.")

        self.target_position = _sky_or_given(target_position)
        self.hdu = hdu
        self._require_pixel_target_inside_image()
        self.calibration = validate_declarations(calibration)
        self.online = online
        self.region = validate_region(region)
        self._inspection: ObservationInspection | None = None
        self._settled: _SettledCalibration | None = None

    def _require_pixel_target_inside_image(self) -> None:
        """Refuse a target given in pixels that lies outside the image.

        The rule is that of the configuration maker, applied when the
        advisor is created, before the image is inspected or prepared. A
        target on the sky is refused outside the image when it is converted
        to pixels.
        """
        target = self.target_position

        if target is None or isinstance(target, (str, SkyPosition)):
            return

        metadata = read_observation_metadata(self.fits_path, hdu=self.hdu)
        x, y = self._resolve_target(metadata)
        _require_target_inside_image(
            {"x": x, "y": y},
            width=int(metadata.width),
            height=int(metadata.height),
        )

    @classmethod
    def from_project(
        cls,
        fits_path: str | Path,
        *,
        start: str | Path | None = None,
        target_position: TargetPosition = None,
        hdu: int | str | None = None,
        calibration: Mapping[str, Any] | None = None,
        online: bool = True,
        region: str | Mapping[str, Any] | None = None,
    ) -> ObservationAdvisor:
        """Create an Advisor using paths relative to a BayMorph project.

        Relative FITS paths are searched for from ``start`` toward its parent
        directories. The discovered project root is retained so that relative
        configuration destinations are written outside the notebook
        directory.

        Absolute FITS paths are also accepted. In that case BayMorph searches
        upward from ``start`` for a project containing both ``notebooks`` and
        ``configs`` directories.

        Parameters
        ----------
        fits_path : str or pathlib.Path
            Relative project path or absolute path to a two-dimensional FITS
            image.
        start : str or pathlib.Path, optional
            Directory from which to begin project discovery. The current
            working directory is used by default.
        target_position : mapping, sequence, {"center"}, or None
            Optional initial target-identification seed, in pixels or on the
            sky; see :class:`ObservationAdvisor`.
        hdu : int or str, optional
            Index or ``EXTNAME`` of the HDU that holds the image, written to
            ``data.hdu`` of the proposed configuration. By default BayMorph
            selects it as :meth:`ImageData.from_fits` describes.
        calibration : mapping, optional
            Calibration quantities declared in ``data.calibration``; see
            :class:`ObservationAdvisor`.
        online : bool, default=True
            Whether the advisor may ask a calibration service; see
            :class:`ObservationAdvisor`.
        region : None, "whole" or mapping, optional
            Working region of the image; see :class:`ObservationAdvisor`.

        Returns
        -------
        ObservationAdvisor
            Project-aware Advisor.
        """
        supplied_path = Path(fits_path).expanduser()
        search_start = (
            Path.cwd() if start is None else Path(start).expanduser()
        ).resolve()

        search_directories = (search_start, *search_start.parents)

        if supplied_path.is_absolute():
            resolved_fits_path = supplied_path.resolve()

            if not resolved_fits_path.is_file():
                raise FileNotFoundError(f"FITS file not found: {resolved_fits_path}")

            project_root = next(
                (
                    directory
                    for directory in search_directories
                    if (directory / "notebooks").is_dir()
                    and (directory / "configs").is_dir()
                ),
                None,
            )
        else:
            project_root = None
            resolved_fits_path = None

            for directory in search_directories:
                candidate = (directory / supplied_path).resolve()

                if candidate.is_file():
                    project_root = directory
                    resolved_fits_path = candidate
                    break

            if resolved_fits_path is None:
                raise FileNotFoundError(
                    "Could not find FITS image "
                    f"{str(supplied_path)!r} from {search_start} "
                    "or any parent directory."
                )

        advisor = cls(
            resolved_fits_path,
            target_position=target_position,
            hdu=hdu,
            calibration=calibration,
            online=online,
            region=region,
        )
        advisor.project_root = project_root

        return advisor

    def set_target_position(self, x: float, y: float) -> tuple[float, float]:
        """Set an explicit zero-based target position inside the FITS image.

        Parameters
        ----------
        x, y : float
            BayMorph pixel coordinates. ``x`` is the NumPy column coordinate
            and ``y`` is the NumPy row coordinate.

        Returns
        -------
        tuple of float
            Validated ``(x, y)`` target position.
        """
        metadata = read_observation_metadata(self.fits_path, hdu=self.hdu)

        x = float(x)
        y = float(y)

        if not np.all(np.isfinite([x, y])):
            raise ValueError("Target coordinates must be finite.")

        # The extent of every target in pixels: the centre of the first pixel
        # is (0, 0), so the image covers x from -0.5 to its width minus 0.5.
        _require_target_inside_image(
            {"x": x, "y": y},
            width=int(metadata.width),
            height=int(metadata.height),
        )

        position = (x, y)

        self.target_position = position
        self._inspection = None

        return position

    def clear_target_position(self) -> None:
        """Clear the target position and any cached target inspection."""
        self.target_position = None
        self._inspection = None

    def select_target(
        self,
        *,
        initial_position: tuple[float, float] | None = None,
        title: str = "Select the target center",
        max_preview_size: int = 1000,
    ):
        """Return an interactive notebook selector for the target center.

        The selector displays the original FITS image using Plotly. Clicking
        the image or editing the numerical fields moves a candidate crosshair.
        The candidate becomes the Advisor target only after the user presses
        ``Confirm center``.

        Opening a selector places the Advisor target in a pending state. This
        prevents a previous or geometric-center candidate from being used
        silently after the interactive selection has begun.

        Parameters
        ----------
        initial_position : tuple of float, optional
            Initial unconfirmed candidate. If omitted, the existing Advisor
            target is used when available; otherwise the geometric image
            center is shown.
        title : str, default="Select the target center"
            Interactive figure title.
        max_preview_size : int, default=1000
            Maximum preview dimension. Larger images are sampled for display
            while retaining coordinates in the original FITS pixel frame.

        Returns
        -------
        baymorph.plotting.target_selector.TargetSelector
            Interactive selector whose ``value`` remains None until explicit
            confirmation.
        """
        from baymorph.plotting.target_selector import TargetSelector

        observation = self._open_pixels()
        data = np.asarray(observation.image.data, dtype=float)

        if data.ndim != 2:
            raise ValueError(
                "Interactive target selection requires a two-dimensional FITS image."
            )

        if initial_position is None and self.target_position is not None:
            target_x, target_y = self._resolve_target(observation.metadata)

            if target_x is not None and target_y is not None:
                initial_position = (float(target_x), float(target_y))

        def confirm_target(position: tuple[float, float]) -> None:
            self.set_target_position(*position)

        self.clear_target_position()

        selector = TargetSelector(
            data,
            initial_position=initial_position,
            title=title,
            max_preview_size=max_preview_size,
            on_confirm=confirm_target,
            on_invalidate=self.clear_target_position,
        )

        self._target_selector = selector

        return selector

    def header_report(self) -> str:
        """Return the table of the quantities read from the FITS header.

        Each row gives a quantity, its value, its unit, its status and the
        keyword and convention it was read from (AD-049). A quantity whose
        status is ``ambiguous`` or ``conflicting`` shows its raw value and
        is never used without a declaration of the user; a quantity that
        the header does not hold is left out. A quantity declared through
        ``calibration`` shows the status ``declared`` and the source
        ``data.calibration`` (AD-053), and so does a quantity that a
        calibration service gave, whose note names the service; a last
        section states what each service that serves the image was asked
        and answered, or why it was not asked (AD-054). Only the header is
        read, never the pixels, so the report of an uncompressed mosaic of
        several gigabytes costs about the same as the report of a small
        stamp; a mosaic compressed as a whole, such as a ``.gz``, is
        decompressed to read its header.

        Returns
        -------
        str
            The report, ready to print.
        """
        hdu_text = "selected by BayMorph" if self.hdu is None else repr(self.hdu)
        lines = [
            "BayMorph Header Reading",
            "",
            f"FITS: {self.fits_path}",
            f"HDU: {hdu_text}",
            "",
            self._header_reading().report(),
        ]
        outcomes = self._settle_calibration().outcomes

        if outcomes:
            lines.extend(["", "Calibration services"])
            lines.extend(
                f"- {_format_bridge(outcome.as_dict())}" for outcome in outcomes
            )

        return "\n".join(lines)

    def inspect(self) -> ObservationInspection:
        """Inspect metadata, image scales, and optional target morphology."""
        observation = self._open()

        data = np.asarray(observation.image.data, dtype=float)

        if data.ndim != 2:
            raise ValueError(
                "ObservationAdvisor requires a two-dimensional FITS image."
            )

        finite = np.isfinite(data)
        no_data = no_data_mask(data, floating_point=observation.image.floating_point)
        values = data[~no_data]

        if values.size == 0:
            raise ValueError(
                "FITS image contains no pixels with data: every pixel is "
                "non-finite or in an area of exact zeros."
            )

        prepared = prepare_real_fits_image(data, no_data=no_data)

        noise_sigma = float(np.nanmedian(prepared.noise))

        target_x, target_y = self._resolve_target(observation.metadata)
        region = observation.image.region
        origin_x, origin_y = (0, 0) if region is None else (region.xmin, region.ymin)

        target_flux_scale = None
        target_half_light_radius = None
        target_axis_ratio = None
        target_position_angle = None
        target_area_pixels = None
        target_centre_x = None
        target_centre_y = None
        target_seed_on_source = None

        segmentation = prepared.detection.segmentation

        if target_x is not None and segmentation is not None:
            label = select_segment_near_position(
                segmentation, x=target_x - origin_x, y=target_y - origin_y
            )

            target_segment = segmentation.data == label

            target_area_pixels = int(np.count_nonzero(target_segment))

            geometry = estimate_target_geometry_from_image(
                prepared.data, target_segment
            )

            target_centre_x = float(geometry.x0) + origin_x
            target_centre_y = float(geometry.y0) + origin_y
            target_seed_on_source = position_on_segment(
                segmentation.data > 0, target_x - origin_x, target_y - origin_y
            )

            target_axis_ratio = float(geometry.q)

            target_position_angle = float(geometry.theta)

            source_signal = np.where(
                target_segment, np.clip(prepared.data, 0.0, None), 0.0
            )

            flux = float(np.sum(source_signal))

            if np.isfinite(flux) and flux > 0.0:
                target_flux_scale = flux

                target_half_light_radius = _half_light_radius(
                    source_signal,
                    x0=geometry.x0,
                    y0=geometry.y0,
                    q=geometry.q,
                    theta=geometry.theta,
                )

        metadata = observation.metadata

        inspection = ObservationInspection(
            path=self.fits_path.resolve(),
            shape=(int(metadata.height), int(metadata.width)),
            finite_fraction=float(np.mean(finite)),
            minimum=float(np.min(values)),
            maximum=float(np.max(values)),
            median=float(np.median(values)),
            background=float(prepared.background),
            noise_sigma=noise_sigma,
            pixel_scale=_finite_or_none(metadata.pixel_scale),
            seeing_fwhm=_finite_or_none(metadata.seeing_fwhm),
            seeing_fwhm_unit=metadata.seeing_fwhm_unit,
            saturation=_finite_or_none(metadata.saturation),
            bunit=metadata.bunit,
            target_x=target_x,
            target_y=target_y,
            target_flux_scale=target_flux_scale,
            target_half_light_radius=target_half_light_radius,
            target_axis_ratio=target_axis_ratio,
            target_position_angle=target_position_angle,
            target_area_pixels=target_area_pixels,
            working_region=None if region is None else region.as_dict(),
            region_description=describe_working_region(region, metadata),
            no_data_fraction=float(np.mean(no_data)),
            target_centre_x=target_centre_x,
            target_centre_y=target_centre_y,
            target_seed_on_source=target_seed_on_source,
        )

        self._inspection = inspection

        return inspection

    def prior_guidance(
        self, model_name: str = "single_sersic"
    ) -> dict[str, PriorGuidance]:
        """Return evidence-aware prior guidance for every parameter of a model.

        The guidance names the prior family of each parameter and the rule
        by which :meth:`propose_config` proposes it, from the kind of the
        parameter (AD-049). A parameter that describes the whole target,
        ``flux``, ``re``, ``q`` or ``theta``, also carries the scale measured
        on the segmented target. Those scales come from the image being
        fitted: they are diagnostics, never prior bounds.

        Parameters
        ----------
        model_name : str, default="single_sersic"
            Any of the ten built-in models.

        Returns
        -------
        dict of str to PriorGuidance
            One entry per parameter, in the order of the model.
        """
        model_name = str(model_name).strip()

        if model_name not in PARAMETER_KINDS:
            raise ValueError(f"Unknown model: {model_name}")

        inspection = self._current_inspection()

        observed_scales = {
            "flux": inspection.target_flux_scale,
            "re": inspection.target_half_light_radius,
            "q": inspection.target_axis_ratio,
            "theta": (
                None
                if inspection.target_position_angle is None
                else float(
                    (inspection.target_position_angle + 0.5 * np.pi) % np.pi
                    - 0.5 * np.pi
                )
            ),
        }
        image_scale = {
            "observed_scale_source": "fitted_image",
            "observed_scale_role": "diagnostic_numerical_scale",
            "use_observed_scale_for_prior": False,
        }
        one_component = model_name in PHYSICAL_LENGTH_MODELS
        guidance: dict[str, PriorGuidance] = {}

        for name, kind in PARAMETER_KINDS[model_name].items():
            family, rationale = _guidance_rule(name, kind, one_component=one_component)

            if name in observed_scales:
                guidance[name] = PriorGuidance(
                    parameter=name,
                    family=family,
                    rationale=f"{rationale} {_OBSERVED_SCALE_NOTES[name]}",
                    observed_scale=observed_scales[name],
                    **image_scale,
                )
            else:
                guidance[name] = PriorGuidance(
                    parameter=name, family=family, rationale=rationale
                )

        return guidance

    def summary(self) -> str:
        """Return a concise human-readable inspection summary."""
        inspection = self._current_inspection()

        lines = [
            "BayMorph Observation Advisor",
            "",
            "OBSERVATION",
            f"FITS: {inspection.path}",
            (f"Shape: {inspection.shape[1]} x {inspection.shape[0]} pixels"),
            *(
                []
                if inspection.region_description is None
                else [f"Read: {inspection.region_description}"]
            ),
            f"Pixels without data: {inspection.no_data_fraction:.3%}",
            (
                "Pixel scale: "
                + _format_optional(inspection.pixel_scale, "arcsec/pixel")
            ),
            (
                "Header FWHM: "
                + _format_header_fwhm(
                    inspection.seeing_fwhm, inspection.seeing_fwhm_unit
                )
            ),
            f"Image units: {inspection.bunit or 'not established'}",
            (
                "Saturation: "
                + (
                    "not established (see the header report)"
                    if inspection.saturation is None
                    else f"{inspection.saturation:.6g} in the units of the image"
                )
            ),
            (
                f"Background ({_diagnostic_scope(inspection)}): "
                f"{inspection.background:.6g}"
            ),
            (
                f"Noise sigma ({_diagnostic_scope(inspection)}): "
                f"{inspection.noise_sigma:.6g}"
            ),
        ]

        if inspection.target_x is not None:
            radius_text = _format_optional(
                inspection.target_half_light_radius, "pixels"
            )

            if (
                inspection.target_half_light_radius is not None
                and inspection.pixel_scale is not None
            ):
                radius_arcsec = (
                    inspection.target_half_light_radius * inspection.pixel_scale
                )
                radius_text += f" ({radius_arcsec:.6g} arcsec)"

            theta_text = "unavailable"

            if inspection.target_position_angle is not None:
                theta_degrees = np.degrees(inspection.target_position_angle) % 180.0
                theta_text = f"{theta_degrees:.6g} deg"

            lines.extend(
                [
                    "",
                    "TARGET DIAGNOSTICS",
                    (
                        "Target seed: "
                        f"({inspection.target_x:.3f}, "
                        f"{inspection.target_y:.3f})" + _sky_text(self.target_position)
                    ),
                    *_centre_lines(inspection),
                    (
                        "Segmented positive-flux scale: "
                        + _format_optional(
                            inspection.target_flux_scale,
                            (inspection.bunit or "image units"),
                        )
                    ),
                    ("Segmented half-light radius scale: " + radius_text),
                    (
                        "Axis-ratio moment estimate: "
                        + _format_optional(inspection.target_axis_ratio, "")
                    ),
                    ("Position-angle moment estimate: " + theta_text),
                ]
            )

        lines.extend(
            [
                "",
                "EVIDENCE SAFETY",
                ("Target diagnostics are derived from the fitted image."),
                ("Their role is diagnostic and numerical only."),
                (
                    "BayMorph does not use them automatically to define "
                    "scientific prior bounds."
                ),
            ]
        )

        return "\n".join(lines)

    def make_config(
        self, *, model_priors: Mapping[str, Any] | None = None, **config_options: Any
    ) -> dict[str, Any]:
        """Create a config using the canonical BayMorph config maker.

        The configuration carries in ``data.calibration`` the calibration
        declared to the advisor, completed by the values that a calibration
        service gave.
        """
        target_position = config_options.pop("target_position", self.target_position)

        if target_position is None:
            raise ValueError("target_position is required to create a configuration.")

        if "calibration" in config_options:
            raise TypeError(
                "Declare the calibration when creating the advisor, "
                "ObservationAdvisor(..., calibration=...), so that every "
                "reading of the advisor uses it."
            )

        config_options.setdefault("hdu", self.hdu)
        config_options.setdefault("region", self.region)
        config_options["calibration"] = self._settle_calibration().declarations

        return make_config_from_fits(
            self.fits_path,
            target_position=target_position,
            model_priors=model_priors,
            **config_options,
        )

    def calibrate_flux_prior(
        self,
        config: str | Path | Mapping[str, Any] | None = None,
        *,
        prepare: bool = False,
        build_psf: bool = False,
        snr_threshold: float = 5.0,
        required_detectable_fraction: float = 0.95,
        required_unsaturated_fraction: float = 0.95,
        n_draws: int = 256,
        random_state: int | None = 0,
        bootstrap_samples: int = 512,
        confidence_level: float = 0.95,
        **config_options: Any,
    ) -> FluxPriorCalibration:
        """Calibrate single-Sersic flux bounds for one prepared observation.

        The calibration uses the declared morphology priors together with
        observation-level quantities required to translate those priors into
        detectable and non-saturating flux support.

        The measured target flux and image-derived target morphology
        diagnostics are not used to define the calibrated bounds.

        Parameters
        ----------
        config : mapping, str, pathlib.Path, or None
            Existing BayMorph configuration describing the observation.
            If None, the Advisor creates a calibration workspace internally.
            The temporary configuration contains a fixed positive flux
            placeholder only to satisfy configuration validation. That
            placeholder is removed before prior-predictive calibration and
            never defines the scientific flux prior.
        prepare : bool, default=False
            If True, run the canonical image-preparation pipeline before
            calibration. Otherwise load existing preparation products.
        build_psf : bool, default=False
            If True and the configuration declares an empirical PSF, run
            canonical PSF-candidate selection followed by empirical-PSF
            construction before calibration. Otherwise load the existing
            empirical PSF. Ignored for a Gaussian PSF, which requires no
            construction step.
        snr_threshold : float, default=5
            Quadrature model-S/N detectability threshold.
        required_detectable_fraction : float, default=0.95
            Required morphology fraction detectable at the lower bound.
        required_unsaturated_fraction : float, default=0.95
            Required morphology fraction remaining below saturation at the
            upper bound.
        n_draws : int, default=256
            Number of morphology draws.
        random_state : int or None, default=0
            Random seed for morphology sampling.
        bootstrap_samples : int, default=512
            Number of bootstrap resamples used to quantify finite-ensemble
            sensitivity.
        confidence_level : float, default=0.95
            Equal-tail bootstrap interval confidence level.

        Returns
        -------
        FluxPriorCalibration
            Joint detectability and saturation calibration.

        Notes
        -----
        This is an observationally calibrated prior construction, not an
        objective or universally evidence-safe prior. Its result is
        conditional on the declared morphology priors, PSF, noise model,
        footprint, mask, detector metadata, and calibration policy.
        """
        if config is None:
            model_name = str(config_options.pop("model_name", "single_sersic"))

            if model_name != "single_sersic":
                raise NotImplementedError(
                    "Flux prior calibration currently supports only 'single_sersic'."
                )

            # Resolve relative output paths before make_config() can bind
            # them to the notebook kernel's working directory.
            project_root = getattr(self, "project_root", None)
            output_root = Path(config_options.get("outputs_root", "runs")).expanduser()

            if project_root is not None and not output_root.is_absolute():
                config_options["outputs_root"] = str(
                    (Path(project_root) / output_root).resolve()
                )

            workspace = self.make_config(
                model_name=model_name,
                model_priors={"flux": {"type": "fixed", "value": 1.0}},
                **config_options,
            )

            resolved = resolve_config(workspace)

        else:
            if config_options:
                raise TypeError(
                    "Configuration options may be supplied only when config=None."
                )

            if isinstance(config, (str, Path)):
                resolved = load_resolved_config(config)
            else:
                resolved = resolve_config(dict(config))

        if prepare:
            products = prepare_real_image_from_config(resolved, save=True)
        else:
            products = load_image_preparation_products(resolved)

        psf_type = resolved.get("psf", {}).get("type", "empirical")

        if build_psf and psf_type == "empirical":
            run_psf_candidate_selection_from_config(resolved)
            run_psf_construction_from_config(resolved)

        psf = _load_psf_from_config(resolved)

        inspection = self._current_inspection()

        if inspection.saturation is None:
            raise ValueError(
                "Flux upper-bound calibration requires the saturation level in "
                "the units of the image, which the header does not establish; "
                "declare it in data.calibration.saturation, through "
                "ObservationAdvisor(..., calibration={'saturation': ...})."
            )

        try:
            priors = dict(resolved["fit"]["priors"]["single_sersic"])
        except KeyError as exc:
            raise ValueError(
                "Flux calibration requires declared single-Sersic priors."
            ) from exc

        # Flux support is the quantity being calibrated. Any flux prior
        # present in the workspace or an existing scientific configuration
        # must therefore not influence the calibration.
        priors.pop("flux", None)

        references = {
            "target_x": float(products.target_x),
            "target_y": float(products.target_y),
        }

        return calibrate_single_sersic_flux_prior(
            priors=priors,
            image_shape=products.prepared_data.shape,
            psf=psf,
            noise_sigma=products.noise,
            saturation_level=inspection.saturation,
            subtracted_background=products.background,
            references=references,
            mask=products.fitting_mask,
            snr_threshold=snr_threshold,
            required_detectable_fraction=required_detectable_fraction,
            required_unsaturated_fraction=required_unsaturated_fraction,
            n_draws=n_draws,
            random_state=random_state,
            bootstrap_samples=bootstrap_samples,
            confidence_level=confidence_level,
            unit=inspection.bunit,
        )

    def _stage_config(
        self, *, model_name: str, **config_options: Any
    ) -> dict[str, Any]:
        """Return the resolved configuration that the stages run on.

        It is the configuration :meth:`propose_config` writes with the same
        options, without priors, likelihood, background or sampler, which the
        preparation and the PSF do not depend on. A relative output root is
        anchored to the project root, as the runner anchors it for a
        configuration in the ``configs`` directory of the project.
        """
        options = {
            key: value
            for key, value in config_options.items()
            if key not in _NON_STAGE_OPTIONS
        }
        project_root = getattr(self, "project_root", None)
        output_root = Path(options.get("outputs_root", "runs")).expanduser()

        if project_root is not None and not output_root.is_absolute():
            options["outputs_root"] = str((Path(project_root) / output_root).resolve())

        config = self.make_config(
            output_path=None,
            model_name=model_name,
            model_priors=None,
            _require_complete_priors=False,
            **options,
        )

        return resolve_config(config)

    def _run_fixed_input_stages(self, resolved: Mapping[str, Any]) -> tuple[Any, Any]:
        """Run the preparation and PSF stages of the runner.

        The stages reuse products already accepted for this configuration,
        and fail closed when persisted products do not match it.

        Returns
        -------
        tuple
            The preparation products, and the PSF image of an empirical PSF
            or None for a Gaussian PSF.
        """
        # The runner orchestrates the canonical stages; importing it here
        # keeps the pipeline modules independent of the public entry point.
        from baymorph.runner import BayMorphRunner

        runner = BayMorphRunner(dict(resolved))
        products = runner.prepare_image()
        psf = None

        if str(resolved["psf"]["type"]).strip().lower() == "empirical":
            runner.select_psf_candidates()
            psf = runner.build_psf()

        return products, psf

    def measure_fixed_inputs(
        self, *, model_name: str = "single_sersic", **config_options: Any
    ) -> FixedInputs:
        """Prepare the image and build its PSF, and return the fixed inputs.

        The prepared sky scale, the cutout and the PSF are fixed inputs of
        the observation model. This method runs the preparation and PSF
        stages of :class:`baymorph.BayMorphRunner` on the configuration that
        :meth:`propose_config` writes with the same options. The products are
        written to the run directory of that configuration, and products
        already accepted for it are reused, so the fit that follows does not
        prepare the image again.

        The ceiling and the floor on the peak of the PSF stars are settled
        as :meth:`propose_config` settles them: when ``psf_max_peak`` is not
        declared, half the saturation level of the header, when its unit is
        established, and when ``psf_min_peak`` is not declared, 30 times the
        noise sigma of the image select the stars. Unless
        ``psf_point_source_screen`` is declared, the stars are screened with
        the BayMorph rule, and :attr:`FixedInputs.psf_star_screen` reports
        what the screen found.

        Parameters
        ----------
        model_name : str, default="single_sersic"
            Model of the configuration; the stages do not depend on it.
        **config_options
            Options of :func:`baymorph.make_config_from_fits` that the
            proposal will use, such as ``object_name``, ``outputs_root``,
            ``cutout_mode``, ``psf_type``, ``psf_max_peak``,
            ``psf_min_peak``, ``psf_point_source_screen`` or ``preparation``.

        Returns
        -------
        FixedInputs
            The sky scale, the measured sky level, the cutout shape, and the
            FWHM and noise-equivalent area of the PSF.

        Raises
        ------
        PointSourceScreenError
            If the screen of the PSF stars finds no stellar sequence; nothing
            is saved, and the error carries the record of every candidate and
            the remedies.
        """
        if self.target_position is None:
            raise ValueError(
                "A confirmed target position is required before preparing " "the image."
            )

        _settle_psf_max_peak(self._header_reading(), config_options)
        _settle_psf_min_peak(self._current_inspection().noise_sigma, config_options)
        _settle_psf_point_source_screen(config_options)

        resolved = self._stage_config(model_name=model_name, **config_options)

        try:
            products, psf = self._run_fixed_input_stages(resolved)
        except PointSourceScreenError as error:
            # The pipeline stops without a fallback; the advisor names the
            # remedies in terms of its own options.
            raise PointSourceScreenError(
                self._screen_stop_message(error),
                code=error.code,
                record=error.record,
                finding=error.finding,
            ) from error
        except PointSourceScreenChangeError as error:
            raise PointSourceScreenChangeError(
                f"{error} With the advisor, psf_point_source_screen='none' "
                "reuses them unchanged, and another object_name selects screened "
                "stars in a new namespace."
            ) from error

        noise = np.asarray(products.noise, dtype=float)
        finite_noise = noise[np.isfinite(noise)]

        if finite_noise.size == 0:
            raise ValueError("The preparation gave no finite sky scale.")

        sky_scale = float(np.median(finite_noise))

        psf_config = resolved["psf"]

        if str(psf_config["type"]).strip().lower() == "gaussian":
            psf_fwhm = float(psf_config["gaussian"]["fwhm"])
            psf_fwhm_source = "FWHM of the declared Gaussian PSF"
            # The kernel of the default size, the one the fit convolves with.
            psf_area = noise_equivalent_area(GaussianPSF(fwhm=psf_fwhm).kernel())
        else:
            if psf is None:
                raise ValueError("The PSF stage returned no empirical PSF.")

            psf_fwhm = float(estimate_psf_core_fwhm(np.asarray(psf, dtype=float)))
            psf_fwhm_source = "core FWHM of the empirical PSF"
            psf_area = noise_equivalent_area(psf)

        if not (np.isfinite(sky_scale) and sky_scale > 0.0):
            raise ValueError("The prepared sky scale must be positive and finite.")

        if not (np.isfinite(psf_fwhm) and psf_fwhm > 0.0):
            raise ValueError("The FWHM of the PSF must be positive and finite.")

        rows, columns = np.shape(products.prepared_data)
        origin_x = float(products.cutout_bounds["xmin"])
        origin_y = float(products.cutout_bounds["ymin"])
        geometry = products.geometry
        centre = (
            (float(products.target_x), float(products.target_y))
            if geometry is None
            else (float(geometry.x0), float(geometry.y0))
        )
        seed_x, seed_y = _configured_seed(resolved["data"], self.fits_path, self.hdu)

        return FixedInputs(
            sky_scale=sky_scale,
            measured_sky_level=float(products.background),
            cutout_shape=(int(rows), int(columns)),
            cutout_origin=(origin_x, origin_y),
            psf_fwhm_pixels=psf_fwhm,
            psf_fwhm_source=psf_fwhm_source,
            psf_noise_equivalent_area=psf_area,
            stage_identity=_stage_identity(resolved),
            run_directory=str(
                Path(resolved["outputs"]["root"]) / str(resolved["object"]["name"])
            ),
            target_centre=(centre[0] + origin_x, centre[1] + origin_y),
            target_seed=(seed_x, seed_y),
            seed_on_target=position_on_segment(
                products.target_segment, seed_x - origin_x, seed_y - origin_y
            ),
            psf_star_screen=_psf_star_screen(
                resolved,
                pixel_scale=_finite_or_none(
                    self._header_reading().value("pixel_scale")
                ),
            ),
        )

    def _screen_stop_message(self, error: PointSourceScreenError) -> str:
        """Return the stop of the PSF-star screen with the advisor's remedies."""
        inspection = self._current_inspection()
        rows, columns = inspection.shape
        scale = _finite_or_none(self._header_reading().value("pixel_scale"))
        region = inspection.working_region

        def sides(width: int, height: int) -> str:
            text = f"{width} x {height} pixels"

            if scale is not None:
                text += f" ({width * scale:.0f} x {height * scale:.0f} arcsec)"

            return text

        if region is None:
            searched = f"The whole image of {sides(columns, rows)} was searched."
        else:
            searched = (
                "The stars were searched within "
                + sides(
                    region["xmax"] - region["xmin"], region["ymax"] - region["ymin"]
                )
                + f" of the {columns} x {rows} pixels of the image."
            )

        return screen_stop_message(
            error.record,
            searched=searched,
            whole_image=region is None,
            terms=ADVISOR_SCREEN_REMEDY_TERMS,
        )

    def propose_config(
        self,
        *,
        output_path: str | Path,
        model_name: str | None = None,
        models: Sequence[str] | None = None,
        flux_calibration: FluxPriorCalibration | None = None,
        flux_prior: Mapping[str, Any] | None = None,
        model_priors: Mapping[str, Any] | None = None,
        fixed_inputs: FixedInputs | None = None,
        background_model: str | None = None,
        resampling_variance_factor: float | None = None,
        **config_options: Any,
    ) -> ObservationConfigProposal:
        """Build a reviewable configuration proposal without writing it.

        The proposal follows AD-049: its priors come only from the header,
        from physics and from the fixed inputs of the observation model,
        never from the intensities of the image being fitted.

        - Every flux takes the magnitudes 8 to 30 through the zeropoint,
          read from the header, declared through ``calibration`` or given by
          a calibration service, as a log-uniform prior in image units,
          unless a flux prior is supplied:
          ``flux_calibration``, ``flux_prior`` or an entry of
          ``model_priors``. Without a usable zeropoint, every flux is
          log-uniform in image units from the flux of a point source at
          signal-to-noise 1 on the prepared sky, the sky scale times the
          square root of the noise-equivalent area of the PSF, to 22
          magnitudes above it. Each flux prior records its rule and its
          numbers.
        - Every length of a model with one extended component takes 0.1 to
          120 arcsec through the pixel scale, as a log-uniform prior in
          pixels within the validated rendering domain; the lengths of the
          other models keep their reference ranges, which tell their
          components apart, clipped to that angular range.
        - The centre lies within three times the FWHM of the PSF of the
          target position, and the dimensionless parameters and angles keep
          the reference priors of BayMorph.
        - The residual background lies within five times the prepared sky
          scale.
        - The effective gain of AD-047 comes from the sky level the header
          records, the measured sky, or the gain of the detector, in that
          order: the gain keyword of an image in ADU, 1 for an image in
          electrons, the exposure time for an image in electrons per second,
          divided by the resampling variance factor of a resampled image; the
          ceiling on the peak of the PSF stars is half the saturation level
          when its unit is established.
        - The floor on the peak of the PSF stars is 30 times the noise sigma
          of the image, the peak signal-to-noise that the PSF construction
          demands of every star.

        One proposal may hold several models, chosen with ``models``. Each
        receives its priors by the same rules, and the fit runs one fit per
        model, each with its own evidence, on the same prepared image, PSF,
        likelihood and residual background.

        The fixed inputs come from :meth:`measure_fixed_inputs`, which
        prepares the image and builds its PSF when they are not supplied. A
        prior, background, likelihood, or PSF ceiling or floor that the
        caller supplies is kept as declared. The chosen models remain an
        explicit user decision, not a pre-fit evidence preference.

        The flux measured on the target is compared with the prior of the
        total flux ``flux``. When it lies outside the prior, or within the
        first or last 5 percent of its prior probability, a prior the advisor
        proposed blocks :meth:`ObservationConfigProposal.write`; a prior the
        user declared is reported among the warnings, with where the measured
        flux falls in it, and does not block the write.

        Parameters
        ----------
        output_path : str or pathlib.Path
            Destination used only if the returned proposal is explicitly
            accepted and written.
        model_name : str, optional
            One user-selected starting model; ``single_sersic`` when neither
            ``model_name`` nor ``models`` is given.
        models : sequence of str, optional
            One or more user-selected models, written to ``fit.models`` in
            this order. Not allowed together with ``model_name``.
        flux_calibration : FluxPriorCalibration, optional
            Observational detectability-and-saturation calibration of the
            total flux of a single chosen model with one flux.
        flux_prior : mapping, optional
            Explicit scientific prior of the total flux of a single chosen
            model with one flux.
        model_priors : mapping, optional
            Explicit priors of any parameters, kept as declared. With
            ``model_name`` it maps parameters to priors; with ``models`` it
            maps each chosen model to such a mapping.
        fixed_inputs : FixedInputs, optional
            Fixed inputs measured by :meth:`measure_fixed_inputs` with the
            same options.
        background_model : {"constant", "plane"}, optional
            Residual background model whose priors the advisor proposes; by
            default the BayMorph default model. Not allowed together with
            ``background``.
        resampling_variance_factor : float, optional
            Ratio of the variance of a pixel to the variance that the gain of
            the detector gives at the same signal: 1 for one exposure that
            was not resampled or for a sum of exposures, 1/N for the mean of
            N exposures, about pi/(2N) for their median when N is large,
            times the variance factor of any resampling. It lets the gain of
            the detector of a resampled or combined image, its gain keyword
            or its exposure time, be proposed.
        **config_options
            Options forwarded to the canonical configuration maker.

        Returns
        -------
        ObservationConfigProposal
            Immutable review object. No YAML is written at this stage.
        """
        if self.target_position is None:
            raise ValueError(
                "A confirmed target position is required before proposing "
                "a configuration."
            )

        chosen, declared = _chosen_models(model_name, models, model_priors)
        several = len(chosen) > 1
        first = chosen[0]

        if several and (flux_calibration is not None or flux_prior is not None):
            raise ValueError(
                "flux_calibration and flux_prior apply to a proposal of one "
                "model; with several models, declare each flux through "
                "model_priors."
            )

        supplied_sources = sum(
            source is not None
            for source in (flux_calibration, flux_prior, declared[first].get("flux"))
        )

        if supplied_sources > 1:
            raise ValueError(
                "Supply exactly one flux-prior source: flux_calibration, "
                "flux_prior, or model_priors['flux'], or none to let the "
                "advisor propose the flux prior."
            )

        if (
            flux_calibration is not None or flux_prior is not None
        ) and "flux" not in PARAMETER_KINDS[first]:
            raise ValueError(
                "flux_calibration and flux_prior apply to models with one "
                f"total flux; declare the fluxes of {first!r} through "
                "model_priors."
            )

        if (
            config_options.get("background") is not None
            and background_model is not None
        ):
            raise ValueError("Supply background or background_model, not both.")

        likelihood = config_options.get("likelihood")

        if (
            isinstance(likelihood, Mapping)
            and likelihood.get("include_normalization", True) is False
        ):
            raise ValueError(
                "ObservationAdvisor.propose_config() requires a normalized "
                "likelihood for standard evidence interpretation."
            )

        warnings: list[str] = []
        decided: dict[str, dict[str, PriorProposal]] = {
            name: {
                parameter: PriorProposal(
                    parameter=parameter,
                    kind=PARAMETER_KINDS[name][parameter],
                    prior=prior,
                    source="user",
                    detail="declared by the user",
                )
                for parameter, prior in declared[name].items()
            }
            for name in chosen
        }

        if flux_calibration is not None:
            candidate = flux_calibration.candidate_prior

            if candidate is None:
                raise ValueError(
                    "Flux calibration did not produce a valid candidate prior."
                )

            decided[first]["flux"] = PriorProposal(
                parameter="flux",
                kind="flux",
                prior=dict(candidate),
                source="calibration",
                detail="observational detectability and saturation calibration",
            )
        elif flux_prior is not None:
            decided[first]["flux"] = PriorProposal(
                parameter="flux",
                kind="flux",
                prior=dict(flux_prior),
                source="user",
                detail="explicit user-declared scientific prior",
            )

        settled = self._settle_calibration()
        reading = self._header_reading()
        zeropoint = _finite_or_none(reading.value("zeropoint"))
        zeropoint_declared = reading["zeropoint"].status == "declared"
        pixel_scale = _finite_or_none(reading.value("pixel_scale"))
        photometric_system = reading.value("photometric_system")
        undecided_lengths = _undecided_parameters(decided, "length")

        if pixel_scale is None and undecided_lengths:
            warnings.append(
                "The header gives no pixel scale, so the lengths "
                f"{undecided_lengths} keep the reference priors of BayMorph in "
                "pixels instead of an angular range. Review them, or declare "
                "them through model_priors."
            )

        # The limits on the peak of the PSF stars shape the PSF, so they are
        # settled before the stages run, as measure_fixed_inputs settles them.
        max_peak_record, peak_warning = _settle_psf_max_peak(reading, config_options)
        min_peak_record, floor_warning = _settle_psf_min_peak(
            self._current_inspection().noise_sigma, config_options
        )
        screen_record, screen_warning = _settle_psf_point_source_screen(config_options)

        if floor_warning is not None:
            warnings.append(floor_warning)

        if peak_warning is not None:
            warnings.append(peak_warning)

        if screen_warning is not None:
            warnings.append(screen_warning)

        stage_identity = _stage_identity(
            self._stage_config(model_name=first, **config_options)
        )

        if fixed_inputs is None:
            fixed_inputs = self.measure_fixed_inputs(model_name=first, **config_options)

        if fixed_inputs.stage_identity != stage_identity:
            raise ValueError(
                "The fixed inputs were measured for another preparation or "
                "PSF configuration, or another data.calibration. Measure them "
                "again with the options of this proposal, or let the proposal "
                "measure them."
            )

        warnings.extend(
            _format_bridge(outcome.as_dict(), volatile=False)
            for outcome in settled.outcomes
            if outcome.status == "failed"
        )

        proposals = {
            name: propose_model_priors(
                name,
                zeropoint=zeropoint,
                pixel_scale=pixel_scale,
                psf_fwhm_pixels=fixed_inputs.psf_fwhm_pixels,
                decided=decided[name],
                photometric_system=(
                    None if photometric_system is None else str(photometric_system)
                ),
                zeropoint_declared=zeropoint_declared,
                zeropoint_origin=settled.origin("zeropoint"),
                sky_scale=fixed_inputs.sky_scale,
                psf_noise_equivalent_area=fixed_inputs.psf_noise_equivalent_area,
            )
            for name in chosen
        }

        if config_options.get("background") is not None:
            background_record = {"source": "user", "detail": "declared by the user"}
        else:
            chosen_background = (
                str(background_model or DEFAULT_CONFIG["fit"]["background"]["model"])
                .strip()
                .lower()
            )
            config_options["background"] = {
                "model": chosen_background,
                "priors": background_priors(
                    chosen_background,
                    sky_scale=fixed_inputs.sky_scale,
                    cutout_shape=fixed_inputs.cutout_shape,
                ),
            }
            background_record = {
                "source": "fixed_inputs",
                "detail": (
                    f"level within {BACKGROUND_SKY_SCALE_MULTIPLE:g} times "
                    f"the prepared sky scale {fixed_inputs.sky_scale:.4g}"
                    + (
                        ", and gradients that change the plane by as much "
                        "over half the cutout"
                        if chosen_background == "plane"
                        else ""
                    )
                ),
            }

        likelihood = config_options.get("likelihood")
        likelihood_type = (
            (
                str(likelihood.get("type", "correlated_gaussian"))
                if isinstance(likelihood, Mapping)
                else "correlated_gaussian"
            )
            .strip()
            .lower()
        )

        if isinstance(likelihood, Mapping) and "effective_gain" in likelihood:
            gain_record: dict[str, Any] = {
                "source": "user",
                "declaration": deepcopy(dict(likelihood["effective_gain"])),
            }
        elif likelihood_type != "correlated_gaussian":
            gain_record = {
                "source": None,
                "detail": (
                    f"not proposed: the {likelihood_type!r} likelihood "
                    "declares no effective gain"
                ),
            }
        else:
            gain = propose_effective_gain(
                reading,
                sky_scale=fixed_inputs.sky_scale,
                measured_sky_level=fixed_inputs.measured_sky_level,
                resampling_variance_factor=resampling_variance_factor,
            )
            warnings.extend(gain.warnings)
            declared_likelihood = (
                deepcopy(dict(likelihood))
                if isinstance(likelihood, Mapping)
                else {"type": "correlated_gaussian"}
            )

            if gain.declaration is not None:
                declared_likelihood["effective_gain"] = deepcopy(gain.declaration)

            config_options["likelihood"] = declared_likelihood
            gain_record = {
                "source": (
                    None if gain.declaration is None else "header and fixed_inputs"
                ),
                **gain.as_dict(),
            }

        sampler = config_options.get("sampler", "nautilus")
        sampler_name = (
            str(sampler.get("name", "") if isinstance(sampler, Mapping) else sampler)
            .strip()
            .lower()
        )

        if sampler_name == "pocomc" and any(
            proposal.prior.get("type") == "log_uniform"
            for model_proposals in proposals.values()
            for proposal in model_proposals.values()
        ):
            raise ValueError(
                "pocoMC accepts uniform, beta and normal priors only, and the "
                "proposal holds log-uniform priors. Choose nautilus or "
                "dynesty, or declare the priors through model_priors."
            )

        inspection = self._current_inspection()
        measured_flux = inspection.target_flux_scale
        flux_review_models = []
        declared_flux_reported = False

        # A flux prior the advisor proposed blocks the write when the flux
        # measured on the target lies outside it or near an edge of its
        # measure. A prior the user declared is the user's assumption: the
        # same comparison is reported, and the prior is kept as declared.
        for name in chosen:
            entry = proposals[name].get("flux")

            if entry is None or not _flux_prior_requires_review(
                entry.prior, measured_flux
            ):
                continue

            if entry.source != "user":
                flux_review_models.append(name)
                continue

            declared_flux_reported = True
            warnings.append(
                _declared_flux_prior_warning(
                    entry.prior,
                    _format_optional(measured_flux, inspection.bunit or "image units"),
                    _prior_volume_position(entry.prior, measured_flux),
                    owner=f" for {name!r}" if several else "",
                )
            )

        requires_flux_review = bool(flux_review_models)

        if requires_flux_review:
            warnings.append(
                "The observed target flux diagnostic lies outside or near "
                "an edge of the proposed flux-prior measure"
                + (f" of {flux_review_models}" if several else "")
                + ". The prior was not widened automatically; posterior "
                "boundary diagnostics must be reviewed before interpreting "
                "the posterior or any evidence comparison."
            )

        warnings.append(
            "No validated model-screening classifier is distributed with "
            "BayMorph. "
            + (
                "The choice of the models is therefore a user decision."
                if several
                else "The starting model is therefore a user decision."
            )
        )

        # A Gaussian FWHM converted from the header is stated with both
        # values among the warnings, so the summary and the report hold it.
        # Every chosen model is validated below, once.
        psf_notes: list[str] = []
        config = self.make_config(
            output_path=None,
            model_name=first,
            model_priors={
                parameter: deepcopy(proposal.prior)
                for parameter, proposal in proposals[first].items()
            },
            _require_complete_priors=False,
            _psf_notes=psf_notes,
            **config_options,
        )
        warnings.extend(psf_notes)

        # Every part of the proposal must rest on one settlement of the
        # calibration: a change of the file or of the declarations while the
        # stages ran settles it again, and would mix two answers.
        if self._settled is not settled:
            raise RuntimeError(
                "The FITS file, its HDU or the declared calibration changed "
                "while the proposal was built, so the calibration was settled "
                "again and the proposal would mix two settlements. Create the "
                "advisor again and propose again."
            )

        config["fit"]["models"] = list(chosen)
        config["fit"]["priors"] = {
            name: {
                parameter: deepcopy(proposal.prior)
                for parameter, proposal in proposals[name].items()
            }
            for name in chosen
        }

        # Validate every chosen model as the fit will read it, and record
        # the prior of every parameter the fit will sample, in the order of
        # the model, so the written YAML does not depend on BayMorph defaults
        # that a later version could change.
        resolved = resolve_config(config)
        validate_fit_priors(resolved)
        config["fit"]["priors"] = {
            name: {
                parameter: deepcopy(resolved["fit"]["priors"][name][parameter])
                for parameter in PARAMETER_KINDS[name]
            }
            for name in chosen
        }

        # The warning of a Gaussian PSF outside its tested FWHM range goes
        # into the proposal too, so its report records it.
        untested_fwhm = _untested_gaussian_fwhm_message(
            resolved["psf"], location="psf.gaussian.fwhm"
        )

        if untested_fwhm is not None:
            warnings.append(untested_fwhm)

        # The priors of the centre stay about the target position (AD-055):
        # the centre of the prepared target must lie within them, as the fit
        # will check again before it writes anything.
        # The fit reads them in pixels of the cutout, so they are checked in
        # that frame: a window declared without relative_to is a window of
        # the cutout, not of the whole image.
        origin_x, origin_y = fixed_inputs.cutout_origin
        seed_x, seed_y = fixed_inputs.target_seed
        centre_x, centre_y = fixed_inputs.target_centre

        for name in chosen:
            require_centre_within_priors(
                centre=(centre_x - origin_x, centre_y - origin_y),
                priors=config["fit"]["priors"][name],
                references={
                    "target_x": seed_x - origin_x,
                    "target_y": seed_y - origin_y,
                },
                origin=(origin_x, origin_y),
                pixel_scale=pixel_scale,
                seed_on_target=fixed_inputs.seed_on_target,
                model_name=name,
            )

        background_resolved = resolved["fit"]["background"]
        background_model_name = str(background_resolved["model"]).strip().lower()
        config["fit"]["background"] = {
            "model": background_model_name,
            "priors": {
                name: deepcopy(background_resolved["priors"][name])
                for name in background_parameter_names(background_model_name)
            },
        }

        destination = Path(output_path).expanduser()
        project_root = getattr(self, "project_root", None)

        if project_root is not None and not destination.is_absolute():
            destination = Path(project_root) / destination

        if project_root is not None:
            image_path = Path(config["data"]["image_path"]).expanduser()

            try:
                relative_image_path = image_path.resolve().relative_to(
                    Path(project_root).resolve()
                )
            except ValueError:
                pass
            else:
                config["data"]["image_path"] = str(relative_image_path)

        provenance = {
            "schema": "baymorph.advisor_proposal",
            "schema_version": 6,
            "decision": "AD-049",
            "baymorph_version": _baymorph_version(),
            "image_path": config["data"]["image_path"],
            "hdu": self.hdu,
            "online": self.online,
            "calibration": {
                name: {
                    "value": value,
                    "unit": DECLARABLE_QUANTITIES[name],
                    "source": settled.sources[name],
                }
                for name, value in settled.declarations.items()
            },
            "bridges": [outcome.as_dict() for outcome in settled.outcomes],
            "target_position": deepcopy(config["data"]["target_position"]),
            **(
                {"target_sky": self.target_position.as_dict()}
                if isinstance(self.target_position, SkyPosition)
                else {}
            ),
            "models": list(chosen),
            "rules": {
                "magnitudes": list(MAGNITUDE_RANGE),
                "point_source_snr": POINT_SOURCE_SNR,
                "angular_range_arcsec": list(ANGULAR_RANGE_ARCSEC),
                "physical_length_models": sorted(PHYSICAL_LENGTH_MODELS),
                "centre_fwhm_multiple": CENTRE_FWHM_MULTIPLE,
                "background_sky_scale_multiple": (BACKGROUND_SKY_SCALE_MULTIPLE),
                "psf_peak_saturation_fraction": PSF_PEAK_SATURATION_FRACTION,
                "gain_ratio_tolerance": GAIN_RATIO_TOLERANCE,
                # The rule the advisor writes when the user declares none;
                # the rule of this proposal is under psf_point_source_screen.
                "default_psf_point_source_screen_rule": DEFAULT_POINT_SOURCE_SCREEN,
                "default_psf_point_source_screen_constants_sha256": (
                    SIZE_SEQUENCE_V1_SHA256
                ),
            },
            "header": reading.as_dict(),
            "fixed_inputs": fixed_inputs.as_dict(),
            "priors": {
                name: {
                    parameter: proposal.as_dict()
                    for parameter, proposal in proposals[name].items()
                }
                for name in chosen
            },
            "background": {
                **background_record,
                "model": background_model_name,
                "priors": deepcopy(config["fit"]["background"]["priors"]),
            },
            "effective_gain": gain_record,
            "psf_max_peak": max_peak_record,
            "psf_min_peak": min_peak_record,
            "psf_point_source_screen": screen_record,
            "warnings": list(warnings),
        }

        flux_proposal = None if several else proposals[first].get("flux")

        return ObservationConfigProposal(
            config=config,
            output_path=destination,
            starting_model=first,
            flux_prior=(
                None if flux_proposal is None else deepcopy(flux_proposal.prior)
            ),
            flux_prior_source=(
                "see the priors of each flux"
                if flux_proposal is None
                else flux_proposal.detail
            ),
            requires_flux_review=requires_flux_review,
            warnings=tuple(warnings),
            provenance=provenance,
            models=tuple(chosen),
            declared_flux_prior_reported=declared_flux_reported,
        )

    def _open(self) -> Observation:
        """Open the image within its working region, with the settled calibration.

        The region is taken about the target, or about the centre of the
        image while no target is set.
        """
        target = "center" if self.target_position is None else self.target_position

        return open_observation(
            self.fits_path,
            hdu=self.hdu,
            declarations=self._settle_calibration().declarations,
            region=RegionRequest.of(self.region, target=target),
        )

    def _open_pixels(self) -> Observation:
        """Open the whole image for its pixels, without asking any service."""
        return open_observation(self.fits_path, hdu=self.hdu)

    def _current_inspection(self) -> ObservationInspection:
        """Return the inspection of the current image and calibration.

        Settling the calibration first drops an inspection made for another
        image, HDU or calibration, which is then made again.
        """
        self._settle_calibration()

        return self._inspection or self.inspect()

    def _header_reading(self) -> HeaderReading:
        """Return the reading of the header of the image HDU.

        Only the header is read, with the settled calibration. The note of a
        quantity that a calibration service gave names the service.
        """
        settled = self._settle_calibration()
        reading = read_image_header(
            self.fits_path, hdu=self.hdu, declarations=settled.declarations
        )
        quantities = dict(reading.quantities)

        for name in settled.declarations:
            title = settled.origin(name)

            if title is not None:
                quantity = quantities[name]
                quantities[name] = replace(
                    quantity,
                    note=f"From the {title} ({settled.sources[name]}). "
                    f"{quantity.note}",
                )

        return replace(reading, quantities=quantities)

    def _settle_calibration(self) -> _SettledCalibration:
        """Return the calibration that every reading of the advisor uses.

        The declarations of the user come first. When ``online``, a
        calibration service is asked only for a quantity that they and the
        header leave unusable (AD-054). The result is kept while the image,
        the HDU, the declarations and ``online`` are unchanged, so the
        advisor asks at most once; a new result clears the inspection.
        """
        key = (
            str(self.fits_path.resolve()),
            file_state(self.fits_path),
            repr(self.hdu),
            json.dumps(self.calibration, sort_keys=True, default=str),
            self.online,
        )

        if self._settled is not None and self._settled.key == key:
            return self._settled

        if self._settled is not None:
            self._inspection = None

        reading = read_image_header(
            self.fits_path, hdu=self.hdu, declarations=self.calibration
        )
        outcomes = consult_bridges(reading, online=self.online, notify=print)
        declarations, sources = bridged_declarations(self.calibration, outcomes)
        self._settled = _SettledCalibration(
            key=key, declarations=declarations, sources=sources, outcomes=outcomes
        )

        return self._settled

    def _resolve_target(
        self, metadata: ObservationMetadata
    ) -> tuple[float | None, float | None]:
        """Resolve the optional target seed, in pixels of the whole image."""
        target = self.target_position

        if target is None:
            return None, None

        if isinstance(target, SkyPosition):
            return target.pixel(metadata)

        if isinstance(target, str):
            if target.strip().lower() != "center":
                raise ValueError("String target_position must be exactly 'center'.")

            return (float(metadata.center_x), float(metadata.center_y))

        if isinstance(target, Mapping):
            if set(target) != {"x", "y"}:
                raise ValueError(
                    "Target-position mappings must contain exactly 'x' and 'y'."
                )

            return (float(target["x"]), float(target["y"]))

        if len(target) != 2:
            raise ValueError("target_position must contain exactly two coordinates.")

        return (float(target[0]), float(target[1]))


def _configured_seed(
    data: Mapping[str, Any], fits_path: Path, hdu: int | str | None
) -> tuple[float, float]:
    """Return the target position of a configuration, in pixels of the image."""
    target = data["target_position"]

    if isinstance(target, Mapping):
        return (float(target["x"]), float(target["y"]))

    metadata = read_observation_metadata(fits_path, hdu=hdu)

    return (float(metadata.center_x), float(metadata.center_y))


def _centre_lines(inspection: ObservationInspection) -> list[str]:
    """Return the summary lines of the measured centre of the target."""
    if inspection.target_centre_x is None or inspection.target_centre_y is None:
        return []

    distance = float(
        np.hypot(
            inspection.target_centre_x - inspection.target_x,
            inspection.target_centre_y - inspection.target_y,
        )
    )
    on_sky = (
        ""
        if inspection.pixel_scale is None
        else f" ({distance * inspection.pixel_scale:.3g} arcsec)"
    )
    lines = [
        (
            "Target centre (moments of its segment): "
            f"({inspection.target_centre_x:.3f}, {inspection.target_centre_y:.3f}), "
            f"{distance:.3g} pixels{on_sky} from the seed"
        )
    ]

    if inspection.target_seed_on_source is False:
        lines.append(
            "The target seed lies on no detected source: the target is the "
            "detected source nearest to it."
        )

    return lines


def _fixed_centre_lines(fixed: Mapping[str, Any]) -> list[str]:
    """Return the summary line of the centre of the prepared target, if known."""
    if "target_centre" not in fixed or "target_seed" not in fixed:
        return []

    centre_x, centre_y = fixed["target_centre"]
    seed_x, seed_y = fixed["target_seed"]
    distance = float(np.hypot(centre_x - seed_x, centre_y - seed_y))

    return [
        f"Centre of the prepared target: ({centre_x:.3f}, {centre_y:.3f}), "
        f"{distance:.3g} pixels from the target position"
    ]


def _sky_or_given(target: TargetPosition) -> TargetPosition:
    """Read a target given on the sky; leave any other form as given."""
    if isinstance(target, Mapping) and ("ra" in target or "dec" in target):
        return SkyPosition.of(target)

    return target


def _sky_text(target: TargetPosition) -> str:
    """Return the position on the sky of a target given there, for a summary."""
    if not isinstance(target, SkyPosition):
        return ""

    return f", from RA {target.ra:.10g} and Dec {target.dec:.10g} (ICRS)"


def _diagnostic_scope(inspection: ObservationInspection) -> str:
    """Name the part of the image that an inspection statistic describes."""
    if inspection.working_region is None:
        return "whole-image diagnostic"

    return "diagnostic of the working region"


def _half_light_radius(
    source_signal: np.ndarray, *, x0: float, y0: float, q: float, theta: float
) -> float | None:
    """Estimate an elliptical half-light radius from positive signal."""
    y, x = np.indices(source_signal.shape, dtype=float)

    dx = x - float(x0)
    dy = y - float(y0)

    cosine = np.cos(theta)
    sine = np.sin(theta)

    major = cosine * dx + sine * dy

    minor = -sine * dx + cosine * dy

    safe_q = max(float(q), np.finfo(float).eps)

    radius = np.sqrt(major**2 + (minor / safe_q) ** 2)

    signal = np.asarray(source_signal, dtype=float)

    valid = np.isfinite(signal) & (signal > 0.0)

    if not np.any(valid):
        return None

    order = np.argsort(radius[valid])

    ordered_radius = radius[valid][order]

    ordered_signal = signal[valid][order]

    cumulative = np.cumsum(ordered_signal)

    half_total = 0.5 * cumulative[-1]

    index = int(np.searchsorted(cumulative, half_total, side="left"))

    return float(ordered_radius[min(index, ordered_radius.size - 1)])


def _finite_or_none(value: Any) -> float | None:
    """Return a finite float or None."""
    if value is None:
        return None

    result = float(value)

    if not np.isfinite(result):
        return None

    return result


def _format_header_fwhm(value: float | None, unit: str | None) -> str:
    """Format raw header FWHM metadata without inventing a unit."""
    if value is None:
        return "unavailable"

    value_text = f"{float(value):.6g}"

    if unit == "arcsec":
        return f"{value_text} arcsec"

    if unit == "pixels":
        return f"{value_text} pixels"

    return f"{value_text} " "(unit unresolved; not converted)"


def _format_optional(value: float | None, unit: str) -> str:
    """Format an optional scalar quantity."""
    if value is None:
        return "unavailable"

    suffix = f" {unit}" if unit else ""

    return f"{value:.6g}{suffix}"


def _format_bound(value: Any) -> str:
    """Format a prior bound, numeric or symbolic."""
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    ):
        return f"{float(value):.6g}"

    return str(value)


def _format_prior(prior: Mapping[str, Any]) -> str:
    """Format one prior declaration for a human reader."""
    prior_type = str(prior.get("type", "unspecified"))

    if "lower" in prior or "upper" in prior:
        text = (
            f"{prior_type}("
            f"{_format_bound(prior.get('lower'))}, "
            f"{_format_bound(prior.get('upper'))})"
        )
    elif "value" in prior:
        text = f"{prior_type}({_format_bound(prior['value'])})"
    else:
        text = prior_type

    if prior.get("relative_to"):
        text += f" relative to {prior['relative_to']}"

    return text


def _format_declaration(name: str, entry: Mapping[str, Any]) -> str:
    """Format one declared calibration quantity for a human reader."""
    value = entry["value"]
    text = f"{value:.6g}" if isinstance(value, float) else str(value)
    unit = entry.get("unit")

    if unit == IMAGE_UNIT:
        text += " in the units of the image"
    elif unit:
        text += f" {unit}"

    return f"{name} {text} [{entry['source']}]"


def _format_bridge(record: Mapping[str, Any], *, volatile: bool = True) -> str:
    """Format the outcome of a calibration service for a human reader.

    With ``volatile``, an answer also gives when and where the service was
    asked, and a failure its verbatim error.
    """
    text = f"{record['title']} [{record['name']}]: {record['status']}. "
    text += record["detail"]
    run = record.get("run") or {}

    if volatile and record["status"] == "applied":
        text += f" Asked at {run['asked_at']} at {record['request']['url']}."
    elif volatile and run.get("error"):
        text += f" ({run['error']})"

    return text


def _parsed_yaml(text: str) -> Any:
    """Return a YAML document as data, or None if it cannot be parsed."""
    import yaml

    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return None


def _comparable_report(text: str) -> Any:
    """Return a report without what may differ within one proposal.

    That is the record of when each service was asked and of the verbatim
    error a failed request met, and whether the advisor was online, which
    the statuses of the services already show where it matters. None if the
    text is not a JSON report.
    """
    try:
        report = json.loads(text)
    except ValueError:
        return None

    if isinstance(report, dict):
        report.pop("online", None)

    if isinstance(report, dict) and isinstance(report.get("bridges"), list):
        report["bridges"] = [
            (
                {key: value for key, value in record.items() if key != "run"}
                if isinstance(record, dict)
                else record
            )
            for record in report["bridges"]
        ]

    return report


_ABSENT = object()


def _differences(old: Any, new: Any, *, limit: int = 5) -> list[str]:
    """Return up to ``limit`` dotted keys at which two documents differ."""
    found: list[str] = []

    def walk(first: Any, second: Any, path: str) -> None:
        if len(found) >= limit:
            return

        if isinstance(first, Mapping) and isinstance(second, Mapping):
            for key in [*first, *(key for key in second if key not in first)]:
                walk(
                    first.get(key, _ABSENT),
                    second.get(key, _ABSENT),
                    f"{path}.{key}" if path else str(key),
                )
        elif (
            isinstance(first, list)
            and isinstance(second, list)
            and len(first) == len(second)
        ):
            for index, (one, other) in enumerate(zip(first, second)):
                walk(one, other, f"{path}.{index}" if path else str(index))
        elif first != second:
            found.append(path or "the whole document")

    walk(old, new, "")

    return found


def _provenance_summary(provenance: Mapping[str, Any]) -> list[str]:
    """Return the summary lines of the provenance of a proposal."""
    lines = ["", "PRIORS AND THEIR SOURCES"]

    for model_name, entries in provenance.get("priors", {}).items():
        lines.append(f"{model_name}:")
        lines.extend(
            f"  {name}: {_format_prior(entry['prior'])} "
            f"[{entry['source']}] {entry['detail']}"
            for name, entry in entries.items()
        )

    background = provenance.get("background")

    if background:
        lines.extend(
            [
                "",
                "RESIDUAL BACKGROUND",
                (
                    f"Model: {background['model']} [{background['source']}] "
                    f"{background.get('detail', '')}"
                ).rstrip(),
            ]
        )
        lines.extend(
            f"{name}: {_format_prior(prior)}"
            for name, prior in background["priors"].items()
        )

    lines.extend(["", "OBSERVATION"])

    calibration = provenance.get("calibration") or {}

    if calibration:
        lines.append(
            "Declared calibration (data.calibration): "
            + ", ".join(
                _format_declaration(name, entry) for name, entry in calibration.items()
            )
        )

    gain = provenance.get("effective_gain") or {}
    declaration = gain.get("declaration")

    if gain.get("source") == "user":
        lines.append(
            "Effective gain: declared by the user "
            f"({_format_prior(declaration or {})})"
        )
    elif declaration:
        lines.append(
            f"Effective gain: {gain['value']:.6g} from the source "
            f"{declaration['source']!r}"
        )
    else:
        lines.append(
            "Effective gain: not proposed; "
            + str(gain.get("detail", "declare it before running the fit"))
        )

    if gain.get("ratio") is not None:
        expected = gain.get("expected_ratio")
        lines.append(
            f"Gain cross-check: ratio of two sources {gain['ratio']:.3g}"
            + (
                f", predicted {expected:.3g}"
                if expected is not None
                else ", no prediction without a declared resampling factor"
            )
        )

    peak = provenance.get("psf_max_peak")

    if peak:
        value = peak.get("value")
        lines.append(
            "PSF peak ceiling: "
            + ("BayMorph default" if value is None else f"{value:.6g}")
            + f" [{peak['source']}] {peak['detail']}"
        )

    floor = provenance.get("psf_min_peak")

    if floor:
        value = floor.get("value")
        lines.append(
            "PSF peak floor: "
            + ("BayMorph default" if value is None else f"{value:.6g}")
            + f" [{floor['source']}] {floor['detail']}"
        )

    screen = provenance.get("psf_point_source_screen")

    if screen:
        lines.append(
            f"PSF star screen: {screen['value']} [{screen['source']}] "
            f"{screen['detail']}"
        )

    bridges = provenance.get("bridges") or []

    if bridges:
        lines.extend(["", "CALIBRATION SERVICES"])
        lines.extend(f"- {_format_bridge(record)}" for record in bridges)

    fixed = provenance.get("fixed_inputs")

    if fixed:
        rows, columns = fixed["cutout_shape"]
        lines.extend(
            [
                "",
                "FIXED INPUTS (prepared before any prior)",
                f"Prepared sky scale: {fixed['sky_scale']:.6g}",
                f"Cutout: {columns} x {rows} pixels",
                (
                    f"PSF FWHM: {fixed['psf_fwhm_pixels']:.4g} pixels "
                    f"({fixed['psf_fwhm_source']})"
                ),
                (
                    "PSF noise-equivalent area: "
                    f"{fixed['psf_noise_equivalent_area']:.4g} px^2"
                ),
                *_fixed_centre_lines(fixed),
                *_psf_star_lines(fixed.get("psf_star_screen")),
                f"Products: {fixed['run_directory']}",
            ]
        )

    return lines


_SCREEN_REASON_TEXT = {
    "larger_than_stellar_sequence": "larger than the sequence",
    "smaller_than_stellar_sequence": "smaller than the sequence",
    "profile_unlike_stellar_sequence": "unlike its profile",
    "peak_snr_below_threshold": "below the peak S/N",
    "sharper_than_point_source": "sharper than a point source",
    "larger_than_window": "larger than their cutout",
    "size_not_measurable": "without a measurable size",
}


def _psf_star_lines(screen: Mapping[str, Any] | None) -> list[str]:
    """Return the summary lines of the point-source screen of the PSF stars.

    The first line gives the stars kept against those sought, so that a PSF
    of few stars shows as such; the second gives the count, the scatter and
    the tail probability of the sequence, by which a user can tell a narrow
    sequence of stars from a looser crowd of barely resolved galaxies.
    """
    if not screen:
        return []

    if screen.get("rule") == "none":
        return ["PSF stars: selected by shape only (none, declared by the user)"]

    size = screen.get("sequence_size_pix")
    arcsec = screen.get("sequence_size_arcsec")
    where = "" if size is None else f" at {size:.2f} px"

    if size is not None and arcsec is not None:
        where += f" ({arcsec:.3f} arcsec)"

    sought = screen.get("target_n_candidates")
    kept = f"{screen['n_kept']} kept" + (
        "" if sought is None else f" of the {sought} sought"
    )
    rejected = sorted(
        (screen.get("rejected") or {}).items(), key=lambda item: (-item[1], item[0])
    )
    rejections = ", ".join(
        f"{count} {_SCREEN_REASON_TEXT.get(reason, reason)}"
        for reason, count in rejected
    )
    lines = [
        f"PSF stars: {kept}, from the {screen['n_members']} members of the "
        f"stellar sequence{where}, among {screen['n_pool']} candidates"
        + (f"; rejected: {rejections}" if rejections else "")
    ]
    n_core = screen.get("n_core")
    tau_hat = screen.get("tau_hat")
    p_tail = screen.get("p_tail")

    if n_core is not None and tau_hat is not None and p_tail is not None:
        lines.append(
            f"Stellar sequence: {n_core} sizes within 5 per cent, scatter "
            f"{tau_hat:.4f} in ln s, chance {p_tail:.2g} against the sizes next "
            "to it"
        )

    return lines


def _psf_star_screen(
    resolved: Mapping[str, Any], *, pixel_scale: float | None = None
) -> dict[str, Any] | None:
    """Return what the point-source screen of the PSF stars found.

    ``pixel_scale`` is the pixel scale of the header reading, in arcsec per
    pixel, which gives the size of the sequence on the sky.

    Raises
    ------
    ValueError
        If the stars were screened but the record of the screen is missing.
    """
    if str(resolved["psf"]["type"]).strip().lower() != "empirical":
        return None

    rule = point_source_screen_rule(resolved["psf"]["empirical"]["candidate_selection"])

    if rule == "none":
        return {"rule": "none"}

    record = load_psf_candidate_screen(dict(resolved))

    return {
        **screen_summary(record, pixel_scale=pixel_scale),
        "record_path": str(pipeline_paths(dict(resolved))["psf"]["candidate_screen"]),
    }
