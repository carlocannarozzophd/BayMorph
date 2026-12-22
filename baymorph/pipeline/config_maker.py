"""Configuration generation from astronomical FITS observations."""

from __future__ import annotations

import math
import os
import re
import textwrap
from collections.abc import Mapping, Sequence
from copy import deepcopy
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from astropy.stats import sigma_clipped_stats

from baymorph.core.effective_gain import SKY_LEVEL_GUARD
from baymorph.core.header_metadata import validate_declarations
from baymorph.core.mask import no_data_mask
from baymorph.core.observation import Observation, resolve_seeing_fwhm_pixels
from baymorph.pipeline.opening import (
    RegionRequest,
    SkyPosition,
    open_observation,
    read_observation_metadata,
    validate_region,
)
from baymorph.pipeline.prior_config import parse_prior_config
from baymorph.pipeline.config import (
    resolve_config,
    validate_fit_priors,
    validate_prior_names,
)
from baymorph.pipeline.psf_candidate_screen import (
    DEFAULT_POINT_SOURCE_SCREEN,
    POINT_SOURCE_SCREEN_RULES,
)
from baymorph.pipeline.multi_observation_config import (
    _require_joint_likelihood_used,
    _warn_untested_gaussian_fwhms,
    build_multi_observation_parameter_layout,
    resolve_multi_observation_observation_configs,
    validate_multi_observation_psf_domains,
)
from baymorph.observation.background import background_parameter_names

TargetPosition = str | Mapping[str, Any] | Sequence[float] | SkyPosition


_OBSERVATION_OPTION_KEYS = {
    "object_name",
    "overwrite",
    "cutout_mode",
    "fixed_size",
    "psf_type",
    "gaussian_fwhm_pixels",
    "psf_point_source_screen",
    "likelihood",
}


def _finite_positive(value: Any) -> float | None:
    """Return a finite positive float or None."""
    if value is None:
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(result) or result <= 0.0:
        return None

    return result


def _normalize_target_position(
    target_position: TargetPosition | None,
) -> str | dict[str, float] | SkyPosition:
    """Normalize an explicit target-identification seed.

    A target on the sky is returned as a :class:`SkyPosition`, which the
    caller converts to pixels once the header of the image is read.
    """
    if target_position is None:
        raise ValueError(
            "target_position is required. Supply (x, y), a mapping with "
            "'x' and 'y', a mapping with 'ra' and 'dec', or the explicit value "
            "'center'."
        )

    if isinstance(target_position, SkyPosition):
        return target_position

    if isinstance(target_position, Mapping) and (
        "ra" in target_position or "dec" in target_position
    ):
        return SkyPosition.of(target_position)

    if isinstance(target_position, str):
        value = target_position.strip().lower()

        if value != "center":
            raise ValueError("String target_position must be exactly 'center'.")

        return "center"

    if isinstance(target_position, Mapping):
        if set(target_position) != {"x", "y"}:
            raise ValueError(
                "Target-position mappings must contain exactly 'x' and 'y'."
            )

        x = float(target_position["x"])
        y = float(target_position["y"])

    elif isinstance(target_position, Sequence):
        if len(target_position) != 2:
            raise ValueError(
                "Target-position sequences must contain exactly two values."
            )

        x = float(target_position[0])
        y = float(target_position[1])

    else:
        raise TypeError(
            "target_position must be 'center', an x/y mapping, "
            "or a two-element sequence."
        )

    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Target-position coordinates must be finite.")

    return {"x": x, "y": y}


def _require_target_inside_image(
    target: Mapping[str, float], *, width: int, height: int
) -> None:
    """Refuse a target position in pixels that lies outside the image.

    The whole image covers x from -0.5 to ``width - 0.5`` and y from -0.5 to
    ``height - 0.5``, the rule of the working region and of the target stage
    of the preparation.
    """
    x, y = target["x"], target["y"]

    if not (-0.5 <= x <= width - 0.5 and -0.5 <= y <= height - 0.5):
        raise ValueError(
            f"The target position ({x:g}, {y:g}) lies outside the image of "
            f"{width} x {height} pixels, which covers x from -0.5 to "
            f"{width - 0.5:g} and y from -0.5 to {height - 0.5:g}. BayMorph "
            "counts pixels from zero, x along the columns, so the centre of the "
            "first pixel is (0, 0): a position read in DS9, which counts from "
            "one, is larger by one on each axis, and x and y may have been "
            "swapped."
        )


def image_sky_gives_the_gain(image: np.ndarray, *, floating_point: bool = True) -> bool:
    """Return whether the sky of an image may give the effective gain.

    The sky level and scale are the median and the standard deviation of the
    image after iterative three-sigma clipping, without its pixels without
    data (AD-053). AD-047 lets a sky give the gain only when its level is at
    least ``SKY_LEVEL_GUARD`` times its scale; the fit repeats the test with
    the level and scale of the preparation. ``floating_point`` tells whether
    the image is stored in floating point, where areas of exact zeros hold
    no data.
    """
    values = np.asarray(image, dtype=float)
    with_data = values[~no_data_mask(values, floating_point=floating_point)]

    if with_data.size < 2:
        return False

    _, level, scale = sigma_clipped_stats(with_data, sigma=3.0, maxiters=10)

    return bool(
        np.isfinite(level)
        and np.isfinite(scale)
        and scale > 0.0
        and level >= SKY_LEVEL_GUARD * scale
    )


def _cutout_config(mode: str, *, fixed_size: int | None) -> dict[str, Any]:
    """Build a standard cutout configuration."""
    mode = str(mode).strip().lower()

    if mode == "auto":
        if fixed_size is not None:
            raise ValueError("fixed_size cannot be supplied when cutout_mode='auto'.")

        return {
            "mode": "auto",
            "initial_factor": 4.0,
            "sky_margin": 20.0,
            "min_size": 100,
            "max_size": None,
        }

    if mode == "fixed":
        if fixed_size is None:
            raise ValueError("fixed_size is required when cutout_mode='fixed'.")

        fixed_size = int(fixed_size)

        if fixed_size <= 0:
            raise ValueError("fixed_size must be positive.")

        return {"mode": "fixed", "size": fixed_size}

    raise ValueError("cutout_mode must be 'auto' or 'fixed'.")


def _empirical_psf_config(
    *,
    max_peak: float | None = None,
    min_peak: float | None = None,
    point_source_screen: str | None = None,
) -> dict[str, Any]:
    """Build empirical-PSF configuration without unit assumptions.

    FITS saturation keywords are intentionally not converted into a
    maximum-peak threshold. Production configurations must explicitly set
    that threshold after resolving its units against the science image;
    ``max_peak`` carries that explicit declaration when the caller makes it,
    and ``min_peak`` the floor on the peak of the stars, in the same units.
    The point-source screen of the stars is always written, the default
    rule when ``point_source_screen`` is None, so the configuration does not
    depend on a default that a later version could change.
    """
    candidate_selection: dict[str, Any] = {}

    if min_peak is not None:
        candidate_selection["min_peak"] = min_peak

    if max_peak is not None:
        candidate_selection["max_peak"] = max_peak

    candidate_selection["point_source_screen"] = (
        DEFAULT_POINT_SOURCE_SCREEN
        if point_source_screen is None
        else point_source_screen
    )

    return {
        "type": "empirical",
        "empirical": {"candidate_selection": candidate_selection},
    }


def _normalize_point_source_screen(rule: Any) -> str | None:
    """Validate a declared point-source screen of the PSF stars."""
    if rule is None:
        return None

    if not isinstance(rule, str) or rule not in POINT_SOURCE_SCREEN_RULES:
        raise ValueError(
            f"psf_point_source_screen must be one of {list(POINT_SOURCE_SCREEN_RULES)}"
            f" or None, not {rule!r}."
        )

    return rule


def _normalize_psf_peak(peak: Any, *, name: str) -> float | None:
    """Normalize an explicit limit on the peak of the PSF candidates.

    Finiteness and sign are enforced by configuration resolution; this
    helper only rejects non-numeric values and converts NumPy scalars into a
    YAML-serializable float.
    """
    if peak is None:
        return None

    if isinstance(peak, bool) or not isinstance(peak, Real):
        raise TypeError(f"{name} must be a real number in science-image units.")

    return float(peak)


def _normalize_background_config(
    background: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Normalize an explicit residual-background declaration.

    The declaration names the background model and supplies a typed prior for
    every parameter that model samples, so no default prior silently
    completes it. Background priors are in science-image units.
    """
    if background is None:
        return None

    if not isinstance(background, Mapping):
        raise TypeError("background must be a mapping or None.")

    unknown_keys = sorted(set(background) - {"model", "priors"})

    if unknown_keys:
        raise ValueError(
            f"Unsupported background entries: {unknown_keys}. "
            "Available entries: ['model', 'priors']."
        )

    if "model" not in background or "priors" not in background:
        raise ValueError("background must declare both 'model' and 'priors'.")

    model = str(background["model"]).strip().lower()

    parameter_names = background_parameter_names(model)

    priors = background["priors"]

    if not isinstance(priors, Mapping):
        raise TypeError("background['priors'] must be a mapping.")

    if "sky" in priors:
        raise ValueError(
            "background['priors']['sky'] is not a supported prior name: "
            "the residual background level is 'background_level'."
        )

    declared = set(priors)
    expected = set(parameter_names)

    if declared != expected:
        raise ValueError(
            f"Background model {model!r} requires priors for exactly "
            f"{sorted(expected)}; received {sorted(declared)}."
        )

    normalized_priors: dict[str, dict[str, Any]] = {}

    for name in parameter_names:
        prior_config = priors[name]

        if not isinstance(prior_config, Mapping):
            raise TypeError(f"Background prior for {name!r} must be a mapping.")

        prior_mapping = dict(prior_config)

        parse_prior_config(prior_mapping)

        normalized_priors[name] = prior_mapping

    return {"model": model, "priors": normalized_priors}


PIXEL_FWHM_SQUARED = 8.0 * math.log(2.0) / 12.0
"""What a square pixel of unit side adds to the squared FWHM of a Gaussian of
the same second moment, about 0.462 px^2: the pixel adds 1/12 px^2 to the
variance along each axis, and the squared FWHM is 8 ln 2 times the
variance."""


def _gaussian_psf_config(
    observation: Observation,
    *,
    pixel_scale: float | None,
    gaussian_fwhm_pixels: float | None,
) -> tuple[dict[str, Any], str | None]:
    """Build an explicitly requested Gaussian-PSF configuration.

    ``psf.gaussian.fwhm`` is the FWHM of the Gaussian before the pixel. An
    explicit ``gaussian_fwhm_pixels`` is written as given. The FWHM of the
    header describes the point sources of the image, which include the
    pixel, so it is converted to the Gaussian before the pixel of the same
    second moment, ``sqrt(F**2 - PIXEL_FWHM_SQUARED)`` px; a header FWHM of
    at most ``sqrt(PIXEL_FWHM_SQUARED)``, 0.68 px, cannot include the pixel
    and is refused.

    Returns
    -------
    dict
        The ``psf`` section.
    str or None
        For a FWHM converted from the header, a note that states both values,
        which the written configuration carries as a comment; None for an
        explicit FWHM.
    """
    if gaussian_fwhm_pixels is not None:
        fwhm_pixels = _finite_positive(gaussian_fwhm_pixels)

        if fwhm_pixels is None:
            raise ValueError("gaussian_fwhm_pixels must be finite and positive.")

        return {"type": "gaussian", "gaussian": {"fwhm": float(fwhm_pixels)}}, None

    header_fwhm = resolve_seeing_fwhm_pixels(
        observation.metadata, pixel_scale_arcsec=pixel_scale
    )

    if header_fwhm is None:
        reading = observation.metadata.header_reading

        if reading is not None and reading["psf_fwhm"].status == "ambiguous":
            reason = "the FITS FWHM unit is unresolved"
        else:
            reason = "no explicitly convertible FITS FWHM is available"

        raise ValueError(
            "Gaussian PSF generation requires gaussian_fwhm_pixels "
            f"because {reason}."
        )

    header_fwhm = float(header_fwhm)

    if header_fwhm**2 <= PIXEL_FWHM_SQUARED:
        raise ValueError(
            f"The FWHM of the FITS header, {header_fwhm:.6g} px, is at most "
            f"{math.sqrt(PIXEL_FWHM_SQUARED):.2f} px, the FWHM that the pixel "
            "alone gives a point source, so it cannot be the FWHM of a point "
            "source of the image, which includes the pixel. Give "
            "gaussian_fwhm_pixels, the FWHM of the Gaussian before the pixel."
        )

    fwhm_pixels = math.sqrt(header_fwhm**2 - PIXEL_FWHM_SQUARED)
    metadata = observation.metadata
    header_text = f"{header_fwhm:.6g} px"

    if metadata.seeing_fwhm_unit == "arcsec":
        header_text = (
            f"{float(metadata.seeing_fwhm):.6g} arcsec, {header_fwhm:.6g} px at "
            f"{float(pixel_scale):.6g} arcsec per pixel"
        )

    note = (
        "psf.gaussian.fwhm is the FWHM of the Gaussian before the pixel, "
        f"{fwhm_pixels:.6g} px. The FWHM of the FITS header, {header_text}, "
        "includes the pixel, so it was converted to "
        f"sqrt({header_fwhm:.6g}**2 - 0.462) px."
    )

    return {"type": "gaussian", "gaussian": {"fwhm": fwhm_pixels}}, note


def _python_scalars(value: Any) -> Any:
    """Return ``value`` with every NumPy scalar replaced by its Python scalar.

    A bound computed with NumPy, such as ``np.sqrt(1e14)``, is a NumPy scalar,
    which YAML cannot write. Its Python scalar holds the same value, so the
    configuration is validated and written with the numbers as given.
    """
    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, Mapping):
        return {key: _python_scalars(item) for key, item in value.items()}

    if isinstance(value, list):
        return [_python_scalars(item) for item in value]

    if isinstance(value, tuple):
        return tuple(_python_scalars(item) for item in value)

    return value


def _yaml_text(config: Mapping[str, Any], *, psf_note: str | None = None) -> str:
    """Return the YAML text of one configuration.

    A note on the PSF, such as the conversion of the FWHM of the header, is
    written as a comment above the ``psf`` section.
    """
    text = yaml.safe_dump(dict(config), sort_keys=False)

    if psf_note is None:
        return text

    lines = text.splitlines(keepends=True)
    index = lines.index("psf:\n")
    wrapped = textwrap.wrap(
        psf_note, 86, break_long_words=False, break_on_hyphens=False
    )
    comment = "".join(f"# {line}\n" for line in wrapped)

    return "".join(lines[:index]) + comment + "".join(lines[index:])


def _write_text_atomically(path: Path, text: str) -> None:
    """Write a text file in one step, as ``write_json_atomic`` does.

    The text goes to a temporary file in the destination directory, which
    then replaces ``path``, so a failure never leaves a truncated file and
    keeps an earlier file at ``path`` as it was.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_yaml(
    path: Path, config: Mapping[str, Any], *, psf_note: str | None = None
) -> None:
    """Write one YAML configuration, serialized in full before any write."""
    _write_text_atomically(path, _yaml_text(config, psf_note=psf_note))


def _normalize_sampler_config(
    sampler: str | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Normalize a public sampler specification."""
    if sampler is None:
        return None

    if isinstance(sampler, str):
        name = sampler.strip().lower()

        if not name:
            raise ValueError("sampler must be a non-empty string.")

        return {"name": name}

    if not isinstance(sampler, Mapping):
        raise TypeError("sampler must be a string, mapping, or None.")

    config = deepcopy(dict(sampler))

    if "name" in config:
        name = str(config["name"]).strip().lower()

        if not name:
            raise ValueError("sampler.name must be non-empty.")

        config["name"] = name

    return config


def _normalize_model_priors(
    priors: Mapping[str, Any] | None,
    model_name: str,
) -> dict[str, dict[str, Any]]:
    """Normalize explicit scientific model-prior overrides.

    Each prior must parse, and its name must be one that ``model_name``
    reads (see :func:`baymorph.pipeline.config.validate_prior_names`), so
    that no configuration is written with a prior that would have no effect.
    """
    if priors is None:
        return {}

    if not isinstance(priors, Mapping):
        raise TypeError("model_priors must be a mapping.")

    normalized: dict[str, dict[str, Any]] = {}

    for parameter_name, prior_config in priors.items():
        name = str(parameter_name).strip()

        if not name:
            raise ValueError("Model-prior parameter names must be non-empty.")

        if not isinstance(prior_config, Mapping):
            raise TypeError(f"Prior configuration for {name!r} must be a mapping.")

        prior_mapping = dict(prior_config)
        relative_to = prior_mapping.get("relative_to")
        references = None

        if relative_to == "target_x":
            references = {"target_x": 0.0}
        elif relative_to == "target_y":
            references = {"target_y": 0.0}

        parse_prior_config(prior_mapping, references=references)

        normalized[name] = prior_mapping

    validate_prior_names(model_name, normalized)

    return normalized


def make_config_from_fits(
    fits_path: str | Path,
    *,
    target_position: TargetPosition | None = None,
    hdu: int | str | None = None,
    calibration: Mapping[str, Any] | None = None,
    region: str | Mapping[str, Any] | None = None,
    output_path: str | Path | None = None,
    object_name: str | None = None,
    model_name: str = "single_sersic",
    model_priors: Mapping[str, Any] | None = None,
    likelihood: Mapping[str, Any] | None = None,
    background: Mapping[str, Any] | None = None,
    sampler: str | Mapping[str, Any] | None = "nautilus",
    outputs_root: str | Path = "runs",
    overwrite: bool = False,
    cutout_mode: str = "auto",
    fixed_size: int | None = None,
    psf_type: str = "empirical",
    gaussian_fwhm_pixels: float | None = None,
    psf_max_peak: float | None = None,
    psf_min_peak: float | None = None,
    psf_point_source_screen: str | None = None,
    preparation: Mapping[str, Any] | None = None,
    _require_complete_priors: bool = True,
    _psf_notes: list[str] | None = None,
) -> dict[str, Any]:
    """Create a runnable BayMorph configuration from one FITS image.

    Parameters
    ----------
    fits_path : str or pathlib.Path
        Input two-dimensional astronomical FITS image.
    target_position : mapping, sequence, or {"center"}
        Explicit target-identification seed. The value ``"center"`` requests
        the detector centre and does not imply automatic target discovery.
        A position in pixels of the whole image, zero-based, must lie inside
        the image: from -0.5 to its size minus 0.5 on each axis.
        A mapping with ``ra`` and ``dec`` gives the target on the sky
        (ICRS), in degrees or as texts with their units; it is converted
        through the celestial WCS of the header and written to
        ``data.target_position`` in pixels of the whole image, rounded to
        0.01 pixel.
    hdu : int or str, optional
        Index or ``EXTNAME`` of the HDU that holds the image, written to
        ``data.hdu``. By default BayMorph selects it as
        :meth:`baymorph.core.image.ImageData.from_fits` describes, and the
        configuration does not record it.
    calibration : mapping, optional
        Calibration quantities declared where the header does not give them,
        or gives them wrongly, written to ``data.calibration`` (AD-053): any
        of ``image_unit``, ``zeropoint``, ``photometric_system``,
        ``exposure_time``, ``gain`` and ``saturation``. The image is opened
        with them, so the metadata the configuration reads, such as the
        FWHM of a Gaussian PSF, follow the declarations. The configuration
        records the block only when it declares something.
    region : None, "whole" or mapping, optional
        Working region of the image (AD-053), written to ``data.region``
        when given: ``"whole"`` for the whole image, or ``{"size": side}``
        for a square of ``side`` arcsec about the target. By default the
        configuration records nothing, and BayMorph reads the whole image
        when no side exceeds 4096 pixels, otherwise a square of 4096 pixels
        about the target. The image is opened within that region, so the
        sky that decides whether the gain can be measured is the sky of the
        region.
    output_path : str or pathlib.Path, optional
        YAML path to write. If omitted, no file is written.
    object_name : str, optional
        Analysis object name. The FITS filename stem is used by default.
    likelihood : mapping, optional
        Explicit likelihood configuration. If omitted, BayMorph uses the
        standard single-observation likelihood configuration.
    background : mapping, optional
        Explicit residual-background declaration with keys ``model``
        (``"constant"`` or ``"plane"``) and ``priors``, a typed prior for
        exactly the parameters that model samples. Written under
        ``fit.background``. Priors are in science-image units. If omitted,
        BayMorph uses its default constant-background prior, whose bounds
        are not scaled to the image units.
    outputs_root : str or pathlib.Path, default="runs"
        BayMorph output root.
    overwrite : bool, default=False
        Whether BayMorph products may overwrite existing run products.
    cutout_mode : {"auto", "fixed"}, default="auto"
        Image-cutout strategy.
    fixed_size : int, optional
        Fixed cutout size. Required only for ``cutout_mode="fixed"``.
    psf_type : {"empirical", "gaussian"}, default="empirical"
        PSF strategy.
    gaussian_fwhm_pixels : float, optional
        FWHM of the Gaussian PSF before the pixel, in detector pixels,
        written as given. When Gaussian mode is requested and this value is
        omitted, BayMorph uses FITS FWHM metadata only when its unit is
        explicitly declared as pixels, or as arcseconds with a valid
        celestial pixel scale. That FWHM describes the point sources of the
        image, which include the pixel, so BayMorph writes
        ``sqrt(F**2 - 0.462)`` px for a header FWHM of ``F`` px, the Gaussian
        before the pixel of the same second moment, and states both values
        in a comment above the ``psf`` section of the written file; a header
        FWHM of at most 0.68 px is refused.
    psf_max_peak : float, optional
        Explicit upper limit on the peak pixel of empirical-PSF candidate
        stars, in science-image units. It is the caller's decision after
        resolving the detector saturation level against the image units;
        FITS saturation keywords are never converted automatically. Valid
        only with ``psf_type="empirical"``. If omitted, BayMorph uses its
        default ceiling, which is not unit-checked against the image.
    psf_min_peak : float, optional
        Explicit lower limit on the peak pixel of empirical-PSF candidate
        stars, in science-image units. Valid only with
        ``psf_type="empirical"``. If omitted, BayMorph uses its default
        floor, which is not unit-checked against the image;
        :class:`baymorph.ObservationAdvisor` proposes one from the noise of
        the image.
    psf_point_source_screen : {"size_sequence_v1", "none"}, optional
        Screen of the empirical-PSF candidates, written to
        ``psf.empirical.candidate_selection.point_source_screen``:
        ``"size_sequence_v1"``, the default, keeps the candidates that form
        the stellar sequence of their sizes; ``"none"`` selects them by shape
        only, so galaxies, cosmic rays and hot pixels can enter the PSF.
        Valid only with ``psf_type="empirical"``.
    preparation : mapping, optional
        Explicit ``preparation`` section, such as the masking rule or the
        estimator of the sky correlation, written as given and validated by
        the configuration layer. If omitted, the preparation defaults apply.

    Returns
    -------
    dict
        Minimal user-facing BayMorph configuration.

    Notes
    -----
    This function does not estimate morphology parameters or construct priors
    from image data. Model priors remain controlled by the normal BayMorph
    configuration layer.

    The target position is intentionally explicit because it identifies which
    detected source BayMorph should analyse. Using ``"center"`` is therefore
    an explicit assumption by the caller, not target detection.
    """
    fits_path = Path(fits_path)

    if not fits_path.exists():
        raise FileNotFoundError(f"FITS file not found: {fits_path}")

    declarations = validate_declarations(calibration)
    region = validate_region(region)
    normalized_target = _normalize_target_position(target_position)
    observation = open_observation(
        fits_path,
        hdu=hdu,
        declarations=declarations,
        region=RegionRequest.of(region, target=normalized_target),
    )

    if isinstance(normalized_target, SkyPosition):
        x, y = normalized_target.pixel(observation.metadata)
        normalized_target = {"x": round(x, 2), "y": round(y, 2)}
    elif isinstance(normalized_target, dict):
        _require_target_inside_image(
            normalized_target,
            width=int(observation.metadata.width),
            height=int(observation.metadata.height),
        )

    resolved_name = fits_path.stem if object_name is None else str(object_name).strip()

    if not resolved_name:
        raise ValueError("object_name must be non-empty.")

    pixel_scale = _finite_positive(observation.metadata.pixel_scale)

    cutout = _cutout_config(cutout_mode, fixed_size=fixed_size)

    normalized_psf_type = str(psf_type).strip().lower()

    normalized_max_peak = _normalize_psf_peak(psf_max_peak, name="psf_max_peak")
    normalized_min_peak = _normalize_psf_peak(psf_min_peak, name="psf_min_peak")
    normalized_screen = _normalize_point_source_screen(psf_point_source_screen)

    psf_note = None

    if normalized_psf_type == "empirical":
        psf = _empirical_psf_config(
            max_peak=normalized_max_peak,
            min_peak=normalized_min_peak,
            point_source_screen=normalized_screen,
        )

    elif normalized_psf_type == "gaussian":
        for name, value in (
            ("psf_max_peak", normalized_max_peak),
            ("psf_min_peak", normalized_min_peak),
            ("psf_point_source_screen", normalized_screen),
        ):
            if value is not None:
                raise ValueError(
                    f"{name} applies only to psf_type='empirical': a "
                    "Gaussian PSF selects no candidate stars."
                )

        psf, psf_note = _gaussian_psf_config(
            observation,
            pixel_scale=pixel_scale,
            gaussian_fwhm_pixels=gaussian_fwhm_pixels,
        )

    else:
        raise ValueError("psf_type must be 'empirical' or 'gaussian'.")

    model_name = str(model_name).strip()

    if not model_name:
        raise ValueError("model_name must be non-empty.")

    sampler_config = _normalize_sampler_config(sampler)

    normalized_model_priors = _normalize_model_priors(model_priors, model_name)

    if preparation is not None and not isinstance(preparation, Mapping):
        raise TypeError("preparation must be a mapping or None.")

    fit_config: dict[str, Any] = {"models": [model_name]}

    if normalized_model_priors:
        fit_config["priors"] = {model_name: normalized_model_priors}

    if likelihood is not None:
        if not isinstance(likelihood, Mapping):
            raise TypeError("likelihood must be a mapping or None.")

        fit_config["likelihood"] = deepcopy(dict(likelihood))
    elif image_sky_gives_the_gain(
        observation.image.data, floating_point=observation.image.floating_point
    ):
        # AD-047: the measured sky is written only when the image passes the
        # guard; otherwise the gain stays undeclared and the fit refuses to
        # start until it is declared.
        fit_config["likelihood"] = {
            "type": "correlated_gaussian",
            "effective_gain": {"source": "measured_sky"},
        }

    normalized_background = _normalize_background_config(background)

    if normalized_background is not None:
        fit_config["background"] = normalized_background

    if sampler_config is not None:
        fit_config["sampler"] = sampler_config

    config: dict[str, Any] = {
        "object": {"name": resolved_name},
        "data": {
            "image_path": str(fits_path),
            **({} if hdu is None else {"hdu": hdu}),
            **({"calibration": declarations} if declarations else {}),
            **({} if region is None else {"region": region}),
            "pixel_scale": pixel_scale,
            "target_position": normalized_target,
            "cutout": cutout,
        },
        "outputs": {"root": str(Path(outputs_root)), "overwrite": bool(overwrite)},
        **({} if preparation is None else {"preparation": deepcopy(dict(preparation))}),
        "psf": psf,
        "fit": fit_config,
    }

    config = _python_scalars(config)
    resolved = resolve_config(config)

    if _require_complete_priors:
        validate_fit_priors(resolved)

    if output_path is not None:
        serialized_config = deepcopy(config)

        serialized_config["data"]["image_path"] = str(fits_path.resolve())

        serialized_outputs_root = Path(outputs_root)

        if not serialized_outputs_root.is_absolute():
            serialized_outputs_root = Path.cwd() / serialized_outputs_root

        serialized_config["outputs"]["root"] = str(serialized_outputs_root.resolve())

        _write_yaml(Path(output_path), serialized_config, psf_note=psf_note)

        config = serialized_config

    # A caller that writes the file itself, or reports it, receives the note.
    if _psf_notes is not None and psf_note is not None:
        _psf_notes.append(psf_note)

    return config


def _normalize_observations(observations: Mapping[str, str | Path]) -> dict[str, Path]:
    """Validate and normalize a multi-observation FITS mapping."""
    if not isinstance(observations, Mapping) or not observations:
        raise ValueError("observations must be a non-empty mapping.")

    normalized: dict[str, Path] = {}

    for name, fits_path in observations.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Observation identifiers must be non-empty strings.")

        path = Path(fits_path)

        if not path.exists():
            raise FileNotFoundError(
                f"FITS file not found for observation '{name}': {path}"
            )

        normalized[name] = path

    return normalized


def _normalize_target_positions(
    target_positions: Mapping[str, TargetPosition],
    *,
    observation_names: tuple[str, ...],
) -> dict[str, TargetPosition]:
    """Require exactly one explicit target seed per observation."""
    if not isinstance(target_positions, Mapping):
        raise TypeError("target_positions must be a mapping.")

    supplied = set(target_positions)
    expected = set(observation_names)

    if supplied != expected:
        missing = sorted(expected.difference(supplied))
        extra = sorted(supplied.difference(expected))

        raise ValueError(
            "target_positions must define exactly the configured "
            f"observations. Missing: {missing}. Extra: {extra}."
        )

    return {name: target_positions[name] for name in observation_names}


def _normalize_observation_options(
    observation_options: Mapping[str, Mapping[str, Any]] | None,
    *,
    observation_names: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Normalize optional per-observation configuration overrides."""
    if observation_options is None:
        return {name: {} for name in observation_names}

    if not isinstance(observation_options, Mapping):
        raise TypeError("observation_options must be a mapping.")

    unknown_observations = sorted(
        set(observation_options).difference(observation_names)
    )

    if unknown_observations:
        raise ValueError(
            "observation_options contains unknown observation identifiers: "
            f"{unknown_observations}."
        )

    normalized = {name: {} for name in observation_names}

    for name, options in observation_options.items():
        if not isinstance(options, Mapping):
            raise TypeError(f"Options for observation '{name}' must be a mapping.")

        unknown_keys = sorted(set(options).difference(_OBSERVATION_OPTION_KEYS))

        if unknown_keys:
            raise ValueError(
                f"Unsupported options for observation '{name}': " f"{unknown_keys}."
            )

        normalized[name] = dict(options)

    return normalized


def _safe_observation_config_filename(observation_name: str) -> str:
    """Return a filesystem-safe YAML filename for one observation."""
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", observation_name).strip("._")

    if not stem:
        stem = "observation"

    return f"{stem}.yaml"


def _observation_config_paths(
    observation_names: tuple[str, ...], *, output_dir: Path, joint_path: Path
) -> dict[str, Path]:
    """Return observation YAML paths that collide with no other YAML path.

    The joint YAML is written last, so a path shared with it would lose the
    configuration of that observation. Paths that differ only in case are
    the same file on a case-insensitive file system, so they collide too.
    """
    paths = {
        name: (output_dir / _safe_observation_config_filename(name))
        for name in observation_names
    }

    filenames = [path.name for path in paths.values()]

    if len(filenames) != len(set(filenames)):
        raise ValueError(
            "Observation identifiers produce colliding configuration "
            "filenames. Rename the affected observation identifiers."
        )

    joint = str(joint_path.resolve()).casefold()

    for name, path in paths.items():
        if str(path.resolve()).casefold() == joint:
            raise ValueError(
                f"The configuration file of observation '{name}', {path}, is "
                f"the joint configuration file {joint_path}, which would replace "
                "it. Rename the observation, or choose another joint_output_path."
            )

    return paths


def _validate_sky_frame_wcs(observations: Mapping[str, Path]) -> None:
    """Require a WCS for every sky-frame observation."""
    for name, fits_path in observations.items():
        if read_observation_metadata(fits_path).wcs is None:
            raise ValueError(
                "Sky-frame multi-observation configuration requires a "
                f"valid WCS for observation '{name}'."
            )


def _relative_config_path(path: Path, *, joint_directory: Path) -> str:
    """Return a YAML path relative to the declaring joint configuration."""
    relative = os.path.relpath(path, start=joint_directory)

    return Path(relative).as_posix()


def make_multi_observation_config(
    observations: Mapping[str, str | Path],
    *,
    target_positions: Mapping[str, TargetPosition],
    parameters: Mapping[str, Any],
    output_dir: str | Path,
    joint_output_path: str | Path | None = None,
    analysis_name: str = "joint_analysis",
    model_name: str = "single_sersic",
    parameter_frame: str = "sky",
    background_model: str = "constant",
    sampler: str | Mapping[str, Any] | None = "nautilus",
    likelihood: Mapping[str, Any] | None = None,
    outputs_root: str | Path = "runs",
    overwrite: bool = False,
    observation_options: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate observation YAML files and one joint BayMorph configuration.

    Parameters
    ----------
    observations : mapping
        Mapping from opaque user-defined observation identifiers to FITS
        image paths.
    target_positions : mapping
        Explicit target-identification seed for every observation.
    parameters : mapping
        Complete multi-observation parameter specification. Coupling and
        typed priors must be declared explicitly for every model parameter.
    output_dir : str or pathlib.Path
        Directory in which individual observation YAML files are written.
    joint_output_path : str or pathlib.Path, optional
        Joint YAML path. Defaults to ``output_dir / "joint.yaml"``. It must
        differ from the YAML path of every observation, so an observation
        whose identifier gives ``joint.yaml`` needs another joint path.
    analysis_name : str, default="joint_analysis"
        Name of the joint analysis output tree.
    model_name : str, default="single_sersic"
        Registered BayMorph morphology model.
    parameter_frame : {"sky", "detector"}, default="sky"
        Inferential parameter frame. Sky coordinates are preferred for
        heterogeneous native-grid observations of the same object.
    background_model : {"constant", "plane"}, default="constant"
        Residual-background family fitted independently in every
        observation. ``parameters`` must declare its parameters with
        independent coupling (AD-044).
    sampler : mapping, optional
        Explicit inference-backend configuration. If omitted, the standard
        resolved BayMorph sampler configuration is reused.
    likelihood : mapping, optional
        Joint image-likelihood configuration, which holds no effective gain.
        The default is the normalized correlated Gaussian likelihood. Only an
        observation without a likelihood of its own takes it; an entry that
        differs from the one an observation uses is refused.
    outputs_root : str or pathlib.Path, default="runs"
        Shared output root for observation preparation and joint products.
    overwrite : bool, default=False
        Default overwrite policy for individual observation products.
    observation_options : mapping, optional
        Per-observation overrides accepted by ``make_config_from_fits``:
        ``object_name``, ``overwrite``, ``cutout_mode``, ``fixed_size``,
        ``psf_type``, ``gaussian_fwhm_pixels``, ``psf_point_source_screen``,
        and ``likelihood``.

    Returns
    -------
    dict
        Joint multi-observation configuration.

    Notes
    -----
    Observation identifiers remain opaque and are never interpreted as bands,
    instruments, filters, or epochs.

    The function does not estimate morphological priors from the image data.
    Parameter coupling and prior distributions are supplied explicitly through
    ``parameters``.

    When ``parameter_frame="sky"``, every FITS observation must contain a
    valid WCS because the production inference problem transforms the shared
    physical geometry onto each native detector grid.
    """
    normalized_observations = _normalize_observations(observations)

    observation_names = tuple(normalized_observations)

    normalized_targets = _normalize_target_positions(
        target_positions, observation_names=observation_names
    )

    normalized_options = _normalize_observation_options(
        observation_options, observation_names=observation_names
    )

    if not isinstance(parameters, Mapping):
        raise TypeError("parameters must be a mapping.")

    analysis_name = str(analysis_name).strip()

    if not analysis_name:
        raise ValueError("analysis_name must be non-empty.")
    model_name = str(model_name).strip()

    if not model_name:
        raise ValueError("model_name must be non-empty.")

    normalized_sampler = _normalize_sampler_config(sampler)

    parameter_frame = str(parameter_frame).strip().lower()

    if parameter_frame not in {"sky", "detector"}:
        raise ValueError("parameter_frame must be 'sky' or 'detector'.")

    if parameter_frame == "sky":
        _validate_sky_frame_wcs(normalized_observations)

    # The paths written are absolute, as in the file of one image, so that the
    # fit finds the images wherever it is run from.
    outputs_root = Path(outputs_root).expanduser().resolve()
    output_dir = Path(output_dir)

    joint_path = (
        output_dir / "joint.yaml"
        if joint_output_path is None
        else Path(joint_output_path)
    )

    observation_paths = _observation_config_paths(
        observation_names, output_dir=output_dir, joint_path=joint_path
    )

    observation_configs: dict[str, dict[str, Any]] = {}

    psf_notes: dict[str, str | None] = {}

    for name in observation_names:
        options = normalized_options[name]
        notes: list[str] = []

        observation_configs[name] = make_config_from_fits(
            normalized_observations[name],
            target_position=normalized_targets[name],
            object_name=options.get("object_name"),
            model_name=model_name,
            likelihood=options.get("likelihood"),
            sampler=normalized_sampler,
            _require_complete_priors=False,
            _psf_notes=notes,
            outputs_root=outputs_root,
            overwrite=bool(options.get("overwrite", overwrite)),
            cutout_mode=str(options.get("cutout_mode", "auto")),
            fixed_size=options.get("fixed_size"),
            psf_type=str(options.get("psf_type", "empirical")),
            gaussian_fwhm_pixels=options.get("gaussian_fwhm_pixels"),
            psf_point_source_screen=options.get("psf_point_source_screen"),
        )
        observation_configs[name]["data"]["image_path"] = str(
            normalized_observations[name].resolve()
        )
        psf_notes[name] = notes[0] if notes else None

    object_names = [config["object"]["name"] for config in observation_configs.values()]

    if len(object_names) != len(set(object_names)):
        raise ValueError(
            "Individual observation configurations must have distinct "
            "object names so their preparation products do not collide. "
            "Use observation_options to provide explicit object_name values."
        )

    if normalized_sampler is None:
        first_config = observation_configs[observation_names[0]]

        resolved_first = resolve_config(first_config)

        sampler_config = deepcopy(resolved_first["fit"]["sampler"])

    else:
        sampler_config = deepcopy(normalized_sampler)

    if likelihood is None:
        # Each observation declares its own effective gain (AD-047).
        likelihood_config = {
            "type": "correlated_gaussian",
            "include_normalization": True,
        }

    else:
        if not isinstance(likelihood, Mapping):
            raise TypeError("likelihood must be a mapping.")

        likelihood_config = deepcopy(dict(likelihood))

    joint_config: dict[str, Any] = {
        "observations": {
            name: {
                "config_path": _relative_config_path(
                    observation_paths[name], joint_directory=joint_path.parent
                )
            }
            for name in observation_names
        },
        "outputs": {"root": str(outputs_root), "analysis_name": analysis_name},
        "fit": {
            "models": [str(model_name)],
            "likelihood": likelihood_config,
            "background": {"model": str(background_model).strip().lower()},
            "sampler": sampler_config,
            "multi_observation": {
                "parameter_frame": parameter_frame,
                "parameters": deepcopy(dict(parameters)),
            },
        },
    }

    joint_config = _python_scalars(joint_config)

    # Validate the complete statistical contract before creating any YAML file.
    layout = build_multi_observation_parameter_layout(joint_config)

    for name, observation_config in observation_configs.items():
        if "likelihood" in observation_config["fit"]:
            _require_joint_likelihood_used(
                likelihood_config,
                resolve_config(observation_config)["fit"]["likelihood"],
                observation=name,
            )

    # The priors must keep the validated domains of the PSF of each
    # observation, as when the joint configuration is read.
    validate_multi_observation_psf_domains(
        observation_configs, layout, model_name=model_name
    )
    _warn_untested_gaussian_fwhms(observation_configs)

    # Serialize every file before writing any, so a value that YAML cannot
    # write leaves no partial set of configurations.
    documents = [
        (
            observation_paths[name],
            _yaml_text(observation_configs[name], psf_note=psf_notes[name]),
        )
        for name in observation_names
    ]
    documents.append((joint_path, _yaml_text(joint_config)))

    for path, text in documents:
        _write_text_atomically(path, text)

    # Verify that all relative paths are consumable from the joint YAML.
    resolve_multi_observation_observation_configs(
        joint_config, base_dir=joint_path.parent
    )

    return joint_config
