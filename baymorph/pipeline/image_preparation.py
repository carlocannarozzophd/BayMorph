"""Image-preparation workflows for real BayMorph FITS images."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from scipy.ndimage import distance_transform_edt

from baymorph.core.background import (
    estimate_background_constant,
    estimate_background_photutils,
    subtract_background,
)
from baymorph.core.detection import (
    DetectionResult,
    detect_sources_segmentation,
    segments_above_level,
)
from baymorph.core.noise import estimate_noise_map, make_constant_noise_map
from baymorph.core import (
    build_fitting_mask,
    load_external_mask,
    negative_outlier_mask,
    no_data_mask,
    union,
)
from baymorph.core.mask import NO_DATA_MIN_ZERO_PIXELS
from baymorph.core.image import WorkingRegion
from baymorph.core.observation import Observation
from baymorph.core.sky import (
    PlateauResult,
    RadialProfile,
    SkyRegion,
    build_elliptical_radius_map,
    build_sky_region,
)
from baymorph.pipeline.checkpoint_signing import write_json_atomic as _write_json_atomic
from baymorph.pipeline.config import (
    DEFAULT_CONFIG,
    default_contaminant_growth_pixels,
    load_resolved_config,
    resolve_runtime_config,
)
from baymorph.pipeline.config_maker import _require_target_inside_image
from baymorph.pipeline.cutout import (
    CutoutDefinition,
    resolve_cutout,
    resolve_plateau_cutout,
    resolve_preliminary_auto_cutout,
    validate_plateau_cutout_containment,
)
from baymorph.pipeline.observation_metadata import observation_metadata_dict
from baymorph.pipeline.opening import (
    open_configured_observation,
    region_request_message,
)
from baymorph.pipeline.outputs import (
    make_output_tree,
    pipeline_paths,
    save_resolved_config,
)
from baymorph.pipeline.preparation_steps import (
    AutoCutoutResult,
    TargetGeometry,
    build_target_radial_profile,
    estimate_target_geometry_from_image,
    estimate_target_sky,
)
from baymorph.pipeline.prepared_identity import (
    build_prepared_input_identity,
    file_content_identity,
    validate_prepared_input_identity,
)
from baymorph.pipeline.runtime_report import (
    build_image_preparation_runtime,
    build_runtime_report,
    save_runtime_report,
)
from baymorph.pipeline.segmentation import select_segment_near_position

_PREPARATION_BUNDLE_SCHEMA_VERSION = 1
_PREPARATION_MANIFEST_NAME = "image_preparation_artifacts.json"
_PREPARATION_COMPLETE_NAME = "IMAGE_PREPARATION_COMPLETE.json"
_PREPARATION_METADATA_NAME = "image_preparation_metadata.json"

_REQUIRED_PREPARATION_ARTIFACTS = frozenset(
    {
        "prepared_image.fits",
        "noise_map.fits",
        "mask.fits",
        "fitting_mask.fits",
        "large_cutout.npy",
        "target_segment.npy",
        "segmentation.npy",
        "automatic_mask.npy",
        "fitting_mask.npy",
        _PREPARATION_METADATA_NAME,
    }
)


@dataclass
class RealFITSPreparation:
    """Prepared real-image products before target-specific masking.

    Parameters
    ----------
    data : ndarray
        Background-subtracted image data.
    background : float
        Estimated scalar background level.
    mask : ndarray of bool
        Automatic source-detection mask.
    noise : ndarray
        Estimated noise map.
    detection : DetectionResult
        Source-detection products.
    """

    data: np.ndarray
    background: float
    mask: np.ndarray
    noise: np.ndarray
    detection: DetectionResult


def _as_finite_image(
    data, *, context: str, no_data: np.ndarray | None = None
) -> np.ndarray:
    """Return a two-dimensional floating-point science image.

    Every pixel must be finite, except the pixels without data ``no_data``
    (AD-053), when given.
    """
    array = np.asarray(data, dtype=float)
    if array.ndim != 2:
        raise ValueError(
            f"Science data for {context} must be two-dimensional; "
            f"received shape {array.shape}."
        )
    invalid = ~np.isfinite(array)
    if no_data is not None:
        no_data = np.asarray(no_data, dtype=bool)
        if no_data.shape != array.shape:
            raise ValueError(
                f"The mask of the pixels without data for {context} has shape "
                f"{no_data.shape}, not the shape {array.shape} of the image."
            )
        invalid &= ~no_data
    if np.any(invalid):
        raise ValueError(
            f"Science data for {context} contain "
            f"{int(np.count_nonzero(invalid))} non-finite pixels. "
            "Resolve non-finite input pixels before image preparation."
        )
    return array


def _resolve_fitting_mask_mode(data_cfg: dict[str, Any]) -> str:
    """Return the configured fitting-mask composition mode."""
    mode = str(data_cfg.get("mask_mode", "union")).strip().lower()
    if mode not in {"union", "exact", "replace"}:
        raise ValueError(
            "Config data.mask_mode must be one of 'union', 'exact', or " "'replace'."
        )
    return mode


def _validate_prepared_arrays(
    *, prepared_data: np.ndarray, noise: np.ndarray, excluded: np.ndarray | None = None
) -> None:
    """Fail before persistence when final inference arrays are invalid.

    The prepared data may be non-finite only where the curated mask
    ``excluded`` excludes them, pixels without data (AD-053).
    """
    invalid = ~np.isfinite(prepared_data)
    if excluded is not None:
        invalid &= ~np.asarray(excluded, dtype=bool)
    if np.any(invalid):
        raise RuntimeError(
            "Background-subtracted fitting data contain non-finite pixels "
            "that the curated mask does not exclude."
        )
    if noise.shape != prepared_data.shape:
        raise RuntimeError(
            "The final noise map shape does not match the prepared image."
        )
    if not np.all(np.isfinite(noise)) or np.any(noise <= 0.0):
        raise RuntimeError(
            "The final noise map must contain only finite positive values."
        )


def _build_geometry_target_segment(
    target_segment: np.ndarray,
    fitting_mask: np.ndarray,
    *,
    contaminant_mask: np.ndarray | None = None,
    fitting_mask_mode: str = "union",
) -> np.ndarray:
    """Build target support after applying the scientific fitting mask.

    The fitting mask controls which pixels enter inference. It does not
    establish semantic ownership of unmasked automatic contaminants.
    Geometry therefore remains anchored to the detected target segment.
    """
    target = np.asarray(target_segment, dtype=bool).copy()

    exclusions = np.asarray(fitting_mask, dtype=bool)

    if target.shape != exclusions.shape:
        raise ValueError("Target and fitting masks must have the same shape.")

    mode = str(fitting_mask_mode).strip().lower()

    if mode not in {"union", "exact", "replace"}:
        raise ValueError(
            "Fitting-mask mode must be one of 'union', 'exact', or " "'replace'."
        )

    if mode in {"exact", "replace"}:
        if contaminant_mask is None:
            raise ValueError(
                "Automatic contaminant support is required to construct "
                "geometry in exact fitting-mask mode."
            )

        contaminants = np.asarray(contaminant_mask, dtype=bool)

        if contaminants.shape != target.shape:
            raise ValueError(
                "Target and automatic contaminant masks must have the same " "shape."
            )

    target &= ~exclusions

    return np.asarray(target, dtype=bool)


def _validate_products_for_persistence(products: PreparedObservation) -> None:
    """Validate persisted preparation products before the first write."""
    # Pixels without data may stay in the cutout where the curated mask
    # excludes them (AD-053).
    curated = products.external_mask
    prepared_data = _as_finite_image(
        products.prepared_data, context="persisted prepared image", no_data=curated
    )
    _validate_prepared_arrays(
        prepared_data=prepared_data,
        noise=np.asarray(products.noise, dtype=float),
        excluded=curated,
    )

    cutout = _as_finite_image(
        products.cutout, context="persisted science cutout", no_data=curated
    )
    if cutout.shape != prepared_data.shape:
        raise ValueError("The science cutout shape must match the prepared image.")

    for name in (
        "automatic_mask",
        "fitting_mask",
        "target_segment",
        "contaminant_mask",
    ):
        mask = build_fitting_mask(getattr(products, name))
        if mask.shape != prepared_data.shape:
            raise ValueError(f"'{name}' shape must match the prepared image.")

    if products.external_mask is not None:
        external_mask = build_fitting_mask(products.external_mask)
        if external_mask.shape != prepared_data.shape:
            raise ValueError("'external_mask' shape must match the prepared image.")

    segmentation = _as_finite_image(
        products.segmentation, context="persisted segmentation"
    )
    if segmentation.shape != prepared_data.shape:
        raise ValueError("The segmentation shape must match the prepared image.")
    if not np.isfinite(float(products.background)):
        raise ValueError("The persisted background level must be finite.")

    expected_prepared = cutout - float(products.background)
    if not np.array_equal(prepared_data, expected_prepared, equal_nan=True):
        raise RuntimeError(
            "The persisted prepared image is not the science cutout minus "
            "the recorded constant background."
        )
    if not np.any(np.asarray(products.target_segment, dtype=bool)):
        raise RuntimeError("The persisted target support contains no pixels.")


def _normalized_cutout_bounds(
    bounds: Mapping[str, Any] | None,
    *,
    source_shape: tuple[int, int],
    cutout_shape: tuple[int, int],
) -> dict[str, int]:
    """Validate persisted cutout bounds against source and cutout shapes."""
    source_ny, source_nx = source_shape

    if bounds is None:
        if cutout_shape != source_shape:
            raise RuntimeError(
                "Saved image-preparation products have no cutout bounds and "
                "do not cover the complete source FITS image."
            )
        return {"xmin": 0, "xmax": source_nx, "ymin": 0, "ymax": source_ny}

    if not isinstance(bounds, Mapping):
        raise RuntimeError("Saved cutout bounds must be a mapping.")

    normalized: dict[str, int] = {}
    for name in ("xmin", "xmax", "ymin", "ymax"):
        value = bounds.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise RuntimeError(f"Saved cutout bound {name!r} must be an integer.")
        normalized[name] = int(value)

    if not (
        0 <= normalized["xmin"] < normalized["xmax"] <= source_nx
        and 0 <= normalized["ymin"] < normalized["ymax"] <= source_ny
    ):
        raise RuntimeError(
            "Saved cutout bounds lie outside the current source FITS image."
        )

    expected_shape = (
        normalized["ymax"] - normalized["ymin"],
        normalized["xmax"] - normalized["xmin"],
    )
    if expected_shape != cutout_shape:
        raise RuntimeError(
            "Saved cutout bounds do not match the persisted cutout shape."
        )
    return normalized


def _validate_products_against_current_sources(
    config: Mapping[str, Any],
    products: PreparedObservation,
    *,
    observation: Observation | None = None,
) -> None:
    """Verify cutout and mask semantics against immutable current sources."""
    if observation is None:
        observation = open_configured_observation(config["data"], declarations=False)

    region = observation.image.region
    current_region = None if region is None else region.as_dict()

    if products.working_region != current_region:
        raise RuntimeError(
            "Persisted working region does not match the working region of "
            "the current configuration and source FITS image."
        )

    # The source may hold pixels without data anywhere, and the cutout where
    # the curated mask excludes them (AD-053).
    source = np.asarray(observation.image.data, dtype=float)
    cutout = _as_finite_image(
        products.cutout,
        context="persisted source cutout",
        no_data=products.external_mask,
    )
    bounds = _normalized_cutout_bounds(
        products.cutout_bounds,
        source_shape=observation.image.full_shape,
        cutout_shape=cutout.shape,
    )

    if region is not None and not region.contains(**bounds):
        raise RuntimeError(
            "Saved cutout bounds lie outside the working region of the current "
            "source FITS image."
        )

    rows, columns = (
        (slice(bounds["ymin"], bounds["ymax"]), slice(bounds["xmin"], bounds["xmax"]))
        if region is None
        else region.local_slices(**bounds)
    )
    expected_cutout = source[rows, columns]
    if not np.array_equal(cutout, expected_cutout, equal_nan=True):
        raise RuntimeError(
            "Persisted science cutout does not match the current source "
            "FITS pixels at the saved bounds."
        )

    if products.original_image is not None:
        original_image = np.asarray(products.original_image, dtype=float)
        if not np.array_equal(original_image, source, equal_nan=True):
            raise RuntimeError(
                "Persisted original image does not match the current source "
                "FITS pixels."
            )

    data_config = config["data"]
    mode = _resolve_fitting_mask_mode(dict(data_config))
    saved_mode = str(products.fitting_mask_mode).strip().lower()
    if saved_mode != mode:
        raise RuntimeError(
            "Persisted fitting-mask mode does not match the current " "configuration."
        )

    configured_mask_path = data_config.get("mask_path")
    current_mask_crop = None
    if configured_mask_path is not None:
        full_mask = load_external_mask(
            configured_mask_path,
            expected_shape=observation.image.full_shape,
            region=region,
        )
        current_mask_crop = full_mask[rows, columns].astype(bool, copy=True)

    if current_mask_crop is None:
        if products.external_mask is not None:
            raise RuntimeError(
                "Persisted external mask has no current configured source."
            )
    elif products.external_mask is None or not np.array_equal(
        np.asarray(products.external_mask, dtype=bool), current_mask_crop
    ):
        raise RuntimeError(
            "Persisted external mask does not match the current curated " "mask crop."
        )

    rule = _contaminant_rule(config)
    if products.contaminant_rule != rule:
        raise RuntimeError(
            "Persisted contaminant rule does not match the current " "configuration."
        )

    growth = _contaminant_growth_pixels(config)
    if products.contaminant_growth_pixels != growth:
        raise RuntimeError(
            "Persisted growth of the contaminant masks does not match the "
            "current configuration."
        )

    segmentation = np.asarray(products.segmentation)
    candidates = (segmentation > 0) & (segmentation != int(products.target_label))
    released = np.asarray(products.released_labels, dtype=int)
    if released.size and (
        rule == "all_segments"
        or np.unique(released).size != released.size
        or not np.all(np.isin(released, np.unique(segmentation[candidates])))
    ):
        raise RuntimeError(
            "Persisted released segments are not distinct non-target "
            "segments released by the configured contaminant rule."
        )
    expected_contaminants = candidates & ~np.isin(segmentation, released)
    contaminants = np.asarray(products.contaminant_mask, dtype=bool)
    if not np.array_equal(contaminants, expected_contaminants):
        raise RuntimeError(
            "Persisted contaminant mask does not match the segmentation, "
            "target label and released segments."
        )

    composition_mask = build_fitting_mask(
        expected_contaminants, external_mask=current_mask_crop, mode=mode
    )
    support_mask = composition_mask
    if growth:
        support_mask = build_fitting_mask(
            _grown_contaminant_mask(expected_contaminants, growth),
            external_mask=current_mask_crop,
            mode=mode,
        )
    expected_fitting_mask, _ = _apply_negative_outlier_mask(
        support_mask,
        prepared_data=products.prepared_data,
        noise=products.noise,
        threshold_sigma=_negative_threshold_sigma(config),
    )
    fitting_mask = np.asarray(products.fitting_mask, dtype=bool)
    if not np.array_equal(fitting_mask, expected_fitting_mask):
        raise RuntimeError(
            "Persisted fitting mask does not match the current curated-mask "
            "composition."
        )

    raw_target_segment = segmentation == int(products.target_label)
    expected_target_segment = _build_geometry_target_segment(
        raw_target_segment,
        composition_mask,
        contaminant_mask=expected_contaminants,
        fitting_mask_mode=mode,
    )
    if not np.array_equal(
        np.asarray(products.target_segment, dtype=bool), expected_target_segment
    ):
        raise RuntimeError(
            "Persisted target support does not match the current fitting-mask "
            "geometry semantics."
        )


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of one artifact, rejecting a concurrent change."""
    return file_content_identity(path)["sha256"]


def _artifact_manifest(directory: Path, artifact_paths: list[Path]) -> dict[str, Any]:
    """Build a content manifest for a complete preparation bundle."""
    artifacts = {}
    for artifact_path in artifact_paths:
        resolved = artifact_path.resolve(strict=True)
        try:
            relative = resolved.relative_to(directory.resolve(strict=True))
        except ValueError as exc:
            raise RuntimeError(
                f"Preparation artifact lies outside its bundle: {artifact_path}"
            ) from exc
        name = relative.as_posix()
        if name in artifacts:
            raise RuntimeError(f"Duplicate preparation artifact: {name}")
        artifacts[name] = {
            "size_bytes": int(resolved.stat().st_size),
            "sha256": _sha256_file(resolved),
        }
    return {
        "schema_version": _PREPARATION_BUNDLE_SCHEMA_VERSION,
        "artifacts": artifacts,
    }


def _load_and_verify_preparation_bundle(directory: Path) -> frozenset[str]:
    """Verify completion, manifest, and every artifact before loading."""
    if not directory.is_dir() or not any(directory.iterdir()):
        raise FileNotFoundError("Image-preparation products do not exist.")

    marker_path = directory / _PREPARATION_COMPLETE_NAME
    manifest_path = directory / _PREPARATION_MANIFEST_NAME

    if not marker_path.is_file():
        raise RuntimeError(
            "Image-preparation bundle is incomplete: completion marker is "
            "missing. Re-run image preparation in a new output namespace."
        )

    try:
        with marker_path.open("r", encoding="utf-8") as stream:
            marker = json.load(stream)
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(
            "Image-preparation completion marker is unreadable."
        ) from exc

    if not isinstance(marker, Mapping) or marker.get("schema_version") != 1:
        raise RuntimeError(
            "Image-preparation completion marker has an unsupported schema."
        )
    if marker.get("manifest") != _PREPARATION_MANIFEST_NAME:
        raise RuntimeError(
            "Image-preparation completion marker names an unexpected "
            "artifact manifest."
        )
    if not manifest_path.is_file():
        raise RuntimeError("Image-preparation artifact manifest is missing.")
    if marker.get("manifest_sha256") != _sha256_file(manifest_path):
        raise RuntimeError(
            "Image-preparation completion marker does not match the artifact "
            "manifest."
        )

    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(
            "Image-preparation artifact manifest is unreadable."
        ) from exc

    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version") != 1
        or not isinstance(manifest.get("artifacts"), Mapping)
    ):
        raise RuntimeError(
            "Image-preparation artifact manifest has an unsupported schema."
        )

    artifact_names = frozenset(str(name) for name in manifest["artifacts"])
    missing_required = _REQUIRED_PREPARATION_ARTIFACTS - artifact_names
    if missing_required:
        detail = ", ".join(sorted(missing_required))
        raise RuntimeError(
            "Image-preparation artifact manifest omits required artifacts: "
            f"{detail}."
        )

    root = directory.resolve(strict=True)
    for name, expected in manifest["artifacts"].items():
        if not isinstance(name, str) or not isinstance(expected, Mapping):
            raise RuntimeError(
                "Image-preparation artifact manifest contains an invalid " "entry."
            )
        candidate = (root / name).resolve(strict=False)
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise RuntimeError(
                "Image-preparation artifact manifest contains an unsafe path."
            ) from exc

        if (
            not candidate.is_file()
            or expected.get("size_bytes") != candidate.stat().st_size
            or expected.get("sha256") != _sha256_file(candidate)
        ):
            raise RuntimeError(
                "Image-preparation artifact integrity check failed for " f"{name!r}."
            )

    return artifact_names


def detect_real_fits_sources(
    data,
    detection_sigma: float = 3.0,
    detection_n_pixels: int = 5,
    detection_n_levels: int = 32,
    *,
    no_data: np.ndarray | None = None,
) -> DetectionResult:
    """Detect and deblend the sources of one real image.

    Target selection and empirical-PSF candidate selection need only the
    segmentation, the detection mask and the source catalogue, so they call
    this function rather than :func:`prepare_real_fits_image`, whose mesh
    background and noise map they would discard.

    Parameters
    ----------
    data : array-like
        Input image. Non-finite pixels outside ``no_data`` are rejected, not
        repaired.
    detection_sigma : float, default=3.0
        Source-detection threshold in units of noise.
    detection_n_pixels : int, default=5
        Minimum connected pixels required for source detection.
    detection_n_levels : int, default=32
        Number of detection levels forwarded to the detection interface.
    no_data : ndarray of bool, optional
        Pixels without data (AD-053), left out of the detection.

    Returns
    -------
    DetectionResult
        Segmentation, detection mask and source catalogue.
    """
    return detect_sources_segmentation(
        _as_finite_image(data, context="source detection", no_data=no_data),
        n_sigma=detection_sigma,
        n_pixels=detection_n_pixels,
        n_levels=detection_n_levels,
        mask=no_data,
    )


def prepare_real_fits_image(
    data,
    background_box_size: int = 20,
    background_filter_size: int = 3,
    detection_sigma: float = 3.0,
    detection_n_pixels: int = 5,
    detection_n_levels: int = 32,
    *,
    no_data: np.ndarray | None = None,
):
    """Detect sources and estimate a whole-image background and noise map.

    The observation advisor uses these products as whole-image diagnostics.
    The fitting workflow does not: it detects sources with
    :func:`detect_real_fits_sources` and measures the background and the
    noise scale of the likelihood on the sky region of the prepared cutout.

    Parameters
    ----------
    data : array-like
        Input image.
    background_box_size : int, default=20
        Background mesh size used by Photutils.
    background_filter_size : int, default=3
        Median-filter size applied to the background mesh.
    detection_sigma : float, default=3.0
        Source-detection threshold in units of noise.
    detection_n_pixels : int, default=5
        Minimum connected pixels required for source detection.
    detection_n_levels : int, default=32
        Number of detection levels forwarded to the detection interface.
    no_data : ndarray of bool, optional
        Pixels without data (AD-053). They take no part in the detection,
        the background or the noise, and stay non-finite or zero in the
        background-subtracted image.

    Returns
    -------
    RealFITSPreparation
        Prepared image, background estimate, detection mask, noise map, and
        detection products.

    Raises
    ------
    ValueError
        If the image contains non-finite pixels outside ``no_data``, or if
        the mesh background cannot be estimated because the detected sources
        leave too few unmasked pixels in every mesh box. There is no
        fallback to a background estimate that ignores the detection mask.
    """
    data = _as_finite_image(data, context="source detection", no_data=no_data)

    if no_data is not None and not np.any(no_data):
        no_data = None

    detection = detect_real_fits_sources(
        data,
        detection_sigma=detection_sigma,
        detection_n_pixels=detection_n_pixels,
        detection_n_levels=detection_n_levels,
        no_data=no_data,
    )

    mask = detection.mask

    try:
        background_result = estimate_background_photutils(
            data,
            box_size=background_box_size,
            filter_size=background_filter_size,
            mask=mask,
            no_data=no_data,
        )
    except ValueError as exc:
        raise ValueError(
            "The whole-image mesh background could not be estimated with "
            f"{background_box_size}-pixel boxes: detected sources cover "
            f"{float(np.mean(mask)):.0%} of the image. {exc}"
        ) from exc

    background_subtracted = subtract_background(data, background_result.background)

    noise = estimate_noise_map(
        background_subtracted, mask=mask if no_data is None else mask | no_data
    )

    return RealFITSPreparation(
        data=background_subtracted,
        background=background_result.background,
        mask=mask,
        noise=noise,
        detection=detection,
    )


@dataclass(slots=True)
class _TargetDetection:
    """Target-selection products for one image coordinate system.

    ``released_labels`` are the segments that the contaminant rule left
    unmasked: they are absent from ``contaminant_mask``.
    """

    detection: DetectionResult
    target_label: int
    target_segment: np.ndarray
    contaminant_mask: np.ndarray
    released_labels: tuple[int, ...] = ()


CONTAMINANT_RULES = ("local_excess", "all_segments")
"""Rules that select the detected segments masked as contaminants."""


def _contaminant_rule(config: Mapping[str, Any]) -> str:
    """Return the configured contaminant rule.

    A configuration passed as a mapping without the entry takes the default
    that :func:`baymorph.pipeline.config.resolve_config` would give it.
    """
    rule = (
        config.get("preparation", {})
        .get("masking", {})
        .get(
            "contaminant_rule",
            DEFAULT_CONFIG["preparation"]["masking"]["contaminant_rule"],
        )
    )

    if rule not in CONTAMINANT_RULES:
        raise ValueError(
            "preparation.masking.contaminant_rule must be one of "
            f"{list(CONTAMINANT_RULES)}, not {rule!r}."
        )

    return rule


def _contaminant_growth_pixels(config: Mapping[str, Any]) -> int:
    """Return the configured growth of the contaminant masks, in pixels.

    A configuration passed as a mapping without the entry takes the default
    that :func:`baymorph.pipeline.config.resolve_config` would give it, which
    depends on ``data.mask_mode``.
    """
    masking = config.get("preparation", {}).get("masking", {})

    if "contaminant_growth_pixels" in masking:
        growth = masking["contaminant_growth_pixels"]
    else:
        growth = default_contaminant_growth_pixels(
            _resolve_fitting_mask_mode(dict(config.get("data", {})))
        )

    if isinstance(growth, bool) or not isinstance(growth, (int, np.integer)):
        raise ValueError(
            "preparation.masking.contaminant_growth_pixels must be an integer."
        )

    if growth < 0:
        raise ValueError(
            "preparation.masking.contaminant_growth_pixels must not be negative."
        )

    return int(growth)


def _grown_contaminant_mask(
    contaminant_mask: np.ndarray, growth_pixels: int
) -> np.ndarray:
    """Return the pixels within ``growth_pixels`` of a contaminant pixel.

    The distance is Euclidean, between pixel centres; the contaminant pixels
    themselves are included. A growth of zero returns the mask unchanged.
    """
    mask = np.asarray(contaminant_mask, dtype=bool)

    if growth_pixels == 0 or not np.any(mask):
        return mask.copy()

    return np.asarray(distance_transform_edt(~mask) <= growth_pixels)


def _target_light_level(
    image: np.ndarray, target_detection: _TargetDetection
) -> np.ndarray:
    """Return the background plus the smooth light of the target, per pixel.

    The level is the median of the smoothed detection image in elliptical
    annuli one pixel wide about the target, with the geometry measured from
    the target segment and every other detected segment excluded; annuli
    with no unmasked pixel take the value interpolated from their
    neighbours. Far from the target it is the background of the image.
    The pixels left out of the detection, pixels without data, are left out
    of the annuli too.
    """
    detection = target_detection.detection
    geometry = estimate_target_geometry_from_image(
        image, target_detection.target_segment
    )
    profile_mask = target_detection.contaminant_mask
    if detection.excluded is not None:
        profile_mask = profile_mask | detection.excluded
    profile = build_target_radial_profile(
        detection.detection_image, geometry, mask=profile_mask
    )
    valid = np.isfinite(profile.profile)

    if not np.any(valid):
        raise RuntimeError(
            "The radial profile of the detection image has no unmasked "
            "annulus; the contaminant rule cannot be applied."
        )

    level = np.interp(profile.radius, profile.radius[valid], profile.profile[valid])
    radius_map = build_elliptical_radius_map(
        image.shape, x0=geometry.x0, y0=geometry.y0, q=geometry.q, theta=geometry.theta
    )

    return level[np.floor(radius_map).astype(int)]


def _apply_contaminant_rule(
    image: np.ndarray,
    target_detection: _TargetDetection,
    *,
    rule: str,
    detection_cfg: Mapping[str, Any],
) -> _TargetDetection:
    """Select the detected segments that are masked as contaminants.

    With ``all_segments`` every detected segment other than the target is
    masked. With ``local_excess`` a segment stays masked only when it still
    holds a source once the detection threshold is raised by the smooth light
    of the target: at least ``n_pixels`` of ``detection_cfg`` connected
    pixels of the smoothed image exceed the level of
    :func:`_target_light_level` by the excess of the detection threshold
    over its background. Peaks of the noise that the
    wings of the target lift above the threshold are released, and enter the
    likelihood like every other unmasked pixel; far from the target the test
    is the detection itself.
    """
    if rule not in CONTAMINANT_RULES:
        raise ValueError(
            f"Unknown contaminant rule {rule!r}; expected one of "
            f"{list(CONTAMINANT_RULES)}."
        )

    if rule == "all_segments":
        return target_detection

    detection = target_detection.detection
    segmentation = np.asarray(detection.segmentation.data)
    candidates = np.unique(segmentation[target_detection.contaminant_mask])

    if candidates.size == 0:
        return target_detection

    holds_source = segments_above_level(
        detection.detection_image,
        segmentation,
        candidates,
        level=_target_light_level(image, target_detection),
        excess=detection.threshold_level - detection.background_level,
        n_pixels=detection_cfg["n_pixels"],
    )
    released = candidates[~holds_source]

    return replace(
        target_detection,
        contaminant_mask=(
            target_detection.contaminant_mask & ~np.isin(segmentation, released)
        ),
        released_labels=tuple(int(value) for value in released),
    )


def _negative_threshold_sigma(config: Mapping[str, Any]) -> float | None:
    """Return the configured negative-artifact threshold, or None."""
    threshold = (
        config.get("preparation", {}).get("masking", {}).get("negative_threshold_sigma")
    )

    return None if threshold is None else float(threshold)


def _apply_negative_outlier_mask(
    fitting_mask: np.ndarray,
    *,
    prepared_data: np.ndarray,
    noise: np.ndarray,
    threshold_sigma: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exclude impossibly negative pixels from one fitting mask.

    The automatic mask is built from positive source detections, so no
    setting of the detection threshold can exclude a negative detector
    artifact such as a saturation trail. This criterion is applied in every
    fitting-mask mode: ``exact`` declares which curated source mask is
    authoritative, not that physically impossible pixels may enter the
    likelihood.

    Returns
    -------
    tuple of ndarray
        The fitting mask including the negative outliers, and the negative
        outlier mask itself.
    """
    if threshold_sigma is None:
        return (fitting_mask, np.zeros(fitting_mask.shape, dtype=bool))

    negative_outliers = negative_outlier_mask(
        prepared_data, noise, threshold_sigma=threshold_sigma, excluded=fitting_mask
    )

    return (union(fitting_mask, negative_outliers), negative_outliers)


def _detect_target_in_image(
    data: np.ndarray,
    *,
    target_x: float,
    target_y: float,
    detection_cfg: dict[str, Any],
    context: str,
    no_data: np.ndarray | None = None,
) -> _TargetDetection:
    """Detect sources and select the target near a requested position.

    The pixels without data ``no_data`` (AD-053) take no part in the
    detection.
    """
    detection = detect_real_fits_sources(
        data,
        detection_sigma=detection_cfg["n_sigma"],
        detection_n_pixels=detection_cfg["n_pixels"],
        detection_n_levels=detection_cfg["n_levels"],
        no_data=no_data,
    )

    segmentation = detection.segmentation
    if segmentation is None:
        raise RuntimeError(f"No segmentation map was produced during {context}.")

    target_label = select_segment_near_position(segmentation, x=target_x, y=target_y)

    target_segment = segmentation.data == target_label

    contaminant_mask = (segmentation.data > 0) & (segmentation.data != target_label)

    return _TargetDetection(
        detection=detection,
        target_label=int(target_label),
        target_segment=target_segment,
        contaminant_mask=contaminant_mask,
    )


def _resolve_auto_cutout(
    image: np.ndarray,
    *,
    target_x: float,
    target_y: float,
    cutout_cfg: dict[str, Any],
    detection_cfg: dict[str, Any],
    contaminant_rule: str,
    external_mask: np.ndarray | None = None,
    fitting_mask_mode: str = "union",
    region: WorkingRegion | None = None,
    pixel_scale: float | None = None,
    no_data: np.ndarray | None = None,
) -> AutoCutoutResult:
    """Resolve a plateau-based automatic cutout for a target source.

    The contaminant rule selects the masked segments of the preliminary
    cutout, whose plateau sets the size of the cutout. On the whole image
    only the target segment is used, so the rule is not applied there.

    ``image``, ``external_mask`` and ``no_data`` hold the whole image, or its
    working region ``region`` (AD-053), on which the first detection then
    runs. The target position and the cutouts are in pixels of the whole
    image; a target that reaches an edge of the region inside the image, or
    a cutout that leaves the region, stops the preparation. The pixels
    without data ``no_data`` take no part in the detections, nor in the sky
    profile of the preliminary cutout.
    """
    origin_x, origin_y = (0, 0) if region is None else (region.xmin, region.ymin)
    image_shape = image.shape if region is None else region.image_shape

    full_detection = _detect_target_in_image(
        image,
        target_x=target_x - origin_x,
        target_y=target_y - origin_y,
        detection_cfg=detection_cfg,
        context=(
            "full-image detection" if region is None else "working-region detection"
        ),
        no_data=no_data,
    )

    if region is not None:
        _require_target_inside_region(
            full_detection.target_segment, region, pixel_scale=pixel_scale
        )

    full_fitting_mask = build_fitting_mask(
        full_detection.contaminant_mask,
        external_mask=external_mask,
        mode=fitting_mask_mode,
    )
    full_target_segment = _build_geometry_target_segment(
        full_detection.target_segment,
        full_fitting_mask,
        contaminant_mask=full_detection.contaminant_mask,
        fitting_mask_mode=fitting_mask_mode,
    )

    preliminary_definition = resolve_preliminary_auto_cutout(
        image_shape=image_shape,
        target_segment=full_target_segment,
        center_x=target_x,
        center_y=target_y,
        initial_factor=float(cutout_cfg.get("initial_factor", 4.0)),
        min_size=int(cutout_cfg.get("min_size", 100)),
        max_size=cutout_cfg.get("max_size"),
        segment_origin=None if region is None else (origin_x, origin_y),
    )

    preliminary_cutout = make_target_cutout(
        image, preliminary_definition, region=region, pixel_scale=pixel_scale
    )
    preliminary_no_data = (
        None
        if no_data is None
        else make_target_cutout(no_data, preliminary_definition, region=region)
    )
    if preliminary_no_data is not None and not np.any(preliminary_no_data):
        preliminary_no_data = None

    preliminary_detection = _apply_contaminant_rule(
        preliminary_cutout,
        _detect_target_in_image(
            preliminary_cutout,
            target_x=target_x - preliminary_definition.xmin,
            target_y=target_y - preliminary_definition.ymin,
            detection_cfg=detection_cfg,
            context="preliminary-cutout detection",
            no_data=preliminary_no_data,
        ),
        rule=contaminant_rule,
        detection_cfg=detection_cfg,
    )

    preliminary_external_mask = (
        make_target_cutout(external_mask, preliminary_definition, region=region).astype(
            bool
        )
        if external_mask is not None
        else None
    )

    preliminary_fitting_mask = build_fitting_mask(
        preliminary_detection.contaminant_mask,
        external_mask=preliminary_external_mask,
        mode=fitting_mask_mode,
    )
    preliminary_target_segment = _build_geometry_target_segment(
        preliminary_detection.target_segment,
        preliminary_fitting_mask,
        contaminant_mask=preliminary_detection.contaminant_mask,
        fitting_mask_mode=fitting_mask_mode,
    )

    geometry, radial_profile, plateau = estimate_target_sky(
        preliminary_cutout,
        preliminary_target_segment,
        mask=(
            preliminary_fitting_mask
            if preliminary_no_data is None
            else preliminary_fitting_mask | preliminary_no_data
        ),
        min_radius=0.0,
        window_size=5,
        sigma_threshold=1.0,
        outer_fraction=0.25,
        min_coverage=0.5,
    )

    global_center_x = preliminary_definition.xmin + geometry.x0
    global_center_y = preliminary_definition.ymin + geometry.y0

    final_cutout = resolve_plateau_cutout(
        image_shape=image_shape,
        center_x=global_center_x,
        center_y=global_center_y,
        plateau_radius=plateau.radius,
        sky_margin=float(cutout_cfg.get("sky_margin", 20.0)),
        min_size=cutout_cfg.get("min_size"),
        max_size=cutout_cfg.get("max_size"),
    )

    validate_plateau_cutout_containment(
        image_shape=(final_cutout.height, final_cutout.width),
        center_x=global_center_x - final_cutout.xmin,
        center_y=global_center_y - final_cutout.ymin,
        plateau_radius=plateau.radius,
        sky_margin=float(cutout_cfg.get("sky_margin", 20.0)),
    )

    return AutoCutoutResult(
        cutout=final_cutout,
        preliminary_cutout=preliminary_cutout,
        preliminary_segmentation=(
            preliminary_detection.detection.segmentation.data.copy()
        ),
        geometry=geometry,
        radial_profile=radial_profile,
        plateau=plateau,
    )


def _require_target_inside_region(
    target_segment: np.ndarray, region: WorkingRegion, *, pixel_scale: float | None
) -> None:
    """Stop when the detected target reaches an inner edge of the region.

    An edge of the working region that is also an edge of the image cuts
    nothing, so only the inner edges are checked.
    """
    segment = np.asarray(target_segment, dtype=bool)
    edges = (
        (region.xmin > 0, segment[:, 0]),
        (region.xmax < region.image_width, segment[:, -1]),
        (region.ymin > 0, segment[0, :]),
        (region.ymax < region.image_height, segment[-1, :]),
    )

    if not any(inner and np.any(edge) for inner, edge in edges):
        return

    rows, columns = np.nonzero(segment)

    # One pixel beyond the segment on every side, within the image, so that
    # the side the message names exceeds the extent seen so far.
    raise ValueError(
        region_request_message(
            region,
            what="The target, as detected, reaches the edge of the region: its "
            "segment",
            xmin=max(int(columns.min()) + region.xmin - 1, 0),
            xmax=min(int(columns.max()) + region.xmin + 2, region.image_width),
            ymin=max(int(rows.min()) + region.ymin - 1, 0),
            ymax=min(int(rows.max()) + region.ymin + 2, region.image_height),
            pixel_scale=pixel_scale,
        )
    )


@dataclass
class PreparedObservation:
    """Target-specific image-preparation products.

    Parameters
    ----------
    cutout : ndarray
        Original target cutout before background subtraction.
    original_image : ndarray, optional
        Full original input image before cutout extraction.
    cutout_bounds : dict, optional
        Pixel bounds of the cutout in the original image, with keys
        ``xmin``, ``xmax``, ``ymin``, and ``ymax``.
    prepared_data : ndarray
        Background-subtracted cutout used for fitting.
    noise : ndarray
        Noise map associated with ``prepared_data``.
    automatic_mask : ndarray of bool
        Automatic source-detection mask.

    fitting_mask : ndarray of bool
        Canonical mask used during likelihood evaluation.

    target_segment : ndarray of bool
        Effective target support used for geometry and plateau estimation.
        Curated exclusions are removed without inferring target membership
        from unmasked pixels.
    contaminant_mask : ndarray of bool
        Automatic exclusion mask containing the detected non-target segments
        that the contaminant rule masks.
    segmentation : ndarray
        Integer segmentation map.
    background : float
        Estimated scalar background level.
    target_x, target_y : int
        Measured target centre in cutout pixel coordinates.
    target_label : int
        Segmentation label assigned to the target source.
    cutout_mode : {"fixed", "auto"}, default="fixed"
        Cutout strategy used during image preparation.
    original_image : ndarray, optional
        Original input image before cutout extraction: the whole image, or
        its working region when it was read within one.
    cutout_bounds : dict of str, int, optional
        Pixel bounds of the final cutout in the original image, with keys
        ``xmin``, ``xmax``, ``ymin``, and ``ymax``.
    external_mask : ndarray of bool, optional
        User-provided exclusion mask extracted onto the final cutout.
    fitting_mask_mode : {"union", "exact", "replace"}, default="union"
        Composition rule used to construct ``fitting_mask``.
    working_region : dict of str, int, optional
        Bounds, in pixels of the whole image and with the keys of
        ``cutout_bounds``, of the working region that ``original_image``
        holds (AD-053). None when the whole image was read.
    geometry : TargetGeometry, optional
        Target geometry measured on the final cutout.
    radial_profile : RadialProfile, optional
        Elliptical radial profile measured on the final cutout.
    plateau : PlateauResult, optional
        Plateau detected in the final target radial profile.
    sky_region : SkyRegion, optional
        Final sky region used for background and noise estimation.
    preliminary_cutout : ndarray, optional
        Preliminary adaptive cutout used while resolving an automatic cutout.
        It is None when ``cutout_mode`` is ``"fixed"``.
    preliminary_segmentation : ndarray, optional
        Segmentation map measured on the preliminary adaptive cutout. It is
        None when ``cutout_mode`` is ``"fixed"``.
    sky_gradient : dict of str to float, optional
        Plane fitted to the sky region while measuring the noise scale, with
        the gradient per axis, its standard error, and its significance. It is
        a diagnostic only: it never selects a background model. A gradient
        significant at several sigma indicates that
        ``fit.background.model: plane`` is warranted, which remains an
        explicit user decision.
    contaminant_rule : {"local_excess", "all_segments"}, default="all_segments"
        Rule that selected the masked segments; products persisted before
        the rule existed masked every segment.
    released_labels : tuple of int, default=()
        Labels of the non-target segments that the rule left unmasked.
    contaminant_growth_pixels : int, default=0
        Growth, in pixels, of ``contaminant_mask`` in the sky region and the
        likelihood support; the target support, the geometry and the plateau
        use the masks as detected.
    """

    cutout: np.ndarray
    prepared_data: np.ndarray
    noise: np.ndarray
    automatic_mask: np.ndarray
    fitting_mask: np.ndarray
    target_segment: np.ndarray
    contaminant_mask: np.ndarray
    segmentation: np.ndarray
    background: float
    target_x: int
    target_y: int
    target_label: int

    cutout_mode: str = "fixed"
    original_image: np.ndarray | None = None
    cutout_bounds: dict[str, int] | None = None
    external_mask: np.ndarray | None = None
    fitting_mask_mode: str = "union"
    working_region: dict[str, int] | None = None

    geometry: TargetGeometry | None = None
    radial_profile: RadialProfile | None = None
    plateau: PlateauResult | None = None
    sky_region: SkyRegion | None = None

    preliminary_cutout: np.ndarray | None = None
    preliminary_segmentation: np.ndarray | None = None

    sky_gradient: dict[str, float] | None = None

    contaminant_rule: str = "all_segments"
    released_labels: tuple[int, ...] = ()
    contaminant_growth_pixels: int = 0


def make_target_cutout(
    data: np.ndarray,
    cutout: CutoutDefinition,
    *,
    region: WorkingRegion | None = None,
    pixel_scale: float | None = None,
) -> np.ndarray:
    """Extract a target cutout from an image.

    Parameters
    ----------
    data : ndarray
        Parent image, or its working region.
    cutout : CutoutDefinition
        Resolved cutout bounds, in pixels of the whole image.
    region : WorkingRegion, optional
        Working region that ``data`` holds (AD-053). By default ``data`` is
        the whole image.
    pixel_scale : float, optional
        Pixel scale in arcsec per pixel, used only to state the size of a
        region that would hold the cutout.

    Returns
    -------
    ndarray
        Extracted image cutout.

    Raises
    ------
    ValueError
        If the cutout leaves the working region.
    """
    if region is None:
        return data[cutout.ymin : cutout.ymax, cutout.xmin : cutout.xmax]

    bounds = {
        "xmin": cutout.xmin,
        "xmax": cutout.xmax,
        "ymin": cutout.ymin,
        "ymax": cutout.ymax,
    }

    if not region.contains(**bounds):
        raise ValueError(
            region_request_message(
                region,
                what=f"The {_CUTOUT_NAMES.get(cutout.mode, 'cutout')}",
                pixel_scale=pixel_scale,
                **bounds,
            )
        )

    rows, columns = region.local_slices(**bounds)

    return data[rows, columns]


_CUTOUT_NAMES = {
    "fixed": "cutout",
    "auto": "automatic cutout",
    "auto_preliminary": "preliminary automatic cutout",
}
"""Names of the cutouts in the messages about the working region."""


def _require_data_in_cutout(
    no_data: np.ndarray | None,
    *,
    external_mask: np.ndarray | None,
    cutout: CutoutDefinition,
) -> np.ndarray | None:
    """Stop when the cutout holds pixels without data left in it (AD-053).

    Pixels without data may stay in the cutout only where the curated mask
    ``external_mask`` excludes them.

    Returns
    -------
    ndarray of bool or None
        The pixels without data of the cutout, all excluded by the curated
        mask, or None when the cutout holds none.

    Raises
    ------
    ValueError
        If a pixel without data of the cutout is not excluded by the
        curated mask.
    """
    if no_data is None or not np.any(no_data):
        return None

    left = no_data if external_mask is None else no_data & ~external_mask

    if not np.any(left):
        return no_data

    rows, columns = np.nonzero(left)
    what = _CUTOUT_NAMES.get(cutout.mode, "cutout")
    remedy = "data.cutout.max_size" if cutout.mode == "auto" else "data.cutout.size"

    raise ValueError(
        f"The {what}, x {cutout.xmin}-{cutout.xmax} and y {cutout.ymin}-"
        f"{cutout.ymax} of the image, holds {columns.size} pixels without data, "
        "non-finite or in areas of at least "
        f"{NO_DATA_MIN_ZERO_PIXELS} exact zeros, within x "
        f"{cutout.xmin + int(columns.min())}-{cutout.xmin + int(columns.max()) + 1} "
        f"and y {cutout.ymin + int(rows.min())}-"
        f"{cutout.ymin + int(rows.max()) + 1}. Choose a smaller cutout that "
        f"leaves them out, through {remedy}, or exclude them with a curated "
        "mask, data.mask_path."
    )


def _numeric_pixel_scale(value: Any) -> float | None:
    """Return a resolved pixel scale, or None when it is not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        return None

    value = float(value)

    return value if np.isfinite(value) and value > 0.0 else None


def prepare_real_image_from_config(
    config: str | Path | dict[str, Any], *, save: bool = True
) -> PreparedObservation:
    """Prepare a real galaxy image from a BayMorph configuration.

    Parameters
    ----------
    config : dict, str, or pathlib.Path
        Resolved configuration dictionary or path to a YAML configuration file.
    save : bool, default=True
        If True, save image-preparation products to the configured output tree.

    Returns
    -------
    PreparedObservation
        Prepared target cutout, masks, segmentation products, and metadata.

    Raises
    ------
    ValueError
        If ``data.target_position`` is missing, or lies outside the whole
        image, which covers x from -0.5 to its width minus 0.5 and y
        likewise; nothing is written then.
    RuntimeError
        If no segmentation map is produced.
    """
    if isinstance(config, (str, Path)):
        resolved = load_resolved_config(config)
    else:
        resolved = config

    configured = resolved

    observation = open_configured_observation(resolved["data"])

    resolved = resolve_runtime_config(resolved, observation)

    input_identity = build_prepared_input_identity(resolved, observation=observation)

    image = observation.image
    region = image.region
    pixel_scale = _numeric_pixel_scale(resolved["data"].get("pixel_scale"))

    # Pixels without data are accepted outside the cutout; inside it, only
    # where the curated mask excludes them (AD-053).
    no_data = no_data_mask(image.data, floating_point=image.floating_point)
    if not np.any(no_data):
        no_data = None

    target_position = resolved["data"]["target_position"]
    if target_position is None:
        raise ValueError(
            "Config data.target_position is required for image preparation."
        )

    # A target outside the image was taken to the nearest source, and the
    # cutout shifted inside the image; it is refused instead, by the rule of
    # the configuration maker, before the output tree is made.
    height, width = image.full_shape
    _require_target_inside_image(
        {"x": float(target_position["x"]), "y": float(target_position["y"])},
        width=int(width),
        height=int(height),
    )

    make_output_tree(configured)

    cutout_cfg = resolved["data"]["cutout"]
    detection_cfg = resolved["preparation"]["detection"]
    contaminant_rule = _contaminant_rule(resolved)

    fitting_mask_mode = _resolve_fitting_mask_mode(resolved["data"])

    external_mask = None
    external_mask_path = resolved["data"].get("mask_path")
    if external_mask_path is not None:
        external_mask = load_external_mask(
            external_mask_path, expected_shape=image.full_shape, region=region
        )
    elif fitting_mask_mode in {"exact", "replace"}:
        raise ValueError(
            "Config data.mask_path is required when data.mask_mode is "
            f"{fitting_mask_mode!r}."
        )

    cutout_mode = cutout_cfg.get("mode", "fixed")

    auto_cutout_result = None

    if cutout_mode == "fixed":
        cutout_definition = resolve_cutout(
            image_shape=image.full_shape,
            center_x=target_position["x"],
            center_y=target_position["y"],
            config=cutout_cfg,
        )

    elif cutout_mode == "auto":
        auto_cutout_result = _resolve_auto_cutout(
            image.data,
            target_x=target_position["x"],
            target_y=target_position["y"],
            cutout_cfg=cutout_cfg,
            detection_cfg=detection_cfg,
            contaminant_rule=contaminant_rule,
            external_mask=external_mask,
            fitting_mask_mode=fitting_mask_mode,
            region=region,
            pixel_scale=pixel_scale,
            no_data=no_data,
        )
        cutout_definition = auto_cutout_result.cutout

    else:
        raise ValueError(f"Unsupported cutout mode: {cutout_mode!r}.")

    cutout = make_target_cutout(
        image.data, cutout_definition, region=region, pixel_scale=pixel_scale
    )

    full_external_mask = external_mask
    if full_external_mask is not None:
        external_mask = make_target_cutout(
            full_external_mask, cutout_definition, region=region
        ).astype(bool)

    cutout_no_data = _require_data_in_cutout(
        (
            None
            if no_data is None
            else make_target_cutout(no_data, cutout_definition, region=region)
        ),
        external_mask=external_mask,
        cutout=cutout_definition,
    )

    seed_target_x = float(target_position["x"]) - cutout_definition.xmin
    seed_target_y = float(target_position["y"]) - cutout_definition.ymin

    final_detection = _apply_contaminant_rule(
        cutout,
        _detect_target_in_image(
            cutout,
            target_x=seed_target_x,
            target_y=seed_target_y,
            detection_cfg=detection_cfg,
            context="final-cutout detection",
            no_data=cutout_no_data,
        ),
        rule=contaminant_rule,
        detection_cfg=detection_cfg,
    )

    segmentation = final_detection.detection.segmentation
    target_label = final_detection.target_label
    target_segment = final_detection.target_segment
    contaminant_mask = final_detection.contaminant_mask

    fitting_mask = build_fitting_mask(
        contaminant_mask, external_mask=external_mask, mode=fitting_mask_mode
    )

    target_segment = _build_geometry_target_segment(
        target_segment,
        fitting_mask,
        contaminant_mask=contaminant_mask,
        fitting_mask_mode=fitting_mask_mode,
    )

    geometry, radial_profile, plateau = estimate_target_sky(
        cutout,
        target_segment,
        mask=fitting_mask,
        min_radius=0.0,
        window_size=5,
        sigma_threshold=1.0,
        outer_fraction=0.25,
        min_coverage=0.5,
    )

    target_x = int(round(geometry.x0))
    target_y = int(round(geometry.y0))

    validate_plateau_cutout_containment(
        image_shape=cutout.shape,
        center_x=geometry.x0,
        center_y=geometry.y0,
        plateau_radius=plateau.radius,
        sky_margin=float(cutout_cfg.get("sky_margin", 20.0)),
    )

    # The target support, the geometry and the plateau are measured with the
    # masks as detected; the grown masks then define the sky region and the
    # likelihood support (AD-051).
    contaminant_growth_pixels = _contaminant_growth_pixels(resolved)
    if contaminant_growth_pixels:
        if fitting_mask_mode != "union":
            raise ValueError(
                "preparation.masking.contaminant_growth_pixels grows the "
                "detected contaminant segments, which data.mask_mode "
                f"{fitting_mask_mode!r} does not use."
            )
        fitting_mask = build_fitting_mask(
            _grown_contaminant_mask(contaminant_mask, contaminant_growth_pixels),
            external_mask=external_mask,
            mode=fitting_mask_mode,
        )

    sky_region = build_sky_region(
        shape=cutout.shape,
        geometry=geometry,
        plateau=plateau,
        margin=5.0,
        mask=fitting_mask,
    )

    background_result = estimate_background_constant(
        cutout, mask=~sky_region.mask, noise_method="corrected_std", detrend=True
    )

    prepared_data = subtract_background(cutout, background_result.background_level)

    noise = make_constant_noise_map(prepared_data.shape, background_result.sigma)

    _validate_prepared_arrays(
        prepared_data=prepared_data, noise=noise, excluded=external_mask
    )

    # Applied to the final likelihood support, after the sky region, the
    # background level and the noise scale have been estimated. Those
    # estimators are robust and clipped, so the few pixels excluded here do
    # not materially change them, and deferring keeps the target support and
    # the sky region exactly reconstructible from persisted products.
    fitting_mask, _negative_outliers = _apply_negative_outlier_mask(
        fitting_mask,
        prepared_data=prepared_data,
        noise=noise,
        threshold_sigma=_negative_threshold_sigma(resolved),
    )

    products = PreparedObservation(
        cutout=cutout,
        prepared_data=prepared_data,
        noise=noise,
        automatic_mask=final_detection.detection.mask,
        fitting_mask=fitting_mask,
        target_segment=target_segment,
        contaminant_mask=contaminant_mask,
        segmentation=segmentation.data,
        background=float(background_result.background_level),
        sky_gradient=(
            None
            if background_result.parameters is None
            else {
                key: float(value) for key, value in background_result.parameters.items()
            }
        ),
        target_x=target_x,
        target_y=target_y,
        target_label=int(target_label),
        cutout_mode=cutout_mode,
        geometry=geometry,
        radial_profile=radial_profile,
        plateau=plateau,
        sky_region=sky_region,
        preliminary_cutout=(
            auto_cutout_result.preliminary_cutout
            if auto_cutout_result is not None
            else None
        ),
        preliminary_segmentation=(
            auto_cutout_result.preliminary_segmentation
            if auto_cutout_result is not None
            else None
        ),
        original_image=image.data,
        external_mask=external_mask,
        fitting_mask_mode=fitting_mask_mode,
        working_region=None if region is None else region.as_dict(),
        contaminant_rule=contaminant_rule,
        released_labels=final_detection.released_labels,
        contaminant_growth_pixels=contaminant_growth_pixels,
        cutout_bounds={
            "xmin": int(cutout_definition.xmin),
            "xmax": int(cutout_definition.xmax),
            "ymin": int(cutout_definition.ymin),
            "ymax": int(cutout_definition.ymax),
        },
    )

    if save:
        save_image_preparation_products(
            resolved, products, observation=observation, input_identity=input_identity
        )
        save_resolved_config(resolved)

        runtime = build_image_preparation_runtime(
            products, observation=observation_metadata_dict(observation)
        )

        report = build_runtime_report(resolved, runtime=runtime)

        save_runtime_report(resolved, report)

    return products


def save_image_preparation_products(
    config: dict[str, Any],
    products: PreparedObservation,
    *,
    observation: Observation | None = None,
    input_identity: dict[str, Any] | None = None,
) -> None:
    """Save image-preparation products and diagnostics to disk.

    Parameters
    ----------
    config : dict
        Resolved BayMorph configuration.
    products : PreparedObservation
        Image-preparation products to save.
    observation : Observation, optional
        Original observation providing normalized observational metadata.
    input_identity : dict, optional
        Source identity captured when the FITS observation was acquired.

    Notes
    -----
    The saved products include the prepared image, noise map, masks,
    segmentation maps, cutouts, target geometry, radial profile, plateau,
    sky region, and scalar metadata when available.

    Returns
    -------
    None
        Products are written to the configured image-preparation directory.
    """
    _validate_products_for_persistence(products)

    if input_identity is None:
        input_identity = build_prepared_input_identity(config, observation=observation)

    validate_prepared_input_identity(input_identity, config, observation=observation)
    _validate_products_against_current_sources(
        config, products, observation=observation
    )

    paths = pipeline_paths(config)["image_preparation"]
    overwrite = bool(config["outputs"].get("overwrite", False))
    directory = paths["dir"]
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / _PREPARATION_METADATA_NAME
    manifest_path = directory / _PREPARATION_MANIFEST_NAME
    completion_path = directory / _PREPARATION_COMPLETE_NAME

    artifact_paths = [
        paths["prepared_image"],
        paths["noise_map"],
        paths["mask"],
        paths["fitting_mask"],
        directory / "large_cutout.npy",
        directory / "target_segment.npy",
        directory / "segmentation.npy",
        directory / "automatic_mask.npy",
        directory / "fitting_mask.npy",
        metadata_path,
    ]
    optional_artifacts = (
        (products.external_mask, directory / "external_mask.npy"),
        (products.preliminary_cutout, directory / "preliminary_cutout.npy"),
        (products.preliminary_segmentation, directory / "preliminary_segmentation.npy"),
        (products.radial_profile, directory / "radial_profile.npz"),
        (products.sky_region, directory / "sky_region.npz"),
        (products.original_image, directory / "original_image.npy"),
    )
    artifact_paths.extend(
        artifact_path
        for value, artifact_path in optional_artifacts
        if value is not None
    )

    if not overwrite:
        existing = [
            artifact_path
            for artifact_path in (*artifact_paths, manifest_path, completion_path)
            if artifact_path.exists()
        ]
        if existing:
            raise FileExistsError(
                "Image-preparation output already exists and overwrite is "
                f"disabled: {existing[0]}"
            )
    else:
        completion_path.unlink(missing_ok=True)

    fits.writeto(paths["prepared_image"], products.prepared_data, overwrite=overwrite)
    fits.writeto(paths["noise_map"], products.noise, overwrite=overwrite)
    fits.writeto(
        paths["mask"], products.contaminant_mask.astype(np.uint8), overwrite=overwrite
    )
    fits.writeto(
        paths["fitting_mask"],
        products.fitting_mask.astype(np.uint8),
        overwrite=overwrite,
    )

    np.save(paths["dir"] / "large_cutout.npy", products.cutout)
    np.save(paths["dir"] / "target_segment.npy", products.target_segment)
    np.save(paths["dir"] / "segmentation.npy", products.segmentation)

    np.save(paths["dir"] / "automatic_mask.npy", products.automatic_mask)

    np.save(paths["dir"] / "fitting_mask.npy", products.fitting_mask)

    if products.external_mask is not None:
        np.save(paths["dir"] / "external_mask.npy", products.external_mask)

    if products.preliminary_cutout is not None:
        np.save(paths["dir"] / "preliminary_cutout.npy", products.preliminary_cutout)

    if products.preliminary_segmentation is not None:
        np.save(
            paths["dir"] / "preliminary_segmentation.npy",
            products.preliminary_segmentation,
        )

    if products.radial_profile is not None:
        np.savez(
            paths["dir"] / "radial_profile.npz",
            radius=products.radial_profile.radius,
            profile=products.radial_profile.profile,
            n_pixels=products.radial_profile.n_pixels,
            scatter=products.radial_profile.scatter,
            area=products.radial_profile.area,
        )

    if products.sky_region is not None:
        np.savez(
            paths["dir"] / "sky_region.npz",
            mask=products.sky_region.mask,
            radius_map=products.sky_region.radius_map,
            inner_radius=products.sky_region.inner_radius,
            outer_radius=products.sky_region.outer_radius,
            n_pixels=products.sky_region.n_pixels,
            coverage=products.sky_region.coverage,
        )

    if products.original_image is not None:
        np.save(paths["dir"] / "original_image.npy", products.original_image)

    # Every finite pixel is tested; the curated mask only lets the pixels
    # without data under it be non-finite (AD-053).
    negative_threshold = _negative_threshold_sigma(config)
    _, persisted_negative_outliers = _apply_negative_outlier_mask(
        (
            np.zeros(np.asarray(products.fitting_mask).shape, dtype=bool)
            if products.external_mask is None
            else np.asarray(products.external_mask, dtype=bool)
        ),
        prepared_data=products.prepared_data,
        noise=products.noise,
        threshold_sigma=negative_threshold,
    )

    metadata = {
        "input_identity": input_identity,
        "negative_outliers": {
            "threshold_sigma": negative_threshold,
            "excluded_pixels": int(np.count_nonzero(persisted_negative_outliers)),
        },
        "observation": (
            observation_metadata_dict(observation) if observation is not None else None
        ),
        "background": products.background,
        "target_x": products.target_x,
        "target_y": products.target_y,
        "target_label": products.target_label,
        "cutout_mode": products.cutout_mode,
        "cutout_bounds": products.cutout_bounds,
        **(
            {}
            if products.working_region is None
            else {"working_region": dict(products.working_region)}
        ),
        "fitting_mask_mode": products.fitting_mask_mode,
        "geometry": (
            {
                "x0": products.geometry.x0,
                "y0": products.geometry.y0,
                "q": products.geometry.q,
                "theta": products.geometry.theta,
            }
            if products.geometry is not None
            else None
        ),
        "plateau": (
            {
                "radius": products.plateau.radius,
                "index": products.plateau.index,
                "background_level": products.plateau.background_level,
                "noise_sigma": products.plateau.noise_sigma,
                "window_start": products.plateau.window_start,
                "window_stop": products.plateau.window_stop,
            }
            if products.plateau is not None
            else None
        ),
        "sky_gradient": products.sky_gradient,
        "contaminant_masking": {
            "rule": products.contaminant_rule,
            "released_labels": [int(value) for value in products.released_labels],
            "released_pixels": int(
                np.count_nonzero(
                    np.isin(
                        np.asarray(products.segmentation),
                        np.asarray(products.released_labels, dtype=int),
                    )
                )
            ),
            "growth_pixels": int(products.contaminant_growth_pixels),
        },
    }

    validate_prepared_input_identity(input_identity, config, observation=observation)
    _validate_products_against_current_sources(
        config, products, observation=observation
    )
    _write_json_atomic(metadata_path, metadata)

    manifest = _artifact_manifest(directory, artifact_paths)
    _write_json_atomic(manifest_path, manifest)
    manifest_sha256 = _sha256_file(manifest_path)

    validate_prepared_input_identity(input_identity, config, observation=observation)
    _write_json_atomic(
        completion_path,
        {
            "schema_version": _PREPARATION_BUNDLE_SCHEMA_VERSION,
            "manifest": _PREPARATION_MANIFEST_NAME,
            "manifest_sha256": manifest_sha256,
        },
    )


def image_preparation_is_complete(config: str | Path | dict[str, Any]) -> bool:
    """Return whether a completed image preparation exists on disk.

    Parameters
    ----------
    config : dict, str, or pathlib.Path
        Resolved configuration dictionary or path to a YAML configuration
        file.

    Returns
    -------
    bool
        True when the completion marker is present.

    Notes
    -----
    The marker is written last, after every required product has been
    validated, so its presence identifies a finished preparation. It does not
    assert that those products match the current inputs: that identity is
    validated, fail-closed, by :func:`load_image_preparation_products`.
    """
    if isinstance(config, (str, Path)):
        resolved = load_resolved_config(config)
    else:
        resolved = config

    directory = pipeline_paths(resolved)["image_preparation"]["dir"]

    return (directory / _PREPARATION_COMPLETE_NAME).is_file()


def load_image_preparation_products(
    config: str | Path | dict[str, Any],
) -> PreparedObservation:
    """Load saved image-preparation products and diagnostics.

    Parameters
    ----------
    config : dict, str, or pathlib.Path
        Resolved configuration dictionary or path to a YAML configuration
        file.

    Returns
    -------
    PreparedObservation
        Reconstructed image-preparation products, including optional target
        geometry, radial profile, plateau, sky region, preliminary cutout,
        and preliminary segmentation when these were saved.

    Notes
    -----
    Persisted products are accepted only when their immutable FITS, curated
    mask, WCS, and preparation-configuration identity matches the current
    inputs. Products without this identity must be regenerated. The canonical
    fitting mask is mandatory.
    """
    if isinstance(config, (str, Path)):
        resolved = load_resolved_config(config)
    else:
        resolved = config

    paths = pipeline_paths(resolved)["image_preparation"]
    artifact_names = _load_and_verify_preparation_bundle(paths["dir"])

    with open(paths["dir"] / _PREPARATION_METADATA_NAME, "r") as f:
        metadata = json.load(f)

    validate_prepared_input_identity(metadata.get("input_identity"), resolved)

    prepared_data = np.asarray(fits.getdata(paths["prepared_image"]), dtype=float)
    noise = np.asarray(fits.getdata(paths["noise_map"]), dtype=float)
    external_mask_path = paths["dir"] / "external_mask.npy"
    external_mask = (
        np.load(external_mask_path).astype(bool)
        if "external_mask.npy" in artifact_names
        else None
    )
    _validate_prepared_arrays(
        prepared_data=prepared_data, noise=noise, excluded=external_mask
    )
    contaminant_mask = load_external_mask(
        paths["mask"], expected_shape=prepared_data.shape
    )

    cutout = np.load(paths["dir"] / "large_cutout.npy")
    target_segment = np.load(paths["dir"] / "target_segment.npy")
    segmentation = np.load(paths["dir"] / "segmentation.npy")

    automatic_mask_path = paths["dir"] / "automatic_mask.npy"
    automatic_mask = np.load(automatic_mask_path).astype(bool)

    fitting_mask_fits_path = paths.get("fitting_mask")
    fitting_mask_npy_path = paths["dir"] / "fitting_mask.npy"
    if fitting_mask_fits_path is None or not fitting_mask_fits_path.is_file():
        raise RuntimeError(
            "Identity-era image-preparation bundle is incomplete: the "
            "canonical fitting mask is missing."
        )
    fitting_mask = load_external_mask(
        fitting_mask_fits_path, expected_shape=prepared_data.shape
    )
    fitting_mask_npy = build_fitting_mask(np.load(fitting_mask_npy_path))
    if not np.array_equal(fitting_mask, fitting_mask_npy):
        raise RuntimeError(
            "The persisted fitting-mask FITS and NPY artifacts disagree."
        )

    if fitting_mask.shape != prepared_data.shape:
        raise RuntimeError(
            "The saved fitting mask shape does not match the prepared image."
        )

    preliminary_cutout_path = paths["dir"] / "preliminary_cutout.npy"
    preliminary_cutout = (
        np.load(preliminary_cutout_path)
        if "preliminary_cutout.npy" in artifact_names
        else None
    )

    preliminary_segmentation_path = paths["dir"] / "preliminary_segmentation.npy"
    preliminary_segmentation = (
        np.load(preliminary_segmentation_path)
        if "preliminary_segmentation.npy" in artifact_names
        else None
    )

    original_image_path = paths["dir"] / "original_image.npy"
    original_image = (
        np.load(original_image_path) if "original_image.npy" in artifact_names else None
    )

    geometry_data = metadata.get("geometry")
    geometry = (
        TargetGeometry(
            x0=float(geometry_data["x0"]),
            y0=float(geometry_data["y0"]),
            q=float(geometry_data["q"]),
            theta=float(geometry_data["theta"]),
        )
        if geometry_data is not None
        else None
    )

    plateau_data = metadata.get("plateau")
    plateau = (
        PlateauResult(
            radius=float(plateau_data["radius"]),
            index=int(plateau_data["index"]),
            background_level=float(plateau_data["background_level"]),
            noise_sigma=float(plateau_data["noise_sigma"]),
            window_start=int(plateau_data["window_start"]),
            window_stop=int(plateau_data["window_stop"]),
        )
        if plateau_data is not None
        else None
    )

    radial_profile_path = paths["dir"] / "radial_profile.npz"
    if "radial_profile.npz" in artifact_names:
        with np.load(radial_profile_path) as profile_data:
            radial_profile = RadialProfile(
                radius=profile_data["radius"],
                profile=profile_data["profile"],
                n_pixels=profile_data["n_pixels"],
                scatter=profile_data["scatter"],
                area=profile_data["area"],
            )
    else:
        radial_profile = None

    sky_region_path = paths["dir"] / "sky_region.npz"
    if "sky_region.npz" in artifact_names and plateau is not None:
        with np.load(sky_region_path) as sky_data:
            sky_region = SkyRegion(
                mask=sky_data["mask"].astype(bool),
                radius_map=sky_data["radius_map"],
                plateau=plateau,
                inner_radius=float(sky_data["inner_radius"]),
                outer_radius=float(sky_data["outer_radius"]),
                n_pixels=int(sky_data["n_pixels"]),
                coverage=float(sky_data["coverage"]),
            )
    else:
        sky_region = None

    # Bundles written before the contaminant rule masked every segment.
    contaminant_masking = metadata.get(
        "contaminant_masking", {"rule": "all_segments", "released_labels": []}
    )

    products = PreparedObservation(
        cutout=cutout,
        prepared_data=prepared_data,
        noise=noise,
        automatic_mask=automatic_mask,
        fitting_mask=fitting_mask,
        target_segment=target_segment,
        contaminant_mask=contaminant_mask,
        segmentation=segmentation,
        background=float(metadata["background"]),
        target_x=int(metadata["target_x"]),
        target_y=int(metadata["target_y"]),
        target_label=int(metadata["target_label"]),
        cutout_mode=metadata.get("cutout_mode", "fixed"),
        original_image=original_image,
        external_mask=external_mask,
        fitting_mask_mode=metadata.get("fitting_mask_mode", "union"),
        cutout_bounds=metadata.get("cutout_bounds"),
        working_region=metadata.get("working_region"),
        geometry=geometry,
        radial_profile=radial_profile,
        plateau=plateau,
        sky_region=sky_region,
        preliminary_cutout=preliminary_cutout,
        preliminary_segmentation=preliminary_segmentation,
        sky_gradient=metadata.get("sky_gradient"),
        contaminant_rule=str(contaminant_masking["rule"]),
        released_labels=tuple(
            int(value) for value in contaminant_masking["released_labels"]
        ),
        # Bundles written before AD-051 did not grow the masks.
        contaminant_growth_pixels=int(contaminant_masking.get("growth_pixels", 0)),
    )
    _validate_products_for_persistence(products)
    _validate_products_against_current_sources(resolved, products)
    return products
