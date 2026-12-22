"""Configuration loading, validation, and resolution for BayMorph pipelines."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from copy import deepcopy
from datetime import date, time
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from baymorph.core.correlated_noise import (
    FIELD_SEPARATED_GROWTH_PIXELS,
    SKY_CORRELATION_ESTIMATORS,
)
from baymorph.core.header_metadata import validate_declarations
from baymorph.core.observation import Observation, resolve_seeing_fwhm_pixels
from baymorph.fitting.backends import (
    resolve_configured_sampler_seed,
    sampler_envelope_options,
    validate_native_sampler_options,
)
from baymorph.fitting.execution import resolve_sampler_execution
from baymorph.fitting.fast import FAST_DEFAULTS, resolve_fast_settings
from baymorph.likelihood.factory import (
    NEAREST_NEIGHBOR_FACTORIZATION_OPTIONS,
    normalize_likelihood_type,
)
from baymorph.pipeline.opening import validate_region
from baymorph.pipeline.psf_candidate_screen import (
    DEFAULT_POINT_SOURCE_SCREEN,
    POINT_SOURCE_SCREEN_RULES,
)

REQUIRED_TOP_LEVEL_KEYS = ("object", "data", "outputs")

LIKELIHOOD_DEFAULTS = {
    # AD-047: the noise model of every fit run from a configuration. Its
    # factorization is fixed; the effective gain has no default and every
    # configuration declares it.
    "correlated_gaussian": {
        "type": "correlated_gaussian",
        "include_normalization": True,
        "factorization": {"type": "nearest_neighbor", "max_neighbors": 24},
    }
}
"""Defaults of each likelihood type, applied only to a block of that type."""

DEFAULT_CONTAMINANT_GROWTH_PIXELS = FIELD_SEPARATED_GROWTH_PIXELS
"""Default growth of the contaminant masks, in pixels, when the preparation
masks its detected segments (``data.mask_mode: union``): the growth with
which the likelihood support and the field-separated sky correlation were
validated (AD-051). A curated mask used as it is, with ``exact`` or
``replace``, is not grown."""


def default_contaminant_growth_pixels(mask_mode: str) -> int:
    """Return the default growth of the contaminant masks for a mask mode."""
    if str(mask_mode).strip().lower() == "union":
        return DEFAULT_CONTAMINANT_GROWTH_PIXELS

    return 0


SAMPLER_DEFAULTS = {
    "pocomc": {
        "name": "pocomc",
        "execution": {"processes": "auto", "progress": True},
        "init": {},
        "run": {},
    },
    "dynesty": {
        "name": "dynesty",
        "mode": "static",
        "execution": {"processes": "auto", "progress": True},
        "init": {},
        "run": {},
    },
    "nautilus": {
        "name": "nautilus",
        "execution": {"processes": "auto", "progress": True},
        "init": {},
        "run": {},
    },
}


DATA_KEYS = (
    "image_path",
    "hdu",
    "calibration",
    "region",
    "pixel_scale",
    "target_position",
    "cutout",
    "mask_path",
    "mask_mode",
)
"""Entries of the ``data`` section; any other entry is refused."""


PSF_CANDIDATE_SELECTION_KEYS = (
    "auto",
    "target_n_candidates",
    "min_area",
    "max_area",
    "min_peak",
    "max_peak",
    "min_peak_snr",
    "max_eccentricity",
    "max_elongation",
    "edge_margin",
    "galaxy_exclusion_box",
    "sigma_factor",
    "size_margin",
    "min_half_size",
    "max_half_size",
    "isolation_margin",
    "point_source_screen",
)
"""Entries of ``psf.empirical.candidate_selection``; any other is refused."""

PSF_CONSTRUCTION_KEYS = (
    "centroid_tolerance_pixels",
    "sky_inner_radius",
    "sky_outer_radius",
    "mask_growth_pixels",
    "support_half_size",
)
"""Entries of ``psf.empirical.construction``; any other is refused."""

TOP_LEVEL_SECTIONS = (
    "object",
    "data",
    "outputs",
    "preparation",
    "psf",
    "fit",
    "diagnostics",
    "simulation",
)
"""Top-level sections of a single-observation configuration; any other is
refused."""

CLOSED_SECTION_KEYS = {
    "object": ("name",),
    "outputs": ("root", "overwrite"),
    "data.cutout": (
        "mode",
        "size",
        "initial_factor",
        "min_size",
        "max_size",
        "sky_margin",
    ),
    "preparation": ("background", "noise", "masking", "detection"),
    "preparation.background": ("box_size", "filter_size"),
    "preparation.detection": ("n_sigma", "n_levels", "n_pixels"),
    "psf": ("type", "gaussian", "empirical"),
    "psf.gaussian": ("fwhm",),
    "psf.empirical": ("candidate_selection", "construction"),
    "fit.comparison": ("enabled", "metric"),
}
"""Entries of further sections, by dotted path; any other entry is refused.

The sections ``data``, ``fit``, ``fit.background``, ``fit.sampler``,
``preparation.masking``, ``preparation.noise`` and the two sections under
``psf.empirical`` are closed by their own checks, and so are
``fit.likelihood`` and its ``factorization`` under the correlated Gaussian
likelihood.
"""

LIKELIHOOD_KEYS = ("type", "include_normalization", "factorization", "effective_gain")
"""Entries of ``fit.likelihood`` under the correlated Gaussian likelihood, the
only type that a fit run from a configuration accepts. The entries of its
``factorization`` are those of the nearest-neighbour factorization
(``NEAREST_NEIGHBOR_FACTORIZATION_OPTIONS``)."""

_LIKELIHOOD_KEYS_REFUSED_BY_THE_FIT = ("noise", "correlation_logdet", "calibration")
"""Entries of ``fit.likelihood`` that the fit refuses, each with its own
reason, so configuration validation leaves them to it."""


DEFAULT_CONFIG = {
    "data": {
        "hdu": None,
        "mask_path": None,
        "mask_mode": "union",
        "pixel_scale": None,
        "target_position": None,
        "cutout": {"mode": "fixed", "size": None},
    },
    "outputs": {"overwrite": False},
    "preparation": {
        # Mesh-background settings that no preparation step reads any more.
        # They stay because the preparation section is part of the identity
        # of persisted preparation products.
        "background": {"box_size": 30, "filter_size": 3},
        "noise": {
            # The estimator of the sky correlation of AD-047;
            # "field_separated" (AD-051) is declared for a sky that also
            # holds a large-scale field.
            "sky_correlation": "autocovariance"
        },
        "masking": {
            "negative_threshold_sigma": 5.0,
            # Only the segments that still hold a source above the smooth
            # light of the target are masked; "all_segments" masks every
            # detected segment, as before this rule.
            "contaminant_rule": "local_excess",
            # Pixels within this distance of a masked segment are excluded
            # from the sky region and the likelihood support (AD-051); 0
            # when data.mask_mode is "exact" or "replace".
            "contaminant_growth_pixels": DEFAULT_CONTAMINANT_GROWTH_PIXELS,
        },
        "detection": {"n_sigma": 3.0, "n_levels": 32, "n_pixels": 20},
    },
    "psf": {
        "type": "empirical",
        "empirical": {
            "candidate_selection": {
                "auto": True,
                "target_n_candidates": 30,
                "min_area": 10,
                "max_area": 800,
                "min_peak": 20,
                "max_peak": 80000,
                "min_peak_snr": 30.0,
                "max_eccentricity": 0.8,
                "max_elongation": 2.5,
                "edge_margin": 30,
                "galaxy_exclusion_box": None,
                "sigma_factor": 4.0,
                "size_margin": 4,
                "min_half_size": 12,
                "max_half_size": 30,
                "isolation_margin": 2,
                # The candidates are screened for point sources before the
                # first target_n_candidates are kept; "none" selects them by
                # shape only, as before the screen.
                "point_source_screen": DEFAULT_POINT_SOURCE_SCREEN,
            },
            "construction": {
                "centroid_tolerance_pixels": 0.05,
                # Radii of the builder of AD-046, validated on the test
                # bench of the PSF workstream; they enter the PSF identity.
                "sky_inner_radius": 80.0,
                "sky_outer_radius": 160.0,
                "mask_growth_pixels": 5,
                "support_half_size": 64,
            },
        },
    },
    "fit": {
        "models": ["single_sersic"],
        "likelihood": deepcopy(LIKELIHOOD_DEFAULTS["correlated_gaussian"]),
        # AD-057: "evidence" runs fit.sampler; "fast" runs fit.fast and writes
        # no evidence.
        "mode": "evidence",
        "fast": deepcopy(FAST_DEFAULTS),
        "sampler": {"name": "nautilus"},
        "comparison": {"enabled": False, "metric": "bayes_factor"},
        "background": {
            "model": "constant",
            "priors": {
                "background_level": {"type": "uniform", "lower": -50.0, "upper": 50.0},
                "background_gradient_x": {
                    "type": "uniform",
                    "lower": -0.1,
                    "upper": 0.1,
                },
                "background_gradient_y": {
                    "type": "uniform",
                    "lower": -0.1,
                    "upper": 0.1,
                },
            },
        },
        "priors": {
            "single_sersic": {
                "re": {"type": "uniform", "lower": 1.0, "upper": 120.0},
                "n": {"type": "uniform", "lower": 0.5, "upper": 6.0},
                "q": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "theta": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "x0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_x",
                },
                "y0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_y",
                },
            },
            "double_sersic": {
                "re_bulge": {"type": "uniform", "lower": 1.0, "upper": 30.0},
                "n_bulge": {"type": "uniform", "lower": 1.5, "upper": 6.0},
                "re_disk": {"type": "uniform", "lower": 10.0, "upper": 120.0},
                "n_disk": {"type": "uniform", "lower": 0.5, "upper": 3.0},
                "q": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "theta": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "x0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_x",
                },
                "y0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_y",
                },
            },
            "sersic_point_source": {
                "re": {"type": "uniform", "lower": 1.0, "upper": 120.0},
                "n": {"type": "uniform", "lower": 0.5, "upper": 6.0},
                "q": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "theta": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "x0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_x",
                },
                "y0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_y",
                },
            },
            "bulge_disk": {
                "re_bulge": {"type": "uniform", "lower": 1.0, "upper": 30.0},
                "n_bulge": {"type": "uniform", "lower": 1.5, "upper": 6.0},
                "q_bulge": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "theta_bulge": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "re_disk": {"type": "uniform", "lower": 10.0, "upper": 120.0},
                "q_disk": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "theta_disk": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "x0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_x",
                },
                "y0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_y",
                },
            },
            "boxy_sersic": {
                "re": {"type": "uniform", "lower": 1.0, "upper": 120.0},
                "n": {"type": "uniform", "lower": 0.5, "upper": 6.0},
                "q": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "c0": {"type": "uniform", "lower": -0.5, "upper": 1.0},
                "theta": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "x0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_x",
                },
                "y0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_y",
                },
            },
            "core_sersic": {
                "re": {"type": "uniform", "lower": 1.0, "upper": 120.0},
                # The core scale must stay at least 0.02 px over the prior
                # (validated_domains.MINIMUM_CORE_SCALE). Its smallest value
                # over these priors is 0.029 px, at re = 1, n = 1.5, rb = 20
                # and alpha = 0.5; from n = 0.5 it fell to 1.6e-5 px.
                "n": {"type": "uniform", "lower": 1.5, "upper": 6.0},
                "rb": {"type": "uniform", "lower": 0.5, "upper": 20.0},
                "gamma": {"type": "uniform", "lower": 0.0, "upper": 0.9},
                "alpha": {"type": "uniform", "lower": 0.5, "upper": 2.0},
                "q": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "theta": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "x0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_x",
                },
                "y0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_y",
                },
            },
            "bulge_broken_disk": {
                "re_bulge": {"type": "uniform", "lower": 1.0, "upper": 30.0},
                "n_bulge": {"type": "uniform", "lower": 1.5, "upper": 6.0},
                "q_bulge": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "theta_bulge": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "h_in_disk": {"type": "uniform", "lower": 2.0, "upper": 80.0},
                "h_out_disk": {"type": "uniform", "lower": 2.0, "upper": 80.0},
                "rb_disk": {"type": "uniform", "lower": 5.0, "upper": 300.0},
                "wb_disk": {"type": "uniform", "lower": 0.5, "upper": 20.0},
                "q_disk": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "theta_disk": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "x0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_x",
                },
                "y0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_y",
                },
            },
            "bulge_disk_bar": {
                "re_bulge": {"type": "uniform", "lower": 1.0, "upper": 30.0},
                "n_bulge": {"type": "uniform", "lower": 1.5, "upper": 6.0},
                "q_bulge": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "theta_bulge": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "re_disk": {"type": "uniform", "lower": 10.0, "upper": 120.0},
                "q_disk": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "theta_disk": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "a_bar": {"type": "uniform", "lower": 5.0, "upper": 100.0},
                "alpha_bar": {"type": "uniform", "lower": 2.0, "upper": 5.0},
                "c0_bar": {"type": "uniform", "lower": 0.0, "upper": 3.5},
                "q_bar": {"type": "uniform", "lower": 0.3, "upper": 0.7},
                "theta_bar": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "x0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_x",
                },
                "y0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_y",
                },
            },
            "bulge_disk_ring": {
                "re_bulge": {"type": "uniform", "lower": 1.0, "upper": 30.0},
                "n_bulge": {"type": "uniform", "lower": 1.5, "upper": 6.0},
                "q_bulge": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "theta_bulge": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "re_disk": {"type": "uniform", "lower": 10.0, "upper": 120.0},
                "q_disk": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "theta_disk": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "r_ring": {"type": "uniform", "lower": 5.0, "upper": 200.0},
                "sigma_ring": {"type": "uniform", "lower": 2.0, "upper": 20.0},
                "q_ring": {"type": "uniform", "lower": 0.5, "upper": 1.0},
                "theta_ring": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "x0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_x",
                },
                "y0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_y",
                },
            },
            "bulge_disk_spiral": {
                "re_bulge": {"type": "uniform", "lower": 1.0, "upper": 30.0},
                "n_bulge": {"type": "uniform", "lower": 1.5, "upper": 6.0},
                "q_bulge": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "theta_bulge": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "re_disk": {"type": "uniform", "lower": 10.0, "upper": 120.0},
                "q_disk": {"type": "uniform", "lower": 0.4, "upper": 1.0},
                "theta_disk": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
                "amplitude_spiral": {"type": "uniform", "lower": 0.0, "upper": 1.0},
                "winding_spiral": {"type": "uniform", "lower": -6.0, "upper": 6.0},
                "phase_spiral": {"type": "uniform", "lower": 0.0, "upper": "pi"},
                "r_in_spiral": {"type": "uniform", "lower": 1.0, "upper": 60.0},
                "x0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_x",
                },
                "y0": {
                    "type": "uniform",
                    "lower": -8.0,
                    "upper": 8.0,
                    "relative_to": "target_y",
                },
            },
        },
    },
    "diagnostics": {
        "format": "pdf",
        "corner": True,
        "residual": True,
        "radial_profile": True,
        "posterior_profile_bands": True,
    },
}


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a BayMorph pipeline configuration from a YAML file.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a YAML configuration file.

    Returns
    -------
    dict
        Raw configuration dictionary loaded from disk.

    Raises
    ------
    FileNotFoundError
        If the YAML file does not exist.
    ValueError
        If the file is empty or is not valid YAML. The message names the file
        and the line at which the reading stopped.
    TypeError
        If the YAML top level is not a mapping.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        try:
            config = yaml.safe_load(f)
        except (yaml.YAMLError, UnicodeDecodeError) as exc:
            # The message of PyYAML, with its lines and columns, on one line.
            reason = " ".join(str(exc).split())
            raise ValueError(
                f"Config file {path} is not valid YAML: {reason}"
            ) from exc

    if config is None:
        raise ValueError(f"Config file is empty: {path}")

    if not isinstance(config, dict):
        raise TypeError("Config file must define a YAML mapping at top level.")

    return config


def anchor_project_paths(
    config: Mapping[str, Any], config_path: str | Path
) -> dict[str, Any]:
    """Return a configuration whose relative paths are read from its project.

    A configuration file in a directory called ``configs`` belongs to the
    project that holds this directory. Its output root, its image and its
    curated mask, which defines the likelihood support, are then read from the
    project directory, so that the same configuration works from any folder of
    the project. :func:`load_resolved_config` applies this rule to every file
    of one image; the joint configuration and the configuration of each of its
    observations follow it too.

    Parameters
    ----------
    config : mapping
        Configuration loaded from ``config_path``.
    config_path : str or pathlib.Path
        File of the configuration.

    Returns
    -------
    dict
        The configuration with these relative paths made absolute; that of a
        file in any other directory is returned with its paths as they are,
        which are read from the working directory.
    """
    anchored = dict(config)
    directory = Path(config_path).expanduser().resolve().parent

    if directory.name != "configs":
        return anchored

    for section_name, key in (
        ("outputs", "root"),
        ("data", "image_path"),
        ("data", "mask_path"),
    ):
        section = anchored.get(section_name)
        value = section.get(key) if isinstance(section, Mapping) else None

        if (
            isinstance(value, (str, Path))
            and str(value).strip()
            and not Path(value).expanduser().is_absolute()
        ):
            path = (directory.parent / value).resolve()
            anchored[section_name] = {**section, key: str(path)}

    return anchored


def _validate_psf_builder_radii(construction: dict[str, Any]) -> None:
    """Validate the radii of the empirical-PSF builder of AD-046."""
    for key in ("sky_inner_radius", "sky_outer_radius"):
        if key not in construction:
            continue

        value = construction[key]

        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError(
                f"psf.empirical.construction.{key} must be a finite " "positive number."
            )

    for key, minimum in (("mask_growth_pixels", 0), ("support_half_size", 1)):
        if key not in construction:
            continue

        value = construction[key]

        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < minimum
        ):
            raise ValueError(
                f"psf.empirical.construction.{key} must be an integer of at "
                f"least {minimum}."
            )

    support = construction.get("support_half_size", 64)
    inner = construction.get("sky_inner_radius", 80.0)
    outer = construction.get("sky_outer_radius", 160.0)

    if not support < inner < outer:
        raise ValueError(
            "psf.empirical.construction needs support_half_size < "
            "sky_inner_radius < sky_outer_radius, so that the sky of each "
            "star is measured beyond its light."
        )


def validate_config(config: dict[str, Any]) -> None:
    """Validate required top-level BayMorph configuration entries.

    Parameters
    ----------
    config : dict
        Raw or partially resolved configuration dictionary.

    Raises
    ------
    ValueError
        If a required top-level section or required entry is missing, if a
        top-level section or an entry of a closed section is unknown, if
        ``object.name`` is not one directory name, if ``fit.models`` is not a
        list of distinct registered model names, if ``outputs.overwrite`` or
        ``fit.comparison.enabled`` is not a boolean, if
        ``fit.comparison.metric`` is not ``bayes_factor``, or if a number is
        not finite.
    TypeError
        If a top-level section, a closed section or ``fit.likelihood`` is not
        a mapping (``fit.likelihood`` may also be a string, the type), or if
        the configuration holds a non-string key, a date or a set.
    """
    # A section written as a list, a number, a string, a boolean or null would
    # be read as a mapping below and stop on an AttributeError, or be kept and
    # stop the run later; it is refused first, with the type found.
    for section in TOP_LEVEL_SECTIONS:
        if section in config and not isinstance(config[section], Mapping):
            value = config[section]
            found = "null" if value is None else type(value).__name__

            raise TypeError(
                f"Config section '{section}' must be a mapping, not {found}."
            )

    # The sampler section is closed too: a list was replaced by the defaults,
    # and null or a string stopped the resolution with an unrelated error.
    fit_section = config.get("fit") or {}

    if "sampler" in fit_section and not isinstance(fit_section["sampler"], Mapping):
        value = fit_section["sampler"]
        found = "null" if value is None else type(value).__name__

        raise TypeError(
            f"Config section 'fit.sampler' must be a mapping, not {found}."
        )

    missing = [key for key in REQUIRED_TOP_LEVEL_KEYS if key not in config]

    if missing:
        raise ValueError(f"Missing required config sections: {missing}")

    if "name" not in config["object"]:
        raise ValueError("Config section 'object' must contain 'name'.")

    _validate_object_name(config["object"]["name"])

    if "image_path" not in config["data"]:
        raise ValueError("Config section 'data' must contain 'image_path'.")

    unsupported_data_keys = sorted(
        {"noise_map_path", "psf_path"} & config["data"].keys()
    )

    if unsupported_data_keys:
        raise ValueError(
            "Unsupported configuration entries in section 'data': "
            f"{unsupported_data_keys}. "
            "External noise maps and direct PSF paths are not yet "
            "supported by the single-band production workflow."
        )

    if "external_mask_path" in config["data"]:
        raise ValueError(
            "Config data.external_mask_path is no longer supported. "
            "Declare the curated mask under data.mask_path."
        )

    unknown_data_keys = sorted(set(config["data"]) - set(DATA_KEYS))

    if unknown_data_keys:
        raise ValueError(
            "Unsupported configuration entries in section 'data': "
            f"{unknown_data_keys}. Available entries: {sorted(DATA_KEYS)}."
        )

    if "calibration" in config["data"]:
        validate_declarations(config["data"]["calibration"])

    validate_region(config["data"].get("region"))

    hdu = config["data"].get("hdu")

    if hdu is not None and (
        isinstance(hdu, bool)
        or not (
            (isinstance(hdu, int) and hdu >= 0)
            or (isinstance(hdu, str) and hdu.strip())
        )
    ):
        raise ValueError(
            "Config data.hdu must be a non-negative HDU index or a non-empty "
            f"extension name; got {hdu!r}."
        )

    mask_mode = str(config["data"].get("mask_mode", "union")).strip().lower()

    if mask_mode not in {"union", "exact", "replace"}:
        raise ValueError(
            "Config data.mask_mode must be one of 'union', 'exact', or " "'replace'."
        )

    if mask_mode in {"exact", "replace"} and not config["data"].get("mask_path"):
        raise ValueError(
            "Config data.mask_path is required when data.mask_mode is "
            f"{mask_mode!r}."
        )

    if "root" not in config["outputs"]:
        raise ValueError("Config section 'outputs' must contain 'root'.")

    if "masking" in config:
        raise ValueError(
            "Unsupported top-level configuration section 'masking'. "
            "The current single-band workflow constructs its automatic "
            "fitting mask during image preparation. The only masking control "
            "it exposes is 'preparation.masking'."
        )

    psf_construction_config = (
        config.get("psf", {}).get("empirical", {}).get("construction", {})
    )
    psf_candidate_config = (
        config.get("psf", {}).get("empirical", {}).get("candidate_selection", {})
    )

    if "max_peak" in psf_candidate_config:
        max_peak = psf_candidate_config["max_peak"]

        if max_peak == "auto":
            raise ValueError(
                "psf.empirical.candidate_selection.max_peak='auto' is "
                "unsafe because FITS saturation-keyword units are not "
                "guaranteed to match the science-image units. Supply an "
                "explicit finite positive numerical max_peak."
            )

        if (
            isinstance(max_peak, bool)
            or not isinstance(max_peak, Real)
            or not math.isfinite(float(max_peak))
            or float(max_peak) <= 0.0
        ):
            raise ValueError(
                "psf.empirical.candidate_selection.max_peak must be a "
                "finite positive number."
            )

    if "min_peak" in psf_candidate_config:
        min_peak = psf_candidate_config["min_peak"]

        if (
            isinstance(min_peak, bool)
            or not isinstance(min_peak, Real)
            or not math.isfinite(float(min_peak))
            or float(min_peak) < 0.0
        ):
            raise ValueError(
                "psf.empirical.candidate_selection.min_peak must be a "
                "finite non-negative number."
            )

    # The defaults apply after validation, so a declared limit is compared
    # with the default of the other one.
    candidate_defaults = DEFAULT_CONFIG["psf"]["empirical"]["candidate_selection"]
    min_peak = psf_candidate_config.get("min_peak", candidate_defaults["min_peak"])
    max_peak = psf_candidate_config.get("max_peak", candidate_defaults["max_peak"])

    if float(min_peak) >= float(max_peak):
        raise ValueError(
            f"psf.empirical.candidate_selection.min_peak {float(min_peak):.6g} "
            f"is not below max_peak {float(max_peak):.6g}, so no star can be "
            "selected for the PSF."
        )

    if "auto_size" in psf_construction_config:
        raise ValueError(
            "Unsupported configuration key "
            "'psf.empirical.construction.auto_size'. "
            "Empirical PSF sizing is controlled by candidate-selection "
            "cutout limits."
        )

    if "normalize" in psf_construction_config:
        raise ValueError(
            "Unsupported configuration key "
            "'psf.empirical.construction.normalize'. "
            "BayMorph always normalizes PSF kernels to unit sum."
        )

    # An unknown entry would be ignored silently, so a misspelled setting
    # never reached the PSF; it is refused instead.
    for section, entries, known in (
        ("candidate_selection", psf_candidate_config, PSF_CANDIDATE_SELECTION_KEYS),
        ("construction", psf_construction_config, PSF_CONSTRUCTION_KEYS),
    ):
        unknown = sorted(set(entries) - set(known))

        if unknown:
            raise ValueError(
                f"Unsupported configuration entries in psf.empirical.{section}: "
                f"{unknown}. Available entries: {sorted(known)}."
            )

    if "point_source_screen" in psf_candidate_config:
        screen = psf_candidate_config["point_source_screen"]

        if not isinstance(screen, str) or screen not in POINT_SOURCE_SCREEN_RULES:
            raise ValueError(
                "psf.empirical.candidate_selection.point_source_screen must be "
                f"one of {list(POINT_SOURCE_SCREEN_RULES)}, not {screen!r}."
            )

    if "centroid_tolerance_pixels" in psf_construction_config:
        tolerance = psf_construction_config["centroid_tolerance_pixels"]

        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, Real)
            or not math.isfinite(float(tolerance))
            or float(tolerance) <= 0.0
        ):
            raise ValueError(
                "psf.empirical.construction.centroid_tolerance_pixels "
                "must be a finite positive number."
            )

    _validate_psf_builder_radii(psf_construction_config)

    fit_config = config.get("fit", {})

    allowed_fit_keys = {
        "models",
        "likelihood",
        "mode",
        "fast",
        "sampler",
        "comparison",
        "background",
        "priors",
    }

    unknown_fit_keys = sorted(set(fit_config) - allowed_fit_keys)

    if unknown_fit_keys:
        raise ValueError(
            "Unsupported configuration entries in section 'fit': "
            f"{unknown_fit_keys}. Available entries: "
            f"{sorted(allowed_fit_keys)}."
        )

    if "models" in fit_config:
        _validate_fit_models(fit_config["models"])

    if "mode" in fit_config:
        normalize_inference_mode(fit_config["mode"])

    if "fast" in fit_config:
        if not isinstance(fit_config["fast"], Mapping):
            raise TypeError("fit.fast must be a mapping.")

        resolve_fast_settings(fit_config["fast"])

    if "likelihood" in fit_config:
        _refuse_unknown_likelihood_entries(fit_config["likelihood"])

    # An unknown entry of fit.background, such as a misspelt 'priors', would be
    # ignored silently; it is refused instead, and so is a section or a block
    # of priors that is not a mapping.
    if "background" in fit_config:
        _background_priors(fit_config["background"])

        allowed_background_keys = {"model", "priors"}

        unknown_background_keys = sorted(
            set(fit_config["background"]) - allowed_background_keys
        )

        if unknown_background_keys:
            raise ValueError(
                "Unsupported configuration entries in section 'fit.background': "
                f"{unknown_background_keys}. Available entries: "
                f"{sorted(allowed_background_keys)}."
            )

    background_config = fit_config.get("background", {})

    if "model" in background_config:
        background_model = str(background_config["model"]).strip().lower()

        if background_model not in {"constant", "plane"}:
            raise ValueError(
                "Unsupported fit.background.model "
                f"{background_model!r}. "
                "Available models: 'constant', 'plane'."
            )

    preparation_config = config.get("preparation", {})

    unsupported_preparation_entries = []

    if "method" in preparation_config.get("background", {}):
        unsupported_preparation_entries.append("preparation.background.method")

    if "method" in preparation_config.get("noise", {}):
        unsupported_preparation_entries.append("preparation.noise.method")

    if unsupported_preparation_entries:
        raise ValueError(
            "Unsupported fixed configuration entries: "
            f"{unsupported_preparation_entries}. "
            "The single-band production workflow currently uses empirical "
            "background estimation, and measures the noise scale from "
            "residuals about a plane fitted to the sky region."
        )

    detection_config = preparation_config.get("detection", {})

    if "npixels" in detection_config:
        raise ValueError(
            "Unsupported configuration key "
            "'preparation.detection.npixels'. "
            "Use 'preparation.detection.n_pixels' instead."
        )

    masking_config = preparation_config.get("masking", {})

    unsupported_masking_entries = sorted(
        set(masking_config)
        - {"negative_threshold_sigma", "contaminant_rule", "contaminant_growth_pixels"}
    )

    if unsupported_masking_entries:
        raise ValueError(
            "Unsupported configuration entries in preparation.masking: "
            f"{unsupported_masking_entries}. "
            "Available entries: ['contaminant_growth_pixels', "
            "'contaminant_rule', 'negative_threshold_sigma']."
        )

    contaminant_rule = masking_config.get("contaminant_rule", "local_excess")

    if contaminant_rule not in ("local_excess", "all_segments"):
        raise ValueError(
            "Config preparation.masking.contaminant_rule must be "
            "'local_excess' or 'all_segments', not "
            f"{contaminant_rule!r}."
        )

    mask_mode = str(config.get("data", {}).get("mask_mode", "union")).strip().lower()
    contaminant_growth = masking_config.get(
        "contaminant_growth_pixels", default_contaminant_growth_pixels(mask_mode)
    )

    if (
        isinstance(contaminant_growth, bool)
        or not isinstance(contaminant_growth, Integral)
        or contaminant_growth < 0
    ):
        raise ValueError(
            "Config preparation.masking.contaminant_growth_pixels must be a "
            "non-negative integer number of pixels."
        )

    if contaminant_growth > 0 and mask_mode in {"exact", "replace"}:
        raise ValueError(
            "Config preparation.masking.contaminant_growth_pixels grows the "
            "detected contaminant segments, which data.mask_mode "
            f"{mask_mode!r} does not use: set it to 0, or use mask_mode "
            "'union'."
        )

    noise_config = preparation_config.get("noise", {})
    unsupported_noise_entries = sorted(
        set(noise_config) - {"sky_correlation", "method"}
    )

    if unsupported_noise_entries:
        raise ValueError(
            "Unsupported configuration entries in preparation.noise: "
            f"{unsupported_noise_entries}. "
            "Available entries: ['sky_correlation']."
        )

    sky_correlation = noise_config.get("sky_correlation", "autocovariance")

    if (
        not isinstance(sky_correlation, str)
        or sky_correlation not in SKY_CORRELATION_ESTIMATORS
    ):
        raise ValueError(
            "Config preparation.noise.sky_correlation must be one of "
            f"{list(SKY_CORRELATION_ESTIMATORS)}, not {sky_correlation!r}."
        )

    if (
        sky_correlation == "field_separated"
        and contaminant_growth != FIELD_SEPARATED_GROWTH_PIXELS
    ):
        requirement = (
            f"{FIELD_SEPARATED_GROWTH_PIXELS} px, which data.mask_mode "
            f"{mask_mode!r} does not apply"
            if mask_mode in {"exact", "replace"}
            else f"{FIELD_SEPARATED_GROWTH_PIXELS} px"
        )
        raise ValueError(
            "Config preparation.noise.sky_correlation 'field_separated' was "
            "validated on sky regions whose detected contaminant masks are "
            "grown by preparation.masking.contaminant_growth_pixels: "
            f"{requirement}."
        )

    negative_threshold = masking_config.get("negative_threshold_sigma")

    if negative_threshold is not None:
        if isinstance(negative_threshold, bool) or not isinstance(
            negative_threshold, Real
        ):
            raise ValueError(
                "Config preparation.masking.negative_threshold_sigma must be "
                "a number of noise scales, or null to disable the criterion."
            )

        if (
            not math.isfinite(float(negative_threshold))
            or float(negative_threshold) <= 0.0
        ):
            raise ValueError(
                "Config preparation.masking.negative_threshold_sigma must be "
                "finite and positive."
            )

    _refuse_unknown_entries(config)

    overwrite = config["outputs"].get("overwrite", False)

    # bool() would read the string 'false' as true.
    if not isinstance(overwrite, bool):
        raise ValueError(
            f"Config outputs.overwrite must be true or false, not {overwrite!r}."
        )

    # A truthy value such as 1 or "true" would pass the checks of an enabled
    # comparison, which test for true, and still start the comparison.
    comparison_enabled = fit_config.get("comparison", {}).get("enabled", False)

    if not isinstance(comparison_enabled, bool):
        raise ValueError(
            "Config fit.comparison.enabled must be true or false, not "
            f"{comparison_enabled!r}."
        )

    # Another metric was refused only when the comparison was enabled, after
    # every model had been fitted; it is refused here, whether or not the
    # comparison is enabled.
    comparison_metric = fit_config.get("comparison", {}).get("metric", "bayes_factor")

    if not (isinstance(comparison_metric, str) and comparison_metric == "bayes_factor"):
        raise ValueError(
            f"Unsupported model-comparison metric {comparison_metric!r} in "
            "fit.comparison.metric. Supported metric: 'bayes_factor'."
        )

    _refuse_unrecordable_values(config, "")


def _validate_object_name(name: Any) -> None:
    """Refuse an ``object.name`` that is not one directory name.

    The products of a target are written to ``outputs.root/object.name``. An
    empty name would write them into the root itself, shared by every target
    so named; ``..``, an absolute path or a name with a path separator would
    write them outside the root, or deeper inside it.
    """
    text = "" if name is None else str(name)

    if not text.strip():
        raise ValueError(
            "Config object.name must be a non-empty name: the products of the "
            "target are written to outputs.root/object.name."
        )

    if text.strip() in {".", ".."} or "/" in text or "\\" in text:
        raise ValueError(
            f"Config object.name {text!r} must be one directory name, without "
            "'/' or '\\' and other than '.' or '..': the products of the target "
            "are written to outputs.root/object.name, and this name would put "
            "them elsewhere."
        )


def _validate_fit_models(models: Any) -> None:
    """Refuse a ``fit.models`` that is not a list of distinct registered models.

    An empty list would report a completed fit without fitting anything, a
    single name outside a list would be read one character at a time, and a
    repeated model would stop on the completion marker of its own first fit.
    """
    from baymorph.models import registered_models

    if not isinstance(models, list) or not models:
        raise ValueError(
            "Config fit.models must be a list of at least one model name, "
            f"such as [single_sersic]; got {models!r}."
        )

    available = registered_models()
    unknown = [
        name for name in models if not isinstance(name, str) or name not in available
    ]

    if unknown:
        raise ValueError(
            f"Unknown model in fit.models: {', '.join(map(repr, unknown))}. "
            f"Available models: {', '.join(available)}."
        )

    repeated = sorted({name for name in models if models.count(name) > 1})

    if repeated:
        raise ValueError(
            f"Config fit.models names {', '.join(map(repr, repeated))} more than "
            "once: each model is fitted once, in its own directory."
        )


def _refuse_unrecordable_values(value: Any, path: str) -> None:
    """Refuse a value of a YAML file that the provenance of a fit cannot record.

    The completion marker of a fit hashes its configuration, except what
    cannot change the fit, and the signature of its checkpoint hashes its
    settings; the whole configuration is held to their rule. A YAML file can
    hold a date, a set, a non-finite number or a non-string key, which they
    cannot hash, so the run would stop only after the sampling; these are
    refused here, before any work, with the key path. ``null`` stays legal.
    A Python object passed in a dictionary configuration, such as a native
    sampler option, is not judged here: the fit checks that it can record
    the configuration before it samples.
    """
    where = path or "the top level"

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, Real) and not isinstance(value, Integral):
        if not math.isfinite(float(value)):
            raise ValueError(
                f"Config entry '{where}' is {value!r}, which is not finite: "
                "every number of a configuration must be finite. Omit the "
                "entry to keep its default, such as the unlimited default of "
                "a native sampler option, or declare a finite value."
            )

        return

    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"Config entry '{where}' has the key {key!r} of type "
                    f"{type(key).__name__}: every key of a configuration "
                    "must be a string; quote it in YAML."
                )

            _refuse_unrecordable_values(item, f"{path}.{key}" if path else key)

        return

    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _refuse_unrecordable_values(item, f"{where}[{index}]")

        return

    if isinstance(value, (date, time, set, frozenset)):
        raise TypeError(
            f"Config entry '{where}' holds a {type(value).__name__} value, "
            f"{value!r}, which BayMorph cannot record in the provenance of a "
            "fit. Quote it in YAML to keep it as a string."
        )


def _refuse_unknown_entries(config: Mapping[str, Any]) -> None:
    """Refuse an unknown top-level section or entry of a closed section.

    An unknown entry would be merged beside the defaults and ignored, so a
    misspelt setting, such as ``preparation.detection.nsigma``, would leave
    the default in force; it is refused instead, with the accepted entries.
    """
    unknown_sections = sorted(set(config) - set(TOP_LEVEL_SECTIONS), key=str)

    if unknown_sections:
        raise ValueError(
            f"Unsupported top-level configuration sections: {unknown_sections}. "
            f"Available sections: {sorted(TOP_LEVEL_SECTIONS)}."
        )

    for section, known in CLOSED_SECTION_KEYS.items():
        entries: Any = config
        absent = False

        for key in section.split("."):
            if not isinstance(entries, Mapping) or key not in entries:
                absent = True
                break

            entries = entries[key]

        if absent:
            continue

        if not isinstance(entries, Mapping):
            raise TypeError(f"Config section '{section}' must be a mapping.")

        unknown = sorted(set(entries) - set(known), key=str)

        if unknown:
            raise ValueError(
                f"Unsupported configuration entries in section '{section}': "
                f"{unknown}. Available entries: {sorted(known)}."
            )


def _refuse_unknown_likelihood_entries(likelihood: Any) -> None:
    """Refuse an unknown entry of ``fit.likelihood`` or of its factorization.

    The fit refused such an entry only when it built the likelihood, after
    the preparation and the PSF; it is refused here, with the accepted
    entries. A string names the likelihood type. The entries checked are
    those of the correlated Gaussian, the only type that a fit run from a
    configuration accepts: the fit refuses another type with its own reason,
    so its options, and ``effective_gain`` under it, are left to the fit.
    ``noise``, ``correlation_logdet`` and ``calibration`` are left to the fit
    as well, which refuses each with its own reason.
    """
    if likelihood is None or isinstance(likelihood, str):
        return

    if not isinstance(likelihood, Mapping):
        raise TypeError(
            "Config fit.likelihood must be a mapping, or a string that names "
            f"the likelihood type, not {type(likelihood).__name__}."
        )

    likelihood_type = normalize_likelihood_type(
        str(likelihood.get("type", "correlated_gaussian"))
    )

    if likelihood_type != "correlated_gaussian":
        return

    unknown = sorted(
        set(likelihood)
        - set(LIKELIHOOD_KEYS)
        - set(_LIKELIHOOD_KEYS_REFUSED_BY_THE_FIT),
        key=str,
    )

    if unknown:
        raise ValueError(
            "Unsupported configuration entries in section 'fit.likelihood': "
            f"{unknown}. Available entries: {sorted(LIKELIHOOD_KEYS)}."
        )

    factorization = likelihood.get("factorization")

    if factorization is None:
        return

    if not isinstance(factorization, Mapping):
        raise TypeError(
            "Config fit.likelihood.factorization must be a mapping, not "
            f"{type(factorization).__name__}."
        )

    known = NEAREST_NEIGHBOR_FACTORIZATION_OPTIONS
    unknown = sorted(set(factorization) - set(known), key=str)

    if unknown:
        raise ValueError(
            "Unsupported configuration entries in section "
            f"'fit.likelihood.factorization': {unknown}. Available entries: "
            f"{sorted(known)}."
        )


def _prior_support(prior) -> tuple[float, float]:
    """Return the smallest and largest value a parsed prior can take."""
    from baymorph.fitting.priors import FixedPrior, NormalPrior

    if isinstance(prior, FixedPrior):
        return prior.value, prior.value

    if isinstance(prior, NormalPrior):
        return -math.inf, math.inf

    return float(prior.lower), float(prior.upper)


def _require_validated_support(
    prior,
    bounds: tuple[float | None, float | None],
    *,
    model_name: str,
    parameter_name: str,
) -> None:
    """Reject a prior whose support leaves the validated rendering domain."""
    low, high = _prior_support(prior)
    lower, upper = bounds

    if (lower is not None and low < lower) or (upper is not None and high > upper):
        domain = (
            f"[{'-inf' if lower is None else f'{lower:g}'}, "
            f"{'inf' if upper is None else f'{upper:g}'}]"
        )

        raise ValueError(
            f"The prior of fit.priors.{model_name}.{parameter_name} spans "
            f"[{low:g}, {high:g}], beyond {domain}, the domain in which the "
            f"rendering of {model_name!r} is validated."
        )


def _require_psf_validated_support(
    prior,
    bounds: tuple[float | None, float | None],
    *,
    location: str,
    psf_type: str,
) -> None:
    """Reject a prior whose support leaves a domain that depends on the PSF.

    Parameters
    ----------
    prior : Prior
        The parsed prior.
    bounds : pair of float or None
        Bounds of :func:`baymorph.models.validated_domains.psf_validated_domain`,
        with ``None`` for an open side.
    location : str
        Where the prior is declared, named in the message.
    psf_type : str
        The ``psf.type`` under which the bounds hold, named in the message.

    Raises
    ------
    ValueError
        If the support of the prior leaves the bounds. The message names the
        bounds and the PSF type.
    """
    low, high = _prior_support(prior)
    lower, upper = bounds

    if (lower is not None and low < lower) or (upper is not None and high > upper):
        domain = (
            f"[{'-inf' if lower is None else f'{lower:g}'}, "
            f"{'inf' if upper is None else f'{upper:g}'}]"
        )

        raise ValueError(
            f"The prior of {location} spans [{low:g}, {high:g}], beyond "
            f"{domain}, the domain in which the rendering of the axis ratio of "
            "a Sérsic-type component is validated under psf.type "
            f"{psf_type!r}: a thinner component along the rows of pixels "
            "renders a flux that changes with the sub-pixel position of its "
            "centre."
        )


def _untested_gaussian_fwhm_message(psf_config: Any, *, location: str) -> str | None:
    """Return the warning for a Gaussian PSF outside its tested FWHM range.

    Parameters
    ----------
    psf_config : mapping
        The ``psf`` section; nothing is checked unless its type is
        ``gaussian`` and its FWHM a finite positive number, which other
        checks require.
    location : str
        Where the FWHM is declared, named in the message.

    Returns
    -------
    str or None
        The message when the FWHM lies outside
        :data:`baymorph.models.validated_domains.GAUSSIAN_PSF_TESTED_FWHM`,
        None otherwise.
    """
    from baymorph.models.validated_domains import gaussian_psf_fwhm_warning

    if not isinstance(psf_config, Mapping):
        return None

    if str(psf_config.get("type", "")).strip().lower() != "gaussian":
        return None

    fwhm = (psf_config.get("gaussian") or {}).get("fwhm")

    if (
        not isinstance(fwhm, Real)
        or isinstance(fwhm, bool)
        or not (math.isfinite(fwhm) and fwhm > 0.0)
    ):
        return None

    return gaussian_psf_fwhm_warning(float(fwhm), location=location)


def _warn_untested_gaussian_fwhm(psf_config: Any, *, location: str) -> None:
    """Warn when a Gaussian PSF lies outside its tested FWHM range.

    Warns
    -----
    UserWarning
        With the message of :func:`_untested_gaussian_fwhm_message`.
    """
    message = _untested_gaussian_fwhm_message(psf_config, location=location)

    if message is not None:
        warnings.warn(message, UserWarning, stacklevel=3)


def _require_core_scale_domain(
    supports: Mapping[str, tuple[float, float]], *, model_name: str
) -> None:
    """Reject core-Sérsic priors that reach a core scale below the domain.

    The core scale must stay at least ``MINIMUM_CORE_SCALE`` pixels over the
    whole prior box of ``re``, ``n``, ``rb`` and ``alpha``; its smallest
    value is found on the grid of
    :func:`baymorph.models.validated_domains.minimum_core_scale`. A support
    that is not finite and positive cannot be checked, and is refused.
    """
    from baymorph.models.validated_domains import (
        CORE_SCALE_PARAMETERS,
        MINIMUM_CORE_SCALE,
        minimum_core_scale,
    )

    for name in CORE_SCALE_PARAMETERS:
        low, high = supports[name]

        if not (math.isfinite(low) and math.isfinite(high) and low > 0.0):
            raise ValueError(
                f"The prior of fit.priors.{model_name}.{name} spans "
                f"[{low:g}, {high:g}], over which the core scale of "
                f"{model_name!r}, which must stay at least "
                f"{MINIMUM_CORE_SCALE:g} px over the whole prior, cannot be "
                "checked: declare a prior whose support is finite and "
                "positive."
            )

    scale, point = minimum_core_scale(
        {name: supports[name] for name in CORE_SCALE_PARAMETERS}
    )

    if scale < MINIMUM_CORE_SCALE:
        where = ", ".join(f"{name} = {value:.4g}" for name, value in point.items())

        raise ValueError(
            f"The priors of fit.priors.{model_name} reach a core scale of "
            f"{scale:.2g} px at {where}, below {MINIMUM_CORE_SCALE:g} px, the "
            f"smallest for which the rendering of {model_name!r} is "
            "validated: there the light of the core collapses into a spike "
            "far below a pixel. Raise the lower bound of n, alpha or re, or "
            "lower the upper bound of rb."
        )


def _require_boxy_c0_domain(
    supports: Mapping[str, tuple[float, float]], *, model_name: str
) -> None:
    """Reject boxy priors whose lowest ``c0`` is too discy for their lowest ``q``.

    The lowest ``c0`` that the rendering of ``boxy_sersic`` is validated for
    depends on the lowest axis ratio (``BOXY_MINIMUM_C0`` of
    :mod:`baymorph.models.validated_domains`). The bound falls as the axis
    ratio rises, so the corner of the prior box at the lowest ``q`` and the
    lowest ``c0`` is the one to check.
    """
    from baymorph.models.validated_domains import BOXY_MINIMUM_C0, boxy_minimum_c0

    lowest_q = supports["q"][0]
    lowest_c0 = supports["c0"][0]
    needed = boxy_minimum_c0(lowest_q)

    if lowest_c0 < needed:
        rows = [(q, c0) for q, c0 in BOXY_MINIMUM_C0 if q > 0.0]
        table = ", ".join(f"c0 from {c0:g} needs q from {q:g}" for q, c0 in rows)
        below = (
            f"below q = {rows[-1][0]:g} c0 starts at {BOXY_MINIMUM_C0[-1][1]:g}"
        )

        raise ValueError(
            f"The priors of fit.priors.{model_name} reach c0 = {lowest_c0:g} "
            f"with q down to {lowest_q:g}, where the rendering of "
            f"{model_name!r} is validated only for c0 of at least {needed:g}: "
            "more discy isophotes have corners along the rows of pixels, and "
            "their flux changes with the sub-pixel position of the centre. "
            f"Raise the lower bound of c0 or of q ({table}, and {below})."
        )


def validate_prior_names(model_name: str, priors: Mapping[str, Any]) -> None:
    """Refuse priors declared under names that a model does not read.

    A prior is read under the name of a parameter of the model, or under a
    shared name, ``q`` or ``theta``, that serves its component parameters. A
    prior under any other name, such as a misspelt parameter, would have no
    effect, and the parameter it was meant for would keep its default prior.

    Parameters
    ----------
    model_name : str
        Name of a registered morphology model.
    priors : mapping
        Priors declared for the model, with or without the defaults merged in.

    Raises
    ------
    ValueError
        If a name is neither a parameter of the model nor a shared name that
        serves one. The message names the priors and the parameters of the
        model.
    """
    from baymorph.models import get_model
    from baymorph.pipeline.prior_config import (
        ineffective_shared_priors,
        shared_prior_names,
        unknown_prior_names,
    )

    if not priors:
        return

    parameter_names = tuple(get_model(model_name).parameter_names)
    unknown = unknown_prior_names(parameter_names, priors)

    if not unknown:
        return

    shared = shared_prior_names(parameter_names)
    ineffective = ineffective_shared_priors(
        parameter_names,
        dict.fromkeys(shared, {}),
        DEFAULT_CONFIG["fit"]["priors"].get(model_name, {}),
    )
    effective_shared = [name for name in shared if name not in ineffective]

    declared = " and ".join(f"fit.priors.{model_name}.{name}" for name in unknown)
    noun = "parameter" if len(unknown) == 1 else "parameters"

    message = (
        f"{declared} would have no effect: '{model_name}' has no {noun} "
        f"{' and '.join(unknown)}. Its parameters are "
        f"{', '.join(parameter_names)}"
    )

    if effective_shared:
        message += (
            f", and a prior under {' or '.join(effective_shared)} applies to "
            "both of its components"
        )

    raise ValueError(message + ".")


def _background_priors(background_config: Any) -> Mapping[str, Any]:
    """Return the priors of a fit.background section, refusing a non-mapping."""
    if not isinstance(background_config, Mapping):
        raise TypeError("fit.background must be a mapping.")

    priors = background_config.get("priors", {})

    if not isinstance(priors, Mapping):
        raise TypeError("fit.background.priors must be a mapping.")

    return priors


def validate_background_prior_names(background_config: Mapping[str, Any]) -> None:
    """Refuse background priors declared under names that the model does not read.

    The residual background samples the parameters of ``fit.background.model``:
    ``background_level`` for ``constant``, and also ``background_gradient_x``
    and ``background_gradient_y`` for ``plane``. A prior under any other name,
    such as a misspelt ``background_level``, would have no effect, and the
    parameter it was meant for would keep its default prior. So would a
    gradient prior with the ``constant`` model.

    Parameters
    ----------
    background_config : mapping
        The ``fit.background`` section, with or without the defaults merged in.
        Without a ``model``, the default model applies.

    Raises
    ------
    TypeError
        If the section or its priors are not a mapping.
    ValueError
        If a name is not a parameter of any background model, if a gradient
        prior that differs from the default is declared with the ``constant``
        model, or if a parameter of the model has no prior. The message names
        each such prior or parameter and, for a name that no background model
        reads, the parameters of the model.
    """
    from baymorph.observation.background import (
        BACKGROUND_PARAMETER_NAMES,
        background_parameter_names,
    )

    priors = _background_priors(background_config)
    defaults = DEFAULT_CONFIG["fit"]["background"]
    model = str(background_config.get("model", defaults["model"])).strip().lower()
    parameter_names = background_parameter_names(model)
    known = {name for names in BACKGROUND_PARAMETER_NAMES.values() for name in names}

    unknown = []
    other_model_parameters = []

    for key, prior in priors.items():
        name = str(key)

        if name not in known:
            unknown.append(name)
        # Every resolved configuration carries the default gradient priors,
        # whatever the model, so only a declared prior that differs from them
        # can be told apart. A declaration identical to the default is not
        # used, just like the default.
        elif name not in parameter_names and not (
            isinstance(prior, Mapping) and dict(prior) == defaults["priors"].get(name)
        ):
            other_model_parameters.append(name)

    def no_effect(names: list[str]) -> str:
        declared = " and ".join(f"fit.background.priors.{name}" for name in names)
        noun = "parameter" if len(names) == 1 else "parameters"

        return (
            f"{declared} would have no effect: the {model!r} background model "
            f"has no {noun} {' and '.join(names)}."
        )

    messages = []

    if unknown:
        message = (
            f"{no_effect(sorted(unknown))} Its parameters are "
            f"{', '.join(parameter_names)}."
        )

        if "sky" in unknown:
            message += " The residual background level is background_level."

        messages.append(message)

    if other_model_parameters:
        messages.append(
            f"{no_effect(sorted(other_model_parameters))} Set "
            "fit.background.model to 'plane' to fit a gradient."
        )

    if messages:
        raise ValueError(" ".join(messages))

    declared_names = {str(name) for name in priors}
    missing = [name for name in parameter_names if name not in declared_names]

    if missing:
        raise ValueError(
            f"Missing prior configuration for the background model {model!r}: "
            f"{', '.join(missing)}."
        )


def validate_fit_priors(config: dict[str, Any]) -> None:
    """Validate that every sampled morphology parameter has a typed prior.

    For the families of AD-048 the support of every prior must also lie in
    the domain in which the rendering of the model is validated. For
    ``core_sersic`` the core scale must also stay at least
    ``MINIMUM_CORE_SCALE`` pixels over the whole prior box of ``re``, ``n``,
    ``rb`` and ``alpha`` (see
    :mod:`baymorph.models.validated_domains`), and for ``boxy_sersic`` the
    lowest ``c0`` depends on the lowest ``q``. For every model, the bounds
    that depend on ``psf.type`` (``empirical`` by default) hold too: under an
    empirical PSF, the axis ratio of every Sérsic-type component has a lower
    bound. Once every check has passed, a Gaussian PSF whose FWHM lies
    outside the range in which its rendering is tested raises a
    ``UserWarning``, and the configuration stays valid (see
    :data:`baymorph.models.validated_domains.GAUSSIAN_PSF_TESTED_FWHM`).

    A prior under a name that the model does not read is refused (see
    :func:`validate_prior_names`). A prior under ``q`` or ``theta`` is refused
    when the model has a default prior for every component parameter that it
    would serve, because those defaults take precedence and it would have no
    effect.

    When the configuration has a ``fit.background`` section, its priors are
    checked too: a prior that the background model does not read is refused,
    and every parameter of the model needs one (see
    :func:`validate_background_prior_names`).
    """
    from baymorph.models import get_model
    from baymorph.models.validated_domains import (
        psf_validated_domain,
        validated_domain,
    )
    from baymorph.pipeline.prior_config import (
        ineffective_shared_priors,
        parse_prior_config,
        prior_config_for_parameter,
        shared_prior_names,
    )

    fit_config = config.get("fit", {})

    configured_priors = fit_config.get("priors", {})

    references = {"target_x": 0.0, "target_y": 0.0}

    psf_type = (
        str((config.get("psf") or {}).get("type", DEFAULT_CONFIG["psf"]["type"]))
        .strip()
        .lower()
    )

    for model_name in fit_config.get("models", []):
        if model_name not in configured_priors:
            raise ValueError(f"Missing prior configuration for model: {model_name}")

        model_priors = configured_priors[model_name]

        if "sky" in model_priors:
            raise ValueError(
                f"fit.priors.{model_name}.sky is not a supported prior "
                "location: the background level is owned by "
                "fit.background.priors.background_level, not by a "
                "per-model morphology prior. Move this prior there."
            )

        model_definition = get_model(model_name)

        validate_prior_names(model_name, model_priors)

        ineffective = ineffective_shared_priors(
            model_definition.parameter_names,
            model_priors,
            DEFAULT_CONFIG["fit"]["priors"].get(model_name, {}),
        )

        if ineffective:
            messages = []

            for shared_name, served in ineffective.items():
                served_names = " and ".join(served)

                messages.append(
                    f"fit.priors.{model_name}.{shared_name} would have no effect: "
                    f"'{model_name}' has default priors for {served_names}, "
                    f"which take precedence over a prior under {shared_name}. "
                    f"Declare priors under {served_names} instead."
                )

            raise ValueError(" ".join(messages))

        domain = validated_domain(model_name)
        psf_domain = psf_validated_domain(model_name, psf_type)

        missing = []
        supports = {}

        for parameter_name in model_definition.parameter_names:
            if parameter_name == "sky":
                continue

            try:
                prior = prior_config_for_parameter(parameter_name, model_priors)
            except ValueError:
                missing.append(parameter_name)
                continue

            parsed = parse_prior_config(prior, references=references)
            supports[parameter_name] = _prior_support(parsed)

            if parameter_name in domain:
                _require_validated_support(
                    parsed,
                    domain[parameter_name],
                    model_name=model_name,
                    parameter_name=parameter_name,
                )

            if parameter_name in psf_domain:
                # A shared prior, q of double_sersic, is named as declared.
                declared = next(
                    name
                    for name in (parameter_name, *shared_prior_names([parameter_name]))
                    if name in model_priors
                )

                _require_psf_validated_support(
                    parsed,
                    psf_domain[parameter_name],
                    location=f"fit.priors.{model_name}.{declared}",
                    psf_type=psf_type,
                )

        if missing:
            names = ", ".join(missing)

            raise ValueError(
                f"Missing prior configuration for model " f"{model_name!r}: {names}."
            )

        if model_name == "core_sersic":
            _require_core_scale_domain(supports, model_name=model_name)

        if model_name == "boxy_sersic":
            _require_boxy_c0_domain(supports, model_name=model_name)

    if "background" in fit_config:
        validate_background_prior_names(fit_config["background"])

    # Only a configuration that passed every check is told it stays valid.
    _warn_untested_gaussian_fwhm(config.get("psf"), location="psf.gaussian.fwhm")


def resolve_likelihood_config(likelihood: Any) -> Any:
    """Return a likelihood block completed with the defaults of its type.

    The defaults of a type apply only to a block of that type, so a block of
    another type keeps exactly its own options. A missing block takes the
    defaults of the correlated Gaussian likelihood of AD-047.
    """
    if likelihood is None:
        return deepcopy(LIKELIHOOD_DEFAULTS["correlated_gaussian"])

    if isinstance(likelihood, str):
        likelihood = {"type": likelihood}

    if not isinstance(likelihood, dict):
        return deepcopy(likelihood)

    likelihood_type = normalize_likelihood_type(
        str(likelihood.get("type", "correlated_gaussian"))
    )
    defaults = LIKELIHOOD_DEFAULTS.get(likelihood_type)

    if defaults is None:
        return deepcopy(likelihood)

    return deep_update(deepcopy(defaults), deepcopy(likelihood))


def resolve_config(config: dict[str, Any]) -> dict[str, Any]:
    """Merge a user configuration with BayMorph defaults.

    Parameters
    ----------
    config : dict
        User configuration dictionary.

    Returns
    -------
    dict
        Fully resolved configuration dictionary containing default values for
        omitted optional sections.

    Raises
    ------
    ValueError
        If the input configuration is missing required entries.
    """
    validate_config(config)

    user_sampler = dict(config.get("fit", {}).get("sampler", {}))

    sampler_name = (
        str(user_sampler.get("name", DEFAULT_CONFIG["fit"]["sampler"]["name"]))
        .strip()
        .lower()
    )

    if sampler_name not in SAMPLER_DEFAULTS:
        available = ", ".join(sorted(SAMPLER_DEFAULTS))
        raise ValueError(
            f"Unknown sampler {sampler_name!r}. " f"Available samplers: {available}."
        )

    config_without_sampler = deepcopy(config)
    user_likelihood = None

    if "fit" in config_without_sampler:
        config_without_sampler["fit"] = dict(config_without_sampler["fit"])
        config_without_sampler["fit"].pop("sampler", None)
        user_likelihood = config_without_sampler["fit"].pop("likelihood", None)

    resolved = deep_update(deepcopy(DEFAULT_CONFIG), config_without_sampler)
    _replace_declared_priors(resolved, config_without_sampler.get("fit"))
    resolved["fit"]["likelihood"] = resolve_likelihood_config(user_likelihood)

    # The default growth of the contaminant masks depends on the mask mode:
    # a curated mask used as it is is not grown.
    user_masking = (config.get("preparation") or {}).get("masking") or {}
    if "contaminant_growth_pixels" not in user_masking:
        resolved["preparation"]["masking"]["contaminant_growth_pixels"] = (
            default_contaminant_growth_pixels(
                resolved["data"].get("mask_mode", "union")
            )
        )

    resolved["fit"]["sampler"] = deep_update(
        deepcopy(SAMPLER_DEFAULTS[sampler_name]), user_sampler
    )

    resolved["fit"]["sampler"]["name"] = sampler_name

    validate_sampler_config(resolved["fit"]["sampler"])

    resolved["fit"]["mode"] = normalize_inference_mode(resolved["fit"]["mode"])
    resolve_fast_settings(resolved["fit"]["fast"])

    if (
        resolved["fit"]["mode"] == "fast"
        and resolved["fit"]["comparison"]["enabled"] is True
    ):
        raise ValueError(
            "Model comparison needs the Bayesian evidence, which the fast mode "
            "does not compute: set fit.mode to 'evidence' or disable "
            "fit.comparison."
        )

    if resolved["fit"]["comparison"]["enabled"] is True:
        comparison_models = resolved["fit"]["models"]
        expected_models = {"single_sersic", "double_sersic"}

        if len(comparison_models) != 2 or set(comparison_models) != expected_models:
            raise ValueError(
                "Enabled single-band model comparison requires exactly "
                "fit.models=['single_sersic', 'double_sersic'] in either "
                "order."
            )

    resolved["object"] = dict(resolved["object"])
    resolved["data"] = dict(resolved["data"])
    resolved["outputs"] = dict(resolved["outputs"])

    resolved["object"]["name"] = str(resolved["object"]["name"])
    resolved["data"]["image_path"] = str(Path(resolved["data"]["image_path"]))
    resolved["data"]["target_position"] = _normalized_target_position(
        resolved["data"].get("target_position")
    )

    # A leading '~' is expanded here, once, wherever the configuration comes
    # from: the readers of the image expand it themselves, but the output
    # tree and the curated mask would otherwise take it literally.
    resolved["outputs"]["root"] = str(Path(resolved["outputs"]["root"]).expanduser())

    if resolved["data"].get("mask_path") is not None:
        resolved["data"]["mask_path"] = str(
            Path(resolved["data"]["mask_path"]).expanduser()
        )

    return resolved


FIT_SECTION_CARRIER = {
    "object": {"name": "fit"},
    "data": {"image_path": "image.fits"},
    "outputs": {"root": "runs"},
}
"""The sections that :func:`resolve_fit_section` gives :func:`resolve_config`
in place of those of the configuration, which its rules for ``fit`` never
read."""


def resolve_fit_section(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the ``fit`` section of a configuration, resolved and checked.

    The section is resolved and checked by the rules of
    :func:`resolve_config`, which read no other section to resolve it: the
    configuration's own ``object``, ``data``, ``outputs``, ``preparation`` and
    ``psf`` sections are left out, so that a reader with other rules for
    them, such as that of the new preparation, can read them. The result
    equals ``resolve_config(config)["fit"]`` for every configuration that
    :func:`resolve_config` accepts, since :func:`validate_config` and
    :func:`resolve_config` read no section but ``fit`` to resolve and check
    ``fit``; the stand-ins of :data:`FIT_SECTION_CARRIER` only let them run.

    Parameters
    ----------
    config : Mapping
        A configuration as loaded from YAML.

    Returns
    -------
    dict
        The resolved ``fit`` section.

    Raises
    ------
    TypeError
        If ``config`` or its ``fit`` section is not a mapping.
    ValueError
        As :func:`resolve_config`, for the ``fit`` section.
    """
    if not isinstance(config, Mapping):
        raise TypeError("A configuration is a mapping of sections.")

    carrier = deepcopy(FIT_SECTION_CARRIER)

    if "fit" in config:
        carrier["fit"] = deepcopy(config["fit"])

    return resolve_config(carrier)["fit"]


def _normalized_target_position(target: Any) -> Any:
    """Return ``data.target_position`` in a form that every reader takes.

    The image opener accepts ``center`` in any case and two coordinates
    ``[x, y]``, but the preparation and the fit read only ``center`` and an
    ``{x, y}`` mapping. The first two become the last two, with the
    coordinates as written, so a list gives the identity of the equivalent
    mapping. Any other value is returned unchanged, for the opener to
    accept or refuse.
    """
    if isinstance(target, str) and target.strip().lower() == "center":
        return "center"

    if isinstance(target, (list, tuple)) and len(target) == 2:
        return {"x": target[0], "y": target[1]}

    return target


def _estimate_psf_half_size_limits(*, seeing_fwhm_pixels: float) -> tuple[int, int]:
    """Estimate PSF candidate cutout limits from the seeing in pixels."""
    if seeing_fwhm_pixels <= 0:
        raise ValueError("seeing_fwhm_pixels must be positive.")

    return (
        int(math.ceil(4.0 * seeing_fwhm_pixels)),
        int(math.ceil(10.0 * seeing_fwhm_pixels)),
    )


def resolve_runtime_config(
    config: dict[str, Any], observation: Observation
) -> dict[str, Any]:
    """Resolve configuration entries that require image metadata.

    Parameters
    ----------
    config : dict
        Previously resolved configuration dictionary.
    observation : Observation
        Loaded observation providing runtime metadata.

    Returns
    -------
    dict
        Runtime-resolved configuration dictionary.
    """
    resolved = deepcopy(config)

    data_cfg = resolved.get("data")

    if data_cfg is not None and "target_position" in data_cfg:
        target_position = _normalized_target_position(data_cfg["target_position"])

        if isinstance(target_position, str) and target_position == "center":
            target_position = {
                "x": observation.metadata.center_x,
                "y": observation.metadata.center_y,
            }

        data_cfg["target_position"] = target_position

    if data_cfg is not None:
        pixel_scale = data_cfg.get("pixel_scale")

        if pixel_scale in (None, "auto"):
            metadata_pixel_scale = observation.metadata.pixel_scale

            if metadata_pixel_scale is not None:
                data_cfg["pixel_scale"] = metadata_pixel_scale

    candidate_cfg = (
        resolved.get("psf", {}).get("empirical", {}).get("candidate_selection")
    )

    if candidate_cfg is not None:
        min_half_size = candidate_cfg.get("min_half_size")
        max_half_size = candidate_cfg.get("max_half_size")

        needs_min_half_size = min_half_size == "auto"
        needs_max_half_size = max_half_size == "auto"

        if needs_min_half_size or needs_max_half_size:
            pixel_scale_arcsec = None

            if data_cfg is not None:
                pixel_scale = data_cfg.get("pixel_scale")

                if isinstance(pixel_scale, (int, float)):
                    pixel_scale_arcsec = float(pixel_scale)

            seeing_fwhm_pixels = resolve_seeing_fwhm_pixels(
                observation.metadata, pixel_scale_arcsec=pixel_scale_arcsec
            )

            candidate_defaults = DEFAULT_CONFIG["psf"]["empirical"][
                "candidate_selection"
            ]

            if seeing_fwhm_pixels is None:
                estimated_min_half_size = candidate_defaults["min_half_size"]
                estimated_max_half_size = candidate_defaults["max_half_size"]
            else:
                estimated_min_half_size, estimated_max_half_size = (
                    _estimate_psf_half_size_limits(
                        seeing_fwhm_pixels=seeing_fwhm_pixels
                    )
                )

            if needs_min_half_size:
                candidate_cfg["min_half_size"] = estimated_min_half_size

            if needs_max_half_size:
                candidate_cfg["max_half_size"] = estimated_max_half_size

        if candidate_cfg.get("max_peak") == "auto":
            raise ValueError(
                "psf.empirical.candidate_selection.max_peak='auto' is "
                "unsafe for observed data because FITS saturation-keyword "
                "units are not guaranteed to match the science-image "
                "units. Supply an explicit finite numerical max_peak."
            )

    return resolved


def load_resolved_config(path: str | Path) -> dict[str, Any]:
    """Load, validate, and resolve a BayMorph YAML configuration.

    The relative paths of a file in a directory called ``configs`` are read
    from its project (:func:`anchor_project_paths`), so every function that
    takes the path of a configuration finds the same files.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a YAML configuration file.

    Returns
    -------
    dict
        Resolved configuration dictionary.
    """
    return resolve_config(anchor_project_paths(load_config(path), path))


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Recursively update a nested dictionary.

    Parameters
    ----------
    base : dict
        Base dictionary.
    updates : dict
        Dictionary containing replacement or nested update values.

    Returns
    -------
    dict
        Updated dictionary. Nested dictionaries are recursively merged, while
        non-dictionary values replace the corresponding base value.
    """
    result = dict(base)

    for key, value in updates.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value

    return result


def _replace_declared_priors(resolved: dict[str, Any], fit_config: Any) -> None:
    """Put every declared prior in place of the default prior of its parameter.

    :func:`deep_update` merges nested mappings key by key, which for a prior
    would keep the keys of the default that the declaration omits, such as the
    bounds of a default uniform prior under a declared beta prior, or the
    ``relative_to`` of a default centre prior. A prior is one unit: a prior
    declared under ``fit.priors.<model>`` or ``fit.background.priors``
    replaces the default prior of its parameter whole, and the parameters
    without a declared prior keep their defaults.
    """
    if not isinstance(fit_config, Mapping):
        return

    def replace(resolved_priors: Any, declared_priors: Any) -> None:
        if isinstance(resolved_priors, dict) and isinstance(declared_priors, Mapping):
            for name, prior in declared_priors.items():
                resolved_priors[name] = deepcopy(prior)

    declared_models = fit_config.get("priors")
    resolved_models = resolved["fit"].get("priors")

    if isinstance(declared_models, Mapping) and isinstance(resolved_models, dict):
        for model_name, declared_priors in declared_models.items():
            replace(resolved_models.get(model_name), declared_priors)

    declared_background = fit_config.get("background")
    resolved_background = resolved["fit"].get("background")

    if isinstance(declared_background, Mapping) and isinstance(
        resolved_background, dict
    ):
        replace(resolved_background.get("priors"), declared_background.get("priors"))


INFERENCE_MODES = ("evidence", "fast")


def normalize_inference_mode(mode: Any) -> str:
    """Return a validated inference mode of AD-057.

    Parameters
    ----------
    mode : str
        ``"evidence"`` (nested sampling with Bayesian evidence, configured by
        ``fit.sampler``) or ``"fast"`` (an approximate posterior without
        evidence, configured by ``fit.fast``).

    Raises
    ------
    ValueError
        If the mode is not one of :data:`INFERENCE_MODES`.
    """
    normalized = str(mode).strip().lower()

    if normalized not in INFERENCE_MODES:
        raise ValueError(
            f"Unknown fit.mode {mode!r}. Available modes: "
            f"{', '.join(INFERENCE_MODES)}."
        )

    return normalized


def validate_sampler_config(sampler_config: dict[str, Any]) -> None:
    """Validate the BayMorph sampler-configuration envelope.

    The envelope holds the entries of
    :func:`~baymorph.fitting.backends.sampler_envelope_options`, ``name``,
    ``seed``, ``execution``, ``init`` and ``run``, and ``mode`` for Dynesty;
    any other entry is refused, in either inference mode. Native sampler
    keyword arguments are otherwise not interpreted here.
    They are forwarded by the selected backend to the corresponding upstream
    constructor or run method. Three exceptions: the backend-neutral
    ``fit.sampler.seed`` owns the native seed or random state, and is
    validated by the same rule as the backend applies; the native options
    that BayMorph owns, such as the pool, which ``execution.processes`` sets,
    are refused by the check of the backend's own fitter, so a configuration
    holding one stops before any output of the fit changes; and the
    ``resume_state_path`` of pocoMC is refused, since its state files do not
    say which problem they were made for.
    """
    name = str(sampler_config.get("name", "")).strip().lower()

    if name not in SAMPLER_DEFAULTS:
        available = ", ".join(sorted(SAMPLER_DEFAULTS))
        raise ValueError(
            f"Unknown sampler {name!r}. " f"Available samplers: {available}."
        )

    init_config = sampler_config.get("init", {})
    run_config = sampler_config.get("run", {})

    if not isinstance(init_config, dict):
        raise TypeError("fit.sampler.init must be a mapping.")

    if not isinstance(run_config, dict):
        raise TypeError("fit.sampler.run must be a mapping.")

    execution_config = sampler_config.get("execution", {})

    if not isinstance(execution_config, dict):
        raise TypeError("fit.sampler.execution must be a mapping.")

    resolve_sampler_execution(execution_config)

    if name == "dynesty":
        mode = str(sampler_config.get("mode", "static")).strip().lower()

        if mode not in {"static", "dynamic"}:
            raise ValueError("Dynesty sampler mode must be " "'static' or 'dynamic'.")

    elif "mode" in sampler_config:
        raise ValueError(f"Sampler {name!r} does not define a BayMorph mode.")

    # An entry beside init and run was refused only when a fit of the
    # evidence mode built its sampler, after the preparation and the PSF.
    allowed = sampler_envelope_options(name)
    unknown = sorted(set(sampler_config) - set(allowed), key=str)

    if unknown:
        raise ValueError(
            "Unsupported configuration entries in section 'fit.sampler': "
            f"{unknown}. Available entries: {sorted(allowed)}. The native "
            "options of the sampler go under fit.sampler.init or "
            "fit.sampler.run."
        )

    if name == "pocomc" and run_config.get("resume_state_path") is not None:
        raise ValueError(
            "fit.sampler.run.resume_state_path is not supported: a state file of "
            "pocoMC does not say with which data and priors it was made, so a fit "
            "could resume that of another problem. Remove it; to resume an "
            "interrupted fit, use Nautilus with fit.sampler.init.filepath: auto."
        )

    resolve_configured_sampler_seed(name, sampler_config)
    validate_native_sampler_options(sampler_config)
