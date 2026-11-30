"""Unknown sections and entries of a configuration are refused."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from baymorph.pipeline.config import (
    CLOSED_SECTION_KEYS,
    DEFAULT_CONFIG,
    TOP_LEVEL_SECTIONS,
    load_config,
    resolve_config,
    validate_config,
)

ROOT = Path(__file__).resolve().parents[1]

PACKAGED_CONFIGS = (
    ROOT / "configs" / "simulated_galaxy.yaml",
    ROOT / "baymorph" / "resources" / "configs" / "simulated_galaxy.yaml",
)


def _minimal_config() -> dict:
    return {
        "object": {"name": "target"},
        "data": {"image_path": "image.fits"},
        "outputs": {"root": "runs"},
    }


def _with(section: str, entries: dict) -> dict:
    """Return the minimal configuration with ``entries`` at ``section``."""
    config = _minimal_config()
    keys = section.split(".")
    node = config

    for key in keys[:-1]:
        node = node.setdefault(key, {})

    node[keys[-1]] = {**node.get(keys[-1], {}), **entries}

    return config


FULL_SECTIONS = {
    "object": {"name": "target"},
    "outputs": {"root": "runs", "overwrite": True},
    "data.cutout": {
        "mode": "auto",
        "size": None,
        "initial_factor": 4.0,
        "min_size": 100,
        "max_size": 400,
        "sky_margin": 20.0,
    },
    "preparation": {
        "background": {"box_size": 30, "filter_size": 3},
        "noise": {"sky_correlation": "autocovariance"},
        "masking": {"negative_threshold_sigma": 5.0},
        "detection": {"n_sigma": 3.0, "n_levels": 32, "n_pixels": 20},
    },
    "preparation.background": {"box_size": 30, "filter_size": 3},
    "preparation.detection": {"n_sigma": 5.0, "n_levels": 16, "n_pixels": 10},
    "psf": {
        "type": "gaussian",
        "gaussian": {"fwhm": 2.0},
        "empirical": {"candidate_selection": {}, "construction": {}},
    },
    "psf.gaussian": {"fwhm": 2.5},
    "psf.empirical": {
        "candidate_selection": {"target_n_candidates": 20},
        "construction": {"mask_growth_pixels": 3},
    },
    "fit.comparison": {"enabled": False, "metric": "bayes_factor"},
}

MISSPELT_ENTRIES = {
    "object": "nmae",
    "outputs": "overwite",
    "data.cutout": "sizes",
    "preparation": "mask",
    "preparation.background": "boxsize",
    "preparation.detection": "nsigma",
    "psf": "typ",
    "psf.gaussian": "fhwm",
    "psf.empirical": "candidate_selections",
    "fit.comparison": "enable",
}


def test_every_closed_section_has_a_case() -> None:
    assert set(FULL_SECTIONS) == set(CLOSED_SECTION_KEYS)
    assert set(MISSPELT_ENTRIES) == set(CLOSED_SECTION_KEYS)


@pytest.mark.parametrize("section", sorted(FULL_SECTIONS))
def test_a_full_section_is_accepted(section: str) -> None:
    config = _with(section, deepcopy(FULL_SECTIONS[section]))

    validate_config(config)


@pytest.mark.parametrize("section", sorted(MISSPELT_ENTRIES))
def test_a_misspelt_entry_is_refused_with_the_accepted_entries(section: str) -> None:
    misspelt = MISSPELT_ENTRIES[section]
    config = _with(section, {misspelt: True})
    accepted = sorted(CLOSED_SECTION_KEYS[section])

    with pytest.raises(ValueError) as error:
        validate_config(config)

    message = str(error.value)
    assert f"section '{section}'" in message
    assert repr([misspelt]) in message
    assert f"Available entries: {accepted}." in message


def test_a_misspelt_top_level_section_is_refused() -> None:
    config = _minimal_config()
    config["fitt"] = {"models": ["double_sersic"]}

    with pytest.raises(ValueError) as error:
        validate_config(config)

    message = str(error.value)
    assert "['fitt']" in message
    assert f"Available sections: {sorted(TOP_LEVEL_SECTIONS)}." in message


def test_every_documented_top_level_section_is_accepted() -> None:
    config = _minimal_config()
    config["preparation"] = {}
    config["psf"] = {"type": "empirical"}
    config["fit"] = {"models": ["single_sersic"]}
    config["diagnostics"] = {"format": "png"}
    config["simulation"] = {"shape": [64, 64], "seed": 1}

    validate_config(config)


def test_a_closed_section_that_is_not_a_mapping_is_refused() -> None:
    config = _minimal_config()
    config["data"]["cutout"] = 100

    with pytest.raises(TypeError, match="'data.cutout' must be a mapping"):
        validate_config(config)


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_overwrite_must_be_a_boolean(value) -> None:
    config = _with("outputs", {"overwrite": value})

    with pytest.raises(ValueError, match="outputs.overwrite must be true or false"):
        validate_config(config)


def test_the_defaults_are_accepted_entries() -> None:
    assert set(DEFAULT_CONFIG) <= set(TOP_LEVEL_SECTIONS)

    for section, known in CLOSED_SECTION_KEYS.items():
        node = DEFAULT_CONFIG

        for key in section.split("."):
            node = node.get(key, {}) if isinstance(node, dict) else {}

        assert set(node) <= set(known), section


@pytest.mark.parametrize("path", PACKAGED_CONFIGS, ids=lambda path: path.parent.name)
def test_packaged_configs_and_their_resolution_validate(path: Path) -> None:
    resolved = resolve_config(load_config(path))

    validate_config(resolved)
    assert resolve_config(resolved) == resolved
