"""A top-level section that is not a mapping is refused before any work.

``fit: []`` used to stop ``resolve_config`` with an ``AttributeError``, a list
or a number under ``object``, ``data`` or ``outputs`` with a ``TypeError``
about iteration, and any value under ``diagnostics`` or ``simulation`` was
kept, so the first stage of a run stopped on it later. Every top-level
section must now be a mapping, and the refusal names the section and the type
found. ``null``, which YAML gives for a section line with nothing under it,
was accepted by no section either, and is refused alike.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from baymorph import BayMorphRunner
from baymorph.pipeline.config import TOP_LEVEL_SECTIONS, resolve_config

KINDS = {"list": [], "number": 3, "string": "text", "boolean": True}


def _minimal() -> dict:
    return {
        "object": {"name": "target"},
        "data": {"image_path": "image.fits"},
        "outputs": {"root": "runs"},
    }


@pytest.mark.parametrize("kind", sorted(KINDS))
@pytest.mark.parametrize("section", TOP_LEVEL_SECTIONS)
def test_a_section_that_is_not_a_mapping_is_refused(section, kind):
    value = KINDS[kind]
    config = _minimal()
    config[section] = value
    found = type(value).__name__
    message = rf"Config section '{section}' must be a mapping, not {found}\."

    with pytest.raises(TypeError, match=message):
        resolve_config(config)

    with pytest.raises(TypeError, match=message):
        BayMorphRunner(config, verbose=False)


@pytest.mark.parametrize("section", TOP_LEVEL_SECTIONS)
def test_a_section_written_as_null_is_refused(section):
    config = _minimal()
    config[section] = None
    message = rf"Config section '{section}' must be a mapping, not null\."

    with pytest.raises(TypeError, match=message):
        resolve_config(config)

    with pytest.raises(TypeError, match=message):
        BayMorphRunner(config, verbose=False)


def test_a_section_line_with_nothing_under_it_is_refused(tmp_path: Path):
    path = tmp_path / "target.yaml"
    path.write_text(
        "object:\n  name: target\n"
        "data:\n  image_path: image.fits\n"
        "outputs:\n  root: runs\n"
        "fit:\n"
        "  # models: [single_sersic]\n",
        encoding="utf-8",
    )

    with pytest.raises(TypeError, match=r"'fit' must be a mapping, not null\."):
        BayMorphRunner(path, verbose=False)


def test_mappings_are_still_accepted():
    config = _minimal()
    config.update(
        {
            "preparation": {},
            "psf": {"type": "gaussian", "gaussian": {"fwhm": 2.5}},
            "fit": {"models": ["single_sersic"]},
            "diagnostics": {"format": "png"},
            "simulation": {"shape": [64, 64], "seed": 1},
        }
    )

    resolved = resolve_config(config)

    assert resolved["diagnostics"]["format"] == "png"
    assert resolved["fit"]["models"] == ["single_sersic"]


@pytest.mark.parametrize(
    ("value", "found"), [([], "list"), (None, "null"), ("nautilus", "str")]
)
def test_a_sampler_section_that_is_not_a_mapping_is_refused(value, found):
    """A list was replaced by the defaults, null or a string stopped elsewhere."""
    config = _minimal()
    config["fit"] = {"sampler": value}
    message = rf"Config section 'fit.sampler' must be a mapping, not {found}\."

    with pytest.raises(TypeError, match=message):
        resolve_config(config)


@pytest.mark.parametrize("value", [[], "nngp", 24])
def test_a_factorization_that_is_not_a_mapping_is_refused(value):
    config = _minimal()
    config["fit"] = {
        "likelihood": {"type": "correlated_gaussian", "factorization": value}
    }

    with pytest.raises(
        TypeError, match="fit.likelihood.factorization must be a mapping"
    ):
        resolve_config(config)


def test_a_factorization_written_as_null_still_resolves():
    """The likelihood reads a null factorization as none given."""
    config = _minimal()
    config["fit"] = {
        "likelihood": {"type": "correlated_gaussian", "factorization": None}
    }

    resolved = resolve_config(config)

    assert resolved["fit"]["likelihood"]["type"] == "correlated_gaussian"
