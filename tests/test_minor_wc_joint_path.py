"""The joint YAML never replaces the YAML of an observation.

``make_multi_observation_config`` writes one YAML per observation, named
after its identifier, then the joint YAML, ``joint.yaml`` by default. An
observation called ``joint`` (or ``joint.``, after the sanitizing of the file
name), or a ``joint_output_path`` equal to the file of an observation, had its
configuration replaced by the joint one, and the call then failed with a
message about missing sections. The collision is now refused before any file
is written, naming the observation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from baymorph.pipeline.config_maker import make_multi_observation_config


def _uniform(lower: float, upper: float) -> dict:
    return {"type": "uniform", "lower": lower, "upper": upper}


def _inputs(tmp_path: Path, names: tuple[str, str]) -> dict:
    """Return the inputs of a two-observation sky-frame configuration."""
    header = fits.Header()
    header.update(
        CTYPE1="RA---TAN",
        CTYPE2="DEC--TAN",
        CRPIX1=19.0,
        CRPIX2=16.0,
        CRVAL1=150.0,
        CRVAL2=2.0,
        CDELT1=-0.2 / 3600.0,
        CDELT2=0.2 / 3600.0,
    )

    for index, _ in enumerate(names):
        fits.writeto(tmp_path / f"image_{index}.fits", np.zeros((31, 37)), header)

    def independent(lower: float, upper: float) -> dict:
        return {
            "coupling": "independent",
            "priors": {name: _uniform(lower, upper) for name in names},
        }

    def shared(lower: float, upper: float) -> dict:
        return {"coupling": "shared", "prior": _uniform(lower, upper)}

    return {
        "observations": {
            name: tmp_path / f"image_{index}.fits" for index, name in enumerate(names)
        },
        "target_positions": {name: "center" for name in names},
        "parameters": {
            "flux": independent(1.0, 1.0e6),
            "re_arcsec": independent(0.05, 30.0),
            "n": shared(0.1, 8.0),
            "q": shared(0.25, 1.0),
            "position_angle": shared(-np.pi / 2.0, np.pi / 2.0),
            "ra": shared(149.99, 150.01),
            "dec": shared(1.99, 2.01),
            "background_level": independent(-100.0, 100.0),
        },
        "output_dir": tmp_path / "configs",
        "observation_options": {
            name: {"psf_type": "gaussian", "gaussian_fwhm_pixels": 3.0}
            for name in names
        },
    }


@pytest.mark.parametrize(
    ("names", "joint_name", "observation"),
    [
        (("joint", "r"), None, "joint"),
        (("joint.", "r"), None, "joint."),
        (("Joint", "r"), None, "Joint"),
        (("g", "r"), "r.yaml", "r"),
    ],
    ids=["joint", "sanitized", "case", "joint-output-path"],
)
def test_a_joint_path_of_an_observation_is_refused_before_any_write(
    tmp_path: Path,
    names: tuple[str, str],
    joint_name: str | None,
    observation: str,
) -> None:
    inputs = _inputs(tmp_path, names)
    observations = inputs.pop("observations")

    if joint_name is not None:
        inputs["joint_output_path"] = inputs["output_dir"] / joint_name

    with pytest.raises(ValueError) as refusal:
        make_multi_observation_config(observations, **inputs)

    message = str(refusal.value)

    assert f"observation '{observation}'" in message
    assert "joint configuration file" in message
    assert "joint_output_path" in message
    assert not inputs["output_dir"].exists()


def test_another_joint_path_keeps_every_observation(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path, ("joint", "r"))
    observations = inputs.pop("observations")
    inputs["joint_output_path"] = inputs["output_dir"] / "joint_fit.yaml"

    make_multi_observation_config(observations, **inputs)

    assert sorted(path.name for path in inputs["output_dir"].iterdir()) == [
        "joint.yaml",
        "joint_fit.yaml",
        "r.yaml",
    ]
