"""The configuration maker writes NumPy bounds and never leaves a partial file.

A prior bound computed with NumPy, such as ``np.sqrt(1e14)``, is a NumPy
scalar. The configuration accepted it, but YAML could not write it, and the
destination had already been opened for writing: an existing configuration
was left as an empty file. NumPy scalars are now written as the Python numbers
of the same value, and every YAML file is serialized in full before it is
written, in one step, so a failure keeps an earlier file as it was.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits

from baymorph.pipeline import config_maker
from baymorph.pipeline.config_maker import (
    make_config_from_fits,
    make_multi_observation_config,
)

EARLIER = "# reviewed configuration\nobject: {name: kept}\n"


@pytest.fixture
def fits_path(tmp_path: Path) -> Path:
    path = tmp_path / "galaxy.fits"
    fits.writeto(path, np.zeros((21, 31)))

    return path


def _make(fits_path: Path, output: Path, **kwargs):
    return make_config_from_fits(
        fits_path,
        target_position="center",
        output_path=output,
        psf_type="gaussian",
        gaussian_fwhm_pixels=3.0,
        **kwargs,
    )


def test_numpy_bounds_are_written_with_their_values(
    fits_path: Path, tmp_path: Path
) -> None:
    output = tmp_path / "galaxy.yaml"
    output.write_text(EARLIER, encoding="utf-8")

    config = _make(
        fits_path,
        output,
        model_priors={
            "flux": {
                "type": "uniform",
                "lower": np.float32(100.0),
                "upper": np.sqrt(1e14),
            }
        },
        background={
            "model": "constant",
            "priors": {
                "background_level": {
                    "type": "uniform",
                    "lower": np.float64(-10.0),
                    "upper": np.float64(10.0),
                }
            },
        },
    )

    written = yaml.safe_load(output.read_text(encoding="utf-8"))
    flux = written["fit"]["priors"]["single_sersic"]["flux"]
    level = written["fit"]["background"]["priors"]["background_level"]

    assert flux["lower"] == float(np.float32(100.0))
    assert flux["upper"] == float(np.sqrt(1e14))
    assert (level["lower"], level["upper"]) == (-10.0, 10.0)
    assert type(config["fit"]["priors"]["single_sersic"]["flux"]["upper"]) is float


def test_the_returned_configuration_holds_python_numbers(fits_path: Path) -> None:
    config = make_config_from_fits(
        fits_path,
        target_position="center",
        psf_type="gaussian",
        gaussian_fwhm_pixels=3.0,
        model_priors={
            "flux": {"type": "uniform", "lower": np.int64(1), "upper": np.float64(9)}
        },
    )
    flux = config["fit"]["priors"]["single_sersic"]["flux"]

    assert (type(flux["lower"]), type(flux["upper"])) == (int, float)
    assert yaml.safe_load(yaml.safe_dump(config)) == config


def test_a_failed_write_keeps_the_earlier_file(tmp_path: Path) -> None:
    output = tmp_path / "galaxy.yaml"
    output.write_text(EARLIER, encoding="utf-8")

    with pytest.raises(yaml.representer.RepresenterError):
        config_maker._write_yaml(output, {"value": object()})

    assert output.read_text(encoding="utf-8") == EARLIER
    assert sorted(path.name for path in tmp_path.iterdir()) == ["galaxy.yaml"]


def _uniform(lower: float, upper: float) -> dict:
    return {"type": "uniform", "lower": lower, "upper": upper}


def _joint_inputs(tmp_path: Path) -> dict:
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
    names = ("g", "r")

    for name in names:
        fits.writeto(tmp_path / f"{name}.fits", np.zeros((31, 37)), header)

    def independent(lower: float, upper: float) -> dict:
        return {
            "coupling": "independent",
            "priors": {name: _uniform(lower, upper) for name in names},
        }

    def shared(lower: float, upper: float) -> dict:
        return {"coupling": "shared", "prior": _uniform(lower, upper)}

    return {
        "observations": {name: tmp_path / f"{name}.fits" for name in names},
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


def test_numpy_joint_parameters_are_written(tmp_path: Path) -> None:
    inputs = _joint_inputs(tmp_path)
    inputs["parameters"]["n"]["prior"]["upper"] = np.float64(8.0)
    observations = inputs.pop("observations")

    make_multi_observation_config(observations, **inputs)

    joint = yaml.safe_load(
        (inputs["output_dir"] / "joint.yaml").read_text(encoding="utf-8")
    )
    n_prior = joint["fit"]["multi_observation"]["parameters"]["n"]["prior"]

    assert n_prior["upper"] == 8.0
    assert sorted(path.name for path in inputs["output_dir"].iterdir()) == [
        "g.yaml",
        "joint.yaml",
        "r.yaml",
    ]


def test_a_joint_file_that_cannot_be_written_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = _joint_inputs(tmp_path)
    observations = inputs.pop("observations")
    safe_dump = yaml.safe_dump

    def refuse_the_joint_file(document, *args, **kwargs):
        if "observations" in document:
            raise yaml.representer.RepresenterError("cannot represent an object")

        return safe_dump(document, *args, **kwargs)

    monkeypatch.setattr(config_maker.yaml, "safe_dump", refuse_the_joint_file)

    with pytest.raises(yaml.representer.RepresenterError):
        make_multi_observation_config(observations, **inputs)

    assert not inputs["output_dir"].exists()
