"""The files of a joint fit, in ``configs/``, read their paths from the project.

One rule serves the configuration of one image, that of a joint fit and that
of each image of a joint fit, so the same image is found by both fits and from
any folder of the project.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits

from baymorph import BayMorphRunner, make_multi_observation_config
from baymorph.pipeline.config import load_resolved_config
from baymorph.pipeline.diagnostics_common import resolve_diagnostic_config
from baymorph.pipeline.multi_observation_config import (
    resolve_multi_observation_observation_configs,
)
from baymorph.pipeline.multi_observation_fit import (
    _load_multi_observation_config,
    run_multi_observation_fit_from_config,
)
from baymorph.pipeline.multi_observation_outputs import multi_observation_paths


def _uniform(lower: float, upper: float) -> dict:
    return {"type": "uniform", "lower": lower, "upper": upper}


def _shared(lower: float, upper: float) -> dict:
    return {"coupling": "shared", "prior": _uniform(lower, upper)}


def _independent(lower: float, upper: float) -> dict:
    priors = {name: _uniform(lower, upper) for name in ("g", "r")}
    return {"coupling": "independent", "priors": priors}


def _write_project(project: Path, folder: str = "configs") -> Path:
    """Write a joint configuration of two images and return its file."""
    directory = project / folder
    directory.mkdir(parents=True)

    for name in ("g", "r"):
        (directory / f"{name}.yaml").write_text(
            yaml.safe_dump(
                {
                    "object": {"name": f"galaxy_{name}"},
                    "data": {
                        "image_path": f"data/{name}.fits",
                        "mask_path": f"data/{name}_mask.fits",
                    },
                    "outputs": {"root": "runs"},
                }
            )
        )

    joint = directory / "joint.yaml"
    joint.write_text(
        yaml.safe_dump(
            {
                "observations": {
                    name: {"config_path": f"{name}.yaml"} for name in ("g", "r")
                },
                "outputs": {"root": "runs", "analysis_name": "both"},
                "fit": {
                    "models": ["single_sersic"],
                    "multi_observation": {
                        "parameters": {
                            "flux": _independent(1.0, 1.0e5),
                            "re": _shared(1.0, 20.0),
                            "n": _shared(0.5, 6.0),
                            "q": _shared(0.3, 1.0),
                            "theta": _shared(-1.5, 1.5),
                            "x0": _shared(10.0, 20.0),
                            "y0": _shared(10.0, 20.0),
                            "background_level": _independent(-5.0, 5.0),
                        }
                    },
                },
            }
        )
    )

    return joint


def test_a_joint_fit_reads_its_paths_from_the_project_folder(tmp_path, monkeypatch):
    project = tmp_path / "project"
    joint = _write_project(project)
    (project / "notebooks").mkdir()
    monkeypatch.chdir(project / "notebooks")

    runner = BayMorphRunner("configs/joint.yaml", verbose=False)
    fit_directory = project / "runs" / "both" / "fits" / "single_sersic"

    # The runner, the fit, which reads the file again, and the diagnostics.
    for config in (
        runner.config,
        _load_multi_observation_config(joint)[0],
        resolve_diagnostic_config(joint)[0],
    ):
        paths = multi_observation_paths(config)
        assert paths["fits"]["single_sersic"]["dir"] == fit_directory

    # An image of the joint fit is the same image fitted alone.
    observations = runner._multi_observation_configs()

    for name in ("g", "r"):
        alone = BayMorphRunner(f"configs/{name}.yaml", verbose=False).config

        assert observations[name]["outputs"]["root"] == str(project / "runs")
        assert observations[name]["data"]["image_path"] == str(
            project / "data" / f"{name}.fits"
        )
        assert observations[name]["data"] == alone["data"]
        assert observations[name]["outputs"] == alone["outputs"]
        # Every function that takes the file of one image reads it by this
        # rule, from whatever folder; so do the diagnostics of a saved fit.
        assert load_resolved_config(f"../configs/{name}.yaml") == alone
        assert resolve_diagnostic_config(joint.with_name(f"{name}.yaml"))[0] == alone


def test_files_in_another_folder_keep_the_working_directory(tmp_path, monkeypatch):
    joint = _write_project(tmp_path, "settings")
    monkeypatch.chdir(tmp_path)

    config, base_dir = _load_multi_observation_config(joint)
    observations = resolve_multi_observation_observation_configs(
        config, base_dir=base_dir
    )

    assert config["outputs"]["root"] == "runs"
    assert observations["g"]["outputs"]["root"] == "runs"
    assert observations["g"]["data"]["image_path"] == "data/g.fits"


def test_the_joint_output_root_may_start_from_the_home_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    config = yaml.safe_load(_write_project(tmp_path / "project").read_text())
    config["outputs"]["root"] = "~/runs"

    assert multi_observation_paths(config)["base"] == tmp_path / "runs" / "both"


def test_the_maker_writes_absolute_paths(tmp_path, monkeypatch):
    """The files made from one folder of the project serve in every other one."""
    project = tmp_path / "project"
    header = fits.Header()
    header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
    header["CRPIX1"], header["CRPIX2"] = 16.0, 16.0
    header["CRVAL1"], header["CRVAL2"] = 150.0, 2.0
    header["CDELT1"], header["CDELT2"] = -0.2 / 3600.0, 0.2 / 3600.0
    (project / "data").mkdir(parents=True)
    (project / "notebooks").mkdir()

    for name in ("g", "r"):
        fits.writeto(project / "data" / f"{name}.fits", np.zeros((31, 31)), header)

    monkeypatch.chdir(project / "notebooks")
    make_multi_observation_config(
        {name: f"../data/{name}.fits" for name in ("g", "r")},
        target_positions={name: "center" for name in ("g", "r")},
        parameters={
            "flux": _independent(1.0, 1.0e5),
            "re_arcsec": _shared(0.5, 5.0),
            "n": _shared(0.5, 6.0),
            "q": _shared(0.3, 1.0),
            "position_angle": _shared(-1.5, 1.5),
            "ra": _shared(149.99, 150.01),
            "dec": _shared(1.99, 2.01),
            "background_level": _independent(-5.0, 5.0),
        },
        output_dir="../configs",
        outputs_root="../runs",
    )
    monkeypatch.chdir(tmp_path)
    runner = BayMorphRunner(project / "configs" / "joint.yaml", verbose=False)
    observations = runner._multi_observation_configs()

    assert runner.config["outputs"]["root"] == str(project / "runs")

    for name in ("g", "r"):
        config = observations[name]
        assert config["data"]["image_path"] == str(project / "data" / f"{name}.fits")
        assert config["outputs"]["root"] == str(project / "runs")
        assert config["object"]["name"] == name


def test_a_joint_file_that_is_not_yaml_names_the_file_and_the_line(tmp_path):
    joint = tmp_path / "joint.yaml"
    joint.write_text("observations:\n  g: {config_path: g.yaml}\n r: [\n")

    with pytest.raises(ValueError, match="joint.yaml is not valid YAML.* line 3"):
        run_multi_observation_fit_from_config(joint)
