"""The simulation checks its PSF and the overwrite policy before writing.

Any simulation.psf.type used to be simulated as a Gaussian, and the error came
only after the image and a truth naming the other PSF were on disk. The truth
and the resolved configuration were also rewritten whatever
outputs.overwrite said, so a second realization under the same object name
replaced the truth of the first. Every check now runs before the first file
is written, and the truth is written last.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import baymorph.pipeline.simulation as simulation
from baymorph.pipeline.config import load_config
from baymorph.pipeline.simulation import run_simulation_from_config

ROOT = Path(__file__).resolve().parents[1]


def _config(
    tmp_path: Path, *, overwrite: bool, image: str = "first.fits", seed: int = 1
) -> dict[str, Any]:
    config = load_config(ROOT / "configs" / "simulated_galaxy.yaml")
    config["data"]["image_path"] = str(tmp_path / "input" / image)
    config["outputs"] = {"root": str(tmp_path / "runs"), "overwrite": overwrite}
    config["simulation"]["seed"] = seed

    return config


def _truth(tmp_path: Path) -> dict[str, Any]:
    path = tmp_path / "runs" / "simulated_galaxy" / "truth" / "truth.json"

    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("psf", "message"),
    [
        ({"type": "moffat", "fwhm": 3.0, "beta": 2.5}, "must be 'gaussian'"),
        ({"type": "gaussian"}, "fwhm must be a finite positive number"),
        ({"type": "gaussian", "fwhm": -2.0}, "fwhm must be a finite positive number"),
        ({"type": "gaussian", "fwhm": "wide"}, "fwhm must be a finite positive"),
        ({"type": "gaussian", "fwhm": 2.0, "size": 24}, "size must be a positive odd"),
        ("gaussian", "must be a mapping"),
    ],
    ids=["moffat", "no-fwhm", "negative-fwhm", "text-fwhm", "even-size", "text"],
)
def test_an_unrenderable_psf_is_refused_before_anything_is_written(
    tmp_path: Path, psf: Any, message: str
) -> None:
    config = _config(tmp_path, overwrite=True)
    config["simulation"]["psf"] = psf

    with pytest.raises((TypeError, ValueError), match=message):
        run_simulation_from_config(config)

    assert not (tmp_path / "input").exists()
    assert not (tmp_path / "runs").exists()


def test_a_second_realization_does_not_replace_the_first_without_overwrite(
    tmp_path: Path,
) -> None:
    run_simulation_from_config(_config(tmp_path, overwrite=False))
    run_dir = tmp_path / "runs" / "simulated_galaxy"
    before = {path: path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}

    with pytest.raises(FileExistsError) as raised:
        run_simulation_from_config(
            _config(tmp_path, overwrite=False, image="second.fits", seed=2)
        )

    message = str(raised.value)
    assert "truth.json" in message
    assert "config_resolved.yaml" in message
    assert "psf.fits" in message
    assert "new object.name" in message
    assert not (tmp_path / "input" / "second.fits").exists()
    assert {
        path: path.read_bytes() for path in run_dir.rglob("*") if path.is_file()
    } == before
    assert _truth(tmp_path)["seed"] == 1


def test_overwrite_replaces_the_realization(tmp_path: Path) -> None:
    run_simulation_from_config(_config(tmp_path, overwrite=True))
    run_simulation_from_config(
        _config(tmp_path, overwrite=True, image="second.fits", seed=2)
    )

    assert _truth(tmp_path)["seed"] == 2
    assert (tmp_path / "input" / "second.fits").is_file()


def test_a_run_stopped_on_the_way_leaves_no_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_simulation_from_config(_config(tmp_path, overwrite=True))
    truth = tmp_path / "runs" / "simulated_galaxy" / "truth" / "truth.json"
    assert truth.is_file()

    def stop(config: dict[str, Any]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(simulation, "save_resolved_config", stop)

    with pytest.raises(OSError, match="disk full"):
        run_simulation_from_config(_config(tmp_path, overwrite=True, seed=2))

    assert not truth.exists()
