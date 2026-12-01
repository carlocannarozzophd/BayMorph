"""A noise calibration that a rebuilt preparation made stale stops the fit.

outputs.overwrite: true rebuilds the preparation in place, but never the
immutable calibration of the sky correlation nor its nearest-neighbour
factorization. When the rebuilt preparation differs, the fit is stopped
before anything is written, with both products named and the ways out; when
it is the same, they are used as before. No sampler runs here.
"""

from __future__ import annotations

import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

import baymorph.runner as runner_module
from baymorph.pipeline.config import load_config
from baymorph.runner import BayMorphRunner

ROOT = Path(__file__).resolve().parents[1]


class _FitStarted(Exception):
    """Raised in place of the fit once the noise products are ready."""


@pytest.fixture
def no_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    def fit(config: dict[str, Any]) -> None:
        raise _FitStarted

    monkeypatch.setattr(runner_module, "run_real_fit", fit)


def _prepared_runner(tmp_path: Path, *, cutout_size: int) -> BayMorphRunner:
    config = load_config(ROOT / "configs" / "simulated_galaxy.yaml")
    config["data"]["image_path"] = str(tmp_path / "input" / "simulated_galaxy.fits")
    config["outputs"] = {"root": str(tmp_path / "runs"), "overwrite": True}
    config["data"]["cutout"]["size"] = cutout_size

    if not (tmp_path / "input").exists():
        BayMorphRunner(deepcopy(config), verbose=False).simulate()

    del config["simulation"]
    runner = BayMorphRunner(config, verbose=False)
    runner.prepare_image()

    return runner


def _noise_products(tmp_path: Path) -> tuple[Path, Path]:
    preparation = tmp_path / "runs" / "simulated_galaxy" / "image_preparation"

    return (
        preparation / "correlated_gaussian_noise.npz",
        preparation / "correlated_gaussian_vecchia",
    )


def test_a_changed_preparation_stops_the_fit_and_names_the_products(
    tmp_path: Path, no_fit: None
) -> None:
    with pytest.raises(_FitStarted):
        _prepared_runner(tmp_path, cutout_size=201).fit()

    calibration, factorizations = _noise_products(tmp_path)
    before = calibration.read_bytes()
    runner = _prepared_runner(tmp_path, cutout_size=181)

    with pytest.raises(ValueError) as raised:
        runner.fit()

    message = str(raised.value)
    assert "does not match the current" in message
    assert str(calibration) in message
    assert str(factorizations) in message
    assert "new object.name" in message
    assert calibration.read_bytes() == before

    calibration.unlink()
    shutil.rmtree(factorizations)

    with pytest.raises(_FitStarted):
        runner.fit()

    assert calibration.read_bytes() != before


def test_an_unchanged_preparation_keeps_its_noise_products(
    tmp_path: Path, no_fit: None
) -> None:
    with pytest.raises(_FitStarted):
        _prepared_runner(tmp_path, cutout_size=201).fit()

    calibration, _ = _noise_products(tmp_path)
    before = calibration.read_bytes()

    with pytest.raises(_FitStarted):
        _prepared_runner(tmp_path, cutout_size=201).fit()

    assert calibration.read_bytes() == before
