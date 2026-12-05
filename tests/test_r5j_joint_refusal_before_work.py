"""A joint configuration that the fit would refuse is refused before any work.

Under an empirical or a Gaussian PSF the axis ratio of a Sérsic-type
component must stay at or above 0.25. A joint configuration whose shared
prior of ``q`` starts at 0.2 is refused by every joint stage of the runner
before any image is prepared, and by ``make_multi_observation_config`` before
any file is written. The work of each stage is a spy that records its call
and writes a file in the run directory of its observation, as the stage itself
would.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits

from baymorph import BayMorphRunner
from baymorph.pipeline.config_maker import make_multi_observation_config

BANDS = ("g", "r")

BOUND = (
    r"fit\.multi_observation\.parameters\.q\.prior, which observation 'g' "
    r"shares, spans \[0\.2, 1\], beyond \[0\.25, inf\], .* psf\.type "
    r"'empirical'"
)

STAGES = (
    "run_image_preparation",
    "run_psf_candidate_selection",
    "run_psf_construction",
    "build_correlated_noise_calibration",
    "ensure_vecchia_factorization_artifact",
)


def _uniform(lower: float, upper: float) -> dict:
    return {"type": "uniform", "lower": lower, "upper": upper}


def _shared(prior: dict) -> dict:
    return {"coupling": "shared", "prior": prior}


def _independent(prior: dict) -> dict:
    return {"coupling": "independent", "priors": {band: prior for band in BANDS}}


def _write_image(path: Path) -> None:
    """Write a small image with a celestial WCS."""
    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRPIX1"] = 19.0
    header["CRPIX2"] = 16.0
    header["CRVAL1"] = 150.0
    header["CRVAL2"] = 2.0
    header["CDELT1"] = -0.2 / 3600.0
    header["CDELT2"] = 0.2 / 3600.0
    fits.writeto(path, np.zeros((31, 37)), header)


def _write_project(
    tmp_path: Path, *, q_lower: float = 0.2, model: str = "single_sersic"
) -> Path:
    """Write two image configurations under an empirical PSF and a joint one."""
    for band in BANDS:
        _write_image(tmp_path / f"{band}.fits")
        child = {
            "object": {"name": f"target_{band}"},
            "data": {"image_path": str(tmp_path / f"{band}.fits")},
            "outputs": {"root": str(tmp_path / f"runs_{band}")},
            "psf": {"type": "empirical"},
        }
        (tmp_path / f"{band}.yaml").write_text(yaml.safe_dump(child))

    parameters = {
        "flux": _independent(_uniform(10.0, 1.0e4)),
        "re": _shared(_uniform(1.0, 20.0)),
        "n": _shared(_uniform(0.5, 6.0)),
        "q": _shared(_uniform(q_lower, 1.0)),
        "theta": _shared(_uniform(-0.5 * np.pi, 0.5 * np.pi)),
        "x0": _shared(_uniform(10.0, 20.0)),
        "y0": _shared(_uniform(10.0, 20.0)),
        "background_level": _independent(_uniform(-5.0, 5.0)),
    }
    joint = {
        "observations": {band: {"config_path": f"{band}.yaml"} for band in BANDS},
        "outputs": {"root": str(tmp_path / "joint_runs"), "analysis_name": "joint"},
        "fit": {
            "models": [model],
            "multi_observation": {"parameters": parameters},
        },
    }
    joint_path = tmp_path / "joint.yaml"
    joint_path.write_text(yaml.safe_dump(joint))

    return joint_path


@pytest.fixture
def stage_calls(monkeypatch) -> list[tuple[str, str]]:
    """Replace the work of every stage by a spy that writes one file."""
    calls: list[tuple[str, str]] = []

    def spy(stage: str):
        def work(config, **kwargs):
            name = str(config["object"]["name"])
            calls.append((stage, name))
            run_dir = Path(config["outputs"]["root"]) / name
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / f"{stage}.txt").write_text("product\n")

            return object()

        return work

    for stage in STAGES:
        monkeypatch.setattr(f"baymorph.runner.{stage}", spy(stage))

    return calls


def _files(tmp_path: Path) -> list[str]:
    """Return every file under the joint and the per-image output roots."""
    roots = [tmp_path / "joint_runs", *(tmp_path / f"runs_{band}" for band in BANDS)]

    return sorted(
        str(path.relative_to(tmp_path))
        for root in roots
        if root.exists()
        for path in root.rglob("*")
        if path.is_file()
    )


@pytest.mark.parametrize("stage", ["prepare_image", "run"])
def test_the_runner_refuses_the_prior_before_preparing_any_image(
    tmp_path: Path, stage_calls, stage: str
):
    runner = BayMorphRunner(_write_project(tmp_path), verbose=False)

    with pytest.raises(ValueError, match=BOUND):
        getattr(runner, stage)()

    assert _files(tmp_path) == []
    assert stage_calls == []


@pytest.mark.parametrize("stage", ["select_psf_candidates", "build_psf", "fit"])
def test_every_joint_stage_alone_refuses_the_prior_before_any_work(
    tmp_path: Path, stage_calls, stage: str
):
    runner = BayMorphRunner(_write_project(tmp_path), verbose=False)

    with pytest.raises(ValueError, match=BOUND):
        getattr(runner, stage)()

    assert _files(tmp_path) == []
    assert stage_calls == []


def test_a_model_without_a_geometry_contract_is_refused_before_preparing(
    tmp_path: Path, stage_calls
):
    runner = BayMorphRunner(
        _write_project(tmp_path, model="boxy_sersic"), verbose=False
    )

    with pytest.raises(ValueError, match="'boxy_sersic' has no geometry contract"):
        runner.prepare_image()

    assert _files(tmp_path) == []
    assert stage_calls == []


def test_a_prior_at_the_bound_prepares_every_image(tmp_path: Path, stage_calls):
    runner = BayMorphRunner(_write_project(tmp_path, q_lower=0.25), verbose=False)

    runner.prepare_image()

    assert stage_calls == [
        ("run_image_preparation", "target_g"),
        ("run_image_preparation", "target_r"),
    ]


def _maker_inputs(tmp_path: Path, *, psf_type: str) -> dict:
    observations = {}

    for band in BANDS:
        observations[band] = tmp_path / f"{band}.fits"
        _write_image(observations[band])

    parameters = {
        "flux": _independent(_uniform(1.0, 1.0e6)),
        "re_arcsec": _shared(_uniform(0.05, 30.0)),
        "n": _shared(_uniform(0.5, 6.0)),
        "q": _shared(_uniform(0.2, 1.0)),
        "position_angle": _shared(_uniform(-0.5 * np.pi, 0.5 * np.pi)),
        "ra": _shared(_uniform(149.99, 150.01)),
        "dec": _shared(_uniform(1.99, 2.01)),
        "background_level": _independent(_uniform(-100.0, 100.0)),
    }
    options = (
        {band: {"psf_type": "gaussian", "gaussian_fwhm_pixels": 2.5} for band in BANDS}
        if psf_type == "gaussian"
        else None
    )

    return {
        "observations": observations,
        "target_positions": {band: "center" for band in BANDS},
        "parameters": parameters,
        "output_dir": tmp_path / "configs",
        "outputs_root": tmp_path / "runs",
        "observation_options": options,
    }


def test_the_configuration_maker_refuses_the_prior_before_writing(tmp_path: Path):
    inputs = _maker_inputs(tmp_path, psf_type="empirical")

    with pytest.raises(ValueError, match=BOUND):
        make_multi_observation_config(**inputs)

    assert sorted(inputs["output_dir"].rglob("*.yaml")) == []


def test_the_configuration_maker_refuses_the_prior_under_gaussian_psfs(
    tmp_path: Path,
):
    inputs = _maker_inputs(tmp_path, psf_type="gaussian")

    with pytest.raises(ValueError, match=BOUND.replace("empirical", "gaussian")):
        make_multi_observation_config(**inputs)

    assert sorted(inputs["output_dir"].rglob("*.yaml")) == []


def test_the_configuration_maker_writes_the_bound_under_gaussian_psfs(
    tmp_path: Path,
):
    inputs = _maker_inputs(tmp_path, psf_type="gaussian")
    inputs["parameters"]["q"] = _shared(_uniform(0.25, 1.0))

    make_multi_observation_config(**inputs)

    assert sorted(path.name for path in inputs["output_dir"].rglob("*.yaml")) == [
        "g.yaml",
        "joint.yaml",
        "r.yaml",
    ]
