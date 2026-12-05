"""A hierarchical or wavelength-coupled axis ratio keeps the bound of every PSF.

Such a parameter takes in every observation a value drawn from its physical
prior through a Gaussian copula, so each value has the support of that prior:
under an empirical or a Gaussian PSF the prior must keep the lower bound of
the axis ratio of a Sersic-type component, as a shared prior does.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from baymorph.pipeline.multi_observation_config import (
    resolve_multi_observation_config,
)

GAUSSIAN_PSF = {"type": "gaussian", "gaussian": {"fwhm": 2.5}}
WAVELENGTHS = {"g": 4770.0, "r": 6231.0}


def _uniform(lower: float, upper: float) -> dict:
    return {"type": "uniform", "lower": lower, "upper": upper}


def _write_child(directory: Path, name: str, psf: dict | None) -> None:
    child = {
        "object": {"name": f"target_{name}"},
        "data": {"image_path": f"data/{name}.fits"},
        "outputs": {"root": "runs"},
    }

    if psf is not None:
        child["psf"] = psf

    (directory / f"{name}.yaml").write_text(yaml.safe_dump(child))


def _joint_config(coupling: str, q_lower: float) -> dict:
    def shared(prior: dict) -> dict:
        return {"coupling": "shared", "prior": prior}

    parameters = {
        "flux": {
            "coupling": "independent",
            "priors": {"g": _uniform(10.0, 1.0e4), "r": _uniform(10.0, 1.0e4)},
        },
        "re": shared(_uniform(1.0, 20.0)),
        "n": shared(_uniform(0.5, 6.0)),
        "q": {"coupling": coupling, "prior": _uniform(q_lower, 1.0)},
        "theta": shared(_uniform(-1.5, 1.5)),
        "x0": shared(_uniform(10.0, 20.0)),
        "y0": shared(_uniform(10.0, 20.0)),
        "background_level": {
            "coupling": "independent",
            "priors": {"g": _uniform(-5.0, 5.0), "r": _uniform(-5.0, 5.0)},
        },
    }
    observations = {
        name: {
            "config_path": f"{name}.yaml",
            "covariates": {
                "wavelength": {"value": wavelength, "unit": "Angstrom"}
            },
        }
        for name, wavelength in WAVELENGTHS.items()
    }

    return {
        "observations": observations,
        "fit": {
            "models": ["single_sersic"],
            "multi_observation": {"parameters": parameters},
        },
    }


@pytest.mark.parametrize("coupling", ["hierarchical", "wavelength"])
def test_a_thin_copula_axis_ratio_is_refused_when_an_observation_is_empirical(
    tmp_path: Path, coupling: str
):
    _write_child(tmp_path, "g", None)
    _write_child(tmp_path, "r", None)

    with pytest.raises(
        ValueError,
        match=(
            r"fit\.multi_observation\.parameters\.q\.prior, the prior of its "
            r"value in observation 'g', spans \[0\.1, 1\], beyond "
            r"\[0\.25, inf\], .* psf\.type 'empirical'"
        ),
    ):
        resolve_multi_observation_config(
            _joint_config(coupling, 0.1), base_dir=tmp_path
        )


@pytest.mark.parametrize("coupling", ["hierarchical", "wavelength"])
def test_a_thin_copula_axis_ratio_is_refused_under_gaussian_psfs(
    tmp_path: Path, coupling: str
):
    _write_child(tmp_path, "g", GAUSSIAN_PSF)
    _write_child(tmp_path, "r", GAUSSIAN_PSF)

    with pytest.raises(
        ValueError,
        match=(
            r"fit\.multi_observation\.parameters\.q\.prior, the prior of its "
            r"value in observation 'g', spans \[0\.1, 1\], beyond "
            r"\[0\.25, inf\], .* psf\.type 'gaussian'"
        ),
    ):
        resolve_multi_observation_config(
            _joint_config(coupling, 0.1), base_dir=tmp_path
        )


@pytest.mark.parametrize("coupling", ["hierarchical", "wavelength"])
def test_a_copula_axis_ratio_at_the_bound_is_accepted_under_gaussian_psfs(
    tmp_path: Path, coupling: str
):
    _write_child(tmp_path, "g", GAUSSIAN_PSF)
    _write_child(tmp_path, "r", GAUSSIAN_PSF)

    configs, layout = resolve_multi_observation_config(
        _joint_config(coupling, 0.25), base_dir=tmp_path
    )

    assert set(configs) == {"g", "r"}
    assert layout.observations == ("g", "r")


@pytest.mark.parametrize("coupling", ["hierarchical", "wavelength"])
def test_a_copula_axis_ratio_at_the_bound_is_accepted_under_an_empirical_psf(
    tmp_path: Path, coupling: str
):
    _write_child(tmp_path, "g", None)
    _write_child(tmp_path, "r", None)

    configs, _ = resolve_multi_observation_config(
        _joint_config(coupling, 0.25), base_dir=tmp_path
    )

    assert set(configs) == {"g", "r"}
