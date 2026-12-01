"""The recovery prior contract refuses a truth outside its own priors.

The joint recovery contract of the validation workspace fixes the priors of
``n`` (0.8 to 4), ``q`` (0.3 to 1) and ``position_angle`` (-pi/2 to pi/2 rad),
and no one compared the truth with them, so a case whose truth lay outside
was written and fitted, and its recovery failed for a reason that lay in the
validation prior. The contract now refuses such a truth, naming the
parameter, its value and the bounds, before the workspace writes any file;
the preparation-free builder, which takes the same contract, refuses it too.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from baymorph.validation import (
    MultiObservationGroundTruth,
    MultiObservationValidationWorkspace,
    ObservationTruth,
)
from baymorph.validation.multi_observation_preparation_free import (
    build_preparation_free_multi_observation_case,
)


def _truth(**parameters: float) -> MultiObservationGroundTruth:
    observations = {
        name: ObservationTruth(
            image_shape=(61, 61),
            pixel_scale=0.2,
            psf_metadata={"fwhm_pixels": 2.0},
            noise_metadata={"sigma": sigma},
            metadata={"crpix": (31.0, 31.0), "raw_background": 100.0, "seed": seed},
        )
        for name, sigma, seed in (("g", 8.0, 11), ("r", 11.0, 22))
    }

    return MultiObservationGroundTruth(
        model_name="single_sersic",
        parameters={
            "flux__g": 900.0,
            "flux__r": 1200.0,
            "re_arcsec": 1.2,
            "n": 2.0,
            "q": 0.65,
            "position_angle": 0.35,
            "ra": 150.0,
            "dec": 30.0,
            "background_level__g": 0.0,
            "background_level__r": 0.0,
            **parameters,
        },
        observations=observations,
        random_seed=42,
    )


ANGLE_BOUNDS = "uniform from -1.5707963267948966 to 1.5707963267948966"

OUTSIDE = [
    ("position_angle", 1.58, ANGLE_BOUNDS),
    ("position_angle", -1.6, ANGLE_BOUNDS),
    ("n", 5.0, "uniform from 0.8 to 4.0"),
    ("q", 0.2, "uniform from 0.3 to 1.0"),
]


@pytest.mark.parametrize(("name", "value", "bounds"), OUTSIDE)
def test_the_workspace_refuses_a_truth_outside_its_prior(
    tmp_path: Path, name: str, value: float, bounds: str
) -> None:
    with pytest.raises(ValueError) as refusal:
        MultiObservationValidationWorkspace(tmp_path).write_case(
            "case", _truth(**{name: value})
        )

    message = str(refusal.value)

    assert f"The truth of {name}, {value!r}" in message
    assert bounds in message
    assert not (tmp_path / "case").exists()


@pytest.mark.parametrize(("name", "value", "bounds"), OUTSIDE[:1])
def test_the_preparation_free_builder_refuses_it_too(
    name: str, value: float, bounds: str
) -> None:
    with pytest.raises(ValueError, match=bounds):
        build_preparation_free_multi_observation_case(_truth(**{name: value}))


def test_a_truth_on_the_bounds_is_written(tmp_path: Path) -> None:
    truth = _truth(position_angle=0.5 * math.pi, n=4.0, q=0.3)

    joint = MultiObservationValidationWorkspace(tmp_path).write_case("case", truth)

    assert joint.is_file()


def test_the_priors_of_the_contract_are_unchanged() -> None:
    contract = MultiObservationValidationWorkspace._parameter_config(_truth())

    assert {
        name: (contract[name]["prior"]["lower"], contract[name]["prior"]["upper"])
        for name in ("n", "q", "position_angle")
    } == {
        "n": (0.8, 4.0),
        "q": (0.3, 1.0),
        "position_angle": (-0.5 * math.pi, 0.5 * math.pi),
    }
