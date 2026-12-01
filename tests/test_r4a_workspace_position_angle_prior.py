"""The recovery contract gives the position angle its axial period.

The joint recovery contract of the validation workspace declared the position
angle uniform from -1.5 to 1.5 rad, which leaves out 0.07 rad of orientations
on each side, so a truth in that gap was refused although the angle is axial.
The prior now covers one period, from -pi/2 to pi/2, as the packaged priors
of ``theta`` and the SBC contract do, and a truth outside it is still refused
before any file is written.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from baymorph.validation import (
    MultiObservationGroundTruth,
    MultiObservationValidationWorkspace,
    ObservationTruth,
)

HALF_TURN = 0.5 * np.pi


def _truth(position_angle: float) -> MultiObservationGroundTruth:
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
            "position_angle": position_angle,
            "ra": 150.0,
            "dec": 30.0,
            "background_level__g": 0.0,
            "background_level__r": 0.0,
        },
        observations=observations,
        random_seed=42,
    )


def test_the_position_angle_prior_covers_one_axial_period() -> None:
    contract = MultiObservationValidationWorkspace._parameter_config(_truth(0.35))

    assert contract["position_angle"] == {
        "coupling": "shared",
        "prior": {"type": "uniform", "lower": -HALF_TURN, "upper": HALF_TURN},
    }


@pytest.mark.parametrize("position_angle", [1.55, -1.56, HALF_TURN, -HALF_TURN])
def test_a_truth_anywhere_in_the_period_is_written(
    tmp_path: Path, position_angle: float
) -> None:
    joint = MultiObservationValidationWorkspace(tmp_path).write_case(
        "case", _truth(position_angle)
    )

    assert joint.is_file()


@pytest.mark.parametrize(
    "position_angle", [1.58, -1.6, float(np.nextafter(HALF_TURN, 2.0))]
)
def test_a_truth_outside_the_period_is_still_refused(
    tmp_path: Path, position_angle: float
) -> None:
    with pytest.raises(ValueError) as refusal:
        MultiObservationValidationWorkspace(tmp_path).write_case(
            "case", _truth(position_angle)
        )

    message = str(refusal.value)

    assert f"The truth of position_angle, {position_angle!r}" in message
    assert f"uniform from {-HALF_TURN!r} to {HALF_TURN!r}" in message
    assert not (tmp_path / "case").exists()
