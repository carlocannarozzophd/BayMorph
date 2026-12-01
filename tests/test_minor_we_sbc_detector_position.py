"""In the SBC a drawn centre moves the source on the detector."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.validation import (
    MultiObservationGroundTruth,
    ObservationTruth,
    build_preparation_free_multi_observation_case,
)
from baymorph.validation.multi_observation_sbc import (
    build_preparation_free_sbc_case,
    draw_multi_observation_sbc_truth,
)


def _reference_truth(**parameters) -> MultiObservationGroundTruth:
    return MultiObservationGroundTruth(
        model_name="single_sersic",
        parameters={
            "flux__g": 900.0,
            "flux__r": 1200.0,
            "re_arcsec": 1.2,
            "n": 2.0,
            "q": 0.65,
            "position_angle": 0.0,
            "ra": 150.0,
            "dec": 30.0,
            "background_level__g": 0.0,
            "background_level__r": 0.0,
            **parameters,
        },
        observations={
            "g": ObservationTruth(
                image_shape=(61, 61),
                pixel_scale=0.20,
                psf_metadata={"fwhm_pixels": 2.0},
                noise_metadata={"sigma": 8.0},
                metadata={"rotation_deg": 0.0, "crpix": (31.0, 31.0), "seed": 11},
            ),
            "r": ObservationTruth(
                image_shape=(47, 73),
                pixel_scale=0.35,
                psf_metadata={"fwhm_pixels": 2.8},
                noise_metadata={"sigma": 11.0},
                metadata={"rotation_deg": 32.0, "crpix": (38.0, 24.0), "seed": 22},
            ),
        },
        random_seed=42,
    )


def test_the_drawn_centre_moves_the_source_on_the_detector():
    peaks = {"g": set(), "r": set()}

    for index in range(3):
        draw, case = build_preparation_free_sbc_case(_reference_truth(), index=index)
        ra, dec = draw.truth.parameter("ra"), draw.truth.parameter("dec")

        for name, wcs in case.wcs_by_observation.items():
            np.testing.assert_array_equal(wcs.wcs.crval, [150.0, 30.0])

            x, y = wcs.world_to_pixel_values(ra, dec)
            image = case.noiseless_images[name]
            peak_y, peak_x = np.unravel_index(np.argmax(image), image.shape)

            assert abs(peak_x - x) <= 1.0 and abs(peak_y - y) <= 1.0
            peaks[name].add((int(peak_y), int(peak_x)))

    assert len(peaks["g"]) == 3
    assert len(peaks["r"]) == 3


@pytest.mark.parametrize("parameters", [{"ra": 150.01}, {"dec": 29.99}])
def test_a_reference_outside_the_centre_prior_is_refused(parameters):
    with pytest.raises(ValueError, match="outside its prior"):
        draw_multi_observation_sbc_truth(_reference_truth(**parameters), index=0)


def test_a_fixed_truth_keeps_its_centre_on_the_reference_pixel():
    case = build_preparation_free_multi_observation_case(
        _reference_truth(ra=150.0001, dec=30.0002)
    )

    for wcs in case.wcs_by_observation.values():
        np.testing.assert_array_equal(wcs.wcs.crval, [150.0001, 30.0002])
