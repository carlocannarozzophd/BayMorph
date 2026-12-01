"""The real-preparation workspace places the sky reference where declared."""

from __future__ import annotations

from dataclasses import replace

import pytest
from astropy.io import fits
from astropy.wcs import WCS

from baymorph.validation import (
    MultiObservationGroundTruth,
    MultiObservationValidationWorkspace,
    ObservationTruth,
)


def make_truth() -> MultiObservationGroundTruth:
    def observation(shape, scale, fwhm, sigma, rotation, crpix, seed):
        return ObservationTruth(
            image_shape=shape,
            pixel_scale=scale,
            psf_metadata={"fwhm_pixels": fwhm},
            noise_metadata={"sigma": sigma},
            metadata={
                "rotation_deg": rotation,
                "crpix": crpix,
                "seed": seed,
                "raw_background": 100.0,
            },
        )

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
        },
        observations={
            "g": observation((61, 61), 0.20, 2.0, 8.0, 0.0, (31.0, 31.0), 11),
            "r": observation((47, 73), 0.35, 2.8, 11.0, 32.0, (38.0, 24.0), 22),
        },
        random_seed=42,
    )


def _header(tmp_path, truth, band: str) -> fits.Header:
    MultiObservationValidationWorkspace(tmp_path).write_case("case", truth)
    return fits.getheader(tmp_path / "case" / "input" / f"{band}.fits")


def test_a_declared_crval_is_the_sky_position_of_the_reference_pixel(tmp_path):
    truth = make_truth()
    observations = dict(truth.observations)
    metadata = dict(observations["g"].metadata)
    metadata["crval"] = (150.0005, 30.0002)
    observations["g"] = replace(observations["g"], metadata=metadata)

    header = _header(tmp_path, replace(truth, observations=observations), "g")

    assert header["CRVAL1"] == pytest.approx(150.0005)
    assert header["CRVAL2"] == pytest.approx(30.0002)

    # The source stays at the ra, dec of the truth, so it moves off the
    # reference pixel on the detector.
    x, y = WCS(header).world_to_pixel_values(150.0, 30.0)

    assert abs(float(x) + 1.0 - header["CRPIX1"]) > 1.0


def test_without_crval_the_reference_follows_the_truth(tmp_path):
    header = _header(tmp_path, make_truth(), "g")

    assert header["CRVAL1"] == pytest.approx(150.0)
    assert header["CRVAL2"] == pytest.approx(30.0)
