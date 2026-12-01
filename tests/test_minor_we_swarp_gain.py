"""The equivalent gain of a SWarp coadd is already in the units of the coadd."""

from __future__ import annotations

import pytest
from astropy.io import fits

from baymorph.core.header_metadata import read_header
from baymorph.pipeline.prior_proposals import propose_effective_gain


def _header(*, swarp: bool, unit: str, exposure: float, gain: float) -> fits.Header:
    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRPIX1"] = 50.0
    header["CRPIX2"] = 50.0
    header["CRVAL1"] = 150.0
    header["CRVAL2"] = 2.0
    header["CDELT1"] = -0.21 / 3600.0
    header["CDELT2"] = 0.21 / 3600.0
    header["BUNIT"] = unit
    header["EXPTIME"] = exposure
    header["GAIN"] = gain

    if swarp:
        header["SOFTNAME"] = "SWarp"
        header["RESAMPT1"] = "LANCZOS3"

    return header


def _propose(header: fits.Header, factor: float | None = 0.5):
    return propose_effective_gain(
        read_header(header),
        sky_scale=1.0,
        measured_sky_level=0.0,
        resampling_variance_factor=factor,
    )


def test_the_swarp_gain_of_a_coadd_in_adu_per_second_is_not_scaled():
    proposal = _propose(_header(swarp=True, unit="ADU/s", exposure=3600.0, gain=7200.0))

    assert proposal.candidates["gain_keyword"] == pytest.approx(7200.0)
    assert proposal.declaration == {
        "source": "declared",
        "gain": pytest.approx(14400.0),
    }
    assert any("not multiplied by the exposure time" in note for note in proposal.notes)


def test_the_swarp_gain_of_a_coadd_in_adu_is_unchanged():
    proposal = _propose(_header(swarp=True, unit="ADU", exposure=3600.0, gain=7200.0))

    assert proposal.candidates["gain_keyword"] == pytest.approx(7200.0)


def test_a_detector_gain_of_an_image_in_adu_per_second_takes_the_exposure_time():
    proposal = _propose(_header(swarp=False, unit="ADU/s", exposure=600.0, gain=2.5))

    assert proposal.candidates["gain_keyword"] == pytest.approx(1500.0)
    assert proposal.declaration == {"source": "declared", "gain": pytest.approx(3000.0)}
