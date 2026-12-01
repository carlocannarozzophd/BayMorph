"""A keyword written more than once in the header read by the advisor."""

from __future__ import annotations

from astropy.io import fits

from baymorph.core.header_metadata import read_header
from baymorph.pipeline.prior_proposals import propose_effective_gain


def _stacked_header() -> fits.Header:
    """Return a header in ADU whose stacking step appended GAIN and EXPTIME."""
    header = fits.Header()
    header["TELESCOP"] = "Example telescope"
    header["INSTRUME"] = "Example camera"
    header["BUNIT"] = "ADU"
    header["GAIN"] = (2.0, "Detector gain")
    header["EXPTIME"] = (30.0, "Exposure time of one frame")
    header.append(("GAIN", 40.0, "Gain written by the stacking step"))
    header.append(("EXPTIME", 3000.0, "Summed exposure time"))
    return header


def test_a_keyword_written_twice_with_different_values_is_conflicting() -> None:
    reading = read_header(_stacked_header())
    gain = reading["gain"]
    exposure = reading["exposure_time"]

    assert gain.status == "conflicting"
    assert not gain.usable
    assert gain.value is None
    assert gain.raw_value == 2.0
    assert gain.keyword == "GAIN"
    assert "writes GAIN more than once, with the values 2.0, 40.0" in gain.note
    assert gain.candidates == (("GAIN", 2.0), ("GAIN", 40.0))
    assert exposure.status == "conflicting"
    assert "writes EXPTIME more than once, with the values 30.0, 3000.0" in (
        exposure.note
    )


def test_a_keyword_repeated_with_the_same_value_is_read_as_before() -> None:
    header = fits.Header()
    header["BUNIT"] = "ADU"
    header["GAIN"] = (2.0, "Detector gain")
    header.append(("GAIN", 2, "the same value again"))

    gain = read_header(header)["gain"]

    assert gain.status == "convention"
    assert gain.value == 2.0
    assert gain.note == "GAIN is the gain in electrons per ADU."


def test_a_repeated_keyword_of_the_primary_header_is_conflicting() -> None:
    primary = fits.Header()
    primary["GAIN"] = 2.0
    primary.append(("GAIN", 40.0))
    image = fits.Header()
    image["BUNIT"] = "ADU"

    gain = read_header(image, primary_header=primary)["gain"]

    assert gain.status == "conflicting"
    assert gain.source == "primary"


def test_repeated_commentary_cards_are_not_a_conflict() -> None:
    header = fits.Header()
    header["BSOFTEN"] = 87.3959
    header["BOFFSET"] = 2.65496
    header.add_history(
        "Pixel values converted from asinh-scaled flux to linear flux using the "
        "BSOFTEN/BOFFSET keywords."
    )
    header.add_history("A later step of the cutout.")

    reading = read_header(header)

    assert reading["pixel_encoding"].status == "convention"
    assert reading.value("pixel_encoding") == "linear"


def test_the_gain_proposal_does_not_follow_the_first_of_two_gains() -> None:
    proposal = propose_effective_gain(read_header(_stacked_header()), sky_scale=1.0)

    assert proposal.declaration is None
    assert "gain_keyword" not in proposal.candidates
    assert "gain keyword not used: the gain keyword is conflicting" in (
        proposal.notes
    )


def test_a_declared_gain_settles_a_repeated_gain_keyword() -> None:
    reading = read_header(_stacked_header(), declarations={"gain": 40.0})
    gain = reading["gain"]

    assert gain.status == "declared"
    assert gain.value == 40.0
    assert gain.header is not None
    assert gain.header.status == "conflicting"
