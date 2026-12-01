"""The gain of the detector is proposed only for an image known not combined."""

from __future__ import annotations

import pytest
from astropy.io import fits

from baymorph.core.header_metadata import read_header
from baymorph.pipeline.prior_proposals import propose_effective_gain


def _propose(header: fits.Header, **kwargs):
    return propose_effective_gain(
        read_header(header), sky_scale=1.0, measured_sky_level=0.0, **kwargs
    )


def _adu(**cards) -> fits.Header:
    header = fits.Header()
    header["BUNIT"] = "ADU"
    header["GAIN"] = 2.0

    for keyword, value in cards.items():
        header[keyword] = value

    return header


def test_a_stack_that_records_its_combination_needs_a_declared_factor() -> None:
    stack = _propose(_adu(NCOMBINE=10))

    assert read_header(_adu(NCOMBINE=10))["n_combined"].value == 10
    assert stack.declaration is None
    assert stack.candidates == {"gain_keyword": pytest.approx(2.0)}
    assert any("NCOMBINE" in note for note in stack.notes)

    declared = _propose(_adu(NCOMBINE=10), resampling_variance_factor=0.8)

    assert declared.declaration == {"source": "declared", "gain": pytest.approx(2.5)}


def test_one_combined_exposure_or_none_recorded_keeps_the_keyword() -> None:
    for header in (_adu(NCOMBINE=1), _adu()):
        proposal = _propose(header)

        assert proposal.declaration == {"source": "declared", "gain": 2.0}
        assert any(
            "no keyword read from the header records a resampling" in note
            for note in proposal.notes
        )


def test_an_ambiguous_number_of_combined_exposures_counts_as_combined() -> None:
    reading = read_header(_adu(NCOMBINE=7.5))

    assert reading["n_combined"].status == "ambiguous"
    assert _propose(_adu(NCOMBINE=7.5)).declaration is None


def _hst(**cards) -> fits.Header:
    header = fits.Header()
    header["TELESCOP"] = "HST"
    header["BUNIT"] = "ELECTRONS"

    for keyword, value in cards.items():
        header[keyword] = value

    return header


def test_an_hst_image_drizzled_to_counts_needs_a_declared_factor() -> None:
    drizzled = _hst(D001OUUN="counts", D001KERN="square", D001PIXF=1.0)
    reading = read_header(drizzled)

    assert reading["resampling_kernel"].value == "square"
    assert reading["resampling_kernel"].convention == "hst"

    proposal = _propose(drizzled)

    assert proposal.declaration is None
    assert proposal.candidates == {"image_unit": 1.0}
    assert any("D001KERN" in note for note in proposal.notes)

    declared = _propose(drizzled, resampling_variance_factor=0.5)

    assert declared.declaration == {"source": "declared", "gain": pytest.approx(2.0)}


def test_a_single_hst_exposure_in_electrons_keeps_a_gain_of_one() -> None:
    proposal = _propose(_hst(NCOMBINE=1))

    assert proposal.declaration == {"source": "declared", "gain": 1.0}


def test_an_image_in_adu_per_second_needs_a_declared_factor() -> None:
    rate = fits.Header()
    rate["BUNIT"] = "ADU/s"
    rate["GAIN"] = 2.0
    rate["EXPTIME"] = 600.0

    undeclared = _propose(rate)

    assert undeclared.declaration is None
    assert undeclared.candidates == {"gain_keyword": pytest.approx(1200.0)}
    assert any("counts per second" in note for note in undeclared.notes)
    assert "No source of the effective gain qualifies" in undeclared.warnings[0]

    single = _propose(rate, resampling_variance_factor=1.0)

    assert single.declaration == {"source": "declared", "gain": pytest.approx(1200.0)}
