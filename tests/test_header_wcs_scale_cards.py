"""The old header reader takes a WCS scale only from cards that give it."""

from __future__ import annotations

import warnings

import pytest
from astropy.io import fits

from baymorph.core.header_metadata import read_celestial_wcs, read_header

SCALE = 0.2 / 3600.0


def _header(**cards) -> fits.Header:
    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRPIX1"] = 50.0
    header["CRPIX2"] = 50.0
    header["CRVAL1"] = 150.0
    header["CRVAL2"] = 2.0

    for keyword, value in cards.items():
        header[keyword] = value

    return header


def _scale(header: fits.Header):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_header(header)["pixel_scale"], read_celestial_wcs(header)


@pytest.mark.parametrize(
    "cards",
    [
        {"CD1_1": -SCALE},
        {"CD1_2": SCALE},
        {"CD1_1": -SCALE, "CD1_2": SCALE, "CD2_1": -SCALE, "CD2_2": SCALE},
        {"PC1_1": 0.8, "PC1_2": -0.6, "PC2_1": 0.6, "PC2_2": 0.8},
        {"PC1_1": -SCALE},
        {"PC1_1": -SCALE, "PC2_2": 1.0},
    ],
)
def test_an_incomplete_singular_or_unscaled_matrix_gives_no_scale(cards):
    quantity, wcs = _scale(_header(**cards))

    assert quantity.status == "ambiguous"
    assert quantity.value is None
    assert wcs is None
    assert "data.pixel_scale" in quantity.note


@pytest.mark.parametrize(
    "cards",
    [
        {"CD1_1": -SCALE, "CD2_2": SCALE},
        {"CD1_1": -SCALE, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": SCALE},
        {"CDELT1": -SCALE, "CDELT2": SCALE},
        {"PC1_1": -SCALE, "PC2_2": SCALE},
    ],
)
def test_a_declared_scale_is_read(cards):
    quantity, wcs = _scale(_header(**cards))

    assert quantity.status == "derived"
    assert quantity.value == pytest.approx(0.2)
    assert wcs is not None
