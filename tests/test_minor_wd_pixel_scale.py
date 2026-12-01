"""A celestial WCS without its scale in the header read by the advisor."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from baymorph import ObservationAdvisor
from baymorph.core.header_metadata import read_celestial_wcs, read_header
from baymorph.core.observation import ObservationMetadata


def _tan_header(**scale_cards: float) -> fits.Header:
    """Return a TAN header of an 81 x 81 image with the given scale cards."""
    header = fits.Header()
    header["NAXIS"] = 2
    header["NAXIS1"] = 81
    header["NAXIS2"] = 81
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRPIX1"] = 41.0
    header["CRPIX2"] = 41.0
    header["CRVAL1"] = 150.0
    header["CRVAL2"] = 2.0

    for keyword, value in scale_cards.items():
        header[keyword] = value

    return header


@pytest.mark.parametrize(
    "scale_cards",
    [{}, {"CDELT1": -0.2 / 3600.0}, {"PC1_1": 1.0, "PC2_2": 1.0}],
    ids=["no scale cards", "one CDELT", "PC without CDELT"],
)
def test_a_celestial_wcs_without_its_scale_gives_no_pixel_scale(
    scale_cards: dict[str, float],
) -> None:
    header = _tan_header(**scale_cards)

    reading = read_header(header)
    scale = reading["pixel_scale"]
    metadata = ObservationMetadata.from_header(header, reading=reading)

    assert scale.status == "ambiguous"
    assert not scale.usable
    assert scale.value is None
    assert "without its scale" in scale.note
    assert "one degree per pixel" in scale.note
    assert "Declare data.pixel_scale" in scale.note
    assert reading.celestial_wcs is None
    assert read_celestial_wcs(header) is None
    assert metadata.pixel_scale is None
    assert metadata.wcs is None


@pytest.mark.parametrize(
    "scale_cards",
    [
        {"CDELT1": -0.2 / 3600.0, "CDELT2": 0.2 / 3600.0},
        {"CD1_1": -0.2 / 3600.0, "CD2_2": 0.2 / 3600.0},
    ],
    ids=["CDELT", "CD"],
)
def test_a_celestial_wcs_with_its_scale_is_read_as_before(
    scale_cards: dict[str, float],
) -> None:
    reading = read_header(_tan_header(**scale_cards))
    scale = reading["pixel_scale"]

    assert scale.status == "derived"
    assert scale.value == pytest.approx(0.2)
    assert reading.celestial_wcs is not None


def test_a_header_without_celestial_axes_still_has_a_missing_scale() -> None:
    header = _tan_header()
    header["CTYPE1"] = "LINEAR"
    header["CTYPE2"] = "LINEAR"

    assert read_header(header)["pixel_scale"].status == "missing"
    assert read_header(fits.Header())["pixel_scale"].status == "missing"


def _write_galaxy_without_wcs_scale(path) -> None:
    """Write a Gaussian source whose header lost its CD matrix."""
    y, x = np.indices((81, 81), dtype=float)
    data = 20.0 + 500.0 * np.exp(
        -0.5 * (((x - 40.0) / 5.0) ** 2 + ((y - 40.0) / 3.0) ** 2)
    )
    header = _tan_header()
    del header["NAXIS"], header["NAXIS1"], header["NAXIS2"]
    header["BUNIT"] = "counts"
    fits.writeto(path, data, header)


def test_the_advisor_does_not_show_one_degree_per_pixel(tmp_path) -> None:
    fits_path = tmp_path / "galaxy.fits"
    _write_galaxy_without_wcs_scale(fits_path)

    advisor = ObservationAdvisor(fits_path, target_position="center")

    assert advisor.inspect().pixel_scale is None
    assert "3600" not in advisor.summary()


def test_a_region_in_arcsec_needs_a_declared_pixel_scale(tmp_path) -> None:
    fits_path = tmp_path / "galaxy.fits"
    _write_galaxy_without_wcs_scale(fits_path)

    with pytest.raises(ValueError, match="declare data.pixel_scale"):
        ObservationAdvisor(
            fits_path, target_position="center", region={"size": 60}
        ).inspect()
