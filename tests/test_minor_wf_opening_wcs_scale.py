"""The opening messages name a celestial WCS declared without its scale."""

from __future__ import annotations

import pytest
from astropy.io import fits

from baymorph.core.header_metadata import read_header
from baymorph.core.observation import ObservationMetadata
from baymorph.pipeline.opening import RegionRequest, SkyPosition


def _metadata(*, celestial: bool) -> ObservationMetadata:
    """Return the metadata of a 401 x 401 image whose WCS has no scale."""
    header = fits.Header()
    header["NAXIS"] = 2
    header["NAXIS1"] = 401
    header["NAXIS2"] = 401

    if celestial:
        header["CTYPE1"] = "RA---TAN"
        header["CTYPE2"] = "DEC--TAN"
        header["CRPIX1"] = 201.0
        header["CRPIX2"] = 201.0
        header["CRVAL1"] = 150.0
        header["CRVAL2"] = 2.0
        header["CDELT1"] = -0.2 / 3600.0

    return ObservationMetadata.from_header(header, reading=read_header(header))


def test_a_target_in_ra_and_dec_names_the_missing_scale() -> None:
    with pytest.raises(ValueError) as error:
        SkyPosition(ra=150.0, dec=2.0).pixel(_metadata(celestial=True))

    message = str(error.value)
    assert "celestial WCS without its pixel scale" in message
    assert "neither CDi_j nor both CDELT1 and CDELT2" in message
    assert "give the target in pixels" in message
    assert "data.pixel_scale" in message
    assert "no celestial WCS" not in message


def test_a_region_in_arcsec_names_the_missing_scale() -> None:
    request = RegionRequest.of({"size": 20.0}, target="center")

    with pytest.raises(ValueError) as error:
        request.resolve(_metadata(celestial=True))

    message = str(error.value)
    assert "celestial WCS without its pixel scale" in message
    assert "neither CDi_j nor both CDELT1 and CDELT2" in message
    assert "declare data.pixel_scale" in message
    assert "no celestial WCS" not in message


def test_a_header_without_a_celestial_wcs_keeps_its_messages() -> None:
    metadata = _metadata(celestial=False)

    with pytest.raises(ValueError, match="has no celestial WCS, so a target"):
        SkyPosition(ra=150.0, dec=2.0).pixel(metadata)

    with pytest.raises(ValueError, match="has no celestial WCS, so declare"):
        RegionRequest.of({"size": 20.0}, target="center").resolve(metadata)
