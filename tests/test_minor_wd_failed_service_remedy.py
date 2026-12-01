"""The remedy that a failed request to a calibration service states."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from baymorph import ObservationAdvisor
from baymorph.core.header_metadata import read_header
from baymorph.pipeline.calibration_bridges import BridgeTransportError, consult_bridges

REMEDY = (
    "An advisor asks once for an image and its calibration: create the advisor "
    "again, or run the command again, to ask once more, or declare zeropoint "
    "and photometric_system in data.calibration (--zeropoint, "
    "--photometric-system)."
)


def _acs_header() -> fits.Header:
    """Return the header of an ACS/WFC F814W image drizzled to cps.

    ``PHOTFLAM`` is 0, so the header gives no zeropoint and the calculator
    is asked for the date of the observation.
    """
    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRPIX1"] = 41.0
    header["CRPIX2"] = 41.0
    header["CRVAL1"] = 195.0
    header["CRVAL2"] = 27.9
    header["CDELT1"] = -0.05 / 3600.0
    header["CDELT2"] = 0.05 / 3600.0
    header["TELESCOP"] = "HST"
    header["INSTRUME"] = "ACS"
    header["DETECTOR"] = "WFC"
    header["FILTER1"] = "CLEAR1L"
    header["FILTER2"] = "F814W"
    header["FILENAME"] = "j9ty22010_drz.fits"
    header["BUNIT"] = "ELECTRONS"
    header["D001OUUN"] = "cps"
    header["PHOTFLAM"] = 0.0
    header["PHOTPLAM"] = 8045.0
    header["EXPSTART"] = 54122.6577005
    header["EXPEND"] = 54122.74369596
    header["EXPTIME"] = 1400.0
    return header


def test_a_failed_request_names_what_asks_again(acs_calculator) -> None:
    acs_calculator.error = BridgeTransportError(
        "did not answer within 30 s", "The read operation timed out"
    )

    (outcome,) = consult_bridges(read_header(_acs_header()), online=True)

    assert outcome.status == "failed"
    assert outcome.detail.endswith(
        "The flux priors follow the rule without a zeropoint. " + REMEDY
    )
    assert "propose again online" not in outcome.detail


def test_the_same_advisor_does_not_ask_again_and_a_new_one_does(
    tmp_path: Path, acs_calculator
) -> None:
    acs_calculator.error = BridgeTransportError(
        "did not answer within 30 s", "The read operation timed out"
    )
    y, x = np.indices((81, 81), dtype=float)
    image = 2.0 * np.exp(-0.5 * (((x - 40.0) / 4.0) ** 2 + ((y - 40.0) / 3.0) ** 2))
    fits_path = tmp_path / "acs.fits"
    fits.writeto(fits_path, image, _acs_header())

    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))
    report = advisor.header_report()

    assert len(acs_calculator.calls) == 1
    assert REMEDY in report

    advisor.header_report()

    assert len(acs_calculator.calls) == 1

    ObservationAdvisor(fits_path, target_position=(40.0, 40.0)).header_report()

    assert len(acs_calculator.calls) == 2
