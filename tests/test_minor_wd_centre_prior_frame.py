"""The advisor checks the priors of the centre in the frame the fit reads."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from baymorph import ObservationAdvisor
from baymorph.pipeline.config import resolve_config
from baymorph.pipeline.preparation_steps import TargetGeometry
from baymorph.pipeline.real_fit import (
    _require_prepared_centre_within_priors,
    _target_reference_coordinates,
)

TARGET = (40.0, 40.0)
CUTOUT_SHAPE = (50, 60)
ORIGIN = (12, 21)


def _write_coadd(directory: Path) -> Path:
    """Write a small sky-subtracted coadd with a VST-Tube and SWarp header."""
    y, x = np.indices((81, 81), dtype=float)
    image = 100.0 * np.exp(-0.5 * (((x - 40.0) / 4.0) ** 2 + ((y - 40.0) / 3.0) ** 2))
    image += np.random.default_rng(0).normal(0.0, 2.5, image.shape)

    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRPIX1"] = 41.0
    header["CRPIX2"] = 41.0
    header["CRVAL1"] = 150.0
    header["CRVAL2"] = 2.0
    header["CDELT1"] = -0.21 / 3600.0
    header["CDELT2"] = 0.21 / 3600.0
    header["BUNIT"] = "ADU/s"
    header["EXPTIME"] = 1.0
    header["SOFTNAME"] = "SWarp"
    header["GAIN"] = (34.9, "Maximum equivalent gain (e-/ADU)")
    header["RESAMPT1"] = "LANCZOS3"
    header["SATURATE"] = (26000.0, "Saturation Level (ADU)")
    header["PROCSOFT"] = "VST-tube vers. 1.8.5"
    header["PHOTZP"] = (30.0, "mag = -2.5 log10(ADU) + PHOTZP")
    header["PHOTSYS"] = "AB"
    header["BKGMED"] = (320.0, "BACKMEAN median")

    path = directory / "coadd.fits"
    fits.writeto(path, image, header)

    return path


def _products() -> SimpleNamespace:
    """Return prepared products of a cutout that does not start at (0, 0)."""
    rows, columns = CUTOUT_SHAPE
    xmin, ymin = ORIGIN

    return SimpleNamespace(
        noise=np.full(CUTOUT_SHAPE, 2.5),
        prepared_data=np.zeros(CUTOUT_SHAPE),
        background=-0.4,
        cutout_bounds={
            "xmin": xmin,
            "xmax": xmin + columns,
            "ymin": ymin,
            "ymax": ymin + rows,
        },
        geometry=TargetGeometry(
            x0=TARGET[0] - xmin, y0=TARGET[1] - ymin, q=1.0, theta=0.0
        ),
        target_x=int(TARGET[0] - xmin),
        target_y=int(TARGET[1] - ymin),
        target_segment=np.ones(CUTOUT_SHAPE, dtype=bool),
    )


@pytest.fixture
def advisor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ObservationAdvisor:
    """Return an advisor whose preparation gives the cutout of ``_products``."""
    monkeypatch.setattr(
        ObservationAdvisor,
        "_run_fixed_input_stages",
        lambda self, resolved: (_products(), None),
    )

    return ObservationAdvisor(_write_coadd(tmp_path), target_position=TARGET)


def _propose(advisor: ObservationAdvisor, tmp_path: Path, priors: dict | None):
    """Propose a single-Sersic configuration with a Gaussian PSF."""
    return advisor.propose_config(
        output_path=tmp_path / "coadd.yaml",
        outputs_root=tmp_path / "runs",
        psf_type="gaussian",
        gaussian_fwhm_pixels=2.74,
        model_priors=priors,
    )


def _window(lower_x: float, lower_y: float, side: float = 10.0) -> dict:
    """Return absolute uniform priors of x0 and y0, without relative_to."""
    return {
        "x0": {"type": "uniform", "lower": lower_x, "upper": lower_x + side},
        "y0": {"type": "uniform", "lower": lower_y, "upper": lower_y + side},
    }


def _fit_check(config: dict) -> None:
    """Check the centre of the prepared target as the fit does."""
    resolved = resolve_config(config)
    products = _products()
    references = _target_reference_coordinates(
        target_position=resolved["data"]["target_position"],
        cutout_bounds=products.cutout_bounds,
        observation=None,
    )
    _require_prepared_centre_within_priors(
        resolved, image_products=products, references=references, observation=None
    )


def test_a_window_in_pixels_of_the_cutout_is_accepted_as_the_fit_reads_it(
    advisor: ObservationAdvisor, tmp_path: Path
) -> None:
    # The target sits at (40, 40) of the whole image, (28, 19) of the cutout.
    priors = _window(23.0, 14.0)

    proposal = _propose(advisor, tmp_path, priors)
    written = proposal.config["fit"]["priors"]["single_sersic"]

    assert written["x0"] == priors["x0"]
    assert written["y0"] == priors["y0"]
    assert proposal.provenance["fixed_inputs"]["cutout_origin"] == [12.0, 21.0]
    _fit_check(proposal.config)


def test_a_window_in_pixels_of_the_whole_image_is_refused_as_by_the_fit(
    advisor: ObservationAdvisor, tmp_path: Path
) -> None:
    priors = _window(35.0, 35.0)
    message = (
        r"x0 from 47\.0 to 57\.0 and y0 from 56\.0 to 66\.0, about the target "
        r"position x = 40\.0, y = 40\.0"
    )

    with pytest.raises(ValueError, match=message):
        _propose(advisor, tmp_path, priors)

    accepted = _propose(advisor, tmp_path, _window(23.0, 14.0)).config
    accepted["fit"]["priors"]["single_sersic"].update(priors)

    with pytest.raises(ValueError, match=message):
        _fit_check(accepted)


def test_the_proposed_relative_window_is_still_accepted(
    advisor: ObservationAdvisor, tmp_path: Path
) -> None:
    proposal = _propose(advisor, tmp_path, None)
    written = proposal.config["fit"]["priors"]["single_sersic"]

    assert written["x0"]["relative_to"] == "target_x"
    assert written["y0"]["relative_to"] == "target_y"
    _fit_check(proposal.config)
