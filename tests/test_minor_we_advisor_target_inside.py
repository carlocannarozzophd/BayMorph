"""The observation advisor refuses a pixel target outside the image."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from baymorph.cli import main
from baymorph.pipeline.advisor import ObservationAdvisor


def _image(tmp_path):
    """Write a 40 x 30 image in ADU and return its path."""
    rng = np.random.default_rng(3)
    data = 100.0 + rng.normal(0.0, 3.0, size=(30, 40))
    header = fits.Header()
    header["BUNIT"] = "adu"
    path = tmp_path / "img.fits"
    fits.PrimaryHDU(data.astype(np.float32), header=header).writeto(path)
    return path


@pytest.mark.parametrize(
    "target",
    [(5000.0, -20.0), (39.6, 10.0), (10.0, -0.6), {"x": 10.0, "y": 29.6}],
)
def test_a_pixel_target_outside_the_image_is_refused(tmp_path, target):
    with pytest.raises(ValueError, match="lies outside the image of 40 x 30"):
        ObservationAdvisor(_image(tmp_path), target_position=target, online=False)


@pytest.mark.parametrize(
    "target",
    [(-0.5, -0.5), (39.5, 29.5), {"x": 20.0, "y": 15.0}, "center", None],
)
def test_a_target_inside_the_image_is_accepted(tmp_path, target):
    advisor = ObservationAdvisor(_image(tmp_path), target_position=target, online=False)

    assert advisor.target_position == target


def test_the_advise_command_stops_before_preparing(tmp_path, capsys):
    path = _image(tmp_path)

    code = main(
        [
            "config",
            str(path),
            "--target-x",
            "5000",
            "--target-y",
            "-20",
            "--advise",
            "--offline",
            "--psf",
            "gaussian",
            "--gaussian-fwhm-pixels",
            "3",
            "--outputs-root",
            str(tmp_path / "runs"),
        ]
    )
    captured = capsys.readouterr()

    assert code == 1
    assert "lies outside the image" in captured.err
    assert "Preparing the image" not in captured.out
    assert not (tmp_path / "runs").exists()
