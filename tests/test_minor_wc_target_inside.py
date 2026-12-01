"""A target position in pixels outside the image is refused when it is written.

``make_config_from_fits`` and ``baymorph config --target-x --target-y``
checked only that the coordinates were finite, so a position outside the
image, or a swapped pair on an image that is not square, was written without
a word, and the preparation then took the detected source nearest to it. The
configuration maker now refuses such a position with the size of the image,
by the rule of the working region and of the target stage: the image covers
x from -0.5 to its width minus 0.5, and y likewise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from baymorph.cli import main
from baymorph.pipeline.config_maker import make_config_from_fits

FLUX = {"flux": {"type": "uniform", "lower": 100.0, "upper": 1.0e7}}


@pytest.fixture
def fits_path(tmp_path: Path) -> Path:
    path = tmp_path / "galaxy.fits"
    fits.writeto(path, np.zeros((300, 400)))

    return path


def _make(fits_path: Path, target, **kwargs):
    return make_config_from_fits(
        fits_path,
        target_position=target,
        psf_type="gaussian",
        gaussian_fwhm_pixels=3.0,
        model_priors=FLUX,
        **kwargs,
    )


@pytest.mark.parametrize(
    "target",
    [(5000.0, -20.0), (250.0, 350.0), {"x": -0.51, "y": 10.0}, (10.0, 299.51)],
    ids=["far", "swapped", "left-edge", "top-edge"],
)
def test_a_target_outside_the_image_is_refused(
    fits_path: Path, tmp_path: Path, target
) -> None:
    output = tmp_path / "galaxy.yaml"

    with pytest.raises(ValueError, match="outside the image of 400 x 300 pixels"):
        _make(fits_path, target, output_path=output)

    assert not output.exists()


@pytest.mark.parametrize("target", [(-0.5, -0.5), (399.5, 299.5), (0.0, 0.0)])
def test_a_target_on_the_image_is_written(fits_path: Path, target) -> None:
    config = _make(fits_path, target)

    assert config["data"]["target_position"] == {"x": target[0], "y": target[1]}


def test_the_command_refuses_a_target_outside_the_image(
    fits_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "galaxy.yaml"
    command = [
        "config",
        str(fits_path),
        "--target-x",
        "5000",
        "--target-y",
        "-20",
        "--psf",
        "gaussian",
        "--gaussian-fwhm-pixels",
        "3",
        "--uniform-prior",
        "flux",
        "100",
        "1e7",
        "--output",
        str(output),
    ]

    assert main(command) == 1
    assert "outside the image of 400 x 300 pixels" in capsys.readouterr().err
    assert not output.exists()
