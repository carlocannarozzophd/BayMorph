"""A target on the sky covers the extent of a target in pixels.

A target in pixels is accepted from -0.5 to the width minus 0.5, and from
-0.5 to the height minus 0.5, since the centre of the first pixel is (0, 0).
A target on the sky was accepted only from 0 to the width minus 1, so the
position on the sky of a point on the outer half of an edge pixel was
refused, while the same point given in pixels was written. Both now cover
the same extent, through the conversion of a position on the sky and
through the configuration maker.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

import baymorph.pipeline.opening as opening
from baymorph.pipeline.config_maker import make_config_from_fits
from baymorph.pipeline.opening import SkyPosition, read_observation_metadata

WIDTH, HEIGHT = 400, 300
SIZE = f"outside the image of {WIDTH} x {HEIGHT} pixels"

INSIDE = [(-0.4, 150.0), (WIDTH - 0.6, 150.0), (200.0, -0.4), (200.0, HEIGHT - 0.6)]
OUTSIDE = [(-0.6, 150.0), (WIDTH - 0.4, 150.0), (200.0, -0.6), (200.0, HEIGHT - 0.4)]
EDGES = ["left", "right", "bottom", "top"]

OPTIONS = {
    "psf_type": "gaussian",
    "gaussian_fwhm_pixels": 3.0,
    "model_priors": {"flux": {"type": "uniform", "lower": 100.0, "upper": 1.0e7}},
}


@pytest.fixture(autouse=True)
def _fresh_openings():
    """Start and end every test without observations kept for reuse."""
    opening.forget_opened_observations()
    yield
    opening.forget_opened_observations()


@pytest.fixture
def image(tmp_path: Path) -> Path:
    """A blank 400 x 300 image with a tangent-plane WCS of 0.1 arcsec per pixel."""
    header = fits.Header()

    for key, value in (
        ("CTYPE1", "RA---TAN"),
        ("CTYPE2", "DEC--TAN"),
        ("CRPIX1", 200.0),
        ("CRPIX2", 150.0),
        ("CRVAL1", 150.0),
        ("CRVAL2", 2.0),
        ("CD1_1", -0.1 / 3600.0),
        ("CD1_2", 0.0),
        ("CD2_1", 0.0),
        ("CD2_2", 0.1 / 3600.0),
    ):
        header[key] = value

    path = tmp_path / "image.fits"
    fits.writeto(path, np.zeros((HEIGHT, WIDTH)), header=header)

    return path


def _sky(path: Path, x: float, y: float) -> dict[str, float]:
    """Return the ICRS position of a point of the image, through its WCS."""
    position = WCS(fits.getheader(path)).pixel_to_world(x, y).icrs

    return {"ra": float(position.ra.deg), "dec": float(position.dec.deg)}


@pytest.mark.parametrize(("x", "y"), INSIDE, ids=EDGES)
def test_a_sky_target_on_the_outer_half_of_an_edge_pixel_is_accepted(
    image: Path, x: float, y: float
) -> None:
    sky = _sky(image, x, y)

    found = SkyPosition.of(sky).pixel(read_observation_metadata(image))

    assert found == pytest.approx((x, y), abs=1e-6)

    config = make_config_from_fits(image, target_position=sky, **OPTIONS)

    assert config["data"]["target_position"] == pytest.approx({"x": x, "y": y})


@pytest.mark.parametrize(("x", "y"), OUTSIDE, ids=EDGES)
def test_a_sky_target_beyond_an_edge_pixel_is_refused(
    image: Path, x: float, y: float
) -> None:
    sky = _sky(image, x, y)

    with pytest.raises(ValueError, match=SIZE):
        SkyPosition.of(sky).pixel(read_observation_metadata(image))

    with pytest.raises(ValueError, match=SIZE):
        make_config_from_fits(image, target_position=sky, **OPTIONS)


@pytest.mark.parametrize(("x", "y"), INSIDE, ids=EDGES)
def test_the_same_point_in_pixels_is_accepted(image: Path, x: float, y: float) -> None:
    config = make_config_from_fits(image, target_position=(x, y), **OPTIONS)

    assert config["data"]["target_position"] == {"x": x, "y": y}


@pytest.mark.parametrize(("x", "y"), OUTSIDE, ids=EDGES)
def test_the_same_point_in_pixels_is_refused(image: Path, x: float, y: float) -> None:
    with pytest.raises(ValueError, match=SIZE):
        make_config_from_fits(image, target_position=(x, y), **OPTIONS)


def test_a_target_set_in_pixels_on_the_advisor_takes_the_same_extent(tmp_path):
    """The advisor and the target selector accept the outer half of edge pixels."""
    from baymorph.pipeline.advisor import ObservationAdvisor
    from baymorph.plotting.target_selector import TargetSelector

    fits_path = tmp_path / "observation.fits"
    fits.writeto(fits_path, np.ones((10, 12)))
    advisor = ObservationAdvisor(fits_path)

    assert advisor.set_target_position(-0.5, 9.5) == (-0.5, 9.5)
    assert advisor.set_target_position(11.5, -0.5) == (11.5, -0.5)

    with pytest.raises(ValueError, match="lies outside the image"):
        advisor.set_target_position(11.6, 5.0)

    selector = TargetSelector(np.ones((10, 12)))
    assert selector.set_candidate(-0.5, 9.5) == (-0.5, 9.5)

    with pytest.raises(ValueError, match="inside the image"):
        selector.set_candidate(5.0, 9.6)
