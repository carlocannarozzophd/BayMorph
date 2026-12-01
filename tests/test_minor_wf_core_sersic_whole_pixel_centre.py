"""A core-Sérsic cusp on a pixel centre renders as at any neighbouring centre."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.models.core_sersic import CoreSersicComponent
from baymorph.observation.convolved import ConvolvedModel

CUSP = dict(flux=1000.0, re=5.0, n=3.0, rb=1.0, gamma=0.9, alpha=2.0, q=0.8)


def _component(**changes):
    parameters = dict(CUSP, theta=0.3, x0=40.0, y0=40.0)
    parameters.update(changes)

    return CoreSersicComponent(**parameters)


def test_a_whole_pixel_centre_adds_no_flux(subpixel_gaussian_psf):
    """Under an effective PSF the centre at 40.0 differed by 2e-4 of the peak."""
    whole = ConvolvedModel(_component(), subpixel_gaussian_psf).render((81, 81))
    near = ConvolvedModel(
        _component(x0=40.000001),
        subpixel_gaussian_psf,
    ).render((81, 81))

    assert np.max(np.abs(whole - near)) <= 2.0e-6 * near.max()
    assert whole.sum() == pytest.approx(near.sum(), rel=1.0e-7)


def test_only_the_point_sample_on_a_cusp_centre_is_floored():
    from baymorph.models.core_sersic import POINT_SAMPLE_RADIUS_FLOOR

    component = _component()
    origin = (30.0, 28.0)
    image = component.render((21, 25), renderer="point", origin=origin)
    x = np.arange(25, dtype=float) + origin[1]
    y = np.arange(21, dtype=float) + origin[0]
    samples = component.intensity(x[None, :], y[:, None])
    centre = (10, 12)
    off_centre = np.ones(image.shape, dtype=bool)
    off_centre[centre] = False

    assert image[centre] == component.surface_brightness(POINT_SAMPLE_RADIUS_FLOOR)
    assert np.array_equal(image[off_centre], samples[off_centre])


@pytest.mark.parametrize(
    "changes",
    [dict(x0=40.3), dict(y0=39.6), dict(gamma=0.0)],
)
def test_other_point_samples_are_the_profile(changes):
    """Off the centre, or without a cusp, every sample is the profile."""
    component = _component(**changes)
    image = component.render((21, 25), renderer="point", origin=(30.0, 30.0))
    x = np.arange(25, dtype=float) + 30.0
    y = np.arange(21, dtype=float) + 30.0

    assert np.array_equal(image, component.intensity(x[None, :], y[:, None]))


@pytest.mark.parametrize("offset", [1.0e-13, 1.0e-9, 1.0e-7, 1.0e-5])
def test_a_centre_next_to_a_pixel_centre_adds_no_flux(subpixel_gaussian_psf, offset):
    """Within 1e-7 px of a pixel centre the cusp used to add up to 0.1 percent."""
    reference = ConvolvedModel(
        _component(x0=40.0 + 1.0e-3),
        subpixel_gaussian_psf,
    ).render((81, 81))
    shifted = ConvolvedModel(
        _component(x0=40.0 + offset),
        subpixel_gaussian_psf,
    ).render((81, 81))

    assert shifted.sum() == pytest.approx(reference.sum(), rel=1.0e-6)
    assert np.max(np.abs(shifted - reference)) <= 1.0e-3 * reference.max()
