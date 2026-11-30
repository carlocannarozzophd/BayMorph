"""The sky plateau does not depend on the unit of the image."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.core.sky import compute_elliptical_radial_profile, detect_profile_plateau

SIZE = 301
CENTRE = 150.0


def _plateau_radius(image: np.ndarray) -> float:
    """Plateau radius with the parameters of the production preparation."""
    profile = compute_elliptical_radial_profile(
        image,
        x0=CENTRE,
        y0=CENTRE,
        q=1.0,
        theta=0.0,
        statistic="median",
        min_pixels=1,
    )
    plateau = detect_profile_plateau(
        profile,
        min_radius=0.0,
        window_size=5,
        sigma_threshold=1.0,
        outer_fraction=0.25,
        min_coverage=0.5,
    )

    return plateau.radius


@pytest.mark.parametrize("unit", [1.0e-20, 1.0e-30, 1.0e10])
def test_the_plateau_radius_is_invariant_under_the_unit_of_the_image(
    unit: float,
) -> None:
    """An exponential disc on unit noise has the same plateau in any unit."""
    yy, xx = np.mgrid[:SIZE, :SIZE]
    disc = 100.0 * np.exp(-np.hypot(xx - CENTRE, yy - CENTRE) / 15.0)
    image = disc + np.random.default_rng(3).normal(0.0, 1.0, disc.shape)

    reference = _plateau_radius(image)

    # Before the fix an absolute floor of 2.2e-15 made the plateau start at
    # radius 0 for every unit below about 1e-16.
    assert reference > 50.0
    assert _plateau_radius(image * unit) == reference


def test_a_profile_without_scatter_still_has_a_plateau() -> None:
    """The relative floor keeps a noiseless flat outskirt a plateau."""
    yy, xx = np.mgrid[:SIZE, :SIZE]
    radius = np.hypot(xx - CENTRE, yy - CENTRE)
    image = 1.0e-18 * np.where(radius < 40.0, 50.0 - radius, 10.0)

    assert _plateau_radius(image) >= 40.0
