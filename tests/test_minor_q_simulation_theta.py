"""The simulation truth records the position angle on [-pi/2, pi/2)."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.simulation.observation import (
    _reduced_position_angle,
    make_observation_from_config,
)


def _config(theta_deg: float) -> dict:
    return {
        "simulation": {
            "shape": [41, 41],
            "sky": 0.0,
            "psf_fwhm": 2.0,
            "poisson_noise": False,
            "read_noise_sigma": None,
            "seed": 3,
            "truth": {
                "flux": 1000.0,
                "re": 5.0,
                "n": 1.5,
                "q": 0.6,
                "theta_deg": theta_deg,
                "x0": 20.0,
                "y0": 20.0,
            },
        }
    }


@pytest.mark.parametrize("theta_deg, reduced_deg", [(120.0, -60.0), (270.0, -90.0)])
def test_an_angle_outside_the_interval_is_recorded_reduced(
    theta_deg: float, reduced_deg: float
) -> None:
    given = make_observation_from_config(_config(theta_deg))
    reduced = make_observation_from_config(_config(reduced_deg))

    assert given.truth["theta"] == pytest.approx(np.deg2rad(reduced_deg), rel=1e-12)
    np.testing.assert_allclose(given.image, reduced.image, rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("theta_deg", [-90.0, -45.0, 0.0, 25.0, 89.9])
def test_an_angle_inside_the_interval_is_unchanged(theta_deg: float) -> None:
    observation = make_observation_from_config(_config(theta_deg))

    assert observation.truth["theta"] == np.deg2rad(theta_deg)


def test_the_reduction_lands_on_the_half_open_interval() -> None:
    angles = np.concatenate(
        [
            np.linspace(-4.0 * np.pi, 4.0 * np.pi, 2001),
            np.pi / 2.0 + np.arange(-3, 4) * np.pi,
            [np.nextafter(-np.pi / 2.0, -np.inf), np.nextafter(np.pi / 2.0, 0.0)],
        ]
    )

    for angle in angles:
        reduced = _reduced_position_angle(angle)

        assert -np.pi / 2.0 <= reduced < np.pi / 2.0
        assert np.cos(2.0 * reduced) == pytest.approx(np.cos(2.0 * angle), abs=1e-12)
        assert np.sin(2.0 * reduced) == pytest.approx(np.sin(2.0 * angle), abs=1e-12)


def test_a_non_finite_angle_is_refused() -> None:
    with pytest.raises(ValueError, match="finite"):
        _reduced_position_angle(np.nan)
