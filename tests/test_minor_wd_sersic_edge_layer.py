"""The semi-analytic Sersic pixel integral with the centre beside an edge."""

from __future__ import annotations

import warnings
from math import erf, sqrt

import numpy as np
import pytest
from scipy.integrate import IntegrationWarning

from baymorph.models import SersicModel
from baymorph.rendering import sersic_hybrid
from baymorph.rendering.sersic_hybrid import (
    _semianalytic_pixel_integral,
    render_sersic_hybrid,
)


def _exact_pixel(model: SersicModel, pixel_x: float, pixel_y: float) -> float:
    """Return the pixel integral of an n = 0.5 profile with theta 0 or pi/2.

    The profile is then a Gaussian separable along the pixel axes, so the
    integral is a product of two differences of error functions.
    """
    major = model.re / sqrt(2.0 * model.bn)
    minor = model.q * major
    along_x, along_y = (major, minor) if model.theta == 0.0 else (minor, major)

    def fraction(centre: float, low: float, high: float, scale: float) -> float:
        return 0.5 * (
            erf((high - centre) / (sqrt(2.0) * scale))
            - erf((low - centre) / (sqrt(2.0) * scale))
        )

    return (
        model.flux
        * fraction(model.x0, pixel_x - 0.5, pixel_x + 0.5, along_x)
        * fraction(model.y0, pixel_y - 0.5, pixel_y + 0.5, along_y)
    )


@pytest.mark.parametrize("theta", [0.0, np.pi / 2.0])
@pytest.mark.parametrize(
    ("x0", "y0"),
    [
        (10.5 + 1.0e-6, 10.0),
        (10.5 - 1.0e-6, 10.0),
        (10.5 + 3.0e-6, 10.0),
        (10.5 + 1.0e-8, 10.0),
        (10.5 + 1.0e-11, 10.0),
        (10.5 + 2.0e-5, 10.3),
        (10.5 + 1.0e-6, 10.5 - 2.0e-6),
    ],
)
def test_a_centre_beside_a_pixel_edge_gives_the_exact_integral(
    theta: float, x0: float, y0: float
) -> None:
    # The centre lies just beside the edge x = 10.5 of pixels 10 and 11, and
    # in the last case also beside the edge y = 10.5.
    model = SersicModel(flux=1.0, re=1.0, n=0.5, q=0.4, theta=theta, x0=x0, y0=y0)

    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)

        for pixel_x in (10.0, 11.0):
            for pixel_y in (10.0, 11.0):
                value = _semianalytic_pixel_integral(
                    model, pixel_x=pixel_x, pixel_y=pixel_y
                )
                exact = _exact_pixel(model, pixel_x, pixel_y)

                assert value == pytest.approx(exact, rel=1.0e-12, abs=1.0e-15)


def test_a_centre_on_an_edge_line_or_away_from_it_is_not_graded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    on_edge = SersicModel(flux=100.0, re=4.0, n=2.0, q=0.7, theta=0.3, x0=20.5, y0=20.5)
    generic = SersicModel(
        flux=100.0, re=4.0, n=2.0, q=0.7, theta=0.3, x0=20.31, y0=20.17
    )
    graded = (
        render_sersic_hybrid(on_edge, (41, 41)),
        render_sersic_hybrid(generic, (41, 41)),
    )
    monkeypatch.setattr(sersic_hybrid, "_EDGE_LINE_LAYER_DISTANCE", 0.0)
    plain = (
        render_sersic_hybrid(on_edge, (41, 41)),
        render_sersic_hybrid(generic, (41, 41)),
    )

    np.testing.assert_array_equal(graded[0], plain[0])
    np.testing.assert_array_equal(graded[1], plain[1])
