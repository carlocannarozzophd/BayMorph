"""Adaptive integration flags a value that reached max_depth unconverged."""

from __future__ import annotations

import warnings

import pytest

from baymorph.models.sersic import SersicModel
from baymorph.rendering import IntegrationCell, integrate_adaptively


def _unit_cell() -> IntegrationCell:
    return IntegrationCell(xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)


def test_a_cell_stopped_by_the_depth_limit_is_flagged() -> None:
    def integrate(candidate: IntegrationCell) -> float:
        return candidate.area * (1.0 + 0.5 ** (candidate.level + 1))

    with pytest.warns(RuntimeWarning, match="max_depth=2"):
        result = integrate_adaptively(
            _unit_cell(), integrate, rtol=0.0, atol=0.0, max_depth=2
        )

    assert not result.converged
    assert result.unconverged_cells == 16
    assert result.accepted_cells == 16


def test_a_converged_integral_is_not_flagged() -> None:
    def integrate(candidate: IntegrationCell) -> float:
        return 2.0 * candidate.area

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = integrate_adaptively(
            _unit_cell(), integrate, rtol=1e-12, atol=0.0, max_depth=4
        )

    assert result.converged
    assert result.unconverged_cells == 0
    assert result.value == pytest.approx(2.0, rel=1e-15)


def test_the_sersic_adaptive_renderer_warns_on_an_unconverged_cusp() -> None:
    model = SersicModel(flux=1.0, re=2.0, n=6.0, q=0.8, theta=0.3, x0=3.2, y0=3.4)

    # By default the renderer raises; the opt-out keeps the image and warns.
    with pytest.warns(RuntimeWarning, match="not converged"):
        model.render((7, 7), renderer="adaptive", allow_unconverged=True)


def test_a_smooth_sersic_renders_adaptively_without_warning() -> None:
    model = SersicModel(flux=1.0, re=5.0, n=1.0, q=0.8, theta=0.3, x0=3.2, y0=3.4)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        image = model.render((7, 7), renderer="adaptive")

    assert image.shape == (7, 7)
