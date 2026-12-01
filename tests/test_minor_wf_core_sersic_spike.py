"""A core-Sérsic profile collapsed to a spike keeps its flux or fails closed."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.models.core_sersic import SPIKE_CORE_SCALE, CoreSersicComponent

GEOMETRY = dict(flux=1.0, theta=-0.507, x0=30.889, y0=29.013)

SPIKES = [
    dict(re=1.015, n=0.505, rb=18.158, gamma=0.286, alpha=0.557, q=0.438),
    dict(re=1.324, n=0.512, rb=17.354, gamma=0.861, alpha=0.512, q=0.635),
    dict(re=1.0, n=0.5, rb=20.0, gamma=0.0, alpha=0.5, q=0.438),
    dict(re=1.0, n=0.5, rb=20.0, gamma=0.5, alpha=0.5, q=0.438),
    dict(re=1.0, n=0.5, rb=20.0, gamma=0.9, alpha=0.5, q=0.438),
]


def _component(**parameters):
    return CoreSersicComponent(**GEOMETRY, **parameters)


@pytest.mark.parametrize("parameters", SPIKES)
def test_a_spike_below_the_validated_core_scale_is_detected(parameters):
    """The spikes lay in the default priors while ``n`` started at 0.5.

    Their core scale is now below the validated domain of ``core_sersic``,
    which a configuration refuses; the renderer still detects them.
    """
    component = _component(**parameters)

    assert component.core_scale < min(component.rb, SPIKE_CORE_SCALE)


@pytest.mark.parametrize("parameters", SPIKES)
def test_a_spike_never_loses_its_light_silently(parameters):
    """The hybrid rule returns the whole flux or raises."""
    component = _component(**parameters)

    try:
        image = component.render((61, 61))
    except ValueError as error:
        assert "did not converge" in str(error)
    else:
        assert image.sum() == pytest.approx(component.flux, rel=1.0e-6)


@pytest.mark.parametrize("parameters", [SPIKES[0], SPIKES[2]])
def test_a_spike_with_a_shallow_cusp_keeps_its_flux(parameters):
    """Rendered as an empty image before the cells about the centre split."""
    component = _component(**parameters)
    image = component.render((61, 61))

    assert image.sum() == pytest.approx(component.flux, rel=1.0e-8)
    assert image[29, 31] == pytest.approx(component.flux, rel=1.0e-8)


@pytest.mark.parametrize(
    "parameters",
    [
        dict(re=6.0, n=4.0, rb=2.0, gamma=0.3, alpha=2.0, q=0.8),
        dict(re=1.0, n=6.0, rb=0.5, gamma=0.9, alpha=0.5, q=0.4),
        dict(re=120.0, n=0.5, rb=20.0, gamma=0.9, alpha=0.5, q=1.0),
        dict(re=1.0, n=6.0, rb=1.0e-6, gamma=0.3, alpha=2.0, q=0.8),
    ],
)
def test_an_ordinary_profile_declares_no_cells(parameters):
    """Outside a spike the cell rules see no change at all."""
    component = _component(**parameters)
    x = np.linspace(28.0, 33.0, 11)

    for half in (0.25, 1.0e-3, 1.0e-9):
        assert component.edge_cells(x, x, half) is None
