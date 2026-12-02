"""The core scale of core_sersic stays at least 2e-2 px over the whole prior.

A break radius above ``re`` with a low index and a soft transition gathers
the light of the core into a spike far below a pixel. Configuration
validation refuses a prior box of ``re``, ``n``, ``rb`` and ``alpha`` that
reaches a core scale below ``MINIMUM_CORE_SCALE``, and the default lower
bound of ``n`` is 1.5.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from baymorph.models.core_sersic import (
    SPIKE_CORE_SCALE,
    CoreSersicComponent,
    core_scale_radius,
)
from baymorph.models.validated_domains import (
    CORE_SCALE_GRID_POINTS,
    MINIMUM_CORE_SCALE,
    minimum_core_scale,
)
from baymorph.pipeline.config import DEFAULT_CONFIG, validate_fit_priors

OLD_DEFAULT_BOX = {
    "re": (1.0, 120.0),
    "n": (0.5, 6.0),
    "rb": (0.5, 20.0),
    "alpha": (0.5, 2.0),
}


def _config(**priors) -> dict:
    """Return a core_sersic configuration with the default priors and a flux."""
    model_priors = copy.deepcopy(DEFAULT_CONFIG["fit"]["priors"]["core_sersic"])
    model_priors["flux"] = {"type": "uniform", "lower": 1.0, "upper": 1.0e5}
    model_priors.update(priors)

    return {"fit": {"models": ["core_sersic"], "priors": {"core_sersic": model_priors}}}


def _uniform(lower: float, upper: float) -> dict:
    return {"type": "uniform", "lower": lower, "upper": upper}


@pytest.mark.parametrize(
    ("re", "n", "rb", "alpha"),
    [
        (1.0, 0.5, 20.0, 0.5),
        (1.0, 1.5, 20.0, 0.5),
        (120.0, 6.0, 0.5, 2.0),
        (8.0, 4.0, 2.0, 2.0),
        (1.015, 0.505, 18.158, 0.557),
        (1.0, 6.0, 1.0e-6, 2.0),
    ],
)
def test_the_function_is_the_core_scale_of_the_component(re, n, rb, alpha):
    component = CoreSersicComponent(
        flux=1.0,
        re=re,
        n=n,
        rb=rb,
        gamma=0.3,
        alpha=alpha,
        q=0.7,
        theta=0.1,
        x0=0.0,
        y0=0.0,
    )
    value = core_scale_radius(re, n, rb, alpha)
    vector = core_scale_radius(np.array([re, re]), n, np.array([rb, rb]), alpha)

    assert float(value) == component.core_scale
    assert np.array_equal(vector, np.full(2, component.core_scale))


def test_the_domain_lies_above_the_scale_of_the_renderer():
    assert MINIMUM_CORE_SCALE == 2.0e-2
    assert MINIMUM_CORE_SCALE > SPIKE_CORE_SCALE
    assert CORE_SCALE_GRID_POINTS >= 9


def test_the_old_default_box_is_refused_at_its_smallest_core_scale():
    scale, point = minimum_core_scale(OLD_DEFAULT_BOX)

    assert scale == pytest.approx(1.622e-5, rel=1e-3)
    assert point == {"re": 1.0, "n": 0.5, "rb": 20.0, "alpha": 0.5}

    with pytest.raises(ValueError) as error:
        validate_fit_priors(_config(n=_uniform(0.5, 6.0)))

    message = str(error.value)

    assert "core scale of 1.6e-05 px" in message
    assert "re = 1, n = 0.5, rb = 20, alpha = 0.5" in message
    assert "below 0.02 px" in message
    assert "is validated" in message
    assert "lower bound of n, alpha or re, or lower the upper bound of rb" in (
        message
    )


def test_the_new_default_box_passes_with_its_smallest_core_scale():
    assert DEFAULT_CONFIG["fit"]["priors"]["core_sersic"]["n"] == _uniform(1.5, 6.0)

    scale, point = minimum_core_scale({**OLD_DEFAULT_BOX, "n": (1.5, 6.0)})

    assert scale == pytest.approx(0.02862, rel=1e-3)
    assert point == {"re": 1.0, "n": 1.5, "rb": 20.0, "alpha": 0.5}

    validate_fit_priors(_config())


@pytest.mark.parametrize(
    ("changes", "passes"),
    [
        ({"n": _uniform(1.0, 6.0)}, False),
        ({"rb": _uniform(0.5, 2.0)}, False),
        ({"rb": _uniform(0.5, 1.5)}, True),
        ({"re": _uniform(5.0, 120.0)}, False),
        ({"re": _uniform(10.0, 120.0)}, True),
        ({"alpha": _uniform(1.0, 2.0)}, True),
    ],
)
def test_each_bound_that_the_message_names_moves_the_core_scale(changes, passes):
    """One change from the old default box.

    Smallest core scales: 4.4e-3, 1.3e-2, 2.6e-2, 9.5e-3, 0.12 and 3.6e-2 px.
    """
    config = _config(**{"n": _uniform(0.5, 6.0), **changes})

    if passes:
        validate_fit_priors(config)
    else:
        with pytest.raises(ValueError, match="core scale of"):
            validate_fit_priors(config)


def test_an_unbounded_index_prior_is_refused():
    with pytest.raises(ValueError, match="fit.priors.core_sersic.n"):
        validate_fit_priors(_config(n={"type": "normal", "mean": 4.0, "sigma": 1.0}))


def test_a_support_that_is_not_positive_cannot_be_checked():
    with pytest.raises(ValueError, match="cannot be checked"):
        validate_fit_priors(_config(n=_uniform(-1.0, 6.0)))

    for support in ((-math.inf, 6.0), (1.5, math.inf), (0.0, 6.0), (6.0, 1.5)):
        with pytest.raises(ValueError, match="cannot be checked"):
            minimum_core_scale({**OLD_DEFAULT_BOX, "n": support})
