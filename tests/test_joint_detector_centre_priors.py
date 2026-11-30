"""A detector-frame joint fit stops when its centre priors miss the target."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from baymorph.fitting.multi_observation import (
    MultiObservationParameterLayout,
    MultiObservationParameterSpec,
)
from baymorph.fitting.parameters import Parameter
from baymorph.fitting.priors import NormalPrior, UniformPrior
from baymorph.pipeline.multi_observation_fit import (
    _require_detector_centres_within_priors,
)

OBSERVATIONS = ("g", "r")


def _products(xmin: float, ymin: float) -> SimpleNamespace:
    """Return prepared products whose target sits at (150, 150) in the cutout."""
    return SimpleNamespace(
        geometry=None,
        target_x=150.0,
        target_y=150.0,
        cutout_bounds={"xmin": xmin, "ymin": ymin},
    )


def _layout(x_prior, y_prior, *, independent_x=None) -> MultiObservationParameterLayout:
    if independent_x is None:
        x_spec = MultiObservationParameterSpec.shared_parameter(
            Parameter("x0", prior=x_prior)
        )
    else:
        x_spec = MultiObservationParameterSpec.independent(
            "x0",
            {
                name: Parameter("x0", prior=prior)
                for name, prior in independent_x.items()
            },
        )

    return MultiObservationParameterLayout(
        observations=OBSERVATIONS,
        specifications=[
            x_spec,
            MultiObservationParameterSpec.shared_parameter(
                Parameter("y0", prior=y_prior)
            ),
        ],
    )


def test_whole_image_centre_priors_are_refused_with_both_readings():
    layout = _layout(
        UniformPrior(lower=1492.0, upper=1508.0),
        UniformPrior(lower=1992.0, upper=2008.0),
    )
    products = {name: _products(1350.0, 1850.0) for name in OBSERVATIONS}

    with pytest.raises(ValueError) as error:
        _require_detector_centres_within_priors(layout, products)

    message = str(error.value)

    assert "observation 'g': the prior of x0 spans [1492, 1508]" in message
    assert "measured centre is at 150 in cutout pixels" in message
    assert "[2842, 2858] in whole-image pixels" in message
    assert "parameter_frame: sky" in message


def test_cutout_pixel_centre_priors_pass():
    layout = _layout(
        UniformPrior(lower=142.0, upper=158.0),
        UniformPrior(lower=142.0, upper=158.0),
    )
    products = {name: _products(1350.0, 1850.0) for name in OBSERVATIONS}

    _require_detector_centres_within_priors(layout, products)


def test_each_observation_is_checked_against_its_own_prior():
    layout = _layout(
        None,
        UniformPrior(lower=142.0, upper=158.0),
        independent_x={
            "g": UniformPrior(lower=142.0, upper=158.0),
            "r": UniformPrior(lower=1492.0, upper=1508.0),
        },
    )
    products = {name: _products(1350.0, 1850.0) for name in OBSERVATIONS}

    with pytest.raises(ValueError, match="observation 'r': the prior of x0") as error:
        _require_detector_centres_within_priors(layout, products)

    assert "observation 'g'" not in str(error.value)


def test_a_prior_without_bounds_is_not_checked():
    layout = _layout(
        NormalPrior(mean=1500.0, sigma=3.0),
        NormalPrior(mean=2000.0, sigma=3.0),
    )
    products = {name: _products(1350.0, 1850.0) for name in OBSERVATIONS}

    _require_detector_centres_within_priors(layout, products)
