"""Every model declares the periods of its angles, and they leave its image unchanged.

The position angles of the morphology families and the phase of the spiral
arms are declared in the model definition, with no geometry contract. A
declared period is checked against the production renderer: the image at
``value + period`` is the image at ``value``, under an empirical and under
a Gaussian PSF, while half a period changes it.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from baymorph.fitting.model_factories import resolve_model_factory
from baymorph.models import get_model, registered_models
from baymorph.models.definition import ModelDefinition
from baymorph.models.geometry import (
    EllipticalStructureGeometry,
    ModelGeometry,
    parameter_periods,
)
from baymorph.pipeline.config import DEFAULT_CONFIG
from baymorph.pipeline.real_fit import _build_parameter_set, _resolved_boundary_priors
from baymorph.results.prior_boundaries import audit_posterior_prior_boundaries
from baymorph.results.samples import PosteriorSamples
from baymorph.simulation.psf import GaussianPSF

PI = math.pi

EXPECTED_PERIODS = {
    "single_sersic": {"theta": PI},
    "double_sersic": {"theta_bulge": PI, "theta_disk": PI},
    "sersic_point_source": {"theta": PI},
    "bulge_disk": {"theta_bulge": PI, "theta_disk": PI},
    "boxy_sersic": {"theta": PI},
    "core_sersic": {"theta": PI},
    "bulge_broken_disk": {"theta_bulge": PI, "theta_disk": PI},
    "bulge_disk_bar": {"theta_bulge": PI, "theta_disk": PI, "theta_bar": PI},
    "bulge_disk_ring": {"theta_bulge": PI, "theta_disk": PI, "theta_ring": PI},
    "bulge_disk_spiral": {"theta_bulge": PI, "theta_disk": PI, "phase_spiral": PI},
}

FAMILIES = (
    "boxy_sersic",
    "core_sersic",
    "bulge_broken_disk",
    "bulge_disk_bar",
    "bulge_disk_ring",
    "bulge_disk_spiral",
)

SHAPE = (33, 33)
CENTRE = {"x0": 16.3, "y0": 15.6}
_BULGE = {
    "flux_bulge": 2000.0,
    "re_bulge": 3.0,
    "n_bulge": 3.0,
    "q_bulge": 0.5,
    "theta_bulge": 0.4,
}
_DISK = {"flux_disk": 5000.0, "re_disk": 10.0, "q_disk": 0.5, "theta_disk": -0.9}

# Axis ratios below 1 and a boxy c0 away from 0, so that no angle has a
# shorter period than the declared one.
PARAMETERS = {
    "single_sersic": {"flux": 3000.0, "re": 5.0, "n": 2.0, "q": 0.5, "theta": 0.3},
    "double_sersic": {**_BULGE, **_DISK, "n_disk": 1.0},
    "sersic_point_source": {
        "flux_sersic": 3000.0,
        "re": 5.0,
        "n": 2.0,
        "q": 0.5,
        "theta": 0.3,
        "flux_point_source": 500.0,
    },
    "bulge_disk": {**_BULGE, **_DISK},
    "boxy_sersic": {
        "flux": 3000.0,
        "re": 5.0,
        "n": 2.0,
        "q": 0.5,
        "c0": 0.6,
        "theta": 0.3,
    },
    "core_sersic": {
        "flux": 3000.0,
        "re": 8.0,
        "n": 4.0,
        "rb": 2.0,
        "gamma": 0.2,
        "alpha": 2.0,
        "q": 0.5,
        "theta": 0.3,
    },
    "bulge_broken_disk": {
        **_BULGE,
        "flux_disk": 5000.0,
        "h_in_disk": 6.0,
        "h_out_disk": 3.0,
        "rb_disk": 10.0,
        "wb_disk": 1.0,
        "q_disk": 0.5,
        "theta_disk": -0.9,
    },
    "bulge_disk_bar": {
        **_BULGE,
        **_DISK,
        "flux_bar": 1000.0,
        "a_bar": 8.0,
        "alpha_bar": 2.0,
        "c0_bar": 0.5,
        "q_bar": 0.3,
        "theta_bar": 1.1,
    },
    "bulge_disk_ring": {
        **_BULGE,
        **_DISK,
        "flux_ring": 1000.0,
        "r_ring": 8.0,
        "sigma_ring": 2.0,
        "q_ring": 0.6,
        "theta_ring": 1.1,
    },
    "bulge_disk_spiral": {
        **_BULGE,
        "flux_disk": 5000.0,
        "re_disk": 12.0,
        "q_disk": 0.5,
        "theta_disk": -0.9,
        "amplitude_spiral": 0.6,
        "winding_spiral": 2.0,
        "phase_spiral": 0.7,
        "r_in_spiral": 3.0,
    },
}

PERIODIC_PARAMETERS = [
    (model_name, parameter)
    for model_name, periods in EXPECTED_PERIODS.items()
    for parameter in periods
]


def _default_priors(model_name: str) -> dict:
    """Return the default priors of a model with a declared prior per flux."""
    priors = copy.deepcopy(DEFAULT_CONFIG["fit"]["priors"][model_name])

    for name in get_model(model_name).parameter_names:
        if name.startswith("flux"):
            priors[name] = {"type": "uniform", "lower": 1.0, "upper": 1.0e5}

    return priors


def test_every_model_declares_the_periods_of_its_angles():
    assert set(EXPECTED_PERIODS) == set(registered_models())

    for model_name, expected in EXPECTED_PERIODS.items():
        assert parameter_periods(model_name) == expected, model_name


@pytest.mark.parametrize("model_name", FAMILIES)
def test_the_families_declare_periods_without_a_geometry_contract(model_name):
    definition = get_model(model_name)

    assert definition.geometry is None
    assert definition.periods == EXPECTED_PERIODS[model_name]
    assert "winding_spiral" not in parameter_periods(model_name)


def _definition(**periods) -> ModelDefinition:
    names = ["flux", "re", "q", "theta", "phase", "x0", "y0"]

    return ModelDefinition(
        name="test_periods",
        parameter_names=names,
        parameter_labels=names,
        factory_name="SingleSersicModelFactory",
        geometry=ModelGeometry(
            centre_x="x0",
            centre_y="y0",
            elliptical_structures=(
                EllipticalStructureGeometry(
                    radius="re", axis_ratio="q", position_angle="theta"
                ),
            ),
        ),
        periods=periods,
    )


def test_a_definition_refuses_an_invalid_period():
    assert _definition().periods == {}
    assert _definition(phase=1.0, theta=PI).periods == {"phase": 1.0, "theta": PI}

    with pytest.raises(ValueError, match="not one of its parameters"):
        _definition(winding=PI)

    for period in (0.0, -PI, math.inf, math.nan, True):
        with pytest.raises(ValueError, match="finite and positive"):
            _definition(phase=period)

    with pytest.raises(ValueError, match="geometry contract"):
        _definition(theta=2.0 * PI)


@pytest.mark.parametrize("psf_kind", ["empirical", "gaussian"])
@pytest.mark.parametrize(("model_name", "parameter"), PERIODIC_PARAMETERS)
def test_a_declared_period_leaves_the_image_unchanged(
    model_name, parameter, psf_kind, subpixel_gaussian_psf
):
    psf = subpixel_gaussian_psf if psf_kind == "empirical" else GaussianPSF(2.5)
    period = parameter_periods(model_name)[parameter]
    values = PARAMETERS[model_name]
    make = resolve_model_factory(model_name)

    def render(shift: float) -> np.ndarray:
        shifted = {**values, parameter: values[parameter] + shift}

        return make(**shifted, **CENTRE, psf=psf).render(SHAPE)

    base = render(0.0)
    peak = float(np.max(np.abs(base)))

    assert np.max(np.abs(render(period) - base)) <= 1.0e-12 * peak
    # Half a period moves the image by 4.6 to 25 percent of its peak here.
    assert np.max(np.abs(render(0.5 * period) - base)) >= 1.0e-2 * peak


@pytest.mark.parametrize("model_name", sorted(EXPECTED_PERIODS))
def test_the_default_angle_priors_are_cyclic_in_the_fast_mode(model_name):
    _, parameters = _build_parameter_set(
        model_name,
        prior_cfg={model_name: _default_priors(model_name)},
        background_cfg=copy.deepcopy(DEFAULT_CONFIG["fit"]["background"]),
        references={"target_x": 0.0, "target_y": 0.0},
    )
    cyclic = {parameters.names[index] for index in parameters.cyclic_coordinates}

    assert cyclic == set(EXPECTED_PERIODS[model_name])


@pytest.mark.parametrize("model_name", sorted(EXPECTED_PERIODS))
def test_the_boundary_audit_skips_a_default_angle_prior(model_name):
    priors = _resolved_boundary_priors(
        model_name=model_name,
        prior_cfg={model_name: _default_priors(model_name)},
        background_cfg=copy.deepcopy(DEFAULT_CONFIG["fit"]["background"]),
        references={"target_x": 0.0, "target_y": 0.0},
    )
    angles = sorted(EXPECTED_PERIODS[model_name])
    _, parameters = _build_parameter_set(
        model_name,
        prior_cfg={model_name: _default_priors(model_name)},
        background_cfg=copy.deepcopy(DEFAULT_CONFIG["fit"]["background"]),
        references={"target_x": 0.0, "target_y": 0.0},
    )
    bounds = {
        parameter.name: (parameter.prior.lower, parameter.prior.upper)
        for parameter in parameters.parameters
        if parameter.name in angles
    }
    # A posterior about the cut of the period: half of it at each end.
    rng = np.random.default_rng(7)
    offsets = 0.02 * rng.random((400, len(angles)))
    lower = np.array([bounds[name][0] for name in angles])
    upper = np.array([bounds[name][1] for name in angles])
    samples = np.where(
        (np.arange(400) % 2 == 0)[:, None], lower + offsets, upper - offsets
    )
    posterior = PosteriorSamples(
        samples=samples, weights=np.ones(400), parameter_names=angles
    )

    audit = audit_posterior_prior_boundaries(
        posterior, priors, periods=parameter_periods(model_name)
    )

    assert audit["flagged_parameters"] == []

    for name in angles:
        assert "one full period of a periodic parameter" in (
            audit["not_evaluated_parameters"][name]
        )
