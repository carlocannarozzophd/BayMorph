"""The shared and independent position angles of a joint fit are periodic.

Every model declares the period of its position angles, pi. A joint layout
gives that period, in the frame of its parameters, to a shared angle and to
the angle of each image of an independent coupling, so an angle whose prior
is uniform over one period is cyclic, and the joint inference records its
period and range, from which its summary is taken on the branch of the
posterior. A hierarchical or wavelength-coupled angle declares a physical
prior, not a parameter, and stays linear. The checkpoint signature does not
read the period.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from baymorph.fitting.multi_observation import (
    MultiObservationParameterLayout,
    MultiObservationParameterSpec,
)
from baymorph.fitting.parameters import Parameter, periodic_parameter_ranges
from baymorph.models.geometry import sky_parameter_periods
from baymorph.pipeline import multi_observation_fit
from baymorph.pipeline.likelihood_state import RealFitLikelihoodState
from baymorph.pipeline.multi_observation_config import (
    build_multi_observation_parameter_layout,
    multi_observation_parameter_periods,
)
from baymorph.results import InferenceResult, PosteriorSamples

BANDS = ("g", "r")
HALF_TURN = np.pi
LOWER = -0.5 * np.pi
FULL_PERIOD = {"type": "uniform", "lower": LOWER, "upper": 0.5 * np.pi}
NARROW = {"type": "uniform", "lower": -1.5, "upper": 1.5}


def _uniform(lower: float, upper: float) -> dict:
    return {"type": "uniform", "lower": lower, "upper": upper}


def _shared(prior: dict) -> dict:
    return {"coupling": "shared", "prior": prior}


def _independent(prior: dict) -> dict:
    return {"coupling": "independent", "priors": {band: prior for band in BANDS}}


def _config(angle: dict, *, frame: str = "sky") -> dict:
    """Return a joint single_sersic configuration with the given angle."""
    if frame == "sky":
        parameters = {
            "flux": _independent(_uniform(10.0, 1.0e4)),
            "re_arcsec": _shared(_uniform(0.1, 5.0)),
            "n": _shared(_uniform(0.5, 6.0)),
            "q": _shared(_uniform(0.4, 1.0)),
            "position_angle": angle,
            "ra": _shared(_uniform(149.99, 150.01)),
            "dec": _shared(_uniform(1.99, 2.01)),
            "background_level": _independent(_uniform(-5.0, 5.0)),
        }
    else:
        parameters = {
            "flux": _independent(_uniform(10.0, 1.0e4)),
            "re": _shared(_uniform(1.0, 10.0)),
            "n": _shared(_uniform(0.5, 6.0)),
            "q": _shared(_uniform(0.4, 1.0)),
            "theta": angle,
            "x0": _shared(_uniform(2.0, 8.0)),
            "y0": _shared(_uniform(2.0, 8.0)),
            "background_level": _independent(_uniform(-5.0, 5.0)),
        }

    return {
        "observations": {band: {"config_path": f"{band}.yaml"} for band in BANDS},
        "fit": {
            "models": ["single_sersic"],
            "likelihood": {"type": "poisson_gaussian"},
            "sampler": {
                "name": "dynesty",
                "seed": 4,
                "init": {"nlive": 50},
                "execution": {"processes": 1},
            },
            "multi_observation": {"parameter_frame": frame, "parameters": parameters},
        },
    }


def _parameter(layout, name: str) -> Parameter:
    (parameter,) = [p for p in layout.parameter_set.all_parameters if p.name == name]

    return parameter


def test_the_sky_frame_maps_the_period_of_every_position_angle():
    assert sky_parameter_periods("single_sersic") == {"position_angle": HALF_TURN}
    assert sky_parameter_periods("double_sersic") == {
        "position_angle_bulge": HALF_TURN,
        "position_angle_disk": HALF_TURN,
    }
    assert multi_observation_parameter_periods("bulge_disk", "detector") == {
        "theta_bulge": HALF_TURN,
        "theta_disk": HALF_TURN,
    }

    with pytest.raises(ValueError, match="'detector' or 'sky'"):
        multi_observation_parameter_periods("single_sersic", "pixels")


def test_a_shared_sky_position_angle_over_one_period_is_cyclic():
    layout = build_multi_observation_parameter_layout(_config(_shared(FULL_PERIOD)))

    assert _parameter(layout, "position_angle").is_cyclic
    assert periodic_parameter_ranges(layout.parameter_set) == {
        "position_angle": {"period": HALF_TURN, "lower": LOWER}
    }


def test_an_independent_position_angle_is_cyclic_in_each_image():
    layout = build_multi_observation_parameter_layout(
        _config(_independent(FULL_PERIOD))
    )

    assert periodic_parameter_ranges(layout.parameter_set) == {
        f"position_angle__{band}": {"period": HALF_TURN, "lower": LOWER}
        for band in BANDS
    }


def test_a_prior_narrower_than_one_period_is_not_cyclic():
    layout = build_multi_observation_parameter_layout(_config(_shared(NARROW)))
    angle = _parameter(layout, "position_angle")

    assert angle.period == HALF_TURN
    assert not angle.is_cyclic
    assert periodic_parameter_ranges(layout.parameter_set) == {}


@pytest.mark.parametrize("coupling", ["shared", "independent"])
def test_the_detector_frame_declares_the_period_of_theta(coupling):
    angle = _shared(FULL_PERIOD) if coupling == "shared" else _independent(FULL_PERIOD)
    layout = build_multi_observation_parameter_layout(
        _config(angle, frame="detector")
    )
    names = ["theta"] if coupling == "shared" else [f"theta__{b}" for b in BANDS]

    assert periodic_parameter_ranges(layout.parameter_set) == {
        name: {"period": HALF_TURN, "lower": LOWER} for name in names
    }


@pytest.mark.parametrize("coupling", ["hierarchical", "wavelength"])
def test_a_hierarchical_or_wavelength_angle_is_not_periodic(coupling):
    """The bulge angle is coupled through a copula, the disc angle shared."""
    parameters = {
        "flux_bulge": _independent(_uniform(10.0, 1.0e4)),
        "re_bulge": _shared(_uniform(1.0, 10.0)),
        "n_bulge": _shared(_uniform(1.5, 6.0)),
        "q_bulge": _shared(_uniform(0.4, 1.0)),
        "theta_bulge": {"coupling": coupling, "prior": FULL_PERIOD},
        "flux_disk": _independent(_uniform(10.0, 1.0e4)),
        "re_disk": _shared(_uniform(5.0, 30.0)),
        "n_disk": _shared(_uniform(0.5, 3.0)),
        "q_disk": _shared(_uniform(0.4, 1.0)),
        "theta_disk": _shared(FULL_PERIOD),
        "x0": _shared(_uniform(2.0, 8.0)),
        "y0": _shared(_uniform(2.0, 8.0)),
        "background_level": _independent(_uniform(-5.0, 5.0)),
    }
    wavelengths = {"g": 477.0, "r": 623.0}
    config = {
        "observations": {
            band: {
                "config_path": f"{band}.yaml",
                "covariates": {
                    "wavelength": {"value": wavelengths[band], "unit": "nm"}
                },
            }
            for band in BANDS
        },
        "fit": {
            "models": ["double_sersic"],
            "multi_observation": {
                "parameter_frame": "detector",
                "parameters": parameters,
            },
        },
    }
    layout = build_multi_observation_parameter_layout(config)
    dependence = (
        layout.correlation_name("theta_bulge")
        if coupling == "hierarchical"
        else layout.reference_correlation_name("theta_bulge")
    )
    sampled = [dependence, *(layout.latent_name("theta_bulge", b) for b in BANDS)]

    assert periodic_parameter_ranges(layout.parameter_set) == {
        "theta_disk": {"period": HALF_TURN, "lower": LOWER}
    }

    for name in sampled:
        assert _parameter(layout, name).period is None
        assert not _parameter(layout, name).is_cyclic


def _wrapped_angle(centre: float, sigma: float, size: int, *, seed: int = 3):
    rng = np.random.default_rng(seed)

    return LOWER + np.mod(rng.normal(centre, sigma, size) - LOWER, HALF_TURN)


def _stub_joint_context(monkeypatch, result: InferenceResult) -> None:
    """Stub the products of each image and the backend, not the layout."""
    observation_configs = {band: {"fit": {}} for band in BANDS}
    shape = (11, 11)

    monkeypatch.setattr(
        multi_observation_fit,
        "resolve_multi_observation_config",
        lambda config, base_dir: (
            observation_configs,
            build_multi_observation_parameter_layout(config),
        ),
    )
    monkeypatch.setattr(
        multi_observation_fit,
        "load_image_preparation_products",
        lambda config: SimpleNamespace(
            prepared_data=np.zeros(shape),
            noise=np.ones(shape),
            fitting_mask=np.zeros(shape, dtype=bool),
            target_x=5.0,
            target_y=5.0,
            cutout_bounds={"xmin": 0, "xmax": 11, "ymin": 0, "ymax": 11},
        ),
    )
    monkeypatch.setattr(
        multi_observation_fit,
        "_load_psf_from_config",
        lambda config: np.full((3, 3), 1.0 / 9.0),
    )
    monkeypatch.setattr(
        multi_observation_fit,
        "prepare_real_fit_likelihood_state",
        lambda config, image_products: RealFitLikelihoodState(
            likelihood_type="poisson_gaussian",
            noise=np.ones(shape),
            metadata={"normalization_complete": True},
        ),
    )
    monkeypatch.setattr(
        multi_observation_fit, "_build_sky_parameter_transforms", lambda **kw: {}
    )
    monkeypatch.setattr(
        multi_observation_fit,
        "make_sampler",
        lambda config, *, problem: SimpleNamespace(fit=lambda **kwargs: result),
    )


def test_a_joint_inference_records_the_periods_and_summarizes_on_the_branch(
    monkeypatch,
):
    config = _config(_shared(FULL_PERIOD))
    names = build_multi_observation_parameter_layout(config).parameter_set.names
    size = 6000
    centre = 0.5 * np.pi - 0.05
    values = {
        "flux__g": np.full(size, 500.0),
        "flux__r": np.full(size, 600.0),
        "re_arcsec": np.full(size, 1.0),
        "n": np.full(size, 2.0),
        "q": np.full(size, 0.7),
        # A narrow posterior across the end of the range: 40 % of its weight
        # lies next to -pi/2.
        "position_angle": _wrapped_angle(centre, 0.2, size),
        "ra": np.full(size, 150.0),
        "dec": np.full(size, 2.0),
        "background_level__g": np.zeros(size),
        "background_level__r": np.zeros(size),
    }
    result = InferenceResult(
        posterior=PosteriorSamples(
            samples=np.column_stack([values[name] for name in names]),
            weights=np.ones(size),
            parameter_names=names,
            log_likelihood=np.zeros(size),
        ),
    )
    _stub_joint_context(monkeypatch, result)

    returned = multi_observation_fit.run_multi_observation_inference_from_config(
        config
    )
    linear = returned.posterior.summary("position_angle")
    periodic = returned.summary("position_angle")

    assert returned is result
    assert returned.diagnostics["periodic_parameters"] == {
        "position_angle": {"period": HALF_TURN, "lower": LOWER}
    }
    # Linear quantiles span nearly the whole range; the summary on the branch
    # finds the posterior next to +pi/2, with its width of two sigma.
    assert linear["q84"] - linear["q16"] > 2.5
    assert periodic["median"] == pytest.approx(centre, abs=0.02)
    assert periodic["q84"] - periodic["q16"] == pytest.approx(0.4, abs=0.03)
    assert periodic["constrained"] is True
    assert returned.median_parameters["position_angle"] == periodic["median"]


def _signature(layout) -> str:
    """Return the joint problem signature of a context holding only a layout."""
    context = SimpleNamespace(
        problem=SimpleNamespace(
            parameter_layout=layout,
            representation_factory=SimpleNamespace(
                factory=object(), parameter_transforms=None
            ),
        ),
        image_products={},
        likelihood_states={},
        psfs={},
        likelihoods={},
        likelihood_configs={},
    )

    return multi_observation_fit._multi_observation_problem_signature(
        model_name="single_sersic", context=context
    )


def _without_periods(layout) -> MultiObservationParameterLayout:
    """Return the same layout with every parameter built without a period."""
    specifications = []

    for specification in layout.specifications:
        if specification.coupling == "shared":
            specification = MultiObservationParameterSpec.shared_parameter(
                Parameter(specification.name, prior=specification.shared.prior)
            )
        elif specification.coupling == "independent":
            specification = MultiObservationParameterSpec.independent(
                specification.name,
                {
                    band: Parameter(specification.name, prior=parameter.prior)
                    for band, parameter in specification.by_observation.items()
                },
            )

        specifications.append(specification)

    return MultiObservationParameterLayout(
        observations=layout.observations,
        specifications=specifications,
        wavelength_coordinates=layout.wavelength_coordinates,
    )


@pytest.mark.parametrize("coupling", ["shared", "independent"])
def test_the_checkpoint_signature_does_not_read_the_period(coupling):
    angle = _shared(FULL_PERIOD) if coupling == "shared" else _independent(FULL_PERIOD)
    with_periods = build_multi_observation_parameter_layout(_config(angle))
    without = _without_periods(with_periods)

    assert periodic_parameter_ranges(with_periods.parameter_set) != {}
    assert periodic_parameter_ranges(without.parameter_set) == {}
    assert _signature(with_periods) == _signature(without)
