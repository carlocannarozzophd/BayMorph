"""The joint checkpoint signature covers the cross-observation couplings."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from baymorph.fitting.multi_observation import (
    MultiObservationParameterLayout,
    MultiObservationParameterSpec,
)
from baymorph.fitting.priors import UniformPrior
from baymorph.pipeline.multi_observation_fit import (
    _coupling_checkpoint_state,
    _multi_observation_problem_signature,
)

OBSERVATIONS = ("g", "r")


def _layout(coupling: str, *, lower: float = 0.5, upper: float = 6.0, red=620.0):
    """Return a two-observation layout with one coupled Sersic index."""
    prior = UniformPrior(lower=lower, upper=upper)

    if coupling == "hierarchical":
        return MultiObservationParameterLayout(
            observations=OBSERVATIONS,
            specifications=[
                MultiObservationParameterSpec.hierarchical("n", prior=prior)
            ],
        )

    centre = 0.5 * (np.log(480.0) + np.log(red))

    return MultiObservationParameterLayout(
        observations=OBSERVATIONS,
        specifications=[MultiObservationParameterSpec.wavelength("n", prior=prior)],
        wavelength_coordinates={
            "g": float(np.log(480.0) - centre),
            "r": float(np.log(red) - centre),
        },
    )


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

    return _multi_observation_problem_signature(
        model_name="single_sersic", context=context
    )


@pytest.mark.parametrize("coupling", ["hierarchical", "wavelength"])
def test_the_sampled_state_alone_does_not_see_the_physical_prior(coupling):
    first = _layout(coupling)
    second = _layout(coupling, lower=2.0, upper=3.0)

    names = [p.name for p in first.parameter_set.all_parameters]

    assert names == [p.name for p in second.parameter_set.all_parameters]
    assert [repr(p.prior) for p in first.parameter_set.all_parameters] == [
        repr(p.prior) for p in second.parameter_set.all_parameters
    ]


@pytest.mark.parametrize("coupling", ["hierarchical", "wavelength"])
def test_a_changed_physical_prior_changes_the_signature(coupling):
    first = _layout(coupling)
    same = _layout(coupling)
    narrowed = _layout(coupling, lower=2.0, upper=3.0)

    assert _coupling_checkpoint_state(first) == _coupling_checkpoint_state(same)
    assert _signature(first) == _signature(same)
    assert _coupling_checkpoint_state(first) != _coupling_checkpoint_state(narrowed)
    assert _signature(first) != _signature(narrowed)


def test_a_changed_wavelength_changes_the_signature():
    first = _layout("wavelength")
    moved = _layout("wavelength", red=900.0)

    assert first.wavelength_coordinates != moved.wavelength_coordinates
    assert _signature(first) != _signature(moved)


def test_the_coupling_state_records_each_parameter_and_the_coordinates():
    state = _coupling_checkpoint_state(_layout("wavelength"))

    assert [entry["name"] for entry in state["parameters"]] == ["n"]
    assert state["parameters"][0]["coupling"] == "wavelength"
    assert state["parameters"][0]["physical_prior"] is not None
    assert state["parameters"][0]["correlation_prior"] is not None
    assert sorted(state["wavelength_coordinates"]) == ["g", "r"]
    assert (
        _coupling_checkpoint_state(_layout("hierarchical"))["wavelength_coordinates"]
        is None
    )
