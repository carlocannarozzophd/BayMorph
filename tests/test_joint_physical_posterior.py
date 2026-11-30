"""The physical posterior of each observation of a joint layout."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.fitting.multi_observation import (
    MultiObservationParameterLayout,
    MultiObservationParameterSpec,
)
from baymorph.fitting.parameters import Parameter
from baymorph.fitting.priors import UniformPrior
from baymorph.results.samples import PosteriorSamples

OBSERVATIONS = ("g", "r")


def _layout(coupling: str) -> MultiObservationParameterLayout:
    prior = UniformPrior(lower=0.5, upper=6.0)
    shared = MultiObservationParameterSpec.shared_parameter(
        Parameter("q", prior=UniformPrior(lower=0.2, upper=1.0))
    )

    if coupling == "hierarchical":
        return MultiObservationParameterLayout(
            observations=OBSERVATIONS,
            specifications=[
                MultiObservationParameterSpec.hierarchical("n", prior=prior),
                shared,
            ],
        )

    return MultiObservationParameterLayout(
        observations=OBSERVATIONS,
        specifications=[
            MultiObservationParameterSpec.wavelength("n", prior=prior),
            shared,
        ],
        wavelength_coordinates={"g": -0.13, "r": 0.13},
    )


def _posterior(layout, size: int = 40, seed: int = 7) -> PosteriorSamples:
    """Return weighted samples drawn from the sampled prior of the layout."""
    rng = np.random.default_rng(seed)
    names = layout.parameter_set.names
    cube = rng.uniform(size=(size, len(names)))
    samples = np.asarray([layout.parameter_set.transform(row) for row in cube])
    weights = rng.lognormal(size=size)

    return PosteriorSamples(
        samples=samples,
        weights=weights / weights.sum(),
        parameter_names=list(names),
        log_likelihood=rng.normal(size=size),
    )


@pytest.mark.parametrize("coupling", ["hierarchical", "wavelength"])
def test_each_sample_is_the_routed_value_with_its_own_weight(coupling):
    layout = _layout(coupling)
    posterior = _posterior(layout)

    physical = layout.physical_posterior(posterior)

    assert list(physical) == list(OBSERVATIONS)

    for index, row in enumerate(posterior.samples):
        routed = layout.route(dict(zip(posterior.parameter_names, row)))

        for observation in OBSERVATIONS:
            names = physical[observation].parameter_names
            expected = [routed[observation][name] for name in names]

            assert physical[observation].samples[index].tolist() == expected

    for observation in OBSERVATIONS:
        assert np.array_equal(physical[observation].weights, posterior.weights)
        assert np.array_equal(
            physical[observation].log_likelihood, posterior.log_likelihood
        )


@pytest.mark.parametrize("coupling", ["hierarchical", "wavelength"])
def test_physical_values_keep_the_declared_support_and_shared_values(coupling):
    layout = _layout(coupling)
    physical = layout.physical_posterior(_posterior(layout, size=200))

    g = physical["g"]
    r = physical["r"]
    n_g = g.samples[:, g.parameter_names.index("n")]
    n_r = r.samples[:, r.parameter_names.index("n")]

    assert np.all((n_g >= 0.5) & (n_g <= 6.0))
    assert np.all((n_r >= 0.5) & (n_r <= 6.0))
    assert not np.array_equal(n_g, n_r)
    assert np.array_equal(
        g.samples[:, g.parameter_names.index("q")],
        r.samples[:, r.parameter_names.index("q")],
    )


def test_a_posterior_of_other_parameters_is_refused():
    layout = _layout("hierarchical")
    posterior = _posterior(layout)
    wrong = PosteriorSamples(
        samples=posterior.samples,
        weights=posterior.weights,
        parameter_names=[f"other_{name}" for name in posterior.parameter_names],
    )

    with pytest.raises(ValueError, match="do not match the sampled parameters"):
        layout.physical_posterior(wrong)
