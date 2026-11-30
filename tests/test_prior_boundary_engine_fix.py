"""Edge-density test and bound parsing of the prior-boundary audit."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from baymorph.results.prior_boundaries import audit_posterior_prior_boundaries
from baymorph.results.samples import PosteriorSamples

LOWER = 0.3
UPPER = 8.0
WIDTH = UPPER - LOWER
INDEX_PRIOR = {"type": "uniform", "lower": LOWER, "upper": UPPER}


def _posterior(values: np.ndarray, name: str = "n") -> PosteriorSamples:
    """Equal-weight posterior of one parameter."""
    values = np.asarray(values, dtype=float)

    return PosteriorSamples(
        samples=values[:, None],
        weights=np.full(values.size, 1.0 / values.size),
        parameter_names=[name],
    )


def _gaussian_quantiles(size: int) -> np.ndarray:
    """Deterministic standard-normal sample: its quantiles on a regular grid."""
    return norm.ppf((np.arange(size) + 0.5) / size)


def _truncated_gaussian(mode: float, sigma: float, size: int = 20_000):
    """Gaussian sample truncated to the prior support."""
    values = mode + sigma * _gaussian_quantiles(size)

    return values[(values >= LOWER) & (values <= UPPER)]


@pytest.mark.parametrize("sigma_fraction", [0.1, 0.2, 0.5])
def test_a_posterior_cut_in_half_by_a_bound_is_flagged_at_any_width(
    sigma_fraction: float,
) -> None:
    """A Gaussian centred on the upper bound is flagged, however wide."""
    values = _truncated_gaussian(UPPER, sigma_fraction * WIDTH)
    diagnostics = audit_posterior_prior_boundaries(
        _posterior(values), {"n": INDEX_PRIOR}
    )
    parameter = diagnostics["parameters"]["n"]

    # The edge-mass test alone misses it: the mass within 1e-3 of the prior
    # measure is below 1e-2 for every width over 8 % of the prior.
    assert parameter["upper_edge_mass"] < diagnostics["mass_threshold"]
    assert parameter["upper_edge_density_ratio"] >= math.exp(-2.0)
    assert diagnostics["status"] == "boundary_contact"
    assert diagnostics["flagged_parameters"] == ["n"]
    assert diagnostics["evidence_prior_sensitivity_warning"]


def test_a_posterior_rising_to_the_bound_is_flagged() -> None:
    """A posterior whose peak lies beyond the bound is flagged."""
    sigma = 0.2 * WIDTH
    values = _truncated_gaussian(UPPER + sigma, sigma)
    diagnostics = audit_posterior_prior_boundaries(
        _posterior(values), {"n": INDEX_PRIOR}
    )

    assert diagnostics["parameters"]["n"]["upper_edge_density_ratio"] == 1.0
    assert diagnostics["status"] == "boundary_contact"


def test_a_posterior_equal_to_the_prior_is_flagged() -> None:
    """An unconstrained parameter has its summaries set by the prior."""
    values = LOWER + WIDTH * (np.arange(10_000) + 0.5) / 10_000
    diagnostics = audit_posterior_prior_boundaries(
        _posterior(values), {"n": INDEX_PRIOR}
    )

    assert diagnostics["status"] == "boundary_contact"


@pytest.mark.parametrize("sigma_fraction", [0.02, 0.1])
def test_a_posterior_well_inside_the_support_is_clear(
    sigma_fraction: float,
) -> None:
    """A Gaussian whose bounds lie beyond four standard deviations is clear."""
    values = _truncated_gaussian(0.5 * (LOWER + UPPER), sigma_fraction * WIDTH)
    diagnostics = audit_posterior_prior_boundaries(
        _posterior(values), {"n": INDEX_PRIOR}
    )
    parameter = diagnostics["parameters"]["n"]

    assert parameter["lower_edge_density_ratio"] == 0.0
    assert parameter["upper_edge_density_ratio"] == 0.0
    assert diagnostics["status"] == "clear"
    assert not diagnostics["evidence_prior_sensitivity_warning"]


def test_a_mode_three_standard_deviations_inside_is_clear() -> None:
    """The density test does not flag a bound three sigma from the mode."""
    sigma = 0.05 * WIDTH
    values = _truncated_gaussian(UPPER - 3.0 * sigma, sigma)
    diagnostics = audit_posterior_prior_boundaries(
        _posterior(values), {"n": INDEX_PRIOR}
    )

    assert diagnostics["parameters"]["n"]["upper_edge_density_ratio"] < 0.05
    assert diagnostics["status"] == "clear"


@pytest.mark.parametrize("prior_type", ["uniform", "log_uniform"])
def test_numeric_string_bounds_are_audited_like_numbers(prior_type: str) -> None:
    """YAML reads 5e3 as a string: the audit reads it as the fit does."""
    values = 5.0e4 - 1.0e3 * np.abs(_gaussian_quantiles(5_000))
    numeric = audit_posterior_prior_boundaries(
        _posterior(values, "flux"),
        {"flux": {"type": prior_type, "lower": 5.0e3, "upper": 5.0e4}},
    )
    textual = audit_posterior_prior_boundaries(
        _posterior(values, "flux"),
        {"flux": {"type": prior_type, "lower": "5e3", "upper": "5e4"}},
    )

    assert textual == numeric
    assert textual["flagged_parameters"] == ["flux"]
    assert textual["not_evaluated_parameters"] == {}


def test_a_bound_the_fit_would_refuse_is_refused() -> None:
    """An unreadable bound raises instead of skipping the parameter."""
    values = _truncated_gaussian(4.0, 0.3)

    with pytest.raises(ValueError, match="'n'"):
        audit_posterior_prior_boundaries(
            _posterior(values),
            {"n": {"type": "uniform", "lower": "0.3x", "upper": 8.0}},
        )


def test_a_full_period_angle_is_listed_and_not_audited() -> None:
    """A uniform prior over one period of a periodic parameter has no bound."""
    angles = np.pi / 2.0 - 0.1 + 0.3 * _gaussian_quantiles(5_000)
    wrapped = np.mod(angles + np.pi / 2.0, np.pi) - np.pi / 2.0
    prior = {"theta": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"}}

    diagnostics = audit_posterior_prior_boundaries(
        _posterior(wrapped, "theta"), prior, periods={"theta": np.pi}
    )

    assert diagnostics["status"] == "not_evaluated"
    assert diagnostics["parameters"] == {}
    assert "theta" in diagnostics["not_evaluated_parameters"]


def test_parameters_that_cannot_be_audited_are_listed_with_a_reason() -> None:
    """No parameter is dropped silently from the audit."""
    values = np.column_stack(
        [
            np.linspace(3.0, 5.0, 101),
            np.linspace(-0.5, 0.5, 101),
            np.linspace(10.0, 11.0, 101),
            np.linspace(1.0, 2.0, 101),
        ]
    )
    posterior = PosteriorSamples(
        samples=values,
        weights=np.full(101, 1.0 / 101),
        parameter_names=["n", "x0", "re", "q"],
    )

    diagnostics = audit_posterior_prior_boundaries(
        posterior,
        {
            "n": INDEX_PRIOR,
            "x0": {
                "type": "uniform",
                "lower": -8.0,
                "upper": 8.0,
                "relative_to": "target_x",
            },
            "re": {"type": "normal", "mean": 10.0, "sigma": 2.0},
        },
    )

    assert diagnostics["status"] == "clear"
    assert list(diagnostics["parameters"]) == ["n"]
    assert sorted(diagnostics["not_evaluated_parameters"]) == ["q", "re", "x0"]
