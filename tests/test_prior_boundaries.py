"""Tests for weighted posterior contact with declared prior boundaries."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.pipeline.real_fit import run_real_fit_from_config
from baymorph.results.inference import InferenceResult
from baymorph.results.prior_boundaries import (
    audit_posterior_prior_boundaries,
    prior_bounds,
)
from baymorph.results.samples import PosteriorSamples

from stand_in_fit import configuration, install


def test_the_bounds_are_those_of_the_priors_that_have_them() -> None:
    """A normal prior has none, and a relative one is not resolved here."""
    uniform = {"type": "uniform", "lower": "5e-1", "upper": 6}
    priors = {
        "n": uniform,
        "flux": {"type": "log_uniform", "lower": 10.0, "upper": 1.0e5},
        "theta": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
        "q": {"type": "beta", "alpha": 2.0, "beta": 2.0},
        "background_level": {"type": "normal", "mean": 0.0, "sigma": 1.0},
        "x0": {**uniform, "relative_to": "target_x"},
    }

    assert prior_bounds(priors) == {
        "n": [0.5, 6.0],
        "flux": [10.0, 1.0e5],
        "theta": [-0.5 * np.pi, 0.5 * np.pi],
        "q": [0.0, 1.0],
    }


def test_a_fit_records_the_bounds_of_its_priors(tmp_path, monkeypatch) -> None:
    """The corner plot takes them; the centre is in pixels of the cutout."""
    install(monkeypatch)
    fit = run_real_fit_from_config(configuration(tmp_path, "single_sersic"))
    bounds = fit.posterior.diagnostics["prior_bounds"]

    # The target lies at (10, 10), and the prior extends 8 pixels about it.
    assert bounds["x0"] == bounds["y0"] == [2.0, 18.0]
    assert bounds["n"] == [0.5, 6.0]
    assert sorted(bounds) == sorted(fit.posterior.parameter_names)

    path = tmp_path / "galaxy" / "fits" / "single_sersic" / "posterior.npz"
    assert InferenceResult.load(path).diagnostics["prior_bounds"] == bounds


def test_flux_contact_uses_logarithmic_prior_measure() -> None:
    """A weighted posterior at a log-prior upper edge must be flagged."""
    posterior = PosteriorSamples(
        samples=np.asarray(
            [
                [
                    5_830_043.0,
                    40.0,
                ],
                [
                    5_830_196.0,
                    44.0,
                ],
                [
                    5_830_214.0,
                    48.0,
                ],
            ]
        ),
        weights=np.asarray(
            [
                0.2,
                0.3,
                0.5,
            ]
        ),
        parameter_names=[
            "flux",
            "re",
        ],
    )

    diagnostics = audit_posterior_prior_boundaries(
        posterior,
        {
            "flux": {
                "type": "log_uniform",
                "lower": 12_510.587338311978,
                "upper": 5_830_215.232335205,
            },
            "re": {
                "type": "uniform",
                "lower": 1.0,
                "upper": 120.0,
            },
        },
    )

    assert diagnostics["status"] == "boundary_contact"
    assert diagnostics["flagged_parameters"] == [
        "flux"
    ]
    assert diagnostics[
        "evidence_prior_sensitivity_warning"
    ]

    flux_diagnostics = diagnostics[
        "parameters"
    ][
        "flux"
    ]

    assert flux_diagnostics[
        "upper_edge_mass"
    ] == pytest.approx(
        1.0
    )
    assert flux_diagnostics[
        "boundary_contact"
    ]


def test_interior_posterior_is_clear() -> None:
    """Interior posterior mass must not produce an edge warning."""
    posterior = PosteriorSamples(
        samples=np.asarray(
            [
                [
                    8.0,
                ],
                [
                    10.0,
                ],
                [
                    12.0,
                ],
            ]
        ),
        weights=np.asarray(
            [
                0.25,
                0.5,
                0.25,
            ]
        ),
        parameter_names=[
            "flux",
        ],
    )

    diagnostics = audit_posterior_prior_boundaries(
        posterior,
        {
            "flux": {
                "type": "log_uniform",
                "lower": 1.0,
                "upper": 100.0,
            },
        },
    )

    assert diagnostics["status"] == "clear"
    assert diagnostics["flagged_parameters"] == []
    assert not diagnostics[
        "evidence_prior_sensitivity_warning"
    ]


def test_background_level_prior_is_resolved_by_its_own_name() -> None:
    """The residual background is audited against fit.background.priors."""
    posterior = PosteriorSamples(
        samples=np.asarray(
            [
                [
                    49.99,
                ],
                [
                    50.0,
                ],
            ]
        ),
        weights=np.asarray(
            [
                0.4,
                0.6,
            ]
        ),
        parameter_names=[
            "background_level",
        ],
    )

    diagnostics = audit_posterior_prior_boundaries(
        posterior,
        {
            "background_level": {
                "type": "uniform",
                "lower": -50.0,
                "upper": 50.0,
            },
        },
    )

    background = diagnostics[
        "parameters"
    ][
        "background_level"
    ]

    assert background["prior_name"] == "background_level"
    assert background["boundary_contact"]


def test_unresolved_relative_prior_is_not_compared_to_absolute_samples() -> None:
    """Relative offsets must not be audited as absolute coordinates."""
    posterior = PosteriorSamples(
        samples=np.asarray(
            [
                [
                    345.4,
                ],
                [
                    345.5,
                ],
            ]
        ),
        weights=np.asarray(
            [
                0.5,
                0.5,
            ]
        ),
        parameter_names=[
            "x0",
        ],
    )

    diagnostics = audit_posterior_prior_boundaries(
        posterior,
        {
            "x0": {
                "type": "uniform",
                "lower": -8.0,
                "upper": 8.0,
                "relative_to": "target_x",
            },
        },
    )

    assert diagnostics["status"] == "not_evaluated"
    assert diagnostics["flagged_parameters"] == []
    assert diagnostics["parameters"] == {}
