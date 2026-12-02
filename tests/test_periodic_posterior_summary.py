"""Summaries of a periodic parameter whose posterior straddles its range."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.stats.weighted import (
    periodic_branch_values,
    posterior_summary,
    weighted_quantile,
)

PERIOD = np.pi
LOWER = -0.5 * np.pi


def _wrap(values):
    return LOWER + np.mod(np.asarray(values) - LOWER, PERIOD)


def _samples(centre: float, sigma: float, *, seed: int = 3):
    """Weighted samples of a wrapped normal, with negligible-weight prior points."""
    rng = np.random.default_rng(seed)
    core = _wrap(rng.normal(centre, sigma, 4000))
    background = rng.uniform(LOWER, LOWER + PERIOD, 2000)
    values = np.concatenate((core, background))
    weights = np.concatenate((np.ones(core.size), np.full(background.size, 1e-12)))
    return values, weights


def test_a_posterior_across_the_end_of_the_range_is_summarized_on_its_branch():
    values, weights = _samples(0.5 * np.pi - 0.01, 0.2)
    linear = posterior_summary(values, weights)
    periodic = posterior_summary(values, weights, period=PERIOD, lower=LOWER)

    # The linear median falls near zero, between the two halves.
    assert abs(linear["median"]) < 1.2
    assert periodic["median"] == pytest.approx(0.5 * np.pi - 0.01, abs=0.02)
    assert periodic["q16"] <= periodic["median"] <= periodic["q84"]
    assert periodic["q84"] - periodic["q16"] == pytest.approx(0.4, abs=0.03)
    assert LOWER <= periodic["median"] < LOWER + PERIOD
    assert periodic["period"] == PERIOD
    assert periodic["resultant_length"] > 0.9


@pytest.mark.parametrize("shift", [0.3, 1.1, 2.0, 2.9])
def test_the_summary_turns_with_the_posterior(shift):
    values, weights = _samples(0.5 * np.pi - 0.01, 0.2)
    reference = posterior_summary(values, weights, period=PERIOD, lower=LOWER)
    turned = posterior_summary(
        _wrap(values + shift), weights, period=PERIOD, lower=LOWER
    )
    expected = _wrap(reference["median"] + shift)

    assert turned["median"] == pytest.approx(float(expected), abs=1e-9)
    assert turned["q84"] - turned["q16"] == pytest.approx(
        reference["q84"] - reference["q16"], abs=1e-9
    )


def test_a_posterior_inside_the_range_keeps_its_linear_quantiles_bit_for_bit():
    values, weights = _samples(0.1, 0.2)
    linear = posterior_summary(values, weights)
    periodic = posterior_summary(values, weights, period=PERIOD, lower=LOWER)

    for key in ("q16", "median", "q84"):
        assert periodic[key] == linear[key]


def test_a_posterior_spread_over_the_period_is_summarized_on_a_branch():
    rng = np.random.default_rng(5)
    values = rng.uniform(LOWER, LOWER + PERIOD, 5000)
    weights = np.ones(values.size)
    periodic = posterior_summary(values, weights, period=PERIOD, lower=LOWER)
    branch = periodic_branch_values(values, weights, period=PERIOD, lower=LOWER)

    assert periodic["resultant_length"] < 0.5
    assert periodic["constrained"] is False
    assert LOWER <= periodic["median"] < LOWER + PERIOD
    assert periodic["q16"] <= periodic["median"] <= periodic["q84"]
    assert np.ptp(branch) < PERIOD
    # Each sample moves by whole periods only.
    moved = np.mod(branch - values + 0.5 * PERIOD, PERIOD) - 0.5 * PERIOD
    assert np.allclose(moved, 0.0, atol=1e-12)


def test_the_branch_values_carry_the_quantiles_of_the_summary():
    values, weights = _samples(0.5 * np.pi - 0.01, 0.2)
    periodic = posterior_summary(values, weights, period=PERIOD, lower=LOWER)
    branch = periodic_branch_values(values, weights, period=PERIOD, lower=LOWER)

    for key, level in (("q16", 0.16), ("median", 0.5), ("q84", 0.84)):
        assert weighted_quantile(branch, level, weights) == pytest.approx(
            periodic[key], abs=1e-12
        )


def test_inside_the_range_the_branch_values_are_the_samples():
    values, weights = _samples(0.1, 0.2)
    branch = periodic_branch_values(values, weights, period=PERIOD, lower=LOWER)

    assert np.array_equal(branch, values)


@pytest.mark.parametrize(
    ("values", "weights", "message"),
    [
        (np.zeros(3), np.array([1.0, -1.0, 1.0]), "non-negative"),
        (np.zeros(3), np.zeros(3), "positive total weight"),
        (np.zeros(3), np.ones(2), "same shape"),
        (np.array([0.0, np.nan, 0.0]), np.ones(3), "Values must be finite"),
        (np.zeros(3), np.array([1.0, np.inf, 1.0]), "Weights must be finite"),
    ],
    ids=["negative", "zero_total", "shapes", "nan_value", "infinite_weight"],
)
def test_the_branch_values_refuse_bad_weights(values, weights, message):
    with pytest.raises(ValueError, match=message):
        periodic_branch_values(values, weights, period=PERIOD, lower=LOWER)


@pytest.mark.parametrize("period", [0.0, -1.0, np.inf, np.nan])
def test_the_branch_values_refuse_a_bad_period(period):
    with pytest.raises(ValueError, match="period"):
        periodic_branch_values(np.zeros(3), np.ones(3), period=period, lower=LOWER)


def test_period_and_lower_go_together():
    with pytest.raises(ValueError, match="both period and lower"):
        posterior_summary(np.zeros(3), np.ones(3), period=PERIOD)


def test_an_inference_result_summarizes_its_recorded_periodic_parameters(tmp_path):
    from baymorph.results import InferenceResult
    from baymorph.results.samples import PosteriorSamples

    angle, weights = _samples(0.5 * np.pi - 0.01, 0.2)
    flux = np.random.default_rng(1).normal(100.0, 1.0, angle.size)
    result = InferenceResult(
        posterior=PosteriorSamples(
            samples=np.column_stack((flux, angle)),
            weights=weights,
            parameter_names=["flux", "theta"],
        ),
        diagnostics={
            "periodic_parameters": {"theta": {"period": PERIOD, "lower": LOWER}}
        },
    )
    expected = posterior_summary(angle, weights, period=PERIOD, lower=LOWER)

    assert result.summary("theta")["median"] == expected["median"]
    assert result.median_parameters["theta"] == expected["median"]
    assert result.summary("flux") == posterior_summary(flux, weights)

    loaded = InferenceResult.load(result.save(tmp_path / "posterior.npz"))

    assert loaded.summary("theta")["median"] == pytest.approx(expected["median"])


def _model_priors(theta):
    centre = {"type": "uniform", "lower": -3.0, "upper": 3.0}
    return {
        "single_sersic": {
            "flux": {"type": "log_uniform", "lower": 500.0, "upper": 50000.0},
            "re": {"type": "log_uniform", "lower": 1.0, "upper": 15.0},
            "n": {"type": "uniform", "lower": 0.5, "upper": 6.0},
            "q": {"type": "uniform", "lower": 0.3, "upper": 1.0},
            "theta": theta,
            "x0": {**centre, "relative_to": "target_x"},
            "y0": {**centre, "relative_to": "target_y"},
        }
    }


def _periodic_ranges(theta):
    from baymorph.fitting.parameters import periodic_parameter_ranges
    from baymorph.pipeline.real_fit import _build_parameter_set

    background = {
        "model": "constant",
        "priors": {
            "background_level": {"type": "uniform", "lower": -5.0, "upper": 5.0}
        },
    }
    _, parameters = _build_parameter_set(
        "single_sersic",
        prior_cfg=_model_priors(theta),
        background_cfg=background,
        references={"target_x": 16.0, "target_y": 16.0},
    )
    return periodic_parameter_ranges(parameters)


def test_the_parameter_set_gives_the_range_of_its_periodic_parameters():
    full = _periodic_ranges({"type": "uniform", "lower": "-pi/2", "upper": "pi/2"})

    assert full == {
        "theta": {"period": pytest.approx(np.pi), "lower": pytest.approx(-0.5 * np.pi)}
    }

    # A prior narrower than the period has real bounds: no periodic summary.
    assert _periodic_ranges({"type": "uniform", "lower": -1.0, "upper": 1.0}) == {}
