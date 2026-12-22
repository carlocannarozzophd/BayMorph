"""Tests for equal-weight posterior propagation into radial profiles."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from dynesty.results import Results

from baymorph.analysis import compute_posterior_profile_bands
from baymorph.analysis.posterior_profiles import equal_weight_samples
from baymorph.pipeline import corner, radial_profile
from baymorph.results import PosteriorSamples


@pytest.mark.parametrize("pipeline", [corner, radial_profile])
def test_pipeline_prefers_nested_equal_weight_samples(pipeline):
    """Inference results must not propagate backend-native weighted samples."""
    raw = np.asarray(
        [
            [1.0],
            [2.0],
            [100.0],
        ]
    )

    equal_weight = np.asarray(
        [
            [1.0],
            [1.0],
            [2.0],
        ]
    )

    result = SimpleNamespace(
        samples=raw,
        posterior=SimpleNamespace(
            equal_weight_samples=equal_weight,
        ),
    )

    assert np.array_equal(
        pipeline.equal_weight_samples(
            result
        ),
        equal_weight,
    )


def test_analysis_prefers_nested_equal_weight_samples():
    """Direct posterior-profile analysis must also use equal-weight samples."""
    raw = np.asarray(
        [
            [1.0],
            [2.0],
            [100.0],
        ]
    )

    equal_weight = np.asarray(
        [
            [1.0],
            [1.0],
            [2.0],
        ]
    )

    result = SimpleNamespace(
        samples=raw,
        posterior=SimpleNamespace(
            equal_weight_samples=equal_weight,
        ),
    )

    assert np.array_equal(
        equal_weight_samples(
            result
        ),
        equal_weight,
    )


def test_analysis_preserves_raw_equal_weight_arrays():
    """Explicit sample arrays remain supported."""
    samples = np.asarray(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )

    assert np.array_equal(
        equal_weight_samples(
            samples
        ),
        samples,
    )


def _nested_run():
    """Return samples spread over a prior from 0 to 8, and their weights.

    The weights are those of the posterior, a Gaussian of mean 1 and standard
    deviation 0.07: its 16th, 50th and 84th percentiles are 0.93, 1 and 1.07,
    those of the samples without their weights 1.3, 4 and 6.7.
    """
    values = np.random.default_rng(7).uniform(0.0, 8.0, 4000)
    log_likelihood = -0.5 * ((values - 1.0) / 0.07) ** 2
    weights = np.exp(log_likelihood)

    return values[:, None], weights / weights.sum(), log_likelihood


def _dynesty_results(samples, weights, log_likelihood):
    """Return the result object of dynesty for a run of these samples."""
    return Results(
        {
            "samples": samples,
            "samples_u": samples / 8.0,
            "samples_id": np.zeros(len(samples), dtype=int),
            "logl": log_likelihood,
            "logwt": np.log(weights + 1.0e-300),
            "logz": np.zeros(1),
            "logzerr": np.zeros(1),
            "nlive": 100,
        }
    )


class _FlatGalaxy:
    """A model whose radial profile is one parameter at every radius."""

    def __init__(self, level):
        self.level = level

    def render_components(self, shape):
        return {"galaxy": np.full(shape, self.level)}


def _bands(posterior):
    """Return the three percentiles of the profile at the first radius."""
    bands = compute_posterior_profile_bands(
        posterior,
        lambda sample: _FlatGalaxy(sample[0]),
        image_shape=(21, 21),
        radii=np.array([0.0, 4.0, 8.0]),
        center_x=10.0,
        center_y=10.0,
        max_samples=None,
    ).total

    return [bands.p16[0], bands.p50[0], bands.p84[0]]


def test_the_bands_of_weighted_samples_are_those_of_the_posterior():
    samples, weights, _ = _nested_run()
    posterior = PosteriorSamples(
        samples=samples, weights=weights, parameter_names=["level"]
    )

    np.testing.assert_allclose(_bands(posterior), [0.93, 1.0, 1.07], atol=0.01)


@pytest.mark.parametrize("read", [_bands, equal_weight_samples])
def test_weighted_samples_without_an_equal_weight_form_are_refused(read):
    samples, weights, log_likelihood = _nested_run()

    for posterior in (
        _dynesty_results(samples, weights, log_likelihood),
        SimpleNamespace(samples=samples, weights=weights),
        SimpleNamespace(posterior_samples=samples, weights=weights),
        {"samples": samples, "weights": weights},
    ):
        with pytest.raises(TypeError, match="samples of equal weight"):
            read(posterior)
