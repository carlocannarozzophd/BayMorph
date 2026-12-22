"""Weighted posterior samples, and their likelihoods, must be usable numbers."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.results import PosteriorSamples


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_posterior_samples_refuse_a_non_finite_sample(value):
    samples = np.array([[1.0, 0.1], [value, 0.2], [3.0, 0.3], [4.0, 0.4]])

    with pytest.raises(ValueError, match="must be finite") as error:
        PosteriorSamples(
            samples=samples,
            weights=np.ones(4),
            parameter_names=["a", "b"],
        )

    assert "non-finite values of: a." in str(error.value)


def test_a_non_finite_sample_of_zero_weight_is_refused_too():
    with pytest.raises(ValueError, match="non-finite values of: b"):
        PosteriorSamples(
            samples=np.array([[1.0, 0.1], [2.0, np.nan]]),
            weights=np.array([1.0, 0.0]),
            parameter_names=["a", "b"],
        )


def test_finite_samples_are_kept_unchanged():
    samples = np.array([[1.0, 0.1], [2.0, 0.2]])
    posterior = PosteriorSamples(
        samples=samples,
        weights=np.array([1.0, 3.0]),
        parameter_names=["a", "b"],
    )

    np.testing.assert_array_equal(posterior.samples, samples)
    np.testing.assert_allclose(posterior.weights, [0.25, 0.75])


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("log_likelihood", np.nan),
        ("log_likelihood", np.inf),
        ("log_prior", np.nan),
    ],
)
def test_an_undefined_likelihood_or_prior_density_is_refused(name, value):
    # The sample of highest likelihood gives the best parameters of a fit, and
    # a NaN, or plus infinity, would be taken as the highest.
    with pytest.raises(ValueError, match=f"{name} must not contain"):
        PosteriorSamples(
            samples=np.array([[1.0], [2.0], [3.0]]),
            weights=np.ones(3),
            parameter_names=["a"],
            **{name: [-5.0, value, -1.0]},
        )


def test_a_likelihood_of_zero_is_kept_and_is_not_the_highest():
    # Nautilus may return a sample of zero likelihood, with zero weight.
    posterior = PosteriorSamples(
        samples=np.array([[1.0], [2.0], [3.0]]),
        weights=np.array([1.0, 0.0, 1.0]),
        parameter_names=["a"],
        log_likelihood=[-5.0, -np.inf, -1.0],
        log_prior=[0.0, -np.inf, 0.0],
    )

    assert posterior.best_parameters == {"a": 3.0}
