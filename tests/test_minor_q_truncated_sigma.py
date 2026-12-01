"""The truncation correction raises instead of returning an unconverged scale."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.core.background import estimate_background_constant
from baymorph.stats.robust import truncated_gaussian_sigma, truncated_variance_ratio


def _sample_with_truncated_std(relative_threshold: float) -> np.ndarray:
    """Two points whose standard deviation is that of a unit Gaussian
    truncated at +/- ``relative_threshold``."""
    half_width = np.sqrt(truncated_variance_ratio(relative_threshold))

    return np.array([-half_width, half_width])


@pytest.mark.parametrize("relative_threshold", [3.0, 2.0, 1.0, 0.5])
def test_a_converging_correction_recovers_the_parent_scale(
    relative_threshold: float,
) -> None:
    sample = _sample_with_truncated_std(relative_threshold)

    sigma = truncated_gaussian_sigma(sample, relative_threshold)

    assert sigma == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("relative_threshold", [0.3, 0.2])
def test_an_unconverged_correction_raises(relative_threshold: float) -> None:
    sample = _sample_with_truncated_std(relative_threshold)

    with pytest.raises(ValueError, match="did not converge"):
        truncated_gaussian_sigma(sample, relative_threshold)


def test_a_sample_wider_than_any_truncated_gaussian_raises() -> None:
    sample = np.linspace(-1.0, 1.0, 2001)

    with pytest.raises(ValueError, match="no solution"):
        truncated_gaussian_sigma(sample, 1.0)


def test_a_tight_clip_in_the_background_estimator_raises() -> None:
    image = np.random.default_rng(11).normal(size=(400, 400))

    with pytest.raises(ValueError, match="Truncation correction|no solution"):
        estimate_background_constant(
            image, sigma_clip=1.0, noise_method="corrected_std"
        )


def test_the_default_clip_is_unchanged() -> None:
    image = np.random.default_rng(12).normal(size=(200, 200))

    result = estimate_background_constant(image, noise_method="corrected_std")

    assert result.sigma == pytest.approx(1.0, rel=0.02)
