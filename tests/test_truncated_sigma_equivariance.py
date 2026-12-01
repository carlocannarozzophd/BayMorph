"""The clipped noise scale scales with the units of the image."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.stats.robust import truncated_gaussian_sigma


def _clipped(scale: float) -> tuple[np.ndarray, float]:
    values = np.random.default_rng(7).normal(0.0, 1.0, 90_000) * scale
    threshold = 3.0 * scale
    return values[np.abs(values) <= threshold], threshold


def test_the_scale_is_equivariant_over_twenty_decades():
    reference = truncated_gaussian_sigma(*_clipped(1.0))

    for scale in (1e3, 1e-1, 1e-4, 1e-9, 1e-12, 1e-15, 1e-20):
        values, threshold = _clipped(scale)

        assert truncated_gaussian_sigma(values, threshold) == pytest.approx(
            reference * scale, rel=1e-9, abs=0.0
        )


def test_a_scale_of_order_one_or_above_is_unchanged_bit_for_bit():
    # The former absolute floor, 1e-12 * max(1, sigma), equals the relative
    # tolerance whenever sigma >= 1, so these values are those of before.
    for scale in (1.0, 2.5, 1e3):
        values, threshold = _clipped(scale)
        sigma = truncated_gaussian_sigma(values, threshold)

        expected = float(np.std(values))
        for _ in range(1000):
            from baymorph.stats.robust import truncated_variance_ratio

            updated = float(np.std(values)) / np.sqrt(
                truncated_variance_ratio(threshold / expected)
            )
            done = abs(updated - expected) <= 1e-12 * max(1.0, abs(expected))
            expected = updated
            if done:
                break

        assert sigma == expected
