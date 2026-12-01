"""An annulus with no measured value gets NaN bands without a warning."""

from __future__ import annotations

import warnings

import numpy as np

from baymorph.analysis.posterior_profiles import _profile_band


def _stack() -> np.ndarray:
    rng = np.random.default_rng(3)
    stack = rng.normal(size=(200, 6))
    stack[:, 2] = np.nan
    stack[::3, 4] = np.nan

    return stack


def test_an_annulus_without_values_gives_nan_bands_and_no_warning():
    stack = _stack()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        band = _profile_band(stack)

    for values in (band.p16, band.p50, band.p84):
        assert np.isnan(values[2])
        assert np.all(np.isfinite(np.delete(values, 2)))


def test_the_other_annuli_keep_the_percentiles_of_nanpercentile():
    stack = _stack()
    band = _profile_band(stack)
    columns = [0, 1, 3, 4, 5]
    expected = np.nanpercentile(stack[:, columns], [16.0, 50.0, 84.0], axis=0)

    np.testing.assert_array_equal(band.p16[columns], expected[0])
    np.testing.assert_array_equal(band.p50[columns], expected[1])
    np.testing.assert_array_equal(band.p84[columns], expected[2])


def test_a_stack_without_any_value_gives_nan_everywhere():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        band = _profile_band(np.full((5, 3), np.nan))

    assert np.all(np.isnan(band.p50))
