"""The rejection of a sky kernel says which of the two usual causes it sees."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.core.correlated_noise import calibrate_correlated_gaussian_noise

SIZE = 300


def _smoothed(field: np.ndarray, sigma: float) -> np.ndarray:
    """Return a field smoothed by a Gaussian of ``sigma`` pixels (periodic)."""
    fy = np.fft.fftfreq(field.shape[0])[:, None]
    fx = np.fft.fftfreq(field.shape[1])[None, :]
    gain = np.exp(-2.0 * (np.pi * sigma) ** 2 * (fx**2 + fy**2))

    return np.fft.ifft2(np.fft.fft2(field) * gain).real


@pytest.mark.parametrize("seed", [0, 1])
def test_band_limited_noise_is_named_and_field_separation_is_not_advised(seed):
    rng = np.random.default_rng(seed)
    sky = _smoothed(rng.normal(size=(SIZE, SIZE)), 0.8)

    with pytest.raises(ValueError) as error:
        calibrate_correlated_gaussian_noise(sky, np.ones(sky.shape, dtype=bool))

    message = str(error.value)

    assert "not positive definite" in message
    assert "consistent with zero" in message
    assert "band-limited noise" in message
    assert "does not help here" in message


@pytest.mark.parametrize("seed", [100, 101])
def test_a_large_scale_field_is_named_and_field_separation_is_advised(seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    field = 0.5 * np.sin(2.0 * np.pi * x / 60.0) * np.cos(2.0 * np.pi * y / 80.0)
    sky = rng.normal(size=(SIZE, SIZE)) + field

    with pytest.raises(ValueError) as error:
        calibrate_correlated_gaussian_noise(sky, np.ones(sky.shape, dtype=bool))

    message = str(error.value)

    assert "still correlated beyond the kernel" in message
    assert "sky_correlation: field_separated" in message
    assert "band-limited" not in message
