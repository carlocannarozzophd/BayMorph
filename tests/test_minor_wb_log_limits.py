"""The limits of the log image panels scale with the units of the image."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from baymorph.plotting.images import (  # noqa: E402
    _log_limits,
    plot_log_data_model_residual,
    plot_log_image,
)

SCALES = [1.0, 1.0e-3, 1.0e-6]


def _radius(size: int) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    centre = (size - 1) / 2.0

    return np.hypot(x - centre, y - centre)


def _galaxy(noise: bool) -> np.ndarray:
    """Return an exponential profile of peak 100, in counts."""
    image = 100.0 * np.exp(-_radius(61) / 5.0)

    if noise:
        image = image + np.random.default_rng(1).normal(0.0, 1.0, image.shape)

    return image


def _psf() -> np.ndarray:
    kernel = np.exp(-0.5 * (_radius(25) / 2.0) ** 2)

    return kernel / kernel.sum()


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize(
    "image",
    [_galaxy(noise=False), _galaxy(noise=True), _psf()],
    ids=["noiseless", "noisy", "psf"],
)
def test_the_limits_scale_with_the_image(image: np.ndarray, scale: float) -> None:
    vmin, vmax = _log_limits(image)
    scaled_vmin, scaled_vmax = _log_limits(scale * image)

    assert scaled_vmin == pytest.approx(scale * vmin, rel=1e-12)
    assert scaled_vmax == pytest.approx(scale * vmax, rel=1e-12)
    assert 0.0 < vmin < vmax


def test_the_lower_limit_is_floored_relative_to_the_upper_limit() -> None:
    six_dex = 1.0e4 * np.exp(-_radius(101) / 5.07)
    vmin, vmax = _log_limits(six_dex)

    assert vmax == pytest.approx(np.percentile(six_dex, 99.9), rel=1e-12)
    assert vmin == pytest.approx(1.0e-4 * vmax, rel=1e-12)

    noisy = _galaxy(noise=True)
    positive = noisy[noisy > 0]
    vmin, vmax = _log_limits(noisy)

    assert vmin == pytest.approx(np.percentile(positive, 0.5), rel=1e-12)
    assert vmin > 1.0e-4 * vmax


def _displayed(axis) -> np.ndarray:
    """Return the normalized values an image panel displays."""
    image = axis.images[0]

    return np.asarray(image.norm(image.get_array()), dtype=float)


@pytest.mark.parametrize("noise", [False, True])
def test_an_image_in_small_units_is_displayed_like_the_same_in_counts(
    noise: bool,
) -> None:
    image = _galaxy(noise)
    counts_figure, counts_axis = plot_log_image(image)
    small_figure, small_axis = plot_log_image(1.0e-6 * image)

    try:
        counts = _displayed(counts_axis)
        small = _displayed(small_axis)

        assert isinstance(small_axis.images[0].norm, LogNorm)
        assert np.unique(np.round(small, 9)).size > 100
        np.testing.assert_allclose(small, counts, rtol=0.0, atol=1e-9)
    finally:
        plt.close(counts_figure)
        plt.close(small_figure)


def test_the_data_and_model_panels_in_small_units_are_not_uniform() -> None:
    data = 1.0e-6 * _galaxy(noise=True)
    model = 1.0e-6 * _galaxy(noise=False)
    figure, axes = plot_log_data_model_residual(data, model)

    try:
        for axis in axes[:2]:
            assert np.unique(np.round(_displayed(axis), 9)).size > 100
    finally:
        plt.close(figure)


def test_an_image_without_positive_pixels_gets_unit_limits() -> None:
    assert _log_limits(-np.ones((4, 4)), np.full((2, 2), np.nan)) == (1.0e-4, 1.0)


@pytest.mark.parametrize("relative_floor", [0.0, 1.0, -1.0e-4, np.nan])
def test_a_relative_floor_outside_the_unit_interval_is_refused(
    relative_floor: float,
) -> None:
    with pytest.raises(ValueError, match="relative_floor"):
        _log_limits(np.ones((3, 3)), relative_floor=relative_floor)
