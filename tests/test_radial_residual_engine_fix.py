"""The radial residual panel keeps every annulus, whatever the sign of the data."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from baymorph.analysis.radial_profiles import (  # noqa: E402
    radial_bins,
    radial_profile_from_image,
    radial_profile_statistics_from_image,
)
from baymorph.plotting.radial import plot_radial_profile_diagnostics  # noqa: E402

SIZE = 201
CENTRE = 100.0


def _residual_points(axis) -> tuple[np.ndarray, np.ndarray]:
    """Radii and values of the observed-median residuals drawn on an axis.

    A residual beyond the axis range is drawn on the edge with its sign.
    """
    radii = []
    values = []

    for line in axis.lines:
        is_point = line.get_marker() == "o"
        is_edge = (
            line.get_marker() in ("^", "v")
            and line.get_markeredgecolor() == "royalblue"
        )

        if is_point or is_edge:
            x, y = line.get_data()
            radii.append(np.asarray(x, dtype=float))
            values.append(np.asarray(y, dtype=float))

    return np.concatenate(radii), np.concatenate(values)


def test_a_correct_model_gives_outer_residuals_of_both_signs() -> None:
    """On pure noise the outer residuals are centred on zero and all drawn."""
    yy, xx = np.indices((SIZE, SIZE), dtype=float)
    truth = 50.0 * np.exp(-np.hypot(xx - CENTRE, yy - CENTRE) / 6.0)
    edges = radial_bins(
        0.5 * SIZE,
        mode="fixed",
        dr=1.0,
        min_pixels=50,
        log_n_bins=40,
        axis_ratio=1.0,
    )
    model = radial_profile_from_image(
        truth, center_x=CENTRE, center_y=CENTRE, radii=edges
    )

    annuli = 0
    drawn = 0
    positive = 0

    for seed in range(4):
        data = truth + np.random.default_rng(100 + seed).normal(0.0, 1.0, truth.shape)
        statistics = radial_profile_statistics_from_image(
            data, center_x=CENTRE, center_y=CENTRE, radii=edges
        )
        figure, (_, residual_axis) = plot_radial_profile_diagnostics(
            radius=statistics.radius,
            profile_data=statistics.median,
            profile_model=model,
            profile_data_p16=statistics.p16,
            profile_data_p84=statistics.p84,
            profile_data_mean=statistics.mean,
        )
        radii, residuals = _residual_points(residual_axis)
        plt.close(figure)

        outer = radii > 60.0
        annuli += int(np.sum(statistics.radius > 60.0))
        drawn += int(np.sum(outer))
        positive += int(np.sum(residuals[outer] > 0.0))

    # Every outer annulus is drawn, and the signs are balanced within three
    # binomial standard deviations (before the fix: half of the annuli were
    # missing and 99 % of the drawn ones were positive).
    assert drawn == annuli
    assert abs(positive - 0.5 * drawn) <= 3.0 * np.sqrt(0.25 * drawn)


def test_the_residual_range_is_set_where_the_model_exceeds_the_noise() -> None:
    """The outer noise does not compress the residuals of the bright annuli."""
    yy, xx = np.indices((SIZE, SIZE), dtype=float)
    truth = 50.0 * np.exp(-np.hypot(xx - CENTRE, yy - CENTRE) / 6.0)
    edges = radial_bins(
        0.5 * SIZE,
        mode="fixed",
        dr=1.0,
        min_pixels=50,
        log_n_bins=40,
        axis_ratio=1.0,
    )
    data = truth + np.random.default_rng(7).normal(0.0, 1.0, truth.shape)
    statistics = radial_profile_statistics_from_image(
        data, center_x=CENTRE, center_y=CENTRE, radii=edges
    )
    model = radial_profile_from_image(
        truth, center_x=CENTRE, center_y=CENTRE, radii=edges
    )

    figure, (_, residual_axis) = plot_radial_profile_diagnostics(
        radius=statistics.radius,
        profile_data=statistics.median,
        profile_model=model,
        profile_data_p16=statistics.p16,
        profile_data_p84=statistics.p84,
    )
    lower, upper = residual_axis.get_ylim()
    plt.close(figure)

    bright = model > 0.5 * (statistics.p84 - statistics.p16)
    reach = np.max(statistics.radius[bright])
    inner = statistics.radius <= reach
    expected = 1.05 * np.max(
        np.abs((statistics.median[inner] - model[inner]) / model[inner])
    )

    assert upper == -lower
    assert np.isclose(upper, expected)


def test_without_pixel_ranges_the_range_follows_the_scatter_of_the_medians() -> None:
    """Without pixel ranges the outer noise still does not set the range."""
    yy, xx = np.indices((SIZE, SIZE), dtype=float)
    truth = 50.0 * np.exp(-np.hypot(xx - CENTRE, yy - CENTRE) / 6.0)
    edges = radial_bins(
        0.5 * SIZE,
        mode="fixed",
        dr=1.0,
        min_pixels=50,
        log_n_bins=40,
        axis_ratio=1.0,
    )
    data = truth + np.random.default_rng(7).normal(0.0, 1.0, truth.shape)
    statistics = radial_profile_statistics_from_image(
        data, center_x=CENTRE, center_y=CENTRE, radii=edges
    )
    model = radial_profile_from_image(
        truth, center_x=CENTRE, center_y=CENTRE, radii=edges
    )

    figure, (_, residual_axis) = plot_radial_profile_diagnostics(
        radius=statistics.radius,
        profile_data=statistics.median,
        profile_model=model,
    )
    lower, upper = residual_axis.get_ylim()
    plt.close(figure)

    scatter = 1.4826 * np.median(np.abs(statistics.median - model))
    reach = np.max(statistics.radius[model > 10.0 * scatter])
    inner = statistics.radius <= reach
    expected = 1.05 * np.max(
        np.abs((statistics.median[inner] - model[inner]) / model[inner])
    )

    assert upper == -lower
    assert np.isclose(upper, expected)
    assert upper < 1.0
