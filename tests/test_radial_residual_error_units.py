"""The radial residual panel in units of the error of each annulus median."""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from baymorph.analysis.radial_profiles import (  # noqa: E402
    radial_bins,
    radial_profile_from_image,
    radial_profile_statistics_from_image,
)
from baymorph.pipeline.radial_profile import _median_standard_error  # noqa: E402
from baymorph.plotting.radial import plot_radial_profile_diagnostics  # noqa: E402

SIZE = 201
CENTRE = 100.0


def _median_points(axis) -> np.ndarray:
    """Values of the observed-median residuals, those on the edges included."""
    values = []

    for line in axis.lines:
        is_point = line.get_marker() == "o"
        is_edge = (
            line.get_marker() in ("^", "v")
            and line.get_markeredgecolor() == "royalblue"
        )

        if is_point or is_edge:
            values.append(np.asarray(line.get_data()[1], dtype=float))

    return np.concatenate(values)


def test_the_median_error_is_the_asymptotic_error_of_a_median():
    statistics = SimpleNamespace(
        n_pixels=np.array([100, 400, 0]),
        p16=np.array([-1.0, -2.0, 0.0]),
        p84=np.array([1.0, 2.0, 0.0]),
    )

    error = _median_standard_error(statistics)

    assert np.allclose(error[:2], np.sqrt(0.5 * np.pi) * np.array([0.1, 0.1]))
    assert np.isnan(error[2])


def test_a_correct_model_scatters_within_a_few_errors_at_every_radius():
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
    data = truth + np.random.default_rng(11).normal(0.0, 1.0, truth.shape)
    statistics = radial_profile_statistics_from_image(
        data, center_x=CENTRE, center_y=CENTRE, radii=edges
    )

    figure, (profile_axis, residual_axis) = plot_radial_profile_diagnostics(
        radius=statistics.radius,
        profile_data=statistics.median,
        profile_model=model,
        profile_data_p16=statistics.p16,
        profile_data_p84=statistics.p84,
        profile_data_mean=statistics.mean,
        profile_data_error=_median_standard_error(statistics),
    )
    residuals = _median_points(residual_axis)
    label = residual_axis.get_ylabel()
    lower, upper = residual_axis.get_ylim()
    figure.canvas.draw()
    legend_box = profile_axis.get_legend().get_window_extent()
    axis_box = profile_axis.get_window_extent()
    plt.close(figure)

    error = _median_standard_error(statistics)
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = (statistics.median - model) / error
    valid = np.isfinite(expected) & np.isfinite(model) & (model > 0.0)
    outer = valid & (statistics.radius > 20.0)

    assert label == r"$\Delta I / \sigma$"
    assert upper >= 3.5 and lower == -upper
    # Every annulus is drawn, on the panel or on its edges.
    assert residuals.size == int(np.sum(valid))
    # The inner annuli carry the light gradient in their pixel scatter, so
    # the check looks where the noise dominates: there the residuals of a
    # correct model are a few errors at most, and of both signs.
    assert np.all(np.abs(expected[outer]) < 5.0)
    assert 0.2 < np.mean(expected[outer] > 0.0) < 0.8
    # The legend is drawn beside the panel, over no data point.
    assert legend_box.x0 >= axis_box.x1
