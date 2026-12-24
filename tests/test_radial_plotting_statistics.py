"""Tests for observed radial-profile summary plotting."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from baymorph.analysis.radial_profiles import RadialResidual
from baymorph.plotting.radial import (
    plot_radial_profile_diagnostics,
)
from baymorph.plotting.style import InnerLocator


def test_radial_plot_accepts_observed_percentiles_and_mean():
    radius = np.asarray(
        [
            1.0,
            2.0,
            3.0,
        ]
    )

    median = np.asarray(
        [
            10.0,
            5.0,
            2.0,
        ]
    )

    model = np.asarray(
        [
            9.5,
            5.2,
            2.1,
        ]
    )

    p16 = np.asarray(
        [
            8.0,
            4.0,
            1.5,
        ]
    )

    p84 = np.asarray(
        [
            12.0,
            6.0,
            2.7,
        ]
    )

    mean = np.asarray(
        [
            10.5,
            5.1,
            2.2,
        ]
    )

    fig, axes = plot_radial_profile_diagnostics(
        radius=radius,
        profile_data=median,
        profile_model=model,
        profile_data_p16=p16,
        profile_data_p84=p84,
        profile_data_mean=mean,
    )

    assert len(
        axes
    ) == 2

    assert (
        axes[
            1
        ].get_xlabel()
        == r"$R_{\rm ell}\,[\mathrm{pix}]$"
    )

    plt.close(
        fig
    )


RADIUS = np.arange(1.0, 9.0)
MODEL = 10.0 ** (2.0 - 0.5 * RADIUS)
RING = 10.0 ** (1.0 - 3.0 * (RADIUS - 3.0) ** 2)
"""A ring at three pixels, which falls to 1e-74 of a unit at eight."""
RESIDUAL = RadialResidual(0.0 * MODEL, 0.0 * MODEL, 0.1 * MODEL, 0.08 * MODEL)


@pytest.fixture
def draw():
    """Return a function that draws a galaxy with a ring and closes the figure."""
    figures = []

    def plot(data=MODEL, **options):
        figure, axes = plot_radial_profile_diagnostics(
            RADIUS,
            data,
            MODEL,
            component_profiles={
                "bulge": 0.3 * MODEL,
                "disk": 0.7 * MODEL,
                "point_source": RING,
            },
            **options,
        )
        figures.append(figure)

        return axes

    yield plot

    for figure in figures:
        plt.close(figure)


def _component_colors(axis) -> dict[str, str]:
    return {
        line.get_label(): line.get_color()
        for line in axis.lines
        if line.get_label() in ("Bulge", "Disk", "Point source")
    }


def test_a_component_keeps_its_colour_whatever_the_noise_does(draw):
    """The marker of a median at or below zero took the next colour."""
    negative = np.where(RADIUS > 7.0, -1.0, MODEL)
    expected = {"Bulge": "#d62728", "Disk": "#9467bd", "Point source": "#bcbd22"}

    assert _component_colors(draw()[0]) == expected
    assert _component_colors(draw(negative)[0]) == expected


def test_a_faint_component_does_not_set_the_range_of_the_panel(draw):
    """It leaves the panel one dex below the faintest median and the model."""
    # The model goes from 1.5 to -2 dex: the margin above it is that of an axis
    # which ends at -3, not at the -74 dex of the ring.
    assert draw()[0].get_ylim() == pytest.approx((-3.0, 1.5 + 0.05 * 4.5))
    # The faintest median lies one dex below the model.
    fainter = np.where(RADIUS > 7.0, 0.1 * MODEL, MODEL)
    assert draw(fainter)[0].get_ylim()[0] == pytest.approx(-4.0)


def test_a_bar_without_a_lower_logarithm_goes_down_to_the_edge(draw):
    """The noisiest annuli would otherwise look the most precise."""
    low = np.where(RADIUS > 6.0, -1.0, 0.5 * MODEL)
    axis = draw(profile_data_p16=low, profile_data_p84=2.0 * MODEL)[0]
    bars = {
        segment[0, 0]: np.sort(segment[:, 1])
        for container in axis.containers
        for collection in container[2]
        for segment in collection.get_segments()
    }

    assert sorted(bars) == RADIUS.tolist()

    for radius, (bottom, top) in bars.items():
        model = 2.0 - 0.5 * radius
        edge = axis.get_ylim()[0] if radius > 6.0 else model + np.log10(0.5)
        assert bottom == pytest.approx(edge)
        assert top == pytest.approx(model + np.log10(2.0))


def test_the_legend_names_the_components_and_the_band_of_one_unit(draw):
    labels = draw(profile_residual=RESIDUAL)[0].get_legend_handles_labels()[1]

    assert {"Bulge", "Disk", "Point source", r"$\pm 1\,\sigma$"} <= set(labels)
    # Without errors the lower panel has no such band.
    assert r"$\pm 1\,\sigma$" not in draw()[0].get_legend_handles_labels()[1]


def test_the_ticks_of_the_two_panels_stay_away_from_their_common_edge(draw):
    axes = draw(profile_residual=RESIDUAL)

    for axis in axes:
        lower, upper = axis.get_ylim()
        ticks = axis.get_yticks()
        margin = 0.1 * (upper - lower)

        assert len(ticks) >= 2
        assert np.all((ticks >= lower + margin) & (ticks <= upper - margin))


def _residual(median, mean=None) -> RadialResidual:
    """Return residuals of the given heights, in units of errors of one count."""
    median = np.asarray(median, dtype=float)
    mean = median if mean is None else np.asarray(mean, dtype=float)

    return RadialResidual(median, mean, np.ones(8), np.ones(8))


@pytest.mark.parametrize("largest", [3.5, -4.1, 9.9, 30.0])
def test_the_farthest_residual_is_drawn_whole(draw, largest: float):
    """It was cut in half by the frame of the panel."""
    heights = [0.3, -0.8, 1.2, largest, 0.0, 0.4, -0.2, 0.1]
    axis = draw(profile_residual=_residual(heights), profile_data_mean=MODEL)[1]
    axis.figure.canvas.draw()
    frame = axis.get_window_extent()
    points = [line for line in axis.lines if line.get_marker() in ("o", "D", "^", "v")]

    assert sum(line.get_xdata().size for line in points) == 16

    for line in points:
        size = line.get_markersize() + line.get_markeredgewidth()
        radius = 0.5 * size * axis.figure.dpi / 72.0
        height = axis.transData.transform(line.get_xydata())[:, 1]
        assert np.all(height - radius >= frame.y0)
        assert np.all(height + radius <= frame.y1)


def test_a_residual_beyond_ten_units_keeps_the_marks_of_its_point(draw):
    """The triangle of the mean covered that of the median, with the same marks."""
    medians = [0.0, 12.0, 11.0, 2.0, -40.0, 1.0, 0.0, -1.0]
    means = [0.0, 13.0, 9.0, 2.0, -50.0, 1.0, 0.0, -1.0]
    upper, axis = draw(
        profile_residual=_residual(medians, means), profile_data_mean=MODEL
    )
    points = {
        (line.get_marker(), line.get_markerfacecolor()): line
        for line in axis.lines
        if line.get_marker() in ("^", "v")
    }

    assert set(points) == {(m, c) for m in "^v" for c in ("royalblue", "none")}

    for colour, above in (("royalblue", [2.0, 3.0]), ("none", [2.0])):
        up, down = points["^", colour], points["v", colour]
        assert up.get_xdata().tolist() == above
        assert down.get_xdata().tolist() == [5.0]
        assert set(up.get_ydata()) == {10.0}
        assert set(down.get_ydata()) == {-10.0}

    # The mean lies on the median, and leaves it in sight.
    assert (
        points["^", "none"].get_markersize() < points["^", "royalblue"].get_markersize()
    )
    handles, labels = upper.get_legend_handles_labels()
    named = handles[labels.index(r"Residual beyond $10\,\sigma$")]
    assert named.get_markerfacecolor() == "royalblue"
    assert named.get_markersize() == points["^", "royalblue"].get_markersize()
    # No triangle when every residual has its place.
    labels = draw(profile_residual=_residual([9.0] * 8))[0].get_legend_handles_labels()[1]
    assert not [label for label in labels if label.startswith("Residual beyond")]


def test_the_residuals_have_a_tick_at_one_unit_and_labels_of_whole_units(draw):
    """The labels were -1.5, 0.0 and 1.5 for most correct models."""
    for largest in np.arange(0.5, 12.0, 0.5):
        axis = draw(profile_residual=_residual([largest] + [0.0] * 7))[1]
        limit = 1.15 * min(max(largest, 3.0), 10.0)
        major, minor = axis.get_yticks(), axis.get_yticks(minor=True)

        assert axis.get_ylim() == pytest.approx((-limit, limit))
        assert len(major) >= 3
        assert np.all(major == np.round(major))
        # Matplotlib leaves out the minor ticks that fall on major ones.
        ticks = np.concatenate((major, minor))
        assert all(np.any(np.isclose(ticks, unit)) for unit in (-1.0, 0.0, 1.0))
        plt.close(axis.figure)


def test_an_inner_locator_always_leaves_two_ticks():
    """The minor ticks are drawn between them."""
    rng = np.random.default_rng(8)

    for _ in range(500):
        lower = rng.uniform(-100.0, 100.0)
        upper = lower + 10.0 ** rng.uniform(-3.0, 5.0)
        ticks = InnerLocator(5).tick_values(lower, upper)

        assert 2 <= len(ticks) <= 5
