"""A truth marker never changes the axis limits of a corner plot."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from baymorph.plotting.corner import corner_plot  # noqa: E402

LABELS = ["flux", "re", "n"]
TRUTH_COLOR = "darkorange"


def _samples(n_sets: int) -> np.ndarray:
    rng = np.random.default_rng(7)
    centres = np.asarray([10.0, 0.0, 3.0])
    widths = np.asarray([1.0, 0.3, 0.5])

    return centres[None, :, None] + widths[None, :, None] * rng.normal(
        size=(n_sets, 3, 2000)
    )


def _limits(figure, axes) -> dict[tuple[int, int], tuple]:
    """Return the drawn limits of every panel of the lower triangle."""
    figure.canvas.draw()

    return {
        (i, j): (axes[i, j].get_xlim(), axes[i, j].get_ylim() if i != j else None)
        for i in range(len(LABELS))
        for j in range(i + 1)
    }


@pytest.mark.parametrize("n_sets", [1, 2])
@pytest.mark.parametrize(
    "truths",
    [[18.0, 0.0, 3.0], [10.0, 0.0, 6.0], [-4.0, 5.0, -9.0], [10.0, 0.1, 3.0]],
    ids=["x-only", "y-only", "all-outside", "all-inside"],
)
def test_truths_leave_every_panel_with_the_limits_of_the_samples(
    n_sets: int, truths: list[float]
) -> None:
    samples = _samples(n_sets)

    plain, plain_axes, _ = corner_plot(samples, parameter_labels=LABELS)
    marked, marked_axes, _ = corner_plot(
        samples, parameter_labels=LABELS, truths=truths
    )

    try:
        assert _limits(marked, marked_axes) == _limits(plain, plain_axes)
    finally:
        plt.close(plain)
        plt.close(marked)


def test_the_columns_share_the_range_of_the_diagonal_with_a_missed_truth() -> None:
    samples = _samples(1)
    figure, axes, _ = corner_plot(
        samples, parameter_labels=LABELS, truths=[18.0, 0.0, 6.0]
    )

    try:
        figure.canvas.draw()

        for column in range(len(LABELS)):
            values = samples[0, column]
            limits = axes[column, column].get_xlim()

            # The limits hold the samples and the contours, and nothing more: a
            # contour goes beyond the samples by less than a tenth of their range.
            room = 0.1 * np.ptp(values)
            assert values.min() - room < limits[0] <= values.min()
            assert values.max() <= limits[1] < values.max() + room

            for row in range(column, len(LABELS)):
                assert axes[row, column].get_xlim() == limits

            for left in range(column):
                assert axes[column, left].get_ylim() == limits

        # The markers are still drawn, clipped by the limits of the samples.
        drawn = [
            line
            for axis in figure.axes
            for line in axis.lines
            if line.get_color() == TRUTH_COLOR
        ]
        assert len(drawn) == 9
    finally:
        plt.close(figure)
