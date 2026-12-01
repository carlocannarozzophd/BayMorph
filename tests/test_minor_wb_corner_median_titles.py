"""Writing the medians on a corner plot keeps the title of the figure."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from baymorph.plotting.corner import corner_plot  # noqa: E402
from baymorph.plotting.style import computer_modern_text  # noqa: E402

LABELS = ["flux", "re", "n"]
TITLE = "galaxy | Single Sersic"


def _samples() -> np.ndarray:
    rng = np.random.default_rng(7)

    return rng.normal(size=(3, 500)) + np.asarray([[10.0], [5.0], [3.0]])


@pytest.mark.parametrize("write_medians", [True, False])
def test_the_given_title_is_the_only_figure_text(write_medians: bool) -> None:
    figure, _, _ = corner_plot(
        _samples(), parameter_labels=LABELS, title=TITLE, write_medians=write_medians
    )

    try:
        assert [text.get_text() for text in figure.texts] == [
            computer_modern_text(TITLE)
        ]
    finally:
        plt.close(figure)


def test_medians_without_a_title_write_no_figure_title() -> None:
    samples = _samples()
    figure, axes, _ = corner_plot(samples, parameter_labels=LABELS, write_medians=True)

    try:
        assert figure.texts == []

        # The summaries stay on their own diagonal panels.
        for index in range(len(LABELS)):
            median = f"{np.median(samples[index]):.3f}"

            assert axes[index, index].get_title().startswith(f"${median}_")
    finally:
        plt.close(figure)
