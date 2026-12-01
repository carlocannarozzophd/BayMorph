"""The radial-profile figure refuses a profile that is not one-dimensional."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from baymorph.plotting.radial import plot_radial_profile_diagnostics  # noqa: E402

RADIUS = np.asarray([1.0, 2.0, 3.0])
DATA = np.asarray([10.0, 5.0, 2.0])
MODEL = np.asarray([9.5, 5.2, 2.1])


@pytest.mark.parametrize(
    ("position", "value", "shape"),
    [
        (0, None, "()"),
        (1, None, "()"),
        (2, None, "()"),
        (0, 2.0, "()"),
        (0, np.asarray([]), "(0,)"),
        (2, np.ones((3, 1)), "(3, 1)"),
    ],
)
def test_a_missing_or_malformed_profile_is_refused(
    position: int, value, shape: str
) -> None:
    arguments = [RADIUS, DATA, MODEL]
    arguments[position] = value
    name = ("radius", "profile_data", "profile_model")[position]
    figures = plt.get_fignums()

    with pytest.raises(
        ValueError, match=rf"{name} must be a non-empty one-dim"
    ) as error:
        plot_radial_profile_diagnostics(*arguments)

    assert str(error.value).endswith(f"got shape {shape}.")
    assert plt.get_fignums() == figures


def test_all_profiles_missing_is_refused() -> None:
    with pytest.raises(ValueError, match="radius must be a non-empty"):
        plot_radial_profile_diagnostics(None, None, None)


def test_matching_shapes_are_still_required() -> None:
    with pytest.raises(ValueError, match="matching shapes"):
        plot_radial_profile_diagnostics(RADIUS, DATA[:2], MODEL)


def test_one_measured_bin_is_drawn() -> None:
    figure, (profile_axis, _) = plot_radial_profile_diagnostics(
        RADIUS[:1], DATA[:1], MODEL[:1]
    )

    try:
        assert any(len(line.get_xdata()) == 1 for line in profile_axis.lines)
    finally:
        plt.close(figure)
