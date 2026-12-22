"""The corner median of a periodic parameter is taken on its branch."""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PathCollection  # noqa: E402

import baymorph.pipeline.corner as corner_pipeline  # noqa: E402
from baymorph.pipeline.multi_observation_config import (  # noqa: E402
    build_multi_observation_parameter_layout,
)
from baymorph.plotting.corner import (  # noqa: E402
    corner_plot,
    erf_sigma_to_percentiles,
)
from baymorph.results.fit import RealFitProducts  # noqa: E402
from baymorph.results.inference import InferenceResult  # noqa: E402
from baymorph.results.samples import PosteriorSamples  # noqa: E402

HALF = np.pi / 2.0
PERIOD = {"period": np.pi, "lower": -HALF}
LABELS = ["flux", "theta"]


def _straddling(centre: float = HALF + 0.02, size: int = 2000) -> np.ndarray:
    """A linear flux and a position angle near pi/2, wrapped into the prior."""
    rng = np.random.default_rng(11)
    flux = 10.0 + rng.normal(size=size)
    theta = np.mod(centre + 0.15 * rng.normal(size=size) + HALF, np.pi) - HALF

    return np.vstack([flux, theta])


def _branch_summary(theta: np.ndarray) -> tuple[float, float, float]:
    """Return the median and the one-sigma offsets, unwrapped by hand."""
    unwrapped = np.where(theta < 0.0, theta + np.pi, theta)
    median = float(np.median(unwrapped))
    lower, upper = erf_sigma_to_percentiles(1.0)
    below = median - float(np.percentile(unwrapped, 100 * lower))
    above = float(np.percentile(unwrapped, 100 * upper)) - median

    return (median - np.pi if median >= HALF else median), below, above


def _title(median: float, below: float, above: float) -> str:
    return f"${median:.3f}_{{-{below:.3f}}}^{{+{above:.3f}}}$"


def _dashed(axis) -> list[float]:
    """Return the positions of the dashed median lines of a diagonal panel."""
    return [
        float(line.get_xdata()[0])
        for line in axis.lines
        if line.get_linestyle() == "--"
    ]


def _cross(axis) -> tuple[float, float, list[float]]:
    """Return the median lines and the marker of a two-dimensional panel."""
    vertical = [line for line in axis.lines if list(line.get_ydata()) == [0, 1]]
    horizontal = [line for line in axis.lines if list(line.get_xdata()) == [0, 1]]
    (marker,) = [item for item in axis.collections if isinstance(item, PathCollection)]

    return (
        float(vertical[0].get_xdata()[0]),
        float(horizontal[0].get_ydata()[0]),
        [float(value) for value in np.asarray(marker.get_offsets())[0]],
    )


def test_a_straddling_angle_has_its_median_and_title_on_the_branch() -> None:
    samples = _straddling()
    median, below, above = _branch_summary(samples[1])

    # The linear median lies far from the posterior, between its two ends.
    assert abs(median - np.median(samples[1])) > 0.1

    figure, axes, _ = corner_plot(
        samples, parameter_labels=LABELS, write_medians=True, periods=[None, PERIOD]
    )

    try:
        title = axes[1, 1].get_title()
        assert title.startswith(f"${median:.3f}_")
        assert title == _title(median, below, above)

        (dashed,) = _dashed(axes[1, 1])
        assert dashed == pytest.approx(median, abs=1e-12)

        x_line, y_line, marker = _cross(axes[1, 0])
        assert x_line == np.median(samples[0])
        assert y_line == pytest.approx(median, abs=1e-12)
        assert marker == pytest.approx([np.median(samples[0]), median], abs=1e-12)
    finally:
        plt.close(figure)


def test_a_linear_column_is_unchanged_bit_for_bit() -> None:
    samples = _straddling()
    flux = samples[0]
    lower, upper = erf_sigma_to_percentiles(1.0)
    median = float(np.median(flux))
    expected = _title(
        median,
        median - float(np.percentile(flux, 100 * lower)),
        float(np.percentile(flux, 100 * upper)) - median,
    )

    drawn = {}

    # The ends of the range of a periodic parameter are the bounds of its prior.
    for key, periods, bounds in (
        ("none", None, [None, (-HALF, HALF)]),
        ("all_linear", [None, None], [None, (-HALF, HALF)]),
        ("angle", [None, PERIOD], None),
    ):
        figure, axes, _ = corner_plot(
            samples,
            parameter_labels=LABELS,
            write_medians=True,
            periods=periods,
            bounds=bounds,
        )
        assert axes[1, 1].get_xlim() == (-HALF, HALF)
        drawn[key] = (
            axes[0, 0].get_title(),
            [line.get_xydata().tolist() for line in axes[0, 0].lines],
            _cross(axes[1, 0])[0],
            # The densities of the angle stay on the declared range.
            [line.get_xydata().tolist() for line in axes[1, 1].lines][0],
            [
                [path.vertices.tolist() for path in item.get_paths()]
                for item in axes[1, 0].collections
                if not isinstance(item, PathCollection)
            ],
            axes[1, 1].get_title(),
        )
        plt.close(figure)

    title, lines, x_line, _, _, _ = drawn["none"]
    assert title == expected
    assert lines[-1] == [[median, 0.0], [median, 1.0]]
    assert x_line == median

    assert drawn["all_linear"] == drawn["none"]
    assert drawn["angle"][:5] == drawn["none"][:5]
    assert drawn["angle"][5] != drawn["none"][5]


def test_several_sample_sets_have_their_own_branch() -> None:
    straddling = _straddling()
    inside = _straddling(centre=0.3)
    first, _, _ = _branch_summary(straddling[1])

    figure, axes, _ = corner_plot(
        np.stack([straddling, inside]),
        parameter_labels=LABELS,
        periods=[None, PERIOD],
    )

    try:
        assert _dashed(axes[1, 1]) == pytest.approx(
            [first, np.median(inside[1])], abs=1e-12
        )
    finally:
        plt.close(figure)


@pytest.mark.parametrize(
    ("periods", "match"),
    [
        ([PERIOD], "`periods` length"),
        ([None, {"period": np.pi}], "'period' and 'lower'"),
        ([None, (np.pi, -HALF)], "'period' and 'lower'"),
        ([None, {"period": 0.0, "lower": -HALF}], "finite and positive"),
        ([None, {"period": np.pi, "lower": np.nan}], "finite and positive"),
    ],
)
def test_the_periods_are_checked(periods, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        corner_plot(_straddling(), parameter_labels=LABELS, periods=periods)

    plt.close("all")


def _result(samples: np.ndarray, periodic: dict | None) -> InferenceResult:
    return InferenceResult(
        posterior=PosteriorSamples(
            samples=samples.T,
            weights=np.full(samples.shape[1], 1.0 / samples.shape[1]),
            parameter_names=LABELS,
        ),
        diagnostics={} if periodic is None else {"periodic_parameters": periodic},
    )


def _spy(monkeypatch) -> dict:
    """Draw with the real corner plot, keep the figure and skip the file."""
    captured = {}

    def spy(**kwargs):
        figure, axes, params = corner_plot(**kwargs)
        figure.savefig = lambda *args, **options: None
        captured.update(kwargs=kwargs, figure=figure, axes=axes)

        return figure, axes, params

    monkeypatch.setattr(corner_pipeline, "corner_plot", spy)
    monkeypatch.setattr(corner_pipeline.plt, "close", lambda figure: None)

    return captured


def test_the_corner_workflow_passes_the_recorded_periods(tmp_path, monkeypatch):
    config = {
        "object": {"name": "case"},
        "data": {
            "image_path": str(tmp_path / "image.fits"),
            "target_position": {"x": 20.0, "y": 20.0},
        },
        "outputs": {"root": str(tmp_path / "runs")},
    }
    result = _result(_straddling(), {"theta": PERIOD})
    median, _, _ = _branch_summary(result.equal_weight_samples[:, 1])
    captured = _spy(monkeypatch)

    corner_pipeline.run_corner_diagnostics(
        config, SimpleNamespace(model_name="single_sersic", posterior=result)
    )

    try:
        (dashed,) = _dashed(captured["axes"][1, 1])
        assert dashed == pytest.approx(median, abs=1e-12)
        assert captured["kwargs"]["periods"] == [None, PERIOD]
    finally:
        plt.close(captured["figure"])


def test_fit_corner_passes_the_recorded_periods_unless_given() -> None:
    samples = _straddling()
    median, below, above = _branch_summary(samples[1])
    fit = RealFitProducts(
        posterior=_result(samples, {"theta": PERIOD}),
        best_parameters={},
        best_model_image=np.zeros((2, 2)),
        residual=np.zeros((2, 2)),
        norm_residual=np.zeros((2, 2)),
        chi2=0.0,
        ndof=1,
        reduced_chi2=0.0,
    )
    equal_weight = fit.posterior.equal_weight_samples.T
    np.testing.assert_array_equal(equal_weight, samples)

    figure, axes, _ = fit.corner(write_medians=True)

    try:
        assert axes[1, 1].get_title() == _title(median, below, above)
    finally:
        plt.close(figure)

    figure, axes, _ = fit.corner(write_medians=True, periods=None)

    try:
        assert axes[1, 1].get_title().startswith(f"${np.median(samples[1]):.3f}_")
    finally:
        plt.close(figure)


def _joint_config(tmp_path) -> dict:
    """A joint fit with a hierarchical radius and a shared position angle."""
    uniform = {"type": "uniform", "lower": 1.0, "upper": 20.0}
    independent = {
        "coupling": "independent",
        "priors": {
            name: {"type": "uniform", "lower": -1.0, "upper": 1.0} for name in "gr"
        },
    }
    angle = {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"}

    return {
        "observations": {name: {"config_path": f"{name}.yaml"} for name in "gr"},
        "outputs": {"root": str(tmp_path / "runs"), "analysis_name": "joint"},
        "fit": {
            "models": ["single_sersic"],
            "multi_observation": {
                "parameters": {
                    "flux": independent,
                    "re": {"coupling": "hierarchical", "prior": uniform},
                    "n": {"coupling": "shared", "prior": uniform},
                    "q": {
                        "coupling": "shared",
                        "prior": {"type": "uniform", "lower": 0.3, "upper": 1.0},
                    },
                    "theta": {"coupling": "shared", "prior": angle},
                    "x0": {"coupling": "shared", "prior": uniform},
                    "y0": {"coupling": "shared", "prior": uniform},
                    "background_level": independent,
                }
            },
        },
    }


def test_the_joint_corner_keys_the_periods_by_the_drawn_columns(
    tmp_path, monkeypatch
) -> None:
    config = _joint_config(tmp_path)
    layout = build_multi_observation_parameter_layout(config)
    rng = np.random.default_rng(5)
    names = list(layout.parameter_set.names)
    cube = rng.uniform(size=(200, len(names)))
    result = InferenceResult(
        posterior=PosteriorSamples(
            samples=np.asarray([layout.parameter_set.transform(row) for row in cube]),
            weights=np.full(200, 1.0 / 200),
            parameter_names=names,
        ),
        diagnostics={"periodic_parameters": {"theta": PERIOD}},
    )
    captured = {}

    def fake_corner_plot(**kwargs):
        captured.update(kwargs)

        return SimpleNamespace(savefig=lambda *args, **options: None), None, None

    monkeypatch.setattr(corner_pipeline, "corner_plot", fake_corner_plot)
    monkeypatch.setattr(corner_pipeline.plt, "close", lambda figure: None)

    corner_pipeline.run_corner_diagnostics(
        config,
        SimpleNamespace(model_name="single_sersic", posterior=result),
        base_dir=tmp_path,
    )

    drawn = captured["parameter_labels"]
    assert "re__rho" in names and "re__g" in drawn and "re__rho" not in drawn
    assert captured["periods"] == [
        PERIOD if name == "theta" else None for name in drawn
    ]


def test_a_straddling_angle_is_shaded_at_both_ends_and_not_between() -> None:
    """The credible bands of a periodic column are taken on its branch.

    The interval crosses the end of the declared range, on which the density
    is drawn, so each band is shaded at both ends of the range and nowhere in
    the middle, where the posterior has no weight.
    """
    samples = _straddling()

    figure, axes, _ = corner_plot(
        samples, parameter_labels=LABELS, periods=[None, PERIOD]
    )

    try:
        bands = [
            path.vertices[:, 0]
            for item in axes[1, 1].collections
            if not isinstance(item, PathCollection)
            for path in item.get_paths()
            if len(path.vertices)
        ]
    finally:
        plt.close(figure)

    assert bands
    assert all(np.all(np.abs(x) > HALF - 0.6) for x in bands)
    assert any(np.all(x > 0.0) for x in bands)
    assert any(np.all(x < 0.0) for x in bands)


def test_the_band_selection_wraps_only_a_periodic_column() -> None:
    from baymorph.plotting.corner import _band_selection

    grid = np.linspace(-HALF, HALF, 7)

    linear = _band_selection(grid, -0.1, 0.1, None)
    assert linear.tolist() == [False, False, False, True, False, False, False]

    wrapped = _band_selection(grid, HALF - 0.1, HALF + 0.6, (np.pi, -HALF))
    assert wrapped.tolist() == [True, True, False, False, False, False, True]

    whole = _band_selection(grid, -2.0, 2.0, (np.pi, -HALF))
    assert whole.all()
