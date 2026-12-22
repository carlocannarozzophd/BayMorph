"""The contours of the corner plot are those of the posterior.

They hold the shares of the samples that they state, in the region of highest
density: its area and its reach are compared with the exact ones of a Gaussian
posterior, also for strongly correlated parameters. They close inside the
panel, except at a bound of the prior that the posterior presses on.
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from scipy.special import erf  # noqa: E402

import baymorph.pipeline.corner as corner_pipeline  # noqa: E402
from baymorph.plotting.corner import corner_plot  # noqa: E402
from baymorph.results.fit import RealFitProducts  # noqa: E402
from baymorph.results.inference import InferenceResult  # noqa: E402
from baymorph.results.samples import PosteriorSamples  # noqa: E402

STATED = [0.6827, 0.9545, 0.9973]
"""Probability within 1, 2 and 3 standard deviations of a Gaussian."""

COVARIANCE = [[1.0, 0.6], [0.6, 1.0]]

BOUND = [(-8.0, 0.0), None]
"""Prior of the posterior pressed on a bound: the first parameter ends at 0."""


def _posterior(shape: str, size: int = 4000) -> np.ndarray:
    """Return samples of a two-dimensional posterior, one row per sample."""
    rng = np.random.default_rng(20261222)

    if shape == "gaussian":
        return rng.multivariate_normal([0.0, 0.0], COVARIANCE, size)

    if shape == "pressed on a bound":
        # The prior ends at zero, where the posterior has its maximum.
        samples = rng.multivariate_normal([0.0, 0.0], COVARIANCE, 4 * size)
        return samples[samples[:, 0] < 0.0][:size]

    if shape == "banana":
        x = rng.normal(size=size)
        return np.column_stack([x, x**2 + 0.5 * rng.normal(size=size)])

    first = rng.normal(0.0, 0.3, (size, 2))
    second = rng.normal(3.0, 0.5, (size, 2))
    return np.where(rng.random(size)[:, None] < 0.3, first, second)


def _weighted(shape: str, size: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Return the Gaussian, whole or cut at its maximum, as weighted samples."""
    rng = np.random.default_rng(3)
    upper = 0.0 if shape == "pressed on a bound" else 4.0
    samples = rng.uniform([-4.0, -4.0], [upper, 4.0], (size, 2))
    distance = np.einsum("ij,jk,ik->i", samples, np.linalg.inv(COVARIANCE), samples)

    return samples, np.exp(-0.5 * distance)


def _inside(outline: Path, samples: np.ndarray) -> np.ndarray:
    """Return which samples lie in a drawn region, the holes left out."""
    crossings = np.zeros(len(samples), dtype=int)

    for piece in outline.to_polygons(closed_only=False):
        if len(piece) > 2:
            crossings += Path(piece).contains_points(samples)

    return crossings % 2 == 1


def _regions(axis) -> list[list[Path]]:
    """Return the filled bands of each sample set, from the innermost."""
    return [
        list(item.get_paths())[::-1]
        for item in axis.collections
        if getattr(item, "filled", False)
    ]


def _shares(bands: list[Path], samples: np.ndarray, weights=None) -> list[float]:
    """Return the share of the weight inside each contour that is drawn."""
    weights = np.ones(len(samples)) if weights is None else weights
    within = np.cumsum([_inside(band, samples) for band in bands], axis=0) > 0

    return [float(weights[row].sum() / weights.sum()) for row in within]


SHAPES = ("gaussian", "pressed on a bound", "banana", "two modes")


def _bounds(shape: str):
    return BOUND if shape == "pressed on a bound" else None


@pytest.mark.parametrize("shape", SHAPES)
def test_the_contours_hold_the_stated_shares(shape: str) -> None:
    samples = _posterior(shape)
    figure, axes, _ = corner_plot(samples.T, bounds=_bounds(shape))

    try:
        (bands,) = _regions(axes[1, 0])
        assert _shares(bands, samples) == pytest.approx(STATED, abs=0.005)
    finally:
        plt.close(figure)


def test_any_level_states_its_probability() -> None:
    samples = _posterior("gaussian")
    figure, axes, _ = corner_plot(samples.T, sigma=[1.5, 0.5])

    try:
        (bands,) = _regions(axes[1, 0])
        assert _shares(bands, samples) == pytest.approx(
            erf(np.array([0.5, 1.5]) / np.sqrt(2.0)), abs=0.005
        )
    finally:
        plt.close(figure)


@pytest.mark.parametrize("shape", ["gaussian", "pressed on a bound"])
def test_the_contours_of_weighted_samples_hold_the_shares_of_the_weight(
    shape: str,
) -> None:
    samples, weights = _weighted(shape)
    figure, axes, drawn = corner_plot(
        samples.T, weights=weights, bounds=_bounds(shape)
    )

    try:
        (bands,) = _regions(axes[1, 0])
        assert _shares(bands, samples, weights) == pytest.approx(STATED, abs=0.01)
        posterior = PosteriorSamples(samples, weights, ["x", "y"])
        np.testing.assert_array_equal(drawn[0].T, posterior.equal_weight_samples)
    finally:
        plt.close(figure)


def _fit(samples: np.ndarray, weights: np.ndarray, **diagnostics) -> RealFitProducts:
    """Return the products of a fit of which only the posterior matters."""
    image = np.zeros((2, 2))

    return RealFitProducts(
        posterior=InferenceResult(
            posterior=PosteriorSamples(samples, weights, ["n", "re"]),
            diagnostics=diagnostics,
        ),
        best_parameters={},
        best_model_image=image,
        residual=image,
        norm_residual=image,
        chi2=0.0,
        ndof=1,
        reduced_chi2=0.0,
        model_name="single_sersic",
    )


def test_the_corner_plot_of_a_fit_states_the_weighted_posterior() -> None:
    samples, weights = _weighted("pressed on a bound")
    fit = _fit(samples, weights, prior_bounds={"n": [-8.0, 0.0]})
    figure, axes, _ = fit.corner()

    try:
        (bands,) = _regions(axes[1, 0])
        assert _shares(bands, samples, weights) == pytest.approx(STATED, abs=0.01)
        # The fit gives the bound of its prior, and the densest region ends on it.
        assert bands[0].vertices[:, 0].max() == 0.0
        assert axes[1, 0].get_xlim()[1] == 0.0
    finally:
        plt.close(figure)

    # The bounds given in the call take the place of those of the fit.
    figure, axes, _ = fit.corner(bounds=None)

    try:
        assert axes[1, 0].get_xlim()[1] > 0.0
    finally:
        plt.close(figure)


def test_the_corner_workflow_passes_the_bounds_that_the_fit_records(
    tmp_path, monkeypatch
) -> None:
    captured = {}

    def fake_corner_plot(**kwargs):
        captured.update(kwargs)
        figure = plt.figure()
        figure.savefig = lambda *args, **options: None

        return figure, None, None

    monkeypatch.setattr(corner_pipeline, "corner_plot", fake_corner_plot)
    config = {
        "object": {"name": "case"},
        "data": {"image_path": str(tmp_path / "image.fits")},
        "outputs": {"root": str(tmp_path / "runs")},
    }
    samples, weights = _weighted("pressed on a bound")
    corner_pipeline.run_corner_diagnostics(
        config, _fit(samples, weights, prior_bounds={"n": [-8.0, 0.0]})
    )

    assert captured["bounds"] == [[-8.0, 0.0], None]
    assert "periods" not in captured


def _area(outline: Path) -> float:
    """Return the area of a drawn region, on a fine grid of its box."""
    lower, upper = outline.vertices.min(axis=0), outline.vertices.max(axis=0)
    ticks = (np.arange(400) + 0.5) / 400
    unit = np.stack(np.meshgrid(ticks, ticks), axis=-1).reshape(-1, 2)

    return float(
        np.mean(_inside(outline, lower + unit * (upper - lower)))
        * np.prod(upper - lower)
    )


@pytest.mark.parametrize("correlation", [0.0, 0.6, 0.95, -0.95, 0.98])
def test_the_regions_of_a_gaussian_are_those_of_highest_density(
    correlation: float,
) -> None:
    """An ellipse of known area, which reaches 1.52 and 2.49 along a parameter.

    The region of highest density of probability ``P`` ends at the squared
    distance ``d2 = -2 log(1 - P)`` from the centre: its area is
    ``pi d2 sqrt(1 - correlation^2)`` and its reach ``sqrt(d2)`` standard
    deviations. Smoothed by a round kernel, the first region at a correlation
    of 0.95 would have 1.20 times this area and 0.79 of this reach.
    """
    covariance = [[1.0, correlation], [correlation, 1.0]]
    rng = np.random.default_rng(20261222)
    samples = rng.multivariate_normal([0.0, 0.0], covariance, 4000)
    figure, axes, _ = corner_plot(samples.T, density1d="hist")

    try:
        ((first, second, _),) = _regions(axes[1, 0])
    finally:
        plt.close(figure)

    distance = -2.0 * np.log(1.0 - np.array(STATED[:2]))
    exact = np.pi * distance * np.sqrt(1.0 - correlation**2)
    # The second region is drawn as a band around the first.
    areas = [_area(first), _area(first) + _area(second)]
    reach = [0.5 * np.ptp(one.vertices, axis=0) for one in (first, second)]

    np.testing.assert_allclose(areas, exact, rtol=0.07)
    np.testing.assert_allclose(reach, np.sqrt(distance)[:, None] * [1, 1], rtol=0.08)


def test_two_modes_are_not_stretched_along_the_line_that_joins_them() -> None:
    """Each is round, and the correlation of all the samples is 0.98."""
    rng = np.random.default_rng(1)
    modes = rng.normal(0.0, 1.0, (2, 4000, 2)) + np.array([[[0.0]], [[14.0]]])
    figure, axes, _ = corner_plot(modes.reshape(-1, 2).T, density1d="hist")

    try:
        ((innermost, *_),) = _regions(axes[1, 0])
        pieces = innermost.to_polygons()
    finally:
        plt.close(figure)

    assert len(pieces) == 2

    for piece in pieces:
        along, across = (np.ptp(piece @ [1.0, sign]) for sign in (1.0, -1.0))
        assert along / across == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_contour_ends_on_the_edge_of_the_panel_only_at_a_bound(shape: str) -> None:
    samples = _posterior(shape)
    figure, axes, _ = corner_plot(samples.T, bounds=_bounds(shape))

    try:
        (bands,) = _regions(axes[1, 0])
        limits = np.array([axes[1, 0].get_xlim(), axes[1, 0].get_ylim()])
    finally:
        plt.close(figure)

    for band in bands:
        for column, (lower, upper) in enumerate(limits):
            values = band.vertices[:, column]
            pressed = shape == "pressed on a bound" and column == 0
            assert values.min() > lower
            assert values.max() == 0.0 if pressed else values.max() < upper

    # The panels hold every sample.
    assert np.all(limits[:, 0] <= samples.min(axis=0))
    assert np.all(limits[:, 1] >= samples.max(axis=0))


def test_a_ridge_keeps_its_direction_where_it_meets_a_bound() -> None:
    """Cut at its maximum, a ridge ends on the bound symmetrically about 0.

    There the first region of a Gaussian of correlation 0.95 goes from -0.473 to
    0.473, 1.515 times the width of the second parameter at a fixed first one.
    With a mirror image of the samples beyond the bound it would go from -0.64
    to 0.36.
    """
    rng = np.random.default_rng(0)
    ridge = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.95], [0.95, 1.0]], 16000)
    samples = ridge[ridge[:, 0] < 0.0]
    figure, axes, _ = corner_plot(samples.T, bounds=BOUND, density1d="hist")

    try:
        ((innermost, *_),) = _regions(axes[1, 0])
    finally:
        plt.close(figure)

    ends = innermost.vertices[innermost.vertices[:, 0] == 0.0, 1]
    exact = np.sqrt(-2.0 * np.log(1.0 - STATED[0]) * (1.0 - 0.95**2))

    assert ends.min() == pytest.approx(-exact, abs=0.05)
    assert ends.max() == pytest.approx(exact, abs=0.05)


def test_the_curve_of_one_parameter_keeps_its_height_at_a_bound() -> None:
    """The density exp(x) of a parameter with the upper bound 0 is 1 there."""
    x = -np.random.default_rng(4).exponential(size=20000)
    y = np.random.default_rng(5).normal(size=20000)
    heights = {}

    for name, bounds in (("bound", [(-20.0, 0.0), None]), ("none", None)):
        figure, axes, _ = corner_plot(np.stack([x, y]), bounds=bounds)
        curve = axes[0, 0].lines[0].get_xydata()
        heights[name] = float(np.interp(0.0, *curve.T))
        plt.close(figure)

        # The curve is a density: the area under it is 1.
        assert np.trapezoid(curve[:, 1], curve[:, 0]) == pytest.approx(1.0, abs=0.01)

    assert heights["bound"] == pytest.approx(1.0, abs=0.1)
    # Without the bound the curve goes on beyond it, from half that height.
    assert heights["none"] == pytest.approx(0.5, abs=0.1)


def test_the_panels_of_a_parameter_share_their_limits() -> None:
    rng = np.random.default_rng(6)
    samples = np.column_stack(
        [_posterior("two modes"), rng.normal(size=4000), rng.exponential(size=4000)]
    )
    figure, axes, _ = corner_plot(
        samples.T, bounds=[None, None, None, (0.0, 50.0)], truths=[90.0, 0.0, 0.0, 1.0]
    )

    try:
        for column in range(4):
            shared = axes[column, column].get_xlim()
            assert shared[0] <= samples[:, column].min()
            assert shared[1] >= samples[:, column].max()

            for row in range(column + 1, 4):
                assert axes[row, column].get_xlim() == shared

            for left in range(column):
                assert axes[column, left].get_ylim() == shared
    finally:
        plt.close(figure)


@pytest.mark.parametrize(
    ("bounds", "message"),
    [
        ([None], "`bounds` length must match"),
        ([(1.0, 0.0), None], "a lower and an upper bound, in this order"),
        ([None, (0.0, np.nan)], "a lower and an upper bound, in this order"),
    ],
)
def test_the_bounds_are_checked(bounds, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        corner_plot(_posterior("gaussian", 100).T, bounds=bounds)


def test_a_region_is_drawn_where_its_samples_are() -> None:
    """Two round modes near opposite corners of a square of side 100."""
    rng = np.random.default_rng(5)
    modes = rng.normal(0.0, 2.5, (2, 20000, 2)) + np.array([[[12.0]], [[88.0]]])
    samples = np.concatenate([modes.reshape(-1, 2), [[0.0, 0.0], [100.0, 100.0]]])
    figure, axes, _ = corner_plot(samples.T, smooth_2d=1.0, density1d="hist")

    try:
        ((innermost, *_),) = _regions(axes[1, 0])
        middles = sorted(
            tuple(0.5 * (piece.min(axis=0) + piece.max(axis=0)))
            for piece in innermost.to_polygons()
        )
        np.testing.assert_allclose(middles, [(12.0, 12.0), (88.0, 88.0)], atol=0.35)
    finally:
        plt.close(figure)


def test_each_sample_set_has_its_own_levels() -> None:
    sets = [_posterior("banana"), _posterior("two modes")]
    figure, axes, _ = corner_plot(np.stack([one.T for one in sets]))

    try:
        for samples, bands in zip(sets, _regions(axes[1, 0]), strict=True):
            assert _shares(bands, samples) == pytest.approx(STATED, abs=0.005)
    finally:
        plt.close(figure)


def test_a_posterior_of_few_distinct_samples_is_drawn() -> None:
    """Its levels coincide, which Matplotlib would refuse."""
    samples = np.repeat([[0.0, 0.0], [1.0, 2.0], [2.0, 1.0]], [98, 1, 1], axis=0)
    figure, axes, _ = corner_plot(samples.T, smooth_2d=0.0)

    try:
        assert len(_regions(axes[1, 0])) == 1
    finally:
        plt.close(figure)


def test_the_weights_are_checked() -> None:
    samples = _posterior("gaussian", 100)

    with pytest.raises(ValueError, match="one value per sample"):
        corner_plot(samples.T, weights=np.ones(99))
