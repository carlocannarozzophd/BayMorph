"""The residual panel of the radial profile, in units of the error of each point."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
from scipy.signal import fftconvolve

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

import baymorph.pipeline.radial_profile as radial_pipeline  # noqa: E402
from baymorph.analysis.radial_profiles import (  # noqa: E402
    elliptical_annulus_indices,
    radial_profile_from_image,
    radial_residual_from_image,
)
from baymorph.pipeline.real_fit import _make_model_factory  # noqa: E402
from baymorph.plotting.radial import plot_radial_profile_diagnostics  # noqa: E402
from baymorph.results.fit import RealFitProducts  # noqa: E402
from baymorph.simulation.psf import GaussianPSF  # noqa: E402

CENTRE = {"x0": 119.6, "y0": 120.3, "background_level": 0.0}
DISC = {"flux": 2.6e4, "re": 28.0, "n": 1.0, "q": 0.35, "theta": 0.6}
BULGE_AND_DISC = {
    "flux_bulge": 9.0e3,
    "re_bulge": 5.0,
    "n_bulge": 3.0,
    "q_bulge": 0.85,
    "theta_bulge": -0.4,
    "flux_disk": 2.6e4,
    "re_disk": 28.0,
    "q_disk": 0.35,
    "theta_disk": 0.6,
}
RING = {
    "flux_ring": 1.8e3,
    "r_ring": 45.0,
    "sigma_ring": 4.0,
    "q_ring": 0.42,
    "theta_ring": 0.5,
}
GALAXIES = {
    "single_sersic": DISC | CENTRE,
    "bulge_disk": BULGE_AND_DISC | CENTRE,
    "bulge_disk_ring": BULGE_AND_DISC | RING | CENTRE,
}
SHAPE = (241, 241)
SKY = 0.35
GAIN = 5.0


def _smoothing(width: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the kernel that correlates white noise, and the correlation it gives.

    The noise keeps its variance. A zero width leaves the noise white.
    """
    if width == 0.0:
        return np.ones((1, 1)), np.ones((1, 1))

    offsets = np.arange(-4, 5)
    profile = np.exp(-0.5 * (offsets / width) ** 2)
    kernel = np.outer(profile, profile)
    kernel /= np.sqrt(np.sum(kernel**2))
    correlation = fftconvolve(kernel, kernel[::-1, ::-1])

    return kernel, correlation / correlation[8, 8]


def _diagnose(
    monkeypatch,
    tmp_path,
    data: np.ndarray,
    *,
    model: str,
    parameters: dict[str, float],
    correlation: np.ndarray,
    sky: float = SKY,
    gain: float | None = GAIN,
    fwhm: float = 3.0,
    radial: dict | None = None,
    samples: np.ndarray | None = None,
):
    """Draw the profile of an image on a known model; return the fit and the axes."""
    products = SimpleNamespace(
        prepared_data=data, fitting_mask=np.zeros(data.shape, dtype=bool)
    )
    state = SimpleNamespace(
        noise=np.full(data.shape, sky),
        correlation_kernel=correlation,
        effective_gain=SimpleNamespace(value=gain),
    )
    drawn = []

    def replace(name, value):
        monkeypatch.setattr(radial_pipeline, name, value, raising=False)

    replace("load_image_preparation_products", lambda config: products)
    replace("prepare_real_fit_likelihood_state", lambda config, products: state)
    replace("_save_figure", lambda figure, *args, **kwargs: drawn.append(figure))
    empty = np.zeros(data.shape)
    fit = RealFitProducts(
        posterior=None,
        best_parameters=parameters,
        best_model_image=empty,
        residual=empty,
        norm_residual=empty,
        chi2=0.0,
        ndof=1,
        reduced_chi2=0.0,
        model_name=model,
    )

    if samples is not None:
        fit.posterior = SimpleNamespace(
            parameter_names=list(parameters), equal_weight_samples=samples
        )

    config = {
        "object": {"name": "case"},
        "data": {
            "image_path": str(tmp_path / "image.fits"),
            "target_position": {"x": 120.0, "y": 120.0},
        },
        "outputs": {"root": str(tmp_path / "runs")},
        "psf": {"type": "gaussian", "gaussian": {"fwhm": fwhm}},
        "fit": {"models": [model]},
        "diagnostics": {"radial_profile": {"dr": 3.0} if radial is None else radial},
    }
    bands = radial_pipeline.run_radial_profile_diagnostics(config, fit)
    plt.close(drawn[0])

    return fit, drawn[0].axes, bands


def _points(axis, marker: str, colour: str) -> np.ndarray:
    """Return the radius and the height of the points drawn, triangles included."""
    lines = [
        line
        for line in axis.lines
        if line.get_marker() == marker
        or line.get_marker() in ("^", "v")
        and colour in (line.get_markerfacecolor(), line.get_markeredgecolor())
    ]
    points = np.concatenate([np.asarray(line.get_data()) for line in lines], axis=1)

    return points[:, np.argsort(points[0])]


@pytest.mark.parametrize("width", [0.0, 0.6], ids=["white", "correlated"])
@pytest.mark.parametrize("model", GALAXIES)
def test_the_residuals_of_a_correct_model_scatter_about_zero_by_their_errors(
    tmp_path, monkeypatch, model: str, width: float
) -> None:
    """The medians and the means, at every radius, for the true parameters.

    The noise has the sky and the Poisson variance of the galaxy, and the
    neighbouring pixels of the correlated one have a correlation of 0.45.
    """
    parameters = GALAXIES[model]
    galaxy = _make_model_factory(model, GaussianPSF(fwhm=3.0))(**parameters).render(
        SHAPE
    )
    scale = np.sqrt(SKY**2 + np.clip(galaxy, 0.0, None) / GAIN)
    kernel, correlation = _smoothing(width)
    rng = np.random.default_rng(20261222)
    drawn = {"median": [], "mean": []}

    for _ in range(12):
        noise = fftconvolve(rng.normal(size=(249, 249)), kernel, mode="same")
        _, (_, axis), _ = _diagnose(
            monkeypatch,
            tmp_path,
            galaxy + scale * noise[4:-4, 4:-4],
            model=model,
            parameters=parameters,
            correlation=correlation,
        )
        drawn["median"].append(_points(axis, "o", "royalblue")[1])
        drawn["mean"].append(_points(axis, "D", "darkorange")[1])

    for values in drawn.values():
        values = np.array(values)
        assert values.shape == (12, 41)
        # 492 points: their root mean square is known within 3 per cent, and
        # that of a third of them within 6.
        assert np.sqrt(np.mean(values**2)) == pytest.approx(1.0, abs=0.12)

        for third in np.array_split(values, 3, axis=1):
            assert np.sqrt(np.mean(third**2)) == pytest.approx(1.0, abs=0.2)
            assert abs(np.mean(third)) < 4.0 / np.sqrt(third.size)

        # No annulus departs from zero in all the images.
        assert np.max(np.abs(np.mean(values, axis=0))) < 4.5 / np.sqrt(12)


def test_a_missing_component_shows(tmp_path, monkeypatch) -> None:
    """The single Sérsic profile nearest to a bulge and a disc, without noise.

    Its parameters are those of a least-squares fit to the image.
    """
    galaxy = _make_model_factory("bulge_disk", GaussianPSF(fwhm=3.0))(
        **GALAXIES["bulge_disk"]
    ).render(SHAPE)
    nearest = {"flux": 35659.0, "re": 21.39, "n": 1.955, "q": 0.43, "theta": 0.589}
    drawn = {}

    for model, parameters in (
        ("bulge_disk", GALAXIES["bulge_disk"]),
        ("single_sersic", nearest | CENTRE | {"background_level": -0.028}),
    ):
        _, (_, axis), _ = _diagnose(
            monkeypatch,
            tmp_path,
            galaxy,
            model=model,
            parameters=parameters,
            correlation=_smoothing(0.6)[1],
        )
        drawn[model] = [
            np.abs(_points(axis, "o", "royalblue")[1]),
            np.abs(_points(axis, "D", "darkorange")[1]),
        ]

    assert np.max(drawn["bulge_disk"]) < 1.0e-6

    for heights in drawn["single_sersic"]:
        assert np.max(heights) > 5.0
        assert np.sum(heights > 3.0) >= 10


def test_an_annulus_of_one_pixel_has_an_error(tmp_path, monkeypatch) -> None:
    """The scatter of one pixel is zero: it gave a division by zero.

    The galaxy of ``configs/simulated_galaxy.yaml``, whose first annulus holds
    the central pixel alone.
    """
    parameters = {
        "flux": 2.0e4,
        "re": 6.0,
        "n": 2.0,
        "q": 0.75,
        "theta": np.radians(25.0),
        "x0": 100.0,
        "y0": 100.0,
        "background_level": 0.0,
    }
    best = np.array(list(parameters.values()))
    galaxy = _make_model_factory("single_sersic", GaussianPSF(fwhm=2.0))(
        **parameters
    ).render((201, 201))
    data = galaxy + np.random.default_rng(42).normal(0.0, 20.0, galaxy.shape)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fit, (_, axis), _ = _diagnose(
            monkeypatch,
            tmp_path,
            data,
            model="single_sersic",
            parameters=parameters,
            correlation=np.ones((1, 1)),
            sky=20.0,
            gain=None,
            fwhm=2.0,
            radial={},
            samples=best * (1.0 + 0.001 * np.arange(-2, 3)[:, None]),
        )

    radius, heights = _points(axis, "o", "royalblue")

    assert radius[0] == 0.5
    assert radius.size == fit.radius.size == 101
    assert heights[0] == pytest.approx(
        (data - galaxy)[100, 100] / (np.sqrt(0.5 * np.pi) * 20.0)
    )


def test_the_errors_are_those_of_the_correlated_noise_of_the_pixels() -> None:
    """Against the sums over all the pairs of pixels, one pair at a time."""
    rng = np.random.default_rng(3)
    residual = rng.normal(size=(14, 17))
    residual[6, 9] = np.nan
    noise = rng.uniform(0.5, 2.0, residual.shape)
    mask = rng.random(residual.shape) < 0.1
    _, kernel = _smoothing(0.6)
    kernel = kernel[5:12, 6:11]
    ellipse = {
        "center_x": 8.3,
        "center_y": 6.6,
        "axis_ratio": 0.6,
        "position_angle": 0.4,
        "mask": mask,
    }
    radii = np.array([0.0, 2.0, 5.0, 9.0, 40.0, 50.0])
    measured = radial_residual_from_image(
        residual, radii=radii, noise=noise, correlation_kernel=kernel, **ellipse
    )
    annuli = elliptical_annulus_indices(residual.shape, radii, **ellipse)

    for index, annulus in enumerate(annuli[:4]):
        y, x = np.unravel_index(annulus, residual.shape)
        y, x = np.array([(i, j) for i, j in zip(y, x) if (i, j) != (6, 9)]).T
        dy, dx = y[:, None] - y, x[:, None] - x
        near = (np.abs(dy) <= 3) & (np.abs(dx) <= 2)
        rho = np.zeros(dy.shape)
        rho[near] = kernel[3 + dy[near], 2 + dx[near]]
        s = noise[y, x]

        assert measured.median[index] == np.median(residual[y, x])
        assert measured.mean[index] == pytest.approx(np.mean(residual[y, x]))
        assert measured.mean_error[index] == pytest.approx(np.sqrt(s @ rho @ s) / s.size)
        assert measured.median_error[index] == pytest.approx(
            np.sqrt(np.sum(np.arcsin(rho))) / np.sum(1.0 / s)
        )

    # No pixel lies in the last annulus.
    assert annuli[4].size == 0
    assert np.isnan(
        [
            measured.median[4],
            measured.mean[4],
            measured.median_error[4],
            measured.mean_error[4],
        ]
    ).all()


def test_the_errors_of_independent_pixels_are_the_usual_ones() -> None:
    measured = radial_residual_from_image(
        np.zeros((41, 41)), 20.0, 20.0, np.array([0.0, 15.0]), noise=np.full((41, 41), 2)
    )
    pixels = np.sum(np.hypot(*(np.indices((41, 41)) - 20)) < 15.0)

    assert measured.mean_error[0] == pytest.approx(2.0 / np.sqrt(pixels))
    assert measured.median_error[0] == pytest.approx(
        np.sqrt(0.5 * np.pi) * 2.0 / np.sqrt(pixels)
    )


def test_a_noise_or_a_kernel_of_another_shape_is_refused() -> None:
    arguments = (np.zeros((9, 9)), 4.0, 4.0, np.array([0.0, 3.0]))

    with pytest.raises(ValueError, match="noise must have the same shape"):
        radial_residual_from_image(*arguments, noise=np.ones((9, 8)))

    with pytest.raises(ValueError, match="odd sides"):
        radial_residual_from_image(
            *arguments, noise=np.ones((9, 9)), correlation_kernel=np.ones((3, 2))
        )


def test_the_band_is_that_of_the_model_measured_as_the_residual_of_the_data(
    tmp_path, monkeypatch
) -> None:
    """Three samples: the best model, and the two with 2 % more or less light."""
    model, parameters = "bulge_disk", GALAXIES["bulge_disk"]
    galaxy = _make_model_factory(model, GaussianPSF(fwhm=3.0))(**parameters).render(
        SHAPE
    )
    samples = np.array([list(parameters.values())] * 3)
    fluxes = [name.startswith("flux") for name in parameters]
    samples[0, fluxes] *= 0.98
    samples[2, fluxes] *= 1.02
    fit, (_, axis), bands = _diagnose(
        monkeypatch,
        tmp_path,
        galaxy,
        model=model,
        parameters=parameters,
        correlation=np.ones((1, 1)),
        samples=samples,
    )
    light = radial_profile_from_image(
        galaxy,
        center_x=parameters["x0"],
        center_y=parameters["y0"],
        radii=np.append(np.arange(0.0, 120.5, 3.0), 120.5),
        axis_ratio=parameters["q_disk"],
        position_angle=parameters["theta_disk"],
    )
    # The 16th percentile of three values lies 0.68 of a step below the middle.
    expected = 0.68 * 0.02 * light

    np.testing.assert_allclose(bands.residual.p84, expected, rtol=1.0e-6)
    np.testing.assert_allclose(bands.residual.p16, -expected, rtol=1.0e-6)
    np.testing.assert_allclose(bands.residual.p50, 0.0, atol=1.0e-9)

    vertices = axis.collections[-1].get_paths()[0].vertices
    top = expected / fit.profile_residual.median_error
    assert np.max(vertices[:, 1]) == pytest.approx(np.max(top))
    assert np.min(vertices[:, 1]) == pytest.approx(-np.max(top))


def test_the_band_of_the_posterior_stands_out_from_that_of_one_unit(
    tmp_path, monkeypatch
) -> None:
    """Also in black and white: two greys of a contrast below 1.5 look the same."""
    model, parameters = "single_sersic", GALAXIES["single_sersic"]
    _, (upper, axis), _ = _diagnose(
        monkeypatch,
        tmp_path,
        np.zeros(SHAPE),
        model=model,
        parameters=parameters,
        correlation=np.ones((1, 1)),
        samples=np.array([list(parameters.values())] * 3),
    )
    unit = axis.patches[0].get_facecolor()
    band = axis.collections[-1].get_facecolor()[0]
    handles, _ = upper.get_legend_handles_labels()
    named = [h.get_facecolor()[0] for h in handles if hasattr(h, "get_facecolor")]
    np.testing.assert_array_equal(named, [band, unit])

    def luminance(grey: float) -> float:
        """Relative luminance of a grey of the sRGB space."""
        return ((grey + 0.055) / 1.055) ** 2.4

    # In the panel the band lies on that of one unit, in the legend on white.
    for under in (unit[0], 1.0):
        drawn = band[3] * band[0] + (1.0 - band[3]) * under
        contrast = (luminance(unit[0]) + 0.05) / (luminance(drawn) + 0.05)
        assert contrast > 1.5


def test_the_figure_of_a_fit_shows_the_same_residuals_as_the_saved_one(
    tmp_path, monkeypatch
) -> None:
    model, parameters = "bulge_disk", GALAXIES["bulge_disk"]
    galaxy = _make_model_factory(model, GaussianPSF(fwhm=3.0))(**parameters).render(
        SHAPE
    )
    fit, (_, saved), _ = _diagnose(
        monkeypatch,
        tmp_path,
        galaxy + np.random.default_rng(5).normal(0.0, SKY, SHAPE),
        model=model,
        parameters=parameters,
        correlation=np.ones((1, 1)),
    )
    figure, (upper, axis) = fit.radial_profile()

    try:
        assert axis.get_ylabel() == saved.get_ylabel() == r"$\Delta I / \sigma$"
        np.testing.assert_array_equal(
            _points(axis, "o", "royalblue"), _points(saved, "o", "royalblue")
        )
        # The upper panel of this figure has no means, nor has the lower one.
        assert not [line for line in axis.lines if line.get_marker() == "D"]
        figure.canvas.draw()
        # The legend is drawn beside the panel, over no data point.
        legend = upper.get_legend().get_window_extent()
        assert legend.x0 >= upper.get_window_extent().x1
    finally:
        plt.close(figure)


def test_a_residual_of_other_annuli_is_refused() -> None:
    radius = np.arange(1.0, 6.0)
    residual = radial_residual_from_image(
        np.zeros((9, 9)), 4.0, 4.0, np.array([0.0, 2.0, 4.0]), noise=np.ones((9, 9))
    )

    with pytest.raises(ValueError, match="profile_residual must match"):
        plot_radial_profile_diagnostics(
            radius, np.exp(-radius), np.exp(-radius), profile_residual=residual
        )
