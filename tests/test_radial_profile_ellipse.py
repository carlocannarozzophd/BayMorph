"""The radial profile follows the ellipses of the component of the outskirts."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

import baymorph.pipeline.radial_profile as radial_pipeline  # noqa: E402
from baymorph.analysis.radial_profiles import (  # noqa: E402
    outskirts_light,
    radial_bins,
    radial_profile_from_image,
)
from baymorph.models import ComponentRoles  # noqa: E402
from baymorph.models.broken_exponential import BrokenExponentialComponent  # noqa: E402
from baymorph.models.builtin import EXPONENTIAL_HALF_LIGHT  # noqa: E402
from baymorph.pipeline.real_fit import _make_model_factory  # noqa: E402
from baymorph.plotting.radial import plot_radial_profile_diagnostics  # noqa: E402
from baymorph.results.fit import RealFitProducts  # noqa: E402
from baymorph.simulation.psf import GaussianPSF  # noqa: E402

SHAPE = (81, 91)
CENTRE = {"x0": 45.2, "y0": 39.7}
BULGE = {
    "flux_bulge": 300.0,
    "re_bulge": 1.5,
    "n_bulge": 1.0,
    "q_bulge": 0.9,
    "theta_bulge": -0.7,
}
DISK = {"flux_disk": 1.0e4, "re_disk": 12.0, "q_disk": 0.5, "theta_disk": 0.6}
BREAK = {"h_in_disk": 7.0, "h_out_disk": 3.0, "rb_disk": 30.0, "wb_disk": 2.0}
SMALL_BAR = {
    "flux_bar": 300.0,
    "a_bar": 8.0,
    "alpha_bar": 3.0,
    "c0_bar": 0.5,
    "q_bar": 0.4,
    "theta_bar": 1.4,
}
WIDE_RING = {
    "flux_ring": 200.0,
    "r_ring": 30.0,
    "sigma_ring": 3.0,
    "q_ring": 0.95,
    "theta_ring": 0.0,
}
WEAK_ARMS = {
    "amplitude_spiral": 0.05,
    "winding_spiral": 2.0,
    "phase_spiral": 0.0,
    "r_in_spiral": 5.0,
}
INCLINED_DISCS = {
    "double_sersic": DISK | {"n_disk": 1.0},
    "bulge_disk": DISK,
    "bulge_broken_disk": {k: DISK[k] for k in DISK if k != "re_disk"} | BREAK,
    "bulge_disk_bar": DISK | SMALL_BAR,
    "bulge_disk_ring": DISK | WIDE_RING,
    "bulge_disk_spiral": DISK | WEAK_ARMS,
}


BRIGHT_BULGE = {
    "flux_bulge": 9.5e3,
    "re_bulge": 9.0,
    "n_bulge": 4.0,
    "flux_disk": 5.0e2,
}
"""Bulge that outshines a larger disc at every radius of the image."""


def _parameters(model: str) -> dict[str, float]:
    """Return a galaxy whose disc, thin and inclined, gives nearly all the light."""
    return BULGE | INCLINED_DISCS[model] | CENTRE | {"background_level": 0.0}


def _disc_brightness(model: str, radius: np.ndarray) -> np.ndarray:
    """Return the brightness of the disc alone at a semi-major-axis radius."""
    if model == "bulge_broken_disk":
        return BrokenExponentialComponent(
            flux=DISK["flux_disk"],
            h_in=BREAK["h_in_disk"],
            h_out=BREAK["h_out_disk"],
            rb=BREAK["rb_disk"],
            wb=BREAK["wb_disk"],
            q=DISK["q_disk"],
            theta=0.0,
            x0=0.0,
            y0=0.0,
        ).surface_brightness(radius)

    scale = DISK["re_disk"] / EXPONENTIAL_HALF_LIGHT
    centre = DISK["flux_disk"] / (2.0 * np.pi * DISK["q_disk"] * scale**2)

    return centre * np.exp(-radius / scale)


def _config(tmp_path: Path, model: str, **changes) -> dict:
    return {
        "object": {"name": "case"},
        "data": {
            "image_path": str(tmp_path / "image.fits"),
            "target_position": {"x": 45.0, "y": 40.0},
        },
        "outputs": {"root": str(tmp_path / "runs")},
        "psf": {"type": "gaussian", "gaussian": {"fwhm": 2.0}},
        "fit": {"models": [model]},
        "diagnostics": {
            "posterior_profile_bands": False,
            "radial_profile": {"dr": 2.0},
        },
    } | changes


def _model(model: str, parameters: dict):
    return _make_model_factory(model, GaussianPSF(fwhm=2.0))(**parameters)


def _on_ellipses_of(component: str, parameters: dict) -> np.ndarray:
    """Return the profile of a double Sérsic on the ellipses of one component."""
    return radial_profile_from_image(
        _model("double_sersic", parameters).render(SHAPE),
        center_x=CENTRE["x0"],
        center_y=CENTRE["y0"],
        radii=radial_bins(0.5 * min(SHAPE), dr=2.0),
        axis_ratio=parameters[f"q_{component}"],
        position_angle=parameters[f"theta_{component}"],
    )


def _products(image: np.ndarray) -> SimpleNamespace:
    return SimpleNamespace(
        prepared_data=image, fitting_mask=np.zeros(image.shape, dtype=bool)
    )


WHITE_NOISE = SimpleNamespace(
    noise=np.ones(SHAPE), correlation_kernel=np.ones((1, 1)), effective_gain=None
)


def _measure(tmp_path, monkeypatch, model: str, parameters: dict) -> SimpleNamespace:
    """Draw the profile of the noiseless image of a galaxy on its own model."""
    monkeypatch.setattr(
        radial_pipeline,
        "load_image_preparation_products",
        lambda config: _products(_model(model, parameters).render(SHAPE)),
    )
    monkeypatch.setattr(
        radial_pipeline,
        "prepare_real_fit_likelihood_state",
        lambda config, products: WHITE_NOISE,
    )
    seen = SimpleNamespace(saved={}, plotted={})

    def plot(**kwargs):
        seen.plotted = kwargs
        figure = plt.figure()
        figure.savefig = lambda path, **options: seen.saved.update(options)

        return figure, None

    monkeypatch.setattr(radial_pipeline, "plot_radial_profile_diagnostics", plot)
    empty = np.zeros(SHAPE)
    seen.fit = RealFitProducts(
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
    radial_pipeline.run_radial_profile_diagnostics(
        _config(tmp_path, model), seen.fit
    )

    return seen


@pytest.mark.parametrize("model", INCLINED_DISCS)
def test_the_profile_of_an_inclined_disc_is_its_brightness_on_the_major_axis(
    tmp_path, monkeypatch, model: str
) -> None:
    """On circles the median is a third of it: they cross from bright to faint."""
    seen = _measure(tmp_path, monkeypatch, model, _parameters(model))
    disc = (seen.fit.radius > 10.0) & (seen.fit.radius < 18.0)

    assert disc.sum() == 4
    np.testing.assert_allclose(
        seen.fit.profile_data[disc],
        _disc_brightness(model, seen.fit.radius[disc]),
        rtol=0.05,
    )
    np.testing.assert_allclose(seen.fit.profile_model, seen.fit.profile_data)
    assert seen.plotted["ellipse_component"] == "disk"
    assert seen.saved["metadata"]["Title"] == (
        "Radial profile on the ellipses of component disk: center_x 45.2000, "
        "center_y 39.7000, axis_ratio 0.5000, position_angle 0.6000"
    )


def test_the_bulge_gives_the_ellipses_when_it_dominates_the_outskirts(
    tmp_path, monkeypatch
) -> None:
    """A disc may be larger and still too faint to be seen anywhere."""
    parameters = _parameters("double_sersic") | BRIGHT_BULGE
    seen = _measure(tmp_path, monkeypatch, "double_sersic", parameters)

    np.testing.assert_allclose(
        seen.fit.profile_data, _on_ellipses_of("bulge", parameters)
    )
    assert seen.plotted["ellipse_component"] == "bulge"
    assert "axis_ratio 0.9000, position_angle -0.7000" in (
        seen.saved["metadata"]["Title"]
    )


def test_a_model_of_one_component_is_measured_as_before(tmp_path, monkeypatch) -> None:
    parameters = {"flux": 1.0e4, "re": 12.0, "n": 1.0, "q": 0.5, "theta": 0.6}
    seen = _measure(
        tmp_path,
        monkeypatch,
        "single_sersic",
        parameters | CENTRE | {"background_level": 0.0},
    )
    disc = (seen.fit.radius > 10.0) & (seen.fit.radius < 18.0)

    np.testing.assert_allclose(
        seen.fit.profile_data[disc],
        _disc_brightness("bulge_disk", seen.fit.radius[disc]),
        rtol=0.05,
    )
    assert seen.plotted["component_profiles"] is None
    assert seen.plotted.get("ellipse_component") is None


def test_a_fit_draws_its_profile_with_the_name_of_the_component(
    tmp_path, monkeypatch
) -> None:
    seen = _measure(tmp_path, monkeypatch, "bulge_disk", _parameters("bulge_disk"))
    figure, axes = seen.fit.radial_profile()

    try:
        assert axes[1].get_xlabel().endswith(" (disk ellipses)")
    finally:
        plt.close(figure)


def test_each_image_of_a_joint_fit_takes_the_ellipses_of_its_own_outskirts(
    tmp_path, monkeypatch
) -> None:
    """The disc outshines the bulge in one band and not in the other."""
    images = {
        "g": _parameters("double_sersic"),
        "r": _parameters("double_sersic") | BRIGHT_BULGE,
    }
    problem = SimpleNamespace(
        parameter_names=["scale"],
        routed_parameters=lambda sample: images,
        representation_factory=SimpleNamespace(
            build=lambda name, parameters: _model("double_sersic", parameters)
        ),
    )
    context = SimpleNamespace(
        problem=problem,
        image_products={
            name: _products(_model("double_sersic", parameters).render(SHAPE))
            for name, parameters in images.items()
        },
        likelihood_states=dict.fromkeys(images, WHITE_NOISE),
    )
    monkeypatch.setattr(
        radial_pipeline,
        "_build_multi_observation_context",
        lambda config, base_dir: context,
    )
    plotted, saved = [], []

    def plot(**kwargs):
        plotted.append(kwargs)
        figure = plt.figure()
        figure.savefig = lambda path, **options: saved.append(options)

        return figure, None

    monkeypatch.setattr(radial_pipeline, "plot_radial_profile_diagnostics", plot)
    radial_pipeline.run_radial_profile_diagnostics(
        {
            "observations": {name: {"config_path": f"{name}.yaml"} for name in images},
            "fit": {"models": ["double_sersic"]},
            "outputs": {"root": str(tmp_path / "runs"), "analysis_name": "joint"},
            "diagnostics": {
                "posterior_profile_bands": False,
                "radial_profile": {"dr": 2.0},
            },
        },
        SimpleNamespace(
            model_name="double_sersic",
            best_parameters={"scale": 1.0},
            observations={
                name: SimpleNamespace(parameters=parameters)
                for name, parameters in images.items()
            },
        ),
        base_dir=tmp_path,
    )

    for one, name, component in zip(plotted, images, ("disk", "bulge"), strict=True):
        np.testing.assert_allclose(
            one["profile_data"], _on_ellipses_of(component, images[name])
        )
        assert one["ellipse_component"] == component

    assert "axis_ratio 0.5000, position_angle 0.6000" in saved[0]["metadata"]["Title"]
    assert "axis_ratio 0.9000, position_angle -0.7000" in saved[1]["metadata"]["Title"]


def test_the_outskirts_are_the_faintest_tenth_of_the_light() -> None:
    """20 bright pixels hold 90 units of light, and 80 faint ones 10 units."""
    inner, outer = np.zeros((10, 10)), np.zeros((10, 10))
    inner[4:6] = 4.5
    faint = inner == 0.0
    inner[faint] = 0.03125
    outer[faint] = 0.09375

    assert outskirts_light({"inner": inner, "outer": outer}) == {
        "inner": 0.25,
        "outer": 0.75,
    }


def test_a_model_without_light_has_no_outskirts() -> None:
    with pytest.raises(ValueError, match="no light on the image"):
        outskirts_light({"bulge": np.zeros((4, 4)), "disk": np.zeros((4, 4))})


def test_circles_never_stand_in_for_ellipses(monkeypatch) -> None:
    monkeypatch.setattr(
        radial_pipeline,
        "get_model",
        lambda name: SimpleNamespace(components=(ComponentRoles("star", "flux"),)),
    )

    with pytest.raises(ValueError, match="'star_only' declares no component"):
        radial_pipeline._profile_geometry(
            {"flux": 1.0, "x0": 5.0, "y0": 5.0}, "star_only", {}
        )


@pytest.mark.parametrize(
    ("component", "suffix"), [(None, ""), ("disk", " (disk ellipses)")]
)
def test_the_radius_axis_names_the_component(component, suffix: str) -> None:
    radius = np.arange(1.0, 6.0)
    figure, axes = plot_radial_profile_diagnostics(
        radius, np.exp(-radius), np.exp(-radius), ellipse_component=component
    )

    try:
        assert axes[1].get_xlabel() == r"$R_{\rm ell}\,[\mathrm{pix}]$" + suffix
    finally:
        plt.close(figure)


def test_the_saved_figure_holds_its_ellipses(tmp_path) -> None:
    path = tmp_path / "fits" / "radial_profile.png"
    annuli = {"center_x": 4.0, "center_y": 5.0, "axis_ratio": 0.5}
    radial_pipeline._save_figure(
        plt.figure(figsize=(1, 1)), path, component="disk", annuli=annuli
    )

    with Image.open(path) as image:
        assert image.text["Title"] == (
            "Radial profile on the ellipses of component disk: center_x 4.0000, "
            "center_y 5.0000, axis_ratio 0.5000"
        )

    # Matplotlib refuses a title in this format.
    radial_pipeline._save_figure(
        plt.figure(figsize=(1, 1)),
        path.with_suffix(".jpg"),
        component="disk",
        annuli=annuli,
    )
    assert path.with_suffix(".jpg").is_file()


def test_a_missing_psf_file_is_named(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        radial_pipeline,
        "load_image_preparation_products",
        lambda config: _products(np.zeros(SHAPE)),
    )

    with pytest.raises(FileNotFoundError, match=r"psf\.fits"):
        radial_pipeline.run_radial_profile_diagnostics(
            _config(tmp_path, "bulge_disk", psf={"type": "empirical"}),
            SimpleNamespace(
                model_name="bulge_disk",
                best_parameters=_parameters("bulge_disk"),
                posterior=None,
            ),
        )
