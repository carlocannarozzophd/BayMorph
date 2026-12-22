"""The joint corner plot draws each dependent parameter as its value per image."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import baymorph.pipeline.corner as corner_pipeline
from baymorph.pipeline.multi_observation_config import (
    build_multi_observation_parameter_layout,
)
from baymorph.results.inference import InferenceResult
from baymorph.results.samples import PosteriorSamples

OBSERVATIONS = ("g", "r")


def _uniform(lower, upper) -> dict:
    return {"type": "uniform", "lower": lower, "upper": upper}


def _config(tmp_path, radius_coupling: str) -> dict:
    independent = {
        "coupling": "independent",
        "priors": {name: _uniform(1.0, 1.0e5) for name in OBSERVATIONS},
    }
    background = {
        "coupling": "independent",
        "priors": {name: _uniform(-1.0, 1.0) for name in OBSERVATIONS},
    }
    radius = (
        {"coupling": "shared", "prior": _uniform(1.0, 20.0)}
        if radius_coupling == "shared"
        else {"coupling": radius_coupling, "prior": _uniform(1.0, 20.0)}
    )
    observations = {name: {"config_path": f"{name}.yaml"} for name in OBSERVATIONS}

    if radius_coupling == "wavelength":
        for name, value in zip(OBSERVATIONS, (477.0, 623.0), strict=True):
            observations[name]["covariates"] = {
                "wavelength": {"value": value, "unit": "nm"}
            }

    return {
        "observations": observations,
        "outputs": {"root": str(tmp_path / "runs"), "analysis_name": "joint"},
        "fit": {
            "models": ["single_sersic"],
            "multi_observation": {
                "parameters": {
                    "flux": independent,
                    "re": radius,
                    "n": {"coupling": "shared", "prior": _uniform(0.5, 6.0)},
                    "q": {"coupling": "shared", "prior": _uniform(0.2, 1.0)},
                    "theta": {"coupling": "shared", "prior": _uniform("-pi/2", "pi/2")},
                    "x0": {"coupling": "shared", "prior": _uniform(0.0, 50.0)},
                    "y0": {"coupling": "shared", "prior": _uniform(0.0, 50.0)},
                    "background_level": background,
                }
            },
        },
    }


def _posterior(layout, size: int = 300) -> PosteriorSamples:
    rng = np.random.default_rng(5)
    names = list(layout.parameter_set.names)
    cube = rng.uniform(size=(size, len(names)))
    weights = rng.lognormal(size=size)

    return PosteriorSamples(
        samples=np.asarray([layout.parameter_set.transform(row) for row in cube]),
        weights=weights / weights.sum(),
        parameter_names=names,
        log_likelihood=rng.normal(size=size),
    )


def _drawn(tmp_path, monkeypatch, config: dict, posterior: PosteriorSamples) -> dict:
    """Run the corner workflow with a stub plot; return what it was given."""
    captured = {}

    def fake_corner_plot(**kwargs):
        captured.update(kwargs)

        return SimpleNamespace(savefig=lambda *args, **kwargs: None), None, None

    monkeypatch.setattr(corner_pipeline, "corner_plot", fake_corner_plot)
    monkeypatch.setattr(corner_pipeline.plt, "close", lambda figure: None)
    fit = SimpleNamespace(
        model_name="single_sersic", posterior=InferenceResult(posterior=posterior)
    )

    corner_pipeline.run_corner_diagnostics(config, fit, base_dir=tmp_path)

    return captured


def _resampled_rows(posterior: PosteriorSamples) -> np.ndarray:
    """Return the weighted rows behind the equal-weight samples of the plot."""
    rows = PosteriorSamples(
        samples=np.arange(len(posterior.weights), dtype=float)[:, None],
        weights=posterior.weights,
        parameter_names=["row"],
    )

    return rows.equal_weight_samples[:, 0].astype(int)


@pytest.mark.parametrize(
    ("coupling", "dependence"),
    [("hierarchical", "re__rho"), ("wavelength", "re__rstar")],
)
def test_a_dependent_parameter_is_drawn_as_its_value_in_each_image(
    tmp_path, monkeypatch, coupling: str, dependence: str
) -> None:
    config = _config(tmp_path, coupling)
    layout = build_multi_observation_parameter_layout(config)
    posterior = _posterior(layout)

    assert dependence in posterior.parameter_names
    captured = _drawn(tmp_path, monkeypatch, config, posterior)

    labels = captured["parameter_labels"]
    assert labels == [
        "flux__g",
        "flux__r",
        "re__g",
        "re__r",
        "n",
        "q",
        "theta",
        "x0",
        "y0",
        "background_level__g",
        "background_level__r",
    ]

    drawn = np.asarray(captured["parameters"]).T
    rows = _resampled_rows(posterior)
    physical = layout.physical_posterior(posterior)

    for column, label in enumerate(labels):
        if label in posterior.parameter_names:
            expected = posterior.samples[rows, posterior.parameter_names.index(label)]
        else:
            image = physical[label.removeprefix("re__")]
            expected = image.samples[rows, image.parameter_names.index("re")]

        np.testing.assert_array_equal(drawn[:, column], expected)

    radii = drawn[:, labels.index("re__g") : labels.index("re__r") + 1]
    assert np.all((radii >= 1.0) & (radii <= 20.0))


def test_a_joint_fit_without_dependent_parameters_is_drawn_as_sampled(
    tmp_path, monkeypatch
) -> None:
    config = _config(tmp_path, "shared")
    posterior = _posterior(build_multi_observation_parameter_layout(config))

    captured = _drawn(tmp_path, monkeypatch, config, posterior)

    assert captured["parameter_labels"] == posterior.parameter_names
    np.testing.assert_array_equal(
        captured["parameters"], posterior.equal_weight_samples.T
    )


def test_a_dependent_parameter_needs_the_weighted_posterior(
    tmp_path, monkeypatch
) -> None:
    config = _config(tmp_path, "hierarchical")
    posterior = _posterior(build_multi_observation_parameter_layout(config))
    stub = SimpleNamespace(
        equal_weight_samples=posterior.equal_weight_samples,
        parameter_names=posterior.parameter_names,
    )
    monkeypatch.setattr(
        corner_pipeline,
        "corner_plot",
        lambda **kwargs: pytest.fail("the plot must not be drawn"),
    )

    with pytest.raises(TypeError, match="PosteriorSamples"):
        corner_pipeline.run_corner_diagnostics(
            config,
            SimpleNamespace(model_name="single_sersic", posterior=stub),
            base_dir=tmp_path,
        )
