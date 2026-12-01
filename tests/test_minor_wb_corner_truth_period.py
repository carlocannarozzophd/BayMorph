"""The truth of a periodic parameter is marked on the period of its prior."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import baymorph.pipeline.corner as corner_pipeline
from baymorph.pipeline.outputs import simulation_truth_path

NAMES = ["flux", "re", "n", "q", "theta", "x0", "y0", "background_level"]
DEFAULT = {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"}
FROM_ZERO = {"type": "uniform", "lower": 0.0, "upper": "pi"}


def _config(tmp_path: Path, theta: float, theta_prior: dict | None) -> dict:
    """Write a simulation truth; return a configuration with the given prior."""
    truth_path = tmp_path / "runs" / "case" / "truth" / "truth.json"
    truth_path.parent.mkdir(parents=True)
    truth_path.write_text(
        json.dumps({"truth": {"flux": 1000.0, "theta": theta, "x0": 20.0}}),
        encoding="utf-8",
    )
    priors = {} if theta_prior is None else {"theta": theta_prior}

    return {
        "object": {"name": "case"},
        "outputs": {"root": str(tmp_path / "runs")},
        "fit": {"priors": {"single_sersic": priors}},
    }


@pytest.fixture(autouse=True)
def _cutout(monkeypatch) -> None:
    monkeypatch.setattr(
        corner_pipeline,
        "load_image_preparation_products",
        lambda config: SimpleNamespace(
            cutout_bounds={"xmin": 5, "ymin": 0, "xmax": 46, "ymax": 41}
        ),
    )


def _marked_theta(config: dict) -> float:
    values = corner_pipeline._simulation_truth_vector(
        config, NAMES, model_name="single_sersic"
    )

    assert values[NAMES.index("flux")] == 1000.0
    assert values[NAMES.index("x0")] == 15.0

    return values[NAMES.index("theta")]


@pytest.mark.parametrize(
    ("theta", "prior", "expected"),
    [
        # A truth recorded before the angle was reduced, under the default prior.
        (np.deg2rad(120.0), DEFAULT, np.deg2rad(-60.0)),
        (np.deg2rad(270.0), DEFAULT, -math.pi / 2.0),
        # The reduced truth under a prior declared on [0, pi).
        (np.deg2rad(-60.0), FROM_ZERO, np.deg2rad(120.0)),
        (-math.pi / 2.0, FROM_ZERO, math.pi / 2.0),
    ],
)
def test_a_truth_outside_the_prior_period_is_marked_on_it(
    tmp_path: Path, theta: float, prior: dict, expected: float
) -> None:
    marked = _marked_theta(_config(tmp_path, theta, prior))

    assert marked == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("theta", "prior"),
    [
        (0.3, DEFAULT),
        (-math.pi / 2.0, DEFAULT),
        (math.nextafter(math.pi / 2.0, 0.0), DEFAULT),
        (0.0, FROM_ZERO),
        (2.5, FROM_ZERO),
    ],
)
def test_a_truth_on_the_prior_period_is_unchanged(
    tmp_path: Path, theta: float, prior: dict
) -> None:
    assert _marked_theta(_config(tmp_path, theta, prior)) == theta


def test_the_marker_lands_on_the_half_open_period(tmp_path: Path) -> None:
    angles = np.concatenate(
        [
            np.linspace(-4.0 * np.pi, 4.0 * np.pi, 401),
            np.pi / 2.0 + np.arange(-3, 4) * np.pi,
            [math.nextafter(-math.pi / 2.0, -math.inf)],
        ]
    )

    for index, angle in enumerate(angles):
        case = tmp_path / str(index)
        marked = _marked_theta(_config(case, float(angle), DEFAULT))

        assert -math.pi / 2.0 <= marked < math.pi / 2.0
        assert math.cos(2.0 * marked) == pytest.approx(math.cos(2.0 * angle), abs=1e-12)
        assert math.sin(2.0 * marked) == pytest.approx(math.sin(2.0 * angle), abs=1e-12)


def test_only_the_declared_periods_are_applied(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(corner_pipeline, "parameter_periods", lambda model_name: {})
    theta = float(np.deg2rad(120.0))

    assert _marked_theta(_config(tmp_path, theta, DEFAULT)) == theta


def test_a_prior_without_a_lower_bound_leaves_the_truth(tmp_path: Path) -> None:
    normal = {"type": "normal", "mean": 0.0, "sigma": 0.5}
    theta = float(np.deg2rad(120.0))

    assert _marked_theta(_config(tmp_path, theta, normal)) == theta


def test_a_periodic_truth_without_a_prior_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'theta' cannot be placed on the period"):
        _marked_theta(_config(tmp_path, 2.0, None))


def test_the_corner_workflow_marks_the_truth_on_the_prior_of_the_fit(
    tmp_path: Path, monkeypatch
) -> None:
    config = {
        "object": {"name": "case"},
        "data": {
            "image_path": str(tmp_path / "image.fits"),
            "target_position": {"x": 20.0, "y": 20.0},
        },
        "outputs": {"root": str(tmp_path / "runs")},
        "fit": {"priors": {"single_sersic": {"theta": FROM_ZERO}}},
    }
    truth_path = simulation_truth_path(config)
    truth_path.parent.mkdir(parents=True)
    truth_path.write_text(json.dumps({"truth": {"theta": np.deg2rad(-60.0)}}))
    captured = {}

    def fake_corner_plot(**kwargs):
        captured.update(kwargs)

        return SimpleNamespace(savefig=lambda *args, **kwargs: None), None, None

    monkeypatch.setattr(corner_pipeline, "corner_plot", fake_corner_plot)
    monkeypatch.setattr(corner_pipeline.plt, "close", lambda figure: None)
    fit = SimpleNamespace(
        model_name="single_sersic",
        posterior=SimpleNamespace(
            parameter_names=NAMES,
            equal_weight_samples=np.zeros((4, len(NAMES))),
        ),
    )

    corner_pipeline.run_corner_diagnostics(config, fit)

    marked = captured["truths"][NAMES.index("theta")]
    assert marked == pytest.approx(np.deg2rad(120.0), abs=1e-12)
