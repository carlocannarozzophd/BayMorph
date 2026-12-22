"""Tests for the folder that anchors the observations of joint diagnostics."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import baymorph.pipeline.corner as corner_pipeline
import baymorph.pipeline.radial_profile as radial_pipeline
import baymorph.pipeline.residual_maps as residual_pipeline
from baymorph.pipeline.diagnostics_common import resolve_diagnostic_config
from baymorph.pipeline.multi_observation_config import (
    resolve_multi_observation_config,
)
from baymorph.runner import BayMorphRunner


class _DiagnosticReached(Exception):
    """Raised by the spies once the observation configurations resolved."""


class _Figure:
    """Minimal figure test double."""

    def __init__(self) -> None:
        self.saved_path = None

    def savefig(
        self,
        path,
        **kwargs,
    ) -> None:
        self.saved_path = path


def _parameter_config() -> dict:
    return {
        "flux": {
            "coupling": "independent",
            "priors": {
                "g": {
                    "type": "uniform",
                    "lower": 100.0,
                    "upper": 1000.0,
                },
                "r": {
                    "type": "normal",
                    "mean": 900.0,
                    "sigma": 100.0,
                },
            },
        },
        "re": {
            "coupling": "shared",
            "prior": {
                "type": "uniform",
                "lower": 1.0,
                "upper": 20.0,
            },
        },
        "n": {
            "coupling": "shared",
            "prior": {
                "type": "fixed",
                "value": 2.5,
            },
        },
        "q": {
            "coupling": "shared",
            "prior": {
                "type": "uniform",
                "lower": 0.3,
                "upper": 1.0,
            },
        },
        "theta": {
            "coupling": "shared",
            "prior": {
                "type": "uniform",
                "lower": -1.57,
                "upper": 1.57,
            },
        },
        "x0": {
            "coupling": "shared",
            "prior": {
                "type": "uniform",
                "lower": 10.0,
                "upper": 20.0,
            },
        },
        "y0": {
            "coupling": "shared",
            "prior": {
                "type": "uniform",
                "lower": 10.0,
                "upper": 20.0,
            },
        },
        "background_level": {
            "coupling": "independent",
            "priors": {
                "g": {
                    "type": "fixed",
                    "value": 0.0,
                },
                "r": {
                    "type": "uniform",
                    "lower": -5.0,
                    "upper": 5.0,
                },
            },
        },
    }


def _joint_config(
    output_root: Path,
) -> dict:
    return {
        "observations": {
            "g": {
                "config_path": "g.yaml",
            },
            "r": {
                "config_path": "r.yaml",
            },
        },
        "outputs": {
            "root": str(output_root),
            "analysis_name": "joint_case",
        },
        "fit": {
            "models": [
                "single_sersic",
            ],
            "multi_observation": {
                "parameters": _parameter_config(),
            },
        },
    }


def _child_config(
    band: str,
    output_root: Path,
) -> dict:
    return {
        "object": {
            "name": f"target_{band}",
        },
        "data": {
            "image_path": f"data/{band}.fits",
        },
        "outputs": {
            "root": str(output_root),
        },
    }


def _write_joint_project(
    tmp_path: Path,
) -> Path:
    """Write a joint YAML and its child YAMLs into a nested project folder."""
    joint_dir = tmp_path / "project" / "configs" / "joint"
    joint_dir.mkdir(parents=True)

    output_root = tmp_path / "runs"

    for band in ("g", "r"):
        (joint_dir / f"{band}.yaml").write_text(
            yaml.safe_dump(
                _child_config(
                    band,
                    output_root,
                ),
                sort_keys=False,
            )
        )

    joint_path = joint_dir / "joint.yaml"
    joint_path.write_text(
        yaml.safe_dump(
            _joint_config(output_root),
            sort_keys=False,
        )
    )

    return joint_path


def _joint_fit() -> SimpleNamespace:
    """Return stub joint fit products with one shared posterior."""
    return SimpleNamespace(
        model_name="single_sersic",
        posterior=SimpleNamespace(
            equal_weight_samples=np.asarray(
                [
                    [2.0, 0.5],
                    [2.5, 0.6],
                    [3.0, 0.7],
                ],
                dtype=float,
            ),
            parameter_names=["re", "q"],
        ),
        observations={
            "g": SimpleNamespace(),
            "r": SimpleNamespace(),
        },
    )


def _stub_corner_plot(
    monkeypatch,
    figures: list[_Figure],
) -> None:
    def fake_corner_plot(**kwargs):
        figure = _Figure()
        figures.append(figure)
        return (
            figure,
            None,
            None,
        )

    monkeypatch.setattr(
        corner_pipeline,
        "corner_plot",
        fake_corner_plot,
    )
    monkeypatch.setattr(
        corner_pipeline.plt,
        "close",
        lambda fig: None,
    )


def _resolving_spy(
    seen: dict[str, object],
    key: str,
):
    """Record the base directory, resolve the observations, then stop."""

    def spy(
        config,
        *,
        base_dir,
    ):
        seen[key] = base_dir
        resolve_multi_observation_config(
            config,
            base_dir=base_dir,
        )
        raise _DiagnosticReached(key)

    return spy


def _elsewhere(
    tmp_path: Path,
    monkeypatch,
) -> Path:
    """Move the working directory away from the joint YAML folder."""
    directory = tmp_path / "elsewhere"
    directory.mkdir()
    monkeypatch.chdir(directory)
    return directory


def test_runner_joint_corner_runs_from_another_directory(
    tmp_path,
    monkeypatch,
):
    joint_path = _write_joint_project(tmp_path)
    runner = BayMorphRunner(
        joint_path,
        verbose=False,
    )
    runner.fit_result = _joint_fit()

    figures: list[_Figure] = []
    _stub_corner_plot(
        monkeypatch,
        figures,
    )
    _elsewhere(
        tmp_path,
        monkeypatch,
    )

    runner.corner()

    assert len(figures) == 1
    saved_path = Path(figures[0].saved_path)
    assert saved_path.is_relative_to(tmp_path / "runs")


def test_runner_joint_residual_maps_resolve_children_beside_joint_file(
    tmp_path,
    monkeypatch,
):
    joint_path = _write_joint_project(tmp_path)
    runner = BayMorphRunner(
        joint_path,
        verbose=False,
    )
    runner.fit_result = _joint_fit()

    seen: dict[str, object] = {}
    monkeypatch.setattr(
        residual_pipeline,
        "resolve_multi_observation_config",
        _resolving_spy(
            seen,
            "residual",
        ),
    )
    _elsewhere(
        tmp_path,
        monkeypatch,
    )

    with pytest.raises(_DiagnosticReached):
        runner.residual_maps()

    assert seen["residual"] is not None
    assert Path(seen["residual"]).resolve() == joint_path.parent.resolve()


def test_runner_joint_radial_profile_resolves_children_beside_joint_file(
    tmp_path,
    monkeypatch,
):
    joint_path = _write_joint_project(tmp_path)
    runner = BayMorphRunner(
        joint_path,
        verbose=False,
    )
    runner.fit_result = _joint_fit()

    seen: dict[str, object] = {}
    monkeypatch.setattr(
        radial_pipeline,
        "_build_multi_observation_context",
        _resolving_spy(
            seen,
            "radial",
        ),
    )
    _elsewhere(
        tmp_path,
        monkeypatch,
    )

    with pytest.raises(_DiagnosticReached):
        runner.radial_profile()

    assert seen["radial"] is not None
    assert Path(seen["radial"]).resolve() == joint_path.parent.resolve()


def test_runner_joint_diagnostics_reach_every_observation_from_elsewhere(
    tmp_path,
    monkeypatch,
):
    joint_path = _write_joint_project(tmp_path)
    runner = BayMorphRunner(
        joint_path,
        verbose=False,
    )
    runner.fit_result = _joint_fit()

    figures: list[_Figure] = []
    _stub_corner_plot(
        monkeypatch,
        figures,
    )

    seen: dict[str, object] = {}
    monkeypatch.setattr(
        residual_pipeline,
        "resolve_multi_observation_config",
        _resolving_spy(
            seen,
            "residual",
        ),
    )
    _elsewhere(
        tmp_path,
        monkeypatch,
    )

    with pytest.raises(_DiagnosticReached):
        runner.diagnostics()

    assert len(figures) == 1
    assert Path(seen["residual"]).resolve() == joint_path.parent.resolve()


def test_mapping_built_joint_runner_resolves_against_current_directory(
    tmp_path,
    monkeypatch,
):
    joint_path = _write_joint_project(tmp_path)
    runner = BayMorphRunner(
        yaml.safe_load(joint_path.read_text()),
        verbose=False,
    )
    runner.fit_result = _joint_fit()

    seen: dict[str, object] = {}
    monkeypatch.setattr(
        residual_pipeline,
        "resolve_multi_observation_config",
        _resolving_spy(
            seen,
            "residual",
        ),
    )
    monkeypatch.chdir(joint_path.parent)

    with pytest.raises(_DiagnosticReached):
        runner.residual_maps()

    assert Path(seen["residual"]).resolve() == joint_path.parent.resolve()


def test_resolve_diagnostic_config_refuses_joint_mapping_without_base_dir(
    tmp_path,
):
    with pytest.raises(
        ValueError,
        match="base_dir",
    ):
        resolve_diagnostic_config(_joint_config(tmp_path / "runs"))


def test_resolve_diagnostic_config_uses_base_dir_of_joint_mapping(
    tmp_path,
):
    config = _joint_config(tmp_path / "runs")

    resolved, is_multi_observation, base_dir = resolve_diagnostic_config(
        config,
        base_dir=str(tmp_path),
    )

    assert is_multi_observation is True
    assert resolved == config
    assert base_dir == tmp_path


def test_resolve_diagnostic_config_anchors_a_path_at_its_folder(
    tmp_path,
):
    joint_path = _write_joint_project(tmp_path)

    _, is_multi_observation, base_dir = resolve_diagnostic_config(joint_path)

    assert is_multi_observation is True
    assert base_dir == joint_path.parent


def test_resolve_diagnostic_config_refuses_base_dir_with_a_path(
    tmp_path,
):
    joint_path = _write_joint_project(tmp_path)

    with pytest.raises(
        ValueError,
        match="base_dir",
    ):
        resolve_diagnostic_config(
            joint_path,
            base_dir=tmp_path,
        )


def test_resolve_diagnostic_config_single_mapping_has_no_base_dir(
    tmp_path,
):
    resolved, is_multi_observation, base_dir = resolve_diagnostic_config(
        _child_config(
            "g",
            tmp_path / "runs",
        )
    )

    assert is_multi_observation is False
    assert resolved["object"]["name"] == "target_g"
    assert base_dir is None
