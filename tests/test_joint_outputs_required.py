"""A joint analysis without outputs is refused before any work."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from baymorph import BayMorphRunner
from baymorph.pipeline import multi_observation_fit


def _joint_config(*, with_outputs: bool, output_root: Path) -> dict:
    config = {
        "observations": {
            "g": {"config_path": "g.yaml"},
            "r": {"config_path": "r.yaml"},
        },
        "fit": {"models": ["single_sersic"]},
    }

    if with_outputs:
        config["outputs"] = {"root": str(output_root), "analysis_name": "joint"}

    return config


def _write_project(tmp_path: Path, *, with_outputs: bool) -> Path:
    output_root = tmp_path / "runs"

    for band in ("g", "r"):
        child = {
            "object": {"name": f"target_{band}"},
            "data": {"image_path": f"data/{band}.fits"},
            "outputs": {"root": str(output_root)},
        }
        (tmp_path / f"{band}.yaml").write_text(yaml.safe_dump(child))

    joint_path = tmp_path / "joint.yaml"
    joint_path.write_text(
        yaml.safe_dump(
            _joint_config(with_outputs=with_outputs, output_root=output_root)
        )
    )

    return joint_path


def _forbid(monkeypatch, target, name: str) -> None:
    def fail(*args, **kwargs):
        raise AssertionError(f"{name} ran although outputs are missing")

    monkeypatch.setattr(target, name, fail)


def test_the_joint_fit_refuses_a_configuration_without_outputs(tmp_path, monkeypatch):
    joint_path = _write_project(tmp_path, with_outputs=False)
    _forbid(monkeypatch, multi_observation_fit, "_build_multi_observation_context")

    with pytest.raises(ValueError, match="'outputs' mapping.*save nothing"):
        multi_observation_fit.run_multi_observation_fit_from_config(joint_path)


def test_the_in_memory_route_needs_an_explicit_argument(tmp_path, monkeypatch):
    joint_path = _write_project(tmp_path, with_outputs=False)

    class Reached(Exception):
        pass

    def reached(*args, **kwargs):
        raise Reached

    monkeypatch.setattr(
        multi_observation_fit, "_build_multi_observation_context", reached
    )

    with pytest.raises(Reached):
        multi_observation_fit.run_multi_observation_fit_from_config(
            joint_path, require_outputs=False
        )


def test_the_runner_refuses_a_joint_analysis_without_outputs_before_preparing(
    tmp_path, monkeypatch
):
    joint_path = _write_project(tmp_path, with_outputs=False)
    runner = BayMorphRunner(joint_path, verbose=False)
    _forbid(monkeypatch, runner, "prepare_image")

    with pytest.raises(ValueError, match="'outputs' mapping"):
        runner.run()


def test_the_runner_prepares_a_joint_analysis_with_outputs(tmp_path, monkeypatch):
    joint_path = _write_project(tmp_path, with_outputs=True)
    runner = BayMorphRunner(joint_path, verbose=False)

    class Prepared(Exception):
        pass

    def prepared():
        raise Prepared

    monkeypatch.setattr(runner, "prepare_image", prepared)

    with pytest.raises(Prepared):
        runner.run()
