"""A child background prior that a joint fit would ignore is refused."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from baymorph.pipeline.config import DEFAULT_CONFIG
from baymorph.pipeline.multi_observation_config import (
    resolve_multi_observation_observation_configs,
)


def _write_children(tmp_path: Path, background_g: dict | None) -> dict:
    for band in ("g", "r"):
        child = {
            "object": {"name": f"target_{band}"},
            "data": {"image_path": f"data/{band}.fits"},
            "outputs": {"root": str(tmp_path / "runs")},
        }

        if band == "g" and background_g is not None:
            child["fit"] = {"background": background_g}

        (tmp_path / f"{band}.yaml").write_text(yaml.safe_dump(child))

    return {
        "observations": {
            "g": {"config_path": "g.yaml"},
            "r": {"config_path": "r.yaml"},
        },
        "fit": {"models": ["single_sersic"]},
    }


@pytest.mark.parametrize(
    "priors",
    [
        {"background_level": {"type": "uniform", "lower": -1.0, "upper": 1.0}},
        {"level": {"type": "uniform", "lower": -1.0, "upper": 1.0}},
        {"background_gradient_x": {"type": "uniform", "lower": -1.0, "upper": 1.0}},
    ],
)
def test_a_child_background_prior_is_refused(tmp_path, priors):
    config = _write_children(tmp_path, {"priors": priors})

    with pytest.raises(ValueError, match="which a joint fit does not read"):
        resolve_multi_observation_observation_configs(config, base_dir=tmp_path)


def test_a_child_carrying_the_default_background_priors_is_accepted(tmp_path):
    defaults = deepcopy(DEFAULT_CONFIG["fit"]["background"])
    config = _write_children(tmp_path, defaults)

    resolved = resolve_multi_observation_observation_configs(config, base_dir=tmp_path)

    assert sorted(resolved) == ["g", "r"]


def test_a_child_without_background_priors_is_accepted(tmp_path):
    config = _write_children(tmp_path, {"model": "constant"})

    resolved = resolve_multi_observation_observation_configs(config, base_dir=tmp_path)

    assert sorted(resolved) == ["g", "r"]


def test_child_background_priors_must_be_a_mapping(tmp_path):
    config = _write_children(tmp_path, {"priors": ["background_level"]})

    with pytest.raises(TypeError, match="fit.background.priors must be a mapping"):
        resolve_multi_observation_observation_configs(config, base_dir=tmp_path)
