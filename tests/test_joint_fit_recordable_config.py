"""A joint fit refuses, before sampling, a configuration it cannot record."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

import baymorph.pipeline.multi_observation_fit as joint_fit

MODEL = "single_sersic"


def _config(tmp_path: Path, **init) -> dict:
    return {
        "observations": {"g": {}, "r": {}},
        "fit": {
            "models": [MODEL],
            "sampler": {"name": "nautilus", "init": dict(init)},
        },
        "outputs": {
            "root": str(tmp_path / "runs"),
            "analysis_name": "joint",
            "overwrite": True,
        },
    }


@pytest.fixture
def sampler_calls(monkeypatch):
    calls = []

    def make_sampler(config, *, problem):
        calls.append(config)
        raise AssertionError("A configuration that cannot be recorded must not sample.")

    stubs = {
        "_build_multi_observation_context": lambda raw_config, *, base_dir: (
            SimpleNamespace(problem=object(), observation_configs={})
        ),
        "_require_evidence_safe_likelihoods": lambda **kwargs: None,
        "_estimate_pre_fit_noise_diagnostics": lambda **kwargs: {},
        "make_sampler": make_sampler,
    }

    for name, stub in stubs.items():
        monkeypatch.setattr(joint_fit, name, stub)

    return calls


@pytest.mark.parametrize(
    "init, error",
    [({"callback": object()}, TypeError), ({"n_live": math.nan}, ValueError)],
)
def test_an_unrecordable_joint_configuration_stops_before_sampling(
    tmp_path, sampler_calls, init, error
):
    with pytest.raises(error, match="cannot be recorded in its completion marker"):
        joint_fit.run_multi_observation_fit_from_config(_config(tmp_path, **init))

    assert sampler_calls == []
    assert not (tmp_path / "runs").exists()
