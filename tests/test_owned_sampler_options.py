"""A native sampler option that BayMorph owns stops a fit before any output."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import baymorph.pipeline.multi_observation_fit as joint_fit
from baymorph.fitting.backends import (
    NautilusBackend,
    validate_native_sampler_options,
)
from baymorph.pipeline import real_fit
from baymorph.pipeline.config import resolve_config
from baymorph.pipeline.outputs import pipeline_paths

OWNED = [
    ({"name": "nautilus", "init": {"pool": 4}}, "execution.processes"),
    ({"name": "nautilus", "run": {"verbose": True}}, "execution.progress"),
    ({"name": "nautilus", "init": {"likelihood": None}}, "owned by BayMorph"),
    ({"name": "dynesty", "init": {"queue_size": 2}}, "owned by BayMorph"),
    ({"name": "dynesty", "run": {"print_progress": True}}, "execution.progress"),
    ({"name": "pocomc", "init": {"pool": 2}}, "execution.processes"),
    ({"name": "pocomc", "run": {"progress": True}}, "execution.progress"),
]


def _config(tmp_path: Path, sampler: dict, *, overwrite: bool = False) -> dict:
    return {
        "object": {"name": "target"},
        "data": {"image_path": str(tmp_path / "image.fits")},
        "outputs": {"root": str(tmp_path / "runs"), "overwrite": overwrite},
        "fit": {"models": ["single_sersic"], "sampler": sampler},
    }


@pytest.mark.parametrize("sampler, message", OWNED)
def test_configuration_validation_refuses_an_owned_native_option(
    tmp_path, sampler, message
):
    with pytest.raises(ValueError, match=message):
        validate_native_sampler_options(sampler)

    with pytest.raises(ValueError, match=message):
        resolve_config(_config(tmp_path, sampler))


def test_native_options_that_baymorph_does_not_own_pass():
    validate_native_sampler_options(
        {"name": "nautilus", "init": {"n_live": 500}, "run": {"f_live": 0.01}}
    )
    validate_native_sampler_options({"name": "fast", "init": {"pool": 3}})


def test_a_backend_with_an_owned_option_is_refused_when_it_is_built():
    with pytest.raises(ValueError, match="execution.processes"):
        NautilusBackend(problem=object(), config={"init": {"pool": 2}})


def test_an_owned_option_under_overwrite_leaves_the_earlier_fit(tmp_path):
    config = _config(tmp_path, {"name": "nautilus"})
    fit_dir = pipeline_paths(resolve_config(config))["fits"]["single_sersic"]["dir"]
    fit_dir.mkdir(parents=True)
    earlier = {
        "COMPLETE.json": b'{"status": "complete"}\n',
        "corner.pdf": b"%PDF earlier figure",
        "config_resolved.yaml": b"earlier: true\n",
    }

    for name, content in earlier.items():
        (fit_dir / name).write_bytes(content)

    refused = _config(
        tmp_path, {"name": "nautilus", "init": {"pool": 4}}, overwrite=True
    )

    with pytest.raises(ValueError, match="execution.processes"):
        real_fit.run_real_fit_from_config(refused)

    for name, content in earlier.items():
        assert (fit_dir / name).read_bytes() == content


def test_a_joint_fit_with_an_owned_option_stops_before_its_marker(
    tmp_path, monkeypatch
):
    started = []
    stubs = {
        "_build_multi_observation_context": lambda raw_config, *, base_dir: (
            SimpleNamespace(problem=object(), observation_configs={})
        ),
        "_require_evidence_safe_likelihoods": lambda **kwargs: None,
        "_estimate_pre_fit_noise_diagnostics": lambda **kwargs: {},
        # The stub problem is not an InferenceProblem: build the backend
        # directly, as make_sampler does once the problem is checked.
        "make_sampler": lambda config, *, problem: NautilusBackend(
            problem=problem, config=config
        ),
        "_start_multi_observation_fit_output": lambda *args, **kwargs: started.append(
            True
        ),
    }

    for name, stub in stubs.items():
        monkeypatch.setattr(joint_fit, name, stub)

    config = {
        "observations": {"g": {}, "r": {}},
        "fit": {
            "models": ["single_sersic"],
            "sampler": {"name": "nautilus", "init": {"pool": 4}},
        },
        "outputs": {
            "root": str(tmp_path / "runs"),
            "analysis_name": "joint",
            "overwrite": True,
        },
    }

    with pytest.raises(ValueError, match="execution.processes"):
        joint_fit.run_multi_observation_fit_from_config(config)

    assert started == []
