"""A refused joint fit leaves the earlier products of its analysis unchanged.

The problem and the signed checkpoint of a joint fit are validated before its
completion marker is removed. No sampler runs here and no likelihood state is
prepared: the build context and the sampler are stubs, and the checkpoint
signature is the real one.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import baymorph.pipeline.multi_observation_fit as joint_fit
from baymorph.fitting.multi_observation import MultiObservationParameterLayout

MODEL = "single_sersic"


class _SamplerStarted(Exception):
    """Raised by the stub sampler in place of a sampling."""


def _config(tmp_path: Path, *, resume: bool = True, outputs: bool = True) -> dict:
    config = {
        "observations": {"g": {}, "r": {}},
        "fit": {
            "models": [MODEL],
            "sampler": {
                "name": "nautilus",
                "init": ({"filepath": "auto", "resume": resume} if outputs else {}),
            },
        },
    }

    if outputs:
        config["outputs"] = {
            "root": str(tmp_path / "runs"),
            "analysis_name": "joint",
            "overwrite": True,
        }

    return config


@pytest.fixture
def stub_joint_fit(monkeypatch):
    """Stub everything but the order of the fit and its checkpoint signature."""
    state = SimpleNamespace(problem="A", sampler_calls=[], on_sampling=None)

    def make_sampler(config, *, problem):
        state.sampler_calls.append(config)

        def fit(**kwargs):
            if state.on_sampling is not None:
                return state.on_sampling()

            raise _SamplerStarted

        return SimpleNamespace(fit=fit)

    # A layout without parameters: no periodic parameter to record after a
    # sampling.
    empty_problem = SimpleNamespace(
        parameter_layout=MultiObservationParameterLayout(observations=("g", "r"))
    )
    stubs = {
        "_build_multi_observation_context": lambda raw_config, *, base_dir: (
            SimpleNamespace(problem=empty_problem, observation_configs={})
        ),
        "_require_evidence_safe_likelihoods": lambda **kwargs: None,
        "_estimate_pre_fit_noise_diagnostics": lambda **kwargs: {},
        "_multi_observation_problem_signature": lambda **kwargs: (
            f"sha256:{state.problem}"
        ),
        "make_sampler": make_sampler,
        # The stub products hold no posterior to audit.
        "_audit_multi_observation_prior_boundaries": lambda raw_config, **kwargs: None,
    }

    for name, stub in stubs.items():
        monkeypatch.setattr(joint_fit, name, stub)

    return state


def _fit_files(tmp_path: Path) -> dict[str, Path]:
    fit_dir = tmp_path / "runs" / "joint" / "fits" / MODEL

    return {
        "complete": fit_dir / "COMPLETE.json",
        "posterior": fit_dir / "posterior.npz",
        "checkpoint": fit_dir / "nautilus_checkpoint.hdf5",
        "signature": fit_dir / "nautilus_checkpoint.hdf5.target.json",
    }


def _finished_fit(tmp_path: Path) -> dict[str, bytes]:
    """Leave the products of a finished joint fit of problem A; return their bytes."""
    with pytest.raises(_SamplerStarted):
        joint_fit.run_multi_observation_fit_from_config(_config(tmp_path))

    files = _fit_files(tmp_path)
    files["checkpoint"].write_bytes(b"checkpoint of problem A")
    files["posterior"].write_bytes(b"posterior of problem A")
    files["complete"].write_text('{"model": "single_sersic"}\n')

    return {name: path.read_bytes() for name, path in files.items()}


def _bytes(tmp_path: Path) -> dict[str, bytes]:
    return {name: path.read_bytes() for name, path in _fit_files(tmp_path).items()}


def test_a_changed_problem_under_overwrite_leaves_the_products_unchanged(
    tmp_path: Path, stub_joint_fit
) -> None:
    before = _finished_fit(tmp_path)
    stub_joint_fit.problem = "B"
    stub_joint_fit.sampler_calls.clear()

    with pytest.raises(RuntimeError) as error:
        joint_fit.run_multi_observation_fit_from_config(_config(tmp_path))

    message = str(error.value)
    assert "does not match the current scientific problem" in message
    assert "refused before any of its products changed" in message
    assert "outputs.overwrite does not remove a sampler checkpoint" in message
    assert "new outputs.analysis_name" in message
    assert "object.name" not in message

    assert _bytes(tmp_path) == before
    assert stub_joint_fit.sampler_calls == []


def test_a_checkpoint_refused_without_resume_leaves_the_products_unchanged(
    tmp_path: Path, stub_joint_fit
) -> None:
    before = _finished_fit(tmp_path)
    stub_joint_fit.sampler_calls.clear()

    with pytest.raises(FileExistsError, match="resume: true to continue"):
        joint_fit.run_multi_observation_fit_from_config(_config(tmp_path, resume=False))

    assert _bytes(tmp_path) == before
    assert stub_joint_fit.sampler_calls == []


def test_a_compatible_fit_removes_the_marker_when_sampling_starts(
    tmp_path: Path, stub_joint_fit
) -> None:
    before = _finished_fit(tmp_path)
    files = _fit_files(tmp_path)
    seen = {}

    def on_sampling():
        seen["complete"] = files["complete"].exists()
        seen["observations"] = sorted(
            path.name for path in (files["complete"].parent / "observations").iterdir()
        )

        raise _SamplerStarted

    stub_joint_fit.on_sampling = on_sampling

    with pytest.raises(_SamplerStarted):
        joint_fit.run_multi_observation_fit_from_config(_config(tmp_path))

    assert seen == {"complete": False, "observations": ["g", "r"]}
    assert files["signature"].read_bytes() == before["signature"]


def test_a_refused_first_fit_writes_no_output_tree(
    tmp_path: Path, stub_joint_fit, monkeypatch
) -> None:
    def refuse(*args, **kwargs):
        raise ValueError("refused sampler settings")

    monkeypatch.setattr(joint_fit, "make_sampler", refuse)

    with pytest.raises(ValueError, match="refused sampler settings"):
        joint_fit.run_multi_observation_fit_from_config(_config(tmp_path))

    fit_dir = _fit_files(tmp_path)["complete"].parent
    assert sorted(path.name for path in fit_dir.iterdir()) == [
        "nautilus_checkpoint.hdf5.target.json"
    ]


def test_the_in_memory_paths_sample_and_write_nothing(
    tmp_path: Path, stub_joint_fit, monkeypatch
) -> None:
    result = SimpleNamespace(diagnostics={})
    stub_joint_fit.on_sampling = lambda: result
    products = SimpleNamespace(model_name=MODEL)
    monkeypatch.setattr(
        joint_fit, "_build_multi_observation_fit_products", lambda **kwargs: products
    )
    config = _config(tmp_path, outputs=False)

    assert joint_fit.run_multi_observation_inference_from_config(config) is result
    assert (
        joint_fit.run_multi_observation_fit_from_config(config, require_outputs=False)
        is products
    )
    assert len(stub_joint_fit.sampler_calls) == 2
    assert list(tmp_path.iterdir()) == []
