"""A joint refit removes the figures of its earlier fit once every check passed.

No sampler runs here and no likelihood state is prepared: the build context
and the sampler are stubs, and the checkpoint signature is the real one.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import baymorph.pipeline.multi_observation_fit as joint_fit

MODEL = "single_sersic"


class _SamplerStarted(Exception):
    """Raised by the stub sampler in place of a sampling."""


def _config(tmp_path: Path) -> dict:
    return {
        "observations": {"g": {}, "r": {}},
        "fit": {
            "models": [MODEL],
            "sampler": {
                "name": "nautilus",
                "init": {"filepath": "auto", "resume": True},
            },
        },
        "outputs": {
            "root": str(tmp_path / "runs"),
            "analysis_name": "joint",
            "overwrite": True,
        },
    }


@pytest.fixture
def stub_joint_fit(monkeypatch):
    """Stub everything but the order of the fit and its checkpoint signature."""
    state = SimpleNamespace(problem="A", on_sampling=None)

    def make_sampler(config, *, problem):
        def fit(**kwargs):
            if state.on_sampling is not None:
                return state.on_sampling()

            raise _SamplerStarted

        return SimpleNamespace(fit=fit)

    stubs = {
        "_build_multi_observation_context": lambda raw_config, *, base_dir: (
            SimpleNamespace(problem=object(), observation_configs={})
        ),
        "_require_evidence_safe_likelihoods": lambda **kwargs: None,
        "_estimate_pre_fit_noise_diagnostics": lambda **kwargs: {},
        "_multi_observation_problem_signature": lambda **kwargs: (
            f"sha256:{state.problem}"
        ),
        "make_sampler": make_sampler,
    }

    for name, stub in stubs.items():
        monkeypatch.setattr(joint_fit, name, stub)

    return state


def _fit_dir(tmp_path: Path) -> Path:
    return tmp_path / "runs" / "joint" / "fits" / MODEL


def _figures(tmp_path: Path) -> list[Path]:
    """Figures of an earlier joint fit, some in a format no longer configured."""
    fit_dir = _fit_dir(tmp_path)

    return [
        fit_dir / "corner.pdf",
        fit_dir / "corner.png",
        fit_dir / "observations" / "g" / "data_model_residual.pdf",
        fit_dir / "observations" / "g" / "radial_profile.pdf",
        fit_dir / "observations" / "r" / "data_model_residual.svg",
        fit_dir / "observations" / "r" / "radial_profile.pdf",
    ]


def _kept(tmp_path: Path) -> list[Path]:
    """Products of an earlier joint fit that are not figures."""
    fit_dir = _fit_dir(tmp_path)

    return [
        fit_dir / "posterior.npz",
        fit_dir / "nautilus_checkpoint.hdf5",
        fit_dir / "nautilus_checkpoint.hdf5.target.json",
        fit_dir / "observations" / "g" / "residual.npy",
        fit_dir / "observations" / "r" / "fit_summary.json",
    ]


def _finished_fit(tmp_path: Path) -> dict[Path, bytes]:
    """Leave the products and figures of a finished joint fit of problem A."""
    with pytest.raises(_SamplerStarted):
        joint_fit.run_multi_observation_fit_from_config(_config(tmp_path))

    for path in [*_figures(tmp_path), *_kept(tmp_path)]:
        if not path.exists():
            path.write_bytes(f"{path.name} of problem A".encode())

    (_fit_dir(tmp_path) / "COMPLETE.json").write_text('{"model": "single_sersic"}\n')

    return {
        path: path.read_bytes()
        for path in [*_figures(tmp_path), *_kept(tmp_path)]
    }


def test_a_refused_joint_refit_keeps_the_earlier_figures(
    tmp_path: Path, stub_joint_fit
) -> None:
    before = _finished_fit(tmp_path)
    stub_joint_fit.problem = "B"

    with pytest.raises(RuntimeError, match="refused before any of its products"):
        joint_fit.run_multi_observation_fit_from_config(_config(tmp_path))

    assert {path: path.read_bytes() for path in before} == before
    assert (_fit_dir(tmp_path) / "COMPLETE.json").exists()


def test_an_accepted_joint_refit_removes_the_earlier_figures(
    tmp_path: Path, stub_joint_fit
) -> None:
    before = _finished_fit(tmp_path)
    seen = {}

    def on_sampling():
        seen["figures"] = [path for path in _figures(tmp_path) if path.exists()]
        seen["kept"] = {path: path.read_bytes() for path in _kept(tmp_path)}
        seen["complete"] = (_fit_dir(tmp_path) / "COMPLETE.json").exists()

        raise _SamplerStarted

    stub_joint_fit.on_sampling = on_sampling

    with pytest.raises(_SamplerStarted):
        joint_fit.run_multi_observation_fit_from_config(_config(tmp_path))

    assert seen["figures"] == []
    assert seen["kept"] == {path: before[path] for path in _kept(tmp_path)}
    assert seen["complete"] is False
