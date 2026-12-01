"""A new fit of a model removes the figures drawn from its earlier posterior.

Under outputs.overwrite: true a refit used to replace the posterior and the
completion marker but keep the corner plot, the residual maps and the radial
profile of the earlier fit beside them, so a folder certified complete held
figures of another posterior. They are now removed with the marker, once
every check of the new fit has passed; a refused fit keeps them as they were.
No sampler runs here: the problem and the sampler are stubs, and the
checkpoint signature is the real one.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import baymorph.pipeline.real_fit as real_fit
from baymorph.pipeline.outputs import remove_diagnostic_figures

MODEL = "single_sersic"

FIGURES = (
    "corner.pdf",
    "corner.png",
    "data_model_residual.pdf",
    "data_model_residual.svg",
    "radial_profile.pdf",
)
"""Figures of an earlier fit, in the configured format and in an older one."""

KEPT = (
    "posterior.npz",
    "residual.npy",
    "best_parameters.json",
    "fit_summary.json",
    "corner.notes.txt",
    "notes.txt",
)
"""Files of a fit directory that are not diagnostic figures."""


class _SamplerStarted(Exception):
    """Raised by the stub sampler in place of a sampling."""


def _config(tmp_path: Path, *, upper: float = 12.0, mode: str = "evidence") -> dict:
    return {
        "object": {"name": "target"},
        "data": {
            "image_path": str(tmp_path / "image.fits"),
            "target_position": {"x": 2.0, "y": 2.0},
        },
        "outputs": {"root": str(tmp_path / "runs"), "overwrite": True},
        "fit": {
            "models": [MODEL],
            "mode": mode,
            "sampler": {
                "name": "nautilus",
                "init": {"filepath": "auto", "resume": True},
            },
            "priors": {
                MODEL: {
                    "flux": {"type": "uniform", "lower": 1.0, "upper": 10.0},
                    "re": {"type": "uniform", "lower": 2.0, "upper": upper},
                }
            },
        },
    }


@pytest.fixture
def stub_fit(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Stub everything but the order of the fit and its checkpoint signature."""
    state = SimpleNamespace(problem="A", on_sampling=None)

    def no_observation(data):
        raise FileNotFoundError(data["image_path"])

    def make_sampler(config, *, problem):
        def fit(**kwargs):
            if state.on_sampling is not None:
                state.on_sampling()

            raise _SamplerStarted

        return SimpleNamespace(fit=fit)

    stubs = {
        "validate_fit_priors": lambda config: None,
        "load_image_preparation_products": lambda config: SimpleNamespace(
            prepared_data=np.zeros((4, 4)),
            fitting_mask=np.zeros((4, 4), dtype=bool),
            cutout_bounds={"xmin": 0, "xmax": 4, "ymin": 0, "ymax": 4},
        ),
        "_load_psf_from_config": lambda config: object(),
        "open_configured_observation": no_observation,
        "_target_reference_coordinates": lambda **kwargs: {
            "target_x": 2.0,
            "target_y": 2.0,
        },
        "prepare_real_fit_likelihood_state": lambda config, products: (
            SimpleNamespace(
                noise=np.ones((4, 4)),
                correlation_kernel=None,
                vecchia_factorization=None,
                effective_gain=None,
                metadata=None,
            )
        ),
        "require_complete_likelihood_normalization": lambda likelihood_state: None,
        "_require_prepared_centre_within_priors": lambda *args, **kwargs: None,
        "_build_parameter_set": lambda *args, **kwargs: (["flux"], object()),
        "_make_model_factory": lambda *args, **kwargs: object(),
        "_build_image_inference_problem": lambda **kwargs: object(),
        "_real_fit_problem_signature": lambda **kwargs: f"sha256:{state.problem}",
        "make_sampler": make_sampler,
    }

    for name, stub in stubs.items():
        monkeypatch.setattr(real_fit, name, stub)

    return state


def _fit_dir(tmp_path: Path) -> Path:
    return tmp_path / "runs" / "target" / "fits" / MODEL


def _finished_fit(tmp_path: Path) -> dict[str, bytes]:
    """Leave a finished fit of problem A with its figures; return their bytes."""
    with pytest.raises(_SamplerStarted):
        real_fit.run_real_fit_from_config(_config(tmp_path))

    fit_dir = _fit_dir(tmp_path)
    (fit_dir / "nautilus_checkpoint.hdf5").write_bytes(b"checkpoint of problem A")
    (fit_dir / "COMPLETE.json").write_text('{"model": "single_sersic"}\n')

    for name in FIGURES + KEPT:
        (fit_dir / name).write_bytes(f"earlier {name}".encode())

    return {path.name: path.read_bytes() for path in fit_dir.iterdir()}


def test_a_new_fit_removes_the_earlier_figures_before_sampling(
    tmp_path: Path, stub_fit: SimpleNamespace
) -> None:
    before = _finished_fit(tmp_path)
    fit_dir = _fit_dir(tmp_path)
    seen = {}

    def on_sampling() -> None:
        seen["files"] = {path.name for path in fit_dir.iterdir()}

    stub_fit.on_sampling = on_sampling

    with pytest.raises(_SamplerStarted):
        real_fit.run_real_fit_from_config(_config(tmp_path))

    assert not seen["files"] & set(FIGURES)
    assert "COMPLETE.json" not in seen["files"]

    for name in KEPT:
        assert (fit_dir / name).read_bytes() == before[name]


def test_a_refused_fit_keeps_the_earlier_figures(
    tmp_path: Path, stub_fit: SimpleNamespace
) -> None:
    before = _finished_fit(tmp_path)
    stub_fit.problem = "B"

    with pytest.raises(RuntimeError, match="refused before any of its products"):
        real_fit.run_real_fit_from_config(_config(tmp_path, upper=20.0))

    fit_dir = _fit_dir(tmp_path)

    assert {path.name: path.read_bytes() for path in fit_dir.iterdir()} == before


def test_only_the_figures_of_the_fit_of_that_mode_are_removed(
    tmp_path: Path,
) -> None:
    evidence_dir = _fit_dir(tmp_path)
    fast_dir = evidence_dir / "fast"
    fast_dir.mkdir(parents=True)

    for directory in (evidence_dir, fast_dir):
        for name in FIGURES + KEPT:
            (directory / name).write_text(name)

    removed = remove_diagnostic_figures(_config(tmp_path, mode="fast"), MODEL)

    assert sorted(path.name for path in removed) == sorted(FIGURES)
    assert {path.name for path in fast_dir.iterdir()} == set(KEPT)
    assert {path.name for path in evidence_dir.iterdir() if path.is_file()} == set(
        FIGURES + KEPT
    )
