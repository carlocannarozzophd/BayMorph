"""A refused fit leaves the earlier products of its model byte-identical.

The priors, the problem and the signed checkpoint of a model fit are
validated before its completion marker is removed and its resolved
configuration is written. No sampler runs here: the problem and the sampler
are stubs, and the checkpoint signature is the real one.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import baymorph.pipeline.real_fit as real_fit

MODEL = "single_sersic"


class _SamplerStarted(Exception):
    """Raised by the stub sampler in place of a sampling."""


def _config(tmp_path: Path, *, upper: float, resume: bool = True) -> dict:
    return {
        "object": {"name": "target"},
        "data": {
            "image_path": str(tmp_path / "image.fits"),
            "target_position": {"x": 2.0, "y": 2.0},
        },
        "outputs": {"root": str(tmp_path / "runs"), "overwrite": True},
        "fit": {
            "models": [MODEL],
            "sampler": {
                "name": "nautilus",
                "init": {"filepath": "auto", "resume": resume},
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
def stub_fit(monkeypatch):
    """Stub everything but the order of the fit and its checkpoint signature."""
    state = SimpleNamespace(problem="A", sampler_calls=[], on_sampling=None)

    def no_observation(data):
        raise FileNotFoundError(data["image_path"])

    def make_sampler(config, *, problem):
        state.sampler_calls.append(config)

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


def _fit_files(tmp_path: Path) -> dict[str, Path]:
    fit_dir = tmp_path / "runs" / "target" / "fits" / MODEL

    return {
        "complete": fit_dir / "COMPLETE.json",
        "config": fit_dir / "config_resolved.yaml",
        "checkpoint": fit_dir / "nautilus_checkpoint.hdf5",
        "signature": fit_dir / "nautilus_checkpoint.hdf5.target.json",
    }


def _finished_fit(tmp_path: Path, stub_fit) -> dict[str, bytes]:
    """Leave the products of a finished fit of problem A; return their bytes."""
    with pytest.raises(_SamplerStarted):
        real_fit.run_real_fit_from_config(_config(tmp_path, upper=12.0))

    files = _fit_files(tmp_path)
    files["checkpoint"].write_bytes(b"checkpoint of problem A")
    files["complete"].write_text('{"model": "single_sersic"}\n')

    return {name: path.read_bytes() for name, path in files.items()}


def test_a_changed_problem_under_overwrite_leaves_the_products_unchanged(
    tmp_path: Path, stub_fit
) -> None:
    before = _finished_fit(tmp_path, stub_fit)
    stub_fit.problem = "B"
    stub_fit.sampler_calls.clear()

    with pytest.raises(RuntimeError) as error:
        real_fit.run_real_fit_from_config(_config(tmp_path, upper=20.0))

    message = str(error.value)
    assert "does not match the current scientific problem" in message
    assert "refused before any of its products changed" in message
    assert "outputs.overwrite does not remove a sampler checkpoint" in message
    assert "new object.name" in message

    after = {name: path.read_bytes() for name, path in _fit_files(tmp_path).items()}
    assert after == before
    assert stub_fit.sampler_calls == []


def test_a_checkpoint_refused_without_resume_leaves_the_products_unchanged(
    tmp_path: Path, stub_fit
) -> None:
    before = _finished_fit(tmp_path, stub_fit)
    stub_fit.sampler_calls.clear()

    with pytest.raises(FileExistsError, match="resume: true to continue"):
        real_fit.run_real_fit_from_config(_config(tmp_path, upper=12.0, resume=False))

    after = {name: path.read_bytes() for name, path in _fit_files(tmp_path).items()}
    assert after == before
    assert stub_fit.sampler_calls == []


def test_a_compatible_fit_replaces_marker_and_configuration_before_sampling(
    tmp_path: Path, stub_fit
) -> None:
    before = _finished_fit(tmp_path, stub_fit)
    files = _fit_files(tmp_path)
    seen = {}

    def on_sampling() -> None:
        seen["complete"] = files["complete"].exists()
        seen["config"] = files["config"].read_bytes()

    stub_fit.on_sampling = on_sampling

    with pytest.raises(_SamplerStarted):
        real_fit.run_real_fit_from_config(_config(tmp_path, upper=12.0))

    assert seen["complete"] is False
    assert seen["config"] == before["config"]
    assert files["signature"].read_bytes() == before["signature"]


@pytest.mark.parametrize(
    ("option", "message"),
    [
        (object(), "cannot be recorded in its completion marker"),
        (Path("scratch"), "cannot be written as YAML"),
    ],
    ids=["object", "path"],
)
def test_an_unrecordable_option_stops_the_fit_before_its_products_change(
    tmp_path: Path, stub_fit, option: object, message: str
) -> None:
    before = _finished_fit(tmp_path, stub_fit)
    stub_fit.sampler_calls.clear()
    config = _config(tmp_path, upper=12.0)
    config["fit"]["sampler"]["init"]["native_option"] = option

    with pytest.raises(TypeError, match=message):
        real_fit.run_real_fit_from_config(config)

    after = {name: path.read_bytes() for name, path in _fit_files(tmp_path).items()}
    assert after == before
    assert stub_fit.sampler_calls == []
