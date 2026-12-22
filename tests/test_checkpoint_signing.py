"""Tests for the shared checkpoint-signature contracts."""

from __future__ import annotations

import json

import pytest

from baymorph.pipeline import multi_observation_fit, real_fit
from baymorph.pipeline.checkpoint_signing import (
    canonical_json_sha256,
    prepare_signed_sampler_checkpoint,
)


def _unused_signature() -> str:
    """Fail if a problem signature is computed when none is needed."""
    raise AssertionError(
        "The problem signature must not be computed."
    )


def test_canonical_json_serialization_is_pinned():
    """Every signature and completion marker depends on these exact bytes."""
    payload = {
        "schema": "test",
        "values": [1, 2.5, None, True],
        "nested": {
            "z": -0.5,
            "label": "Sérsic",
        },
    }

    assert canonical_json_sha256(payload) == (
        "0dbdb7e64eb30bcd61ab0b72259179ddb32ec9a9101f7a702ae2d2aa9bec367d"
    )


def test_canonical_json_rejects_non_finite_numbers():
    with pytest.raises(
        ValueError,
    ):
        canonical_json_sha256(
            {
                "value": float("nan"),
            }
        )


def test_checkpoint_schemas_are_owned_by_each_workflow():
    """Signature schemas are part of every recorded checkpoint target."""
    assert real_fit._CHECKPOINT_SCHEMAS == {
        "nautilus": "baymorph_nautilus_checkpoint_target_v1",
    }
    assert multi_observation_fit._CHECKPOINT_SCHEMAS == {
        "nautilus": (
            "baymorph_multi_observation_nautilus_checkpoint_target_v1"
        ),
    }


@pytest.mark.parametrize(
    "sampler_config",
    [
        {"name": "dynesty", "mode": "static", "init": {}, "run": {}},
        {"name": "pocomc", "init": {}, "run": {"n_total": 128}},
    ],
    ids=("dynesty", "pocomc"),
)
def test_backend_without_checkpoint_is_returned_unchanged(sampler_config):
    resolved = prepare_signed_sampler_checkpoint(
        sampler_config,
        schemas=real_fit._CHECKPOINT_SCHEMAS,
        checkpoint_directory=None,
        problem_signature=_unused_signature,
    )

    assert resolved is sampler_config


def test_undeclared_checkpoint_does_not_sign_the_problem():
    """Without a checkpoint path the configuration is copied, not signed."""
    sampler_config = {
        "name": "nautilus",
        "init": {
            "seed": 1,
        },
    }
    resolved = prepare_signed_sampler_checkpoint(
        sampler_config,
        schemas=real_fit._CHECKPOINT_SCHEMAS,
        checkpoint_directory=None,
        problem_signature=_unused_signature,
    )

    assert resolved == sampler_config
    assert resolved is not sampler_config


def test_an_automatic_path_needs_a_directory():
    with pytest.raises(ValueError, match="requires a pipeline-managed"):
        prepare_signed_sampler_checkpoint(
            {"name": "nautilus", "init": {"filepath": "auto"}},
            schemas=real_fit._CHECKPOINT_SCHEMAS,
            checkpoint_directory=None,
            problem_signature=_unused_signature,
        )


def _nautilus(*, execution=(), **init) -> dict:
    """Return a Nautilus block with an ``auto`` checkpoint and these changes."""
    return {
        "name": "nautilus",
        "seed": 3,
        "execution": {"processes": 4, "progress": True, **dict(execution)},
        "init": {"filepath": "auto", "resume": True, "n_live": 100, **init},
        "run": {"n_eff": 1000},
    }


def _sign(directory, sampler_config, *, problem="sha256:problem"):
    """Resolve and sign the checkpoint of one model directory."""
    return prepare_signed_sampler_checkpoint(
        sampler_config,
        schemas=real_fit._CHECKPOINT_SCHEMAS,
        checkpoint_directory=directory,
        problem_signature=lambda: problem,
    )


def _interrupted_fit(directory, sampler_config):
    """Leave the checkpoint and the signature of an interrupted fit."""
    _sign(directory, sampler_config)
    (directory / "nautilus_checkpoint.hdf5").touch()


def test_a_fit_resumes_after_a_change_that_alters_no_result(tmp_path):
    # The first run asked for no resume and showed its progress; the second
    # asks to resume, without progress, from a directory that was moved.
    _interrupted_fit(tmp_path / "first", _nautilus(resume=False))
    moved = (tmp_path / "first").rename(tmp_path / "moved")

    resolved = _sign(moved, _nautilus(execution={"progress": False}))

    assert resolved["init"]["filepath"] == str(moved / "nautilus_checkpoint.hdf5")


@pytest.mark.parametrize(
    "changed",
    [
        _nautilus(n_live=200),
        # A seed repeats a Nautilus fit only with the same number of processes.
        _nautilus(execution={"processes": 8}),
        {**_nautilus(), "seed": 4},
        {**_nautilus(), "run": {"n_eff": 2000}},
    ],
    ids=("n_live", "processes", "seed", "n_eff"),
)
def test_a_fit_does_not_resume_after_a_change_of_its_settings(tmp_path, changed):
    _interrupted_fit(tmp_path, _nautilus())

    with pytest.raises(RuntimeError, match="does not match"):
        _sign(tmp_path, changed)


def test_a_signature_without_its_checkpoint_is_replaced(tmp_path):
    """A run stopped before its first checkpoint does not block the next one."""
    signature = tmp_path / "nautilus_checkpoint.hdf5.target.json"
    _sign(tmp_path, _nautilus(), problem="sha256:first")
    _sign(tmp_path, _nautilus(), problem="sha256:corrected")

    recorded = json.loads(signature.read_text())
    assert recorded["target"]["problem_signature"] == "sha256:corrected"

    # Once the checkpoint exists, only the problem that it was made for resumes.
    (tmp_path / "nautilus_checkpoint.hdf5").touch()
    _sign(tmp_path, _nautilus(), problem="sha256:corrected")

    with pytest.raises(RuntimeError, match="does not match"):
        _sign(tmp_path, _nautilus(), problem="sha256:first")


def test_a_path_from_the_home_folder_is_signed_where_nautilus_writes(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    resolved = _sign(None, _nautilus(filepath="~/fit.hdf5"))

    assert resolved["init"]["filepath"] == str(tmp_path / "fit.hdf5")
    assert (tmp_path / "fit.hdf5.target.json").is_file()


def test_a_checkpoint_without_signature_is_refused(tmp_path):
    (tmp_path / "nautilus_checkpoint.hdf5").touch()

    with pytest.raises(RuntimeError, match="no BayMorph target signature"):
        _sign(tmp_path, _nautilus())
