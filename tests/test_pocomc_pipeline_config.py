"""Tests of the configuration of pocoMC: its fits resume no saved state."""

from __future__ import annotations

import pytest

from baymorph.pipeline.config import resolve_config, validate_sampler_config
from baymorph.pipeline.multi_observation_config import (
    resolve_multi_observation_observation_configs,
)


def _sampler(**run) -> dict:
    """Return a pocoMC sampler block with these options of its run."""
    return {"name": "pocomc", "init": {"n_effective": 512}, "run": run}


@pytest.mark.parametrize("path", ["auto", "states/pmc_5.state"])
def test_a_state_to_resume_is_refused(path) -> None:
    """A state of pocoMC does not say which problem it was made for.

    BayMorph signed the path ``auto``, a file that pocoMC never writes, so the
    first run stopped on the missing file and no later one could resume.
    """
    sampler = _sampler(resume_state_path=path)

    with pytest.raises(ValueError, match="resume_state_path is not supported"):
        validate_sampler_config(sampler)

    with pytest.raises(ValueError, match="fit.sampler.init.filepath: auto"):
        resolve_config(
            {
                "object": {"name": "galaxy"},
                "data": {"image_path": "image.fits"},
                "outputs": {"root": "runs"},
                "fit": {"sampler": sampler},
            }
        )

    # A joint fit, before any configuration of an observation is read.
    with pytest.raises(ValueError, match="resume_state_path is not supported"):
        resolve_multi_observation_observation_configs(
            {
                "observations": {"g": {"config_path": "g.yaml"}},
                "fit": {"sampler": sampler},
            }
        )


@pytest.mark.parametrize("run", [{}, {"resume_state_path": None}, {"save_every": 5}])
def test_the_other_options_of_the_run_are_kept(run) -> None:
    sampler = _sampler(**run)

    validate_sampler_config(sampler)

    assert sampler["run"] == run
