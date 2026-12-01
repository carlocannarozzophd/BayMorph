"""A leading '~' of outputs.root is the home directory, wherever it is read.

Only the anchoring of a configuration kept in a configs/ folder used to
expand it: a configuration elsewhere, or a dictionary, made a folder named
'~' in the working directory, while the FITS writer expanded the tilde itself
and wrote to the real home. The curated mask path had the same gap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from astropy.io import fits

from baymorph.cli import main
from baymorph.pipeline.config import resolve_config
from baymorph.pipeline.outputs import make_output_tree, object_output_dir
from baymorph.runner import BayMorphRunner


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the home directory at a scratch folder and work in another."""
    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir()
    work.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(work)

    return home


def _config(**data: Any) -> dict[str, Any]:
    return {
        "object": {"name": "galaxy"},
        "data": {"image_path": "image.fits", **data},
        "outputs": {"root": "~/bm_runs"},
    }


def test_the_resolved_root_and_mask_path_are_expanded(home: Path) -> None:
    resolved = resolve_config(_config(mask_path="~/masks/galaxy_mask.fits"))

    assert resolved["outputs"]["root"] == str(home / "bm_runs")
    assert resolved["data"]["mask_path"] == str(home / "masks" / "galaxy_mask.fits")


def test_an_unresolved_configuration_gives_the_same_directory(home: Path) -> None:
    config = {"object": {"name": "galaxy"}, "outputs": {"root": "~/bm_runs"}}

    assert object_output_dir(config) == home / "bm_runs" / "galaxy"


def test_the_output_tree_is_made_in_the_home_directory(home: Path) -> None:
    base = make_output_tree(_config())

    assert base == home / "bm_runs" / "galaxy"
    assert (base / "image_preparation").is_dir()
    assert not (Path.cwd() / "~").exists()


def test_the_runner_reads_the_same_root_from_a_mapping_and_from_files(
    home: Path, tmp_path: Path
) -> None:
    expected = home / "bm_runs" / "galaxy"

    assert BayMorphRunner(_config(), verbose=False).run_dir == expected

    for folder in ("project", "project/configs"):
        path = tmp_path / folder / "galaxy.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(_config()), encoding="utf-8")

        assert BayMorphRunner(path, verbose=False).run_dir == expected


def test_the_config_command_expands_the_output_root(home: Path) -> None:
    fits.writeto("galaxy.fits", np.zeros((21, 31)))

    status = main(
        [
            "config",
            "galaxy.fits",
            "--target-center",
            "--uniform-prior",
            "flux",
            "1",
            "1000",
            "--outputs-root",
            "~/bm_runs",
        ]
    )

    assert status == 0

    written = yaml.safe_load(Path("galaxy.yaml").read_text(encoding="utf-8"))

    assert written["outputs"]["root"] == str((home / "bm_runs").resolve())
    assert not (Path.cwd() / "~").exists()
