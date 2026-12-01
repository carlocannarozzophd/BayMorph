"""The runner anchors data.mask_path to the project root, like the image path.

A configuration in a configs/ folder reads its relative paths from the
project directory, so it works from a notebook in notebooks/. The curated
mask, which defines the likelihood support, used to be left relative to the
working directory: the image was found under the project while the mask was
looked up elsewhere, or another file of the same name was taken.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from baymorph.runner import BayMorphRunner


def _write_config(path: Path, mask_path: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "object": {"name": "galaxy"},
                "data": {
                    "image_path": "data/galaxy.fits",
                    "mask_path": mask_path,
                    "mask_mode": "exact",
                },
                "outputs": {"root": "runs"},
            }
        ),
        encoding="utf-8",
    )


def test_the_mask_is_read_from_the_project_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    _write_config(project / "configs" / "galaxy.yaml", "data/galaxy_mask.fits")
    (project / "notebooks").mkdir()
    monkeypatch.chdir(project / "notebooks")

    runner = BayMorphRunner("configs/galaxy.yaml", verbose=False)
    data = runner.config["data"]
    root = project.resolve()

    assert data["image_path"] == str(root / "data" / "galaxy.fits")
    assert data["mask_path"] == str(root / "data" / "galaxy_mask.fits")
    assert runner.output_dir == root / "runs"


def test_an_absolute_mask_path_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mask = tmp_path / "masks" / "galaxy_mask.fits"
    _write_config(tmp_path / "project" / "configs" / "galaxy.yaml", str(mask))
    monkeypatch.chdir(tmp_path / "project")

    runner = BayMorphRunner("configs/galaxy.yaml", verbose=False)

    assert runner.config["data"]["mask_path"] == str(mask)


def test_a_configuration_outside_configs_keeps_its_relative_mask_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_config(tmp_path / "project" / "galaxy.yaml", "data/galaxy_mask.fits")
    monkeypatch.chdir(tmp_path / "project")

    runner = BayMorphRunner("galaxy.yaml", verbose=False)

    assert runner.config["data"]["mask_path"] == "data/galaxy_mask.fits"
    assert runner.config["data"]["image_path"] == "data/galaxy.fits"
