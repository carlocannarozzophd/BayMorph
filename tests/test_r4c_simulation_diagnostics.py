"""The simulation knows every file it writes, the PSF figure included."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from baymorph.pipeline.config import load_config, resolve_config
from baymorph.pipeline.outputs import pipeline_paths
from baymorph.pipeline.simulation import (
    _simulation_output_paths,
    run_simulation_from_config,
)

ROOT = Path(__file__).resolve().parents[1]

FIGURE = Path("psf") / "diagnostics" / "empirical_psf_diagnostic.pdf"


def _config(tmp_path: Path, *, overwrite: bool) -> dict[str, Any]:
    config = load_config(ROOT / "configs" / "simulated_galaxy.yaml")
    config["data"]["image_path"] = str(tmp_path / "input" / "galaxy.fits")
    config["outputs"] = {"root": str(tmp_path / "runs"), "overwrite": overwrite}

    return config


def _tree(root: Path) -> list[tuple[str, bool, int, int]]:
    """Return the names, kinds, sizes and modification times under a root."""
    return sorted(
        (
            path.relative_to(root).as_posix(),
            path.is_dir(),
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for path in [root, *root.rglob("*")]
    )


def test_a_psf_figure_alone_stops_the_simulation_before_any_write(
    tmp_path: Path,
) -> None:
    figure = tmp_path / "runs" / "simulated_galaxy" / FIGURE
    figure.parent.mkdir(parents=True)
    figure.write_bytes(b"figure of an earlier realization")
    before = _tree(tmp_path)

    with pytest.raises(FileExistsError, match="outputs.overwrite is false") as raised:
        run_simulation_from_config(_config(tmp_path, overwrite=False))

    message = str(raised.value)
    assert str(figure) in message
    assert "psf.fits" not in message
    assert _tree(tmp_path) == before
    assert figure.read_bytes() == b"figure of an earlier realization"


def test_the_check_lists_every_file_the_simulation_writes(tmp_path: Path) -> None:
    config = _config(tmp_path, overwrite=True)
    run_simulation_from_config(config)

    figure = pipeline_paths(resolve_config(config))["psf"]["diagnostic_figure"]
    assert figure == tmp_path / "runs" / "simulated_galaxy" / FIGURE
    assert figure.is_file()

    written = {path for path in tmp_path.rglob("*") if path.is_file()}
    assert written == set(_simulation_output_paths(resolve_config(config)))
