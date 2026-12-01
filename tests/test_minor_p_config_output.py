"""baymorph config never replaces an existing configuration file.

The written file is meant to be edited by hand, for example to declare the
effective gain or to tune the priors, and the command used to replace it
silently when repeated. It now stops with status 1 and leaves the file as it
is; --overwrite, which only writes outputs.overwrite, does not change that.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from baymorph.cli import main

ARGUMENTS = ["--target-center", "--uniform-prior", "flux", "1", "1000"]


@pytest.fixture
def fits_path(tmp_path: Path) -> Path:
    path = tmp_path / "galaxy.fits"
    fits.writeto(path, np.zeros((21, 31)))

    return path


@pytest.mark.parametrize("extra", [[], ["--overwrite"]], ids=["plain", "overwrite"])
def test_an_edited_configuration_is_not_replaced(
    fits_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
) -> None:
    output = tmp_path / "galaxy.yaml"
    command = ["config", str(fits_path), *ARGUMENTS, "--output", str(output)]

    assert main(command) == 0

    edited = output.read_text(encoding="utf-8") + "# effective gain declared\n"
    output.write_text(edited, encoding="utf-8")
    capsys.readouterr()

    assert main([*command, *extra]) == 1

    error = capsys.readouterr().err
    assert "exists already" in error
    assert "Remove it" in error
    assert output.read_text(encoding="utf-8") == edited


def test_the_default_path_is_protected_too(
    fits_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    command = ["config", str(fits_path), *ARGUMENTS]

    assert main(command) == 0

    written = (tmp_path / "galaxy.yaml").read_text(encoding="utf-8")

    assert main(command) == 1
    assert "exists already" in capsys.readouterr().err
    assert (tmp_path / "galaxy.yaml").read_text(encoding="utf-8") == written


def test_another_path_is_written(fits_path: Path, tmp_path: Path) -> None:
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"

    assert main(["config", str(fits_path), *ARGUMENTS, "--output", str(first)]) == 0
    assert main(["config", str(fits_path), *ARGUMENTS, "--output", str(second)]) == 0
    assert second.is_file()
