"""The help and the error of ``baymorph init`` say what ``--force`` replaces.

``baymorph init --force`` copies the packaged example configurations and
tutorial notebooks over the files of the same name, so the edits made to them
are lost, while its help spoke only of writing into a non-empty directory and
its error said "Use --force to continue". Both now say that it replaces those
files, edits included, and keeps every other file, which is what it does.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from baymorph.cli import main

REPLACES = "replac"
FILES = "packaged example configurations and tutorial notebooks"


def test_the_help_of_force_says_what_it_replaces(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        main(["init", "--help"])

    help_text = " ".join(capsys.readouterr().out.split())

    assert f"{FILES} already there, edits included" in help_text
    assert "replacing the" in help_text
    assert "other files are kept" in help_text


def test_the_error_names_what_force_replaces(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "notes.txt").write_text("mine", encoding="utf-8")

    assert main(["init", str(project)]) == 1

    error = capsys.readouterr().err

    assert "Project directory is not empty" in error
    assert "Use --force" in error
    assert REPLACES in error
    assert FILES in error


def test_force_replaces_the_packaged_files_and_keeps_the_others(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    assert main(["init", str(project)]) == 0

    example = next((project / "configs").glob("*.yaml"))
    packaged = example.read_text(encoding="utf-8")
    example.write_text(packaged + "# edited\n", encoding="utf-8")
    own = project / "configs" / "my_galaxy.yaml"
    own.write_text("object: {name: mine}\n", encoding="utf-8")

    assert main(["init", str(project), "--force"]) == 0
    assert example.read_text(encoding="utf-8") == packaged
    assert own.read_text(encoding="utf-8") == "object: {name: mine}\n"
