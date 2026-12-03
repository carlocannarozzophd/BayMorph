"""Tests for the hidden ``baymorph app`` command of the command-line interface."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import baymorph
from baymorph.cli import _build_parser, main

PUBLIC_COMMANDS = ("examples", "init", "config", "run")
PLATFORM_MESSAGE = "The BayMorph browser application runs on macOS and Linux."


def _help(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit) as raised:
        main(argv)

    assert raised.value.code == 0

    return capsys.readouterr().out


def test_app_is_absent_from_the_help_of_baymorph(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = _help(["--help"], capsys)
    usage = text.split("\n\n")[0]

    assert usage.startswith("usage: baymorph")
    assert not re.search(r"\bapp\b", text)

    for command in PUBLIC_COMMANDS:
        assert re.search(rf"\b{command}\b", usage), command
        assert re.search(rf"^\s+{command}\s", text, re.MULTILINE), command


def test_the_usage_line_lists_every_public_command() -> None:
    # The metavar is written by hand, to keep app out of the usage line: a new
    # public command must be added to it, or it would drop out of that line.
    parser = _build_parser()
    (commands,) = [
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    ]
    listed = [choice.dest for choice in commands._choices_actions]

    assert tuple(listed) == PUBLIC_COMMANDS
    assert commands.metavar == "{" + ",".join(listed) + "}"
    assert set(commands.choices) == {*PUBLIC_COMMANDS, "app"}


def test_the_help_of_app_says_it_is_a_preview(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = _help(["app", "--help"], capsys)

    assert text.startswith("usage: baymorph app")
    assert "preview" in text
    assert "--port" in text and "--no-browser" in text


def test_app_stops_on_windows_before_importing_the_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delitem(sys.modules, "baymorph.app.server", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")

    status = main(["app", str(tmp_path), "--no-browser"])

    assert status == 1
    assert capsys.readouterr().err == f"baymorph: error: {PLATFORM_MESSAGE}\n"
    assert "baymorph.app.server" not in sys.modules


def test_app_needs_an_existing_project_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delitem(sys.modules, "baymorph.app.server", raising=False)
    missing = tmp_path / "missing"
    a_file = tmp_path / "galaxy.fits"
    a_file.write_bytes(b"")

    for project in (missing, a_file):
        assert main(["app", str(project), "--no-browser"]) == 1

        error = capsys.readouterr().err

        assert error.startswith("baymorph: error: The project is not an existing")
        assert str(project) in error

    assert "baymorph.app.server" not in sys.modules


@pytest.mark.parametrize("port", ["-1", "65536", "80.5", "http", ""])
def test_app_refuses_a_port_outside_0_to_65535(
    tmp_path: Path,
    port: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["app", str(tmp_path), "--port", port])

    assert raised.value.code == 2
    assert "is not a port number" in capsys.readouterr().err


def test_app_hands_its_options_to_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from baymorph.app import server

    calls = []

    def fake_serve(project, *, port, open_browser):
        calls.append((project, port, open_browser))
        return 0

    monkeypatch.setattr(server, "serve", fake_serve)

    assert main(["app", str(tmp_path), "--port", "8765", "--no-browser"]) == 0
    assert main(["app", str(tmp_path)]) == 0

    assert calls == [(tmp_path, 8765, False), (tmp_path, 0, True)]


def test_importing_the_cli_does_not_import_the_server(tmp_path: Path) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(baymorph.__file__).resolve().parents[1])
    probe = (
        "import sys, baymorph.cli\n"
        "print(sorted(name for name in sys.modules "
        "if name.startswith('baymorph.app')))\n"
    )

    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "[]"


def test_the_page_describes_the_modes_with_the_words_of_run() -> None:
    """The Run inspector quotes the --mode help of ``baymorph run`` verbatim."""
    parser = _build_parser()
    commands = next(
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    mode = next(
        action
        for action in commands.choices["run"]._actions
        if "--mode" in action.option_strings
    )
    page = (
        Path(baymorph.__file__).resolve().parent
        / "app"
        / "static"
        / "js"
        / "components"
        / "run.js"
    ).read_text(encoding="utf-8")

    for phrase in (
        "nested sampling with Bayesian evidence",
        "an approximate posterior in minutes, without evidence",
    ):
        assert phrase in mode.help, phrase
        assert phrase in page, phrase
