"""User-facing text names no internal decision identifier.

An identifier is ``AD-`` followed by three digits. The messages of the package
(exceptions, warnings, printed text and command-line help), the shipped
notebooks and the example configuration state their rules in plain words.
Product metadata keeps the identifier it records; docstrings and comments are
not checked, nor are the header conventions, whose files are kept equal to
the copies of the new preparation.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from baymorph.cli import main
from baymorph.pipeline.multi_observation_config import (
    build_multi_observation_parameter_layout,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = PROJECT_ROOT / "baymorph"
RESOURCES = PACKAGE / "resources"
IDENTIFIER = re.compile(r"\bAD-\d{3}\b")

# The source of each of these modules enters the identity of the products it
# computes, the sky-correlation calibration and its nearest-neighbour
# factorization, which a fit compares: any change of its text refuses the
# products made before.
UNSCANNED_MODULES = frozenset(
    {
        "baymorph/core/correlated_noise.py",
        "baymorph/likelihood/vecchia_gaussian.py",
    }
)


def _shipped_text_files() -> list[Path]:
    """Return the shipped notebooks and configurations, root and packaged."""
    files: list[Path] = []

    for folder, pattern in (("notebooks", "*.ipynb"), ("configs", "*.yaml")):
        for packaged in sorted((RESOURCES / folder).glob(pattern)):
            files.extend([PROJECT_ROOT / folder / packaged.name, packaged])

    return files


def _lines_with_identifier(text: str) -> list[str]:
    """Return the numbered lines of a text that hold an identifier."""
    return [
        f"{number}: {line.strip()}"
        for number, line in enumerate(text.splitlines(), start=1)
        if IDENTIFIER.search(line)
    ]


@pytest.mark.parametrize(
    "path",
    _shipped_text_files(),
    ids=lambda path: path.relative_to(PROJECT_ROOT).as_posix(),
)
def test_shipped_notebooks_and_configurations_name_no_identifier(
    path: Path,
) -> None:
    assert _lines_with_identifier(path.read_text(encoding="utf-8")) == []


def _is_print_or_warning(call: ast.Call) -> bool:
    """Return whether a call is ``print`` or ``warnings.warn``."""
    function = call.func

    if isinstance(function, ast.Name):
        return function.id == "print"

    return (
        isinstance(function, ast.Attribute)
        and function.attr == "warn"
        and isinstance(function.value, ast.Name)
        and function.value.id == "warnings"
    )


def _message_nodes(tree: ast.AST) -> list[ast.AST]:
    """Return what a module raises, warns, prints or gives as ``help``."""
    nodes: list[ast.AST] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and node.exc is not None:
            nodes.append(node.exc)
        elif isinstance(node, ast.Call) and _is_print_or_warning(node):
            nodes.extend([*node.args, *(keyword.value for keyword in node.keywords)])
        elif isinstance(node, ast.keyword) and node.arg == "help":
            nodes.append(node.value)

    return nodes


def test_raised_warned_printed_and_help_texts_name_no_identifier() -> None:
    """Every string literal written in such a call is checked.

    A text built elsewhere and passed by name is not seen; the preparation
    front (``baymorph/preparation``) is outside this check.
    """
    found = []

    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PROJECT_ROOT).as_posix()

        if relative.startswith("baymorph/preparation/"):
            continue

        if relative in UNSCANNED_MODULES:
            continue

        tree = ast.parse(path.read_text(encoding="utf-8"))

        for node in _message_nodes(tree):
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.Constant)
                    and isinstance(child.value, str)
                    and IDENTIFIER.search(child.value)
                ):
                    found.append(f"{relative}:{child.lineno}: {child.value!r}")

    assert found == []


def test_the_hint_for_the_legacy_sky_parameter_states_the_rule() -> None:
    config = {
        "observations": {
            "g": {"config_path": "g.yaml"},
            "r": {"config_path": "r.yaml"},
        },
        "fit": {
            "models": ["single_sersic"],
            "multi_observation": {"parameters": {"sky": {}}},
        },
    }

    with pytest.raises(ValueError, match="legacy 'sky' parameter") as caught:
        build_multi_observation_parameter_layout(config)

    message = str(caught.value)

    assert "as 'background_level' with independent coupling." in message
    assert IDENTIFIER.search(message) is None


def test_the_config_command_says_why_measured_sky_is_not_offered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An image of exact zeros has no sky that may give the effective gain."""
    fits_path = tmp_path / "galaxy.fits"
    fits.writeto(fits_path, np.zeros((21, 31)))

    monkeypatch.setattr(
        "sys.argv",
        [
            "baymorph",
            "config",
            str(fits_path),
            "--target-center",
            "--uniform-prior",
            "flux",
            "1",
            "1000",
            "--output",
            str(tmp_path / "galaxy.yaml"),
        ],
    )

    assert main() == 0

    printed = capsys.readouterr().out

    assert (
        "so it cannot give the effective gain: measured_sky failed and is not "
        "offered. Declare fit.likelihood.effective_gain (declared, sky_level or "
        "absent) before running the fit."
    ) in printed
    assert IDENTIFIER.search(printed) is None
