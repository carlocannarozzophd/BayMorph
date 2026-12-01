"""object.name is one directory name inside outputs.root.

The products of a target are written to outputs.root/object.name. An empty
name used to write them into the root itself, '..' into its parent, an
absolute name anywhere, and a name with a separator deeper inside the root;
each is now refused at validation, before any directory is made.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits

from baymorph.cli import main
from baymorph.pipeline.config import resolve_config, validate_config
from baymorph.pipeline.outputs import make_output_tree
from baymorph.runner import BayMorphRunner


def _config(name: Any, root: Path | str = "runs") -> dict[str, Any]:
    return {
        "object": {"name": name},
        "data": {"image_path": "image.fits"},
        "outputs": {"root": str(root)},
    }


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("", "non-empty name"),
        ("   ", "non-empty name"),
        (None, "non-empty name"),
        (".", "one directory name"),
        ("..", "one directory name"),
        ("../escape", "one directory name"),
        ("a/b", "one directory name"),
        ("/tmp/elsewhere", "one directory name"),
        ("..\\escape", "one directory name"),
    ],
    ids=[
        "empty",
        "blank",
        "null",
        "dot",
        "dotdot",
        "parent",
        "nested",
        "absolute",
        "backslash",
    ],
)
def test_an_unsafe_object_name_is_refused(name: Any, message: str) -> None:
    config = _config(name)

    with pytest.raises(ValueError, match=message):
        validate_config(config)

    with pytest.raises(ValueError, match=message):
        resolve_config(config)

    with pytest.raises(ValueError, match=message):
        BayMorphRunner(config, verbose=False)


@pytest.mark.parametrize("name", ["galaxy", "target 12345", "galaxy4472.v2", "a..b", 12345])
def test_a_directory_name_is_accepted(name: Any) -> None:
    assert resolve_config(_config(name))["object"]["name"] == str(name)


@pytest.mark.parametrize("name", ["..", "", "absolute"])
def test_no_directory_is_made_for_a_refused_name(tmp_path: Path, name: str) -> None:
    root = tmp_path / "project" / "runs"
    elsewhere = tmp_path / "elsewhere"

    if name == "absolute":
        name = str(elsewhere)

    with pytest.raises(ValueError, match="object.name"):
        make_output_tree(_config(name, root=root))

    assert not (tmp_path / "project").exists()
    assert not elsewhere.exists()


def test_the_config_command_refuses_an_escaping_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fits_path = tmp_path / "galaxy.fits"
    output_path = tmp_path / "galaxy.yaml"
    fits.writeto(fits_path, np.zeros((21, 31)))

    status = main(
        [
            "config",
            str(fits_path),
            "--target-center",
            "--uniform-prior",
            "flux",
            "1",
            "1000",
            "--output",
            str(output_path),
            "--object-name",
            "../../escape",
        ]
    )

    assert status == 1
    assert "object.name '../../escape'" in capsys.readouterr().err
    assert not output_path.exists()
