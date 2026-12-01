"""The install hints of the target selector name an extra BayMorph defines."""

from __future__ import annotations

import builtins
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

from baymorph.plotting.target_selector import TargetSelector

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _defined_extras() -> set[str]:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]

    return set(project["optional-dependencies"])


def _named_extras(message: str) -> list[str]:
    return re.findall(r"baymorph\[([^\]]+)\]", message)


def test_a_missing_frontend_names_a_defined_extra(monkeypatch) -> None:
    real_import = builtins.__import__

    def refuse_frontend(name, *args, **kwargs):
        if name.split(".")[0] in {"plotly", "ipywidgets"}:
            raise ImportError(f"No module named {name!r}")

        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse_frontend)

    with pytest.raises(ImportError) as error:
        TargetSelector(np.ones((5, 5)))._build_frontend()

    named = _named_extras(str(error.value))

    assert named == ["interactive"]
    assert set(named) <= _defined_extras()


def test_a_frontend_that_cannot_start_names_a_defined_extra(monkeypatch) -> None:
    graph_objects = pytest.importorskip("plotly.graph_objects")
    pytest.importorskip("ipywidgets")

    def broken_widget(*args, **kwargs):
        raise ImportError("No module named 'anywidget'")

    monkeypatch.setattr(graph_objects, "FigureWidget", broken_widget, raising=False)

    with pytest.raises(RuntimeError) as error:
        TargetSelector(np.ones((5, 5)))._build_frontend()

    named = _named_extras(str(error.value))

    assert named == ["interactive"]
    assert set(named) <= _defined_extras()
