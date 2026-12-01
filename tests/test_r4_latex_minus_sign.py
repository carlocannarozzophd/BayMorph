"""A Matplotlib that drops the LaTeX minus sign is refused for LaTeX figures."""

from __future__ import annotations

import matplotlib
import pytest

from baymorph.plotting import style


def _latex_on_path(monkeypatch) -> None:
    monkeypatch.setattr(style.shutil, "which", lambda name: f"/usr/bin/{name}")


def test_latex_figures_are_refused_with_matplotlib_3_11_0(monkeypatch):
    _latex_on_path(monkeypatch)
    monkeypatch.setattr(matplotlib, "__version__", "3.11.0")

    with pytest.raises(RuntimeError, match="drops the minus sign"):
        style.require_latex()


@pytest.mark.parametrize("version", ["3.10.8", "3.11.1", "3.11.2"])
def test_other_matplotlib_versions_are_accepted(monkeypatch, version):
    _latex_on_path(monkeypatch)
    monkeypatch.setattr(matplotlib, "__version__", version)

    style.require_latex()


def test_mathtext_figures_do_not_need_latex(monkeypatch):
    monkeypatch.setattr(matplotlib, "__version__", "3.11.0")
    monkeypatch.setattr(style.shutil, "which", lambda name: None)

    style.set_plot_style(usetex=False)

    assert matplotlib.rcParams["text.usetex"] is False
