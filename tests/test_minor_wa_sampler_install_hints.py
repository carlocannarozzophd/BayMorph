"""A sampler that cannot be imported is named by its own package."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from baymorph.fitting import Parameter, ParameterSet, PocoMCFitter
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.fitting.nautilus import NautilusFitter
from baymorph.likelihood import GaussianImageLikelihood

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


class _ConstantImageModel:
    def __init__(self, x):
        self.x = float(x)

    def render(self, shape):
        return np.full(shape, self.x)


def _problem():
    return ImageInferenceProblem(
        model_factory=lambda x: _ConstantImageModel(x),
        parameters=ParameterSet([Parameter("x", -1.0, 1.0)]),
        likelihood=GaussianImageLikelihood(
            data=np.zeros((2, 2)), noise=np.ones((2, 2))
        ),
    )


@pytest.mark.parametrize(
    ("module", "fitter", "package"),
    [
        ("nautilus", NautilusFitter, "nautilus-sampler"),
        ("pocomc", PocoMCFitter, "pocomc"),
    ],
)
def test_a_missing_sampler_names_its_package(monkeypatch, module, fitter, package):
    # A None entry in sys.modules makes the import raise ImportError.
    monkeypatch.setitem(sys.modules, module, None)

    with pytest.raises(ImportError) as error:
        fitter(problem=_problem()).run()

    message = str(error.value)

    assert f"`pip install {package}`" in message
    assert "baymorph[" not in message
    assert "optional" not in message


@pytest.mark.parametrize("package", ["nautilus-sampler", "pocomc"])
def test_the_named_packages_are_dependencies_of_baymorph(package):
    dependencies = tomllib.loads(PYPROJECT.read_text())["project"]["dependencies"]

    assert any(entry.startswith(package) for entry in dependencies)
