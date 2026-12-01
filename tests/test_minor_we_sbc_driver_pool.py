"""The SBC driver script passes its pool size as the sampler process count."""

from __future__ import annotations

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from baymorph.fitting import Parameter, ParameterSet, make_sampler
from baymorph.fitting.execution import resolve_sampler_execution
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.likelihood import GaussianImageLikelihood
from baymorph.pipeline.config import validate_sampler_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _driver():
    """Load the SBC driver script without running it."""
    path = PROJECT_ROOT / "scripts" / "run_multi_observation_sbc_case.py"
    spec = importlib.util.spec_from_file_location("sbc_case_driver", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


@pytest.mark.parametrize("pool", [10, 1])
def test_driver_pool_is_the_process_count_of_the_execution_section(pool):
    config = _driver().build_sampler(pool)

    validate_sampler_config(config)

    assert "pool" not in config["init"]
    assert resolve_sampler_execution(config["execution"]).processes == pool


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


class _SamplerReached(Exception):
    """Raised by the stand-in pocoMC sampler instead of sampling."""


def test_driver_sampler_reaches_pocomc_with_its_pool(monkeypatch):
    received = {}
    pool = object()

    class FakePrior:
        def __init__(self, distributions):
            self.distributions = distributions

    class FakeSampler:
        def __init__(self, **kwargs):
            received.update(kwargs)
            raise _SamplerReached

    @contextmanager
    def fake_sampler_pool(processes, **kwargs):
        received["processes"] = processes
        yield pool

    monkeypatch.setitem(
        sys.modules,
        "pocomc",
        SimpleNamespace(Prior=FakePrior, Sampler=FakeSampler),
    )
    monkeypatch.setattr("baymorph.fitting.pocomc.sampler_pool", fake_sampler_pool)

    backend = make_sampler(_driver().build_sampler(10), problem=_problem())

    with pytest.raises(_SamplerReached):
        backend.fit()

    assert received["processes"] == 10
    assert received["pool"] is pool
    assert received["random_state"] == 42
    assert received["n_effective"] == 512
