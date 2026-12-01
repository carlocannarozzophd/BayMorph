"""The pocoMC adapter keeps every weighted particle of the sampler."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from baymorph.fitting import Parameter, ParameterSet, PocoMCFitter
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.likelihood import GaussianImageLikelihood

# Five particles; the last two carry the smallest weights, the ones that
# pocoMC's default trimming drops.
SAMPLES = np.array([[0.0], [0.1], [-0.1], [0.8], [-0.9]])
WEIGHTS = np.array([0.3, 0.3, 0.3, 0.06, 0.04])
LOG_LIKELIHOOD = np.array([-0.1, -0.2, -0.2, -3.0, -3.5])
LOG_PRIOR = np.full(5, -0.7)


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


def _fake_pocomc(calls):
    class FakePrior:
        def __init__(self, distributions):
            self.distributions = distributions

    class FakeSampler:
        def __init__(self, **kwargs):
            self.results = {}

        def run(self, **kwargs):
            pass

        def posterior(self, trim_importance_weights=True, **kwargs):
            calls.append({"trim_importance_weights": trim_importance_weights, **kwargs})
            keep = slice(None) if not trim_importance_weights else slice(0, 3)
            weights = WEIGHTS[keep] / WEIGHTS[keep].sum()

            return SAMPLES[keep], weights, LOG_LIKELIHOOD[keep], LOG_PRIOR[keep]

        def evidence(self):
            return -2.5, 0.15

    return SimpleNamespace(Prior=FakePrior, Sampler=FakeSampler)


def test_pocomc_posterior_keeps_every_weighted_particle(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "pocomc", _fake_pocomc(calls))

    result = PocoMCFitter(problem=_problem()).run(
        init_kwargs={"n_effective": 64, "n_active": 32, "random_state": 42},
        run_kwargs={"n_total": 128, "progress": False},
    )

    assert calls == [{"trim_importance_weights": False}]
    assert len(result.samples) == len(SAMPLES)
    np.testing.assert_array_equal(result.samples, SAMPLES)
    assert result.weights == pytest.approx(WEIGHTS / WEIGHTS.sum())
    np.testing.assert_array_equal(result.log_likelihood, LOG_LIKELIHOOD)
