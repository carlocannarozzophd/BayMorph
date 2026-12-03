"""The pocoMC backend maps every sampled BayMorph prior onto its distribution.

pocoMC samples the prior given as SciPy distributions, so each BayMorph prior
must map onto the distribution whose quantile function is its unit-cube
transform: the same support, cumulative distribution and density.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from scipy.special import ndtr

from baymorph.fitting import Parameter, ParameterSet, make_sampler
from baymorph.fitting.pocomc import _build_pocomc_prior
from baymorph.fitting.priors import (
    BetaPrior,
    LogUniformPrior,
    NormalPrior,
    UniformPrior,
)
from baymorph.fitting.problem import InferenceProblem

PRIORS = [
    UniformPrior(-2.0, 3.0),
    # The default single_sersic priors of flux and effective radius.
    LogUniformPrior(2279.1767560717535, 1438063313612.0173),
    LogUniformPrior(1.0, 571.4285714285714),
    BetaPrior(2.0, 5.0, lower=0.2, upper=1.0),
    NormalPrior(0.3, 2.0),
]


class _Recording:
    """Stand-in for the pocomc module that keeps the distributions."""

    class Prior:
        def __init__(self, distributions):
            self.distributions = list(distributions)


def _mapped(prior):
    parameters = ParameterSet([Parameter("p", prior=prior)])

    return _build_pocomc_prior(_Recording, parameters).distributions[0]


@pytest.mark.parametrize("prior", PRIORS, ids=lambda prior: type(prior).__name__)
def test_mapped_distribution_is_the_prior(prior):
    distribution = _mapped(prior)
    units = np.linspace(0.01, 0.99, 99)
    values = np.array([prior.transform(unit) for unit in units])

    # The quantile function is the transform, and the cumulative distribution
    # inverts it.
    np.testing.assert_allclose(distribution.ppf(units), values, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(distribution.cdf(values), units, rtol=0.0, atol=1e-12)

    # The density is the one the transform implies, 1 / (dT/du).
    step = 1e-6
    slope = np.array(
        [
            (prior.transform(unit + step) - prior.transform(unit - step))
            / (2.0 * step)
            for unit in units
        ]
    )
    np.testing.assert_allclose(
        distribution.logpdf(values), -np.log(slope), rtol=0.0, atol=1e-6
    )


def test_log_uniform_prior_maps_onto_the_normalized_reciprocal_density():
    prior = LogUniformPrior(1.0, 571.4285714285714)
    distribution = _mapped(prior)
    values = np.geomspace(prior.lower, prior.upper, 41)
    log_range = np.log(prior.upper / prior.lower)

    np.testing.assert_allclose(
        distribution.logpdf(values), -np.log(values) - np.log(log_range), rtol=1e-13
    )
    np.testing.assert_allclose(distribution.support(), (prior.lower, prior.upper))
    assert distribution.logpdf(0.999 * prior.lower) == -np.inf
    assert distribution.logpdf(1.001 * prior.upper) == -np.inf
    assert distribution.ppf(0.0) == prior.transform(0.0)
    assert distribution.ppf(1.0) == pytest.approx(prior.transform(1.0), rel=1e-14)


class _LogGaussianProblem(InferenceProblem):
    """A Gaussian likelihood in log x and in y, under the priors of the test."""

    def __init__(self):
        self.parameters = ParameterSet(
            [
                Parameter("x", prior=LogUniformPrior(1.0, 100.0)),
                Parameter("y", prior=UniformPrior(-5.0, 5.0)),
            ]
        )

    @property
    def ndim(self) -> int:
        return 2

    @property
    def parameter_names(self) -> list[str]:
        return ["x", "y"]

    def prior_transform(self, cube):
        priors = [parameter.prior for parameter in self.parameters.parameters]

        return np.array(
            [prior.transform(float(unit)) for prior, unit in zip(priors, cube)]
        )

    def log_likelihood(self, theta) -> float:
        x, y = np.asarray(theta, dtype=float)

        return float(
            stats.norm.logpdf(np.log(x), np.log(10.0), 0.3)
            + stats.norm.logpdf(y, 1.0, 0.5)
        )


def test_pocomc_evidence_with_a_log_uniform_parameter():
    # Z = [P(log 1 < u < log 100) / log 100] x [P(-5 < y < 5) / 10] for
    # u ~ N(log 10, 0.3) and y ~ N(1, 0.5). A uniform prior in x in place of
    # the log-uniform one would move log Z by about -0.72.
    lower, upper = np.log(1.0), np.log(100.0)
    exact = (
        np.log(ndtr((upper - np.log(10.0)) / 0.3) - ndtr((lower - np.log(10.0)) / 0.3))
        - np.log(upper - lower)
        + np.log(ndtr((5.0 - 1.0) / 0.5) - ndtr((-5.0 - 1.0) / 0.5))
        - np.log(10.0)
    )
    values = []

    for seed in (1, 2, 3, 4):
        config = {
            "name": "pocomc",
            "seed": seed,
            "execution": {"processes": 1, "progress": False},
            "init": {"n_effective": 512, "n_active": 256, "precondition": False},
            "run": {"n_total": 4096, "n_evidence": 4096},
        }
        result = make_sampler(config, problem=_LogGaussianProblem()).fit()
        values.append(result.evidence.logz)

    # pocoMC reports no uncertainty with these settings: the error is that of
    # the mean of the four runs.
    error = float(np.std(values, ddof=1) / np.sqrt(len(values)))

    assert error < 0.05
    assert abs(float(np.mean(values)) - exact) <= 4.0 * error
