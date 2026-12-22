"""Tests of the precision rule of the fast backend.

The rule bounds the Monte Carlo error of the ends of the 68 % and 95 % credible
intervals of every sampled parameter: a pairs bootstrap of the reported weighted
draws estimates the error of each end, and a fit is precise when 1.25 times that
error is at most 0.10 of the matching half-width. The rule runs on a fit that no
other flag makes unreliable. An imprecise fit repeats its importance draws once,
with four times the draws, from the same proposal and the same state of the
generator, adapting the proposal again: the extended fit is the fit of that many
draws, and its flags and precision are judged on the extended draws, which it
returns. A fit still imprecise then is unreliable. The rule certifies the
precision of the ends, not their accuracy: a bias of the method is outside it.

Two named switches of the module decide which flagged fits are drawn again:
``EXTEND_PARETO_FLAGGED`` (a Pareto shape above 0.7 and at most 0.9) and
``EXTENSION_DOMAIN_GATE`` (a fit whose first draws are flagged is drawn again, or
kept, only inside the extension domain).

Implementation constraints the tests rely on:

1. the bootstrap uses ``numpy.random.default_rng((seed, 1))`` and draws the indices
   of each resample with one ``rng.integers(0, count, count)`` call, resample after
   resample (the reference below gives the same numbers);
2. the backend reads ``PRECISION_TOLERANCE``, ``interval_precision``,
   ``_adapted_proposal`` and ``pareto_smoothed_log_weights`` through the module at
   call time, so that the tests can replace them;
3. the record ``precision`` is computed on the draws and weights of the returned
   posterior, with the fit's seed; non-finite ratios are recorded as None, and
   ``worst``, ``precise`` and ``parameters`` are None when the rule did not run.
"""

from __future__ import annotations

import dataclasses
import json
import pickle

import numpy as np
import pytest
from scipy import integrate, stats

from baymorph.fitting import Parameter, ParameterSet, make_sampler
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.fitting.priors import UniformPrior
from baymorph.fitting.problem import InferenceProblem
from baymorph.likelihood import GaussianImageLikelihood
from baymorph.models import validated_domains
from baymorph.models.validated_domains import fast_extension_domain
from baymorph.pipeline.real_fit import (
    _build_image_inference_problem,
    _make_model_factory,
)

from baymorph.fitting import fast
from baymorph.fitting.fast import (
    ADAPTATION_DRAWS_PER_PARAMETER,
    CATASTROPHIC_EFFECTIVE_SAMPLE_SIZE,
    EXTENSION_FACTOR,
    FAST_BACKEND_NAME,
    FAST_METHOD,
    FLAG_ADAPTATION,
    FLAG_BETTER_POINT,
    FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC,
    FLAG_HESSIAN,
    FLAG_HESSIAN_SUPPORT,
    FLAG_INTERVALS_IMPRECISE,
    FLAG_OPTIMIZER,
    FLAG_OUTSIDE_EXTENSION_DOMAIN,
    FLAG_PARETO,
    FLAG_SEARCH_UNSURE,
    FLAG_SEVERAL_MODES,
    PARETO_K_UNRELIABLE,
    REASON_EFFECTIVE_SAMPLE_SIZE,
    PRECISION_CALIBRATION,
    PRECISION_LEVELS,
    PRECISION_RESAMPLES,
    PRECISION_TOLERANCE,
    UNRELIABLE_FLAGS,
    IntervalPrecision,
    _cyclic_ranges,
    _reliability,
    interval_precision,
)

UNRELIABLE = {
    FLAG_PARETO,
    FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC,
    FLAG_SEVERAL_MODES,
    FLAG_HESSIAN_SUPPORT,
    FLAG_INTERVALS_IMPRECISE,
    FLAG_OUTSIDE_EXTENSION_DOMAIN,
    FLAG_BETTER_POINT,
    FLAG_SEARCH_UNSURE,
    FLAG_ADAPTATION,
}


@pytest.fixture(autouse=True)
def _domain_gate_off(request, monkeypatch):
    """Switch the extension domain off, except for the tests of the domain.

    The toy problems of these tests declare no extension domain, so their
    flagged first draws would never be drawn again; the gate has its own tests
    below.
    """
    if "domain" not in request.node.name:
        monkeypatch.setattr(fast, "EXTENSION_DOMAIN_GATE", False)

LEVELS = stats.norm.cdf([-2.0, -1.0, 1.0, 2.0])


# ---------------------------------------------------------------------------
# Problems and helpers
# ---------------------------------------------------------------------------


class BoxProblem(InferenceProblem):
    """Uniform priors on a box and an analytic log-likelihood."""

    def __init__(self, lower, upper, log_likelihood, cyclic=()):
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self._log_likelihood = log_likelihood
        self._cyclic = tuple(cyclic)

    @property
    def cyclic_coordinates(self) -> tuple[int, ...]:
        return self._cyclic

    @property
    def ndim(self) -> int:
        return int(self.lower.size)

    @property
    def parameter_names(self) -> list[str]:
        return [f"p{index}" for index in range(self.ndim)]

    def prior_transform(self, cube):
        return self.lower + (self.upper - self.lower) * np.asarray(cube, dtype=float)

    def log_likelihood(self, theta) -> float:
        return float(self._log_likelihood(np.asarray(theta, dtype=float)))


def _fit(problem, **settings):
    config = {
        "name": FAST_BACKEND_NAME,
        "execution": {"processes": 1, "progress": False},
        **settings,
    }

    return make_sampler(config, problem=problem).fit()


MEANS = np.array([3.0, 5.0, 7.0])
SIGMAS = np.array([0.1, 0.2, 0.05])


def _gaussian_problem():
    return BoxProblem(
        [0.0, 0.0, 0.0],
        [10.0, 10.0, 10.0],
        lambda theta: -0.5 * np.sum(((theta - MEANS) / SIGMAS) ** 2),
    )


def _two_mode_problem():
    def log_likelihood(theta):
        return np.logaddexp(
            stats.norm.logpdf(theta[0], 2.0, 0.1),
            stats.norm.logpdf(theta[0], 8.0, 0.1),
        ) + stats.norm.logpdf(theta[1], 5.0, 0.3)

    return BoxProblem([0.0, 0.0], [10.0, 10.0], log_likelihood)


def _wrap_problem():
    # A position angle at the cut of its period, with seven nuisance parameters.
    mode = 0.495 * np.pi
    concentration = 1.0 / (2.0 * (np.pi * 0.006) ** 2)
    centres = np.array([0.31, 0.72, 0.45, 0.63, 0.27, 0.58, 0.81])

    return BoxProblem(
        [-0.5 * np.pi] + [0.0] * 7,
        [0.5 * np.pi] + [1.0] * 7,
        lambda theta: 0.5 * concentration * (np.cos(2.0 * (theta[0] - mode)) - 1.0)
        - 0.5 * np.sum((theta[1:] - centres) ** 2) / 0.005**2,
        cyclic=(0,),
    )


def _encoded(values):
    return [float(value) if np.isfinite(value) else None for value in values]


def _reference_precision(samples, weights, *, periodic=None, seed=0):
    """Independent statement of the estimator: ends, raw errors and ratios."""
    from baymorph.stats.weighted import periodic_branch_values

    values = np.array(samples, dtype=float)
    weights = np.asarray(weights, dtype=float)
    count, ndim = values.shape

    for index, (period, lower) in (periodic or {}).items():
        values[:, index] = periodic_branch_values(
            values[:, index], weights, period=period, lower=lower
        )

    def quantiles(column, column_weights):
        order = np.argsort(column, kind="stable")
        sorted_values = column[order]
        normalized = column_weights[order] / np.sum(column_weights)
        cumulative = np.cumsum(normalized) - 0.5 * normalized

        return np.interp(
            LEVELS,
            np.concatenate(([0.0], cumulative, [1.0])),
            np.concatenate(([sorted_values[0]], sorted_values, [sorted_values[-1]])),
        )

    ends = np.stack([quantiles(values[:, j], weights) for j in range(ndim)])
    rng = np.random.default_rng((int(seed), 1))
    replicates = np.empty((200, ndim, 4))

    for b in range(200):
        index = rng.integers(0, count, count)
        resampled = weights[index]

        if not np.sum(resampled) > 0.0:
            replicates[b] = np.nan
            continue

        for j in range(ndim):
            replicates[b, j] = quantiles(values[index, j], resampled)

    errors = np.std(replicates, axis=0, ddof=1)
    half = np.stack(
        [(ends[:, 2] - ends[:, 1]) / 2.0, (ends[:, 3] - ends[:, 0]) / 2.0], axis=1
    )
    matching = half[:, [1, 0, 0, 1]]

    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(
            matching > 0.0,
            1.25 * errors / matching,
            np.where(errors > 0.0, np.inf, 0.0),
        )

    ratios = np.where(np.isfinite(errors), ratios, np.inf)

    return ends, half, errors, ratios


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def test_decided_constants():
    # The tolerance is a decision of the method, never tuned to a result.
    assert PRECISION_TOLERANCE == 0.10
    assert PRECISION_CALIBRATION == 1.25
    assert PRECISION_RESAMPLES == 200
    assert EXTENSION_FACTOR == 4
    assert PARETO_K_UNRELIABLE == 0.7
    assert CATASTROPHIC_EFFECTIVE_SAMPLE_SIZE == 100.0
    assert FAST_METHOD == "multistart_logit_laplace_psis_v4"
    np.testing.assert_allclose(PRECISION_LEVELS, LEVELS, rtol=1e-15, atol=0.0)


def test_defaults_of_the_pareto_switch_and_the_extension_domain():
    # The autouse fixture leaves the gate alone in a test of the domain.
    assert fast.EXTEND_PARETO_FLAGGED is True
    assert fast.EXTENSION_DOMAIN_GATE is True
    assert fast.PARETO_K_CATASTROPHIC == 0.9
    assert fast.FLAGGED_EFFECTIVE_SAMPLE_SIZE == 400.0
    assert validated_domains.FAST_EXTENSION_LARGEST_SIDE == 401
    assert validated_domains.FAST_EXTENSION_MINIMUM_N == 5.0
    assert validated_domains.FAST_EXTENSION_MINIMUM_Q == 0.85


def test_unreliable_flags():
    # The Pareto flag stays unreliable; the effective sample size makes a fit
    # unreliable only at 100 or below, and the precision rule replaces the
    # former limit of 400.
    assert set(UNRELIABLE_FLAGS) == UNRELIABLE
    assert not hasattr(fast, "FLAG_EFFECTIVE_SAMPLE_SIZE")
    assert "effective_sample_size_below_400" not in UNRELIABLE_FLAGS


# ---------------------------------------------------------------------------
# The estimator
# ---------------------------------------------------------------------------


def test_bootstrap_error_of_equal_weight_ends_is_asymptotic():
    # N(0, 1), 2000 equal-weight draws, 60 seeds: the mean bootstrap error of
    # each end is within 10 % of sqrt(p (1 - p) / S) / f(q_p).
    size = 2000
    asymptotic = np.sqrt(LEVELS * (1.0 - LEVELS) / size) / stats.norm.pdf(
        stats.norm.ppf(LEVELS)
    )
    errors = np.stack(
        [
            interval_precision(
                np.random.default_rng(1000 + seed).standard_normal((size, 1)),
                np.ones(size),
                seed=seed,
            ).errors[0]
            for seed in range(60)
        ]
    )

    np.testing.assert_allclose(errors.mean(axis=0) / asymptotic, 1.0, atol=0.10)


def test_bootstrap_error_of_importance_weighted_ends_is_asymptotic():
    # Target N(0, 1), proposal Student t with 5 degrees of freedom and scale
    # 1.5, 60 seeds: the mean bootstrap error is within 10 % of
    # sqrt(E_g[w^2 (1{x <= q} - p)^2] / S) / f(q), by quadrature.
    size = 2000
    proposal = stats.t(5.0, scale=1.5)
    asymptotic = []

    for level in LEVELS:
        end = stats.norm.ppf(level)

        def integrand(x, end=end, level=level):
            return (
                stats.norm.pdf(x) ** 2
                / proposal.pdf(x)
                * (float(x <= end) - level) ** 2
            )

        variance = (
            integrate.quad(integrand, -np.inf, end, limit=200)[0]
            + integrate.quad(integrand, end, np.inf, limit=200)[0]
        )
        asymptotic.append(np.sqrt(variance / size) / stats.norm.pdf(end))

    errors = []

    for seed in range(60):
        draws = proposal.rvs(size=size, random_state=np.random.default_rng(2000 + seed))
        weights = stats.norm.pdf(draws) / proposal.pdf(draws)
        errors.append(
            interval_precision(draws[:, None], weights, seed=seed).errors[0]
        )

    np.testing.assert_allclose(
        np.mean(errors, axis=0) / np.asarray(asymptotic), 1.0, atol=0.10
    )


def test_estimator_matches_its_reference_statement():
    rng = np.random.default_rng(5)
    size = 1500
    samples = np.column_stack(
        [
            rng.normal(2.0, 0.3, size),
            -0.5 * np.pi
            + np.mod(rng.vonmises(0.0, 30.0, size) / 2.0 + 0.98 * np.pi, np.pi),
            rng.gamma(3.0, 1.0, size),
        ]
    )
    weights = rng.uniform(0.2, 1.8, size)
    periodic = {1: (np.pi, -0.5 * np.pi)}
    result = interval_precision(samples, weights, periodic=periodic, seed=17)
    ends, half, errors, ratios = _reference_precision(
        samples, weights, periodic=periodic, seed=17
    )

    np.testing.assert_allclose(result.ends, ends, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(result.half_widths, half, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(result.errors, errors, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(result.ratios, ratios, rtol=1e-12, atol=1e-15)
    assert result.worst == pytest.approx(float(np.max(ratios)), rel=1e-12)
    np.testing.assert_allclose(result.levels, LEVELS, rtol=1e-15, atol=0.0)


def test_periodic_ratios_do_not_depend_on_the_cut():
    # An axial posterior at the cut of its period: wrapped, shifted by half a
    # period, or unrolled by hand, the draws give the same ratios.
    period, lower = np.pi, -0.5 * np.pi
    rng = np.random.default_rng(11)
    size = 3000
    unrolled = rng.vonmises(0.0, 40.0, size) / 2.0 + 0.49 * np.pi
    other = rng.normal(0.0, 1.0, size)
    weights = rng.uniform(0.5, 1.5, size)

    def wrapped(values):
        return lower + np.mod(values - lower, period)

    ranges = {0: (period, lower)}
    at_cut = interval_precision(
        np.column_stack([wrapped(unrolled), other]), weights, periodic=ranges, seed=3
    )
    shifted = interval_precision(
        np.column_stack([wrapped(unrolled + 0.5 * period), other]),
        weights,
        periodic=ranges,
        seed=3,
    )
    by_hand = interval_precision(np.column_stack([unrolled, other]), weights, seed=3)

    # The draws straddle the cut, so the declared range is not their branch.
    assert np.mean(wrapped(unrolled) < 0.0) > 0.2
    np.testing.assert_allclose(at_cut.ratios, shifted.ratios, rtol=1e-9, atol=0.0)
    np.testing.assert_allclose(at_cut.ratios, by_hand.ratios, rtol=1e-9, atol=0.0)
    turns = (at_cut.ends[0] - by_hand.ends[0]) / period
    np.testing.assert_allclose(turns, np.round(turns), rtol=0.0, atol=1e-9)


def test_zero_weight_resample_makes_the_fit_imprecise():
    # One draw carries all the weight: most resamples miss it.
    samples = np.linspace(0.0, 1.0, 50)[:, None]
    weights = np.zeros(50)
    weights[7] = 1.0
    result = interval_precision(samples, weights, seed=0)

    assert result.worst == np.inf
    assert result.precise is False


def test_zero_half_width_without_error_is_precise():
    # A parameter that every draw shares has ends, half-widths and errors 0;
    # its ratio is 0, not NaN.
    rng = np.random.default_rng(4)
    samples = np.column_stack([rng.normal(0.0, 1.0, 3000), np.full(3000, 2.5)])
    result = interval_precision(samples, np.ones(3000), seed=1)

    np.testing.assert_array_equal(result.half_widths[1], 0.0)
    np.testing.assert_array_equal(result.ratios[1], 0.0)
    assert result.worst == pytest.approx(float(np.max(result.ratios[0])))


@pytest.mark.parametrize(
    ("samples", "weights", "periodic"),
    [
        (np.zeros((10, 0)), np.ones(10), None),
        (np.zeros(10), np.ones(10), None),
        (np.zeros((10, 2)), np.ones(9), None),
        (np.zeros((1, 2)), np.ones(1), None),
        (np.full((10, 2), np.nan), np.ones(10), None),
        (np.zeros((10, 2)), np.full(10, -1.0), None),
        (np.zeros((10, 2)), np.zeros(10), None),
        (np.zeros((10, 2)), np.ones(10), {2: (np.pi, 0.0)}),
        (np.zeros((10, 2)), np.ones(10), {1.0: (np.pi, 0.0)}),
    ],
)
def test_estimator_refuses_invalid_input(samples, weights, periodic):
    with pytest.raises(ValueError):
        interval_precision(samples, weights, periodic=periodic)


# ---------------------------------------------------------------------------
# Reliability
# ---------------------------------------------------------------------------

BASE = {
    "pareto_k": 0.3,
    "effective_sample_size": 1500.0,
    "modes": 1,
    "hessian_outside_support": False,
    "positive_definite": True,
    "converged": True,
    "precise": True,
}

TABLE = [
    ({}, set()),
    ({"precise": None}, set()),
    ({"precise": False}, {FLAG_INTERVALS_IMPRECISE}),
    ({"pareto_k": 0.7}, set()),
    ({"pareto_k": 0.71}, {FLAG_PARETO}),
    ({"pareto_k": 0.95}, {FLAG_PARETO}),
    ({"pareto_k": float("nan")}, {FLAG_PARETO}),
    ({"effective_sample_size": 300.0}, set()),
    ({"effective_sample_size": 100.5}, set()),
    ({"effective_sample_size": 100.0}, {FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC}),
    (
        {"effective_sample_size": float("nan")},
        {FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC},
    ),
    ({"modes": 2}, {FLAG_SEVERAL_MODES}),
    ({"hessian_outside_support": True}, {FLAG_HESSIAN_SUPPORT}),
    ({"positive_definite": False}, {FLAG_HESSIAN}),
    ({"converged": False}, {FLAG_OPTIMIZER}),
    ({"sure": False}, {FLAG_SEARCH_UNSURE}),
    ({"better_point": True}, {FLAG_BETTER_POINT}),
    ({"few_adaptation_draws": True}, {FLAG_ADAPTATION}),
    (
        {"pareto_k": 0.8, "effective_sample_size": 80.0, "precise": False},
        {
            FLAG_PARETO,
            FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC,
            FLAG_INTERVALS_IMPRECISE,
        },
    ),
    (
        {"positive_definite": False, "converged": False, "precise": None},
        {FLAG_HESSIAN, FLAG_OPTIMIZER},
    ),
]


@pytest.mark.parametrize(("change", "expected"), TABLE)
def test_reliability_decision_table(change, expected):
    flags, reliable = _reliability(**{**BASE, **change})

    assert set(flags) == expected
    assert len(flags) == len(set(flags))
    assert reliable is (not expected & UNRELIABLE)


@pytest.mark.parametrize(
    ("adapted", "draws_per_parameter", "few"),
    [
        (False, 1.0, False),
        (True, ADAPTATION_DRAWS_PER_PARAMETER, False),
        (True, 0.9 * ADAPTATION_DRAWS_PER_PARAMETER, True),
        (True, float("nan"), True),
    ],
)
def test_an_adaptation_to_few_effective_draws_is_not_trusted(
    adapted, draws_per_parameter, few
):
    ndim = 7
    stage = fast._Stage(
        batch=fast._Batch(np.zeros((5, ndim)), None, None, None, 0.2, 900.0, None),
        adapted=adapted,
        pareto_k_before_adaptation=0.6,
        effective_sample_size_before_adaptation=ndim * draws_per_parameter,
    )

    assert stage.few_adaptation_draws is few


# ---------------------------------------------------------------------------
# The backend
# ---------------------------------------------------------------------------


def test_precise_fit_draws_no_extension():
    result = _fit(_gaussian_problem(), seed=7)
    diagnostics = result.diagnostics
    evaluations = diagnostics["evaluations"]
    batches = 2 if diagnostics["adapted"] else 1

    assert diagnostics["precision"]["precise"] is True
    assert diagnostics["extension"] is None
    assert evaluations["extension"] == 0
    assert evaluations["draws"] == batches * diagnostics["draws"]
    assert diagnostics["calls"] == sum(evaluations.values())
    assert diagnostics["draws_total"] == diagnostics["draws"]
    assert diagnostics["reliable"] is True
    assert FLAG_INTERVALS_IMPRECISE not in diagnostics["flags"]


def test_a_fit_adapted_to_few_effective_draws_is_unreliable(monkeypatch):
    # The proposal is adapted whatever the Pareto shape of the first draws.
    monkeypatch.setattr(fast, "PARETO_K_ADAPT", -np.inf)
    trusted = _fit(_gaussian_problem(), seed=7).diagnostics
    monkeypatch.setattr(fast, "ADAPTATION_DRAWS_PER_PARAMETER", 1.0e6)
    doubted = _fit(_gaussian_problem(), seed=7).diagnostics

    assert trusted["adapted"] is doubted["adapted"] is True
    assert (trusted["flags"], trusted["reliable"]) == ([], True)
    assert (doubted["flags"], doubted["reliable"]) == ([FLAG_ADAPTATION], False)
    assert doubted["extension"] is None


def test_diagnostics_record_the_rule():
    problem = _gaussian_problem()
    diagnostics = _fit(problem, seed=7).diagnostics
    record = diagnostics["precision"]

    assert diagnostics["method"] == FAST_METHOD
    assert set(record) == {
        "tolerance",
        "calibration",
        "resamples",
        "levels",
        "worst",
        "precise",
        "parameters",
    }
    assert record["tolerance"] == PRECISION_TOLERANCE
    assert record["calibration"] == PRECISION_CALIBRATION
    assert record["resamples"] == PRECISION_RESAMPLES
    assert record["levels"] == [float(level) for level in PRECISION_LEVELS]
    assert list(record["parameters"]) == problem.parameter_names
    assert all(len(ratios) == 4 for ratios in record["parameters"].values())
    json.dumps(record, allow_nan=False)
    json.dumps(diagnostics["extension"], allow_nan=False)


def _recording(monkeypatch):
    """Record the proposals that draw and the proposals that are adapted."""
    sampled, adaptations = [], []
    sample = fast._Proposal.sample
    adapt = fast._adapted_proposal

    def recording_sample(self, rng, count):
        sampled.append((self, count))
        return sample(self, rng, count)

    def recording_adapt(batch, proposal):
        adaptations.append(proposal)
        return adapt(batch, proposal)

    monkeypatch.setattr(fast._Proposal, "sample", recording_sample)
    monkeypatch.setattr(fast, "_adapted_proposal", recording_adapt)

    return sampled, adaptations


def test_extension_is_the_fit_of_four_times_the_draws(monkeypatch):
    # With the tolerance at 0 every fit is imprecise: the fit repeats its draws
    # once, from the first proposal and adapting it again, with four times the
    # draws, and returns exactly what a fit of that many draws returns.
    draws = 500
    problem = _gaussian_problem()
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", float("inf"))
    reference = _fit(problem, seed=7, draws=EXTENSION_FACTOR * draws)
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", 0.0)
    sampled, adaptations = _recording(monkeypatch)
    result = _fit(problem, seed=7, draws=draws)
    diagnostics = result.diagnostics
    extension = diagnostics["extension"]
    first_batches = 2 if extension["first_run"]["adapted"] else 1
    extended_batches = 2 if diagnostics["adapted"] else 1

    assert reference.diagnostics["extension"] is None
    assert [count for _, count in sampled] == [draws] * first_batches + [
        EXTENSION_FACTOR * draws
    ] * extended_batches
    # Both runs start from the proposal of the modes, never from an adapted one.
    assert sampled[first_batches][0] is sampled[0][0]
    assert len(adaptations) == (first_batches - 1) + (extended_batches - 1)
    assert extension["draws"] == EXTENSION_FACTOR * draws
    assert diagnostics["draws"] == draws
    assert diagnostics["draws_total"] == EXTENSION_FACTOR * draws
    assert diagnostics["evaluations"]["extension"] == (
        extended_batches * EXTENSION_FACTOR * draws
    )
    assert diagnostics["calls"] == sum(diagnostics["evaluations"].values())
    assert len(diagnostics["raw_log_weights"]) == EXTENSION_FACTOR * draws
    assert np.array_equal(result.samples, reference.samples)
    assert np.array_equal(result.weights, reference.weights)
    assert diagnostics["pareto_k"] == reference.diagnostics["pareto_k"]
    assert diagnostics["adapted"] == reference.diagnostics["adapted"]
    assert FLAG_INTERVALS_IMPRECISE in diagnostics["flags"]
    assert diagnostics["precision"]["precise"] is False
    assert diagnostics["reliable"] is False


@pytest.mark.parametrize("adapting", [1, EXTENSION_FACTOR])
def test_extension_equals_the_larger_fit_when_one_run_adapts(monkeypatch, adapting):
    # A Pareto shape of 0.6 is forced on the batches of one size only: either
    # the first run adapts and the extension does not, or the reverse. The
    # extension still starts from the proposal of the modes.
    draws = 500
    smooth = fast.pareto_smoothed_log_weights

    def smoothing(log_weights):
        smoothed = smooth(log_weights)

        if np.size(log_weights) == adapting * draws:
            return dataclasses.replace(smoothed, pareto_k=0.6)

        return smoothed

    monkeypatch.setattr(fast, "pareto_smoothed_log_weights", smoothing)
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", float("inf"))
    reference = _fit(_gaussian_problem(), seed=7, draws=EXTENSION_FACTOR * draws)
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", 0.0)
    result = _fit(_gaussian_problem(), seed=7, draws=draws)
    diagnostics = result.diagnostics

    assert diagnostics["extension"]["first_run"]["adapted"] is (adapting == 1)
    assert diagnostics["adapted"] is (adapting == EXTENSION_FACTOR)
    assert reference.diagnostics["adapted"] is diagnostics["adapted"]
    assert np.array_equal(result.samples, reference.samples)
    assert np.array_equal(result.weights, reference.weights)
    assert diagnostics["calls"] == sum(diagnostics["evaluations"].values())


def test_extended_fit_that_meets_the_rule_is_reliable(monkeypatch):
    # A tolerance between the worst ratio of the first run and that of four
    # times the draws: the first run is imprecise, the extended one precise.
    draws = 500
    problem = _gaussian_problem()
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", float("inf"))
    first = _fit(problem, seed=11, draws=draws).diagnostics["precision"]["worst"]
    extended = _fit(problem, seed=11, draws=EXTENSION_FACTOR * draws).diagnostics[
        "precision"
    ]["worst"]

    assert extended < first
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", 0.5 * (first + extended))
    diagnostics = _fit(problem, seed=11, draws=draws).diagnostics

    assert diagnostics["extension"]["first_run"]["precision_worst"] == first
    assert diagnostics["precision"]["worst"] == extended
    assert diagnostics["precision"]["precise"] is True
    assert diagnostics["draws_total"] == EXTENSION_FACTOR * draws
    assert diagnostics["flags"] == []
    assert diagnostics["reliable"] is True


def test_several_modes_are_not_extended(monkeypatch):
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", 0.0)
    diagnostics = _fit(_two_mode_problem(), draws=500).diagnostics

    assert FLAG_SEVERAL_MODES in diagnostics["flags"]
    assert diagnostics["extension"] is None
    assert diagnostics["evaluations"]["extension"] == 0
    assert diagnostics["draws_total"] == diagnostics["draws"]
    assert diagnostics["precision"]["worst"] is None
    assert diagnostics["precision"]["precise"] is None
    assert diagnostics["precision"]["parameters"] is None
    assert diagnostics["reliable"] is False


@pytest.mark.parametrize(
    ("field", "value", "flag"),
    [
        ("pareto_k", 0.95, FLAG_PARETO),
        ("effective_sample_size", 80.0, FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC),
    ],
)
def test_catastrophic_first_run_is_not_extended(monkeypatch, field, value, flag):
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", 0.0)
    smooth = fast.pareto_smoothed_log_weights
    monkeypatch.setattr(
        fast,
        "pareto_smoothed_log_weights",
        lambda log_weights: dataclasses.replace(smooth(log_weights), **{field: value}),
    )
    diagnostics = _fit(_gaussian_problem(), draws=500).diagnostics

    assert diagnostics[field] == value
    assert flag in diagnostics["flags"]
    assert diagnostics["extension"] is None
    assert diagnostics["evaluations"]["extension"] == 0
    assert diagnostics["precision"]["precise"] is None
    assert diagnostics["reliable"] is False


def test_flags_are_judged_on_the_extended_draws(monkeypatch):
    # The first run passes every flag and is imprecise; the draws of the
    # extension, which the fit returns, have a Pareto shape above 0.7.
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", 0.0)
    draws = 500
    smooth = fast.pareto_smoothed_log_weights

    def smoothing(log_weights):
        smoothed = smooth(log_weights)

        if np.size(log_weights) > draws:
            return dataclasses.replace(smoothed, pareto_k=0.8)

        return smoothed

    monkeypatch.setattr(fast, "pareto_smoothed_log_weights", smoothing)
    diagnostics = _fit(_gaussian_problem(), seed=7, draws=draws).diagnostics

    assert diagnostics["extension"]["first_run"]["pareto_k"] <= PARETO_K_UNRELIABLE
    assert diagnostics["extension"]["first_run"]["precision_worst"] > 0.0
    assert diagnostics["draws_total"] == EXTENSION_FACTOR * draws
    assert diagnostics["pareto_k"] == 0.8
    assert FLAG_PARETO in diagnostics["flags"]
    assert FLAG_INTERVALS_IMPRECISE not in diagnostics["flags"]
    assert diagnostics["precision"]["precise"] is None
    assert diagnostics["reliable"] is False


@pytest.mark.parametrize(
    ("tolerance", "draws"),
    # Unflagged first draws that the rule accepts, and draws made again.
    [(float("inf"), 2000), (0.0, 500)],
)
def test_recorded_precision_is_reproduced_from_the_products(
    monkeypatch, tolerance, draws
):
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", tolerance)

    problem = _wrap_problem()
    seed = 104
    result = _fit(problem, seed=seed, draws=draws)
    record = result.diagnostics["precision"]
    ranges = _cyclic_ranges(problem)
    again = interval_precision(
        result.samples, result.weights, periodic=ranges, seed=seed
    )

    assert (result.diagnostics["extension"] is not None) is (tolerance == 0.0)
    assert record["worst"] == (float(again.worst) if np.isfinite(again.worst) else None)
    assert record["precise"] is again.precise

    for index, name in enumerate(problem.parameter_names):
        assert record["parameters"][name] == _encoded(again.ratios[index])


def test_same_seed_gives_identical_extended_fits(monkeypatch):
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", 0.0)
    first = _fit(_gaussian_problem(), seed=5, draws=500)
    second = _fit(_gaussian_problem(), seed=5, draws=500)
    first_diagnostics = dict(first.diagnostics)
    second_diagnostics = dict(second.diagnostics)
    first_diagnostics.pop("seconds")
    second_diagnostics.pop("seconds")

    assert first.diagnostics["extension"] is not None
    assert np.array_equal(first.samples, second.samples)
    assert np.array_equal(first.weights, second.weights)
    assert first_diagnostics == second_diagnostics


def test_bootstrap_does_not_touch_the_stream_of_the_draws(monkeypatch):
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", 0.0)
    measured = _fit(_gaussian_problem(), seed=9, draws=500)

    def stub(samples, weights, *, periodic=None, seed=0):
        ndim = np.shape(samples)[1]
        infinite = np.full((ndim, 4), np.inf)

        return IntervalPrecision(
            levels=tuple(PRECISION_LEVELS),
            ends=np.zeros((ndim, 4)),
            half_widths=np.ones((ndim, 2)),
            errors=infinite,
            ratios=infinite,
            worst=float("inf"),
        )

    monkeypatch.setattr(fast, "interval_precision", stub)
    stubbed = _fit(_gaussian_problem(), seed=9, draws=500)

    assert measured.diagnostics["extension"] is not None
    assert stubbed.diagnostics["extension"] is not None
    assert np.array_equal(measured.samples, stubbed.samples)
    assert np.array_equal(measured.weights, stubbed.weights)


# ---------------------------------------------------------------------------
# Which flagged fits are drawn again
# ---------------------------------------------------------------------------


def _forced_on_first_draws(monkeypatch, draws, **fields):
    """Force fields of the smoothed weights of the batches of the first run."""
    smooth = fast.pareto_smoothed_log_weights

    def smoothing(log_weights):
        smoothed = smooth(log_weights)

        if np.size(log_weights) == draws:
            return dataclasses.replace(smoothed, **fields)

        return smoothed

    monkeypatch.setattr(fast, "pareto_smoothed_log_weights", smoothing)


@pytest.mark.parametrize("extend", [False, True])
def test_pareto_flagged_fit_is_drawn_again_only_with_the_switch(monkeypatch, extend):
    draws = 500
    monkeypatch.setattr(fast, "EXTEND_PARETO_FLAGGED", extend)
    _forced_on_first_draws(monkeypatch, draws, pareto_k=0.8)
    diagnostics = _fit(_gaussian_problem(), seed=7, draws=draws).diagnostics

    if extend:
        assert diagnostics["extension"]["reason"] == FLAG_PARETO
        assert diagnostics["extension"]["first_run"]["pareto_k"] == 0.8
        assert diagnostics["extension"]["first_run"]["precision_worst"] is None
        assert diagnostics["draws_total"] == EXTENSION_FACTOR * draws
        # The draws made again have their own Pareto shape, below 0.7 here.
        assert diagnostics["pareto_k"] <= PARETO_K_UNRELIABLE
        assert FLAG_PARETO not in diagnostics["flags"]
        assert diagnostics["precision"]["precise"] is not None
    else:
        assert diagnostics["extension"] is None
        assert diagnostics["evaluations"]["extension"] == 0
        assert FLAG_PARETO in diagnostics["flags"]
        assert diagnostics["precision"]["precise"] is None
        assert diagnostics["reliable"] is False


@pytest.mark.parametrize("extend", [False, True])
def test_catastrophic_pareto_shape_is_never_drawn_again(monkeypatch, extend):
    draws = 500
    monkeypatch.setattr(fast, "EXTEND_PARETO_FLAGGED", extend)
    _forced_on_first_draws(monkeypatch, draws, pareto_k=0.95)
    diagnostics = _fit(_gaussian_problem(), seed=7, draws=draws).diagnostics

    assert diagnostics["extension"] is None
    assert FLAG_PARETO in diagnostics["flags"]
    assert diagnostics["reliable"] is False


class SersicLikeProblem(BoxProblem):
    """A Gaussian posterior in n, q and a nuisance, on an image of a given side."""

    def __init__(self, n, q, side, model="single_sersic"):
        super().__init__(
            [0.5, 0.2, 0.0],
            [6.0, 1.0, 1.0],
            lambda theta: -0.5
            * (
                ((theta[0] - n) / 0.1) ** 2
                + ((theta[1] - q) / 0.02) ** 2
                + ((theta[2] - 0.5) / 0.05) ** 2
            ),
        )
        self.side = side
        self.model = model

    @property
    def parameter_names(self) -> list[str]:
        return ["n", "q", "x"]

    @property
    def image_shape(self) -> tuple[int, int]:
        return (self.side, self.side - 2)

    def extension_domain(self, samples, weights):
        return fast_extension_domain(
            samples,
            weights,
            model_name=self.model,
            parameter_names=self.parameter_names,
            image_shape=self.image_shape,
        )


class UndeclaredSersicLikeProblem(SersicLikeProblem):
    """The same problem, declaring no domain of drawing again."""

    def extension_domain(self, samples, weights):
        return InferenceProblem.extension_domain(self, samples, weights)


@pytest.mark.parametrize(
    ("n", "q", "side", "inside"),
    [
        (5.5, 0.5, 201, True),
        (2.0, 0.9, 201, True),
        (2.0, 0.5, 201, False),
        (5.5, 0.5, 403, False),
        (5.5, 0.5, 401, True),
    ],
)
def test_extension_domain_of_flagged_draws(monkeypatch, n, q, side, inside):
    # First draws flagged by their effective sample size and imprecise: drawn
    # again inside the domain, unreliable without new draws outside it.
    draws = 500
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", 0.0)
    _forced_on_first_draws(monkeypatch, draws, effective_sample_size=300.0)
    diagnostics = _fit(SersicLikeProblem(n, q, side), seed=3, draws=draws).diagnostics
    domain = diagnostics["extension_domain"]

    assert domain["largest_side"] == side
    assert domain["median_n"] == pytest.approx(n, abs=0.05)
    assert domain["median_q"] == pytest.approx(q, abs=0.01)
    assert domain["inside"] is inside

    if inside:
        assert diagnostics["extension"]["reason"] == REASON_EFFECTIVE_SAMPLE_SIZE
        assert FLAG_OUTSIDE_EXTENSION_DOMAIN not in diagnostics["flags"]
    else:
        assert diagnostics["extension"] is None
        assert FLAG_OUTSIDE_EXTENSION_DOMAIN in diagnostics["flags"]
        assert diagnostics["reliable"] is False


def test_precise_flagged_draws_are_drawn_again_inside_the_domain(monkeypatch):
    # An effective sample size below 400 with precise ends: drawn again inside
    # the domain and judged on the new draws, unreliable outside it.
    draws = 500
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", float("inf"))
    _forced_on_first_draws(monkeypatch, draws, effective_sample_size=300.0)
    outside = _fit(SersicLikeProblem(2.0, 0.5, 201), seed=3, draws=draws).diagnostics
    inside = _fit(SersicLikeProblem(5.5, 0.5, 201), seed=3, draws=draws).diagnostics

    assert outside["extension"] is None
    assert outside["flags"] == [FLAG_OUTSIDE_EXTENSION_DOMAIN]
    assert outside["reliable"] is False
    assert inside["extension"]["reason"] == REASON_EFFECTIVE_SAMPLE_SIZE
    assert inside["draws_total"] == EXTENSION_FACTOR * draws
    assert inside["flags"] == []
    assert inside["reliable"] is True


def test_extension_domain_leaves_unflagged_draws_alone(monkeypatch):
    # Unflagged first draws with imprecise ends are drawn again wherever they
    # lie, and the domain is not evaluated; a problem that declares no domain
    # lies outside it, which matters only for flagged draws.
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", 0.0)
    diagnostics = _fit(_gaussian_problem(), seed=7, draws=2000).diagnostics

    assert diagnostics["extension"]["first_run"]["effective_sample_size"] >= 400.0
    assert diagnostics["extension"]["reason"] == FLAG_INTERVALS_IMPRECISE
    assert diagnostics["extension_domain"] is None


def test_extension_domain_gate_off_draws_flagged_fits_again(monkeypatch):
    draws = 500
    monkeypatch.setattr(fast, "EXTENSION_DOMAIN_GATE", False)
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", 0.0)
    _forced_on_first_draws(monkeypatch, draws, effective_sample_size=300.0)
    problem = SersicLikeProblem(2.0, 0.5, 501)
    diagnostics = _fit(problem, seed=3, draws=draws).diagnostics

    assert diagnostics["extension_domain"] is None
    assert diagnostics["extension"]["reason"] == REASON_EFFECTIVE_SAMPLE_SIZE


def test_precise_flagged_draws_are_drawn_again(monkeypatch):
    # Every flagged first run that is not catastrophic is drawn again, also
    # when its interval ends are precise.
    draws = 500
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", float("inf"))
    _forced_on_first_draws(monkeypatch, draws, effective_sample_size=300.0)
    diagnostics = _fit(_gaussian_problem(), seed=7, draws=draws).diagnostics

    assert diagnostics["extension"]["reason"] == REASON_EFFECTIVE_SAMPLE_SIZE
    assert diagnostics["extension"]["first_run"]["precision_worst"] is not None
    assert diagnostics["draws_total"] == EXTENSION_FACTOR * draws
    assert diagnostics["reliable"] is True


def test_problem_without_a_declared_domain_never_draws_flagged_draws_again(
    monkeypatch,
):
    # The backend gives parameter names no meaning: a problem that declares no
    # domain lies outside it, whatever its parameters, here n at 5.5.
    draws = 500
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", 0.0)
    _forced_on_first_draws(monkeypatch, draws, effective_sample_size=300.0)
    problem = UndeclaredSersicLikeProblem(5.5, 0.5, 201)
    diagnostics = _fit(problem, seed=3, draws=draws).diagnostics

    assert diagnostics["extension_domain"] == {"declared": False, "inside": False}
    assert diagnostics["extension"] is None
    assert FLAG_OUTSIDE_EXTENSION_DOMAIN in diagnostics["flags"]
    assert diagnostics["reliable"] is False


def test_extension_domain_record_must_say_whether_inside(monkeypatch):
    draws = 500
    _forced_on_first_draws(monkeypatch, draws, effective_sample_size=300.0)
    problem = SersicLikeProblem(5.5, 0.5, 201)
    monkeypatch.setattr(
        problem, "extension_domain", lambda samples, weights: {"inside": 1}
    )

    with pytest.raises(TypeError, match="boolean 'inside'"):
        _fit(problem, seed=3, draws=draws)


def _no_model(**parameters):
    return None


@pytest.mark.parametrize(
    ("factory", "model_name", "inside"),
    [
        # The production factory records its model.
        (_make_model_factory("single_sersic", None), None, True),
        (_no_model, "single_sersic", True),
        (_make_model_factory("boxy_sersic", None), None, False),
        # A factory that records no model, without a model given, fails closed.
        (_no_model, None, False),
    ],
)
def test_pipeline_problem_declares_the_extension_domain(factory, model_name, inside):
    # The problem that the pipeline builds carries the domain of the model, its
    # parameters and the image.
    parameters = ParameterSet(
        [
            Parameter("n", prior=UniformPrior(0.5, 6.0)),
            Parameter("q", prior=UniformPrior(0.2, 1.0)),
        ]
    )
    problem = _build_image_inference_problem(
        model_factory=factory,
        model_name=model_name,
        parameters=parameters,
        likelihood_cfg={"type": "gaussian"},
        data_fit=np.zeros((5, 7)),
        noise_fit=np.ones((5, 7)),
        mask_fit=np.zeros((5, 7), dtype=bool),
    )
    rng = np.random.default_rng(2)
    samples = np.column_stack([rng.normal(5.3, 0.1, 400), rng.uniform(0.3, 0.5, 400)])
    weights = np.full(400, 1.0 / 400)
    record = problem.extension_domain(samples, weights)

    assert record["largest_side"] == 7
    assert record["median_n"] == pytest.approx(5.3, abs=0.05)
    assert record["inside"] is inside
    # The problem goes to the worker processes of a fit.
    copy = pickle.loads(pickle.dumps(problem))
    assert copy.extension_domain(samples, weights) == record


@pytest.mark.parametrize("model", ["boxy_sersic", "sersic_point_source", None])
def test_flagged_draws_of_another_model_lie_outside_the_domain(monkeypatch, model):
    # Drawing again was scored only on single_sersic: inside every other bound
    # of the domain, another model fails closed.
    draws = 500
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", 0.0)
    _forced_on_first_draws(monkeypatch, draws, effective_sample_size=300.0)
    problem = SersicLikeProblem(5.5, 0.5, 201, model=model)
    diagnostics = _fit(problem, seed=3, draws=draws).diagnostics

    assert diagnostics["extension_domain"]["model"] == model
    assert diagnostics["extension_domain"]["inside"] is False
    assert diagnostics["extension"] is None
    assert FLAG_OUTSIDE_EXTENSION_DOMAIN in diagnostics["flags"]
    assert diagnostics["reliable"] is False


def test_unflagged_imprecise_draws_of_another_model_ignore_the_domain(monkeypatch):
    # The precision rule itself applies to every model: only flagged first
    # draws depend on the domain.
    monkeypatch.setattr(fast, "PRECISION_TOLERANCE", 0.0)
    problem = SersicLikeProblem(2.0, 0.5, 201, model="boxy_sersic")
    diagnostics = _fit(problem, seed=3, draws=2000).diagnostics

    assert diagnostics["extension"]["reason"] == FLAG_INTERVALS_IMPRECISE
    assert diagnostics["extension_domain"] is None


def test_extension_domain_of_a_model_without_n_and_q():
    samples = np.random.default_rng(1).normal(size=(50, 2))
    record = fast_extension_domain(
        samples,
        np.ones(50),
        model_name="single_sersic",
        parameter_names=["re", "flux"],
        image_shape=(9, 9),
    )

    assert record == {
        "model": "single_sersic",
        "largest_side": 9,
        "median_n": None,
        "median_q": None,
        "inside": False,
    }


@pytest.mark.parametrize(("n", "inside"), [(5.5, True), (2.0, False)])
def test_pareto_flagged_draws_and_the_extension_domain(monkeypatch, n, inside):
    draws = 500
    _forced_on_first_draws(monkeypatch, draws, pareto_k=0.8)
    diagnostics = _fit(SersicLikeProblem(n, 0.5, 201), seed=3, draws=draws).diagnostics

    assert diagnostics["extension_domain"]["inside"] is inside

    if inside:
        assert diagnostics["extension"]["reason"] == FLAG_PARETO
    else:
        assert diagnostics["extension"] is None
        assert diagnostics["flags"] == [FLAG_PARETO, FLAG_OUTSIDE_EXTENSION_DOMAIN]
        assert diagnostics["reliable"] is False


@pytest.mark.parametrize(
    ("n", "q", "inside"),
    [(5.0, 0.5, True), (4.999, 0.5, False), (2.0, 0.85, True), (2.0, 0.849, False)],
)
def test_extension_domain_bounds_are_inclusive(n, q, inside):
    samples = np.column_stack([np.full(10, n), np.full(10, q)])
    record = fast_extension_domain(
        samples,
        np.ones(10),
        model_name="single_sersic",
        parameter_names=["n", "q"],
        image_shape=None,
    )

    assert record["largest_side"] is None
    assert record["inside"] is inside


def test_image_problem_refuses_a_domain_that_is_not_callable():
    parameters = ParameterSet([Parameter("n", prior=UniformPrior(0.5, 6.0))])
    likelihood = GaussianImageLikelihood(data=np.zeros((3, 3)), noise=np.ones((3, 3)))

    with pytest.raises(TypeError, match="extension_domain must be callable"):
        ImageInferenceProblem(
            model_factory=_no_model,
            parameters=parameters,
            likelihood=likelihood,
            extension_domain=3,
        )


# ---------------------------------------------------------------------------
# Periods read from the prior transform
# ---------------------------------------------------------------------------


def test_cyclic_ranges_are_read_from_the_prior_transform():
    problem = BoxProblem(
        [0.0, -0.5 * np.pi, -1.0],
        [1.0, 0.5 * np.pi, 1.0],
        lambda theta: 0.0,
        cyclic=(1,),
    )
    ranges = _cyclic_ranges(problem)

    assert list(ranges) == [1]
    assert ranges[1][0] == pytest.approx(np.pi, abs=1e-12)
    assert ranges[1][1] == pytest.approx(-0.5 * np.pi, abs=1e-12)
    assert _cyclic_ranges(_gaussian_problem()) == {}


def test_cyclic_range_of_a_curved_prior_transform_is_refused():
    class Curved(BoxProblem):
        def prior_transform(self, cube):
            theta = super().prior_transform(cube)
            theta[0] = -0.5 * np.pi + np.pi * float(cube[0]) ** 2

            return theta

    problem = Curved(
        [-0.5 * np.pi, 0.0], [0.5 * np.pi, 1.0], lambda theta: 0.0, cyclic=(0,)
    )

    with pytest.raises(ValueError, match="uniform"):
        _cyclic_ranges(problem)
