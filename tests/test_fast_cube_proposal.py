"""Tests of the importance proposal of the fast backend in the cube coordinates.

At each mode the component of the proposal is drawn in the cube coordinates
``u`` for every coordinate that is not cyclic and whose curvature the
likelihood dominates: the chain rule turns the mode and the Laplace covariance
in ``z = logit(u)`` into the Gaussian approximation of the likelihood in ``u``,
whose centre may lie beyond a face, and the draws outside the cube are
discarded before any likelihood call. Beside each mode, components with one
cyclic coordinate drawn from its prior hold a fixed share of its mass. The
weights of the mixture compensate the share of each component's draws that
falls outside, so that the kept draws carry the shares of the design.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import optimize, stats
from scipy.special import expit, logit

from baymorph.fitting import fast, make_sampler
from baymorph.fitting.fast import (
    CENTRE_BEYOND_FACE,
    DEFENSIVE_FRACTION,
    EIGENVALUE_FLOOR,
    FAST_BACKEND_NAME,
    PRIOR_DOMINATED_SHARE,
    UNIFORM_ANGLE_FRACTION,
    _adapted_proposal,
    _Batch,
    _capped_centre,
    _Component,
    _cube_component,
    _initial_proposal,
    _Mode,
    _Proposal,
    log_jacobian,
)
from baymorph.fitting.problem import InferenceProblem
from baymorph.stats import weighted_quantile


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


def _covariance(deviations, correlations):
    deviations = np.asarray(deviations, dtype=float)

    return np.asarray(correlations, dtype=float) * np.outer(deviations, deviations)


def _gaussian_in_u_mode(mean, covariance):
    """Return the exact mode in ``z`` of a likelihood Gaussian in ``u``.

    ``-log p(z) = (u - mean)' P (u - mean) / 2 - sum_i log J_i(z_i)``, whose
    gradient is ``J P (u - mean) - (1 - 2 u)`` and whose Hessian is
    ``J P J + diag(J (1 - 2 u) P (u - mean) + 2 J)``. Newton steps polish the
    BFGS maximum to the precision of doubles; the covariance is the inverse
    of the exact Hessian there.
    """
    mean = np.asarray(mean, dtype=float)
    precision = np.linalg.inv(covariance)

    def negative(z):
        u = expit(z)
        residual = u - mean

        return 0.5 * residual @ precision @ residual - np.sum(
            np.log(u) + np.log1p(-u)
        )

    def gradient(z):
        u = expit(z)

        return u * (1.0 - u) * (precision @ (u - mean)) - (1.0 - 2.0 * u)

    def hessian(z):
        u = expit(z)
        jacobian = u * (1.0 - u)
        diagonal = jacobian * (1.0 - 2.0 * u) * (precision @ (u - mean)) + 2.0 * jacobian

        return jacobian[:, None] * precision * jacobian[None, :] + np.diag(diagonal)

    z = optimize.minimize(
        negative, logit(np.clip(mean, 0.05, 0.95)), jac=gradient, method="BFGS"
    ).x

    for _ in range(20):
        z = z - np.linalg.solve(hessian(z), gradient(z))

    assert np.max(np.abs(gradient(z))) < 1e-12

    return _Mode(
        z=z,
        log_posterior=-float(negative(z)),
        covariance=np.linalg.inv(hessian(z)),
        positive_definite=True,
        converged=True,
        iterations=0,
        message="exact",
    )


# ---------------------------------------------------------------------------
# The chain rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mean",
    [
        [0.40, 0.60, 0.50],
        [0.97, 0.50, 0.30],
        # On the upper face, and close to the lower one.
        [1.00, 0.50, 0.02],
        # 1.6 scale units beyond the upper face.
        [1.08, 0.45, 0.50],
    ],
)
def test_chain_rule_recovers_a_likelihood_gaussian_in_the_cube(mean):
    # From the mode and the curvature in z alone, the component is the
    # Gaussian of the likelihood in u, centre and covariance, wherever its
    # centre lies against the faces.
    covariance = _covariance(
        [0.05, 0.08, 0.04], [[1.0, 0.6, -0.3], [0.6, 1.0, 0.2], [-0.3, 0.2, 1.0]]
    )
    mode = _gaussian_in_u_mode(mean, covariance)
    component, record = _cube_component(mode, np.zeros(3, dtype=bool))

    assert record["curvature_measured"] is True
    assert record["cube"] == [0, 1, 2]
    assert record["released"] == []
    assert record["capped"] == []
    np.testing.assert_allclose(component.location, mean, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(component.scale, covariance, rtol=1e-7)


def test_a_likelihood_linear_in_the_cube_stays_in_logit_coordinates():
    # L = exp(a u): the Jacobian of the logit carries all the curvature in z,
    # so the coordinate is drawn in z, as before.
    mode = _Mode(
        z=np.array([logit(1.0 - 1.0 / 200.0)]),
        log_posterior=0.0,
        covariance=np.array([[1.0 / (1.0 - 2.0 / 200.0 + 2.0 / 200.0**2)]]),
        positive_definite=True,
        converged=True,
        iterations=0,
        message="",
    )
    component, record = _cube_component(mode, np.zeros(1, dtype=bool))

    assert record["prior_dominated"] == [0]
    assert record["cube"] == []
    assert not np.any(component.cube)
    np.testing.assert_array_equal(component.location, mode.z)


def test_the_coordinate_with_the_largest_share_is_released_first():
    # The curvature of the likelihood in the cube is not positive definite
    # over both coordinates, and is over either alone; the coordinate whose
    # curvature the logit carries the most, the least reliable difference,
    # goes back to z.
    z = np.array([2.0, 0.0])
    sigmoid = expit(z)
    logit_curvature = 1.0 - 2.0 * sigmoid + 2.0 * sigmoid**2
    shares = np.array([0.85, 0.5])
    diagonal = logit_curvature / shares
    likelihood = diagonal - logit_curvature
    off = 1.2 * np.sqrt(likelihood[0] * likelihood[1])
    precision = np.array([[diagonal[0], off], [off, diagonal[1]]])

    assert np.all(np.linalg.eigvalsh(precision) > 0.0)

    mode = _Mode(
        z=z,
        log_posterior=0.0,
        covariance=np.linalg.inv(precision),
        positive_definite=True,
        converged=True,
        iterations=0,
        message="",
    )
    _, record = _cube_component(mode, np.zeros(2, dtype=bool))

    assert record["released"] == [0]
    assert record["cube"] == [1]


@pytest.mark.parametrize(
    "change",
    [
        {"positive_definite": False},
        {"hessian_outside_support": True},
        # A Hessian whose smallest eigenvalue was raised to the floor.
        {"covariance": np.diag([1.0, 1.0 / EIGENVALUE_FLOOR])},
    ],
)
def test_a_mode_without_a_measured_curvature_keeps_its_component_in_z(change):
    settings = {
        "z": np.array([1.0, -0.5]),
        "log_posterior": 0.0,
        "covariance": np.diag([0.04, 0.09]),
        "positive_definite": True,
        "converged": True,
        "iterations": 0,
        "message": "",
        **change,
    }
    mode = _Mode(**settings)
    component, record = _cube_component(mode, np.zeros(2, dtype=bool))

    assert record["curvature_measured"] is False
    assert not np.any(component.cube)
    np.testing.assert_array_equal(component.location, mode.z)
    np.testing.assert_allclose(component.scale, mode.covariance)


def test_cyclic_coordinates_are_never_drawn_in_the_cube():
    covariance = _covariance([0.05, 0.05], [[1.0, 0.3], [0.3, 1.0]])
    mode = _gaussian_in_u_mode([0.3, 0.6], covariance)
    _, record = _cube_component(mode, np.array([False, True]))

    assert record["cube"] == [0]


def test_a_centre_far_beyond_a_face_moves_back_along_the_regression():
    scale = _covariance([0.05, 0.4], [[1.0, 0.8], [0.8, 1.0]])
    centre = np.array([1.0 + 5.0 * 0.05, 0.3])
    capped, moved = _capped_centre(centre, scale, np.array([True, False]))

    assert moved.tolist() == [True, False]
    assert capped[0] == pytest.approx(1.0 + CENTRE_BEYOND_FACE * 0.05, abs=1e-12)
    # The other coordinate follows the conditional mean of the component.
    slope = scale[1, 0] / scale[0, 0]
    assert capped[1] - centre[1] == pytest.approx(
        slope * (capped[0] - centre[0]), abs=1e-12
    )

    # A centre within the distance is left alone.
    inside = np.array([1.0 + 2.0 * 0.05, 0.3])
    same, none = _capped_centre(inside, scale, np.array([True, False]))

    assert not np.any(none)
    np.testing.assert_array_equal(same, inside)


def test_a_component_with_too_few_draws_inside_releases_the_coordinate_left_most(
    monkeypatch,
):
    # With the guard raised above the acceptance of the full component, the
    # coordinate whose draws leave the cube most often goes back to z.
    covariance = _covariance([0.05, 0.05], [[1.0, 0.0], [0.0, 1.0]])
    mode = _gaussian_in_u_mode([1.04, 0.6], covariance)
    _, before = _cube_component(mode, np.zeros(2, dtype=bool))

    assert before["cube"] == [0, 1]
    assert before["acceptance"] < 0.5

    monkeypatch.setattr(fast, "SMALLEST_ACCEPTANCE", 0.5)
    _, after = _cube_component(mode, np.zeros(2, dtype=bool))

    assert after["released"] == [0]
    assert after["cube"] == [1]
    assert after["acceptance"] >= 0.5


def test_a_component_wholly_outside_the_cube_never_enters_a_proposal(monkeypatch):
    # Its estimated acceptance is 0: the component exists, so that the
    # guard can release its coordinates, but no proposal takes it.
    outside = _Component(
        np.array([5.0]), np.array([[1e-4]]), np.array([True]), np.array([False])
    )

    assert outside.acceptance == 0.0

    with pytest.raises(ValueError, match="inside the cube"):
        _Proposal([outside], np.array([1.0]))

    # With a guard no component can meet, every coordinate goes back to z.
    monkeypatch.setattr(fast, "SMALLEST_ACCEPTANCE", 1.5)
    covariance = _covariance([0.05, 0.05], [[1.0, 0.2], [0.2, 1.0]])
    mode = _gaussian_in_u_mode([0.5, 0.6], covariance)
    component, record = _cube_component(mode, np.zeros(2, dtype=bool))

    assert record["cube"] == []
    assert sorted(record["released"]) == [0, 1]
    assert not np.any(component.cube)


# ---------------------------------------------------------------------------
# The mixture
# ---------------------------------------------------------------------------


def _pressed_component():
    covariance = _covariance([0.05, 0.3], [[1.0, 0.5], [0.5, 1.0]])
    mode = _gaussian_in_u_mode([1.0, 0.4], covariance)
    component, record = _cube_component(mode, np.zeros(2, dtype=bool))

    assert record["cube"] == [0, 1]

    return component


def _pressed_with_angle():
    # The first coordinate pressed on its upper face, the second cyclic.
    covariance = _covariance([0.05, 0.1], [[1.0, 0.3], [0.3, 1.0]])
    mode = _gaussian_in_u_mode([1.0, 0.5], covariance)
    component, record = _cube_component(mode, np.array([False, True]))

    assert record["cube"] == [0]

    return component


def test_kept_draws_carry_the_shares_of_the_design():
    # Each component is drawn in proportion to its share over its acceptance,
    # so that on average the kept draws hold the defensive share of the prior
    # and the shares of the components given at construction.
    pressed = _pressed_component()
    free = _Component(
        np.array([0.0, 0.0]),
        np.eye(2),
        np.zeros(2, dtype=bool),
        np.zeros(2, dtype=bool),
    )
    proposal = _Proposal([pressed, free], np.array([3.0, 1.0]))
    kept = proposal.component_weights * np.array([pressed.acceptance, 1.0])

    assert 0.3 < pressed.acceptance < 0.7
    assert proposal.defensive_weight / proposal.acceptance == pytest.approx(
        DEFENSIVE_FRACTION, rel=1e-12
    )
    np.testing.assert_allclose(
        kept / proposal.acceptance,
        (1.0 - DEFENSIVE_FRACTION) * np.array([0.75, 0.25]),
        rtol=1e-12,
    )


def test_the_density_of_the_kept_draws_is_the_density_of_the_proposal():
    # One coordinate drawn in the cube, centred on the upper face, and the
    # prior: the draws kept follow the density the proposal gives, the
    # truncation, the compensating weights and the prior part included.
    component = _Component(
        np.array([1.0]), np.array([[0.05**2]]), np.array([True]), np.array([False])
    )
    proposal = _Proposal([component], np.array([1.0]))
    draws = proposal.sample(np.random.default_rng(5), 20000)[:, 0]
    grid = np.linspace(-40.0, 40.0, 400001)
    density = np.exp(proposal.log_density(grid[:, None]))
    cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]))])
    cumulative = cumulative * np.diff(grid)[0]
    cumulative = cumulative / cumulative[-1]

    assert stats.kstest(draws, lambda x: np.interp(x, grid, cumulative)).pvalue > 1e-3
    assert proposal.raw_draws > 20000


def test_draws_with_one_coordinate_from_its_prior_follow_the_density():
    # A component in the cube and its companion uniform in the cyclic second
    # coordinate, against the density integrated over the cube in 8 x 8 bins.
    covariance = _covariance([0.06, 0.3], [[1.0, 0.4], [0.4, 1.0]])
    main = _Component(
        np.array([0.95, logit(0.5625)]),
        covariance,
        np.array([True, False]),
        np.zeros(2, bool),
    )
    proposal = _Proposal([main, main.with_uniform(1)], np.array([0.9, 0.1]))
    count = 40000
    u = expit(proposal.sample(np.random.default_rng(11), count))
    edges = np.linspace(0.0, 1.0, 9)
    observed = np.histogram2d(u[:, 0], u[:, 1], bins=[edges, edges])[0]
    nodes = (np.arange(800) + 0.5) / 800
    first, second = np.meshgrid(nodes, nodes, indexing="ij")
    points = logit(np.column_stack([first.ravel(), second.ravel()]))
    in_u = np.exp(proposal.log_density(points) - log_jacobian(points))
    in_u = in_u.reshape(800, 800)
    expected = in_u.reshape(8, 100, 8, 100).sum(axis=(1, 3))
    expected = count * expected / expected.sum()
    statistic = np.sum((observed - expected) ** 2 / expected)

    assert np.all(expected > 5.0)
    assert stats.chi2.sf(statistic, df=63) > 1e-3


def test_importance_weights_are_bounded_by_the_defensive_component():
    # q >= w_0 p0 for every z, so a weight L p0 / q never exceeds L / w_0:
    # bounded weights, with a finite variance, whatever the components.
    pressed = _pressed_with_angle()
    proposal = _Proposal([pressed, pressed.with_uniform(1)], np.array([0.9, 0.1]))
    rng = np.random.default_rng(3)
    points = np.concatenate(
        [proposal.sample(rng, 5000), rng.uniform(-30.0, 30.0, size=(5000, 2))]
    )
    excess = log_jacobian(points) - proposal.log_density(points)

    assert np.all(excess <= -np.log(proposal.defensive_weight) + 1e-12)


def test_every_mode_gives_one_uniform_component_per_cyclic_coordinate():
    # Also a mode whose curvature is a fallback: those components are never
    # dropped.
    measured = _gaussian_in_u_mode([0.4, 0.5, 0.6], np.diag([0.05, 0.05, 0.05]) ** 2)
    fallback = _Mode(
        z=np.array([0.3, -0.2, 0.1]),
        log_posterior=-50.0,
        covariance=np.eye(3),
        positive_definite=False,
        converged=True,
        iterations=0,
        message="",
    )
    cyclic = np.array([False, True, True])
    proposal, records = _initial_proposal([measured, fallback], cyclic)
    uniform = [component for component in proposal.components if np.any(component.uniform)]

    assert len(proposal.components) == 6
    assert len(uniform) == 4
    assert sorted(int(np.flatnonzero(c.uniform)[0]) for c in uniform) == [1, 1, 2, 2]
    assert records[0]["cube"] == [0]
    assert records[1]["curvature_measured"] is False
    masses = np.exp(
        np.array([measured.log_mass, fallback.log_mass])
        - max(measured.log_mass, fallback.log_mass)
    )
    masses = masses / masses.sum()
    np.testing.assert_allclose(
        proposal.design_weights,
        [
            (1.0 - UNIFORM_ANGLE_FRACTION) * masses[0],
            0.5 * UNIFORM_ANGLE_FRACTION * masses[0],
            0.5 * UNIFORM_ANGLE_FRACTION * masses[0],
            (1.0 - UNIFORM_ANGLE_FRACTION) * masses[1],
            0.5 * UNIFORM_ANGLE_FRACTION * masses[1],
            0.5 * UNIFORM_ANGLE_FRACTION * masses[1],
        ],
        rtol=1e-12,
    )


def test_the_adaptation_keeps_each_component_and_the_uniform_mass():
    pressed = _pressed_with_angle()
    proposal = _Proposal([pressed, pressed.with_uniform(1)], np.array([0.9, 0.1]))
    rng = np.random.default_rng(8)
    z = proposal.sample(rng, 4000)
    log_weights = -0.5 * np.sum(((expit(z) - [0.97, 0.45]) / [0.03, 0.2]) ** 2, axis=1)
    log_weights = log_weights + log_jacobian(z) - proposal.log_density(z)
    log_weights = log_weights - np.max(log_weights)
    batch = _Batch(
        z=z,
        theta=expit(z),
        log_likelihood=np.zeros(z.shape[0]),
        log_weights=log_weights,
        pareto_k=0.6,
        effective_sample_size=1000.0,
        raw_log_weights=log_weights,
    )
    adapted = _adapted_proposal(batch, proposal)

    assert adapted is not None
    assert adapted.components[0] is pressed
    assert adapted.components[2] is proposal.components[1]
    assert np.array_equal(adapted.components[1].cube, pressed.cube)
    np.testing.assert_allclose(
        adapted.design_weights,
        [0.45, 0.45, 0.10],
        rtol=1e-12,
    )


# ---------------------------------------------------------------------------
# The backend
# ---------------------------------------------------------------------------


def test_draws_outside_the_cube_cost_no_likelihood_call():
    # Half the draws of the component leave the cube: each batch still
    # evaluates exactly the draws it keeps.
    calls = []

    def log_likelihood(theta):
        calls.append(theta.copy())
        return -0.5 * ((theta[0] - 6.0) / 0.3) ** 2 - 0.5 * ((theta[1] - 0.4) / 0.05) ** 2

    problem = BoxProblem([0.5, 0.0], [6.0, 1.0], log_likelihood)
    diagnostics = _fit(problem, seed=7).diagnostics
    batches = 2 if diagnostics["adapted"] else 1
    record = diagnostics["proposal"]

    assert record["modes"][0]["cube_parameters"] == ["p0", "p1"]
    assert record["modes"][0]["acceptance"] < 0.6
    assert diagnostics["evaluations"]["draws"] == batches * diagnostics["draws"]
    assert diagnostics["calls"] == len(calls)
    assert record["raw_draws"] > batches * diagnostics["draws"]


def test_proposal_record_in_the_diagnostics():
    problem = BoxProblem(
        [-0.5 * np.pi, 0.0],
        [0.5 * np.pi, 1.0],
        lambda theta: 4.0 * np.cos(2.0 * (theta[0] - 0.3))
        - 0.5 * ((theta[1] - 0.5) / 0.05) ** 2,
        cyclic=(0,),
    )
    diagnostics = _fit(problem, seed=2).diagnostics
    record = diagnostics["proposal"]

    assert set(record) == {"uniform_fraction", "modes", "raw_draws"}
    assert record["uniform_fraction"] == UNIFORM_ANGLE_FRACTION
    assert set(record["modes"][0]) == {
        "curvature_measured",
        "cube_parameters",
        "prior_dominated",
        "released",
        "capped",
        "acceptance",
    }
    assert record["modes"][0]["cube_parameters"] == ["p1"]
    assert diagnostics["reliable"] is True
    json.dumps(record, allow_nan=False)


def test_ends_on_the_side_of_a_bound_follow_a_degeneracy():
    # A likelihood Gaussian in (n, x, y) with the n - x - y degeneracy of a
    # Sersic fit, peaked on the bound n = 6: the exact marginal of n is the
    # normal truncated at 6. Drawn in z, where the degeneracy bends towards
    # the face, the ends of n on the side of the bound fell short on these 40
    # seeds by 0.013 and 0.008 of their half-widths on average, and 15 fits
    # were unreliable; drawn in the cube they agree within 0.002.
    mean = np.array([6.0, 0.0, 0.0])
    covariance = _covariance(
        [0.3, 0.5, 0.5], [[1.0, 0.9, 0.8], [0.9, 1.0, 0.85], [0.8, 0.85, 1.0]]
    )
    precision = np.linalg.inv(covariance)
    problem = BoxProblem(
        [0.5, -10.0, -10.0],
        [6.0, 10.0, 10.0],
        lambda theta: -0.5 * (theta - mean) @ precision @ (theta - mean),
    )
    levels = (0.02275, 0.15866, 0.84134, 0.97725)
    exact = stats.truncnorm(-5.5 / 0.3, 0.0, loc=6.0, scale=0.3).ppf(levels)
    half = np.array([exact[3] - exact[0], exact[2] - exact[1]]) / 2.0
    scale = half[[0, 1, 1, 0]]
    errors = []
    unreliable = 0

    for seed in range(40):
        result = _fit(problem, seed=seed)
        ends = [
            weighted_quantile(result.samples[:, 0], level, result.weights)
            for level in levels
        ]
        errors.append((np.asarray(ends) - exact) / scale)
        unreliable += not result.diagnostics["reliable"]

    mean_error = np.mean(errors, axis=0)
    standard_error = np.std(errors, axis=0, ddof=1) / np.sqrt(len(errors))

    assert np.all(np.abs(mean_error[2:]) <= 0.02), (mean_error, standard_error)
    assert np.all(np.abs(mean_error[:2]) <= 0.03), (mean_error, standard_error)
    assert unreliable <= 2


def test_the_prior_dominated_share_is_a_decided_constant():
    assert PRIOR_DOMINATED_SHARE == 0.9
    assert CENTRE_BEYOND_FACE == 3.0
    assert fast.SMALLEST_ACCEPTANCE == 1e-3
    assert UNIFORM_ANGLE_FRACTION == 0.10
