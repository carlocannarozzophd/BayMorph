"""The search of the fast backend: climbs, starting points, rule and flags.

A fast fit is only as good as the modes its search finds. These tests ask three
things: that the search enters the basin of a narrow better mode beside a wide
false one, that a solution better than the kept modes never goes unsaid, and that
a fit whose climbs do not meet the rule on the starts is never called reliable.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

import baymorph.fitting.fast as fast
import baymorph.fitting.search as search
from baymorph.fitting import make_sampler
from baymorph.fitting.fast import (
    FAST_BACKEND_NAME,
    FAST_DEFAULTS,
    FLAG_BETTER_POINT,
    FLAG_SEARCH_UNSURE,
    MINIMUM_DRAWS,
    UNRELIABLE_FLAGS,
)
from baymorph.fitting.problem import InferenceProblem
from baymorph.fitting.search import (
    BETTER_POINT_MARGIN,
    METHOD_BFGS,
    METHOD_GAUSS_NEWTON,
    ORIGIN_BEST_POINT,
    ORIGIN_CHALLENGE,
    ORIGIN_DATA,
    ORIGIN_PRIOR,
    ROUND_CLIMBS,
    SAME_MAXIMUM,
    StartsRule,
    climb,
    merge_ends,
    missed_share,
    search_modes,
)


class BoxProblem(InferenceProblem):
    """Uniform priors on the unit box and an analytic log-likelihood."""

    def __init__(self, ndim, log_likelihood, cyclic=()):
        self._ndim = int(ndim)
        self._log_likelihood = log_likelihood
        self._cyclic = tuple(cyclic)

    @property
    def cyclic_coordinates(self) -> tuple[int, ...]:
        return self._cyclic

    @property
    def ndim(self) -> int:
        return self._ndim

    @property
    def parameter_names(self) -> list[str]:
        return [f"p{index}" for index in range(self._ndim)]

    def prior_transform(self, cube):
        return np.asarray(cube, dtype=float)

    def log_likelihood(self, theta) -> float:
        return float(self._log_likelihood(np.asarray(theta, dtype=float)))


class CurveProblem(InferenceProblem):
    """A decaying curve on 40 data points: a least-squares problem.

    The amplitude, the rate, a level and a cyclic phase are fitted to data
    without noise; the noise of a datum grows with the model, so the
    normalization of the likelihood depends on the parameters.
    """

    TRUTH = np.array([0.62, 0.35, 0.44, 0.93])
    TIMES = np.linspace(0.0, 3.0, 40)
    ndim = 4
    parameter_names = ["amplitude", "rate", "level", "phase"]
    cyclic_coordinates = (3,)

    def __init__(self, whitened=True):
        self.whitened = whitened
        self.data = self._model(self.TRUTH)

    def _model(self, theta):
        wave = 1.0 + 0.5 * np.cos(4.0 * self.TIMES - 2.0 * np.pi * theta[3])

        return 10.0 * theta[0] * np.exp(-3.0 * theta[1] * self.TIMES) * wave + theta[2]

    def _pair(self, theta):
        model = self._model(theta)
        sigma = np.sqrt(0.02**2 + 1e-4 * np.maximum(model, 0.0))

        return (self.data - model) / sigma, -float(np.sum(np.log(sigma)))

    def prior_transform(self, cube):
        return np.asarray(cube, dtype=float)

    def log_likelihood(self, theta) -> float:
        residuals, constant = self._pair(np.asarray(theta, dtype=float))

        return -0.5 * float(residuals @ residuals) + constant

    def whitened_residuals(self, theta):
        return self._pair(np.asarray(theta, dtype=float)) if self.whitened else None


def _fit(problem, **settings):
    config = {
        "name": FAST_BACKEND_NAME,
        "execution": {"processes": 1, "progress": False},
        **settings,
    }

    return make_sampler(config, problem=problem).fit()


def _search(problem, seed=1, **options):
    return search_modes(problem, seed=seed, **{"starts": 64, "scan": 256, **options})


# ---------------------------------------------------------------------------
# A wide false mode and a narrow true one
# ---------------------------------------------------------------------------

FALSE_MODE = np.array([0.35, 0.5, 0.5, 0.5])
TRUE_MODE = np.array([0.9, 0.4, 0.6, 0.45])


def _two_basins(theta):
    """A true mode ten times narrower than a false one 40 below it.

    The basin of the true mode fills 0.3 of the prior, but nearly every point
    of it looks far worse than the points of the false mode.
    """
    if theta[0] > 0.7:
        return -0.5 * np.sum(((theta - TRUE_MODE) / 0.01) ** 2)

    return -40.0 - 0.5 * np.sum(((theta - FALSE_MODE) / 0.1) ** 2)


def test_a_narrow_true_mode_is_found_beside_a_wide_false_one():
    """The best of any few tens of points lies in the false basin.

    Searches started from such points alone returned the false mode as reliable.
    Half of the climbs from the prior start from points that nobody chose.
    """
    result = _fit(BoxProblem(4, _two_basins), seed=42)
    mean = result.weights @ result.samples

    assert np.all(np.abs(mean - TRUE_MODE) < 0.01)
    assert result.diagnostics["search"]["sure"] is True
    assert result.diagnostics["reliable"] is True


def test_the_false_mode_is_rarely_returned_as_reliable():
    """Over ten seeds: the starts drawn at random enter the narrow basin.

    Twenty-four climbs hold twelve starts that nobody chose, which all miss a
    basin of 0.3 of the prior with probability 0.014; the limit of 1 in 10 is
    passed by chance with probability 0.008. The searches from the best points of
    one scan returned the false mode as reliable with all ten seeds.
    """
    wrong = 0

    for seed in range(42, 52):
        result = _fit(BoxProblem(4, _two_basins), seed=seed)
        false = float(result.weights @ result.samples[:, 0]) < 0.7
        wrong += false and result.diagnostics["reliable"]

    assert wrong <= 1


# ---------------------------------------------------------------------------
# A better solution parked at the edge
# ---------------------------------------------------------------------------


def _better_at_the_edge(theta):
    """An ordinary mode, and a solution 40 better within 1e-13 of a bound."""
    lower = -0.5 * ((theta[0] - 0.4) / 0.05) ** 2
    distance = np.log(max(1.0 - theta[0], 1e-300)) - np.log(max(theta[0], 1e-300))
    upper = 70.0 - 3.0 * np.log1p(np.exp(min(30.0 + distance, 700.0)))
    centre = np.array([0.4, 0.6, 0.45])

    return np.logaddexp(lower, upper) - 0.5 * np.sum(((theta[1:] - centre) / 0.01) ** 2)


@pytest.mark.parametrize("seed", [42, 43, 45])
def test_a_better_parked_solution_is_never_dropped_in_silence(seed):
    """With these seeds a search was parked, dropped, and the fit reliable."""
    diagnostics = _fit(BoxProblem(4, _better_at_the_edge), seed=seed).diagnostics
    best = diagnostics["search"]["best_point"]

    assert diagnostics["starts_parked"] >= 1
    assert FLAG_BETTER_POINT in diagnostics["flags"]
    assert diagnostics["reliable"] is False
    assert best["excess_over_modes"] > 30.0
    assert best["parameters"]["p0"] > 1.0 - 1e-9


def test_a_better_draw_makes_the_fit_unreliable(monkeypatch):
    """The draws can find what the search missed: a ridge beside the mode."""

    def smooth(theta):
        return -0.5 * np.sum(((theta - 0.5) / 0.1) ** 2)

    def ridge(theta):
        return smooth(theta) + (60.0 if 0.55 < theta[0] < 0.57 else 0.0)

    def blind_search(problem, **options):
        return search_modes(BoxProblem(2, smooth), **options)

    monkeypatch.setattr(fast, "search_modes", blind_search)
    diagnostics = _fit(BoxProblem(2, ridge)).diagnostics

    assert FLAG_BETTER_POINT in diagnostics["flags"]
    assert diagnostics["reliable"] is False
    assert diagnostics["search"]["best_point"]["excess_over_modes"] > 50.0


def test_the_margin_lies_between_the_noise_of_the_ends_and_another_solution():
    """Ends on one maximum differ by 0.051 at most; 4.5 hides 98.9 % of the mass."""
    assert 0.051 < SAME_MAXIMUM < BETTER_POINT_MARGIN == 0.5
    assert 1.0 / (1.0 + np.exp(-4.5)) == pytest.approx(0.989, abs=1e-3)


def test_a_point_better_by_less_than_the_old_margin_makes_a_fit_unreliable(
    monkeypatch,
):
    """A ridge higher by 4.4 holds nearly all the mass and was not flagged."""

    def smooth(theta):
        return -0.5 * np.sum(((theta - 0.5) / 0.1) ** 2)

    def ridge(theta):
        return smooth(theta) + (4.4 if 0.5 < theta[0] < 0.52 else 0.0)

    def blind_search(problem, **options):
        return search_modes(BoxProblem(2, smooth), **options)

    monkeypatch.setattr(fast, "search_modes", blind_search)
    diagnostics = _fit(BoxProblem(2, ridge)).diagnostics

    assert 0.5 < diagnostics["search"]["best_point"]["excess_over_modes"] < 4.5
    assert FLAG_BETTER_POINT in diagnostics["flags"]
    assert diagnostics["reliable"] is False


# ---------------------------------------------------------------------------
# The rule on the climbs
# ---------------------------------------------------------------------------


def _gaussian(theta):
    return -0.5 * np.sum(((theta - 0.4) / 0.05) ** 2)


def test_too_few_climbs_make_a_fit_unreliable():
    """The same easy posterior is reliable with the default ceiling."""
    with pytest.warns(UserWarning, match="at least 24 climbs"):
        few = _fit(BoxProblem(2, _gaussian), starts=4).diagnostics

    enough = _fit(BoxProblem(2, _gaussian)).diagnostics

    assert few["search"]["climbs"] == few["search"]["ceiling"] == 4
    assert few["search"]["sure"] is False
    assert few["flags"] == [FLAG_SEARCH_UNSURE]
    assert few["reliable"] is False
    assert few["extension"] is None
    assert enough["search"]["sure"] is True
    assert enough["search"]["climbs"] == 24 < FAST_DEFAULTS["starts"] == 64
    assert enough["flags"] == []
    assert enough["reliable"] is True


def test_enough_climbs_give_no_warning(recwarn):
    _fit(BoxProblem(2, _gaussian), starts=24)

    assert not [one for one in recwarn if "climbs" in str(one.message)]


def test_the_new_flags_are_unreliable():
    assert {FLAG_BETTER_POINT, FLAG_SEARCH_UNSURE} <= set(UNRELIABLE_FLAGS)


@pytest.mark.parametrize(
    ("converged", "hits", "challenged", "excess", "sure"),
    [
        (24, 4, True, 0.0, True),
        (24, 4, True, BETTER_POINT_MARGIN, True),
        (23, 23, True, 0.0, False),  # fewer climbs than the least
        (24, 3, True, 0.0, False),  # the kept mode reached only three times
        (24, 24, False, 0.0, False),  # never challenged
        (64, 64, True, 0.51, False),  # a better point was seen
        (0, 0, False, np.inf, False),
    ],
)
def test_the_rule_on_the_climbs(converged, hits, challenged, excess, sure):
    verdict = StartsRule().verdict(
        converged=converged, hits=hits, challenged=challenged, excess=excess
    )

    assert verdict.sure is sure
    assert verdict.reason


def test_the_share_that_a_missed_mode_may_have():
    """The share that all the climbs miss with probability 0.05."""
    for climbs in (1, 24, 64):
        assert (1.0 - missed_share(climbs)) ** climbs == pytest.approx(0.05)

    assert missed_share(24) == pytest.approx(0.117, abs=1e-3)
    assert missed_share(0) == 1.0


# ---------------------------------------------------------------------------
# The climbs
# ---------------------------------------------------------------------------


def test_the_two_climbs_end_on_the_same_mode():
    """Gauss-Newton on the residuals, BFGS without them, in fewer evaluations."""
    start = np.array([0.5, 0.3, -0.5, 0.8])
    whitened = climb(CurveProblem(), start)
    numbers = climb(CurveProblem(whitened=False), start)

    assert whitened.method == METHOD_GAUSS_NEWTON
    assert numbers.method == METHOD_BFGS
    assert whitened.converged and numbers.converged
    assert whitened.log_posterior == pytest.approx(numbers.log_posterior, abs=1e-2)
    assert whitened.evaluations < 0.5 * numbers.evaluations
    assert len(merge_ends([whitened, numbers], np.array([0, 0, 0, 1], bool))) == 1


def test_a_climb_crosses_the_cut_of_a_period():
    """From a phase of 0.08 to the mode at 0.93, through 0 and not around."""
    start = np.array([0.5, -0.6, -0.2, 0.08])
    end = climb(CurveProblem(), start)

    assert end.converged
    assert end.y[3] == pytest.approx(0.93, abs=0.01)
    assert np.all((end.y[3] >= 0.0) & (end.y[3] < 1.0))


def test_a_climb_counts_every_evaluation_and_remembers_the_best():
    problem = CurveProblem()
    calls = []
    pair = problem._pair

    def counted(theta):
        calls.append(np.array(theta))
        return pair(theta)

    problem._pair = counted
    end = climb(problem, np.zeros(4))

    assert end.evaluations == len(calls)
    assert end.best.log_posterior >= end.log_posterior
    assert end.best.log_likelihood == pytest.approx(
        max(-0.5 * w @ w + c for w, c in map(pair, calls)), abs=1.0
    )


def test_a_likelihood_that_is_not_a_number_stops_the_climb():
    class Broken(CurveProblem):
        def whitened_residuals(self, theta):
            return np.full(3, np.nan), 0.0

    with pytest.raises(RuntimeError, match="NaN"):
        climb(Broken(), np.zeros(4))


def test_the_fast_derivatives_end_on_the_same_mode():
    """The heights are exact with them too, and so are the last Jacobians."""

    class Derived(CurveProblem):
        asked = 0

        def whitened_derivatives(self, theta, displaced):
            self.asked += 1
            here, constant = self._pair(theta)
            pairs = [self._pair(one) for one in displaced]

            # A derivative wrong by 1 %, as an approximate rule may give.
            return (
                1.01 * np.column_stack([w - here for w, _ in pairs]),
                np.array([c - constant for _, c in pairs]),
            )

    start = np.array([0.5, 0.3, -0.5, 0.8])
    problem = Derived()
    fast = climb(problem, start)
    slow = climb(CurveProblem(), start)

    assert problem.asked > 2
    assert fast.converged and slow.converged
    assert fast.log_posterior == pytest.approx(slow.log_posterior, abs=1e-3)
    assert fast.y == pytest.approx(slow.y, abs=1e-2)
    assert fast.precision == pytest.approx(slow.precision, rel=0.05)


def test_the_fast_derivatives_are_corrected_and_the_exact_stage_is_capped(
    monkeypatch,
):
    """Broyden steps save derivatives, and both kinds share the limit of a climb."""

    class Derived(CurveProblem):
        def __init__(self):
            super().__init__()
            self.asked = 0

        def whitened_derivatives(self, theta, displaced):
            self.asked += 1
            here, constant = self._pair(theta)
            pairs = [self._pair(one) for one in displaced]

            return (
                np.column_stack([w - here for w, _ in pairs]),
                np.array([c - constant for _, c in pairs]),
            )

    start = np.array([0.5, 0.3, -0.5, 0.8])
    corrected, fresh = Derived(), Derived()
    first = climb(corrected, start)
    monkeypatch.setattr(search, "CORRECTED_STEPS", 0)
    second = climb(fresh, start)

    assert first.converged and second.converged
    assert first.log_posterior == pytest.approx(second.log_posterior, abs=1e-2)
    assert corrected.asked < fresh.asked

    # A stage that never settles takes the whole limit, and the exact one after it
    # only its least number of Jacobians.
    stages = []
    descend = search._descend

    def counted(stage, x, **options):
        end = descend(stage, x, **options)
        stages.append((options["iterations"], end.iterations))

        return end

    monkeypatch.setattr(search, "GAIN_TOLERANCE", 0.0)
    monkeypatch.setattr(search, "_descend", counted)
    monkeypatch.setattr(search, "_higher_turned", lambda target, end: None)
    climb(Derived(), start, max_iterations=5, first_stage=False)

    assert stages[0][0] == 5
    assert stages[1][0] == max(search.EXACT_ITERATIONS, 5 - stages[0][1])


class SaddleProblem(BoxProblem):
    """A cyclic angle whose residuals have a stationary point that is no maximum.

    ``w = (1.61 cos f, sin f)`` with ``f`` over half a turn, as a position angle.
    At an angle of 0.75 ``J.T w`` vanishes and ``J.T J`` is positive, so that a
    Gauss-Newton step finds nothing to gain; the true curvature is negative there.
    The maximum is at 0.25, higher by 0.8.
    """

    def __init__(self, whitened):
        super().__init__(2, self._height, cyclic=(1,))
        self.whitened = whitened

    @staticmethod
    def _residuals(theta):
        angle = np.pi * (theta[1] - 0.75)

        return np.array(
            [
                (theta[0] - 0.5) / 0.05,
                np.sqrt(2.6) * np.cos(angle),
                np.sin(angle),
            ]
        )

    def _height(self, theta):
        return -0.5 * float(np.sum(self._residuals(theta) ** 2))

    def whitened_residuals(self, theta):
        return (self._residuals(theta), 0.0) if self.whitened else None


@pytest.mark.parametrize("whitened", [True, False])
def test_a_climb_leaves_a_saddle_along_an_angle(monkeypatch, whitened):
    """The slope vanishes at an angle of 0.75, which is no maximum."""
    problem = SaddleProblem(whitened)
    saddle = np.array([0.0, 0.75])
    end = climb(problem, saddle)

    assert end.converged
    assert end.y == pytest.approx([0.0, 0.25], abs=0.01)
    assert np.array_equal(end.start, saddle)

    monkeypatch.setattr(search, "_higher_turned", lambda target, end: None)
    blind = climb(problem, saddle)

    assert blind.converged
    assert blind.y == pytest.approx(saddle, abs=0.01)
    assert end.log_posterior - blind.log_posterior == pytest.approx(0.8, abs=0.01)


def test_a_climb_that_stays_below_a_turned_angle_has_not_converged(monkeypatch):
    """At most three times it goes on; then the end is known to be no maximum."""
    calls = []

    def always(target, end):
        calls.append(end)

        return end.y

    monkeypatch.setattr(search, "_higher_turned", always)
    end = climb(SaddleProblem(True), np.array([0.3, 0.3]))

    assert len(calls) == search.TURNED_CLIMBS + 1
    assert not end.converged


def test_the_first_stage_may_be_weighted_by_the_signal():
    """A weight changes the way, not the end."""

    class Weighted(CurveProblem):
        def signal_to_noise(self):
            return np.abs(self.data) / np.sqrt(0.02**2 + 1e-4 * self.data)

    start = np.array([-1.0, 1.0, 2.0, 0.1])
    weighted = climb(Weighted(), start)
    plain = climb(CurveProblem(), start)

    assert weighted.converged and plain.converged
    assert weighted.log_posterior == pytest.approx(plain.log_posterior, abs=1e-2)


def test_a_coordinate_pressed_on_a_bound_reaches_its_maximum():
    """The best level lies beyond the edge of its prior: the climb ends in ``y``.

    The maximum in the logit coordinate is where the push of the data and the pull
    of the prior balance.
    """

    class Pressed(CurveProblem):
        def __init__(self, whitened=True):
            super().__init__(whitened)
            self.data = self._model(np.array([0.62, 0.35, 1.2, 0.93]))

    start = np.array([0.5, 0.3, -0.5, 0.8])
    end = climb(Pressed(), start)
    numbers = climb(Pressed(whitened=False), end.y)

    assert end.converged
    assert end.y[2] > 5.0
    assert end.log_posterior == pytest.approx(numbers.log_posterior, abs=1e-2)


def test_the_box_step_is_the_minimum_inside_the_box():
    """Against a bounded least-squares solver, on nearly singular matrices."""
    from scipy.optimize import lsq_linear

    rng = np.random.default_rng(5)

    for size in (2, 5, 12):
        for _ in range(10):
            jacobian = rng.normal(size=(30, size)) * 10.0 ** rng.uniform(-3, 2, size)
            jacobian[:, 0] = jacobian[:, -1] * (1.0 + 1e-3 * rng.normal(size=30))
            data = 5.0 * rng.normal(size=30)
            lower, upper = -rng.uniform(0.0, 1.0, size), rng.uniform(0.0, 1.0, size)
            matrix, gradient = jacobian.T @ jacobian, jacobian.T @ data
            step, side = search._box_step(matrix, gradient, lower, upper)
            other = lsq_linear(jacobian, -data, bounds=(lower, upper), method="bvls")

            def model(d):
                return float(gradient @ d + 0.5 * d @ matrix @ d)

            assert np.all((step >= lower - 1e-12) & (step <= upper + 1e-12))
            assert np.array_equal(step[side == 1], upper[side == 1])
            assert model(step) == pytest.approx(model(other.x), rel=1e-6, abs=1e-6)


# ---------------------------------------------------------------------------
# The starts, the rounds and the challenge
# ---------------------------------------------------------------------------


class ProposingProblem(BoxProblem):
    """A narrow better mode that no start of the prior reaches.

    The wide mode at 0.3 takes every climb. The problem knows that a better one
    may lie at the mirrored position and proposes it when asked for alternatives.
    """

    def __init__(self, starts=None, alternatives=True):
        super().__init__(2, self._two)
        self.starts = starts
        self.mirrored = alternatives
        self.challenged = []

    @staticmethod
    def _two(theta):
        wide = -0.5 * np.sum(((theta - 0.3) / 0.05) ** 2)
        narrow = 30.0 - 0.5 * np.sum(((theta - 0.7) / 1e-3) ** 2)

        return max(wide, narrow)

    def starting_points(self, rng, count):
        if self.starts is None:
            return None

        return [self.starts + 0.01 * rng.uniform(size=2) for _ in range(count)]

    def alternatives(self, cube, rng):
        self.challenged.append(np.array(cube))

        return [1.0 - cube] if self.mirrored else []


def test_a_challenge_replaces_the_mode_and_credits_its_climbs():
    problem = ProposingProblem()
    found = _search(problem)

    assert found.modes[0].end.origin == ORIGIN_CHALLENGE
    assert search.search_to_cube(
        found.modes[0].end.y, np.zeros(2, bool)
    ) == pytest.approx([0.7, 0.7], abs=1e-3)
    # The wide mode was challenged with gain, the narrow one without.
    assert [one.gained is not None for one in found.challenges] == [True, False]
    assert len(problem.challenged) == 2
    assert found.modes[0].hits == 0
    assert found.modes[0].credited == found.hits >= 20
    assert found.verdict.sure
    # The climbs of the challenges are not climbs of the rule.
    assert len(found.climbs) == 24 == len(found.ends) - 2


def test_without_the_challenge_the_wide_mode_is_kept():
    """What the challenge of the test above changes."""
    found = _search(ProposingProblem(alternatives=False))

    assert found.modes[0].end.origin == ORIGIN_PRIOR
    assert found.modes[0].log_posterior < 0.0
    assert [one.gained for one in found.challenges] == [None]


class ThreeLevels(BoxProblem):
    """Three maxima of heights 0, 10 and 20, and what a challenge knows of them.

    The lowest is the widest. A challenge of a maximum proposes the point of
    ``leads`` for it, or nothing.
    """

    PLACES = np.array([0.2, 0.5, 0.8])

    def __init__(self, leads, starts=(0, 1, 2, 1)):
        super().__init__(1, self._levels)
        self.leads = leads
        self.starts = starts
        self.asked = []

    def _levels(self, theta):
        falls = -0.5 * ((theta[0] - self.PLACES) / 0.02) ** 2

        return float(np.max(np.array([0.0, 10.0, 20.0]) + falls))

    def starting_points(self, rng, count):
        places = self.PLACES[list(self.starts)[:count]]

        return [np.array([place + 0.01 * rng.uniform()]) for place in places]

    def alternatives(self, cube, rng):
        nearest = int(np.argmin(np.abs(self.PLACES - cube[0])))
        self.asked.append(nearest)

        return [np.array([self.PLACES[to]]) for to in self.leads.get(nearest, ())]


def test_every_maximum_is_challenged_once_the_kept_one_first():
    problem = ThreeLevels({})
    found = _search(problem)

    assert found.verdict.sure
    assert len(found.modes) == 3
    assert problem.asked == [2, 1, 0]
    assert [one.gained for one in found.challenges] == [None] * 3
    assert found.unchallenged == 0


def test_a_lower_maximum_whose_challenge_leads_up_is_credited():
    """No climb but one of a challenge reaches the highest maximum.

    The climbs on the lowest one are credited through the middle one, which leads
    to it; the first challenge, of the kept mode, gains nothing by itself.
    """
    problem = ThreeLevels({0: (1,), 1: (2,)}, starts=(0, 1, 0, 1))
    problem._log_likelihood = lambda theta: (
        problem._levels(theta) if theta[0] < 0.65 or 0.75 < theta[0] else -1e3
    )
    found = _search(problem)
    kept = found.modes[0]

    assert found.verdict.sure
    assert kept.log_posterior == pytest.approx(20.0 + np.log(0.16), abs=0.1)
    assert problem.asked[0] == 1 or problem.asked[0] == 2
    assert sorted(problem.asked) == [0, 1, 2]
    assert found.hits == kept.hits + kept.credited == found.converged


def test_the_number_of_challenged_maxima_is_limited(monkeypatch):
    monkeypatch.setattr(search, "CHALLENGED_MAXIMA", 2)
    problem = ThreeLevels({})
    found = _search(problem)
    record = fast._search_record(problem, found, found.best, 0.0)

    assert problem.asked == [2, 1]
    assert found.unchallenged == record["maxima_not_challenged"] == 1
    assert found.verdict.sure


def test_no_maximum_is_challenged_before_enough_climbs_converged():
    """A search that ends with too few challenges its kept mode alone."""
    problem = ThreeLevels({})
    found = _search(problem, starts=16)

    assert problem.asked == [2]
    assert {end.round for end in found.ends} == {1, 2}
    assert found.unchallenged == 2
    assert not found.verdict.sure


def test_the_best_point_seen_gets_a_climb_of_its_own():
    """A narrow mode that the scan sees once, and whose climb ends elsewhere."""

    class Glimpse(BoxProblem):
        """The first climb looks at one point of the narrow mode and goes on."""

        def __init__(self):
            super().__init__(2, ProposingProblem._two)

    real = search.climb
    glimpse = search.cube_to_search(np.array([0.7005, 0.7]), np.zeros(2, bool))
    calls = []

    def passing(problem, start, **options):
        end = real(problem, start, **options)
        calls.append(options)

        if len(calls) == 1:
            target = search.SearchTarget(problem)
            target(glimpse)
            end = dataclasses.replace(end, best=target.best)

        return end

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(search, "climb", passing)
        found = _search(Glimpse(), starts=24)

    extra = [end for end in found.ends if end.origin == ORIGIN_BEST_POINT]

    assert len(extra) == 1 and extra[0].round == 1
    assert found.modes[0].end is extra[0]
    assert found.modes[0].hits == 0
    assert len(found.climbs) == 24
    assert found.best.log_posterior - found.modes[0].log_posterior < SAME_MAXIMUM
    # One climb found it, and no independent one: the search is not sure.
    assert not found.verdict.sure


def test_half_of_a_round_starts_from_the_data():
    problem = ProposingProblem(starts=np.array([0.25, 0.25]), alternatives=False)
    found = _search(problem)
    origins = [end.origin for end in found.climbs]
    first = [ORIGIN_DATA] * 4 + [ORIGIN_PRIOR] * 4

    assert origins == found.rounds * first
    starts = np.array([end.start for end in found.climbs])
    assert len(np.unique(starts, axis=0)) == len(starts)
    # Of the four climbs from the prior, two take one point and two share the scan.
    scans = [end.scan_evaluations for end in found.climbs]
    assert scans == found.rounds * [0, 0, 0, 0, 1, 1, 128, 128]
    assert [end.round for end in found.climbs] == [
        number for number in range(1, found.rounds + 1) for _ in range(ROUND_CLIMBS)
    ]


def test_a_round_without_starts_from_the_data():
    """Four climbs choose among their own points; four take the first."""
    found = _search(CurveProblem(), starts=8)
    scans = [end.scan_evaluations for end in found.climbs]

    assert [end.origin for end in found.climbs] == [ORIGIN_PRIOR] * 8
    assert scans == [1, 1, 1, 1, 64, 64, 64, 64]


def test_a_start_outside_the_cube_is_refused():
    problem = ProposingProblem(starts=np.array([1.5, 0.5]))

    with pytest.raises(ValueError, match="unit cube"):
        _search(problem)


def test_a_climb_that_ended_high_without_converging_is_taken_up_again(monkeypatch):
    """The third climb stops early above the others, on the way to a better mode."""
    real = search.climb
    calls = []

    def stopped(problem, start, **options):
        calls.append(options)

        if len(calls) != 3:
            return real(problem, start, **options)

        end = real(problem, search.cube_to_search(np.array([0.7, 0.7]), False))
        y = end.y + 1e-3

        return dataclasses.replace(
            end,
            y=y,
            log_posterior=search.SearchTarget(problem)(y),
            converged=False,
        )

    monkeypatch.setattr(search, "climb", stopped)
    found = _search(ProposingProblem(alternatives=False), starts=8)

    assert found.climbs[2].converged
    assert found.climbs[2].log_posterior > found.climbs[1].log_posterior + SAME_MAXIMUM
    assert found.modes[0].climbs == [2]
    assert sum(options.get("first_stage") is False for options in calls) == 1


def test_a_climb_that_never_converges_counts_for_nothing(monkeypatch):
    real = search.climb

    def stopped(problem, start, **options):
        return dataclasses.replace(real(problem, start, **options), converged=False)

    monkeypatch.setattr(search, "climb", stopped)
    found = _search(BoxProblem(2, _gaussian), starts=16)

    assert len(found.climbs) == 16
    assert found.converged == found.hits == 0
    assert found.verdict.sure is False


def test_the_search_stops_with_the_rule_and_not_inside_a_round():
    found = _search(CurveProblem())

    assert found.verdict.sure
    assert len(found.climbs) == found.rounds * ROUND_CLIMBS
    assert found.converged >= 24
    assert found.hits >= 4
    assert found.best.log_posterior - found.modes[0].log_posterior < 1e-2


@pytest.mark.parametrize("maxima", [1, 3])
def test_the_result_does_not_depend_on_the_number_of_processes(maxima):
    """With one maximum, and with three that are challenged and credited."""
    config = {"name": FAST_BACKEND_NAME, "seed": 3, "draws": MINIMUM_DRAWS}
    fits = [
        make_sampler(
            {**config, "execution": {"processes": count, "progress": False}},
            problem=(
                CurveProblem() if maxima == 1 else ThreeLevels({0: (1,), 1: (2,)})
            ),
        ).fit()
        for count in (1, 2, 3)
    ]

    assert fits[0].diagnostics["search"]["modes"] == maxima
    assert fits[0].diagnostics["search"]["challenges"] == maxima

    for other in fits[1:]:
        assert np.array_equal(fits[0].samples, other.samples)
        assert np.array_equal(fits[0].weights, other.weights)
        assert fits[0].diagnostics["search"] == other.diagnostics["search"]
        assert fits[0].diagnostics["evaluations"] == other.diagnostics["evaluations"]


def test_the_record_of_the_search_is_complete_and_can_be_written():
    diagnostics = _fit(CurveProblem(), seed=5).diagnostics
    record = diagnostics["search"]
    evaluations = diagnostics["evaluations"]

    json.dumps(record, allow_nan=False)
    assert record["method"] == METHOD_GAUSS_NEWTON
    assert record["climbs"] == len(record["ends"])
    assert record["hits"] == sum(
        end["mode"] == 0 and end["converged"] for end in record["ends"]
    )
    assert record["converged"] == sum(end["converged"] for end in record["ends"])
    assert record["converged"] == record["converged_data"] + record["converged_prior"]
    assert record["converged_data"] == 0
    assert record["maxima_not_challenged"] == 0
    assert [end["round"] for end in record["ends"]] == [
        1 + index // ROUND_CLIMBS for index in range(record["climbs"])
    ]
    assert record["missed_share"] == missed_share(record["converged"])
    assert record["challenges"] == 1
    assert record["kept_log_posterior"] == pytest.approx(
        record["best_point"]["log_posterior"], abs=0.1
    )
    assert record["best_point"]["margin"] == BETTER_POINT_MARGIN
    assert set(record["best_point"]["parameters"]) == set(CurveProblem.parameter_names)
    assert diagnostics["calls"] == sum(evaluations.values())
    assert evaluations["optimization"] >= sum(
        end["evaluations"] for end in record["ends"]
    )


def test_a_climb_that_only_slowed_down_has_not_converged():
    """A flat start satisfies the tolerance; the slope behind it does not."""

    def look(x):
        slope = 2e-4 * x[0] + max(x[0] - 1.0, 0.0)

        return np.array([40.0 - slope]), 0.0

    stage = search._Stage(
        look=look,
        caps=np.array([1.0]),
        lower=np.array([-np.inf]),
        upper=np.array([np.inf]),
        first_steps=np.array([1e-3]),
        largest_steps=np.array([1e-3]),
    )
    short = search._descend(stage, np.zeros(1), iterations=2, least_iterations=2)
    enough = search._descend(stage, np.zeros(1), iterations=60, least_iterations=2)

    assert abs(short.gradient[0]) > 1.0
    assert not short.converged
    assert enough.converged
    assert enough.objective < 1e-6


def test_a_climb_stopped_by_an_edge_of_the_support_has_not_converged():
    """Failed trials shrink the box until a step promises nothing: no maximum."""

    def look(x):
        if x[0] + x[1] > 4.0:
            return None

        return np.array([(x[0] - 6.0) / 0.05, x[1] / 0.05]), 0.0

    stage = search._Stage(
        look=look,
        caps=np.ones(2),
        lower=np.full(2, -np.inf),
        upper=np.full(2, np.inf),
        first_steps=np.full(2, 1e-3),
        largest_steps=np.full(2, 1e-3),
    )
    end = search._descend(stage, np.array([1.0, 1.0]), iterations=60)

    assert np.max(np.abs(end.gradient)) > 100.0
    assert not end.converged


def test_a_challenge_without_alternatives_says_so():
    """A problem that proposes nothing is not said to have been challenged."""
    result = _search(BoxProblem(4, _two_basins))

    assert result.verdict.sure
    assert "proposed no alternative" in result.verdict.reason
    assert result.challenges
    assert all(one.climbs == 0 for one in result.challenges)
