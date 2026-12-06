"""Tests of the quantities that the precision rule of the fast backend judges.

A problem declares them through ``precision_quantities``; by default the rule
judges every parameter. The problem that the pipeline builds for the fit of
one image replaces the position angle of each ellipse of the model's geometry
contract by the two components of its ellipticity,
``e1 = g cos 2 theta`` and ``e2 = g sin 2 theta`` with ``g = (1 - q) / (1 + q)``,
which stay constrained as the ellipse becomes round, where the angle is free.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from baymorph.fitting import Parameter, ParameterSet, fast, make_sampler
from baymorph.fitting.fast import FAST_BACKEND_NAME
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.fitting.priors import UniformPrior
from baymorph.fitting.problem import InferenceProblem, PrecisionQuantities
from baymorph.likelihood import GaussianImageLikelihood
from baymorph.models.geometry import (
    ellipticity_components,
    ellipticity_names,
    sampled_ellipses,
)
from baymorph.pipeline.real_fit import (
    _build_image_inference_problem,
    _make_model_factory,
)

HALF_PI = 0.5 * np.pi


@pytest.fixture(autouse=True)
def _domain_gate_off(monkeypatch):
    """The toy problems declare no extension domain."""
    monkeypatch.setattr(fast, "EXTENSION_DOMAIN_GATE", False)


class RoundProblem(InferenceProblem):
    """A nearly round ellipse: the angle is free, the ellipticity is not.

    The likelihood is Gaussian in ``(e1, e2)`` about zero, with ``x`` a
    Gaussian nuisance. ``declare`` switches the ellipticity components on in
    place of the angle.
    """

    def __init__(self, declare):
        self.declare = declare

    ndim = 3
    parameter_names = ["q", "theta", "x"]
    cyclic_coordinates = (1,)

    def prior_transform(self, cube):
        cube = np.asarray(cube, dtype=float)

        return np.array([0.2 + 0.8 * cube[0], -HALF_PI + np.pi * cube[1], cube[2]])

    def log_likelihood(self, theta):
        first, second = ellipticity_components(theta[0], theta[1])

        return float(
            -0.5 * (first**2 + second**2) / 0.02**2 - 0.5 * ((theta[2] - 0.5) / 0.05) ** 2
        )

    def precision_quantities(self, samples):
        if not self.declare:
            return None

        first, second = ellipticity_components(samples[:, 0], samples[:, 1])

        return PrecisionQuantities(
            names=("q", "e1", "e2", "x"),
            values=np.column_stack([samples[:, 0], first, second, samples[:, 2]]),
        )


def _fit(problem, **settings):
    config = {
        "name": FAST_BACKEND_NAME,
        "execution": {"processes": 1, "progress": False},
        **settings,
    }

    return make_sampler(config, problem=problem).fit()


# ---------------------------------------------------------------------------
# The ellipticity
# ---------------------------------------------------------------------------


def test_ellipticity_components_of_known_ellipses():
    first, second = ellipticity_components(
        [1.0, 0.5, 0.5, 0.5, 0.25], [0.3, 0.0, 0.25 * np.pi, HALF_PI, -0.25 * np.pi]
    )

    np.testing.assert_allclose(first, [0.0, 1.0 / 3.0, 0.0, -1.0 / 3.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(second, [0.0, 0.0, 1.0 / 3.0, 0.0, -0.6], atol=1e-15)

    # A half turn leaves the ellipse, and its ellipticity, unchanged.
    turned = ellipticity_components(0.7, 0.4 + np.pi)
    np.testing.assert_allclose(turned, ellipticity_components(0.7, 0.4), atol=1e-15)


def test_ellipticity_names_follow_the_angles():
    assert ellipticity_names("theta") == ("e1", "e2")
    assert ellipticity_names("theta_bulge") == ("e1_bulge", "e2_bulge")
    assert ellipticity_names("angle") == ("e1_angle", "e2_angle")


def test_sampled_ellipses_follow_the_geometry_contract():
    assert sampled_ellipses("single_sersic", ["re", "n", "q", "theta"]) == (
        ("q", "theta"),
    )
    assert sampled_ellipses(
        "double_sersic", ["q_bulge", "theta_bulge", "q_disk", "theta_disk"]
    ) == (("q_bulge", "theta_bulge"), ("q_disk", "theta_disk"))
    # An axis ratio that is not sampled leaves its angle alone.
    assert sampled_ellipses("single_sersic", ["re", "n", "theta"]) == ()
    # No geometry contract, or no registered model: no ellipse.
    assert sampled_ellipses("boxy_sersic", ["q", "theta"]) == ()
    assert sampled_ellipses("not_a_model", ["q", "theta"]) == ()
    assert sampled_ellipses(None, ["q", "theta"]) == ()


# ---------------------------------------------------------------------------
# The declaration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"names": ("a",)}, "one distinct string name"),
        ({"names": ("a", "a")}, "one distinct string name"),
        ({"values": np.array([[0.0, np.nan]])}, "finite"),
        ({"periodic": {2: (np.pi, 0.0)}}, "index of a column"),
        ({"periodic": {0: (0.0, 0.0)}}, "positive period"),
        ({"values": np.zeros(2)}, "shape"),
    ],
)
def test_precision_quantities_are_validated(change, message):
    settings = {"names": ("a", "b"), "values": np.zeros((3, 2)), **change}

    with pytest.raises(ValueError, match=message):
        PrecisionQuantities(**settings)


def test_the_default_problem_declares_no_quantities():
    problem = RoundProblem(declare=False)

    assert InferenceProblem.precision_quantities(problem, np.zeros((2, 3))) is None


def _no_model(**values):
    return None


def _image_problem(ellipses, theta_prior=(-HALF_PI, HALF_PI)):
    parameters = ParameterSet(
        [
            Parameter("n", prior=UniformPrior(0.5, 6.0)),
            Parameter("q", prior=UniformPrior(0.2, 1.0)),
            Parameter("theta", prior=UniformPrior(*theta_prior), period=np.pi),
            Parameter("phase", prior=UniformPrior(0.0, np.pi), period=np.pi),
        ]
    )
    likelihood = GaussianImageLikelihood(
        data=np.zeros((5, 5)), noise=np.ones((5, 5)), mask=np.zeros((5, 5), dtype=bool)
    )

    return ImageInferenceProblem(
        model_factory=_no_model,
        parameters=parameters,
        likelihood=likelihood,
        ellipses=ellipses,
    )


def test_image_problem_replaces_each_angle_by_the_ellipticity():
    problem = _image_problem([("q", "theta")])
    rng = np.random.default_rng(4)
    samples = np.column_stack(
        [
            rng.uniform(0.5, 6.0, 50),
            rng.uniform(0.2, 1.0, 50),
            rng.uniform(-HALF_PI, HALF_PI, 50),
            rng.uniform(0.0, np.pi, 50),
        ]
    )
    quantities = problem.precision_quantities(samples)
    first, second = ellipticity_components(samples[:, 1], samples[:, 2])

    assert quantities.names == ("n", "q", "e1", "e2", "phase")
    np.testing.assert_array_equal(quantities.values[:, 0], samples[:, 0])
    np.testing.assert_array_equal(quantities.values[:, 1], samples[:, 1])
    np.testing.assert_array_equal(quantities.values[:, 2], first)
    np.testing.assert_array_equal(quantities.values[:, 3], second)
    np.testing.assert_array_equal(quantities.values[:, 4], samples[:, 3])
    # The phase keeps its period; the replaced angle has none.
    assert quantities.periodic == {4: (pytest.approx(np.pi), 0.0)}
    # The problem goes to the worker processes of a fit.
    copy = pickle.loads(pickle.dumps(problem))
    assert copy.precision_quantities(samples).names == quantities.names


def test_image_problem_without_ellipses_declares_none():
    assert _image_problem(()).precision_quantities(np.zeros((3, 4))) is None


@pytest.mark.parametrize(
    "ellipses",
    [[("q", "psi")], [("q", "theta", "n")], [("q", "theta"), ("n", "theta")]],
)
def test_image_problem_refuses_ellipses_it_cannot_judge(ellipses):
    with pytest.raises(ValueError):
        _image_problem(ellipses)


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [("single_sersic", (("q", "theta"),)), ("boxy_sersic", ()), (None, ())],
)
def test_pipeline_problem_declares_the_ellipses_of_the_model(model_name, expected):
    parameters = ParameterSet(
        [
            Parameter("n", prior=UniformPrior(0.5, 6.0)),
            Parameter("q", prior=UniformPrior(0.2, 1.0)),
            Parameter("theta", prior=UniformPrior(-HALF_PI, HALF_PI), period=np.pi),
        ]
    )
    problem = _build_image_inference_problem(
        model_factory=_make_model_factory("single_sersic", None),
        model_name=model_name,
        parameters=parameters,
        likelihood_cfg={"type": "gaussian"},
        data_fit=np.zeros((5, 7)),
        noise_fit=np.ones((5, 7)),
        mask_fit=np.zeros((5, 7), dtype=bool),
    )

    # The production factory records single_sersic when no model is given.
    if model_name is None:
        expected = (("q", "theta"),)

    assert problem.ellipses == expected


# ---------------------------------------------------------------------------
# The backend
# ---------------------------------------------------------------------------


def _encoded(values):
    return [float(value) if np.isfinite(value) else None for value in values]


def test_the_rule_judges_the_declared_quantities():
    # The record and the verdict are those of the declared quantities of the
    # returned draws, with the fit's seed: the components replace the angle.
    problem = RoundProblem(declare=True)
    seed = 21
    result = _fit(problem, seed=seed)
    record = result.diagnostics["precision"]
    quantities = problem.precision_quantities(result.samples)
    again = fast.interval_precision(
        quantities.values, result.weights, periodic=quantities.periodic, seed=seed
    )

    assert list(record["quantities"]) == ["q", "e1", "e2", "x"]
    assert record["worst"] == float(again.worst)
    assert record["precise"] is again.precise

    for index, name in enumerate(quantities.names):
        assert record["quantities"][name] == _encoded(again.ratios[index])

    # Without the declaration the angle is judged, on the branch of its
    # posterior.
    plain = _fit(RoundProblem(declare=False), seed=seed).diagnostics

    assert list(plain["precision"]["quantities"]) == ["q", "theta", "x"]


def test_a_declaration_with_the_wrong_rows_stops_the_fit():
    class Broken(RoundProblem):
        def precision_quantities(self, samples):
            return PrecisionQuantities(names=("a",), values=np.zeros((3, 1)))

    with pytest.raises(ValueError, match="one row per draw"):
        _fit(Broken(declare=True), seed=1)


def test_a_declaration_of_the_wrong_type_stops_the_fit():
    class Broken(RoundProblem):
        def precision_quantities(self, samples):
            return {"names": ("a",)}

    with pytest.raises(TypeError, match="PrecisionQuantities"):
        _fit(Broken(declare=True), seed=1)
