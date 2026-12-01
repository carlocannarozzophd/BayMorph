"""Tests for the backend-neutral seed of the native samplers."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import baymorph.fitting.backends as backends_module
import baymorph.fitting.dynesty as dynesty_module
from baymorph.fitting.backends import (
    SAMPLER_SEED_BOUND,
    DynestyBackend,
    NautilusBackend,
    PocoMCBackend,
    draw_sampler_seed,
    resolve_configured_sampler_seed,
    validate_sampler_seed,
)
from baymorph.fitting.parameters import (
    Parameter,
    ParameterSet,
)
from baymorph.fitting.problem import InferenceProblem
from baymorph.pipeline import real_fit
from baymorph.pipeline.checkpoint_signing import (
    prepare_signed_sampler_checkpoint,
)
from baymorph.pipeline.config import (
    resolve_config,
    validate_sampler_config,
)

DRAWN_SEED = 3_141_592_653
SERIAL = {
    "processes": 1,
    "progress": False,
}


class GaussianProblem(InferenceProblem):
    """Two uniform parameters on the unit square, Gaussian likelihood."""

    parameters = ParameterSet(
        [
            Parameter("x", 0.0, 1.0),
            Parameter("y", 0.0, 1.0),
        ]
    )

    @property
    def ndim(self) -> int:
        return 2

    @property
    def parameter_names(self) -> list[str]:
        return ["x", "y"]

    def prior_transform(self, cube: np.ndarray) -> np.ndarray:
        return np.asarray(cube, dtype=float)

    def log_likelihood(self, theta: np.ndarray) -> float:
        offset = (np.asarray(theta, dtype=float) - 0.5) / 0.1
        return float(-0.5 * np.sum(offset**2))


def _fake_posterior():
    """Return a two-sample weighted posterior in Nautilus order."""
    return (
        np.asarray([[0.4, 0.5], [0.6, 0.5]]),
        np.log(np.asarray([0.4, 0.6])),
        np.asarray([-1.0, -0.5]),
    )


@pytest.fixture
def fake_nautilus(monkeypatch):
    """Replace the Nautilus sampler with one that records its arguments."""
    captured = {}

    class FakeSampler:
        def __init__(self, prior, likelihood, n_dim, **kwargs):
            captured["init"] = kwargs
            self.log_z = -2.0
            self.n_eff = 50.0
            self.n_like = 100
            self.eta = 0.5
            self.f_live = 0.001
            self.discard_exploration = True

        def run(self, **kwargs):
            captured["run"] = kwargs
            return True

        def posterior(self, **kwargs):
            return _fake_posterior()

    monkeypatch.setitem(
        sys.modules,
        "nautilus",
        SimpleNamespace(Sampler=FakeSampler),
    )

    return captured


def _fake_dynesty_results():
    """Return minimal Dynesty-like results."""
    return SimpleNamespace(
        samples=np.asarray([[0.4, 0.5], [0.6, 0.5]]),
        logwt=np.log(np.asarray([0.4, 0.6])),
        logz=np.asarray([0.0]),
        logl=np.asarray([-1.0, -0.5]),
        logzerr=np.asarray([0.1]),
        ncall=np.asarray([10, 20]),
    )


@pytest.fixture
def fake_dynesty(monkeypatch):
    """Replace both Dynesty samplers with ones that record their arguments."""
    captured = {}

    class FakeSampler:
        def __init__(self, loglikelihood, prior_transform, ndim, **kwargs):
            captured["class"] = type(self).__name__
            captured["init"] = kwargs
            self.results = _fake_dynesty_results()
            # State of a converged run: delta ln Z ~ exp(-50) < dlogz.
            self.it = 2
            self.nlive = 2
            self.live_logl = np.array([-1.0, -0.5])
            self.saved_run = {"logvol": [-50.0], "logz": [0.0]}

        def run_nested(self, **kwargs):
            captured["run"] = kwargs

    class FakeNestedSampler(FakeSampler):
        pass

    class FakeDynamicNestedSampler(FakeSampler):
        pass

    monkeypatch.setattr(
        dynesty_module.dynesty,
        "NestedSampler",
        FakeNestedSampler,
    )
    monkeypatch.setattr(
        dynesty_module.dynesty,
        "DynamicNestedSampler",
        FakeDynamicNestedSampler,
    )

    return captured


@pytest.fixture
def fake_pocomc(monkeypatch):
    """Replace pocoMC with a sampler that records its arguments."""
    captured = {}

    class FakePrior:
        def __init__(self, distributions):
            self.distributions = distributions

    class FakeSampler:
        def __init__(self, prior, likelihood, n_dim, **kwargs):
            captured["init"] = kwargs
            self.results = {"calls": np.asarray([100])}

        def run(self, **kwargs):
            captured["run"] = kwargs

        def posterior(self, **kwargs):
            samples, log_weights, log_likelihood = _fake_posterior()
            return (
                samples,
                np.exp(log_weights),
                log_likelihood,
                np.asarray([0.0, 0.0]),
            )

        def evidence(self):
            return (-2.5, 0.15)

    monkeypatch.setitem(
        sys.modules,
        "pocomc",
        SimpleNamespace(Prior=FakePrior, Sampler=FakeSampler),
    )

    return captured


@pytest.fixture
def drawn_seed(monkeypatch):
    """Make the seed drawn at run time known to the test."""
    monkeypatch.setattr(
        backends_module,
        "draw_sampler_seed",
        lambda: DRAWN_SEED,
    )

    return DRAWN_SEED


def _assert_recorded(result, *, seed, source, resumed=False):
    """Check the seed record in the result and evidence provenance."""
    for provenance in (
        result.provenance,
        result.evidence.provenance,
    ):
        sampler = provenance["sampler"]

        assert sampler["seed"] == seed
        assert type(sampler["seed"]) is int
        assert sampler["seed_source"] == source
        assert sampler["resumed_from_checkpoint"] is resumed


def _same_generator(generator, seed) -> bool:
    """Return whether a generator is in the state of a fresh seeded one."""
    return (
        isinstance(generator, np.random.Generator)
        and generator.bit_generator.state
        == np.random.default_rng(seed).bit_generator.state
    )


def test_draw_sampler_seed_is_a_32_bit_integer():
    seeds = {draw_sampler_seed() for _ in range(8)}

    assert all(type(seed) is int for seed in seeds)
    assert all(0 <= seed < SAMPLER_SEED_BOUND for seed in seeds)
    assert len(seeds) > 1


def test_nautilus_draws_and_records_a_seed(fake_nautilus, drawn_seed):
    backend = NautilusBackend(
        problem=GaussianProblem(),
        config={"execution": SERIAL},
    )

    assert backend.configured_seed is None
    assert "seed" not in backend.config

    result = backend.fit()

    assert fake_nautilus["init"]["seed"] == drawn_seed
    _assert_recorded(result, seed=drawn_seed, source="drawn")
    assert "seed" not in result.provenance["sampler"]["init"]


@pytest.mark.parametrize("mode", ["static", "dynamic"])
def test_dynesty_draws_and_records_a_seed(fake_dynesty, drawn_seed, mode):
    result = DynestyBackend(
        problem=GaussianProblem(),
        config={"mode": mode, "execution": SERIAL},
    ).fit()

    expected_class = (
        "FakeNestedSampler" if mode == "static" else "FakeDynamicNestedSampler"
    )

    assert fake_dynesty["class"] == expected_class
    assert _same_generator(fake_dynesty["init"]["rstate"], drawn_seed)
    _assert_recorded(result, seed=drawn_seed, source="drawn")


def test_pocomc_draws_and_records_a_seed(fake_pocomc, drawn_seed):
    result = PocoMCBackend(
        problem=GaussianProblem(),
        config={"execution": SERIAL},
    ).fit()

    assert fake_pocomc["init"]["random_state"] == drawn_seed
    _assert_recorded(result, seed=drawn_seed, source="drawn")


def test_seed_record_reaches_the_fit_products(
    fake_nautilus,
    drawn_seed,
    tmp_path,
):
    from baymorph.pipeline.real_fit import save_real_fit_products
    from baymorph.results import InferenceResult, RealFitProducts

    result = NautilusBackend(
        problem=GaussianProblem(),
        config={"execution": SERIAL},
    ).fit()

    loaded = InferenceResult.load(result.save(tmp_path / "posterior.npz"))

    _assert_recorded(loaded, seed=drawn_seed, source="drawn")

    config = resolve_config(
        {
            "object": {"name": "test"},
            "data": {"image_path": "image.fits"},
            "outputs": {"root": str(tmp_path)},
            "fit": {"models": ["single_sersic"]},
        }
    )
    products = RealFitProducts(
        posterior=result,
        best_parameters={"x": 0.6, "y": 0.5},
        best_model_image=np.zeros((2, 2)),
        residual=np.zeros((2, 2)),
        norm_residual=np.zeros((2, 2)),
        chi2=1.0,
        ndof=3,
        reduced_chi2=1.0 / 3.0,
        model_name="single_sersic",
    )

    save_real_fit_products(
        config,
        "single_sersic",
        products,
        boundary_priors={},
    )

    summary = json.loads(
        (tmp_path / "test" / "fits" / "single_sersic" / "fit_summary.json").read_text()
    )

    assert summary["sampler"]["seed"] == drawn_seed
    assert summary["sampler"]["seed_source"] == "drawn"
    assert summary["sampler"]["resumed_from_checkpoint"] is False


def test_each_fit_draws_a_new_seed(fake_nautilus, monkeypatch):
    draws = iter([11, 22])
    monkeypatch.setattr(
        backends_module,
        "draw_sampler_seed",
        lambda: next(draws),
    )
    backend = NautilusBackend(
        problem=GaussianProblem(),
        config={"execution": SERIAL},
    )

    first = backend.fit()
    second = backend.fit()

    assert first.provenance["sampler"]["seed"] == 11
    assert second.provenance["sampler"]["seed"] == 22


def test_configured_seed_is_used_by_every_backend(
    fake_nautilus,
    fake_dynesty,
    fake_pocomc,
    drawn_seed,
):
    nautilus_result = NautilusBackend(
        problem=GaussianProblem(),
        config={"seed": 7, "execution": SERIAL},
    ).fit()
    dynesty_result = DynestyBackend(
        problem=GaussianProblem(),
        config={"seed": 7, "execution": SERIAL},
    ).fit()
    pocomc_result = PocoMCBackend(
        problem=GaussianProblem(),
        config={"seed": 7, "execution": SERIAL},
    ).fit()

    assert fake_nautilus["init"]["seed"] == 7
    assert _same_generator(fake_dynesty["init"]["rstate"], 7)
    assert fake_pocomc["init"]["random_state"] == 7

    for result in (nautilus_result, dynesty_result, pocomc_result):
        _assert_recorded(result, seed=7, source="configured")


def test_configured_seed_belongs_to_the_backend_configuration():
    backend = NautilusBackend(
        problem=GaussianProblem(),
        config={"seed": 7, "init": {"n_live": 100}},
    )

    assert backend.configured_seed == 7
    assert backend.config == {
        "name": "nautilus",
        "seed": 7,
        "execution": {},
        "init": {"n_live": 100},
        "run": {},
    }


@pytest.mark.parametrize(
    ("backend_class", "native_option", "fixture_name"),
    [
        (NautilusBackend, "seed", "fake_nautilus"),
        (PocoMCBackend, "random_state", "fake_pocomc"),
    ],
    ids=["nautilus", "pocomc"],
)
def test_native_seed_option_is_the_configured_seed(
    backend_class,
    native_option,
    fixture_name,
    drawn_seed,
    request,
):
    captured = request.getfixturevalue(fixture_name)

    result = backend_class(
        problem=GaussianProblem(),
        config={"init": {native_option: 5}, "execution": SERIAL},
    ).fit()

    assert captured["init"][native_option] == 5
    _assert_recorded(result, seed=5, source="configured")
    assert result.provenance["sampler"]["init"] == {native_option: 5}


@pytest.mark.parametrize(
    ("name", "native_option"),
    [("nautilus", "seed"), ("pocomc", "random_state")],
)
def test_backend_neutral_and_native_seed_together_are_refused(
    name,
    native_option,
):
    config = {"name": name, "seed": 1, "init": {native_option: 1}}
    message = (
        rf"Both fit\.sampler\.seed and fit\.sampler\.init\.{native_option}"
        r".*backend-neutral"
    )
    backend_class = {
        "nautilus": NautilusBackend,
        "pocomc": PocoMCBackend,
    }[name]

    with pytest.raises(ValueError, match=message):
        backend_class(problem=GaussianProblem(), config=config)

    with pytest.raises(ValueError, match=message):
        validate_sampler_config(config)


@pytest.mark.parametrize("mode", ["static", "dynamic"])
def test_dynesty_rstate_is_refused(mode):
    config = {
        "name": "dynesty",
        "mode": mode,
        "init": {"rstate": np.random.default_rng(1)},
    }
    message = r"fit\.sampler\.init\.rstate.*owned by fit\.sampler\.seed"

    with pytest.raises(ValueError, match=message):
        DynestyBackend(problem=GaussianProblem(), config=config)

    with pytest.raises(ValueError, match=message):
        validate_sampler_config(config)


def test_dynesty_fitter_refuses_rstate_beside_a_seed():
    with pytest.raises(ValueError, match="'rstate' is owned"):
        dynesty_module.DynestyFitter(problem=GaussianProblem()).run(
            init_kwargs={"rstate": np.random.default_rng(1)},
            seed=1,
        )


def test_fitter_refuses_a_native_seed_that_differs():
    from baymorph.fitting.nautilus import NautilusFitter

    with pytest.raises(ValueError, match="differs from the seed"):
        NautilusFitter(problem=GaussianProblem()).run(
            init_kwargs={"seed": 2},
            seed=1,
        )


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (True, TypeError),
        (1.0, TypeError),
        ("7", TypeError),
        (-1, ValueError),
        (2**32, ValueError),
    ],
    ids=["bool", "float", "string", "negative", "too-large"],
)
@pytest.mark.parametrize(
    ("name", "location"),
    [
        ("nautilus", "seed"),
        ("dynesty", "seed"),
        ("pocomc", "seed"),
        ("nautilus", "init.seed"),
        ("pocomc", "init.random_state"),
    ],
)
def test_invalid_seeds_are_refused(value, error, name, location):
    if location == "seed":
        config = {"name": name, "seed": value}
    else:
        config = {"name": name, "init": {location.split(".")[1]: value}}

    backend_class = {
        "nautilus": NautilusBackend,
        "dynesty": DynestyBackend,
        "pocomc": PocoMCBackend,
    }[name]
    message = rf"fit\.sampler\.{location} must"

    with pytest.raises(error, match=message):
        backend_class(problem=GaussianProblem(), config=config)

    with pytest.raises(error, match=message):
        validate_sampler_config(config)


def test_seed_bounds_are_inclusive_below_and_exclusive_above():
    assert validate_sampler_seed(0) == 0
    assert validate_sampler_seed(np.int64(2**32 - 1)) == 2**32 - 1
    assert type(validate_sampler_seed(np.int64(5))) is int
    assert resolve_configured_sampler_seed("nautilus", {}) is None


def test_resolved_configuration_keeps_a_configured_seed():
    resolved = resolve_config(
        {
            "object": {"name": "test"},
            "data": {"image_path": "image.fits"},
            "outputs": {"root": "outputs"},
            "fit": {"sampler": {"name": "dynesty", "seed": 9}},
        }
    )

    assert resolved["fit"]["sampler"]["seed"] == 9


def test_nautilus_records_a_resumed_checkpoint(
    fake_nautilus,
    drawn_seed,
    tmp_path,
):
    checkpoint = tmp_path / "checkpoint.hdf5"
    checkpoint.touch()

    resumed = NautilusBackend(
        problem=GaussianProblem(),
        config={"init": {"filepath": str(checkpoint)}, "execution": SERIAL},
    ).fit()
    restarted = NautilusBackend(
        problem=GaussianProblem(),
        config={
            "init": {"filepath": str(checkpoint), "resume": False},
            "execution": SERIAL,
        },
    ).fit()
    fresh = NautilusBackend(
        problem=GaussianProblem(),
        config={
            "init": {"filepath": str(tmp_path / "new.hdf5")},
            "execution": SERIAL,
        },
    ).fit()

    _assert_recorded(resumed, seed=drawn_seed, source="drawn", resumed=True)
    _assert_recorded(restarted, seed=drawn_seed, source="drawn")
    _assert_recorded(fresh, seed=drawn_seed, source="drawn")


def test_pocomc_records_a_resumed_state(fake_pocomc, drawn_seed, tmp_path):
    state = tmp_path / "pocomc_state.h5"
    state.touch()

    result = PocoMCBackend(
        problem=GaussianProblem(),
        config={
            "run": {"resume_state_path": str(state)},
            "execution": SERIAL,
        },
    ).fit()

    assert fake_pocomc["run"]["resume_state_path"] == str(state)
    _assert_recorded(result, seed=drawn_seed, source="drawn", resumed=True)


def _sign(directory, sampler_config):
    """Resolve an ``auto`` Nautilus checkpoint and read its signature."""
    resolved = prepare_signed_sampler_checkpoint(
        sampler_config,
        schemas=real_fit._CHECKPOINT_SCHEMAS,
        checkpoint_directory=directory,
        problem_signature=lambda: "sha256:problem",
    )
    signature_path = directory / "nautilus_checkpoint.hdf5.target.json"
    recorded = json.loads(signature_path.read_text())

    return resolved, recorded


def _auto_nautilus(**options):
    """Return a Nautilus sampler block with an ``auto`` checkpoint."""
    return {
        "name": "nautilus",
        **options,
        "execution": SERIAL,
        "init": {"filepath": "auto"},
        "run": {},
    }


def test_configured_seed_enters_the_checkpoint_signature(tmp_path):
    signatures = {}

    for label, options in (
        ("seed_11", {"seed": 11}),
        ("seed_12", {"seed": 12}),
        ("no_seed", {}),
    ):
        directory = tmp_path / label
        _, recorded = _sign(directory, _auto_nautilus(**options))
        signatures[label] = recorded["signature"]

        assert recorded["target"]["sampler"].get("seed") == options.get("seed")

    assert len(set(signatures.values())) == 3

    (tmp_path / "seed_11" / "nautilus_checkpoint.hdf5").touch()

    with pytest.raises(RuntimeError, match="does not match"):
        _sign(tmp_path / "seed_11", _auto_nautilus(seed=12))


def test_drawn_seed_stays_out_of_the_checkpoint_signature(
    fake_nautilus,
    monkeypatch,
    tmp_path,
):
    draws = iter([101, 202])
    monkeypatch.setattr(
        backends_module,
        "draw_sampler_seed",
        lambda: next(draws),
    )

    runtime, recorded = _sign(tmp_path, _auto_nautilus())
    checkpoint = tmp_path / "nautilus_checkpoint.hdf5"

    assert "seed" not in recorded["target"]["sampler"]
    assert runtime["init"]["filepath"] == str(checkpoint.resolve())

    first = NautilusBackend(problem=GaussianProblem(), config=runtime).fit()

    # An interrupted run left its checkpoint; the rerun draws another seed.
    checkpoint.touch()
    rerun, rerecorded = _sign(tmp_path, _auto_nautilus())
    second = NautilusBackend(problem=GaussianProblem(), config=rerun).fit()

    assert rerecorded == recorded
    assert fake_nautilus["init"]["filepath"] == str(checkpoint.resolve())
    _assert_recorded(first, seed=101, source="drawn")
    _assert_recorded(second, seed=202, source="drawn", resumed=True)


def _nautilus_run(seed):
    """Run a tiny Nautilus fit with one configured seed."""
    return NautilusBackend(
        problem=GaussianProblem(),
        config={
            "seed": seed,
            "execution": SERIAL,
            "init": {"n_live": 100},
            "run": {"n_eff": 200},
        },
    ).fit()


def _dynesty_run(seed):
    """Run a tiny static Dynesty fit with one configured seed."""
    return DynestyBackend(
        problem=GaussianProblem(),
        config={
            "seed": seed,
            "mode": "static",
            "execution": SERIAL,
            "init": {"nlive": 50},
            "run": {"dlogz": 0.5},
        },
    ).fit()


@pytest.mark.parametrize("run", [_nautilus_run, _dynesty_run])
def test_same_seed_reproduces_the_run_bit_for_bit(run):
    first = run(2024)
    second = run(2024)
    other = run(2025)

    assert np.array_equal(first.samples, second.samples)
    assert np.array_equal(first.weights, second.weights)
    assert first.logz == second.logz
    assert first.provenance["sampler"]["seed"] == 2024

    assert not (
        first.samples.shape == other.samples.shape
        and np.array_equal(first.samples, other.samples)
    )


@pytest.mark.parametrize("name", ["nautilus", "dynesty", "pocomc"])
def test_validation_seed_is_the_backend_neutral_seed(name):
    from baymorph.validation import with_validation_seed

    seeded = with_validation_seed(name, {"init": {}}, 7)

    assert seeded["seed"] == 7
    assert seeded["name"] == name
    assert seeded["init"] == {}

    unseeded = with_validation_seed(name, {}, None)

    assert "seed" not in unseeded


@pytest.mark.parametrize(
    ("name", "config"),
    [
        ("nautilus", {"seed": 1}),
        ("nautilus", {"init": {"seed": 1}}),
        ("dynesty", {"init": {"rstate": 1}}),
        ("pocomc", {"init": {"random_state": 1}}),
    ],
)
def test_validation_seed_refuses_a_seed_already_configured(name, config):
    from baymorph.validation import with_validation_seed

    with pytest.raises(ValueError, match="owned by the validation campaign"):
        with_validation_seed(name, config, 3)
