"""The validation seed of the fast backend is its own ``seed`` entry.

``with_validation_seed`` knew only the seeds of Nautilus, Dynesty and pocoMC.
For the fast backend it set no seed, let a seed already in the configuration
through, against the rule that the campaign owns the seed, and always added
an ``init`` section, which the fast backend refuses, so no seeded fast run
could be built. It now writes the validation seed to ``seed``, the entry the
fast backend reads (``fit.fast.seed``), refuses one already configured, and
adds no ``init`` section.
"""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.fitting.fast import FAST_DEFAULTS, resolve_fast_settings
from baymorph.fitting.parameters import Parameter, ParameterSet
from baymorph.fitting.sampler_factory import make_sampler
from baymorph.validation import with_validation_seed
from baymorph.validation.reference import CallableInferenceProblem

CONFIG = {"name": "fast", "execution": {"processes": 1, "progress": False}}


def _log_likelihood(values: np.ndarray) -> float:
    return -0.5 * float(values[0] ** 2)


def test_the_validation_seed_is_the_fast_seed() -> None:
    seeded = with_validation_seed("fast", CONFIG, 7)

    assert seeded["seed"] == 7
    assert "init" not in seeded
    assert resolve_fast_settings(seeded).seed == 7

    unseeded = with_validation_seed("fast", CONFIG, None)

    assert "seed" not in unseeded
    assert resolve_fast_settings(unseeded).seed == FAST_DEFAULTS["seed"]


def test_a_fast_seed_already_configured_is_refused() -> None:
    with pytest.raises(ValueError, match="owned by the validation campaign"):
        with_validation_seed("fast", {**CONFIG, "seed": 7}, 3)


def test_each_validation_seed_runs_its_own_fast_draws() -> None:
    problem = CallableInferenceProblem(
        parameters=ParameterSet([Parameter("x", -2.0, 2.0)]),
        log_likelihood=_log_likelihood,
    )

    def draws(seed: int) -> np.ndarray:
        backend = make_sampler(
            with_validation_seed("fast", CONFIG, seed), problem=problem
        )

        assert backend.config["seed"] == seed

        return backend.fit().samples

    first = draws(1)

    assert np.array_equal(first, draws(1))
    assert not np.array_equal(first, draws(2))
