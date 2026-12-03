"""Three refusals that waited for the fit are made when the configuration is read.

- ``fit.comparison.metric`` other than ``bayes_factor`` was refused only after
  every model had been fitted, and only when the comparison was enabled.
- An unknown entry of ``fit.likelihood``, or of its ``factorization``, was
  refused only when the fit built the likelihood, after the preparation.
- An unknown entry of ``fit.sampler`` beside ``init`` and ``run`` was refused
  only when a fit of the evidence mode built its sampler.

Each is now refused by configuration validation, before any work and in
either inference mode. The refusals that the fit makes with their own reasons
keep their messages.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from baymorph import BayMorphRunner
from baymorph.pipeline.config import resolve_config, validate_config
from baymorph.pipeline.likelihood_state import prepare_real_fit_likelihood_state

ACCEPTED_LIKELIHOOD = (
    "['effective_gain', 'factorization', 'include_normalization', 'type']"
)
ACCEPTED_FACTORIZATION = "['max_neighbors', 'min_conditional_variance', 'type']"


def _config(root: Path, **fit) -> dict:
    return {
        "object": {"name": "target"},
        "data": {"image_path": "image.fits"},
        "outputs": {"root": str(root)},
        "fit": fit,
    }


def _refused_before_any_work(config: dict, root: Path, error, match: str) -> None:
    """Refused by resolve_config and by the runner, with nothing written."""
    with pytest.raises(error, match=match):
        resolve_config(deepcopy(config))

    with pytest.raises(error, match=match):
        BayMorphRunner(deepcopy(config), verbose=False)

    assert not root.exists()


def _image_products() -> SimpleNamespace:
    shape = (3, 4)

    return SimpleNamespace(
        prepared_data=np.zeros(shape),
        noise=np.full(shape, 2.0),
        fitting_mask=np.zeros(shape, dtype=bool),
    )


# --- fit.comparison.metric ----------------------------------------------------


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("metric", ["aic", "Bayes_Factor", 1, None])
def test_another_comparison_metric_is_refused_enabled_or_not(
    tmp_path: Path, enabled, metric
):
    root = tmp_path / "runs"
    config = _config(
        root,
        models=["single_sersic", "double_sersic"],
        comparison={"enabled": enabled, "metric": metric},
    )

    _refused_before_any_work(
        config,
        root,
        ValueError,
        rf"Unsupported model-comparison metric {metric!r} in fit\.comparison\.metric",
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_the_bayes_factor_is_accepted(tmp_path: Path, enabled):
    config = _config(
        tmp_path / "runs",
        models=["single_sersic", "double_sersic"],
        comparison={"enabled": enabled, "metric": "bayes_factor"},
    )

    assert resolve_config(config)["fit"]["comparison"]["metric"] == "bayes_factor"


# --- fit.likelihood -----------------------------------------------------------


def test_an_unknown_entry_of_the_likelihood_is_refused(tmp_path: Path):
    root = tmp_path / "runs"
    config = _config(root, likelihood={"include_normalisation": True})

    with pytest.raises(ValueError) as error:
        resolve_config(config)

    message = str(error.value)

    assert "section 'fit.likelihood': ['include_normalisation']." in message
    assert f"Available entries: {ACCEPTED_LIKELIHOOD}." in message

    _refused_before_any_work(config, root, ValueError, "include_normalisation")


def test_an_unknown_entry_of_the_factorization_is_refused(tmp_path: Path):
    root = tmp_path / "runs"
    config = _config(
        root,
        likelihood={"factorization": {"type": "nearest_neighbor", "neighbors": 24}},
    )

    with pytest.raises(ValueError) as error:
        resolve_config(config)

    message = str(error.value)

    assert "section 'fit.likelihood.factorization': ['neighbors']." in message
    assert f"Available entries: {ACCEPTED_FACTORIZATION}." in message

    _refused_before_any_work(config, root, ValueError, "factorization")


def test_the_logdet_fingerprint_is_an_unknown_entry(tmp_path: Path):
    """The factory dropped it without a word; a configuration may not set it."""
    root = tmp_path / "runs"
    config = _config(root, likelihood={"correlation_logdet_fingerprint": "abc"})

    _refused_before_any_work(
        config, root, ValueError, r"\['correlation_logdet_fingerprint'\]"
    )


@pytest.mark.parametrize("likelihood", [[], 3, True])
def test_a_likelihood_that_is_neither_a_mapping_nor_a_type_is_refused(
    tmp_path: Path, likelihood
):
    root = tmp_path / "runs"

    _refused_before_any_work(
        _config(root, likelihood=likelihood),
        root,
        TypeError,
        "fit.likelihood must be a mapping, or a string that names the likelihood",
    )


def test_every_accepted_entry_and_a_string_type_resolve(tmp_path: Path):
    full = {
        "type": "correlated_gaussian",
        "include_normalization": True,
        "factorization": {
            "type": "nearest_neighbor",
            "max_neighbors": 24,
            "min_conditional_variance": 1.0e-12,
        },
        "effective_gain": {"source": "absent"},
    }

    resolved = resolve_config(_config(tmp_path / "runs", likelihood=full))

    assert resolved["fit"]["likelihood"] == full

    named = resolve_config(_config(tmp_path / "runs", likelihood="correlated_gaussian"))

    assert named["fit"]["likelihood"]["type"] == "correlated_gaussian"


@pytest.mark.parametrize(
    ("likelihood", "message"),
    [
        ({"noise": 9.0}, "prepared-noise product is authoritative"),
        ({"correlation_logdet": 1.0}, "configuration-supplied correlation_logdet"),
        ({"calibration": {"max_lag": 20}}, "calibration is no longer accepted"),
        (
            {"type": "cash", "effective_gain": {"source": "absent"}},
            "effective_gain belongs to the correlated",
        ),
        (
            {"type": "cash", "include_data_term": True},
            "rejected for every fit run from a configuration",
        ),
    ],
    ids=["noise", "correlation_logdet", "calibration", "gain-cash", "cash-option"],
)
def test_the_refusals_of_the_fit_keep_their_messages(
    tmp_path: Path, likelihood, message
):
    """Validation leaves these to the fit, which refuses them with its reason."""
    resolved = resolve_config(_config(tmp_path / "runs", likelihood=likelihood))

    with pytest.raises(ValueError, match=message):
        prepare_real_fit_likelihood_state(resolved, _image_products())


# --- fit.sampler --------------------------------------------------------------


@pytest.mark.parametrize("mode", ["evidence", "fast"])
@pytest.mark.parametrize("name", ["nautilus", "dynesty", "pocomc"])
def test_an_unknown_entry_of_the_sampler_is_refused_in_either_mode(
    tmp_path: Path, mode, name
):
    root = tmp_path / "runs"
    config = _config(root, mode=mode, sampler={"name": name, "n_live": 100})

    _refused_before_any_work(
        config,
        root,
        ValueError,
        r"section 'fit\.sampler': \['n_live'\]\. Available entries: \[",
    )


def test_the_sampler_envelope_is_accepted(tmp_path: Path):
    envelope = {
        "name": "dynesty",
        "mode": "dynamic",
        "seed": 7,
        "execution": {"processes": 1},
        "init": {"nlive": 50},
        "run": {"dlogz": 0.5},
    }

    resolved = resolve_config(_config(tmp_path / "runs", sampler=envelope))

    assert resolved["fit"]["sampler"]["mode"] == "dynamic"
    assert resolved["fit"]["sampler"]["seed"] == 7

    for name in ("nautilus", "pocomc"):
        resolve_config(
            _config(
                tmp_path / "runs",
                sampler={"name": name, "seed": 7, "execution": {}, "init": {}},
            )
        )


@pytest.mark.parametrize("name", ["nautilus", "pocomc"])
def test_a_mode_outside_dynesty_keeps_its_message(tmp_path: Path, name):
    config = _config(tmp_path / "runs", sampler={"name": name, "mode": "static"})

    with pytest.raises(ValueError, match="does not define a BayMorph mode"):
        resolve_config(config)


# --- a valid full configuration -----------------------------------------------


def test_a_valid_full_configuration_still_resolves(tmp_path: Path):
    config = {
        "object": {"name": "target"},
        "data": {
            "image_path": "image.fits",
            "target_position": {"x": 50.0, "y": 60.0},
            "cutout": {"mode": "fixed", "size": 101},
        },
        "outputs": {"root": str(tmp_path / "runs"), "overwrite": False},
        "preparation": {"detection": {"n_sigma": 3.0, "n_levels": 32, "n_pixels": 20}},
        "psf": {"type": "gaussian", "gaussian": {"fwhm": 2.5}},
        "fit": {
            "models": ["single_sersic", "double_sersic"],
            "mode": "evidence",
            "likelihood": {
                "type": "correlated_gaussian",
                "include_normalization": True,
                "factorization": {"type": "nearest_neighbor", "max_neighbors": 24},
                "effective_gain": {"source": "absent"},
            },
            "sampler": {
                "name": "nautilus",
                "seed": 3,
                "execution": {"processes": 1},
                "init": {"n_live": 100},
                "run": {"n_eff": 200},
            },
            "comparison": {"enabled": True, "metric": "bayes_factor"},
            "background": {"model": "constant"},
        },
        "diagnostics": {"format": "png"},
    }

    resolved = resolve_config(config)

    validate_config(resolved)
    assert resolve_config(resolved) == resolved
