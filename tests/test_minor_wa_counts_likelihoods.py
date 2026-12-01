"""Likelihoods of images in counts are refused for fits run from a configuration.

The prepared image of a fit is the science cutout minus a constant background,
in the units of the image, so the Cash and Poisson-Gaussian likelihoods, which
model detector counts, are refused before any product is written. The Cash
likelihood of non-integer data is not a normalized density, so it is never
recorded as completely normalized.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from baymorph.pipeline.likelihood_state import (
    _normalization_metadata,
    prepare_real_fit_likelihood_state,
)

COUNTS_LIKELIHOODS = [
    {"type": "cash"},
    {"type": "cash", "include_data_term": True},
    {"type": "cash", "include_data_term": True, "require_integer_data": False},
    {"type": "poisson"},
    {"type": "poisson_gaussian"},
    {"type": "Poisson-Gaussian", "read_noise": 3.0},
]

REFUSAL = "rejected for every fit run from a configuration"


def _image_products():
    shape = (3, 4)

    return SimpleNamespace(
        prepared_data=np.zeros(shape),
        noise=np.full(shape, 2.0),
        fitting_mask=np.zeros(shape, dtype=bool),
        cutout_bounds={"xmin": 0, "xmax": 4, "ymin": 0, "ymax": 3},
    )


@pytest.mark.parametrize("likelihood", COUNTS_LIKELIHOODS)
def test_likelihood_state_refuses_a_likelihood_in_counts(likelihood):
    with pytest.raises(ValueError, match=REFUSAL) as error:
        prepare_real_fit_likelihood_state(
            {"fit": {"likelihood": dict(likelihood)}},
            _image_products(),
        )

    message = str(error.value)

    assert "detector counts" in message
    assert "'correlated_gaussian'" in message


@pytest.mark.parametrize(
    "likelihood",
    [{"type": "cash", "include_data_term": True}, {"type": "poisson_gaussian"}],
)
def test_single_fit_refuses_a_likelihood_in_counts_before_outputs(
    monkeypatch, likelihood
):
    from baymorph.pipeline import real_fit

    resolved = {
        "data": {"image_path": "missing.fits"},
        "fit": {"likelihood": dict(likelihood), "sampler": {"name": "nautilus"}},
    }
    created = []

    monkeypatch.setattr(real_fit, "resolve_config", lambda config: resolved)
    monkeypatch.setattr(real_fit, "validate_fit_priors", lambda config: None)
    monkeypatch.setattr(
        real_fit, "load_image_preparation_products", lambda config: _image_products()
    )
    monkeypatch.setattr(real_fit, "_load_psf_from_config", lambda config: object())
    monkeypatch.setattr(
        "baymorph.pipeline.real_fit.Observation.from_fits",
        lambda path, hdu=None: None,
    )
    monkeypatch.setattr(
        real_fit,
        "_target_reference_coordinates",
        lambda **kwargs: {"target_x": 1.0, "target_y": 1.0},
    )
    monkeypatch.setattr(real_fit, "make_output_tree", created.append)

    with pytest.raises(ValueError, match=REFUSAL):
        real_fit.run_real_fit_from_config({})

    assert created == []


@pytest.mark.parametrize(
    "likelihood",
    [{"type": "cash", "include_data_term": True}, {"type": "poisson_gaussian"}],
)
def test_joint_fit_refuses_a_likelihood_in_counts_before_its_problem(
    monkeypatch, likelihood
):
    from baymorph.pipeline import multi_observation_fit

    raw_config = {
        "fit": {"models": ["single_sersic"], "likelihood": dict(likelihood)},
    }
    built = []

    monkeypatch.setattr(
        multi_observation_fit,
        "resolve_multi_observation_config",
        lambda config, base_dir: ({"g": {"fit": {}}}, None),
    )
    monkeypatch.setattr(
        multi_observation_fit,
        "multi_observation_parameter_frame",
        lambda config: "sky",
    )
    monkeypatch.setattr(
        multi_observation_fit,
        "load_image_preparation_products",
        lambda config: _image_products(),
    )
    monkeypatch.setattr(
        multi_observation_fit, "_load_psf_from_config", lambda config: object()
    )
    monkeypatch.setattr(
        multi_observation_fit,
        "make_likelihood",
        lambda *args, **kwargs: built.append("likelihood"),
    )

    with pytest.raises(ValueError, match=REFUSAL):
        multi_observation_fit._build_multi_observation_context(
            raw_config, base_dir="."
        )

    assert built == []


@pytest.mark.parametrize(
    ("options", "complete"),
    [
        ({}, False),
        ({"include_data_term": True}, True),
        ({"include_data_term": True, "require_integer_data": True}, True),
        ({"include_data_term": True, "require_integer_data": False}, False),
        ({"include_data_term": False, "require_integer_data": False}, False),
    ],
)
def test_cash_is_complete_only_with_its_data_term_on_integer_data(
    options, complete
):
    metadata = _normalization_metadata("cash", options)

    assert metadata["normalization_complete"] is complete
    assert metadata["evidence_scope"] == ("absolute" if complete else "posterior_only")


def test_cash_on_non_integer_data_states_why_it_is_incomplete():
    metadata = _normalization_metadata(
        "cash", {"include_data_term": True, "require_integer_data": False}
    )

    assert "non-integer data" in metadata["normalization_reason"]
