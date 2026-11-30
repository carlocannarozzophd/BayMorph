"""Configuration refuses priors under names that the model does not read."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits

from baymorph.cli import main
from baymorph.models import get_model
from baymorph.observation.background import background_parameter_names
from baymorph.pipeline.config import (
    DEFAULT_CONFIG,
    load_config,
    load_resolved_config,
    resolve_config,
    validate_fit_priors,
    validate_prior_names,
)
from baymorph.pipeline.config_maker import make_config_from_fits
from baymorph.pipeline.prior_config import shared_prior_names, unknown_prior_names

FLUX_PRIOR = {"type": "uniform", "lower": 1.0, "upper": 1.0e5}

NARROW_PRIOR = {"type": "uniform", "lower": 1.0, "upper": 2.0}

PACKAGED_CONFIGS = (
    Path(__file__).resolve().parents[1] / "configs" / "simulated_galaxy.yaml",
    Path(__file__).resolve().parents[1]
    / "baymorph"
    / "resources"
    / "configs"
    / "simulated_galaxy.yaml",
)

LEVEL_PRIOR = {"type": "uniform", "lower": -0.01, "upper": 0.01}

GRADIENT_PRIOR = {"type": "uniform", "lower": -0.05, "upper": 0.05}

DEFAULT_BACKGROUND_PRIORS = DEFAULT_CONFIG["fit"]["background"]["priors"]


def _config(model_name: str, **declared: dict) -> dict:
    """Return a configuration with the default priors, fluxes and declared priors."""
    priors = copy.deepcopy(DEFAULT_CONFIG["fit"]["priors"][model_name])

    for parameter_name in get_model(model_name).parameter_names:
        if parameter_name.startswith("flux"):
            priors[parameter_name] = dict(FLUX_PRIOR)

    priors.update(copy.deepcopy(declared))

    return {"fit": {"models": [model_name], "priors": {model_name: priors}}}


def _refusal(config: dict) -> str:
    """Return the message of the error that refuses the configuration."""
    with pytest.raises(ValueError) as error:
        validate_fit_priors(config)

    return str(error.value)


def _packaged_config(background: dict | None = None) -> dict:
    """Return the packaged configuration, its fit.background replaced or removed."""
    config = copy.deepcopy(load_config(PACKAGED_CONFIGS[0]))
    del config["fit"]["background"]

    if background is not None:
        config["fit"]["background"] = copy.deepcopy(background)

    return config


def _background_refusal(background: dict) -> str:
    """Return the message of the error that refuses a declared fit.background."""
    return _refusal(resolve_config(_packaged_config(background)))


@pytest.mark.parametrize(
    ("model_name", "name"),
    [
        ("single_sersic", "sersic_index"),
        ("double_sersic", "n"),
        ("double_sersic", "re"),
        ("bulge_disk", "re_bulg"),
        ("bulge_disk", "n_disk"),
    ],
)
def test_unknown_prior_name_is_refused_with_the_parameters(model_name, name):
    message = _refusal(_config(model_name, **{name: dict(NARROW_PRIOR)}))

    assert f"fit.priors.{model_name}.{name} would have no effect" in message
    assert ", ".join(get_model(model_name).parameter_names) in message


def test_several_unknown_names_are_refused_in_one_error():
    message = _refusal(
        _config(
            "single_sersic",
            sersic_index=dict(NARROW_PRIOR),
            re_e=dict(NARROW_PRIOR),
        )
    )

    assert (
        "fit.priors.single_sersic.re_e and fit.priors.single_sersic.sersic_index"
        in message
    )
    assert "no parameters re_e and sersic_index" in message


def test_message_offers_a_shared_prior_only_where_it_applies():
    double = _refusal(_config("double_sersic", n=dict(NARROW_PRIOR)))
    bulge = _refusal(_config("bulge_disk", re=dict(NARROW_PRIOR)))

    assert "a prior under q or theta applies to both of its components" in double
    assert "applies to both" not in bulge


def test_shared_priors_of_double_sersic_are_still_accepted():
    validate_fit_priors(
        _config(
            "double_sersic",
            q={"type": "uniform", "lower": 0.5, "upper": 1.0},
            theta={"type": "uniform", "lower": -0.5, "upper": 0.5},
        )
    )


@pytest.mark.parametrize("model_name", sorted(DEFAULT_CONFIG["fit"]["priors"]))
def test_default_priors_use_only_names_that_the_model_reads(model_name):
    parameter_names = get_model(model_name).parameter_names

    assert unknown_prior_names(
        parameter_names, DEFAULT_CONFIG["fit"]["priors"][model_name]
    ) == ()

    validate_prior_names(model_name, DEFAULT_CONFIG["fit"]["priors"][model_name])


def test_shared_names_serve_only_component_models():
    assert shared_prior_names(get_model("single_sersic").parameter_names) == ()
    assert shared_prior_names(get_model("double_sersic").parameter_names) == (
        "q",
        "theta",
    )


def test_config_maker_refuses_an_unknown_prior_name(tmp_path):
    path = tmp_path / "galaxy.fits"
    output_path = tmp_path / "galaxy.yaml"

    fits.writeto(path, np.zeros((21, 21), dtype=float))

    with pytest.raises(ValueError, match="single_sersic.sersic_index"):
        make_config_from_fits(
            path,
            target_position=(10.0, 10.0),
            model_priors={
                "flux": dict(FLUX_PRIOR),
                "sersic_index": dict(NARROW_PRIOR),
            },
            output_path=output_path,
        )

    assert not output_path.exists()


def test_config_command_refuses_an_unknown_prior_name(tmp_path, monkeypatch, capsys):
    fits_path = tmp_path / "galaxy.fits"
    output_path = tmp_path / "galaxy.yaml"

    fits.writeto(fits_path, np.zeros((21, 21), dtype=float))

    monkeypatch.setattr(
        "sys.argv",
        [
            "baymorph",
            "config",
            str(fits_path),
            "--target-center",
            "--uniform-prior",
            "flux",
            "1",
            "1000",
            "--uniform-prior",
            "sersic_index",
            "1",
            "2",
            "--output",
            str(output_path),
        ],
    )

    assert main() == 1
    assert "fit.priors.single_sersic.sersic_index" in capsys.readouterr().err
    assert not output_path.exists()


def test_misspelt_background_level_is_refused_with_the_parameters():
    message = _background_refusal(
        {"model": "constant", "priors": {"level": dict(LEVEL_PRIOR)}}
    )
    names = ", ".join(background_parameter_names("constant"))

    assert "fit.background.priors.level would have no effect" in message
    assert "the 'constant' background model has no parameter level." in message
    assert f"Its parameters are {names}." in message


def test_unknown_background_prior_is_refused_with_the_plane_parameters():
    message = _background_refusal(
        {"model": "plane", "priors": {"background_gradient_z": dict(GRADIENT_PRIOR)}}
    )

    assert (
        "fit.background.priors.background_gradient_z would have no effect" in message
    )
    assert ", ".join(background_parameter_names("plane")) in message


def test_sky_background_prior_is_refused_with_the_level_parameter():
    message = _background_refusal(
        {"model": "constant", "priors": {"sky": dict(LEVEL_PRIOR)}}
    )

    assert "fit.background.priors.sky would have no effect" in message
    assert "The residual background level is background_level." in message


@pytest.mark.parametrize(
    "background",
    [
        {"model": "constant", "priors": {"background_gradient_x": GRADIENT_PRIOR}},
        {"priors": {"background_gradient_x": GRADIENT_PRIOR}},
    ],
    ids=["constant", "default_model"],
)
def test_gradient_prior_with_the_constant_model_is_refused(background):
    message = _background_refusal(background)

    assert (
        "fit.background.priors.background_gradient_x would have no effect" in message
    )
    assert "has no parameter background_gradient_x." in message
    assert "Set fit.background.model to 'plane' to fit a gradient." in message


def test_unknown_and_gradient_background_priors_are_refused_in_one_error():
    message = _background_refusal(
        {
            "model": "constant",
            "priors": {
                "sky": dict(LEVEL_PRIOR),
                "level": dict(LEVEL_PRIOR),
                "background_gradient_y": dict(GRADIENT_PRIOR),
                "background_gradient_x": dict(GRADIENT_PRIOR),
            },
        }
    )

    assert (
        "fit.background.priors.level and fit.background.priors.sky would have no "
        "effect: the 'constant' background model has no parameters level and sky."
    ) in message
    assert (
        "fit.background.priors.background_gradient_x and "
        "fit.background.priors.background_gradient_y would have no effect"
    ) in message
    assert "Set fit.background.model to 'plane' to fit a gradient." in message


def test_unknown_background_entry_is_refused():
    config = _packaged_config(
        {"model": "constant", "prior": {"background_level": dict(LEVEL_PRIOR)}}
    )

    with pytest.raises(ValueError) as error:
        resolve_config(config)

    assert str(error.value) == (
        "Unsupported configuration entries in section 'fit.background': "
        "['prior']. Available entries: ['model', 'priors']."
    )


@pytest.mark.parametrize(
    ("background", "expected"),
    [
        ("constant", "fit.background must be a mapping."),
        (None, "fit.background must be a mapping."),
        (
            {"model": "constant", "priors": None},
            "fit.background.priors must be a mapping.",
        ),
        (
            {"priors": ["background_level"]},
            "fit.background.priors must be a mapping.",
        ),
    ],
    ids=["background_string", "background_null", "priors_null", "priors_list"],
)
def test_background_that_is_not_a_mapping_is_refused(background, expected):
    config = _packaged_config()
    config["fit"]["background"] = copy.deepcopy(background)

    with pytest.raises(TypeError) as error:
        resolve_config(config)

    assert str(error.value) == expected

    # A partial configuration skips validate_config and is refused all the same.
    with pytest.raises(TypeError) as error:
        validate_fit_priors({"fit": {"models": [], "background": background}})

    assert str(error.value) == expected


def test_background_parameter_without_a_prior_is_refused():
    # Only a partial configuration lacks a background prior: resolution
    # completes the priors of every background parameter from the defaults.
    config = {
        "fit": {
            "models": [],
            "background": {
                "model": "plane",
                "priors": {"background_level": dict(LEVEL_PRIOR)},
            },
        }
    }

    assert _refusal(config) == (
        "Missing prior configuration for the background model 'plane': "
        "background_gradient_x, background_gradient_y."
    )


@pytest.mark.parametrize(
    "background",
    [
        None,
        {"model": "constant", "priors": {"background_level": LEVEL_PRIOR}},
        {
            "model": "plane",
            "priors": {
                "background_level": LEVEL_PRIOR,
                "background_gradient_x": GRADIENT_PRIOR,
                "background_gradient_y": GRADIENT_PRIOR,
            },
        },
        {"model": "plane", "priors": {"background_level": LEVEL_PRIOR}},
        {
            "model": "constant",
            "priors": {
                name: DEFAULT_BACKGROUND_PRIORS[name]
                for name in ("background_gradient_x", "background_gradient_y")
            },
        },
        {
            "model": " Plane ",
            "priors": {
                "background_gradient_x": GRADIENT_PRIOR,
                "background_gradient_y": GRADIENT_PRIOR,
            },
        },
    ],
    ids=[
        "defaults",
        "constant_level",
        "plane_all",
        "plane_level",
        "constant_default_gradients",
        "padded_plane",
    ],
)
def test_background_priors_that_the_model_reads_are_accepted(background, tmp_path):
    config = _packaged_config(background)
    resolved = resolve_config(config)

    validate_fit_priors(resolved)

    # Every resolved configuration carries the default gradient priors, and it
    # is resolved again before the fit, or saved and reloaded by a later run.
    validate_fit_priors(resolve_config(resolve_config(config)))

    path = tmp_path / "config_resolved.yaml"
    path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    validate_fit_priors(load_resolved_config(path))


@pytest.mark.parametrize("path", PACKAGED_CONFIGS, ids=["configs", "resources"])
def test_packaged_configurations_pass_the_background_checks(path):
    validate_fit_priors(load_resolved_config(path))
