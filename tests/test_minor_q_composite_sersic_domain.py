"""The Sersic bulge and disc of the composite families keep the AD-046 domain."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

import baymorph
from baymorph.models import get_model
from baymorph.models.validated_domains import validated_domain
from baymorph.pipeline.config import (
    DEFAULT_CONFIG,
    load_config,
    resolve_config,
    validate_config,
    validate_fit_priors,
)

COMPOSITE = (
    "bulge_broken_disk",
    "bulge_disk_bar",
    "bulge_disk_ring",
    "bulge_disk_spiral",
)


def _config(model_name: str) -> dict:
    priors = copy.deepcopy(DEFAULT_CONFIG["fit"]["priors"][model_name])

    for parameter_name in get_model(model_name).parameter_names:
        if parameter_name.startswith("flux"):
            priors[parameter_name] = {"type": "uniform", "lower": 1.0, "upper": 1.0e5}

    return {"fit": {"models": [model_name], "priors": {model_name: priors}}}


@pytest.mark.parametrize("model_name", COMPOSITE)
def test_every_sersic_component_is_tabulated(model_name: str) -> None:
    domain = validated_domain(model_name)
    parameters = get_model(model_name).parameter_names

    assert domain["re_bulge"][0] >= 1.0
    assert domain["n_bulge"][1] == 6.0

    if "re_disk" in parameters:
        assert domain["re_disk"][0] >= 1.0


@pytest.mark.parametrize("model_name", COMPOSITE)
@pytest.mark.parametrize(
    "parameter_name, bounds",
    [("n_bulge", (1.5, 12.0)), ("re_bulge", (0.05, 30.0))],
)
def test_a_bulge_prior_beyond_the_domain_is_rejected(
    model_name: str, parameter_name: str, bounds: tuple[float, float]
) -> None:
    config = _config(model_name)
    config["fit"]["priors"][model_name][parameter_name] = {
        "type": "uniform",
        "lower": bounds[0],
        "upper": bounds[1],
    }

    with pytest.raises(ValueError, match="is validated"):
        validate_fit_priors(config)


@pytest.mark.parametrize("model_name", ("bulge_disk_bar", "bulge_disk_ring"))
def test_a_disc_radius_below_one_pixel_is_rejected(model_name: str) -> None:
    config = _config(model_name)
    config["fit"]["priors"][model_name]["re_disk"] = {
        "type": "uniform",
        "lower": 0.5,
        "upper": 120.0,
    }

    with pytest.raises(ValueError, match="is validated"):
        validate_fit_priors(config)


@pytest.mark.parametrize("model_name", sorted(DEFAULT_CONFIG["fit"]["priors"]))
def test_the_default_priors_still_validate(model_name: str) -> None:
    validate_fit_priors(_config(model_name))


def test_the_packaged_configuration_still_validates() -> None:
    packaged = Path(baymorph.__file__).parent / "resources" / "configs"
    paths = sorted(packaged.glob("*.yaml"))

    assert paths

    for path in paths:
        validate_config(resolve_config(load_config(path)))
