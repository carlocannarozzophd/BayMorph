"""The provisional domains of the boxy c0 and of the bar q_bar, under any PSF.

The isophotes of boxy_sersic are validated for c0 from -0.5 and the bar of
bulge_disk_bar for q_bar from 0.3; the defaults start there. A bench will set
the final values.
"""

from __future__ import annotations

import copy

import pytest

from baymorph.models import get_model
from baymorph.models.validated_domains import validated_domain
from baymorph.pipeline.config import DEFAULT_CONFIG, validate_fit_priors

GAUSSIAN_PSF = {"type": "gaussian", "gaussian": {"fwhm": 2.5}}


def _uniform(lower: float, upper: float) -> dict:
    return {"type": "uniform", "lower": lower, "upper": upper}


CASES = [
    ("boxy_sersic", "c0", (-0.5, 1.0), _uniform(-0.5, 1.0)),
    ("bulge_disk_bar", "q_bar", (0.3, None), _uniform(0.3, 0.7)),
]

FORMER_DEFAULTS = [
    ("boxy_sersic", "c0", _uniform(-1.0, 1.0)),
    ("bulge_disk_bar", "q_bar", _uniform(0.2, 0.7)),
]


def _config(model_name: str, psf: dict | None = None, **priors) -> dict:
    """Return a configuration with the default priors and declared fluxes."""
    model_priors = copy.deepcopy(DEFAULT_CONFIG["fit"]["priors"][model_name])

    for name in get_model(model_name).parameter_names:
        if name.startswith("flux"):
            model_priors[name] = {"type": "uniform", "lower": 1.0, "upper": 1.0e5}

    model_priors.update(priors)
    config = {"fit": {"models": [model_name], "priors": {model_name: model_priors}}}

    if psf is not None:
        config["psf"] = psf

    return config


@pytest.mark.parametrize(("model_name", "name", "bounds", "default"), CASES)
def test_the_domain_and_the_default_start_at_the_provisional_bound(
    model_name, name, bounds, default
):
    assert validated_domain(model_name)[name] == bounds
    assert DEFAULT_CONFIG["fit"]["priors"][model_name][name] == default

    validate_fit_priors(_config(model_name))
    validate_fit_priors(_config(model_name, GAUSSIAN_PSF))


@pytest.mark.parametrize(("model_name", "name", "former"), FORMER_DEFAULTS)
@pytest.mark.parametrize("psf", [None, GAUSSIAN_PSF])
def test_the_former_default_is_refused_under_any_psf(model_name, name, former, psf):
    with pytest.raises(
        ValueError, match=rf"fit\.priors\.{model_name}\.{name} spans .* is validated"
    ):
        validate_fit_priors(_config(model_name, psf, **{name: former}))
