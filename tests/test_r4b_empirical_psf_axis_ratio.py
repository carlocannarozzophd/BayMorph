"""Under an empirical or a Gaussian PSF every Sérsic-type axis ratio is >= 0.25.

The bound holds under ``psf.type: empirical``, the default, and under
``psf.type: gaussian``, which is rendered through its exact effective PSF by
the same rendering. It holds for a single fit, and for the shared and
independent priors of a joint fit. A boxy prior whose q starts below 0.3
also needs c0 from 0, under any PSF.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from baymorph.models import get_model
from baymorph.models.validated_domains import (
    EMPIRICAL_PSF_MINIMUM_AXIS_RATIO,
    SERSIC_AXIS_RATIOS,
    psf_validated_domain,
    validated_domain,
)
from baymorph.pipeline.config import DEFAULT_CONFIG, validate_fit_priors
from baymorph.pipeline.multi_observation_config import (
    resolve_multi_observation_config,
)

AXIS_RATIOS = [
    (model_name, name)
    for model_name, names in SERSIC_AXIS_RATIOS.items()
    for name in names
]

# The disc of bulge_disk_spiral keeps its narrower bound of 0.4.
PSF_BOUND_AXIS_RATIOS = [
    (model_name, name)
    for model_name, name in AXIS_RATIOS
    if (validated_domain(model_name).get(name, (None, None))[0] or 0.0)
    < EMPIRICAL_PSF_MINIMUM_AXIS_RATIO
]

GAUSSIAN_PSF = {"type": "gaussian", "gaussian": {"fwhm": 2.5}}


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


def _thin(lower: float = 0.1) -> dict:
    return {"type": "uniform", "lower": lower, "upper": 1.0}


def _round_corners(model_name: str) -> dict:
    """c0 from 0 for a thin boxy_sersic, as its (q, c0) table needs."""
    if model_name == "boxy_sersic":
        return {"c0": {"type": "uniform", "lower": 0.0, "upper": 1.0}}

    return {}


def test_every_sersic_axis_ratio_of_every_model_is_bounded():
    assert EMPIRICAL_PSF_MINIMUM_AXIS_RATIO == 0.25
    assert set(SERSIC_AXIS_RATIOS) == set(DEFAULT_CONFIG["fit"]["priors"])

    for model_name, name in AXIS_RATIOS:
        assert name in get_model(model_name).parameter_names
        assert psf_validated_domain(model_name, "empirical")[name] == (0.25, None)
        assert psf_validated_domain(model_name, " Empirical ")[name] == (0.25, None)
        assert psf_validated_domain(model_name, "gaussian")[name] == (0.25, None)
        assert psf_validated_domain(model_name, "moffat") == {}


@pytest.mark.parametrize(("model_name", "name"), AXIS_RATIOS)
@pytest.mark.parametrize("psf", [None, {"type": "empirical"}])
def test_a_thin_component_is_refused_under_an_empirical_psf(model_name, name, psf):
    config = _config(model_name, psf, **{name: _thin()})

    if (model_name, name) not in PSF_BOUND_AXIS_RATIOS:
        match = "spans"
    else:
        match = (
            rf"fit\.priors\.{model_name}\.{name} spans \[0\.1, 1\], beyond "
            r"\[0\.25, inf\], .* validated under psf\.type 'empirical': a "
            "thinner component along the rows of pixels"
        )

    with pytest.raises(ValueError, match=match):
        validate_fit_priors(config)


@pytest.mark.parametrize(("model_name", "name"), PSF_BOUND_AXIS_RATIOS)
def test_a_thin_component_is_refused_under_a_gaussian_psf(model_name, name):
    priors = {name: _thin(), **_round_corners(model_name)}

    with pytest.raises(
        ValueError, match=r"beyond \[0\.25, inf\], .* psf\.type 'gaussian'"
    ):
        validate_fit_priors(_config(model_name, GAUSSIAN_PSF, **priors))


@pytest.mark.parametrize(("model_name", "name"), PSF_BOUND_AXIS_RATIOS)
def test_the_bound_itself_is_accepted(model_name, name):
    priors = {name: _thin(0.25), **_round_corners(model_name)}

    validate_fit_priors(_config(model_name, **priors))


@pytest.mark.parametrize(("model_name", "name"), PSF_BOUND_AXIS_RATIOS)
def test_the_former_provisional_bound_is_refused(model_name, name):
    priors = {name: _thin(0.2), **_round_corners(model_name)}

    with pytest.raises(ValueError, match=r"beyond \[0\.25, inf\]"):
        validate_fit_priors(_config(model_name, **priors))


def test_a_beta_prior_on_zero_to_one_is_refused_under_either_psf():
    beta = {"type": "beta", "alpha": 2.0, "beta": 2.0}

    with pytest.raises(ValueError, match=r"fit\.priors\.single_sersic\.q spans"):
        validate_fit_priors(_config("single_sersic", q=beta))

    with pytest.raises(ValueError, match=r"fit\.priors\.single_sersic\.q spans"):
        validate_fit_priors(_config("single_sersic", GAUSSIAN_PSF, q=beta))


def test_a_shared_axis_ratio_is_named_as_declared():
    """The shared q of double_sersic serves q_bulge and q_disk."""
    with pytest.raises(ValueError, match=r"fit\.priors\.double_sersic\.q spans"):
        validate_fit_priors(_config("double_sersic", q=_thin()))


def _write_child(directory: Path, name: str, psf: dict | None) -> None:
    child = {
        "object": {"name": f"target_{name}"},
        "data": {"image_path": f"data/{name}.fits"},
        "outputs": {"root": "runs"},
    }

    if psf is not None:
        child["psf"] = psf

    (directory / f"{name}.yaml").write_text(yaml.safe_dump(child))


def _joint_config(q: dict) -> dict:
    def uniform(lower: float, upper: float) -> dict:
        return {"type": "uniform", "lower": lower, "upper": upper}

    def shared(prior: dict) -> dict:
        return {"coupling": "shared", "prior": prior}

    parameters = {
        "flux": {
            "coupling": "independent",
            "priors": {"g": uniform(10.0, 1.0e4), "r": uniform(10.0, 1.0e4)},
        },
        "re": shared(uniform(1.0, 20.0)),
        "n": shared(uniform(0.5, 6.0)),
        "q": q,
        "theta": shared(uniform(-1.5, 1.5)),
        "x0": shared(uniform(10.0, 20.0)),
        "y0": shared(uniform(10.0, 20.0)),
        "background_level": {
            "coupling": "independent",
            "priors": {"g": uniform(-5.0, 5.0), "r": uniform(-5.0, 5.0)},
        },
    }

    return {
        "observations": {
            "g": {"config_path": "g.yaml"},
            "r": {"config_path": "r.yaml"},
        },
        "fit": {
            "models": ["single_sersic"],
            "multi_observation": {"parameters": parameters},
        },
    }


SHARED_THIN = {"coupling": "shared", "prior": _thin()}


def test_a_shared_thin_axis_ratio_is_refused_when_an_observation_is_empirical(
    tmp_path: Path,
):
    _write_child(tmp_path, "g", None)
    _write_child(tmp_path, "r", None)

    with pytest.raises(
        ValueError,
        match=(
            r"fit\.multi_observation\.parameters\.q\.prior, which observation "
            r"'g' shares, spans \[0\.1, 1\], beyond \[0\.25, inf\], .* "
            r"psf\.type 'empirical'"
        ),
    ):
        resolve_multi_observation_config(_joint_config(SHARED_THIN), base_dir=tmp_path)


def test_a_shared_thin_axis_ratio_is_refused_under_gaussian_psfs(tmp_path: Path):
    _write_child(tmp_path, "g", GAUSSIAN_PSF)
    _write_child(tmp_path, "r", GAUSSIAN_PSF)

    with pytest.raises(
        ValueError,
        match=(
            r"fit\.multi_observation\.parameters\.q\.prior, which observation "
            r"'g' shares, spans \[0\.1, 1\], beyond \[0\.25, inf\], .* "
            r"psf\.type 'gaussian'"
        ),
    ):
        resolve_multi_observation_config(_joint_config(SHARED_THIN), base_dir=tmp_path)


def test_a_shared_axis_ratio_at_the_bound_is_accepted_under_gaussian_psfs(
    tmp_path: Path,
):
    _write_child(tmp_path, "g", GAUSSIAN_PSF)
    _write_child(tmp_path, "r", GAUSSIAN_PSF)
    shared = {"coupling": "shared", "prior": _thin(0.25)}

    configs, layout = resolve_multi_observation_config(
        _joint_config(shared), base_dir=tmp_path
    )

    assert set(configs) == {"g", "r"}
    assert layout.observations == ("g", "r")


def test_an_independent_axis_ratio_keeps_the_bound_of_its_own_psf(tmp_path: Path):
    _write_child(tmp_path, "g", GAUSSIAN_PSF)
    _write_child(tmp_path, "r", None)

    def independent(g_lower: float, r_lower: float) -> dict:
        return {
            "coupling": "independent",
            "priors": {"g": _thin(g_lower), "r": _thin(r_lower)},
        }

    resolve_multi_observation_config(
        _joint_config(independent(0.25, 0.25)), base_dir=tmp_path
    )

    for g_lower, r_lower, observation, psf_type in (
        (0.1, 0.25, "g", "gaussian"),
        (0.25, 0.1, "r", "empirical"),
    ):
        with pytest.raises(
            ValueError,
            match=(
                rf"fit\.multi_observation\.parameters\.q\.priors\.{observation} "
                r"spans \[0\.1, 1\], beyond \[0\.25, inf\], .* "
                rf"psf\.type '{psf_type}'"
            ),
        ):
            resolve_multi_observation_config(
                _joint_config(independent(g_lower, r_lower)), base_dir=tmp_path
            )
