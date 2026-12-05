"""The domains of the boxy c0 and of the bar q_bar, under any PSF.

The isophotes of boxy_sersic are validated for c0 from a value that depends
on the lowest axis ratio of the prior: -0.8 from q = 0.7, -0.5 from 0.4,
-0.35 from 0.3 and 0 below. The bar of bulge_disk_bar is validated for q_bar
from 0.3. The defaults, c0 from -0.5 with q from 0.4 and q_bar from 0.3,
meet them.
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
    ("boxy_sersic", "c0", (-0.8, 1.0), _uniform(-0.5, 1.0)),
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
def test_the_domain_holds_the_default(model_name, name, bounds, default):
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


@pytest.mark.parametrize(
    ("q_lower", "c0_lower", "accepted"),
    [
        (0.7, -0.8, True),
        (0.69, -0.8, False),
        (0.4, -0.5, True),
        (0.39, -0.5, False),
        (0.3, -0.35, True),
        (0.3, -0.4, False),
        (0.29, -0.35, False),
        (0.25, 0.0, True),
        (0.25, -0.05, False),
    ],
)
@pytest.mark.parametrize("psf", [None, GAUSSIAN_PSF])
def test_the_lowest_c0_depends_on_the_lowest_axis_ratio(
    q_lower, c0_lower, accepted, psf
):
    config = _config(
        "boxy_sersic",
        psf,
        q=_uniform(q_lower, 1.0),
        c0=_uniform(c0_lower, 1.0),
    )

    if accepted:
        validate_fit_priors(config)
    else:
        with pytest.raises(
            ValueError,
            match=rf"reach c0 = {c0_lower:g} with q down to {q_lower:g}, .* "
            r"validated only for c0 of at least",
        ):
            validate_fit_priors(config)


def test_below_the_measured_axis_ratios_c0_starts_at_zero():
    """Below the lowest measured row, which only the Python API reaches, c0
    starts at 0; a configuration stops at the axis-ratio bound of 0.25."""
    from baymorph.models.validated_domains import boxy_minimum_c0

    assert boxy_minimum_c0(0.1) == 0.0

    with pytest.raises(ValueError, match=r"beyond \[0\.25, inf\]"):
        validate_fit_priors(
            _config(
                "boxy_sersic",
                GAUSSIAN_PSF,
                c0=_uniform(0.0, 1.0),
                q=_uniform(0.1, 1.0),
            )
        )


def test_the_refusal_states_every_row_of_the_table():
    from baymorph.models.validated_domains import BOXY_MINIMUM_C0

    config = _config(
        "boxy_sersic", q=_uniform(0.25, 1.0), c0=_uniform(-0.5, 1.0)
    )

    with pytest.raises(ValueError) as refusal:
        validate_fit_priors(config)

    message = str(refusal.value)

    for axis_ratio, c0 in BOXY_MINIMUM_C0[:-1]:
        assert f"c0 from {c0:g} needs q from {axis_ratio:g}" in message

    assert f"below q = 0.3 c0 starts at {BOXY_MINIMUM_C0[-1][1]:g}" in message


def test_the_table_falls_as_the_axis_ratio_rises():
    from baymorph.models.validated_domains import BOXY_MINIMUM_C0, boxy_minimum_c0

    axis_ratios = [axis_ratio for axis_ratio, _ in BOXY_MINIMUM_C0]
    bounds = [c0 for _, c0 in BOXY_MINIMUM_C0]

    assert axis_ratios == sorted(axis_ratios, reverse=True)
    assert bounds == sorted(bounds)
    assert boxy_minimum_c0(1.0) == -0.8
    assert boxy_minimum_c0(0.5) == -0.5
    assert boxy_minimum_c0(0.3) == -0.35
    assert boxy_minimum_c0(0.25) == 0.0
    assert boxy_minimum_c0(-float("inf")) == 0.0
