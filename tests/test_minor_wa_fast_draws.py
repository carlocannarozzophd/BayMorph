"""The fast backend refuses fewer draws than its floor of 400."""

from __future__ import annotations

import pytest

from baymorph.fitting.fast import (
    MINIMUM_DRAWS,
    resolve_fast_settings,
)
from baymorph.pipeline.config import resolve_config


def _config(draws):
    return {
        "object": {"name": "target"},
        "data": {"image_path": "image.fits"},
        "outputs": {"root": "runs"},
        "fit": {"mode": "fast", "fast": {"draws": draws}},
    }


def test_the_draws_floor():
    # The interval ends need several hundred effective draws to be precise,
    # and the effective sample size of n weighted draws is at most n.
    assert MINIMUM_DRAWS == 400


@pytest.mark.parametrize("draws", [100, 300, MINIMUM_DRAWS - 1])
def test_too_few_draws_are_refused(draws):
    with pytest.raises(ValueError) as error:
        resolve_fast_settings({"draws": draws})

    message = str(error.value)

    assert f"at least {MINIMUM_DRAWS}" in message
    assert "effective draws to be precise" in message
    assert "effective sample size" in message


def test_draws_at_the_floor_are_accepted():
    assert resolve_fast_settings({"draws": MINIMUM_DRAWS}).draws == MINIMUM_DRAWS


def test_configuration_validation_refuses_too_few_draws():
    with pytest.raises(ValueError, match=f"at least {MINIMUM_DRAWS}"):
        resolve_config(_config(300))

    resolved = resolve_config(_config(MINIMUM_DRAWS))

    assert resolved["fit"]["fast"]["draws"] == MINIMUM_DRAWS
