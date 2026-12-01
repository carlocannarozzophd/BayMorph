"""The fast backend refuses fewer draws than its effective-sample-size floor."""

from __future__ import annotations

import pytest

from baymorph.fitting.fast import (
    MINIMUM_DRAWS,
    MINIMUM_EFFECTIVE_SAMPLE_SIZE,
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


def test_the_draws_floor_is_the_effective_sample_size_floor():
    # The effective sample size of n weighted draws is at most n.
    assert MINIMUM_DRAWS >= MINIMUM_EFFECTIVE_SAMPLE_SIZE
    assert MINIMUM_DRAWS - 1 < MINIMUM_EFFECTIVE_SAMPLE_SIZE


@pytest.mark.parametrize("draws", [100, 300, MINIMUM_DRAWS - 1])
def test_draws_that_can_never_give_a_reliable_fit_are_refused(draws):
    with pytest.raises(ValueError) as error:
        resolve_fast_settings({"draws": draws})

    message = str(error.value)

    assert f"at least {MINIMUM_DRAWS}" in message
    assert "effective sample size" in message
    assert "unreliable" in message


def test_draws_at_the_floor_are_accepted():
    assert resolve_fast_settings({"draws": MINIMUM_DRAWS}).draws == MINIMUM_DRAWS


def test_configuration_validation_refuses_too_few_draws():
    with pytest.raises(ValueError, match=f"at least {MINIMUM_DRAWS}"):
        resolve_config(_config(300))

    resolved = resolve_config(_config(MINIMUM_DRAWS))

    assert resolved["fit"]["fast"]["draws"] == MINIMUM_DRAWS
