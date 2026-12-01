"""fit.comparison.enabled is a boolean, and any other value is refused.

A truthy value such as 1 or "true" would pass the checks of an enabled
comparison, which test for true, and still start the comparison after the
fits: in the fast mode, which computes no evidence, the run would end with an
error after both fits were saved.
"""

from __future__ import annotations

from typing import Any

import pytest

from baymorph.pipeline.config import resolve_config, validate_config
from baymorph.runner import BayMorphRunner

REFUSED = "fit.comparison.enabled must be true or false"


def _config(**fit: Any) -> dict[str, Any]:
    return {
        "object": {"name": "galaxy"},
        "data": {"image_path": "image.fits"},
        "outputs": {"root": "runs"},
        "fit": {"models": ["single_sersic", "double_sersic"], **fit},
    }


@pytest.mark.parametrize("value", [1, 0, "true", "false", None, [True]])
def test_a_non_boolean_comparison_flag_is_refused(value: Any) -> None:
    config = _config(comparison={"enabled": value})

    with pytest.raises(ValueError, match=REFUSED):
        validate_config(config)

    with pytest.raises(ValueError, match=REFUSED):
        resolve_config(config)


def test_a_truthy_flag_is_refused_before_the_fast_mode_runs() -> None:
    config = _config(mode="fast", comparison={"enabled": 1})

    with pytest.raises(ValueError, match=REFUSED):
        resolve_config(config)

    with pytest.raises(ValueError, match=REFUSED):
        BayMorphRunner(config, verbose=False)


@pytest.mark.parametrize("value", [True, False])
def test_a_boolean_comparison_flag_is_accepted(value: bool) -> None:
    resolved = resolve_config(_config(comparison={"enabled": value}))

    assert resolved["fit"]["comparison"]["enabled"] is value


def test_an_omitted_flag_keeps_the_comparison_disabled() -> None:
    resolved = resolve_config(_config())

    assert resolved["fit"]["comparison"]["enabled"] is False


def test_the_fast_mode_still_refuses_an_enabled_comparison() -> None:
    runner = BayMorphRunner(_config(comparison={"enabled": True}), verbose=False)

    with pytest.raises(ValueError, match="Bayesian evidence"):
        runner.set_inference_mode("fast")

    with pytest.raises(ValueError, match="Bayesian evidence"):
        resolve_config(_config(mode="fast", comparison={"enabled": True}))
