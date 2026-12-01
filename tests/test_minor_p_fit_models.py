"""fit.models is a non-empty list of distinct registered models.

An empty list used to report a completed fit and completed diagnostics
without fitting anything; a single name outside a list was read one character
at a time; a repeated model stopped on the completion marker of its own first
fit. Each is now refused at validation, before any work.
"""

from __future__ import annotations

from typing import Any

import pytest

from baymorph.models import registered_models
from baymorph.pipeline.config import resolve_config, validate_config
from baymorph.runner import BayMorphRunner


def _config(models: Any) -> dict[str, Any]:
    return {
        "object": {"name": "galaxy"},
        "data": {"image_path": "image.fits"},
        "outputs": {"root": "runs"},
        "fit": {"models": models},
    }


@pytest.mark.parametrize(
    ("models", "message"),
    [
        ([], "at least one model name"),
        (None, "at least one model name"),
        ("single_sersic", "at least one model name"),
        ({"single_sersic": None}, "at least one model name"),
        (["single_sersic", "spiral"], "Unknown model in fit.models: 'spiral'"),
        (["Single_Sersic"], "Unknown model in fit.models: 'Single_Sersic'"),
        ([1], "Unknown model in fit.models: 1"),
        (["single_sersic", "single_sersic"], "'single_sersic' more than once"),
    ],
    ids=[
        "empty",
        "null",
        "string",
        "mapping",
        "unknown",
        "wrong-case",
        "not-a-name",
        "repeated",
    ],
)
def test_an_invalid_model_list_is_refused(models: Any, message: str) -> None:
    config = _config(models)

    with pytest.raises(ValueError, match=message):
        validate_config(config)

    with pytest.raises(ValueError, match=message):
        resolve_config(config)

    with pytest.raises(ValueError, match=message):
        BayMorphRunner(config, verbose=False)


def test_an_unknown_model_is_refused_with_the_available_models() -> None:
    with pytest.raises(ValueError) as raised:
        validate_config(_config(["spiral"]))

    for name in registered_models():
        assert name in str(raised.value)


@pytest.mark.parametrize("name", registered_models())
def test_every_registered_model_is_accepted(name: str) -> None:
    assert resolve_config(_config([name]))["fit"]["models"] == [name]


def test_several_distinct_models_keep_their_order() -> None:
    models = ["double_sersic", "single_sersic"]

    assert resolve_config(_config(models))["fit"]["models"] == models


def test_an_omitted_model_list_takes_the_default() -> None:
    config = _config([])
    del config["fit"]["models"]

    assert resolve_config(config)["fit"]["models"] == ["single_sersic"]
