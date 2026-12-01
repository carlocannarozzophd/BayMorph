"""Every form of data.target_position that the image opener takes is resolved.

The opener accepts 'center' in any case and a list [x, y], while the
preparation and the fit read only 'center' and an {x, y} mapping, so those
forms passed the opening of the image and then stopped the preparation with
a bare TypeError. The configuration now resolves them to the forms that every
reader takes, with the coordinates as written.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from baymorph.pipeline.config import (
    load_config,
    resolve_config,
    resolve_runtime_config,
)
from baymorph.pipeline.real_fit import _target_reference_coordinates
from baymorph.runner import BayMorphRunner

ROOT = Path(__file__).resolve().parents[1]

OBSERVATION = SimpleNamespace(
    metadata=SimpleNamespace(center_x=50.0, center_y=40.0, pixel_scale=0.2)
)


def _config(target: Any) -> dict[str, Any]:
    return {
        "object": {"name": "galaxy"},
        "data": {"image_path": "image.fits", "target_position": target},
        "outputs": {"root": "runs"},
    }


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("center", "center"),
        ("Center", "center"),
        (" CENTER ", "center"),
        ([100, 120], {"x": 100, "y": 120}),
        ((100.5, 120.25), {"x": 100.5, "y": 120.25}),
        ({"x": 100, "y": 120}, {"x": 100, "y": 120}),
        (None, None),
    ],
    ids=["center", "capital", "upper", "list", "tuple", "mapping", "null"],
)
def test_the_configuration_resolves_each_accepted_form(
    target: Any, expected: Any
) -> None:
    assert resolve_config(_config(target))["data"]["target_position"] == expected


def test_a_list_resolves_to_the_configuration_of_its_mapping() -> None:
    from_list = resolve_config(_config([100, 120]))
    from_mapping = resolve_config(_config({"x": 100, "y": 120}))

    assert from_list == from_mapping


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("Center", {"x": 50.0, "y": 40.0}),
        ("center", {"x": 50.0, "y": 40.0}),
        ([100, 120], {"x": 100, "y": 120}),
        ({"x": 100, "y": 120}, {"x": 100, "y": 120}),
    ],
    ids=["capital", "center", "list", "mapping"],
)
def test_the_runtime_configuration_gives_pixel_coordinates(
    target: Any, expected: dict[str, float]
) -> None:
    for config in (_config(target), resolve_config(_config(target))):
        runtime = resolve_runtime_config(config, OBSERVATION)

        assert runtime["data"]["target_position"] == expected


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("Center", {"target_x": 40.0, "target_y": 20.0}),
        ([100, 120], {"target_x": 90.0, "target_y": 100.0}),
    ],
    ids=["capital", "list"],
)
def test_the_fit_reads_the_resolved_target(
    target: Any, expected: dict[str, float]
) -> None:
    resolved = resolve_config(_config(target))

    references = _target_reference_coordinates(
        target_position=resolved["data"]["target_position"],
        cutout_bounds={"xmin": 10, "ymin": 20},
        observation=OBSERVATION,
    )

    assert references == expected


def test_the_preparation_takes_a_list_and_a_center_in_any_case(
    tmp_path: Path,
) -> None:
    base = load_config(ROOT / "configs" / "simulated_galaxy.yaml")
    base["data"]["image_path"] = str(tmp_path / "input" / "simulated_galaxy.fits")
    base["outputs"]["root"] = str(tmp_path / "simulation")
    BayMorphRunner(deepcopy(base), verbose=False).simulate()
    del base["simulation"]

    digests = {}

    for name, target in (
        ("mapping", {"x": 100, "y": 100}),
        ("list", [100, 100]),
        ("lower", "center"),
        ("capital", "Center"),
    ):
        config = deepcopy(base)
        config["data"]["target_position"] = target
        config["outputs"]["root"] = str(tmp_path / name)

        prepared = BayMorphRunner(config, verbose=False).prepare_image()
        metadata = json.loads(
            (
                tmp_path
                / name
                / "simulated_galaxy"
                / "image_preparation"
                / "image_preparation_metadata.json"
            ).read_text(encoding="utf-8")
        )

        assert (prepared.target_x, prepared.target_y) == pytest.approx((100, 100))
        digests[name] = metadata["input_identity"]["preparation_config_sha256"]

    assert digests["list"] == digests["mapping"]
    assert digests["capital"] == digests["lower"]
