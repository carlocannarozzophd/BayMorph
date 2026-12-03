"""A target in pixels written outside the image is refused by the preparation.

The configuration maker and the observation advisor refuse a target position
outside the image, but a position written by hand in a configuration reached
the preparation, which shifted the cutout inside the image and took the
detected source nearest to the position: a 201 x 201 image with its galaxy
at (100, 100) and the target at (250, 100) was prepared, with the target 25
pixels from the centre of a fixed cutout of 151 pixels. The preparation now
refuses such a position, by the rule of the configuration maker, before it
writes any file: the image covers x from -0.5 to its width minus 0.5, and y
likewise.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from baymorph.pipeline.config import load_config
from baymorph.runner import BayMorphRunner

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def simulated(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """The configuration of a 201 x 201 image with its galaxy at (100, 100)."""
    folder = tmp_path_factory.mktemp("simulated")
    base = load_config(ROOT / "configs" / "simulated_galaxy.yaml")
    base["data"]["image_path"] = str(folder / "input" / "simulated_galaxy.fits")
    base["outputs"]["root"] = str(folder / "simulation")
    BayMorphRunner(deepcopy(base), verbose=False).simulate()
    del base["simulation"]
    base["data"]["cutout"] = {"mode": "fixed", "size": 151}

    return base


def _runner(base: dict, root: Path, x: float, y: float) -> BayMorphRunner:
    config = deepcopy(base)
    config["data"]["target_position"] = {"x": x, "y": y}
    config["outputs"]["root"] = str(root)

    return BayMorphRunner(config, verbose=False)


@pytest.mark.parametrize(
    ("x", "y"),
    [(250.0, 100.0), (200.6, 100.0), (100.0, -0.6), (-3.0, 250.0)],
    ids=["reproduction", "right-edge", "bottom-edge", "both"],
)
def test_a_target_outside_the_image_is_refused_before_any_file(
    simulated: dict, tmp_path: Path, x: float, y: float
) -> None:
    root = tmp_path / "runs"
    runner = _runner(simulated, root, x, y)

    with pytest.raises(ValueError) as error:
        runner.prepare_image()

    message = str(error.value)

    assert f"The target position ({x:g}, {y:g}) lies outside the image" in message
    assert "of 201 x 201 pixels, which covers x from -0.5 to 200.5" in message
    assert not root.exists()


def test_a_target_on_the_last_pixel_is_prepared(
    simulated: dict, tmp_path: Path
) -> None:
    root = tmp_path / "runs"

    prepared = _runner(simulated, root, 200.4, 100.0).prepare_image()

    assert prepared.prepared_data.shape == (151, 151)
    assert (root / "simulated_galaxy" / "image_preparation").is_dir()
