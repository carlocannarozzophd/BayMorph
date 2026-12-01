"""A connected-source mask refuses a seed outside the image."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.core import connected_source_mask, star_halo_mask
from baymorph.pipeline.mask_refinement import refine_mask


def _image_with_source_at_column_43() -> np.ndarray:
    rng = np.random.default_rng(6)
    rows, columns = np.indices((50, 50))
    source = 30.0 * np.exp(-((columns - 43.0) ** 2 + (rows - 22.0) ** 2) / 4.0)

    return source + rng.normal(scale=0.5, size=source.shape)


@pytest.mark.parametrize(
    "seed",
    [(-4.0, 22.0), (60.0, 22.0), (46.0, -28.0), (20.0, 50.0), (-0.6, 10.0)],
)
def test_a_seed_outside_the_image_is_refused(seed: tuple[float, float]) -> None:
    image = _image_with_source_at_column_43()

    with pytest.raises(ValueError, match="outside the image"):
        connected_source_mask(image, x=seed[0], y=seed[1])

    with pytest.raises(ValueError, match="outside the image"):
        star_halo_mask(image, x=seed[0], y=seed[1])


@pytest.mark.parametrize("seed", [(np.nan, 22.0), (10.0, np.inf)])
def test_a_non_finite_seed_is_refused(seed: tuple[float, float]) -> None:
    image = _image_with_source_at_column_43()

    with pytest.raises(ValueError, match="finite"):
        connected_source_mask(image, x=seed[0], y=seed[1])


def test_a_mask_action_with_a_seed_outside_the_image_is_refused() -> None:
    image = _image_with_source_at_column_43()
    base = np.zeros(image.shape, dtype=bool)

    with pytest.raises(ValueError, match="outside the image"):
        refine_mask(image, base, [{"type": "source", "x": -4, "y": 22}])


def test_a_seed_on_the_edge_pixels_is_accepted() -> None:
    image = _image_with_source_at_column_43()

    inside = connected_source_mask(image, x=43.0, y=22.0)
    edge = connected_source_mask(image, x=49.4, y=-0.4)

    assert inside[22, 43]
    assert edge.shape == image.shape
