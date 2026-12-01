"""A constant noise map needs a finite, strictly positive scale."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.core import make_constant_noise_map


@pytest.mark.parametrize("sigma", [np.nan, np.inf, -np.inf, 0.0, -1.0])
def test_a_constant_noise_map_needs_a_finite_positive_sigma(sigma: float) -> None:
    with pytest.raises(ValueError, match="finite and strictly positive"):
        make_constant_noise_map((2, 2), sigma)


def test_a_constant_noise_map_keeps_a_valid_sigma() -> None:
    noise = make_constant_noise_map((3, 4), 0.25)

    assert noise.shape == (3, 4)
    assert np.all(noise == 0.25)
