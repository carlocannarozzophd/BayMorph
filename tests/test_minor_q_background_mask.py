"""The constant background estimators accept only a boolean mask."""

from __future__ import annotations

import numpy as np
import pytest

from baymorph.core.background import estimate_background_constant, estimate_noise


def _image_with_masked_half() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(4)
    image = 10.0 + rng.normal(size=(64, 64))
    image[:32] += 50.0
    mask = np.zeros(image.shape, dtype=bool)
    mask[:32] = True

    return image, mask


@pytest.mark.parametrize("detrend", [False, True])
@pytest.mark.parametrize("dtype", [np.int16, np.int64, np.uint8, float])
def test_a_numeric_mask_is_refused(detrend: bool, dtype: type) -> None:
    image, mask = _image_with_masked_half()

    with pytest.raises(TypeError, match="boolean"):
        estimate_background_constant(image, mask=mask.astype(dtype), detrend=detrend)


@pytest.mark.parametrize("dtype", [np.int16, np.uint8])
def test_estimate_noise_refuses_a_numeric_mask(dtype: type) -> None:
    image, mask = _image_with_masked_half()

    with pytest.raises(TypeError, match="boolean"):
        estimate_noise(image, mask=mask.astype(dtype))


@pytest.mark.parametrize("detrend", [False, True])
def test_a_mask_of_another_shape_is_refused(detrend: bool) -> None:
    image, mask = _image_with_masked_half()

    with pytest.raises(ValueError, match="shape"):
        estimate_background_constant(image, mask=mask[:, :63], detrend=detrend)

    with pytest.raises(ValueError, match="shape"):
        estimate_noise(image, mask=mask.T[:63])


@pytest.mark.parametrize("detrend", [False, True])
def test_a_boolean_mask_selects_the_unmasked_pixels(detrend: bool) -> None:
    image, mask = _image_with_masked_half()
    unmasked = image[~mask]

    result = estimate_background_constant(image, mask=mask, detrend=detrend)
    noise = estimate_noise(image, mask=mask, method="std")

    assert abs(result.background_level - 10.0) < 0.1
    assert abs(result.sigma - 1.0) < 0.1
    assert noise == pytest.approx(np.std(unmasked), rel=1e-12)
