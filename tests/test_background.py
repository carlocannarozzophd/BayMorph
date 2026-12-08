import numpy as np
import pytest

from baymorph.core import (
    estimate_background_constant,
    subtract_background,
)


def _rounding_only(level: float, shape: tuple[int, int]) -> np.ndarray:
    """Return an image of ``level`` with every other pixel, as on a
    chessboard, one unit in the last place above it: the pixels hold no
    noise, yet scatter about their mean, or about any plane fitted to them,
    by a fraction of that unit, never exactly zero, whatever the linear
    algebra of the platform does."""
    image = np.full(shape, level)
    image[np.indices(shape).sum(axis=0) % 2 == 1] = np.nextafter(level, np.inf)

    return image


def test_estimate_background_constant_constant_image():
    data = np.ones((20, 20)) * 5.0

    estimate = estimate_background_constant(data)

    assert estimate.background == 5.0
    assert estimate.sigma == 0.0


@pytest.mark.parametrize("method", ["corrected_std", "std", "mad"])
@pytest.mark.parametrize("detrend", [False, True])
@pytest.mark.parametrize(
    ("level", "shape"),
    [
        (3.0, (64, 64)),
        (0.1, (40, 42)),
        (1234.5678, (38, 53)),
        (-2.5, (50, 50)),
        (1.0e-20, (40, 40)),
    ],
)
def test_values_without_noise_have_no_noise_on_every_platform(
    level, shape, detrend, method
) -> None:
    # The scatter is not zero, so only the rounding of the fit, never an
    # exact zero, tells these values from noise; the estimate is the same on
    # every platform.
    image = _rounding_only(level, shape)

    estimate = estimate_background_constant(
        image, noise_method=method, detrend=detrend
    )

    assert np.std(image) > 0.0
    assert estimate.sigma == 0.0


@pytest.mark.parametrize("method", ["corrected_std", "std", "mad"])
def test_a_tilted_plane_without_noise_has_no_noise(method) -> None:
    # The pixels of a plane carry the rounding of their own arithmetic, a
    # scatter of a fraction of a unit in the last place about the plane; on
    # some platforms its fit leaves a few units more.
    rows, columns = np.indices((200, 200), dtype=float)
    image = 3.0 + 1.0e-3 * columns - 2.0e-3 * rows

    estimate = estimate_background_constant(image, noise_method=method, detrend=True)

    assert estimate.sigma == 0.0


@pytest.mark.parametrize("maxiters", [1, 5])
@pytest.mark.parametrize("method", ["corrected_std", "std", "mad"])
@pytest.mark.parametrize("detrend", [False, True])
def test_values_without_noise_after_a_clip_have_no_noise(
    detrend, method, maxiters
) -> None:
    # Five outliers make the first pass clip, so the rounding is met after a
    # clip of finite width: at the next pass, or when the passes run out.
    image = _rounding_only(3.0, (64, 64))
    image[[5, 20, 33, 50, 60], [7, 41, 3, 50, 12]] += 1.0e3

    estimate = estimate_background_constant(
        image, noise_method=method, detrend=detrend, maxiters=maxiters
    )

    assert estimate.sigma == 0.0


@pytest.mark.parametrize("detrend", [False, True])
def test_an_unknown_method_is_refused_on_values_without_noise(detrend) -> None:
    with pytest.raises(ValueError, match="Unknown noise estimation method"):
        estimate_background_constant(
            _rounding_only(3.0, (64, 64)), noise_method="median", detrend=detrend
        )


def test_subtract_background():
    data = np.ones((20, 20)) * 5.0

    corrected = subtract_background(data, background=5.0)

    assert np.allclose(corrected, 0.0)


def test_estimate_background_constant_with_noise():
    rng = np.random.default_rng(42)

    data = rng.normal(
        loc=10.0,
        scale=2.0,
        size=(200, 200),
    )

    estimate = estimate_background_constant(data)

    assert np.isclose(estimate.background, 10.0, atol=0.1)
    assert np.isclose(estimate.sigma, 2.0, atol=0.1)
