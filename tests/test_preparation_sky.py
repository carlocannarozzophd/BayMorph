"""The sky of the preparation: the estimators of the sky stage, on arrays.

These tests check each estimator against answers they build:

- the scale and the level of pure skies, white, tilted, correlated and
  Poisson at 3 and 10 counts, at a target position, against their truth and
  against the far sky of the cutout stage;
- the negative outliers on skies tilted by 0 to 16 sky scales, and a deep
  strip, flagged whole;
- the positive single-pixel outliers: isolated spikes taken out of the region
  leave its variance and its correlation, while stars of a core FWHM of
  2.2 pixels are not taken;
- a negative column, which leaves the region with its correlation intact;
- the light of the galaxy left in the region, on a noise-free galaxy, and the
  reading beyond the last complete annulus;
- the square of the sky, doubled until it holds enough sky, and its stop.

The correlated noise is white noise smoothed by a sampled Gaussian kernel;
its lag-1 correlation, 0.254, and its unit pixel scale follow from the kernel
and are checked below.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy.ndimage import correlate1d
from scipy.special import erf, gammaincinv

from baymorph.core.correlated_noise import (
    calibrate_correlated_gaussian_noise,
    masked_sky_correlation,
)
from baymorph.preparation.detection import fit_sky_plane
from baymorph.preparation.profile import (
    AGREEMENT_SIGMA,
    MINIMUM_REFERENCE_PIXELS,
    SECTOR_HALF_SHARE,
    Ellipse,
    Profile,
    complete_radius,
    elliptical_profile,
    monotone_fit,
    monotone_radius,
    reference_sky,
)
from baymorph.preparation.sky import (
    LIGHT_LEFT_LIMIT,
    SKY_BOX_SIDE,
    SPIKE_MINIMUM_FWHM,
    SPIKE_NEIGHBOUR_SHARE,
    SkyBox,
    light_left,
    negative_outliers,
    positive_spikes,
    preliminary_sky,
    sky_box,
    sky_scale,
)

SCALE_TOLERANCE = 0.02
"""Largest relative error of the sky scale on pure sky."""

LEVEL_TOLERANCE = 0.02
"""Largest error of the level at the target on pure sky, in sky scales."""

NEGATIVE_THRESHOLD_SIGMA = 5.0
"""The default of ``preparation.masking.negative_threshold_sigma`` (AD-043)."""

KERNEL_SIGMA = 0.4963
"""Width, in pixels, of the Gaussian kernel of the correlated noise."""

KERNEL_RADIUS = 4
"""Half-width, in pixels, of the sampled kernel."""


def _kernel() -> np.ndarray:
    """Return the one-dimensional kernel, of unit sum of squares, so that the
    smoothed noise keeps a unit pixel scale."""
    offsets = np.arange(-KERNEL_RADIUS, KERNEL_RADIUS + 1)
    kernel = np.exp(-0.5 * (offsets / KERNEL_SIGMA) ** 2)

    return kernel / np.sqrt(np.sum(kernel**2))


def _correlated(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """Return correlated noise of unit pixel scale: white noise smoothed along
    both axes, cut from a larger field so that no pixel is smoothed with the
    zeros beyond an edge."""
    kernel = _kernel()
    pad = KERNEL_RADIUS
    white = rng.normal(0.0, 1.0, (shape[0] + 2 * pad, shape[1] + 2 * pad))
    smooth = correlate1d(white, kernel, axis=0, mode="constant")
    smooth = correlate1d(smooth, kernel, axis=1, mode="constant")

    return smooth[pad:-pad, pad:-pad]


def test_the_correlated_noise_has_the_declared_correlation_and_scale() -> None:
    kernel = _kernel()
    # The separable kernel of unit sum of squares keeps the variance; the
    # correlation at a lag along an axis is the overlap of the kernel with
    # itself shifted by that lag.
    correlation = [float(np.sum(kernel[:-lag] * kernel[lag:])) for lag in (1, 2, 3)]

    assert np.sum(kernel**2) == pytest.approx(1.0, rel=1e-12)
    assert correlation[0] == pytest.approx(0.254, abs=5e-4)
    assert correlation[1] == pytest.approx(0.0173, abs=5e-4)
    assert abs(correlation[2]) < 1e-4


# --- The scale and the level of pure sky ----------------------------------------


PATCH = 548
"""Side of the patches of pure sky, about 3 x 10^5 pixels."""

TARGET = (150.0, 400.0)
"""The target position ``(x, y)`` on the patches, away from their centre."""

PATCH_SEEDS = range(5)
"""The patches of each sky, from ``default_rng(77 + seed)``."""

PLANE = (10.0, 4.0e-3, -3.0e-3)
"""The tilted sky: level at the centre of the patch, gradients per pixel."""


def _pure_sky(kind: str, seed: int) -> tuple[np.ndarray, float, float]:
    """Return a patch of pure sky, its level at the target and its scale."""
    rng = np.random.default_rng(77 + seed)
    shape = (PATCH, PATCH)
    centre = (PATCH - 1) / 2.0

    if kind == "white":
        return 10.0 + rng.normal(0.0, 1.0, shape), 10.0, 1.0

    if kind == "plane":
        rows, columns = np.indices(shape, dtype=float)
        level, gradient_x, gradient_y = PLANE
        image = level + gradient_x * (columns - centre) + gradient_y * (rows - centre)
        at_target = (
            level
            + gradient_x * (TARGET[0] - centre)
            + gradient_y * (TARGET[1] - centre)
        )

        return image + rng.normal(0.0, 1.0, shape), at_target, 1.0

    if kind == "correlated":
        return _correlated(rng, shape), 0.0, 1.0

    counts = float(kind.removeprefix("poisson "))

    return rng.poisson(counts, shape).astype(float), counts, math.sqrt(counts)


# Poisson at 1 count is outside the domain of these estimators and is not
# asserted: on the same patches the scale comes out 8.8 to 9.4 % low and the
# level 0.061 to 0.067 sky scales low.
@pytest.mark.parametrize(
    "kind", ["white", "plane", "correlated", "poisson 3", "poisson 10"]
)
def test_the_scale_and_the_level_of_pure_sky_are_the_truth(kind) -> None:
    region = np.ones((PATCH, PATCH), dtype=bool)
    target = Ellipse(x0=TARGET[0], y0=TARGET[1], q=1.0, theta=0.0)

    for seed in PATCH_SEEDS:
        image, level, scale = _pure_sky(kind, seed)

        measured, s, _, plane = sky_scale(image, region, x0=TARGET[0], y0=TARGET[1])
        # The far sky of the cutout stage at the target, beyond 150 pixels.
        far = reference_sky(
            image, ~region, target, radius=150.0, half_share=SECTOR_HALF_SHARE
        )

        assert s == pytest.approx(scale, rel=SCALE_TOLERANCE), seed
        assert measured == pytest.approx(level, abs=LEVEL_TOLERANCE * scale), seed
        assert plane[0] == measured
        assert abs(measured - far.plane[0]) <= AGREEMENT_SIGMA * far.error, seed


def test_the_gradient_of_a_tilted_sky_is_recovered() -> None:
    region = np.ones((PATCH, PATCH), dtype=bool)
    # The standard error of a least-squares slope on white noise of unit
    # scale over a square of N pixels a side: sqrt(12) / N^2 per pixel.
    error = math.sqrt(12.0) / PATCH**2

    for seed in PATCH_SEEDS:
        image, _, _ = _pure_sky("plane", seed)

        _, _, gradient, _ = sky_scale(image, region, x0=TARGET[0], y0=TARGET[1])

        assert gradient[0] == pytest.approx(PLANE[1], abs=5.0 * error), seed
        assert gradient[1] == pytest.approx(PLANE[2], abs=5.0 * error), seed


def test_a_sky_without_noise_stops() -> None:
    rows, columns = np.indices((200, 200), dtype=float)
    image = 3.0 + 1.0e-3 * columns - 2.0e-3 * rows

    with pytest.raises(ValueError, match="holds no noise"):
        sky_scale(image, np.ones(image.shape, dtype=bool))


def test_the_sky_scale_needs_enough_pixels() -> None:
    image = np.random.default_rng(3).normal(0.0, 1.0, (200, 200))
    region = np.zeros(image.shape, dtype=bool)
    region[:40, :] = True

    with pytest.raises(ValueError, match=str(MINIMUM_REFERENCE_PIXELS)):
        sky_scale(image, region)


# --- The preliminary sky and the negative outliers -------------------------------


def test_the_preliminary_sky_is_the_clipped_plane_of_the_region() -> None:
    image = np.random.default_rng(8).normal(2.0, 1.5, (120, 150))
    region = np.ones(image.shape, dtype=bool)
    region[30:60, 40:90] = False
    image[30:60, 40:90] = np.nan

    assert preliminary_sky(image, region) == fit_sky_plane(image, ~region)

    region[30, 40] = True

    with pytest.raises(ValueError, match="not finite"):
        preliminary_sky(image, region)

    with pytest.raises(TypeError, match="boolean"):
        preliminary_sky(image, region.astype(int))


TILTED_SCALE = 2.598
"""Scale of the white noise of the tilted skies, in units of the image."""

TILTED_LEVEL = -0.461
"""Level of the tilted skies at the centre, in units of the image."""


@pytest.mark.parametrize("amplitude", [0.0, 2.0, 4.0, 8.0, 16.0])
def test_a_tilted_sky_has_no_negative_outlier_and_a_deep_strip_is_flagged(
    amplitude,
) -> None:
    side = 600
    rows, columns = np.indices((side, side), dtype=float)
    noise = np.random.default_rng(404).normal(0.0, TILTED_SCALE, (side, side))
    # A plane that rises by ``amplitude`` sky scales across the image.
    gradient = amplitude * TILTED_SCALE / side
    image = TILTED_LEVEL + gradient * (columns - (side - 1) / 2.0) + noise
    region = np.ones(image.shape, dtype=bool)
    allowed = side * side / 250_000

    plane, scale = preliminary_sky(image, region)
    flagged = negative_outliers(
        image, plane, scale, threshold_sigma=NEGATIVE_THRESHOLD_SIGMA
    )

    assert np.count_nonzero(flagged) <= allowed

    # A strip of 2 x 9 pixels at -800 in units of the image, about -308 sky
    # scales.
    image[150:152, 400:409] = -800.0
    plane, scale = preliminary_sky(image, region)
    flagged = negative_outliers(
        image, plane, scale, threshold_sigma=NEGATIVE_THRESHOLD_SIGMA
    )

    assert np.all(flagged[150:152, 400:409])
    assert np.count_nonzero(flagged) - 18 <= allowed


def test_pixels_without_data_are_never_negative_outliers() -> None:
    image = np.zeros((20, 20))
    image[3, 4] = np.nan
    image[5, 6] = -np.inf
    image[7, 8] = -10.0

    flagged = negative_outliers(image, (0.0, 0.0, 0.0), 1.0, threshold_sigma=5.0)

    assert np.flatnonzero(flagged).tolist() == [7 * 20 + 8]

    for threshold in (0.0, -1.0, math.nan, True):
        with pytest.raises(ValueError, match="threshold_sigma"):
            negative_outliers(image, (0.0, 0.0, 0.0), 1.0, threshold_sigma=threshold)

    with pytest.raises(ValueError, match="three finite numbers"):
        negative_outliers(image, (0.0, 0.0), 1.0, threshold_sigma=5.0)


# --- The positive single-pixel outliers -----------------------------------------


SPIKED_SIDE = 1024
"""Side of the images of the spikes, the stars and the column."""


def _variance_about_a_plane(image: np.ndarray, region: np.ndarray) -> float:
    """Return the variance of the region about its least-squares plane: the
    lag-0 term of the correlation of the sky."""
    rows, columns = np.nonzero(region)
    design = np.column_stack([np.ones(rows.size), columns, rows])
    values = image[rows, columns]
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)

    return float(np.mean((values - design @ coefficients) ** 2))


def _correlation_at_lags(image: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Return the normalized correlation at lags 1 to 3 along x, then along y."""
    correlation, _ = masked_sky_correlation(image, region, max_lag=3)

    return np.concatenate([correlation[3, 4:7], correlation[4:7, 3]])


def test_spikes_out_of_the_region_leave_its_variance_and_correlation() -> None:
    rng = np.random.default_rng(717)
    shape = (SPIKED_SIDE, SPIKED_SIDE)
    clean = _correlated(rng, shape)
    # One isolated spike of 100 sky scales per 10^4 pixels, none within two
    # pixels of another.
    count = round(clean.size / 1.0e4)
    spikes = np.zeros(shape, dtype=bool)

    while np.count_nonzero(spikes) < count:
        row, column = (int(value) for value in rng.integers(1, SPIKED_SIDE - 1, 2))

        if not np.any(
            spikes[max(row - 2, 0) : row + 3, max(column - 2, 0) : column + 3]
        ):
            spikes[row, column] = True

    spiked = clean + 100.0 * spikes
    whole = np.ones(shape, dtype=bool)

    plane, scale = preliminary_sky(spiked, whole)
    flagged = positive_spikes(spiked, plane, scale, whole)
    region = whole & ~flagged
    variance = _variance_about_a_plane(clean, whole)

    assert np.all(flagged[spikes])
    assert _variance_about_a_plane(spiked, region) == pytest.approx(variance, rel=0.02)
    assert np.allclose(
        _correlation_at_lags(spiked, region),
        _correlation_at_lags(clean, whole),
        rtol=0.0,
        atol=0.02,
    )
    # Left in, the spikes add about 105 x 100^2 / 1024^2 = 1.0 to the unit
    # variance.
    assert _variance_about_a_plane(spiked, whole) > 1.5 * variance


def _centred_star(fwhm: float, half: int = 6) -> np.ndarray:
    """Return a circular Gaussian star integrated over the pixels and centred
    on a pixel, scaled to a peak of 1."""
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    edges = (np.arange(-half, half + 2) - 0.5) / (sigma * math.sqrt(2.0))
    profile = 0.5 * np.diff(erf(edges))
    star = np.outer(profile, profile)

    return star / star[half, half]


def test_stars_of_a_core_fwhm_of_2_2_pixels_are_not_spikes() -> None:
    star = _centred_star(SPIKE_MINIMUM_FWHM)
    # A star centred on a pixel holds the least light in its neighbours: at a
    # core FWHM of 2.2 pixels the brightest holds 0.59 of the peak.
    assert star[6, 5] == pytest.approx(0.59, abs=0.005)
    assert star[6, 5] > SPIKE_NEIGHBOUR_SHARE

    rng = np.random.default_rng(718)
    shape = (SPIKED_SIDE, SPIKED_SIDE)
    image = _correlated(rng, shape)
    near = np.zeros(shape, dtype=bool)
    # Twenty stars at each of ten peaks from 5 to 50 sky scales, at the nodes
    # of a grid 60 pixels apart.
    peaks = np.repeat(np.linspace(5.0, 50.0, 10), 20)
    nodes = [
        (row, column)
        for row in range(30, SPIKED_SIDE - 30, 60)
        for column in range(30, SPIKED_SIDE - 30, 60)
    ]

    for peak, number in zip(peaks, rng.permutation(len(nodes))[: peaks.size]):
        row, column = nodes[number]
        image[row - 6 : row + 7, column - 6 : column + 7] += peak * star
        near[row - 6 : row + 7, column - 6 : column + 7] = True

    whole = np.ones(shape, dtype=bool)

    plane, scale = preliminary_sky(image, whole)
    flagged = positive_spikes(image, plane, scale, whole)

    assert not np.any(flagged & near)


def test_a_spike_is_taken_only_inside_the_region() -> None:
    image = np.zeros((30, 30))
    image[10, 10] = image[20, 20] = 50.0
    region = np.ones(image.shape, dtype=bool)
    region[20, 20] = False

    flagged = positive_spikes(image, (0.0, 0.0, 0.0), 1.0, region)

    assert np.flatnonzero(flagged).tolist() == [10 * 30 + 10]

    for share in (0.0, 1.5, math.inf):
        with pytest.raises(ValueError, match="share"):
            positive_spikes(image, (0.0, 0.0, 0.0), 1.0, region, share=share)


# --- The negative column ---------------------------------------------------------


def test_a_negative_column_leaves_the_region_with_its_correlation_intact() -> None:
    rng = np.random.default_rng(719)
    shape = (SPIKED_SIDE, SPIKED_SIDE)
    clean = _correlated(rng, shape)
    image = clean.copy()
    image[:, 517] -= 8.0
    whole = np.ones(shape, dtype=bool)

    plane, scale = preliminary_sky(image, whole)
    flagged = negative_outliers(
        image, plane, scale, threshold_sigma=NEGATIVE_THRESHOLD_SIGMA
    )
    region = whole & ~flagged

    def along_y(values: np.ndarray, sky: np.ndarray) -> np.ndarray:
        calibration = calibrate_correlated_gaussian_noise(values, sky)

        return np.asarray(calibration.metadata["correlation_along_y"][1:4])

    # The sky scale is 1 and its level 0: no pixel below -5 sky scales is left
    # in the region. About 0.1 % of the column stays, the pixels that the
    # noise lifts above the threshold.
    assert not np.any(region & (image < -5.0))
    assert np.allclose(
        along_y(image, region), along_y(clean, whole), rtol=0.0, atol=0.02
    )
    # Left in, the column raises the correlation at lag 1 beyond the tolerance.
    assert along_y(image, whole)[0] - along_y(clean, whole)[0] > 0.02


# --- The light of the galaxy left in the sky region ------------------------------


@pytest.mark.parametrize("index", [1.0, 4.0])
def test_the_light_left_is_the_light_of_the_region_on_a_noise_free_galaxy(
    index,
) -> None:
    shape = (601, 601)
    ellipse = Ellipse(x0=300.4, y0=299.7, q=0.8, theta=0.4)
    radius, _ = ellipse.coordinates(shape)
    rows, columns = np.indices(shape, dtype=float)
    b = gammaincinv(2.0 * index, 0.5)
    re = 50.0 if index == 1.0 else 30.0
    galaxy = 20.0 * np.exp(-b * ((radius / re) ** (1.0 / index) - 1.0))
    sky = 5.0 + 1.0e-3 * (columns - ellipse.x0) - 2.0e-3 * (rows - ellipse.y0)
    image = galaxy + sky
    masked = np.zeros(shape, dtype=bool)
    masked[100:130, 420:450] = True
    masked[480:500, 200:260] = True
    # The sky scale is declared as 1: the image holds no noise.
    far = reference_sky(
        image,
        masked,
        ellipse,
        radius=complete_radius(shape, ellipse),
        half_share=SECTOR_HALF_SHARE,
    )
    profile = elliptical_profile(image, masked, ellipse, plane=far.plane)
    fitted = monotone_fit(profile, profile.value)
    # A region of complete annuli, without the masked pixels and a block.
    region = (radius >= 150.0) & (radius < 250.0) & ~masked
    region[200:240, 100:160] = False
    plane = (
        far.plane[0]
        + far.plane[1] * (columns - ellipse.x0)
        + far.plane[2] * (rows - ellipse.y0)
    )
    truth = float(np.mean((image - plane)[region]))

    record = light_left(profile, fitted, ellipse, region)

    assert radius[region].max() < profile.complete_radius
    assert record["lower_bound"] == pytest.approx(truth, rel=0.05)
    assert record["pixels_beyond_complete_radius"] == 0
    assert record["radius"] == monotone_radius(profile, profile.value, LIGHT_LEFT_LIMIT)
    assert record["pixels_beyond_radius"] == int(
        np.count_nonzero(radius[region] >= record["radius"])
    )
    assert json.loads(json.dumps(record)) == record


def _six_annuli() -> Profile:
    """Return a profile of six annuli 4 pixels wide, the first four complete."""
    edges = np.arange(7, dtype=float) * 4.0

    return Profile(
        inner=edges[:-1],
        outer=edges[1:],
        value=np.array([5.0, 2.0, np.nan, 0.05, np.nan, np.nan]),
        error=np.full(6, 0.01),
        used=np.array([50, 100, 0, 200, 0, 0]),
        in_image=np.array([50, 100, 150, 200, 200, 100]),
        unbounded=np.array([50, 100, 150, 200, 250, 300]),
        complete=np.array([True, True, True, True, False, False]),
    )


def test_beyond_the_complete_annuli_the_last_fitted_value_is_read() -> None:
    profile = _six_annuli()
    fitted = np.array([5.0, 2.0, np.nan, 0.05, np.nan, np.nan])
    ellipse = Ellipse(x0=20.0, y0=20.0, q=1.0, theta=0.0)
    region = np.zeros((41, 41), dtype=bool)
    # Pixels at 6, 10, 14 and 18 pixels from the centre, and a corner beyond
    # the last annulus.
    for column in (26, 30, 34, 38):
        region[20, column] = True

    region[0, 0] = True

    record = light_left(profile, fitted, ellipse, region)

    # At 10 pixels the complete annulus without a fitted value reads the next
    # one outward; at 18 pixels and in the corner, beyond the last complete
    # annulus, the pixels read its fitted value.
    assert record["lower_bound"] == pytest.approx((2.0 + 4 * 0.05) / 5)
    assert record["last_fitted"] == 0.05
    assert record["complete_radius"] == 16.0
    assert record["pixels_beyond_complete_radius"] == 2
    assert record["region_pixels"] == 5
    assert record["radius"] == 12.0
    assert record["pixels_beyond_radius"] == 3
    assert record["limit"] == LIGHT_LEFT_LIMIT
    assert record["unit"] == "sky scales"

    above = light_left(profile, fitted, ellipse, region, limit=0.01)

    assert above["radius"] is None and above["pixels_beyond_radius"] == 0


def test_light_left_refuses_what_it_cannot_read() -> None:
    profile = _six_annuli()
    fitted = np.array([5.0, 2.0, np.nan, 0.05, np.nan, np.nan])
    ellipse = Ellipse(x0=20.0, y0=20.0, q=1.0, theta=0.0)
    region = np.zeros((41, 41), dtype=bool)
    region[20, 30] = True

    with pytest.raises(TypeError, match="Profile"):
        light_left(profile.__dict__, fitted, ellipse, region)

    with pytest.raises(TypeError, match="Ellipse"):
        light_left(profile, fitted, (20.0, 20.0), region)

    with pytest.raises(TypeError, match="boolean"):
        light_left(profile, fitted, ellipse, region.astype(np.uint8))

    with pytest.raises(ValueError, match="6 annuli"):
        light_left(profile, fitted[:4], ellipse, region)

    with pytest.raises(ValueError, match="No complete annulus"):
        light_left(profile, np.full(6, np.nan), ellipse, region)

    with pytest.raises(ValueError, match="no pixel"):
        light_left(profile, fitted, ellipse, np.zeros((41, 41), dtype=bool))

    with pytest.raises(ValueError, match="limit"):
        light_left(profile, fitted, ellipse, region, limit=0.0)


# --- The square of the sky -------------------------------------------------------


def test_the_sky_box_doubles_until_it_holds_enough_sky() -> None:
    region = np.ones((64, 64), dtype=bool)
    # The galaxy covers the 24 x 24 pixels about the target.
    region[20:44, 20:44] = False

    box = sky_box(region, 32, 32, minimum=300, side=8)

    # 8 and 16 pixels hold no sky, 32 pixels hold 32^2 - 24^2 = 448.
    assert isinstance(box, SkyBox)
    assert box.side == 32
    assert box.slices == (slice(16, 48), slice(16, 48))
    assert box.pixels == 448
    assert json.loads(json.dumps(box.as_dict())) == {
        "rows": [16, 48],
        "columns": [16, 48],
        "side": 32,
        "pixels": 448,
    }
    assert SKY_BOX_SIDE == 1024


def test_the_sky_box_is_cut_at_the_edges_of_the_array() -> None:
    region = np.ones((64, 64), dtype=bool)

    box = sky_box(region, 2, 3, minimum=40, side=8)

    assert box.side == 8
    assert box.slices == (slice(0, 6), slice(0, 7))
    assert box.pixels == 42


def test_too_little_sky_in_the_whole_array_stops_with_the_remedy() -> None:
    region = np.zeros((64, 64), dtype=bool)
    region[:5, :10] = True

    with pytest.raises(ValueError, match="50 pixels in the whole array") as stop:
        sky_box(region, 32, 32, minimum=100, side=8)

    assert "fewer than the 100" in str(stop.value)
    assert "data.region" in str(stop.value)


@pytest.mark.parametrize(
    "row, column, minimum, side, message",
    [
        (64, 10, 10, 8, "row"),
        (10, -1, 10, 8, "column"),
        (10, 10, 0, 8, "minimum"),
        (10, 10, 10, True, "side"),
        (10, 10, 10.5, 8, "minimum"),
    ],
)
def test_the_sky_box_refuses_invalid_settings(
    row, column, minimum, side, message
) -> None:
    region = np.ones((64, 64), dtype=bool)

    with pytest.raises(ValueError, match=message):
        sky_box(region, row, column, minimum=minimum, side=side)

    with pytest.raises(TypeError, match="boolean"):
        sky_box(region.astype(float), 10, 10, minimum=10, side=8)
