"""The sky of the preparation: the estimators of the sky stage, on arrays.

These tests check each estimator against answers they build:

- the scale and the level of pure skies, white, tilted, correlated and
  Poisson at 3 and 10 counts, at a target position, against their truth and
  against the far sky of the cutout stage;
- a tilted sky without noise and a sky whose pixels differ only by a unit in
  the last place, on which the measurement of the scale stops on every
  platform;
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

The sky stage runs after the opening, the target, the cutout and the excluded
pixels, on synthetic images written to FITS files:

- the sky region, rebuilt from the products of the stages before it, and the
  square of the sky, doubled at the stage;
- the scale and the level of the same five skies about a galaxy, and of
  Poisson at 3 counts stored in floating point, whose zeros stay data,
  against their truth and against the far sky of the cutout stage, and the
  record;
- a tilted sky without artefact and a deep strip, a negative column, a sky
  without noise, pixels without data in the sky, an integer image, the light
  of a large galaxy left in the sky, a tilted sky about a target off the
  centre, the FWHM that the rule of the spikes assumes, the same FWHM as the
  cutout stage, a usable FWHM that is not a positive number included, and a
  sky region that the excluded pixels leave too small.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import correlate1d, gaussian_filter
from scipy.special import erf, gamma, gammaincinv

import baymorph.preparation.opening as opening
import baymorph.preparation.sky as sky_stage
from baymorph.core.correlated_noise import (
    calibrate_correlated_gaussian_noise,
    masked_sky_correlation,
)
from baymorph.preparation.cutout import (
    MINIMUM_NOISE_PIXELS,
    noise_region,
    resolve_cutout,
    source_mask,
)
from baymorph.preparation.detection import fit_sky_plane
from baymorph.preparation.masks import excluded_pixels, fitting_mask
from baymorph.preparation.opening import open_image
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
    SKY_STAGE,
    SPIKE_MINIMUM_FWHM,
    SPIKE_NEIGHBOUR_SHARE,
    Sky,
    SkyBox,
    light_left,
    measure_sky,
    negative_outliers,
    positive_spikes,
    preliminary_sky,
    sky_box,
    sky_scale,
)
from baymorph.preparation.target import resolve_target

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


@pytest.mark.parametrize(
    ("level", "shape"),
    [(3.0, (200, 200)), (0.1, (150, 160)), (1234.5678, (151, 149)), (-2.5, (120, 120))],
)
def test_a_sky_of_rounding_alone_stops_on_every_platform(level, shape) -> None:
    # Every other pixel, as on a chessboard, one unit in the last place above
    # the level: the sky holds no noise, yet scatters about any plane fitted
    # to it by a fraction of that unit, never exactly zero, whatever the
    # linear algebra of the platform does. Its scale is 0, found before any
    # clipping, and the measurement stops.
    image = np.full(shape, level)
    image[np.indices(shape).sum(axis=0) % 2 == 1] = np.nextafter(level, np.inf)

    stop = "holds no noise: its scale about the plane, 0,"

    assert np.std(image) > 0.0

    with pytest.raises(ValueError, match=stop):
        sky_scale(image, np.ones(shape, dtype=bool))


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


# --- The sky stage: scenes ---------------------------------------------------------


@pytest.fixture
def _fresh_headers():
    """Start and end a test of the stages without headers kept for reuse."""
    opening.forget_kept_headers()
    yield
    opening.forget_kept_headers()


CENTRE = (300.27, 299.87)
"""The target position of the 601-pixel scenes, near the pixel (300, 300)."""

SCENE = (601, 601)
"""The shape of the scenes of the sky stage."""


def _light(shape, x0, y0, *, level=15.0, re=8.0, n=1.0, q=0.8, theta=0.4):
    """Return a Sérsic galaxy of ``level`` at ``re``, noise-free."""
    radius, _ = Ellipse(x0=x0, y0=y0, q=q, theta=theta).coordinates(shape)
    b = gammaincinv(2.0 * n, 0.5)

    return level * np.exp(-b * ((radius / re) ** (1.0 / n) - 1.0))


def _sersic_flux(shape, *, x0, y0, flux, re, n, q=1.0, theta=0.0) -> np.ndarray:
    """Return a Sérsic galaxy of total flux ``flux``, averaged over 3 x 3
    subpixels of each pixel."""
    factor = 3
    rows, columns = np.indices((shape[0] * factor, shape[1] * factor), dtype=float)
    x = (columns + 0.5) / factor - 0.5 - x0
    y = (rows + 0.5) / factor - 0.5 - y0
    major = x * math.cos(theta) + y * math.sin(theta)
    minor = -x * math.sin(theta) + y * math.cos(theta)
    radius = np.hypot(major, minor / q)
    b = float(gammaincinv(2.0 * n, 0.5))
    total = (
        2.0 * math.pi * q * n * re**2 * math.exp(b) * b ** (-2.0 * n) * gamma(2.0 * n)
    )
    image = flux / total * np.exp(-b * ((radius / re) ** (1.0 / n) - 1.0))

    return image.reshape(shape[0], factor, shape[1], factor).mean(axis=(1, 3))


def _stages(
    tmp_path: Path,
    image,
    position=CENTRE,
    *,
    name: str = "image.fits",
    dtype=np.float32,
    header: fits.Header | None = None,
    pixel_scale: float | None = None,
    negative_threshold_sigma: float | None = 5.0,
    **cutout,
):
    """Write ``image`` and run the stages up to the sky; return the opening,
    the cutout, the excluded pixels and the sky."""
    opening.forget_kept_headers()
    path = tmp_path / name
    fits.PrimaryHDU(np.asarray(image, dtype), header=header).writeto(path)
    opened = open_image(path, project_root=tmp_path, pixel_scale=pixel_scale)
    target = resolve_target(opened, {"x": position[0], "y": position[1]})
    made = resolve_cutout(opened, target, **{"mode": "auto", **cutout})
    excluded = excluded_pixels(opened, made)
    sky = measure_sky(
        opened, made, excluded, negative_threshold_sigma=negative_threshold_sigma
    )

    return opened, made, excluded, sky


def _galaxy(seed: int = 5) -> np.ndarray:
    """Return the exponential galaxy of 15 sky scales at its R_e of 8 pixels
    at the target position, in unit noise."""
    return _light(SCENE, *CENTRE) + np.random.default_rng(seed).normal(0.0, 1.0, SCENE)


# --- The sky stage: the region, the square and the record -----------------------


SPIKES = 40
"""Single pixels of 8 sky scales added to the sky, too faint to be detected."""


@pytest.mark.usefixtures("_fresh_headers")
def test_the_sky_region_is_the_noise_region_of_the_cutout_less_the_excluded_pixels(
    tmp_path,
) -> None:
    rng = np.random.default_rng(717)
    image = _light(SCENE, *CENTRE) + rng.normal(0.0, 1.0, SCENE)
    spikes = np.zeros(SCENE, dtype=bool)
    spikes[rng.integers(0, 601, SPIKES), rng.integers(0, 601, SPIKES)] = True
    image[spikes] += 8.0
    # A zeroed area of 49 pixels, a pixel without data and a negative pixel
    # in the sky, and a spike of 500 on the body of the galaxy.
    image[100:107, 500:507] = 0.0
    image[550, 50] = np.nan
    image[40, 40] = -50.0
    image[300, 303] += 500.0

    opened, made, excluded, sky = _stages(tmp_path, image)

    # The noise region of the cutout stage, rebuilt from its product, less the
    # excluded pixels, on the square of the sky.
    noise = noise_region(
        source_mask(made.detection.labels, opened.no_data, excluded.zeros),
        made.ellipse,
        made.noise_radius,
    )
    region = (noise & ~excluded.pixels)[sky.box.slices]
    taken = sky.region_negative_outliers | sky.spikes

    assert isinstance(sky, Sky)
    assert np.count_nonzero(noise) == made.noise_pixels
    assert np.array_equal(region, sky.region | taken)
    assert not np.any(sky.region & taken)
    assert not np.any(sky.region_negative_outliers & sky.spikes)
    assert not np.any(sky.region[100:107, 500:507]) and not sky.region[550, 50]
    assert sky.region_negative_outliers[40, 40]

    pixels = sky.record["pixels"]

    assert pixels["noise_region"] == made.noise_pixels
    assert pixels["region"] == np.count_nonzero(region) == sky.box.pixels
    assert pixels["negative_outliers"] == np.count_nonzero(sky.region_negative_outliers)
    assert pixels["spikes"] == np.count_nonzero(sky.spikes)
    assert pixels["final"] == np.count_nonzero(sky.region)

    # The spikes leave the sky region only: every pixel taken is one of those
    # added, and the spike on the galaxy is counted in the target support and
    # left to the fit, since no component of the fitting mask holds spikes.
    mask = fitting_mask(made, excluded, sky)
    rows, columns = mask.slices

    assert 0 < np.count_nonzero(sky.spikes) <= SPIKES
    assert np.all(spikes[sky.box.slices][sky.spikes])
    assert sky.record["spikes"]["target_support"] == 1
    assert mask.target_support[300 - rows.start, 303 - columns.start]
    assert "spikes" not in mask.components


@pytest.mark.usefixtures("_fresh_headers")
def test_the_square_of_the_sky_stage_doubles_until_the_region_holds_enough_sky(
    tmp_path, monkeypatch
) -> None:
    image = _galaxy()
    *_, whole = _stages(tmp_path, image)
    # A square of 128 and 256 pixels holds fewer than the 100 000 pixels of
    # sky; 512 holds enough. The square of 1024 pixels is cut at the edges of
    # the image.
    monkeypatch.setattr(sky_stage, "SKY_BOX_SIDE", 128)
    *_, doubled = _stages(tmp_path, image, name="doubled.fits")

    assert whole.box.side == SKY_BOX_SIDE == 1024
    assert whole.box.slices == (slice(0, 601), slice(0, 601))
    assert doubled.box.side == 512
    assert doubled.box.slices == (slice(44, 556), slice(44, 556))
    assert doubled.box.pixels >= MINIMUM_NOISE_PIXELS > 256**2
    assert doubled.record["box"]["side"] == 512
    assert doubled.record["settings"]["rule"]["sky_box_side"] == 128
    assert doubled.identity != whole.identity

    for sky in (whole, doubled):
        assert sky.scale == pytest.approx(1.0, rel=SCALE_TOLERANCE)
        assert sky.level == pytest.approx(0.0, abs=LEVEL_TOLERANCE)


def _sky_about_a_galaxy(kind: str) -> tuple[np.ndarray, float, float, type]:
    """Return a sky of ``kind`` with the galaxy at the target position, its
    level at the target, its scale and the type of its pixels."""
    rng = np.random.default_rng(77)
    galaxy = _light(SCENE, *CENTRE)

    if kind == "white":
        return 10.0 + galaxy + rng.normal(0.0, 1.0, SCENE), 10.0, 1.0, np.float32

    if kind == "plane":
        rows, columns = np.indices(SCENE, dtype=float)
        level, gradient_x, gradient_y = PLANE
        plane = level + gradient_x * (columns - 300.0) + gradient_y * (rows - 300.0)
        at_target = (
            level + gradient_x * (CENTRE[0] - 300.0) + gradient_y * (CENTRE[1] - 300.0)
        )

        return plane + galaxy + rng.normal(0.0, 1.0, SCENE), at_target, 1.0, np.float64

    if kind == "correlated":
        return galaxy + _correlated(rng, SCENE), 0.0, 1.0, np.float32

    # Counts are written as integers, as an image in counts is, and once in
    # floating point, as most makers of mock images write them: in either
    # their zeros stay data.
    counts = float(kind.split()[1])
    scale = math.sqrt(counts)
    dtype = np.float32 if kind.endswith("float32") else np.int32

    return rng.poisson(counts + galaxy * scale), counts, scale, dtype


@pytest.mark.usefixtures("_fresh_headers")
@pytest.mark.parametrize(
    "kind",
    ["white", "plane", "correlated", "poisson 3", "poisson 10", "poisson 3 float32"],
)
def test_the_level_and_the_scale_of_the_sky_stage_are_the_truth(tmp_path, kind) -> None:
    image, level, scale, dtype = _sky_about_a_galaxy(kind)

    opened, made, excluded, sky = _stages(tmp_path, image, dtype=dtype)
    record = sky.record["level"]

    assert sky.scale == pytest.approx(scale, rel=SCALE_TOLERANCE)
    assert sky.level == pytest.approx(level, abs=LEVEL_TOLERANCE * scale)
    # The level against the far sky of the cutout stage at the target.
    assert record["far_sky"] == made.reference.plane[0]
    assert record["minus_far_sky"] == pytest.approx(
        (sky.level - made.reference.plane[0]) / sky.scale, rel=1e-12
    )
    assert abs(record["minus_far_sky"]) <= (
        AGREEMENT_SIGMA * record["far_sky_error_in_sky_scales"]
    )

    if kind == "poisson 3 float32":
        # About e**-3 = 5 % of the counts are real zeros: an image stored in
        # floating point that holds only integer values keeps them as data,
        # and warns that a small zeroed area would enter the fit.
        zeros = excluded.zero_pixels

        assert opened.floating_point
        assert zeros.excluded is False and zeros.integer_valued is True
        assert zeros.zeros > 0.04 * zeros.data_pixels
        assert "only integer values" in zeros.warning
        assert zeros.warning in made.warnings and zeros.warning in excluded.warnings


@pytest.mark.usefixtures("_fresh_headers")
def test_the_record_of_the_sky_stage_holds_each_step(tmp_path) -> None:
    opened, made, excluded, sky = _stages(tmp_path, _galaxy())
    record = dict(sky.record)
    product = sky.product()

    assert json.loads(json.dumps(record)) == record
    assert (product.stage, product.identity) == (SKY_STAGE, sky.identity)
    assert dict(product.record) == record
    assert record["identity"] == sky.identity
    assert record["cutout_identity"] == made.identity == sky.cutout_identity
    assert record["excluded_identity"] == excluded.identity == sky.excluded_identity
    assert record["level"]["value"] == sky.level == sky.plane[0]
    assert record["final"]["plane"] == list(sky.plane)
    assert record["final"]["scale"] == sky.scale
    assert record["final"]["gradient"] == list(sky.gradient)
    assert record["preliminary"]["scale"] > 0.0
    assert record["box"] == {
        **sky.box.as_dict(),
        "frame": "pixels of the working region",
        "origin": {"x": 0, "y": 0},
        "target_pixel": {"x": 300, "y": 300},
    }
    assert record["level"]["at"]["x"] == pytest.approx(CENTRE[0])
    assert record["level"]["at"]["y"] == pytest.approx(CENTRE[1])
    assert record["light_left"]["subtracted"] is False
    assert record["light_left"]["lower_bound"]["region_pixels"] == np.count_nonzero(
        sky.region
    )
    # The lower bound is read on the profile of the cutout stage, in the
    # scale of its far sky, and recorded in the scale s of this stage too.
    bound = record["light_left"]["lower_bound"]

    assert bound["unit"] == "far-sky scales of the cutout stage"
    assert bound["in_sky_scales"] == (
        bound["lower_bound"] * made.reference.scale / sky.scale
    )
    assert (
        record["light_left"]["model_free"]["value"] == record["level"]["minus_far_sky"]
    )
    assert set(record["gradient"]) == {"sky", "far_sky", "unit", "note"}
    assert record["settings"]["negative_threshold_sigma"] == 5.0
    assert sky.warnings == () and record["warnings"] == []

    # Without the threshold no negative outlier is sought, under another
    # identity; a threshold that is not a positive number is refused.
    unsought = measure_sky(opened, made, excluded, negative_threshold_sigma=None)

    assert unsought.record["negative_outliers"]["sought"] is False
    assert not np.any(unsought.negative_outliers)
    assert not np.any(unsought.region_negative_outliers)
    assert unsought.identity != sky.identity

    for threshold in (0.0, -5.0, math.nan, True):
        with pytest.raises(ValueError, match="negative_threshold_sigma"):
            measure_sky(opened, made, excluded, negative_threshold_sigma=threshold)


# --- The sky stage: negative outliers -------------------------------------------


VST_SCALE = 2.598
"""The scale of the noise of the VST-like scenes, in the unit of the image."""


def _vst_galaxy() -> np.ndarray:
    """Return the galaxy of the VST-like scene of 600 x 600 pixels: index 4,
    R_e 20 pixels, flux 2e5, seen through a Gaussian PSF of FWHM 2.74
    pixels."""
    galaxy = _sersic_flux(
        (600, 600), x0=300.0, y0=300.0, flux=2.0e5, re=20.0, n=4.0, q=0.8, theta=0.2
    )

    return gaussian_filter(galaxy, 2.74 / 2.3548, mode="nearest")


@pytest.mark.usefixtures("_fresh_headers")
@pytest.mark.parametrize("amplitude", [0.0, 2.0, 4.0, 8.0, 16.0])
def test_a_tilted_sky_gives_no_negative_outlier_at_the_stage(
    tmp_path, amplitude
) -> None:
    rows, columns = np.indices((600, 600), dtype=float)
    noise = np.random.default_rng(404).normal(0.0, VST_SCALE, (600, 600))
    # A plane that rises by ``amplitude`` sky scales across the 500 pixels of
    # the cutout.
    gradient = amplitude * VST_SCALE / 500.0
    image = _vst_galaxy() - 0.461 + gradient * (columns - 299.5) + noise

    _, _, _, sky = _stages(tmp_path, image, (300.0, 300.0), mode="fixed", size=500)

    # At most one pixel per 250 000, where 0.07 are expected.
    assert sky.negative_outliers.size == 250_000
    assert np.count_nonzero(sky.negative_outliers) <= 1
    assert np.count_nonzero(sky.region_negative_outliers) <= (
        sky.record["pixels"]["region"] / 250_000
    )


@pytest.mark.usefixtures("_fresh_headers")
def test_a_deep_strip_is_excluded_whole_at_the_stage(tmp_path) -> None:
    noise = np.random.default_rng(405).normal(0.0, VST_SCALE, (600, 600))
    image = _vst_galaxy() - 0.461 + noise
    # A strip of 2 x 9 pixels at -800 in the unit of the image, about -308
    # sky scales, inside the cutout and the sky region.
    strip = np.zeros(image.shape, dtype=bool)
    strip[150:152, 400:409] = True
    image[strip] = -800.0

    _, made, excluded, sky = _stages(
        tmp_path, image, (300.0, 300.0), mode="fixed", size=500
    )

    mask = fitting_mask(made, excluded, sky)
    rows, columns = mask.slices

    assert np.all(sky.negative_outliers[strip[rows, columns]])
    assert np.all(mask.components["negative_outliers"][strip[rows, columns]])
    assert np.all(sky.region_negative_outliers[strip[sky.box.slices]])
    assert np.count_nonzero(sky.negative_outliers) - 18 <= 1
    assert sky.record["negative_outliers"]["cutout"] == np.count_nonzero(
        sky.negative_outliers
    )


@pytest.mark.usefixtures("_fresh_headers")
def test_a_negative_column_leaves_the_sky_and_enters_the_fitting_mask(
    tmp_path,
) -> None:
    clean = _galaxy(seed=719)
    image = clean.copy()
    # A column at -8 sky scales through the cutout and the sky.
    image[:, 330] -= 8.0

    _, made, excluded, sky = _stages(tmp_path, image)
    *_, clean_sky = _stages(tmp_path, clean, name="clean.fits")
    mask = fitting_mask(made, excluded, sky)
    rows, columns = mask.slices
    below = image < -5.0
    column = np.zeros(SCENE, dtype=bool)
    column[:, 330] = True
    box = sky.box.slices

    # No pixel below -5 sky scales stays in the sky region, and every one in
    # the cutout is excluded from the fit; the record counts the pixels taken
    # out, so that those of the column left in the region, which the noise
    # lifts above the threshold (about 0.13 %), follow from it.
    assert not np.any(sky.region & below[box])
    assert np.all(mask.components["negative_outliers"][below[rows, columns]])
    assert np.any(below[rows, columns])
    assert np.count_nonzero(sky.region_negative_outliers[column[box]]) > 0
    assert sky.record["negative_outliers"]["region"] == np.count_nonzero(
        sky.region_negative_outliers
    )
    assert sky.record["negative_outliers"]["cutout"] == np.count_nonzero(
        sky.negative_outliers
    )

    def along_y(region_sky: Sky, values: np.ndarray) -> np.ndarray:
        calibration = calibrate_correlated_gaussian_noise(
            values[region_sky.box.slices], region_sky.region
        )

        return np.asarray(calibration.metadata["correlation_along_y"][1:4])

    assert np.allclose(
        along_y(sky, image), along_y(clean_sky, clean), rtol=0.0, atol=0.02
    )


# --- The sky stage: edge cases ---------------------------------------------------


@pytest.mark.usefixtures("_fresh_headers")
def test_a_sky_without_noise_stops_the_sky_stage(tmp_path) -> None:
    opened, made, excluded, _ = _stages(tmp_path, _galaxy())
    # The pixels of the opening outside every segment made flat, under the
    # same identity: the cutout stage would stop on such an image, so the
    # sky stage is reached with the pixels of a noisy one.
    pixels = np.where(made.detection.labels > 0, opened.pixels, 3.0)
    pixels.flags.writeable = False
    flat = dataclasses.replace(opened, pixels=pixels)

    with pytest.raises(ValueError, match="holds no noise") as stop:
        measure_sky(flat, made, excluded)

    assert "Add noise to a mock image" in str(stop.value)


@pytest.mark.usefixtures("_fresh_headers")
def test_pixels_without_data_in_the_sky_leave_the_level_and_the_scale(
    tmp_path,
) -> None:
    clean = _galaxy()
    image = clean.copy()
    # Five per cent of the pixels without data, scattered over the image.
    missing = np.random.default_rng(6).uniform(size=SCENE) < 0.05
    image[missing] = np.nan

    *_, reference = _stages(tmp_path, clean, name="clean.fits")
    *_, sky = _stages(tmp_path, image)

    assert not np.any(sky.region[missing[sky.box.slices]])
    assert sky.scale == pytest.approx(reference.scale, rel=SCALE_TOLERANCE)
    assert sky.level == pytest.approx(
        reference.level, abs=LEVEL_TOLERANCE * reference.scale
    )


@pytest.mark.usefixtures("_fresh_headers")
def test_an_integer_image_gives_the_scale_of_its_rounded_noise(tmp_path) -> None:
    rng = np.random.default_rng(5)
    image = 1000.0 + VST_SCALE * _light(SCENE, *CENTRE)
    image = np.round(image + rng.normal(0.0, VST_SCALE, SCENE)).astype(np.int16)
    # Rounding to integers adds the variance 1/12 of a uniform step.
    scale = math.sqrt(VST_SCALE**2 + 1.0 / 12.0)

    *_, sky = _stages(tmp_path, image, dtype=np.int16)

    assert sky.scale == pytest.approx(scale, rel=SCALE_TOLERANCE)
    assert sky.level == pytest.approx(1000.0, abs=LEVEL_TOLERANCE * scale)


@pytest.mark.usefixtures("_fresh_headers")
@pytest.mark.parametrize("re, level", [(40.0, 2.0), (60.0, 1.0)])
def test_the_light_left_in_the_sky_region_is_recorded_and_not_subtracted(
    tmp_path, re, level
) -> None:
    # A galaxy of index 4 whose light reaches the sky region, on a sky of 0.
    galaxy = _light(SCENE, *CENTRE, level=level, re=re, n=4.0)
    image = galaxy + np.random.default_rng(9).normal(0.0, 1.0, SCENE)

    *_, sky = _stages(tmp_path, image)
    light = sky.record["light_left"]
    lower = light["lower_bound"]["lower_bound"]
    # The light of the galaxy in the final sky region, from its model.
    truth = float(np.mean(galaxy[sky.box.slices][sky.region]))

    # The lower bound does not exceed the light left, within the 5 % of the
    # noise-free test of the bound; the level keeps that light, which is
    # recorded and never subtracted.
    assert 0.0 < lower <= 1.05 * truth
    assert light["subtracted"] is False
    assert sky.level == pytest.approx(truth, abs=LEVEL_TOLERANCE * sky.scale)
    assert light["model_free"]["value"] == sky.record["level"]["minus_far_sky"]


@pytest.mark.usefixtures("_fresh_headers")
def test_the_level_is_the_plane_at_the_target_off_the_centre_of_a_tilted_sky(
    tmp_path,
) -> None:
    # A target 100 pixels left of the centre and 80 below it, on a sky tilted
    # by 0.01 and -0.006 sky scales per pixel: the square of the sky, cut at
    # the edges, is not centred on the target, and the mean of the region
    # differs from the plane at the target.
    position = (200.4, 380.6)
    rows, columns = np.indices(SCENE, dtype=float)

    def plane(x, y):
        return 5.0 + 0.01 * (x - 300.0) - 0.006 * (y - 300.0)

    image = plane(columns, rows) + _light(SCENE, *position)
    image += np.random.default_rng(11).normal(0.0, 1.0, SCENE)

    *_, sky = _stages(tmp_path, image, position)
    truth = plane(*position)
    mean = float(np.mean(plane(columns, rows)[sky.box.slices][sky.region]))

    assert sky.level == pytest.approx(truth, abs=LEVEL_TOLERANCE)
    assert sky.record["level"]["minus_region_mean"] == pytest.approx(
        truth - mean, abs=LEVEL_TOLERANCE
    )
    assert abs(truth - mean) > 1.0


@pytest.mark.usefixtures("_fresh_headers")
@pytest.mark.parametrize(
    "cards, pixel_scale, pixels",
    [
        ({"FWHM": 1.4, "FWHMUNIT": "pixels"}, None, 1.4),
        ({"FWHM": 0.28, "FWHMUNIT": "arcsec"}, 0.2, 1.4),
        ({"FWHM": 3.0, "FWHMUNIT": "pixels"}, None, 3.0),
        ({}, None, None),
    ],
    ids=["1.4_pixels", "0.28_arcsec", "3_pixels", "none"],
)
def test_a_psf_narrower_than_the_rule_of_the_spikes_assumes_is_warned_about(
    tmp_path, cards, pixel_scale, pixels
) -> None:
    header = fits.Header()

    for key, value in cards.items():
        header[key] = value

    _, made, _, sky = _stages(
        tmp_path, _galaxy(), header=header, pixel_scale=pixel_scale
    )
    record = sky.record["spikes"]["psf_fwhm"]

    if pixels is None:
        assert record["pixels"] is None
        assert "no usable PSF FWHM" in sky.record["spikes"]["fwhm_note"]
    else:
        assert record["pixels"] == pytest.approx(pixels, rel=1e-12)
        assert f"{pixels:.2f} pixels" in sky.record["spikes"]["fwhm_note"]

    # The sky stage reads the FWHM that the cutout stage took.
    assert record["pixels"] == made.record["psf_fwhm"]["pixels"]
    assert record["why"] == made.record["psf_fwhm"]["why"]

    narrow = pixels is not None and pixels < SPIKE_MINIMUM_FWHM

    assert len(sky.warnings) == int(narrow)
    assert sky.record["warnings"] == list(sky.warnings)

    if narrow:
        assert f"{pixels:.2f} pixels, lies below the 2.2" in sky.warnings[0]


@pytest.mark.usefixtures("_fresh_headers")
@pytest.mark.parametrize("value", [0.0, math.nan], ids=["zero", "not_a_number"])
def test_a_usable_fwhm_that_is_not_positive_gives_none_at_both_stages(
    tmp_path, value
) -> None:
    # A FWHM of 0 pixels in the header reads as usable; one that is not a
    # number is put in the reading by hand. The cutout stage and the sky
    # stage take the same helper: both give None with the same reason, and
    # neither stops.
    header = fits.Header()
    header["FWHM"] = (0.0, "FWHM of the PSF in pixels")
    path = tmp_path / "image.fits"
    fits.PrimaryHDU(_galaxy().astype(np.float32), header=header).writeto(path)
    opened = open_image(path, project_root=tmp_path)
    reading = opened.reading
    quantity = dataclasses.replace(reading["psf_fwhm"], value=value)
    quantities = {**reading.quantities, "psf_fwhm": quantity}
    headers = dataclasses.replace(
        opened.headers, reading=dataclasses.replace(reading, quantities=quantities)
    )
    opened = dataclasses.replace(opened, headers=headers)
    target = resolve_target(opened, {"x": CENTRE[0], "y": CENTRE[1]})
    made = resolve_cutout(opened, target, mode="auto")
    sky = measure_sky(opened, made, excluded_pixels(opened, made))
    record = sky.record["spikes"]["psf_fwhm"]

    assert quantity.usable and quantity.unit == "pixels"
    assert made.record["psf_fwhm"]["pixels"] is None
    assert record["pixels"] is None
    assert "is not a finite positive number" in record["why"]
    assert record["why"] == made.record["psf_fwhm"]["why"]
    assert "no usable PSF FWHM" in sky.record["spikes"]["fwhm_note"]


@pytest.mark.usefixtures("_fresh_headers")
def test_a_sky_region_that_the_excluded_pixels_leave_too_small_stops(
    tmp_path,
) -> None:
    # A saturation of 9 in the unit of an image in counts whose sky lies at
    # 10: most pixels of the sky count as saturated.
    header = fits.Header()
    header["BUNIT"] = "ADU"
    header["SATURATE"] = 9.0
    image = 10.0 + _galaxy()

    with pytest.raises(ValueError, match="the excluded pixels take") as stop:
        _stages(tmp_path, image, header=header)

    assert f"fewer than the {MINIMUM_NOISE_PIXELS} that the sky needs" in str(
        stop.value
    )
