"""The noise of the preparation: the sky correlation and its Vecchia order.

These tests check the estimators of the noise stage on arrays, against
answers they build:

- the Monte Carlo rank p-values against counts made by hand, and the size of
  the rank tests of the stability check and of the plateau test on nulls
  whose ranks are known: exactly 5 per cent of the ranks at 39 and 199
  replicas, and no two-sided rejection below 39;
- the stability check on a square of 260 pixels with compact sources, whose
  nested sky regions follow from growing the sources by 10, 20 and 40
  pixels: clean correlated skies pass, and a sky with faint halos about the
  sources, which reach beyond 20 pixels of them, does not;
- the plateau test on the same square: pure correlated noise is not
  significant, and noise with an exponential field of variance share 0.0125
  and length 60 pixels is;
- the simulated skies: their products, without the removal of a plane, have
  the declared correlation of the noise and of the field, and on the grid of
  a finite kernel the embedded correlation is the kernel exactly;
- the plateau statistic against the sum beyond the kernel that the
  calibration records;
- the calibration factors of a Vecchia order against a dense computation
  that applies the factorization step by step, with and without excluded
  pixels, for a smooth kernel, two sky-like kernels and an anisotropic one
  whose orientation the computation tells apart, and the factors of a diffuse
  kernel against an independent computation of the same quantities; the
  factorization of the factors is the one that the likelihood builds; the
  share of an order over its accepted replica kernels; the bounds on both
  sides on the kernel, whose lower bound stops the diffuse kernel at the
  last order, and the upper bound alone on the replica kernels, which a
  band-limited replica tells apart from bounds on both sides; the note that
  ends a stop of the order;
- the block bootstrap of white noise against its analytic spread, and the
  blocks it leaves out;
- a region of the sky too thin for the field-separated estimator, which is
  recorded as rejected, and the stop when the kernel needed was rejected;
- the checks of the model of the simulated skies against counts made by
  hand, and the warning of the replica kernels of the order that were not
  accepted.

The noise stage runs after the opening, the target, the cutout, the excluded
pixels, the sky and the fitting mask, on a synthetic image written to a FITS
file: the region rebuilt at the growth of the sky stage, the checks of the
inputs and of the settings, the stop when both estimators reject the sky, the
product through the store, the same record and the same bytes in two stores
from the same inputs, the field-separated kernel when the stability check
fails, and the kernel sum, its standard deviation and the pixels of the sky
region in a stop of the order.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from scipy.fft import next_fast_len
from scipy.ndimage import convolve
from scipy.signal import convolve2d
from scipy.special import gammaincinv

import baymorph.preparation.noise as noise_stage
import baymorph.preparation.opening as opening
from baymorph.core.correlated_noise import calibrate_correlated_gaussian_noise
from baymorph.likelihood.vecchia_gaussian import build_vecchia_factorization
from baymorph.preparation.cutout import (
    MASK_GROWTH_PIXELS,
    MINIMUM_NOISE_PIXELS,
    resolve_cutout,
)
from baymorph.preparation.masks import excluded_pixels, fitting_mask
from baymorph.preparation.noise import (
    ESTIMATORS,
    FIELD_WIDTHS,
    KERNEL_REPLICAS,
    MINIMUM_REPLICAS,
    NOISE_STAGE,
    NOISE_VERSION,
    NULL_RANGE,
    NULL_SIZE,
    ORDER_ACCEPTED_SHARE,
    PLATEAU_LAGS,
    PLATEAU_PERCENTILE,
    RANK_ALTERNATIVES,
    REJECTED_REPLICAS_WARNING,
    STABILITY_TOLERANCE,
    VECCHIA_ORDERS,
    VECCHIA_TOLERANCE,
    Noise,
    block_bootstrap,
    calibrate_both_estimators,
    choose_kernel,
    choose_vecchia_order,
    exponential_amplitude,
    kernel_amplitude,
    measure_noise,
    order_factors,
    order_templates,
    plateau_statistic,
    plateau_test,
    rank_p_value,
    region_at_growth,
    rule,
    short_lag_sum,
    simulation_side,
    stability_change,
    stability_state,
    stationary_replicas,
)
from baymorph.preparation.opening import open_image
from baymorph.preparation.profile import Ellipse
from baymorph.preparation.sky import measure_sky
from baymorph.preparation.store import MANIFEST_NAME, ProductStore
from baymorph.preparation.target import resolve_target

# --- The square of the checks of the sky correlation --------------------------

SQUARE_SIDE = 260
"""Side, in pixels, of the square of the stability and plateau tests."""

TARGET_RADIUS = 48.0
"""Radius, in pixels, of the disc of the target at the centre of the square,
excluded at every growth."""

SKY_GROWTHS = (10.0, 20.0, 40.0)
"""The growths, in pixels, of the compact sources of the nested regions."""

LARGEST_SKY = 24_500
"""Compact sources are added until the region at the largest growth holds at
most this many pixels, about the region of a DECam cutout."""

NOISE_WEIGHTS = np.array(
    [[0.005, 0.035, 0.005], [0.035, 1.0, 0.035], [0.005, 0.035, 0.005]]
)
"""The weights of the correlated noise, before their normalization to a unit
sum of squares: a resampled sky whose kernel sum is 1.339."""

NULL_REPLICAS = 200
"""Simulated skies of each null of the tests."""

SKIES = 20
"""Skies of each kind in the tests of the stability check and the plateau
test."""


def _scene() -> tuple[dict[float, np.ndarray], list[tuple[float, float, float]]]:
    """Return the nested sky regions of the square, by growth, and the sources.

    The target is a disc at the centre; compact sources of radius 2 to 6
    pixels are drawn uniformly over the square until the region at the
    largest growth holds at most :data:`LARGEST_SKY` pixels. A region is the
    square less the target and less every source grown by the growth.
    """
    ys, xs = np.mgrid[:SQUARE_SIDE, :SQUARE_SIDE]
    centre = SQUARE_SIDE / 2 - 0.5
    target = np.hypot(xs - centre, ys - centre) < TARGET_RADIUS
    rng = np.random.default_rng(11)
    sources = []

    while True:
        x, y = rng.uniform(0, SQUARE_SIDE), rng.uniform(0, SQUARE_SIDE)
        sources.append((x, y, rng.uniform(2, 6)))
        regions = {}

        for growth in SKY_GROWTHS:
            out = target.copy()

            for x, y, radius in sources:
                out |= np.hypot(xs - x, ys - y) < radius + growth

            regions[growth] = ~out

        if np.count_nonzero(regions[max(SKY_GROWTHS)]) <= LARGEST_SKY:
            return regions, sources


@pytest.fixture(scope="module")
def scene():
    """The nested sky regions of the square and its compact sources."""
    return _scene()


def _noise_weights() -> np.ndarray:
    """Return the weights of the correlated noise, of unit sum of squares."""
    return NOISE_WEIGHTS / np.sqrt(np.sum(NOISE_WEIGHTS**2))


def _noise_kernel() -> np.ndarray:
    """Return the correlation kernel of the correlated noise, 5 x 5: the
    autocorrelation of its weights, bitwise symmetric, with an exactly unit
    centre."""
    weights = _noise_weights()
    kernel = convolve2d(weights, weights[::-1, ::-1])
    kernel = 0.5 * (kernel + kernel[::-1, ::-1])

    return kernel / kernel[2, 2]


def _correlated_noise(rng: np.random.Generator, side: int) -> np.ndarray:
    """Return correlated noise of unit variance on a square: white noise
    convolved with the weights, cut so that no pixel sees the zeros beyond
    an edge."""
    white = rng.standard_normal((side + 2, side + 2))

    return convolve(white, _noise_weights(), mode="constant")[1:-1, 1:-1]


def _exponential_field(rng: np.random.Generator, side: int, length: float):
    """Return a stationary field of unit variance and correlation
    ``exp(-r / length)`` on a square: real white noise filtered on a periodic
    grid of 512 pixels, the method of the plateau check of the sky."""
    grid = 512
    lag = np.minimum(np.arange(grid), grid - np.arange(grid))
    distance = np.hypot(lag[:, None], lag[None, :])
    spectrum = np.real(np.fft.fft2(np.exp(-distance / length)))
    amplitude = np.sqrt(np.clip(spectrum, 0.0, None))
    white = rng.standard_normal((grid, grid))

    return np.real(np.fft.ifft2(np.fft.fft2(white) * amplitude))[:side, :side]


def _null_of_changes(regions, kernel, rng) -> np.ndarray:
    """Return the change of the stability check on simulated skies."""
    side = simulation_side((SQUARE_SIDE, SQUARE_SIDE))
    amplitude, _ = kernel_amplitude(kernel, side)
    changes = []

    for sky in stationary_replicas(
        amplitude, (SQUARE_SIDE, SQUARE_SIDE), NULL_REPLICAS, rng
    ):
        changes.append(
            stability_change(
                {growth: short_lag_sum(sky, regions[growth]) for growth in SKY_GROWTHS}
            )[0]
        )

    return np.array(changes)


# --- The Monte Carlo rank tests -------------------------------------------------


def _ranked(replicas: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a null of ``replicas`` distinct values about zero, 1e-4 apart,
    and the ``replicas + 1`` values that put the data at each of its ranks,
    from the lowest: the value of rank ``k`` lies between the values ``k - 1``
    and ``k`` of the null."""
    centre = (replicas + 1) / 2.0
    null = (np.arange(1, replicas + 1) - centre) * 1.0e-4
    data = (np.arange(1, replicas + 2) - 0.5 - centre) * 1.0e-4

    return null, data


def test_the_rank_p_value_counts_the_null_on_each_side() -> None:
    # Counts by hand on the null 1, 2, 3, 4, so n + 1 = 5: one-sided
    # (1 + #{null >= s}) / 5, two-sided min(1, 2 min(1 + #{null <= s},
    # 1 + #{null >= s}) / 5), for a statistic above the null, at its top,
    # inside it, at its bottom and below it; a value equal to the statistic
    # counts on both sides.
    null = [1.0, 2.0, 3.0, 4.0]

    assert RANK_ALTERNATIVES == ("two_sided", "greater")

    for statistic, two_sided, greater in (
        (5.0, 2.0 / 5.0, 1.0 / 5.0),
        (4.0, 4.0 / 5.0, 2.0 / 5.0),
        (2.5, 1.0, 3.0 / 5.0),
        (1.0, 4.0 / 5.0, 1.0),
        (0.0, 2.0 / 5.0, 1.0),
    ):
        assert rank_p_value(statistic, null, alternative="two_sided") == (
            pytest.approx(two_sided, abs=1e-15)
        )
        assert rank_p_value(statistic, null, alternative="greater") == (
            pytest.approx(greater, abs=1e-15)
        )

    tied = [1.0, 2.0, 2.0, 3.0]

    assert rank_p_value(2.0, tied, alternative="two_sided") == 1.0
    assert rank_p_value(2.0, tied, alternative="greater") == pytest.approx(
        4.0 / 5.0, abs=1e-15
    )

    with pytest.raises(ValueError, match="alternative"):
        rank_p_value(1.0, null, alternative="less")

    with pytest.raises(ValueError, match="finite"):
        rank_p_value(math.inf, null, alternative="greater")

    with pytest.raises(ValueError, match="two values"):
        rank_p_value(1.0, [1.0], alternative="two_sided")


@pytest.mark.parametrize(
    ("replicas", "per_tail"), [(MINIMUM_REPLICAS, 1), (KERNEL_REPLICAS, 5)]
)
def test_the_rank_tests_reject_exactly_their_size_of_the_ranks(
    replicas: int, per_tail: int
) -> None:
    # Under the null hypothesis the rank of the data among the n + 1 values
    # is uniform, so the size of a test is the share of the ranks that it
    # rejects. With the data at each rank of a null of distinct values, far
    # within the tolerance, the stability check finds outside its null the
    # per_tail lowest and the per_tail highest ranks, and the plateau test is
    # significant at the 2 per_tail highest: 2 of 40 at 39 replicas and 10 of
    # 200 at 199, exactly 5 per cent.
    null, data = _ranked(replicas)
    ranks = replicas + 1
    states = [stability_state(value, null) for value in data]
    flags = [plateau_test(value, null)["significant"] for value in data]
    outside = [rank for rank, state in enumerate(states, start=1) if state != "pass"]
    significant = [rank for rank, flag in enumerate(flags, start=1) if flag]

    assert set(states) <= {"pass", "inconclusive"}
    assert outside == [
        *range(1, per_tail + 1),
        *range(ranks - per_tail + 1, ranks + 1),
    ]
    assert significant == list(range(ranks - 2 * per_tail + 1, ranks + 1))
    assert len(outside) / ranks == pytest.approx(NULL_SIZE, abs=1e-15)
    assert len(significant) / ranks == pytest.approx(NULL_SIZE, abs=1e-15)


def test_the_rank_tests_at_their_boundaries() -> None:
    # The smallest two-sided p-value of n replicas is 2 / (n + 1), at most
    # the size of 0.05 only from 39 replicas: with 38 the stability check
    # never finds the data outside its null. At 39 the lowest rank has
    # p = 2 / 40 = 0.05, outside, and the second 4 / 40, inside; one-sided,
    # the second highest has 2 / 40, significant, and the third 3 / 40. At
    # 199 the fifth lowest rank has 10 / 200 = 0.05 and the sixth 12 / 200;
    # one-sided, the tenth highest has 10 / 200 and the eleventh 11 / 200.
    assert NULL_SIZE == 0.05
    assert KERNEL_REPLICAS == 199
    assert MINIMUM_REPLICAS == 39
    assert 2.0 / (MINIMUM_REPLICAS + 1) <= NULL_SIZE < 2.0 / MINIMUM_REPLICAS

    null, data = _ranked(38)

    assert all(stability_state(value, null) == "pass" for value in data)

    null, data = _ranked(39)

    assert rank_p_value(data[0], null, alternative="two_sided") == 0.05
    assert rank_p_value(data[1], null, alternative="two_sided") == 0.1
    assert stability_state(data[0], null) == "inconclusive"
    assert stability_state(data[1], null) == "pass"
    assert stability_state(data[-1], null) == "inconclusive"
    assert stability_state(data[-2], null) == "pass"
    assert plateau_test(data[-2], null)["p_value"] == 0.05
    assert plateau_test(data[-2], null)["significant"] is True
    assert plateau_test(data[-3], null)["significant"] is False

    null, data = _ranked(199)

    assert rank_p_value(data[4], null, alternative="two_sided") == 0.05
    assert rank_p_value(data[5], null, alternative="two_sided") == 0.06
    assert stability_state(data[4], null) == "inconclusive"
    assert stability_state(data[5], null) == "pass"
    assert stability_state(data[-5], null) == "inconclusive"
    assert stability_state(data[-6], null) == "pass"
    assert plateau_test(data[-10], null)["p_value"] == 0.05
    assert plateau_test(data[-10], null)["significant"] is True
    assert plateau_test(data[-11], null)["p_value"] == 0.055
    assert plateau_test(data[-11], null)["significant"] is False


# --- The stability check --------------------------------------------------------


def test_clean_skies_pass_and_halos_beyond_the_growth_do_not(scene) -> None:
    # The null is simulated by circulant embedding from the kernel of the
    # noise; the skies are made by convolution, an independent method. The
    # two-sided rank test finds a clean sky outside its null of 200 values at
    # 10 of the 201 ranks, 5 per cent of the time, and the change exceeds the
    # tolerance far less often (it has a standard deviation of about 0.03 in
    # this null), so at least 15 of 20 clean skies must pass: fewer happen
    # with probability 3e-4 at a rate of 5 per cent and 4e-3 at 8 per cent
    # (binomial). The halos, exponential
    # with a scale of 10 pixels and 0.5 sky scales at 20 pixels beyond the
    # edge of each source, add to the region at the growth of 20 pixels a
    # smooth variance that the region at 40 pixels barely holds, which lifts
    # its short-lag sum far beyond the tolerance: the check must not pass.
    regions, sources = scene
    null = _null_of_changes(regions, _noise_kernel(), np.random.default_rng(5))
    rng = np.random.default_rng(6)
    states = []

    for _ in range(SKIES):
        sky = _correlated_noise(rng, SQUARE_SIDE)
        change = stability_change(
            {growth: short_lag_sum(sky, regions[growth]) for growth in SKY_GROWTHS}
        )[0]
        states.append(stability_state(change, null))

    assert states.count("pass") >= 15, states

    ys, xs = np.mgrid[:SQUARE_SIDE, :SQUARE_SIDE]
    halos = np.zeros((SQUARE_SIDE, SQUARE_SIDE))

    for x, y, radius in sources:
        beyond = np.maximum(np.hypot(xs - x, ys - y) - radius, 0.0)
        halos += 0.5 * np.exp(-(beyond - 20.0) / 10.0)

    sky = _correlated_noise(rng, SQUARE_SIDE) + halos
    change = stability_change(
        {growth: short_lag_sum(sky, regions[growth]) for growth in SKY_GROWTHS}
    )[0]

    assert stability_state(change, null) != "pass"


def test_the_state_follows_the_tolerance_and_the_rank_test() -> None:
    # A null of 199 changes 0.001 apart, from -0.099 to 0.099, and the
    # tolerance of 0.10. A change of 0 lies in its middle (two-sided rank
    # p-value 1): it passes. One of 0.0985 lies above all but one of its
    # values (p = 2 x 2 / 200 = 0.02), and one of 0.1 above them all
    # (p = 0.01): outside, though within the tolerance, the bound included.
    # One of 0.2 is outside and beyond the tolerance: it fails. On the null
    # three times wider, 0.1 lies below 66 of its values (p = 2 x 67 / 200 =
    # 0.67) and passes, and 0.2 below 33 (p = 2 x 34 / 200 = 0.34): inside,
    # but beyond the tolerance.
    null = (np.arange(199) - 99) * 1.0e-3
    wide = 3.0 * null

    assert STABILITY_TOLERANCE == 0.10
    assert stability_state(0.0, null) == "pass"
    assert stability_state(0.0985, null) == "inconclusive"
    assert stability_state(-0.0985, null) == "inconclusive"
    assert stability_state(0.1, null) == "inconclusive"
    assert stability_state(0.2, null) == "fail"
    assert stability_state(0.1, wide) == "pass"
    assert stability_state(0.2, wide) == "inconclusive"
    assert rank_p_value(0.2, wide, alternative="two_sided") == pytest.approx(
        0.34, abs=1e-15
    )

    with pytest.raises(ValueError, match="two values"):
        stability_state(0.0, [0.1])

    with pytest.raises(ValueError, match="finite"):
        stability_state(math.nan, null)

    for size in (0.0, 1.0):
        with pytest.raises(ValueError, match=r"\(0, 1\)"):
            stability_state(0.0, null, size=size)


def test_the_change_compares_the_growth_of_the_sky_stage_with_the_largest() -> None:
    change, smallest = stability_change({10.0: 1.3, 20.0: 1.2, 40.0: 1.0})

    assert change == pytest.approx(0.2, abs=1e-15)
    assert smallest == pytest.approx(0.3, abs=1e-15)

    with pytest.raises(ValueError, match="growth of the sky stage"):
        stability_change({10.0: 1.0, 40.0: 1.0})

    with pytest.raises(ValueError, match="no meaning"):
        stability_change({10.0: 1.0, 20.0: 1.0, 40.0: 0.0})


# --- The plateau test -----------------------------------------------------------


def test_pure_noise_is_not_significant_and_a_field_is(scene) -> None:
    # The region at the largest growth, about 23 000 pixels. A field of
    # variance share 0.0125 and length 60 pixels lifts the plateau statistic
    # to about 0.004, with a scatter of 0.002 from sky to sky, against a null
    # of standard deviation 0.0005 (a simulated check of the same geometry),
    # so about 95 per cent of such skies are significant: at least 15 of 20
    # must be, which fails with probability 5e-4 at 94.5 per cent and 0.011
    # at 90. The one-sided rank test finds pure noise significant at the top
    # 10 of the 201 ranks of its null of 200 values, 5 per cent of the time:
    # at most 5 of 20 may be, which fails with probability 3e-4 at 5 per cent
    # and 4e-3 at 8 (binomial).
    regions, _ = scene
    region = regions[max(SKY_GROWTHS)]
    side = simulation_side((SQUARE_SIDE, SQUARE_SIDE))
    amplitude, _ = kernel_amplitude(_noise_kernel(), side)
    null = [
        plateau_statistic(sky, region)
        for sky in stationary_replicas(
            amplitude,
            (SQUARE_SIDE, SQUARE_SIDE),
            NULL_REPLICAS,
            np.random.default_rng(7),
        )
    ]
    rng = np.random.default_rng(8)
    variance = 0.0125
    noise_flags = []
    field_flags = []

    for _ in range(SKIES):
        noise = _correlated_noise(rng, SQUARE_SIDE)
        noise_flags.append(
            plateau_test(plateau_statistic(noise, region), null)["significant"]
        )
        noise_part = _correlated_noise(rng, SQUARE_SIDE)
        field_part = _exponential_field(rng, SQUARE_SIDE, 60.0)
        sky = math.sqrt(1.0 - variance) * noise_part + math.sqrt(variance) * field_part
        field_flags.append(
            plateau_test(plateau_statistic(sky, region), null)["significant"]
        )

    assert sum(noise_flags) <= 5, noise_flags
    assert sum(field_flags) >= 15, field_flags


def test_the_plateau_test_reads_its_null_one_sided_by_rank() -> None:
    # A null of 0, 1, ..., 99, so n + 1 = 101. A statistic of 96 lies at or
    # below 4 of its values: one-sided rank p-value 5 / 101 = 0.0495,
    # significant. One of 95 lies at or below 5: p = 6 / 101 = 0.0594, not
    # significant, although it exceeds the 95th percentile of the null, 94.05
    # (linear interpolation), which the record gives as a description only.
    null = np.arange(100.0)
    test = plateau_test(96.0, null)

    assert PLATEAU_PERCENTILE == 95.0
    assert test["significant"] is True
    assert test["p_value"] == pytest.approx(5.0 / 101.0, abs=1e-15)
    assert test["size"] == NULL_SIZE
    assert test["null_percentile"]["percentile"] == PLATEAU_PERCENTILE
    assert test["null_percentile"]["value"] == pytest.approx(94.05, abs=1e-12)
    assert test["null_sd"] == pytest.approx(np.std(null, ddof=1), abs=1e-12)
    assert test["z"] == pytest.approx((96.0 - 49.5) / np.std(null, ddof=1))

    beyond = plateau_test(95.0, null)

    assert beyond["significant"] is False
    assert beyond["p_value"] == pytest.approx(6.0 / 101.0, abs=1e-15)
    assert plateau_test(-1.0, null)["p_value"] == pytest.approx(1.0, abs=1e-15)

    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        plateau_test(96.0, null, size=1.5)


def test_the_plateau_statistic_is_the_sum_beyond_the_kernel_over_800() -> None:
    # The calibration records the sum of the same correlation over the same
    # 800 lags; the two agree within the rounding of the Fourier transforms.
    rng = np.random.default_rng(9)
    sky = _correlated_noise(rng, 200) + 0.1 * _exponential_field(rng, 200, 30.0)
    region = np.ones(sky.shape, dtype=bool)
    region[80:120, 60:150] = False

    for estimator in ("autocovariance", "field_separated"):
        metadata = calibrate_correlated_gaussian_noise(
            sky, region, estimator=estimator
        ).metadata

        assert plateau_statistic(sky, region) == pytest.approx(
            metadata["beyond_kernel_sum"] / 800.0, abs=1e-12
        )

    assert PLATEAU_LAGS == (9, 16)


# --- The simulated skies --------------------------------------------------------


def _products(sky: np.ndarray, reach: int) -> np.ndarray:
    """Return the mean product of the pixel pairs of a square at every lag up
    to ``reach`` along each axis, indexed ``[dy, dx]`` from ``-reach``: the
    autocovariance without the removal of a mean or a plane, which is
    unbiased for a field of zero mean."""
    height, width = sky.shape
    size = (height + reach + 1, width + reach + 1)
    power = np.real(np.fft.ifft2(np.abs(np.fft.fft2(sky, s=size)) ** 2))
    lags = np.arange(-reach, reach + 1)
    pairs = (height - np.abs(lags))[:, None] * (width - np.abs(lags))[None, :]

    return power[np.ix_(lags % size[0], lags % size[1])] / pairs


def _smooth_kernel() -> np.ndarray:
    """Return a correlation kernel that reaches lag 8: the autocorrelation of
    a Gaussian of width 2 pixels cut at 4 pixels, bitwise symmetric, with an
    exactly unit centre."""
    offsets = np.arange(-4, 5)
    weights = np.exp(-0.5 * (offsets[:, None] ** 2 + offsets[None, :] ** 2) / 4.0)
    kernel = convolve2d(weights, weights[::-1, ::-1])
    kernel = 0.5 * (kernel + kernel[::-1, ::-1])

    return kernel / kernel[8, 8]


def test_the_simulated_skies_have_the_declared_correlation() -> None:
    # The mean products over 200 skies of 128 pixels, against the kernel at
    # every lag up to 8 within 4.5 standard errors (one of 289 lags beyond
    # that with probability 2e-3 for Gaussian errors), and, with a field of
    # variance 0.0125 and length 16 pixels, the mean over the 800 lags of the
    # plateau against 0.0125 times the mean of exp(-r / 16) there, and the
    # variance against 1, within 4 standard errors. Nothing is clipped from
    # the embedding of this field on the grid of 256 pixels.
    shape = (128, 128)
    side = simulation_side(shape)
    kernel = _smooth_kernel()
    noise, record = kernel_amplitude(kernel, side)
    count = 200

    assert side == 256
    assert record["side"] == side

    samples = np.array(
        [
            _products(sky, 8)
            for sky in stationary_replicas(
                noise, shape, count, np.random.default_rng(12)
            )
        ]
    )
    error = samples.std(axis=0, ddof=1) / math.sqrt(count)

    assert np.max(np.abs(samples.mean(axis=0) - kernel) / error) <= 4.5

    variance = 0.0125
    length = 16.0
    field, field_record = exponential_amplitude(length, side)

    assert field_record["negative_share"] == 0.0
    assert field_record["variance_after_clipping"] == pytest.approx(1.0, abs=1e-12)

    lags = np.arange(-16, 17)
    larger = np.maximum(np.abs(lags[:, None]), np.abs(lags[None, :]))
    ring = (larger >= 9) & (larger <= 16)
    expected = variance * np.mean(
        np.exp(-np.hypot(lags[:, None], lags[None, :])[ring] / length)
    )
    plateau = []
    zero_lag = []

    for sky in stationary_replicas(
        noise,
        shape,
        count,
        np.random.default_rng(13),
        field_amplitude=field,
        field_variance=variance,
        noise_fraction=1.0 - variance,
    ):
        products = _products(sky, 16)
        plateau.append(np.mean(products[ring]))
        zero_lag.append(products[16, 16])

    plateau_error = np.std(plateau, ddof=1) / math.sqrt(count)
    zero_error = np.std(zero_lag, ddof=1) / math.sqrt(count)

    assert np.count_nonzero(ring) == 800
    assert abs(np.mean(plateau) - expected) <= 4.0 * plateau_error
    assert abs(np.mean(zero_lag) - 1.0) <= 4.0 * zero_error


def test_one_draw_gives_two_independent_skies_and_the_seed_fixes_them() -> None:
    # The real and the imaginary parts of one draw: their correlation over
    # 100 pairs of 64 x 64 white skies is zero within 4 standard errors of
    # 1 / sqrt(64 * 64 * 100).
    shape = (64, 64)
    side = simulation_side(shape)
    white = np.zeros((1, 1))
    white[0, 0] = 1.0
    amplitude, _ = kernel_amplitude(white, side)
    skies = list(
        stationary_replicas(amplitude, shape, 200, np.random.default_rng(21))
    )
    first = np.array(skies[0::2]).ravel()
    second = np.array(skies[1::2]).ravel()
    again = list(stationary_replicas(amplitude, shape, 3, np.random.default_rng(21)))

    assert abs(np.mean(first * second)) <= 4.0 / math.sqrt(first.size)
    assert len(again) == 3
    assert all(np.array_equal(a, b) for a, b in zip(again, skies[:3]))


def test_the_grid_of_a_finite_kernel_embeds_it_exactly() -> None:
    # Without a reach the grid holds twice the larger side, which the field
    # needs. With the reach of a finite kernel it holds the larger side plus
    # twice the reach, and the correlation that the amplitude embeds, the
    # inverse transform of its square times the size of the grid, is the
    # kernel at every lag of the square and zero beyond its reach, to
    # rounding; no eigenvalue is set to zero for this kernel, the
    # autocorrelation of real weights.
    shape = (64, 50)
    kernel = _smooth_kernel()
    reach = kernel.shape[0] // 2
    side = simulation_side(shape, reach=reach)

    assert simulation_side(shape) == next_fast_len(2 * 64)
    assert side == next_fast_len(64 + 2 * reach)

    amplitude, record = kernel_amplitude(kernel, side)
    embedded = np.real(np.fft.ifft2(amplitude**2 * side**2))
    # Every lag of the square, [dy, dx] from -(n - 1) to n - 1 along each axis.
    rows = np.arange(-(shape[0] - 1), shape[0])
    columns = np.arange(-(shape[1] - 1), shape[1])
    expected = np.zeros((rows.size, columns.size))
    middle_row, middle_column = shape[0] - 1, shape[1] - 1
    expected[
        middle_row - reach:middle_row + reach + 1,
        middle_column - reach:middle_column + reach + 1,
    ] = kernel

    assert record["negative_share"] == 0.0
    assert np.max(np.abs(embedded[np.ix_(rows % side, columns % side)] - expected)) <= (
        1e-12
    )

    for reach_value in (-1, True, 8.0):
        with pytest.raises(ValueError, match="reach"):
            simulation_side(shape, reach=reach_value)


# --- The Vecchia order ----------------------------------------------------------

DENSE_TOLERANCE = 1.0e-8
"""Largest relative difference between the factors and their dense
computation on the smooth kernel of :func:`_smooth_kernel`, set from a bound
on their rounding. The two computations reach ``u^T R u``, with ``u = Q t``,
through different sums, a dense product against Fourier transforms, so they
can differ by about its condition number, ``|u|^T |R| |u| / u^T R u``, times
the machine epsilon, 2.2e-16. The conditional variances of 2e-4 leave ``u``
rough: the condition number reaches 1.9e7 on the Sérsic templates and their
derivatives, and at most 4.2e4 on the constant and the Gaussians, a bound of
4.2e-9. The tolerance is twice the bound, rounded up. Measured, the two
computations differ by at most 4.9e-11 with Accelerate on macOS, by 1.0e-10
with OpenBLAS on Ubuntu in the case that failed the former tolerance of
1e-10, and by at most 1.3e-9 when the order of their sums and the grid of the
transforms are drawn at random, 200 draws per case. Of the errors of the
computation tried, the subtlest, ``W`` in place of ``W^T``, moves every factor
by at least 2e-7."""

SKY_DENSE_TOLERANCE = 1.0e-12
"""Largest relative difference between the factors and their dense
computation on the kernels of :func:`_sky_like_kernels`, whose conditional
variances stay far from zero: rounding only."""

DIFFUSE_FACTORS = {24: 1.548, 48: 1.294, 64: 1.157, 96: 0.930}
"""Factors of the constant template on 128 x 128 valid pixels under the
diffuse kernel, 0.01 at every lag up to 8 but the centre, by order: an
independent computation of the same quantities, through the exact correlated
likelihood and its correlation operator, gave 1.5484, 1.2942, 1.1566 and
0.9301."""

DIFFUSE_TOLERANCE = 0.01
"""Largest difference from :data:`DIFFUSE_FACTORS`."""


def _dense_factors(
    mask, kernel, templates, factorization, *, correlation=None
) -> dict[str, float]:
    """Return the factors from dense matrices applied in turn: ``T = I - W``
    from the arrays of the factorization, row by row, then ``D^-1`` and
    ``T^T``, never forming the precision ``T^T D^-1 T``, and the exact
    correlation of the valid pixels, read ``[dy, dx]`` from ``correlation``,
    the kernel by default."""
    values_of_correlation = kernel if correlation is None else correlation
    rows, columns = np.nonzero(~mask)
    size = rows.size
    half = values_of_correlation.shape[0] // 2
    dy = rows[:, None] - rows[None, :]
    dx = columns[:, None] - columns[None, :]
    near = (np.abs(dy) <= half) & (np.abs(dx) <= half)
    exact = np.zeros((size, size))
    exact[near] = values_of_correlation[dy[near] + half, dx[near] + half]
    weights = np.zeros((size, size))
    indptr = factorization.neighbor_indptr

    for row in range(size):
        for link in range(indptr[row], indptr[row + 1]):
            weights[row, factorization.neighbor_indices[link]] = (
                factorization.weights[link]
            )

    step = np.eye(size) - weights
    variances = factorization.conditional_variances
    factors = {}

    for name, template in templates.items():
        innovation = step @ template[~mask]
        scaled = innovation / variances
        response = step.T @ scaled
        factors[name] = math.sqrt(
            (response @ exact @ response) / (innovation @ scaled)
        )

    return factors


def _small_domains() -> list[np.ndarray]:
    """Return a fully valid domain of 24 x 24 pixels and the same with a few
    excluded pixels: a block, a piece of a row and two single pixels."""
    valid = np.zeros((24, 24), dtype=bool)
    holes = valid.copy()
    holes[5:8, 10:13] = True
    holes[12, 0:6] = True
    holes[15, 3] = True
    holes[20, 20] = True

    return [valid, holes]


ANISOTROPIC_WEIGHTS = np.array(
    [[0.02, 0.05, 0.02], [0.15, 0.44, 0.15], [0.02, 0.05, 0.02]]
)
"""The weights of a resampling wider along x, the columns, than along y: its
correlation at one pixel along x is 0.136 / 0.2452 = 0.555 and along y
0.056 / 0.2452 = 0.228 (sums of products of the weights, by hand)."""


def _resampling_kernel(weights: np.ndarray) -> np.ndarray:
    """Return the correlation kernel, 17 x 17, of a resampling by 3 x 3
    weights: their autocorrelation, bitwise symmetric, with an exactly unit
    centre."""
    kernel = np.zeros((17, 17))
    kernel[6:11, 6:11] = convolve2d(weights, weights[::-1, ::-1])
    kernel = 0.5 * (kernel + kernel[::-1, ::-1])

    return kernel / kernel[8, 8]


def _sky_like_kernels() -> list[np.ndarray]:
    """Return three kernels of the kinds a sky gives: a plateau of 0.01 at
    every lag up to 8 but the centre, the correlation of a resampling by a
    3 x 3 kernel, and that of the anisotropic resampling of
    :data:`ANISOTROPIC_WEIGHTS`. Their conditional variances stay far from
    zero, so a dense computation keeps nearly all its digits; a kernel as
    smooth as :func:`_smooth_kernel` leaves conditional variances of 2e-4."""
    plateau = np.full((17, 17), 0.01)
    plateau[8, 8] = 1.0
    weights = np.array([[0.03, 0.11, 0.03], [0.11, 0.44, 0.11], [0.03, 0.11, 0.03]])

    return [
        plateau,
        _resampling_kernel(weights),
        _resampling_kernel(ANISOTROPIC_WEIGHTS),
    ]


def test_the_factors_equal_their_dense_computation() -> None:
    # The dense computation applies T, D^-1 and T^T in turn. Forming the
    # precision instead loses about 1e-10 to cancellation on the smooth
    # kernel, which is why the reference never forms it. The two computations
    # still round u^T R u in their own orders, so on the smooth kernel the
    # tolerance follows from its condition number, as DENSE_TOLERANCE states.
    templates = order_templates((24, 24), 11.3, 12.6)
    cases = [(_smooth_kernel(), DENSE_TOLERANCE)] + [
        (kernel, SKY_DENSE_TOLERANCE) for kernel in _sky_like_kernels()
    ]

    for kernel, tolerance in cases:
        for mask in _small_domains():
            factors, factorization = order_factors(
                mask, kernel, templates, max_neighbors=24
            )
            dense = _dense_factors(mask, kernel, templates, factorization)

            assert list(factors) == list(templates)

            for name in templates:
                assert factors[name] == pytest.approx(dense[name], rel=tolerance)


def test_the_factors_read_the_correlation_along_x_and_along_y() -> None:
    # The anisotropic kernel holds its correlation at one pixel along x in
    # [8, 9] and along y in [9, 8], as the sums of products of its weights
    # give by hand. Read transposed, its correlation would move the dense
    # factors by far more than the tolerance, so the dense test tells the
    # two axes apart, and the factors follow the reading [dy, dx].
    kernel = _sky_like_kernels()[2]
    templates = order_templates((24, 24), 11.3, 12.6)

    assert kernel[8, 9] == pytest.approx(0.136 / 0.2452, rel=1e-12)
    assert kernel[9, 8] == pytest.approx(0.056 / 0.2452, rel=1e-12)

    for mask in _small_domains():
        factors, factorization = order_factors(
            mask, kernel, templates, max_neighbors=24
        )
        right = _dense_factors(mask, kernel, templates, factorization)
        swapped = _dense_factors(
            mask, kernel, templates, factorization, correlation=kernel.T
        )

        assert max(abs(swapped[name] / right[name] - 1.0) for name in templates) > (
            1e-6
        )

        for name in templates:
            assert factors[name] == pytest.approx(right[name], rel=SKY_DENSE_TOLERANCE)


def test_the_factorization_of_the_factors_is_the_one_the_likelihood_builds() -> None:
    kernel = _smooth_kernel()
    mask = _small_domains()[1]
    templates = order_templates(mask.shape, 11.3, 12.6)
    _, factorization = order_factors(mask, kernel, templates, max_neighbors=24)
    direct = build_vecchia_factorization(mask, kernel, max_neighbors=24)

    for name in (
        "valid_flat_indices",
        "neighbor_indptr",
        "neighbor_indices",
        "weights",
        "conditional_variances",
    ):
        assert np.array_equal(getattr(factorization, name), getattr(direct, name))

    for name in (
        "image_shape",
        "max_neighbors",
        "correlation_logdet",
        "correlation_kernel_sha256",
        "valid_mask_sha256",
        "n_unique_patterns",
        "min_conditional_variance",
    ):
        assert getattr(factorization, name) == getattr(direct, name)


def test_the_diffuse_kernel_reproduces_the_factors_of_the_constant() -> None:
    kernel = np.full((17, 17), 0.01)
    kernel[8, 8] = 1.0
    mask = np.zeros((128, 128), dtype=bool)
    templates = {"constant": np.ones(mask.shape)}

    assert tuple(DIFFUSE_FACTORS) == VECCHIA_ORDERS

    for order, expected in DIFFUSE_FACTORS.items():
        factors, _ = order_factors(mask, kernel, templates, max_neighbors=order)

        assert factors["constant"] == pytest.approx(expected, abs=DIFFUSE_TOLERANCE)


def test_the_lower_bound_on_the_kernel_stops_the_diffuse_kernel() -> None:
    # The diffuse kernel of DIFFUSE_FACTORS on 128 x 128 valid pixels, with
    # the constant template alone and the kernel as its own replica. Its
    # factor falls from 1.548 at 24 to 0.930 at 96: above 1.05 at the first
    # three orders, and at 96 below 1.05 but also below 1 / 1.05 = 0.952, so
    # the fit would report widths 7.5 per cent too wide. A bound above alone
    # chose 96; with the bounds on both sides no order passes, and at 96 the
    # lower bound alone stops it. With a tolerance of 1.10 the factor at 96
    # lies within [1 / 1.10, 1.10] while those of the lower orders stay above
    # 1.10, so the same kernel chooses 96, and the record holds the smallest
    # and the largest factor of every order tried. The factors of the record
    # and of the message are those of order_factors, compared exactly; the
    # factor at 96 lies 0.022 below 1 / 1.05 and 0.021 above 1 / 1.10,
    # margins far above its rounding.
    kernel = np.full((17, 17), 0.01)
    kernel[8, 8] = 1.0
    mask = np.zeros((128, 128), dtype=bool)
    templates = {"constant": np.ones(mask.shape)}
    factors, _ = order_factors(mask, kernel, templates, max_neighbors=96)
    last = factors["constant"]

    assert last == pytest.approx(DIFFUSE_FACTORS[96], abs=DIFFUSE_TOLERANCE)
    assert f"{last:.4f}".startswith("0.930")
    assert last <= VECCHIA_TOLERANCE
    assert last < 1.0 / VECCHIA_TOLERANCE

    with pytest.raises(ValueError, match="No Vecchia order passes") as stop:
        choose_vecchia_order(mask, kernel, templates, [kernel])

    message = str(stop.value)
    wider = 1.10
    order, record, _ = choose_vecchia_order(
        mask, kernel, templates, [kernel], tolerance=wider
    )

    assert 1.0 / wider <= last
    assert order == VECCHIA_ORDERS[-1] == 96
    assert list(record["orders"]) == [str(value) for value in VECCHIA_ORDERS]

    for name, entry in record["orders"].items():
        values = list(entry["factors"].values())
        side = "below 1/1.05" if name == "96" else "above 1.05"

        assert entry["smallest"] == min(values)
        assert entry["largest"] == max(values)
        assert entry["passes"] is (name == "96")
        assert (
            f"order {name}: constant {entry['factors']['constant']:.4f}; the kernel "
            f"has factors {side}; share of the accepted replica kernels not tried"
        ) in message

    chosen = record["orders"]["96"]

    assert chosen["factors"]["constant"] == last
    assert chosen["replica_smallest"] == chosen["replica_largest"] == [last]
    assert chosen["replica_share"] == 1.0
    assert "would report them wider" in message


def _order_domain_of_the_tests():
    """Return the white kernel, a mask of 16 x 16 pixels with a block left
    out, and its templates."""
    white = np.zeros((17, 17))
    white[8, 8] = 1.0
    mask = np.zeros((16, 16), dtype=bool)
    mask[3:5, 3:9] = True

    return white, mask, order_templates(mask.shape, 7.5, 8.2)


def test_the_first_order_that_passes_on_the_kernel_and_its_replicas() -> None:
    # Without correlation the factorization is exact at every order, and
    # every factor is 1 up to rounding.
    white, mask, templates = _order_domain_of_the_tests()
    order, record, seconds = choose_vecchia_order(
        mask, white, templates, [white, white]
    )
    entry = record["orders"][str(order)]

    assert order == VECCHIA_ORDERS[0]
    assert record["chosen"] == order
    assert record["accepted_share"] == ORDER_ACCEPTED_SHARE
    assert entry["replica_share"] == 1.0
    assert entry["replicas_accepted"] == entry["replicas_passed"] == 2
    assert set(seconds) == {f"build_{order}", f"replicas_{order}"}

    for value in entry["factors"].values():
        assert value == pytest.approx(1.0, abs=1e-12)


def test_the_share_of_an_order_counts_its_accepted_replica_kernels() -> None:
    # A replica kernel that its estimator rejected, given as None, or that the
    # factorization refuses, here one whose zero-lag correlation is not
    # exactly 1, leaves the denominator of the share and is counted apart;
    # at least half of the replica kernels must be accepted. The plateau
    # kernel, 0.01 at every lag up to 8 but the centre, is accepted and fails
    # the tolerance at the orders 24 and 48 on this domain, so one of two
    # accepted kernels passes there: a share of 0.5, which no order reaches
    # 0.9 with, where the share over all four kernels would be 0.25.
    white, mask, templates = _order_domain_of_the_tests()
    refused = white.copy()
    refused[8, 8] = 1.0 + 1.0e-9
    plateau = np.full((17, 17), 0.01)
    plateau[8, 8] = 1.0
    order, record, _ = choose_vecchia_order(
        mask, white, templates, [white, None, white, refused]
    )
    entry = record["orders"][str(order)]

    assert ORDER_ACCEPTED_SHARE == 0.5
    assert order == VECCHIA_ORDERS[0]
    assert entry["replica_share"] == 1.0
    assert (entry["replicas"], entry["replicas_accepted"]) == (4, 2)
    assert (entry["replicas_rejected"], entry["replicas_refused"]) == (1, 1)
    assert entry["rejected_replicas"] == [1]
    assert entry["refused_replicas"] == [3]
    assert "exactly unit" in entry["refusal_messages"][0]
    assert entry["replica_largest"][1] is None
    assert entry["replica_largest"][3] is None

    with pytest.raises(ValueError, match="accepted replica kernels are 1 of 3") as stop:
        choose_vecchia_order(mask, white, templates, [None, white, refused])

    assert "rejected 1, at the positions [0]" in str(stop.value)
    assert "refused 1, at the positions [2]" in str(stop.value)
    assert "exactly unit" in str(stop.value)

    orders = (24, 48)

    for tried in orders:
        factors, _ = order_factors(mask, plateau, templates, max_neighbors=tried)

        assert max(factors.values()) > VECCHIA_TOLERANCE

    with pytest.raises(ValueError, match="No Vecchia order passes") as stop:
        choose_vecchia_order(
            mask, white, templates, [white, plateau, None, None], orders=orders
        )

    for tried in orders:
        assert f"order {tried}: constant 1.0000" in str(stop.value)

    assert str(stop.value).count("share of the accepted replica kernels 0.50") == 2


def _band_limited_kernel(sigma: float) -> np.ndarray:
    """Return the correlation kernel, 17 x 17, of a resampling by a 9 x 9
    Gaussian of width ``sigma`` pixels: its autocorrelation, bitwise
    symmetric, with an exactly unit centre."""
    rows, columns = np.mgrid[-4:5, -4:5]
    weights = np.exp(-0.5 * (columns * columns + rows * rows) / sigma**2)
    kernel = convolve2d(weights, weights[::-1, ::-1])
    kernel = 0.5 * (kernel + kernel[::-1, ::-1])
    kernel = 0.5 * (kernel + kernel.T)

    return kernel / kernel[8, 8]


def test_a_replica_kernel_passes_on_the_upper_bound_alone() -> None:
    # The white kernel of the fit is exact at every order, so it passes on
    # both sides at every order. Its replica is the kernel of a resampling by
    # a Gaussian of width 1 pixel, of sum 12.6, whose factors on the domain of
    # these tests lie in [0.872, 1.116] at 24, [0.921, 1.0004] at 48 and
    # [0.961, 1.037] at 64, as order_factors gives them. At 24 its largest
    # factor exceeds 1.05: the share is 0, and 24 is not chosen. At 48 its
    # smallest factor lies below 1 / 1.05 = 0.952 and its largest within
    # 1.05: a replica kernel passes on the upper bound alone, so the share is
    # 1 and 48 is chosen, with the smallest factor of the replica recorded.
    # Judged on both sides the replica would pass first at 64, where its
    # factors lie within [1 / 1.05, 1.05], and judged on no side at 24: the
    # order 48 tells the rule apart from both. The margins from the bounds,
    # at least 0.008, are far above the rounding of the factors.
    white, mask, templates = _order_domain_of_the_tests()
    replica = _band_limited_kernel(1.0)
    order, record, _ = choose_vecchia_order(mask, white, templates, [replica])
    first = record["orders"][str(VECCHIA_ORDERS[0])]
    entry = record["orders"][str(order)]
    factors, _ = order_factors(mask, replica, templates, max_neighbors=48)

    assert replica[8, 8] == 1.0
    assert np.array_equal(replica, replica[::-1, ::-1])
    assert order == 48
    assert first["passes"] is True
    assert entry["passes"] is True
    assert first["replica_share"] == 0.0
    assert first["replica_largest"][0] > VECCHIA_TOLERANCE
    assert entry["replica_share"] == 1.0
    assert entry["replicas_passed"] == entry["replicas_accepted"] == 1
    assert entry["replica_smallest"] == [min(factors.values())]
    assert entry["replica_largest"] == [max(factors.values())]
    assert entry["replica_smallest"][0] < 1.0 / VECCHIA_TOLERANCE
    assert entry["replica_largest"][0] <= VECCHIA_TOLERANCE

    for value in (first, entry):
        assert value["smallest"] == pytest.approx(1.0, abs=1e-12)
        assert value["largest"] == pytest.approx(1.0, abs=1e-12)

    factors, _ = order_factors(mask, replica, templates, max_neighbors=64)

    assert 1.0 / VECCHIA_TOLERANCE <= min(factors.values())
    assert max(factors.values()) <= VECCHIA_TOLERANCE

    # A tolerance below 1 would leave no factor within [1 / t, t].
    with pytest.raises(ValueError, match="at least 1"):
        choose_vecchia_order(mask, white, templates, [white], tolerance=0.99)


def test_a_note_ends_the_stop_of_the_order() -> None:
    # The kernel of a resampling by a Gaussian of width 1 pixel fails at 24
    # on the domain of these tests, its factors within [0.872, 1.116]: with
    # that order alone the stage stops, and the note of the caller ends the
    # message, after the rest of it, unchanged.
    _, mask, templates = _order_domain_of_the_tests()
    kernel = _band_limited_kernel(1.0)
    note = "The kernel sum is 12.564, on a sky region of 100000 pixels."

    with pytest.raises(ValueError, match="No Vecchia order passes") as plain:
        choose_vecchia_order(mask, kernel, templates, [kernel], orders=(24,))

    with pytest.raises(ValueError, match="No Vecchia order passes") as noted:
        choose_vecchia_order(
            mask, kernel, templates, [kernel], orders=(24,), note=note
        )

    assert str(plain.value).endswith("with the orders tried.")
    assert str(noted.value) == f"{plain.value} {note}"


# --- The block bootstrap --------------------------------------------------------


def test_the_block_bootstrap_of_white_noise_gives_its_analytic_spread() -> None:
    # On white noise the estimates of the correlation at different lags of a
    # half plane are uncorrelated, each of variance 1 / N(h) for N(h) pairs,
    # and the kernel sum counts each twice: its standard deviation is
    # 2 sqrt(sum over the 144 lags of a half plane of 1 / N(h)), with the
    # pairs that cross the edge of a block left out. The bootstrap of 64
    # blocks and 200 resamples scatters by about 10 per cent about it: it
    # must lie within 30 per cent.
    side = 512
    sky = np.random.default_rng(31).standard_normal((side, side))
    region = np.ones(sky.shape, dtype=bool)
    result = block_bootstrap(sky, region, np.random.default_rng(32))
    lags = np.arange(-8, 9)
    pairs = 64 * np.outer(64 - np.abs(lags), 64 - np.abs(lags))
    half = [(dy, dx) for dy in range(9) for dx in range(-8, 9) if dy > 0 or dx > 0]
    analytic = 2.0 * math.sqrt(sum(1.0 / pairs[dy + 8, dx + 8] for dy, dx in half))

    assert len(half) == 144
    assert result["computed"] is True
    assert result["blocks"] == 64
    assert 0.7 * analytic <= result["sd"] <= 1.3 * analytic


def test_the_block_bootstrap_leaves_out_sparse_blocks_and_follows_its_seed() -> None:
    sky = np.random.default_rng(33).standard_normal((200, 200))
    region = np.zeros(sky.shape, dtype=bool)
    region[:, :130] = True
    region[0:5, 190:200] = True
    first = block_bootstrap(sky, region, np.random.default_rng(34))
    second = block_bootstrap(sky, region, np.random.default_rng(34))

    # Blocks of 64 pixels from the first row and column. The region holds
    # the first 130 columns and a corner piece of 5 x 10 pixels: the blocks
    # of the first two columns of blocks, four each (the last of 8 rows),
    # hold at least 200 pixels of it; those of the third hold 2 of its
    # columns, at most 138 pixels with the corner, and the last 40 pixels of
    # the corner lie in the fourth: they are left out.
    assert first["blocks"] == 8
    assert first == second

    alone = np.zeros(sky.shape, dtype=bool)
    alone[:64, :64] = True

    assert block_bootstrap(sky, alone, np.random.default_rng(1))["computed"] is False


# --- The kernel that the fit uses -----------------------------------------------


def test_a_region_too_thin_for_the_field_is_recorded_as_rejected() -> None:
    # A strip of 40 rows holds no pixel pair at the lags of 48 rows that the
    # field-separated estimator reads, and enough pairs up to lag 16.
    sky = _correlated_noise(np.random.default_rng(41), 300)
    region = np.zeros(sky.shape, dtype=bool)
    region[100:140, :] = True
    calibrations, records = calibrate_both_estimators(sky, region)

    assert records["autocovariance"]["status"] == "accepted"
    assert calibrations["autocovariance"] is not None
    assert records["field_separated"]["status"] == "rejected"
    assert calibrations["field_separated"] is None
    assert "no pixel pair" in records["field_separated"]["message"]
    json.dumps(records, allow_nan=False)


def test_the_rule_chooses_the_kernel_and_stops_on_a_rejected_one() -> None:
    accepted = {"status": "accepted", "metadata": {}}
    field_refused = {
        "autocovariance": accepted,
        "field_separated": {"status": "rejected", "message": "Field refused."},
    }
    autocovariance_refused = {
        "autocovariance": {"status": "rejected", "message": "Kernel refused."},
        "field_separated": accepted,
    }

    assert choose_kernel("pass", False, field_refused) == ("autocovariance", ())
    assert choose_kernel("fail", True, autocovariance_refused) == (
        "field_separated",
        ("stability", "plateau"),
    )
    assert choose_kernel("pass", True, autocovariance_refused) == (
        "field_separated",
        ("plateau",),
    )

    for state in ("fail", "inconclusive", "not_computable"):
        with pytest.raises(ValueError, match="trigger: stability") as stop:
            choose_kernel(state, False, field_refused, remedy="Open more sky.")

        assert "Field refused." in str(stop.value)
        assert "autocovariance estimator accepted its kernel" in str(stop.value)
        assert "Open more sky." in str(stop.value)

    with pytest.raises(ValueError, match="trigger: none") as stop:
        choose_kernel("pass", False, autocovariance_refused)

    assert "Kernel refused." in str(stop.value)
    assert "field-separated estimator accepted its kernel" in str(stop.value)


# --- The stage ------------------------------------------------------------------

CENTRE = (300.27, 299.87)
"""The target position of the 601-pixel scene, near the pixel (300, 300)."""

NEIGHBOUR = (25, -20)
"""Offset, in pixels, of the compact neighbour from the target position,
inside the cutout."""

ORDER_KERNELS = 2
"""Replica kernels of the order in the runs of the stage."""


def _sersic(shape, x0, y0, *, level=15.0, re=8.0, n=1.0, q=0.8, theta=0.4):
    """Return a Sérsic galaxy of ``level`` sky scales at ``re``, noise-free."""
    radius, _ = Ellipse(x0=x0, y0=y0, q=q, theta=theta).coordinates(shape)
    b = gammaincinv(2.0 * n, 0.5)

    return level * np.exp(-b * ((radius / re) ** (1.0 / n) - 1.0))


def _galaxy(seed=1, centre=CENTRE):
    """Return a 601-pixel scene: an exponential galaxy, a compact neighbour
    and noise of unit scale."""
    shape = (601, 601)
    image = _sersic(shape, *centre)
    neighbour = (centre[0] + NEIGHBOUR[0], centre[1] + NEIGHBOUR[1])
    image += _sersic(shape, *neighbour, level=20.0, re=2.0)

    return image + np.random.default_rng(seed).normal(0.0, 1.0, shape)


def _stages(tmp_path: Path, image, position=CENTRE, *, name="image.fits", **cutout):
    """Write ``image`` and run the stages up to the fitting mask."""
    path = tmp_path / name
    fits.PrimaryHDU(np.asarray(image, np.float32)).writeto(path)
    opened = open_image(path, project_root=tmp_path)
    target = resolve_target(opened, {"x": position[0], "y": position[1]})
    settings = {"mode": "auto", **cutout}
    made = resolve_cutout(opened, target, **settings)
    excluded = excluded_pixels(opened, made)
    sky = measure_sky(opened, made, excluded)

    return opened, made, excluded, sky, fitting_mask(made, excluded, sky)


@pytest.fixture(scope="module")
def stages(tmp_path_factory):
    """The products of the stages before the noise on the scene."""
    opening.forget_kept_headers()
    products = _stages(tmp_path_factory.mktemp("scene"), _galaxy())
    opening.forget_kept_headers()

    return products


@pytest.fixture(scope="module")
def noise(stages):
    """The noise stage on the scene, with the fewest simulated skies."""
    return measure_noise(
        *stages, replicas=MINIMUM_REPLICAS, order_replicas=ORDER_KERNELS
    )


def test_the_region_rebuilt_at_the_growth_of_the_sky_stage_is_the_sky_region(
    stages, noise
) -> None:
    opened, made, excluded, sky, _ = stages
    left_out = opened.no_data | excluded.zeros
    rebuilt = region_at_growth(
        made.detection.labels,
        left_out,
        made.ellipse,
        made.noise_radius,
        growth=MASK_GROWTH_PIXELS,
    )
    rebuilt = (rebuilt & ~excluded.pixels)[sky.box.slices]
    rebuilt &= ~sky.region_negative_outliers & ~sky.spikes

    assert made.curated is None
    assert np.array_equal(rebuilt, sky.region)
    assert noise.stability["pixels"]["20"] == int(np.count_nonzero(sky.region))
    assert (
        noise.stability["pixels"]["10"]
        >= noise.stability["pixels"]["20"]
        >= noise.stability["pixels"]["40"]
    )


def test_the_stage_takes_only_the_products_of_the_same_image(
    stages, tmp_path
) -> None:
    opened, made, excluded, sky, mask = stages
    shifted = np.array(sky.region, copy=True)
    shifted[np.flatnonzero(shifted.ravel())[0] // shifted.shape[1], :] = False
    moved = dataclasses.replace(sky, region=shifted)

    with pytest.raises(ValueError, match="do not belong together"):
        measure_noise(opened, made, excluded, moved, mask)

    opening.forget_kept_headers()
    other = _stages(tmp_path, _galaxy(seed=2), name="other.fits")
    opening.forget_kept_headers()

    with pytest.raises(ValueError, match="another cutout or other excluded"):
        measure_noise(opened, made, excluded, other[3], mask)

    with pytest.raises(ValueError, match="fitting mask was made from another"):
        measure_noise(opened, made, excluded, sky, other[4])

    with pytest.raises(ValueError, match="other pixels"):
        measure_noise(opened, other[1], excluded, sky, mask)

    with pytest.raises(TypeError, match="Sky"):
        measure_noise(opened, made, excluded, sky.product(), mask)

    with pytest.raises(TypeError, match="FittingMask"):
        measure_noise(opened, made, excluded, sky, mask.product())


def test_the_settings_are_checked_first(stages) -> None:
    for settings, words in (
        ({"replicas": MINIMUM_REPLICAS - 1}, "at least"),
        ({"replicas": float(MINIMUM_REPLICAS)}, "at least"),
        ({"order_replicas": 0}, "replica kernels"),
        (
            {"replicas": MINIMUM_REPLICAS, "order_replicas": MINIMUM_REPLICAS + 1},
            "replica kernels",
        ),
        ({"seed": -1}, "seed"),
        ({"seed": True}, "seed"),
    ):
        with pytest.raises(ValueError, match=words):
            measure_noise(*stages, **settings)


def test_both_kernels_rejected_stop_the_stage_at_once(stages, monkeypatch) -> None:
    calls = []

    def refuse(image, mask, *, estimator):
        calls.append(estimator)
        raise ValueError(f"The {estimator} estimator refuses this sky.")

    monkeypatch.setattr(noise_stage, "calibrate_correlated_gaussian_noise", refuse)

    with pytest.raises(ValueError, match="Both estimators") as stop:
        measure_noise(*stages, replicas=MINIMUM_REPLICAS)

    assert "The autocovariance estimator refuses this sky." in str(stop.value)
    assert "The field_separated estimator refuses this sky." in str(stop.value)
    assert calls == list(ESTIMATORS)


def test_the_stage_gives_a_product_that_round_trips(stages, noise, tmp_path) -> None:
    _, _, _, sky, mask = stages
    record = dict(noise.record)

    assert isinstance(noise, Noise)
    assert noise.estimator in ESTIMATORS
    assert np.array_equal(noise.kernel, noise.kernels[noise.estimator])
    assert not noise.kernel.flags.writeable
    assert noise.field_widths_mandatory == bool(noise.trigger)
    assert (noise.estimator == "field_separated") == bool(noise.trigger)
    assert noise.kernel_sum == pytest.approx(float(np.sum(noise.kernel)), abs=1e-12)
    assert noise.kernel_sum_sd > 0.0
    assert noise.vecchia_order in VECCHIA_ORDERS
    assert noise.vecchia_factor <= noise_stage.VECCHIA_TOLERANCE
    assert noise.vecchia_replica_share >= noise_stage.ORDER_SHARE
    assert noise.sky_scale == sky.scale
    assert noise.sky_identity == sky.identity
    assert noise.mask_identity == mask.identity
    assert noise.stability["state"] in noise_stage.STABILITY_STATES
    assert noise.stability["null"]["replicas"] == MINIMUM_REPLICAS
    assert noise.stability["null"]["percentiles"] == list(NULL_RANGE)
    assert noise.stability["null"]["range_use"] == "descriptive only"
    assert noise.plateau["replicas"] == MINIMUM_REPLICAS
    assert record["settings"] == {
        "replicas": MINIMUM_REPLICAS,
        "order_replicas": ORDER_KERNELS,
        "seed": noise_stage.NOISE_SEED,
        "rule": rule(),
    }
    assert record["statement"]["fixed_inputs"] == noise_stage.FIXED_INPUTS
    assert list(record["warnings"]) == list(noise.warnings)
    json.dumps(record, allow_nan=False)

    # The durations lie outside the record and the representation.
    assert "seconds" not in record
    assert "seconds" not in repr(noise)
    assert {
        "calibrations",
        "replicas_with_field",
        "replicas_without_field",
        "block_bootstrap",
        f"order_build_{noise.vecchia_order}",
        f"order_replicas_{noise.vecchia_order}",
        "order_total",
        "total",
    } <= set(noise.seconds)
    assert all(
        isinstance(value, float) and value >= 0.0 for value in noise.seconds.values()
    )

    # The states follow the recorded rank p-values.
    stability = noise.stability
    inside = stability["p_value"] > NULL_SIZE
    small = abs(stability["change"]) <= STABILITY_TOLERANCE

    if small and inside:
        expected = "pass"
    elif not small and not inside:
        expected = "fail"
    else:
        expected = "inconclusive"

    assert stability["size"] == noise.plateau["size"] == NULL_SIZE
    assert 0.0 < stability["p_value"] <= 1.0
    assert stability["state"] == expected
    assert noise.plateau["significant"] == (noise.plateau["p_value"] <= NULL_SIZE)

    # The checks of the model of the simulated skies, against the record.
    checks = record["model_checks"]
    against = checks["data_against_simulated_skies"]
    bias = checks["field_separated_bias"]
    spreads = record["uncertainty"]["estimators"]

    assert "judge nothing" in checks["what"]
    assert against["computed"] is True
    assert against["field_simulated"] is True
    assert against["lags"] == 800
    assert against["kernel_sum"]["data"] == (
        record["calibrations"]["autocovariance"]["metadata"]["kernel_sum"]
    )
    assert against["plateau"]["data"] == pytest.approx(
        record["plateau"]["statistic"], abs=1e-12
    )
    assert against["kernel_sum"]["null_mean"] == pytest.approx(
        spreads["autocovariance"]["replica_mean"], rel=1e-12
    )

    for name in ("kernel_sum", "plateau"):
        placed = against[name]

        assert placed["replicas"] == spreads["autocovariance"]["replicas_accepted"]
        assert 0.0 < placed["p_value"] <= 1.0
        assert placed["z"] == pytest.approx(
            (placed["data"] - placed["null_mean"]) / placed["null_sd"], rel=1e-12
        )

    assert bias["computed"] is True
    assert bias["replica_mean"] == spreads["field_separated"]["replica_mean"]
    assert bias["simulated_kernel_sum"] == pytest.approx(
        float(np.sum(noise.kernels["field_separated"])), rel=1e-12
    )
    assert bias["bias"] == pytest.approx(
        bias["replica_mean"] - bias["simulated_kernel_sum"], abs=1e-15
    )
    assert bias["relative_bias"] == pytest.approx(
        bias["bias"] / bias["simulated_kernel_sum"], rel=1e-12
    )

    # The noise of the scene is white, so the first order passes and the
    # stage warns of nothing about the order. The fit of the products builds
    # the order chosen, so the block of the order holds exactly the keys of
    # the choice of the stage, nothing about another order of the fit, and
    # no key of the rule gives a number of neighbours.
    assert record["order"]["replica_kernels_estimator"] == noise.estimator
    assert noise.vecchia_order == record["order"]["chosen"] == 24
    assert not [warning for warning in noise.warnings if "Vecchia" in warning]
    assert set(record["order"]) == {
        "orders",
        "chosen",
        "tolerance",
        "share",
        "accepted_share",
        "factorization",
        "domain",
        "templates",
        "replica_kernels",
        "replica_kernels_estimator",
    }
    assert not [key for key in record["settings"]["rule"] if "neighbo" in key]

    # Every order tried records the smallest and the largest factor of the
    # templates on the kernel, and the order chosen lies within the bounds on
    # both sides; its replica kernels record theirs, None for a kernel not
    # accepted.
    for entry in record["order"]["orders"].values():
        values = list(entry["factors"].values())

        assert entry["smallest"] == min(values)
        assert entry["largest"] == max(values)

    chosen = record["order"]["orders"][str(noise.vecchia_order)]

    assert chosen["passes"] is True
    assert 1.0 / VECCHIA_TOLERANCE <= chosen["smallest"]
    assert chosen["largest"] == noise.vecchia_factor
    assert len(chosen["replica_smallest"]) == ORDER_KERNELS
    assert len(chosen["replica_largest"]) == ORDER_KERNELS

    for smallest, largest in zip(
        chosen["replica_smallest"], chosen["replica_largest"], strict=True
    ):
        assert (smallest is None) == (largest is None)
        assert smallest is None or smallest <= largest

    product = noise.product()
    store = ProductStore(tmp_path / "products")
    store.save(product)
    loaded = store.load(NOISE_STAGE, identity=noise.identity)
    present = ["kernel"] + [
        f"kernel_{name}" for name in ESTIMATORS if noise.kernels[name] is not None
    ]

    assert NOISE_VERSION == 2
    assert product.stage == NOISE_STAGE
    assert product.version == NOISE_VERSION
    assert record["version"] == NOISE_VERSION
    assert loaded.version == NOISE_VERSION
    assert loaded.identity == noise.identity
    assert dict(loaded.record) == dict(product.record)
    assert sorted(loaded.arrays) == sorted(present)

    for name, array in product.arrays.items():
        assert np.array_equal(loaded.arrays[name], array)

    # The factorization of the order is the one the likelihood builds on the
    # window of the fitting mask with the kernel and the order chosen.
    domain = record["order"]["domain"]
    window = mask.pixels[slice(*domain["rows"]), slice(*domain["columns"])]
    direct = build_vecchia_factorization(
        window, noise.kernel, max_neighbors=noise.vecchia_order
    )
    fingerprint = record["order"]["factorization"]

    assert fingerprint["valid_mask_sha256"] == direct.valid_mask_sha256
    assert fingerprint["correlation_kernel_sha256"] == direct.correlation_kernel_sha256
    assert fingerprint["correlation_logdet"] == direct.correlation_logdet


def test_the_same_inputs_give_the_same_record_and_the_same_bytes(
    stages, noise, tmp_path
) -> None:
    # The whole records are equal, and the two products saved under two
    # roots of the store have manifests of the same bytes, so every file
    # they list has the same bytes too.
    again = measure_noise(
        *stages, replicas=MINIMUM_REPLICAS, order_replicas=ORDER_KERNELS
    )

    assert again.identity == noise.identity
    assert dict(again.record) == dict(noise.record)
    assert sorted(again.product().arrays) == sorted(noise.product().arrays)

    for name, array in noise.product().arrays.items():
        assert np.array_equal(again.product().arrays[name], array)

    first = ProductStore(tmp_path / "first").save(noise.product())
    second = ProductStore(tmp_path / "second").save(again.product())

    assert (first / MANIFEST_NAME).read_bytes() == (second / MANIFEST_NAME).read_bytes()


def test_a_failed_stability_check_makes_the_stage_use_the_field_separated_kernel(
    stages, monkeypatch
) -> None:
    # The stage on the same scene with the state of the stability check
    # forced to fail: the fit uses the field-separated kernel, whose widths
    # are mandatory, the record states it and the stage warns; the Vecchia
    # order is chosen on that kernel and on the kernels of the same estimator
    # on the simulated skies.
    monkeypatch.setattr(noise_stage, "stability_state", lambda *a, **k: "fail")
    forced = measure_noise(
        *stages, replicas=MINIMUM_REPLICAS, order_replicas=ORDER_KERNELS
    )
    record = forced.record
    mask = stages[4]

    assert forced.estimator == "field_separated"
    assert forced.trigger == ("stability",)
    assert forced.field_widths_mandatory is True
    assert forced.stability["state"] == "fail"
    assert np.array_equal(forced.kernel, forced.kernels["field_separated"])
    assert forced.kernel_sum == pytest.approx(
        float(np.sum(forced.kernels["field_separated"])), abs=1e-12
    )
    assert forced.kernel_sum_sd == record["uncertainty"]["estimators"][
        "field_separated"
    ]["sd"]
    assert record["kernel"]["trigger"] == ["stability"]
    assert record["kernel"]["field_widths_mandatory"] is True
    assert record["statement"]["field_widths"] == FIELD_WIDTHS
    assert (
        "The fit of this image uses the field-separated kernel because the "
        "stability check fails (trigger: stability): the widths of the "
        "large-scale sky field are mandatory for it."
    ) in forced.warnings
    assert record["order"]["replica_kernels_estimator"] == "field_separated"

    domain = record["order"]["domain"]
    window = mask.pixels[slice(*domain["rows"]), slice(*domain["columns"])]
    direct = build_vecchia_factorization(
        window, forced.kernels["field_separated"], max_neighbors=forced.vecchia_order
    )

    assert record["order"]["factorization"]["correlation_kernel_sha256"] == (
        direct.correlation_kernel_sha256
    )


def test_a_stop_of_the_order_gives_the_kernel_sum_and_the_sky_region(
    stages, noise, monkeypatch
) -> None:
    # The stage on the same scene with an order step that cannot pass: the
    # first order alone at a tolerance of 1, which no factor of an estimated
    # kernel meets exactly. The stop ends with the note of the stage: the
    # kernel sum, its standard deviation over the simulated skies and the
    # pixels of the sky region, those of the run of the module, which the same
    # inputs and seed give again, and why they matter.
    notes = []

    def first_order_alone(*args, **kwargs):
        notes.append(kwargs["note"])

        return choose_vecchia_order(
            *args, **kwargs, orders=VECCHIA_ORDERS[:1], tolerance=1.0
        )

    monkeypatch.setattr(noise_stage, "choose_vecchia_order", first_order_alone)

    with pytest.raises(ValueError, match="No Vecchia order passes") as stop:
        measure_noise(
            *stages, replicas=MINIMUM_REPLICAS, order_replicas=ORDER_KERNELS
        )

    pixels = int(np.count_nonzero(stages[3].region))
    note = (
        f"The kernel sum is {noise.kernel_sum:.3f}, with a standard deviation of "
        f"{noise.kernel_sum_sd:.3f} over the simulated skies, on a sky region of "
        f"{pixels} pixels: on a sky region near the 100000 pixels that the "
        "preparation accepts at least, the noise of the estimated kernel alone "
        "can stop the stage on a sky whose noise is uncorrelated."
    )

    assert MINIMUM_NOISE_PIXELS == 100_000
    assert pixels == noise.record["data"]["region_pixels"]
    assert notes == [note]
    assert str(stop.value).endswith(f"with the orders tried. {note}")


def test_replica_kernels_not_accepted_beyond_a_tenth_are_warned_about() -> None:
    # Counts by hand, exact strings: at the order chosen, 48, 3 of the 20
    # replica kernels are not accepted, 2 rejected by the estimator and 1
    # refused by the factorization, above the 10 per cent beyond which the
    # stage warns, and 2 of 20 are not above it. The order chosen above 24
    # adds no warning: the fit builds the order chosen.
    common = {
        "kernel_sum": 1.0,
        "kernel_sum_sd": 0.01,
        "count": MINIMUM_REPLICAS,
        "rejected": {name: 0 for name in ESTIMATORS},
        "estimator": "autocovariance",
        "trigger": (),
        "state": "pass",
        "field_separated": None,
        "order": 48,
    }
    warned = noise_stage._noise_warnings(
        **common,
        chosen={
            "replicas": 20,
            "replicas_accepted": 17,
            "replicas_rejected": 2,
            "replicas_refused": 1,
        },
    )

    assert REJECTED_REPLICAS_WARNING == 0.10
    assert warned == [
        "At the Vecchia order chosen, 48, the estimator rejected 2 and the "
        "factorization refused 1 of the 20 replica kernels, above the 10% beyond "
        "which the stage warns: the share of the order is taken over the 17 "
        "accepted kernels."
    ]

    quiet = noise_stage._noise_warnings(
        **common,
        chosen={
            "replicas": 20,
            "replicas_accepted": 18,
            "replicas_rejected": 1,
            "replicas_refused": 1,
        },
    )

    assert quiet == []


def test_the_checks_of_the_model_place_the_data_among_the_skies() -> None:
    # Counts by hand. The autocovariance kernel sums of three skies, 1, 2 and
    # 3, against 2.5 for the data: two-sided rank p-value min(1, 2 min(3, 2)
    # / 4) = 1 and z = (2.5 - 2) / 1 = 0.5. Their sums beyond the kernel, 8,
    # 16 and 24 over the 800 lags of the plateau, 0.01, 0.02 and 0.03,
    # against 40 / 800 = 0.05 for the data, above them all: p = 2 / 4 = 0.5
    # and z = (0.05 - 0.02) / 0.01 = 3. The field-separated kernel sums 1.9
    # and 2.1 of skies simulated from a noise kernel of sum 2: no bias.
    # Without the autocovariance kernel of the data the first check is not
    # computed, and the second needs skies simulated from the model of the
    # field-separated estimator.
    metadata = {
        "kernel_sum": 2.5,
        "beyond_kernel_sum": 40.0,
        "max_lag": 8,
        "diagnostic_max_lag": 16,
    }
    calibrations = {
        "autocovariance": SimpleNamespace(metadata=metadata),
        "field_separated": SimpleNamespace(metadata={"kernel_sum": 2.0}),
    }
    skies = noise_stage._Skies(
        noise_estimator="field_separated",
        noise_kernel_sum=2.0,
        side=1,
        noise_embedding={},
        field={"simulated": True},
        sums={"autocovariance": [1.0, 2.0, 3.0], "field_separated": [1.9, 2.1]},
        rejected={name: 0 for name in ESTIMATORS},
        messages={name: [] for name in ESTIMATORS},
        kept_kernels={name: [] for name in ESTIMATORS},
        beyond_sums=[8.0, 16.0, 24.0],
        changes=[],
        smallest_changes=[],
        plateau_null=[],
        seconds={},
    )
    checks = noise_stage._model_checks(calibrations, skies)
    against = checks["data_against_simulated_skies"]
    bias = checks["field_separated_bias"]

    assert against["computed"] is True
    assert against["lags"] == 800
    assert against["kernel_sum"]["p_value"] == 1.0
    assert against["kernel_sum"]["z"] == pytest.approx(0.5, abs=1e-12)
    assert against["plateau"]["data"] == pytest.approx(0.05, abs=1e-15)
    assert against["plateau"]["p_value"] == 0.5
    assert against["plateau"]["z"] == pytest.approx(3.0, abs=1e-12)
    assert bias["computed"] is True
    assert bias["replicas"] == 2
    assert bias["bias"] == pytest.approx(0.0, abs=1e-12)
    assert bias["relative_bias"] == pytest.approx(0.0, abs=1e-12)

    calibrations["autocovariance"] = None
    unknown = dataclasses.replace(skies, noise_estimator="autocovariance")
    checks = noise_stage._model_checks(calibrations, unknown)

    assert checks["data_against_simulated_skies"]["computed"] is False
    assert "rejected" in checks["data_against_simulated_skies"]["reason"]
    assert checks["field_separated_bias"]["computed"] is False
    assert "not simulated from its model" in checks["field_separated_bias"]["reason"]
