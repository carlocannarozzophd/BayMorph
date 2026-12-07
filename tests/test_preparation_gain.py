"""The gain stage of the preparation: the effective gain of the noise model.

These tests check:

- the core of the measured gain against answers built here: the factor of
  the filtered noise against the variance of the filtered resampling, along
  each axis of a resampling wider along x than along y too, the windows, the
  clipped variance of Gaussian noise and its relation to the truncated
  Gaussian scale of the package, and the fit of an exact line and an exact
  parabola;
- the fourth differences on resampled Poisson noise of known gain about an
  n = 4 Sérsic body at 100, 10 and 3 times the sky, paired with an
  independent implementation of the same estimator on the same
  realizations, and adjacent differences, which the gradient of the source
  biases, as a negative control;
- the measured route with its own selection: it does not apply with too few
  bright pixels and applies with enough; its two passes and the second that
  a hint far below the gain cannot carry; the sixth differences on the
  windows of the second pass; the corrected difference of the check of the
  structure against its bootstrap identity; the veto rule of a route whose
  own checks find it suspect; the weight map read through its median filter;
  the bootstrap on the grid of the kernel, the same for the same seed;
- the exclusion of compact structure from the measured route: the noise
  factor of its detector against the variance of its filter on simulated
  noise, resampled and white; an independent noise-free emulation of the
  estimator, with the windows that the detector of the code leaves out and
  without them, on bodies with knots, on native pixels and on a dust lane;
  where the detector fires on smooth bodies, on a flat source under noise,
  on a dark spot and about a masked hole; that it runs once and that every
  replicate of the bootstrap takes the exclusion of the data; how little the
  exclusion moves with the hint; the applicability counted after it; and
  its record and rule;
- every state of the comparison of the routes on constructed routes, at
  boundaries computed by hand, with each veto rule, and the declarations;
- the source variance absent, present and without a bound, by hand;
- the witnesses of a sky level, by hand, lower bounds of the gain;
- the stage on the synthetic stage pipeline with the product of the noise
  stage: an agreeing route gives a gain, a gain below the lower bound of the
  sky stops with the remedy, a declaration settles it, a coadd takes the
  veto of the sky levels away, a drizzle route records the ratio of the
  correlation sums; the same inputs give the same record and the same bytes
  in the store; the source variance absent; and the failure paths.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import convolve, convolve1d, gaussian_filter
from scipy.signal import convolve2d
from scipy.special import gammaincinv

import baymorph.preparation.gain as gain_module
import baymorph.preparation.gain_routes as gain_routes
import baymorph.preparation.opening as opening
from baymorph.core.correlated_noise import calibrate_correlated_gaussian_noise
from baymorph.preparation.cutout import resolve_cutout
from baymorph.preparation.gain import (
    BIN_FLOOR,
    BINS,
    CLIP_KEPT_VARIANCE,
    CLIP_SIGMA,
    COMPACT_FLOOR,
    COMPACT_INNER_SIGMA,
    COMPACT_OUTER_SIGMA,
    COMPACT_SIGMAS,
    FOURTH_DIFFERENCE,
    GAIN_STAGE,
    GRADIENT_SHARE,
    ISOLATION_FWHM,
    MINIMUM_BIN_WINDOWS,
    MINIMUM_BOOTSTRAP,
    MINIMUM_SOURCE_PIXELS,
    SIXTH_DIFFERENCE,
    SMOOTHING_SIGMA,
    clipped_variance,
    decide_gain,
    difference_factor,
    filtered_windows,
    fit_variance_slope,
    measure_gain,
    measured_gain,
    sky_level_gain,
    source_variance_absent,
)
from baymorph.preparation.gain_routes import GainRoute
from baymorph.preparation.identity import array_sha256, sha256_hex
from baymorph.preparation.masks import excluded_pixels, fitting_mask
from baymorph.preparation.noise import (
    MINIMUM_REPLICAS,
    Noise,
    measure_noise,
    simulation_side,
)
from baymorph.preparation.opening import open_image
from baymorph.preparation.profile import Ellipse, grown
from baymorph.preparation.sky import measure_sky
from baymorph.preparation.store import MANIFEST_NAME, ProductStore
from baymorph.preparation.target import resolve_target
from baymorph.stats.robust import truncated_gaussian_sigma

# --- The resampled Poisson scene of known gain -------------------------------------

SIDE = 241
"""Side of the scene of the n = 4 body, in pixels."""

RESAMPLING = np.array([[0.03, 0.11, 0.03], [0.11, 0.44, 0.11], [0.03, 0.11, 0.03]])
RESAMPLING = RESAMPLING / RESAMPLING.sum()
"""The 3 x 3 resampling applied to Poisson counts of unit native gain."""

ANISOTROPIC = np.array([[0.02, 0.05, 0.02], [0.15, 0.44, 0.15], [0.02, 0.05, 0.02]])
"""A 3 x 3 resampling wider along x than along y, whose correlation is not
symmetric under the exchange of dx and dy: 0.555 at dx = 1 and 0.228 at
dy = 1."""

G_TRUE = 1.0 / float(np.sum(RESAMPLING**2))
"""The effective gain of the resampled counts, 1 / sum(w**2) = 4.07: the
variance of a resampled pixel is sum(w**2) times the counts."""

SKY_COUNTS = 50.0
"""The sky, in counts per native pixel."""

SKY_SCALE = math.sqrt(SKY_COUNTS / G_TRUE)
"""The scale of the resampled sky, sqrt(B sum(w**2))."""


def _resampling_kernel(weights: np.ndarray) -> np.ndarray:
    """Return the correlation of a 3 x 3 resampling on 17 x 17 lags, exactly
    symmetric with a unit centre."""
    correlation = convolve2d(weights, weights[::-1, ::-1])
    correlation /= correlation[2, 2]
    kernel = np.zeros((17, 17))
    kernel[6:11, 6:11] = correlation
    kernel = 0.5 * (kernel + kernel[::-1, ::-1])
    kernel[8, 8] = 1.0

    return kernel


KERNEL = _resampling_kernel(RESAMPLING)
"""The noise kernel of the resampled scene."""

WHITE = np.zeros((17, 17))
WHITE[8, 8] = 1.0
"""The noise kernel of white noise."""


def _sersic_body(n: float, re: float, sigma: float) -> np.ndarray:
    """Return a Sérsic body of index ``n`` and R_e = ``re`` pixels at the
    centre of the scene, smoothed by a Gaussian of ``sigma`` pixels and
    normalized to 1 at 6 pixels from its centre."""
    centre = SIDE // 2
    rows, columns = np.mgrid[:SIDE, :SIDE] - centre
    radius = np.hypot(columns, rows)
    b = 2.0 * n - 1.0 / 3.0 + 4.0 / (405.0 * n)
    body = np.exp(-b * ((np.maximum(radius, 0.3) / re) ** (1.0 / n) - 1.0))
    body = gaussian_filter(body, sigma, mode="constant")

    return body / body[centre, centre + 6]


def _body() -> np.ndarray:
    """Return the n = 4 Sérsic body of R_e = 15 pixels, smoothed by a Gaussian
    of FWHM 3 pixels and normalized to 1 at 6 pixels from its centre."""
    return _sersic_body(4.0, 15.0, 3.0 / 2.355)


BODY = _body()
"""The noise-free body, 1 at 6 pixels from its centre."""

RADIUS = np.hypot(*(np.mgrid[:SIDE, :SIDE] - SIDE // 2))
"""The distance of each pixel from the centre of the body."""


def _resampled_model(model: np.ndarray, rng: np.random.Generator):
    """Return ``model`` counts on the sky, their Poisson counts resampled and
    the sky subtracted, and a separate resampled sky of the same shape."""
    image = convolve(
        rng.poisson(model + SKY_COUNTS).astype(float), RESAMPLING, mode="reflect"
    )
    sky = convolve(
        rng.poisson(np.full(model.shape, SKY_COUNTS)).astype(float),
        RESAMPLING,
        mode="reflect",
    )

    return image - SKY_COUNTS, sky - SKY_COUNTS


def _resampled_scene(level: float, rng: np.random.Generator):
    """Return the resampled body of ``level`` times the sky at 6 pixels, sky
    subtracted, and a separate resampled sky of the same side."""
    return _resampled_model(level * SKY_COUNTS * BODY, rng)


def _reference_estimate(image, sky, coefficients):
    """Return the binned fit of the reference selection: the windows at 6
    pixels or more from the centre whose mean of the image smoothed by a
    Gaussian of 2 pixels is at least 0.3 times the sky, anchored by the
    separate sky."""
    filter_ = np.asarray(coefficients, dtype=float)
    mean = np.full(filter_.size, 1.0 / filter_.size)
    smoothed = gaussian_filter(image, 2.0)
    differences, signal, binning, sky_differences = [], [], [], []

    for axis in (1, 0):
        scale = math.sqrt(difference_factor(KERNEL, filter_, axis=axis))
        values = filtered_windows(image, filter_, axis=axis)
        observed = filtered_windows(image, mean, axis=axis)
        smooth = filtered_windows(smoothed, mean, axis=axis)
        radius = filtered_windows(RADIUS, mean, axis=axis)
        chosen = np.isfinite(values) & (radius >= 6.0) & (smooth >= 0.3 * SKY_COUNTS)
        differences.append(values[chosen] / scale)
        signal.append(observed[chosen])
        binning.append(smooth[chosen])
        on_sky = filtered_windows(sky, filter_, axis=axis)
        sky_differences.append(on_sky[np.isfinite(on_sky)] / scale)

    anchor = clipped_variance(np.concatenate(sky_differences))

    return fit_variance_slope(
        np.concatenate(differences),
        np.concatenate(signal),
        np.concatenate(binning),
        sky_variance=anchor.variance,
    )


# --- The core of the measured gain -------------------------------------------------


def test_the_difference_factor_is_the_variance_of_the_filtered_resampling() -> None:
    # Resampled white noise filtered by h has the variance sum((w * h)**2)
    # over sum(w**2) times that of the resampled noise: the factor from the
    # kernel equals it, along x with h as a row and along y as a column, for
    # the symmetric resampling and for one wider along x than along y.
    for weights in (RESAMPLING, ANISOTROPIC):
        kernel = _resampling_kernel(weights)
        squares = float(np.sum(weights**2))

        for coefficients in ((1.0, -1.0), FOURTH_DIFFERENCE, SIXTH_DIFFERENCE):
            filter_ = np.asarray(coefficients)
            along_x = float(np.sum(convolve2d(weights, filter_[None, :]) ** 2))
            along_y = float(np.sum(convolve2d(weights, filter_[:, None]) ** 2))

            assert difference_factor(kernel, filter_, axis=1) == pytest.approx(
                along_x / squares, rel=1e-12
            )
            assert difference_factor(kernel, filter_, axis=0) == pytest.approx(
                along_y / squares, rel=1e-12
            )

    # The anisotropic resampling tells the axes apart: its fourth difference
    # has the factor 13.2007 along x and 45.1746 along y, so reading the
    # kernel along the wrong axis would move the gain by a factor of 3.4.
    anisotropic = _resampling_kernel(ANISOTROPIC)
    along_x = difference_factor(anisotropic, FOURTH_DIFFERENCE, axis=1)
    along_y = difference_factor(anisotropic, FOURTH_DIFFERENCE, axis=0)

    assert along_x != pytest.approx(along_y, rel=0.5)

    # White noise: the sum of the squares of the coefficients.
    assert difference_factor(WHITE, FOURTH_DIFFERENCE, axis=1) == 70.0
    assert difference_factor(WHITE, SIXTH_DIFFERENCE, axis=0) == 924.0


def test_a_window_is_indexed_by_its_centre() -> None:
    image = np.arange(30.0).reshape(5, 6)

    along_x = filtered_windows(image, [1.0, 1.0, 1.0], axis=1)
    along_y = filtered_windows(image, [1.0, 1.0, 1.0], axis=0)
    adjacent = filtered_windows(image, [1.0, -1.0], axis=1)

    assert np.array_equal(along_x[0, 1:5], [3.0, 6.0, 9.0, 12.0])
    assert np.isnan(along_x[:, [0, 5]]).all()
    assert np.array_equal(along_y[1:4, 0], [18.0, 36.0, 54.0])
    assert np.isnan(along_y[[0, 4], :]).all()
    # An even window holds the pixel and the next one.
    assert np.array_equal(adjacent[0, :5], [-1.0] * 5)
    assert np.isnan(adjacent[:, 5]).all()

    # A pixel that is not finite leaves every window that holds it out.
    image[2, 2] = np.nan
    blanked = filtered_windows(image, FOURTH_DIFFERENCE, axis=1)

    assert np.isnan(blanked[2, :5]).all()
    assert np.isfinite(blanked[1, 2:4]).all()


def test_the_clipped_variance_of_gaussian_noise_ignores_outliers() -> None:
    # 100 000 Gaussian values of variance 4 and 1 000 outliers at 30 sigma.
    # The tolerance, chosen here, is three standard errors of a sample
    # variance, 3 sqrt(2 / n) = 0.0134 relative.
    rng = np.random.default_rng(7)
    values = np.concatenate([rng.normal(0.0, 2.0, 100_000), np.full(1_000, 60.0)])

    clipped = clipped_variance(values)

    assert clipped.converged
    assert clipped.variance / 4.0 == pytest.approx(1.0, abs=3.0 * math.sqrt(2e-5))
    assert not clipped.kept[100_000:].any()
    assert np.var(values) > 30.0


def test_the_clipped_variance_is_the_truncated_gaussian_scale_with_ddof_one() -> None:
    # Given the m values kept and the settled clip, four times the corrected
    # scale, the truncated Gaussian scale of baymorph.stats.robust, squared
    # and times m / (m - 1), equals the clipped variance to second order: the
    # clip sits at 4 sqrt(m / (m - 1)) of that scale, which moves the
    # variance by about 0.008 / m relative. The tolerance, chosen from that
    # term, is 0.01 / m.
    rng = np.random.default_rng(23)

    for size in (30, 1_000, 100_000):
        values = rng.normal(0.0, 2.0, size)
        clipped = clipped_variance(values)
        kept = values[clipped.kept]
        count = kept.size
        scale = truncated_gaussian_sigma(
            kept, CLIP_SIGMA * math.sqrt(clipped.variance)
        )

        assert clipped.converged
        assert clipped.variance == pytest.approx(
            scale**2 * count / (count - 1), rel=0.01 / count
        )


def _exact_bins(signal_values, variances, windows=40):
    """Return windows whose clipped variance in each bin is exactly
    ``variances``: equal numbers of +x and -x, x chosen so that their variance
    over the clip correction is the variance asked."""
    differences, signal = [], []

    for value, variance in zip(signal_values, variances):
        spread = math.sqrt(variance * CLIP_KEPT_VARIANCE * (windows - 1) / windows)
        differences.append(np.tile([spread, -spread], windows // 2))
        signal.append(np.full(windows, value))

    return np.concatenate(differences), np.concatenate(signal)


def test_the_fit_recovers_an_exact_line_and_an_exact_parabola() -> None:
    # Twelve bins of 40 windows, one per geometric bin, whose variances lie
    # exactly on v = v_s + a m, then on v = v_s + a m + c m**2. The line is
    # recovered to rounding; the parabola to the rounding of its normal
    # equations, 1e-6 relative.
    sky_variance, slope, curvature = 12.0, 0.25, 1e-6
    signal_values = 10.0 * 2.0 ** np.arange(12)

    differences, signal = _exact_bins(
        signal_values, sky_variance + slope * signal_values
    )
    line = fit_variance_slope(differences, signal, signal, sky_variance=sky_variance)

    assert line.reason == ""
    assert line.windows == (40,) * 12
    assert line.slope == pytest.approx(slope, rel=1e-10)
    assert line.gain == pytest.approx(1.0 / slope, rel=1e-10)
    assert abs(line.quadratic) * signal_values.max() <= 1e-9 * slope

    differences, signal = _exact_bins(
        signal_values,
        sky_variance + slope * signal_values + curvature * signal_values**2,
    )
    parabola = fit_variance_slope(
        differences, signal, signal, sky_variance=sky_variance
    )

    assert parabola.linear == pytest.approx(slope, rel=1e-6)
    assert parabola.quadratic == pytest.approx(curvature, rel=1e-6)


def test_the_fit_fails_with_its_reason_and_never_raises_on_the_data() -> None:
    # Two bins only: fewer than the three the fit needs.
    differences, signal = _exact_bins([10.0, 20.0], [14.0, 16.0])
    few = fit_variance_slope(differences, signal, signal, sky_variance=12.0)

    assert few.slope is None and few.gain is None
    assert "only 2 bins" in few.reason

    # A variance that falls with the signal.
    signal_values = 10.0 * 2.0 ** np.arange(12)
    differences, signal = _exact_bins(signal_values, 100.0 - 0.001 * signal_values)
    falling = fit_variance_slope(differences, signal, signal, sky_variance=100.0)

    assert falling.slope is None
    assert "does not grow with the signal" in falling.reason

    with pytest.raises(ValueError, match="positive"):
        fit_variance_slope([1.0, 2.0], [1.0, 1.0], [1.0, -1.0], sky_variance=1.0)

    with pytest.raises(ValueError, match="same length"):
        fit_variance_slope([1.0, 2.0], [1.0], [1.0, 1.0], sky_variance=1.0)


# --- The fourth differences paired with an independent implementation --------------

REALIZATIONS = 40
"""The realizations of the scene in each case here."""

PAIRED_TOLERANCE = {100.0: 0.003, 10.0: 0.01, 3.0: 0.02}
"""Largest difference, by level, between the mean g/g_true of the package and
that of an independent implementation of the same estimator on the same
realizations. The two differ only in the variance of a bin, which the package
takes with ddof = 1, clips at four standard deviations and corrects for the
clip, and the other takes with ddof = 0 and no clip. The offset grows as the
excess variance of the source becomes a smaller part of the variance of a
bin: on the realizations here it is -0.0002 +- 0.0002 at 100 times the sky,
-0.0040 +- 0.0007 at 10 and -0.0140 +- 0.0013 at 3 (mean and standard error
of the paired differences, computed on the seeds of the test). The
tolerances are stated from these offsets; the comparison with the true gain
belongs to a bench of many more realizations."""


def _independent_estimate(image, sky, coefficients) -> float:
    """Return g from an implementation of the same estimator written apart
    from the package: the same selection and twelve logarithmic bins of the
    smoothed image, bins of at least 30 windows, the plain variance of each
    bin and of the sky, and four reweightings of the line through the origin
    of (variance - sky variance) / Q against the observed mean."""
    filter_ = np.asarray(coefficients, dtype=float)
    mean = np.full(filter_.size, 1.0 / filter_.size)
    response = convolve2d(RESAMPLING, filter_[None, :])
    factor = float(np.sum(response**2) / np.sum(RESAMPLING**2))
    smoothed = gaussian_filter(image, 2.0)

    def along(values, weights, axis):
        length = weights.size
        size = values.shape[axis]
        total = 0.0

        for offset, weight in enumerate(weights):
            index = [slice(None), slice(None)]
            index[axis] = slice(offset, size - length + 1 + offset)
            total = total + weight * values[tuple(index)]

        return total

    def both(values, weights):
        return np.concatenate(
            [along(values, weights, axis).ravel() for axis in (0, 1)]
        )

    sky_variance = float(np.var(both(sky, filter_)))
    differences = both(image, filter_)
    binning = both(smoothed, mean)
    observed = both(image, mean)
    radius = both(RADIUS, mean)
    chosen = (radius >= 6.0) & (binning >= 0.3 * SKY_COUNTS)
    edges = np.geomspace(
        binning[chosen].min(), binning[chosen].max() * 1.000001, 13
    )
    bins = np.digitize(binning[chosen], edges) - 1
    signal, variance, counts = [], [], []

    for index in range(12):
        members = bins == index

        if np.count_nonzero(members) < 30:
            continue

        signal.append(observed[chosen][members].mean())
        variance.append(differences[chosen][members].var())
        counts.append(np.count_nonzero(members))

    signal, variance, counts = map(np.asarray, (signal, variance, counts))
    excess = (variance - sky_variance) / factor
    slope = float(np.sum(signal * excess) / np.sum(signal * signal))

    for _ in range(4):
        weights = counts / (
            2.0 * (sky_variance / factor + max(slope, 1.0e-6) * signal) ** 2
        )
        slope = float(
            np.sum(weights * signal * excess) / np.sum(weights * signal * signal)
        )

    return 1.0 / slope


@pytest.mark.parametrize(
    "level, seed", [(100.0, 4100), (10.0, 4010), (3.0, 4003)], ids=["100x", "10x", "3x"]
)
def test_fourth_differences_agree_with_an_independent_implementation(
    level, seed
) -> None:
    """On the same 40 realizations, the mean g/g_true of the package and of
    the independent implementation differ by at most the tolerance of the
    level, 0.003, 0.01 and 0.02 at 100, 10 and 3 times the sky."""
    rng = np.random.default_rng(seed)
    package, independent = [], []

    for _ in range(REALIZATIONS):
        image, sky = _resampled_scene(level, rng)
        fit = _reference_estimate(image, sky, FOURTH_DIFFERENCE)

        assert fit.slope is not None, fit.reason
        package.append(fit.gain / G_TRUE)
        independent.append(
            _independent_estimate(image, sky, FOURTH_DIFFERENCE) / G_TRUE
        )

    shift = float(np.mean(np.asarray(package) - np.asarray(independent)))

    assert abs(shift) <= PAIRED_TOLERANCE[level]


def test_adjacent_differences_are_biased_by_the_source_gradient() -> None:
    # The same estimator with adjacent differences [1, -1] on the body at
    # 100 times the sky: the gradient of the source adds (dm)**2 to their
    # variance, and the gain comes out more than 20 per cent off.
    rng = np.random.default_rng(4200)
    ratios = []

    for _ in range(10):
        image, sky = _resampled_scene(100.0, rng)
        fit = _reference_estimate(image, sky, (1.0, -1.0))

        assert fit.slope is not None, fit.reason
        ratios.append(fit.gain / G_TRUE)

    assert abs(float(np.mean(ratios)) - 1.0) > 0.20


# --- The measured route with its own selection ------------------------------------

GAP = 8
"""Columns without data between the body and the separate sky."""


def _split_model(model: np.ndarray, rng: np.random.Generator):
    """Return ``model``, resampled with its noise, and the separate sky side by
    side, a gap without data between them, and the map of the segment of the
    model."""
    image, sky = _resampled_model(model, rng)
    gap = np.full((SIDE, GAP), np.nan)
    scene = np.hstack([image, gap, sky])
    sources = np.zeros(scene.shape, dtype=np.int32)
    sources[:, :SIDE] = 1

    return scene, sources


def _split_scene(level: float, rng: np.random.Generator):
    """Return the body and the separate sky side by side, a gap without data
    between them, and the map of the segment of the body."""
    return _split_model(level * SKY_COUNTS * BODY, rng)


def _measure_split(level: float, seed: int):
    scene, sources = _split_scene(level, np.random.default_rng(seed))

    return measured_gain(
        scene,
        sky_scale=SKY_SCALE,
        noise_kernel=KERNEL,
        sources=sources,
        excluded=np.zeros(scene.shape, dtype=bool),
        fwhm=3.0,
        g_hint=G_TRUE,
        bootstrap=MINIMUM_BOOTSTRAP,
    )


@pytest.fixture(scope="module")
def bright_route():
    """The measured route on the body at 300 times the sky, seed 5300."""
    return _measure_split(300.0, 5300)


@pytest.mark.parametrize("level, seed", [(10.0, 5010), (3.0, 5003)], ids=["10x", "3x"])
def test_the_measured_route_needs_enough_bright_pixels(level, seed) -> None:
    route = _measure_split(level, seed)

    assert route.name == "measured"
    assert not route.applicable and route.value is None
    assert f"fewer than the {MINIMUM_SOURCE_PIXELS}" in route.reason
    assert route.witnesses["applicability"]["pixels"] < MINIMUM_SOURCE_PIXELS


def test_the_measured_route_applies_with_enough_bright_pixels(bright_route) -> None:
    # At 300 times the sky about 2e4 pixels reach m / g >= s**2. The checks
    # are sanity bounds chosen here: the gain within five of its bootstrap
    # sigma of the truth, and the variance of the sky differences within 5
    # per cent of s**2, the kernel being the true one.
    route = bright_route
    structure = route.witnesses["structure"]
    quadratic = route.witnesses["quadratic"]

    assert route.applicable, route.reason
    assert route.witnesses["applicability"]["pixels"] >= MINIMUM_SOURCE_PIXELS
    assert route.sigma > 0.0
    assert abs(math.log(route.value / G_TRUE)) <= 5.0 * route.sigma
    assert route.witnesses["anchor"]["ratio"] == pytest.approx(1.0, abs=0.05)
    assert route.witnesses["bootstrap"]["replicates"] == MINIMUM_BOOTSTRAP
    assert route.witnesses["bootstrap"]["failed"] == 0
    assert isinstance(structure["passes"], bool)
    assert isinstance(quadratic["flagged"], bool)
    assert route.voting == (
        route.sigma <= 0.05 and structure["passes"] and not quadratic["flagged"]
    )
    suspect = not structure["passes"] or quadratic["flagged"]

    assert route.veto == ("none" if suspect else "two_sided")
    assert "may then fail at the brightest pixels" in quadratic["meaning"]
    json.dumps(route.record(), allow_nan=False)


def test_the_quadratic_over_the_linear_term_needs_a_positive_linear_term() -> None:
    # c m_b / a2 at the largest bin, 1e-6 x 100 / 0.2 = 5e-4 by hand, and no
    # ratio when a2 is zero or negative.
    def fit(linear):
        return gain_module.VarianceSlope(
            slope=0.25,
            linear=linear,
            quadratic=1.0e-6,
            sky_variance=12.0,
            edges=(),
            signal=(10.0, 100.0),
            variance=(),
            windows=(),
            weights=(),
            dropped_bins=0,
            iterations=1,
            reason="",
        )

    assert gain_module._relative_quadratic(fit(0.2)) == pytest.approx(5.0e-4)
    assert gain_module._relative_quadratic(fit(0.0)) is None
    assert gain_module._relative_quadratic(fit(-0.1)) is None


def test_the_second_pass_selects_again_with_the_gain_of_the_first(
    bright_route,
) -> None:
    # The applicability is that of the first pass, at the hint; the second
    # pass takes the raw gain of the first as its hint, and so its floor,
    # BIN_FLOOR s**2 g; its fit is the fit of the fourth differences.
    passes = bright_route.witnesses["passes"]
    first, second = passes["first"], passes["second"]

    assert first["hint"] == G_TRUE
    assert bright_route.witnesses["applicability"]["pixels"] == first["pixels"]
    assert second["hint"] == first["gain"]
    assert second["floor"] == pytest.approx(
        BIN_FLOOR * SKY_SCALE**2 * first["gain"], rel=1e-12
    )
    assert bright_route.witnesses["fourth"]["gain"] == second["gain"]
    assert bright_route.witnesses["fourth"]["fit"]["slope"] == pytest.approx(
        1.0 / second["gain"], rel=1e-15
    )


def test_the_corrected_difference_is_the_raw_difference_less_its_bootstrap_mean(
    bright_route,
) -> None:
    # The replicates are drawn at the gain g4 of the fourth differences, so
    # the bias of either filter is the mean of its replicates less ln g4:
    # |ln g4c - ln g6c| = |(ln g4 - ln g6) - mean(ln g4* - ln g6*)|, by
    # algebra, to rounding.
    witnesses = bright_route.witnesses
    log4 = np.asarray(witnesses["bootstrap"]["log_gains"]["fourth"])
    log6 = np.asarray(witnesses["bootstrap"]["log_gains"]["sixth"])
    raw4 = math.log(witnesses["fourth"]["gain"])
    raw6 = math.log(witnesses["sixth"]["gain"])

    assert log4.size == log6.size == MINIMUM_BOOTSTRAP
    assert witnesses["structure"]["difference"] == pytest.approx(
        abs((raw4 - raw6) - float(np.mean(log4 - log6))), abs=1e-12
    )
    assert witnesses["fourth"]["bias"] == pytest.approx(
        float(np.mean(log4)) - raw4, abs=1e-12
    )
    assert witnesses["sixth"]["bias"] == pytest.approx(
        float(np.mean(log6)) - raw4, abs=1e-12
    )
    assert math.log(bright_route.value) == pytest.approx(
        2.0 * raw4 - float(np.mean(log4)), abs=1e-12
    )
    assert bright_route.sigma == pytest.approx(float(np.std(log4, ddof=1)), rel=1e-12)
    assert witnesses["structure"]["limit"] == witnesses["sixth"]["sigma"]


def test_the_bootstrap_draws_on_the_grid_of_the_kernel_and_follows_its_seed(
    bright_route,
) -> None:
    # The grid holds the square and twice the reach of the kernel, where the
    # embedding is exact: no eigenvalue is set to zero for the true kernel.
    scene, _ = _split_scene(300.0, np.random.default_rng(5300))
    embedding = bright_route.witnesses["bootstrap"]["embedding"]

    assert embedding["side"] == simulation_side(scene.shape, reach=8)
    assert embedding["negative_share"] == 0.0
    assert embedding["variance_after_clipping"] == pytest.approx(1.0, rel=1e-12)
    assert _measure_split(300.0, 5300).record() == bright_route.record()


def test_the_sixth_differences_are_taken_on_the_windows_of_the_second_pass() -> None:
    # On each axis, the windows of the sixth are the centres that the second
    # pass of the fourth chose, whose window of seven pixels is usable and
    # whose mean of the smoothed image reaches the floor of the second pass.
    scene, sources = _split_scene(300.0, np.random.default_rng(5300))
    usable = np.isfinite(scene)
    labels = sources.astype(np.int64)
    centres = gain_module._isolated_pixels(labels, 6.0) & usable
    sky_pixels = usable & ~grown(labels > 0, 6.0)
    domain = gain_module._domain(
        KERNEL, usable, centres, sky_pixels, variance=SKY_SCALE**2, radius=6.0
    )
    observed = np.where(usable, scene, np.nan)
    estimate = gain_module._estimate(observed, domain, G_TRUE, gate=True)

    assert estimate.reason == ""

    for axis in (1, 0):
        usable7 = np.isfinite(filtered_windows(observed, SIXTH_DIFFERENCE, axis=axis))
        mean7 = filtered_windows(estimate.smoothed, np.full(7, 1.0 / 7.0), axis=axis)
        fourth = estimate.second.chosen[axis]

        with np.errstate(invalid="ignore"):
            expected = fourth & usable7 & (mean7 >= estimate.second.floor)

        assert np.array_equal(estimate.sixth.chosen[axis], expected)
        assert not np.any(estimate.sixth.chosen[axis] & ~fourth)


def _plateau_scene(rng: np.random.Generator):
    """Return a flat source of 0.15 times the sky in counts, resampled, with a
    separate sky, a gap without data between them and the map of its
    segment."""
    model = np.full((SIDE, SIDE), 0.15 * SKY_COUNTS)
    image = convolve(
        rng.poisson(model + SKY_COUNTS).astype(float), RESAMPLING, mode="reflect"
    )
    sky = convolve(
        rng.poisson(np.full(model.shape, SKY_COUNTS)).astype(float),
        RESAMPLING,
        mode="reflect",
    )
    gap = np.full((SIDE, GAP), np.nan)
    scene = np.hstack([image - SKY_COUNTS, gap, sky - SKY_COUNTS])
    sources = np.zeros(scene.shape, dtype=np.int32)
    sources[:, :SIDE] = 1

    return scene, sources


def test_a_hint_far_below_the_gain_cannot_carry_the_second_pass() -> None:
    # A flat source of 0.15 s**2 g: at a hint ten times below the gain its
    # windows reach the count, s**2 g_hint = 0.1 s**2 g, and the first pass
    # fits them; at the raw gain of the first pass the floor, 0.3 s**2 g,
    # lies far above them, so the second pass keeps no window and the route
    # does not apply.
    scene, sources = _plateau_scene(np.random.default_rng(5400))

    route = measured_gain(
        scene,
        sky_scale=SKY_SCALE,
        noise_kernel=KERNEL,
        sources=sources,
        excluded=np.zeros(scene.shape, dtype=bool),
        fwhm=3.0,
        g_hint=G_TRUE / 10.0,
        bootstrap=MINIMUM_BOOTSTRAP,
    )
    passes = route.witnesses["passes"]

    assert not route.applicable
    assert route.reason.startswith("The second pass of the fourth differences")
    assert route.witnesses["applicability"]["pixels"] >= MINIMUM_SOURCE_PIXELS
    assert passes["first"]["gain"] is not None
    assert passes["second"]["hint"] == passes["first"]["gain"]
    assert passes["second"]["windows"] == 0


@pytest.mark.parametrize(
    "constant, value, reason",
    [
        ("STRUCTURE_SIGMAS", 0.0, "check of the structure"),
        ("QUADRATIC_Z", 0.0, "quadratic term"),
    ],
    ids=["structure", "quadratic"],
)
def test_a_measured_route_that_its_checks_find_suspect_never_vetoes(
    monkeypatch, constant, value, reason
) -> None:
    # With the limit of a check set to zero the check refuses the route: it
    # does not vote, and its veto rule is none, so a gain twice its value is
    # not stopped by it and its comparison is recorded with its z.
    monkeypatch.setattr(gain_module, constant, value)
    route = _measure_split(300.0, 5300)

    assert route.applicable and not route.voting
    assert route.veto == "none"
    assert "never stops a gain" in route.reason
    assert any(reason in note for note in route.notes) or reason in route.reason

    decision = decide_gain([_route("native_frame", 2.0 * route.value, 0.02), route])

    assert decision.state == "unconfirmed"
    assert decision.vetoes[0]["rule"] == "none"
    assert not decision.vetoes[0]["vetoes"]
    assert decision.vetoes[0]["z"] > 3.0


def test_a_measured_route_that_does_not_vote_only_by_its_sigma_vetoes_both_ways(
    monkeypatch,
) -> None:
    # With a voting limit below its sigma, the route passes its checks and
    # does not vote by its sigma alone: its veto rule stays two_sided.
    monkeypatch.setattr(gain_module, "VOTING_SIGMA", 1.0e-4)
    route = _measure_split(300.0, 5300)

    assert route.witnesses["structure"]["passes"]
    assert not route.witnesses["quadratic"]["flagged"]
    assert not route.voting and route.veto == "two_sided"
    assert "voting limit" in route.reason


def test_a_weight_map_keeps_the_pixels_near_the_median_weight() -> None:
    # The first 60 columns weigh 1.5, 50 per cent above the median weight 1:
    # their pixels leave the route; weights of zero leave none usable.
    scene, sources = _split_scene(10.0, np.random.default_rng(2))
    weight = np.ones(scene.shape)
    weight[:, :60] = 1.5
    common = {
        "sky_scale": SKY_SCALE,
        "noise_kernel": KERNEL,
        "sources": sources,
        "excluded": np.zeros(scene.shape, dtype=bool),
        "fwhm": 3.0,
        "g_hint": G_TRUE,
    }

    weighted = measured_gain(scene, weight=weight, **common)
    blank = measured_gain(scene, weight=np.zeros(scene.shape), **common)

    selection = weighted.witnesses["selection"]

    assert selection["weight_median"] == 1.0
    kept = int(np.count_nonzero(np.isfinite(scene[:, 60:])))

    assert selection["weight_pixels"] == kept
    assert not blank.applicable and "positive weight" in blank.reason


def test_a_weight_map_is_read_through_its_median_filter() -> None:
    # Every fourth column from the third weighs 0.8, 20 per cent low: read
    # pixel by pixel it would leave out a quarter of the pixels and every
    # window of five along x, but each box of 5 x 5 pixels, the edges
    # repeated, holds at most two such columns, so the filtered weight is 1
    # everywhere and every usable pixel stays.
    scene, sources = _split_scene(10.0, np.random.default_rng(2))
    common = {
        "sky_scale": SKY_SCALE,
        "noise_kernel": KERNEL,
        "sources": sources,
        "excluded": np.zeros(scene.shape, dtype=bool),
        "fwhm": 3.0,
        "g_hint": G_TRUE,
    }
    usable = int(np.count_nonzero(np.isfinite(scene)))
    lined = np.ones(scene.shape)
    lined[:, 2::4] = 0.8

    selection = measured_gain(scene, weight=lined, **common).witnesses["selection"]

    assert selection["weight_filter_pixels"] == 5
    assert selection["weight_median"] == 1.0
    assert selection["weight_pixels"] == usable

    # A square of 23 x 23 pixels of zero weight on the sky, holding a block of
    # 3 x 3 pixels of weight 1: the zeros leave their own 520 pixels out, and
    # fill 16 of the 25 pixels of the box of every pixel of the block, whose
    # filtered weight is then zero; beside the square a box holds at most ten
    # zeros, and its pixel stays.
    holed = np.ones(scene.shape)
    holed[90:113, 290:313] = 0.0
    holed[100:103, 300:303] = 1.0

    selection = measured_gain(scene, weight=holed, **common).witnesses["selection"]

    assert selection["weight_median"] == 1.0
    assert selection["weight_pixels"] == usable - 529


# --- The exclusion of compact structure -------------------------------------------

NATIVE = np.ones((1, 1))
"""No resampling: the native pixels, whose noise is white."""


def _knotty_model(
    seed: int,
    contrast: float,
    *,
    level: float = 300.0,
    count: int = 20,
    radii: tuple[float, float] = (5.0, 60.0),
) -> np.ndarray:
    """Return the n = 4 body of ``level`` times the sky at 6 pixels, in counts,
    with ``count`` Gaussian knots of sigma 1.5 pixels at radii and angles drawn
    uniformly, the radii first, each knot ``contrast`` times the body at its
    centre."""
    rng = np.random.default_rng(seed)
    centre = SIDE // 2
    model = level * SKY_COUNTS * BODY
    rows, columns = np.mgrid[:SIDE, :SIDE].astype(float)
    knots = np.zeros(model.shape)

    for radius, angle in zip(
        rng.uniform(radii[0], radii[1], count), rng.uniform(0.0, 2.0 * math.pi, count)
    ):
        x = centre + radius * math.cos(angle)
        y = centre + radius * math.sin(angle)
        local = level * SKY_COUNTS * BODY[int(round(y)), int(round(x))]
        knots += contrast * local * np.exp(
            -0.5 * ((columns - x) ** 2 + (rows - y) ** 2) / 1.5**2
        )

    return model + knots


def _expected_image(model: np.ndarray, resampling: np.ndarray) -> np.ndarray:
    """Return the expectation of the image of ``model`` counts on the sky,
    resampled by ``resampling``, the sky subtracted."""
    return convolve(model + SKY_COUNTS, resampling, mode="reflect") - SKY_COUNTS


def _detected(image, resampling, kernel, radius, usable=None):
    """Return the compact structure that the detector of the code finds on
    ``image``, at the gain of the resampling, g = 1 / sum(w**2), with s**2 =
    SKY_COUNTS / g: every pixel usable unless ``usable`` is given."""
    gain = 1.0 / float(np.sum(resampling**2))
    usable = np.ones(image.shape, dtype=bool) if usable is None else usable

    return gain_module._compact_structure(
        image,
        gain_module._smoothed(image, usable),
        usable,
        variance=SKY_COUNTS / gain,
        gain=gain,
        factor=gain_module._compact_factor(kernel),
        radius=radius,
    )


def _emulated_bias(model: np.ndarray, resampling: np.ndarray, keep) -> float:
    """Return the corrected ln(g4 / g) that the measured route gives in
    expectation, from an independent noise-free emulation of its estimator.

    The scene is ``model`` counts on a sky of B = SKY_COUNTS, whose Poisson
    counts are resampled by ``resampling``: the gain is g = 1 / sum(w**2).
    Instead of drawing noise, every window of the fourth differences gets
    its exact expected variance, sum_p ((h (x) w)_p)**2 (model_p + B), and
    its expected structure; the selection of the route (the floor
    BIN_FLOOR s**2 g, the gradient test on the image smoothed by
    SMOOTHING_SIGMA pixels), its geometric bins and its line through the
    anchor s**2 run on them, at the true gain. The bias that the bootstrap
    expects, whose source is the smoothed image clipped at zero, is found the
    same way and subtracted. Only the windows centred where ``keep`` holds
    enter, in both fits.
    """
    gain = 1.0 / float(np.sum(resampling**2))
    variance = SKY_COUNTS / gain
    h = np.asarray(FOURTH_DIFFERENCE)
    flat = np.full(h.size, 1.0 / h.size)
    reach = resampling.shape[0] - 1
    correlation = convolve2d(resampling, resampling[::-1, ::-1])
    correlation = correlation / correlation[reach, reach]
    ones = np.ones(model.shape)

    def along(image, coefficients, axis):
        return convolve1d(
            image, coefficients[::-1], axis=axis, mode="constant", cval=np.nan
        )

    def rho(axis, lag):
        if abs(lag) > reach:
            return 0.0

        index = (reach, reach + lag) if axis == 1 else (reach + lag, reach)

        return float(correlation[index])

    def smooth(image):
        return gaussian_filter(image, SMOOTHING_SIGMA, mode="constant") / (
            gaussian_filter(ones, SMOOTHING_SIGMA, mode="constant")
        )

    def fit(expected, variance_of, smoothed):
        columns = {"variance": [], "structure": [], "signal": [], "binning": []}

        for axis in (1, 0):
            factor = sum(
                h[k] * h[j] * rho(axis, k - j)
                for k in range(h.size)
                for j in range(h.size)
            )
            structure = along(expected, h, axis)
            binning = along(smoothed, flat, axis)

            with np.errstate(invalid="ignore"):
                chosen = keep & np.isfinite(structure) & (
                    binning >= BIN_FLOOR * variance * gain
                )
                chosen &= along(smoothed, h, axis) ** 2 <= GRADIENT_SHARE * factor * (
                    variance + np.maximum(binning, 0.0) / gain
                )

            columns["variance"].append(variance_of(axis)[chosen] / factor)
            columns["structure"].append(structure[chosen] / math.sqrt(factor))
            columns["signal"].append(along(expected, flat, axis)[chosen])
            columns["binning"].append(binning[chosen])

        values, structure, signal, binning = (
            np.concatenate(columns[name])
            for name in ("variance", "structure", "signal", "binning")
        )
        edges = np.geomspace(binning.min(), binning.max() * (1.0 + 1.0e-6), BINS + 1)
        index = np.digitize(binning, edges) - 1
        rows = []

        for number in range(BINS):
            members = index == number

            if np.count_nonzero(members) >= MINIMUM_BIN_WINDOWS:
                rows.append(
                    (
                        signal[members].mean(),
                        values[members].mean() + structure[members].var() - variance,
                        np.count_nonzero(members),
                    )
                )

        m, y, n = (np.array(column, dtype=float) for column in zip(*rows))
        slope = float(np.sum(m * y) / np.sum(m * m))

        for _ in range(200):
            weights = n / (2.0 * (variance + slope * m) ** 2)
            updated = float(np.sum(weights * y * m) / np.sum(weights * m * m))
            settled = abs(updated / slope - 1.0) < 1.0e-13
            slope = updated

            if settled:
                break

        return math.log(1.0 / (slope * gain))

    def data_variance(axis):
        line = h[None, :] if axis == 1 else h[:, None]
        footprint = convolve2d(line, resampling) ** 2

        return convolve2d(
            model + SKY_COUNTS, footprint[::-1, ::-1], mode="same", boundary="symm"
        )

    expected = _expected_image(model, resampling)
    smoothed = smooth(expected)
    source = np.maximum(smoothed, 0.0)
    deviation = np.sqrt(variance + source / gain)

    def bootstrap_variance(axis):
        middle = h.size // 2
        total = np.zeros(model.shape)

        for k in range(h.size):
            for j in range(h.size):
                if rho(axis, k - j) != 0.0:
                    total += (
                        h[k]
                        * h[j]
                        * rho(axis, k - j)
                        * np.roll(deviation, middle - k, axis=axis)
                        * np.roll(deviation, middle - j, axis=axis)
                    )

        return total

    return fit(expected, data_variance, smoothed) - fit(
        source, bootstrap_variance, smooth(source)
    )


def test_the_noise_factor_of_the_detector_is_the_variance_of_its_filter() -> None:
    # The detector of compact structure, applied here with scipy to 10**6
    # pixels of simulated stationary noise of unit variance away from the
    # edges: the residual of the smoothing of SMOOTHING_SIGMA pixels filtered
    # by the difference of the Gaussians of COMPACT_INNER_SIGMA and
    # COMPACT_OUTER_SIGMA pixels. Its variance equals the factor F_e that the
    # code takes from the kernel within 2 per cent, for the noise of the 3 x
    # 3 resampling and for white noise. On 10**6 pixels this variance
    # scatters by 0.25 per cent between seeds (computed on eight seeds), so
    # 2 per cent is about eight of its standard deviations.
    rng = np.random.default_rng(6100)
    margin = 40
    side = 1_000 + 2 * margin

    for weights, kernel in ((RESAMPLING, KERNEL), (NATIVE, WHITE)):
        unit = weights / math.sqrt(float(np.sum(weights**2)))
        noise = convolve(rng.standard_normal((side, side)), unit, mode="reflect")
        residual = noise - gaussian_filter(noise, SMOOTHING_SIGMA)
        detector = gaussian_filter(residual, COMPACT_INNER_SIGMA) - gaussian_filter(
            residual, COMPACT_OUTER_SIGMA
        )
        simulated = float(np.var(detector[margin:-margin, margin:-margin]))

        assert gain_module._compact_factor(kernel) == pytest.approx(
            simulated, rel=0.02
        )


@pytest.mark.parametrize(
    "contrast, without",
    [(0.4, -0.0097), (0.8, -0.0227), (1.6, -0.0359)],
    ids=["contrast_0.4", "contrast_0.8", "contrast_1.6"],
)
def test_leaving_compact_structure_out_removes_the_bias_of_knots(
    contrast, without
) -> None:
    # The n = 4 body at 300 times the sky, resampled, with 20 knots of sigma
    # 1.5 pixels, noise-free, seeds 0, 1 and 2: the mean of the corrected
    # ln(g4 / g) of an independent noise-free emulation of the estimator.
    # With the windows whose centre the detector of the code leaves out, it
    # is +0.00030, +0.00027 and +0.00025 at the contrasts 0.4, 0.8 and 1.6,
    # as the same emulation gave with its own detector (+0.0003, the "within
    # 0.03 per cent" of the docstring of measured_gain); the tolerance, 0.001,
    # is about three times that and a tenth of the smallest bias removed.
    # Without them it is the bias that the exclusion removes, -0.0097, -0.0227
    # and -0.0359 in that emulation, reproduced within 0.001: the power of the
    # test.
    everywhere = np.ones((SIDE, SIDE), dtype=bool)
    kept, all_windows = [], []

    for seed in (0, 1, 2):
        model = _knotty_model(seed, contrast)
        compact = _detected(
            _expected_image(model, RESAMPLING), RESAMPLING, KERNEL, ISOLATION_FWHM * 3.0
        )
        kept.append(_emulated_bias(model, RESAMPLING, ~compact.excluded))
        all_windows.append(_emulated_bias(model, RESAMPLING, everywhere))

    assert abs(float(np.mean(kept))) <= 0.001
    assert float(np.mean(all_windows)) == pytest.approx(without, abs=0.001)


def test_on_a_smooth_body_the_detector_fires_only_at_its_core() -> None:
    # Noise-free smooth bodies at 300 times the sky, resampled. The cusp of
    # the n = 4 body is structure on the scale of the PSF: it is detected,
    # within 16 pixels of the centre (an independent noise-free emulation of
    # the detector: 15.0 pixels); the n = 1 body, of the same R_e, within 4
    # pixels (3.6). Nowhere else.
    exponential = _sersic_body(1.0, 15.0, 3.0 / 2.355)

    for body, reach in ((BODY, 16.0), (exponential, 4.0)):
        image = _expected_image(300.0 * SKY_COUNTS * body, RESAMPLING)
        compact = _detected(image, RESAMPLING, KERNEL, ISOLATION_FWHM * 3.0)
        radii = RADIUS[compact.detected]

        assert radii.size > 0
        assert radii.max() <= reach


def test_on_native_pixels_leaving_the_cusp_out_removes_its_bias() -> None:
    # Native pixels, white noise of gain 1: the n = 4 body at 300 times the
    # sky under a PSF of FWHM 2.5 pixels integrated over the pixels, a
    # Gaussian of FWHM 2.3548 sqrt((2.5 / 2.3548)**2 + 1 / 12) = 2.59 pixels,
    # without knots. Its undersampled cusp biases the fourth differences: an
    # independent noise-free emulation of the estimator gives -3.38 per cent
    # without the exclusion and -0.004 per cent with it; the tolerance of
    # 0.001 holds that to well under the bias removed. The detections grow
    # by ISOLATION_FWHM times the nominal FWHM, 5 pixels, as in that
    # emulation.
    sigma = math.sqrt((2.5 / 2.3548) ** 2 + 1.0 / 12.0)
    model = 300.0 * SKY_COUNTS * _sersic_body(4.0, 15.0, sigma)
    compact = _detected(
        _expected_image(model, NATIVE), NATIVE, WHITE, ISOLATION_FWHM * 2.5
    )

    assert abs(_emulated_bias(model, NATIVE, ~compact.excluded)) <= 0.001
    assert _emulated_bias(model, NATIVE, np.ones(model.shape, dtype=bool)) < -0.02


@pytest.mark.parametrize("level", [100.0, 10.0], ids=["100x", "10x"])
def test_the_detector_rarely_fires_on_a_flat_source_under_noise(level) -> None:
    # A flat source of level s**2 g under resampled Poisson noise, 640 x 640
    # usable pixels, at the true gain: at most 3 detections. At 100 s**2 g
    # the floor, COMPACT_FLOOR M = 100, lies above 5 sd = 57.0, at 8.8 sd,
    # where Gaussian noise gives none. At 10 s**2 g, 5 sd = 18.8 lies above
    # the floor of 10: Gaussian noise exceeds it 0.23 times on 4e5 pixels in
    # expectation, and about 0.4 times with the edges of the image, where
    # the variance of the detector on the outermost row is about 1.5 times
    # F_e (computed on simulated noise).
    rng = np.random.default_rng(6200)
    model = np.full((640, 640), level * SKY_COUNTS)
    image, _ = _resampled_model(model, rng)
    compact = _detected(image, RESAMPLING, KERNEL, ISOLATION_FWHM * 3.0)

    assert np.count_nonzero(compact.detected) <= 3


def test_a_dark_compact_spot_is_detected() -> None:
    # A dark spot, a Gaussian of sigma 1.5 pixels at -0.5 times the body, 30
    # pixels from the centre of the n = 4 body at 300 times the sky, beyond
    # the 16 pixels where the smooth body itself fires: detected there,
    # noise-free, and nothing is detected there without it.
    centre = SIDE // 2
    body = 300.0 * SKY_COUNTS * BODY
    rows, columns = np.mgrid[:SIDE, :SIDE].astype(float)
    x, y = centre + 30.0, float(centre)
    distance = np.hypot(columns - x, rows - y)
    spot = -0.5 * body[centre, centre + 30] * np.exp(-0.5 * distance**2 / 1.5**2)
    radius = ISOLATION_FWHM * 3.0
    spotted = _expected_image(body + spot, RESAMPLING)

    found = _detected(spotted, RESAMPLING, KERNEL, radius)
    smooth = _detected(_expected_image(body, RESAMPLING), RESAMPLING, KERNEL, radius)

    assert np.any(found.detected & (distance <= 3.0))
    assert not np.any(smooth.detected & (distance <= 3.0))


def test_a_dust_lane_is_left_out_where_it_biases_the_gain() -> None:
    # A straight dust lane along y, 10 pixels from the centre of the n = 4
    # body at 300 times the sky: the body times 1 - 0.3 exp(-d**2 / (2 x
    # 1.5**2)), d the distance to the lane, resampled and noise-free. Its
    # column lies above the floor of the bins over the rows -114 to 114, but
    # the lane exceeds five standard deviations of the noise of the detector
    # only out to about 50 rows from the centre: on its column, the rows left
    # out form one run that holds every row within 50 of the centre. There
    # the lane lowers the gain: an independent noise-free emulation of the
    # estimator gives -0.783 per cent without the exclusion and +0.011 per
    # cent with it; the tolerance of 0.001 is an eighth of the bias removed.
    centre = SIDE // 2
    columns = np.mgrid[:SIDE, :SIDE][1].astype(float)
    distance = columns - centre - 10.0
    model = 300.0 * SKY_COUNTS * BODY * (
        1.0 - 0.3 * np.exp(-(distance**2) / (2.0 * 1.5**2))
    )
    compact = _detected(
        _expected_image(model, RESAMPLING), RESAMPLING, KERNEL, ISOLATION_FWHM * 3.0
    )
    rows = np.flatnonzero(compact.excluded[:, centre + 10]) - centre

    assert np.array_equal(rows, np.arange(rows[0], rows[-1] + 1))
    assert rows[0] <= -50 and rows[-1] >= 50
    assert abs(_emulated_bias(model, RESAMPLING, ~compact.excluded)) <= 0.001
    assert _emulated_bias(model, RESAMPLING, np.ones(model.shape, dtype=bool)) < -0.005


def test_the_exclusion_is_found_once_and_every_replicate_takes_it(
    monkeypatch,
) -> None:
    # The detector runs once, on the data; the second pass of the data, the
    # count of the applicability after the exclusion and the second pass of
    # each replicate all take the exclusion of the data, the same array.
    detections, exclusions = [], []
    detect, select = gain_module._compact_structure, gain_module._select

    def detect_once(*arguments, **settings):
        detections.append(detect(*arguments, **settings))

        return detections[-1]

    def selected(*arguments, exclude=None, **settings):
        if exclude is not None:
            exclusions.append(exclude)

        return select(*arguments, exclude=exclude, **settings)

    monkeypatch.setattr(gain_module, "_compact_structure", detect_once)
    monkeypatch.setattr(gain_module, "_select", selected)
    route = _measure_split(300.0, 5300)

    assert route.applicable, route.reason
    assert len(detections) == 1
    assert len(exclusions) == MINIMUM_BOOTSTRAP + 2
    assert all(excluded is detections[0].excluded for excluded in exclusions)


def _split_domain(scene, sources):
    """Return the observed image and the domain of the measured route on a
    split scene, as the route builds them with a FWHM of 3 pixels."""
    usable = np.isfinite(scene)
    labels = sources.astype(np.int64)
    radius = ISOLATION_FWHM * 3.0
    centres = gain_module._isolated_pixels(labels, radius) & usable
    sky_pixels = usable & ~grown(labels > 0, radius)
    domain = gain_module._domain(
        KERNEL, usable, centres, sky_pixels, variance=SKY_SCALE**2, radius=radius
    )

    return np.where(usable, scene, np.nan), domain


def test_the_exclusion_hardly_moves_with_the_hint() -> None:
    # The hint enters the detector only through the raw gain of the first
    # pass, the gain of its threshold. On one noisy scene with knots, the
    # maps left out with the hint at the gain and at a tenth of it, A and B,
    # overlap: |A and B| / |A or B| >= 0.95.
    scene, sources = _split_model(_knotty_model(1, 0.8), np.random.default_rng(6300))
    observed, domain = _split_domain(scene, sources)
    maps = []

    for hint in (G_TRUE, G_TRUE / 10.0):
        estimate = gain_module._estimate(observed, domain, hint, gate=True)

        assert estimate.compact is not None, estimate.reason
        maps.append(estimate.compact.excluded)

    shared = np.count_nonzero(maps[0] & maps[1])
    either = np.count_nonzero(maps[0] | maps[1])

    assert shared / either >= 0.95


def test_compact_structure_that_leaves_too_few_pixels_makes_the_route_not_apply():
    # A body riddled with knots: its first pass counts at least
    # MINIMUM_SOURCE_PIXELS pixels, but without the windows that the exclusion
    # of compact structure leaves out it counts fewer, so the route does not
    # apply, says why, and records both counts and the exclusion, its
    # information at the raw gain of the first pass.
    model = _knotty_model(2, 0.5, count=200, radii=(5.0, 85.0))
    scene, sources = _split_model(model, np.random.default_rng(6400))

    route = measured_gain(
        scene,
        sky_scale=SKY_SCALE,
        noise_kernel=KERNEL,
        sources=sources,
        excluded=np.zeros(scene.shape, dtype=bool),
        fwhm=3.0,
        g_hint=G_TRUE,
        bootstrap=MINIMUM_BOOTSTRAP,
    )
    applicability = route.witnesses["applicability"]

    assert not route.applicable
    assert route.reason.startswith("Compact structure on the scale of the PSF")
    assert f"fewer than the {MINIMUM_SOURCE_PIXELS}" in route.reason
    assert applicability["pixels"] >= MINIMUM_SOURCE_PIXELS
    assert applicability["pixels_after_compact"] < MINIMUM_SOURCE_PIXELS
    assert route.witnesses["compact"]["fisher_gain"] == "g1"
    assert "bootstrap" not in route.witnesses


def test_the_record_holds_the_exclusion_and_the_rule_its_constants(
    bright_route,
) -> None:
    witnesses = bright_route.witnesses
    compact = witnesses["compact"]
    second = witnesses["passes"]["second"]
    applicability = witnesses["applicability"]
    left_out = compact["left_out_windows"]

    assert set(compact) == {
        "detected_pixels",
        "near_unusable",
        "excluded_pixels",
        "excluded_centres",
        "left_out_windows",
        "share",
        "gain",
        "factor",
        "fwhm",
        "radius",
        "compact_inner_sigma",
        "compact_outer_sigma",
        "compact_sigmas",
        "compact_floor",
        "smoothing_sigma",
        "fisher",
        "fisher_gain",
        "rule",
    }
    assert json.loads(json.dumps(compact, allow_nan=False)) == compact
    # The windows left out are those of the second pass, at the raw gain of
    # the first, which sets the threshold; the information of the second pass
    # with the exclusion is that of the route, at its value.
    assert left_out == second["compact_left_out"] > 0
    assert compact["share"] == pytest.approx(left_out / (left_out + second["windows"]))
    assert compact["gain"] == witnesses["passes"]["first"]["gain"]
    assert (compact["fwhm"], compact["radius"]) == (3.0, ISOLATION_FWHM * 3.0)
    assert compact["factor"] == gain_module._compact_factor(KERNEL)
    assert compact["fisher_gain"] == "value"
    assert compact["fisher"]["with"] == witnesses["fisher"]["sum_f2"]
    assert compact["fisher"]["without"] > compact["fisher"]["with"]
    assert 0 < compact["detected_pixels"] <= compact["excluded_pixels"]
    assert applicability["pixels_after_compact"] <= applicability["pixels"]
    assert "compact_left_out" not in witnesses["passes"]["first"]
    measured = gain_module.rule()["measured"]

    for name, value in (
        ("COMPACT_INNER_SIGMA", COMPACT_INNER_SIGMA),
        ("COMPACT_OUTER_SIGMA", COMPACT_OUTER_SIGMA),
        ("COMPACT_SIGMAS", COMPACT_SIGMAS),
        ("COMPACT_FLOOR", COMPACT_FLOOR),
    ):
        assert name in gain_module.__all__
        assert measured[name.lower()] == compact[name.lower()] == value

    assert compact["smoothing_sigma"] == measured["smoothing_sigma"]
    assert "compact structure" in gain_module.rule()["words"]["measured"]

    # A route that stops before the detector runs has no block of the
    # exclusion and no count after it.
    faint = _measure_split(10.0, 5010)

    assert not faint.applicable and "compact" not in faint.witnesses
    assert faint.witnesses["applicability"]["pixels_after_compact"] is None


def test_a_masked_hole_in_a_bright_body_counts_its_detections_near_unusable_pixels():
    # A hole of 3 x 3 masked pixels 10 pixels from the centre of the n = 4
    # body at 300 times the sky, noise-free: the smoothing over the usable
    # pixels is biased beside it on the steep profile, and the detector fires
    # there (an independent noise-free emulation of the detector: 25
    # detections more near the hole). The detections where the weight of the
    # usable pixels under the smoothing is below 0.99 are counted, and the
    # body without the hole has none.
    centre = SIDE // 2
    image = _expected_image(300.0 * SKY_COUNTS * BODY, RESAMPLING)
    usable = np.ones(image.shape, dtype=bool)
    holed = usable.copy()
    holed[centre - 1 : centre + 2, centre + 9 : centre + 12] = False
    radius = ISOLATION_FWHM * 3.0
    rows, columns = np.mgrid[:SIDE, :SIDE]
    near = np.hypot(columns - centre - 10, rows - centre) <= 12.0

    full = _detected(image, RESAMPLING, KERNEL, radius)
    hole = _detected(np.where(holed, image, np.nan), RESAMPLING, KERNEL, radius, holed)
    weight = gaussian_filter(holed.astype(float), SMOOTHING_SIGMA, mode="constant")

    assert full.near_unusable == 0
    assert np.count_nonzero(hole.detected & near & ~full.detected) > 0
    assert hole.near_unusable == np.count_nonzero(hole.detected & (weight < 0.99))
    assert hole.near_unusable > 0
    assert not np.any(hole.detected & ~holed)

    # The same hole excluded from the noisy body: the route runs to its end
    # and records the detections beside the hole.
    scene, sources = _split_scene(300.0, np.random.default_rng(5300))
    excluded = np.zeros(scene.shape, dtype=bool)
    excluded[centre - 1 : centre + 2, centre + 9 : centre + 12] = True

    route = measured_gain(
        scene,
        sky_scale=SKY_SCALE,
        noise_kernel=KERNEL,
        sources=sources,
        excluded=excluded,
        fwhm=3.0,
        g_hint=G_TRUE,
        bootstrap=MINIMUM_BOOTSTRAP,
    )

    assert route.applicable, route.reason
    assert route.witnesses["compact"]["near_unusable"] > 0


# --- The comparison of the routes -------------------------------------------------


def _route(name, value, sigma, *, voting=True, veto="two_sided", reason=None):
    """Return a constructed route that applies."""
    return GainRoute(
        name=name,
        applicable=True,
        value=value,
        sigma=sigma,
        voting=voting,
        veto=veto,
        reason="" if voting else reason or "A witness of the tests.",
    )


def _absent_route(name):
    """Return a constructed route that does not apply."""
    return GainRoute(
        name=name,
        applicable=False,
        value=None,
        sigma=None,
        voting=False,
        reason="It does not apply to this image.",
    )


def test_routes_agree_within_ten_per_cent_and_the_first_route_gives_the_gain() -> None:
    # sigma_a = sigma_b = 0.02: the combined sigma is 0.0282843 and 1.645 of
    # it 0.0465276, so a pair agrees while |ln(g_a / g_b)| <= ln 1.10 -
    # 0.0465276 = 0.0487826, a ratio of 1.049992.
    agree = decide_gain(
        [_route("drizzle", 1049.0, 0.02), _route("native_frame", 1000.0, 0.02)]
    )

    assert agree.state == agree.routes_state == "agree"
    assert (agree.value, agree.sigma, agree.route) == (1000.0, 0.02, "native_frame")
    assert agree.voting == ("native_frame", "drizzle")
    assert agree.pairs[0]["routes"] == ["native_frame", "drizzle"]
    assert agree.pairs[0]["log_ratio"] == pytest.approx(math.log(1000.0 / 1049.0))
    assert agree.pairs[0]["state"] == "agree"

    beyond = decide_gain(
        [_route("native_frame", 1000.0, 0.02), _route("drizzle", 1051.0, 0.02)]
    )

    assert beyond.state == "inconclusive" and beyond.value is None

    # Three routes that agree pairwise give the gain of the first in the
    # ranking, whatever their order.
    three = decide_gain(
        [
            _route("coadd", 1020.0, 0.02),
            _route("drizzle", 1010.0, 0.02),
            _route("native_frame", 1000.0, 0.02),
        ]
    )

    assert three.state == "agree" and three.route == "native_frame"
    assert [pair["state"] for pair in three.pairs] == ["agree"] * 3


def test_routes_stop_beyond_ten_per_cent_and_three_sigma() -> None:
    # With sigma 0.02 each, three combined sigma, 0.0848528, lie below ln 1.10
    # = 0.0953102: the pair stops as soon as |ln ratio| > 0.0953102.
    assert (
        decide_gain(
            [_route("native_frame", 1000.0, 0.02), _route("drizzle", 1101.0, 0.02)]
        ).state
        == "stop"
    )
    assert (
        decide_gain(
            [_route("native_frame", 1000.0, 0.02), _route("drizzle", 1099.0, 0.02)]
        ).state
        == "inconclusive"
    )

    # With sigma 0.05 each, three combined sigma are 0.212132: ln 1.25 =
    # 0.2231 stops, ln 1.20 = 0.1823 is inconclusive.
    wide = [_route("native_frame", 1000.0, 0.05)]

    assert decide_gain([*wide, _route("drizzle", 1250.0, 0.05)]).state == "stop"
    assert decide_gain([*wide, _route("drizzle", 1200.0, 0.05)]).state == (
        "inconclusive"
    )

    # A pair that stops wins over one that is inconclusive; one inconclusive
    # pair wins over pairs that agree.
    stopped = decide_gain(
        [
            _route("native_frame", 1000.0, 0.02),
            _route("drizzle", 1060.0, 0.02),
            _route("coadd", 1110.0, 0.02),
        ]
    )
    unsure = decide_gain(
        [
            _route("native_frame", 1000.0, 0.02),
            _route("drizzle", 1010.0, 0.02),
            _route("coadd", 1070.0, 0.02),
        ]
    )

    assert stopped.state == "stop" and stopped.value is None
    assert any("disagree" in warning for warning in stopped.warnings)
    assert unsure.state == "inconclusive"
    assert [pair["state"] for pair in unsure.pairs] == [
        "agree",
        "inconclusive",
        "inconclusive",
    ]


def test_a_witness_vetoes_beyond_three_combined_sigma() -> None:
    # The gain of native_frame, sigma 0.02, and a two-sided witness of sigma
    # 0.01, the measured route on the pixels of the target: three combined
    # sigma are 0.0670820, a ratio of 1.069383.
    kept = decide_gain(
        [
            _route("native_frame", 1000.0, 0.02),
            _route("measured", 1069.0, 0.01, voting=False),
        ]
    )
    vetoed = decide_gain(
        [
            _route("native_frame", 1000.0, 0.02),
            _route("measured", 1070.0, 0.01, voting=False),
        ]
    )

    assert kept.state == "unconfirmed" and not kept.vetoes[0]["vetoes"]
    assert vetoed.state == vetoed.routes_state == "veto"
    assert (vetoed.value, vetoed.route) == (None, None)
    assert vetoed.proposed["route"] == "native_frame"
    assert vetoed.vetoes[0]["vetoes"] and vetoed.vetoes[0]["rule"] == "two_sided"
    assert vetoed.vetoes[0]["log_ratio"] == pytest.approx(math.log(1.07))

    # A witness vetoes routes that agree as well: ln 0.9 = -0.1054.
    agreed = decide_gain(
        [
            _route("native_frame", 1000.0, 0.02),
            _route("drizzle", 1010.0, 0.02),
            _route("measured", 900.0, 0.01, voting=False),
        ]
    )

    assert agreed.state == "veto"


def test_each_veto_rule_stops_a_gain_only_on_its_side() -> None:
    # The gain of native_frame, 1000 with sigma 0.02, against witnesses of
    # sigma 0.01: three combined sigma are 0.0670820, the ratios 1.069383
    # above the gain and 0.935118 below it. A lower bound stops only a gain
    # below it: 1070 does, 1069 and 700 do not. An upper bound stops only a
    # gain above it: 935 does, 936 and 2000 do not. None never stops, and its
    # z, ln 2 / 0.0223607 = 30.998, is recorded.
    def decided(value, rule, name="measured"):
        witness = _route(name, value, 0.01, voting=False, veto=rule)

        return decide_gain([_route("native_frame", 1000.0, 0.02), witness])

    lower = {
        value: decided(value, "lower_bound", "measured_sky")
        for value in (1069.0, 1070.0, 700.0)
    }
    upper = {value: decided(value, "upper_bound") for value in (936.0, 935.0, 2000.0)}
    never = decided(2000.0, "none")

    assert [decision.state for decision in lower.values()] == [
        "unconfirmed",
        "veto",
        "unconfirmed",
    ]
    assert [decision.state for decision in upper.values()] == [
        "unconfirmed",
        "veto",
        "unconfirmed",
    ]
    assert never.state == "unconfirmed" and not never.vetoes[0]["vetoes"]
    assert never.vetoes[0]["z"] == pytest.approx(
        math.log(2.0) / math.hypot(0.02, 0.01), rel=1e-12
    )
    assert {decision.vetoes[0]["rule"] for decision in lower.values()} == {
        "lower_bound"
    }
    assert any("lies below the lower bound" in w for w in lower[1070.0].warnings)
    assert any("lies above the upper bound" in w for w in upper[935.0].warnings)
    # A witness of a sky level records 1 - g_w / g, here 0.3; others do not.
    assert lower[700.0].vetoes[0]["non_poisson_share"] == pytest.approx(0.3, rel=1e-12)
    assert "non_poisson_share" not in upper[936.0].vetoes[0]


def test_a_sky_level_thirty_per_cent_low_or_a_suspect_measured_route_never_vetoes():
    # A sky level whose variance is 30 per cent read noise gives a witness 30
    # per cent below the gain, B / s**2 = 700 against 1000: as a lower bound
    # it never vetoes a correct gain, and it records the share 0.3. A
    # measured route refused by its own checks, veto rule none, never vetoes,
    # above or below the gain.
    level, scale = 7000.0, math.sqrt(10.0)
    sky = sky_level_gain(level, sky_scale=scale, pixels=1_000_000, noise_kernel=WHITE)
    correct = _route("native_frame", 1000.0, 0.02)

    assert sky.value == pytest.approx(700.0, rel=1e-12) and sky.veto == "lower_bound"

    with_sky = decide_gain([correct, sky])

    assert with_sky.state == "unconfirmed" and not with_sky.vetoes[0]["vetoes"]
    assert with_sky.vetoes[0]["non_poisson_share"] == pytest.approx(0.3, rel=1e-12)

    for value in (2000.0, 500.0):
        suspect = _route("measured", value, 0.01, voting=False, veto="none")
        decision = decide_gain([correct, suspect])

        assert decision.state == "unconfirmed"
        assert not decision.vetoes[0]["vetoes"]


def test_a_suspect_witness_far_from_the_gain_is_shown_without_a_veto() -> None:
    # ln(2000 / 1000) = 0.693 lies 0.693 / hypot(0.02, 0.01) = 31 combined
    # sigma from the gain, ln(1100 / 1000) = 0.0953 lies 4.3; ln(1050 / 1000)
    # = 0.0488 lies 2.2, below the 3 of the warning.
    correct = _route("native_frame", 1000.0, 0.02)

    for value, warned in ((2000.0, True), (1100.0, True), (1050.0, False)):
        suspect = _route("measured", value, 0.01, voting=False, veto="none")
        decision = decide_gain([correct, suspect])
        shown = [w for w in decision.warnings if "does not veto it" in w]

        assert decision.state == "unconfirmed" and not decision.vetoes[0]["vetoes"]
        assert len(shown) == int(warned)

        if warned:
            assert "witness measured" in shown[0] and "suspect" in shown[0]


def test_one_route_that_votes_is_unconfirmed() -> None:
    # A sigma of exactly 0.05 votes. The witness, 5 per cent off with sigma
    # 0.08, lies within 3 sqrt(0.05**2 + 0.08**2) = 0.283 of it.
    decision = decide_gain(
        [
            _route("native_frame", 1000.0, 0.05),
            _absent_route("drizzle"),
            _route("measured", 1050.0, 0.08, voting=False),
        ]
    )

    assert decision.state == "unconfirmed"
    assert (decision.value, decision.route) == (1000.0, "native_frame")
    assert decision.witnesses == ("measured",)
    assert any("Only the route native_frame votes" in w for w in decision.warnings)


def test_no_route_that_votes_requires_a_declaration() -> None:
    # A route that votes by itself with a sigma above 0.05 is a witness.
    decision = decide_gain(
        [
            _route("native_frame", 1000.0, 0.0501),
            _route("measured_sky", 1000.0, 0.003, voting=False, veto="lower_bound"),
        ]
    )

    assert decision.state == "declaration_required" and decision.value is None
    assert decision.voting == ()
    assert decision.witnesses == ("native_frame", "measured_sky")
    assert any("exceeds the voting limit" in w for w in decision.warnings)
    assert decide_gain([]).state == "declaration_required"


DISAGREEING = [
    _route("native_frame", 1000.0, 0.02),
    _route("drizzle", 1101.0, 0.02),
    _route("measured_sky", 1000.0, 0.003, voting=False, veto="lower_bound"),
]
"""Two routes that disagree, ln 1.101 = 0.0962 beyond ln 1.10, and a witness
of the sky level, a lower bound of the gain."""


def test_a_declared_route_settles_a_disagreement() -> None:
    # Against drizzle, ln(1000 / 1101) = -0.0962: beyond 3 x 0.0282843 =
    # 0.0849 for native_frame, which votes and is compared on both sides;
    # the witness, a lower bound at 1000, lies below the declared gain and
    # is not contradicted.
    decision = decide_gain(
        DISAGREEING,
        declaration={"route": "drizzle", "reason": "The exposures are known."},
    )

    assert decision.state == "declared" and decision.routes_state == "stop"
    assert (decision.value, decision.sigma, decision.route) == (1101.0, 0.02, "drizzle")
    comparisons = {
        comparison["route"]: comparison
        for comparison in decision.declaration["comparisons"]
    }

    assert {name for name, item in comparisons.items() if item["contradicts"]} == {
        "native_frame"
    }
    assert comparisons["native_frame"]["rule"] == "two_sided"
    assert comparisons["measured_sky"]["rule"] == "lower_bound"
    assert sum("contradicts the route" in w for w in decision.warnings) == 1
    assert any("The exposures are known." in w for w in decision.warnings)


def test_a_declared_gain_settles_a_disagreement() -> None:
    # The sigma of a declared gain is zero. 1050 lies within 3 x 0.02 = 0.06
    # of native_frame, ln(1000 / 1050) = -0.0488, and of drizzle, ln(1101 /
    # 1050) = 0.0474, and above the lower bound of the witness: it
    # contradicts nothing. 990 lies ln(1000 / 990) = 0.0101 below the lower
    # bound, beyond 3 x 0.003 = 0.009, and ln(1101 / 990) = 0.1063 below
    # drizzle, beyond 0.06.
    decision = decide_gain(
        DISAGREEING, declaration={"gain": 1050.0, "reason": "Measured on flats."}
    )
    below = decide_gain(
        DISAGREEING, declaration={"gain": 990.0, "reason": "Measured on flats."}
    )

    assert decision.state == "declared" and decision.routes_state == "stop"
    assert (decision.value, decision.sigma) == (1050.0, None)
    assert decision.route == "declared"
    assert not any(c["contradicts"] for c in decision.declaration["comparisons"])
    contradicted = {
        comparison["route"]
        for comparison in below.declaration["comparisons"]
        if comparison["contradicts"]
    }

    assert contradicted == {"drizzle", "measured_sky"}
    assert any("a lower bound of the gain" in w for w in below.warnings)
    json.dumps(decision.record(), allow_nan=False)


def test_a_declaration_applies_when_the_routes_agree_too() -> None:
    # The routes agree on native_frame; the declaration is applied anyway, as
    # a declared gain is in the noise model, and the agreement is recorded.
    routes = [_route("native_frame", 1000.0, 0.02), _route("drizzle", 1010.0, 0.02)]

    declared = decide_gain(routes, declaration={"gain": 1005.0, "reason": "Flats."})
    by_route = decide_gain(
        routes[:1], declaration={"route": "native_frame", "reason": "Header."}
    )

    assert declared.state == "declared" and declared.routes_state == "agree"
    assert declared.value == 1005.0
    assert not any(c["contradicts"] for c in declared.declaration["comparisons"])
    assert by_route.state == "declared" and by_route.routes_state == "unconfirmed"
    assert by_route.route == "native_frame"


@pytest.mark.parametrize(
    "declaration",
    [
        {"route": "native_frame", "gain": 10.0, "reason": "Both."},
        {"reason": "Neither."},
        {"route": "native_frame", "reason": "   "},
        {"route": "native_frame", "reason": "Extra.", "note": 1},
        {"gain": -1.0, "reason": "Negative."},
        {"gain": math.nan, "reason": "Not a number."},
        {"gain": True, "reason": "A boolean."},
        {"route": "coadd", "reason": "Not among the routes."},
        {"route": "drizzle", "reason": "Does not apply."},
        {"route": "declared", "reason": "The declared route."},
        {"route": "elsewhere", "reason": "Unknown."},
    ],
)
def test_an_invalid_declaration_raises(declaration) -> None:
    routes = [_route("native_frame", 1000.0, 0.02), _absent_route("drizzle")]

    with pytest.raises(ValueError):
        decide_gain(routes, declaration=declaration)


def test_the_routes_compared_are_checked() -> None:
    native = _route("native_frame", 1000.0, 0.02)

    with pytest.raises(TypeError, match="declaration"):
        decide_gain([native], declaration="the header")

    with pytest.raises(TypeError, match="list or a tuple"):
        decide_gain(native)

    with pytest.raises(TypeError, match="GainRoute"):
        decide_gain([native, {"name": "drizzle"}])

    with pytest.raises(ValueError, match="more than once"):
        decide_gain([native, native])

    # "declared" names no route: the record refuses it when it is built.
    with pytest.raises(ValueError, match="declaration"):
        decide_gain([_route("declared", 1000.0, 0.0)])


def test_a_witness_is_described_with_a_period_before_its_inputs() -> None:
    witness = _route("drizzle", 1000.0, 0.08, voting=False, reason="A witness")
    voting = _route("native_frame", 1000.0, 0.02)

    assert "; A witness. Inputs: {" in gain_module._describe(witness)
    assert "; votes. Inputs: {" in gain_module._describe(voting)


# --- The source variance absent and the witnesses of a sky level --------------------


def test_the_source_variance_is_absent_below_one_per_cent_of_the_sky() -> None:
    # s = 2 and a bound of 100: max(peak, 0) / (100 x 4) against 0.01.
    absent = source_variance_absent(3.0, sky_scale=2.0, gain_lower_bound=100.0)
    present = source_variance_absent(5.0, sky_scale=2.0, gain_lower_bound=100.0)
    edge = source_variance_absent(4.0, sky_scale=2.0, gain_lower_bound=100.0)
    negative = source_variance_absent(-1.0, sky_scale=2.0, gain_lower_bound=100.0)
    unbounded = source_variance_absent(3.0, sky_scale=2.0, gain_lower_bound=None)

    assert (absent["state"], absent["ratio"]) == ("absent", pytest.approx(0.0075))
    assert (present["state"], present["ratio"]) == ("present", pytest.approx(0.0125))
    assert edge["state"] == "present"
    assert (negative["state"], negative["ratio"]) == ("absent", 0.0)
    assert unbounded["state"] == "declaration_required"
    assert unbounded["ratio"] is None
    json.dumps(absent, allow_nan=False)

    with pytest.raises(ValueError):
        source_variance_absent(math.nan, sky_scale=2.0, gain_lower_bound=100.0)

    with pytest.raises(ValueError):
        source_variance_absent(3.0, sky_scale=2.0, gain_lower_bound=0.0)


def test_the_witness_of_a_sky_level_subtracts_the_dark_variance() -> None:
    # B = 1000, s = 2, D = 1: g = 1000 / 3. White noise on N = 10 000 pixels:
    # SE(s) / s = sqrt(1 / 20 000) = 0.00707107, and sigma = 2 x 0.00707107
    # x 4 / 3 = 0.0188562.
    witness = sky_level_gain(
        1000.0, sky_scale=2.0, pixels=10_000, noise_kernel=WHITE, dark_variance=1.0
    )
    plain = sky_level_gain(1000.0, sky_scale=2.0, pixels=10_000, noise_kernel=WHITE)
    correlated = sky_level_gain(
        1000.0, sky_scale=2.0, pixels=10_000, noise_kernel=KERNEL
    )

    assert witness.applicable and not witness.voting and witness.reason
    assert witness.veto == "lower_bound"
    assert witness.value == pytest.approx(1000.0 / 3.0, rel=1e-12)
    assert witness.sigma == pytest.approx(0.0188562, rel=1e-5)
    assert plain.value == pytest.approx(250.0, rel=1e-12)
    assert plain.sigma == pytest.approx(2.0 * math.sqrt(1.0 / 20_000), rel=1e-12)
    assert correlated.sigma == pytest.approx(
        2.0 * math.sqrt(float(np.sum(KERNEL**2)) / 20_000), rel=1e-12
    )

    # The guard: a level of 7.5 sky scales is not a sky.
    guarded = sky_level_gain(15.0, sky_scale=2.0, pixels=10_000, noise_kernel=WHITE)
    dark = sky_level_gain(
        1000.0, sky_scale=2.0, pixels=10_000, noise_kernel=WHITE, dark_variance=4.0
    )

    assert not guarded.applicable and "Declare the gain" in guarded.reason
    assert not dark.applicable and "dark variance" in dark.reason

    # The source of the dark variance is the documentation that the routes
    # cite, one constant, still exported here.
    assert gain_module.SDSS_FRAME_DOCUMENTATION is gain_routes.SDSS_FRAME_DOCUMENTATION
    assert "SDSS_FRAME_DOCUMENTATION" in gain_module.__all__

    for arguments in (
        {"sky_level": -1.0},
        {"sky_level": 1000.0, "dark_variance": -0.5},
        {"sky_level": 1000.0, "pixels": 0},
    ):
        with pytest.raises(ValueError):
            sky_level_gain(
                **{
                    "sky_scale": 2.0,
                    "pixels": 10_000,
                    "noise_kernel": WHITE,
                    **arguments,
                }
            )


# --- The stage on the synthetic stage pipeline ----------------------------------

CENTRE = (300.27, 299.87)
"""The target position of the 601-pixel scenes, near the pixel (300, 300)."""

NEIGHBOUR = (25, -20)
"""Offset, in pixels, of the compact neighbour from the target position."""

SKY_LEVEL = 100.0
"""The sky level left in the image, in sky scales, for the measured sky."""

NOISE_IDENTITY = sha256_hex(b"the noise product of the tests")
"""A digest that stands for the identity of a noise product built here."""


@pytest.fixture(autouse=True)
def _fresh_headers():
    """Start and end every test without headers kept for reuse."""
    opening.forget_kept_headers()
    yield
    opening.forget_kept_headers()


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


def _built_noise(sky, kernel, *, kernels=None, identity=NOISE_IDENTITY):
    """Return a Noise built directly on ``sky`` for the tests that need no run
    of the noise stage. The gain stage reads its kernels, the identity of its
    sky, its own identity and, with a drizzle route, the sum of its kernel;
    the other fields hold placeholders."""
    kernels = (
        {"autocovariance": kernel, "field_separated": kernel}
        if kernels is None
        else kernels
    )

    return Noise(
        kernel=kernel,
        estimator="autocovariance",
        trigger=(),
        field_widths_mandatory=False,
        kernels=MappingProxyType(dict(kernels)),
        kernel_sum=float(np.sum(kernel)),
        kernel_sum_sd=0.0,
        stability=MappingProxyType({}),
        plateau=MappingProxyType({}),
        vecchia_order=24,
        vecchia_factor=1.0,
        vecchia_replica_share=1.0,
        sky_scale=float(sky.scale),
        sky_identity=sky.identity,
        mask_identity=NOISE_IDENTITY,
        identity=identity,
        warnings=(),
        record=MappingProxyType({}),
    )


def _kernel_of(noise):
    """Return the kernel of a noise product that the gain stage uses, by its
    rule: the field-separated kernel, else the autocovariance kernel."""
    for estimator in ("field_separated", "autocovariance"):
        if noise.kernels[estimator] is not None:
            return noise.kernels[estimator], estimator

    raise AssertionError("The noise product of the tests holds no kernel.")


def _stages(tmp_path: Path, image, *, header=None, run_noise=False):
    """Write ``image`` and run the stages up to the sky, and the noise
    product: the noise stage at its fewest replicas, or a Noise built on the
    kernel of the sky region."""
    opening.forget_kept_headers()
    path = tmp_path / "image.fits"
    fits.PrimaryHDU(np.asarray(image, np.float32), header=header).writeto(path)
    opened = open_image(path, project_root=tmp_path)
    target = resolve_target(opened, {"x": CENTRE[0], "y": CENTRE[1]})
    made = resolve_cutout(opened, target, mode="auto")
    excluded = excluded_pixels(opened, made)
    sky = measure_sky(opened, made, excluded)

    if run_noise:
        noise = measure_noise(
            opened,
            made,
            excluded,
            sky,
            fitting_mask(made, excluded, sky),
            replicas=MINIMUM_REPLICAS,
            order_replicas=1,
        )
    else:
        noise = _built_noise(
            sky,
            calibrate_correlated_gaussian_noise(
                opened.pixels[sky.box.slices], sky.region
            ).correlation_kernel,
        )

    kernel, estimator = _kernel_of(noise)

    return SimpleNamespace(
        opened=opened,
        cutout=made,
        excluded=excluded,
        sky=sky,
        noise=noise,
        kernel=kernel,
        estimator=estimator,
    )


@pytest.fixture(scope="module")
def with_sky(tmp_path_factory):
    """The stages of a scene with a sky level of 100 and a PSF FWHM of 3
    pixels in its header, with the noise stage at its fewest replicas."""
    header = fits.Header()
    header["FWHM"] = 3.0
    header["FWHMUNIT"] = "pixels"

    return _stages(
        tmp_path_factory.mktemp("with_sky"),
        _galaxy() + SKY_LEVEL,
        header=header,
        run_noise=True,
    )


@pytest.fixture(scope="module")
def without_sky(tmp_path_factory):
    """The stages of a sky-subtracted scene without a FWHM in its header, with
    a Noise built on its sky."""
    return _stages(tmp_path_factory.mktemp("without_sky"), _galaxy(seed=2))


def _measure(stages, **settings):
    return measure_gain(
        stages.opened,
        stages.cutout,
        stages.excluded,
        stages.sky,
        stages.noise,
        **settings,
    )


def _sky_gain(stages) -> float:
    return stages.sky.level / stages.sky.scale**2


def _named(gain, name):
    return next(route for route in gain.routes if route.name == name)


def test_an_agreeing_route_gives_the_gain(with_sky) -> None:
    gain_of_sky = _sky_gain(with_sky)
    single = _measure(
        with_sky, routes=[_route("native_frame", 1.02 * gain_of_sky, 0.02)]
    )
    pair = _measure(
        with_sky,
        routes=(
            _route("coadd", gain_of_sky, 0.02),
            _route("native_frame", 1.02 * gain_of_sky, 0.02),
        ),
    )

    assert single.state == "unconfirmed" and single.route == "native_frame"
    assert single.value == pytest.approx(1.02 * gain_of_sky, rel=1e-12)
    assert single.sigma == 0.02
    assert pair.state == "agree" and pair.route == "native_frame"
    assert [route.name for route in pair.routes] == [
        "native_frame",
        "coadd",
        "measured",
        "measured_sky",
    ]

    # The kernel is the field-separated one of the noise product, recorded
    # with its digest; the measured sky, by hand: B / s**2 and 2 sqrt(sum
    # rho**2 / (2 N)), a lower bound of the gain.
    assert with_sky.estimator == "field_separated"
    assert single.record["settings"]["noise_kernel"] == {
        "estimator": "field_separated",
        "sha256": array_sha256(with_sky.kernel),
    }
    assert single.record["noise_identity"] == with_sky.noise.identity
    sky_route = _named(single, "measured_sky")
    pixels = int(np.count_nonzero(with_sky.sky.region))

    assert sky_route.applicable and not sky_route.voting
    assert sky_route.veto == "lower_bound"
    assert sky_route.value == pytest.approx(gain_of_sky, rel=1e-12)
    assert sky_route.sigma == pytest.approx(
        2.0 * math.sqrt(float(np.sum(with_sky.kernel**2)) / (2.0 * pixels)), rel=1e-12
    )
    # The galaxy is far too faint for the measured route at this gain.
    measured = _named(single, "measured")

    assert not measured.applicable and "fewer than the" in measured.reason
    assert single.record["hint"] == {
        "value": single.routes[0].value,
        "from": "native_frame",
    }
    assert single.record["source_correlation"] is None


def test_a_gain_below_the_lower_bound_of_the_sky_stops_with_the_remedy(
    with_sky,
) -> None:
    # The measured sky bounds the gain from below: a route at half of it lies
    # ln 2 below the bound and is vetoed, and the stage stops with the
    # remedy; a declaration settles it, warning of the bound it contradicts.
    gain_of_sky = _sky_gain(with_sky)
    low = [_route("native_frame", 0.5 * gain_of_sky, 0.02)]

    with pytest.raises(ValueError) as stop:
        _measure(with_sky, routes=low)

    message = str(stop.value)

    assert "A witness vetoes" in message
    assert "lies below the lower bound measured_sky" in message
    assert "native_frame" in message and "measured_sky" in message
    assert 'declaration={"route": "<name>", "reason": "<why>"}' in message
    assert 'declaration={"gain"' in message

    declared = _measure(
        with_sky,
        routes=low,
        declaration={"route": "native_frame", "reason": "The calibration is known."},
    )

    assert declared.state == "declared" and declared.decision.routes_state == "veto"
    assert declared.value == pytest.approx(0.5 * gain_of_sky, rel=1e-12)
    assert any("contradicts the route measured_sky" in w for w in declared.warnings)


def test_a_sky_level_thirty_per_cent_low_never_vetoes_a_correct_gain(with_sky):
    # A gain at the measured sky over 0.7, the sky variance 30 per cent other
    # than the Poisson noise of its level: no veto, the share 0.3 recorded.
    # A declared gain 1.5 times the gain of the sky lies above the bound and
    # contradicts nothing.
    gain_of_sky = _sky_gain(with_sky)
    correct = _measure(
        with_sky, routes=[_route("native_frame", gain_of_sky / 0.7, 0.02)]
    )
    declared = _measure(
        with_sky, declaration={"gain": 1.5 * gain_of_sky, "reason": "Flats."}
    )
    veto = next(
        item for item in correct.decision.vetoes if item["route"] == "measured_sky"
    )

    assert correct.state == "unconfirmed"
    assert veto["rule"] == "lower_bound" and not veto["vetoes"]
    assert veto["non_poisson_share"] == pytest.approx(0.3, rel=1e-12)
    comparisons = declared.decision.declaration["comparisons"]

    assert declared.state == "declared"
    assert not any(comparison["contradicts"] for comparison in comparisons)


def test_on_a_coadd_the_witnesses_of_a_sky_level_never_stop_a_gain(with_sky) -> None:
    # A coadd route at half the gain of the sky: on a coadd the sky levels
    # bound nothing, so neither the measured sky nor a sky level given
    # vetoes it; the routes given enter the settings as they were given.
    gain_of_sky = _sky_gain(with_sky)
    level = sky_level_gain(
        with_sky.sky.level,
        sky_scale=with_sky.sky.scale,
        pixels=int(np.count_nonzero(with_sky.sky.region)),
        noise_kernel=with_sky.kernel,
    )
    gain = _measure(
        with_sky, routes=[_route("coadd", 0.5 * gain_of_sky, 0.02), level]
    )

    assert gain.state == "unconfirmed" and gain.route == "coadd"

    for name in ("measured_sky", "sky_level"):
        route = _named(gain, name)

        assert route.veto == "none" and "coadd" in route.reason

    assert all(not item["vetoes"] for item in gain.decision.vetoes)
    given = {item["name"]: item for item in gain.record["settings"]["routes"]}

    assert given["sky_level"]["veto"] == "lower_bound"


def test_a_drizzle_route_records_the_sum_of_the_kernel_over_its_resampling_factor(
    with_sky,
) -> None:
    gain_of_sky = _sky_gain(with_sky)
    drizzle = GainRoute(
        name="drizzle",
        applicable=True,
        value=gain_of_sky,
        sigma=0.04,
        voting=True,
        inputs={"resampling_factor": {"value": 4.18}},
    )
    absent = _absent_route("drizzle")

    recorded = _measure(with_sky, routes=[drizzle]).record["source_correlation"]
    missing = _measure(
        with_sky, routes=[absent], declaration={"gain": gain_of_sky, "reason": "Known."}
    ).record["source_correlation"]

    assert recorded["ratio"] == pytest.approx(
        with_sky.noise.kernel_sum / 4.18, rel=1e-12
    )
    assert recorded["kernel_estimator"] == with_sky.noise.estimator
    assert recorded["resampling_factor"] == 4.18
    assert missing["ratio"] is None and "resampling factor" in missing["reason"]


def test_the_same_inputs_give_the_same_record_and_the_same_bytes(
    with_sky, tmp_path
) -> None:
    # The whole records are equal, the durations outside them, and the two
    # products saved under two roots of the store have manifests of the
    # same bytes, so every file they list has the same bytes too.
    routes = [_route("native_frame", _sky_gain(with_sky), 0.02)]
    first = _measure(with_sky, routes=routes)
    second = _measure(with_sky, routes=routes)
    other = _measure(with_sky, routes=routes, seed=1)

    assert first.identity == second.identity != other.identity
    assert dict(first.record) == dict(second.record)
    assert "seconds" not in first.record
    assert set(first.seconds) == {"measured_route", "stage"}
    json.dumps(dict(first.record), allow_nan=False)

    product = first.product()
    store = ProductStore(tmp_path / "products")
    store.save(product)
    loaded = store.load(GAIN_STAGE, identity=first.identity)

    assert product.stage == GAIN_STAGE and product.version == 1
    assert loaded.identity == first.identity
    assert dict(loaded.record) == dict(product.record)
    assert loaded.arrays == {} and loaded.images == {}
    assert first.record["fixed_input"].startswith("The effective gain is a fixed")

    one = ProductStore(tmp_path / "one").save(first.product())
    two = ProductStore(tmp_path / "two").save(second.product())

    assert (one / MANIFEST_NAME).read_bytes() == (two / MANIFEST_NAME).read_bytes()


def test_the_stage_takes_the_noise_product_of_the_same_sky(
    with_sky, without_sky
) -> None:
    routes = [_route("native_frame", _sky_gain(with_sky), 0.02)]

    with pytest.raises(TypeError, match="Noise of measure_noise"):
        measure_gain(
            with_sky.opened,
            with_sky.cutout,
            with_sky.excluded,
            with_sky.sky,
            with_sky.kernel,
        )

    with pytest.raises(ValueError, match="another sky"):
        measure_gain(
            with_sky.opened,
            with_sky.cutout,
            with_sky.excluded,
            with_sky.sky,
            without_sky.noise,
        )

    # Without the field-separated kernel the stage takes the autocovariance
    # kernel; without either it stops; the identity of the noise product
    # enters the identity of the gain.
    autocovariance = with_sky.noise.kernels["autocovariance"]
    fallback = dataclasses.replace(
        with_sky.noise,
        kernels=MappingProxyType(
            {"autocovariance": autocovariance, "field_separated": None}
        ),
    )
    empty = dataclasses.replace(
        with_sky.noise,
        kernels=MappingProxyType({"autocovariance": None, "field_separated": None}),
    )
    renamed = dataclasses.replace(with_sky.noise, identity=sha256_hex(b"another"))

    def with_noise(noise):
        return SimpleNamespace(**{**vars(with_sky), "noise": noise})

    base = _measure(with_sky, routes=routes)
    other = _measure(with_noise(fallback), routes=routes)
    moved = _measure(with_noise(renamed), routes=routes)

    assert other.record["settings"]["noise_kernel"] == {
        "estimator": "autocovariance",
        "sha256": array_sha256(autocovariance),
    }
    assert moved.identity != base.identity
    assert moved.record["noise_identity"] == sha256_hex(b"another")

    with pytest.raises(ValueError, match="no kernel"):
        _measure(with_noise(empty), routes=routes)


def test_a_declared_fwhm_replaces_the_header(without_sky) -> None:
    # The header gives no FWHM: a declared one lets the measured route keep
    # other sources away, enters the settings and the identity, and the
    # record keeps the reading of the header beside it.
    bound = {"value": 1.0e6, "reason": "The shortest exposure times the gain."}
    declared_fwhm = {"pixels": 3.0, "reason": "The FWHM of the PSF product."}

    plain = _measure(without_sky, gain_lower_bound=bound)
    declared = _measure(without_sky, gain_lower_bound=bound, psf_fwhm=declared_fwhm)
    record = declared.record["domain"]["psf_fwhm"]

    assert "FWHM" in _named(plain, "measured").reason
    assert "FWHM" not in _named(declared, "measured").reason
    assert (record["pixels"], record["from"]) == (3.0, "declared")
    assert record["reason"] == "The FWHM of the PSF product."
    assert record["header"]["pixels"] is None
    assert declared.record["settings"]["psf_fwhm"] == declared_fwhm
    assert plain.record["domain"]["psf_fwhm"]["from"] == "header"
    assert declared.identity != plain.identity


def test_a_weight_map_enters_the_identity_of_the_stage(with_sky) -> None:
    routes = [_route("native_frame", _sky_gain(with_sky), 0.02)]
    plain = _measure(with_sky, routes=routes)
    weighted = _measure(
        with_sky, routes=routes, weight=np.ones(with_sky.opened.pixels.shape)
    )

    assert plain.identity != weighted.identity
    assert plain.record["settings"]["weight"] is None
    assert weighted.record["settings"]["weight"] is not None
    assert weighted.state == "unconfirmed"


def test_the_pixels_of_the_target_make_the_measured_route_a_witness(
    with_sky, monkeypatch
) -> None:
    # A measured route that applies and votes, put in place of the real one.
    gain_of_sky = _sky_gain(with_sky)

    def measured(image, **settings):
        return _route("measured", gain_of_sky, 0.02)

    monkeypatch.setattr(gain_module, "measured_gain", measured)
    routes = [_route("native_frame", gain_of_sky, 0.02)]

    shared = _measure(with_sky, routes=routes)
    own = _measure(with_sky, routes=routes, use_target=True)

    assert shared.state == "agree" and "measured" in shared.decision.voting
    assert own.state == "unconfirmed"
    assert not _named(own, "measured").voting
    assert "by declaration" in _named(own, "measured").reason

    # Only a route that votes makes it a witness: the measured sky never
    # votes, and a route whose sigma exceeds the voting limit does not.
    alone = _measure(with_sky, use_target=True)
    wide = _measure(
        with_sky, routes=[_route("native_frame", gain_of_sky, 0.08)], use_target=True
    )

    assert alone.state == "unconfirmed" and alone.route == "measured"
    assert wide.state == "unconfirmed" and wide.route == "measured"


def test_the_source_variance_absent_gives_a_product_without_a_gain(
    without_sky,
) -> None:
    # No route applies: the sky level is near zero and the header has no FWHM.
    # The brightest pixel of the target over the bound and s**2, by hand.
    stages = without_sky
    box = stages.sky.box.slices
    image = stages.opened.pixels[box] - stages.sky.level
    target = (stages.cutout.detection.labels[box] == stages.cutout.selection.label) & (
        ~stages.excluded.pixels[box]
    )
    peak = float(np.max(image[target]))
    bound = {"value": 1.0e6, "reason": "The shortest exposure times the gain."}

    gain = _measure(stages, gain_lower_bound=bound)

    assert gain.state == "absent"
    assert (gain.value, gain.route, gain.sigma) == (None, None, None)
    assert gain.absent["ratio"] == pytest.approx(
        peak / (1.0e6 * stages.sky.scale**2), rel=1e-12
    )
    assert not _named(gain, "measured_sky").applicable
    assert "FWHM" in _named(gain, "measured").reason
    assert gain.record["hint"]["from"] == "gain_lower_bound"

    with pytest.raises(ValueError, match="gain_lower_bound"):
        _measure(stages)

    with pytest.raises(ValueError, match="source variance is present"):
        _measure(stages, gain_lower_bound={"value": 1.0, "reason": "Too low."})

    declared = _measure(stages, declaration={"gain": 3.0, "reason": "Known."})

    assert declared.state == "declared" and declared.value == 3.0


# --- The failure paths -------------------------------------------------------------


@pytest.mark.parametrize("wrong", ["opened", "cutout", "excluded", "sky", "noise"])
def test_the_stage_refuses_inputs_of_the_wrong_type(with_sky, wrong) -> None:
    inputs = {
        "opened": with_sky.opened,
        "cutout": with_sky.cutout,
        "excluded": with_sky.excluded,
        "sky": with_sky.sky,
        "noise": with_sky.noise,
    }
    inputs[wrong] = object()

    with pytest.raises(TypeError, match="measure_gain takes"):
        measure_gain(**inputs)


def test_the_stage_refuses_products_of_another_cutout(with_sky, without_sky) -> None:
    with pytest.raises(ValueError, match="sky was measured on another cutout"):
        measure_gain(
            with_sky.opened,
            with_sky.cutout,
            with_sky.excluded,
            without_sky.sky,
            with_sky.noise,
        )

    with pytest.raises(ValueError, match="other pixels"):
        measure_gain(
            with_sky.opened,
            without_sky.cutout,
            with_sky.excluded,
            with_sky.sky,
            with_sky.noise,
        )


def _bad_kernels():
    asymmetric = WHITE.copy()
    asymmetric[8, 9] = 0.3
    blank = WHITE.copy()
    blank[0, 0] = np.nan

    return [
        (np.ones((15, 15)), ValueError),
        (0.99 * WHITE, ValueError),
        (asymmetric, ValueError),
        (blank, ValueError),
        (WHITE.astype(bool), TypeError),
    ]


@pytest.mark.parametrize(
    "kernel, error",
    _bad_kernels(),
    ids=["shape", "centre", "asymmetric", "not_finite", "boolean"],
)
def test_the_stage_refuses_a_bad_noise_kernel(with_sky, kernel, error) -> None:
    noise = _built_noise(with_sky.sky, kernel)

    with pytest.raises(error, match="noise kernel"):
        measure_gain(
            with_sky.opened,
            with_sky.cutout,
            with_sky.excluded,
            with_sky.sky,
            noise,
        )


@pytest.mark.parametrize(
    "routes, match",
    [
        ([("native_frame", 1.0), ("native_frame", 1.1)], "more than once"),
        ([("measured", 1.0)], "computes the measured route"),
        ([("measured_sky", 1.0)], "computes the measured route"),
        ([("declared", 1.0)], "label of a declared gain"),
    ],
    ids=["duplicate", "measured", "measured_sky", "declared"],
)
def test_the_stage_refuses_duplicate_or_reserved_routes(with_sky, routes, match):
    # A route named "declared" is refused when it is built: the record of a
    # route knows no such name.
    with pytest.raises(ValueError, match=match):
        given = [_route(name, value, 0.02) for name, value in routes]
        _measure(with_sky, routes=given)


@pytest.mark.parametrize(
    "settings, error, match",
    [
        ({"declaration": {"gain": 0.0, "reason": "Zero."}}, ValueError, "gain must"),
        ({"declaration": {"route": "native_frame"}}, ValueError, "exactly one"),
        ({"gain_lower_bound": {"value": 2.0}}, ValueError, "gain_lower_bound"),
        ({"gain_lower_bound": {"value": -2.0, "reason": "No."}}, ValueError, "value"),
        ({"psf_fwhm": {"pixels": 3.0}}, ValueError, "psf_fwhm"),
        ({"psf_fwhm": {"pixels": -3.0, "reason": "No."}}, ValueError, "psf_fwhm"),
        ({"psf_fwhm": {"pixels": 3.0, "reason": "  "}}, ValueError, "reason"),
        ({"use_target": 1}, TypeError, "use_target"),
        ({"weight": np.ones((3, 3))}, ValueError, "weight"),
        ({"bootstrap": MINIMUM_BOOTSTRAP - 1}, ValueError, "bootstrap"),
        ({"seed": -1}, ValueError, "seed"),
    ],
    ids=[
        "zero_gain",
        "no_reason",
        "bound_without_reason",
        "negative_bound",
        "fwhm_without_reason",
        "negative_fwhm",
        "fwhm_empty_reason",
        "use_target",
        "weight_shape",
        "bootstrap",
        "seed",
    ],
)
def test_the_stage_refuses_invalid_settings(with_sky, settings, error, match):
    with pytest.raises(error, match=match):
        _measure(with_sky, **settings)


def test_the_stage_refuses_a_noise_identity_that_is_not_a_digest(with_sky) -> None:
    noise = dataclasses.replace(with_sky.noise, identity="noise")

    with pytest.raises(ValueError, match="SHA-256"):
        measure_gain(
            with_sky.opened,
            with_sky.cutout,
            with_sky.excluded,
            with_sky.sky,
            noise,
        )
