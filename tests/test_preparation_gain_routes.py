"""The routes of the effective gain that read what a product records about the
exposures it was made from.

These tests check, on synthetic data only:

- the record of one route: real numbers for its value and sigma, copies of
  its mappings that nothing the caller holds can change, its veto rule, and
  ``"declared"`` as the label of a declared gain, never a route;
- the resampling factor of the separable model of the drizzle against the
  analytic gain per unit exposure time of the same model, for the Gaussian
  kernel at a pixfrac of 0.8 and for the square kernel at pixfracs of 0.8 and
  1.0, at a scale ratio of 0.6 with four exposures, and against the mean
  correlation sum of drizzled noise images built here from the definition of
  the kernel;
- the formula of the coadd route on a constructed table of exposures against
  a hand computation, with rows of another band, cut by ``ccd_cuts`` and off
  the target, the uncertainty of its resampling factor and the spread of the
  electrons per count of its rows;
- the drizzle route on a synthetic drizzled tile, whose header has the
  keywords and the types of a drizzled HST product and whose noise follows
  its weight map read as an inverse variance: ``T x K_res`` with a context
  map, counted over the block about the target, and without one, for a
  stated single pointing; the local full depth and the thresholds of the
  exposures counted by the weight map; the test of error weights; the kind
  of the weight map; the witnesses and their bracket, judged with the
  combined sigma at its edges, with the veto rule of a route that falls
  outside it or whose witness has no scatter; the scatter of the witnesses
  from simulated skies against independent white and resampled skies; the
  weight witness at several levels of the sky; the note on simulated skies
  whose embedding is heavily clipped; the spread of the exposure time on the
  block median of the weights and the structure of the raw weights; the
  source of the input scale; a route that does not vote; and the refusals;
- the reading of the drizzle keywords on its own;
- the JWST and native-frame formulas against hand computations, and the
  refusals of every route.

The synthetic values (exposure times, file names, coordinates, calibrations)
are invented; only the names and the types of the keywords and the columns
follow the products.
"""

from __future__ import annotations

import inspect
import json
import math

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import convolve, convolve1d, median_filter

from baymorph.preparation import gain_routes
from baymorph.preparation.gain_routes import (
    COADD_SYSTEMATIC,
    CONTEXT_COVERAGE_SHARE,
    DRIZZLE_MINIMUM_REPLICAS,
    DRIZZLE_SYSTEMATIC,
    ELECTRONS_PER_COUNT_SPREAD_NOTE,
    EMBEDDING_CLIPPING_NOTE,
    ERROR_WEIGHT_DEPTH,
    EXPOSURE_SPREAD_NOTE,
    JWST_RESAMPLE_SYSTEMATIC,
    LOCAL_SCALE_RANGE,
    NATIVE_FRAME_SYSTEMATIC,
    ROUTE_NAMES,
    ROUTE_RANKING,
    SDSS_FRAME_DOCUMENTATION,
    SKY_KERNEL_MINIMUM_PIXELS,
    VETO_RULES,
    VOTING_SIGMA,
    WCS_SCALE_TOLERANCE,
    WEIGHT_STRUCTURE_NOTE,
    WITNESS_SEED,
    WITNESS_SKIES,
    GainRoute,
    coadd_gain,
    drizzle_gain,
    drizzle_resampling_factor,
    jwst_resample_gain,
    read_drizzle_header,
    sdss_frame_gain,
)
from baymorph.preparation.noise import plateau_statistic, short_lag_sum

FACTOR_TOLERANCE = 0.02
"""Largest relative difference between the resampling factor and the
analytic gain per unit exposure time of the same model."""

NOISE_TOLERANCE = 0.04
"""Largest relative difference between the resampling factor and the mean
correlation sum of the drizzled noise images, about four standard deviations
of that mean."""

NOISE_IMAGES = 64
"""Number of drizzled noise images, each with its own dither pattern."""

FORMULA_TOLERANCE = 1e-12
"""Relative tolerance of a route against its hand computation."""

SKY_KERNEL_TOLERANCE = 0.075
"""Largest relative difference between the sky witness of the drizzle route
and the correlation sum of the noise of the synthetic tile, a choice: about
three standard deviations of the witness on the sky region of the tile, whose
relative scatter over 50 simulated skies is 2.4 per cent, with a mean within
0.1 per cent of the sum."""

VALIDATION_SKIES = 400
"""Number of simulated skies from which the validations of the scatter of the
witnesses take it, more than the :data:`WITNESS_SKIES` of the route to
sharpen the comparison: a standard deviation from 400 normal draws has a
relative standard error of 3.5 per cent, against 10.1 per cent from 50."""

WHITE_SCATTER_TOLERANCE = 0.15
"""Largest relative difference between the scatter of the weight witness from
its simulated skies and the standard deviation of ``ln F_w`` over independent
white skies on the same pixels, about three standard errors of their ratio
with :data:`VALIDATION_SKIES` skies each: a choice."""

RESAMPLING = np.array([[0.03, 0.11, 0.03], [0.11, 0.44, 0.11], [0.03, 0.11, 0.03]])
RESAMPLING = RESAMPLING / RESAMPLING.sum()
"""The 3 x 3 resampling of the tests of the measured gain, copied: its
correlation sum is ``1 / sum(w**2)`` = 4.07."""

RESAMPLED_KERNEL_SCATTER = 0.0509
"""Scatter of the sky witness, the standard deviation of ``ln K_sky``, on a
square sky of 100 x 100 pixels inside an image of 300 x 300, of white noise
convolved periodically with :data:`RESAMPLING`: 5.09 per cent over 5 000 such
skies, with a relative standard error of 1.0 per cent (computed with the
statistics of the noise stage, independently of the route)."""

RESAMPLED_SCATTER_TOLERANCE = 0.15
"""Largest relative difference between the scatter of the sky witness from its
simulated skies and :data:`RESAMPLED_KERNEL_SCATTER`: a choice. The scatter
from :data:`VALIDATION_SKIES` simulated skies of one image reads low on this
noise, from the noise of the correlation measured on that image: over 20
pairs of seeds of the image and of the skies its ratio to the reference was
0.96 on average, with a standard deviation of 0.035, about the relative
standard error of a standard deviation from 400 draws, and ranged from 0.87
to 1.01 (computed). The tolerance lies about three standard deviations below
the mean ratio; 10 per cent would fail one pair in twenty."""

EXPOSURE_TIME = 450.0
"""Exposure time of each synthetic exposure, in seconds."""

ROOTS = ("syn01", "syn02", "syn03", "syn04")
"""Roots of the four synthetic exposures, two chips each."""

INPUT_SCALE = 0.05
"""Declared input pixel scale, arcsec per pixel."""

SCALE_SOURCE = "nominal 0.05 arcsec of the synthetic inputs"
"""Declared source of the input pixel scale."""

OUTPUT_SCALE = 0.03
"""Declared output pixel scale and scale of the synthetic WCS."""

SIZE = 240
"""Side of the synthetic tile, in pixels."""

FULL_DEPTH = 1000.0
"""Weight of the full depth of the synthetic tile."""

RESAMPLING_FACTOR = 4.18
"""About the resampling factor of the drizzle of the synthetic header
(Gaussian kernel, pixfrac 0.8, scale ratio 0.6, four exposures), from which
the noise of the tile is scaled."""

WEIGHT_FACTOR = 0.95 * RESAMPLING_FACTOR
"""The weight factor ``F_w`` of the tile: its noise has the variance
``1 / (WEIGHT_FACTOR x weight)``, so that its weight map is an inverse
variance whose factor lies a little below the resampling factor."""

SIDE_TAP = 0.2774
"""Weight of the two side taps of the filter ``[w, 1, w]`` applied along each
axis to the white noise of the tile: the correlation of the result reaches
the lags up to 2, and its sum, ``(1 + 2 w)**4 / (1 + 2 w**2)**2`` = 4.389, is
about 1.05 times the resampling factor."""

CORRELATION_SUM = (1.0 + 2.0 * SIDE_TAP) ** 4 / (1.0 + 2.0 * SIDE_TAP**2) ** 2
"""The correlation sum of the noise of the tile."""

FULL = (120.0, 120.0)
"""A target at full depth, covered by the four exposures."""

PATCH_A = (slice(20, 61), slice(20, 61))
"""Rows and columns where the fourth exposure is missing and the weight is
0.8125 of the full depth: 3.25 exposures by the weight."""

TARGET_A = (40.0, 40.0)

PATCH_B = (slice(20, 61), slice(160, 201))
"""Rows and columns where the third and fourth exposures are missing and the
weight is 0.625 of the full depth: 2.5 exposures by the weight."""

TARGET_B = (180.0, 40.0)

PATCH_C = (slice(160, 201), slice(160, 201))
"""Rows and columns where the weight is 0.9 of the full depth, with every
exposure: 3.6 exposures by the weight."""

TARGET_C = (180.0, 180.0)

PATCH_D = (slice(100, 141), slice(190, 231))
"""Rows and columns where the weight is 1.2 times the full depth, with every
exposure: 4.8 exposures by the weight."""

TARGET_D = (210.0, 120.0)

EMPTY = (slice(200, 240), slice(0, 40))
"""Rows and columns without data."""

TARGET_EMPTY = (20.0, 220.0)

EDGE = (40.0, 61.0)
"""A target just outside the patch A, whose fit region straddles it."""

BLANK = (100.0, 200.0)
"""A target without a source, on the sky at full depth."""

GALAXIES = (FULL, TARGET_A, TARGET_B, EDGE, TARGET_C, TARGET_D)
"""The centres of the Gaussian galaxies of the tile."""


def _drizzle_header(**cards) -> fits.Header:
    """Return the header of a synthetic tile drizzled from four exposures of
    two chips with the Gaussian kernel; ``cards`` replaces cards, and a value
    of None removes the card."""
    header = fits.Header()
    header["TELESCOP"] = "HST"
    header["INSTRUME"] = "ACS"
    header["DETECTOR"] = "WFC"
    header["BUNIT"] = "ELECTRONS"
    header["EXPTIME"] = 8 * EXPOSURE_TIME
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRPIX1"] = 120.0
    header["CRPIX2"] = 120.0
    header["CRVAL1"] = 30.0
    header["CRVAL2"] = -10.0
    angle = math.radians(35.0)
    degrees = OUTPUT_SCALE / 3600.0
    header["CD1_1"] = -degrees * math.cos(angle)
    header["CD1_2"] = degrees * math.sin(angle)
    header["CD2_1"] = degrees * math.sin(angle)
    header["CD2_2"] = degrees * math.cos(angle)
    header["NDRIZIM"] = 8

    for number in range(1, 9):
        prefix = f"D{number:03d}"
        root = ROOTS[(number - 1) // 2]
        header[prefix + "VER"] = "synthetic drizzle"
        header[prefix + "DATA"] = f"{root}_flt_sci{1 + (number - 1) % 2}.fits"
        header[prefix + "DEXP"] = EXPOSURE_TIME
        header[prefix + "OUCO"] = ""
        header[prefix + "WTSC"] = EXPOSURE_TIME**2 / (OUTPUT_SCALE / INPUT_SCALE) ** 4
        header[prefix + "KERN"] = "gaussian"
        header[prefix + "PIXF"] = 0.8
        header[prefix + "EXKY"] = "exptime"
        header[prefix + "INUN"] = "counts"
        header[prefix + "OUUN"] = "cps"

    for keyword, value in cards.items():
        if value is None:
            del header[keyword]
        else:
            header[keyword] = value

    return header


def _disk(centre: tuple[float, float], radius: float, shape=(SIZE, SIZE)):
    """Return the pixels within ``radius`` of ``centre = (x, y)``."""
    yy, xx = np.indices(shape)

    return np.hypot(xx - centre[0], yy - centre[1]) <= radius


def _noise(rng: np.random.Generator, shape, taps) -> np.ndarray:
    """Return stationary Gaussian noise of unit variance: white noise filtered
    along each axis by ``taps``, periodically."""
    white = rng.normal(0.0, 1.0, shape)
    kernel = np.asarray(taps, dtype=float)
    noise = convolve1d(
        convolve1d(white, kernel, axis=0, mode="wrap"), kernel, axis=1, mode="wrap"
    )

    return noise / np.std(noise)


def _galaxies(centres, shape=(SIZE, SIZE)) -> np.ndarray:
    """Return Gaussian galaxies of peak 30 and standard deviation 4 pixels."""
    yy, xx = np.indices(shape)

    return sum(
        30.0 * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / 4.0**2)
        for x, y in centres
    )


def _tile(*, taps=(SIDE_TAP, 1.0, SIDE_TAP)) -> dict[str, np.ndarray]:
    """Return the image, the weight map, the context map and the galaxies of
    the tile.

    The weight map is the full depth with a scatter of 0.3 per cent, scaled in
    the patches and zero where there is no data; the image is noise of the
    variance ``1 / (WEIGHT_FACTOR x weight)``, filtered by ``taps``, plus a
    Gaussian galaxy at each target. The context map sets the eight bits of
    the inputs at full depth and in the patches C and D, six in the patch A
    and four in the patch B.
    """
    rng = np.random.default_rng(20)
    noise = _noise(rng, (SIZE, SIZE), taps)
    weight = FULL_DEPTH * (1.0 + 0.003 * rng.normal(0.0, 1.0, (SIZE, SIZE)))
    weight[PATCH_A] *= 0.8125
    weight[PATCH_B] *= 0.625
    weight[PATCH_C] *= 0.9
    weight[PATCH_D] *= 1.2
    weight[EMPTY] = 0.0
    depth = np.where(weight > 0.0, weight, FULL_DEPTH)
    galaxies = _galaxies(GALAXIES)
    image = noise / np.sqrt(WEIGHT_FACTOR * depth) + galaxies
    context = np.full((SIZE, SIZE), 0b11111111, dtype=np.int32)
    context[PATCH_A] = 0b00111111
    context[PATCH_B] = 0b00001111
    context[EMPTY] = 0

    return {"image": image, "weight": weight, "context": context, "galaxies": galaxies}


def _sky(target: tuple[float, float]) -> np.ndarray:
    """Return the sky region about a target: the tile beyond 30 pixels from
    every galaxy and from the target, with data."""
    sky = np.ones((SIZE, SIZE), dtype=bool)

    for centre in (*GALAXIES, target):
        sky &= ~_disk(centre, 30.0)

    sky[EMPTY] = False

    return sky


def _keywords(target=FULL, *, taps=(SIDE_TAP, 1.0, SIDE_TAP), **arrays) -> dict:
    """Return the keywords of the drizzle route on the tile, without
    ``single_pointing``; ``weight=True`` or ``context=True`` takes the map of
    the tile, and the other keywords replace the defaults."""
    tile = _tile(taps=taps)
    keywords = {
        "target": target,
        "image": tile["image"],
        "input_pixel_scale": INPUT_SCALE,
        "input_pixel_scale_source": SCALE_SOURCE,
        "output_pixel_scale": OUTPUT_SCALE,
    }

    for name in ("weight", "context"):
        if arrays.get(name) is True:
            arrays[name] = tile[name]

    keywords.update(arrays)

    if "fit_region" not in keywords:
        keywords["fit_region"] = _disk(target, 12.0)

    if "sky_region" not in keywords:
        keywords["sky_region"] = _sky(target)

    return keywords


def _route(header: fits.Header | None = None, *, target=FULL, **arrays) -> GainRoute:
    """Return the drizzle route on the tile, a stated single pointing unless
    ``single_pointing`` says otherwise."""
    arrays.setdefault("single_pointing", True)

    return drizzle_gain(
        _drizzle_header() if header is None else header, **_keywords(target, **arrays)
    )


def _assert_json(route: GainRoute) -> None:
    """Check that the record of a route is JSON without NaN."""
    json.dumps(route.record(), allow_nan=False)


# The record of one route.


def _applicable(**changes) -> GainRoute:
    """Return a constructed route that applies and votes."""
    fields = {
        "name": "native_frame",
        "applicable": True,
        "value": 800.0,
        "sigma": 0.03,
        "voting": True,
    }
    fields.update(changes)

    return GainRoute(**fields)


def test_a_route_needs_real_numbers_for_its_value_and_sigma() -> None:
    route = _applicable(value=np.float32(800.0), sigma=np.float64(0.03))

    assert type(route.value) is float and type(route.sigma) is float
    assert route.value == 800.0

    for changes in ({"value": "800"}, {"sigma": "0.03"}, {"value": True}):
        with pytest.raises(TypeError, match="must be a real number"):
            _applicable(**changes)

    with pytest.raises(ValueError, match="real number, not None"):
        _applicable(value=None)


def test_a_route_keeps_copies_of_its_mappings() -> None:
    inputs = {"rows": [1, 2], "nested": {"cut": [3]}}
    witnesses = {"range": [0.5, 2.0]}
    route = _applicable(inputs=inputs, witnesses=witnesses)
    inputs["rows"].append(4)
    inputs["nested"]["cut"][0] = 9
    witnesses["range"].clear()

    assert route.record()["inputs"] == {"rows": [1, 2], "nested": {"cut": [3]}}
    assert route.record()["witnesses"] == {"range": [0.5, 2.0]}

    record = route.record()
    record["inputs"]["rows"].append(5)
    record["witnesses"]["range"].append(7.0)

    assert route.record()["inputs"]["rows"] == [1, 2]
    assert route.record()["witnesses"]["range"] == [0.5, 2.0]

    with pytest.raises(TypeError):
        route.inputs["rows"] = []


def test_declared_is_the_label_of_a_declared_gain_not_a_route() -> None:
    assert "declared" not in ROUTE_NAMES and "declared" not in ROUTE_RANKING

    with pytest.raises(ValueError, match="declaration of the comparison"):
        _applicable(name="declared")


def test_the_veto_rule_of_a_route_is_recorded_and_checked() -> None:
    assert VETO_RULES == ("two_sided", "lower_bound", "upper_bound", "none")
    assert _applicable().veto == "two_sided"

    for rule in VETO_RULES:
        witness = _applicable(voting=False, reason="A witness.", veto=rule)

        assert witness.record()["veto"] == rule

    with pytest.raises(ValueError, match="Unknown veto rule 'sometimes'"):
        _applicable(veto="sometimes")

    with pytest.raises(TypeError, match="veto rule"):
        _applicable(veto=None)


# The separable model of the drizzle.


@pytest.mark.parametrize(
    ("kernel", "pixfrac"),
    [("gaussian", 0.8), ("square", 0.8), ("square", 1.0)],
)
def test_resampling_factor_equals_the_analytic_gain_per_exposure_time(
    kernel: str, pixfrac: float
) -> None:
    # A self-consistency check: the correlation sum of the separable model
    # against the analytic gain per unit exposure time of the same model, on
    # the same dither patterns. Its independent counterpart is
    # test_resampling_factor_equals_the_correlation_of_drizzled_noise, which
    # drizzles noise with weights built here from the definition of the kernels.
    factor = drizzle_resampling_factor(kernel, pixfrac, 0.6, 4)

    assert factor.value / factor.analytic_gain_per_time == pytest.approx(
        1.0, abs=FACTOR_TOLERANCE
    )
    assert factor.replicas == len(factor.replica_values) == 32
    assert factor.sd == pytest.approx(np.std(factor.replica_values, ddof=1))
    assert factor.max_lag == 8
    json.dumps(factor.record(), allow_nan=False)


def _kernel_weights(
    kernel: str, pixfrac: float, ratio: float, offset: float, n_in: int, n_out: int
) -> np.ndarray:
    """Return the weights ``[output, input]`` along one axis, from the
    definition of the kernels: the overlap of the drop with the output pixel
    for the square kernel; for the Gaussian kernel, of full width at half
    maximum ``pixfrac``, the output pixels whose index lies within the nearest
    integers of ``x -+ h``, ``h`` the larger of 2.5 sigma and 1.2 input
    pixels."""
    left = np.arange(n_out)[:, None] * ratio
    centre = np.arange(n_in)[None, :] + 0.5 + offset

    if kernel == "square":
        overlap = np.minimum(left + ratio, centre + pixfrac / 2) - np.maximum(
            left, centre - pixfrac / 2
        )
        return np.clip(overlap, 0.0, None)

    sigma = pixfrac / 2.3548
    weights = np.exp(-0.5 * ((left + ratio / 2 - centre) / sigma) ** 2)
    half = max(2.5 * sigma, 1.2) / ratio
    position = centre / ratio - 0.5
    index = np.arange(n_out)[:, None]
    weights[
        (index < np.floor(position - half + 0.5))
        | (index > np.floor(position + half + 0.5))
    ] = 0.0

    return weights


def _drizzled_noise_sum(rng: np.random.Generator) -> float:
    """Return the correlation sum over the lags up to 8 of one image of white
    noise drizzled with the Gaussian kernel (pixfrac 0.8, scale ratio 0.6,
    four exposures), on 256 x 256 pixels away from the edges; the noise has
    zero mean, so none is subtracted."""
    ratio, interior, margin = 0.6, 256, 24
    n_out = interior + 2 * margin
    n_in = int(np.ceil(n_out * ratio)) + 2
    offsets = rng.uniform(0.0, 1.0, (4, 2))
    along_x, along_y = (
        [_kernel_weights("gaussian", 0.8, ratio, o, n_in, n_out) for o in axis]
        for axis in (offsets[:, 0], offsets[:, 1])
    )
    total = sum(np.outer(y.sum(1), x.sum(1)) for x, y in zip(along_x, along_y))
    drizzled = sum(
        y @ rng.normal(0.0, 1.0, (n_in, n_in)) @ x.T for x, y in zip(along_x, along_y)
    )
    inner = (drizzled / total)[margin:-margin, margin:-margin]
    covariance = 0.0

    for dy in range(-8, 9):
        rows_a = slice(max(0, dy), interior + min(0, dy))
        rows_b = slice(max(0, -dy), interior + min(0, -dy))

        for dx in range(-8, 9):
            columns_a = slice(max(0, dx), interior + min(0, dx))
            columns_b = slice(max(0, -dx), interior + min(0, -dx))
            covariance += float(
                np.mean(inner[rows_a, columns_a] * inner[rows_b, columns_b])
            )

    return covariance / float(np.mean(inner**2))


def test_resampling_factor_equals_the_correlation_of_drizzled_noise() -> None:
    rng = np.random.default_rng(11)
    sums = [_drizzled_noise_sum(rng) for _ in range(NOISE_IMAGES)]
    factor = drizzle_resampling_factor("gaussian", 0.8, 0.6, 4)

    assert factor.value / np.mean(sums) == pytest.approx(1.0, abs=NOISE_TOLERANCE)


def test_resampling_factor_is_deterministic_and_records_its_model() -> None:
    first = drizzle_resampling_factor("square", 1.0, 0.6, 2, replicas=8, seed=3)
    second = drizzle_resampling_factor("square", 1.0, 0.6, 2, replicas=8, seed=3)
    record = first.record()

    assert first == second
    assert record["seed"] == 3 and record["replicas"] == 8
    assert record["kernel"] == "square" and record["exposures"] == 2
    assert "gaussian_box_sigmas" not in record
    assert "gaussian_box_sigmas" in drizzle_resampling_factor(
        "gaussian", 0.8, 0.6, 1, replicas=8
    ).record()


@pytest.mark.parametrize(
    ("arguments", "keywords", "error", "message"),
    [
        (("lanczos3", 1.0, 0.6, 4), {}, ValueError, "only the 'square' and 'gaussian'"),
        (("turbo", 1.0, 0.6, 4), {}, ValueError, "no other kernel"),
        ((3, 1.0, 0.6, 4), {}, TypeError, "kernel must be a string"),
        (("square", 0.0, 0.6, 4), {}, ValueError, "pixfrac must be positive"),
        (("square", 1.0, -0.6, 4), {}, ValueError, "scale_ratio must be positive"),
        (("square", 1.0, math.inf, 4), {}, ValueError, "scale_ratio must be positive"),
        (("square", math.nan, 0.6, 4), {}, ValueError, "pixfrac must be positive"),
        (("square", True, 0.6, 4), {}, TypeError, "pixfrac must be a number"),
        (("square", 1.0, 0.6, 0), {}, ValueError, "exposures must be at least one"),
        (("square", 1.0, 0.6, 2.0), {}, TypeError, "exposures must be an integer"),
        (("square", 1.0, 0.6, 4), {"replicas": 4}, ValueError, "replicas must be"),
        (("square", 1.0, 0.6, 4), {"seed": -1}, ValueError, "non-negative"),
        (("square", 1.0, 0.6, 4), {"seed": 1.5}, TypeError, "seed must be an integer"),
    ],
)
def test_resampling_factor_refuses_invalid_arguments(
    arguments, keywords, error, message
) -> None:
    with pytest.raises(error, match=message):
        drizzle_resampling_factor(*arguments, **keywords)


def test_the_minimum_number_of_replicas_is_accepted() -> None:
    factor = drizzle_resampling_factor(
        "square", 1.0, 0.6, 4, replicas=DRIZZLE_MINIMUM_REPLICAS
    )

    assert factor.replicas == DRIZZLE_MINIMUM_REPLICAS


# The reading of the drizzle keywords.


def test_the_header_reading_finds_the_exposures_of_the_chips() -> None:
    reading = read_drizzle_header(_drizzle_header())

    assert reading.usable and reading.problems == ()
    assert reading.count == 8 and len(reading.inputs) == 8
    assert [exposure.root for exposure in reading.exposures] == list(ROOTS)
    assert [exposure.inputs for exposure in reading.exposures] == [
        (1, 2),
        (3, 4),
        (5, 6),
        (7, 8),
    ]
    assert {exposure.exposure_time for exposure in reading.exposures} == {
        EXPOSURE_TIME
    }
    assert (reading.kernel, reading.pixfrac) == ("gaussian", 0.8)
    assert (reading.input_unit, reading.output_unit) == ("counts", "cps")
    assert (reading.instrument, reading.detector) == ("ACS", "WFC")
    assert reading.inputs[0].weight_scale == pytest.approx(
        EXPOSURE_TIME**2 / 0.6**4
    )
    json.dumps(reading.record(), allow_nan=False)


def test_the_root_of_an_input_is_cut_at_its_calibration_suffix() -> None:
    names = {
        "D001DATA": "dir/sub/syn05_flt_sci1.fits",
        "D002DATA": "syn05_flt.fits[sci,2]",
        "D003DATA": "jref$syn06_flc_chip1.fits",
        "D004DATA": "my_science_flc.fits",
    }
    reading = read_drizzle_header(_drizzle_header(**names))

    assert [entry.root for entry in reading.inputs[:4]] == [
        "syn05",
        "syn05",
        "syn06",
        "my_science",
    ]


@pytest.mark.parametrize(
    ("cards", "message"),
    [
        ({"D005DEXP": None, "D006KERN": None}, "lacks D005DEXP, D006KERN"),
        ({"D002DEXP": 300.0}, "differ in D###DEXP"),
        ({"D003KERN": "square"}, "different kernels"),
        ({"D004PIXF": 1.0}, "different pixfrac"),
        ({f"D{n:03d}KERN": "lanczos3" for n in range(1, 9)}, "is not modelled"),
        ({f"D{n:03d}OUUN": "counts" for n in range(1, 9)}, "inputs in counts"),
        ({"INSTRUME": "WFC3", "DETECTOR": "IR"}, "not one whose calibrated"),
        ({"DETECTOR": None}, "not one whose calibrated"),
        ({"D007DATA": "syn04_drz_sci1.fits"}, "not calibrated flt or flc"),
        ({"D001DEXP": "450"}, "cannot read: D001DEXP = '450'"),
        ({"D001PIXF": -0.8}, "cannot read: D001PIXF = -0.8"),
        ({"NDRIZIM": None}, "has no NDRIZIM"),
        ({"NDRIZIM": "eight"}, "NDRIZIM must be an integer"),
        ({"NDRIZIM": 9}, "lacks D009DATA"),
    ],
)
def test_the_header_reading_says_what_it_cannot_use(cards, message) -> None:
    reading = read_drizzle_header(_drizzle_header(**cards))

    assert not reading.usable
    assert any(message in problem for problem in reading.problems), reading.problems
    json.dumps(reading.record(), allow_nan=False)


def test_the_header_reading_accepts_a_mapping_and_refuses_other_types() -> None:
    mapping = {key: value for key, value in _drizzle_header().items()}

    assert read_drizzle_header(mapping).usable
    assert read_drizzle_header({"NDRIZIM": 8}).problems

    with pytest.raises(TypeError, match="mapping"):
        read_drizzle_header("NDRIZIM = 8")


# The drizzle route.


def test_the_drizzle_route_with_the_context_map_is_T_times_K_res() -> None:
    route = _route(weight=True, context=True)
    factor = drizzle_resampling_factor(
        "gaussian", 0.8, OUTPUT_SCALE / INPUT_SCALE, 4
    )

    assert route.name == "drizzle" and route.applicable
    assert route.inputs["coverage"] == "context"
    assert route.inputs["exposure_time"] == 4 * EXPOSURE_TIME
    assert route.inputs["covering_exposures"] == list(ROOTS)
    assert route.inputs["context_shares"] == {root: 1.0 for root in ROOTS}
    assert route.inputs["input_pixel_scale_source"] == SCALE_SOURCE
    assert route.value == pytest.approx(
        4 * EXPOSURE_TIME * factor.value, rel=FORMULA_TOLERANCE
    )
    assert route.sigma == pytest.approx(
        math.hypot(factor.sd / factor.value, DRIZZLE_SYSTEMATIC), rel=FORMULA_TOLERANCE
    )
    assert route.voting == (route.sigma <= VOTING_SIGMA) and route.voting
    assert route.veto == "two_sided" and route.reason == ""

    witnesses = route.witnesses

    assert witnesses["weight_factor"] > 0.0
    assert witnesses["gain_from_weight_factor"] == pytest.approx(
        4 * EXPOSURE_TIME * witnesses["weight_factor"]
    )
    assert witnesses["sky_kernel_sum"] > 0.0
    assert witnesses["gain_from_sky_kernel_bound"] == pytest.approx(
        4 * EXPOSURE_TIME * witnesses["sky_kernel_sum"]
    )
    ratios = witnesses["scale_ratio_from_weight_scale"]

    assert sorted(ratios) == [f"D{number:03d}" for number in range(1, 9)]
    assert all(ratio == pytest.approx(0.6) for ratio in ratios.values())
    assert witnesses["exposure_time_spread"] == pytest.approx(0.0, abs=1e-12)
    assert witnesses["exposure_time_spread_from"] == "context map"
    assert witnesses["weight_structure"] < 0.01
    assert witnesses["error_weights"]["decisive"]
    assert not witnesses["error_weights"]["error_weights"]
    assert witnesses["weight_map"]["kind"] == "inverse_variance"
    assert witnesses["weight_map"]["ratio_to_resampling_factor"] == pytest.approx(
        witnesses["weight_factor"] / factor.value, rel=FORMULA_TOLERANCE
    )
    assert len(route.notes) == 1
    assert "assumes equal weights of the exposures" in route.notes[0]
    assert "1 + c**2" in route.notes[0]
    _assert_json(route)


@pytest.mark.parametrize(
    ("kernel", "input_scale", "expected", "check"),
    [
        ("square", 0.049, True, False),
        ("square", 0.04, False, True),
        ("gaussian", 0.049, False, True),
        ("gaussian", INPUT_SCALE, False, False),
    ],
)
def test_the_weight_scale_note_calls_only_a_local_scale_difference_expected(
    kernel, input_scale, expected, check
) -> None:
    # D###WTSC holds the nominal ratio 0.6. A declared input scale of 0.049
    # arcsec gives the ratio 0.6122, 2.0 per cent away: the local scale of a
    # square kernel explains it, the nominal scale of a Gaussian kernel does
    # not. At 0.04 arcsec the ratio is 0.75, 20 per cent away: beyond the
    # local range of either kernel.
    assert WCS_SCALE_TOLERANCE < 0.02 < LOCAL_SCALE_RANGE < 0.2
    cards = {f"D{number:03d}KERN": kernel for number in range(1, 9)}
    route = _route(
        _drizzle_header(**cards),
        weight=True,
        context=True,
        input_pixel_scale=input_scale,
    )
    notes = [note for note in route.notes if "WTSC" in note]

    assert any("is expected" in note for note in notes) == expected
    assert any("check the declared pixel scales" in note for note in notes) == check
    assert len(notes) == int(expected or check)


def test_the_witnesses_bracket_the_gain_with_the_combined_sigma() -> None:
    # A self-consistency check of the record: the bracket against the
    # witnesses, the sigma and the scatter that the route itself records. Its
    # independent counterparts are
    # test_the_bracket_refuses_beyond_three_combined_sigma_on_each_side, whose
    # edges are computed by hand, and the two tests of the scatter of the
    # witnesses against independent white and resampled skies.
    route = _route(weight=True, context=True)
    witnesses = route.witnesses
    bracket = witnesses["bracket"]
    time = 4 * EXPOSURE_TIME
    lower = time * witnesses["weight_factor"]
    upper = time * witnesses["sky_kernel_sum"]

    assert bracket["inside"] and route.voting
    assert bracket["lower"] == pytest.approx(lower, rel=FORMULA_TOLERANCE)
    assert bracket["upper"] == pytest.approx(upper, rel=FORMULA_TOLERANCE)
    assert bracket["lower_log_ratio_sigmas"] == pytest.approx(
        math.log(route.value / lower) / route.sigma, rel=FORMULA_TOLERANCE
    )
    assert bracket["upper_log_ratio_sigmas"] == pytest.approx(
        math.log(route.value / upper) / route.sigma, rel=FORMULA_TOLERANCE
    )
    assert bracket["route_sigma"] == route.sigma and bracket["bracket_sigmas"] == 3.0

    # The scatter of each witness is computed now, so each side is judged with
    # the combined sigma of the route and its witness, not with the route's.
    for sigmas in (bracket["lower_sigmas"], bracket["upper_sigmas"]):
        assert sigmas["combined_sigma"] == pytest.approx(
            math.hypot(route.sigma, sigmas["witness_sigma"]), rel=FORMULA_TOLERANCE
        )

    assert not any("loosely" in note for note in route.notes)


def test_a_gain_below_its_lower_witness_does_not_vote_and_never_vetoes() -> None:
    # The weight map scaled by 0.95 / 1.3 puts F_w at about 1.3 K_res: still an
    # inverse variance, and the gain lies about 0.26 below it in ln g, near
    # seven sigma of the route.
    weight = _tile()["weight"] * (0.95 / 1.3)
    route = _route(weight=weight, context=True)
    bracket = route.witnesses["bracket"]
    lower, upper = bracket["lower_sigmas"], bracket["upper_sigmas"]

    assert route.applicable and not route.voting and route.veto == "none"
    assert route.witnesses["weight_map"]["kind"] == "inverse_variance"
    assert bracket["lower_log_ratio_sigmas"] < -3.0 and not bracket["inside"]
    assert route.reason.startswith("The gain lies below its lower witness")

    for part in (
        f"g = {route.value:.6g}",
        f"T x F_w = {bracket['lower']:.6g}",
        f"T x K_sky = {bracket['upper']:.6g}",
        f"ln(g / (T F_w)) = {lower['log_ratio_combined_sigmas']:+.2f} combined",
        f"ln(g / (T K_sky)) = {upper['log_ratio_combined_sigmas']:+.2f} combined",
    ):
        assert part in route.reason
    _assert_json(route)


def test_a_gain_above_its_upper_witness_does_not_vote_and_never_vetoes() -> None:
    # On white noise the sky kernel is about 1, against a resampling factor of
    # about 4.18: the gain lies far above the bound of the sky.
    route = _route(weight=True, context=True, taps=(0.0, 1.0, 0.0))
    bracket = route.witnesses["bracket"]

    assert route.applicable and not route.voting and route.veto == "none"
    assert route.witnesses["sky_kernel_sum"] == pytest.approx(1.0, abs=0.05)
    assert bracket["upper_log_ratio_sigmas"] > 3.0
    assert route.reason.startswith("The gain lies above its upper witness")


def test_a_failed_witness_check_and_a_wide_sigma_both_stop_the_vote() -> None:
    # A square kernel of pixfrac 1 at a scale ratio of 1 over two exposures
    # has a sigma of about 19 per cent; an anticorrelated sky puts its bound
    # below the gain as well, or so close to zero that some simulated skies
    # give no positive bound and its scatter cannot be computed.
    header = _drizzle_header(
        **{f"D{n:03d}KERN": "square" for n in range(1, 9)},
        **{f"D{n:03d}PIXF": 1.0 for n in range(1, 9)},
    )
    route = _route(
        header,
        target=TARGET_B,
        context=True,
        input_pixel_scale=OUTPUT_SCALE,
        taps=(-0.3, 1.0, -0.3),
    )

    assert route.applicable and not route.voting and route.veto == "none"
    assert route.sigma > VOTING_SIGMA
    assert "upper witness" in route.reason
    assert route.reason.endswith("; its sigma exceeds the voting limit of 5 per cent")


def test_a_loose_or_one_sided_bracket_gets_a_note() -> None:
    # F_w at about 0.85 K_res: 15 per cent below the gain, within the inverse
    # variances, and no reason to stop the vote.
    loose = _route(weight=_tile()["weight"] * (0.95 / 0.85), context=True)

    assert loose.voting and loose.veto == "two_sided"
    assert loose.witnesses["bracket"]["inside"]
    assert any(
        "loosely" in note and "T x F_w" in note and "below it" in note
        for note in loose.notes
    )

    one_sided = _route(target=TARGET_A, context=True)

    assert one_sided.voting
    assert one_sided.witnesses["bracket"]["lower"] is None
    assert one_sided.witnesses["bracket"]["no_lower"] == "no weight map was given"
    assert any(
        "no witness bounds it from below (no weight map was given)" in note
        for note in one_sided.notes
    )


def test_the_sky_witness_is_the_statistics_of_the_noise_stage() -> None:
    keywords = _keywords(weight=True, context=True)
    route = drizzle_gain(_drizzle_header(), single_pointing=True, **keywords)
    image, sky = keywords["image"], keywords["sky_region"]
    expected = short_lag_sum(image, sky) - 25 * plateau_statistic(image, sky)
    witnesses = route.witnesses

    assert witnesses["sky_kernel_sum"] == pytest.approx(expected, rel=1e-12)
    assert witnesses["sky_short_lag_sum"] == pytest.approx(
        short_lag_sum(image, sky), rel=1e-12
    )
    assert witnesses["sky_plateau_mean"] == pytest.approx(
        plateau_statistic(image, sky), rel=1e-12
    )
    assert witnesses["sky_kernel_max_lag"] == 2
    assert witnesses["sky_plateau_lags"] == [9, 16]
    assert witnesses["sky_pair_minimum"] >= 1000
    assert witnesses["sky_kernel_sum"] == pytest.approx(
        CORRELATION_SUM, rel=SKY_KERNEL_TOLERANCE
    )


def test_the_sky_witness_needs_a_large_enough_sky() -> None:
    # A sky of 30 x 30 pixels is below the 10 000 pixels of the witness; a sky
    # of 100 x 100 pixels reaches them, and every lag up to 16 then has at
    # least 84 x 84 pairs.
    large = np.zeros((SIZE, SIZE), dtype=bool)
    large[130:230, 130:230] = True
    computed = _route(weight=True, context=True, sky_region=large).witnesses

    assert computed["sky_pixels"] == 10_000 == SKY_KERNEL_MINIMUM_PIXELS
    assert computed["sky_kernel_sum"] is not None
    assert computed["sky_pair_minimum"] >= 84 * 84

    sky = np.zeros((SIZE, SIZE), dtype=bool)
    sky[80:110, 50:80] = True
    route = _route(weight=True, context=True, sky_region=sky)
    witnesses = route.witnesses

    assert witnesses["sky_kernel_sum"] is None and witnesses["sky_pixels"] == 900
    assert witnesses["sky_pair_minimum"] is None
    assert witnesses["weight_factor"] is None
    assert witnesses["weight_map"]["kind"] == "unclassified"
    assert witnesses["bracket"]["lower"] is None
    assert witnesses["bracket"]["upper"] is None
    assert any("sky kernel witness is not computed" in n for n in route.notes)
    assert any("fewer than the 10000 that the sky kernel" in n for n in route.notes)
    assert any("from above (the sky kernel witness is not" in n for n in route.notes)
    assert route.voting and route.veto == "two_sided"
    _assert_json(route)


def test_the_bracket_refuses_beyond_three_combined_sigma_on_each_side() -> None:
    # A route sigma of 0.04 and witness scatters of 0.03 and 0.042 give the
    # combined sigmas hypot(0.04, 0.03) = 0.05 and hypot(0.04, 0.042) = 0.058:
    # the edges lie at ln(g / (T F_w)) = -0.15 and ln(g / (T K_sky)) = 0.174.
    value, sigma, time = 9000.0, 0.04, 2000.0
    scatter = {
        "method": {"skies": WITNESS_SKIES},
        "lower": {"witness_sigma": 0.03, "problem": None},
        "upper": {"witness_sigma": 0.042, "problem": None},
    }

    def bracket(lower_ratio: float, upper_ratio: float) -> tuple[dict, str]:
        witnesses = {
            "weight_map": {"kind": "inverse_variance"},
            "weight_factor": value / time * math.exp(-lower_ratio),
            "sky_kernel_sum": value / time * math.exp(-upper_ratio),
        }

        return gain_routes._witness_bracket(
            value, sigma, time, witnesses, True, scatter, []
        )

    for nudge, inside in ((1.0 - 1e-9, True), (1.0 + 1e-9, False)):
        record, reason = bracket(-0.15 * nudge, 0.0)
        lower = record["lower_sigmas"]

        assert lower["combined_sigma"] == pytest.approx(0.05, rel=1e-12)
        assert lower["log_ratio_combined_sigmas"] == pytest.approx(
            -3.0 * nudge, rel=1e-12
        )
        assert record["inside"] is inside and (reason == "") is inside

        if not inside:
            assert reason.startswith("The gain lies below its lower witness")

        record, reason = bracket(0.0, 0.174 * nudge)
        upper = record["upper_sigmas"]

        assert upper["combined_sigma"] == pytest.approx(0.058, rel=1e-12)
        assert upper["log_ratio_combined_sigmas"] == pytest.approx(
            3.0 * nudge, rel=1e-12
        )
        assert record["inside"] is inside and (reason == "") is inside

        if not inside:
            assert reason.startswith("The gain lies above its upper witness")


def test_the_scatter_of_the_weight_witness_matches_independent_white_skies() -> None:
    # White noise whose variance follows the weights, on a sky of 100 x 100
    # pixels: the scatter of ln F_w from the simulated skies of one image
    # against the standard deviation of ln F_w over independent images.
    rng = np.random.default_rng(5)
    shape = (140, 140)
    sky = np.zeros(shape, dtype=bool)
    sky[20:120, 20:120] = True
    yy, xx = np.indices(shape)
    weight = 1000.0 * (1.0 + 0.2 * np.sin(xx / 7.0) * np.cos(yy / 11.0))
    witnesses = {"weight_map": {"kind": "inverse_variance"}, "sky_kernel_sum": None}

    def image() -> np.ndarray:
        return rng.normal(0.0, 1.0, shape) / np.sqrt(weight)

    scatter = gain_routes._witness_scatter(
        image(), weight, sky, witnesses, 17, skies=VALIDATION_SKIES
    )
    factors = [
        gain_routes._weight_witness(image(), weight, sky, 1.0, [])["weight_factor"]
        for _ in range(VALIDATION_SKIES)
    ]

    assert scatter["upper"] is None and scatter["lower"]["problem"] is None
    assert scatter["lower"]["witness_sigma"] == pytest.approx(
        float(np.std(np.log(factors), ddof=1)), rel=WHITE_SCATTER_TOLERANCE
    )


def test_the_weight_witness_does_not_depend_on_the_level_of_the_sky() -> None:
    # One image of white noise whose variance follows weights varying by 20
    # per cent, on a sky of 100 x 100 pixels, plus a level of 0, 5 and 20
    # standard deviations of the noise at the mean weight. The tolerance is the
    # scatter of ln F_w itself, 2 sqrt(1.3605 / N) = 0.023 on N = 10 000
    # pixels, 1.3605 / N the variance of the scaled median absolute deviation
    # of normal values: the bracket judges the witness with its scatter.
    # Whitened without the subtraction of its level, this image would move
    # ln F_w by -0.04 and -0.71.
    rng = np.random.default_rng(3)
    shape = (140, 140)
    sky = np.zeros(shape, dtype=bool)
    sky[20:120, 20:120] = True
    yy, xx = np.indices(shape)
    weight = 1000.0 * (1.0 + 0.2 * np.sin(xx / 7.0) * np.cos(yy / 11.0))
    noise = rng.normal(0.0, 1.0, shape) / np.sqrt(weight)
    scatter = 2.0 * math.sqrt(1.3605 / np.count_nonzero(sky))
    factors = [
        gain_routes._weight_witness(
            noise + level / math.sqrt(1000.0), weight, sky, 1.0, []
        )["weight_factor"]
        for level in (0.0, 5.0, 20.0)
    ]

    for factor in factors[1:]:
        assert abs(math.log(factor / factors[0])) <= scatter


def test_the_scatter_of_the_sky_witness_matches_independent_resampled_skies() -> None:
    # White noise convolved with the 3 x 3 resampling, on a sky of 100 x 100
    # pixels inside an image of 300 x 300: the scatter of ln K_sky from the
    # simulated skies against that of independent skies of the same noise.
    rng = np.random.default_rng(31)
    image = convolve(rng.normal(0.0, 1.0, (300, 300)), RESAMPLING, mode="wrap")
    sky = np.zeros((300, 300), dtype=bool)
    sky[100:200, 100:200] = True
    witnesses = {
        "weight_map": None,
        "sky_kernel_sum": gain_routes._sky_kernel(image, sky)[2],
    }
    scatter = gain_routes._witness_scatter(
        image, None, sky, witnesses, 23, skies=VALIDATION_SKIES
    )

    assert scatter["lower"] is None and scatter["upper"]["problem"] is None
    # The reference is the scatter over 5 000 independent skies of this noise.
    # The scatter from the simulated skies of one image reads 2 to 4 per cent
    # low, from the noise of the correlation measured on that image, and
    # spreads by 3.5 per cent from seed to seed: hence 15 per cent, not 20.
    assert scatter["upper"]["witness_sigma"] == pytest.approx(
        RESAMPLED_KERNEL_SCATTER, rel=RESAMPLED_SCATTER_TOLERANCE
    )


def test_a_gain_within_three_combined_sigma_of_its_lower_witness_votes() -> None:
    # Scaling the weight map by s divides F_w by s and changes neither g, nor
    # the kind of the map, nor the scatter of the witness. The first s puts
    # ln(g / (T F_w)) midway between -3 sigma of the route, beyond which a
    # bracket judged with the sigma of the route alone refused the gain, and
    # -3 combined sigma; the second puts it at -4 combined sigma.
    reference = _route(weight=True, context=True)
    bracket = reference.witnesses["bracket"]
    sigmas = bracket["lower_sigmas"]
    route_sigma, combined = sigmas["route_sigma"], sigmas["combined_sigma"]
    start = math.log(reference.value / bracket["lower"])
    weight = _tile()["weight"]
    midway = -1.5 * (route_sigma + combined)
    route = _route(weight=weight * math.exp(midway - start), context=True)
    scaled = route.witnesses["bracket"]
    ratio = math.log(route.value / scaled["lower"])

    assert combined > route_sigma
    assert route.value == reference.value and route.sigma == reference.sigma
    assert route.witnesses["weight_map"]["kind"] == "inverse_variance"
    assert scaled["lower_sigmas"]["witness_sigma"] == pytest.approx(
        sigmas["witness_sigma"], rel=1e-9
    )
    assert ratio == pytest.approx(midway, rel=1e-9) and ratio < -3.0 * route_sigma
    assert route.voting and route.veto == "two_sided" and scaled["inside"]

    refused = _route(weight=weight * math.exp(-4.0 * combined - start), context=True)

    assert refused.witnesses["weight_map"]["kind"] == "inverse_variance"
    assert refused.applicable and not refused.voting and refused.veto == "none"
    assert not refused.witnesses["bracket"]["inside"]
    assert refused.reason.startswith("The gain lies below its lower witness")


def test_a_witness_whose_scatter_cannot_be_computed_stops_the_vote() -> None:
    # Every other row of a square of 60 x 60 pixels, away from the galaxies:
    # 1 800 pixels, enough for the weight witness, but no pixel pair one row
    # apart, so the correlation of the sky cannot be measured.
    sky = np.zeros((SIZE, SIZE), dtype=bool)
    sky[180:240:2, 60:120] = True
    route = _route(weight=True, context=True, sky_region=sky)
    bracket = route.witnesses["bracket"]

    assert route.witnesses["weight_map"]["kind"] == "inverse_variance"
    assert bracket["upper"] is None and not bracket["inside"]
    assert bracket["lower_sigmas"]["combined_sigma"] is None
    assert "cannot be measured" in bracket["lower_sigmas"]["problem"]
    assert route.applicable and not route.voting and route.veto == "none"
    assert route.reason.startswith(
        "The scatter of the lower witness cannot be computed (the correlation of "
        "the sky region cannot be measured"
    )
    _assert_json(route)


def test_the_scatter_of_the_witnesses_records_its_method_and_its_seed() -> None:
    default = _route(weight=True, context=True)
    route = _route(weight=True, context=True, witness_seed=WITNESS_SEED + 1)
    method = route.witnesses["bracket"]["witness_scatter"]

    assert default.inputs["witness_seed"] == WITNESS_SEED
    assert route.inputs["witness_seed"] == method["seed"] == WITNESS_SEED + 1
    assert method["skies"] == WITNESS_SKIES and method["sides"] == ["lower", "upper"]
    assert method["correlation"]["max_lag"] == 8
    assert method["embedding"]["negative_share"] == 0.0
    assert route.value == default.value and route.sigma == default.sigma
    assert route.witnesses["bracket"]["lower_sigmas"]["witness_sigma"] != (
        default.witnesses["bracket"]["lower_sigmas"]["witness_sigma"]
    )
    _assert_json(route)


def test_a_heavily_clipped_embedding_of_the_simulated_skies_gets_a_note() -> None:
    # A frame of sky 2 pixels wide about the tile, away from the galaxies, has
    # as few as 4 pixel pairs at some lag up to 8: its measured correlation is
    # mostly noise, and the embedding sets about 43 per cent of the eigenvalues
    # to zero, which triples the variance of the simulated skies. On the sky
    # region of the tile nothing is set to zero. The note changes no vote.
    frame = np.zeros((SIZE, SIZE), dtype=bool)
    frame[20:220, 20:220] = True
    frame[22:218, 22:218] = False
    frame &= _sky(FULL)
    clipped = _route(weight=True, context=True, sky_region=frame)
    embedding = clipped.witnesses["bracket"]["witness_scatter"]["embedding"]
    notes = [note for note in clipped.notes if "circulant embedding" in note]

    assert embedding["variance_after_clipping"] > 1.0 + EMBEDDING_CLIPPING_NOTE
    assert len(notes) == 1
    assert f"set {embedding['negative_share']:.0%} of its eigenvalues" in notes[0]
    assert clipped.voting and clipped.veto == "two_sided"

    tile = _route(weight=True, context=True)
    embedding = tile.witnesses["bracket"]["witness_scatter"]["embedding"]

    assert embedding["negative_share"] == 0.0
    assert embedding["variance_after_clipping"] == pytest.approx(1.0, abs=1e-12)
    assert not any("circulant embedding" in note for note in tile.notes)


def test_the_context_map_counts_the_exposures_at_the_target() -> None:
    route = _route(target=TARGET_A, context=True)
    factor = drizzle_resampling_factor(
        "gaussian", 0.8, OUTPUT_SCALE / INPUT_SCALE, 3
    )

    assert route.applicable
    assert route.inputs["covering_exposures"] == list(ROOTS[:3])
    assert route.inputs["context_shares"][ROOTS[3]] == 0.0
    assert route.value == pytest.approx(
        3 * EXPOSURE_TIME * factor.value, rel=FORMULA_TOLERANCE
    )
    assert route.witnesses["weight_factor"] is None
    assert route.witnesses["weight_map"] is None
    assert route.witnesses["weight_structure"] is None
    assert "error_weights" not in route.witnesses
    _assert_json(route)

    empty = _route(target=TARGET_EMPTY, context=True)

    assert not empty.applicable and "the target has no data" in empty.reason


def test_an_exposure_covers_the_target_over_more_than_half_of_the_block() -> None:
    # A masked row through the target clears the bits of the fourth exposure
    # at the target pixel but over 1 of the 21 rows of the block only.
    masked = _tile()["context"]
    masked[120, :] = 0b00111111
    route = _route(context=masked)

    assert route.inputs["covering_exposures"] == list(ROOTS)
    assert route.inputs["context_shares"][ROOTS[3]] == pytest.approx(20 / 21)
    assert route.inputs["exposure_time"] == 4 * EXPOSURE_TIME
    assert route.inputs["context_coverage_share"] == CONTEXT_COVERAGE_SHARE

    # A row of every exposure through the patch A sets the fourth at the
    # target pixel, over 1 of the 21 rows of the block only.
    lined = _tile()["context"]
    lined[40, 20:61] = 0b11111111
    route = _route(target=TARGET_A, context=lined)

    assert route.inputs["covering_exposures"] == list(ROOTS[:3])
    assert route.inputs["context_shares"][ROOTS[3]] == pytest.approx(1 / 21)
    assert route.inputs["context_block"] == {"rows": [30, 51], "columns": [30, 51]}


def test_the_weight_map_counts_the_exposures_without_a_context_map() -> None:
    factor = drizzle_resampling_factor(
        "gaussian", 0.8, OUTPUT_SCALE / INPUT_SCALE, 4
    )
    full = _route(weight=True)

    assert full.applicable and full.inputs["coverage"] == "weight"
    assert full.inputs["exposures_from_weight"] == pytest.approx(4.0, abs=0.1)
    assert full.value == pytest.approx(
        4 * EXPOSURE_TIME * factor.value, rel=FORMULA_TOLERANCE
    )
    assert not any("The weight map counts" in note for note in full.notes)
    assert full.inputs["single_pointing"] is True
    _assert_json(full)

    shallow = _route(target=TARGET_C, weight=True)

    assert shallow.applicable
    assert shallow.inputs["exposures_from_weight"] == pytest.approx(3.6, abs=0.1)
    assert shallow.value == pytest.approx(full.value, rel=FORMULA_TOLERANCE)
    assert not any("The weight map counts" in note for note in shallow.notes)

    for target, count in ((TARGET_A, 3.25), (TARGET_B, 2.5)):
        refused = _route(target=target, weight=True)

        assert not refused.applicable
        assert refused.inputs["exposures_from_weight"] == pytest.approx(count, abs=0.1)
        assert "declare the exposure time at the target or give the context map" in (
            refused.reason
        )
        _assert_json(refused)

    deep = _route(target=TARGET_D, weight=True)

    assert deep.applicable
    assert deep.inputs["exposures_from_weight"] == pytest.approx(4.8, abs=0.1)
    assert any("more than the 4 of the header" in note for note in deep.notes)

    empty = _route(target=TARGET_EMPTY, weight=True)

    assert not empty.applicable and "no positive weight about the target" in (
        empty.reason
    )


def test_the_full_depth_is_the_mode_of_the_box_about_the_target() -> None:
    # Beyond 400 pixels of the target the weight doubles, over more pixels than
    # the box about the target holds: the mode of the whole array would be the
    # deeper level and count two exposures at the target.
    rng = np.random.default_rng(31)
    shape = (SIZE, 1200)
    weight = FULL_DEPTH * (1.0 + 0.003 * rng.normal(0.0, 1.0, shape))
    weight[:, 521:] *= 2.0
    image = _noise(rng, shape, (SIDE_TAP, 1.0, SIDE_TAP)) / np.sqrt(
        WEIGHT_FACTOR * weight
    ) + _galaxies([FULL], shape)
    route = drizzle_gain(
        _drizzle_header(),
        weight=weight,
        target=FULL,
        fit_region=_disk(FULL, 12.0, shape),
        sky_region=~_disk(FULL, 30.0, shape),
        image=image,
        input_pixel_scale=INPUT_SCALE,
        input_pixel_scale_source=SCALE_SOURCE,
        output_pixel_scale=OUTPUT_SCALE,
        single_pointing=True,
    )

    assert np.count_nonzero(weight > 1.5 * FULL_DEPTH) > weight.size / 2
    assert route.applicable and route.voting
    assert route.inputs["weight_depth_box"] == {"rows": [0, 240], "columns": [0, 521]}
    assert route.inputs["weight_full_depth"] == pytest.approx(FULL_DEPTH, rel=0.01)
    assert route.inputs["exposures_from_weight"] == pytest.approx(4.0, abs=0.1)


def test_without_a_context_map_the_route_needs_a_stated_single_pointing() -> None:
    keywords = _keywords(weight=True)
    default = drizzle_gain(_drizzle_header(), **keywords)
    remedy = (
        "give the context map, or state that the product is one pointing; the "
        "per-input WCS of AstroDrizzle's HDRTAB is not read by this version"
    )

    assert not default.applicable and remedy in default.reason
    assert default.inputs["single_pointing"] is False
    _assert_json(default)

    # The stated single pointing is checked before the maps.
    neither = _route(single_pointing=False)

    assert not neither.applicable and remedy in neither.reason

    with_context = _route(context=True, single_pointing=False)

    assert with_context.applicable and with_context.inputs["coverage"] == "context"


def test_the_drizzle_route_needs_a_context_or_a_weight_map() -> None:
    route = _route()

    assert not route.applicable and route.value is None and not route.voting
    assert "Neither a context map nor a weight map" in route.reason
    _assert_json(route)


def test_error_weights_make_the_drizzle_route_not_apply() -> None:
    # Weights that hold the noise of the source dip at its bright pixels.
    tile = _tile()
    weight = tile["weight"] / (1.0 + tile["galaxies"] / 3.0)

    for maps in ({"weight": weight}, {"weight": weight, "context": True}):
        route = _route(**maps)
        test = route.witnesses["error_weights"]

        assert not route.applicable
        assert test["decisive"] and test["error_weights"]
        assert test["depth_ratio"] < ERROR_WEIGHT_DEPTH
        assert test["pixels"] == 25
        assert "Give the inverse-variance weight map, or declare the gain" in (
            route.reason
        )
        _assert_json(route)


def test_the_error_weight_test_is_not_decisive_on_faint_pixels() -> None:
    # A dip of the weights where no source shines: the brightest pixels are
    # noise, so the test records the ratio and refuses nothing.
    weight = _tile()["weight"]
    weight[_disk(BLANK, 12.0)] *= 0.3
    route = _route(target=BLANK, weight=weight, context=True)
    test = route.witnesses["error_weights"]

    assert route.applicable
    assert not test["decisive"] and not test["error_weights"]
    assert test["depth_ratio"] == pytest.approx(0.3, rel=0.02)
    assert "sky scales above the sky level" in test["why_not_decisive"]


def test_a_weight_map_of_exposure_time_is_no_witness() -> None:
    # Scaled tenfold, the weights no longer give the variance of the image:
    # F_w is about a tenth of K_res.
    route = _route(weight=_tile()["weight"] * 10.0)
    kind = route.witnesses["weight_map"]

    assert route.applicable and route.voting
    assert route.inputs["exposures_from_weight"] == pytest.approx(4.0, abs=0.1)
    assert kind["kind"] == "exposure_time" and not kind["weight_factor_is_witness"]
    assert kind["ratio_to_resampling_factor"] < 0.67
    assert "serves the coverage only" in kind["why"]
    assert route.witnesses["bracket"]["lower"] is None
    assert not any("assumes equal weights" in note for note in route.notes)
    assert any("not an inverse variance" in note for note in route.notes)


def test_the_exposure_spread_reads_the_block_median_of_the_weights() -> None:
    # Every fourth column at half the weight: thin lines of low weight that
    # change the raw weights, by more than the limit of their note, but not
    # their median over a block.
    weight = _tile()["weight"]
    weight[:, ::4] *= 0.5
    keywords = _keywords(weight=weight)
    route = drizzle_gain(_drizzle_header(), single_pointing=True, **keywords)
    fit, image = keywords["fit_region"], keywords["image"]
    flux = np.maximum(image[fit], 0.0)

    def spread(values: np.ndarray) -> float:
        mean = np.sum(flux * values) / np.sum(flux)
        return float(np.sqrt(np.sum(flux * (values - mean) ** 2) / np.sum(flux)) / mean)

    filtered = median_filter(weight, size=21, mode="nearest")[fit]
    witnesses = route.witnesses

    assert witnesses["exposure_time_spread"] == pytest.approx(
        spread(filtered), rel=1e-12
    )
    assert witnesses["weight_structure"] == pytest.approx(
        spread(weight[fit]), rel=1e-12
    )
    assert witnesses["exposure_time_spread"] < EXPOSURE_SPREAD_NOTE
    assert witnesses["weight_structure"] > WEIGHT_STRUCTURE_NOTE
    assert "median-filtered" in witnesses["exposure_time_spread_from"]
    assert not any("one gain cannot represent" in note for note in route.notes)
    assert any(
        "raw weights vary" in note and "sky scale and the gain" in note
        for note in route.notes
    )


@pytest.mark.parametrize(
    ("cards", "message"),
    [
        ({"D003KERN": "square"}, "different kernels"),
        ({f"D{n:03d}INUN": "cps" for n in range(1, 9)}, "inputs in counts"),
    ],
)
def test_the_drizzle_route_does_not_apply_to_what_it_cannot_model(
    cards, message
) -> None:
    route = _route(_drizzle_header(**cards), weight=True, context=True)

    assert not route.applicable and message in route.reason
    _assert_json(route)


def test_a_fit_region_across_a_chip_edge_gets_a_note() -> None:
    route = _route(target=EDGE, context=True)

    assert route.applicable
    assert route.witnesses["exposure_time_spread"] > 0.10
    assert any("one gain cannot represent" in note for note in route.notes)


def test_a_route_beyond_the_voting_limit_is_a_witness() -> None:
    header = _drizzle_header(
        **{f"D{n:03d}KERN": "square" for n in range(1, 9)},
        **{f"D{n:03d}PIXF": 1.0 for n in range(1, 9)},
    )
    route = _route(
        header,
        target=TARGET_B,
        context=True,
        input_pixel_scale=OUTPUT_SCALE,
    )

    assert route.applicable and route.inputs["covering_exposures"] == list(ROOTS[:2])
    assert route.sigma > VOTING_SIGMA
    assert not route.voting
    assert route.reason == "its sigma exceeds the voting limit of 5 per cent"
    assert route.veto == "two_sided" and route.witnesses["bracket"]["inside"]


def test_the_drizzle_route_records_the_same_route_for_the_same_inputs() -> None:
    first = _route(weight=True, context=True)
    second = _route(weight=True, context=True)

    assert json.dumps(first.record(), sort_keys=True) == json.dumps(
        second.record(), sort_keys=True
    )


def test_a_declared_scale_that_contradicts_the_wcs_raises() -> None:
    with pytest.raises(ValueError, match="contradicts the WCS"):
        _route(weight=True, output_pixel_scale=0.05)


def test_a_header_without_a_wcs_is_noted() -> None:
    header = _drizzle_header(CTYPE1=None, CTYPE2=None)
    route = _route(header, target=TARGET_A, context=True)

    assert route.applicable
    assert route.inputs["wcs_pixel_scales"] is None
    assert any("no celestial WCS" in note for note in route.notes)


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"weight": np.ones((SIZE - 1, SIZE))}, ValueError, "weight has the shape"),
        ({"weight": -np.ones((SIZE, SIZE))}, ValueError, "non-negative"),
        ({"fit_region": np.ones((SIZE, SIZE), dtype=int)}, TypeError, "boolean"),
        ({"sky_region": np.ones((SIZE, SIZE - 2), dtype=bool)}, ValueError, "shape"),
        ({"fit_region": np.zeros((SIZE, SIZE), dtype=bool)}, ValueError, "no pixel"),
        ({"image": np.ones(SIZE)}, ValueError, "two-dimensional"),
        ({"context": np.ones((SIZE, SIZE), dtype=np.int16)}, TypeError, "32 or 64"),
        ({"context": np.ones((2, SIZE, 9), dtype=np.int32)}, ValueError, "shape"),
        ({"target": (SIZE + 5.0, 3.0)}, ValueError, "outside the image"),
        (
            {
                "target": (3.0,),
                "fit_region": _disk(FULL, 12.0),
                "sky_region": _sky(FULL),
            },
            TypeError,
            "pair of numbers",
        ),
        ({"input_pixel_scale": 0.0}, ValueError, "input_pixel_scale must be positive"),
        ({"input_pixel_scale_source": "  "}, ValueError, "must say where"),
        ({"input_pixel_scale_source": 0.05}, TypeError, "must be a string"),
        ({"output_pixel_scale": math.nan}, ValueError, "must be positive"),
        ({"single_pointing": "yes"}, TypeError, "single_pointing must be True"),
        ({"seed": "1"}, TypeError, "seed must be an integer"),
        ({"witness_seed": "1"}, TypeError, "witness_seed must be an integer"),
        ({"witness_seed": True}, TypeError, "witness_seed must be an integer"),
        ({"witness_seed": -1}, ValueError, "witness_seed must be a non-negative"),
    ],
)
def test_the_drizzle_route_refuses_invalid_arguments(changes, error, message) -> None:
    with pytest.raises(error, match=message):
        _route(**changes)


def test_the_drizzle_route_needs_the_source_of_the_input_scale() -> None:
    keywords = _keywords(weight=True)
    del keywords["input_pixel_scale_source"]

    with pytest.raises(TypeError, match="input_pixel_scale_source"):
        drizzle_gain(_drizzle_header(), single_pointing=True, **keywords)


def test_the_drizzle_route_refuses_a_non_finite_fit_region() -> None:
    image = _tile()["image"]
    image[120, 120] = np.nan

    with pytest.raises(ValueError, match="finite in the fit_region"):
        _route(weight=True, image=image)


def test_a_context_map_needs_a_plane_for_every_32_inputs() -> None:
    cards = {"NDRIZIM": 40}

    for number in range(9, 41):
        prefix = f"D{number:03d}"
        cards[prefix + "DATA"] = f"syn{number:02d}_flt_sci1.fits"
        cards[prefix + "DEXP"] = EXPOSURE_TIME
        cards[prefix + "KERN"] = "gaussian"
        cards[prefix + "PIXF"] = 0.8
        cards[prefix + "INUN"] = "counts"
        cards[prefix + "OUUN"] = "cps"

    with pytest.raises(ValueError, match="need 2 planes"):
        _route(_drizzle_header(**cards), context=True)


# The JWST route.

JWST_DECLARED = {
    "detector_gain": 1.8,
    "effective_time": 1500.0,
    "photmjsr": 0.25,
    "pixar_sr_out": 2.1e-14,
    "pixar_sr_native": 2.3e-14,
    "k_res": 2.4,
    "k_res_sigma": 0.0,
    "k_res_source": "declared for the synthetic test",
}
"""The declared inputs of a synthetic resampled JWST image."""


def test_the_jwst_route_is_its_formula() -> None:
    route = jwst_resample_gain(**JWST_DECLARED)

    assert route.name == "jwst_resample" and route.applicable
    assert route.value == pytest.approx(
        1.8 * 1500.0 / 0.25 * (2.1e-14 / 2.3e-14) * 2.4, rel=FORMULA_TOLERANCE
    )
    assert route.sigma == JWST_RESAMPLE_SYSTEMATIC
    assert route.voting == (JWST_RESAMPLE_SYSTEMATIC <= VOTING_SIGMA)
    assert route.veto == "two_sided"
    assert {key: route.inputs[key] for key in JWST_DECLARED} == JWST_DECLARED
    assert any("No resampled JWST image has been checked" in n for n in route.notes)
    _assert_json(route)


def test_any_uncertainty_of_the_jwst_resampling_factor_removes_the_vote() -> None:
    route = jwst_resample_gain(**{**JWST_DECLARED, "k_res_sigma": 0.01})

    assert route.sigma == pytest.approx(
        math.hypot(JWST_RESAMPLE_SYSTEMATIC, 0.01), rel=FORMULA_TOLERANCE
    )
    assert route.applicable and not route.voting and route.veto == "two_sided"
    assert route.reason == "its sigma exceeds the voting limit of 5 per cent"


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("detector_gain", 0.0, ValueError),
        ("effective_time", -1.0, ValueError),
        ("photmjsr", math.nan, ValueError),
        ("pixar_sr_out", math.inf, ValueError),
        ("pixar_sr_native", True, TypeError),
        ("k_res", "2.4", TypeError),
        ("k_res_sigma", -0.01, ValueError),
        ("k_res_sigma", math.nan, ValueError),
        ("k_res_sigma", "0.01", TypeError),
        ("k_res_source", "", ValueError),
        ("k_res_source", None, TypeError),
    ],
)
def test_the_jwst_route_refuses_invalid_declarations(name, value, error) -> None:
    with pytest.raises(error, match=name):
        jwst_resample_gain(**{**JWST_DECLARED, name: value})


# The native-frame route.


def _frame(**cards) -> tuple[fits.Header, np.ndarray]:
    """Return the header of a synthetic SDSS frame and its calibration
    vector, float32 like the products."""
    vector = (0.004 + 1e-6 * np.arange(256)).astype(np.float32)
    header = fits.Header()
    header["NAXIS"] = 2
    header["NAXIS1"] = 256
    header["NAXIS2"] = 180
    header["BUNIT"] = "nanomaggy"
    header["NMGY"] = 0.0041
    header["EXPTIME"] = "50.0"
    header["FILTER"] = "r"
    header["CAMCOL"] = 2
    header["RUN"] = 1234
    header["RERUN"] = "301"

    for keyword, value in cards.items():
        if value is None:
            del header[keyword]
        else:
            header[keyword] = value

    return header, vector


def test_the_native_frame_route_is_the_gain_over_the_calibration() -> None:
    header, vector = _frame()
    route = sdss_frame_gain(
        header, vector, target_column=100, camera_gain=5.0, dark_variance=6.0
    )
    calibration = float(vector[100])

    assert route.name == "native_frame" and route.applicable and route.voting
    assert route.value == pytest.approx(5.0 / calibration, rel=FORMULA_TOLERANCE)
    assert route.sigma == NATIVE_FRAME_SYSTEMATIC
    assert route.veto == "two_sided"
    assert route.inputs["dark_variance_image_unit"] == pytest.approx(
        6.0 * calibration**2, rel=FORMULA_TOLERANCE
    )
    assert route.inputs["filter"] == "r" and route.inputs["camcol"] == 2
    _assert_json(route)


def test_the_native_frame_route_needs_a_frame_in_nanomaggies() -> None:
    header, vector = _frame(BUNIT="counts")
    route = sdss_frame_gain(
        header, vector, target_column=100, camera_gain=5.0, dark_variance=6.0
    )

    assert not route.applicable and "not in nanomaggy" in route.reason
    _assert_json(route)


@pytest.mark.parametrize(
    ("cards", "vector", "keywords", "error", "message"),
    [
        ({"NAXIS1": 300}, None, {}, ValueError, "NAXIS1 = 300"),
        ({"NAXIS1": None}, None, {}, ValueError, "no NAXIS1"),
        ({}, None, {"target_column": 256}, ValueError, "target_column must lie"),
        ({}, None, {"target_column": -1}, ValueError, "target_column must lie"),
        ({}, None, {"target_column": 1.5}, TypeError, "target_column must be"),
        ({}, None, {"camera_gain": 0.0}, ValueError, "camera_gain must be positive"),
        ({}, None, {"dark_variance": -1.0}, ValueError, "dark_variance must be"),
        ({}, np.zeros(256), {}, ValueError, "positive finite"),
        ({}, np.ones((2, 128)), {}, ValueError, "one-dimensional"),
    ],
)
def test_the_native_frame_route_refuses_invalid_arguments(
    cards, vector, keywords, error, message
) -> None:
    header, default = _frame(**cards)
    arguments = {"target_column": 100, "camera_gain": 5.0, "dark_variance": 6.0}
    arguments.update(keywords)

    with pytest.raises(error, match=message):
        sdss_frame_gain(header, default if vector is None else vector, **arguments)


def test_the_sdss_documentation_is_defined_here_and_cited_by_its_route() -> None:
    assert SDSS_FRAME_DOCUMENTATION == (
        "https://data.sdss.org/datamodel/files/BOSS_PHOTOOBJ/frames/RERUN/RUN/CAMCOL/"
        "frame.html"
    )
    assert ":data:`SDSS_FRAME_DOCUMENTATION`" in sdss_frame_gain.__doc__


# The coadd route.

TARGET_RADEC = (35.0, -4.5)
"""Position of the synthetic coadd target, in degrees."""

K_RES_SOURCE = "declared for the synthetic coadd"
"""Declared source of the resampling factor of the coadd."""

CCD_COLUMNS = {
    "filter": "U1",
    "ccd_cuts": ">i8",
    "expnum": ">i8",
    "ccdname": "U3",
    "exptime": ">f4",
    "zpt": ">f4",
    "sig1": ">f4",
    "ccdskycounts": ">f4",
    "crval1": ">f8",
    "crval2": ">f8",
    "crpix1": ">f4",
    "crpix2": ">f4",
    "cd1_1": ">f4",
    "cd1_2": ">f4",
    "cd2_1": ">f4",
    "cd2_2": ">f4",
    "width": ">i2",
    "height": ">i2",
}
"""The columns of the table of exposures and their types, as in the per-brick
table of a coadd."""


def _ccds(rows: list[dict] | None = None) -> Table:
    """Return a table of six exposures: three covering the target in the band
    ``i``, one of another band and one cut by ``ccd_cuts`` that also cover
    it, and one off the target."""
    near = {"crval1": TARGET_RADEC[0] + 0.01, "crval2": TARGET_RADEC[1] - 0.02}
    far = {"crval1": TARGET_RADEC[0] + 1.0, "crval2": TARGET_RADEC[1]}
    scale = 0.262 / 3600.0
    common = {
        "crpix1": 1023.5,
        "crpix2": 2047.5,
        "cd1_1": 0.0,
        "cd1_2": -scale,
        "cd2_1": scale,
        "cd2_2": 0.0,
        "width": 2046,
        "height": 4094,
    }
    default = [
        ("i", 0, 1001, "N1", 120.0, 25.10, 0.015, 30.0, near),
        ("i", 0, 1002, "S2", 250.0, 25.20, 0.009, 22.0, near),
        ("i", 0, 1003, "N3", 500.0, 25.25, 0.006, 18.0, near),
        ("r", 0, 1004, "N4", 300.0, 25.30, 0.008, 12.0, near),
        ("i", 4, 1005, "S5", 300.0, 25.10, 0.008, 25.0, near),
        ("i", 0, 1006, "N6", 300.0, 25.15, 0.008, 25.0, far),
    ]
    table = Table(
        {name: np.array([], dtype=dtype) for name, dtype in CCD_COLUMNS.items()}
    )

    for band, cuts, expnum, name, exptime, zpt, sig1, sky, place in default:
        table.add_row(
            {
                "filter": band,
                "ccd_cuts": cuts,
                "expnum": expnum,
                "ccdname": name,
                "exptime": exptime,
                "zpt": zpt,
                "sig1": sig1,
                "ccdskycounts": sky,
                **place,
                **common,
            }
        )

    for row in rows or []:
        table.add_row({**dict(zip(table.colnames, table[0])), **row})

    return table


def _hand_coadd_gain(table: Table, rows: list[int]) -> float:
    """Return ``(sum w)**2 / sum(w**2 / G)`` over the rows, from the column
    definitions: counts per nanomaggy ``C``, sky ``B`` in nanomaggies,
    ``G = B / sig1**2`` and ``w = 1 / sig1**2``."""
    total_weight = 0.0
    total_ratio = 0.0

    for index in rows:
        exptime = float(table["exptime"][index])
        zpt = float(table["zpt"][index])
        sig1 = float(table["sig1"][index])
        counts = exptime * 10.0 ** (0.4 * (zpt - 22.5))
        sky = float(table["ccdskycounts"][index]) * exptime / counts
        gain = sky / sig1**2
        weight = 1.0 / sig1**2
        total_weight += weight
        total_ratio += weight**2 / gain

    return total_weight**2 / total_ratio


@pytest.mark.parametrize("form", ["table", "fits_rec", "structured"])
def test_the_coadd_route_is_its_formula_over_the_covering_rows(form: str) -> None:
    table = _ccds()
    ccds = {
        "table": table,
        "fits_rec": fits.BinTableHDU(table).data,
        "structured": table.as_array(),
    }[form]
    route = coadd_gain(
        ccds,
        band="i",
        target_radec=TARGET_RADEC,
        k_res=1.27,
        k_res_sigma=0.0,
        k_res_source=K_RES_SOURCE,
    )
    expected = _hand_coadd_gain(table, [0, 1, 2])

    assert route.name == "coadd" and route.applicable and route.voting
    assert route.inputs["covering_rows"] == 3
    assert [entry["expnum"] for entry in route.inputs["covering"]] == [1001, 1002, 1003]
    assert route.inputs["coadd_electrons_per_nanomaggy"] == pytest.approx(
        expected, rel=FORMULA_TOLERANCE
    )
    assert route.value == pytest.approx(1.27 * expected, rel=FORMULA_TOLERANCE)
    assert route.sigma == COADD_SYSTEMATIC
    _assert_json(route)

    halves = coadd_gain(
        ccds,
        band="i",
        target_radec=TARGET_RADEC,
        image_unit_per_nmgy=2.0,
        k_res=1.27,
        k_res_sigma=0.0,
        k_res_source=K_RES_SOURCE,
    )

    assert halves.value == pytest.approx(route.value / 2.0, rel=FORMULA_TOLERANCE)


def test_the_coadd_route_adds_the_uncertainty_of_its_resampling_factor() -> None:
    arguments = {"band": "i", "target_radec": TARGET_RADEC, "k_res": 1.27}
    route = coadd_gain(
        _ccds(), **arguments, k_res_sigma=0.02, k_res_source=" Lanczos theory "
    )

    assert route.sigma == pytest.approx(
        math.hypot(COADD_SYSTEMATIC, 0.02), rel=FORMULA_TOLERANCE
    )
    assert route.voting and route.veto == "two_sided"
    assert route.inputs["k_res_sigma"] == 0.02
    assert route.inputs["k_res_source"] == "Lanczos theory"

    wide = coadd_gain(_ccds(), **arguments, k_res_sigma=0.05, k_res_source="wide")

    assert not wide.voting and wide.veto == "two_sided"
    assert wide.reason == "its sigma exceeds the voting limit of 5 per cent"


def test_the_coadd_route_notes_a_spread_of_its_electrons_per_count() -> None:
    arguments = {
        "band": "i",
        "target_radec": TARGET_RADEC,
        "k_res": 1.27,
        "k_res_sigma": 0.0,
        "k_res_source": K_RES_SOURCE,
    }
    route = coadd_gain(_ccds(), **arguments)
    low, high = route.witnesses["electrons_per_count_range"]

    assert route.witnesses["electrons_per_count_spread"] == pytest.approx(
        high / low - 1.0, rel=FORMULA_TOLERANCE
    )
    assert route.witnesses["electrons_per_count_spread"] > (
        ELECTRONS_PER_COUNT_SPREAD_NOTE
    )
    assert any("electrons per count of the covering rows" in n for n in route.notes)

    # The three covering rows made alike but for their exposure numbers.
    alike = _ccds()

    for column in ("exptime", "zpt", "sig1", "ccdskycounts"):
        alike[column][1] = alike[column][2] = alike[column][0]

    even = coadd_gain(alike, **arguments)

    assert even.witnesses["electrons_per_count_spread"] == pytest.approx(0.0, abs=1e-12)
    assert not any("electrons per count of the covering" in n for n in even.notes)


@pytest.mark.parametrize(
    ("rows", "band", "target", "message"),
    [
        (None, "z", TARGET_RADEC, "No row of the table is in the band 'z'"),
        (None, "i", (35.0, 20.0), "covers the target"),
        ([{"expnum": 1002, "ccdname": "S9"}], "i", TARGET_RADEC, "share the exposure"),
        ([{"expnum": 1009, "ccdskycounts": 0.01}], "i", TARGET_RADEC, "below 10 times"),
    ],
)
def test_the_coadd_route_says_when_it_does_not_apply(
    rows, band, target, message
) -> None:
    route = coadd_gain(
        _ccds(rows),
        band=band,
        target_radec=target,
        k_res=1.27,
        k_res_sigma=0.0,
        k_res_source=K_RES_SOURCE,
    )

    assert not route.applicable and message in route.reason
    _assert_json(route)


def test_the_coadd_route_needs_the_columns_of_the_table() -> None:
    table = _ccds()
    table.remove_column("sig1")
    route = coadd_gain(
        table,
        band="i",
        target_radec=TARGET_RADEC,
        k_res=1.27,
        k_res_sigma=0.0,
        k_res_source=K_RES_SOURCE,
    )

    assert not route.applicable and "lacks the columns sig1" in route.reason


@pytest.mark.parametrize(
    ("ccds", "keywords", "error", "message"),
    [
        ([1, 2], {}, TypeError, "named columns"),
        (None, {"band": ""}, ValueError, "band must not be empty"),
        (None, {"band": 3}, TypeError, "band must be a string"),
        (None, {"target_radec": (360.0, 0.0)}, ValueError, "right ascension"),
        (None, {"target_radec": (35.0,)}, TypeError, "pair of numbers"),
        (None, {"k_res": 0.0}, ValueError, "k_res must be positive"),
        (None, {"image_unit_per_nmgy": -2.0}, ValueError, "image_unit_per_nmgy"),
        (None, {"k_res_sigma": -0.1}, ValueError, "k_res_sigma must be zero or"),
        (None, {"k_res_sigma": True}, TypeError, "k_res_sigma must be a number"),
        (None, {"k_res_source": ""}, ValueError, "k_res_source must say where"),
        (None, {"k_res_source": 1.27}, TypeError, "k_res_source must be a string"),
    ],
)
def test_the_coadd_route_refuses_invalid_arguments(
    ccds, keywords, error, message
) -> None:
    arguments = {
        "band": "i",
        "target_radec": TARGET_RADEC,
        "k_res": 1.27,
        "k_res_sigma": 0.0,
        "k_res_source": K_RES_SOURCE,
    }
    arguments.update(keywords)

    with pytest.raises(error, match=message):
        coadd_gain(_ccds() if ccds is None else ccds, **arguments)


# The sources that the docstrings cite.


def _words(text: str) -> str:
    """Return a text with its runs of white space made single spaces."""
    return " ".join(text.split())


def test_the_docstrings_cite_their_sources() -> None:
    source = _words(inspect.getsource(gain_routes))
    kernel = _words(drizzle_resampling_factor.__doc__)
    jwst = _words(jwst_resample_gain.__doc__)

    assert "drutil.f" in kernel and "DOBOX" in kernel and "NSIG=2.5" in kernel
    assert "do_kernel_gaussian" in kernel and "Added in V2.9" in kernel
    assert "built the same box is an assumption" not in kernel
    assert "local projected scale" in _words(drizzle_gain.__doc__)
    assert "ranges from 0.88 to 1.06 times the central value" in source
    assert source.count("stated, not measured") >= 4
    assert "not ``EXPTIME``" in jwst and "about ``1 - 8 alpha``" in jwst
    assert "7.5625" in sdss_frame_gain.__doc__ and "6.25" in sdss_frame_gain.__doc__
