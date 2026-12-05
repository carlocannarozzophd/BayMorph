"""The detection of sources for the preparation.

The detection is the one of 0.6 with three changes: the sky of the smoothed
image is a clipped plane, so a gradient no longer raises the threshold; on
request, the threshold is measured on the sky alone, in a second pass that
leaves out the segments of the first, each grown in proportion to its size;
and the map before the deblending is kept. These tests check the three
changes and the rules the detection keeps: excluded pixels take no part, the
settings are checked, and an image without sources gives empty maps. They
check the threshold on white and correlated noise against its known value in
one pass, the default and the rule of the cutout stage, and in two; that one
pass repeats the detection before the second pass existed exactly; and, for
the second pass, the threshold on a galaxy that fills most of a large image
against that of the sky alone, the floors of the pixels it needs and the mesh
diagnostic.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest
from photutils.segmentation import deblend_sources, detect_sources
from photutils.utils.exceptions import NoDetectionsWarning
from scipy import ndimage
from scipy.special import gamma, gammaincinv

import baymorph.preparation.detection as detection_module
from baymorph.core.detection import detect_sources_segmentation
from baymorph.preparation.detection import (
    MESH_BOX_PIXELS,
    MINIMUM_GROWTH_PIXELS,
    MINIMUM_THRESHOLD_PIXELS,
    SMOOTHING_SIGMA,
    THRESHOLD_AREA_SCALED,
    THRESHOLD_FIRST_PASS_KEPT,
    THRESHOLD_FIXED,
    THRESHOLD_ONE_PASS,
    detect,
    fit_sky_plane,
    plane_image,
)


def _blob(shape, x0, y0, peak, width):
    """Return a circular Gaussian source."""
    rows, columns = np.indices(shape, dtype=float)

    return peak * np.exp(-((columns - x0) ** 2 + (rows - y0) ** 2) / (2 * width**2))


def _noise(shape, seed=3):
    return np.random.default_rng(seed).normal(0.0, 1.0, shape)


def test_the_sky_plane_is_recovered_under_sources() -> None:
    shape = (201, 251)
    truth = (5.0, 0.02, -0.03)
    image = plane_image(truth, shape) + _noise(shape)
    image += _blob(shape, 60.0, 50.0, 40.0, 3.0) + _blob(shape, 180.0, 140.0, 25.0, 5.0)

    plane, scale = fit_sky_plane(image)

    assert plane[0] == pytest.approx(truth[0], abs=0.02)
    assert plane[1] == pytest.approx(truth[1], abs=2e-4)
    assert plane[2] == pytest.approx(truth[2], abs=2e-4)
    # The clipped standard deviation of a unit Gaussian at 3 sigma.
    assert scale == pytest.approx(0.9866, abs=0.01)


def test_a_gradient_does_not_raise_the_threshold() -> None:
    shape = (301, 301)
    flat = _noise(shape) + _blob(shape, 150.0, 150.0, 2.0, 4.0)
    tilted = flat + plane_image((0.0, 0.05, 0.03), shape)

    on_flat = detect(flat)
    on_tilted = detect(tilted)

    with pytest.warns(NoDetectionsWarning):
        old = detect_sources_segmentation(tilted, n_sigma=3.0, n_pixels=20)

    old_noise = (old.threshold_level - old.background_level) / 3.0

    assert on_tilted.noise == pytest.approx(on_flat.noise, rel=0.01)
    assert on_tilted.plane[1] == pytest.approx(0.05, abs=1e-3)
    # The constant sky of 0.6 counts the gradient as noise and misses the
    # source.
    assert old_noise > 5.0 * on_tilted.noise
    assert old.segmentation is None
    assert on_tilted.labels[150, 150] > 0
    assert on_flat.labels[150, 150] > 0


def test_the_map_before_the_deblending_is_kept() -> None:
    shape = (161, 161)
    image = _noise(shape) * 0.2
    image += _blob(shape, 70.0, 80.0, 30.0, 6.0) + _blob(shape, 92.0, 80.0, 20.0, 6.0)

    detection = detect(image)
    labels, parents = detection.labels, detection.parents
    left, right = int(labels[80, 70]), int(labels[80, 92])

    assert left > 0 and right > 0 and left != right
    assert parents[80, 70] == parents[80, 92] > 0
    assert detection.count == 2

    for label in np.unique(labels[labels > 0]):
        owners = np.unique(parents[labels == label])

        assert owners.size == 1 and owners[0] > 0


def test_excluded_pixels_take_no_part() -> None:
    shape = (121, 121)
    image = _noise(shape) + _blob(shape, 60.0, 60.0, 30.0, 4.0)
    image[:, :30] = np.nan
    excluded = ~np.isfinite(image)

    detection = detect(image, excluded=excluded)

    assert not np.any(detection.labels[excluded])
    assert not np.any(detection.parents[excluded])
    assert np.all(detection.smoothed[excluded] == 0.0)
    assert detection.labels[60, 60] > 0

    with pytest.raises(ValueError, match="non-finite pixels that are not excluded"):
        detect(image)

    with pytest.raises(ValueError, match="excludes every pixel"):
        detect(image, excluded=np.ones(shape, dtype=bool))

    with pytest.raises(ValueError, match="the shape"):
        detect(image, excluded=excluded[:-1])


def test_an_image_without_sources_gives_empty_maps() -> None:
    detection = detect(_noise((101, 101)), n_sigma=50.0)

    assert detection.count == 0
    assert not np.any(detection.labels)
    assert not np.any(detection.parents)
    assert detection.threshold == pytest.approx(50.0 * detection.noise)

    constant = detect(np.full((40, 40), 7.0))

    assert constant.noise == 0.0
    assert constant.count == 0


@pytest.mark.parametrize(
    ("level", "shape"),
    [
        (7.0, (64, 64)),
        (0.1, (41, 41)),
        (0.3, (41, 41)),
        (7.1, (37, 53)),
        (math.pi, (101, 101)),
        (math.e, (40, 40)),
        (123.456, (100, 100)),
        (1000.1, (37, 53)),
    ],
)
def test_a_flat_image_has_no_noise_and_no_sources(level, shape) -> None:
    # The fit of the plane leaves a flat image only its rounding, a few units
    # of the last place on some platforms and none on others: neither noise
    # nor a source.
    image = np.full(shape, level)
    detection = detect(image)

    assert fit_sky_plane(image)[1] == 0.0
    assert detection.noise == 0.0
    assert detection.count == 0
    assert not np.any(detection.parents)


def test_the_maps_are_read_only_and_record_their_settings() -> None:
    detection = detect(_noise((81, 81)) + _blob((81, 81), 40.0, 40.0, 30.0, 3.0))

    for array in (detection.labels, detection.parents, detection.smoothed):
        assert not array.flags.writeable

    assert detection.settings["n_pixels"] == 20
    assert detection.settings["smoothing_sigma"] == SMOOTHING_SIGMA
    assert detection.settings["threshold_passes"] == 1


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"n_sigma": 0.0}, "n_sigma"),
        ({"n_sigma": math.nan}, "n_sigma"),
        ({"n_pixels": 0}, "n_pixels"),
        ({"n_levels": 2.5}, "n_levels"),
        ({"contrast": 1.5}, "contrast"),
        ({"contrast": True}, "contrast"),
    ],
)
def test_invalid_settings_are_refused(settings, message) -> None:
    with pytest.raises(ValueError, match=message):
        detect(_noise((41, 41)), **settings)


def test_a_plane_needs_three_pixels() -> None:
    image = np.ones((5, 5))
    excluded = np.ones((5, 5), dtype=bool)
    excluded[0, :2] = False

    with pytest.raises(ValueError, match="at least three pixels"):
        fit_sky_plane(image, excluded)


# --- The threshold, in one pass and from the sky alone -------------------------------

FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))
SMOOTHED_WHITE_SCALE = 1.0 / (4.0 * math.sqrt(math.pi))
"""The scale of white noise of unit scale smoothed by the kernel of the
detection, 1 / (2 sqrt(pi) SMOOTHING_SIGMA) = 0.1410."""

CORRELATION_SIGMA = 0.4963
"""Width, in pixels, of the Gaussian kernel of scipy.ndimage that correlates
white noise to a lag-1 correlation of 0.254."""


@pytest.mark.parametrize(
    ("passes", "rule"), [(1, THRESHOLD_ONE_PASS), (2, THRESHOLD_AREA_SCALED)]
)
def test_on_white_noise_the_threshold_is_that_of_the_smoothed_noise(
    passes, rule
) -> None:
    # No source on 1024 x 1024 pixels of white noise of unit scale: the
    # threshold above the plane is n_sigma times the scale of the smoothed
    # noise, 3 / (4 sqrt(pi)) = 0.423, within 5 per cent, in one pass, the
    # rule of the cutout stage, and in two.
    detection = detect(
        np.random.default_rng(101).normal(0.0, 1.0, (1024, 1024)),
        threshold_passes=passes,
    )

    assert 3.0 * SMOOTHED_WHITE_SCALE == pytest.approx(0.423, abs=5e-4)
    assert abs(detection.threshold / (3.0 * SMOOTHED_WHITE_SCALE) - 1.0) <= 0.05
    assert detection.threshold_passes == passes
    assert detection.threshold_rule == rule


@pytest.mark.parametrize("passes", [1, 2])
def test_on_correlated_noise_the_threshold_is_that_of_the_smoothed_noise(
    passes,
) -> None:
    # White noise smoothed by a Gaussian kernel of 0.4963 px, whose lag-1
    # correlation, computed here from the kernel itself, is 0.254. The
    # threshold is n_sigma times the clipped scale of the same noise smoothed
    # by the detection, within 5 per cent, in one pass and in two.
    impulse = np.zeros(41)
    impulse[20] = 1.0
    kernel = ndimage.gaussian_filter1d(impulse, CORRELATION_SIGMA)
    correlation = np.sum(kernel[:-1] * kernel[1:]) / np.sum(kernel**2)
    white = np.random.default_rng(102).normal(0.0, 1.0, (1024, 1024))
    # The two-dimensional kernel is the product of two such kernels, so the
    # scale of the correlated noise is the sum of the squares of one.
    noise = ndimage.gaussian_filter(white, CORRELATION_SIGMA) / np.sum(kernel**2)

    detection = detect(noise, threshold_passes=passes)
    _, scale = fit_sky_plane(ndimage.gaussian_filter(noise, SMOOTHING_SIGMA))

    assert correlation == pytest.approx(0.254, abs=5e-4)
    assert np.std(noise) == pytest.approx(1.0, abs=0.01)
    assert abs(detection.threshold / (3.0 * scale) - 1.0) <= 0.05


def test_on_a_galaxy_that_fills_the_image_the_threshold_is_that_of_the_sky_alone():
    # A Sérsic galaxy of n = 4, R_e = 150 px, q = 0.8, a position angle of
    # 0.3 rad and a flux of 4e6, convolved with a Gaussian PSF of FWHM 2.74
    # px, at the centre of 1451 x 1451 pixels on a sky of 100 with white
    # noise of scale 2.598, drawn first from the seed 1212; I_e is 3.77 noise
    # scales. With two passes, with and without a tilt of 0.49 noise scales
    # across the image, the threshold is that of the same noise without the
    # galaxy, within 5 per cent; the first pass, the threshold of one pass and
    # of the cutout stage, errs high by about half.
    shape = (1451, 1451)
    centre, scale, sky = 725.0, 2.598, 100.0
    noise = np.random.default_rng(1212).normal(0.0, scale, shape)
    n, r_e, q, theta, flux = 4.0, 150.0, 0.8, 0.3, 4.0e6
    b = gammaincinv(2.0 * n, 0.5)
    i_e = flux / (
        2.0 * math.pi * n * q * r_e**2 * math.exp(b) * b ** (-2.0 * n) * gamma(2.0 * n)
    )
    rows, columns = np.indices(shape, dtype=float)
    dx, dy = columns - centre, rows - centre
    along = dx * math.cos(theta) + dy * math.sin(theta)
    across = (-dx * math.sin(theta) + dy * math.cos(theta)) / q
    galaxy = i_e * np.exp(-b * ((np.hypot(along, across) / r_e) ** (1.0 / n) - 1.0))
    galaxy = ndimage.gaussian_filter(galaxy, 2.74 / FWHM_PER_SIGMA)
    tilt = 0.49 * scale * (columns - centre) / shape[1]

    flat = detect(sky + noise, threshold_passes=2)
    on_galaxy = detect(sky + galaxy + noise, threshold_passes=2)
    tilted = detect(sky + galaxy + noise + tilt, threshold_passes=2)

    assert i_e / scale == pytest.approx(3.77, abs=0.01)
    assert flat.threshold / scale == pytest.approx(3.0 * SMOOTHED_WHITE_SCALE, rel=0.05)

    for detection in (on_galaxy, tilted):
        assert abs(detection.threshold / flat.threshold - 1.0) <= 0.05
        assert detection.threshold_rule == THRESHOLD_AREA_SCALED
        assert detection.noise_first_pass > 1.4 * flat.noise


def _detection_of_one_pass(image, excluded):
    """Return the maps, the plane, the noise and the threshold of the
    detection of one pass, computed here from its primitives: the smoothing
    normalized by the smoothed weights of the pixels that are not excluded,
    the clipped plane, and the detection and the deblending of Photutils with
    the default settings."""
    weights = ndimage.gaussian_filter((~excluded).astype(float), sigma=SMOOTHING_SIGMA)
    smoothed = ndimage.gaussian_filter(
        np.where(excluded, 0.0, image), sigma=SMOOTHING_SIGMA
    )
    smoothed = np.divide(
        smoothed, weights, out=np.zeros_like(smoothed), where=weights > 0.0
    )
    plane, noise = fit_sky_plane(smoothed, excluded)
    residual = smoothed - plane_image(plane, image.shape)
    residual[excluded] = 0.0
    threshold = 3.0 * noise

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoDetectionsWarning)
        found = detect_sources(residual, threshold, n_pixels=20, mask=excluded)

    deblended = deblend_sources(
        residual, found, n_pixels=20, n_levels=32, contrast=0.001, progress_bar=False
    )

    return {
        "labels": np.asarray(deblended.data, dtype=np.int32),
        "parents": np.asarray(found.data, dtype=np.int32),
        "smoothed": residual,
        "plane": plane,
        "noise": noise,
        "threshold": threshold,
    }


def _galaxy_with_neighbours():
    """Return a Sérsic galaxy of n = 4 with neighbours, one on its envelope,
    on white noise of unit scale, and its excluded pixels: a strip along the
    left edge and a corner, which hold no data."""
    shape = (301, 351)
    rows, columns = np.indices(shape, dtype=float)
    radius = np.hypot(columns - 170.3, (rows - 150.6) / 0.7)
    image = 20.0 * np.exp(-gammaincinv(8.0, 0.5) * ((radius / 30.0) ** 0.25 - 1.0))
    image += _blob(shape, 215.0, 170.0, 60.0, 2.5) + _blob(shape, 60.0, 50.0, 40.0, 3.0)
    image += _blob(shape, 300.0, 250.0, 25.0, 4.0) + _noise(shape, seed=7)
    excluded = np.zeros(shape, dtype=bool)
    excluded[:, :12] = True
    excluded[280:, 300:] = True
    image[excluded] = np.nan

    return image, excluded


def test_one_pass_repeats_the_detection_before_the_sky_alone_rule() -> None:
    # One pass is the default, and the detection of the cutout stage.
    image, excluded = _galaxy_with_neighbours()

    detection = detect(image, excluded=excluded, threshold_passes=1)
    default = detect(image, excluded=excluded)
    expected = _detection_of_one_pass(image, excluded)

    for name in ("labels", "parents", "smoothed"):
        assert np.array_equal(getattr(detection, name), expected[name]), name
        assert np.array_equal(getattr(default, name), expected[name]), name

    assert default.threshold_passes == default.settings["threshold_passes"] == 1
    assert (default.plane, default.noise, default.threshold) == (
        detection.plane,
        detection.noise,
        detection.threshold,
    )
    assert detection.plane == expected["plane"]
    assert detection.noise == expected["noise"]
    assert detection.threshold == expected["threshold"]
    # The deblending split a detection, so the maps are not trivial.
    assert np.unique(detection.parents[detection.parents > 0]).size < detection.count
    assert detection.threshold_rule == THRESHOLD_ONE_PASS
    assert detection.noise_first_pass == detection.noise
    assert detection.plane_first_pass == detection.plane
    assert detection.threshold_pixels == np.count_nonzero(~excluded)
    assert detection.noise_mesh is None
    assert THRESHOLD_ONE_PASS in detection.noise_mesh_reason


def _source_filling(side, width):
    """Return a round Gaussian source of peak 20 and the given width at the
    centre of a square image of white noise of unit scale."""
    centre = (side - 1) / 2.0

    return _blob((side, side), centre, centre, 20.0, width) + _noise(
        (side, side), seed=11
    )


def test_when_the_scaled_growth_leaves_too_few_pixels_the_growth_is_fixed() -> None:
    # A source of 14 px in 151 x 151 pixels: grown by the radius of its
    # segment, about 38 px, the segment leaves about 4200 pixels; grown by
    # 20 px, about 11 800.
    image = _source_filling(151, 14.0)

    detection = detect(image, threshold_passes=2)
    first = detect(image, threshold_passes=1)
    record = json.loads(json.dumps(detection.threshold_record()))

    assert detection.threshold_rule == THRESHOLD_FIXED
    assert detection.threshold_pixels >= MINIMUM_THRESHOLD_PIXELS
    assert detection.threshold_pixels < image.size
    assert "area-scaled growth leave" in detection.threshold_reason
    assert detection.threshold_warning is None
    assert detection.noise_first_pass == first.noise
    assert detection.plane_first_pass == first.plane
    assert record["rule"] == THRESHOLD_FIXED
    assert record["pixels"] == detection.threshold_pixels


def test_when_even_the_fixed_growth_leaves_too_few_pixels_the_first_pass_is_kept():
    # A source of 16 px fills 141 x 141 pixels: grown by 20 px, its segment
    # leaves fewer than 10 000 pixels, and the first pass is kept with its
    # maps, with a warning.
    image = _source_filling(141, 16.0)

    detection = detect(image, threshold_passes=2)
    first = detect(image, threshold_passes=1)
    record = json.loads(json.dumps(detection.threshold_record()))

    assert detection.threshold_rule == THRESHOLD_FIRST_PASS_KEPT
    assert "may err high" in detection.threshold_warning
    assert f"grown by {MINIMUM_GROWTH_PIXELS:g} pixels" in detection.threshold_reason

    for name in ("labels", "parents", "smoothed"):
        assert np.array_equal(getattr(detection, name), getattr(first, name)), name

    assert (detection.plane, detection.noise, detection.threshold) == (
        first.plane,
        first.noise,
        first.threshold,
    )
    assert detection.threshold_pixels == image.size
    assert detection.noise_mesh is None
    assert THRESHOLD_FIRST_PASS_KEPT in detection.noise_mesh_reason
    assert record["rule"] == THRESHOLD_FIRST_PASS_KEPT
    assert record["warning"] == detection.threshold_warning


def test_an_image_without_noise_makes_no_second_pass() -> None:
    detection = detect(np.full((64, 64), 7.0), threshold_passes=2)

    assert detection.threshold_rule == THRESHOLD_FIRST_PASS_KEPT
    assert detection.threshold_reason.startswith("no noise")
    assert detection.threshold_warning is None
    assert detection.noise == detection.noise_first_pass == 0.0


def test_the_smallest_growth_is_that_of_the_masks_of_the_cutout_stage() -> None:
    from baymorph.preparation.cutout import MASK_GROWTH_PIXELS

    assert MINIMUM_GROWTH_PIXELS == MASK_GROWTH_PIXELS


def test_the_mesh_diagnostic_is_measured_or_says_why_not() -> None:
    # The second pass measures the mesh diagnostic.
    measured = detect(_noise((256, 256), seed=21), threshold_passes=2)
    narrow = detect(_noise((31, 400), seed=22), threshold_passes=2)
    excluded = np.zeros((200, 200), dtype=bool)
    excluded[:, ::5] = True
    refused = detect(
        _noise((200, 200), seed=23), excluded=excluded, threshold_passes=2
    )

    # On noise alone the median of the boxes holds only noise, and the scale
    # less it stays within a few per cent of the scale about the plane.
    assert measured.noise_mesh == pytest.approx(measured.noise, rel=0.05)
    assert measured.noise_mesh_reason is None
    assert measured.threshold_record()["mesh"]["box_pixels"] == MESH_BOX_PIXELS == 32
    # Photutils would shrink a box larger than the image without a word.
    assert narrow.noise_mesh is None
    assert "smaller than a box" in narrow.noise_mesh_reason
    # Every box loses a fifth of its pixels, more than Photutils accepts.
    assert refused.noise_mesh is None
    assert "All boxes contain" in refused.noise_mesh_reason


@pytest.mark.parametrize(
    "message",
    [
        "All boxes contain <= 921 good pixels. Please check your data or increase "
        '"exclude_percentile" to allow more boxes to be included.',
        "All boxes contain fewer than 921.6 unmasked or finite pixels or are "
        "completely masked (box_size=(32, 32), exclude_percentile=10.0). Please "
        'check your data or increase "exclude_percentile" to allow more boxes to '
        "be included",
    ],
)
def test_the_refusal_of_the_boxes_is_read_in_both_wordings_of_photutils(
    monkeypatch, message
) -> None:
    # Photutils 3.0 and 3.1 word the refusal of a background whose boxes hold
    # too few pixels differently; the mesh diagnostic reads both, and any
    # other error of the background still stops the detection.
    def refuse(*arguments, **keywords):
        raise ValueError(message)

    monkeypatch.setattr(detection_module, "Background2D", refuse)

    detection = detect(_noise((256, 256), seed=21), threshold_passes=2)

    assert detection.noise_mesh is None
    assert message in detection.noise_mesh_reason

    def fail(*arguments, **keywords):
        raise ValueError("The box size is not valid.")

    monkeypatch.setattr(detection_module, "Background2D", fail)

    with pytest.raises(ValueError, match="The box size is not valid"):
        detect(_noise((256, 256), seed=21), threshold_passes=2)


@pytest.mark.parametrize("value", [0, 3, True, 2.0, "2"])
def test_the_passes_of_the_threshold_are_one_or_two(value) -> None:
    with pytest.raises(ValueError, match="threshold_passes must be 1 or 2"):
        detect(_noise((41, 41)), threshold_passes=value)


def test_the_threshold_record_says_how_the_threshold_was_measured() -> None:
    shape = (201, 201)
    detection = detect(
        _noise(shape, seed=24) + _blob(shape, 100.0, 100.0, 30.0, 4.0),
        threshold_passes=2,
    )
    record = detection.threshold_record()

    assert json.loads(json.dumps(record)) == record
    assert set(record) == {
        "passes",
        "rule",
        "reason",
        "warning",
        "plane",
        "noise",
        "threshold",
        "pixels",
        "pixels_counted",
        "first_pass",
        "mesh",
        "minimum_growth_pixels",
        "minimum_threshold_pixels",
    }
    assert record["passes"] == detection.settings["threshold_passes"] == 2
    assert record["rule"] == THRESHOLD_AREA_SCALED and record["reason"] is None
    assert record["threshold"] == detection.threshold
    assert detection.threshold == pytest.approx(3.0 * detection.noise, rel=1e-12)
    assert record["first_pass"]["noise"] == detection.noise_first_pass
    assert record["first_pass"]["threshold"] == pytest.approx(
        3.0 * detection.noise_first_pass, rel=1e-12
    )
    assert record["mesh"]["noise"] == detection.noise_mesh
    assert record["minimum_growth_pixels"] == MINIMUM_GROWTH_PIXELS
    assert record["minimum_threshold_pixels"] == MINIMUM_THRESHOLD_PIXELS
