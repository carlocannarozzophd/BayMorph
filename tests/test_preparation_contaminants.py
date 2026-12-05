"""Which detected segments hold a source above the light of the target (AD-050).

The light level is the median of the smoothed image in elliptical annuli about
the target position, interpolated in radius; a segment holds a source when
enough connected pixels exceed it by the local excess, ``n_sigma`` times the
larger of the noise of the detection and the robust scale of the smoothed
image less the level. These tests check the level and the local excess
against direct computations, the test of a segment against its rule and
against the function of 0.6, and the release on a galaxy that the deblending
splits: its own pieces and the peaks of the noise on its wings are released,
a neighbour on its envelope and the sources far from it are kept, and the
second pass measures what it states. They also check the two options of the
release: the level of the first pass with the pieces of the target's own
detection in its medians, on a flat disc whose target segment is a small
piece of it, and the plane of the far sky as the level beyond the last
complete annulus, on a source in the corner of an image. They check the record
of the release, and the level and the excess that the record rebuilds. Then
they check the second pass that keeps the first ellipse: on a noise-free
galaxy, a bright sibling that the first pass keeps lifts the level about a
faint source, which that pass, with the kept segments out of its level, keeps;
it repeats a first pass that keeps no sibling, and the record says which
second pass was made. Last, they check the compact sources inside the target
segment: the widths that set their inner radius, the rule of a compact or
bright group on synthetic bodies, the limit of their masks at the inner
radius, and a lone target, which makes no pass and still gets them.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy import ndimage
from scipy.special import gammaincinv

import baymorph.preparation.contaminants as contaminants_module
from baymorph.core.detection import segments_above_level as segments_above_level_06
from baymorph.preparation.contaminants import (
    BRIGHT_EXCESS_FACTOR,
    COMPACT_AREA_FACTOR,
    EVERY_OTHER_SEGMENT,
    EXCESS_BIN_PIXELS,
    FIRST_PASS_MASKS_AND_KEPT,
    INSIDE_R_IN,
    NO_PASS_MADE,
    NOT_A_LOCAL_MAXIMUM,
    NOT_COMPACT_NOR_BRIGHT,
    OTHER_DETECTIONS,
    R_IN_WIDTHS,
    TARGET_SOURCE_GROWTH_WIDTHS,
    WIDTH_FROM_HEADER,
    WIDTH_FROM_IMAGE,
    WIDTH_FROM_SMOOTHING,
    Release,
    TargetSources,
    light_level,
    local_excess,
    release_segments,
    segments_above_level,
)
from baymorph.preparation.detection import (
    SMOOTHING_SIGMA,
    Detection,
    detect,
    plane_image,
)
from baymorph.preparation.profile import (
    SECTOR_HALF_SHARE,
    Ellipse,
    ReferenceSky,
    complete_radius,
    ellipse_of_segment,
    grown,
    reference_sky,
)
from baymorph.preparation.target import select_target_segment
from baymorph.stats.robust import MAD_TO_SIGMA

SIDE = 501
CENTRE = (250.27, 249.87)
NEIGHBOUR = (250.27 + 60.0 * math.cos(2.0), 249.87 + 60.0 * math.sin(2.0))
FAR = ((40.0, 45.0), (455.0, 470.0))


def _square(shape, x, y, half):
    """Return a boolean square of side ``2 half + 1`` centred on (x, y)."""
    mask = np.zeros(shape, dtype=bool)
    mask[y - half : y + half + 1, x - half : x + half + 1] = True

    return mask


def _blob(shape, x, y, peak, width):
    """Return a round Gaussian source of ``peak`` at (x, y)."""
    rows, columns = np.indices(shape, dtype=float)

    return peak * np.exp(-((columns - x) ** 2 + (rows - y) ** 2) / (2 * width**2))


@pytest.fixture(scope="module")
def scene():
    """A Sérsic galaxy of index 4 split by the deblending, with neighbours.

    The galaxy has 15 noise scales at R_e = 40 px and an axis ratio of 0.67;
    a compact neighbour lies on its envelope at 1.5 R_e, and two lie far from
    it. The noise is white, of unit scale.
    """
    shape = (SIDE, SIDE)
    radius, _ = Ellipse(x0=CENTRE[0], y0=CENTRE[1], q=0.67, theta=0.5).coordinates(
        shape
    )
    b = gammaincinv(8.0, 0.5)
    galaxy = 15.0 * np.exp(-b * ((radius / 40.0) ** 0.25 - 1.0))
    image = galaxy + _blob(shape, *NEIGHBOUR, 200.0, 2.0)

    for x, y in FAR:
        image = image + _blob(shape, x, y, 100.0, 2.0)

    image = image + np.random.default_rng(5).normal(0.0, 1.0, shape)
    detection = detect(image)
    selection = select_target_segment(
        detection.labels, CENTRE, parents=detection.parents, flux=detection.smoothed
    )

    return {"image": image, "detection": detection, "label": selection.label}


def _label_at(detection, position):
    """Return the label of the segment at a position."""
    return int(detection.labels[int(round(position[1])), int(round(position[0]))])


# --- The light level ---------------------------------------------------------------


def test_the_light_level_interpolates_the_median_of_each_annulus_in_radius() -> None:
    rng = np.random.default_rng(3)
    shape = (57, 64)
    data = rng.normal(size=shape)
    masked = rng.random(shape) < 0.3
    ellipse = Ellipse(x0=30.4, y0=25.7, q=0.6, theta=0.4)

    level = light_level(data, ellipse, masked)
    radius, _ = ellipse.coordinates(shape)
    index = np.floor(radius).astype(int)
    middles, medians = [], []

    for number in range(index.max() + 1):
        members = (index == number) & ~masked

        if np.any(members):
            middles.append(number + 0.5)
            medians.append(np.median(data[members]))

    # The level is interpolated in radius between the medians placed at the
    # middle of their annuli, no longer the median of the pixel's own annulus.
    np.testing.assert_allclose(
        level, np.interp(radius, middles, medians), rtol=0, atol=1e-15
    )
    assert len(middles) > 30


def test_an_empty_annulus_takes_the_value_interpolated_from_its_neighbours() -> None:
    shape = (41, 41)
    ellipse = Ellipse(x0=20.0, y0=20.0, q=1.0, theta=0.0)
    radius, _ = ellipse.coordinates(shape)
    index = np.floor(radius).astype(int)
    data = (10.0 - radius).clip(0.0)
    masked = (index == 5) | (index == 6)

    level = light_level(data, ellipse, masked)
    four = np.median(data[index == 4])
    seven = np.median(data[index == 7])
    between = (radius >= 4.5) & (radius <= 7.5)

    # The level is interpolated at the radius of each pixel: the empty annuli
    # are skipped, and their pixels read the line between the medians placed
    # at the middles of annuli 4 and 7.
    np.testing.assert_allclose(
        level[between], four + (seven - four) * (radius[between] - 4.5) / 3.0
    )
    assert np.all(np.isin(index[between], (4, 5, 6, 7)))
    assert np.any(index[between] == 5) and np.any(index[between] == 6)


def test_the_light_level_is_exact_for_a_profile_linear_between_annulus_middles():
    # Every pixel of annulus k holds a + b (k + 0.5), so the medians lie on
    # the line a + b r at the middles of the annuli; annuli 5 and 6 are
    # masked, and the line through their neighbours is the same line. The
    # annuli from 40 on are masked too, so that the last median is that of
    # annulus 39.
    shape = (61, 71)
    ellipse = Ellipse(x0=35.2, y0=29.9, q=0.7, theta=0.6)
    radius, _ = ellipse.coordinates(shape)
    index = np.floor(radius).astype(int)
    a, b = 4.0, -0.15
    data = a + b * (index + 0.5)
    masked = (index == 5) | (index == 6) | (index >= 40)

    level = light_level(data, ellipse, masked)
    last = 39.5
    between = (radius >= 0.5) & (radius <= last)

    np.testing.assert_allclose(level[between], a + b * radius[between], atol=1e-12)
    # Inside the middle of the first annulus and beyond that of the last, the
    # nearest median holds.
    np.testing.assert_allclose(level[radius < 0.5], a + b * 0.5, atol=1e-12)
    np.testing.assert_allclose(level[radius > last], a + b * last, atol=1e-12)
    assert np.any(radius < 0.5) and np.any(radius > last)


def test_beyond_the_last_annulus_with_pixels_the_level_keeps_its_value() -> None:
    shape = (41, 41)
    ellipse = Ellipse(x0=20.0, y0=20.0, q=1.0, theta=0.0)
    radius, _ = ellipse.coordinates(shape)
    data = np.ones(shape)
    data[radius >= 12.0] = 5.0
    masked = radius >= 12.0

    level = light_level(data, ellipse, masked)

    assert np.all(level[radius >= 12.0] == 1.0)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"masked": np.ones((9, 9), bool)}, "no unmasked pixel"),
        ({"data": np.full((9, 9), np.nan)}, "finite"),
        ({"masked": np.zeros((5, 5), bool)}, "shape"),
    ],
)
def test_the_light_level_refuses_what_it_cannot_read(change, message) -> None:
    arguments = {"data": np.zeros((9, 9)), "masked": np.zeros((9, 9), bool)}
    arguments.update(change)

    with pytest.raises(ValueError, match=message):
        light_level(
            arguments["data"],
            Ellipse(x0=4.0, y0=4.0, q=1.0, theta=0.0),
            arguments["masked"],
        )


def test_the_medians_of_the_annuli_are_those_of_numpy() -> None:
    # Values rounded to quarters, so that many are equal, in 200 bins: bins
    # 0-9 and 190-199 hold none, bins 10-19 one value each and bins 20-29 two,
    # and bins 30-189 the others at random.
    rng = np.random.default_rng(3)
    values = np.round(rng.normal(0.0, 5.0, 50_000) * 4.0) / 4.0
    bins = rng.integers(30, 190, values.size)
    bins[:10] = np.arange(10, 20)
    bins[10:30] = np.repeat(np.arange(20, 30), 2)

    held, medians = contaminants_module._medians(values, bins, 200)

    np.testing.assert_array_equal(held, np.arange(10, 190))
    assert np.array_equal(medians, [np.median(values[bins == k]) for k in held])
    assert np.unique(values).size < values.size // 10


# --- The local excess -----------------------------------------------------------------


def test_on_pure_noise_the_robust_scale_is_the_noise_within_its_scatter() -> None:
    # White noise without sources, detected as the stage detects it. The
    # robust scale of a bin of 200 pixels of the smoothed image scatters by
    # 11-17 per cent about the scale of the noise, and the noise of the
    # detection, a standard deviation clipped at 3 sigma until it converges,
    # lies 1.5 per cent below it for Gaussian values (computed). Over more
    # than 100 bins the mean ratio is known to about 2 per cent, the scatter
    # of the bins is at most the largest stated, and no bin strays by more
    # than four times that scatter.
    image = np.random.default_rng(13).normal(0.0, 1.0, (301, 301))
    detection = detect(image)
    ellipse = Ellipse(x0=150.3, y0=149.8, q=0.8, theta=0.3)
    masked = (detection.labels > 0) | detection.excluded
    level = light_level(detection.smoothed, ellipse, masked)

    local = local_excess(
        detection.smoothed,
        level,
        masked,
        ellipse,
        noise=detection.noise,
        n_sigma=3.0,
        sky_radius=140.0,
    )
    ratio = local.scales / detection.noise

    assert ratio.size > 100
    assert np.all(local.pixels >= EXCESS_BIN_PIXELS)
    assert abs(ratio.mean() - 1.0) < 0.05
    assert ratio.std() < 0.17
    assert np.all(np.abs(ratio - 1.0) < 4 * 0.17)


def test_the_excess_is_that_of_the_detection_only_beyond_the_far_sky() -> None:
    # The noise given is half the scale of the image, so that the robust
    # scale sets the excess wherever it is used.
    image = np.random.default_rng(14).normal(0.0, 1.0, (201, 201))
    ellipse = Ellipse(x0=100.4, y0=99.7, q=0.75, theta=-0.4)
    masked = np.zeros(image.shape, dtype=bool)
    level = light_level(image, ellipse, masked)
    radius, _ = ellipse.coordinates(image.shape)
    beyond = radius >= 60.0
    noise = 0.5

    near = local_excess(
        image, level, masked, ellipse, noise=noise, n_sigma=3.0, sky_radius=60.0
    )
    alone = local_excess(image, level, masked, ellipse, noise=noise, n_sigma=3.0)

    def expected(local):
        return 3.0 * np.maximum(noise, np.interp(radius, local.radii, local.scales))

    assert np.all(near.values[beyond] == 3.0 * noise)
    np.testing.assert_allclose(near.values[~beyond], expected(near)[~beyond])
    assert near.radii.max() < 60.0
    assert near.at_sky_radius == pytest.approx(
        3.0 * max(noise, float(np.interp(60.0, near.radii, near.scales)))
    )
    # Without a far sky the robust scale holds at every radius: a direct call
    # does not fall back to the excess of the detection.
    assert alone.at_sky_radius is None and alone.sky_radius is None
    np.testing.assert_allclose(alone.values, expected(alone))
    assert np.all(alone.values[beyond] > 3.0 * noise)
    assert alone.radii.max() > 60.0

    record = json.loads(json.dumps(near.as_dict()))

    assert record["beyond_the_sky_radius"] == 3.0 * noise
    assert record["excess"] == pytest.approx(
        [3.0 * max(noise, scale) for scale in near.scales]
    )
    assert record["bin_pixels"] == EXCESS_BIN_PIXELS
    assert not near.values.flags.writeable


def test_the_bins_of_the_scale_merge_annuli_until_each_holds_enough_pixels() -> None:
    # One row of pixels about its first pixel: annulus k holds pixel k alone.
    # The values alternate about 0 by a step c that grows from bin to bin, so
    # that the robust scale of a bin is 1.4826 c. The 1100 pixels make four
    # bins of 200 and a last one of 300: the last 100 annuli join the bin
    # before.
    width = 1100
    ellipse = Ellipse(x0=0.0, y0=0.0, q=1.0, theta=0.0)
    columns = np.arange(width)
    steps = 0.1 * (np.minimum(columns // EXCESS_BIN_PIXELS, 4) + 1)
    data = (steps * np.where(columns % 2 == 0, 1.0, -1.0))[np.newaxis, :]
    zero = np.zeros((1, width))
    masked = np.zeros((1, width), dtype=bool)

    local = local_excess(data, zero, masked, ellipse, noise=0.01, n_sigma=3.0)

    assert local.pixels.tolist() == [200, 200, 200, 200, 300]
    np.testing.assert_allclose(local.radii, [99.5, 299.5, 499.5, 699.5, 949.5])
    np.testing.assert_allclose(local.scales, MAD_TO_SIGMA * 0.1 * np.arange(1, 6))
    np.testing.assert_allclose(
        local.values[0], 3.0 * np.interp(columns, local.radii, local.scales)
    )

    # The masked pixels do not count: with every other pixel masked, the
    # first bin spans 399 annuli, and the last 150 pixels join the second.
    half = local_excess(
        data, zero, (columns % 2 == 1)[np.newaxis, :], ellipse, noise=0.01, n_sigma=3.0
    )
    # With fewer pixels than a bin in all, one bin holds them all.
    few = local_excess(
        data[:, :150], zero[:, :150], masked[:, :150], ellipse, noise=0.01, n_sigma=3.0
    )

    assert half.pixels.tolist() == [200, 350]
    assert few.pixels.tolist() == [150]


# --- The test of a segment -----------------------------------------------------------


def test_a_segment_holds_a_source_when_enough_connected_pixels_clear_the_level():
    shape = (40, 40)
    image = np.zeros(shape)
    labels = np.zeros(shape, dtype=int)
    source = _square(shape, 10, 10, 3)
    labels[source] = 1
    image[source] = 2.0

    holds, footprint = segments_above_level(
        image, labels, np.array([1]), level=np.zeros(shape), excess=1.0, n_pixels=20
    )

    assert holds.tolist() == [True]
    assert np.array_equal(footprint, source)

    holds, footprint = segments_above_level(
        image,
        labels,
        np.array([1]),
        level=np.full(shape, 1.5),
        excess=1.0,
        n_pixels=20,
    )

    assert holds.tolist() == [False]
    assert not np.any(footprint)


def test_the_footprint_is_the_part_of_the_segment_above_the_level() -> None:
    shape = (40, 40)
    image = np.zeros(shape)
    labels = np.zeros(shape, dtype=int)
    segment = _square(shape, 20, 20, 10)
    core = _square(shape, 15, 20, 3)
    labels[segment] = 4
    image[segment] = 0.5
    image[core] = 3.0

    holds, footprint = segments_above_level(
        image, labels, np.array([4]), level=np.zeros(shape), excess=1.0, n_pixels=20
    )

    assert holds.tolist() == [True]
    assert np.array_equal(footprint, core)


def test_too_few_or_disconnected_pixels_do_not_hold_a_source() -> None:
    shape = (40, 40)
    image = np.zeros(shape)
    labels = np.zeros(shape, dtype=int)
    small = _square(shape, 10, 10, 1)
    labels[small] = 1
    image[small] = 5.0
    checker = _square(shape, 28, 28, 6)
    labels[checker] = 2
    rows, columns = np.indices(shape)
    scattered = checker & (columns % 3 == 0) & (rows % 3 == 0)
    image[scattered] = 5.0

    holds, footprint = segments_above_level(
        image, labels, np.array([1, 2]), level=np.zeros(shape), excess=1.0, n_pixels=5
    )

    assert np.count_nonzero(scattered) >= 5
    assert holds.tolist() == [True, False]
    assert np.array_equal(footprint, small)


def test_pixels_outside_the_segment_do_not_count() -> None:
    shape = (30, 30)
    image = np.zeros(shape)
    labels = np.zeros(shape, dtype=int)
    labels[_square(shape, 10, 10, 1)] = 1
    image[_square(shape, 10, 10, 4)] = 5.0

    holds, footprint = segments_above_level(
        image, labels, np.array([1]), level=np.zeros(shape), excess=1.0, n_pixels=10
    )

    assert holds.tolist() == [False]
    assert not np.any(footprint)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"excess": 0.0}, "excess"),
        ({"excess": np.nan}, "excess"),
        ({"n_pixels": 0}, "n_pixels"),
        ({"tested": np.array([3])}, "not a segment"),
        ({"level": np.zeros((5, 5))}, "same shape"),
        ({"level": np.full((20, 20), np.inf)}, "finite"),
        ({"tested": np.array([[1]])}, "one-dimensional"),
    ],
)
def test_invalid_inputs_are_rejected(change, message) -> None:
    shape = (20, 20)
    labels = np.zeros(shape, dtype=int)
    labels[_square(shape, 5, 5, 2)] = 1
    arguments = {
        "tested": np.array([1]),
        "level": np.zeros(shape),
        "excess": 1.0,
        "n_pixels": 5,
    }
    arguments.update(change)

    with pytest.raises(ValueError, match=message):
        segments_above_level(
            np.zeros(shape),
            labels,
            arguments["tested"],
            level=arguments["level"],
            excess=arguments["excess"],
            n_pixels=arguments["n_pixels"],
        )


def test_the_excess_may_be_an_array_of_the_shape_of_the_image() -> None:
    shape = (40, 40)
    image = np.zeros(shape)
    labels = np.zeros(shape, dtype=int)
    segment = _square(shape, 20, 20, 3)
    labels[segment] = 1
    image[segment] = 2.0
    columns = np.indices(shape)[1]
    tested = np.array([1])
    calls = {"level": np.zeros(shape), "n_pixels": 20}

    flat = segments_above_level(image, labels, tested, excess=np.ones(shape), **calls)
    scalar = segments_above_level(image, labels, tested, excess=1.0, **calls)
    # Over the three left columns of the segment the excess exceeds the
    # pixels, and 28 of its 49 pixels remain above it.
    raised = np.where(columns < 20, 3.0, 1.0)
    part = segments_above_level(image, labels, tested, excess=raised, **calls)
    fewer = segments_above_level(
        image, labels, tested, level=np.zeros(shape), excess=raised, n_pixels=30
    )

    assert flat[0].tolist() == scalar[0].tolist() == [True]
    assert np.array_equal(flat[1], scalar[1])
    assert part[0].tolist() == [True]
    assert np.array_equal(part[1], segment & (columns >= 20))
    assert np.count_nonzero(part[1]) == 28
    assert fewer[0].tolist() == [False] and not np.any(fewer[1])


@pytest.mark.parametrize(
    "excess, message",
    [
        (np.ones((5, 5)), "shape"),
        (np.where(np.eye(20, dtype=bool), 0.0, 1.0), "every pixel"),
        (np.full((20, 20), np.nan), "every pixel"),
        (np.ones((20, 20), dtype=bool), "numeric"),
        (True, "finite and positive"),
        ("1.0", "finite and positive"),
        (-1.0, "finite and positive"),
    ],
)
def test_an_excess_that_is_not_positive_and_finite_is_refused(excess, message):
    shape = (20, 20)
    labels = np.zeros(shape, dtype=int)
    labels[_square(shape, 5, 5, 2)] = 1

    with pytest.raises(ValueError, match=message):
        segments_above_level(
            np.zeros(shape),
            labels,
            np.array([1]),
            level=np.zeros(shape),
            excess=excess,
            n_pixels=5,
        )


def test_the_test_agrees_with_the_rule_of_0_6(scene) -> None:
    detection = scene["detection"]
    labels = detection.labels
    target = labels == scene["label"]
    others = np.unique(labels[(labels > 0) & ~target])
    ellipse = ellipse_of_segment(scene["image"], target, x0=CENTRE[0], y0=CENTRE[1])
    level = light_level(
        detection.smoothed, ellipse, ((labels > 0) & ~target) | detection.excluded
    )

    holds, footprint = segments_above_level(
        detection.smoothed,
        labels,
        others,
        level=level,
        excess=detection.threshold,
        n_pixels=20,
    )
    expected = segments_above_level_06(
        detection.smoothed,
        labels,
        others,
        level=level,
        excess=detection.threshold,
        n_pixels=20,
    )

    assert holds.tolist() == expected.tolist()
    assert 0 < np.count_nonzero(holds) < others.size
    assert np.all(np.isin(labels[footprint], others[holds]))
    assert np.all(
        detection.smoothed[footprint] - level[footprint] > detection.threshold
    )


def test_on_the_sky_every_segment_holds_a_source(scene) -> None:
    detection = scene["detection"]
    labels = detection.labels
    every = np.unique(labels[labels > 0])

    holds, footprint = segments_above_level(
        detection.smoothed,
        labels,
        every,
        level=np.zeros(labels.shape),
        excess=detection.threshold,
        n_pixels=20,
    )

    assert np.all(holds)
    assert np.array_equal(footprint, labels > 0)


# --- The release -----------------------------------------------------------------------


def test_the_release_frees_the_galaxy_and_keeps_its_neighbours(scene) -> None:
    detection = scene["detection"]
    release = release_segments(
        detection, scene["label"], scene["image"], x0=CENTRE[0], y0=CENTRE[1]
    )
    neighbour = _label_at(detection, NEIGHBOUR)

    # The neighbour joins the detection of the galaxy through its envelope;
    # every other piece of that detection, and every peak of the noise lifted
    # on the wings, is released.
    assert neighbour in release.siblings
    assert release.released_siblings == tuple(
        number for number in release.siblings if number != neighbour
    )
    assert len(release.released) >= 5
    assert neighbour in release.kept
    assert all(_label_at(detection, position) in release.kept for position in FAR)
    assert release.footprint[int(round(NEIGHBOUR[1])), int(round(NEIGHBOUR[0]))]
    assert np.all(release.kept_segments(detection.labels)[release.footprint])
    assert set(release.kept).isdisjoint(release.released)
    assert sorted(release.kept + release.released) == sorted(
        int(number)
        for number in np.unique(detection.labels[detection.labels > 0])
        if number != scene["label"]
    )


def test_the_footprint_of_a_neighbour_on_the_envelope_is_smaller_than_its_segment(
    scene,
) -> None:
    detection = scene["detection"]
    release = release_segments(
        detection, scene["label"], scene["image"], x0=CENTRE[0], y0=CENTRE[1]
    )
    segment = detection.labels == _label_at(detection, NEIGHBOUR)

    assert np.count_nonzero(release.footprint & segment) < np.count_nonzero(segment)


def test_the_second_pass_measures_what_it_states(scene) -> None:
    detection = scene["detection"]
    labels = detection.labels
    image = scene["image"]
    target = labels == scene["label"]
    others = np.unique(labels[(labels > 0) & ~target])
    first = release_segments(
        detection, scene["label"], image, x0=CENTRE[0], y0=CENTRE[1], passes=1
    )
    second = release_segments(
        detection, scene["label"], image, x0=CENTRE[0], y0=CENTRE[1], passes=2
    )
    body = target | np.isin(labels, first.released_siblings)
    ellipse = ellipse_of_segment(image, body, x0=CENTRE[0], y0=CENTRE[1])
    masked = np.isin(labels, first.kept) | detection.excluded
    level = light_level(detection.smoothed, ellipse, masked)
    # The excess is the local excess of the level of the pass, no longer the
    # detection threshold.
    excess = local_excess(
        detection.smoothed,
        level,
        masked,
        ellipse,
        noise=detection.noise,
        n_sigma=detection.settings["n_sigma"],
    )
    holds, footprint = segments_above_level(
        detection.smoothed,
        labels,
        others,
        level=level,
        excess=excess.values,
        n_pixels=20,
    )

    assert first.ellipse == ellipse_of_segment(
        image, target, x0=CENTRE[0], y0=CENTRE[1]
    )
    assert second.first_released == first.released
    assert second.ellipse == ellipse
    assert second.kept == tuple(int(number) for number in others[holds])
    assert np.array_equal(second.footprint, footprint)
    assert second.excess_profile == excess.as_dict()
    assert second.changed == (second.released != first.released)
    assert not first.changed


def test_a_lone_target_releases_nothing_and_makes_no_pass() -> None:
    shape = (121, 121)
    image = _blob(shape, 60.2, 59.8, 50.0, 4.0)
    image = image + np.random.default_rng(2).normal(0.0, 1.0, shape)
    detection = detect(image)
    label = int(detection.labels[60, 60])

    release = release_segments(detection, label, image, x0=60.2, y0=59.8)
    record = json.loads(json.dumps(release.as_dict()))

    assert release.kept == () and release.released == ()
    assert not np.any(release.footprint)
    # A target without any other segment makes no pass, whatever passes asks.
    assert release.passes == 0 and record["passes"] == 0
    assert record["level"]["first_pass_leaves_out"].startswith(NO_PASS_MADE)
    assert record["level"]["second_pass_leaves_out"] is None
    assert not release.changed
    assert release.target_sources is not None
    assert record["target_sources"]["count"] == release.target_sources.count


def test_the_release_refuses_a_wrong_label_or_number_of_passes(scene) -> None:
    detection = scene["detection"]

    with pytest.raises(ValueError, match="1 or 2 passes"):
        release_segments(
            detection, scene["label"], scene["image"], x0=1.0, y0=1.0, passes=3
        )

    with pytest.raises(ValueError, match="not a segment"):
        release_segments(detection, 10_000, scene["image"], x0=1.0, y0=1.0)

    with pytest.raises(ValueError, match="shape"):
        release_segments(detection, scene["label"], np.zeros((5, 5)), x0=1.0, y0=1.0)


def test_the_record_of_a_release_is_json_serializable(scene) -> None:
    release = release_segments(
        scene["detection"], scene["label"], scene["image"], x0=CENTRE[0], y0=CENTRE[1]
    )
    record = json.loads(json.dumps(release.as_dict()))

    assert isinstance(release, Release)
    assert record["kept"] == len(release.kept)
    assert record["released_labels"] == list(release.released)
    assert record["passes"] == 2
    assert not release.footprint.flags.writeable


# --- The options of the release ------------------------------------------------------


@pytest.fixture(scope="module")
def disc():
    """A flat disc of 1.5 noise scales and 105 px, which the deblending splits.

    The target segment is a piece of 296 px of the noise of the disc, with an
    axis ratio of about 0.5; the other 108 pieces of its detection are its
    siblings.
    """
    shape = (601, 601)
    centre = (300.27, 299.87)
    rows, columns = np.indices(shape)
    image = np.where(np.hypot(columns - centre[0], rows - centre[1]) <= 105.0, 1.5, 0.0)
    image = image + np.random.default_rng(3).normal(0.0, 1.0, shape)
    detection = detect(image)
    selection = select_target_segment(
        detection.labels, centre, parents=detection.parents, flux=detection.smoothed
    )

    return {
        "image": image,
        "detection": detection,
        "label": selection.label,
        "centre": centre,
    }


def test_the_level_of_the_other_detections_holds_the_light_of_a_split_galaxy(
    disc,
) -> None:
    # Masking the other pieces of the disc leaves the annuli they cover empty,
    # and the level interpolated across them falls towards the sky; with the
    # pieces in its medians, the level is the light of the disc.
    detection = disc["detection"]
    labels = detection.labels
    target = labels == disc["label"]
    parent = detection.parents[target][0]
    x0, y0 = disc["centre"]
    ellipse = ellipse_of_segment(disc["image"], target, x0=x0, y0=y0)
    every = light_level(
        detection.smoothed, ellipse, ((labels > 0) & ~target) | detection.excluded
    )
    detections = light_level(
        detection.smoothed,
        ellipse,
        ((labels > 0) & (detection.parents != parent)) | detection.excluded,
    )

    for distance in (50.0, 80.0, 100.0):
        column = int(round(x0 + distance * math.cos(ellipse.theta)))
        row = int(round(y0 + distance * math.sin(ellipse.theta)))

        assert detections[row, column] == pytest.approx(1.5, abs=0.06)
        assert every[row, column] < 1.1

    first = release_segments(detection, disc["label"], disc["image"], x0=x0, y0=y0)
    other = release_segments(
        detection,
        disc["label"],
        disc["image"],
        x0=x0,
        y0=y0,
        passes=1,
        level_masks=OTHER_DETECTIONS,
    )

    assert len(first.siblings) >= 100
    assert len(first.released_siblings) <= 0.1 * len(first.siblings)
    assert len(other.released_siblings) >= 0.5 * len(other.siblings)
    assert other.level_masks == OTHER_DETECTIONS
    assert first.level_masks == EVERY_OTHER_SEGMENT
    assert other.as_dict()["level"]["first_pass_leaves_out"] == OTHER_DETECTIONS


def test_the_level_of_the_other_detections_keeps_a_neighbour_on_the_envelope(
    scene,
) -> None:
    # The neighbour on the envelope is a sibling of the target, so it enters
    # the medians of the level, which stay those of the galaxy: a median reads
    # through a compact source.
    detection = scene["detection"]
    release = release_segments(
        detection,
        scene["label"],
        scene["image"],
        x0=CENTRE[0],
        y0=CENTRE[1],
        passes=1,
        level_masks=OTHER_DETECTIONS,
    )
    neighbour = _label_at(detection, NEIGHBOUR)

    assert neighbour in release.siblings
    assert neighbour in release.kept
    assert all(_label_at(detection, position) in release.kept for position in FAR)
    assert len(release.released_siblings) == len(release.siblings) - 1


def _detection_of(smoothed, labels, threshold, plane=(0.0, 0.0, 0.0)) -> Detection:
    """Return a detection built from its parts, each segment its own detection."""
    segments = np.asarray(labels, dtype=np.int32)

    return Detection(
        labels=segments,
        parents=segments.copy(),
        smoothed=np.asarray(smoothed, dtype=float),
        plane=plane,
        noise=threshold / 3.0,
        threshold=threshold,
        excluded=np.zeros(segments.shape, dtype=bool),
        settings={"n_sigma": 3.0, "n_pixels": 20, "n_levels": 32, "contrast": 0.001},
    )


def _far_sky(radius_of, plane=(0.0, 0.0, 0.0)):
    """Return a function giving a flat far sky beyond the radius of an ellipse."""

    def far_sky(ellipse):
        return ReferenceSky(
            radius=radius_of(ellipse),
            plane=plane,
            error=0.0,
            scale=1.0,
            pixels=10_000,
            inner_minus_outer=0.0,
            inner_outer_error=1.0,
        )

    return far_sky


def test_beyond_the_sky_radius_the_level_is_the_plane_of_the_sky() -> None:
    shape = (61, 81)
    ellipse = Ellipse(x0=30.2, y0=29.9, q=0.8, theta=0.3)
    radius, _ = ellipse.coordinates(shape)
    data = np.where(radius < 12.0, 5.0, 1.0) + 0.01 * radius
    masked = np.zeros(shape, dtype=bool)
    plane = (0.5, 0.01, -0.02)

    level = light_level(data, ellipse, masked, sky=plane, sky_radius=25.0)

    rows, columns = np.indices(shape)
    beyond = radius >= 25.0
    expected = 0.5 + 0.01 * (columns - 30.2) - 0.02 * (rows - 29.9)

    np.testing.assert_allclose(level[beyond], expected[beyond])
    # Inside the radius the medians read only the pixels inside it; since the
    # level is interpolated in radius, the last of them holds up to the radius,
    # as it does when the pixels beyond are masked.
    np.testing.assert_array_equal(
        level[~beyond], light_level(data, ellipse, masked | beyond)[~beyond]
    )

    with pytest.raises(ValueError, match="needs its plane and its radius"):
        light_level(data, ellipse, masked, sky=plane)

    with pytest.raises(ValueError, match="finite plane"):
        light_level(data, ellipse, masked, sky=(0.0, math.nan, 0.0), sky_radius=5.0)

    with pytest.raises(ValueError, match="finite plane"):
        light_level(data, ellipse, masked, sky=plane, sky_radius=-1.0)


def test_beyond_the_last_complete_annulus_a_segment_meets_the_sky() -> None:
    # A source in the far corner of the image, on a bump of the large-scale
    # field of the sky. The annuli there are short arcs on the bump, whose
    # median lifts the level, and the source is released; against the plane
    # of the far sky it holds a source, as the detection found.
    shape = (201, 201)
    x0, y0 = 70.3, 69.8
    rows, columns = np.indices(shape)
    labels = np.zeros(shape, dtype=np.int32)
    labels[np.hypot(columns - x0, rows - y0) <= 15.0] = 1
    labels[180:186, 180:186] = 2
    smoothed = np.where((columns >= 150) & (rows >= 150), 1.0, 0.0)
    smoothed[labels == 1] = 10.0
    smoothed[labels == 2] = 1.9
    detection = _detection_of(smoothed, labels, threshold=1.2)
    radius_of = lambda ellipse: complete_radius(shape, ellipse)  # noqa: E731

    median = release_segments(detection, 1, smoothed, x0=x0, y0=y0, passes=1)
    sky = release_segments(
        detection,
        1,
        smoothed,
        x0=x0,
        y0=y0,
        passes=1,
        far_sky=_far_sky(radius_of),
    )

    assert median.released == (2,) and median.sky_radius is None
    assert sky.kept == (2,)
    assert sky.sky_radius == pytest.approx(radius_of(sky.ellipse))
    assert sky.sky_radius < 100.0
    assert sky.as_dict()["level"]["beyond_the_last_complete_annulus"] == (
        "the plane of the far sky"
    )


def test_the_plane_of_the_far_sky_enters_the_level_less_that_of_the_detection():
    shape = (41, 61)
    labels = np.zeros(shape, dtype=np.int32)
    labels[15:25, 25:35] = 1
    detection_plane = (2.0, 0.01, -0.03)
    detection = _detection_of(np.zeros(shape), labels, 1.0, plane=detection_plane)
    ellipse = Ellipse(x0=30.4, y0=19.6, q=0.8, theta=0.3)
    far_plane = (2.5, 0.02, 0.01)

    sky, radius = contaminants_module._sky_of(
        _far_sky(lambda _: 12.0, far_plane), ellipse, detection
    )

    rows, columns = np.indices(shape)
    expected = (
        far_plane[0]
        + far_plane[1] * (columns - ellipse.x0)
        + far_plane[2] * (rows - ellipse.y0)
        - plane_image(detection_plane, shape)
    )
    got = sky[0] + sky[1] * (columns - ellipse.x0) + sky[2] * (rows - ellipse.y0)

    np.testing.assert_allclose(got, expected, atol=1e-12)
    assert radius == 12.0

    with pytest.raises(TypeError, match="ReferenceSky"):
        contaminants_module._sky_of(lambda _: (0.0, 0.0, 0.0), ellipse, detection)

    with pytest.raises(ValueError, match="leaves out one of"):
        release_segments(
            detection, 1, np.zeros(shape), x0=30.4, y0=19.6, level_masks="none"
        )


# --- The record of the release -------------------------------------------------------


def _detection_with_parents(
    smoothed, labels, parents, threshold, excluded=None
) -> Detection:
    """Return a detection built from its parts, with its map before deblending."""
    segments = np.asarray(labels, dtype=np.int32)

    return Detection(
        labels=segments,
        parents=np.asarray(parents, dtype=np.int32),
        smoothed=np.asarray(smoothed, dtype=float),
        plane=(0.0, 0.0, 0.0),
        noise=threshold / 3.0,
        threshold=threshold,
        excluded=(
            np.zeros(segments.shape, dtype=bool)
            if excluded is None
            else np.asarray(excluded, dtype=bool)
        ),
        settings={"n_sigma": 3.0, "n_pixels": 20, "n_levels": 32, "contrast": 0.001},
    )


# The record also holds the profile of the local excess and the target sources.
RECORD_KEYS = {
    "target",
    "kept",
    "released",
    "released_labels",
    "siblings",
    "siblings_released",
    "footprint_pixels",
    "passes",
    "second_pass_changed",
    "ellipse",
    "excess",
    "n_pixels",
    "level",
    "excess_profile",
    "target_sources",
    "rule",
}
LEVEL_KEYS = {"first_pass_leaves_out", "beyond_the_last_complete_annulus", "sky_radius"}


@pytest.mark.parametrize(
    "options",
    [
        {"passes": 1},
        {"passes": 2},
    ],
)
def test_the_record_names_the_ellipses_the_kept_segments_and_the_level(
    scene, options
) -> None:
    release = release_segments(
        scene["detection"],
        scene["label"],
        scene["image"],
        x0=CENTRE[0],
        y0=CENTRE[1],
        level_masks=OTHER_DETECTIONS,
        **options,
    )
    record = release.as_dict()
    level = record["level"]
    passes = options.get("passes", 2)

    assert json.loads(json.dumps(record)) == record
    assert set(record) == RECORD_KEYS | {
        "first_ellipse",
        "first_pass_kept_labels",
    }
    assert set(level) == LEVEL_KEYS | {
        "second_pass_leaves_out",
        "second_pass_adds_labels",
    }
    assert record["ellipse"]["q"] == release.ellipse.q
    assert record["ellipse"]["theta"] == release.ellipse.theta
    assert record["first_ellipse"] == {
        "q": release.first_ellipse.q,
        "theta": release.first_ellipse.theta,
    }
    assert record["first_pass_kept_labels"] == list(release.first_kept)
    assert level["second_pass_adds_labels"] == list(release.second_level_adds)
    assert level["first_pass_leaves_out"] == OTHER_DETECTIONS
    assert record["ellipse"]["from"] == (
        "the target segment"
        if passes == 1
        else "the target segment and its released siblings"
    )
    assert level["second_pass_leaves_out"] == (
        None if passes == 1 else "the segments that the first pass kept"
    )


@pytest.mark.parametrize("sky", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        {"passes": 1},
        {"passes": 2},
        {"passes": 2, "level_masks": EVERY_OTHER_SEGMENT},
        {"passes": 2, "keep_first_ellipse": True},
    ],
)
def test_the_level_mask_and_the_sky_plane_rebuild_the_kept_segments(
    scene, options, sky
) -> None:
    detection = scene["detection"]
    labels = detection.labels
    shape = labels.shape
    far_sky = (
        _far_sky(lambda ellipse: complete_radius(shape, ellipse), (0.05, 2e-4, -1e-4))
        if sky
        else None
    )
    release = release_segments(
        detection,
        scene["label"],
        scene["image"],
        x0=CENTRE[0],
        y0=CENTRE[1],
        far_sky=far_sky,
        **{"level_masks": OTHER_DETECTIONS, **options},
    )
    others = np.unique(labels[(labels > 0) & (labels != scene["label"])])

    level = light_level(
        detection.smoothed,
        release.ellipse,
        release.level_mask,
        sky=release.sky_plane,
        sky_radius=release.sky_radius,
    )
    # The kept segments clear the local excess of that level, no longer the
    # detection threshold, which the excess takes only beyond the far sky.
    excess = local_excess(
        detection.smoothed,
        level,
        release.level_mask,
        release.ellipse,
        noise=detection.noise,
        n_sigma=detection.settings["n_sigma"],
        sky_radius=release.sky_radius,
    )
    holds, footprint = segments_above_level(
        detection.smoothed,
        labels,
        others,
        level=level,
        excess=excess.values,
        n_pixels=release.n_pixels,
    )

    assert excess.as_dict() == release.excess_profile
    assert release.excess == detection.threshold
    assert tuple(int(number) for number in others[holds]) == release.kept
    assert tuple(int(number) for number in others[~holds]) == release.released
    assert np.array_equal(footprint, release.footprint)
    assert (release.sky_plane is not None) == sky == (release.sky_radius is not None)
    assert not release.level_mask.flags.writeable
    assert np.all(release.level_mask[detection.excluded])
    assert 0 < len(release.kept) < len(others)


def test_the_target_segment_records_its_first_pass(scene) -> None:
    detection, image = scene["detection"], scene["image"]
    labels = detection.labels
    calls = {"x0": CENTRE[0], "y0": CENTRE[1]}
    first = release_segments(detection, scene["label"], image, passes=1, **calls)
    second = release_segments(detection, scene["label"], image, passes=2, **calls)
    other = release_segments(
        detection,
        scene["label"],
        image,
        passes=2,
        level_masks=OTHER_DETECTIONS,
        **calls,
    )

    assert first.first_ellipse is first.ellipse
    assert first.first_kept == first.kept
    assert second.first_ellipse == first.ellipse
    assert second.first_kept == first.kept
    assert second.kept_first_ellipse is False
    assert np.array_equal(
        second.level_mask, np.isin(labels, first.kept) | detection.excluded
    )
    # Every other segment was left out of the level of the first pass already;
    # with the other detections alone, the kept sibling joins the masks.
    assert second.second_level_adds == ()
    assert other.second_level_adds == tuple(
        number for number in other.first_kept if number in other.siblings
    )
    assert len(other.second_level_adds) == 1


# --- The second pass that keeps the first ellipse ------------------------------------

KEPT_OUT_SHAPE = (201, 201)
KEPT_OUT_CENTRE = (100.0, 99.5)
BRIGHT, FAINT, OTHER = 2, 3, 4


def _kept_out_scene(bright=True, faint=28.0):
    """Return a noise-free galaxy with a bright and a faint compact source.

    The galaxy is exponential, 15 at R_e = 20 px, with an axis ratio of 0.5
    and a position angle of 0.5 rad about KEPT_OUT_CENTRE; its detection holds
    the pixels within 60 px along its major axis. Two Gaussians of 1.5 px, cut
    at 5 px, lie in it 8 px from the centre along the major axis, on either
    side: with ``bright``, one of peak 2000, label BRIGHT, and one of peak
    ``faint``, label FAINT. Each is a segment of radius 5.5 px, a sibling of
    the target segment, label 1, which holds the rest of the detection. A
    Gaussian of 2 px and peak 100 far from the galaxy is another detection,
    label OTHER. The detection is built by hand, its smoothed image the scene
    itself, its excess 5 and its fewest connected pixels 20.
    """
    x0, y0 = KEPT_OUT_CENTRE
    radius, _ = Ellipse(x0=x0, y0=y0, q=0.5, theta=0.5).coordinates(KEPT_OUT_SHAPE)
    image = 15.0 * np.exp(-gammaincinv(2.0, 0.5) * (radius / 20.0 - 1.0))
    rows, columns = np.indices(KEPT_OUT_SHAPE)
    labels = np.where(radius <= 60.0, 1, 0).astype(np.int32)
    parents = labels.copy()
    sources = [(FAINT, -8.0, faint)]

    if bright:
        sources.append((BRIGHT, 8.0, 2000.0))

    for number, along, peak in sources:
        distance = np.hypot(
            columns - (x0 + along * math.cos(0.5)), rows - (y0 + along * math.sin(0.5))
        )
        image = image + np.where(
            distance <= 5.0, peak * np.exp(-0.5 * (distance / 1.5) ** 2), 0.0
        )
        labels[distance <= 5.5] = number

    distance = np.hypot(columns - 30.0, rows - 170.0)
    image = image + np.where(
        distance <= 6.0, 100.0 * np.exp(-0.5 * (distance / 2.0) ** 2), 0.0
    )
    labels[distance <= 6.5] = OTHER
    parents[distance <= 6.5] = 2

    return {
        "image": image,
        "detection": _detection_with_parents(image, labels, parents, 5.0),
    }


def test_without_the_bright_sibling_in_its_level_the_second_pass_keeps_a_faint_source():
    # Each compact source covers up to about a third of the short annuli it
    # crosses, the same annuli for both. The bright one, a sibling that the
    # first pass keeps, enters the medians of that pass and lifts the level
    # about the faint one; it also enters the robust scale of the local
    # excess, which rises with it (both rules changed these counts). The faint
    # one keeps 4 connected pixels above them and is released. The second pass
    # keeps the first ellipse and leaves the kept segments out of its level and
    # of its scale: there the faint one keeps 25, and it is kept.
    scene = _kept_out_scene()
    detection, image = scene["detection"], scene["image"]
    labels = detection.labels
    n_pixels = detection.settings["n_pixels"]
    x0, y0 = KEPT_OUT_CENTRE
    calls = {"x0": x0, "y0": y0, "level_masks": OTHER_DETECTIONS}
    one = release_segments(detection, 1, image, passes=1, **calls)
    two = release_segments(
        detection, 1, image, passes=2, keep_first_ellipse=True, **calls
    )
    alone = _kept_out_scene(bright=False)
    unlifted = release_segments(
        alone["detection"], 1, alone["image"], passes=1, **calls
    )

    assert one.siblings == (BRIGHT, FAINT)
    assert (one.kept, one.released) == ((BRIGHT, OTHER), (FAINT,))
    assert (two.kept, two.released) == ((BRIGHT, FAINT, OTHER), ())
    # Without the bright source, the first pass keeps the faint one.
    assert unlifted.kept == (FAINT, OTHER)
    assert (two.first_kept, two.first_released) == (one.kept, one.released)
    assert two.changed
    assert two.ellipse is two.first_ellipse
    assert two.ellipse == one.ellipse
    assert two.ellipse == ellipse_of_segment(image, labels == 1, x0=x0, y0=y0)
    assert two.second_level_adds == (BRIGHT,)

    # The level of the second pass, computed here: the median of the smoothed
    # image over each annulus without the other detection, which the first
    # pass left out, and the segments that the first pass kept, placed at the
    # middle of the annulus and interpolated in radius (the interpolated level
    # replaced the median of the pixel's own annulus).
    left_out = np.isin(labels, (BRIGHT, OTHER))
    radius, _ = two.ellipse.coordinates(labels.shape)
    annulus = np.floor(radius).astype(int)
    held = np.unique(annulus[~left_out])
    medians = [
        np.median(detection.smoothed[(annulus == number) & ~left_out])
        for number in held
    ]
    level = np.interp(radius, held + 0.5, medians)
    excess = local_excess(
        detection.smoothed,
        level,
        left_out,
        two.ellipse,
        noise=detection.noise,
        n_sigma=detection.settings["n_sigma"],
    ).values
    faint = labels == FAINT
    above = faint & (detection.smoothed - level > excess)

    assert np.array_equal(two.level_mask, left_out)
    np.testing.assert_array_equal(
        light_level(detection.smoothed, two.ellipse, two.level_mask), level
    )
    assert np.count_nonzero(above) == 25 >= n_pixels
    assert np.array_equal(two.footprint & faint, above)

    # The bright sibling lifts the level of the first pass about the faint
    # source and the scale of its excess, above which too few of its pixels
    # remain.
    lifted = light_level(detection.smoothed, one.ellipse, one.level_mask)
    raised = local_excess(
        detection.smoothed,
        lifted,
        one.level_mask,
        one.ellipse,
        noise=detection.noise,
        n_sigma=detection.settings["n_sigma"],
    ).values

    assert np.all(lifted[faint] >= level[faint])
    assert np.any(lifted[faint] > level[faint])
    assert np.all(raised[faint] >= excess[faint])
    assert np.count_nonzero(faint & (detection.smoothed - lifted > raised)) == 4
    assert 4 < n_pixels
    assert not np.any(one.footprint & faint)


@pytest.fixture(scope="module")
def isolated():
    """The galaxy of ``scene`` without its neighbour on the envelope.

    The first pass, with the level without the other detections, keeps the
    two sources far from the galaxy and no segment of its own detection.
    """
    shape = (SIDE, SIDE)
    radius, _ = Ellipse(x0=CENTRE[0], y0=CENTRE[1], q=0.67, theta=0.5).coordinates(
        shape
    )
    image = 15.0 * np.exp(-gammaincinv(8.0, 0.5) * ((radius / 40.0) ** 0.25 - 1.0))

    for x, y in FAR:
        image = image + _blob(shape, x, y, 100.0, 2.0)

    image = image + np.random.default_rng(5).normal(0.0, 1.0, shape)
    detection = detect(image)
    selection = select_target_segment(
        detection.labels, CENTRE, parents=detection.parents, flux=detection.smoothed
    )

    return {"image": image, "detection": detection, "label": selection.label}


@pytest.mark.parametrize("sky", [False, True])
@pytest.mark.parametrize(
    ("case", "level_masks"),
    [("isolated", OTHER_DETECTIONS), ("scene", EVERY_OTHER_SEGMENT)],
)
def test_the_kept_out_second_pass_repeats_a_first_pass_that_keeps_no_sibling(
    request, case, level_masks, sky
) -> None:
    # The first pass keeps only other detections, which its level left out,
    # or, with every other segment left out of its level, any segment: the
    # level of the second pass leaves out the same pixels about the same
    # ellipse, with the same far sky, measured once, and the second pass
    # repeats the first exactly.
    data = request.getfixturevalue(case)
    detection = data["detection"]
    shape = detection.labels.shape
    plane = _far_sky(
        lambda ellipse: complete_radius(shape, ellipse), (0.05, 2e-4, -1e-4)
    )
    measured = []

    def far_sky(ellipse):
        measured.append(ellipse)

        return plane(ellipse)

    calls = {
        "x0": CENTRE[0],
        "y0": CENTRE[1],
        "level_masks": level_masks,
        "far_sky": far_sky if sky else None,
    }
    one = release_segments(detection, data["label"], data["image"], passes=1, **calls)
    two = release_segments(
        detection,
        data["label"],
        data["image"],
        passes=2,
        keep_first_ellipse=True,
        **calls,
    )
    kept_siblings = set(one.kept) & set(one.siblings)

    if level_masks == OTHER_DETECTIONS:
        assert one.siblings and not kept_siblings
        assert one.kept
    else:
        # The neighbour on the envelope, a sibling, is kept.
        assert kept_siblings

    for name in (
        "kept",
        "released",
        "first_released",
        "siblings",
        "ellipse",
        "first_ellipse",
        "sky_radius",
        "sky_plane",
    ):
        assert getattr(two, name) == getattr(one, name), name

    assert two.ellipse is two.first_ellipse
    assert np.array_equal(two.footprint, one.footprint)
    assert np.array_equal(two.level_mask, one.level_mask)
    assert two.second_level_adds == () and not two.changed
    assert measured == ([one.ellipse, one.ellipse] if sky else [])

    # Its record differs only where it states the second pass.
    first, second = one.as_dict(), two.as_dict()

    assert (first.pop("passes"), second.pop("passes")) == (1, 2)
    assert first["ellipse"].pop("from") == "the target segment"
    assert second["ellipse"].pop("from") == "the target segment, kept in both passes"
    assert first["level"].pop("second_pass_leaves_out") is None
    assert second["level"].pop("second_pass_leaves_out") == FIRST_PASS_MASKS_AND_KEPT
    assert second == first


def test_the_record_says_which_second_pass_was_made(scene) -> None:
    detection, image = scene["detection"], scene["image"]
    labels = detection.labels
    calls = {
        "x0": CENTRE[0],
        "y0": CENTRE[1],
        "passes": 2,
        "level_masks": OTHER_DETECTIONS,
    }
    measured = release_segments(detection, scene["label"], image, **calls)
    kept = release_segments(
        detection, scene["label"], image, keep_first_ellipse=True, **calls
    )
    parent = detection.parents[labels == scene["label"]][0]
    first_masks = ((labels > 0) & (detection.parents != parent)) | detection.excluded

    for release in (measured, kept):
        record = release.as_dict()

        assert json.loads(json.dumps(record)) == record
        assert set(record) == RECORD_KEYS | {
            "first_ellipse",
            "first_pass_kept_labels",
        }
        assert set(record["level"]) == LEVEL_KEYS | {
            "second_pass_leaves_out",
            "second_pass_adds_labels",
        }
        assert record["passes"] == 2

    # The second ellipse of the target segment is measured again with its
    # released siblings, unless the first is kept.
    assert kept.first_kept == measured.first_kept
    assert kept.ellipse is kept.first_ellipse
    assert measured.ellipse != measured.first_ellipse
    assert np.array_equal(
        kept.level_mask, first_masks | np.isin(labels, kept.first_kept)
    )
    assert kept.kept_first_ellipse is True
    assert measured.kept_first_ellipse is False

    record, other = kept.as_dict(), measured.as_dict()
    kept_siblings = [number for number in kept.first_kept if number in kept.siblings]

    assert record["ellipse"]["from"] == "the target segment, kept in both passes"
    assert other["ellipse"]["from"] == "the target segment and its released siblings"
    assert record["level"]["second_pass_leaves_out"] == FIRST_PASS_MASKS_AND_KEPT
    assert other["level"]["second_pass_leaves_out"] == (
        "the segments that the first pass kept"
    )
    assert record["level"]["second_pass_adds_labels"] == kept_siblings
    assert len(kept_siblings) == 1


def test_a_lone_target_with_the_first_ellipse_kept_makes_no_pass() -> None:
    shape = (121, 121)
    image = _blob(shape, 60.2, 59.8, 50.0, 4.0)
    image = image + np.random.default_rng(2).normal(0.0, 1.0, shape)
    detection = detect(image)
    label = int(detection.labels[60, 60])

    release = release_segments(
        detection, label, image, x0=60.2, y0=59.8, keep_first_ellipse=True
    )
    record = release.as_dict()

    assert release.kept == () and release.released == ()
    assert release.first_ellipse is release.ellipse
    # A target without any other segment makes no pass: it records 0 passes,
    # no second pass, and the excluded pixels as the mask of the level of its
    # target sources.
    assert release.passes == 0
    assert np.array_equal(release.level_mask, detection.excluded)
    assert not release.level_mask.flags.writeable
    assert release.sky_plane is None and release.sky_radius is None
    assert release.kept_first_ellipse is False
    assert record["level"]["first_pass_leaves_out"].startswith(NO_PASS_MADE)
    assert record["level"]["second_pass_leaves_out"] is None
    assert json.loads(json.dumps(record)) == record


@pytest.mark.parametrize(
    "options, message",
    [
        ({"passes": 1}, "so it needs 2 passes"),
        ({"keep_first_ellipse": 1}, "keep_first_ellipse must be True or False"),
        ({"keep_first_ellipse": "yes"}, "keep_first_ellipse must be True or False"),
    ],
)
def test_the_first_ellipse_is_kept_only_where_the_release_can_keep_it(
    scene, options, message
) -> None:
    with pytest.raises(ValueError, match=message):
        release_segments(
            scene["detection"],
            scene["label"],
            scene["image"],
            x0=CENTRE[0],
            y0=CENTRE[1],
            **{"keep_first_ellipse": True, **options},
        )


@pytest.mark.parametrize("options", [{"passes": 1}, {"passes": 2}])
def test_the_first_ellipse_kept_off_changes_nothing(scene, options) -> None:
    detection, image = scene["detection"], scene["image"]
    calls = {
        "x0": CENTRE[0],
        "y0": CENTRE[1],
        "level_masks": OTHER_DETECTIONS,
        **options,
    }
    plain = release_segments(detection, scene["label"], image, **calls)
    explicit = release_segments(
        detection, scene["label"], image, keep_first_ellipse=False, **calls
    )

    for name in (
        "kept",
        "released",
        "first_released",
        "ellipse",
        "first_ellipse",
        "first_kept",
        "sky_radius",
        "sky_plane",
        "second_level_adds",
        "kept_first_ellipse",
    ):
        assert getattr(explicit, name) == getattr(plain, name), name

    assert plain.kept_first_ellipse is False
    assert np.array_equal(explicit.footprint, plain.footprint)
    assert np.array_equal(explicit.level_mask, plain.level_mask)
    assert explicit.as_dict() == plain.as_dict()


# --- The target sources ---------------------------------------------------------------

FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))
PSF_FWHM = 2.5
PSF_SIGMA = PSF_FWHM / FWHM_PER_SIGMA
GAIN = 100.0
SMOOTHED_SKY = 1.0 / (4.0 * math.sqrt(math.pi))
"""The scale of white noise of unit scale smoothed by the kernel of the
detection, 1 / (2 sqrt(pi) SMOOTHING_SIGMA)."""

BODY_SIDE = 601
BODY_CENTRE = (300.0, 300.0)


def _peak_for_snr(snr):
    """Return the value of a pixel of S/N ``snr`` for the variance 1 + m / GAIN."""
    k = snr**2 / GAIN

    return 0.5 * (k + math.sqrt(k**2 + 4.0 * snr**2))


def _sersic(shape, x0, y0, n, r_e, q, theta, over=3):
    """Return a Sérsic profile of unit flux, averaged over 3 x 3 points a pixel."""
    rows, columns = np.indices((shape[0] * over, shape[1] * over), dtype=float)
    x = (columns + 0.5) / over - 0.5 - x0
    y = (rows + 0.5) / over - 0.5 - y0
    along = x * math.cos(theta) + y * math.sin(theta)
    across = (-x * math.sin(theta) + y * math.cos(theta)) / q
    b = gammaincinv(2.0 * n, 0.5)
    light = np.exp(-b * ((np.hypot(along, across) / r_e) ** (1.0 / n) - 1.0))
    light = light.reshape(shape[0], over, shape[1], over).mean(axis=(1, 3))

    return light / light.sum()


def _body(kind, shape=(BODY_SIDE, BODY_SIDE)):
    """Return a synthetic body about BODY_CENTRE, convolved with the PSF.

    The n = 4 body has R_e = 40 px, q = 0.8 and a position angle of 0.3 rad;
    the S0 a bulge of n = 4, R_e = 8 px and q = 0.9 and a disc of n = 1,
    R_e = 45 px and q = 0.3, B/T = 0.4, both at 0.5 rad. The PSF is a Gaussian
    of FWHM 2.5 px; the peak pixel has an S/N of 500 with a sky scale of 1 and
    a gain of 100.
    """
    x0, y0 = BODY_CENTRE

    if kind == "n4":
        light = _sersic(shape, x0, y0, 4.0, 40.0, 0.8, 0.3)
    else:
        light = 0.4 * _sersic(shape, x0, y0, 4.0, 8.0, 0.9, 0.5) + 0.6 * _sersic(
            shape, x0, y0, 1.0, 45.0, 0.3, 0.5
        )

    model = ndimage.gaussian_filter(light, PSF_SIGMA)

    return model * (_peak_for_snr(500.0) / model.max())


def _scaled_to_snr(source, model, x, y, snr):
    """Return a source scaled to a peak S/N in the smoothed image at (x, y): its
    smoothed peak over the local smoothed noise of the body."""
    row, column = int(round(y)), int(round(x))
    local = SMOOTHED_SKY * math.sqrt(
        1.0 + ndimage.gaussian_filter(model, SMOOTHING_SIGMA)[row, column] / GAIN
    )

    smoothed = ndimage.gaussian_filter(source, SMOOTHING_SIGMA)

    return source * snr * local / smoothed[row, column]


def _point(shape, x, y):
    """Return a point source of unit peak convolved with the PSF."""
    rows, columns = np.indices(shape, dtype=float)

    return np.exp(-((columns - x) ** 2 + (rows - y) ** 2) / (2.0 * PSF_SIGMA**2))


def _at(distance, angle):
    """Return the position at a distance and an angle from BODY_CENTRE."""
    return (
        BODY_CENTRE[0] + distance * math.cos(angle),
        BODY_CENTRE[1] + distance * math.sin(angle),
    )


def _stage_release(image, *, contrast=0.001, seed):
    """Return the detection and the release of a noisy image, as the stage
    makes them: the level of the first pass without the other detections, the
    second pass with the first ellipse kept, the far sky of the cutout stage
    and the FWHM of the PSF from the header."""
    shape = image.shape
    noisy = image + np.sqrt(1.0 + image / GAIN) * np.random.default_rng(
        seed
    ).standard_normal(shape)
    detection = detect(noisy, contrast=contrast)
    target_label = select_target_segment(
        detection.labels,
        BODY_CENTRE,
        parents=detection.parents,
        flux=detection.smoothed,
    ).label
    masked = grown(detection.labels > 0, 20.0) | detection.excluded

    def far_sky(ellipse):
        return reference_sky(
            noisy,
            masked,
            ellipse,
            radius=complete_radius(shape, ellipse),
            half_share=SECTOR_HALF_SHARE,
        )

    release = release_segments(
        detection,
        target_label,
        noisy,
        x0=BODY_CENTRE[0],
        y0=BODY_CENTRE[1],
        passes=2,
        level_masks=OTHER_DETECTIONS,
        far_sky=far_sky,
        keep_first_ellipse=True,
        psf_fwhm=PSF_FWHM,
    )

    return detection, target_label, release


def _group_at(target_sources, position):
    """Return the group whose largest excess lies within 3 px of a position."""
    near = [
        group
        for group in target_sources.groups
        if math.hypot(group["x"] - position[0], group["y"] - position[1]) <= 3.0
    ]

    assert len(near) == 1, near

    return near[0]


def _point_areas(target_sources, group):
    """Return the area of a group in areas of a point source of its peak."""
    sigma = target_sources.w_d / FWHM_PER_SIGMA

    return group["area"] / (
        2.0 * math.pi * sigma**2 * math.log(group["peak_over_excess"])
    )


@pytest.mark.parametrize(
    "options",
    [{}, {"level_masks": OTHER_DETECTIONS, "keep_first_ellipse": True, "sky": True}],
)
def test_without_target_sources_the_release_is_the_same(scene, options) -> None:
    detection = scene["detection"]
    shape = detection.labels.shape
    calls = {"x0": CENTRE[0], "y0": CENTRE[1], **options}

    if calls.pop("sky", False):
        calls["far_sky"] = _far_sky(
            lambda ellipse: complete_radius(shape, ellipse), (0.05, 2e-4, -1e-4)
        )

    on = release_segments(detection, scene["label"], scene["image"], **calls)
    off = release_segments(
        detection, scene["label"], scene["image"], target_sources=False, **calls
    )

    for name in (
        "kept",
        "released",
        "first_released",
        "first_kept",
        "ellipse",
        "sky_radius",
        "sky_plane",
        "excess",
        "excess_profile",
    ):
        assert getattr(off, name) == getattr(on, name), name

    assert np.array_equal(off.footprint, on.footprint)
    assert np.array_equal(off.level_mask, on.level_mask)
    assert off.target_sources is None
    assert isinstance(on.target_sources, TargetSources)

    record_on, record_off = on.as_dict(), off.as_dict()

    assert record_off.pop("target_sources") is None
    assert record_on.pop("target_sources") == on.target_sources.as_dict()
    assert record_on == record_off


def _point_detection(hole=False):
    """Return a noise-free point source at the pixel centre (32, 32) of a
    65 x 65 image, convolved with a Gaussian PSF of FWHM 2.5 px sampled at
    the pixel centres and smoothed as the detection smooths, and a detection
    built from its parts whose only segment, the target, is where the smoothed
    image exceeds 0.1 per cent of its peak; with ``hole``, less the 3 x 3
    pixels about the centre."""
    smoothed = ndimage.gaussian_filter(_point((65, 65), 32.0, 32.0), SMOOTHING_SIGMA)
    labels = (smoothed > 1e-3 * smoothed.max()).astype(np.int32)

    if hole:
        labels[31:34, 31:34] = 0

    return _detection_of(smoothed, labels, threshold=3e-3), smoothed


def test_the_widths_of_a_point_source_set_the_inner_radius() -> None:
    detection, smoothed = _point_detection()
    width = math.hypot(PSF_FWHM, FWHM_PER_SIGMA * SMOOTHING_SIGMA)
    calls = {"x0": 32.0, "y0": 32.0}

    header = release_segments(
        detection, 1, smoothed, psf_fwhm=PSF_FWHM, **calls
    ).target_sources
    image = release_segments(detection, 1, smoothed, **calls).target_sources

    assert width == pytest.approx(5.33, abs=0.005)
    # The half-maximum width of the smoothed peak is a point source's width
    # within 5 per cent.
    assert abs(header.w_image / width - 1.0) <= 0.05
    assert image.w_image == header.w_image
    assert header.w_header == pytest.approx(width, rel=1e-12)
    assert header.r_in == pytest.approx(3.0 * max(width, header.w_image), rel=1e-12)
    assert header.r_in_source == (
        WIDTH_FROM_HEADER if width >= header.w_image else WIDTH_FROM_IMAGE
    )
    assert (header.w_d, header.w_d_source) == (header.w_header, WIDTH_FROM_HEADER)
    # Without a usable FWHM the image sets r_in, and the smoothing alone the
    # width of a compact group.
    assert image.w_header is None
    assert image.r_in == pytest.approx(3.0 * image.w_image, rel=1e-12)
    assert image.r_in_source == WIDTH_FROM_IMAGE
    assert image.w_d == pytest.approx(FWHM_PER_SIGMA * SMOOTHING_SIGMA, rel=1e-12)
    assert image.w_d == pytest.approx(4.71, abs=0.005)
    assert image.w_d_source == WIDTH_FROM_SMOOTHING
    assert R_IN_WIDTHS == 3.0
    # The mask of a target source grows by two such widths: 2 x 5.33 px with
    # the header's FWHM of 2.5 px, 2 x 4.71 = 9.42 px with the smoothing alone.
    assert TARGET_SOURCE_GROWTH_WIDTHS == 2.0
    assert header.growth == pytest.approx(2.0 * width, rel=1e-12)
    assert image.growth == pytest.approx(9.42, abs=0.005)
    assert header.as_dict()["growth"] == header.growth
    assert image.as_dict()["growth_widths"] == TARGET_SOURCE_GROWTH_WIDTHS


def test_off_the_target_segment_the_width_is_read_at_its_nearest_pixel() -> None:
    # The target position lies in a hole of the target segment; its nearest
    # pixels lie 2 px away, and the first of them by row is (32, 30).
    detection, smoothed = _point_detection(hole=True)
    whole, _ = _point_detection()

    found = release_segments(detection, 1, smoothed, x0=32.0, y0=32.0).target_sources
    centred = release_segments(whole, 1, smoothed, x0=32.0, y0=32.0).target_sources
    half = smoothed > 0.5 * smoothed[30, 32]
    regions, _ = ndimage.label(half, structure=np.ones((3, 3), dtype=bool))
    area = np.count_nonzero(regions == regions[30, 32])

    assert found.w_image == pytest.approx(2.0 * math.sqrt(area / math.pi), rel=1e-12)
    # Half the value at a pixel below the peak takes a wider region.
    assert found.w_image > centred.w_image


N4_SEED = 31
"""The seed of the noise of the n = 4 body with sources."""


@pytest.fixture(scope="module")
def n4_sources():
    """The n = 4 body with three sources, each at a peak S/N of 20 in the
    smoothed image: a point source and an exponential of R_e = 3 px, 70 px
    from the centre, and a point source 15 px from it, inside r_in. Each holds
    less than 0.1 per cent of the flux of the body, the deblending contrast of
    the stage; the deblending weighs the light of the whole basin about a
    peak, not that of the source alone, so the test checks that each stays in
    the target segment."""
    model = _body("n4")
    shape = model.shape
    positions = {"point": _at(70.0, 1.0), "exponential": _at(70.0, 3.0)}
    positions["inside"] = _at(15.0, 2.0)
    exponential = ndimage.gaussian_filter(
        _sersic(shape, *positions["exponential"], 1.0, 3.0, 1.0, 0.0), PSF_SIGMA
    )
    sources = {
        "point": _point(shape, *positions["point"]),
        "exponential": exponential,
        "inside": _point(shape, *positions["inside"]),
    }
    image = model.copy()

    for name, source in sources.items():
        added = _scaled_to_snr(source, model, *positions[name], 20.0)
        assert added.sum() < 1e-3 * model.sum()
        image = image + added

    detection, label, release = _stage_release(image, seed=N4_SEED)

    return {
        "model": model,
        "image": image,
        "detection": detection,
        "label": label,
        "release": release,
        "positions": positions,
    }


def test_a_point_source_and_a_small_exponential_on_the_body_are_target_sources(
    n4_sources,
) -> None:
    found = n4_sources["release"].target_sources
    detection = n4_sources["detection"]

    for name in ("point", "exponential", "inside"):
        x, y = n4_sources["positions"][name]

        assert detection.labels[int(round(y)), int(round(x))] == n4_sources["label"]

    for name in ("point", "exponential"):
        group = _group_at(found, n4_sources["positions"][name])

        assert group["taken"] and group["reason"] is None, group
        assert group["radius"] >= found.r_in

    # A group whose largest excess lies inside r_in is recorded, not taken.
    inside = _group_at(found, n4_sources["positions"]["inside"])

    assert not inside["taken"] and inside["reason"] == INSIDE_R_IN
    assert inside["radius"] < found.r_in
    assert not found.pixels[inside["y"], inside["x"]]
    assert found.count == sum(group["taken"] for group in found.groups)
    assert found.w_d_source == WIDTH_FROM_HEADER


def test_the_disc_structure_of_an_s0_is_recorded_and_not_taken() -> None:
    # The level of one ellipse leaves the light of the thin disc of the S0
    # along its major axis: groups of five or more areas of a point source of
    # their peak, which barely clear the excess.
    _, _, release = _stage_release(_body("S0"), seed=41)
    found = release.target_sources
    structure = [
        group
        for group in found.groups
        if _point_areas(found, group) >= 5.0 and group["peak_over_excess"] < 3.0
    ]

    assert structure
    assert not any(group["taken"] for group in structure)


def test_a_bright_star_is_a_target_source_whatever_its_area() -> None:
    # A star at a peak S/N of 12 with four spikes of 18 px whose ridge, 10 px
    # from its core, is at an S/N of 8. Its group exceeds four areas of a
    # point source of its peak, so it is not compact, but its peak exceeds
    # three times the local excess. The deblending is off (a contrast of 1),
    # so that the star stays in the target segment: with the contrast of the
    # stage, the light of its basin splits it off into a segment of its own.
    model = _body("n4")
    shape = model.shape
    x, y = _at(110.0, 5.0)
    row, column = int(round(y)), int(round(x))
    spikes = np.zeros(shape)
    spikes[row, column - 18 : column + 19] = 1.0
    spikes[row - 18 : row + 19, column] = 1.0
    spikes = ndimage.gaussian_filter(spikes, PSF_SIGMA)
    local = SMOOTHED_SKY * math.sqrt(
        1.0 + ndimage.gaussian_filter(model, SMOOTHING_SIGMA)[row, column] / GAIN
    )
    spikes *= 8.0 * local / ndimage.gaussian_filter(spikes, SMOOTHING_SIGMA)[
        row, column + 10
    ]
    star = _scaled_to_snr(_point(shape, x, y), model, x, y, 12.0) + spikes

    detection, label, release = _stage_release(model + star, contrast=1.0, seed=51)
    found = release.target_sources
    group = _group_at(found, (x, y))

    assert detection.labels[row, column] == label
    assert group["peak_over_excess"] >= BRIGHT_EXCESS_FACTOR == 3.0
    assert _point_areas(found, group) > COMPACT_AREA_FACTOR == 4.0
    assert group["taken"] and group["reason"] is None


def test_a_group_rising_inward_at_the_edge_of_the_inner_radius_is_not_taken() -> None:
    # A ridge of light rises inward across r_in, set by a header FWHM of 4 px;
    # inside r_in it lies in another segment, a piece split off by the
    # deblending. The group of the target segment ends at r_in, and its
    # largest excess there is not a local maximum: it continues the light
    # inside r_in.
    shape = (201, 201)
    x0 = y0 = 100.0
    rows, columns = np.indices(shape, dtype=float)
    distance = np.hypot(columns - x0, rows - y0)
    r_in = 3.0 * math.hypot(4.0, FWHM_PER_SIGMA * SMOOTHING_SIGMA)
    ridge = 3.0 * np.exp(
        -0.5 * (((columns - x0 - 13.0) / 6.0) ** 2 + ((rows - y0) / 2.0) ** 2)
    )
    smoothed = (
        100.0 * np.exp(-0.5 * (distance / 2.0) ** 2)
        + 5.0 * np.exp(-distance / 15.0)
        + ridge
    )
    labels = np.where(distance <= 60.0, 1, 0).astype(np.int32)
    labels[(distance < r_in) & (columns >= x0 + 6.0) & (np.abs(rows - y0) <= 5.0)] = 2
    detection = _detection_of(smoothed, labels, threshold=0.15)

    found = release_segments(
        detection, 1, smoothed, x0=x0, y0=y0, psf_fwhm=4.0
    ).target_sources
    edge = [group for group in found.groups if group["x"] > x0 + 15.0]

    assert found.r_in == pytest.approx(r_in, rel=1e-12)
    assert len(edge) == 1
    assert edge[0]["radius"] >= r_in and edge[0]["radius"] < r_in + 1.5
    assert not edge[0]["taken"] and edge[0]["reason"] == NOT_A_LOCAL_MAXIMUM


def test_a_faint_broad_group_beyond_the_inner_radius_is_not_taken() -> None:
    # A broad faint patch, a Gaussian of 6 px whose peak is about twice the
    # excess, 40 px from the centre of a noise-free galaxy with a neighbour
    # far from both: its group lies beyond r_in and peaks at a local maximum,
    # but it holds more than four areas of a point source of its peak, and
    # its peak is below three times the excess, so it is neither compact nor
    # bright, as the light of a disc that the level of one ellipse leaves.
    shape = (201, 201)
    x0 = y0 = 100.0
    rows, columns = np.indices(shape, dtype=float)
    distance = np.hypot(columns - x0, rows - y0)
    neighbour = np.hypot(columns - 180.0, rows - 180.0)
    patch = 0.3 * np.exp(-0.5 * np.hypot(columns - x0 - 40.0, rows - y0) ** 2 / 6.0**2)
    smoothed = (
        100.0 * np.exp(-0.5 * (distance / 2.0) ** 2)
        + 5.0 * np.exp(-distance / 15.0)
        + 2.0 * np.exp(-0.5 * (neighbour / 2.0) ** 2)
        + patch
    )
    labels = np.where(distance <= 90.0, 1, 0).astype(np.int32)
    labels[neighbour <= 6.0] = 2
    detection = _detection_of(smoothed, labels, threshold=0.15)

    release = release_segments(detection, 1, smoothed, x0=x0, y0=y0)
    found = release.target_sources
    group = _group_at(found, (x0 + 40.0, y0))

    assert release.passes == 2 and release.kept == (2,)
    assert group["radius"] >= found.r_in
    assert group["peak_over_excess"] < BRIGHT_EXCESS_FACTOR
    assert _point_areas(found, group) > COMPACT_AREA_FACTOR
    assert not group["taken"] and group["reason"] == NOT_COMPACT_NOR_BRIGHT
    assert found.count == 0 and not np.any(found.pixels)


def test_a_target_source_across_the_inner_radius_is_masked_whole_and_its_growth_stops(
    n4_sources,
) -> None:
    # A point source at a peak S/N of 40, 2 px beyond r_in, on the n = 4 body
    # with the noise of the body with sources; its group reaches inside
    # r_in, and so would its growth of 20 px: the group is masked whole, its
    # growth only beyond r_in.
    model = n4_sources["model"]
    r_in = n4_sources["release"].target_sources.r_in
    x, y = _at(r_in + 2.0, 0.7)
    image = model + _scaled_to_snr(_point(model.shape, x, y), model, x, y, 40.0)

    _, _, release = _stage_release(image, seed=N4_SEED)
    found = release.target_sources
    group = _group_at(found, (x, y))
    rows, columns = np.indices(model.shape)
    inside = np.hypot(columns - BODY_CENTRE[0], rows - BODY_CENTRE[1]) < r_in
    mask = found.mask(20.0)

    assert found.r_in == r_in
    assert group["taken"]
    assert np.any(grown(found.pixels, 20.0) & inside & ~found.pixels)
    assert np.any(found.pixels & inside)
    assert np.array_equal(mask & inside, found.pixels & inside)
    assert np.all(mask[found.pixels])
    assert np.count_nonzero(mask) > np.count_nonzero(found.pixels)
    assert not found.pixels.flags.writeable

    with pytest.raises(ValueError, match="growth"):
        found.mask(-1.0)


def test_the_growth_of_a_target_source_is_two_widths_and_stops_at_r_in(
    n4_sources,
) -> None:
    # The same point source, 2 px beyond r_in: grown by 2 w_d (10.66 px from
    # the PSF FWHM of 2.5 px that the stage is given), its mask is a subset of
    # the mask grown by 20 px, smaller, still whole, and its growth still never
    # inside r_in.
    model = n4_sources["model"]
    r_in = n4_sources["release"].target_sources.r_in
    x, y = _at(r_in + 2.0, 0.7)
    image = model + _scaled_to_snr(_point(model.shape, x, y), model, x, y, 40.0)

    _, _, release = _stage_release(image, seed=N4_SEED)
    found = release.target_sources
    rows, columns = np.indices(model.shape)
    inside = np.hypot(columns - BODY_CENTRE[0], rows - BODY_CENTRE[1]) < r_in
    narrow, wide = found.mask(found.growth), found.mask(20.0)

    assert found.w_d == found.w_header == pytest.approx(5.33, abs=0.005)
    assert found.growth == pytest.approx(2.0 * found.w_d, rel=1e-12)
    assert np.all(wide[narrow]) and np.all(narrow[found.pixels])
    assert np.count_nonzero(found.pixels) < np.count_nonzero(narrow)
    assert np.count_nonzero(narrow) < np.count_nonzero(wide)
    assert np.array_equal(narrow & inside, found.pixels & inside)


def test_a_lone_target_still_gets_its_target_sources() -> None:
    # A noise-free galaxy alone in its image, with a compact source 30 px from
    # its centre at ten times the excess of the detection: no pass is made,
    # and the source is found with the level of the target's own ellipse.
    shape = (151, 151)
    x0, y0 = 75.0, 75.0
    rows, columns = np.indices(shape, dtype=float)
    distance = np.hypot(columns - x0, rows - y0)
    source = 1.5 * np.exp(-0.5 * np.hypot(columns - x0 - 30.0, rows - y0) ** 2 / 2.6**2)
    smoothed = 100.0 * np.exp(-0.5 * (distance / 2.0) ** 2)
    smoothed = smoothed + 5.0 * np.exp(-distance / 15.0) + source
    labels = np.where(distance <= 70.0, 1, 0).astype(np.int32)
    detection = _detection_of(smoothed, labels, threshold=0.15)

    release = release_segments(detection, 1, smoothed, x0=x0, y0=y0)
    record = json.loads(json.dumps(release.as_dict()))
    group = _group_at(release.target_sources, (x0 + 30.0, y0))

    assert release.passes == 0
    assert record["level"]["first_pass_leaves_out"].startswith(NO_PASS_MADE)
    assert group["taken"] and release.target_sources.count == 1
    assert record["target_sources"]["count"] == 1
    assert record["excess_profile"] == release.excess_profile
    assert np.array_equal(release.level_mask, detection.excluded)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"target_sources": 1}, "target_sources must be True or False"),
        ({"psf_fwhm": 0.0}, "psf_fwhm must be None or a finite positive"),
        ({"psf_fwhm": math.inf}, "psf_fwhm must be None or a finite positive"),
        ({"psf_fwhm": True}, "psf_fwhm must be None or a finite positive"),
    ],
)
def test_the_release_refuses_target_source_settings_that_are_not_valid(
    scene, options, message
) -> None:
    with pytest.raises(ValueError, match=message):
        release_segments(
            scene["detection"],
            scene["label"],
            scene["image"],
            x0=CENTRE[0],
            y0=CENTRE[1],
            **options,
        )
