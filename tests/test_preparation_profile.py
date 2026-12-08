"""Where the sky begins: the profile of the galaxy against a far sky (D1).

These tests check the pieces of the rule against answers they build: the
ellipse of the annuli, the completeness of an annulus against an unbounded
grid and against areas without data, among them the zeroed cores that the
data enclose, which count as masked up to their share of an annulus, and a
chip gap that reaches the border, which stops the profile; the profile of a
known radial function, its scatter and the floor of the pixels of its
sectors, the reference plane and its checks, among them the comparison of
its halves without the angular sectors whose halves are lopsided and the
floor of its own sectors, the scale of 0 of a far sky without noise, before
and after a clip, the non-increasing fit, the errors that weigh it
under the median weight and under the calibrated pixel error, and the radius
it reads.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy.special import gammaincinv

from baymorph.preparation.profile import (
    BIN_GROWTH,
    CALIBRATED_ERROR,
    CALIBRATED_SECTOR_PIXELS,
    CALIBRATION_ANNULI,
    COMPLETE_FRACTION,
    ENCLOSED_NO_DATA_SHARE,
    FAR_SKY_SECTOR_PIXELS,
    LINEAR_BINS_UNTIL,
    MEDIAN_WEIGHT,
    MINIMUM_REFERENCE_PIXELS,
    MINIMUM_SECTOR_PIXELS,
    SECTOR_HALF_SHARE,
    WEIGHT_RULES,
    Ellipse,
    Profile,
    _clipped,
    annulus_edges,
    complete_radius,
    ellipse_of_segment,
    elliptical_profile,
    enclosed_no_data,
    fit_errors,
    grown,
    monotone_fit,
    monotone_radius,
    nonincreasing_fit,
    reference_sky,
)


def _sersic(shape, ellipse: Ellipse, level: float, re: float, n: float) -> np.ndarray:
    """Return a noise-free Sérsic profile of ``level`` at ``re``."""
    radius, _ = ellipse.coordinates(shape)
    b = gammaincinv(2.0 * n, 0.5)

    return level * np.exp(-b * ((radius / re) ** (1.0 / n) - 1.0))


# --- The ellipse ----------------------------------------------------------------


def test_the_radius_is_the_semi_major_axis_through_the_pixel() -> None:
    ellipse = Ellipse(x0=10.0, y0=20.0, q=0.5, theta=math.pi / 2)
    radius, angle = ellipse.coordinates((41, 31))

    # The major axis runs along y, the minor along x.
    assert radius[30, 10] == pytest.approx(10.0)
    assert radius[20, 15] == pytest.approx(10.0)
    assert angle[30, 10] == pytest.approx(0.0, abs=1e-12)
    assert ellipse.half_extent(10.0) == pytest.approx((5.0, 10.0))


def test_the_inscribed_radius_touches_the_nearest_edge() -> None:
    ellipse = Ellipse(x0=50.0, y0=30.0, q=0.5, theta=0.0)

    # Along x the ellipse of radius r spans r; along y, r / 2.
    assert ellipse.inscribed_radius((61, 201)) == pytest.approx(50.5)
    assert ellipse.inscribed_radius((41, 201)) == pytest.approx(2 * 10.5)


@pytest.mark.parametrize("q", [0.0, 1.2, math.nan])
def test_an_invalid_ellipse_is_refused(q) -> None:
    with pytest.raises(ValueError):
        Ellipse(x0=0.0, y0=0.0, q=q, theta=0.0)


def test_the_ellipse_of_a_segment_follows_its_light() -> None:
    truth = Ellipse(x0=100.3, y0=99.6, q=0.6, theta=0.4)
    image = _sersic((201, 201), truth, 10.0, 15.0, 1.0)
    segment = image > 0.5

    ellipse = ellipse_of_segment(image, segment, x0=100.3, y0=99.6)

    assert ellipse.q == pytest.approx(0.6, abs=0.02)
    assert math.cos(2 * (ellipse.theta - 0.4)) == pytest.approx(1.0, abs=2e-3)
    assert (ellipse.x0, ellipse.y0) == (100.3, 99.6)

    with pytest.raises(ValueError, match="three pixels"):
        ellipse_of_segment(image, np.zeros_like(segment), x0=0.0, y0=0.0)


# --- The annuli and the profile ------------------------------------------------


def test_the_annuli_are_one_pixel_wide_then_grow() -> None:
    edges = annulus_edges(200.0)

    assert np.array_equal(edges[: LINEAR_BINS_UNTIL + 1], np.arange(51))
    assert edges[LINEAR_BINS_UNTIL + 1] == pytest.approx(50.0 * BIN_GROWTH)
    assert edges[-1] >= 200.0 > edges[-2]


def test_only_complete_annuli_count() -> None:
    ellipse = Ellipse(x0=60.2, y0=60.4, q=0.7, theta=0.3)
    shape = (121, 121)
    profile = elliptical_profile(np.zeros(shape), np.zeros(shape, bool), ellipse)
    counted = np.flatnonzero(profile.complete)
    inscribed = ellipse.inscribed_radius(shape)

    assert counted[0] == 0 and np.all(np.diff(counted) == 1)
    assert np.all(
        profile.in_image[counted] >= COMPLETE_FRACTION * profile.unbounded[counted]
    )
    # Every annulus inside the inscribed ellipse lies wholly in the image.
    inside = profile.outer <= inscribed
    assert np.array_equal(profile.in_image[inside], profile.unbounded[inside])
    assert profile.complete_radius >= inscribed
    assert profile.complete_radius < 1.1 * inscribed + 3.0
    beyond = counted[-1] + 1
    assert profile.in_image[beyond] < COMPLETE_FRACTION * profile.unbounded[beyond]
    assert complete_radius(shape, ellipse) == profile.complete_radius


@pytest.mark.parametrize("q", [0.05, 0.15, 0.174, 0.2])
def test_an_annulus_without_pixel_centres_does_not_end_the_complete_annuli(
    q,
) -> None:
    # Centred on a pixel, the innermost annuli of a flat ellipse can hold no
    # pixel centre even on an unbounded grid; such an annulus is neither
    # complete nor incomplete, so the annuli beyond it still count.
    ellipse = Ellipse(x0=400.0, y0=400.0, q=q, theta=0.5)
    shape = (801, 801)
    profile = elliptical_profile(np.zeros(shape), np.zeros(shape, bool), ellipse)
    empty = profile.unbounded == 0
    inscribed = ellipse.inscribed_radius(shape)

    inside = profile.outer <= inscribed

    assert np.any(empty[:5])
    assert not np.any(profile.complete[empty])
    # Every annulus inside the inscribed ellipse lies wholly in the image, so
    # all of them but the empty ones count, up to the last edge inside it.
    assert np.all(profile.complete[inside & ~empty])
    assert profile.complete_radius >= profile.outer[inside].max()
    assert complete_radius(shape, ellipse) == profile.complete_radius


def test_pixels_without_data_count_as_outside_the_image() -> None:
    ellipse = Ellipse(x0=100.0, y0=100.0, q=1.0, theta=0.0)
    shape = (201, 201)
    image = np.ones(shape)
    no_data = np.zeros(shape, bool)
    # A strip without data, as a mosaic leaves, 60 pixels right of the centre.
    no_data[:, 160:175] = True
    image[no_data] = np.nan

    profile = elliptical_profile(image, np.zeros(shape, bool), ellipse, no_data=no_data)
    whole = elliptical_profile(np.ones(shape), np.zeros(shape, bool), ellipse)

    # The first annulus that crosses the strip stops the profile, as an edge
    # of the image would.
    edges = annulus_edges(100.0)
    crossing = int(np.searchsorted(edges, 60.0, side="right")) - 1

    assert profile.complete_radius == pytest.approx(edges[crossing])
    assert whole.complete_radius > 90.0
    assert complete_radius(shape, ellipse, no_data=no_data) == profile.complete_radius
    assert np.allclose(profile.value[profile.complete], 1.0)

    # A few pixels without data leave an annulus complete.
    sparse = np.zeros(shape, bool)
    sparse[100, 140] = sparse[60, 100] = True

    assert complete_radius(shape, ellipse, no_data=sparse) == whole.complete_radius

    with pytest.raises(ValueError, match="without data"):
        complete_radius(shape, ellipse, no_data=np.zeros((5, 5), bool))


# --- Areas without data that the data enclose ----------------------------------


def test_an_area_without_data_is_enclosed_when_it_touches_no_border() -> None:
    no_data = np.zeros((7, 9), dtype=bool)
    no_data[0, 0] = True
    # Connected to the corner only by a vertex: an area of its own.
    no_data[1, 1] = True
    no_data[3, 0:3] = True
    no_data[3:5, 5:7] = True
    no_data[6, 8] = True
    expected = np.zeros_like(no_data)
    expected[1, 1] = True
    expected[3:5, 5:7] = True

    assert np.array_equal(enclosed_no_data(no_data), expected)
    assert not np.any(enclosed_no_data(np.zeros((4, 4), dtype=bool)))

    with pytest.raises(ValueError, match="two-dimensional"):
        enclosed_no_data(np.zeros(5, dtype=bool))


def test_the_profile_counts_the_enclosed_pixels_of_each_annulus() -> None:
    ellipse = Ellipse(x0=100.0, y0=100.0, q=1.0, theta=0.0)
    shape = (201, 201)
    radius, _ = ellipse.coordinates(shape)
    no_data = np.zeros(shape, bool)
    # An enclosed block 30 to 40 pixels right of the centre, and a strip on
    # the left border.
    no_data[95:105, 130:140] = True
    no_data[:, :3] = True
    image = np.where(no_data, np.nan, 1.0)

    profile = elliptical_profile(image, np.zeros(shape, bool), ellipse, no_data=no_data)
    whole = elliptical_profile(np.ones(shape), np.zeros(shape, bool), ellipse)
    count = profile.value.size
    edges = np.append(profile.inner, profile.outer[-1])
    index = np.searchsorted(edges, radius, side="right") - 1
    within = index < count
    block = np.zeros(shape, bool)
    block[95:105, 130:140] = True

    assert np.array_equal(
        profile.enclosed, np.bincount(index[within & block], minlength=count)[:count]
    )
    # The pixels that hold data alone are in the image.
    assert np.array_equal(
        profile.in_image,
        whole.in_image - np.bincount(index[within & no_data], minlength=count)[:count],
    )
    assert profile.enclosed.dtype == np.int64
    assert _profile([1.0, 0.5]).enclosed is None


@pytest.mark.parametrize("fraction, counts", [(0.19, True), (0.31, False)])
def test_enclosed_areas_count_as_masked_up_to_their_share_of_the_annulus(
    fraction, counts
) -> None:
    ellipse = Ellipse(x0=100.0, y0=100.0, q=1.0, theta=0.0)
    shape = (201, 201)
    radius, angle = ellipse.coordinates(shape)
    # An enclosed wedge between 30 and 60 pixels that takes ``fraction`` of
    # the annuli it crosses wholly.
    wedge = (
        (radius >= 30.0) & (radius < 60.0) & (angle + math.pi < 2 * math.pi * fraction)
    )
    image = np.where(wedge, np.nan, 1.0)

    profile = elliptical_profile(image, np.zeros(shape, bool), ellipse, no_data=wedge)
    crossed = np.flatnonzero(profile.enclosed > 0)
    share = profile.enclosed[crossed] / profile.unbounded[crossed]
    whole = complete_radius(shape, ellipse)

    assert np.array_equal(enclosed_no_data(wedge), wedge)
    assert profile.inner[crossed[0]] == 30.0
    assert share[0] == pytest.approx(fraction, abs=0.01)

    if counts:
        assert share.max() <= ENCLOSED_NO_DATA_SHARE
        assert profile.complete_radius == whole
        assert np.all(profile.complete[crossed])
    else:
        assert share[0] > ENCLOSED_NO_DATA_SHARE
        assert profile.complete_radius == 30.0
        assert complete_radius(shape, ellipse, no_data=wedge) == 30.0


ZEROED_SHAPE = (801, 801)
ZEROED_ELLIPSE = Ellipse(x0=400.3, y0=399.6, q=0.85, theta=0.3)
"""The galaxy of the zeroed cores and of the chip gap: an exponential disc of
60 pixels at 28.7 sky scales, on white noise of unit scale."""


def _zeroed_core(pixels: int, distance: float, angle: float) -> np.ndarray:
    """Return a compact zeroed core: the ``pixels`` pixels nearest to the point
    ``distance`` pixels from the centre at ``angle`` radians from x."""
    rows, columns = np.indices(ZEROED_SHAPE, dtype=float)
    x = ZEROED_ELLIPSE.x0 + distance * math.cos(angle)
    y = ZEROED_ELLIPSE.y0 + distance * math.sin(angle)
    order = np.argsort(np.hypot(columns - x, rows - y).ravel(), kind="stable")
    core = np.zeros(rows.size, dtype=bool)
    core[order[:pixels]] = True

    return core.reshape(ZEROED_SHAPE)


def _radii_with(no_data: np.ndarray) -> tuple[dict[str, float | None], Profile]:
    """Return the radii of the profile of the galaxy whose pixels without data
    are zeroed, measured as the cutout stage measures them, and the profile."""
    image = _sersic(ZEROED_SHAPE, ZEROED_ELLIPSE, 28.7, 60.0, 1.0)
    image = image + np.random.default_rng(55).normal(0.0, 1.0, ZEROED_SHAPE)
    image[no_data] = 0.0
    far = complete_radius(ZEROED_SHAPE, ZEROED_ELLIPSE, no_data=no_data)
    reference = reference_sky(
        image, no_data, ZEROED_ELLIPSE, radius=far, half_share=SECTOR_HALF_SHARE
    )
    profile = elliptical_profile(
        image,
        no_data,
        ZEROED_ELLIPSE,
        plane=reference.plane,
        no_data=no_data,
        sector_pixels=CALIBRATED_SECTOR_PIXELS,
    )
    excess = profile.value / reference.scale
    radii = {
        "far sky": far,
        "profile": profile.complete_radius,
        "1 sky scale": monotone_radius(profile, excess, 1.0, weights=CALIBRATED_ERROR),
        "0.3 sky scales": monotone_radius(
            profile, excess, 0.3, weights=CALIBRATED_ERROR
        ),
    }

    return radii, profile


def test_an_enclosed_zeroed_core_keeps_the_annuli_complete_and_the_radii() -> None:
    clean, _ = _radii_with(np.zeros(ZEROED_SHAPE, dtype=bool))
    small = _zeroed_core(270, 80.0, 1.0)
    large = _zeroed_core(1168, 130.0, 3.5)

    assert all(radius is not None for radius in clean.values())

    for no_data in (small, large, small | large):
        radii, profile = _radii_with(no_data)
        crossed = np.flatnonzero(profile.enclosed > 0)
        share = profile.enclosed[crossed] / profile.unbounded[crossed]

        # Counted as outside the image, the core would stop the profile: it
        # takes more of its annuli than the 2 % that may lie outside.
        assert np.array_equal(enclosed_no_data(no_data), no_data)
        assert share.max() > 1.0 - COMPLETE_FRACTION
        assert share.max() < ENCLOSED_NO_DATA_SHARE
        assert np.all(profile.complete[crossed])

        for name, radius in clean.items():
            assert radii[name] == pytest.approx(radius, abs=max(1.0, 0.02 * radius))


def test_a_chip_gap_that_crosses_the_galaxy_stops_the_profile() -> None:
    # A gap of 50 rows that crosses the galaxy and both borders, as between
    # the chips of a single visit.
    gap = np.zeros(ZEROED_SHAPE, dtype=bool)
    gap[int(ZEROED_ELLIPSE.y0) + 60 : int(ZEROED_ELLIPSE.y0) + 110, :] = True
    radius, _ = ZEROED_ELLIPSE.coordinates(ZEROED_SHAPE)
    edges = annulus_edges(400.0)
    first = int(np.searchsorted(edges, radius[gap].min(), side="right")) - 1

    radii, profile = _radii_with(gap)

    # The first annulus that crosses the gap stops the profile, as an edge of
    # the image would.
    assert not np.any(enclosed_no_data(gap))
    assert not np.any(profile.enclosed)
    assert not profile.complete[first] and profile.complete[first - 1]
    assert radii["far sky"] == radii["profile"] == pytest.approx(edges[first])


def test_the_profile_of_a_radial_function_is_that_function() -> None:
    ellipse = Ellipse(x0=150.3, y0=149.8, q=0.8, theta=-0.6)
    shape = (301, 301)
    radius, _ = ellipse.coordinates(shape)
    plane = (2.0, 0.01, -0.02)
    image = (
        np.exp(-radius / 40.0)
        + plane[0]
        + plane[1] * (np.indices(shape)[1] - ellipse.x0)
        + plane[2] * (np.indices(shape)[0] - ellipse.y0)
    )

    profile = elliptical_profile(image, np.zeros(shape, bool), ellipse, plane=plane)
    middle = 0.5 * (profile.inner + profile.outer)
    counted = profile.complete & (profile.inner >= 5.0)

    assert np.allclose(
        profile.value[counted], np.exp(-middle[counted] / 40.0), rtol=2e-3
    )


def test_masked_pixels_never_enter_the_profile() -> None:
    ellipse = Ellipse(x0=50.0, y0=50.0, q=1.0, theta=0.0)
    shape = (101, 101)
    image = np.ones(shape)
    masked = np.zeros(shape, bool)
    image[:, 60:] = 1.0e6
    masked[:, 60:] = True
    image[0, 0] = np.nan
    masked[0, 0] = True

    profile = elliptical_profile(image, masked, ellipse)

    assert np.allclose(profile.value[profile.complete & (profile.used > 0)], 1.0)

    masked[0, 0] = False

    with pytest.raises(ValueError, match="finite"):
        elliptical_profile(image, masked, ellipse)


def test_the_error_of_an_annulus_follows_its_scatter() -> None:
    ellipse = Ellipse(x0=200.0, y0=200.0, q=1.0, theta=0.0)
    shape = (401, 401)
    errors = []

    for seed in range(20):
        image = np.random.default_rng(seed).normal(0.0, 1.0, shape)
        profile = elliptical_profile(image, np.zeros(shape, bool), ellipse)
        wide = profile.complete & (profile.inner >= 100.0)
        errors.append(profile.error[wide] * np.sqrt(profile.used[wide]))

    # For white noise the error of a mean is 1 / sqrt(n).
    assert np.median(np.concatenate(errors)) == pytest.approx(1.0, rel=0.1)


def test_a_sector_of_the_profile_counts_from_its_declared_floor() -> None:
    # Each of the eight sectors of one annulus keeps 5 pixels, at the level
    # of its number: with a floor of 3 they all enter its error, with the
    # floor of the calibrated rule none does.
    ellipse = Ellipse(x0=60.0, y0=60.0, q=1.0, theta=0.0)
    shape = (121, 121)
    radius, angle = ellipse.coordinates(shape)
    sector = np.minimum(((angle + math.pi) / (2.0 * math.pi) * 8).astype(int), 7)
    image = sector.astype(float)
    masked = np.ones(shape, bool)

    for number in range(8):
        chosen = np.flatnonzero(
            ((radius >= 30.0) & (radius < 31.0) & (sector == number)).ravel()
        )[:5]
        masked[np.unravel_index(chosen, shape)] = False

    default = elliptical_profile(image, masked, ellipse)
    three = elliptical_profile(image, masked, ellipse, sector_pixels=3)
    ten = elliptical_profile(
        image, masked, ellipse, sector_pixels=CALIBRATED_SECTOR_PIXELS
    )

    assert default.complete[30] and default.used[30] == 40
    # The sector means are 0, 1, ..., 7.
    assert three.error[30] == pytest.approx(
        np.std(np.arange(8.0), ddof=1) / math.sqrt(8.0)
    )
    assert np.isnan(ten.error[30])
    assert np.array_equal(default.error, three.error, equal_nan=True)
    assert default.sector_pixels == MINIMUM_SECTOR_PIXELS == 3
    assert (three.sector_pixels, ten.sector_pixels) == (3, CALIBRATED_SECTOR_PIXELS)

    for key in ("value", "scatter"):
        assert np.array_equal(getattr(three, key), getattr(ten, key), equal_nan=True)

    for key in ("used", "in_image", "unbounded", "complete"):
        assert np.array_equal(getattr(three, key), getattr(ten, key))

    for floor in (0, -3, True, 2.5, 3.0):
        with pytest.raises(ValueError, match="positive integer"):
            elliptical_profile(image, masked, ellipse, sector_pixels=floor)


def test_the_scatter_of_an_annulus_is_that_of_its_clipped_pixels() -> None:
    ellipse = Ellipse(x0=80.3, y0=79.6, q=0.7, theta=0.4)
    shape = (161, 161)
    rng = np.random.default_rng(9)
    image = rng.normal(0.0, 1.0, shape)
    # Outliers for the clipping to remove.
    image[rng.random(shape) < 0.01] += 40.0
    masked = np.zeros(shape, bool)
    masked[100:120, 20:60] = True

    profile = elliptical_profile(image, masked, ellipse)
    radius, _ = ellipse.coordinates(shape)
    edges = np.append(profile.inner, profile.outer[-1])
    index = np.searchsorted(edges, radius, side="right") - 1
    counted = np.flatnonzero(profile.complete & (profile.used > 0))
    clipped = 0

    for number in counted:
        pixels = image[(index == number) & ~masked]
        keep = _clipped(pixels)
        clipped += int(np.count_nonzero(~keep))

        assert profile.used[number] == np.count_nonzero(keep)
        assert profile.scatter[number] == np.std(pixels[keep])

    assert clipped > 0
    assert np.any(profile.used == 0)
    assert np.all(np.isnan(profile.scatter[profile.used == 0]))


# --- The reference sky -----------------------------------------------------------


def _sky(shape, plane, ellipse, seed=0):
    rows, columns = np.indices(shape, dtype=float)
    noise = np.random.default_rng(seed).normal(0.0, 1.0, shape)

    return (
        plane[0]
        + plane[1] * (columns - ellipse.x0)
        + plane[2] * (rows - ellipse.y0)
        + noise
    )


def test_the_reference_plane_is_recovered_beyond_its_radius() -> None:
    ellipse = Ellipse(x0=250.4, y0=249.7, q=0.85, theta=0.5)
    shape = (501, 501)
    plane = (3.0, 2.0e-3, -1.0e-3)
    image = _sky(shape, plane, ellipse) + _sersic(shape, ellipse, 50.0, 10.0, 1.0)
    masked = np.zeros(shape, bool)
    masked[400:420, 30:60] = True
    image[400:420, 30:60] = 1.0e4

    reference = reference_sky(image, masked, ellipse, radius=200.0)

    assert reference.plane[0] == pytest.approx(3.0, abs=0.02)
    assert reference.plane[1] == pytest.approx(2.0e-3, abs=2e-4)
    assert reference.plane[2] == pytest.approx(-1.0e-3, abs=2e-4)
    assert reference.scale == pytest.approx(1.0, rel=0.02)
    assert 0.0 < reference.error < 0.02
    assert reference.consistent
    assert reference.as_dict()["consistent"] is True


def test_galaxy_light_on_the_reference_sky_breaks_the_agreement() -> None:
    ellipse = Ellipse(x0=250.0, y0=250.0, q=1.0, theta=0.0)
    shape = (501, 501)
    image = _sky(shape, (0.0, 0.0, 0.0), ellipse, seed=4)
    image += _sersic(shape, ellipse, 30.0, 60.0, 4.0)

    reference = reference_sky(image, np.zeros(shape, bool), ellipse, radius=200.0)

    assert reference.inner_minus_outer > 0.0
    assert not reference.consistent


def test_a_lopsided_sector_leaves_the_comparison_of_the_halves() -> None:
    # Light of the galaxy makes the inner half of the far sky brighter than the
    # outer one. In two sectors the outer half keeps 25 pixels, which hold the
    # edge of something else, against thousands in the inner one: their
    # differences inflate the error until the check passes, unless a sector
    # enters only when each of its halves holds a tenth of its pixels.
    ellipse = Ellipse(x0=250.0, y0=250.0, q=1.0, theta=0.0)
    shape = (501, 501)
    radius, angle = ellipse.coordinates(shape)
    image = np.random.default_rng(6).normal(0.0, 1.0, shape)
    image += 0.3 * np.exp(-(radius - 150.0) / 60.0)
    sector = np.minimum(((angle + math.pi) / (2.0 * math.pi) * 8).astype(int), 7)
    masked = np.zeros(shape, bool)

    for number in (4, 5):
        cut = (sector == number) & (radius >= 170.0)
        kept = np.zeros(shape, bool).ravel()
        kept[
            np.flatnonzero((cut & (radius >= 300.0) & (radius < 302.0)).ravel())[:25]
        ] = True
        kept = kept.reshape(shape)
        masked |= cut & ~kept
        image[kept] += 2.0

    every = reference_sky(image, masked, ellipse, radius=150.0)
    balanced = reference_sky(
        image, masked, ellipse, radius=150.0, half_share=SECTOR_HALF_SHARE
    )

    assert every.compared_sectors == 8
    assert every.consistent
    assert balanced.compared_sectors == 6
    assert balanced.inner_minus_outer > 10.0 * balanced.inner_outer_error > 0.0
    assert not balanced.consistent
    assert balanced.as_dict()["compared_sectors"] == 6
    assert balanced.plane == every.plane

    for share in (-0.1, 0.6, True):
        with pytest.raises(ValueError, match="share of each half"):
            reference_sky(image, masked, ellipse, radius=150.0, half_share=share)


def test_a_reference_sky_needs_enough_pixels() -> None:
    ellipse = Ellipse(x0=50.0, y0=50.0, q=1.0, theta=0.0)

    with pytest.raises(ValueError, match=str(MINIMUM_REFERENCE_PIXELS)):
        reference_sky(
            np.zeros((101, 101)), np.zeros((101, 101), bool), ellipse, radius=20
        )


def test_the_far_sky_keeps_its_floor_of_three_pixels_per_sector() -> None:
    # The even sectors keep every pixel beyond the radius, more than the
    # reference sky needs; the odd ones keep 3, 6, 8 and 9 pixels at 0.9,
    # split between the inner half (101-115 pixels) and the outer half
    # (beyond 250). Uniform noise leaves every pixel inside the clipping.
    assert FAR_SKY_SECTOR_PIXELS == 3

    ellipse = Ellipse(x0=200.0, y0=200.0, q=1.0, theta=0.0)
    shape = (401, 401)
    radius, angle = ellipse.coordinates(shape)
    sector = np.minimum(((angle + math.pi) / (2.0 * math.pi) * 8).astype(int), 7)
    image = np.random.default_rng(8).uniform(-1.0, 1.0, shape)
    masked = np.zeros(shape, bool)

    for number, (inner, outer) in {1: (3, 0), 3: (3, 3), 5: (4, 4), 7: (4, 5)}.items():
        part = sector == number
        masked |= part
        near = np.flatnonzero((part & (radius >= 101.0) & (radius < 115.0)).ravel())
        far = np.flatnonzero((part & (radius >= 250.0)).ravel())
        chosen = np.unravel_index(np.concatenate([near[:inner], far[:outer]]), shape)
        masked[chosen] = False
        image[chosen] = 0.9

    every = reference_sky(image, masked, ellipse, radius=100.0)
    balanced = reference_sky(
        image, masked, ellipse, radius=100.0, half_share=SECTOR_HALF_SHARE
    )
    rows, columns = np.nonzero((radius >= 100.0) & ~masked)
    held = sector[rows, columns]
    counts = np.bincount(held, minlength=8)

    assert counts[[1, 3, 5, 7]].tolist() == [3, 6, 8, 9]
    assert counts[[0, 2, 4, 6]].sum() >= MINIMUM_REFERENCE_PIXELS
    # Nothing is clipped, so the error comes from the means of all eight.
    assert every.pixels == rows.size
    level, gradient_x, gradient_y = every.plane
    residual = (
        image[rows, columns]
        - level
        - gradient_x * (columns - ellipse.x0)
        - gradient_y * (rows - ellipse.y0)
    )
    means = np.bincount(held, weights=residual, minlength=8) / counts
    large = means[[0, 2, 4, 6]]

    assert every.error == pytest.approx(
        np.std(means, ddof=1) / math.sqrt(8.0), rel=1e-9
    )
    assert every.error > 10.0 * np.std(large, ddof=1) / 2.0
    # Every sector with 3 pixels in each half enters the comparison, the one
    # with all its 3 pixels in the inner half does not.
    assert every.compared_sectors == balanced.compared_sectors == 7
    assert balanced.error == every.error


@pytest.mark.parametrize("level", [3.0, 0.1, 1234.5678, -2.5])
def test_a_reference_sky_without_noise_has_no_scale_on_every_platform(level) -> None:
    # Every other pixel, as on a chessboard, one unit in the last place above
    # the level: the sky holds no noise, yet scatters about any plane fitted
    # to it by a fraction of that unit, never exactly zero, whatever the
    # linear algebra of the platform does, so only the rounding of the fit
    # tells it from noise.
    shape = (151, 151)
    image = np.full(shape, level)
    image[np.indices(shape).sum(axis=0) % 2 == 1] = np.nextafter(level, np.inf)
    ellipse = Ellipse(x0=75.0, y0=75.0, q=1.0, theta=0.0)

    reference = reference_sky(image, np.zeros(shape, bool), ellipse, radius=20.0)

    assert np.std(image) > 0.0
    assert reference.scale == 0.0
    assert reference.pixels >= MINIMUM_REFERENCE_PIXELS


def test_a_tilted_reference_sky_without_noise_has_no_scale() -> None:
    # The pixels of a plane carry the rounding of their own arithmetic; on
    # some platforms the clipping of that rounding never settled.
    rows, columns = np.indices((200, 200), dtype=float)
    image = 3.0 + 1.0e-3 * columns - 2.0e-3 * rows
    ellipse = Ellipse(x0=99.5, y0=99.5, q=1.0, theta=0.0)

    reference = reference_sky(image, np.zeros(image.shape, bool), ellipse, radius=0.0)

    assert reference.scale == 0.0
    assert reference.pixels == image.size


def test_a_reference_sky_without_noise_found_after_a_clip_has_no_scale() -> None:
    # Five outliers make the first pass clip; the next pass finds only the
    # rounding of the fit, after a clip far wider than that rounding.
    shape = (151, 151)
    image = np.full(shape, 3.0)
    image[np.indices(shape).sum(axis=0) % 2 == 1] = np.nextafter(3.0, np.inf)
    image[[5, 20, 33, 50, 60], [7, 41, 3, 50, 12]] += 1.0e3
    ellipse = Ellipse(x0=75.0, y0=75.0, q=1.0, theta=0.0)

    reference = reference_sky(image, np.zeros(shape, bool), ellipse, radius=0.0)

    assert reference.scale == 0.0
    assert reference.pixels == image.size - 5


# --- The radius ------------------------------------------------------------------


def _profile(values, errors=None) -> Profile:
    count = len(values)
    edges = np.arange(count + 1, dtype=float) * 10.0

    return Profile(
        inner=edges[:-1],
        outer=edges[1:],
        value=np.asarray(values, dtype=float),
        error=np.full(count, 0.05) if errors is None else np.asarray(errors, float),
        used=np.full(count, 100),
        in_image=np.full(count, 100),
        unbounded=np.full(count, 100),
        complete=np.ones(count, dtype=bool),
    )


def test_the_monotone_rule_reads_the_non_increasing_fit() -> None:
    values = [5.0, 2.0, 0.8, 0.25, 0.35, 0.15, 0.1, 0.05]
    profile = _profile(values)

    # The bump 0.25, 0.35 pools to 0.30, which is not below 0.3.
    assert monotone_radius(profile, values, 0.3) == 50.0
    assert monotone_radius(profile, values, 0.31) == 30.0
    assert monotone_radius(profile, values, 0.04) is None
    assert np.allclose(
        monotone_fit(profile, values), [5.0, 2.0, 0.8, 0.3, 0.3, 0.15, 0.1, 0.05]
    )


def test_the_fit_weights_the_annuli_by_their_errors() -> None:
    values = [1.0, 2.0]

    # The precise second annulus pulls the pooled value towards it.
    fitted = monotone_fit(_profile(values, errors=[1.0, 0.5]), values)

    assert np.allclose(fitted, [1.8, 1.8])

    # An annulus without an error takes the median weight.
    fitted = monotone_fit(_profile(values, errors=[np.nan, 0.5]), values)

    assert np.allclose(fitted, [1.5, 1.5])

    with pytest.raises(ValueError, match="annuli"):
        monotone_fit(_profile(values), [1.0, 2.0, 3.0])


def test_the_non_increasing_fit_pools_violators() -> None:
    fitted = nonincreasing_fit([3.0, 1.0, 2.0, 0.5, 0.6, 0.4], np.ones(6))

    assert np.allclose(fitted, [3.0, 1.5, 1.5, 0.55, 0.55, 0.4])
    assert np.allclose(nonincreasing_fit([1.0, 2.0], [3.0, 1.0]), [1.25, 1.25])
    assert np.all(
        np.diff(nonincreasing_fit(np.random.default_rng(1).random(50), np.ones(50)))
        <= 0
    )


def test_incomplete_annuli_never_enter_the_rules() -> None:
    values = [5.0, 2.0, 0.2, 0.1, 9.0]
    profile = _profile(values)
    complete = profile.complete.copy()
    complete[-1] = False
    profile = Profile(**{**profile.__dict__, "complete": complete})

    assert monotone_radius(profile, values, 0.3) == 20.0
    assert np.isnan(monotone_fit(profile, values)[-1])


# --- The weights of the fit ------------------------------------------------------


def _known(errors, used, values=None, *, scatter=None) -> Profile:
    """Return complete annuli 10 pixels wide with given errors and pixels."""
    count = len(errors)
    edges = np.arange(count + 1, dtype=float) * 10.0
    pixels = np.asarray(used, dtype=np.int64)

    return Profile(
        inner=edges[:-1],
        outer=edges[1:],
        value=np.linspace(3.0, 0.1, count) if values is None else np.asarray(values),
        error=np.asarray(errors, dtype=float),
        used=pixels,
        in_image=pixels,
        unbounded=pixels,
        complete=np.ones(count, dtype=bool),
        scatter=None if scatter is None else np.asarray(scatter, dtype=float),
        sector_pixels=CALIBRATED_SECTOR_PIXELS,
    )


def test_the_calibrated_rule_weighs_known_errors_by_their_inverse_square() -> None:
    # The annuli with a sector error hold 1.5 per pixel, their error times
    # the square root of their pixels (powers of 4, so exactly); the four
    # without one, where the profile rises, take 1.5 / sqrt(n).
    used = np.array([4, 16, 9, 64, 256, 25, 1024, 4096, 3, 16, 64, 50, 256, 4])
    sigma = 1.5 / np.sqrt(used)
    errors = sigma.copy()
    errors[[2, 5, 8, 11]] = [np.nan, 0.0, -0.2, np.inf]
    values = np.array(
        [3.0, 2.0, 2.4, 1.5, 1.1, 1.3, 0.9, 0.5, 0.7, 0.4, 0.3, 0.35, 0.2, 0.1]
    )
    profile = _known(errors, used, values)

    taken, record = fit_errors(profile, values, weights=CALIBRATED_ERROR)
    fitted = monotone_fit(profile, values, weights=CALIBRATED_ERROR)
    expected = nonincreasing_fit(values, 1.0 / sigma**2)

    assert np.array_equal(taken, sigma)
    assert np.array_equal(fitted, expected)
    assert not np.array_equal(fitted, monotone_fit(profile, values))
    assert (
        monotone_radius(profile, values, 0.6, weights=CALIBRATED_ERROR)
        == profile.inner[np.flatnonzero(expected < 0.6)[0]]
    )
    assert record == {
        "rule": CALIBRATED_ERROR,
        "annuli": 14,
        "with_sector_error": 10,
        "calibration_annuli": CALIBRATION_ANNULI,
        "calibrated": 4,
        "raised_to_calibrated": 0,
        "white_noise": 0,
        "white_noise_median": 0,
        "equal_weights": False,
        "sector_pixels": CALIBRATED_SECTOR_PIXELS,
    }
    assert json.loads(json.dumps(record)) == record


def test_the_calibration_is_local_in_radius() -> None:
    # Two blocks of twelve annuli hold 1 and 4 per pixel. An annulus without
    # a sector error deep in a block is calibrated on its own block; the one
    # at the boundary on five annuli of each, whose median is 2.5. A median
    # over all the annuli would give each of them 1.
    per_pixel = np.repeat([1.0, 4.0], 12)
    used = np.full(24, 64)
    errors = per_pixel / 8.0
    errors[[5, 12, 18]] = np.nan
    profile = _known(errors, used)

    taken, record = fit_errors(profile, profile.value, weights=CALIBRATED_ERROR)

    assert (taken[5], taken[12], taken[18]) == (1.0 / 8.0, 2.5 / 8.0, 4.0 / 8.0)
    assert np.array_equal(np.delete(taken, [5, 12, 18]), np.delete(errors, [5, 12, 18]))
    assert (record["calibrated"], record["raised_to_calibrated"]) == (3, 0)


def test_the_window_is_nearest_in_radius_not_in_index() -> None:
    # Fifteen annuli 1 pixel wide, at 1 per pixel, then fifteen 20 pixels
    # wide, at 4. The first wide annulus, whose middle lies at 25 pixels, is
    # nearer in radius to the ten narrow annuli 5-14 (10.5-19.5 pixels away)
    # than to its wide neighbour (20 pixels); in index it would take five
    # of each, and the median 2.5.
    edges = np.concatenate([np.arange(16.0), 15.0 + 20.0 * np.arange(1, 16)])
    errors = np.repeat([1.0, 4.0], 15) / 4.0
    errors[15] = np.nan
    profile = _known(errors, np.full(30, 16))
    profile = Profile(**{**profile.__dict__, "inner": edges[:-1], "outer": edges[1:]})

    taken, _ = fit_errors(profile, profile.value, weights=CALIBRATED_ERROR)

    assert taken[15] == 1.0 / 4.0


def test_a_tie_in_radius_goes_to_the_lower_index() -> None:
    # Annuli 5 and 6 lack a sector error. The tenth annulus nearest to 6
    # with one is 0 or 12, both six annuli away: 0, the lower index, holds
    # 100 per pixel and the median of the window 7, 4, 8, 3, 9, 2, 10, 1,
    # 11, 0 is 7.5; with 12, which holds 0.5, it would be 5.5.
    per_pixel = np.array(
        [100.0, 1.0, 2.0, 3.0, 4.0, np.nan, np.nan, 7.0, 8.0, 9.0, 10.0, 11.0, 0.5]
    )
    profile = _known(per_pixel / 4.0, np.full(13, 16))

    taken, _ = fit_errors(profile, profile.value, weights=CALIBRATED_ERROR)

    assert taken[6] == 7.5 / 4.0


def test_with_fewer_calibrating_annuli_than_the_window_all_of_them_count() -> None:
    # Five annuli hold 1 to 5 per pixel: every annulus is calibrated on the
    # median of all five, 3, and the two below it are raised to it.
    per_pixel = np.array([1.0, np.nan, 2.0, np.nan, 3.0, np.nan, 4.0, np.nan, 5.0, 0.0])
    used = np.array([16, 9, 64, 25, 4, 49, 256, 2, 1024, 100])
    errors = per_pixel / np.sqrt(used)
    profile = _known(errors, used)

    taken, record = fit_errors(profile, profile.value, weights=CALIBRATED_ERROR)

    assert CALIBRATION_ANNULI > 5
    assert np.array_equal(taken[[1, 3, 5, 7, 9]], 3.0 / np.sqrt(used[[1, 3, 5, 7, 9]]))
    assert np.array_equal(taken[[0, 2]], 3.0 / np.sqrt(used[[0, 2]]))
    assert np.array_equal(taken[[4, 6, 8]], errors[[4, 6, 8]])
    assert (record["with_sector_error"], record["calibrated"]) == (5, 5)
    assert record["raised_to_calibrated"] == 2


def test_only_the_annuli_of_the_fit_calibrate() -> None:
    # Two annuli of the fit hold 1 per pixel. Outside it, three without a
    # profile and three incomplete hold 9: either three would carry the
    # median of five.
    per_pixel = np.array([1.0, np.nan, 1.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0])
    values = np.array([3.0, 2.0, 1.0, np.nan, np.nan, np.nan, 0.3, 0.2, 0.1])
    profile = _known(per_pixel / 4.0, np.full(9, 16), values)
    complete = profile.complete.copy()
    complete[6:] = False
    profile = Profile(**{**profile.__dict__, "complete": complete})

    taken, record = fit_errors(profile, values, weights=CALIBRATED_ERROR)

    assert taken[1] == 1.0 / 4.0
    assert np.all(np.isnan(taken[3:]))
    assert (record["annuli"], record["with_sector_error"]) == (3, 2)


def test_a_sector_error_below_the_calibrated_error_is_raised_to_it() -> None:
    # Twelve annuli hold 1 per pixel, except annulus 6, whose few sectors
    # happen to agree (0.25), and annulus 3 (4), which keeps its own.
    per_pixel = np.ones(12)
    per_pixel[6], per_pixel[3] = 0.25, 4.0
    errors = per_pixel / 8.0
    profile = _known(errors, np.full(12, 64))

    taken, record = fit_errors(profile, profile.value, weights=CALIBRATED_ERROR)
    expected = errors.copy()
    expected[6] = 1.0 / 8.0

    assert np.array_equal(taken, expected)
    assert (record["raised_to_calibrated"], record["calibrated"]) == (1, 0)
    # The median weight keeps it.
    assert np.array_equal(fit_errors(profile, profile.value)[0], errors)


def test_an_annulus_at_the_median_per_pixel_keeps_its_sector_error() -> None:
    # Twelve annuli of 10 pixels hold a sector error of 0.1, so that each lies
    # at the median of its window per pixel, except annulus 6 (0.05), which
    # lies below it. Divided back by sqrt(10), that median rounds 0.1 up by
    # one unit in the last place: compared after the division, every annulus
    # would count as raised and take that error. Compared per pixel, only
    # annulus 6 is raised, and the others keep 0.1 exactly.
    root = math.sqrt(10.0)
    calibrated = 0.1 * root / root
    errors = np.full(12, 0.1)
    errors[6] = 0.05
    profile = _known(errors, np.full(12, 10))

    assert calibrated == np.nextafter(0.1, 1.0)

    taken, record = fit_errors(profile, profile.value, weights=CALIBRATED_ERROR)
    expected = errors.copy()
    expected[6] = calibrated

    assert np.array_equal(taken, expected)
    assert (record["raised_to_calibrated"], record["calibrated"]) == (1, 0)
    # The median weight keeps every sector error.
    assert np.array_equal(fit_errors(profile, profile.value)[0], errors)


def test_without_any_sector_error_the_white_noise_error_is_taken() -> None:
    used = np.array([16, 64, 4, 256, 9, 25])
    scatter = np.array([2.0, 8.0, 0.0, 32.0, 12.0, np.nan])
    values = np.array([3.0, 2.0, 2.5, 1.0, 1.2, 0.5])
    profile = _known(np.full(6, np.nan), used, values, scatter=scatter)
    # The white-noise errors are 0.5, 1, 0, 2, 4 and NaN: the zero and the
    # NaN take the median of the others, 1.5.
    expected = np.array([0.5, 1.0, 1.5, 2.0, 4.0, 1.5])

    taken, record = fit_errors(profile, profile.value, weights=CALIBRATED_ERROR)

    assert np.array_equal(taken, expected)
    assert np.array_equal(
        monotone_fit(profile, profile.value, weights=CALIBRATED_ERROR),
        nonincreasing_fit(profile.value, 1.0 / expected**2),
    )
    assert record["with_sector_error"] == record["calibrated"] == 0
    assert (record["white_noise"], record["white_noise_median"]) == (4, 2)
    assert record["equal_weights"] is False

    # Without any scatter every annulus weighs the same.
    flat = Profile(**{**profile.__dict__, "scatter": np.zeros(6)})
    taken, record = fit_errors(flat, flat.value, weights=CALIBRATED_ERROR)

    assert np.array_equal(taken, np.ones(6))
    assert record["equal_weights"] is True
    assert (record["white_noise"], record["white_noise_median"]) == (0, 0)

    # A profile built without its scatter cannot take the white-noise error,
    # unless no annulus enters the fit.
    blind = Profile(**{**profile.__dict__, "scatter": None})

    with pytest.raises(ValueError, match="scatter"):
        fit_errors(blind, blind.value, weights=CALIBRATED_ERROR)

    nowhere = Profile(**{**blind.__dict__, "complete": np.zeros(6, bool)})
    taken, record = fit_errors(nowhere, nowhere.value, weights=CALIBRATED_ERROR)

    assert np.all(np.isnan(taken))
    assert (record["annuli"], record["equal_weights"]) == (0, False)


def test_the_calibrated_rule_needs_the_pixels_of_each_annulus() -> None:
    values = [3.0, 2.0, 1.0]
    profile = _known([0.25, 0.25, 0.25], [16, 0, 16], values)

    with pytest.raises(ValueError, match="pixels each annulus uses"):
        fit_errors(profile, values, weights=CALIBRATED_ERROR)

    # The median weight never reads them.
    assert np.array_equal(fit_errors(profile, values)[0], np.full(3, 0.25))


def test_the_median_weight_is_the_default_and_unchanged() -> None:
    rng = np.random.default_rng(12)
    count = 40
    values = np.sort(rng.exponential(1.0, count))[::-1] + rng.normal(0.0, 0.2, count)
    values[14] = np.nan
    errors = rng.uniform(0.01, 0.3, count)
    errors[[3, 9, 17]] = np.nan
    errors[[5, 22]] = 0.0
    errors[11], errors[30] = -0.1, np.inf
    profile = _profile(values, errors)
    complete = profile.complete.copy()
    complete[35:] = False
    profile = Profile(**{**profile.__dict__, "complete": complete})

    # The median weight, written out.
    indices = np.flatnonzero(complete & np.isfinite(values))
    own = errors[indices]
    finite = np.isfinite(own) & (own > 0.0)
    typical = float(np.median(own[finite]))
    written = np.full(count, np.nan)
    written[indices] = nonincreasing_fit(
        values[indices], 1.0 / np.where(finite, own, typical) ** 2
    )

    assert np.array_equal(monotone_fit(profile, values), written, equal_nan=True)
    assert np.array_equal(
        monotone_fit(profile, values, weights=MEDIAN_WEIGHT), written, equal_nan=True
    )

    for level in (1.0, 0.3, 0.1):
        assert monotone_radius(profile, values, level) == monotone_radius(
            profile, values, level, weights=MEDIAN_WEIGHT
        )

    taken, record = fit_errors(profile, values)

    assert np.array_equal(taken[indices], np.where(finite, own, typical))
    assert np.all(np.isnan(np.delete(taken, indices)))
    assert record == {
        "rule": MEDIAN_WEIGHT,
        "annuli": int(indices.size),
        "with_sector_error": int(np.count_nonzero(finite)),
        "median_weight": int(np.count_nonzero(~finite)),
        "sector_pixels": MINIMUM_SECTOR_PIXELS,
    }
    assert json.loads(json.dumps(record)) == record

    # With no sector error at all, every annulus weighs the same.
    taken, record = fit_errors(_profile([2.0, 1.0], [np.nan, 0.0]), [2.0, 1.0])

    assert np.array_equal(taken, np.ones(2))
    assert (record["with_sector_error"], record["median_weight"]) == (0, 2)


def _twelve_annuli(perturbed=None, excess=None) -> tuple[Profile, np.ndarray]:
    """Return twelve complete annuli whose excess falls from 3 to 0.05.

    Each annulus 10 pixels wide uses 5000 pixels with a sector error of 0.02
    sky scales, except ``perturbed``, left with three pixels, no sector error
    and the excess ``excess``.
    """
    inner = np.arange(12, dtype=float) * 10.0
    values = np.array(
        [3.0, 2.2, 1.6, 1.15, 0.8, 0.55, 0.38, 0.26, 0.18, 0.12, 0.08, 0.05]
    )
    error = np.full(12, 0.02)
    used = np.full(12, 5000, dtype=np.int64)

    if perturbed is not None:
        values[perturbed], error[perturbed], used[perturbed] = excess, np.nan, 3

    profile = Profile(
        inner=inner,
        outer=inner + 10.0,
        value=values.copy(),
        error=error,
        used=used,
        in_image=np.full(12, 6000, dtype=np.int64),
        unbounded=np.full(12, 6000, dtype=np.int64),
        complete=np.ones(12, dtype=bool),
    )

    return profile, values


@pytest.mark.parametrize(
    ("perturbed", "excess", "median_radius", "median_pool", "calibrated_pool"),
    [
        (8, 1.5, 90.0, (slice(5, 9), 0.6725), (slice(7, 9), 0.2607)),
        (5, -0.5, 50.0, (slice(5, 10), 0.088), (slice(5, 7), 0.3795)),
    ],
)
def test_an_annulus_of_three_pixels_moves_the_radius_only_under_the_median_weight(
    perturbed, excess, median_radius, median_pool, calibrated_pool
) -> None:
    # The clean profile crosses 0.3 at 70 pixels. An annulus of three pixels
    # at 1.5 beyond the crossing, or at -0.5 inside it, weighs as a full
    # annulus under the median weight and pools with its neighbours until
    # the crossing moves; its calibrated error, 0.02 sqrt(5000 / 3) = 0.8165,
    # gives it 1 / 1667 of their weight, and the crossing stays.
    clean, clean_values = _twelve_annuli()
    profile, values = _twelve_annuli(perturbed, excess)

    assert monotone_radius(clean, clean_values, 0.3) == 70.0
    assert monotone_radius(clean, clean_values, 0.3, weights=CALIBRATED_ERROR) == 70.0
    assert monotone_radius(profile, values, 0.3) == median_radius
    assert monotone_radius(profile, values, 0.3, weights=CALIBRATED_ERROR) == 70.0

    pooled, level = median_pool
    assert monotone_fit(profile, values)[pooled] == pytest.approx(level, abs=1e-12)
    pooled, level = calibrated_pool
    fitted = monotone_fit(profile, values, weights=CALIBRATED_ERROR)
    assert fitted[pooled] == pytest.approx(level, abs=1e-4)

    taken, record = fit_errors(profile, values, weights=CALIBRATED_ERROR)

    assert taken[perturbed] == 0.02 * math.sqrt(5000.0) / math.sqrt(3.0)
    assert taken[perturbed] == pytest.approx(0.8165, abs=1e-4)
    assert np.array_equal(np.delete(taken, perturbed), np.full(11, 0.02))
    assert (record["annuli"], record["with_sector_error"]) == (12, 11)
    assert (record["calibrated"], record["raised_to_calibrated"]) == (1, 0)


@pytest.mark.parametrize("rule", ["the mean weight", "", None, 1.0, WEIGHT_RULES])
def test_an_unknown_weight_rule_is_refused(rule) -> None:
    values = [1.0, 2.0]
    profile = _profile(values)

    assert WEIGHT_RULES == (MEDIAN_WEIGHT, CALIBRATED_ERROR)

    with pytest.raises(ValueError, match="rules"):
        fit_errors(profile, values, weights=rule)

    with pytest.raises(ValueError, match="rules"):
        monotone_fit(profile, values, weights=rule)

    with pytest.raises(ValueError, match="rules"):
        monotone_radius(profile, values, 0.3, weights=rule)

    with pytest.raises(ValueError, match="annuli"):
        fit_errors(profile, [1.0, 2.0, 3.0])


# --- Masks ---------------------------------------------------------------------


def test_a_mask_grows_by_its_distance() -> None:
    mask = np.zeros((41, 41), bool)
    mask[20, 20] = True

    grown_mask = grown(mask, 5)

    assert grown_mask[20, 25] and grown_mask[23, 24]
    assert not grown_mask[20, 26] and not grown_mask[24, 24]
    assert not np.any(grown(np.zeros((5, 5), bool), 5))
