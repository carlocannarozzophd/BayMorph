"""The cutout stage of the preparation: where the sky begins.

The stage measures once, on the working region, where the light of the galaxy
falls below the sky, and sets from it the cutout, out to 1 sky scale plus the
margin by default, and the noise region, beyond 0.3 sky scales. These tests
check the radii against Sérsic galaxies whose radii they know, the sides and
the bounds of automatic and fixed cutouts, every stop with its remedy, the
warnings, the identity and the record, the rules of version 4 of the stage
(the zeros, the target sources, the FWHM of the PSF of the header and the
check that the image holds noise) and the rules of version 2 that stay as
alternatives, and the acceptance of the stage: on a galaxy of index 4 and
axis ratio 0.67 on a sky gradient, the light at each radius lies near its
threshold and the radii do not follow the side of the image.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import correlate1d, gaussian_filter
from scipy.special import gammaincinv

import baymorph.preparation.cutout as cutout_module
import baymorph.preparation.opening as opening
from baymorph.preparation.contaminants import (
    FIRST_PASS_MASKS_AND_KEPT,
    NO_PASS_MADE,
    TARGET_SOURCE_GROWTH_WIDTHS,
)
from baymorph.preparation.cutout import (
    AUTOMATIC_CUTOUT_LIMITATION,
    CUTOUT_LIGHT_THRESHOLD,
    CUTOUT_STAGE,
    CUTOUT_VERSION,
    DETECTION_THRESHOLD_PASSES,
    FAR_SKY_LIMITATION,
    MINIMUM_NOISE_PIXELS,
    NOISE_FREE_RATIO,
    NOISE_LIGHT_THRESHOLD,
    RELEASE_KEPT_OUT,
    RELEASE_KEPT_OUT_PASSES,
    RELEASE_LIMITATION,
    RELEASE_ONE_PASS,
    RELEASE_PASSES,
    RELEASE_RULES,
    cutout_from_settings,
    noise_region,
    resolve_cutout,
    rule,
    source_mask,
)
from baymorph.preparation.detection import SMOOTHING_SIGMA
from baymorph.preparation.identity import stage_identity
from baymorph.preparation.masks import (
    excluded_pixels,
    fitting_mask,
    read_curated_mask,
    zero_pixels,
)
from baymorph.preparation.opening import open_image
from baymorph.preparation.profile import (
    CALIBRATED_ERROR,
    CALIBRATED_SECTOR_PIXELS,
    CALIBRATION_ANNULI,
    FAR_SKY_FLOOR,
    FAR_SKY_SECTOR_PIXELS,
    MEDIAN_WEIGHT,
    MINIMUM_REFERENCE_PIXELS,
    MINIMUM_SECTOR_PIXELS,
    SECTOR_HALF_SHARE,
    WEIGHT_RULES,
    Ellipse,
    ReferenceSky,
    elliptical_profile,
    fit_errors,
    monotone_fit,
)
from baymorph.preparation.schema import read_preparation_settings
from baymorph.preparation.sky import measure_sky
from baymorph.preparation.store import ProductStore
from baymorph.preparation.target import resolve_target

CENTRE = (300.27, 299.87)
"""The target position of the 601-pixel scenes, near the pixel (300, 300)."""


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


def _radius_at(level, *, at_re=15.0, re=8.0, n=1.0) -> float:
    """Return the radius at which that Sérsic galaxy falls to ``level``."""
    b = gammaincinv(2.0 * n, 0.5)

    return re * (1.0 + math.log(at_re / level) / b) ** n


def _noise(shape, seed, *, correlated=False):
    """Return noise of unit scale, white or correlated between neighbours."""
    noise = np.random.default_rng(seed).normal(0.0, 1.0, shape)

    if correlated:
        noise = gaussian_filter(noise, 0.5)
        noise /= noise.std()

    return noise


def _galaxy(seed=1):
    """Return the 601-pixel scene of an exponential galaxy at CENTRE."""
    shape = (601, 601)

    return _sersic(shape, *CENTRE) + _noise(shape, seed)


SMOOTHED_KERNEL_SIGMA = 0.4963
"""Width, in pixels, of the Gaussian kernel of the correlated noise of the
sky tests, whose neighbours correlate by 0.254."""


def _smoothing_kernel() -> np.ndarray:
    """Return that kernel, sampled to 4 pixels each side, of unit sum of
    squares, so that the smoothed noise keeps a unit pixel scale."""
    offsets = np.arange(-4, 5)
    kernel = np.exp(-0.5 * (offsets / SMOOTHED_KERNEL_SIGMA) ** 2)

    return kernel / np.sqrt(np.sum(kernel**2))


def _smoothed_noise(shape, seed):
    """Return white noise smoothed by that kernel along both axes, cut from a
    larger field so that no pixel is smoothed with the zeros beyond an edge."""
    kernel = _smoothing_kernel()
    white = _noise((shape[0] + 8, shape[1] + 8), seed)
    smooth = correlate1d(white, kernel, axis=0, mode="constant")
    smooth = correlate1d(smooth, kernel, axis=1, mode="constant")

    return smooth[4:-4, 4:-4]


def _inputs(
    tmp_path: Path,
    image,
    position=CENTRE,
    name="image.fits",
    header=None,
    **settings,
):
    """Write ``image``, with ``header`` if given, open it and check the target
    position."""
    path = tmp_path / name
    fits.PrimaryHDU(np.asarray(image, np.float32), header=header).writeto(path)
    opened = open_image(path, project_root=tmp_path, **settings)

    return opened, resolve_target(opened, {"x": position[0], "y": position[1]})


# --- The radii and the cutout ---------------------------------------------------


def test_the_automatic_cutout_reaches_the_light_threshold_plus_the_margin(
    tmp_path,
) -> None:
    opened, target = _inputs(tmp_path, _galaxy())

    cutout = resolve_cutout(opened, target, mode="auto")
    side = 2 * math.ceil(cutout.cutout_radius + 20.0) + 1

    assert cutout.mode == "auto"
    assert cutout.cutout_radius == pytest.approx(
        _radius_at(CUTOUT_LIGHT_THRESHOLD), rel=0.1
    )
    assert cutout.noise_radius == pytest.approx(
        _radius_at(NOISE_LIGHT_THRESHOLD), rel=0.1
    )
    # Centred on the pixel of the target position, (300, 300).
    assert cutout.shape == (side, side)
    assert cutout.bounds == {
        "xmin": 300 - side // 2,
        "xmax": 301 + side // 2,
        "ymin": 300 - side // 2,
        "ymax": 301 + side // 2,
    }
    assert cutout.noise_pixels >= MINIMUM_NOISE_PIXELS
    assert cutout.warnings == ()
    # The annuli follow the galaxy; the position angle is defined modulo pi.
    assert cutout.ellipse.q == pytest.approx(0.8, abs=0.02)
    assert math.cos(2.0 * (cutout.ellipse.theta - 0.4)) == pytest.approx(1.0, abs=2e-3)
    assert cutout.reference.scale == pytest.approx(1.0, rel=0.02)


def test_the_radii_follow_the_declared_thresholds(tmp_path) -> None:
    opened, target = _inputs(tmp_path, _galaxy())

    cutout = resolve_cutout(
        opened, target, mode="auto", cutout_threshold=3.0, noise_threshold=1.0
    )

    assert cutout.cutout_radius == pytest.approx(_radius_at(3.0), rel=0.1)
    assert cutout.noise_radius == pytest.approx(_radius_at(1.0), rel=0.1)
    assert cutout.record["radii"]["cutout"]["threshold"] == 3.0
    assert cutout.record["radii"]["noise"]["threshold"] == 1.0


def test_min_size_enlarges_and_max_size_stops_an_automatic_cutout(tmp_path) -> None:
    opened, target = _inputs(tmp_path, _galaxy())
    needed = resolve_cutout(opened, target, mode="auto").shape[0]

    enlarged = resolve_cutout(opened, target, mode="auto", min_size=needed + 70)
    even = resolve_cutout(opened, target, mode="auto", min_size=needed + 19)
    exact = resolve_cutout(opened, target, mode="auto", max_size=needed)

    assert enlarged.shape == (needed + 70, needed + 70)
    assert enlarged.record["cutout"]["needed_side"] == needed
    # An even side keeps one pixel more before the target pixel than after.
    half = (needed + 19) // 2
    assert even.bounds["xmin"] == 300 - half
    assert even.bounds["xmax"] == 300 + half
    assert exact.shape == (needed, needed)

    with pytest.raises(
        ValueError,
        match=f"needs a side of {needed} pixels.*max_size allows {needed - 2}",
    ):
        resolve_cutout(opened, target, mode="auto", max_size=needed - 2)


def test_a_fixed_cutout_keeps_its_side_and_is_checked_against_the_radius(
    tmp_path,
) -> None:
    opened, target = _inputs(tmp_path, _galaxy())
    automatic = resolve_cutout(opened, target, mode="auto")

    fixed = resolve_cutout(opened, target, mode="fixed", size=201)
    small = resolve_cutout(opened, target, mode="fixed", size=41)

    assert fixed.mode == "fixed"
    assert fixed.shape == (201, 201)
    assert fixed.bounds["xmin"] == 200
    # The radii and the noise region do not depend on the mode.
    assert fixed.cutout_radius == automatic.cutout_radius
    assert fixed.noise_radius == automatic.noise_radius
    assert fixed.noise_pixels == automatic.noise_pixels
    assert fixed.warnings == ()
    assert fixed.record["limitations"] == [FAR_SKY_LIMITATION, RELEASE_LIMITATION]
    assert fixed.identity != automatic.identity

    assert small.shape == (41, 41)
    assert len(small.warnings) == 1
    assert "The fixed cutout of 41 pixels is smaller than the" in small.warnings[0]
    assert small.record["warnings"] == list(small.warnings)


def test_a_cutout_that_leaves_the_image_stops_with_the_side_that_fits(
    tmp_path,
) -> None:
    near = (60.3, 300.2)
    shape = (601, 601)
    opened, target = _inputs(tmp_path, _sersic(shape, *near) + _noise(shape, 2), near)

    # Sixty pixels of room on the left of the pixel (60, 300).
    with pytest.raises(
        ValueError,
        match=(
            "fixed cutout of 201 pixels.*leaves the image of 601 x 601 pixels: at "
            "most 121 pixels fit.*smaller data.cutout.size"
        ),
    ):
        resolve_cutout(opened, target, mode="fixed", size=201)

    with pytest.raises(
        ValueError, match="min_size sets the side: lower it to at most 121"
    ):
        resolve_cutout(opened, target, mode="auto", min_size=201)

    assert resolve_cutout(opened, target, mode="fixed", size=121).bounds["xmin"] == 0

    # Thirty pixels from the edge, the far sky lies on one side of the target:
    # fewer than four angular sectors hold both of its halves, and the stage
    # stops before it measures the galaxy.
    closer = (30.3, 300.2)
    opened, target = _inputs(
        tmp_path, _sersic(shape, *closer) + _noise(shape, 2), closer, name="edge.fits"
    )

    with pytest.raises(ValueError, match="does not spread over enough directions"):
        resolve_cutout(opened, target, mode="auto")

    # In a taller image the far sky surrounds the target above and below it,
    # and the galaxy needs more than the side that fits.
    tall = (1201, 601)
    closer = (30.3, 600.2)
    opened, target = _inputs(
        tmp_path, _sersic(tall, *closer) + _noise(tall, 2), closer, name="tall.fits"
    )

    with pytest.raises(ValueError, match=r"at most 61 pixels fit.*The galaxy needs"):
        resolve_cutout(opened, target, mode="auto")


def test_a_working_region_keeps_positions_in_pixels_of_the_whole_image(
    tmp_path,
) -> None:
    shape = (1001, 1001)
    position = (650.3, 420.8)
    image = _sersic(shape, *position) + _noise(shape, 7)
    opened, target = _inputs(
        tmp_path,
        image,
        position,
        region={"size": 601.0},
        target_position={"x": position[0], "y": position[1]},
        pixel_scale=1.0,
    )

    cutout = resolve_cutout(opened, target, mode="auto")
    half = cutout.shape[0] // 2

    assert cutout.origin == (350, 121)
    assert cutout.bounds["xmin"] == 650 - half
    assert cutout.bounds["ymin"] == 421 - half
    assert cutout.ellipse.x0 == pytest.approx(300.3)
    assert cutout.record["ellipse"]["x0"] == pytest.approx(650.3)
    assert cutout.record["origin"] == {"x": 350, "y": 121}
    assert cutout.record["working_region"] == {
        "xmin": 350,
        "xmax": 951,
        "ymin": 121,
        "ymax": 722,
    }

    with pytest.raises(
        ValueError, match=r"leaves the working region x 350-951, y 121-722.*data.region"
    ):
        resolve_cutout(opened, target, mode="fixed", size=701)


def test_pixels_without_data_end_the_annuli_and_stay_out_of_the_noise_region(
    tmp_path,
) -> None:
    image = _galaxy()
    # A band without data, as a mosaic leaves, 150 pixels right of the galaxy.
    image[:, 450:470] = np.nan
    opened, target = _inputs(tmp_path, image)
    whole, whole_target = _inputs(tmp_path, _galaxy(), name="whole.fits")

    cutout = resolve_cutout(opened, target, mode="auto")
    reference = resolve_cutout(whole, whole_target, mode="auto")
    region = noise_region(
        source_mask(cutout.detection.labels, opened.no_data),
        cutout.ellipse,
        cutout.noise_radius,
    )

    assert cutout.reference.radius < 0.6 * reference.reference.radius
    assert cutout.noise_radius == pytest.approx(reference.noise_radius, rel=0.1)
    assert not np.any(region & opened.no_data)
    assert np.count_nonzero(region) == cutout.noise_pixels
    assert cutout.record["cutout"]["no_data_pixels"] == 0


def test_the_noise_region_lies_beyond_its_radius_outside_every_source() -> None:
    labels = np.zeros((101, 101), np.int32)
    labels[10:13, 10:13] = 1
    no_data = np.zeros((101, 101), bool)
    no_data[90:, :] = True
    ellipse = Ellipse(x0=50.0, y0=50.0, q=1.0, theta=0.0)

    masked = source_mask(labels, no_data)
    region = noise_region(masked, ellipse, 30.0)
    radius, _ = ellipse.coordinates(labels.shape)

    # Every source is grown by 20 pixels; the pixels without data are not.
    assert masked[11, 31] and not masked[11, 33]
    assert masked[90, 0] and not masked[89, 0]
    assert region[89, 0]
    assert not np.any(region & (radius < 30.0))
    assert not np.any(region & masked)

    with pytest.raises(ValueError, match="without data"):
        source_mask(labels, np.zeros((5, 5), bool))


# --- The stops ----------------------------------------------------------------------


def test_a_galaxy_whose_light_never_falls_below_the_threshold_stops(tmp_path) -> None:
    # A peaked profile cut sharply 104 pixels from its centre, in an image 201
    # pixels high: the last complete annulus lies at 100 pixels, where the
    # galaxy still holds about half a sky scale, and the far sky is clean.
    shape = (201, 2401)
    rows, columns = np.indices(shape)
    radius = np.hypot(columns - 1200.0, rows - 100.0)
    galaxy = np.where(radius <= 104.0, 148.0 * np.exp(-(radius**2) / 1756.0), 0.0)
    opened, target = _inputs(tmp_path, galaxy + _noise(shape, 3), (1200.0, 100.0))

    with pytest.raises(
        ValueError,
        match=(
            "The sky is not reached.*below 0.3 sky scales within the last complete "
            "annulus.*The noise region needs.*preparation.noise.light_threshold.*Use "
            "an image that extends further"
        ),
    ) as stop:
        resolve_cutout(opened, target, mode="auto")

    # The stop states the share of the pixels without data and names a
    # structure across the galaxy, which a curated mask covers.
    assert "(0.0 % of its pixels hold no data)" in str(stop.value)
    assert str(stop.value).endswith(
        "Or cover a structure that crosses the galaxy, such as a bad column or a "
        "trail, with a curated mask (data.mask_path)."
    )

    # With the thresholds the other way round, the noise region is reached and
    # the cutout is not.
    with pytest.raises(
        ValueError, match="The automatic cutout needs.*data.cutout.light_threshold"
    ):
        resolve_cutout(
            opened, target, mode="auto", cutout_threshold=0.3, noise_threshold=2.0
        )

    fixed = resolve_cutout(
        opened,
        target,
        mode="fixed",
        size=151,
        cutout_threshold=0.3,
        noise_threshold=2.0,
    )

    assert fixed.cutout_radius is None
    assert fixed.record["cutout"]["needed_side"] is None
    assert "is not checked against it" in fixed.warnings[0]


def test_galaxy_light_on_the_far_sky_stops(tmp_path) -> None:
    shape = (601, 601)
    rows, columns = np.indices(shape)
    envelope = 6.0 * np.exp(-np.hypot(columns - CENTRE[0], rows - CENTRE[1]) / 150.0)
    opened, target = _inputs(tmp_path, _galaxy(seed=4) + envelope)

    with pytest.raises(
        ValueError,
        match=(
            "inner and outer halves of the far sky.*differ by .* sky scales, the "
            r"inner half the brighter \(.*times the error, more than 3\), more than "
            "the floor of 0.05 sky scales: light of the galaxy"
        ),
    ):
        resolve_cutout(opened, target, mode="auto")


def test_the_far_sky_stops_only_on_a_brighter_inner_half_beyond_the_floor() -> None:
    sky = ReferenceSky(
        radius=100.0,
        plane=(0.0, 0.0, 0.0),
        error=0.01,
        scale=2.0,
        pixels=20_000,
        inner_minus_outer=0.0,
        inner_outer_error=0.01,
    )
    floor = FAR_SKY_FLOOR * sky.scale

    # The inner half brighter beyond the errors and the floor: the light of
    # the galaxy reaches the far sky, and the stage stops.
    bright = replace(sky, inner_minus_outer=2.0 * floor)

    assert bright.inner_half_brighter

    with pytest.raises(
        ValueError, match="inner half the brighter.*more than the floor.*the galaxy"
    ):
        cutout_module._check_far_sky(bright, 100.0, "")

    # Within the floor: the stage goes on and warns.
    faint = replace(sky, inner_minus_outer=0.5 * floor)
    warning = cutout_module._check_far_sky(faint, 100.0, "")

    assert not faint.consistent and not faint.inner_half_brighter
    assert faint.difference_in_scales == pytest.approx(0.5 * FAR_SKY_FLOOR)
    assert "below the floor of 0.05 sky scales" in warning
    assert "radii may come out slightly small" in warning

    # The outer half brighter, however much: a sky that is not a plane or a
    # neighbour near the edges, warned, not a stop.
    outer = replace(sky, inner_minus_outer=-4.0 * floor)
    warning = cutout_module._check_far_sky(outer, 100.0, "")

    assert not outer.consistent and not outer.inner_half_brighter
    assert "the outer half the brighter" in warning
    assert "not a plane" in warning and "data.mask_path" in warning

    # Within the errors: no warning, however large the difference in sky scales.
    wide = replace(sky, inner_minus_outer=2.0 * floor, inner_outer_error=floor)

    assert wide.consistent and not wide.inner_half_brighter
    assert cutout_module._check_far_sky(wide, 100.0, "") is None


def test_a_faint_difference_of_the_far_sky_is_warned_and_recorded(
    tmp_path, monkeypatch
) -> None:
    # Halves that differ beyond their errors but within the floor: the stage
    # measures the galaxy against that far sky and says so.
    measure = cutout_module.reference_sky

    def faint(image, masked, ellipse, **keywords):
        reference = measure(image, masked, ellipse, **keywords)

        return replace(
            reference,
            inner_minus_outer=0.6 * FAR_SKY_FLOOR * reference.scale,
            inner_outer_error=0.05 * FAR_SKY_FLOOR * reference.scale,
        )

    monkeypatch.setattr(cutout_module, "reference_sky", faint)
    opened, target = _inputs(tmp_path, _galaxy())

    cutout = resolve_cutout(opened, target, mode="auto")
    far_sky = cutout.record["far_sky"]

    assert far_sky["consistent"] is False
    assert far_sky["inner_half_brighter"] is False
    assert far_sky["difference_in_sky_scales"] == pytest.approx(0.6 * FAR_SKY_FLOOR)
    assert far_sky["floor_in_sky_scales"] == FAR_SKY_FLOOR
    assert cutout.record["rule"]["far_sky_floor_sky_scales"] == FAR_SKY_FLOOR
    assert sum("below the floor" in warning for warning in cutout.warnings) == 1
    assert cutout.record["warnings"] == list(cutout.warnings)


def test_a_far_sky_without_enough_pixels_stops(tmp_path) -> None:
    image = _galaxy()
    radius, _ = Ellipse(x0=CENTRE[0], y0=CENTRE[1], q=0.8, theta=0.4).coordinates(
        image.shape
    )
    # No data beyond the ellipse of 250 pixels, which leaves the far sky only
    # slivers.
    image[radius > 250.0] = np.nan
    opened, target = _inputs(tmp_path, image)

    with pytest.raises(
        ValueError,
        match=f"The far sky.*fewer than the {MINIMUM_REFERENCE_PIXELS} that its plane",
    ):
        resolve_cutout(opened, target, mode="auto")


def test_a_far_sky_without_scatter_or_directions_stops() -> None:
    flat = ReferenceSky(
        radius=100.0,
        plane=(0.0, 0.0, 0.0),
        error=0.0,
        scale=0.0,
        pixels=20_000,
        inner_minus_outer=0.0,
        inner_outer_error=0.0,
    )

    with pytest.raises(ValueError, match="no scatter about its plane"):
        cutout_module._check_far_sky(flat, 100.0, "")

    with pytest.raises(ValueError, match="enough directions"):
        cutout_module._check_far_sky(
            replace(flat, scale=1.0, inner_outer_error=math.nan), 100.0, ""
        )


def test_a_noise_region_with_too_few_pixels_stops(tmp_path) -> None:
    shape = (301, 301)
    centre = (150.27, 149.87)
    opened, target = _inputs(
        tmp_path, _sersic(shape, *centre) + _noise(shape, 5), centre
    )

    with pytest.raises(
        ValueError,
        match=f"The noise region.*fewer than the {MINIMUM_NOISE_PIXELS} that the sky",
    ):
        resolve_cutout(opened, target, mode="auto")


def test_a_target_on_the_edge_of_the_image_stops(tmp_path) -> None:
    edge = (-0.4, 300.2)
    shape = (601, 601)
    opened, target = _inputs(tmp_path, _sersic(shape, *edge) + _noise(shape, 2), edge)

    with pytest.raises(
        ValueError, match=r"No annulus about the target position \(-0.4, 300.2\)"
    ) as stop:
        resolve_cutout(opened, target, mode="auto")

    assert "(0.0 % of its pixels hold no data)" in str(stop.value)
    assert "with a curated mask (data.mask_path)." in str(stop.value)


def _split_disc_inputs(tmp_path: Path):
    """Write, open and check a flat disc of 1.5 sky scales and 105 pixels, whose
    noise the deblending splits into many segments."""
    shape = (601, 601)
    rows, columns = np.indices(shape)
    disc = np.where(np.hypot(columns - CENTRE[0], rows - CENTRE[1]) <= 105.0, 1.5, 0.0)

    return _inputs(tmp_path, disc + _noise(shape, 3))


def _split_disc(tmp_path: Path, **rules):
    """Return the cutout of that flat disc, with the rules of the stage unless
    ``rules`` names others."""
    opened, target = _split_disc_inputs(tmp_path)

    return resolve_cutout(opened, target, mode="auto", **rules)


def test_the_radii_of_a_split_galaxy_follow_its_light(tmp_path) -> None:
    cutout = _split_disc(tmp_path)

    assert len(cutout.release.siblings) >= 10
    assert cutout.cutout_radius == pytest.approx(105.0, abs=6.0)
    assert cutout.noise_radius == pytest.approx(105.0, abs=8.0)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "A known limitation of the release of version 4, to be settled before "
        "the fitting mask of the masks stage, which masks the segments that the "
        "release keeps under contaminant_rule 'local_excess', feeds the fits of "
        "the runner: the ellipse of the annuli, kept in both passes, comes from "
        "the small piece of the disc that the deblending keeps as the target "
        "segment, q of about 0.51 for a round disc, and the second pass about "
        "it, with the pieces that the first pass kept out of its level, "
        "releases only 67 of its 109 pieces."
    ),
)
def test_the_pieces_of_a_split_galaxy_stay_in_its_profile(tmp_path) -> None:
    # The pieces hold no source above the light of the disc: all of them should
    # be released, so that the profile keeps them.
    cutout = _split_disc(tmp_path)

    assert len(cutout.release.released_siblings) >= 0.9 * len(cutout.release.siblings)


def test_the_release_reads_the_far_sky_beyond_the_last_complete_annulus(
    tmp_path, monkeypatch
) -> None:
    # The far sky of each ellipse is measured once: the release reads its
    # plane beyond the last complete annulus, the profile its plane and scale.
    # The release of version 2, given explicitly, reads its passes when it is
    # called, and the record of the rule states the rules of that call.
    calls = []
    measure = cutout_module.reference_sky

    def counted(image, masked, ellipse, **keywords):
        calls.append((ellipse, keywords["half_share"]))

        return measure(image, masked, ellipse, **keywords)

    monkeypatch.setattr(cutout_module, "reference_sky", counted)

    for passes in (1, 2):
        monkeypatch.setattr(cutout_module, "RELEASE_PASSES", passes)
        opened, target = _inputs(tmp_path, _galaxy(), name=f"passes_{passes}.fits")
        calls.clear()
        cutout = resolve_cutout(
            opened,
            target,
            mode="auto",
            release_rule=RELEASE_ONE_PASS,
            weight_rule=MEDIAN_WEIGHT,
        )
        ellipses = [ellipse for ellipse, _ in calls]
        level = cutout.record["release"]["level"]

        assert 1 <= len(calls) <= passes
        assert len(set(ellipses)) == len(ellipses)
        assert ellipses[-1] == cutout.ellipse
        assert {share for _, share in calls} == {SECTOR_HALF_SHARE}
        assert cutout.release.passes == passes
        assert cutout.release.sky_radius == cutout.reference.radius
        assert level["first_pass_leaves_out"] == "the other detections"
        assert level["beyond_the_last_complete_annulus"] == "the plane of the far sky"
        assert cutout.record["far_sky"]["compared_sectors"] >= 4
        assert cutout.record["release"]["passes"] == passes
        # Version 4: the rule describes the rules the call takes, not the defaults.
        assert cutout.record["rule"] == rule(RELEASE_ONE_PASS, MEDIAN_WEIGHT)
        assert cutout.record["rule"]["release_passes"] == passes

    assert rule()["far_sky_sector_half_share"] == SECTOR_HALF_SHARE
    assert rule()["release_level_first_pass_leaves_out"] == "the other detections"


# --- The curated mask --------------------------------------------------------------


def _curated(tmp_path: Path, opened, mask, name="mask.fits"):
    """Write a curated mask on the whole image and read it on the opening."""
    path = tmp_path / name
    fits.PrimaryHDU(np.asarray(mask, np.uint8)).writeto(path)

    return read_curated_mask(path, opened, project_root=tmp_path)


def test_the_curated_mask_is_left_out_of_the_detection(tmp_path) -> None:
    # A trail at 60 noise scales across the galaxy (s4:code S4-07), under a
    # curated band: the detection, the release, the ellipse and the radii are
    # those of the same image without the trail.
    image = _galaxy()
    band = np.zeros(image.shape, dtype=bool)
    band[:, 340:346] = True
    trail = image.copy()
    trail[band] += 60.0
    opened_clean, target_clean = _inputs(tmp_path, image, name="clean.fits")
    opened_trail, target_trail = _inputs(tmp_path, trail, name="trail.fits")

    clean = resolve_cutout(
        opened_clean,
        target_clean,
        mode="auto",
        curated=_curated(tmp_path, opened_clean, band, "clean_band.fits"),
    )
    curated = resolve_cutout(
        opened_trail,
        target_trail,
        mode="auto",
        curated=_curated(tmp_path, opened_trail, band, "trail_band.fits"),
    )
    bare = resolve_cutout(opened_trail, target_trail, mode="auto")

    assert np.array_equal(curated.detection.labels, clean.detection.labels)
    assert not np.any(curated.detection.labels[band])
    assert curated.release.kept == clean.release.kept
    assert curated.ellipse == clean.ellipse
    assert curated.cutout_radius == clean.cutout_radius
    assert curated.noise_radius == clean.noise_radius
    assert curated.noise_pixels == clean.noise_pixels
    # Without the mask the trail joins the detection.
    assert np.any(bare.detection.labels[band])
    assert curated.record["curated_mask"]["excluded_pixels"] == int(band.sum())
    assert curated.identity != bare.identity


def test_a_target_on_the_curated_mask_is_named(tmp_path) -> None:
    opened, target = _inputs(tmp_path, _galaxy())
    small = np.zeros(opened.pixels.shape, dtype=bool)
    small[299:302, 299:302] = True
    large = np.zeros(opened.pixels.shape, dtype=bool)
    large[285:316, 285:316] = True

    cutout = resolve_cutout(
        opened, target, mode="auto", curated=_curated(tmp_path, opened, small)
    )

    assert any(
        "lies on a pixel of the curated mask" in item for item in cutout.warnings
    )

    with pytest.raises(ValueError, match="lies on a pixel of the curated mask"):
        resolve_cutout(
            opened,
            target,
            mode="auto",
            curated=_curated(tmp_path, opened, large, "large.fits"),
        )


def test_a_target_on_an_exact_zero_is_named(tmp_path, monkeypatch) -> None:
    # A block of 9 x 9 exact zeros on the centre of the galaxy, as a pipeline
    # zeroes a saturated core: the detection leaves out the pixel of the
    # target position.
    image = _galaxy()
    image[296:305, 296:305] = 0.0
    opened, target = _inputs(tmp_path, image)

    cutout = resolve_cutout(opened, target, mode="auto")
    named = [item for item in cutout.warnings if "lies on an exact zero" in item]

    assert cutout.record["zeros"]["excluded_pixels"] == 81
    assert len(named) == 1
    assert f"({target.column}, {target.row})" in named[0]
    assert "inner radius of the target sources" in named[0]
    assert cutout.record["warnings"] == list(cutout.warnings)

    # When the selection stops, its message names the exact zero as well.
    def stopped(*args, **keywords):
        raise ValueError("No segment lies near the target position.")

    monkeypatch.setattr(cutout_module, "select_target_segment", stopped)

    with pytest.raises(ValueError, match="lies on an exact zero") as stop:
        resolve_cutout(opened, target, mode="auto")

    assert str(stop.value).startswith("No segment lies near the target position. ")


def test_the_curated_mask_must_match_the_opening(tmp_path) -> None:
    opened, target = _inputs(tmp_path, _galaxy())
    region = open_image(
        tmp_path / "image.fits",
        project_root=tmp_path,
        region={"size": 401.0},
        target_position={"x": CENTRE[0], "y": CENTRE[1]},
        pixel_scale=1.0,
    )
    mask = np.zeros(opened.pixels.shape, dtype=bool)
    mask[:, :3] = True
    other = _curated(tmp_path, region, mask)

    with pytest.raises(ValueError, match="another working region"):
        resolve_cutout(opened, target, mode="auto", curated=other)

    with pytest.raises(TypeError, match="CuratedMask"):
        resolve_cutout(opened, target, mode="auto", curated=mask)


def test_the_configuration_and_the_curated_mask_must_agree(tmp_path) -> None:
    opened, target = _inputs(tmp_path, _galaxy())
    mask = np.zeros(opened.pixels.shape, dtype=bool)
    mask[:, :3] = True
    curated = _curated(tmp_path, opened, mask)
    declared = _config()
    declared["data"]["mask_path"] = "mask.fits"

    with pytest.raises(ValueError, match="declares a curated mask"):
        cutout_from_settings(read_preparation_settings(declared), opened, target)

    with pytest.raises(ValueError, match="declares none"):
        cutout_from_settings(
            read_preparation_settings(_config()), opened, target, curated
        )

    cutout = cutout_from_settings(
        read_preparation_settings(declared), opened, target, curated
    )

    assert cutout.curated is curated
    assert cutout.record["curated_mask"]["excluded_pixels"] == int(mask.sum())


# --- The noise, the zeros, the target sources and the PSF --------------------------


def test_an_image_without_noise_stops_with_the_remedy(tmp_path) -> None:
    # Mocks without noise. On a sky of zero the far sky holds the smooth wings
    # of an exponential galaxy, which the check of the far sky sees. With a
    # sky of 10 added, those wings fall below the precision of the pixels
    # beyond about 90 pixels: the detection of one pass takes the light of the
    # galaxy for scatter, and the far sky has none about its plane beyond the
    # rounding of its values. A flat image gives the detection no scatter at
    # all. The wings of a galaxy of index 4 reach the far sky.
    shape = (601, 601)
    exponential = _sersic(shape, *CENTRE)
    index_4 = _sersic(shape, *CENTRE, re=50.0, n=4.0, q=0.67, theta=0.5)
    remedy = re.escape("The image holds no noise: add noise to the mock.")
    far_sky = (
        f"^{remedy} In the far sky beyond .* pixels from the target position, the "
        r"scatter between horizontally adjacent pixels.* below 0\.1: that scale "
        "measures smooth light, not noise"
    )
    constant = (
        f"^{remedy} The far sky beyond .* pixels from the target position has no "
        "scatter about its plane"
    )
    detection = f"^{remedy} The detection finds no scatter about the sky plane"
    # A larger exponential leaves its faint wings in the far sky in steps of
    # the precision of the pixels, so that most neighbours are equal.
    quantized = (
        r"^The image is quantized more coarsely than its noise\..* A mock "
        "without noise stops here too.*add noise to the mock"
    )

    for name, image, message in (
        ("exponential.fits", exponential, far_sky),
        ("exponential_on_sky.fits", exponential + 10.0, constant),
        ("flat.fits", np.full(shape, 10.0), detection),
        ("index_4_on_sky.fits", index_4 + 10.0, far_sky),
        (
            "exponential_30_on_sky.fits",
            _sersic(shape, *CENTRE, re=30.0) + 10.0,
            quantized,
        ),
    ):
        opened, target = _inputs(tmp_path, image, name=name)

        with pytest.raises(ValueError, match=message):
            resolve_cutout(opened, target, mode="auto")


def test_white_and_correlated_noise_pass_the_check_of_the_noise(tmp_path) -> None:
    # For stationary noise whose neighbours correlate by rho_1, the scatter
    # between horizontally adjacent pixels over sqrt(2) is sqrt(1 - rho_1)
    # times the scale: 1 for white noise, 0.86 for the correlated noise of
    # the sky tests, far above the limit.
    shape = (601, 601)
    kernel = _smoothing_kernel()
    rho_1 = float(np.sum(kernel[1:] * kernel[:-1]))

    assert rho_1 == pytest.approx(0.254, abs=5e-4)

    for name, noise, correlation in (
        ("white.fits", _noise(shape, 1), 0.0),
        ("correlated.fits", _smoothed_noise(shape, 11), rho_1),
    ):
        opened, target = _inputs(tmp_path, _sersic(shape, *CENTRE) + noise, name=name)

        cutout = resolve_cutout(opened, target, mode="auto")
        check = cutout.record["noise_free_check"]

        assert check["ratio"] >= NOISE_FREE_RATIO
        assert check["ratio"] == pytest.approx(math.sqrt(1.0 - correlation), rel=0.05)
        assert check["ratio"] == pytest.approx(
            check["neighbour_scale"] / check["sky_scale"]
        )
        assert check["sky_scale"] == cutout.reference.scale
        assert check["pairs"] > 0


def test_the_check_of_the_noise_stops_on_smooth_light_and_strong_smoothing() -> None:
    # White noise smoothed by a Gaussian of 3 pixels keeps a ratio of about
    # sqrt(1 - exp(-1/36)) = 0.17; of 8 pixels, about 0.06, below the limit,
    # and the stop names noise correlated over many pixels too. The gradient
    # of a plane shifts every difference alike and changes nothing; a plane
    # without noise leaves no scatter between neighbours.
    shape = (400, 400)
    region = np.ones(shape, dtype=bool)
    white = _noise(shape, 12)
    columns = np.indices(shape)[1]
    check = cutout_module._check_noise(white, region, float(np.std(white)), 150.0)
    tilted = cutout_module._check_noise(
        white + 0.05 * columns, region, float(np.std(white)), 150.0
    )

    assert check["ratio"] == pytest.approx(1.0, abs=0.02)
    assert check["limit"] == NOISE_FREE_RATIO
    assert check["pairs"] == 400 * 399
    assert tilted["ratio"] == pytest.approx(check["ratio"], rel=1e-9)

    smooth = gaussian_filter(white, 3.0)
    expected = math.sqrt(1.0 - math.exp(-1.0 / 36.0))

    assert cutout_module._check_noise(smooth, region, float(np.std(smooth)), 150.0)[
        "ratio"
    ] == pytest.approx(expected, rel=0.1)

    smoother = gaussian_filter(white, 8.0)

    with pytest.raises(ValueError, match=r"below 0\.1: that scale measures smooth"):
        cutout_module._check_noise(smoother, region, float(np.std(smoother)), 150.0)

    with pytest.raises(ValueError, match="correlated over more than about 12 pixels"):
        cutout_module._check_noise(smoother, region, float(np.std(smoother)), 150.0)

    # Poisson counts of 0.3 per pixel: about 60 % of the differences between
    # neighbours are exactly 0 (exp(-0.6) I0(0.6)), so their robust scale is
    # 0 and the stop names the quantization. At 3 counts per pixel about 17 %
    # are, and the check passes.
    rng = np.random.default_rng(12)
    sparse = rng.poisson(0.3, shape).astype(float)
    counts = rng.poisson(3.0, shape).astype(float)

    coarse = "^The image is quantized more coarsely than its noise"

    with pytest.raises(ValueError, match=coarse) as stop:
        cutout_module._check_noise(sparse, region, float(np.std(sparse)), 150.0)

    assert "between horizontally adjacent pixels are exactly 0" in str(stop.value)
    assert "holds no noise" not in str(stop.value)

    passed = cutout_module._check_noise(counts, region, float(np.std(counts)), 150.0)

    assert passed["ratio"] >= NOISE_FREE_RATIO
    assert passed["zero_differences"] < 0.5
    assert check["zero_differences"] == 0.0

    with pytest.raises(ValueError, match="holds no noise.*below 0.1"):
        cutout_module._check_noise(0.05 * columns, region, 1.0, 150.0)

    # A scale within the rounding of the values of the far sky is none: a
    # constant far sky leaves its plane only that rounding.
    for scale in (0.0, math.nan, 1e-15):
        with pytest.raises(ValueError, match="holds no noise.*no scatter about"):
            cutout_module._check_noise(white, region, scale, 150.0)

    with pytest.raises(ValueError, match="holds no noise.*no scatter about"):
        cutout_module._check_noise(np.full(shape, 10.0), region, 3.8e-15, 150.0)

    # The floor is the rounding of the values, relative to them: a scale of
    # ten times it is noise and one of half of it is none, and a far sky in
    # units of 1e-30 keeps its ratio.
    floor = np.finfo(float).eps * white.size * float(np.max(np.abs(white)))

    assert cutout_module._check_noise(white, region, 10.0 * floor, 150.0)["ratio"] > 1

    with pytest.raises(ValueError, match="holds no noise.*no scatter about"):
        cutout_module._check_noise(white, region, 0.5 * floor, 150.0)

    tiny = cutout_module._check_noise(
        1e-30 * white, region, 1e-30 * float(np.std(white)), 150.0
    )

    assert tiny["ratio"] == pytest.approx(check["ratio"], rel=1e-9)

    # A far sky of isolated pixels has no neighbours to compare.
    checkerboard = np.indices(shape).sum(axis=0) % 2 == 0

    with pytest.raises(ValueError, match="no two horizontally adjacent pixels"):
        cutout_module._check_noise(white, checkerboard, 1.0, 150.0)


def test_a_lone_target_makes_no_pass_through_the_stage(tmp_path) -> None:
    # At four noise scales the detection finds the galaxy alone: the release
    # has nothing to release, makes no pass and says so, the annuli take the
    # ellipse of the target segment, and the stage measures the radii.
    opened, target = _inputs(tmp_path, _galaxy())

    cutout = resolve_cutout(opened, target, mode="auto", n_sigma=4.0)
    release = cutout.record["release"]

    assert cutout.detection.count == 1
    assert cutout.release.passes == release["passes"] == 0
    assert cutout.release.kept == cutout.release.released == ()
    assert release["level"]["first_pass_leaves_out"].startswith(NO_PASS_MADE)
    assert release["level"]["second_pass_leaves_out"] is None
    assert release["ellipse"]["from"] == "the target segment"
    assert cutout.release.target_sources is not None
    # The rule of the stage still states its two passes, which a lone target
    # does not need.
    assert cutout.record["rule"]["release_passes"] == RELEASE_KEPT_OUT_PASSES
    assert cutout.cutout_radius == pytest.approx(
        _radius_at(CUTOUT_LIGHT_THRESHOLD), rel=0.1
    )
    assert cutout.noise_radius == pytest.approx(
        _radius_at(NOISE_LIGHT_THRESHOLD), rel=0.1
    )


def test_the_zeros_are_left_out_and_count_as_masked(tmp_path, monkeypatch) -> None:
    # Two blocks of 7 x 7 exact zeros in an image stored in floating point,
    # one on the galaxy, 27 to 35 pixels from its centre, one in a corner of
    # the far sky. The detection leaves them out; the far sky, the noise
    # region and the profile leave them out without growing them; and the
    # profile counts them as masked, not as outside the image, so that its
    # annuli are as complete as without any mask.
    image = _galaxy()
    zeros = np.zeros(image.shape, dtype=bool)
    zeros[297:304, 327:334] = True
    zeros[20:27, 20:27] = True
    image[zeros] = 0.0
    calls = []
    profile = cutout_module.elliptical_profile

    def captured(pixels, masked, ellipse, **keywords):
        calls.append((np.array(masked, dtype=bool), keywords))

        return profile(pixels, masked, ellipse, **keywords)

    monkeypatch.setattr(cutout_module, "elliptical_profile", captured)
    opened, target = _inputs(tmp_path, image)

    cutout = resolve_cutout(opened, target, mode="auto")
    ((masked, keywords),) = calls
    labels, ellipse = cutout.detection.labels, cutout.ellipse
    left_out = source_mask(labels, opened.no_data, zeros)
    far = noise_region(left_out, ellipse, cutout.reference.radius)
    without = noise_region(
        source_mask(labels, opened.no_data), ellipse, cutout.reference.radius
    )
    bare = profile(opened.pixels, np.zeros(image.shape, bool), ellipse, **keywords)
    record = cutout.record["zeros"]

    assert record["zeros"] == record["excluded_pixels"] == 98
    assert record["excluded"] is True
    assert np.array_equal(zero_pixels(opened).pixels, zeros)
    assert not np.any(opened.no_data)
    assert np.all(cutout.detection.excluded[zeros])
    assert not np.any(labels[zeros])
    # The far sky: the corner block would lie in it, and its neighbours do.
    assert np.all(without[20:27, 20:27])
    assert not np.any(far & zeros)
    assert np.all(far[27, 20:27]) and np.all(far[20:27, 27])
    assert np.count_nonzero(far) == cutout.record["far_sky"]["pixels_before_clipping"]
    assert cutout.noise_pixels == np.count_nonzero(
        noise_region(left_out, ellipse, cutout.noise_radius)
    )
    assert "the excluded zeros" in cutout.record["noise_region"]["masks"]
    # The profile: the block on the galaxy masked, its neighbours not.
    assert np.all(masked[zeros])
    assert not np.any(masked[296, 327:334]) and not np.any(masked[304, 327:334])
    assert not np.any(keywords["no_data"])
    assert np.array_equal(cutout.profile.in_image, bare.in_image)
    assert np.array_equal(cutout.profile.complete, bare.complete)
    assert not np.any(cutout.profile.enclosed)
    assert cutout.warnings == ()


def test_compact_sources_on_the_target_enter_the_profile_masks(
    tmp_path, monkeypatch
) -> None:
    # A star of 50 sky scales and a FWHM of 2.5 pixels on the disc of a
    # galaxy, 130 pixels from its centre, beyond the inner radius: the star
    # lies inside the target segment, the release finds it as a target
    # source, and the profile and the fitting mask leave out its mask, grown
    # by two widths of a point source (9.42 pixels without a FWHM in the
    # header), not by the 20 pixels of the other sources. With
    # preparation.masking.target_sources false the
    # star stays in the profile.
    shape = (601, 601)
    rows, columns = np.indices(shape)
    x, y = CENTRE[0] + 130.0 * math.cos(1.0), CENTRE[1] + 130.0 * math.sin(1.0)
    width = 2.5 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    star = 50.0 * np.exp(-0.5 * ((columns - x) ** 2 + (rows - y) ** 2) / width**2)
    image = _sersic(shape, *CENTRE, level=50.0, re=40.0) + star + _noise(shape, 21)
    masks = []
    profile = cutout_module.elliptical_profile

    def captured(pixels, masked, ellipse, **keywords):
        masks.append(np.array(masked, dtype=bool))

        return profile(pixels, masked, ellipse, **keywords)

    monkeypatch.setattr(cutout_module, "elliptical_profile", captured)
    opened, target = _inputs(tmp_path, image)

    cutout = resolve_cutout(opened, target, mode="auto")
    off = resolve_cutout(opened, target, mode="auto", target_sources=False)
    sources = cutout.release.target_sources
    (taken,) = [group for group in sources.groups if group["taken"]]
    mask = sources.mask(sources.growth)

    assert sources.growth == TARGET_SOURCE_GROWTH_WIDTHS * sources.w_d
    assert len(masks) == 2
    assert cutout.detection.labels[round(y), round(x)] == cutout.release.target
    assert sources.count == 1
    assert math.hypot(taken["x"] - x, taken["y"] - y) <= 1.0
    assert taken["radius"] > sources.r_in
    assert np.count_nonzero(mask) > 0
    assert np.all(masks[0][mask])
    assert not np.all(masks[0][sources.mask(20.0)])
    excluded = excluded_pixels(opened, cutout)
    made = fitting_mask(cutout, excluded, measure_sky(opened, cutout, excluded))
    assert np.array_equal(made.components["target_sources"], mask[made.slices])
    assert made.record["contaminants"]["target_source_growth"] == sources.growth
    assert cutout.record["release"]["target_sources"]["count"] == 1
    assert off.release.target_sources is None
    assert off.record["release"]["target_sources"] is None
    assert not np.any(masks[1][mask])
    assert off.record["settings"]["target_sources"] is False
    assert off.identity != cutout.identity


def test_the_fwhm_of_the_psf_in_arcseconds_takes_the_pixel_scale(tmp_path) -> None:
    # A FWHM of 0.8 arcsec in the header, over a declared pixel scale of 0.2
    # arcsec, is 4 pixels, which the target sources combine with the width of
    # the smoothing. The same file at another pixel scale gives another FWHM
    # in pixels, and so another identity, with the same pixels and target.
    header = fits.Header()
    header["FWHM"] = (0.8, "FWHM of the PSF")
    header["FWHMUNIT"] = "arcsec"
    opened, target = _inputs(tmp_path, _galaxy(), header=header, pixel_scale=0.2)
    coarse = open_image(tmp_path / "image.fits", project_root=tmp_path, pixel_scale=0.4)
    coarse_target = resolve_target(coarse, {"x": CENTRE[0], "y": CENTRE[1]})

    cutout = resolve_cutout(opened, target, mode="auto")
    other = resolve_cutout(coarse, coarse_target, mode="auto")
    psf = cutout.record["psf_fwhm"]
    smoothing = 2.0 * math.sqrt(2.0 * math.log(2.0)) * SMOOTHING_SIGMA

    assert psf["pixels"] == pytest.approx(4.0)
    assert psf["pixel_scale"] == 0.2
    assert psf["header"]["unit"] == "arcsec"
    assert cutout.release.target_sources.w_header == pytest.approx(
        math.hypot(4.0, smoothing)
    )
    assert other.record["psf_fwhm"]["pixels"] == pytest.approx(2.0)
    assert coarse.image_identity == opened.image_identity
    assert coarse_target.identity == target.identity
    assert other.identity != cutout.identity
    assert cutout.identity == _identity(cutout, opened, target)


@pytest.mark.parametrize(
    ("cards", "settings", "pixels", "why"),
    [
        ([("FWHM", 4.0, "FWHM of the PSF in pixels")], {}, 4.0, "in pixels."),
        ([("FWHM", 0.8, "FWHM of the PSF")], {}, None, "its reading is ambiguous"),
        ([], {}, None, "its reading is missing"),
        (
            [("FWHM", 0.8, "FWHM of the PSF"), ("FWHMUNIT", "arcsec", None)],
            {},
            None,
            "no pixel scale to convert it: declare data.pixel_scale",
        ),
        (
            [("FWHM", 0.0, "FWHM of the PSF in pixels")],
            {},
            None,
            "not a finite positive number",
        ),
        (
            [("FWHM", -0.8, "FWHM of the PSF"), ("FWHMUNIT", "arcsec", None)],
            {"pixel_scale": 0.2},
            None,
            "not a finite positive number",
        ),
    ],
)
def test_the_fwhm_of_the_psf_is_taken_only_from_a_usable_reading(
    tmp_path, cards, settings, pixels, why
) -> None:
    header = fits.Header()

    for key, value, comment in cards:
        header[key] = value if comment is None else (value, comment)

    image = np.random.default_rng(0).normal(0.0, 1.0, (101, 101))
    opened, _ = _inputs(tmp_path, image, (50.0, 50.0), header=header, **settings)

    psf = opening.psf_fwhm_in_pixels(opened)

    assert psf["pixels"] == pixels
    assert why in psf["why"]
    assert psf["header"] == opened.reading["psf_fwhm"].as_dict()


def test_the_warnings_of_the_threshold_and_of_the_zeros_are_kept(
    tmp_path, monkeypatch
) -> None:
    # A detection of two passes warns when its threshold could not be
    # measured on the sky alone, the zeros when they cannot be told from
    # data: the stage keeps both, in that order, after those of the target
    # segment.
    find, zeros_of = cutout_module.detect, cutout_module.zero_pixels
    monkeypatch.setattr(
        cutout_module,
        "detect",
        lambda image, **keywords: replace(
            find(image, **keywords), threshold_warning="The threshold warns."
        ),
    )
    monkeypatch.setattr(
        cutout_module,
        "zero_pixels",
        lambda opened: replace(zeros_of(opened), warning="The zeros warn."),
    )
    opened, target = _inputs(tmp_path, _galaxy())

    cutout = resolve_cutout(opened, target, mode="auto")

    assert cutout.warnings == ("The threshold warns.", "The zeros warn.")
    assert cutout.record["warnings"] == list(cutout.warnings)
    assert cutout.record["zeros"]["warning"] == "The zeros warn."
    assert cutout.record["detection"]["threshold_measurement"]["warning"] == (
        "The threshold warns."
    )


# --- Warnings, settings, identity and record ---------------------------------------


def test_the_warnings_of_the_target_segment_are_kept(tmp_path) -> None:
    shape = (601, 601)
    rows, columns = np.indices(shape)
    blob = 8.0 * np.exp(-0.5 * ((columns - 300.0) ** 2 + (rows - 300.0) ** 2) / 4.0)
    opened, target = _inputs(tmp_path, blob + _noise(shape, 6), (309.0, 300.0))

    cutout = resolve_cutout(opened, target, mode="auto")

    assert not cutout.selection.on_source
    assert len(cutout.warnings) == 1
    assert "No source was detected at the target position" in cutout.warnings[0]
    assert cutout.record["target_segment"]["on_source"] is False


def _config(**cutout) -> dict:
    return {
        "object": {"name": "galaxy"},
        "data": {"image_path": "image.fits", "cutout": {"mode": "auto", **cutout}},
        "outputs": {"root": "runs"},
    }


def test_a_declared_initial_factor_has_no_effect_and_is_warned(tmp_path) -> None:
    opened, target = _inputs(tmp_path, _galaxy())

    plain = cutout_from_settings(read_preparation_settings(_config()), opened, target)
    declared = cutout_from_settings(
        read_preparation_settings(_config(initial_factor=4.0)), opened, target
    )

    assert plain.warnings == ()
    assert declared.bounds == plain.bounds
    assert declared.noise_radius == plain.noise_radius
    assert declared.warnings == (
        "data.cutout.initial_factor has no effect: the automatic cutout follows the "
        "light of the galaxy, measured once on the working region, with no "
        "preliminary cutout. Remove it from the configuration; a later version will "
        "refuse it.",
    )
    assert declared.record["without_effect"] == ["data.cutout.initial_factor"]
    assert declared.identity != plain.identity


def test_the_settings_of_a_configuration_reach_the_stage(tmp_path) -> None:
    opened, target = _inputs(tmp_path, _galaxy())
    config = _config(light_threshold=3.0, sky_margin=10.0)
    config["preparation"] = {
        "noise": {"light_threshold": 1.0},
        "detection": {"n_sigma": 4.0},
        "masking": {"target_sources": False},
    }

    cutout = cutout_from_settings(read_preparation_settings(config), opened, target)
    direct = resolve_cutout(
        opened,
        target,
        mode="auto",
        cutout_threshold=3.0,
        noise_threshold=1.0,
        sky_margin=10.0,
        n_sigma=4.0,
        target_sources=False,
    )

    assert cutout.identity == direct.identity
    assert cutout.record["settings"]["cutout_threshold"] == 3.0
    assert cutout.record["settings"]["noise_threshold"] == 1.0
    assert cutout.record["settings"]["sky_margin"] == 10.0
    assert cutout.record["settings"]["target_sources"] is False
    assert cutout.record["detection"]["settings"]["n_sigma"] == 4.0
    assert cutout.release.target_sources is None


def test_the_identity_follows_the_settings_the_target_and_the_pixels(
    tmp_path,
) -> None:
    image = _galaxy()
    opened, target = _inputs(tmp_path, image)
    first = resolve_cutout(opened, target, mode="auto")
    other, other_target = _inputs(tmp_path, image + 0.01, name="other.fits")
    moved = resolve_target(opened, {"x": 300.0, "y": 300.0})

    assert resolve_cutout(opened, target, mode="auto").identity == first.identity
    assert (
        resolve_cutout(opened, target, mode="auto", noise_threshold=0.2).identity
        != first.identity
    )
    assert (
        resolve_cutout(opened, target, mode="auto", sky_margin=10.0).identity
        != first.identity
    )
    assert resolve_cutout(opened, moved, mode="auto").identity != first.identity
    assert resolve_cutout(other, other_target, mode="auto").identity != first.identity


def test_the_record_is_json_and_the_product_round_trips(tmp_path) -> None:
    opened, target = _inputs(tmp_path, _galaxy())
    cutout = resolve_cutout(opened, target, mode="auto")

    record = json.loads(json.dumps(dict(cutout.record)))

    assert record["stage"] == CUTOUT_STAGE
    assert record["mode"] == "auto"
    assert record["cutout"]["bounds"] == cutout.bounds
    assert record["radii"]["cutout"]["radius"] == cutout.cutout_radius
    assert record["radii"]["noise"]["radius"] == cutout.noise_radius
    assert record["noise_region"]["pixels"] == cutout.noise_pixels
    assert record["noise_region"]["minimum"] == MINIMUM_NOISE_PIXELS
    assert record["far_sky"]["consistent"] is True
    assert record["rule"] == rule()
    assert record["limitations"] == [
        FAR_SKY_LIMITATION,
        RELEASE_LIMITATION,
        AUTOMATIC_CUTOUT_LIMITATION,
    ]
    assert record["release"] == json.loads(json.dumps(cutout.release.as_dict()))
    assert record["curated_mask"] is None
    assert record["image_identity"] == opened.image_identity
    assert record["target_identity"] == target.identity
    # The zeros, the FWHM of the PSF, the check that the image holds noise and
    # the measurement of the threshold of the detection.
    assert record["zeros"] == json.loads(json.dumps(zero_pixels(opened).as_dict()))
    assert record["zeros"]["excluded_pixels"] == 0
    assert record["psf_fwhm"]["pixels"] is None
    assert "no usable FWHM" in record["psf_fwhm"]["why"]
    assert set(record["noise_free_check"]) == {
        "ratio",
        "limit",
        "neighbour_scale",
        "sky_scale",
        "pairs",
        "zero_differences",
        "rule",
    }
    assert record["noise_free_check"]["limit"] == NOISE_FREE_RATIO
    assert record["noise_free_check"]["ratio"] >= NOISE_FREE_RATIO
    assert record["detection"]["threshold_measurement"] == json.loads(
        json.dumps(cutout.detection.threshold_record())
    )
    assert record["detection"]["settings"]["threshold_passes"] == (
        DETECTION_THRESHOLD_PASSES
    )

    store = ProductStore(tmp_path / "products")
    store.save(cutout.product())
    loaded = store.load(CUTOUT_STAGE, identity=cutout.identity)

    assert json.loads(json.dumps(dict(loaded.record))) == record
    assert np.array_equal(loaded.images["segments"], cutout.detection.labels)
    assert np.array_equal(loaded.arrays["profile_fit"], cutout.fitted, equal_nan=True)
    assert np.array_equal(loaded.arrays["profile_complete"], cutout.profile.complete)


def _identity(
    cutout,
    opened,
    target,
    release_rule=RELEASE_KEPT_OUT,
    weight_rule=CALIBRATED_ERROR,
) -> str:
    """Return the identity that the stage states for ``cutout``: its settings,
    the rule of its call, the FWHM of the PSF it took, in pixels, and the name
    of each rule of the call other than the stage's."""
    record = cutout.record
    settings = {
        **record["settings"],
        "rule": rule(release_rule, weight_rule),
        "without_effect": list(record["without_effect"]),
        "psf_fwhm_pixels": record["psf_fwhm"]["pixels"],
    }

    if release_rule != RELEASE_KEPT_OUT:
        settings["release_rule"] = release_rule

    if weight_rule != CALIBRATED_ERROR:
        settings["weight_rule"] = weight_rule

    return stage_identity(
        stage=CUTOUT_STAGE,
        version=CUTOUT_VERSION,
        settings=settings,
        upstream={"image": opened.image_identity, "target": target.identity},
    )


def test_the_rules_of_the_stage_enter_the_identity_and_the_record(
    tmp_path, monkeypatch
) -> None:
    # The rules of the stage, given or not, are the default. The galaxy has
    # no sibling, so the second pass that keeps the first ellipse repeats the
    # first pass, and one far sky is measured; each rule of version 2 still
    # makes its own identity, which names it, and the record names both rules,
    # describes them in its rule and says how the weights of the fit were set.
    # The fit and both radii take the rule of the weights of the call.
    calls = []
    measure = cutout_module.reference_sky

    def counted(image, masked, ellipse, **keywords):
        calls.append(ellipse)

        return measure(image, masked, ellipse, **keywords)

    monkeypatch.setattr(cutout_module, "reference_sky", counted)
    weights = []
    fit, radius = cutout_module.monotone_fit, cutout_module.monotone_radius

    def weighed_fit(profile, excess, **keywords):
        weights.append(keywords["weights"])

        return fit(profile, excess, **keywords)

    def weighed_radius(profile, excess, level, **keywords):
        weights.append(keywords["weights"])

        return radius(profile, excess, level, **keywords)

    monkeypatch.setattr(cutout_module, "monotone_fit", weighed_fit)
    monkeypatch.setattr(cutout_module, "monotone_radius", weighed_radius)
    opened, target = _inputs(tmp_path, _galaxy())
    plain = resolve_cutout(opened, target, mode="auto")
    explicit = resolve_cutout(
        opened,
        target,
        mode="auto",
        release_rule=RELEASE_KEPT_OUT,
        weight_rule=CALIBRATED_ERROR,
    )

    assert RELEASE_RULES == (RELEASE_ONE_PASS, RELEASE_KEPT_OUT)
    assert explicit.bounds == plain.bounds
    assert (explicit.cutout_radius, explicit.noise_radius) == (
        plain.cutout_radius,
        plain.noise_radius,
    )
    assert explicit.release.kept == plain.release.kept
    assert explicit.release.released == plain.release.released
    assert explicit.identity == plain.identity
    assert explicit.record == plain.record
    assert "profile_scatter" in plain.product().arrays

    cutouts = {}

    for release_rule in RELEASE_RULES:
        for weight_rule in WEIGHT_RULES:
            calls.clear()
            weights.clear()
            cutout = resolve_cutout(
                opened,
                target,
                mode="auto",
                release_rule=release_rule,
                weight_rule=weight_rule,
            )
            cutouts[release_rule, weight_rule] = cutout

            assert calls == [cutout.ellipse]
            assert weights == [weight_rule] * 3

    assert cutouts[RELEASE_KEPT_OUT, CALIBRATED_ERROR].identity == plain.identity
    assert len({cutout.identity for cutout in cutouts.values()}) == 4
    median = cutouts[RELEASE_ONE_PASS, MEDIAN_WEIGHT]

    for (release_rule, weight_rule), cutout in cutouts.items():
        record = json.loads(json.dumps(dict(cutout.record)))
        _, weighting = fit_errors(cutout.profile, cutout.excess, weights=weight_rule)
        calibrated = weight_rule == CALIBRATED_ERROR
        kept_out = release_rule == RELEASE_KEPT_OUT
        # Without siblings both rules of the release give the same release, so
        # the combinations of one rule of the weights share the profile.
        same_weights = plain if calibrated else median

        assert (record["release_rule"], record["weight_rule"]) == (
            release_rule,
            weight_rule,
        )
        assert record["fit_errors"] == json.loads(json.dumps(weighting))
        assert record["fit_errors"]["rule"] == weight_rule
        # Version 4: the rule describes the rules the call takes, not the defaults.
        assert record["rule"] == json.loads(json.dumps(rule(release_rule, weight_rule)))
        assert cutout.identity == _identity(
            cutout, opened, target, release_rule, weight_rule
        )
        assert cutout.profile.sector_pixels == (
            CALIBRATED_SECTOR_PIXELS if calibrated else MINIMUM_SECTOR_PIXELS
        )
        assert ("profile_scatter" in cutout.product().arrays) == calibrated
        assert cutout.release.passes == (2 if kept_out else 1)
        assert cutout.release.kept_first_ellipse == kept_out
        assert record["release"]["level"]["second_pass_leaves_out"] == (
            FIRST_PASS_MASKS_AND_KEPT if kept_out else None
        )
        assert cutout.ellipse == plain.ellipse
        assert cutout.release.kept == plain.release.kept
        assert cutout.release.released == plain.release.released
        assert np.array_equal(cutout.release.footprint, plain.release.footprint)
        assert np.array_equal(cutout.release.level_mask, plain.release.level_mask)
        assert cutout.bounds == same_weights.bounds
        assert cutout.cutout_radius == same_weights.cutout_radius
        assert cutout.noise_radius == same_weights.noise_radius
        assert np.array_equal(cutout.fitted, same_weights.fitted, equal_nan=True)
        assert np.array_equal(
            cutout.fitted,
            monotone_fit(cutout.profile, cutout.excess, weights=weight_rule),
            equal_nan=True,
        )

    # The call with both rules of version 2 states them, not the stage's.
    stated = median.record["rule"]

    assert stated["release_passes"] == RELEASE_PASSES == 1
    assert stated["release_second_pass_keeps"] is None
    assert stated["release_level_second_pass_leaves_out"] is None
    assert stated["fit_weights"] == MEDIAN_WEIGHT
    assert stated["minimum_sector_pixels"] == MINIMUM_SECTOR_PIXELS
    assert stated["calibration_annuli"] is None
    assert stated != plain.record["rule"]

    # Under the calibrated pixel error the product holds the scatter of the
    # pixels of each annulus.
    cutout = cutouts[RELEASE_KEPT_OUT, CALIBRATED_ERROR]
    store = ProductStore(tmp_path / "products")
    store.save(cutout.product())
    loaded = store.load(CUTOUT_STAGE, identity=cutout.identity)

    assert set(loaded.arrays) == set(median.product().arrays) | {"profile_scatter"}
    assert np.array_equal(
        loaded.arrays["profile_scatter"], cutout.profile.scatter, equal_nan=True
    )


def test_the_stage_is_version_4_by_default(tmp_path, monkeypatch) -> None:
    # Version 4: the detection keeps the threshold of one pass and leaves
    # out the zeros, the release reads the local excess and masks the
    # compact sources on the target, and the far sky must hold noise. As in
    # version 3, the release keeps the ellipse of the target segment in both
    # passes and leaves out of the level of the second the masks of the first
    # and the segments it kept, and the fit weighs each annulus by its
    # calibrated pixel error. No rule name enters the identity, which holds
    # the FWHM of the PSF taken, none here, and the galaxy, without siblings,
    # needs one far sky.
    calls = []
    measure = cutout_module.reference_sky

    def counted(image, masked, ellipse, **keywords):
        calls.append(ellipse)

        return measure(image, masked, ellipse, **keywords)

    monkeypatch.setattr(cutout_module, "reference_sky", counted)
    opened, target = _inputs(tmp_path, _galaxy())

    cutout = resolve_cutout(opened, target, mode="auto")
    record = cutout.record
    release = record["release"]
    product = cutout.product()
    stated = rule()

    assert CUTOUT_VERSION == 4
    assert product.version == 4
    assert record["version"] == 4
    assert cutout.identity == stage_identity(
        stage=CUTOUT_STAGE,
        version=4,
        settings={
            **record["settings"],
            "rule": rule(),
            "without_effect": [],
            "psf_fwhm_pixels": None,
        },
        upstream={"image": opened.image_identity, "target": target.identity},
    )
    assert cutout.identity == _identity(cutout, opened, target)
    assert record["settings"]["target_sources"] is True
    assert cutout.release.target_sources is not None
    assert release["target_sources"] == cutout.release.target_sources.as_dict()
    assert record["detection"]["settings"]["threshold_passes"] == 1
    assert record["detection"]["threshold_measurement"]["rule"] == "one pass"
    assert (record["release_rule"], record["weight_rule"]) == (
        RELEASE_KEPT_OUT,
        CALIBRATED_ERROR,
    )
    assert release["passes"] == 2
    assert release["ellipse"]["from"] == "the target segment, kept in both passes"
    assert release["level"]["second_pass_leaves_out"] == FIRST_PASS_MASKS_AND_KEPT
    assert cutout.release.kept_first_ellipse is True
    assert cutout.profile.sector_pixels == CALIBRATED_SECTOR_PIXELS
    assert np.array_equal(
        product.arrays["profile_scatter"], cutout.profile.scatter, equal_nan=True
    )
    assert record["rule"] == stated
    assert stated["release_passes"] == RELEASE_KEPT_OUT_PASSES == 2
    assert stated["release_level_first_pass_leaves_out"] == "the other detections"
    assert stated["release_second_pass_keeps"] == (
        "the ellipse of the first pass and its far sky"
    )
    assert stated["release_level_second_pass_leaves_out"] == FIRST_PASS_MASKS_AND_KEPT
    assert stated["fit_weights"] == CALIBRATED_ERROR
    assert stated["minimum_sector_pixels"] == CALIBRATED_SECTOR_PIXELS
    assert stated["far_sky_minimum_sector_pixels"] == FAR_SKY_SECTOR_PIXELS
    assert stated["calibration_annuli"] == CALIBRATION_ANNULI
    assert stated["detection_threshold_passes"] == DETECTION_THRESHOLD_PASSES == 1
    assert stated["detection_threshold"].startswith("one pass")
    assert stated["target_source_growth_widths"] == TARGET_SOURCE_GROWTH_WIDTHS == 2
    assert stated["noise_free_ratio"] == NOISE_FREE_RATIO == 0.1
    assert "zeros" in stated["detection_leaves_out"]
    assert "target sources" in stated["profile_masks"]
    assert "local excess" in stated["release_excess"]
    assert stated == rule(RELEASE_KEPT_OUT, CALIBRATED_ERROR)
    assert calls == [cutout.ellipse]


def test_the_default_call_takes_the_rules_of_the_stage(tmp_path) -> None:
    # On the split disc the rules change the release and the radii: the
    # default call is the call with the rules of the stage, bit for bit, and
    # the rules of version 2 release more of its pieces.
    opened, target = _split_disc_inputs(tmp_path)

    plain = resolve_cutout(opened, target, mode="auto")
    explicit = resolve_cutout(
        opened,
        target,
        mode="auto",
        release_rule=RELEASE_KEPT_OUT,
        weight_rule=CALIBRATED_ERROR,
    )
    version_2 = resolve_cutout(
        opened,
        target,
        mode="auto",
        release_rule=RELEASE_ONE_PASS,
        weight_rule=MEDIAN_WEIGHT,
    )
    arrays = plain.product().arrays
    explicit_arrays = explicit.product().arrays
    released = len(plain.release.released_siblings)

    assert explicit.bounds == plain.bounds
    assert (explicit.cutout_radius, explicit.noise_radius) == (
        plain.cutout_radius,
        plain.noise_radius,
    )
    assert explicit.release.kept == plain.release.kept
    assert explicit.release.released == plain.release.released
    assert explicit.identity == plain.identity
    assert explicit.record == plain.record
    assert sorted(explicit_arrays) == sorted(arrays)

    for key, value in arrays.items():
        assert np.array_equal(explicit_arrays[key], value, equal_nan=True), key

    assert len(version_2.release.released_siblings) > released
    assert version_2.noise_radius != plain.noise_radius


VERSION_2_NUMBERS = {
    "galaxy": {
        "bounds": {"xmin": 260, "xmax": 341, "ymin": 260, "ymax": 341},
        "radii": (20.0, 28.0),
        "kept": (1, 2, 4, 5),
        "released": (),
    },
    "split disc": {
        "bounds": {"xmin": 173, "xmax": 428, "ymin": 173, "ymax": 428},
        # Version 4: the release reads the local excess, so the noise radius moves.
        "radii": (106.11493962009101, 117.15946776726959),
        # Version 4: the local excess.
        "kept": (*range(1, 11), 12, 15, 16, 25, 84, 91, 94, 96, 97, *range(99, 111)),
        "released": (
            11,
            13,
            14,
            *range(17, 25),
            *range(26, 55),
            *range(56, 84),
            *range(85, 91),
            92,
            93,
            95,
            98,
        ),
    },
}
"""What the rules of version 2 measure on the galaxy of ``_galaxy()`` and on the
split disc of ``_split_disc``: the bounds, the radii of the cutout and of the
noise region, and the kept and released segments."""


@pytest.mark.parametrize("scene", sorted(VERSION_2_NUMBERS))
def test_the_rules_of_version_2_keep_their_numbers(tmp_path, scene) -> None:
    # The integers are exact. The radii are pinned to a relative 1e-9, not to
    # the last bit, since another platform or library version may round them
    # differently.
    rules = {"release_rule": RELEASE_ONE_PASS, "weight_rule": MEDIAN_WEIGHT}

    if scene == "galaxy":
        opened, target = _inputs(tmp_path, _galaxy())
        cutout = resolve_cutout(opened, target, mode="auto", **rules)
    else:
        cutout = _split_disc(tmp_path, **rules)

    expected = VERSION_2_NUMBERS[scene]
    cutout_radius, noise_radius = expected["radii"]

    assert cutout.bounds == expected["bounds"]
    assert cutout.cutout_radius == pytest.approx(cutout_radius, rel=1e-9, abs=0)
    assert cutout.noise_radius == pytest.approx(noise_radius, rel=1e-9, abs=0)
    assert cutout.release.kept == expected["kept"]
    assert cutout.release.released == expected["released"]


@pytest.mark.parametrize(
    ("rules", "message"),
    [
        ({"release_rule": "two passes"}, "rule of the release is one of"),
        ({"release_rule": None}, "rule of the release is one of"),
        ({"release_rule": RELEASE_RULES}, "rule of the release is one of"),
        ({"weight_rule": "the mean weight"}, "weights of the fit is one of"),
        ({"weight_rule": RELEASE_ONE_PASS}, "weights of the fit is one of"),
    ],
)
def test_an_unknown_rule_of_the_stage_is_refused(tmp_path, rules, message) -> None:
    image = np.random.default_rng(0).normal(0.0, 1.0, (101, 101))
    opened, target = _inputs(tmp_path, image, (50.0, 50.0))

    with pytest.raises(ValueError, match=message):
        resolve_cutout(opened, target, mode="auto", **rules)

    with pytest.raises(ValueError, match=message):
        rule(**rules)


def test_the_stage_takes_the_products_of_the_opening_and_the_target(
    tmp_path,
) -> None:
    opened, target = _inputs(tmp_path, _galaxy())
    other, _ = _inputs(tmp_path, _galaxy(seed=9), name="other.fits")

    with pytest.raises(TypeError, match="OpenedObservation"):
        resolve_cutout(object(), target, mode="auto")

    with pytest.raises(TypeError, match="Target"):
        resolve_cutout(opened, {"x": 300.0, "y": 300.0}, mode="auto")

    with pytest.raises(ValueError, match="other pixels"):
        resolve_cutout(other, target, mode="auto")


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"mode": "half"}, "'auto' or 'fixed'"),
        ({"mode": "fixed"}, "needs data.cutout.size"),
        ({"mode": "fixed", "size": 0}, "size must be null or a positive integer"),
        ({"mode": "fixed", "size": 201.0}, "size must be null or a positive integer"),
        ({"mode": "auto", "min_size": True}, "min_size must be null"),
        ({"mode": "auto", "min_size": 301, "max_size": 201}, "must not exceed"),
        ({"mode": "auto", "sky_margin": -1.0}, "at least 0 pixels"),
        ({"mode": "auto", "sky_margin": math.nan}, "finite number"),
        ({"mode": "auto", "cutout_threshold": 0.0}, "greater than 0"),
        ({"mode": "auto", "noise_threshold": math.inf}, "finite number"),
        ({"mode": "auto", "noise_threshold": True}, "finite number"),
        ({"mode": "auto", "n_sigma": 0.0}, "n_sigma"),
        ({"mode": "auto", "n_pixels": 2.5}, "n_pixels"),
        ({"mode": "auto", "target_sources": "yes"}, "target_sources must be true"),
        ({"mode": "auto", "target_sources": None}, "target_sources must be true"),
        ({"mode": "auto", "without_effect": ("data.cutout.size",)}, "must be among"),
        ({"mode": "auto", "without_effect": "data.cutout.initial_factor"}, "string"),
    ],
)
def test_invalid_settings_are_refused(tmp_path, settings, message) -> None:
    image = np.random.default_rng(0).normal(0.0, 1.0, (101, 101))
    opened, target = _inputs(tmp_path, image, (50.0, 50.0))

    with pytest.raises(ValueError, match=message):
        resolve_cutout(opened, target, **settings)


# --- The acceptance -----------------------------------------------------------------


def test_the_radii_meet_their_thresholds_and_do_not_follow_the_side(tmp_path) -> None:
    """A Sérsic galaxy of index 4 and axis ratio 0.67 on a sky gradient.

    The light of the galaxy at each measured radius lies within 0.67 and 1.5
    times its threshold, and the radii measured on stamps of 1013, 1201 and
    1451 pixels about the galaxy differ by at most 5 per cent.
    """
    big = 1451
    middle = (big - 1) / 2.0
    shape = (big, big)
    rows, columns = np.indices(shape, dtype=float)
    galaxy = _sersic(
        shape, middle + 0.27, middle - 0.13, re=50.0, n=4.0, q=0.67, theta=0.5
    )
    sky = 3.6e-4 * (columns - middle) - 1.6e-4 * (rows - middle)
    image = galaxy + sky + _noise(shape, 7, correlated=True)
    radii: dict[str, list[float]] = {"cutout": [], "noise": []}

    for side in (1451, 1201, 1013):
        start = (big - side) // 2
        window = (slice(start, start + side), slice(start, start + side))
        position = (middle + 0.27 - start, middle - 0.13 - start)
        opened, target = _inputs(
            tmp_path, image[window], position, name=f"stamp_{side}.fits"
        )

        cutout = resolve_cutout(opened, target, mode="auto")
        truth = elliptical_profile(
            galaxy[window], np.zeros((side, side), bool), cutout.ellipse
        )

        for name, radius, threshold in (
            ("cutout", cutout.cutout_radius, CUTOUT_LIGHT_THRESHOLD),
            ("noise", cutout.noise_radius, NOISE_LIGHT_THRESHOLD),
        ):
            index = int(np.searchsorted(truth.inner, radius, side="right")) - 1

            assert 0.67 * threshold <= truth.value[index] <= 1.5 * threshold
            radii[name].append(radius)

    for values in radii.values():
        assert (max(values) - min(values)) / float(np.median(values)) <= 0.05
