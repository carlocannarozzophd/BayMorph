"""The PSF of an image from its stars: the build of the way from the stars.

The tests place exact effective PSFs, Moffat profiles of index 2.5 seen
through square pixels (the ``psf_reference`` fixture of ``tests/conftest.py``),
in star fields, or cut them directly into the windows of the regression, with
Gaussian noise of the sky and of the light through a gain. They check:

- without noise, the cube equals the exact cube within the error of the
  quadratic model in the phase, its kernels hold no negative value to set to
  zero, and the empirical PSF builder gives the same cube for the same stars,
  a parity test;
- the geometries of the phases that leave the phase quadratic undetermined
  are refused by the inflation of the variance or the spread of the phases;
  the inflation of an ideal uniform design has its known values, and the
  variance of the kernel summed over the core is the square of its standard
  deviation;
- the stars of the 16 members of a drizzled tile, with a scatter of 2 per cent
  in their sizes, are not dropped by the clipping; a cosmic ray beside the star
  of the highest leverage, or at the edge of the core of any star, is clipped
  or the field refused as it is without the ray, never left silently in the
  kernel, and it barely moves the bounded score of the floor; after the
  clipping the floor and the flux of a star with a ray, in its core or beyond
  it, are those of the field without the rays; a ray beyond the core of the
  brightest star is flagged on that star and on no other; a pixel with fewer
  than eight stars left, or a residual that is not defined, is not tested,
  and the record lists it;
- the floor follows the scatter of the sizes; a dominant star is held to its
  floor; too few effective stars, a footprint smaller than the blend radius
  and a width outside the rendering domain stop the build, each with its
  record;
- the identity, the bootstrap interval of the floor with the correlation of
  the noise it draws, the profile of the stars with its azimuthal modes and
  the correlation of the noise, the settings, whose noise correlation must be
  declared, the arguments, and a build at the default support.
"""

from __future__ import annotations

import json
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import integrate, ndimage, stats

import baymorph.preparation.psf.builder as builder
import baymorph.preparation.psf.domain as domain
import baymorph.preparation.psf.from_file as from_file
from baymorph.pipeline.empirical_psf_builder import (
    BuilderSettings,
    build_empirical_psf,
    subpixel_kernels,
)
from baymorph.preparation.psf import (
    DEFAULT_SUPPORT,
    PSFStageError,
    StarSelection,
    StarSelectionSettings,
    StarsBuild,
    StarsBuildSettings,
    build_psf_from_stars,
    psf_from_product,
    select_psf_stars,
    star_profile,
)
from baymorph.preparation.psf.builder import StarsFit
from baymorph.preparation.psf.from_file import wings_rule
from baymorph.preparation.psf.product import checks_rule
from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR

SUPPORT = 41
"""Side of the kernels of most tests, in pixels."""

SKY = 1000.0
"""Level of the sky of the star fields."""

FREE = 31.0
"""Radius, in pixels, about every star of the fields without noise inside
which the image holds no noise: the windows and the wings of the stars are
exact, and only their far sky rings hold noise."""

RING = {"sky_inner_radius": FREE + 1.0, "sky_outer_radius": FREE + 16.0}
"""The sky rings of the fields without noise, beyond ``FREE``."""

HALF = 12
"""Half-size of the windows cut directly for the regression, in pixels."""

GAIN = 16.0
"""Gain of the noise of the light in the fields with noise."""

TILE = [973, 100, 30, 349, 137, 960, 59, 34, 411, 826, 870, 212, 139, 627, 1069, 411]
"""Peak signal-to-noise ratios of 16 stars of a drizzled tile of the Advanced
Camera for Surveys, in units of the noise of the sky."""

TEN = [30, 34, 100, 139, 349, 411, 411, 826, 870, 960]
"""Peak signal-to-noise ratios of the ten stars about one galaxy of the same
tile."""

OPEN = StarsBuildSettings(
    support=SUPPORT,
    gain=GAIN,
    gain_source="the tests",
    noise_correlation=None,
    floor_bootstrap=0,
    max_leverage=1.0,
    max_vif=1.0e12,
    min_effective_stars=1.0,
    min_phase_spread=0.0,
    sky_inner_radius=30.0,
    sky_outer_radius=45.0,
)
"""Settings that refuse no geometry, to measure the clipping alone."""

DEFAULT = StarsBuildSettings(
    support=SUPPORT,
    gain=GAIN,
    gain_source="the tests",
    noise_correlation=None,
    floor_bootstrap=0,
    sky_inner_radius=30.0,
    sky_outer_radius=45.0,
)
"""The default bounds of the regression, at the support of these tests."""

GRID = (np.arange(5) + 0.5) / 5 - 0.5
"""Five phases per axis at the centres of five equal cells of [-1/2, 1/2)."""


# --- Helpers ----------------------------------------------------------------------


def _samples(psf_reference, transfer, shifts, *, size, period, aliases):
    """Return exact samples of an effective PSF at the given shifts."""
    return psf_reference.samples(
        psf_reference.with_pixel(transfer),
        step=1.0,
        size=size,
        shifts=shifts,
        aliases=aliases,
        period=period,
    )


def _place(psf_reference, shape, stars, *, size=41, period=128, aliases=1):
    """Return the light of stars ``(x, y, flux, transfer)`` on an image."""
    light = np.zeros(shape)
    half = size // 2

    for x, y, flux, transfer in stars:
        column, row = int(math.floor(x + 0.5)), int(math.floor(y + 0.5))
        stamp = _samples(
            psf_reference,
            transfer,
            [(column - x, row - y)],
            size=size,
            period=period,
            aliases=aliases,
        )[0]
        light[row - half : row + half + 1, column - half : column + half + 1] += (
            flux * stamp
        )

    return light


def _labels(light, threshold):
    """Return the connected areas of the light above ``threshold``."""
    labels, _ = ndimage.label(light > threshold)

    return labels.astype(np.int32)


def _select(image, labels, excluded, *, scale, **changes):
    """Select every star of a field, without the point-source screen."""
    settings = StarSelectionSettings(
        **{"screen": "none", "edge_margin": 20, "min_peak_sigma": 5.0, **changes}
    )

    return select_psf_stars(
        image,
        labels=labels,
        excluded=excluded,
        sky_level=SKY,
        sky_scale=scale,
        target=(image.shape[1] / 2.0, image.shape[0] / 2.0),
        saturation_limit=SKY + 1.0e12,
        settings=settings,
    )


def _windows(psf_reference, peaks, phases, rng, *, tau=0.0, fwhm=2.8):
    """Return the windows less the sky of stars of the given peaks.

    Each star is the exact effective PSF at its phase, dilated by
    ``exp(N(0, tau))``, of peak ``peaks[i]`` at the zero phase in units of a
    sky noise of 1, with Gaussian noise of variance ``1 + light / GAIN``.
    """
    count = len(peaks)
    side = 2 * HALF + 1
    sizes = rng.normal(0.0, tau, count) if tau > 0.0 else np.zeros(count)
    peak = _samples(
        psf_reference,
        psf_reference.moffat(fwhm),
        [(0.0, 0.0)],
        size=side,
        period=64,
        aliases=1,
    )[0].max()
    light = np.empty((count, side, side))

    for index in range(count):
        light[index] = (peaks[index] / peak) * _samples(
            psf_reference,
            psf_reference.moffat(fwhm * math.exp(sizes[index])),
            [tuple(phases[index])],
            size=side,
            period=64,
            aliases=1,
        )[0]

    noise = np.sqrt(1.0 + np.clip(light, 0.0, None) / GAIN)

    return light + rng.normal(size=light.shape) * noise


def _core_fit(windows, phases, settings):
    """Run the regression of the core on windows less their sky."""
    count = len(windows)
    fluxes = windows.sum(axis=(1, 2))
    values = (windows / fluxes[:, None, None]).reshape(count, -1)
    core = builder._footprint_core(HALF).reshape(-1)
    record: dict = {}
    fit = builder._fit_core(
        values,
        fluxes,
        np.ones(count),
        np.asarray(phases, dtype=float),
        list(range(count)),
        core,
        GAIN,
        settings,
        record,
    )

    return fit, record


def _ray_flagged(record, star, pixel, clip_sigma=5.0):
    """Return whether a pass of the clipping took out a pixel of a star.

    ``pixel`` is the flat index of the pixel in a window of side ``2 HALF +
    1``; the passes list a pixel by its offset ``(dx, dy)`` from the centre.
    """
    side = 2 * HALF + 1
    offset = [pixel % side - HALF, pixel // side - HALF]

    for current in record["runs"]:
        if star not in current["stars"]:
            continue

        position = current["stars"].index(star)

        for done in current.get("clip", {}).get("passes", []):
            for index, dx, dy, z in done["clipped"]:
                if index == position and [dx, dy] == offset and abs(z) > clip_sigma:
                    return True

    return False


def _outcome(windows, phases, settings):
    """Return the regression of windows, or its stop: ``(fit, record, stop)``."""
    try:
        fit, record = _core_fit(windows, phases, settings)
    except PSFStageError as stop:
        return None, stop.record, stop

    return fit, record, None


# --- Fields -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def grid_light(psf_reference):
    """Return 25 stars of unit flux at the 5 x 5 phases of ``GRID``.

    A Moffat profile of 2.8 px before the pixel, the stars 85 px apart; the
    result holds the light, the centres and the mask of the pixels farther
    than ``FREE`` from every star.
    """
    spacing = 85
    centres = []

    for index in range(25):
        phase_x, phase_y = GRID[index % 5], GRID[index // 5]
        # A star is the kernel at its phase when its centre lies the phase
        # before the centre of its window.
        column = 60.0 + spacing * (index % 5)
        row = 60.0 + spacing * (index // 5)
        centres.append((column - phase_x, row - phase_y))

    side = 2 * 60 + 4 * spacing + 1
    transfer = psf_reference.moffat(2.8)
    light = _place(
        psf_reference,
        (side, side),
        [(x, y, 1.0, transfer) for x, y in centres],
        size=81,
        period=256,
        aliases=2,
    )
    yy, xx = np.indices(light.shape)
    far = np.ones(light.shape, dtype=bool)

    for x, y in centres:
        far &= np.hypot(xx - x, yy - y) > FREE

    return {"light": light, "centres": centres, "far": far}


def _grid_field(grid_light, *, flux, ring_noise, seed):
    """Return the image, the labels and the excluded pixels of the grid field."""
    rng = np.random.default_rng(seed)
    light = flux * grid_light["light"]
    image = SKY + light + grid_light["far"] * rng.normal(0.0, ring_noise, light.shape)

    return image, _labels(light, 1.0e-4 * flux), np.zeros(light.shape, dtype=bool)


@pytest.fixture(scope="module")
def noisy_field(psf_reference):
    """Return a field of 25 stars with noise and its selection.

    Peaks of 200 to 600 times the noise of the sky, a Moffat profile of 2.8 px
    before the pixel, the stars 60 px apart at random sub-pixel positions, sky
    noise 1 and the noise of the light through the gain.
    """
    return _noisy(psf_reference, fwhm=2.8, seed=3)


def _noisy(psf_reference, *, fwhm, seed):
    """Return a field of 25 stars with noise, its labels and its selection."""
    rng = np.random.default_rng(seed)
    transfer = psf_reference.moffat(fwhm)
    peak = _samples(
        psf_reference, transfer, [(0.0, 0.0)], size=41, period=128, aliases=1
    )[0].max()
    stars = [
        (
            50.0 + 60.0 * (index % 5) + rng.uniform(-0.5, 0.5),
            50.0 + 60.0 * (index // 5) + rng.uniform(-0.5, 0.5),
            rng.uniform(200.0, 600.0) / peak,
            transfer,
        )
        for index in range(25)
    ]
    light = _place(psf_reference, (340, 340), stars)
    noise = np.sqrt(1.0 + light / GAIN)
    image = SKY + light + rng.normal(size=light.shape) * noise
    labels = _labels(light, 3.0)
    excluded = np.zeros(light.shape, dtype=bool)
    selection = _select(image, labels, excluded, scale=1.0, min_peak_sigma=30.0)

    return {
        "image": image,
        "labels": labels,
        "excluded": excluded,
        "selection": selection,
    }


def _build(field, settings=DEFAULT, **changes):
    """Build the PSF of a field with noise."""
    settings = StarsBuildSettings(**{**_fields(settings), **changes})

    return build_psf_from_stars(
        field["image"],
        field["selection"],
        labels=field["labels"],
        excluded=field["excluded"],
        settings=settings,
    )


def _fields(settings):
    """Return the settings as keyword arguments."""
    names = StarsBuildSettings.__dataclass_fields__

    return {name: getattr(settings, name) for name in names}


# --- Without noise ------------------------------------------------------------------


def test_noise_free_stars_give_the_exact_cube_within_the_phase_model_error(
    psf_reference, grid_light
) -> None:
    """25 stars without noise at uniform phases against the exact cube.

    The stars are exact effective Moffat profiles of index 2.5 and width
    2.8 px before the pixel, at the 5 x 5 phases of the centres of equal
    cells of [-1/2, 1/2)^2, with equal fluxes. Their sky rings hold noise of
    1e-3 against fluxes of 1e5, so that the sky of every star is exact to
    better than 1e-8 of its flux, and a declared gain of 1e-5 makes the
    declared noise of every star much larger than the error of the phase
    model: the floor is zero, nothing is clipped and the weights are equal.
    Independent answer: the exact effective cube of the same profile at the
    121 phases. Tolerance: 2 per cent of the peak, the error of the quadratic
    model in the phase, which is largest at the extreme phases; this build
    errs by 1.45 per cent at a corner phase and by 0.24 per cent at the zero
    phase.
    """
    image, labels, excluded = _grid_field(
        grid_light, flux=1.0e5, ring_noise=1.0e-3, seed=5
    )
    selection = _select(image, labels, excluded, scale=1.0)
    settings = StarsBuildSettings(
        support=SUPPORT,
        gain=1.0e-5,
        gain_source="declared above the error of the phase model",
        noise_correlation=None,
        floor_bootstrap=0,
        **RING,
    )

    build = build_psf_from_stars(
        image, selection, labels=labels, excluded=excluded, settings=settings
    )

    record = build.psf.record
    exact = psf_reference.effective_cube(psf_reference.moffat(2.8), support=SUPPORT)
    error = np.abs(build.psf.cube - exact).max() / exact.max()
    weights = np.array([star["weight"] for star in record["stars"]])

    assert len(selection.stars) == 25
    assert record["regression"]["n_stars"] == 25
    assert record["floor"]["value"] == 0.0
    assert record["floor"]["truncated_at_zero"] is True
    assert all(star["clipped"] == [] for star in record["stars"])
    assert weights.max() / weights.min() - 1.0 < 1.0e-3
    assert error <= 0.02


def test_noise_free_stars_leave_no_negative_value_to_clip(grid_light) -> None:
    """The 25 stars without noise of the test above, with its settings.

    The stars are the exact effective Moffat profile, positive over the
    support, so their kernels are expected to hold no negative value: the
    share that setting the negative values to zero removes is 0 at every
    phase, and there is no warning. The lowest value of a phase is 4.4e-6 of
    its peak here, a measured margin, not a bound derived from the error of
    the phase model. The rule of the kernels says that the clip is recorded.
    """
    image, labels, excluded = _grid_field(
        grid_light, flux=1.0e5, ring_noise=1.0e-3, seed=5
    )
    selection = _select(image, labels, excluded, scale=1.0)
    settings = StarsBuildSettings(
        support=SUPPORT,
        gain=1.0e-5,
        gain_source="declared above the error of the phase model",
        noise_correlation=None,
        floor_bootstrap=0,
        **RING,
    )

    build = build_psf_from_stars(
        image, selection, labels=labels, excluded=excluded, settings=settings
    )

    section = build.psf.record["negatives"]

    assert np.all(np.array(section["clipped_share"]) == 0.0)
    assert section["largest_clipped_share"] == 0.0
    assert section["most_negative"] > 0.0
    assert not any("negative values" in text for text in build.psf.warnings)
    assert builder.rule()["clipped_warning"] == builder.CLIPPED_WARNING == 0.005
    assert "recorded" in builder.rule()["kernels"]


def test_the_old_builder_gives_the_same_cube(grid_light) -> None:
    """The same stars through the empirical PSF builder: a parity test.

    The 25 stars without noise, with noise of 300 in their sky rings against
    fluxes of 2e5 and the variance of their light declared absent: the weights
    of the two builders are proportional, the floor is zero and nothing is
    clipped, so the regression, the profile and the kernels must agree with
    the cube of ``build_empirical_psf`` within 1e-12, the precision of the
    arithmetic. The way from the stars shares ``far_sky``, ``star_window`` and
    the ring profiles of the stars with that builder, and makes its kernels
    with the blend of its ``subpixel_kernels``: the test checks that the two
    agree, not an answer independent of the code under test, and is not a
    truth test. On the coefficient images and the profile of the build,
    ``subpixel_kernels`` gives the cube of the build to the last bit.
    """
    image, labels, excluded = _grid_field(
        grid_light, flux=2.0e5, ring_noise=300.0, seed=5
    )
    selection = _select(image, labels, excluded, scale=300.0)
    settings = StarsBuildSettings(
        support=SUPPORT,
        gain=None,
        source_variance_absent=True,
        noise_correlation=None,
        floor_bootstrap=0,
        **RING,
    )
    radii = BuilderSettings(
        sky_inner_radius=RING["sky_inner_radius"],
        sky_outer_radius=RING["sky_outer_radius"],
        mask_growth_pixels=5,
        support_half_size=SUPPORT // 2,
    )

    build = build_psf_from_stars(
        image, selection, labels=labels, excluded=excluded, settings=settings
    )
    old = build_empirical_psf(
        image, [dict(star) for star in selection.stars], labels, radii
    )

    record = build.psf.record
    fit = build.fit
    count, side = fit.windows.shape[0], fit.windows.shape[-1]
    images = np.einsum(
        "mik,ik->mk",
        fit.coefficients.reshape(6, count, side * side),
        fit.windows.reshape(count, side * side),
    ).reshape(6, side, side)
    profile = {"radius": fit.profile.radius, "value": fit.profile.value}

    assert record["floor"]["truncated_at_zero"] is True
    assert all(star["clipped"] == [] for star in record["stars"])
    assert record["limitations"][0]["declaration"] == "source_variance_absent"
    assert np.abs(build.psf.cube - old.subpixel_kernels).max() <= 1.0e-12
    assert np.array_equal(build.psf.cube, subpixel_kernels(images, profile, radii))


def _nearest(centres, star):
    """Return the centre nearest the listed position of a star."""
    return min(
        centres,
        key=lambda centre: math.hypot(centre[0] - star["x"], centre[1] - star["y"]),
    )


def _listed_across_a_pixel_boundary(selection, centres):
    """Return the selection with each star listed in a pixel next to its own.

    Each star is listed 0.6 px from its true centre along each axis, towards
    the nearer side of its pixel, so that the pixel nearest its listed
    position is a diagonal neighbour of the pixel of its centre.
    """
    stars = []

    for star in selection.stars:
        x, y = _nearest(centres, star)
        stars.append(
            {
                **star,
                "x": x + math.copysign(0.6, x - round(x)),
                "y": y + math.copysign(0.6, y - round(y)),
            }
        )

    return StarSelection(
        stars=tuple(stars), record=selection.record, warnings=selection.warnings
    )


def test_stars_listed_in_a_pixel_next_to_their_own_are_kept_in_every_way(
    grid_light,
) -> None:
    """The 25 stars without noise, each listed in a pixel next to its own.

    Every star of the field has the cutout of half-size 12 of the selection,
    as large as the common footprint, and is listed 0.6 px from its true centre
    along each axis, so that its window, centred on the pixel of its window
    centroid, reaches one pixel beyond its cutout. Every way that cuts the
    stars keeps all 25 and warns of none: the build from the stars and its
    record, the profile of the stars, the cut that the checks share and the
    empirical PSF builder. Before the window of a star could reach beyond its
    cutout, each way left all 25 out. Only the start of the iteration of each
    window centroid moves, and its cutout by one pixel, far beyond the Gaussian
    window, so the phases move by up to 2.04e-5 px, of the order of the
    tolerance of the iteration, 1e-5 px, and within 1e-4 px, and the cube
    equals that of the stars listed at their catalogue positions within 1e-4
    of its peak (it differs by 5.2e-6).
    """
    image, labels, excluded = _grid_field(
        grid_light, flux=1.0e5, ring_noise=1.0e-3, seed=5
    )
    selection = _select(image, labels, excluded, scale=1.0)
    moved = _listed_across_a_pixel_boundary(selection, grid_light["centres"])
    settings = StarsBuildSettings(
        support=SUPPORT,
        gain=1.0e-5,
        gain_source="declared above the error of the phase model",
        noise_correlation=None,
        floor_bootstrap=0,
        **RING,
    )
    radii = settings.builder_settings()

    assert all(star["half_size"] == 12 for star in moved.stars)

    for star in moved.stars:
        x, y = _nearest(grid_light["centres"], star)

        assert round(star["x"]) != round(x) and round(star["y"]) != round(y)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build = build_psf_from_stars(
            image, moved, labels=labels, excluded=excluded, settings=settings
        )
        profile = star_profile(
            image,
            moved.stars,
            labels=labels,
            excluded=excluded,
            half=12,
            settings=settings,
        )
        old = build_empirical_psf(
            image, [dict(star) for star in moved.stars], labels, radii
        )

    usable, entries = builder._extract(image, labels, excluded, moved.stars, 12, radii)
    listed = build_psf_from_stars(
        image, selection, labels=labels, excluded=excluded, settings=settings
    )

    assert [star["fate"] for star in build.psf.record["stars"]] == ["kept"] * 25
    assert not any("left out" in text for text in build.psf.warnings)
    assert profile.n_stars == 25
    assert len(usable) == 25
    assert all(entry["fate"] == "kept" for entry in entries)
    assert len(old.stars) == 25
    assert old.dropped == []
    moved_phases = {
        entry["label"]: entry["phase"] for entry in build.psf.record["stars"]
    }
    listed_phases = {
        entry["label"]: entry["phase"] for entry in listed.psf.record["stars"]
    }

    assert (
        max(
            abs(a - b)
            for label, phase in moved_phases.items()
            for a, b in zip(phase, listed_phases[label])
        )
        <= 1.0e-4
    )
    assert (
        np.abs(build.psf.cube - listed.psf.cube).max() <= 1.0e-4 * listed.psf.cube.max()
    )


def test_a_star_that_cannot_be_cut_is_named_by_the_build_and_the_profile(
    grid_light,
) -> None:
    """The 25 stars without noise, the first listed 5 px from the edge.

    Its cutout of half-size 12 leaves the image, so the build from the stars
    and the profile of the stars leave it out: the record of the build holds
    its cut, ``cutout_off_image``, and the reason, a warning of the build
    names it, and the profile warns of it and holds the other 24.
    """
    image, labels, excluded = _grid_field(
        grid_light, flux=1.0e5, ring_noise=1.0e-3, seed=5
    )
    selection = _select(image, labels, excluded, scale=1.0)
    stars = [dict(star) for star in selection.stars]
    stars[0]["x"] = 5.0
    edge = StarSelection(
        stars=tuple(stars), record=selection.record, warnings=selection.warnings
    )
    settings = StarsBuildSettings(
        support=SUPPORT,
        gain=1.0e-5,
        gain_source="declared above the error of the phase model",
        noise_correlation=None,
        floor_bootstrap=0,
        **RING,
    )

    build = build_psf_from_stars(
        image, edge, labels=labels, excluded=excluded, settings=settings
    )

    with pytest.warns(UserWarning, match=r"label \d+, cutout_off_image"):
        profile = star_profile(
            image,
            edge.stars,
            labels=labels,
            excluded=excluded,
            half=12,
            settings=settings,
        )

    entry = build.psf.record["stars"][0]

    assert entry["fate"] == "dropped"
    assert entry["cut"] == "cutout_off_image"
    assert "leaves the image" in entry["reason"]
    assert any(
        f"label {entry['label']}, cutout_off_image" in text
        for text in build.psf.warnings
    )
    assert build.psf.record["regression"]["n_stars"] == 24
    assert profile.n_stars == 24


# --- The coverage of the phases -------------------------------------------------------


def test_the_failure_geometries_of_the_phases_are_refused(psf_reference) -> None:
    """Three geometries of the phases that leave the quadratic undetermined.

    Phases of 24 stars uniform within +/-0.054 px, of 8 stars within
    +/-0.0009 px, and of 16 stars along the diagonal (p_y = p_x plus a scatter
    of 0.01 px), each with equal weights. Independent answer: one draw of
    each inflated the variance of the kernel at the worst phase by 2.7e5,
    9.1e12 and 5.0e8, and only the diagonal spreads its phases by more than
    0.1 px along each axis. Tolerance: the bounds themselves, an inflation of
    1000 and a spread of 0.1 px; the regression of stars at these phases stops
    the build, and its stop carries the inflation.
    """
    rng = np.random.default_rng(5122026)
    line = rng.uniform(-0.5, 0.5, 16)
    geometries = {
        "clustered": (rng.uniform(-0.054, 0.054, (24, 2)), "spread of the phases"),
        "point": (rng.uniform(-0.0009, 0.0009, (8, 2)), "spread of the phases"),
        "diagonal": (
            np.column_stack([line, line + rng.normal(0.0, 0.01, 16)]),
            "variance of the kernel",
        ),
    }
    settings = DEFAULT

    for phases, message in geometries.values():
        weights = np.ones(len(phases))
        coverage = builder._phase_coverage(builder._design(phases), phases, weights)

        assert coverage["vif_max"] is None or coverage["vif_max"] > 1.0e3

        with pytest.raises(PSFStageError, match=message) as stop:
            builder._check_coverage(coverage, settings, {"coverage": coverage})

        assert stop.value.record["coverage"]["n_effective"] == pytest.approx(
            len(phases)
        )

    assert min(geometries["diagonal"][0].std(axis=0)) > 0.1

    for phases, _ in geometries.values():
        windows = _windows(psf_reference, [400.0] * len(phases), phases, rng)

        with pytest.raises(PSFStageError) as stop:
            _core_fit(windows, phases, DEFAULT)

        start = stop.value.record["runs"][-1]["coverage_start"]

        assert start["vif_max"] is None or start["vif_max"] > 1.0e3


def test_the_inflation_of_an_ideal_uniform_design_has_its_known_values() -> None:
    """A design of 201 x 201 equal stars uniform over the phase square.

    Independent answer: for the infinite uniform design, whose moments are
    those of the uniform distribution on [-1/2, 1/2)^2, the inflation of the
    variance of the kernel is 3.50 at the zero phase and 17.58 at the corner
    phase (5/11, 5/11). Tolerance: 0.005, above the error of the moments of
    the finite grid, about 1e-4 of their values.
    """
    axis = (np.arange(201) + 0.5) / 201 - 0.5
    phases = np.array([(x, y) for y in axis for x in axis])

    coverage = builder._phase_coverage(
        builder._design(phases), phases, np.ones(len(phases))
    )

    assert coverage["vif"][60] == pytest.approx(3.50, abs=0.005)
    assert coverage["vif"][120] == pytest.approx(17.58, abs=0.005)
    assert coverage["vif_max"] == max(coverage["vif"])
    assert coverage["vif_max"] == pytest.approx(coverage["vif"][120], rel=1e-12)


def test_the_variance_of_the_kernel_summed_over_the_core_is_its_sigma_k(
    noisy_field,
) -> None:
    """The variance of the kernel at the 121 phases against the record.

    The build of the field of 25 stars with noise, which clips no pixel.
    Independent answer: the algebraic identity ``sum_k sum_i a_ik(p)**2 V_ik
    = x(p)^T (X^T W X)^-1 x(p) = sigma_K(p)**2`` over the core, which holds
    when the weights are ``w_i = 1 / sum_k V_ik`` over the core and the
    coefficients ``a_i(p)`` are the same at every pixel, computed here from
    the coefficients and the variances of the fit. Tolerance: 1e-10
    relative, rounding; the coefficients sum to 1 over the stars, and the
    weights and the inflation of the variance equal their definitions,
    within 1e-12.
    """
    build = _build(noisy_field)
    fit = build.fit
    record = build.psf.record
    sigma_k = np.array(record["regression"]["sigma_k"])
    core = fit.core
    # The rows (1, p_x, p_y, p_x^2, p_x p_y, p_y^2) of the 121 phases, row by
    # row of the cube.
    steps = (np.arange(SUBPIXEL_FACTOR) - 5) / SUBPIXEL_FACTOR
    grid = builder._design(np.array([(x, y) for y in steps for x in steps]))
    weights = np.einsum("pm,mikl->pikl", grid, fit.coefficients)
    summed = np.einsum("pikl,ikl->pkl", weights**2, fit.variances)[:, core].sum(axis=1)

    assert not fit.clipped.any()
    assert np.allclose(weights.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
    assert np.allclose(summed, sigma_k**2, rtol=1e-10, atol=0.0)
    assert np.allclose(
        1.0 / fit.variances[:, core].sum(axis=1), fit.weights, rtol=1e-12, atol=0.0
    )
    assert np.allclose(
        np.array(record["regression"]["vif"]),
        fit.weights.sum() * sigma_k**2,
        rtol=1e-12,
        atol=0.0,
    )


# --- The clipping ---------------------------------------------------------------------


def test_the_tile_list_with_two_per_cent_scatter_drops_no_star(psf_reference) -> None:
    """The 16 stars of the tile with a scatter of 2 per cent in their sizes.

    100 fields of the tile's 16 peak signal-to-noise ratios, Moffat profiles
    of 2.8 px before the pixel each dilated by exp(N(0, 0.02)), at uniform
    random phases, with the noise of the sky and of the light through a gain
    of 16; the bounds of the geometry open, so that only the clipping can
    drop a star. Independent answer: the fields hold no outlier, so no star
    is dropped; the scatter of the sizes is not an outlier, the floor holds
    it. Tolerance: no star dropped in at least 95 of the 100 fields; here no
    field drops a star.
    """
    rng = np.random.default_rng(20261206)
    dropped = 0

    for _ in range(100):
        phases = rng.uniform(-0.5, 0.5, (len(TILE), 2))
        windows = _windows(psf_reference, TILE, phases, rng, tau=0.02)
        _, record = _core_fit(windows, phases, OPEN)
        dropped += len(record["runs"]) > 1

    assert dropped <= 5


def test_a_cosmic_ray_is_flagged_or_the_field_refused(psf_reference) -> None:
    """A cosmic ray of 100 times the noise of the sky, never silently in the kernel.

    Three sets of fields at uniform random phases:

    - twenty fields of ten stars, ten of the peak signal-to-noise ratios of the
      ten stars about a target of the tile and ten of ten stars of peak 300
      (seed 11), the ray 6 px from the star of the highest leverage, with the
      default bounds of the geometry;
    - forty fields of the tile's 16 stars (seed 21), the ray 6 px from the
      star of the highest leverage, with the default bounds;
    - forty fields of the tile's 16 stars (seed 77), the ray at (6, 5) px from
      the centre of a star drawn at random, 7.8 px, at the edge of the core,
      with the bounds open.

    The star of the highest leverage is found without the ray, with the bounds
    open. Independent answer: the same field without the ray. Tolerance: none
    on the outcomes: a field built with the ray has it clipped, and a field
    refused with the ray is refused by a bound of the geometry without it
    too, so that no stop is the ray's; at the edge of the core no field
    stops and the floor is never capped. The floor before the clipping lies
    within 0.02 of the floor of the same field without the ray, the floor
    that a scatter of 2 per cent in the sizes of the stars gives (median
    0.0202): the bounded score lets one ray raise it by 0.0100, 0.0074 and
    0.0147 at most in the three sets here (largest floors 0.0228, 0.0121 and
    0.0207), where an earlier estimator of the floor, without a bound, which
    matched the squared residuals to their variance, reached 0.135 and its
    cap of 1 on the fields of the tile, and stopped 10 of the 40 at the edge
    of the core. Here 18 of the 20 fields of ten stars and 17 of the 40
    of the tile are refused by a bound of the geometry, with the ray and
    without it, and the others clip the ray; all 40 at the edge of the core
    clip it.
    """
    side = 2 * HALF + 1
    cases = (
        ([TEN] * 10 + [[300.0] * 10] * 10, 11, (HALF, HALF + 6), DEFAULT),
        ([TILE] * 40, 21, (HALF, HALF + 6), DEFAULT),
        ([TILE] * 40, 77, (HALF + 5, HALF + 6), OPEN),
    )
    built = []
    rises = []

    for fields, seed, (row, column), settings in cases:
        rng = np.random.default_rng(seed)
        pixel = row * side + column
        count = 0

        for peaks in fields:
            phases = rng.uniform(-0.5, 0.5, (len(peaks), 2))
            windows = _windows(psf_reference, peaks, phases, rng)
            clean, clean_record, clean_stop = _outcome(windows, phases, OPEN)

            if settings is OPEN:
                star = int(rng.integers(len(peaks)))
            else:
                hat = np.diag(clean.step.regression.hat)
                star = int(clean.active[np.argmax(hat)])
                clean, clean_record, clean_stop = _outcome(windows, phases, settings)

            windows[star, row, column] += 100.0
            fit, record, stop = _outcome(windows, phases, settings)
            first = record["runs"][0]
            clean_floor = clean_record["runs"][0]["floor"]["value"]
            rises.append(first["floor"]["value"] - clean_floor)

            assert first["floor"]["capped_at_limit"] is False

            if stop is not None:
                assert settings is not OPEN, str(stop)
                assert clean_stop is not None, str(stop)
                continue

            assert star in fit.active
            position = list(fit.active).index(star)

            assert fit.clip[position, pixel]
            assert _ray_flagged(record, star, pixel)
            count += 1

        built.append(count)

    assert built[0] > 0 and built[1] > 0
    assert built[2] == 40
    assert max(rises) <= 0.02


def test_the_floor_and_the_fluxes_are_restored_after_the_rays_are_clipped(
    psf_reference,
) -> None:
    """Two cosmic rays of 100 times the noise of the sky in a field of the tile.

    The tile's 16 stars at uniform random phases (seed 31); one ray 6 px from
    the centre of the star of median leverage, in its core, the other at
    (10, 3) px from the centre of the star of the next leverage, in its window
    beyond the core. Independent answer: the same field without the rays.
    Tolerances: in the first pass the ray in the core is clipped and the one
    beyond it flagged, and nothing else, so the windows of the other stars are
    untouched; the floor after the clipping equals the floor without the rays
    within 1e-3 (5e-5 here), and the floor before it, with both rays, within
    0.02, the bound of the test above (4.7e-3 here); the flux of each star
    with a ray, the sum of its other pixels over the share of the fitted
    kernel they hold, equals the sum of its window without the ray within
    five noise deviations of the pixel it restores (0.98 and 1.63 here, in
    units of the image, where the ray added 100).
    """
    rng = np.random.default_rng(31)
    phases = rng.uniform(-0.5, 0.5, (len(TILE), 2))
    windows = _windows(psf_reference, TILE, phases, rng)
    clean, _ = _core_fit(windows, phases, OPEN)
    order = np.argsort(np.diag(clean.step.regression.hat))
    inside, beyond = int(order[len(order) // 2]), int(order[len(order) // 2 + 1])
    side = 2 * HALF + 1
    pixels = {inside: HALF * side + HALF + 6, beyond: (HALF + 3) * side + HALF + 10}
    # The offsets (dx, dy) of the two pixels from the centre of the window.
    offsets = {inside: [6, 0], beyond: [10, 3]}
    sums = windows.sum(axis=(1, 2))
    noises = {
        star: math.sqrt(1.0 + max(windows[star].reshape(-1)[pixel], 0.0) / GAIN)
        for star, pixel in pixels.items()
    }
    windows[inside, HALF, HALF + 6] += 100.0
    windows[beyond, HALF + 3, HALF + 10] += 100.0

    fit, record = _core_fit(windows, phases, OPEN)

    current = record["runs"][-1]["clip"]
    first = current["passes"][0]
    others = [star for star in range(len(TILE)) if star not in pixels]

    assert len(record["runs"]) == 1 and current["converged"] is True
    assert [entry[:3] for entry in first["clipped"]] == [[inside, *offsets[inside]]]
    assert [entry[:3] for entry in first["flagged"]] == [[beyond, *offsets[beyond]]]
    assert current["flagged"][beyond] == 1 and current["flagged"][inside] == 0
    assert sorted(entry[0] for entry in first["fluxes"]) == sorted(pixels)
    assert np.allclose(fit.values[others], clean.values[others], rtol=1e-14, atol=0.0)
    assert abs(fit.step.floor - clean.step.floor) <= 1.0e-3
    assert abs(current["floor_before"] - clean.step.floor) <= 0.02
    assert fit.floor_before_clip == current["floor_before"]
    assert fit.step.floor == current["floor_after"]

    for star in pixels:
        assert current["fluxes_before"][star] == pytest.approx(sums[star] + 100.0)
        assert abs(current["fluxes_after"][star] - sums[star]) <= 5.0 * noises[star]
        assert fit.fluxes[star] == current["fluxes_after"][star]


def test_a_ray_beyond_the_core_is_flagged_on_its_own_star_alone(
    psf_reference,
) -> None:
    """A cosmic ray beyond the core of the brightest star of the tile.

    The tile's 16 stars with a scatter of 2 per cent in their sizes, 12 fields
    at uniform random phases (seed 555), the bounds of the geometry open; a
    ray of 100 times the noise of the sky at (10, 3) px from the centre of the
    window of the star of peak signal-to-noise ratio 1069, 10.4 px away,
    beyond the core. The ray enters the fitted kernel of every other star at
    its pixel through the regression. Independent answer: the injected ray,
    at a known pixel of a known star. Tolerance: none on the outcomes: in
    every field that pixel is out of the fit of that star and of no other
    star. A flag by the noise of the star alone, which leaves out the noise
    of the fitted kernel and keeps the whole variance of the star, missed it
    in 6 of these 12 fields and flagged 2 to 4 other stars there instead.
    """
    rng = np.random.default_rng(555)
    star = TILE.index(max(TILE))
    side = 2 * HALF + 1
    row, column = HALF + 3, HALF + 10
    pixel = row * side + column

    for _ in range(12):
        phases = rng.uniform(-0.5, 0.5, (len(TILE), 2))
        windows = _windows(psf_reference, TILE, phases, rng, tau=0.02)
        windows[star, row, column] += 100.0

        fit, _ = _core_fit(windows, phases, OPEN)

        position = list(fit.active).index(star)

        assert list(np.flatnonzero(fit.clip[:, pixel])) == [position]


def test_a_pixel_with_fewer_than_eight_stars_left_is_not_tested(
    psf_reference,
) -> None:
    """Seven and eight stars with a cosmic ray, the bounds of the geometry open.

    Stars of peak 500 times the noise of the sky at uniform random phases
    (seed 42), a ray of 100 times that noise in the core of the first star,
    2 px from its centre, or beyond its core, at (10, 3) px; ten fields each.
    Independent answer: seven stars and the six coefficients of the phase
    quadratic leave one degree of freedom at a pixel, so the residuals there
    are one vector times a number and every standardised residual has the
    same size: the ray cannot be told from the other stars. Tolerance: the
    sizes of the seven standardised residuals at the pixel of the ray agree
    within 1e-9 relative, rounding, 4.7e-12 here; none on the outcomes: with
    seven stars nothing is clipped and the record lists every pixel of the
    footprint as untested, with its seven stars; with eight stars no field
    stops, no pixel loses more than one star, and every pixel left with seven
    stars is listed as untested. Here one star left the pixel of the ray in
    5 of the 10 fields with the ray in the core and in all 10 beyond it, the
    star of the ray in 4 and 7 of them: two degrees of freedom tell the ray
    from the other stars, though not always.
    """
    side = 2 * HALF + 1
    rays = {"core": (HALF, HALF + 2), "beyond": (HALF + 3, HALF + 10)}

    for count, where in ((7, "core"), (8, "core"), (8, "beyond")):
        rng = np.random.default_rng(42)
        row, column = rays[where]
        pixel = row * side + column

        for _ in range(10):
            phases = rng.uniform(-0.5, 0.5, (count, 2))
            windows = _windows(psf_reference, [500.0] * count, phases, rng)
            windows[0, row, column] += 100.0

            fit, record = _core_fit(windows, phases, OPEN)

            untested = record["runs"][-1]["clip"]["untested"]
            left = np.count_nonzero(~fit.clip, axis=0)
            sparse = [
                [int(k % side - HALF), int(k // side - HALF), int(left[k])]
                for k in np.flatnonzero(left < 8)
            ]

            assert untested["pixels"] == sparse
            assert untested["residuals"] == []
            assert left.min() >= 7

            if count == 7:
                sizes = np.abs(fit.step.z[:, pixel])

                assert not fit.clip.any()
                assert len(sparse) == side * side
                assert np.ptp(sizes) <= 1.0e-9 * sizes.max()


def test_a_build_warns_of_the_pixels_of_its_core_that_go_untested(
    grid_light, psf_reference
) -> None:
    """The 25 stars without noise at the 5 x 5 phases of the grid, built from
    the 7, 8 and 25 stars nearest to the centre of the field with the bounds
    of the geometry open and the gain of the test of the exact cube.

    Independent answer: the clipping tests a pixel only where at least
    eight stars are left, two more than the six coefficients of the phase
    quadratic, so with seven stars it tests none of the core, the pixels of
    the footprint within 8 px of its centre, counted here from the geometry
    of the footprint: the build records all of them as untested and warns,
    naming the seven stars. With 8 and 25 stars the record counts the pixels
    of the core where fewer than eight stars are left after the clipping,
    from the clipped pixels of the fit, and the build warns exactly when that
    count is not zero: zero here, since stars without noise leave no outlier.
    And with the 8 stars of the field with noise nearest its centre (seed 5),
    a cosmic ray of 100 times the noise of the sky 2 px from the centre of
    one star, which the clipping takes from that star, leaves that pixel, and
    only it, with seven stars: one untested pixel, at (0, 2), and the warning
    that the clipping left fewer than eight stars there.
    """
    image, labels, excluded = _grid_field(
        grid_light, flux=1.0e5, ring_noise=1.0e-3, seed=5
    )
    settings = StarsBuildSettings(
        support=SUPPORT,
        gain=1.0e-5,
        gain_source="declared above the error of the phase model",
        noise_correlation=None,
        floor_bootstrap=0,
        max_leverage=1.0,
        max_vif=1.0e12,
        min_effective_stars=1.0,
        min_phase_spread=0.0,
        **RING,
    )

    for kept in (7, 8, 25):
        selection = _select(
            image, labels, excluded, scale=1.0, target_n_candidates=kept
        )
        build = build_psf_from_stars(
            image, selection, labels=labels, excluded=excluded, settings=settings
        )
        record = build.psf.record
        half = record["footprint"]["half_size"]
        offsets = np.arange(-half, half + 1)
        core = np.hypot(*np.meshgrid(offsets, offsets)) <= 8.0
        left = np.count_nonzero(~build.fit.clipped, axis=0)
        untested = int(np.count_nonzero(core & (left < 8)))
        warned = [text for text in build.psf.warnings if "No outlier is tested" in text]

        assert len(selection.stars) == kept
        assert record["regression"]["n_stars"] == kept
        assert record["footprint"]["core_pixels"] == int(core.sum())
        assert record["regression"]["untested_core_pixels"] == untested
        assert len(warned) == (1 if untested else 0)

        if kept == 7:
            assert untested == int(core.sum())
            assert "only 7 stars are kept" in warned[0]
            assert f"at {untested} of the {untested} pixels" in warned[0]
        else:
            assert untested == 0

    field = _noisy(psf_reference, fwhm=2.8, seed=5)
    selection = _select(
        field["image"],
        field["labels"],
        field["excluded"],
        scale=1.0,
        min_peak_sigma=30.0,
        target_n_candidates=8,
    )
    star = selection.stars[0]
    image = field["image"].copy()
    image[int(round(star["y"])) + 2, int(round(star["x"]))] += 100.0
    build = build_psf_from_stars(
        image,
        selection,
        labels=field["labels"],
        excluded=field["excluded"],
        settings=OPEN,
    )
    record = build.psf.record
    entry = next(item for item in record["stars"] if item["label"] == star["label"])
    warned = [text for text in build.psf.warnings if "No outlier is tested" in text]

    assert record["regression"]["n_stars"] == 8
    assert [pixel[:2] for pixel in entry["clipped"]] == [[0, 2]]
    assert record["runs"][-1]["clip"]["untested"]["pixels"] == [[0, 2, 7]]
    assert record["regression"]["untested_core_pixels"] == 1
    assert len(warned) == 1 and "the clipping left fewer than 8 stars" in warned[0]


def test_an_undefined_residual_is_not_read_as_zero() -> None:
    # A standardised residual that is not defined, at a pixel where enough
    # stars are left, is not tested: it is neither clipped nor read as zero,
    # and the record lists it, with the star and the pixel.
    side = 5
    count = 9
    core = np.ones(side * side, dtype=bool)
    z = np.zeros((count, side * side))
    z[3, 7] = np.nan
    z[4, 7] = np.inf
    z[5, 12] = 40.0
    step = SimpleNamespace(z=z)
    clip = np.zeros(z.shape, dtype=bool)

    new, undefined = builder._outliers(step, clip, core, OPEN)

    assert np.argwhere(new).tolist() == [[5, 12]]
    assert np.argwhere(undefined).tolist() == [[3, 7], [4, 7]]

    # Two stars out at the pixel of the outlier leave seven there: the pixel,
    # (0, 0) from the centre of the window of side 5, is no longer tested.
    clip[:2, 12] = True
    record = builder._untested(clip, undefined)

    assert record["pixels"] == [[0, 0, 7]]
    assert record["residuals"] == [[3, 0, -1], [4, 0, -1]]
    assert record["testable_stars"] == 8
    assert not builder._outliers(step, clip, core, OPEN)[0].any()


# --- The floor and the weights --------------------------------------------------------


def test_the_floor_follows_the_scatter_of_the_sizes(psf_reference) -> None:
    """The floor of the tile's 16 stars with and without a scatter of sizes.

    Without a scatter of sizes the floor holds the error of the phase model
    only and is truncated at zero in a part of the fields: here a median of
    0.0046 and 9 zeros in 40 fields, and over 100 fields a median of 0.0052,
    5 to 95 per cent from 0 to 0.0102, and zero in 19 of them. With a scatter
    of 2 per cent it is larger in the median and almost never zero: here a
    median of 0.0208 and no zero, and over 100 fields 0.0202, 5 to 95 per cent
    from 0.0128 to 0.0295, about the scatter itself.
    """
    floors = {}

    for tau in (0.0, 0.02):
        rng = np.random.default_rng(7)
        values = []

        for _ in range(40):
            phases = rng.uniform(-0.5, 0.5, (len(TILE), 2))
            windows = _windows(psf_reference, TILE, phases, rng, tau=tau)
            fit, record = _core_fit(windows, phases, OPEN)
            values.append(fit.step.floor)
            floor = record["runs"][-1]["floor"]

            assert floor["truncated_at_zero"] == (floor["value"] == 0.0)
            assert len(floor["history"]) == floor["iterations"]

        floors[tau] = np.array(values)

    assert np.median(floors[0.02]) > np.median(floors[0.0])
    assert np.count_nonzero(floors[0.0] == 0.0) > 0
    assert np.count_nonzero(floors[0.02] == 0.0) < np.count_nonzero(
        floors[0.0] == 0.0
    )


def test_a_dominant_star_is_held_to_its_floor(psf_reference) -> None:
    rng = np.random.default_rng(2)
    peaks = TILE + [30000.0]
    phases = rng.uniform(-0.5, 0.5, (len(peaks), 2))
    windows = _windows(psf_reference, peaks, phases, rng, tau=0.02)

    fit, record = _core_fit(windows, phases, OPEN)

    core = builder._footprint_core(HALF).reshape(-1)
    position = list(fit.active).index(len(peaks) - 1)
    floor_term = fit.step.floor**2 * np.sum(fit.step.kernel[position, core] ** 2)
    variance = fit.step.variances[position, core].sum()
    shares = fit.step.weights / fit.step.weights.sum()
    fluxes = windows.sum(axis=(1, 2))[fit.active]
    without = builder._variances(
        fit.step.kernel, 1.0 / fluxes**2, 1.0 / (GAIN * fluxes), 0.0
    )[:, core].sum(axis=1)
    shares_without = (1.0 / without) / np.sum(1.0 / without)

    assert fit.step.floor > 0.0
    # The floor carries nine tenths of the variance of the dominant star.
    assert floor_term >= 0.9 * variance
    assert shares[position] < 0.5 * shares_without[position]
    assert record["runs"][-1]["coverage"]["n_effective"] == pytest.approx(
        1.0 / np.sum(shares**2)
    )
    assert fit.coverage["n_effective"] > 1.0 / np.sum(shares_without**2)


def test_too_few_effective_stars_are_refused(psf_reference) -> None:
    rng = np.random.default_rng(4)
    peaks = [3000.0] * 4 + [40.0] * 16
    phases = rng.uniform(-0.5, 0.5, (len(peaks), 2))
    windows = _windows(psf_reference, peaks, phases, rng)
    settings = StarsBuildSettings(**{**_fields(OPEN), "min_effective_stars": 6.0})

    with pytest.raises(PSFStageError, match="effective number of stars") as stop:
        _core_fit(windows, phases, settings)

    assert stop.value.record["runs"][-1]["coverage"]["n_effective"] < 6.0


# --- Stops of the route ---------------------------------------------------------------


def test_a_footprint_smaller_than_the_blend_radius_is_refused(noisy_field) -> None:
    selection = _select(
        noisy_field["image"],
        noisy_field["labels"],
        noisy_field["excluded"],
        scale=1.0,
        min_peak_sigma=30.0,
        min_half_size=7,
        max_half_size=7,
    )

    with pytest.raises(PSFStageError, match="smaller than the blend radius") as stop:
        build_psf_from_stars(
            noisy_field["image"],
            selection,
            labels=noisy_field["labels"],
            excluded=noisy_field["excluded"],
            settings=DEFAULT,
        )

    assert stop.value.record["footprint"]["half_size"] == 7
    assert stop.value.record["footprint"]["core_radius"] == 8.0


def test_a_star_field_narrower_than_the_domain_stops_unless_declared(
    psf_reference,
) -> None:
    field = _noisy(psf_reference, fwhm=2.2, seed=8)

    with pytest.raises(PSFStageError, match="accept_outside_domain") as stop:
        _build(field)

    record = stop.value.record

    assert record["domain"]["state"] == "outside"
    assert record["domain"]["width"] < 2.498
    assert record["route"] == "stars"
    assert record["regression"]["n_stars"] >= 16
    assert "encircled_energy" in record["profile"]

    build = _build(field, accept_outside_domain=True)

    assert build.psf.record["domain"]["state"] == "outside_declared"
    assert any("accept_outside_domain" in text for text in build.psf.warnings)


def test_a_cutout_with_excluded_pixels_and_invalid_arguments_are_refused(
    noisy_field,
) -> None:
    star = noisy_field["selection"].stars[0]
    excluded = noisy_field["excluded"].copy()
    excluded[int(np.rint(star["y"])) + 3, int(np.rint(star["x"]))] = True
    arguments = {
        "labels": noisy_field["labels"],
        "excluded": excluded,
        "settings": DEFAULT,
    }

    with pytest.raises(PSFStageError, match="another mask") as stop:
        build_psf_from_stars(
            noisy_field["image"], noisy_field["selection"], **arguments
        )

    assert stop.value.record["stars"][0]["label"] == star["label"]

    with pytest.raises(TypeError, match="StarSelection"):
        build_psf_from_stars(
            noisy_field["image"],
            list(noisy_field["selection"].stars),
            labels=noisy_field["labels"],
            excluded=noisy_field["excluded"],
            settings=DEFAULT,
        )

    with pytest.raises(ValueError, match="shape of the image"):
        build_psf_from_stars(
            noisy_field["image"],
            noisy_field["selection"],
            labels=noisy_field["labels"],
            excluded=noisy_field["excluded"][:, :-1],
            settings=DEFAULT,
        )


# --- Identity, record and products ----------------------------------------------------


def test_the_identity_follows_the_inputs_and_the_settings(
    noisy_field, monkeypatch
) -> None:
    first = _build(noisy_field)
    record = first.psf.record

    assert isinstance(first, StarsBuild)
    assert isinstance(first.fit, StarsFit)
    assert _build(noisy_field).psf.identity == first.psf.identity
    assert _build(noisy_field, clip_sigma=6.0).psf.identity != first.psf.identity
    assert record["identity"] == first.psf.identity
    assert record["settings"]["wings"] == wings_rule()
    assert record["settings"]["checks"] == checks_rule()
    assert record["settings"]["rule"] == builder.rule()
    assert record["settings"]["selection"] == noisy_field["selection"].digest()
    assert psf_from_product(first.psf.product()).identity == first.psf.identity
    assert json.loads(json.dumps(dict(record))) == dict(record)

    changed = noisy_field["image"].copy()
    changed[0, 0] += 1.0

    assert (
        _build({**noisy_field, "image": changed}).psf.identity != first.psf.identity
    )

    with monkeypatch.context() as patched:
        patched.setattr(from_file, "RATIO_MINIMUM_RINGS", 4)

        assert _build(noisy_field).psf.identity != first.psf.identity

    monkeypatch.setattr(domain, "DOMAIN_LOW", 2.49)

    assert _build(noisy_field).psf.identity != first.psf.identity


def test_the_record_holds_every_star_and_the_bootstrap_interval(noisy_field) -> None:
    build = _build(noisy_field, floor_bootstrap=20, seed=7)
    again = _build(noisy_field, floor_bootstrap=20, seed=7)
    record = build.psf.record
    floor = record["floor"]
    kept = [star for star in record["stars"] if star["fate"] == "kept"]

    assert floor["bootstrap"]["replicates"] == 20
    assert floor["bootstrap"]["seed"] == 7
    assert floor["bootstrap"]["correlation"] is None
    assert "conditional on the stars" in floor["bootstrap"]["conditional"]
    assert floor["interval"] == again.psf.record["floor"]["interval"]
    assert 0.0 <= floor["interval"][0] <= floor["interval"][1] < 1.0
    assert floor["before_clip"] >= 0.0 and floor["after_clip"] == floor["value"]
    assert len(kept) == record["regression"]["n_stars"] == len(build.fit.weights)
    assert sum(star["weight_share"] for star in kept) == pytest.approx(1.0)

    for star in kept:
        for key in (
            "phase",
            "flux",
            "flux_after_clipping",
            "flagged_pixels",
            "sky",
            "noise",
            "leverage",
            "z_rms",
            "z_max",
        ):
            assert key in star

    assert len(record["regression"]["vif"]) == 121
    assert len(record["regression"]["sigma_k"]) == 121
    assert record["regression"]["practical_minimum"].startswith("at least 16 stars")
    assert record["noise"]["gain"] == GAIN
    assert record["noise"]["correlation"] is None
    # The way from the stars declares no reference aperture of the flux; its
    # flux convention holds the keys of every form, None but the words.
    assert record["flux_convention"] == {
        "reference_aperture_arcsec": None,
        "source": None,
        "factor": None,
        "factor_alternative": None,
        "applied": (
            "none: the fitted flux is the flux within the support, and with the "
            "wings of the stars within the radius beyond which the kernel is "
            "zero; no reference aperture was declared"
        ),
        "declared": False,
    }
    assert build.psf.route == "stars"
    assert build.psf.cube.shape == (11, 11, SUPPORT, SUPPORT)
    assert not build.fit.windows.flags.writeable

    with pytest.raises(ValueError, match="seed is required"):
        StarsBuildSettings(**{**_fields(DEFAULT), "floor_bootstrap": 5})


def test_the_bootstrap_draws_the_declared_correlation(noisy_field) -> None:
    """The noise of the bootstrap of the floor with a declared correlation.

    The correlation of white noise convolved by ``c`` outer ``c``, ``c =
    (0.293, 1, 0.293)``, normalised to unit variance: 0.50 and 0.073 at one
    and two pixels along an axis, sum 4.61, a positive spectrum. The noise is
    white noise convolved by the filter whose spectrum is the square root of
    the spectrum of the correlation, cut to windows of 25 px. Independent
    answer: the declared correlation. Tolerance: 0.02 on the variance and on
    the correlation at five lags over 400 windows, six times the standard
    error of the estimates, about 3e-3. A build that declares the correlation
    records it in its bootstrap, and the interval differs from the white one.
    """
    row = np.array([0.293, 1.0, 0.293])
    smoothing = np.outer(row, row)
    smoothing /= math.sqrt((smoothing**2).sum())
    correlation = ndimage.correlate(np.pad(smoothing, 1), smoothing, mode="constant")
    correlation /= correlation[2, 2]
    side = 2 * HALF + 1
    colour, information = builder._noise_filter(correlation, side)
    noise = builder._bootstrap_noise(
        np.random.default_rng(41), 400, np.ones(side * side, dtype=bool), side, colour
    ).reshape(400, side, side)

    def lagged(dy, dx):
        first = noise[:, : side - dy, : side - dx]
        second = noise[:, dy:, dx:]

        return float(np.mean(first * second))

    assert information["negative_spectrum_share"] < 1.0e-12
    assert information["grid"] >= side + 2
    assert lagged(0, 0) == pytest.approx(1.0, abs=0.02)

    for dy, dx in ((0, 1), (1, 0), (0, 2), (1, 1), (2, 2)):
        assert lagged(dy, dx) == pytest.approx(correlation[2 + dy, 2 + dx], abs=0.02)

    white = _build(noisy_field, floor_bootstrap=20, seed=7)
    correlated = _build(
        noisy_field, floor_bootstrap=20, seed=7, noise_correlation=correlation
    )
    section = correlated.psf.record["floor"]["bootstrap"]

    assert section["correlation"]["grid"] >= side + 2
    assert "with the declared correlation" in section["noise"]
    assert section["replicates"] == 20 and section["failed"] == 0
    assert section["interval"] != white.psf.record["floor"]["bootstrap"]["interval"]


def test_the_score_of_the_floor_is_centred_for_gaussian_residuals() -> None:
    """The offset ``beta(c) = E[min(Z**2, c**2)]`` of the bounded score.

    Independent answer: the integral of ``min(z**2, c**2)`` against the
    standard normal density, by quadrature. Tolerance: 1e-10, the precision of
    the quadrature. At ``c = 5``, ``beta`` is 1 - 1.1e-6, so the bound leaves
    the score of Gaussian residuals unbiased to that level.
    """
    for c in (3.0, 5.0):
        inner, _ = integrate.quad(lambda z: z * z * stats.norm.pdf(z), -c, c)
        expected = inner + 2.0 * c * c * stats.norm.sf(c)

        assert builder._score_offset(c) == pytest.approx(expected, abs=1.0e-10)

    assert 1.0 - builder._score_offset(5.0) == pytest.approx(1.108e-6, rel=1.0e-3)


def test_the_profile_of_the_stars_and_the_correlation_of_the_noise(
    noisy_field,
) -> None:
    white = _build(noisy_field)
    # A correlation of the noise that sums to 4, such as a resampled image's.
    kernel = np.full((3, 3), 3.0 / 8.0)
    kernel[1, 1] = 1.0
    correlated = _build(noisy_field, noise_correlation=kernel)

    profile = star_profile(
        noisy_field["image"],
        noisy_field["selection"].stars,
        labels=noisy_field["labels"],
        excluded=noisy_field["excluded"],
        half=white.fit.half,
        settings=DEFAULT,
    )

    assert profile.as_record() == white.fit.profile.as_record()
    assert correlated.fit.profile.correlation_factor == 2.0
    assert np.allclose(correlated.fit.profile.error, 2.0 * profile.error)
    assert np.array_equal(correlated.psf.cube, white.psf.cube)
    assert correlated.psf.identity != white.psf.identity
    energy = white.psf.record["profile"]["encircled_energy"]
    doubled = correlated.psf.record["profile"]["encircled_energy"]

    for radius in ("8", "20", "64"):
        assert doubled[radius]["value"] == energy[radius]["value"]
        assert doubled[radius]["error"] == pytest.approx(2.0 * energy[radius]["error"])

    assert energy["8"]["error"] > 0.0
    assert correlated.psf.record["noise"]["correlation"]["sum"] == 4.0
    assert correlated.psf.record["noise"]["white_noise_declared"] is False
    assert white.psf.record["noise"]["white_noise_declared"] is True
    assert white.psf.record["profile"]["negative_rings_flux"] >= 0.0
    modes = white.psf.record["profile"]["azimuthal_modes"]

    assert modes and all(ring["outer"] <= 30.0 for ring in modes)
    assert all(
        [entry[0] for entry in ring["modes"]] == list(range(1, 9)) for ring in modes
    )


def test_the_azimuthal_modes_see_an_elongated_psf(psf_reference) -> None:
    """Stars of a Gaussian PSF of axis ratio 0.7 against circular ones.

    Sixteen stars of each, a Gaussian of 3 px before the pixel at random
    sub-pixel positions, with noise. The second azimuthal mode of the
    elongated profile is tens of per cent of the azimuthal mean within 5 px
    and well above its error; the circular profile keeps residual modes of a few
    per cent there, from the sampling of the rings by pixels and the square
    pixel, so the modes show structure well above that level.
    """
    radii = BuilderSettings(
        sky_inner_radius=30.0,
        sky_outer_radius=45.0,
        mask_growth_pixels=5,
        support_half_size=SUPPORT // 2,
    )
    amplitudes = {}

    for name, ratio in (("circular", 1.0), ("elongated", 0.7)):
        transfer = psf_reference.gaussian(3.0, axis_ratio=ratio, angle=0.3)
        rng = np.random.default_rng(9)
        stars = [
            (
                50.0 + 60.0 * (index % 4) + rng.uniform(-0.5, 0.5),
                50.0 + 60.0 * (index // 4) + rng.uniform(-0.5, 0.5),
                3.0e4,
                transfer,
            )
            for index in range(16)
        ]
        light = _place(psf_reference, (280, 280), stars)
        image = SKY + light + rng.normal(size=light.shape)
        labels = _labels(light, 3.0)
        excluded = np.zeros(light.shape, dtype=bool)
        selection = _select(image, labels, excluded, scale=1.0)
        segments = labels.astype(np.int64)
        usable, _ = builder._extract(
            image, segments, excluded, selection.stars, 12, radii
        )
        profiles = builder._ring_profiles(image, segments, excluded, usable, radii)
        profile = builder._combined_profile(profiles, radii.ring_edges, 12, 1.0)
        rings = builder._azimuthal_modes(
            image, segments, excluded, usable, radii, profile
        )
        amplitudes[name] = {
            ring["inner"]: {
                mode: (value, error) for mode, value, error in ring["modes"]
            }
            for ring in rings
        }

    for inner in (2.0, 3.0, 4.0):
        value, error = amplitudes["elongated"][inner][2]
        circular, _ = amplitudes["circular"][inner][2]

        assert value > 10.0 * error
        assert value > 10.0 * circular


# --- Settings -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"gain": None}, ValueError, "source_variance_absent"),
        ({"gain_source": None}, ValueError, "gain_source"),
        ({"source_variance_absent": True}, ValueError, "together"),
        ({"gain": -1.0}, ValueError, "positive finite"),
        ({"support": 40}, ValueError, "odd"),
        ({"support": 15}, ValueError, "at least 17"),
        ({"max_leverage": 1.5}, ValueError, r"\(0, 1\]"),
        ({"max_vif": 0.5}, ValueError, "at least 1"),
        ({"max_clipped_share": 1.0}, ValueError, r"\[0, 1\)"),
        ({"clip_sigma": 0.0}, ValueError, "positive finite"),
        ({"floor_bootstrap": 10}, ValueError, "seed is required"),
        ({"sky_inner_radius": 10.0}, ValueError, "half-side of the support"),
        ({"noise_correlation": np.ones((2, 2))}, ValueError, "odd side"),
        ({"noise_correlation": np.full((3, 3), 0.5)}, ValueError, "1 at its centre"),
        (
            {"noise_correlation": np.array([[0, 0, 0], [0.2, 1.0, 0.0], [0, 0, 0]])},
            ValueError,
            "symmetric",
        ),
        (
            {"noise_correlation": np.array([[0, -0.1, 0], [0, 1.0, 0], [0, -0.1, 0]])},
            ValueError,
            "below 1",
        ),
        ({"accept_outside_domain": 1}, TypeError, "bool"),
    ],
)
def test_the_settings_refuse_values_outside_their_range(
    changes, error, message
) -> None:
    base = {
        "gain": GAIN,
        "gain_source": "the tests",
        "noise_correlation": None,
        "floor_bootstrap": 0,
    }

    with pytest.raises(error, match=message):
        StarsBuildSettings(**{**base, **changes})


def test_the_noise_correlation_is_declared() -> None:
    # The noise correlation has no default, as the gain: settings that leave it
    # out are refused; None declares white noise, which the record of a build
    # keeps (the test of the profile of the stars and the correlation below).
    with pytest.raises(TypeError, match="noise_correlation"):
        StarsBuildSettings(gain=GAIN, gain_source="the tests", floor_bootstrap=0)

    assert StarsBuildSettings(**_fields(DEFAULT)).noise_correlation is None


def test_the_settings_and_the_rules_are_records() -> None:
    settings = StarsBuildSettings(
        gain=None,
        source_variance_absent=True,
        noise_correlation=None,
        floor_bootstrap=0,
    )
    words = builder.rule()

    assert settings.support == DEFAULT_SUPPORT
    assert settings.correlation_factor == 1.0
    assert json.loads(json.dumps(settings.as_record())) == settings.as_record()
    assert settings.builder_settings().support_half_size == DEFAULT_SUPPORT // 2
    assert json.loads(json.dumps(words)) == words
    assert words["core_radius"] == 8.0
    assert words["clip_passes"] == builder.CLIP_PASSES == 6
    assert words["testable_stars"] == builder.TESTABLE_STARS == 8
    assert "testable_stars stars are left" in words["clip"]
    assert words["negative_rings_limit"] == builder.NEGATIVE_RINGS_LIMIT == 1.0e-3
    assert builder.NEGATIVE_RINGS_LIMIT is from_file.NEGATIVE_RINGS_LIMIT
    assert words["selection"]["coverage_box"] == 5
    assert "sum (B / Var) [min(z^2, c^2) - beta(c)] = 0" in words["floor"]
    assert "Var(r_ik) = A + theta B = sum_j ((I - H)_ij)^2 V_jk" in words["floor"]
    assert "conditional on the stars" in words["bootstrap"]
    assert "clip_iterations" not in settings.as_record()


# --- The default support --------------------------------------------------------------


def test_a_build_at_the_default_support(psf_reference) -> None:
    rng = np.random.default_rng(12)
    transfer = psf_reference.moffat(2.8)
    phases = (np.arange(4) + 0.5) / 4 - 0.5
    stars = []

    for index in range(16):
        x = 200.0 + 110.0 * (index % 4) - phases[index % 4]
        y = 200.0 + 110.0 * (index // 4) - phases[(index // 4 + index) % 4]
        stars.append((x, y, 3.0e4, transfer))

    light = _place(psf_reference, (730, 730), stars, size=161, period=512)
    image = SKY + light + rng.normal(size=light.shape) * np.sqrt(1.0 + light / GAIN)
    labels = _labels(light, 3.0)
    excluded = np.zeros(light.shape, dtype=bool)
    selection = _select(image, labels, excluded, scale=1.0, min_peak_sigma=30.0)
    settings = StarsBuildSettings(
        gain=GAIN, gain_source="the tests", noise_correlation=None, floor_bootstrap=0
    )

    build = build_psf_from_stars(
        image, selection, labels=labels, excluded=excluded, settings=settings
    )

    assert build.psf.cube.shape == (11, 11, DEFAULT_SUPPORT, DEFAULT_SUPPORT)
    assert build.psf.record["regression"]["n_stars"] == 16
    assert build.psf.record["domain"]["state"] == "inside"
    assert build.psf.record["profile"]["outer"][-1] == 64.0
