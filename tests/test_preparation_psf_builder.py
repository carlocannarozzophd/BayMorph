"""The PSF of an image from its stars: the build of the way from the stars.

The tests place exact effective PSFs, Moffat profiles of index 2.5 seen
through square pixels (the ``psf_reference`` fixture of ``tests/conftest.py``),
in star fields, or cut them directly into the windows of the regression, with
Gaussian noise of the sky and of the light through a gain. They check:

- without noise, the cube equals the exact cube within the error of the
  quadratic model in the phase, and the empirical PSF builder gives the same
  cube for the same stars;
- the geometries of the phases that leave the phase quadratic undetermined
  are refused by the inflation of the variance or the spread of the phases;
  the inflation of an ideal uniform design has its known values, and the
  variance of the kernel summed over the core is the square of its standard
  deviation;
- the stars of the 16 members of a drizzled tile, with a scatter of 2 per cent
  in their sizes, are not dropped by the clipping; a cosmic ray beside the star
  of the highest leverage is flagged or the field refused, never left silently
  in the kernel, and the floor is solved again after the clipping;
- the floor follows the scatter of the sizes; a dominant star is held to its
  floor; too few effective stars, a footprint smaller than the blend radius
  and a width outside the rendering domain stop the build, each with its
  record;
- the identity, the bootstrap interval of the floor, the profile of the stars
  with its azimuthal modes and the correlation of the noise, the settings,
  the arguments, and a build at the default support.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy import ndimage

import baymorph.preparation.psf.builder as builder
import baymorph.preparation.psf.domain as domain
import baymorph.preparation.psf.from_file as from_file
from baymorph.pipeline.empirical_psf_builder import (
    BuilderSettings,
    build_empirical_psf,
)
from baymorph.preparation.psf import (
    DEFAULT_SUPPORT,
    PSFStageError,
    StarSelectionSettings,
    StarsBuild,
    StarsBuildSettings,
    StarsFit,
    build_psf_from_stars,
    psf_from_product,
    select_psf_stars,
    star_profile,
)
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
    """Return whether a pass of the clipping flagged a pixel of a star."""
    for current in record["runs"]:
        if star not in current["stars"]:
            continue

        position = current["stars"].index(star)

        for done in current.get("clip", {}).get("passes", []):
            for index, where, z in done["clipped"]:
                if index == position and where == pixel and abs(z) > clip_sigma:
                    return True

    return False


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


def test_the_old_builder_gives_the_same_cube(grid_light) -> None:
    """The same stars through the empirical PSF builder.

    The 25 stars without noise, with noise of 300 in their sky rings against
    fluxes of 2e5 and the variance of their light declared absent: the weights
    of the two builders are proportional, the floor is zero and nothing is
    clipped, so the regression, the profile and the kernels must agree.
    Independent answer: the cube of ``build_empirical_psf``. Tolerance: 1e-12,
    the precision of the arithmetic.
    """
    image, labels, excluded = _grid_field(
        grid_light, flux=2.0e5, ring_noise=300.0, seed=5
    )
    selection = _select(image, labels, excluded, scale=300.0)
    settings = StarsBuildSettings(
        support=SUPPORT,
        gain=None,
        source_variance_absent=True,
        floor_bootstrap=0,
        **RING,
    )

    build = build_psf_from_stars(
        image, selection, labels=labels, excluded=excluded, settings=settings
    )
    old = build_empirical_psf(
        image,
        [dict(star) for star in selection.stars],
        labels,
        BuilderSettings(
            sky_inner_radius=RING["sky_inner_radius"],
            sky_outer_radius=RING["sky_outer_radius"],
            mask_growth_pixels=5,
            support_half_size=SUPPORT // 2,
        ),
    )

    record = build.psf.record

    assert record["floor"]["truncated_at_zero"] is True
    assert all(star["clipped"] == [] for star in record["stars"])
    assert record["limitations"][0]["declaration"] == "source_variance_absent"
    assert np.abs(build.psf.cube - old.subpixel_kernels).max() <= 1.0e-12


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
    assert coverage["vif_max"] == coverage["vif"][120]


def test_the_variance_of_the_kernel_summed_over_the_core_is_its_sigma_k(
    noisy_field,
) -> None:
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
    drop a star. Independent answer: with the exact variance of the residuals
    the same list drops no star in any of 300 fields of a Gaussian PSF of
    3.4 px, against 92 per cent of the fields with the variance V (1 - h).
    Tolerance: no star dropped in at least 95 of the 100 fields; here no field
    drops a star.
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
    """A cosmic ray of 100 times the noise of the sky, 6 px from the star of the
    highest leverage of a field of ten stars.

    Twenty fields, ten of the peak signal-to-noise ratios of the ten stars about
    a target of the tile and ten of ten stars of peak 300, at uniform random
    phases. The star of the highest leverage is found without the ray, with
    the bounds open. Independent answer: the residual of the ray is clipped,
    or the leverage bound refuses the field, so that the ray never enters the
    kernel unflagged. Tolerance: none; every field is one or the other, and a
    field whose clipping then leaves fewer than six stars at the pixel of the
    ray is refused with the ray flagged in its record.
    """
    rng = np.random.default_rng(11)
    side = 2 * HALF + 1
    pixel = HALF * side + HALF + 6
    outcomes = {"leverage": 0, "flagged": 0}

    for peaks in [TEN] * 10 + [[300.0] * 10] * 10:
        phases = rng.uniform(-0.5, 0.5, (10, 2))
        windows = _windows(psf_reference, peaks, phases, rng)
        clean, _ = _core_fit(windows, phases, OPEN)
        star = int(clean.active[np.argmax(np.diag(clean.step.regression.hat))])
        windows[star, HALF, HALF + 6] += 100.0

        try:
            fit, record = _core_fit(windows, phases, DEFAULT)
        except PSFStageError as stop:
            if "leverage" in str(stop):
                current = stop.record["runs"][-1]
                leverages = current.get("leverages_final", current["leverages"])

                assert max(leverages) > DEFAULT.max_leverage
                outcomes["leverage"] += 1
            else:
                assert _ray_flagged(stop.record, star, pixel)
                outcomes["flagged"] += 1

            continue

        assert star in fit.active
        position = list(fit.active).index(star)

        assert fit.clip[position, pixel]
        assert _ray_flagged(record, star, pixel)
        outcomes["flagged"] += 1

    assert outcomes["leverage"] + outcomes["flagged"] == 20
    assert outcomes["flagged"] > 0


def test_the_floor_is_solved_again_after_a_cosmic_ray_is_clipped(
    psf_reference,
) -> None:
    rng = np.random.default_rng(31)
    phases = rng.uniform(-0.5, 0.5, (len(TILE), 2))
    windows = _windows(psf_reference, TILE, phases, rng)
    clean, _ = _core_fit(windows, phases, OPEN)
    leverages = np.diag(clean.step.regression.hat)
    star = int(np.argsort(leverages)[len(leverages) // 2])
    side = 2 * HALF + 1
    windows[star, HALF, HALF + 6] += 100.0

    fit, record = _core_fit(windows, phases, OPEN)

    current = record["runs"][-1]["clip"]
    first = current["passes"][0]["clipped"]

    assert [star, HALF * side + HALF + 6] in [entry[:2] for entry in first]
    assert current["floor_before"] > 2.0 * current["floor_after"]
    assert fit.floor_before_clip == current["floor_before"]
    assert fit.step.floor == current["floor_after"]
    assert current["converged"] is True


# --- The floor and the weights --------------------------------------------------------


def test_the_floor_follows_the_scatter_of_the_sizes(psf_reference) -> None:
    """The floor of the tile's 16 stars with and without a scatter of sizes.

    Without a scatter of sizes the floor holds the error of the phase model
    only and is truncated at zero in a part of the fields (a third of them in
    longer runs); with a scatter of 2 per cent it is larger in the median and
    almost never zero.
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
    assert floor["interval"] == again.psf.record["floor"]["interval"]
    assert 0.0 <= floor["interval"][0] <= floor["interval"][1] < 1.0
    assert floor["before_clip"] >= 0.0 and floor["after_clip"] == floor["value"]
    assert len(kept) == record["regression"]["n_stars"] == len(build.fit.weights)
    assert sum(star["weight_share"] for star in kept) == pytest.approx(1.0)

    for star in kept:
        for key in ("phase", "flux", "sky", "noise", "leverage", "z_rms", "z_max"):
            assert key in star

    assert len(record["regression"]["vif"]) == 121
    assert len(record["regression"]["sigma_k"]) == 121
    assert record["regression"]["practical_minimum"].startswith("at least 16 stars")
    assert record["noise"]["gain"] == GAIN
    assert record["noise"]["correlation"] is None
    assert build.psf.route == "stars"
    assert build.psf.cube.shape == (11, 11, SUPPORT, SUPPORT)
    assert not build.fit.windows.flags.writeable

    with pytest.raises(ValueError, match="seed is required"):
        StarsBuildSettings(**{**_fields(DEFAULT), "floor_bootstrap": 5})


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
        ({"clip_iterations": -1}, ValueError, "at least 0"),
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
    base = {"gain": GAIN, "gain_source": "the tests", "floor_bootstrap": 0}

    with pytest.raises(error, match=message):
        StarsBuildSettings(**{**base, **changes})


def test_the_settings_and_the_rules_are_records() -> None:
    settings = StarsBuildSettings(
        gain=None, source_variance_absent=True, floor_bootstrap=0
    )
    words = builder.rule()

    assert settings.support == DEFAULT_SUPPORT
    assert settings.correlation_factor == 1.0
    assert json.loads(json.dumps(settings.as_record())) == settings.as_record()
    assert settings.builder_settings().support_half_size == DEFAULT_SUPPORT // 2
    assert json.loads(json.dumps(words)) == words
    assert words["core_radius"] == 8.0
    assert words["selection"]["coverage_box"] == 5
    assert "Var(r_ik) = sum_j ((I - H)_ij)^2 V_jk" in words["floor"]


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
    settings = StarsBuildSettings(gain=GAIN, gain_source="the tests", floor_bootstrap=0)

    build = build_psf_from_stars(
        image, selection, labels=labels, excluded=excluded, settings=settings
    )

    assert build.psf.cube.shape == (11, 11, DEFAULT_SUPPORT, DEFAULT_SUPPORT)
    assert build.psf.record["regression"]["n_stars"] == 16
    assert build.psf.record["domain"]["state"] == "inside"
    assert build.psf.record["profile"]["outer"][-1] == 64.0
