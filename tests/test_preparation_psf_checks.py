"""The checks of a PSF: the centring of its phases, the stars, the target.

The tests use exact effective PSFs, Moffat profiles of index 2.5 seen through
square pixels (the ``psf_reference`` fixture of ``tests/conftest.py``), as
models and as stars, on synthetic images with Gaussian noise of the sky and of
the light through a gain. They check:

- the shared definitions: the three states of a mean, Kish's number, the
  quantiles of Student's t, the effective PSF as a continuous function, which
  returns the cube at its phases and the exact PSF between them, and the
  templates of the modes against exact dilations and shears;
- the centring of every phase: an exact cube passes, a family shifted by
  0.1 px fails, the delta method for the iterated window centroid reproduces
  the spread of the centroid over noise realisations and needs its factor
  ``(I - J)^-1``, the correlation enters as the dense sum says, an offset
  within the noise of the kernel warns, and the way from the stars gives its
  variance and its correlation to the check;
- the comparison with the stars: the kernel without a star in closed form
  equals the regression solved again without it, and blends its wings as
  the way from the stars does; the share of each phase of a kernel made
  from the stars that setting its negative values to zero removes is
  recorded, with a warning above its level, and so is the clip of the
  kernels without a star and of the dilations of a model, and the flux that
  setting the negative rings of the profile of the other stars to zero adds;
  a phase without a positive sum before the clip, or with a value that is
  not finite, stops the build, a variant and a dilation, the dilation with
  what it measured; a star equal to its model reads no mode; with the right
  PSF the modes rarely fail, for both ways; a kernel too large, a shear and
  a deficit of the wings fail; only the size mode stops, and an
  inconclusive one only a PSF from a file; a mode that no star measures has
  no mean; the slope of the sizes of the stars on the sizes of the models;
  the correlated noise in the fit; the product and the arguments;
- the PSF at the target: the coverage of the interval of the intrinsic
  scatter, the carried bound of the scatter, its closed form, its exact
  level and the coverage of the size at the target that it gives, the
  variance of the plane at the target, the size systematic of each way, the
  modes that did not pass, recorded without a term in it, the gradient term
  from the effective position of the kernel to the target, which recovers a
  known gradient, keeps its power and does not take the offset of the
  reference from an elliptical PSF for one, the jackknife, the variants with
  the checks they would fail and the variants that cannot be made, and the
  witnesses of a coadd.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re

import numpy as np
import pytest
from scipy import ndimage, stats
from scipy.special import erf

import baymorph.preparation.psf.builder as builder
import baymorph.preparation.psf.checks as checks
import baymorph.preparation.psf.domain as domain
from baymorph.pipeline.empirical_psf_builder import (
    WINDOW_RULE,
    BuilderSettings,
    subpixel_kernels,
)
from baymorph.preparation.psf import (
    PSFStageError,
    StarSelection,
    StarsBuildSettings,
    build_psf_from_stars,
    half_maximum_width,
)
from baymorph.preparation.psf.checks import (
    CENTRING_Z,
    MODES,
    PSF_CHECK_STAGE,
    PSFCheck,
    StarCheckSettings,
    centring_rule,
    check_centring,
    check_psf_against_stars,
    effective_evaluator,
    jackknife_sd,
    kish,
    mode_templates,
    psf_at_target,
    psf_variants,
    t_quantile,
    three_states,
)
from baymorph.preparation.psf.product import ImagePSF, assemble_psf, checks_rule
from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR
from baymorph.simulation.psf import GaussianPSF

CENTRE = (SUBPIXEL_FACTOR - 1) // 2
"""Index of the zero phase along each axis of a cube."""

PHASES = (np.arange(SUBPIXEL_FACTOR) - CENTRE) / SUBPIXEL_FACTOR
"""The phases of each axis of a cube."""

SUPPORT = 51
"""Side of the exact cubes of the models and of the stars, in pixels: their
half-side of 25 px reaches the stamps of the stars and the annulus of the
wings out to 20 px."""

STAMP = 22
"""Half-side, in pixels, of the stamp of each star on the images."""

TILE = [973, 100, 30, 349, 137, 960, 59, 34, 411, 826, 870, 212, 139, 627, 1069, 411]
"""Peak signal-to-noise ratios of 16 stars of a drizzled tile of the Advanced
Camera for Surveys, in units of the noise of the sky."""

SKY = 1000.0
"""Level of the sky of the images."""

GAIN = 16.0
"""Gain of the noise of the light."""

SPACING = 60
"""Distance between the stars of the images, in pixels."""

RING = BuilderSettings(
    sky_inner_radius=30.0,
    sky_outer_radius=45.0,
    mask_growth_pixels=5,
    support_half_size=22,
)
"""The far ring of the stars of the images and the growth of the masks."""

OPEN = {
    "support": 45,
    "gain": GAIN,
    "gain_source": "the tests",
    "noise_correlation": None,
    "floor_bootstrap": 0,
    "max_leverage": 1.0,
    "max_vif": 1.0e12,
    "min_effective_stars": 1.0,
    "min_phase_spread": 0.0,
    "sky_inner_radius": 30.0,
    "sky_outer_radius": 45.0,
}
"""Settings of a build from the stars that refuse no geometry of the phases."""

DECLARED = StarCheckSettings(accept_inconclusive=MODES)
"""Settings that declare every mode, so that only a fail stops."""


# --- Helpers ------------------------------------------------------------------------


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _dilated_cube(psf_reference, transfer, scale, *, support=SUPPORT):
    """Return the exact effective PSF dilated by ``scale`` at every phase.

    The effective PSF ``E`` becomes ``E(x / s) / s**2``, whose transfer
    function is that of ``E`` at ``s`` times the frequency.
    """
    effective = psf_reference.with_pixel(transfer)
    shifts = [(px, py) for py in PHASES for px in PHASES]
    samples = psf_reference.samples(
        lambda u, v: effective(scale * u, scale * v),
        step=1.0,
        size=support,
        shifts=shifts,
        period=256,
    )
    samples /= samples.sum(axis=(-2, -1), keepdims=True)

    return samples.reshape(SUBPIXEL_FACTOR, SUBPIXEL_FACTOR, support, support)


def _model(cube, name: str) -> ImagePSF:
    """Return a PSF from a file made of a cube, as the way from a file ends."""
    identity = _digest(name)

    return assemble_psf(
        cube[CENTRE, CENTRE],
        cube,
        route="file",
        identity=identity,
        record={"identity": identity},
    )


def _wing_deficit(cube, deficit=0.02, radius=8.0):
    """Return a cube that lacks ``deficit`` of the flux beyond ``radius``.

    At every phase the pixels farther than ``radius`` from the centre lose
    that share of the flux, and the phase is normalised again.
    """
    result = np.empty_like(cube)
    half = cube.shape[-1] // 2
    offsets = np.arange(cube.shape[-1]) - half

    for j, py in enumerate(PHASES):
        for i, px in enumerate(PHASES):
            distance = np.hypot(offsets[None, :] + px, offsets[:, None] + py)
            kernel = cube[j, i].copy()
            beyond = distance > radius
            kernel[beyond] *= 1.0 - deficit / kernel[beyond].sum()
            result[j, i] = kernel / kernel.sum()

    return result


def _stamp(evaluator, phase, *, scale=1.0, shear=None):
    """Return the PSF at a phase, dilated by ``scale`` and sheared by ``shear``.

    ``shear`` is ``(e, angle)``: the stretch of the templates that gives a
    round profile the second-moment ellipticity ``e`` along ``angle``.
    """
    offsets = np.arange(-STAMP, STAMP + 1, dtype=float)
    x, y = np.broadcast_arrays(offsets[None, :] + phase[0], offsets[:, None] + phase[1])

    if shear is not None:
        e, angle = shear
        stretch = ((1.0 + e) / (1.0 - e)) ** 0.25
        cosine, sine = math.cos(angle), math.sin(angle)
        along = (cosine * x + sine * y) / stretch
        across = (-sine * x + cosine * y) * stretch
        x, y = cosine * along - sine * across, sine * along + cosine * across

    return evaluator(x / scale, y / scale) / scale**2


def _field(evaluator, peaks, rng, *, tau=0.0, shear=None, quiet=False, gradient=None):
    """Return an image of stars, its labels, its excluded pixels and its stars.

    The stars lie on a square grid ``SPACING`` px apart at random sub-pixel
    positions, each the effective PSF of ``evaluator`` dilated by
    ``exp(N(0, tau))``, whose logarithm each star carries as ``ln_size``, of
    peak ``peaks[i]`` times the noise of the sky, 1, with the noise of the sky
    and of the light through ``GAIN``; a quiet field holds only a noise of
    1e-6, without the noise of the light. A ``gradient`` ``(b, c)`` adds
    ``b (x - h) + c (y - h)`` to the ``ln s`` of every star, ``(h, h)`` the
    centre of the image, without changing the random draws.
    """
    count = len(peaks)
    row_length = math.ceil(math.sqrt(count))
    side = 2 * SPACING + (row_length - 1) * SPACING + 1
    centre = (side - 1) / 2.0
    peak = _stamp(evaluator, (0.0, 0.0)).max()
    light = np.zeros((side, side))
    stars = []

    for index, value in enumerate(peaks):
        x = SPACING + SPACING * (index % row_length) + rng.uniform(-0.5, 0.5)
        y = SPACING + SPACING * (index // row_length) + rng.uniform(-0.5, 0.5)
        column, row = math.floor(x + 0.5), math.floor(y + 0.5)
        scale = math.exp(rng.normal(0.0, tau)) if tau > 0.0 else 1.0

        if gradient is not None:
            scale *= math.exp(gradient[0] * (x - centre) + gradient[1] * (y - centre))

        stamp = _stamp(evaluator, (column - x, row - y), scale=scale, shear=shear)
        light[row - STAMP : row + STAMP + 1, column - STAMP : column + STAMP + 1] += (
            value / peak
        ) * stamp
        stars.append(
            {
                "x": x,
                "y": y,
                "peak_sigma": float(value),
                "half_size": 12,
                "ln_size": math.log(scale),
            }
        )

    if quiet:
        deviation = np.full(light.shape, 1.0e-6)
    else:
        deviation = np.sqrt(1.0 + np.clip(light, 0.0, None) / GAIN)

    image = SKY + light + rng.normal(size=light.shape) * deviation
    labels, _ = ndimage.label(light > 2.0)

    for star in stars:
        star["label"] = int(labels[round(star["y"]), round(star["x"])])

    return image, labels.astype(np.int32), np.zeros(light.shape, dtype=bool), stars


def _build(field):
    """Return the PSF made from the stars of a field, refusing no geometry."""
    image, labels, excluded, stars = field
    selection = StarSelection(stars=tuple(stars), record={}, warnings=())

    return build_psf_from_stars(
        image,
        selection,
        labels=labels,
        excluded=excluded,
        settings=StarsBuildSettings(**OPEN),
    )


def _compare(field, settings=DECLARED, gain=GAIN, **route):
    """Return the record of the comparison of a field, or of its stop."""
    image, labels, excluded, stars = field

    try:
        return check_psf_against_stars(
            image,
            stars,
            labels=labels,
            excluded=excluded,
            sky=RING,
            gain=gain,
            noise_correlation=None,
            settings=settings,
            **route,
        ).record
    except PSFStageError as stop:
        return stop.record


def _models(model, count=len(TILE)):
    return {index: model for index in range(count)}


@pytest.fixture(scope="module")
def exact(psf_reference):
    """The exact effective Moffat profile of 2.8 px, its cube and models."""
    transfer = psf_reference.moffat(2.8)
    cube = psf_reference.effective_cube(transfer, support=SUPPORT)

    return {
        "transfer": transfer,
        "cube": cube,
        "evaluator": effective_evaluator(cube),
        "model": _model(cube, "the exact Moffat of 2.8 px"),
    }


# --- The statistics of a mean -------------------------------------------------------


def test_the_three_states_follow_their_rule() -> None:
    nu = 7.0
    t_fail = stats.t.ppf(0.99865, nu)
    t_interval = stats.t.ppf(0.975, nu)

    passing = three_states(0.002, 0.003, 0.01, nu)
    failing = three_states(-0.03, 0.005, 0.01, nu)
    unclear = three_states(-0.03, 0.01, 0.01, nu)
    beside = three_states(0.009, 0.001, 0.01, nu)
    few = three_states(0.0, 0.001, 0.01, 1.5)
    exact = three_states(0.02, 0.0, 0.01, nu)

    assert passing["state"] == "pass"
    assert passing["interval"] == pytest.approx(
        [0.002 - t_interval * 0.003, 0.002 + t_interval * 0.003]
    )
    # 0.03 / 0.005 = 6 > t = 4.53: fails; 0.03 / 0.01 = 3 < 4.53: unclear.
    assert failing["state"] == "fail" and failing["t_fail"] == pytest.approx(t_fail)
    assert unclear["state"] == "inconclusive"
    # Inside the tolerance, but its interval crosses it.
    assert beside["state"] == "inconclusive"
    assert few["state"] == "inconclusive" and "too few stars" in few["reason"]
    assert "t_fail" not in few
    assert exact["state"] == "fail" and exact["ratio"] is None
    assert three_states(0.004, 0.0, 0.01, nu)["state"] == "pass"
    json.dumps([passing, failing, unclear, few, exact], allow_nan=False)

    with pytest.raises(ValueError, match="se >= 0"):
        three_states(0.0, -1.0, 0.01, nu)


def test_kish_the_t_quantiles_and_the_sidak_constant() -> None:
    assert kish(np.ones(16)) == pytest.approx(16.0)
    assert kish([4.0, 1.0, 1.0]) == pytest.approx(36.0 / 18.0)
    assert t_quantile(0.975, 7.0) == pytest.approx(stats.t.ppf(0.975, 7.0))
    assert t_quantile(0.99865, 7.5) == pytest.approx(stats.t.ppf(0.99865, 7.5))
    # The two-sided Sidak constant of 5 per cent over 242 offsets.
    alpha = 1.0 - 0.95 ** (1.0 / 242.0)

    assert CENTRING_Z == pytest.approx(stats.norm.isf(alpha / 2.0), abs=5e-4)

    for bad in ([], [-1.0, 1.0], [0.0, 0.0], [np.nan]):
        with pytest.raises(ValueError):
            kish(bad)

    with pytest.raises(ValueError):
        t_quantile(1.0, 3.0)


# --- The effective PSF and the templates --------------------------------------------


def test_the_evaluator_returns_the_cube_and_the_exact_psf_between_phases(
    psf_reference,
) -> None:
    """The cubic spline of the interleaved cube of a Moffat profile of 2.34 px.

    Independent answer: the cube itself at the 121 phases, and between them
    the exact effective PSF by Poisson summation of its transfer function,
    normalised on the support as the cube is. Tolerance: 1e-12 of the peak at
    the phases, rounding; 1e-4 of the peak between them, where the spline of
    samples 1/11 px apart errs by 1.35e-6 of the peak at most.
    """
    support = 41
    transfer = psf_reference.moffat(2.34)
    cube = psf_reference.effective_cube(transfer, support=support)
    evaluator = effective_evaluator(cube)
    peak = cube[CENTRE, CENTRE].max()

    at_phases = max(
        float(np.abs(evaluator.kernel((px, py), support // 2) - cube[j, i]).max())
        for j, py in enumerate(PHASES)
        for i, px in enumerate(PHASES)
    )
    shifts = [(0.5 / 11, 0.5 / 11), (3.5 / 11, -1.5 / 11), (-4.5 / 11, 4.5 / 11)]
    shifts += [
        tuple(value) for value in np.random.default_rng(7).uniform(-0.5, 0.5, (8, 2))
    ]
    exact = psf_reference.samples(
        psf_reference.with_pixel(transfer),
        step=1.0,
        size=support,
        shifts=shifts,
        period=256,
    )
    exact /= exact.sum(axis=(-2, -1), keepdims=True)
    between = max(
        float(np.abs(evaluator.kernel(shift, support // 2) - values).max())
        for shift, values in zip(shifts, exact, strict=True)
    )

    assert at_phases <= 1.0e-12 * peak
    assert between <= 1.0e-4 * peak

    with pytest.raises(ValueError, match="beyond the support"):
        evaluator(np.array([support // 2 + 1.0]), np.array([0.0]))


def _template_fit(evaluator, star, phase, width, half=12):
    """Fit a star without noise with the kernel and the templates at a phase."""
    templates = mode_templates(evaluator, phase, half=half)
    kernel = checks._ModelKernel(evaluator, phase, half)
    offsets = np.arange(2 * half + 1) - half
    distance = np.hypot(offsets[None, :] + phase[0], offsets[:, None] + phase[1])
    fit = checks._fit_star(
        star / star.sum(),
        np.full(star.shape, 1.0e-8),
        distance <= 3.0 * width,
        kernel,
        templates,
        None,
    )

    return fit["theta"]


def test_the_shear_templates_recover_a_known_ellipticity(psf_reference) -> None:
    """Stars stretched to the second-moment ellipticity 0.01 along x and x = y.

    The exact effective Moffat profiles of 2.34 and 2.8 px stretched by
    ``((1 + e) / (1 - e))**(1/4)`` along an axis and shrunk across it, which
    gives a round profile ``chi = e`` exactly, sampled by Poisson summation at
    two phases and fitted without noise. Independent answer: ``a_e1 = 0.01``
    and ``a_e2 = 0`` for the stretch along x, and the reverse along x = y.
    Tolerance: 1e-4, the size of the second-order terms of the stretch; the
    fits err by at most 2.2e-6.
    """
    e = 0.01
    stretch = ((1.0 + e) / (1.0 - e)) ** 0.25
    root = math.sqrt(0.5)

    for fwhm in (2.34, 2.8):
        transfer = psf_reference.moffat(fwhm)
        effective = psf_reference.with_pixel(transfer)
        cube = psf_reference.effective_cube(transfer, support=41)
        evaluator = effective_evaluator(cube)
        width = half_maximum_width(cube)

        def along_x(u, v, effective=effective):
            return effective(stretch * u, v / stretch)

        def along_diagonal(u, v, effective=effective):
            a, b = root * (u + v), root * (v - u)
            a, b = stretch * a, b / stretch
            return effective(root * (a - b), root * (a + b))

        for phase in ((0.0, 0.0), (0.3, -0.2)):
            for function, expected in (
                (along_x, (0.0, e, 0.0)),
                (along_diagonal, (0.0, 0.0, e)),
            ):
                star = psf_reference.samples(
                    function, step=1.0, size=25, shifts=[phase], period=256
                )[0]
                theta = _template_fit(evaluator, star, phase, width)

                assert theta[3:] == pytest.approx(expected, abs=1.0e-4), (fwhm, phase)


def test_the_size_template_recovers_a_dilation_to_first_order(psf_reference) -> None:
    """Stars dilated by 1 per cent and by its inverse, against the template.

    The exact effective Moffat profile of 2.8 px dilated by ``s = 1.01`` and
    ``1 / 1.01``, ``E(x / s) / s**2``, sampled at two phases and fitted
    without noise. Independent answer: the change of ``ln s``, ``+/-ln 1.01``.
    The linear model of the templates reads ``ln s`` with a second-order
    term, about ``-(ln s)**2``, the same at both signs: 0.00985 for a
    dilation by 1.01 (``ln 1.01 = 0.009950``). So the odd part of the two
    fits, ``(a(s) - a(1/s)) / 2``, is the first-order response, and must
    equal ``ln 1.01`` within 1e-6, while the even part, the second-order
    term, must be negative and below 1.2 ``(ln 1.01)**2`` in size.
    """
    transfer = psf_reference.moffat(2.8)
    effective = psf_reference.with_pixel(transfer)
    cube = psf_reference.effective_cube(transfer, support=41)
    evaluator = effective_evaluator(cube)
    step = math.log(1.01)

    for phase in ((0.0, 0.0), (-0.45, 0.41)):
        amplitudes = []

        for scale in (1.01, 1.0 / 1.01):
            star = psf_reference.samples(
                lambda u, v, scale=scale: effective(scale * u, scale * v),
                step=1.0,
                size=25,
                shifts=[phase],
                period=256,
            )[0]
            theta = _template_fit(evaluator, star, phase, 3.0)
            amplitudes.append(theta[3])

            assert abs(theta[4]) <= 1.0e-5 and abs(theta[5]) <= 1.0e-5

        odd = 0.5 * (amplitudes[0] - amplitudes[1])
        even = 0.5 * (amplitudes[0] + amplitudes[1])

        assert odd == pytest.approx(step, abs=1.0e-6)
        assert -1.2 * step**2 < even < 0.0


# --- The centring of every phase ------------------------------------------------------


def _shifted_cube(psf_reference, transfer, shift, *, support=41):
    """Return the exact effective cube with every phase moved by ``shift``."""
    shifts = [(px + shift[0], py + shift[1]) for py in PHASES for px in PHASES]
    samples = psf_reference.samples(
        psf_reference.with_pixel(transfer),
        step=1.0,
        size=support,
        shifts=shifts,
        period=256,
    )
    samples /= samples.sum(axis=(-2, -1), keepdims=True)

    return samples.reshape(SUBPIXEL_FACTOR, SUBPIXEL_FACTOR, support, support)


def test_an_exact_cube_passes_the_centring(psf_reference) -> None:
    """The exact effective Moffat profile of 2.8 px and a Gaussian through pixels.

    Independent answer: the centre of the phase ``p`` of an exact cube lies at
    ``h - p``. Tolerance: 1e-3 px, the bias of the window centroid of pixels,
    1.7e-4 px for this Moffat and 2e-5 px for the Gaussian, far inside the
    0.05 px of the check.
    """
    moffat = psf_reference.effective_cube(psf_reference.moffat(2.8), support=41)
    gaussian = GaussianPSF(2.6).subpixel_kernels(41)

    for cube in (moffat, gaussian):
        record, warnings = check_centring(cube)

        assert record["state"] == "pass"
        assert warnings == ()
        assert record["largest_offset"] <= 1.0e-3
        assert record["sigma"] is None
        assert len(record["offsets"]) == SUBPIXEL_FACTOR**2
        assert record["relation"]["x"]["slope_error_bound"] == 0.0
        json.dumps(record, allow_nan=False)


def test_a_family_shifted_by_a_tenth_of_a_pixel_fails_the_centring(
    psf_reference,
) -> None:
    """Every phase of the exact Moffat of 2.8 px moved by 0.1 px along x.

    Independent answer: the window centroid of every phase lies 0.1 px from
    where its phase says, along x, a constant shift of the family. Tolerance:
    1e-3 px on each offset. A deterministic kernel fails beyond 0.05 px, and
    the stop of the common end carries the structure and the centring, not
    the domain, which comes after.
    """
    transfer = psf_reference.moffat(2.8)
    cube = _shifted_cube(psf_reference, transfer, (0.1, 0.0))

    with pytest.raises(PSFStageError, match="not centred") as stop:
        check_centring(cube)

    record = stop.value.record
    offsets = np.array(record["offsets"])

    assert record["state"] == "fail"
    assert np.allclose(offsets[:, 0], -0.1, atol=1.0e-3)
    assert np.allclose(offsets[:, 1], 0.0, atol=1.0e-3)
    assert len(record["failing"]) == SUBPIXEL_FACTOR**2
    assert record["relation"]["x"]["intercept"] == pytest.approx(-0.1, abs=1.0e-3)
    assert record["relation"]["x"]["slope"] == pytest.approx(0.0, abs=1.0e-3)

    with pytest.raises(PSFStageError, match="not centred") as caught:
        assemble_psf(
            cube[CENTRE, CENTRE],
            cube,
            route="file",
            identity=_digest("shifted"),
            record={"identity": _digest("shifted")},
        )

    assert caught.value.record["centring"]["state"] == "fail"
    assert "structure" in caught.value.record
    assert "domain" not in caught.value.record


def _gaussian_effective(sigma, px, py, half=12):
    """Return the exact pixel integrals of a circular Gaussian at a phase."""
    k = np.arange(-half, half + 1, dtype=float)
    s = math.sqrt(2.0) * sigma
    gx = 0.5 * (erf((k + px + 0.5) / s) - erf((k + px - 0.5) / s))
    gy = 0.5 * (erf((k + py + 0.5) / s) - erf((k + py - 0.5) / s))

    return np.outer(gy, gx)


def _phase_rows(phases):
    px, py = phases[:, 0], phases[:, 1]

    return np.column_stack([np.ones_like(px), px, py, px**2, px * py, py**2])


def test_the_delta_method_reproduces_the_spread_of_the_centroid() -> None:
    """The standard deviation of the offsets over 200 realisations of one field.

    16 stars at the peak signal-to-noise ratios of the tile, Gaussian
    effective PSFs of 3.4 px (exact pixel integrals), sky noise 1 and gain
    16, at one random geometry of the phases; the kernel at each phase is
    ``K(p) = sum_i a_i(p) y_i / F_i`` of the six-term phase model with trace
    weights and ``Var K = sum_i a_i(p)**2 V_i``, both computed here.
    Independent answer: the empirical standard deviation of the offsets over
    the realisations. Tolerance: 10 per cent on the median over the 242
    offsets of the ratio of the empirical to the delta-method standard
    deviation (0.976 here, 0.86 to 1.08 over the offsets, as the standard
    deviation from 200 draws scatters by 5 per cent). Without the factor
    ``(I - J)^-1`` the same ratio is 2.43, asserted above 1.6.
    """
    rng = np.random.default_rng(612)
    sigma = math.sqrt((3.4 / 2.354820045) ** 2 - 1.0 / 12.0)
    grid = np.array([(px, py) for py in PHASES for px in PHASES])
    rows = _phase_rows(grid)
    phases = rng.uniform(-0.5, 0.5, (len(TILE), 2))
    design = _phase_rows(phases)
    fluxes = np.array(TILE, dtype=float) / _gaussian_effective(sigma, 0.0, 0.0).max()
    light = np.array(
        [
            f * _gaussian_effective(sigma, *p)
            for f, p in zip(fluxes, phases, strict=True)
        ]
    )
    offsets, sigmas, fixed = [], [], []
    coordinates = np.arange(25, dtype=float)

    for _ in range(200):
        values = light + rng.normal(size=light.shape) * np.sqrt(1.0 + light / GAIN)
        total = values.sum(axis=(1, 2))
        variances = (1.0 + np.clip(light, 0.0, None) / GAIN) / total[:, None, None] ** 2
        weights = 1.0 / variances.sum(axis=(1, 2))
        normal = design.T @ (weights[:, None] * design)
        coefficients = rows @ np.linalg.solve(normal, design.T * weights)
        kernels = np.tensordot(coefficients, values / total[:, None, None], axes=1)
        spread = np.tensordot(coefficients**2, variances, axes=1)
        shape = (SUBPIXEL_FACTOR, SUBPIXEL_FACTOR, 25, 25)

        try:
            record, _ = check_centring(
                kernels.reshape(shape), kernel_variance=spread.reshape(shape)
            )
        except PSFStageError as stop:
            record = stop.record

        offsets.append(record["offsets"])
        sigmas.append(record["sigma"])
        # The fixed-window standard deviation, without (I - J)^-1, along x.
        row = []

        for kernel, variance, (dx, dy) in zip(
            kernels, spread, record["offsets"], strict=True
        ):
            index = len(row)
            cx = 12.0 - grid[index, 0] + dx
            cy = 12.0 - grid[index, 1] + dy
            window = np.exp(
                -((coordinates[None, :] - cx) ** 2 + (coordinates[:, None] - cy) ** 2)
                / (2.0 * 1.2**2)
            )
            gradient = window * (coordinates[None, :] - cx) / (window * kernel).sum()
            row.append(math.sqrt(float((gradient**2 * variance).sum())))

        fixed.append(row)

    offsets, sigmas, fixed = np.array(offsets), np.array(sigmas), np.array(fixed)
    empirical = offsets.std(axis=0)
    ratio = float(np.median(empirical / sigmas.mean(axis=0)))
    without = float(np.median(empirical[:, 0] / fixed.mean(axis=0)))

    assert ratio == pytest.approx(1.0, abs=0.10)
    assert without >= 1.6


def test_the_correlation_enters_the_delta_method_as_the_dense_sum() -> None:
    """The delta method with a correlated noise against the dense covariance.

    Independent answer: ``C_fix = g^T D R D g`` with the dense matrix ``R`` of
    the correlation between every two pixels, ``D`` the standard deviations,
    then ``(I - J)^-1 C_fix (I - J)^-T``, computed here pixel by pixel.
    Tolerance: 1e-10 relative, rounding.
    """
    cube = GaussianPSF(2.6).subpixel_kernels(25)
    variance = 1.0e-6 * cube + 1.0e-9
    row = np.array([0.07, 0.29, 1.0, 0.29, 0.07])
    correlation = np.outer(row, row)

    record, _ = check_centring(
        cube, kernel_variance=variance, noise_correlation=correlation
    )
    white, _ = check_centring(cube, kernel_variance=variance)

    side = 25
    yy, xx = np.indices((side, side))
    dy = yy.reshape(-1)[:, None] - yy.reshape(-1)[None, :]
    dx = xx.reshape(-1)[:, None] - xx.reshape(-1)[None, :]
    inside = (np.abs(dx) <= 2) & (np.abs(dy) <= 2)
    dense = np.zeros(dx.shape)
    dense[inside] = correlation[dy[inside] + 2, dx[inside] + 2]

    for index in (0, 60, 120):
        j, i = divmod(index, SUBPIXEL_FACTOR)
        kernel = cube[j, i]
        cx = 12.0 - PHASES[i] + record["offsets"][index][0]
        cy = 12.0 - PHASES[j] + record["offsets"][index][1]
        window = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 1.2**2))
        total = (window * kernel).sum()
        g = (
            np.stack([(window * (xx - cx)).ravel(), (window * (yy - cy)).ravel()])
            / total
        )
        scale = np.sqrt(variance[j, i]).ravel()
        spread = g @ (scale[:, None] * dense * scale[None, :]) @ g.T
        moment = np.array(
            [
                [
                    (window * kernel * (xx - cx) ** 2).sum(),
                    (window * kernel * (xx - cx) * (yy - cy)).sum(),
                ],
                [
                    (window * kernel * (xx - cx) * (yy - cy)).sum(),
                    (window * kernel * (yy - cy) ** 2).sum(),
                ],
            ]
        ) / (1.2**2 * total)
        response = np.linalg.inv(np.eye(2) - moment)
        expected = np.sqrt(np.diag(response @ spread @ response.T))

        assert record["sigma"][index] == pytest.approx(expected, rel=1.0e-10)
        assert record["sigma"][index][0] > white["sigma"][index][0]

    assert record["noise_correlation"]["sum"] == pytest.approx(correlation.sum())


def test_an_offset_within_the_noise_warns_and_one_beyond_it_fails(
    psf_reference,
) -> None:
    """A family moved by 0.06 px, with a variance that explains it or not.

    The offsets of 0.06 px exceed the tolerance; with standard deviations of
    about 0.03 px they lie within 3.704 of them, so the kernel is
    inconclusive: the product is made with a warning naming the phases. With
    standard deviations of about 0.01 px the kernel fails and stops.
    """
    transfer = psf_reference.moffat(2.8)
    exact = psf_reference.effective_cube(transfer, support=41)
    cube = _shifted_cube(psf_reference, transfer, (0.06, 0.0))
    unit, _ = check_centring(exact, kernel_variance=exact)
    scale = float(np.median(np.array(unit["sigma"])[:, 0]))

    for target, state in ((0.03, "inconclusive"), (0.01, "fail")):
        variance = (target / scale) ** 2 * cube
        arguments = {
            "route": "stars",
            "identity": _digest(state),
            "record": {"identity": _digest(state)},
            "kernel_variance": variance,
        }

        if state == "inconclusive":
            psf = assemble_psf(cube[CENTRE, CENTRE], cube, **arguments)

            assert psf.record["centring"]["state"] == "inconclusive"
            assert any(
                "centring of the kernel is inconclusive" in w for w in psf.warnings
            )
            assert psf.record["warnings"] == list(psf.warnings)
        else:
            with pytest.raises(PSFStageError, match="not centred"):
                assemble_psf(cube[CENTRE, CENTRE], cube, **arguments)


def test_the_centring_refuses_invalid_variances_and_correlations() -> None:
    cube = GaussianPSF(2.6).subpixel_kernels(25)

    for bad, error in (
        (np.ones((11, 11, 24, 24)), ValueError),
        (np.ones((11, 11, 27, 27)), ValueError),
        (-np.ones((11, 11, 25, 25)), ValueError),
        (np.full((11, 11, 25, 25), np.nan), ValueError),
        (np.ones((11, 11, 25, 25), dtype=complex), TypeError),
    ):
        with pytest.raises(error):
            check_centring(cube, kernel_variance=bad)

    for bad in (
        np.ones((2, 2)),
        np.full((3, 3), 0.5),
        np.array([[0, 0, 0], [0, 1, 0.2], [0, 0, 0]]),
    ):
        with pytest.raises(ValueError):
            check_centring(
                cube, kernel_variance=np.ones(cube.shape), noise_correlation=bad
            )

    with pytest.raises(PSFStageError, match="valid cube"):
        check_centring(cube.astype(np.float32))


def test_the_rule_of_the_centring_enters_the_rules_of_the_checks() -> None:
    rule = centring_rule()

    assert checks_rule()["centring"] == rule
    assert (rule["tolerance"], rule["z"], rule["window_sigma"]) == (0.05, 3.704, 1.2)
    assert rule["tests"] == 242
    assert checks.rule()["centring"] == rule
    assert json.loads(json.dumps(checks.rule())) == checks.rule()


def test_the_build_gives_the_check_its_variance_and_its_correlation(exact) -> None:
    """The way from the stars passes the variance of its kernel to the check.

    Independent answer: ``Var K_k(p) = sum_i a_ik(p)**2 V_ik`` from the
    coefficients and the variances of the fit, in the normalisation of the
    cube, whose core at each phase is the quadratic times one factor within
    the blend radius (constant within 1e-12 here); the check run again with it
    gives the standard deviations of the record within 1e-12. A declared
    correlation of the noise enters the check and raises them.
    """
    field = _field(exact["evaluator"], TILE, np.random.default_rng(2001))
    build = _build(field)
    fit = build.fit
    record = build.psf.record["centring"]
    cube = build.psf.cube
    count, side = len(fit.windows), 2 * fit.half + 1
    coefficients = fit.coefficients.reshape(6, count, -1)
    images = np.einsum("mik,ik->mk", coefficients, fit.windows.reshape(count, -1))
    rows = _phase_rows(np.array([(px, py) for py in PHASES for px in PHASES]))
    variance = np.empty((SUBPIXEL_FACTOR, SUBPIXEL_FACTOR, side, side))
    middle = cube.shape[-1] // 2
    core = slice(middle - 5, middle + 6)
    inner = slice(fit.half - 5, fit.half + 6)
    offsets = np.arange(-5, 6)
    # Within 5 px of the central pixel, less than 6 px from the displaced
    # centre at every phase: no blend with the profile there.
    disk = np.hypot(offsets[None, :], offsets[:, None]) <= 5.0

    for index, row in enumerate(rows):
        j, i = divmod(index, SUBPIXEL_FACTOR)
        quadratic = (row @ images).reshape(side, side)
        ratio = (cube[j, i, core, core] / quadratic[inner, inner])[disk]
        weights = np.tensordot(row, coefficients, axes=1)

        assert np.ptp(ratio) <= 1.0e-12 * ratio.mean()

        spread = (weights**2 * fit.variances.reshape(count, -1)).sum(axis=0)
        variance[j, i] = ratio.mean() ** 2 * spread.reshape(side, side)

    again, _ = check_centring(cube, kernel_variance=variance)

    assert record["variance"] is True and record["noise_correlation"] is None
    assert np.allclose(again["sigma"], record["sigma"], rtol=1.0e-9, atol=0.0)
    assert record["state"] in ("pass", "inconclusive")

    row = np.array([0.293, 1.0, 0.293])
    correlation = np.outer(row, row)
    image, labels, excluded, stars = field
    correlated = build_psf_from_stars(
        image,
        StarSelection(stars=tuple(stars), record={}, warnings=()),
        labels=labels,
        excluded=excluded,
        settings=StarsBuildSettings(**{**OPEN, "noise_correlation": correlation}),
    )
    section = correlated.psf.record["centring"]

    assert section["noise_correlation"]["sum"] == pytest.approx(correlation.sum())
    assert np.median(np.array(section["sigma"]) / np.array(record["sigma"])) > 1.0


# --- The comparison with the stars ----------------------------------------------------


def test_the_kernel_without_a_star_equals_the_regression_without_it(exact) -> None:
    """The closed form of the kernel without a star, with a clipped pixel.

    A field of the tile's stars with a cosmic ray on a bright star, which the
    build clips. Independent answer: the phase regression solved again,
    pixel by pixel, without the star, with the weights and the clipped pixels
    of the fit, and the variance of the deleted residual from the
    coefficients of that regression,
    ``V_ik + sum_(j != i) a_jk(p_i)**2 V_jk``. Tolerance: 1e-12 of the peak
    and 1e-12 relative, rounding.
    """
    image, labels, excluded, stars = _field(
        exact["evaluator"], TILE, np.random.default_rng(2002)
    )
    star = stars[3]
    image[round(star["y"]) + 2, round(star["x"]) + 3] += 300.0
    build = _build((image, labels, excluded, stars))
    fit = build.fit
    count, side = len(fit.windows), 2 * fit.half + 1
    pixels = side * side
    clipped = fit.clipped.reshape(count, pixels)
    windows = fit.windows.reshape(count, pixels)
    variances = fit.variances.reshape(count, pixels)
    inputs, _, _ = checks._inputs_from_build(
        build, None, stars, GAIN, None, RING, StarCheckSettings(), {}
    )
    labels_of_fit = list(fit.labels)

    assert clipped.any()

    for item in inputs:
        i = labels_of_fit.index(item["label"])
        keep = np.arange(count) != i
        images = np.empty((6, pixels))
        at_star = np.empty((count - 1, pixels))

        for k in range(pixels):
            used = np.where(clipped[keep, k], 0.0, fit.weights[keep])
            design = fit.design[keep]
            solved = np.linalg.solve(
                design.T @ (used[:, None] * design), design.T * used
            )
            images[:, k] = solved @ windows[keep, k]
            at_star[:, k] = fit.design[i] @ solved

        for phase in (tuple(fit.phases[i]), (0.12, -0.31)):
            row = _phase_rows(np.array([phase]))[0]
            expected = (row @ images).reshape(side, side)
            shift = (phase[0] - item["phase"][0], phase[1] - item["phase"][1])
            closed, _, _ = item["kernel"].core(shift)

            assert np.abs(closed - expected).max() <= 1.0e-12 * expected.max()

        spread = variances[i] + (at_star**2 * variances[keep]).sum(axis=0)

        assert np.allclose(item["variance"].reshape(-1), spread, rtol=1.0e-12, atol=0.0)


def test_the_kernel_without_a_star_blends_its_wings_as_the_builder_does(
    exact,
) -> None:
    """The kernel without a star, continuous in the phase, at the 121 phases.

    The kernel of a PSF made from the stars without one of its stars blends
    the quadratic of its core into the profile of the other stars at any
    phase, as the comparison reads it at the fitted centre of the star. A
    field of the tile's stars, each star held out in turn. Independent
    answer: ``subpixel_kernels`` of the empirical PSF builder, whose blend
    the way from the stars reproduces to the last bit, on the same
    coefficient images and the same profile at the 121 phases of the cube.
    Tolerance: 1e-12, rounding.
    """
    field = _field(exact["evaluator"], TILE, np.random.default_rng(2001))
    build = _build(field)
    inputs, _, _ = checks._inputs_from_build(
        build, None, field[3], GAIN, None, RING, StarCheckSettings(), {}
    )

    for item in inputs:
        kernel = item["kernel"]
        offsets = np.arange(-kernel.support_half, kernel.support_half + 1)
        dx, dy = np.meshgrid(offsets, offsets)
        cube = subpixel_kernels(
            kernel.images, {"radius": kernel.radius, "value": kernel.value}, RING
        )

        assert RING.ring_edges[-1] == kernel.end
        assert RING.support_half_size == kernel.support_half

        for j, py in enumerate(PHASES):
            for i, px in enumerate(PHASES):
                shift = (px - item["phase"][0], py - item["phase"][1])
                values, _ = kernel.wing(shift, dx, dy)

                assert np.abs(values - cube[j, i]).max() <= 1.0e-12


def test_the_clip_of_the_negative_values_of_a_kernel_from_the_stars_is_recorded(
    exact,
) -> None:
    """The share of each phase that setting its negative values to zero removes.

    The 16 stars of the tile, seed 2021, built with the default bounds of the
    regression: the phase quadratic of the core falls below zero near the
    blend radius at the extreme phases, and setting those values to zero
    removes 2.73e-2 of the sum of the worst phase (measured), more than the
    warning level of 0.005, so the build warns once and goes on. Independent
    answer: the kernels of the 121 phases before the clip, rebuilt here from
    the state of the fit as ``subpixel_kernels`` of the empirical PSF builder
    blends them (the core normalised on the footprint, the profile of the
    stars zero where negative, the blend from 6 to 8 px), whose clip and
    normalisation give the cube of the PSF, and their share removed and
    lowest value over the peak at every phase. Tolerance: 1e-12, rounding.
    A variant of the build records its own clip by the same rule.
    """
    image, labels, excluded, stars = _field(
        exact["evaluator"], TILE, np.random.default_rng(2021)
    )
    bounds = ("max_leverage", "max_vif", "min_effective_stars", "min_phase_spread")
    build = build_psf_from_stars(
        image,
        StarSelection(stars=tuple(stars), record={}, warnings=()),
        labels=labels,
        excluded=excluded,
        settings=StarsBuildSettings(
            **{key: value for key, value in OPEN.items() if key not in bounds}
        ),
    )
    fit = build.fit
    count, side = fit.windows.shape[0], fit.windows.shape[-1]
    images = np.einsum(
        "mik,ik->mk",
        fit.coefficients.reshape(6, count, side * side),
        fit.windows.reshape(count, side * side),
    ).reshape(6, side, side)
    support = build.psf.cube.shape[-1]
    half = support // 2
    start = half - side // 2
    offsets = np.arange(support) - half
    profile = np.clip(fit.profile.value, 0.0, None)
    shares = np.empty((SUBPIXEL_FACTOR, SUBPIXEL_FACTOR))
    lowest = np.empty_like(shares)

    for j, py in enumerate(PHASES):
        for i, px in enumerate(PHASES):
            quadratic = (
                images[0]
                + px * images[1]
                + py * images[2]
                + px**2 * images[3]
                + px * py * images[4]
                + py**2 * images[5]
            )
            core = np.zeros((support, support))
            core[start : start + side, start : start + side] = (
                quadratic / quadratic.sum()
            )
            distance = np.hypot(offsets[None, :] + px, offsets[:, None] + py)
            wings = np.where(
                distance < fit.ring_edges[-1],
                np.interp(distance, fit.profile.radius, profile),
                0.0,
            )
            blend = np.clip((distance - 6.0) / 2.0, 0.0, 1.0)
            kernel = (1.0 - blend) * core + blend * wings
            shares[j, i] = np.where(kernel < 0.0, -kernel, 0.0).sum() / kernel.sum()
            lowest[j, i] = kernel.min() / kernel.max()
            kept = np.clip(kernel, 0.0, None)

            assert np.abs(kept / kept.sum() - build.psf.cube[j, i]).max() <= 1.0e-12

    section = build.psf.record["negatives"]
    warned = [
        text
        for text in build.psf.warnings
        if "negative values of the kernels to zero" in text
    ]

    assert np.abs(np.array(section["clipped_share"]) - shares).max() <= 1.0e-12
    assert np.abs(np.array(section["lowest"]) - lowest).max() <= 1.0e-12
    assert abs(section["largest_clipped_share"] - shares.max()) <= 1.0e-12
    assert abs(section["most_negative"] - lowest.min()) <= 1.0e-12
    assert shares.max() > section["warning_limit"] == 0.005
    assert len(warned) == 1 and f"{section['largest_clipped_share']:.2e}" in warned[0]

    variant = next(psf_variants(build))
    own = variant.record["negatives"]

    assert own["largest_clipped_share"] == max(map(max, own["clipped_share"]))
    assert own["most_negative"] == min(map(min, own["lowest"]))
    assert (own["largest_clipped_share"] > 0.005) is any(
        "negative values of the kernels of the variant" in text
        for text in variant.warnings
    )


def test_the_clips_of_the_kernels_without_a_star_and_of_the_dilations_are_recorded(
    exact,
) -> None:
    # The comparison records with the wing of each star the share of the sum
    # of the kernel without the star that setting its negative values to zero
    # removes, the same share as the kernels of the way from the stars at the
    # 121 phases (a parity check), and None for a model from a file, read
    # without a clip; the dilations of a model record the clip of their
    # interpolation, nothing for the exact model.
    field = _field(exact["evaluator"], TILE, np.random.default_rng(2001))
    image, labels, excluded, stars = field
    build = _build(field)
    record = _compare(field, build=build)
    shares = [star["wing_detail"]["kernel_clipped_share"] for star in record["stars"]]
    inputs, _, _ = checks._inputs_from_build(
        build, None, stars, GAIN, None, RING, StarCheckSettings(), {}
    )

    assert all(0.0 <= share < 1.0 for share in shares) and max(shares) > 0.0

    for item in inputs:
        kernel = item["kernel"]
        wings = {"radius": kernel.radius, "value": kernel.value}
        section, _ = builder._clip_record(
            builder._unclipped_kernels(kernel.images, wings, RING), "the kernels"
        )

        for j, py in enumerate(PHASES):
            for i, px in enumerate(PHASES):
                shift = (px - item["phase"][0], py - item["phase"][1])

                assert abs(
                    kernel.clipped_share(shift) - section["clipped_share"][j][i]
                ) <= 1.0e-12

    model = exact["model"]
    check = check_psf_against_stars(
        image,
        stars,
        psf=model,
        models=_models(model),
        labels=labels,
        excluded=excluded,
        sky=RING,
        gain=GAIN,
        noise_correlation=None,
        settings=DECLARED,
    )

    for star in check.record["stars"]:
        assert star["wing_detail"]["kernel_clipped_share"] is None

    for dilated in psf_variants(model, check=check):
        negatives = dilated.record["negatives"]

        assert negatives["largest_clipped_share"] == 0.0
        assert negatives["most_negative"] >= 0.0
        assert "recorded" in dilated.record["variant"]["rule"]


def test_the_negative_rings_of_the_kernels_without_a_star_are_recorded(exact) -> None:
    """The flux that zeroing the negative rings of the other stars' profile adds.

    The 16 stars of the tile, seed 2001, built with the bounds of the
    geometry open, each held out in turn. Independent answer: the definition
    of the build, written out here: the profile of the other stars, the
    inverse-variance mean of their ring profiles over the rings that one of
    them measures, interpolated linearly at the distance ``d`` from the
    centre of the zero phase and zero beyond the last ring edge, enters with
    the weight ``b = clip((d - 6) / 2, 0, 1)``; the flux that setting its
    negative rings to zero adds, ``sum b (W_+ - W)``, over the sum of the zero
    phase made with ``W_+``, the profile zero where negative, its negative
    values set to zero, the core the constant image of the regression
    without the star (whose closed form a test above checks), normalised on
    the footprint. Tolerance: 1e-12 relative, rounding; here the shares run
    from 1.5e-4 to 7.9e-4. The comparison with the stars records it with
    each star, and the variants without one star, which solve the regression
    again, record it within 1e-12 relative (5e-16 here).
    """
    field = _field(exact["evaluator"], TILE, np.random.default_rng(2001))
    build = _build(field)
    fit = build.fit
    inputs, _, _ = checks._inputs_from_build(
        build, None, field[3], GAIN, None, RING, StarCheckSettings(), {}
    )
    compared = {star["label"]: star for star in _compare(field, build=build)["stars"]}
    variants = {
        variant.record["variant"]["left_out"][0]: variant
        for _, variant in zip(range(4), psf_variants(build))
    }
    support = build.psf.cube.shape[-1]
    half = support // 2
    offsets = np.arange(support) - half
    distance = np.hypot(offsets[None, :], offsets[:, None])
    blend = np.clip((distance - 6.0) / 2.0, 0.0, 1.0)
    inside = distance < fit.ring_edges[-1]
    labels = [int(label) for label in fit.labels]
    found = []

    for item in inputs:
        others = [j for j in range(len(labels)) if labels[j] != item["label"]]
        value = fit.ring_value[others]
        measured = np.isfinite(value)
        weight = np.where(measured, fit.ring_error[others], np.inf) ** -2.0
        total = weight.sum(axis=0)
        rings = total > 0.0
        mean = (weight * np.where(measured, value, 0.0)).sum(axis=0)[rings]
        radius = (weight * np.where(measured, fit.ring_radius[others], 0.0)).sum(
            axis=0
        )[rings]
        mean, radius = mean / total[rings], radius / total[rings]
        positive = np.clip(mean, 0.0, None)
        raw = np.where(inside, np.interp(distance, radius, mean), 0.0)
        kept = np.where(inside, np.interp(distance, radius, positive), 0.0)
        image = item["kernel"].images[0]
        start = half - image.shape[-1] // 2
        core = np.zeros((support, support))
        core[start : start + image.shape[-1], start : start + image.shape[-1]] = (
            image / image.sum()
        )
        zero = np.clip((1.0 - blend) * core + blend * kept, 0.0, None)
        expected = float((blend * (kept - raw)).sum() / zero.sum())
        recorded = item["kernel"].negative_rings_flux
        found.append(expected)

        assert recorded == pytest.approx(expected, rel=1.0e-12, abs=1.0e-300)
        assert compared[item["label"]]["kernel_negative_rings_flux"] == recorded

        if item["label"] in variants:
            own = variants[item["label"]].record["profile"]["negative_rings_flux"]

            assert own == pytest.approx(recorded, rel=1.0e-12, abs=1.0e-300)

    assert len(variants) == 4
    assert max(found) > 0.0


def test_a_phase_without_a_positive_sum_before_the_clip_stops(
    exact, monkeypatch
) -> None:
    # A phase with no positive peak or sum before its negative values are set
    # to zero, or with a value that is not finite, is not a kernel: the record
    # of the clip refuses it, a value that is not finite with its own cause,
    # and the build, a variant and a dilation stop with the error of the stage
    # instead of passing a renormalised kernel on; the stop of a dilation
    # carries what it measured.
    good = np.ones((SUBPIXEL_FACTOR, SUBPIXEL_FACTOR, 5, 5))
    negative = good.copy()
    negative[3, 4] = -1.0
    missing = good.copy()
    missing[2, 2, 2, 2] = np.nan
    infinite = good.copy()
    infinite[7, 1, 0, 3] = np.inf
    infinite[8, 8, 4, 4] = -np.inf

    assert builder._clip_record(good, "the kernels")[0]["largest_clipped_share"] == 0

    with pytest.raises(ValueError, match="no positive peak or sum"):
        builder._clip_record(negative, "the kernels")

    for cube, count, phase in (
        (missing, 1, r"\(-0\.273, -0\.273\)"),
        (infinite, 2, r"\(-0\.364, \+0\.182\)"),
    ):
        with pytest.raises(ValueError, match="not finite") as refused:
            builder._clip_record(cube, "the kernels")

        assert f"{count} of the 121 phases" in str(refused.value)
        assert re.search(phase, str(refused.value))

    field = _field(exact["evaluator"], TILE, np.random.default_rng(2001))
    image, labels, excluded, stars = field
    build = _build(field)
    model = exact["model"]
    check = check_psf_against_stars(
        image,
        stars,
        psf=model,
        models=_models(model),
        labels=labels,
        excluded=excluded,
        sky=RING,
        gain=GAIN,
        noise_correlation=None,
        settings=DECLARED,
    )

    def refused(images, wings, radii):
        side = 2 * int(radii.support_half_size) + 1

        return -np.ones((SUBPIXEL_FACTOR, SUBPIXEL_FACTOR, side, side))

    with monkeypatch.context() as patch:
        patch.setattr(builder, "_unclipped_kernels", refused)

        with pytest.raises(PSFStageError, match="phases cannot be made") as stop:
            _build(field)

    assert "regression" in stop.value.record
    assert "negatives" not in stop.value.record

    with monkeypatch.context() as patch:
        patch.setattr(checks, "_unclipped_kernels", refused)

        with pytest.raises(PSFStageError, match=r"0 \(leave_one_out\) cannot") as stop:
            next(psf_variants(build))

    assert stop.value.record["variant"]["kind"] == "leave_one_out"

    with monkeypatch.context() as patch:
        patch.setattr(
            checks,
            "_dilated",
            lambda evaluator, kernel, *_: (-np.ones(kernel.shape), (2.5, 2.5)),
        )

        with pytest.raises(PSFStageError, match="dilation of the model by") as stop:
            next(psf_variants(model, check=check))

    record = stop.value.record
    half = model.cube.shape[-1] // 2

    assert record["variant"]["kind"] == "size_dilation"
    assert record["variant"]["check"] == check.identity
    assert len(record["centroids"]["offsets"]) == SUBPIXEL_FACTOR**2
    # The offset of the window centroid from where the phase puts the centre,
    # h - p, at the first phase.
    assert record["centroids"]["offsets"][0] == pytest.approx(
        [2.5 - (half - PHASES[0]), 2.5 - (half - PHASES[0])]
    )
    assert record["phases"]["sum"][3][4] == -float(model.cube.shape[-1] ** 2)
    assert record["phases"]["peak"][3][4] == -1.0
    assert all(all(row) for row in record["phases"]["finite"])

    # A window centroid that cannot be found at the fifth phase of the first
    # dilation stops it with the centroids of the four phases before.
    original = checks.window_centroid
    calls = []

    def stopping(*args, **kwargs):
        calls.append(None)

        if len(calls) == 5:
            raise ValueError("The window does not settle on a centre.")

        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(checks, "window_centroid", stopping)

        with pytest.raises(PSFStageError, match="cannot be found") as stop:
            next(psf_variants(model, check=check))

    centroids = stop.value.record["centroids"]

    assert stop.value.record["variant"]["ln_scale"] == check.modes["size"]["se"]
    assert len(centroids["offsets"]) == 4
    assert centroids["stopped_at"] == [float(PHASES[4]), float(PHASES[0])]
    assert max(abs(value) for row in centroids["offsets"] for value in row) < 0.05


def test_a_star_that_cannot_be_cut_is_recorded_and_named(exact) -> None:
    """A star of a PSF from a file whose cutout leaves the image.

    The quiet field of the test below, with its first star listed 5 px from
    the left edge of the image, so that its cutout of half-size 12 leaves the
    image: the star is left out, its entry records the cut
    ``cutout_off_image`` and the reason, a warning names it, and the other 15
    stars are compared. The identity of a comparison holds the rule by which
    the stars are cut.
    """
    image, labels, excluded, stars = _field(
        exact["evaluator"], TILE, np.random.default_rng(2004), quiet=True
    )
    stars = [dict(star) for star in stars]
    stars[0]["x"] = 5.0

    check = check_psf_against_stars(
        image,
        stars,
        psf=exact["model"],
        models=_models(exact["model"]),
        labels=labels,
        excluded=excluded,
        sky=RING,
        gain=None,
        noise_correlation=None,
        settings=DECLARED,
    )

    entry = check.record["entries"][0]

    assert entry["fate"] == "dropped"
    assert entry["cut"] == "cutout_off_image"
    assert "leaves the image" in entry["reason"]
    assert any(
        f"label {stars[0]['label']}, cutout_off_image" in text
        for text in check.warnings
    )
    assert {result["index"] for result in check.record["stars"]} == set(
        range(1, len(TILE))
    )
    assert checks.rule()["stars"]["window"] == WINDOW_RULE


def test_a_star_equal_to_its_model_reads_no_mode(exact) -> None:
    """Stars drawn from the model itself, with a noise of 1e-6 of the sky's.

    The light of the stars carries no noise, so the gain is declared absent
    (and the weights of the stars, which then grow as their squared fluxes,
    leave too few effective stars for a state). Independent answer: a star
    that is the model at its position has no mode and no deficit of the
    wings, and its fitted centre is its true centre: the model is evaluated
    at the fitted centre, not at the nearest of the 121 phases, and the shift
    absorbs the bias of the window centroid. Tolerance: 1e-5 on the modes,
    1e-6 on the wing and 1e-6 px on the centre; the fits reach 5e-8, 3e-7 and
    1.1e-7 px.
    """
    field = _field(exact["evaluator"], TILE, np.random.default_rng(2004), quiet=True)
    image, labels, excluded, stars = field
    record = _compare(
        field, gain=None, psf=exact["model"], models=_models(exact["model"])
    )

    assert record["limitations"][0]["declaration"] == "gain"

    for result in record["stars"]:
        star = stars[result["index"]]

        for mode in ("size", "e1", "e2"):
            assert abs(result[mode]) <= 1.0e-5, (mode, result[mode])

        assert abs(result["wing"]) <= 1.0e-6
        assert result["wing_detail"]["centre"] == pytest.approx(
            [star["x"], star["y"]], abs=1.0e-6
        )
        assert result["converged"]


def test_the_modes_rarely_fail_with_the_right_psf(exact) -> None:
    """The right PSF against 16 stars at the tile's list, white noise, no scatter.

    For a PSF from a file, the exact model at every star, 50 fields; for a PSF
    made from the stars, 30 fields built without the bounds of the geometry.
    Independent answer: the right PSF, whose modes are zero. Tolerance: at
    most 3 fields with a failing mode in each way, the false refusals that the
    three states allow over four modes; and the size mode of the PSF made
    from the stars, read with the templates of its smooth model, never fails.
    Measured with these seeds: no fail in either way; inconclusive in 11 of
    the 50 fields from a file, each by the wing mode, and in 9 of the 30 from
    the stars, 8 by the wing mode and 1 by e1, whose size mode passes in all
    30; the clip of the annulus took out 3 and 1 pixels; the centring of the
    30 builds passed 24 times and was inconclusive 6 times.
    """
    failing = {"file": 0, "stars": 0}
    unclear = {"file": 0, "stars": 0}
    sizes = []

    for number in range(50):
        field = _field(exact["evaluator"], TILE, np.random.default_rng(3100 + number))
        record = _compare(field, psf=exact["model"], models=_models(exact["model"]))
        states = [record["modes"][mode]["state"] for mode in MODES]
        failing["file"] += "fail" in states
        unclear["file"] += "inconclusive" in states

    for number in range(30):
        field = _field(exact["evaluator"], TILE, np.random.default_rng(3200 + number))

        try:
            build = _build(field)
        except PSFStageError:
            continue

        record = _compare(field, build=build)
        states = [record["modes"][mode]["state"] for mode in MODES]
        failing["stars"] += "fail" in states
        unclear["stars"] += "inconclusive" in states
        sizes.append(record["modes"]["size"]["state"])

    assert len(sizes) == 30, sizes
    assert failing["file"] <= 3 and failing["stars"] <= 3, (failing, unclear)
    assert "fail" not in sizes, sizes


def _scattered(evaluator, tau, *, model=None, exact=None, fields=40, seed=3000):
    """Return fields of the tile whose stars scatter in size, compared.

    Fields of :func:`_field` from ``seed`` on, until ``fields`` of them build
    with the bounds of the geometry open; the seeds of the builds that stop
    are returned with them. For each field: the true ``ln s`` of the stars of
    the fit, the hat matrix of the fit, and the size modes ``(label, m,
    sigma)`` of the comparison of the PSF made from the stars, against the
    kernels without each star (``held``) and against their common reference
    (``reference``); with ``exact``, the evaluator of the true PSF, the same
    held-out comparison with its templates (``exact``); with ``model``, the
    sizes against the true PSF as a model from a file (``model``).
    """

    def true_templates(evaluator, smooth, phase, half):
        return mode_templates(exact, phase, half=half)

    def sizes(stars):
        return [
            (int(star["label"]), star["size"], star["size_error"])
            for star in stars
            if star.get("size") is not None and star.get("size_error", 0.0) > 0.0
        ]

    result, stopped, number = [], [], seed

    while len(result) < fields:
        field = _field(evaluator, TILE, np.random.default_rng(number), tau=tau)
        number += 1

        try:
            build = _build(field)
        except PSFStageError:
            stopped.append(number - 1)
            continue

        stars = field[3]
        truth = {int(star["label"]): star["ln_size"] for star in stars}
        record = _compare(field, build=build)
        entry = {
            "labels": [int(label) for label in build.fit.labels],
            "truth": np.array([truth[int(label)] for label in build.fit.labels]),
            "hat": np.array(build.fit.hat),
            "held": sizes(record["stars"]),
            "reference": sizes(record["reference"]["stars"]),
            "size_state": record["modes"]["size"]["state"],
            "smooth": dict(record["smooth"]),
            "record": record,
        }

        if exact is not None:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(checks, "_smooth_templates", true_templates)
                patch.setattr(checks, "_reference_sizes", lambda *args: {"stars": []})
                entry["exact"] = sizes(_compare(field, build=build)["stars"])

        if model is not None:
            entry["model"] = sizes(
                _compare(field, psf=model, models=_models(model))["stars"]
            )

        result.append(entry)

    return result, stopped


def _own_response(fields, key):
    """Return the pooled response of the held-out size modes to the stars.

    The weighted least squares, weights ``1 / sigma_i**2``, of ``m_i = b_own
    t_i + b_held sum_(j != i) c_ij t_j`` over the stars of every field,
    ``t`` the true ``ln s`` and ``c_ij = H_ij / (1 - h_i)`` the weights of the
    kernel without star ``i``: ``(b_own, b_held)`` and their standard errors.
    """
    rows = []

    for field in fields:
        hat = field["hat"]
        held = hat / (1.0 - np.diag(hat))[:, None]
        np.fill_diagonal(held, 0.0)
        others = held @ field["truth"]
        position = {label: index for index, label in enumerate(field["labels"])}

        for label, size, error in field[key]:
            index = position[label]
            rows.append((size, field["truth"][index], others[index], error**-2))

    values, own, held_out, weights = (np.array(column) for column in zip(*rows))
    design = np.column_stack([own, held_out])
    normal = design.T @ (weights[:, None] * design)
    beta = np.linalg.solve(normal, design.T @ (weights * values))
    residual = values - design @ beta
    scale = float(weights @ residual**2) / (len(values) - 2)

    return beta, np.sqrt(np.diag(np.linalg.inv(normal)) * scale)


def _scatter_of(sizes, tau):
    """Return the Paule-Mandel ``tau`` of size modes and whether its interval
    holds the true ``tau``."""
    values = np.array([size for _, size, _ in sizes])
    variances = np.array([error for _, _, error in sizes]) ** 2
    tau2, _ = checks._paule_mandel(values, variances)
    low, high = checks._q_profile(values, variances, checks.SCATTER_LEVEL)

    return math.sqrt(tau2), low <= tau**2 <= high


@pytest.fixture(scope="module")
def scattered_two(exact):
    """Fields of the tile with a scatter of 2 per cent in the sizes, compared."""
    return _scattered(
        exact["evaluator"], 0.02, model=exact["model"], exact=exact["evaluator"]
    )


def test_the_size_mode_of_a_psf_from_the_stars_follows_the_size_of_each_star(
    scattered_two,
) -> None:
    """The response of the held-out size modes to the true sizes of the stars.

    40 fields of the tile's 16 stars whose sizes scatter by 2 per cent, the
    exact effective Moffat profile of 2.8 px dilated by ``exp(N(0, 0.02))``,
    built with the bounds of the geometry open (seeds from 3000; 5 builds of
    the first 45 stop at their centring or their width, recorded). Independent
    answer: the true ``ln s`` of every star. The pooled fit
    ``m_i = b_own t_i + b_held sum_(j != i) c_ij t_j``, weights
    ``1 / sigma_i**2``, ``c_ij = H_ij / (1 - h_i)``, must give ``b_own`` in
    [0.95, 1.05] with the templates of the smooth model, and within 0.03 of
    ``b_own`` with the templates of the true PSF. Here 0.983 and 0.979, both
    +/- 0.015, where the differences of the kernel itself give 0.384 on the
    same fields; the held-out part responds with ``b_held`` -0.74, not -1, as
    the weights ``c_ij`` extrapolate. The smooth model fits the kernels to
    0.0087 of the peak in root mean square at most. Without a scatter of the
    sizes the size mode never fails (the test of the right PSF above).
    """
    fields, stopped = scattered_two
    own, error = _own_response(fields, "held")
    true_own, _ = _own_response(fields, "exact")
    residuals = [field["smooth"]["residual_rms"] for field in fields]

    assert len(fields) == 40 and len(stopped) <= 10, stopped
    assert 0.95 <= own[0] <= 1.05, (own, error)
    assert abs(own[0] - true_own[0]) <= 0.03, (own, true_own)
    assert max(residuals) < 0.02


@pytest.fixture(scope="module")
def scattered_one(exact):
    """Fields of the tile with a scatter of 1 per cent in the sizes, compared."""
    return _scattered(exact["evaluator"], 0.01, model=exact["model"])


def test_the_scatter_of_the_stars_is_measured_against_a_common_reference(
    scattered_one, scattered_two
) -> None:
    """The intrinsic scatter of the sizes of the stars of a PSF made from them.

    The fields of the test above, and 40 fields with a scatter of 1 per cent
    (seeds from 3000; none stops). The scatter ``tau`` is the Paule-Mandel
    estimate on the sizes of the stars against the smooth model of the PSF on
    the 121 phases, one reference for every star, with the 90 per cent
    Q-profile interval. Independent answer: the true ``tau``; and the same
    estimator on the sizes against the true PSF as a model from a file, on
    the same fields. Tolerances: the mean of ``tau_hat / tau`` over the fields
    in [0.9, 1.1]; the interval holds ``tau`` in at least 80 per cent of the
    fields, and in at most 3 fields fewer than with the true PSF. Here
    ``tau_hat / tau`` is 1.017 and 0.996 at 1 and 2 per cent (1.009 and 0.989
    against the true PSF), and the interval holds ``tau`` in 34 and 34 of 40
    (36 and 34 against the true PSF). A comparison of a PSF made from the
    stars gives :func:`psf_at_target` the same scatter.
    """
    for (fields, _), tau in ((scattered_one, 0.01), (scattered_two, 0.02)):
        found = [_scatter_of(field["reference"], tau) for field in fields]
        truth = [_scatter_of(field["model"], tau) for field in fields]
        ratio = np.mean([value for value, _ in found]) / tau
        covered = sum(hold for _, hold in found)
        covered_true = sum(hold for _, hold in truth)

        assert len(fields) == 40
        assert 0.9 <= ratio <= 1.1, (tau, ratio)
        assert covered >= 0.8 * len(fields), (tau, covered)
        assert covered >= covered_true - 3, (tau, covered, covered_true)

    record = next(
        field["record"] for field in scattered_two[0] if "identity" in field["record"]
    )
    check = PSFCheck(identity=record["identity"], record=record, warnings=())
    result = psf_at_target(check, target=(150.0, 150.0))
    sizes = record["reference"]["stars"]
    values = np.array([star["size"] for star in sizes])
    variances = np.array([star["size_error"] for star in sizes]) ** 2

    assert result["scatter"]["tau2"] == checks._paule_mandel(values, variances)[0]
    assert "common smooth reference" in result["scatter"]["sizes"]


def test_the_smooth_templates_hold_for_a_kolmogorov_psf(psf_reference) -> None:
    """The response of the held-out size modes on a PSF that is not a Moffat.

    40 fields of the tile's 16 stars of the exact effective PSF of long-exposure
    Kolmogorov turbulence of 2.8 px before the pixel, whose wings fall as
    ``r**(-11/3)``, dilated by ``exp(N(0, 0.02))``, built with the bounds of the
    geometry open (seeds from 3000; 4 builds of the first 44 stop). Independent
    answer: the true ``ln s`` of every star. Tolerance: the pooled ``b_own``
    of the test above in [0.95, 1.05] with the templates of the smooth model:
    0.991 +/- 0.015 here.
    """
    cube = psf_reference.effective_cube(psf_reference.kolmogorov(2.8), support=SUPPORT)
    fields, stopped = _scattered(effective_evaluator(cube), 0.02)
    own, error = _own_response(fields, "held")

    assert len(fields) == 40 and len(stopped) <= 10, stopped
    assert 0.95 <= own[0] <= 1.05, (own, error)


def test_the_smooth_templates_recover_a_known_dilation_and_shear(
    psf_reference,
) -> None:
    """The templates of the smooth model of exact profiles, without noise.

    The smooth model fitted to the exact effective Moffat profile of 2.34 px
    and Kolmogorov profile of 2.8 px; stars dilated by 1.01 and by its inverse
    and stretched to the second-moment ellipticity 0.01 along x and along
    x = y, sampled at two phases and fitted with the kernel and the templates
    of the smooth model. Independent answer: ``ln 1.01`` for the first-order
    response to the dilation, the odd part of the two fits, and 0.01 for the
    shears. Tolerance: 1e-4, the residual of the fit of the smooth model
    (2.7e-4 and 9.3e-4 of the peak); the fits err by 1.3e-5 and 1.7e-5 at
    most. The even part of the dilations, the second-order term, lies within
    -1.2 ``(ln 1.01)**2`` and 0, as with the differences of the exact model.
    """
    e = 0.01
    stretch = ((1.0 + e) / (1.0 - e)) ** 0.25
    root = math.sqrt(0.5)
    step = math.log(1.01)

    for transfer in (psf_reference.moffat(2.34), psf_reference.kolmogorov(2.8)):
        effective = psf_reference.with_pixel(transfer)
        cube = psf_reference.effective_cube(transfer, support=41)
        evaluator = effective_evaluator(cube)
        width = half_maximum_width(cube)
        smooth = checks._smooth_model(evaluator, width, 12)
        offsets = np.arange(25) - 12

        def star_of(function, phase, effective=effective):
            star = psf_reference.samples(
                function, step=1.0, size=25, shifts=[phase], period=256
            )[0]

            return star / star.sum()

        cases = {
            "up": lambda u, v, f=effective: f(1.01 * u, 1.01 * v),
            "down": lambda u, v, f=effective: f(u / 1.01, v / 1.01),
            "x": lambda u, v, f=effective: f(stretch * u, v / stretch),
            "diagonal": lambda u, v, f=effective: f(
                root * (stretch * root * (u + v) - root * (v - u) / stretch),
                root * (stretch * root * (u + v) + root * (v - u) / stretch),
            ),
        }

        assert smooth.residual < 1.0e-3

        for phase in ((0.0, 0.0), (-0.45, 0.41)):
            templates = checks._smooth_templates(evaluator, smooth, phase, 12)
            kernel = checks._ModelKernel(evaluator, phase, 12)
            distance = np.hypot(
                offsets[None, :] + phase[0], offsets[:, None] + phase[1]
            )
            theta = {
                name: checks._fit_star(
                    star_of(function, phase),
                    np.full((25, 25), 1.0e-8),
                    distance <= 3.0 * width,
                    kernel,
                    templates,
                    None,
                )["theta"]
                for name, function in cases.items()
            }
            odd = 0.5 * (theta["up"][3] - theta["down"][3])
            even = 0.5 * (theta["up"][3] + theta["down"][3])

            assert odd == pytest.approx(step, abs=1.0e-4)
            assert -1.2 * step**2 < even < 0.0
            assert theta["x"][4:] == pytest.approx([e, 0.0], abs=1.0e-4)
            assert theta["diagonal"][4:] == pytest.approx([0.0, e], abs=1.0e-4)


def _states(evaluator, model, *, fields, seed, tau=0.0, shear=None):
    """Return the states of every mode over fields compared with a model."""
    result = {mode: [] for mode in MODES}
    degrees = []

    for number in range(fields):
        field = _field(
            evaluator, TILE, np.random.default_rng(seed + number), tau=tau, shear=shear
        )
        record = _compare(field, psf=model, models=_models(model))

        for mode in MODES:
            result[mode].append(record["modes"][mode]["state"])

        degrees.append(record["modes"]["size"]["nu"])

    return result, float(np.median(degrees))


def test_a_wrong_kernel_fails_the_mode_it_breaks(psf_reference, exact) -> None:
    """A kernel 3 per cent too large, a shear of 0.02 and a deficit of the wings.

    Against 16 stars at the tile's list, 12 fields each: the effective PSF
    dilated by 1.03 as the model; the stars stretched to the second-moment
    ellipticity 0.02 along x against the right model; a model that lacks
    2 per cent of the flux beyond 8 px. Independent answer: the mode each
    alternative breaks, size (about -0.030), e1 (0.020) and wing (0.019),
    exceeds its tolerance. Tolerance: that mode fails in every field without
    a scatter of the stars, and the other modes never fail. With a scatter of
    the sizes of the stars, ``tau``, the jackknife standard error of the size
    mode grows: it still fails in every field but at most one at 1 per cent;
    at 1.7 per cent it fails in some fields and is inconclusive in the others
    (8 and 4 here), never passing; at 3.2 per cent it is inconclusive in most
    fields (11 of 12), with about 7.5 degrees of freedom.
    """
    evaluator = exact["evaluator"]
    big = _model(
        _dilated_cube(psf_reference, exact["transfer"], 1.03),
        "a kernel 3 per cent large",
    )
    short = _model(_wing_deficit(exact["cube"]), "a kernel short of wings")

    states, _ = _states(evaluator, big, fields=12, seed=4000)

    assert states["size"] == ["fail"] * 12
    assert "fail" not in states["e1"] + states["e2"]

    states, _ = _states(evaluator, big, fields=12, seed=4100, tau=0.01)

    assert states["size"].count("fail") >= 11

    states, _ = _states(evaluator, big, fields=12, seed=4200, tau=0.017)

    assert "pass" not in states["size"]
    assert states["size"].count("fail") >= 1

    states, degrees = _states(evaluator, big, fields=12, seed=4300, tau=0.032)

    assert "pass" not in states["size"]
    assert states["size"].count("inconclusive") >= 8
    assert 6.0 <= degrees <= 9.0

    states, _ = _states(
        evaluator, exact["model"], fields=12, seed=4400, shear=(0.02, 0.0)
    )

    assert states["e1"] == ["fail"] * 12
    assert "fail" not in states["size"] + states["e2"]

    states, _ = _states(evaluator, short, fields=12, seed=4500)

    assert states["wing"] == ["fail"] * 12
    assert "fail" not in states["e1"] + states["e2"]


def test_an_inconclusive_mode_stops_unless_declared_and_a_fail_always_stops(
    psf_reference, exact
) -> None:
    big = _model(
        _dilated_cube(psf_reference, exact["transfer"], 1.03),
        "a kernel 3 per cent large",
    )
    image, labels, excluded, stars = _field(
        exact["evaluator"], TILE, np.random.default_rng(4301), tau=0.032
    )
    arguments = {
        "psf": big,
        "models": _models(big),
        "labels": labels,
        "excluded": excluded,
        "sky": RING,
        "gain": GAIN,
        "noise_correlation": None,
    }

    with pytest.raises(PSFStageError, match="size inconclusive") as stop:
        check_psf_against_stars(image, stars, settings=StarCheckSettings(), **arguments)

    assert stop.value.record["decision"] == "stop"
    assert stop.value.record["modes"]["size"]["state"] == "inconclusive"

    check = check_psf_against_stars(image, stars, settings=DECLARED, **arguments)
    declared = [item for item in check.record["limitations"] if item["mode"] == "size"]

    assert check.decision == "pass_with_limitations"
    assert declared and declared[0]["declaration"] == "accept_inconclusive"
    assert any("size mode" in warning for warning in check.warnings)

    image, labels, excluded, stars = _field(
        exact["evaluator"], TILE, np.random.default_rng(4000)
    )
    arguments.update(labels=labels, excluded=excluded)

    with pytest.raises(PSFStageError, match="size fail") as stop:
        check_psf_against_stars(image, stars, settings=DECLARED, **arguments)

    assert stop.value.record["modes"]["size"]["state"] == "fail"


def test_only_the_size_mode_stops(psf_reference, exact, monkeypatch) -> None:
    # The shears and the wing mode never stop: a shear of 0.02 along x against
    # the right model fails e1, and a model short of 2 per cent of its wings
    # fails the wing mode, without a declaration of either; an inconclusive
    # size mode of a PSF made from stars whose sizes scatter by 2 per cent
    # does not stop either, and the size systematic at the target carries the
    # square of its mean, not its standard error. Each mode in a state other
    # than pass is named in a warning with its state, its mean and its
    # standard error, and kept as a limitation; the PSF at the target records
    # every such mode, with sqrt(m^2 + SE^2), its declaration, whether its
    # size systematic already holds it, true for the size mode of both ways,
    # and whether the uncertainties of the results must still carry it, the
    # opposite; recording them adds no term to it. A size mode that fails
    # still stops a PSF made from the stars, declared or not.
    short = _model(_wing_deficit(exact["cube"]), "a kernel short of wings")
    size_only = StarCheckSettings(accept_inconclusive=("size",))

    for model, shear, seed, mode in (
        (exact["model"], (0.02, 0.0), 4400, "e1"),
        (short, None, 4500, "wing"),
    ):
        image, labels, excluded, stars = _field(
            exact["evaluator"], TILE, np.random.default_rng(seed), shear=shear
        )
        check = check_psf_against_stars(
            image,
            stars,
            psf=model,
            models=_models(model),
            labels=labels,
            excluded=excluded,
            sky=RING,
            gain=GAIN,
            noise_correlation=None,
            settings=size_only,
        )
        summary = check.modes[mode]
        limitation = next(
            item for item in check.record["limitations"] if item.get("mode") == mode
        )
        warned = [text for text in check.warnings if f"The {mode} mode" in text]
        result = psf_at_target(check, target=(150.0, 150.0))
        kept, terms = result["kept_modes"], result["systematic"]

        assert summary["state"] == "fail"
        assert check.decision == "pass_with_limitations"
        assert limitation["declaration"] is None and limitation["state"] == "fail"
        assert limitation["mean"] == summary["mean"]
        assert limitation["se"] == summary["se"]
        assert len(warned) == 1
        assert "stars fails" in warned[0] and "tolerances are interim" in warned[0]
        assert f"{summary['mean']:+.4g}" in warned[0]
        assert f"{summary['se']:.3g}" in warned[0]
        assert set(kept) == {
            name for name in MODES if check.modes[name]["state"] != "pass"
        }
        assert kept[mode] == {
            "state": "fail",
            "mean": summary["mean"],
            "se": summary["se"],
            "root_sum_square": math.hypot(summary["mean"], summary["se"]),
            "declared": False,
            "in_sigma_sys": False,
            "enters_bars": True,
        }

        for name, entry in kept.items():
            assert entry["declared"] is (
                name == "size" and entry["state"] == "inconclusive"
            ), name
            assert entry["in_sigma_sys"] is (name == "size"), name
            assert entry["enters_bars"] is (name != "size"), name

        assert terms["variance"] == pytest.approx(
            terms["mean2"] + terms["se2"] + terms["scatter2"] + terms["colour2"]
        )

        # The size mode of this PSF from a file, made inconclusive and
        # declared, is kept and marked: the size systematic already holds its
        # m^2 + SE^2, which the uncertainties of the results must not count
        # twice.
        record = dict(check.record)
        record["modes"] = {
            **record["modes"],
            "size": {**record["modes"]["size"], "state": "inconclusive"},
        }
        marked = psf_at_target(
            PSFCheck(identity=_digest(f"{mode} and size"), record=record, warnings=()),
            target=(150.0, 150.0),
        )
        size_entry = marked["kept_modes"]["size"]

        assert size_entry["declared"] is True and size_entry["in_sigma_sys"] is True
        assert size_entry["enters_bars"] is False
        assert marked["declared"]["size"]["enters_bars"] is False
        assert size_entry["root_sum_square"] ** 2 == pytest.approx(
            marked["systematic"]["mean2"] + marked["systematic"]["se2"], rel=1.0e-12
        )

    for number in range(3000, 3020):
        field = _field(
            exact["evaluator"], TILE, np.random.default_rng(number), tau=0.02
        )

        try:
            build = _build(field)
        except PSFStageError:
            continue

        break
    else:
        pytest.fail("No field of the seeds 3000 to 3019 builds.")

    image, labels, excluded, stars = field
    arguments = {
        "build": build,
        "labels": labels,
        "excluded": excluded,
        "sky": RING,
        "gain": GAIN,
        "noise_correlation": None,
    }
    check = check_psf_against_stars(
        image, stars, settings=StarCheckSettings(), **arguments
    )
    size = check.modes["size"]
    limitation = next(
        item for item in check.record["limitations"] if item.get("mode") == "size"
    )
    result = psf_at_target(check, target=(150.0, 150.0))
    terms = result["systematic"]

    assert size["state"] == "inconclusive"
    assert limitation["declaration"] is None
    assert any("does not stop a PSF made from the stars" in t for t in check.warnings)
    assert terms["size_mode"]["term"] == size["mean"] ** 2
    assert terms["size_mode"]["mean"] == size["mean"]
    assert terms["size_mode"]["se"] == size["se"]
    assert "square of the mean of its size mode" in terms["size_mode"]["reason"]
    assert result["declared"] == {}
    assert set(result["kept_modes"]) == {
        name for name in MODES if check.modes[name]["state"] != "pass"
    }
    assert result["kept_modes"]["size"] == {
        "state": "inconclusive",
        "mean": size["mean"],
        "se": size["se"],
        "root_sum_square": math.hypot(size["mean"], size["se"]),
        "declared": False,
        "in_sigma_sys": True,
        "enters_bars": False,
    }
    assert terms["variance"] == pytest.approx(
        terms["tau_field2"]
        + terms["tau_rest2"] / terms["n_effective"]
        + terms["plane2"]
        + terms["gradient2"]
        + size["mean"] ** 2
    )

    original = checks._mode_summary

    def failing(results, mode, tolerance):
        summary = original(results, mode, tolerance)

        if mode == "size":
            summary = {**summary, "state": "fail", "reason": "set to fail here"}

        return summary

    monkeypatch.setattr(checks, "_mode_summary", failing)

    for settings in (StarCheckSettings(), DECLARED):
        with pytest.raises(PSFStageError, match="size fail") as stop:
            check_psf_against_stars(image, stars, settings=settings, **arguments)

        assert stop.value.record["decision"] == "stop"


def test_a_mode_that_no_star_measures_has_no_mean(exact, monkeypatch) -> None:
    """The wing mode when no star has an annulus that can be read.

    A mode without a measured star has no mean, not a mean of zero: the
    warning and the limitation of the wing mode, which does not stop, say
    that it was not measured, declared or not, and the PSF at the target
    carries no offset for it, nor for a mode measured by one star, whose
    mean has no standard error; it records the mode among those kept, with
    its declaration and without sqrt(m^2 + SE^2).
    """
    monkeypatch.setattr(
        checks,
        "_wing_mode",
        lambda *arguments: {
            "value": None,
            "se": None,
            "reason": "the annulus of the wings leaves the image",
        },
    )
    image, labels, excluded, stars = _field(
        exact["evaluator"], TILE, np.random.default_rng(4900)
    )
    arguments = {
        "psf": exact["model"],
        "models": _models(exact["model"]),
        "labels": labels,
        "excluded": excluded,
        "sky": RING,
        "gain": GAIN,
        "noise_correlation": None,
    }

    undeclared = check_psf_against_stars(
        image, stars, settings=StarCheckSettings(), **arguments
    )
    check = check_psf_against_stars(image, stars, settings=DECLARED, **arguments)
    wing = check.modes["wing"]

    for result, declaration in ((undeclared, None), (check, "accept_inconclusive")):
        limitation = next(
            item for item in result.record["limitations"] if item.get("mode") == "wing"
        )

        assert result.decision == "pass_with_limitations"
        assert limitation["declaration"] == declaration
        assert limitation["mean"] is None and limitation["state"] == "inconclusive"
        assert any(
            "wing mode" in text and "mean not measured" in text
            for text in result.warnings
        )

    assert wing["mean"] is None and wing["se"] is None and wing["n_stars"] == 0

    result = psf_at_target(check, target=(150.0, 150.0))
    unmeasured = {
        "state": "inconclusive",
        "mean": None,
        "se": None,
        "root_sum_square": None,
        "in_sigma_sys": False,
        "enters_bars": True,
    }

    assert result["declared"]["wing"]["carried"] is None
    assert "no mean" in result["declared"]["wing"]["reason"]
    assert result["declared"]["wing"]["in_sigma_sys"] is False
    assert result["declared"]["wing"]["enters_bars"] is True
    assert result["kept_modes"]["wing"] == {**unmeasured, "declared": True}
    assert psf_at_target(undeclared, target=(150.0, 150.0))["kept_modes"][
        "wing"
    ] == {**unmeasured, "declared": False}
    json.dumps(result, allow_nan=False)

    record = dict(check.record)
    record["modes"] = {
        **record["modes"],
        "wing": {**record["modes"]["wing"], "mean": 0.004, "n_stars": 1},
    }
    single = psf_at_target(
        PSFCheck(identity=_digest("one star"), record=record, warnings=()),
        target=(150.0, 150.0),
    )

    assert single["declared"]["wing"]["mean"] == 0.004
    assert single["declared"]["wing"]["carried"] is None
    assert "no standard error" in single["declared"]["wing"]["reason"]
    assert single["kept_modes"]["wing"] == {
        **unmeasured,
        "mean": 0.004,
        "declared": True,
    }


def test_the_sizes_of_the_stars_are_compared_with_the_sizes_of_the_models(
    psf_reference, exact
) -> None:
    """Models of four sizes about the stars, against stars of one size or not.

    Independent answer: the slope of the size modes on the sizes that the
    models predict, ``ln(F_half_i / F_half_target)``, is -1 when the stars all
    share the target's size and 0 when each star has the size of its model.
    Tolerance: 0.15, the noise of the slope over 16 stars of the tile's list
    with models 2 per cent apart.
    """
    scales = (0.97, 0.99, 1.01, 1.03)
    cubes = {s: _dilated_cube(psf_reference, exact["transfer"], s) for s in scales}
    models = {s: _model(cubes[s], f"a model dilated by {s}") for s in scales}
    chosen = [scales[index % 4] for index in range(len(TILE))]
    evaluators = {s: effective_evaluator(cubes[s]) for s in scales}

    for follow, expected in ((False, -1.0), (True, 0.0)):
        rng = np.random.default_rng(4600)
        field = _field(exact["evaluator"], TILE, rng)
        image, labels, excluded, stars = field

        if follow:
            image = image.copy()

            for index, star in enumerate(stars):
                # Replace each star by the star of its model's size.
                column, row = round(star["x"]), round(star["y"])
                phase = (column - star["x"], row - star["y"])
                box = (
                    slice(row - STAMP, row + STAMP + 1),
                    slice(column - STAMP, column + STAMP + 1),
                )
                peak = _stamp(exact["evaluator"], (0.0, 0.0)).max()
                old = _stamp(exact["evaluator"], phase)
                new = _stamp(evaluators[chosen[index]], phase)
                image[box] += TILE[index] / peak * (new - old)

        record = _compare(
            (image, labels, excluded, stars),
            psf=exact["model"],
            models={index: models[chosen[index]] for index in range(len(TILE))},
        )

        assert record["size_pattern"]["slope"] == pytest.approx(expected, abs=0.15)


def _correlated(rng, shape, kernel):
    """Return Gaussian noise of unit variance correlated by a kernel."""
    pad = kernel.shape[0] // 2
    white = rng.normal(size=(shape[0] + 2 * pad, shape[1] + 2 * pad))

    return ndimage.convolve(white, kernel, mode="constant")[pad:-pad, pad:-pad]


def test_the_correlation_of_the_noise_enters_the_fit_of_a_star(exact) -> None:
    """One star in noise correlated over neighbouring pixels, 200 times.

    The noise is white noise convolved by ``c`` outer ``c``, ``c = (0.293, 1,
    0.293)`` normalised to unit variance, whose correlation is the
    autocorrelation of the kernel: 0.50 and 0.073 at one and two pixels along
    an axis, sum 4.61. Independent answer: the
    empirical standard deviation of the size mode over the realisations.
    Tolerance: 15 per cent on the ratio of the standard error of the fit that
    declares the correlation to it, 1.05 here; the fit that takes the noise
    as white gives an error too small, 0.74 of the empirical one here,
    asserted below 0.8.
    """
    half = 12
    phase = (0.21, -0.17)
    evaluator = exact["evaluator"]
    templates = mode_templates(evaluator, phase, half=half)
    kernel = checks._ModelKernel(evaluator, phase, half)
    row = np.array([0.293, 1.0, 0.293])
    smoothing = np.outer(row, row)
    smoothing /= math.sqrt((smoothing**2).sum())
    correlation = ndimage.correlate(np.pad(smoothing, 1), smoothing, mode="constant")
    correlation /= correlation[2, 2]
    star = templates.kernel / templates.kernel.sum()
    noise = 0.01 * star.max()
    variance = np.full(star.shape, noise**2)
    offsets = np.arange(-half, half + 1)
    mask = np.hypot(offsets[None, :] + phase[0], offsets[:, None] + phase[1]) <= 9.0
    rng = np.random.default_rng(4700)
    sizes, errors, whites = [], [], []

    for _ in range(200):
        window = star + noise * _correlated(rng, star.shape, smoothing)
        fit = checks._fit_star(window, variance, mask, kernel, templates, correlation)
        white = checks._fit_star(window, variance, mask, kernel, templates, None)
        sizes.append(fit["theta"][3])
        errors.append(fit["errors"][3])
        whites.append(white["errors"][3])

    empirical = float(np.std(sizes))

    assert correlation.sum() == pytest.approx(4.609, abs=0.01)
    assert correlation[2, 3] == pytest.approx(0.50, abs=0.01)
    assert np.mean(errors) / empirical == pytest.approx(1.0, abs=0.15)
    assert np.mean(whites) / empirical < 0.8


def test_the_comparison_refuses_arguments_that_contradict_each_other(exact) -> None:
    field = _field(exact["evaluator"], TILE, np.random.default_rng(4800))
    image, labels, excluded, stars = field
    build = _build(field)
    base = {
        "labels": labels,
        "excluded": excluded,
        "sky": RING,
        "gain": GAIN,
        "noise_correlation": None,
        "settings": StarCheckSettings(),
    }
    models = _models(exact["model"])
    small = _model(
        exact["cube"][:, :, 7:-7, 7:-7]
        / exact["cube"][:, :, 7:-7, 7:-7].sum(axis=(-2, -1), keepdims=True),
        "small",
    )

    cases = [
        ({"build": build, "models": models}, ValueError, "exactly one"),
        ({}, ValueError, "exactly one"),
        ({"models": {0: exact["model"]}}, ValueError, "one model for every star"),
        ({"build": build, "gain": 8.0}, ValueError, "gain of the build"),
        ({"build": build, "psf": exact["model"]}, ValueError, "without psf"),
        (
            {
                "build": build,
                "settings": StarCheckSettings(models_fitted_on_these_stars=True),
            },
            ValueError,
            "held out",
        ),
        (
            {
                "build": build,
                "sky": BuilderSettings(
                    sky_inner_radius=31.0,
                    sky_outer_radius=45.0,
                    mask_growth_pixels=5,
                    support_half_size=22,
                ),
            },
            ValueError,
            "radii of the build",
        ),
        ({"models": _models(small)}, ValueError, "outer wing radius"),
        ({"build": build, "settings": "no"}, TypeError, "StarCheckSettings"),
    ]

    for changes, error, message in cases:
        arguments = {**base, **changes}

        with pytest.raises(error, match=message):
            check_psf_against_stars(image, stars, **arguments)

    for bad, error in (
        ({"size_tolerance": 0.0}, ValueError),
        ({"wing_radii": (20.0, 8.0)}, ValueError),
        ({"accept_inconclusive": ("size", "size")}, ValueError),
        ({"accept_inconclusive": ("colour",)}, ValueError),
        ({"accept_inconclusive": ["size"]}, TypeError),
        ({"models_fitted_on_these_stars": 1}, TypeError),
    ):
        with pytest.raises(error):
            StarCheckSettings(**bad)


def test_the_comparison_is_a_product_with_an_identity(exact) -> None:
    field = _field(exact["evaluator"], TILE, np.random.default_rng(4900))
    image, labels, excluded, stars = field
    arguments = {
        "psf": exact["model"],
        "models": _models(exact["model"]),
        "labels": labels,
        "excluded": excluded,
        "sky": RING,
        "gain": GAIN,
        "noise_correlation": None,
    }
    first = check_psf_against_stars(image, stars, settings=DECLARED, **arguments)
    again = check_psf_against_stars(image, stars, settings=DECLARED, **arguments)
    other = check_psf_against_stars(
        image,
        stars,
        settings=StarCheckSettings(size_tolerance=0.02, accept_inconclusive=MODES),
        **arguments,
    )
    fitted = check_psf_against_stars(
        image,
        stars,
        settings=StarCheckSettings(
            accept_inconclusive=MODES, models_fitted_on_these_stars=True
        ),
        **arguments,
    )
    product = first.product()

    assert first.identity == again.identity != other.identity
    assert product.stage == PSF_CHECK_STAGE and product.version == 1
    assert product.identity == first.identity
    assert dict(product.record) == dict(first.record)
    assert first.route == "file" and len(first.stars) == len(TILE)
    assert set(first.modes) == set(MODES)
    assert first.record["psf"]["identity"] == exact["model"].identity
    assert any(
        item["declaration"] == "models_fitted_on_these_stars"
        for item in fitted.record["limitations"]
    )
    assert any("in sample" in warning for warning in fitted.warnings)
    json.dumps(dict(first.record), allow_nan=False)

    with pytest.raises(TypeError):
        first.record["route"] = "stars"


# --- The PSF at the target ------------------------------------------------------------

ERRORS = np.array(
    [
        0.002,
        0.009,
        0.023,
        0.0038,
        0.007,
        0.002,
        0.0138,
        0.022,
        0.0034,
        0.0022,
        0.0021,
        0.0052,
        0.0069,
        0.0026,
        0.0019,
        0.0034,
    ]
)
"""Standard errors of the size modes of the tile's 16 stars, as the comparison
measures them for a Moffat profile of 2.8 px, in ``ln s``."""


def _synthetic_check(route, sizes, errors, x, y, **changes) -> PSFCheck:
    """Return a comparison with the stars made of given size modes."""
    peaks = changes.pop("peaks", [None] * len(sizes))
    psf_sizes = changes.pop("psf_sizes", [None] * len(sizes))
    stars = [
        {
            "index": index,
            "label": index + 1,
            "x": float(x[index]),
            "y": float(y[index]),
            "size": float(sizes[index]),
            "size_error": float(errors[index]),
            "peak_sigma": peaks[index],
            "psf_size": psf_sizes[index],
        }
        for index in range(len(sizes))
    ]
    modes = {
        mode: {"state": "pass", "mean": 0.0, "se": 0.001, "tolerance": 0.01, "nu": 7.0}
        for mode in MODES
    }
    modes["size"].update(changes.pop("size", {}))
    record = {
        "route": route,
        "stars": stars,
        "modes": modes,
        "decision": "pass",
        "settings": {"accept_inconclusive": list(changes.pop("declared", ()))},
        "build": {"n_effective": changes.pop("n_effective", 10.0)},
    }

    if route == "stars":
        # The sizes against the common reference, which the scatter and the
        # plane of a PSF made from the stars read, and the effective position
        # of its kernel, by default the mean position of the stars.
        kernel = changes.pop("kernel", (float(np.mean(x)), float(np.mean(y))))
        record["reference"] = {"stars": stars}
        record["build"]["kernel_position"] = {"x": kernel[0], "y": kernel[1]}

    return PSFCheck(identity=_digest(json.dumps(record)), record=record, warnings=())


def test_the_interval_of_the_scatter_covers_its_true_value() -> None:
    """The Q-profile interval of the intrinsic scatter over 200 synthetic sets.

    Each set holds the size modes of 16 stars drawn from ``N(0, sigma_i**2 +
    tau**2)`` with the standard errors of the tile's stars and ``tau = 0.02``.
    Independent answer: the true ``tau``. Tolerance: the 90 per cent interval
    holds it in at least 85 per cent of the sets; 91.5 per cent here.
    """
    rng = np.random.default_rng(5000)
    covered = 0

    for _ in range(200):
        sizes = rng.normal(0.0, np.sqrt(ERRORS**2 + 0.02**2))
        x, y = rng.uniform(0.0, 300.0, (2, len(ERRORS)))
        result = psf_at_target(
            _synthetic_check("stars", sizes, ERRORS, x, y), target=(150.0, 150.0)
        )
        low, high = result["scatter"]["interval_tau"]
        covered += low <= 0.02 <= high

    assert covered >= 170


def test_the_plane_at_the_target_equals_a_direct_computation() -> None:
    """The value of the plane at the target and its variance, mean included.

    Independent answer: the weighted least-squares plane of the size modes in
    the uncentred coordinates, weights ``1 / (sigma_i**2 + tau**2)`` with the
    estimated ``tau``, its value ``x_t^T beta`` and variance
    ``x_t^T (X^T W X)^-1 x_t`` at ``x_t = (1, x_target, y_target)``.
    Tolerance: 1e-10 relative, rounding.
    """
    rng = np.random.default_rng(5100)
    x, y = rng.uniform(0.0, 300.0, (2, len(ERRORS)))
    sizes = (
        0.002 + 2.0e-5 * x - 1.0e-5 * y + rng.normal(0.0, np.sqrt(ERRORS**2 + 0.01**2))
    )
    target = (210.0, 95.0)
    result = psf_at_target(
        _synthetic_check("stars", sizes, ERRORS, x, y), target=target
    )
    tau2 = result["scatter"]["tau2"]
    design = np.column_stack([np.ones_like(x), x, y])
    weights = 1.0 / (ERRORS**2 + tau2)
    covariance = np.linalg.inv(design.T @ (weights[:, None] * design))
    beta = covariance @ (design.T @ (weights * sizes))
    at = np.array([1.0, *target])

    assert tau2 > 0.0
    assert result["plane"]["value"] == pytest.approx(at @ beta, rel=1.0e-10)
    assert result["plane"]["variance"] == pytest.approx(
        at @ covariance @ at, rel=1.0e-10
    )
    assert result["plane"]["slopes"] == pytest.approx(beta[1:], rel=1.0e-8)

    # Stars on a line do not determine a plane: the weighted mean and its
    # variance take its place.
    line = psf_at_target(
        _synthetic_check("stars", sizes, ERRORS, x, 0.5 * x + 3.0), target=target
    )
    tau2 = line["scatter"]["tau2"]
    weights = 1.0 / (ERRORS**2 + tau2)

    assert line["plane"]["slopes"] is None
    assert line["plane"]["variance"] == pytest.approx(1.0 / weights.sum())
    assert line["plane"]["value"] == pytest.approx(weights @ sizes / weights.sum())


def test_the_size_systematic_follows_each_way() -> None:
    rng = np.random.default_rng(5200)
    x, y = rng.uniform(0.0, 300.0, (2, len(ERRORS)))
    sizes = rng.normal(0.0, np.sqrt(ERRORS**2 + 0.012**2))
    target = (150.0, 150.0)

    stars = psf_at_target(_synthetic_check("stars", sizes, ERRORS, x, y), target=target)
    tau2 = stars["scatter"]["tau2_carried"]
    plane = stars["plane"]
    gradient = stars["systematic"]["gradient"]

    # The size systematic carries the one-sided 80 per cent bound of the
    # scatter, not the Paule-Mandel estimate, which weighs the plane; it
    # holds only its terms, the bound itself staying with the scatter.
    assert tau2 > stars["scatter"]["tau2"] > 0.0
    assert stars["systematic"]["tau_field2"] == tau2
    assert "tau2_carried" not in stars["systematic"]
    assert stars["scatter"]["carried_level"] == 0.8
    assert "Paule-Mandel" in plane["weights"]
    # The variance of the plane at the target always enters; the gradient
    # term, the change of the plane from the effective position of the kernel
    # to the target, enters as d**2 beyond twice its standard deviation, which
    # this set, drawn without a gradient, does not reach: d / sigma_d = 1.1.
    carried = abs(gradient["value"]) > 2.0 * gradient["sigma"]
    gradient2 = gradient["value"] ** 2 if carried else 0.0
    plane2 = plane["variance"] + gradient2

    assert not carried
    assert gradient["carried"] is carried
    assert "cannot be carried" not in gradient["reason"]

    # tau is measured about the weighted mean, so d / sigma_d cannot exceed
    # sqrt(N - 1): with five stars, even under a gradient of 1e-3 per pixel,
    # the term cannot be carried, and the reason says so.
    five = psf_at_target(
        _synthetic_check(
            "stars", sizes[:5] + 1.0e-3 * (x[:5] - 150.0), ERRORS[:5], x[:5], y[:5]
        ),
        target=target,
    )["systematic"]["gradient"]

    assert not five["carried"]
    assert "cannot be carried" in five["reason"]
    assert stars["systematic"]["plane2"] == pytest.approx(plane["variance"])
    assert stars["systematic"]["gradient2"] == pytest.approx(gradient2)
    assert stars["systematic"]["variance"] == pytest.approx(tau2 + plane2)

    shared = psf_at_target(
        _synthetic_check("stars", sizes, ERRORS, x, y, n_effective=8.0),
        target=target,
        star_level_share=0.5,
    )

    assert shared["systematic"]["variance"] == pytest.approx(
        0.5 * tau2 + 0.5 * tau2 / 8.0 + plane2
    )

    declared = psf_at_target(
        _synthetic_check(
            "stars",
            sizes,
            ERRORS,
            x,
            y,
            declared=("size",),
            size={"state": "inconclusive", "mean": -0.02, "se": 0.006},
        ),
        target=target,
    )

    # A PSF made from the stars carries the square of the mean of its size
    # mode, declared or not, and not its standard error: the declaration
    # carries |m|, which the size systematic holds.
    size_mode = declared["systematic"]["size_mode"]

    assert declared["declared"]["size"]["carried"] == 0.02
    assert declared["declared"]["size"]["reason"] == size_mode["reason"]
    assert declared["declared"]["size"]["in_sigma_sys"] is True
    assert declared["declared"]["size"]["enters_bars"] is False
    assert (size_mode["mean"], size_mode["se"], size_mode["term"]) == (
        -0.02,
        0.006,
        pytest.approx(4.0e-4, rel=1.0e-12),
    )
    assert size_mode["state"] == "inconclusive"
    assert "square of the mean of its size mode" in size_mode["reason"]
    assert declared["systematic"]["variance"] == pytest.approx(
        tau2 + plane2 + 4.0e-4
    )

    model = _synthetic_check(
        "file", sizes, ERRORS, x, y, size={"mean": 0.004, "se": 0.002}
    )
    colour = {"value": 0.003, "source": "the tests"}
    with_stars = psf_at_target(model, target=target, colour_term=colour)
    without = psf_at_target(
        model, target=target, colour_term=colour, route_f_target_scatter="none"
    )

    assert with_stars["systematic"]["variance"] == pytest.approx(
        0.004**2 + 0.002**2 + tau2 + 0.003**2
    )
    assert without["systematic"]["variance"] == pytest.approx(
        0.004**2 + 0.002**2 + 0.003**2
    )
    assert with_stars["systematic"]["colour"] == colour

    # A size systematic above 0.01 warns, as with the carried bound of the
    # scatter here, 0.0116 from the stars and 0.0125 with the scatter of the
    # stars about the models; below it, 0.0054 without that scatter, it does
    # not.
    assert with_stars["systematic"]["scatter2"] == tau2
    assert without["systematic"]["scatter2"] == 0.0
    assert without["scatter"]["tau2_carried"] == tau2
    assert "tau2_carried" not in without["systematic"]

    for result, warned in ((with_stars, True), (declared, True), (without, False)):
        assert (result["systematic"]["sigma"] > 0.01) is warned
        assert any("above 0.01" in text for text in result["warnings"]) is warned
    json.dumps([stars, shared, declared, with_stars, without], allow_nan=False)

    unreferenced = _synthetic_check("stars", sizes, ERRORS, x, y)
    record = {
        key: value for key, value in unreferenced.record.items() if key != "reference"
    }
    unreferenced = PSFCheck(
        identity=_digest(json.dumps(record)), record=record, warnings=()
    )
    record = {**_synthetic_check("stars", sizes, ERRORS, x, y).record}
    record["build"] = {"n_effective": 10.0}
    unplaced = PSFCheck(
        identity=_digest(json.dumps(record)), record=record, warnings=()
    )

    for check, changes, error in (
        (
            _synthetic_check("stars", sizes, ERRORS, x, y),
            {"colour_term": colour},
            ValueError,
        ),
        (unreferenced, {}, ValueError),
        (unplaced, {}, ValueError),
        (model, {"star_level_share": 0.5}, ValueError),
        (model, {"route_f_target_scatter": "all"}, ValueError),
        (model, {"colour_term": {"value": 0.003}}, TypeError),
        (
            _synthetic_check("file", sizes[:2], ERRORS[:2], x[:2], y[:2]),
            {},
            PSFStageError,
        ),
    ):
        with pytest.raises(error):
            psf_at_target(check, target=target, **changes)


def test_a_psf_from_the_stars_carries_the_offset_of_its_size_mode_not_its_error() -> (
    None
):
    """The size systematic of a PSF made from the stars, its size mode offset
    by 0.02, whatever the state and the standard error of the mode.

    Sixteen stars of equal standard error 0.009 at random positions in a
    field of 300 px (seed 5300), their size modes drawn with a scatter of
    0.01, the target at the effective position of the kernel, so that the
    change of the plane from the kernel to the target, ``d``, is zero and no
    gradient term is carried. Independent answers, in closed form with equal
    errors ``sigma``: the Paule-Mandel ``tau**2 = max(0, S / (N - 1) -
    sigma**2)`` and the carried bound ``tau_+**2 = max(0, S / chi2_(N-1)(0.20)
    - sigma**2)``, ``S`` the sum of the squares of the size modes about their
    mean; the variance of the plane at the target, ``(sigma**2 + tau**2)``
    times the first diagonal element of ``(X^T X)^-1``, ``X`` the rows ``(1,
    x - x_t, y - y_t)`` of ordinary least squares with equal weights; and the
    size systematic ``tau_+**2 + sigma_plane**2 + m**2``, ``m`` = 0.02 the
    mean of the size mode. Tolerance: 1e-12 relative, rounding. The same for
    a standard error of the mode of 0.009 or 0.05 and a state pass,
    inconclusive or inconclusive and declared: the mean is the offset common
    to the kernels made without each star, which ``tau`` and the plane do not
    hold, and the standard error holds the scatter of the stars, which they
    carry. A declared mode carries ``|m|``; the mode, kept when it does not
    pass, is held by the size systematic and must not enter the bars again.
    """
    rng = np.random.default_rng(5300)
    count, sigma, offset = 16, 0.009, 0.02
    errors = np.full(count, sigma)
    sizes = rng.normal(0.0, 0.01, count) + rng.normal(0.0, sigma, count)
    x, y = rng.uniform(0.0, 300.0, (2, count))
    target = (140.0, 165.0)
    spread = float(np.sum((sizes - sizes.mean()) ** 2))
    tau2 = max(0.0, spread / (count - 1) - sigma**2)
    level = float(stats.chi2.ppf(0.20, count - 1))
    carried = max(0.0, spread / level - sigma**2)
    design = np.column_stack([np.ones(count), x - target[0], y - target[1]])
    plane2 = (sigma**2 + tau2) * float(np.linalg.inv(design.T @ design)[0, 0])
    expected = carried + plane2 + offset**2
    variances = set()

    for state, declared in (
        ("pass", ()),
        ("inconclusive", ()),
        ("inconclusive", ("size",)),
    ):
        for se in (0.009, 0.05):
            result = psf_at_target(
                _synthetic_check(
                    "stars",
                    sizes,
                    errors,
                    x,
                    y,
                    kernel=target,
                    declared=declared,
                    size={"state": state, "mean": offset, "se": se},
                ),
                target=target,
            )
            terms = result["systematic"]

            assert not terms["gradient"]["carried"]
            assert terms["gradient2"] == 0.0
            assert terms["size_mode"]["term"] == pytest.approx(offset**2, rel=1e-15)
            assert terms["variance"] == pytest.approx(expected, rel=1.0e-12)
            variances.add(terms["variance"])

            if state == "pass":
                assert result["kept_modes"] == {}
                continue

            kept = result["kept_modes"]["size"]

            assert kept["in_sigma_sys"] is True and kept["enters_bars"] is False
            assert kept["declared"] is bool(declared)

            if declared:
                entry = result["declared"]["size"]

                assert entry["carried"] == offset
                assert entry["in_sigma_sys"] is True
                assert entry["enters_bars"] is False

    assert len(variances) == 1


def test_the_mean_size_mode_of_a_psf_from_the_stars_holds_little_of_their_scatter(
    scattered_two,
) -> None:
    """The mean of the held-out size modes over the 40 fields whose stars
    scatter by 2 per cent in size (the fixture of the tests above).

    The held-out size modes are deleted residuals of the regression of the
    build, ``m_i = (y_i - yhat_i) / (1 - h_i) - b``, ``b`` an offset common to
    the kernels; weighted as the comparison weighs them, the normal equations
    give ``mbar = -b``: the scatter of the stars cancels from the mean and
    stays in its jackknife standard error. Independent answer: that identity,
    which makes the spread of the mean over the fields small against the
    standard error. Tolerance: the standard deviation of the mean over the
    fields at most 0.35 times the median standard error; 0.170 here, 0.0015
    against 0.0088, and about 1 if the mean carried the scatter. So
    the size systematic of a PSF made from the stars may carry
    the square of the mean without counting the scatter twice.
    """
    fields, _ = scattered_two
    summaries = [field["record"]["modes"]["size"] for field in fields]
    means = np.array([summary["mean"] for summary in summaries], dtype=float)
    errors = np.array([summary["se"] for summary in summaries], dtype=float)

    assert len(fields) == 40
    assert np.all(np.isfinite(means)) and np.all(errors > 0.0)
    assert np.std(means, ddof=1) <= 0.35 * np.median(errors), (
        np.std(means, ddof=1),
        np.median(errors),
    )


def test_a_gradient_at_the_target_enters_the_size_systematic() -> None:
    """Size modes with a gradient of 1e-4 per pixel along x across the field.

    16 stars at the standard errors of the tile's stars, uniform over 300 x 300
    px, the effective position of the kernel at (140, 160), the target at the
    edge of the field, (300, 150). Independent answer: the gradient term
    ``d = b (x_t - x_K) + c (y_t - y_K)`` and ``sigma_d**2 = g^T Cov(b, c)
    g``, ``g = (x_t - x_K, y_t - y_K)``, from a direct computation, the
    weighted least-squares plane in the uncentred coordinates, weights ``1 /
    (sigma_i**2 + tau**2)`` with the estimated ``tau``; and the true change,
    0.016. Tolerance: 1e-8 relative, rounding, for ``d`` and ``sigma_d``, and
    0.005 for ``d`` against the true change. There ``d`` lies beyond twice
    ``sigma_d``: the kernel does not follow the gradient, so ``d**2`` enters
    the size systematic beside ``sigma_plane**2`` and the carried bound of
    the scatter, recorded with the reason. At the position of the kernel the
    term vanishes. An offset common to every star, as that of the reference
    from the PSF, moves the value of the plane and leaves ``d`` and
    ``sigma_d`` as they are, to 1e-8 relative. Without a plane there is no
    term, recorded.
    """
    rng = np.random.default_rng(5250)
    x, y = rng.uniform(0.0, 300.0, (2, len(ERRORS)))
    sizes = 1.0e-4 * (x - 150.0) + rng.normal(0.0, ERRORS)
    kernel = (140.0, 160.0)
    check = _synthetic_check("stars", sizes, ERRORS, x, y, kernel=kernel)

    edge = psf_at_target(check, target=(300.0, 150.0))
    tau2 = edge["scatter"]["tau2"]
    design = np.column_stack([np.ones_like(x), x, y])
    weights = 1.0 / (ERRORS**2 + tau2)
    covariance = np.linalg.inv(design.T @ (weights[:, None] * design))
    beta = covariance @ (design.T @ (weights * sizes))
    step = np.array([300.0 - kernel[0], 150.0 - kernel[1]])
    gradient = edge["systematic"]["gradient"]
    terms = edge["systematic"]

    assert gradient["value"] == pytest.approx(beta[1:] @ step, rel=1.0e-8)
    assert gradient["sigma"] == pytest.approx(
        math.sqrt(step @ covariance[1:, 1:] @ step), rel=1.0e-8
    )
    assert gradient["kernel_position"] == list(kernel)
    assert gradient["carried"] and "beyond" in gradient["reason"]
    assert abs(gradient["value"]) > 2.0 * gradient["sigma"]
    assert gradient["value"] == pytest.approx(0.016, abs=0.005)
    assert terms["plane2"] == pytest.approx(edge["plane"]["variance"])
    assert terms["gradient2"] == pytest.approx(gradient["value"] ** 2)
    assert terms["variance"] == pytest.approx(
        edge["scatter"]["tau2_carried"]
        + edge["plane"]["variance"]
        + gradient["value"] ** 2
    )

    at_kernel = psf_at_target(check, target=kernel)["systematic"]

    assert at_kernel["gradient"]["value"] == 0.0 == at_kernel["gradient2"]
    assert not at_kernel["gradient"]["carried"]

    shifted = psf_at_target(
        _synthetic_check("stars", sizes + 0.02, ERRORS, x, y, kernel=kernel),
        target=(300.0, 150.0),
    )

    assert shifted["plane"]["value"] == pytest.approx(edge["plane"]["value"] + 0.02)
    assert shifted["systematic"]["gradient"]["value"] == pytest.approx(
        gradient["value"], rel=1.0e-8
    )
    assert shifted["systematic"]["gradient"]["sigma"] == pytest.approx(
        gradient["sigma"], rel=1.0e-8
    )

    line = psf_at_target(
        _synthetic_check("stars", sizes, ERRORS, x, 0.5 * x + 3.0, kernel=kernel),
        target=(300.0, 150.0),
    )["systematic"]

    assert line["gradient"]["value"] is None and not line["gradient"]["carried"]
    assert "do not determine a plane" in line["gradient"]["reason"]
    assert line["gradient2"] == 0.0


def test_the_offset_of_the_reference_from_an_elliptical_psf_is_not_a_gradient(
    psf_reference,
) -> None:
    """The gradient term of an elliptical PSF whose stars share one size.

    The first 12 fields of the tile's 16 stars that build with the bounds of
    the geometry open and pass the comparison (seeds from 4000; none is left
    out), the exact effective Gaussian of 2.8 px with an axis ratio of 0.8 at
    0.5 rad dilated by ``exp(N(0, 0.02))``, the target at the centre of the
    image. The sizes of the stars against the round smooth reference carry
    its offset from the elliptical PSF: the value of the plane at the target
    lies beyond twice ``sigma_plane`` in 3 of the 12 fields. The gradient
    term, the change of the plane from the effective position of the kernel
    to the target, does not hold that offset. Independent answer: without a
    gradient ``d`` has zero mean. Tolerance: ``|d|`` beyond twice ``sigma_d``
    in at most 2 of the 12 fields, and the mean of ``d / sigma_d`` within
    +/- 1. Here 1 of 12, and +0.58 with a standard deviation of 0.98.
    """
    cube = psf_reference.effective_cube(
        psf_reference.gaussian(2.8, 0.8, 0.5), support=SUPPORT
    )
    evaluator = effective_evaluator(cube)
    ratios, carried, left, number = [], 0, [], 4000

    while len(ratios) < 12 and number < 4040:
        field = _field(evaluator, TILE, np.random.default_rng(number), tau=0.02)
        number += 1

        try:
            build = _build(field)
        except PSFStageError:
            left.append(number - 1)
            continue

        record = _compare(field, build=build)

        if "identity" not in record:
            left.append(number - 1)
            continue

        check = PSFCheck(identity=record["identity"], record=record, warnings=())
        side = field[0].shape[0]
        result = psf_at_target(check, target=(side / 2.0, side / 2.0))
        gradient = result["systematic"]["gradient"]
        ratios.append(gradient["value"] / gradient["sigma"])
        carried += gradient["carried"]

    assert len(ratios) == 12, left
    assert carried <= 2, ratios
    assert abs(np.mean(ratios)) <= 1.0, ratios


def test_a_known_gradient_is_recovered_from_the_kernel_to_the_target(exact) -> None:
    """Stars whose sizes follow a known gradient across the field.

    10 fields of 36 stars on a 6 x 6 grid 60 px apart, the peaks of the tile
    repeated, of the exact effective Moffat profile of 2.8 px dilated by
    ``exp(b (x - h) + c (y - h) + N(0, 0.005))``, ``(b, c) = (7e-5, -7e-5)``
    per pixel and ``(h, h)`` the centre of the image, built with the bounds of
    the geometry open and compared (seeds from 5600; none stops); the target
    at (330, 90), 120 px from the centre of the stars along each axis.
    Independent answer: the known gradient, whose change from the effective
    position of the kernel to the target is ``b (x_t - x_K) + c (y_t -
    y_K)``, 0.014 to 0.020 here, with ``(x_K, y_K)`` computed here from the
    design and the weights of the fit, which give its hat matrix, and the 121
    phases. Tolerance: in at least 9 of the 10 fields, ``d`` lies beyond
    twice ``sigma_d``, so that the term is carried, and within twice
    ``sigma_d`` of the known change. Here ``d / sigma_d`` lies between 4.5
    and 5.1, and ``d`` within 0.75 ``sigma_d`` of the known change, in all
    10 fields. The scatter of the sizes is measured about their weighted mean,
    so it takes in the gradient, 0.0115 against the true 0.005 (median), and
    holds ``d / sigma_d`` below ``sqrt(N - 1)``, 3.9 for the tile's 16 stars:
    hence 36.
    """
    gradient = (7.0e-5, -7.0e-5)
    target = (330.0, 90.0)
    peaks = (TILE * 3)[:36]
    rows = _phase_rows(np.array([(px, py) for py in PHASES for px in PHASES]))
    found, stopped, number = [], [], 5600

    while len(found) < 10 and number < 5640:
        field = _field(
            exact["evaluator"],
            peaks,
            np.random.default_rng(number),
            tau=0.005,
            gradient=gradient,
        )
        number += 1

        try:
            build = _build(field)
        except PSFStageError:
            stopped.append(number - 1)
            continue

        record = _compare(field, build=build)

        if "identity" not in record:
            stopped.append(number - 1)
            continue

        check = PSFCheck(identity=record["identity"], record=record, warnings=())
        term = psf_at_target(check, target=target)["systematic"]["gradient"]
        fit = build.fit
        coefficients = np.linalg.solve(
            fit.design.T @ (fit.weights[:, None] * fit.design),
            fit.design.T * fit.weights,
        )
        shares = rows.mean(axis=0) @ coefficients
        x_k, y_k = shares @ fit.positions
        known = gradient[0] * (target[0] - x_k) + gradient[1] * (target[1] - y_k)

        assert fit.design @ coefficients == pytest.approx(fit.hat, abs=1.0e-10)
        assert shares.sum() == pytest.approx(1.0, abs=1.0e-12)
        assert term["kernel_position"] == pytest.approx([x_k, y_k], abs=1.0e-9)

        found.append(
            term["carried"] and abs(term["value"] - known) <= 2.0 * term["sigma"]
        )

    assert len(found) == 10, stopped
    assert sum(found) >= 9, found


def test_the_carried_scatter_has_its_closed_form_with_equal_errors() -> None:
    """The one-sided 80 per cent bound of the scatter, with equal errors.

    With equal errors ``sigma`` the weighted mean is the plain mean and the Q
    statistic is ``S / (sigma**2 + tau**2)``, ``S`` the sum of the squares of
    the size modes about their mean, so the bound has a closed form. 20 sets
    of 3 to 30 stars at random positions, errors from 0.002 to 0.02 and a
    scatter of 0, 1 or 3 per cent, through the size systematic of both ways.
    Independent answer: ``tau_+**2 = max(0, S / chi2_(N-1)(0.20) -
    sigma**2)``. Tolerance: 2e-15 plus 2e-12 times the closed form, twice the
    error that the root finder of the stage allows, the sum of 1e-15 absolute
    and 1e-12 relative; here 8.6e-16 at most; zero when the closed form is
    zero, in 1 of the 20 sets. Only the bound enters the size systematic,
    through its terms; the bound itself stays with the scatter.
    """
    rng = np.random.default_rng(5800)
    zeros = 0

    assert checks.CARRIED_SCATTER_LEVEL == 0.8

    for _ in range(20):
        count = int(rng.integers(3, 31))
        sigma = float(rng.uniform(0.002, 0.02))
        tau = float(rng.choice([0.0, 0.01, 0.03]))
        sizes = rng.normal(0.0, tau, count) + rng.normal(0.0, sigma, count)
        x, y = rng.uniform(0.0, 300.0, (2, count))
        errors = np.full(count, sigma)
        level = float(stats.chi2.ppf(1.0 - checks.CARRIED_SCATTER_LEVEL, count - 1))
        closed = max(0.0, float(np.sum((sizes - sizes.mean()) ** 2)) / level - sigma**2)
        zeros += closed == 0.0
        stars = psf_at_target(
            _synthetic_check("stars", sizes, errors, x, y), target=(150.0, 150.0)
        )
        model = psf_at_target(
            _synthetic_check("file", sizes, errors, x, y), target=(150.0, 150.0)
        )

        for result in (stars, model):
            carried = result["scatter"]["tau2_carried"]

            assert abs(carried - closed) <= 2.0e-15 + 2.0e-12 * closed
            assert (carried == 0.0) is (closed == 0.0)
            assert result["scatter"]["tau_carried"] == math.sqrt(carried)
            assert "tau2_carried" not in result["systematic"]

        assert stars["systematic"]["tau_field2"] == stars["scatter"]["tau2_carried"]
        assert model["systematic"]["scatter2"] == model["scatter"]["tau2_carried"]

    assert 0 < zeros < 20


def test_the_carried_scatter_is_an_exact_80_per_cent_bound() -> None:
    """The share of the sets whose carried bound reaches the true scatter.

    4000 sets of the size modes of 16 stars with the errors of the tile's
    stars and a scatter of 1 per cent, through the size systematic of a PSF
    from a file. Independent answer: at the true ``tau**2`` the Q statistic
    follows chi-square with 15 degrees of freedom, so the bound, the
    ``tau**2`` at which ``Q`` equals its 20 per cent quantile, lies at or
    above the true one with probability 0.80 exactly, whatever the errors.
    Tolerance: three binomial standard errors of 4000 sets, 0.019, so the
    share lies in [0.78, 0.82]; here 0.7895.
    """
    rng = np.random.default_rng(5810)
    x, y = rng.uniform(0.0, 300.0, (2, len(ERRORS)))
    held = 0

    for _ in range(4000):
        sizes = rng.normal(0.0, np.sqrt(ERRORS**2 + 0.01**2))
        result = psf_at_target(
            _synthetic_check("file", sizes, ERRORS, x, y), target=(150.0, 150.0)
        )
        held += result["scatter"]["tau2_carried"] >= 0.01**2

    assert 0.78 <= held / 4000 <= 0.82, held


def test_the_size_systematic_covers_the_size_at_the_target() -> None:
    """The error of the size of the PSF at the target against the systematic.

    2000 synthetic sets each way, the size modes drawn directly. A PSF made
    from the stars: 16 stars uniform over 300 x 300 px with the errors of the
    tile's stars and a scatter of 1 per cent; the kernel the mean of the
    noisy stars with the weights ``1 / sigma_i**2``, at their weighted mean
    position; the target at (150, 150), one more draw of the scatter. A PSF
    from a file: 10 stars with the first 10 of those errors and a scatter of
    0.5 per cent; the size mode and its standard error those of the
    comparison, the inverse-variance mean and its jackknife; the model right
    on average, the target one more draw. Independent answer: the drawn sizes
    and the error ``e`` of the size of the kernel or of the model at the
    target, which a normal error within twice its standard deviation holds
    with probability 0.954. Tolerance: the share of the sets with ``|e| <= 2
    sigma_sys`` in [0.945, 0.985], 0.945 the nominal less two binomial
    standard errors of 2000 sets; here 0.9685 from the stars and 0.9710 from
    a file. The Paule-Mandel estimate in place of the bound falls below it in
    both ways, 0.9225 and 0.9175 here.
    """
    rng = np.random.default_rng(5820)
    shares = ERRORS**-2 / np.sum(ERRORS**-2)
    covered = {"stars": [0, 0], "file": [0, 0]}

    for _ in range(2000):
        positions = rng.uniform(0.0, 300.0, (len(ERRORS), 2))
        measured = rng.normal(0.0, 0.01, len(ERRORS)) + rng.normal(0.0, ERRORS)
        error = rng.normal(0.0, 0.01) - shares @ measured
        check = _synthetic_check(
            "stars",
            measured,
            ERRORS,
            positions[:, 0],
            positions[:, 1],
            kernel=tuple(shares @ positions),
        )
        result = psf_at_target(check, target=(150.0, 150.0))
        terms = result["systematic"]
        estimate = result["scatter"]["tau2"] + terms["plane2"] + terms["gradient2"]
        covered["stars"][0] += abs(error) <= 2.0 * terms["sigma"]
        covered["stars"][1] += abs(error) <= 2.0 * math.sqrt(estimate)

    errors = ERRORS[:10]

    for _ in range(2000):
        positions = rng.uniform(0.0, 300.0, (len(errors), 2))
        measured = rng.normal(0.0, 0.005, len(errors)) + rng.normal(0.0, errors)
        error = rng.normal(0.0, 0.005)
        size = checks._mode_summary(
            [
                {"size": float(value), "size_error": float(sigma)}
                for value, sigma in zip(measured, errors, strict=True)
            ],
            "size",
            0.01,
        )
        check = _synthetic_check(
            "file",
            measured,
            errors,
            positions[:, 0],
            positions[:, 1],
            size={"mean": size["mean"], "se": size["se"]},
        )
        result = psf_at_target(check, target=(150.0, 150.0))
        terms = result["systematic"]
        estimate = terms["mean2"] + terms["se2"] + result["scatter"]["tau2"]
        covered["file"][0] += abs(error) <= 2.0 * terms["sigma"]
        covered["file"][1] += abs(error) <= 2.0 * math.sqrt(estimate)

    for carried, estimated in covered.values():
        assert 0.945 <= carried / 2000 <= 0.985, covered
        assert estimated / 2000 < 0.945, covered


def test_the_gradient_term_keeps_the_weights_of_paule_mandel() -> None:
    """The gradient term at the edge of the field with ten stars.

    400 sets of 10 stars uniform over 300 x 300 px with errors uniform in
    [0.002, 0.01] and size modes ``1e-3 (x - 150)`` plus their noise, a
    gradient of 0.3 in ``ln s`` across the field; the target at (300, 150),
    the effective position of the kernel at the mean position of the stars.
    Independent answer: the scatter about the weighted mean takes in the
    gradient, so ``d / sigma_d`` cannot exceed ``sqrt(N - 1) = 3`` with the
    Paule-Mandel weights, but can exceed twice: the gradient term is carried;
    with the carried bound in the weights the ceiling would be
    ``sqrt(chi2_9(0.20)) = 2.32``. Tolerance: the term carried in at least
    95 per cent of the sets; here in 389 of the 400, against 326 with the
    bound in the weights. The variance of the plane at the target is that of
    the plane with the Paule-Mandel weights within 1e-12 relative.
    """
    rng = np.random.default_rng(5830)
    carried = 0

    for _ in range(400):
        positions = rng.uniform(0.0, 300.0, (10, 2))
        errors = rng.uniform(0.002, 0.01, 10)
        sizes = 1.0e-3 * (positions[:, 0] - 150.0) + rng.normal(0.0, errors)
        check = _synthetic_check(
            "stars",
            sizes,
            errors,
            positions[:, 0],
            positions[:, 1],
            kernel=tuple(positions.mean(axis=0)),
        )
        result = psf_at_target(check, target=(300.0, 150.0))
        tau2 = result["scatter"]["tau2"]
        plane = checks._plane(
            sizes, errors**2 + tau2, positions[:, 0] - 300.0, positions[:, 1] - 150.0
        )
        carried += result["systematic"]["gradient"]["carried"]

        assert result["scatter"]["tau2_carried"] >= tau2
        assert result["plane"]["variance"] == pytest.approx(
            plane["variance"], rel=1.0e-12
        )

    assert carried >= 380, carried


def test_the_jackknife_scales_the_spread_of_the_variants() -> None:
    """The jackknife of the mean of normal values, over the variants.

    Independent answer: for the mean, the leave-one-out jackknife equals the
    classical standard error ``s / sqrt(N)`` exactly, and the delete-d
    jackknife over 50 random halves has the expectation ``(1 - 1/M)
    sigma**2 / N``. Tolerance: 1e-12 relative for the first; 5 per cent on
    the mean of 2000 replications for the second, whose Monte Carlo error is
    0.5 per cent.
    """
    rng = np.random.default_rng(5300)

    for count in (10, 16):
        values = rng.normal(size=count)
        deleted = (values.sum() - values) / (count - 1)

        assert jackknife_sd(deleted, "leave_one_out", count) == pytest.approx(
            values.std(ddof=1) / math.sqrt(count), rel=1.0e-12
        )

    count, half = 24, 12
    estimates = []

    for _ in range(2000):
        values = rng.normal(size=count)
        means = [
            values[rng.choice(count, count - half, replace=False)].mean()
            for _ in range(50)
        ]
        estimates.append(jackknife_sd(means, "delete_d", count, d=half) ** 2)

    assert np.mean(estimates) == pytest.approx((1.0 - 1.0 / 50.0) / count, rel=0.05)

    for arguments in (
        ([1.0, 2.0], "leave_one_out", 3, None),
        ([1.0, 2.0], "delete_d", 3, None),
        ([1.0, 2.0], "delete_d", 3, 3),
        ([1.0, 2.0], "halves", 2, None),
        ([1.0, np.nan], "leave_one_out", 2, None),
    ):
        with pytest.raises(ValueError):
            jackknife_sd(*arguments)


def test_the_variants_of_each_way(exact) -> None:
    field = _field(exact["evaluator"], TILE, np.random.default_rng(2001))
    build = _build(field)
    variants = psf_variants(build)

    assert inspect.isgenerator(variants)

    labels = []

    for variant in variants:
        section = variant.record["variant"]
        labels.extend(section["left_out"])

        assert variant.route == "stars" and section["kind"] == "leave_one_out"
        assert section["coverage"]["vif_max"] > 0.0
        assert abs(variant.width / build.psf.width - 1.0) < 0.03
        assert not np.array_equal(variant.cube, build.psf.cube)
        assert variant.record["centring"]["variance"] is True

    assert labels == [int(label) for label in build.fit.labels]

    many = TILE + [500, 300, 200, 700, 150, 400, 250, 600, 350]
    large = _build(_field(exact["evaluator"], many, np.random.default_rng(5400)))

    with pytest.raises(ValueError, match="seed"):
        next(psf_variants(large))

    with pytest.raises(ValueError):
        next(psf_variants(large, seed=1, splits=20))

    first = [
        v.record["variant"]["left_out"]
        for _, v in zip(range(2), psf_variants(large, seed=7))
    ]
    again = [
        v.record["variant"]["left_out"]
        for _, v in zip(range(2), psf_variants(large, seed=7))
    ]
    other = next(psf_variants(large, seed=8)).record["variant"]["left_out"]

    assert first == again and first[0] != other
    assert all(len(left) == len(many) // 2 for left in first)

    image, labels, excluded, stars = field
    check = check_psf_against_stars(
        image,
        stars,
        psf=exact["model"],
        models=_models(exact["model"]),
        labels=labels,
        excluded=excluded,
        sky=RING,
        gain=GAIN,
        noise_correlation=None,
        settings=DECLARED,
    )
    se = check.modes["size"]["se"]
    dilated = list(psf_variants(exact["model"], check=check))

    assert len(dilated) == 2
    assert math.log(dilated[0].width / exact["model"].width) == pytest.approx(
        se, abs=1.0e-3 * se + 1.0e-5
    )
    assert math.log(dilated[1].width / exact["model"].width) == pytest.approx(
        -se, abs=1.0e-3 * se + 1.0e-5
    )
    assert dilated[0].record["variant"]["kind"] == "size_dilation"

    for source, changes, error in (
        (build, {"check": check}, ValueError),
        (exact["model"], {}, ValueError),
        ("a PSF", {}, TypeError),
    ):
        with pytest.raises(error):
            next(psf_variants(source, **changes))


def test_a_variant_that_fails_a_check_of_the_stage_is_kept_with_its_state(
    exact, monkeypatch
) -> None:
    """Variants whose width leaves the domain, or whose centring fails, or both.

    The kernels without one star of a PSF made from the stars of a field of
    the tile, with the upper edge of the domain moved to 2.6 px, below their
    widths of about 2.9 px; then with the tolerance of the centring at 1e-4 px
    and its multiple of the standard deviation at 0, so that every variant
    fails it; then with both. A variant is a perturbation of a PSF, not a
    PSF: it is yielded with the state of each check in its record and a
    warning for each, as its leverage and its inflation are recorded, where a
    PSF would stop. The dilations of a model from a file whose width leaves
    the domain likewise.
    """
    field = _field(exact["evaluator"], TILE, np.random.default_rng(2001))
    build = _build(field)
    image, labels, excluded, stars = field
    check = check_psf_against_stars(
        image,
        stars,
        psf=exact["model"],
        models=_models(exact["model"]),
        labels=labels,
        excluded=excluded,
        sky=RING,
        gain=GAIN,
        noise_correlation=None,
        settings=DECLARED,
    )

    with monkeypatch.context() as patch:
        patch.setattr(domain, "DOMAIN_HIGH", 2.6)
        variant = next(psf_variants(build))
        dilated = list(psf_variants(exact["model"], check=check))

    for item in (variant, *dilated):
        assert item.record["domain"]["state"] == "outside"
        assert item.record["variant"]["recorded_stop"] == {"domain": "outside"}
        assert any("domain of the variant is outside" in text for text in item.warnings)

    with monkeypatch.context() as patch:
        patch.setattr(checks, "CENTRING_TOLERANCE", 1.0e-4)
        patch.setattr(checks, "CENTRING_Z", 0.0)
        variant = next(psf_variants(build))

    assert variant.record["centring"]["state"] == "fail"
    assert variant.record["variant"]["recorded_stop"] == {"centring": "fail"}
    assert variant.record["domain"]["state"] == "inside"
    assert variant.width == variant.record["domain"]["width"]

    with monkeypatch.context() as patch:
        patch.setattr(domain, "DOMAIN_HIGH", 2.6)
        patch.setattr(checks, "CENTRING_TOLERANCE", 1.0e-4)
        patch.setattr(checks, "CENTRING_Z", 0.0)
        variant = next(psf_variants(build))

    assert variant.record["variant"]["recorded_stop"] == {
        "centring": "fail",
        "domain": "outside",
    }
    assert variant.record["domain"]["state"] == "outside"
    assert any("centring of the variant is fail" in text for text in variant.warnings)
    assert any("domain of the variant is outside" in text for text in variant.warnings)


def test_a_variant_whose_width_cannot_be_measured_stops_with_its_record(
    exact, monkeypatch
) -> None:
    """A variant whose half-maximum width cannot be measured is not a kernel.

    The kernels without one star of a PSF made from the stars of a field of
    the tile, with the measure of the half-maximum width replaced by one that
    stops, as it stops on a kernel whose peak has no maximum: the variant
    stops with the error of the stage and the record of the variant, whether
    its centring passed or failed.
    """
    field = _field(exact["evaluator"], TILE, np.random.default_rng(2001))
    build = _build(field)

    def unmeasurable(cube):
        raise PSFStageError(
            "The half-maximum width cannot be measured.",
            record={"brightest": {"x": 0.0, "y": 0.0, "value": 1.0}},
        )

    with monkeypatch.context() as patch:
        patch.setattr(domain, "half_maximum_width", unmeasurable)

        with pytest.raises(PSFStageError, match="cannot be measured") as stop:
            next(psf_variants(build))

    record = stop.value.record

    assert record["variant"]["kind"] == "leave_one_out"
    assert record["centring"]["state"] in ("pass", "inconclusive")
    assert "state" not in record["domain"]

    with monkeypatch.context() as patch:
        patch.setattr(checks, "CENTRING_TOLERANCE", 1.0e-4)
        patch.setattr(checks, "CENTRING_Z", 0.0)
        patch.setattr(checks, "half_maximum_width", unmeasurable)

        with pytest.raises(PSFStageError, match="cannot be measured") as stop:
            next(psf_variants(build))

    record = stop.value.record

    assert record["variant"]["kind"] == "leave_one_out"
    assert record["centring"]["state"] == "fail"
    assert "state" not in record["domain"]


def test_a_variant_whose_centring_cannot_be_measured_stops_with_its_record(
    exact, monkeypatch
) -> None:
    """A variant whose window centroid cannot be found at a phase is not a kernel.

    The kernels without one star of a PSF made from the stars of a field of
    the tile, with the window centroid replaced by one that stops at the
    fifth phase, as it stops on a kernel without a single centre there: the
    variant stops with the error of the stage and the record of the variant,
    whose centring holds the offsets measured before it stopped and no state.
    """
    field = _field(exact["evaluator"], TILE, np.random.default_rng(2001))
    build = _build(field)
    original = checks.window_centroid
    calls = []

    def stopping(*args, **kwargs):
        calls.append(None)

        if len(calls) == 5:
            raise ValueError("The window does not settle on a centre.")

        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(checks, "window_centroid", stopping)

        with pytest.raises(PSFStageError, match="cannot be found") as stop:
            next(psf_variants(build))

    record = stop.value.record

    assert record["variant"]["kind"] == "leave_one_out"
    assert "state" not in record["centring"]
    assert len(record["centring"]["offsets"]) == 4
    assert "domain" not in record


def test_an_outlier_in_the_annulus_leaves_the_wing_mode(exact) -> None:
    """A cosmic ray of 100 times the noise of the sky 15 px from a star.

    The brightest star of a field of the tile, of peak signal-to-noise ratio
    1069, compared with the right PSF as a model from a file, with and
    without the ray, which lies beyond the window of the star and of its
    fit, in the annulus of the wings. Independent answer: the same field
    without the ray. Tolerance: the pixel of the ray is left out of both
    shares of the wing, recorded with its excess light over the fitted flux,
    and the wing mode equals that of the field without the ray within five
    noise deviations of that pixel over the fitted flux, the change that
    leaving out one pixel of noise makes; with the ray in the annulus the
    wing would move by its 100 over the fitted flux, 0.007, beyond the
    tolerance of the mode.
    """
    field = _field(exact["evaluator"], TILE, np.random.default_rng(2005))
    image, labels, excluded, stars = field
    index = int(np.argmax(TILE))
    star = stars[index]
    ray = image.copy()
    ray[round(star["y"]), round(star["x"]) + 15] += 100.0
    route = {"psf": exact["model"], "models": _models(exact["model"])}

    clean = _compare(field, **route)
    struck = _compare((ray, labels, excluded, stars), **route)
    before = next(item for item in clean["stars"] if item["index"] == index)
    after = next(item for item in struck["stars"] if item["index"] == index)
    norm = before["flux"] * before["amplitude"]
    noise = math.sqrt(1.0 + 100.0 / GAIN)

    assert before["wing_detail"]["pruned_pixels"] == 0
    assert after["wing_detail"]["pruned_pixels"] == 1
    assert after["wing_detail"]["pruned_flux_share"] == pytest.approx(
        100.0 / norm, rel=0.1
    )
    assert after["amplitude"] == pytest.approx(before["amplitude"], rel=1.0e-12)
    assert abs(after["wing"] - before["wing"]) <= 5.0 * noise / norm
    assert 100.0 / norm > clean["settings"]["wing_tolerance"]


def test_the_witnesses_of_a_coadd() -> None:
    """The slope of the sizes on the brightness and the size map at the target.

    Size modes that grow by 0.006 per e-fold of the peak signal-to-noise ratio
    give that slope within its error and a warning beyond two standard errors;
    a map of the size of the PSF gives its ratio at the target to the mean of
    the stars and the change of ``ln s`` that its slope of 0.66 predicts; for
    a PSF made from the stars it stands beside the change of the plane from
    the effective position of the kernel to the target, for a PSF from a file
    beside the value of the plane at the target, which both record.
    """
    rng = np.random.default_rng(5500)
    peaks = np.array(TILE, dtype=float)
    errors = np.full(len(TILE), 0.001)
    sizes = 0.006 * np.log(peaks / 100.0) + rng.normal(0.0, 0.001, len(TILE))
    x, y = rng.uniform(0.0, 300.0, (2, len(TILE)))
    psf_sizes = rng.uniform(1.05, 1.10, len(TILE))
    check = _synthetic_check(
        "stars", sizes, errors, x, y, peaks=list(peaks), psf_sizes=list(psf_sizes)
    )

    result = psf_at_target(check, target=(150.0, 150.0), target_psf_size=1.08)
    brightness = result["witnesses"]["brightness"]
    size_map = result["witnesses"]["psf_size"]

    assert brightness["slope"] == pytest.approx(0.006, abs=3.0 * brightness["se"])
    assert brightness["significance"] > 2.0
    assert any("brightness" in warning for warning in result["warnings"])
    assert size_map["ratio"] == pytest.approx(1.08 / psf_sizes.mean())
    assert size_map["predicted_size"] == pytest.approx(
        0.66 * math.log(1.08 / psf_sizes.mean())
    )
    assert size_map["plane_change"] == result["systematic"]["gradient"]["value"]
    assert size_map["plane_at_target"] == result["plane"]["value"]

    model = psf_at_target(
        _synthetic_check("file", sizes, errors, x, y, psf_sizes=list(psf_sizes)),
        target=(150.0, 150.0),
        target_psf_size=1.08,
    )

    assert model["witnesses"]["psf_size"]["plane_change"] is None
    assert model["witnesses"]["psf_size"]["plane_at_target"] == model["plane"]["value"]
