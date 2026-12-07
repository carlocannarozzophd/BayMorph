"""The PSF of an image from a model of its PSF in a FITS file.

The tests write synthetic PSF files made of exact Fourier samples of known
transfer functions (the ``psf_reference`` fixture of ``tests/conftest.py``),
run :func:`~baymorph.preparation.psf.from_file.psf_from_file` and compare the
cube with the exact effective PSF at every sub-pixel phase. They check:

- optical and effective files sampled two to eleven times per pixel, of
  point samples and of integrals, against the exact cube, and the band-limit
  guard, which refuses the files whose conversion would miss it;
- files sampled once per pixel: the error within the bound set by their
  amplitude on the Nyquist boundary and by the blend of the core into the
  cubic-spline wings, without a warning below the smallest amplitude of its
  calibration, the stops and declarations beyond the calibration of that
  bound, and the stops on the negative values of the conversion;
- the re-centring on the window centroid, an asymmetric PSF, the
  orientation, the refusals of files and declarations, and the warning on
  the light beyond the support; every product passes the centring of its
  phases;
- the wings from the profile of the stars, with the flux that setting the
  negative rings of it to zero adds and the warning when it exceeds 1e-3, the
  identity, and the reading of the resampling of an image from its opening,
  whose reading ``"unknown"`` the route refuses until the caller declares the
  resampling;
- the reach of a file padded with zeros, which moves the band of the ratio of
  the stars to the file and the blend into their profile, and without which
  such a file stops; a far wing from a table of encircled energy beyond the
  reach of the stars, against the closed form of the encircled energy of a
  Gaussian core with a Moffat wing on a support of 257 px, its record, its
  warnings, its alternative table and its refusals; and the flux convention
  of every product.

The files sample the same periodic PSF as the exact cubes, whose period is
256 pixels for the supports used here: a shorter period folds a different
share of the far wings into the file, which the normalisation over the
support turns into errors of up to 3e-5 of the peak. The round-off negative
values of the references, about 1e-17 of the peak where a profile vanishes,
are set to zero, as the stage asks of any file.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr

import baymorph.preparation.opening as opening
import baymorph.preparation.psf.domain as domain
import baymorph.preparation.psf.from_file as from_file
from baymorph.pipeline.empirical_psf_builder import BuilderSettings, window_centroid
from baymorph.preparation.identity import array_sha256
from baymorph.preparation.opening import open_image
from baymorph.preparation.psf.builder import StarsBuildSettings, star_profile
from baymorph.preparation.psf.from_file import (
    CLIPPED_LIMIT,
    FAR_WING_BLEND,
    FAR_WING_MISMATCH_LIMIT,
    FAR_WING_RING,
    GUARD_LIMIT,
    MISSING_LIGHT_LIMIT,
    NYQUIST_BOUND_FACTOR,
    NYQUIST_CALIBRATED_MINIMUM,
    NYQUIST_CENTRE_LIMIT,
    NYQUIST_LIMIT,
    NYQUIST_SPLINE_FLOOR,
    RECENTRING_LIMIT,
    RECENTRING_TOLERANCE,
    PSFFile,
    image_resampling,
    psf_from_file,
    rule,
    wings_from_stars,
    wings_rule,
)
from baymorph.preparation.psf.product import (
    PSF_STAGE,
    PSFStageError,
    StarProfile,
    as_empirical_psf,
    checks_rule,
    psf_from_product,
)
from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR

SUPPORT = 41
"""Side of the kernels of most tests, in pixels."""

SCALE = 0.1
"""Pixel scale of the images of these tests, arcsec per pixel."""

FILE_PERIOD = 256
"""Period, in image pixels, of the Fourier samples of the files with wings:
the period of the exact effective cubes of the supports used here."""

PHASES = (np.arange(SUBPIXEL_FACTOR) - SUBPIXEL_FACTOR // 2) / SUBPIXEL_FACTOR
"""The sub-pixel phases of the cube along each axis."""


@pytest.fixture(autouse=True)
def _fresh_headers():
    """Start and end every test without headers kept for reuse."""
    opening.forget_kept_headers()
    yield
    opening.forget_kept_headers()


@pytest.fixture(scope="module")
def truths(psf_reference):
    """Return the exact effective cubes, each computed once per module.

    ``truths(key, transfer, support)`` is
    ``psf_reference.effective_cube(transfer, support=support)``, kept under
    ``key``.
    """
    kept: dict = {}

    def truth(key, transfer, support=SUPPORT):
        if (key, support) not in kept:
            kept[(key, support)] = psf_reference.effective_cube(
                transfer, support=support
            )

        return kept[(key, support)]

    return truth


# --- Helpers ---------------------------------------------------------------------


def _fine_pixel(transfer, n):
    """Return ``transfer`` times the transfer function of a fine pixel."""

    def product(u, v):
        return transfer(u, v) * np.sinc(u / n) * np.sinc(v / n)

    return product


def _mixture(parts):
    """Return the transfer function of a weighted sum of profiles."""

    def total(u, v):
        return sum(weight * transfer(u, v) for weight, transfer in parts)

    return total


def _file(psf_reference, transfer, n, radius, *, integral=False, period=FILE_PERIOD):
    """Return the samples of a file, ``n`` per pixel, out to ``radius`` pixels.

    The PSF is centred on the middle sample of an odd side. The samples of
    ``fourier_samples`` are the function times the area of a sample, so they
    sum to the flux inside the footprint, the normalisation ``"total"``.
    """
    side = 2 * math.ceil(radius * n) + 1

    if integral:
        transfer = _fine_pixel(transfer, n)

    values = psf_reference.samples(
        transfer,
        step=1.0 / n,
        size=side,
        shifts=[(0.0, 0.0)],
        aliases=1 if n <= 2 else 0,
        period=period * n,
    )[0]

    return np.clip(values, 0.0, None)


def _write(folder: Path, values, name: str = "psf.fits", **cards) -> Path:
    """Write ``values`` as the primary image of a FITS file."""
    header = fits.Header()

    for keyword, value in cards.items():
        header[keyword] = value

    path = folder / name
    fits.PrimaryHDU(np.asarray(values, dtype=np.float64), header=header).writeto(path)

    return path


def _declare(path: Path, n: int, **changes) -> PSFFile:
    """Return the declarations of an optical file of point samples."""
    declarations = {
        "path": path,
        "hdu": 0,
        "pixel_response": "none",
        "sampling": "point",
        "oversampling": n,
        "normalisation": "total",
        "centre": None,
        "rotation": 0,
        "flip": False,
        "provenance": {"model": "synthetic", "maker": "the tests"},
        "position": (100.0, 100.0),
        "wings": "file",
        "pixel_scale": SCALE / max(n, 1),
        "pixel_scale_source": "synthetic file",
    }
    declarations.update(changes)

    return PSFFile(**declarations)


def _run(declarations: PSFFile, folder: Path, **changes):
    """Run the route on ``declarations`` with the defaults of these tests.

    Every product the route makes passes the centring of its phases, which a
    kernel from a file, without a variance, passes only within 0.05 px at
    every phase: so every file of these tests, the exact cases included,
    passes it.
    """
    arguments = {
        "project_root": folder,
        "image_pixel_scale": SCALE,
        "resampling": "native",
        "support": SUPPORT,
    }
    arguments.update(changes)
    psf = psf_from_file(declarations, **arguments)

    assert psf.record["centring"]["state"] == "pass"
    assert psf.record["centring"]["largest_offset"] <= 0.05

    return psf


def _error(cube, exact) -> float:
    """Return the largest difference of two cubes, over the exact peak."""
    return float(np.abs(cube - exact).max() / exact[5, 5].max())


def _exact_samples(psf_reference, transfer, support, shifts):
    """Return the exact effective PSF at given phases, normalised."""
    period = max(FILE_PERIOD, 2 ** math.ceil(math.log2(2 * support)))
    samples = psf_reference.samples(
        psf_reference.with_pixel(transfer),
        step=1.0,
        size=support,
        shifts=shifts,
        period=period,
    )

    return samples / samples.sum(axis=(-2, -1), keepdims=True)


# --- Files sampled two or more times per pixel -------------------------------------


OPTICAL_CASES = (
    ("Gaussian 2.5", lambda r: r.gaussian(2.5), 6.5, (2, 3, 4, 5, 10), 64),
    ("Moffat 2.34", lambda r: r.moffat(2.34), 33.0, (3, 4, 5), FILE_PERIOD),
    ("Kolmogorov 2.5", lambda r: r.kolmogorov(2.5), 42.0, (2, 3), FILE_PERIOD),
    ("Airy 1.0", lambda r: r.airy(1.0), 60.0, (3,), FILE_PERIOD),
    ("Airy 1.2", lambda r: r.airy(1.2), 80.0, (4,), FILE_PERIOD),
)
"""Optical files: name, transfer function, radius of the file in pixels, the
oversamplings, and the period of the samples in pixels. Each file reaches
where its PSF is below about 1e-6 of the peak, so its cut stays below the
band-limit guard; a Gaussian has no wings, so a short period serves."""


def test_optical_files_convert_to_the_exact_cube(
    tmp_path, psf_reference, truths
) -> None:
    """Optical files of point samples and of integrals, n from 2 to 10.

    Independent answer: the exact effective PSF of the same transfer function
    at every phase, by Poisson summation of the transfer function times the
    transfer function of the pixel. Tolerance: 1e-5 of the peak, the target
    of the band-limit guard, which every file here passes.
    """
    largest_guard = 0.0

    for name, make, radius, oversamplings, period in OPTICAL_CASES:
        transfer = make(psf_reference)
        exact = truths(name, transfer)

        for n in oversamplings:
            for sampling in ("point", "integral"):
                values = _file(
                    psf_reference,
                    transfer,
                    n,
                    radius,
                    integral=sampling == "integral",
                    period=period,
                )
                path = _write(tmp_path, values, f"{name}_{n}_{sampling}.fits")
                psf = _run(
                    _declare(path, n, sampling=sampling, accept_outside_domain=True),
                    tmp_path,
                )
                gate = psf.record["gate"]
                error = _error(psf.cube, exact)

                assert gate["error_bound"] <= GUARD_LIMIT, (name, n, sampling)
                assert error <= GUARD_LIMIT, (name, n, sampling, error)
                largest_guard = max(largest_guard, gate["guard"])

    assert 0.0 < largest_guard <= GUARD_LIMIT / 1.2


def _independent_zero_phase(values, n, support):
    """Return the zero phase of an optical file of point samples, converted
    independently: one discrete Fourier transform of the file zero-padded to
    four times its side, times the transfer function of the pixel, sampled at
    the integer offsets and normalised."""
    side = values.shape[0]
    period = 4 * side + 1
    padded = np.zeros((period, period))
    centre, half = period // 2, side // 2
    inner = slice(centre - half, centre + half + 1)
    padded[inner, inner] = values
    nu = n * np.fft.fftfreq(period)
    spectrum = np.fft.fft2(np.fft.ifftshift(padded))
    spectrum *= np.sinc(nu)[None, :] * np.sinc(nu)[:, None]
    image = np.real(np.fft.fftshift(np.fft.ifft2(spectrum)))
    index = centre + n * (np.arange(support) - support // 2)
    kernel = image[np.ix_(index, index)]

    return kernel / kernel.sum()


@pytest.mark.parametrize(
    ("width", "n"), [(2.34, 2), (1.5, 2)], ids=["Moffat 2.34", "Moffat 1.5"]
)
def test_the_guard_refuses_files_too_coarse_for_their_psf(
    tmp_path, psf_reference, truths, width, n
) -> None:
    """Optical Moffat profiles of 2.34 and 1.5 px sampled twice per pixel.

    They hold light beyond 0.9 of the Nyquist frequency of the file, and the
    guard refuses them. Independent answer: their conversion by one discrete
    Fourier transform on a grid four times their side misses the exact zero
    phase by more than the 1e-5 of the peak that the guard protects (by
    about 1.0e-5 and 1.0e-3 of the peak).
    """
    transfer = psf_reference.moffat(width)
    values = _file(psf_reference, transfer, n, 30.0)
    path = _write(tmp_path, values)
    exact = truths(f"Moffat {width}", transfer)

    with pytest.raises(PSFStageError, match="above the guard") as stop:
        _run(_declare(path, n, accept_outside_domain=True), tmp_path)

    gate = stop.value.record["gate"]
    zero = _independent_zero_phase(values, n, SUPPORT)

    assert gate["error_bound"] > GUARD_LIMIT
    assert gate["error_bound"] == pytest.approx(1.2 * gate["guard"])
    assert "recentring" in stop.value.record
    assert np.abs(zero - exact[5, 5]).max() > GUARD_LIMIT * exact[5, 5].max()


def test_a_finer_file_of_the_same_psf_passes_the_guard(
    tmp_path, psf_reference, truths
) -> None:
    """The optical Moffat profile of 1.5 px sampled four times per pixel.

    Independent answer: the exact effective cube of the same profile.
    Tolerance: 1e-5 of the peak. The same profile sampled twice per pixel is
    refused by the guard.
    """
    transfer = psf_reference.moffat(1.5)
    values = _file(psf_reference, transfer, 4, 34.0)
    path = _write(tmp_path, values)

    psf = _run(_declare(path, 4, accept_outside_domain=True), tmp_path)

    assert psf.record["gate"]["error_bound"] <= GUARD_LIMIT
    assert _error(psf.cube, truths("Moffat 1.5", transfer)) <= GUARD_LIMIT


EFFECTIVE_CASES = (
    ("Gaussian 2.5", lambda r: r.gaussian(2.5), 7.6, (2, 3, 4, 5, 11), 32),
    ("Moffat 2.8", lambda r: r.moffat(2.8), 36.0, (2, 3), FILE_PERIOD),
)
"""Effective files: name, transfer function before the pixel, radius of the
file in pixels, the oversamplings, and the period of the samples in pixels.
The Gaussian file reaches where its PSF is below 1e-10 of the peak, so that
it is band-limited and its cut negligible."""


def test_effective_files_convert_to_the_exact_cube(
    tmp_path, psf_reference, truths
) -> None:
    """Effective files of point samples and of integrals, n from 2 to 11.

    Independent answer: the exact effective PSF at every phase. Tolerance:
    1e-9 of the peak from four samples per pixel on, where the Gaussian file
    is band-limited to the rounding, so the shift is exact; 1e-5, the target
    of the guard, at two and three samples per pixel. The self-check of the
    files of point samples, the conversion without a shift against their
    samples at the integer offsets, agrees within 1e-10 of the peak.
    """
    for name, make, radius, oversamplings, period in EFFECTIVE_CASES:
        transfer = make(psf_reference)
        exact = truths(name, transfer)
        effective = psf_reference.with_pixel(transfer)

        for n in oversamplings:
            for sampling in ("point", "integral"):
                values = _file(
                    psf_reference,
                    effective,
                    n,
                    radius,
                    integral=sampling == "integral",
                    period=period,
                )
                path = _write(tmp_path, values, f"{name}_{n}_{sampling}.fits")
                psf = _run(
                    _declare(path, n, pixel_response="box", sampling=sampling),
                    tmp_path,
                )
                tolerance = 1e-9 if n >= 4 and name.startswith("Gaussian") else 1e-5

                assert _error(psf.cube, exact) <= tolerance, (name, n, sampling)

                if sampling == "point":
                    check = psf.record["self_check"]

                    assert check["largest_difference"] <= check["tolerance"] == 1e-10
                else:
                    assert psf.record["self_check"] is None


def test_an_effective_moffat_file_too_coarse_is_refused(
    tmp_path, psf_reference
) -> None:
    # The effective Moffat profile of 2.34 px sampled twice per pixel has
    # G = 1.06e-5, so e_F = 1.3e-5 lies above the target.
    effective = psf_reference.with_pixel(psf_reference.moffat(2.34))
    values = _file(psf_reference, effective, 2, 36.0)
    path = _write(tmp_path, values)

    with pytest.raises(PSFStageError, match="above the guard"):
        _run(_declare(path, 2, pixel_response="box"), tmp_path)


@pytest.mark.parametrize("n", [2, 3])
def test_an_integral_file_declared_point_misses_by_a_fine_pixel(
    tmp_path, psf_reference, truths, n
) -> None:
    """An effective file of integrals over fine pixels, declared point samples.

    Read as point samples, the file of integrals gives the effective PSF
    convolved once more with a fine pixel. Independent answer: the exact
    cube of that convolved PSF, which the cube matches within 1e-5 of the
    peak, and its distance from the exact cube of the PSF, about 2.0e-2 of
    the peak at two samples per pixel and 9.1e-3 at three for the Moffat
    profile of 2.34 px, whose half-maximum width is 2.50 px; the cube misses
    the exact one by that distance within 1e-5. Declared rightly, the file at
    three samples per pixel matches the exact cube within 1e-5.
    """
    transfer = psf_reference.moffat(2.34)
    effective = psf_reference.with_pixel(transfer)
    values = _file(psf_reference, effective, n, 36.0, integral=True)
    path = _write(tmp_path, values)
    exact = truths("Moffat 2.34", transfer)
    blurred = truths(f"Moffat 2.34 and a fine pixel of 1/{n}", _fine_pixel(transfer, n))
    distance = _error(blurred, exact)

    misread = _run(
        _declare(path, n, pixel_response="box", accept_outside_domain=True), tmp_path
    )

    assert distance == pytest.approx({2: 2.0e-2, 3: 9.1e-3}[n], rel=0.02)
    assert _error(misread.cube, blurred) <= 1e-5
    assert _error(misread.cube, exact) == pytest.approx(distance, abs=1e-5)

    if n == 3:
        right = _run(
            _declare(path, n, pixel_response="box", sampling="integral"), tmp_path
        )

        assert _error(right.cube, exact) <= 1e-5


def test_a_file_cut_where_it_holds_light_fails_the_guard(
    tmp_path, psf_reference
) -> None:
    # A Moffat file of 2.34 px truncated at +-5 px, four samples per pixel:
    # its edge holds 6e-3 of its peak, the cut rings and the guard refuses
    # it, naming the edge.
    values = _file(psf_reference, psf_reference.moffat(2.34), 4, 5.0)
    path = _write(tmp_path, values)

    with pytest.raises(PSFStageError, match="Its edge holds") as stop:
        _run(_declare(path, 4), tmp_path)

    gate = stop.value.record["gate"]
    edge = np.concatenate([values[0], values[-1], values[:, 0], values[:, -1]])

    assert gate["edge_level"] == pytest.approx(edge.max() / values.max())
    assert gate["edge_level"] > 1e-3
    assert gate["error_bound"] > 100 * GUARD_LIMIT
    assert "extend it where its values are not yet negligible" in str(stop.value)


def test_a_full_size_conversion(tmp_path, psf_reference) -> None:
    """The default support of 129 px from an optical Moffat file at n = 4.

    Independent answer: the exact effective PSF of the profile at three
    phases, the zero phase and two corners, by Poisson summation. Tolerance:
    1e-5 of the peak.
    """
    transfer = psf_reference.moffat(2.34)
    values = _file(psf_reference, transfer, 4, 70.0, period=512)
    path = _write(tmp_path, values)

    psf = _run(_declare(path, 4), tmp_path, support=129)

    phases = [(5, 5), (0, 10), (8, 1)]
    exact = _exact_samples(
        psf_reference,
        transfer,
        129,
        [(PHASES[i], PHASES[j]) for j, i in phases],
    )

    assert psf.cube.shape == (11, 11, 129, 129)

    for (j, i), reference in zip(phases, exact):
        assert np.abs(psf.cube[j, i] - reference).max() <= 1e-5 * exact[0].max()


# --- Files sampled once per pixel ----------------------------------------------------


NATIVE_SHAPES = (
    ("Moffat 2.34", lambda r: r.moffat(2.34)),
    ("Moffat 2.8", lambda r: r.moffat(2.8)),
    ("Gaussian 2.2", lambda r: r.gaussian(2.2)),
    ("Gaussian 3.5", lambda r: r.gaussian(3.5)),
    ("Kolmogorov 2.5", lambda r: r.kolmogorov(2.5)),
    (
        "double Gaussian",
        lambda r: _mixture([(0.9, r.gaussian(2.3)), (0.1, r.gaussian(5.5))]),
    ),
)
"""The shapes of the files sampled once per pixel: name and transfer
function before the pixel."""

NATIVE_PEAKS = ((0.0, 0.0), (0.25, 0.25), (-0.20, 0.12))
"""Offsets, in pixels, of the peak of each file from its middle sample."""

SMOOTH_WINGS = ("Moffat 2.34", "Moffat 2.8", "Kolmogorov 2.5")
"""The shapes whose wings stay above the ringing of a cubic spline beyond
8 px. Next to the narrow cores of the Gaussian shapes the cubic spline rings
along the axes where the profile vanishes, by up to 1.1e-6 of the peak for
the Gaussian of 2.2 px, 6e-10 for that of 3.5 px and 2e-10 for the double
Gaussian; the record keeps those values and the clipping removes them."""


def _native_file(psf_reference, transfer, peak, side=SUPPORT):
    """Return an effective file sampled once per pixel, its PSF at ``peak``."""
    moved = psf_reference.moved(psf_reference.with_pixel(transfer), *peak)
    values = psf_reference.samples(
        moved, step=1.0, size=side, shifts=[(0.0, 0.0)], aliases=1, period=FILE_PERIOD
    )[0]

    return np.clip(values, 0.0, None)


def test_native_files_stay_within_the_bound_of_their_spectrum(
    tmp_path, psf_reference, truths
) -> None:
    """Files sampled once per pixel: six shapes, each with three peak offsets.

    The shapes are the Moffat profiles of index 2.5 of 2.34 and 2.8 px, the
    Gaussians of 2.2 and 3.5 px, the Kolmogorov profile of 2.5 px and the
    double Gaussian 0.9 x 2.3 px + 0.1 x 5.5 px, each with its peak on a
    sample, at (0.25, 0.25) and at (-0.20, 0.12) px, and the centre declared
    at the peak. Independent answer: the exact effective cube of each shape.
    Tolerance: the bound B = 2.5 Q + 6e-5 of the peak that the record
    carries, its two terms recorded, Q the amplitude of the file on the
    Nyquist boundary over its sum and 6e-5 the term of the blend of the core
    into the cubic-spline wings, which does not fall with Q. Every case whose
    bound exceeds 2e-3 declares the limit, which the record keeps. Before the
    clipping, no value beyond 8 px is negative for the profiles with smooth
    wings; next to the narrow Gaussian cores the cubic spline rings by about
    1e-6 of the peak, which the clipping removes and the record keeps, and
    which must stay above -1e-5 of the peak.
    """
    for name, make in NATIVE_SHAPES:
        transfer = make(psf_reference)
        exact = truths(name, transfer)

        for peak in NATIVE_PEAKS:
            values = _native_file(psf_reference, transfer, peak)
            path = _write(tmp_path, values, f"{name}_{peak}.fits")
            # The Gaussian of 3.5 px runs without the declaration at every peak,
            # and at (0.25, 0.25) on the limit of the calibrated offset: the
            # re-centring leaves this symmetric PSF, declared at its peak,
            # exactly 0.25 px from a sample, and only a larger offset stops.
            declarations = _declare(
                path,
                1,
                pixel_response="box",
                centre=(20.0 + peak[0], 20.0 + peak[1]),
                accept_conversion_limit=name != "Gaussian 3.5",
                accept_outside_domain=True,
            )

            psf = _run(declarations, tmp_path)

            gate = psf.record["gate"]
            error = _error(psf.cube, exact)
            spectrum = 2.5 * gate["amplitude"]

            assert gate["bound_spectrum"] == pytest.approx(spectrum)
            assert gate["bound_floor"] == 6e-5
            assert gate["bound"] == pytest.approx(spectrum + 6e-5)
            assert error <= spectrum + 6e-5, (name, peak, error / gate["amplitude"])

            lowest = psf.record["negatives"]["lowest_beyond_wing_blend"]
            # Beyond 8 px, before the clipping: none for smooth wings; next to the
            # narrow Gaussian cores the cubic spline rings by about 1e-6 of the
            # peak. The bound catches a blend measured from the integer centre of
            # the file (-1.3e-4 for the Gaussian of 2.2 px) and a shift without
            # the spline wings (about -1e-3).
            assert lowest >= (0.0 if name in SMOOTH_WINGS else -1e-5), (name, peak)

            reasons = [item["reason"] for item in psf.record["limitations"]]

            if gate["bound"] > NYQUIST_LIMIT:
                assert "error bound of a file sampled once per pixel" in reasons
            else:
                assert reasons == []
                assert psf.warnings == ()


def test_a_native_file_beyond_its_bound_stops_unless_declared(
    tmp_path, psf_reference
) -> None:
    # The Moffat profile of 2.34 px sampled once per pixel has Q = 1.4e-2, so
    # its bound B = 3.6e-2 exceeds 2e-3: the stage stops with the gate in its
    # record, and the declaration accepts the bound as a limitation.
    values = _native_file(psf_reference, psf_reference.moffat(2.34), (0.0, 0.0))
    path = _write(tmp_path, values)
    declarations = _declare(path, 1, pixel_response="box", accept_outside_domain=True)

    with pytest.raises(PSFStageError, match="accept_conversion_limit") as stop:
        _run(declarations, tmp_path)

    gate = stop.value.record["gate"]

    assert gate["bound"] > NYQUIST_LIMIT
    assert gate["amplitude"] == pytest.approx(1.44e-2, rel=0.02)

    accepted = _run(
        _declare(
            path,
            1,
            pixel_response="box",
            accept_conversion_limit=True,
            accept_outside_domain=True,
        ),
        tmp_path,
    )
    limitation = accepted.record["limitations"][0]

    assert limitation["declaration"] == "accept_conversion_limit"
    assert limitation["bound"] == pytest.approx(gate["bound"])
    assert any(
        "accept_conversion_limit was declared" in text for text in accepted.warnings
    )


def test_a_native_file_centred_between_samples_stops_unless_declared(
    tmp_path, psf_reference
) -> None:
    # The Gaussian of 3.5 px sampled once per pixel with its centre 0.4 px
    # from a sample: its bound is small, but the bound was calibrated only
    # within 0.25 px of a sample on each axis.
    transfer = psf_reference.gaussian(3.5)
    values = _native_file(psf_reference, transfer, (0.4, 0.0))
    path = _write(tmp_path, values)

    with pytest.raises(PSFStageError, match="from the nearest sample") as stop:
        _run(_declare(path, 1, pixel_response="box", centre=(20.4, 20.0)), tmp_path)

    gate = stop.value.record["gate"]

    assert gate["bound"] < NYQUIST_LIMIT
    assert gate["centre_from_sample"][0] == pytest.approx(0.4, abs=1e-3)

    accepted = _run(
        _declare(
            path,
            1,
            pixel_response="box",
            centre=(20.4, 20.0),
            accept_conversion_limit=True,
        ),
        tmp_path,
    )
    (limitation,) = accepted.record["limitations"]

    assert limitation["limit"] == NYQUIST_CENTRE_LIMIT
    assert limitation["note"] == "the bound B does not hold there"
    assert len(accepted.warnings) == 1


def test_native_files_below_the_calibration_stay_within_the_bound_without_a_warning(
    tmp_path, psf_reference, truths
) -> None:
    """Gaussians of 4.0 and 3.545 px sampled once per pixel, whose amplitude
    on the Nyquist boundary lies below the calibration of the term 2.5 Q.

    The Gaussian of 4.0 px has its peak on the middle sample of a file of
    65 x 65 samples, with a support of 65 px, and its width, 4.06 px, lies
    outside the domain, declared. The Gaussian of 3.545 px has its peak at
    (0.25, 0.25) px from the middle sample of a file of 41 x 41 samples, with
    a support of 41 px, and its width, 3.61 px, lies inside the domain. The
    centre is declared at the peak. Their amplitudes, about 8e-7 and 1.3e-5
    of their sums, lie below 1.55e-5, the smallest of the cases on which the
    term 2.5 Q was calibrated, and the bound B = 2.5 Q + 6e-5 holds there:
    neither file gains a warning or a limitation from its bound, and the only
    warning is the declared domain of the first. Independent answer: the
    exact effective cube of each. Tolerance: the bound B = 2.5 Q + 6e-5 of
    the peak that the record carries; the errors are about 9.3e-6 and 5.5e-6
    of the peak.
    """
    cases = (
        ("Gaussian 4.0", 4.0, (0.0, 0.0), 65, True),
        ("Gaussian 3.545", 3.545, (0.25, 0.25), 41, False),
    )

    for name, width, peak, side, outside in cases:
        transfer = psf_reference.gaussian(width)
        values = _native_file(psf_reference, transfer, peak, side=side)
        path = _write(tmp_path, values, f"{name}.fits")
        middle = side // 2
        declarations = _declare(
            path,
            1,
            pixel_response="box",
            centre=(middle + peak[0], middle + peak[1]),
            accept_outside_domain=outside,
        )

        psf = _run(declarations, tmp_path, support=side)

        gate = psf.record["gate"]
        error = _error(psf.cube, truths(name, transfer, support=side))
        bound = 2.5 * gate["amplitude"] + 6e-5

        assert gate["amplitude"] < NYQUIST_CALIBRATED_MINIMUM == 1.55e-5, name
        assert gate["calibrated_minimum"] == NYQUIST_CALIBRATED_MINIMUM
        assert "at least 1.55e-5" in gate["calibration"]
        assert gate["bound"] == pytest.approx(bound)
        assert error <= bound, (name, error)
        assert psf.record["limitations"] == []

        if outside:
            (warning,) = psf.warnings

            assert psf.record["domain"]["state"] == "outside_declared"
            assert "outside the domain" in warning
        else:
            assert psf.record["domain"]["state"] == "inside"
            assert psf.warnings == ()


def test_the_floor_of_the_native_bound_holds_the_error_of_the_blend(
    tmp_path, psf_reference, truths
) -> None:
    """A Gaussian of 5.4 px sampled once per pixel, its peak a quarter of a
    sample off the middle sample of the file on both axes.

    The file has 65 x 65 samples, the centre is declared at the peak, the
    support is 65 px, and the width of the PSF, 5.44 px, lies outside the
    domain, declared. Its amplitude on the Nyquist boundary, about 5e-12 of
    its sum, makes the term 2.5 Q about 1e-11 of the peak, while the blend of
    the core into the cubic-spline wings changes the flux of each phase,
    which its normalisation carries to the peak. Independent answer: the
    exact effective cube of the profile at every phase. Tolerance: the bound
    B = 2.5 Q + 6e-5 of the peak that the record carries, its two terms
    recorded; the error, about 3.25e-5 of the peak, must also exceed 2.5 Q,
    so that the floor is what holds it. The threshold of the negative values
    is then the bound.
    """
    transfer = psf_reference.gaussian(5.4)
    values = _native_file(psf_reference, transfer, (0.25, 0.25), side=65)
    path = _write(tmp_path, values)
    declarations = _declare(
        path,
        1,
        pixel_response="box",
        centre=(32.25, 32.25),
        accept_outside_domain=True,
    )

    psf = _run(declarations, tmp_path, support=65)

    gate = psf.record["gate"]
    error = _error(psf.cube, truths("Gaussian 5.4", transfer, support=65))
    spectrum = 2.5 * gate["amplitude"]

    assert gate["bound_spectrum"] == pytest.approx(spectrum)
    assert gate["bound_floor"] == 6e-5
    assert gate["bound"] == pytest.approx(spectrum + 6e-5)
    assert spectrum < error <= spectrum + 6e-5
    assert psf.record["negatives"]["threshold"] == gate["bound"]
    assert psf.record["limitations"] == []
    assert psf.record["domain"]["state"] == "outside_declared"


def _gaussian_native_file(psf_reference, folder: Path) -> Path:
    """Write a Gaussian of 3.0 px sampled once per pixel, 41 x 41 samples.

    It converts without a declaration: its bound is B = 1.12e-3, its most
    negative value -1.16e-5 of the peak, and the clipping removes 9.3e-6 of
    the flux of a phase.
    """
    values = _native_file(psf_reference, psf_reference.gaussian(3.0), (0.0, 0.0))

    return _write(folder, values, "gaussian_3.0.fits")


def test_negative_values_deeper_than_the_error_bound_stop(
    tmp_path, psf_reference, monkeypatch
) -> None:
    # With the factor of the bound lowered to 1e-6 and its term of the blend
    # set to zero, the bound falls to 4e-10 of the peak and the threshold to
    # the floor of 1e-6, which the negative values of the conversion cross.
    path = _gaussian_native_file(psf_reference, tmp_path)
    monkeypatch.setattr(from_file, "NYQUIST_BOUND_FACTOR", 1e-6)
    monkeypatch.setattr(from_file, "NYQUIST_SPLINE_FLOOR", 0.0)

    with pytest.raises(PSFStageError, match="not errors of the conversion") as stop:
        _run(_declare(path, 1, pixel_response="box"), tmp_path)

    negatives = stop.value.record["negatives"]

    assert negatives["threshold"] == 1e-6
    assert negatives["most_negative"] < -1e-6
    assert "the larger of 1e-06 and the error bound" in str(stop.value)


def test_a_clipped_share_above_its_limit_stops_unless_declared(
    tmp_path, psf_reference, monkeypatch
) -> None:
    # With the limit lowered to 1e-6, the 9.3e-6 of the flux of a phase that
    # the clipping removes needs the declaration, which the record keeps.
    path = _gaussian_native_file(psf_reference, tmp_path)
    monkeypatch.setattr(from_file, "CLIPPED_LIMIT", 1e-6)

    with pytest.raises(PSFStageError, match="removes up to 9.300e-06") as stop:
        _run(_declare(path, 1, pixel_response="box"), tmp_path)

    assert stop.value.record["negatives"]["largest_clipped_share"] > 1e-6

    psf = _run(
        _declare(path, 1, pixel_response="box", accept_conversion_limit=True),
        tmp_path,
    )
    (limitation,) = psf.record["limitations"]

    assert limitation["reason"] == "share of the flux removed with the negative values"
    assert limitation["limit"] == 1e-6
    assert len(psf.warnings) == 1
    assert "accept_conversion_limit was declared" in psf.warnings[0]
    assert psf.cube.min() >= 0.0


# --- The centre ---------------------------------------------------------------------


def _window_offsets(cube):
    """Return the offsets of the window centroid of every phase from h - p."""
    half = cube.shape[-1] // 2
    offsets = np.empty((SUBPIXEL_FACTOR, SUBPIXEL_FACTOR, 2))

    for j in range(SUBPIXEL_FACTOR):
        for i in range(SUBPIXEL_FACTOR):
            x, y = window_centroid(cube[j, i], half, half)
            offsets[j, i] = (x - (half - PHASES[i]), y - (half - PHASES[j]))

    return offsets


def test_a_centre_declared_off_the_window_centroid_is_recentred(
    tmp_path, psf_reference, truths
) -> None:
    """A Moffat file of 2.34 px at n = 4 declared 0.2 px off its centre.

    Independent answers: the exact effective cube, which the cube matches
    within 1e-5 of the peak once re-centred; the re-centring converges below
    1e-4 px and moves the shift by 0.2 px; and the window centroid of every
    phase lies at h - p as in the exact cube, within 1e-4 px of the exact
    cube's own centroid, whose bias is at most 0.005 px for widths of 2.3 px
    and more.
    """
    transfer = psf_reference.moffat(2.34)
    values = _file(psf_reference, transfer, 4, 33.0)
    middle = values.shape[0] // 2
    path = _write(tmp_path, values)

    psf = _run(_declare(path, 4, centre=(middle + 0.8, float(middle))), tmp_path)

    exact = truths("Moffat 2.34", transfer)
    section = psf.record["recentring"]
    measured = _window_offsets(psf.cube)
    reference = _window_offsets(exact)

    assert section["delta_declared"] == pytest.approx([-0.05, 0.0])
    assert section["delta"] == pytest.approx([-0.25, 0.0], abs=1e-4)
    assert section["moved"] == pytest.approx(0.2, abs=1e-4)
    assert math.hypot(*section["final_offset"]) < RECENTRING_TOLERANCE
    assert _error(psf.cube, exact) <= 1e-5
    assert np.abs(reference).max() <= 0.005
    assert np.abs(measured - reference).max() <= 1e-4


def test_a_centre_declared_too_far_from_the_window_centroid_is_refused(
    tmp_path, psf_reference
) -> None:
    values = _file(psf_reference, psf_reference.moffat(2.34), 4, 33.0)
    middle = values.shape[0] // 2
    path = _write(tmp_path, values)

    with pytest.raises(PSFStageError, match="declared wrongly") as stop:
        _run(_declare(path, 4, centre=(middle + 1.2, float(middle))), tmp_path)

    assert stop.value.record["recentring"]["moved"] == pytest.approx(0.3, abs=1e-4)
    assert stop.value.record["recentring"]["moved"] > RECENTRING_LIMIT


def test_an_even_file_needs_its_half_sample_centre(
    tmp_path, psf_reference, truths
) -> None:
    """A Gaussian file of 2.5 px at n = 2 with an even side.

    Without a declared centre the stage refuses the file. Independent answer
    with the half-sample centre declared: the exact effective cube, within
    1e-5 of the peak.
    """
    transfer = psf_reference.gaussian(2.5)
    odd = psf_reference.samples(
        transfer, step=0.5, size=27, shifts=[(0.25, 0.25)], aliases=1, period=128
    )[0]
    even = np.clip(odd[:-1, :-1], 0.0, None)
    path = _write(tmp_path, even)

    with pytest.raises(PSFStageError, match="even side"):
        _run(_declare(path, 2), tmp_path)

    psf = _run(_declare(path, 2, centre=(12.5, 12.5)), tmp_path)

    assert psf.record["recentring"]["delta_declared"] == pytest.approx([-0.25, -0.25])
    assert _error(psf.cube, truths("Gaussian 2.5", transfer)) <= 1e-5


def test_an_asymmetric_file_is_recentred_on_its_window_centroid(
    tmp_path, psf_reference
) -> None:
    """A coma-like file: 0.9 of a Moffat of 2.6 px and 0.1 of one of 3.5 px
    moved by (0.6, 0.3) px, optical, three samples per pixel.

    Independent answer: the exact effective cube of the same PSF moved by
    minus the recorded shift, so that its window centroid lies on the centre
    of the kernel, within 1e-5 of the peak; the recorded flux centroid, the
    PSF's own asymmetry, equals that of the exact zero phase within 1e-7 px,
    the agreement of the cube, a few 1e-8 of the peak, carried to the
    centroid.
    The product builds the empirical PSF of the fit, which checks its phases.
    """
    transfer = _mixture(
        [
            (0.9, psf_reference.moffat(2.6)),
            (0.1, psf_reference.moved(psf_reference.moffat(3.5), 0.6, 0.3)),
        ]
    )
    values = _file(psf_reference, transfer, 3, 40.0)
    path = _write(tmp_path, values)

    psf = _run(_declare(path, 3), tmp_path)

    section = psf.record["recentring"]
    delta = section["delta"]
    exact = psf_reference.effective_cube(
        psf_reference.moved(transfer, -delta[0], -delta[1]), support=SUPPORT
    )
    zero = exact[5, 5]
    offsets = np.arange(SUPPORT) - SUPPORT // 2
    flux_centroid = [
        float((zero.sum(axis=0) * offsets).sum() / zero.sum()),
        float((zero.sum(axis=1) * offsets).sum() / zero.sum()),
    ]

    assert math.hypot(*section["final_offset"]) < RECENTRING_TOLERANCE
    assert delta[0] > 0.0 and delta[1] > 0.0
    assert _error(psf.cube, exact) <= 1e-5
    assert section["flux_centroid"] == pytest.approx(flux_centroid, abs=1e-7)
    assert section["flux_centroid"][0] > 1e-3
    assert as_empirical_psf(psf).has_subpixel_kernels


# --- The orientation ------------------------------------------------------------------


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_the_orientation_takes_a_feature_where_the_declarations_say(
    tmp_path, psf_reference, rotation, flip
) -> None:
    """A Gaussian core with a faint Gaussian feature at the offset (+4, +2) px.

    The file has 65 rows and 61 columns, two samples per pixel, and the core
    on the sample (31, 33), off the middle, declared as the centre.
    Independent answer: the mapping of the declarations, under which the flip
    reverses x first and each quarter turn then takes (+1, 0) to (0, +1); the
    feature must land on the pixel the mapping gives, exactly, and the core on
    the centre of the kernel, which shows that the declared centre follows
    the same mapping (the re-centring moves it by less than 0.01 px).
    """
    core = psf_reference.gaussian(2.4)
    transfer = _mixture([(1.0, core), (0.05, psf_reference.moved(core, 4.0, 2.0))])
    square = psf_reference.samples(
        transfer, step=0.5, size=81, shifts=[(0.0, 0.0)], aliases=1, period=256
    )[0]
    values = np.clip(square[7:72, 9:70], 0.0, None)
    path = _write(tmp_path, values / values.sum())
    dx, dy = (-4, 2) if flip else (4, 2)

    for _ in range(rotation // 90):
        dx, dy = -dy, dx

    declarations = _declare(
        path,
        2,
        rotation=rotation,
        flip=flip,
        centre=(31.0, 33.0),
        accept_outside_domain=True,
    )

    psf = _run(declarations, tmp_path)

    zero = psf.native
    half = SUPPORT // 2
    far = np.hypot(*np.meshgrid(np.arange(SUPPORT) - half, np.arange(SUPPORT) - half))
    feature = np.unravel_index(np.argmax(np.where(far >= 3.0, zero, 0.0)), zero.shape)

    assert np.unravel_index(np.argmax(zero), zero.shape) == (half, half)
    assert feature == (half + dy, half + dx)
    assert psf.record["recentring"]["moved"] < 0.01


# --- Refusals -------------------------------------------------------------------------


def _small_gaussian(psf_reference, n=2):
    """Return a small Gaussian file of 2.5 px, ``n`` samples per pixel."""
    return _file(psf_reference, psf_reference.gaussian(2.5), n, 6.5, period=64)


def test_values_that_are_not_finite_or_negative_are_refused(
    tmp_path, psf_reference
) -> None:
    values = _small_gaussian(psf_reference)
    broken = values.copy()
    broken[3, 4] = np.nan
    negative = values.copy()
    negative[2, 2] = -1e-9

    with pytest.raises(PSFStageError, match="not finite") as stop:
        _run(_declare(_write(tmp_path, broken, "nan.fits"), 2), tmp_path)

    assert stop.value.record["values"]["non_finite"] == 1

    with pytest.raises(PSFStageError, match="clip them upstream") as stop:
        _run(_declare(_write(tmp_path, negative, "negative.fits"), 2), tmp_path)

    assert stop.value.record["values"]["negative"] == 1

    with pytest.raises(PSFStageError, match="holds no light"):
        _run(_declare(_write(tmp_path, 0.0 * values, "zero.fits"), 2), tmp_path)


def test_a_scale_two_per_cent_off_is_refused(tmp_path, psf_reference) -> None:
    path = _write(tmp_path, _small_gaussian(psf_reference))

    with pytest.raises(PSFStageError, match="divided by an integer") as stop:
        _run(_declare(path, 2, pixel_scale=1.02 * SCALE / 2), tmp_path)

    assert stop.value.record["pixel_scale"]["relative_difference"] == pytest.approx(
        0.02
    )


def test_the_scale_is_read_from_a_declared_keyword(tmp_path, psf_reference) -> None:
    path = _write(tmp_path, _small_gaussian(psf_reference), PIXELSCL=SCALE / 2)
    declarations = _declare(
        path,
        2,
        pixel_scale=None,
        pixel_scale_source=None,
        pixel_scale_keyword="PIXELSCL",
    )

    psf = _run(declarations, tmp_path)

    assert psf.record["header_keywords"] == {"PIXELSCL": SCALE / 2}

    missing = _declare(
        path,
        2,
        pixel_scale=None,
        pixel_scale_source=None,
        pixel_scale_keyword="PIXSCALE",
    )

    with pytest.raises(PSFStageError, match="no keyword 'PIXSCALE'"):
        _run(missing, tmp_path)


@pytest.mark.parametrize(
    ("changes", "image", "match"),
    [
        ({"oversampling": 1}, {}, "optical PSF sampled once"),
        (
            {"oversampling": 1, "pixel_response": "box", "sampling": "integral"},
            {},
            "already an integral",
        ),
        ({"pixel_response": "none"}, {"resampling": "drizzled"}, "drizzled"),
        ({"pixel_response": "box"}, {"resampling": "drizzled"}, "drizzled"),
        ({"pixel_response": "drop"}, {"resampling": "native"}, "image is native"),
        ({"pixel_response": "drop_box"}, {"resampling": "native"}, "image is native"),
        (
            {"pixel_response": "drop_box"},
            {"resampling": "drizzled", "resampling_kernel": "gaussian"},
            "gives a model the pixel response",
        ),
        ({"pixel_response": "none"}, {"resampling": "interpolated"}, "interpolation"),
    ],
)
def test_kinds_that_disagree_with_the_image_are_refused(
    tmp_path, psf_reference, changes, image, match
) -> None:
    n = changes.get("oversampling", 2)
    values = _small_gaussian(psf_reference, n=max(n, 1))
    path = _write(tmp_path, values)

    with pytest.raises(PSFStageError, match=match) as stop:
        _run(
            _declare(path, n, **{**changes, "pixel_scale": SCALE / n}),
            tmp_path,
            **image,
        )

    assert stop.value.record["resampling"]["pixel_response"] == changes.get(
        "pixel_response", "none"
    )


def test_kinds_that_agree_with_the_image_are_recorded(tmp_path, psf_reference) -> None:
    path = _write(tmp_path, _small_gaussian(psf_reference))

    drizzled = _run(
        _declare(path, 2, pixel_response="drop_box"),
        tmp_path,
        resampling="drizzled",
        resampling_kernel="Square",
    )
    unknown = _run(
        _declare(path, 2, pixel_response="drop"),
        tmp_path,
        resampling="drizzled",
        resampling_kernel="custom",
    )
    interpolated = _run(
        _declare(path, 2, pixel_response="box"),
        tmp_path,
        resampling="interpolated",
        resampling_kernel="LANCZOS3",
    )

    assert drizzled.record["resampling"]["kernel_response"] == "drop_box"
    assert unknown.record["resampling"]["kernel_response"] == "unknown"
    assert interpolated.record["resampling"]["note"].startswith("a box on an image")
    assert interpolated.record["resampling"]["kernel_response"].startswith(
        "not checked"
    )

    with pytest.raises(ValueError, match="native image"):
        _run(_declare(path, 2), tmp_path, resampling_kernel="square")


def test_the_light_a_file_misses_is_checked(tmp_path, psf_reference) -> None:
    values = _small_gaussian(psf_reference)
    bright = _write(tmp_path, 1.01 * values, "bright.fits")
    rounded = _write(tmp_path, 1.0005 * values, "rounded.fits")
    small = _write(tmp_path, values, "small.fits")

    with pytest.raises(PSFStageError, match="sums to 1.01") as stop:
        _run(_declare(bright, 2), tmp_path)

    assert stop.value.record["missing_light"]["file_sum"] == pytest.approx(1.01)

    # A "total" file whose sum exceeds one within the rounding misses no light.
    within = _run(_declare(rounded, 2), tmp_path).record["missing_light"]

    assert within["file_sum"] == pytest.approx(1.0005)
    assert within["value"] == 0.0

    with pytest.raises(PSFStageError, match="light it misses is unknown"):
        _run(_declare(small, 2, normalisation="unit"), tmp_path)

    declared = _run(
        _declare(small, 2, normalisation="unit", missing_light=0.001), tmp_path
    )
    measured = _run(_declare(small, 2), tmp_path)
    (limitation,) = declared.record["limitations"]

    assert limitation["declaration"] == "missing_light"
    assert declared.record["missing_light"]["source"] == "declared"
    assert len(declared.warnings) == 1
    assert measured.record["missing_light"]["value"] == pytest.approx(0.0, abs=1e-8)
    assert measured.record["limitations"] == []


def test_a_total_file_smaller_than_the_support_missing_light_is_refused(
    tmp_path, psf_reference
) -> None:
    # A small Gaussian file normalised to 0.99 of the flux misses 1 % of it,
    # more than the 0.5 % a file smaller than the support may miss with
    # wings: "file". (A smooth profile cut where it misses that much light
    # would fail the band-limit guard first.)
    path = _write(tmp_path, 0.99 * _small_gaussian(psf_reference))

    with pytest.raises(PSFStageError, match="misses") as stop:
        _run(_declare(path, 2), tmp_path)

    assert stop.value.record["missing_light"]["value"] == pytest.approx(0.01)


def _moffat_file_beyond_the_support(psf_reference, folder: Path):
    """Write an effective Moffat file of 2.8 px, three samples per pixel, out
    to 36 px and normalised to the whole flux; return its samples and path."""
    effective = psf_reference.with_pixel(psf_reference.moffat(2.8))
    values = _file(psf_reference, effective, 3, 36.0)

    return values, _write(folder, values, "moffat_2.8.fits")


def _light_beyond(values, n: int, support: int) -> tuple[float, float]:
    """Return the light missing from a file normalised to the whole flux and
    centred on its middle sample, one minus its sum, and the share of its sum
    in the samples farther than half a pixel beyond a support along an
    axis."""
    offsets = (np.arange(values.shape[0]) - values.shape[0] // 2) / n
    far = np.abs(offsets) > support // 2 + 0.5
    outside = far[None, :] | far[:, None]

    return 1.0 - float(values.sum()), float(values[outside].sum() / values.sum())


def test_light_beyond_the_support_above_its_limit_warns(
    tmp_path, psf_reference
) -> None:
    """An effective Moffat file of 2.8 px at n = 3 out to 36 px, normalised to
    the whole flux, on a support of 21 px.

    Independent answers, from the samples of the file: the light it misses,
    one minus its sum, about 2.4e-4 of the flux, and its flux outside the
    support, about 9.0e-3 of its sum, which the record carries within 1e-12.
    Together they exceed 0.005: the stage warns, naming both shares and their
    sum, and the record keeps a limitation that needs no declaration, without
    a stop.
    """
    values, path = _moffat_file_beyond_the_support(psf_reference, tmp_path)
    missing, outside = _light_beyond(values, 3, 21)

    psf = _run(_declare(path, 3, pixel_response="box"), tmp_path, support=21)

    (limitation,) = psf.record["limitations"]
    (warning,) = psf.warnings
    beyond = missing + outside

    assert beyond > MISSING_LIGHT_LIMIT == 0.005
    assert limitation["declaration"] is None
    assert limitation["reason"] == "light beyond the support"
    assert limitation["missing_light"] == pytest.approx(missing, abs=1e-12)
    assert limitation["file_flux_outside_support"] == pytest.approx(
        outside, abs=1e-12
    )
    assert limitation["light_beyond_support"] == pytest.approx(beyond, abs=1e-12)
    assert limitation["limit"] == MISSING_LIGHT_LIMIT

    for share in (missing, outside, beyond):
        assert f"{share:.2e}" in warning


def test_light_beyond_the_support_below_its_limit_does_not_warn(
    tmp_path, psf_reference
) -> None:
    # The same file on a support of 41 px misses about 2.4e-4 of the flux and
    # holds 1.1e-3 of its sum outside the support, together below 0.005: the
    # stage neither warns nor records a limitation.
    values, path = _moffat_file_beyond_the_support(psf_reference, tmp_path)
    missing, outside = _light_beyond(values, 3, SUPPORT)

    psf = _run(_declare(path, 3, pixel_response="box"), tmp_path)

    assert 0.0 < missing + outside < MISSING_LIGHT_LIMIT
    assert psf.record["missing_light"]["value"] == pytest.approx(missing, abs=1e-12)
    assert psf.record["support"]["file_flux_outside_support"] == pytest.approx(
        outside, abs=1e-12
    )
    assert psf.record["limitations"] == []
    assert psf.warnings == ()


# --- The declarations -----------------------------------------------------------------


def test_the_declarations_are_checked_when_made(tmp_path) -> None:
    path = tmp_path / "psf.fits"

    with pytest.raises(ValueError, match="exactly one way"):
        _declare(path, 2, pixel_scale_keyword="PIXELSCL")

    with pytest.raises(ValueError, match="exactly one way"):
        _declare(path, 2, pixel_scale=None, pixel_scale_source=None)

    with pytest.raises(TypeError, match="pixel_scale_source"):
        _declare(path, 2, pixel_scale_source=None)

    with pytest.raises(ValueError, match="pixel_response"):
        _declare(path, 2, pixel_response="Box")

    with pytest.raises(ValueError, match="rotation"):
        _declare(path, 2, rotation=45)

    with pytest.raises(TypeError, match="flip"):
        _declare(path, 2, flip=1)

    with pytest.raises(ValueError, match="oversampling"):
        _declare(path, 0)

    with pytest.raises(TypeError, match="provenance"):
        _declare(path, 2, provenance={"date": object()})

    with pytest.raises(ValueError, match="empty"):
        _declare(path, 2, provenance={})

    with pytest.raises(ValueError, match="missing_light"):
        _declare(path, 2, normalisation="unit", missing_light=0.006)

    with pytest.raises(ValueError, match="only for a file normalised"):
        _declare(path, 2, missing_light=0.001)

    with pytest.raises(ValueError, match="finite"):
        _declare(path, 2, centre=(np.nan, 3.0))

    declarations = _declare(path, 2, centre=[10, 12], provenance={"b": 1, "a": [2]})

    assert declarations.centre == (10.0, 12.0)
    assert json.loads(json.dumps(declarations.as_record()))["provenance"] == {
        "a": [2],
        "b": 1,
    }
    assert declarations.as_record()["path"] == os.fspath(path)


def test_the_arguments_of_the_route_are_checked(tmp_path, psf_reference) -> None:
    path = _write(tmp_path, _small_gaussian(psf_reference))

    with pytest.raises(TypeError, match="PSFFile"):
        psf_from_file(
            {}, project_root=tmp_path, image_pixel_scale=SCALE, resampling="native"
        )

    with pytest.raises(ValueError, match="resampling"):
        _run(_declare(path, 2), tmp_path, resampling="resampled")

    with pytest.raises(ValueError, match="odd"):
        _run(_declare(path, 2), tmp_path, support=40)

    with pytest.raises(ValueError, match="image_pixel_scale"):
        _run(_declare(path, 2), tmp_path, image_pixel_scale=0.0)

    with pytest.raises(ValueError, match="give star_profile"):
        _run(_declare(path, 2, wings="stars"), tmp_path)


# --- The wings from the stars ---------------------------------------------------------


def _rings(cube, inner, outer, window_half_size):
    """Return the mean radius and the mean value, per unit flux in the square
    window of the given half-size, of stars spread evenly over the sub-pixel
    phases of the exact cube ``cube``, in rings.

    A star takes the pixels whose centres lie in a ring about its centre, so
    stars spread over the pixel see the PSF over the whole annulus: the 121
    phases pooled, each pixel weighted by the share of its cell of 1/11 px
    that lies inside the ring along the radius, each phase over its flux in
    the window, as each star is taken over its own. This repeats the
    estimator of the route, so the tests built on it check the rest of the
    route; the truth tests of stars at random phases check the estimator
    itself against closed forms.
    """
    half = cube.shape[-1] // 2
    window = slice(half - window_half_size, half + window_half_size + 1)
    offsets = np.arange(-half, half + 1, dtype=float)
    low = np.asarray(inner, dtype=float)[:, None, None]
    high = np.asarray(outer, dtype=float)[:, None, None]
    radius = np.zeros(low.shape[0])
    value = np.zeros(low.shape[0])
    share = np.zeros(low.shape[0])

    for j in range(SUBPIXEL_FACTOR):
        for i in range(SUBPIXEL_FACTOR):
            distance = np.hypot(
                offsets[None, :] + PHASES[i], offsets[:, None] + PHASES[j]
            )
            kernel = cube[j, i] / cube[j, i][window, window].sum()
            weight = np.clip(
                0.5 + SUBPIXEL_FACTOR * (distance - low), 0.0, 1.0
            ) - np.clip(0.5 + SUBPIXEL_FACTOR * (distance - high), 0.0, 1.0)
            radius += (weight * distance).sum(axis=(1, 2))
            value += (weight * kernel).sum(axis=(1, 2))
            share += weight.sum(axis=(1, 2))

    return radius / share, value / share


def _star_profile(cube, inner, outer, *, window_half_size=13, relative_error=0.01):
    """Return the profile of stars equal to the PSF of the exact cube ``cube``,
    spread evenly over the sub-pixel phases."""
    radius, value = _rings(cube, inner, outer, window_half_size)

    return StarProfile(
        radius=radius,
        value=value,
        error=relative_error * np.abs(value),
        window_half_size=window_half_size,
        correlation_factor=1.0,
        n_stars=20,
        inner=np.asarray(inner, dtype=float),
        outer=np.asarray(outer, dtype=float),
    )


def test_stars_equal_to_the_file_give_a_ratio_of_one(
    tmp_path, psf_reference, truths
) -> None:
    """A file equal to the true PSF of the stars, which covers the support.

    The profile of the stars is that of stars spread evenly over the
    sub-pixel phases of the exact effective PSF, in rings of 1 px from 8 to
    31 px, each over its flux in the square window of half-size 13 px, with
    errors of 1 % of each value. Independent answer: a ratio of 1 at
    every ring within its error, and c0 = 1, c1 = 0 within three standard
    errors; the cube then matches the exact cube within 1e-5 of the peak.
    """
    transfer = psf_reference.moffat(2.34)
    effective = psf_reference.with_pixel(transfer)
    values = _file(psf_reference, effective, 4, 33.0)
    path = _write(tmp_path, values)
    exact = truths("Moffat 2.34", transfer, support=65)
    edges = np.arange(8.0, 32.0)
    profile = _star_profile(exact, edges[:-1], edges[1:])

    psf = _run(
        _declare(path, 4, pixel_response="box", wings="stars"),
        tmp_path,
        support=65,
        star_profile=profile,
    )

    ratio = psf.record["wings"]["ratio"]
    deviation = np.abs(np.array(ratio["ratio"]) - 1.0)
    errors = np.sqrt(np.diag(ratio["covariance"]))

    assert ratio["rings"] == 23
    assert np.all(deviation <= np.array(ratio["error"]))
    assert abs(ratio["c0"] - 1.0) <= 3.0 * errors[0]
    assert abs(ratio["c1"]) <= 3.0 * errors[1]
    assert psf.record["wings"]["blend_radii"]["footprint"] is None
    assert _error(psf.cube, exact) <= 1e-5


def test_a_truncated_file_receives_the_wings_of_the_stars(
    tmp_path, psf_reference, truths
) -> None:
    """An optical Moffat file of 1.7 px at n = 5 that reaches r_in = 20.8 px.

    Its light at r_in lies below 2e-6 of the peak, so it passes the guard,
    while 3.7e-4 of its flux lies beyond r_in. The stars, spread evenly over
    the sub-pixel phases, give the exact profile in rings of 1 px from 8 to 48
    px with errors of 1 %. Independent
    answers: beyond r_in - 2 px the kernel follows the exact PSF within the
    deviation of the stars' profile, interpolated linearly in radius, from
    the exact PSF on the same pixels, so the blend adds no step of its own;
    the recorded flux added beyond r_in is the stars' profile summed there,
    within 1e-9: both weights of the blend are 1 beyond r_in, so the zero
    phase there is that profile over the recorded sum before the
    normalisation; and it lies within 3 % of the exact flux there.
    """
    transfer = psf_reference.moffat(1.7)
    odd = psf_reference.samples(
        transfer,
        step=0.2,
        size=209,
        shifts=[(0.1, 0.1)],
        period=FILE_PERIOD * 5,
    )[0]
    values = np.clip(odd[:-1, :-1], 0.0, None)
    path = _write(tmp_path, values)
    support = 65
    half = support // 2
    exact = truths("Moffat 1.7", transfer, support=support)
    wide = truths("Moffat 1.7", transfer, support=129)
    edges = np.arange(8.0, 49.0)
    profile = _star_profile(wide, edges[:-1], edges[1:])

    psf = _run(
        _declare(
            path,
            5,
            centre=(103.5, 103.5),
            wings="stars",
            accept_outside_domain=True,
        ),
        tmp_path,
        support=support,
        star_profile=profile,
    )

    wings = psf.record["wings"]
    zero = psf.cube[5, 5]
    true = exact[5, 5]
    offsets = np.arange(support) - half
    distance = np.hypot(*np.meshgrid(offsets, offsets))
    stars = np.interp(distance, profile.radius, np.clip(profile.value, 0.0, None))
    beyond = distance >= 20.8
    blend = distance >= 20.8 - 2.0
    window = slice(half - 13, half + 14)
    expected = stars * true[window, window].sum()
    allowed = np.abs(expected[blend] / true[blend] - 1.0).max()
    shape = zero[beyond] / stars[beyond]
    inside = (np.abs(offsets)[None, :] <= 20) & (np.abs(offsets)[:, None] <= 20)
    added = true[beyond].sum() / true[inside].sum()

    assert wings["footprint_radius"] == pytest.approx(20.8)
    assert wings["blend_radii"]["footprint"] == pytest.approx([18.8, 20.8])
    assert psf.record["gate"]["error_bound"] <= GUARD_LIMIT
    assert np.ptp(shape) <= 1e-12 * shape.mean()
    assert np.abs(zero[blend] / true[blend] - 1.0).max() <= allowed
    assert wings["stars_flux_beyond_footprint"] == pytest.approx(added, rel=0.03)
    assert wings["stars_flux_beyond_footprint"] == pytest.approx(
        zero[beyond].sum() * wings["kernel_sum_before_normalisation"], rel=1e-9
    )
    assert 1e-4 < true[beyond].sum() < 1e-3


def test_wings_from_stars_is_public_and_rebuilds_the_wings(
    psf_reference, truths
) -> None:
    # The function that rescales the wings takes the converted cube and the
    # profile of the stars, so a check can rebuild it with fewer stars. Stars
    # spread over the phases are each taken over their own window flux, and
    # each phase of the file over the flux of its core in the window, whose
    # share of the window flux varies with the phase by -1.3e-5 here: c0 is 1
    # within 2e-5 and the cube the exact one within 1e-6 of its peak (3.0e-7).
    exact = truths("Moffat 2.34", psf_reference.moffat(2.34), support=65)
    edges = np.arange(8.0, 32.0)
    profile = _star_profile(exact, edges[:-1], edges[1:])

    cube, record = wings_from_stars(np.array(exact), profile, footprint_radius=40.0)

    assert record["ratio"]["c0"] == pytest.approx(1.0, abs=2e-5)
    assert np.abs(cube - exact).max() <= 1e-6 * exact.max()

    with pytest.raises(PSFStageError, match="No ring of the stars"):
        wings_from_stars(np.array(exact), profile, footprint_radius=9.0)


def test_the_negative_rings_of_the_stars_are_recorded_with_the_wings(
    psf_reference, truths
) -> None:
    """Negative rings of the stars, in the blend at the reach of the file and beyond.

    The exact Moffat of 2.34 px is the converted cube, and its own profile, in
    rings of 1 px from 8 to 31 px, that of the stars spread over its phases;
    the file reaches r_in = 20.8 px, so the profile of the stars enters the
    zero phase with the weight b1 b2 times the window flux of the kernel,
    F_0, b1 = clip((d - 6) / 2, 0, 1) and b2 =
    clip((d - 18.8) / 2, 0, 1). The rings from 19 to 20 px, inside that blend,
    and from 23 to 24 px, beyond it, are made negative: setting them to zero
    changes neither the cube nor the ratio of the stars to the file, fitted
    inside r_in - 2 px, so only the record shows it. Independent answer: the
    flux that setting them to zero adds to the zero phase is minus their
    values times F_0 times the sum over the pixels of b1 b2 times
    their weights in the linear interpolation in radius, over the sum of the
    zero phase before the normalisation; 0 without a negative ring.
    Tolerance: 1e-12 relative.
    """
    exact = np.array(truths("Moffat 2.34", psf_reference.moffat(2.34), support=65))
    edges = np.arange(8.0, 32.0)
    profile = _star_profile(exact, edges[:-1], edges[1:])
    rings = [11, 15]
    changed = {}

    for name, value in (("negative", -profile.value[rings]), ("zero", 0.0)):
        values = profile.value.copy()
        values[rings] = value
        changed[name] = StarProfile(
            radius=profile.radius,
            value=values,
            error=profile.error,
            window_half_size=profile.window_half_size,
            correlation_factor=profile.correlation_factor,
            n_stars=profile.n_stars,
            inner=profile.inner,
            outer=profile.outer,
        )

    cube, record = wings_from_stars(exact, changed["negative"], footprint_radius=20.8)
    same, zeroed = wings_from_stars(exact, changed["zero"], footprint_radius=20.8)
    _, plain = wings_from_stars(exact, profile, footprint_radius=20.8)

    half = exact.shape[-1] // 2
    offsets = np.arange(exact.shape[-1]) - half
    distance = np.hypot(*np.meshgrid(offsets, offsets))
    lost = np.zeros(len(profile.radius))
    lost[rings] = profile.value[rings]
    blend = np.clip((distance - 6.0) / 2.0, 0.0, 1.0) * np.clip(
        (distance - 18.8) / 2.0, 0.0, 1.0
    )
    expected = (
        (blend * np.interp(distance, profile.radius, lost)).sum()
        * record["window_flux"]["kernel"]
        / record["kernel_sum_before_normalisation"]
    )
    inner = np.interp(distance, profile.radius, np.eye(len(profile.radius))[11]) > 0

    assert profile.inner[rings].tolist() == [19.0, 23.0]
    assert 0.0 < blend[inner].max() < 1.0 and profile.radius[16] < 31.0
    assert np.array_equal(cube, same)
    assert record["ratio"] == zeroed["ratio"]
    assert record["negative_rings_flux"] == pytest.approx(expected, rel=1e-12)
    assert expected > 0.0
    assert zeroed["negative_rings_flux"] == 0.0
    assert plain["negative_rings_flux"] == 0.0


def test_negative_rings_of_the_stars_above_their_limit_warn(
    tmp_path, psf_reference, truths
) -> None:
    # The truncated optical Moffat file of 1.7 px of the test above, whose wings
    # beyond r_in = 20.8 px come from the stars, with the profile of the stars
    # less 1e-6 of their window flux per pixel, a sky over-subtracted by that
    # much: its rings beyond about 20 px fall below zero, and setting them to
    # zero adds more than 1e-3 of the flux of the zero phase. The route warns,
    # once, with that flux, as the way from the stars warns; with the profile
    # as measured, nothing is added and it does not warn.
    transfer = psf_reference.moffat(1.7)
    odd = psf_reference.samples(
        transfer,
        step=0.2,
        size=209,
        shifts=[(0.1, 0.1)],
        period=FILE_PERIOD * 5,
    )[0]
    path = _write(tmp_path, np.clip(odd[:-1, :-1], 0.0, None))
    wide = truths("Moffat 1.7", transfer, support=129)
    edges = np.arange(8.0, 49.0)
    profile = _star_profile(wide, edges[:-1], edges[1:])
    lowered = StarProfile(
        radius=profile.radius,
        value=profile.value - 1.0e-6,
        error=profile.error,
        window_half_size=profile.window_half_size,
        correlation_factor=profile.correlation_factor,
        n_stars=profile.n_stars,
        inner=profile.inner,
        outer=profile.outer,
    )
    declarations = _declare(
        path, 5, centre=(103.5, 103.5), wings="stars", accept_outside_domain=True
    )
    found = {}

    for name, stars in (("lowered", lowered), ("measured", profile)):
        psf = _run(declarations, tmp_path, support=65, star_profile=stars)
        found[name] = (
            psf.record["wings"]["negative_rings_flux"],
            [text for text in psf.warnings if "negative rings" in text],
        )

    added, warned = found["lowered"]

    assert np.any(lowered.value < 0.0) and np.all(profile.value > 0.0)
    assert added > from_file.NEGATIVE_RINGS_LIMIT == 1.0e-3
    assert len(warned) == 1 and f"{added:.2e}" in warned[0]
    assert "overestimated" in warned[0]
    assert found["measured"] == (0.0, [])
    assert rule()["negative_rings_limit"] == from_file.NEGATIVE_RINGS_LIMIT
    assert "with a warning above negative_rings_limit" in rule()["wings"]


# --- The reach of a file and its far wing ---------------------------------------------


FAR_SCALE = 0.03
"""Pixel scale, arcsec per pixel, of the images of the tests of the reach and
of the far wing."""

FAR_N = 4
"""Samples per image pixel of the padded file of those tests."""

CORE = (0.75, 2.5)
"""Share of the flux and FWHM, in pixels, of the Gaussian core of their PSF."""

WING = (0.25, 10.0)
"""Share of the flux and FWHM, in pixels, of its Moffat wing of index 2.5."""

PADDED = (16.0, 22.0, 26.0)
"""The padded file: the radius out to which it holds the PSF exactly, the
radius where its taper to zero ends, and the half-side of its array, in image
pixels."""

FAR_START = 20.0
"""Start ``r_far`` of the far wing of these tests, in image pixels: 0.6
arcsec."""

FAR_SOURCE = "the closed form of the encircled energy of the tests"
"""Source of the tables of these tests."""


def _core_and_wing(r):
    """Return the PSF of the far-wing tests at ``r`` pixels from its centre,
    per square pixel: a Gaussian core and a Moffat wing of index 2.5, of unit
    total flux, the profiles of ``psf_reference.gaussian`` and
    ``psf_reference.moffat``."""
    (core, core_fwhm), (wing, wing_fwhm) = CORE, WING
    sigma = core_fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    alpha = wing_fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / 2.5) - 1.0))

    return core * np.exp(-(r**2) / (2.0 * sigma**2)) / (
        2.0 * math.pi * sigma**2
    ) + wing * 1.5 / (math.pi * alpha**2) * (1.0 + (r / alpha) ** 2) ** -2.5


def _core_and_wing_energy(r):
    """Return the share of the flux of that PSF within ``r`` pixels: the
    closed form ``a (1 - exp(-r^2 / 2 sigma^2)) + b (1 - (1 + r^2 /
    alpha^2)^-1.5)``."""
    (core, core_fwhm), (wing, wing_fwhm) = CORE, WING
    sigma = core_fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    alpha = wing_fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / 2.5) - 1.0))

    return core * (1.0 - np.exp(-(r**2) / (2.0 * sigma**2))) + wing * (
        1.0 - (1.0 + (r / alpha) ** 2) ** -1.5
    )


def _core_and_wing_transfer(psf_reference):
    """Return the transfer function of that PSF."""
    (core, core_fwhm), (wing, wing_fwhm) = CORE, WING

    return _mixture(
        [
            (core, psf_reference.gaussian(core_fwhm)),
            (wing, psf_reference.moffat(wing_fwhm)),
        ]
    )


def _smooth_step(x):
    """Return a step from 0 at ``x <= 0`` to 1 at ``x >= 1``, smooth to every
    order: ``e^(-1/x) / (e^(-1/x) + e^(-1/(1 - x)))`` between."""
    x = np.clip(x, 0.0, 1.0)
    step = (x >= 1.0).astype(float)
    inside = (x > 0.0) & (x < 1.0)
    rising = np.exp(-1.0 / x[inside])
    step[inside] = rising / (rising + np.exp(-1.0 / (1.0 - x[inside])))

    return step


def _padded_values():
    """Return the padded file: point samples of the PSF of the far-wing tests,
    ``FAR_N`` per pixel, exact out to 16 px, tapered smoothly to zero at 22
    px and zero out to the edge of its array, 26 px from its centre; each
    sample times the area of a sample."""
    reach, end, array = PADDED
    side = 2 * math.ceil(array * FAR_N) + 1
    offsets = (np.arange(side) - side // 2) / FAR_N
    radius = np.hypot(*np.meshgrid(offsets, offsets))
    taper = 1.0 - _smooth_step((radius - reach) / (end - reach))

    return _core_and_wing(radius) * taper / FAR_N**2


@pytest.fixture(scope="module")
def far_profile(psf_reference):
    """Return ``far_profile(window_half_size)``, the profile of stars equal to
    the PSF of the far-wing tests, spread evenly over the sub-pixel phases of
    its exact effective cube on the 129 px kernel, on the rings of the
    empirical PSF builder from 8 px to the edge of that kernel, 64 px, with
    errors of 1 %, measured in a window of the given half-size; each computed
    once per module."""
    exact = psf_reference.effective_cube(
        _core_and_wing_transfer(psf_reference), support=129
    )
    edges = BuilderSettings().ring_edges
    edges = edges[edges >= 8.0]
    kept: dict = {}

    def profile(window_half_size):
        if window_half_size not in kept:
            kept[window_half_size] = _star_profile(
                exact, edges[:-1], edges[1:], window_half_size=window_half_size
            )

        return kept[window_half_size]

    return profile


@pytest.fixture(scope="module")
def far_stars(far_profile):
    """Return the profile of stars equal to the PSF of the far-wing tests,
    ``far_profile`` measured in a window of half-size 13 px."""
    return far_profile(13)


def _far_table(wing=1.0):
    """Return the radii, 0.1 to 5.5 arcsec in steps of 0.1 arcsec, and the
    encircled energy of the PSF of the far-wing tests there, normalised at 5.5
    arcsec, with the light beyond each radius multiplied by ``wing``."""
    radius = np.round(0.1 * np.arange(1, 56), 10)
    energy = _core_and_wing_energy(radius / FAR_SCALE) / _core_and_wing_energy(
        5.5 / FAR_SCALE
    )
    energy = 1.0 - wing * (1.0 - energy)
    energy[-1] = 1.0

    return radius.tolist(), energy.tolist()


def _far_wing(wing=1.0, **changes):
    """Return the declaration of the far wing of these tests."""
    radius, energy = _far_table(wing)
    declaration = {
        "radius_arcsec": radius,
        "encircled_energy": energy,
        "normalised_at_arcsec": 5.5,
        "source": FAR_SOURCE,
        "wavelength_nm": None,
        "wavelength_reason": "the table of these tests is a closed form",
        "start_px": FAR_START,
    }
    declaration.update(changes)

    return declaration


def _alternative(wing):
    """Return an alternative table of the far wing of these tests."""
    radius, energy = _far_table(wing)

    return {
        "radius_arcsec": radius,
        "encircled_energy": energy,
        "normalised_at_arcsec": 5.5,
        "source": f"{FAR_SOURCE}, its wing times {wing:g}",
    }


def _padded_declare(path: Path, **changes) -> PSFFile:
    """Return the declarations of the padded file, with the wings of the stars
    and its reach of 16 px."""
    declarations = {
        "wings": "stars",
        "pixel_scale": FAR_SCALE / FAR_N,
        "reach": PADDED[0],
    }
    declarations.update(changes)

    return _declare(path, FAR_N, **declarations)


def _padded_run(declarations: PSFFile, folder: Path, profile, support=65):
    """Run the route on the padded file at the pixel scale of these tests."""
    return _run(
        declarations,
        folder,
        image_pixel_scale=FAR_SCALE,
        star_profile=profile,
        support=support,
    )


def test_a_padded_file_stops_without_its_reach_and_passes_with_it(
    tmp_path, far_stars
) -> None:
    """The padded file, its PSF exact out to 16 px and zero from 21.85 px to
    the edge of its array, 26.125 px from its centre.

    Without a reach, the band of the ratio of the stars to the file runs from
    8 px to r_in - 2 = 24.125 px, into the padding, and the samples searched
    for zeros run from 8 px to r_in: the stage stops before the wings, naming
    the file's reach. Independent answers: the count of the samples exactly
    equal to zero from 8 px to below r_in = 26.125 px from the centre, 10292,
    and the nearest of them, from the samples of the file. With its reach
    declared, 16 px, the band ends at 14 px and holds the six rings of 1 px
    from 8 px, on which the stars and the exact file agree (c0 = 1.00011 and
    c1 = -1.0e-8, within three standard errors of 1 and 0); the profile of the
    stars is blended in from 14 to 16 px; and the reach enters the
    declarations and the identity.
    """
    values = _padded_values()
    path = _write(tmp_path, values)
    side = values.shape[0]
    offsets = (np.arange(side) - side // 2) / FAR_N
    distance = np.hypot(*np.meshgrid(offsets, offsets))
    footprint = (side // 2 + 0.5) / FAR_N
    zeros = (distance >= 8.0) & (distance < footprint) & (values == 0.0)

    with pytest.raises(PSFStageError, match="Declare the file's reach") as stop:
        _padded_run(_padded_declare(path, reach=None), tmp_path, far_stars)

    found = stop.value.record["reach"]

    assert footprint == 26.125
    assert found["source"] == "array" and found["value"] == footprint
    assert found["band"] == [8.0, footprint - 2.0]
    assert found["searched"]["below"] == footprint
    assert found["searched"]["support_square"] is None
    assert found["zero_samples"] == np.count_nonzero(zeros) == 10292
    assert found["nearest_zero"] == pytest.approx(distance[zeros].min(), abs=1e-12)
    assert "wings" not in stop.value.record

    psf = _padded_run(_padded_declare(path), tmp_path, far_stars)
    other = _padded_run(_padded_declare(path, reach=15.0), tmp_path, far_stars)
    reach = psf.record["reach"]
    wings = psf.record["wings"]
    ratio = wings["ratio"]
    errors = np.sqrt(np.diag(ratio["covariance"]))

    assert reach["source"] == "declared" and reach["value"] == 16.0
    assert reach["footprint_radius"] == footprint
    assert reach["band"] == [8.0, 14.0]
    assert reach["zero_samples"] == 0 and reach["nearest_zero"] is None
    assert wings["reach"] == 16.0 and wings["reach_source"] == "declared"
    assert wings["footprint_radius"] == footprint and wings["profile_end"] is None
    assert wings["band"] == [8.0, 14.0]
    assert wings["blend_radii"]["footprint"] == [14.0, 16.0]
    assert ratio["rings"] == 6 and ratio["radius"][-1] < 14.0
    assert abs(ratio["c0"] - 1.0) <= 3.0 * errors[0]
    assert abs(ratio["c1"]) <= 3.0 * errors[1]
    assert psf.record["declarations"]["reach"] == 16.0
    assert psf.record["settings"]["declarations"]["reach"] == 16.0
    assert psf.record["far_wing"] is None
    assert other.record["wings"]["band"] == [8.0, 13.0]
    assert other.identity != psf.identity


def test_a_padded_file_stops_without_its_reach_on_a_smaller_support(
    tmp_path, far_stars
) -> None:
    """The padded file on a support of 41 px, without its reach and with it.

    Without a reach the band of the ratio of the stars to the file runs from
    8 px to r_in - 2 = 24.125 px. The zeros of the file begin at 21.85 px,
    beyond the rings of the ratio on this support, which end by half + 1 =
    21 px; but its taper, from 16 px, lies inside them, and the kernel reads
    the file out to the corners of the support, since r_in exceeds its
    half-side: the zeros show that r_in is not the reach of the file, and the
    stage stops, naming the file's reach, wherever they lie within r_in or in
    the square of the support. Independent answers: the count of the samples
    exactly equal to zero from 8 px on, below r_in = 26.125 px from the centre
    or within 20.5 px of it along both axes, 10912, and the nearest of them,
    from the samples of the file. With its reach declared, 16 px, the file
    passes on
    the same support: the band ends at 14 px and the profile of the stars is
    blended in from 14 to 16 px.
    """
    values = _padded_values()
    path = _write(tmp_path, values)
    side = values.shape[0]
    offsets = (np.arange(side) - side // 2) / FAR_N
    distance = np.hypot(*np.meshgrid(offsets, offsets))
    footprint = (side // 2 + 0.5) / FAR_N
    square = (np.abs(offsets)[None, :] <= 20.5) & (np.abs(offsets)[:, None] <= 20.5)
    zeros = (
        (distance >= 8.0) & ((distance < footprint) | square) & (values == 0.0)
    )

    with pytest.raises(PSFStageError, match="Declare the file's reach") as stop:
        _padded_run(_padded_declare(path, reach=None), tmp_path, far_stars, 41)

    found = stop.value.record["reach"]

    assert footprint == 26.125 and stop.value.record["support"]["half_side"] == 20
    assert distance[zeros].min() > 21.0
    assert found["source"] == "array" and found["band"] == [8.0, footprint - 2.0]
    assert found["searched"]["support_square"] == 20.5
    assert found["zero_samples"] == np.count_nonzero(zeros) == 10912
    assert found["nearest_zero"] == pytest.approx(distance[zeros].min(), abs=1e-12)
    assert "in the square of the support" in str(stop.value)
    assert "wings" not in stop.value.record

    psf = _padded_run(_padded_declare(path), tmp_path, far_stars, 41)
    reach = psf.record["reach"]
    wings = psf.record["wings"]

    assert reach["source"] == "declared" and reach["band"] == [8.0, 14.0]
    assert reach["zero_samples"] == 0 and reach["nearest_zero"] is None
    assert wings["band"] == [8.0, 14.0]
    assert wings["blend_radii"]["footprint"] == [14.0, 16.0]


def test_a_declared_reach_blends_the_stars_in_out_to_the_corners_of_every_support(
    tmp_path, psf_reference, far_stars, truths
) -> None:
    """The padded file with its reach of 16 px on supports of 33 and 41 px,
    and an effective Moffat file of 2.34 px with stars of 2.8 px and a reach
    at the corners of a support of 33 px.

    A declared reach is a radius: beyond it the profile of the stars replaces
    the file on every support, out to the corners of the square, also where
    the reach reaches the half-side of the support, 16 px on 33 px, whose
    corners hold the taper of the padded file and its zeros. Independent
    answers: (1) a kernel is a function of the offset alone, normalised over
    its support, so the kernels of the padded file on 33 and 41 px are
    proportional at their common offsets: their ratio is constant at every
    phase within 1e-10 relative; on 33 px the corners kept the taper of the
    file when the blend skipped a support of half-side 16 px, a ratio that
    varied there by 1.09 times its mean. (2) The blend is continuous and
    linear in the reach: declared at (h + 1/2) sqrt(2) less and plus 1e-6 px
    and 1e-4 px, h = 16, the corner of the support, the two pairs of kernels
    of the Moffat file differ by at most 1e-9 of their peak for the first
    step, and the second pair by 100 times as much within 1 per cent; a blend
    that stopped at the corners would move the corner pixels by up to 0.97
    of the difference of the stars from the rescaled file, whatever the step.
    """
    path = _write(tmp_path, _padded_values())
    small = _padded_run(_padded_declare(path), tmp_path, far_stars, 33)
    large = _padded_run(_padded_declare(path), tmp_path, far_stars, 41)

    assert small.record["wings"]["blend_radii"]["footprint"] == [14.0, 16.0]
    assert small.record["support"]["half_side"] == 16

    for j in range(SUBPIXEL_FACTOR):
        for i in range(SUBPIXEL_FACTOR):
            ratio = small.cube[j, i] / large.cube[j, i][4:-4, 4:-4]

            assert np.ptp(ratio) <= 1e-10 * ratio.mean(), (j, i)

    effective = psf_reference.with_pixel(psf_reference.moffat(2.34))
    moffat = _write(tmp_path, _file(psf_reference, effective, 4, 33.0), "moffat.fits")
    exact = truths("Moffat 2.8", psf_reference.moffat(2.8), support=129)
    edges = np.arange(8.0, 33.0)
    stars = _star_profile(exact, edges[:-1], edges[1:])
    corner = 16.5 * math.sqrt(2.0)
    changes = {}

    for step in (1.0e-6, 1.0e-4):
        kernels = [
            _run(
                _declare(moffat, 4, pixel_response="box", wings="stars", reach=reach),
                tmp_path,
                star_profile=stars,
                support=33,
            ).cube
            for reach in (corner - step, corner + step)
        ]
        changes[step] = np.abs(kernels[0] - kernels[1]).max() / kernels[0].max()

    assert 0.0 < changes[1.0e-6] <= 1e-9
    assert changes[1.0e-4] / changes[1.0e-6] == pytest.approx(100.0, rel=0.01)


def test_zeros_where_the_kernel_takes_the_file_stop_the_stage(
    tmp_path, far_stars
) -> None:
    """The padded file with a reach declared at 22 px, and a file of the PSF
    of these tests whose model is circular in its square array: times
    ``exp(-((r - 18) / 2)**2)`` beyond 18 px, so that its edge holds 1e-12 of
    its peak, and exactly zero from its r_in, 26.125 px, on, in the corners
    of the array; without a reach.

    Independent answers, from the samples of the files: (1) the padded file
    holds 292 samples exactly equal to zero from 21.855 px to below 22 px,
    within the declared reach, where the kernel takes the file: the stage
    stops and names the largest reach that passes, the nearest of them
    floored to the three decimals of the message, 21.854 px, with which it
    passes; before, the search ended at the reach less 2 px and the kernel
    took the zeros of the padding as the PSF. (2) The circular file on a
    support of 47 px, whose half-side, 23 px, r_in exceeds, so that the
    kernel takes the file over the whole square of the support, out to 33.2
    px in its corners: the count of its samples exactly equal to zero within
    23.5 px of the centre along both axes stops the stage, though none lies
    within r_in; before, the search ended at r_in less 2 px and the file
    passed. The stage names r_in, 26.125 px, the largest reach that the
    array allows, with which it passes. On 33 px, whose square ends at 23.3
    px, inside r_in, it passes without a reach.
    """
    values = _padded_values()
    padded = _write(tmp_path, values)
    side = values.shape[0]
    offsets = (np.arange(side) - side // 2) / FAR_N
    distance = np.hypot(*np.meshgrid(offsets, offsets))
    zeros = (distance >= 8.0) & (distance < 22.0) & (values == 0.0)

    with pytest.raises(PSFStageError, match="Declare a reach of at most") as stop:
        _padded_run(_padded_declare(padded, reach=22.0), tmp_path, far_stars)

    found = stop.value.record["reach"]
    nearest = float(distance[zeros].min())

    allowed = math.floor(nearest * 1.0e3) / 1.0e3

    assert found["source"] == "declared" and found["searched"]["below"] == 22.0
    assert found["zero_samples"] == np.count_nonzero(zeros) == 292
    assert found["nearest_zero"] == pytest.approx(nearest, abs=1e-12)
    assert found["largest_reach"] == allowed == 21.854
    assert "at most 21.854 px" in str(stop.value)

    passed = _padded_run(_padded_declare(padded, reach=allowed), tmp_path, far_stars)

    assert passed.record["reach"]["zero_samples"] == 0

    taper = np.exp(-(np.clip(distance - 18.0, 0.0, None) / 2.0) ** 2)
    circular = np.where(distance < 26.125, _core_and_wing(distance) * taper, 0.0)
    circular /= FAR_N**2
    path = _write(tmp_path, circular, "circular.fits")
    square = (np.abs(offsets)[None, :] <= 23.5) & (np.abs(offsets)[:, None] <= 23.5)
    inside = (distance >= 8.0) & ((distance < 26.125) | square) & (circular == 0.0)

    assert not np.any((distance < 26.125) & (circular == 0.0))
    assert np.count_nonzero(inside) > 0

    with pytest.raises(PSFStageError, match="Declare the file's reach") as stop:
        _padded_run(_padded_declare(path, reach=None), tmp_path, far_stars, 47)

    found = stop.value.record["reach"]

    assert found["searched"]["support_square"] == 23.5
    assert found["zero_samples"] == np.count_nonzero(inside)
    assert found["nearest_zero"] == pytest.approx(
        distance[inside].min(), abs=1e-12
    )
    assert found["nearest_zero"] > 26.125 and found["largest_reach"] == 26.125
    assert "at most 26.125 px" in str(stop.value)

    declared = _padded_run(_padded_declare(path, reach=26.125), tmp_path, far_stars, 47)

    assert declared.record["reach"]["zero_samples"] == 0

    passed = _padded_run(_padded_declare(path, reach=None), tmp_path, far_stars, 33)

    assert passed.record["reach"]["zero_samples"] == 0
    assert passed.record["wings"]["blend_radii"]["footprint"] is None


def _far_file(weight=None, half=60):
    """Return point samples of the PSF of the far-wing tests on an array of
    ``half`` px, ``FAR_N`` per pixel, times ``weight(r)`` when one is given;
    each sample times the area of a sample. At 60 px its edge holds 1e-6 of
    its peak."""
    side = 2 * half * FAR_N + 1
    offsets = (np.arange(side) - side // 2) / FAR_N
    radius = np.hypot(*np.meshgrid(offsets, offsets))
    values = _core_and_wing(radius)

    if weight is not None:
        values = values * weight(radius)

    return values / FAR_N**2


def test_the_wings_follow_the_stars_per_unit_window_flux_of_the_kernel(
    tmp_path, psf_reference, far_profile
) -> None:
    """The padded file, its PSF exact out to its declared reach of 16 px and
    zero from 21.85 px, and the same PSF unpadded on an array of 60 px with
    the same reach, with the profile of stars equal to the PSF, spread over
    its sub-pixel phases, measured in windows of 13 and 24 px, on a support of
    65 px.

    The profile of the stars is per unit flux in their window; the kernel
    takes it per unit flux of its own window, F, which holds the file only
    inside the reach. Independent answers: (1) beyond its declared reach a
    file does not enter the kernel: the padded and the unpadded files give
    the same kernel at every phase within 1e-8 of the peak, the coupling of
    the conversion of the file within the reach to its samples beyond
    (3.3e-10 here), and the same ratio c0 within 1e-7 (3.0e-10); (2) the
    window of the stars does not change the kernel: c0 within 5e-4 (-2.7e-4)
    and the kernels within 2e-4 of the peak (3.2e-5) between the windows of
    13 and 24 px; (3) with stars equal to the PSF, c0 is 1 within 1e-3
    (1.00038 with 24 px, the excess of the profile interpolated linearly
    between the means of its rings) and the light of the zero phase at 8 to
    16 px, the band and the blend, matches the exact effective PSF within
    1e-3 relative (+4.4e-4). The file's own window flux, recorded, holds
    0.98810 of the kernel's in the window of 24 px, the light that the
    padded file lacks beyond its model: normalising the stars by it, as
    before, gave c0 0.98845, the light at 8 to 16 px 1.0 per cent low and
    the two files 1.4e-3 of the peak apart. The zero phase of this centred
    PSF holds the largest window flux of the 121 phases, F_0 within
    rounding, the one computed in closed form and the other at its phase.
    """
    padded = _write(tmp_path, _padded_values(), "padded.fits")
    unpadded = _write(tmp_path, _far_file(), "unpadded.fits")
    profiles = {window: far_profile(window) for window in (13, 24)}
    runs = {
        (name, window): _padded_run(
            _padded_declare(path, reach=16.0), tmp_path, profiles[window]
        )
        for name, path in (("padded", padded), ("unpadded", unpadded))
        for window in (13, 24)
    }
    offsets = np.arange(65) - 32
    distance = np.hypot(*np.meshgrid(offsets, offsets))
    exact = _exact_samples(
        psf_reference, _core_and_wing_transfer(psf_reference), 65, [(0.0, 0.0)]
    )[0]
    band = (distance >= 8.0) & (distance < 16.0)

    def c0(name, window):
        return runs[name, window].record["wings"]["ratio"]["c0"]

    first, second = runs["padded", 24], runs["unpadded", 24]

    assert np.abs(first.cube - second.cube).max() <= 1e-8 * second.cube.max()
    assert abs(c0("padded", 24) - c0("unpadded", 24)) <= 1e-7
    assert abs(c0("padded", 13) - c0("padded", 24)) <= 5e-4
    assert (
        np.abs(runs["padded", 13].cube - first.cube).max() <= 2e-4 * first.cube.max()
    )
    assert abs(c0("padded", 24) - 1.0) <= 1e-3
    assert abs(first.cube[5, 5][band].sum() / exact[band].sum() - 1.0) <= 1e-3

    flux = first.record["wings"]["window_flux"]

    assert flux["file_share"] == pytest.approx(flux["file"] / flux["kernel"])
    assert 0.98 < flux["file_share"] < 0.99
    assert flux["kernel"] == pytest.approx(flux["phases"][1], rel=1e-12)
    assert flux["phases"][0] < flux["kernel"]


def test_a_file_with_wrong_wings_is_rescaled_to_the_stars(
    tmp_path, psf_reference, far_profile
) -> None:
    """A file of the PSF of the far-wing tests whose light beyond 8 px is 0.9
    of the truth, the PSF times ``1 - 0.1 b1(r)``, ``b1`` the blend of the
    core into the wings from 6 to 8 px, unpadded on an array of 60 px and
    without a reach, with stars equal to the PSF in windows of 13 and 24 px,
    on 65 px.

    Independent answer: the stars hold 1 / 0.9 of the file's light where
    both hold their wings, so c0 = 1.11111 within 1e-3 relative (+1.1e-4 and
    +5.4e-5 here), and the light of the zero phase at 8 to 16 px matches the
    exact effective PSF within 2e-3 relative (+4.2e-4): the stars are taken
    per unit window flux of the kernel, which holds their wings, not of the
    file, which holds the wrong ones; normalised by the file's window flux,
    as before, c0 was 1.1009 and 1.0983 and that light 0.8 and 1.0 per cent
    low.
    """
    path = _write(
        tmp_path,
        _far_file(lambda r: 1.0 - 0.1 * np.clip((r - 6.0) / 2.0, 0.0, 1.0)),
        "wrong.fits",
    )
    offsets = np.arange(65) - 32
    distance = np.hypot(*np.meshgrid(offsets, offsets))
    exact = _exact_samples(
        psf_reference, _core_and_wing_transfer(psf_reference), 65, [(0.0, 0.0)]
    )[0]
    band = (distance >= 8.0) & (distance < 16.0)

    for window in (13, 24):
        psf = _padded_run(
            _padded_declare(path, reach=None),
            tmp_path,
            far_profile(window),
        )
        c0 = psf.record["wings"]["ratio"]["c0"]

        assert abs(0.9 * c0 - 1.0) <= 1e-3, (window, c0)
        assert abs(psf.cube[5, 5][band].sum() / exact[band].sum() - 1.0) <= 2e-3


RANDOM_PHASE_PSF = ((0.75, 2.5), (0.25, 12.0))
"""The PSF of the tests of stars at random phases: the share of the flux and
the FWHM, in pixels, of each of its two Gaussians, a core and a broad wing.
It holds no light that counts beyond 40 px, where the stars measure their
sky."""


def _two_gaussians(x, y):
    """Return the effective PSF of the tests of stars at random phases at the
    offsets ``(x, y)`` from its centre: each Gaussian integrated over the
    square pixel, the product along the two axes of the differences of the
    normal integral at the edges of the pixel."""
    total = 0.0

    for share, fwhm in RANDOM_PHASE_PSF:
        sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        along_x = ndtr((x + 0.5) / sigma) - ndtr((x - 0.5) / sigma)
        along_y = ndtr((y + 0.5) / sigma) - ndtr((y - 0.5) / sigma)
        total = total + share * along_x * along_y

    return total


def _two_gaussians_file(weight=None, half=60):
    """Return point samples of the optical PSF of the tests of stars at random
    phases, ``FAR_N`` per pixel, on an array of ``half`` px, times
    ``weight(r)`` when one is given; each sample times the area of a
    sample."""
    side = 2 * half * FAR_N + 1
    offsets = (np.arange(side) - side // 2) / FAR_N
    radius = np.hypot(*np.meshgrid(offsets, offsets))
    values = 0.0

    for share, fwhm in RANDOM_PHASE_PSF:
        sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        values = values + share * np.exp(-(radius**2) / (2.0 * sigma**2)) / (
            2.0 * math.pi * sigma**2
        )

    if weight is not None:
        values = values * weight(radius)

    return values / FAR_N**2


def _two_gaussians_annuli(inner, outer):
    """Return the means of the effective PSF of the tests of stars at random
    phases over the annuli from ``inner`` to ``outer`` px, by the trapezoidal
    rule in radius (401 points) and in angle (720 points) of its closed
    form."""
    angle = np.linspace(0.0, 2.0 * math.pi, 721)[:-1]
    means = []

    for low, high in zip(inner, outer):
        radius = np.linspace(low, high, 401)
        values = _two_gaussians(
            radius[None, :] * np.cos(angle)[:, None],
            radius[None, :] * np.sin(angle)[:, None],
        )
        means.append(
            trapezoid(values.mean(axis=0) * radius, radius) / ((high**2 - low**2) / 2)
        )

    return np.array(means)


def _stars_at_random_phases(phases, cell=129):
    """Return an image of stars of the PSF of the tests of stars at random
    phases, of flux 1000, one in each cell of ``cell`` px, eight cells to a
    row, at the given sub-pixel phases, with its segmentation and the stars
    as the selection holds them; a white noise of 1e-9 gives their sky rings
    a noise. The phase of a star is the offset of its nearest pixel from its
    centre."""
    columns = 8
    image = np.zeros((-(-len(phases) // columns) * cell, columns * cell))
    labels = np.zeros(image.shape, dtype=np.int64)
    offsets = np.arange(cell, dtype=float)
    stars = []

    for index, (phase_x, phase_y) in enumerate(phases):
        x, y = cell // 2 - phase_x, cell // 2 - phase_y
        dx, dy = offsets[None, :] - x, offsets[:, None] - y
        top, left = (index // columns) * cell, (index % columns) * cell
        image[top : top + cell, left : left + cell] = 1000.0 * _two_gaussians(dx, dy)
        labels[top : top + cell, left : left + cell] = np.where(
            np.hypot(dx, dy) < 15.0, index + 1, 0
        )
        stars.append({"label": index + 1, "x": left + x, "y": top + y, "half_size": 24})

    image += np.random.default_rng(3).normal(size=image.shape) * 1e-9

    return image, labels, stars


def test_the_rings_of_a_file_are_its_means_over_their_annuli() -> None:
    """The file's ring means of the ratio of the stars to the file, from the
    121 phases of its cube, against the means of its PSF over the annuli.

    Stars spread evenly over the sub-pixel phases see the effective PSF over
    the whole annulus of each ring. The cube is the effective PSF of the tests
    of stars at random phases, in closed form, at the 121 phases on 65 px.
    Independent answer: its mean over each annulus, rings of 1 px from 8 to
    20 px and of 2 px to 24 px, by the trapezoidal rule in radius (401
    points) and in angle (720 points) of the closed form: the ring means
    match within 3e-4 relative (2.9e-4 at 22 to 24 px, 1.9e-4 or less out to
    20 px). The pixels of the 121 phases taken whole, a lattice of 1/11 px
    that holds the centre, give means 1.4e-3 to 2.6e-3 too high, and the
    zero phase alone 4 to 9 per cent too high at 8 to 14 px.
    """
    offsets = np.arange(65, dtype=float) - 32.0
    cube = np.array(
        [
            [
                _two_gaussians(
                    offsets[None, :] + PHASES[i], offsets[:, None] + PHASES[j]
                )
                for i in range(SUBPIXEL_FACTOR)
            ]
            for j in range(SUBPIXEL_FACTOR)
        ]
    )
    edges = np.concatenate([np.arange(8.0, 21.0), [22.0, 24.0]])
    inner, outer = edges[:-1], edges[1:]
    means, weights = from_file._annulus_means(
        cube, inner, outer, np.ones((SUBPIXEL_FACTOR, SUBPIXEL_FACTOR))
    )

    assert np.all(weights > 0.0)
    assert np.abs(means / _two_gaussians_annuli(inner, outer) - 1.0).max() <= 3e-4


def test_the_rings_of_the_ratio_lie_inside_the_square_of_the_support() -> None:
    """The ratio of the stars to a file on a support of 33 px, whose square
    the 121 phases sample out to 16.5 px from the centre along the axes.

    The cube is the effective PSF of the tests of stars at random phases at the
    121 phases on 33 px, each phase of unit sum, and the file covers the
    support. The stars give its means over the annuli of rings of 1 px from 8
    to 24 px, from its closed form, times the mean over the phases of the
    inverse of its flux in the window of half-size 13 px, with errors of 1 %.
    A ring that ends beyond 16.5 px loses the outer part of its annulus where
    the support cuts it, and its mean comes out too high: the ring from 16 to
    17 px moved c0 by -2.6e-3 and c1 by -1.6e-2. Independent answers: the
    rings of the ratio end within 16.5 px, c0 = 1 within 3e-4 (+3.7e-5 here)
    and c1 = 0 within 1e-3 (-1.7e-4).
    """
    offsets = np.arange(33, dtype=float) - 16.0
    exact = np.array(
        [
            [
                _two_gaussians(
                    offsets[None, :] + PHASES[i], offsets[:, None] + PHASES[j]
                )
                for i in range(SUBPIXEL_FACTOR)
            ]
            for j in range(SUBPIXEL_FACTOR)
        ]
    )
    windows = exact[:, :, 3:30, 3:30].sum(axis=(-2, -1))
    edges = np.arange(8.0, 25.0)
    inner, outer = edges[:-1], edges[1:]
    value = _two_gaussians_annuli(inner, outer) * np.mean(1.0 / windows)
    profile = StarProfile(
        radius=(2.0 / 3.0) * (outer**3 - inner**3) / (outer**2 - inner**2),
        value=value,
        error=0.01 * value,
        window_half_size=13,
        correlation_factor=1.0,
        n_stars=20,
        inner=inner,
        outer=outer,
    )

    _, record = wings_from_stars(
        exact / exact.sum(axis=(-2, -1), keepdims=True),
        profile,
        footprint_radius=40.0,
    )

    assert profile.outer[record["rings_used"]].max() <= 16.5
    assert abs(record["ratio"]["c0"] - 1.0) <= 3e-4
    assert abs(record["ratio"]["c1"]) <= 1e-3


def test_stars_at_random_phases_give_the_ratio_of_their_psf_to_the_file(
    tmp_path,
) -> None:
    """Noiseless stars at random sub-pixel phases, measured as the way from
    the stars measures them, and files of their PSF.

    The PSF of the tests of stars at random phases; 64 stars, each at a phase
    drawn uniformly in its own cell of an 8 x 8 grid of the pixel (seed 5),
    drawn exactly from the closed form of the effective PSF; their profile
    from ``star_profile``, sky ring at 40 to 60 px, in windows of 24 and 10
    px, the sigma clipping of its rings left on, which does not act on this
    circular PSF (it moves c0 by 4e-6). Two files of point samples of the
    PSF, 4 per pixel, on 60 px, so that no reach is blended in the windows:
    the PSF itself, and the PSF times ``1 - 0.1 b1(r)``, ``b1`` the blend of
    the core into the wings from 6 to 8 px, whose light beyond 8 px is 0.9
    times the stars'. Independent answers: c0 = 1 and 1 / 0.9 within 2e-3
    relative (+5.9e-5 and -5.0e-4 here; at most 1.0e-3 and 1.4e-3 over the
    seeds 0 to 9), and c0 the same in both windows within 3e-4 (1.7e-4 and
    1.7e-4). Divided by the ring means of the zero phase of the file alone,
    as before, c0 came out 5.1 and 5.2 per cent low and 1.6e-3 and 1.7e-3
    apart between the windows.
    """
    rng = np.random.default_rng(5)
    cells = np.array([(a, b) for b in range(8) for a in range(8)], dtype=float)
    image, labels, stars = _stars_at_random_phases(
        (cells + rng.uniform(size=cells.shape)) / 8.0 - 0.5
    )
    settings = StarsBuildSettings(
        support=65,
        gain=None,
        source_variance_absent=True,
        noise_correlation=None,
        floor_bootstrap=0,
        sky_inner_radius=40.0,
        sky_outer_radius=60.0,
    )
    profiles = {
        window: star_profile(
            image,
            stars,
            labels=labels,
            excluded=np.zeros(image.shape, dtype=bool),
            half=window,
            settings=settings,
        )
        for window in (24, 10)
    }
    wrong = _two_gaussians_file(lambda r: 1.0 - 0.1 * np.clip((r - 6.0) / 2.0, 0, 1))
    files = {
        1.0: _write(tmp_path, _two_gaussians_file(), "exact.fits"),
        1.0 / 0.9: _write(tmp_path, wrong, "wrong.fits"),
    }

    for truth, path in files.items():
        c0 = {
            window: _run(
                _declare(path, FAR_N, wings="stars", pixel_scale=FAR_SCALE / FAR_N),
                tmp_path,
                image_pixel_scale=FAR_SCALE,
                support=65,
                star_profile=profiles[window],
            ).record["wings"]["ratio"]["c0"]
            for window in (24, 10)
        }

        assert abs(c0[24] / truth - 1.0) <= 2e-3, (truth, c0)
        assert abs(c0[10] - c0[24]) <= 3e-4, (truth, c0)


def test_a_far_wing_leaves_the_kernel_inside_its_blend_unchanged(
    tmp_path, far_profile
) -> None:
    """The padded file with its reach of 16 px and stars equal to the PSF in a
    window of 24 px, on 65 px, with and without the far wing of its table
    from 20 px.

    The far wing takes the profile of the stars only out to 20.5 px, but the
    window flux of the kernel takes it out to its last ring, as without a
    far wing: the window of 24 px reaches 34 px. Independent answer: inside
    the blend of the far wing, at distances ``|k + p|`` below 18 px, the far
    wing only scales the kernel, so both kernels, normalised there, are equal
    at every phase within 1e-10 relative to their peak (3.2e-16 here). A
    window flux taken over the profile cut at 20.5 px would leave out the
    light of the stars beyond it in the window and move the kernel there.
    """
    path = _write(tmp_path, _padded_values())
    profile = far_profile(24)
    alone = _padded_run(_padded_declare(path), tmp_path, profile)
    far = _padded_run(_padded_declare(path, far_wing=_far_wing()), tmp_path, profile)
    offsets = np.arange(65) - 32

    assert far.record["wings"]["profile_end"] == FAR_START + FAR_WING_RING
    assert alone.record["wings"]["profile_end"] is None
    assert far.record["wings"]["profile_ends"]["kernel_zero_beyond"] is None
    assert alone.record["wings"]["profile_ends"]["kernel_zero_beyond"] == 64.0

    for j in range(SUBPIXEL_FACTOR):
        for i in range(SUBPIXEL_FACTOR):
            shifted = np.hypot(
                offsets[None, :] + PHASES[i], offsets[:, None] + PHASES[j]
            )
            inside = shifted < FAR_START - FAR_WING_BLEND
            first = far.cube[j, i][inside] / far.cube[j, i][inside].sum()
            second = alone.cube[j, i][inside] / alone.cube[j, i][inside].sum()

            assert np.abs(first - second).max() <= 1e-10 * second.max(), (j, i)


def test_the_band_and_the_blend_move_with_the_reach(psf_reference, truths) -> None:
    """``wings_from_stars`` on the exact cube of a Moffat profile of 2.34 px,
    given a footprint of 40 px, with the profile of the stars in rings of 1
    px from 8 to 31 px.

    With the reach declared at 14 and at 20 px, the band of the ratio ends at
    12 and 18 px and holds the rings that end within it, and the profile of
    the stars is blended in from 12 to 14 and from 18 to 20 px. Independent
    answers: the edges of the rings, and, from the reach on, the zero phase
    equal to the profile of the stars interpolated linearly in radius, zero
    beyond its last ring, times the flux of that zero phase in the window of
    the stars, within 1e-12 relative: beyond the reach the kernel follows the
    profile of the stars per unit window flux of the kernel itself. Without a
    reach the band ends at 38 px and nothing is blended at 40 px, beyond the
    half-side of the support.
    """
    exact = np.array(truths("Moffat 2.34", psf_reference.moffat(2.34), support=65))
    edges = np.arange(8.0, 32.0)
    profile = _star_profile(exact, edges[:-1], edges[1:])
    half = exact.shape[-1] // 2
    offsets = np.arange(exact.shape[-1]) - half
    distance = np.hypot(*np.meshgrid(offsets, offsets))
    window = slice(half - 13, half + 14)
    stars = np.where(
        distance < 31.0, np.interp(distance, profile.radius, profile.value), 0.0
    )

    for reach in (14.0, 20.0):
        cube, record = wings_from_stars(
            exact, profile, footprint_radius=40.0, reach=reach
        )
        beyond = distance >= reach
        expected = stars[beyond] * float(cube[5, 5][window, window].sum())

        assert record["reach"] == reach and record["reach_source"] == "declared"
        assert record["footprint_radius"] == 40.0
        assert record["band"] == [8.0, reach - 2.0]
        assert record["blend_radii"]["footprint"] == [reach - 2.0, reach]
        assert record["rings_used"] == np.flatnonzero(
            profile.outer <= reach - 2.0
        ).tolist()
        assert np.allclose(cube[5, 5][beyond], expected, rtol=1e-12, atol=0.0)

        # The kernel ends where the profile of the stars ends, at its last
        # ring edge, 31 px.
        ends = record["profile_ends"]

        assert ends["radius"] == ends["kernel_zero_beyond"] == 31.0
        assert cube[5, 5][distance >= 31.0].max() == 0.0
        assert cube[5, 5][(distance >= 30.0) & (distance < 31.0)].min() > 0.0
        assert ends["support_share_beyond"] == (
            np.count_nonzero(distance > 31.0) / distance.size
        )

    _, plain = wings_from_stars(exact, profile, footprint_radius=40.0)

    assert plain["reach"] == 40.0 and plain["reach_source"] == "array"
    assert plain["band"] == [8.0, 38.0]
    assert plain["blend_radii"]["footprint"] is None
    assert plain["rings_used"] == list(range(len(edges) - 1))
    assert plain["profile_ends"]["kernel_zero_beyond"] is None


def test_a_window_flux_that_cannot_be_found_or_a_short_profile_stops(
    psf_reference, truths
) -> None:
    # A profile of the stars whose rings beyond 12 px hold 2200 times the
    # light of the PSF, beyond the band of the ratio of a reach of 14 px,
    # puts more than all of the window's light beyond the core: the window
    # flux of the kernel cannot be found, and the stage stops with its
    # numbers. A profile that ends at 18 px, inside the farthest
    # pixel of a window of half-size 13, 19.09 px, would leave light of the
    # stars out of that flux: the stage stops before.
    exact = np.array(truths("Moffat 2.34", psf_reference.moffat(2.34), support=65))
    edges = np.arange(8.0, 32.0)
    profile = _star_profile(exact, edges[:-1], edges[1:])
    swollen = StarProfile(
        radius=profile.radius,
        value=np.where(profile.radius > 12.0, 2.2e3, 1.0) * profile.value,
        error=profile.error,
        window_half_size=profile.window_half_size,
        correlation_factor=profile.correlation_factor,
        n_stars=profile.n_stars,
        inner=profile.inner,
        outer=profile.outer,
    )

    with pytest.raises(PSFStageError, match="window flux of the kernel") as stop:
        wings_from_stars(exact, swollen, footprint_radius=40.0, reach=14.0)

    assert stop.value.record["window_flux"]["denominator"] <= 0.0

    short = _star_profile(exact, edges[:10], edges[1:11])

    assert short.outer[-1] == 18.0

    with pytest.raises(PSFStageError, match="inside the farthest pixel"):
        wings_from_stars(exact, short, footprint_radius=40.0, reach=14.0)


def test_a_phase_whose_core_holds_no_light_stops(psf_reference, truths) -> None:
    # The ratio puts each phase on the flux of its core in the window of the
    # stars, (1 - b1) K within 8 px of its centre: a phase whose core holds no
    # light there cannot be compared with the stars, and the stage stops,
    # naming the phase as (x, y), before any division by that flux.
    exact = np.array(truths("Moffat 2.34", psf_reference.moffat(2.34), support=65))
    edges = np.arange(8.0, 32.0)
    profile = _star_profile(exact, edges[:-1], edges[1:])
    offsets = np.arange(65) - 32
    hollow = exact.copy()
    hollow[0, 10][
        np.hypot(offsets[None, :] + PHASES[10], offsets[:, None] + PHASES[0]) < 8.0
    ] = 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        with pytest.raises(PSFStageError, match=r"phase \(\+0\.455, -0\.455\)"):
            wings_from_stars(hollow, profile, footprint_radius=40.0)


def test_a_reach_is_refused_outside_its_range(
    tmp_path, psf_reference, far_stars, truths
) -> None:
    # The reach must exceed 8 + 2 = 10 px, where the band of the ratio has a
    # positive width, apply to the wings of the stars, and lie within the
    # array of the file and the footprint given to wings_from_stars.
    path = _write(tmp_path, _padded_values())

    with pytest.raises(ValueError, match="must exceed .* = 10 px"):
        _padded_declare(path, reach=10.0)

    with pytest.raises(ValueError, match="finite"):
        _padded_declare(path, reach=math.nan)

    with pytest.raises(ValueError, match='only with wings: "stars"'):
        _padded_declare(path, wings="file")

    assert _padded_declare(path, reach=10.5).reach == 10.5

    with pytest.raises(PSFStageError, match="beyond r_in") as stop:
        _padded_run(_padded_declare(path, reach=26.5), tmp_path, far_stars)

    assert stop.value.record["reach"]["value"] == 26.5
    assert stop.value.record["reach"]["footprint_radius"] == 26.125

    exact = np.array(truths("Moffat 2.34", psf_reference.moffat(2.34), support=65))
    profile = _star_profile(exact, np.arange(8.0, 31.0), np.arange(9.0, 32.0))

    for reach in (10.0, 40.5):
        with pytest.raises(ValueError, match="reach of the file must exceed"):
            wings_from_stars(exact, profile, footprint_radius=40.0, reach=reach)


def test_a_far_wing_holds_the_encircled_energy_of_its_table(
    tmp_path, far_stars
) -> None:
    """A far wing from the closed form of the encircled energy of a Gaussian
    core of 2.5 px and a Moffat wing of index 2.5 and 10 px, holding 0.75 and
    0.25 of the flux, on a support of 257 px at 0.03 arcsec per pixel.

    The padded file holds the PSF exactly out to its declared reach, 16 px;
    the stars give it from 8 to 64 px, the reach of a profile measured with
    the settings of the 129 px kernel; the far wing starts at 20 px, 0.6
    arcsec, beyond which lies 1.65 % of the flux within 5.5 arcsec, and
    comes from the table of the encircled energy on 0.1 to 5.5 arcsec,
    normalised there. Independent answers, from the closed form:

    - the encircled energy of the zero phase times the recorded f, its unit
      the flux within 5.5 arcsec, at 1, 2 and 3 arcsec, radii of the table,
      where it equals the closed form. The kernel holds the table's
      encircled energy there in the continuum, so the difference is the
      pixel sum of the far wing in its blend, ``g = b S``, within the radius
      R less its integral: by parts ``g(R) E(R) - int g'(r) E(r) dr``,
      ``E(r) = N(r) - pi r^2`` the lattice discrepancy of the disc of pixel
      centres. The tolerance is the bound ``|g(R) E(R)| + int |g'| |E| dr``,
      which the test computes from its own monotone cubic (PCHIP)
      interpolation of the table on 2e5 radii, plus 10 per cent for that
      quadrature: 2.0e-4, 1.9e-4 and 1.9e-4. It differs by +2.0e-5, -4.2e-6
      and -4.4e-6;
    - f, the share of that flux within the support, against the encircled
      energy within the radius of the disc of the area of the support,
      257 / sqrt(pi) px. The tolerance is the sum of two terms the test
      computes. The corners of the square beyond that disc and the segments
      of the disc beyond the square have the same area, 5980 px^2, and lie
      beyond 128.5 px, so the light of each, and their difference, is at
      most that area times the profile at 128.5 px: 1.4e-5. The kernel holds
      the encircled energy at 20 px in the continuum, and the pixel sums of
      the far wing and of its blend differ from their integrals: the test
      allows for them the size of the step that a disc of pixel centres
      would add at 20 px, its lattice discrepancy, N(20) - 400 pi = 0.363
      px, times the profile there, 6.0e-6. It differs by -8.7e-6;
    - f at every one of the 121 phases below 1, since the whole support
      lies inside 5.5 arcsec, and the largest less the smallest within
      5e-5. Joined in the continuum, f is free of the lattice discrepancy of
      the disc of 20 px, from -6.6 to +9.4 px^2 over the phases, which
      counted on the pixel centres spreads f by 2.6e-4; here it spans
      1.4e-5.
    """
    path = _write(tmp_path, _padded_values())
    support = 257
    psf = _padded_run(
        _padded_declare(path, far_wing=_far_wing()), tmp_path, far_stars, support
    )
    factors = psf.record["far_wing"]["factor"]
    factor = factors["zero_phase"]
    zero = psf.cube[5, 5]
    offsets = np.arange(support) - support // 2
    distance = np.hypot(*np.meshgrid(offsets, offsets))
    reference = _core_and_wing_energy(5.5 / FAR_SCALE)

    slope = PchipInterpolator(*_far_table()).derivative()
    ordered = np.sort(distance.ravel())

    def far(r):
        """Return ``g = b S``, the far wing in its blend, per square pixel."""
        blend = np.clip((r - (FAR_START - FAR_WING_BLEND)) / FAR_WING_BLEND, 0.0, 1.0)
        surface = np.maximum(slope(r * FAR_SCALE), 0.0) * FAR_SCALE

        return blend * surface / (2.0 * math.pi * r)

    for arcsec in (1.0, 2.0, 3.0):
        radius = arcsec / FAR_SCALE
        analytic = _core_and_wing_energy(radius) / reference
        r = np.linspace(FAR_START - FAR_WING_BLEND, radius, 200001)
        lattice = np.searchsorted(ordered, r, side="right") - math.pi * r**2
        g = far(r)
        bound = abs(g[-1] * lattice[-1]) + trapezoid(
            np.abs(np.gradient(g, r)) * np.abs(lattice), r
        )
        error = factor * zero[distance <= radius].sum() - analytic

        assert bound < 2.5e-4, (arcsec, bound)
        assert abs(error) <= 1.1 * bound, (arcsec, error, bound)

    side = support / 2.0
    equal = support / math.sqrt(math.pi)
    segments = 4.0 * (
        equal**2 * math.acos(side / equal) - side * math.sqrt(equal**2 - side**2)
    )
    shape = segments * _core_and_wing(side) / reference
    lattice = abs(np.count_nonzero(distance <= FAR_START) - math.pi * FAR_START**2)
    pixels = lattice * _core_and_wing(FAR_START) / reference
    analytic = _core_and_wing_energy(equal) / reference

    assert 1.0 - _core_and_wing_energy(FAR_START) / reference > 0.016
    assert abs(factor - analytic) <= shape + pixels
    assert math.hypot(side, side) * FAR_SCALE < 5.5
    assert factors["smallest"] <= factor <= factors["largest"] < 1.0
    assert factors["largest"] - factors["smallest"] <= 5e-5


def test_the_far_wing_is_recorded_and_warns_where_it_disagrees(
    tmp_path, far_stars
) -> None:
    """The padded file with the far wing of its own encircled energy, and with
    a table whose light beyond each radius is twice as large, on a support of
    65 px.

    Independent answers, from the test's own monotone cubic (PCHIP)
    interpolation EE of the table, in arcsec, and its far wing S(d) =
    EE'(d) / (2 pi d) per square pixel:

    - the light that the kernel keeps inside the far wing, f times the sum
      of the zero phase less the sum of b S, b the blend from 18 to 20 px,
      equals the mean of EE over the blend, from its integral by
      Gauss-Legendre quadrature, within 1e-12;
    - the kernel holds within 20 px, in units of the reference flux (f times
      the sum of the zero phase there), the encircled energy of the table at
      0.6 arcsec, a radius of the table, exactly in the continuum. Its pixel
      sum differs by the pixel sum of b S within 20 px less its integral,
      which by parts is S(20) E(20) - int_18^20 (b S)'(r) E(r) dr, E(r) =
      N(r) - pi r^2 the lattice discrepancy of the disc of pixel centres of
      radius r: the step of b S at 20 px, and the rise of b. The test allows
      the size of the step, S(20) = 1.63e-5 per square pixel times E(20) =
      1257 - 400 pi = 0.363 px^2, 5.9e-6; the rise adds -7.1e-6 here, and
      the pixel sum differs by -1.2e-6;
    - at the phases (5/11, -5/11) and (-5/11, 5/11), beyond 20.5 px, the
      kernel is S at the distance |k + p| of the layout of the cube, over f:
      its ratio to S is constant within 1e-12 relative;
    - the far wing beyond 20 px, the zero phase times f, against the closed
      form of the profile within 3 %: PCHIP's derivative of the table,
      sampled every 0.1 arcsec, puts it 1.4 % below to 0.7 % above there.

    Its own table meets the kernel inside its start within the limit of 0.25
    (mismatch +0.028), and the light beyond the support, 1 - f = 3.4e-3,
    stays below 0.005: no warning. The table of twice the light meets it at
    half its surface brightness (mismatch -0.496) and puts 6.8e-3 beyond the
    support: two warnings, with the numbers, and one limitation.
    """
    path = _write(tmp_path, _padded_values())
    psf = _padded_run(_padded_declare(path, far_wing=_far_wing()), tmp_path, far_stars)
    record = psf.record["far_wing"]
    factor = record["factor"]["zero_phase"]
    half = 32
    offsets = np.arange(2 * half + 1) - half
    distance = np.hypot(*np.meshgrid(offsets, offsets))
    zero = psf.cube[5, 5]
    radius, energy = _far_table()
    far = (distance > FAR_START) & (distance <= half)
    reference = _core_and_wing_energy(5.5 / FAR_SCALE)
    profile = _core_and_wing(distance[far]) / reference
    curve = PchipInterpolator(radius, energy)
    slope = curve.derivative()

    def surface(d):
        """Return the far wing of the table at ``d`` px, per square pixel."""
        return slope(d * FAR_SCALE) * FAR_SCALE / (2.0 * math.pi * d)

    low, high = (FAR_START - FAR_WING_BLEND) * FAR_SCALE, FAR_START * FAR_SCALE
    nodes, weights = np.polynomial.legendre.leggauss(4)
    points = 0.5 * (high - low) * nodes + 0.5 * (high + low)
    mean = 0.5 * float(weights @ curve(points))
    blend = np.clip(
        (distance - (FAR_START - FAR_WING_BLEND)) / FAR_WING_BLEND, 0.0, 1.0
    )
    outer = blend > 0.0
    inside = distance <= FAR_START
    lattice = abs(np.count_nonzero(inside) - math.pi * FAR_START**2)

    assert record["declaration"] == psf.record["declarations"]["far_wing"]
    assert record["start"] == FAR_START and record["image_pixel_scale"] == FAR_SCALE
    assert record["blend"]["start"] == FAR_START - FAR_WING_BLEND
    assert record["blend"]["width"] == FAR_WING_BLEND == 2.0
    # The blend, 0.54 to 0.6 arcsec, lies on the cubic of the interpolation
    # between the radii 0.5 and 0.6 of the table, which four Gauss-Legendre
    # nodes integrate exactly.
    assert radius[4] == 0.5 and radius[5] == 0.6
    assert 0.5 < low < high == pytest.approx(0.6, abs=1e-15)
    assert record["encircled_energy_at_start"] == pytest.approx(energy[5], abs=1e-15)
    assert record["encircled_energy_over_blend"] == pytest.approx(mean, abs=1e-13)
    assert factor * zero.sum() - (blend[outer] * surface(distance[outer])).sum() == (
        pytest.approx(mean, abs=1e-12)
    )
    assert np.count_nonzero(inside) == 1257
    assert abs(factor * zero[inside].sum() - energy[5]) <= lattice * surface(FAR_START)

    for j, i in ((0, 10), (10, 0)):
        shifted = np.hypot(offsets[None, :] + PHASES[i], offsets[:, None] + PHASES[j])
        beyond = shifted > FAR_START + FAR_WING_RING
        ratio = psf.cube[j, i][beyond] / surface(shifted[beyond])

        assert np.ptp(ratio) <= 1e-12 * ratio.mean(), (j, i)

    assert np.abs(factor * zero[far] / profile - 1.0).max() <= 0.03
    assert record["amplitudes"]["ring"] == [
        FAR_START - FAR_WING_RING,
        FAR_START + FAR_WING_RING,
    ]
    assert record["mismatch"] == pytest.approx(
        record["amplitudes"]["inner"] / record["amplitudes"]["far"] - 1.0
    )
    assert abs(record["mismatch"]) <= FAR_WING_MISMATCH_LIMIT == 0.25
    assert (
        record["factor"]["smallest"] <= factor <= record["factor"]["largest"]
    )
    assert record["alpha"]["smallest"] > 0.0
    assert record["light_beyond_support"] == pytest.approx(1.0 - factor, abs=1e-15)
    assert 0.0 < record["light_beyond_support"] < MISSING_LIGHT_LIMIT
    assert sorted(record["encircled_energy"]) == ["20", "64", "8"]
    assert record["encircled_energy"]["64"] == pytest.approx(1.0, abs=1e-12)
    assert record["alternative"] is None
    assert psf.record["wings"]["profile_end"] == FAR_START + FAR_WING_RING
    assert psf.warnings == () and psf.record["limitations"] == []

    doubled = _padded_run(
        _padded_declare(path, far_wing=_far_wing(2.0)), tmp_path, far_stars
    )
    record = doubled.record["far_wing"]
    mismatch, beyond = record["mismatch"], record["light_beyond_support"]
    (limitation,) = doubled.record["limitations"]

    assert -0.6 < mismatch < -FAR_WING_MISMATCH_LIMIT
    assert beyond > MISSING_LIGHT_LIMIT
    assert len(doubled.warnings) == 2
    assert f"{mismatch:+.3f}" in doubled.warnings[0]
    assert f"{beyond:.2e}" in doubled.warnings[1]
    assert limitation["reason"] == "light beyond the support"
    assert limitation["light_beyond_support"] == beyond
    assert limitation["far_wing_factor"] == record["factor"]["zero_phase"]


def test_the_alternative_table_is_recorded_beside_the_far_wing(
    tmp_path, far_stars
) -> None:
    """The padded file with the far wing of its own encircled energy and, as
    an alternative, the table of twice the light beyond each radius.

    Independent answers: the product made with the alternative table as its
    far wing. The alternative changes the record and the identity, not the
    cube nor the warnings; its factor, alpha, amplitudes, mismatch and
    encircled energy equal those of that product; the flux convention keeps
    the factor of each table.
    """
    path = _write(tmp_path, _padded_values())
    alternative = _alternative(2.0)
    both = _padded_run(
        _padded_declare(path, far_wing=_far_wing(alternative=alternative)),
        tmp_path,
        far_stars,
    )
    alone = _padded_run(
        _padded_declare(path, far_wing=_far_wing()), tmp_path, far_stars
    )
    other = _padded_run(
        _padded_declare(path, far_wing=_far_wing(2.0)), tmp_path, far_stars
    )
    recorded = both.record["far_wing"]["alternative"]
    expected = other.record["far_wing"]
    convention = both.record["flux_convention"]

    assert np.array_equal(both.cube, alone.cube)
    assert both.warnings == alone.warnings
    assert both.identity != alone.identity
    assert recorded["source"] == alternative["source"]

    for key in (
        "factor",
        "alpha",
        "amplitudes",
        "mismatch",
        "encircled_energy",
        "encircled_energy_at_start",
        "encircled_energy_over_blend",
    ):
        assert recorded[key] == expected[key], key

    assert convention["factor"] == alone.record["far_wing"]["factor"]["zero_phase"]
    assert convention["factor_alternative"] == expected["factor"]["zero_phase"]
    assert alone.record["flux_convention"]["factor_alternative"] is None


def test_the_cube_of_the_alternative_far_wing_is_kept_by_its_digest(
    tmp_path, far_stars
) -> None:
    """The padded file with the far wing of its own table and an alternative
    of twice its light beyond each radius, the far wing starting at 15 px, so
    that its blend, from 13 to 15 px, overlaps the blend of the stars into
    the file at its reach, from 14 to 16 px.

    Independent answers: (1) the same declaration with the two tables swapped
    makes the cube of the alternative: its SHA-256 equals the digest that the
    first records for the alternative, and the other way round; (2) with the
    blends overlapping, the light that the kernel keeps inside the far wing,
    f times the sum of the zero phase less the sum of ``b S``, equals the
    mean of the encircled energy of the table over the blend of the far
    wing, from the test's own monotone cubic (PCHIP) interpolation integrated
    by Gauss-Legendre quadrature on each of its cubic pieces, within 1e-12.
    """
    path = _write(tmp_path, _padded_values())
    start = 15.0
    radius, energy = _far_table()
    main = _far_wing(start_px=start, alternative=_alternative(2.0))
    swapped = {
        **_far_wing(start_px=start),
        **_alternative(2.0),
        "alternative": {
            "radius_arcsec": radius,
            "encircled_energy": energy,
            "normalised_at_arcsec": 5.5,
            "source": FAR_SOURCE,
        },
    }
    first = _padded_run(_padded_declare(path, far_wing=main), tmp_path, far_stars)
    second = _padded_run(_padded_declare(path, far_wing=swapped), tmp_path, far_stars)

    assert first.record["wings"]["blend_radii"]["footprint"] == [14.0, 16.0]
    assert first.record["far_wing"]["blend"]["start"] == 13.0
    assert array_sha256(second.cube) == (
        first.record["far_wing"]["alternative"]["cube_sha256"]
    )
    assert array_sha256(first.cube) == (
        second.record["far_wing"]["alternative"]["cube_sha256"]
    )
    assert array_sha256(first.cube) != array_sha256(second.cube)

    curve = PchipInterpolator(radius, energy)
    slope = curve.derivative()
    low, high = (start - FAR_WING_BLEND) * FAR_SCALE, start * FAR_SCALE
    cuts = [low, *[value for value in radius if low < value < high], high]
    nodes, weights = np.polynomial.legendre.leggauss(4)
    integral = 0.0

    for left, right in zip(cuts[:-1], cuts[1:], strict=True):
        points = 0.5 * (right - left) * nodes + 0.5 * (right + left)
        integral += 0.5 * (right - left) * float(weights @ curve(points))

    mean = integral / (high - low)
    half = 32
    offsets = np.arange(2 * half + 1) - half
    distance = np.hypot(*np.meshgrid(offsets, offsets))
    blend = np.clip((distance - (start - FAR_WING_BLEND)) / FAR_WING_BLEND, 0.0, 1.0)
    outer = blend > 0.0
    surface = slope(distance[outer] * FAR_SCALE) * FAR_SCALE / (
        2.0 * math.pi * distance[outer]
    )
    factor = first.record["far_wing"]["factor"]["zero_phase"]

    assert cuts == pytest.approx([0.39, 0.4, 0.45], abs=1e-15)
    assert factor * first.cube[5, 5].sum() - (blend[outer] * surface).sum() == (
        pytest.approx(mean, abs=1e-12)
    )
    assert first.record["far_wing"]["encircled_energy_over_blend"] == (
        pytest.approx(mean, abs=1e-13)
    )


def test_a_far_wing_is_refused_where_it_cannot_be_built(
    tmp_path, psf_reference, far_stars, truths
) -> None:
    # A far wing needs the wings of the stars, no declared reference of the
    # flux, a table that is a share of the flux in its reference aperture,
    # a start beyond the band of the ratio and inside the support, a profile
    # of the stars that reaches 0.5 px beyond it, and a table that covers its
    # blend and ends beyond it.
    path = _write(tmp_path, _padded_values())
    reference = {"aperture_arcsec": 5.5, "share_within_support": 0.99, "source": "x"}
    radius, energy = _far_table()
    declared = {
        'only with wings: "stars"': {"wings": "file", "reach": None},
        "declared together": {"flux_reference": reference},
    }

    for words, changes in declared.items():
        with pytest.raises(ValueError, match=words):
            _padded_declare(path, far_wing=_far_wing(), **changes)

    elsewhere = {
        "radius_arcsec": radius[:-1],
        "encircled_energy": [value / energy[-2] for value in energy[:-1]],
        "normalised_at_arcsec": radius[-2],
        "source": FAR_SOURCE,
    }
    tables = {
        "increase strictly": {"radius_arcsec": [0.2, 0.1, *radius[2:]]},
        r"lie in \(0, 1\]": {"encircled_energy": [1.2, *energy[1:]]},
        "must not decrease": {"encircled_energy": [energy[1], energy[0], *energy[2:]]},
        "exactly 1": {"normalised_at_arcsec": radius[-2]},
        "holds 2 values": {"encircled_energy": energy[:2]},
        "unknown fields": {"radius_px": [1.0]},
        "same reference aperture": {"alternative": elsewhere},
        "not beyond the outer edge": {"start_px": 14.0},
        "must not be empty": {"source": " "},
        "without a wavelength_reason": {"wavelength_reason": None},
        "Declare one of them": {"wavelength_nm": 812.0},
        "wavelength_reason must not be empty": {"wavelength_reason": "  "},
    }

    assert elsewhere["encircled_energy"][-1] == 1.0

    for words, changes in tables.items():
        with pytest.raises(ValueError, match=words):
            _padded_declare(path, far_wing=_far_wing(**changes))

    missing = _far_wing()
    del missing["wavelength_nm"]

    with pytest.raises(ValueError, match="lacks the fields"):
        _padded_declare(path, far_wing=missing)

    # A wavelength alone, or None with its reason, is declared and recorded.
    given = _padded_declare(
        path, far_wing=_far_wing(wavelength_nm=812.0, wavelength_reason=None)
    ).far_wing
    unstated = _padded_declare(path, far_wing=_far_wing()).far_wing

    assert (given["wavelength_nm"], given["wavelength_reason"]) == (812.0, None)
    assert unstated["wavelength_nm"] is None
    assert unstated["wavelength_reason"] == _far_wing()["wavelength_reason"]

    with pytest.raises(TypeError, match="mapping"):
        _padded_declare(path, far_wing=[radius, energy])

    # The first twelve rings of the stars end at 20 px, short of the ring of
    # the amplitudes, 20.5 px.
    short = StarProfile(
        radius=far_stars.radius[:12],
        value=far_stars.value[:12],
        error=far_stars.error[:12],
        window_half_size=far_stars.window_half_size,
        correlation_factor=far_stars.correlation_factor,
        n_stars=far_stars.n_stars,
        inner=far_stars.inner[:12],
        outer=far_stars.outer[:12],
    )
    arguments = {
        "not inside the half-side of the support": ({}, far_stars, 41),
        r"before 20 \+ 0.5 px": ({}, short, 65),
        "would be extrapolated": (
            {"radius_arcsec": radius[5:], "encircled_energy": energy[5:]},
            far_stars,
            65,
        ),
        "not inside the reference aperture": (
            {
                "radius_arcsec": [0.1, 0.5],
                "encircled_energy": [0.9, 1.0],
                "normalised_at_arcsec": 0.5,
            },
            far_stars,
            65,
        ),
    }

    assert short.outer[-1] == 20.0 and radius[5] == 0.6

    for words, (changes, profile, support) in arguments.items():
        with pytest.raises(ValueError, match=words):
            _padded_run(
                _padded_declare(path, far_wing=_far_wing(**changes)),
                tmp_path,
                profile,
                support,
            )

    # Without a reach, the band of a file whose array reaches 33.125 px ends at
    # 31.125 px, beyond a start of 25 px: the stage stops.
    effective = psf_reference.with_pixel(psf_reference.moffat(2.34))
    moffat = _write(tmp_path, _file(psf_reference, effective, 4, 33.0), "moffat.fits")
    exact = truths("Moffat 2.34", psf_reference.moffat(2.34), support=129)
    edges = np.arange(8.0, 33.0)
    stars = _star_profile(exact, edges[:-1], edges[1:])

    with pytest.raises(PSFStageError, match="not beyond the outer edge") as stop:
        _run(
            _declare(
                moffat,
                4,
                pixel_response="box",
                wings="stars",
                far_wing=_far_wing(start_px=25.0),
            ),
            tmp_path,
            star_profile=stars,
            support=65,
        )

    assert stop.value.record["reach"]["band"] == [8.0, 31.125]


# --- The flux convention --------------------------------------------------------------


NO_REFERENCE = {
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
"""The flux convention of a product without a declared reference aperture."""

APPLIED = (
    "in the reporting: the flux at the reference aperture is the fitted flux "
    "divided by factor"
)
"""How the factor of a flux convention is applied."""


def test_the_flux_convention_of_a_product_is_recorded(
    tmp_path, psf_reference, far_stars
) -> None:
    # Every form of the flux convention holds the same keys. Without a
    # declaration the fitted flux is the flux within the support and every
    # value is None but the words; a declared reference aperture, checked
    # first, gives its share within the support as the factor, declared; a
    # far wing gives the share of the flux in its reference aperture within
    # the support at the zero phase; both are applied in the same way.
    path = _write(tmp_path, _small_gaussian(psf_reference))
    reference = {
        "aperture_arcsec": 5.0,
        "share_within_support": 0.99,
        "source": "the reference aperture of the tests",
    }
    plain = _run(_declare(path, 2), tmp_path)
    declared = _run(_declare(path, 2, flux_reference=reference), tmp_path)

    assert plain.record["flux_convention"] == NO_REFERENCE
    assert declared.record["flux_convention"] == {
        "reference_aperture_arcsec": 5.0,
        "source": "the reference aperture of the tests",
        "factor": 0.99,
        "factor_alternative": None,
        "applied": APPLIED,
        "declared": True,
    }
    assert declared.record["declarations"]["flux_reference"] == reference
    assert declared.identity != plain.identity
    assert np.array_equal(declared.cube, plain.cube)

    refused = {
        r"lie in \(0, 1\]": [
            {"share_within_support": 0.0},
            {"share_within_support": 1.01},
        ],
        "must not be empty": [{"source": ""}],
        "positive finite": [{"aperture_arcsec": -1.0}],
        "unknown fields": [{"radius": 1.0}],
    }

    for words, cases in refused.items():
        for changes in cases:
            with pytest.raises(ValueError, match=words):
                _declare(path, 2, flux_reference={**reference, **changes})

    with pytest.raises(TypeError, match="mapping"):
        _declare(path, 2, flux_reference=0.99)

    padded = _write(tmp_path, _padded_values(), "padded.fits")
    far = _padded_run(
        _padded_declare(padded, far_wing=_far_wing()), tmp_path, far_stars
    )

    assert far.record["flux_convention"] == {
        "reference_aperture_arcsec": 5.5,
        "source": FAR_SOURCE,
        "factor": far.record["far_wing"]["factor"]["zero_phase"],
        "factor_alternative": None,
        "applied": APPLIED,
        "declared": False,
    }
    assert from_file.FLUX_APPLIED == APPLIED


# --- The identity and the resampling --------------------------------------------------


def test_the_identity_follows_the_file_and_the_declarations(
    tmp_path, psf_reference, truths, monkeypatch
) -> None:
    values = _small_gaussian(psf_reference)
    path = _write(tmp_path, values, "first.fits")
    changed = values.copy()
    changed[0, 0] += 1e-12
    other = _write(tmp_path, changed, "second.fits")
    same = _write(tmp_path, values, "copy.fits")

    first = _run(_declare(path, 2), tmp_path)
    again = _run(_declare(path, 2), tmp_path)
    copied = _run(_declare(same, 2), tmp_path)
    moved = _run(_declare(path, 2, position=(101.0, 100.0)), tmp_path)
    byte = _run(_declare(other, 2), tmp_path)
    wider = _run(_declare(path, 2), tmp_path, support=SUPPORT + 2)

    assert first.identity == again.identity == copied.identity
    assert moved.identity != first.identity
    assert byte.identity != first.identity
    assert wider.identity != first.identity
    assert first.record["settings"]["rule"] == rule()
    assert first.record["settings"]["checks"] == checks_rule()
    assert first.record["settings"]["declarations"]["hdu"] == 0
    assert "path" not in first.record["settings"]["declarations"]
    assert first.product().stage == PSF_STAGE
    assert psf_from_product(first.product()).identity == first.identity

    # The profile of the stars enters the identity: the same file with the
    # wings of two profiles that differ only in their errors.
    transfer = psf_reference.moffat(2.34)
    moffat = _file(psf_reference, psf_reference.with_pixel(transfer), 4, 33.0)
    stars = _write(tmp_path, moffat, "stars.fits")
    exact = truths("Moffat 2.34", transfer)
    edges = np.arange(8.0, 22.0)
    identities = [
        _run(
            _declare(stars, 4, pixel_response="box", wings="stars"),
            tmp_path,
            star_profile=_star_profile(
                exact, edges[:-1], edges[1:], relative_error=relative_error
            ),
        ).identity
        for relative_error in (0.01, 0.02)
    ]

    assert identities[0] != identities[1]

    # The rules of the wings, shared with the route from the stars, enter the
    # identity.
    with monkeypatch.context() as patched:
        patched.setattr(from_file, "RATIO_MINIMUM_RINGS", 4)

        assert _run(_declare(path, 2), tmp_path).identity != first.identity

    assert _run(_declare(path, 2), tmp_path).identity == first.identity

    # The rules of the checks common to both routes enter the identity.
    monkeypatch.setattr(domain, "DOMAIN_LOW", 2.49)

    assert _run(_declare(path, 2), tmp_path).identity != first.identity


def _opened(tmp_path, name, **cards):
    """Open a small image whose header holds ``cards``."""
    header = fits.Header()

    for keyword, value in cards.items():
        header[keyword] = value

    path = tmp_path / name
    image = np.random.default_rng(1).normal(0.0, 1.0, (64, 64)).astype(np.float32)
    fits.PrimaryHDU(image, header=header).writeto(path)

    return open_image(path, project_root=tmp_path)


def test_the_resampling_is_read_from_the_opening(tmp_path) -> None:
    drizzled = _opened(tmp_path, "acs.fits", TELESCOP="HST", D001KERN="square")
    swarped = _opened(tmp_path, "coadd.fits", SOFTNAME="SWarp", RESAMPT1="LANCZOS3")
    silent = _opened(tmp_path, "raw.fits", TELESCOP="HST")

    assert image_resampling(drizzled) == ("drizzled", "square")
    assert image_resampling(swarped) == ("interpolated", "LANCZOS3")
    # A header without any resampling keyword does not tell whether the image
    # was resampled.
    assert image_resampling(silent) == ("unknown", None)

    with pytest.raises(TypeError, match="OpenedObservation"):
        image_resampling(tmp_path)


def test_an_unknown_resampling_is_refused_until_declared(
    tmp_path, psf_reference
) -> None:
    # The route refuses the reading of a header without a resampling kernel:
    # a model without the drop of a resampling would otherwise be accepted on
    # a drizzled image. It takes the resampling that the caller declares.
    path = _write(tmp_path, _small_gaussian(psf_reference))
    resampling, kernel = image_resampling(
        _opened(tmp_path, "raw.fits", TELESCOP="HST")
    )

    with pytest.raises(ValueError, match="does not tell whether") as refusal:
        _run(
            _declare(path, 2),
            tmp_path,
            resampling=resampling,
            resampling_kernel=kernel,
        )

    assert "'native', 'drizzled' or 'interpolated'" in str(refusal.value)

    declared = _run(_declare(path, 2), tmp_path, resampling="native")

    assert declared.record["resampling"]["image"] == "native"


RULE_ENTRIES = (
    "band_limit_guard",
    "clipped_limit",
    "conversion",
    "conversion_padding",
    "drizzle_kernel_convention",
    "drizzle_kernel_responses",
    "encircled_radii",
    "far_wing",
    "far_wing_blend",
    "far_wing_mismatch_limit",
    "far_wing_ring",
    "flux_convention",
    "footprint_margin",
    "guard_error_factor",
    "guard_fraction",
    "guard_limit",
    "guard_padding",
    "missing_light_limit",
    "native_conversion",
    "native_padding",
    "negative_floor",
    "negative_rings_limit",
    "negatives",
    "nyquist_bound_factor",
    "nyquist_calibrated_minimum",
    "nyquist_calibration",
    "nyquist_centre_limit",
    "nyquist_gate",
    "nyquist_limit",
    "nyquist_samples",
    "nyquist_spline_floor",
    "ratio_inner_radius",
    "ratio_minimum_rings",
    "reach",
    "recentring",
    "recentring_iterations",
    "recentring_limit",
    "recentring_tolerance",
    "scale_tolerance",
    "self_check_tolerance",
    "subpixel_factor",
    "support",
    "total_sum_tolerance",
    "window_centroid_tolerance",
    "window_sigma",
    "wing_blend",
    "wing_start",
    "wings",
)
"""The entries of the rules of the route, which its identity holds."""


def test_the_rule_is_json_and_names_its_limits() -> None:
    words = rule()

    assert json.loads(json.dumps(words)) == words
    # The rules of the wings are entries of the rules of the route, unchanged,
    # so that the identity of a product of the route does not depend on
    # where they are written.
    assert sorted(words) == list(RULE_ENTRIES)
    assert {key: words[key] for key in wings_rule()} == wings_rule()
    assert sorted(wings_rule()) == [
        "encircled_radii",
        "footprint_margin",
        "negative_rings_limit",
        "ratio_inner_radius",
        "ratio_minimum_rings",
        "wing_blend",
        "wing_start",
        "wings",
    ]
    assert words["guard_limit"] == GUARD_LIMIT == 1e-5
    assert words["nyquist_limit"] == NYQUIST_LIMIT == 2e-3
    assert words["nyquist_bound_factor"] == NYQUIST_BOUND_FACTOR == 2.5
    assert words["nyquist_spline_floor"] == NYQUIST_SPLINE_FLOOR == 6e-5
    assert words["nyquist_calibrated_minimum"] == NYQUIST_CALIBRATED_MINIMUM
    gate_words = words["nyquist_gate"]
    assert "B = nyquist_bound_factor Q + nyquist_spline_floor" in gate_words
    assert "outside its calibration" not in gate_words
    assert "at least 1.55e-5 of the flux" in words["nyquist_calibration"]
    assert "by at most 3.25e-5 of the peak" in words["nyquist_calibration"]
    assert words["nyquist_calibration"].endswith(
        "does not fall with Q and that nyquist_spline_floor bounds"
    )
    assert "then at least nyquist_spline_floor" in words["negatives"]
    assert "plus the file's flux outside the support exceeds" in words["support"]
    assert words["clipped_limit"] == CLIPPED_LIMIT
    assert words["wing_start"] == 6.0 and words["wing_blend"] == 2.0
    assert words["far_wing_blend"] == FAR_WING_BLEND == 2.0
    assert words["far_wing_ring"] == FAR_WING_RING == 0.5
    assert words["far_wing_mismatch_limit"] == FAR_WING_MISMATCH_LIMIT == 0.25
    assert "reach - footprint_margin" in words["wings"]
    assert "from profile_end on" in words["wings"]
    assert "exactly equal to zero" in words["reach"]
    assert "S(d) = EE'(d) / (2 pi d)" in words["far_wing"]
    assert "alpha = <EE> / sum (1 - b) K_in over the support" in words["far_wing"]
    assert (
        "<EE> = (A(r_far s) - A((r_far - far_wing_blend) s)) / (far_wing_blend s)"
        in words["far_wing"]
    )
    assert "the fitted flux divided by factor" in words["flux_convention"]
    assert words["flux_convention"].startswith(
        "every form holds reference_aperture_arcsec, source, factor, "
        "factor_alternative, applied and declared"
    )
