"""The rendering domain of the PSF: its half-maximum width and the check of it.

These tests check the half-maximum width against independent answers:

- the exact effective PSFs of Moffat profiles of index 2.5 of widths 2.34,
  3.5 and 2.2 px before the pixel, which independent estimators put at
  2.5035, 3.6103 and 2.3735 px, and the check of the domain on them;
- Gaussians without pixel, circular and elliptical, whose region above half
  maximum is the ellipse of their full widths at half maximum;
- the same Moffat profiles moved by half a fine sample, whose width does not
  change;

and the rules of the domain, the check of the domain at its edges, with and
without the declaration, the stops of the width on kernels without a peak or
too small for the PSF, and the refusal of invalid cubes and arguments.

The exact effective PSFs come from the ``psf_reference`` fixture of
``tests/conftest.py``. Small supports keep each test fast; the default
support is tested with the product.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from baymorph.preparation.psf import (
    DOMAIN_HIGH,
    DOMAIN_LOW,
    DOMAIN_TOLERANCE,
    PSFStageError,
    check_domain,
    half_maximum_width,
)
from baymorph.preparation.psf.domain import HALF_MAXIMUM_RAYS, RAY_STEP, rule
from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR

SUPPORT = 41
"""Side of the kernels of these tests, in pixels."""


def test_the_constants_are_those_of_the_validated_domain() -> None:
    assert (DOMAIN_LOW, DOMAIN_HIGH, DOMAIN_TOLERANCE) == (2.50, 3.61, 0.002)
    assert (HALF_MAXIMUM_RAYS, RAY_STEP) == (720, 0.005)


def test_the_rule_of_the_domain_is_json_and_holds_its_constants() -> None:
    words = rule()

    assert json.loads(json.dumps(words)) == words
    assert words["domain_low"] == DOMAIN_LOW
    assert words["domain_high"] == DOMAIN_HIGH
    assert words["domain_tolerance"] == DOMAIN_TOLERANCE
    assert words["half_maximum_rays"] == HALF_MAXIMUM_RAYS
    assert words["ray_step"] == RAY_STEP


# --- The width against independent answers --------------------------------------


@pytest.mark.parametrize(
    ("width", "reference", "inside"),
    [(2.34, 2.5035, True), (3.5, 3.6103, True), (2.2, 2.3735, False)],
)
def test_the_exact_effective_moffat_psfs_have_the_reference_widths(
    psf_reference, width, reference, inside
) -> None:
    """The width of the exact effective PSF of a Moffat profile of index 2.5.

    Independent answer: on the same exact effective PSFs, the profile
    convolved with the square pixel, rays on a cubic interpolant gave 2.5035,
    3.6103 and 2.3735 px for the widths 2.34, 3.5 and 2.2 px before the pixel,
    and a contour by linear interpolation gave 2.5028 and 3.6097 px for the
    first two, a spread of 0.0007 px. Tolerance: 0.0015 px. The PSFs of 2.34
    and 3.5 px, on which the rendering was validated, lie inside the domain;
    the PSF of 2.2 px lies below it and is accepted only when declared.
    """
    cube = psf_reference.effective_cube(psf_reference.moffat(width), support=SUPPORT)

    measured = half_maximum_width(cube)

    assert measured == pytest.approx(reference, abs=0.0015)

    if inside:
        record, warnings = check_domain(measured)

        assert record["state"] == "inside"
        assert warnings == ()
    else:
        with pytest.raises(PSFStageError, match="accept_outside_domain"):
            check_domain(measured)

        record, warnings = check_domain(measured, accept_outside_domain=True)

        assert record["state"] == "outside_declared"
        assert len(warnings) == 1


@pytest.mark.parametrize(
    ("fwhm", "axis_ratio", "angle"),
    [(2.6, 1.0, 0.0), (3.2, 1.0, 0.0), (3.4, 0.7, 30.0)],
)
def test_a_gaussian_without_pixel_has_the_width_of_its_half_maximum_ellipse(
    psf_reference, fwhm, axis_ratio, angle
) -> None:
    """The width of a Gaussian sampled at the phases, without the pixel.

    Independent answer: the region where a Gaussian lies above half its peak
    is the ellipse whose axes are its full widths at half maximum along its
    own axes, so the width is the square root of their product: the FWHM for
    a circular Gaussian of 2.6 or 3.2 px, and sqrt(3.4 x 2.38) = 2.8446 px for
    a major FWHM of 3.4 px, an axis ratio of 0.7 and an angle of 30 degrees.
    The cube holds the exact samples of the Gaussian at the offsets of every
    phase, each phase normalised to unit sum. Tolerance: 0.001 px.
    """
    factor = SUBPIXEL_FACTOR
    centre = (factor - 1) // 2
    shifts = [
        ((i - centre) / factor, (j - centre) / factor)
        for j in range(factor)
        for i in range(factor)
    ]
    samples = psf_reference.samples(
        psf_reference.gaussian(fwhm, axis_ratio, math.radians(angle)),
        step=1.0,
        size=SUPPORT,
        shifts=shifts,
    )
    samples /= samples.sum(axis=(-2, -1), keepdims=True)
    cube = samples.reshape(factor, factor, SUPPORT, SUPPORT)

    measured = half_maximum_width(cube)

    assert measured == pytest.approx(math.sqrt(fwhm * fwhm * axis_ratio), abs=0.001)


@pytest.mark.parametrize("width", [2.34, 3.5])
def test_a_move_by_half_a_fine_sample_leaves_the_width_unchanged(
    psf_reference, width
) -> None:
    """The width of a Moffat profile moved by half a fine sample.

    Independent answer: the width of a PSF does not depend on its position,
    so the profile of index 2.5 moved by 1/22 px along both axes, which puts
    its peak midway between four fine samples, has the width of the profile
    before the move. Tolerance: 0.001 px. Reading the peak at the brightest
    fine sample instead of refining it would move the width by 0.003 to
    0.004 px.
    """
    transfer = psf_reference.moffat(width)
    cube = psf_reference.effective_cube(transfer, support=SUPPORT)
    moved = psf_reference.effective_cube(
        psf_reference.moved(transfer, 1.0 / 22.0, 1.0 / 22.0), support=SUPPORT
    )

    before = half_maximum_width(cube)
    after = half_maximum_width(moved)

    assert abs(after - before) <= 0.001


def test_the_width_is_the_same_on_the_same_cube() -> None:
    cube = _gaussian_cube(3.0)

    assert half_maximum_width(cube) == half_maximum_width(cube.copy())


# --- The check of the domain ----------------------------------------------------


@pytest.mark.parametrize("width", [2.499, 2.5, 3.0, 3.61, 3.611])
def test_widths_inside_the_domain_or_within_its_tolerance_pass(width) -> None:
    record, warnings = check_domain(width)

    assert record == {
        "width": width,
        "low": 2.5,
        "high": 3.61,
        "tolerance": 0.002,
        "state": "inside",
    }
    assert warnings == ()


@pytest.mark.parametrize("width", [2.497, 3.613])
def test_widths_beyond_the_tolerance_stop_unless_declared(width) -> None:
    with pytest.raises(PSFStageError, match="accept_outside_domain") as caught:
        check_domain(width)

    assert dict(caught.value.record) == {
        "width": width,
        "low": 2.5,
        "high": 3.61,
        "tolerance": 0.002,
        "state": "outside",
    }
    assert f"{width:.4f} px" in str(caught.value)

    record, warnings = check_domain(width, accept_outside_domain=True)

    assert record["state"] == "outside_declared"
    assert record["width"] == width
    assert len(warnings) == 1
    assert f"{width:.4f} px" in warnings[0]
    assert "limitation" in warnings[0]


@pytest.mark.parametrize(
    ("width", "declared", "error"),
    [
        (True, False, TypeError),
        ("3.0", False, TypeError),
        (float("nan"), False, ValueError),
        (-3.0, False, ValueError),
        (3.0, "yes", TypeError),
    ],
)
def test_the_check_of_the_domain_refuses_invalid_arguments(
    width, declared, error
) -> None:
    with pytest.raises(error) as caught:
        check_domain(width, accept_outside_domain=declared)

    assert not isinstance(caught.value, PSFStageError)


# --- The stops of the width -----------------------------------------------------


def _gaussian_cube(fwhm: float, side: int = SUPPORT) -> np.ndarray:
    """Return a circular Gaussian without pixel at every phase, unit sums."""
    factor = SUBPIXEL_FACTOR
    centre = (factor - 1) // 2
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    offsets = np.arange(side, dtype=float) - side // 2
    cube = np.empty((factor, factor, side, side))

    for j in range(factor):
        for i in range(factor):
            x = offsets + (i - centre) / factor
            y = offsets + (j - centre) / factor
            kernel = np.exp(-(x[None, :] ** 2 + y[:, None] ** 2) / (2.0 * sigma**2))
            cube[j, i] = kernel / kernel.sum()

    return cube


def test_a_kernel_too_small_for_its_psf_stops_with_the_record() -> None:
    # Half the maximum of a Gaussian of 60 px lies 30 px from its peak. The
    # rays from the central fine sample of a kernel of 41 px, 225 fine samples
    # from each edge, keep a margin of 8 fine samples: they reach 217 / 11 =
    # 19.7 px.
    with pytest.raises(PSFStageError, match="too small") as caught:
        half_maximum_width(_gaussian_cube(60.0))

    record = caught.value.record

    assert record["rays_without_crossing"] == HALF_MAXIMUM_RAYS
    assert record["side"] == SUPPORT
    assert record["reach"] == pytest.approx(217.0 / 11.0, abs=1e-9)


def test_a_peak_ringed_by_a_dip_is_not_a_maximum() -> None:
    # On the fine grid, a peak whose four nearest samples dip to zero while
    # the four diagonal ones nearly reach it: the quadratic fitted to the
    # 3 x 3 samples curves upward along both axes.
    size = SUBPIXEL_FACTOR * SUPPORT
    middle = size // 2
    fine = np.full((size, size), 1.0e-3)
    fine[middle - 1 : middle + 2, middle - 1 : middle + 2] = [
        [0.999, 0.0, 0.999],
        [0.0, 1.0, 0.0],
        [0.999, 0.0, 0.999],
    ]
    # Fine sample [11 b + j, 11 a + i] is pixel [b, a] of the phase [j, i].
    cube = fine.reshape(SUPPORT, SUBPIXEL_FACTOR, SUPPORT, SUBPIXEL_FACTOR)
    cube = np.ascontiguousarray(cube.transpose(1, 3, 0, 2))

    with pytest.raises(PSFStageError, match="no maximum among them") as caught:
        half_maximum_width(cube)

    record = caught.value.record

    assert record["brightest"] == {"x": 0.0, "y": 0.0, "value": 1.0}
    assert min(record["curvature"]) > 0.0


def test_a_peak_on_the_edge_of_the_kernel_stops() -> None:
    cube = np.zeros((SUBPIXEL_FACTOR, SUBPIXEL_FACTOR, SUPPORT, SUPPORT))
    cube[:, :, 0, 0] = 1.0

    with pytest.raises(PSFStageError, match="edge of the kernel") as caught:
        half_maximum_width(cube)

    half = SUPPORT // 2

    assert caught.value.record["brightest"]["x"] == pytest.approx(-half - 5 / 11)


@pytest.mark.parametrize(
    ("cube", "message"),
    [
        (_gaussian_cube(3.0).astype(np.float32), "float64"),
        (_gaussian_cube(3.0)[:, :, :-1, :-1], "odd side"),
        (_gaussian_cube(3.0)[0], "odd side"),
        (np.where(np.arange(SUPPORT) == 3, np.nan, _gaussian_cube(3.0)), "not finite"),
        (_gaussian_cube(3.0).tolist(), "NumPy array"),
    ],
    ids=["float32", "even side", "three dimensions", "not finite", "a list"],
)
def test_the_width_refuses_an_invalid_cube(cube, message) -> None:
    with pytest.raises(PSFStageError, match=message):
        half_maximum_width(cube)
