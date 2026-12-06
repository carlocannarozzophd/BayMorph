"""The rendering domain of a PSF: its half-maximum width and the check of it.

The rendering of a model through the effective PSF, sampled at 11 x 11
sub-pixel phases, was validated on Moffat profiles of index 2.5 whose widths
before the pixel were 2.34 and 3.5 px. A PSF is placed against that domain by
one number, measured in the same way on every PSF, whichever way it was made:
the half-maximum width ``F_half``, the diameter of the circle whose area is
that of the region where the effective PSF lies above half its peak, measured
on the effective PSF interleaved from the cube, whose samples are 1/11 px apart
(:func:`half_maximum_width`). The two validated PSFs measure 2.5035 and
3.6103 px, so the domain is stated as ``F_half`` from 2.50 to 3.61 px,
:data:`DOMAIN_LOW` to :data:`DOMAIN_HIGH`. A PSF outside it stops the stage
unless the user declares ``accept_outside_domain``, which the record keeps as
a limitation (:func:`check_domain`).

The domain accepts the widths within :data:`DOMAIN_TOLERANCE`, 0.002 px, of
its edges, the accuracy of the estimator: 2.498 to 3.612 px. The tolerance
exists because the edges are the validated widths rounded to 0.01 px, and the
upper validated PSF measures 3.6103 px, so a literal comparison would refuse
the validated PSF itself; moving the edges inward to the estimator's own
values, 2.502 to 3.610 px, would instead refuse widths inside the stated
domain.

The width is not the only limit of a PSF made from a file. For a file sampled
at the pixels of the image, without oversampling, the gate of the conversion
is spectral, the amplitude of the file at the Nyquist frequency, not a width;
it belongs to the conversion of the file, not to this module.

The rules of the width and of the domain (:func:`rule`) enter the identity of
every product of the stage, so that a change of an edge, of the tolerance or
of the estimator changes the identities.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates, spline_filter

from baymorph.preparation.psf.product import PSFStageError
from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR, interleave

DOMAIN_LOW = 2.50
"""Lower edge, in pixels of half-maximum width, of the domain where the
rendering of the effective PSF was validated: the Moffat profile of index 2.5
of width 2.34 px before the pixel, whose effective PSF measures 2.5035 px,
rounded to 0.01 px."""

DOMAIN_HIGH = 3.61
"""Upper edge, in pixels of half-maximum width, of the domain where the
rendering of the effective PSF was validated: the Moffat profile of index 2.5
of width 3.5 px before the pixel, whose effective PSF measures 3.6103 px,
rounded to 0.01 px."""

DOMAIN_TOLERANCE = 0.002
"""Distance, in pixels, beyond the edges of the domain within which a width
is still accepted, the accuracy of :func:`half_maximum_width`: the domain
accepts ``DOMAIN_LOW - DOMAIN_TOLERANCE <= F_half <= DOMAIN_HIGH +
DOMAIN_TOLERANCE``."""

HALF_MAXIMUM_RAYS = 720
"""Number of rays, uniform in angle about the refined peak, along which
:func:`half_maximum_width` finds the half-maximum contour."""

RAY_STEP = 0.005
"""Step, in pixels, between the samples of the interpolant along each ray."""

_WINDOW_MARGIN = 8
"""Fine samples kept between the largest radius reached along the rays and
the edge of the window whose spline is computed. The influence of the edge of
the window on a cubic spline falls by a factor of about 0.27 per sample, to
3e-5 of its size at 8 samples."""

_SPLINE_MODE = "mirror"
"""How the window is extended beyond its edges, the same for the spline filter
and for the interpolation, as the interpolation of spline coefficients
requires."""


def rule() -> dict[str, Any]:
    """Return the rules of the check of the rendering domain, as identities hold them.

    Every route enters them in the identity of its product, through
    :func:`~baymorph.preparation.psf.product.checks_rule`.

    Returns
    -------
    dict
        JSON-serializable: :data:`DOMAIN_LOW`, :data:`DOMAIN_HIGH`,
        :data:`DOMAIN_TOLERANCE`, :data:`HALF_MAXIMUM_RAYS` and
        :data:`RAY_STEP` under ``domain_low``, ``domain_high``,
        ``domain_tolerance``, ``half_maximum_rays`` and ``ray_step``; the
        margin of the window of the spline, in fine samples, and the mode of
        its edges, under ``window_margin`` and ``spline_mode``; and the words
        of the rule of the ``width``.
    """
    return {
        "domain_low": DOMAIN_LOW,
        "domain_high": DOMAIN_HIGH,
        "domain_tolerance": DOMAIN_TOLERANCE,
        "half_maximum_rays": HALF_MAXIMUM_RAYS,
        "ray_step": RAY_STEP,
        "window_margin": _WINDOW_MARGIN,
        "spline_mode": _SPLINE_MODE,
        "width": (
            "F_half = 2 sqrt(A / pi), A the area above half the peak refined by a "
            "3 x 3 quadratic, found along the rays on the cubic spline of the "
            "phases interleaved 1/11 px apart; accepted within domain_tolerance "
            "of domain_low and domain_high"
        ),
    }


def half_maximum_width(cube: NDArray[np.float64]) -> float:
    """Return the half-maximum width of the effective PSF of a cube, in pixels.

    The width ``F_half = 2 sqrt(A / pi)`` is the diameter of the circle whose
    area is the area ``A`` of the region where the effective PSF lies above
    half its peak. It is measured on the effective PSF interleaved from the
    cube (:func:`baymorph.rendering.effective_psf.interleave`), whose fine
    samples are 1/11 px apart and carry the phase convention of the
    rendering:

    1. the peak: a quadratic ``c0 + c1 x + c2 y + c3 x^2 + c4 x y + c5 y^2``
       fitted by least squares, in closed form, to the 3 x 3 fine samples
       about the brightest one gives the refined position of the peak, its
       stationary point, and the refined peak, its value there. A quadratic
       whose curvature is not negative definite, or whose stationary point
       lies outside those samples, is not a maximum, and stops;
    2. the half level is half the refined peak;
    3. along :data:`HALF_MAXIMUM_RAYS` rays from the refined position, uniform
       in angle, the cubic-spline interpolant of the fine samples is read at
       steps of :data:`RAY_STEP` px until it falls below the half level; the
       crossing is the linear interpolation between the last sample above
       and the first below. Only the first crossing counts, so the region is
       the one about the peak. The spline is computed on a window about the
       peak, enlarged until it extends at least 8 fine samples beyond the
       largest radius reached;
    4. ``A = (1/2) sum_k r_k^2 dtheta`` over the crossings ``r_k``.

    The estimator is deterministic. On the exact effective PSFs of Moffat
    profiles of index 2.5 and widths 2.2, 2.34 and 3.5 px before the pixel it
    gives 2.3736, 2.5035 and 3.6103 px, within 0.0001 px of an independent
    implementation of the same estimator, and within 0.0007 px of a contour
    drawn by linear interpolation on the PSFs of 2.34 and 3.5 px; moving these
    PSFs by half a fine sample along both axes changes it by less than
    0.0001 px, where reading the peak at the brightest sample would change it
    by 0.003 to 0.004 px.

    Parameters
    ----------
    cube : ndarray
        The effective PSF at the 11 x 11 sub-pixel phases, float64, shaped
        ``(11, 11, side, side)`` with an odd ``side``, finite.

    Returns
    -------
    float
        ``F_half``, in pixels.

    Raises
    ------
    PSFStageError
        If the cube is not a finite float64 array of that shape, its
        brightest fine sample lies on the edge of the kernel or is not
        positive, the peak is not a maximum, or a ray reaches the margin of
        the kernel without falling below the half level. Its record holds
        what was measured, positions in pixels from the centre of the kernel.
    """
    data = _cube(cube)
    factor = SUBPIXEL_FACTOR
    fine = interleave(data)
    size = fine.shape[0]
    middle = (size - 1) / 2.0
    row, column = divmod(int(np.argmax(fine)), size)
    brightest = {
        "x": (column - middle) / factor,
        "y": (row - middle) / factor,
        "value": float(fine[row, column]),
    }

    if not (1 <= row <= size - 2 and 1 <= column <= size - 2):
        raise PSFStageError(
            "The brightest sample of the effective PSF lies on the edge of the "
            f"kernel, at ({brightest['x']:.3f}, {brightest['y']:.3f}) px from its "
            "centre, so the PSF has no peak inside the kernel. Make a kernel "
            "centred on the PSF.",
            record={"brightest": brightest},
        )

    if not brightest["value"] > 0.0:
        raise PSFStageError(
            "The effective PSF has no positive sample, so it has no half "
            "maximum. Check the kernel.",
            record={"brightest": brightest},
        )

    peak, x0, y0 = _refined_peak(fine, row, column, brightest)
    half = 0.5 * peak
    refined = {
        "x": (x0 - middle) / factor,
        "y": (y0 - middle) / factor,
        "value": peak,
    }
    angles = 2.0 * np.pi * np.arange(HALF_MAXIMUM_RAYS) / HALF_MAXIMUM_RAYS
    cosines = np.cos(angles)
    sines = np.sin(angles)
    step = RAY_STEP * factor
    # A first window from the area above the half level, in fine samples,
    # enlarged below while a ray needs more room.
    above = int(np.count_nonzero(fine >= half))
    half_side = int(math.ceil(1.5 * math.sqrt(above / math.pi))) + _WINDOW_MARGIN + 2

    while True:
        bottom, top = max(row - half_side, 0), min(row + half_side, size - 1)
        left, right = max(column - half_side, 0), min(column + half_side, size - 1)
        whole = bottom == 0 and left == 0 and top == size - 1 and right == size - 1
        x = x0 - left
        y = y0 - bottom
        reach = min(x, right - left - x, y, top - bottom - y) - _WINDOW_MARGIN
        steps = int(math.floor(reach / step)) if reach > 0.0 else 0
        missing = HALF_MAXIMUM_RAYS

        if steps >= 1:
            coefficients = spline_filter(
                fine[bottom : top + 1, left : right + 1], order=3, mode=_SPLINE_MODE
            )
            radii = step * np.arange(steps + 1)
            rows = y + np.outer(sines, radii)
            columns = x + np.outer(cosines, radii)
            values = map_coordinates(
                coefficients,
                [rows.ravel(), columns.ravel()],
                order=3,
                mode=_SPLINE_MODE,
                prefilter=False,
            ).reshape(rows.shape)

            if not values[0, 0] >= half:
                raise PSFStageError(
                    "The cubic interpolant of the effective PSF at its refined "
                    f"peak, {values[0, 0]:.6e}, lies below half the refined peak, "
                    f"{half:.6e}: the peak is too sharp for the fine samples. "
                    "Check the kernel.",
                    record={
                        "brightest": brightest,
                        "refined_peak": refined,
                        "half_level": half,
                        "interpolant_at_peak": float(values[0, 0]),
                    },
                )

            below = values < half
            missing = int(np.count_nonzero(~below.any(axis=1)))

            if missing == 0:
                break

        if whole:
            raise PSFStageError(
                f"Along {missing} of the {HALF_MAXIMUM_RAYS} rays from the refined "
                "peak, the effective PSF does not fall below half its peak within "
                f"{max(reach, 0.0) / factor:.2f} px, the largest radius that keeps "
                f"a margin of {_WINDOW_MARGIN} fine samples inside the kernel of "
                f"side {data.shape[-1]} px: the kernel is too small for this PSF, "
                "or the PSF does not fall to half its peak about it. Make a larger "
                "kernel, or check the PSF.",
                record={
                    "brightest": brightest,
                    "refined_peak": refined,
                    "half_level": half,
                    "reach": max(reach, 0.0) / factor,
                    "rays_without_crossing": missing,
                    "side": int(data.shape[-1]),
                },
            )

        half_side *= 2

    first = np.argmax(below, axis=1)
    index = np.arange(HALF_MAXIMUM_RAYS)
    inside = values[index, first - 1]
    outside = values[index, first]
    crossing = radii[first - 1] + (inside - half) / (inside - outside) * step
    radius = crossing / factor
    area = 0.5 * float(np.sum(radius**2)) * (2.0 * np.pi / HALF_MAXIMUM_RAYS)

    return 2.0 * math.sqrt(area / math.pi)


def check_domain(
    width: float, *, accept_outside_domain: bool = False
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Check that a half-maximum width lies in the validated rendering domain.

    The domain is :data:`DOMAIN_LOW` to :data:`DOMAIN_HIGH` px, accepted
    within :data:`DOMAIN_TOLERANCE` px of its edges, the accuracy of the
    width. A width outside it stops the stage unless ``accept_outside_domain``
    is declared; then the record keeps the state ``"outside_declared"`` and a
    warning says so.

    Parameters
    ----------
    width : float
        The half-maximum width ``F_half`` of the effective PSF, in pixels
        (:func:`half_maximum_width`).
    accept_outside_domain : bool, default=False
        Accept a width outside the domain, as a recorded limitation.

    Returns
    -------
    record : dict
        ``width``, ``low``, ``high`` and ``tolerance`` in pixels, and
        ``state``: ``"inside"`` or ``"outside_declared"``.
    warnings : tuple of str
        Empty inside the domain; one warning outside it, when declared.

    Raises
    ------
    TypeError
        If ``width`` is not a number or ``accept_outside_domain`` is not a
        bool.
    ValueError
        If ``width`` is not a positive finite number.
    PSFStageError
        If the width lies outside the domain and ``accept_outside_domain``
        was not declared; its record is the record above with the state
        ``"outside"``.
    """
    if isinstance(width, bool) or not isinstance(width, Real):
        raise TypeError(
            f"The half-maximum width is a number of pixels; got {width!r}."
        )

    if not (math.isfinite(width) and width > 0.0):
        raise ValueError(
            "The half-maximum width is a positive finite number of pixels; got "
            f"{width!r}."
        )

    if not isinstance(accept_outside_domain, bool):
        raise TypeError(
            "accept_outside_domain must be True or False; got "
            f"{accept_outside_domain!r}."
        )

    width = float(width)
    low = DOMAIN_LOW - DOMAIN_TOLERANCE
    high = DOMAIN_HIGH + DOMAIN_TOLERANCE
    record: dict[str, Any] = {
        "width": width,
        "low": DOMAIN_LOW,
        "high": DOMAIN_HIGH,
        "tolerance": DOMAIN_TOLERANCE,
        "state": "inside",
    }

    if low <= width <= high:
        return record, ()

    where = (
        f"The half-maximum width of the PSF, {width:.4f} px, lies outside the "
        "domain where the rendering of the effective PSF was validated, "
        f"{DOMAIN_LOW:.2f} to {DOMAIN_HIGH:.2f} px, accepted from {low:.3f} to "
        f"{high:.3f} px within the accuracy of the width"
    )

    if not accept_outside_domain:
        raise PSFStageError(
            f"{where}. Declare accept_outside_domain to accept a rendering "
            "outside its validated domain, which the record keeps as a "
            "limitation.",
            record={**record, "state": "outside"},
        )

    record["state"] = "outside_declared"

    return record, (
        f"{where}; it is accepted because accept_outside_domain was declared, "
        "and the record keeps it as a limitation.",
    )


def _cube(cube: Any) -> NDArray[np.float64]:
    """Return a validated cube of sub-pixel phases, without converting it."""
    if not isinstance(cube, np.ndarray):
        raise PSFStageError(
            "The half-maximum width is measured on a cube of float64, a NumPy "
            f"array; got {type(cube).__name__}.",
            record={"type": type(cube).__name__},
        )

    if cube.dtype.type is not np.float64:
        raise PSFStageError(
            "The half-maximum width is measured on a cube of float64; got "
            f"{cube.dtype}. A kernel is never converted.",
            record={"dtype": cube.dtype.name},
        )

    factor = SUBPIXEL_FACTOR
    shape = cube.shape

    if (
        cube.ndim != 4
        or shape[:2] != (factor, factor)
        or shape[2] != shape[3]
        or shape[2] % 2 != 1
    ):
        raise PSFStageError(
            f"The cube of a PSF has the shape ({factor}, {factor}, side, side) "
            f"with an odd side; got {shape}.",
            record={"cube_shape": list(shape)},
        )

    bad = int(np.count_nonzero(~np.isfinite(cube)))

    if bad:
        raise PSFStageError(
            f"The cube of the PSF holds values that are not finite: {bad} of them.",
            record={"non_finite": bad},
        )

    return cube


def _refined_peak(
    fine: NDArray[np.float64], row: int, column: int, brightest: dict[str, float]
) -> tuple[float, float, float]:
    """Return the refined peak and its position, in fine samples.

    The quadratic is fitted to the 3 x 3 samples about ``[row, column]`` by
    least squares, in closed form: on that grid the functions ``1``, ``x``,
    ``y``, ``x^2 - 2/3``, ``x y`` and ``y^2 - 2/3`` are orthogonal, so each
    coefficient is one projection. ``x`` runs along the columns.
    """
    patch = fine[row - 1 : row + 2, column - 1 : column + 2]
    left, middle, right = (float(patch[:, index].sum()) for index in range(3))
    lower, centre, upper = (float(patch[index].sum()) for index in range(3))
    c1 = (right - left) / 6.0
    c2 = (upper - lower) / 6.0
    c3 = (left + right) / 6.0 - middle / 3.0
    c4 = float(patch[2, 2] + patch[0, 0] - patch[0, 2] - patch[2, 0]) / 4.0
    c5 = (lower + upper) / 6.0 - centre / 3.0
    c0 = float(patch.sum()) / 9.0 - 2.0 / 3.0 * (c3 + c5)
    # The curvature, the Hessian [[hxx, hxy], [hxy, hyy]] per fine sample
    # squared.
    hxx, hxy, hyy = 2.0 * c3, c4, 2.0 * c5
    determinant = hxx * hyy - hxy * hxy
    maximum = hxx < 0.0 and determinant > 0.0
    dx = dy = math.nan

    if maximum:
        dx = (hxy * c2 - hyy * c1) / determinant
        dy = (hxy * c1 - hxx * c2) / determinant
        maximum = abs(dx) <= 1.0 and abs(dy) <= 1.0

    if not maximum:
        mean = 0.5 * (hxx + hyy)
        spread = math.hypot(0.5 * (hxx - hyy), hxy)
        # Per square pixel: a fine sample is 1/11 px.
        curvature = [(mean - spread) * 121.0, (mean + spread) * 121.0]
        raise PSFStageError(
            "The quadratic fitted to the 3 x 3 fine samples about the brightest "
            f"sample of the effective PSF, at ({brightest['x']:.3f}, "
            f"{brightest['y']:.3f}) px from the centre of the kernel, has no "
            f"maximum among them: its curvatures are {curvature[0]:.3e} and "
            f"{curvature[1]:.3e} per square pixel, both negative at a maximum, "
            "and its stationary point must lie within one fine sample. The PSF "
            "has no single peak there, as with a flat or ringed core, so its "
            "half-maximum width is not defined. Check the kernel.",
            record={
                "brightest": brightest,
                "curvature": curvature,
                "stationary_point": [
                    _finite_or_none(dx / SUBPIXEL_FACTOR),
                    _finite_or_none(dy / SUBPIXEL_FACTOR),
                ],
            },
        )

    return c0 + 0.5 * (c1 * dx + c2 * dy), column + dx, row + dy


def _finite_or_none(value: float) -> float | None:
    """Return a finite number for a record, or None."""
    return float(value) if math.isfinite(value) else None


__all__ = [
    "DOMAIN_HIGH",
    "DOMAIN_LOW",
    "DOMAIN_TOLERANCE",
    "HALF_MAXIMUM_RAYS",
    "RAY_STEP",
    "check_domain",
    "half_maximum_width",
    "rule",
]
