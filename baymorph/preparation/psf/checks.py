"""The checks of a PSF against itself, against the stars and at the target.

The PSF stage makes the effective PSF of an image from its stars
(:mod:`baymorph.preparation.psf.builder`) or from a file
(:mod:`baymorph.preparation.psf.from_file`). Beside the check of the
structure and of the rendering domain, this module holds three checks:

- the centring of every phase (:func:`check_centring`), run by
  :func:`~baymorph.preparation.psf.product.assemble_psf` on every product:
  the window centroid of the kernel at each of the 121 phases must lie
  within 0.05 px of where the phase puts the centre; for a PSF made from the
  stars the offset is compared with its standard deviation by the delta
  method, so that an offset that the noise of the kernel explains warns
  instead of stopping;
- the comparison of a PSF with the stars of the image
  (:func:`check_psf_against_stars`): every star, held out of the kernel when
  the PSF was made from the stars, is fitted with the kernel at its phase
  together with three modes of departure, a change of size and two shears,
  read with the derivatives of a kernel without noise (for a PSF made from
  the stars, of its smooth model, a sum of circular Gaussians), and the
  share of its light between 8 and 20 px, its wing; the mean of each mode
  over the stars, with a standard error from the scatter between the stars,
  is in one of three states, pass, fail or inconclusive, against its
  tolerance (:class:`StarCheckSettings`, :class:`PSFCheck`); only the size
  mode stops a PSF, while the tolerances of the others are interim;
- the uncertainty of the size of the PSF at the target
  (:func:`psf_at_target`): the intrinsic scatter of the sizes of the stars,
  measured against one common reference (for a PSF made from the stars, its
  smooth model) and carried as its one-sided 80 per cent upper bound, a
  plane in the position, for a PSF made from the stars the
  change of that plane from the effective position of its kernel to the
  target, and the size systematic of each way, with the variants of the PSF
  for the spread of a result (:func:`psf_variants`, :func:`jackknife_sd`).

The definitions they share are public in this module, so that other tools
use the same ones: the effective PSF of a cube as a continuous function
(:func:`effective_evaluator`); the templates of the modes of a kernel
without noise (:func:`mode_templates`), which the comparison reads for a
PSF from a file and for the common reference of a PSF made from the stars,
while the kernels made from the stars are read with the templates of their
smooth model; Kish's effective number (:func:`kish`), the quantiles of
Student's t (:func:`t_quantile`) and the three states of a mean
(:func:`three_states`).

Positions are 0-based pixel coordinates of the image, ``x`` along the
columns; the phase of a star is the pixel of the centre of its window less
its window centroid, the convention of the cube. Every stop is a
:class:`~baymorph.preparation.psf.product.PSFStageError` that carries the
cause, the numbers, the remedy and the record built so far; the errors of the
caller's arguments are plain :class:`TypeError` or :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats
from scipy.linalg import solve_triangular
from scipy.ndimage import correlate, map_coordinates, spline_filter
from scipy.optimize import brentq, nnls

from baymorph.pipeline.empirical_psf_builder import (
    WINDOW_RULE,
    WINDOW_SIGMA,
    WING_BLEND,
    WING_START,
    BuilderSettings,
    combine_profiles,
    other_sources,
    window_centroid,
)
from baymorph.preparation.identity import (
    array_sha256,
    canonical_json,
    canonical_value,
    is_digest,
    sha256_hex,
    stage_identity,
)
from baymorph.preparation.psf.builder import (
    _CENTRE,
    _FACTOR,
    _GRID,
    REGRESSION_TERMS,
    StarsBuild,
    StarsFit,
    _arrays,
    _clip_record,
    _clipped_cube,
    _coefficients,
    _design,
    _extract,
    _left_out_words,
    _negative_rings,
    _phase_coverage,
    _stars,
    _unclipped_kernels,
)
from baymorph.preparation.psf.builder import (
    _kernel_variance as _builder_kernel_variance,
)
from baymorph.preparation.psf.domain import check_domain, half_maximum_width
from baymorph.preparation.psf.product import (
    PSF_STAGE,
    PSF_VERSION,
    ImagePSF,
    PSFStageError,
    assemble_psf,
)
from baymorph.preparation.psf.stars import PSFSIZE_SIZE_SLOPE
from baymorph.preparation.store import StageProduct
from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR, interleave

FloatArray = NDArray[np.float64]

# --- The rules ------------------------------------------------------------------

CENTRING_TOLERANCE = 0.05
"""Largest offset, in pixels, of the window centroid of the kernel at a phase
from where the phase puts the centre, along each axis."""

CENTRING_Z = 3.704
"""Multiple of the standard deviation of an offset beyond which an offset
larger than :data:`CENTRING_TOLERANCE` fails: the two-sided Sidak constant
for a family-wise level of 5 per cent over the 242 offsets, two axes at 121
phases, which holds for any correlation between the offsets."""

CENTRING_LEVEL = 0.05
"""Family-wise level of :data:`CENTRING_Z`."""

CENTRING_REACH = 16
"""Half-side, in pixels, of the square about the centre of the kernel on which
the window centroid of each phase is computed; the Gaussian window of
``WINDOW_SIGMA`` px weighs a pixel 16 px from its centre by about 1e-39, so
the rest of the support does not move it."""

SIZE_STEP = 1.01
"""Factor of the dilations of the size template, ``1.01**(+1)`` and
``1.01**(-1)``."""

SHEAR_STEP = 0.01
"""Ellipticity of the stretches of the shear templates, ``+0.01`` and
``-0.01``."""

SMOOTH_WIDTHS = tuple(0.35 * 1.3**index for index in range(14))
"""Widths, in pixels, of the 14 circular Gaussians of the smooth model of a
PSF made from the stars, ``0.35 * 1.3**j`` for ``j = 0`` to ``13``: from a
third of a pixel to 10.6 px."""

SMOOTH_RADIUS = (3.0, 2.0)
"""The radius of the fit of the smooth model, ``3 F_half + 2`` px from the
window centroid of the zero phase: the window of the fit of the stars, with a
margin of two pixels."""

SMOOTH_STEP = 2.0 / SUBPIXEL_FACTOR
"""Step, in pixels, of the samples of the effective PSF to which the smooth
model is fitted: twice the step of the interleaved cube, on a square grid
centred on the window centroid of the zero phase, which in general puts the
samples between those of the cube, where its spline interpolates them."""

FAIL_QUANTILE = 0.99865
"""Quantile of Student's t beyond which a mean outside its tolerance fails:
the one-sided tail of 0.00135, three standard deviations of a normal."""

INTERVAL_QUANTILE = 0.975
"""Quantile of Student's t of the 95 per cent interval that must lie inside
the tolerance for a mean to pass."""

MINIMUM_DEGREES = 2.0
"""Fewest degrees of freedom, ``N_eff - 1``, of a mean that is given a state
other than inconclusive."""

FIT_ITERATIONS = 10
"""Largest number of steps of the fit of a star."""

FIT_TOLERANCE = 1.0e-6
"""Largest change of a parameter of the fit of a star at which it has
converged."""

DERIVATIVE_STEP = 1.0e-3
"""Step, in pixels, of the central differences of a kernel from a file in its
position."""

CHI2_LEVEL = 0.05
"""Family-wise level of the flag of the reduced chi-square of the stars."""

WING_CLIP = 5.0
"""Number of standard deviations of its noise beyond which a pixel of the
annulus of the wing mode departs from the fitted kernel and is left out of
both shares, recorded: a cosmic ray of 100 times the noise of the sky in the
annulus of a star of peak signal-to-noise ratio 1000, whose flux is about
14 000 times that noise for a Moffat profile of 2.8 px, would move its wing
by about 0.7 per cent of its flux, beyond the tolerance of 0.5 per cent."""

MODES = ("size", "e1", "e2", "wing")
"""The modes of the comparison with the stars."""

LEAVE_ONE_OUT_LIMIT = 24
"""Number of stars from which the variants of a PSF made from the stars are
random half-splits instead of the kernels without one star."""

HALF_SPLITS = 50
"""Number of random half-splits of the variants, at least."""

SCATTER_LEVEL = 0.90
"""Level of the interval of the intrinsic scatter of the sizes of the stars."""

CARRIED_SCATTER_LEVEL = 0.80
"""Level of the one-sided upper bound of the intrinsic scatter of the sizes of
the stars that the size systematic at the target carries, ``tau_+**2``: the
``tau**2`` at which the Q statistic equals the 0.20 quantile of chi-square
with ``N - 1`` degrees of freedom, zero when ``Q(0)`` is not above it, the
upper end of the two-sided 60 per cent Q-profile interval. For size modes
that are normal with the stated errors, ``m_i ~ N(mu, sigma_i**2 +
tau**2)`` with the standard errors ``sigma_i`` of the comparison, it is an
exact bound for ``tau**2 > 0``, ``P(tau_+**2 >= tau**2) = 0.80``, since ``Q``
at the true ``tau**2`` then follows chi-square with ``N - 1`` degrees of
freedom; at ``tau**2 = 0`` it always holds, as ``tau_+**2`` is never negative.
With errors stated wrongly, or modes that are not normal, the level holds only
approximately. On synthetic size modes of 8 to 30 stars uniform over 300 px
with the errors of the stars of a drizzled tile, an intrinsic scatter of 0.5
to 2.4 per cent, no gradient and the target at the centre of the field, the
size systematic held the error of the size of the kernel at the target within
twice itself in 95.3 to 97.2 per cent of 4000 sets with this bound, the
nominal 95.4 per cent within their noise, and in 85.5 to 94.2 per cent with
the Paule-Mandel estimate, often zero. The plane and the gradient term keep
the Paule-Mandel weights: with the bound in its weights, ``d / sigma_d``
could not exceed ``sqrt(chi2_(N-1)(0.20))``, 1.955 with 8 stars, below
:data:`PLANE_SIGNIFICANCE`, and the gradient term would never be carried
there."""

TARGET_SCATTER_LIMIT = 0.01
"""Size systematic at the target, in ``ln s``, above which a warning is
given."""

SLOPE_WARNING = 2.0
"""Significance, in standard errors, of the slope of the sizes of the stars
on their brightness above which a warning is given."""

PLANE_SIGNIFICANCE = 2.0
"""Multiple of its standard deviation beyond which the gradient term of a PSF
made from the stars, ``d``, the difference of the plane of the sizes between
the target and the effective position of the kernel, enters the size
systematic as ``d**2``: a gradient across the field that the kernel, an
affine combination of the stars, does not follow at the target."""

_SPLINE_MODE = "mirror"
"""How the interleaved cube is extended beyond its edges, the same for the
spline filter and for the interpolation, as the interpolation of spline
coefficients requires, and as the width of the domain module uses."""


# --- The effective PSF as a continuous function -----------------------------------


@dataclass(frozen=True, eq=False)
class EffectiveEvaluator:
    """The effective PSF of a cube, evaluated at any offset from its centre.

    Build it with :func:`effective_evaluator`. The cube is interleaved into
    one grid of 1/11 px (:func:`baymorph.rendering.effective_psf.interleave`)
    and interpolated by a cubic spline: the spline filter is applied once,
    and every evaluation interpolates the coefficients
    (``map_coordinates`` of order 3 without a second filter), so that at the
    121 phases the evaluator returns the cube itself.

    Parameters
    ----------
    coefficients : ndarray
        The coefficients of the cubic spline of the interleaved cube.
    half : int
        The half-side of the kernel, in pixels.
    """

    coefficients: FloatArray = field(repr=False)
    half: int

    def __call__(self, x: ArrayLike, y: ArrayLike) -> FloatArray:
        """Return the effective PSF at the offsets ``(x, y)`` from its centre.

        Parameters
        ----------
        x, y : array-like
            The offsets, in pixels, ``x`` along the columns; broadcast
            together. Each must lie within half a pixel beyond the support.

        Returns
        -------
        ndarray
            The values, per unit flux of the PSF over its support, the shape
            of the broadcast offsets.

        Raises
        ------
        ValueError
            If an offset lies beyond the support or is not finite.
        """
        x, y = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        )
        reach = self.half + 0.5

        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError("The offsets of an evaluation must be finite.")

        if np.any(np.abs(x) > reach) or np.any(np.abs(y) > reach):
            raise ValueError(
                f"An offset lies beyond the support of the kernel, {reach:g} px "
                "from its centre; the effective PSF is known only within it."
            )

        rows = _FACTOR * (y + self.half) + _CENTRE
        columns = _FACTOR * (x + self.half) + _CENTRE
        values = map_coordinates(
            self.coefficients,
            [rows.ravel(), columns.ravel()],
            order=3,
            mode=_SPLINE_MODE,
            prefilter=False,
        )

        return values.reshape(x.shape)

    def kernel(self, phase: Sequence[float], half: int) -> FloatArray:
        """Return the kernel at a phase on a square window.

        Pixel ``[b, a]`` of the window of side ``2 half + 1`` is the effective
        PSF at the offset ``(a - half + p_x, b - half + p_y)``: the
        convention of the cube, at any phase.

        Parameters
        ----------
        phase : sequence of float
            The phase ``(p_x, p_y)``, in pixels.
        half : int
            The half-side of the window, in pixels.

        Returns
        -------
        ndarray
            The kernel, ``(2 half + 1, 2 half + 1)``, not normalised.
        """
        offsets = np.arange(-half, half + 1, dtype=np.float64)

        return self(offsets[None, :] + phase[0], offsets[:, None] + phase[1])


def effective_evaluator(cube: NDArray[np.float64]) -> EffectiveEvaluator:
    """Return the effective PSF of a cube as a continuous function.

    Parameters
    ----------
    cube : ndarray
        The effective PSF at the 11 x 11 sub-pixel phases, float64, shaped
        ``(11, 11, side, side)`` with an odd ``side``, finite.

    Returns
    -------
    EffectiveEvaluator
        The effective PSF at any offset within the support. At the offsets
        of the 121 phases it returns the cube within rounding; between them
        it interpolates the interleaved cube, 1/11 px apart, by a cubic
        spline.

    Raises
    ------
    TypeError
        If ``cube`` is not a float64 array.
    ValueError
        If ``cube`` has the wrong shape or values that are not finite.
    """
    data = _cube_argument(cube)
    coefficients = spline_filter(
        interleave(data), order=3, output=np.float64, mode=_SPLINE_MODE
    )
    coefficients.setflags(write=False)

    return EffectiveEvaluator(coefficients=coefficients, half=data.shape[-1] // 2)


def _cube_argument(cube: Any) -> FloatArray:
    """Return a validated cube of sub-pixel phases, without converting it."""
    if not isinstance(cube, np.ndarray) or cube.dtype.type is not np.float64:
        raise TypeError("The cube of a PSF must be a NumPy array of float64.")

    shape = cube.shape

    if (
        cube.ndim != 4
        or shape[:2] != (_FACTOR, _FACTOR)
        or shape[2] != shape[3]
        or shape[2] % 2 != 1
    ):
        raise ValueError(
            f"The cube of a PSF has the shape ({_FACTOR}, {_FACTOR}, side, side) "
            f"with an odd side; got {shape}."
        )

    if not np.all(np.isfinite(cube)):
        raise ValueError("The cube of a PSF holds values that are not finite.")

    return cube


# --- The templates of the modes ---------------------------------------------------


@dataclass(frozen=True, eq=False)
class ModeTemplates:
    """The kernel at a phase and the templates of its size and shears.

    Every array is ``(2 half + 1, 2 half + 1)``, the window of
    :func:`mode_templates`. The templates are the derivatives of the kernel,
    normalised to unit sum on the window, with respect to ``ln s`` and to the
    ellipticities ``chi_1`` and ``chi_2``; each sums to zero on the window.

    Parameters
    ----------
    kernel : ndarray
        The kernel at the phase, as evaluated, not normalised.
    centroid : tuple of float
        Its window centroid, ``(x, y)`` in pixels of the window.
    size, e1, e2 : ndarray
        The templates of the size and of the two shears.
    """

    kernel: FloatArray = field(repr=False)
    centroid: tuple[float, float]
    size: FloatArray = field(repr=False)
    e1: FloatArray = field(repr=False)
    e2: FloatArray = field(repr=False)


def mode_templates(
    evaluator: EffectiveEvaluator, phase: Sequence[float], *, half: int
) -> ModeTemplates:
    """Return the kernel at a phase and the templates of its modes.

    The templates are the derivatives of a kernel without noise: those of a
    model of the PSF, such as a PSF from a file, by the differences below;
    for a PSF made from the stars, whose kernel carries the noise of its
    stars, which the differences would amplify, the same derivatives of its
    smooth model, a sum of circular Gaussians fitted to it
    (:func:`check_psf_against_stars`). About the window centroid ``c`` of the
    kernel evaluated at the phase on the window (the Gaussian window of
    ``WINDOW_SIGMA`` px, iterated):

    - size: ``T_s = (E_+ - E_-) / (2 ln 1.01)``, ``E_+`` and ``E_-`` the
      kernel dilated by ``1.01`` and by ``1 / 1.01``: at the pixel ``x`` the
      value of the kernel at ``(x - c) / s + c``, divided by ``s**2``;
    - shear: ``T_e1`` and ``T_e2 = (E(+0.01) - E(-0.01)) / 0.02``, ``E(e)``
      the kernel under the stretch that keeps its area, by
      ``lambda = ((1 + e) / (1 - e))**(1/4)`` along the axis, ``x`` for
      ``e1`` and the diagonal ``x = y`` for ``e2``, and by ``1 / lambda``
      across it, so that a round profile acquires the unweighted
      second-moment ellipticity ``chi = (Mxx - Myy) / (Mxx + Myy) = e``
      (``chi_2 = 2 Mxy / (Mxx + Myy)``) exactly.

    Each transformed kernel is normalised to unit sum on the window before
    the difference. The ellipticity is the second-moment ``chi``, not
    ``(a - b) / (a + b)``, which is about half of it.

    Parameters
    ----------
    evaluator : EffectiveEvaluator
        The effective PSF.
    phase : sequence of float
        The phase ``(p_x, p_y)`` of the kernel, in pixels.
    half : int
        The half-side of the window, in pixels.

    Returns
    -------
    ModeTemplates
        The kernel, its centroid and the three templates.

    Raises
    ------
    TypeError
        If ``evaluator`` is not an EffectiveEvaluator.
    ValueError
        If the window leaves the support, or the window centroid of the
        kernel cannot be found.
    """
    if not isinstance(evaluator, EffectiveEvaluator):
        raise TypeError(
            "mode_templates takes an EffectiveEvaluator, not "
            f"{type(evaluator).__name__}."
        )

    half = _integer("half", half, least=1)
    px, py = _pair("phase", phase)
    kernel, (cx, cy) = _kernel_and_centroid(evaluator, (px, py), half)
    offsets = np.arange(2 * half + 1, dtype=np.float64)
    xx = offsets[None, :] - cx
    yy = offsets[:, None] - cy
    # A pixel of the window, about the centroid, is a point of the kernel at
    # the offset of the centroid from the centre of the PSF plus the change.
    base_x = cx - half + px
    base_y = cy - half + py

    def moved(xs: FloatArray, ys: FloatArray, scale: float) -> FloatArray:
        values = evaluator(base_x + xs, base_y + ys) * scale

        return values / values.sum()

    log_step = math.log(SIZE_STEP)
    up = moved(xx / SIZE_STEP, yy / SIZE_STEP, SIZE_STEP**-2)
    down = moved(xx * SIZE_STEP, yy * SIZE_STEP, SIZE_STEP**2)
    size = (up - down) / (2.0 * log_step)

    def stretched(e: float, angle: float) -> FloatArray:
        stretch = ((1.0 + e) / (1.0 - e)) ** 0.25
        cosine, sine = math.cos(angle), math.sin(angle)
        along = cosine * xx + sine * yy
        across = -sine * xx + cosine * yy
        # The inverse of the stretch: lambda along the axis, 1 / lambda
        # across it, so the point of the kernel is along / lambda and
        # across * lambda.
        along, across = along / stretch, across * stretch

        return moved(
            cosine * along - sine * across, sine * along + cosine * across, 1.0
        )

    e1 = (stretched(SHEAR_STEP, 0.0) - stretched(-SHEAR_STEP, 0.0)) / (2.0 * SHEAR_STEP)
    e2 = (
        stretched(SHEAR_STEP, 0.25 * math.pi) - stretched(-SHEAR_STEP, 0.25 * math.pi)
    ) / (2.0 * SHEAR_STEP)

    for array in (kernel, size, e1, e2):
        array.setflags(write=False)

    return ModeTemplates(
        kernel=kernel, centroid=(float(cx), float(cy)), size=size, e1=e1, e2=e2
    )


def _kernel_and_centroid(
    evaluator: EffectiveEvaluator, phase: tuple[float, float], half: int
) -> tuple[FloatArray, tuple[float, float]]:
    """Return the kernel at a phase on a window and its window centroid."""
    px, py = phase
    kernel = evaluator.kernel((px, py), half)

    try:
        cx, cy = window_centroid(kernel, half - px, half - py, sigma=WINDOW_SIGMA)
    except (ValueError, RuntimeError) as error:
        raise ValueError(
            f"The window centroid of the kernel at the phase ({px:+.3f}, "
            f"{py:+.3f}) cannot be found: {error}"
        ) from error

    return kernel, (float(cx), float(cy))


def _gaussians(squared: FloatArray) -> FloatArray:
    """Return the unit Gaussians of :data:`SMOOTH_WIDTHS` at squared radii.

    ``G_j(r) = exp(-r**2 / (2 s_j**2)) / (2 pi s_j**2)``, along a last axis
    of 14.
    """
    widths = np.asarray(SMOOTH_WIDTHS)

    return np.exp(-squared[..., None] / (2.0 * widths**2)) / (2.0 * np.pi * widths**2)


@dataclass(frozen=True, eq=False)
class _SmoothModel:
    """The smooth model of a PSF made from the stars, without noise.

    ``K(r) = sum_j c_j G_j(r)``, the circular Gaussians of
    :data:`SMOOTH_WIDTHS` with coefficients ``c_j >= 0``, about the window
    centroid of the zero phase, ``centre`` from the centre of the PSF.
    ``residual`` is the largest ``|K - E| / max E`` over the samples of the
    effective PSF ``E`` within ``radius`` px to which it was fitted, and
    ``residual_rms`` its root mean square: for a PSF made from the stars, the
    largest comes from the noise of the kernel at the extreme phases, whose
    samples sit beside those of the opposite phase in the interleaved PSF.
    """

    coefficients: FloatArray
    centre: tuple[float, float]
    radius: float
    residual: float
    residual_rms: float
    samples: int

    def templates(
        self, kernel: FloatArray, centroid: tuple[float, float], half: int
    ) -> ModeTemplates:
        """Return the templates of the model about a centroid on a window.

        With ``dx``, ``dy`` the offsets of the pixels from the centroid, the
        derivatives of the model normalised on the window, ``K_n``, with
        respect to ``ln s`` and to the second-moment ellipticities:
        ``T_s = sum_j c_j G_j (r**2 / s_j**2 - 2)``, ``T_e1 = sum_j c_j G_j
        (dx**2 - dy**2) / (2 s_j**2)`` and ``T_e2 = sum_j c_j G_j dx dy /
        s_j**2``, each over the sum of the model on the window and made of
        zero sum by subtracting its sum times ``K_n``.
        """
        cx, cy = centroid
        offsets = np.arange(2 * half + 1, dtype=np.float64)
        dx = np.broadcast_to(offsets[None, :] - cx, (offsets.size, offsets.size))
        dy = np.broadcast_to(offsets[:, None] - cy, (offsets.size, offsets.size))
        squared = dx**2 + dy**2
        widths = np.asarray(SMOOTH_WIDTHS) ** 2
        terms = _gaussians(squared) * self.coefficients
        model = terms.sum(axis=-1)
        total = float(model.sum())
        unit = model / total
        size = (terms * (squared[..., None] / widths - 2.0)).sum(axis=-1) / total
        e1 = (terms * ((dx**2 - dy**2)[..., None] / (2.0 * widths))).sum(axis=-1)
        e2 = (terms * ((dx * dy)[..., None] / widths)).sum(axis=-1)
        size, e1, e2 = (
            template - template.sum() * unit
            for template in (size, e1 / total, e2 / total)
        )

        for array in (size, e1, e2):
            array.setflags(write=False)

        return ModeTemplates(
            kernel=kernel, centroid=(cx, cy), size=size, e1=e1, e2=e2
        )

    def cube(self, side: int) -> FloatArray:
        """Return the model at the 121 phases on a support, each of unit sum.

        Pixel ``[b, a]`` of the phase ``p`` is the model at the offset
        ``(a - h + p_x, b - h + p_y)`` from the centre of the PSF, the
        convention of the cube; the Gaussians are separable, so each phase is
        a sum of 14 outer products.
        """
        half = side // 2
        offsets = np.arange(side, dtype=np.float64) - half
        widths = np.asarray(SMOOTH_WIDTHS)
        scale = self.coefficients / (2.0 * np.pi * widths**2)
        spread = 2.0 * widths[:, None] ** 2
        cube = np.empty((_FACTOR, _FACTOR, side, side))

        for index, (px, py) in enumerate(_GRID):
            j, i = divmod(index, _FACTOR)
            along_x = np.exp(-((offsets + px)[None, :] ** 2) / spread)
            along_y = np.exp(-((offsets + py)[None, :] ** 2) / spread)
            phase = np.einsum("j,jy,jx->yx", scale, along_y, along_x)
            cube[j, i] = phase / phase.sum()

        return cube

    def as_record(self) -> dict[str, Any]:
        """Return the model as JSON-compatible data."""
        return {
            "widths": list(SMOOTH_WIDTHS),
            "coefficients": [float(value) for value in self.coefficients],
            "centre": list(self.centre),
            "radius": self.radius,
            "residual": self.residual,
            "residual_rms": self.residual_rms,
            "samples": self.samples,
        }


def _smooth_model(
    evaluator: EffectiveEvaluator, width: float, half: int
) -> _SmoothModel:
    """Fit the smooth model to the effective PSF of a cube.

    The coefficients ``c_j >= 0`` by non-negative least squares on the
    samples of the effective PSF ``SMOOTH_STEP`` px apart within ``3 F_half +
    2`` px of the window centroid of the zero phase, ``F_half`` the
    half-maximum width of the PSF.
    """
    _, (cx, cy) = _kernel_and_centroid(evaluator, (0.0, 0.0), half)
    x0, y0 = cx - half, cy - half
    radius = SMOOTH_RADIUS[0] * width + SMOOTH_RADIUS[1]

    if radius + max(abs(x0), abs(y0)) > evaluator.half + 0.5:
        raise ValueError(
            f"The smooth model of the PSF is fitted within {radius:.2f} px of its "
            f"centre, beyond the support of half-side {evaluator.half} px. Make the "
            "PSF on a larger support."
        )

    steps = np.arange(-radius, radius + 1.0e-9, SMOOTH_STEP)
    xs, ys = np.meshgrid(steps + x0, steps + y0)
    squared = (xs - x0) ** 2 + (ys - y0) ** 2
    inside = squared <= radius**2
    values = evaluator(xs[inside], ys[inside])
    basis = _gaussians(squared[inside])
    coefficients, _ = nnls(basis, values)
    misfit = (basis @ coefficients - values) / values.max()

    return _SmoothModel(
        coefficients=np.asarray(coefficients, dtype=np.float64),
        centre=(float(x0), float(y0)),
        radius=float(radius),
        residual=float(np.max(np.abs(misfit))),
        residual_rms=float(np.sqrt(np.mean(misfit**2))),
        samples=int(values.size),
    )


def _smooth_templates(
    evaluator: EffectiveEvaluator,
    smooth: _SmoothModel,
    phase: tuple[float, float],
    half: int,
) -> ModeTemplates:
    """Return the kernel at a phase and the templates of the smooth model.

    About the window centroid of the kernel at the phase, as
    :func:`mode_templates` finds it, the derivatives of the smooth model
    (:meth:`_SmoothModel.templates`).
    """
    kernel, centroid = _kernel_and_centroid(evaluator, phase, half)
    kernel.setflags(write=False)

    return smooth.templates(kernel, centroid, half)


# --- The statistics of a mean -----------------------------------------------------


def kish(weights: ArrayLike) -> float:
    """Return Kish's effective number of a set of weights.

    Parameters
    ----------
    weights : array-like
        Non-negative finite weights, at least one positive.

    Returns
    -------
    float
        ``1 / sum(w_hat**2)``, ``w_hat = w / sum(w)``: the number of equal
        weights that would give a mean the same variance.

    Raises
    ------
    ValueError
        If a weight is negative or not finite, or none is positive.
    """
    values = np.asarray(weights, dtype=np.float64).reshape(-1)

    if values.size == 0 or not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("Kish's number takes non-negative finite weights.")

    total = float(values.sum())

    if not total > 0.0:
        raise ValueError("Kish's number needs at least one positive weight.")

    shares = values / total

    return float(1.0 / np.sum(shares**2))


def t_quantile(q: float, nu: float) -> float:
    """Return the quantile of Student's t distribution.

    Parameters
    ----------
    q : float
        The probability, in ``(0, 1)``.
    nu : float
        The degrees of freedom, positive; need not be an integer.

    Returns
    -------
    float
        ``t_nu(q)``, from :data:`scipy.stats.t`.

    Raises
    ------
    ValueError
        If ``q`` or ``nu`` is outside its range.
    """
    q = _finite("q", q)
    nu = _finite("nu", nu)

    if not 0.0 < q < 1.0 or not nu > 0.0:
        raise ValueError(
            f"t_quantile takes 0 < q < 1 and nu > 0; got q = {q!r}, nu = {nu!r}."
        )

    return float(stats.t.ppf(q, nu))


def three_states(mean: float, se: float, tol: float, nu: float) -> dict[str, Any]:
    """Return the state of a mean against a tolerance.

    With ``t_nu`` the quantiles of Student's t at ``nu`` degrees of freedom:

    - **fail** if ``|mean| > tol`` and ``|mean| / se > t_nu(0.99865)``;
    - **pass** if ``mean +/- t_nu(0.975) se`` lies inside ``[-tol, tol]``;
    - **inconclusive** otherwise, and whenever ``nu < 2``: too few stars.

    A standard error of zero makes the mean exact: it fails outside the
    tolerance and passes inside it.

    Parameters
    ----------
    mean : float
        The mean.
    se : float
        Its standard error, non-negative.
    tol : float
        The tolerance, positive.
    nu : float
        The degrees of freedom of the standard error, ``N_eff - 1``.

    Returns
    -------
    dict
        JSON-compatible: ``state``, ``mean``, ``se``, ``tolerance``, ``nu``,
        ``reason``, and, when ``nu`` is at least 2, ``t_fail``,
        ``t_interval``, ``interval`` and ``ratio`` (``|mean| / se``, None
        when it is not finite).

    Raises
    ------
    ValueError
        If a number is not finite, or ``se`` is negative or ``tol`` not
        positive.
    """
    mean = _finite("mean", mean)
    se = _finite("se", se)
    tol = _finite("tol", tol)
    nu = _finite("nu", nu)

    if se < 0.0 or not tol > 0.0:
        raise ValueError(
            f"three_states takes se >= 0 and tol > 0; got se = {se!r}, tol = {tol!r}."
        )

    result: dict[str, Any] = {"mean": mean, "se": se, "tolerance": tol, "nu": nu}

    if nu < MINIMUM_DEGREES:
        result.update(
            state="inconclusive",
            reason=(
                f"too few stars: {nu:.2f} degrees of freedom, below "
                f"{MINIMUM_DEGREES:g}"
            ),
        )

        return result

    t_fail = t_quantile(FAIL_QUANTILE, nu)
    t_interval = t_quantile(INTERVAL_QUANTILE, nu)

    if se > 0.0:
        ratio = abs(mean) / se
    else:
        ratio = math.inf if mean != 0.0 else 0.0

    low, high = mean - t_interval * se, mean + t_interval * se
    result.update(
        t_fail=t_fail,
        t_interval=t_interval,
        interval=[low, high],
        ratio=ratio if math.isfinite(ratio) else None,
    )

    if abs(mean) > tol and ratio > t_fail:
        result.update(
            state="fail",
            reason=(
                f"|mean| = {abs(mean):.3g} > {tol:g} and |mean| / se above "
                f"t({nu:.2f}, {FAIL_QUANTILE}) = {t_fail:.3f}"
            ),
        )
    elif -tol <= low and high <= tol:
        result.update(
            state="pass",
            reason=(
                f"the 95 per cent interval [{low:.3g}, {high:.3g}] lies inside "
                f"[-{tol:g}, {tol:g}]"
            ),
        )
    else:
        result.update(
            state="inconclusive",
            reason=(
                f"the 95 per cent interval [{low:.3g}, {high:.3g}] crosses the "
                f"tolerance {tol:g}, and the mean does not lie beyond it by "
                f"t({nu:.2f}, {FAIL_QUANTILE}) standard errors"
            ),
        )

    return result


# --- The centring of every phase --------------------------------------------------


def centring_rule() -> dict[str, Any]:
    """Return the rule of the centring of the phases, as identities hold it.

    It enters :func:`~baymorph.preparation.psf.product.checks_rule`, so that
    a change of the tolerance, of the constant, of the window or of the reach
    changes the identities of the products.

    Returns
    -------
    dict
        JSON-serializable: ``tolerance`` (px), ``z``, ``level``, ``tests``,
        ``window_sigma`` (px), ``reach`` (px) and the words of the rule.
    """
    return {
        "tolerance": CENTRING_TOLERANCE,
        "z": CENTRING_Z,
        "level": CENTRING_LEVEL,
        "tests": 2 * _FACTOR * _FACTOR,
        "window_sigma": WINDOW_SIGMA,
        "reach": CENTRING_REACH,
        "words": (
            "d(p) = the window centroid of the kernel at phase p (Gaussian window "
            "of window_sigma px, iterated, on the square of half-side reach about "
            "the centre) less (h - p), per axis, at the 121 phases; without the "
            "variance of the kernel: pass when max |d| <= tolerance, else fail; "
            "with it: the standard deviation of d by the delta method for the "
            "iterated centroid at its fixed point, sigma_c = sqrt(diag((I - J)^-1 "
            "C_fix (I - J)^-T)), C_fix = sum_kl g_k g_l^T sqrt(Var K_k Var K_l) "
            "rho(k - l), g_k = w_k (x_k - c) / sum w K, J = sum w K (x - c)(x - "
            "c)^T / (window_sigma^2 sum w K); pass when max |d| <= tolerance, fail "
            "when some offset exceeds the tolerance and z sigma_c, inconclusive "
            "otherwise, a warning"
        ),
    }


def check_centring(
    cube: NDArray[np.float64],
    *,
    kernel_variance: ArrayLike | None = None,
    noise_correlation: ArrayLike | None = None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Check that the kernel at every phase is centred where the phase says.

    At each of the 121 phases ``p`` of the cube, the offset
    ``d(p) = c(p) - (h - p)`` per axis, ``c(p)`` the window centroid of the
    kernel (the Gaussian window of ``WINDOW_SIGMA`` px of the empirical PSF
    builder, iterated until it stops moving) and ``h`` the index of the
    central pixel: pixel ``[b, a]`` of the phase is the PSF at the offset
    ``(a - h + p_x, b - h + p_y)``, so its centre lies at ``h - p``.

    - A kernel without a variance, such as a PSF from a file, is
      deterministic: it passes when ``max_p |d(p)| <= 0.05`` px, and fails
      otherwise.
    - A kernel made from stars carries the variance of its pixels. The
      standard deviation ``sigma_c(p)`` of each offset follows from the delta
      method for the iterated centroid at its fixed point ``c``: with the
      window weights ``w_k``, ``g_k = w_k (x_k - c) / sum_l w_l K_l``,
      ``J = sum_k w_k K_k (x_k - c)(x_k - c)^T / (sigma_W^2 sum_k w_k K_k)``
      and ``C_fix = sum_kl g_k g_l^T sqrt(Var K_k Var K_l) rho(k - l)``, the
      covariance of the centroid is ``(I - J)^-1 C_fix (I - J)^-T``: the
      window follows the estimate, and without the factor ``(I - J)^-1`` the
      standard deviation would come out 1.8 to 2.4 times too small. The
      kernel passes when ``max |d| <= 0.05`` px; it fails when some offset
      exceeds 0.05 px and ``3.704 sigma_c``, the Sidak constant for a
      family-wise level of 5 per cent over the 242 offsets; otherwise it is
      inconclusive: an offset that the noise of the kernel explains, which
      warns, naming the phases, and does not stop.

    Parameters
    ----------
    cube : ndarray
        The kernel at the 11 x 11 sub-pixel phases, float64, shaped
        ``(11, 11, side, side)``, finite; checked for its structure first.
    kernel_variance : array-like, optional
        The variance of every pixel of the kernel at every phase, in the
        normalisation of the cube, on a square footprint of odd side ``S``
        centred in the support, shaped ``(11, 11, S, S)``; pixels beyond it
        are taken as exact. None for a deterministic kernel.
    noise_correlation : array-like, optional
        The stationary correlation of the noise of the pixels of the kernel
        on a square grid of lags of odd side, 1 at its centre and symmetric;
        None for white noise. Used only with ``kernel_variance``.

    Returns
    -------
    record : dict
        JSON-compatible: ``state`` (``"pass"``, ``"fail"`` or
        ``"inconclusive"``); ``offsets``, ``d(p)`` as ``[d_x, d_y]`` at the 121
        phases, row by row of the cube (``p_y`` outer, ``p_x`` inner);
        ``sigma`` likewise, or None without a variance; ``largest_offset``;
        ``beyond_tolerance`` and ``failing``, the phases ``[p_x, p_y]`` and
        axes whose offset exceeds the tolerance, and those that also exceed
        ``z sigma_c``; ``relation``, per axis the intercept and slope of the
        least-squares line of ``d`` on ``p`` along that axis, with their
        errors (below); ``noise_correlation``, its side and sum, or None; and
        the rule's constants.
    warnings : tuple of str
        A warning when the kernel is inconclusive.

    Raises
    ------
    TypeError
        If ``kernel_variance`` or ``noise_correlation`` is not an array of
        real numbers.
    ValueError
        If their shapes or values break the rules above.
    PSFStageError
        If the cube is not a valid cube, the window centroid of a phase
        cannot be found, or the kernel fails; its record holds what was
        measured.

    Notes
    -----
    The errors of the intercept and of the slope come from ``sigma_c``,
    which holds the variance of each offset but not the covariance between
    the offsets of different phases, all made from the same stars. They are
    given twice: as if the phases were independent, ``error_independent``,
    and as the largest error that any correlation between the phases allows,
    ``sum_p |c_p| sigma_c(p)`` for the least-squares weights ``c_p``,
    ``error_bound``. Without a variance both are zero.
    """
    try:
        data = _cube_argument(cube)
    except (TypeError, ValueError) as error:
        raise PSFStageError(
            f"The centring of the phases is checked on a valid cube: {error}",
            record={},
        ) from error

    side = data.shape[-1]
    h = side // 2
    reach = min(CENTRING_REACH, h)
    variance = _variance_argument(kernel_variance, side)
    correlation = None

    if noise_correlation is not None:
        correlation = _correlation(noise_correlation, "noise_correlation")

    record: dict[str, Any] = {
        "tolerance": CENTRING_TOLERANCE,
        "z": CENTRING_Z,
        "window_sigma": WINDOW_SIGMA,
        "reach": reach,
        "variance": variance is not None,
        "noise_correlation": (
            None
            if correlation is None
            else {"side": int(correlation.shape[0]), "sum": float(correlation.sum())}
        ),
        "phases": "the 121 phases of the cube, row by row: p_y outer, p_x inner",
    }

    region = slice(h - reach, h + reach + 1)
    coordinates = np.arange(2 * reach + 1, dtype=np.float64)
    offsets = np.empty((len(_GRID), 2))
    sigmas = np.zeros((len(_GRID), 2)) if variance is not None else None
    local_variance = None

    if variance is not None:
        local_variance = _embed(variance, reach)

    for index, (px, py) in enumerate(_GRID):
        j, i = divmod(index, _FACTOR)
        kernel = data[j, i, region, region]

        try:
            cx, cy = window_centroid(kernel, reach - px, reach - py, sigma=WINDOW_SIGMA)
        except (ValueError, RuntimeError) as error:
            record["offsets"] = offsets[:index].tolist()
            raise PSFStageError(
                f"The window centroid of the kernel at the phase ({px:+.3f}, "
                f"{py:+.3f}) cannot be found: {error} The kernel has no single "
                "centre there. Rebuild the kernel.",
                record=record,
            ) from error

        offsets[index] = (cx - (reach - px), cy - (reach - py))

        if local_variance is not None:
            sigmas[index] = _centroid_sigma(
                kernel,
                local_variance[j, i],
                (cx, cy),
                coordinates,
                correlation,
            )

    largest = float(np.abs(offsets).max())
    beyond = np.abs(offsets) > CENTRING_TOLERANCE

    if sigmas is None:
        failing = beyond
    else:
        with np.errstate(divide="ignore"):
            ratio = np.where(
                sigmas > 0.0,
                np.abs(offsets) / np.where(sigmas > 0.0, sigmas, 1.0),
                np.inf,
            )
        failing = beyond & (ratio > CENTRING_Z)

    if not beyond.any():
        state = "pass"
    elif failing.any():
        state = "fail"
    else:
        state = "inconclusive"

    record.update(
        state=state,
        offsets=offsets.tolist(),
        sigma=None if sigmas is None else sigmas.tolist(),
        largest_offset=largest,
        beyond_tolerance=_listed(beyond),
        failing=_listed(failing),
        relation=_relation(offsets, sigmas),
    )

    if state == "fail":
        shown = _shown(failing, offsets, sigmas)
        remedy = (
            "Rebuild the kernel from more stars, or check that the stars are point "
            "sources."
            if sigmas is not None
            else "Check the centre of the file and its declarations."
        )
        raise PSFStageError(
            f"The kernel is not centred where its phase says: {shown}. The "
            f"tolerance is {CENTRING_TOLERANCE:g} px"
            + (
                f" and {CENTRING_Z:g} standard deviations of the offset."
                if sigmas is not None
                else "."
            )
            + f" {remedy}",
            record=record,
        )

    warnings: tuple[str, ...] = ()

    if state == "inconclusive":
        warnings = (
            "The centring of the kernel is inconclusive: the offsets of the window "
            f"centroid exceed {CENTRING_TOLERANCE:g} px at "
            f"{_shown(beyond, offsets, sigmas)}, within {CENTRING_Z:g} standard "
            "deviations of the noise of the kernel.",
        )

    return record, warnings


def _variance_argument(value: ArrayLike | None, side: int) -> FloatArray | None:
    """Return a validated variance of the kernel at every phase, or None."""
    if value is None:
        return None

    array = np.asarray(value)

    if array.dtype.kind not in "iuf":
        raise TypeError(
            f"kernel_variance must hold real numbers; got dtype {array.dtype}."
        )

    array = np.asarray(array, dtype=np.float64)

    if (
        array.ndim != 4
        or array.shape[:2] != (_FACTOR, _FACTOR)
        or array.shape[2] != array.shape[3]
        or array.shape[2] % 2 != 1
        or array.shape[2] > side
    ):
        raise ValueError(
            f"kernel_variance must have the shape ({_FACTOR}, {_FACTOR}, S, S), S "
            f"odd and at most the side of the kernel, {side}; got {array.shape}."
        )

    if not np.all(np.isfinite(array)) or np.any(array < 0.0):
        raise ValueError("kernel_variance must be finite and non-negative.")

    return array


def _embed(variance: FloatArray, reach: int) -> FloatArray:
    """Return the variance on the square of half-side ``reach`` about the centre."""
    footprint = variance.shape[-1] // 2
    side = 2 * reach + 1
    result = np.zeros((_FACTOR, _FACTOR, side, side))
    inner = min(footprint, reach)
    source = slice(footprint - inner, footprint + inner + 1)
    target = slice(reach - inner, reach + inner + 1)
    result[:, :, target, target] = variance[:, :, source, source]

    return result


def _correlation(value: ArrayLike, name: str) -> FloatArray:
    """Return a validated kernel of a stationary noise correlation."""
    kernel = np.asarray(value)

    if kernel.dtype.kind not in "iuf":
        raise TypeError(f"{name} must hold real numbers; got dtype {kernel.dtype}.")

    kernel = np.asarray(kernel, dtype=np.float64)

    if (
        kernel.ndim != 2
        or kernel.shape[0] != kernel.shape[1]
        or kernel.shape[0] % 2 != 1
    ):
        raise ValueError(
            f"{name} must be a square grid of lags of odd side; got the shape "
            f"{kernel.shape}."
        )

    if not np.all(np.isfinite(kernel)):
        raise ValueError(f"{name} must be finite.")

    centre = kernel.shape[0] // 2

    if kernel[centre, centre] != 1.0:
        raise ValueError(
            f"{name} must be 1 at its centre, the correlation of a pixel with "
            f"itself; got {kernel[centre, centre]!r}."
        )

    if np.max(np.abs(kernel - kernel[::-1, ::-1])) > 1.0e-12:
        raise ValueError(
            f"{name} must be symmetric under the inversion of the lags, rho(-k) = "
            "rho(k), as a stationary correlation is."
        )

    kernel = np.array(kernel, copy=True)
    kernel.setflags(write=False)

    return kernel


def _centroid_sigma(
    kernel: FloatArray,
    variance: FloatArray,
    centroid: tuple[float, float],
    coordinates: FloatArray,
    correlation: FloatArray | None,
) -> FloatArray:
    """Return the standard deviation of an iterated window centroid, per axis."""
    cx, cy = centroid
    dx = coordinates[None, :] - cx
    dy = coordinates[:, None] - cy
    weights = np.exp(-(dx**2 + dy**2) / (2.0 * WINDOW_SIGMA**2))
    weighted = weights * kernel
    total = float(weighted.sum())
    gradient = (weights * dx / total, weights * dy / total)
    inflation = np.empty((2, 2))
    inflation[0, 0] = float((weighted * dx * dx).sum())
    inflation[1, 1] = float((weighted * dy * dy).sum())
    inflation[0, 1] = inflation[1, 0] = float((weighted * dx * dy).sum())
    inflation /= WINDOW_SIGMA**2 * total
    scale = np.sqrt(variance)
    spread = np.empty((2, 2))

    for a in range(2):
        left = gradient[a] * scale

        for b in range(a, 2):
            right = gradient[b] * scale

            if correlation is not None:
                right = correlate(right, correlation, mode="constant", cval=0.0)

            spread[a, b] = spread[b, a] = float((left * right).sum())

    response = np.linalg.inv(np.eye(2) - inflation)
    covariance = response @ spread @ response.T

    return np.sqrt(np.clip(np.diag(covariance), 0.0, None))


def _relation(offsets: FloatArray, sigmas: FloatArray | None) -> dict[str, Any]:
    """Return the intercept and slope of the offsets on the phase, per axis."""
    result = {}

    for axis, name in enumerate(("x", "y")):
        phase = _GRID[:, axis]
        design = np.column_stack([np.ones_like(phase), phase])
        weights = np.linalg.solve(design.T @ design, design.T)
        values = weights @ offsets[:, axis]

        if sigmas is None:
            independent = bound = np.zeros(2)
        else:
            sigma = sigmas[:, axis]
            independent = np.sqrt((weights**2) @ (sigma**2))
            bound = np.abs(weights) @ sigma

        result[name] = {
            "intercept": float(values[0]),
            "slope": float(values[1]),
            "intercept_error_independent": float(independent[0]),
            "slope_error_independent": float(independent[1]),
            "intercept_error_bound": float(bound[0]),
            "slope_error_bound": float(bound[1]),
        }

    return result


def _listed(chosen: NDArray[np.bool_]) -> list[list[Any]]:
    """Return the phases and axes chosen, ``[p_x, p_y, axis]``."""
    return [
        [float(_GRID[index, 0]), float(_GRID[index, 1]), "xy"[axis]]
        for index, axis in zip(*np.nonzero(chosen), strict=True)
    ]


def _shown(
    chosen: NDArray[np.bool_], offsets: FloatArray, sigmas: FloatArray | None
) -> str:
    """Return the chosen offsets in words, the five largest first."""
    found = list(zip(*np.nonzero(chosen), strict=True))
    found.sort(key=lambda item: -abs(offsets[item]))
    parts = []

    for index, axis in found[:5]:
        px, py = _GRID[index]
        text = (
            f"{offsets[index, axis]:+.4f} px along {'xy'[axis]} at "
            f"({px:+.3f}, {py:+.3f})"
        )

        if sigmas is not None:
            text += f", sigma {sigmas[index, axis]:.4f} px"

        parts.append(text)

    more = len(found) - len(parts)

    return "; ".join(parts) + (f"; and {more} more" if more > 0 else "")


# --- The comparison with the stars ------------------------------------------------

PSF_CHECK_STAGE = "psf_check"
"""Name of the product of the comparison with the stars in the product store."""

PSF_CHECK_VERSION = 1
"""Version of the rules of the comparison; raising it changes every identity."""

_LEVERAGE_LIMIT = 1.0e-9
"""Smallest ``1 - h`` at a pixel of a star for which the star can be held out
of the kernel in closed form."""


@dataclass(frozen=True, kw_only=True)
class StarCheckSettings:
    """The settings of the comparison of a PSF with the stars of the image.

    The tolerances are interim values, declared until a calibration of the
    comparison on synthetic fields refers them to the target.

    Parameters
    ----------
    size_tolerance : float, default=0.01
        Tolerance of the size mode, in ``ln s``: one per cent in size. ``s``
        dilates the effective PSF, the pixel included, not the optical PSF:
        for a Gaussian optical PSF of 2.8 px, a dilation of the optics reads
        as 0.94 of itself.
    shear_tolerance : float, default=0.01
        Tolerance of each shear mode, in the second-moment ellipticity
        ``chi`` of :func:`mode_templates`, not ``(a - b) / (a + b)``.
    wing_tolerance : float, default=0.005
        Tolerance of the wing mode, a share of the flux of the star.
    fit_radius_fhalf : float, default=3.0
        Radius of the window of the fit of each star, in units of the
        half-maximum width of the kernel.
    wing_radii : tuple of float, default=(8.0, 20.0)
        The inner and the outer radius of the annulus of the wing mode, in
        pixels from the fitted centre of the star.
    accept_inconclusive : tuple of str, default=()
        The modes, among ``"size"``, ``"e1"``, ``"e2"`` and ``"wing"``, whose
        inconclusive state the user declares, recorded with the limitation
        of the mode. Only the size mode stops a PSF, so only the size mode of
        a PSF from a file needs it: declared, an inconclusive size mode is
        kept as a limitation instead of stopping, and its offset and
        standard error enter the size systematic at the target. The shears
        and the wing mode, while their tolerances are interim, and the size
        mode of a PSF made from the stars when it is inconclusive never
        stop, declared or not.
    models_fitted_on_these_stars : bool, default=False
        Declare that the models of a PSF from a file were fitted on these
        same stars, as the PSF model of a survey frame may be: the comparison
        is then in sample and its standard errors optimistic, which the
        record keeps. Refused for a PSF made from the stars, whose stars are
        held out of the kernel.

    Raises
    ------
    TypeError
        If a setting has the wrong type.
    ValueError
        If a setting is outside its range.
    """

    size_tolerance: float = 0.01
    shear_tolerance: float = 0.01
    wing_tolerance: float = 0.005
    fit_radius_fhalf: float = 3.0
    wing_radii: tuple[float, float] = (8.0, 20.0)
    accept_inconclusive: tuple[str, ...] = ()
    models_fitted_on_these_stars: bool = False

    def __post_init__(self) -> None:
        name = "StarCheckSettings"

        for key in (
            "size_tolerance",
            "shear_tolerance",
            "wing_tolerance",
            "fit_radius_fhalf",
        ):
            object.__setattr__(
                self, key, _positive(f"{name}.{key}", getattr(self, key))
            )

        inner, outer = _pair(f"{name}.wing_radii", self.wing_radii)

        if not 0.0 < inner < outer:
            raise ValueError(
                f"{name}.wing_radii must hold 0 < inner < outer; got "
                f"{self.wing_radii!r}."
            )

        object.__setattr__(self, "wing_radii", (inner, outer))
        declared = self.accept_inconclusive

        if not isinstance(declared, tuple) or not all(
            isinstance(mode, str) for mode in declared
        ):
            raise TypeError(f"{name}.accept_inconclusive must be a tuple of modes.")

        unknown = [mode for mode in declared if mode not in MODES]

        if unknown or len(set(declared)) != len(declared):
            raise ValueError(
                f"{name}.accept_inconclusive holds modes of {list(MODES)}, each once; "
                f"got {declared!r}."
            )

        if not isinstance(self.models_fitted_on_these_stars, bool):
            raise TypeError(f"{name}.models_fitted_on_these_stars must be a bool.")

    def tolerance(self, mode: str) -> float:
        """Return the tolerance of a mode."""
        return {
            "size": self.size_tolerance,
            "e1": self.shear_tolerance,
            "e2": self.shear_tolerance,
            "wing": self.wing_tolerance,
        }[mode]

    def as_record(self) -> dict[str, Any]:
        """Return the settings as JSON-compatible data."""
        return {
            "size_tolerance": self.size_tolerance,
            "shear_tolerance": self.shear_tolerance,
            "wing_tolerance": self.wing_tolerance,
            "fit_radius_fhalf": self.fit_radius_fhalf,
            "wing_radii": list(self.wing_radii),
            "accept_inconclusive": list(self.accept_inconclusive),
            "models_fitted_on_these_stars": self.models_fitted_on_these_stars,
        }


@dataclass(frozen=True, eq=False)
class PSFCheck:
    """The comparison of a PSF with the stars of the image.

    Build it with :func:`check_psf_against_stars`. Checks are not compared
    with ``==``: compare their identities.

    Parameters
    ----------
    identity : str
        Identity of the comparison, a SHA-256 digest: the identity of the PSF,
        the digest of the stars and of the image, the settings and the rules
        of this module.
    record : Mapping
        What the comparison measured, JSON-compatible: ``route``; ``stars``,
        the result of every star; ``modes``, the mean, its standard error,
        its degrees of freedom and its state for each mode; ``decision``;
        the settings, the noise, the sky, the limitations; stored read-only.
    warnings : tuple of str
        What the comparison records and shows.

    Raises
    ------
    TypeError
        If a field has the wrong type.
    ValueError
        If the identity is not a digest, or the record lacks a section.
    """

    identity: str
    record: Mapping[str, Any] = field(repr=False)
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        if not is_digest(self.identity):
            raise ValueError(
                "The identity of a PSF check is a SHA-256 digest; got "
                f"{self.identity!r}."
            )

        if not isinstance(self.record, Mapping):
            raise TypeError("PSFCheck.record must be a mapping.")

        missing = [
            key
            for key in ("route", "stars", "modes", "decision")
            if key not in self.record
        ]

        if missing:
            raise ValueError(f"PSFCheck.record lacks {missing}.")

        if not isinstance(self.warnings, tuple) or not all(
            isinstance(item, str) for item in self.warnings
        ):
            raise TypeError("PSFCheck.warnings must be a tuple of strings.")

        object.__setattr__(
            self,
            "record",
            MappingProxyType(canonical_value(self.record, where="psf_check.record")),
        )

    @property
    def route(self) -> str:
        """The way the PSF was made, ``"stars"`` or ``"file"``."""
        return self.record["route"]

    @property
    def stars(self) -> Sequence[Mapping[str, Any]]:
        """The result of every star."""
        return self.record["stars"]

    @property
    def modes(self) -> Mapping[str, Mapping[str, Any]]:
        """The mean, its standard error and its state for each mode."""
        return self.record["modes"]

    @property
    def decision(self) -> str:
        """``"pass"`` when every mode passes, or ``"pass_with_limitations"``
        when a mode in another state did not stop the PSF and is kept as a
        limitation."""
        return self.record["decision"]

    def product(self) -> StageProduct:
        """Return the comparison as a product of the store."""
        return StageProduct(
            stage=PSF_CHECK_STAGE,
            version=PSF_CHECK_VERSION,
            identity=self.identity,
            record=dict(self.record),
        )


class _DeletedKernel:
    """The kernel of a PSF made from the stars without one of its stars.

    ``images`` are the coefficient images of the phase quadratic without the
    star, ``(6, S, S)``, so the kernel is continuous in the phase. Its wings
    are the profile of the other stars, set to zero where negative and
    blended as the way from the stars blends them, at any phase.
    ``negative_rings_flux`` is the flux that setting the negative rings of
    that profile to zero adds to the zero phase of the kernel, as a share of
    its sum, as the build records it; None when the zero phase has no
    positive sum.
    """

    def __init__(
        self,
        images: FloatArray,
        phase: tuple[float, float],
        profile: Mapping[str, FloatArray],
        support_half: int,
        end: float,
    ) -> None:
        self.images = images
        self.phase = phase
        self.radius = np.asarray(profile["radius"], dtype=np.float64)
        measured = np.asarray(profile["value"], dtype=np.float64)
        self.value = np.clip(measured, 0.0, None)
        self.support_half = support_half
        self.end = end
        rings = _negative_rings(images, self.radius, measured, support_half, end)
        self.negative_rings_flux = None if rings is None else rings[0]

    def core(self, shift: Sequence[float]) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return the kernel and its derivatives in the phase, on the footprint."""
        px, py = self.phase[0] + shift[0], self.phase[1] + shift[1]
        b = self.images
        kernel = (
            b[0] + px * b[1] + py * b[2] + px**2 * b[3] + px * py * b[4] + py**2 * b[5]
        )
        along_x = b[1] + 2.0 * px * b[3] + py * b[4]
        along_y = b[2] + px * b[4] + 2.0 * py * b[5]

        return kernel, along_x, along_y

    def _blended(self, shift: Sequence[float]) -> tuple[FloatArray, float]:
        """Return the kernel on the support before its negative values are
        zeroed, and the sum of the core on the footprint."""
        px, py = self.phase[0] + shift[0], self.phase[1] + shift[1]
        quadratic, _, _ = self.core(shift)
        total = float(quadratic.sum())

        if not total > 0.0:
            raise ValueError(
                f"The kernel without the star has no positive flux at the phase "
                f"({px:+.3f}, {py:+.3f})."
            )

        half = self.support_half
        core_half = quadratic.shape[-1] // 2
        size = 2 * half + 1
        core = np.zeros((size, size))
        start = half - core_half
        core[start : start + quadratic.shape[0], start : start + quadratic.shape[0]] = (
            quadratic / total
        )
        offsets = np.arange(size, dtype=np.float64) - half
        distance = np.hypot(offsets[None, :] + px, offsets[:, None] + py)
        wings = np.where(
            distance < self.end, np.interp(distance, self.radius, self.value), 0.0
        )
        blend = np.clip((distance - WING_START) / WING_BLEND, 0.0, 1.0)

        return (1.0 - blend) * core + blend * wings, total

    def wing(
        self, shift: Sequence[float], dx: NDArray[np.intp], dy: NDArray[np.intp]
    ) -> tuple[FloatArray, float]:
        """Return the kernel of unit sum at pixel offsets, and its scale.

        The scale is the sum of the core on the footprint times the sum of
        the blended kernel before its normalisation: the flux of the whole
        kernel in the units in which the core was fitted.
        """
        blended, total = self._blended(shift)
        kernel = np.clip(blended, 0.0, None)
        scale = float(kernel.sum())
        half = self.support_half

        return kernel[dy + half, dx + half] / scale, total * scale

    def clipped_share(self, shift: Sequence[float]) -> float | None:
        """Return the share of the sum of the kernel that setting its negative
        values to zero removes, at the phase moved by ``shift``; None when the
        kernel has no positive sum before the clip."""
        blended, _ = self._blended(shift)
        whole = float(blended.sum())

        if not whole > 0.0:
            return None

        return float(np.where(blended < 0.0, -blended, 0.0).sum() / whole)


class _ModelKernel:
    """The kernel of a model of the PSF at the position of a star.

    The model is read as it is: it has no profile of its own whose negative
    rings it would set to zero, so ``negative_rings_flux`` is None.
    """

    negative_rings_flux = None

    def __init__(
        self, evaluator: EffectiveEvaluator, phase: tuple[float, float], half: int
    ) -> None:
        self.evaluator = evaluator
        self.phase = phase
        self.half = half

    def core(self, shift: Sequence[float]) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return the kernel and its derivatives in the phase, on the footprint."""
        px, py = self.phase[0] + shift[0], self.phase[1] + shift[1]
        step = DERIVATIVE_STEP
        kernel = self.evaluator.kernel((px, py), self.half)
        along_x = (
            self.evaluator.kernel((px + step, py), self.half)
            - self.evaluator.kernel((px - step, py), self.half)
        ) / (2.0 * step)
        along_y = (
            self.evaluator.kernel((px, py + step), self.half)
            - self.evaluator.kernel((px, py - step), self.half)
        ) / (2.0 * step)

        return kernel, along_x, along_y

    def wing(
        self, shift: Sequence[float], dx: NDArray[np.intp], dy: NDArray[np.intp]
    ) -> tuple[FloatArray, float]:
        """Return the kernel at pixel offsets, per unit flux, and a scale of 1."""
        px, py = self.phase[0] + shift[0], self.phase[1] + shift[1]

        return self.evaluator(dx + px, dy + py), 1.0

    def clipped_share(self, shift: Sequence[float]) -> None:
        """Return None: the model is read as it is, without a clip."""
        return None


def check_psf_against_stars(
    image: ArrayLike,
    stars: Sequence[Mapping[str, Any]],
    *,
    psf: ImagePSF | None = None,
    build: StarsBuild | None = None,
    models: Mapping[int, ImagePSF] | None = None,
    labels: ArrayLike,
    excluded: ArrayLike,
    sky: BuilderSettings,
    gain: float | None,
    noise_correlation: ArrayLike | None,
    settings: StarCheckSettings,
) -> PSFCheck:
    """Compare a PSF with the stars of the image, as modes with three states.

    Exactly one of ``build`` (a PSF made from the stars) or ``models`` (a
    model of a PSF from a file made at the position of each star) is given.
    Each star is compared with a kernel that it did not make:

    1. the kernel: for a PSF made from the stars, the kernel without the
       star, ``K_(-i)(p) = sum_(j != i) a_j^(-i)(p) p_j``, in closed form from
       the coefficients of the fit without it, with the clipped pixels, and
       continuous in the phase through the phase quadratic; for a PSF from a
       file, the model at the star (:func:`effective_evaluator`), evaluated
       at the fitted centre, not at the nearest of the 121 phases;
    2. the fit, within ``fit_radius_fhalf`` half-maximum widths of the
       centre, by generalised least squares linearised about ``f = 1``,
       ``delta = 0`` and iterated: the normalised star ``p_i = f K(p_i +
       delta) + a_s T_s + a_1 T_e1 + a_2 T_e2``, with the covariance of the
       pixels ``S R S``, ``S`` their standard deviations and ``R`` the noise
       correlation. The templates at the phase of the star are the
       derivatives of a kernel without noise: for a PSF from a file those of
       :func:`mode_templates` of the model; for a PSF made from the stars
       those of its smooth model, 14 circular Gaussians of widths ``0.35 *
       1.3**j`` px with non-negative coefficients fitted to the effective PSF
       within ``3 F_half + 2`` px of the window centroid of the zero phase,
       taken about the window centroid of the kernel at the phase of the
       star, the largest residual of that fit recorded: the differences of a
       kernel made from the stars amplify its noise, and on 16 stars of a
       tile they read about 0.4 of a true difference of size. For a PSF made
       from the stars the variance of a pixel is that of the deleted
       residual, ``V_ik + sum_(j != i) (H_ij / (1 - h_i))**2 V_jk`` with the
       hat matrix of that pixel; for a PSF from a file the star's own
       ``s_i**2 / F_i**2 + max(K_k, 0) / (g F_i)``, without a floor. The sky
       is held at the value of the far ring of the star. A pixel that the
       build clipped from the star, an outlier of the star, stays out of its
       fit. ``a_s``, ``a_1`` and ``a_2`` are the size, ``ln s``, and the
       shears, ``chi``, of the star relative to the kernel, in units of its
       flux in the window; the linear templates read ``ln s`` with a term of
       about ``-(ln s)**2``, 1 per cent of the mode at a size change of
       1 per cent;
    3. the wing mode, outside the fit window: ``[EE_star(20) - EE_star(8)] -
       [EE_kernel(20) - EE_kernel(8)]``, the share of the fitted flux of the
       star between 8 and 20 px of its fitted centre less that of the kernel,
       on the same pixels: the other sources and the excluded pixels are left
       out of both, and the share of the kernel's light they hold is recorded;
       a pixel that departs from the fitted kernel ``f K`` by more than
       ``WING_CLIP`` standard deviations of its noise, such as a cosmic ray,
       leaves both too, its count and its excess light over the fitted flux
       recorded. Its standard error is the noise of the annulus, the
       variances of its pixels summed, times the correlation factor. The
       kernel's wings are, for a PSF made from the stars, the profile of the
       other stars, and for a PSF from a file the model's own (made from the
       other stars when the caller built the models with ``wings:
       "stars"``). The share of the sum of the kernel without the star that
       setting its negative values to zero removes is recorded with the
       wing, ``kernel_clipped_share``, and with the star the flux that
       setting the negative rings of the profile of the other stars to zero
       adds to the zero phase of that kernel, ``kernel_negative_rings_flux``,
       as the build records its own: both None for a model, read as it is;
    4. the reduced chi-square of the fit of each star, with a flag at a
       family-wise level of 5 per cent over the stars (Sidak): an outlier
       diagnostic, never a test;
    5. for a PSF made from the stars, the size of every star against one
       common reference, the smooth model put on the 121 phases, compared as
       a model of a PSF from a file: the sizes from which
       :func:`psf_at_target` takes the scatter of the stars and the plane,
       recorded in ``record["reference"]`` without a state; and the
       effective position of the kernel, ``(x_K, y_K) = sum_i abar_i (x_i,
       y_i)`` at the window centroids of the stars of the build, ``abar_i``
       the mean over the 121 phases of the weight ``a_i(p) = x(p)^T A_i`` of
       star ``i`` in the kernel at the phase ``p``, ``x(p) = (1, p_x, p_y,
       p_x**2, p_x p_y, p_y**2)`` and ``A = (X^T W X)^-1 X^T W`` the
       coefficients of the phase regression without the clipping, so that
       ``sum_i abar_i = 1``: the renderer convolves every phase, so an
       extended target sees all of them. It is recorded in
       ``record["build"]["kernel_position"]``. A PSF from a file has no such
       position: its models are made at each star.

    Over the stars, for each mode, the inverse-variance mean (weights
    ``1 / sigma_i**2``, ``sigma_i`` the standard error of the fit), its
    standard error from the jackknife over the stars,
    ``sqrt((N - 1) / N sum (m_(-i) - m)**2)``, and ``nu = N_eff - 1`` with
    Kish's number of the weights, give the state of :func:`three_states`
    against the mode's tolerance. Only the size mode stops: a size mode
    that fails stops; an inconclusive one stops a PSF from a file unless it
    is declared in ``accept_inconclusive``, and never stops a PSF made from
    the stars. The shears and the wing mode never stop while their
    tolerances are interim, until a calibration of the comparison on
    synthetic fields refers them to the target. Every mode in a state other
    than pass that does not stop gives a warning that names the mode, its
    state, its mean and its standard error, and is recorded as a limitation
    with its declaration, if any; the decision is then
    ``"pass_with_limitations"``. For a PSF from a
    file, the slope of the sizes of the stars on the size that each model
    predicts at its star, ``ln(F_half_i / F_half_target)``, is recorded with
    its standard error: 0 if the image follows the pattern of the models, -1
    if it has none.

    Parameters
    ----------
    image : array-like
        The image, sky included; finite outside the excluded pixels.
    stars : sequence of Mapping
        The stars, each with ``label``, ``x``, ``y`` and ``half_size``, and
        optionally ``peak_sigma`` and ``psf_size``, as
        :class:`~baymorph.preparation.psf.stars.StarSelection` holds them.
        With ``build``, the stars of the selection of the build: the stars
        kept by the build are compared, and the others recorded with the cut
        by which the build dropped them. With ``models``, each star is cut on
        the footprint as the way from the stars cuts it; a star that cannot
        be cut is recorded with its cut and the reason, and a warning names
        it.
    psf : ImagePSF, optional
        With ``models``, the model at the target, recorded and used as the
        reference of the predicted sizes. None with ``build``.
    build : StarsBuild, optional
        A PSF made from the stars, with the state of its fit.
    models : Mapping of int to ImagePSF, optional
        For a PSF from a file: the model made at the position of each star,
        by its index in ``stars``, one for every star.
    labels : array-like of int
        The segmentation of the detection, the shape of ``image``.
    excluded : array-like of bool
        The excluded pixels, ``True`` = excluded, the shape of ``image``.
    sky : BuilderSettings
        The far ring of each star, where its sky and its noise are measured,
        and the growth of the masks of the other sources. With ``build``, the
        radii and the growth of the build.
    gain : float or None
        The effective gain, such that the variance of the light of a source
        ``m`` is ``m / g``; None declares the variance of the light absent,
        which the record keeps. With ``build``, the gain of the build.
    noise_correlation : array-like or None
        The stationary correlation of the noise of the image, on a square
        grid of lags of odd side, 1 at its centre and symmetric, with a sum
        of at least 1; None for white noise. With ``build``, the correlation
        of the build.
    settings : StarCheckSettings
        The tolerances, the windows and the declarations.

    Returns
    -------
    PSFCheck
        The comparison, when the size mode does not stop.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If an argument is outside its range, contradicts another or the
        build, or a model is missing, or the support of a kernel does not
        reach the outer wing radius.
    PSFStageError
        If the size mode fails, the size mode of a PSF from a file is
        inconclusive and not declared, no star can be compared, or a cutout
        of a star holds excluded pixels; its record holds the record built
        so far, with every star and mode measured.
    """
    if not isinstance(settings, StarCheckSettings):
        raise TypeError(
            "check_psf_against_stars takes StarCheckSettings, not "
            f"{type(settings).__name__}."
        )

    if not isinstance(sky, BuilderSettings):
        raise TypeError(
            "check_psf_against_stars takes the far ring as BuilderSettings, not "
            f"{type(sky).__name__}."
        )

    if (build is None) == (models is None):
        raise ValueError(
            "check_psf_against_stars takes exactly one of build, a PSF made from "
            "the stars, and models, the models of a PSF from a file at the stars."
        )

    data, segments, mask = _arrays(image, labels, excluded)
    star_list = _stars(stars)

    if gain is not None:
        gain = _positive("gain", gain)

    correlation = None

    if noise_correlation is not None:
        correlation = _correlation(noise_correlation, "noise_correlation")

        if float(correlation.sum()) < 1.0:
            raise ValueError(
                "noise_correlation must sum to at least 1, as the way from the "
                "stars requires."
            )

    factor = 1.0 if correlation is None else math.sqrt(float(correlation.sum()))
    warnings: list[str] = []
    limitations: list[dict[str, Any]] = []
    record: dict[str, Any] = {
        "stage": PSF_CHECK_STAGE,
        "version": PSF_CHECK_VERSION,
        "settings": settings.as_record(),
        "limitations": limitations,
        "noise": {
            "gain": gain,
            "source_variance_absent": gain is None,
            "correlation": (
                None
                if correlation is None
                else {
                    "side": int(correlation.shape[0]),
                    "sum": float(correlation.sum()),
                    "digest": array_sha256(correlation),
                }
            ),
            "correlation_factor": factor,
        },
        "sky": {
            "sky_inner_radius": float(sky.sky_inner_radius),
            "sky_outer_radius": float(sky.sky_outer_radius),
            "mask_growth_pixels": int(sky.mask_growth_pixels),
        },
    }

    if gain is None:
        limitations.append(
            {
                "declaration": "gain",
                "reason": (
                    "no variance of the light of the stars: their pixels carry the "
                    "noise of the sky only"
                ),
            }
        )
        warnings.append(
            "The variance of the light of the stars is declared absent: the fits "
            "of the stars carry the noise of the sky only."
        )

    smooth = None

    if build is not None:
        route = "stars"
        inputs, upstream, smooth = _inputs_from_build(
            build, psf, star_list, gain, correlation, sky, settings, record
        )
    else:
        route = "file"
        inputs, upstream = _inputs_from_models(
            data, segments, mask, star_list, psf, models, gain, sky, settings, record
        )
        left_out = _left_out_words(record["entries"])

        if left_out is not None:
            warnings.append(f"{left_out[0].upper()}{left_out[1:]}.")

        if settings.models_fitted_on_these_stars:
            limitations.append(
                {
                    "declaration": "models_fitted_on_these_stars",
                    "reason": (
                        "the models were fitted on these stars: the comparison is in "
                        "sample and its standard errors are optimistic"
                    ),
                }
            )
            warnings.append(
                "The models were declared fitted on these same stars: the comparison "
                "is in sample, and its standard errors are optimistic."
            )

    record["route"] = route

    if not inputs:
        raise PSFStageError(
            "No star can be compared with the PSF: the record says why each was "
            "left out. Select other stars.",
            record={**record, "stars": [], "modes": {}, "decision": "stop"},
        )

    results = [
        _compare_star(
            star, data, segments, mask, gain, correlation, factor, sky, settings
        )
        for star in inputs
    ]
    _flag_chi2(results, warnings)
    record["stars"] = results
    modes = {
        mode: _mode_summary(results, mode, settings.tolerance(mode)) for mode in MODES
    }
    record["modes"] = modes

    if route == "file":
        record["size_pattern"] = _size_pattern(results)
    elif build is not None and smooth is not None:
        record["reference"] = _reference_sizes(
            inputs, smooth, build.psf.cube.shape[-1], gain, correlation, settings
        )

    stops = []

    for mode, summary in modes.items():
        state = summary["state"]

        if state == "pass":
            continue

        shown = (
            f"mean {_maybe(summary['mean'], '+.4g')}, standard error "
            f"{_maybe(summary.get('se'))}"
        )

        if _stops(mode, state, route, settings):
            stops.append(f"{mode} {state}: {shown}, {summary['reason']}")
            continue

        declared = state == "inconclusive" and mode in settings.accept_inconclusive
        kept = _kept_words(mode, route, declared)
        verb = "fails" if state == "fail" else "is inconclusive"
        limitations.append(
            {
                "declaration": "accept_inconclusive" if declared else None,
                "reason": f"the {mode} mode {verb}: {kept}",
                "mode": mode,
                "state": state,
                "mean": summary["mean"],
                "se": summary.get("se"),
                "tolerance": summary["tolerance"],
            }
        )
        warnings.append(
            f"The {mode} mode of the comparison with the stars {verb} "
            f"({shown}, tolerance {summary['tolerance']:g}): {kept}."
        )

    record["warnings"] = list(warnings)

    if stops:
        record["decision"] = "stop"
        raise PSFStageError(
            "The PSF does not agree with the stars of the image: "
            + "; ".join(stops)
            + ". Only the size mode stops: a size mode that fails, or, for a PSF "
            "from a file, an inconclusive one that accept_inconclusive does not "
            "declare. Check the PSF; an inconclusive size mode of a PSF from a "
            "file may be declared, which the record keeps as a limitation.",
            record=record,
        )

    record["decision"] = (
        "pass_with_limitations"
        if any("mode" in item for item in limitations)
        else "pass"
    )
    identity = stage_identity(
        stage=PSF_CHECK_STAGE,
        version=PSF_CHECK_VERSION,
        settings={
            "route": route,
            "settings": settings.as_record(),
            "rule": rule(),
            "stars": _stars_digest(star_list),
            "sky": record["sky"],
            "noise": record["noise"],
            "models": record.get("models"),
        },
        upstream={
            **upstream,
            "image": array_sha256(data),
            "labels": array_sha256(segments),
            "excluded": array_sha256(mask),
        },
    )
    record["identity"] = identity

    return PSFCheck(identity=identity, record=record, warnings=tuple(warnings))


def _inputs_from_build(
    build: StarsBuild,
    psf: ImagePSF | None,
    star_list: list[Mapping[str, Any]],
    gain: float | None,
    correlation: FloatArray | None,
    sky: BuilderSettings,
    settings: StarCheckSettings,
    record: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, str], _SmoothModel]:
    """Return the stars of a PSF made from the stars, each held out in turn.

    The templates of every star are those of the smooth model of the PSF,
    fitted once (:func:`_smooth_model`), recorded in ``record["smooth"]`` and
    returned.
    """
    if not isinstance(build, StarsBuild):
        raise TypeError(f"build must be a StarsBuild, not {type(build).__name__}.")

    if psf is not None:
        raise ValueError(
            "A PSF made from the stars is compared through its build: pass build "
            "alone, without psf."
        )

    if settings.models_fitted_on_these_stars:
        raise ValueError(
            "models_fitted_on_these_stars is a declaration of a PSF from a file: the "
            "stars of a PSF made from the stars are held out of its kernel."
        )

    fit = build.fit
    made = build.psf.record["settings"]["settings"]

    if gain != fit.gain:
        raise ValueError(
            f"The gain of the comparison, {gain!r}, is not the gain of the build, "
            f"{fit.gain!r}."
        )

    if not _same_correlation(correlation, fit.noise_correlation):
        raise ValueError(
            "The noise correlation of the comparison is not the one of the build."
        )

    for key in ("sky_inner_radius", "sky_outer_radius", "mask_growth_pixels"):
        if made[key] != getattr(sky, key):
            raise ValueError(
                f"The far ring of the comparison has {key} = {getattr(sky, key)!r}, "
                f"the build {made[key]!r}: compare with the radii of the build."
            )

    support_half = build.psf.cube.shape[-1] // 2
    _check_reach(support_half, settings, "the PSF of the build")
    by_label = {
        int(star["label"]): (index, star) for index, star in enumerate(star_list)
    }
    count = len(fit.windows)
    side = 2 * fit.half + 1
    pixels = side * side
    coefficients = fit.coefficients.reshape(REGRESSION_TERMS, count, pixels)
    windows = fit.windows.reshape(count, pixels)
    variances = fit.variances.reshape(count, pixels)
    images = np.einsum("mik,ik->mk", coefficients, windows)
    evaluator = effective_evaluator(build.psf.cube)
    smooth = _smooth_model(evaluator, build.psf.width, fit.half)
    design = _design(fit.phases)
    flat = coefficients.reshape(REGRESSION_TERMS, count * pixels)
    entries: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    kept = set()

    for i in range(count):
        label = int(fit.labels[i])

        if label not in by_label:
            raise ValueError(
                f"The stars do not hold the star of label {label} of the build: pass "
                "the stars of the selection of the build."
            )

        index, star = by_label[label]
        kept.add(index)
        weights = (design[i] @ flat).reshape(count, pixels)
        leverage = weights[i]
        entry = {"index": index, "label": label, "fate": "compared"}
        entries.append(entry)

        if np.any(1.0 - leverage <= _LEVERAGE_LIMIT):
            entry.update(
                fate="not_compared",
                reason=(
                    "its leverage is 1 at a pixel of its window: it cannot be held "
                    "out of the kernel"
                ),
            )
            continue

        lift = 1.0 / (1.0 - leverage)
        residual = windows[i] - design[i] @ images
        deleted = images - coefficients[:, i, :] * (residual * lift)[None, :]
        others = np.delete(np.arange(count), i)
        spread = variances[i] + np.sum(
            (weights[others] * lift[None, :]) ** 2 * variances[others], axis=0
        )
        profile = combine_profiles(
            [
                {
                    "radius": fit.ring_radius[j],
                    "value": fit.ring_value[j],
                    "error": fit.ring_error[j],
                }
                for j in others
            ]
        )
        phase = (float(fit.phases[i, 0]), float(fit.phases[i, 1]))
        x, y = float(fit.positions[i, 0]), float(fit.positions[i, 1])
        inputs.append(
            {
                "index": index,
                "label": label,
                "position": (x, y),
                "phase": phase,
                "centre": (
                    int(math.floor(x + phase[0] + 0.5)),
                    int(math.floor(y + phase[1] + 0.5)),
                ),
                "flux": float(fit.fluxes[i]),
                "sky": float(fit.skies[i]),
                "noise": float(fit.noises[i]),
                "window": fit.windows[i],
                "variance": spread.reshape(side, side),
                "kernel": _DeletedKernel(
                    deleted.reshape(REGRESSION_TERMS, side, side),
                    phase,
                    profile,
                    support_half,
                    float(fit.ring_edges[-1]),
                ),
                "templates": _smooth_templates(evaluator, smooth, phase, fit.half),
                "width": build.psf.width,
                "selection": star,
                "clipped": fit.clipped[i],
            }
        )

    dropped_by_build = {
        int(entry["label"]): entry
        for entry in build.psf.record.get("stars", ())
        if entry.get("fate") == "dropped"
    }

    for index, star in enumerate(star_list):
        if index not in kept:
            cause = dropped_by_build.get(int(star["label"]))
            entries.append(
                {
                    "index": index,
                    "label": int(star["label"]),
                    "fate": "not_in_the_build",
                    "reason": (
                        "the build dropped it, so it is not in the kernel"
                        if cause is None
                        else f"the build dropped it by its cut {cause['cut']}, "
                        f"{cause['reason']}, so it is not in the kernel"
                    ),
                    **({} if cause is None else {"cut": cause["cut"]}),
                }
            )

    record["build"] = {
        "identity": build.psf.identity,
        "n_stars": count,
        "n_effective": float(build.psf.record["regression"]["n_effective"]),
        "width": build.psf.width,
        "floor": float(fit.floor),
        "kernel_position": _kernel_position(fit),
    }
    record["smooth"] = {
        **smooth.as_record(),
        "rule": (
            "the circular Gaussians of the widths, coefficients c_j >= 0 by "
            "non-negative least squares on the effective PSF of the cube sampled "
            "every 2/11 px within radius px of the window centroid of the zero "
            "phase, centre px from the centre of the PSF; residual, the largest "
            "|K - E| / max E over those samples, which the noise of the kernel at "
            "the extreme phases sets, and residual_rms, its root mean square; the "
            "templates of every star are its derivatives about the window "
            "centroid of the kernel at the phase of the star"
        ),
    }
    record["entries"] = sorted(entries, key=lambda item: item["index"])

    return inputs, {"psf": build.psf.identity}, smooth


def _kernel_position(fit: StarsFit) -> dict[str, Any]:
    """Return the effective position of the kernel of a PSF made from the stars.

    The kernel at the phase ``p`` is the affine combination of the stars
    ``sum_i a_i(p) p_i``, ``a_i(p) = x(p)^T A_i``, with the coefficients of the
    phase regression without the clipping, ``A = (X^T W X)^-1 X^T W``, whose
    weights sum to 1 at every phase. The renderer convolves every phase, so an
    extended target sees all of them: their mean over the 121 phases,
    ``abar_i``, also sums to 1, and ``sum_i abar_i (x_i, y_i)``, at the window
    centroids of the stars, is where a plane of the sizes of the stars gives
    the size of the kernel.
    """
    coefficients = _coefficients(
        fit.design, fit.weights, np.zeros(len(fit.weights), dtype=bool)
    )
    shares = _design(_GRID).mean(axis=0) @ coefficients
    x, y = shares @ fit.positions

    return {
        "x": float(x),
        "y": float(y),
        "rule": (
            "sum_i abar_i (x_i, y_i) over the stars of the build at their window "
            "centroids, abar_i the mean over the 121 phases of the weight x(p)^T "
            "A_i of star i in the kernel at the phase p, A = (X^T W X)^-1 X^T W "
            "the coefficients of the phase regression without the clipping; the "
            "weights sum to 1, so under a plane of the sizes of the stars the size "
            "of the kernel is the plane's at this position"
        ),
    }


def _inputs_from_models(
    data: FloatArray,
    segments: NDArray[np.int64],
    mask: NDArray[np.bool_],
    star_list: list[Mapping[str, Any]],
    psf: ImagePSF | None,
    models: Mapping[int, ImagePSF] | None,
    gain: float | None,
    sky: BuilderSettings,
    settings: StarCheckSettings,
    record: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Return the stars of a PSF from a file, each with the model at it."""
    if not isinstance(models, Mapping):
        raise TypeError("models must map the index of each star to an ImagePSF.")

    missing = [index for index in range(len(star_list)) if index not in models]
    extra = [
        key
        for key in models
        if not (
            isinstance(key, Integral)
            and not isinstance(key, bool)
            and 0 <= key < len(star_list)
        )
    ]

    if missing or extra:
        raise ValueError(
            f"models must hold one model for every star, by its index in stars: "
            f"missing {missing}, unknown keys {extra}."
        )

    for key, model in models.items():
        if not isinstance(model, ImagePSF):
            raise TypeError(f"models[{key}] must be an ImagePSF.")

    if psf is not None and not isinstance(psf, ImagePSF):
        raise TypeError(f"psf must be an ImagePSF or None, not {type(psf).__name__}.")

    if not star_list:
        raise ValueError("The stars are empty: give the stars of the selection.")

    half = min(int(star["half_size"]) for star in star_list)
    usable, entries = _extract(data, segments, mask, star_list, half, sky)
    evaluators: dict[int, EffectiveEvaluator] = {}
    inputs: list[dict[str, Any]] = []

    for star in usable:
        entry = star["entry"]
        index = int(entry["index"])
        model = models[index]
        _check_reach(model.cube.shape[-1] // 2, settings, f"the model of star {index}")

        if id(model) not in evaluators:
            evaluators[id(model)] = effective_evaluator(model.cube)

        evaluator = evaluators[id(model)]
        phase = (float(star["phase"][0]), float(star["phase"][1]))
        templates = mode_templates(evaluator, phase, half=half)
        normalised = templates.kernel / templates.kernel.sum()
        flux = float(star["flux"])
        noise = float(star["noise"])
        variance = (noise / flux) ** 2 + (
            0.0 if gain is None else np.clip(normalised, 0.0, None) / (gain * flux)
        )
        x, y = float(star["x"]), float(star["y"])
        inputs.append(
            {
                "index": index,
                "label": int(entry["label"]),
                "position": (x, y),
                "phase": phase,
                "centre": (
                    int(math.floor(x + phase[0] + 0.5)),
                    int(math.floor(y + phase[1] + 0.5)),
                ),
                "flux": flux,
                "sky": float(star["sky"]),
                "noise": noise,
                "window": star["window"] / flux,
                "variance": np.broadcast_to(variance, normalised.shape),
                "kernel": _ModelKernel(evaluator, phase, half),
                "templates": templates,
                "width": model.width,
                "model_identity": model.identity,
                "selection": star_list[index],
            }
        )

    reference = None if psf is None else psf.width
    record["models"] = [
        {
            "index": index,
            "identity": models[index].identity,
            "width": models[index].width,
        }
        for index in range(len(star_list))
    ]
    record["psf"] = (
        None
        if psf is None
        else {
            "identity": psf.identity,
            "width": psf.width,
        }
    )
    record["entries"] = [dict(entry) for entry in entries]

    for item in inputs:
        widths = math.log(item["width"])
        base = (
            math.log(reference)
            if reference is not None
            else float(
                np.mean([math.log(model["width"]) for model in record["models"]])
            )
        )
        item["predicted_size"] = widths - base

    return inputs, ({} if psf is None else {"psf": psf.identity})


def _reference_sizes(
    inputs: Sequence[Mapping[str, Any]],
    smooth: _SmoothModel,
    side: int,
    gain: float | None,
    correlation: FloatArray | None,
    settings: StarCheckSettings,
) -> dict[str, Any]:
    """Return the size modes of the stars of a PSF made from them, against one
    common reference.

    The reference is the smooth model of the PSF put on the 121 phases of the
    support, each phase of unit sum: a cube without noise, the same for every
    star. Each star is compared with it as a star is compared with a model of
    a PSF from a file: the kernel of the reference at the fitted centre, the
    templates of :func:`mode_templates` of the reference, the star's own
    variance ``s**2 / F**2 + max(K, 0) / (g F)`` without a floor, the fit
    within ``fit_radius_fhalf`` half-maximum widths of the reference, the
    pixels that the build clipped left out. The sizes of the stars then share
    one reference, so their scatter is the scatter of the stars, which the
    kernels without each star, made from the other stars, would mix with the
    scatter of those stars. No state is given: the comparison with the kernels
    without each star tests the PSF.
    """
    cube = smooth.cube(side)
    evaluator = effective_evaluator(cube)
    width = half_maximum_width(cube)
    rows = []

    for star in inputs:
        window = star["window"]
        half = window.shape[0] // 2
        phase = star["phase"]
        templates = mode_templates(evaluator, phase, half=half)
        unit = templates.kernel / templates.kernel.sum()
        flux = float(star["flux"])
        variance = (float(star["noise"]) / flux) ** 2 + (
            0.0 if gain is None else np.clip(unit, 0.0, None) / (gain * flux)
        )
        offsets = np.arange(2 * half + 1, dtype=np.float64) - half
        distance = np.hypot(offsets[None, :] + phase[0], offsets[:, None] + phase[1])
        mask = distance <= settings.fit_radius_fhalf * width

        if star.get("clipped") is not None:
            mask = mask & ~star["clipped"]

        fit = _fit_star(
            window,
            np.broadcast_to(variance, unit.shape),
            mask,
            _ModelKernel(evaluator, phase, half),
            templates,
            correlation,
        )
        theta, errors = fit["theta"], fit["errors"]
        selection = star["selection"]
        rows.append(
            {
                "index": star["index"],
                "label": star["label"],
                "x": star["position"][0],
                "y": star["position"][1],
                "amplitude": float(theta[0]),
                "shift": [float(theta[1]), float(theta[2])],
                "size": float(theta[3]),
                "size_error": float(errors[3]),
                "e1": float(theta[4]),
                "e1_error": float(errors[4]),
                "e2": float(theta[5]),
                "e2_error": float(errors[5]),
                "fit_pixels": fit["pixels"],
                "converged": fit["converged"],
                "peak_sigma": _optional_number(selection.get("peak_sigma")),
                "psf_size": _optional_number(selection.get("psf_size")),
            }
        )

    return {
        "stars": rows,
        "width": width,
        "rule": (
            "the smooth model of the PSF on the 121 phases of the support, each of "
            "unit sum, compared with every star as a model of a PSF from a file: "
            "its kernel at the fitted centre and its templates, the star's own "
            "variance without a floor, the pixels clipped by the build left out; "
            "the sizes of the stars against this one reference give the scatter "
            "and the plane of the PSF at the target"
        ),
    }


def _check_reach(support_half: int, settings: StarCheckSettings, what: str) -> None:
    """Refuse a kernel whose support does not reach the annulus of the wings.

    The annulus is read on the square of half-side ``ceil(outer) + 1`` about
    the centre of the window of the star, and the kernel at the fitted phase
    must reach one pixel beyond it.
    """
    needed = math.ceil(settings.wing_radii[1]) + 2

    if support_half < needed:
        raise ValueError(
            f"The support of {what} has a half-side of {support_half} px, below the "
            f"{needed} px that the outer wing radius of {settings.wing_radii[1]:g} px "
            "needs. Make the PSF on a larger support."
        )


def _same_correlation(first: FloatArray | None, second: FloatArray | None) -> bool:
    """Return whether two kernels of the noise correlation are the same."""
    if first is None or second is None:
        return first is None and second is None

    return first.shape == second.shape and bool(np.array_equal(first, second))


def _compare_star(
    star: Mapping[str, Any],
    data: FloatArray,
    segments: NDArray[np.int64],
    mask: NDArray[np.bool_],
    gain: float | None,
    correlation: FloatArray | None,
    factor: float,
    sky: BuilderSettings,
    settings: StarCheckSettings,
) -> dict[str, Any]:
    """Return the fit of one star, its modes and its wing."""
    window = star["window"]
    side = window.shape[0]
    half = side // 2
    phase = star["phase"]
    offsets = np.arange(side, dtype=np.float64) - half
    distance = np.hypot(offsets[None, :] + phase[0], offsets[:, None] + phase[1])
    fit_mask = distance <= settings.fit_radius_fhalf * star["width"]
    clipped = star.get("clipped")
    left_out = 0

    if clipped is not None:
        # A pixel that the build clipped from the star is an outlier of the
        # star, out of the kernel; it stays out of the fit of the star too.
        left_out = int(np.count_nonzero(fit_mask & clipped))
        fit_mask = fit_mask & ~clipped

    fit = _fit_star(
        window,
        star["variance"],
        fit_mask,
        star["kernel"],
        star["templates"],
        correlation,
    )
    theta, errors = fit["theta"], fit["errors"]
    selection = star["selection"]
    result: dict[str, Any] = {
        "index": star["index"],
        "label": star["label"],
        "x": star["position"][0],
        "y": star["position"][1],
        "phase": list(phase),
        "window_centre": list(star["centre"]),
        "flux": star["flux"],
        "sky": star["sky"],
        "noise": star["noise"],
        "kernel_width": star["width"],
        "fit_pixels": fit["pixels"],
        "clipped_pixels_left_out": left_out,
        "converged": fit["converged"],
        "iterations": fit["iterations"],
        "amplitude": float(theta[0]),
        "shift": [float(theta[1]), float(theta[2])],
        "shift_error": [float(errors[1]), float(errors[2])],
        "size": float(theta[3]),
        "size_error": float(errors[3]),
        "e1": float(theta[4]),
        "e1_error": float(errors[4]),
        "e2": float(theta[5]),
        "e2_error": float(errors[5]),
        "chi2": fit["chi2"],
        "dof": fit["dof"],
        "chi2_reduced": fit["chi2"] / fit["dof"] if fit["dof"] > 0 else None,
        "peak_sigma": _optional_number(selection.get("peak_sigma")),
        "psf_size": _optional_number(selection.get("psf_size")),
    }

    if "predicted_size" in star:
        result["predicted_size"] = star["predicted_size"]

    if not fit["converged"]:
        result["note"] = (
            f"the fit had not converged after {FIT_ITERATIONS} steps; its last "
            "values are kept"
        )

    wing = _wing_mode(
        star,
        (float(theta[1]), float(theta[2])),
        float(theta[0]),
        data,
        segments,
        mask,
        gain,
        factor,
        sky,
        settings,
    )
    result["wing"] = wing.pop("value")
    result["wing_error"] = wing.pop("se")
    result["wing_detail"] = wing
    result["kernel_negative_rings_flux"] = star["kernel"].negative_rings_flux

    return result


def _fit_star(
    window: FloatArray,
    variance: FloatArray,
    fit_mask: NDArray[np.bool_],
    kernel: _DeletedKernel | _ModelKernel,
    templates: ModeTemplates,
    correlation: FloatArray | None,
) -> dict[str, Any]:
    """Fit a normalised star with the kernel, its shift and the three modes."""
    rows, columns = np.nonzero(fit_mask)
    values = window[rows, columns]
    scale = np.sqrt(variance[rows, columns])

    if not np.all(scale > 0.0):
        raise ValueError("The variance of the pixels of a star must be positive.")

    if correlation is None:

        def whiten(array: FloatArray) -> FloatArray:
            return array / (scale if array.ndim == 1 else scale[:, None])

    else:
        lower = _cholesky(rows, columns, scale, correlation)

        def whiten(array: FloatArray) -> FloatArray:
            return solve_triangular(lower, array, lower=True)

    shapes = np.column_stack(
        [
            templates.size[rows, columns],
            templates.e1[rows, columns],
            templates.e2[rows, columns],
        ]
    )
    theta = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    converged = False
    iterations = 0

    for iterations in range(1, FIT_ITERATIONS + 1):
        core, along_x, along_y = kernel.core((theta[1], theta[2]))
        amplitude = theta[0]
        model = amplitude * core[rows, columns] + shapes @ theta[3:]
        jacobian = np.column_stack(
            [
                core[rows, columns],
                amplitude * along_x[rows, columns],
                amplitude * along_y[rows, columns],
                shapes,
            ]
        )
        step, *_ = np.linalg.lstsq(whiten(jacobian), whiten(values - model), rcond=None)
        theta = theta + step

        if np.max(np.abs(step)) < FIT_TOLERANCE:
            converged = True
            break

    core, along_x, along_y = kernel.core((theta[1], theta[2]))
    model = theta[0] * core[rows, columns] + shapes @ theta[3:]
    jacobian = np.column_stack(
        [
            core[rows, columns],
            theta[0] * along_x[rows, columns],
            theta[0] * along_y[rows, columns],
            shapes,
        ]
    )
    whitened = whiten(jacobian)
    covariance = np.linalg.inv(whitened.T @ whitened)
    residual = whiten(values - model)

    return {
        "theta": theta,
        "errors": np.sqrt(np.clip(np.diag(covariance), 0.0, None)),
        "chi2": float(residual @ residual),
        "dof": int(values.size - len(theta)),
        "pixels": int(values.size),
        "converged": converged,
        "iterations": iterations,
    }


def _cholesky(
    rows: NDArray[np.intp],
    columns: NDArray[np.intp],
    scale: FloatArray,
    correlation: FloatArray,
) -> FloatArray:
    """Return the lower Cholesky factor of ``S R S`` on the pixels of a fit."""
    reach = correlation.shape[0] // 2
    dy = rows[:, None] - rows[None, :]
    dx = columns[:, None] - columns[None, :]
    inside = (np.abs(dx) <= reach) & (np.abs(dy) <= reach)
    matrix = np.zeros(dx.shape)
    matrix[inside] = correlation[dy[inside] + reach, dx[inside] + reach]
    covariance = scale[:, None] * matrix * scale[None, :]

    try:
        return np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "The declared noise correlation is not positive definite on the pixels "
            "of the fit of a star: it is not the correlation of a stationary noise."
        ) from error


def _wing_mode(
    star: Mapping[str, Any],
    shift: tuple[float, float],
    amplitude: float,
    data: FloatArray,
    segments: NDArray[np.int64],
    mask: NDArray[np.bool_],
    gain: float | None,
    factor: float,
    sky: BuilderSettings,
    settings: StarCheckSettings,
) -> dict[str, Any]:
    """Return the wing mode of a star about its fitted centre."""
    inner, outer = settings.wing_radii
    wx, wy = star["centre"]
    px, py = star["phase"][0] + shift[0], star["phase"][1] + shift[1]
    xc, yc = wx - px, wy - py
    reach = math.ceil(outer) + 1
    rows_total, columns_total = data.shape

    if (
        wx - reach < 0
        or wy - reach < 0
        or wx + reach >= columns_total
        or wy + reach >= rows_total
    ):
        return {
            "value": None,
            "se": None,
            "reason": "the annulus of the wings leaves the image",
        }

    found_rows, found_columns, found = other_sources(
        segments,
        xc,
        yc,
        reach,
        sky.mask_growth_pixels,
        mask if np.any(mask) else None,
    )
    # The square of half-side reach about the centre of the window, which
    # holds the annulus at every fitted centre, cut from the region of the
    # other sources, which their growth widens.
    rows = slice(wy - reach, wy + reach + 1)
    columns = slice(wx - reach, wx + reach + 1)
    masked = found[
        rows.start - found_rows.start : rows.stop - found_rows.start,
        columns.start - found_columns.start : columns.stop - found_columns.start,
    ]
    yy, xx = np.mgrid[rows, columns]
    distance = np.hypot(xx - xc, yy - yc)
    ring = (distance > inner) & (distance <= outer)
    free = ring & ~masked
    values, scale = star["kernel"].wing(shift, xx - wx, yy - wy)
    norm = star["flux"] * amplitude * scale

    if not free.any() or not norm > 0.0:
        return {
            "value": None,
            "se": None,
            "reason": "no free pixel in the annulus of the wings, or no fitted flux",
        }

    light = (data[rows, columns] - star["sky"])[free]
    model = norm * values[free]
    variance = np.full(light.shape, float(star["noise"]) ** 2) + (
        0.0 if gain is None else np.clip(model, 0.0, None) / gain
    )
    # A pixel of the annulus beyond WING_CLIP deviations of its noise from
    # the fitted kernel, such as a cosmic ray, leaves both shares.
    kept = np.abs(light - model) <= WING_CLIP * np.sqrt(variance)
    pruned = int(np.count_nonzero(~kept))
    excess = float((light[~kept] - model[~kept]).sum() / norm)

    if not kept.any():
        return {
            "value": None,
            "se": None,
            "reason": "every free pixel of the annulus departs from the kernel",
            "pruned_pixels": pruned,
            "pruned_flux_share": excess,
        }

    star_share = float(light[kept].sum() / norm)
    kernel_share = float(values[free][kept].sum())
    se = float(math.sqrt(float(np.sum(variance[kept]))) * factor / norm)
    whole = float(values[ring].sum())

    return {
        "value": star_share - kernel_share,
        "se": se,
        "star": star_share,
        "kernel": kernel_share,
        "pixels": int(np.count_nonzero(kept)),
        "masked_pixels": int((ring & masked).sum()),
        "masked_share": (
            float(values[ring & masked].sum() / whole) if whole > 0.0 else None
        ),
        "pruned_pixels": pruned,
        "pruned_flux_share": excess,
        "centre": [float(xc), float(yc)],
        "kernel_clipped_share": star["kernel"].clipped_share(shift),
    }


def _flag_chi2(results: list[dict[str, Any]], warnings: list[str]) -> None:
    """Add to every star the p-value of its chi-square and the family-wise flag."""
    count = len(results)
    level = 1.0 - (1.0 - CHI2_LEVEL) ** (1.0 / count)
    flagged = []

    for result in results:
        if result["dof"] > 0:
            p_value = float(stats.chi2.sf(result["chi2"], result["dof"]))
        else:
            p_value = None

        result["chi2_p"] = p_value
        result["chi2_flag"] = p_value is not None and p_value < level

        if result["chi2_flag"]:
            flagged.append(f"{result['label']} ({result['chi2_reduced']:.3f})")

    if flagged:
        warnings.append(
            "The reduced chi-square of the fit of some stars lies beyond the "
            f"family-wise level of {CHI2_LEVEL:g} over {count} stars: "
            + ", ".join(flagged)
            + ". An outlier diagnostic, not a test: check those stars."
        )


def _mode_summary(
    results: list[dict[str, Any]], mode: str, tolerance: float
) -> dict[str, Any]:
    """Return the mean of a mode over the stars, its standard error and state."""
    chosen = [
        (result[mode], result[f"{mode}_error"])
        for result in results
        if result.get(mode) is not None
        and result.get(f"{mode}_error") is not None
        and result[f"{mode}_error"] > 0.0
    ]
    count = len(chosen)

    if count < 2:
        # No star, no mean; one star, its value without a standard error.
        return {
            "state": "inconclusive",
            "reason": f"too few stars: {count} with a measured {mode}",
            "mean": float(chosen[0][0]) if count else None,
            "se": None,
            "tolerance": tolerance,
            "nu": None,
            "n_stars": count,
        }

    values = np.array([item[0] for item in chosen])
    errors = np.array([item[1] for item in chosen])
    weights = 1.0 / errors**2
    total = float(weights.sum())
    mean = float(weights @ values / total)
    deleted = (weights @ values - weights * values) / (total - weights)
    se = math.sqrt((count - 1) / count * float(np.sum((deleted - mean) ** 2)))
    effective = kish(weights)
    summary = three_states(mean, se, tolerance, effective - 1.0)
    summary.update(n_stars=count, n_effective=effective)

    return summary


def _stops(mode: str, state: str, route: str, settings: StarCheckSettings) -> bool:
    """Return whether a mode in a state other than pass stops the PSF.

    Only the size mode stops: when it fails, and, for a PSF from a file, when
    it is inconclusive and not declared in ``accept_inconclusive``. The
    shears and the wing mode never stop while their tolerances are interim,
    and an inconclusive size mode never stops a PSF made from the stars.
    """
    if mode != "size":
        return False

    if state == "fail":
        return True

    return route == "file" and mode not in settings.accept_inconclusive


def _kept_words(mode: str, route: str, declared: bool) -> str:
    """Return why a mode in a state other than pass does not stop, in words."""
    if mode != "size":
        words = (
            "the shears and the wing mode do not stop a PSF while their tolerances "
            "are interim, until a calibration of the comparison on synthetic fields "
            "refers them to the target"
        )
    elif route == "stars":
        words = (
            "an inconclusive size mode does not stop a PSF made from the stars; "
            "the square of its mean, when it has one, enters the size systematic "
            "at the target, its standard error does not"
        )
    else:
        return "accept_inconclusive was declared"

    return words + ("; accept_inconclusive was declared" if declared else "")


def _size_pattern(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the slope of the sizes of the stars on the sizes the models predict."""
    chosen = [
        result
        for result in results
        if result.get("predicted_size") is not None and result["size_error"] > 0.0
    ]
    words = (
        "the weighted least-squares slope of the size mode of each star on the size "
        "that its model predicts, ln(F_half_i / F_half_target), with an intercept, "
        "weights 1 / sigma_i^2, its standard error scaled by the scatter about the "
        "line: 0 if the image follows the pattern of the models, -1 if it has none"
    )

    if len(chosen) < 3:
        return {
            "slope": None,
            "se": None,
            "rule": words,
            "reason": "fewer than three stars",
        }

    x = np.array([result["predicted_size"] for result in chosen])
    y = np.array([result["size"] for result in chosen])
    weights = 1.0 / np.array([result["size_error"] for result in chosen]) ** 2

    if np.ptp(x) <= 1.0e-12:
        return {
            "slope": None,
            "se": None,
            "rule": words,
            "reason": "the models predict one size at every star",
        }

    design = np.column_stack([np.ones_like(x), x])
    normal = design.T @ (weights[:, None] * design)
    inverse = np.linalg.inv(normal)
    beta = inverse @ (design.T @ (weights * y))
    residual = y - design @ beta
    dispersion = float(weights @ residual**2) / (len(chosen) - 2)

    return {
        "slope": float(beta[1]),
        "se": float(math.sqrt(dispersion * inverse[1, 1])),
        "intercept": float(beta[0]),
        "n_stars": len(chosen),
        "rule": words,
    }


def _stars_digest(star_list: list[Mapping[str, Any]]) -> str:
    """Return the digest of the label, position and half-size of the stars."""
    return sha256_hex(
        canonical_json(
            [
                [
                    int(star["label"]),
                    float(star["x"]),
                    float(star["y"]),
                    int(star["half_size"]),
                ]
                for star in star_list
            ]
        )
    )


def _optional_number(value: Any) -> float | None:
    """Return a finite number of a star, or None."""
    if value is None or isinstance(value, bool) or not isinstance(value, Real):
        return None

    return float(value) if math.isfinite(value) else None


def _maybe(value: float | None, form: str = ".3g") -> str:
    """Return a number for a message in ``form``, or the words for none."""
    return "not measured" if value is None else format(value, form)


# --- The PSF at the target ---------------------------------------------------------

ROUTE_F_TARGET_SCATTERS = ("stars", "none")
"""What a PSF from a file carries to the target beyond the mean size mode and
its standard error: the intrinsic scatter of the stars about the models,
``"stars"``, or nothing, ``"none"``."""

_SIZE_MODE_WORDS = (
    "a PSF made from the stars carries the square of the mean of its size mode, "
    "whatever its state, and not its standard error: the mean is the offset "
    "common to the kernels made without each star, the build's own offset, which "
    "tau and the plane do not hold; the standard error holds the scatter of the "
    "stars, which reaches the target through tau and the plane"
)
"""Why the size systematic of a PSF made from the stars carries the square of
the mean of its size mode and not its standard error, in words."""

_SIZE_MODE_UNMEASURED = (
    "no star measured the size mode, so it has no mean and carries no offset to "
    "the target"
)
"""Why the size systematic of a PSF made from the stars has no term for a size
mode without a mean, in words."""


def psf_at_target(
    check: PSFCheck,
    *,
    target: Sequence[float],
    route_f_target_scatter: str = "stars",
    colour_term: Mapping[str, Any] | None = None,
    star_level_share: float | None = None,
    target_psf_size: float | None = None,
) -> dict[str, Any]:
    """Return the uncertainty of the size of the PSF at the target.

    From the size modes ``m_i`` of the stars and their standard errors
    ``sigma_i`` in a comparison with the stars (:func:`check_psf_against_stars`):
    for a PSF from a file, the sizes of the stars against the model at each
    star; for a PSF made from the stars, the sizes of the stars against one
    common reference, the smooth model of the PSF, not against the kernels
    without each star, which are made from the other stars and so carry their
    scatter:

    - the intrinsic scatter ``tau`` of the sizes of the stars, in ``ln s``,
      from ``m_i ~ N(mu, sigma_i**2 + tau**2)``: the Paule-Mandel estimator,
      which sets the weighted sum of squares about the weighted mean,
      ``Q(tau**2)``, to ``N - 1``, zero when it is below ``N - 1`` without a
      scatter, with the 90 per cent interval of the Q-profile method
      (Viechtbauer, 2007): the values of ``tau**2`` at which ``Q`` equals the
      5 and 95 per cent quantiles of chi-square with ``N - 1`` degrees of
      freedom, each truncated at zero;
    - the scatter that the size systematic carries, ``tau_+**2``: the
      one-sided upper bound of the Q profile at
      :data:`CARRIED_SCATTER_LEVEL`, the ``tau**2`` at which ``Q`` equals the
      20 per cent quantile of chi-square with ``N - 1`` degrees of freedom,
      zero when ``Q(0)`` is not above it, an exact 80 per cent bound for
      size modes that are normal with the stated errors and a positive
      ``tau**2`` (at ``tau**2 = 0`` it always holds): the Paule-Mandel
      estimate, often zero, leaves the size systematic below its nominal
      coverage. ``tau`` and ``tau_+`` are measured about the weighted mean,
      so a gradient across the field enters them as well as ``G``:
      ``sigma_sys`` counts it twice, most near the kernel, and ``d /
      sigma_d`` cannot exceed ``sqrt(N - 1)``, so that with five stars or
      fewer the term is never carried;
    - a plane ``m = a + b x + c y`` through the size modes, weights
      ``1 / (sigma_i**2 + tau**2)`` with the Paule-Mandel ``tau**2``, not the
      carried bound, centred on the target, so that its intercept is its
      value at the target and ``sigma_plane**2`` the variance of that value,
      the uncertainty of the mean included; its slopes, their errors, their
      covariance and their significance are recorded;
    - for a PSF made from the stars, the size systematic
      ``sigma_sys**2 = tau_field**2 + tau_rest**2 / N_eff + sigma_plane**2 +
      G + m**2``, ``tau_field**2 + tau_rest**2 = tau_+**2`` and ``N_eff`` the
      effective number of stars of the build: the target is one more star,
      so the scatter it shares with the field enters whole, and the part
      that belongs to each star alone, ``tau_rest``, averages over the stars
      of the kernel. ``tau_field = tau_+`` unless a star-level share of
      ``tau_+**2`` is declared. ``G`` is the gradient
      term: the kernel is an affine combination of the stars, so under the
      plane its size is the plane's at its effective position ``(x_K,
      y_K)``, which the comparison records, and ``d = b (x_t - x_K) + c (y_t
      - y_K)`` is the size of the plane at the target less that of the
      kernel, in which the intercept, where the offset of the common
      reference from the PSF sits, cancels; its variance is ``sigma_d**2 =
      g^T Cov(b, c) g``, ``g = (x_t - x_K, y_t - y_K)``, with the covariance
      of the slopes of the same fit. ``G = d**2`` when ``|d|`` lies beyond
      twice ``sigma_d``, a gradient that the kernel does not follow at the
      target, and 0 otherwise; ``d``, ``sigma_d``, ``(x_K, y_K)`` and the
      reason are recorded. When the positions of the stars do not determine
      a plane, there is no gradient term, recorded. ``m`` is the mean of the
      size mode, whatever its state: the offset common to the kernels made
      without each star, the build's own offset, which ``tau_+`` and the
      plane do not hold, since ``tau`` is measured about the weighted mean,
      the plane's variance holds the variances alone and ``d`` cancels its
      intercept. Its standard error, which holds the scatter of the stars
      that ``tau_+`` and the plane carry, is recorded and not added; without
      a mean, when no star measured the mode, the term is 0, with the
      reason;
    - for a PSF from a file, ``sigma_sys**2 = m**2 + SE**2 + tau_+**2 +
      colour**2``, ``m`` and ``SE`` the mean size mode and its standard
      error: how well the stars confirm the size of the model, the scatter
      of the stars about it when ``route_f_target_scatter`` is ``"stars"``,
      and the colour term when it is given;
    - a mode declared inconclusive is recorded with ``sqrt(m**2 + SE**2)``,
      its offset as a bias, not its standard error alone, for the
      uncertainties of the results, or with None and the reason when fewer
      than two stars measured it, so that it has no mean or no standard
      error; for a PSF from a file the size systematic already holds it,
      ``m**2 + SE**2``; the size mode of a PSF made from the stars is
      recorded with ``|m|``, the offset that the size systematic holds by
      the rule above, or with None and the reason without a mean;
    - every mode in a state other than pass, none of which stopped the
      comparison, since a comparison that stops returns no check, is
      recorded in ``kept_modes``, declared or not: a shear or the wing mode
      that fails or is inconclusive, and an inconclusive size mode, with its
      state, its mean ``m``, its standard error ``SE``, ``sqrt(m**2 +
      SE**2)`` (None without a mean or a standard error), whether
      ``accept_inconclusive`` declared its inconclusive state, whether
      ``sigma_sys`` already holds it, ``in_sigma_sys``, and whether the
      uncertainties of the results must still carry it beyond
      ``sigma_sys``, ``enters_bars``. ``in_sigma_sys`` is true for the size
      mode, whose ``m**2 + SE**2`` for a PSF from a file and ``m**2`` for a
      PSF made from the stars enter ``sigma_sys`` above, and
      ``enters_bars`` false for it; for the shears and the wing mode, which
      a systematic of the size does not hold, the reverse. Every entry of
      ``declared`` is in ``kept_modes`` too, with ``declared`` true, and
      carries the same two flags: the uncertainties of the results read
      ``kept_modes`` alone. Recording them adds no term to ``sigma_sys``,
      and a mode whose ``enters_bars`` is false must not be added to the
      uncertainties of the results again;
    - a warning when ``sigma_sys`` exceeds 0.01;
    - the witnesses of a coadd: the slope of the size modes on the logarithm
      of the peak signal-to-noise ratio of the stars with its 95 per cent
      interval, a warning beyond two standard errors (a maximum peak may then
      be declared in the selection, a choice made on the data, which its
      record keeps); and, with a map of the size of the PSF, the ratio of its
      value at the target to its mean over the stars, with the change in
      ``ln s`` that the slope of the size on that map predicts, beside, for a
      PSF made from the stars, the change of the plane from the effective
      position of the kernel to the target, ``d``, in which the offset of the
      common reference cancels, and, for a PSF from a file, the size the
      plane gives at the target; the value of the plane at the target,
      ``plane_at_target``, and ``d``, ``plane_change`` (None for a file),
      are both recorded.

    Parameters
    ----------
    check : PSFCheck
        The comparison of the PSF with the stars.
    target : sequence of float
        ``(x, y)`` of the target, in pixels of the image.
    route_f_target_scatter : {"stars", "none"}, default="stars"
        For a PSF from a file, whether the intrinsic scatter of the stars
        enters the size systematic at the target.
    colour_term : Mapping, optional
        For a PSF from a file, the change of ``ln s`` between the colour of
        the stars and that of the target, ``{"value": float, "source": str}``,
        recorded with its source; it enters in quadrature.
    star_level_share : float, optional
        For a PSF made from the stars, the declared share of ``tau**2`` that
        belongs to each star alone and does not reach the target, in
        ``[0, 1]``; None takes the whole scatter as shared by the target.
    target_psf_size : float, optional
        The value of a map of the size of the PSF at the target, for the
        witness of the map; the stars carry theirs.

    Returns
    -------
    dict
        JSON-compatible: ``route``; ``scatter``, ``tau`` and ``tau2`` by
        Paule-Mandel, its interval and the weighted mean, and the carried
        bound, ``tau2_carried`` and ``tau_carried`` at ``carried_level``,
        with its rule; ``plane``, the value at the target, ``sigma_plane``,
        the slopes with their errors, covariance and significance, and its
        ``weights``; ``systematic``, ``sigma_sys`` with the terms it
        carries, the carried bound as ``tau_field2`` and ``tau_rest2`` for a
        PSF made from the stars, as ``scatter2`` for a PSF from a file (0
        with ``route_f_target_scatter`` ``"none"``), for a PSF made from the
        stars the gradient term in ``gradient`` and the size mode, its
        ``term`` ``m**2``, in ``size_mode``; ``declared``, the declared
        inconclusive modes with ``sqrt(m**2 + SE**2)``, or ``|m|`` for the
        size mode of a PSF made from the stars; ``kept_modes``, every mode
        in a state other than pass, with ``state``, ``mean``, ``se``,
        ``root_sum_square``, ``sqrt(m**2 + SE**2)`` or None, ``declared``,
        ``in_sigma_sys``, true for the size mode, which ``sigma_sys``
        already holds, and ``enters_bars``, its opposite; ``witnesses``;
        ``warnings``; and the words of the rule.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If an argument is outside its range, or belongs to the other way, or
        the comparison of a PSF made from the stars lacks the sizes against
        its reference or the effective position of its kernel.
    PSFStageError
        If fewer than three stars carry a size mode.
    """
    if not isinstance(check, PSFCheck):
        raise TypeError(f"psf_at_target takes a PSFCheck, not {type(check).__name__}.")

    tx, ty = _pair("target", target)

    if route_f_target_scatter not in ROUTE_F_TARGET_SCATTERS:
        raise ValueError(
            f"route_f_target_scatter is one of {ROUTE_F_TARGET_SCATTERS}; got "
            f"{route_f_target_scatter!r}."
        )

    route = check.route
    colour = _colour(colour_term)
    share = (
        None
        if star_level_share is None
        else _finite("star_level_share", star_level_share)
    )

    if share is not None and not 0.0 <= share <= 1.0:
        raise ValueError(f"star_level_share must lie in [0, 1]; got {share!r}.")

    if route == "stars" and colour is not None:
        raise ValueError(
            "The colour term enters the size systematic of a PSF from a file; a PSF "
            "made from the stars carries the colours of its stars."
        )

    if route == "file" and share is not None:
        raise ValueError(
            "star_level_share splits the scatter of a PSF made from the stars."
        )

    size_psf = (
        None
        if target_psf_size is None
        else _positive("target_psf_size", target_psf_size)
    )

    kernel = None

    if route == "stars":
        reference = check.record.get("reference")

        if not isinstance(reference, Mapping) or "stars" not in reference:
            raise ValueError(
                "The comparison of a PSF made from the stars must hold the sizes of "
                "its stars against their common reference, record['reference'], as "
                "check_psf_against_stars writes it."
            )

        built = check.record.get("build")
        position = built.get("kernel_position") if isinstance(built, Mapping) else None

        if not isinstance(position, Mapping) or not {"x", "y"} <= set(position):
            raise ValueError(
                "The comparison of a PSF made from the stars must hold the effective "
                "position of its kernel, record['build']['kernel_position'], as "
                "check_psf_against_stars writes it."
            )

        kernel = (
            _finite("record['build']['kernel_position']['x']", position["x"]),
            _finite("record['build']['kernel_position']['y']", position["y"]),
        )
        sizes = reference["stars"]
        source = "the sizes of the stars against the common smooth reference"
    else:
        sizes = check.stars
        source = "the sizes of the stars against the model at each star"

    chosen = [
        star
        for star in sizes
        if star.get("size") is not None and star.get("size_error", 0.0) > 0.0
    ]

    if len(chosen) < 3:
        raise PSFStageError(
            f"Only {len(chosen)} stars carry a size mode: the scatter of the stars "
            "and the plane need at least three. Compare more stars.",
            record={"stars": len(chosen)},
        )

    values = np.array([star["size"] for star in chosen])
    variances = np.array([star["size_error"] for star in chosen]) ** 2
    x = np.array([star["x"] for star in chosen]) - tx
    y = np.array([star["y"] for star in chosen]) - ty
    tau2, mean = _paule_mandel(values, variances)
    low, high = _q_profile(values, variances, SCATTER_LEVEL)
    carried = _carried_scatter(values, variances)
    plane = _plane(values, variances + tau2, x, y)
    plane["weights"] = (
        "1 / (sigma_i^2 + tau2), tau2 the Paule-Mandel estimate of the scatter, "
        "not the carried bound"
    )
    size = check.modes["size"]
    size_mean = size.get("mean")
    # A PSF made from the stars carries the square of the mean of its size
    # mode, the build's own offset, whatever its state, and not its standard
    # error, which holds the scatter that tau and the plane carry.
    size_term = 0.0 if size_mean is None else size_mean**2
    size_words = _SIZE_MODE_WORDS if size_mean is not None else _SIZE_MODE_UNMEASURED
    declared_modes = check.record["settings"]["accept_inconclusive"]
    declared: dict[str, Any] = {}

    for mode in declared_modes:
        summary = check.modes[mode]

        if summary["state"] == "inconclusive":
            mode_mean, mode_se = summary.get("mean"), summary.get("se")
            entry: dict[str, Any] = {"mean": mode_mean, "se": mode_se}

            if route == "stars" and mode == "size":
                entry.update(
                    carried=None if mode_mean is None else abs(mode_mean),
                    reason=size_words,
                )
            elif mode_mean is None or mode_se is None:
                missing = "no mean" if mode_mean is None else "no standard error"
                entry.update(
                    carried=None,
                    reason=(
                        f"the mode has {missing}: fewer than two stars measured "
                        "it, so it carries no offset to the target"
                    ),
                )
            else:
                entry["carried"] = math.hypot(mode_mean, mode_se)

            entry.update(_bars_flags(mode))
            declared[mode] = entry

    # Every mode in a state other than pass did not stop the comparison, which
    # returns no check when it stops; recording them adds no term to
    # sigma_sys, which already holds the size mode: m**2 + SE**2 for a PSF
    # from a file, m**2 for a PSF made from the stars. in_sigma_sys marks it,
    # and enters_bars says whether the uncertainties of the results must
    # still carry a mode, so that none is counted twice.
    kept_modes: dict[str, Any] = {}

    for mode in MODES:
        summary = check.modes[mode]
        state = summary["state"]

        if state == "pass":
            continue

        mode_mean, mode_se = summary.get("mean"), summary.get("se")
        kept_modes[mode] = {
            "state": state,
            "mean": mode_mean,
            "se": mode_se,
            "root_sum_square": (
                None
                if mode_mean is None or mode_se is None
                else math.hypot(mode_mean, mode_se)
            ),
            "declared": state == "inconclusive" and mode in declared_modes,
            **_bars_flags(mode),
        }

    terms: dict[str, Any] = {}
    gradient: dict[str, Any] | None = None

    if route == "stars":
        n_effective = float(check.record["build"]["n_effective"])
        rest = (share or 0.0) * carried
        field_part = carried - rest
        gradient = _gradient(plane, kernel, (tx, ty), len(chosen))
        gradient_term = gradient["value"] ** 2 if gradient["carried"] else 0.0
        terms.update(
            tau_field2=field_part,
            tau_rest2=rest,
            n_effective=n_effective,
            plane2=plane["variance"],
            gradient2=gradient_term,
            gradient=gradient,
            star_level_share=share,
            size_mode={
                "state": size["state"],
                "mean": size_mean,
                "se": size.get("se"),
                "term": size_term,
                "reason": size_words,
            },
        )
        variance = (
            field_part
            + rest / n_effective
            + plane["variance"]
            + gradient_term
            + size_term
        )
    else:
        se = size.get("se") or 0.0
        scatter = carried if route_f_target_scatter == "stars" else 0.0
        colour_value = 0.0 if colour is None else colour["value"]
        terms.update(
            mean2=size["mean"] ** 2,
            se2=se**2,
            scatter2=scatter,
            colour2=colour_value**2,
            route_f_target_scatter=route_f_target_scatter,
            colour=colour,
        )
        variance = size["mean"] ** 2 + se**2 + scatter + colour_value**2

    sigma = math.sqrt(variance)
    warnings: list[str] = []

    if sigma > TARGET_SCATTER_LIMIT:
        warnings.append(
            f"The size systematic of the PSF at the target is {sigma:.4f} in ln s, "
            f"above {TARGET_SCATTER_LIMIT:g}."
        )

    witnesses = _witnesses(chosen, tau2, plane, gradient, size_psf, warnings)

    return {
        "route": route,
        "target": [tx, ty],
        "scatter": {
            "tau2": tau2,
            "tau": math.sqrt(tau2),
            "interval_tau2": [low, high],
            "interval_tau": [math.sqrt(low), math.sqrt(high)],
            "level": SCATTER_LEVEL,
            "tau2_carried": carried,
            "tau_carried": math.sqrt(carried),
            "carried_level": CARRIED_SCATTER_LEVEL,
            "carried_rule": (
                "tau2_carried, the scatter that the size systematic carries: the "
                "one-sided carried_level upper bound of the Q profile, Q(tau^2) = "
                "chi2_(N-1)(1 - carried_level), 0 when Q(0) is not above it; tau2, "
                "the Paule-Mandel estimate, weighs the plane, the gradient term and "
                "the witnesses"
            ),
            "mean": mean,
            "n_stars": len(chosen),
            "sizes": source,
        },
        "plane": plane,
        "systematic": {"sigma": sigma, "variance": variance, **terms},
        "declared": declared,
        "kept_modes": kept_modes,
        "witnesses": witnesses,
        "warnings": warnings,
        "rule": rule()["target"],
    }


def _colour(value: Any) -> dict[str, Any] | None:
    """Return a validated colour term with its source, or None."""
    if value is None:
        return None

    if not isinstance(value, Mapping) or set(value) != {"value", "source"}:
        raise TypeError(
            "colour_term must be a mapping with 'value', the change of ln s, and "
            "'source', where it comes from."
        )

    source = value["source"]

    if not isinstance(source, str) or not source.strip():
        raise ValueError("colour_term['source'] must say where the term comes from.")

    return {"value": _finite("colour_term['value']", value["value"]), "source": source}


def _bars_flags(mode: str) -> dict[str, bool]:
    """Return whether the size systematic at the target holds a mode,
    ``in_sigma_sys``, and whether the uncertainties of the results must still
    carry it beyond the size systematic, ``enters_bars``.

    The size systematic holds the size mode in both ways, ``m**2 + SE**2``
    for a PSF from a file and ``m**2`` for a PSF made from the stars; the
    shears and the wing mode, which a systematic of the size does not hold,
    are left to the uncertainties of the results.
    """
    held = mode == "size"

    return {"in_sigma_sys": held, "enters_bars": not held}


def _q_statistic(values: FloatArray, variances: FloatArray, tau2: float) -> float:
    """Return the weighted sum of squares about the weighted mean at ``tau2``."""
    weights = 1.0 / (variances + tau2)
    mean = float(weights @ values / weights.sum())

    return float(weights @ (values - mean) ** 2)


def _tau2_at(values: FloatArray, variances: FloatArray, level: float) -> float:
    """Return the ``tau2`` at which the Q statistic equals ``level``, or zero."""
    if _q_statistic(values, variances, 0.0) <= level:
        return 0.0

    high = max(float(np.var(values)), float(variances.max()), 1.0e-12)

    while _q_statistic(values, variances, high) > level:
        high *= 2.0

    return float(
        brentq(
            lambda tau2: _q_statistic(values, variances, tau2) - level,
            0.0,
            high,
            xtol=1.0e-15,
            rtol=1.0e-12,
        )
    )


def _paule_mandel(values: FloatArray, variances: FloatArray) -> tuple[float, float]:
    """Return the Paule-Mandel ``tau**2`` and the weighted mean at it."""
    tau2 = _tau2_at(values, variances, float(len(values) - 1))
    weights = 1.0 / (variances + tau2)

    return tau2, float(weights @ values / weights.sum())


def _q_profile(
    values: FloatArray, variances: FloatArray, level: float
) -> tuple[float, float]:
    """Return the Q-profile interval of ``tau**2`` at ``level``."""
    degrees = len(values) - 1
    tail = 0.5 * (1.0 - level)
    low = _tau2_at(values, variances, float(stats.chi2.ppf(1.0 - tail, degrees)))
    high = _tau2_at(values, variances, float(stats.chi2.ppf(tail, degrees)))

    return low, high


def _carried_scatter(values: FloatArray, variances: FloatArray) -> float:
    """Return ``tau_+**2``, the scatter that the size systematic carries.

    The one-sided upper bound of the Q profile at
    :data:`CARRIED_SCATTER_LEVEL`: the ``tau**2`` at which the Q statistic
    equals the ``1 - CARRIED_SCATTER_LEVEL`` quantile of chi-square with
    ``N - 1`` degrees of freedom, zero when ``Q(0)`` is not above it.
    """
    level = float(stats.chi2.ppf(1.0 - CARRIED_SCATTER_LEVEL, len(values) - 1))

    return _tau2_at(values, variances, level)


def _plane(
    values: FloatArray, variances: FloatArray, x: FloatArray, y: FloatArray
) -> dict[str, Any]:
    """Return the weighted plane of the values, centred on the target.

    When the positions of the stars do not determine a plane, such as stars
    on a line, the weighted mean takes its place, with its variance, so that
    the uncertainty of the mean still reaches the target. The positions are
    scaled by their root mean square for the test and the solution, which
    leaves the value at the target and its variance unchanged.
    """
    scale = max(math.sqrt(float(np.mean(x**2))), math.sqrt(float(np.mean(y**2))), 1.0)
    design = np.column_stack([np.ones_like(x), x / scale, y / scale])
    weights = 1.0 / variances
    normal = design.T @ (weights[:, None] * design)

    if np.linalg.matrix_rank(normal) < 3 or np.linalg.cond(normal) > 1.0e12:
        total = float(weights.sum())

        return {
            "value": float(weights @ values / total),
            "variance": 1.0 / total,
            "sigma": math.sqrt(1.0 / total),
            "slopes": None,
            "slope_errors": None,
            "slope_covariance": None,
            "significance": None,
            "reason": (
                "the positions of the stars do not determine a plane: the weighted "
                "mean takes its place"
            ),
        }

    covariance = np.linalg.inv(normal)
    beta = covariance @ (design.T @ (weights * values))
    errors = np.sqrt(np.diag(covariance))
    slopes = beta[1:] / scale
    slope_errors = errors[1:] / scale
    slope_covariance = covariance[1:, 1:] / scale**2

    return {
        "value": float(beta[0]),
        "variance": float(covariance[0, 0]),
        "sigma": float(errors[0]),
        "slopes": [float(value) for value in slopes],
        "slope_errors": [float(value) for value in slope_errors],
        "slope_covariance": [
            [float(value) for value in row] for row in slope_covariance
        ],
        "significance": [float(value) for value in beta[1:] / errors[1:]],
        "unit": "ln s per pixel of the image",
    }


def _gradient(
    plane: Mapping[str, Any],
    kernel: tuple[float, float],
    target: tuple[float, float],
    n_stars: int,
) -> dict[str, Any]:
    """Return the gradient term of a PSF made from the stars at the target.

    ``d = b (x_t - x_K) + c (y_t - y_K)``, the slopes of the plane times the
    step ``g`` from the effective position of the kernel to the target, with
    ``sigma_d**2 = g^T Cov(b, c) g``; carried as ``d**2`` when ``|d|`` lies
    beyond :data:`PLANE_SIGNIFICANCE` times ``sigma_d``. With ``tau``
    measured about the weighted mean of the ``n_stars`` size modes,
    ``|d| / sigma_d`` cannot exceed ``sqrt(n_stars - 1)``: when that is not
    beyond :data:`PLANE_SIGNIFICANCE`, the reason says that the term cannot
    be carried. Without a plane, no term.
    """
    step = np.array([target[0] - kernel[0], target[1] - kernel[1]])
    result: dict[str, Any] = {
        "kernel_position": [kernel[0], kernel[1]],
        "step": [float(step[0]), float(step[1])],
        "rule": (
            "d = b (x_t - x_K) + c (y_t - y_K), the slopes of the plane times the "
            "step g from the effective position of the kernel to the target, "
            "sigma_d^2 = g^T Cov(b, c) g from the same fit: the kernel is an affine "
            "combination of the stars, so under the plane its size is the plane's "
            "at its effective position, and the intercept, where the offset of the "
            "common reference from the PSF sits, cancels in the difference"
        ),
    }

    if plane["slopes"] is None:
        result.update(
            value=None,
            sigma=None,
            carried=False,
            reason=(
                "the positions of the stars do not determine a plane: no gradient "
                "term"
            ),
        )

        return result

    value = float(np.asarray(plane["slopes"]) @ step)
    sigma = math.sqrt(float(step @ np.asarray(plane["slope_covariance"]) @ step))
    carried = abs(value) > PLANE_SIGNIFICANCE * sigma
    ceiling = math.sqrt(n_stars - 1)

    if carried:
        reason = (
            f"d lies beyond {PLANE_SIGNIFICANCE:g} of its standard deviations: a "
            "gradient that the kernel does not follow at the target, carried as d^2"
        )
    elif ceiling <= PLANE_SIGNIFICANCE:
        reason = (
            f"with {n_stars} stars |d| / sigma_d cannot exceed sqrt(N - 1) = "
            f"{ceiling:.2f}, not beyond {PLANE_SIGNIFICANCE:g}, since tau is "
            "measured about the weighted mean: the term cannot be carried"
        )
    else:
        reason = (
            f"d lies within {PLANE_SIGNIFICANCE:g} of its standard deviations: "
            "no gradient term"
        )

    result.update(value=value, sigma=sigma, carried=carried, reason=reason)

    return result


def _witnesses(
    chosen: Sequence[Mapping[str, Any]],
    tau2: float,
    plane: Mapping[str, Any],
    gradient: Mapping[str, Any] | None,
    target_psf_size: float | None,
    warnings: list[str],
) -> dict[str, Any]:
    """Return the slope on the brightness and the witness of a size map.

    The change that the map predicts is set beside the change of the plane
    from the effective position of the kernel to the target, the gradient
    term ``d``, for a PSF made from the stars (``gradient`` its record), and
    beside the value of the plane at the target for a PSF from a file
    (``gradient`` None).
    """
    result: dict[str, Any] = {"brightness": None, "psf_size": None}
    bright = [
        star
        for star in chosen
        if star.get("peak_sigma") is not None and star["peak_sigma"] > 0.0
    ]

    if len(bright) >= 3:
        x = np.log([star["peak_sigma"] for star in bright])
        values = np.array([star["size"] for star in bright])
        weights = 1.0 / (np.array([star["size_error"] for star in bright]) ** 2 + tau2)

        if np.ptp(x) > 0.0:
            design = np.column_stack([np.ones_like(x), x])
            covariance = np.linalg.inv(design.T @ (weights[:, None] * design))
            beta = covariance @ (design.T @ (weights * values))
            se = float(math.sqrt(covariance[1, 1]))
            z = float(stats.norm.ppf(INTERVAL_QUANTILE))
            significance = float(beta[1] / se)
            result["brightness"] = {
                "slope": float(beta[1]),
                "se": se,
                "interval": [float(beta[1] - z * se), float(beta[1] + z * se)],
                "significance": significance,
                "n_stars": len(bright),
                "unit": "ln s per e-fold of the peak signal-to-noise ratio",
            }

            if abs(significance) > SLOPE_WARNING:
                warnings.append(
                    "The sizes of the stars change with their brightness: a slope of "
                    f"{beta[1]:+.4f} in ln s per e-fold of the peak signal-to-noise "
                    f"ratio, {abs(significance):.1f} standard errors from zero. A "
                    "maximum peak may be declared in the selection, a choice made on "
                    "these data."
                )

    sized = [star for star in chosen if star.get("psf_size") is not None]

    if target_psf_size is not None and sized:
        mean_size = float(np.mean([star["psf_size"] for star in sized]))
        ratio = target_psf_size / mean_size
        result["psf_size"] = {
            "target": target_psf_size,
            "stars_mean": mean_size,
            "ratio": ratio,
            "predicted_size": PSFSIZE_SIZE_SLOPE * math.log(ratio),
            "slope": PSFSIZE_SIZE_SLOPE,
            "plane_at_target": plane.get("value"),
            "plane_change": None if gradient is None else gradient["value"],
            "n_stars": len(sized),
            "rule": (
                "the change of ln s from the stars to the target that the map of the "
                "size of the PSF predicts, slope times ln(ratio), beside "
                + (
                    "plane_change, the change of the plane of the stars from the "
                    "effective position of the kernel to the target, the gradient "
                    "term d, in which the offset of the common reference cancels; "
                    "plane_at_target, the value of the plane at the target, holds "
                    "that offset"
                    if gradient is not None
                    else "plane_at_target, the size mode that the plane of the stars "
                    "gives at the target; plane_change is None, as a PSF from a "
                    "file has no kernel made from the stars"
                )
            ),
        }

    return result


# --- The variants of a PSF -----------------------------------------------------------


def psf_variants(
    source: StarsBuild | ImagePSF,
    *,
    check: PSFCheck | None = None,
    seed: int | None = None,
    splits: int = HALF_SPLITS,
) -> Iterator[ImagePSF]:
    """Yield the variants of a PSF, one at a time, for the spread of a result.

    A result measured with every variant gives, through :func:`jackknife_sd`,
    the standard deviation that the PSF carries into it.

    - A PSF made from the stars (``source`` a StarsBuild): with fewer than 24
      stars, the kernels without one star each, in the order of the stars of
      the fit; from 24 stars, ``splits`` random half-splits, each the kernel
      of a random half of the stars (``N // 2`` deleted, ``seed`` declared).
      Each variant solves the phase regression again on its stars with the
      weights and the clipped pixels of the fit, takes the profile of its
      stars, makes the kernels of the phases as the way from the stars does,
      with the record and the warning of their clip and the record of the
      flux that setting the negative rings of its profile to zero adds
      (``record["profile"]``), and ends in
      :func:`~baymorph.preparation.psf.product.assemble_psf`, the centring
      checked with its own variance. Variants are perturbations, not
      PSFs: they skip the bounds of the build on the leverage and on the
      inflation of the variance, and record the inflation of their phases;
      a centring that fails, or a width outside the domain, is recorded as
      the state of that check, with a warning, instead of stopping.
    - A PSF from a file (``source`` an ImagePSF of that way, with ``check``
      its comparison with the stars): the model dilated by ``exp(+SE)`` and
      by ``exp(-SE)``, ``SE`` the standard error of the size mode, about the
      window centroid of each phase, as the size template dilates it, the
      negative values of the interpolation set to zero and recorded as for
      the kernels from the stars, each phase of unit sum.

    Every variant keeps the declaration of the domain of the PSF it comes
    from. A variant whose centring fails or whose width lies outside the
    domain, or both, is yielded with the state of each in its record
    (``record["variant"]["recorded_stop"]``) and a warning for each; a
    variant whose structure fails, whose centring or width cannot be
    measured, or which cannot be made, stops with its record: a dilation
    that cannot be made stops with what it measured, the window centroids
    of the phases dilated before the stop or the peak and the sum of every
    phase before the clip.

    Parameters
    ----------
    source : StarsBuild or ImagePSF
        The PSF made from the stars with its fit, or the PSF from a file.
    check : PSFCheck, optional
        The comparison of the PSF from a file with the stars; required with
        an ImagePSF and refused with a StarsBuild.
    seed : int, optional
        The seed of the half-splits; required from 24 stars.
    splits : int, default=50
        The number of half-splits, at least 50.

    Yields
    ------
    ImagePSF
        One variant at a time; its record says which stars it left out, or
        which dilation it is.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If an argument is missing or outside its range.
    PSFStageError
        If a variant cannot be made, its structure fails or its centring or
        width cannot be measured.
    """
    splits = _integer("splits", splits, least=HALF_SPLITS)

    if isinstance(source, StarsBuild):
        if check is not None:
            raise ValueError("check goes with a PSF from a file, not with a build.")

        yield from _variants_from_build(source, seed, splits)
    elif isinstance(source, ImagePSF):
        if not isinstance(check, PSFCheck) or check.route != "file":
            raise ValueError(
                "The variants of a PSF from a file need its comparison with the "
                "stars, check, of the way from a file."
            )

        if source.route != "file":
            raise ValueError(
                "An ImagePSF of the way from the stars has its variants through its "
                "build."
            )

        yield from _variants_from_model(source, check)
    else:
        raise TypeError(
            "psf_variants takes a StarsBuild or the ImagePSF of a file, not "
            f"{type(source).__name__}."
        )


def _variants_from_build(
    build: StarsBuild, seed: int | None, splits: int
) -> Iterator[ImagePSF]:
    """Yield the variants of a PSF made from the stars."""
    fit = build.fit
    count = len(fit.windows)
    made = build.psf.record["settings"]["settings"]
    support = build.psf.cube.shape[-1]
    radii = BuilderSettings(
        sky_inner_radius=made["sky_inner_radius"],
        sky_outer_radius=made["sky_outer_radius"],
        mask_growth_pixels=made["mask_growth_pixels"],
        support_half_size=support // 2,
    )

    if count < LEAVE_ONE_OUT_LIMIT:
        kind = "leave_one_out"
        plans = [np.delete(np.arange(count), index) for index in range(count)]
    else:
        if seed is None:
            raise ValueError(
                f"The half-splits of a PSF of {count} stars need a declared seed."
            )

        seed = _integer("seed", seed, least=0)
        kind = "half_split"
        generator = np.random.default_rng(seed)
        plans = [
            np.sort(generator.choice(count, count - count // 2, replace=False))
            for _ in range(splits)
        ]

    for number, keep in enumerate(plans):
        left = sorted(set(range(count)) - {int(index) for index in keep})
        yield _variant(build, fit, keep, left, kind, number, seed, radii, made)


def _variant(
    build: StarsBuild,
    fit: StarsFit,
    keep: NDArray[np.intp],
    left: list[int],
    kind: str,
    number: int,
    seed: int | None,
    radii: BuilderSettings,
    made: Mapping[str, Any],
) -> ImagePSF:
    """Return one variant of a PSF made from the stars."""
    side = 2 * fit.half + 1
    pixels = side * side
    count = keep.size
    design = fit.design[keep]
    weights = fit.weights[keep]
    clipped = fit.clipped[keep].reshape(count, pixels)
    windows = fit.windows[keep].reshape(count, pixels)
    variances = fit.variances[keep].reshape(count, pixels)
    patterns, inverse = np.unique(clipped.T, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    per_pixel = np.empty((REGRESSION_TERMS, count, pixels))
    record: dict[str, Any] = {
        "variant": {
            "kind": kind,
            "of": build.psf.identity,
            "number": number,
            "seed": seed,
            "left_out": [int(fit.labels[index]) for index in left],
            "kept": int(count),
            "coverage": _phase_coverage(design, fit.phases[keep], weights),
            "rule": (
                "the phase regression solved again on the kept stars with the "
                "weights and the clipped pixels of the fit; the bounds on the "
                "leverage and on the inflation of the variance are not applied"
            ),
        }
    }

    for index, pattern in enumerate(patterns):
        used = np.where(pattern, 0.0, weights)

        if np.count_nonzero(used > 0.0) < REGRESSION_TERMS:
            raise PSFStageError(
                f"The variant {number} ({kind}) leaves fewer than "
                f"{REGRESSION_TERMS} stars at a pixel of the footprint: it cannot be "
                "made.",
                record=record,
            )

        normal = design.T @ (used[:, None] * design)

        try:
            coefficients = np.linalg.solve(normal, design.T * used)
        except np.linalg.LinAlgError as error:
            raise PSFStageError(
                f"The phase regression of the variant {number} ({kind}) is "
                "singular: its stars do not determine the six coefficients.",
                record=record,
            ) from error

        per_pixel[:, :, inverse == index] = coefficients[:, :, None]

    images = np.einsum("mik,ik->mk", per_pixel, windows).reshape(
        REGRESSION_TERMS, side, side
    )
    profile = combine_profiles(
        [
            {
                "radius": fit.ring_radius[index],
                "value": fit.ring_value[index],
                "error": fit.ring_error[index],
            }
            for index in keep
        ]
    )

    wings = {"radius": profile["radius"], "value": profile["value"]}

    try:
        unclipped = _unclipped_kernels(images, wings, radii)
        negatives, warnings = _clip_record(unclipped, "the kernels of the variant")
    except ValueError as error:
        raise PSFStageError(
            f"The kernels of the variant {number} ({kind}) cannot be made: {error}",
            record=record,
        ) from error

    cube = _clipped_cube(unclipped)
    record["negatives"] = negatives
    rings = _negative_rings(
        images,
        profile["radius"],
        profile["value"],
        int(radii.support_half_size),
        float(radii.ring_edges[-1]),
    )
    record["profile"] = {
        "negative_rings_flux": None if rings is None else rings[0],
        "rule": (
            "the flux that setting the negative rings of the profile of the kept "
            "stars to zero adds to the zero phase, as a share of its sum, as the "
            "build records it"
        ),
    }
    variance = _builder_kernel_variance(per_pixel, variances, images, cube, record)
    identity = stage_identity(
        stage=PSF_STAGE,
        version=PSF_VERSION,
        settings={
            "variant": {
                "kind": kind,
                "of": build.psf.identity,
                "number": number,
                "seed": seed,
                "left_out": record["variant"]["left_out"],
            }
        },
    )
    record["identity"] = identity

    return _variant_psf(
        cube,
        route="stars",
        identity=identity,
        record=record,
        accept=bool(made["accept_outside_domain"]),
        warnings=tuple(warnings),
        kernel_variance=variance,
        noise_correlation=fit.noise_correlation,
    )


def _variant_psf(
    cube: FloatArray,
    *,
    route: str,
    identity: str,
    record: dict[str, Any],
    accept: bool,
    warnings: tuple[str, ...] = (),
    kernel_variance: FloatArray | None = None,
    noise_correlation: FloatArray | None = None,
) -> ImagePSF:
    """Return a variant through the common end of the stage, its stops recorded.

    A variant is a perturbation of a PSF, not a PSF: when its centring fails
    or its width lies outside the domain, or both, the state of each check is
    kept in its record, each with a warning, and the variant is returned, as
    the bounds on the leverage and on the inflation of the variance are
    skipped. A variant whose structure fails, or whose centring or width
    cannot be measured, is not a kernel, and stops with its record.
    ``warnings`` are those of the making of the variant.
    """
    native = cube[_CENTRE, _CENTRE]

    try:
        return assemble_psf(
            native,
            cube,
            route=route,
            identity=identity,
            record=record,
            warnings=warnings,
            accept_outside_domain=accept,
            kernel_variance=kernel_variance,
            noise_correlation=noise_correlation,
        )
    except PSFStageError as stop:
        built = dict(stop.record)

        if "centring" not in built:
            raise

        stops: dict[str, str] = {}
        every = list(built["warnings"])

        if "domain" in built:
            # The centring passed and the domain stopped: a width outside the
            # domain is recorded; a width that cannot be measured stops.
            if "state" not in built["domain"]:
                raise

            stops["domain"] = built["domain"]["state"]
        else:
            # The centring stopped: a centring that failed is recorded and the
            # domain is checked as the common end would have checked it; a
            # centring that cannot be measured stops.
            if "state" not in built["centring"]:
                raise

            stops["centring"] = built["centring"]["state"]

            try:
                built["domain"], domain_warnings = check_domain(
                    half_maximum_width(cube), accept_outside_domain=accept
                )
                every.extend(domain_warnings)
            except PSFStageError as outside:
                if "width" not in outside.record:
                    raise PSFStageError(
                        str(outside), record={**built, "domain": dict(outside.record)}
                    ) from outside

                built["domain"] = dict(outside.record)
                stops["domain"] = built["domain"]["state"]

        every.extend(
            f"The {check} of the variant is {state}, which would stop a PSF; the "
            "variant is a perturbation of one, so its state is recorded and it is "
            "kept."
            for check, state in stops.items()
        )
        built["warnings"] = every
        built["variant"] = {**built["variant"], "recorded_stop": stops}

        return ImagePSF(
            native=native / np.sum(native),
            cube=cube,
            route=route,
            width=float(built["domain"]["width"]),
            identity=identity,
            warnings=tuple(built["warnings"]),
            record=built,
        )


def _variants_from_model(psf: ImagePSF, check: PSFCheck) -> Iterator[ImagePSF]:
    """Yield the two dilations of a PSF from a file by its size uncertainty."""
    size = check.modes["size"]
    se = size.get("se")

    if se is None or not se > 0.0:
        raise ValueError(
            "The size mode of the comparison has no standard error, so the model "
            "cannot be dilated by it."
        )

    evaluator = effective_evaluator(np.array(psf.cube))
    half = psf.cube.shape[-1] // 2
    accept = psf.record["domain"]["state"] == "outside_declared"

    for sign in (1.0, -1.0):
        scale = math.exp(sign * se)
        variant = {
            "kind": "size_dilation",
            "of": psf.identity,
            "scale": scale,
            "ln_scale": sign * se,
            "check": check.identity,
            "rule": (
                "the model dilated by exp(+/-SE) about the window centroid of "
                "each phase, SE the standard error of the size mode, its "
                "negative values set to zero and recorded, each phase of "
                "unit sum; the light beyond the support is zero"
            ),
        }
        unclipped = np.empty(psf.cube.shape)
        offsets: list[list[float]] = []

        for index, (px, py) in enumerate(_GRID):
            j, i = divmod(index, _FACTOR)

            try:
                made = _dilated(evaluator, psf.cube[j, i], (px, py), half, scale)
            except ValueError as error:
                raise PSFStageError(
                    f"The dilation of the model by {scale:.6f} cannot be made: "
                    f"{error}",
                    record={
                        "variant": variant,
                        "centroids": {
                            "offsets": offsets,
                            "stopped_at": [float(px), float(py)],
                            "unit": _CENTROID_WORDS,
                        },
                    },
                ) from error

            unclipped[j, i], (cx, cy) = made
            offsets.append([float(cx - (half - px)), float(cy - (half - py))])

        try:
            negatives, warnings = _clip_record(unclipped, "the kernels of the variant")
        except ValueError as error:
            raise PSFStageError(
                f"The dilation of the model by {scale:.6f} cannot be made: {error}",
                record={
                    "variant": variant,
                    "centroids": {"offsets": offsets, "unit": _CENTROID_WORDS},
                    "phases": _phase_totals(unclipped),
                },
            ) from error

        cube = _clipped_cube(unclipped)
        identity = stage_identity(
            stage=PSF_STAGE,
            version=PSF_VERSION,
            settings={
                "variant": {
                    "kind": "size_dilation",
                    "of": psf.identity,
                    "scale": scale,
                    "check": check.identity,
                }
            },
        )
        yield _variant_psf(
            cube,
            route="file",
            identity=identity,
            record={
                "variant": variant,
                "negatives": negatives,
                "identity": identity,
            },
            accept=accept,
            warnings=tuple(warnings),
        )


_CENTROID_WORDS = (
    "offsets: per phase made, row by row of the cube (p_y outer, p_x inner), "
    "the window centroid of the phase of the model less where the phase puts "
    "the centre, [d_x, d_y] in pixels; stopped_at: the phase [p_x, p_y] whose "
    "window centroid could not be found"
)
"""How the stop of a dilation lists the window centroids it measured."""


def _phase_totals(kernels: FloatArray) -> dict[str, Any]:
    """Return the peak and the sum of every phase before the clip, as recorded.

    A value that is not finite is None, and ``finite`` says per phase whether
    every value of the phase is finite.
    """

    def listed(values: FloatArray) -> list[list[float | None]]:
        return [
            [float(value) if math.isfinite(value) else None for value in row]
            for row in values
        ]

    with np.errstate(invalid="ignore"):
        peaks = kernels.max(axis=(-2, -1))
        sums = kernels.sum(axis=(-2, -1))

    return {
        "peak": listed(peaks),
        "sum": listed(sums),
        "finite": np.isfinite(kernels).all(axis=(-2, -1)).tolist(),
        "unit": (
            "per phase [j][i], before its negative values are set to zero, in "
            "the units of the model"
        ),
    }


def _dilated(
    evaluator: EffectiveEvaluator,
    kernel: FloatArray,
    phase: tuple[float, float],
    half: int,
    scale: float,
) -> tuple[FloatArray, tuple[float, float]]:
    """Return a phase dilated about its window centroid, before the clip.

    The values of the cubic spline of the model, which may dip below zero,
    over ``scale**2``, and the window centroid ``(c_x, c_y)``, in pixels of
    the support, about which the phase is dilated; the caller sets the
    negative values to zero, records the share of the sum that removes, and
    normalises the phase.

    Raises
    ------
    ValueError
        If the window centroid of the phase cannot be found.
    """
    px, py = phase
    side = 2 * half + 1

    try:
        cx, cy = window_centroid(kernel, half - px, half - py, sigma=WINDOW_SIGMA)
    except (ValueError, RuntimeError) as error:
        raise ValueError(
            f"The window centroid of the phase ({px:+.3f}, {py:+.3f}) cannot be "
            f"found: {error}"
        ) from error

    offsets = np.arange(side, dtype=np.float64)
    xs = cx + (offsets[None, :] - cx) / scale - half + px
    ys = cy + (offsets[:, None] - cy) / scale - half + py
    xs, ys = np.broadcast_arrays(xs, ys)
    reach = half + 0.5
    inside = (np.abs(xs) <= reach) & (np.abs(ys) <= reach)
    values = np.zeros(xs.shape)
    values[inside] = evaluator(xs[inside], ys[inside])

    return values / scale**2, (float(cx), float(cy))


def jackknife_sd(values: ArrayLike, kind: str, n: int, d: int | None = None) -> float:
    """Return the standard deviation of a result from its values on variants.

    - ``"leave_one_out"``: the ``n`` values ``theta_(i)`` of the kernels
      without one star each give ``sqrt((n - 1) / n sum (theta_(i) -
      theta_bar)**2)``; their raw spread would be 3 to 5 times too small;
    - ``"delete_d"``: the ``M`` values ``theta_m`` of random subsets without
      ``d`` stars each give ``sqrt((n - d) / (d M) sum (theta_m -
      theta_bar)**2)``, the delete-d jackknife; the factor is 1 only when
      ``d = n / 2``.

    ``theta_bar`` is the mean of the values.

    Parameters
    ----------
    values : array-like
        The result on each variant, finite.
    kind : {"leave_one_out", "delete_d"}
        How the variants were made.
    n : int
        The number of stars of the full PSF, at least 2.
    d : int, optional
        For ``"delete_d"``, the stars deleted in each variant, in
        ``[1, n - 1]``.

    Returns
    -------
    float
        The standard deviation.

    Raises
    ------
    ValueError
        If the values, ``kind``, ``n`` or ``d`` break the rules above.
    """
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    n = _integer("n", n, least=2)

    if not np.all(np.isfinite(array)):
        raise ValueError("The values of the variants must be finite.")

    if kind == "leave_one_out":
        if d is not None:
            raise ValueError("d goes with the delete-d jackknife only.")

        if array.size != n:
            raise ValueError(
                f"The leave-one-out jackknife takes one value per star, {n}; got "
                f"{array.size}."
            )

        return float(math.sqrt((n - 1) / n * np.sum((array - array.mean()) ** 2)))

    if kind == "delete_d":
        if d is None:
            raise ValueError("The delete-d jackknife needs d.")

        d = _integer("d", d, least=1)

        if d >= n or array.size < 2:
            raise ValueError(
                f"The delete-d jackknife takes 1 <= d < n and at least two values; "
                f"got d = {d}, n = {n}, {array.size} values."
            )

        spread = float(np.sum((array - array.mean()) ** 2))

        return float(math.sqrt((n - d) / (d * array.size) * spread))

    raise ValueError(f"kind is 'leave_one_out' or 'delete_d'; got {kind!r}.")


# --- The rules of the module -------------------------------------------------------


def rule() -> dict[str, Any]:
    """Return the rules of the checks of this module, as identities hold them.

    Returns
    -------
    dict
        JSON-serializable: ``centring`` (:func:`centring_rule`);
        ``templates``, ``states``, ``stars`` and ``target``, the constants and
        the words of the templates, of the three states, of the comparison
        with the stars and of the PSF at the target.
    """
    return {
        "centring": centring_rule(),
        "templates": {
            "size_step": SIZE_STEP,
            "shear_step": SHEAR_STEP,
            "window_sigma": WINDOW_SIGMA,
            "smooth_widths": list(SMOOTH_WIDTHS),
            "smooth_radius": list(SMOOTH_RADIUS),
            "smooth_step": SMOOTH_STEP,
            "words": (
                "the derivatives of a kernel without noise, about the window "
                "centroid c of the kernel evaluated at the phase (the cube "
                "interleaved 1/11 px apart and its cubic spline); of a model, as "
                "from a file: T_s = (E_+ - E_-) / (2 ln size_step), E_+/- the kernel "
                "dilated by size_step^(+/-1), values over s^2; T_e1, T_e2 = (E(+e) - "
                "E(-e)) / (2 e), e = shear_step, E(e) the kernel stretched by ((1 + "
                "e) / (1 - e))^(1/4) along x or along x = y and shrunk by the same "
                "factor across, so that a round profile acquires the second-moment "
                "ellipticity chi = (Mxx - Myy) / (Mxx + Myy) = e; each normalised to "
                "unit sum on the window; of a PSF made from the stars, its smooth "
                "model K = sum_j c_j G_j, G_j the unit circular Gaussians of the "
                "smooth widths, c_j >= 0 by non-negative least squares on the "
                "effective PSF sampled every smooth_step px within smooth_radius[0] "
                "F_half + smooth_radius[1] px of the window centroid of the zero "
                "phase: T_s = sum c_j G_j (r^2 / s_j^2 - 2), T_e1 = sum c_j G_j (dx^2 "
                "- dy^2) / (2 s_j^2), T_e2 = sum c_j G_j dx dy / s_j^2, dx, dy from "
                "c, over the sum of K on the window, each made of zero sum by "
                "subtracting its sum times K normalised on the window"
            ),
        },
        "states": {
            "fail_quantile": FAIL_QUANTILE,
            "interval_quantile": INTERVAL_QUANTILE,
            "minimum_degrees": MINIMUM_DEGREES,
            "words": (
                "fail if |m| > tol and |m| / SE > t_nu(fail_quantile); pass if m +/- "
                "t_nu(interval_quantile) SE lies inside [-tol, tol]; inconclusive "
                "otherwise and when nu = N_eff - 1 < minimum_degrees"
            ),
        },
        "stars": {
            "modes": list(MODES),
            "fit_iterations": FIT_ITERATIONS,
            "fit_tolerance": FIT_TOLERANCE,
            "derivative_step": DERIVATIVE_STEP,
            "chi2_level": CHI2_LEVEL,
            "wing_clip": WING_CLIP,
            "window": WINDOW_RULE,
            "words": (
                "each star, held out of a kernel made from the stars or against the "
                "model at its position, fitted within fit_radius_fhalf F_half as f "
                "K(p + delta) + a_s T_s + a_1 T_e1 + a_2 T_e2 by generalised least "
                "squares with the pixel covariance S R S, S from the variance of the "
                "deleted residual V_ik + sum_(j != i) (H_ij / (1 - h_i))^2 V_jk or "
                "from s^2 / F^2 + max(K, 0) / (g F), the sky held at its far ring; "
                "the wing mode [EE_star(outer) - EE_star(inner)] - "
                "[EE_kernel(outer) - EE_kernel(inner)] at the wing radii, in units "
                "of the fitted flux on the same free pixels, a pixel beyond "
                "wing_clip standard deviations of its noise from the fitted kernel "
                "f K left out of both, its count and excess recorded, "
                "its error the noise of the annulus times the correlation factor; "
                "per mode the inverse-variance mean, its jackknife standard error "
                "over the stars and nu = Kish - 1, in the three states against the "
                "interim tolerances; only the size mode stops: a size fail, and an "
                "inconclusive size mode of a PSF from a file unless declared; the "
                "shears and the wing mode, until a calibration on synthetic fields "
                "refers their tolerances to the target, and an inconclusive size "
                "mode of a PSF made from the stars never stop: a state other than "
                "pass that does not stop warns, naming the mode, its state, its mean "
                "and its standard error, and is recorded as a limitation with its "
                "declaration, if any; for a PSF made from the stars, the size of "
                "every star also against one common reference, its smooth model on "
                "the 121 phases compared as a model from a file, without a state, "
                "and the effective position of the kernel, sum_i abar_i (x_i, y_i), "
                "abar_i the mean over the 121 phases of the weight x(p)^T A_i of "
                "star i in the kernel at the phase p, A = (X^T W X)^-1 X^T W the "
                "coefficients of the phase regression without the clipping"
            ),
        },
        "target": {
            "scatter_level": SCATTER_LEVEL,
            "carried_scatter_level": CARRIED_SCATTER_LEVEL,
            "target_scatter_limit": TARGET_SCATTER_LIMIT,
            "slope_warning": SLOPE_WARNING,
            "plane_significance": PLANE_SIGNIFICANCE,
            "leave_one_out_limit": LEAVE_ONE_OUT_LIMIT,
            "half_splits": HALF_SPLITS,
            "psfsize_size_slope": PSFSIZE_SIZE_SLOPE,
            "words": (
                "tau^2 by Paule-Mandel on the size modes, Q(tau^2) = N - 1, with the "
                "Q-profile interval at scatter_level, the sizes against the model at "
                "each star from a file and against the common smooth reference from "
                "the stars; the carried scatter tau_+^2, the one-sided "
                "carried_scatter_level upper bound of the Q profile, Q(tau_+^2) = "
                "chi2_(N-1)(1 - carried_scatter_level), 0 when Q(0) is not above "
                "it; a plane a + b x + c y centred on the target, weights 1 / "
                "(sigma_i^2 + tau^2) at the Paule-Mandel tau^2, its intercept "
                "variance sigma_plane^2; from the stars sigma_sys^2 = tau_field^2 + "
                "tau_rest^2 / N_eff + sigma_plane^2 + G + m^2, tau_field^2 + "
                "tau_rest^2 = tau_+^2, G = d^2 when |d| exceeds plane_significance "
                "sigma_d and 0 otherwise or without a plane, d = b (x_t - x_K) + c "
                "(y_t - y_K) the change of the plane from the effective position of "
                "the kernel (x_K, y_K) to the target, in which the intercept cancels, "
                "sigma_d^2 = g^T Cov(b, c) g, g = (x_t - x_K, y_t - y_K); tau and "
                "tau_+ are measured about the weighted mean, so a gradient across the "
                "field enters them as well as G: sigma_sys counts it twice, most near "
                "the kernel, and d / sigma_d cannot exceed sqrt(N - 1), so that with "
                "five stars or fewer the term is never carried; from the stars m "
                "the mean of the size mode, whatever its state, the offset common "
                "to the kernels without each star, its standard error recorded and "
                "not added, m^2 = 0 without a mean; from a file sigma_sys^2 = m^2 + "
                "SE^2 + tau_+^2 + colour^2, tau_+^2 only with the scatter of the "
                "stars; a declared inconclusive mode is recorded with sqrt(m^2 + "
                "SE^2), |m| for the size mode of a PSF made from the stars, None "
                "without a mean or a standard error that it needs; every mode that "
                "does not pass and every declared one is marked in_sigma_sys, true "
                "for the size mode, which sigma_sys holds, and enters_bars, its "
                "opposite, whether the uncertainties of the results must still "
                "carry it; every declared mode is among the kept modes, which the "
                "uncertainties of the results read alone; a warning above "
                "target_scatter_limit; variants: the "
                "kernels without one star below leave_one_out_limit stars, else "
                "half_splits random halves, and the model dilated by exp(+/-SE) for "
                "a file, a centring that fails or a width outside the domain "
                "recorded as the state of the variant; the kernels without one star "
                "or of a half record the clip of their phases and the negative rings "
                "of their profile as the build does"
            ),
        },
    }


# --- Validation helpers ------------------------------------------------------------


def _finite(name: str, value: Any) -> float:
    """Return a validated finite number."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")

    return float(value)


def _positive(name: str, value: Any) -> float:
    """Return a validated positive finite number."""
    number = _finite(name, value)

    if not number > 0.0:
        raise ValueError(f"{name} must be positive; got {value!r}.")

    return number


def _integer(name: str, value: Any, *, least: int) -> int:
    """Return a validated integer of at least ``least``."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer; got {value!r}.")

    if value < least:
        raise ValueError(f"{name} must be at least {least}; got {value!r}.")

    return int(value)


def _pair(name: str, value: Any) -> tuple[float, float]:
    """Return a validated pair of finite numbers."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence | np.ndarray):
        raise TypeError(f"{name} must be a pair of numbers; got {value!r}.")

    if len(value) != 2:
        raise ValueError(f"{name} must hold two numbers; got {value!r}.")

    return _finite(f"{name}[0]", float(value[0])), _finite(
        f"{name}[1]", float(value[1])
    )


__all__ = [
    "CARRIED_SCATTER_LEVEL",
    "CENTRING_LEVEL",
    "CENTRING_REACH",
    "CENTRING_TOLERANCE",
    "CENTRING_Z",
    "CHI2_LEVEL",
    "DERIVATIVE_STEP",
    "FAIL_QUANTILE",
    "FIT_ITERATIONS",
    "FIT_TOLERANCE",
    "HALF_SPLITS",
    "INTERVAL_QUANTILE",
    "LEAVE_ONE_OUT_LIMIT",
    "MINIMUM_DEGREES",
    "MODES",
    "PLANE_SIGNIFICANCE",
    "PSF_CHECK_STAGE",
    "PSF_CHECK_VERSION",
    "ROUTE_F_TARGET_SCATTERS",
    "SCATTER_LEVEL",
    "SHEAR_STEP",
    "SIZE_STEP",
    "SLOPE_WARNING",
    "SMOOTH_RADIUS",
    "SMOOTH_STEP",
    "SMOOTH_WIDTHS",
    "TARGET_SCATTER_LIMIT",
    "WING_CLIP",
    "EffectiveEvaluator",
    "ModeTemplates",
    "PSFCheck",
    "StarCheckSettings",
    "centring_rule",
    "check_centring",
    "check_psf_against_stars",
    "effective_evaluator",
    "jackknife_sd",
    "kish",
    "mode_templates",
    "psf_at_target",
    "psf_variants",
    "rule",
    "t_quantile",
    "three_states",
]
