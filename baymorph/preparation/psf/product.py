"""The product of the PSF stage, the check of its structure and its use by the fit.

The PSF stage delivers the effective PSF of an image, the optical PSF convolved
with the detector pixel, as a native kernel, an odd square, and a cube of the
same kernel at the 11 x 11 sub-pixel phases of the rendering. Element
``[j, i]`` of the cube is the kernel at the phase
``p = ((i - c) / 11, (j - c) / 11)``, ``c = 5``, and its pixel ``[b, a]`` is
the effective PSF at the offset ``(a - h + p_x, b - h + p_y)``,
``h = side // 2``: the layout of :class:`baymorph.simulation.psf.EmpiricalPSF`,
whose zero phase is the native kernel. This module holds what the two ways of
making the PSF, from the stars of the image and from a file, share:

- :class:`ImagePSF`, the product, and :func:`psf_from_product`, which rebuilds
  it from the product store after checking it again;
- :func:`check_structure`, the check of the structure of a kernel: float64,
  an odd square, finite and non-negative, every phase of unit sum within 1e-9
  and the zero phase equal to the normalised native kernel within 1e-12 of its
  peak;
- :func:`assemble_psf`, the common end of both ways: the check of the
  structure, the check of the centring of every phase of
  :mod:`baymorph.preparation.psf.checks`, then the half-maximum width and
  the check of the rendering domain of
  :mod:`baymorph.preparation.psf.domain`;
- :func:`checks_rule`, the rules of those checks, which every way enters in
  the identity of its product;
- :func:`as_empirical_psf`, the :class:`~baymorph.simulation.psf.EmpiricalPSF`
  that the fit reads, with no other change;
- :class:`StarProfile`, the azimuthal profile of the stars of an image, from
  which the wings of a PSF can be taken, and :func:`profile_settings`, the
  part of an identity that such a profile gives;
- :class:`PSFStageError`, a stop of the stage, which carries what was measured
  before it, so that the diagnostics of a refused kernel survive the stop.

A kernel is never repaired or converted: a kernel that fails a check stops the
stage with the cause, the numbers and the remedy.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from baymorph.preparation.identity import array_sha256, canonical_value, is_digest
from baymorph.preparation.store import StageProduct
from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR
from baymorph.simulation.psf import (
    SUBPIXEL_SUM_TOLERANCE,
    SUBPIXEL_ZERO_PHASE_TOLERANCE,
    EmpiricalPSF,
    validate_subpixel_kernels,
)

PSF_STAGE = "psf"
"""Name of the stage in the product store."""

PSF_VERSION = 1
"""Version of the rules of the stage; raising it changes every identity."""

DEFAULT_SUPPORT = 129
"""Side, in pixels, of the native kernel and of every phase of the cube, odd."""

FLUX_WITHIN_SUPPORT: Mapping[str, Any] = MappingProxyType(
    {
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
)
"""The flux convention of a product whose way declares no reference aperture
of the flux: every phase of the kernel has unit sum over the support, so the
flux of a fit is the flux within the support, and, where the wings come from
the profile of the stars, within the radius where that profile ends, beyond
which the kernel is zero (``profile_ends`` of the wings of a file; the end of
the profile of the stars for the way from the stars); every value is None but
``applied``, in words, and ``declared``, false. Both ways write a
``flux_convention`` section in the record of their product, with the keys of
this one in every form: ``reference_aperture_arcsec``, ``source``,
``factor``, the share of the flux in the reference aperture that falls within
the support, ``factor_alternative``, ``applied`` and ``declared``, whether
``factor`` is declared by the caller rather than measured. The way from the
stars always writes this one, and the way from a file writes it unless a far
wing or a reference aperture of the flux is declared."""

_ROUTES = ("stars", "file")
"""How a PSF is made: from the stars of the image, or from a file."""

_SECTIONS = ("route", "warnings", "structure", "centring", "domain")
"""Top-level keys of the record that :func:`assemble_psf` writes."""

_IMAGES = ("kernel", "cube")
"""Names of the images of the product in the store."""

_WIDTH_AGREEMENT = 1.0e-12
"""Largest difference, in pixels, between the half-maximum width recorded in a
stored product and the width its cube gives again: the estimator is
deterministic, so only rounding may separate them."""


class PSFStageError(ValueError):
    """A stop of the PSF stage, with what was measured before it.

    Parameters
    ----------
    message : str
        The cause, the numbers and the remedy.
    record : Mapping, optional
        What was measured before the stop, JSON-compatible with finite
        numbers only. None records nothing.

    Attributes
    ----------
    record : Mapping
        A read-only canonical copy of ``record``, empty when nothing was
        recorded, so that the diagnostics of a refused kernel survive the
        stop. A record that holds a value JSON cannot hold, or a number that
        is not finite, is replaced by ``{"record_error": ...}``, the type and
        the message of the error it raised: the stop keeps its message, and
        is never replaced by an error of its record.

    Raises
    ------
    TypeError
        If ``record`` is not a mapping.
    """

    def __init__(
        self, message: str, *, record: Mapping[str, Any] | None = None
    ) -> None:
        super().__init__(message)

        if record is None:
            record = {}

        if not isinstance(record, Mapping):
            raise TypeError(
                "The record of a stop of the PSF stage is a mapping; got "
                f"{type(record).__name__}."
            )

        try:
            canonical = canonical_value(record, where="PSFStageError.record")
        except (TypeError, ValueError) as error:
            canonical = {"record_error": f"{type(error).__name__}: {error}"}

        self.record = MappingProxyType(canonical)

    def __reduce__(self) -> tuple[Any, tuple[str, dict[str, Any]]]:
        # A read-only mapping cannot be pickled: rebuild the stop from its
        # message and a plain copy of its record, so that it can cross
        # process boundaries with its record.
        message = str(self.args[0]) if self.args else ""

        return _rebuild_stop, (message, dict(self.record))


def _rebuild_stop(message: str, record: dict[str, Any]) -> PSFStageError:
    """Return the stop that :meth:`PSFStageError.__reduce__` described."""
    return PSFStageError(message, record=record)


# --- The profile of the stars --------------------------------------------------


@dataclass(frozen=True, eq=False)
class StarProfile:
    """The azimuthal profile of the stars of an image, for the wings of a PSF.

    Profiles are not compared with ``==``: compare their records.

    Parameters
    ----------
    radius : array-like
        The mean distance of the pixels of each ring from the centre of the
        stars, in pixels: one-dimensional, finite, non-negative and strictly
        increasing.
    value : array-like
        The inverse-variance mean over the stars of the mean of each ring,
        each star divided by its flux in the square window of half-size
        ``window_half_size`` about its centre, the sky subtracted: the profile
        per unit window flux, one finite value per ring.
    error : array-like
        The standard error of ``value``, already multiplied by
        ``correlation_factor``: finite and positive, one per ring.
    window_half_size : int
        Half-size, in pixels, of the square window in which the flux of each
        star is measured; at least 1.
    correlation_factor : float
        The square root of the sum of the kernel of the noise correlation, by
        which the errors were multiplied: 1 for white noise, never below.
    n_stars : int
        The number of stars in the profile; at least 1.
    inner, outer : array-like
        The edges of each ring, in pixels: ring ``k`` holds the pixels at a
        distance ``d`` from the centre with ``inner[k] <= d < outer[k]``.
        Finite and non-negative, one per ring, with
        ``inner[k] <= radius[k] < outer[k]`` and ``outer[k] <= inner[k + 1]``:
        the rings increase and do not overlap, and gaps are allowed.

    Raises
    ------
    TypeError
        If an array does not hold real numbers, or a count or the correlation
        factor is not a number of the right kind.
    ValueError
        If an array is not one-dimensional, holds no ring or a value that is
        not finite, the arrays differ in length, or a rule above is broken.

    Notes
    -----
    The arrays are copied into read-only float64 arrays. Integer and
    floating-point inputs of at most double precision are accepted, since
    float64 holds their values.
    """

    radius: NDArray[np.float64] = field(repr=False)
    value: NDArray[np.float64] = field(repr=False)
    error: NDArray[np.float64] = field(repr=False)
    window_half_size: int
    correlation_factor: float
    n_stars: int
    inner: NDArray[np.float64] = field(repr=False)
    outer: NDArray[np.float64] = field(repr=False)

    def __post_init__(self) -> None:
        radius = _profile_array("radius", self.radius)
        count = radius.size
        value = _profile_array("value", self.value, size=count)
        error = _profile_array("error", self.error, size=count)
        inner = _profile_array("inner", self.inner, size=count)
        outer = _profile_array("outer", self.outer, size=count)

        for name, array in (("radius", radius), ("inner", inner), ("outer", outer)):
            if np.any(array < 0.0):
                index = int(np.flatnonzero(array < 0.0)[0])
                raise ValueError(
                    f"StarProfile.{name} must not be negative; {name}[{index}] = "
                    f"{float(array[index])!r}."
                )

        steps = np.flatnonzero(np.diff(radius) <= 0.0)

        if steps.size:
            index = int(steps[0]) + 1
            raise ValueError(
                "StarProfile.radius must increase strictly; radius["
                f"{index}] = {float(radius[index])!r} follows radius[{index - 1}] = "
                f"{float(radius[index - 1])!r}."
            )

        if np.any(error <= 0.0):
            index = int(np.flatnonzero(error <= 0.0)[0])
            raise ValueError(
                f"StarProfile.error must be positive; error[{index}] = "
                f"{float(error[index])!r}."
            )

        outside = np.flatnonzero((radius < inner) | (radius >= outer))

        if outside.size:
            index = int(outside[0])
            raise ValueError(
                f"Ring {index} of StarProfile does not contain its radius: "
                f"inner {float(inner[index])!r}, radius {float(radius[index])!r}, "
                f"outer {float(outer[index])!r}; the rule is inner <= radius < "
                "outer."
            )

        overlaps = np.flatnonzero(outer[:-1] > inner[1:])

        if overlaps.size:
            index = int(overlaps[0])
            raise ValueError(
                f"Rings {index} and {index + 1} of StarProfile overlap: ring "
                f"{index} ends at {float(outer[index])!r} and ring {index + 1} starts "
                f"at {float(inner[index + 1])!r}. Each ring must end where the next "
                "starts, or before it."
            )

        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "error", error)
        object.__setattr__(self, "inner", inner)
        object.__setattr__(self, "outer", outer)
        object.__setattr__(
            self,
            "window_half_size",
            _count("StarProfile.window_half_size", self.window_half_size),
        )
        object.__setattr__(self, "n_stars", _count("StarProfile.n_stars", self.n_stars))
        object.__setattr__(
            self,
            "correlation_factor",
            _correlation_factor(self.correlation_factor),
        )

    def as_record(self) -> dict[str, Any]:
        """Return the profile as JSON-compatible data, the arrays as lists.

        Returns
        -------
        dict
            ``radius``, ``value``, ``error``, ``inner`` and ``outer`` as lists,
            ``window_half_size``, ``correlation_factor`` and ``n_stars``, with
            sorted keys.
        """
        return canonical_value(
            {
                "radius": self.radius.tolist(),
                "value": self.value.tolist(),
                "error": self.error.tolist(),
                "inner": self.inner.tolist(),
                "outer": self.outer.tolist(),
                "window_half_size": self.window_half_size,
                "correlation_factor": self.correlation_factor,
                "n_stars": self.n_stars,
            },
            where="StarProfile",
        )


def profile_settings(profile: StarProfile | None) -> dict[str, Any] | None:
    """Return the part of an identity that a profile of the stars gives.

    Both routes enter a profile of the stars in the identity of their
    product in this form, so that two profiles that differ in any field give
    different identities.

    Parameters
    ----------
    profile : StarProfile or None
        The profile, or None when the product uses none.

    Returns
    -------
    dict or None
        The digests (:func:`~baymorph.preparation.identity.array_sha256`) of
        ``radius``, ``value``, ``error``, ``inner`` and ``outer``, with
        ``window_half_size``, ``correlation_factor`` and ``n_stars``; None
        without a profile.

    Raises
    ------
    TypeError
        If ``profile`` is neither a StarProfile nor None.
    """
    if profile is None:
        return None

    if not isinstance(profile, StarProfile):
        raise TypeError(
            "profile_settings takes a StarProfile or None, not "
            f"{type(profile).__name__}."
        )

    return {
        "radius": array_sha256(profile.radius),
        "value": array_sha256(profile.value),
        "error": array_sha256(profile.error),
        "inner": array_sha256(profile.inner),
        "outer": array_sha256(profile.outer),
        "window_half_size": profile.window_half_size,
        "correlation_factor": profile.correlation_factor,
        "n_stars": profile.n_stars,
    }


def _profile_array(
    name: str, value: ArrayLike, *, size: int | None = None
) -> NDArray[np.float64]:
    """Return one array of a star profile as a read-only float64 copy."""
    array = np.asarray(value)

    if (
        array.dtype.kind not in "iuf"
        or not np.can_cast(array.dtype, np.float64, casting="safe")
    ):
        raise TypeError(
            f"StarProfile.{name} must hold real numbers; got dtype {array.dtype}."
        )

    if array.ndim != 1 or array.size == 0:
        raise ValueError(
            f"StarProfile.{name} must be a one-dimensional array of at least one "
            f"ring; got the shape {array.shape}."
        )

    if size is not None and array.size != size:
        raise ValueError(
            f"StarProfile.{name} holds {array.size} values for {size} rings."
        )

    copy = np.array(array, dtype=np.float64, order="C", copy=True)
    bad = int(np.count_nonzero(~np.isfinite(copy)))

    if bad:
        raise ValueError(
            f"StarProfile.{name} holds values that are not finite: {bad} of them."
        )

    copy.setflags(write=False)

    return copy


def _count(name: str, value: Any) -> int:
    """Return a validated positive integer."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer; got {value!r}.")

    if value < 1:
        raise ValueError(f"{name} must be at least 1; got {value!r}.")

    return int(value)


def _correlation_factor(value: Any) -> float:
    """Return a validated correlation factor, a finite number of at least 1."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(
            f"StarProfile.correlation_factor must be a number; got {value!r}."
        )

    if not math.isfinite(value) or value < 1.0:
        raise ValueError(
            "StarProfile.correlation_factor must be a finite number of at least "
            f"1, 1 for white noise; got {value!r}."
        )

    return float(value)


# --- The product ----------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ImagePSF:
    """The product of the PSF stage.

    Products are not compared with ``==``: compare their identities. Build it
    with :func:`assemble_psf` or :func:`psf_from_product`, which check the
    kernel; the constructor checks only the types and the shapes of the
    fields.

    Parameters
    ----------
    native : ndarray
        The effective PSF at integer offsets: float64, an odd square, of unit
        sum. Stored as a read-only C-contiguous copy.
    cube : ndarray
        The effective PSF at the 11 x 11 sub-pixel phases, float64, shaped
        ``(11, 11, side, side)`` with ``side`` the side of ``native``. Stored
        as a read-only C-contiguous copy.
    route : str
        How the PSF was made: ``"stars"`` or ``"file"``.
    width : float
        The half-maximum width of the effective PSF, in pixels
        (:func:`~baymorph.preparation.psf.domain.half_maximum_width`).
    identity : str
        Identity of the product, a SHA-256 digest.
    warnings : tuple of str
        What the stage records and shows.
    record : Mapping
        What the stage measured, JSON-compatible with finite numbers only.
        Stored as a read-only canonical copy, with sorted keys and lists.

    Raises
    ------
    TypeError
        If a field has the wrong type, or an array is not float64.
    ValueError
        If the arrays have the wrong shapes, the route is unknown, the width
        is not a positive finite number or the identity is not a digest.
    """

    native: NDArray[np.float64] = field(repr=False)
    cube: NDArray[np.float64] = field(repr=False)
    route: str
    width: float
    identity: str
    warnings: tuple[str, ...]
    record: Mapping[str, Any] = field(repr=False)

    def __post_init__(self) -> None:
        native = _frozen_copy("native", self.native, ndim=2)
        cube = _frozen_copy("cube", self.cube, ndim=4)
        expected = (SUBPIXEL_FACTOR, SUBPIXEL_FACTOR, *native.shape)

        if cube.shape != expected:
            raise ValueError(
                f"ImagePSF.cube must have the shape {expected}, the phases of the "
                f"native kernel of shape {native.shape}; got {cube.shape}."
            )

        if not isinstance(self.record, Mapping):
            raise TypeError(
                f"ImagePSF.record must be a mapping; got {type(self.record).__name__}."
            )

        object.__setattr__(self, "native", native)
        object.__setattr__(self, "cube", cube)
        object.__setattr__(self, "route", _route(self.route))
        object.__setattr__(self, "width", _width(self.width))
        object.__setattr__(self, "identity", _identity(self.identity))
        object.__setattr__(
            self, "warnings", _warnings(self.warnings, where="ImagePSF.warnings")
        )
        object.__setattr__(
            self,
            "record",
            MappingProxyType(canonical_value(self.record, where="psf.record")),
        )

    def product(self) -> StageProduct:
        """Return the product of the stage, for the product store.

        The native kernel and the cube are the float64 FITS images ``kernel``
        and ``cube``: the unit sums within 1e-9 and the zero phase within
        1e-12 of the peak would not survive float32.
        """
        return StageProduct(
            stage=PSF_STAGE,
            version=PSF_VERSION,
            identity=self.identity,
            record=dict(self.record),
            images={"kernel": self.native, "cube": self.cube},
        )


def _frozen_copy(name: str, value: Any, *, ndim: int) -> NDArray[np.float64]:
    """Return a read-only C-contiguous float64 copy of an array of the product."""
    if not isinstance(value, np.ndarray):
        raise TypeError(
            f"ImagePSF.{name} must be a NumPy array; got {type(value).__name__}."
        )

    if value.dtype.type is not np.float64:
        raise TypeError(
            f"ImagePSF.{name} must be float64; got {value.dtype}. A kernel is never "
            "converted."
        )

    if value.ndim != ndim:
        raise ValueError(
            f"ImagePSF.{name} must have {ndim} dimensions; got the shape "
            f"{value.shape}."
        )

    copy = np.array(value, dtype=np.float64, order="C", copy=True)
    copy.setflags(write=False)

    return copy


# --- The check of the structure ---------------------------------------------------


def check_structure(
    native: NDArray[np.float64], cube: NDArray[np.float64]
) -> dict[str, Any]:
    """Check the structure of a PSF kernel and its sub-pixel phases.

    The arrays must be float64: a kernel of lower precision is refused, never
    converted, because the unit sums within 1e-9 and the zero phase within
    1e-12 of the peak do not survive it. The native kernel must be finite and
    non-negative with a positive sum. Then
    :func:`baymorph.simulation.psf.validate_subpixel_kernels` checks, against
    the native kernel normalised to unit sum, that the native kernel is an odd
    square, that the cube has the shape ``(11, 11, side, side)``, and that it
    is finite and non-negative with every phase of unit sum within 1e-9 and
    the zero phase equal to the normalised native kernel within 1e-12 of its
    peak, the rules the fit applies to an
    :class:`~baymorph.simulation.psf.EmpiricalPSF`.

    Parameters
    ----------
    native : ndarray
        The native kernel, the effective PSF at integer offsets.
    cube : ndarray
        The kernel at the 11 x 11 sub-pixel phases.

    Returns
    -------
    dict
        JSON-compatible: ``side``; ``native_shape`` and ``cube_shape``;
        ``dtype`` and ``non_finite``, each with ``native`` and ``cube``;
        ``native_sum`` and ``native_smallest_value``; ``smallest_value``, the
        smallest finite value of the cube; ``largest_sum_deviation``, the
        largest ``|sum - 1|`` over the phases; ``zero_phase_difference``, the
        largest difference between the zero phase and the normalised native
        kernel, over the peak of the latter; and ``tolerances``, ``sum`` and
        ``zero_phase``. A statistic that cannot be computed, on values that
        are not finite or arrays of the wrong shape, is None.

    Raises
    ------
    PSFStageError
        If any check fails; its record holds the statistics above, as far as
        they were computed.
    """
    record: dict[str, Any] = {}

    for name, array in (("native kernel", native), ("cube", cube)):
        if not isinstance(array, np.ndarray):
            raise PSFStageError(
                f"The {name} of the PSF must be a NumPy array of float64; got "
                f"{type(array).__name__}. Pass the arrays the PSF was made as.",
                record=record,
            )

    record["native_shape"] = list(native.shape)
    record["cube_shape"] = list(cube.shape)
    record["dtype"] = {"native": native.dtype.name, "cube": cube.dtype.name}

    if native.dtype.type is not np.float64 or cube.dtype.type is not np.float64:
        raise PSFStageError(
            f"The native kernel and the cube of the PSF must be float64; they are "
            f"{native.dtype} and {cube.dtype}. The unit sums within "
            f"{SUBPIXEL_SUM_TOLERANCE:g} and the zero phase within "
            f"{SUBPIXEL_ZERO_PHASE_TOLERANCE:g} of the peak do not survive a lower "
            "precision: make the kernel in float64. A kernel is never converted.",
            record=record,
        )

    square = native.ndim == 2 and native.shape[0] == native.shape[1]
    native_bad = int(np.count_nonzero(~np.isfinite(native)))
    cube_bad = int(np.count_nonzero(~np.isfinite(cube)))
    total = float(np.sum(native)) if native_bad == 0 else math.nan
    record["side"] = int(native.shape[0]) if square else None
    record["non_finite"] = {"native": native_bad, "cube": cube_bad}
    record["native_sum"] = _finite_or_none(total)
    record["native_smallest_value"] = _smallest(native)
    record["smallest_value"] = _smallest(cube)
    record["largest_sum_deviation"] = None
    record["zero_phase_difference"] = None
    record["tolerances"] = {
        "sum": SUBPIXEL_SUM_TOLERANCE,
        "zero_phase": SUBPIXEL_ZERO_PHASE_TOLERANCE,
    }
    remedy = "Rebuild the kernel; the stage never repairs a kernel."

    if native_bad:
        raise PSFStageError(
            "The native kernel of the PSF holds values that are not finite: "
            f"{native_bad} of them. {remedy}",
            record=record,
        )

    if native.size and np.any(native < 0.0):
        negatives = int(np.count_nonzero(native < 0.0))
        raise PSFStageError(
            "The native kernel of the PSF holds negative values: "
            f"{negatives} of them, the smallest "
            f"{record['native_smallest_value']:.3e}; a PSF is "
            "non-negative. Clip the kernel where it was made, and record it there. "
            f"{remedy}",
            record=record,
        )

    if not (math.isfinite(total) and total > 0.0):
        raise PSFStageError(
            f"The native kernel of the PSF sums to {_number(total)}, not a positive "
            f"finite number, so it cannot be normalised. {remedy}",
            record=record,
        )

    normalised = native / total
    expected = (SUBPIXEL_FACTOR, SUBPIXEL_FACTOR, *native.shape)

    if square and cube.shape == expected and cube_bad == 0:
        centre = (SUBPIXEL_FACTOR - 1) // 2
        sums = cube.sum(axis=(-2, -1))
        difference = np.abs(cube[centre, centre] - normalised).max()
        record["largest_sum_deviation"] = _finite_or_none(
            float(np.abs(sums - 1.0).max())
        )
        record["zero_phase_difference"] = _finite_or_none(
            float(difference / normalised.max())
        )

    try:
        validate_subpixel_kernels(cube, normalised)
    except ValueError as error:
        raise PSFStageError(
            f"The PSF fails the check of its structure: {error} Native kernel of "
            f"shape {native.shape}, cube of shape {cube.shape}; largest |sum - 1| "
            f"over the phases {_number(record['largest_sum_deviation'])}; "
            "zero-phase difference "
            f"{_number(record['zero_phase_difference'])} of the peak; smallest "
            f"value {_number(record['smallest_value'])}; values that are not "
            f"finite: {cube_bad}. The kernel must be an odd square "
            "and the cube of shape (11, 11, side, side), finite and "
            f"non-negative, with every phase of unit sum within "
            f"{SUBPIXEL_SUM_TOLERANCE:g} and the zero phase equal to the "
            "normalised native kernel within "
            f"{SUBPIXEL_ZERO_PHASE_TOLERANCE:g} of its peak. {remedy}",
            record=record,
        ) from error

    return record


def _smallest(array: NDArray[np.float64]) -> float | None:
    """Return the smallest finite value of an array, or None without one."""
    finite = array[np.isfinite(array)]

    return float(finite.min()) if finite.size else None


def _finite_or_none(value: float) -> float | None:
    """Return a finite number for a record, or None."""
    return float(value) if math.isfinite(value) else None


def _number(value: float | None) -> str:
    """Return a number of a record for a message."""
    return "not finite" if value is None or not math.isfinite(value) else f"{value:.3e}"


# --- The end of both ways -------------------------------------------------------


def checks_rule() -> dict[str, Any]:
    """Return the rules of the checks common to both ways, as identities hold them.

    Every way of making a PSF enters them in the settings of the identity of
    its product, so that a change of a tolerance of the structure, of an edge
    of the domain or of the estimator of the width changes the identities,
    beside :data:`PSF_VERSION`.

    Returns
    -------
    dict
        JSON-serializable: ``structure``, the tolerances of the check of the
        structure, ``sum_tolerance`` and ``zero_phase_tolerance``, with the
        number of phases along each axis, ``subpixel_factor``; ``centring``,
        the rule of the centring of every phase: its tolerance of 0.05 px,
        its constant 3.704 and the Gaussian window of 1.2 px of the centroid,
        :func:`baymorph.preparation.psf.checks.centring_rule`; and
        ``domain``, the rules of the width and of the check of the domain,
        :func:`baymorph.preparation.psf.domain.rule`.
    """
    # The modules of the checks import this one, so they are imported when
    # they are needed, as in assemble_psf.
    from baymorph.preparation.psf import checks, domain

    return {
        "structure": {
            "sum_tolerance": SUBPIXEL_SUM_TOLERANCE,
            "zero_phase_tolerance": SUBPIXEL_ZERO_PHASE_TOLERANCE,
            "subpixel_factor": SUBPIXEL_FACTOR,
        },
        "centring": checks.centring_rule(),
        "domain": domain.rule(),
    }


def assemble_psf(
    native: NDArray[np.float64],
    cube: NDArray[np.float64],
    *,
    route: str,
    identity: str,
    record: Mapping[str, Any],
    warnings: tuple[str, ...] = (),
    accept_outside_domain: bool = False,
    kernel_variance: ArrayLike | None = None,
    noise_correlation: ArrayLike | None = None,
) -> ImagePSF:
    """Check a PSF and return the product of the stage.

    The common end of both ways of making a PSF:

    1. the check of the structure (:func:`check_structure`);
    2. the check of the centring of every phase
       (:func:`~baymorph.preparation.psf.checks.check_centring`): the window
       centroid of the kernel at each phase within 0.05 px of where the
       phase puts the centre, compared with its standard deviation when the
       way gives the variance of the kernel; a kernel that fails stops, and
       an inconclusive one warns;
    3. the half-maximum width of the effective PSF
       (:func:`~baymorph.preparation.psf.domain.half_maximum_width`) and the
       check that it lies in the domain where the rendering was validated
       (:func:`~baymorph.preparation.psf.domain.check_domain`).

    The record of the product is the record of the route with five sections
    added: ``route``; ``warnings``, the warnings of the route followed by the
    warning of the centring when it is inconclusive and by the warning of the
    domain when ``accept_outside_domain`` was needed; ``structure``, the
    record of the check of the structure; ``centring``, the record of the
    check of the centring; and ``domain``, the record of the check of the
    domain, which holds the ``width``. The native kernel is stored normalised
    to unit sum.

    Parameters
    ----------
    native : ndarray
        The native kernel, float64.
    cube : ndarray
        The kernel at the 11 x 11 sub-pixel phases, float64.
    route : str
        ``"stars"`` or ``"file"``.
    identity : str
        Identity of the product, a SHA-256 digest computed by the route.
    record : Mapping
        What the route measured, JSON-compatible with finite numbers only,
        without the five keys above.
    warnings : tuple of str, default=()
        The warnings of the route.
    accept_outside_domain : bool, default=False
        Accept a PSF whose width lies outside the validated domain; the record
        and a warning keep it as a limitation.
    kernel_variance : array-like, optional
        The variance of every pixel of the kernel at every phase, in the
        normalisation of the cube, on a square footprint centred in the
        support, shaped ``(11, 11, S, S)``, as the way from the stars gives
        it; None for a deterministic kernel, such as a PSF from a file.
    noise_correlation : array-like, optional
        The stationary correlation of the noise of the image, on a square
        grid of lags of odd side, 1 at its centre; None for white noise. Used
        with ``kernel_variance``.

    Returns
    -------
    ImagePSF
        The checked product.

    Raises
    ------
    TypeError
        If ``record`` is not a mapping or holds a value that JSON cannot hold,
        ``warnings`` is not a tuple of strings, ``accept_outside_domain`` is
        not a bool, or ``kernel_variance`` or ``noise_correlation`` does not
        hold real numbers.
    ValueError
        If the route is unknown, the identity is not a digest, the record
        holds a number that is not finite or one of the five keys above, or
        ``kernel_variance`` or ``noise_correlation`` breaks its rules.
    PSFStageError
        If a check stops the stage; its record holds the record built so far:
        the record of the route with ``route`` and ``warnings``, the sections
        of the checks that passed, and the section of the check that stopped.
    """
    # The checks of the centring and of the domain stop with a PSFStageError,
    # defined here, so their modules import this one and are imported when
    # they are needed.
    from baymorph.preparation.psf.checks import check_centring
    from baymorph.preparation.psf.domain import check_domain, half_maximum_width

    route = _route(route)
    identity = _identity(identity)
    warnings = _warnings(warnings, where="The warnings of the route")
    accept = _flag("accept_outside_domain", accept_outside_domain)

    if not isinstance(record, Mapping):
        raise TypeError(
            f"The record of the route is a mapping; got {type(record).__name__}."
        )

    built = canonical_value(record, where="psf.record")
    reserved = [key for key in _SECTIONS if key in built]

    if reserved:
        raise ValueError(
            f"The record of the route holds {reserved}, which the stage writes "
            f"itself: {list(_SECTIONS)}. Rename those keys in the record of the "
            "route."
        )

    built["route"] = route
    built["warnings"] = list(warnings)

    try:
        built["structure"] = check_structure(native, cube)
    except PSFStageError as error:
        raise PSFStageError(
            str(error), record={**built, "structure": dict(error.record)}
        ) from error

    try:
        centring, centring_warnings = check_centring(
            cube,
            kernel_variance=kernel_variance,
            noise_correlation=noise_correlation,
        )
    except PSFStageError as error:
        raise PSFStageError(
            str(error), record={**built, "centring": dict(error.record)}
        ) from error

    built["warnings"] = [*warnings, *centring_warnings]
    built["centring"] = centring

    try:
        width = half_maximum_width(cube)
        domain, domain_warnings = check_domain(
            width, accept_outside_domain=accept
        )
    except PSFStageError as error:
        raise PSFStageError(
            str(error), record={**built, "domain": dict(error.record)}
        ) from error

    every_warning = (*warnings, *centring_warnings, *domain_warnings)
    built["warnings"] = list(every_warning)
    built["domain"] = domain

    return ImagePSF(
        native=native / np.sum(native),
        cube=cube,
        route=route,
        width=width,
        identity=identity,
        warnings=every_warning,
        record=built,
    )


# --- The boundary with the fit and the store --------------------------------------


def as_empirical_psf(psf: ImagePSF) -> EmpiricalPSF:
    """Return the empirical PSF that the fit reads from a product of the stage.

    Parameters
    ----------
    psf : ImagePSF
        The product.

    Returns
    -------
    EmpiricalPSF
        ``EmpiricalPSF(native, subpixel_kernels=cube)`` on writable copies of
        the arrays of the product, with no other change: the fit checks them
        again and renders with the sub-pixel phases.

    Raises
    ------
    TypeError
        If ``psf`` is not an ImagePSF.
    """
    if not isinstance(psf, ImagePSF):
        raise TypeError(
            f"as_empirical_psf takes an ImagePSF, not {type(psf).__name__}."
        )

    return EmpiricalPSF(
        np.array(psf.native, copy=True),
        subpixel_kernels=np.array(psf.cube, copy=True),
    )


def psf_from_product(product: StageProduct) -> ImagePSF:
    """Rebuild the product of the stage from the product store, checking it.

    The product, as :meth:`baymorph.preparation.store.ProductStore.load`
    reads it, must be of the stage ``psf`` at version 1 and hold the images
    ``kernel`` and ``cube`` and nothing else. The kernel passes
    :func:`check_structure` again. The record must hold the identity of the
    product, ``identity``, which both routes write in it, and the section of
    the centring of the phases, ``centring``, in a state that a product can
    have, ``"pass"`` or ``"inconclusive"``, since a kernel that fails it is
    never stored. The half-maximum width of the kernel, computed again, must
    equal the width of the record within 1e-12 px, and the ``domain`` section
    of the record must be the one the check of the domain gives for that
    width. The route, the warnings and the width are read from the record.

    Parameters
    ----------
    product : StageProduct
        The product read from the store.

    Returns
    -------
    ImagePSF
        The product, with the identity and the record of the store.

    Raises
    ------
    TypeError
        If ``product`` is not a StageProduct.
    PSFStageError
        If the product is of another stage or version, lacks an image or a
        section of the record, fails the check of its structure, or its record
        does not match its identity or its cube.
    """
    from baymorph.preparation.psf.domain import check_domain, half_maximum_width

    if not isinstance(product, StageProduct):
        raise TypeError(
            f"psf_from_product takes a StageProduct, not {type(product).__name__}."
        )

    rebuild = "Rebuild the product with this version of the stage."

    if product.stage != PSF_STAGE or product.version != PSF_VERSION:
        raise PSFStageError(
            f"The product is of the stage {product.stage!r} at version "
            f"{product.version}, not of the stage {PSF_STAGE!r} at version "
            f"{PSF_VERSION}. {rebuild}",
            record={"stage": product.stage, "version": product.version},
        )

    if sorted(product.images) != sorted(_IMAGES) or product.arrays:
        raise PSFStageError(
            f"The PSF product holds the images {sorted(product.images)} and the "
            f"arrays {sorted(product.arrays)}; it must hold the images "
            f"{sorted(_IMAGES)} and no array. {rebuild}",
            record={
                "images": sorted(product.images),
                "arrays": sorted(product.arrays),
            },
        )

    native = product.images["kernel"]
    cube = product.images["cube"]
    check_structure(native, cube)
    record = product.record

    if "identity" not in record:
        raise PSFStageError(
            "The record of the PSF product holds no identity: both routes write "
            f"the identity of the product, {product.identity!r}, in its record, so "
            "the record was not written by this version of the stage, or was "
            f"altered. {rebuild}",
            record={"recorded_identity": None, "identity": product.identity},
        )

    if record["identity"] != product.identity:
        raise PSFStageError(
            "The record of the PSF product holds the identity "
            f"{record['identity']!r}, not the identity of the product, "
            f"{product.identity!r}: the record belongs to another product, or was "
            f"altered. {rebuild}",
            record={
                "recorded_identity": record["identity"],
                "identity": product.identity,
            },
        )

    route = record.get("route")
    warnings = record.get("warnings")
    domain = record.get("domain")
    centring = record.get("centring")
    invalid = [
        key
        for key, valid in (
            ("route", isinstance(route, str) and route in _ROUTES),
            (
                "warnings",
                isinstance(warnings, list)
                and all(isinstance(item, str) for item in warnings),
            ),
            ("structure", isinstance(record.get("structure"), Mapping)),
            (
                "centring",
                isinstance(centring, Mapping)
                and centring.get("state") in ("pass", "inconclusive"),
            ),
            (
                "domain",
                isinstance(domain, Mapping) and _is_width(domain.get("width")),
            ),
        )
        if not valid
    ]

    if invalid:
        raise PSFStageError(
            f"The record of the PSF product holds no valid {', '.join(invalid)}: "
            f"it was not written by this version of the stage. {rebuild}",
            record={"invalid_sections": invalid},
        )

    recorded = float(domain["width"])
    width = half_maximum_width(cube)
    difference = abs(width - recorded)

    if not difference <= _WIDTH_AGREEMENT:
        raise PSFStageError(
            f"The half-maximum width in the record of the PSF product, "
            f"{recorded!r} px, differs from the width its cube gives, {width!r} "
            f"px, by {difference:.3e} px, more than {_WIDTH_AGREEMENT:g} px: the "
            "record or the cube was altered after the product was made, or the "
            f"product was made under other rules. {rebuild}",
            record={
                "recorded_width": recorded,
                "width": width,
                "difference": difference,
                "tolerance": _WIDTH_AGREEMENT,
            },
        )

    # The declaration, when there was one, is the state the record keeps.
    expected, _ = check_domain(recorded, accept_outside_domain=True)

    if expected != dict(domain):
        raise PSFStageError(
            f"The domain section of the record of the PSF product, {dict(domain)}, "
            f"is not the one the check of the domain gives for its width, "
            f"{expected}: the record was altered, or the product was made under "
            f"other rules. {rebuild}",
            record={"recorded": dict(domain), "expected": expected},
        )

    return ImagePSF(
        native=native,
        cube=cube,
        route=route,
        width=recorded,
        identity=product.identity,
        warnings=tuple(warnings),
        record=record,
    )


# --- Validation -------------------------------------------------------------------


def _route(route: Any) -> str:
    """Return a validated route."""
    if not isinstance(route, str) or route not in _ROUTES:
        raise ValueError(f"The route of a PSF is 'stars' or 'file'; got {route!r}.")

    return route


def _identity(identity: Any) -> str:
    """Return a validated identity."""
    if not is_digest(identity):
        raise ValueError(
            "The identity of a PSF product is a SHA-256 digest, 64 lower-case "
            f"hexadecimal digits; got {identity!r}."
        )

    return identity


def _warnings(warnings: Any, *, where: str) -> tuple[str, ...]:
    """Return validated warnings, a tuple of strings."""
    if not isinstance(warnings, tuple) or not all(
        isinstance(item, str) for item in warnings
    ):
        raise TypeError(f"{where} must be a tuple of strings; got {warnings!r}.")

    return warnings


def _flag(name: str, value: Any) -> bool:
    """Return a validated bool."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be True or False; got {value!r}.")

    return value


def _is_width(value: Any) -> bool:
    """Return whether ``value`` is a positive finite number of pixels."""
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0.0
    )


def _width(value: Any) -> float:
    """Return a validated half-maximum width."""
    if not _is_width(value):
        raise ValueError(
            f"The half-maximum width of a PSF is a positive finite number of "
            f"pixels; got {value!r}."
        )

    return float(value)


__all__ = [
    "DEFAULT_SUPPORT",
    "FLUX_WITHIN_SUPPORT",
    "PSF_STAGE",
    "PSF_VERSION",
    "ImagePSF",
    "PSFStageError",
    "StarProfile",
    "as_empirical_psf",
    "assemble_psf",
    "check_structure",
    "checks_rule",
    "profile_settings",
    "psf_from_product",
]
