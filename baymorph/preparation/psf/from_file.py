"""A PSF from a file: the effective PSF of an image from a model of its PSF.

The PSF stage of the preparation delivers the effective PSF of an image, the
optical PSF convolved with the response of its pixels, at the 11 x 11
sub-pixel phases that the fit reads. This module makes it from a model of
the PSF supplied as a FITS file, a library model or a model made through the
resampling of the image, with the declarations of :class:`PSFFile`; the
stage never guesses what the file holds. :func:`psf_from_file` is the route:

1. the file is read, and refused if it holds a value that is not finite or is
   negative, no light, or an even side without a declared centre;
2. its pixel scale must be the scale of the image divided by its
   oversampling;
3. its pixel response must agree with the resampling of the image, which
   :func:`image_resampling` reads from the opening when its header records a
   resampling kernel, and which the caller declares otherwise;
4. it is flipped and turned into the frame of the image, exactly, and its
   declared centre moved to the nearest sample;
5. it is converted to every phase by an exact shift. A file sampled two or
   more times per image pixel is shifted in Fourier space: the transform of
   the zero-padded file, times the transfer function of the image pixel for
   an optical model, divided by that of a fine pixel for a file of
   integrals, times the phase ramp of the shift, and sampled at the integer
   offsets of the support. A file sampled once per pixel, already an
   effective PSF, is shifted by its band-limited interpolant in the core,
   blended into a cubic-spline shift in the wings;
6. the shift includes the re-centring on the window centroid of the zero
   phase, the convention of the empirical PSF builder, so the cube is never
   interpolated after the conversion;
7. the conversion is gated by the spectrum of the file: beyond 0.9 of its
   Nyquist frequency for a file sampled two or more times per pixel, on the
   Nyquist frequency of the image for a file sampled once;
8. negative values the conversion leaves are refused when they exceed its
   error bound, and set to zero otherwise;
9. the light of the file beyond the support and beyond its own footprint is
   recorded, and a file smaller than the support needs wings; with the wings
   of the file, the stage warns when that light exceeds half a per cent of
   the flux;
10. optionally, the wings are rescaled to the azimuthal profile of the stars
    of the image, and replaced by it beyond the footprint of the file
    (:func:`wings_from_stars`); the stage warns when setting the negative
    rings of that profile to zero adds more than 1e-3 of the flux, as the way
    from the stars does.

Positions in the file are 0-based pixel coordinates with ``x`` along the
columns; a sample ``u`` of a file sampled ``n`` times per image pixel lies
``(u - c) / n`` image pixels from the centre ``c``. Element ``[j, i]`` of the
cube is the kernel at the phase ``p = ((i - 5) / 11, (j - 5) / 11)``; its pixel
``[b, a]`` is the effective PSF at the offset ``(a - h + p_x, b - h + p_y)``
from the centre of the PSF, ``h = support // 2``, the layout of
:class:`baymorph.simulation.psf.EmpiricalPSF`.

Every stop of the route is a
:class:`~baymorph.preparation.psf.product.PSFStageError` that carries the
cause, the numbers, the remedy and the record built so far; the errors of the
caller's arguments are plain :class:`TypeError` or :class:`ValueError`.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.fft import next_fast_len
from scipy.ndimage import map_coordinates, spline_filter

from baymorph.pipeline.empirical_psf_builder import (
    CENTROID_TOLERANCE,
    WINDOW_SIGMA,
    WING_BLEND,
    WING_START,
    window_centroid,
)
from baymorph.preparation.identity import (
    canonical_value,
    file_identity,
    stage_identity,
)
from baymorph.preparation.opening import (
    OpenedObservation,
    image_hdu,
    read_hdu_pixels,
)
from baymorph.preparation.psf.product import (
    DEFAULT_SUPPORT,
    PSF_STAGE,
    PSF_VERSION,
    ImagePSF,
    PSFStageError,
    StarProfile,
    assemble_psf,
    checks_rule,
    profile_settings,
)
from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR

FloatArray = NDArray[np.float64]

# --- The declarations ---------------------------------------------------------

PIXEL_RESPONSES = ("none", "box", "drop", "drop_box")
"""Pixel responses a file may hold: ``none``, an optical PSF before any
pixel; ``box``, the detector pixel of a native image; ``drop``, the drop of a
resampling point-sampled at the centres of the output pixels, without an
output box, as for a Gaussian drizzle kernel; ``drop_box``, a drop that
includes the output pixel, as for a square-kernel mosaic. ``none`` makes an
optical file, the other three an effective one."""

SAMPLINGS = ("point", "integral")
"""How a file samples its PSF: ``point``, samples of the function;
``integral``, integrals over its fine pixels."""

NORMALISATIONS = ("total", "unit")
"""How a file is normalised: ``total``, the share of the whole flux that falls
inside its footprint, so that its sum is at most one and the light it misses
is one minus its sum; ``unit``, normalised inside its footprint, so that the
light it misses is unknown."""

WINGS = ("file", "stars")
"""Where the wings come from: ``file``, the file alone; ``stars``, the file
rescaled to the azimuthal profile of the stars of the image, and that profile
beyond the footprint of the file (:func:`wings_from_stars`)."""

ROTATIONS = (0, 90, 180, 270)
"""Rotations, in degrees, that turn a file into the frame of the image: a
rotation of 90 degrees takes a feature at the offset ``(+1, 0)`` of the file
to ``(0, +1)``, with ``x`` along the columns and ``y`` along the rows."""

RESAMPLINGS = ("native", "drizzled", "interpolated")
"""Resamplings of an image that :func:`psf_from_file` accepts: ``native``,
the detector pixels; ``drizzled``, resampled by drizzling; ``interpolated``,
resampled by an interpolation kernel, as the coadds of SWarp and of most
ground-based surveys. :func:`image_resampling` reads ``"unknown"`` from a
header that records no resampling kernel, which does not tell which of them
applies; the route refuses it until the caller declares one."""

DRIZZLE_KERNEL_CONVENTION = "hst"
"""Name of the header convention whose resampling kernel is a drizzle kernel:
the convention of the images of the Hubble Space Telescope, which reads it
from ``D001KERN``. A resampling kernel read under any other convention, such
as ``RESAMPT1`` of SWarp, is an interpolation kernel."""

DRIZZLE_KERNEL_RESPONSES: Mapping[str, str] = MappingProxyType(
    {
        "gaussian": "drop",
        "lanczos2": "drop",
        "lanczos3": "drop",
        "tophat": "drop",
        "square": "drop_box",
        "turbo": "drop_box",
        "point": "drop_box",
    }
)
"""The pixel response that a drizzle kernel gives a model made through it,
by kernel name in lower case. The Gaussian, Lanczos and top-hat kernels place
a drop that is read at the centres of the output pixels, without an output
box; the square and turbo kernels spread the drop over the output pixel, and
the point kernel is a drop of zero size inside the output pixel, so both
include the output box."""

# --- The rules of the conversion ------------------------------------------------

SCALE_TOLERANCE = 1.0e-3
"""Largest relative difference between the pixel scale of the file and the
scale of the image divided by the oversampling: a model is made at the scale
of the image divided by an integer, and a larger difference is a scale or an
oversampling declared wrongly."""

SELF_CHECK_TOLERANCE = 1.0e-10
"""Largest difference, as a share of the peak, between the direct samples of
an effective file at the integer offsets and its conversion without a shift.
The conversion without a shift of a file of point samples is the identity, so
only rounding separates them."""

CONVERSION_PADDING = 2
"""Least factor by which a file sampled two or more times per pixel is
zero-padded for its shift in Fourier space: twice its side, and more when the
support needs it, so that no periodic copy of the file reaches the support."""

NATIVE_PADDING = 64
"""Least zero padding, in pixels per side, of a file sampled once per pixel
for its band-limited shift: the padding with which the conversion of such
files was calibrated."""

RECENTRING_TOLERANCE = 1.0e-4
"""Offset, in pixels, of the window centroid of the zero phase from the
centre of the kernel below which the re-centring has converged."""

RECENTRING_ITERATIONS = 10
"""Largest number of moves of the re-centring; a re-centring that has not
converged after them stops the stage."""

RECENTRING_LIMIT = 0.25
"""Largest distance, in pixels, of the window centroid of the PSF from the
declared centre. A larger one is a wrong declaration of the centre, such as
the centre of an array of even side declared on a sample, half a sample away
on each axis."""

GUARD_PADDING = 2
"""Factor by which a file is zero-padded before the transform of the
band-limit guard, so that its spectrum is sampled finely enough to find its
largest value beyond the guard frequency."""

GUARD_FRACTION = 0.9
"""Fraction of the Nyquist frequency of a file, ``n / 2`` cycles per image
pixel, beyond which the band-limit guard reads its spectrum."""

GUARD_ERROR_FACTOR = 1.2
"""Factor that turns the band-limit guard ``G`` into the bound ``e_F = 1.2 G``
of the error of the conversion, as a share of the peak. Calibrated on 67
synthetic files (Moffat profiles of index 2.5, Kolmogorov and Airy patterns,
optical and effective, two to five samples per pixel, with the peak on and
off the sample grid): the error of the conversion never exceeded 1.2 G."""

GUARD_LIMIT = 1.0e-5
"""Largest bound ``e_F`` of the error of the conversion of a file sampled two
or more times per pixel, as a share of the peak. A library model of a
space-telescope camera convolved with the drop of its resampling and cut at
its footprint gives ``G`` = 2.8e-5 and is refused; the same model evaluated
beyond its footprint gives 4.4e-7 and passes."""

NYQUIST_SAMPLES = 1024
"""Number of frequencies along the Nyquist boundary at which the amplitude of
a file sampled once per pixel is evaluated."""

NYQUIST_BOUND_FACTOR = 2.5
"""Factor that turns the amplitude ``Q`` of a file sampled once per pixel on
the Nyquist boundary into the term ``2.5 Q`` of the bound ``B`` of the error
of its conversion, as a share of the peak; ``B`` adds to it
:data:`NYQUIST_SPLINE_FLOOR`. An empirical term, calibrated on 36 synthetic
cases (Moffat, Gaussian, Kolmogorov, double Gaussian, elliptical, spiked and
asymmetric shapes, file peaks off the sample grid) whose ``Q`` was at least
:data:`NYQUIST_CALIBRATED_MINIMUM`: after the clipping of the negative values
the conversion erred by at most 1.67 Q."""

NYQUIST_CALIBRATED_MINIMUM = 1.55e-5
"""The smallest amplitude ``Q`` on the Nyquist boundary, as a share of the sum
of the file, of the 36 synthetic cases on which the term ``2.5 Q`` of the
bound ``B`` was calibrated: the end of that calibration, which the record of
the gate keeps. It is not where the error of the blend of the core into the
cubic-spline wings begins: that error does not fall with ``Q``, and
:data:`NYQUIST_SPLINE_FLOOR` bounds it at every ``Q``."""

NYQUIST_SPLINE_FLOOR = 6.0e-5
"""Term of the bound ``B`` of the conversion of a file sampled once per pixel
that does not fall with ``Q``, as a share of the peak. The band-limited and
the cubic-spline shifts each conserve the flux of a phase, but their blend
does not: it changes the flux by the error of the spline summed over the
wings, and the normalisation of the phase carries that change to the peak.
Over circular Gaussians of 3 to 12 px the change reaches 3.30e-5 of the peak
and the error of the spline inside the blend 2.1e-5; their sum, rounded up,
bounds every mixture of such profiles, such as Moffat profiles of any index,
Kolmogorov profiles and Gaussian cores with halos, because the conversion is
linear in the file. On the smooth profiles whose ``Q`` lies below
:data:`NYQUIST_CALIBRATED_MINIMUM` on which the conversion was measured
(circular Gaussians of 3.5 to 12 px, an elliptical Gaussian of 5.5 px and
axis ratio 0.8, Moffat profiles of index 3 to 10 and 5 to 6 px, Kolmogorov
profiles of 5 and 6 px and Gaussian cores with halos), it erred by at most
3.25e-5 of the peak, for a Gaussian of 5.4 px with its peak a quarter of a
sample off both axes."""

_NYQUIST_CALIBRATION = (
    "the bound is empirical: the conversion erred by at most 1.67 Q on 36 "
    "synthetic cases whose Q was at least 1.55e-5 of the flux, and by at most "
    "3.25e-5 of the peak on smooth profiles whose Q lies below that (circular "
    "Gaussians of 3.5 to 12 px, an elliptical Gaussian of 5.5 px and axis ratio "
    "0.8, Moffat profiles of index 3 to 10 and 5 to 6 px, Kolmogorov profiles of "
    "5 and 6 px and Gaussian cores with halos), where the blend of the core into "
    "the cubic-spline wings sets an error that does not fall with Q and that "
    "nyquist_spline_floor bounds"
)
"""The calibration of the bound of a file sampled once per pixel, in words,
as the record of its gate and the rules hold it."""

NYQUIST_LIMIT = 2.0e-3
"""Largest bound ``B`` of the error of the conversion of a file sampled once
per pixel, as a share of the peak, accepted without a declaration; beyond it
the stage stops unless ``accept_conversion_limit`` is declared, which the
record keeps as a limitation."""

NYQUIST_CENTRE_LIMIT = 0.25
"""Largest distance, in pixels along each axis, of the centre of the PSF from
the nearest sample of a file sampled once per pixel within which the bound
``B`` was calibrated. The amplitude on the Nyquist boundary falls as
``cos(pi delta)`` when the centre moves towards half a sample, while the error
of the conversion grows, so beyond it the bound does not hold."""

NEGATIVE_FLOOR = 1.0e-6
"""Smallest depth, as a share of the peak of its phase, of a negative value
that the conversion may leave: a value below ``-max(1e-6, bound)`` times the
peak, ``bound`` the error bound of the conversion, is not an error of the
conversion."""

CLIPPED_LIMIT = 1.0e-4
"""Largest share of the flux of a phase that the clipping of its negative
values may remove without the declaration ``accept_conversion_limit``."""

TOTAL_SUM_TOLERANCE = 1.0e-3
"""Largest excess over one of the sum of a file normalised to the whole
flux: the rounding of a model normalised to its own footprint."""

MISSING_LIGHT_LIMIT = 0.005
"""Largest share of the flux that a file smaller than the support may miss
with ``wings: "file"``: half a per cent, the tolerance of the wing fraction
in the checks of a PSF against the stars. With ``wings: "file"`` the stage
also warns when the light missing from the file plus the file's flux outside
the support exceeds it, and the record keeps it as a limitation."""

RATIO_INNER_RADIUS = WING_START + WING_BLEND
"""Radius, in pixels, from which the rings of the stars enter the ratio of
their profile to the file's: 8 pixels, where the blend of the core into the
wings is complete."""

FOOTPRINT_MARGIN = WING_BLEND
"""Margin, in pixels, inside the edge of the footprint of a file: the rings
of the ratio end that far inside it, and the profile of the stars is blended
in over that margin, as wide as the blend of the core into the wings."""

RATIO_MINIMUM_RINGS = 3
"""Fewest rings on which the ratio of the profile of the stars to the file's
is fitted as a line in the logarithm of the radius; with fewer rings the
ratio is a constant."""

ENCIRCLED_RADII = (8.0, 20.0, 64.0)
"""Radii, in pixels, at which the encircled energy of the zero phase is
recorded after the wings."""

NEGATIVE_RINGS_LIMIT = 1.0e-3
"""Share of the flux that setting the negative rings of the profile of the
stars to zero may add to the zero phase without a warning, in both ways: the
wings from the stars of a PSF from a file and the wings of a PSF made from
the stars."""

_FACTOR = SUBPIXEL_FACTOR
_CENTRE = (SUBPIXEL_FACTOR - 1) // 2
_PHASES = (np.arange(SUBPIXEL_FACTOR) - _CENTRE) / SUBPIXEL_FACTOR


# --- The declarations of a file ---------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class PSFFile:
    """The declarations of a PSF supplied as a FITS file.

    Every field is required except ``pixel_scale``, ``pixel_scale_source`` and
    ``pixel_scale_keyword``, of which exactly one group is given, and
    ``missing_light``, ``accept_conversion_limit`` and
    ``accept_outside_domain``. The stage never guesses what the file holds.

    Parameters
    ----------
    path : str or os.PathLike
        The FITS file; a relative path is relative to the project folder. Its
        content enters the identity; the path is information only.
    hdu : int or str
        The HDU of the file, an index or an extension name compared without
        regard to case and surrounding spaces.
    pixel_response : {"none", "box", "drop", "drop_box"}
        What the file includes besides the optics; see
        :data:`PIXEL_RESPONSES`. ``none`` makes an optical file, the others
        an effective one.
    sampling : {"point", "integral"}
        Samples of the function, or integrals over the fine pixels.
    oversampling : int
        Samples of the file per image pixel along each axis, at least 1;
        1 only for an effective file.
    normalisation : {"total", "unit"}
        See :data:`NORMALISATIONS`. A library model normalised in its own way
        is declared ``"unit"``: the STDPSF model of ACS/WFC F814W of the
        Hubble Space Telescope, four samples per pixel, sums to 16.2, and
        still to 1.013 once divided by the 16 samples of a pixel, beyond the
        ``1 + 1e-3`` that a ``"total"`` file may reach.
    centre : tuple of float or None
        ``(x, y)`` of the zero offset in the 0-based pixel coordinates of the
        file, ``x`` along the columns. None only for a file of odd sides,
        meaning its central pixel.
    rotation : {0, 90, 180, 270}
        Rotation, in degrees, that turns the file into the frame of the
        image, after ``flip``; see :data:`ROTATIONS`.
    flip : bool
        Whether the x axis of the file is reversed, before the rotation.
    provenance : Mapping
        Where the file comes from, recorded verbatim; JSON-compatible and not
        empty.
    position : tuple of float
        ``(x, y)``, the position in the image for which the model was made.
    wings : {"file", "stars"}
        See :data:`WINGS`.
    pixel_scale : float, optional
        The pixel scale of the file, arcsec per sample; with
        ``pixel_scale_source``.
    pixel_scale_source : str, optional
        Where ``pixel_scale`` comes from.
    pixel_scale_keyword : str, optional
        A keyword of the header of the HDU that holds the pixel scale of the
        file, arcsec per sample; instead of the two above.
    missing_light : float, optional
        The declared share of the flux beyond the footprint of a ``unit``
        file with ``wings: "file"``, in ``[0, 0.005]``; needed when the file
        is smaller than the support.
    accept_conversion_limit : bool, default=False
        Accept a conversion beyond its validated limits; the record keeps
        every limit that was needed.
    accept_outside_domain : bool, default=False
        Accept a PSF whose width lies outside the domain where the rendering
        was validated; the record keeps it.

    Raises
    ------
    TypeError
        If a declaration has the wrong type.
    ValueError
        If a declaration is outside its range, the scale is declared in more
        or fewer than one way, or ``missing_light`` is declared where it does
        not apply.
    """

    path: str | os.PathLike[str]
    hdu: int | str
    pixel_response: str
    sampling: str
    oversampling: int
    normalisation: str
    centre: tuple[float, float] | None
    rotation: int
    flip: bool
    provenance: Mapping[str, Any] = field(hash=False)
    position: tuple[float, float]
    wings: str
    pixel_scale: float | None = None
    pixel_scale_source: str | None = None
    pixel_scale_keyword: str | None = None
    missing_light: float | None = None
    accept_conversion_limit: bool = False
    accept_outside_domain: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.path, (str, os.PathLike)):
            raise TypeError(
                f"PSFFile.path must be a str or a path, not {type(self.path).__name__}."
            )

        if not os.fspath(self.path):
            raise ValueError("PSFFile.path must not be empty.")

        if isinstance(self.hdu, bool) or not isinstance(self.hdu, (Integral, str)):
            raise TypeError("PSFFile.hdu must be an index or an extension name.")

        if isinstance(self.hdu, Integral):
            if self.hdu < 0:
                raise ValueError(f"PSFFile.hdu must not be negative; got {self.hdu}.")

            object.__setattr__(self, "hdu", int(self.hdu))
        elif not self.hdu.strip():
            raise ValueError("PSFFile.hdu must not be an empty name.")

        _choice("PSFFile.pixel_response", self.pixel_response, PIXEL_RESPONSES)
        _choice("PSFFile.sampling", self.sampling, SAMPLINGS)
        _choice("PSFFile.normalisation", self.normalisation, NORMALISATIONS)
        _choice("PSFFile.wings", self.wings, WINGS)

        if isinstance(self.oversampling, bool) or not isinstance(
            self.oversampling, Integral
        ):
            raise TypeError("PSFFile.oversampling must be an integer.")

        if self.oversampling < 1:
            raise ValueError(
                f"PSFFile.oversampling must be at least 1; got {self.oversampling}."
            )

        object.__setattr__(self, "oversampling", int(self.oversampling))
        self._validate_scale()

        if self.centre is not None:
            object.__setattr__(self, "centre", _pair("PSFFile.centre", self.centre))

        if isinstance(self.rotation, bool) or not isinstance(self.rotation, Integral):
            raise TypeError("PSFFile.rotation must be an integer number of degrees.")

        if int(self.rotation) not in ROTATIONS:
            raise ValueError(
                f"PSFFile.rotation must be one of {ROTATIONS}; got {self.rotation}."
            )

        object.__setattr__(self, "rotation", int(self.rotation))

        for name in ("flip", "accept_conversion_limit", "accept_outside_domain"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"PSFFile.{name} must be a bool.")

        if not isinstance(self.provenance, Mapping):
            raise TypeError("PSFFile.provenance must be a mapping.")

        if not self.provenance:
            raise ValueError(
                "PSFFile.provenance must say where the file comes from; it is empty."
            )

        provenance = canonical_value(self.provenance, where="PSFFile.provenance")
        object.__setattr__(self, "provenance", MappingProxyType(provenance))
        object.__setattr__(self, "position", _pair("PSFFile.position", self.position))

        if self.missing_light is not None:
            light = _finite("PSFFile.missing_light", self.missing_light)

            if not 0.0 <= light <= MISSING_LIGHT_LIMIT:
                raise ValueError(
                    f"PSFFile.missing_light must lie in [0, {MISSING_LIGHT_LIMIT}]; "
                    f"got {light!r}."
                )

            if self.normalisation != "unit" or self.wings != "file":
                raise ValueError(
                    "PSFFile.missing_light is declared only for a file normalised "
                    'to its footprint ("unit") with wings: "file". A "total" file '
                    "measures the light it misses as one minus its sum, and the "
                    'stars give the wings with wings: "stars".'
                )

            object.__setattr__(self, "missing_light", light)

    def _validate_scale(self) -> None:
        """Check that the pixel scale of the file is declared in one way."""
        declared = self.pixel_scale is not None
        keyword = self.pixel_scale_keyword is not None

        if declared == keyword:
            raise ValueError(
                "Declare the pixel scale of the file in exactly one way: "
                "pixel_scale with pixel_scale_source, or pixel_scale_keyword."
            )

        if declared:
            object.__setattr__(
                self, "pixel_scale", _positive("PSFFile.pixel_scale", self.pixel_scale)
            )

            if not isinstance(self.pixel_scale_source, str):
                raise TypeError(
                    "PSFFile.pixel_scale_source must say, as a str, where the "
                    "declared pixel_scale comes from."
                )

            if not self.pixel_scale_source.strip():
                raise ValueError("PSFFile.pixel_scale_source must not be empty.")

            return

        if self.pixel_scale_source is not None:
            raise ValueError(
                "PSFFile.pixel_scale_source goes with pixel_scale, not with "
                "pixel_scale_keyword."
            )

        if not isinstance(self.pixel_scale_keyword, str):
            raise TypeError("PSFFile.pixel_scale_keyword must be a str.")

        if not self.pixel_scale_keyword.strip():
            raise ValueError("PSFFile.pixel_scale_keyword must not be empty.")

    def as_record(self) -> dict[str, Any]:
        """Return the declarations as declared, JSON-compatible.

        Returns
        -------
        dict
            Every field, the path as text (information only) and the
            provenance as a plain mapping.
        """
        return {"path": os.fspath(self.path), **self._values()}

    def _values(self) -> dict[str, Any]:
        """Return every declaration except the path."""
        return {
            "hdu": self.hdu,
            "pixel_response": self.pixel_response,
            "sampling": self.sampling,
            "oversampling": self.oversampling,
            "normalisation": self.normalisation,
            "centre": None if self.centre is None else list(self.centre),
            "rotation": self.rotation,
            "flip": self.flip,
            "provenance": dict(self.provenance),
            "position": list(self.position),
            "wings": self.wings,
            "pixel_scale": self.pixel_scale,
            "pixel_scale_source": self.pixel_scale_source,
            "pixel_scale_keyword": self.pixel_scale_keyword,
            "missing_light": self.missing_light,
            "accept_conversion_limit": self.accept_conversion_limit,
            "accept_outside_domain": self.accept_outside_domain,
        }


# --- The resampling of the image ------------------------------------------------------


def image_resampling(opened: OpenedObservation) -> tuple[str, str | None]:
    """Return the resampling of an image and its kernel, from its opening.

    Parameters
    ----------
    opened : OpenedObservation
        The product of the opening.

    Returns
    -------
    tuple
        ``("drizzled", kernel)`` when the header gives a resampling kernel
        under the convention of :data:`DRIZZLE_KERNEL_CONVENTION`, the drizzle
        kernel ``D001KERN``; ``("interpolated", kernel)`` when another
        convention gives it, such as the interpolation kernel ``RESAMPT1`` of
        SWarp; ``("unknown", None)`` when no convention of the reading gives
        one, as for a level-3 mosaic of the James Webb Space Telescope or the
        coadds of the Legacy Surveys, DES or HSC. Such a header does not tell
        whether the image was resampled: :func:`psf_from_file` refuses
        ``"unknown"`` until the caller declares ``"native"``, ``"drizzled"``
        or ``"interpolated"``, the last for a coadd resampled by
        interpolation whose header records no kernel.

    Raises
    ------
    TypeError
        If ``opened`` is not an OpenedObservation.
    """
    if not isinstance(opened, OpenedObservation):
        raise TypeError(
            "image_resampling takes the OpenedObservation of the opening, not "
            f"{type(opened).__name__}."
        )

    kernel = opened.reading.value("resampling_kernel")

    if kernel is None:
        return "unknown", None

    if opened.reading["resampling_kernel"].convention == DRIZZLE_KERNEL_CONVENTION:
        return "drizzled", str(kernel)

    return "interpolated", str(kernel)


# --- The rules ----------------------------------------------------------------------


def wings_rule() -> dict[str, Any]:
    """Return the rules of the wings of a PSF, as identities hold them.

    The blend of the core into the wings and the rescaling of a file to the
    profile of the stars (:func:`wings_from_stars`). Both routes enter these
    rules in the identity of their product: the route from a file inside
    :func:`rule`, the route from the stars beside its own rules, so that a
    change of a constant of the wings changes the identities of both.

    Returns
    -------
    dict
        JSON-serializable: ``wing_start`` and ``wing_blend``, the blend of the
        core into the wings, in pixels; ``ratio_inner_radius``,
        ``footprint_margin`` and ``ratio_minimum_rings``, the rings of the
        ratio of the stars to a file and the blend at the edge of its
        footprint; ``encircled_radii``, the radii at which the encircled
        energy is recorded; ``negative_rings_limit``, the share of the flux
        that setting the negative rings of the profile of the stars to zero
        may add without a warning; and ``wings``, the rule in words.
    """
    return {
        "wing_start": WING_START,
        "wing_blend": WING_BLEND,
        "ratio_inner_radius": RATIO_INNER_RADIUS,
        "footprint_margin": FOOTPRINT_MARGIN,
        "ratio_minimum_rings": RATIO_MINIMUM_RINGS,
        "encircled_radii": list(ENCIRCLED_RADII),
        "negative_rings_limit": NEGATIVE_RINGS_LIMIT,
        "wings": (
            "ratio rings: the rings of the stars between ratio_inner_radius and "
            "r_in - footprint_margin inside the support; ratio = stars / file, "
            "each the ring mean over the flux in the window of the stars; "
            "ratio(r) = c0 + c1 ln(r / r_ref) by weighted least squares, a "
            "constant with fewer than ratio_minimum_rings rings; kernel = (1 - "
            "b1) K + b1 ((1 - b2) ratio(d) K + b2 W(d)), b1 = clip((d - "
            "wing_start) / wing_blend, 0, 1), b2 = clip((d - (r_in - "
            "footprint_margin)) / footprint_margin, 0, 1) or 0 when r_in reaches "
            "the half-side of the support, W the profile of the stars "
            "interpolated linearly in radius, zero where negative and beyond its "
            "last ring, times the window flux of the kernel; each phase "
            "normalised to unit sum; the flux that setting the negative rings of "
            "W to zero adds to the zero phase, as a share of its sum before the "
            "normalisation, recorded, with a warning above negative_rings_limit"
        ),
    }


def _negative_rings_warning(added: float) -> str:
    """Return the warning of the flux that zeroing the negative rings adds.

    Both ways give it above :data:`NEGATIVE_RINGS_LIMIT`. The profile of the
    stars is their light less the sky of their far rings, so a ring falls
    below zero when the sky subtracted there exceeds the light of the star.
    """
    return (
        "Setting the negative rings of the profile of the stars to zero adds "
        f"{added:.2e} of the flux of the zero phase, above {NEGATIVE_RINGS_LIMIT:g}: "
        "the sky of the stars may be overestimated, or their wings are lost in "
        "the noise."
    )


def rule() -> dict[str, Any]:
    """Return the rules of the route from a file, as its identity holds them.

    Returns
    -------
    dict
        JSON-serializable: the constants of the module, the constants of the
        empirical PSF builder that the route uses (the blend of the core into
        the wings and the window centroid), the number of phases, the words
        of the rules, the calibration of the error bound of a file sampled
        once per pixel, ``nyquist_calibration``, and the rules of the wings,
        :func:`wings_rule`, entry by entry. The rules of the checks common to
        both routes are :func:`~baymorph.preparation.psf.product.checks_rule`.
    """
    return {
        "subpixel_factor": SUBPIXEL_FACTOR,
        "scale_tolerance": SCALE_TOLERANCE,
        "self_check_tolerance": SELF_CHECK_TOLERANCE,
        "conversion_padding": CONVERSION_PADDING,
        "native_padding": NATIVE_PADDING,
        "recentring_tolerance": RECENTRING_TOLERANCE,
        "recentring_iterations": RECENTRING_ITERATIONS,
        "recentring_limit": RECENTRING_LIMIT,
        "window_sigma": WINDOW_SIGMA,
        "window_centroid_tolerance": CENTROID_TOLERANCE,
        "guard_padding": GUARD_PADDING,
        "guard_fraction": GUARD_FRACTION,
        "guard_error_factor": GUARD_ERROR_FACTOR,
        "guard_limit": GUARD_LIMIT,
        "nyquist_samples": NYQUIST_SAMPLES,
        "nyquist_bound_factor": NYQUIST_BOUND_FACTOR,
        "nyquist_calibrated_minimum": NYQUIST_CALIBRATED_MINIMUM,
        "nyquist_spline_floor": NYQUIST_SPLINE_FLOOR,
        "nyquist_limit": NYQUIST_LIMIT,
        "nyquist_centre_limit": NYQUIST_CENTRE_LIMIT,
        "negative_floor": NEGATIVE_FLOOR,
        "clipped_limit": CLIPPED_LIMIT,
        "total_sum_tolerance": TOTAL_SUM_TOLERANCE,
        "missing_light_limit": MISSING_LIGHT_LIMIT,
        "drizzle_kernel_convention": DRIZZLE_KERNEL_CONVENTION,
        "drizzle_kernel_responses": dict(DRIZZLE_KERNEL_RESPONSES),
        "conversion": (
            "a file sampled n >= 2 times per pixel: the discrete Fourier "
            "transform of the file zero-padded to an odd period of at least "
            "conversion_padding times its side and room for the support, times "
            "sinc(nu_x) sinc(nu_y) for an optical file, divided by "
            "sinc(nu_x / n) sinc(nu_y / n) for a file of integrals, times the "
            "phase ramp of the shift s = p + delta, inverse transform, sampled at "
            "the integer offsets of the support; nu in cycles per image pixel"
        ),
        "native_conversion": (
            "a file sampled once per pixel: the band-limited shift of the file "
            "zero-padded by at least native_padding pixels per side, blended into "
            "the cubic-spline shift of the same file (spline_filter of order 3, "
            "mode constant; map_coordinates of order 3, mode constant, value 0, "
            "no prefilter) with the weight clip((d - wing_start) / wing_blend, 0, "
            "1), d = |k + p| the distance of the sampled point from the centre of "
            "the PSF"
        ),
        "recentring": (
            "delta starts at the part of the declared centre below one sample; "
            "delta moves by the offset of the window centroid of the zero phase "
            "from the centre of the kernel until that offset is below "
            "recentring_tolerance; refused when delta moves by more than "
            "recentring_limit from its start"
        ),
        "band_limit_guard": (
            "G = the largest |DFT| of the file over max(|nu_x|, |nu_y|) >= "
            "guard_fraction n / 2 divided by DFT(0), the file zero-padded by "
            "guard_padding, the spectrum of a file of integrals divided by "
            "sinc(nu_x / n) sinc(nu_y / n) first; e_F = guard_error_factor G; "
            "refused above guard_limit"
        ),
        "nyquist_gate": (
            "Q = the largest |DTFT| of the file over the Nyquist boundary, "
            "|nu_x| = 1/2 or |nu_y| = 1/2, at nyquist_samples frequencies, "
            "divided by its sum; B = nyquist_bound_factor Q + "
            "nyquist_spline_floor; above nyquist_limit, or with the centre of the "
            "PSF more than nyquist_centre_limit from a sample of the file on "
            "either axis, the stage stops unless accept_conversion_limit is "
            "declared"
        ),
        "nyquist_calibration": _NYQUIST_CALIBRATION,
        "negatives": (
            "refused below -max(negative_floor, bound) times the peak of the "
            "phase, bound = B at one sample per pixel, so that the threshold is "
            "then at least nyquist_spline_floor, and e_F at two or more; "
            "otherwise set to zero and each phase normalised to unit sum; a "
            "clipped share of the flux above clipped_limit needs "
            "accept_conversion_limit"
        ),
        "support": (
            "r_in = the distance from the declared centre to the nearest edge of "
            "the footprint of the file, in image pixels; a file with r_in below "
            "the half-side of the support needs wings: stars, or wings: file with "
            "a missing light of at most missing_light_limit, measured for a total "
            "file and declared for a unit file; with wings: file, a warning and a "
            "limitation when the missing light, zero for a unit file without a "
            "declared one, plus the file's flux outside the support exceeds "
            "missing_light_limit"
        ),
        **wings_rule(),
    }


# --- The route -----------------------------------------------------------------------


def psf_from_file(
    declarations: PSFFile,
    *,
    project_root: str | os.PathLike[str],
    image_pixel_scale: float,
    resampling: str,
    resampling_kernel: str | None = None,
    target_position: Sequence[float] | None = None,
    star_profile: StarProfile | None = None,
    support: int = DEFAULT_SUPPORT,
) -> ImagePSF:
    """Make the PSF of an image from a model of its PSF in a FITS file.

    The steps, in this order, are those of the module docstring: the file is
    read and checked, its scale and its pixel response are compared with the
    image, it is oriented and converted exactly to every sub-pixel phase on
    the support, re-centred on the window centroid of its zero phase, gated
    by its spectrum, its negative values are refused or set to zero, its
    footprint and missing light are checked, and its wings are optionally
    taken from the stars. The product ends in the checks common to both
    routes (:func:`~baymorph.preparation.psf.product.assemble_psf`).

    Parameters
    ----------
    declarations : PSFFile
        What the file holds.
    project_root : str or os.PathLike
        The folder of the project, against which a relative path of the file
        is resolved and its location recorded.
    image_pixel_scale : float
        The pixel scale of the image, arcsec per pixel.
    resampling : {"native", "drizzled", "interpolated"}
        The resampling of the image, as :func:`image_resampling` reads it
        from a header that records a resampling kernel, or as the caller
        declares it. ``"unknown"``, the reading of a header that records
        none, is refused: such a header does not tell whether the image was
        resampled.
    resampling_kernel : str, optional
        The kernel of the resampling. A drizzle kernel is checked against the
        declared pixel response; an interpolation kernel is recorded. Refused
        for a native image.
    target_position : tuple of float, optional
        ``(x, y)`` of the target in the image; its distance from the position
        of the model is recorded.
    star_profile : StarProfile, optional
        The azimuthal profile of the stars of the image; required with
        ``wings: "stars"`` and refused otherwise.
    support : int, default=DEFAULT_SUPPORT
        Side, in pixels, of the kernel and of every phase; odd, at least 3.

    Returns
    -------
    ImagePSF
        The native kernel, the cube of the 11 x 11 phases, the identity and
        the record: the declarations, the file, the header keywords read,
        the checks of the scale and of the resampling, the orientation and
        the centre, the re-centring, the conversion and its gate, the
        self-check, the negative values, the support and the missing light,
        the wings, the distance to the target, and, as limitations, every
        declaration that was needed and the light beyond the support above
        :data:`MISSING_LIGHT_LIMIT`. With ``wings: "stars"``, a warning when
        setting the negative rings of the profile of the stars to zero adds
        more than :data:`NEGATIVE_RINGS_LIMIT` of the flux of the zero phase.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If an argument is outside its range or contradicts another.
    FileNotFoundError
        If the file or the project folder does not exist.
    PSFStageError
        If the file, its conversion or the product fails a rule of the stage.
    """
    checked = _arguments(
        declarations,
        project_root=project_root,
        image_pixel_scale=image_pixel_scale,
        resampling=resampling,
        resampling_kernel=resampling_kernel,
        target_position=target_position,
        star_profile=star_profile,
        support=support,
    )
    root, location, scale, target, half = checked
    n = declarations.oversampling
    warnings: list[str] = []
    limitations: list[dict[str, Any]] = []
    # The limitations are the same list as in the record, so that every stop
    # carries those accepted before it.
    record: dict[str, Any] = {
        "stage": PSF_STAGE,
        "version": PSF_VERSION,
        "declarations": declarations.as_record(),
        "limitations": limitations,
    }

    def needed(reason: str, warning: str, **numbers: Any) -> None:
        """Record that a declaration of a limit was needed, with a warning."""
        limitations.append(
            {"declaration": "accept_conversion_limit", "reason": reason, **numbers}
        )
        warnings.append(warning)

    # 1. The file.
    identity_of_file = file_identity(location, project_root=root)
    record["file"] = identity_of_file.as_record()
    values, header = _read_file(location, declarations, record)

    # 2. The pixel scale.
    record["pixel_scale"] = _check_scale(declarations, header, scale, record)

    # 3. The kind of the file and the resampling of the image.
    record["resampling"] = _check_kind(
        declarations, resampling, resampling_kernel, record
    )
    optical = declarations.pixel_response == "none"
    integral = declarations.sampling == "integral"

    # 4. The orientation and the centre.
    oriented, centre = _orient(values, declarations)
    rows, columns = oriented.shape
    whole = (math.floor(centre[0] + 0.5), math.floor(centre[1] + 0.5))
    below = ((centre[0] - whole[0]) / n, (centre[1] - whole[1]) / n)
    record["orientation"] = {
        "flip": declarations.flip,
        "rotation": declarations.rotation,
        "shape": [rows, columns],
        "centre": list(centre),
        "centre_declared": declarations.centre is not None,
        "integer_centre": list(whole),
        "sub_sample": [centre[0] - whole[0], centre[1] - whole[1]],
        "frame": "0-based pixels of the file turned into the frame of the image",
    }

    if not (0 <= whole[0] < columns and 0 <= whole[1] < rows):
        raise PSFStageError(
            f"The declared centre of the file, ({centre[0]:.3f}, {centre[1]:.3f}) "
            f"in the frame of the image, lies outside the file of {columns} x "
            f"{rows} samples. Declare the centre of the PSF in the 0-based pixel "
            "coordinates of the file, x along the columns.",
            record=record,
        )

    # 5. The conversion, and its self-check without a shift.
    converter = _Converter(
        oriented,
        whole,
        oversampling=n,
        optical=optical,
        integral=integral,
        support=2 * half + 1,
    )
    record["conversion"] = converter.record()
    record["self_check"] = None

    if n >= 2 and not optical and not integral:
        record["self_check"] = _self_check(converter, record)

    # 6. The re-centring.
    delta, recentring = _recentre(converter, below, record)
    record["recentring"] = recentring

    # 7. The gate of the conversion.
    if n >= 2:
        gate = _band_limit_guard(oriented, n, integral=integral, record=record)
        bound = gate["error_bound"]
    else:
        gate = _nyquist_gate(oriented)
        bound = gate["bound"]
        record["gate"] = gate

        if bound > NYQUIST_LIMIT:
            if not declarations.accept_conversion_limit:
                raise PSFStageError(
                    f"The file, sampled once per pixel, has an amplitude Q = "
                    f"{gate['amplitude']:.3e} of its sum on the Nyquist boundary, "
                    f"so its conversion may err by up to B = {bound:.3e} of the "
                    f"peak, above the {NYQUIST_LIMIT:g} accepted without a "
                    "declaration. Supply a model sampled two or more times per "
                    "pixel, or declare accept_conversion_limit to accept the "
                    "bound, which the record keeps as a limitation.",
                    record=record,
                )

            needed(
                "error bound of a file sampled once per pixel",
                f"The conversion of the file, sampled once per pixel, may err by up "
                f"to {bound:.2e} of the peak, above the {NYQUIST_LIMIT:g} accepted "
                "without a declaration; accept_conversion_limit was declared.",
                bound=bound,
                limit=NYQUIST_LIMIT,
            )

        folded = [_folded(value) for value in delta]
        gate["centre_from_sample"] = folded

        if max(abs(value) for value in folded) > NYQUIST_CENTRE_LIMIT:
            if not declarations.accept_conversion_limit:
                raise PSFStageError(
                    "The centre of the PSF lies ("
                    f"{folded[0]:+.3f}, {folded[1]:+.3f}) px from the nearest "
                    "sample of the file, sampled once per pixel: more than "
                    f"{NYQUIST_CENTRE_LIMIT:g} px along an axis, where the error "
                    "bound of the conversion was not calibrated. Supply a model "
                    "centred within a quarter of a sample, or sampled two or more "
                    "times per pixel, or declare accept_conversion_limit, which "
                    "the record keeps as a limitation.",
                    record=record,
                )

            needed(
                "centre of the PSF beyond the calibrated offset from a sample",
                "The centre of the PSF lies more than "
                f"{NYQUIST_CENTRE_LIMIT:g} px from a sample of the file along an "
                "axis, where the error bound of the conversion of a file sampled "
                "once per pixel does not hold; accept_conversion_limit was "
                "declared.",
                centre_from_sample=folded,
                limit=NYQUIST_CENTRE_LIMIT,
                note="the bound B does not hold there",
            )

    # 5 (continued). Every phase, at the shifts s = p + delta.
    cube = converter.kernels(_PHASES, _PHASES, delta)

    # 8. The negative values.
    cube, negatives = _negatives(cube, bound, record)
    record["negatives"] = negatives

    if negatives["largest_clipped_share"] > CLIPPED_LIMIT:
        if not declarations.accept_conversion_limit:
            raise PSFStageError(
                "Setting the negative values of the conversion to zero removes up "
                f"to {negatives['largest_clipped_share']:.3e} of the flux of a "
                f"phase, more than the {CLIPPED_LIMIT:g} accepted without a "
                "declaration. Supply a model sampled more finely, or declare "
                "accept_conversion_limit, which the record keeps as a limitation.",
                record=record,
            )

        needed(
            "share of the flux removed with the negative values",
            "Setting the negative values of the conversion to zero removed up to "
            f"{negatives['largest_clipped_share']:.2e} of the flux of a phase, "
            f"more than {CLIPPED_LIMIT:g}; accept_conversion_limit was declared.",
            largest_clipped_share=negatives["largest_clipped_share"],
            limit=CLIPPED_LIMIT,
        )

    # 9. The support and the missing light.
    footprint = _footprint_radius(centre, (rows, columns), n)
    record["support"] = {
        "side": 2 * half + 1,
        "half_side": half,
        "footprint_radius": footprint,
        "file_flux_outside_support": _flux_outside(
            oriented, whole, delta, n=n, half=half
        ),
        "rule": (
            "the file's samples farther than half a pixel beyond the support "
            "from the centre of the PSF, as a share of its sum"
        ),
    }
    record["missing_light"] = _missing_light(
        declarations, oriented, footprint, half, record, warnings, limitations
    )

    if declarations.wings == "file":
        _light_beyond_support(record, warnings, limitations)

    # 10. The wings.
    if declarations.wings == "stars":
        try:
            cube, record["wings"] = wings_from_stars(
                cube, star_profile, footprint_radius=footprint
            )
        except PSFStageError as error:
            raise PSFStageError(
                str(error), record={**record, "wings": dict(error.record)}
            ) from error

        if record["wings"]["negative_rings_flux"] > NEGATIVE_RINGS_LIMIT:
            warnings.append(
                _negative_rings_warning(record["wings"]["negative_rings_flux"])
            )
    else:
        record["wings"] = {"mode": "file"}

    # 11. The identity.
    settings = {
        "route": "file",
        "declarations": {
            **declarations._values(),
            "hdu": record["hdu"]["index"],
        },
        "support": 2 * half + 1,
        "image_pixel_scale": scale,
        "resampling": resampling,
        "resampling_kernel": resampling_kernel,
        "target_position": None if target is None else list(target),
        "star_profile": profile_settings(star_profile),
        "rule": rule(),
        "checks": checks_rule(),
    }
    identity = stage_identity(
        stage=PSF_STAGE,
        version=PSF_VERSION,
        settings=settings,
        inputs={"file": identity_of_file},
    )

    # 12. The end: the checks common to both routes.
    record["position"] = {
        "model": list(declarations.position),
        "target": None if target is None else list(target),
        "distance": (
            None
            if target is None
            else math.hypot(
                declarations.position[0] - target[0],
                declarations.position[1] - target[1],
            )
        ),
        "unit": "image pixels",
    }
    record["settings"] = settings
    record["identity"] = identity

    return assemble_psf(
        cube[_CENTRE, _CENTRE],
        cube,
        route="file",
        identity=identity,
        record=record,
        warnings=tuple(warnings),
        accept_outside_domain=declarations.accept_outside_domain,
    )


def _arguments(
    declarations: Any,
    *,
    project_root: Any,
    image_pixel_scale: Any,
    resampling: Any,
    resampling_kernel: Any,
    target_position: Any,
    star_profile: Any,
    support: Any,
) -> tuple[Path, Path, float, tuple[float, float] | None, int]:
    """Check the arguments of :func:`psf_from_file`.

    Returns the project folder, the location of the file, the pixel scale of
    the image, the target position or None, and the half-side of the support.
    """
    if not isinstance(declarations, PSFFile):
        raise TypeError(
            f"psf_from_file takes a PSFFile, not {type(declarations).__name__}."
        )

    if not isinstance(project_root, (str, os.PathLike)):
        raise TypeError("project_root must be a str or a path.")

    root = Path(project_root).expanduser().resolve()

    if not root.is_dir():
        raise FileNotFoundError(f"Project folder not found: {root}")

    location = Path(declarations.path).expanduser()

    if not location.is_absolute():
        location = root / location

    scale = _positive("image_pixel_scale", image_pixel_scale)

    if isinstance(resampling, str) and resampling == "unknown":
        raise ValueError(
            "resampling is 'unknown': the header of the image does not tell "
            "whether the image was resampled. Declare resampling 'native', "
            "'drizzled' or 'interpolated'; the stage assumes none, since a model "
            "without the drop of a resampling would otherwise be accepted on a "
            "drizzled image."
        )

    if not isinstance(resampling, str) or resampling not in RESAMPLINGS:
        raise ValueError(
            f"resampling must be one of {RESAMPLINGS}; got {resampling!r}."
        )

    if resampling_kernel is not None:
        if not isinstance(resampling_kernel, str):
            raise TypeError("resampling_kernel must be a str or None.")

        if not resampling_kernel.strip():
            raise ValueError("resampling_kernel must not be empty.")

        if resampling == "native":
            raise ValueError(
                f"A resampling kernel, {resampling_kernel!r}, is given for a native "
                "image: an image with a resampling kernel was resampled. Declare "
                "its resampling, or give no kernel."
            )

    target = (
        None
        if target_position is None
        else _pair("target_position", target_position)
    )

    if star_profile is not None and not isinstance(star_profile, StarProfile):
        raise TypeError(
            f"star_profile must be a StarProfile, not {type(star_profile).__name__}."
        )

    if declarations.wings == "stars" and star_profile is None:
        raise ValueError(
            'wings: "stars" takes the wings from the profile of the stars of the '
            "image: give star_profile."
        )

    if declarations.wings == "file" and star_profile is not None:
        raise ValueError(
            'A star_profile is given with wings: "file", which does not use it. '
            'Declare wings: "stars", or give no profile.'
        )

    if isinstance(support, bool) or not isinstance(support, Integral):
        raise TypeError("support must be an integer.")

    if support < 3 or support % 2 != 1:
        raise ValueError(
            f"support must be an odd integer of at least 3; got {support}."
        )

    return root, location, scale, target, int(support) // 2


# --- Steps 1 to 4: the file, its scale, its kind and its frame ----------------------


def _read_file(
    location: Path, declarations: PSFFile, record: dict[str, Any]
) -> tuple[FloatArray, Any]:
    """Read the HDU of the file and refuse values the stage cannot use."""
    try:
        chosen = image_hdu(location, declarations.hdu)
    except ValueError as error:
        raise PSFStageError(
            f"The PSF file has no usable two-dimensional image in HDU "
            f"{declarations.hdu!r}: {error} Declare the HDU that holds the model.",
            record=record,
        ) from error

    header = chosen.header
    shape = (int(header["NAXIS2"]), int(header["NAXIS1"]))
    record["hdu"] = {
        "declared": declarations.hdu,
        "index": chosen.index,
        "name": chosen.name,
        "shape": list(shape),
    }

    try:
        values, _ = read_hdu_pixels(location, chosen.index, shape, None)
    except ValueError as error:
        raise PSFStageError(str(error), record=record) from error

    finite = np.isfinite(values)
    peak = float(np.max(values, initial=0.0, where=finite))
    record["values"] = {
        "non_finite": int(values.size - np.count_nonzero(finite)),
        "negative": int(np.count_nonzero(values[finite] < 0.0)),
        "peak": peak,
    }

    if not finite.all():
        raise PSFStageError(
            f"The PSF file holds {record['values']['non_finite']} values that are "
            "not finite. BayMorph does not repair a PSF: replace them upstream and "
            "declare it in the provenance.",
            record=record,
        )

    if record["values"]["negative"]:
        lowest = float(values.min())
        record["values"]["lowest"] = lowest
        relative = f" ({lowest / peak:.3e} of the peak)" if peak > 0.0 else ""
        raise PSFStageError(
            f"The PSF file holds {record['values']['negative']} negative values, the "
            f"lowest {lowest:.3e}{relative}. BayMorph does not repair a PSF: clip "
            "them upstream and declare it in the provenance.",
            record=record,
        )

    total = float(values.sum())
    record["values"]["sum"] = total

    if not total > 0.0:
        raise PSFStageError(
            "The PSF file holds no light: its sum is not positive.", record=record
        )

    if declarations.centre is None and (shape[0] % 2 == 0 or shape[1] % 2 == 0):
        raise PSFStageError(
            f"The PSF file has an even side ({shape[1]} x {shape[0]} samples) and no "
            "declared centre: an even side has no central sample. Declare the "
            "centre of the PSF, for example the half-sample centre of the array.",
            record=record,
        )

    return values, header


def _check_scale(
    declarations: PSFFile, header: Any, image_scale: float, record: dict[str, Any]
) -> dict[str, Any]:
    """Return the check of the pixel scale of the file against the image."""
    n = declarations.oversampling
    record["header_keywords"] = {}

    if declarations.pixel_scale_keyword is not None:
        keyword = declarations.pixel_scale_keyword.strip()

        if keyword not in header:
            raise PSFStageError(
                f"The header of the PSF file has no keyword {keyword!r}, declared to "
                "hold its pixel scale. Declare the keyword that holds it, or "
                "pixel_scale with its source.",
                record=record,
            )

        raw = header[keyword]

        if (
            isinstance(raw, bool)
            or not isinstance(raw, Real)
            or not math.isfinite(raw)
            or raw <= 0.0
        ):
            raise PSFStageError(
                f"The keyword {keyword!r} of the PSF file holds {raw!r}, not a "
                "positive pixel scale.",
                record=record,
            )

        file_scale = float(raw)
        source = f"header keyword {keyword}"
        record["header_keywords"][keyword] = file_scale
    else:
        file_scale = float(declarations.pixel_scale)
        source = declarations.pixel_scale_source

    expected = image_scale / n
    difference = file_scale / expected - 1.0
    check = {
        "file": file_scale,
        "source": source,
        "image": image_scale,
        "oversampling": n,
        "expected": expected,
        "relative_difference": difference,
        "tolerance": SCALE_TOLERANCE,
        "unit": "arcsec per sample of the file; arcsec per pixel of the image",
    }

    if abs(difference) > SCALE_TOLERANCE:
        record["pixel_scale"] = check
        raise PSFStageError(
            f"The pixel scale of the PSF file, {file_scale:.6g} arcsec ({source}), "
            f"differs by {100.0 * difference:+.3g} % from the {expected:.6g} arcsec "
            f"of the image's {image_scale:.6g} arcsec divided by the oversampling "
            f"{n}, more than {100.0 * SCALE_TOLERANCE:g} %. Make the model at the "
            "image's scale divided by an integer, and declare that integer.",
            record=record,
        )

    return check


def _check_kind(
    declarations: PSFFile,
    resampling: str,
    kernel: str | None,
    record: dict[str, Any],
) -> dict[str, Any]:
    """Return the check of the kind of the file against the image."""
    response = declarations.pixel_response
    n = declarations.oversampling
    kind = "optical" if response == "none" else "effective"
    check: dict[str, Any] = {
        "image": resampling,
        "kernel": kernel,
        "kind": kind,
        "pixel_response": response,
        "sampling": declarations.sampling,
        "oversampling": n,
        "kernel_response": None,
        "note": None,
    }
    record["resampling"] = check
    remedy = (
        "Make the model through the image's resampling and declare its pixel "
        "response."
    )

    if kind == "optical" and n == 1:
        raise PSFStageError(
            "An optical PSF sampled once per pixel cannot be converted: its "
            "samples miss what the pixel smooths. Supply a model sampled two or "
            "more times per pixel, or the effective PSF of the image.",
            record=record,
        )

    if kind == "effective" and n == 1 and declarations.sampling == "integral":
        raise PSFStageError(
            "Each pixel of an effective PSF sampled once per pixel is already an "
            'integral over the pixel: declare sampling: "point".',
            record=record,
        )

    if resampling == "native" and response in ("drop", "drop_box"):
        raise PSFStageError(
            f'The pixel response "{response}" is the drop of a resampling, and the '
            "image is native. Declare the response of the native pixel, "
            '"box", or "none" for an optical model.',
            record=record,
        )

    if resampling == "drizzled" and response in ("none", "box"):
        raise PSFStageError(
            f'The image is drizzled, and the pixel response "{response}" holds no '
            f"drop of its resampling. {remedy}",
            record=record,
        )

    if resampling == "interpolated":
        if response == "none":
            raise PSFStageError(
                "The image is resampled by interpolation, and the optical model holds "
                f"neither the pixel nor the interpolation. {remedy}",
                record=record,
            )

        if response == "box":
            check["note"] = (
                "a box on an image resampled by interpolation: the model holds the "
                "detector pixel; the smoothing of the interpolation, if any, must "
                "already be in the model"
            )

        if kernel is not None:
            check["kernel_response"] = "not checked: an interpolation kernel"

    if resampling == "drizzled" and kernel is not None:
        expected = DRIZZLE_KERNEL_RESPONSES.get(kernel.strip().lower())

        if expected is None:
            check["kernel_response"] = "unknown"
        elif expected != response:
            check["kernel_response"] = expected
            raise PSFStageError(
                f'The image was drizzled with the kernel "{kernel}", which gives a '
                f'model the pixel response "{expected}", and the file declares '
                f'"{response}". {remedy}',
                record=record,
            )
        else:
            check["kernel_response"] = expected

    return check


def _orient(
    values: FloatArray, declarations: PSFFile
) -> tuple[FloatArray, tuple[float, float]]:
    """Return the file and its centre turned into the frame of the image.

    ``flip`` reverses the x axis first; each quarter turn then takes a feature
    at the offset ``(+1, 0)`` to ``(0, +1)`` and a point ``(x, y)`` of an array
    of ``R`` rows to ``(R - 1 - y, x)``.
    """
    rows, columns = values.shape

    if declarations.centre is None:
        x, y = (columns - 1) / 2.0, (rows - 1) / 2.0
    else:
        x, y = declarations.centre

    if declarations.flip:
        values = values[:, ::-1]
        x = columns - 1 - x

    for _ in range(declarations.rotation // 90):
        rows = values.shape[0]
        values = np.rot90(values, k=-1)
        x, y = rows - 1 - y, x

    return np.ascontiguousarray(values, dtype=np.float64), (float(x), float(y))


# --- Steps 5 and 6: the conversion and the re-centring --------------------------------


def _blend_distance(support: int, phase: Sequence[float]) -> FloatArray:
    """Return the distance of every sampled point from the centre of the PSF.

    Pixel ``[b, a]`` of the kernel at the phase ``p`` samples the PSF at the
    offset ``k + p`` from its centre, ``k = (a - h, b - h)``, so its distance
    is ``|k + p|``: the convention of the blend of the empirical PSF builder.
    """
    half = support // 2
    offsets = np.arange(-half, half + 1, dtype=float)

    return np.hypot(offsets[None, :] + phase[0], offsets[:, None] + phase[1])


def _wing_weight(distance: FloatArray) -> FloatArray:
    """Return the weight of the wings in the blend of a file sampled once."""
    return np.clip((distance - WING_START) / WING_BLEND, 0.0, 1.0)


def _period(length: int, oversampling: int, half: int) -> int:
    """Return the odd period of the zero-padded file along one axis.

    The period holds the file and the support with room to spare, so that no
    periodic copy of the file reaches a sampled point; an odd period has no
    unpaired Nyquist frequency, so the shift of a real file is real.
    """
    if oversampling == 1:
        period = length + 2 * max(NATIVE_PADDING, half)
    else:
        period = max(
            CONVERSION_PADDING * length, length + 2 * oversampling * (half + 2)
        )

    return period + 1 - period % 2


class _Converter:
    """The exact conversion of one oriented file to kernels at given phases."""

    def __init__(
        self,
        values: FloatArray,
        centre: tuple[int, int],
        *,
        oversampling: int,
        optical: bool,
        integral: bool,
        support: int,
    ) -> None:
        self.values = values
        self.centre = centre
        self.oversampling = oversampling
        self.optical = optical
        self.integral = integral
        self.support = support
        self.half = support // 2
        rows, columns = values.shape
        self.periods = (
            _period(columns, oversampling, self.half),
            _period(rows, oversampling, self.half),
        )
        self.coefficients = None

        if oversampling == 1:
            self.coefficients = spline_filter(values, order=3, mode="constant")

    def record(self) -> dict[str, Any]:
        """Return the record of the method of the conversion."""
        n = self.oversampling

        if n == 1:
            method = (
                "band-limited shift of the file sampled once per pixel, blended "
                "into its cubic-spline shift beyond the wing start"
            )
            transfer = "1"
        else:
            method = "Fourier shift of the file sampled n >= 2 times per pixel"
            transfer = " ".join(
                part
                for part in (
                    "sinc(nu_x) sinc(nu_y)" if self.optical else "1",
                    "/ [sinc(nu_x / n) sinc(nu_y / n)]" if self.integral else "",
                )
                if part
            )

        return {
            "method": method,
            "transfer": transfer,
            "oversampling": n,
            "periods": list(self.periods),
            "shift": "s = p + delta, p the phase and delta the re-centring",
            "blend": (
                None
                if n > 1
                else {
                    "start": WING_START,
                    "width": WING_BLEND,
                    "distance": "|k + p|, from the centre of the PSF",
                }
            ),
        }

    def _transfer(self, nu: FloatArray) -> FloatArray:
        """Return the transfer factor of the conversion, per axis."""
        factor = np.ones_like(nu)

        if self.optical:
            factor = factor * np.sinc(nu)

        if self.integral:
            factor = factor / np.sinc(nu / self.oversampling)

        return factor

    def _operators(self, axis: int, shifts: FloatArray) -> FloatArray:
        """Return the linear maps from the file to the support along one axis.

        Row ``k`` of map ``s`` takes the samples of the file along the axis to
        the converted PSF at the offset ``k - h + s`` image pixels from the
        integer centre of the file.
        """
        n = self.oversampling
        period = self.periods[axis]
        length = self.values.shape[1 - axis]
        centre = self.centre[axis]
        nu = n * np.fft.fftfreq(period)
        transfer = self._transfer(nu)
        offsets = n * np.arange(-self.half, self.half + 1)
        index = np.mod(
            offsets[:, None] - (np.arange(length) - centre)[None, :], period
        )
        maps = np.empty((len(shifts), self.support, length))

        for position, shift in enumerate(shifts):
            response = np.fft.ifft(transfer * np.exp(2j * np.pi * nu * shift))
            maps[position] = response.real[index]

        return maps

    def kernels(
        self, phases_x: FloatArray, phases_y: FloatArray, delta: Sequence[float]
    ) -> FloatArray:
        """Return the converted kernels at the phases, shifted by ``delta``.

        Element ``[j, i]`` is the kernel at the phase
        ``(phases_x[i], phases_y[j])``, sampled at ``k + p + delta`` from the
        integer centre of the file.
        """
        phases_x = np.asarray(phases_x, dtype=float)
        phases_y = np.asarray(phases_y, dtype=float)
        across = self._operators(0, phases_x + delta[0])
        down = self._operators(1, phases_y + delta[1])
        partial = np.matmul(self.values[None, :, :], across.transpose(0, 2, 1))
        kernels = np.matmul(down[:, None, :, :], partial[None, :, :, :])

        if self.oversampling == 1:
            offsets = np.arange(-self.half, self.half + 1, dtype=float)

            for j, phase_y in enumerate(phases_y):
                rows = self.centre[1] + offsets + phase_y + delta[1]

                for i, phase_x in enumerate(phases_x):
                    columns = self.centre[0] + offsets + phase_x + delta[0]
                    grid = np.meshgrid(rows, columns, indexing="ij")
                    spline = map_coordinates(
                        self.coefficients,
                        grid,
                        order=3,
                        mode="constant",
                        cval=0.0,
                        prefilter=False,
                    )
                    weight = _wing_weight(
                        _blend_distance(self.support, (phase_x, phase_y))
                    )
                    kernels[j, i] = (1.0 - weight) * kernels[j, i] + weight * spline

        return kernels


def _self_check(converter: _Converter, record: dict[str, Any]) -> dict[str, Any]:
    """Compare the conversion without a shift with the direct samples."""
    n = converter.oversampling
    half = converter.half
    values = converter.values
    rows, columns = values.shape
    converted = converter.kernels(np.zeros(1), np.zeros(1), (0.0, 0.0))[0, 0]
    offsets = n * np.arange(-half, half + 1)
    column = converter.centre[0] + offsets
    row = converter.centre[1] + offsets
    inside_x = (column >= 0) & (column < columns)
    inside_y = (row >= 0) & (row < rows)
    direct = np.zeros_like(converted)
    direct[np.ix_(inside_y, inside_x)] = values[np.ix_(row[inside_y], column[inside_x])]
    peak = float(values.max())
    difference = float(np.abs(converted - direct).max())
    check = {
        "largest_difference": difference / peak,
        "tolerance": SELF_CHECK_TOLERANCE,
        "rule": (
            "the conversion without a shift against the samples of the file at the "
            "integer offsets, as a share of the peak of the file"
        ),
    }

    if not difference <= SELF_CHECK_TOLERANCE * peak:
        record["self_check"] = check
        raise PSFStageError(
            "The conversion of the effective file without a shift differs from its "
            f"samples at the integer offsets by {difference / peak:.3e} of the peak, "
            f"more than {SELF_CHECK_TOLERANCE:g}: the conversion is not exact on "
            "this file. Report it with the file.",
            record=record,
        )

    return check


def _recentre(
    converter: _Converter, start: tuple[float, float], record: dict[str, Any]
) -> tuple[tuple[float, float], dict[str, Any]]:
    """Return the shift that puts the window centroid of the zero phase at the
    centre of the kernel, with its record."""
    half = converter.half
    delta = np.array(start, dtype=float)
    moves = 0
    section = {
        "delta_declared": list(start),
        "tolerance": RECENTRING_TOLERANCE,
        "limit": RECENTRING_LIMIT,
        "window_sigma": WINDOW_SIGMA,
        "unit": "image pixels, from the integer centre of the file",
    }

    while True:
        zero = converter.kernels(np.zeros(1), np.zeros(1), delta)[0, 0]

        try:
            x, y = window_centroid(zero, half, half)
        except (ValueError, RuntimeError) as error:
            record["recentring"] = {**section, "delta": delta.tolist(), "moves": moves}
            raise PSFStageError(
                f"The window centroid of the zero phase cannot be found: {error} "
                "Check the declared centre of the file and its content.",
                record=record,
            ) from error

        offset = np.array([x - half, y - half])

        if math.hypot(*offset) < RECENTRING_TOLERANCE:
            break

        if moves == RECENTRING_ITERATIONS:
            record["recentring"] = {
                **section,
                "delta": delta.tolist(),
                "moves": moves,
                "final_offset": offset.tolist(),
            }
            raise PSFStageError(
                f"The re-centring did not converge in {RECENTRING_ITERATIONS} moves: "
                f"the window centroid of the zero phase is still "
                f"{math.hypot(*offset):.2e} px from the centre of the kernel. "
                "Check the file.",
                record=record,
            )

        delta = delta + offset
        moves += 1

    total = float(zero.sum())
    offsets = np.arange(-half, half + 1, dtype=float)
    flux_centroid = [
        float((zero.sum(axis=0) * offsets).sum() / total),
        float((zero.sum(axis=1) * offsets).sum() / total),
    ]
    moved = math.hypot(delta[0] - start[0], delta[1] - start[1])
    section.update(
        {
            "delta": delta.tolist(),
            "moves": moves,
            "final_offset": offset.tolist(),
            "moved": moved,
            "flux_centroid": flux_centroid,
            "flux_centroid_note": (
                "the flux centroid of the converted zero phase, before the clipping "
                "and the wings, from the centre of the kernel, where its window "
                "centroid lies: the PSF's own asymmetry"
            ),
        }
    )

    if moved > RECENTRING_LIMIT:
        record["recentring"] = section
        raise PSFStageError(
            f"The window centroid of the PSF lies {moved:.3f} px from the declared "
            f"centre, more than {RECENTRING_LIMIT:g} px: the centre is declared "
            "wrongly, for example on a sample of an array of even side whose PSF "
            "is centred between samples. Declare the centre of the PSF in the "
            "0-based pixel coordinates of the file.",
            record=record,
        )

    return (float(delta[0]), float(delta[1])), section


# --- Step 7: the gates -----------------------------------------------------------


def _edge_level(values: FloatArray) -> float:
    """Return the largest value on the border of a file, over its peak."""
    border = np.concatenate([values[0], values[-1], values[:, 0], values[:, -1]])

    return float(border.max() / values.max())


def _band_limit_guard(
    values: FloatArray, n: int, *, integral: bool, record: dict[str, Any]
) -> dict[str, Any]:
    """Return the band-limit guard of a file sampled two or more times per pixel.

    G is the largest amplitude of the spectrum of the zero-padded file beyond
    :data:`GUARD_FRACTION` of its Nyquist frequency, over its amplitude at
    zero frequency; for a file of integrals the spectrum is first divided by
    the transfer function of a fine pixel.
    """
    rows, columns = values.shape
    shape = (
        next_fast_len(GUARD_PADDING * rows, real=True),
        next_fast_len(GUARD_PADDING * columns, real=True),
    )
    spectrum = np.abs(np.fft.rfft2(values, s=shape))
    nu_y = n * np.fft.fftfreq(shape[0])[:, None]
    nu_x = n * np.fft.rfftfreq(shape[1])[None, :]

    if integral:
        spectrum = spectrum / np.abs(np.sinc(nu_x / n) * np.sinc(nu_y / n))

    frame = np.maximum(np.abs(nu_x), np.abs(nu_y)) >= GUARD_FRACTION * n / 2.0
    guard = float(spectrum[frame].max() / spectrum[0, 0])
    bound = GUARD_ERROR_FACTOR * guard
    edge = _edge_level(values)
    gate = {
        "kind": "band-limit guard",
        "guard": guard,
        "error_bound": bound,
        "limit": GUARD_LIMIT,
        "frequency": GUARD_FRACTION * n / 2.0,
        "padded_shape": list(shape),
        "edge_level": edge,
        "unit": "share of the zero frequency; error bound as a share of the peak",
    }
    record["gate"] = gate

    if bound > GUARD_LIMIT:
        raise PSFStageError(
            f"The file's spectrum beyond {GUARD_FRACTION:g} of its Nyquist frequency "
            f"is above the guard: G = {guard:.3e}, so the conversion may err by up "
            f"to e_F = {bound:.3e} of the peak, more than {GUARD_LIMIT:g}. Its edge "
            f"holds {edge:.3e} of its peak. Make the file finer (a larger n), or "
            "extend it where its values are not yet negligible: a file cut where "
            "it still holds light, such as 3e-4 of its peak, rings.",
            record=record,
        )

    return gate


def _nyquist_gate(values: FloatArray) -> dict[str, Any]:
    """Return the amplitude on the Nyquist boundary of a file sampled once.

    ``Q`` is the largest modulus of the transform of the file on the
    boundary ``|nu_x| = 1/2`` or ``|nu_y| = 1/2``, over its sum, from the
    alternating sums along one axis at :data:`NYQUIST_SAMPLES` frequencies of
    the other. The record carries the bound
    ``B = NYQUIST_BOUND_FACTOR Q + NYQUIST_SPLINE_FLOOR`` and its two terms,
    the calibration of the bound in words and the smallest amplitude of the
    calibration of its term in ``Q``.
    """
    rows, columns = values.shape
    nu = np.arange(NYQUIST_SAMPLES) / NYQUIST_SAMPLES - 0.5
    alternate_x = np.where(np.arange(columns) % 2 == 0, 1.0, -1.0)
    alternate_y = np.where(np.arange(rows) % 2 == 0, 1.0, -1.0)
    along_y = np.exp(-2j * np.pi * np.outer(nu, np.arange(rows)))
    along_x = np.exp(-2j * np.pi * np.outer(nu, np.arange(columns)))
    edge_x = np.abs(along_y @ (values @ alternate_x))
    edge_y = np.abs(along_x @ (alternate_y @ values))
    amplitude = float(max(edge_x.max(), edge_y.max()) / values.sum())
    spectrum = NYQUIST_BOUND_FACTOR * amplitude

    return {
        "kind": "Nyquist amplitude",
        "amplitude": amplitude,
        "bound": spectrum + NYQUIST_SPLINE_FLOOR,
        "bound_spectrum": spectrum,
        "bound_floor": NYQUIST_SPLINE_FLOOR,
        "limit": NYQUIST_LIMIT,
        "frequencies": NYQUIST_SAMPLES,
        "centre_limit": NYQUIST_CENTRE_LIMIT,
        "calibrated_minimum": NYQUIST_CALIBRATED_MINIMUM,
        "calibration": _NYQUIST_CALIBRATION,
        "unit": (
            "share of the sum of the file; the bound and its terms as shares of "
            "the peak"
        ),
    }


def _folded(value: float) -> float:
    """Return a shift folded into [-1/2, 1/2): the offset from the nearest
    sample."""
    return float(value - math.floor(value + 0.5))


# --- Steps 8 and 9: the negative values, the support and the missing light ------


def _negatives(
    cube: FloatArray, bound: float, record: dict[str, Any]
) -> tuple[FloatArray, dict[str, Any]]:
    """Refuse or clip the negative values of the converted cube."""
    peaks = cube.max(axis=(-2, -1))
    sums = cube.sum(axis=(-2, -1))
    lowest = cube.min(axis=(-2, -1))
    removed = -np.where(cube < 0.0, cube, 0.0).sum(axis=(-2, -1))

    if not (np.all(peaks > 0.0) and np.all(sums > 0.0)):
        raise PSFStageError(
            "A converted phase has no positive peak or sum: the conversion of the "
            "file failed. Check the file and its declarations.",
            record=record,
        )

    depth = lowest / peaks
    share = removed / sums
    threshold = max(NEGATIVE_FLOOR, bound)
    beyond = np.inf

    for j in range(_FACTOR):
        for i in range(_FACTOR):
            far = _blend_distance(cube.shape[-1], (_PHASES[i], _PHASES[j]))
            far = far >= RATIO_INNER_RADIUS

            if far.any():
                beyond = min(beyond, float(cube[j, i][far].min() / peaks[j, i]))

    section = {
        "lowest": depth.tolist(),
        "clipped_share": share.tolist(),
        "most_negative": float(depth.min()),
        "largest_clipped_share": float(share.max()),
        "lowest_beyond_wing_blend": None if not np.isfinite(beyond) else beyond,
        "threshold": threshold,
        "bound": bound,
        "unit": (
            "lowest value over the peak of its phase; clipped share of the sum of "
            "the phase before the clipping; per phase [j][i]"
        ),
    }

    if depth.min() < -threshold:
        record["negatives"] = section
        j, i = np.unravel_index(int(np.argmin(depth)), depth.shape)
        raise PSFStageError(
            f"The conversion leaves a value of {depth.min():.3e} of the peak at the "
            f"phase ({_PHASES[i]:+.3f}, {_PHASES[j]:+.3f}), below -{threshold:.3e} "
            f"of the peak, the larger of {NEGATIVE_FLOOR:g} and the error bound "
            f"{bound:.3e} of the conversion: the negative values are not errors of "
            "the conversion. Check that the file is a PSF, cut where it is "
            "negligible, and that its sampling is declared rightly.",
            record=record,
        )

    clipped = np.clip(cube, 0.0, None)
    clipped /= clipped.sum(axis=(-2, -1), keepdims=True)

    return clipped, section


def _footprint_radius(
    centre: tuple[float, float], shape: tuple[int, int], n: int
) -> float:
    """Return the distance from the declared centre to the nearest edge of the
    footprint of the file, in image pixels."""
    rows, columns = shape

    return float(
        min(
            centre[0] + 0.5,
            columns - 0.5 - centre[0],
            centre[1] + 0.5,
            rows - 0.5 - centre[1],
        )
        / n
    )


def _flux_outside(
    values: FloatArray,
    whole: tuple[int, int],
    delta: tuple[float, float],
    *,
    n: int,
    half: int,
) -> float:
    """Return the share of the sum of the file beyond the support."""
    rows, columns = values.shape
    x = (np.arange(columns) - whole[0]) / n - delta[0]
    y = (np.arange(rows) - whole[1]) / n - delta[1]
    outside = (np.abs(x)[None, :] > half + 0.5) | (np.abs(y)[:, None] > half + 0.5)

    return float(values[outside].sum() / values.sum())


def _missing_light(
    declarations: PSFFile,
    values: FloatArray,
    footprint: float,
    half: int,
    record: dict[str, Any],
    warnings: list[str],
    limitations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return the missing light of the file and check a file smaller than the
    support."""
    total = float(values.sum())
    small = footprint < half
    section: dict[str, Any] = {
        "normalisation": declarations.normalisation,
        "file_sum": total,
        "smaller_than_support": small,
        "limit": MISSING_LIGHT_LIMIT,
    }

    if declarations.normalisation == "total":
        section.update(
            {
                "value": max(0.0, 1.0 - total),
                "source": "measured: one minus the sum, zero for a sum above one",
            }
        )

        if total > 1.0 + TOTAL_SUM_TOLERANCE:
            record["missing_light"] = section
            raise PSFStageError(
                f'The file is declared "total", the share of the flux inside its '
                f"footprint, and it sums to {total:.6f}, more than 1 + "
                f"{TOTAL_SUM_TOLERANCE:g}. Declare \"unit\" for a file normalised to "
                "its footprint, or normalise it to the whole flux.",
                record=record,
            )
    elif declarations.missing_light is not None:
        section.update(
            {"value": declarations.missing_light, "source": "declared", "needed": small}
        )
    else:
        section.update({"value": None, "source": "unknown"})

    if not small or declarations.wings == "stars":
        return section

    if declarations.normalisation == "total":
        if section["value"] > MISSING_LIGHT_LIMIT:
            record["missing_light"] = section
            raise PSFStageError(
                f"The file reaches {footprint:.2f} px from its centre, less than the "
                f"half-side of the support, {half} px, and misses "
                f"{section['value']:.3e} of the flux, more than "
                f"{MISSING_LIGHT_LIMIT:g}. Declare wings: \"stars\", or supply a "
                "file that covers the support.",
                record=record,
            )

        return section

    if declarations.missing_light is None:
        record["missing_light"] = section
        raise PSFStageError(
            f"The file, normalised to its footprint, reaches {footprint:.2f} px from "
            f"its centre, less than the half-side of the support, {half} px, and the "
            "light it misses is unknown. Declare wings: \"stars\", or declare its "
            f"missing_light, at most {MISSING_LIGHT_LIMIT:g}.",
            record=record,
        )

    limitations.append(
        {
            "declaration": "missing_light",
            "reason": "light beyond the footprint of a file normalised to it",
            "value": declarations.missing_light,
            "footprint_radius": footprint,
            "half_side": half,
        }
    )
    warnings.append(
        f"The file reaches {footprint:.2f} px from its centre, less than the "
        f"half-side of the support, {half} px; its missing light is declared, "
        f"{declarations.missing_light:g} of the flux, not measured."
    )

    return section


def _light_beyond_support(
    record: dict[str, Any],
    warnings: list[str],
    limitations: list[dict[str, Any]],
) -> None:
    """Warn when the light beyond the support of a kernel with the wings of
    the file exceeds :data:`MISSING_LIGHT_LIMIT`.

    That light is the missing light of the file, zero for a file normalised
    to its footprint without a declared one, plus the file's flux outside
    the support; the record keeps it as a limitation that needs no
    declaration.
    """
    missing = record["missing_light"]["value"]
    missing = 0.0 if missing is None else float(missing)
    outside = float(record["support"]["file_flux_outside_support"])
    beyond = missing + outside

    if beyond <= MISSING_LIGHT_LIMIT:
        return

    limitations.append(
        {
            "declaration": None,
            "reason": "light beyond the support",
            "missing_light": missing,
            "file_flux_outside_support": outside,
            "light_beyond_support": beyond,
            "limit": MISSING_LIGHT_LIMIT,
        }
    )
    warnings.append(
        f"The light beyond the support of {record['support']['side']} px, "
        f"{missing:.2e} of the flux missing from the file plus {outside:.2e} of "
        f"its sum outside the support, is {beyond:.2e}, more than "
        f"{MISSING_LIGHT_LIMIT:g}; the normalisation of each phase to unit sum "
        "over the support spreads it over the kernel."
    )


# --- Step 10: the wings from the stars ---------------------------------------------


def wings_from_stars(
    cube: FloatArray,
    star_profile: StarProfile,
    *,
    footprint_radius: float,
) -> tuple[FloatArray, dict[str, Any]]:
    """Rescale the wings of a converted PSF to the azimuthal profile of the stars.

    The ratio of the profile of the stars to the file's is measured on the
    rings of the stars that lie entirely between :data:`RATIO_INNER_RADIUS`
    and ``footprint_radius - FOOTPRINT_MARGIN`` and inside the support: on
    each, the mean of the zero phase over the ring divided by its flux in the
    square window of the stars, so that a correct file gives a ratio of 1.
    The ratio is fitted as ``c0 + c1 ln(r / r_ref)`` by weighted least squares,
    ``r_ref`` the error-weighted mean radius of the rings, or as the constant
    ``c0`` on fewer than :data:`RATIO_MINIMUM_RINGS` rings. Every phase then
    becomes

    ``(1 - b1) K + b1 [(1 - b2) ratio(d) K + b2 W(d)]``,

    with ``d = |k + p|`` the distance from the centre of the PSF,
    ``b1 = clip((d - WING_START) / WING_BLEND, 0, 1)``,
    ``b2 = clip((d - (r_in - FOOTPRINT_MARGIN)) / FOOTPRINT_MARGIN, 0, 1)``,
    zero when ``r_in`` reaches the half-side of the support, and ``W`` the
    profile of the stars interpolated linearly in radius, zero where negative
    and beyond the last ring, times the window flux of the phase; each phase
    is then normalised to unit sum. The file's two-dimensional structure, its
    spikes and asymmetries, is kept inside its footprint.

    A check of the wings can rebuild the result with a profile that leaves
    one star out.

    Parameters
    ----------
    cube : ndarray
        The converted cube before the wings, float64 of shape
        ``(11, 11, side, side)`` with an odd side, finite and non-negative,
        every phase with a positive sum.
    star_profile : StarProfile
        The azimuthal profile of the stars, per unit window flux.
    footprint_radius : float
        ``r_in``, the distance in image pixels from the centre of the file to
        the nearest edge of its footprint.

    Returns
    -------
    cube : ndarray
        The cube with the wings of the stars, every phase of unit sum.
    record : dict
        The rings used, the raw ratios and their errors, ``c0``, ``c1``, their
        covariance and the chi-square, the blend radii, the flux the profile
        of the stars adds beyond ``r_in``, the flux that setting its negative
        rings to zero adds to the zero phase, ``negative_rings_flux``, and the
        encircled energy of the zero phase at :data:`ENCIRCLED_RADII`.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the cube or the radius is not valid.
    PSFStageError
        If no ring of the stars lies in the band, the file holds no light in
        a ring used, or the fitted ratio is not positive where it applies.
    """
    cube = _wings_cube(cube)

    if not isinstance(star_profile, StarProfile):
        raise TypeError(
            "wings_from_stars takes a StarProfile, not "
            f"{type(star_profile).__name__}."
        )

    radius_in = _positive("footprint_radius", footprint_radius)
    side = cube.shape[-1]
    half = side // 2
    window_half = star_profile.window_half_size
    band = [RATIO_INNER_RADIUS, radius_in - FOOTPRINT_MARGIN]
    section: dict[str, Any] = {
        "mode": "stars",
        "footprint_radius": radius_in,
        "band": band,
        "window_half_size": window_half,
        "n_stars": star_profile.n_stars,
        "correlation_factor": star_profile.correlation_factor,
        "blend_radii": {
            "core": [WING_START, WING_START + WING_BLEND],
            "footprint": (
                None
                if radius_in >= half
                else [radius_in - FOOTPRINT_MARGIN, radius_in]
            ),
        },
    }

    if window_half > half:
        raise PSFStageError(
            f"The window of the stars, of half-size {window_half} px, is larger than "
            f"the support of half-side {half} px. Use a larger support.",
            record=section,
        )

    window = slice(half - window_half, half + window_half + 1)
    zero = cube[_CENTRE, _CENTRE]
    distance = _blend_distance(side, (0.0, 0.0))
    inner = star_profile.inner
    outer = star_profile.outer
    used = (inner >= band[0]) & (outer <= band[1]) & (outer <= half + 1)
    section["rings_used"] = np.flatnonzero(used).tolist()

    if not used.any():
        raise PSFStageError(
            f"No ring of the stars lies entirely between {band[0]:g} px and r_in - "
            f"{FOOTPRINT_MARGIN:g} = {band[1]:.2f} px inside the support (r_in = "
            f"{radius_in:.2f} px, the reach of the file): the ratio of the stars "
            'to the file cannot be measured. Supply a larger file, or use wings: '
            '"file".',
            record=section,
        )

    flux = float(zero[window, window].sum())
    file_values = []

    for index in np.flatnonzero(used):
        ring = (distance >= inner[index]) & (distance < outer[index])

        if not ring.any():
            raise PSFStageError(
                f"Ring {index} of the stars, from {inner[index]:g} to "
                f"{outer[index]:g} px, holds no pixel of the kernel.",
                record=section,
            )

        file_values.append(float(zero[ring].mean()) / flux)

    file_values = np.asarray(file_values)
    section["file_profile"] = file_values.tolist()

    if not np.all(file_values > 0.0):
        raise PSFStageError(
            "The file holds no light in a ring used for the ratio of the stars to "
            "the file. Supply a file that holds the wings of the PSF there, or use "
            'wings: "file".',
            record=section,
        )

    radius = star_profile.radius[used]
    ratio = star_profile.value[used] / file_values
    error = star_profile.error[used] / file_values
    weight = 1.0 / error**2
    reference = float((weight * radius).sum() / weight.sum())
    logarithm = np.log(radius / reference)

    if used.sum() >= RATIO_MINIMUM_RINGS:
        design = np.column_stack([np.ones_like(radius), logarithm])
        covariance = np.linalg.inv(design.T @ (weight[:, None] * design))
        c0, c1 = covariance @ (design.T @ (weight * ratio))
        model = "c0 + c1 ln(r / r_ref)"
    else:
        c0 = float((weight * ratio).sum() / weight.sum())
        c1 = 0.0
        covariance = np.array([[1.0 / weight.sum(), 0.0], [0.0, 0.0]])
        model = "c0"

    chi_square = float((weight * (ratio - c0 - c1 * logarithm) ** 2).sum())
    section["ratio"] = {
        "model": model,
        "radius": radius.tolist(),
        "ratio": ratio.tolist(),
        "error": error.tolist(),
        "r_ref": reference,
        "c0": float(c0),
        "c1": float(c1),
        "covariance": covariance.tolist(),
        "chi_square": chi_square,
        "rings": int(used.sum()),
    }

    profile_value = np.clip(star_profile.value, 0.0, None)
    last = float(outer[-1])
    result = np.empty_like(cube)
    added = 0.0
    lowest_ratio = np.inf

    for j in range(_FACTOR):
        for i in range(_FACTOR):
            kernel = cube[j, i]
            distance = _blend_distance(side, (_PHASES[i], _PHASES[j]))
            core = _wing_weight(distance)

            if radius_in >= half:
                beyond = np.zeros_like(distance)
            else:
                beyond = np.clip(
                    (distance - (radius_in - FOOTPRINT_MARGIN)) / FOOTPRINT_MARGIN,
                    0.0,
                    1.0,
                )

            scaled = c0 + c1 * np.log(np.maximum(distance, WING_START) / reference)
            applies = (core > 0.0) & (beyond < 1.0)

            if applies.any():
                lowest_ratio = min(lowest_ratio, float(scaled[applies].min()))

            if lowest_ratio <= 0.0:
                section["lowest_ratio_applied"] = lowest_ratio
                raise PSFStageError(
                    "The fitted ratio of the stars to the file falls to "
                    f"{lowest_ratio:.3e} where it rescales the wings: it must stay "
                    "positive. Check the profile of the stars, or use wings: "
                    '"file".',
                    record=section,
                )

            stars = np.where(
                distance < last,
                np.interp(distance, star_profile.radius, profile_value),
                0.0,
            ) * float(kernel[window, window].sum())
            blended = (1.0 - core) * kernel + core * (
                (1.0 - beyond) * scaled * kernel + beyond * stars
            )

            if i == _CENTRE and j == _CENTRE:
                added = float((core * beyond * stars)[distance >= radius_in].sum())
                section["kernel_sum_before_normalisation"] = float(blended.sum())
                raw = np.where(
                    distance < last,
                    np.interp(distance, star_profile.radius, star_profile.value),
                    0.0,
                ) * float(kernel[window, window].sum())
                section["negative_rings_flux"] = float(
                    (core * beyond * (stars - raw)).sum() / blended.sum()
                )

            result[j, i] = blended / blended.sum()

    section["lowest_ratio_applied"] = (
        None if not np.isfinite(lowest_ratio) else lowest_ratio
    )
    zero = result[_CENTRE, _CENTRE]
    distance = _blend_distance(side, (0.0, 0.0))
    section["stars_flux_beyond_footprint"] = added
    section["encircled_energy"] = {
        f"{limit:g}": float(zero[distance <= limit].sum()) for limit in ENCIRCLED_RADII
    }
    section["unit"] = (
        "pixels for radii; the flux added as a share of the flux of the file's "
        "zero phase before the final normalisation; negative_rings_flux, the "
        "flux that setting the negative rings of the profile of the stars to "
        "zero adds to the zero phase, as a share of its sum before the final "
        "normalisation"
    )

    return result, section


def _wings_cube(cube: Any) -> FloatArray:
    """Return a valid cube for :func:`wings_from_stars`."""
    if not isinstance(cube, np.ndarray):
        raise TypeError(f"The cube must be an ndarray, not {type(cube).__name__}.")

    if cube.dtype != np.float64:
        raise TypeError(f"The cube must hold float64 values, not {cube.dtype}.")

    if (
        cube.ndim != 4
        or cube.shape[:2] != (_FACTOR, _FACTOR)
        or cube.shape[2] != cube.shape[3]
        or cube.shape[2] % 2 != 1
    ):
        raise ValueError(
            f"The cube must have the shape ({_FACTOR}, {_FACTOR}, side, side) with "
            f"an odd side; got {cube.shape}."
        )

    if not np.all(np.isfinite(cube)) or np.any(cube < 0.0):
        raise ValueError("The cube must be finite and non-negative.")

    if not np.all(cube.sum(axis=(-2, -1)) > 0.0):
        raise ValueError("Every phase of the cube must have a positive sum.")

    return cube


# --- Validation helpers ------------------------------------------------------------


def _choice(name: str, value: Any, choices: tuple[str, ...]) -> None:
    """Check that ``value`` is exactly one of ``choices``."""
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {choices}; got {value!r}.")


def _positive(name: str, value: Any) -> float:
    """Return a validated positive finite number."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be a positive finite number; got {value!r}.")

    return float(value)


def _finite(name: str, value: Any) -> float:
    """Return a validated finite number."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")

    return float(value)


def _pair(name: str, value: Any) -> tuple[float, float]:
    """Return a validated pair ``(x, y)`` of finite numbers."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a pair (x, y) of numbers.")

    if len(value) != 2:
        raise ValueError(f"{name} must be a pair (x, y); got {len(value)} values.")

    return (_finite(f"{name}[0]", value[0]), _finite(f"{name}[1]", value[1]))


__all__ = [
    "CLIPPED_LIMIT",
    "CONVERSION_PADDING",
    "DRIZZLE_KERNEL_CONVENTION",
    "DRIZZLE_KERNEL_RESPONSES",
    "ENCIRCLED_RADII",
    "FOOTPRINT_MARGIN",
    "GUARD_ERROR_FACTOR",
    "GUARD_FRACTION",
    "GUARD_LIMIT",
    "GUARD_PADDING",
    "MISSING_LIGHT_LIMIT",
    "NATIVE_PADDING",
    "NEGATIVE_FLOOR",
    "NEGATIVE_RINGS_LIMIT",
    "NORMALISATIONS",
    "NYQUIST_BOUND_FACTOR",
    "NYQUIST_CALIBRATED_MINIMUM",
    "NYQUIST_CENTRE_LIMIT",
    "NYQUIST_LIMIT",
    "NYQUIST_SAMPLES",
    "NYQUIST_SPLINE_FLOOR",
    "PIXEL_RESPONSES",
    "PSFFile",
    "RATIO_INNER_RADIUS",
    "RATIO_MINIMUM_RINGS",
    "RECENTRING_ITERATIONS",
    "RECENTRING_LIMIT",
    "RECENTRING_TOLERANCE",
    "RESAMPLINGS",
    "ROTATIONS",
    "SAMPLINGS",
    "SCALE_TOLERANCE",
    "SELF_CHECK_TOLERANCE",
    "TOTAL_SUM_TOLERANCE",
    "WINGS",
    "image_resampling",
    "psf_from_file",
    "rule",
    "wings_from_stars",
    "wings_rule",
]
