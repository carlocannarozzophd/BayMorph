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
    of the image, and replaced by it beyond the reach of the file, the radius
    out to which it holds the PSF: its declared reach, or else the distance
    from its centre to the nearest edge of its array
    (:func:`wings_from_stars`). The profile of the stars, per unit flux in
    their window, is taken per unit window flux of the kernel itself, so that
    the file enters the kernel only within its reach. The stars sit at random
    sub-pixel phases, so their profile is compared with the file's mean over
    the annulus of each ring, from its 121 phases, not with its zero phase
    alone, whose pixels lie closer to the centre within each ring. A declared
    reach is a radius: beyond it the profile of the stars replaces the file on
    every support, out to the corners of the square. A file that holds a
    sample exactly equal to zero within its reach, or, without a declared
    reach, anywhere in the square of the support that it covers, as a file
    padded with zeros beyond its model does, stops the stage and names the
    largest reach that leaves those zeros out; the search stops on any exact
    zero, from padding, clipped negatives or underflow, and catches a model
    padded with zeros, not one tapered to zero. The stage warns when setting
    the negative rings of that profile to zero adds more than 1e-3 of the
    flux, as the way from the stars does;
11. optionally, beyond the reach of the stars, a far wing is taken from a
    published encircled energy that the caller declares with its source and
    its effective wavelength, or the reason why none is given, its
    amplitude set so that the kernel holds the encircled energy at its start,
    the far wing inside it counted by its integral; the share of the flux
    in the reference aperture of the table that falls within the support is
    recorded, and the stage warns when the light beyond the support exceeds
    half a per cent of that flux, or when the far wing and the kernel inside
    it differ by more than a quarter in surface brightness at its start;
12. the record states the flux convention of the product: the factor that
    takes the fitted flux, the flux within the support, to the flux in the
    reference aperture of a far wing, or a declared reference aperture, or
    neither.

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
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import map_coordinates, spline_filter

from baymorph.pipeline.empirical_psf_builder import (
    CENTROID_TOLERANCE,
    WINDOW_SIGMA,
    WING_BLEND,
    WING_START,
    window_centroid,
)
from baymorph.preparation.identity import (
    array_sha256,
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
    FLUX_WITHIN_SUPPORT,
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

FAR_WING_BLEND = WING_BLEND
"""Width, in pixels, of the blend of the kernel inside the start ``r_far`` of
a far wing into the far wing: the blend runs from ``r_far - 2`` to ``r_far``,
as wide as the blend of the core into the wings."""

FAR_WING_RING = 0.5
"""Half-width, in pixels, of the ring about the start ``r_far`` of a far wing
on which the surface brightness of the kernel inside it and of the far wing
are compared, at the zero phase."""

FAR_WING_MISMATCH_LIMIT = 0.25
"""Largest difference from one of the ratio of the surface brightness of the
kernel inside the start of a far wing to that of the far wing, on the ring
about the start, without a warning. The amplitude of the far wing comes from
its encircled energy, not from continuity, so the ratio measures how well the
table and the kernel inside it agree where they meet."""

FAR_WING_FIELDS = (
    "radius_arcsec",
    "encircled_energy",
    "normalised_at_arcsec",
    "source",
    "wavelength_nm",
    "start_px",
)
"""The fields of the declaration of a far wing, :attr:`PSFFile.far_wing`,
besides the optional ``alternative`` and ``wavelength_reason``."""

FAR_WING_TABLE_FIELDS = (
    "radius_arcsec",
    "encircled_energy",
    "normalised_at_arcsec",
    "source",
)
"""The fields of the alternative table of a far wing."""

FLUX_REFERENCE_FIELDS = ("aperture_arcsec", "share_within_support", "source")
"""The fields of the declaration of the reference aperture of the flux of an
image without a far wing, :attr:`PSFFile.flux_reference`."""

FLUX_APPLIED = (
    "in the reporting: the flux at the reference aperture is the fitted flux "
    "divided by factor"
)
"""How the factor of the flux convention of a far wing, or of a declared
reference aperture of the flux, is applied."""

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
    ``missing_light``, ``reach``, ``far_wing``, ``flux_reference``,
    ``accept_conversion_limit`` and ``accept_outside_domain``. The stage
    never guesses what the file holds.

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
    reach : float, optional
        With ``wings: "stars"`` only: the radius, in image pixels from the
        declared centre, out to which the file holds the PSF, for a file
        whose model ends inside its array and is padded with zeros. The
        rings of the ratio of the stars to the file then lie between
        :data:`RATIO_INNER_RADIUS` and ``reach - FOOTPRINT_MARGIN``, and the
        profile of the stars is blended in at the reach, by radius, on every
        support (:func:`wings_from_stars`). It must exceed
        ``RATIO_INNER_RADIUS + FOOTPRINT_MARGIN``, 10 px, where that band
        has a positive width, and :func:`psf_from_file` refuses a reach
        beyond ``r_in``, the distance from the declared centre to the
        nearest edge of the array. None takes ``r_in``. A file that holds a
        sample exactly equal to zero within the reach, from
        :data:`RATIO_INNER_RADIUS` on, stops the stage, as does, without a
        declared reach and with ``r_in`` at least the half-side of the
        support, one in the square of the support. The search stops on any
        exact zero, from padding, from negative values clipped to zero or
        from the underflow of an analytic model, and catches a file padded
        with zeros, not one tapered to zero: the reach is declared where the
        model of the file ends, and a file whose exact zeros begin within 10
        px takes ``wings: "file"``.
    far_wing : Mapping, optional
        With ``wings: "stars"`` only: a far wing from a published encircled
        energy, beyond the reach of the stars, declared by the caller with
        its source; no table is held by the package. The fields are
        ``radius_arcsec``, radii in arcsec, strictly increasing and positive;
        ``encircled_energy``, the share of the flux in the reference
        aperture within each radius, non-decreasing and in ``(0, 1]``;
        ``normalised_at_arcsec``, the reference aperture of the zero point,
        the radius of the table where the encircled energy is exactly 1;
        ``source``, the paper, its table and its page, for example a table
        of Sirianni et al. (2005, PASP 117, 1049); ``wavelength_nm``, the
        effective wavelength the table is used for, or None with
        ``wavelength_reason``, why none is given, a text that is refused
        beside a wavelength; ``start_px``,
        the start ``r_far`` of the far wing in image pixels, beyond the
        outer edge of the band of the ratio, ``reach - FOOTPRINT_MARGIN``,
        and inside the half-side of the support; and, optionally,
        ``alternative``, a second table with the fields ``radius_arcsec``,
        ``encircled_energy``, ``normalised_at_arcsec`` and ``source``,
        normalised at the same reference aperture, whose share of the flux
        within the support and the SHA-256 of whose cube, ``cube_sha256``,
        are recorded beside the first. The kernel then
        takes the profile of the stars only out to ``r_far``: a kernel of
        257 px takes the profile measured with the settings of the 129 px
        kernel, since the empirical PSF builder measures the wings only out
        to a ``support_half_size`` below its ``sky_inner_radius``.
    flux_reference : Mapping, optional
        For an image without a far wing: the reference aperture of its zero
        point, ``aperture_arcsec``, the share of the flux in it that falls
        within the support, ``share_within_support``, in ``(0, 1]``, and so,
        with ``wings: "stars"``, within the radius beyond which the kernel is
        zero, which the wings record as ``profile_ends``, the support itself
        when none is recorded; and
        its ``source``; the flux convention of the product records them,
        that share as its ``factor``, declared. Refused with ``far_wing``,
        which measures that share.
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
        or fewer than one way, ``missing_light``, ``reach`` or ``far_wing``
        is declared where it does not apply, a table of encircled energy
        breaks its rules, or ``far_wing`` and ``flux_reference`` are
        declared together.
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
    reach: float | None = None
    far_wing: Mapping[str, Any] | None = field(default=None, hash=False)
    flux_reference: Mapping[str, Any] | None = field(default=None, hash=False)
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

        self._validate_wing_declarations()

    def _validate_wing_declarations(self) -> None:
        """Check the reach, the far wing and the reference of the flux."""
        if self.reach is not None:
            reach = _finite("PSFFile.reach", self.reach)
            least = RATIO_INNER_RADIUS + FOOTPRINT_MARGIN

            if not reach > least:
                raise ValueError(
                    f"PSFFile.reach must exceed ratio_inner_radius + "
                    f"footprint_margin = {least:g} px, the least reach whose band "
                    "of the ratio of the stars to the file, from "
                    f"{RATIO_INNER_RADIUS:g} px to reach - {FOOTPRINT_MARGIN:g} px, "
                    f"has a positive width; got {reach!r}."
                )

            if self.wings != "stars":
                raise ValueError(
                    "PSFFile.reach is declared only with wings: \"stars\": it sets "
                    "the band of the ratio of the stars to the file and the radius "
                    'where the profile of the stars is blended in. Declare wings: '
                    '"stars", or no reach.'
                )

            object.__setattr__(self, "reach", reach)

        if self.far_wing is not None:
            if self.wings != "stars":
                raise ValueError(
                    "PSFFile.far_wing is declared only with wings: \"stars\": the "
                    "far wing continues the profile of the stars beyond its "
                    'start. Declare wings: "stars", or no far wing.'
                )

            far_wing = _far_wing_declaration(self.far_wing)

            if (
                self.reach is not None
                and not far_wing["start_px"] > self.reach - FOOTPRINT_MARGIN
            ):
                raise ValueError(
                    f"PSFFile.far_wing starts at {far_wing['start_px']:g} px, not "
                    f"beyond the outer edge of the band of the ratio, reach - "
                    f"{FOOTPRINT_MARGIN:g} = {self.reach - FOOTPRINT_MARGIN:g} px. "
                    "Declare a start_px beyond it."
                )

            object.__setattr__(self, "far_wing", far_wing)

        if self.flux_reference is not None:
            if self.far_wing is not None:
                raise ValueError(
                    "PSFFile.flux_reference and PSFFile.far_wing are declared "
                    "together: the far wing measures the share of the flux in its "
                    "reference aperture that falls within the support. Declare one "
                    "of them."
                )

            object.__setattr__(
                self, "flux_reference", _flux_reference(self.flux_reference)
            )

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
            "reach": self.reach,
            "far_wing": _plain(self.far_wing),
            "flux_reference": _plain(self.flux_reference),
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
        ratio of the stars to a file and the blend at its reach;
        ``encircled_radii``, the radii at which the encircled energy is
        recorded; ``negative_rings_limit``, the share of the flux that setting
        the negative rings of the profile of the stars to zero may add without
        a warning; and ``wings``, the rule in words.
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
            "reach - footprint_margin and inside the square of the support, outer "
            "edge at most its half-side + 1/2 px, reach the declared "
            "reach of the file or else r_in; ratio = stars / file on each ring, the "
            "stars' ring mean over their flux in their window and the file's mean "
            "over the annulus of the ring, from its 121 phases, each pixel weighted "
            "by the share of its cell of 1/11 px inside the ring along the radius "
            "and each phase put on the flux sum_w (1 - b1) K of the zero phase, "
            "over F_0, the flux of the kernel in that window below; ratio(r) = c0 + c1 "
            "ln(r / r_ref) by weighted least squares, a constant with fewer than "
            "ratio_minimum_rings rings; kernel = (1 - b1) K + b1 ((1 - b2) "
            "ratio(d) K + b2 W(d)), b1 = clip((d - wing_start) / wing_blend, 0, "
            "1), b2 = clip((d - (reach - footprint_margin)) / footprint_margin, "
            "0, 1) on every support when the reach is declared, and without a "
            "declaration when r_in is below the half-side of the support; b2 = "
            "0 otherwise, the square of the support lying within the file; "
            "W the profile of the stars interpolated linearly in radius, zero "
            "where negative, beyond its last ring and from profile_end on, the "
            "end of its use when one is given, times F, the flux of the kernel "
            "itself in the window of the stars: F = sum_w [(1 - b1) K + b1 (1 - "
            "b2) ratio(d) K] / (1 - sum_w b1 b2 s) at each phase, s the profile "
            "out to its last ring, and ratio = F_0 ratio_1, ratio_1 = stars / the "
            "file's ring means, F_0 = sum_w (1 - b1) K / (1 - sum_w b1 [(1 - b2) "
            "ratio_1 K + b2 s]) at the zero phase, so that the file enters only "
            "within its reach; each phase normalised to unit sum; the flux that "
            "setting the negative rings of W to zero adds to the zero phase, as a "
            "share of "
            "its sum before the normalisation, recorded, with a warning above "
            "negative_rings_limit"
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
        of the rules, among them the reach of a file, ``reach``, its far
        wing, ``far_wing``, and the flux convention of its product,
        ``flux_convention``, the calibration of the error bound of a file
        sampled once per pixel, ``nyquist_calibration``, and the rules of the
        wings, :func:`wings_rule`, entry by entry. The rules of the checks
        common to both routes are
        :func:`~baymorph.preparation.psf.product.checks_rule`.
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
        "reach": (
            "with wings: stars, reach = the declared reach of the file, or r_in "
            "without one; a declared reach beyond r_in, or at most "
            "ratio_inner_radius + footprint_margin, is refused; the stage stops "
            "when the file holds a sample exactly equal to zero at a distance d "
            "from its declared centre, in image pixels, with ratio_inner_radius "
            "<= d < reach, or, without a declared reach when r_in is at least "
            "the half-side h of the support, anywhere in the square of the "
            "support, |x| and |y| at most h + 1/2, from ratio_inner_radius on: "
            "the samples that the band of the ratio and the kernel take from the "
            "file, which the zero padding beyond its model would replace; the "
            "search stops on any exact zero, from padding, clipped negatives or "
            "underflow, and the stop names the largest reach that leaves them "
            "out, floored to three decimals, largest_reach, None when no reach "
            "above ratio_inner_radius + footprint_margin does; it catches "
            "padding, not a taper, so the reach is declared where the model of "
            "the file ends"
        ),
        "far_wing_blend": FAR_WING_BLEND,
        "far_wing_ring": FAR_WING_RING,
        "far_wing_mismatch_limit": FAR_WING_MISMATCH_LIMIT,
        "far_wing": (
            "with wings: stars and a declared far wing, a table of encircled "
            "energy EE(r) equal to one at its reference aperture: S(d) = EE'(d) "
            "/ (2 pi d) per square pixel, d in image pixels and the radii of the "
            "table converted with the pixel scale of the image, EE the monotone "
            "cubic (PCHIP) interpolation of the table, EE' below zero by rounding "
            "set to zero, S zero beyond the last radius of the table; r_far, the "
            "declared start, lies beyond reach - footprint_margin and inside the "
            "half-side of the support, the table covers r_far - far_wing_blend "
            "to beyond r_far, and the profile of the stars is used out to "
            "profile_end = r_far + far_wing_ring; at each phase, b = clip((d - "
            "(r_far - far_wing_blend)) / far_wing_blend, 0, 1), d = |k + p|, K = "
            "alpha (1 - b) K_in + b S, K_in the phase after the wings of the "
            "stars and alpha = <EE> / sum (1 - b) K_in over the support, <EE> = "
            "(A(r_far s) - A((r_far - far_wing_blend) s)) / (far_wing_blend s) "
            "the mean of EE over the blend, A the antiderivative of the same "
            "interpolation in arcsec and s the pixel scale of the image in "
            "arcsec per pixel: the integral of b S within r_far is EE(r_far) - "
            "<EE>, so that K holds EE(r_far) within r_far in the continuum; f = "
            "sum K over the support, the share of the flux in the reference "
            "aperture within it, and each phase then normalised to unit sum; at "
            "the zero phase, the means of alpha K_in and of S over |d - r_far| "
            "<= far_wing_ring recorded, with a warning when their ratio differs "
            "from one by more than far_wing_mismatch_limit, and the light beyond "
            "the support, 1 - f, recorded, with a warning and a limitation above "
            "missing_light_limit; an alternative table gives its f, the "
            "encircled energy of its zero phase and the SHA-256 of its cube, "
            "built in the same way and not kept, beside them"
        ),
        "flux_convention": (
            "every form holds reference_aperture_arcsec, source, factor, "
            "factor_alternative, applied and declared; a far wing gives its "
            "reference aperture, the source of its table, factor = f at the zero "
            "phase and factor_alternative = the f of the alternative table, "
            "applied in the reporting: the flux at the reference aperture is the "
            "fitted flux divided by factor, declared false; a declared "
            "flux_reference gives its aperture, its source and factor = its "
            "share_within_support, applied in the same way, factor_alternative "
            "None, declared true; otherwise every value is None but applied and "
            "declared, false: the fitted flux is the flux within the support, and "
            "with the wings of the stars within the radius beyond which the "
            "kernel is zero"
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
    footprint and missing light are checked, its wings are optionally taken
    from the stars out to its reach, and a far wing is optionally added
    beyond the reach of the stars. The record states the flux convention of
    the product. The product ends in the checks common to both routes
    (:func:`~baymorph.preparation.psf.product.assemble_psf`).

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
        ``wings: "stars"`` and refused otherwise. With a far wing it must
        reach :data:`FAR_WING_RING` beyond the start of the far wing, where
        the two are compared, and the kernel takes it only out to the start.
    support : int, default=DEFAULT_SUPPORT
        Side, in pixels, of the kernel and of every phase; odd, at least 3.
        A far wing may fill a larger support, such as 257 px, than the
        profile of the stars: the empirical PSF builder requires
        ``support_half_size < sky_inner_radius``, so the profile is measured
        with the settings of the 129 px kernel and used only out to the
        start of the far wing.

    Returns
    -------
    ImagePSF
        The native kernel, the cube of the 11 x 11 phases, the identity and
        the record: the declarations, the file, the header keywords read,
        the checks of the scale and of the resampling, the orientation and
        the centre, the re-centring, the conversion and its gate, the
        self-check, the negative values, the support and the missing light,
        the reach of the file, the wings, the far wing, whose section holds
        the encircled energy of the final zero phase while that of the wings
        holds the kernel before the far wing, the flux convention
        (``flux_convention``), the distance to the target, and, as
        limitations, every declaration that was needed and the light beyond
        the support above :data:`MISSING_LIGHT_LIMIT`. With
        ``wings: "stars"``, a warning when setting the negative rings of the
        profile of the stars to zero adds more than
        :data:`NEGATIVE_RINGS_LIMIT` of the flux of the zero phase; with a
        far wing, a warning when the kernel inside its start and the far
        wing differ there by more than :data:`FAR_WING_MISMATCH_LIMIT` in
        surface brightness.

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

    # 10. The reach of the file and the wings.
    far_wing = declarations.far_wing
    record["reach"] = None
    record["far_wing"] = None

    if declarations.wings == "stars":
        reach = _check_reach(
            declarations, oriented, centre, n, footprint, half, record
        )

        edge = reach - FOOTPRINT_MARGIN
        known = "declared" if declarations.reach is not None else "r_in of the array"

        if far_wing is not None and not far_wing["start_px"] > edge:
            raise PSFStageError(
                f"The far wing starts at {far_wing['start_px']:g} px, not beyond the "
                f"outer edge of the band of the ratio of the stars to the file, "
                f"reach - {FOOTPRINT_MARGIN:g} = {edge:.3f} px (reach = {reach:.3f} "
                f"px, {known}). Declare the reach of the file, or a start_px beyond "
                "that edge.",
                record=record,
            )

        # With a far wing, the kernel takes the profile of the stars out to the
        # start of the far wing; the ring on which the two are compared reads
        # it out to far_wing_ring beyond.
        end = None if far_wing is None else far_wing["start_px"] + FAR_WING_RING

        try:
            cube, record["wings"] = wings_from_stars(
                cube,
                star_profile,
                footprint_radius=footprint,
                reach=declarations.reach,
                profile_end=end,
            )
        except PSFStageError as error:
            raise PSFStageError(
                str(error), record={**record, "wings": dict(error.record)}
            ) from error

        if record["wings"]["negative_rings_flux"] > NEGATIVE_RINGS_LIMIT:
            warnings.append(
                _negative_rings_warning(record["wings"]["negative_rings_flux"])
            )

        # 11. The far wing.
        if far_wing is not None:
            try:
                cube, record["far_wing"] = _with_far_wing(cube, far_wing, scale=scale)
            except PSFStageError as error:
                raise PSFStageError(
                    str(error), record={**record, "far_wing": dict(error.record)}
                ) from error

            _far_wing_warnings(record, warnings, limitations)
    else:
        record["wings"] = {"mode": "file"}

    record["flux_convention"] = _flux_convention(declarations, record["far_wing"])

    # 12. The identity.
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

    # 13. The end: the checks common to both routes.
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

    half = int(support) // 2

    if declarations.far_wing is not None:
        _far_wing_arguments(declarations.far_wing, star_profile, scale, half)

    return root, location, scale, target, half


def _far_wing_arguments(
    far_wing: Mapping[str, Any], profile: StarProfile, scale: float, half: int
) -> None:
    """Check a far wing against the support, the profile of the stars and the
    pixel scale of the image."""
    start = far_wing["start_px"]

    if not start < half:
        raise ValueError(
            f"The far wing starts at {start:g} px, not inside the half-side of the "
            f"support, {half} px. Declare a smaller start_px, or a larger support."
        )

    last = float(profile.outer[-1])

    if last < start + FAR_WING_RING:
        raise ValueError(
            f"The profile of the stars ends at {last:g} px, before {start:g} + "
            f"{FAR_WING_RING:g} px: the kernel inside the far wing takes the profile "
            "of the stars out to its start, and the ring on which the two are "
            f"compared reaches {FAR_WING_RING:g} px beyond it. Measure the profile "
            "farther, or declare a smaller start_px."
        )

    tables = (("far_wing", far_wing), ("far_wing.alternative", far_wing["alternative"]))

    for name, table in tables:
        if table is None:
            continue

        first = table["radius_arcsec"][0]
        blend = (start - FAR_WING_BLEND) * scale

        if first > blend:
            raise ValueError(
                f"The table of {name} starts at {first:g} arcsec, beyond the start "
                f"of the blend into the far wing, {start - FAR_WING_BLEND:g} px = "
                f"{blend:.4g} arcsec at {scale:g} arcsec per pixel: the far wing "
                "would be extrapolated there. Declare a table that starts inside "
                "it, or a larger start_px."
            )

        if not start * scale < table["normalised_at_arcsec"]:
            raise ValueError(
                f"The far wing starts at {start:g} px = {start * scale:.4g} arcsec, "
                f"not inside the reference aperture of {name}, "
                f"{table['normalised_at_arcsec']:g} arcsec, beyond which its "
                "encircled energy holds no more light. Declare a smaller start_px."
            )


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


def _check_reach(
    declarations: PSFFile,
    values: FloatArray,
    centre: tuple[float, float],
    n: int,
    footprint: float,
    half: int,
    record: dict[str, Any],
) -> float:
    """Return the reach of the file and write its check in ``record``.

    The reach is the declared one, refused beyond ``r_in``, or ``r_in``. The
    stage stops when the oriented file holds a sample exactly equal to zero
    at a distance ``d`` from its declared centre, in image pixels, with
    ``RATIO_INNER_RADIUS <= d < reach``, or, without a declared reach when
    ``r_in`` is at least the half-side ``half`` of the support, anywhere in
    the square of the support, ``|x|`` and ``|y|`` at most ``half + 0.5``,
    from ``RATIO_INNER_RADIUS`` on: the samples that the band of the ratio
    and the kernel take from the file. Beyond a declared reach the profile
    of the stars replaces the file, so zeros there are the padding the
    declaration leaves out. The search stops on any exact zero, from
    padding, from negative values clipped to zero or from underflow, and
    names the largest reach that leaves them out, ``largest_reach``, None
    when no reach above ``RATIO_INNER_RADIUS + FOOTPRINT_MARGIN`` does; it
    catches a file padded with zeros beyond its model, not one tapered to
    zero.
    """
    declared = declarations.reach
    reach = footprint if declared is None else float(declared)
    band = [RATIO_INNER_RADIUS, reach - FOOTPRINT_MARGIN]
    square = declared is None and footprint >= half
    section: dict[str, Any] = {
        "value": reach,
        "source": "array" if declared is None else "declared",
        "footprint_radius": footprint,
        "band": band,
        "searched": {
            "from": RATIO_INNER_RADIUS,
            "below": reach,
            "support_square": half + 0.5 if square else None,
            "words": (
                "the samples from ratio_inner_radius to below the reach, and, "
                "without a declared reach when r_in is at least the half-side of "
                "the support, every sample from ratio_inner_radius on whose "
                "offsets lie within support_square on both axes"
            ),
        },
        "zero_samples": None,
        "nearest_zero": None,
        "largest_reach": None,
        "unit": "image pixels, from the declared centre of the file",
    }
    record["reach"] = section

    if declared is not None and declared > footprint:
        raise PSFStageError(
            f"The declared reach of the file, {declared:.3f} px, lies beyond r_in = "
            f"{footprint:.3f} px, the distance from its declared centre to the "
            "nearest edge of its array, where the file ends. Declare a reach of at "
            f"most {_floored(footprint):.3f} px.",
            record=record,
        )

    rows, columns = values.shape
    x = (np.arange(columns) - centre[0]) / n
    y = (np.arange(rows) - centre[1]) / n
    distance = np.hypot(x[None, :], y[:, None])
    searched = distance < reach

    if square:
        searched |= (np.abs(x)[None, :] <= half + 0.5) & (
            np.abs(y)[:, None] <= half + 0.5
        )

    zeros = searched & (distance >= RATIO_INNER_RADIUS) & (values == 0.0)
    count = int(np.count_nonzero(zeros))
    section["zero_samples"] = count

    if count:
        nearest = float(distance[zeros].min())
        # The largest reach that leaves these zeros out and lies within the
        # array, floored to the digits of the message, so that it passes.
        allowed = _floored(min(nearest, footprint))
        least = RATIO_INNER_RADIUS + FOOTPRINT_MARGIN
        section["nearest_zero"] = nearest
        section["largest_reach"] = allowed if allowed > least else None

        if allowed > least:
            remedy = (
                f"Declare a reach of at most {allowed:.3f} px, where the model of "
                "the file ends."
            )
        else:
            remedy = (
                f"No reach that can be declared, above {least:g} px, leaves them "
                'out: use wings: "file", or a file without exact zeros there.'
            )

        if declared is not None:
            raise PSFStageError(
                f"The file holds {count} samples exactly equal to zero within its "
                f"declared reach, {reach:.3f} px, from {RATIO_INNER_RADIUS:g} px of "
                f"its centre on, the nearest at {nearest:.3f} px: the reach takes "
                f"the zero padding of the file, beyond its model, as the PSF. {remedy}",
                record=record,
            )

        where = (
            f"within r_in = {reach:.3f} px of its centre or in the square of the "
            f"support of half-side {half} px"
            if square
            else f"within r_in = {reach:.3f} px of its centre"
        )
        lead = "Declare the file's reach, that radius. " if allowed > least else ""
        raise PSFStageError(
            f"The file holds {count} samples exactly equal to zero {where}, from "
            f"{RATIO_INNER_RADIUS:g} px on, the nearest at {nearest:.3f} px: the "
            "zero padding of a file beyond its model, so that r_in is not the "
            f"radius out to which it holds the PSF. {lead}{remedy}",
            record=record,
        )

    return reach


def _floored(value: float) -> float:
    """Return ``value`` floored to the three decimals of the messages."""
    return math.floor(value * 1.0e3) / 1.0e3


# --- Step 10: the wings from the stars ---------------------------------------------


def _annulus_means(
    cube: FloatArray, inner: FloatArray, outer: FloatArray, scales: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return the mean of a cube over each annulus, as stars at random
    sub-pixel phases see it, and the weight of each mean.

    A star takes the pixels whose centres lie in a ring about its centre,
    and a profile that pools the rings of stars spread evenly over the pixel
    samples the effective PSF uniformly over the annulus. The 121 phases of
    the cube sample it on a lattice of ``1 / 11`` px that holds its centre:
    each pixel of each phase stands for its cell of that lattice and enters
    the ring with the share of the cell inside it, the cell taken ``1 / 11``
    px wide along the radius, ``clip(1/2 + 11 (d - inner), 0, 1) - clip(1/2 +
    11 (d - outer), 0, 1)``, ``d = |k + p|``. On the effective PSFs of a
    Moffat profile, of two Gaussians and of HST ACS in F814W, these means
    match the means over the annuli within 3e-4 at 8 to 20 px, the error of
    the lattice of ``1 / 11`` px, which grows with the curvature of the
    profile: farther out, on a steep wing, it can reach 5e-4 at 30 to 32 px on
    a Gaussian one, but the rings of the ratio of the stars to a file end at
    least :data:`FOOTPRINT_MARGIN` px inside its reach, at 14 px at most on
    the PSF of HST ACS in F814W, whose files reach about 16 px. The pixels of
    the 121 phases taken whole, as a lattice that holds the centre lies closer
    to it within each ring, give means 0.1 to 0.3 per cent too high, and those
    of the zero phase alone 2 to 9 per cent too high at 8 to 14 px.

    Parameters
    ----------
    cube : ndarray
        The cube, of shape ``(11, 11, side, side)``.
    inner, outer : ndarray
        The radii of the rings, in pixels.
    scales : ndarray
        The factor of each phase, of shape ``(11, 11)``.

    Returns
    -------
    means : ndarray
        The mean of the cube, each phase times its factor, over each annulus;
        zero where the weight is zero.
    weights : ndarray
        The summed shares of the cells inside each ring, zero for a ring that
        no pixel of the cube reaches.
    """
    half = cube.shape[-1] // 2
    extent = min(half, math.ceil(float(np.max(outer))) + 1)
    crop = slice(half - extent, half + extent + 1)
    sums = np.zeros(len(inner))
    weights = np.zeros(len(inner))

    for j in range(_FACTOR):
        for i in range(_FACTOR):
            values = scales[j, i] * cube[j, i, crop, crop]
            scaled = _FACTOR * _blend_distance(
                2 * extent + 1, (_PHASES[i], _PHASES[j])
            )

            for place, (low, high) in enumerate(zip(inner, outer)):
                share = np.clip(0.5 + scaled - _FACTOR * low, 0.0, 1.0) - np.clip(
                    0.5 + scaled - _FACTOR * high, 0.0, 1.0
                )
                sums[place] += float((share * values).sum())
                weights[place] += float(share.sum())

    means = np.zeros_like(sums)
    np.divide(sums, weights, out=means, where=weights > 0.0)

    return means, weights


def wings_from_stars(
    cube: FloatArray,
    star_profile: StarProfile,
    *,
    footprint_radius: float,
    reach: float | None = None,
    profile_end: float | None = None,
) -> tuple[FloatArray, dict[str, Any]]:
    """Rescale the wings of a converted PSF to the azimuthal profile of the stars.

    The ratio of the profile of the stars to the file's is measured on the
    rings of the stars that lie entirely between :data:`RATIO_INNER_RADIUS`
    and ``reach - FOOTPRINT_MARGIN`` and inside the square of the support,
    within ``h + 1/2`` px of its centre, ``h`` its half-side, where the 121
    phases sample the PSF, ``reach`` the declared reach of the file or else
    ``footprint_radius``: on each, the profile of the stars, per unit flux in
    their square window, over the file's mean over the annulus of the ring,
    ``ratio_1``. The stars sit at random sub-pixel phases, so their profile,
    which pools the pixels of their rings, follows the PSF over each
    annulus, which the 121 phases of the cube give on a lattice of ``1 /
    11`` px, each phase put on the flux of its core in the window, ``sum_w
    (1 - b1) K``, scaled to the zero phase's, as each star is taken over the
    flux in its own window; that sum holds the file only within its reach
    and does not depend on the support. The zero phase alone, whose pixels
    sit closer to the centre in each ring, holds 2 to 9 per cent more light
    there at 8 to 14 px and would lower the ratio by as much. Stars that all
    sit at one phase carry the lattice of that phase instead, and the ratio
    then comes out wrong by up to as much: too high for stars placed on pixel
    centres, as synthetic stars often are, and too low for stars on pixel
    corners. The profile is then taken per unit flux of the kernel itself in
    that window, ``F``, so that the file enters only within its reach:
    ``F_0 = sum_w (1 - b1) K_0 / (1 -
    sum_w b1 [(1 - b2) ratio_1 K_0 + b2 s])`` at the zero phase, ``s`` the
    profile of the stars out to its last ring, and ``ratio = F_0 ratio_1``,
    1 for a correct file. A window flux taken from the file instead would
    hold the file beyond its reach, its padding or its taper, and scale every
    wing by the share of the window's light that the file holds there. The
    ratio is fitted as ``c0 + c1 ln(r / r_ref)`` by weighted least squares,
    ``r_ref`` the error-weighted mean radius of the rings, or as the constant
    ``c0`` on fewer than :data:`RATIO_MINIMUM_RINGS` rings. Every phase then
    becomes

    ``(1 - b1) K + b1 [(1 - b2) ratio(d) K + b2 W(d)]``,

    with ``d = |k + p|`` the distance from the centre of the PSF,
    ``b1 = clip((d - WING_START) / WING_BLEND, 0, 1)``,
    ``b2 = clip((d - (reach - FOOTPRINT_MARGIN)) / FOOTPRINT_MARGIN, 0, 1)``
    on every support when the reach is declared, a radius, so out to the
    corners of the square; without a declaration, when ``footprint_radius``
    is at least the half-side of the support, the file's array covers the
    square of the support and ``b2`` is zero. ``W`` is
    the profile of the stars interpolated linearly in radius, zero where
    negative, beyond the last ring and from ``profile_end`` on, times the
    window flux of the kernel at the phase, ``F = sum_w [(1 - b1) K + b1 (1
    - b2) ratio K] / (1 - sum_w b1 b2 s)``, the profile ``s`` out to its last
    ring in that sum whatever its end in ``W``; each phase is then
    normalised to unit sum. The file's two-dimensional structure, its spikes
    and asymmetries, is kept inside its reach.

    Three limits: the profile of the stars, interpolated linearly between
    the means of its rings, puts too much light in a convex wing where the
    rings widen, about one per cent beyond 16 px for an HST wing falling as
    ``r**-2.9`` and up to 2.6 per cent for a steeper one, as ``r**-4.5``, in
    both ways; its rings are sigma-clipped means of the stars while the
    file's are plain means, which lowers the ratio of this way most at 8 to
    10 px, and the more the higher the signal-to-noise ratio of the stars:
    on the PSF of HST ACS in F814W, c0 by 1.4 per cent for noiseless stars,
    1.1 per cent at a peak signal-to-noise ratio of 3000 per pixel, 0.3 per
    cent at 1000 and not measurably at 300; and the ratio takes the phases
    of the stars to be spread evenly over the pixel, so that the profile of
    a few stars follows their own phases: c0 from one noiseless star
    scatters by about 0.8 per cent with its phase on that PSF, and by about
    that over the square root of their number for several, a scatter that
    the errors of the rings, from the noise of their pixels alone, do not
    hold.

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
    reach : float, optional
        The declared reach of the file, in image pixels: the radius out to
        which it holds the PSF, larger than
        ``RATIO_INNER_RADIUS + FOOTPRINT_MARGIN``, 10 px, and at most
        ``footprint_radius``. None takes ``footprint_radius``, at which the
        profile of the stars is blended in only when it is below the
        half-side of the support.
    profile_end : float, optional
        The radius, in image pixels, from which the profile of the stars is
        not used: with a far wing, its start plus :data:`FAR_WING_RING`, the
        outer edge of the ring on which the two are compared. None uses it
        out to its last ring.

    Returns
    -------
    cube : ndarray
        The cube with the wings of the stars, every phase of unit sum.
    record : dict
        ``footprint_radius``; ``reach`` and ``reach_source``, ``"declared"``
        or ``"array"``; the band of the ratio, ``band``; ``profile_end``; the
        rings used, the raw ratios and their errors, ``c0``, ``c1``, their
        covariance and the chi-square, all per unit window flux of the
        kernel; the window flux, ``window_flux``: the file's own at the zero
        phase, the kernel's, ``F_0``, the share of it that the file holds and
        the range of ``F`` over the phases; the blend radii (``footprint``,
        the blend at the reach, None when no blend applies, a declared reach
        beyond the corners of the support recorded although ``b2`` is zero
        there); ``profile_ends``, the radius where the profile of the stars
        ends, the radius beyond which the kernel is zero, None when the file
        covers the square of the support or a far wing continues it, and the
        share of the support beyond it; the flux the profile of the stars adds beyond
        the reach, the flux that setting its negative rings to zero adds to
        the zero phase, ``negative_rings_flux``, and the encircled energy of
        the zero phase at :data:`ENCIRCLED_RADII`.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the cube, a radius or the reach is not valid.
    PSFStageError
        If no ring of the stars lies in the band, the core of a phase holds
        no light in the window, the file holds no light in a ring used, the
        fitted ratio is not positive where it applies, or the window flux of
        the kernel cannot be found.
    """
    cube = _wings_cube(cube)

    if not isinstance(star_profile, StarProfile):
        raise TypeError(
            "wings_from_stars takes a StarProfile, not "
            f"{type(star_profile).__name__}."
        )

    radius_in = _positive("footprint_radius", footprint_radius)
    source = "array"

    if reach is None:
        reach = radius_in
    else:
        reach = _finite("reach", reach)
        least = RATIO_INNER_RADIUS + FOOTPRINT_MARGIN
        source = "declared"

        if not least < reach <= radius_in:
            raise ValueError(
                f"The reach of the file must exceed ratio_inner_radius + "
                f"footprint_margin = {least:g} px, where the band of the ratio has "
                f"a positive width, and must not exceed footprint_radius = "
                f"{radius_in:g} px; got {reach!r}."
            )

    end = None if profile_end is None else _positive("profile_end", profile_end)
    side = cube.shape[-1]
    half = side // 2
    # A declared reach is a radius: the profile of the stars is blended in at
    # it on every support, out to the corners of the square. Without one, the
    # file's array covers the square of the support when r_in reaches its
    # half-side, and the file is kept there.
    blend_at_reach = source == "declared" or reach < half
    window_half = star_profile.window_half_size
    band = [RATIO_INNER_RADIUS, reach - FOOTPRINT_MARGIN]
    section: dict[str, Any] = {
        "mode": "stars",
        "footprint_radius": radius_in,
        "reach": reach,
        "reach_source": source,
        "band": band,
        "profile_end": end,
        "window_half_size": window_half,
        "n_stars": star_profile.n_stars,
        "correlation_factor": star_profile.correlation_factor,
        "blend_radii": {
            "core": [WING_START, WING_START + WING_BLEND],
            "footprint": (
                [reach - FOOTPRINT_MARGIN, reach] if blend_at_reach else None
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
    corner = (window_half + 0.5) * math.sqrt(2.0)

    if float(outer[-1]) < corner:
        raise PSFStageError(
            f"The profile of the stars ends at {float(outer[-1]):g} px, inside the "
            f"farthest pixel of their window, {corner:.2f} px from its centre: the "
            "flux of the kernel in that window would miss the light of the stars "
            "beyond the profile, and every wing would come out too low. Measure "
            "the profile out to the corners of the window, or use a smaller "
            "window.",
            record=section,
        )
    # The 121 phases sample the PSF on the square of the support, out to
    # half + 1/2 px along the axes: a ring that ends beyond it would lose the
    # outer part of its annulus there, and its mean would come out too high.
    used = (inner >= band[0]) & (outer <= band[1]) & (outer <= half + 0.5)
    section["rings_used"] = np.flatnonzero(used).tolist()

    if not used.any():
        known = "declared" if source == "declared" else "r_in of the array"
        raise PSFStageError(
            f"No ring of the stars lies entirely between {band[0]:g} px and reach - "
            f"{FOOTPRINT_MARGIN:g} = {band[1]:.2f} px inside the support, within "
            f"{half + 0.5:g} px of its centre (reach = {reach:.2f} px, {known}): "
            "the ratio of the stars to the file cannot be measured. Supply a larger "
            'file or a larger support, or use wings: "file".',
            record=section,
        )

    file_window = float(zero[window, window].sum())
    selected = np.flatnonzero(used)
    # Each phase put on the flux of the core of the zero phase in the window,
    # sum_w (1 - b1) K, as each star is taken per unit flux in its window: a
    # sum that holds the file only within its reach and does not depend on
    # the support, over which every phase of the cube is normalised.
    cores = np.empty((_FACTOR, _FACTOR))

    for j in range(_FACTOR):
        for i in range(_FACTOR):
            at = _blend_distance(side, (_PHASES[i], _PHASES[j]))
            cores[j, i] = float(
                ((1.0 - _wing_weight(at)) * cube[j, i])[window, window].sum()
            )

    if not np.all(cores > 0.0):
        j, i = np.argwhere(~(cores > 0.0))[0]
        raise PSFStageError(
            f"The core of the kernel, within {RATIO_INNER_RADIUS:g} px of its "
            "centre, holds no light in the window of the stars at the phase "
            f"({_PHASES[i]:+.3f}, {_PHASES[j]:+.3f}), so the file cannot be "
            'compared with the stars. Check the file, or use wings: "file".',
            record=section,
        )

    rings, shares = _annulus_means(
        cube, inner[selected], outer[selected], cores[_CENTRE, _CENTRE] / cores
    )

    if not np.all(shares > 0.0):
        index = int(selected[np.flatnonzero(~(shares > 0.0))[0]])
        raise PSFStageError(
            f"Ring {index} of the stars, from {inner[index]:g} to "
            f"{outer[index]:g} px, holds no pixel of the kernel.",
            record=section,
        )

    if not np.all(rings > 0.0):
        raise PSFStageError(
            "The file holds no light in a ring used for the ratio of the stars to "
            "the file. Supply a file that holds the wings of the PSF there, or use "
            'wings: "file".',
            record=section,
        )

    # The ratio of the profile of the stars, per unit window flux, to the
    # file's ring means in the file's own units; F0 below, the window flux of
    # the kernel itself, puts it in the units of the kernel.
    radius = star_profile.radius[used]
    ratio = star_profile.value[used] / rings
    error = star_profile.error[used] / rings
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
    profile_value = np.clip(star_profile.value, 0.0, None)
    ends = float(outer[-1])
    last = ends if end is None else min(ends, end)

    def profile(at: FloatArray, limit: float, values: FloatArray) -> FloatArray:
        """Return the profile of the stars at the distances ``at``, zero from
        ``limit`` on."""
        return np.where(at < limit, np.interp(at, star_profile.radius, values), 0.0)

    def blends(at: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return ``b1`` and ``b2`` at the distances ``at``."""
        if not blend_at_reach:
            return _wing_weight(at), np.zeros_like(at)

        beyond = (at - (reach - FOOTPRINT_MARGIN)) / FOOTPRINT_MARGIN

        return _wing_weight(at), np.clip(beyond, 0.0, 1.0)

    # F0, the window flux of the kernel itself at the zero phase, so that its
    # wings follow the profile of the stars per unit window flux of the kernel
    # and the file enters only within its reach: the profile of the stars in
    # the sums out to its last ring, whatever its end in the kernel.
    core, beyond = blends(distance)
    first = c0 + c1 * np.log(np.maximum(distance, WING_START) / reference)
    whole = profile(distance, ends, profile_value)
    numerator = float(((1.0 - core) * zero)[window, window].sum())
    denominator = 1.0 - float(
        (core * ((1.0 - beyond) * first * zero + beyond * whole))[window, window].sum()
    )

    if not (denominator > 0.0 and numerator > 0.0):
        section["window_flux"] = {"numerator": numerator, "denominator": denominator}
        raise PSFStageError(
            "The window flux of the kernel itself cannot be found: the profile of "
            "the stars and the rescaled file put more than all of the window's "
            f"light beyond the core (1 - their share = {denominator:.3e}, the core "
            f"{numerator:.3e}). Check the profile of the stars and its window, or "
            'use wings: "file".',
            record=section,
        )

    window_flux = numerator / denominator
    # The coefficients in the units of the kernel, c = F_0 c_1, with their
    # covariance propagated through F_0, which depends on c_1 through the
    # light of the rescaled file in the window: J = F_0 I + c_1 grad(F_0)^T.
    rescaled = core * (1.0 - beyond) * zero
    gradient = (window_flux / denominator) * np.array(
        [
            float(rescaled[window, window].sum()),
            float(
                (rescaled * np.log(np.maximum(distance, WING_START) / reference))[
                    window, window
                ].sum()
            ),
        ]
    )
    jacobian = window_flux * np.eye(2) + np.outer([c0, c1], gradient)
    covariance = jacobian @ covariance @ jacobian.T
    c0, c1 = window_flux * c0, window_flux * c1
    section["file_profile"] = (rings / window_flux).tolist()
    section["ratio"] = {
        "model": model,
        "radius": radius.tolist(),
        "ratio": (window_flux * ratio).tolist(),
        "error": (window_flux * error).tolist(),
        "r_ref": reference,
        "c0": float(c0),
        "c1": float(c1),
        "covariance": covariance.tolist(),
        "chi_square": chi_square,
        "rings": int(used.sum()),
    }

    result = np.empty_like(cube)
    fluxes = np.empty((_FACTOR, _FACTOR))
    added = 0.0
    lowest_ratio = np.inf

    for j in range(_FACTOR):
        for i in range(_FACTOR):
            kernel = cube[j, i]
            distance = _blend_distance(side, (_PHASES[i], _PHASES[j]))
            core, beyond = blends(distance)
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

            # F_p, the window flux of the kernel itself at this phase.
            held = float(
                ((1.0 - core) * kernel + core * (1.0 - beyond) * scaled * kernel)[
                    window, window
                ].sum()
            )
            reaching = float(
                (core * beyond * profile(distance, ends, profile_value))[
                    window, window
                ].sum()
            )

            if not (held > 0.0 and reaching < 1.0):
                raise PSFStageError(
                    "The window flux of the kernel itself cannot be found at the "
                    f"phase ({_PHASES[i]:+.3f}, {_PHASES[j]:+.3f}): the profile of "
                    "the stars puts all of the window's light beyond the reach. "
                    "Check the profile of the stars and its window.",
                    record=section,
                )

            fluxes[j, i] = held / (1.0 - reaching)
            stars = profile(distance, last, profile_value) * fluxes[j, i]
            blended = (1.0 - core) * kernel + core * (
                (1.0 - beyond) * scaled * kernel + beyond * stars
            )

            if i == _CENTRE and j == _CENTRE:
                added = float((core * beyond * stars)[distance >= reach].sum())
                section["kernel_sum_before_normalisation"] = float(blended.sum())
                raw = profile(distance, last, star_profile.value) * fluxes[j, i]
                section["negative_rings_flux"] = float(
                    (core * beyond * (stars - raw)).sum() / blended.sum()
                )

            result[j, i] = blended / blended.sum()

    section["window_flux"] = {
        "file": file_window,
        "kernel": window_flux,
        "file_share": file_window / window_flux,
        "phases": [float(fluxes.min()), float(fluxes.max())],
        "rule": (
            "the window flux of the kernel itself, F_p = sum_w [(1 - b1) K + b1 (1 "
            "- b2) ratio K] / (1 - sum_w b1 b2 s), s the profile of the stars out "
            "to its last ring, at the zero phase F_0 = sum_w (1 - b1) K / (1 - "
            "sum_w b1 [(1 - b2) ratio_1 K + b2 s]), ratio = F_0 ratio_1; file, the "
            "file's own window flux at the zero phase, and file_share, its share "
            "of F_0: below one when the window reaches beyond the model of the file"
        ),
    }
    section["lowest_ratio_applied"] = (
        None if not np.isfinite(lowest_ratio) else lowest_ratio
    )
    zero = result[_CENTRE, _CENTRE]
    distance = _blend_distance(side, (0.0, 0.0))
    # Beyond this radius the kernel is zero: the profile of the stars ends
    # there, and with a blend at the reach the file ends at the reach. A far
    # wing, which ends the profile at profile_end, continues the kernel.
    outermost = max(last, reach) if blend_at_reach and end is None else None
    section["profile_ends"] = {
        "radius": last,
        "kernel_zero_beyond": outermost,
        "support_share_beyond": (
            None
            if outermost is None
            else float(np.count_nonzero(distance > outermost) / distance.size)
        ),
        "unit": (
            "image pixels; support_share_beyond, the share of the pixels of the "
            "support, at the zero phase, beyond kernel_zero_beyond, where the "
            "kernel is zero: the flux within the support is the flux within that "
            "radius; kernel_zero_beyond and support_share_beyond None when the "
            "file covers the square of the support or a far wing continues the "
            "kernel beyond profile_end"
        ),
    }
    section["stars_flux_beyond_footprint"] = added
    section["encircled_energy"] = {
        f"{limit:g}": float(zero[distance <= limit].sum()) for limit in ENCIRCLED_RADII
    }
    section["unit"] = (
        "pixels for radii; the flux added beyond the reach, in the units of the "
        "converted file's zero phase, of unit sum; negative_rings_flux, the "
        "flux that setting the negative rings of the profile of the stars to "
        "zero adds to the zero phase, as a share of its sum before the final "
        "normalisation; the ratio, its errors and its coefficients, the ratio "
        "of the stars to the file per unit window flux of the kernel, 1 for a "
        "correct file, the errors of the rings at a fixed F_0 and the "
        "covariance of the coefficients propagated through F_0; file_profile, "
        "the file's means over the annuli of the rings, from its 121 phases, "
        "per unit window flux of the kernel"
    )

    return result, section


# --- Step 11: the far wing ----------------------------------------------------------


class _EncircledEnergy:
    """A declared table of encircled energy, as a function of the radius in
    image pixels, its mean over the blend into the far wing, and the surface
    brightness it gives."""

    def __init__(self, table: Mapping[str, Any], scale: float) -> None:
        radius = np.asarray(table["radius_arcsec"], dtype=float)
        energy = np.asarray(table["encircled_energy"], dtype=float)
        self.scale = scale
        self.last = float(radius[-1])
        self.curve = PchipInterpolator(radius, energy, extrapolate=False)
        self.slope = self.curve.derivative()
        self.area = self.curve.antiderivative()

    def at(self, radius: float) -> float:
        """Return the encircled energy within ``radius`` image pixels."""
        return float(self.curve(radius * self.scale))

    def over_blend(self, start: float) -> float:
        """Return ``<EE>``, the mean of the encircled energy over the blend
        into a far wing that starts at ``start`` image pixels.

        ``<EE> = (A(r_far s) - A((r_far - w) s)) / (w s)``, ``r_far =
        start``, ``w`` the width of the blend, :data:`FAR_WING_BLEND`, ``s``
        the pixel scale of the image in arcsec per pixel and ``A`` the
        antiderivative of the same interpolation in arcsec. Since ``2 pi d
        S(d) = EE'(d)`` and the blend ``b`` rises linearly from 0 at ``r_far -
        w`` to 1 at ``r_far``, the integral of ``b S`` over the disc of
        ``r_far`` is, by parts, ``EE(r_far) - <EE>``.
        """
        low = (start - FAR_WING_BLEND) * self.scale
        high = start * self.scale

        return float(
            (self.area(high) - self.area(low)) / (FAR_WING_BLEND * self.scale)
        )

    def surface(self, distance: FloatArray, start: float) -> FloatArray:
        """Return ``S(d) = EE'(d) / (2 pi d)`` per square pixel.

        ``EE'`` is the derivative of the monotone interpolation with respect
        to the radius in image pixels. ``S`` is evaluated where the blend
        into the far wing has begun, ``d > start - FAR_WING_BLEND``, and is
        zero elsewhere and beyond the last radius of the table. ``EE'`` of a
        non-decreasing table is non-negative; the rounding of its evaluation
        is set to zero.
        """
        surface = np.zeros_like(distance)
        arcsec = distance * self.scale
        used = (distance > start - FAR_WING_BLEND) & (arcsec <= self.last)
        slope = np.maximum(self.slope(arcsec[used]), 0.0) * self.scale
        surface[used] = slope / (2.0 * np.pi * distance[used])

        return surface


def _far_wing_phase(
    kernel: FloatArray,
    distance: FloatArray,
    energy: _EncircledEnergy,
    start: float,
    over_blend: float,
    label: str,
) -> tuple[FloatArray, float, FloatArray]:
    """Return one phase with the far wing, before its normalisation, with its
    ``alpha`` and the far wing ``S``.

    ``K = alpha (1 - b) K_in + b S``, ``b`` the blend into the far wing, and
    ``alpha = <EE> / sum (1 - b) K_in`` over the support, ``<EE>`` the mean of
    the encircled energy over the blend (:meth:`_EncircledEnergy.over_blend`).
    The integral of ``b S`` over the disc of ``r_far`` is ``EE(r_far) -
    <EE>``, so ``K`` holds ``EE(r_far)`` of the flux in the reference aperture
    within ``r_far`` in the continuum, not counted on the pixel centres of
    that disc, whose number changes with the phase. A scale of ``K_in`` does
    not change ``K``.
    """
    blend = np.clip((distance - (start - FAR_WING_BLEND)) / FAR_WING_BLEND, 0.0, 1.0)
    surface = energy.surface(distance, start)
    held = float(((1.0 - blend) * kernel).sum())

    if not held > 0.0:
        raise PSFStageError(
            f"The kernel holds no light inside the start of the far wing, "
            f"{start:g} px, with the weight 1 - b of the blend into it: {label} "
            "cannot be joined to it, since alpha scales that light to the mean "
            "encircled energy over the blend. Check the file and its reach.",
            record={"table": label, "start": start, "kernel_inside": held},
        )

    alpha = over_blend / held

    if not alpha > 0.0:
        raise PSFStageError(
            f"The mean encircled energy of {label} over the blend into the far "
            f"wing, from {start - FAR_WING_BLEND:g} to {start:g} px, is "
            f"{over_blend:.4e}, not positive: alpha, that mean over the light of "
            "the kernel inside the start, would not be positive, and the far wing "
            "cannot be joined to the kernel there. Check the table and its pixel "
            "scale.",
            record={
                "table": label,
                "start": start,
                "kernel_inside": held,
                "encircled_energy_over_blend": (
                    over_blend if math.isfinite(over_blend) else None
                ),
            },
        )

    return alpha * (1.0 - blend) * kernel + blend * surface, alpha, surface


def _with_far_wing(
    cube: FloatArray, far_wing: Mapping[str, Any], *, scale: float
) -> tuple[FloatArray, dict[str, Any]]:
    """Add a declared far wing to every phase of the cube after the wings of
    the stars, and return the cube, every phase of unit sum, with its record.

    The rule is :func:`rule` ``["far_wing"]``. The amplitudes are compared on
    the ring ``|d - r_far| <= FAR_WING_RING`` of the zero phase; the
    alternative table, when declared, is built at every phase in the same way
    and only its numbers and the SHA-256 of its cube, ``cube_sha256``, are
    kept: the same declaration with the two tables swapped makes that cube.
    """
    side = cube.shape[-1]
    start = float(far_wing["start_px"])
    tables = {"main": far_wing}
    labels = {
        "main": "the table of the far wing",
        "alternative": "the alternative table of the far wing",
    }

    if far_wing["alternative"] is not None:
        tables["alternative"] = far_wing["alternative"]

    built: dict[str, dict[str, Any]] = {}
    result = np.empty_like(cube)

    for name, table in tables.items():
        energy = _EncircledEnergy(table, scale)
        held_at_start = energy.at(start)
        over_blend = energy.over_blend(start)
        alphas = np.empty((_FACTOR, _FACTOR))
        factors = np.empty((_FACTOR, _FACTOR))
        # The cube of the table, made in the same way for both; that of the
        # alternative is kept only by its digest.
        made = result if name == "main" else np.empty_like(cube)

        for j in range(_FACTOR):
            for i in range(_FACTOR):
                distance = _blend_distance(side, (_PHASES[i], _PHASES[j]))
                kernel, alpha, surface = _far_wing_phase(
                    cube[j, i], distance, energy, start, over_blend, labels[name]
                )
                alphas[j, i] = alpha
                factors[j, i] = kernel.sum()
                made[j, i] = kernel / factors[j, i]

                if i == _CENTRE and j == _CENTRE:
                    ring = np.abs(distance - start) <= FAR_WING_RING
                    inner = float((alpha * cube[j, i])[ring].mean())
                    far = float(surface[ring].mean())
                    zero = kernel / factors[j, i]
                    encircled = {
                        f"{limit:g}": float(zero[distance <= limit].sum())
                        for limit in ENCIRCLED_RADII
                    }

        built[name] = {
            "source": table["source"],
            "encircled_energy_at_start": held_at_start,
            "encircled_energy_over_blend": over_blend,
            "alpha": {
                "zero_phase": float(alphas[_CENTRE, _CENTRE]),
                "smallest": float(alphas.min()),
                "largest": float(alphas.max()),
            },
            "amplitudes": {
                "inner": inner,
                "far": far,
                "ring": [start - FAR_WING_RING, start + FAR_WING_RING],
            },
            "mismatch": inner / far - 1.0 if far > 0.0 else None,
            "factor": {
                "zero_phase": float(factors[_CENTRE, _CENTRE]),
                "smallest": float(factors.min()),
                "largest": float(factors.max()),
            },
            "encircled_energy": encircled,
        }

        if name == "alternative":
            built[name]["cube_sha256"] = array_sha256(made)

    main = built["main"]
    section = {
        "declaration": _plain(far_wing),
        "start": start,
        "image_pixel_scale": scale,
        "blend": {
            "start": start - FAR_WING_BLEND,
            "width": FAR_WING_BLEND,
            "distance": "|k + p|, from the centre of the PSF",
        },
        **main,
        "mismatch_limit": FAR_WING_MISMATCH_LIMIT,
        "light_beyond_support": 1.0 - main["factor"]["zero_phase"],
        "alternative": built.get("alternative"),
        "unit": (
            "image pixels for radii; alpha, the factors, the light beyond the "
            "support, the encircled energy at the start and its mean over the "
            "blend, from which alpha follows, as shares of the flux in the "
            "reference aperture; the amplitudes as shares of it per square "
            "pixel; mismatch, the inner amplitude over the far one minus one, "
            "None where the far wing holds no light; encircled_energy, of the "
            "zero phase after its normalisation to unit sum, as shares of the "
            "flux within the support"
        ),
    }

    return result, section


def _far_wing_warnings(
    record: dict[str, Any],
    warnings: list[str],
    limitations: list[dict[str, Any]],
) -> None:
    """Warn when the far wing and the kernel inside it disagree at its start,
    and when the light beyond the support exceeds :data:`MISSING_LIGHT_LIMIT`.
    """
    section = record["far_wing"]
    start = section["start"]
    mismatch = section["mismatch"]

    if mismatch is None:
        warnings.append(
            f"The far wing holds no light at its start, {start:g} px: its table is "
            "flat there, so the kernel inside it and the far wing cannot be "
            "compared. Check the table and its pixel scale."
        )
    elif abs(mismatch) > FAR_WING_MISMATCH_LIMIT:
        warnings.append(
            f"At the start of the far wing, {start:g} px, the surface brightness "
            f"of the kernel inside it is {1.0 + mismatch:.3f} times that of the far "
            f"wing, a mismatch of {mismatch:+.3f}, beyond "
            f"{FAR_WING_MISMATCH_LIMIT:g}: the table of the encircled energy and "
            "the kernel inside its start disagree there. Check the table, its "
            "pixel scale and the profile of the stars."
        )

    beyond = section["light_beyond_support"]

    if beyond <= MISSING_LIGHT_LIMIT:
        return

    side = record["support"]["side"]
    factor = section["factor"]["zero_phase"]
    limitations.append(
        {
            "declaration": None,
            "reason": "light beyond the support",
            "far_wing_factor": factor,
            "light_beyond_support": beyond,
            "limit": MISSING_LIGHT_LIMIT,
        }
    )
    warnings.append(
        f"The light beyond the support of {side} px, one minus the share "
        f"{factor:.5f} of the flux in the reference aperture of the far wing that "
        f"the support holds, is {beyond:.2e}, more than {MISSING_LIGHT_LIMIT:g}; "
        "the normalisation of each phase to unit sum over the support spreads it "
        "over the kernel."
    )


def _flux_convention(
    declarations: PSFFile, far_wing: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Return the flux convention of a product of the route.

    Every form holds the keys of
    :data:`~baymorph.preparation.psf.product.FLUX_WITHIN_SUPPORT`. With a far
    wing, its reference aperture, the source of its table, its share of the
    flux of that aperture within the support at the zero phase, ``factor``,
    that of its alternative table, ``factor_alternative``, and how ``factor``
    is applied, :data:`FLUX_APPLIED`, ``declared`` false; with a declared
    :attr:`PSFFile.flux_reference`, its aperture, its source and its share
    within the support as ``factor``, applied in the same way, without an
    alternative, ``declared`` true; and otherwise
    :data:`~baymorph.preparation.psf.product.FLUX_WITHIN_SUPPORT`, ``factor``
    None.
    """
    if far_wing is not None:
        alternative = far_wing["alternative"]

        return {
            "reference_aperture_arcsec": declarations.far_wing["normalised_at_arcsec"],
            "source": declarations.far_wing["source"],
            "factor": far_wing["factor"]["zero_phase"],
            "factor_alternative": (
                None if alternative is None else alternative["factor"]["zero_phase"]
            ),
            "applied": FLUX_APPLIED,
            "declared": False,
        }

    reference = declarations.flux_reference

    if reference is not None:
        return {
            "reference_aperture_arcsec": reference["aperture_arcsec"],
            "source": reference["source"],
            "factor": reference["share_within_support"],
            "factor_alternative": None,
            "applied": FLUX_APPLIED,
            "declared": True,
        }

    return dict(FLUX_WITHIN_SUPPORT)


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


def _text(name: str, value: Any) -> str:
    """Return a validated text that is not empty."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str; got {type(value).__name__}.")

    if not value.strip():
        raise ValueError(f"{name} must not be empty.")

    return value


def _fields(
    name: str,
    value: Mapping[str, Any],
    required: tuple[str, ...],
    optional: tuple[str, ...] = (),
) -> None:
    """Check that a mapping holds every required field and no unknown one."""
    keys = list(value)
    missing = [key for key in required if key not in value]
    unknown = sorted(
        str(key) for key in keys if key not in required and key not in optional
    )

    if missing:
        raise ValueError(
            f"{name} lacks the fields {missing}; it needs {list(required)}."
        )

    if unknown:
        raise ValueError(
            f"{name} holds unknown fields {unknown}; its fields are "
            f"{[*required, *optional]}."
        )


def _numbers(name: str, value: Any) -> tuple[float, ...]:
    """Return a validated sequence of finite numbers as a tuple."""
    if isinstance(value, (str, bytes)) or not isinstance(
        value, (Sequence, np.ndarray)
    ):
        raise TypeError(f"{name} must be a sequence of numbers.")

    return tuple(_finite(f"{name}[{index}]", item) for index, item in enumerate(value))


def _encircled_table(name: str, value: Mapping[str, Any]) -> dict[str, Any]:
    """Return a validated table of encircled energy: its radii, its values,
    the radius where it is normalised and its source."""
    radius = _numbers(f"{name}.radius_arcsec", value["radius_arcsec"])
    energy = _numbers(f"{name}.encircled_energy", value["encircled_energy"])

    if len(radius) < 2:
        raise ValueError(
            f"{name}.radius_arcsec must hold at least two radii; got {len(radius)}."
        )

    if len(energy) != len(radius):
        raise ValueError(
            f"{name}.encircled_energy holds {len(energy)} values for "
            f"{len(radius)} radii."
        )

    if radius[0] <= 0.0 or any(b <= a for a, b in zip(radius, radius[1:])):
        raise ValueError(
            f"{name}.radius_arcsec must be positive and increase strictly; got "
            f"{list(radius)}."
        )

    if any(not 0.0 < item <= 1.0 for item in energy):
        raise ValueError(
            f"{name}.encircled_energy must lie in (0, 1], a share of the flux in "
            f"the reference aperture; got {list(energy)}."
        )

    if any(b < a for a, b in zip(energy, energy[1:])):
        raise ValueError(
            f"{name}.encircled_energy must not decrease with the radius; got "
            f"{list(energy)}."
        )

    normalised = _positive(
        f"{name}.normalised_at_arcsec", value["normalised_at_arcsec"]
    )

    if normalised not in radius or energy[radius.index(normalised)] != 1.0:
        raise ValueError(
            f"{name}.normalised_at_arcsec, {normalised:g} arcsec, must be a radius "
            "of the table where its encircled energy is exactly 1: the table is "
            "the share of the flux in that aperture, the reference aperture of "
            "the zero point."
        )

    return {
        "radius_arcsec": radius,
        "encircled_energy": energy,
        "normalised_at_arcsec": normalised,
        "source": _text(f"{name}.source", value["source"]),
    }


def _far_wing_declaration(value: Any) -> Mapping[str, Any]:
    """Return a validated, read-only declaration of a far wing."""
    name = "PSFFile.far_wing"

    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping; got {type(value).__name__}.")

    _fields(
        name, value, FAR_WING_FIELDS, optional=("alternative", "wavelength_reason")
    )
    table = _encircled_table(name, value)
    wavelength = value["wavelength_nm"]
    reason = value.get("wavelength_reason")

    if wavelength is not None:
        wavelength = _positive(f"{name}.wavelength_nm", wavelength)

        if reason is not None:
            raise ValueError(
                f"{name}.wavelength_reason says why no wavelength is given; "
                f"{name}.wavelength_nm is given, {wavelength:g} nm. Declare one "
                "of them."
            )
    elif reason is None:
        raise ValueError(
            f"{name}.wavelength_nm is None without a wavelength_reason: the "
            "encircled energy of a table depends on the wavelength, so give the "
            "effective wavelength the table is used for, or say why it is not "
            "given."
        )
    else:
        reason = _text(f"{name}.wavelength_reason", reason)

    alternative = value.get("alternative")

    if alternative is not None:
        if not isinstance(alternative, Mapping):
            raise TypeError(
                f"{name}.alternative must be a mapping or None; got "
                f"{type(alternative).__name__}."
            )

        _fields(f"{name}.alternative", alternative, FAR_WING_TABLE_FIELDS)
        other = _encircled_table(f"{name}.alternative", alternative)

        if other["normalised_at_arcsec"] != table["normalised_at_arcsec"]:
            raise ValueError(
                f"{name}.alternative is normalised at "
                f"{other['normalised_at_arcsec']:g} arcsec and the far wing at "
                f"{table['normalised_at_arcsec']:g} arcsec: both tables must refer "
                "to the same reference aperture, so that their shares of its flux "
                "within the support compare."
            )

        alternative = MappingProxyType(other)

    return MappingProxyType(
        {
            **table,
            "wavelength_nm": wavelength,
            "wavelength_reason": reason,
            "start_px": _positive(f"{name}.start_px", value["start_px"]),
            "alternative": alternative,
        }
    )


def _flux_reference(value: Any) -> Mapping[str, Any]:
    """Return a validated, read-only reference aperture of the flux."""
    name = "PSFFile.flux_reference"

    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping; got {type(value).__name__}.")

    _fields(name, value, FLUX_REFERENCE_FIELDS)
    share = _finite(f"{name}.share_within_support", value["share_within_support"])

    if not 0.0 < share <= 1.0:
        raise ValueError(
            f"{name}.share_within_support must lie in (0, 1], the share of the "
            f"flux in the reference aperture that falls within the support; got "
            f"{share!r}."
        )

    return MappingProxyType(
        {
            "aperture_arcsec": _positive(
                f"{name}.aperture_arcsec", value["aperture_arcsec"]
            ),
            "share_within_support": share,
            "source": _text(f"{name}.source", value["source"]),
        }
    )


def _plain(value: Any) -> Any:
    """Return a declaration as plain JSON-compatible data: mappings as dicts,
    tuples as lists."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}

    if isinstance(value, tuple):
        return [_plain(item) for item in value]

    return value


__all__ = [
    "CLIPPED_LIMIT",
    "CONVERSION_PADDING",
    "DRIZZLE_KERNEL_CONVENTION",
    "DRIZZLE_KERNEL_RESPONSES",
    "ENCIRCLED_RADII",
    "FAR_WING_BLEND",
    "FAR_WING_FIELDS",
    "FAR_WING_MISMATCH_LIMIT",
    "FAR_WING_RING",
    "FAR_WING_TABLE_FIELDS",
    "FLUX_APPLIED",
    "FLUX_REFERENCE_FIELDS",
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
