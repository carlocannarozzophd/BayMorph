"""The routes to the effective gain of an image, and the record of one route.

The noise model of the likelihood gives each pixel the variance
``s**2 + max(m, 0) / g``: ``s`` is the scale of the noise of the sky, ``m``
the source part of the model and ``g`` the effective gain, the inverse of the
variance per unit signal of the source, in the units of the image. The gain
is never a parameter of the fit; the preparation finds it from every route
that the image allows and compares them.

This module holds :class:`GainRoute`, the record of one route, which the gain
stage (:mod:`baymorph.preparation.gain`) compares, and the routes that read
the gain from what a product records about the exposures it was made from.

Those routes are :func:`drizzle_gain`, for HST images drizzled from
calibrated exposures in electrons, with the separable model of the drizzle,
:func:`drizzle_resampling_factor`, and the reading of the drizzle keywords,
:func:`read_drizzle_header`; :func:`jwst_resample_gain`, the formula of a
resampled JWST image; :func:`coadd_gain`, for coadds whose exposures a table
of the Legacy Surveys lists; and :func:`sdss_frame_gain`, for the corrected
frames of the SDSS. Each function cites the public documentation it follows.
The systematic uncertainty of each route is one module constant, stated, not
measured: images of known gain are to measure it.

The drizzle route also computes witnesses of its own value, which check the
gain from below and bound it from above; a gain beyond either by more than
three combined standard deviations, of the route and of the witness itself,
does not vote.
"""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from types import MappingProxyType
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from numpy.typing import NDArray
from scipy.ndimage import median_filter

from baymorph.core.correlated_noise import (
    CORRELATION_MAX_LAG,
    MINIMUM_SKY_PAIRS,
    masked_sky_correlation,
)
from baymorph.core.effective_gain import SKY_LEVEL_GUARD
from baymorph.preparation.header import read_celestial_wcs, read_pixel_scales
from baymorph.preparation.noise import (
    PLATEAU_LAGS,
    STABILITY_LAG,
    kernel_amplitude,
    plateau_statistic,
    short_lag_sum,
    simulation_side,
    stationary_replicas,
)
from baymorph.stats.robust import robust_sigma

ROUTE_NAMES = (
    "native_frame",
    "drizzle",
    "jwst_resample",
    "coadd",
    "measured",
    "sky_level",
    "measured_sky",
)
"""The routes to the effective gain, in their order of preference.

When the routes that vote agree, the gain is the value of the first of them
in this order: a formula of the native frame, then the formulas of a
resampled product (a drizzled image, a resampled JWST image, a coadd of
exposures), then the gain measured from the photon noise of sources, then the
witnesses from a sky level. A gain that the user declares settles the
comparison without being a route: ``"declared"`` is its label, never the name
of a route."""

ROUTE_RANKING = ROUTE_NAMES
"""The order of preference of the routes, :data:`ROUTE_NAMES`."""

VOTING_SIGMA = 0.05
"""Largest standard deviation of ``ln g`` with which a route votes."""

VETO_RULES = ("two_sided", "lower_bound", "upper_bound", "none")
"""How the value of a route that applies but does not vote can stop a gain.

``two_sided``: the value is an estimate of the gain, and a gain that differs
from it by more than three combined standard deviations is stopped.
``lower_bound``: the value bounds the gain from below, as the gain from a sky
level does when part of the variance of the sky is not the Poisson noise of
its level, and only a gain below it by more than three combined standard
deviations is stopped. ``upper_bound``: the reverse. ``none``: the route
never stops a gain, as when its own checks found its value suspect.

The formula routes of this module set ``two_sided`` when they vote, or when
they do not vote only because their sigma exceeds :data:`VOTING_SIGMA`, and
``none`` when one of their own checks failed. The gain stage compares the
routes and applies the rule."""


def _json_mapping(value: Any, name: str) -> Mapping[str, Any]:
    """Return a read-only copy of ``value``, or raise unless JSON-serializable.

    The copy is made through JSON, so that no list or mapping nested in the
    value can be changed through the caller's references afterwards.
    """
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, not {type(value).__name__}.")

    try:
        mapping = json.loads(json.dumps(dict(value), allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{name} must hold JSON-serializable values without NaN or infinity: "
            f"{error}."
        ) from error

    return MappingProxyType(mapping)


@dataclass(frozen=True)
class GainRoute:
    """One route to the effective gain of an image.

    Parameters
    ----------
    name : str
        The route, one of :data:`ROUTE_NAMES`.
    applicable : bool
        Whether the route applies to the image. A route that does not apply
        has no value and says why in ``reason``.
    value : float or None
        The effective gain in the units of the image: the inverse of the
        variance per unit signal of the source. None when the route does not
        apply.
    sigma : float or None
        The standard deviation of ``ln g``: the relative uncertainty of the
        value, with the systematic part the route states. None when the route
        does not apply.
    voting : bool
        Whether the route votes when the routes are compared. A route that
        applies but does not vote is a witness; ``reason`` says why.
    veto : str, default="two_sided"
        How the value of the route can stop a gain when the route is a
        witness, one of :data:`VETO_RULES`. It has no effect while the route
        does not apply.
    reason : str
        Why the route does not apply or does not vote; empty otherwise.
    inputs : Mapping
        The numbers, keywords and declarations the route used,
        JSON-serializable. The route keeps a copy made through JSON, so that
        nothing the caller still holds can change it.
    witnesses : Mapping
        Values the route computed as checks of its own, JSON-serializable,
        kept as a copy in the same way.
    notes : tuple of str
        What the route records for the user to check.

    Raises
    ------
    TypeError
        If ``applicable``, ``voting``, ``reason``, ``veto`` or a note has the
        wrong type, the value or the sigma of a route that applies is not a
        real number, or a mapping is not a mapping.
    ValueError
        If the name is not one of :data:`ROUTE_NAMES`, the veto rule is not
        one of :data:`VETO_RULES`, the value or the sigma contradicts
        whether the route applies, a reason is missing, or a mapping is not
        JSON-serializable.
    """

    name: str
    applicable: bool
    value: float | None
    sigma: float | None
    voting: bool
    veto: str = "two_sided"
    reason: str = ""
    inputs: Mapping[str, Any] = field(default_factory=dict)
    witnesses: Mapping[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the record and freeze its mappings."""
        if self.name == "declared":
            raise ValueError(
                "'declared' is the label of a declared gain, not a route: give a "
                'declared gain as the declaration of the comparison, {"gain": '
                'value, "reason": text}, or declare a route that applies.'
            )

        if self.name not in ROUTE_NAMES:
            raise ValueError(
                f"Unknown route to the effective gain {self.name!r}; expected one "
                f"of {', '.join(ROUTE_NAMES)}."
            )

        if not isinstance(self.applicable, bool) or not isinstance(self.voting, bool):
            raise TypeError("applicable and voting must be booleans.")

        if not isinstance(self.reason, str):
            raise TypeError("reason must be a string.")

        if not isinstance(self.veto, str):
            raise TypeError(
                f"The veto rule of the route {self.name!r} must be a string, one of "
                f"{', '.join(VETO_RULES)}, not {type(self.veto).__name__}."
            )

        if self.veto not in VETO_RULES:
            raise ValueError(
                f"Unknown veto rule {self.veto!r} of the route {self.name!r}; "
                f"expected one of {', '.join(VETO_RULES)}."
            )

        if self.applicable:
            for name, number in (("value", self.value), ("sigma", self.sigma)):
                if number is None:
                    raise ValueError(
                        f"The route {self.name!r} applies, so its {name} must be a "
                        "real number, not None."
                    )

                if not isinstance(number, Real) or isinstance(number, bool):
                    raise TypeError(
                        f"The route {self.name!r} applies, so its {name} must be a "
                        f"real number, not {type(number).__name__}."
                    )

                if not math.isfinite(float(number)):
                    raise ValueError(
                        f"The {name} of the route {self.name!r} must be finite."
                    )

            if not float(self.value) > 0.0:
                raise ValueError(
                    f"The effective gain of the route {self.name!r} must be "
                    f"positive, not {float(self.value):.6g}."
                )

            if float(self.sigma) < 0.0:
                raise ValueError(
                    f"The sigma of the route {self.name!r} must not be negative."
                )

            object.__setattr__(self, "value", float(self.value))
            object.__setattr__(self, "sigma", float(self.sigma))
        else:
            if self.value is not None or self.sigma is not None:
                raise ValueError(
                    f"The route {self.name!r} does not apply, so it has no value "
                    "and no sigma."
                )

            if self.voting:
                raise ValueError(
                    f"The route {self.name!r} does not apply, so it cannot vote."
                )

            if not self.reason:
                raise ValueError(
                    f"The route {self.name!r} does not apply: its reason must say "
                    "why."
                )

        if self.applicable and not self.voting and not self.reason:
            raise ValueError(
                f"The route {self.name!r} applies but does not vote: its reason "
                "must say why."
            )

        notes = tuple(self.notes)

        if not all(isinstance(note, str) for note in notes):
            raise TypeError("notes must be strings.")

        object.__setattr__(self, "inputs", _json_mapping(self.inputs, "inputs"))
        object.__setattr__(
            self, "witnesses", _json_mapping(self.witnesses, "witnesses")
        )
        object.__setattr__(self, "notes", notes)

    def record(self) -> dict[str, Any]:
        """Return the route as a JSON-serializable mapping.

        The mappings are deep copies: changing the record never changes the
        route.
        """
        return {
            "name": self.name,
            "applicable": self.applicable,
            "value": self.value,
            "sigma": self.sigma,
            "voting": self.voting,
            "veto": self.veto,
            "reason": self.reason,
            "inputs": copy.deepcopy(dict(self.inputs)),
            "witnesses": copy.deepcopy(dict(self.witnesses)),
            "notes": list(self.notes),
        }


FloatArray = NDArray[np.float64]

DRIZZLE_KERNELS = ("square", "gaussian")
"""The drizzle kernels that the separable model of the drizzle represents."""

GAUSSIAN_FWHM_PER_SIGMA = 2.3548
"""Ratio of the full width at half maximum of a Gaussian to its standard
deviation, as the drizzle code writes it."""

GAUSSIAN_BOX_SIGMAS = 2.5
"""Half-width of the box of output pixels that one input pixel reaches with
the Gaussian drizzle kernel, in standard deviations of the kernel."""

GAUSSIAN_BOX_MINIMUM = 1.2
"""Smallest half-width of that box, in input pixels."""

DRIZZLE_INTERIOR_PIXELS = 256
"""Side, in output pixels, of the square of the model grid on which the
correlation and the variance of the drizzled noise are averaged."""

DRIZZLE_REPLICAS = 32
"""Number of random dither patterns that :func:`drizzle_resampling_factor`
draws by default."""

DRIZZLE_MINIMUM_REPLICAS = 8
"""Fewest dither patterns from which the spread of the resampling factor is
taken."""

DRIZZLE_SEED = 2357
"""Seed of the random dither patterns of :func:`drizzle_resampling_factor`."""

DRIZZLE_SYSTEMATIC = 0.03
"""Systematic standard deviation of ``ln g`` of the drizzle route: stated, not
measured.

A choice, until drizzled images of known gain measure it. The separable model
takes one scale ratio, input and output grids without rotation, exposures of
equal weight and random dithers; 3 per cent stands for the rotation of real
exposures and for the departure of their dither pattern from random dithers.
The sigma of the route adds to it the spread of the factor over random
dithers, so the dither pattern may be counted twice, which errs towards
fewer votes. In the model itself, a scale ratio
off by 1.5 per cent changes the resampling factor by 2.4 to 2.9 per cent, and
weights unequal by a factor of two between exposures change it by up to 1.3
per cent.

It does not cover the variation of the pixel area across a distorted camera,
"The pixel area ranges from 0.88 to 1.06 times the central value" for the
ACS/WFC (ACS Instrument Handbook, section 10.4,
https://hst-docs.stsci.edu/acsihb/chapter-10-imaging-reference-material/10-4-geometric-distortion-in-acs).
For the square kernel the factor follows the local scale, from 8 to 9 per
cent below to 4 per cent above its nominal value over that range (pixfrac
0.8 and 1.0, area relative to 0.05 x 0.05 arcsec; computed with
:func:`drizzle_resampling_factor`), and the caller gives the local scale; for
the Gaussian kernel the caller gives the nominal scale, and the local spacing
moves the factor by 1.1 per cent below to 0.6 per cent above, which the 3 per
cent covers (computed for a pixfrac of 0.8, four exposures and output pixels
of 0.03 arcsec)."""

EXPOSURE_DEFICIT_REFUSAL = 0.5
"""Without a context map, the drizzle route does not apply when the weight at
the target counts more than this many exposures fewer than the header lists:
a choice. A target that one exposure fewer covers reads about ``N - 1``
exposures, and counting the ``N`` of the header would make its gain high by
``N / (N - 1)``."""

EXPOSURE_EXCESS_NOTE = 0.5
"""Without a context map, the drizzle route adds a note when the weight at the
target counts more than this many exposures beyond those the header lists:
the mode of the weights may then not be the full depth. A choice."""

EXPOSURE_SPREAD_NOTE = 0.10
"""Flux-weighted relative spread of the exposure time over the fit region
above which the drizzle route adds a note: a choice.

Without a context map the spread is read on the weight map median-filtered
over blocks of :data:`WEIGHT_BLOCK_PIXELS`, so that the pattern of the weights
from pixel to pixel and thin lines of low weight, which change the sky scale
and the gain of their pixels alike, do not count as exposure time. The
spread of the raw weights is recorded apart, with a note above
:data:`WEIGHT_STRUCTURE_NOTE`."""

WEIGHT_STRUCTURE_NOTE = 0.20
"""Flux-weighted relative standard deviation of the raw weight map over the fit
region above which the drizzle route adds a note on the structure of the
weights: a choice. Four random dithers at a pixfrac of 0.8 alone give a
coefficient of variation of 10 to 12 per cent (computed with drizzlepac's
``tdriz``)."""

WEIGHT_BLOCK_PIXELS = 21
"""Side, in pixels, of the block about the target in which the median of the
positive weights is the weight at the target, and over which the bit of an
exposure in the context map tells whether it covers the target; also the side
of the median filter of the weight map whose spread over the fit region is
the spread of the exposure time."""

WEIGHT_DEPTH_BOX_PIXELS = 801
"""Side, in pixels, of the box about the target, clipped to the array, in
which the mode of the positive weights is the local full depth of the
drizzle: a choice, 400 pixels on each side of the target, so that the depth
of other pointings or of distant parts of a mosaic does not set it."""

CONTEXT_COVERAGE_SHARE = 0.5
"""An exposure covers the target when the bit of one of its inputs is set in
the context map over more than this share of the block of
:data:`WEIGHT_BLOCK_PIXELS` about the target: a choice, so that a masked line
through the target pixel does not drop an exposure that covers the pixels
about it."""

INVERSE_VARIANCE_RANGE = (0.67, 1.5)
"""Range of ``F_w / K_res`` within which the drizzle route reads the weight
map as an inverse variance of the image, whose weight factor ``F_w`` is then
the lower witness of the gain: ``F_w`` estimates the resampling factor within
a few per cent when the weights hold every term of the noise of the sky, lies
above it when the coverage of the exposures is uneven, and bounds it from
below only when the weights leave terms of the noise out. Outside the range,
the weight map is read as a map of exposure time, which serves the coverage
only. A choice."""

ERROR_WEIGHT_SHARE = 0.01
"""Share of the brightest pixels of the fit region whose median weight the
test of error weights reads: a choice."""

ERROR_WEIGHT_MINIMUM_PIXELS = 25
"""Fewest brightest pixels that the test of error weights reads: a choice. In
a fit region of fewer pixels the test is not decisive."""

ERROR_WEIGHT_SKY_SCALES = 10.0
"""The test of error weights is decisive only when each of the brightest
pixels lies above the sky level by more than this many sky scales: a
choice."""

ERROR_WEIGHT_DEPTH = 0.5
"""The drizzle route does not apply when the median weight of the brightest
pixels of the fit region is below this share of the local full depth, as when
the weights hold the noise of the source: a choice."""

BRACKET_SIGMAS = 3.0
"""A drizzled gain below its lower witness, or above its upper witness, by
more than this many combined standard deviations does not vote: a choice. The
combined sigma of a side is ``hypot(sigma, sigma_w)``, of the sigma of the
route and of the scatter ``sigma_w`` of the witness of that side over
:data:`WITNESS_SKIES` simulated skies."""

BRACKET_WIDTH_NOTE = 0.10
"""The drizzle route adds a note when a witness of its gain lies farther than
``ln(1 + BRACKET_WIDTH_NOTE)`` from the gain, or is missing: a choice."""

SKY_KERNEL_MINIMUM_PIXELS = 10_000
"""Fewest pixels of the sky region on which the drizzle route computes its sky
kernel witness, the upper side of its bracket: a choice. The bracket judges
the witness with the combined sigma, which holds the scatter of the witness
itself, so a small sky makes the check loose rather than wrong. The scatter
of the witness, the standard deviation of ``ln K_sky``, is 10.2, 5.1 and 2.5
per cent at 2 500, 10 000 and 40 000 pixels on skies of noise resampled by a
3 x 3 filter (computed on 5 000 simulated skies of each size); that of
``ln(K_sky / (g / T))``, ``g`` the true gain, is 4.6 to 5.1, 3.3 to 3.6 and
2.3 to 2.7 per cent at 10 203, 20 304 and 40 379 pixels on skies drizzled
with drizzlepac's ``tdriz`` from four exposures with random dithers
(computed on 195 to 200 skies for each of three kernels). With the route
sigma of 3.84 per cent of the Gaussian kernel at a pixfrac of 0.8, a scale
ratio of 0.6 and four exposures, three combined sigma let a gain pass up to
39 per cent above the witness at 2 500 pixels, against 21 per cent at
10 000 pixels and 15 per cent at 40 000 (computed from the scatter on the
3 x 3 filter): on fewer pixels the witness would hardly bound the gain."""

WITNESS_SKIES = 50
"""Number of simulated skies over which the drizzle route takes the scatter of
each witness of its bracket, the standard deviation of ``ln`` of the witness:
a choice. A standard deviation from 50 normal draws has a relative standard
error of 10.1 per cent (``sqrt(1 - c4**2) / c4``, ``c4`` the ratio of the
mean of the sample standard deviation of 50 draws to the true one;
computed). With both sides judged, the scatter costs about 8 to 10
microseconds per pixel of the bounding box of the sky region: 0.7, 3.2 and
7.9 seconds on boxes of 300 x 300, 600 x 600 and 900 x 900 pixels (computed
on one thread)."""

WITNESS_SEED = 161_803
"""Seed of the simulated skies of the scatter of the witnesses, the default of
``witness_seed`` of :func:`drizzle_gain`."""

EMBEDDING_CLIPPING_NOTE = 0.05
"""The drizzle route adds a note when the circulant embedding of the simulated
skies of the scatter of its witnesses sets so many negative eigenvalues to
zero that it raises the variance of those skies, 1 for the measured
correlation, by more than this share: those skies then do not have the
measured correlation, and the scatter taken from them is uncertain. A choice,
above the clipping of usable skies: on skies drizzled with drizzlepac's
``tdriz`` from four exposures with random dithers, in ten configurations, the
clipping raised the variance by 0.4 to 3.0 per cent on rings of sky 9 pixels
wide, of 2 520 pixels, and by at most 0.07 per cent on rings of 10 203 to
40 379 pixels; on a frame of sky 2 pixels wide in a synthetic image of
correlated noise, with as few as 4 pixel pairs at some lag up to 8, it set
43 per cent of the eigenvalues to zero and tripled the variance
(computed)."""

WEIGHT_MODE_BIN = 0.01
"""Width of the bins of the histogram of the weights, as a fraction of the
median of the positive weights."""

WEIGHT_MODE_RANGE = 4.0
"""Upper end of the histogram of the weights, as a multiple of the median of
the positive weights."""

WEIGHT_MODE_SMOOTHING = 3
"""Number of bins of the running mean applied to that histogram."""

WCS_SCALE_TOLERANCE = 0.01
"""Largest relative difference between the declared output pixel scale and
the pixel scale of the WCS of the header."""

LOCAL_SCALE_RANGE = 0.07
"""Largest relative difference between the nominal scale ratio of D###WTSC
and the declared ratio that the drizzle route calls expected with the square
kernel, which takes the local input scale: a choice, above the 6.2 per cent
of the ACS/WFC (the square root of 0.88, ACS Instrument Handbook, section
10.4)."""

ELECTRON_DETECTORS = (("ACS", "WFC"), ("WFC3", "UVIS"))
"""The instruments and detectors, as INSTRUME and DETECTOR write them, whose
calibrated flt and flc exposures are in electrons."""

DRIZZLE_INPUT_KEYWORDS = ("DATA", "DEXP", "KERN", "PIXF", "INUN", "OUUN")
"""The keywords of each drizzle input, ``D###`` followed by these letters,
that the drizzle route needs."""

JWST_RESAMPLE_SYSTEMATIC = 0.05
"""Systematic standard deviation of ``ln g`` of the JWST route: stated, not
measured.

A choice, until resampled JWST images of known gain measure it. No resampled
JWST image has been checked against the route: the detector gain is the mean
that the caller declares, and the resampling factor is the caller's. The
largest systematic of the formula routes, at the voting limit, says so: any
uncertainty of the declared resampling factor added to it removes the
vote."""

COADD_SYSTEMATIC = 0.03
"""Systematic standard deviation of ``ln g`` of the coadd route: stated, not
measured.

A choice, until coadds of known gain measure it. Each exposure's gain comes
from the photon noise of its sky, which the read noise lowers by the ratio of
its variance to that of the sky; the sky level and the per-pixel error of each
row are values for the whole CCD, not at the target. The uncertainty of the
declared resampling factor is added apart."""

NATIVE_FRAME_SYSTEMATIC = 0.03
"""Systematic standard deviation of ``ln g`` of the native-frame route:
stated, not measured.

A choice, until frames of known gain measure it. The tabulated gain of an
SDSS camera column and filter is an intermediate value for the chips read by
two amplifiers, and the calibration vector holds one flat-field value per
column."""

ELECTRONS_PER_COUNT_SPREAD_NOTE = 0.10
"""The coadd route adds a note when the electrons per count of its covering
rows, from the photon noise of their sky, spread by more than this share,
``max / min - 1``: a choice."""

NANOMAGGY_AB_MAGNITUDE = 22.5
"""AB magnitude of a flux of one nanomaggy."""

SDSS_FRAME_DOCUMENTATION = (
    "https://data.sdss.org/datamodel/files/BOSS_PHOTOOBJ/frames/RERUN/RUN/CAMCOL/"
    "frame.html"
)
"""The data model of the corrected frames of the SDSS, the source of the
native-frame route: the frame is in nanomaggies, its calibration vector
converts counts into nanomaggies, ``nelec = dn * gain`` gives the electrons of
the counts ``dn``, the error of a pixel in counts is ``dn_err = sqrt(dn / gain
+ darkVariance)``, and a table gives the gain and the dark variance of each
camera column and filter."""

COADD_COLUMNS = (
    "filter",
    "ccd_cuts",
    "expnum",
    "ccdname",
    "exptime",
    "zpt",
    "sig1",
    "ccdskycounts",
    "crval1",
    "crval2",
    "crpix1",
    "crpix2",
    "cd1_1",
    "cd1_2",
    "cd2_1",
    "cd2_2",
    "width",
    "height",
)
"""The columns of the table of exposures that :func:`coadd_gain` reads."""

_MISSING = object()

_ROOT_MARKER = re.compile(r"_(?:flt|flc|sci\d*|chip\d*)(?=_|$)", re.IGNORECASE)

_CALIBRATED_MARKER = re.compile(r"_(?:flt|flc)(?=_|$)", re.IGNORECASE)

_FILE_EXTENSIONS = (".fits.gz", ".fits.fz", ".fits", ".fit", ".fts")

_NOT_VOTING = (
    f"its sigma exceeds the voting limit of {100.0 * VOTING_SIGMA:g} per cent"
)


@dataclass(frozen=True)
class DrizzleResamplingFactor:
    """The correlation sum of the separable model of the drizzle.

    Parameters
    ----------
    value : float
        ``K_res``: the mean over the dither patterns of the sum of the
        correlation of drizzled white noise over the lags ``|dx|, |dy| <=
        max_lag``.
    sd : float
        Standard deviation of that sum over the dither patterns, the
        statistical uncertainty of ``K_res``.
    analytic_gain_per_time : float
        Mean over the dither patterns of ``g / T`` of the same model,
        ``1 / (N s**2 mean(Q / W**2))``, the check of ``K_res``.
    analytic_gain_per_time_sd : float
        Standard deviation of ``g / T`` over the dither patterns.
    replica_values : tuple of float
        The correlation sum of each dither pattern.
    replica_gains_per_time : tuple of float
        ``g / T`` of each dither pattern.
    kernel : str
        The drizzle kernel, one of :data:`DRIZZLE_KERNELS`.
    pixfrac : float
        Linear size of the drop, in input pixels.
    scale_ratio : float
        Output pixel size over input pixel size.
    exposures : int
        Number of dithered exposures.
    replicas : int
        Number of dither patterns.
    seed : int
        Seed of the dither patterns.
    max_lag : int
        Largest lag summed along each axis.
    interior_pixels : int
        Side, in output pixels, of the square over which the model averages.
    """

    value: float
    sd: float
    analytic_gain_per_time: float
    analytic_gain_per_time_sd: float
    replica_values: tuple[float, ...]
    replica_gains_per_time: tuple[float, ...]
    kernel: str
    pixfrac: float
    scale_ratio: float
    exposures: int
    replicas: int
    seed: int
    max_lag: int
    interior_pixels: int

    def record(self) -> dict[str, Any]:
        """Return the factor and its model as a JSON-serializable mapping."""
        record: dict[str, Any] = {
            "value": self.value,
            "sd": self.sd,
            "analytic_gain_per_time": self.analytic_gain_per_time,
            "analytic_gain_per_time_sd": self.analytic_gain_per_time_sd,
            "replica_values": list(self.replica_values),
            "replica_gains_per_time": list(self.replica_gains_per_time),
            "kernel": self.kernel,
            "pixfrac": self.pixfrac,
            "scale_ratio": self.scale_ratio,
            "exposures": self.exposures,
            "replicas": self.replicas,
            "seed": self.seed,
            "max_lag": self.max_lag,
            "interior_pixels": self.interior_pixels,
            "model": (
                "separable and axis-aligned; white noise in the input pixels; "
                "random sub-pixel offsets for each exposure along each axis; "
                "equal weights; the expectation over the noise computed exactly"
            ),
        }

        if self.kernel == "gaussian":
            record["gaussian_fwhm_per_sigma"] = GAUSSIAN_FWHM_PER_SIGMA
            record["gaussian_box_sigmas"] = GAUSSIAN_BOX_SIGMAS
            record["gaussian_box_minimum_input_pixels"] = GAUSSIAN_BOX_MINIMUM

        return record


def drizzle_resampling_factor(
    kernel: str,
    pixfrac: float,
    scale_ratio: float,
    exposures: int,
    *,
    seed: int = DRIZZLE_SEED,
    replicas: int = DRIZZLE_REPLICAS,
) -> DrizzleResamplingFactor:
    """Return ``K_res``, the correlation sum of a drizzle alone.

    The separable model of the drizzle: white noise of equal variance in every
    input pixel of ``exposures`` exposures, each shifted by its own random
    sub-pixel offsets along x and y, is drizzled onto an output grid aligned
    with the input grid, and the output pixel is the mean of the inputs
    weighted by the kernel, every exposure with equal weight. Along each axis
    the weight of input pixel ``j`` in output pixel ``k`` is:

    - for the ``"square"`` kernel, the overlap of the drop of ``pixfrac``
      input pixels centred on the input pixel with the output pixel;
    - for the ``"gaussian"`` kernel, ``exp(-d**2 / (2 sigma**2))`` at the
      distance ``d`` between their centres, with a full width at half maximum
      of ``pixfrac`` input pixels (``sigma = pixfrac / 2.3548``), over the
      output pixels from the nearest integer of ``x - h`` to that of ``x + h``,
      where ``x`` is the position of the input pixel on the output grid and
      ``h`` the larger of ``2.5 sigma`` and 1.2 input pixels, in output
      pixels.

    The weight of the two-dimensional drop is the product of the two axes:
    the Gaussian is circular and its box square.

    ``K_res`` is the sum of the correlation of the drizzled noise over the lags
    ``|dx|, |dy| <= CORRELATION_MAX_LAG``, the reach of the kernel of the
    likelihood, on the pairs of pixels inside a square of
    :data:`DRIZZLE_INTERIOR_PIXELS` output pixels away from the edges of the
    grid. The correlation is normalized at each lag by its number of pairs,
    as the estimator of the sky correlation does. Its expectation over the
    input noise is computed exactly, because the drizzle is linear: one
    drizzled noise image of the grid gives the sum with a scatter of about 8
    per cent at these lags (Gaussian kernel, pixfrac 0.8, scale ratio 0.6,
    four exposures), which alone would exceed the voting limit, while the
    expectation leaves only the spread over the dither patterns, the
    unknown part of the model. ``K_res`` is the mean over ``replicas``
    patterns and its standard deviation over them is its statistical
    uncertainty.

    The check is the analytic ``g / T`` of each pattern, ``1 / (N s**2
    mean(Q / W**2))``: ``N`` exposures, ``s`` the scale ratio, ``W`` and ``Q``
    the sums of the weights and of their squares in each output pixel. When
    the kernel conserves the flux of each input pixel and the weights are
    uniform, the correlation sum of the drizzled noise equals the gain per
    unit exposure time of the output, ``g = T K_res``.

    Assumptions of the model, which drizzled images of known gain measure: no
    rotation between the grids and no distortion of the input pixels; equal
    weights, so that the identity ``g = T K_res`` holds for exposures of
    equal time or weighted in proportion to their time; random dithers,
    where real patterns are chosen.

    Parameters
    ----------
    kernel : str
        ``"square"`` or ``"gaussian"``, as ``D###KERN`` writes it.
    pixfrac : float
        Linear size of the drop, in input pixels (``D###PIXF``).
    scale_ratio : float
        Output pixel size over input pixel size.
    exposures : int
        Number of dithered exposures, at least one.
    seed : int, optional
        Seed of the dither patterns, a non-negative integer.
    replicas : int, optional
        Number of dither patterns, at least :data:`DRIZZLE_MINIMUM_REPLICAS`.

    Returns
    -------
    DrizzleResamplingFactor
        ``K_res`` with its spread, the analytic ``g / T`` and the model.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the kernel is not modelled, a number is not positive and finite,
        or ``exposures``, ``replicas`` or ``seed`` is out of range.

    Notes
    -----
    The kernel follows the Gaussian kernel of the drizzle code
    (``do_kernel_gaussian`` in ``src/cdrizzlebox.c`` of
    https://github.com/spacetelescope/drizzle: ``nsig = 2.5``, the box
    ``nintd(ox - pfo)`` to ``nintd(ox + pfo)``, the full Gaussian inside it,
    and the floor of ``pfo`` at 1.2 input pixels, "Added in V2.9"), whose full
    width at half maximum the DrizzlePac documentation states, "a circular
    gaussian with a FWHM equal to the value of pixfrac, measured in input
    pixels" (https://drizzlepac.readthedocs.io/en/deployment/adrizzle.html).
    The Fortran drizzle of version 2.2 builds the same box: the routine
    ``DOBOX`` of ``drutil.f`` sets ``NSIG=2.5`` and ``PFO`` to ``NSIG`` times
    the standard deviation of the kernel in output pixels, loops over the
    output pixels from ``NINT(x - PFO)`` to ``NINT(x + PFO)``, and weights each
    with the Gaussian of its distance, with no radial cut. Without the floor,
    which came later, the factor changes by less than 0.4 per cent at a
    pixfrac of 0.8 and a scale ratio of 0.6, while a cut at ``2.5 sigma`` from
    the centre would lower it by about 5 per cent.
    """
    if not isinstance(kernel, str):
        raise TypeError(f"kernel must be a string, not {type(kernel).__name__}.")

    if kernel not in DRIZZLE_KERNELS:
        raise ValueError(
            f"The drizzle kernel {kernel!r} is not modelled: the separable model "
            "represents only the 'square' and 'gaussian' kernels, and no other "
            "kernel. Declare the resampling factor of the image instead, as for "
            "a coadd resampled with a Lanczos kernel."
        )

    pixfrac = _positive_number(pixfrac, "pixfrac")
    scale_ratio = _positive_number(scale_ratio, "scale_ratio")
    exposures = _integer(exposures, "exposures")
    replicas = _integer(replicas, "replicas")
    seed = _integer(seed, "seed")

    if exposures < 1:
        raise ValueError(f"exposures must be at least one, not {exposures}.")

    if replicas < DRIZZLE_MINIMUM_REPLICAS:
        raise ValueError(
            f"replicas must be at least {DRIZZLE_MINIMUM_REPLICAS}, so that the "
            f"spread over the dither patterns is measured, not {replicas}."
        )

    if seed < 0:
        raise ValueError(f"seed must be a non-negative integer, not {seed}.")

    if kernel == "square":
        support = 0.5 * pixfrac
    else:
        sigma = pixfrac / GAUSSIAN_FWHM_PER_SIGMA
        support = max(GAUSSIAN_BOX_SIGMAS * sigma, GAUSSIAN_BOX_MINIMUM)
        support += scale_ratio

    margin = int(math.ceil((support + 1.0) / scale_ratio)) + CORRELATION_MAX_LAG + 1
    n_output = DRIZZLE_INTERIOR_PIXELS + 2 * margin
    n_input = int(math.ceil(n_output * scale_ratio)) + 2
    generator = np.random.default_rng(seed)
    values = []
    gains = []

    for _ in range(replicas):
        offsets = generator.uniform(0.0, 1.0, size=(exposures, 2))
        value, gain = _separable_drizzle(
            kernel,
            pixfrac,
            scale_ratio,
            offsets,
            n_input=n_input,
            n_output=n_output,
            margin=margin,
        )
        values.append(value)
        gains.append(gain)

    return DrizzleResamplingFactor(
        value=float(np.mean(values)),
        sd=float(np.std(values, ddof=1)),
        analytic_gain_per_time=float(np.mean(gains)),
        analytic_gain_per_time_sd=float(np.std(gains, ddof=1)),
        replica_values=tuple(float(value) for value in values),
        replica_gains_per_time=tuple(float(gain) for gain in gains),
        kernel=kernel,
        pixfrac=pixfrac,
        scale_ratio=scale_ratio,
        exposures=exposures,
        replicas=replicas,
        seed=seed,
        max_lag=CORRELATION_MAX_LAG,
        interior_pixels=DRIZZLE_INTERIOR_PIXELS,
    )


def _axis_weights(
    kernel: str,
    pixfrac: float,
    scale_ratio: float,
    offset: float,
    *,
    n_input: int,
    n_output: int,
) -> FloatArray:
    """Return the weights ``[output, input]`` of one exposure along one axis."""
    edges = np.arange(n_output) * scale_ratio
    centres = np.arange(n_input) + 0.5 + offset

    if kernel == "square":
        low = np.maximum(edges[:, None], centres[None, :] - 0.5 * pixfrac)
        high = np.minimum(
            edges[:, None] + scale_ratio, centres[None, :] + 0.5 * pixfrac
        )

        return np.clip(high - low, 0.0, None) / scale_ratio

    sigma = pixfrac / GAUSSIAN_FWHM_PER_SIGMA
    distance = edges[:, None] + 0.5 * scale_ratio - centres[None, :]
    weights = np.exp(-0.5 * (distance / sigma) ** 2)
    half_width = max(GAUSSIAN_BOX_SIGMAS * sigma, GAUSSIAN_BOX_MINIMUM) / scale_ratio
    position = centres / scale_ratio - 0.5
    first = np.floor(position - half_width + 0.5)
    last = np.floor(position + half_width + 0.5)
    index = np.arange(n_output)[:, None]
    weights[(index < first[None, :]) | (index > last[None, :])] = 0.0

    return weights


def _separable_drizzle(
    kernel: str,
    pixfrac: float,
    scale_ratio: float,
    offsets: FloatArray,
    *,
    n_input: int,
    n_output: int,
    margin: int,
) -> tuple[float, float]:
    """Return the correlation sum and ``g / T`` of one dither pattern.

    The covariance of two output pixels is the sum over the exposures of the
    products of the overlaps ``A A^T`` of their weights along each axis,
    divided by their total weights; only the diagonals of ``A A^T`` up to the
    largest lag are kept.
    """
    lags = range(-CORRELATION_MAX_LAG, CORRELATION_MAX_LAG + 1)
    exposures = offsets.shape[0]
    total = np.zeros((n_output, n_output))
    squares = np.zeros((n_output, n_output))
    diagonals_x = np.zeros((exposures, len(lags), n_output))
    diagonals_y = np.zeros((exposures, len(lags), n_output))

    for exposure, (offset_x, offset_y) in enumerate(offsets):
        wx, wy = (
            _axis_weights(
                kernel, pixfrac, scale_ratio, offset, n_input=n_input, n_output=n_output
            )
            for offset in (offset_x, offset_y)
        )
        total += np.outer(wy.sum(axis=1), wx.sum(axis=1))
        squares += np.outer((wy**2).sum(axis=1), (wx**2).sum(axis=1))

        for diagonals, weights in ((diagonals_x, wx), (diagonals_y, wy)):
            overlap = weights @ weights.T

            for index, lag in enumerate(lags):
                first = max(0, -lag)
                diagonals[exposure, index, first : n_output - max(0, lag)] = (
                    np.diagonal(overlap, offset=lag)
                )

    start, stop = margin, n_output - margin
    reach = slice(start - CORRELATION_MAX_LAG, stop + CORRELATION_MAX_LAG)

    if not np.all(total[reach, reach] > 0.0):
        raise RuntimeError(
            "The grid of the separable drizzle does not cover the pixels it "
            "averages; this is a defect of the model grid."
        )

    inner = slice(start, stop)
    gain_per_time = 1.0 / (
        exposures
        * scale_ratio**2
        * float(np.mean(squares[inner, inner] / total[inner, inner] ** 2))
    )
    inverse = np.zeros_like(total)
    inverse[reach, reach] = 1.0 / total[reach, reach]
    covariance = np.zeros((len(lags), len(lags)))

    for row, dy in enumerate(lags):
        y0, y1 = start + max(0, -dy), stop - max(0, dy)
        gy = diagonals_y[:, row, y0:y1]

        for column, dx in enumerate(lags):
            x0, x1 = start + max(0, -dx), stop - max(0, dx)
            gx = diagonals_x[:, column, x0:x1]
            shifted = inverse[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            product = inverse[y0:y1, x0:x1] * shifted
            covariance[row, column] = float(np.sum((gy @ product) * gx)) / (
                (y1 - y0) * (x1 - x0)
            )

    centre = CORRELATION_MAX_LAG

    return float(covariance.sum() / covariance[centre, centre]), float(gain_per_time)


@dataclass(frozen=True)
class DrizzleInput:
    """One input of a drizzle, as the ``D###`` keywords of a header record it.

    Parameters
    ----------
    number : int
        The number ``###`` of the input.
    data : str
        ``D###DATA``, the input file.
    root : str
        The exposure the input belongs to: the file name without directory
        and extension, cut at the first of ``_flt``, ``_flc``, ``_sci`` or
        ``_chip`` (with its digits).
    exposure_time : float
        ``D###DEXP``, in seconds.
    kernel : str
        ``D###KERN``, in lower case.
    pixfrac : float
        ``D###PIXF``.
    input_unit : str
        ``D###INUN``, in lower case.
    output_unit : str
        ``D###OUUN``, in lower case.
    weight_scale : float or None
        ``D###WTSC``, when the header holds a positive number.
    """

    number: int
    data: str
    root: str
    exposure_time: float
    kernel: str
    pixfrac: float
    input_unit: str
    output_unit: str
    weight_scale: float | None

    def record(self) -> dict[str, Any]:
        """Return the input as a JSON-serializable mapping."""
        return {
            "number": self.number,
            "data": self.data,
            "root": self.root,
            "exposure_time": self.exposure_time,
            "kernel": self.kernel,
            "pixfrac": self.pixfrac,
            "input_unit": self.input_unit,
            "output_unit": self.output_unit,
            "weight_scale": self.weight_scale,
        }


@dataclass(frozen=True)
class DrizzleExposure:
    """One exposure of a drizzle: the inputs that share a root.

    Parameters
    ----------
    root : str
        The root of the input files.
    inputs : tuple of int
        The numbers of its inputs, the chips of the exposure.
    exposure_time : float
        Their common ``D###DEXP``, in seconds.
    """

    root: str
    inputs: tuple[int, ...]
    exposure_time: float

    def record(self) -> dict[str, Any]:
        """Return the exposure as a JSON-serializable mapping."""
        return {
            "root": self.root,
            "inputs": list(self.inputs),
            "exposure_time": self.exposure_time,
        }


@dataclass(frozen=True)
class DrizzleHeader:
    """What the header of a drizzled product records about its inputs.

    Parameters
    ----------
    count : int or None
        ``NDRIZIM``, the number of inputs, or None when the header holds no
        valid one.
    inputs : tuple of DrizzleInput
        The inputs that the header records completely.
    exposures : tuple of DrizzleExposure
        The distinct exposures, in the order of their first input; empty
        when an input is missing or unreadable.
    kernel, pixfrac : str or None, float or None
        The kernel and the pixfrac shared by every input, or None.
    input_unit, output_unit : str or None
        The units shared by every input, or None.
    instrument, detector : str or None
        ``INSTRUME`` and ``DETECTOR``.
    problems : tuple of str
        Why the drizzle route cannot use the header, each with what to do;
        empty when it can.
    """

    count: int | None
    inputs: tuple[DrizzleInput, ...]
    exposures: tuple[DrizzleExposure, ...]
    kernel: str | None
    pixfrac: float | None
    input_unit: str | None
    output_unit: str | None
    instrument: str | None
    detector: str | None
    problems: tuple[str, ...]

    @property
    def usable(self) -> bool:
        """Whether the drizzle route can use the header."""
        return not self.problems

    def record(self) -> dict[str, Any]:
        """Return the reading as a JSON-serializable mapping."""
        return {
            "ndrizim": self.count,
            "inputs": [entry.record() for entry in self.inputs],
            "exposures": [exposure.record() for exposure in self.exposures],
            "kernel": self.kernel,
            "pixfrac": self.pixfrac,
            "input_unit": self.input_unit,
            "output_unit": self.output_unit,
            "instrument": self.instrument,
            "detector": self.detector,
            "problems": list(self.problems),
        }


def read_drizzle_header(header: Mapping[str, Any]) -> DrizzleHeader:
    """Read the inputs of a drizzle from the header of the drizzled product.

    The header lists ``NDRIZIM`` inputs, numbered ``###`` from 001, each with
    ``D###DATA``, ``D###DEXP``, ``D###KERN``, ``D###PIXF``, ``D###INUN`` and
    ``D###OUUN``, and ``D###WTSC`` when it is written. The inputs that share
    the root of their file name are one exposure: ``j1_flt_sci1.fits`` and
    ``j1_flt_sci2.fits``, two chips, are the exposure ``j1``. The header
    cannot be used when a keyword is missing or unreadable, when the inputs
    differ in kernel or pixfrac, when the inputs of one exposure differ in
    exposure time, when the kernel is not one of :data:`DRIZZLE_KERNELS`,
    when the inputs were not drizzled from ``counts`` to ``cps``, or when
    the inputs are not calibrated flt or flc files of an instrument and a
    detector of :data:`ELECTRON_DETECTORS`.

    The calibrated images of the ACS CCDs are in electrons ("Calibrated
    images are in units of electrons for CCD images and counts for MAMA
    images", ACS Data Handbook, section 3.4,
    https://hst-docs.stsci.edu/acsdhb/chapter-3-acs-calibration-pipeline/3-4-calacs-processing-steps),
    and so are the UVIS flt and flc files of WFC3 (WFC3 Data Handbook,
    section 2.1, table 2.1,
    https://hst-docs.stsci.edu/wfc3dhb/chapter-2-wfc3-data-structure/2-1-types-of-wfc3-files),
    whose IR flt files are in electrons per second. An input drizzled in
    ``counts`` to an output in ``cps`` thus gives an image in electrons per
    second.

    Parameters
    ----------
    header : astropy.io.fits.Header or mapping
        The header of the drizzled image, or a mapping of its keywords, in
        upper case, to their values.

    Returns
    -------
    DrizzleHeader
        The inputs, the exposures and the problems found.

    Raises
    ------
    TypeError
        If ``header`` is not a mapping.
    """
    if not isinstance(header, Mapping):
        raise TypeError(
            "header must be an astropy.io.fits.Header or a mapping of keyword to "
            f"value, not {type(header).__name__}."
        )

    instrument = _header_text(_card(header, "INSTRUME"))
    detector = _header_text(_card(header, "DETECTOR"))
    count_card = _card(header, "NDRIZIM")
    empty = {
        "inputs": (),
        "exposures": (),
        "kernel": None,
        "pixfrac": None,
        "input_unit": None,
        "output_unit": None,
        "instrument": instrument,
        "detector": detector,
    }

    if count_card is _MISSING:
        return DrizzleHeader(
            count=None,
            problems=(
                "The header has no NDRIZIM, so it lists no drizzle inputs: give "
                "the header of the drizzled image, or declare the gain.",
            ),
            **empty,
        )

    if (
        isinstance(count_card, bool)
        or not isinstance(count_card, (int, np.integer))
        or not 1 <= int(count_card) <= 999
    ):
        return DrizzleHeader(
            count=None,
            problems=(
                f"NDRIZIM must be an integer from 1 to 999, not {count_card!r}: "
                "declare the gain.",
            ),
            **empty,
        )

    count = int(count_card)
    problems: list[str] = []
    missing: list[str] = []
    unreadable: list[str] = []
    inputs: list[DrizzleInput] = []

    for number in range(1, count + 1):
        prefix = f"D{number:03d}"
        cards = {key: _card(header, prefix + key) for key in DRIZZLE_INPUT_KEYWORDS}
        absent = [prefix + key for key, card in cards.items() if card is _MISSING]

        if absent:
            missing.extend(absent)
            continue

        data = _header_text(cards["DATA"])
        kernel = _header_text(cards["KERN"])
        input_unit = _header_text(cards["INUN"])
        output_unit = _header_text(cards["OUUN"])
        exposure_time = _header_number(cards["DEXP"])
        pixfrac = _header_number(cards["PIXF"])
        wrong = [
            f"{prefix}{key} = {cards[key]!r}"
            for key, ok in (
                ("DATA", bool(data)),
                ("DEXP", exposure_time is not None and exposure_time > 0.0),
                ("KERN", bool(kernel)),
                ("PIXF", pixfrac is not None and pixfrac > 0.0),
                ("INUN", bool(input_unit)),
                ("OUUN", bool(output_unit)),
            )
            if not ok
        ]

        if wrong:
            unreadable.extend(wrong)
            continue

        root = _exposure_root(data)

        if not root:
            unreadable.append(f"{prefix}DATA = {data!r} (no exposure root)")
            continue

        weight_scale = _header_number(_card(header, prefix + "WTSC"))
        inputs.append(
            DrizzleInput(
                number=number,
                data=data,
                root=root,
                exposure_time=float(exposure_time),
                kernel=kernel.lower(),
                pixfrac=float(pixfrac),
                input_unit=input_unit.lower(),
                output_unit=output_unit.lower(),
                weight_scale=(
                    weight_scale
                    if weight_scale is not None and weight_scale > 0.0
                    else None
                ),
            )
        )

    if missing:
        problems.append(
            f"The header lacks {_listing(missing)}: give the header of the "
            "drizzled image with the keywords of every input, or declare the gain."
        )

    if unreadable:
        problems.append(
            f"The header holds values the route cannot read: {_listing(unreadable)}; "
            "declare the gain."
        )

    kernel = _shared({entry.kernel for entry in inputs})
    pixfrac = _shared({entry.pixfrac for entry in inputs})
    input_unit = _shared({entry.input_unit for entry in inputs})
    output_unit = _shared({entry.output_unit for entry in inputs})

    if inputs and kernel is None:
        problems.append(
            "The inputs were drizzled with different kernels "
            f"({', '.join(sorted({entry.kernel for entry in inputs}))}), which "
            "one resampling factor cannot represent: declare the gain."
        )
    elif kernel is not None and kernel not in DRIZZLE_KERNELS:
        problems.append(
            f"The drizzle kernel {kernel!r} is not modelled; only "
            f"{' and '.join(DRIZZLE_KERNELS)} are: declare the gain."
        )

    if inputs and pixfrac is None:
        values = sorted({entry.pixfrac for entry in inputs})
        problems.append(
            "The inputs were drizzled with different pixfrac values ("
            + ", ".join(f"{value:g}" for value in values)
            + "), which one resampling factor cannot represent: declare the gain."
        )

    if inputs and (input_unit != "counts" or output_unit != "cps"):
        problems.append(
            "The route applies to inputs in counts drizzled to an output in cps; "
            f"the header gives input units {_units(inputs, 'input_unit')} and output "
            f"units {_units(inputs, 'output_unit')}: declare the gain."
        )

    if (
        instrument is None
        or detector is None
        or (instrument.upper(), detector.upper()) not in ELECTRON_DETECTORS
    ):
        problems.append(
            f"The instrument {instrument!r} with the detector {detector!r} is not "
            "one whose calibrated exposures the route knows to be in electrons "
            f"({', '.join('/'.join(pair) for pair in ELECTRON_DETECTORS)}): "
            "declare the gain."
        )

    uncalibrated = [
        f"D{entry.number:03d}DATA = {entry.data!r}"
        for entry in inputs
        if not _CALIBRATED_MARKER.search(_file_stem(entry.data))
    ]

    if uncalibrated:
        problems.append(
            f"The inputs {_listing(uncalibrated)} are not calibrated flt or flc "
            "files, whose unit the route takes to be electrons: declare the gain."
        )

    exposures: list[DrizzleExposure] = []

    if inputs and not missing and not unreadable:
        roots: dict[str, list[DrizzleInput]] = {}

        for entry in inputs:
            roots.setdefault(entry.root, []).append(entry)

        for root, members in roots.items():
            times = {entry.exposure_time for entry in members}

            if len(times) > 1:
                problems.append(
                    f"The inputs of the exposure {root!r} "
                    f"({', '.join(f'D{e.number:03d}' for e in members)}) differ in "
                    "D###DEXP, which the chips of one exposure share: declare the "
                    "gain."
                )
                continue

            exposures.append(
                DrizzleExposure(
                    root=root,
                    inputs=tuple(entry.number for entry in members),
                    exposure_time=members[0].exposure_time,
                )
            )

    return DrizzleHeader(
        count=count,
        inputs=tuple(inputs),
        exposures=tuple(exposures),
        kernel=kernel,
        pixfrac=pixfrac,
        input_unit=input_unit,
        output_unit=output_unit,
        instrument=instrument,
        detector=detector,
        problems=tuple(problems),
    )


def drizzle_gain(
    header: Mapping[str, Any],
    *,
    weight: NDArray[np.floating] | None = None,
    context: NDArray[np.integer] | None = None,
    target: tuple[float, float],
    fit_region: NDArray[np.bool_],
    sky_region: NDArray[np.bool_],
    image: NDArray[np.floating],
    input_pixel_scale: float,
    input_pixel_scale_source: str,
    output_pixel_scale: float,
    single_pointing: bool = False,
    seed: int = DRIZZLE_SEED,
    witness_seed: int = WITNESS_SEED,
) -> GainRoute:
    """Return the drizzle route: ``g = T x K_res`` for a drizzled HST image.

    ``T`` is the sum of ``D###DEXP`` over the distinct exposures that cover
    the target and ``K_res`` the correlation sum of the drizzle alone, from
    :func:`drizzle_resampling_factor` with the kernel and the pixfrac of the
    header, the scale ratio ``output_pixel_scale / input_pixel_scale`` and
    the number of those exposures. The header is read by
    :func:`read_drizzle_header`; the image is in electrons per second, and
    ``g`` in electrons per unit of the image.

    ``input_pixel_scale`` is the input scale behind the geometry of the
    drizzle at the target; ``input_pixel_scale_source`` says where it comes
    from, and both are recorded. For the square kernel, whose drop corners
    the drizzle maps through the distortion solution, it is the local
    projected scale, the square root of the local pixel area from the
    distortion solution or the pixel-area map of the calibrated exposures.
    For the Gaussian kernel, which the drizzle centres through the distortion
    but sizes from one scale ratio for the whole image (``drutil.f`` of
    drizzle 2.2 and ``src/cdrizzlebox.c`` of
    https://github.com/spacetelescope/drizzle), it is the scale behind that
    ratio, the nominal scale of the camera; across the pixel-area range of
    the ACS/WFC, 0.88 to 1.06 times its central value (ACS Instrument
    Handbook, section 10.4), the local spacing then moves the factor by 1.1
    per cent below to 0.6 per cent above its nominal value (pixfrac 0.8, four
    exposures, output pixels of 0.03 arcsec; computed), within
    :data:`DRIZZLE_SYSTEMATIC`.

    The exposures that cover the target:

    - with a context map, those with an input whose bit is set over more
      than :data:`CONTEXT_COVERAGE_SHARE` of the block of
      :data:`WEIGHT_BLOCK_PIXELS` pixels about the target. The input
      numbered ``i`` sets bit ``i - 1``, 32 inputs to a plane, the planes
      along the first axis of a three-dimensional map, as the drizzle package
      writes its context ("The first bit corresponds to the first input
      image", the class ``Drizzle`` in ``drizzle/resample.py`` of
      https://github.com/spacetelescope/drizzle). That the producer numbered
      its inputs in the order of ``D###`` is an assumption;
    - without a context map, every exposure of the header, which holds only
      for a product of one pointing: the route applies only when the caller
      states ``single_pointing=True``, since a mosaic of several pointings
      would count every pointing at every pixel, and the per-input WCS that
      tells the pointings apart is not read. The route then needs the weight
      map and counts the exposures at the target, ``N_wht = N x WHT(target) /
      WHT_full``: ``WHT(target)`` is the median of the positive weights in the
      block of :data:`WEIGHT_BLOCK_PIXELS` pixels about the target and
      ``WHT_full`` the local full depth, the mode of the histogram of the
      positive weights in the box of :data:`WEIGHT_DEPTH_BOX_PIXELS` pixels
      about the target, clipped to the array, in bins of
      :data:`WEIGHT_MODE_BIN` times their median up to
      :data:`WEIGHT_MODE_RANGE` times it, smoothed by a running mean of
      :data:`WEIGHT_MODE_SMOOTHING` bins. The route does not apply when
      ``N_wht < N - EXPOSURE_DEFICIT_REFUSAL``, and adds a note when ``N_wht >
      N + EXPOSURE_EXCESS_NOTE``. The checks run in this order: the stated
      single pointing, the weight map, the count;
    - with neither map, the route does not apply: nothing checks the
      coverage at the target.

    A weight map, when given, is first tested for error weights, which hold
    the noise of the source and dip at the bright pixels: the median weight of
    the brightest pixels of the fit region, a share :data:`ERROR_WEIGHT_SHARE`
    of them and at least :data:`ERROR_WEIGHT_MINIMUM_PIXELS`, against the
    local full depth. The test is decisive when each of those pixels lies
    above the sky level, the median of the image on the sky region, by more
    than :data:`ERROR_WEIGHT_SKY_SCALES` sky scales, ``robust_sigma`` of the
    image there; a decisive ratio below :data:`ERROR_WEIGHT_DEPTH` makes the
    route not apply. The ratio is recorded in every case.

    ``sigma`` adds in quadrature the relative spread of ``K_res`` over the
    dither patterns and :data:`DRIZZLE_SYSTEMATIC`.

    Witnesses, each a check of the route, never its value:

    - ``weight_factor``, ``F_w = 1 / robust_sigma((image - b) sqrt(weight))**2``
      on the pixels of the sky region with a positive weight, ``b`` the sky
      level, the median of the image on those pixels, reading ``1 / weight`` as
      the variance of a pixel in the unit of the image, and ``T F_w``. When
      ``F_w / K_res`` lies within :data:`INVERSE_VARIANCE_RANGE`, the weight map
      is an inverse variance and ``F_w`` is the lower witness: it estimates
      ``K_res`` within a few per cent when the weights hold every term of the
      noise of the sky, lies above it when the coverage of the exposures is
      uneven, and bounds it from below only when the weights leave terms of the
      noise out. A note then says that ``g = T x K_res`` assumes equal weights
      of the exposures at the target, a coefficient of variation ``c`` of which
      makes ``g`` high by the factor ``1 + c**2``. On skies drizzled with
      drizzlepac's ``tdriz`` from four exposures with random dithers, with
      weights that hold every term of the noise of the sky, the median of
      ``ln(F_w / (g / T))``, ``g`` the true gain, is +2.5 to +2.8 per cent at a
      pixfrac of 0.8 and +1.5 to +1.8 per cent for the square kernel at a
      pixfrac of 1.0, on skies of 2 520 to 40 379 pixels; in the 10
      configurations where a bracket judged with the sigma of the route alone
      refused skies of 20 304 or 40 379 pixels, ``F_w`` lay 3.5 to 12.9 per cent
      above ``g / T`` on skies of 10 203 to 40 379 pixels, and in 8 of them two
      dither phases lay within 0.08 input pixels of each other, against a median
      of 0.19 over all configurations (computed on 195 to 200 configurations for
      each of three kernels). Outside that range the weight map is read as a map
      of exposure time: ``F_w`` is no witness, and the map serves the coverage
      only;
    - ``sky_kernel_sum``, ``K_sky``, the sum of the sky correlation of the
      image over the 25 lags ``|dx|, |dy| <= 2`` less 25 times its mean over
      the 800 lags with ``9 <= max(|dx|, |dy|) <= 16``, from the statistics of
      the noise stage, :func:`~baymorph.preparation.noise.short_lag_sum` and
      :func:`~baymorph.preparation.noise.plateau_statistic`, and ``T K_sky``,
      an upper bound on ``g`` only, because the sky also holds correlation that
      is not the drizzle's. ``K_sky``, and the correlation that the bracket
      below gives its simulated skies, are measured on every pixel of the sky
      region, and ``F_w`` only on the pixels with a positive weight: pixels of
      zero weight in the sky region, such as pixels without data, enter the
      correlation and ``K_sky`` but not ``F_w``, and the sky region should
      leave them out;
    - ``bracket``, the check ``T F_w <= g <= T K_sky``, each side judged with
      its combined sigma ``sigma_c = hypot(sigma, sigma_w)``: ``sigma`` that
      of the route and ``sigma_w`` the scatter of the witness of the side,
      the standard deviation of its ``ln`` over :data:`WITNESS_SKIES`
      stationary Gaussian skies with the correlation of the sky region up to
      lag :data:`~baymorph.core.correlated_noise.CORRELATION_MAX_LAG`,
      simulated as the noise stage simulates its skies
      (:func:`~baymorph.preparation.noise.kernel_amplitude` and
      :func:`~baymorph.preparation.noise.stationary_replicas`) on the
      bounding box of the sky region from one generator seeded with
      ``witness_seed``, and measured on the pixels and by the code of the
      witness, ``F_w`` on the sky divided by the square root of the weight.
      When ``ln(g / (T F_w)) < -3 sigma_c`` or ``ln(g / (T K_sky)) > 3
      sigma_c``, with :data:`BRACKET_SIGMAS`, the route applies but does not
      vote, its veto rule is ``"none"``, and its reason gives the numbers; so
      it does when ``K_sky`` is not positive, or when the witness of a side
      is computed but its scatter cannot be: the correlation of the sky
      region cannot be measured, or a simulated sky gives no positive finite
      witness. The scatter is computed only for the sides judged; it is the
      scatter of the noise of one sky, not the spread of ``F_w`` about
      ``K_res`` between dither patterns. A note says when a side of the
      bracket is missing or lies farther from ``g`` than
      :data:`BRACKET_WIDTH_NOTE`, and another when the circulant embedding
      sets so many negative eigenvalues to zero that it raises the variance of
      the simulated skies by more than :data:`EMBEDDING_CLIPPING_NOTE`;
    - ``(D###DEXP**2 / D###WTSC)**(1/4)`` against the declared scale ratio,
      when ``D###WTSC`` is written: AstroDrizzle writes ``D###WTSC =
      D###DEXP**2 / s**4``, ``s`` the ratio of the output to the input pixel
      scale of the drizzle (``buildIVMmask`` in ``imageObject.py`` of
      drizzlepac), so it holds the drizzle's nominal ratio; it is reported,
      never used. Beyond :data:`WCS_SCALE_TOLERANCE` a note asks to check the
      declared pixel scales, except with the square kernel within
      :data:`LOCAL_SCALE_RANGE`, where the local scale makes a difference
      expected and the note says so;
    - ``exposure_time_spread``, the flux-weighted relative standard deviation
      of ``T`` over the fit region, with the weights ``max(image, 0)``: ``T``
      per pixel from the context map or, without it, proportional to the
      weight map median-filtered over blocks of :data:`WEIGHT_BLOCK_PIXELS`
      pixels. Above :data:`EXPOSURE_SPREAD_NOTE`, one gain cannot represent
      the holes and the chip edges in the fit region. The same spread of the
      raw weight map is recorded as ``weight_structure``: the pattern of the
      drizzle and thin lines of low weight change the sky scale and the gain
      of their pixels alike, which an external weight map is to represent; a
      note says so above :data:`WEIGHT_STRUCTURE_NOTE`.

    Parameters
    ----------
    header : astropy.io.fits.Header or mapping
        The header of the drizzled image.
    weight : ndarray, optional
        The weight map of the drizzle (WHT), non-negative.
    context : ndarray of int, optional
        The context map of the drizzle, ``(ny, nx)`` for at most 32 inputs or
        ``(planes, ny, nx)``.
    target : tuple of float
        ``(x, y)`` of the target in pixels; the pixel ``[j, i]`` has its
        centre at ``(i, j)``.
    fit_region : ndarray of bool
        True for the pixels of the fit region.
    sky_region : ndarray of bool
        True for the pixels of the sky region.
    image : ndarray
        The drizzled image, finite in both regions.
    input_pixel_scale : float
        The input pixel scale behind the geometry of the drizzle at the
        target, in arcseconds per pixel: for the square kernel the local
        projected scale, the square root of the local pixel area from the
        distortion solution or the pixel-area map of the calibrated
        exposures; for the Gaussian kernel the nominal scale of the camera,
        from which the drizzle sizes its kernel.
    input_pixel_scale_source : str
        Where ``input_pixel_scale`` comes from, non-empty: for example
        ``"nominal 0.05 arcsec, the scale of the drizzle's Gaussian kernel"``
        or ``"pixel-area map of the flt, square kernel"``.
    output_pixel_scale : float
        The pixel scale of the drizzled image, in arcseconds per pixel. When
        the header has a celestial WCS, its scale along each axis must agree
        with it within :data:`WCS_SCALE_TOLERANCE`.
    single_pointing : bool, default=False
        Whether the caller states that the product is one pointing, which the
        route needs without a context map.
    seed : int, optional
        Seed of the dither patterns of the resampling factor.
    witness_seed : int, default=WITNESS_SEED
        Seed of the simulated skies of the scatter of the witnesses, a
        non-negative integer. It changes neither the value nor the sigma of
        the route.

    Returns
    -------
    GainRoute
        The route ``"drizzle"``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the arrays differ in shape, a region is empty or holds non-finite
        pixels of the image, the weight map is negative or not finite, the
        context map has too few planes for the inputs of the header, the
        target lies outside the image, a declared scale is not positive and
        finite, the source of the input scale is empty, ``witness_seed`` is
        negative, the declared output scale contradicts the WCS of the
        header, or the sky region gives no sky correlation.
    """
    image_array = _image_array(image, "image")
    shape = image_array.shape
    fit = _region(fit_region, "fit_region", shape)
    sky = _region(sky_region, "sky_region", shape)

    for name, region in (("fit_region", fit), ("sky_region", sky)):
        if not np.all(np.isfinite(image_array[region])):
            raise ValueError(f"The image must be finite in the {name}.")

    weight_array = None

    if weight is not None:
        weight_array = _image_array(weight, "weight")

        if weight_array.shape != shape:
            raise ValueError(
                f"weight has the shape {weight_array.shape}, the image {shape}."
            )

        if not np.all(np.isfinite(weight_array)) or np.any(weight_array < 0.0):
            raise ValueError("weight must be finite and non-negative.")

    column, row = _target_pixel(target, shape)
    input_scale = _positive_number(input_pixel_scale, "input_pixel_scale")
    scale_source = _source_text(
        input_pixel_scale_source,
        "input_pixel_scale_source",
        "'nominal 0.05 arcsec, the scale of the drizzle's Gaussian kernel' or "
        "'pixel-area map of the flt, square kernel'",
    )
    output_scale = _positive_number(output_pixel_scale, "output_pixel_scale")

    if not isinstance(single_pointing, bool):
        raise TypeError(
            "single_pointing must be True or False, not "
            f"{type(single_pointing).__name__}."
        )

    seed = _integer(seed, "seed")
    witness_seed = _integer(witness_seed, "witness_seed")

    if witness_seed < 0:
        raise ValueError(
            f"witness_seed must be a non-negative integer, not {witness_seed}."
        )

    reading = read_drizzle_header(header)
    context_array = None

    if context is not None:
        context_array = _context_array(context, shape, reading.count)

    notes: list[str] = []
    wcs_scales = _wcs_pixel_scales(header, notes)

    if wcs_scales is not None:
        worst = max(abs(scale / output_scale - 1.0) for scale in wcs_scales)

        if worst > WCS_SCALE_TOLERANCE:
            raise ValueError(
                f"output_pixel_scale, {output_scale:.6g} arcsec, contradicts the "
                f"WCS of the header, {wcs_scales[0]:.6g} x {wcs_scales[1]:.6g} "
                f"arcsec per pixel, beyond {WCS_SCALE_TOLERANCE:.0%}: declare the "
                "pixel scale of the drizzled image."
            )

    scale_ratio = output_scale / input_scale
    inputs: dict[str, Any] = {
        "header": reading.record(),
        "target_pixel": [column, row],
        "input_pixel_scale": input_scale,
        "input_pixel_scale_source": scale_source,
        "output_pixel_scale": output_scale,
        "scale_ratio": scale_ratio,
        "wcs_pixel_scales": None if wcs_scales is None else list(wcs_scales),
        "wcs_scale_tolerance": WCS_SCALE_TOLERANCE,
        "single_pointing": single_pointing,
        "image_unit": "electrons per second (D###OUUN 'cps')",
        "seed": seed,
        "witness_seed": witness_seed,
    }
    witnesses: dict[str, Any] = {}

    if not reading.usable:
        return _not_applicable("drizzle", " ".join(reading.problems), inputs, notes)

    exposures = reading.exposures
    block = _square_about(row, column, shape, WEIGHT_BLOCK_PIXELS)

    if context_array is not None:
        shares = _context_shares(context_array, exposures, block)
        covering = [
            exposure
            for exposure in exposures
            if shares[exposure.root] > CONTEXT_COVERAGE_SHARE
        ]
        inputs.update(
            {
                "coverage": "context",
                "context_block": _square_record(block),
                "context_coverage_share": CONTEXT_COVERAGE_SHARE,
                "context_shares": shares,
            }
        )

        if not covering:
            return _not_applicable(
                "drizzle",
                "No exposure of the drizzle sets its bit in the context map over "
                f"more than {CONTEXT_COVERAGE_SHARE:.0%} of the block of "
                f"{WEIGHT_BLOCK_PIXELS} pixels about the target: the target has no "
                "data.",
                inputs,
                notes,
            )
    elif not single_pointing:
        return _not_applicable(
            "drizzle",
            "Without a context map the route counts every exposure of the header "
            "at the target, which holds only for a product of one pointing: give "
            "the context map, or state that the product is one pointing; the "
            "per-input WCS of AstroDrizzle's HDRTAB is not read by this version.",
            inputs,
            notes,
        )
    elif weight_array is None:
        return _not_applicable(
            "drizzle",
            "Neither a context map nor a weight map was given, so nothing checks "
            "which exposures cover the target: give one of them, or declare the "
            "gain.",
            inputs,
            notes,
        )
    else:
        inputs["coverage"] = "weight"
        covering = list(exposures)

    depth = at_target = math.nan

    if weight_array is not None:
        if not np.any(weight_array > 0.0):
            return _not_applicable(
                "drizzle", "The weight map holds no positive weight.", inputs, notes
            )

        about = weight_array[block]
        about = about[about > 0.0]

        if about.size == 0:
            return _not_applicable(
                "drizzle",
                "The weight map holds no positive weight about the target: the "
                "target has no data.",
                inputs,
                notes,
            )

        box = _square_about(row, column, shape, WEIGHT_DEPTH_BOX_PIXELS)
        boxed = weight_array[box]
        depth, mode_record = _full_depth_weight(boxed[boxed > 0.0])
        at_target = float(np.median(about))
        inputs.update(
            {
                "weight_block": _square_record(block),
                "weight_depth_box": _square_record(box),
                "weight_mode": mode_record,
                "weight_full_depth": depth,
                "weight_at_target": at_target,
            }
        )
        test = _error_weight_test(image_array, weight_array, fit, sky, depth)
        witnesses["error_weights"] = test

        if test["error_weights"]:
            return _not_applicable(
                "drizzle",
                f"The median weight of the {test['pixels']} brightest pixels of the "
                f"fit region is {test['depth_ratio']:.3g} of the local full depth, "
                f"below {ERROR_WEIGHT_DEPTH:g}: the weights hold the noise of the "
                "source, and the drizzle did not weight the exposures in "
                "proportion to their time. Give the inverse-variance weight map, "
                "or declare the gain.",
                inputs,
                notes,
                witnesses,
            )

    if context_array is None:
        n_header = len(exposures)
        n_weight = n_header * at_target / depth
        inputs.update(
            {
                "exposures_in_header": n_header,
                "exposures_from_weight": n_weight,
                "exposure_deficit_refusal": EXPOSURE_DEFICIT_REFUSAL,
                "exposure_excess_note": EXPOSURE_EXCESS_NOTE,
            }
        )

        if n_weight < n_header - EXPOSURE_DEFICIT_REFUSAL:
            return _not_applicable(
                "drizzle",
                f"The weight map counts {n_weight:.2f} exposures at the target "
                f"against the {n_header} of the header: declare the exposure time "
                "at the target or give the context map.",
                inputs,
                notes,
                witnesses,
            )

        if n_weight > n_header + EXPOSURE_EXCESS_NOTE:
            notes.append(
                f"The weight map counts {n_weight:.2f} exposures at the target, "
                f"more than the {n_header} of the header: the mode of the weights "
                "may not be the full depth of the product."
            )

    exposure_time = float(sum(exposure.exposure_time for exposure in covering))
    times = sorted({exposure.exposure_time for exposure in covering})

    if len(times) > 1:
        notes.append(
            "The exposures at the target have different exposure times "
            f"({', '.join(f'{time:g}' for time in times)} s); the model weights them "
            "equally, and g = T x K_res holds only when the drizzle weighted each "
            "exposure in proportion to its exposure time."
        )

    factor = drizzle_resampling_factor(
        reading.kernel, reading.pixfrac, scale_ratio, len(covering), seed=seed
    )
    value = exposure_time * factor.value
    sigma = math.hypot(factor.sd / factor.value, DRIZZLE_SYSTEMATIC)
    inputs.update(
        {
            "covering_exposures": [exposure.root for exposure in covering],
            "exposure_time": exposure_time,
            "resampling_factor": factor.record(),
            "systematic": DRIZZLE_SYSTEMATIC,
        }
    )
    witnesses.update(
        _exposure_spread(
            image_array, fit, context_array, exposures, weight_array, notes
        )
    )
    witnesses.update(
        _weight_witness(image_array, weight_array, sky, exposure_time, notes)
    )
    witnesses["weight_map"] = _weight_map_kind(
        witnesses["weight_factor"], factor.value, weight_array is not None, notes
    )
    witnesses.update(_sky_kernel_witness(image_array, sky, exposure_time, notes))
    witnesses.update(_weight_scale_witness(reading, scale_ratio, notes))
    scatter = _witness_scatter(image_array, weight_array, sky, witnesses, witness_seed)
    embedding = scatter["method"]["embedding"]

    if (
        embedding is not None
        and embedding["variance_after_clipping"] > 1.0 + EMBEDDING_CLIPPING_NOTE
    ):
        correlation = scatter["method"]["correlation"]
        notes.append(
            "The circulant embedding of the correlation of the sky region set "
            f"{embedding['negative_share']:.0%} of its eigenvalues to zero, which "
            "raised the variance of the simulated skies of the scatter of the "
            f"witnesses by {embedding['variance_after_clipping'] - 1.0:.0%}, more "
            f"than {EMBEDDING_CLIPPING_NOTE:.0%}: those skies do not have the "
            "measured correlation, and the scatter of the witnesses is uncertain "
            f"(the sky region has as few as {correlation['pair_minimum']} pixel "
            f"pairs at some lag up to {correlation['max_lag']})."
        )

    bracket, failure = _witness_bracket(
        value,
        sigma,
        exposure_time,
        witnesses,
        weight_array is not None,
        scatter,
        notes,
    )
    witnesses["bracket"] = bracket

    return _formula_route(
        "drizzle", value, sigma, inputs, witnesses, notes, failure=failure
    )


def jwst_resample_gain(
    *,
    detector_gain: float,
    effective_time: float,
    photmjsr: float,
    pixar_sr_out: float,
    pixar_sr_native: float,
    k_res: float,
    k_res_sigma: float,
    k_res_source: str,
) -> GainRoute:
    """Return the JWST route, the gain of a resampled JWST image.

    ``g = detector_gain x effective_time / photmjsr x (pixar_sr_out /
    pixar_sr_native) x k_res``, in electrons per MJy/sr. The pipeline's photom
    step converts the count rate into surface brightness with ``PHOTMJSR``,
    "the conversion from DN/s to MJy/sr", and records the average pixel area
    in steradians as ``PIXAR_SR``
    (https://jwst-pipeline.readthedocs.io/en/stable/jwst/photom/main.html);
    the resample step drizzles the calibrated exposures "via the drizzle
    method" (https://jwst-pipeline.readthedocs.io/en/stable/jwst/resample/main.html),
    which conserves surface brightness, so that one output pixel of solid
    angle ``pixar_sr_out`` collects ``pixar_sr_out / pixar_sr_native`` native
    pixels. ``k_res`` is the correlation sum of the resampling, from
    :func:`drizzle_resampling_factor` or declared.

    ``effective_time`` is the slope time of the ramps summed over the
    exposures that cover the target, not ``EXPTIME``. ``k_res`` is the
    correlation sum of the whole chain, the inter-pixel capacitance of the
    detector followed by the resampling: a coupling ``alpha`` of each pixel
    to its four nearest neighbours multiplies the variance of a native pixel
    at a fixed number of photons by ``sum k**2``, about ``1 - 8 alpha``, ``k``
    the kernel of the coupling, with ``alpha`` taken from the JWST
    documentation of the detector; it leaves the large scales unchanged, so
    the sum of the chain lies between that of the resampling and that sum
    divided by ``sum k**2``, the second for output pixels as small as the
    native ones.

    ``sigma`` adds in quadrature :data:`JWST_RESAMPLE_SYSTEMATIC` and
    ``k_res_sigma``. The systematic sits at the voting limit, so any
    uncertainty of ``k_res`` above zero removes the vote: right while no
    resampled JWST image has been checked against the route.

    The route is the formula only: every input is declared, and it reads no
    header, because no resampled JWST image has been checked against it.

    Parameters
    ----------
    detector_gain : float
        Electrons per DN of the detector.
    effective_time : float
        Slope time of the ramps summed over the exposures that cover the
        target, in seconds.
    photmjsr : float
        ``PHOTMJSR``, MJy/sr per DN/s.
    pixar_sr_out, pixar_sr_native : float
        Solid angle of an output pixel and of a native pixel, in steradians.
    k_res : float
        Correlation sum of the resampling, with the inter-pixel capacitance.
    k_res_sigma : float
        Relative standard deviation of ``k_res``, zero or positive.
    k_res_source : str
        Where ``k_res`` and its uncertainty come from, non-empty.

    Returns
    -------
    GainRoute
        The route ``"jwst_resample"``, with ``sigma`` from the stated
        :data:`JWST_RESAMPLE_SYSTEMATIC` and ``k_res_sigma``.

    Raises
    ------
    TypeError
        If an input is not a number, or ``k_res_source`` not a string.
    ValueError
        If an input is not positive and finite, ``k_res_sigma`` is negative
        or not finite, or ``k_res_source`` is empty.
    """
    declared = {
        "detector_gain": _positive_number(detector_gain, "detector_gain"),
        "effective_time": _positive_number(effective_time, "effective_time"),
        "photmjsr": _positive_number(photmjsr, "photmjsr"),
        "pixar_sr_out": _positive_number(pixar_sr_out, "pixar_sr_out"),
        "pixar_sr_native": _positive_number(pixar_sr_native, "pixar_sr_native"),
        "k_res": _positive_number(k_res, "k_res"),
        "k_res_sigma": _non_negative_number(k_res_sigma, "k_res_sigma"),
        "k_res_source": _source_text(
            k_res_source,
            "k_res_source",
            "'drizzle_resampling_factor with the kernel of the resample step'",
        ),
    }
    value = (
        declared["detector_gain"]
        * declared["effective_time"]
        / declared["photmjsr"]
        * (declared["pixar_sr_out"] / declared["pixar_sr_native"])
        * declared["k_res"]
    )
    sigma = math.hypot(JWST_RESAMPLE_SYSTEMATIC, declared["k_res_sigma"])
    inputs = {
        **declared,
        "image_unit": "MJy/sr",
        "systematic": JWST_RESAMPLE_SYSTEMATIC,
    }
    notes = [
        "No resampled JWST image has been checked against this route: every input "
        "is declared and no header is read."
    ]

    return _formula_route("jwst_resample", value, sigma, inputs, {}, notes)


def coadd_gain(
    ccds: Any,
    *,
    band: str,
    target_radec: tuple[float, float],
    image_unit_per_nmgy: float = 1.0,
    k_res: float,
    k_res_sigma: float,
    k_res_source: str,
) -> GainRoute:
    """Return the coadd route, the gain of a coadd of exposures.

    The exposures are the rows of a table with the columns of the Legacy
    Surveys file ``survey-ccds`` (DR10 file documentation,
    https://www.legacysurvey.org/dr10/files/; the per-brick
    ``legacysurvey-<brick>-ccds.fits`` "Contains the same columns as"
    survey-ccds) in the band, with ``ccd_cuts == 0`` ("Bit mask describing
    CCD image quality"), whose TAN WCS (``crval1``, ``crval2``, ``crpix1``,
    ``crpix2``, ``cd1_1`` to ``cd2_2``) covers the target: its pixel, counted
    from zero, lies within ``[-0.5, width - 0.5] x [-0.5, height - 0.5]``.
    For each covering row ``i``:

    - ``C_i = exptime 10**(0.4 (zpt - 22.5))`` counts per nanomaggy: the
      zero point is "the magnitude of a source that would contribute one
      count per second to the image", ``exptime`` the "Exposure time in
      seconds", and one nanomaggy has an AB magnitude of 22.5 (DR10
      description, https://www.legacysurvey.org/dr10/description/);
    - ``B_i = ccdskycounts x exptime / C_i``, the sky in nanomaggies per
      pixel, ``ccdskycounts`` being the "Mean sky counts level per pixel
      (AVSKY divided by EXPTIME; ADU/sec)";
    - ``G_i = B_i / sig1_i**2``, electrons per nanomaggy from the photon
      noise of the sky, ``sig1`` being the "Median per-pixel error standard
      deviation, in nanomaggies"; the read noise makes it low. The electrons
      per count ``G_i / C_i`` are recorded;
    - ``w_i = 1 / sig1_i**2``, the inverse-variance weight of the coadd.

    ``g_coadd = (sum w)**2 / sum(w**2 / G_i)`` electrons per nanomaggy, the
    gain of the weighted mean of the exposures, and ``g = k_res g_coadd /
    image_unit_per_nmgy``: an image in ``k`` units per nanomaggy has
    ``g_image = g_nmgy / k``. ``sigma`` adds in quadrature
    :data:`COADD_SYSTEMATIC` and ``k_res_sigma``, the relative uncertainty of
    the declared ``k_res``.

    The route does not apply when no row covers the target, when two
    covering rows share an exposure number (the coverage is ambiguous), or
    when the sky of a covering row is below ``SKY_LEVEL_GUARD`` times its
    ``sig1``, since its noise is then not that of the sky. It adds a note
    when the electrons per count of the covering rows spread by more than
    :data:`ELECTRONS_PER_COUNT_SPREAD_NOTE`, ``max / min - 1``.

    Parameters
    ----------
    ccds : astropy.table.Table, FITS_rec or structured ndarray
        The table of exposures, with the columns :data:`COADD_COLUMNS`.
    band : str
        The band, as the column ``filter`` writes it.
    target_radec : tuple of float
        Right ascension and declination of the target, in degrees.
    image_unit_per_nmgy : float, optional
        Units of the image per nanomaggy.
    k_res : float
        Correlation sum of the resampling of the coadd, declared or measured
        by the caller.
    k_res_sigma : float
        Relative standard deviation of ``k_res``, zero or positive.
    k_res_source : str
        Where ``k_res`` and its uncertainty come from, non-empty.

    Returns
    -------
    GainRoute
        The route ``"coadd"``, with ``sigma`` from the stated
        :data:`COADD_SYSTEMATIC` and ``k_res_sigma``.

    Raises
    ------
    TypeError
        If ``ccds`` is not a table with named columns or an argument has the
        wrong type.
    ValueError
        If the band is empty, the target is not a valid sky position, a
        declared number is not positive and finite, ``k_res_sigma`` is
        negative or not finite, or ``k_res_source`` is empty.
    """
    names = getattr(getattr(ccds, "dtype", None), "names", None)

    if names is None:
        raise TypeError(
            "ccds must be a table with named columns (an astropy Table, a FITS_rec "
            f"or a structured array), not {type(ccds).__name__}."
        )

    if not isinstance(band, str):
        raise TypeError(f"band must be a string, not {type(band).__name__}.")

    band = band.strip()

    if not band:
        raise ValueError("band must not be empty.")

    ra, dec = _sky_position(target_radec)
    unit = _positive_number(image_unit_per_nmgy, "image_unit_per_nmgy")
    k = _positive_number(k_res, "k_res")
    k_sigma = _non_negative_number(k_res_sigma, "k_res_sigma")
    k_source = _source_text(
        k_res_source,
        "k_res_source",
        "'declared from the resampling kernel of the coadd'",
    )
    inputs: dict[str, Any] = {
        "band": band,
        "target_radec": [ra, dec],
        "image_unit_per_nmgy": unit,
        "k_res": k,
        "k_res_sigma": k_sigma,
        "k_res_source": k_source,
        "rows": len(ccds),
        "systematic": COADD_SYSTEMATIC,
    }
    missing = [name for name in COADD_COLUMNS if name not in names]

    if missing:
        return _not_applicable(
            "coadd",
            f"The table of exposures lacks the columns {', '.join(missing)}: give "
            "the survey-ccds table of the coadd.",
            inputs,
            [],
        )

    filters = [_cell_text(value) for value in ccds["filter"]]
    in_band = [index for index, value in enumerate(filters) if value == band]
    good = [index for index in in_band if int(ccds["ccd_cuts"][index]) == 0]
    inputs["rows_in_band"] = len(in_band)
    inputs["rows_in_band_with_ccd_cuts"] = len(in_band) - len(good)

    if not in_band:
        return _not_applicable(
            "coadd",
            f"No row of the table is in the band {band!r}; the table holds "
            f"{', '.join(sorted(set(filters))) or 'no band'}.",
            inputs,
            [],
        )

    covering = []
    invalid = []

    for index in good:
        numbers = {
            name: float(ccds[name][index])
            for name in COADD_COLUMNS
            if name not in ("filter", "ccd_cuts", "expnum", "ccdname")
        }

        if not all(math.isfinite(number) for number in numbers.values()):
            invalid.append(index)
            continue

        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [numbers["crval1"], numbers["crval2"]]
        wcs.wcs.crpix = [numbers["crpix1"], numbers["crpix2"]]
        wcs.wcs.cd = [
            [numbers["cd1_1"], numbers["cd1_2"]],
            [numbers["cd2_1"], numbers["cd2_2"]],
        ]
        x, y = (float(v) for v in wcs.wcs_world2pix(np.array([[ra, dec]]), 0)[0])

        if (
            -0.5 <= x <= numbers["width"] - 0.5
            and -0.5 <= y <= numbers["height"] - 0.5
        ):
            covering.append((index, numbers, [x, y]))

    if invalid:
        return _not_applicable(
            "coadd",
            f"The rows {', '.join(str(index) for index in invalid)} of the band "
            "hold non-finite numbers: give a valid table of exposures.",
            inputs,
            [],
        )

    inputs["covering_rows"] = len(covering)

    if not covering:
        return _not_applicable(
            "coadd",
            f"No row of the band {band!r} with ccd_cuts == 0 covers the target: "
            "declare the gain.",
            inputs,
            [],
        )

    expnums = [int(ccds["expnum"][index]) for index, _, _ in covering]
    repeated = sorted({expnum for expnum in expnums if expnums.count(expnum) > 1})

    if repeated:
        return _not_applicable(
            "coadd",
            f"Two covering rows share the exposure {', '.join(map(str, repeated))}: "
            "the coverage of the target is ambiguous; declare the gain.",
            inputs,
            [],
        )

    rows = []
    faint = []

    for (index, numbers, pixel), expnum in zip(covering, expnums):
        counts_per_nmgy = numbers["exptime"] * 10.0 ** (
            0.4 * (numbers["zpt"] - NANOMAGGY_AB_MAGNITUDE)
        )
        sky = numbers["ccdskycounts"] * numbers["exptime"] / counts_per_nmgy
        sig1 = numbers["sig1"]
        entry = {
            "row": index,
            "expnum": expnum,
            "ccdname": _cell_text(ccds["ccdname"][index]),
            "exptime": numbers["exptime"],
            "zpt": numbers["zpt"],
            "sig1": sig1,
            "ccdskycounts": numbers["ccdskycounts"],
            "target_pixel": pixel,
            "counts_per_nanomaggy": counts_per_nmgy,
            "sky_nanomaggies": sky,
        }

        positive = numbers["exptime"] > 0.0 and sig1 > 0.0

        if not positive or sky < SKY_LEVEL_GUARD * sig1:
            faint.append(f"{expnum} ({entry['ccdname']})")
        else:
            gain = sky / sig1**2
            entry.update(
                {
                    "electrons_per_nanomaggy": gain,
                    "electrons_per_count": gain / counts_per_nmgy,
                    "weight": 1.0 / sig1**2,
                }
            )

        rows.append(entry)

    inputs["covering"] = rows
    inputs["sky_level_guard"] = SKY_LEVEL_GUARD

    if faint:
        return _not_applicable(
            "coadd",
            f"The sky of the exposures {', '.join(faint)} is below {SKY_LEVEL_GUARD:g} "
            "times their sig1, or their exposure time or sig1 is not positive: "
            "their noise is not that of the sky; declare the gain.",
            inputs,
            [],
        )

    weights = np.array([entry["weight"] for entry in rows])
    gains = np.array([entry["electrons_per_nanomaggy"] for entry in rows])
    coadd = float(weights.sum() ** 2 / np.sum(weights**2 / gains))
    per_count = [entry["electrons_per_count"] for entry in rows]
    low, high = float(min(per_count)), float(max(per_count))
    spread = high / low - 1.0
    inputs["coadd_electrons_per_nanomaggy"] = coadd
    witnesses = {
        "electrons_per_count_range": [low, high],
        "electrons_per_count_spread": spread,
        "electrons_per_count_spread_note": ELECTRONS_PER_COUNT_SPREAD_NOTE,
    }
    notes = [
        "Each exposure's gain comes from the photon noise of its sky; read noise "
        "makes it low."
    ]

    if spread > ELECTRONS_PER_COUNT_SPREAD_NOTE:
        notes.append(
            f"The electrons per count of the covering rows, from the photon noise "
            f"of their sky, spread by {spread:.0%} ({low:.4g} to {high:.4g}): check "
            "the sky level and sig1 of the rows, since the read noise lowers each "
            "row by its own share."
        )

    sigma = math.hypot(COADD_SYSTEMATIC, k_sigma)

    return _formula_route("coadd", k * coadd / unit, sigma, inputs, witnesses, notes)


def sdss_frame_gain(
    frame_header: Mapping[str, Any],
    calibration_vector: NDArray[np.floating],
    *,
    target_column: int,
    camera_gain: float,
    dark_variance: float,
) -> GainRoute:
    """Return the native-frame route, the gain of an SDSS corrected frame.

    ``g = camera_gain / calibration_vector[target_column]`` electrons per
    nanomaggy. The frame is "in nanomaggies" and its calibration vector
    "Translates the counts in the original image into nanomaggies", one value
    per column, while ``nelec= dn*gain`` gives the electrons of the counts
    ``dn`` (the SDSS data model of ``frame`` files,
    :data:`SDSS_FRAME_DOCUMENTATION`). The frame header holds neither the
    gain nor the dark variance; that page tabulates both by camera column and
    filter, and the caller declares them. The dark variance also depends on
    the run for some columns and filters: for the camera column 4 in the
    ``i`` band the page gives 6.25 for the runs below 1500 and 7.5625 above,
    so the caller reads it for the run of the frame. The dark variance in the
    unit of the image, ``dark_variance x calibration_vector[target_column]**2``
    nanomaggies squared, after ``dn_err= sqrt(dn/gain+darkVariance)`` and
    ``img_err= dn_err*cimg``, is recorded for the witness from the sky level
    that the gain stage computes.

    Parameters
    ----------
    frame_header : astropy.io.fits.Header or mapping
        The header of the frame image.
    calibration_vector : ndarray
        The calibration vector, nanomaggies per count of each column.
    target_column : int
        The column of the target, counted from zero.
    camera_gain : float
        Electrons per count of the camera column and filter.
    dark_variance : float
        Dark variance of the camera column and filter for the run of the
        frame, in counts squared.

    Returns
    -------
    GainRoute
        The route ``"native_frame"``, with ``sigma`` the stated
        :data:`NATIVE_FRAME_SYSTEMATIC`.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the vector is not one-dimensional, positive and finite, its length
        differs from ``NAXIS1``, the column is out of range, or a declared
        number is not positive and finite.
    """
    if not isinstance(frame_header, Mapping):
        raise TypeError(
            "frame_header must be an astropy.io.fits.Header or a mapping, not "
            f"{type(frame_header).__name__}."
        )

    vector = np.asarray(calibration_vector)

    if vector.ndim != 1 or not np.issubdtype(vector.dtype, np.number):
        raise ValueError("calibration_vector must be a one-dimensional numeric array.")

    vector = vector.astype(float)

    if not np.all(np.isfinite(vector)) or np.any(vector <= 0.0):
        raise ValueError("calibration_vector must hold positive finite values.")

    width = _card(frame_header, "NAXIS1")

    if isinstance(width, bool) or not isinstance(width, (int, np.integer)):
        raise ValueError(
            f"The frame header must give NAXIS1 as an integer, not {width!r}."
            if width is not _MISSING
            else "The frame header has no NAXIS1."
        )

    if int(width) != vector.size:
        raise ValueError(
            f"The calibration vector holds {vector.size} values, but the frame has "
            f"NAXIS1 = {int(width)} columns."
        )

    column = _integer(target_column, "target_column")

    if not 0 <= column < vector.size:
        raise ValueError(
            f"target_column must lie within 0 to {vector.size - 1}, not {column}."
        )

    gain = _positive_number(camera_gain, "camera_gain")
    dark = _positive_number(dark_variance, "dark_variance")
    unit = _header_text(_card(frame_header, "BUNIT"))
    calibration = float(vector[column])
    inputs: dict[str, Any] = {
        "bunit": unit,
        "naxis1": int(width),
        "target_column": column,
        "calibration": calibration,
        "camera_gain": gain,
        "dark_variance": dark,
        "dark_variance_image_unit": dark * calibration**2,
        "systematic": NATIVE_FRAME_SYSTEMATIC,
    }

    for keyword in ("FILTER", "CAMCOL", "RUN"):
        card = _card(frame_header, keyword)

        if card is not _MISSING:
            inputs[keyword.lower()] = _json_scalar(card)

    if unit is None or unit.lower() != "nanomaggy":
        return _not_applicable(
            "native_frame",
            f"The frame is in {unit!r}, not in nanomaggy: the route applies to "
            "SDSS corrected frames; declare the gain.",
            inputs,
            [],
        )

    notes = [
        "The camera gain and the dark variance are declared: the frame header "
        "holds neither."
    ]

    return _formula_route(
        "native_frame", gain / calibration, NATIVE_FRAME_SYSTEMATIC, inputs, {}, notes
    )


def _formula_route(
    name: str,
    value: float,
    sigma: float,
    inputs: Mapping[str, Any],
    witnesses: Mapping[str, Any],
    notes: list[str],
    *,
    failure: str = "",
) -> GainRoute:
    """Return an applicable formula route.

    The route votes within the voting limit unless one of its own checks
    failed, as ``failure`` says; such a route never stops a gain, its veto
    rule ``"none"``, while a route that does not vote only because of its
    sigma keeps ``"two_sided"``.
    """
    reasons = [failure] if failure else []

    if not sigma <= VOTING_SIGMA:
        reasons.append(_NOT_VOTING)

    return GainRoute(
        name=name,
        applicable=True,
        value=float(value),
        sigma=float(sigma),
        voting=not reasons,
        veto="none" if failure else "two_sided",
        reason="; ".join(reasons),
        inputs=inputs,
        witnesses=witnesses,
        notes=tuple(notes),
    )


def _not_applicable(
    name: str,
    reason: str,
    inputs: Mapping[str, Any],
    notes: list[str],
    witnesses: Mapping[str, Any] | None = None,
) -> GainRoute:
    """Return a route that does not apply, with its reason."""
    return GainRoute(
        name=name,
        applicable=False,
        value=None,
        sigma=None,
        voting=False,
        reason=reason,
        inputs=inputs,
        witnesses={} if witnesses is None else witnesses,
        notes=tuple(notes),
    )


def _positive_number(value: Any, name: str) -> float:
    """Return a declared number, which must be positive and finite."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a number, not {type(value).__name__}.")

    number = float(value)

    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive and finite, not {number!r}.")

    return number


def _non_negative_number(value: Any, name: str) -> float:
    """Return a declared number, which must be zero or positive and finite."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a number, not {type(value).__name__}.")

    number = float(value)

    if not math.isfinite(number) or number < 0.0:
        raise ValueError(
            f"{name} must be zero or positive and finite, not {number!r}."
        )

    return number


def _source_text(value: Any, name: str, example: str) -> str:
    """Return a declared source, which must be a non-empty string."""
    if not isinstance(value, str):
        raise TypeError(
            f"{name} must be a string that says where the value comes from, not "
            f"{type(value).__name__}."
        )

    text = value.strip()

    if not text:
        raise ValueError(
            f"{name} must say where the value comes from, for example {example}; "
            "it is empty."
        )

    return text


def _integer(value: Any, name: str) -> int:
    """Return an integer argument."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, not {type(value).__name__}.")

    return int(value)


def _card(header: Mapping[str, Any], keyword: str) -> Any:
    """Return the value of a keyword, or ``_MISSING`` when it is absent."""
    return header[keyword] if keyword in header else _MISSING


def _header_text(value: Any) -> str | None:
    """Return a non-empty stripped string value, else None."""
    if isinstance(value, str) and value.strip():
        return value.strip()

    return None


def _header_number(value: Any) -> float | None:
    """Return a finite real header value as a float, else None."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return None

    number = float(value)

    return number if math.isfinite(number) else None


def _json_scalar(value: Any) -> Any:
    """Return a header value as a JSON scalar."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, (int, np.integer)):
        return int(value)

    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None

    return str(value)


def _cell_text(value: Any) -> str:
    """Return the text of a table cell, stripped."""
    if isinstance(value, bytes):
        value = value.decode("ascii")

    return str(value).strip()


def _shared(values: set[Any]) -> Any:
    """Return the only element of a set, or None when it has none or several."""
    return next(iter(values)) if len(values) == 1 else None


def _listing(items: list[str], limit: int = 12) -> str:
    """Return a list of names for a message, cut after ``limit`` names."""
    if len(items) <= limit:
        return ", ".join(items)

    return ", ".join(items[:limit]) + f" and {len(items) - limit} more"


def _units(inputs: list[DrizzleInput], attribute: str) -> str:
    """Return the distinct units of the inputs for a message."""
    units = sorted({getattr(entry, attribute) for entry in inputs})

    return ", ".join(repr(unit) for unit in units)


def _file_stem(data: str) -> str:
    """Return a file name without directory, extension and bracketed extension."""
    name = re.sub(r"\[[^\]]*\]$", "", data.strip())
    name = re.split(r"[/$]", name)[-1]

    for suffix in _FILE_EXTENSIONS:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]

    return name


def _exposure_root(data: str) -> str:
    """Return the exposure root of an input file name."""
    stem = _file_stem(data)
    marker = _ROOT_MARKER.search(stem)

    return stem[: marker.start()] if marker else stem


def _image_array(value: Any, name: str) -> FloatArray:
    """Return a two-dimensional real array as floats."""
    array = np.asarray(value)

    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional, not {array.ndim}-D.")

    real = np.issubdtype(array.dtype, np.floating) or np.issubdtype(
        array.dtype, np.integer
    )

    if not real:
        raise TypeError(f"{name} must hold real numbers, not {array.dtype}.")

    return array.astype(float)


def _region(value: Any, name: str, shape: tuple[int, ...]) -> NDArray[np.bool_]:
    """Return a boolean region of the image's shape, with at least one pixel."""
    region = np.asarray(value)

    if region.dtype != np.bool_:
        raise TypeError(f"{name} must be a boolean array, not {region.dtype}.")

    if region.shape != shape:
        raise ValueError(f"{name} has the shape {region.shape}, the image {shape}.")

    if not np.any(region):
        raise ValueError(f"{name} holds no pixel.")

    return region


def _target_pixel(target: Any, shape: tuple[int, ...]) -> tuple[int, int]:
    """Return the column and the row of the pixel that holds ``(x, y)``."""
    if (
        not isinstance(target, (tuple, list, np.ndarray))
        or len(target) != 2
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))
            for value in target
        )
    ):
        raise TypeError("target must be a pair of numbers (x, y).")

    x, y = (float(value) for value in target)

    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("target must be finite.")

    column, row = int(math.floor(x + 0.5)), int(math.floor(y + 0.5))

    if not (0 <= row < shape[0] and 0 <= column < shape[1]):
        raise ValueError(f"The target ({x:g}, {y:g}) lies outside the image.")

    return column, row


def _context_array(
    value: Any, shape: tuple[int, ...], count: int | None
) -> NDArray[np.integer]:
    """Return the context map as a three-dimensional view, planes first."""
    context = np.asarray(value)

    if not np.issubdtype(context.dtype, np.integer) or context.dtype.itemsize < 4:
        raise TypeError(
            f"context must hold integers of 32 or 64 bits, not {context.dtype}."
        )

    if context.ndim == 2:
        context = context[None]

    if context.ndim != 3 or context.shape[1:] != shape:
        raise ValueError(
            f"context has the shape {np.asarray(value).shape}; expected {shape} or "
            f"(planes,) + {shape}."
        )

    needed = 1 if count is None else (count - 1) // 32 + 1

    if context.shape[0] < needed:
        raise ValueError(
            f"The header lists {count} inputs, which need {needed} planes of the "
            f"context map; it has {context.shape[0]}."
        )

    return context


def _context_bits(
    context: NDArray[np.integer],
    number: int,
    pixels: tuple[NDArray[np.intp], NDArray[np.intp]],
) -> NDArray[np.bool_]:
    """Return whether the input numbered ``number`` set its bit at ``pixels``."""
    plane, bit = divmod(number - 1, 32)
    values = context[plane][pixels].astype(np.int64)

    return (values & (1 << bit)) != 0


def _full_depth_weight(positive: FloatArray) -> tuple[float, dict[str, Any]]:
    """Return the mode of the positive weights and the record of its histogram."""
    median = float(np.median(positive))
    width = WEIGHT_MODE_BIN * median
    edges = np.arange(int(round(WEIGHT_MODE_RANGE / WEIGHT_MODE_BIN)) + 1) * width
    counts, _ = np.histogram(positive, bins=edges)
    smooth = np.convolve(
        counts, np.ones(WEIGHT_MODE_SMOOTHING) / WEIGHT_MODE_SMOOTHING, mode="same"
    )
    peak = int(np.argmax(smooth))
    mode = float(0.5 * (edges[peak] + edges[peak + 1]))

    return mode, {
        "median": median,
        "bin_fraction_of_median": WEIGHT_MODE_BIN,
        "range_in_medians": WEIGHT_MODE_RANGE,
        "smoothing_bins": WEIGHT_MODE_SMOOTHING,
        "mode": mode,
        "pixels": int(positive.size),
    }


def _flux_weighted_spread(values: FloatArray, image: FloatArray) -> float | None:
    """Return the flux-weighted relative standard deviation of ``values``."""
    flux = np.maximum(image, 0.0)
    total = float(flux.sum())

    if not total > 0.0:
        return None

    mean = float(np.sum(flux * values) / total)

    if not mean > 0.0:
        return None

    return float(np.sqrt(np.sum(flux * (values - mean) ** 2) / total) / mean)


def _square_about(
    row: int, column: int, shape: tuple[int, ...], side: int
) -> tuple[slice, slice]:
    """Return the square of odd ``side`` centred on a pixel, clipped to the array."""
    half = side // 2

    return (
        slice(max(0, row - half), min(shape[0], row + half + 1)),
        slice(max(0, column - half), min(shape[1], column + half + 1)),
    )


def _square_record(square: tuple[slice, slice]) -> dict[str, list[int]]:
    """Return the rows and columns of a square, ``[start, stop)``, for a record."""
    rows, columns = square

    return {"rows": [rows.start, rows.stop], "columns": [columns.start, columns.stop]}


def _context_shares(
    context: NDArray[np.integer],
    exposures: tuple[DrizzleExposure, ...],
    block: tuple[slice, slice],
) -> dict[str, float]:
    """Return, for each exposure, the share of the block where an input of it
    set its bit in the context map."""
    rows, columns = np.mgrid[block]
    pixels = (rows.ravel(), columns.ravel())
    shares = {}

    for exposure in exposures:
        bits = [_context_bits(context, number, pixels) for number in exposure.inputs]
        shares[exposure.root] = float(np.mean(np.logical_or.reduce(bits)))

    return shares


def _error_weight_test(
    image: FloatArray,
    weight: FloatArray,
    fit: NDArray[np.bool_],
    sky: NDArray[np.bool_],
    depth: float,
) -> dict[str, Any]:
    """Return the test of error weights: the median weight of the brightest
    pixels of the fit region against the local full depth."""
    values = image[fit]
    level = float(np.median(image[sky]))
    scale = float(robust_sigma(image[sky]))
    count = min(
        values.size,
        max(ERROR_WEIGHT_MINIMUM_PIXELS, math.ceil(ERROR_WEIGHT_SHARE * values.size)),
    )
    brightest = np.argsort(-values, kind="stable")[:count]
    median_weight = float(np.median(weight[fit][brightest]))
    height = float(values[brightest].min()) - level
    record: dict[str, Any] = {
        "brightest_share": ERROR_WEIGHT_SHARE,
        "minimum_pixels": ERROR_WEIGHT_MINIMUM_PIXELS,
        "sky_scales": ERROR_WEIGHT_SKY_SCALES,
        "depth_limit": ERROR_WEIGHT_DEPTH,
        "pixels": count,
        "sky_level": level,
        "sky_scale": scale,
        "faintest_in_sky_scales": height / scale if scale > 0.0 else None,
        "median_weight": median_weight,
        "local_full_depth": depth,
        "depth_ratio": median_weight / depth,
        "decisive": False,
        "error_weights": False,
        "why_not_decisive": None,
    }

    if count < ERROR_WEIGHT_MINIMUM_PIXELS:
        record["why_not_decisive"] = (
            f"the fit region holds {count} pixels, fewer than "
            f"{ERROR_WEIGHT_MINIMUM_PIXELS}"
        )
    elif not scale > 0.0:
        record["why_not_decisive"] = "the sky region has no scatter"
    elif not height > ERROR_WEIGHT_SKY_SCALES * scale:
        record["why_not_decisive"] = (
            f"the faintest of the brightest pixels lies {height / scale:.3g} sky "
            f"scales above the sky level, not more than {ERROR_WEIGHT_SKY_SCALES:g}"
        )
    else:
        record["decisive"] = True
        record["error_weights"] = record["depth_ratio"] < ERROR_WEIGHT_DEPTH

    return record


def _block_median_weights(weight: FloatArray, fit: NDArray[np.bool_]) -> FloatArray:
    """Return the weight map median-filtered over blocks, at the fit pixels.

    The filter runs on the bounding box of the fit region with a margin of
    half a block, clipped to the array, which gives at the fit pixels the
    values of the filter over the whole array.
    """
    rows, columns = np.nonzero(fit)
    half = WEIGHT_BLOCK_PIXELS // 2
    box = tuple(
        slice(max(0, int(low) - half), min(size, int(high) + half + 1))
        for low, high, size in (
            (rows.min(), rows.max(), fit.shape[0]),
            (columns.min(), columns.max(), fit.shape[1]),
        )
    )
    filtered = median_filter(weight[box], size=WEIGHT_BLOCK_PIXELS, mode="nearest")

    return filtered[fit[box]]


def _exposure_spread(
    image: FloatArray,
    fit: NDArray[np.bool_],
    context: NDArray[np.integer] | None,
    exposures: tuple[DrizzleExposure, ...],
    weight: FloatArray | None,
    notes: list[str],
) -> dict[str, Any]:
    """Return the spread of the exposure time over the fit region, and that of
    the raw weights."""
    if context is not None:
        pixels = np.nonzero(fit)
        times = sum(
            exposure.exposure_time
            * np.logical_or.reduce(
                [_context_bits(context, number, pixels) for number in exposure.inputs]
            )
            for exposure in exposures
        )
        spread = _flux_weighted_spread(np.asarray(times, dtype=float), image[fit])
        source = "context map"
    else:
        spread = _flux_weighted_spread(_block_median_weights(weight, fit), image[fit])
        source = (
            f"weight map median-filtered over blocks of {WEIGHT_BLOCK_PIXELS} pixels"
        )

    structure = None

    if weight is not None:
        structure = _flux_weighted_spread(weight[fit], image[fit])

    if spread is None:
        notes.append(
            "The fit region holds no positive flux, or no exposure: the spread of "
            "the exposure time over it is not computed."
        )
    elif spread > EXPOSURE_SPREAD_NOTE:
        notes.append(
            f"The exposure time varies by {spread:.0%} (flux-weighted standard "
            "deviation) over the fit region: one gain cannot represent the holes "
            "and the chip edges there."
        )

    if structure is not None and structure > WEIGHT_STRUCTURE_NOTE:
        notes.append(
            f"The raw weights vary by {structure:.0%} (flux-weighted standard "
            "deviation) over the fit region: structure of the weight map, such as "
            "the pattern of the drizzle and thin lines of low weight, which changes "
            "the sky scale and the gain of its pixels alike and which one sky scale "
            "and one gain do not represent."
        )

    return {
        "exposure_time_spread": spread,
        "exposure_time_spread_from": source,
        "weight_structure": structure,
    }


def _weight_map_kind(
    factor: float | None, resampling_factor: float, given: bool, notes: list[str]
) -> dict[str, Any] | None:
    """Return what the weight map is, from ``F_w / K_res``, and whether ``F_w``
    is a witness.

    Within :data:`INVERSE_VARIANCE_RANGE` the map is an inverse variance and
    ``F_w`` the lower witness of the gain: an estimate of ``K_res`` within a
    few per cent when the weights hold every term of the noise of the sky,
    above it when the coverage of the exposures is uneven, and a bound from
    below only when the weights leave terms of the noise out.
    """
    if not given:
        return None

    low, high = INVERSE_VARIANCE_RANGE
    record: dict[str, Any] = {
        "inverse_variance_range": [low, high],
        "ratio_to_resampling_factor": None,
    }

    if factor is None:
        record.update(
            {
                "kind": "unclassified",
                "weight_factor_is_witness": False,
                "why": "The weight factor is not computed, so the weight map is not "
                "classified and bounds nothing.",
            }
        )
        return record

    ratio = factor / resampling_factor
    record["ratio_to_resampling_factor"] = ratio

    if low <= ratio <= high:
        notes.append(
            f"The weight map reads as an inverse variance (F_w / K_res = {ratio:.3g}): "
            "g = T x K_res assumes equal weights of the exposures at the target, and "
            "a coefficient of variation c of those weights makes g high by the "
            "factor 1 + c**2, 1 per cent at c = 0.1 and 4 per cent at c = 0.2."
        )
        record.update(
            {
                "kind": "inverse_variance",
                "weight_factor_is_witness": True,
                "why": f"F_w / K_res lies within [{low:g}, {high:g}]: the weight map "
                "is an inverse variance of the image, and F_w is the lower witness "
                "of the gain. It estimates K_res within a few per cent when the "
                "weights hold every term of the noise of the sky, lies above it "
                "when the coverage of the exposures is uneven, and bounds it from "
                "below only when the weights leave terms of the noise out.",
            }
        )
    else:
        record.update(
            {
                "kind": "exposure_time",
                "weight_factor_is_witness": False,
                "why": f"F_w / K_res lies outside [{low:g}, {high:g}]: the weight map "
                "is not an inverse variance of the image but a map of exposure "
                "time, so F_w is no witness of K_res; the map serves the coverage "
                "only.",
            }
        )

    return record


def _judged_sides(witnesses: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the sides of the bracket judged with the scatter of their witness:
    ``"lower"`` when the weight map reads as an inverse variance, ``"upper"``
    when ``K_sky`` is computed and positive."""
    kernel_sum = witnesses["sky_kernel_sum"]
    judged = (
        ("lower", (witnesses["weight_map"] or {}).get("kind") == "inverse_variance"),
        ("upper", kernel_sum is not None and kernel_sum > 0.0),
    )

    return tuple(side for side, is_judged in judged if is_judged)


def _witness_scatter(
    image: FloatArray,
    weight: FloatArray | None,
    sky: NDArray[np.bool_],
    witnesses: Mapping[str, Any],
    seed: int,
    *,
    skies: int = WITNESS_SKIES,
) -> dict[str, Any]:
    """Return the scatter of ``ln`` of each witness that the bracket judges.

    The sides are those of :func:`_judged_sides`. For them, ``skies``
    stationary Gaussian skies with the correlation of the sky region,
    :func:`~baymorph.core.correlated_noise.masked_sky_correlation` up to
    :data:`~baymorph.core.correlated_noise.CORRELATION_MAX_LAG`, are drawn as
    the noise stage draws its skies: by circulant embedding on a periodic grid
    exact for that reach (:func:`~baymorph.preparation.noise.simulation_side`
    and :func:`~baymorph.preparation.noise.kernel_amplitude`), cut to the
    bounding box of the sky region, on which a stationary field has the
    distribution it has on the image, every sky from one generator seeded
    with ``seed`` (:func:`~baymorph.preparation.noise.stationary_replicas`).
    Each sky gives ``F_w`` by :func:`_weight_factor` on the pixels of the sky
    region with a positive weight, its image the sky divided by the square
    root of the weight, less the median of that image there, as for the
    image itself, and ``K_sky`` by :func:`_sky_kernel` on the sky region: the
    code of the witnesses. The scatter of a side is the standard deviation,
    ddof 1, of ``ln`` of its witness over the skies.

    Returns a mapping: ``"method"``, the record of the simulation; and, for
    ``"lower"`` and ``"upper"``, None when the side is not judged, else
    ``{"witness_sigma": ..., "problem": ...}``: the scatter and None, or None
    and why the scatter cannot be computed, when the correlation of the sky
    region cannot be measured or a simulated sky gives no positive finite
    witness.
    """
    sides = _judged_sides(witnesses)
    method: dict[str, Any] = {
        "model": (
            "the standard deviation, ddof 1, of ln of each witness judged, over "
            "stationary Gaussian skies with the correlation of the sky region up "
            f"to lag {CORRELATION_MAX_LAG}, simulated by circulant embedding on a "
            "periodic grid exact for that reach and cut to the bounding box of "
            "the sky region, every sky from one generator seeded with the seed, "
            "two from each complex Fourier transform; F_w of a sky on the pixels "
            "of the sky region with a positive weight, its image the sky divided "
            "by the square root of the weight, less the median of that image "
            "there, and K_sky on the sky region, each by the code of the witness"
        ),
        "skies": skies,
        "seed": seed,
        "sides": list(sides),
        "sky_box": None,
        "correlation": None,
        "embedding": None,
    }
    scatter: dict[str, Any] = {"method": method, "lower": None, "upper": None}

    if not sides:
        return scatter

    try:
        correlation, pairs = masked_sky_correlation(
            image, sky, max_lag=CORRELATION_MAX_LAG
        )
    except ValueError as error:
        message = str(error).rstrip(".")
        problem = (
            "the correlation of the sky region cannot be measured up to lag "
            f"{CORRELATION_MAX_LAG}: {message[:1].lower()}{message[1:]}"
        )

        for side in sides:
            scatter[side] = {"witness_sigma": None, "problem": problem}

        return scatter

    rows, columns = np.nonzero(sky)
    box = (
        slice(int(rows.min()), int(rows.max()) + 1),
        slice(int(columns.min()), int(columns.max()) + 1),
    )
    region = sky[box]
    amplitude, embedding = kernel_amplitude(
        correlation, simulation_side(region.shape, reach=CORRELATION_MAX_LAG)
    )
    method.update(
        {
            "sky_box": _square_record(box),
            "correlation": {
                "max_lag": CORRELATION_MAX_LAG,
                "pair_minimum": int(pairs.min()),
                "sum": float(np.sum(correlation)),
            },
            "embedding": embedding,
        }
    )
    logs: dict[str, list[float]] = {side: [] for side in sides}
    problems: dict[str, str | None] = dict.fromkeys(sides)
    weights = pixels = roots = None

    if "lower" in sides:
        weights = weight[box]
        pixels = region & (weights > 0.0)
        roots = np.sqrt(np.where(pixels, weights, 1.0))

    replicas = stationary_replicas(
        amplitude, region.shape, skies, np.random.default_rng(seed)
    )

    for noise in replicas:
        if "lower" in sides and problems["lower"] is None:
            replica = np.where(pixels, noise / roots, 0.0)
            factor = _weight_factor(replica, weights, pixels)

            if factor is None or not math.isfinite(factor):
                problems["lower"] = (
                    "a simulated sky gives no positive finite weight factor"
                )
            else:
                logs["lower"].append(math.log(factor))

        if "upper" in sides and problems["upper"] is None:
            kernel_sum = _sky_kernel(noise, region)[2]

            if not (math.isfinite(kernel_sum) and kernel_sum > 0.0):
                problems["upper"] = (
                    "a simulated sky gives a sky kernel sum that is not positive"
                )
            else:
                logs["upper"].append(math.log(kernel_sum))

        if all(problems[side] is not None for side in sides):
            break

    for side in sides:
        scatter[side] = {
            "witness_sigma": (
                None if problems[side] else float(np.std(logs[side], ddof=1))
            ),
            "problem": problems[side],
        }

    return scatter


def _side_sigmas(
    sigma: float, ratio: float | None, entry: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Return the sigmas with which one side of the bracket is judged: that of
    the route, the scatter of the witness, their combined sigma and the
    log-ratio of the side in units of it."""
    if ratio is None:
        witness = None
        problem = "the witness is not positive, so the side refuses without its scatter"
    elif entry is None:
        witness = None
        problem = "the scatter of the witness is not computed"
    else:
        witness = entry["witness_sigma"]
        problem = entry["problem"]

    combined = None if witness is None else math.hypot(sigma, witness)

    return {
        "route_sigma": sigma,
        "witness_sigma": witness,
        "combined_sigma": combined,
        "log_ratio_combined_sigmas": None if combined is None else ratio / combined,
        "problem": problem,
    }


def _witness_bracket(
    value: float,
    sigma: float,
    exposure_time: float,
    witnesses: Mapping[str, Any],
    weight_given: bool,
    scatter: Mapping[str, Any],
    notes: list[str],
) -> tuple[dict[str, Any], str]:
    """Return the bracket ``T F_w <= g <= T K_sky`` of the witnesses, and why
    the gain does not vote by it, empty when it does.

    Each side with a witness is judged with its combined sigma ``sigma_c =
    hypot(sigma, sigma_w)``, ``sigma_w`` the scatter of its witness in
    ``scatter``, from :func:`_witness_scatter`: the gain does not vote when
    ``ln(g / (T F_w)) < -BRACKET_SIGMAS sigma_c`` or ``ln(g / (T K_sky)) >
    BRACKET_SIGMAS sigma_c``, when ``K_sky`` is not positive, or when the
    scatter of the witness of a side is not computed; never with the sigma of
    the route alone. The log-ratios are recorded in units of the sigma of the
    route, ``lower_log_ratio_sigmas`` and ``upper_log_ratio_sigmas``, and of
    the combined sigma of each side, in ``lower_sigmas`` and
    ``upper_sigmas``.
    """
    kind = (witnesses["weight_map"] or {}).get("kind")

    if kind == "inverse_variance":
        lower, no_lower = exposure_time * witnesses["weight_factor"], None
    elif not weight_given:
        lower, no_lower = None, "no weight map was given"
    elif kind == "exposure_time":
        lower, no_lower = None, "the weight map is not an inverse variance"
    else:
        lower, no_lower = None, "the weight factor is not computed"

    if witnesses["sky_kernel_sum"] is None:
        upper, no_upper = None, "the sky kernel witness is not computed"
    else:
        upper, no_upper = exposure_time * witnesses["sky_kernel_sum"], None

    lower_ratio = None if lower is None else math.log(value / lower)
    upper_ratio = (
        None if upper is None or not upper > 0.0 else math.log(value / upper)
    )
    lower_sigmas = (
        None if lower is None else _side_sigmas(sigma, lower_ratio, scatter["lower"])
    )
    upper_sigmas = (
        None if upper is None else _side_sigmas(sigma, upper_ratio, scatter["upper"])
    )
    below = (
        lower_sigmas is not None
        and lower_sigmas["combined_sigma"] is not None
        and lower_ratio < -BRACKET_SIGMAS * lower_sigmas["combined_sigma"]
    )
    above = upper_sigmas is not None and (
        upper_ratio is None
        or (
            upper_sigmas["combined_sigma"] is not None
            and upper_ratio > BRACKET_SIGMAS * upper_sigmas["combined_sigma"]
        )
    )
    unknown = [
        (side, sigmas["problem"])
        for side, ratio, sigmas in (
            ("lower", lower_ratio, lower_sigmas),
            ("upper", upper_ratio, upper_sigmas),
        )
        if ratio is not None and sigmas["combined_sigma"] is None
    ]
    record = {
        "lower": lower,
        "upper": upper,
        "lower_log_ratio_sigmas": None if lower_ratio is None else lower_ratio / sigma,
        "upper_log_ratio_sigmas": None if upper_ratio is None else upper_ratio / sigma,
        "route_sigma": sigma,
        "bracket_sigmas": BRACKET_SIGMAS,
        "width_note": BRACKET_WIDTH_NOTE,
        "no_lower": no_lower,
        "no_upper": no_upper,
        "witness_scatter": scatter["method"],
        "lower_sigmas": lower_sigmas,
        "upper_sigmas": upper_sigmas,
        "inside": not (below or above or unknown),
    }
    loose = []
    width = math.log1p(BRACKET_WIDTH_NOTE)

    if lower is None:
        loose.append(f"no witness bounds it from below ({no_lower})")
    elif lower_ratio > width:
        loose.append(f"T x F_w = {lower:.6g} lies {1.0 - lower / value:.0%} below it")

    if upper is None:
        loose.append(f"no witness bounds it from above ({no_upper})")
    elif upper_ratio is not None and -upper_ratio > width:
        loose.append(f"T x K_sky = {upper:.6g} lies {upper / value - 1.0:.0%} above it")

    if loose and record["inside"]:
        notes.append(
            f"The witnesses check the gain {value:.6g} loosely: "
            + "; ".join(loose)
            + "."
        )

    if record["inside"]:
        return record, ""

    outside = [
        side
        for side, out in (
            ("below its lower witness", below),
            ("above its upper witness", above),
        )
        if out
    ]
    clauses = []

    if outside:
        clauses.append(
            f"the gain lies {' and '.join(outside)} by more than "
            f"{BRACKET_SIGMAS:g} combined sigma"
        )

    clauses.extend(
        f"the scatter of the {side} witness cannot be computed ({problem})"
        for side, problem in unknown
    )
    head = ", and ".join(clauses)

    return record, (
        f"{head[:1].upper()}{head[1:]}, so the route does not vote: g = "
        f"{value:.6g}, T x F_w = {_bound_text(lower)}, T x K_sky = "
        f"{_bound_text(upper)}, ln(g / (T F_w)) = "
        f"{_ratio_text(lower_ratio, lower_sigmas, lower)}, ln(g / (T K_sky)) = "
        f"{_ratio_text(upper_ratio, upper_sigmas, upper)}"
    )


def _bound_text(bound: float | None) -> str:
    """Return a bound of the bracket for a message."""
    return "none" if bound is None else f"{bound:.6g}"


def _ratio_text(
    ratio: float | None, sigmas: Mapping[str, Any] | None, bound: float | None
) -> str:
    """Return a log-ratio of the bracket in units of its combined sigma for a
    message."""
    if ratio is None:
        return "not computed" if bound is None else "not defined (bound not positive)"

    combined = sigmas["combined_sigma"]

    if combined is None:
        return f"{ratio:+.4f} (its combined sigma is not computed)"

    return (
        f"{ratio / combined:+.2f} combined sigma (sigma_c = hypot("
        f"{sigmas['route_sigma']:.4f}, {sigmas['witness_sigma']:.4f}) = "
        f"{combined:.4f})"
    )


def _wcs_pixel_scales(
    header: Mapping[str, Any], notes: list[str]
) -> tuple[float, float] | None:
    """Return the pixel scales of the celestial WCS of a header, in arcsec."""
    if isinstance(header, fits.Header):
        fits_header = header
    else:
        fits_header = fits.Header([(str(key), value) for key, value in header.items()])

    wcs, problem = read_celestial_wcs(fits_header)

    if wcs is None:
        notes.append(
            "The header declares a celestial WCS that cannot be read; the declared "
            "output pixel scale is not checked against it."
            if problem
            else "The header has no celestial WCS; the declared output pixel scale "
            "is not checked against one."
        )
        return None

    scale_x, scale_y, _ = read_pixel_scales(wcs)

    if scale_x is None or scale_y is None:
        notes.append(
            "The celestial WCS of the header gives no pixel scale; the declared "
            "output pixel scale is not checked against it."
        )
        return None

    return float(scale_x), float(scale_y)


def _weight_witness(
    image: FloatArray,
    weight: FloatArray | None,
    sky: NDArray[np.bool_],
    exposure_time: float,
    notes: list[str],
) -> dict[str, Any]:
    """Return ``F_w`` and ``T F_w`` from the sky region."""
    if weight is None:
        return {"weight_factor": None, "gain_from_weight_factor": None}

    pixels = sky & (weight > 0.0)

    if np.count_nonzero(pixels) < MINIMUM_SKY_PAIRS:
        notes.append(
            f"The sky region holds fewer than {MINIMUM_SKY_PAIRS} pixels with a "
            "positive weight: the weight witness is not computed."
        )
        return {"weight_factor": None, "gain_from_weight_factor": None}

    factor = _weight_factor(image, weight, pixels)

    if factor is None:
        notes.append(
            "The sky region has no scatter: the weight witness is not computed."
        )
        return {"weight_factor": None, "gain_from_weight_factor": None}

    return {
        "weight_factor": float(factor),
        "gain_from_weight_factor": float(exposure_time * factor),
    }


def _weight_factor(
    image: FloatArray, weight: FloatArray, pixels: NDArray[np.bool_]
) -> float | None:
    """Return ``F_w = 1 / robust_sigma((image - b) sqrt(weight))**2`` on
    ``pixels``, ``b`` the median of the image there, None when the whitened
    image has no scatter there: the statistic of the weight witness and of its
    simulated skies.

    The level of the sky is subtracted before the image is whitened, since
    the whitening would spread it with the weights: with weights that vary by
    20 per cent, a level of 5 standard deviations of the noise would lower
    ``F_w`` by about 6 per cent, and a level of 20 by about half (computed).
    The level is the median of the image, not a median weighted by the
    weights: the noise of every pixel is symmetric about the level, whatever
    its weight, so the plain median estimates the level without bias, and an
    error of the level changes ``F_w`` only at second order; it does not
    depend on the weights, so ``F_w`` stays proportional to ``1 / s`` when
    the weights are scaled by ``s``; and the test of error weights takes the
    sky level in the same way.
    """
    values = image[pixels]
    scale = robust_sigma((values - np.median(values)) * np.sqrt(weight[pixels]))

    if not scale > 0.0:
        return None

    return 1.0 / scale**2


def _sky_kernel_witness(
    image: FloatArray,
    sky: NDArray[np.bool_],
    exposure_time: float,
    notes: list[str],
) -> dict[str, Any]:
    """Return ``K_sky``, the short-lag sum of the sky correlation less its
    plateau, and ``T K_sky``.

    The sum and the plateau are the statistics of the noise stage,
    :func:`~baymorph.preparation.noise.short_lag_sum` over the lags up to
    :data:`~baymorph.preparation.noise.STABILITY_LAG` and
    :func:`~baymorph.preparation.noise.plateau_statistic` over
    :data:`~baymorph.preparation.noise.PLATEAU_LAGS`, the plateau counted
    once for each of the lags of the sum. The witness is computed only on a sky
    region of at least :data:`SKY_KERNEL_MINIMUM_PIXELS` pixels whose every
    lag up to the largest of the plateau has at least ``MINIMUM_SKY_PAIRS``
    pixel pairs, the least that the calibration of the sky correlation
    accepts.
    """
    largest = PLATEAU_LAGS[1]
    pixels = int(np.count_nonzero(sky))
    record: dict[str, Any] = {
        "sky_kernel_max_lag": STABILITY_LAG,
        "sky_plateau_lags": list(PLATEAU_LAGS),
        "sky_pixels": pixels,
        "sky_kernel_minimum_pixels": SKY_KERNEL_MINIMUM_PIXELS,
        "sky_pair_minimum": None,
    }
    lacking = None

    if pixels < SKY_KERNEL_MINIMUM_PIXELS:
        lacking = (
            f"The sky region holds {pixels} pixels, fewer than the "
            f"{SKY_KERNEL_MINIMUM_PIXELS} that the sky kernel witness needs to "
            "bound the gain usefully from above, given its own scatter: the sky "
            "kernel witness is not computed."
        )
    else:
        _, pairs = masked_sky_correlation(image, sky, max_lag=largest)
        record["sky_pair_minimum"] = int(pairs.min())

        if int(pairs.min()) < MINIMUM_SKY_PAIRS:
            lacking = (
                f"The sky region has fewer than {MINIMUM_SKY_PAIRS} pixel pairs at "
                f"some lag up to {largest}: the sky kernel witness is not computed."
            )

    if lacking is not None:
        notes.append(lacking)
        record.update(
            {
                "sky_short_lag_sum": None,
                "sky_plateau_mean": None,
                "sky_kernel_sum": None,
                "gain_from_sky_kernel_bound": None,
            }
        )
        return record

    short, plateau, kernel_sum = _sky_kernel(image, sky)
    record.update(
        {
            "sky_short_lag_sum": short,
            "sky_plateau_mean": plateau,
            "sky_kernel_sum": kernel_sum,
            "gain_from_sky_kernel_bound": exposure_time * kernel_sum,
        }
    )

    return record


def _sky_kernel(
    image: FloatArray, sky: NDArray[np.bool_]
) -> tuple[float, float, float]:
    """Return the short-lag sum of the sky correlation, the mean of its plateau
    and ``K_sky``, the sum less the plateau counted once for each lag of the
    sum: the statistic of the sky kernel witness and of its simulated skies."""
    short = short_lag_sum(image, sky, lag=STABILITY_LAG)
    plateau = plateau_statistic(image, sky, lags=PLATEAU_LAGS)

    return short, plateau, short - (2 * STABILITY_LAG + 1) ** 2 * plateau


def _weight_scale_witness(
    reading: DrizzleHeader, scale_ratio: float, notes: list[str]
) -> dict[str, Any]:
    """Return ``(D###DEXP**2 / D###WTSC)**(1/4)`` of each input that has WTSC."""
    ratios = {
        f"D{entry.number:03d}": float(
            (entry.exposure_time**2 / entry.weight_scale) ** 0.25
        )
        for entry in reading.inputs
        if entry.weight_scale is not None
    }

    if not ratios:
        return {"scale_ratio_from_weight_scale": None}

    worst = max(abs(ratio / scale_ratio - 1.0) for ratio in ratios.values())

    if WCS_SCALE_TOLERANCE < worst <= LOCAL_SCALE_RANGE and reading.kernel == "square":
        nominal = float(np.median(list(ratios.values())))
        notes.append(
            f"D###WTSC holds the nominal scale ratio of the drizzle, {nominal:.6g}; "
            "with the local scale that the square kernel takes, a difference from "
            f"the declared ratio {scale_ratio:.6g}, here up to {worst:.1%}, is "
            "expected."
        )
    elif worst > WCS_SCALE_TOLERANCE:
        notes.append(
            f"(D###DEXP**2 / D###WTSC)**(1/4) differs from the declared scale ratio "
            f"{scale_ratio:.6g} by up to {worst:.1%}: check the declared pixel scales."
        )

    return {
        "scale_ratio_from_weight_scale": ratios,
        "declared_scale_ratio": scale_ratio,
    }


def _sky_position(value: Any) -> tuple[float, float]:
    """Return a right ascension and a declination in degrees."""
    if (
        not isinstance(value, (tuple, list, np.ndarray))
        or len(value) != 2
        or any(
            isinstance(item, bool)
            or not isinstance(item, (int, float, np.integer, np.floating))
            for item in value
        )
    ):
        raise TypeError("target_radec must be a pair of numbers (ra, dec).")

    ra, dec = (float(item) for item in value)

    if not (math.isfinite(ra) and math.isfinite(dec)) or not (
        0.0 <= ra < 360.0 and -90.0 <= dec <= 90.0
    ):
        raise ValueError(
            "target_radec must hold a right ascension in [0, 360) and a declination "
            f"in [-90, 90] degrees, not ({ra}, {dec})."
        )

    return ra, dec


__all__ = [
    "BRACKET_SIGMAS",
    "BRACKET_WIDTH_NOTE",
    "COADD_COLUMNS",
    "COADD_SYSTEMATIC",
    "CONTEXT_COVERAGE_SHARE",
    "DRIZZLE_INPUT_KEYWORDS",
    "DRIZZLE_INTERIOR_PIXELS",
    "DRIZZLE_KERNELS",
    "DRIZZLE_MINIMUM_REPLICAS",
    "DRIZZLE_REPLICAS",
    "DRIZZLE_SEED",
    "DRIZZLE_SYSTEMATIC",
    "ELECTRONS_PER_COUNT_SPREAD_NOTE",
    "ELECTRON_DETECTORS",
    "EMBEDDING_CLIPPING_NOTE",
    "ERROR_WEIGHT_DEPTH",
    "ERROR_WEIGHT_MINIMUM_PIXELS",
    "ERROR_WEIGHT_SHARE",
    "ERROR_WEIGHT_SKY_SCALES",
    "EXPOSURE_DEFICIT_REFUSAL",
    "EXPOSURE_EXCESS_NOTE",
    "EXPOSURE_SPREAD_NOTE",
    "GAUSSIAN_BOX_MINIMUM",
    "GAUSSIAN_BOX_SIGMAS",
    "GAUSSIAN_FWHM_PER_SIGMA",
    "INVERSE_VARIANCE_RANGE",
    "JWST_RESAMPLE_SYSTEMATIC",
    "LOCAL_SCALE_RANGE",
    "NANOMAGGY_AB_MAGNITUDE",
    "NATIVE_FRAME_SYSTEMATIC",
    "ROUTE_NAMES",
    "ROUTE_RANKING",
    "SDSS_FRAME_DOCUMENTATION",
    "SKY_KERNEL_MINIMUM_PIXELS",
    "VETO_RULES",
    "VOTING_SIGMA",
    "WCS_SCALE_TOLERANCE",
    "WEIGHT_BLOCK_PIXELS",
    "WEIGHT_DEPTH_BOX_PIXELS",
    "WEIGHT_MODE_BIN",
    "WEIGHT_MODE_RANGE",
    "WEIGHT_MODE_SMOOTHING",
    "WEIGHT_STRUCTURE_NOTE",
    "WITNESS_SEED",
    "WITNESS_SKIES",
    "DrizzleExposure",
    "DrizzleHeader",
    "DrizzleInput",
    "DrizzleResamplingFactor",
    "GainRoute",
    "coadd_gain",
    "drizzle_gain",
    "drizzle_resampling_factor",
    "jwst_resample_gain",
    "read_drizzle_header",
    "sdss_frame_gain",
]
