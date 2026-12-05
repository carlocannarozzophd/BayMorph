"""Validated rendering domains of the morphology families of AD-048.

AD-048 registers a family only within the part of its parameter space where
its rendering met the criteria of AD-046 on the simulation bench of the
families. Configuration validation rejects a prior whose support leaves that
domain.

A parameter without an entry is not restricted: larger radii, broader cores
and lower Sérsic indices (but see below) are smoother on the scale of a pixel than the
validated cases, and the radius of a ring does not set its sharpness, which
its width does. The Sérsic bulge and the exponential disc of the composite
families carry the domain of AD-046 for a Sérsic component, an effective
radius of at least 1 px and an index of at most 6, unless their own table
is narrower. The four original models have no entry; their domain is the
one AD-046 states.

A lower index is not smoother in the core of ``core_sersic``: a break radius
above ``re``, with a low index and a soft transition, gathers the light into
a spike far below a pixel. Its core scale must therefore stay at least
``MINIMUM_CORE_SCALE`` over the whole prior box of ``re``, ``n``, ``rb`` and
``alpha``, which configuration validation checks too.

The lowest ``c0`` of ``boxy_sersic`` depends on the lowest axis ratio of its
prior (``BOXY_MINIMUM_C0``), which configuration validation checks on the
corner of the prior box.

The bounds that depend on the PSF (``PSF_VALIDATED_DOMAINS``) hold for every
model, the four original ones included: under an empirical or a Gaussian PSF,
both rendered by the effective-PSF rendering, the axis ratio of every
Sérsic-type component is at least ``EMPIRICAL_PSF_MINIMUM_AXIS_RATIO``.
Configuration validation enforces them for the fit of one observation, and
for the shared and independent priors of a joint fit.

The fast mode draws a fit again with more draws when its first draws are
flagged. It does so only inside the domain in which this was developed and
scored offline against the evidence mode on simulated galaxies, a domain not
yet validated on fresh galaxies (``fast_extension_domain``): the model
``single_sersic`` (``FAST_EXTENSION_MODELS``), an image of at most
``FAST_EXTENSION_LARGEST_SIDE`` pixels a side, and first draws that put the
median of the Sérsic index ``n`` at ``FAST_EXTENSION_MINIMUM_N`` or more, or
the median of the axis ratio ``q`` at ``FAST_EXTENSION_MINIMUM_Q`` or more.
Every other model lies outside it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from baymorph.models.core_sersic import core_scale_radius
from baymorph.stats.weighted import weighted_quantile

Bounds = tuple[float | None, float | None]

VALIDATED_DOMAINS: dict[str, dict[str, Bounds]] = {
    "boxy_sersic": {
        "re": (1.0, None),
        "n": (None, 6.0),
        # The widest c0 of any prior; its lower bound also depends on the
        # lowest axis ratio of the prior (BOXY_MINIMUM_C0).
        "c0": (-0.8, 1.0),
    },
    "core_sersic": {
        "re": (1.0, None),
        "n": (None, 6.0),
        "rb": (0.5, None),
        "gamma": (0.0, 0.9),
        "alpha": (0.5, 2.0),
    },
    "bulge_broken_disk": {
        "re_bulge": (1.0, None),
        "n_bulge": (None, 6.0),
        "wb_disk": (0.5, None),
    },
    "bulge_disk_bar": {
        "re_bulge": (1.0, None),
        "n_bulge": (None, 6.0),
        "re_disk": (1.0, None),
        "a_bar": (5.0, None),
        "alpha_bar": (2.0, None),
        "c0_bar": (0.0, 3.5),
        # A thinner boxy bar along the rows of pixels aliases at its edge.
        "q_bar": (0.3, None),
    },
    "bulge_disk_ring": {
        "re_bulge": (1.0, None),
        "n_bulge": (None, 6.0),
        "re_disk": (1.0, None),
        "sigma_ring": (2.0, None),
        "q_ring": (0.5, None),
    },
    "bulge_disk_spiral": {
        "re_bulge": (1.0, None),
        "n_bulge": (None, 6.0),
        "re_disk": (10.0, None),
        "q_disk": (0.4, None),
        "winding_spiral": (-6.0, 6.0),
        "r_in_spiral": (1.0, None),
    },
}

MINIMUM_CORE_SCALE = 2.0e-2
"""Smallest core scale of ``core_sersic``, in pixels, over its whole prior.

The core scale (:func:`baymorph.models.core_sersic.core_scale_radius`) is the
radius about which the light of the core lies when the break radius exceeds
``re``. Below a pixel the profile is a spike, a point source once seen
through the PSF rather than a core. The pixel integrals stay accurate far
below this bound, but the effective-PSF rendering places a spike smaller than
a fine cell at the centre of its cell: at a core scale of 0.01 px the
steepest spikes (``alpha`` 0.7 to 0.8, ``gamma`` 0.9) err by up to 1.4 percent
of the peak, beyond the 1 percent the rendering of the families is validated
to, and from 0.02 px they stay within it. The bound is distinct from
``SPIKE_CORE_SCALE`` of the renderer, the scale below which the cells about
the centre are split."""

CORE_SCALE_PARAMETERS = ("re", "n", "rb", "alpha")
"""Parameters of ``core_sersic`` on which the core scale depends."""

CORE_SCALE_GRID_POINTS = 9
"""Values per parameter of the grid on which the smallest core scale of a
prior box is found: log-spaced for ``re`` and ``rb``, linear for ``n`` and
``alpha``, each from its lower to its upper bound, so the grid holds the 16
corners of the box. The core scale is not proven monotonic in ``n`` and
``alpha``, so the corners alone are not enough."""


EMPIRICAL_PSF_MINIMUM_AXIS_RATIO = 0.25
"""Smallest axis ratio of a Sérsic-type component under an effective PSF.

Outside the window of the effective-PSF rendering the profile is sampled at
pixel centres, before the convolution. A component narrower than about a
pixel and parallel to the rows then has the same sub-pixel phase along its
length, and its flux oscillates with the row of its centre. Measured at 18
position angles, for n of 1 and 4 and re from 5 to 60 px under two PSFs:
from an axis ratio of 0.25 the flux changes with the sub-pixel position of
the centre by at most 1e-5 in every case, and the largest pixel error stays
within twice that of round isophotes or 4.6e-5 of the peak, except at a
compact core; at 0.2 these fail for n = 1, re = 5 px and for n = 4, re = 20
and 60 px. A compact core keeps a larger error at its centre when
flattened, the core error of the Sérsic rendering at high signal-to-noise:
for n = 4, re = 5 px the largest pixel error grows from 4.5e-5 of the peak
for round isophotes to 7.2e-5 at q = 0.4 and 1.3e-4 at q = 0.25. A Gaussian
PSF is rendered the same way, through its exact effective PSF, and the flux
criterion gives the same bound: at a position angle of 0 the flux changes
with the sub-pixel position by 3.1e-6 at an axis ratio of 0.25 and by 3.5e-5
at 0.2 for n = 1, re = 5 px, at a FWHM of 1.5, 2.5 and 4 px alike, and by
1.4e-6 and 1.3e-5 for n = 4, re = 20 px, at 2.5 px."""

BOXY_MINIMUM_C0: tuple[tuple[float, float], ...] = (
    (0.7, -0.8),
    (0.4, -0.5),
    (0.3, -0.35),
    (0.0, 0.0),
)
"""Lowest ``c0`` of ``boxy_sersic`` by the lowest axis ratio of its prior.

Each pair ``(q, c0)`` holds from that axis ratio up: a prior whose ``q``
reaches down to ``q`` needs ``c0`` of at least ``c0``. More discy isophotes
have corners that run along the rows of pixels outside the window of the
rendering, and their flux then changes with the sub-pixel position of the
centre by more than 1e-3. Measured at 18 position angles for q of 0.2, 0.3,
0.4 and 0.7, with n of 1 and 4 and re of 5 and 20 px; between two measured
axis ratios the bound of the lower one holds. The last row, measured at
q = 0.2, is also applied below it, where nothing was measured and only the
Python API reaches, since a configuration bounds the axis ratio by 0.25
under either PSF type. The table holds under any PSF."""


def boxy_minimum_c0(lowest_axis_ratio: float) -> float:
    """Return the lowest ``c0`` of ``boxy_sersic`` for a prior of ``q``.

    Parameters
    ----------
    lowest_axis_ratio : float
        The lowest axis ratio that the prior of ``q`` allows; ``-inf`` for an
        unbounded prior.

    Returns
    -------
    float
        The lowest ``c0`` that the prior of ``c0`` may reach
        (``BOXY_MINIMUM_C0``).
    """
    for axis_ratio, c0 in BOXY_MINIMUM_C0:
        if lowest_axis_ratio >= axis_ratio:
            return c0

    return BOXY_MINIMUM_C0[-1][1]

SERSIC_AXIS_RATIOS: dict[str, tuple[str, ...]] = {
    "single_sersic": ("q",),
    "double_sersic": ("q_bulge", "q_disk"),
    "sersic_point_source": ("q",),
    "bulge_disk": ("q_bulge", "q_disk"),
    "boxy_sersic": ("q",),
    "core_sersic": ("q",),
    "bulge_broken_disk": ("q_bulge", "q_disk"),
    "bulge_disk_bar": ("q_bulge", "q_disk"),
    "bulge_disk_ring": ("q_bulge", "q_disk"),
    "bulge_disk_spiral": ("q_bulge", "q_disk"),
}
"""Axis ratios of the Sérsic-type components of each model: the Sérsic
profiles, on ellipses or generalized ellipses, the core-Sérsic profile and
the exponential discs, the broken one included."""

PSF_VALIDATED_DOMAINS: dict[str, dict[str, dict[str, Bounds]]] = {
    psf_type: {
        model_name: {
            name: (EMPIRICAL_PSF_MINIMUM_AXIS_RATIO, None) for name in names
        }
        for model_name, names in SERSIC_AXIS_RATIOS.items()
    }
    for psf_type in ("empirical", "gaussian")
}
"""Validated bounds that depend on the PSF, by ``psf.type`` and model.

They hold for every model, the four original ones included, and add to the
bounds of ``VALIDATED_DOMAINS``: a parameter in both tables takes the
narrower bound of each side."""


def validated_domain(model_name: str) -> Mapping[str, Bounds]:
    """Return the validated bounds of the parameters of a registered model.

    Each value is ``(lower, upper)``, with ``None`` for an open side. The
    bounds that depend on the PSF are given by :func:`psf_validated_domain`.
    """
    return VALIDATED_DOMAINS.get(model_name, {})


def psf_validated_domain(model_name: str, psf_type: str) -> Mapping[str, Bounds]:
    """Return the validated bounds of a model that hold under one PSF type.

    Parameters
    ----------
    model_name : str
        Name of a registered model.
    psf_type : str
        The ``psf.type`` of the observation, such as ``"empirical"`` or
        ``"gaussian"``; case and surrounding spaces are ignored.

    Returns
    -------
    mapping of str to pair
        ``(lower, upper)`` for each bounded parameter, with ``None`` for an
        open side; empty when the PSF type adds no bound.
    """
    psf = str(psf_type).strip().lower()

    return PSF_VALIDATED_DOMAINS.get(psf, {}).get(model_name, {})


GAUSSIAN_PSF_TESTED_FWHM: tuple[float, float] = (2.0, 6.0)
"""FWHM range, in pixels, in which the rendering of a Gaussian PSF is tested.

The FWHM is ``psf.gaussian.fwhm``, that of the Gaussian before the pixel.
Within the range the rendering agrees with an exact rendering of the
Gaussian and the pixel within 1e-4 of the peak for Gaussian profiles, and
within 1.8e-3 for Sérsic profiles of index up to 6 and effective radius of at
least 1 px. Below it the error grows: on the same Sérsic profiles to 2.3e-3 of
the peak at 1.5 px and 3.3e-3 at 1 px, where flattened extended discs reach
2.4e-3 too. Above it the part of the Gaussian that the 25 px kernel leaves
out grows, from 1.9e-6 of its flux at 6 px to 5.2e-5 at 7 px and 4.7e-4 at
8 px, and, since the kernel is normalized, the core of a profile is drawn too
high by about the same fraction of its peak. Configuration validation warns
outside the range; it does not refuse."""


def gaussian_psf_fwhm_warning(fwhm: float, *, location: str) -> str | None:
    """Return the warning for a Gaussian PSF outside its tested FWHM range.

    Parameters
    ----------
    fwhm : float
        FWHM of the Gaussian before the pixel, in pixels.
    location : str
        Where the FWHM is declared, named in the message.

    Returns
    -------
    str or None
        The message, or None within ``GAUSSIAN_PSF_TESTED_FWHM``, bounds
        included.
    """
    lower, upper = GAUSSIAN_PSF_TESTED_FWHM

    if lower <= fwhm <= upper:
        return None

    if fwhm < lower:
        reason = (
            "Below it the error of the rendering grows: on Sérsic profiles of "
            "index up to 6, from 1.8e-3 of the peak at 2 px to 2.3e-3 at 1.5 px "
            "and 3.3e-3 at 1 px."
        )
    else:
        # The pixel integrals over the 25 x 25 px kernel add up to the
        # Gaussian integral over its square of side 25 px.
        sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        left_out = 1.0 - math.erf(12.5 / (sigma * math.sqrt(2.0))) ** 2
        mantissa, exponent = f"{left_out:.1e}".split("e")
        reason = (
            "Above it the 25 px kernel leaves out a growing part of the "
            f"Gaussian, {mantissa}e{int(exponent)} of its flux at {fwhm:g} px "
            "(1.9e-6 at "
            "6 px, 5.2e-5 at 7 px and 4.7e-4 at 8 px); since the kernel is "
            "normalized, the core of a profile is drawn too high, by about that "
            "fraction of its peak while the fraction is small."
        )

    return (
        f"{location} is {fwhm:g} px, outside the FWHM range in which the "
        f"rendering of a Gaussian PSF is tested, {lower:g} to {upper:g} px. "
        f"{reason} The configuration stays valid."
    )


def minimum_core_scale(
    supports: Mapping[str, tuple[float, float]],
) -> tuple[float, dict[str, float]]:
    """Return the smallest core scale of ``core_sersic`` over a prior box.

    Parameters
    ----------
    supports : mapping of str to pair of float
        Smallest and largest value of ``re``, ``n``, ``rb`` and ``alpha``,
        the two radii in pixels; ``lower == upper`` for a fixed value.

    Returns
    -------
    float
        The smallest core scale, in pixels, on the grid of
        ``CORE_SCALE_GRID_POINTS`` values per parameter.
    dict of str to float
        The values of the four parameters where it is reached.

    Raises
    ------
    ValueError
        If a parameter is missing, or a bound is not finite and positive or
        the bounds are not in order: the core scale of an unbounded prior
        cannot be checked.
    """
    axes = []

    for name in CORE_SCALE_PARAMETERS:
        if name not in supports:
            raise ValueError(f"The support of {name!r} is missing.")

        lower, upper = (float(value) for value in supports[name])

        if not (
            math.isfinite(lower) and math.isfinite(upper) and 0.0 < lower <= upper
        ):
            raise ValueError(
                f"The support of {name!r}, [{lower:g}, {upper:g}], is not a "
                "finite positive interval, so its core scale cannot be "
                "checked."
            )

        spacing = np.geomspace if name in ("re", "rb") else np.linspace
        axes.append(spacing(lower, upper, CORE_SCALE_GRID_POINTS))

    grid = np.meshgrid(*axes, indexing="ij")
    scales = core_scale_radius(*grid)
    index = np.unravel_index(int(np.argmin(scales)), scales.shape)
    point = {
        name: float(values[index])
        for name, values in zip(CORE_SCALE_PARAMETERS, grid, strict=True)
    }

    return float(scales[index]), point


FAST_EXTENSION_MODELS = ("single_sersic",)
"""Models inside the domain in which the fast mode draws flagged draws again."""

FAST_EXTENSION_LARGEST_SIDE = 401
"""Largest side, in pixels, of an image inside that domain."""

FAST_EXTENSION_MINIMUM_N = 5.0
"""Smallest median of ``n`` in the first draws inside that domain."""

FAST_EXTENSION_MINIMUM_Q = 0.85
"""Smallest median of ``q`` in the first draws inside that domain."""


def fast_extension_domain(
    samples: np.ndarray,
    weights: np.ndarray,
    *,
    model_name: str | None,
    parameter_names: Sequence[str],
    image_shape: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Return where the first draws of a fast fit lie against its domain.

    The domain in which the fast mode draws flagged first draws again is the
    one in which this was developed and scored offline against the evidence
    mode on simulated galaxies; it is not yet validated on fresh galaxies. It
    holds a model of :data:`FAST_EXTENSION_MODELS` fitted to an image of at
    most :data:`FAST_EXTENSION_LARGEST_SIDE` pixels a side, whose first draws
    put the weighted median of ``n`` at :data:`FAST_EXTENSION_MINIMUM_N` or
    more, or the weighted median of ``q`` at :data:`FAST_EXTENSION_MINIMUM_Q`
    or more. The pipeline binds the model, the names of the parameters and
    the shape of the image to this function and gives it to the inference
    problem.

    Parameters
    ----------
    samples : ndarray
        First draws, shape ``(count, ndim)``, in the order of
        ``parameter_names``.
    weights : ndarray
        Their weights, shape ``(count,)``.
    model_name : str or None
        Registered morphology model of the fit; None, or a model outside
        :data:`FAST_EXTENSION_MODELS`, lies outside the domain.
    parameter_names : sequence of str
        Names of the sampled parameters.
    image_shape : sequence of int, optional
        Shape of the fitted image; without it the side is not limited.

    Returns
    -------
    dict
        ``model``, ``largest_side`` (None without an image shape),
        ``median_n`` and ``median_q`` (None for a parameter the model does
        not have) and ``inside``.
    """
    names = list(parameter_names)
    largest_side = None if image_shape is None else int(max(image_shape))
    medians: dict[str, float | None] = {}

    for name in ("n", "q"):
        medians[name] = (
            float(weighted_quantile(samples[:, names.index(name)], 0.5, weights))
            if name in names
            else None
        )

    side_inside = largest_side is None or largest_side <= FAST_EXTENSION_LARGEST_SIDE
    shape_inside = (
        medians["n"] is not None and medians["n"] >= FAST_EXTENSION_MINIMUM_N
    ) or (medians["q"] is not None and medians["q"] >= FAST_EXTENSION_MINIMUM_Q)

    model_inside = model_name in FAST_EXTENSION_MODELS

    return {
        "model": model_name,
        "largest_side": largest_side,
        "median_n": medians["n"],
        "median_q": medians["q"],
        "inside": bool(model_inside and side_inside and shape_inside),
    }
