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
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from baymorph.models.core_sersic import core_scale_radius

Bounds = tuple[float | None, float | None]

VALIDATED_DOMAINS: dict[str, dict[str, Bounds]] = {
    "boxy_sersic": {
        "re": (1.0, None),
        "n": (None, 6.0),
        "c0": (-1.0, 1.0),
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
        "q_bar": (0.2, None),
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

MINIMUM_CORE_SCALE = 1.0e-2
"""Smallest core scale of ``core_sersic``, in pixels, over its whole prior.

The core scale (:func:`baymorph.models.core_sersic.core_scale_radius`) is the
radius about which the light of the core lies when the break radius exceeds
``re``. Below a pixel the profile is a spike, a point source once seen
through the PSF rather than a core, and below about 1e-3 px the integration
of the pixel about the centre can fail to converge. The bound is ten times
that scale; it is distinct from ``SPIKE_CORE_SCALE`` of the renderer, the
scale below which the cells about the centre are split."""

CORE_SCALE_PARAMETERS = ("re", "n", "rb", "alpha")
"""Parameters of ``core_sersic`` on which the core scale depends."""

CORE_SCALE_GRID_POINTS = 9
"""Values per parameter of the grid on which the smallest core scale of a
prior box is found: log-spaced for ``re`` and ``rb``, linear for ``n`` and
``alpha``, each from its lower to its upper bound, so the grid holds the 16
corners of the box. The core scale is not proven monotonic in ``n`` and
``alpha``, so the corners alone are not enough."""


def validated_domain(model_name: str) -> Mapping[str, Bounds]:
    """Return the validated bounds of the parameters of a registered model.

    Each value is ``(lower, upper)``, with ``None`` for an open side.
    """
    return VALIDATED_DOMAINS.get(model_name, {})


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
