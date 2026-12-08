"""Unit-cube transforms of today's priors, and the fast mode's coordinates.

The transforms of ``fitting/priors.py`` with the same operations, so that a
unit-cube vector maps to today's parameters within rounding:

- uniform: ``lower + u (upper - lower)``;
- log-uniform: ``lower`` at ``u = 0``, ``upper`` at ``u = 1``, otherwise
  ``exp(log lower + u (log upper - log lower))``;
- normal: ``mean + sigma ndtri(u)`` with ``u`` clipped to
  ``[nextafter(0, 1), nextafter(1, 0)]``. JAX's ``ndtri`` is infinite for
  subnormal ``u``, so ``u`` below the smallest normal number maps to
  SciPy's quantile at the lower clip end, today's value at ``u = 0``.

Products that enter a sum are kept rounded on their own, as NumPy rounds
them (:func:`._backend.keep_rounded`). A coordinate outside ``[0, 1]`` or not
finite gives NaN, where today raises. Beta and fixed priors are not
implemented.

The fast mode works in ``z = logit(u)``: ``u = expit(z)``, shifted modulo one
on the cyclic coordinates, ``theta = T(u)``, and
``log p(z) = log L(theta) - sum_i [softplus(-z_i) + softplus(z_i)]``; a point
where ``expit`` rounds to 0 or 1, or a non-finite ``z``, has
``log p = -inf``, as in ``fitting/fast.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import expit, ndtri
from scipy.stats import norm

from baymorph.experimental.jax_likelihood._backend import keep_rounded
from baymorph.fitting.priors import (
    BetaPrior,
    FixedPrior,
    LogUniformPrior,
    NormalPrior,
    UniformPrior,
)

__all__ = [
    "PriorSpec",
    "log_jacobian",
    "logit_cube",
    "make_prior_transform",
    "prior_spec",
]

SMALLEST_NORMAL = float(np.finfo(np.float64).tiny)
"""Smallest normal double, 2**-1022; JAX's ``ndtri`` is infinite below it."""


@dataclass(frozen=True)
class PriorSpec:
    """The constants of one prior transform.

    Attributes
    ----------
    kind : str
        ``"uniform"``, ``"log_uniform"`` or ``"normal"``.
    values : tuple of float
        Uniform: ``(lower, upper - lower)``. Log-uniform: ``(lower, upper,
        log lower, log upper - log lower)``. Normal: ``(mean, sigma,
        quantile at the lower clip end)``.
    reach : tuple of float
        The values of today's transform at ``u = 0`` and ``u = 1``, the ends
        of what a unit-cube coordinate can give.
    support : tuple of float
        The support of the prior; infinite for the normal prior.
    """

    kind: str
    values: tuple[float, ...]
    reach: tuple[float, float]
    support: tuple[float, float]


def prior_spec(name: str, prior) -> PriorSpec:
    """Return the constants of today's prior of parameter ``name``.

    Raises
    ------
    ValueError
        For a fixed, beta or unknown prior.
    """
    if isinstance(prior, FixedPrior):
        raise ValueError(
            f"Parameter {name!r} has a fixed prior, which the JAX likelihood "
            "does not implement: today's single-image fits refuse fixed "
            "priors too. Give it a uniform, log-uniform or normal prior."
        )

    if isinstance(prior, BetaPrior):
        raise ValueError(
            f"Parameter {name!r} has a beta prior, which the JAX likelihood "
            "does not implement. Give it a uniform, log-uniform or normal "
            "prior."
        )

    reach = (float(prior.transform(0.0)), float(prior.transform(1.0)))

    if type(prior) is UniformPrior:
        return PriorSpec(
            kind="uniform",
            values=(prior.lower, prior.upper - prior.lower),
            reach=reach,
            support=(prior.lower, prior.upper),
        )

    if type(prior) is LogUniformPrior:
        log_lower = np.log(prior.lower)
        log_upper = np.log(prior.upper)

        return PriorSpec(
            kind="log_uniform",
            values=(
                prior.lower,
                prior.upper,
                float(log_lower),
                float(log_upper - log_lower),
            ),
            reach=reach,
            support=(prior.lower, prior.upper),
        )

    if type(prior) is NormalPrior:
        return PriorSpec(
            kind="normal",
            values=(
                prior.mean,
                prior.sigma,
                float(norm.ppf(np.nextafter(0.0, 1.0))),
            ),
            reach=reach,
            support=(-np.inf, np.inf),
        )

    raise ValueError(
        f"Parameter {name!r} has a prior of type {type(prior).__name__}, "
        "which the JAX likelihood does not implement. Give it a uniform, "
        "log-uniform or normal prior."
    )


def _transform_one(spec: PriorSpec, unit: jax.Array) -> jax.Array:
    """Return the transform of one coordinate, NaN outside ``[0, 1]``."""
    inside = jnp.isfinite(unit) & (unit >= 0.0) & (unit <= 1.0)
    safe = jnp.where(inside, unit, 0.5)

    if spec.kind == "uniform":
        lower, width = spec.values
        value = lower + keep_rounded(safe * width)
    elif spec.kind == "log_uniform":
        lower, upper, log_lower, log_width = spec.values
        value = jnp.where(
            safe == 0.0,
            lower,
            jnp.where(
                safe == 1.0,
                upper,
                jnp.exp(log_lower + keep_rounded(safe * log_width)),
            ),
        )
    else:
        mean, sigma, lowest_quantile = spec.values
        clipped = jnp.clip(
            safe,
            np.nextafter(0.0, 1.0),
            np.nextafter(1.0, 0.0),
        )
        subnormal = clipped < SMALLEST_NORMAL
        quantile = jnp.where(
            subnormal,
            lowest_quantile,
            ndtri(jnp.where(subnormal, 0.5, clipped)),
        )
        value = mean + keep_rounded(sigma * quantile)

    return jnp.where(inside, value, jnp.nan)


def make_prior_transform(
    specs: tuple[PriorSpec, ...],
) -> Callable[[jax.Array], jax.Array]:
    """Return ``T(u)``, the transform of a unit-cube vector, in sampling order."""

    def transform(unit: jax.Array) -> jax.Array:
        return jnp.stack(
            [_transform_one(spec, unit[index]) for index, spec in enumerate(specs)]
        )

    return transform


def logit_cube(
    z: jax.Array,
    shift: jax.Array,
    cyclic: np.ndarray,
) -> tuple[jax.Array, jax.Array]:
    """Return the unit-cube point of ``z`` and whether ``z`` is inside.

    ``u = expit(z)``; on the cyclic coordinates ``u`` is shifted by
    ``shift`` modulo one, as ``fitting/fast.py`` does. ``z`` is inside when
    every ``expit(z)`` lies strictly between 0 and 1 and ``z`` is finite.
    """
    raw = expit(z)
    inside = jnp.all((raw > 0.0) & (raw < 1.0) & jnp.isfinite(z))
    shifted = jnp.where(jnp.asarray(cyclic), jnp.mod(raw + shift, 1.0), raw)

    return shifted, inside


def log_jacobian(z: jax.Array) -> jax.Array:
    """Return ``sum_i log[expit(z_i) (1 - expit(z_i))]``."""
    return -jnp.sum(jnp.logaddexp(0.0, -z) + jnp.logaddexp(0.0, z))
