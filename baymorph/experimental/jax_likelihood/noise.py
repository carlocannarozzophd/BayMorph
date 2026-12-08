"""The normalized correlated Gaussian likelihood of the sky, in JAX.

The likelihood of ``VecchiaCorrelatedGaussianImageLikelihood``: covariance
``C = S R S``, with ``R`` the stationary sky correlation factorized once by
nearest neighbours and ``S`` the marginal scale. Without an effective gain
``S`` is the fixed noise; with a gain ``g`` it is
``sqrt(s**2 + max(m, 0) / g)``, with ``m`` the source part of the model,
residual background excluded. With ``z = (d - m) / S`` over the valid pixels
in row-major order and innovations ``e = z - sum_k w_k z[i_k]``,

- fixed scale: ``log L = -1/2 sum e**2 / v + _normalization``;
- with a gain: ``log L = -1/2 sum e**2 / v + _normalization_constant
  - sum log S``.

The constants are read from today's object, never recomputed. The links of
the factorization are gathered from padded arrays built from its CSR links
in their order, without the links whose weight is exactly zero: such a link
adds exactly zero to a finite innovation, so a delta correlation kernel,
whose links all have zero weight, costs nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from baymorph.experimental.jax_likelihood._backend import constant

__all__ = [
    "NoiseConstants",
    "log_likelihood",
    "noise_constants",
    "padded_links",
]


@dataclass(frozen=True)
class NoiseConstants:
    """Constants of the likelihood of one image.

    Attributes
    ----------
    valid_flat : jax.Array
        Row-major indices of the valid pixels (mask ``False``).
    data : jax.Array
        Data in the valid pixels.
    link_indices, link_weights : jax.Array
        Padded links of every valid pixel, shape ``(n_valid, k)``.
    conditional_variances : jax.Array
        Conditional variances ``v`` of the factorization.
    noise : jax.Array or None
        Fixed scale in the valid pixels, without a gain.
    sky_variance : jax.Array or None
        Square of the sky scale in the valid pixels, with a gain.
    gain : float or None
        Effective gain.
    normalization : float
        ``_normalization`` without a gain, ``_normalization_constant`` with.
    """

    valid_flat: jax.Array
    data: jax.Array
    link_indices: jax.Array
    link_weights: jax.Array
    conditional_variances: jax.Array
    noise: jax.Array | None
    sky_variance: jax.Array | None
    gain: float | None
    normalization: float

    @property
    def links(self) -> int:
        """Return the largest number of non-zero links of a pixel."""
        return int(self.link_indices.shape[1])


def padded_links(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the CSR links without zero weights as padded arrays.

    Parameters
    ----------
    indptr, indices, weights : ndarray
        CSR links of the factorization, one row per valid pixel.

    Returns
    -------
    tuple of ndarray
        int32 indices and float64 weights of shape ``(n_valid, k)``, ``k``
        the largest count of links of non-zero weight of a pixel (possibly
        zero). Each row keeps the order of its CSR links; padding entries
        hold index 0 and weight 0.
    """
    indptr = np.asarray(indptr, dtype=np.int64)
    indices = np.asarray(indices)
    weights = np.asarray(weights, dtype=np.float64)
    rows = indptr.size - 1
    owner = np.repeat(np.arange(rows), np.diff(indptr))
    kept = weights != 0.0
    owner = owner[kept]
    counts = np.bincount(owner, minlength=rows)
    width = int(counts.max()) if rows else 0
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    position = np.arange(owner.size) - starts[owner]
    padded_indices = np.zeros((rows, width), dtype=np.int32)
    padded_weights = np.zeros((rows, width), dtype=np.float64)
    padded_indices[owner, position] = indices[kept]
    padded_weights[owner, position] = weights[kept]

    return padded_indices, padded_weights


def noise_constants(likelihood) -> NoiseConstants:
    """Read the constants of a built Vecchia likelihood.

    Parameters
    ----------
    likelihood : VecchiaCorrelatedGaussianImageLikelihood
        Today's likelihood object, with its normalization included.

    Returns
    -------
    NoiseConstants
        Its constants as JAX arrays.
    """
    factorization = likelihood.factorization
    valid = np.asarray(likelihood._valid_pixels, dtype=bool)
    valid_flat = np.flatnonzero(valid.ravel())

    if not np.array_equal(valid_flat, factorization.valid_flat_indices):
        raise ValueError(
            "The valid pixels of the likelihood differ from those of its "
            "factorization; rebuild the likelihood from one mask."
        )

    indices, weights = padded_links(
        factorization.neighbor_indptr,
        factorization.neighbor_indices,
        factorization.weights,
    )
    gain = likelihood.effective_gain

    if gain is None:
        noise = constant(likelihood.noise_values, name="noise")
        sky_variance = None
        normalization = float(likelihood._normalization)
    else:
        noise = None
        sky_variance = constant(likelihood._sky_variance, name="sky variance")
        normalization = float(likelihood._normalization_constant)

    return NoiseConstants(
        valid_flat=constant(valid_flat, name="valid pixels"),
        data=constant(likelihood.data_values, name="data"),
        link_indices=constant(indices, name="link indices"),
        link_weights=constant(weights, name="link weights"),
        conditional_variances=constant(
            factorization.conditional_variances,
            name="conditional variances",
        ),
        noise=noise,
        sky_variance=sky_variance,
        gain=None if gain is None else float(gain),
        normalization=normalization,
    )


def log_likelihood(
    constants: NoiseConstants,
    model: jax.Array,
    source: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Return the log-likelihood of a model image and whether it is valid.

    Parameters
    ----------
    constants : NoiseConstants
        Constants of the image.
    model : jax.Array
        Model image, residual background included.
    source : jax.Array
        Source part of the model; used only with a gain.

    Returns
    -------
    tuple of jax.Array
        The log-likelihood and a flag, false when a quadratic term or their
        sum is not finite or is negative, where today raises.
    """
    model_values = model.ravel()[constants.valid_flat]

    if constants.gain is None:
        scale = constants.noise
    else:
        source_values = source.ravel()[constants.valid_flat]
        scale = jnp.sqrt(
            constants.sky_variance
            + jnp.clip(source_values, 0.0, None) / constants.gain
        )

    standardized = (constants.data - model_values) / scale

    if constants.links:
        neighbours = standardized[constants.link_indices]
        innovations = standardized - jnp.sum(
            constants.link_weights * neighbours,
            axis=1,
        )
    else:
        innovations = standardized

    terms = jnp.square(innovations) / constants.conditional_variances
    quadratic = jnp.sum(terms)
    valid = (
        jnp.all(jnp.isfinite(terms))
        & jnp.all(terms >= 0.0)
        & jnp.isfinite(quadratic)
        & (quadratic >= 0.0)
    )
    value = -0.5 * quadratic + constants.normalization

    if constants.gain is not None:
        value = value - jnp.sum(jnp.log(scale))

    return value, valid
