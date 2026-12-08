"""Batches of parameter vectors, evaluated in chunks of fixed size.

A batch of ``m`` vectors is padded with a valid vector to a multiple of the
chunk, mapped chunk by chunk with the function vectorized over the chunk,
and trimmed back to ``m`` values. The chunk is static, so the memory of one
evaluation is that of one chunk whatever ``m``; each new ``m`` compiles the
graph again.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["chunked"]


def chunked(
    single: Callable[[jax.Array], jax.Array],
    chunk: int,
    fill: np.ndarray,
) -> Callable[[jax.Array], jax.Array]:
    """Return the chunked, vectorized form of a function of one vector.

    Parameters
    ----------
    single : callable
        Function of one parameter vector of shape ``(d,)``, returning a
        scalar.
    chunk : int
        Vectors evaluated together.
    fill : ndarray
        Valid parameter vector that pads the last chunk.

    Returns
    -------
    callable
        A jitted function of an ``(m, d)`` array returning ``(m,)`` values.
    """
    fill = jnp.asarray(fill)
    vectorized = jax.vmap(single)

    @jax.jit
    def evaluate(vectors: jax.Array) -> jax.Array:
        count = vectors.shape[0]

        if count == 0:
            return jnp.zeros((0,), dtype=jnp.float64)

        missing = (-count) % chunk

        if missing:
            vectors = jnp.concatenate(
                [vectors, jnp.broadcast_to(fill, (missing, fill.shape[0]))],
            )

        blocks = vectors.reshape(-1, chunk, fill.shape[0])
        values = jax.lax.map(vectorized, blocks)

        return values.reshape(-1)[:count]

    return evaluate
