"""JAX at the boundary of the experimental likelihood.

Double precision, dtypes of inputs and constants, fingerprints of the
constants and the versions in use. The library never changes the precision
of JAX: the caller enables it.
"""

from __future__ import annotations

import hashlib
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "array_sha256",
    "as_float64",
    "constant",
    "keep_rounded",
    "require_x64",
    "versions",
]


def require_x64() -> None:
    """Refuse to work unless JAX computes in double precision.

    Raises
    ------
    RuntimeError
        If ``jax_enable_x64`` is off.
    """
    if not bool(jax.config.jax_enable_x64):
        raise RuntimeError(
            "The JAX likelihood computes in double precision, which is off: "
            'run jax.config.update("jax_enable_x64", True) before building '
            "or calling it."
        )


def versions() -> dict[str, str]:
    """Return the versions of JAX and jaxlib in use."""
    import jaxlib

    return {"jax": str(jax.__version__), "jaxlib": str(jaxlib.__version__)}


def as_float64(
    values: Any,
    *,
    name: str,
    shape: tuple[int, ...] | None = None,
    trailing: tuple[int, ...] | None = None,
) -> jax.Array:
    """Return ``values`` as a float64 JAX array, or refuse them.

    Parameters
    ----------
    values : array_like
        Values to convert with ``jnp.asarray``; their dtype must be float64.
    name : str
        Name of the input in error messages.
    shape : tuple of int, optional
        Required shape.
    trailing : tuple of int, optional
        Required trailing dimensions, for a batch of any length.

    Raises
    ------
    TypeError
        If the dtype is not float64.
    ValueError
        If the shape differs from the one required.
    """
    require_x64()
    array = jnp.asarray(values)

    if array.dtype != jnp.float64:
        raise TypeError(
            f"{name} must be float64 values; got dtype {array.dtype}. Pass "
            "float64 arrays (Python floats are float64 with jax_enable_x64)."
        )

    if shape is not None and tuple(array.shape) != tuple(shape):
        raise ValueError(
            f"{name} must have shape {tuple(shape)}; got {tuple(array.shape)}."
        )

    if trailing is not None and (
        array.ndim != 1 + len(trailing)
        or tuple(array.shape[1:]) != tuple(trailing)
    ):
        raise ValueError(
            f"{name} must have shape (m, {', '.join(map(str, trailing))}); "
            f"got {tuple(array.shape)}."
        )

    return array


def constant(values: Any, *, name: str) -> jax.Array:
    """Return a constant of the graph as a JAX array of an allowed dtype.

    A constant is float64, complex128 or an integer index array. Anything
    else, such as a float32 array, is refused rather than converted.
    """
    array = np.asarray(values)

    if not (
        array.dtype == np.float64
        or array.dtype == np.complex128
        or np.issubdtype(array.dtype, np.integer)
    ):
        raise TypeError(
            f"The constant {name} has dtype {array.dtype}; the graph takes "
            "float64, complex128 or integer constants only."
        )

    converted = jnp.asarray(array)

    if converted.dtype != array.dtype:
        raise TypeError(
            f"The constant {name} became {converted.dtype} in JAX instead of "
            f"{array.dtype}; enable jax_enable_x64 before building."
        )

    return converted


def array_sha256(values: Any) -> str:
    """Return the SHA-256 of an array: its dtype, its shape and its bytes."""
    array = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.view(np.uint8).tobytes())

    return digest.hexdigest()


def keep_rounded(product: jax.Array) -> jax.Array:
    """Return ``product`` rounded on its own before it enters a sum.

    Under ``jit`` the compiler may fuse a product and the addition that
    follows into one fused multiply-add, which rounds once instead of twice
    and so differs from NumPy by up to one unit in the last place of the
    product. The selection below is the identity, NaN included, but it
    stands between the two operations, so the product is rounded as NumPy
    rounds it. The prior transforms and the map of the centre onto the fine
    grid use it to reproduce today's values bit for bit.
    """
    return jnp.where(product == product, product, jnp.nan)
