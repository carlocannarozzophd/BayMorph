"""Single-Sérsic renderer and likelihood written in JAX (experimental).

:func:`build_jax_likelihood` reads one image inference problem of today's
package, a ``single_sersic`` model through an empirical PSF with sub-pixel
kernels or a Gaussian PSF, the normalized Gaussian likelihood with the
nearest-neighbour factorization of the sky correlation, and a constant or
plane background, and returns its log-likelihood as a fixed computational
graph: float64 throughout, differentiable, and batchable.

The graph follows the effective-PSF rendering of the package with one change
near the centre. Today the cells about the centre are integrated
semi-analytically ring by ring until two rings agree; here the cells within a
fixed number of rings, ``r_core``, take their exact integrals by a rule along
their edges, and the other cells of the central block take a Gauss-Legendre
rule of fixed order. With ``r_core`` equal to today's stop ring and order 4
the graph reproduces today's rendering to rounding.

Importing this subpackage imports no JAX; :func:`build_jax_likelihood`
imports it when called. The caller enables double precision first, with
``jax.config.update("jax_enable_x64", True)``.
"""

from __future__ import annotations

from typing import Any

__all__ = ["build_jax_likelihood"]


def build_jax_likelihood(
    problem: Any,
    r_core: int = 4,
    gl_order: int = 8,
    edge_nodes: int = 16,
    chunk: int | None = None,
) -> Any:
    """Return the JAX log-likelihood of one image inference problem.

    Parameters
    ----------
    problem : ImageInferenceProblem
        Problem of today's package: a ``single_sersic`` model built by the
        production model factory, the nearest-neighbour correlated Gaussian
        likelihood with its normalization, and uniform, log-uniform or
        normal priors.
    r_core : int, default=4
        Chebyshev rings about the fine cell of the centre whose cells take
        their exact integrals.
    gl_order : int, default=8
        Order of the Gauss-Legendre rule of the other cells of the central
        block.
    edge_nodes : int, default=16
        Gauss-Legendre nodes on each half of a cell edge in the exact rule.
    chunk : int, optional
        Parameter vectors evaluated together by ``batch_log_likelihood``;
        None evaluates them one at a time.

    Returns
    -------
    JaxLikelihood
        The functions of the problem; see
        :class:`baymorph.experimental.jax_likelihood.builder.JaxLikelihood`.

    Raises
    ------
    ImportError
        If JAX cannot be imported.
    RuntimeError
        If double precision is not enabled in JAX.
    ValueError
        If the problem lies outside what the graph implements.
    """
    try:
        from baymorph.experimental.jax_likelihood import builder
    except ImportError as error:
        missing = (error.name or "").split(".")[0]

        if missing in {"jax", "jaxlib"}:
            raise ImportError(
                "The experimental JAX likelihood needs JAX, which cannot be "
                f"imported ({error}). Install JAX, for example with "
                "`pip install jax`, to build it; the rest of BayMorph does "
                "not need it."
            ) from error

        raise

    return builder.build(
        problem,
        r_core=r_core,
        gl_order=gl_order,
        edge_nodes=edge_nodes,
        chunk=chunk,
    )
