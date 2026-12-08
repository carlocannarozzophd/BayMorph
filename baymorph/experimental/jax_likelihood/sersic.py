"""Cell integrals of a Sérsic profile on the fine grid, in JAX.

The fine grid is that of the effective-PSF rendering: cells
``SUBPIXEL_FACTOR`` times smaller than a native pixel, on which the profile
``SersicModel.scaled(SUBPIXEL_FACTOR)`` has its radius, centre and flux. Fine
cell ``J`` is centred at the fine coordinate ``J``. Three rules give the
cells of the fine box of the window:

- every cell takes the point samples at the cell centres corrected to sixth
  order, the operations of ``_render_corrected_point_samples``;
- the block of ``2 * DEFAULT_CUSP_HALF_WIDTH + 1`` cells per side about the
  cell that holds the centre takes the tensor Gauss-Legendre rule of a fixed
  order, the operations of ``_render_outer_fixed_fast``;
- the cells within ``r_core`` Chebyshev rings of the centre cell take their
  exact integrals, a sum of signed integrals along their four edges.

Every shape is static: only the positions depend on the parameters.

The exact rule. In the frame rotated by the position angle and stretched by
``1 / q`` across the major axis, the profile is circular, and the flux of a
cell is the sum over its four directed edges of
``sign(h) F / (2 pi) * integral of P(2n, b_n (R / re)**(1 / n)) dphi``, with
``P`` the regularized lower incomplete gamma function, ``h`` the signed
distance of the centre from the edge line and ``phi`` the angle seen from
the centre. Along an edge, ``t = |h| sinh(u)`` turns the angular integral
into ``integral of P(|h| cosh u) / cosh(u) du``. Each edge is cut at the foot
of the perpendicular from the centre, or at its midpoint when the foot lies
outside it, and each half takes ``edge_nodes`` Gauss-Legendre nodes in
``u``. The geometry of an edge is taken in the detector frame, where every
edge is parallel to an axis: its distance from the centre is one exact
subtraction, so an edge through the centre has ``h`` exactly zero whatever
the angle, the axis ratio and the compiler. Below ``|h| = 1e-10`` fine cell
the integral is extended linearly in ``h`` from its value at that distance,
which keeps it finite, with the right derivative, on the line itself.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import gammainc, gammaln

from baymorph.experimental.jax_likelihood._backend import keep_rounded
from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR, WINDOW_HALF
from baymorph.rendering.sersic_hybrid import DEFAULT_CUSP_HALF_WIDTH

__all__ = [
    "BLOCK_HALF_WIDTH",
    "BN_NEWTON_STEPS",
    "EDGE_LINEAR_DISTANCE",
    "FINE_BOX",
    "SIXTH_ORDER_FILTER",
    "core_cells",
    "edge_scales",
    "fine_box",
    "fine_coordinate",
    "gauss_legendre_cells",
    "log_central_intensity",
    "sersic_bn",
    "sixth_order_cell_means",
    "wedge_integrals",
]

BN_NEWTON_STEPS = 6
"""Newton steps of ``b_n``; four reach rounding on ``n`` from 0.2 to 10."""

EDGE_LINEAR_DISTANCE = 1.0e-10
"""Distance of the centre from an edge line, in fine cells, below which the
integral along the edge is extended linearly from its value there."""

BLOCK_HALF_WIDTH = int(DEFAULT_CUSP_HALF_WIDTH)
"""Half-width, in fine cells, of the central block of the fine box."""

FINE_BOX = (2 * WINDOW_HALF + 1) * SUBPIXEL_FACTOR
"""Side, in fine cells, of the fine box of the window."""

SIXTH_ORDER_FILTER = tuple(
    float(value) for value in np.array([-17.0, 308.0, 5178.0, 308.0, -17.0]) / 5760.0
)
"""Weights of the sixth-order correction of point samples into cell means."""


def _bn_start(n: jax.Array) -> jax.Array:
    """Return a starting value of ``b_n`` for Newton's method.

    For ``2n >= 0.72`` the large-index expansion
    ``2n - 1/3 + 4 / (405 n) + 46 / (25515 n**2)``; below, the small-shape
    value ``(Gamma(2n + 1) / 2)**(1 / (2n))`` that follows from
    ``P(a, x) ~ x**a / Gamma(a + 1)``. Only the convergence from it matters.
    """
    shape = 2.0 * n
    large = shape - 1.0 / 3.0 + 4.0 / (405.0 * n) + 46.0 / (25515.0 * n * n)
    small = jnp.exp((gammaln(shape + 1.0) + jnp.log(0.5)) / shape)

    return jnp.where(shape >= 0.72, large, small)


@jax.custom_jvp
def sersic_bn(n: jax.Array) -> jax.Array:
    """Return ``b_n``, the root of ``P(2n, b_n) = 1/2``.

    Newton's method in ``t = log b``, which keeps ``b`` positive, takes
    :data:`BN_NEWTON_STEPS` steps from :func:`_bn_start`. The derivative is
    that of the implicit function, ``db/dn = -2 (dP/da)(2n, b) / p(2n, b)``
    with ``p`` the Gamma density, not that of the iteration.
    """
    shape = 2.0 * n
    log_b = jnp.log(_bn_start(n))

    for _ in range(BN_NEWTON_STEPS):
        b = jnp.exp(log_b)
        residual = gammainc(shape, b) - 0.5
        # d/dt P(a, e^t) = x p(a, x) at x = e^t.
        slope = jnp.exp(shape * log_b - b - gammaln(shape))
        log_b = log_b - residual / slope

    return jnp.exp(log_b)


@sersic_bn.defjvp
def _sersic_bn_jvp(primals, tangents):
    (n,), (n_dot,) = primals, tangents
    b = sersic_bn(n)
    shape = 2.0 * n
    _, p_dot = jax.jvp(
        lambda a: gammainc(a, b),
        (shape,),
        (2.0 * n_dot,),
    )
    density = jnp.exp((shape - 1.0) * jnp.log(b) - b - gammaln(shape))

    return b, -p_dot / density


def log_central_intensity(
    flux: jax.Array,
    re: jax.Array,
    n: jax.Array,
    q: jax.Array,
    bn: jax.Array,
) -> jax.Array:
    """Return the logarithm of the central surface brightness.

    The total flux of the elliptical profile is
    ``2 pi q I_0 re**2 n b_n**(-2n) Gamma(2n)``, summed in the order of
    ``SersicModel.log_central_intensity``.
    """
    log_normalization = (
        np.log(2.0 * np.pi)
        + jnp.log(q)
        + 2.0 * jnp.log(re)
        + jnp.log(n)
        + gammaln(2.0 * n)
        - 2.0 * n * jnp.log(bn)
    )

    return jnp.log(flux) - log_normalization


def fine_coordinate(native: jax.Array) -> jax.Array:
    """Return the fine coordinate of a native one, rounded as today rounds it.

    ``SersicModel.scaled`` maps ``x`` to ``factor * (x + 0.5) - 0.5``; the
    product is kept rounded on its own, so that the cell that holds the
    centre is the cell today's renderer picks.
    """
    return keep_rounded(SUBPIXEL_FACTOR * (native + 0.5)) - 0.5


def edge_scales(
    cos_theta: jax.Array,
    sin_theta: jax.Array,
    q: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return the scale factors of detector edges in the circular frame.

    A vertical detector edge (direction ``+y``) maps to a segment of length
    ``m_v`` per unit length; the centre at detector distance ``d`` from its
    line lies at ``h = d / (q m_v)`` from it, and a point of the edge at
    ``dy`` from the centre's row projects to ``t = c_v d + m_v dy``.
    Horizontal edges (direction ``+x``) likewise have ``h = -d / (q m_h)``
    and ``t = m_h dx + c_h d``.

    Returns
    -------
    tuple of jax.Array
        ``(m_v, c_v, m_h, c_h)``.
    """
    m_v = jnp.sqrt(sin_theta * sin_theta + (cos_theta / q) ** 2)
    m_h = jnp.sqrt(cos_theta * cos_theta + (sin_theta / q) ** 2)
    shear = cos_theta * sin_theta * (1.0 - 1.0 / (q * q))

    return m_v, shear / m_v, m_h, shear / m_h


def wedge_integrals(
    h: jax.Array,
    t1: jax.Array,
    t2: jax.Array,
    shape: jax.Array,
    bn: jax.Array,
    inverse_n: jax.Array,
    re: jax.Array,
    nodes: jax.Array,
    weights: jax.Array,
) -> jax.Array:
    """Return the signed angular integrals of ``P`` along directed edges.

    Each edge runs from ``t1`` to ``t2`` along its line, at signed distance
    ``h`` from the centre, in the circular frame. Its integral is
    ``sign(h) * integral of P(|h| cosh u) / cosh(u) du`` over
    ``[asinh(t1 / |h|), asinh(t2 / |h|)]``, cut at ``u = 0`` when the foot
    of the perpendicular lies inside the edge and at the midpoint otherwise,
    without the factor ``F / (2 pi)``. Below :data:`EDGE_LINEAR_DISTANCE` it
    is ``h * I / EDGE_LINEAR_DISTANCE``, with ``I`` the integral at that
    distance: exact to order ``EDGE_LINEAR_DISTANCE**(1 + 1/n)`` relative.

    Parameters
    ----------
    h, t1, t2 : jax.Array
        Broadcastable arrays of the edges, in fine cells.
    shape : jax.Array
        Gamma shape ``2n``.
    bn, inverse_n, re : jax.Array
        ``b_n``, ``1 / n`` and the effective radius in fine cells.
    nodes, weights : jax.Array
        Gauss-Legendre rule on ``[-1, 1]`` used on each half of an edge.
    """
    distance = jnp.abs(h)
    reach = jnp.maximum(distance, EDGE_LINEAR_DISTANCE)
    u1 = jnp.arcsinh(t1 / reach)
    u2 = jnp.arcsinh(t2 / reach)
    cut = jnp.where((u1 < 0.0) & (u2 > 0.0), 0.0, 0.5 * (u1 + u2))
    total = jnp.zeros_like(u1)

    for lower, upper in ((u1, cut), (cut, u2)):
        middle = 0.5 * (lower + upper)
        half = 0.5 * (upper - lower)
        u = middle[..., None] + half[..., None] * nodes
        stretch = jnp.cosh(u)
        radius = reach[..., None] * stretch
        fraction = gammainc(
            shape,
            bn * jnp.exp(inverse_n * jnp.log(radius / re)),
        )
        total = total + half * jnp.sum(weights * fraction / stretch, axis=-1)

    return jnp.where(
        distance >= EDGE_LINEAR_DISTANCE,
        jnp.sign(h) * total,
        h * total / EDGE_LINEAR_DISTANCE,
    )


def core_cells(
    x0: jax.Array,
    y0: jax.Array,
    re: jax.Array,
    n: jax.Array,
    q: jax.Array,
    cos_theta: jax.Array,
    sin_theta: jax.Array,
    bn: jax.Array,
    flux: jax.Array,
    centre_x: jax.Array,
    centre_y: jax.Array,
    r_core: int,
    nodes: jax.Array,
    weights: jax.Array,
) -> jax.Array:
    """Return the exact flux of the cells within ``r_core`` rings of a cell.

    Parameters
    ----------
    x0, y0, re : jax.Array
        Centre and effective radius on the fine grid.
    n, q, cos_theta, sin_theta, bn, flux : jax.Array
        The other profile quantities.
    centre_x, centre_y : jax.Array
        Fine index (as a float) of the cell that holds the centre.
    r_core : int
        Static number of rings.
    nodes, weights : jax.Array
        Gauss-Legendre rule of each half-edge.

    Returns
    -------
    jax.Array
        Element ``[j, i]`` is the cell at fine row ``centre_y - r_core + j``
        and column ``centre_x - r_core + i``. The edges are shared by the
        cells on either side: cell ``[j, i]`` is
        ``H[j, i] + V[j, i + 1] - H[j + 1, i] - V[j, i]``.
    """
    side = 2 * r_core + 1
    offsets = jnp.arange(-r_core, r_core + 2, dtype=jnp.float64)
    line_x = (centre_x + offsets - 0.5) - x0
    line_y = (centre_y + offsets - 0.5) - y0
    m_v, c_v, m_h, c_h = edge_scales(cos_theta, sin_theta, q)
    shape = 2.0 * n
    inverse_n = 1.0 / n
    # Horizontal +x edges [k, i] on the line y = line_y[k], from x = line_x[i]
    # to x = line_x[i + 1].
    horizontal = wedge_integrals(
        jnp.broadcast_to(-line_y[:, None] / (q * m_h), (side + 1, side)),
        m_h * line_x[None, :-1] + c_h * line_y[:, None],
        m_h * line_x[None, 1:] + c_h * line_y[:, None],
        shape,
        bn,
        inverse_n,
        re,
        nodes,
        weights,
    )
    # Vertical +y edges [j, k] on the line x = line_x[k], from y = line_y[j]
    # to y = line_y[j + 1].
    vertical = wedge_integrals(
        jnp.broadcast_to(line_x[None, :] / (q * m_v), (side, side + 1)),
        c_v * line_x[None, :] + m_v * line_y[:-1, None],
        c_v * line_x[None, :] + m_v * line_y[1:, None],
        shape,
        bn,
        inverse_n,
        re,
        nodes,
        weights,
    )
    cells = (
        horizontal[:-1, :]
        + vertical[:, 1:]
        - horizontal[1:, :]
        - vertical[:, :-1]
    )

    return flux * cells / (2.0 * np.pi)


def gauss_legendre_cells(
    x0: jax.Array,
    y0: jax.Array,
    re: jax.Array,
    n: jax.Array,
    q: jax.Array,
    cos_theta: jax.Array,
    sin_theta: jax.Array,
    bn: jax.Array,
    log_intensity: jax.Array,
    shape: tuple[int, int],
    origin_y: jax.Array,
    origin_x: jax.Array,
    order: int,
) -> jax.Array:
    """Return cell fluxes by the tensor Gauss-Legendre rule of ``order``.

    The operations of ``_render_outer_fixed_fast``, on cells of unit side
    whose cell ``[0, 0]`` is centred at ``(origin_x, origin_y)``. The node
    pairs are summed in today's order, the node across the x axis outer, by
    one loop whose body is compiled once. A node exactly on the centre takes
    the central intensity through a guarded branch, so that the gradient
    stays finite there.
    """
    nodes, weights = np.polynomial.legendre.leggauss(order)
    rows, columns = shape
    pixel_x = jnp.arange(columns, dtype=jnp.float64)[None, :] + origin_x
    pixel_y = jnp.arange(rows, dtype=jnp.float64)[:, None] + origin_y
    dx = pixel_x - x0
    dy = pixel_y - y0
    x_rotated_centre = dx * cos_theta + dy * sin_theta
    y_rotated_centre = -dx * sin_theta + dy * cos_theta
    inverse_q_squared = 1.0 / (q * q)
    inverse_re_squared = 1.0 / (re * re)
    radial_exponent = 0.5 / n
    central = jnp.exp(log_intensity)
    pairs = (
        jnp.asarray(np.repeat(nodes, order)),
        jnp.asarray(np.tile(nodes, order)),
        jnp.asarray(np.outer(weights, weights).ravel()),
    )

    def add_node(image, pair):
        xi, yi, weight = pair
        x_rotated = x_rotated_centre + 0.5 * (xi * cos_theta + yi * sin_theta)
        y_rotated = y_rotated_centre + 0.5 * (-xi * sin_theta + yi * cos_theta)
        scaled_squared = (
            x_rotated * x_rotated
            + y_rotated * y_rotated * inverse_q_squared
        ) * inverse_re_squared
        positive = scaled_squared > 0.0
        safe = jnp.where(positive, scaled_squared, 1.0)
        value = jnp.where(
            positive,
            jnp.exp(log_intensity - bn * safe**radial_exponent),
            central,
        )

        return image + weight * value, None

    image, _ = lax.scan(add_node, jnp.zeros(shape, dtype=jnp.float64), pairs)

    return 0.25 * image


def sixth_order_cell_means(
    samples: jax.Array,
    shape: tuple[int, int],
) -> jax.Array:
    """Return cell means from point samples, as ``sixth_order_cell_means``.

    ``samples`` holds the profile at the centres of ``shape`` extended by two
    cells on every side; the filter :data:`SIXTH_ORDER_FILTER` runs along
    each axis, summed in today's order.
    """
    rows, columns = shape
    filtered = SIXTH_ORDER_FILTER[0] * samples[0:rows]

    for offset in range(1, 5):
        filtered = filtered + SIXTH_ORDER_FILTER[offset] * samples[
            offset:offset + rows
        ]

    means = SIXTH_ORDER_FILTER[0] * filtered[:, 0:columns]

    for offset in range(1, 5):
        means = means + SIXTH_ORDER_FILTER[offset] * filtered[
            :, offset:offset + columns
        ]

    return means


def fine_box(
    flux: jax.Array,
    re_fine: jax.Array,
    n: jax.Array,
    q: jax.Array,
    cos_theta: jax.Array,
    sin_theta: jax.Array,
    bn: jax.Array,
    log_intensity_fine: jax.Array,
    x0_fine: jax.Array,
    y0_fine: jax.Array,
    first_row: jax.Array,
    first_column: jax.Array,
    *,
    r_core: int,
    gl_order: int,
    nodes: jax.Array,
    weights: jax.Array,
) -> jax.Array:
    """Return the cell fluxes of the fine box of the window.

    Parameters
    ----------
    flux, re_fine, n, q, cos_theta, sin_theta, bn : jax.Array
        Profile quantities, the radius in fine cells.
    log_intensity_fine : jax.Array
        Logarithm of the central intensity per fine cell area.
    x0_fine, y0_fine : jax.Array
        Centre on the fine grid.
    first_row, first_column : jax.Array
        Fine index, as a float, of the first cell of the box.
    r_core, gl_order : int
        Static rings of exact cells and order of the block's rule.
    nodes, weights : jax.Array
        Gauss-Legendre rule of each half-edge of the exact cells.

    Returns
    -------
    jax.Array
        The box, :data:`FINE_BOX` cells per side.
    """
    half = BLOCK_HALF_WIDTH
    block_side = 2 * half + 1
    samples = gauss_legendre_cells(
        x0_fine,
        y0_fine,
        re_fine,
        n,
        q,
        cos_theta,
        sin_theta,
        bn,
        log_intensity_fine,
        (FINE_BOX + 4, FINE_BOX + 4),
        first_row - 2.0,
        first_column - 2.0,
        1,
    )
    box = sixth_order_cell_means(samples, (FINE_BOX, FINE_BOX))
    # The cell that holds the centre, in the box, as today's renderer finds
    # it; it lies between cells 154 and 164, so the block always fits.
    centre_row = jnp.floor(y0_fine - first_row + 0.5)
    centre_column = jnp.floor(x0_fine - first_column + 0.5)
    block = gauss_legendre_cells(
        x0_fine,
        y0_fine,
        re_fine,
        n,
        q,
        cos_theta,
        sin_theta,
        bn,
        log_intensity_fine,
        (block_side, block_side),
        first_row + centre_row - half,
        first_column + centre_column - half,
        gl_order,
    )
    core = core_cells(
        x0_fine,
        y0_fine,
        re_fine,
        n,
        q,
        cos_theta,
        sin_theta,
        bn,
        flux,
        first_column + centre_column,
        first_row + centre_row,
        r_core,
        nodes,
        weights,
    )
    block = block.at[
        half - r_core:half + r_core + 1,
        half - r_core:half + r_core + 1,
    ].set(core)

    return lax.dynamic_update_slice(
        box,
        block,
        (
            (centre_row - half).astype(jnp.int32),
            (centre_column - half).astype(jnp.int32),
        ),
    )
