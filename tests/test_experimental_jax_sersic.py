"""The fine cells of the JAX likelihood against today's Sérsic cell rules."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from scipy.special import gammaincinv  # noqa: E402

from baymorph.experimental.jax_likelihood import effective, sersic  # noqa: E402
from baymorph.models.sersic import SersicModel  # noqa: E402
from baymorph.rendering import sersic_hybrid  # noqa: E402
from baymorph.rendering.effective_psf import smooth_window  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _release_compiled_graphs():
    """Free the graphs compiled here once the module is done."""
    yield
    jax.clear_caches()


EDGE_NODES = 16
NODES, WEIGHTS = (jnp.asarray(a) for a in np.polynomial.legendre.leggauss(EDGE_NODES))

# Centres on the fine grid: generic, on a vertical edge line, on a vertex, on
# the centre of a cell.
POSITIONS = {
    "random": (100.3172, 98.8411),
    "line": (100.5, 99.37),
    "vertex": (100.5, 99.5),
    "centre": (100.0, 99.0),
}
PROFILES = [(0.2, 0.25), (1.0, 0.25), (1.0, 1.0), (6.0, 0.25), (6.0, 1.0)]


def _fine_model(n, q, x0, y0, theta=0.3, re=11.0):
    return SersicModel(flux=1.0, re=re, n=n, q=q, theta=theta, x0=x0, y0=y0)


def _centre_cell(model):
    return float(np.floor(model.x0 + 0.5)), float(np.floor(model.y0 + 0.5))


@jax.jit
def _core(x0, y0, re, n, q, cos_theta, sin_theta, bn, centre_x, centre_y):
    return sersic.core_cells(
        x0, y0, re, n, q, cos_theta, sin_theta, bn, 1.0,
        centre_x, centre_y, 2, NODES, WEIGHTS,
    )


def _today_cells(model, rings):
    centre_x, centre_y = _centre_cell(model)
    offsets = range(-rings, rings + 1)

    return np.array(
        [
            [
                sersic_hybrid._semianalytic_pixel_integral(
                    model,
                    pixel_x=centre_x + i,
                    pixel_y=centre_y + j,
                )
                for i in offsets
            ]
            for j in offsets
        ]
    )


def _jax_core(model):
    centre_x, centre_y = _centre_cell(model)

    return np.asarray(
        _core(
            model.x0, model.y0, model.re, model.n, model.q,
            np.cos(model.theta), np.sin(model.theta), model.bn,
            centre_x, centre_y,
        )
    )


def test_bn_matches_scipy_and_its_derivative_is_the_implicit_one() -> None:
    n = np.linspace(0.2, 10.0, 200)
    expected = gammaincinv(2.0 * n, 0.5)
    values = np.asarray(jax.jit(jax.vmap(sersic.sersic_bn))(jnp.asarray(n)))

    assert np.max(np.abs(values - expected) / expected) <= 1e-14

    step = 1e-6 * n
    differences = (
        gammaincinv(2.0 * (n + step), 0.5) - gammaincinv(2.0 * (n - step), 0.5)
    ) / (2.0 * step)
    derivatives = np.asarray(
        jax.jit(jax.vmap(jax.grad(sersic.sersic_bn)))(jnp.asarray(n))
    )

    assert np.max(np.abs(derivatives - differences) / np.abs(differences)) <= 1e-8


@pytest.mark.parametrize("position", list(POSITIONS))
@pytest.mark.parametrize(("n", "q"), PROFILES)
def test_exact_cells_match_today_semianalytic_integrals(n, q, position) -> None:
    model = _fine_model(n, q, *POSITIONS[position])

    assert np.max(np.abs(_jax_core(model) - _today_cells(model, 2))) <= 1e-14


def _cells_one_by_one(model):
    """The same rule with every cell integrated by its own four edges."""
    centre_x, centre_y = _centre_cell(model)
    offsets = jnp.arange(-2, 3, dtype=jnp.float64)
    pixel_x = centre_x + offsets[None, :]
    pixel_y = centre_y + offsets[:, None]
    q = model.q
    m_v, c_v, m_h, c_h = sersic.edge_scales(
        np.cos(model.theta), np.sin(model.theta), q
    )
    left, right = (pixel_x - 0.5) - model.x0, (pixel_x + 0.5) - model.x0
    bottom, top = (pixel_y - 0.5) - model.y0, (pixel_y + 0.5) - model.y0
    arguments = (2.0 * model.n, model.bn, 1.0 / model.n, model.re, NODES, WEIGHTS)

    def horizontal(d):
        return sersic.wedge_integrals(
            -d / (q * m_h), m_h * left + c_h * d, m_h * right + c_h * d, *arguments
        )

    def vertical(d):
        return sersic.wedge_integrals(
            d / (q * m_v), c_v * d + m_v * bottom, c_v * d + m_v * top, *arguments
        )

    total = horizontal(bottom) + vertical(right) - horizontal(top) - vertical(left)

    return np.asarray(total / (2.0 * np.pi))


@pytest.mark.parametrize("position", list(POSITIONS))
def test_shared_edges_match_cells_integrated_one_by_one(position) -> None:
    model = _fine_model(3.0, 0.25, *POSITIONS[position])

    assert np.max(np.abs(_jax_core(model) - _cells_one_by_one(model))) <= 1e-15


@pytest.mark.parametrize("order", [1, 4, 8])
@pytest.mark.parametrize(("n", "q"), [(0.5, 0.25), (4.0, 0.7), (6.0, 1.0)])
def test_gauss_legendre_cells_match_today(order, n, q) -> None:
    model = _fine_model(n, q, *POSITIONS["random"])
    centre_x, centre_y = _centre_cell(model)
    origin = (centre_y - 22.0, centre_x - 22.0)
    expected = sersic_hybrid._render_outer_fixed_fast(
        model, (45, 45), origin=origin, integration_order=order
    )
    values = np.asarray(
        sersic.gauss_legendre_cells(
            model.x0, model.y0, model.re, model.n, model.q,
            np.cos(model.theta), np.sin(model.theta), model.bn,
            model.log_central_intensity, (45, 45), origin[0], origin[1], order,
        )
    )

    assert np.max(np.abs(values - expected)) <= 1e-15 * np.max(expected)


@pytest.mark.parametrize(("n", "q"), [(0.5, 0.25), (6.0, 0.7)])
def test_sixth_order_cell_means_match_today(n, q) -> None:
    model = _fine_model(n, q, 160.31, 158.77)
    shape = (sersic.FINE_BOX, sersic.FINE_BOX)
    expected = sersic_hybrid._render_corrected_point_samples(
        model, shape, origin=(0.0, 0.0)
    )
    samples = sersic.gauss_legendre_cells(
        model.x0, model.y0, model.re, model.n, model.q,
        np.cos(model.theta), np.sin(model.theta), model.bn,
        model.log_central_intensity, (shape[0] + 4, shape[1] + 4), -2.0, -2.0, 1,
    )
    values = np.asarray(sersic.sixth_order_cell_means(samples, shape))

    assert np.max(np.abs(values - expected)) <= 1e-15 * np.max(np.abs(expected))


def test_window_matches_smooth_window() -> None:
    x, y = 30.375, 29.8125
    yy, xx = np.mgrid[10:51, 10:51].astype(float)
    xx = np.concatenate([xx.ravel(), [x, x + 14.0, x + 7.0]])
    yy = np.concatenate([yy.ravel(), [y, y, y]])
    expected = smooth_window(xx, yy, x, y)
    values = np.asarray(
        effective.smooth_window(jnp.asarray(xx - x), jnp.asarray(yy - y))
    )

    assert np.max(np.abs(values - expected)) <= 1e-15
    assert values[-3] == pytest.approx(1.0, abs=2e-12)
    assert values[-2] == 0.0


def _today_stop_ring(model, origin):
    """Today's stop ring of the semi-analytic refinement of a 45 x 45 block."""
    block = sersic_hybrid._render_outer_fixed_fast(
        model, (45, 45), origin=origin, integration_order=4
    )
    _, stop, _, _ = sersic_hybrid._apply_automatic_semianalytic_region(
        model,
        block,
        origin=origin,
        unit_flux_pixel_tolerance=1e-4,
        guard_rings=2,
        max_half_width=16,
        epsabs=1e-13,
        epsrel=1e-12,
    )

    return int(stop)


@pytest.mark.parametrize(
    ("n", "q", "theta", "x0", "y0"),
    [(3.0, 0.25, 0.3, 160.5, 158.5), (6.0, 0.25, 0.0, 159.21, 161.77)],
)
def test_the_fine_box_at_today_stop_ring_matches_today(n, q, theta, x0, y0) -> None:
    model = _fine_model(n, q, x0, y0, theta=theta)
    centre_x, centre_y = _centre_cell(model)
    stop = _today_stop_ring(model, (centre_y - 22.0, centre_x - 22.0))
    shape = (sersic.FINE_BOX, sersic.FINE_BOX)
    expected = sersic_hybrid.render_sersic_cusp_hybrid(model, shape, origin=(0.0, 0.0))
    values = np.asarray(
        sersic.fine_box(
            model.flux, model.re, model.n, model.q,
            np.cos(model.theta), np.sin(model.theta), model.bn,
            model.log_central_intensity, model.x0, model.y0, 0.0, 0.0,
            r_core=stop, gl_order=4, nodes=NODES, weights=WEIGHTS,
        )
    )

    assert np.max(np.abs(values - expected)) <= 1e-14


def test_the_candidate_block_matches_the_block_of_exact_cells() -> None:
    """Four exact rings and order 8 beyond keep the block within 1e-10.

    The reference integrates all 2025 cells of the block semi-analytically
    with today's function: its rings never converge at a tolerance of 1e-300,
    so it stops when every cell is done.
    """
    model = _fine_model(6.0, 0.25, 100.2713, 99.6388, theta=0.0)
    centre_x, centre_y = _centre_cell(model)
    origin = (centre_y - 22.0, centre_x - 22.0)
    reference = sersic_hybrid.render_sersic_hybrid(
        model,
        (45, 45),
        origin=origin,
        unit_flux_pixel_tolerance=1e-300,
        max_half_width=22,
    )
    block = np.array(
        sersic.gauss_legendre_cells(
            model.x0, model.y0, model.re, model.n, model.q,
            np.cos(model.theta), np.sin(model.theta), model.bn,
            model.log_central_intensity, (45, 45), origin[0], origin[1], 8,
        )
    )
    block[18:27, 18:27] = np.asarray(
        sersic.core_cells(
            model.x0, model.y0, model.re, model.n, model.q,
            np.cos(model.theta), np.sin(model.theta), model.bn, 1.0,
            centre_x, centre_y, 4, NODES, WEIGHTS,
        )
    )

    assert np.max(np.abs(block - reference)) <= 1e-10
