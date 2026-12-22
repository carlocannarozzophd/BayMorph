"""Validation tests for experimental hybrid Sérsic rendering."""

from math import erf

import numpy as np
import pytest

from baymorph.models import SersicModel
from baymorph.rendering import sersic_hybrid
from baymorph.rendering.sersic_hybrid import (
    _apply_automatic_semianalytic_region,
    _semianalytic_central_pixel_integral,
    _semianalytic_pixel_integral,
    _semianalytic_pixel_integrals,
    _split_central_pixel_integral,
    render_sersic_hybrid,
)


def gaussian_exact_pixel(
    model,
    *,
    pixel_x,
    pixel_y,
):
    """Return the exact detector-pixel integral for a circular n=0.5 Sérsic."""
    scale = (
        np.sqrt(model.bn)
        / model.re
    )

    xmin = (
        pixel_x - 0.5 - model.x0
    )
    xmax = (
        pixel_x + 0.5 - model.x0
    )
    ymin = (
        pixel_y - 0.5 - model.y0
    )
    ymax = (
        pixel_y + 0.5 - model.y0
    )

    return (
        0.25
        * model.flux
        * (
            erf(scale * xmax)
            - erf(scale * xmin)
        )
        * (
            erf(scale * ymax)
            - erf(scale * ymin)
        )
    )


def selector_result(
    model,
    *,
    tolerance,
    shape=(41, 41),
):
    """Run the automatic selector and expose its diagnostics."""
    baseline = model.render(
        shape=shape,
        renderer="fixed",
        integration_order=1,
    )

    return _apply_automatic_semianalytic_region(
        model,
        baseline,
        origin=(0.0, 0.0),
        unit_flux_pixel_tolerance=tolerance,
        guard_rings=2,
        max_half_width=16,
        epsabs=1.0e-13,
        epsrel=1.0e-12,
    )


@pytest.mark.parametrize(
    ("pixel_x", "pixel_y"),
    [
        (10.0, 10.0),
        (11.0, 10.0),
        (8.0, 12.0),
        (15.0, 4.0),
    ],
)
def test_semianalytic_pixel_matches_gaussian_closed_form(
    pixel_x,
    pixel_y,
):
    model = SersicModel(
        flux=3.7,
        re=2.3,
        n=0.5,
        q=1.0,
        theta=0.73,
        x0=10.37,
        y0=9.82,
    )

    value = _semianalytic_pixel_integral(
        model,
        pixel_x=pixel_x,
        pixel_y=pixel_y,
    )
    expected = gaussian_exact_pixel(
        model,
        pixel_x=pixel_x,
        pixel_y=pixel_y,
    )

    np.testing.assert_allclose(
        value,
        expected,
        rtol=5.0e-13,
        atol=1.0e-15,
    )


def test_central_wrapper_matches_general_semianalytic_integral():
    model = SersicModel(
        flux=1.0,
        re=0.5,
        n=10.0,
        q=0.2,
        theta=0.67,
        x0=20.49,
        y0=19.51,
    )

    central = _semianalytic_central_pixel_integral(
        model,
        pixel_x=20.0,
        pixel_y=20.0,
    )
    general = _semianalytic_pixel_integral(
        model,
        pixel_x=20.0,
        pixel_y=20.0,
    )

    np.testing.assert_allclose(
        central,
        general,
        rtol=0.0,
        atol=0.0,
    )


def test_high_order_split_integral_converges_towards_semianalytic_value():
    model = SersicModel(
        flux=1.0,
        re=0.5,
        n=10.0,
        q=0.2,
        theta=0.0,
        x0=20.49,
        y0=19.51,
    )

    reference = _semianalytic_pixel_integral(
        model,
        pixel_x=20.0,
        pixel_y=20.0,
    )

    value_512 = _split_central_pixel_integral(
        model,
        pixel_x=20.0,
        pixel_y=20.0,
        integration_order=512,
    )
    value_1024 = _split_central_pixel_integral(
        model,
        pixel_x=20.0,
        pixel_y=20.0,
        integration_order=1024,
    )

    assert (
        abs(value_1024 - reference)
        < abs(value_512 - reference)
    )


def test_semianalytic_pixel_scales_linearly_with_flux():
    parameters = {
        "re": 0.5,
        "n": 10.0,
        "q": 0.2,
        "theta": 0.67,
        "x0": 20.49,
        "y0": 19.51,
    }

    unit_model = SersicModel(
        flux=1.0,
        **parameters,
    )
    scaled_model = SersicModel(
        flux=1234.0,
        **parameters,
    )

    unit_value = _semianalytic_pixel_integral(
        unit_model,
        pixel_x=21.0,
        pixel_y=20.0,
    )
    scaled_value = _semianalytic_pixel_integral(
        scaled_model,
        pixel_x=21.0,
        pixel_y=20.0,
    )

    np.testing.assert_allclose(
        scaled_value,
        1234.0 * unit_value,
        rtol=2.0e-13,
        atol=0.0,
    )


def test_automatic_selector_is_flux_scale_invariant():
    parameters = {
        "re": 0.5,
        "n": 10.0,
        "q": 0.2,
        "theta": 0.67,
        "x0": 20.49,
        "y0": 19.51,
    }

    unit_model = SersicModel(
        flux=1.0,
        **parameters,
    )
    bright_model = SersicModel(
        flux=1.0e6,
        **parameters,
    )

    (
        _,
        unit_half_width,
        unit_pixels,
        unit_errors,
    ) = selector_result(
        unit_model,
        tolerance=1.0e-4,
    )

    (
        _,
        bright_half_width,
        bright_pixels,
        bright_errors,
    ) = selector_result(
        bright_model,
        tolerance=1.0e-4,
    )

    assert (
        bright_half_width
        == unit_half_width
    )
    assert bright_pixels == unit_pixels

    np.testing.assert_allclose(
        bright_errors,
        unit_errors,
        rtol=2.0e-10,
        atol=1.0e-15,
    )


def test_difficult_profile_requires_at_least_as_much_refinement_as_smooth_profile():
    smooth = SersicModel(
        flux=1.0,
        re=5.0,
        n=0.5,
        q=1.0,
        theta=0.0,
        x0=20.35,
        y0=20.40,
    )
    difficult = SersicModel(
        flux=1.0,
        re=0.5,
        n=10.0,
        q=0.2,
        theta=0.67,
        x0=20.49,
        y0=19.51,
    )

    (
        _,
        smooth_half_width,
        smooth_pixels,
        _,
    ) = selector_result(
        smooth,
        tolerance=1.0e-4,
    )

    (
        _,
        difficult_half_width,
        difficult_pixels,
        _,
    ) = selector_result(
        difficult,
        tolerance=1.0e-4,
    )

    assert (
        difficult_half_width
        >= smooth_half_width
    )
    assert (
        difficult_pixels
        >= smooth_pixels
    )


def test_automatic_selector_terminal_guard_rings_meet_tolerance():
    model = SersicModel(
        flux=1.0,
        re=0.5,
        n=10.0,
        q=0.2,
        theta=0.67,
        x0=20.49,
        y0=19.51,
    )

    (
        _,
        _,
        _,
        ring_errors,
    ) = selector_result(
        model,
        tolerance=1.0e-4,
    )

    assert len(ring_errors) >= 2
    assert ring_errors[-1] <= 1.0e-4
    assert ring_errors[-2] <= 1.0e-4


def test_hybrid_renderer_returns_finite_non_negative_image():
    model = SersicModel(
        flux=1.0e5,
        re=5.0,
        n=8.0,
        q=0.3,
        theta=0.6,
        x0=20.35,
        y0=20.40,
    )

    image = render_sersic_hybrid(
        model,
        shape=(41, 41),
        unit_flux_pixel_tolerance=1.0e-4,
    )

    assert image.shape == (41, 41)
    assert np.all(np.isfinite(image))
    assert np.all(image >= 0.0)


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        (
            "unit_flux_pixel_tolerance",
            0.0,
        ),
        (
            "unit_flux_pixel_tolerance",
            -1.0,
        ),
        (
            "guard_rings",
            0,
        ),
        (
            "max_half_width",
            -1,
        ),
    ],
)
def test_hybrid_renderer_rejects_invalid_selector_configuration(
    keyword,
    value,
):
    model = SersicModel(
        flux=1.0,
        re=3.0,
        n=2.0,
        q=0.8,
        theta=0.2,
        x0=10.0,
        y0=10.0,
    )

    arguments = {
        "unit_flux_pixel_tolerance": 1.0e-4,
        keyword: value,
    }

    with pytest.raises(ValueError):
        render_sersic_hybrid(
            model,
            shape=(21, 21),
            **arguments,
        )


def test_selector_raises_when_maximum_region_is_insufficient():
    model = SersicModel(
        flux=1.0,
        re=0.5,
        n=10.0,
        q=0.2,
        theta=0.67,
        x0=20.49,
        y0=19.51,
    )

    with pytest.raises(
        RuntimeError,
        match="did not converge",
    ):
        render_sersic_hybrid(
            model,
            shape=(41, 41),
            unit_flux_pixel_tolerance=1.0e-12,
            guard_rings=2,
            max_half_width=1,
        )


def test_central_wrapper_rejects_noncentral_pixel():
    model = SersicModel(
        flux=1.0,
        re=3.0,
        n=2.0,
        q=0.8,
        theta=0.2,
        x0=10.0,
        y0=10.0,
    )

    with pytest.raises(
        ValueError,
        match="containing the Sersic centre",
    ):
        _semianalytic_central_pixel_integral(
            model,
            pixel_x=8.0,
            pixel_y=8.0,
        )


def test_collinear_pixel_vertices_are_merged_without_integration_warning():
    """Numerically coincident angular breakpoints must form one ray."""
    import warnings

    from scipy.integrate import IntegrationWarning

    from baymorph.rendering.sersic_hybrid import (
        _pixel_angular_breakpoints,
    )

    model = SersicModel(
        flux=1.0,
        re=0.5,
        n=2.0,
        q=1.0,
        theta=0.0,
        x0=32.49,
        y0=31.51,
    )

    breakpoints = _pixel_angular_breakpoints(
        model,
        pixel_x=33.0,
        pixel_y=31.0,
    )

    assert len(breakpoints) == 3

    with warnings.catch_warnings():
        warnings.simplefilter(
            "error",
            IntegrationWarning,
        )

        value = _semianalytic_pixel_integral(
            model,
            pixel_x=33.0,
            pixel_y=31.0,
        )

    assert np.isfinite(value)
    assert value > 0.0


@pytest.mark.parametrize(
    "parameters",
    [
        {
            "flux": 2.3e5,
            "re": 8.7,
            "n": 1.0,
            "q": 0.73,
            "theta": 0.37,
            "x0": 15.2,
            "y0": 14.8,
        },
        {
            "flux": 8.1e5,
            "re": 21.4,
            "n": 4.0,
            "q": 0.41,
            "theta": -0.82,
            "x0": 17.31,
            "y0": 16.67,
        },
        {
            "flux": 1.7e6,
            "re": 32.0,
            "n": 7.5,
            "q": 0.88,
            "theta": 1.13,
            "x0": 18.49,
            "y0": 15.51,
        },
    ],
)
def test_fast_outer_renderer_matches_independent_fixed_reference(
    parameters,
):
    """Production outer rendering must match the generic fixed reference."""
    from baymorph.rendering.sersic_hybrid import (
        _render_outer_fixed_fast,
    )

    model = SersicModel(
        **parameters
    )

    shape = (37, 41)
    origin = (-3.0, 2.0)
    integration_order = 4

    reference = model.render(
        shape,
        renderer="fixed",
        integration_order=integration_order,
        origin=origin,
    )

    fast = _render_outer_fixed_fast(
        model,
        shape,
        origin=origin,
        integration_order=integration_order,
    )

    np.testing.assert_allclose(
        fast,
        reference,
        rtol=5.0e-13,
        atol=1.0e-13,
    )

    np.testing.assert_allclose(
        np.sum(fast),
        np.sum(reference),
        rtol=5.0e-14,
        atol=1.0e-12,
    )


def central_pixels(half_width):
    """Return the coordinates of the pixels within a half-width of (10, 10)."""
    offsets = np.arange(-half_width, half_width + 1.0)
    rows, columns = np.meshgrid(offsets, offsets, indexing="ij")

    return 10.0 + columns.ravel(), 10.0 + rows.ravel()


def one_by_one(model, pixel_x, pixel_y):
    """Return the integral of each pixel from its own quadrature."""
    return np.array(
        [
            _semianalytic_pixel_integral(model, pixel_x=float(x), pixel_y=float(y))
            for x, y in zip(pixel_x, pixel_y, strict=True)
        ]
    )


def test_the_nodes_of_the_first_step_are_those_of_gauss_and_kronrod():
    # Independent answers: the ten Gauss nodes and weights of NumPy, and the
    # moments of (-1, 1), which the Kronrod rule gives exactly to degree 31.
    nodes = sersic_hybrid._KRONROD_NODES
    gauss = sersic_hybrid._GAUSS_WEIGHTS
    expected_nodes, expected_weights = np.polynomial.legendre.leggauss(10)

    assert np.all(np.diff(nodes) > 0.0)
    np.testing.assert_allclose(nodes[gauss > 0.0], expected_nodes, atol=1.0e-15)
    np.testing.assert_allclose(gauss[gauss > 0.0], expected_weights, atol=1.0e-15)

    for degree in range(32):
        moment = np.sum(sersic_hybrid._KRONROD_WEIGHTS * nodes**degree)
        exact = 0.0 if degree % 2 else 2.0 / (degree + 1.0)

        assert abs(moment - exact) <= 2.0e-15, degree


def test_pixels_integrated_together_match_the_gaussian_closed_form():
    pixel_x, pixel_y = central_pixels(6)

    for re, x0, y0 in ((2.3, 10.37, 9.82), (0.6, 10.0, 10.5), (15.0, 10.49, 10.49)):
        model = SersicModel(flux=3.7, re=re, n=0.5, q=1.0, theta=0.73, x0=x0, y0=y0)
        expected = [
            gaussian_exact_pixel(model, pixel_x=x, pixel_y=y)
            for x, y in zip(pixel_x, pixel_y, strict=True)
        ]

        np.testing.assert_allclose(
            _semianalytic_pixel_integrals(model, pixel_x, pixel_y),
            expected,
            rtol=5.0e-13,
            atol=1.0e-15,
        )


def test_pixels_integrated_together_equal_their_own_quadratures():
    # The centre lies anywhere in its pixel, on its own centre, on an edge, on
    # a vertex and beside an edge, where the intervals must be graded.
    rng = np.random.default_rng(20261222)
    pixel_x, pixel_y = central_pixels(2)
    centres = [(0.0, 0.0), (0.5, 0.2), (0.5, 0.5), (0.25, 0.25), (0.5 - 1.0e-6, 0.1)]
    centres += list(rng.uniform(-0.5, 0.5, size=(20, 2)))

    for x, y in centres:
        model = SersicModel(
            flux=2.0,
            re=10.0 ** rng.uniform(0.0, 2.0),
            n=rng.uniform(0.3, 8.0),
            q=rng.uniform(0.2, 1.0),
            theta=rng.uniform(-0.5 * np.pi, 0.5 * np.pi),
            x0=10.0 + x,
            y0=10.0 + y,
        )

        np.testing.assert_allclose(
            _semianalytic_pixel_integrals(model, pixel_x, pixel_y),
            one_by_one(model, pixel_x, pixel_y),
            rtol=1.0e-13,
            atol=2.0e-15,
        )


def test_an_interval_that_does_not_pass_its_test_is_left_to_quad(monkeypatch):
    model = SersicModel(flux=1.0, re=3.0, n=4.0, q=0.4, theta=0.6, x0=10.3, y0=9.9)
    pixel_x, pixel_y = central_pixels(1)
    expected = one_by_one(model, pixel_x, pixel_y)
    left = []

    def recorded(model, *, pixel_x, pixel_y, **tolerances):
        left.append((pixel_x, pixel_y))

        return _semianalytic_pixel_integral(
            model, pixel_x=pixel_x, pixel_y=pixel_y, **tolerances
        )

    monkeypatch.setattr(sersic_hybrid, "_semianalytic_pixel_integral", recorded)
    together = _semianalytic_pixel_integrals(model, pixel_x, pixel_y)

    assert left == []

    monkeypatch.setattr(sersic_hybrid, "_MAXIMUM_HALVINGS", 0)
    first_step_only = _semianalytic_pixel_integrals(model, pixel_x, pixel_y)

    assert (10.0, 10.0) in left
    np.testing.assert_allclose(together, expected, rtol=1.0e-13)
    np.testing.assert_allclose(first_step_only, expected, rtol=1.0e-13)


@pytest.mark.parametrize(
    ("x0", "y0"),
    [(10.2, 9.7), (0.1, 0.3), (-0.8, 6.0), (20.4, 20.2)],
)
def test_the_refined_region_holds_the_integrals_of_its_rings(x0, y0):
    # The centre in the image, at its corner and just outside: the refinement
    # replaces the pixels within its half-width, counts them, and records the
    # largest change of each ring that holds pixels.
    model = SersicModel(flux=50.0, re=1.5, n=4.0, q=0.6, theta=0.4, x0=x0, y0=y0)
    shape = (21, 21)
    baseline = model.render(shape=shape, renderer="fixed", integration_order=4)
    image, half_width, count, errors = _apply_automatic_semianalytic_region(
        model,
        baseline,
        origin=(0.0, 0.0),
        unit_flux_pixel_tolerance=1.0e-4,
        guard_rings=2,
        max_half_width=16,
        epsabs=1.0e-13,
        epsrel=1.0e-12,
    )
    rows, columns = np.indices(shape)
    ring = np.maximum(
        np.abs(columns - np.floor(x0 + 0.5)), np.abs(rows - np.floor(y0 + 0.5))
    )
    inside = ring <= half_width
    expected = one_by_one(model, columns[inside], rows[inside])
    changes = np.abs(image - baseline) / model.flux

    assert count == np.count_nonzero(inside)
    np.testing.assert_array_equal(image[~inside], baseline[~inside])
    np.testing.assert_allclose(image[inside], expected, rtol=1.0e-13, atol=1.0e-15)
    np.testing.assert_allclose(
        errors,
        [np.max(changes[ring == width]) for width in np.unique(ring[inside])],
        rtol=1.0e-12,
    )
    assert max(errors[-2:]) <= 1.0e-4


def _exact(model, shape):
    """Return the semi-analytic integral of the profile over every pixel."""
    rows, columns = np.indices(shape, dtype=float)

    return _semianalytic_pixel_integrals(
        model, columns.ravel(), rows.ravel()
    ).reshape(shape)


@pytest.mark.parametrize("renderer", ["hybrid", "hybrid_cusp"])
@pytest.mark.parametrize(
    ("x0", "y0"),
    [(-16.0, 10.0), (-17.3, 4.0), (-40.0, 9.0), (36.4, 10.0), (10.0, 60.0), (-30, -25)],
)
def test_an_image_far_from_the_centre_is_drawn_without_refinement(x0, y0, renderer):
    # It starts 16 px or more from the pixel of the centre, so at most one of
    # its rings lies where the refinement looks for two that need none.
    model = SersicModel(flux=50.0, re=3.0, n=4.0, q=0.6, theta=0.4, x0=x0, y0=y0)
    shape = (21, 21)

    np.testing.assert_allclose(
        model.render(shape, renderer=renderer),
        _exact(model, shape),
        rtol=0.0,
        atol=1.0e-9 * model.flux,
    )


@pytest.mark.parametrize("x0", [-1.0, -2.0, -15.0])
def test_an_image_near_the_centre_is_still_refined(x0):
    # Without the refinement a pixel beside the centre of this compact profile
    # is wrong by about 1e-2 of the flux.
    model = SersicModel(flux=1.0, re=0.5, n=4.0, q=0.7, theta=0.3, x0=x0, y0=10.0)
    shape = (21, 21)
    error = np.abs(model.render(shape) - _exact(model, shape))

    assert np.max(error) < 1.0e-6


@pytest.mark.parametrize(
    ("n", "re", "q", "documented"),
    [(1.0, 2.0, 0.25, 4.7e-5), (0.5, 1.0, 0.5, 1.6e-6), (1.0, 1.0, 1.0, 4.0e-8)],
)
def test_the_documented_accuracy_of_the_integrator(n, re, q, documented):
    # The largest error of a pixel, in units of the total flux, for the worst
    # profile of each class of docs/models/COMPONENTS.md: with its centre on a
    # corner of the pixels.
    model = SersicModel(flux=1.0, re=re, n=n, q=q, theta=-1.2, x0=10.5, y0=10.5)
    shape = (21, 21)
    error = np.abs(model.render(shape) - _exact(model, shape))

    assert np.max(error) == pytest.approx(documented, rel=0.05)


@pytest.mark.parametrize(
    "tolerances",
    [{"epsabs": -1.0}, {"epsrel": np.nan}, {"epsabs": 0.0, "epsrel": 0.0}],
)
def test_hybrid_renderer_rejects_invalid_quadrature_tolerances(tolerances):
    model = SersicModel(flux=1.0, re=3.0, n=2.0, q=0.8, theta=0.2, x0=10.0, y0=10.0)

    with pytest.raises(ValueError, match="epsabs|epsrel|tolerance"):
        render_sersic_hybrid(model, shape=(21, 21), **tolerances)
