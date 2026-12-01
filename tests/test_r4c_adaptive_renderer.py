"""The adaptive Sérsic renderer refuses an image with unconverged pixels."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

from baymorph.models.double_sersic import DoubleSersicModel
from baymorph.models.sersic import SersicModel
from baymorph.rendering import IntegrationCell, integrate_adaptively

SHAPE = (7, 7)

CUSP = {"flux": 1.0, "re": 2.0, "n": 6.0, "q": 0.8, "theta": 0.3, "x0": 3.2, "y0": 3.4}

SMOOTH = {**CUSP, "re": 5.0, "n": 1.0}


def _pixelwise(model, *, max_depth=6, rtol=1.0e-6, atol=1.0e-12):
    """Integrate each pixel directly, as the renderer does, and count the flags."""
    image = np.empty(SHAPE)
    unconverged = 0

    for y, x in np.ndindex(SHAPE):
        cell = IntegrationCell(xmin=x - 0.5, xmax=x + 0.5, ymin=y - 0.5, ymax=y + 0.5)

        def integrate(candidate: IntegrationCell) -> float:
            return float(
                model._integrate_rectangle(
                    xmin=candidate.xmin,
                    xmax=candidate.xmax,
                    ymin=candidate.ymin,
                    ymax=candidate.ymax,
                    integration_order=4,
                )
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = integrate_adaptively(
                cell, integrate, rtol=rtol, atol=atol, max_depth=max_depth
            )

        image[y, x] = result.value
        unconverged += not result.converged

    return image, unconverged


def _runtime_warnings(caught):
    return [item for item in caught if issubclass(item.category, RuntimeWarning)]


def test_an_unconverged_cusp_raises_and_gives_its_count() -> None:
    model = SersicModel(**CUSP)
    _, count = _pixelwise(model)
    assert count >= 1

    expected = re.escape(
        f"not converged in {count} of 49 pixels at max_depth=6, rtol=1e-06 "
        "and atol=1e-12"
    )

    with pytest.raises(ValueError, match=expected) as raised:
        model.render(SHAPE, renderer="adaptive")

    assert "'hybrid' renderer" in str(raised.value)
    assert "allow_unconverged=True" in str(raised.value)

    with pytest.raises(ValueError, match=expected):
        model.render_components(SHAPE, renderer="adaptive")


@pytest.mark.parametrize("max_depth", [6, 1])
def test_the_opt_out_returns_the_image_as_computed_with_one_warning(
    max_depth,
) -> None:
    model = SersicModel(**CUSP)
    expected, count = _pixelwise(model, max_depth=max_depth)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        image = model.render(
            SHAPE, renderer="adaptive", max_depth=max_depth, allow_unconverged=True
        )

    (warning,) = _runtime_warnings(caught)
    assert f"not converged in {count} of 49 pixels" in str(warning.message)
    np.testing.assert_array_equal(image, expected)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        components = model.render_components(
            SHAPE, renderer="adaptive", max_depth=max_depth, allow_unconverged=True
        )

    assert len(_runtime_warnings(caught)) == 1
    np.testing.assert_array_equal(components["sersic"], expected)


def test_a_converged_render_is_unchanged_bit_for_bit() -> None:
    model = SersicModel(**SMOOTH)
    expected, count = _pixelwise(model)
    assert count == 0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        image = model.render(SHAPE, renderer="adaptive")

    np.testing.assert_array_equal(image, expected)


def test_the_integrator_can_leave_the_warning_to_its_caller() -> None:
    cell = IntegrationCell(xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)

    def integrate(candidate: IntegrationCell) -> float:
        return candidate.area * (1.0 + 0.5 ** (candidate.level + 1))

    with pytest.warns(RuntimeWarning, match="max_depth=2"):
        warned = integrate_adaptively(cell, integrate, rtol=0.0, atol=0.0, max_depth=2)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = integrate_adaptively(
            cell, integrate, rtol=0.0, atol=0.0, max_depth=2, warn_unconverged=False
        )

    assert quiet == warned
    assert not quiet.converged


def test_the_opt_out_reaches_the_renderer_through_a_double_sersic() -> None:
    model = DoubleSersicModel(bulge=SersicModel(**CUSP), disk=SersicModel(**SMOOTH))

    with pytest.raises(ValueError, match="not converged in"):
        model.render(SHAPE, renderer="adaptive")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        image = model.render(SHAPE, renderer="adaptive", allow_unconverged=True)

    assert len(_runtime_warnings(caught)) == 1
    np.testing.assert_array_equal(
        image, _pixelwise(SersicModel(**CUSP))[0] + _pixelwise(SersicModel(**SMOOTH))[0]
    )


def test_the_opt_out_must_be_a_boolean() -> None:
    with pytest.raises(TypeError, match="allow_unconverged must be True or False"):
        SersicModel(**SMOOTH).render(SHAPE, renderer="adaptive", allow_unconverged="no")
