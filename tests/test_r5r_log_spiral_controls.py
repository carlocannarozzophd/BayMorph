"""The disc with spiral arms passes the renderer controls to its disc."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from baymorph.models import LogSpiralDiskComponent

SHAPE = (7, 7)

DISC = LogSpiralDiskComponent(
    flux=1.0, re=5.0, q=0.8, theta=-0.4, amplitude=0.3, winding=2.0, phase=0.5,
    r_in=2.0, x0=3.2, y0=3.4,
)

# A disc of a tenth of a pixel: its exponential profile is not converged in
# the central pixel at the default max_depth of 6 of the adaptive Sérsic
# renderer, and converges at 12.
TINY = LogSpiralDiskComponent(
    flux=1.0, re=0.1, q=0.8, theta=0.3, amplitude=0.3, winding=2.0, phase=0.0,
    r_in=1.0, x0=3.0, y0=3.0,
)


def _parts(disc, *, disc_controls: dict, arm_controls: dict) -> np.ndarray:
    """Return the sum of the disc and the arms, each rendered by itself."""
    return disc.exponential.render(SHAPE, **disc_controls) + disc.modulation.render(
        SHAPE, **arm_controls
    )


@pytest.mark.parametrize(
    "renderer", ["hybrid", "fixed", "point", "hybrid_cusp", "adaptive"]
)
def test_the_defaults_render_as_before(renderer: str) -> None:
    # Without controls each part keeps the defaults of its own rules, as
    # the disc did when it received only the renderer and the origin.
    controls = {"renderer": renderer, "origin": (1.0, -2.0)}

    np.testing.assert_array_equal(
        DISC.render(SHAPE, **controls),
        _parts(DISC, disc_controls=controls, arm_controls=controls),
    )


def test_the_controls_reach_the_disc() -> None:
    controls = {"renderer": "fixed", "integration_order": 2}
    image = DISC.render(SHAPE, **controls)

    np.testing.assert_array_equal(
        image, _parts(DISC, disc_controls=controls, arm_controls=controls)
    )
    assert not np.array_equal(
        image,
        _parts(DISC, disc_controls={"renderer": "fixed"}, arm_controls=controls),
    )


def test_a_disc_of_a_tenth_of_a_pixel_renders_at_a_greater_depth() -> None:
    with pytest.raises(ValueError, match="not converged in 1 of 49 pixels"):
        TINY.render(SHAPE, renderer="adaptive")

    controls = {"renderer": "adaptive", "max_depth": 12}

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        image = TINY.render(SHAPE, **controls)

    np.testing.assert_array_equal(
        image, _parts(TINY, disc_controls=controls, arm_controls=controls)
    )
    assert image.sum() == pytest.approx(1.0, abs=1e-8)


def test_the_opt_out_reaches_the_disc() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        image = TINY.render(SHAPE, renderer="adaptive", allow_unconverged=True)

    (warning,) = [item for item in caught if item.category is RuntimeWarning]
    assert "not converged in 1 of 49 pixels" in str(warning.message)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = _parts(
            TINY,
            disc_controls={"renderer": "adaptive", "allow_unconverged": True},
            arm_controls={"renderer": "adaptive"},
        )

    np.testing.assert_array_equal(image, expected)


def test_the_opt_out_does_not_reach_the_arms() -> None:
    # At max_depth 6 the arms of the tiny disc do not converge either: the
    # generic rules refuse them whatever allow_unconverged says.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        with pytest.raises(ValueError, match="did not converge within 6 levels"):
            TINY.render(
                SHAPE, renderer="adaptive", max_depth=6, allow_unconverged=True
            )
