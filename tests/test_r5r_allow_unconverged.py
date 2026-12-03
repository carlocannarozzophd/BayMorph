"""Every model accepts the opt-out of the adaptive Sérsic renderer."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from baymorph.models import (
    BrokenExponentialComponent,
    BulgeDiskModel,
    CompositeModel,
    CoreSersicComponent,
    DoubleSersicModel,
    ExponentialComponent,
    FerrersBarComponent,
    GaussianRingComponent,
    GeneralizedSersicComponent,
    LogSpiralDiskComponent,
    PointSourceModel,
    SersicModel,
    SersicPointSourceModel,
)

SHAPE = (7, 7)
CENTRE = {"x0": 3.2, "y0": 3.4}

# The cusp of the adaptive Sérsic renderer: one pixel of 49 is not converged
# at the default max_depth of 6.
CUSP = {"flux": 1.0, "re": 2.0, "n": 6.0, "q": 0.8, "theta": 0.3, **CENTRE}
SMOOTH = {**CUSP, "re": 3.0, "n": 2.0}


def _disk() -> ExponentialComponent:
    return ExponentialComponent(flux=1.0, re=5.0, q=0.7, theta=-0.4, **CENTRE)


def _family(name: str, bulge: dict):
    """Return the intrinsic model of a family, as its factory composes it."""
    sersic = SersicModel(**bulge)

    if name == "single_sersic":
        return sersic

    if name == "double_sersic":
        disk = SersicModel(flux=1.0, re=5.0, n=1.0, q=0.7, theta=-0.4, **CENTRE)
        return DoubleSersicModel(bulge=sersic, disk=disk)

    if name == "sersic_point_source":
        # The point source has no intrinsic image, so the morphology has no
        # render(); its Sérsic component is what renders.
        point_source = PointSourceModel(flux=0.5, **CENTRE)
        return SersicPointSourceModel(sersic=sersic, point_source=point_source).sersic

    if name == "bulge_disk":
        return BulgeDiskModel(bulge=sersic, disk=_disk())

    if name == "boxy_sersic":
        return GeneralizedSersicComponent(
            flux=1.0, re=3.0, n=2.0, q=0.7, c0=0.3, theta=0.3, **CENTRE
        )

    if name == "core_sersic":
        return CoreSersicComponent(
            flux=1.0, re=3.0, n=4.0, rb=0.8, gamma=0.0, alpha=1.0, q=0.8, theta=0.3,
            **CENTRE,
        )

    others = {
        "bulge_broken_disk": {
            "disk": BrokenExponentialComponent(
                flux=1.0, h_in=5.0, h_out=3.0, rb=4.0, wb=1.0, q=0.7, theta=-0.4,
                **CENTRE,
            )
        },
        "bulge_disk_bar": {
            "disk": _disk(),
            "bar": FerrersBarComponent(
                flux=0.5, a=4.0, alpha=2.5, c0=0.0, q=0.5, theta=0.6, **CENTRE
            ),
        },
        "bulge_disk_ring": {
            "disk": _disk(),
            "ring": GaussianRingComponent(
                flux=0.5, r=3.0, sigma=1.0, q=0.8, theta=0.2, **CENTRE
            ),
        },
        "bulge_disk_spiral": {
            "disk": LogSpiralDiskComponent(
                flux=1.0, re=5.0, q=0.8, theta=-0.4, amplitude=0.3, winding=2.0,
                phase=0.5, r_in=2.0, **CENTRE,
            )
        },
    }[name]

    return CompositeModel({"bulge": sersic, **others})


FAMILIES = (
    "single_sersic",
    "double_sersic",
    "sersic_point_source",
    "bulge_disk",
    "boxy_sersic",
    "core_sersic",
    "bulge_broken_disk",
    "bulge_disk_bar",
    "bulge_disk_ring",
    "bulge_disk_spiral",
)

# The families whose central component is a Sérsic profile.
SERSIC_CENTRED = tuple(
    name for name in FAMILIES if name not in {"boxy_sersic", "core_sersic"}
)


@pytest.mark.parametrize("allow", [False, True])
@pytest.mark.parametrize("renderer", ["hybrid", "adaptive"])
@pytest.mark.parametrize("name", FAMILIES)
def test_every_family_takes_the_opt_out_and_renders_the_same(
    name: str, renderer: str, allow: bool
) -> None:
    model = _family(name, SMOOTH)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        image = model.render(SHAPE, renderer=renderer, allow_unconverged=allow)

    np.testing.assert_array_equal(image, model.render(SHAPE, renderer=renderer))


@pytest.mark.parametrize("name", SERSIC_CENTRED)
def test_the_seven_pixel_cusp_raises_unless_the_opt_out_is_given(name: str) -> None:
    model = _family(name, CUSP)

    with pytest.raises(ValueError, match="not converged in 1 of 49 pixels"):
        model.render(SHAPE, renderer="adaptive")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        image = model.render(SHAPE, renderer="adaptive", allow_unconverged=True)

    (warning,) = [item for item in caught if item.category is RuntimeWarning]
    assert "not converged in 1 of 49 pixels" in str(warning.message)

    if isinstance(model, CompositeModel):
        # The image as computed: the Sérsic bulge with the opt-out, and the
        # other components as they render by themselves.
        expected = np.zeros(SHAPE)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)

            for component in model.components.values():
                expected += component.render(
                    SHAPE, renderer="adaptive", allow_unconverged=True
                )

        np.testing.assert_array_equal(image, expected)


@pytest.mark.parametrize("name", FAMILIES)
def test_a_non_boolean_opt_out_is_refused(name: str) -> None:
    with pytest.raises(TypeError, match="allow_unconverged must be True or False"):
        _family(name, SMOOTH).render(SHAPE, allow_unconverged="no")


@pytest.mark.parametrize("name", ["boxy_sersic", "core_sersic"])
def test_a_profile_component_keeps_its_own_refusal(name: str) -> None:
    model = _family(name, SMOOTH)

    for allow in (False, True, np.True_):
        with pytest.raises(ValueError, match="did not converge within 1 levels"):
            model.render(
                SHAPE, renderer="adaptive", max_depth=1, rtol=1e-14,
                allow_unconverged=allow,
            )
