"""Registration of built-in BayMorph model definitions."""

from __future__ import annotations

import math

from baymorph.models.definition import ComponentRoles, ModelDefinition
from baymorph.models.geometry import (
    ELLIPSE_POSITION_ANGLE_PERIOD,
    EllipticalStructureGeometry,
    ModelGeometry,
)
from baymorph.models.labels import parameter_labels, parameter_names
from baymorph.models.log_spiral import ARMS
from baymorph.models.registry import register_model

SPIRAL_PHASE_PERIOD = 2.0 * math.pi / ARMS
"""Period of the phase of the spiral arms, which enters the modulation as
``ARMS`` times the azimuth less the phase: pi for two arms."""

EXPONENTIAL_HALF_LIGHT = 1.6783469900166612
"""Half-light radius of an exponential disc in units of its scale length."""

FERRERS_HALF_LIGHT = 0.40
"""Half-light radius of a Ferrers bar in units of its length, for the sharpness
``alpha = 3``: ``sqrt(1 - 2 ** (-1 / (alpha + 1)))``, which goes from 0.45 to
0.33 for ``alpha`` from 2 to 5."""


def _sersic(name: str, suffix: str = "", **roles) -> ComponentRoles:
    """Declare a component with the parameters of a Sérsic profile.

    ``suffix`` ends the names of the parameters; ``roles`` overrides them.
    """
    return ComponentRoles(
        **{
            "name": name,
            "amplitude": f"flux{suffix}",
            "lengths": (f"re{suffix}",),
            "axis_ratio": f"q{suffix}",
            "position_angle": f"theta{suffix}",
            "index": f"n{suffix}",
            **roles,
        }
    )


_BULGE = _sersic("bulge", "_bulge")
_DISK = _sersic("disk", "_disk", index=None)


_BUILTIN_MODELS = {
    "single_sersic": {
        "factory_name": "SingleSersicModelFactory",
        "geometry": ModelGeometry(
            centre_x="x0",
            centre_y="y0",
            elliptical_structures=(
                EllipticalStructureGeometry(
                    radius="re",
                    axis_ratio="q",
                    position_angle="theta",
                ),
            ),
        ),
        "components": (_sersic("sersic"),),
    },
    "double_sersic": {
        "factory_name": "DoubleSersicModelFactory",
        "geometry": ModelGeometry(
            centre_x="x0",
            centre_y="y0",
            elliptical_structures=(
                EllipticalStructureGeometry(
                    radius="re_bulge",
                    axis_ratio="q_bulge",
                    position_angle="theta_bulge",
                ),
                EllipticalStructureGeometry(
                    radius="re_disk",
                    axis_ratio="q_disk",
                    position_angle="theta_disk",
                ),
            ),
        ),
        "components": (_BULGE, _sersic("disk", "_disk")),
    },
    "sersic_point_source": {
        "factory_name": "SersicPointSourceModelFactory",
        "geometry": ModelGeometry(
            centre_x="x0",
            centre_y="y0",
            elliptical_structures=(
                EllipticalStructureGeometry(
                    radius="re",
                    axis_ratio="q",
                    position_angle="theta",
                ),
            ),
        ),
        "components": (
            _sersic("sersic", amplitude="flux_sersic"),
            ComponentRoles("point_source", "flux_point_source"),
        ),
    },
    "bulge_disk": {
        "factory_name": "BulgeDiskModelFactory",
        "geometry": ModelGeometry(
            centre_x="x0",
            centre_y="y0",
            elliptical_structures=(
                EllipticalStructureGeometry(
                    radius="re_bulge",
                    axis_ratio="q_bulge",
                    position_angle="theta_bulge",
                ),
                EllipticalStructureGeometry(
                    radius="re_disk",
                    axis_ratio="q_disk",
                    position_angle="theta_disk",
                ),
            ),
        ),
        "components": (_BULGE, _DISK),
    },
    # The families of AD-048 have no geometry contract yet: the joint path
    # rejects them before writing any output, because their further lengths
    # and shape parameters would otherwise pass to every observation
    # untransformed. They declare the periods of their angles instead: every
    # component is unchanged by a half turn about its centre, so each
    # position angle has period pi, as an ellipse has; the winding of the
    # spiral arms has none.
    "boxy_sersic": {
        "factory_name": "BoxySersicModelFactory",
        "geometry": None,
        "periods": {"theta": ELLIPSE_POSITION_ANGLE_PERIOD},
        "components": (_sersic("boxy_sersic", others=("c0",)),),
    },
    "core_sersic": {
        "factory_name": "CoreSersicModelFactory",
        "geometry": None,
        "periods": {"theta": ELLIPSE_POSITION_ANGLE_PERIOD},
        "components": (
            _sersic("core_sersic", others=("rb", "gamma", "alpha")),
        ),
    },
    "bulge_broken_disk": {
        "factory_name": "BulgeBrokenDiskModelFactory",
        "geometry": None,
        "periods": {
            "theta_bulge": ELLIPSE_POSITION_ANGLE_PERIOD,
            "theta_disk": ELLIPSE_POSITION_ANGLE_PERIOD,
        },
        "components": (
            _BULGE,
            ComponentRoles(
                name="disk",
                amplitude="flux_disk",
                lengths=("h_in_disk", "h_out_disk", "rb_disk"),
                half_light=EXPONENTIAL_HALF_LIGHT,
                axis_ratio="q_disk",
                position_angle="theta_disk",
                others=("wb_disk",),
            ),
        ),
    },
    "bulge_disk_bar": {
        "factory_name": "BulgeDiskBarModelFactory",
        "geometry": None,
        "periods": {
            "theta_bulge": ELLIPSE_POSITION_ANGLE_PERIOD,
            "theta_disk": ELLIPSE_POSITION_ANGLE_PERIOD,
            "theta_bar": ELLIPSE_POSITION_ANGLE_PERIOD,
        },
        "components": (
            _BULGE,
            _DISK,
            ComponentRoles(
                name="bar",
                amplitude="flux_bar",
                lengths=("a_bar",),
                half_light=FERRERS_HALF_LIGHT,
                axis_ratio="q_bar",
                position_angle="theta_bar",
                others=("alpha_bar", "c0_bar"),
            ),
        ),
    },
    "bulge_disk_ring": {
        "factory_name": "BulgeDiskRingModelFactory",
        "geometry": None,
        "periods": {
            "theta_bulge": ELLIPSE_POSITION_ANGLE_PERIOD,
            "theta_disk": ELLIPSE_POSITION_ANGLE_PERIOD,
            "theta_ring": ELLIPSE_POSITION_ANGLE_PERIOD,
        },
        "components": (
            _BULGE,
            _DISK,
            ComponentRoles(
                name="ring",
                amplitude="flux_ring",
                lengths=("r_ring",),
                axis_ratio="q_ring",
                position_angle="theta_ring",
                others=("sigma_ring",),
            ),
        ),
    },
    "bulge_disk_spiral": {
        "factory_name": "BulgeDiskSpiralModelFactory",
        "geometry": None,
        "periods": {
            "theta_bulge": ELLIPSE_POSITION_ANGLE_PERIOD,
            "theta_disk": ELLIPSE_POSITION_ANGLE_PERIOD,
            "phase_spiral": SPIRAL_PHASE_PERIOD,
        },
        "components": (
            _BULGE,
            _sersic(
                "disk",
                "_disk",
                index=None,
                others=(
                    "amplitude_spiral",
                    "winding_spiral",
                    "phase_spiral",
                    "r_in_spiral",
                ),
            ),
        ),
    },
}


def register_builtin_models() -> None:
    """Register the built-in BayMorph model definitions.

    Each registered definition is the canonical source of truth for the
    model parameter contract, display labels, production factory, supported
    geometry transformation, the periods of its periodic parameters, and the
    roles of the parameters in its components.
    """
    for model_name, specification in _BUILTIN_MODELS.items():
        register_model(
            ModelDefinition(
                name=model_name,
                parameter_names=parameter_names(
                    model_name
                ),
                parameter_labels=parameter_labels(
                    model_name
                ),
                factory_name=specification[
                    "factory_name"
                ],
                factory=None,
                geometry=specification[
                    "geometry"
                ],
                periods=specification.get(
                    "periods", {}
                ),
                components=specification[
                    "components"
                ],
            )
        )


register_builtin_models()
