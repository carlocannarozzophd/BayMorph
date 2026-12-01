"""Registration of built-in BayMorph model definitions."""

from __future__ import annotations

import math

from baymorph.models.definition import ModelDefinition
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
    },
    "core_sersic": {
        "factory_name": "CoreSersicModelFactory",
        "geometry": None,
        "periods": {"theta": ELLIPSE_POSITION_ANGLE_PERIOD},
    },
    "bulge_broken_disk": {
        "factory_name": "BulgeBrokenDiskModelFactory",
        "geometry": None,
        "periods": {
            "theta_bulge": ELLIPSE_POSITION_ANGLE_PERIOD,
            "theta_disk": ELLIPSE_POSITION_ANGLE_PERIOD,
        },
    },
    "bulge_disk_bar": {
        "factory_name": "BulgeDiskBarModelFactory",
        "geometry": None,
        "periods": {
            "theta_bulge": ELLIPSE_POSITION_ANGLE_PERIOD,
            "theta_disk": ELLIPSE_POSITION_ANGLE_PERIOD,
            "theta_bar": ELLIPSE_POSITION_ANGLE_PERIOD,
        },
    },
    "bulge_disk_ring": {
        "factory_name": "BulgeDiskRingModelFactory",
        "geometry": None,
        "periods": {
            "theta_bulge": ELLIPSE_POSITION_ANGLE_PERIOD,
            "theta_disk": ELLIPSE_POSITION_ANGLE_PERIOD,
            "theta_ring": ELLIPSE_POSITION_ANGLE_PERIOD,
        },
    },
    "bulge_disk_spiral": {
        "factory_name": "BulgeDiskSpiralModelFactory",
        "geometry": None,
        "periods": {
            "theta_bulge": ELLIPSE_POSITION_ANGLE_PERIOD,
            "theta_disk": ELLIPSE_POSITION_ANGLE_PERIOD,
            "phase_spiral": SPIRAL_PHASE_PERIOD,
        },
    },
}


def register_builtin_models() -> None:
    """Register the built-in BayMorph model definitions.

    Each registered definition is the canonical source of truth for the
    model parameter contract, display labels, production factory, supported
    geometry transformation, and the periods of its periodic parameters.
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
            )
        )


register_builtin_models()
