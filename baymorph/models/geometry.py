"""Declarative geometry contracts for registered morphology models."""

from __future__ import annotations

import math
from dataclasses import dataclass

# An ellipse rotated by half a turn is the same ellipse: the position angle of
# an elliptical structure is periodic with period pi.
ELLIPSE_POSITION_ANGLE_PERIOD = math.pi


@dataclass(frozen=True)
class EllipticalStructureGeometry:
    """Parameter names defining one elliptical structure within a model.

    Parameters
    ----------
    radius : str
        Detector-frame semi-major-axis scale parameter.
    axis_ratio : str
        Detector-frame axis-ratio parameter.
    position_angle : str
        Detector-frame position-angle parameter.

    Notes
    -----
    A structure is part of one morphological representation of one physical
    galaxy. It is not an independent astronomical object.
    """

    radius: str
    axis_ratio: str
    position_angle: str


@dataclass(frozen=True)
class ModelGeometry:
    """Geometry contract of one production galaxy-model parameterization.

    Parameters
    ----------
    centre_x, centre_y : str
        Detector-frame source-centre parameter names.
    elliptical_structures : tuple of EllipticalStructureGeometry
        Elliptical structures transformed between scientific and detector
        coordinate frames.

    Notes
    -----
    This contract describes geometric structures within one adopted
    morphological representation of one physical galaxy.

    It does not impose physical coupling requirements on the underlying
    intrinsic morphology family. Shared centres or other geometric relations
    remain properties of the production parameterization and probabilistic
    model.
    """

    centre_x: str
    centre_y: str
    elliptical_structures: tuple[
        EllipticalStructureGeometry,
        ...,
    ]

    def position_angle_periods(self) -> dict[str, float]:
        """Return the period, pi, of the position angle of every structure."""
        return {
            structure.position_angle: ELLIPSE_POSITION_ANGLE_PERIOD
            for structure in self.elliptical_structures
        }


def get_model_geometry(
    model_name: str,
) -> ModelGeometry:
    """Return the geometry contract stored by a registered model.

    Raises
    ------
    ValueError
        If the model is unknown or does not define a geometry contract.
    """
    from baymorph.models.registry import get_model

    definition = get_model(
        model_name
    )

    if definition.geometry is None:
        raise ValueError(
            f"No geometry contract is registered for model "
            f"'{model_name}'."
        )

    return definition.geometry


def parameter_periods(
    model_name: str,
) -> dict[str, float]:
    """Return the declared periods of the periodic parameters of a model.

    The position angle of every elliptical structure of the geometry contract
    has period pi. A model also declares periods in its definition
    (:attr:`~baymorph.models.definition.ModelDefinition.periods`): the
    morphology families without a geometry contract declare there the
    period of their position angles and of the phase of the spiral arms.
    A name declared in both has the same period in both.
    """
    from baymorph.models.registry import get_model

    definition = get_model(
        model_name
    )

    periods = (
        {}
        if definition.geometry is None
        else definition.geometry.position_angle_periods()
    )
    periods.update(definition.periods)

    return periods


def sky_parameter_names(
    model_name: str,
) -> tuple[str, ...]:
    """Return the sky-frame parameter contract of a registered model.

    Detector-frame centre coordinates are replaced by ``ra`` and ``dec``.
    Elliptical radii and position angles are replaced by their sky-frame
    counterparts. Non-geometric parameters preserve their registered names.
    """
    from baymorph.models.registry import get_model

    definition = get_model(
        model_name
    )
    geometry = get_model_geometry(
        model_name
    )

    radius_names = {
        structure.radius
        for structure in geometry.elliptical_structures
    }
    angle_names = {
        structure.position_angle
        for structure in geometry.elliptical_structures
    }

    names: list[str] = []

    for name in definition.parameter_names:
        if name == geometry.centre_x:
            names.append(
                "ra"
            )
            continue

        if name == geometry.centre_y:
            names.append(
                "dec"
            )
            continue

        if name in radius_names:
            if name == "re":
                names.append(
                    "re_arcsec"
                )
            else:
                names.append(
                    "re_arcsec_"
                    + name.removeprefix(
                        "re_"
                    )
                )
            continue

        if name in angle_names:
            if name == "theta":
                names.append(
                    "position_angle"
                )
            else:
                names.append(
                    "position_angle_"
                    + name.removeprefix(
                        "theta_"
                    )
                )
            continue

        names.append(
            name
        )

    return tuple(
        names
    )


def sky_parameter_periods(
    model_name: str,
) -> dict[str, float]:
    """Return the declared periods of the sky-frame parameters of a model.

    The sky frame renames parameters (:func:`sky_parameter_names`), not
    their periods: ``position_angle`` and ``position_angle_<suffix>`` have the
    period of the detector-frame angles ``theta`` and ``theta_<suffix>`` they
    replace, pi, since an ellipse rotated by half a turn is the same ellipse
    in either frame (:func:`parameter_periods`). A periodic parameter that
    keeps its name keeps its period.

    Raises
    ------
    ValueError
        If the model is unknown or does not define a geometry contract.
    """
    from baymorph.models.registry import get_model

    definition = get_model(
        model_name
    )
    periods = parameter_periods(
        model_name
    )

    return {
        sky_name: periods[name]
        for name, sky_name in zip(
            definition.parameter_names,
            sky_parameter_names(
                model_name
            ),
            strict=True,
        )
        if name in periods
    }
