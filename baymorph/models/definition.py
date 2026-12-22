from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from baymorph.models.geometry import ModelGeometry


@dataclass(frozen=True)
class ComponentRoles:
    """What the parameters of one component of a model are.

    The image of a model is a sum of components, each proportional to its own
    flux. The search for the maximum of the posterior reads its starting points
    from the image with this declaration, and exchanges the places of two
    components with it. It enters neither the priors nor the likelihood.

    Parameters
    ----------
    name : str
        Name of the image of the component in ``render_components()``.
    amplitude : str
        Parameter to which the image of the component is proportional: its
        total flux.
    lengths : tuple of str, optional
        Parameters that set the size of the component, in pixels: when all of
        them grow by a factor, so does the image. A length that does not set
        the size, such as the width of a break, belongs to ``others``.
    half_light : float, default=1.0
        Half-light radius along the major axis in units of the first of
        ``lengths``: 1 for an effective radius.
    axis_ratio, position_angle : str, optional
        Axis ratio and position angle of the ellipses of the component.
    index : str, optional
        Sérsic index of the component.
    others : tuple of str, optional
        The parameters left, which move the image of this component only.
    centre : tuple of str, default=("x0", "y0")
        Parameters of the centre, along x and along y. Components that name
        the same parameters share their centre.

    Raises
    ------
    ValueError
        If a parameter has two roles, or if ``half_light`` is not finite and
        positive.
    """

    name: str
    amplitude: str
    lengths: tuple[str, ...] = ()
    half_light: float = 1.0
    axis_ratio: str | None = None
    position_angle: str | None = None
    index: str | None = None
    others: tuple[str, ...] = ()
    centre: tuple[str, str] = ("x0", "y0")

    def __post_init__(self) -> None:
        """Validate the roles."""
        object.__setattr__(self, "lengths", tuple(self.lengths))
        object.__setattr__(self, "others", tuple(self.others))
        object.__setattr__(self, "centre", tuple(self.centre))

        names = (*self.parameters, *self.centre)

        if len(self.centre) != 2 or len(set(names)) != len(names):
            raise ValueError(
                f"Component {self.name!r} must give one role to each of its "
                f"parameters and two to its centre: {', '.join(names)}."
            )

        if not (math.isfinite(self.half_light) and self.half_light > 0.0):
            raise ValueError(
                f"Component {self.name!r} declares the half-light radius "
                f"{self.half_light!r}, which must be finite and positive."
            )

    @property
    def parameters(self) -> tuple[str, ...]:
        """Return the parameters that move this component only."""
        single = (self.axis_ratio, self.position_angle, self.index)

        return (
            self.amplitude,
            *self.lengths,
            *(name for name in single if name is not None),
            *self.others,
        )


@dataclass(frozen=True)
class ModelDefinition:
    """Definition of a morphological model registered in BayMorph.

    Parameters
    ----------
    name : str
        Unique model identifier.
    parameter_names : list of str
        Ordered names of the model parameters.
    parameter_labels : list of str
        Human-readable labels corresponding to ``parameter_names``.
    factory_name : str
        Name of the factory class responsible for constructing the model.
    factory : callable, optional
        Factory callable used to instantiate the model. This may be ``None``
        when the model definition is registered before the corresponding
        factory is available.
    geometry : ModelGeometry, optional
        Declarative geometry contract of the current production
        parameterization. A registered model need not define one if no
        supported sky-to-detector transformation exists.
    periods : mapping of str to float, optional
        Periods of parameters on which the model image depends periodically,
        beyond the position angles that ``geometry`` already declares: the
        image at ``value + period`` is the image at ``value``. Empty by
        default. Every name must be a parameter of the model and every
        period finite and positive; a position angle of the geometry
        contract declared here must keep its period, pi.
    components : tuple of ComponentRoles, optional
        Components of the model and the roles of their parameters. Empty by
        default: the search for the maximum of the posterior then starts from
        the prior alone. A declaration must give a role to every parameter of
        the model.

    Raises
    ------
    ValueError
        If a declared period names no parameter of the model, is not finite
        and positive, or differs from the period of the geometry contract; if
        the declared components do not account for every parameter of the
        model exactly once, a shared centre aside, or repeat a name.
    """

    name: str
    parameter_names: list[str]
    parameter_labels: list[str]
    factory_name: str
    factory: Callable[..., Any] | None = None
    geometry: ModelGeometry | None = None
    periods: Mapping[str, float] = field(default_factory=dict)
    components: tuple[ComponentRoles, ...] = ()

    def __post_init__(self) -> None:
        """Validate the declared periods and components."""
        object.__setattr__(self, "components", tuple(self.components))
        self._validate_components()

        periods: dict[str, float] = {}

        for name, period in dict(self.periods).items():
            if name not in self.parameter_names:
                raise ValueError(
                    f"Model {self.name!r} declares a period for {name!r}, "
                    "which is not one of its parameters: "
                    f"{', '.join(self.parameter_names)}."
                )

            value = math.nan if isinstance(period, bool) else float(period)

            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Model {self.name!r} declares the period {period!r} for "
                    f"{name!r}; a period must be finite and positive."
                )

            periods[name] = value

        if self.geometry is not None:
            for name, period in self.geometry.position_angle_periods().items():
                if periods.get(name, period) != period:
                    raise ValueError(
                        f"Model {self.name!r} declares the period "
                        f"{periods[name]!r} for {name!r}, whose geometry "
                        f"contract gives it the period {period!r}."
                    )

        object.__setattr__(self, "periods", periods)

    def _validate_components(self) -> None:
        """Refuse components that do not account for the parameters."""
        if not self.components:
            return

        labels = [component.name for component in self.components]
        centres = {name for one in self.components for name in one.centre}
        names = [
            *(name for one in self.components for name in one.parameters),
            *centres,
        ]

        if len(set(labels)) != len(labels):
            raise ValueError(
                f"Model {self.name!r} declares two components with one name: "
                f"{', '.join(labels)}."
            )

        if sorted(names) != sorted(self.parameter_names):
            raise ValueError(
                f"The components of model {self.name!r} must give one role to "
                "every parameter of the model. Declared: "
                f"{', '.join(sorted(names))}. Parameters: "
                f"{', '.join(sorted(self.parameter_names))}."
            )
