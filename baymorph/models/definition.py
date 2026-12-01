from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from baymorph.models.geometry import ModelGeometry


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

    Raises
    ------
    ValueError
        If a declared period names no parameter of the model, is not finite
        and positive, or differs from the period of the geometry contract.
    """

    name: str
    parameter_names: list[str]
    parameter_labels: list[str]
    factory_name: str
    factory: Callable[..., Any] | None = None
    geometry: ModelGeometry | None = None
    periods: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the declared periods."""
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
