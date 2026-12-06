"""Backend-neutral Bayesian inference problem."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PrecisionQuantities:
    """Quantities whose credible-interval ends a backend's precision rule judges.

    Parameters
    ----------
    names : tuple of str
        Distinct names of the quantities, one per column of ``values``.
    values : ndarray
        The quantities of every draw, shape ``(count, len(names))``, finite.
    periodic : mapping, optional
        ``{column: (period, lower)}`` for the periodic quantities, whose ends
        are taken on the branch of their posterior.

    Raises
    ------
    ValueError
        If the names are not one distinct string per column, a value is not
        finite, or a periodic column is not the index of a column with a
        finite positive period and a finite lower end.
    """

    names: tuple[str, ...]
    values: FloatArray
    periodic: Mapping[int, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        names = tuple(self.names)
        values = np.array(self.values, dtype=float)

        if values.ndim != 2 or values.shape[1] < 1:
            raise ValueError(
                "The values of precision quantities must have shape (count, m), "
                "with m at least 1."
            )

        if (
            len(names) != values.shape[1]
            or not all(isinstance(name, str) for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(
                "Precision quantities need one distinct string name per column."
            )

        if not np.all(np.isfinite(values)):
            raise ValueError("The values of precision quantities must be finite.")

        periodic: dict[int, tuple[float, float]] = {}

        for column, (period, lower) in dict(self.periodic).items():
            if (
                isinstance(column, bool)
                or not isinstance(column, (int, np.integer))
                or not 0 <= int(column) < len(names)
                or not (np.isfinite(period) and float(period) > 0.0)
                or not np.isfinite(lower)
            ):
                raise ValueError(
                    "A periodic precision quantity needs the index of a column, "
                    "a finite positive period and a finite lower end; got "
                    f"{column!r}: ({period!r}, {lower!r})."
                )

            periodic[int(column)] = (float(period), float(lower))

        values.setflags(write=False)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "periodic", periodic)


class InferenceProblem(ABC):
    """Abstract Bayesian inference problem.

    Samplers interact only with this interface.
    """

    @property
    @abstractmethod
    def ndim(self) -> int:
        """Number of sampled parameters."""

    @property
    @abstractmethod
    def parameter_names(self) -> list[str]:
        """Parameter names in sampling order."""

    @abstractmethod
    def prior_transform(
        self,
        cube: FloatArray,
    ) -> FloatArray:
        """Map unit-cube coordinates to physical parameters."""

    @abstractmethod
    def log_likelihood(
        self,
        theta: FloatArray,
    ) -> float:
        """Evaluate the log-likelihood."""

    @property
    def cyclic_coordinates(self) -> tuple[int, ...]:
        """Sampled coordinates whose unit-cube coordinate is cyclic.

        The prior of such a coordinate is uniform over exactly one period of a
        likelihood periodic in it, so a backend may shift the coordinate
        cyclically without changing the posterior. None by default.
        """
        return ()

    def extension_domain(
        self,
        samples: FloatArray,
        weights: FloatArray,
    ) -> Mapping[str, Any] | None:
        """Return where weighted draws lie against the domain of a backend rule.

        The fast backend draws flagged first draws again only inside the
        domain that the problem declares. The domain depends on what the
        parameters mean, so the problem declares it, and the backend only asks.

        Parameters
        ----------
        samples : ndarray
            Draws, shape ``(count, ndim)``, in sampling order.
        weights : ndarray
            Their normalized weights, shape ``(count,)``.

        Returns
        -------
        mapping or None
            A record that holds at least ``inside``, a bool, or None when the
            problem declares no domain, the default: the fast backend then
            never draws flagged first draws again.
        """
        return None

    def precision_quantities(
        self,
        samples: FloatArray,
    ) -> PrecisionQuantities | None:
        """Return the quantities whose interval ends the precision rule judges.

        The precision rule of the fast backend bounds the Monte Carlo error of
        the ends of the credible intervals of these quantities. Which
        quantities describe a fit depends on what the parameters mean, so the
        problem declares them, and the backend only asks: a position angle
        that a nearly round shape leaves free, for example, is better judged
        through the two components of the ellipticity.

        Parameters
        ----------
        samples : ndarray
            Draws, shape ``(count, ndim)``, in sampling order.

        Returns
        -------
        PrecisionQuantities or None
            The quantities of every draw, or None, the default: the rule then
            judges every parameter, a cyclic one on the branch of its
            posterior.
        """
        return None
