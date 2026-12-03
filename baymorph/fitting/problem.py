"""Backend-neutral Bayesian inference problem."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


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
        domain where doing so is validated. The domain depends on what the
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
