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

    def whitened_residuals(
        self,
        theta: FloatArray,
    ) -> tuple[FloatArray, float] | None:
        """Return the whitened residuals of a Gaussian likelihood, or None.

        With them the log-likelihood is ``-0.5 * w @ w + c``, and one
        evaluation gives a backend one number per datum instead of a single
        one, so that it may climb by least squares. The problem knows its
        likelihood, and the backend only asks.

        Parameters
        ----------
        theta : ndarray
            Physical parameters, shape ``(ndim,)``, in sampling order.

        Returns
        -------
        tuple of (ndarray, float) or None
            ``(w, c)``: the whitened residuals, one-dimensional, with the same
            length and order at every ``theta``, and the normalization of the
            likelihood, which may depend on ``theta``, such that
            ``log_likelihood(theta) == -0.5 * w @ w + c`` up to rounding. None
            when the problem does not give this form, the default. Whether it
            is None does not depend on ``theta``.
        """
        return None

    def signal_to_noise(self) -> FloatArray | None:
        """Return the ratio of the data to their noise, datum by datum, or None.

        The noise is the marginal scale of the likelihood for a source equal to
        the data, floored at zero, so that a first look at the data needs no
        model. A backend that climbs by least squares may weight its first
        steps with it. It does not enter the posterior.

        Returns
        -------
        ndarray or None
            ``|data| / scale``, one-dimensional, with the length and the order
            of the whitened residuals. None when the problem does not say it,
            the default.
        """
        return None

    def whitened_derivatives(
        self,
        theta: FloatArray,
        displaced: FloatArray,
    ) -> tuple[FloatArray, FloatArray] | None:
        """Return the first-order changes of the whitened residuals, or None.

        A problem that knows which part of its model each parameter moves gives
        the derivatives at a lower cost than one evaluation for each. None, the
        default, leaves the backend to finite differences of
        ``whitened_residuals``.

        Parameters
        ----------
        theta : ndarray
            Physical parameters at which the derivatives are taken, shape
            ``(ndim,)``, in sampling order.
        displaced : ndarray
            Nearby parameter vectors, one per row, shape ``(count, ndim)``.

        Returns
        -------
        tuple of (ndarray, ndarray) or None
            The first-order changes, from ``theta`` towards each displaced
            vector, of the residuals, one column per row of ``displaced``, and
            of the normalization, shape ``(count,)``. The caller divides them
            by its step. They are not the residuals at the displaced points.
        """
        return None

    def starting_points(
        self,
        rng: np.random.Generator,
        count: int,
    ) -> list[FloatArray] | None:
        """Return points of the unit cube read from the data, or None.

        The points tell a backend where to start its local searches. They may
        be read from the data because they do not enter the posterior: the
        prior, the likelihood and the parameters stay as they are.

        Parameters
        ----------
        rng : numpy.random.Generator
            Source of every random number of the points: the same state gives
            the same points.
        count : int
            Number of points asked for. The list may be shorter.

        Returns
        -------
        list of ndarray or None
            Points strictly inside the unit cube, each of shape ``(ndim,)``,
            the most promising first. None when the problem reads nothing from
            its data, the default: the backend then starts from the prior.
        """
        return None

    def alternatives(
        self,
        cube: FloatArray,
        rng: np.random.Generator,
    ) -> list[FloatArray]:
        """Return points from which a search may leave a false maximum.

        A maximum where two components of a model hold each other's place is
        stable against every small step. The problem knows its components, so it
        proposes the points beyond the barrier, and the backend climbs from
        them. They do not enter the posterior.

        Parameters
        ----------
        cube : ndarray
            Unit-cube coordinates of the maximum to challenge, shape
            ``(ndim,)``.
        rng : numpy.random.Generator
            Source of every random number of the points: the same state gives
            the same points.

        Returns
        -------
        list of ndarray
            Points strictly inside the unit cube, each of shape ``(ndim,)``.
            Empty when the problem has none to propose, the default.
        """
        return []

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
