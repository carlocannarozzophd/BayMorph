"""Joint likelihood for conditionally independent astronomical observations."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from baymorph.likelihood.base import ImageLikelihood


class MultiObservationLikelihood:
    """Combine one configured image likelihood per observation.

    Notes
    -----
    This factorization assumes observations are conditionally independent
    given the complete forward model and their observation-specific noise
    models. Shared inferential parameters do not violate this assumption.
    """

    def __init__(
        self,
        likelihoods: Mapping[str, ImageLikelihood],
    ) -> None:
        if not likelihoods:
            raise ValueError(
                "MultiObservationLikelihood requires at least one observation."
            )

        normalized = {}

        for observation, likelihood in likelihoods.items():
            if (
                not isinstance(observation, str)
                or not observation
            ):
                raise TypeError(
                    "Observation names must be non-empty strings."
                )

            if not isinstance(
                likelihood,
                ImageLikelihood,
            ):
                raise TypeError(
                    "All values must be ImageLikelihood instances."
                )

            normalized[
                observation
            ] = likelihood

        self._likelihoods = normalized

    @property
    def observations(self) -> tuple[str, ...]:
        """Return observations in deterministic evaluation order."""
        return tuple(
            self._likelihoods
        )

    @property
    def image_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return the model-image shape required by each observation."""
        return {
            observation: likelihood.image_shape
            for observation, likelihood in self._likelihoods.items()
        }

    @property
    def requires_source(self) -> bool:
        """Whether some observation needs the source part (AD-047)."""
        return any(
            likelihood.requires_source
            for likelihood in self._likelihoods.values()
        )

    @property
    def has_whitened_residuals(self) -> bool:
        """Whether every observation has whitened residuals."""
        return all(
            likelihood.has_whitened_residuals
            for likelihood in self._likelihoods.values()
        )

    def __call__(
        self,
        model_images: Mapping[str, np.ndarray],
        source_images: Mapping[str, np.ndarray] | None = None,
    ) -> float:
        """Evaluate and sum all observation-specific likelihood factors.

        ``source_images`` holds the source part of each model, without its
        residual background; observations whose likelihood depends on it
        (AD-047) require it.
        """
        self._check_observations(model_images, source_images)

        total = 0.0

        for observation, likelihood in self._likelihoods.items():
            value = float(
                likelihood(
                    model_images[
                        observation
                    ],
                    source=(
                        None
                        if source_images is None
                        else source_images[observation]
                    ),
                )
            )

            if not np.isfinite(
                value
            ):
                return -np.inf

            total += value

        return float(
            total
        )

    def whitened_residuals(
        self,
        model_images: Mapping[str, np.ndarray],
        source_images: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, float] | None:
        """Return the whitened residuals of every observation, or None.

        See :meth:`ImageLikelihood.whitened_residuals`. The residuals of the
        observations follow one another in the order of ``observations``, and
        their normalizations are added. None when the likelihood of at least
        one observation has no whitened residuals.
        """
        self._check_observations(model_images, source_images)

        residuals = []
        normalization = 0.0

        for observation, likelihood in self._likelihoods.items():
            part = likelihood.whitened_residuals(
                model_images[observation],
                source=(
                    None
                    if source_images is None
                    else source_images[observation]
                ),
            )

            if part is None:
                return None

            residuals.append(part[0])
            normalization += part[1]

        return np.concatenate(residuals), normalization

    def signal_to_noise(self) -> np.ndarray | None:
        """Return the ratio of the data to their noise, or None.

        See :meth:`ImageLikelihood.signal_to_noise`. The observations follow
        one another in the order of ``observations``. None when the likelihood
        of at least one observation does not say it.
        """
        parts = [
            likelihood.signal_to_noise()
            for likelihood in self._likelihoods.values()
        ]

        if any(part is None for part in parts):
            return None

        return np.concatenate(parts)

    def _check_observations(
        self,
        model_images: Mapping[str, np.ndarray],
        source_images: Mapping[str, np.ndarray] | None,
    ) -> None:
        """Refuse images that do not match the configured observations."""
        supplied = set(
            model_images
        )
        expected = set(
            self._likelihoods
        )

        if supplied != expected:
            raise ValueError(
                "Model images must define exactly the configured "
                "observations."
            )

        if source_images is not None and set(source_images) != expected:
            raise ValueError(
                "Source images must define exactly the configured "
                "observations."
            )
