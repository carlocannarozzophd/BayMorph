from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.axes import Axes

from baymorph.analysis.radial_profiles import RadialResidual
from baymorph.plotting import corner_plot
from baymorph.plotting.corner import recorded_ranges
from baymorph.results.inference import InferenceResult


@dataclass
class RealFitProducts:
    """Container for the products of a Bayesian galaxy fit.

    Parameters
    ----------
    posterior : InferenceResult or None
        Posterior result returned by the sampler.
    best_parameters : dict of str to float
        Best-fit parameter values.
    best_model_image : ndarray
        Rendered best-fit model image on the inference footprint.
    residual : ndarray
        Data-minus-model residual image on the inference footprint.
    norm_residual : ndarray
        Marginally standardized residual image on the inference footprint.
        For correlated likelihoods this is not a whitened residual.
    chi2 : float
        Gaussian quadratic fit statistic. For correlated Gaussian likelihoods
        this is the Mahalanobis quantity ``r.T @ C^-1 @ r``.
    ndof : int
        Number of degrees of freedom.
    reduced_chi2 : float
        Reduced chi-squared value.
    model_name : str, default="unknown"
        Name of the fitted model.
    noise : ndarray, optional
        Noise map used during fitting.
    likelihood_metadata : dict, optional
        Persisted statistical-model provenance for the fitted likelihood.
    radius : ndarray, optional
        Radial-bin centers used by radial-profile diagnostics.
    profile_data : ndarray, optional
        Observed radial profile.
    profile_model : ndarray, optional
        Model radial profile.
    profile_component : str, optional
        Component of the model whose ellipses the annuli of the profiles are,
        for a model with several components.
    profile_residual : RadialResidual, optional
        Data less the best model, measured on the same annuli, with its errors.
    """

    posterior: InferenceResult | None
    best_parameters: dict[str, float]
    best_model_image: np.ndarray
    residual: np.ndarray
    norm_residual: np.ndarray
    chi2: float
    ndof: int
    reduced_chi2: float

    model_name: str = "unknown"
    noise: np.ndarray | None = None

    likelihood_metadata: dict[str, Any] | None = None

    radius: np.ndarray | None = None
    profile_data: np.ndarray | None = None
    profile_model: np.ndarray | None = None
    profile_component: str | None = None
    profile_residual: RadialResidual | None = None

    @property
    def statistics(self) -> dict[str, float]:
        """dict of str to float : Scalar goodness-of-fit statistics."""
        return {
            "chi2": self.chi2,
            "reduced_chi2": self.reduced_chi2,
            "ndof": self.ndof,
        }

    def summary(self) -> dict[str, Any]:
        """Return a concise summary of the fitted model.

        Returns
        -------
        dict
            Model name, fit statistics, Bayesian evidence, and best-fitting
            parameter values.
        """
        logz = None
        logzerr = None

        if self.posterior is not None:
            logz = self.posterior.logz
            logzerr = self.posterior.logz_error

        return {
            "model": self.model_name,
            "statistics": self.statistics,
            "logz": logz,
            "logzerr": logzerr,
            "likelihood": (
                None
                if self.likelihood_metadata is None
                else dict(
                    self.likelihood_metadata
                )
            ),
            "best_parameters": dict(
                self.best_parameters
            ),
            "prior_boundary_diagnostics": (
                None
                if self.posterior is None
                else self.posterior.diagnostics.get(
                    "prior_boundary_diagnostics"
                )
            ),
        }

    def corner(
        self,
        parameter_labels: list[str] | None = None,
        **kwargs,
    ):
        """Plot the posterior corner diagram.

        Parameters
        ----------
        parameter_labels : list of str, optional
            Labels used for the corner-plot axes. If None, the plot derives
            them from the names of the sampled parameters, including those of
            the residual background.
        **kwargs
            Additional keyword arguments passed to
            :func:`baymorph.plotting.corner_plot`. Unless they are given,
            ``periods`` and ``bounds`` are those recorded in the diagnostics
            of the posterior result, so that the median and the one-sigma
            interval of a periodic parameter are taken on the branch of its
            posterior, and the densities end at the bounds of the priors.

        Returns
        -------
        tuple
            Figure, axes grid, and parameter array returned by
            :func:`baymorph.plotting.corner_plot`.
        """
        if self.posterior is None:
            raise ValueError(
                "Corner diagnostics require a posterior result."
            )

        posterior = self.posterior.posterior

        if parameter_labels is None:
            parameter_labels = posterior.parameter_names

        recorded = recorded_ranges(
            self.posterior.diagnostics,
            posterior.parameter_names,
        )

        return corner_plot(
            posterior.equal_weight_samples.T,
            parameter_labels=parameter_labels,
            **{**recorded, **kwargs},
        )

    def radial_profile(
        self,
        ax: Axes | None = None,
    ):
        """Plot radial-profile diagnostics.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Existing axis whose position is replaced by the diagnostic layout.

        Returns
        -------
        tuple
            Figure and radial-profile axes returned by
            :func:`baymorph.plotting.plot_radial_profile_diagnostics`.

        Raises
        ------
        ValueError
            If the radial profile has not been measured: the radii, the data
            profile and the model profile are filled by
            ``runner.radial_profile()`` or ``runner.diagnostics()``.
        """
        from baymorph.plotting import (
            plot_radial_profile_diagnostics,
        )

        missing = [
            name
            for name in (
                "radius",
                "profile_data",
                "profile_model",
            )
            if getattr(self, name) is None
        ]

        if missing:
            raise ValueError(
                f"The radial profile of model {self.model_name!r} has not been "
                f"measured ({', '.join(missing)} missing). Run "
                "runner.radial_profile() or runner.diagnostics() first."
            )

        return plot_radial_profile_diagnostics(
            self.radius,
            self.profile_data,
            self.profile_model,
            profile_residual=self.profile_residual,
            ellipse_component=self.profile_component,
            ax=ax,
        )
