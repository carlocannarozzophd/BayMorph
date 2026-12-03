"""pocoMC fitting backend for BayMorph."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import (
    beta as beta_distribution,
    loguniform,
    norm,
    uniform,
)

from baymorph.fitting.execution import (
    SamplerExecution,
    sampler_pool,
)
from baymorph.fitting.parameters import ParameterSet
from baymorph.fitting.priors import (
    BetaPrior,
    LogUniformPrior,
    NormalPrior,
    UniformPrior,
)
from baymorph.fitting.problem import InferenceProblem
from baymorph.results import (
    EvidenceEstimate,
    InferenceResult,
    PosteriorSamples,
)


class PocoMCFitter:
    """Fit a backend-neutral inference problem with pocoMC.

    Parameters
    ----------
    problem : InferenceProblem
        Complete backend-neutral inference problem.

    Notes
    -----
    BayMorph owns the prior, likelihood, and scientific problem definition
    through ``InferenceProblem``. pocoMC-specific constructor and runtime
    options are supplied to :meth:`run`.
    """

    def __init__(
        self,
        *,
        problem: InferenceProblem,
    ) -> None:
        if not isinstance(
            problem,
            InferenceProblem,
        ):
            raise TypeError(
                "problem must be an InferenceProblem instance."
            )

        self.problem = problem


    @property
    def ndim(self) -> int:
        """Return the number of sampled parameters."""
        return self.problem.ndim

    @property
    def parameter_names(self) -> list[str]:
        """Return parameter names in sampling order."""
        return self.problem.parameter_names

    def loglikelihood(
        self,
        theta,
    ) -> float:
        """Evaluate the backend-neutral inference problem."""
        return float(
            self.problem.log_likelihood(theta)
        )

    @staticmethod
    def validate_native_options(
        init_config: Mapping[str, Any],
        run_config: Mapping[str, Any],
        *,
        managed_execution: bool = True,
    ) -> None:
        """Refuse native options that BayMorph owns.

        The prior, the likelihood and the dimensionality are always owned;
        the pool and the progress output are owned when BayMorph manages the
        execution, as every configured fit does. Called when a backend is
        built, before any output of a fit changes, and again by :meth:`run`.
        """
        reserved_init = {
            "prior",
            "likelihood",
            "n_dim",
        }

        collisions = sorted(
            reserved_init
            & set(init_config)
        )

        if collisions:
            names = ", ".join(
                collisions
            )
            raise ValueError(
                "pocoMC constructor argument(s) owned by BayMorph "
                f"cannot be configured explicitly: {names}."
            )

        if managed_execution:
            if "pool" in init_config:
                raise ValueError(
                    "pocoMC constructor option 'pool' is owned by "
                    "fit.sampler.execution.processes."
                )

            if "progress" in run_config:
                raise ValueError(
                    "pocoMC run option 'progress' is owned by "
                    "fit.sampler.execution.progress."
                )

    def run(
        self,
        *,
        init_kwargs=None,
        run_kwargs=None,
        execution: SamplerExecution | None = None,
        seed: int | None = None,
        seed_source: str = "configured",
        progress_label: str | None = None,
    ) -> InferenceResult:
        """Run pocoMC using native constructor and run keyword arguments.

        Parameters
        ----------
        init_kwargs : mapping, optional
            Native keyword arguments forwarded unchanged to
            :class:`pocomc.Sampler`.
        run_kwargs : mapping, optional
            Native keyword arguments forwarded unchanged to
            ``pocomc.Sampler.run``.
        execution : SamplerExecution, optional
            Resolved process count and progress display.
        seed : int, optional
            Seed of the run, ``0 <= seed < 2**32``, passed as
            ``Sampler(random_state=seed)``; pocoMC then seeds the global
            NumPy and PyTorch generators. It owns the native ``init_kwargs``
            option ``random_state``, which may only repeat the same value.
            When given, the seed, `seed_source` and whether the run resumed
            a native state file are recorded in the result provenance.
            ``None`` forwards ``init_kwargs`` unchanged and records no seed.
        seed_source : {"configured", "drawn"}, default="configured"
            Whether `seed` was configured or drawn at run time.
        progress_label : str, optional
            Human-readable BayMorph label displayed around the fit.

        Returns
        -------
        InferenceResult
            Canonical backend-neutral BayMorph inference result.

        Notes
        -----
        BayMorph owns the prior, likelihood, and problem dimensionality.
        These constructor arguments therefore cannot be supplied through
        ``init_kwargs``.
        """
        init_config = dict(
            {}
            if init_kwargs is None
            else init_kwargs
        )
        run_config = dict(
            {}
            if run_kwargs is None
            else run_kwargs
        )

        self.validate_native_options(
            init_config,
            run_config,
            managed_execution=execution is not None,
        )

        if seed is not None:
            from baymorph.fitting.backends import (
                validate_sampler_seed,
                validate_seed_source,
            )

            seed = validate_sampler_seed(
                seed,
                key="pocoMC seed",
            )
            seed_source = validate_seed_source(
                seed_source
            )
            native_seed = init_config.get(
                "random_state"
            )

            if (
                native_seed is not None
                and native_seed != seed
            ):
                raise ValueError(
                    "pocoMC constructor option 'random_state' is owned by "
                    "fit.sampler.seed and differs from the seed of this "
                    f"run: {native_seed!r} != {seed}."
                )

        resume_state_path = run_config.get(
            "resume_state_path"
        )
        resumed_from_checkpoint = bool(
            resume_state_path is not None
            and Path(
                resume_state_path
            ).exists()
        )

        try:
            import pocomc as pc
        except ImportError as exc:
            raise ImportError(
                "pocoMC support requires the pocomc package, a dependency of "
                "BayMorph, which could not be imported. Install it with "
                "`pip install pocomc`."
            ) from exc

        parameter_set = _parameter_set_from_problem(
            self.problem
        )

        prior = _build_pocomc_prior(
            pc,
            parameter_set,
        )

        if progress_label is not None:
            print()
            print(
                "────────────────────────────────────────────────────"
            )
            print(
                f"Running pocoMC fit: {progress_label}"
            )
            print(
                f"ndim={self.ndim}"
            )
            print(
                "────────────────────────────────────────────────────"
            )

        runtime_init_config = dict(
            init_config
        )
        runtime_run_config = dict(
            run_config
        )

        processes = (
            1
            if execution is None
            else execution.processes
        )

        if execution is not None:
            runtime_run_config[
                "progress"
            ] = execution.progress

        if seed is not None:
            runtime_init_config[
                "random_state"
            ] = seed

        with sampler_pool(
            processes
        ) as pool:
            if pool is not None:
                runtime_init_config[
                    "pool"
                ] = pool

            sampler = pc.Sampler(
                prior=prior,
                likelihood=self.loglikelihood,
                n_dim=self.ndim,
                **runtime_init_config,
            )

            sampler.run(
                **runtime_run_config
            )

        # Every weighted particle is kept, as for Nautilus and Dynesty. By
        # default pocoMC drops the particles of smallest weight, and its
        # weights are a function of the likelihood alone: the posterior would
        # be cut at a likelihood contour.
        samples, weights, logl, logp = (
            sampler.posterior(
                trim_importance_weights=False
            )
        )

        logz, logzerr = sampler.evidence()

        samples = np.asarray(
            samples,
            dtype=float,
        )
        weights = np.asarray(
            weights,
            dtype=float,
        )
        logl = np.asarray(
            logl,
            dtype=float,
        )
        logp = np.asarray(
            logp,
            dtype=float,
        )

        normalization = float(
            np.sum(weights)
        )

        if (
            not np.isfinite(normalization)
            or normalization <= 0.0
        ):
            raise ValueError(
                "pocoMC returned posterior weights with an invalid "
                "normalization."
            )

        weights = (
            weights
            / normalization
        )

        logz_value = float(
            logz
        )

        logz_error_value = (
            None
            if logzerr is None
            else float(
                logzerr
            )
        )

        native_results = dict(
            sampler.results
        )

        diagnostics = {
            "backend": "pocomc",
            "calls": _last_finite(
                native_results.get(
                    "calls"
                )
            ),
            "efficiency": _last_finite(
                native_results.get(
                    "efficiency"
                )
            ),
            "ess": _last_finite(
                native_results.get(
                    "ess"
                )
            ),
            "accept": _last_finite(
                native_results.get(
                    "accept"
                )
            ),
            "beta": _last_finite(
                native_results.get(
                    "beta"
                )
            ),
        }

        if progress_label is not None:
            print(
                "────────────────────────────────────────────────────"
            )
            print(
                f"Completed pocoMC fit: {progress_label}"
            )
            print(
                f"logZ={logz_value:.6g}"
            )
            print(
                "logZerr="
                + (
                    "unavailable"
                    if logz_error_value is None
                    else f"{logz_error_value:.6g}"
                )
            )

            if diagnostics["calls"] is not None:
                print(
                    "ncall="
                    f"{int(diagnostics['calls'])}"
                )

            print(
                "────────────────────────────────────────────────────"
            )

        posterior = PosteriorSamples(
            samples=samples,
            weights=weights,
            parameter_names=self.parameter_names,
            log_likelihood=logl,
            log_prior=logp,
        )

        sampler_configuration = {
            "name": "pocomc",
            "init": init_config,
            "run": run_config,
        }

        if execution is not None:
            sampler_configuration[
                "execution"
            ] = execution.as_dict()

        if seed is not None:
            sampler_configuration.update(
                {
                    "seed": seed,
                    "seed_source": seed_source,
                    "resumed_from_checkpoint": resumed_from_checkpoint,
                }
            )

        evidence = EvidenceEstimate(
            logz=logz_value,
            uncertainty=logz_error_value,
            method="pocomc",
            uncertainty_kind=(
                "importance_sampling_internal"
                if logz_error_value is not None
                else None
            ),
            provenance={
                "backend": "pocomc",
                "sampler": sampler_configuration,
            },
        )

        return InferenceResult(
            posterior=posterior,
            evidence=evidence,
            diagnostics=diagnostics,
            provenance={
                "backend": "pocomc",
                "sampler": sampler_configuration,
            },
        )

def _parameter_set_from_problem(
    problem: InferenceProblem,
) -> ParameterSet:
    """Return the sampled ParameterSet owned by an inference problem."""
    parameters = getattr(
        problem,
        "parameters",
        None,
    )

    if isinstance(
        parameters,
        ParameterSet,
    ):
        return parameters

    parameter_layout = getattr(
        problem,
        "parameter_layout",
        None,
    )

    parameter_set = getattr(
        parameter_layout,
        "parameter_set",
        None,
    )

    if isinstance(
        parameter_set,
        ParameterSet,
    ):
        return parameter_set

    raise TypeError(
        "pocoMC currently requires an InferenceProblem backed by a "
        "BayMorph ParameterSet."
    )


def _build_pocomc_prior(
    pc,
    parameters: ParameterSet,
):
    """Translate BayMorph independent priors into a pocoMC Prior."""
    distributions = []

    for parameter in parameters.parameters:
        prior = parameter.prior

        if isinstance(
            prior,
            UniformPrior,
        ):
            distributions.append(
                uniform(
                    loc=prior.lower,
                    scale=(
                        prior.upper
                        - prior.lower
                    ),
                )
            )
            continue

        if isinstance(
            prior,
            LogUniformPrior,
        ):
            # The density 1 / (x log(upper / lower)) on [lower, upper], whose
            # quantile function is the transform of the prior.
            distributions.append(
                loguniform(
                    a=prior.lower,
                    b=prior.upper,
                )
            )
            continue

        if isinstance(
            prior,
            BetaPrior,
        ):
            distributions.append(
                beta_distribution(
                    a=prior.alpha,
                    b=prior.beta,
                    loc=prior.lower,
                    scale=(
                        prior.upper
                        - prior.lower
                    ),
                )
            )
            continue

        if isinstance(
            prior,
            NormalPrior,
        ):
            distributions.append(
                norm(
                    loc=prior.mean,
                    scale=prior.sigma,
                )
            )
            continue

        raise TypeError(
            "pocoMC currently supports BayMorph UniformPrior, "
            "LogUniformPrior, BetaPrior, and NormalPrior sampled parameters. "
            f"Parameter '{parameter.name}' uses "
            f"'{type(prior).__name__}'."
        )

    return pc.Prior(
        distributions
    )


def _last_finite(
    value,
) -> float | None:
    """Return the final finite scalar from an array-like result field."""
    if value is None:
        return None

    array = np.asarray(
        value,
        dtype=float,
    ).reshape(-1)

    if array.size == 0:
        return None

    finite = array[
        np.isfinite(array)
    ]

    if finite.size == 0:
        return None

    return float(
        finite[-1]
    )
