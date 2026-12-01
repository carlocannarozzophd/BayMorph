"""Nautilus fitting backend for BayMorph."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from baymorph.fitting.execution import (
    SamplerExecution,
    sampler_pool,
)
from baymorph.fitting.problem import InferenceProblem
from baymorph.results import (
    EvidenceEstimate,
    InferenceResult,
    PosteriorSamples,
)


_NAUTILUS_WORKER_PROBLEM: InferenceProblem | None = None


def _evaluate_loglikelihood(
    problem: InferenceProblem,
    theta,
) -> float:
    """Evaluate one physical parameter vector against one problem."""
    return float(
        problem.log_likelihood(
            np.asarray(
                theta,
                dtype=float,
            )
        )
    )


def _initialize_nautilus_worker(
    problem: InferenceProblem,
) -> None:
    """Install one inference problem in a persistent worker process."""
    global _NAUTILUS_WORKER_PROBLEM

    _NAUTILUS_WORKER_PROBLEM = problem


def _worker_loglikelihood(theta) -> float:
    """Evaluate one physical parameter vector inside a Nautilus worker.

    Nautilus is handed this module-level function rather than a bound method
    so that ``Pool.map`` serializes a module reference instead of the whole
    inference problem once per task chunk. The problem itself travels once
    per worker, through the pool initializer.
    """
    if _NAUTILUS_WORKER_PROBLEM is None:
        raise RuntimeError(
            "The Nautilus worker inference problem was not initialized."
        )

    return _evaluate_loglikelihood(
        _NAUTILUS_WORKER_PROBLEM,
        theta,
    )


class NautilusIncompleteRunError(RuntimeError):
    """Report a Nautilus run that has not reached its requested target."""

    status = "INCOMPLETE"
    reason_code = "NAUTILUS_INCOMPLETE"

    def __init__(
        self,
        *,
        checkpoint_path: str | None,
    ) -> None:
        self.checkpoint_path = checkpoint_path

        if checkpoint_path is None:
            checkpoint_message = (
                "No native checkpoint path was configured; this run "
                "cannot be resumed safely."
            )
        else:
            checkpoint_message = (
                f"Native checkpoint path: {checkpoint_path!r}. Resume it "
                "only after external manifest validation."
            )

        super().__init__(
            "Nautilus run status is INCOMPLETE: Sampler.run() returned "
            "False before the requested convergence target was reached. "
            "No posterior or evidence result was created. "
            f"{checkpoint_message}"
        )


class NautilusFitter:
    """Fit a backend-neutral inference problem with Nautilus."""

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

    def prior_transform(
        self,
        cube,
    ) -> np.ndarray:
        """Transform one unit-cube point to physical parameters."""
        return np.asarray(
            self.problem.prior_transform(
                np.asarray(
                    cube,
                    dtype=float,
                )
            ),
            dtype=float,
        )

    def loglikelihood(
        self,
        theta,
    ) -> float:
        """Evaluate the backend-neutral inference problem."""
        return _evaluate_loglikelihood(
            self.problem,
            theta,
        )

    @staticmethod
    def validate_native_options(
        init_config: Mapping[str, Any],
        run_config: Mapping[str, Any],
        *,
        managed_execution: bool = True,
    ) -> None:
        """Refuse native options that BayMorph owns.

        The likelihood, the prior and their calling convention are always
        owned; the pool and the progress output are owned when BayMorph
        manages the execution, as every configured fit does. Called when a
        backend is built, before any output of a fit changes, and again by
        :meth:`run`.
        """
        reserved_init = {
            "prior",
            "likelihood",
            "n_dim",
            "pass_dict",
            "vectorized",
            "prior_args",
            "prior_kwargs",
            "likelihood_args",
            "likelihood_kwargs",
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
                "Nautilus constructor argument(s) owned by BayMorph "
                f"cannot be configured explicitly: {names}."
            )

        if managed_execution:
            if "pool" in init_config:
                raise ValueError(
                    "Nautilus constructor option 'pool' is owned by "
                    "fit.sampler.execution.processes."
                )

            if "verbose" in run_config:
                raise ValueError(
                    "Nautilus run option 'verbose' is owned by "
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
        """Run Nautilus using native constructor and run keyword arguments.

        Parameters
        ----------
        init_kwargs : mapping, optional
            Native keyword arguments forwarded to :class:`nautilus.Sampler`.
        run_kwargs : mapping, optional
            Native keyword arguments forwarded to ``Sampler.run``.
        execution : SamplerExecution, optional
            Resolved process count and progress display.
        seed : int, optional
            Seed of the run, ``0 <= seed < 2**32``, passed as
            ``Sampler(seed=seed)``. It owns the native ``init_kwargs`` option
            ``seed``, which may only repeat the same value. When given, the
            seed, `seed_source` and whether the run resumed a native
            checkpoint are recorded in the result provenance. ``None``
            forwards ``init_kwargs`` unchanged and records no seed.
        seed_source : {"configured", "drawn"}, default="configured"
            Whether `seed` was configured or drawn at run time.
        progress_label : str, optional
            Human-readable BayMorph label displayed around the fit.

        Returns
        -------
        InferenceResult
            Canonical backend-neutral BayMorph inference result.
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
                key="Nautilus seed",
            )
            seed_source = validate_seed_source(
                seed_source
            )
            native_seed = init_config.get(
                "seed"
            )

            if (
                native_seed is not None
                and native_seed != seed
            ):
                raise ValueError(
                    "Nautilus constructor option 'seed' is owned by "
                    "fit.sampler.seed and differs from the seed of this "
                    f"run: {native_seed!r} != {seed}."
                )

        checkpoint_filepath = init_config.get(
            "filepath"
        )
        resumed_from_checkpoint = bool(
            checkpoint_filepath is not None
            and init_config.get(
                "resume",
                True,
            )
            and Path(
                checkpoint_filepath
            ).exists()
        )

        run_config.setdefault(
            "discard_exploration",
            True,
        )

        try:
            from nautilus import Sampler
        except ImportError as exc:
            raise ImportError(
                "Nautilus support requires the nautilus-sampler package, a "
                "dependency of BayMorph, which could not be imported. Install "
                "it with `pip install nautilus-sampler`."
            ) from exc

        if progress_label is not None:
            print()
            print(
                "────────────────────────────────────────────────────"
            )
            print(
                f"Running Nautilus fit: {progress_label}"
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
                "verbose"
            ] = execution.progress

        if seed is not None:
            runtime_init_config[
                "seed"
            ] = seed

        with sampler_pool(
            processes,
            initializer=_initialize_nautilus_worker,
            initargs=(self.problem,),
        ) as pool:
            if pool is None:
                loglikelihood = self.loglikelihood
            else:
                runtime_init_config[
                    "pool"
                ] = pool
                loglikelihood = _worker_loglikelihood

            sampler = Sampler(
                self.prior_transform,
                loglikelihood,
                n_dim=self.ndim,
                pass_dict=False,
                vectorized=False,
                **runtime_init_config,
            )

            success = bool(
                sampler.run(
                    **runtime_run_config
                )
            )

        if not success:
            configured_checkpoint = init_config.get(
                "filepath"
            )

            raise NautilusIncompleteRunError(
                checkpoint_path=(
                    None
                    if configured_checkpoint is None
                    else str(
                        configured_checkpoint
                    )
                )
            )

        samples, log_weights, log_likelihood = sampler.posterior(
            return_as_dict=False,
            equal_weight=False,
        )

        samples = np.asarray(
            samples,
            dtype=float,
        )
        log_weights = np.asarray(
            log_weights,
            dtype=float,
        )
        log_likelihood = np.asarray(
            log_likelihood,
            dtype=float,
        )

        n_samples = (
            int(
                samples.shape[0]
            )
            if samples.ndim == 2
            else 0
        )

        if (
            samples.ndim != 2
            or n_samples == 0
            or samples.shape[1] != self.ndim
        ):
            raise RuntimeError(
                "Nautilus produced an invalid or empty posterior sample "
                "array."
            )

        if log_weights.shape != (
            n_samples,
        ):
            raise RuntimeError(
                "Nautilus produced posterior log weights with an invalid "
                "shape."
            )

        if log_likelihood.shape != (
            n_samples,
        ):
            raise RuntimeError(
                "Nautilus produced posterior log likelihoods with an "
                "invalid shape."
            )

        if not np.all(
            np.isfinite(
                samples
            )
        ):
            raise RuntimeError(
                "Nautilus produced non-finite posterior samples."
            )

        invalid_log_weights = (
            np.isnan(log_weights)
            | np.isposinf(log_weights)
        )

        if np.any(invalid_log_weights):
            raise RuntimeError(
                "Nautilus produced non-finite posterior log weights: NaN "
                "and positive infinity are invalid."
            )

        finite_log_weights = np.isfinite(log_weights)

        if not np.any(finite_log_weights):
            raise RuntimeError(
                "Nautilus produced non-finite posterior log weights: at "
                "least one finite log weight is required."
            )

        invalid_log_likelihood = (
            np.isnan(log_likelihood)
            | np.isposinf(log_likelihood)
        )

        if np.any(invalid_log_likelihood):
            raise RuntimeError(
                "Nautilus produced non-finite posterior log likelihoods: "
                "NaN and positive infinity are invalid."
            )

        if np.any(
            np.isneginf(log_likelihood)
            & finite_log_weights
        ):
            raise RuntimeError(
                "Nautilus assigned finite posterior log weight to a sample "
                "with negative-infinite log likelihood."
            )

        maximum_log_weight = float(
            np.max(log_weights[finite_log_weights])
        )
        weights = np.exp(
            log_weights - maximum_log_weight
        )

        logz = sampler.log_z

        if (
            logz is None
            or not np.isfinite(
                float(
                    logz
                )
            )
        ):
            raise RuntimeError(
                "Nautilus completed without producing a finite evidence "
                "estimate."
            )

        effective_sample_size = float(
            sampler.n_eff
        )

        if (
            not np.isfinite(
                effective_sample_size
            )
            or effective_sample_size <= 0.0
        ):
            raise RuntimeError(
                "Nautilus completed without producing a finite positive "
                "effective sample size."
            )

        diagnostics = {
            "backend": "nautilus",
            "success": success,
            "calls": int(
                sampler.n_like
            ),
            "ess": float(
                effective_sample_size
            ),
            "efficiency": float(
                sampler.eta
            ),
            "f_live": (
                None
                if sampler.f_live is None
                else float(
                    sampler.f_live
                )
            ),
            "discard_exploration": bool(
                sampler.discard_exploration
            ),
        }

        if progress_label is not None:
            print(
                "────────────────────────────────────────────────────"
            )
            print(
                f"Completed Nautilus fit: {progress_label}"
            )
            print(
                f"logZ={float(logz):.6g}"
            )
            print(
                f"ncall={int(sampler.n_like)}"
            )
            print(
                f"N_eff={float(sampler.n_eff):.6g}"
            )
            print(
                "────────────────────────────────────────────────────"
            )

        posterior = PosteriorSamples(
            samples=samples,
            weights=weights,
            parameter_names=self.parameter_names,
            log_likelihood=log_likelihood,
        )

        sampler_configuration = {
            "name": "nautilus",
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

        evidence_statistical_uncertainty = (
            1.0
            / np.sqrt(
                float(
                    effective_sample_size
                )
            )
        )

        evidence = EvidenceEstimate(
            logz=float(
                logz
            ),
            uncertainty=float(
                evidence_statistical_uncertainty
            ),
            method="nautilus",
            uncertainty_kind="statistical_ess_approximation",
            diagnostics={
                "discard_exploration": bool(
                    sampler.discard_exploration
                ),
            },
            provenance={
                "backend": "nautilus",
                "sampler": sampler_configuration,
            },
        )

        return InferenceResult(
            posterior=posterior,
            evidence=evidence,
            diagnostics=diagnostics,
            provenance={
                "backend": "nautilus",
                "sampler": sampler_configuration,
            },
        )
