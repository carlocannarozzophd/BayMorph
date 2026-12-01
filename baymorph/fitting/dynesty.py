"""Dynesty fitting backend for BayMorph."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import dynesty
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


class DynestyIncompleteRunError(RuntimeError):
    """Report a Dynesty run that has not reached its requested target."""

    status = "INCOMPLETE"
    reason_code = "DYNESTY_INCOMPLETE"

    def __init__(
        self,
        *,
        mode: str,
        reason: str,
    ) -> None:
        self.mode = mode
        self.reason = reason

        super().__init__(
            f"Dynesty {mode} run status is INCOMPLETE: {reason}. "
            "No posterior or evidence result was created."
        )


def _static_stop_reason(
    sampler,
    run_config,
) -> str | None:
    """Return why a static run stopped short of its target, or None.

    The target of a static run is the remaining-evidence criterion
    ``delta ln Z < dlogz``. It is evaluated at the last dead point, as Dynesty
    evaluates it, so a stop forced by ``maxiter``, ``maxcall`` or
    ``logl_max`` is detected whichever of them ended the run. A run stopped on
    a likelihood plateau is complete: its live points close the integral.
    """
    live_logl = np.asarray(
        sampler.live_logl,
        dtype=float,
    )

    if np.ptp(
        live_logl
    ) == 0.0:
        return None

    dead_points = int(
        sampler.it
    ) - 1

    if dead_points < 1:
        return (
            "the run stopped before its first iteration, before the "
            "remaining-evidence criterion was reached"
        )

    dlogz = run_config.get(
        "dlogz"
    )

    if dlogz is None:
        dlogz = (
            1.0e-3
            * (
                sampler.nlive
                - 1.0
            )
            + 0.01
            if run_config.get(
                "add_live",
                True,
            )
            else 0.01
        )

    remaining = float(
        np.logaddexp(
            0.0,
            np.max(
                live_logl
            )
            + float(
                sampler.saved_run["logvol"][
                    dead_points - 1
                ]
            )
            - float(
                sampler.saved_run["logz"][
                    dead_points - 1
                ]
            ),
        )
    )

    # Dynesty stops at the first iteration below dlogz; the relative slack
    # absorbs the rounding of the evidence that Dynesty recomputes at the end.
    if remaining < float(
        dlogz
    ) * (
        1.0
        + 1.0e-6
    ):
        return None

    return (
        f"the run stopped after {dead_points} iterations with a remaining "
        f"evidence delta ln Z = {remaining:.6g}, not below the requested "
        f"dlogz = {float(dlogz):.6g} (stopped by maxiter, maxcall or "
        "logl_max)"
    )


def _dynamic_stop_reason(
    sampler,
    run_config,
) -> str | None:
    """Return which limit ended a dynamic run before its stopping rule.

    A dynamic run is complete when its stopping rule ends it. It stops short
    when it exhausts ``maxbatch``, ``maxcall`` or ``maxiter`` first: Dynesty
    then ends the run without evaluating the rule on the last batch.
    """
    reached = []

    # Dynesty counts batches, calls and iterations (``it`` is one ahead).
    for key, attribute, offset in (
        (
            "maxbatch",
            "batch",
            0,
        ),
        (
            "maxcall",
            "ncall",
            0,
        ),
        (
            "maxiter",
            "it",
            -1,
        ),
    ):
        limit = run_config.get(
            key
        )

        if limit is None:
            continue

        used = int(
            getattr(
                sampler,
                attribute,
            )
        ) + offset

        if used >= int(
            limit
        ):
            reached.append(
                f"{key} = {int(limit)}"
            )

    if not reached:
        return None

    return (
        "the run reached "
        + ", ".join(
            reached
        )
        + " before its stopping rule was met"
    )


class DynestyFitter:
    """Fit a backend-neutral inference problem with Dynesty.

    Parameters
    ----------
    problem : InferenceProblem
        Complete backend-neutral inference problem.

    Notes
    -----
    BayMorph owns the prior transform, likelihood, and scientific problem
    definition through ``InferenceProblem``. Dynesty-specific constructor
    and runtime options are supplied to :meth:`run`.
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
        """Number of fitted parameters."""
        return self.problem.ndim

    @property
    def parameter_names(self) -> list[str]:
        """Parameter names in sampling order."""
        return self.problem.parameter_names

    @property
    def image_shape(self) -> tuple[int, ...]:
        """Shape expected by a single-image inference problem."""
        image_shape = getattr(
            self.problem,
            "image_shape",
            None,
        )

        if image_shape is None:
            raise AttributeError(
                "This inference problem does not define one image shape."
            )

        return image_shape

    def prior_transform(
        self,
        u,
    ) -> np.ndarray:
        """Transform a unit-cube sample to physical parameters.

        Parameters
        ----------
        u : array-like
            Unit-cube sample with one value per fitted parameter.

        Returns
        -------
        ndarray
            Physical parameter vector in ``ParameterSet`` order.

        Raises
        ------
        ValueError
            If the sample does not contain one value per parameter or contains
            values outside the unit interval.
        """
        unit_values = np.asarray(
            u,
            dtype=float,
        )

        if unit_values.shape != (self.ndim,):
            raise ValueError(
                "Unit-cube sample must contain one value per parameter."
            )

        if not np.all(np.isfinite(unit_values)):
            raise ValueError(
                "Unit-cube sample values must be finite."
            )

        if np.any(
            (unit_values < 0.0)
            | (unit_values > 1.0)
        ):
            raise ValueError(
                "Unit-cube sample values must lie between zero and one."
            )

        transformed = np.asarray(
            self.problem.prior_transform(
                unit_values
            ),
            dtype=float,
        )

        if transformed.shape != (self.ndim,):
            raise ValueError(
                "ParameterSet.transform() must return one value per "
                "parameter."
            )

        if not np.all(np.isfinite(transformed)):
            raise ValueError(
                "Transformed parameter values must be finite."
            )

        return transformed

    def render_model(
        self,
        theta,
    ) -> np.ndarray:
        """Render a model when supported by the inference problem."""
        render_model = getattr(
            self.problem,
            "render_model",
            None,
        )

        if not callable(render_model):
            raise AttributeError(
                "This inference problem does not expose one model image."
            )

        return np.asarray(
            render_model(theta),
            dtype=float,
        )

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

        The likelihood, the prior transform and the dimensionality are always
        owned; the pool, its queue and the progress output are owned when
        BayMorph manages the execution, as every configured fit does. Called
        when a backend is built, before any output of a fit changes, and
        again by :meth:`run`.
        """
        reserved_init = {
            "loglikelihood",
            "prior_transform",
            "ndim",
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
                "Dynesty constructor argument(s) owned by BayMorph "
                f"cannot be configured explicitly: {names}."
            )

        if managed_execution:
            execution_init_collisions = sorted(
                {
                    "pool",
                    "queue_size",
                }
                & set(init_config)
            )

            if execution_init_collisions:
                names = ", ".join(
                    execution_init_collisions
                )
                raise ValueError(
                    "Dynesty execution argument(s) owned by BayMorph "
                    f"cannot be configured explicitly: {names}."
                )

            if "print_progress" in run_config:
                raise ValueError(
                    "Dynesty run option 'print_progress' is owned by "
                    "fit.sampler.execution.progress."
                )

    def run(
        self,
        *,
        mode: str = "static",
        init_kwargs=None,
        run_kwargs=None,
        execution: SamplerExecution | None = None,
        seed: int | None = None,
        seed_source: str = "configured",
        progress_label: str | None = None,
    ) -> InferenceResult:
        """Run Dynesty using native constructor and run keyword arguments.

        Parameters
        ----------
        mode : {"static", "dynamic"}, default="static"
            Dynesty nested-sampling mode. ``"static"`` uses
            :class:`dynesty.NestedSampler`; ``"dynamic"`` uses
            :class:`dynesty.DynamicNestedSampler`.
        init_kwargs : mapping, optional
            Native keyword arguments forwarded unchanged to the selected
            Dynesty sampler constructor.
        run_kwargs : mapping, optional
            Native keyword arguments forwarded unchanged to
            ``sampler.run_nested``.
        execution : SamplerExecution, optional
            Resolved process count and progress display.
        seed : int, optional
            Seed of the run, ``0 <= seed < 2**32``, passed to both modes as
            ``rstate=numpy.random.default_rng(seed)``. It owns the native
            ``init_kwargs`` option ``rstate``, which is then refused. When
            given, the seed, `seed_source` and
            ``resumed_from_checkpoint=False`` are recorded in the result
            provenance: this adapter always starts a new Dynesty sampler.
            ``None`` forwards ``init_kwargs`` unchanged and records no seed.
        seed_source : {"configured", "drawn"}, default="configured"
            Whether `seed` was configured or drawn at run time.
        progress_label : str, optional
            Human-readable BayMorph label displayed around the fit.

        Returns
        -------
        InferenceResult
            Canonical backend-neutral BayMorph inference result.

        Raises
        ------
        DynestyIncompleteRunError
            If the run stopped before its convergence target: in static mode
            when the remaining evidence ``delta ln Z`` at the stop is not
            below ``dlogz`` (a stop forced by ``maxiter``, ``maxcall`` or
            ``logl_max``), in dynamic mode when ``maxbatch``, ``maxcall`` or
            ``maxiter`` ended the run before its stopping rule. No result is
            returned, as for an incomplete Nautilus run.

        Notes
        -----
        BayMorph owns the likelihood, prior transform, and problem
        dimensionality. These constructor arguments therefore cannot be
        supplied through ``init_kwargs``.
        """
        mode = str(
            mode
        ).strip().lower()

        if mode not in {
            "static",
            "dynamic",
        }:
            raise ValueError(
                "Dynesty mode must be 'static' or 'dynamic'."
            )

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
                key="Dynesty seed",
            )
            seed_source = validate_seed_source(
                seed_source
            )

            if "rstate" in init_config:
                raise ValueError(
                    "Dynesty constructor option 'rstate' is owned by "
                    "fit.sampler.seed."
                )

        if progress_label is not None:
            print()
            print(
                "────────────────────────────────────────────────────"
            )
            print(
                f"Running Dynesty {mode} fit: {progress_label}"
            )
            print(
                f"ndim={self.ndim}"
            )
            print(
                "────────────────────────────────────────────────────"
            )

        sampler_class = (
            dynesty.NestedSampler
            if mode == "static"
            else dynesty.DynamicNestedSampler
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
                "print_progress"
            ] = execution.progress

        if seed is not None:
            runtime_init_config[
                "rstate"
            ] = np.random.default_rng(
                seed
            )

        with sampler_pool(
            processes
        ) as pool:
            if pool is not None:
                runtime_init_config[
                    "pool"
                ] = pool
                runtime_init_config[
                    "queue_size"
                ] = processes

            sampler = sampler_class(
                self.loglikelihood,
                self.prior_transform,
                self.ndim,
                **runtime_init_config,
            )

            sampler.run_nested(
                **runtime_run_config
            )

            stop_reason = (
                _static_stop_reason
                if mode == "static"
                else _dynamic_stop_reason
            )(
                sampler,
                run_config,
            )

            if stop_reason is not None:
                raise DynestyIncompleteRunError(
                    mode=mode,
                    reason=stop_reason,
                )

            results = sampler.results

        if progress_label is not None:
            total_calls = (
                int(
                    np.sum(
                        results.ncall
                    )
                )
                if hasattr(
                    results,
                    "ncall",
                )
                else "unknown"
            )

            print(
                "────────────────────────────────────────────────────"
            )
            print(
                f"Completed Dynesty {mode} fit: {progress_label}"
            )
            print(
                f"logZ={float(results.logz[-1]):.6g}"
            )
            print(
                f"logZerr={float(results.logzerr[-1]):.6g}"
            )
            print(
                f"ncall={total_calls}"
            )
            print(
                "────────────────────────────────────────────────────"
            )

        final_logz = float(
            results.logz[-1]
        )

        posterior_weights = np.exp(
            np.asarray(
                results.logwt,
                dtype=float,
            )
            - final_logz
        )

        posterior = PosteriorSamples(
            samples=np.asarray(
                results.samples,
                dtype=float,
            ),
            weights=posterior_weights,
            parameter_names=self.parameter_names,
            log_likelihood=np.asarray(
                results.logl,
                dtype=float,
            ),
        )

        total_calls = (
            int(
                np.sum(
                    results.ncall
                )
            )
            if hasattr(
                results,
                "ncall",
            )
            else None
        )

        sampler_configuration = {
            "name": "dynesty",
            "mode": mode,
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
                    "resumed_from_checkpoint": False,
                }
            )

        evidence = EvidenceEstimate(
            logz=final_logz,
            uncertainty=float(
                results.logzerr[-1]
            ),
            method="dynesty",
            uncertainty_kind="nested_sampling_internal",
            diagnostics={
                "mode": mode,
            },
            provenance={
                "backend": "dynesty",
                "sampler": sampler_configuration,
            },
        )

        return InferenceResult(
            posterior=posterior,
            evidence=evidence,
            diagnostics={
                "backend": "dynesty",
                "mode": mode,
                "calls": total_calls,
            },
            provenance={
                "backend": "dynesty",
                "sampler": sampler_configuration,
            },
        )
