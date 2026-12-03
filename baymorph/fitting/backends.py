"""Built-in backend-neutral inference adapters for BayMorph."""

from __future__ import annotations

import secrets
from collections.abc import Mapping
from numbers import Integral
from typing import Any

from baymorph.fitting.backend import (
    BackendRegistry,
    InferenceBackend,
    backend_registry,
)
from baymorph.fitting.dynesty import DynestyFitter
from baymorph.fitting.execution import resolve_sampler_execution
from baymorph.fitting.fast import FastBackend
from baymorph.fitting.nautilus import NautilusFitter
from baymorph.fitting.pocomc import PocoMCFitter
from baymorph.fitting.problem import InferenceProblem
from baymorph.results import InferenceResult


SAMPLER_SEED_BOUND = 2**32
"""Exclusive upper bound of a sampler seed: ``0 <= seed < 2**32``."""

SAMPLER_ENVELOPE_OPTIONS = ("name", "seed", "execution", "init", "run")
"""Entries of the configuration of a nested sampler that BayMorph owns.

A backend may own more, such as Dynesty's ``mode``
(:func:`sampler_envelope_options`); the native options of the sampler go
under ``init`` and ``run``."""

_NATIVE_SEED_OPTIONS = {
    "nautilus": "seed",
    "pocomc": "random_state",
}
"""Native ``init`` seed option still accepted when ``seed`` is absent."""

_OWNED_RANDOM_STATE_OPTIONS = {
    "dynesty": "rstate",
}
"""Native ``init`` random-state option owned by the ``seed`` option."""

_SAMPLER_DISPLAY_NAMES = {
    "dynesty": "Dynesty",
    "nautilus": "Nautilus",
    "pocomc": "pocoMC",
}


def draw_sampler_seed() -> int:
    """Draw one sampler seed from operating-system entropy.

    Returns
    -------
    int
        Seed with ``0 <= seed < 2**32``, used when the sampler configuration
        fixes none.
    """
    return secrets.randbits(
        32
    )


def validate_sampler_seed(
    value: Any,
    *,
    key: str = "fit.sampler.seed",
) -> int:
    """Return one validated sampler seed.

    Parameters
    ----------
    value : int
        Candidate seed.
    key : str, default="fit.sampler.seed"
        Configuration key named in error messages.

    Returns
    -------
    int
        The seed as a Python integer.

    Raises
    ------
    TypeError
        If `value` is a bool or not an integer.
    ValueError
        If `value` lies outside ``0 <= seed < 2**32``.
    """
    if (
        isinstance(
            value,
            bool,
        )
        or not isinstance(
            value,
            Integral,
        )
    ):
        raise TypeError(
            f"{key} must be an integer with 0 <= seed < 2**32; got "
            f"{value!r} of type {type(value).__name__}."
        )

    seed = int(
        value
    )

    if not 0 <= seed < SAMPLER_SEED_BOUND:
        raise ValueError(
            f"{key} must satisfy 0 <= seed < 2**32; got {seed}."
        )

    return seed


def validate_seed_source(
    value: Any,
) -> str:
    """Return one validated seed source, ``"configured"`` or ``"drawn"``."""
    if value not in {
        "configured",
        "drawn",
    }:
        raise ValueError(
            "Sampler seed source must be 'configured' or 'drawn'; got "
            f"{value!r}."
        )

    return str(
        value
    )


def resolve_configured_sampler_seed(
    name: str,
    sampler_config: Mapping[str, Any],
) -> int | None:
    """Return the seed fixed by one sampler configuration, if any.

    The backend-neutral option is ``fit.sampler.seed``. When it is absent,
    the native Nautilus ``init.seed`` and pocoMC ``init.random_state`` are
    accepted as the configured seed. Dynesty's ``init.rstate`` is refused,
    because the Dynesty random state is owned by ``fit.sampler.seed``. A
    seed declared as ``None`` counts as absent.

    Parameters
    ----------
    name : str
        Sampler name, ``"nautilus"``, ``"dynesty"`` or ``"pocomc"``.
    sampler_config : mapping
        Sampler-configuration envelope, as under ``fit.sampler``.

    Returns
    -------
    int or None
        The validated configured seed, or ``None`` when the configuration
        fixes none and a seed must be drawn at run time.

    Raises
    ------
    TypeError
        If ``init`` is not a mapping or a seed is not an integer.
    ValueError
        If a seed is out of range, if both the backend-neutral and the
        native seed are given, or if Dynesty ``init.rstate`` is given.
    """
    normalized = str(
        name
    ).strip().lower()
    display_name = _SAMPLER_DISPLAY_NAMES.get(
        normalized,
        normalized,
    )
    init_config = sampler_config.get(
        "init",
        {},
    )

    if not isinstance(
        init_config,
        Mapping,
    ):
        raise TypeError(
            "fit.sampler.init must be a mapping."
        )

    owned_option = _OWNED_RANDOM_STATE_OPTIONS.get(
        normalized
    )

    if (
        owned_option is not None
        and owned_option in init_config
    ):
        raise ValueError(
            f"{display_name} option fit.sampler.init.{owned_option} is not "
            f"accepted: the {display_name} random state is owned by "
            "fit.sampler.seed. Set an integer fit.sampler.seed instead."
        )

    seed = sampler_config.get(
        "seed"
    )

    native_option = _NATIVE_SEED_OPTIONS.get(
        normalized
    )
    native_seed = (
        None
        if native_option is None
        else init_config.get(
            native_option
        )
    )

    if (
        seed is not None
        and native_seed is not None
    ):
        raise ValueError(
            f"Both fit.sampler.seed and fit.sampler.init.{native_option} "
            "are set. Keep only fit.sampler.seed, the backend-neutral seed "
            "option."
        )

    if seed is not None:
        return validate_sampler_seed(
            seed
        )

    if native_seed is not None:
        return validate_sampler_seed(
            native_seed,
            key=f"fit.sampler.init.{native_option}",
        )

    return None


def _mapping_section(
    config: Mapping[str, Any],
    name: str,
) -> dict[str, Any]:
    """Return one native sampler-configuration section."""
    value = config.get(
        name,
        {},
    )

    if not isinstance(
        value,
        Mapping,
    ):
        raise TypeError(
            f"Sampler configuration section {name!r} must be a mapping."
        )

    return dict(
        value
    )


class _NativeSamplerBackend(InferenceBackend):
    """Thin BayMorph envelope around one built-in sampler.

    BayMorph owns the backend name, the ``execution`` section, the ``seed``
    option and any backend-specific envelope option. Entries under ``init``
    and ``run`` retain their native upstream names and semantics, except the
    native seed or random state, which the ``seed`` option owns.

    Every run is seeded: with the configured seed when the configuration
    fixes one, otherwise with a seed drawn from operating-system entropy.
    The seed and its source are recorded in the result provenance.
    """

    backend_name: str
    display_name: str
    fitter_class: type
    envelope_options: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        problem: InferenceProblem,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        raw = (
            {}
            if config is None
            else dict(config)
        )

        allowed_envelope = {
            *SAMPLER_ENVELOPE_OPTIONS,
            *self.envelope_options,
        }

        unknown = sorted(
            set(raw)
            - allowed_envelope
        )

        if unknown:
            names = ", ".join(
                unknown
            )
            raise ValueError(
                f"{self.display_name} configuration options must be placed "
                "under 'init' or 'run'. Unexpected top-level option(s): "
                f"{names}."
            )

        resolved = {
            "name": self.backend_name,
            **self._resolve_envelope_options(
                raw
            ),
            "execution": _mapping_section(
                raw,
                "execution",
            ),
            "init": _mapping_section(
                raw,
                "init",
            ),
            "run": _mapping_section(
                raw,
                "run",
            ),
        }

        configured_seed = resolve_configured_sampler_seed(
            self.backend_name,
            {
                **resolved,
                "seed": raw.get(
                    "seed"
                ),
            },
        )

        if raw.get(
            "seed"
        ) is not None:
            resolved[
                "seed"
            ] = configured_seed

        # Native options that BayMorph owns are refused when the backend is
        # built, before a fit changes any of its outputs, not only when the
        # sampler starts.
        self.fitter_class.validate_native_options(
            resolved["init"],
            resolved["run"],
            managed_execution=True,
        )

        super().__init__(
            problem=problem,
            config=resolved,
        )

    def _resolve_envelope_options(
        self,
        raw: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return the validated backend-specific envelope options."""
        return {}

    def _run_options(
        self,
    ) -> dict[str, Any]:
        """Return the backend-specific options of the fitter run."""
        return {}

    @property
    def name(self) -> str:
        """Return the stable backend identifier."""
        return self.backend_name

    @property
    def configured_seed(self) -> int | None:
        """Return the seed fixed by the configuration, or ``None``."""
        return resolve_configured_sampler_seed(
            self.backend_name,
            self.config,
        )

    def fit(
        self,
        *,
        progress_label: str | None = None,
    ) -> InferenceResult:
        """Run the sampler with native constructor and run keyword arguments.

        The configured seed seeds the run; without one, a seed is drawn from
        operating-system entropy for this run. Either way the seed and its
        source are recorded in the result provenance.
        """
        seed = self.configured_seed

        if seed is None:
            seed = validate_sampler_seed(
                draw_sampler_seed(),
                key="Drawn sampler seed",
            )
            seed_source = "drawn"
        else:
            seed_source = "configured"

        fitter = self.fitter_class(
            problem=self.problem
        )

        return fitter.run(
            **self._run_options(),
            init_kwargs=self.config[
                "init"
            ],
            run_kwargs=self.config[
                "run"
            ],
            execution=resolve_sampler_execution(
                self.config[
                    "execution"
                ]
            ),
            seed=seed,
            seed_source=seed_source,
            progress_label=progress_label,
        )


def validate_native_sampler_options(sampler_config: Mapping[str, Any]) -> None:
    """Refuse the native options of a sampler configuration that BayMorph owns.

    The check of the backend named by ``sampler_config["name"]``, the one its
    fitter applies, with the execution managed by BayMorph as in every
    configured fit. A backend without native options, such as the fast
    backend, accepts any configuration here.
    """
    name = str(sampler_config.get("name", "")).strip().lower()
    fitter_class = {
        "dynesty": DynestyFitter,
        "nautilus": NautilusFitter,
        "pocomc": PocoMCFitter,
    }.get(name)

    if fitter_class is None:
        return

    init_config = sampler_config.get("init", {})
    run_config = sampler_config.get("run", {})
    fitter_class.validate_native_options(
        {} if init_config is None else init_config,
        {} if run_config is None else run_config,
        managed_execution=True,
    )


class DynestyBackend(_NativeSamplerBackend):
    """Backend-neutral adapter for Dynesty inference.

    BayMorph owns only the backend name and Dynesty execution mode.
    Entries under ``init`` and ``run`` retain their native Dynesty names
    and semantics.
    """

    backend_name = "dynesty"
    display_name = "Dynesty"
    fitter_class = DynestyFitter
    envelope_options = ("mode",)

    def _resolve_envelope_options(
        self,
        raw: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return the validated Dynesty nested-sampling mode."""
        mode = str(
            raw.get(
                "mode",
                "static",
            )
        ).strip().lower()

        if mode not in {
            "static",
            "dynamic",
        }:
            raise ValueError(
                "Dynesty mode must be 'static' or 'dynamic'."
            )

        return {
            "mode": mode,
        }

    def _run_options(
        self,
    ) -> dict[str, Any]:
        """Pass the selected nested-sampling mode to the fitter."""
        return {
            "mode": self.mode,
        }

    @property
    def mode(self) -> str:
        """Return the selected Dynesty nested-sampling mode."""
        return str(
            self.config["mode"]
        )


class PocoMCBackend(_NativeSamplerBackend):
    """Backend-neutral adapter for pocoMC inference.

    Entries under ``init`` and ``run`` retain their native pocoMC names
    and semantics.
    """

    backend_name = "pocomc"
    display_name = "pocoMC"
    fitter_class = PocoMCFitter


class NautilusBackend(_NativeSamplerBackend):
    """Backend-neutral adapter for Nautilus inference.

    Entries under ``init`` and ``run`` retain their native Nautilus names
    and semantics.
    """

    backend_name = "nautilus"
    display_name = "Nautilus"
    fitter_class = NautilusFitter


def sampler_envelope_options(name: str) -> tuple[str, ...]:
    """Return the entries that the configuration of a nested sampler may hold.

    Parameters
    ----------
    name : str
        Sampler name, ``"nautilus"``, ``"dynesty"`` or ``"pocomc"``.

    Returns
    -------
    tuple of str
        ``SAMPLER_ENVELOPE_OPTIONS`` and the options that the backend of the
        sampler owns besides, such as Dynesty's ``mode``. The backend refuses
        any other entry when it is built.

    Raises
    ------
    ValueError
        If the sampler is not one of the three nested samplers.
    """
    normalized = str(name).strip().lower()
    backend = {
        "dynesty": DynestyBackend,
        "nautilus": NautilusBackend,
        "pocomc": PocoMCBackend,
    }.get(normalized)

    if backend is None:
        raise ValueError(
            f"Unknown sampler {name!r}. Available samplers: dynesty, nautilus, "
            "pocomc."
        )

    return (*SAMPLER_ENVELOPE_OPTIONS, *backend.envelope_options)


def _make_dynesty_backend(
    problem: InferenceProblem,
    config: Mapping[str, Any],
) -> InferenceBackend:
    """Construct the built-in Dynesty backend."""
    return DynestyBackend(
        problem=problem,
        config=config,
    )


def _make_pocomc_backend(
    problem: InferenceProblem,
    config: Mapping[str, Any],
) -> InferenceBackend:
    """Construct the built-in pocoMC backend."""
    return PocoMCBackend(
        problem=problem,
        config=config,
    )


def _make_nautilus_backend(
    problem: InferenceProblem,
    config: Mapping[str, Any],
) -> InferenceBackend:
    """Construct the built-in Nautilus backend."""
    return NautilusBackend(
        problem=problem,
        config=config,
    )


def _make_fast_backend(
    problem: InferenceProblem,
    config: Mapping[str, Any],
) -> InferenceBackend:
    """Construct the built-in fast backend (AD-057)."""
    return FastBackend(
        problem=problem,
        config=config,
    )


def register_builtin_backends(
    registry: BackendRegistry = backend_registry,
    *,
    replace: bool = False,
) -> None:
    """Register BayMorph's built-in inference backends."""
    registry.register(
        "dynesty",
        _make_dynesty_backend,
        replace=replace,
    )

    registry.register(
        "fast",
        _make_fast_backend,
        replace=replace,
    )

    registry.register(
        "nautilus",
        _make_nautilus_backend,
        replace=replace,
    )

    registry.register(
        "pocomc",
        _make_pocomc_backend,
        replace=replace,
    )
