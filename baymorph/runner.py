"""High-level BayMorph workflow runner."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from baymorph.likelihood.factory import normalize_likelihood_type
from baymorph.pipeline import (
    run_image_preparation,
    run_psf_candidate_selection,
    run_psf_construction,
    run_real_fit,
    run_simulation_from_config,
)
from baymorph.pipeline.config import (
    load_config,
    load_resolved_config,
    normalize_inference_mode,
    resolve_config,
    resolve_likelihood_config,
)
from baymorph.pipeline.image_preparation import (
    image_preparation_is_complete,
    load_image_preparation_products,
)
from baymorph.pipeline.multi_observation_config import (
    resolve_multi_observation_config,
)
from baymorph.pipeline.multi_observation_fit import (
    run_multi_observation_fit_from_config,
)
from baymorph.pipeline.multi_observation_outputs import multi_observation_paths
from baymorph.pipeline.outputs import pipeline_paths
from baymorph.pipeline.psf_candidate_screen import (
    PointSourceScreenChangeError,
    PointSourceScreenError,
    point_source_screen_marker,
    point_source_screen_rule,
)
from baymorph.pipeline.psf_candidates import (
    load_psf_candidate_screen,
    load_psf_candidates,
    psf_candidates_exist,
    psf_candidates_provenance_exists,
    validate_psf_candidate_screen,
    validate_psf_candidates_provenance,
)
from baymorph.pipeline.psf_construction import empirical_psf_exists, load_empirical_psf
from baymorph.pipeline.noise_calibration import (
    build_correlated_noise_calibration,
    correlated_noise_calibration_path,
    load_correlated_noise_calibration,
    reject_correlated_noise_calibration_settings,
    validate_correlated_noise_calibration_sources,
)
from baymorph.pipeline.vecchia_factorization import (
    DEFAULT_MIN_CONDITIONAL_VARIANCE,
    DEFAULT_VECCHIA_FACTORIZATION_DIRECTORY,
    PRODUCTION_VECCHIA_NEIGHBORS,
    ensure_vecchia_factorization_artifact,
)

WorkflowMode = Literal["single", "multi_observation"]


def _workflow_mode_from_config(config: Mapping[str, Any]) -> WorkflowMode:
    """Return the workflow mode implied by a raw configuration.

    Parameters
    ----------
    config : mapping
        Raw BayMorph configuration.

    Returns
    -------
    {"single", "multi_observation"}
        Workflow mode selected from the configuration structure.

    Notes
    -----
    The presence of a top-level ``observations`` mapping identifies a
    multi-observation analysis. Otherwise the configuration is interpreted
    through the established single-observation configuration path.
    """
    if "observations" in config:
        observations = config["observations"]

        if not isinstance(observations, Mapping) or not observations:
            raise ValueError(
                "Multi-observation configuration requires a non-empty "
                "'observations' mapping."
            )

        return "multi_observation"

    return "single"


def _locate_config_path(config: str | Path) -> Path:
    """Locate a project-root-relative configuration path.

    Relative paths are checked from the current directory upward through its
    parents. Absolute paths are preserved. If no file is found, the path
    relative to the current directory is returned so the normal configuration
    loader can report the missing file.
    """
    requested = Path(config).expanduser()

    if requested.is_absolute():
        return requested.resolve()

    search_start = Path.cwd().resolve()

    for directory in (search_start, *search_start.parents):
        candidate = (directory / requested).resolve()

        if candidate.is_file():
            return candidate

    return (search_start / requested).resolve()


def _observation_psf_type(config: Mapping[str, Any]) -> str:
    """Return the declared PSF type of one observation configuration."""
    return str(config.get("psf", {}).get("type", "empirical")).strip().lower()


def _require_empirical_psf(config: Mapping[str, Any], *, action: str) -> None:
    """Raise a clear error when PSF construction is requested for a non-empirical PSF."""
    psf_type = _observation_psf_type(config)

    if psf_type != "empirical":
        raise ValueError(
            f"{action} requires psf.type='empirical'; this configuration "
            f"declares psf.type={psf_type!r}. Analytic PSFs (for example "
            "'gaussian') need no construction step."
        )


def _require_current_noise_calibration(
    config: Mapping[str, Any], calibration_path: Path
) -> None:
    """Refuse a noise calibration that cannot serve the current preparation.

    The calibration of the sky correlation and its nearest-neighbour
    factorization are immutable products of the preparation they were
    measured on. ``outputs.overwrite`` rebuilds the preparation but never
    these products, so when the rebuilt preparation differs they are stale;
    the fit is then stopped before any of its products is written, with the
    two products named and the ways out. While the rebuilt preparation is the
    same, they stay valid and are used as before.

    Raises
    ------
    ValueError
        If the calibration has an earlier schema, was made by another
        version of its estimator, or does not match the current cutout,
        prepared image, sky mask and fitting mask.
    """
    try:
        validate_correlated_noise_calibration_sources(
            load_correlated_noise_calibration(calibration_path),
            load_image_preparation_products(dict(config)),
        )
    except ValueError as error:
        factorizations = calibration_path.parent / (
            DEFAULT_VECCHIA_FACTORIZATION_DIRECTORY
        )

        raise ValueError(
            f"{error} The calibration {calibration_path} and the "
            f"factorizations in {factorizations} cannot serve the current "
            "preparation, and outputs.overwrite rebuilds the preparation but "
            "never these immutable products. Write the analysis under a new "
            "object.name, or delete both to build them from the current "
            "preparation. The fit was stopped before any of its products "
            "changed."
        ) from error


class BayMorphRunner:
    """Coordinate the high-level BayMorph analysis workflows.

    The runner is the main user-facing interface for executing BayMorph
    workflows from either a configuration dictionary or a YAML configuration
    file.

    The same public runner represents both single-observation and
    multi-observation analyses. Multi-observation execution is introduced
    incrementally while preserving the established single-observation
    workflow.

    Parameters
    ----------
    config : str, Path, or dict of str to Any
        BayMorph configuration file or configuration dictionary.
    verbose : bool, default=True
        If True, print concise workflow status messages.
    """

    def __init__(
        self, config: str | Path | dict[str, Any], *, verbose: bool = True
    ) -> None:
        self.config_path: Path | None = None
        self.config_base_dir: Path | None = None
        self.project_root: Path | None = None

        if isinstance(config, (str, Path)):
            self.config_path = _locate_config_path(config)
            self.config_base_dir = self.config_path.parent

            raw_config = load_config(self.config_path)
            self.workflow_mode = _workflow_mode_from_config(raw_config)

            if self.workflow_mode == "single":
                self.config = load_resolved_config(self.config_path)
            else:
                self.config = dict(raw_config)
        else:
            raw_config = dict(config)
            self.workflow_mode = _workflow_mode_from_config(raw_config)

            if self.workflow_mode == "single":
                self.config = resolve_config(raw_config)
            else:
                self.config = raw_config

        if (
            self.workflow_mode == "single"
            and self.config_path is not None
            and self.config_path.parent.name == "configs"
        ):
            self.project_root = self.config_path.parent.parent
            self._anchor_project_paths()

        self.verbose = bool(verbose)

        self.simulation_observation: Any = None
        self.image_preparation_products: Any = None
        self.psf_candidate_products: Any = None
        self.psf_products: Any = None
        self.fit_result: Any = None
        self.profile_bands: Any = None

    @classmethod
    def from_config(
        cls, config: str | Path | dict[str, Any], *, verbose: bool = True
    ) -> BayMorphRunner:
        """Create a runner from a configuration source.

        Parameters
        ----------
        config : str, Path, or dict of str to Any
            BayMorph configuration file or configuration dictionary.
        verbose : bool, default=True
            If True, print concise workflow status messages.

        Returns
        -------
        BayMorphRunner
            Initialized workflow runner.
        """
        return cls(config, verbose=verbose)

    def _anchor_project_paths(self) -> None:
        """Anchor primary relative paths to the discovered project root.

        The output root, the image and the curated mask, which defines the
        likelihood support, are read from the project directory, so that the
        same configuration works from any folder of the project.
        """
        if self.project_root is None:
            return

        for section_name, key in (
            ("outputs", "root"),
            ("data", "image_path"),
            ("data", "mask_path"),
        ):
            section = self.config.get(section_name)

            if not isinstance(section, dict):
                continue

            value = section.get(key)

            if value is None:
                continue

            path_value = Path(value).expanduser()

            if path_value.is_absolute():
                continue

            section[key] = str((self.project_root / path_value).resolve())

    @property
    def is_multi_observation(self) -> bool:
        """Return whether this runner represents multiple observations."""
        return self.workflow_mode == "multi_observation"

    def set_inference_mode(self, mode: str) -> None:
        """Select the inference mode of AD-057 for the next fit.

        Parameters
        ----------
        mode : {"evidence", "fast"}
            ``"evidence"`` runs ``fit.sampler`` and writes the Bayesian
            evidence; ``"fast"`` runs ``fit.fast``, an approximate posterior
            without evidence.

        Raises
        ------
        ValueError
            If the mode is unknown, if the fast mode is asked for a joint
            analysis, or if the fast mode meets an enabled model comparison.
        """
        normalized = normalize_inference_mode(mode)

        if self.is_multi_observation:
            if normalized == "fast":
                raise ValueError(
                    "The fast inference mode is not yet available for joint "
                    "fits: its validation covers single observations."
                )

            return

        if normalized == "fast" and self.config["fit"]["comparison"]["enabled"] is True:
            raise ValueError(
                "Model comparison needs the Bayesian evidence, which the fast "
                "mode does not compute: disable fit.comparison or use the "
                "evidence mode."
            )

        self.config["fit"]["mode"] = normalized

    def _require_single_observation(self, operation: str) -> None:
        """Reject not-yet-integrated multi-observation workflow stages."""
        if self.is_multi_observation:
            raise NotImplementedError(
                f"{operation}() is not yet exposed through BayMorphRunner "
                "for multi-observation configurations."
            )

    @property
    def output_dir(self) -> Path:
        """Return the configured output root directory."""
        self._require_single_observation("output_dir")

        return Path(self.config["outputs"]["root"]).expanduser()

    @property
    def run_dir(self) -> Path:
        """Return the output directory for the configured object."""
        self._require_single_observation("run_dir")

        return self.output_dir / str(self.config["object"]["name"])

    @property
    def simulation(self) -> Any:
        """Return the generated synthetic observation, when available."""
        return self.simulation_observation

    @property
    def image(self) -> Any:
        """Return the image-preparation products."""
        return self.image_preparation_products

    @property
    def psf_candidates(self) -> Any:
        """Return the selected PSF candidates."""
        return self.psf_candidate_products

    @property
    def psf(self) -> Any:
        """Return the constructed PSF products."""
        return self.psf_products

    @property
    def results(self) -> Any:
        """Return the Bayesian fitting results."""
        return self.fit_result

    def _status(self, message: str) -> None:
        """Print a completed-step status message when verbosity is enabled."""
        if self.verbose:
            print(f"✓ {message}")

    def _require_fit_result(self, diagnostic_name: str) -> None:
        """Require a completed fit before running a diagnostic."""
        if self.fit_result is None:
            raise RuntimeError(f"Run fit() before {diagnostic_name}().")

    def simulate(self) -> Any:
        """Generate and persist the configured synthetic observation.

        Returns
        -------
        SyntheticObservation
            Generated intrinsic, convolved, sky-added, and noisy images.

        Raises
        ------
        ValueError
            If the configuration does not define a simulation.
        """
        self._require_single_observation("simulate")

        if "simulation" not in self.config:
            raise ValueError(
                "simulate() requires a top-level 'simulation' " "configuration."
            )

        self.simulation_observation = run_simulation_from_config(self.config)

        self._status("Synthetic observation generated")

        return self.simulation_observation

    @staticmethod
    def _reuses_products(config: Mapping[str, Any]) -> bool:
        """Return whether accepted products may be reused for this config.

        A configuration without a resolved ``outputs`` section cannot address
        persisted products, so its stages always rebuild.
        """
        outputs = config.get("outputs")

        if not isinstance(outputs, Mapping):
            return False

        return not bool(outputs.get("overwrite", False))

    def _stage_status(
        self, message: str, *, reused: bool, observation_name: str | None = None
    ) -> None:
        """Report a completed stage, naming reuse of accepted products."""
        suffix = (
            "" if observation_name is None else f" for observation '{observation_name}'"
        )

        if reused:
            self._status(f"Accepted {message} reused" + suffix)
        else:
            self._status(message[0].upper() + message[1:] + " completed" + suffix)

    def _prepare_one_observation(self, config: Mapping[str, Any]) -> tuple[Any, bool]:
        """Prepare one observation, reusing accepted products when present.

        Reuse never bypasses validation: the loader accepts persisted products
        only when their immutable inputs still match this configuration, and
        fails closed otherwise.
        """
        if self._reuses_products(config) and image_preparation_is_complete(config):
            return (load_image_preparation_products(config), True)

        return (run_image_preparation(config), False)

    def _multi_observation_configs(self) -> dict[str, dict[str, Any]]:
        """Return the resolved configuration of every observation.

        The joint configuration is resolved as the fit resolves it, with the
        coupling of every parameter and the validated domains of the PSF of
        each observation, so that every joint stage refuses an invalid layout
        or prior before it reads or writes any product.
        """
        return resolve_multi_observation_config(
            self.config, base_dir=self.config_base_dir
        )[0]

    def prepare_image(self) -> Any:
        """Run image preparation for the configured observations.

        A completed preparation whose identity still matches its inputs is
        loaded instead of rebuilt, so this stage can be repeated safely.
        Setting ``outputs.overwrite`` rebuilds it.

        Returns
        -------
        Any
            Single-observation preparation products or a mapping from
            observation name to preparation products.
        """
        if self.is_multi_observation:
            observation_configs = self._multi_observation_configs()

            products = {}

            for name, observation_config in observation_configs.items():
                products[name], reused = self._prepare_one_observation(
                    observation_config
                )

                self._stage_status(
                    "image preparation", reused=reused, observation_name=name
                )

            self.image_preparation_products = products

            return self.image_preparation_products

        self.image_preparation_products, reused = self._prepare_one_observation(
            self.config
        )

        self._stage_status("image preparation", reused=reused)

        return self.image_preparation_products

    def _select_one_psf_candidate_set(
        self, config: Mapping[str, Any]
    ) -> tuple[Any, bool]:
        """Select candidates, reusing an accepted candidate set when present.

        Candidates are the provenance of an accepted PSF, so they are reused
        rather than rewritten, but only when they were selected from the
        current image and settings; otherwise the stage fails closed.
        Candidates screened for point sources are reused only with the
        record of their screen.
        """
        if self._reuses_products(config) and psf_candidates_exist(config):
            if psf_candidates_provenance_exists(config):
                validate_psf_candidates_provenance(config)
            else:
                self._validate_candidates_without_provenance(config)

            candidates = load_psf_candidates(config)
            rule = point_source_screen_rule(
                config["psf"]["empirical"]["candidate_selection"]
            )

            if point_source_screen_marker(rule) is not None:
                validate_psf_candidate_screen(
                    load_psf_candidate_screen(dict(config)), candidates
                )

            return (candidates, True)

        return (run_psf_candidate_selection(config), False)

    @staticmethod
    def _validate_candidates_without_provenance(config: Mapping[str, Any]) -> None:
        """Accept candidates of an earlier release only through their PSF.

        Candidates saved by BayMorph 0.5.1 and earlier record no
        provenance. They are bound to the inputs only through the accepted
        PSF built from them, whose provenance records their digest and the
        settings of their selection, so they are reused only while that PSF
        validates against the current configuration.

        Raises
        ------
        ValueError
            If no accepted PSF exists or it does not validate.
        """
        remedy = (
            "Use a new output namespace, or set outputs.overwrite: true to "
            "select them again."
        )

        if not empirical_psf_exists(config):
            raise ValueError(
                "The saved PSF candidates record no provenance and no "
                f"accepted PSF binds them to the current inputs. {remedy}"
            )

        try:
            load_empirical_psf(config)
        except PointSourceScreenChangeError:
            # The PSF, and so its stars, match the configuration but for the
            # screen of the stars; the message names the declaration that
            # reuses them, and an accepted PSF is never rewritten in place.
            raise
        except ValueError as error:
            raise ValueError(
                "The saved PSF candidates record no provenance, and the "
                f"accepted PSF built from them does not match the current "
                f"inputs: {error} {remedy}"
            ) from error

    def select_psf_candidates(self) -> Any:
        """Run empirical-PSF candidate selection.

        An accepted candidate set is loaded instead of reselected, so this
        stage can be repeated safely. Setting ``outputs.overwrite`` rebuilds
        it.

        Returns
        -------
        Any
            Single-observation PSF candidates or a mapping from observation
            name to candidate products.
        """
        if self.is_multi_observation:
            observation_configs = self._multi_observation_configs()

            empirical_configs = {
                name: observation_config
                for name, observation_config in observation_configs.items()
                if _observation_psf_type(observation_config) == "empirical"
            }

            candidates = {}

            for name, observation_config in empirical_configs.items():
                try:
                    candidates[name], reused = self._select_one_psf_candidate_set(
                        observation_config
                    )
                except PointSourceScreenError as error:
                    # A joint run names the observation whose stars stopped.
                    raise PointSourceScreenError(
                        f"Observation '{name}': {error}",
                        code=error.code,
                        record={**error.record, "observation": name},
                        finding=error.finding,
                    ) from error

                self._stage_status(
                    "PSF candidate selection", reused=reused, observation_name=name
                )

            self.psf_candidate_products = candidates

            return self.psf_candidate_products

        _require_empirical_psf(self.config, action="PSF candidate selection")

        self.psf_candidate_products, reused = self._select_one_psf_candidate_set(
            self.config
        )

        try:
            n_candidates = len(self.psf_candidate_products)
        except TypeError:
            self._stage_status("PSF candidate selection", reused=reused)
        else:
            selection = "reused" if reused else "selected"

            self._status(f"{n_candidates} PSF candidates {selection}")

        return self.psf_candidate_products

    def _build_one_psf(self, config: Mapping[str, Any]) -> tuple[Any, bool]:
        """Build one PSF, reusing an accepted kernel when present.

        The loader validates the persisted kernel and its provenance before
        returning it, and fails closed otherwise. Both paths return the PSF
        image itself.
        """
        if self._reuses_products(config) and empirical_psf_exists(config):
            return (load_empirical_psf(config).kernel_array, True)

        return (run_psf_construction(config), False)

    def build_psf(self) -> Any:
        """Build empirical PSFs for the configured observations.

        An accepted PSF is loaded instead of rebuilt, so this stage can be
        repeated safely. Setting ``outputs.overwrite`` rebuilds it.

        Returns
        -------
        Any
            Single-observation PSF products or a mapping from observation
            name to PSF products.
        """
        if self.is_multi_observation:
            observation_configs = self._multi_observation_configs()

            empirical_configs = {
                name: observation_config
                for name, observation_config in observation_configs.items()
                if _observation_psf_type(observation_config) == "empirical"
            }

            psfs = {}

            for name, observation_config in empirical_configs.items():
                psfs[name], reused = self._build_one_psf(observation_config)

                self._stage_status(
                    "empirical PSF", reused=reused, observation_name=name
                )

            self.psf_products = psfs

            return self.psf_products

        _require_empirical_psf(self.config, action="PSF construction")

        self.psf_products, reused = self._build_one_psf(self.config)

        self._stage_status("empirical PSF", reused=reused)

        return self.psf_products

    def _ensure_observation_noise_calibration(
        self, config: Mapping[str, Any], *, observation_name: str | None = None
    ) -> None:
        """Build or validate immutable correlated-noise fit artifacts."""
        likelihood_config = resolve_likelihood_config(config["fit"].get("likelihood"))
        if isinstance(likelihood_config, str):
            likelihood_type = likelihood_config
        elif isinstance(likelihood_config, Mapping):
            likelihood_type = likelihood_config.get("type", "correlated_gaussian")
        else:
            raise TypeError("fit.likelihood must be a string or mapping.")

        if normalize_likelihood_type(likelihood_type) != "correlated_gaussian":
            return
        if not isinstance(likelihood_config, Mapping):
            raise TypeError(
                "Correlated Gaussian production fitting requires a "
                "fit.likelihood mapping."
            )

        reject_correlated_noise_calibration_settings(config)
        calibration_path = correlated_noise_calibration_path(config)
        if not calibration_path.is_file():
            build_correlated_noise_calibration(config, save=True, overwrite=False)
        else:
            _require_current_noise_calibration(config, calibration_path)

        suffix = (
            "" if observation_name is None else f" for observation '{observation_name}'"
        )
        self._status("Ready: correlated-noise calibration" + suffix)

        factorization_config = likelihood_config.get("factorization")
        if factorization_config is None:
            return
        if not isinstance(factorization_config, Mapping):
            raise TypeError("fit.likelihood.factorization must be a mapping.")

        factorization_type = (
            str(factorization_config.get("type", "")).strip().lower().replace("-", "_")
        )
        if factorization_type != "nearest_neighbor":
            raise ValueError(
                "Correlated Gaussian production fitting supports only "
                "factorization.type='nearest_neighbor'."
            )

        ensure_vecchia_factorization_artifact(
            config,
            max_neighbors=int(
                factorization_config.get("max_neighbors", PRODUCTION_VECCHIA_NEIGHBORS)
            ),
            min_conditional_variance=float(
                factorization_config.get(
                    "min_conditional_variance", DEFAULT_MIN_CONDITIONAL_VARIANCE
                )
            ),
        )
        self._status("Ready: nearest-neighbour factorization" + suffix)

    def _ensure_multi_observation_noise_calibrations(self) -> None:
        """Build required noise calibrations for all observations."""
        observation_configs = self._multi_observation_configs()

        for observation_name, observation_config in observation_configs.items():
            self._ensure_observation_noise_calibration(
                observation_config, observation_name=observation_name
            )

    def fit(self) -> Any:
        """Run Bayesian model fitting.

        Returns
        -------
        Any
            Fitting products for a single- or multi-observation analysis.
        """
        if self.is_multi_observation:
            self._ensure_multi_observation_noise_calibrations()

            config_source = (
                self.config_path if self.config_path is not None else self.config
            )

            self.fit_result = run_multi_observation_fit_from_config(config_source)

            self.profile_bands = None

            self._status("Multi-observation Bayesian fitting completed")

            return self.fit_result

        self._ensure_observation_noise_calibration(self.config)

        completed = self._completed_fit_models(self.config)

        self.fit_result = run_real_fit(self.config)

        self.profile_bands = None

        # The fit reloads a finished model only when its marker records this
        # configuration, and refuses it otherwise, so a marker present before
        # a fit that returned means the model was reused.
        for model_name in completed:
            self._status(f"Accepted fit of model '{model_name}' reused")

        self._status("Bayesian fitting completed")

        return self.fit_result

    def _completed_fit_models(self, config: Mapping[str, Any]) -> list[str]:
        """Return the models whose finished fit the next fit will reload."""
        if not self._reuses_products(config):
            return []

        fits = pipeline_paths(config)["fits"]

        return [
            str(model_name)
            for model_name in config["fit"]["models"]
            if fits[model_name]["complete"].exists()
        ]

    def _joint_diagnostic_kwargs(self) -> dict[str, Path]:
        """Return the ``base_dir`` keyword of the joint diagnostics.

        The observation configurations of a joint runner built from a file are
        resolved against the folder of that file, as its fit does. A
        single-observation runner passes no keyword.
        """
        if not self.is_multi_observation:
            return {}

        if self.config_base_dir is not None:
            return {"base_dir": self.config_base_dir}

        # A runner built from a mapping resolves the observation configurations
        # against the current directory, as its fit does.
        return {"base_dir": Path.cwd()}

    def corner(self) -> None:
        """Generate corner-plot diagnostics."""
        self._require_fit_result("corner")

        from baymorph.pipeline import run_corner_diagnostics

        run_corner_diagnostics(
            self.config, self.fit_result, **self._joint_diagnostic_kwargs()
        )

        self._status("Corner plots generated")

    def residual_maps(self) -> None:
        """Generate residual-map diagnostics."""
        self._require_fit_result("residual_maps")

        from baymorph.pipeline import run_residual_map_diagnostics

        run_residual_map_diagnostics(
            self.config, self.fit_result, **self._joint_diagnostic_kwargs()
        )

        self._status("Residual maps generated")

    def radial_profile(self) -> Any:
        """Generate radial-profile diagnostics."""
        self._require_fit_result("radial_profile")

        from baymorph.pipeline import run_radial_profile_diagnostics

        self.profile_bands = run_radial_profile_diagnostics(
            self.config, self.fit_result, **self._joint_diagnostic_kwargs()
        )

        self._status("Radial profiles generated")

        return self.profile_bands

    def diagnostics(self) -> Any:
        """Generate the diagnostics enabled by the configuration."""
        self._require_fit_result("diagnostics")

        diagnostics_config = self.config.get("diagnostics", {})

        if diagnostics_config is None:
            diagnostics_config = {}

        if not isinstance(diagnostics_config, Mapping):
            raise TypeError("diagnostics must be a mapping.")

        corner_enabled = bool(diagnostics_config.get("corner", True))

        residual_enabled = bool(diagnostics_config.get("residual", True))

        radial_setting = diagnostics_config.get("radial_profile", True)

        if isinstance(radial_setting, Mapping):
            radial_enabled = True
        else:
            radial_enabled = bool(radial_setting)

        if corner_enabled:
            self.corner()

        if residual_enabled:
            self.residual_maps()

        if radial_enabled:
            profile_bands = self.radial_profile()
        else:
            self.profile_bands = None
            profile_bands = None

        self._status("Configured diagnostics generated")

        return profile_bands

    def run(self, *, diagnostics: bool = False) -> Any:
        """Run the configured BayMorph workflow.

        Parameters
        ----------
        diagnostics : bool, default=False
            If True, generate all fit diagnostics after fitting.

        Returns
        -------
        Any
            Fitting products for the configured analysis.
        """
        if not self.is_multi_observation and "simulation" in self.config:
            self.simulate()

        if self.is_multi_observation:
            # A joint analysis without outputs would prepare, sample and save
            # nothing: refuse it before any work.
            multi_observation_paths(self.config)

        self.prepare_image()

        if self.is_multi_observation:
            self.select_psf_candidates()
            self.build_psf()

            result = self.fit()

            if diagnostics:
                self.diagnostics()

            return result

        if _observation_psf_type(self.config) == "empirical":
            self.select_psf_candidates()
            self.build_psf()

        result = self.fit()

        if diagnostics:
            self.diagnostics()

        return result
