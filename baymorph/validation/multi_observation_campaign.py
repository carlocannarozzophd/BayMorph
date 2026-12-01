"""Repeated-noise multi-observation recovery campaigns."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import yaml

from baymorph.pipeline.checkpoint_signing import (
    baymorph_source_signature,
    canonical_json_sha256,
    checkpoint_runtime_versions,
    checkpoint_signature_value,
    qualified_class_name,
)
from baymorph.pipeline.image_preparation import (
    prepare_real_image_from_config,
)
from baymorph.pipeline.multi_observation_fit import (
    run_multi_observation_inference_from_config,
)
from baymorph.pipeline.noise_calibration import (
    build_correlated_noise_calibration,
    correlated_noise_calibration_path,
)
from baymorph.pipeline.vecchia_factorization import (
    ensure_vecchia_factorization_artifact,
)
from baymorph.results import InferenceResult
from baymorph.validation.baymorph_adapter import (
    recovery_fit_from_inference_result,
)
from baymorph.validation.multi_observation_truth import (
    MultiObservationGroundTruth,
    ObservationTruth,
)
from baymorph.validation.multi_observation_workspace import (
    MultiObservationValidationWorkspace,
)
from baymorph.validation.recovery import RecoveryResult


CASE_IDENTITY_KEY = "validation_campaign_case"
"""Provenance entry of a saved case result that records its campaign case."""


class CampaignCaseMismatchError(ValueError):
    """A saved case result belongs to another campaign or code version."""


_IDENTITY_COMPONENTS = {
    "case": ("schema", "campaign", "case_id"),
    "truth": ("truth",),
    "sampler": ("sampler",),
    "source": ("baymorph_source",),
    "runtime": ("runtime_versions",),
}
"""Components of a case identity, each with the identity entries it covers."""

_READ_ONLY_COMPONENTS = ("source", "runtime")
"""Components whose difference a read-only consultation accepts and records."""


def _identity_component_digests(
    identity: Mapping[str, Any],
) -> dict[str, str]:
    """Return the SHA-256 digest of each component of a case identity."""
    return {
        component: canonical_json_sha256(
            {key: identity[key] for key in keys}
        )
        for component, keys in _IDENTITY_COMPONENTS.items()
    }


@dataclass(frozen=True)
class SavedCampaignResults:
    """Saved results of a campaign, read without running or writing anything.

    Attributes
    ----------
    results : tuple of RecoveryResult
        Recovery results of the readable cases, in case order. The entry
        ``identity_check`` of the metadata of each records how its saved
        identity compares with the current identity of its case:
        ``matches`` (bool), ``differing_components`` (the components known
        to differ, only ``source`` or ``runtime``) and
        ``unverified_components`` (those that cannot be compared, for a
        result saved before per-component digests were recorded).
    missing : tuple of str
        Identifiers of the cases without a saved result.
    unreadable : dict of str to str
        Identifiers of the cases whose saved result could not be read, each
        with the type and message of the error.
    """

    results: tuple[RecoveryResult, ...]
    missing: tuple[str, ...]
    unreadable: dict[str, str]


def _plain(value: Any) -> Any:
    """Return a value with every mapping turned into a plain dictionary."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]

    return value


@dataclass(frozen=True)
class MultiObservationNoiseCampaign:
    """Repeated-noise recovery experiment for one fixed physical target.

    The intrinsic morphology, WCS geometry, PSFs, pixel scales, and noise
    amplitudes remain fixed. Only observation-specific random seeds vary
    between cases.
    """

    root: str | Path
    truth: MultiObservationGroundTruth
    sampler: dict
    n_cases: int

    def __post_init__(self) -> None:
        root = Path(self.root)

        if self.n_cases <= 0:
            raise ValueError(
                "Campaign size must be positive."
            )

        object.__setattr__(
            self,
            "root",
            root,
        )

    def run(
        self,
        *,
        resume: bool = True,
        continue_on_failure: bool = True,
    ) -> list[RecoveryResult]:
        """Execute the campaign, optionally reusing completed cases.

        Parameters
        ----------
        resume : bool, default=True
            Load existing inference results instead of rerunning completed
            cases. A result is reused only when it records the identity of
            the same case of this campaign: its truth, observation setup,
            sampler settings and the BayMorph source and library versions.
        continue_on_failure : bool, default=True
            Record failed cases and continue with the remaining campaign. A
            saved result that cannot be read counts as a failed case. A run
            in which every case failed raises all the same.

        Returns
        -------
        list of RecoveryResult
            Successfully completed recovery results, at least one.

        Raises
        ------
        CampaignCaseMismatchError
            If a saved result belongs to another campaign, another case or
            another code version, whatever ``continue_on_failure`` says: the
            campaign root must then be a new one. :meth:`read_results`
            still reads the results of a finished campaign after a code
            change, without running anything.
        RuntimeError
            If no case completed, whatever ``continue_on_failure`` says. The
            first failure is its cause.
        """
        results = []
        first_failure: Exception | None = None

        for index in range(
            self.n_cases
        ):
            if (
                resume
                and self._result_path(
                    index
                ).exists()
            ):
                try:
                    reused = self.load_case(
                        index
                    )
                except CampaignCaseMismatchError:
                    raise
                except Exception as exc:
                    if not continue_on_failure:
                        raise

                    self._write_failure(
                        index=index,
                        stage="resume",
                        exc=exc,
                    )
                    print(
                        f"Recorded failure for "
                        f"{self._case_id(index)}"
                    )

                    if first_failure is None:
                        first_failure = exc

                    continue

                print(
                    f"Reusing completed "
                    f"{self._case_id(index)}"
                )

                results.append(
                    reused
                )
                continue

            try:
                result = self.run_case(
                    index
                )
            except Exception as exc:
                if not continue_on_failure:
                    raise

                print(
                    f"Recorded failure for "
                    f"{self._case_id(index)}"
                )

                if first_failure is None:
                    first_failure = exc

                continue

            results.append(
                result
            )

        if not results:
            raise RuntimeError(
                f"No case of the campaign under {self.root} completed: "
                f"{self.n_cases} of {self.n_cases} cases failed, as printed "
                "above, and the first failure is the cause of this error. The "
                "failure records are the failure.yaml files of the case "
                "directories."
            ) from first_failure

        return results

    def run_case(
        self,
        index: int,
    ) -> RecoveryResult:
        """Execute one deterministic noise realization."""
        self._validate_index(
            index
        )

        # The identity is computed before any work, so a case whose identity
        # cannot be recorded stops before its fit rather than after it.
        identity = self.case_identity(
            index
        )

        case_id = self._case_id(
            index
        )

        case_truth = (
            self._truth_for_case(
                index
            )
        )

        workspace = (
            MultiObservationValidationWorkspace(
                self.root
            )
        )

        try:
            joint_path = workspace.write_case(
                case_id,
                case_truth,
                sampler=self.sampler,
            )
        except Exception as exc:
            self._write_failure(
                index=index,
                stage="workspace",
                exc=exc,
            )
            raise

        try:
            self._prepare_observations(
                joint_path
            )
        except Exception as exc:
            self._write_failure(
                index=index,
                stage="preparation",
                exc=exc,
            )
            raise

        start = perf_counter()

        try:
            inference_result = (
                run_multi_observation_inference_from_config(
                    joint_path
                )
            )
        except Exception as exc:
            self._write_failure(
                index=index,
                stage="inference",
                exc=exc,
            )
            raise

        runtime_seconds = (
            perf_counter()
            - start
        )

        try:
            self._save_result(
                index,
                inference_result,
                identity,
            )
        except Exception as exc:
            self._write_failure(
                index=index,
                stage="result_persistence",
                exc=exc,
            )
            raise

        failure_path = self._failure_path(
            index
        )

        if failure_path.exists():
            failure_path.unlink()

        return self._recovery_result(
            index=index,
            inference_result=inference_result,
            runtime_seconds=runtime_seconds,
        )

    def load_case(
        self,
        index: int,
    ) -> RecoveryResult:
        """Load one previously completed case of this campaign.

        Raises
        ------
        FileNotFoundError
            If the case has no saved result.
        CampaignCaseMismatchError
            If the saved result does not record the identity of this case,
            BayMorph source and library versions included. After a code
            change, :meth:`read_results` reads it with the difference
            recorded.
        """
        self._validate_index(
            index
        )

        result_path = self._result_path(
            index
        )

        if not result_path.exists():
            raise FileNotFoundError(
                f"Completed campaign result not found: "
                f"{result_path}"
            )

        inference_result = (
            InferenceResult.load(
                result_path
            )
        )

        self._require_case_identity(
            index,
            inference_result,
        )

        return self._recovery_result(
            index=index,
            inference_result=inference_result,
            runtime_seconds=None,
        )

    def read_results(self) -> SavedCampaignResults:
        """Read every saved case result without running or writing anything.

        A read-only consultation of a finished campaign. :meth:`load_case`
        and :meth:`run` reuse a result only when its whole identity matches
        the current one; this method also reads a result made by another
        BayMorph source or other library versions, and records the
        difference in the result. It never runs, prepares or writes
        anything.

        The saved identity is compared component by component: the case
        (schema, campaign and case identifier), the truth with the
        observation setup and noise seeds, the sampler settings, the
        BayMorph source and the library versions. A result saved before the
        components were recorded holds only the overall digest: when that
        digest differs, the truth, sampler, source and runtime components
        are recorded as unverified, and the campaign and case are checked
        in clear text.

        Returns
        -------
        SavedCampaignResults
            The recovery results of the readable cases, each with the
            entry ``identity_check`` in its metadata, and the identifiers of
            the missing and of the unreadable cases.

        Raises
        ------
        CampaignCaseMismatchError
            If a saved result records no campaign case, another campaign or
            another case, or another truth or sampler settings: such a
            result does not stand for its case even read-only.
        """
        results = []
        missing = []
        unreadable = {}

        for index in range(self.n_cases):
            case_id = self._case_id(index)
            result_path = self._result_path(index)

            if not result_path.exists():
                missing.append(case_id)
                continue

            # Computed before reading, so a campaign whose identity cannot be
            # computed raises instead of listing every case as unreadable.
            identity = self.case_identity(index)

            # As in run, a result that cannot be read or converted is listed,
            # and a result of another campaign or case is refused.
            try:
                inference_result = InferenceResult.load(result_path)
                identity_check = self._saved_identity_check(
                    index,
                    inference_result,
                    identity,
                )
                result = self._recovery_result(
                    index=index,
                    inference_result=inference_result,
                    runtime_seconds=None,
                )
            except CampaignCaseMismatchError:
                raise
            except Exception as exc:
                unreadable[case_id] = f"{type(exc).__name__}: {exc}"
                continue

            results.append(
                replace(
                    result,
                    metadata={
                        **(result.metadata or {}),
                        "identity_check": identity_check,
                    },
                )
            )

        return SavedCampaignResults(
            results=tuple(results),
            missing=tuple(missing),
            unreadable=unreadable,
        )

    def case_identity(
        self,
        index: int,
    ) -> dict[str, Any]:
        """Return what a saved result must record to stand for one case.

        The identity holds the campaign class, the case, its truth with the
        observation setup and noise seeds, the sampler settings, and the
        BayMorph source and library versions, the same pins that a sampler
        checkpoint carries. A saved result records its digest, and the
        digest of each of its components: the case (schema, campaign and
        case identifier), the truth, the sampler, the source and the
        runtime versions.
        """
        truth = self._truth_for_case(
            index
        )

        return {
            "schema": "baymorph_validation_campaign_case_v1",
            "campaign": qualified_class_name(
                self
            ),
            "case_id": self._case_id(
                index
            ),
            "truth": checkpoint_signature_value(
                _plain(
                    {
                        "model_name": truth.model_name,
                        "parameters": truth.parameters,
                        "observations": {
                            name: {
                                "image_shape": observation.image_shape,
                                "pixel_scale": observation.pixel_scale,
                                "psf_metadata": observation.psf_metadata,
                                "noise_metadata": observation.noise_metadata,
                                "metadata": observation.metadata,
                            }
                            for name, observation in truth.observations.items()
                        },
                        "random_seed": truth.random_seed,
                        "metadata": truth.metadata,
                    }
                )
            ),
            "sampler": checkpoint_signature_value(
                _plain(
                    self.sampler
                )
            ),
            "baymorph_source": baymorph_source_signature(),
            "runtime_versions": checkpoint_runtime_versions(),
        }

    def _save_result(
        self,
        index: int,
        inference_result: InferenceResult,
        identity: Mapping[str, Any] | None = None,
    ) -> Path:
        """Save the result of one case with the identity of the case.

        ``identity`` is the one :meth:`case_identity` returned before the fit
        ran; it is computed here when not given. The record holds the digest
        of the whole identity, which :meth:`load_case` and :meth:`run`
        compare, and the digest of each component, which
        :meth:`read_results` compares.
        """
        if identity is None:
            identity = self.case_identity(
                index
            )

        inference_result.provenance = {
            **inference_result.provenance,
            CASE_IDENTITY_KEY: {
                "sha256": canonical_json_sha256(
                    identity
                ),
                "case_id": identity[
                    "case_id"
                ],
                "campaign": identity[
                    "campaign"
                ],
                "components": _identity_component_digests(
                    identity
                ),
            },
        }

        return inference_result.save(
            self._result_path(
                index
            )
        )

    def _require_case_identity(
        self,
        index: int,
        inference_result: InferenceResult,
    ) -> None:
        """Refuse a saved result that does not stand for this case."""
        recorded = inference_result.provenance.get(
            CASE_IDENTITY_KEY
        )
        expected = canonical_json_sha256(
            self.case_identity(
                index
            )
        )
        result_path = self._result_path(
            index
        )
        remedy = (
            "A campaign reuses only results of its own cases, made with the "
            "same truth, observation setup, sampler settings and code; run "
            "this campaign under a new root, or move the earlier results away."
        )

        if not isinstance(recorded, Mapping) or "sha256" not in recorded:
            raise CampaignCaseMismatchError(
                f"The saved result {result_path} records no campaign case, so "
                f"it cannot stand for {self._case_id(index)}. {remedy}"
            )

        if recorded["sha256"] != expected:
            raise CampaignCaseMismatchError(
                f"The saved result {result_path} was made for another "
                f"campaign, case or code version than "
                f"{self._case_id(index)} of this campaign. {remedy}"
            )

    def _saved_identity_check(
        self,
        index: int,
        inference_result: InferenceResult,
        identity: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Compare a saved identity with this case for a read-only use.

        ``identity`` is the current :meth:`case_identity` of the case. Only a
        difference of BayMorph source or library versions is accepted; it is
        returned in the record of the comparison.

        Raises
        ------
        CampaignCaseMismatchError
            If the result records no campaign case, another campaign or case
            in clear text, another truth or sampler settings, or a record of
            components that cannot be compared.
        """
        recorded = inference_result.provenance.get(CASE_IDENTITY_KEY)
        case_id = identity["case_id"]
        result_path = self._result_path(index)
        refusal = (
            "Only a result made by another BayMorph source or other library "
            "versions is read for a case of this campaign."
        )

        if not isinstance(recorded, Mapping) or "sha256" not in recorded:
            raise CampaignCaseMismatchError(
                f"The saved result {result_path} records no campaign case, so "
                f"it cannot stand for {case_id} even read-only. {refusal}"
            )

        for key in ("campaign", "case_id"):
            if recorded.get(key) != identity[key]:
                raise CampaignCaseMismatchError(
                    f"The saved result {result_path} records the {key} "
                    f"{recorded.get(key)!r}, not {identity[key]!r}, so it "
                    f"cannot stand for {case_id} of this campaign even "
                    f"read-only. {refusal}"
                )

        check: dict[str, Any] = {
            "matches": False,
            "differing_components": [],
            "unverified_components": [],
        }

        if recorded["sha256"] == canonical_json_sha256(identity):
            check["matches"] = True
            return check

        components = recorded.get("components")

        if components is None:
            # Saved before the per-component digests: what differs is unknown,
            # and only the campaign and case are checked, in clear text above.
            check["unverified_components"] = [
                name for name in _IDENTITY_COMPONENTS if name != "case"
            ]
            return check

        expected = _identity_component_digests(identity)

        if not isinstance(components, Mapping) or set(components) != set(
            expected
        ):
            raise CampaignCaseMismatchError(
                f"The saved result {result_path} records identity components "
                f"that cannot be compared with those of {case_id}, "
                f"{sorted(expected)}. {refusal}"
            )

        differing = [
            name
            for name, digest in expected.items()
            if components[name] != digest
        ]
        refused = [
            name for name in differing if name not in _READ_ONLY_COMPONENTS
        ]

        if refused:
            raise CampaignCaseMismatchError(
                f"The saved result {result_path} was made for another "
                f"{' and '.join(refused)} than {case_id} of this campaign "
                f"(differing components: {', '.join(differing)}), so it "
                f"cannot stand for that case even read-only. {refusal}"
            )

        if not differing:
            raise CampaignCaseMismatchError(
                f"The saved result {result_path} records an overall digest "
                f"that differs from that of {case_id} while every component "
                f"digest matches: the record is inconsistent. {refusal}"
            )

        check["differing_components"] = differing
        return check

    def _recovery_result(
        self,
        *,
        index: int,
        inference_result: InferenceResult,
        runtime_seconds: float | None,
    ) -> RecoveryResult:
        """Convert one inference result to campaign recovery diagnostics."""
        case_truth = (
            self._truth_for_case(
                index
            )
        )

        recovery_fit = (
            recovery_fit_from_inference_result(
                inference_result,
                metadata={
                    "campaign": (
                        "multi_observation_noise"
                    ),
                    "case_index": index,
                },
            )
        )

        likelihood_evaluations = (
            inference_result.diagnostics.get(
                "calls"
            )
        )

        if likelihood_evaluations is not None:
            likelihood_evaluations = int(
                likelihood_evaluations
            )

        return RecoveryResult(
            case_id=self._case_id(
                index
            ),
            truth=dict(
                case_truth.parameters
            ),
            estimates=dict(
                recovery_fit.estimates
            ),
            intervals=(
                None
                if recovery_fit.intervals
                is None
                else dict(
                    recovery_fit.intervals
                )
            ),
            log_evidence=(
                recovery_fit.log_evidence
            ),
            log_evidence_error=(
                recovery_fit
                .log_evidence_error
            ),
            runtime_seconds=(
                runtime_seconds
            ),
            likelihood_evaluations=(
                likelihood_evaluations
            ),
            metadata=dict(
                recovery_fit.metadata
            ),
        )

    def _truth_for_case(
        self,
        index: int,
    ) -> MultiObservationGroundTruth:
        """Return truth with deterministic per-observation noise seeds."""
        self._validate_index(
            index
        )

        observations = {}

        for offset, (
            name,
            observation,
        ) in enumerate(
            self.truth.observations.items()
        ):
            metadata = dict(
                observation.metadata
            )

            metadata["seed"] = (
                10000
                + 100 * index
                + offset
            )

            observations[
                name
            ] = ObservationTruth(
                image_shape=(
                    observation.image_shape
                ),
                pixel_scale=(
                    observation.pixel_scale
                ),
                psf_metadata=dict(
                    observation.psf_metadata
                ),
                noise_metadata=dict(
                    observation.noise_metadata
                ),
                metadata=metadata,
            )

        return MultiObservationGroundTruth(
            model_name=(
                self.truth.model_name
            ),
            parameters=dict(
                self.truth.parameters
            ),
            observations=observations,
            random_seed=(
                20000
                + index
            ),
            metadata=dict(
                self.truth.metadata
            ),
        )

    def _case_id(
        self,
        index: int,
    ) -> str:
        """Return the stable identifier of one campaign case."""
        self._validate_index(
            index
        )

        return f"noise-{index:03d}"

    def _case_dir(
        self,
        index: int,
    ) -> Path:
        """Return the directory of one campaign case."""
        return (
            self.root
            / self._case_id(
                index
            )
        )

    def _result_path(
        self,
        index: int,
    ) -> Path:
        """Return the canonical inference-result path for one case."""
        return (
            self._case_dir(
                index
            )
            / "joint_inference_result.npz"
        )

    def _failure_path(
        self,
        index: int,
    ) -> Path:
        """Return the failure-record path for one case."""
        return (
            self._case_dir(
                index
            )
            / "failure.yaml"
        )

    def _write_failure(
        self,
        *,
        index: int,
        stage: str,
        exc: Exception,
    ) -> None:
        """Persist one campaign failure without discarding the case."""
        case_dir = self._case_dir(
            index
        )

        case_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        record = {
            "case_id": self._case_id(
                index
            ),
            "status": "failed",
            "stage": stage,
            "exception_type": type(
                exc
            ).__name__,
            "message": str(
                exc
            ),
        }

        with self._failure_path(
            index
        ).open(
            "w"
        ) as stream:
            yaml.safe_dump(
                record,
                stream,
                sort_keys=False,
            )

    def _validate_index(
        self,
        index: int,
    ) -> None:
        """Validate one campaign case index."""
        if (
            index < 0
            or index >= self.n_cases
        ):
            raise IndexError(
                "Campaign case index out of range."
            )

    @staticmethod
    def _prepare_observations(
        joint_path: Path,
    ) -> None:
        """Prepare every observation and build the products of its noise model.

        The correlated Gaussian likelihood of a configuration fit reads, for
        each prepared observation, the calibration of its sky correlation and
        the nearest-neighbour factorization of that correlation. As in
        ``baymorph run``, the calibration is built once, when missing, and
        never overwritten; the factorization is built when missing and
        validated otherwise. The fit refuses a calibration that does not
        match the current preparation.
        """
        with joint_path.open() as stream:
            joint = yaml.safe_load(
                stream
            )

        for observation in (
            joint["observations"].values()
        ):
            config_path = (
                joint_path.parent
                / observation[
                    "config_path"
                ]
            )

            prepare_real_image_from_config(
                config_path,
                save=True,
            )

            if not correlated_noise_calibration_path(
                config_path
            ).is_file():
                build_correlated_noise_calibration(
                    config_path,
                    save=True,
                    overwrite=False,
                )

            # The workspace declares the production factorization, whose
            # settings are the defaults of this helper.
            ensure_vecchia_factorization_artifact(
                config_path
            )
