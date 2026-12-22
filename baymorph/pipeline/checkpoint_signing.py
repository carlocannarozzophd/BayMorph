"""Shared checkpoint-signature machinery for BayMorph fitting backends.

A checkpoint (or its resume-target file) must never be trusted unless it is
signed with the exact scientific problem it was produced for: parameters and
priors, prepared inputs, mask, PSF, likelihood, and sampler settings. This
module owns the canonical, backend-neutral pieces of that contract:

- deterministic signature-value canonicalization for arbitrary Python and
  NumPy state (:func:`checkpoint_signature_value` and friends);
- the SHA-256 digest of strict canonical JSON
  (:func:`canonical_json_sha256`), shared by every signature and completion
  marker of both fit workflows;
- the ``<checkpoint>.target.json`` signature beside the checkpoint of Nautilus,
  whose format does not name the problem that produced it
  (:func:`resolve_json_signed_checkpoint`), for both single-observation and
  multi-observation fits;
- the resolution of the path of that checkpoint in the sampler configuration
  (:func:`prepare_signed_sampler_checkpoint`).

Backend- and target-specific signature payloads (what exactly gets hashed
for one real fit vs. one multi-observation joint fit) and signature schemas
remain the responsibility of their own pipeline modules.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import os
import sys
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def write_json_atomic(
    path: Path,
    payload: Mapping[str, Any],
) -> None:
    """Write one JSON document atomically in its destination directory."""
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.tmp"
    )

    try:
        with temporary.open(
            "w",
            encoding="utf-8",
        ) as stream:
            json.dump(
                payload,
                stream,
                allow_nan=False,
                indent=2,
                sort_keys=True,
            )
            stream.write(
                "\n"
            )
            stream.flush()
            os.fsync(
                stream.fileno()
            )

        os.replace(
            temporary,
            path,
        )
    finally:
        temporary.unlink(
            missing_ok=True
        )


def qualified_class_name(
    value,
) -> str:
    """Return a stable module-qualified class name."""
    value_type = type(
        value
    )

    return (
        f"{value_type.__module__}."
        f"{value_type.__qualname__}"
    )


def checkpoint_array_signature(
    value,
) -> dict[str, Any]:
    """Return a canonical signature for one numerical array."""
    array = np.ascontiguousarray(
        np.asarray(
            value
        )
    )

    if array.dtype.hasobject:
        raise TypeError(
            "Checkpoint signatures do not support object arrays."
        )

    return {
        "dtype": array.dtype.str,
        "shape": list(
            array.shape
        ),
        "sha256": hashlib.sha256(
            array.tobytes(
                order="C"
            )
        ).hexdigest(),
    }


def checkpoint_signature_value(
    value,
):
    """Convert one value into strict canonical signature metadata."""
    if value is None:
        return None

    if isinstance(
        value,
        np.ndarray,
    ):
        return {
            "__array__": checkpoint_array_signature(
                value
            )
        }

    if isinstance(
        value,
        np.generic,
    ):
        return checkpoint_signature_value(
            value.item()
        )

    if isinstance(
        value,
        Path,
    ):
        return {
            "__path__": str(
                value
            )
        }

    if isinstance(
        value,
        bool,
    ):
        return value

    if isinstance(
        value,
        int,
    ):
        return value

    if isinstance(
        value,
        float,
    ):
        if not np.isfinite(
            value
        ):
            raise ValueError(
                "Checkpoint signature scalars must be finite."
            )

        return value

    if isinstance(
        value,
        str,
    ):
        return value

    if isinstance(
        value,
        bytes,
    ):
        return {
            "__bytes_sha256__": hashlib.sha256(
                value
            ).hexdigest()
        }

    if isinstance(
        value,
        dict,
    ):
        if not all(
            isinstance(
                key,
                str,
            )
            for key in value
        ):
            raise TypeError(
                "Checkpoint signature mappings require string keys."
            )

        return {
            key: checkpoint_signature_value(
                value[
                    key
                ]
            )
            for key in sorted(
                value
            )
        }

    if isinstance(
        value,
        (list, tuple),
    ):
        return [
            checkpoint_signature_value(
                item
            )
            for item in value
        ]

    raise TypeError(
        "Unsupported checkpoint-signature value "
        f"{qualified_class_name(value)!r}."
    )


def prior_checkpoint_signature(
    prior,
) -> dict[str, Any]:
    """Return the complete canonical state of one active prior."""
    if dataclasses.is_dataclass(
        prior
    ):
        state = {
            field.name: getattr(
                prior,
                field.name,
            )
            for field in dataclasses.fields(
                prior
            )
        }
    else:
        try:
            state = dict(
                vars(
                    prior
                )
            )
        except TypeError as exc:
            raise TypeError(
                "Checkpointing requires priors with canonical "
                "dataclass fields or instance state."
            ) from exc

    return {
        "class": qualified_class_name(
            prior
        ),
        "state": checkpoint_signature_value(
            state
        ),
    }


def runtime_psf_checkpoint_signature(
    psf,
) -> dict[str, Any] | None:
    """Return the effective numerical state of the runtime PSF."""
    if psf is None:
        return None

    if isinstance(
        psf,
        np.ndarray,
    ):
        return {
            "class": qualified_class_name(
                psf
            ),
            "array": checkpoint_array_signature(
                psf
            ),
        }

    try:
        candidate_array = np.asarray(
            psf
        )
    except (
        TypeError,
        ValueError,
    ):
        candidate_array = None

    if (
        candidate_array is not None
        and candidate_array.ndim > 0
        and not candidate_array.dtype.hasobject
    ):
        return {
            "class": qualified_class_name(
                psf
            ),
            "array": checkpoint_array_signature(
                candidate_array
            ),
        }

    if dataclasses.is_dataclass(
        psf
    ):
        state = {
            field.name: getattr(
                psf,
                field.name,
            )
            for field in dataclasses.fields(
                psf
            )
        }
    else:
        try:
            state = dict(
                vars(
                    psf
                )
            )
        except TypeError:
            state = None

        if state is None:
            slots = getattr(
                type(
                    psf
                ),
                "__slots__",
                (),
            )

            if isinstance(
                slots,
                str,
            ):
                slots = (
                    slots,
                )

            state = {
                name: getattr(
                    psf,
                    name,
                )
                for name in slots
                if not name.startswith(
                    "__"
                )
                and hasattr(
                    psf,
                    name,
                )
            }

    return {
        "class": qualified_class_name(
            psf
        ),
        "state": checkpoint_signature_value(
            state
        ),
    }


def baymorph_source_signature() -> dict[str, Any]:
    """Hash the installed BayMorph Python source tree."""
    package_root = Path(
        __file__
    ).resolve().parents[
        1
    ]

    source_paths = sorted(
        package_root.rglob(
            "*.py"
        ),
        key=lambda path: path.relative_to(
            package_root
        ).as_posix(),
    )

    if not source_paths:
        raise RuntimeError(
            "No BayMorph Python sources were found for "
            "checkpoint fingerprinting."
        )

    digest = hashlib.sha256()

    for source_path in source_paths:
        relative = source_path.relative_to(
            package_root
        ).as_posix().encode(
            "utf-8"
        )
        contents = source_path.read_bytes()

        digest.update(
            len(
                relative
            ).to_bytes(
                8,
                "big",
            )
        )
        digest.update(
            relative
        )
        digest.update(
            len(
                contents
            ).to_bytes(
                8,
                "big",
            )
        )
        digest.update(
            contents
        )

    return {
        "algorithm": "sha256",
        "file_count": len(
            source_paths
        ),
        "digest": digest.hexdigest(),
    }


def checkpoint_runtime_versions() -> dict[str, Any]:
    """Return conservative numerical-runtime version metadata."""
    versions: dict[str, Any] = {
        "python": (
            f"{sys.version_info.major}."
            f"{sys.version_info.minor}."
            f"{sys.version_info.micro}"
        ),
    }

    for distribution in (
        "baymorph",
        "numpy",
        "scipy",
        "astropy",
        "photutils",
    ):
        try:
            versions[
                distribution
            ] = importlib.metadata.version(
                distribution
            )
        except importlib.metadata.PackageNotFoundError:
            versions[
                distribution
            ] = None

    return versions


def canonical_json_sha256(
    value: Any,
) -> str:
    """Return the SHA-256 digest of strict canonical JSON.

    Keys are sorted, separators carry no whitespace, the output is ASCII and
    non-finite numbers are rejected, so equal values always serialize to the
    same bytes. Every checkpoint signature and fit completion marker hashes
    through this function, so changing its serialization would invalidate
    all of them.

    Parameters
    ----------
    value : Any
        JSON-compatible value, typically canonicalized first with
        :func:`checkpoint_signature_value`.

    Returns
    -------
    str
        Hexadecimal SHA-256 digest of the UTF-8 serialization.
    """
    canonical = json.dumps(
        value,
        sort_keys=True,
        separators=(
            ",",
            ":",
        ),
        ensure_ascii=True,
        allow_nan=False,
    )

    return hashlib.sha256(
        canonical.encode(
            "utf-8"
        )
    ).hexdigest()


def _signed_sampler_settings(
    sampler_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the sampler settings that a checkpoint is signed with.

    Three settings do not change what the sampler computes and are left out:
    the display of the progress, the place of the checkpoint, so that a run
    directory can be moved, and whether an existing checkpoint is resumed. The
    number of processes stays, because a seed repeats a Nautilus fit only with
    the same number.
    """
    signed = dict(sampler_config)

    for section, left_out in (
        ("execution", {"progress"}),
        ("init", {"filepath", "resume"}),
    ):
        signed[section] = {
            key: value
            for key, value in dict(signed.get(section) or {}).items()
            if key not in left_out
        }

    return signed


def resolve_json_signed_checkpoint(
    *,
    checkpoint_path: Path,
    schema: str,
    problem_signature: str,
    runtime_sampler_config: Mapping[str, Any],
    resume_requested: bool,
) -> None:
    """Validate or create the ``<checkpoint>.target.json`` signature.

    Parameters
    ----------
    checkpoint_path : Path
        Resolved path to the checkpoint of Nautilus.
    schema : str
        Schema tag recorded in the signature payload, to keep signatures of
        different kinds of fit from ever being compared as if they were the
        same contract.
    problem_signature : str
        Strict signature of the scientific posterior target, as computed by
        the caller (for example ``_real_fit_problem_signature`` or a
        multi-observation equivalent).
    runtime_sampler_config : mapping
        The resolved sampler configuration, signed without the settings that
        change no result (:func:`_signed_sampler_settings`), so that a change
        of the others invalidates a stale checkpoint.
    resume_requested : bool
        Whether the caller declared intent to resume from an existing
        checkpoint at this path.

    Raises
    ------
    FileExistsError
        If the checkpoint exists and `resume_requested` is False.
    RuntimeError
        If the checkpoint exists without a signature, or with that of another
        scientific problem.
    """
    signature_path = checkpoint_path.with_suffix(
        checkpoint_path.suffix
        + ".target.json"
    )
    signature_payload = {
        "schema": schema,
        "problem_signature": problem_signature,
        "sampler": checkpoint_signature_value(
            _signed_sampler_settings(
                runtime_sampler_config
            )
        ),
    }
    expected = {
        "schema_version": 1,
        "signature": (
            "sha256:"
            + canonical_json_sha256(
                signature_payload
            )
        ),
        "target": signature_payload,
    }

    if not checkpoint_path.exists():
        # A signature left alone, by a run stopped before the sampler wrote
        # its first checkpoint, protects nothing and is replaced.
        checkpoint_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        write_json_atomic(
            signature_path,
            expected,
        )

        return

    if not resume_requested:
        raise FileExistsError(
            "A Nautilus checkpoint already exists while resume=false: "
            f"{checkpoint_path}"
        )

    if not signature_path.is_file():
        raise RuntimeError(
            "Nautilus checkpoint has no BayMorph target signature: "
            f"{signature_path}"
        )

    with signature_path.open(
        "r",
        encoding="utf-8",
    ) as stream:
        recorded = json.load(
            stream
        )

    if recorded != expected:
        raise RuntimeError(
            "Nautilus checkpoint does not match the current scientific "
            f"problem: {checkpoint_path}"
        )


def prepare_signed_sampler_checkpoint(
    sampler_config: Mapping[str, Any],
    *,
    schemas: Mapping[str, str],
    checkpoint_directory: str | Path | None,
    problem_signature: Callable[[], str],
) -> Mapping[str, Any]:
    """Resolve and authenticate the checkpoint of one model fit.

    Only Nautilus keeps a checkpoint that a fit can resume, at
    ``init.filepath``: Dynesty keeps none, and the configuration refuses the
    ``run.resume_state_path`` of pocoMC. The checkpoint does not record which
    scientific problem produced it, so whenever such a path is declared the
    sibling ``.target.json`` signature is validated or created with
    :func:`resolve_json_signed_checkpoint`, and BayMorph never resumes a
    checkpoint of another problem. A path declared as ``auto`` resolves
    inside the model output directory.

    Parameters
    ----------
    sampler_config : mapping
        Resolved sampler configuration of one model fit.
    schemas : mapping of str to str
        Signature schema of each checkpointing backend, owned by the calling
        workflow so that single-observation and joint signatures are never
        compared as if they were the same contract.
    checkpoint_directory : str, Path or None
        Pipeline-managed output directory of the model, required by an
        ``auto`` path.
    problem_signature : callable
        Returns the strict signature of the scientific problem. It is called
        only when a checkpoint path is declared.

    Returns
    -------
    mapping
        ``sampler_config`` itself for a backend without a checkpoint;
        otherwise a copy, with the resolved checkpoint path when one is
        declared.

    Raises
    ------
    ValueError
        If an ``auto`` path is declared without a checkpoint directory.
    """
    if str(sampler_config.get("name", "")).strip().lower() != "nautilus":
        return sampler_config

    runtime_config = deepcopy(dict(sampler_config))
    init = runtime_config["init"] = dict(runtime_config.get("init", {}))
    configured_path = init.get("filepath")

    if configured_path is None:
        return runtime_config

    if str(configured_path).strip().lower() == "auto":
        if checkpoint_directory is None:
            raise ValueError(
                "Nautilus filepath='auto' requires a pipeline-managed model "
                "output directory."
            )

        configured_path = Path(checkpoint_directory) / "nautilus_checkpoint.hdf5"

    # Nautilus writes the checkpoint where its signature is, also for a path
    # that starts with "~".
    checkpoint_path = Path(configured_path).expanduser().resolve()
    init["filepath"] = str(checkpoint_path)

    resolve_json_signed_checkpoint(
        checkpoint_path=checkpoint_path,
        schema=schemas["nautilus"],
        problem_signature=problem_signature(),
        runtime_sampler_config=runtime_config,
        resume_requested=bool(init.get("resume", True)),
    )

    return runtime_config
