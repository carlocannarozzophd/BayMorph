"""Synthetic-observation pipeline workflow."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from baymorph.pipeline.config import (
    load_resolved_config,
    resolve_config,
)
from baymorph.pipeline.outputs import (
    make_output_tree,
    pipeline_paths,
    save_resolved_config,
    simulation_truth_path,
)
from baymorph.pipeline.psf_construction import (
    save_simulated_psf_products,
)
from baymorph.simulation import (
    SyntheticObservation,
    make_observation_from_config,
)


def _simulation_psf_config(
    config: dict[str, Any],
) -> dict[str, Any] | None:
    """Return the configured simulated PSF definition.

    Parameters
    ----------
    config : dict
        Resolved BayMorph configuration.

    Returns
    -------
    dict or None
        Simulated PSF configuration, or None when no PSF is configured.
    """
    simulation_cfg = config.get(
        "simulation",
        {},
    )

    psf_cfg = simulation_cfg.get(
        "psf",
    )

    return psf_cfg


def _validate_simulation_psf(
    config: dict[str, Any],
) -> None:
    """Refuse a simulated PSF that the simulation cannot render.

    The simulation convolves with a Gaussian PSF of ``simulation.psf.fwhm``,
    whatever else the section declares, so another ``type`` would leave an
    image convolved with a Gaussian beside a truth that names another PSF.
    The section is checked before anything is generated or written.

    Parameters
    ----------
    config : dict
        Resolved BayMorph configuration.

    Raises
    ------
    TypeError
        If ``simulation.psf`` is not a mapping.
    ValueError
        If its ``type`` is not ``gaussian``, if its ``fwhm`` is not a finite
        positive number, or if its ``size`` is not a positive odd integer.
    """
    psf_cfg = _simulation_psf_config(
        config
    )

    if psf_cfg is None:
        return

    if not isinstance(
        psf_cfg,
        Mapping,
    ):
        raise TypeError(
            "simulation.psf must be a mapping, or be omitted for an image "
            "without PSF."
        )

    psf_type = psf_cfg.get(
        "type",
        "gaussian",
    )

    if psf_type != "gaussian":
        raise ValueError(
            "simulation.psf.type must be 'gaussian', the only PSF that the "
            f"simulation renders; got {psf_type!r}. Nothing was written."
        )

    fwhm = psf_cfg.get(
        "fwhm"
    )

    try:
        fwhm_value = float(
            fwhm
        )
    except (TypeError, ValueError):
        fwhm_value = math.nan

    if (
        isinstance(fwhm, bool)
        or not math.isfinite(fwhm_value)
        or fwhm_value <= 0.0
    ):
        raise ValueError(
            "simulation.psf.fwhm must be a finite positive number of pixels; "
            f"got {fwhm!r}. Nothing was written."
        )

    if "size" not in psf_cfg:
        return

    size = psf_cfg["size"]

    try:
        size_value = int(
            size
        )
    except (TypeError, ValueError):
        size_value = 0

    if (
        isinstance(size, bool)
        or size_value <= 0
        or size_value % 2 == 0
    ):
        raise ValueError(
            "simulation.psf.size must be a positive odd number of pixels; "
            f"got {size!r}. Nothing was written."
        )


def _simulation_output_paths(
    config: dict[str, Any],
) -> list[Path]:
    """Return the files that a simulation writes, the truth last.

    Parameters
    ----------
    config : dict
        Resolved BayMorph configuration.

    Returns
    -------
    list of pathlib.Path
        The image; when a PSF is simulated, the PSF, its diagnostic figure
        and its metadata; the resolved configuration of the run and the
        truth.
    """
    paths = pipeline_paths(
        config
    )

    outputs = [
        Path(
            config["data"]["image_path"]
        ).expanduser()
    ]

    if _simulation_psf_config(config) is not None:
        # The files of save_simulated_psf_products, in the order it writes
        # them.
        outputs.extend(
            [
                paths["psf"]["psf_fits"],
                paths["psf"]["diagnostic_figure"],
                paths["psf"]["metadata"],
            ]
        )

    outputs.extend(
        [
            paths["config_resolved"],
            paths["truth"]["truth_json"],
        ]
    )

    return outputs


def _require_simulation_outputs_writable(
    config: dict[str, Any],
) -> None:
    """Refuse to replace existing products unless overwrite is allowed.

    Parameters
    ----------
    config : dict
        Resolved BayMorph configuration.

    Raises
    ------
    FileExistsError
        If ``outputs.overwrite`` is false and a file that the simulation
        writes exists already.
    """
    if bool(
        config["outputs"].get(
            "overwrite",
            False,
        )
    ):
        return

    existing = [
        path
        for path in _simulation_output_paths(config)
        if path.exists()
    ]

    if existing:
        raise FileExistsError(
            "The simulation would replace existing products and "
            "outputs.overwrite is false: "
            + ", ".join(str(path) for path in existing)
            + ". Write it under a new object.name and data.image_path, or set "
            "outputs.overwrite: true. Nothing was written."
        )


def _is_saved_simulation(
    config: dict[str, Any],
    observation: SyntheticObservation,
) -> bool:
    """Return whether the saved files are those of this observation.

    Every file must exist, and the image, pixel by pixel, and the truth must be
    those that this observation would write. Without a seed the noise is drawn
    anew, so the observation differs from the saved one.

    Parameters
    ----------
    config : dict
        Resolved BayMorph configuration.
    observation : SyntheticObservation
        Observation that this configuration simulates.

    Returns
    -------
    bool
        Whether the files can be kept as they are.
    """
    outputs = _simulation_output_paths(config)

    if not all(path.exists() for path in outputs):
        return False

    image_path, truth_path = outputs[0], outputs[-1]
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    expected = json.loads(json.dumps(_simulation_truth_payload(observation, config)))

    return truth == expected and np.array_equal(
        fits.getdata(image_path), observation.image
    )


def _simulation_noise_config(
    config: dict[str, Any],
) -> dict[str, Any]:
    """Return normalized simulation-noise configuration.

    Parameters
    ----------
    config : dict
        Resolved BayMorph configuration.

    Returns
    -------
    dict
        Noise configuration using the keys expected by the simulation
        backend.
    """
    simulation_cfg = config.get(
        "simulation",
        {},
    )

    nested_noise = simulation_cfg.get(
        "noise",
        {},
    )

    return {
        "sky": float(
            nested_noise.get(
                "sky",
                0.0,
            )
        ),
        "poisson_noise": bool(
            nested_noise.get(
                "poisson_noise",
                True,
            )
        ),
        "read_noise_sigma": nested_noise.get(
            "read_noise",
        ),
    }


def _normalized_simulation_config(
    config: dict[str, Any],
) -> dict[str, Any]:
    """Return a simulation configuration accepted by the backend.

    The nested ``simulation.noise`` and ``simulation.psf`` sections are the
    only supported configuration surface; the flat keys consumed by the
    simulation backend are derived from them.

    Parameters
    ----------
    config : dict
        Resolved BayMorph configuration.

    Returns
    -------
    dict
        Shallow copy of the configuration with normalized simulation keys.
    """
    normalized = dict(
        config
    )

    simulation_cfg = dict(
        config["simulation"]
    )

    noise_cfg = _simulation_noise_config(
        config
    )

    psf_cfg = _simulation_psf_config(
        config
    )

    simulation_cfg["sky"] = noise_cfg["sky"]
    simulation_cfg["poisson_noise"] = noise_cfg["poisson_noise"]
    simulation_cfg["read_noise_sigma"] = noise_cfg[
        "read_noise_sigma"
    ]

    simulation_cfg["psf_fwhm"] = (
        None
        if psf_cfg is None
        else float(
            psf_cfg["fwhm"]
        )
    )

    normalized["simulation"] = simulation_cfg

    return normalized


def _simulation_truth_payload(
    observation: SyntheticObservation,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Build the JSON-serializable simulation truth payload.

    Parameters
    ----------
    observation : SyntheticObservation
        Generated synthetic observation.
    config : dict
        Resolved BayMorph configuration.

    Returns
    -------
    dict
        Simulation truth and generation metadata.
    """
    simulation_cfg = config["simulation"]
    psf_cfg = _simulation_psf_config(
        config
    )
    noise_cfg = _simulation_noise_config(
        config
    )

    return {
        "shape": [
            int(value)
            for value in observation.shape
        ],
        "seed": simulation_cfg.get(
            "seed"
        ),
        "truth": {
            key: float(value)
            for key, value in observation.truth.items()
        },
        "psf": psf_cfg,
        "noise": noise_cfg,
    }


def save_simulation_products(
    config: dict[str, Any],
    observation: SyntheticObservation,
) -> None:
    """Save a synthetic observation and its associated products.

    Parameters
    ----------
    config : dict
        Resolved BayMorph configuration.
    observation : SyntheticObservation
        Generated synthetic observation.

    Returns
    -------
    None
        Products are written to the configured output tree.

    Raises
    ------
    FileExistsError
        If ``outputs.overwrite`` is false and a product exists already.
    TypeError, ValueError
        If ``simulation.psf`` declares a PSF that the simulation cannot
        render.

    Notes
    -----
    Every check runs before the first file is written. The truth is written
    last, and under ``outputs.overwrite: true`` the truth of an earlier
    simulation is removed first, so a run stopped on the way leaves no truth
    beside products that it does not describe.
    """
    _validate_simulation_psf(
        config
    )

    _require_simulation_outputs_writable(
        config
    )

    make_output_tree(
        config
    )

    overwrite = bool(
        config["outputs"].get(
            "overwrite",
            False,
        )
    )

    truth_path = simulation_truth_path(
        config
    )

    if truth_path.exists():
        truth_path.unlink()

    image_path = Path(
        config["data"]["image_path"]
    ).expanduser()

    image_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    observation.to_fits(
        image_path,
        overwrite=overwrite,
    )

    psf_cfg = _simulation_psf_config(
        config
    )

    if (
        observation.has_psf
        and psf_cfg is not None
    ):
        kernel_size = int(
            psf_cfg.get(
                "size",
                observation.psf_kernel.shape[0],
            )
        )

        save_simulated_psf_products(
            config,
            fwhm=float(
                psf_cfg["fwhm"]
            ),
            size=kernel_size,
        )

    save_resolved_config(
        config
    )

    truth_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    truth_payload = _simulation_truth_payload(
        observation,
        config,
    )

    with truth_path.open(
        "w",
    ) as stream:
        json.dump(
            truth_payload,
            stream,
            indent=2,
        )


def run_simulation_from_config(
    config: str | Path | dict[str, Any],
) -> SyntheticObservation:
    """Generate and save a synthetic BayMorph observation.

    With ``outputs.overwrite`` false an analysis can be run again: when the
    configuration gives again the image and the truth already saved, which
    needs a ``simulation.seed``, their files are kept as they are.

    Parameters
    ----------
    config : dict, str, or pathlib.Path
        User configuration dictionary or path to a YAML configuration file.

    Returns
    -------
    SyntheticObservation
        Generated synthetic observation, including intrinsic, convolved,
        sky-added, and final noisy images.

    Raises
    ------
    FileExistsError
        If ``outputs.overwrite`` is false and a product exists already, unless
        the saved simulation is the one that this configuration makes.
    TypeError, ValueError
        If ``simulation.psf`` declares a PSF that the simulation cannot
        render. It is checked before the observation is generated.
    """
    if isinstance(
        config,
        (str, Path),
    ):
        resolved = load_resolved_config(
            config
        )
    else:
        resolved = resolve_config(
            config
        )

    _validate_simulation_psf(
        resolved
    )

    observation = make_observation_from_config(
        _normalized_simulation_config(
            resolved
        )
    )

    overwrite = bool(
        resolved["outputs"].get(
            "overwrite",
            False,
        )
    )

    # Files that hold another simulation are refused, not replaced, when they
    # are saved.
    if overwrite or not _is_saved_simulation(
        resolved,
        observation,
    ):
        save_simulation_products(
            resolved,
            observation,
        )

    return observation
