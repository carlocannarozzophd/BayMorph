"""Disk workspace for heterogeneous multi-observation validation cases."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from astropy.io import fits
from astropy.wcs import WCS

from baymorph.validation.workspace import validate_case_id
from baymorph.fitting.model_factories import ObservedModelFactory
from baymorph.fitting.multi_observation import (
    MultiObservationParameterLayout,
)
from baymorph.models.geometry import get_model_geometry
from baymorph.observation.model_parameter_transforms import (
    SkyModelParameterTransform,
)
from baymorph.pipeline.multi_observation_config import (
    build_multi_observation_parameter_layout,
)
from baymorph.simulation.psf import GaussianPSF
from baymorph.validation.multi_observation_truth import (
    MultiObservationGroundTruth,
)


def layout_config(
    truth: MultiObservationGroundTruth,
    *,
    parameter_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the configuration of the parameter layout of one joint case.

    ``parameter_config`` is its ``fit.multi_observation.parameters``, by default
    the recovery contract of :class:`MultiObservationValidationWorkspace`.
    """
    parameters = (
        MultiObservationValidationWorkspace._parameter_config(truth)
        if parameter_config is None
        else dict(parameter_config)
    )

    return {
        "observations": {
            observation_name: {"config_path": f"{observation_name}.yaml"}
            for observation_name in truth.observations
        },
        "fit": {
            "models": [truth.model_name],
            "multi_observation": {
                "parameter_frame": "sky",
                "parameters": parameters,
            },
        },
    }


@dataclass(frozen=True)
class MultiObservationValidationWorkspace:
    """Materialize one heterogeneous multi-observation validation case."""

    root: str | Path

    def __post_init__(self) -> None:
        root = Path(
            self.root
        )

        if root.exists() and not root.is_dir():
            raise ValueError(
                "Validation workspace root must be a directory."
            )

        # The files of a case hold absolute paths: a relative one, in a file of
        # its configs folder, would be read from the folder of the case.
        object.__setattr__(
            self,
            "root",
            root.resolve(),
        )

    def write_case(
        self,
        case_id: str,
        truth: MultiObservationGroundTruth,
        *,
        sampler: dict[str, Any] | None = None,
    ) -> Path:
        """Write synthetic FITS observations and joint validation configs.

        The noise of each observation is drawn with its own seed,
        ``metadata["seed"]``, or, when it has none, with the ``random_seed``
        of the truth plus the position of the observation among the
        observations, as the noise campaign numbers the seeds of one case.
        A case whose seeds are missing or repeated, or whose truth lies
        outside the priors of the recovery contract or holds a parameter that
        the contract does not have, is refused before any file is written.
        """
        case_id = self._validate_case_id(
            case_id
        )

        if truth.model_name != "single_sersic":
            raise ValueError(
                "Initial multi-observation validation supports "
                "only the single_sersic reference model."
            )

        case_dir = (
            self.root
            / case_id
        )
        input_dir = (
            case_dir
            / "input"
        )
        config_dir = (
            case_dir
            / "configs"
        )
        run_dir = (
            case_dir
            / "runs"
        )

        noise_seeds = self._noise_seeds(
            truth
        )
        parameter_config = self._parameter_config(
            truth
        )
        layout = build_multi_observation_parameter_layout(
            layout_config(
                truth,
                parameter_config=parameter_config,
            )
        )
        names = layout.parameter_set.names
        unknown = sorted(
            set(truth.parameters).difference(
                names
            )
        )

        if unknown:
            raise ValueError(
                f"The truth holds {', '.join(unknown)}, which the recovery "
                "contract does not have and the images would ignore. Its "
                f"parameters are {', '.join(names)}."
            )

        routed_parameters = layout.route(
            truth.parameters
        )

        input_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        config_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        run_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        geometry = get_model_geometry(
            truth.model_name
        )

        observation_config_paths = {}

        for name, observation_truth in truth.observations.items():
            metadata = dict(
                observation_truth.metadata
            )

            rotation_deg = float(
                metadata.get(
                    "rotation_deg",
                    0.0,
                )
            )

            crpix = metadata.get(
                "crpix"
            )

            if crpix is None:
                ny, nx = observation_truth.image_shape
                crpix = (
                    0.5 * (nx + 1),
                    0.5 * (ny + 1),
                )

            # The sky position of the reference pixel, as in the
            # preparation-free builder: the metadata crval when given,
            # otherwise the ra, dec of the truth.
            crval = metadata.get(
                "crval"
            )

            if crval is None:
                crval = (
                    truth.parameter("ra"),
                    truth.parameter("dec"),
                )

            wcs = self._make_wcs(
                ra=float(
                    crval[0]
                ),
                dec=float(
                    crval[1]
                ),
                pixel_scale_arcsec=(
                    observation_truth.pixel_scale
                ),
                rotation_deg=rotation_deg,
                crpix=(
                    float(crpix[0]),
                    float(crpix[1]),
                ),
            )

            transform = SkyModelParameterTransform(
                wcs=wcs,
                geometry=geometry,
            )

            detector_parameters = transform(
                routed_parameters[name]
            )

            psf_fwhm = float(
                observation_truth.psf_metadata[
                    "fwhm_pixels"
                ]
            )

            psf = GaussianPSF(
                fwhm=psf_fwhm
            )

            model = ObservedModelFactory(
                truth.model_name,
                background_model="constant",
                psf=psf,
            )(
                **detector_parameters,
            )

            noiseless = np.asarray(
                model.render(
                    shape=observation_truth.image_shape
                ),
                dtype=float,
            )

            noise_sigma = float(
                observation_truth.noise_metadata.get(
                    "sigma",
                    0.0,
                )
            )

            rng = np.random.default_rng(
                noise_seeds[name]
            )

            raw_background = float(
                observation_truth.metadata.get(
                    "raw_background",
                    0.0,
                )
            )

            image = (
                noiseless
                + raw_background
                + rng.normal(
                    loc=0.0,
                    scale=noise_sigma,
                    size=noiseless.shape,
                )
            )

            image_path = (
                input_dir
                / f"{name}.fits"
            )

            header = wcs.to_header()
            header["BUNIT"] = "adu"

            fits.writeto(
                image_path,
                image,
                header=header,
                overwrite=True,
            )

            target_x, target_y = (
                wcs.world_to_pixel_values(
                    truth.parameter(
                        "ra"
                    ),
                    truth.parameter(
                        "dec"
                    ),
                )
            )

            config = {
                "object": {
                    "name": (
                        f"{case_id}_{name}"
                    ),
                },
                "data": {
                    "image_path": str(
                        image_path
                    ),
                    "target_position": {
                        "x": float(
                            target_x
                        ),
                        "y": float(
                            target_y
                        ),
                    },
                    "cutout": {
                        "mode": "fixed",
                        "size": int(
                            min(
                                observation_truth.image_shape
                            )
                        ),
                        "sky_margin": 5.0,
                    },
                },
                "outputs": {
                    "root": str(
                        run_dir
                        / name
                    ),
                    "overwrite": True,
                },
                "preparation": {
                    "background": {
                        "box_size": 20,
                        "filter_size": 3,
                    },
                    "noise": {},
                    "detection": {
                        "n_sigma": 3.0,
                        "n_pixels": 20,
                        "n_levels": 32,
                    },
                },
                "psf": {
                    "type": "gaussian",
                    "gaussian": {
                        "fwhm": psf_fwhm,
                    },
                },
                "fit": {
                    "models": [
                        truth.model_name
                    ],
                    # The simulated noise is white and Gaussian, so the
                    # source variance of AD-047 is absent.
                    "likelihood": {
                        "type": "correlated_gaussian",
                        "effective_gain": {
                            "source": "absent",
                        },
                    },
                },
            }

            config_path = (
                config_dir
                / f"{name}.yaml"
            )

            with config_path.open(
                "w"
            ) as stream:
                yaml.safe_dump(
                    config,
                    stream,
                    sort_keys=False,
                )

            observation_config_paths[
                name
            ] = config_path

        if sampler is None:
            sampler_config = {
                "name": "dynesty",
                "mode": "static",
                "init": {
                    "nlive": 150,
                    "sample": "auto",
                },
                "run": {
                    "dlogz": 0.3,
                },
            }
        else:
            sampler_config = dict(
                sampler
            )

        joint_config = {
            "observations": {
                name: {
                    "config_path": str(
                        path.relative_to(
                            case_dir
                        )
                    ),
                }
                for name, path
                in observation_config_paths.items()
            },
            "fit": {
                "models": [
                    truth.model_name
                ],
                "sampler": sampler_config,
                "multi_observation": {
                    "parameter_frame": "sky",
                    "parameters": parameter_config,
                },
            },
        }

        joint_path = (
            case_dir
            / "joint.yaml"
        )

        with joint_path.open(
            "w"
        ) as stream:
            yaml.safe_dump(
                joint_config,
                stream,
                sort_keys=False,
            )

        return joint_path

    @staticmethod
    def _noise_seeds(
        truth: MultiObservationGroundTruth,
    ) -> dict[str, Any]:
        """Return one distinct noise seed per observation.

        An observation keeps its own ``metadata["seed"]``; one without it
        takes ``truth.random_seed`` plus its position among the
        observations. The joint likelihood treats the observations as
        conditionally independent, so two of them never share a seed, and
        a validation case is reproducible, so every observation has one.
        """
        seeds = {}

        for offset, (name, observation_truth) in enumerate(
            truth.observations.items()
        ):
            seed = observation_truth.metadata.get("seed")

            if seed is None:
                if truth.random_seed is None:
                    raise ValueError(
                        f"Observation {name!r} has no noise seed and the truth "
                        "has no random_seed, so its noise would not be "
                        "reproducible: set metadata['seed'] of the observation "
                        "or the random_seed of the truth."
                    )

                seed = truth.random_seed + offset

            seeds[name] = seed

        if len(set(seeds.values())) != len(seeds):
            raise ValueError(
                f"The observations share a noise seed ({seeds}), so they would "
                "share one noise realization, while the joint likelihood treats "
                "them as conditionally independent: give each observation its "
                "own metadata['seed']."
            )

        return seeds

    @staticmethod
    def _parameter_config(
        truth: MultiObservationGroundTruth,
    ) -> dict[str, Any]:
        """Build the initial joint recovery prior contract.

        The position angle is axial, so its prior covers one period, from
        -pi/2 to pi/2 radians, as the packaged priors of ``theta`` do. A
        truth outside one of the priors is refused, naming the parameter,
        its value and the bounds: the posterior could not contain it.
        """
        observations = tuple(
            truth.observations
        )
        global_name = MultiObservationParameterLayout.global_name

        def uniform(
            lower,
            upper,
        ):
            return {
                "type": "uniform",
                "lower": float(lower),
                "upper": float(upper),
            }

        parameters = {
            "flux": {
                "coupling": "independent",
                "priors": {
                    name: uniform(
                        0.5
                        * truth.parameter(
                            global_name("flux", name)
                        ),
                        1.5
                        * truth.parameter(
                            global_name("flux", name)
                        ),
                    )
                    for name in observations
                },
            },
            "re_arcsec": {
                "coupling": "shared",
                "prior": uniform(
                    0.5
                    * truth.parameter(
                        "re_arcsec"
                    ),
                    1.5
                    * truth.parameter(
                        "re_arcsec"
                    ),
                ),
            },
            "n": {
                "coupling": "shared",
                "prior": uniform(
                    0.8,
                    4.0,
                ),
            },
            "q": {
                "coupling": "shared",
                "prior": uniform(
                    0.3,
                    1.0,
                ),
            },
            "position_angle": {
                "coupling": "shared",
                "prior": uniform(
                    -0.5 * np.pi,
                    0.5 * np.pi,
                ),
            },
            "ra": {
                "coupling": "shared",
                "prior": uniform(
                    truth.parameter(
                        "ra"
                    )
                    - 1.0 / 3600.0,
                    truth.parameter(
                        "ra"
                    )
                    + 1.0 / 3600.0,
                ),
            },
            "dec": {
                "coupling": "shared",
                "prior": uniform(
                    truth.parameter(
                        "dec"
                    )
                    - 1.0 / 3600.0,
                    truth.parameter(
                        "dec"
                    )
                    + 1.0 / 3600.0,
                ),
            },
            "background_level": {
                "coupling": "independent",
                "priors": {
                    name: uniform(
                        truth.parameter(
                            global_name("background_level", name)
                        )
                        - 20.0,
                        truth.parameter(
                            global_name("background_level", name)
                        )
                        + 20.0,
                    )
                    for name in observations
                },
            },
        }

        MultiObservationValidationWorkspace._require_truth_inside_priors(
            truth,
            parameters,
        )

        return parameters

    @staticmethod
    def _require_truth_inside_priors(
        truth: MultiObservationGroundTruth,
        parameters: dict[str, Any],
    ) -> None:
        """Refuse a truth that lies outside its uniform prior in the contract.

        The posterior of a case cannot contain a truth outside the support of
        its prior, so its recovery would fail for a reason that lies in the
        validation prior, not in the fit.
        """
        for name, specification in parameters.items():
            if specification["coupling"] == "independent":
                priors = {
                    MultiObservationParameterLayout.global_name(
                        name, observation
                    ): prior
                    for observation, prior in specification["priors"].items()
                }
            else:
                priors = {name: specification["prior"]}

            for key, prior in priors.items():
                value = truth.parameter(key)
                lower, upper = prior["lower"], prior["upper"]

                if not lower <= value <= upper:
                    raise ValueError(
                        f"The truth of {key}, {value!r}, lies outside its "
                        f"validation prior, uniform from {lower!r} to {upper!r}, "
                        "so the posterior of the case could not contain it: "
                        "choose a truth inside the prior."
                    )

    @staticmethod
    def _make_wcs(
        *,
        ra: float,
        dec: float,
        pixel_scale_arcsec: float,
        rotation_deg: float,
        crpix: tuple[float, float],
    ) -> WCS:
        """Build one synthetic celestial WCS."""
        angle = np.deg2rad(
            rotation_deg
        )
        scale = (
            pixel_scale_arcsec
            / 3600.0
        )

        rotation = np.array(
            [
                [
                    np.cos(angle),
                    -np.sin(angle),
                ],
                [
                    np.sin(angle),
                    np.cos(angle),
                ],
            ]
        )

        reflection = np.array(
            [
                [-1.0, 0.0],
                [0.0, 1.0],
            ]
        )

        wcs = WCS(
            naxis=2
        )
        wcs.wcs.crpix = list(
            crpix
        )
        wcs.wcs.crval = [
            ra,
            dec,
        ]
        wcs.wcs.ctype = [
            "RA---TAN",
            "DEC--TAN",
        ]
        wcs.wcs.cunit = [
            "deg",
            "deg",
        ]
        wcs.wcs.cd = (
            scale
            * rotation
            @ reflection
        )

        return wcs

    _validate_case_id = staticmethod(validate_case_id)
