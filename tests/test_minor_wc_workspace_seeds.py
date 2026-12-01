"""Each observation of a workspace case gets its own noise realization.

``MultiObservationValidationWorkspace.write_case`` drew the noise of every
observation without a seed of its own from ``truth.random_seed``, so all the
observations got the same standard-normal stream (two bands of equal shape:
correlation 1 between their noise fields), while the joint likelihood treats
them as conditionally independent; with no seed at all the noise was not
reproducible. An observation without a seed now takes ``random_seed`` plus
its position among the observations, as the noise campaign numbers the seeds
of one case; explicit seeds are kept; a case with a missing or repeated seed
is refused before any file is written.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from baymorph.validation import (
    MultiObservationGroundTruth,
    MultiObservationValidationWorkspace,
    ObservationTruth,
)

SIGMAS = {"g": 8.0, "r": 11.0}
SHAPE = (61, 61)


def _truth(seeds: dict, random_seed: int | None) -> MultiObservationGroundTruth:
    observations = {}

    for name, seed in seeds.items():
        metadata = {"crpix": (31.0, 31.0), "raw_background": 100.0}

        if seed is not None:
            metadata["seed"] = seed

        observations[name] = ObservationTruth(
            image_shape=SHAPE,
            pixel_scale=0.2,
            psf_metadata={"fwhm_pixels": 2.0},
            noise_metadata={"sigma": SIGMAS[name]},
            metadata=metadata,
        )

    return MultiObservationGroundTruth(
        model_name="single_sersic",
        parameters={
            "flux__g": 900.0,
            "flux__r": 1200.0,
            "re_arcsec": 1.2,
            "n": 2.0,
            "q": 0.65,
            "position_angle": 0.35,
            "ra": 150.0,
            "dec": 30.0,
            "background_level__g": 0.0,
            "background_level__r": 0.0,
        },
        observations=observations,
        random_seed=random_seed,
    )


def _noise(truth: MultiObservationGroundTruth, root: Path) -> dict[str, np.ndarray]:
    """Return the noise field of each observation: noisy minus noiseless."""
    noiseless = dataclasses.replace(
        truth,
        observations={
            name: dataclasses.replace(observation, noise_metadata={"sigma": 0.0})
            for name, observation in truth.observations.items()
        },
    )
    MultiObservationValidationWorkspace(root / "noisy").write_case("case", truth)
    MultiObservationValidationWorkspace(root / "clean").write_case("case", noiseless)

    return {
        name: fits.getdata(root / "noisy" / "case" / "input" / f"{name}.fits")
        - fits.getdata(root / "clean" / "case" / "input" / f"{name}.fits")
        for name in truth.observations
    }


def _draws(seed: int, sigma: float) -> np.ndarray:
    return np.random.default_rng(seed).normal(loc=0.0, scale=sigma, size=SHAPE)


def test_observations_without_a_seed_get_their_own_realizations(
    tmp_path: Path,
) -> None:
    noise = _noise(_truth({"g": None, "r": None}, 42), tmp_path)

    correlation = np.corrcoef(noise["g"].ravel(), noise["r"].ravel())[0, 1]

    assert abs(correlation) < 0.1
    np.testing.assert_allclose(noise["g"], _draws(42, 8.0), rtol=0, atol=1e-9)
    np.testing.assert_allclose(noise["r"], _draws(43, 11.0), rtol=0, atol=1e-9)


def test_explicit_seeds_are_kept(tmp_path: Path) -> None:
    noise = _noise(_truth({"g": 11, "r": 22}, 42), tmp_path)

    np.testing.assert_allclose(noise["g"], _draws(11, 8.0), rtol=0, atol=1e-9)
    np.testing.assert_allclose(noise["r"], _draws(22, 11.0), rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("seeds", "random_seed", "message"),
    [
        ({"g": None, "r": None}, None, "has no noise seed"),
        ({"g": None, "r": 5}, None, "has no noise seed"),
        ({"g": 11, "r": 11}, 42, "share a noise seed"),
        ({"g": 43, "r": None}, 42, "share a noise seed"),
    ],
    ids=["no-seed", "one-missing", "repeated", "derived-equals-explicit"],
)
def test_a_missing_or_repeated_seed_is_refused_before_any_write(
    tmp_path: Path, seeds: dict, random_seed: int | None, message: str
) -> None:
    workspace = MultiObservationValidationWorkspace(tmp_path)

    with pytest.raises(ValueError, match=message):
        workspace.write_case("case", _truth(seeds, random_seed))

    assert not (tmp_path / "case").exists()
