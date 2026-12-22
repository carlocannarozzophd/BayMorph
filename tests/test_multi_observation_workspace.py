"""Tests for heterogeneous multi-observation validation workspaces."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from baymorph.validation import (
    MultiObservationGroundTruth,
    MultiObservationValidationWorkspace,
    ObservationTruth,
)


def make_truth():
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
        observations={
            "g": ObservationTruth(
                image_shape=(61, 61),
                pixel_scale=0.20,
                psf_metadata={
                    "fwhm_pixels": 2.0,
                },
                noise_metadata={
                    "sigma": 8.0,
                },
                metadata={
                    "rotation_deg": 0.0,
                    "crpix": (
                        31.0,
                        31.0,
                    ),
                    "seed": 11,
                    "raw_background": 100.0,
                },
            ),
            "r": ObservationTruth(
                image_shape=(47, 73),
                pixel_scale=0.35,
                psf_metadata={
                    "fwhm_pixels": 2.8,
                },
                noise_metadata={
                    "sigma": 11.0,
                },
                metadata={
                    "rotation_deg": 32.0,
                    "crpix": (
                        38.0,
                        24.0,
                    ),
                    "seed": 22,
                    "raw_background": 100.0,
                },
            ),
        },
        random_seed=42,
    )


def test_workspace_writes_heterogeneous_joint_case(
    tmp_path,
):
    workspace = MultiObservationValidationWorkspace(
        tmp_path
    )

    joint_path = workspace.write_case(
        "case-0001",
        make_truth(),
    )

    assert joint_path.exists()

    case_dir = (
        tmp_path
        / "case-0001"
    )

    assert (
        case_dir
        / "input"
        / "g.fits"
    ).exists()

    assert (
        case_dir
        / "input"
        / "r.fits"
    ).exists()

    assert (
        case_dir
        / "configs"
        / "g.yaml"
    ).exists()

    assert (
        case_dir
        / "configs"
        / "r.yaml"
    ).exists()

    with joint_path.open() as stream:
        joint = yaml.safe_load(
            stream
        )

    assert joint[
        "fit"
    ][
        "multi_observation"
    ][
        "parameter_frame"
    ] == "sky"

    assert joint[
        "observations"
    ] == {
        "g": {
            "config_path": (
                "configs/g.yaml"
            ),
        },
        "r": {
            "config_path": (
                "configs/r.yaml"
            ),
        },
    }


def test_workspace_preserves_native_observation_shapes(
    tmp_path,
):
    from astropy.io import fits

    workspace = MultiObservationValidationWorkspace(
        tmp_path
    )

    workspace.write_case(
        "case-0001",
        make_truth(),
    )

    case_dir = (
        Path(tmp_path)
        / "case-0001"
        / "input"
    )

    assert fits.getdata(
        case_dir / "g.fits"
    ).shape == (
        61,
        61,
    )

    assert fits.getdata(
        case_dir / "r.fits"
    ).shape == (
        47,
        73,
    )


def test_workspace_preserves_explicit_sampler_contract(
    tmp_path,
):
    workspace = MultiObservationValidationWorkspace(
        tmp_path
    )

    joint_path = workspace.write_case(
        "case-pocomc",
        make_truth(),
        sampler={
            "name": "pocomc",
            "init": {
                "n_effective": 512,
                "n_active": 256,
                "sample": "tpcn",
                "random_state": 42,
                "pool": 10,
            },
            "run": {
                "n_total": 4096,
                "n_evidence": 4096,
            },
        },
    )

    with joint_path.open() as stream:
        joint = yaml.safe_load(
            stream
        )

    assert joint["fit"]["sampler"] == {
        "name": "pocomc",
        "init": {
            "n_effective": 512,
            "n_active": 256,
            "sample": "tpcn",
            "random_state": 42,
            "pool": 10,
        },
        "run": {
            "n_total": 4096,
            "n_evidence": 4096,
        },
    }

    assert (
        "mode"
        not in joint["fit"]["sampler"]
    )


@pytest.mark.parametrize(
    "name", ["position_angle__g", "position_angle__h", "re_arcsecs", "flux"]
)
def test_a_truth_parameter_outside_the_contract_is_refused(tmp_path, name):
    """It changed one image, or was ignored, depending on the name and the order.

    The angle is shared in the contract, so a value for the image ``g`` alone
    has no place in it, and neither has one for an image that does not exist,
    a misspelt name or a shared flux beside those of the images.
    """
    truth = make_truth()
    truth = replace(truth, parameters={name: 1.2, **truth.parameters})

    with pytest.raises(ValueError, match=f"The truth holds {name}, which"):
        MultiObservationValidationWorkspace(tmp_path / "cases").write_case("a", truth)

    assert not (tmp_path / "cases").exists()


def test_an_image_whose_name_ends_like_another_keeps_its_own_parameters(tmp_path):
    from astropy.io import fits

    truth = make_truth()
    # The same image twice, without noise, with another flux.
    image = replace(truth.observations["g"], noise_metadata={"sigma": 0.0})
    other = replace(image, metadata={**image.metadata, "seed": 33})
    truth = replace(
        truth,
        observations={**truth.observations, "g": image, "hst__g": other},
        parameters={
            **truth.parameters,
            "flux__hst__g": 2.0 * truth.parameter("flux__g"),
            "background_level__hst__g": 0.0,
        },
    )
    MultiObservationValidationWorkspace(tmp_path).write_case("a", truth)

    galaxy, brighter = (
        fits.getdata(tmp_path / "a" / "input" / f"{name}.fits") - 100.0
        for name in ("g", "hst__g")
    )

    assert galaxy.max() > 1.0
    np.testing.assert_allclose(brighter, 2.0 * galaxy, atol=1.0e-9)


def test_a_relative_root_gives_files_with_absolute_paths(tmp_path, monkeypatch):
    """The files of the images live in ``configs``, whose paths have an anchor."""
    monkeypatch.chdir(tmp_path)
    joint = MultiObservationValidationWorkspace("cases").write_case("a", make_truth())
    observation = yaml.safe_load((joint.parent / "configs" / "g.yaml").read_text())

    assert joint == tmp_path / "cases" / "a" / "joint.yaml"
    assert observation["data"]["image_path"] == str(joint.parent / "input" / "g.fits")
    assert observation["outputs"]["root"] == str(joint.parent / "runs" / "g")
