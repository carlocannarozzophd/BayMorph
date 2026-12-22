"""Tests for multi-observation configuration generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits

from baymorph.pipeline.config_maker import (
    make_multi_observation_config,
)
from baymorph.pipeline.multi_observation_config import (
    build_multi_observation_parameter_layout,
    resolve_multi_observation_config,
    resolve_multi_observation_observation_configs,
)
from baymorph.runner import BayMorphRunner


def _write_fits(
    path: Path,
    *,
    with_wcs: bool = True,
) -> None:
    """Write a small astronomical FITS image."""
    data = np.zeros(
        (
            31,
            37,
        ),
        dtype=float,
    )

    header = fits.Header()

    if with_wcs:
        header["CTYPE1"] = "RA---TAN"
        header["CTYPE2"] = "DEC--TAN"
        header["CRPIX1"] = 19.0
        header["CRPIX2"] = 16.0
        header["CRVAL1"] = 150.0
        header["CRVAL2"] = 2.0
        header["CDELT1"] = -0.2 / 3600.0
        header["CDELT2"] = 0.2 / 3600.0

    fits.writeto(
        path,
        data,
        header,
    )


def _uniform(
    lower: float,
    upper: float,
) -> dict:
    """Return one uniform-prior configuration."""
    return {
        "type": "uniform",
        "lower": lower,
        "upper": upper,
    }


def _sky_parameters(
    observation_names,
) -> dict:
    """Return an explicit single-Sersic sky-frame parameter contract."""
    names = tuple(
        observation_names
    )

    return {
        "flux": {
            "coupling": "independent",
            "priors": {
                name: _uniform(
                    1.0,
                    1.0e6,
                )
                for name in names
            },
        },
        "re_arcsec": {
            "coupling": "independent",
            "priors": {
                name: _uniform(
                    0.05,
                    30.0,
                )
                for name in names
            },
        },
        "n": {
            "coupling": "shared",
            "prior": _uniform(
                0.1,
                8.0,
            ),
        },
        "q": {
            "coupling": "shared",
            "prior": _uniform(
                0.25,
                1.0,
            ),
        },
        "position_angle": {
            "coupling": "shared",
            "prior": _uniform(
                -np.pi / 2.0,
                np.pi / 2.0,
            ),
        },
        "ra": {
            "coupling": "shared",
            "prior": _uniform(
                149.99,
                150.01,
            ),
        },
        "dec": {
            "coupling": "shared",
            "prior": _uniform(
                1.99,
                2.01,
            ),
        },
        "background_level": {
            "coupling": "independent",
            "priors": {
                name: _uniform(
                    -100.0,
                    100.0,
                )
                for name in names
            },
        },
    }


def test_multi_observation_config_maker_writes_complete_workspace(
    tmp_path: Path,
) -> None:
    """The maker writes observation YAMLs and one runnable joint YAML."""
    first_fits = (
        tmp_path
        / "image_a.fits"
    )

    second_fits = (
        tmp_path
        / "image_b.fits"
    )

    _write_fits(
        first_fits
    )
    _write_fits(
        second_fits
    )

    observation_names = (
        "image_A",
        "repeat 02",
    )

    output_dir = (
        tmp_path
        / "configs"
    )

    joint_path = (
        output_dir
        / "target_joint.yaml"
    )

    joint = make_multi_observation_config(
        {
            observation_names[
                0
            ]: first_fits,
            observation_names[
                1
            ]: second_fits,
        },
        target_positions={
            observation_names[
                0
            ]: (
                18.0,
                15.0,
            ),
            observation_names[
                1
            ]: "center",
        },
        parameters=_sky_parameters(
            observation_names
        ),
        output_dir=output_dir,
        joint_output_path=joint_path,
        analysis_name="target_joint",
        outputs_root=(
            tmp_path
            / "runs"
        ),
        observation_options={
            "repeat 02": {
                "psf_type": "gaussian",
                "gaussian_fwhm_pixels": 2.5,
            },
        },
    )

    first_config_path = (
        output_dir
        / "image_A.yaml"
    )

    second_config_path = (
        output_dir
        / "repeat_02.yaml"
    )

    assert first_config_path.is_file()
    assert second_config_path.is_file()
    assert joint_path.is_file()

    assert tuple(
        joint[
            "observations"
        ]
    ) == observation_names

    assert joint[
        "observations"
    ][
        "image_A"
    ][
        "config_path"
    ] == "image_A.yaml"

    assert joint[
        "observations"
    ][
        "repeat 02"
    ][
        "config_path"
    ] == "repeat_02.yaml"

    assert joint[
        "fit"
    ][
        "multi_observation"
    ][
        "parameter_frame"
    ] == "sky"

    assert isinstance(
        joint[
            "fit"
        ][
            "sampler"
        ],
        dict,
    )

    with first_config_path.open(
        "r",
        encoding="utf-8",
    ) as stream:
        first_config = yaml.safe_load(
            stream
        )

    with second_config_path.open(
        "r",
        encoding="utf-8",
    ) as stream:
        second_config = yaml.safe_load(
            stream
        )

    assert first_config[
        "psf"
    ][
        "type"
    ] == "empirical"

    assert second_config[
        "psf"
    ][
        "type"
    ] == "gaussian"

    assert second_config[
        "psf"
    ][
        "gaussian"
    ][
        "fwhm"
    ] == pytest.approx(
        2.5
    )

    resolved_observations = resolve_multi_observation_observation_configs(
        joint,
        base_dir=joint_path.parent,
    )

    assert tuple(
        resolved_observations
    ) == observation_names

    layout = build_multi_observation_parameter_layout(
        joint
    )

    assert layout.observations == observation_names

    assert "flux__image_A" in layout.parameter_set.names
    assert "flux__repeat 02" in layout.parameter_set.names
    assert "re_arcsec__image_A" in layout.parameter_set.names
    assert "re_arcsec__repeat 02" in layout.parameter_set.names

    runner = BayMorphRunner(
        joint_path,
        verbose=False,
    )

    assert runner.is_multi_observation is True


def test_multi_observation_config_maker_defaults_to_no_overwrite(
    tmp_path: Path,
) -> None:
    """Per-observation configs must not silently allow overwriting products."""
    first_fits = (
        tmp_path
        / "image_a.fits"
    )
    second_fits = (
        tmp_path
        / "image_b.fits"
    )

    _write_fits(
        first_fits
    )
    _write_fits(
        second_fits
    )

    observation_names = (
        "a",
        "b",
    )

    output_dir = (
        tmp_path
        / "configs"
    )

    make_multi_observation_config(
        {
            observation_names[
                0
            ]: first_fits,
            observation_names[
                1
            ]: second_fits,
        },
        target_positions={
            name: "center"
            for name in observation_names
        },
        parameters=_sky_parameters(
            observation_names
        ),
        output_dir=output_dir,
        outputs_root=(
            tmp_path
            / "runs"
        ),
    )

    for name in observation_names:
        with (
            output_dir
            / f"{name}.yaml"
        ).open(
            "r",
            encoding="utf-8",
        ) as stream:
            observation_config = yaml.safe_load(
                stream
            )

        assert observation_config[
            "outputs"
        ][
            "overwrite"
        ] is False


def test_multi_observation_config_requires_exact_target_mapping(
    tmp_path: Path,
) -> None:
    """Every observation must receive an explicit target seed."""
    first_fits = (
        tmp_path
        / "a.fits"
    )

    second_fits = (
        tmp_path
        / "b.fits"
    )

    _write_fits(
        first_fits
    )
    _write_fits(
        second_fits
    )

    output_dir = (
        tmp_path
        / "configs"
    )

    with pytest.raises(
        ValueError,
        match="target_positions",
    ):
        make_multi_observation_config(
            {
                "a": first_fits,
                "b": second_fits,
            },
            target_positions={
                "a": "center",
            },
            parameters=_sky_parameters(
                (
                    "a",
                    "b",
                )
            ),
            output_dir=output_dir,
        )

    assert not output_dir.exists()


def test_multi_observation_config_rejects_incomplete_parameter_contract(
    tmp_path: Path,
) -> None:
    """The maker must not invent missing priors or coupling decisions."""
    first_fits = (
        tmp_path
        / "a.fits"
    )

    second_fits = (
        tmp_path
        / "b.fits"
    )

    _write_fits(
        first_fits
    )
    _write_fits(
        second_fits
    )

    parameters = _sky_parameters(
        (
            "a",
            "b",
        )
    )

    del parameters[
        "background_level"
    ]

    output_dir = (
        tmp_path
        / "configs"
    )

    with pytest.raises(
        ValueError,
        match="Missing",
    ):
        make_multi_observation_config(
            {
                "a": first_fits,
                "b": second_fits,
            },
            target_positions={
                "a": "center",
                "b": "center",
            },
            parameters=parameters,
            output_dir=output_dir,
        )

    assert not output_dir.exists()


def test_sky_frame_config_maker_requires_wcs(
    tmp_path: Path,
) -> None:
    """Sky-frame joint configurations fail early when WCS is unavailable."""
    first_fits = (
        tmp_path
        / "a.fits"
    )

    second_fits = (
        tmp_path
        / "b.fits"
    )

    _write_fits(
        first_fits
    )
    _write_fits(
        second_fits,
        with_wcs=False,
    )

    output_dir = (
        tmp_path
        / "configs"
    )

    with pytest.raises(
        ValueError,
        match="valid WCS.*'b'",
    ):
        make_multi_observation_config(
            {
                "a": first_fits,
                "b": second_fits,
            },
            target_positions={
                "a": "center",
                "b": "center",
            },
            parameters=_sky_parameters(
                (
                    "a",
                    "b",
                )
            ),
            output_dir=output_dir,
        )

    assert not output_dir.exists()


def test_multi_observation_config_rejects_filename_collisions(
    tmp_path: Path,
) -> None:
    """Opaque identifiers must not silently overwrite YAML files."""
    first_fits = (
        tmp_path
        / "a.fits"
    )

    second_fits = (
        tmp_path
        / "b.fits"
    )

    _write_fits(
        first_fits
    )
    _write_fits(
        second_fits
    )

    observation_names = (
        "visit 01",
        "visit_01",
    )

    with pytest.raises(
        ValueError,
        match="colliding",
    ):
        make_multi_observation_config(
            {
                observation_names[
                    0
                ]: first_fits,
                observation_names[
                    1
                ]: second_fits,
            },
            target_positions={
                observation_names[
                    0
                ]: "center",
                observation_names[
                    1
                ]: "center",
            },
            parameters=_sky_parameters(
                observation_names
            ),
            output_dir=(
                tmp_path
                / "configs"
            ),
        )


def test_multi_observation_config_accepts_sampler_name(
    tmp_path: Path,
) -> None:
    """The joint Config Maker must share the single-observation sampler API."""
    first_fits = tmp_path / "first.fits"
    second_fits = tmp_path / "second.fits"

    _write_fits(
        first_fits
    )
    _write_fits(
        second_fits
    )

    observations = {
        "first": first_fits,
        "second": second_fits,
    }

    joint = make_multi_observation_config(
        observations,
        target_positions={
            "first": "center",
            "second": "center",
        },
        parameters=_sky_parameters(
            observations
        ),
        output_dir=tmp_path / "configs",
        model_name="single_sersic",
        sampler="dynesty",
        outputs_root=tmp_path / "runs",
    )

    assert joint["fit"]["models"] == [
        "single_sersic",
    ]

    assert joint["fit"]["sampler"] == {
        "name": "dynesty",
    }

    for name in observations:
        config_path = (
            tmp_path
            / "configs"
            / f"{name}.yaml"
        )

        with config_path.open(
            "r",
            encoding="utf-8",
        ) as stream:
            observation_config = yaml.safe_load(
                stream
            )

        assert observation_config["fit"]["models"] == [
            "single_sersic",
        ]

        assert observation_config["fit"]["sampler"] == {
            "name": "dynesty",
        }


def test_multi_observation_config_resolves_likelihood_per_observation(
    tmp_path: Path,
) -> None:
    """The joint likelihood applies to an observation that declares none.

    An observation that declares its own must agree with every joint entry.
    """
    first_fits = tmp_path / "g.fits"
    second_fits = tmp_path / "r.fits"

    _write_fits(
        first_fits
    )
    _write_fits(
        second_fits
    )

    observations = {
        "g": first_fits,
        "r": second_fits,
    }

    global_likelihood = {
        "type": "correlated_gaussian",
        "include_normalization": False,
    }
    observation_block = {
        **global_likelihood,
        "effective_gain": {"source": "absent"},
    }

    output_dir = tmp_path / "configs"

    def make(observation_likelihood):
        return make_multi_observation_config(
            observations,
            target_positions={
                "g": "center",
                "r": "center",
            },
            parameters=_sky_parameters(
                observations
            ),
            output_dir=output_dir,
            likelihood=global_likelihood,
            outputs_root=tmp_path / "runs",
            observation_options={
                "r": {
                    "likelihood": observation_likelihood,
                },
            },
        )

    # A value of the joint block that an observation would not use is refused,
    # before any file is written.
    for conflicting in (
        {"type": "cash", "include_data_term": True},
        {"type": "correlated_gaussian", "effective_gain": {"source": "absent"}},
    ):
        with pytest.raises(ValueError, match="fit.likelihood.*observation 'r'"):
            make(conflicting)

    assert not output_dir.exists()

    joint = make(observation_block)

    assert joint["fit"]["likelihood"] == global_likelihood

    resolved = resolve_multi_observation_observation_configs(
        joint,
        base_dir=output_dir,
    )

    # A correlated block takes the fixed factorization of AD-047.
    factorization = {
        "type": "nearest_neighbor",
        "max_neighbors": 24,
    }
    assert resolved["g"]["fit"]["likelihood"] == {
        **global_likelihood,
        "factorization": factorization,
    }
    assert resolved["r"]["fit"]["likelihood"] == {
        **observation_block,
        "factorization": factorization,
    }


def test_multi_observation_config_forwards_the_point_source_screen(
    tmp_path: Path,
) -> None:
    """Each observation may declare the screen of its PSF stars."""
    observations = {"g": tmp_path / "g.fits", "r": tmp_path / "r.fits"}

    for path in observations.values():
        _write_fits(path)

    output_dir = tmp_path / "configs"
    joint = make_multi_observation_config(
        observations,
        target_positions={"g": "center", "r": "center"},
        parameters=_sky_parameters(observations),
        output_dir=output_dir,
        outputs_root=tmp_path / "runs",
        observation_options={"r": {"psf_point_source_screen": "none"}},
    )
    resolved = resolve_multi_observation_observation_configs(
        joint, base_dir=output_dir
    )

    screens = {
        name: config["psf"]["empirical"]["candidate_selection"][
            "point_source_screen"
        ]
        for name, config in resolved.items()
    }

    assert screens == {"g": "size_sequence_v1", "r": "none"}


def test_a_header_fwhm_is_converted_and_stated_in_the_observation_file(
    tmp_path: Path,
) -> None:
    """The file of an observation states the FWHM converted from its header."""
    observation_names = ("header", "explicit")
    paths = {}

    for name in observation_names:
        paths[name] = tmp_path / f"{name}.fits"
        _write_fits(paths[name])

        with fits.open(paths[name], mode="update") as hdul:
            hdul[0].header["FWHM"] = 2.5
            hdul[0].header["FWHMUNIT"] = "pixels"

    output_dir = tmp_path / "configs"

    make_multi_observation_config(
        paths,
        target_positions={name: "center" for name in observation_names},
        parameters=_sky_parameters(observation_names),
        output_dir=output_dir,
        outputs_root=tmp_path / "runs",
        observation_options={
            "header": {"psf_type": "gaussian"},
            "explicit": {"psf_type": "gaussian", "gaussian_fwhm_pixels": 2.5},
        },
    )

    header_text = (output_dir / "header.yaml").read_text(encoding="utf-8")
    explicit_text = (output_dir / "explicit.yaml").read_text(encoding="utf-8")
    header_config = yaml.safe_load(header_text)

    assert header_config["psf"]["gaussian"]["fwhm"] == pytest.approx(
        np.sqrt(2.5**2 - 8.0 * np.log(2.0) / 12.0)
    )
    assert "# psf.gaussian.fwhm is the FWHM of the Gaussian before the pixel" in (
        header_text
    )
    assert yaml.safe_load(explicit_text)["psf"]["gaussian"]["fwhm"] == 2.5
    assert "#" not in explicit_text


def test_a_joint_gaussian_fwhm_outside_the_tested_range_names_its_observation(
    tmp_path: Path,
) -> None:
    """Each observation whose Gaussian PSF is untested gets its own warning."""
    observation_names = ("wide", "tested")
    paths = {}

    for name in observation_names:
        paths[name] = tmp_path / f"{name}.fits"
        _write_fits(paths[name])

    with pytest.warns(UserWarning, match="rendering of a Gaussian PSF") as caught:
        make_multi_observation_config(
            paths,
            target_positions={name: "center" for name in observation_names},
            parameters=_sky_parameters(observation_names),
            output_dir=tmp_path / "configs",
            outputs_root=tmp_path / "runs",
            observation_options={
                "wide": {"psf_type": "gaussian", "gaussian_fwhm_pixels": 8.0},
                "tested": {"psf_type": "gaussian", "gaussian_fwhm_pixels": 3.0},
            },
        )

    messages = [
        str(warning.message)
        for warning in caught
        if "rendering of a Gaussian PSF" in str(warning.message)
    ]

    assert len(messages) == 1
    assert "of observation 'wide' is 8 px" in messages[0]
    assert "4.7e-4 of its flux at 8 px" in messages[0]


def test_resolving_a_joint_configuration_does_not_warn_again(
    tmp_path: Path,
) -> None:
    """Every joint stage resolves the configuration; the warning is not repeated."""
    import warnings

    observation_names = ("wide", "tested")
    paths = {}

    for name in observation_names:
        paths[name] = tmp_path / f"{name}.fits"
        _write_fits(paths[name])

    output_dir = tmp_path / "configs"

    with pytest.warns(UserWarning, match="rendering of a Gaussian PSF"):
        joint = make_multi_observation_config(
            paths,
            target_positions={name: "center" for name in observation_names},
            parameters=_sky_parameters(observation_names),
            output_dir=output_dir,
            outputs_root=tmp_path / "runs",
            observation_options={
                "wide": {"psf_type": "gaussian", "gaussian_fwhm_pixels": 8.0},
                "tested": {"psf_type": "gaussian", "gaussian_fwhm_pixels": 3.0},
            },
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolve_multi_observation_config(joint, base_dir=output_dir)

    assert not [
        warning
        for warning in caught
        if "rendering of a Gaussian PSF" in str(warning.message)
    ]
