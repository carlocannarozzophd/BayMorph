"""A saved fit is read back only when it was completed, and for its configuration.

``load_real_fit_products`` asks for the completion marker of the fit and
compares the configuration that the fit saved with the one it is given: it
names the entries that differ, and reads the fit of another configuration, or
of a project that was moved, only when told to. The fit is made here as the
runner makes it from a file in ``configs/``, with the paths of the project made
absolute, and read back with the relative ones of the file. The products of
the preparation are stand-ins, except in the last two tests, where only the
sampler is one.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits

from baymorph import BayMorphRunner, InferenceResult
from baymorph.pipeline import (
    load_real_fit_products,
    real_fit,
    run_corner_diagnostics,
    run_radial_profile_diagnostics,
    run_residual_map_diagnostics,
)

from stand_in_fit import configuration, install, sampler
from test_noise_model_workflow import _config as simulated_configuration

CONFIG = configuration("runs", "single_sersic")
FIT = Path("runs/galaxy/fits/single_sersic")


def _changed(changes: dict) -> dict:
    """Return the configuration of the fit with entries changed, by dotted path."""
    config = deepcopy(CONFIG)

    for name, value in changes.items():
        *sections, key = name.split(".")
        section = config

        for part in sections:
            section = section.setdefault(part, {})

        section[key] = value

    return config


@pytest.fixture
def fitted(tmp_path, monkeypatch):
    """Fit a project from its configuration file; return the products of the fit."""
    install(monkeypatch)
    monkeypatch.chdir(tmp_path)
    path = Path("configs/galaxy.yaml")
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(CONFIG))
    config = BayMorphRunner(path, verbose=False).config

    assert Path(config["outputs"]["root"]).is_absolute()

    return real_fit.run_real_fit_from_config(config)


@pytest.mark.parametrize(
    "config",
    [
        CONFIG,
        "configs/galaxy.yaml",
        "runs/galaxy/fits/single_sersic/config_resolved.yaml",
        # What cannot change the fit of this model is not compared.
        _changed(
            {
                "fit.models": ["single_sersic", "double_sersic"],
                "fit.comparison.enabled": True,
                "fit.priors.double_sersic.n_disk": {
                    "type": "uniform",
                    "lower": 0.6,
                    "upper": 1.5,
                },
                "fit.fast.draws": 4000,
                "fit.sampler.execution.progress": True,
                "outputs.overwrite": True,
                "diagnostics.format": "png",
            }
        ),
    ],
    ids=["mapping", "file", "saved", "equivalent"],
)
def test_the_configuration_of_a_fit_reads_it_back(fitted, config) -> None:
    loaded = load_real_fit_products(config, "single_sersic")

    assert loaded.posterior.logz == fitted.posterior.logz == -110.0
    assert np.array_equal(loaded.best_model_image, fitted.best_model_image)


def test_a_project_is_read_from_any_of_its_folders(
    fitted, tmp_path, monkeypatch
) -> None:
    """The paths of a file in ``configs/`` are relative to its project."""
    (tmp_path / "notebooks").mkdir()
    monkeypatch.chdir(tmp_path / "notebooks")
    loaded = load_real_fit_products("../configs/galaxy.yaml", "single_sersic")

    assert loaded.posterior.logz == fitted.posterior.logz


def test_the_fit_of_a_project_that_was_moved_is_read_only_when_told_to(
    fitted, tmp_path, monkeypatch
) -> None:
    """Its image is no longer the file that the fit names."""
    moved = tmp_path / "elsewhere"
    moved.mkdir()

    for name in ("configs", "runs"):
        (tmp_path / name).rename(moved / name)

    monkeypatch.chdir(moved)

    with pytest.raises(ValueError, match=r"differs in data\.image_path\."):
        load_real_fit_products("configs/galaxy.yaml", "single_sersic")

    loaded = load_real_fit_products(
        "configs/galaxy.yaml", "single_sersic", allow_other_configuration=True
    )

    assert loaded.posterior.logz == fitted.posterior.logz


@pytest.mark.parametrize(
    "image", ["data/linked.fits", "folder/galaxy.fits", "data/../data/galaxy.fits"]
)
def test_an_image_is_the_same_by_whatever_path_it_is_reached(
    fitted, tmp_path, image: str
) -> None:
    """Through a link, through a linked folder and through ``..``."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "galaxy.fits").touch()
    (tmp_path / "data" / "linked.fits").symlink_to(tmp_path / "data" / "galaxy.fits")
    (tmp_path / "folder").symlink_to(tmp_path / "data")

    loaded = load_real_fit_products(
        _changed({"data.image_path": image}), "single_sersic"
    )

    assert loaded.posterior.logz == fitted.posterior.logz


def test_a_file_of_the_same_name_elsewhere_is_another_image(fitted) -> None:
    config = _changed({"data.image_path": "galaxy.fits"})

    with pytest.raises(ValueError, match=r"differs in data\.image_path\."):
        load_real_fit_products(config, "single_sersic")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("fit.priors.single_sersic.n", {"type": "uniform", "lower": 0.5, "upper": 4.0}),
        ("fit.likelihood.effective_gain", {"source": "declared", "gain": 2.0}),
        ("fit.background.model", "plane"),
        ("fit.sampler.seed", 4),
        ("data.image_path", "other/galaxy.fits"),
        ("data.mask_path", "data/mask.fits"),
        ("preparation.detection.n_sigma", 2.5),
    ],
)
def test_the_fit_of_another_configuration_is_read_only_when_told_to(
    fitted, name: str, value
) -> None:
    config = _changed({name: value})

    with pytest.raises(ValueError, match="made with another configuration") as refusal:
        load_real_fit_products(config, "single_sersic")

    message = str(refusal.value)

    assert f"differs in {name}" in message
    assert str(FIT / "config_resolved.yaml") in message

    loaded = load_real_fit_products(
        config, "single_sersic", allow_other_configuration=True
    )

    assert loaded.posterior.logz == fitted.posterior.logz


@pytest.mark.parametrize("text", [None, "", "{not json", "[]", "3"])
def test_a_fit_that_was_not_completed_is_never_read(fitted, text) -> None:
    marker = FIT / "COMPLETE.json"
    marker.unlink()

    if text is not None:
        marker.write_text(text)

    with pytest.raises(ValueError, match="was not completed, so it is not read"):
        load_real_fit_products(CONFIG, "single_sersic", allow_unreliable=True)


def test_a_fit_of_an_earlier_version_is_compared_with_the_present_defaults(
    fitted,
) -> None:
    """Entries that the earlier version did not have take their defaults."""
    path = FIT / "config_resolved.yaml"
    saved = yaml.safe_load(path.read_text())
    del saved["fit"]["fast"]
    del saved["preparation"]["noise"]
    path.write_text(yaml.safe_dump(saved))
    marker = FIT / "COMPLETE.json"
    record = json.loads(marker.read_text())
    record["config_sha256"] = "0" * 64
    marker.write_text(json.dumps(record))

    assert load_real_fit_products(CONFIG, "single_sersic").posterior.logz == -110.0


@pytest.mark.parametrize(
    "text", [None, "", "fit: [", "fit: {}", "an_entry_of_another_version: 1"]
)
def test_a_saved_configuration_that_cannot_be_read_is_no_match(fitted, text) -> None:
    path = FIT / "config_resolved.yaml"
    path.unlink()

    if text is not None:
        path.write_text(text)

    with pytest.raises(ValueError, match="cannot be read .*allow_other_configuration"):
        load_real_fit_products(CONFIG, "single_sersic")

    loaded = load_real_fit_products(
        CONFIG, "single_sersic", allow_other_configuration=True
    )

    assert loaded.posterior.logz == fitted.posterior.logz

    # The run that made the fit needs no such file: the digest of the
    # completion marker tells that its configuration is the same.
    again = BayMorphRunner("configs/galaxy.yaml", verbose=False).config
    assert real_fit.run_real_fit_from_config(again).posterior.logz == -110.0


def test_a_fit_on_the_products_of_the_package_is_reused_and_read_back(
    tmp_path, monkeypatch
) -> None:
    """A simulated galaxy, its preparation and its noise model, as a run makes them.

    The digests of the data, the mask, the noise, the likelihood and the PSF
    must repeat, or every finished fit would be refused. The image is reached
    through a link, as the images of an archive are.
    """
    config = simulated_configuration()
    config["data"]["image_path"] = "data/linked.fits"
    config["outputs"] = {"root": "runs", "overwrite": False}
    monkeypatch.chdir(tmp_path)

    for folder in ("configs", "data", "notebooks", "store"):
        Path(folder).mkdir()

    Path("data/linked.fits").symlink_to(tmp_path / "store" / "raw.fits")
    Path("configs/workflow.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    sampled: list[str] = []
    monkeypatch.setattr(real_fit, "make_sampler", sampler(sampled))
    runner = BayMorphRunner("configs/workflow.yaml", verbose=False)
    runner.simulate()
    runner.prepare_image()
    fitted = runner.fit()

    # Run and read again, from another folder of the project.
    monkeypatch.chdir("notebooks")

    for again in (
        BayMorphRunner("configs/workflow.yaml", verbose=False).fit(),
        real_fit.run_real_fit_from_config("../configs/workflow.yaml"),
        load_real_fit_products("../configs/workflow.yaml", "single_sersic"),
    ):
        assert again.posterior.logz == fitted.posterior.logz
        assert np.array_equal(again.best_model_image, fitted.best_model_image)

    assert sampled == ["single_sersic"]

    # Another preparation makes another fit, whose products do not exist: the
    # finished one is read only when told to, without the preparation.
    monkeypatch.chdir("..")
    config["preparation"] = {"detection": {"n_sigma": 2.5}}

    with pytest.raises(ValueError, match=r"differs in preparation\.detection\.n_sigma"):
        load_real_fit_products(config, "single_sersic")

    loaded = load_real_fit_products(
        config, "single_sersic", allow_other_configuration=True
    )
    assert loaded.posterior.logz == fitted.posterior.logz

    # So is that of an image which is no longer the one of the preparation.
    image = Path("store/raw.fits")
    fits.writeto(image, fits.getdata(image) + 1.0, overwrite=True)

    with pytest.raises(RuntimeError, match="do not match the current immutable inputs"):
        load_real_fit_products("configs/workflow.yaml", "single_sersic")


def test_a_fit_of_an_earlier_version_is_drawn_again_without_a_sampler(
    tmp_path, monkeypatch
) -> None:
    """Its three figures are made from the saved products, which do not change.

    A fit made before version 0.8.1 does not record the bounds of its priors.
    """
    config = simulated_configuration()
    config["outputs"] = {"root": "runs", "overwrite": False}
    monkeypatch.chdir(tmp_path)
    Path("configs").mkdir()
    path = Path("configs/workflow.yaml")
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    sampled: list[str] = []
    monkeypatch.setattr(real_fit, "make_sampler", sampler(sampled))
    runner = BayMorphRunner(path, verbose=False)
    runner.simulate()
    runner.prepare_image()
    runner.fit()

    folder = Path("runs") / config["object"]["name"] / "fits/single_sersic"
    posterior = InferenceResult.load(folder / "posterior.npz")
    del posterior.diagnostics["prior_bounds"]
    posterior.save(folder / "posterior.npz")
    saved = {file: file.read_bytes() for file in folder.iterdir()}

    fit = load_real_fit_products(path, "single_sersic")
    run_corner_diagnostics(path, fit)
    run_residual_map_diagnostics(path, fit)
    run_radial_profile_diagnostics(path, fit)

    files = {file: file.read_bytes() for file in folder.iterdir()}
    drawn = {file.name for file in files if file not in saved}

    assert drawn == {"corner.pdf", "data_model_residual.pdf", "radial_profile.pdf"}
    assert {file: files[file] for file in saved} == saved
    assert sampled == ["single_sersic"]
