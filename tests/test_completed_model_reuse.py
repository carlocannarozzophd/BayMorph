"""A run of several models reloads its finished models and fits the others."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from baymorph.pipeline import real_fit
from baymorph.pipeline.config import resolve_config
from baymorph.pipeline.outputs import pipeline_paths
from baymorph.results import RealFitProducts

MODELS = ("single_sersic", "double_sersic")


def _config(tmp_path, *, overwrite=False):
    return resolve_config(
        {
            "object": {"name": "target"},
            "data": {"image_path": str(tmp_path / "image.fits")},
            "outputs": {"root": str(tmp_path / "runs"), "overwrite": overwrite},
            "fit": {"models": list(MODELS)},
        }
    )


def _products(model_name):
    return RealFitProducts(
        model_name=model_name,
        posterior=SimpleNamespace(
            logz=1.0, logz_error=0.1, evidence=None, diagnostics={}, provenance={}
        ),
        best_parameters={},
        best_model_image=np.zeros((2, 2)),
        residual=np.zeros((2, 2)),
        norm_residual=np.zeros((2, 2)),
        chi2=1.0,
        ndof=1,
        reduced_chi2=1.0,
        noise=np.ones((2, 2)),
    )


@pytest.fixture
def stages(monkeypatch):
    """Stub every stage around the loop over the models; record the work."""
    calls = {"fitted": [], "reloaded": [], "interrupt": None}
    image_products = SimpleNamespace(
        prepared_data=np.zeros((2, 2)),
        noise=np.ones((2, 2)),
        fitting_mask=np.zeros((2, 2), dtype=bool),
        cutout_bounds=None,
    )
    stubs = {
        "validate_fit_priors": lambda config: None,
        "_refuse_fixed_priors": lambda config: None,
        "load_image_preparation_products": lambda config: image_products,
        "_load_psf_from_config": lambda config: object(),
        "open_configured_observation": lambda data: None,
        "_target_reference_coordinates": lambda **kwargs: {
            "target_x": 0.0,
            "target_y": 0.0,
        },
        "prepare_real_fit_likelihood_state": lambda config, products: None,
        "require_complete_likelihood_normalization": lambda state: None,
        "_input_digests": lambda *args, **kwargs: {},
        "_require_prepared_centre_within_priors": lambda *args, **kwargs: None,
        "save_real_fit_products": lambda *args, **kwargs: None,
        "_resolved_boundary_priors": lambda **kwargs: {},
    }

    for name, stub in stubs.items():
        monkeypatch.setattr(real_fit, name, stub)

    def execute(**kwargs):
        if kwargs["model_name"] == calls["interrupt"]:
            raise KeyboardInterrupt

        calls["fitted"].append(kwargs["model_name"])
        return _products(kwargs["model_name"])

    def reload(config, model_name, **allowed):
        # The digest of the marker has told that the configuration is the same.
        assert allowed.pop("allow_other_configuration") is True
        calls["reloaded"].append((model_name, allowed["allow_unreliable"]))
        return _products(model_name)

    monkeypatch.setattr(real_fit, "_execute_single_model_fit", execute)
    monkeypatch.setattr(real_fit, "load_real_fit_products", reload)
    return calls


def test_an_interrupted_run_continues_with_the_models_not_fitted(tmp_path, stages):
    config = _config(tmp_path)
    stages["interrupt"] = "double_sersic"

    with pytest.raises(KeyboardInterrupt):
        real_fit.run_real_fit_from_config(config)

    assert stages["fitted"] == ["single_sersic"]
    marker = pipeline_paths(config)["fits"]["single_sersic"]["complete"]
    assert marker.exists()

    stages["interrupt"] = None
    products = real_fit.run_real_fit_from_config(config)

    assert stages["fitted"] == ["single_sersic", "double_sersic"]
    assert stages["reloaded"] == [("single_sersic", True)]
    assert set(products) == set(MODELS)

    # A rerun of the finished analysis reloads every model and fits none.
    real_fit.run_real_fit_from_config(config)

    assert stages["fitted"] == ["single_sersic", "double_sersic"]
    assert [model for model, _ in stages["reloaded"]] == [
        "single_sersic",
        "single_sersic",
        "double_sersic",
    ]


def test_a_finished_fit_of_another_configuration_is_refused(tmp_path, stages):
    config = _config(tmp_path)
    real_fit.run_real_fit_from_config(config)
    marker = pipeline_paths(config)["fits"]["single_sersic"]["complete"]
    payload = json.loads(marker.read_text())
    payload["config_sha256"] = "0" * 64
    marker.write_text(json.dumps(payload))

    with pytest.raises(FileExistsError, match="made with another configuration"):
        real_fit.run_real_fit_from_config(config)

    marker.write_text("{not json")

    with pytest.raises(FileExistsError, match="marker cannot be read"):
        real_fit.run_real_fit_from_config(config)

    assert stages["fitted"] == list(MODELS)



@pytest.mark.parametrize(
    "change, message",
    [
        (
            {"baymorph_source": {"algorithm": "sha256", "digest": "0" * 64}},
            "another BayMorph source .* load it with load_real_fit_products",
        ),
        ({"runtime_versions": {"numpy": "0.0"}}, "another BayMorph source"),
        ({"baymorph_source": None, "runtime_versions": None}, "records no BayMorph"),
    ],
)
def test_a_finished_fit_of_other_code_is_refused(tmp_path, stages, change, message):
    config = _config(tmp_path)
    real_fit.run_real_fit_from_config(config)
    marker = pipeline_paths(config)["fits"]["single_sersic"]["complete"]
    payload = json.loads(marker.read_text())

    assert payload["schema_version"] == 2
    assert {"baymorph_source", "runtime_versions"} <= set(payload)

    for key, value in change.items():
        if value is None:
            payload.pop(key)
        else:
            payload[key] = value

    marker.write_text(json.dumps(payload))

    with pytest.raises(FileExistsError, match=message):
        real_fit.run_real_fit_from_config(config)

    assert stages["reloaded"] == []

def test_overwrite_fits_a_finished_model_again(tmp_path, stages):
    real_fit.run_real_fit_from_config(_config(tmp_path))
    real_fit.run_real_fit_from_config(_config(tmp_path, overwrite=True))

    assert stages["fitted"] == list(MODELS) * 2
    assert stages["reloaded"] == []


def test_products_that_cannot_be_reloaded_are_reported(tmp_path, stages, monkeypatch):
    config = _config(tmp_path)
    real_fit.run_real_fit_from_config(config)

    def missing(config, model_name, **allowed):
        raise FileNotFoundError("best_model_image.npy")

    monkeypatch.setattr(real_fit, "load_real_fit_products", missing)

    with pytest.raises(ValueError, match="cannot be reloaded: best_model_image"):
        real_fit.run_real_fit_from_config(config)


def test_the_runner_reports_the_reused_models(tmp_path, stages, capsys):
    from baymorph.runner import BayMorphRunner

    runner = BayMorphRunner(_config(tmp_path), verbose=True)
    runner._ensure_observation_noise_calibration = lambda config: None

    runner.fit()
    assert "reused" not in capsys.readouterr().out

    runner.fit()
    out = capsys.readouterr().out

    assert "Accepted fit of model 'single_sersic' reused" in out
    assert "Accepted fit of model 'double_sersic' reused" in out
