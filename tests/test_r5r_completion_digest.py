"""The completion digest of a fit counts only what changes the fit."""

from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from baymorph.pipeline import real_fit
from baymorph.pipeline.config import resolve_config
from baymorph.pipeline.outputs import pipeline_paths
from baymorph.results import RealFitProducts

MODELS = ("single_sersic", "double_sersic")


def _raw(tmp_path, **changes) -> dict:
    """Return a raw configuration with dotted-path changes applied."""
    raw = {
        "object": {"name": "target"},
        "data": {"image_path": str(tmp_path / "image.fits")},
        "outputs": {"root": str(tmp_path / "runs")},
        "fit": {
            "models": list(MODELS),
            "likelihood": {"effective_gain": {"source": "declared", "gain": 2.0}},
        },
    }

    for path, value in changes.items():
        *parents, key = path.split(".")
        node = raw

        for parent in parents:
            node = node.setdefault(parent, {})

        node[key] = deepcopy(value)

    return raw


def _products(model_name: str) -> RealFitProducts:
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


def _digest(tmp_path, raw: dict, model_name: str = "single_sersic") -> str:
    """Return the digest that the completion marker of the model records."""
    config = real_fit._single_model_fit_config(resolve_config(raw), model_name)
    path = tmp_path / "COMPLETE.json"
    real_fit._write_fit_completion_marker(
        path, model_name=model_name, config=config, products=_products(model_name)
    )

    return json.loads(path.read_text())["config_sha256"]


UNIFORM = {"type": "uniform"}

UNCHANGED = {
    "diagnostics.format": "png",
    "diagnostics.corner": False,
    "outputs.overwrite": True,
    "fit.sampler.execution.progress": False,
    "fit.fast.execution.progress": False,
    "fit.priors.double_sersic.n_bulge": {**UNIFORM, "lower": 1.5, "upper": 5.0},
}

CHANGED = {
    "fit.priors.single_sersic.n": {**UNIFORM, "lower": 0.5, "upper": 5.0},
    "fit.likelihood.effective_gain": {"source": "declared", "gain": 3.0},
    "fit.sampler.seed": 7,
    "fit.mode": "fast",
    "fit.fast.draws": 3000,
    "fit.background.priors.background_level": {
        **UNIFORM,
        "lower": -60.0,
        "upper": 60.0,
    },
}


@pytest.mark.parametrize(("path", "value"), UNCHANGED.items())
def test_the_digest_ignores_what_cannot_change_the_fit(tmp_path, path, value):
    assert _digest(tmp_path, _raw(tmp_path, **{path: value})) == _digest(
        tmp_path, _raw(tmp_path)
    )


@pytest.mark.parametrize(("path", "value"), CHANGED.items())
def test_the_digest_follows_what_changes_the_fit(tmp_path, path, value):
    assert _digest(tmp_path, _raw(tmp_path, **{path: value})) != _digest(
        tmp_path, _raw(tmp_path)
    )


def test_the_recordable_check_still_reads_the_whole_configuration(tmp_path):
    config = real_fit._single_model_fit_config(
        resolve_config(_raw(tmp_path)), "single_sersic"
    )
    config["diagnostics"]["titles"] = {"single_sersic": object()}

    with pytest.raises(TypeError, match="cannot be recorded"):
        real_fit._require_recordable_fit_config(config, "single_sersic")


@pytest.fixture
def stages(monkeypatch):
    """Stub every stage around the loop over the models; record the work."""
    calls = {"fitted": [], "reloaded": []}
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
        calls["fitted"].append(kwargs["model_name"])
        return _products(kwargs["model_name"])

    def reload(config, model_name, *, allow_unreliable=False):
        calls["reloaded"].append(model_name)
        return _products(model_name)

    monkeypatch.setattr(real_fit, "_execute_single_model_fit", execute)
    monkeypatch.setattr(real_fit, "load_real_fit_products", reload)
    return calls


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({}, {"diagnostics.format": "png"}),
        ({"outputs.overwrite": True}, {}),
        ({}, {"fit.sampler.execution.progress": False}),
    ],
)
def test_a_finished_fit_is_reused_after_a_display_change(
    tmp_path, stages, first, second
):
    real_fit.run_real_fit_from_config(resolve_config(_raw(tmp_path, **first)))
    assert stages["fitted"] == list(MODELS)

    products = real_fit.run_real_fit_from_config(
        resolve_config(_raw(tmp_path, **second))
    )

    assert stages["fitted"] == list(MODELS)
    assert stages["reloaded"] == list(MODELS)
    assert set(products) == set(MODELS)


def test_a_finished_model_is_reused_when_another_model_changes(tmp_path, stages):
    real_fit.run_real_fit_from_config(
        resolve_config(_raw(tmp_path, **{"fit.models": ["single_sersic"]}))
    )
    changed = {"fit.priors.double_sersic.n_bulge": UNCHANGED[
        "fit.priors.double_sersic.n_bulge"
    ]}

    real_fit.run_real_fit_from_config(resolve_config(_raw(tmp_path, **changed)))

    assert stages["fitted"] == ["single_sersic", "double_sersic"]
    assert stages["reloaded"] == ["single_sersic"]


def test_a_finished_fit_of_another_prior_is_still_refused(tmp_path, stages):
    real_fit.run_real_fit_from_config(resolve_config(_raw(tmp_path)))
    changed = _raw(tmp_path, **{"fit.priors.single_sersic.n": CHANGED[
        "fit.priors.single_sersic.n"
    ]})

    with pytest.raises(FileExistsError, match="made with another configuration"):
        real_fit.run_real_fit_from_config(resolve_config(changed))

    assert stages["reloaded"] == []


def test_the_code_is_compared_before_the_configuration(tmp_path, stages):
    config = resolve_config(_raw(tmp_path))
    real_fit.run_real_fit_from_config(config)
    marker = pipeline_paths(config)["fits"]["single_sersic"]["complete"]
    payload = json.loads(marker.read_text())

    # A marker of other code whose digest was defined by that code.
    payload["baymorph_source"] = {"algorithm": "sha256", "digest": "0" * 64}
    payload["config_sha256"] = "1" * 64
    marker.write_text(json.dumps(payload))

    with pytest.raises(FileExistsError, match="another BayMorph source"):
        real_fit.run_real_fit_from_config(config)

    marker.write_text("[]")

    with pytest.raises(FileExistsError, match="not a JSON object"):
        real_fit.run_real_fit_from_config(config)

    assert stages["reloaded"] == []
