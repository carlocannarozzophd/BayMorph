"""The widths of a large-scale sky field on the fit of the new preparation.

The chain of :mod:`preparation_chain` runs once; its noise product is then
rewritten to use the field-separated kernel, as the noise stage does when its
plateau test fires, which makes the widths mandatory. One fast fit of that
project checks that the widths are computed and recorded; the cases in which
they cannot be computed are checked on the function that computes them and on
the loader of the fit.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import baymorph.analysis.sky_field as sky_field_module
from baymorph.pipeline import real_fit
from baymorph.preparation import fit_inputs as adapter
from baymorph.preparation.opening import forget_kept_headers
from baymorph.preparation.store import StageProduct
from baymorph.results.samples import PosteriorSamples

from preparation_chain import CONFIG, FIT, build_chain  # noqa: E402


def _config() -> dict:
    config = copy.deepcopy(CONFIG)
    config["fit"] = copy.deepcopy(FIT)

    return config


def _separated(project: Path) -> None:
    """Rewrite the noise product of a project to use the field-separated kernel."""
    store = adapter.preparation_store(CONFIG, project_root=project)
    product = store.load("noise")
    record = json.loads(json.dumps(dict(product.record), default=dict))
    record["kernel"]["estimator"] = "field_separated"
    record["kernel"]["field_widths_mandatory"] = True
    record["kernel"]["trigger"] = ["plateau"]
    arrays = {name: np.array(value) for name, value in product.arrays.items()}
    arrays["kernel"] = arrays["kernel_field_separated"]
    store.save(
        StageProduct(
            stage="noise",
            version=product.version,
            identity=product.identity,
            record=record,
            arrays=arrays,
        ),
        overwrite=True,
    )


@pytest.fixture(scope="module")
def fitted(tmp_path_factory, psf_reference):
    """Fit, in the fast mode, a project whose widths are mandatory."""
    chain = build_chain(tmp_path_factory.mktemp("chain"), psf_reference)
    project = chain.root
    _separated(project)
    forget_kept_headers()
    products = real_fit.run_real_fit_from_preparation(_config(), project_root=project)
    forget_kept_headers()

    return project, products


def _folder(project: Path) -> Path:
    return project / "runs" / "galaxy" / "fits" / "single_sersic" / "fast"


def test_mandatory_widths_are_computed_and_recorded(fitted):
    project, products = fitted
    folder = _folder(project)
    record = json.loads((folder / real_fit.SKY_FIELD_FILE).read_text())
    summary = json.loads((folder / "fit_summary.json").read_text())
    marker = json.loads((folder / "COMPLETE.json").read_text())
    text = (folder / "fit_summary.txt").read_text()

    assert record["status"] in ("computed", "at_prior_bound")
    assert record["noise_estimator"] == "field_separated_sky_autocovariance_v1"
    assert summary["sky_field"]["status"] == record["status"] == marker["sky_field"]
    assert summary["sky_field"]["limit"] == real_fit.SKY_FIELD_LIMIT
    assert summary["preparation"]["noise"]["field_widths_mandatory"] is True
    assert "Sky-field widths: mandatory" in text

    if record["status"] == "computed":
        widths = record["widths"]

        for name, width in widths["widths"].items():
            assert np.isfinite(width)
            assert width >= widths["likelihood_widths"][name] * (1.0 - 1.0e-9)


def test_widths_that_the_sky_cannot_give_are_recorded_as_failed(fitted, monkeypatch):
    project, products = fitted
    inputs = adapter.load_fit_inputs(_config(), project_root=project)

    def fails(*args, **kwargs):
        raise ValueError("Fewer than three lag lengths of the region")

    monkeypatch.setattr(sky_field_module, "estimate_sky_field", fails)
    names = list(products.posterior.posterior.parameter_names)
    record = real_fit._sky_field_widths(
        inputs,
        None,
        PosteriorSamples(
            samples=np.ones((3, len(names))),
            weights=np.ones(3),
            parameter_names=names,
        ),
    )

    assert record["status"] == "failed"
    assert "Fewer than three lag lengths" in record["reason"]
    assert real_fit._sky_field_summary(record)["status"] == "failed"
    assert (
        "NOT computed"
        in real_fit._sky_field_text(real_fit._sky_field_summary(record))[0]
    )


def test_a_fit_without_its_mandatory_widths_is_read_only_when_allowed(fitted, tmp_path):
    project = tmp_path / "project"
    shutil.copytree(fitted[0], project)
    marker_path = _folder(project) / "COMPLETE.json"
    marker = json.loads(marker_path.read_text())
    marker["sky_field"] = "failed"
    marker_path.write_text(json.dumps(marker))

    with pytest.raises(ValueError, match="allow_without_field_widths"):
        real_fit.load_prepared_fit_products(
            _config(), "single_sersic", project_root=project, allow_unreliable=True
        )

    loaded = real_fit.load_prepared_fit_products(
        _config(),
        "single_sersic",
        project_root=project,
        allow_unreliable=True,
        allow_without_field_widths=True,
    )

    assert loaded.model_name == "single_sersic"


def test_the_autocovariance_kernel_needs_no_widths():
    class Inputs:
        field_widths_mandatory = False
        estimator = "autocovariance"

    record = real_fit._sky_field_widths(Inputs(), None, None)

    assert record["status"] == "not_applicable"
    assert real_fit._sky_field_text(real_fit._sky_field_summary(record)) == (
        "Sky-field widths: not applicable; the autocovariance kernel keeps the "
        "field in the noise",
    )
