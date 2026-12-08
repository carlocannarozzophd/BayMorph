"""The widths of a large-scale sky field on the fit of the new preparation.

The chain of :mod:`preparation_chain` runs once; its noise product is then
rewritten to use the field-separated kernel, as the noise stage does when its
plateau test fires, which makes the widths mandatory. One fast fit of that
project checks that the widths are computed and recorded; the cases in which
they cannot be computed are checked through a second fit, through a field
that the sky cannot give followed from the start of a fit to its reuse, on
the functions that compute them and on the loader of the fit, and an error of
the code is checked to stop the fit.
"""

from __future__ import annotations

import copy
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import baymorph.analysis.sky_field as sky_field_module
from baymorph.pipeline import real_fit
from baymorph.preparation import fit_inputs as adapter
from baymorph.preparation.opening import forget_kept_headers
from baymorph.preparation.store import StageProduct
from baymorph.results import EvidenceEstimate, InferenceResult
from baymorph.results.samples import PosteriorSamples

from preparation_chain import CONFIG, FIT, build_chain  # noqa: E402


class _PriorDraws:
    """A sampler whose posterior is drawn from the prior, so that a fit runs
    to its end in a moment."""

    def __init__(self, config, *, problem):
        self.config = dict(config)
        self.problem = problem

    def fit(self, progress_label=None):
        rng = np.random.default_rng(11)
        names = list(self.problem.parameter_names)
        cube = rng.uniform(0.3, 0.7, size=(80, len(names)))
        posterior = PosteriorSamples(
            samples=np.array([self.problem.prior_transform(row) for row in cube]),
            weights=np.ones(80),
            parameter_names=names,
            log_likelihood=-np.sum((cube - 0.5) ** 2, axis=1),
        )

        return InferenceResult(
            posterior=posterior,
            evidence=EvidenceEstimate(
                logz=-1234.5,
                method="nautilus",
                uncertainty=0.25,
                uncertainty_kind="bootstrap",
            ),
            diagnostics={},
            provenance={
                "sampler": {
                    key: value for key, value in self.config.items() if key != "init"
                }
            },
        )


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
    assert summary["sky_field"]["field"]["length_px"] == record["field"]["length_px"]
    assert summary["sky_field"]["field"]["reach_px"] == record["field"]["reach_px"]
    assert summary["sky_field"]["flags"] == record["flags"]

    for flag in record["flags"]:
        assert "Flag of the widths" in text
    assert summary["preparation"]["noise"]["field_widths_mandatory"] is True
    assert summary["likelihood"]["correlation_estimator"] == (
        "field_separated_sky_autocovariance_v1"
    )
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
    sky_field, failure = real_fit._estimate_field(inputs)
    names = list(products.posterior.posterior.parameter_names)
    record = real_fit._sky_field_widths(
        inputs,
        None,
        PosteriorSamples(
            samples=np.ones((3, len(names))),
            weights=np.ones(3),
            parameter_names=names,
        ),
        sky_field=sky_field,
        field_failure=failure,
    )

    assert sky_field is None
    assert record["status"] == "failed"
    assert "Fewer than three lag lengths" in record["reason"]
    assert real_fit._sky_field_summary(record)["status"] == "failed"
    assert (
        "NOT computed"
        in real_fit._sky_field_text(real_fit._sky_field_summary(record))[0]
    )


def test_a_field_that_the_sky_cannot_give_completes_the_fit_as_failed(
    fitted, tmp_path, monkeypatch
):
    # From the start of a fit to its reuse: the field is fitted before any
    # output, and the sky of the image cannot give it, a condition of the
    # data. The fit warns of it when it starts, runs, with a sampler that
    # draws the posterior from the prior, and is completed with the status
    # failed and its reason; the loader reads it only when told to, and a
    # second run reuses it without fitting again, with a warning.
    forget_kept_headers()
    project = tmp_path / "project"
    shutil.copytree(fitted[0], project)
    shutil.rmtree(project / "runs" / "galaxy" / "fits")
    reason = (
        "The field cannot be fitted to the sky of the image: Fewer than three "
        "lag lengths of the region"
    )

    def fails(*args, **kwargs):
        raise ValueError("Fewer than three lag lengths of the region")

    monkeypatch.setattr(sky_field_module, "estimate_sky_field", fails)
    monkeypatch.setattr(real_fit, "make_sampler", _PriorDraws)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        products = real_fit.run_real_fit_from_preparation(
            _config(), project_root=project
        )

    folder = _folder(project)
    marker = json.loads((folder / "COMPLETE.json").read_text())
    summary = json.loads((folder / "fit_summary.json").read_text())
    record = json.loads((folder / real_fit.SKY_FIELD_FILE).read_text())
    text = (folder / "fit_summary.txt").read_text()
    messages = [str(item.message) for item in caught if item.category is RuntimeWarning]

    assert record == {"status": "failed", "reason": reason}
    assert marker["sky_field"] == summary["sky_field"]["status"] == "failed"
    assert marker["status"] == real_fit.FIT_STATUS_COMPLETE
    assert (
        "Sky-field widths: mandatory and NOT computed; the intervals are those of "
        f"the posterior only: {reason}"
    ) in text
    assert (
        "The widths of the large-scale sky field are mandatory for this image and "
        f"will not be computed: {reason}"
    ) in messages
    assert (
        "The widths of the large-scale sky field of 'single_sersic' are mandatory "
        f"and were not computed: {reason}"
    ) in messages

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

    def no_fit(**kwargs):
        raise AssertionError("the finished fit was fitted again")

    monkeypatch.setattr(real_fit, "_execute_single_model_fit", no_fit)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reused = real_fit.run_real_fit_from_preparation(_config(), project_root=project)

    messages = [str(item.message) for item in caught if item.category is RuntimeWarning]
    end = (
        " is reused, and the widths of its large-scale sky field, mandatory for "
        f"this image, were not computed ({real_fit.SKY_FIELD_FILE} says why)."
    )

    assert any(
        message.startswith("The finished fit of 'single_sersic' in ")
        and message.endswith(end)
        for message in messages
    )

    for read in (loaded, reused):
        assert read.model_name == "single_sersic"
        assert read.chi2 == products.chi2

    forget_kept_headers()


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


def test_widths_that_the_fit_cannot_give_complete_it_as_failed(
    fitted, tmp_path, monkeypatch
):
    forget_kept_headers()
    project = tmp_path / "project"
    shutil.copytree(fitted[0], project)

    def fails(*args, **kwargs):
        raise ValueError(
            "Every parameter needs a positive posterior standard deviation"
        )

    monkeypatch.setattr(sky_field_module, "sky_field_uncertainty", fails)
    config = _config()
    config["outputs"] = {**config["outputs"], "overwrite": True}

    with pytest.warns(RuntimeWarning, match="were not computed"):
        real_fit.run_real_fit_from_preparation(config, project_root=project)

    folder = _folder(project)
    marker = json.loads((folder / "COMPLETE.json").read_text())
    summary = json.loads((folder / "fit_summary.json").read_text())
    record = json.loads((folder / real_fit.SKY_FIELD_FILE).read_text())

    assert marker["sky_field"] == summary["sky_field"]["status"] == "failed"
    assert "positive posterior standard deviation" in record["reason"]
    assert record["field"]["length_px"] > 0

    with pytest.raises(ValueError, match="allow_without_field_widths"):
        real_fit.load_prepared_fit_products(
            _config(), "single_sersic", project_root=project, allow_unreliable=True
        )

    forget_kept_headers()


def test_a_calibration_that_the_widths_would_refuse_stops_before_sampling(
    fitted, tmp_path, monkeypatch
):
    forget_kept_headers()
    project = tmp_path / "project"
    shutil.copytree(fitted[0], project)
    inputs = adapter.load_fit_inputs(_config(), project_root=project)
    wrong = sky_field_module.CorrelatedGaussianNoiseCalibration(
        correlation_kernel=np.array(inputs.correlation_kernel),
        metadata={"estimator": "masked_sky_autocovariance_v1"},
    )

    def never(*args, **kwargs):
        raise AssertionError("the sampler was reached")

    monkeypatch.setattr(adapter, "field_calibration", lambda inputs: wrong)
    monkeypatch.setattr(real_fit, "make_sampler", never)
    config = _config()
    config["outputs"] = {**config["outputs"], "overwrite": True}
    folder = _folder(project)
    before = {
        name: (folder / name).read_bytes()
        for name in ("COMPLETE.json", "fit_summary.json")
    }

    with pytest.raises(ValueError, match="counted twice"):
        real_fit.run_real_fit_from_preparation(config, project_root=project)

    assert {name: (folder / name).read_bytes() for name in before} == before

    forget_kept_headers()


def test_each_flag_of_the_widths_has_its_line():
    lines = real_fit._sky_field_text(
        {
            "status": "computed",
            "widths": {"re": 0.5},
            "widths_over_posterior": {"re": 1.25},
            "flags": ["estimate_not_converged", "field_length_at_bound"],
        }
    )

    assert (
        "Flag of the widths: the search for the maximum-likelihood estimate did "
        "not converge"
    ) in lines
    assert "Flag of the widths: the length of the field ended on a bound" in lines
    assert lines[-1] == f"Limit: {real_fit.SKY_FIELD_LIMIT}"


def test_an_error_of_the_code_in_the_widths_stops_the_fit(fitted, monkeypatch):
    # Only a ValueError, a condition of the data, makes the widths «failed»;
    # any other error is an error of the code and propagates.
    project, products = fitted
    inputs = adapter.load_fit_inputs(_config(), project_root=project)
    sky_field = sky_field_module.estimate_sky_field(
        inputs.sky_square, inputs.sky_region, sky_scale=inputs.sky_scale
    )

    def broken(*args, **kwargs):
        raise TypeError("an error of the code")

    monkeypatch.setattr(sky_field_module, "sky_field_uncertainty", broken)

    with pytest.raises(TypeError, match="an error of the code"):
        real_fit._sky_field_widths(
            inputs,
            None,
            products.posterior.posterior,
            sky_field=sky_field,
        )
