"""The fit of one observation on the stored products of the new preparation.

One chain of the stages runs once for the module (:mod:`preparation_chain`);
each test works on a copy of its project. The tests check that the fit runs
on the products in the fast mode and records them, reuses a finished fit only
on the same products, also through a configuration in a YAML file, resumes an
interrupted evidence fit only on the same products, fits two models and
compares them, refuses what this path does not read before writing anything,
builds the order of the factorization that the noise stage chose when the
configuration states no likelihood, records the factorization check after
each fit and warns of the factors outside its tolerance without stopping the
fit, signs its checkpoint with the identities of the products and the
fingerprint of the factorization, resolves its ``fit`` section as the reader
of the runner does, and that the stages can be imported before the fit.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

import baymorph.analysis.factorization_widths as factorization_widths_module
from baymorph.likelihood.vecchia_gaussian import build_vecchia_factorization
from baymorph.pipeline import real_fit
from baymorph.pipeline.config import (
    DEFAULT_CONFIG,
    load_config,
    resolve_config,
    resolve_fit_section,
)
from baymorph.pipeline.vecchia_factorization import DEFAULT_MIN_CONDITIONAL_VARIANCE
from baymorph.preparation import fit_inputs as adapter
from baymorph.preparation.noise import VECCHIA_TOLERANCE, order_templates
from baymorph.preparation.opening import forget_kept_headers
from baymorph.preparation.store import StageProduct
from baymorph.results import EvidenceEstimate, InferenceResult, PosteriorSamples

from preparation_chain import CONFIG, FIT, build_chain  # noqa: E402

REPOSITORY = Path(__file__).resolve().parents[1]
"""The folder of the repository."""

DOCS = REPOSITORY / "docs" / "reference" / "API.md"
"""The page of the documentation that holds the script of this fit."""

SECTION = "## Fitting the products of the new preparation"
"""The heading of the section of that page on this fit."""


def _config(**sections) -> dict:
    """Return the configuration of the chain with a fit section and changes."""
    config = copy.deepcopy(CONFIG)
    config["fit"] = copy.deepcopy(FIT)
    config.update(copy.deepcopy(sections))

    return config


@pytest.fixture(scope="module")
def chain(tmp_path_factory, psf_reference):
    """Run the stages once on the synthetic image and save their products."""
    return build_chain(tmp_path_factory.mktemp("chain"), psf_reference)


@pytest.fixture(scope="module")
def fitted(chain, tmp_path_factory):
    """Fit the products of the chain once, in a copy of its project."""
    forget_kept_headers()
    project = tmp_path_factory.mktemp("fitted") / "project"
    shutil.copytree(chain.root, project)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        products = real_fit.run_real_fit_from_preparation(
            _config(), project_root=project
        )

    forget_kept_headers()
    RUN_WARNINGS[:] = [
        str(item.message) for item in caught if item.category is RuntimeWarning
    ]

    return project, products


@pytest.fixture
def project(fitted, tmp_path) -> Path:
    """Return a copy of the fitted project, for one test."""
    forget_kept_headers()
    copy_of = tmp_path / "project"
    shutil.copytree(fitted[0], copy_of)

    yield copy_of

    forget_kept_headers()


RUN_WARNINGS: list[str] = []
"""The run-time warnings of the fit of the module, which ``fitted`` records."""


def fitted_warnings() -> list[str]:
    """Return the run-time warnings of the module's fit."""
    return list(RUN_WARNINGS)


def _fit_folder(project: Path) -> Path:
    return project / "runs" / "galaxy" / "fits" / "single_sersic" / "fast"


def _choose(project: Path, order: int) -> None:
    """Make the stored noise product choose ``order``, with an entry for it.

    As on an image where the orders before ``order`` fail on the kernel,
    their entries take the factor 1.08 for the template ``constant``, above
    the tolerance, and no replica kernel tried, as the stage records an order
    whose kernel fails. The entry of ``order`` is the stage's own entry at 24
    with the factors ``1 + 0.001 k`` on the kernel for the k-th template of
    the stage, within the tolerance on both sides, and 20 accepted replica
    kernels whose largest factors, 1.0, all pass.
    """
    store = adapter.preparation_store(CONFIG, project_root=project)
    noise = store.load("noise")
    record = json.loads(json.dumps(dict(noise.record), default=dict))
    names = list(order_templates((3, 3), 1.0, 1.0))
    factors = {name: 1.0 + 0.001 * index for index, name in enumerate(names)}
    orders = record["order"]["orders"]
    stage_entry = dict(orders["24"])

    for key in list(orders):
        if int(key) < order:
            failing = dict(orders[key]["factors"], constant=1.08)
            orders[key] = {
                "factors": failing,
                "smallest": min(failing.values()),
                "largest": max(failing.values()),
                "passes": False,
                "replica_share": None,
            }

    orders[str(order)] = {
        **stage_entry,
        "factors": factors,
        "smallest": min(factors.values()),
        "largest": max(factors.values()),
        "passes": True,
        "replica_share": 1.0,
        "replica_smallest": [1.0] * 20,
        "replica_largest": [1.0] * 20,
        "replicas": 20,
        "replicas_accepted": 20,
        "replicas_passed": 20,
        "replicas_rejected": 0,
        "replicas_refused": 0,
        "rejected_replicas": [],
        "refused_replicas": [],
        "refusal_messages": [],
    }
    record["order"]["chosen"] = order
    store.save(
        StageProduct(
            stage="noise",
            version=noise.version,
            identity=noise.identity,
            record=record,
            arrays=dict(noise.arrays),
        ),
        overwrite=True,
    )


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


class _UnreliableDraws(_PriorDraws):
    """The draws of :class:`_PriorDraws`, returned as a fast fit that its
    checks mark unreliable."""

    def fit(self, progress_label=None):
        result = super().fit(progress_label)

        return InferenceResult(
            posterior=result.posterior,
            diagnostics={
                "backend": "fast",
                "reliable": False,
                "flags": ["several_modes"],
            },
            provenance=result.provenance,
        )


class _CheckpointedDraws(_PriorDraws):
    """The draws of :class:`_PriorDraws`, after writing a file where Nautilus
    keeps its checkpoint, as a run of the evidence mode leaves one."""

    def fit(self, progress_label=None):
        Path(self.config["init"]["filepath"]).write_bytes(b"a checkpoint")

        return super().fit(progress_label)


class _ModelDraws(_PriorDraws):
    """The draws of :class:`_PriorDraws`, with the evidence -1234.5 - d/2 for
    a model of d parameters, so that two models have different evidences."""

    def fit(self, progress_label=None):
        result = super().fit(progress_label)

        return InferenceResult(
            posterior=result.posterior,
            evidence=EvidenceEstimate(
                logz=-1234.5 - 0.5 * len(self.problem.parameter_names),
                method="nautilus",
                uncertainty=0.25,
                uncertainty_kind="bootstrap",
            ),
            diagnostics={},
            provenance=result.provenance,
        )


def _evidence_config() -> dict:
    """Return the configuration of the chain with an evidence fit whose signed
    checkpoint lies in the folder of its model."""
    config = _config()
    del config["fit"]["fast"]
    config["fit"]["mode"] = "evidence"
    config["fit"]["sampler"] = {
        "name": "nautilus",
        "seed": 5,
        "init": {"n_live": 100, "filepath": "auto"},
        "execution": {"processes": 1, "progress": False},
    }

    return config


# --- The fit ---------------------------------------------------------------------


def test_a_fast_fit_runs_on_the_products_and_records_them(chain, fitted):
    project, products = fitted
    folder = _fit_folder(project)
    summary = json.loads((folder / "fit_summary.json").read_text())
    marker = json.loads((folder / "COMPLETE.json").read_text())
    resolved = yaml.safe_load((folder / "config_resolved.yaml").read_text())
    text = (folder / "fit_summary.txt").read_text()
    identities = {
        stage: product.identity for stage, product in chain.stages.__dict__.items()
    }

    assert products.model_name == "single_sersic"
    assert np.isfinite(products.reduced_chi2)
    assert sorted(path.name for path in folder.iterdir()) == [
        "COMPLETE.json",
        "best_model_image.npy",
        "best_parameters.json",
        "config_resolved.yaml",
        "fit_summary.json",
        "fit_summary.txt",
        "noise.npy",
        "norm_residual.npy",
        "posterior.npz",
        "residual.npy",
    ]
    recorded = summary["preparation"]["products"]

    assert summary["preparation"]["kind"] == "stages"
    assert summary["preparation"]["store"] == {
        "path": "runs/galaxy/preparation",
        "inside_project": True,
    }
    assert {stage: recorded[stage]["identity"] for stage in recorded} == {
        "opening": identities["opened"],
        "target": identities["target"],
        "cutout": identities["cutout"],
        "excluded_pixels": identities["excluded"],
        "sky": identities["sky"],
        "fitting_mask": identities["mask"],
        "noise": identities["noise"],
        "gain": identities["gain"],
        "psf": identities["psf"],
    }
    assert summary["preparation"]["noise"]["vecchia_order_used"] == 24
    assert summary["likelihood"]["effective_gain"]["value"] == 2.0
    assert summary["likelihood"]["effective_gain_origin"]["state"] == "declared"
    assert marker["preparation"]["identities"] == {
        stage: recorded[stage]["identity"] for stage in recorded
    }
    assert marker["preparation"]["manifests"] == {
        stage: recorded[stage]["manifest_sha256"] for stage in recorded
    }
    assert (
        resolved["preparation_products"]["identities"]
        == (marker["preparation"]["identities"])
    )
    assert resolved["preparation"]["masking"]["contaminant_rule"] == "local_excess"
    assert resolved["fit"]["mode"] == "fast"
    assert resolved["data"]["image_path"] == "galaxy.fits"

    # The noise stage chose 24 neighbours, and the window on which it chose
    # holds the whole cutout here: the factorization of the fit, which the
    # marker, the summary and the resolved configuration record, is the one
    # that the stage built at 24.
    order = chain.stages.noise.record["order"]
    factorization = marker["preparation"]["factorization"]
    compared = (
        "valid_pixels",
        "correlation_logdet",
        "correlation_kernel_sha256",
        "valid_mask_sha256",
    )

    assert order["chosen"] == 24
    assert factorization["max_neighbors"] == 24
    assert factorization["min_conditional_variance"] == (
        DEFAULT_MIN_CONDITIONAL_VARIANCE
    )
    assert {key: factorization[key] for key in compared} == {
        key: order["factorization"][key] for key in compared
    }
    assert summary["preparation"]["noise"]["factorization"] == factorization
    assert resolved["preparation_products"]["factorization"] == factorization
    assert resolved["fit"]["likelihood"]["factorization"] == {
        "type": "nearest_neighbor",
        "max_neighbors": 24,
    }

    factors = order["orders"]["24"]["factors"].values()

    assert order["orders"]["24"]["replica_share"] == 1.0
    assert "Preparation: the products of the new stages" in text
    assert (
        "nearest neighbours 24 (the noise stage chose 24: calibration factors of "
        f"the templates on the kernel from {min(factors):.4f} to "
        f"{max(factors):.4f}, passing on 100% of the accepted replica kernels)"
    ) in text
    assert str(project) not in json.dumps(summary["preparation"])
    assert not (project / "runs" / "galaxy" / "image_preparation").exists()
    assert summary["sky_field"]["status"] == "not_applicable"
    opening = adapter.preparation_store(CONFIG, project_root=project).load("opening")

    assert summary["preparation"]["opening"]["reading"] == json.loads(
        json.dumps(dict(opening.record)["reading"], default=dict)
    )

    # Every warning of the stages is shown when the fit starts, and listed.
    gain_warnings = [
        warning for warning in chain.stages.gain.warnings if "contradicts" in warning
    ]

    assert gain_warnings
    assert all(warning in fitted_warnings() for warning in gain_warnings)
    assert all(
        f"Warning of the preparation: {warning}" in text for warning in gain_warnings
    )
    assert marker["sky_field"] == "not_applicable"
    assert not (folder / real_fit.SKY_FIELD_FILE).exists()


def test_the_saved_fit_reads_back_without_the_products_of_the_preparation(
    fitted,
):
    project, products = fitted
    loaded = real_fit.load_prepared_fit_products(
        _config(), "single_sersic", project_root=project, allow_unreliable=True
    )

    assert np.array_equal(loaded.best_model_image, products.best_model_image)
    assert np.array_equal(loaded.noise, products.noise)
    assert loaded.best_parameters == pytest.approx(products.best_parameters)


def test_the_loader_reads_only_a_completed_fit_of_this_path(project):
    marker = _fit_folder(project) / "COMPLETE.json"
    record = json.loads(marker.read_text())
    del record["preparation"]
    marker.write_text(json.dumps(record))

    with pytest.raises(ValueError, match="names no products"):
        real_fit.load_prepared_fit_products(
            _config(), "single_sersic", project_root=project, allow_unreliable=True
        )

    marker.unlink()

    with pytest.raises(ValueError, match="not completed"):
        real_fit.load_prepared_fit_products(
            _config(), "single_sersic", project_root=project, allow_unreliable=True
        )


def test_the_loader_reads_the_fit_of_another_configuration_only_when_told_to(fitted):
    project, products = fitted
    config = _config()
    config["fit"]["priors"]["single_sersic"]["n"]["upper"] = 4.0
    keywords = {"project_root": project, "allow_unreliable": True}

    with pytest.raises(
        ValueError, match=r"differs in fit\.priors\.single_sersic\.n\.upper\. Give"
    ):
        real_fit.load_prepared_fit_products(config, "single_sersic", **keywords)

    # The error names the saved configuration, which reads its own fit back.
    saved = _fit_folder(project) / "config_resolved.yaml"

    for given, allowed in ((config, True), (saved, False)):
        loaded = real_fit.load_prepared_fit_products(
            given, "single_sersic", allow_other_configuration=allowed, **keywords
        )

        assert np.array_equal(loaded.best_model_image, products.best_model_image)


def test_a_finished_fit_is_reused_only_on_the_same_products(project, monkeypatch):
    def no_fit(**kwargs):
        raise AssertionError("the finished fit was fitted again")

    monkeypatch.setattr(real_fit, "_execute_single_model_fit", no_fit)
    reused = real_fit.run_real_fit_from_preparation(_config(), project_root=project)

    assert reused.model_name == "single_sersic"

    store = adapter.preparation_store(CONFIG, project_root=project)
    gain = store.load("gain")
    record = json.loads(json.dumps(dict(gain.record), default=dict))
    record["warnings"] = list(record.get("warnings", [])) + ["other bytes"]
    store.save(
        StageProduct(
            stage="gain", version=gain.version, identity=gain.identity, record=record
        ),
        overwrite=True,
    )

    # The same identity with other bytes: its manifest differs.
    with pytest.raises(FileExistsError, match="on other products"):
        real_fit.run_real_fit_from_preparation(_config(), project_root=project)

    store.save(
        StageProduct(
            stage="gain", version=gain.version, identity="5" * 64, record=record
        ),
        overwrite=True,
    )

    with pytest.raises(FileExistsError, match="on other products"):
        real_fit.run_real_fit_from_preparation(_config(), project_root=project)


def test_a_fit_is_reused_and_read_back_through_a_yaml_configuration(
    fitted, project, tmp_path, monkeypatch
):
    # The configuration of the module's fit, written to a YAML file and given
    # by its path: the finished fit is reused without fitting again, and the
    # loader reads it back.
    _, products = fitted
    path = tmp_path / "fit_config.yaml"
    path.write_text(yaml.safe_dump(_config(), sort_keys=False))

    def no_fit(**kwargs):
        raise AssertionError("the finished fit was fitted again")

    monkeypatch.setattr(real_fit, "_execute_single_model_fit", no_fit)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        reused = real_fit.run_real_fit_from_preparation(path, project_root=project)

    loaded = real_fit.load_prepared_fit_products(
        path, "single_sersic", project_root=project, allow_unreliable=True
    )

    for read in (reused, loaded):
        assert read.model_name == "single_sersic"
        assert read.chi2 == products.chi2
        assert np.array_equal(read.best_model_image, products.best_model_image)


def test_an_interrupted_evidence_fit_resumes_only_on_the_same_products(
    chain, tmp_path, monkeypatch
):
    # An evidence fit leaves its signed checkpoint, written here by a sampler
    # that draws the posterior from the prior, and is interrupted before its
    # completion marker. Run again on the same products, it is not refused
    # and completes. After one product of the preparation is saved again with
    # other bytes under its identity, its manifest differs, and so does the
    # signature of the problem: the run is refused before any of the products
    # of the fit changes, and no marker is written.
    forget_kept_headers()
    project = tmp_path / "project"
    shutil.copytree(chain.root, project)
    monkeypatch.setattr(real_fit, "make_sampler", _CheckpointedDraws)
    config = _evidence_config()
    folder = project / "runs" / "galaxy" / "fits" / "single_sersic"
    signature = folder / "nautilus_checkpoint.hdf5.target.json"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        real_fit.run_real_fit_from_preparation(config, project_root=project)
        signed = signature.read_bytes()
        (folder / "COMPLETE.json").unlink()
        resumed = real_fit.run_real_fit_from_preparation(config, project_root=project)

    marker = json.loads((folder / "COMPLETE.json").read_text())

    assert (folder / "nautilus_checkpoint.hdf5").is_file()
    assert signature.read_bytes() == signed
    assert resumed.model_name == "single_sersic"
    assert marker["status"] == real_fit.FIT_STATUS_COMPLETE

    (folder / "COMPLETE.json").unlink()
    store = adapter.preparation_store(CONFIG, project_root=project)
    gain = store.load("gain")
    record = json.loads(json.dumps(dict(gain.record), default=dict))
    record["warnings"] = list(record.get("warnings", [])) + ["other bytes"]
    store.save(
        StageProduct(
            stage="gain", version=gain.version, identity=gain.identity, record=record
        ),
        overwrite=True,
    )
    before = {path.name: path.read_bytes() for path in folder.iterdir()}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        with pytest.raises(RuntimeError) as refusal:
            real_fit.run_real_fit_from_preparation(config, project_root=project)

    assert "Nautilus checkpoint does not match the current scientific problem" in (
        str(refusal.value)
    )
    assert "was refused before any of its products changed" in str(refusal.value)
    assert not (folder / "COMPLETE.json").exists()
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before
    forget_kept_headers()


def test_two_models_are_compared_and_both_fits_are_then_reused(
    chain, tmp_path, monkeypatch
):
    # Two models in the evidence mode, with a sampler that draws the posterior
    # from the prior and gives a model of d parameters the evidence
    # -1234.5 - d/2: both fits are marked with the products they read, the
    # comparison is written from their evidences, and a second call reuses
    # both fits without fitting again and writes the same comparison.
    forget_kept_headers()
    project = tmp_path / "project"
    shutil.copytree(chain.root, project)
    monkeypatch.setattr(real_fit, "make_sampler", _ModelDraws)
    config = _evidence_config()
    priors = copy.deepcopy(DEFAULT_CONFIG["fit"]["priors"]["double_sersic"])

    for name in ("flux_bulge", "flux_disk"):
        priors[name] = {"type": "log_uniform", "lower": 100.0, "upper": 1.0e5}

    for name, reference in (("x0", "target_x"), ("y0", "target_y")):
        priors[name] = {
            "type": "uniform",
            "lower": -3.0,
            "upper": 3.0,
            "relative_to": reference,
        }

    config["fit"]["priors"]["double_sersic"] = priors
    config["fit"]["models"] = ["single_sersic", "double_sersic"]
    config["fit"]["comparison"] = {"enabled": True, "metric": "bayes_factor"}
    fits = project / "runs" / "galaxy" / "fits"
    comparison = project / "runs" / "galaxy" / "model_comparison" / "bayes_factor.json"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        products = real_fit.run_real_fit_from_preparation(config, project_root=project)

    markers = {
        name: json.loads((fits / name / "COMPLETE.json").read_text())
        for name in ("single_sersic", "double_sersic")
    }
    logz = {
        name: -1234.5 - 0.5 * len(products[name].posterior.posterior.parameter_names)
        for name in markers
    }
    record = json.loads(comparison.read_text())
    delta = logz["double_sersic"] - logz["single_sersic"]

    assert sorted(products) == ["double_sersic", "single_sersic"]
    assert logz["double_sersic"] != logz["single_sersic"]

    for marker in markers.values():
        assert marker["status"] == real_fit.FIT_STATUS_COMPLETE
        assert marker["preparation"]["kind"] == "stages"
        assert marker["preparation"] == markers["single_sersic"]["preparation"]

    assert {name: marker["logz"] for name, marker in markers.items()} == logz
    assert record["logz"] == logz
    assert record["delta_logz"] == {"double_sersic_minus_single_sersic": delta}
    assert record["log_bayes_factor"] == {"double_sersic_over_single_sersic": delta}
    assert record["bayes_factor"]["double_sersic_over_single_sersic"] == (
        pytest.approx(np.exp(delta), rel=1e-12)
    )
    assert [row["model"] for row in record["ranking"]] == [
        "single_sersic",
        "double_sersic",
    ]
    assert record["config_sha256"] == {
        name: marker["config_sha256"] for name, marker in markers.items()
    }
    assert set(record["inputs"]) == {
        "data",
        "likelihood",
        "mask",
        "noise",
        "preparation",
        "psf",
    }

    written = comparison.read_bytes()

    def no_fit(**kwargs):
        raise AssertionError("a finished fit was fitted again")

    monkeypatch.setattr(real_fit, "_execute_single_model_fit", no_fit)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        reused = real_fit.run_real_fit_from_preparation(config, project_root=project)

    assert sorted(reused) == ["double_sersic", "single_sersic"]
    assert comparison.read_bytes() == written
    forget_kept_headers()


def test_the_old_loader_never_reloads_a_fit_of_this_path(fitted):
    project, _ = fitted
    folder = _fit_folder(project)
    old = resolve_config(
        {
            "object": {"name": "galaxy"},
            "data": {"image_path": str(project / "galaxy.fits")},
            "outputs": {"root": str(project / "runs")},
            "fit": FIT,
        }
    )
    model_config = real_fit._single_model_fit_config(old, "single_sersic")

    with pytest.raises(FileExistsError, match="another configuration"):
        real_fit._load_completed_model_fit(
            model_config,
            model_name="single_sersic",
            completion_path=folder / "COMPLETE.json",
        )


# --- The factorization check -------------------------------------------------------


def test_the_fit_records_its_factorization_check(fitted):
    # The kernel of the chain is nearly white, its calibration factors at 24
    # neighbours within [1.0015, 1.0202] on the templates: the check is made
    # at the posterior median of the fit, on the factorization of the fit,
    # and every factor lies within the tolerance of the noise stage, so
    # nothing is warned about.
    project, products = fitted
    folder = _fit_folder(project)
    summary = json.loads((folder / "fit_summary.json").read_text())
    text = (folder / "fit_summary.txt").read_text()
    check = summary["factorization_check"]
    posterior = products.posterior.posterior
    names = list(posterior.parameter_names)
    factors = check["factors"]

    assert check["status"] == "computed"
    assert check["tolerance"] == VECCHIA_TOLERANCE == 1.05
    assert check["max_neighbors"] == 24
    assert check["valid_pixels"] == (
        summary["preparation"]["noise"]["factorization"]["valid_pixels"]
    )
    assert check["point"]["kind"] == "posterior_median"
    assert list(check["point"]["values"]) == list(factors) == names
    assert check["outside"] == []
    assert all(1.0 / 1.05 <= value <= 1.05 for value in factors.values())
    assert check["prior_bound_contacts"] == {}

    for name in names:
        if name != "theta":
            assert check["point"]["values"][name] == pytest.approx(
                posterior.summary(name)["median"], rel=1e-12
            )

        assert factors[name] == pytest.approx(
            check["true_widths"][name] / check["reported_widths"][name], rel=1e-12
        )

    smallest = min(factors, key=factors.get)
    largest = max(factors, key=factors.get)

    assert (
        "Factorization check, at the posterior median: the true width of each "
        "parameter over the width that the factorization reports lies from "
        f"{factors[smallest]:.4f} ({smallest}) to {factors[largest]:.4f} "
        f"({largest}), with 24 nearest neighbours and the tolerance [1/1.05, 1.05]"
    ) in text
    assert "outside the tolerance" not in text
    assert not any("factorization check" in warning for warning in fitted_warnings())


def test_factors_outside_the_tolerance_are_warned_about_and_the_fit_completes(
    chain, tmp_path, monkeypatch
):
    # A tolerance of 1 + 1e-12 leaves outside it every factor that is not 1 to
    # within 1e-12: the fit warns of them, names them in its summary and its
    # text, and completes with its marker. The sampler draws the posterior
    # from the prior, so that the fit runs to its end in a moment.
    forget_kept_headers()
    project = tmp_path / "project"
    shutil.copytree(chain.root, project)
    limit = 1.0 + 1.0e-12
    monkeypatch.setattr(real_fit, "_factorization_tolerance", lambda: limit)
    monkeypatch.setattr(real_fit, "make_sampler", _PriorDraws)

    with pytest.warns(RuntimeWarning, match="finds factors outside") as caught:
        products = real_fit.run_real_fit_from_preparation(
            _config(), project_root=project
        )

    folder = _fit_folder(project)
    summary = json.loads((folder / "fit_summary.json").read_text())
    marker = json.loads((folder / "COMPLETE.json").read_text())
    text = (folder / "fit_summary.txt").read_text()
    check = summary["factorization_check"]
    outside = [
        name
        for name, factor in check["factors"].items()
        if not 1.0 / limit <= factor <= limit
    ]
    pairs = ", ".join(f"{name} {check['factors'][name]:.4f}" for name in outside)
    messages = [
        str(item.message)
        for item in caught
        if "factorization check" in str(item.message)
    ]

    assert check["status"] == "computed"
    assert check["tolerance"] == limit
    assert outside
    assert check["outside"] == outside
    assert marker["mode"] == "fast"
    assert marker["status"] == real_fit.FIT_STATUS_COMPLETE
    assert products.model_name == "single_sersic"
    assert messages == [
        "The factorization check of 'single_sersic' finds factors outside "
        f"[1/{limit:.12g}, {limit:.12g}] at the posterior median: {pairs}, the "
        "ratio of the true width of each parameter under the exact correlation "
        "of the likelihood's kernel, up to lag 8, to the width that the "
        "factorization reports. The widths of the fit are not corrected by them."
    ]
    assert (
        f"Factorization check: outside the tolerance, {pairs}; the widths of the "
        "fit are not corrected"
    ) in text
    forget_kept_headers()


@pytest.mark.parametrize(
    ("mode", "sampler", "status"),
    [
        ("evidence", _PriorDraws, real_fit.FIT_STATUS_COMPLETE),
        ("fast", _UnreliableDraws, real_fit.FIT_STATUS_UNRELIABLE),
    ],
)
def test_the_check_is_made_in_both_modes_and_on_an_unreliable_fast_fit(
    chain, tmp_path, monkeypatch, mode, sampler, status
):
    # With samplers that draw the posterior from the prior, so that a fit runs
    # to its end in a moment: the check is recorded in the evidence mode and
    # on a fast fit that its checks mark unreliable.
    forget_kept_headers()
    project = tmp_path / "project"
    shutil.copytree(chain.root, project)
    monkeypatch.setattr(real_fit, "make_sampler", sampler)
    config = _config()
    folder = _fit_folder(project)

    if mode == "evidence":
        del config["fit"]["fast"]
        config["fit"]["mode"] = "evidence"
        config["fit"]["sampler"] = {
            "name": "nautilus",
            "seed": 5,
            "init": {"n_live": 100, "filepath": "auto"},
            "execution": {"processes": 1, "progress": False},
        }
        folder = folder.parent

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        real_fit.run_real_fit_from_preparation(config, project_root=project)

    summary = json.loads((folder / "fit_summary.json").read_text())
    marker = json.loads((folder / "COMPLETE.json").read_text())

    assert marker["mode"] == mode
    assert marker["status"] == status
    assert summary["factorization_check"]["status"] == "computed"
    assert summary["factorization_check"]["max_neighbors"] == 24
    forget_kept_headers()


def test_an_error_of_the_code_in_the_check_stops_the_fit_before_its_marker(
    chain, tmp_path, monkeypatch
):
    # Only a median on a bound of its prior and factors that the image cannot
    # define, conditions of the data, become a status of the check; any other
    # error is an error of the code and stops the fit before its summary and
    # its completion marker are written.
    forget_kept_headers()
    project = tmp_path / "project"
    shutil.copytree(chain.root, project)

    def broken(*args, **kwargs):
        raise TypeError("an error of the code")

    monkeypatch.setattr(factorization_widths_module, "factorization_check", broken)
    monkeypatch.setattr(real_fit, "make_sampler", _PriorDraws)

    with pytest.raises(TypeError, match="an error of the code"):
        real_fit.run_real_fit_from_preparation(_config(), project_root=project)

    folder = _fit_folder(project)

    assert (folder / "config_resolved.yaml").is_file()
    assert not (folder / "COMPLETE.json").exists()
    assert not (folder / "fit_summary.json").exists()
    forget_kept_headers()


def test_a_check_that_was_not_made_says_why():
    at_bound = {
        "status": "at_prior_bound",
        "prior_bound_contacts": {"n": {"side": "upper", "unit_position": 0.9999}},
        "reason": None,
    }
    undefined = {
        "status": "not_computed",
        "prior_bound_contacts": {},
        "reason": "The expected image does not change with ['n'].",
    }
    within = {
        "status": "computed",
        "factors": {"flux": 1.01, "re": 0.99},
        "outside": [],
        "tolerance": 1.05,
        "max_neighbors": 48,
    }

    assert real_fit._factorization_check_text(at_bound) == (
        "Factorization check not made: the posterior median lies on a bound of "
        "the prior of ['n']",
    )
    assert real_fit._factorization_check_warning("single_sersic", at_bound) == (
        "The factorization check of 'single_sersic' was not made: the posterior "
        "median lies on a bound of the prior of ['n'], where the widths have no "
        "linear expansion."
    )
    assert real_fit._factorization_check_text(undefined) == (
        "Factorization check not made: The expected image does not change with "
        "['n'].",
    )
    assert real_fit._factorization_check_warning("single_sersic", undefined) == (
        "The factorization check of 'single_sersic' was not made: The expected "
        "image does not change with ['n']."
    )
    assert real_fit._factorization_check_warning("single_sersic", within) is None
    assert real_fit._factorization_check_text(within) == (
        "Factorization check, at the posterior median: the true width of each "
        "parameter over the width that the factorization reports lies from "
        "0.9900 (re) to 1.0100 (flux), with 48 nearest neighbours and the "
        "tolerance [1/1.05, 1.05]",
    )


def test_a_fit_without_a_likelihood_section_builds_the_order_the_stage_chose(
    chain, tmp_path, monkeypatch
):
    # Independent answer: the order written into the noise product, 48, where
    # the resolved configuration holds its default of 24 neighbours. The fit
    # runs to its end in the evidence mode, with a sampler that draws its
    # posterior from the prior, and the configuration it records, its marker,
    # its summaries and the signature of its checkpoint all give 48.
    forget_kept_headers()
    project = tmp_path / "project"
    shutil.copytree(chain.root, project)
    _choose(project, 48)
    calls = []
    signature = real_fit._real_fit_problem_signature

    def recorded(**kwargs):
        calls.append(kwargs)
        return signature(**kwargs)

    monkeypatch.setattr(real_fit, "_real_fit_problem_signature", recorded)
    monkeypatch.setattr(real_fit, "make_sampler", _PriorDraws)
    config = _config()
    del config["fit"]["fast"]
    config["fit"]["mode"] = "evidence"
    config["fit"]["sampler"] = {
        "name": "nautilus",
        "seed": 5,
        "init": {"n_live": 100, "filepath": "auto"},
        "execution": {"processes": 1, "progress": False},
    }

    assert "likelihood" not in config["fit"]
    assert resolve_fit_section(config)["likelihood"]["factorization"] == {
        "type": "nearest_neighbor",
        "max_neighbors": 24,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        products = real_fit.run_real_fit_from_preparation(config, project_root=project)

    folder = project / "runs" / "galaxy" / "fits" / "single_sersic"
    resolved = yaml.safe_load((folder / "config_resolved.yaml").read_text())
    marker = json.loads((folder / "COMPLETE.json").read_text())
    summary = json.loads((folder / "fit_summary.json").read_text())
    text = (folder / "fit_summary.txt").read_text()

    assert products.model_name == "single_sersic"
    assert resolved["fit"]["likelihood"]["factorization"] == {
        "type": "nearest_neighbor",
        "max_neighbors": 48,
    }
    assert marker["preparation"]["factorization"]["max_neighbors"] == 48
    assert summary["preparation"]["noise"]["vecchia_order_used"] == 48
    assert summary["preparation"]["noise"]["vecchia_order_chosen"] == 48
    assert summary["likelihood"]["vecchia_max_neighbors"] == 48
    assert summary["factorization_check"]["max_neighbors"] == 48
    assert (
        "nearest neighbours 48 (the noise stage chose 48: calibration factors of "
        "the templates on the kernel from 1.0000 to 1.0090, passing on 100% of "
        "the accepted replica kernels)"
    ) in text
    assert len(calls) == 1
    assert calls[0]["likelihood_cfg"]["factorization"]["max_neighbors"] == 48
    assert calls[0]["preparation"]["factorization"] == (
        marker["preparation"]["factorization"]
    )
    forget_kept_headers()


# --- Refusals before any output --------------------------------------------------


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"diagnostics": {"format": "png"}}, "does not read the section"),
        ({"simulation": {}}, "does not read the section"),
    ],
)
def test_sections_without_effect_are_refused_before_any_output(
    chain, tmp_path, change, words
):
    project = tmp_path / "project"
    shutil.copytree(chain.root, project)

    with pytest.raises(ValueError, match=words):
        real_fit.run_real_fit_from_preparation(_config(**change), project_root=project)

    assert not (project / "runs" / "galaxy" / "fits").exists()


@pytest.mark.parametrize(
    ("likelihood", "words"),
    [
        ({"effective_gain": {"source": "declared", "gain": 2.0}}, "gain stage"),
        ({"type": "gaussian"}, "correlated"),
        (
            {"factorization": {"type": "nearest_neighbor", "max_neighbors": 48}},
            "the noise stage chose, 24: leave the key out",
        ),
        (
            {"factorization": {"type": "nearest_neighbor", "max_neighbors": 24}},
            "the noise stage chose, 24: leave the key out",
        ),
    ],
)
def test_a_likelihood_option_this_path_does_not_read_is_refused(
    chain, tmp_path, likelihood, words
):
    project = tmp_path / "project"
    shutil.copytree(chain.root, project)
    config = _config()
    config["fit"]["likelihood"] = likelihood

    with pytest.raises(ValueError, match=words):
        real_fit.run_real_fit_from_preparation(config, project_root=project)

    assert not (project / "runs" / "galaxy" / "fits").exists()


def test_a_folder_with_products_of_the_old_preparation_is_refused(chain, tmp_path):
    project = tmp_path / "project"
    shutil.copytree(chain.root, project)
    old = project / "runs" / "galaxy" / "image_preparation"
    old.mkdir(parents=True)
    (old / "prepared_image.fits").write_bytes(b"old")

    with pytest.raises(ValueError, match="image_preparation"):
        real_fit.run_real_fit_from_preparation(_config(), project_root=project)

    assert not (project / "runs" / "galaxy" / "fits").exists()


def test_a_centre_outside_its_priors_is_refused(chain, tmp_path):
    project = tmp_path / "project"
    shutil.copytree(chain.root, project)
    config = _config()
    priors = config["fit"]["priors"]["single_sersic"]
    priors["x0"] = {
        "type": "uniform",
        "lower": 2.0,
        "upper": 3.0,
        "relative_to": "target_x",
    }

    with pytest.raises(ValueError, match="lies outside"):
        real_fit.run_real_fit_from_preparation(config, project_root=project)

    assert not (project / "runs" / "galaxy" / "fits").exists()


# --- Signature, configuration, imports ---------------------------------------------


def test_the_signature_holds_the_products_only_when_the_fit_read_them(
    monkeypatch,
):
    payloads = []
    digest = real_fit._canonical_json_sha256

    def recorded(payload):
        payloads.append(payload)
        return digest(payload)

    monkeypatch.setattr(real_fit, "_canonical_json_sha256", recorded)
    monkeypatch.setattr(real_fit, "_baymorph_source_signature", lambda: "source")
    monkeypatch.setattr(real_fit, "_checkpoint_runtime_versions", lambda: {})
    problem = _small_problem()
    arguments = {
        "model_name": "single_sersic",
        "problem": problem,
        "likelihood_cfg": {"type": "correlated_gaussian"},
        "data_fit": np.zeros((5, 5)),
        "noise_fit": np.ones((5, 5)),
        "mask_fit": np.zeros((5, 5), dtype=bool),
        "correlation_kernel_fit": None,
    }
    preparation = {"kind": "stages", "identities": {"sky": "a"}, "manifests": {}}
    without = real_fit._real_fit_problem_signature(**arguments)
    first = real_fit._real_fit_problem_signature(**arguments, preparation=preparation)
    preparation["identities"]["sky"] = "b"
    second = real_fit._real_fit_problem_signature(**arguments, preparation=preparation)

    assert "preparation" not in payloads[0]
    assert payloads[1]["preparation"]["identities"] == {"sky": "a"}
    assert len({without, first, second}) == 3


def _small_problem():
    """Return a small inference problem for the signature."""
    from baymorph.fitting import Parameter, ParameterSet
    from baymorph.fitting.model_factories import ObservedModelFactory
    from baymorph.fitting.priors import UniformPrior
    from baymorph.simulation.psf import GaussianPSF

    parameters = ParameterSet([Parameter("flux", prior=UniformPrior(1.0, 2.0))])
    factory = ObservedModelFactory(
        "single_sersic", background_model="constant", psf=GaussianPSF(fwhm=2.5)
    )

    return real_fit._build_image_inference_problem(
        model_factory=factory,
        parameters=parameters,
        likelihood_cfg={"type": "gaussian"},
        data_fit=np.zeros((5, 5)),
        noise_fit=np.ones((5, 5)),
        mask_fit=np.zeros((5, 5), dtype=bool),
    )


def test_the_signature_holds_the_factorization_of_the_fit(
    chain, tmp_path, monkeypatch
):
    # Independent answer: the factorizations that the likelihood module builds
    # with 24 and with 48 neighbours on the fitting mask and the kernel of the
    # products, and the count of the valid pixels of the mask; exact. Two
    # outputs of the same inputs, with likelihood states at 24 and at 48,
    # differ only in that fingerprint, and so do the signatures of the same
    # problem with each of them.
    forget_kept_headers()
    project = tmp_path / "project"
    shutil.copytree(chain.root, project)
    monkeypatch.setattr(real_fit, "_baymorph_source_signature", lambda: "source")
    monkeypatch.setattr(real_fit, "_checkpoint_runtime_versions", lambda: {})
    inputs = adapter.load_fit_inputs(CONFIG, project_root=project)
    _, state = adapter.fit_likelihood(inputs)
    config = _config()
    resolved = {**config, "fit": resolve_fit_section(config)}
    outputs = {}

    for order in (24, 48):
        direct = build_vecchia_factorization(
            inputs.fitting_mask,
            inputs.correlation_kernel,
            max_neighbors=order,
            min_conditional_variance=DEFAULT_MIN_CONDITIONAL_VARIANCE,
        )
        outputs[order] = real_fit._PreparedOutputs.of(
            resolved,
            inputs,
            namespace=project / "runs" / "galaxy",
            likelihood_state=(
                state
                if order == 24
                else dataclasses.replace(state, vecchia_factorization=direct)
            ),
        )
        fingerprint = outputs[order].preparation["factorization"]

        assert fingerprint == {
            "max_neighbors": order,
            "min_conditional_variance": DEFAULT_MIN_CONDITIONAL_VARIANCE,
            "valid_pixels": int(np.count_nonzero(~inputs.fitting_mask)),
            "correlation_logdet": direct.correlation_logdet,
            "correlation_kernel_sha256": direct.correlation_kernel_sha256,
            "valid_mask_sha256": direct.valid_mask_sha256,
            "schema": direct.schema,
            "version": direct.version,
        }
        assert outputs[order].summary["noise"]["factorization"] == fingerprint
        assert outputs[order].summary["noise"]["vecchia_order_used"] == order

    first, second = outputs[24].preparation, outputs[48].preparation
    arguments = {
        "model_name": "single_sersic",
        "problem": _small_problem(),
        "likelihood_cfg": {"type": "correlated_gaussian"},
        "data_fit": np.zeros((5, 5)),
        "noise_fit": np.ones((5, 5)),
        "mask_fit": np.zeros((5, 5), dtype=bool),
        "correlation_kernel_fit": None,
    }

    assert first["factorization"] != second["factorization"]
    assert {key: first[key] for key in first if key != "factorization"} == {
        key: second[key] for key in second if key != "factorization"
    }
    assert real_fit._real_fit_problem_signature(
        **arguments, preparation=first
    ) != real_fit._real_fit_problem_signature(**arguments, preparation=second)
    forget_kept_headers()


def test_the_fit_section_resolves_as_the_reader_of_the_runner_resolves_it():
    configurations = [
        load_config(path)
        for path in sorted((REPOSITORY / "baymorph" / "resources").rglob("*.yaml"))
        if "configs" in path.parts
    ]
    configurations.append(
        {
            "object": {"name": "target"},
            "data": {"image_path": "image.fits", "mask_mode": "union"},
            "outputs": {"root": "elsewhere", "overwrite": True},
            "preparation": {"masking": {"contaminant_growth_pixels": 4}},
            "fit": copy.deepcopy(FIT),
        }
    )

    assert len(configurations) >= 2

    for configuration in configurations:
        assert (
            resolve_fit_section(configuration) == (resolve_config(configuration)["fit"])
        )


@pytest.mark.parametrize(
    "first",
    [
        "baymorph.preparation.noise",
        "baymorph.preparation.psf",
        "baymorph.preparation.fit_inputs",
        "baymorph.pipeline.real_fit",
    ],
)
def test_the_stages_and_the_fit_import_in_any_order(first):
    code = (
        f"import {first}\n"
        "import baymorph.preparation.fit_inputs\n"
        "import baymorph.pipeline.real_fit as real_fit\n"
        "assert callable(real_fit.run_real_fit_from_preparation)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_an_evidence_fit_runs_on_the_products_and_signs_its_checkpoint(
    chain, tmp_path, monkeypatch
):
    # A small Nautilus run, in the complete suite only (scripts/test_fast.sh).
    forget_kept_headers()
    calls = []
    signature = real_fit._real_fit_problem_signature

    def recorded(**kwargs):
        calls.append(kwargs)
        return signature(**kwargs)

    monkeypatch.setattr(real_fit, "_real_fit_problem_signature", recorded)
    project = tmp_path / "project"
    shutil.copytree(chain.root, project)
    config = _config()
    config["fit"]["mode"] = "evidence"
    config["fit"]["sampler"] = {
        "name": "nautilus",
        "seed": 5,
        "init": {"n_live": 100, "filepath": "auto"},
        "run": {"n_eff": 100},
        "execution": {"processes": 1, "progress": False},
    }
    products = real_fit.run_real_fit_from_preparation(config, project_root=project)
    folder = project / "runs" / "galaxy" / "fits" / "single_sersic"
    marker = json.loads((folder / "COMPLETE.json").read_text())
    signature_file = json.loads(
        (folder / "nautilus_checkpoint.hdf5.target.json").read_text()
    )

    assert np.isfinite(products.posterior.logz)
    assert marker["mode"] == "evidence"
    assert marker["evidence_method"] is not None
    assert marker["preparation"]["kind"] == "stages"
    assert len(calls) == 1
    assert calls[0]["preparation"]["identities"] == marker["preparation"]["identities"]
    assert calls[0]["preparation"]["manifests"] == marker["preparation"]["manifests"]
    assert calls[0]["preparation"]["factorization"] == (
        marker["preparation"]["factorization"]
    )
    assert marker["preparation"]["factorization"]["max_neighbors"] == 24
    assert signature_file["signature"].startswith("sha256:")
    assert len(signature_file["signature"]) == len("sha256:") + 64
    assert signature_file["target"]["problem_signature"] == signature(**calls[0])
    forget_kept_headers()


def test_the_documented_script_runs(chain, tmp_path, monkeypatch):
    # The script runs as written in a copy of the project of the chain, with
    # the results of the stages and a fit section defined first.
    forget_kept_headers()
    project = tmp_path / "project"
    shutil.copytree(chain.root, project)
    monkeypatch.chdir(project)
    text = DOCS.read_text(encoding="utf-8")
    body = text.split(SECTION, 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```python\n(.*?)```", body, flags=re.DOTALL)
    namespace = {**vars(chain.stages), "fit": copy.deepcopy(FIT)}

    assert len(blocks) == 1
    exec(compile(blocks[0], str(DOCS), "exec"), namespace)

    products = namespace["products"]
    folder = project / "runs" / "galaxy" / "fits" / "single_sersic" / "fast"

    assert products.model_name == "single_sersic"
    assert (folder / "COMPLETE.json").is_file()
    forget_kept_headers()
