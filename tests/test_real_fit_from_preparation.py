"""The fit of one observation on the stored products of the new preparation.

One chain of the stages runs once for the module (:mod:`preparation_chain`);
each test works on a copy of its project. The tests check that the fit runs
on the products in the fast mode and records them, reuses a finished fit only
on the same products, refuses what this path does not read before writing
anything, builds the order of the factorization that the noise stage chose
when the configuration states no likelihood, signs its checkpoint with the
identities of the products and the fingerprint of the factorization, resolves
its ``fit`` section as the reader of the runner does, and that the stages can
be imported before the fit.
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

from baymorph.likelihood.vecchia_gaussian import build_vecchia_factorization
from baymorph.pipeline import real_fit
from baymorph.pipeline.config import load_config, resolve_config, resolve_fit_section
from baymorph.pipeline.vecchia_factorization import DEFAULT_MIN_CONDITIONAL_VARIANCE
from baymorph.preparation import fit_inputs as adapter
from baymorph.preparation.noise import order_templates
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

    The entry is the stage's own entry at 24 with the factors ``1 + 0.001 k``
    on the kernel for the k-th template of the stage, within the tolerance on
    both sides, and every accepted replica kernel passing.
    """
    store = adapter.preparation_store(CONFIG, project_root=project)
    noise = store.load("noise")
    record = json.loads(json.dumps(dict(noise.record), default=dict))
    names = list(order_templates((3, 3), 1.0, 1.0))
    factors = {name: 1.0 + 0.001 * index for index, name in enumerate(names)}
    record["order"]["orders"][str(order)] = {
        **record["order"]["orders"]["24"],
        "factors": factors,
        "smallest": min(factors.values()),
        "largest": max(factors.values()),
        "passes": True,
        "replica_share": 1.0,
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
