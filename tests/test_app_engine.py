"""Tests of the package adapter of the BayMorph browser application.

No fit runs here: the fit and preparation products are built in memory and
the engine's loaders are replaced, while the completion markers,
``fit_summary.json`` and ``bayes_factor.json`` are real files written where
the package's output paths put them.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.io import fits

import baymorph
from baymorph.app import engine
from baymorph.core.image import read_image_header
from baymorph.pipeline.outputs import pipeline_paths
from baymorph.results.fit import RealFitProducts
from baymorph.results.inference import InferenceResult
from baymorph.results.samples import PosteriorSamples
from baymorph.runner import BayMorphRunner

EXAMPLE = Path(baymorph.__file__).parent / "resources" / "configs"
EXAMPLE_CONFIG = EXAMPLE / "simulated_galaxy.yaml"
MODEL = "single_sersic"
ROWS, COLUMNS = 6, 9
XMIN, YMIN = 11, 4
INVERTED_PRIOR = (
    "ValueError: Uniform prior upper bound must be greater than its lower bound."
)


def _strict_json(value) -> str:
    return json.dumps(value, allow_nan=False)


def _example_text() -> str:
    text = EXAMPLE_CONFIG.read_text(encoding="utf-8")
    assert "  name: simulated_galaxy\n" in text
    return text.replace("  name: simulated_galaxy\n", "  name: galaxy\n", 1)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "galaxy.yaml").write_text(_example_text(), encoding="utf-8")
    return root


@pytest.fixture
def config(project):
    return project / "configs" / "galaxy.yaml"


def _paths(config: Path, mode: str) -> dict:
    runner = BayMorphRunner(config, verbose=False)
    runner.set_inference_mode(mode)
    return pipeline_paths(runner.config)


def _write_marker(config: Path, folder_mode: str, /, **changes) -> Path:
    """Write a completion marker in the folder of ``folder_mode``."""
    paths = _paths(config, folder_mode)["fits"][MODEL]
    paths["dir"].mkdir(parents=True, exist_ok=True)
    marker = {
        "schema_version": 2,
        "model": MODEL,
        "config_sha256": "0" * 64,
        "logz": None,
        "logz_error": None,
        "evidence_method": None,
        "mode": folder_mode,
        "status": "complete",
    }
    marker.update(changes)
    paths["complete"].write_text(json.dumps(marker), encoding="utf-8")
    return paths["complete"]


def _write_summary(config: Path, mode: str, **changes) -> dict:
    paths = _paths(config, mode)["fits"][MODEL]
    paths["dir"].mkdir(parents=True, exist_ok=True)
    summary = {
        "chi2": 41.0,
        "ndof": 0,
        "reduced_chi2": float("nan"),
        "logz": None,
        "logzerr": None,
        "evidence_method": None,
        "inference": {"mode": mode, "reliable": True, "pareto_k": float("inf")},
        "likelihood": None,
        "prior_boundary_diagnostics": {
            "status": "flagged",
            "flagged_parameters": ["re"],
            "evidence_prior_sensitivity_warning": None,
            "parameters": {"re": {"distance": float("nan")}},
            "prior_data_conflict": [],
        },
    }
    summary.update(changes)
    # Python's default json.dump writes NaN and Infinity, as the package does.
    paths["fit_summary"].write_text(json.dumps(summary), encoding="utf-8")
    return summary


def _inference() -> InferenceResult:
    """A weighted posterior whose theta straddles the end of its period."""
    rng = np.random.default_rng(7)
    size = 4000
    theta = rng.normal(0.5 * math.pi - 0.1, 0.15, size)
    theta = (theta + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    samples = np.column_stack(
        [rng.normal(5.0, 0.3, size), theta, rng.normal(0.5, 0.2, size)]
    )
    weights = rng.uniform(0.2, 1.0, size)
    return InferenceResult(
        PosteriorSamples(samples, weights, ["re", "theta", "x0"]),
        diagnostics={
            "periodic_parameters": {
                "theta": {"period": math.pi, "lower": -0.5 * math.pi}
            }
        },
    )


def _prepared() -> SimpleNamespace:
    rng = np.random.default_rng(3)
    mask = np.zeros((ROWS, COLUMNS), dtype=bool)
    mask[0, 1] = True
    mask[2, 7] = True
    mask[5, :3] = True
    return SimpleNamespace(
        prepared_data=rng.normal(size=(ROWS, COLUMNS)),
        fitting_mask=mask,
        cutout_bounds={
            "xmin": XMIN,
            "xmax": XMIN + COLUMNS,
            "ymin": YMIN,
            "ymax": YMIN + ROWS,
        },
    )


@pytest.fixture
def products(monkeypatch):
    prepared = _prepared()
    data = prepared.prepared_data
    residual = 0.1 * data
    fit = RealFitProducts(
        posterior=_inference(),
        best_parameters={"re": 5.0, "theta": 1.45, "x0": 0.5},
        best_model_image=0.9 * data,
        residual=residual,
        norm_residual=np.where(prepared.fitting_mask, np.nan, residual / 0.5),
        chi2=41.0,
        ndof=0,
        reduced_chi2=float("nan"),
        model_name=MODEL,
    )
    calls = []

    def load_fit(mapping, model, *, allow_unreliable=False):
        calls.append(("fit", mapping, model, allow_unreliable))
        return fit

    def load_preparation(mapping):
        calls.append(("preparation", mapping))
        return prepared

    monkeypatch.setattr(engine, "load_real_fit_products", load_fit)
    monkeypatch.setattr(engine, "load_image_preparation_products", load_preparation)
    return SimpleNamespace(fit=fit, prepared=prepared, calls=calls)


# Configuration resolution -------------------------------------------------


def test_resolution_is_anchored_to_the_project_from_another_folder(
    config, project, tmp_path, monkeypatch
):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    mapping = engine.resolve_config_file(config)

    assert mapping["outputs"]["root"] == str((project / "runs").resolve())
    assert mapping["data"]["image_path"] == str(
        (project / "runs/simulated_galaxy/input/simulated_galaxy.fits").resolve()
    )
    assert mapping == BayMorphRunner(config, verbose=False).config
    mapping["fit"]["models"].append("changed")
    assert engine.resolve_config_file(config)["fit"]["models"] == [MODEL]


def test_resolution_refuses_paths_outside_a_configs_folder(project, tmp_path):
    loose = project / "galaxy.yaml"
    loose.write_text(_example_text(), encoding="utf-8")

    with pytest.raises(ValueError, match="configs/ folder"):
        engine.resolve_config_file(loose)

    with pytest.raises(ValueError, match="absolute"):
        engine.resolve_config_file(Path("configs/galaxy.yaml"))

    with pytest.raises(FileNotFoundError):
        engine.resolve_config_file(project / "configs" / "absent.yaml")


def test_resolution_refuses_a_joint_configuration(project):
    joint = project / "configs" / "joint.yaml"
    joint.write_text(
        _example_text() + "observations:\n  first:\n    data: {}\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="joint fits run from the terminal"):
        engine.resolve_config_file(joint)


def test_package_refusals_become_package_errors(project):
    broken = project / "configs" / "broken.yaml"
    broken.write_text("object:\n  name: galaxy\n", encoding="utf-8")

    with pytest.raises(engine.PackageError) as caught:
        engine.resolve_config_file(broken)

    assert str(caught.value).startswith("ValueError: ")
    assert isinstance(caught.value.__cause__, ValueError)


# Opening an image -------------------------------------------------------------


def _write_fits(path: Path, data: np.ndarray, **cards) -> Path:
    header = fits.Header()

    for key, value in cards.items():
        header[key] = value

    fits.PrimaryHDU(data=data, header=header).writeto(path)
    return path


@pytest.mark.filterwarnings("error")
def test_open_image_converts_big_endian_pixels(tmp_path):
    data = (np.arange(12 * 7, dtype=float).reshape(12, 7) - 20.25).astype(">f4")
    data[3, 4] = np.nan
    path = _write_fits(
        tmp_path / "image.fits", data, TELESCOP="HST", EXPTIME=600.0, BUNIT="ELECTRONS"
    )

    with fits.open(path) as stored:
        assert stored[0].data.dtype == np.dtype(">f4")

    opened = engine.open_image(path, None)
    pixels = opened.pop("pixels")

    assert pixels.array.dtype == np.dtype("<f4")
    assert pixels.array.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(pixels.array, data.astype("<f4"))
    assert (pixels.frame, pixels.origin, pixels.block) == ("whole_image", (0, 0), 1)
    assert opened["shape"] == {"rows": 12, "columns": 7}
    assert opened["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    # The package reads the pixels as float64, and the percentiles use them.
    finite = data[np.isfinite(data)].astype(float)
    assert opened["display_percentiles"] == {
        "p0.5": float(np.percentile(finite, 0.5)),
        "p99.5": float(np.percentile(finite, 99.5)),
    }
    reading = read_image_header(path, None)
    assert opened["facts"] == {
        name: reading.value(name) for name in engine.FACT_NAMES
    }
    assert opened["header"] == json.loads(_strict_json(reading.as_dict()))
    assert opened["hdu_index"] == 0
    _strict_json(opened)


@pytest.mark.filterwarnings("error")
def test_open_image_sends_a_block_mean_preview_above_max_side(tmp_path):
    data = np.arange(5 * 7, dtype=float).reshape(5, 7)
    data[0, 0] = np.nan
    data[3:5, 6] = np.nan
    path = _write_fits(tmp_path / "image.fits", data)

    opened = engine.open_image(path, 0, max_side=3)
    pixels = opened["pixels"]

    assert pixels.block == 3
    assert pixels.array.dtype == np.dtype("<f4")
    assert opened["shape"] == {"rows": 5, "columns": 7}
    expected = np.empty((2, 3))

    for row in range(2):
        for column in range(3):
            block = data[3 * row : 3 * row + 3, 3 * column : 3 * column + 3]
            values = block[np.isfinite(block)]
            expected[row, column] = values.mean() if values.size else np.nan

    assert np.isnan(expected[1, 2])
    np.testing.assert_allclose(pixels.array, expected.astype("<f4"), rtol=1e-6)
    finite = data[np.isfinite(data)]
    assert opened["display_percentiles"]["p0.5"] == float(np.percentile(finite, 0.5))


@pytest.mark.filterwarnings("error")
def test_open_image_without_finite_pixels_invents_no_percentiles(tmp_path):
    path = _write_fits(tmp_path / "image.fits", np.full((4, 4), np.nan))

    opened = engine.open_image(path, None)

    assert opened["display_percentiles"] == {"p0.5": None, "p99.5": None}
    assert np.isnan(opened["pixels"].array).all()


def test_open_image_refuses_bad_arguments(tmp_path):
    path = _write_fits(tmp_path / "image.fits", np.zeros((3, 3)))

    with pytest.raises(ValueError):
        engine.open_image(Path("image.fits"), None)

    with pytest.raises(FileNotFoundError):
        engine.open_image(tmp_path / "absent.fits", None)

    with pytest.raises(ValueError):
        engine.open_image(path, None, max_side=0)

    with pytest.raises(engine.PackageError, match="^ValueError: "):
        engine.open_image(path, 5)


# Configuration text -------------------------------------------------------------


def test_load_config_text_hashes_the_bytes_it_decodes(config):
    loaded = engine.load_config_text(config)

    assert loaded["text"] == config.read_bytes().decode("utf-8")
    assert loaded["sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert loaded["has_comments"] is True
    assert loaded["validation"] == {
        "valid": True,
        "message": "The configuration is structurally valid.",
        "models": [MODEL],
        "kind": "structural",
    }
    _strict_json(loaded)


def test_load_config_text_refuses_text_that_is_not_utf8(project):
    path = project / "configs" / "latin.yaml"
    path.write_bytes("object:\n  name: caf\xe9\n".encode("latin-1"))

    with pytest.raises(ValueError, match="not UTF-8"):
        engine.load_config_text(path)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a: 1\n", False),
        ("a: 1 # note\n", True),
        ("# header\na: 1\n", True),
        ("  # indented\na: 1\n", True),
        ("a: 'x#y'\n", False),
        ("a: 'x #y'\n", True),
    ],
)
def test_comment_detection_is_conservative(project, text, expected):
    path = project / "configs" / "comments.yaml"
    path.write_text(text, encoding="utf-8")

    assert engine.load_config_text(path)["has_comments"] is expected


def test_validate_text_returns_the_package_message_verbatim():
    text = _example_text().replace(
        "      re:\n        type: uniform\n        lower: 2.0\n        upper: 12.0\n",
        "      re:\n        type: uniform\n        lower: 12.0\n        upper: 2.0\n",
    )
    assert text != _example_text()

    result = engine.validate_text(text)

    assert result == {
        "valid": False,
        "message": INVERTED_PRIOR,
        "models": [],
        "kind": "structural",
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "The configuration is empty."),
        ("# only a comment\n", "The configuration is empty."),
        ("- a\n- b\n", "The configuration must be a YAML mapping."),
        ("a: [1, 2\n", "ParserError: "),
    ],
)
def test_validate_text_refuses_text_that_is_not_a_configuration(text, message):
    result = engine.validate_text(text)

    assert result["valid"] is False
    assert result["message"].startswith(message)
    assert result["models"] == []


def test_validate_text_refuses_a_joint_configuration():
    result = engine.validate_text(
        _example_text() + "observations:\n  first:\n    data: {}\n"
    )

    assert result["valid"] is False
    assert "joint fits run from the terminal" in result["message"]


def test_validate_text_lets_other_exceptions_propagate(monkeypatch):
    def defect(config):
        raise KeyError("defect")

    monkeypatch.setattr(engine, "validate_fit_priors", defect)

    with pytest.raises(KeyError):
        engine.validate_text(_example_text())


def test_save_refuses_a_stale_base_and_keeps_the_disk_edit(config):
    loaded = engine.load_config_text(config)
    edited_on_disk = loaded["text"] + "# edited in a text editor\n"
    config.write_text(edited_on_disk, encoding="utf-8")

    with pytest.raises(engine.FileChangedOnDisk):
        engine.save_config_text(
            config, loaded["text"], base_sha256=loaded["sha256"]
        )

    with pytest.raises(engine.FileChangedOnDisk):
        engine.save_config_text(config, loaded["text"], base_sha256=None)

    assert config.read_text(encoding="utf-8") == edited_on_disk
    assert sorted(path.name for path in config.parent.iterdir()) == ["galaxy.yaml"]


def test_save_writes_verbatim_and_keeps_permissions(config):
    os.chmod(config, 0o640)
    loaded = engine.load_config_text(config)
    text = loaded["text"].replace("\n", "\r\n") + "# saved by the app\r\n"

    saved = engine.save_config_text(config, text, base_sha256=loaded["sha256"])

    assert config.read_bytes() == text.encode("utf-8")
    assert saved["sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert saved["text"] == text
    assert stat.S_IMODE(os.stat(config).st_mode) == 0o640
    assert sorted(path.name for path in config.parent.iterdir()) == ["galaxy.yaml"]


def test_save_through_a_link_writes_the_file_it_names(config):
    link = config.parent / "link.yaml"
    link.symlink_to(config.name)
    loaded = engine.load_config_text(link)
    text = loaded["text"] + "# saved through a link\n"

    saved = engine.save_config_text(link, text, base_sha256=loaded["sha256"])

    assert link.is_symlink()
    assert config.read_text(encoding="utf-8") == text
    assert saved["path"] == str(link)
    assert saved["sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_save_creates_a_new_file_with_the_umask_mode(project):
    target = project / "configs" / "galaxy_v2.yaml"
    mask = os.umask(0o022)
    os.umask(mask)

    saved = engine.save_config_text(target, _example_text(), base_sha256=None)

    assert saved["validation"]["valid"] is True
    assert stat.S_IMODE(os.stat(target).st_mode) == 0o666 & ~mask

    with pytest.raises(engine.FileChangedOnDisk):
        engine.save_config_text(
            project / "configs" / "removed.yaml",
            _example_text(),
            base_sha256=saved["sha256"],
        )


def test_save_refuses_invalid_text_and_writes_nothing(config):
    before = config.read_bytes()
    loaded = engine.load_config_text(config)
    text = loaded["text"].replace(
        "lower: 2.0\n        upper: 12.0", "lower: 12.0\n        upper: 2.0"
    )
    assert text != loaded["text"]

    with pytest.raises(engine.PackageError) as caught:
        engine.save_config_text(config, text, base_sha256=loaded["sha256"])

    assert str(caught.value) == INVERTED_PRIOR
    assert config.read_bytes() == before
    assert sorted(path.name for path in config.parent.iterdir()) == ["galaxy.yaml"]


# Namespaces -------------------------------------------------------------------


def test_suggest_namespace_skips_existing_folders_and_files(config, project):
    (project / "runs" / "galaxy_v2").mkdir(parents=True)

    assert engine.suggest_namespace(config) == "galaxy_v3"

    (project / "runs" / "galaxy_v3").write_text("not a folder", encoding="utf-8")

    assert engine.suggest_namespace(config) == "galaxy_v4"


def test_suggest_namespace_never_proposes_a_lower_number(config, project):
    config.write_text(
        _example_text().replace("  name: galaxy\n", "  name: galaxy_v5\n"),
        encoding="utf-8",
    )
    (project / "runs" / "galaxy_v5").mkdir(parents=True)

    assert not (project / "runs" / "galaxy_v2").exists()
    assert engine.suggest_namespace(config) == "galaxy_v6"


# Outcomes -------------------------------------------------------------------


def test_run_outcome_follows_the_marker_rule(config):
    missing = engine.run_outcome(config, MODEL, "fast")
    assert missing["status"] == "missing"
    assert missing["reason"]

    _write_marker(config, "fast")
    complete = engine.run_outcome(config, MODEL, "fast")
    assert complete["status"] == "complete"
    assert complete["reason"] is None
    assert complete["config_sha256"] == "0" * 64
    assert complete["marker_mode"] == "fast"
    assert engine.run_outcome(config, MODEL, "evidence")["status"] == "missing"

    _write_marker(config, "fast", status="unreliable")
    assert engine.run_outcome(config, MODEL, "fast")["status"] == "unreliable"

    _write_marker(config, "fast", mode="evidence")
    mismatch = engine.run_outcome(config, MODEL, "fast")
    assert mismatch["status"] == "mismatch"
    assert mismatch["marker_mode"] == "evidence"
    assert "evidence" in mismatch["reason"]
    _strict_json(mismatch)


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[1, 2]",
        json.dumps({"model": MODEL, "status": "complete"}),
        json.dumps({"model": "double_sersic", "mode": "fast", "status": "complete"}),
        json.dumps({"model": MODEL, "mode": "fast", "status": "running"}),
        json.dumps({"model": MODEL, "mode": "FAST", "status": "complete"}),
    ],
)
def test_run_outcome_fails_closed_on_doubtful_markers(config, content):
    marker = _write_marker(config, "fast")
    marker.write_text(content, encoding="utf-8")

    outcome = engine.run_outcome(config, MODEL, "fast")

    assert outcome["status"] == "mismatch"
    assert outcome["reason"]


def test_engine_refuses_an_unknown_model_or_mode(config, products):
    with pytest.raises(ValueError, match="Unknown model"):
        engine.run_outcome(config, "double_sersic", "fast")

    with pytest.raises(engine.PackageError, match="^ValueError: Unknown fit.mode"):
        engine.run_outcome(config, MODEL, "turbo")

    with pytest.raises(ValueError, match="Unknown model"):
        engine.results(config, "double_sersic", "fast")

    assert products.calls == []


# Results -------------------------------------------------------------------


def test_results_table_is_the_package_summary(config, products):
    _write_marker(config, "fast")
    _write_summary(config, "fast")

    result = engine.results(config, MODEL, "fast")

    posterior = products.fit.posterior
    assert [row["parameter"] for row in result["table"]] == posterior.parameter_names

    for row in result["table"]:
        expected = posterior.summary(row["parameter"])
        assert row == {"parameter": row["parameter"], **{
            key: (bool(value) if isinstance(value, (bool, np.bool_)) else float(value))
            for key, value in expected.items()
            if key in ("q16", "median", "q84", "period", "constrained")
        }}

    theta = next(row for row in result["table"] if row["parameter"] == "theta")
    naive = posterior.posterior.summary("theta")
    assert theta["period"] == pytest.approx(math.pi)
    assert theta["constrained"] is True
    assert max(abs(theta[key] - naive[key]) for key in ("q16", "median", "q84")) > 0.5
    assert "period" not in next(
        row for row in result["table"] if row["parameter"] == "re"
    )

    (kind, mapping, model, allow_unreliable) = products.calls[0]
    assert (kind, model, allow_unreliable) == ("fit", MODEL, True)
    assert isinstance(mapping, dict)
    assert mapping["fit"]["mode"] == "fast"
    _strict_json(result)


def test_results_carry_the_summary_blocks_and_the_footprint(config, products):
    _write_marker(config, "fast", status="unreliable")
    summary = _write_summary(config, "fast")

    result = engine.results(config, MODEL, "fast")

    assert result["outcome"]["status"] == "unreliable"
    assert result["fit_status"] == "complete"
    assert result["reduced_chi2"] is None
    assert result["inference"] == {"mode": "fast", "reliable": True, "pareto_k": None}
    expected_block = dict(summary["prior_boundary_diagnostics"])
    expected_block["parameters"] = {"re": {"distance": None}}
    assert result["prior_boundary"] == expected_block
    assert result["footprint"] == {
        "frame": "cutout",
        "origin": {"x": XMIN, "y": YMIN},
        "shape": {"rows": ROWS, "columns": COLUMNS},
    }
    assert result["products_dir"] == str(_paths(config, "fast")["fits"][MODEL]["dir"])
    assert result["bayes_factor"] is None
    assert "fast mode" in result["bayes_factor_note"]
    _strict_json(result)


def test_results_need_a_finished_matching_marker(config, products):
    _write_summary(config, "fast")

    with pytest.raises(engine.ProductsUnavailable, match="missing"):
        engine.results(config, MODEL, "fast")

    _write_marker(config, "evidence")
    _write_marker(config, "fast", mode="evidence")

    with pytest.raises(engine.ProductsUnavailable, match="mismatch"):
        engine.results(config, MODEL, "fast")

    for which in engine.RESULT_ARRAYS:
        with pytest.raises(engine.ProductsUnavailable):
            engine.result_array(config, MODEL, "fast", which)

    with pytest.raises(engine.ProductsUnavailable):
        engine.corner_svg(config, MODEL, "fast")

    assert products.calls == []


def _evidence_setup(config, logz=-1234.5678901234567):
    _write_marker(config, "evidence", logz=logz, evidence_method="nautilus")
    _write_summary(config, "evidence", logz=logz, logzerr=0.1)
    comparison = _paths(config, "evidence")["model_comparison"]
    comparison["dir"].mkdir(parents=True, exist_ok=True)
    record = {
        "logz": {MODEL: logz},
        "logz_error": {MODEL: 0.1},
        "evidence_method": {MODEL: "nautilus"},
        "uncertainty_kind": {MODEL: "sampler"},
        "delta_logz": {},
        "delta_logz_error": {},
        "log_bayes_factor": {},
        "bayes_factor": {},
    }
    comparison["bayes_factor"].write_text(json.dumps(record), encoding="utf-8")
    return comparison["bayes_factor"], record


def test_bayes_factor_is_served_only_beside_matching_evidence(config, products):
    path, record = _evidence_setup(config)

    served = engine.results(config, MODEL, "evidence")
    assert served["bayes_factor"] == record
    assert served["bayes_factor_note"] is None
    assert served["logz"] == record["logz"][MODEL]

    _write_marker(config, "evidence", logz=-1234.0, evidence_method="nautilus")
    stale = engine.results(config, MODEL, "evidence")
    assert stale["bayes_factor"] is None
    assert stale["bayes_factor_note"] == (
        "The comparison file does not match the current evidence fits."
    )

    _write_marker(config, "fast", logz=None)
    _write_summary(config, "fast")
    fast = engine.results(config, MODEL, "fast")
    assert fast["bayes_factor"] is None
    assert "no Bayesian evidence" in fast["bayes_factor_note"]


@pytest.mark.parametrize(
    "logz",
    [None, {}, [1.0], {MODEL: -1234.5678901234567, "double_sersic": -1200.0}],
)
def test_bayes_factor_refuses_a_doubtful_comparison_file(config, products, logz):
    path, record = _evidence_setup(config)
    record["logz"] = logz
    path.write_text(json.dumps(record), encoding="utf-8")

    result = engine.results(config, MODEL, "evidence")

    assert result["bayes_factor"] is None
    assert "does not match" in result["bayes_factor_note"]


def test_bayes_factor_without_a_comparison_file(config, products):
    path, _ = _evidence_setup(config)
    path.unlink()

    result = engine.results(config, MODEL, "evidence")

    assert result["bayes_factor"] is None
    assert result["bayes_factor_note"] == "There is no model-comparison file."


# Arrays, figures and product files --------------------------------------------


def test_fitting_mask_is_returned_pixel_for_pixel_on_the_cutout(config, products):
    _write_marker(config, "fast")

    payload = engine.result_array(config, MODEL, "fast", "fitting_mask")

    mask = products.prepared.fitting_mask
    assert payload.array.dtype == np.dtype("|u1")
    assert payload.array.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(payload.array, mask.astype(np.uint8))
    assert payload.array.shape == (ROWS, COLUMNS)
    assert (payload.frame, payload.origin, payload.block) == (
        "cutout",
        (XMIN, YMIN),
        1,
    )
    rows, columns = np.nonzero(payload.array)
    assert (int(rows[0]), int(columns[0])) == (0, 1)


@pytest.mark.parametrize(
    ("which", "attribute"),
    [
        ("data", "prepared_data"),
        ("model", "best_model_image"),
        ("residual", "residual"),
        ("norm_residual", "norm_residual"),
    ],
)
def test_result_arrays_are_little_endian_float32(config, products, which, attribute):
    _write_marker(config, "fast")
    source = getattr(products.prepared, attribute, None)

    if source is None:
        source = getattr(products.fit, attribute)

    payload = engine.result_array(config, MODEL, "fast", which)

    assert payload.array.dtype == np.dtype("<f4")
    np.testing.assert_array_equal(payload.array, source.astype("<f4"))
    assert payload.origin == (XMIN, YMIN)


def test_result_array_refuses_unknown_names_and_wrong_shapes(config, products):
    _write_marker(config, "fast")

    with pytest.raises(ValueError, match="Unknown array"):
        engine.result_array(config, MODEL, "fast", "noise")

    products.fit.residual = np.zeros((COLUMNS, ROWS))

    with pytest.raises(RuntimeError, match="shape"):
        engine.result_array(config, MODEL, "fast", "residual")


def test_whole_image_cutout_has_the_zero_origin(config, products):
    _write_marker(config, "fast")
    _write_summary(config, "fast")
    products.prepared.cutout_bounds = None

    assert engine.result_array(config, MODEL, "fast", "data").origin == (0, 0)
    assert engine.results(config, MODEL, "fast")["footprint"]["origin"] == {
        "x": 0,
        "y": 0,
    }


def test_corner_svg_is_drawn_in_memory(config, products, capsys):
    _write_marker(config, "fast")
    directory = _paths(config, "fast")["fits"][MODEL]["dir"]
    before = sorted(directory.iterdir())
    figures = plt.get_fignums()

    svg = engine.corner_svg(config, MODEL, "fast")

    assert svg.lstrip().startswith(b"<?xml")
    assert b"<svg" in svg
    assert plt.get_fignums() == figures
    assert sorted(directory.iterdir()) == before

    with capsys.disabled():
        print(f"\ncorner SVG of the synthetic posterior: {len(svg)} bytes")


def test_product_file_serves_only_whitelisted_finished_products(config, products):
    paths = _paths(config, "fast")["fits"][MODEL]
    _write_summary(config, "fast")

    with pytest.raises(engine.ProductsUnavailable):
        engine.product_file(config, MODEL, "fast", "fit_summary.json")

    _write_marker(config, "fast")

    assert engine.product_file(config, MODEL, "fast", "fit_summary.json") == (
        paths["fit_summary"]
    )

    for name in ("COMPLETE.json", "best_model_image.npy", "../galaxy.yaml", ""):
        with pytest.raises(ValueError, match="Unknown product"):
            engine.product_file(config, MODEL, "fast", name)

    with pytest.raises(FileNotFoundError):
        engine.product_file(config, MODEL, "fast", "posterior.npz")

    allowed = {
        "config_resolved.yaml",
        "fit_summary.json",
        "fit_summary.txt",
        "posterior.npz",
        "corner.pdf",
        "data_model_residual.pdf",
        "radial_profile.pdf",
    }

    for name in allowed - {"fit_summary.json"}:
        with pytest.raises(FileNotFoundError):
            engine.product_file(config, MODEL, "fast", name)


def test_gain_sources_are_the_package_list():
    from baymorph.core.effective_gain import EFFECTIVE_GAIN_SOURCES

    assert engine.GAIN_SOURCES == tuple(EFFECTIVE_GAIN_SOURCES)
    assert engine.GAIN_SOURCES == ("declared", "sky_level", "measured_sky", "absent")
