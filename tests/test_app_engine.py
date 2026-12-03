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
import struct
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml
from astropy.io import fits

import baymorph
from baymorph.app import engine
from baymorph.core.image import read_image_header
from baymorph.fitting import fast
from baymorph.models import get_model
from baymorph.models.labels import latex_parameter_label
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
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
EXAMPLE_IMAGE = "runs/simulated_galaxy/input/simulated_galaxy.fits"
SUMMARY_KEYS = [
    "object_name",
    "image_path",
    "hdu",
    "target_position",
    "cutout_mode",
    "psf_type",
    "models",
    "mode",
    "priors",
    "background",
    "fast",
    "sampler",
    "comparison_enabled",
    "effective_gain",
    "outputs_root",
    "labels",
]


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


DISPLAY_SKY, DISPLAY_SIGMA, DISPLAY_SOURCE_PIXELS = 10.0, 2.0, 81
MAD_STD_FACTOR = 1.482602218505602


def _display_frame() -> np.ndarray:
    """A 256 x 256 float32 sky with a compact 9 x 9 source and 40 NaN pixels."""
    rng = np.random.default_rng(20261203)
    data = rng.normal(DISPLAY_SKY, DISPLAY_SIGMA, (256, 256))
    rows, columns = np.mgrid[-4:5, -4:5]
    data[176:185, 56:65] += 2000.0 * np.exp(-(rows**2 + columns**2) / 4.5)
    data[200, 10:50] = np.nan
    return data.astype(np.float32)


def _clipped_reference(values: np.ndarray) -> tuple[float, float]:
    """Median and MAD scale after the 3-sigma clip, written in plain NumPy."""
    kept = values[np.isfinite(values)]

    for _ in range(5):
        centre = np.median(kept)
        scale = np.median(np.abs(kept - centre)) * MAD_STD_FACTOR
        inside = (kept >= centre - scale * 3.0) & (kept <= centre + scale * 3.0)

        if inside.all():
            break

        kept = kept[inside]

    median = np.median(kept)
    return float(median), float(np.median(np.abs(kept - median)) * MAD_STD_FACTOR)


@pytest.mark.filterwarnings("error")
def test_open_image_sends_the_display_statistics_of_the_sky(tmp_path):
    data = _display_frame()
    path = _write_fits(tmp_path / "image.fits", data)

    display = engine.open_image(path, None)["display"]

    # The package reads the pixels as float64; every finite pixel counts.
    finite = data[np.isfinite(data)].astype(float)
    assert (display["median"], display["scale"]) == pytest.approx(
        _clipped_reference(finite), rel=1e-12
    )
    # Tolerance against the truth: 5 standard errors (1.2533 sigma / sqrt(N)
    # for the median, 1.1664 sigma / sqrt(N) for the MAD scale, N the noise
    # pixels), plus the pull of the source, which can move each statistic by
    # at most about 1.25 sigma k / N with k = 81 pixels it raises, plus for
    # the scale the bias of iterated 3-sigma clipping, which keeps a
    # truncated Gaussian whose MAD scale is 0.9968 sigma (0.4 % allowed).
    noise = finite.size - DISPLAY_SOURCE_PIXELS
    error = DISPLAY_SIGMA / math.sqrt(noise)
    pull = 1.25 * DISPLAY_SIGMA * DISPLAY_SOURCE_PIXELS / noise
    assert abs(display["median"] - DISPLAY_SKY) < 5 * 1.2533 * error + pull
    assert abs(display["scale"] - DISPLAY_SIGMA) < (
        5 * 1.1664 * error + pull + 0.004 * DISPLAY_SIGMA
    )
    assert display["white"] == float(np.percentile(finite, 99.97))
    assert display["black"] == display["median"] - 2.0 * display["scale"]


@pytest.mark.filterwarnings("error")
def test_display_statistics_read_a_seeded_sample_of_a_large_image(monkeypatch):
    finite = _display_frame().astype(float)
    finite = finite[np.isfinite(finite)]
    whole = engine._display_statistics(finite)

    # 65 496 finite pixels and a limit of 10 000: a seeded sample of 10 000.
    monkeypatch.setattr(engine, "DISPLAY_SAMPLE_PIXELS", 10_000)
    sampled = engine._display_statistics(finite)
    generator = np.random.default_rng(engine.DISPLAY_SAMPLE_SEED)
    sample = finite[generator.integers(0, finite.size, 10_000)]

    assert engine._display_statistics(finite) == sampled
    assert (sampled["median"], sampled["scale"]) == pytest.approx(
        _clipped_reference(sample), rel=1e-12
    )
    assert sampled["white"] == float(np.percentile(sample, 99.97))
    # A sample of the sky sets nearly the same stretch as every pixel: within 5
    # standard deviations of the sample-minus-whole difference, about
    # sqrt(1 - n / N) times the standard error on n = 10 000 of N = 65 496
    # pixels (1.2533 sigma / sqrt(n) for the median, 1.1664 sigma / sqrt(n)
    # for the scale): 0.12 and 6 %.
    assert sampled["median"] == pytest.approx(whole["median"], abs=0.12)
    assert sampled["scale"] == pytest.approx(whole["scale"], rel=0.06)


@pytest.mark.filterwarnings("error")
def test_open_image_display_statistics_are_none_when_undefined(tmp_path):
    undefined = dict.fromkeys(("median", "scale", "black", "white"))
    empty = _write_fits(tmp_path / "empty.fits", np.full((6, 5), np.nan))
    flat = _write_fits(tmp_path / "flat.fits", np.full((6, 5), 7.0, dtype=np.float32))

    # No finite pixel; a scale of 0, since more than half the pixels are equal.
    assert engine.open_image(empty, None)["display"] == undefined
    assert engine.open_image(flat, None)["display"] == undefined
    # Finite pixels near the float64 limit: black overflows to -inf.
    huge = np.array([-1.7e308, -1.0e308, -0.3e308])
    assert engine._display_statistics(huge) == undefined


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
        assert row == {
            "parameter": row["parameter"],
            "label": latex_parameter_label(row["parameter"]),
            **{
                key: (
                    bool(value)
                    if isinstance(value, (bool, np.bool_))
                    else float(value)
                )
                for key, value in expected.items()
                if key in ("q16", "median", "q84", "period", "constrained")
            },
        }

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


# Results additions ------------------------------------------------------------


def test_results_name_the_fast_flags_of_the_package(config, products):
    _write_marker(config, "fast")
    _write_summary(config, "fast")

    flags = engine.results(config, MODEL, "fast")["fast_flags"]

    assert flags == {
        "names": [
            fast.FLAG_PARETO,
            fast.FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC,
            fast.FLAG_SEVERAL_MODES,
            fast.FLAG_HESSIAN,
            fast.FLAG_OPTIMIZER,
            fast.FLAG_HESSIAN_SUPPORT,
            fast.FLAG_INTERVALS_IMPRECISE,
            fast.FLAG_OUTSIDE_EXTENSION_DOMAIN,
        ],
        "unreliable": list(fast.UNRELIABLE_FLAGS),
    }


def test_the_fast_flags_follow_the_package_constants(config, products):
    """A flag added to or removed from the fast mode must reach the page."""
    _write_marker(config, "fast")
    _write_summary(config, "fast")

    flags = engine.results(config, MODEL, "fast")["fast_flags"]

    assert sorted(flags["names"]) == sorted(
        value for name, value in vars(fast).items() if name.startswith("FLAG_")
    )
    assert set(flags["unreliable"]) <= set(flags["names"])


def test_results_count_the_modes_of_the_fast_search(config, products):
    _write_marker(config, "fast")
    _write_summary(config, "fast")

    assert engine.results(config, MODEL, "fast")["modes"] is None

    products.fit.posterior.diagnostics["modes"] = [{"weight": 0.7}, {"weight": 0.3}]
    assert engine.results(config, MODEL, "fast")["modes"] == 2

    products.fit.posterior.diagnostics["modes"] = {"count": 2}
    assert engine.results(config, MODEL, "fast")["modes"] is None

    products.fit.posterior = None
    assert engine.results(config, MODEL, "fast")["modes"] is None


@pytest.mark.parametrize("figure_format", ["pdf", "png"])
def test_results_list_the_product_files(project, products, figure_format):
    config = project / "configs" / f"galaxy_{figure_format}.yaml"
    config.write_text(
        _example_text().replace(
            "diagnostics:\n", f"diagnostics:\n  format: {figure_format}\n", 1
        ),
        encoding="utf-8",
    )
    _write_marker(config, "fast")
    _write_summary(config, "fast")
    paths = _paths(config, "fast")["fits"][MODEL]

    listed = engine.results(config, MODEL, "fast")["products"]

    assert [entry["key"] for entry in listed] == list(engine.PRODUCT_FILE_KEYS)
    assert {entry["key"]: entry["name"] for entry in listed} == {
        "config_resolved": "config_resolved.yaml",
        "fit_summary": "fit_summary.json",
        "fit_summary_text": "fit_summary.txt",
        "posterior": "posterior.npz",
        "corner": f"corner.{figure_format}",
        "residual": f"data_model_residual.{figure_format}",
        "radial_profile": f"radial_profile.{figure_format}",
    }
    assert {entry["key"]: entry["name"] for entry in listed} == {
        key: paths[key].name for key in engine.PRODUCT_FILE_KEYS
    }
    assert [entry["key"] for entry in listed if entry["exists"]] == ["fit_summary"]

    paths["corner"].write_bytes(b"figure")

    exists = {
        entry["key"]: entry["exists"]
        for entry in engine.results(config, MODEL, "fast")["products"]
    }
    assert exists["corner"] is True
    assert exists["radial_profile"] is False


def test_results_carry_the_labels_and_the_image_of_the_fit(config, project, products):
    _write_marker(config, "fast")
    _write_summary(config, "fast")

    result = engine.results(config, MODEL, "fast")

    assert {row["parameter"]: row["label"] for row in result["table"]} == {
        "re": "$R_{e}$",
        "theta": r"$\theta$",
        "x0": "$x_0$",
    }
    assert result["image_path"] == str((project / EXAMPLE_IMAGE).resolve())
    assert result["image_hdu"] is None
    _strict_json(result)

    config.write_text(
        _example_text().replace(
            "  image_path: runs/", "  hdu: SCI\n  image_path: runs/", 1
        ),
        encoding="utf-8",
    )
    _write_marker(config, "fast")

    assert engine.results(config, MODEL, "fast")["image_hdu"] == "SCI"


# Corner images ----------------------------------------------------------------


@pytest.fixture
def corner_cache(monkeypatch):
    cache = OrderedDict()
    monkeypatch.setattr(engine, "_CORNER_CACHE", cache)
    return cache


def _write_posterior_file(config: Path, mode: str, size: int) -> Path:
    """Write a placeholder posterior.npz: the loaders are replaced here."""
    path = _paths(config, mode)["fits"][MODEL]["posterior"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)
    return path


def _png_side(image: bytes) -> tuple[int, int]:
    assert image[:8] == PNG_SIGNATURE
    return struct.unpack(">II", image[16:24])


def test_corner_png_is_drawn_in_memory_at_two_sizes(config, products, corner_cache):
    _write_marker(config, "fast")
    _write_posterior_file(config, "fast", 16)
    directory = _paths(config, "fast")["fits"][MODEL]["dir"]
    before = sorted(directory.iterdir())
    figures = plt.get_fignums()

    small = engine.corner_png(config, MODEL, "fast", size="small")
    large = engine.corner_png(config, MODEL, "fast", size="large")

    assert small.startswith(PNG_SIGNATURE)
    assert large.startswith(PNG_SIGNATURE)
    assert len(small) < len(large)
    assert _png_side(small)[0] < _png_side(large)[0]
    assert plt.get_fignums() == figures
    assert sorted(directory.iterdir()) == before
    assert len(corner_cache) == 2


def test_corner_png_is_cached_until_the_fit_changes(config, products, corner_cache):
    _write_marker(config, "fast")
    posterior = _write_posterior_file(config, "fast", 16)

    first = engine.corner_png(config, MODEL, "fast", size="small")
    loads = len(products.calls)

    assert engine.corner_png(config, MODEL, "fast", size="small") == first
    assert len(products.calls) == loads

    # A new fit of the same model writes another marker: the image is redrawn.
    _write_marker(config, "fast", config_sha256="1" * 64)
    engine.corner_png(config, MODEL, "fast", size="small")
    assert len(products.calls) > loads

    loads = len(products.calls)
    engine.corner_png(config, MODEL, "fast", size="small")
    assert len(products.calls) == loads

    posterior.write_bytes(b"\0" * 32)
    engine.corner_png(config, MODEL, "fast", size="small")
    assert len(products.calls) > loads


def test_corner_png_caches_nothing_without_a_posterior_file(
    config, products, corner_cache
):
    _write_marker(config, "fast")

    engine.corner_png(config, MODEL, "fast", size="small")
    loads = len(products.calls)
    engine.corner_png(config, MODEL, "fast", size="small")

    assert len(products.calls) > loads
    assert len(corner_cache) == 0


def test_corner_png_keeps_the_last_images_only(
    config, products, corner_cache, monkeypatch
):
    monkeypatch.setattr(engine, "CORNER_CACHE_SIZE", 1)
    _write_marker(config, "fast")
    _write_posterior_file(config, "fast", 16)

    engine.corner_png(config, MODEL, "fast", size="small")
    engine.corner_png(config, MODEL, "fast", size="large")

    assert [key[3] for key in corner_cache] == ["large"]


def test_corner_png_refuses_unknown_sizes_and_unfinished_fits(
    config, products, corner_cache
):
    for size in ("medium", "", None, 1):
        with pytest.raises(ValueError, match="Unknown corner size"):
            engine.corner_png(config, MODEL, "fast", size=size)

    with pytest.raises(engine.ProductsUnavailable, match="missing"):
        engine.corner_png(config, MODEL, "fast", size="small")

    _write_marker(config, "fast", status="running")
    _write_posterior_file(config, "fast", 16)

    with pytest.raises(engine.ProductsUnavailable, match="running"):
        engine.corner_png(config, MODEL, "fast", size="small")

    assert products.calls == []
    assert len(corner_cache) == 0


# Configuration summary --------------------------------------------------------


def _listing(folder: Path) -> list[tuple[str, bytes]]:
    return sorted(
        (str(path.relative_to(folder)), path.read_bytes())
        for path in folder.rglob("*")
        if path.is_file()
    )


def test_config_summary_describes_the_resolved_configuration(
    config, project, tmp_path, monkeypatch
):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    before = _listing(project)

    summary = engine.config_summary(config)

    resolved = BayMorphRunner(config, verbose=False).config
    assert list(summary) == SUMMARY_KEYS
    assert summary["object_name"] == "galaxy"
    assert summary["image_path"] == str((project / EXAMPLE_IMAGE).resolve())
    assert summary["outputs_root"] == str((project / "runs").resolve())
    assert summary["hdu"] is None
    assert summary["target_position"] == {"x": 100, "y": 100}
    assert summary["cutout_mode"] == "fixed"
    assert summary["psf_type"] == "gaussian"
    assert summary["models"] == [MODEL]
    assert summary["mode"] == "evidence"
    assert summary["fast"] == resolved["fit"]["fast"]
    assert summary["sampler"] == resolved["fit"]["sampler"]
    assert summary["sampler"]["name"] == "nautilus"
    assert summary["comparison_enabled"] is False
    assert summary["effective_gain"] == {"source": "absent"}

    priors = summary["priors"][MODEL]
    assert list(summary["priors"]) == [MODEL]
    assert list(priors) == list(get_model(MODEL).parameter_names)
    assert priors["flux"] == {
        "type": "uniform",
        "lower": 5000.0,
        "upper": 50000.0,
        "relative_to": None,
    }
    assert priors["theta"] == {
        "type": "uniform",
        "lower": "-pi/2",
        "upper": "pi/2",
        "relative_to": None,
    }

    for name, reference in (("x0", "target_x"), ("y0", "target_y")):
        assert priors[name] == {
            "type": "uniform",
            "lower": -3.0,
            "upper": 3.0,
            "relative_to": reference,
        }

    assert summary["background"] == {
        "model": "constant",
        "priors": {
            "background_level": {
                "type": "uniform",
                "lower": -10.0,
                "upper": 10.0,
                "relative_to": None,
            }
        },
    }
    assert summary["labels"] == {
        MODEL: {
            "flux": "$F$",
            "re": "$R_{e}$",
            "n": "$n$",
            "q": "$q$",
            "theta": r"$\theta$",
            "x0": "$x_0$",
            "y0": "$y_0$",
            "background_level": "$B$",
        }
    }
    _strict_json(summary)
    assert _listing(project) == before


def test_config_summary_reports_an_enabled_model_comparison(project):
    mapping = yaml.safe_load(_example_text())
    mapping["fit"]["models"] = [MODEL, "double_sersic"]
    mapping["fit"]["comparison"] = {"enabled": True}
    mapping["fit"]["priors"]["double_sersic"] = {
        "flux_bulge": {"type": "uniform", "lower": 1000.0, "upper": 30000.0},
        "flux_disk": {"type": "uniform", "lower": 1000.0, "upper": 30000.0},
    }
    config = project / "configs" / "comparison.yaml"
    config.write_text(yaml.safe_dump(mapping, sort_keys=False), encoding="utf-8")

    summary = engine.config_summary(config)

    assert summary["comparison_enabled"] is True
    assert summary["models"] == [MODEL, "double_sersic"]
    assert list(summary["priors"]) == [MODEL, "double_sersic"]
    double = summary["priors"]["double_sersic"]
    assert list(double) == list(get_model("double_sersic").parameter_names)
    # q_bulge reads the shared q prior, as the fit does.
    assert double["q_bulge"]["lower"] == double["q_disk"]["lower"]
    assert summary["labels"]["double_sersic"]["re_bulge"] == r"$R_{e,\mathrm{b}}$"
    assert list(summary["labels"]["double_sersic"])[-1] == "background_level"
    _strict_json(summary)


def test_prior_records_keep_every_declared_key():
    record = engine._prior_record(
        {"sigma": 2.0, "type": "normal", "mean": 1.0}, "re"
    )

    assert record == {
        "type": "normal",
        "lower": None,
        "upper": None,
        "relative_to": None,
        "sigma": 2.0,
        "mean": 1.0,
    }
    assert list(record) == ["type", "lower", "upper", "relative_to", "sigma", "mean"]

    with pytest.raises(ValueError, match="not a mapping"):
        engine._prior_record([1, 2], "re")


def test_config_summary_refuses_what_resolution_refuses(project):
    with pytest.raises(FileNotFoundError):
        engine.config_summary(project / "configs" / "absent.yaml")

    loose = project / "galaxy.yaml"
    loose.write_text(_example_text(), encoding="utf-8")

    with pytest.raises(ValueError, match="configs/ folder"):
        engine.config_summary(loose)

    broken = project / "configs" / "broken.yaml"
    broken.write_text("object:\n  name: galaxy\n", encoding="utf-8")

    with pytest.raises(engine.PackageError, match="^ValueError: "):
        engine.config_summary(broken)


# Effective-gain drafts --------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("source", "value", "error", "match"),
    [
        ("guess", None, ValueError, "Unknown effective-gain source"),
        (None, None, ValueError, "Unknown effective-gain source"),
        ("measured_sky", 2.0, ValueError, "takes no value"),
        ("absent", 1, ValueError, "takes no value"),
        ("declared", None, ValueError, "needs a value"),
        ("sky_level", None, ValueError, "needs a value"),
        ("declared", True, ValueError, r"^effective_gain\.gain must be a positive"),
        ("declared", "2.5", ValueError, r"^effective_gain\.gain must be a positive"),
        ("declared", float("nan"), ValueError, "positive finite number"),
        ("declared", float("inf"), ValueError, "positive finite number"),
        ("declared", 0, ValueError, "positive finite number"),
        ("declared", 10**400, ValueError, "positive finite number"),
        ("sky_level", -1, ValueError, r"^effective_gain\.sky_level must be"),
        ("sky_level", [1.0], ValueError, "positive finite number"),
    ],
)
def test_set_effective_gain_refuses_bad_choices(config, source, value, error, match):
    before = _listing(config.parent.parent)

    with pytest.raises(error, match=match):
        engine.set_effective_gain(
            config, source=source, value=value, base_sha256=_sha256(config)
        )

    assert _listing(config.parent.parent) == before


@pytest.mark.parametrize(
    ("text", "error", "match"),
    [
        ("object:\n  name: g\nfit:\n  - a\n", ValueError, "fit is not a mapping"),
        (
            "object:\n  name: g\nfit:\n  likelihood: gaussian\n",
            ValueError,
            r"fit\.likelihood is not a mapping",
        ),
        ("- a\n- b\n", ValueError, "^The configuration must be a YAML mapping.$"),
        ("", ValueError, "^The configuration must be a YAML mapping.$"),
        ("a: [1, 2\n", engine.PackageError, "^ParserError: "),
    ],
)
def test_set_effective_gain_refuses_files_it_cannot_change(
    project, text, error, match
):
    path = project / "configs" / "other.yaml"
    path.write_text(text, encoding="utf-8")
    before = _listing(project)

    with pytest.raises(error, match=match):
        engine.set_effective_gain(
            path, source="declared", value=2.5, base_sha256=_sha256(path)
        )

    assert _listing(project) == before


def test_set_effective_gain_refuses_stale_missing_and_unreadable_files(
    config, project
):
    before = _listing(project)

    with pytest.raises(engine.FileChangedOnDisk):
        engine.set_effective_gain(
            config, source="declared", value=2.5, base_sha256="0" * 64
        )

    for base in ("", None, 7):
        with pytest.raises(ValueError, match="base_sha256"):
            engine.set_effective_gain(
                config, source="declared", value=2.5, base_sha256=base
            )

    with pytest.raises(FileNotFoundError):
        engine.set_effective_gain(
            project / "configs" / "absent.yaml",
            source="declared",
            value=2.5,
            base_sha256="0" * 64,
        )

    assert _listing(project) == before

    latin = project / "configs" / "latin.yaml"
    latin.write_bytes("object:\n  name: caf\xe9\n".encode("latin-1"))
    before = _listing(project)

    with pytest.raises(ValueError, match="not UTF-8"):
        engine.set_effective_gain(
            latin, source="declared", value=2.5, base_sha256=_sha256(latin)
        )

    assert _listing(project) == before


def test_set_effective_gain_refuses_an_invalid_result(config, project):
    config.write_text(
        _example_text().replace(
            "lower: 2.0\n        upper: 12.0", "lower: 12.0\n        upper: 2.0"
        ),
        encoding="utf-8",
    )
    before = _listing(project)

    with pytest.raises(engine.PackageError) as caught:
        engine.set_effective_gain(
            config, source="declared", value=2.5, base_sha256=_sha256(config)
        )

    assert str(caught.value) == INVERTED_PRIOR
    assert _listing(project) == before


@pytest.mark.parametrize(
    ("source", "value", "expected"),
    [
        ("declared", 2.5, {"source": "declared", "gain": 2.5}),
        ("sky_level", 1500, {"source": "sky_level", "sky_level": 1500}),
        ("measured_sky", None, {"source": "measured_sky"}),
        ("absent", None, {"source": "absent"}),
    ],
)
def test_set_effective_gain_returns_an_unsaved_draft(
    config, project, source, value, expected
):
    original = yaml.safe_load(config.read_text(encoding="utf-8"))
    before = _listing(project)

    draft = engine.set_effective_gain(
        config, source=source, value=value, base_sha256=_sha256(config)
    )

    assert list(draft) == ["text", "comments_dropped"]
    assert draft["comments_dropped"] is True
    changed = yaml.safe_load(draft["text"])
    gain = changed["fit"]["likelihood"]["effective_gain"]
    assert gain == expected
    assert list(gain) == list(expected)
    assert type(gain.get("gain", gain.get("sky_level"))) is type(value)
    assert list(changed) == list(original)
    assert list(changed["fit"]) == list(original["fit"])
    assert list(changed["fit"]["likelihood"]) == list(original["fit"]["likelihood"])
    assert changed["data"]["image_path"] == EXAMPLE_IMAGE
    assert changed["outputs"]["root"] == "runs"
    original["fit"]["likelihood"]["effective_gain"] = expected
    assert changed == original
    assert engine.validate_text(draft["text"])["valid"] is True
    assert _listing(project) == before
    _strict_json(draft)


def test_set_effective_gain_creates_the_likelihood_block(project):
    mapping = yaml.safe_load(_example_text())
    del mapping["fit"]["likelihood"]
    path = project / "configs" / "plain.yaml"
    path.write_text(yaml.safe_dump(mapping, sort_keys=False), encoding="utf-8")
    before = _listing(project)

    draft = engine.set_effective_gain(
        path, source="declared", value=2.5, base_sha256=_sha256(path)
    )

    changed = yaml.safe_load(draft["text"])
    assert draft["comments_dropped"] is False
    assert list(changed["fit"])[-1] == "likelihood"
    assert changed["fit"]["likelihood"] == {
        "effective_gain": {"source": "declared", "gain": 2.5}
    }
    assert "gain: 2.5\n" in draft["text"]
    assert _listing(project) == before


def test_set_effective_gain_creates_the_fit_block(project, monkeypatch):
    """A configuration without fit is never valid (flux has no default prior),
    so the text that fit is added to is checked with validation replaced."""
    mapping = yaml.safe_load(_example_text())
    del mapping["fit"]
    path = project / "configs" / "nofit.yaml"
    path.write_text(yaml.safe_dump(mapping, sort_keys=False), encoding="utf-8")
    before = _listing(project)

    with pytest.raises(engine.PackageError, match="Missing prior configuration"):
        engine.set_effective_gain(
            path, source="sky_level", value=900.0, base_sha256=_sha256(path)
        )

    checked = []

    def accept(text):
        checked.append(text)
        return {"valid": True, "message": "", "models": [], "kind": "structural"}

    monkeypatch.setattr(engine, "validate_text", accept)

    draft = engine.set_effective_gain(
        path, source="sky_level", value=900.0, base_sha256=_sha256(path)
    )

    assert checked == [draft["text"]]
    changed = yaml.safe_load(draft["text"])
    assert list(changed) == [*mapping, "fit"]
    assert changed == {
        **mapping,
        "fit": {
            "likelihood": {
                "effective_gain": {"source": "sky_level", "sky_level": 900.0}
            }
        },
    }
    assert _listing(project) == before
