"""The fit of the current preparation, pinned before the fit reads another.

These characterisation tests run ``run_real_fit_from_config`` for one model on
small fixed inputs: the loaders of the prepared image, of the PSF and of the
fixed inputs of the noise model, and the sampler, are replaced by
deterministic stand-ins, and everything between them is the code of the fit.
They pin what the fit writes: the signature of the problem that a sampler
checkpoint carries, the resolved configuration, the summary in JSON and in
text, and the completion marker.

The digest of the source of the package and the versions of the libraries,
which every commit or upgrade changes, are fixed to constants; the folder of
the test is written as a placeholder; the numbers of the summaries are
rounded to nine significant digits, so that a change of the last bits of a
floating-point library does not move a pin, while a change of what the fit
computes or writes does. The inputs are exact binary fractions, so that they
are the same on every platform.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from baymorph.core.effective_gain import EffectiveGain
from baymorph.likelihood.vecchia_gaussian import build_vecchia_factorization
from baymorph.pipeline import real_fit
from baymorph.pipeline.likelihood_state import RealFitLikelihoodState
from baymorph.results import InferenceResult
from baymorph.results.evidence import EvidenceEstimate
from baymorph.results.samples import PosteriorSamples
from baymorph.simulation.psf import GaussianPSF

SHAPE = (33, 33)
"""Shape of the prepared image of the stand-in preparation."""

BOUNDS = {"xmin": 100, "xmax": 133, "ymin": 200, "ymax": 233}
"""Bounds of its cutout in pixels of the whole image."""

TARGET = {"x": 116.0, "y": 216.0}
"""The target position, at the centre of the cutout."""

SCALE = 1.5
"""The sky scale of the stand-in noise model."""

GAIN = 2.0
"""The declared effective gain."""

SOURCE = "sha256:" + "0" * 64
"""The constant that stands for the digest of the source of the package."""

VERSIONS = {"python": "3.11", "numpy": "2", "baymorph": "pinned"}
"""The constant that stands for the versions of the libraries."""

PRIORS = {
    "single_sersic": {
        "flux": {"type": "log_uniform", "lower": 10.0, "upper": 1.0e5},
        "re": {"type": "log_uniform", "lower": 0.5, "upper": 20.0},
        "n": {"type": "uniform", "lower": 0.5, "upper": 6.0},
        "q": {"type": "uniform", "lower": 0.25, "upper": 1.0},
        "theta": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
        "x0": {
            "type": "uniform",
            "lower": -3.0,
            "upper": 3.0,
            "relative_to": "target_x",
        },
        "y0": {
            "type": "uniform",
            "lower": -3.0,
            "upper": 3.0,
            "relative_to": "target_y",
        },
    }
}

CENTRE = np.array([1500.0, 3.0, 2.0, 0.75, 0.25, 16.0, 16.0, 0.0])
"""Centre of the stand-in posterior, in the order of the parameters."""

SPREAD = np.array([128.0, 0.25, 0.25, 0.0625, 0.0625, 0.25, 0.25, 0.125])
"""Half-width of the stand-in posterior about its centre."""

PINS = {
    "signature": (
        "sha256:c0e50bb60d522dce77e68b5dfb05b66bf633acf863946148c92bb664649b12b0"
    ),
    "config_resolved": (
        "45df5929e272c4d907be6ea8b121bc4d21d060cc51591fdf16f8aa7c62029be0"
    ),
    "summary_evidence": (
        "4351db7d0949114f71ff825df2dac32a602c2f9d456b927dfa959a5b2b91f3e1"
    ),
    "summary_text_evidence": (
        "c309669d1bf8ebc6d3f66e9a660262450064f8656897c11eaeadb5fcc9f1ba03"
    ),
    "marker_evidence": (
        "4b983e7a4bf8d63160795dccd28124f048e0f9fd4b08f76ab04434d8af77ae19"
    ),
    "marker_digest_without_checkpoint": (
        "8287f152eea73357230c2689fd334f318feab67f2cecc418f029f1f04fc2b4be"
    ),
    "summary_fast": "9cdbcf7798cb1e5356cc1bd149c9f9dceffc0887d01a2fd621cf0a27287ad929",
    "summary_text_fast": (
        "3d932af29a3b4024d7c67d4dff00996120d3a5a56ef4b93ac2f8cb11c16378a2"
    ),
    "marker_fast": "a46d8489c580d7efb4caa11792affcd0c4a7ba0d4a4409d0ccbf528f8eb56d4b",
}
"""SHA-256 digests of the normalized records, measured on 9196439; the
signature is the value the fit gives, its payload's digest after "sha256:"."""


def _kernel() -> np.ndarray:
    """Return a 17 x 17 correlation kernel of exact binary fractions."""
    lags = np.arange(-8, 9)
    distance = np.abs(lags)[:, None] + np.abs(lags)[None, :]
    kernel = np.where(distance <= 3, 0.5 ** (2 * distance), 0.0)

    return kernel


def _inputs():
    """Return the stand-in products of the preparation."""
    rng = np.random.default_rng(20261207)
    data = rng.integers(-64, 64, size=SHAPE) / 32.0
    rows, columns = np.indices(SHAPE)
    data = data + np.where((rows - 16) ** 2 + (columns - 16) ** 2 <= 9, 8.0, 0.0)
    mask = np.zeros(SHAPE, dtype=bool)
    mask[2:5, 27:31] = True
    noise = np.full(SHAPE, SCALE)
    segment = (rows - 16) ** 2 + (columns - 16) ** 2 <= 36
    kernel = _kernel()

    for array in (data, mask, noise, segment, kernel):
        array.setflags(write=False)

    products = SimpleNamespace(
        prepared_data=data,
        noise=noise,
        fitting_mask=mask,
        cutout_bounds=dict(BOUNDS),
        geometry=None,
        target_x=16.0,
        target_y=16.0,
        target_segment=segment,
        background=10.0,
    )
    factorization = build_vecchia_factorization(mask, kernel, max_neighbors=24)
    state = RealFitLikelihoodState(
        likelihood_type="correlated_gaussian",
        noise=noise,
        correlation_kernel=kernel,
        vecchia_factorization=factorization,
        metadata={
            "type": "correlated_gaussian",
            "factorization": "nearest_neighbor_conditional_gaussian",
            "approximate_likelihood": True,
            "calibration_path": "runs/target/image_preparation/noise.npz",
            "correlation_estimator": "masked_sky_autocovariance_v1",
            "marginal_model": "prepared_sky_scale_with_source_variance",
            "effective_gain": {"source": "declared", "value": GAIN},
            "max_lag": 8,
            "vecchia_max_neighbors": 24,
            "normalization_complete": True,
            "evidence_scope": "approximate_absolute",
            "normalization_reason": "complete",
            "fit_statistic": "nearest_neighbor_innovation_quadratic",
            "residual_diagnostic": "marginal_standardized",
        },
        effective_gain=EffectiveGain(
            source="declared", value=GAIN, sky_level=None, sky_scale=SCALE
        ),
    )

    return products, state


class _Backend:
    """A sampler that returns a fixed weighted posterior."""

    def __init__(self, config, *, problem):
        self.config = dict(config)
        self.problem = problem

    def fit(self, progress_label=None):
        names = list(self.problem.parameter_names)
        rng = np.random.default_rng(7)
        offsets = rng.integers(-512, 512, size=(64, len(names))) / 1024.0
        samples = CENTRE[: len(names)] + offsets * SPREAD[: len(names)]
        weights = rng.integers(1, 64, size=64).astype(float)
        posterior = PosteriorSamples(
            samples=samples,
            weights=weights,
            parameter_names=names,
            log_likelihood=-64.0 * np.sum(offsets**2, axis=1),
        )
        fast = self.config.get("name") == "fast"
        evidence = (
            None
            if fast
            else EvidenceEstimate(
                logz=-1234.5,
                method="nautilus",
                uncertainty=0.25,
                uncertainty_kind="bootstrap",
            )
        )
        diagnostics = (
            {
                "backend": "fast",
                "reliable": True,
                "flags": [],
                "pareto_k": 0.3125,
                "effective_sample_size": 41.5,
                "draws_total": 2048,
                "precision": {"worst": 0.0125, "tolerance": 0.05},
                "extension": None,
                "calls": 2048,
            }
            if fast
            else {}
        )
        sampler = {key: value for key, value in self.config.items() if key != "init"}

        return InferenceResult(
            posterior=posterior,
            evidence=evidence,
            diagnostics=diagnostics,
            provenance={"sampler": sampler},
        )


@pytest.fixture
def fit(tmp_path, monkeypatch):
    """Return a function that runs the fit of one model on the stand-ins."""
    products, state = _inputs()
    signatures = []
    signature = real_fit._real_fit_problem_signature

    def recorded_signature(**kwargs):
        value = signature(**kwargs)
        signatures.append(value)
        return value

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(real_fit, "_baymorph_source_signature", lambda: SOURCE)
    monkeypatch.setattr(real_fit, "_checkpoint_runtime_versions", lambda: VERSIONS)
    monkeypatch.setattr(real_fit, "_real_fit_problem_signature", recorded_signature)
    monkeypatch.setattr(
        real_fit, "load_image_preparation_products", lambda config: products
    )
    monkeypatch.setattr(
        real_fit, "_load_psf_from_config", lambda config: GaussianPSF(fwhm=2.5)
    )
    monkeypatch.setattr(real_fit, "open_configured_observation", lambda data: None)
    monkeypatch.setattr(
        real_fit, "prepare_real_fit_likelihood_state", lambda config, image: state
    )
    monkeypatch.setattr(real_fit, "make_sampler", _Backend)

    def run(*, mode="evidence", filepath="auto"):
        init = {} if filepath is None else {"filepath": filepath}
        config = {
            "object": {"name": "target"},
            "data": {"image_path": "data/image.fits", "target_position": TARGET},
            "outputs": {"root": "runs", "overwrite": False},
            "fit": {
                "models": ["single_sersic"],
                "mode": mode,
                "likelihood": {
                    "type": "correlated_gaussian",
                    "effective_gain": {"source": "declared", "gain": GAIN},
                },
                "priors": PRIORS,
                "background": {
                    "model": "constant",
                    "priors": {
                        "background_level": {
                            "type": "uniform",
                            "lower": -5.0,
                            "upper": 5.0,
                        }
                    },
                },
                "sampler": {
                    "name": "nautilus",
                    "seed": 3,
                    "init": init,
                    "execution": {"processes": 1, "progress": False},
                },
            },
        }
        real_fit.run_real_fit_from_config(config)
        directory = tmp_path / "runs" / "target" / "fits" / "single_sersic"

        return directory / "fast" if mode == "fast" else directory

    run.tmp_path = tmp_path
    run.signatures = signatures

    return run


def _rounded(value):
    """Return ``value`` with every float rounded to nine significant digits."""
    if isinstance(value, float):
        if value == 0.0 or not math.isfinite(value):
            return value

        return float(f"{value:.9g}")

    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}

    if isinstance(value, list):
        return [_rounded(item) for item in value]

    return value


def _digest_json(path: Path, root: Path) -> str:
    """Return the digest of a JSON record, normalized."""
    text = path.read_text(encoding="utf-8").replace(str(root), "<root>")
    payload = json.dumps(_rounded(json.loads(text)), sort_keys=True)

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _digest_text(path: Path, root: Path) -> str:
    """Return the digest of a text record, its numbers rounded."""
    lines = []

    for line in (
        path.read_text(encoding="utf-8").replace(str(root), "<root>").split("\n")
    ):
        key, separator, value = line.partition(" = ")

        try:
            number = float(value)
        except ValueError:
            lines.append(line)
        else:
            lines.append(f"{key}{separator}{_rounded(number)!r}")

    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _digest_yaml(path: Path, root: Path) -> str:
    """Return the digest of a YAML record, normalized."""
    text = path.read_text(encoding="utf-8").replace(str(root), "<root>")
    payload = json.dumps(_rounded(yaml.safe_load(text)), sort_keys=True)

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _digest_marker(path: Path, *, keep_digest: bool) -> str:
    """Return the digest of a completion marker without its configuration digest."""
    marker = json.loads(path.read_text(encoding="utf-8"))

    if not keep_digest:
        marker.pop("config_sha256")

    payload = json.dumps(_rounded(marker), sort_keys=True)

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _check(name: str, value: str) -> None:
    """Compare one digest with its pin, or show it while the pin is empty."""
    assert PINS[name], f"pin {name!r} is not set; measured {value}"
    assert value == PINS[name], f"{name}: {value} != {PINS[name]}"


def test_the_fit_of_the_current_preparation_writes_what_it_wrote(fit) -> None:
    directory = fit()
    root = fit.tmp_path

    assert sorted(path.name for path in directory.iterdir()) == [
        "COMPLETE.json",
        "best_model_image.npy",
        "best_parameters.json",
        "config_resolved.yaml",
        "fit_summary.json",
        "fit_summary.txt",
        "nautilus_checkpoint.hdf5.target.json",
        "noise.npy",
        "norm_residual.npy",
        "posterior.npz",
        "residual.npy",
    ]
    assert len(fit.signatures) == 1
    _check("signature", fit.signatures[0])
    _check("config_resolved", _digest_yaml(directory / "config_resolved.yaml", root))
    _check("summary_evidence", _digest_json(directory / "fit_summary.json", root))
    _check("summary_text_evidence", _digest_text(directory / "fit_summary.txt", root))
    _check(
        "marker_evidence",
        _digest_marker(directory / "COMPLETE.json", keep_digest=False),
    )


def test_the_completion_digest_of_a_fit_without_a_checkpoint_is_kept(fit) -> None:
    directory = fit(filepath=None)

    assert fit.signatures == []
    _check(
        "marker_digest_without_checkpoint",
        _digest_marker(directory / "COMPLETE.json", keep_digest=True),
    )


def test_the_fast_fit_of_the_current_preparation_writes_what_it_wrote(fit) -> None:
    directory = fit(mode="fast", filepath=None)
    root = fit.tmp_path

    assert fit.signatures == []
    _check("summary_fast", _digest_json(directory / "fit_summary.json", root))
    _check("summary_text_fast", _digest_text(directory / "fit_summary.txt", root))
    _check("marker_fast", _digest_marker(directory / "COMPLETE.json", keep_digest=True))
