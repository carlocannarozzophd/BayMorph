"""The fit of the current preparation, pinned before the fit reads another.

These characterisation tests run ``run_real_fit_from_config`` for one model on
small fixed inputs: the loaders of the prepared image, of the PSF and of the
fixed inputs of the noise model, and the sampler, are replaced by
deterministic stand-ins, and everything between them is the code of the fit.
They pin what the fit writes: the files of its folder in both modes, the
signature of the problem that a sampler checkpoint carries, the resolved
configuration, the summary in JSON and in text, the completion marker, and
the arrays of the best model, of its residuals, normalized or not, and of the
noise.

The digest of the source of the package and the versions of the libraries,
which every commit or upgrade changes, are fixed to constants; the folder of
the test is written as a placeholder. The records in JSON and in YAML are
digested as the text that the fit writes, so that their indentation, the
order of their keys and their layout are pinned. Every floating-point number,
of the records, of the text summary and of the arrays, is first rounded to
nine significant digits, so that a change of the last bits of a
floating-point library does not move a pin, while a change of what the fit
computes or writes does. The inputs are exact binary fractions, so that they
are the same on every platform.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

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
        "d5a9f5328e57bc83028b8d724574977726e7c18f56177c7bf4aa69e0eeee9b9f"
    ),
    "summary_evidence": (
        "60acc62aae492eca98511058b230373e2fc0a0d8897673e5b81cb06d5194e840"
    ),
    "summary_text_evidence": (
        "c309669d1bf8ebc6d3f66e9a660262450064f8656897c11eaeadb5fcc9f1ba03"
    ),
    "marker_evidence": (
        "6a7439c323c6eac6276240a38da61e1efa27b7410a5b370d29034bbdb3d9aba2"
    ),
    "marker_digest_without_checkpoint": (
        "a0ab382b380b799fb2e45064785dee4041ca32e32d88646eccb45cf55a8f14b5"
    ),
    "summary_fast": "677214deb670ff01953832997bdfb25bd640bb988d55c8df82d8e5edcf9fc160",
    "summary_text_fast": (
        "3d932af29a3b4024d7c67d4dff00996120d3a5a56ef4b93ac2f8cb11c16378a2"
    ),
    "marker_fast": "2897ab04bd4497033d0334115a83d5f6b8f6d1246f899e265280005eeff8821d",
    "best_model_image.npy": (
        "94a740702a6dd56abe444d9113f1b99791da39759160f761caa909487e232634"
    ),
    "residual.npy": "599ec0771406991f31eebf340660bb83c929dd5a2ff8d186d9a09444726eda6e",
    "norm_residual.npy": (
        "6b4f6c3d5706edfc39b0f30ab273bb4a77f049e21bd406ac1096123ea04c288c"
    ),
    "noise.npy": "1ccd0a1ee857d6fd5e5273c74c9351fd744cff021e8e3279acbc23abd16245b4",
}
"""SHA-256 digests of what the fit writes, normalized as the module docstring
says, measured on macOS: the signature and the text summaries on 9196439, the
resolved configuration, the markers and the arrays on f7c4d6c, whose code of
the fit is that of 9196439. The two summaries in JSON were measured on 901d2f5
with weighted quantiles that keep the order of equal draws. They hold the bin
width of each parameter, which depends on those quantiles, and several of the
stand-in draws are equal in one parameter and differ in weight. Before, equal
draws were taken in the order in which the sort of the platform left them:
901d2f5 gave on Ubuntu the digest of the evidence fit pinned here, and that of
the fast fit before the change below, and two others on macOS. The resolved
configuration, the marker without a checkpoint, the summary of the fast fit
and its marker hold the settings of ``fit.fast``, those of an evidence fit
too: they were measured again when the default of ``fit.fast.starts`` went
from 4 to 64, which moves these four and no other. The signature is the value
the fit gives, its payload's digest after "sha256:"."""

ARRAYS = ("best_model_image.npy", "residual.npy", "norm_residual.npy", "noise.npy")
"""The arrays that the fit writes into the folder of the model; the fits of
both modes write the same, since their draws are the same."""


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


def _nine(value: float) -> float:
    """Return ``value`` rounded to nine significant digits, a zero positive."""
    rounded = float(f"{value:.9g}")

    return 0.0 if rounded == 0.0 else rounded


LITERAL = re.compile(
    r"(?P<string>\"(?:[^\"\\]|\\[\s\S])*\"|(?<![\w'])'(?:[^']|'')*')"
    r"|(?<![\w.+-])(?P<number>-?(?:\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+))"
    r"(?![\w.])"
)
"""A quoted string, in JSON or in YAML, or else a floating-point literal: a
number with a decimal point or an exponent, bounded by characters that are
not part of a word or of a number. A string is matched first and kept as it
is, so that a run of digits inside it, such as ``3e5`` in a digest, is never
taken for a number; an integer is kept as it is."""


def _normalized(text: str, root: Path) -> str:
    """Return the text of a record with the folder of the test as a placeholder
    and every floating-point literal rounded to nine significant digits."""

    def rounded(match: re.Match[str]) -> str:
        number = match.group("number")

        return match.group(0) if number is None else repr(_nine(float(number)))

    return LITERAL.sub(rounded, text.replace(str(root), "<root>"))


def _digest_record(path: Path, root: Path) -> str:
    """Return the digest of the text of a record in JSON or YAML, normalized."""
    text = _normalized(path.read_text(encoding="utf-8"), root)

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
            lines.append(f"{key}{separator}{_nine(number)!r}")

    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _digest_marker(path: Path, root: Path, *, keep_digest: bool) -> str:
    """Return the digest of the text of a completion marker, normalized.

    Without ``keep_digest`` its configuration digest, which covers the path of
    the checkpoint in the folder of the test, is written as a placeholder.
    """
    text = path.read_text(encoding="utf-8")

    if not keep_digest:
        text, count = re.subn(
            r"\"config_sha256\": \"[0-9a-f]{64}\"",
            '"config_sha256": "<digest>"',
            text,
        )

        assert count == 1, "the marker holds no configuration digest"

    text = _normalized(text, root)

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _digest_array(path: Path) -> str:
    """Return the digest of an array, each value rounded to nine significant digits.

    The digest covers the type and the shape of the array and its values in
    order, each written as the float nearest to it to nine significant
    digits, every NaN as ``nan`` and every zero as a positive zero. Measured
    on the fit of these tests, the smallest non-zero absolute value of each
    array is at least 6.5e-5 of its largest: 7.3e-4 for the model, 6.5e-5
    for the residuals, 2.3e-4 for the normalized residuals, whose NaN are the
    excluded pixels, and 1 for the noise. So an error of the last bit of the
    largest value is at most 0.004 of a unit of the ninth digit of any value.
    An array whose ratio fell below 1e-6, where it would be 0.2 or more,
    would have to be rounded to nine significant digits of its largest
    absolute value instead.
    """
    array = np.load(path)
    values = " ".join(repr(_nine(value)) for value in array.ravel().tolist())
    payload = f"{array.dtype.name} {array.shape} {values}"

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
    _check("config_resolved", _digest_record(directory / "config_resolved.yaml", root))
    _check("summary_evidence", _digest_record(directory / "fit_summary.json", root))
    _check("summary_text_evidence", _digest_text(directory / "fit_summary.txt", root))
    _check(
        "marker_evidence",
        _digest_marker(directory / "COMPLETE.json", root, keep_digest=False),
    )

    for name in ARRAYS:
        _check(name, _digest_array(directory / name))


def test_the_completion_digest_of_a_fit_without_a_checkpoint_is_kept(fit) -> None:
    directory = fit(filepath=None)

    assert fit.signatures == []
    _check(
        "marker_digest_without_checkpoint",
        _digest_marker(directory / "COMPLETE.json", fit.tmp_path, keep_digest=True),
    )


def test_the_fast_fit_of_the_current_preparation_writes_what_it_wrote(fit) -> None:
    directory = fit(mode="fast", filepath=None)
    root = fit.tmp_path

    assert sorted(path.name for path in directory.iterdir()) == [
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
    assert fit.signatures == []
    _check("summary_fast", _digest_record(directory / "fit_summary.json", root))
    _check("summary_text_fast", _digest_text(directory / "fit_summary.txt", root))
    _check(
        "marker_fast",
        _digest_marker(directory / "COMPLETE.json", root, keep_digest=True),
    )

    for name in ARRAYS:
        _check(name, _digest_array(directory / name))
