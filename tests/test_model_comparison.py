"""The comparison of the models fitted to one image by their evidences.

Every pair of models has its Bayes factor with its error, and the models are
ranked against the best one. Beside them the file holds the prior of every
parameter with its volume, checked here against evidences integrated
numerically, the digests of the inputs that the fits share, and the digest of
the configuration of each fit, as its completion marker records it. A finished
fit made on other inputs is not reused, so it is never compared. A saved
comparison is never lost under ``outputs.overwrite: false``, and never
outlives an evidence it holds.
"""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pytest
from scipy.integrate import trapezoid

from baymorph.pipeline import outputs, real_fit
from baymorph.pipeline.config import resolve_config
from baymorph.pipeline.prior_config import parse_prior_config
from baymorph.results import (
    EvidenceEstimate,
    InferenceResult,
    PosteriorSamples,
    RealFitProducts,
)
from baymorph.simulation.psf import GaussianPSF

from stand_in_fit import LOGZ, configuration, install

PAIR = ("single_sersic", "double_sersic")


def _products(logz: float, error: float | None) -> RealFitProducts:
    """Return the products of a fit of which only the evidence matters."""
    image = np.zeros((2, 2))

    return RealFitProducts(
        posterior=InferenceResult(
            posterior=PosteriorSamples(np.zeros((1, 1)), np.ones(1), ["flux"]),
            evidence=EvidenceEstimate(logz=logz, uncertainty=error, method="nautilus"),
        ),
        best_parameters={},
        best_model_image=image,
        residual=image,
        norm_residual=image,
        chi2=1.0,
        ndof=1,
        reduced_chi2=1.0,
    )


# --- The Bayes factors ------------------------------------------------------------


def test_every_pair_of_models_is_compared_and_ranked_against_the_best() -> None:
    # Errors 0.3 and 0.4 make 0.5 in quadrature; bulge_disk states no error.
    record = real_fit._compute_bayesian_model_comparison(
        {
            "single_sersic": _products(-110.0, 0.3),
            "double_sersic": _products(-106.5, 0.4),
            "bulge_disk": _products(-107.5, None),
        }
    )

    assert record["log_bayes_factor"] == {
        "bulge_disk_over_double_sersic": -1.0,
        "bulge_disk_over_single_sersic": 2.5,
        "double_sersic_over_single_sersic": 3.5,
    }
    assert record["delta_logz"] == {
        "bulge_disk_minus_double_sersic": -1.0,
        "bulge_disk_minus_single_sersic": 2.5,
        "double_sersic_minus_single_sersic": 3.5,
    }
    assert record["delta_logz_error"] == {
        "bulge_disk_minus_double_sersic": None,
        "bulge_disk_minus_single_sersic": None,
        "double_sersic_minus_single_sersic": pytest.approx(0.5, rel=1e-12),
        "combination": "quadrature_assuming_independent_estimates",
    }
    assert record["bayes_factor"] == {
        "bulge_disk_over_double_sersic": pytest.approx(0.36787944, rel=1e-7),
        "bulge_disk_over_single_sersic": pytest.approx(12.18249396, rel=1e-7),
        "double_sersic_over_single_sersic": pytest.approx(33.11545196, rel=1e-7),
    }
    assert record["ranking"] == [
        {
            "model": "double_sersic",
            "log_bayes_factor_of_best": 0.0,
            "log_bayes_factor_error": 0.0,
        },
        {
            "model": "bulge_disk",
            "log_bayes_factor_of_best": 1.0,
            "log_bayes_factor_error": None,
        },
        {
            "model": "single_sersic",
            "log_bayes_factor_of_best": 3.5,
            "log_bayes_factor_error": pytest.approx(0.5, rel=1e-12),
        },
    ]


@pytest.mark.parametrize("models", itertools.permutations(PAIR))
@pytest.mark.parametrize("delta", [3.0, -3.0])
def test_the_name_of_a_pair_depends_on_neither_the_order_nor_the_result(
    models, delta: float
) -> None:
    logz = {"single_sersic": -10.0, "double_sersic": -10.0 + delta}
    record = real_fit._compute_bayesian_model_comparison(
        {name: _products(logz[name], None) for name in models}
    )

    assert record["log_bayes_factor"] == {"double_sersic_over_single_sersic": delta}
    assert record["delta_logz_error"]["combination"] is None
    assert record["ranking"][0]["model"] == (
        "double_sersic" if delta > 0 else "single_sersic"
    )


@pytest.mark.parametrize("delta", [800.0, -800.0])
def test_a_bayes_factor_beyond_double_precision_is_left_to_its_logarithm(
    delta: float,
) -> None:
    # exp(800) overflows and exp(-800) is not zero: neither is written.
    record = real_fit._compute_bayesian_model_comparison(
        {"single_sersic": _products(0.0, 0.1), "double_sersic": _products(delta, 0.1)}
    )

    assert record["bayes_factor"] == {"double_sersic_over_single_sersic": None}
    assert record["log_bayes_factor"] == {"double_sersic_over_single_sersic": delta}


# --- The priors -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "peak", "coordinate", "volume"),
    [
        ({"type": "uniform", "lower": 2.0, "upper": 10.0}, 3 / 8, float, 8.0),
        (
            {"type": "log_uniform", "lower": 0.5, "upper": 50.0},
            1 / 2,
            math.log,
            math.log(100.0),
        ),
        (
            {"type": "normal", "mean": 3.0, "sigma": 0.25},
            1 / 2,
            float,
            0.25 * math.sqrt(2.0 * math.pi),
        ),
        # The density 12 x^2 (1 - x) is largest at x = 2/3, where it is 16/9
        # and where 16/27 of the prior lies below, on a range of width 3.
        (
            {"type": "beta", "alpha": 3.0, "beta": 2.0, "lower": 1.0, "upper": 4.0},
            16 / 27,
            float,
            27 / 16,
        ),
        # The density 4 (1 - x)^3 is largest at the lower bound.
        ({"type": "beta", "alpha": 1.0, "beta": 4.0}, 0.0, float, 1 / 4),
        ({"type": "beta", "alpha": 1.0, "beta": 1.0}, 1 / 2, float, 1.0),
    ],
)
def test_the_volume_of_a_prior_is_what_divides_the_integral_of_the_likelihood(
    config: dict, peak: float, coordinate, volume: float
) -> None:
    """The evidence of a narrow likelihood is its integral over the volume.

    The likelihood is a Gaussian of width 1e-4 volumes in the coordinate of
    the prior, centred where the prior is densest, at the unit-cube coordinate
    ``peak``. Both integrals are sums over a fine grid of that coordinate.
    """
    prior = parse_prior_config(config)
    unit = np.linspace(max(peak - 1e-3, 0.0), peak + 1e-3, 8001)
    values = np.array([coordinate(prior.transform(value)) for value in unit])
    centre = coordinate(prior.transform(peak))
    likelihood = np.exp(-0.5 * ((values - centre) / (1e-4 * volume)) ** 2)
    evidence = trapezoid(likelihood, unit)
    integral = trapezoid(likelihood, values)

    assert integral / evidence == pytest.approx(volume, rel=3e-4)
    assert prior.volume == pytest.approx(volume, rel=1e-12)


@pytest.mark.parametrize(
    "config",
    [
        {"type": "beta", "alpha": 0.5, "beta": 2.0},
        {"type": "beta", "alpha": 2.0, "beta": 0.9},
        {"type": "fixed", "value": 1.0},
    ],
)
def test_a_prior_without_a_largest_density_has_no_volume(config: dict) -> None:
    assert parse_prior_config(config).volume is None


def test_the_priors_of_a_model_are_those_of_its_fit() -> None:
    resolved = resolve_config(configuration("runs", "single_sersic"))
    record = real_fit._prior_records(
        resolved, "single_sersic", {"target_x": 10.0, "target_y": 12.0}
    )
    volumes = {
        "flux": math.log(1.0e4),
        "re": 119.0,
        "n": 5.5,
        "q": 0.6,
        "theta": math.pi,
        "x0": 16.0,
        "y0": 16.0,
        "background_level": 100.0,
    }

    assert {name: prior["volume"] for name, prior in record.items()} == (
        pytest.approx(volumes, rel=1e-12)
    )
    # The centre is given about the target, and read in pixels of the cutout.
    assert record["y0"] == {
        "type": "uniform",
        "lower": 4.0,
        "upper": 20.0,
        "volume": 16.0,
    }


@pytest.mark.parametrize(
    "prior",
    [
        {"type": "uniform", "lower": 0.25, "upper": 1.0},
        {"type": "log_uniform", "lower": 0.25, "upper": 1.0},
        {"type": "normal", "mean": 0.7, "sigma": 0.1},
        {"type": "beta", "alpha": 2.0, "beta": 3.0, "lower": 0.25, "upper": 1.0},
    ],
)
def test_the_record_of_a_prior_is_its_configuration_with_its_volume(prior) -> None:
    config = configuration("runs", "single_sersic")
    config["fit"]["priors"]["single_sersic"]["q"] = prior
    record = real_fit._prior_records(
        resolve_config(config), "single_sersic", {"target_x": 10.0, "target_y": 12.0}
    )["q"]

    assert record.pop("volume") == parse_prior_config(prior).volume
    assert record == prior


# --- The file and outputs.overwrite ----------------------------------------------


@pytest.mark.parametrize(
    ("saved", "message"),
    [
        ({"logz": {"a": -1.0, "b": -2.0, "c": -3.0}}, r"those of \['c'\]"),
        ({"logz": {"a": -1.0, "b": -2.5}}, r"those of \['b'\]"),
        ({"run": 1}, "cannot be read"),
        ("not a comparison", "cannot be read"),
    ],
)
def test_a_saved_comparison_is_replaced_only_when_told_to(
    tmp_path, saved, message: str
) -> None:
    path = tmp_path / "model_comparison" / "bayes_factor.json"
    path.parent.mkdir()
    path.write_text(json.dumps(saved))
    before = path.read_bytes()
    comparison = {"logz": {"a": -1.0, "b": -2.0}}

    with pytest.raises(FileExistsError, match=message):
        outputs.save_model_comparison(path, comparison, overwrite=False)

    assert path.read_bytes() == before

    outputs.save_model_comparison(path, comparison, overwrite=True)

    assert json.loads(path.read_text()) == comparison


def test_a_saved_comparison_gains_further_models(tmp_path) -> None:
    path = tmp_path / "model_comparison" / "bayes_factor.json"
    comparison = {"logz": {"a": -1.0, "b": -2.0}}
    outputs.save_model_comparison(path, comparison, overwrite=False)
    written = path.read_bytes()
    outputs.save_model_comparison(path, comparison, overwrite=False)

    assert path.read_bytes() == written

    longer = {"logz": {"c": -3.0, "b": -2.0, "a": -1.0}}
    outputs.save_model_comparison(path, longer, overwrite=False)

    assert json.loads(path.read_text()) == longer
    assert [item.name for item in path.parent.iterdir()] == ["bayes_factor.json"]


# --- The run ----------------------------------------------------------------------


def _run(root, *models: str, overwrite: bool = False, **fit):
    config = configuration(root, *models, **fit)
    config["outputs"]["overwrite"] = overwrite

    return real_fit.run_real_fit_from_config(config)


def test_the_comparison_records_the_fits_it_was_made_from(
    tmp_path, monkeypatch
) -> None:
    inputs = install(monkeypatch)
    products = _run(tmp_path, *PAIR, comparison={"enabled": True})
    path = tmp_path / "galaxy" / "model_comparison" / "bayes_factor.json"
    record = json.loads(path.read_text())
    markers = {
        name: json.loads(
            (tmp_path / "galaxy" / "fits" / name / "COMPLETE.json").read_text()
        )
        for name in PAIR
    }

    assert record["logz"] == {name: LOGZ[name] for name in PAIR}
    assert record["log_bayes_factor"] == {"double_sersic_over_single_sersic": 3.5}

    for name, marker in markers.items():
        parameters = products[name].posterior.parameter_names

        assert record["config_sha256"][name] == marker["config_sha256"]
        assert record["baymorph_source"] == marker["baymorph_source"]
        assert record["runtime_versions"] == marker["runtime_versions"]
        assert record["inputs"] == products[name].posterior.provenance["inputs"]
        assert sorted(record["priors"][name]) == sorted(parameters)

    # Run again, both fits are read back and the same comparison is written.
    written = path.read_bytes()
    _run(tmp_path, *PAIR, comparison={"enabled": True})

    assert inputs.sampled == list(PAIR)
    assert path.read_bytes() == written


@pytest.mark.parametrize("models", [("single_sersic",), PAIR, PAIR[::-1]])
@pytest.mark.parametrize(
    ("changed", "digest"),
    [
        ("data", "data"),
        ("mask", "mask"),
        ("noise", "noise"),
        # The normalization of the likelihood depends on these two as well.
        ("kernel", "likelihood"),
        ("gain", "likelihood"),
        ("psf", "psf"),
    ],
)
def test_a_finished_fit_of_other_inputs_is_neither_reused_nor_compared(
    tmp_path, monkeypatch, changed: str, digest: str, models
) -> None:
    """The configuration is the same, and what it names was built again.

    The run stops before it samples a model, also when the finished one is the
    last of its list.
    """
    inputs = install(monkeypatch)
    _run(tmp_path, "single_sersic")
    values = {
        "data": inputs.data + 1.0e-6,
        "mask": inputs.mask | (np.indices(inputs.mask.shape)[0] == 0),
        "noise": inputs.noise * (1.0 + 1.0e-6),
        "kernel": np.where(inputs.kernel == 1.0, 1.0, 0.99 * inputs.kernel),
        "gain": 2.0,
        "psf": GaussianPSF(fwhm=2.6),
    }
    setattr(inputs, changed, values[changed])

    with pytest.raises(FileExistsError, match=rf"digest of the present {digest}: the"):
        _run(tmp_path, *models, comparison={"enabled": len(models) > 1})

    assert inputs.sampled == ["single_sersic"]
    assert not (tmp_path / "galaxy" / "model_comparison" / "bayes_factor.json").exists()


def test_a_finished_fit_without_its_posterior_is_not_reused(
    tmp_path, monkeypatch
) -> None:
    install(monkeypatch)
    _run(tmp_path, "single_sersic")
    (tmp_path / "galaxy" / "fits" / "single_sersic" / "posterior.npz").unlink()

    with pytest.raises(FileExistsError, match="holds no posterior.npz, which records"):
        _run(tmp_path, "single_sersic")


@pytest.mark.parametrize(("mode", "kept"), [("evidence", False), ("fast", True)])
def test_a_new_evidence_fit_removes_the_comparison_of_the_earlier_one(
    tmp_path, monkeypatch, mode: str, kept: bool
) -> None:
    install(monkeypatch)
    _run(tmp_path, *PAIR, comparison={"enabled": True})
    path = tmp_path / "galaxy" / "model_comparison" / "bayes_factor.json"

    assert path.is_file()

    # A model that is not compared leaves the comparison, in either mode.
    _run(tmp_path, "bulge_disk", mode=mode, overwrite=True)

    assert path.is_file()

    _run(tmp_path, "single_sersic", mode=mode, overwrite=True)

    assert path.is_file() is kept


def test_a_run_with_a_further_model_extends_the_comparison(
    tmp_path, monkeypatch
) -> None:
    inputs = install(monkeypatch)
    _run(tmp_path, *PAIR, comparison={"enabled": True})
    _run(tmp_path, "bulge_disk", *PAIR, comparison={"enabled": True})
    path = tmp_path / "galaxy" / "model_comparison" / "bayes_factor.json"
    record = json.loads(path.read_text())

    assert inputs.sampled == [*PAIR, "bulge_disk"]
    assert record["log_bayes_factor"] == {
        "bulge_disk_over_double_sersic": -1.0,
        "bulge_disk_over_single_sersic": 2.5,
        "double_sersic_over_single_sersic": 3.5,
    }
    assert [row["model"] for row in record["ranking"]] == [
        "double_sersic",
        "bulge_disk",
        "single_sersic",
    ]


def test_a_comparison_that_would_be_lost_stops_the_run_before_it_samples(
    tmp_path, monkeypatch
) -> None:
    inputs = install(monkeypatch)
    _run(tmp_path, *PAIR, comparison={"enabled": True})
    path = tmp_path / "galaxy" / "model_comparison" / "bayes_factor.json"
    before = path.read_bytes()

    with pytest.raises(FileExistsError, match=r"those of \['double_sersic'\]"):
        _run(tmp_path, "single_sersic", "bulge_disk", comparison={"enabled": True})

    assert inputs.sampled == list(PAIR)
    assert path.read_bytes() == before
