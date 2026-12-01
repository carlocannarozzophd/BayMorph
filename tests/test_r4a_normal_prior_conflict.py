"""Reach of the normal prior and its prior-data-conflict test.

The unit-cube transform of a normal prior keeps the coordinate inside the
open interval (0, 1), so in double precision it reaches from -38.47 to +8.21
standard deviations about the mean, and its few values above +8 are coarsely
spaced. The transform is kept as it is; instead, the prior-boundary audit
records the posterior weight beyond 7 standard deviations on each side of the
mean of every normal prior and flags a prior-data conflict when either side
reaches the mass threshold, apart from the boundary tests, whose keys and
values do not change.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.stats import norm

from baymorph.fitting.priors import NormalPrior
from baymorph.pipeline.config import resolve_config
from baymorph.pipeline.real_fit import save_real_fit_products
from baymorph.results import (
    EvidenceEstimate,
    InferenceResult,
    PosteriorSamples,
    RealFitProducts,
)
from baymorph.results.prior_boundaries import (
    NORMAL_PRIOR_CONFLICT_SIGMA,
    _normal_prior_conflict,
    audit_posterior_prior_boundaries,
)

NORMAL = {"type": "normal", "mean": 3.0, "sigma": 2.0}
UNIFORM = {"type": "uniform", "lower": 0.3, "upper": 8.0}
BOUNDARY_KEYS = {
    "status",
    "edge_fraction",
    "mass_threshold",
    "density_ratio_threshold",
    "flagged_parameters",
    "evidence_prior_sensitivity_warning",
    "parameters",
    "not_evaluated_parameters",
}


def _posterior(columns: dict[str, np.ndarray], weights=None) -> PosteriorSamples:
    """Weighted posterior of the given columns, equal weights by default."""
    samples = np.column_stack([np.asarray(v, dtype=float) for v in columns.values()])
    size = samples.shape[0]

    return PosteriorSamples(
        samples=samples,
        weights=np.full(size, 1.0 / size) if weights is None else weights,
        parameter_names=list(columns),
    )


def _gaussian(centre: float, width: float, size: int = 4_000) -> np.ndarray:
    """Deterministic Gaussian sample: quantiles on a regular grid."""
    return centre + width * norm.ppf((np.arange(size) + 0.5) / size)


def test_the_transform_reaches_minus_38_47_and_plus_8_21_sigma() -> None:
    """The documented reach is what the unchanged transform gives."""
    lowest = norm.ppf(np.nextafter(0.0, 1.0))
    highest = norm.ppf(np.nextafter(1.0, 0.0))
    prior = NormalPrior(mean=3.0, sigma=2.0)

    assert lowest == pytest.approx(-38.467405617144344, rel=1e-12)
    assert highest == pytest.approx(8.209536151601387, rel=1e-12)
    assert norm.sf(highest) == pytest.approx(1.11e-16, rel=1e-2)
    assert prior.transform(0.0) == 3.0 + 2.0 * lowest
    assert prior.transform(1.0) == 3.0 + 2.0 * highest
    assert NORMAL_PRIOR_CONFLICT_SIGMA == 7.0
    assert NORMAL_PRIOR_CONFLICT_SIGMA < highest


@pytest.mark.parametrize(("side", "sign"), [("upper", 1.0), ("lower", -1.0)])
def test_a_posterior_beyond_seven_sigma_is_a_prior_data_conflict(
    side: str, sign: float
) -> None:
    """Either tail is flagged, apart from the boundary tests."""
    re_values = _gaussian(3.0 + sign * 2.0 * 7.5, 2.0 * 0.2)
    posterior = _posterior({"re": re_values, "n": _gaussian(4.0, 0.3)})

    diagnostics = audit_posterior_prior_boundaries(
        posterior, {"re": NORMAL, "n": UNIFORM}
    )
    conflict = diagnostics["prior_data_conflict"]
    entry = conflict["parameters"]["re"]
    expected = float(np.mean(sign * (re_values - 3.0) > 14.0))

    assert conflict["status"] == "prior_data_conflict"
    assert conflict["flagged_parameters"] == ["re"]
    assert conflict["sigma_multiple"] == 7.0
    assert conflict["mass_threshold"] == 1.0e-2
    assert entry["prior_data_conflict"] is True
    assert entry[f"{side}_tail_mass"] == pytest.approx(expected)
    assert expected > 0.99
    assert entry["lower_tail_mass" if side == "upper" else "upper_tail_mass"] == 0
    assert (entry["mean"], entry["sigma"]) == (3.0, 2.0)
    # The boundary part is unchanged: the normal prior has no bound.
    assert set(diagnostics) == BOUNDARY_KEYS | {"prior_data_conflict"}
    assert diagnostics["status"] == "clear"
    assert diagnostics["flagged_parameters"] == []
    assert diagnostics["not_evaluated_parameters"] == {
        "re": "a NormalPrior has no bounded uniform measure to audit"
    }
    assert list(diagnostics["parameters"]) == ["n"]
    json.dumps(diagnostics)


def test_the_rule_is_per_side_like_the_edge_mass_test() -> None:
    """0.6 % beyond each side is clear; 1.2 % beyond one side is flagged."""
    size = 1_000
    centre = np.linspace(2.0, 4.0, size)
    weights = np.full(size, 1.0 / size)
    both = centre.copy()
    both[:6] = 3.0 - 2.0 * 7.2
    both[6:12] = 3.0 + 2.0 * 7.2
    one = centre.copy()
    one[:12] = 3.0 + 2.0 * 7.2

    split = audit_posterior_prior_boundaries(
        _posterior({"re": both}, weights), {"re": NORMAL}
    )["prior_data_conflict"]
    single = audit_posterior_prior_boundaries(
        _posterior({"re": one}, weights), {"re": NORMAL}
    )["prior_data_conflict"]
    looser = audit_posterior_prior_boundaries(
        _posterior({"re": one}, weights), {"re": NORMAL}, mass_threshold=0.05
    )["prior_data_conflict"]

    assert split["parameters"]["re"]["lower_tail_mass"] == pytest.approx(0.006)
    assert split["parameters"]["re"]["upper_tail_mass"] == pytest.approx(0.006)
    assert split["status"] == "clear"
    assert split["flagged_parameters"] == []
    assert single["parameters"]["re"]["upper_tail_mass"] == pytest.approx(0.012)
    assert single["status"] == "prior_data_conflict"
    assert looser["status"] == "clear"


def test_an_audit_without_a_normal_prior_has_nothing_to_test() -> None:
    """No normal prior: the conflict test is not evaluated."""
    diagnostics = audit_posterior_prior_boundaries(
        _posterior({"n": _gaussian(4.0, 0.3)}), {"n": UNIFORM}
    )

    assert diagnostics["status"] == "clear"
    assert diagnostics["prior_data_conflict"] == {
        "status": "not_evaluated",
        "sigma_multiple": 7.0,
        "mass_threshold": 1.0e-2,
        "flagged_parameters": [],
        "parameters": {},
        "not_evaluated_parameters": {},
    }


def test_a_normal_prior_without_usable_weights_is_not_evaluated() -> None:
    """No sample with a valid value and a positive weight: nothing measured."""
    prior = NormalPrior(mean=0.0, sigma=1.0)

    assert (
        _normal_prior_conflict(
            np.array([9.0, 10.0]), np.zeros(2), prior, mass_threshold=1.0e-2
        )
        is None
    )


def test_a_fit_warns_and_records_a_conflict_in_its_summary(tmp_path) -> None:
    """The fit warns, and fit_summary.json carries the conflict."""
    config = resolve_config(
        {
            "object": {"name": "test"},
            "data": {"image_path": "image.fits"},
            "outputs": {"root": str(tmp_path)},
            "fit": {
                "models": ["single_sersic"],
                "priors": {
                    "single_sersic": {
                        "flux": {"type": "normal", "mean": 100.0, "sigma": 5.0}
                    }
                },
            },
        }
    )
    flux = _gaussian(100.0 + 5.0 * 7.6, 1.0, size=200)
    posterior = InferenceResult(
        posterior=PosteriorSamples(
            samples=flux[:, None],
            weights=np.full(flux.size, 1.0 / flux.size),
            parameter_names=["flux"],
            log_likelihood=np.zeros(flux.size),
        ),
        evidence=EvidenceEstimate(logz=-10.0, uncertainty=0.1, method="test"),
    )
    products = RealFitProducts(
        posterior=posterior,
        best_parameters={"flux": float(np.median(flux))},
        best_model_image=np.zeros((2, 2)),
        residual=np.zeros((2, 2)),
        norm_residual=np.zeros((2, 2)),
        chi2=1.0,
        ndof=3,
        reduced_chi2=1.0 / 3.0,
        model_name="single_sersic",
    )

    with pytest.warns(RuntimeWarning, match="prior-data conflict.*flux"):
        save_real_fit_products(config, "single_sersic", products)

    summary = json.loads(
        (tmp_path / "test" / "fits" / "single_sersic" / "fit_summary.json")
        .read_text()
    )
    conflict = summary["prior_boundary_diagnostics"]["prior_data_conflict"]

    assert conflict["status"] == "prior_data_conflict"
    assert conflict["flagged_parameters"] == ["flux"]
    assert products.summary()["prior_boundary_diagnostics"] is not None
