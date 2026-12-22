"""The joint fit audits its posterior against the declared priors.

As after the fit of one image, the posterior of a joint fit is checked
against the bounds of its priors, and each normal prior for a conflict with
the data. The audited posterior is the one the joint corner plot draws: a
shared parameter under its name, an independent one as ``<name>__<image>``,
and a hierarchical or wavelength-coupled parameter as its value in each
image, ``<name>__<image>``, in place of its sampled coordinates. The verdict
is stored with the joint posterior, in ``posterior.npz`` and in
``fit_summary.json``, and the fit raises the warnings of the fit of one
image, in the same words.
"""

from __future__ import annotations

import json
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.wcs import WCS

from baymorph.models.geometry import get_model_geometry
from baymorph.observation.model_parameter_transforms import SkyModelParameterTransform
from baymorph.pipeline import multi_observation_fit
from baymorph.pipeline.likelihood_state import RealFitLikelihoodState
from baymorph.pipeline.multi_observation_config import (
    build_multi_observation_parameter_layout,
    multi_observation_posterior_priors,
)
from baymorph.pipeline.multi_observation_outputs import multi_observation_paths
from baymorph.results import InferenceResult, PosteriorSamples
from baymorph.results.prior_boundaries import prior_boundary_warning_messages
from baymorph.simulation.psf import GaussianPSF

BANDS = ("g", "r")
SHAPE = (11, 11)
SIZE = 4000
FULL_PERIOD = {"type": "uniform", "lower": -0.5 * np.pi, "upper": 0.5 * np.pi}
NORMAL = {"type": "normal", "mean": 0.0, "sigma": 0.1}
PSF = GaussianPSF(fwhm=2.5)

BOUNDARY_WORDS = (
    "Posterior contact with a declared prior boundary was detected for: {}. "
    "Posterior summaries and Bayesian-evidence interpretation may be "
    "sensitive to the declared prior support."
)
CONFLICT_WORDS = (
    "A prior-data conflict was detected for: {}. At least 0.01 of the "
    "posterior weight lies more than 7 standard deviations from the mean of "
    "the normal prior, so the data contradict the declared prior: posterior "
    "summaries and Bayesian-evidence interpretation depend on it. Nautilus, "
    "Dynesty and the fast mode reach no further than 8.21 standard deviations "
    "above the mean."
)
FULL_PERIOD_REASON = (
    "the prior is uniform over one full period of a periodic parameter, so "
    "its bounds are not boundaries"
)


def _uniform(lower: float, upper: float) -> dict:
    return {"type": "uniform", "lower": lower, "upper": upper}


def _config(tmp_path, *, outputs: bool = True) -> dict:
    """Return a sky-frame joint configuration with every kind of coupling."""
    parameters = {
        "flux": {
            "coupling": "independent",
            "priors": {band: _uniform(10.0, 1.0e4) for band in BANDS},
        },
        "re_arcsec": {"coupling": "shared", "prior": _uniform(0.1, 5.0)},
        "n": {"coupling": "hierarchical", "prior": _uniform(0.5, 6.0)},
        "q": {"coupling": "shared", "prior": _uniform(0.4, 1.0)},
        "position_angle": {"coupling": "shared", "prior": FULL_PERIOD},
        "ra": {"coupling": "shared", "prior": _uniform(149.99, 150.01)},
        "dec": {"coupling": "shared", "prior": _uniform(1.99, 2.01)},
        "background_level": {
            "coupling": "independent",
            "priors": {"g": NORMAL, "r": _uniform(-5.0, 5.0)},
        },
    }
    config = {
        "observations": {band: {"config_path": f"{band}.yaml"} for band in BANDS},
        "fit": {
            "models": ["single_sersic"],
            "likelihood": {"type": "poisson_gaussian"},
            "sampler": {"name": "dynesty", "nlive": 50, "seed": 4, "n_processes": 1},
            "multi_observation": {"parameter_frame": "sky", "parameters": parameters},
        },
    }

    if outputs:
        config["outputs"] = {"root": str(tmp_path / "runs"), "analysis_name": "joint"}

    return config


def _result(config: dict) -> InferenceResult:
    """Return a weighted joint posterior with three kinds of contact."""
    rng = np.random.default_rng(11)
    values = {
        "flux__g": rng.normal(500.0, 5.0, SIZE),
        "flux__r": rng.normal(600.0, 5.0, SIZE),
        "re_arcsec": rng.normal(1.0, 0.02, SIZE),
        "n__rho": rng.uniform(0.0, 0.02, SIZE),
        # n lies at the lower bound of its prior in image g, inside it in r.
        "n__z__g": rng.normal(-4.0, 0.2, SIZE),
        "n__z__r": rng.normal(0.0, 0.2, SIZE),
        # q piles up against the lower bound of its prior.
        "q": 0.4 + np.abs(rng.normal(0.0, 0.01, SIZE)),
        "position_angle": rng.normal(0.3, 0.05, SIZE),
        "ra": rng.normal(150.0, 1.0e-5, SIZE),
        "dec": rng.normal(2.0, 1.0e-5, SIZE),
        # 50 standard deviations above the mean of its normal prior.
        "background_level__g": rng.normal(5.0, 0.05, SIZE),
        "background_level__r": rng.normal(0.0, 0.1, SIZE),
    }
    names = build_multi_observation_parameter_layout(config).parameter_set.names
    log_likelihood = np.zeros(SIZE)
    log_likelihood[0] = 1.0

    return InferenceResult(
        posterior=PosteriorSamples(
            samples=np.column_stack([values[name] for name in names]),
            weights=np.full(SIZE, 1.0 / SIZE),
            parameter_names=names,
            log_likelihood=log_likelihood,
        ),
        diagnostics={},
        provenance={"backend": "test"},
    )


def _wcs() -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.0, 2.0]
    wcs.wcs.crpix = [6.0, 6.0]
    wcs.wcs.cdelt = [-0.2 / 3600.0, 0.2 / 3600.0]

    return wcs


def _stub_joint_fit(monkeypatch, result: InferenceResult) -> None:
    """Stub the products of each image, their WCS and the backend."""
    observation_configs = {band: {"fit": {}} for band in BANDS}

    monkeypatch.setattr(
        multi_observation_fit,
        "resolve_multi_observation_config",
        lambda config, base_dir: (
            observation_configs,
            build_multi_observation_parameter_layout(config),
        ),
    )
    monkeypatch.setattr(
        multi_observation_fit,
        "load_image_preparation_products",
        lambda config: SimpleNamespace(
            prepared_data=np.zeros(SHAPE),
            noise=np.ones(SHAPE),
            fitting_mask=np.zeros(SHAPE, dtype=bool),
            target_x=5.0,
            target_y=5.0,
            cutout_bounds={"xmin": 0, "xmax": 11, "ymin": 0, "ymax": 11},
        ),
    )
    monkeypatch.setattr(
        multi_observation_fit, "_load_psf_from_config", lambda config: PSF
    )
    monkeypatch.setattr(
        multi_observation_fit,
        "prepare_real_fit_likelihood_state",
        lambda config, image_products: RealFitLikelihoodState(
            likelihood_type="poisson_gaussian",
            noise=np.ones(SHAPE),
            metadata={"normalization_complete": True},
        ),
    )
    monkeypatch.setattr(
        multi_observation_fit,
        "_build_sky_parameter_transforms",
        lambda *, observation_configs, image_products, model_name: {
            band: SkyModelParameterTransform(
                wcs=_wcs(), geometry=get_model_geometry(model_name)
            )
            for band in observation_configs
        },
    )
    monkeypatch.setattr(
        multi_observation_fit,
        "make_sampler",
        lambda config, *, problem: SimpleNamespace(fit=lambda **kwargs: result),
    )


def _audit_warnings(caught) -> list[str]:
    prefixes = ("Posterior contact", "A prior-data conflict")

    return [
        str(warning.message)
        for warning in caught
        if issubclass(warning.category, RuntimeWarning)
        and str(warning.message).startswith(prefixes)
    ]


@pytest.fixture
def joint_fit(tmp_path, monkeypatch):
    """Run the public joint fit with outputs; return products and warnings."""
    config = _config(tmp_path)
    _stub_joint_fit(monkeypatch, _result(config))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        products = multi_observation_fit.run_multi_observation_fit_from_config(
            config
        )

    return SimpleNamespace(
        config=config,
        products=products,
        diagnostics=products.posterior.diagnostics["prior_boundary_diagnostics"],
        warnings=_audit_warnings(caught),
    )


def test_a_shared_parameter_against_its_lower_bound_is_flagged(joint_fit):
    entry = joint_fit.diagnostics["parameters"]["q"]

    assert joint_fit.diagnostics["status"] == "boundary_contact"
    assert entry["boundary_contact"] is True
    assert entry["lower_edge_mass"] >= 0.01
    assert joint_fit.diagnostics["parameters"]["re_arcsec"]["boundary_contact"] is False


def test_an_independent_normal_prior_in_conflict_is_flagged_in_its_image(joint_fit):
    conflict = joint_fit.diagnostics["prior_data_conflict"]

    assert conflict["status"] == "prior_data_conflict"
    assert conflict["flagged_parameters"] == ["background_level__g"]
    assert conflict["parameters"]["background_level__g"][
        "upper_tail_mass"
    ] == pytest.approx(1.0)
    assert "background_level__g" in joint_fit.diagnostics["not_evaluated_parameters"]
    assert (
        joint_fit.diagnostics["parameters"]["background_level__r"]["boundary_contact"]
        is False
    )


def test_a_hierarchical_value_at_a_bound_is_flagged_in_its_image(joint_fit):
    audited = joint_fit.diagnostics["parameters"]
    not_evaluated = joint_fit.diagnostics["not_evaluated_parameters"]

    assert audited["n__g"]["boundary_contact"] is True
    assert audited["n__g"]["lower_edge_mass"] == pytest.approx(1.0)
    assert audited["n__r"]["boundary_contact"] is False
    # The sampled coordinates are replaced by the values in each image.
    for name in ("n__rho", "n__z__g", "n__z__r"):
        assert name not in audited
        assert name not in not_evaluated

    assert joint_fit.diagnostics["flagged_parameters"] == ["n__g", "q"]


def test_the_bounds_of_the_drawn_parameters_are_recorded(joint_fit):
    """The corner plot takes them, one entry for each column that it draws."""
    bounds = joint_fit.products.posterior.diagnostics["prior_bounds"]

    assert bounds["q"] == [0.4, 1.0]
    assert bounds["position_angle"] == [-0.5 * np.pi, 0.5 * np.pi]
    assert bounds["n__g"] == bounds["n__r"] == [0.5, 6.0]
    # Neither a normal prior nor a sampled coordinate of n is a drawn bound.
    assert not {"background_level__g", "n__rho", "n__z__g"} & set(bounds)


def test_a_position_angle_uniform_over_one_period_is_not_evaluated(joint_fit):
    assert "position_angle" not in joint_fit.diagnostics["parameters"]
    assert (
        joint_fit.diagnostics["not_evaluated_parameters"]["position_angle"]
        == FULL_PERIOD_REASON
    )


def test_the_diagnostics_are_saved_with_the_joint_posterior(joint_fit):
    paths = multi_observation_paths(joint_fit.config)["fits"]["single_sersic"]
    expected = json.loads(json.dumps(joint_fit.diagnostics))

    with paths["fit_summary"].open() as stream:
        summary = json.load(stream)

    saved = InferenceResult.load(paths["posterior"])

    assert summary["prior_boundary_diagnostics"] == expected
    assert saved.diagnostics["prior_boundary_diagnostics"] == expected
    assert paths["complete"].exists()


def test_the_warnings_carry_the_words_of_the_fit_of_one_image(joint_fit):
    expected = [
        BOUNDARY_WORDS.format("n__g, q"),
        CONFLICT_WORDS.format("background_level__g"),
    ]

    assert joint_fit.warnings == expected
    assert prior_boundary_warning_messages(joint_fit.diagnostics) == expected


def test_a_fit_kept_in_memory_is_audited_too(tmp_path, monkeypatch):
    config = _config(tmp_path, outputs=False)
    _stub_joint_fit(monkeypatch, _result(config))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        products = multi_observation_fit.run_multi_observation_fit_from_config(
            config, require_outputs=False
        )

    diagnostics = products.posterior.diagnostics["prior_boundary_diagnostics"]

    assert diagnostics["flagged_parameters"] == ["n__g", "q"]
    assert len(_audit_warnings(caught)) == 2
    assert list(tmp_path.iterdir()) == []


def test_a_clear_audit_raises_no_warning():
    clear = {"status": "clear", "prior_data_conflict": {"status": "not_evaluated"}}

    assert prior_boundary_warning_messages(clear) == []


def _wavelength_config() -> dict:
    """Return a detector-frame configuration with a wavelength-coupled angle."""
    flux = _uniform(10.0, 1.0e4)
    parameters = {
        "flux_bulge": {
            "coupling": "independent",
            "priors": {"g": flux, "r": _uniform(20.0, 2.0e4)},
        },
        "re_bulge": {"coupling": "shared", "prior": _uniform(1.0, 10.0)},
        "n_bulge": {"coupling": "shared", "prior": _uniform(1.5, 6.0)},
        "q_bulge": {"coupling": "shared", "prior": _uniform(0.4, 1.0)},
        "theta_bulge": {"coupling": "wavelength", "prior": FULL_PERIOD},
        "flux_disk": {"coupling": "hierarchical", "prior": flux},
        "re_disk": {"coupling": "shared", "prior": _uniform(5.0, 30.0)},
        "n_disk": {"coupling": "shared", "prior": _uniform(0.5, 3.0)},
        "q_disk": {"coupling": "shared", "prior": _uniform(0.4, 1.0)},
        "theta_disk": {"coupling": "shared", "prior": _uniform(-1.0, 1.0)},
        "x0": {"coupling": "shared", "prior": _uniform(2.0, 8.0)},
        "y0": {"coupling": "shared", "prior": _uniform(2.0, 8.0)},
        "background_level": {
            "coupling": "independent",
            "priors": {"g": NORMAL, "r": NORMAL},
        },
    }
    wavelengths = {"g": 477.0, "r": 623.0}

    return {
        "observations": {
            band: {
                "config_path": f"{band}.yaml",
                "covariates": {
                    "wavelength": {"value": wavelengths[band], "unit": "nm"}
                },
            }
            for band in BANDS
        },
        "fit": {
            "models": ["double_sersic"],
            "multi_observation": {
                "parameter_frame": "detector",
                "parameters": parameters,
            },
        },
    }


def test_each_column_takes_its_declared_prior_and_period():
    config = _wavelength_config()
    layout = build_multi_observation_parameter_layout(config)
    parameters = config["fit"]["multi_observation"]["parameters"]

    priors, periods = multi_observation_posterior_priors(config, layout)

    assert priors["re_bulge"] is parameters["re_bulge"]["prior"]
    assert priors["flux_bulge__r"] is parameters["flux_bulge"]["priors"]["r"]
    for band in BANDS:
        assert priors[f"flux_disk__{band}"] is parameters["flux_disk"]["prior"]
        assert priors[f"theta_bulge__{band}"] is FULL_PERIOD
        assert priors[f"background_level__{band}"] is NORMAL

    assert periods == {
        "theta_bulge__g": np.pi,
        "theta_bulge__r": np.pi,
        "theta_disk": np.pi,
    }
    assert set(priors) == set(
        layout.joint_physical_posterior(_samples(layout)).parameter_names
    )


def _samples(layout, size: int = 50) -> PosteriorSamples:
    rng = np.random.default_rng(5)
    names = layout.parameter_set.names
    samples = np.column_stack(
        [
            rng.uniform(0.01, 0.99, size)
            if name.endswith(("__rho", "__rstar"))
            else rng.normal(0.0, 1.0, size)
            if "__z__" in name
            else rng.uniform(1.5, 2.5, size)
            for name in names
        ]
    )

    return PosteriorSamples(
        samples=samples,
        weights=rng.uniform(0.5, 1.5, size),
        parameter_names=names,
        log_likelihood=rng.normal(0.0, 1.0, size),
        log_prior=rng.normal(0.0, 1.0, size),
    )


def test_the_joint_physical_posterior_replaces_only_the_copula_coordinates():
    layout = build_multi_observation_parameter_layout(_wavelength_config())
    posterior = _samples(layout)

    joint = layout.joint_physical_posterior(posterior)
    physical = layout.physical_posterior(posterior)

    assert joint.parameter_names == [
        "flux_bulge__g",
        "flux_bulge__r",
        "re_bulge",
        "n_bulge",
        "q_bulge",
        "theta_bulge__g",
        "theta_bulge__r",
        "flux_disk__g",
        "flux_disk__r",
        "re_disk",
        "n_disk",
        "q_disk",
        "theta_disk",
        "x0",
        "y0",
        "background_level__g",
        "background_level__r",
    ]

    for name in joint.parameter_names:
        base, _, band = name.partition("__")
        column = joint.samples[:, joint.parameter_names.index(name)]

        if base in ("theta_bulge", "flux_disk"):
            expected = physical[band].samples[
                :, physical[band].parameter_names.index(base)
            ]
        else:
            expected = posterior.samples[:, posterior.parameter_names.index(name)]

        np.testing.assert_array_equal(column, expected)

    np.testing.assert_array_equal(joint.weights, posterior.weights)
    np.testing.assert_array_equal(joint.log_likelihood, posterior.log_likelihood)
    np.testing.assert_array_equal(joint.log_prior, posterior.log_prior)


def test_without_copula_parameters_the_posterior_is_returned_as_it_is(tmp_path):
    config = _config(tmp_path)
    config["fit"]["multi_observation"]["parameters"]["n"] = {
        "coupling": "shared",
        "prior": _uniform(0.5, 6.0),
    }
    layout = build_multi_observation_parameter_layout(config)
    posterior = _samples(layout)

    assert layout.joint_physical_posterior(posterior) is posterior

    with pytest.raises(ValueError, match="do not match the sampled parameters"):
        layout.joint_physical_posterior(
            PosteriorSamples(
                samples=posterior.samples[:, :2],
                weights=posterior.weights,
                parameter_names=posterior.parameter_names[:2],
            )
        )

    with pytest.raises(TypeError, match="PosteriorSamples instance"):
        layout.joint_physical_posterior(posterior.samples)


def test_the_joint_summary_holds_the_prior_boundary_diagnostics():
    """The summary of a joint fit carries the verdict, as that of one image."""
    from types import SimpleNamespace

    from baymorph.results.multi_observation import MultiObservationFitProducts

    verdict = {"status": "ok"}
    stand_in = SimpleNamespace(
        model_name="single_sersic",
        statistics={},
        logz=None,
        logz_error=None,
        best_parameters={},
        observations={},
        posterior=SimpleNamespace(
            diagnostics={"prior_boundary_diagnostics": verdict}
        ),
    )

    summary = MultiObservationFitProducts.summary(stand_in)

    assert summary["prior_boundary_diagnostics"] is verdict

    stand_in.posterior.diagnostics = {}
    assert MultiObservationFitProducts.summary(stand_in)[
        "prior_boundary_diagnostics"
    ] is None
