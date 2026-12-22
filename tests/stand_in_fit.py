"""A fit of a configuration on stand-ins of its image, PSF, noise and sampler.

:func:`install` replaces, in :mod:`baymorph.pipeline.real_fit`, the loaders of
the products of the preparation and of the PSF, the fixed inputs of the
likelihood and the sampler. Everything between them, and all that the fit
writes, checks and reads back, is the code of the package. The sampler draws
its posterior from the prior, so a fit takes a moment, and gives each model
the evidence of :data:`LOGZ`. :func:`mark_saved_fit` completes a fit that a
test saved by hand.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from baymorph.core.effective_gain import EffectiveGain
from baymorph.likelihood.vecchia_gaussian import build_vecchia_factorization
from baymorph.pipeline import real_fit
from baymorph.pipeline.likelihood_state import RealFitLikelihoodState
from baymorph.pipeline.outputs import pipeline_paths
from baymorph.results import EvidenceEstimate, InferenceResult, PosteriorSamples
from baymorph.simulation.psf import GaussianPSF

SHAPE = (21, 21)
"""Shape of the prepared image."""

LOGZ = {"single_sersic": -110.0, "double_sersic": -106.5, "bulge_disk": -107.5}
"""The log-evidence that the sampler gives to each model."""

LOGZ_ERROR = {"single_sersic": 0.3, "double_sersic": 0.4, "bulge_disk": 0.4}
"""The error that the sampler gives to each log-evidence."""

FLUXES = {
    "single_sersic": ("flux",),
    "double_sersic": ("flux_bulge", "flux_disk"),
    "bulge_disk": ("flux_bulge", "flux_disk"),
}
"""The parameters of each model that have no default prior."""


def configuration(root, *models: str, **fit) -> dict:
    """Return the configuration of a fit of ``models``, with changes to ``fit``."""
    flux = {"type": "log_uniform", "lower": 10.0, "upper": 1.0e5}

    return {
        "object": {"name": "galaxy"},
        "data": {
            "image_path": "data/galaxy.fits",
            "target_position": {"x": 110.0, "y": 210.0},
        },
        "outputs": {"root": str(root)},
        "fit": {
            "models": list(models),
            "likelihood": {"effective_gain": {"source": "absent"}},
            "sampler": {
                "name": "nautilus",
                "seed": 3,
                "execution": {"processes": 1, "progress": False},
            },
            "priors": {
                model: {name: dict(flux) for name in FLUXES[model]} for model in models
            },
            **fit,
        },
    }


def mark_saved_fit(config: dict, model_name: str, products) -> None:
    """Write beside saved products what a completed fit writes with them."""
    model_config = real_fit._single_model_fit_config(config, model_name)
    path = pipeline_paths(config)["fits"][model_name]["complete"]
    real_fit._start_model_fit_output(
        model_config, model_name=model_name, completion_path=path
    )
    real_fit._write_fit_completion_marker(
        path, model_name=model_name, config=model_config, products=products
    )


class _PriorDraws:
    """A sampler whose posterior is drawn from the prior."""

    def __init__(self, config, problem, sampled: list[str]):
        self.fast = config.get("name") == "fast"
        self.problem = problem
        self.sampled = sampled

    def fit(self, progress_label=None):
        self.sampled.append(progress_label)
        names = list(self.problem.parameter_names)
        cube = np.random.default_rng(11).uniform(0.3, 0.7, size=(40, len(names)))
        posterior = PosteriorSamples(
            samples=np.array([self.problem.prior_transform(row) for row in cube]),
            weights=np.ones(len(cube)),
            parameter_names=names,
            log_likelihood=-np.sum((cube - 0.5) ** 2, axis=1),
        )

        if self.fast:
            diagnostics = {"backend": "fast", "reliable": True, "flags": []}

            return InferenceResult(posterior=posterior, diagnostics=diagnostics)

        return InferenceResult(
            posterior=posterior,
            evidence=EvidenceEstimate(
                logz=LOGZ[progress_label],
                uncertainty=LOGZ_ERROR[progress_label],
                method="nautilus",
                uncertainty_kind="bootstrap",
            ),
        )


def sampler(sampled: list[str]):
    """Return a stand-in of ``make_sampler`` that lists in ``sampled`` its fits."""
    return lambda config, *, problem: _PriorDraws(config, problem, sampled)


def install(monkeypatch) -> SimpleNamespace:
    """Install the stand-ins and return what the fits read, to change between runs.

    ``data``, ``mask``, ``noise``, ``kernel``, the correlation of the noise,
    ``gain`` and ``psf`` are what the next fit reads; ``sampled`` lists the
    models that were sampled, in order.
    """
    rows, columns = np.indices(SHAPE)
    distance = (rows - 10) ** 2 + (columns - 10) ** 2
    lags = np.abs(np.arange(-8, 9))
    lag = lags[:, None] + lags[None, :]
    inputs = SimpleNamespace(
        data=np.random.default_rng(2).normal(0.0, 1.5, SHAPE) + 40.0 / (1.0 + distance),
        mask=np.zeros(SHAPE, dtype=bool),
        noise=np.full(SHAPE, 1.5),
        kernel=np.where(lag <= 3, 0.25**lag, 0.0),
        gain=None,
        psf=GaussianPSF(fwhm=2.5),
        sampled=[],
    )

    def image_products(config):
        return SimpleNamespace(
            prepared_data=inputs.data,
            noise=inputs.noise,
            fitting_mask=inputs.mask,
            cutout_bounds={"xmin": 100, "xmax": 121, "ymin": 200, "ymax": 221},
            geometry=None,
            target_x=10.0,
            target_y=10.0,
            target_segment=distance <= 25,
            background=0.0,
        )

    def likelihood_state(config, products):
        return RealFitLikelihoodState(
            likelihood_type="correlated_gaussian",
            noise=inputs.noise,
            correlation_kernel=inputs.kernel,
            vecchia_factorization=build_vecchia_factorization(
                inputs.mask, inputs.kernel, max_neighbors=24
            ),
            metadata={"type": "correlated_gaussian", "normalization_complete": True},
            effective_gain=EffectiveGain(
                source="absent" if inputs.gain is None else "declared",
                value=inputs.gain,
                sky_level=None,
                sky_scale=1.5,
            ),
        )

    stand_ins = {
        "load_image_preparation_products": image_products,
        "_load_psf_from_config": lambda config: inputs.psf,
        "open_configured_observation": lambda data: None,
        "prepare_real_fit_likelihood_state": likelihood_state,
        "make_sampler": sampler(inputs.sampled),
    }

    for name, stand_in in stand_ins.items():
        monkeypatch.setattr(real_fit, name, stand_in)

    return inputs
