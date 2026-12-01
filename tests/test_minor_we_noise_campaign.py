"""The repeated-noise campaign builds the noise-model products of its fits."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

import baymorph.pipeline.multi_observation_fit as joint_fit
from baymorph.results import InferenceResult
from baymorph.results.samples import PosteriorSamples
from baymorph.validation import (
    MultiObservationGroundTruth,
    MultiObservationNoiseCampaign,
    ObservationTruth,
)


def _truth() -> MultiObservationGroundTruth:
    # Images large enough for the sky correlation of the noise model.
    return MultiObservationGroundTruth(
        model_name="single_sersic",
        parameters={
            "flux__g": 900.0,
            "flux__r": 1200.0,
            "re_arcsec": 1.2,
            "n": 2.0,
            "q": 0.65,
            "position_angle": 0.35,
            "ra": 150.0,
            "dec": 30.0,
            "background_level__g": 0.0,
            "background_level__r": 0.0,
        },
        observations={
            "g": ObservationTruth(
                image_shape=(121, 121),
                pixel_scale=0.20,
                psf_metadata={"fwhm_pixels": 2.0},
                noise_metadata={"sigma": 8.0},
                metadata={
                    "rotation_deg": 0.0,
                    "crpix": (61.0, 61.0),
                    "raw_background": 100.0,
                },
            ),
            "r": ObservationTruth(
                image_shape=(95, 147),
                pixel_scale=0.35,
                psf_metadata={"fwhm_pixels": 2.8},
                noise_metadata={"sigma": 11.0},
                metadata={
                    "rotation_deg": 32.0,
                    "crpix": (74.0, 48.0),
                    "raw_background": 100.0,
                },
            ),
        },
        random_seed=42,
    )


SAMPLER = {"name": "dynesty", "seed": 3, "run": {"dlogz": 0.5}}


class _StubBackend:
    """Stand-in for the sampler: a narrow posterior about the truth."""

    def __init__(self, problem, truth):
        self.problem = problem
        self.truth = truth

    def fit(self, **kwargs):
        names = tuple(self.problem.parameter_names)
        center = np.asarray([self.truth.parameters[name] for name in names])
        posterior = PosteriorSamples(
            samples=np.vstack([center - 1.0e-6, center, center + 1.0e-6]),
            weights=np.ones(3),
            parameter_names=names,
        )
        return InferenceResult(posterior=posterior, diagnostics={"calls": 7})


def test_a_case_through_the_preparation_completes_with_its_noise_products(
    tmp_path, monkeypatch
):
    truth = _truth()
    monkeypatch.setattr(
        joint_fit,
        "make_sampler",
        lambda config, problem: _StubBackend(problem, truth),
    )
    campaign = MultiObservationNoiseCampaign(
        root=tmp_path, truth=truth, sampler=dict(SAMPLER), n_cases=1
    )

    results = campaign.run(continue_on_failure=False)

    assert [result.case_id for result in results] == ["noise-000"]
    assert campaign._result_path(0).is_file()
    assert not campaign._failure_path(0).exists()
    assert len(list(tmp_path.rglob("correlated_gaussian_noise.npz"))) == 2
    assert len(list(tmp_path.rglob("correlated_gaussian_vecchia/m24"))) == 2


def test_a_run_in_which_every_case_failed_raises(tmp_path, monkeypatch):
    def fail(self, index):
        self._write_failure(index=index, stage="inference", exc=OSError("no"))
        raise OSError("no")

    monkeypatch.setattr(MultiObservationNoiseCampaign, "run_case", fail)
    campaign = MultiObservationNoiseCampaign(
        root=tmp_path, truth=_truth(), sampler=dict(SAMPLER), n_cases=2
    )

    with pytest.raises(RuntimeError, match="2 of 2 cases failed") as raised:
        campaign.run(continue_on_failure=True)

    assert isinstance(raised.value.__cause__, OSError)
    for index in range(2):
        record = yaml.safe_load(campaign._failure_path(index).read_text())
        assert record["stage"] == "inference"


def test_a_run_with_one_completed_case_returns_it(tmp_path, monkeypatch):
    completed = object()

    def first_only(self, index):
        if index:
            raise OSError("no")
        return completed

    monkeypatch.setattr(MultiObservationNoiseCampaign, "run_case", first_only)
    campaign = MultiObservationNoiseCampaign(
        root=tmp_path, truth=_truth(), sampler=dict(SAMPLER), n_cases=2
    )

    assert campaign.run(continue_on_failure=True) == [completed]
