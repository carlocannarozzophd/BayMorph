"""A validation campaign reuses only results of its own cases."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from baymorph.results import InferenceResult
from baymorph.results.samples import PosteriorSamples
from baymorph.validation import (
    MultiObservationGroundTruth,
    MultiObservationNoiseCampaign,
    ObservationTruth,
)
from baymorph.validation.multi_observation_campaign import (
    CASE_IDENTITY_KEY,
    CampaignCaseMismatchError,
)

NAMES = (
    "flux__g",
    "flux__r",
    "re_arcsec",
    "n",
    "q",
    "position_angle",
    "ra",
    "dec",
    "background_level__g",
    "background_level__r",
)


def _truth(flux_g: float = 900.0) -> MultiObservationGroundTruth:
    return MultiObservationGroundTruth(
        model_name="single_sersic",
        parameters={
            "flux__g": flux_g,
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
                image_shape=(61, 61),
                pixel_scale=0.20,
                psf_metadata={"fwhm_pixels": 2.0},
                noise_metadata={"sigma": 8.0},
                metadata={"crpix": (31.0, 31.0)},
            ),
            "r": ObservationTruth(
                image_shape=(47, 73),
                pixel_scale=0.35,
                psf_metadata={"fwhm_pixels": 2.8},
                noise_metadata={"sigma": 11.0},
                metadata={"crpix": (38.0, 24.0)},
            ),
        },
        random_seed=42,
    )


def _noisier_truth() -> MultiObservationGroundTruth:
    truth = _truth()
    observations = dict(truth.observations)
    observations["g"] = replace(observations["g"], noise_metadata={"sigma": 24.0})
    return replace(truth, observations=observations)


SAMPLER = {"name": "dynesty", "seed": 3, "run": {"dlogz": 0.5}}


def _campaign(root, *, truth=None, sampler=None, n_cases=2):
    return MultiObservationNoiseCampaign(
        root=root,
        truth=_truth() if truth is None else truth,
        sampler=dict(SAMPLER if sampler is None else sampler),
        n_cases=n_cases,
    )


def _result(campaign) -> InferenceResult:
    center = np.asarray(
        [campaign.truth.parameters[name] for name in NAMES], dtype=float
    )
    posterior = PosteriorSamples(
        samples=np.vstack([center - 1.0e-6, center, center + 1.0e-6]),
        weights=np.ones(3),
        parameter_names=NAMES,
    )
    return InferenceResult(posterior=posterior, diagnostics={"calls": 7})


def _refuse_fits(monkeypatch):
    def fail(self, index):
        raise AssertionError("A reusable case must not be fitted again.")

    monkeypatch.setattr(MultiObservationNoiseCampaign, "run_case", fail)


def test_a_saved_case_records_its_identity_and_is_reused(tmp_path, monkeypatch):
    campaign = _campaign(tmp_path)
    path = campaign._save_result(0, _result(campaign))

    recorded = InferenceResult.load(path).provenance[CASE_IDENTITY_KEY]

    assert recorded["case_id"] == "noise-000"
    assert len(recorded["sha256"]) == 64

    _refuse_fits(monkeypatch)
    results = _campaign(tmp_path, n_cases=1).run()

    assert [result.case_id for result in results] == ["noise-000"]
    assert results[0].truth["flux__g"] == pytest.approx(900.0)


@pytest.mark.parametrize(
    "other",
    [
        {"truth": _truth(flux_g=2000.0)},
        {"sampler": {"name": "pocomc", "seed": 3}},
        {"truth": _noisier_truth()},
    ],
)
def test_a_case_of_another_campaign_is_refused(tmp_path, monkeypatch, other):
    first = _campaign(tmp_path)
    first._save_result(0, _result(first))

    _refuse_fits(monkeypatch)

    with pytest.raises(CampaignCaseMismatchError, match="another campaign"):
        _campaign(tmp_path, **other).run(continue_on_failure=True)


def test_a_result_without_a_campaign_identity_is_refused(tmp_path, monkeypatch):
    campaign = _campaign(tmp_path)
    _result(campaign).save(campaign._result_path(0))

    _refuse_fits(monkeypatch)

    with pytest.raises(CampaignCaseMismatchError, match="records no campaign"):
        campaign.run()

    with pytest.raises(CampaignCaseMismatchError, match="records no campaign"):
        campaign.load_case(0)


def test_an_unreadable_result_is_a_failed_case(tmp_path, monkeypatch):
    campaign = _campaign(tmp_path, n_cases=1)
    path = campaign._save_result(0, _result(campaign))
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])

    _refuse_fits(monkeypatch)

    with pytest.raises(RuntimeError, match="1 of 1 cases failed"):
        campaign.run(continue_on_failure=True)
    assert "stage: resume" in campaign._failure_path(0).read_text()

    with pytest.raises(Exception, match="zip"):
        campaign.run(continue_on_failure=False)


def test_an_interrupted_save_leaves_the_earlier_archive(tmp_path, monkeypatch):
    campaign = _campaign(tmp_path)
    path = campaign._save_result(0, _result(campaign))
    before = path.read_bytes()

    def interrupted(stream, **arrays):
        stream.write(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(np, "savez_compressed", interrupted)

    with pytest.raises(KeyboardInterrupt):
        _result(campaign).save(path)

    assert path.read_bytes() == before
    assert sorted(item.name for item in path.parent.iterdir()) == [path.name]


def test_a_case_whose_identity_cannot_be_recorded_stops_before_its_fit(tmp_path):
    campaign = _campaign(tmp_path, sampler={"name": "dynesty", "dlogz": float("nan")})

    with pytest.raises(ValueError, match="finite"):
        campaign.run_case(0)

    assert not campaign._case_dir(0).exists()


def test_failures_of_the_workspace_and_of_the_save_are_recorded(
    tmp_path, monkeypatch
):
    from baymorph.validation import multi_observation_campaign as module

    campaign = _campaign(tmp_path)

    def broken_workspace(self, case_id, truth, *, sampler):
        raise OSError("disk full")

    monkeypatch.setattr(
        module.MultiObservationValidationWorkspace, "write_case", broken_workspace
    )

    with pytest.raises(OSError, match="disk full"):
        campaign.run_case(0)

    assert "stage: workspace" in campaign._failure_path(0).read_text()

    monkeypatch.setattr(
        module.MultiObservationValidationWorkspace,
        "write_case",
        lambda self, case_id, truth, *, sampler: tmp_path / "joint.yaml",
    )
    monkeypatch.setattr(
        MultiObservationNoiseCampaign,
        "_prepare_observations",
        staticmethod(lambda path: None),
    )
    monkeypatch.setattr(
        module,
        "run_multi_observation_inference_from_config",
        lambda path: _result(campaign),
    )

    def broken_save(self, index, inference_result, identity=None):
        raise OSError("read-only")

    monkeypatch.setattr(MultiObservationNoiseCampaign, "_save_result", broken_save)

    with pytest.raises(OSError, match="read-only"):
        campaign.run_case(1)

    assert "stage: result_persistence" in campaign._failure_path(1).read_text()
