"""A finished campaign is read without running anything, after a code change."""

from __future__ import annotations

import shutil
from dataclasses import replace

import numpy as np
import pytest

from baymorph.pipeline.checkpoint_signing import canonical_json_sha256
from baymorph.results import InferenceResult
from baymorph.results.samples import PosteriorSamples
from baymorph.validation import (
    MultiObservationGroundTruth,
    MultiObservationNoiseCampaign,
    ObservationTruth,
    PreparationFreeMultiObservationSBCCampaign,
)
from baymorph.validation import multi_observation_campaign as module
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

COMPONENTS = ["case", "runtime", "sampler", "source", "truth"]

SAMPLER = {"name": "dynesty", "seed": 3, "run": {"dlogz": 0.5}}

OTHER_SOURCE = {"algorithm": "sha256", "file_count": 1, "digest": "0" * 64}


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


def _campaign(root, *, truth=None, sampler=None, n_cases=2, kind=None):
    return (kind or MultiObservationNoiseCampaign)(
        root=root,
        truth=_truth() if truth is None else truth,
        sampler=dict(SAMPLER if sampler is None else sampler),
        n_cases=n_cases,
    )


def _result(campaign, index: int = 0) -> InferenceResult:
    """Return a fitless result centred on the truth of one case."""
    parameters = campaign._truth_for_case(index).parameters
    center = np.asarray([parameters[name] for name in NAMES], dtype=float)
    posterior = PosteriorSamples(
        samples=np.vstack([center - 1.0e-6, center, center + 1.0e-6]),
        weights=np.ones(3),
        parameter_names=NAMES,
    )
    return InferenceResult(posterior=posterior, diagnostics={"calls": 7})


def _save_without_components(campaign, index: int = 0) -> None:
    """Save a result as the campaigns did before per-component digests."""
    path = campaign._save_result(index, _result(campaign, index))
    result = InferenceResult.load(path)
    record = dict(result.provenance[CASE_IDENTITY_KEY])
    del record["components"]
    result.provenance = {**result.provenance, CASE_IDENTITY_KEY: record}
    result.save(path)


def _tree(root):
    """Return the names, kinds, sizes and modification times under a root."""
    return sorted(
        (
            path.relative_to(root).as_posix(),
            path.is_dir(),
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for path in [root, *root.rglob("*")]
    )


def _refuse_work(monkeypatch, kind=MultiObservationNoiseCampaign):
    def fail(*args, **kwargs):
        raise AssertionError("A read-only consultation must not run anything.")

    monkeypatch.setattr(kind, "run_case", fail)
    monkeypatch.setattr(kind, "_prepare_observations", staticmethod(fail))


def _matching():
    return {
        "matches": True,
        "differing_components": [],
        "unverified_components": [],
    }


def test_a_saved_case_records_the_digest_of_each_component(tmp_path):
    campaign = _campaign(tmp_path / "a")
    path = campaign._save_result(0, _result(campaign))
    recorded = InferenceResult.load(path).provenance[CASE_IDENTITY_KEY]
    identity = campaign.case_identity(0)

    # The overall digest, which load_case and run compare, is unchanged.
    assert recorded["sha256"] == canonical_json_sha256(identity)
    assert sorted(recorded["components"]) == COMPONENTS
    assert recorded["components"]["case"] == canonical_json_sha256(
        {key: identity[key] for key in ("schema", "campaign", "case_id")}
    )

    # Each component covers its own part of the identity and nothing else.
    for other, changed in (
        ({"sampler": {"name": "pocomc", "seed": 3}}, "sampler"),
        ({"truth": _truth(flux_g=2000.0)}, "truth"),
    ):
        second = _campaign(tmp_path / changed, **other)
        second_path = second._save_result(0, _result(second))
        second_components = InferenceResult.load(second_path).provenance[
            CASE_IDENTITY_KEY
        ]["components"]
        assert [
            name
            for name in COMPONENTS
            if second_components[name] != recorded["components"][name]
        ] == [changed]


def test_reading_a_finished_campaign_changes_nothing_under_its_root(
    tmp_path, monkeypatch
):
    campaign = _campaign(tmp_path, n_cases=3)
    for index in (0, 1):
        campaign._save_result(index, _result(campaign, index))

    _refuse_work(monkeypatch)
    before = _tree(tmp_path)

    saved = campaign.read_results()

    assert _tree(tmp_path) == before
    assert [result.case_id for result in saved.results] == [
        "noise-000",
        "noise-001",
    ]
    assert saved.missing == ("noise-002",)
    assert saved.unreadable == {}
    assert saved.results[0].truth["flux__g"] == pytest.approx(900.0)
    assert saved.results[0].estimates["flux__g"] == pytest.approx(900.0)

    for result in saved.results:
        assert result.metadata["identity_check"] == _matching()
        assert result.metadata["campaign"] == "multi_observation_noise"


@pytest.mark.parametrize(
    "component, function, value",
    [
        ("source", "baymorph_source_signature", OTHER_SOURCE),
        ("runtime", "checkpoint_runtime_versions", {"python": "0.0.0"}),
    ],
)
def test_a_source_or_runtime_change_is_read_and_recorded(
    tmp_path, monkeypatch, component, function, value
):
    campaign = _campaign(tmp_path, n_cases=1)
    campaign._save_result(0, _result(campaign))
    _refuse_work(monkeypatch)
    monkeypatch.setattr(module, function, lambda: value)

    # The strict paths still refuse the result.
    with pytest.raises(CampaignCaseMismatchError, match="code version"):
        campaign.load_case(0)
    with pytest.raises(CampaignCaseMismatchError, match="code version"):
        campaign.run()

    before = _tree(tmp_path)
    saved = campaign.read_results()

    assert _tree(tmp_path) == before
    assert [result.case_id for result in saved.results] == ["noise-000"]
    assert saved.results[0].metadata["identity_check"] == {
        "matches": False,
        "differing_components": [component],
        "unverified_components": [],
    }


@pytest.mark.parametrize(
    "other, named",
    [
        ({"truth": _truth(flux_g=2000.0)}, "another truth than"),
        ({"sampler": {"name": "pocomc", "seed": 3}}, "another sampler than"),
    ],
)
def test_another_truth_or_sampler_is_refused_even_read_only(
    tmp_path, monkeypatch, other, named
):
    first = _campaign(tmp_path)
    first._save_result(0, _result(first))

    with pytest.raises(CampaignCaseMismatchError, match=named):
        _campaign(tmp_path, **other).read_results()

    # A source change beside it does not make the result acceptable.
    monkeypatch.setattr(module, "baymorph_source_signature", lambda: OTHER_SOURCE)

    with pytest.raises(CampaignCaseMismatchError, match="source"):
        _campaign(tmp_path, **other).read_results()


def test_another_case_or_campaign_in_clear_text_is_refused(tmp_path):
    campaign = _campaign(tmp_path)
    second = campaign._save_result(1, _result(campaign, 1))
    first = campaign._result_path(0)
    first.parent.mkdir(parents=True)
    shutil.copy(second, first)

    with pytest.raises(
        CampaignCaseMismatchError, match="case_id 'noise-001', not 'noise-000'"
    ):
        campaign.read_results()

    class OtherCampaign(MultiObservationNoiseCampaign):
        pass

    other = _campaign(tmp_path / "other", kind=OtherCampaign)
    other._save_result(0, _result(other))

    with pytest.raises(CampaignCaseMismatchError, match="records the campaign"):
        _campaign(tmp_path / "other").read_results()


def test_a_result_without_a_campaign_identity_is_refused(tmp_path):
    campaign = _campaign(tmp_path, n_cases=1)
    _result(campaign).save(campaign._result_path(0))

    with pytest.raises(CampaignCaseMismatchError, match="records no campaign"):
        campaign.read_results()


def test_a_result_saved_before_the_components_is_read_unverified(tmp_path, monkeypatch):
    campaign = _campaign(tmp_path, n_cases=1)
    _save_without_components(campaign)

    saved = campaign.read_results()
    assert saved.results[0].metadata["identity_check"] == _matching()

    # What differs cannot be told: a code change and another truth alike.
    unverified = {
        "matches": False,
        "differing_components": [],
        "unverified_components": ["truth", "sampler", "source", "runtime"],
    }

    monkeypatch.setattr(module, "baymorph_source_signature", lambda: OTHER_SOURCE)
    saved = campaign.read_results()
    assert saved.results[0].metadata["identity_check"] == unverified

    monkeypatch.undo()
    other = _campaign(tmp_path, truth=_truth(flux_g=2000.0), n_cases=1)
    saved = other.read_results()
    assert saved.results[0].metadata["identity_check"] == unverified


def test_a_result_saved_before_the_components_keeps_the_clear_text_check(
    tmp_path,
):
    campaign = _campaign(tmp_path)
    _save_without_components(campaign, 1)
    first = campaign._result_path(0)
    first.parent.mkdir(parents=True)
    shutil.copy(campaign._result_path(1), first)

    with pytest.raises(
        CampaignCaseMismatchError, match="case_id 'noise-001', not 'noise-000'"
    ):
        campaign.read_results()


def test_missing_and_unreadable_results_are_listed(tmp_path, monkeypatch):
    campaign = _campaign(tmp_path, n_cases=3)
    campaign._save_result(0, _result(campaign))
    path = campaign._save_result(1, _result(campaign, 1))
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])

    _refuse_work(monkeypatch)
    before = _tree(tmp_path)
    saved = campaign.read_results()

    assert _tree(tmp_path) == before
    assert [result.case_id for result in saved.results] == ["noise-000"]
    assert saved.missing == ("noise-002",)
    assert list(saved.unreadable) == ["noise-001"]
    assert "zip" in saved.unreadable["noise-001"].lower()
    assert not campaign._failure_path(1).exists()

    absent = _campaign(tmp_path / "absent")
    assert absent.read_results().missing == ("noise-000", "noise-001")
    assert not (tmp_path / "absent").exists()


def _sbc_reference_truth() -> MultiObservationGroundTruth:
    truth = _truth()
    observations = {
        name: replace(
            observation,
            metadata={**observation.metadata, "rotation_deg": rotation},
        )
        for (name, observation), rotation in zip(
            truth.observations.items(), (0.0, 32.0), strict=True
        )
    }
    return replace(truth, observations=observations)


def test_the_sbc_campaign_records_components_and_reads_its_results(
    tmp_path, monkeypatch
):
    campaign = _campaign(
        tmp_path,
        truth=_sbc_reference_truth(),
        sampler={"name": "pocomc", "seed": 5},
        kind=PreparationFreeMultiObservationSBCCampaign,
    )
    path = campaign._save_result(0, _result(campaign))
    recorded = InferenceResult.load(path).provenance[CASE_IDENTITY_KEY]
    assert sorted(recorded["components"]) == COMPONENTS

    _refuse_work(monkeypatch, PreparationFreeMultiObservationSBCCampaign)
    monkeypatch.setattr(module, "baymorph_source_signature", lambda: OTHER_SOURCE)

    with pytest.raises(CampaignCaseMismatchError, match="code version"):
        campaign.load_case(0)

    before = _tree(tmp_path)
    saved = campaign.read_results()

    assert _tree(tmp_path) == before
    assert saved.missing == ("sbc-001",)
    assert saved.unreadable == {}
    (result,) = saved.results
    assert result.case_id == "sbc-000"
    assert result.truth == campaign._truth_for_case(0).parameters
    assert result.metadata["campaign"] == "preparation_free_multi_observation_sbc"
    assert result.metadata["prior_predictive"] is True
    assert result.metadata["identity_check"]["differing_components"] == ["source"]
