"""The advisor proposes core_sersic priors that keep the core scale in its domain.

The break radius takes 0.1 to 120 arcsec through the pixel scale; when that
range lets the core scale fall below ``MINIMUM_CORE_SCALE``, the upper bound
of ``rb`` is lowered to the largest value that keeps it, and the proposal
says so.
"""

from __future__ import annotations

import pytest

from baymorph.models.validated_domains import MINIMUM_CORE_SCALE, minimum_core_scale
from baymorph.pipeline.config import validate_fit_priors
from baymorph.pipeline.prior_proposals import (
    PriorProposal,
    core_scale_upper_bound,
    propose_model_priors,
)


def _proposals(pixel_scale, **decided):
    return propose_model_priors(
        "core_sersic",
        zeropoint=30.0,
        pixel_scale=pixel_scale,
        psf_fwhm_pixels=2.5,
        decided=decided,
    )


def _box(proposals) -> dict[str, tuple[float, float]]:
    return {
        name: (proposals[name].prior["lower"], proposals[name].prior["upper"])
        for name in ("re", "n", "rb", "alpha")
    }


def _validate(proposals) -> None:
    priors = {name: proposal.prior for name, proposal in proposals.items()}

    validate_fit_priors(
        {"fit": {"models": ["core_sersic"], "priors": {"core_sersic": priors}}}
    )


def test_a_proposal_at_0_2_arcsec_per_pixel_keeps_the_core_scale():
    """Unclipped, rb up to 600 px gave 9.3e-3 px at re 1, n 1.5, alpha 0.5."""
    proposals = _proposals(0.2)
    rb = proposals["rb"]
    box = _box(proposals)

    assert box["re"] == pytest.approx((1.0, 600.0))
    assert rb.prior["type"] == "log_uniform"
    assert rb.prior["lower"] == pytest.approx(0.5)
    assert rb.prior["upper"] == pytest.approx(59.7515, rel=1e-5)
    assert rb.source == "header"
    assert "upper bound lowered from 600 to 59.75 px" in rb.detail
    assert "core scale at least 0.02 px" in rb.detail

    _validate(proposals)

    above = {**box, "rb": (box["rb"][0], box["rb"][1] * (1.0 + 1.0e-9))}

    assert minimum_core_scale(box)[0] >= MINIMUM_CORE_SCALE
    assert minimum_core_scale(above)[0] < MINIMUM_CORE_SCALE


@pytest.mark.parametrize("pixel_scale", [None, 0.03, 2.1, 3.0])
def test_a_proposal_that_keeps_the_core_scale_is_unchanged(pixel_scale):
    proposals = _proposals(pixel_scale)

    assert "lowered" not in proposals["rb"].detail

    _validate(proposals)


@pytest.mark.parametrize(
    ("pixel_scale", "former", "upper"),
    [(0.05, 2400.0, 969.171), (0.3, 400.0, 59.7515), (1.0, 120.0, 59.7515)],
)
def test_the_break_radius_is_clipped_from_about_0_04_to_2_arcsec_per_pixel(
    pixel_scale, former, upper
):
    """With the core scale at least 0.02 px the clip reaches most pixel scales."""
    proposals = _proposals(pixel_scale)
    rb = proposals["rb"]
    box = _box(proposals)

    assert rb.prior["upper"] == pytest.approx(upper, rel=1e-5)
    assert f"upper bound lowered from {former:g} to" in rb.detail

    _validate(proposals)

    above = {**box, "rb": (box["rb"][0], box["rb"][1] * (1.0 + 1.0e-9))}

    assert minimum_core_scale(box)[0] >= MINIMUM_CORE_SCALE
    assert minimum_core_scale(above)[0] < MINIMUM_CORE_SCALE


def test_a_declared_break_radius_is_kept():
    declared = PriorProposal(
        parameter="rb",
        kind="length",
        prior={"type": "uniform", "lower": 0.5, "upper": 600.0},
        source="user",
        detail="declared by the user",
    )
    proposals = _proposals(0.2, rb=declared)

    assert proposals["rb"] == declared

    with pytest.raises(ValueError, match="core scale of"):
        _validate(proposals)


def test_no_range_left_is_a_clear_error():
    box = {
        "re": (1.0, 600.0),
        "n": (0.5, 6.0),
        "rb": (20.0, 600.0),
        "alpha": (0.5, 2.0),
    }

    with pytest.raises(ValueError, match="The proposed range of 'rb' is empty"):
        core_scale_upper_bound(box)

    assert core_scale_upper_bound({**box, "n": (1.5, 6.0)}) == pytest.approx(
        59.7515, rel=1e-5
    )
