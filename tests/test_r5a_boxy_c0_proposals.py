"""The advisor proposes a boxy_sersic c0 that keeps its validated domain.

The lowest ``c0`` for which the rendering of ``boxy_sersic`` is validated
depends on the lowest axis ratio of the prior of ``q``. When a declared prior
of ``q`` reaches below 0.4, the reference prior of ``c0``, from -0.5, would be
refused by configuration validation; the lower bound of the proposed ``c0`` is
raised instead, and the proposal says so. A declared ``c0`` is never changed.
"""

from __future__ import annotations

import pytest

from baymorph.models.validated_domains import boxy_minimum_c0
from baymorph.pipeline.config import resolve_config, validate_fit_priors
from baymorph.pipeline.prior_proposals import PriorProposal, propose_model_priors


def _declared(name: str, prior: dict) -> PriorProposal:
    """Return a prior declared by the user for ``q`` or ``c0``."""
    return PriorProposal(
        parameter=name,
        kind="dimensionless",
        prior=prior,
        source="user",
        detail="declared by the user",
    )


def _uniform(lower: float, upper: float) -> dict:
    return {"type": "uniform", "lower": lower, "upper": upper}


def _proposals(**decided):
    return propose_model_priors(
        "boxy_sersic",
        zeropoint=30.0,
        pixel_scale=0.2,
        psf_fwhm_pixels=2.5,
        decided=decided,
    )


def _resolve_and_validate(proposals) -> dict:
    """Resolve and validate a configuration that holds the proposed priors."""
    config = {
        "object": {"name": "target"},
        "data": {"image_path": "image.fits"},
        "outputs": {"root": "runs"},
        "fit": {
            "models": ["boxy_sersic"],
            "priors": {
                "boxy_sersic": {
                    name: dict(proposal.prior) for name, proposal in proposals.items()
                }
            },
        },
    }
    resolved = resolve_config(config)
    validate_fit_priors(resolved)

    return resolved


def test_a_declared_q_from_0_25_raises_the_proposed_c0_to_zero():
    """boxy_minimum_c0(0.25) is 0: the reference c0 from -0.5 is raised."""
    assert boxy_minimum_c0(0.25) == 0.0

    proposals = _proposals(q=_declared("q", _uniform(0.25, 1.0)))
    c0 = proposals["c0"]

    assert c0.prior == {"type": "uniform", "lower": 0.0, "upper": 1.0}
    assert c0.source == "reference"
    assert "lower bound raised from -0.5 to 0," in c0.detail
    assert "with the prior of q down to 0.25" in c0.detail

    resolved = _resolve_and_validate(proposals)

    assert resolved["fit"]["priors"]["boxy_sersic"]["c0"] == c0.prior


@pytest.mark.parametrize(
    ("q_lower", "c0_lower"), [(0.3, -0.35), (0.35, -0.35), (0.39, -0.35)]
)
def test_the_raise_follows_the_rows_of_the_table(q_lower, c0_lower):
    proposals = _proposals(q=_declared("q", _uniform(q_lower, 1.0)))

    assert proposals["c0"].prior["lower"] == c0_lower
    assert f"lower bound raised from -0.5 to {c0_lower:g}," in proposals["c0"].detail

    _resolve_and_validate(proposals)


@pytest.mark.parametrize("q_lower", [None, 0.4, 0.7])
def test_a_prior_of_q_from_0_4_or_more_keeps_the_reference_c0(q_lower):
    """A declared q from 0.7 allows c0 from -0.8; the reference from -0.5 stays."""
    decided = {} if q_lower is None else {"q": _declared("q", _uniform(q_lower, 1.0))}
    proposals = _proposals(**decided)
    c0 = proposals["c0"]

    assert c0.prior == {"type": "uniform", "lower": -0.5, "upper": 1.0}
    assert c0.detail == "reference prior of BayMorph"

    _resolve_and_validate(proposals)


def test_a_declared_c0_is_kept():
    declared = _declared("c0", _uniform(-0.5, 1.0))
    proposals = _proposals(q=_declared("q", _uniform(0.25, 1.0)), c0=declared)

    assert proposals["c0"] == declared

    with pytest.raises(ValueError, match="validated only for c0 of at least 0"):
        _resolve_and_validate(proposals)


def test_a_prior_of_q_without_finite_support_leaves_c0_unchanged():
    """The bound cannot be read; validation refuses the prior of q itself."""
    normal = {"type": "normal", "mean": 0.6, "sigma": 0.1}
    proposals = _proposals(q=_declared("q", normal))

    assert proposals["c0"].prior == {"type": "uniform", "lower": -0.5, "upper": 1.0}
    assert "raised" not in proposals["c0"].detail


def test_no_range_left_is_a_clear_error():
    """No reference prior reaches this case; the helper refuses it."""
    from baymorph.pipeline.prior_proposals import _within_boxy_c0_domain

    proposals = {
        "q": _declared("q", _uniform(0.25, 1.0)),
        "c0": PriorProposal(
            parameter="c0",
            kind="dimensionless",
            prior=_uniform(-0.5, 0.0),
            source="reference",
            detail="reference prior of BayMorph",
        ),
    }

    with pytest.raises(ValueError, match="The proposed range of 'c0' is empty"):
        _within_boxy_c0_domain(proposals)


def test_the_guidance_of_c0_says_that_its_lower_bound_may_be_raised():
    """The rule the advisor prints for c0 states the raise of its lower bound."""
    from baymorph.pipeline.advisor import _guidance_rule

    family, rationale = _guidance_rule("c0", "dimensionless", one_component=True)

    assert family == "bounded"
    assert "raises its lower bound" in rationale
    assert "prior of q" in rationale

    _, other = _guidance_rule("n", "dimensionless", one_component=True)
    assert "raises its lower bound" not in other
