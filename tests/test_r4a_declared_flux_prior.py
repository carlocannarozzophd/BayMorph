"""The flux review of the advisor reports a declared prior and blocks a proposed one.

The flux measured on the target is compared with the total-flux prior. A
prior the advisor proposed blocks the write when that flux lies outside it or
within the first or last 5 percent of its prior probability. A prior the user
declared is the user's assumption: the same comparison becomes a warning that
says where the measured flux falls, and the prior is written as declared.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from astropy.io import fits

from baymorph import ObservationAdvisor
from baymorph.pipeline.advisor import (
    _declared_flux_prior_warning,
    _flux_prior_requires_review,
    _prior_volume_position,
)

SKY_SCALE = 2.0
DECLARED = "flux prior declared"


@pytest.fixture(autouse=True)
def fixed_input_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the preparation and PSF stages with known fixed inputs."""

    def fake_stages(self, resolved):
        target = resolved["data"]["target_position"]
        products = SimpleNamespace(
            noise=np.full((60, 60), SKY_SCALE),
            prepared_data=np.zeros((60, 60)),
            background=10.0,
            cutout_bounds={"xmin": 0, "ymin": 0},
            geometry=None,
            target_x=float(target["x"]),
            target_y=float(target["y"]),
            target_segment=np.ones((60, 60), dtype=bool),
        )

        return products, None

    monkeypatch.setattr(ObservationAdvisor, "_run_fixed_input_stages", fake_stages)


def _advisor(directory: Path) -> ObservationAdvisor:
    """Return an advisor on a finite target over a flat sky."""
    y, x = np.indices((81, 81), dtype=float)
    image = 10.0 + 100.0 * np.exp(
        -0.5 * (((x - 20.0) / 4.0) ** 2 + ((y - 20.0) / 3.0) ** 2)
    )
    path = directory / "observed.fits"
    fits.writeto(path, image)

    return ObservationAdvisor(path, target_position=(20.0, 20.0))


def _near_the_lower_edge(measured: float) -> dict[str, float | str]:
    """Return a log-uniform prior of 5 dex with 2 percent of it below a flux."""
    lower = measured / 10.0**0.1

    return {"type": "log_uniform", "lower": lower, "upper": lower * 1.0e5}


def _propose(advisor: ObservationAdvisor, directory: Path, **options):
    """Propose a configuration on the faked stages, without writing it."""
    return advisor.propose_config(
        output_path=directory / "configs" / "observed.yaml",
        outputs_root=directory / "runs",
        psf_type="gaussian",
        gaussian_fwhm_pixels=2.0,
        likelihood={"type": "gaussian", "include_normalization": True},
        **options,
    )


@pytest.mark.parametrize("route", ["flux_prior", "model_priors"])
def test_a_declared_flux_prior_near_an_edge_warns_and_is_written(
    tmp_path: Path, route: str
) -> None:
    """The write goes through, and the warning gives the position."""
    advisor = _advisor(tmp_path)
    measured = advisor.inspect().target_flux_scale
    prior = _near_the_lower_edge(measured)

    assert _prior_volume_position(prior, measured) == pytest.approx(0.02)

    declaration = (
        {"flux_prior": prior}
        if route == "flux_prior"
        else {"model_priors": {"flux": prior}}
    )
    proposal = _propose(
        advisor, tmp_path, model_name="single_sersic", **declaration
    )

    assert proposal.requires_flux_review is False
    assert proposal.declared_flux_prior_reported is True

    reported = [warning for warning in proposal.warnings if DECLARED in warning]

    assert len(reported) == 1
    assert "near the lower edge of the flux prior declared," in reported[0]
    assert "puts 2 percent of its probability below it" in reported[0]
    assert "kept as declared" in reported[0]
    assert reported[0] in proposal.provenance["warnings"]

    summary = proposal.summary()

    assert "Flux coverage review: reported for a declared prior" in summary
    assert "Writing is blocked" not in summary

    written = yaml.safe_load(proposal.write(accept=True).read_text(encoding="utf-8"))

    assert written["fit"]["priors"]["single_sersic"]["flux"] == prior
    assert proposal.report_path.is_file()


def test_a_proposed_flux_prior_near_an_edge_still_blocks(tmp_path: Path) -> None:
    """A prior of a calibration is the advisor's proposal: it blocks."""
    advisor = _advisor(tmp_path)
    measured = advisor.inspect().target_flux_scale
    calibration = SimpleNamespace(candidate_prior=_near_the_lower_edge(measured))

    proposal = _propose(
        advisor, tmp_path, model_name="single_sersic", flux_calibration=calibration
    )

    assert proposal.requires_flux_review is True
    assert proposal.declared_flux_prior_reported is False
    assert not any(DECLARED in warning for warning in proposal.warnings)
    assert "Flux coverage review: REQUIRED" in proposal.summary()
    assert "Writing is blocked" in proposal.summary()

    with pytest.raises(ValueError, match="flux prior requires review"):
        proposal.write(accept=True)

    assert not proposal.output_path.exists()


def test_with_several_models_the_warning_names_the_model(tmp_path: Path) -> None:
    """The declared prior of one model is named; the other model is clear."""
    advisor = _advisor(tmp_path)
    measured = advisor.inspect().target_flux_scale

    proposal = _propose(
        advisor,
        tmp_path,
        models=["single_sersic", "double_sersic"],
        model_priors={"single_sersic": {"flux": _near_the_lower_edge(measured)}},
    )

    reported = [warning for warning in proposal.warnings if DECLARED in warning]

    assert proposal.requires_flux_review is False
    assert len(reported) == 1
    assert "the flux prior declared for 'single_sersic'," in reported[0]
    assert proposal.write(accept=True).is_file()


@pytest.mark.parametrize(
    ("prior", "where"),
    [
        (
            {"type": "uniform", "lower": 200.0, "upper": 1000.0},
            "lies below the lower bound of the flux prior declared, "
            "uniform(200, 1000).",
        ),
        (
            {"type": "uniform", "lower": 10.0, "upper": 50.0},
            "lies above the upper bound of the flux prior declared, "
            "uniform(10, 50).",
        ),
        (
            {"type": "uniform", "lower": 0.0, "upper": 103.0},
            "near the upper edge of the flux prior declared, uniform(0, 103): "
            "the prior puts 2.91 percent of its probability above it.",
        ),
    ],
)
def test_the_warning_says_where_the_measured_flux_falls(
    prior: dict[str, float | str], where: str
) -> None:
    """Outside the support the side is named; inside, the prior probability."""
    measured = 100.0

    assert _flux_prior_requires_review(prior, measured)

    text = _declared_flux_prior_warning(
        prior, "100 image units", _prior_volume_position(prior, measured)
    )

    assert text.startswith("The observed target flux diagnostic, 100 image units,")
    assert where in text
