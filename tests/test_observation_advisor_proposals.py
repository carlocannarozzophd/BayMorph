"""Tests for the configuration proposals of the observation advisor (AD-049)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from astropy.io import fits

from baymorph import ObservationAdvisor
from baymorph.models.labels import PARAMETER_KINDS
from baymorph.pipeline.advisor import FixedInputs
from baymorph.pipeline.config import resolve_config, validate_fit_priors
from baymorph.pipeline.opening import read_observation_metadata
from baymorph.pipeline.preparation_steps import TargetGeometry
from baymorph.pipeline.prior_proposals import (
    noise_equivalent_area,
    point_source_flux_prior,
)
from baymorph.pipeline.psf_candidate_screen import (
    PSF_CANDIDATE_SCREEN_SCHEMA,
    PSF_CANDIDATE_SCREEN_SCHEMA_VERSION,
    SIZE_SEQUENCE_V1,
    SIZE_SEQUENCE_V1_SHA256,
)
from baymorph.pipeline.psf_candidates import save_psf_candidate_screen
from baymorph.pipeline.psf_construction import estimate_psf_core_fwhm
from baymorph.simulation.psf import GaussianPSF

SKY_SCALE = 2.5
SKY_LEVEL = 320.0
CUTOUT_SHAPE = (60, 80)


def _write_coadd(directory: Path, *, saturation_unit_known: bool = False) -> Path:
    """Write a small sky-subtracted coadd with a VST-Tube and SWarp header."""
    y, x = np.indices((81, 81), dtype=float)
    image = 100.0 * np.exp(-0.5 * (((x - 40.0) / 4.0) ** 2 + ((y - 40.0) / 3.0) ** 2))
    image += np.random.default_rng(0).normal(0.0, SKY_SCALE, image.shape)

    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRPIX1"] = 41.0
    header["CRPIX2"] = 41.0
    header["CRVAL1"] = 150.0
    header["CRVAL2"] = 2.0
    header["CDELT1"] = -0.21 / 3600.0
    header["CDELT2"] = 0.21 / 3600.0
    header["BUNIT"] = "ADU/s"
    header["EXPTIME"] = 1.0
    header["SOFTNAME"] = "SWarp"
    header["GAIN"] = (34.9, "Maximum equivalent gain (e-/ADU)")
    header["RESAMPT1"] = "LANCZOS3"
    header["SATURATE"] = (26000.0, "Saturation Level (ADU)")

    if not saturation_unit_known:
        header["PROCSOFT"] = "VST-tube vers. 1.8.5"
        header["PHOTZP"] = (30.0, "mag = -2.5 log10(ADU) + PHOTZP")
        header["PHOTSYS"] = "AB"
        header["BKGMED"] = (SKY_LEVEL, "BACKMEAN median")

    path = directory / "coadd.fits"
    fits.writeto(path, image, header)

    return path


def _prepared_products(resolved: dict, *, offset: float = 0.0) -> SimpleNamespace:
    """Return prepared products whose target is centred on the target position.

    ``offset`` moves the measured centre of the target along x, in pixels.
    """
    target = resolved["data"]["target_position"]

    if isinstance(target, dict):
        seed_x, seed_y = float(target["x"]), float(target["y"])
    else:
        metadata = read_observation_metadata(resolved["data"]["image_path"])
        seed_x, seed_y = float(metadata.center_x), float(metadata.center_y)

    rows, columns = CUTOUT_SHAPE
    xmin = int(round(seed_x)) - columns // 2
    ymin = int(round(seed_y)) - rows // 2

    return SimpleNamespace(
        noise=np.full(CUTOUT_SHAPE, SKY_SCALE),
        prepared_data=np.zeros(CUTOUT_SHAPE),
        background=-0.4,
        cutout_bounds={
            "xmin": xmin,
            "xmax": xmin + columns,
            "ymin": ymin,
            "ymax": ymin + rows,
        },
        geometry=TargetGeometry(
            x0=seed_x - xmin + offset, y0=seed_y - ymin, q=1.0, theta=0.0
        ),
        target_x=int(round(seed_x - xmin + offset)),
        target_y=int(round(seed_y - ymin)),
        target_segment=np.ones(CUTOUT_SHAPE, dtype=bool),
    )


SCREEN_COUNTS = {
    "larger_than_stellar_sequence": 251,
    "member": 41,
    "peak_snr_below_threshold": 64,
    "profile_unlike_stellar_sequence": 3,
    "sharper_than_point_source": 12,
    "size_not_measurable": 41,
}


def _write_screen_record(resolved: dict) -> None:
    """Write the record of a stellar sequence, as the screen of the stars does.

    The faked stages select no stars, so the record they would leave beside
    the candidates is written for them, unless the stars are selected by
    shape only.
    """
    selection = resolved["psf"]["empirical"]["candidate_selection"]

    if selection["point_source_screen"] == "none":
        return

    record = {
        "schema": PSF_CANDIDATE_SCREEN_SCHEMA,
        "schema_version": PSF_CANDIDATE_SCREEN_SCHEMA_VERSION,
        "rule": "size_sequence_v1",
        "constants": dict(SIZE_SEQUENCE_V1),
        "constants_sha256": SIZE_SEQUENCE_V1_SHA256,
        "outcome": "found",
        "finding": "",
        "min_peak_snr": 30.0,
        "target_n_candidates": 30,
        "n_pool": sum(SCREEN_COUNTS.values()),
        "n_search": 89,
        "n_members": 41,
        "n_kept": 30,
        "modes": [],
        "sequence": {
            "size_pix": 1.21,
            "n_core": 38,
            "p_tail": 1.0e-12,
            "tau_hat": 0.006,
        },
        "counts": dict(SCREEN_COUNTS),
        "candidates": [],
    }
    save_psf_candidate_screen(
        {**resolved, "outputs": {**resolved["outputs"], "overwrite": True}}, record
    )


def _psf_kernel(sigma: float = 1.2, size: int = 25) -> np.ndarray:
    """Return a normalized Gaussian kernel."""
    y, x = np.indices((size, size), dtype=float)
    centre = (size - 1) / 2
    kernel = np.exp(-0.5 * ((x - centre) ** 2 + (y - centre) ** 2) / sigma**2)

    return kernel / kernel.sum()


@pytest.fixture
def stages(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Replace the preparation and PSF stages with known fixed inputs."""
    calls: list[dict] = []

    def fake_stages(self, resolved):
        calls.append(dict(resolved))
        products = _prepared_products(resolved)
        psf = None

        if resolved["psf"]["type"] == "empirical":
            psf = _psf_kernel()
            _write_screen_record(resolved)

        return products, psf

    monkeypatch.setattr(
        ObservationAdvisor,
        "_run_fixed_input_stages",
        fake_stages,
    )

    return calls


def test_proposal_takes_its_priors_from_header_physics_and_fixed_inputs(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """With no declared prior, every rule of AD-049 must apply."""
    fits_path = _write_coadd(tmp_path)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))

    proposal = advisor.propose_config(
        output_path=tmp_path / "configs" / "coadd.yaml",
        outputs_root=tmp_path / "runs",
        psf_type="gaussian",
        gaussian_fwhm_pixels=2.74,
        background_model="plane",
    )

    assert len(stages) == 1

    priors = proposal.config["fit"]["priors"]["single_sersic"]

    assert priors["flux"]["type"] == "log_uniform"
    assert priors["flux"]["lower"] == pytest.approx(1.0)
    assert priors["flux"]["upper"] == pytest.approx(10.0**8.8)
    assert priors["re"]["type"] == "log_uniform"
    assert priors["re"]["lower"] == pytest.approx(1.0)
    assert priors["re"]["upper"] == pytest.approx(120.0 / 0.21)
    assert priors["x0"]["upper"] == pytest.approx(3.0 * 2.74)
    assert priors["n"] == {"type": "uniform", "lower": 0.5, "upper": 6.0}

    background = proposal.config["fit"]["background"]

    assert background["model"] == "plane"
    assert background["priors"]["background_level"]["upper"] == pytest.approx(
        5.0 * SKY_SCALE
    )
    assert background["priors"]["background_gradient_x"]["upper"] == pytest.approx(
        5.0 * SKY_SCALE / 40.0
    )
    assert background["priors"]["background_gradient_y"]["upper"] == pytest.approx(
        5.0 * SKY_SCALE / 30.0
    )

    gain = proposal.config["fit"]["likelihood"]["effective_gain"]

    assert gain == {"source": "sky_level", "sky_level": SKY_LEVEL}

    provenance = proposal.provenance
    sources = {
        name: entry["source"]
        for name, entry in provenance["priors"]["single_sersic"].items()
    }

    assert sources == {
        "flux": "header",
        "re": "header",
        "n": "reference",
        "q": "reference",
        "theta": "reference",
        "x0": "fixed_inputs",
        "y0": "fixed_inputs",
    }
    assert provenance["decision"] == "AD-049"
    assert provenance["models"] == ["single_sersic"]
    assert provenance["fixed_inputs"]["sky_scale"] == pytest.approx(SKY_SCALE)
    assert provenance["header"]["quantities"]["zeropoint"]["value"] == 30.0
    assert provenance["effective_gain"]["candidates"]["gain_keyword"] == pytest.approx(
        34.9
    )

    summary = proposal.summary()

    assert "PRIORS AND THEIR SOURCES" in summary
    assert "FIXED INPUTS" in summary
    assert "Gain cross-check" in summary


def test_written_proposal_records_its_provenance_beside_the_yaml(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """The JSON report must be written only on acceptance, with the YAML."""
    fits_path = _write_coadd(tmp_path)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))
    output_path = tmp_path / "configs" / "coadd.yaml"

    proposal = advisor.propose_config(
        output_path=output_path,
        outputs_root=tmp_path / "runs",
        psf_type="gaussian",
        gaussian_fwhm_pixels=2.74,
    )

    assert proposal.report_path == tmp_path / "configs" / "coadd.advisor.json"
    assert not proposal.report_path.exists()

    proposal.write(accept=True)

    report = json.loads(proposal.report_path.read_text(encoding="utf-8"))
    written = yaml.safe_load(output_path.read_text(encoding="utf-8"))

    assert report["priors"]["single_sersic"]["re"]["source"] == "header"
    assert report["fixed_inputs"]["cutout_shape"] == list(CUTOUT_SHAPE)
    assert written["fit"]["priors"] == proposal.config["fit"]["priors"]

    assert proposal.write(accept=True) == output_path.resolve()

    proposal.report_path.write_text("{}\n", encoding="utf-8")
    output_path.unlink()

    with pytest.raises(FileExistsError, match="Provenance report already exists"):
        proposal.write(accept=True)

    assert not output_path.exists()


def test_declared_values_are_kept_and_recorded_as_the_users(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """Priors, background, gain and PSF ceiling of the user must stand."""
    fits_path = _write_coadd(tmp_path)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))
    re_prior = {"type": "uniform", "lower": 2.0, "upper": 50.0}
    background = {
        "model": "constant",
        "priors": {
            "background_level": {"type": "uniform", "lower": -3.0, "upper": 3.0},
        },
    }
    likelihood = {
        "type": "correlated_gaussian",
        "effective_gain": {"source": "declared", "gain": 40.0},
    }

    proposal = advisor.propose_config(
        output_path=tmp_path / "coadd.yaml",
        outputs_root=tmp_path / "runs",
        model_priors={"re": re_prior},
        background=background,
        likelihood=likelihood,
        psf_max_peak=12000.0,
        psf_min_peak=5.0,
    )

    assert proposal.config["fit"]["priors"]["single_sersic"]["re"] == re_prior
    assert proposal.config["fit"]["background"] == background
    assert proposal.config["fit"]["likelihood"]["effective_gain"] == {
        "source": "declared",
        "gain": 40.0,
    }
    assert (
        proposal.config["psf"]["empirical"]["candidate_selection"]["max_peak"]
        == 12000.0
    )

    provenance = proposal.provenance

    assert provenance["priors"]["single_sersic"]["re"]["source"] == "user"
    assert provenance["background"]["source"] == "user"
    assert provenance["effective_gain"]["source"] == "user"
    assert provenance["psf_max_peak"]["source"] == "user"
    assert provenance["psf_min_peak"] == {
        "value": 5.0,
        "source": "user",
        "detail": "declared by the user",
    }
    assert proposal.config["psf"]["empirical"]["candidate_selection"]["min_peak"] == 5.0
    assert provenance["fixed_inputs"]["psf_fwhm_pixels"] == pytest.approx(
        estimate_psf_core_fwhm(_psf_kernel())
    )

    with pytest.raises(ValueError, match="not both"):
        advisor.propose_config(
            output_path=tmp_path / "other.yaml",
            outputs_root=tmp_path / "runs",
            background=background,
            background_model="plane",
        )


def test_psf_ceiling_is_proposed_before_the_psf_is_built(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """A saturation level in image units must shape the PSF stage."""
    fits_path = _write_coadd(tmp_path, saturation_unit_known=True)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))

    proposal = advisor.propose_config(
        output_path=tmp_path / "coadd.yaml",
        outputs_root=tmp_path / "runs",
        flux_prior={"type": "log_uniform", "lower": 10.0, "upper": 1.0e7},
    )

    ceiling = proposal.config["psf"]["empirical"]["candidate_selection"]["max_peak"]

    assert ceiling == pytest.approx(13000.0)
    assert stages[0]["psf"]["empirical"]["candidate_selection"]["max_peak"] == (
        pytest.approx(13000.0)
    )
    assert proposal.provenance["psf_max_peak"]["source"] == "header"
    assert proposal.flux_prior_source == "explicit user-declared scientific prior"
    assert not any("peak ceiling" in warning for warning in proposal.warnings)


def test_psf_floor_is_proposed_from_the_noise_before_the_psf_is_built(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """The floor on the peak of the PSF stars must hold in image units."""
    fits_path = _write_coadd(tmp_path)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))
    expected = 30.0 * advisor.inspect().noise_sigma

    fixed_inputs = advisor.measure_fixed_inputs(outputs_root=tmp_path / "runs")
    proposal = advisor.propose_config(
        output_path=tmp_path / "coadd.yaml",
        outputs_root=tmp_path / "runs",
        flux_prior={"type": "log_uniform", "lower": 10.0, "upper": 1.0e7},
        fixed_inputs=fixed_inputs,
    )

    floor = proposal.config["psf"]["empirical"]["candidate_selection"]["min_peak"]

    assert floor == pytest.approx(expected)
    assert stages[0]["psf"]["empirical"]["candidate_selection"]["min_peak"] == (
        pytest.approx(expected)
    )
    assert proposal.provenance["psf_min_peak"]["source"] == "image"
    assert "30 times the noise sigma" in proposal.provenance["psf_min_peak"]["detail"]
    assert "PSF peak floor" in proposal.summary()

    gaussian = advisor.propose_config(
        output_path=tmp_path / "gaussian.yaml",
        outputs_root=tmp_path / "runs_gaussian",
        flux_prior={"type": "log_uniform", "lower": 10.0, "upper": 1.0e7},
        psf_type="gaussian",
        gaussian_fwhm_pixels=2.5,
    )

    assert gaussian.provenance["psf_min_peak"] is None


def test_fixed_inputs_must_match_the_configuration_of_the_proposal(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """Fixed inputs of another cutout must not be used silently."""
    fits_path = _write_coadd(tmp_path)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))

    inputs = advisor.measure_fixed_inputs(
        outputs_root=tmp_path / "runs",
        psf_type="gaussian",
        gaussian_fwhm_pixels=2.74,
    )

    assert isinstance(inputs, FixedInputs)
    assert inputs.sky_scale == pytest.approx(SKY_SCALE)
    assert inputs.measured_sky_level == pytest.approx(-0.4)
    assert inputs.psf_fwhm_pixels == pytest.approx(2.74)
    assert inputs.psf_noise_equivalent_area == pytest.approx(
        noise_equivalent_area(GaussianPSF(fwhm=2.74).kernel())
    )

    reused = advisor.propose_config(
        output_path=tmp_path / "coadd.yaml",
        fixed_inputs=inputs,
        outputs_root=tmp_path / "runs",
        psf_type="gaussian",
        gaussian_fwhm_pixels=2.74,
    )

    assert len(stages) == 1
    assert reused.provenance["fixed_inputs"] == inputs.as_dict()

    with pytest.raises(ValueError, match="another preparation or PSF"):
        advisor.propose_config(
            output_path=tmp_path / "coadd.yaml",
            fixed_inputs=inputs,
            outputs_root=tmp_path / "runs",
            psf_type="gaussian",
            gaussian_fwhm_pixels=2.74,
            cutout_mode="fixed",
            fixed_size=51,
        )


def test_stages_run_on_the_anchored_project_configuration(
    tmp_path: Path,
    stages: list[dict],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The products must land where the fit of the written YAML looks."""
    project = tmp_path / "project"
    (project / "data").mkdir(parents=True)
    (project / "notebooks").mkdir()
    (project / "configs").mkdir()
    fits_path = _write_coadd(project / "data")
    monkeypatch.chdir(project / "notebooks")

    advisor = ObservationAdvisor.from_project(
        Path("data") / fits_path.name,
        target_position=(40.0, 40.0),
    )
    preparation = {
        "noise": {"sky_correlation": "field_separated"},
    }

    proposal = advisor.propose_config(
        output_path=Path("configs") / "coadd.yaml",
        outputs_root="runs",
        psf_type="gaussian",
        gaussian_fwhm_pixels=2.74,
        preparation=preparation,
    )

    assert stages[0]["outputs"]["root"] == str((project / "runs").resolve())
    assert stages[0]["preparation"]["noise"]["sky_correlation"] == "field_separated"
    assert proposal.config["outputs"]["root"] == "runs"
    assert proposal.config["preparation"] == preparation
    assert proposal.provenance["fixed_inputs"]["run_directory"] == str(
        (project / "runs").resolve() / "coadd"
    )


def test_log_uniform_proposals_are_refused_with_pocomc(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """pocoMC cannot sample log-uniform priors (finding B2)."""
    fits_path = _write_coadd(tmp_path)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))

    with pytest.raises(ValueError, match="pocoMC"):
        advisor.propose_config(
            output_path=tmp_path / "coadd.yaml",
            outputs_root=tmp_path / "runs",
            psf_type="gaussian",
            gaussian_fwhm_pixels=2.74,
            sampler="pocomc",
        )


def test_multi_component_model_keeps_its_component_ranges(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """A bulge and disc proposal must keep the labelling reference ranges."""
    fits_path = _write_coadd(tmp_path)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))

    proposal = advisor.propose_config(
        output_path=tmp_path / "coadd.yaml",
        model_name="bulge_disk",
        outputs_root=tmp_path / "runs",
        psf_type="gaussian",
        gaussian_fwhm_pixels=2.74,
    )

    priors = proposal.config["fit"]["priors"]["bulge_disk"]

    assert priors["re_bulge"] == {"type": "uniform", "lower": 1.0, "upper": 30.0}
    assert priors["re_disk"] == {"type": "uniform", "lower": 10.0, "upper": 120.0}
    assert priors["flux_bulge"]["type"] == "log_uniform"
    assert proposal.flux_prior is None
    assert proposal.provenance["priors"]["bulge_disk"]["re_bulge"]["source"] == "reference"

    with pytest.raises(ValueError, match="one total flux"):
        advisor.propose_config(
            output_path=tmp_path / "coadd.yaml",
            model_name="bulge_disk",
            flux_prior={"type": "log_uniform", "lower": 1.0, "upper": 1.0e6},
            outputs_root=tmp_path / "runs",
        )


def test_fixed_inputs_measured_first_settle_the_ceiling_of_the_proposal(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """Fixed inputs measured before the proposal must carry its PSF ceiling."""
    fits_path = _write_coadd(tmp_path, saturation_unit_known=True)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))
    options = {"outputs_root": tmp_path / "runs"}

    inputs = advisor.measure_fixed_inputs(**options)

    assert stages[0]["psf"]["empirical"]["candidate_selection"]["max_peak"] == (
        pytest.approx(13000.0)
    )
    assert inputs.psf_noise_equivalent_area == pytest.approx(
        noise_equivalent_area(_psf_kernel())
    )

    proposal = advisor.propose_config(
        output_path=tmp_path / "coadd.yaml",
        fixed_inputs=inputs,
        flux_prior={"type": "log_uniform", "lower": 10.0, "upper": 1.0e7},
        **options,
    )

    assert len(stages) == 1
    assert proposal.provenance["fixed_inputs"] == inputs.as_dict()
    assert proposal.provenance["psf_max_peak"]["source"] == "header"


def test_one_proposal_holds_several_models_with_their_priors(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """Every chosen model must receive its priors by the same rules."""
    fits_path = _write_coadd(tmp_path)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))
    output_path = tmp_path / "configs" / "coadd.yaml"
    models = ["single_sersic", "double_sersic", "bulge_disk"]
    # The narrowest axis ratio the rendering allows under a Gaussian PSF.
    q_disk = {"type": "uniform", "lower": 0.25, "upper": 1.0}

    proposal = advisor.propose_config(
        output_path=output_path,
        models=models,
        model_priors={"bulge_disk": {"q_disk": q_disk}},
        outputs_root=tmp_path / "runs",
        psf_type="gaussian",
        gaussian_fwhm_pixels=2.74,
        background_model="plane",
    )

    assert len(stages) == 1

    config = proposal.config
    priors = config["fit"]["priors"]

    assert config["fit"]["models"] == models
    assert list(priors) == models

    header_flux = {
        "type": "log_uniform",
        "lower": pytest.approx(1.0),
        "upper": pytest.approx(10.0**8.8),
    }

    for model_name, name in (
        ("single_sersic", "flux"),
        ("double_sersic", "flux_bulge"),
        ("double_sersic", "flux_disk"),
        ("bulge_disk", "flux_bulge"),
        ("bulge_disk", "flux_disk"),
    ):
        assert priors[model_name][name] == header_flux

    for model_name in models:
        assert list(priors[model_name]) == list(PARAMETER_KINDS[model_name])
        assert priors[model_name]["x0"]["upper"] == pytest.approx(3.0 * 2.74)

    assert priors["single_sersic"]["re"]["type"] == "log_uniform"
    assert priors["double_sersic"]["re_bulge"] == {
        "type": "uniform",
        "lower": 1.0,
        "upper": 30.0,
    }
    assert priors["double_sersic"]["q_bulge"] == {
        "type": "uniform",
        "lower": 0.4,
        "upper": 1.0,
    }
    assert priors["bulge_disk"]["q_disk"] == q_disk
    assert config["fit"]["background"]["model"] == "plane"

    provenance = proposal.provenance

    assert provenance["models"] == models
    assert list(provenance["priors"]) == models
    assert provenance["priors"]["bulge_disk"]["q_disk"]["source"] == "user"
    assert provenance["priors"]["double_sersic"]["q_disk"]["source"] == "reference"
    assert proposal.models == tuple(models)
    assert proposal.starting_model == "single_sersic"
    assert proposal.flux_prior is None

    summary = proposal.summary()

    assert "User-selected models: single_sersic, double_sersic, bulge_disk" in summary
    assert "own evidence" in summary
    assert "double_sersic:" in summary

    proposal.write(accept=True)

    written = yaml.safe_load(output_path.read_text(encoding="utf-8"))
    resolved = resolve_config(written)
    validate_fit_priors(resolved)

    assert resolved["fit"]["models"] == models
    assert written["fit"]["priors"] == priors


def test_choice_of_models_and_their_priors_must_be_explicit(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """Ambiguous model choices must be refused before any stage runs."""
    fits_path = _write_coadd(tmp_path)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))
    options = {
        "output_path": tmp_path / "coadd.yaml",
        "outputs_root": tmp_path / "runs",
        "psf_type": "gaussian",
        "gaussian_fwhm_pixels": 2.74,
    }
    re_prior = {"type": "uniform", "lower": 2.0, "upper": 50.0}

    with pytest.raises(ValueError, match="not both"):
        advisor.propose_config(
            model_name="single_sersic",
            models=["bulge_disk"],
            **options,
        )

    with pytest.raises(TypeError, match="sequence of model names"):
        advisor.propose_config(models="single_sersic", **options)

    with pytest.raises(ValueError, match="at least one"):
        advisor.propose_config(models=[], **options)

    with pytest.raises(ValueError, match="more than once"):
        advisor.propose_config(models=["single_sersic", "single_sersic"], **options)

    with pytest.raises(ValueError, match="Unknown model"):
        advisor.propose_config(models=["single_sersic", "spiral"], **options)

    with pytest.raises(ValueError, match="not among the chosen models"):
        advisor.propose_config(
            models=["single_sersic"],
            model_priors={"bulge_disk": {"re_disk": re_prior}},
            **options,
        )

    with pytest.raises(ValueError, match="has no parameters"):
        advisor.propose_config(
            models=["single_sersic", "bulge_disk"],
            model_priors={"bulge_disk": {"re": re_prior}},
            **options,
        )

    with pytest.raises(ValueError, match="one model"):
        advisor.propose_config(
            models=["single_sersic", "core_sersic"],
            flux_prior={"type": "log_uniform", "lower": 1.0, "upper": 1.0e6},
            **options,
        )

    assert stages == []


def test_without_a_zeropoint_each_flux_starts_from_a_point_source_at_snr_one(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """Without a zeropoint, the fluxes come from the sky scale and the PSF."""
    fits_path = _write_coadd(tmp_path, saturation_unit_known=True)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))
    flux = {"type": "log_uniform", "lower": 10.0, "upper": 1.0e7}

    proposal = advisor.propose_config(
        output_path=tmp_path / "coadd.yaml",
        models=["single_sersic", "bulge_disk"],
        model_priors={"single_sersic": {"flux": flux}},
        outputs_root=tmp_path / "runs",
    )

    area = noise_equivalent_area(_psf_kernel())
    expected = point_source_flux_prior(SKY_SCALE, area)
    priors = proposal.config["fit"]["priors"]
    sources = proposal.provenance["priors"]

    assert priors["single_sersic"]["flux"] == flux
    assert sources["single_sersic"]["flux"]["source"] == "user"

    for name in ("flux_bulge", "flux_disk"):
        assert priors["bulge_disk"][name]["lower"] == pytest.approx(
            SKY_SCALE * np.sqrt(area)
        )
        assert priors["bulge_disk"][name] == pytest.approx(expected)
        assert sources["bulge_disk"][name]["source"] == "fixed_inputs"
        assert sources["bulge_disk"][name]["detail"].startswith(
            "no usable zeropoint: from "
        )

    assert proposal.provenance["rules"]["point_source_snr"] == 1.0
    assert proposal.provenance["fixed_inputs"]["psf_noise_equivalent_area"] == (
        pytest.approx(area)
    )

    summary = proposal.summary()

    assert "flux_disk: log_uniform(" in summary
    assert "[fixed_inputs] no usable zeropoint: from" in summary
    assert "22 magnitudes brighter" in summary
    assert "PSF noise-equivalent area:" in summary


def test_declared_calibration_reaches_every_reading_and_the_configuration(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """Declarations made to the advisor must reach the proposal (AD-053)."""
    fits_path = _write_coadd(tmp_path, saturation_unit_known=True)
    advisor = ObservationAdvisor(
        fits_path,
        target_position=(40.0, 40.0),
        calibration={
            "zeropoint": 28.0,
            "photometric_system": "ab",
            "saturation": 20000.0,
        },
    )
    declared = {"zeropoint": 28.0, "photometric_system": "AB", "saturation": 20000.0}

    assert advisor.calibration == declared
    assert "data.calibration" in advisor.header_report()
    assert advisor.inspect().saturation == pytest.approx(20000.0)

    proposal = advisor.propose_config(
        output_path=tmp_path / "coadd.yaml",
        outputs_root=tmp_path / "runs",
    )

    assert proposal.config["data"]["calibration"] == declared
    assert stages[0]["data"]["calibration"] == declared

    flux = proposal.provenance["priors"]["single_sersic"]["flux"]

    assert flux["source"] == "declaration"
    assert flux["prior"]["lower"] == pytest.approx(10.0 ** (0.4 * (28.0 - 30.0)))
    assert "magnitudes 8 to 30 AB through the declared zeropoint 28" in flux["detail"]

    provenance = proposal.provenance

    assert provenance["calibration"]["zeropoint"] == {
        "value": 28.0,
        "unit": "mag",
        "source": "user",
    }
    assert provenance["header"]["quantities"]["zeropoint"]["status"] == "declared"
    assert provenance["psf_max_peak"] == {
        "value": pytest.approx(10000.0),
        "source": "declaration",
        "detail": "0.5 times the saturation level 20000 (declared in data.calibration)",
    }

    summary = proposal.summary()

    assert "Declared calibration (data.calibration): zeropoint 28 mag [user]" in (
        summary
    )
    assert "saturation 20000 in the units of the image [user]" in summary

    with pytest.raises(TypeError, match="when creating the advisor"):
        advisor.make_config(calibration={"zeropoint": 25.0})

    with pytest.raises(ValueError, match="cannot declare"):
        ObservationAdvisor(fits_path, calibration={"pixel_scale": 0.2})


def test_header_report_tables_what_the_header_holds(tmp_path: Path) -> None:
    """The report must show the values read, their units and their sources."""
    fits_path = _write_coadd(tmp_path)

    report = ObservationAdvisor(fits_path).header_report()

    assert report.startswith("BayMorph Header Reading")
    assert "HDU: selected by BayMorph" in report
    assert "zeropoint" in report
    assert "PHOTZP" in report
    assert "BKGMED" in report
    assert "HDU: 0" in ObservationAdvisor(fits_path, hdu=0).header_report()


def test_header_report_reads_no_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report reads the header only, so a large mosaic is never loaded."""
    fits_path = _write_coadd(tmp_path)

    def refuse_pixels(*args, **kwargs):
        raise AssertionError("the header report opened the pixels")

    monkeypatch.setattr("baymorph.pipeline.advisor.open_observation", refuse_pixels)

    assert "PHOTZP" in ObservationAdvisor(fits_path).header_report()


ACS_OPTIONS = {"psf_type": "gaussian", "gaussian_fwhm_pixels": 2.0}
SERVED = {"zeropoint": 25.931, "photometric_system": "AB"}


def _write_acs_drizzle(directory: Path) -> Path:
    """Write a small ACS/WFC F814W image drizzled to cps whose PHOTFLAM is 0.

    The dates and the exposure time are those of an image of the Coma
    Treasury Survey, so the calculator is asked for 2007-01-22.
    """
    y, x = np.indices((81, 81), dtype=float)
    image = 2.0 * np.exp(-0.5 * (((x - 40.0) / 4.0) ** 2 + ((y - 40.0) / 3.0) ** 2))
    image += np.random.default_rng(0).normal(0.0, 0.01, image.shape)

    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRPIX1"] = 41.0
    header["CRPIX2"] = 41.0
    header["CRVAL1"] = 195.0
    header["CRVAL2"] = 27.9
    header["CDELT1"] = -0.05 / 3600.0
    header["CDELT2"] = 0.05 / 3600.0
    header["TELESCOP"] = "HST"
    header["INSTRUME"] = "ACS"
    header["DETECTOR"] = "WFC"
    header["FILTER1"] = "CLEAR1L"
    header["FILTER2"] = "F814W"
    header["FILENAME"] = "j9ty22010_drz.fits"
    header["BUNIT"] = "ELECTRONS"
    header["D001OUUN"] = "cps"
    header["PHOTFLAM"] = 0.0
    header["PHOTPLAM"] = 8045.0
    header["EXPSTART"] = 54122.6577005
    header["EXPEND"] = 54122.74369596
    header["EXPTIME"] = 1400.0

    path = directory / "acs.fits"
    fits.writeto(path, image, header)

    return path


def test_the_calculator_gives_the_zeropoint_the_header_lacks(
    tmp_path: Path,
    stages: list[dict],
    acs_calculator,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One request settles the zeropoint for every reading of the advisor."""
    fits_path = _write_acs_drizzle(tmp_path)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))
    options = {"outputs_root": tmp_path / "runs", **ACS_OPTIONS}

    report = advisor.header_report()
    advisor.inspect()
    fixed_inputs = advisor.measure_fixed_inputs(**options)
    proposal = advisor.propose_config(
        output_path=tmp_path / "acs.yaml", fixed_inputs=fixed_inputs, **options
    )

    assert len(acs_calculator.calls) == 1
    assert "Asking the ACS Zeropoint Calculator of STScI" in capsys.readouterr().out
    assert advisor.calibration == {}
    assert stages[0]["data"]["calibration"] == SERVED
    assert proposal.config["data"]["calibration"] == SERVED

    flux = proposal.provenance["priors"]["single_sersic"]["flux"]

    assert flux["source"] == "declaration"
    assert flux["prior"]["lower"] == pytest.approx(10.0 ** (0.4 * (25.931 - 30.0)))
    assert "through the zeropoint 25.931 given by the ACS Zeropoint" in flux["detail"]

    provenance = proposal.provenance

    assert provenance["schema_version"] == 6
    assert provenance["online"] is True
    assert provenance["calibration"] == {
        "zeropoint": {"value": 25.931, "unit": "mag", "source": "stsci_acs_zeropoint"},
        "photometric_system": {
            "value": "AB",
            "unit": None,
            "source": "stsci_acs_zeropoint",
        },
    }

    (record,) = provenance["bridges"]

    assert record["status"] == "applied"
    assert record["values"] == SERVED
    assert record["run"] == {"asked_at": acs_calculator.asked_at, "error": None}
    assert provenance["header"]["quantities"]["zeropoint"]["status"] == "declared"
    assert provenance["header"]["quantities"]["zeropoint"]["note"].startswith(
        "From the ACS Zeropoint Calculator of STScI (stsci_acs_zeropoint). "
        "Declared in data.calibration;"
    )

    summary = proposal.summary()

    assert "zeropoint 25.931 mag [stsci_acs_zeropoint]" in summary
    assert "CALIBRATION SERVICES" in summary
    assert "- ACS Zeropoint Calculator of STScI [stsci_acs_zeropoint]: applied." in (
        summary
    )
    assert f"Asked at {acs_calculator.asked_at} at https://" in summary
    assert "Calibration services" in report
    assert "- zeropoint: From the ACS Zeropoint Calculator of STScI" in report


def test_offline_the_advisor_asks_nothing_and_uses_the_rule_without_a_zeropoint(
    tmp_path: Path,
    stages: list[dict],
    acs_calculator,
) -> None:
    """Offline, the request is recorded and the fluxes need no zeropoint."""
    fits_path = _write_acs_drizzle(tmp_path)
    advisor = ObservationAdvisor(
        fits_path, target_position=(40.0, 40.0), online=False
    )

    proposal = advisor.propose_config(
        output_path=tmp_path / "acs.yaml",
        outputs_root=tmp_path / "runs",
        **ACS_OPTIONS,
    )

    assert acs_calculator.calls == []
    assert "calibration" not in proposal.config["data"]
    assert proposal.provenance["online"] is False
    assert proposal.provenance["bridges"][0]["status"] == "offline"
    assert proposal.provenance["priors"]["single_sersic"]["flux"]["source"] == (
        "fixed_inputs"
    )
    assert not any("Calculator" in warning for warning in proposal.warnings)

    with pytest.raises(TypeError, match="online must be True or False"):
        ObservationAdvisor(fits_path, online="no")


def test_a_failed_request_falls_back_with_a_stable_warning(
    tmp_path: Path,
    stages: list[dict],
    acs_calculator,
) -> None:
    """A failure is stated in words that do not change, the error apart."""
    from baymorph.pipeline.calibration_bridges import BridgeTransportError

    acs_calculator.error = BridgeTransportError(
        "did not answer within 30 s", "The read operation timed out"
    )
    advisor = ObservationAdvisor(
        _write_acs_drizzle(tmp_path), target_position=(40.0, 40.0)
    )

    proposal = advisor.propose_config(
        output_path=tmp_path / "acs.yaml",
        outputs_root=tmp_path / "runs",
        **ACS_OPTIONS,
    )

    (record,) = proposal.provenance["bridges"]
    (warning,) = [item for item in proposal.warnings if "Calculator" in item]

    assert record["status"] == "failed"
    assert record["run"]["error"] == "The read operation timed out"
    assert "did not answer within 30 s" in record["detail"]
    assert "did not answer within 30 s" in warning
    assert "timed out" not in record["detail"] and "timed out" not in warning
    assert proposal.provenance["priors"]["single_sersic"]["flux"]["source"] == (
        "fixed_inputs"
    )
    assert "(The read operation timed out)" in proposal.summary()


def test_writing_again_ignores_when_the_service_answered(
    tmp_path: Path,
    stages: list[dict],
    acs_calculator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same answer at another time is the same proposal; another is not."""
    from baymorph.pipeline import calibration_bridges

    fits_path = _write_acs_drizzle(tmp_path)
    output_path = tmp_path / "configs" / "acs.yaml"
    options = {
        "output_path": output_path,
        "outputs_root": tmp_path / "runs",
        **ACS_OPTIONS,
    }

    def propose():
        advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))

        return advisor.propose_config(**options)

    first = propose()
    first.write(accept=True)
    written = first.report_path.read_text(encoding="utf-8")

    monkeypatch.setattr(calibration_bridges, "_utc_now", lambda: "2026-10-21T09:00:00Z")
    again = propose()

    assert again.provenance["bridges"][0]["run"]["asked_at"] == "2026-10-21T09:00:00Z"
    assert again.write(accept=True) == output_path.resolve()
    assert first.report_path.read_text(encoding="utf-8") == written

    # Another answer with the same zeropoint leaves the YAML unchanged, but it
    # is another report, refused with the keys that differ.
    headers = acs_calculator.answers["2007-01-22"]["headers"]
    acs_calculator.answer = {
        "headers": headers,
        "rows": [
            ["WFC", "F814W", "8045.2", "7.1340e-20", "26.767", "25.500", "25.931"]
        ],
    }
    other_answer = propose()
    configuration = output_path.read_text(encoding="utf-8")

    with pytest.raises(
        FileExistsError,
        match=r"Provenance report already exists and differs at "
        r"bridges\.0\.detail, bridges\.0\.response\.rows\.0\.3, ",
    ):
        other_answer.write(accept=True)

    assert output_path.read_text(encoding="utf-8") == configuration
    assert first.report_path.read_text(encoding="utf-8") == written

    # A recalibration of STScI changes the zeropoint, and so the YAML.
    acs_calculator.answer = {
        "headers": headers,
        "rows": [
            ["WFC", "F814W", "8045.2", "7.0683e-20", "26.777", "25.510", "25.941"]
        ],
    }
    changed = propose()

    with pytest.raises(
        FileExistsError,
        match=r"Configuration already exists and differs at "
        r"data\.calibration\.zeropoint, ",
    ):
        changed.write(accept=True)


def test_writing_again_keeps_a_failure_with_the_same_reason(
    tmp_path: Path,
    stages: list[dict],
    acs_calculator,
) -> None:
    """The verbatim error of a failure may change; its reason may not."""
    from baymorph.pipeline.calibration_bridges import BridgeTransportError

    fits_path = _write_acs_drizzle(tmp_path)
    options = {
        "output_path": tmp_path / "acs.yaml",
        "outputs_root": tmp_path / "runs",
        **ACS_OPTIONS,
    }

    def propose(error):
        acs_calculator.error = error
        advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))

        return advisor.propose_config(**options)

    first = propose(BridgeTransportError("did not answer within 30 s", "timed out"))
    first.write(accept=True)
    written = first.report_path.read_text(encoding="utf-8")

    again = propose(
        BridgeTransportError("did not answer within 30 s", "The read timed out")
    )

    assert again.write(accept=True) == (tmp_path / "acs.yaml").resolve()
    assert first.report_path.read_text(encoding="utf-8") == written

    other = propose(BridgeTransportError("could not be reached", "no route"))

    with pytest.raises(
        FileExistsError, match=r"Provenance report already exists and differs at "
    ):
        other.write(accept=True)


def test_writing_offline_again_keeps_a_proposal_no_service_serves(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """Whether the advisor was online changes nothing a service did not do."""
    fits_path = _write_coadd(tmp_path)
    options = {
        "output_path": tmp_path / "coadd.yaml",
        "outputs_root": tmp_path / "runs",
        "psf_type": "gaussian",
        "gaussian_fwhm_pixels": 2.74,
    }

    online = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))
    first = online.propose_config(**options)
    first.write(accept=True)
    written = first.report_path.read_text(encoding="utf-8")

    offline = ObservationAdvisor(fits_path, target_position=(40.0, 40.0), online=False)
    again = offline.propose_config(**options)

    assert again.provenance["online"] is False
    assert again.provenance["bridges"] == []
    assert again.write(accept=True) == (tmp_path / "coadd.yaml").resolve()
    assert first.report_path.read_text(encoding="utf-8") == written


def test_a_proposal_rests_on_one_settlement_of_the_calibration(
    tmp_path: Path,
    acs_calculator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file that changes state while the stages run stops the proposal."""
    fits_path = _write_acs_drizzle(tmp_path)

    def stages_that_touch_the_file(self, resolved):
        fits_path.chmod(0o600 if fits_path.stat().st_mode & 0o777 != 0o600 else 0o644)
        products = _prepared_products(resolved)

        return products, None

    monkeypatch.setattr(
        ObservationAdvisor, "_run_fixed_input_stages", stages_that_touch_the_file
    )
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))

    with pytest.raises(RuntimeError, match="the calibration was settled again"):
        advisor.propose_config(
            output_path=tmp_path / "acs.yaml",
            outputs_root=tmp_path / "runs",
            **ACS_OPTIONS,
        )

    assert len(acs_calculator.calls) == 2


def test_a_declared_zeropoint_is_never_asked_for(
    tmp_path: Path,
    stages: list[dict],
    acs_calculator,
) -> None:
    """A declaration of the user comes before any service."""
    advisor = ObservationAdvisor(
        _write_acs_drizzle(tmp_path),
        target_position=(40.0, 40.0),
        calibration={"zeropoint": 25.94, "photometric_system": "AB"},
    )

    proposal = advisor.propose_config(
        output_path=tmp_path / "acs.yaml",
        outputs_root=tmp_path / "runs",
        **ACS_OPTIONS,
    )

    assert acs_calculator.calls == []
    assert proposal.provenance["bridges"][0]["status"] == "not_needed"
    assert proposal.provenance["calibration"]["zeropoint"]["source"] == "user"
    assert proposal.config["data"]["calibration"] == {
        "zeropoint": 25.94,
        "photometric_system": "AB",
    }


def test_target_selection_asks_no_service(tmp_path: Path) -> None:
    """Choosing the target, by click or by number, sends no request."""
    fits_path = _write_acs_drizzle(tmp_path)
    advisor = ObservationAdvisor(fits_path, target_position="center")

    assert advisor.select_target().value is None
    assert advisor.set_target_position(40.0, 41.0) == (40.0, 41.0)


def test_a_new_calibration_or_online_state_reaches_every_reading(
    tmp_path: Path,
    acs_calculator,
) -> None:
    """A changed declaration or online flag settles the calibration again."""
    coadd = ObservationAdvisor(_write_coadd(tmp_path), target_position=(40.0, 40.0))

    assert "Saturation: not established" in coadd.summary()

    coadd.calibration = {"saturation": 5000.0}

    assert "Saturation: 5000 in the units of the image" in coadd.summary()

    advisor = ObservationAdvisor(
        _write_acs_drizzle(tmp_path), target_position=(40.0, 40.0), online=False
    )

    assert "[stsci_acs_zeropoint]: offline." in advisor.header_report()
    assert acs_calculator.calls == []

    advisor.online = True

    assert "[stsci_acs_zeropoint]: applied." in advisor.header_report()
    assert len(acs_calculator.calls) == 1


def test_a_new_declaration_settles_the_calibration_again(
    tmp_path: Path,
    acs_calculator,
) -> None:
    """Declarations made after a request replace what the service gave."""
    advisor = ObservationAdvisor(
        _write_acs_drizzle(tmp_path), target_position=(40.0, 40.0)
    )

    assert "stsci_acs_zeropoint" in advisor.header_report()
    assert "stsci_acs_zeropoint" in advisor.header_report()
    assert len(acs_calculator.calls) == 1

    advisor.calibration = {"zeropoint": 26.0, "photometric_system": "Vega"}
    report = advisor.header_report()

    assert "not_needed. The zeropoint 26 is declared in data.calibration" in report
    assert "From the ACS Zeropoint Calculator" not in report
    assert len(acs_calculator.calls) == 1

    config = advisor.make_config(
        model_priors={"flux": {"type": "log_uniform", "lower": 1.0, "upper": 1e6}},
        **ACS_OPTIONS,
    )

    assert config["data"]["calibration"] == {
        "zeropoint": 26.0,
        "photometric_system": "Vega",
    }


def test_every_reading_follows_a_new_file_or_hdu(tmp_path: Path) -> None:
    """A rewritten file or another HDU is inspected again by every reading."""
    fits_path = _write_coadd(tmp_path)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))
    before = advisor.prior_guidance()["flux"].observed_scale

    with fits.open(fits_path) as hdus:
        data, header = hdus[0].data * 4.0, hdus[0].header

    fits.writeto(fits_path, data, header, overwrite=True)

    assert advisor.prior_guidance()["flux"].observed_scale == pytest.approx(
        4.0 * before, rel=0.05
    )

    second = np.random.default_rng(1).normal(0.0, SKY_SCALE, (61, 71))
    fits.HDUList(
        [fits.PrimaryHDU(data, header), fits.ImageHDU(second, header)]
    ).writeto(fits_path, overwrite=True)
    advisor.hdu = 0

    assert "Shape: 81 x 81 pixels" in advisor.summary()

    advisor.hdu = 1

    assert "Shape: 71 x 61 pixels" in advisor.summary()


def test_calibrate_flux_prior_reads_the_current_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A saturation declared after an inspection reaches the calibration."""
    from baymorph.pipeline import advisor as advisor_module

    advisor = ObservationAdvisor(
        _write_coadd(tmp_path),
        target_position=(40.0, 40.0),
        calibration={"saturation": 5000.0},
    )
    config = advisor.make_config(
        model_priors={"flux": {"type": "log_uniform", "lower": 1.0, "upper": 1e6}},
        psf_type="gaussian",
        gaussian_fwhm_pixels=2.0,
        outputs_root=tmp_path / "runs",
    )

    assert advisor.inspect().saturation == pytest.approx(5000.0)

    advisor.calibration = {"saturation": 8000.0}
    seen: dict = {}
    monkeypatch.setattr(
        advisor_module,
        "load_image_preparation_products",
        lambda resolved: SimpleNamespace(
            target_x=40.0,
            target_y=40.0,
            prepared_data=np.zeros(CUTOUT_SHAPE),
            noise=np.full(CUTOUT_SHAPE, SKY_SCALE),
            background=0.0,
            fitting_mask=np.zeros(CUTOUT_SHAPE, dtype=bool),
        ),
    )
    monkeypatch.setattr(advisor_module, "_load_psf_from_config", lambda resolved: None)
    monkeypatch.setattr(
        advisor_module,
        "calibrate_single_sersic_flux_prior",
        lambda **options: seen.update(options) or "calibrated",
    )

    assert advisor.calibrate_flux_prior(config) == "calibrated"
    assert seen["saturation_level"] == pytest.approx(8000.0)


@pytest.mark.parametrize(("offset", "stops"), [(3.0, False), (20.0, True)])
def test_a_proposal_stops_when_the_centre_of_the_target_leaves_its_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offset: float, stops: bool
) -> None:
    """The priors of the centre stay about the target position (AD-055)."""
    monkeypatch.setattr(
        ObservationAdvisor,
        "_run_fixed_input_stages",
        lambda self, resolved: (_prepared_products(resolved, offset=offset), None),
    )
    advisor = ObservationAdvisor(_write_coadd(tmp_path), target_position=(40.0, 40.0))
    output_path = tmp_path / "configs" / "coadd.yaml"
    options = {
        "output_path": output_path,
        "outputs_root": tmp_path / "runs",
        "psf_type": "gaussian",
        "gaussian_fwhm_pixels": 2.74,
    }

    if stops:
        with pytest.raises(ValueError) as error:
            advisor.propose_config(**options)

        message = str(error.value)

        assert "lies outside the priors of the centre of single_sersic" in message
        assert "x0 from 31.8 to 48.2" in message
        assert "20.0 pixels" in message
        assert not output_path.exists()

        return

    proposal = advisor.propose_config(**options)
    fixed = proposal.provenance["fixed_inputs"]

    assert fixed["target_centre"] == [pytest.approx(43.0), pytest.approx(40.0)]
    assert fixed["target_seed"] == [pytest.approx(40.0), pytest.approx(40.0)]
    assert fixed["seed_on_target"] is True
    assert (
        "Centre of the prepared target: (43.000, 40.000), 3 pixels from the target "
        "position" in proposal.summary()
    )


def test_the_summary_gives_the_centre_of_the_target(tmp_path: Path) -> None:
    """The inspection measures the centre of the target on its segment."""
    fits_path = _write_coadd(tmp_path)

    advisor = ObservationAdvisor(fits_path, target_position=(41.0, 40.0))
    inspection = advisor.inspect()
    summary = advisor.summary()

    assert inspection.target_centre_x == pytest.approx(40.0, abs=0.5)
    assert inspection.target_centre_y == pytest.approx(40.0, abs=0.5)
    assert inspection.target_seed_on_source is True
    assert "Target centre (moments of its segment): (" in summary
    assert "lies on no detected source" not in summary

    corner = ObservationAdvisor(fits_path, target_position=(3.0, 3.0))

    assert corner.inspect().target_seed_on_source is False
    assert "The target seed lies on no detected source" in corner.summary()


# --- point-source screen of the PSF stars -----------------------------------


def test_the_advisor_screens_the_psf_stars_and_reports_what_it_found(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """The advisor writes the screen and reports the stars it kept."""
    advisor = ObservationAdvisor(_write_coadd(tmp_path), target_position=(40.0, 40.0))
    options = {"outputs_root": tmp_path / "runs"}

    fixed_inputs = advisor.measure_fixed_inputs(**options)
    proposal = advisor.propose_config(
        output_path=tmp_path / "coadd.yaml",
        flux_prior={"type": "log_uniform", "lower": 10.0, "upper": 1.0e7},
        fixed_inputs=fixed_inputs,
        **options,
    )
    selection = proposal.config["psf"]["empirical"]["candidate_selection"]
    screen = fixed_inputs.psf_star_screen

    assert stages[0]["psf"]["empirical"]["candidate_selection"][
        "point_source_screen"
    ] == ("size_sequence_v1")
    assert selection["point_source_screen"] == "size_sequence_v1"
    assert proposal.provenance["psf_point_source_screen"]["source"] == "advisor"
    assert proposal.provenance["rules"]["default_psf_point_source_screen_rule"] == (
        "size_sequence_v1"
    )
    assert proposal.provenance["rules"][
        "default_psf_point_source_screen_constants_sha256"
    ] == (SIZE_SEQUENCE_V1_SHA256)
    assert (screen["n_kept"], screen["n_members"], screen["n_pool"]) == (30, 41, 412)
    assert screen["sequence_size_arcsec"] == pytest.approx(1.21 * 0.21)
    assert screen["rejected"]["larger_than_stellar_sequence"] == 251
    assert screen["record_path"].endswith("psf_candidate_screen.json")
    assert proposal.provenance["fixed_inputs"]["psf_star_screen"] == screen

    summary = proposal.summary()

    assert "PSF star screen: size_sequence_v1 [advisor]" in summary
    assert (
        "PSF stars: 30 kept of the 30 sought, from the 41 members of the stellar "
        "sequence at 1.21 px (0.254 arcsec), among 412 candidates; rejected: 251 "
        "larger than the sequence, 64 below the peak S/N, 41 without a measurable "
        "size, 12 sharper than a point source, 3 unlike its profile"
    ) in summary
    assert (
        "Stellar sequence: 38 sizes within 5 per cent, scatter 0.0060 in ln s, "
        "chance 1e-12 against the sizes next to it"
    ) in summary


def test_a_declared_neutral_screen_is_the_users_decision_with_a_warning(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """Selecting the stars by shape only is recorded as the user's choice."""
    advisor = ObservationAdvisor(_write_coadd(tmp_path), target_position=(40.0, 40.0))

    proposal = advisor.propose_config(
        output_path=tmp_path / "coadd.yaml",
        outputs_root=tmp_path / "runs",
        flux_prior={"type": "log_uniform", "lower": 10.0, "upper": 1.0e7},
        psf_point_source_screen="none",
    )
    selection = proposal.config["psf"]["empirical"]["candidate_selection"]

    assert selection["point_source_screen"] == "none"
    assert proposal.provenance["psf_point_source_screen"] == {
        "value": "none",
        "source": "user",
        "detail": "declared by the user",
    }
    assert any(
        "selected by shape only (psf_point_source_screen='none'" in warning
        for warning in proposal.warnings
    )
    assert proposal.provenance["fixed_inputs"]["psf_star_screen"] == {"rule": "none"}
    assert (
        "PSF stars: selected by shape only (none, declared by the user)"
        in proposal.summary()
    )


def test_the_advisor_never_declares_the_neutral_screen() -> None:
    """Without a declaration the advisor writes the BayMorph screen."""
    from baymorph.pipeline.advisor import _settle_psf_point_source_screen

    options: dict = {}
    record, warning = _settle_psf_point_source_screen(options)

    assert options == {"psf_point_source_screen": "size_sequence_v1"}
    assert record["source"] == "advisor"
    assert warning is None

    gaussian = {"psf_type": "gaussian"}

    assert _settle_psf_point_source_screen(gaussian) == (None, None)
    assert gaussian == {"psf_type": "gaussian"}

    declared = {"psf_point_source_screen": "size_sequence_v1"}
    record, warning = _settle_psf_point_source_screen(declared)

    assert record == {
        "value": "size_sequence_v1",
        "source": "user",
        "detail": "declared by the user",
    }
    assert warning is None


def _write_starless_field(directory: Path) -> Path:
    """Write a field of galaxies of many sizes, with no star, and a header."""
    rng = np.random.default_rng(4)
    image = rng.normal(0.0, 1.0, (320, 320))
    y, x = np.indices(image.shape, dtype=float)

    for index in range(24):
        row, column = divmod(index, 5)
        cx = 40.0 + 60.0 * column + rng.uniform(-0.5, 0.5)
        cy = 40.0 + 60.0 * row + rng.uniform(-0.5, 0.5)

        if abs(cx - 160.0) < 30.0 and abs(cy - 160.0) < 30.0:
            continue

        sigma = rng.uniform(1.6, 3.6)
        image += rng.uniform(60.0, 300.0) * np.exp(
            -0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / sigma**2
        )

    image += 400.0 * np.exp(
        -0.5 * (((x - 160.0) / 5.0) ** 2 + ((y - 160.0) / 4.0) ** 2)
    )

    header = fits.Header()
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRPIX1"] = 161.0
    header["CRPIX2"] = 161.0
    header["CRVAL1"] = 150.0
    header["CRVAL2"] = 2.0
    header["CDELT1"] = -0.2 / 3600.0
    header["CDELT2"] = 0.2 / 3600.0
    header["BUNIT"] = "ADU"

    path = directory / "starless.fits"
    fits.writeto(path, image, header)

    return path


def test_a_field_without_stars_stops_the_advisor_with_the_remedies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stop of the screen reaches the user with its record and remedies."""
    from baymorph.pipeline.psf_candidate_screen import (
        STOP_CODES,
        PointSourceScreenError,
    )
    from baymorph.pipeline.psf_candidates import run_psf_candidate_selection_from_config

    def selection_stages(self, resolved):
        # The real selection of the stars; the preparation is not needed.
        run_psf_candidate_selection_from_config(resolved)

        return _prepared_products(resolved), _psf_kernel()

    monkeypatch.setattr(ObservationAdvisor, "_run_fixed_input_stages", selection_stages)
    advisor = ObservationAdvisor(
        _write_starless_field(tmp_path), target_position=(160.0, 160.0)
    )

    with pytest.raises(PointSourceScreenError) as error:
        advisor.measure_fixed_inputs(outputs_root=tmp_path / "runs")

    message = str(error.value)
    record = error.value.record

    assert error.value.code in STOP_CODES
    assert message.startswith("PSF candidate screen size_sequence_v1: ")
    assert "No PSF candidate was saved" in message
    assert (
        "The whole image of 320 x 320 pixels (64 x 64 arcsec) was searched. No "
        "larger region offers more stars."
    ) in message
    assert "psf_type='gaussian'" in message
    assert "psf_point_source_screen='none'" in message
    assert len(record["candidates"]) == record["n_pool"] > 0
    assert not list((tmp_path / "runs").rglob("psf_candidates*.json"))
    assert not list((tmp_path / "runs").rglob("psf_candidate_screen.json"))


def test_products_of_another_screen_name_the_option_of_the_advisor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A namespace selected without the screen names the advisor's options."""
    from baymorph.pipeline.psf_candidate_screen import PointSourceScreenChangeError

    def refused_stages(self, resolved):
        raise PointSourceScreenChangeError("The saved PSF candidates differ.")

    monkeypatch.setattr(ObservationAdvisor, "_run_fixed_input_stages", refused_stages)
    advisor = ObservationAdvisor(_write_coadd(tmp_path), target_position=(40.0, 40.0))

    with pytest.raises(PointSourceScreenChangeError) as error:
        advisor.measure_fixed_inputs(outputs_root=tmp_path / "runs")

    assert "psf_point_source_screen='none' reuses them unchanged" in str(error.value)
    assert "another object_name selects screened stars" in str(error.value)


def test_a_header_fwhm_converted_for_a_gaussian_psf_is_among_the_warnings(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """The proposal states the FWHM of the header and the converted one."""
    fits_path = _write_coadd(tmp_path, saturation_unit_known=True)

    with fits.open(fits_path, mode="update") as hdul:
        hdul[0].header["FWHM"] = 2.5
        hdul[0].header["FWHMUNIT"] = "pixels"

    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0), online=False)

    proposal = advisor.propose_config(
        output_path=tmp_path / "coadd.yaml",
        outputs_root=tmp_path / "runs",
        psf_type="gaussian",
    )

    # sqrt(2.5**2 - 8 ln 2 / 12) = 2.4058 px, the Gaussian before the pixel.
    assert proposal.config["psf"]["gaussian"]["fwhm"] == pytest.approx(
        np.sqrt(2.5**2 - 8.0 * np.log(2.0) / 12.0)
    )

    notes = [
        warning
        for warning in proposal.warnings
        if warning.startswith("psf.gaussian.fwhm is the FWHM of the Gaussian")
    ]

    assert len(notes) == 1
    assert "The FWHM of the FITS header, 2.5 px, includes the pixel" in notes[0]
    assert notes[0] in proposal.provenance["warnings"]
    assert notes[0] in proposal.summary()


def test_an_untested_gaussian_fwhm_warns_once_and_enters_the_proposal(
    tmp_path: Path,
    stages: list[dict],
) -> None:
    """One warning on screen; the proposal and its report record it."""
    import warnings

    fits_path = _write_coadd(tmp_path)
    advisor = ObservationAdvisor(fits_path, target_position=(40.0, 40.0))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        proposal = advisor.propose_config(
            output_path=tmp_path / "coadd.yaml",
            outputs_root=tmp_path / "runs",
            psf_type="gaussian",
            gaussian_fwhm_pixels=1.5,
        )

    untested = "outside the FWHM range in which the rendering of a Gaussian PSF"
    shown = [w for w in caught if untested in str(w.message)]
    recorded = [w for w in proposal.warnings if untested in w]

    assert len(shown) == 1
    assert len(recorded) == 1
    assert recorded[0] == str(shown[0].message)
    assert recorded[0] in proposal.provenance["warnings"]
