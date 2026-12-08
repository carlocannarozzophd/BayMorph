import numpy as np

import pytest

import json
from astropy.io import fits

from baymorph.pipeline import (
    centroid_from_flux,
    crop_center,
    extract_centered_cutout,
    load_empirical_psf,
    normalize_psf,
    pipeline_paths,
    recenter_cutout,
    resolve_config,
    save_empirical_psf,
    save_empirical_psf_metadata,
    stack_psf_cutouts,
    subtract_outer_background,
)
from baymorph.pipeline.psf_construction import (
    EMPIRICAL_PSF_CENTROID_TOLERANCE_PIXELS,
    EMPIRICAL_PSF_PRODUCT_SCHEMA_VERSION,
    EMPIRICAL_PSF_PROVENANCE_SCHEMA_VERSION,
    build_empirical_psf_provenance,
    empirical_psf_centroid_tolerance_pixels,
    validate_empirical_psf,
)
from baymorph.pipeline.psf_candidate_screen import (
    SIZE_SEQUENCE_V1_SHA256,
    PointSourceScreenChangeError,
)
from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR


def _replicated_phases(psf):
    """Return sub-pixel kernels equal to ``psf`` at every phase.

    They satisfy the structural contract of the product, which is what the
    persistence tests exercise; they are not a physical sub-pixel PSF.
    """
    return np.broadcast_to(
        psf,
        (SUBPIXEL_FACTOR, SUBPIXEL_FACTOR, *psf.shape),
    ).copy()


def _save_valid_empirical_psf_bundle(
    tmp_path,
    *,
    schema_version=EMPIRICAL_PSF_PRODUCT_SCHEMA_VERSION,
):
    """Create a complete empirical-PSF product with immutable provenance."""
    image_path = tmp_path / "image.fits"
    fits.writeto(
        image_path,
        np.arange(81, dtype=float).reshape(9, 9),
    )

    config = {
        "object": {"name": "example_galaxy"},
        "data": {"image_path": str(image_path)},
        "outputs": {
            "root": str(tmp_path / "outputs"),
            "overwrite": True,
        },
    }
    resolved = resolve_config(config)
    psf = np.zeros((9, 9), dtype=float)
    psf[4, 4] = 1.0

    if schema_version == EMPIRICAL_PSF_PRODUCT_SCHEMA_VERSION:
        save_empirical_psf(
            resolved,
            psf,
            subpixel_kernels=_replicated_phases(psf),
        )
    else:
        save_empirical_psf(resolved, psf)

    candidates_path = pipeline_paths(resolved)["psf"]["candidates"]
    candidates_path.write_text(
        '[{"x": 4.0, "y": 4.0, "half_size": 4}]',
        encoding="utf-8",
    )

    validation = validate_empirical_psf(
        psf,
        centroid_tolerance_pixels=(
            empirical_psf_centroid_tolerance_pixels(resolved)
        ),
    )
    save_empirical_psf_metadata(
        resolved,
        {
            "schema_version": schema_version,
            "type": "empirical",
            "validation": validation,
            "provenance": build_empirical_psf_provenance(
                resolved
            ),
        },
    )

    return resolved, psf, image_path



def test_save_and_load_empirical_psf_roundtrip(tmp_path):
    resolved, psf, _ = _save_valid_empirical_psf_bundle(
        tmp_path
    )
    path = pipeline_paths(resolved)["psf"]["psf_fits"]

    assert path == pipeline_paths(resolved)["psf"]["psf_fits"]
    assert path.exists()

    loaded = load_empirical_psf(resolved)

    assert np.allclose(
        loaded.kernel(),
        psf,
    )
    assert loaded.has_subpixel_kernels
    assert np.array_equal(loaded.subpixel_kernels, _replicated_phases(psf))


def test_load_empirical_psf_rejects_products_built_before_ad046(tmp_path):
    """A product without sub-pixel kernels is rejected for fits (AD-046)."""
    resolved, _, _ = _save_valid_empirical_psf_bundle(
        tmp_path,
        schema_version=EMPIRICAL_PSF_PROVENANCE_SCHEMA_VERSION,
    )

    with pytest.raises(ValueError, match="predates the effective-PSF rendering"):
        load_empirical_psf(resolved)


def test_save_empirical_psf_rejects_inconsistent_subpixel_kernels(tmp_path):
    resolved, psf, _ = _save_valid_empirical_psf_bundle(tmp_path)
    kernels = _replicated_phases(psf)
    centre = (SUBPIXEL_FACTOR - 1) // 2
    kernels[centre, centre] = np.roll(psf, 1, axis=1)

    with pytest.raises(ValueError, match="zero-phase"):
        save_empirical_psf(resolved, psf, subpixel_kernels=kernels)


def test_normalize_psf_returns_unit_sum():
    psf = np.ones((3, 3))

    normalized = normalize_psf(psf)

    assert np.isclose(normalized.sum(), 1.0)


def test_normalize_psf_rejects_zero_sum():
    with pytest.raises(ValueError, match="positive and finite"):
        normalize_psf(np.zeros((3, 3)))


def test_empirical_psf_centroid_tolerance_is_resolved_explicitly():
    """The production centering gate must be present in resolved configs."""
    config = {
        "object": {"name": "example_galaxy"},
        "data": {"image_path": "data/image.fits"},
        "outputs": {"root": "outputs"},
    }

    resolved = resolve_config(config)

    assert resolved["psf"]["empirical"]["construction"][
        "centroid_tolerance_pixels"
    ] == EMPIRICAL_PSF_CENTROID_TOLERANCE_PIXELS


@pytest.mark.parametrize(
    ("psf", "message"),
    [
        (np.ones(5), "2D array"),
        (np.ones((4, 4)), "odd-sized kernel"),
        (np.ones((5, 4)), "odd-sized kernel"),
        (
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, np.nan, 0.0],
                    [0.0, 0.0, 0.0],
                ]
            ),
            "finite values",
        ),
        (
            np.array(
                [
                    [0.0, -0.1, 0.0],
                    [0.0, 1.1, 0.0],
                    [0.0, 0.0, 0.0],
                ]
            ),
            "non-negative values",
        ),
        (np.zeros((3, 3)), "positive finite flux"),
        (
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, 0.0],
                ]
            ),
            "normalized to unit sum",
        ),
    ],
)
def test_validate_empirical_psf_rejects_invalid_raw_kernel(
    psf,
    message,
):
    """Inference must not silently sanitize an invalid stored PSF."""
    with pytest.raises(ValueError, match=message):
        validate_empirical_psf(
            psf,
            centroid_tolerance_pixels=0.25,
        )


def test_validate_empirical_psf_rejects_off_center_kernel():
    """A normalized finite PSF must also satisfy the frozen centroid gate."""
    psf = np.zeros((7, 7), dtype=float)
    psf[3, 4] = 1.0

    with pytest.raises(
        ValueError,
        match="flux centroid is not centered",
    ):
        validate_empirical_psf(
            psf,
            centroid_tolerance_pixels=0.25,
        )


def test_load_empirical_psf_rejects_stale_input_fits(tmp_path):
    """PSF reuse must fail if its source observation changes byte-for-byte."""
    resolved, _, image_path = _save_valid_empirical_psf_bundle(
        tmp_path
    )
    fits.writeto(
        image_path,
        np.ones((9, 9), dtype=float),
        overwrite=True,
    )

    with pytest.raises(
        ValueError,
        match="provenance does not match",
    ):
        load_empirical_psf(resolved)


def test_load_empirical_psf_rejects_stale_candidate_catalog(tmp_path):
    """The exact vetted candidate catalog must remain bound to the PSF."""
    resolved, _, _ = _save_valid_empirical_psf_bundle(
        tmp_path
    )
    candidates_path = pipeline_paths(resolved)["psf"]["candidates"]
    candidates_path.write_text(
        '[{"x": 5.0, "y": 4.0, "half_size": 4}]',
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="provenance does not match",
    ):
        load_empirical_psf(resolved)


def test_load_empirical_psf_rejects_stale_psf_fits(tmp_path):
    """The metadata must bind the exact stored PSF FITS product."""
    resolved, _, _ = _save_valid_empirical_psf_bundle(
        tmp_path
    )
    psf_path = pipeline_paths(resolved)["psf"]["psf_fits"]

    with fits.open(psf_path, mode="update") as hdul:
        hdul[0].header["STALE"] = True

    with pytest.raises(
        ValueError,
        match="provenance does not match",
    ):
        load_empirical_psf(resolved)


def test_load_empirical_psf_rejects_changed_centroid_tolerance(tmp_path):
    """A different centering policy must invalidate an existing PSF bundle."""
    resolved, _, _ = _save_valid_empirical_psf_bundle(
        tmp_path
    )
    resolved["psf"]["empirical"]["construction"][
        "centroid_tolerance_pixels"
    ] = 0.5

    with pytest.raises(
        ValueError,
        match="validation metadata does not match",
    ):
        load_empirical_psf(resolved)


def test_load_empirical_psf_requires_metadata(tmp_path):
    """Inference must reject an empirical PSF without its sidecar."""
    resolved, _, _ = _save_valid_empirical_psf_bundle(
        tmp_path
    )
    metadata_path = pipeline_paths(resolved)["psf"]["metadata"]
    metadata_path.unlink()

    with pytest.raises(
        FileNotFoundError,
        match="provenance metadata is required",
    ):
        load_empirical_psf(resolved)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", 0),
        ("type", "gaussian"),
    ],
)
def test_load_empirical_psf_rejects_wrong_metadata_contract(
    tmp_path,
    field,
    value,
):
    """Inference must reject an unsupported metadata schema or type."""
    resolved, _, _ = _save_valid_empirical_psf_bundle(
        tmp_path
    )
    metadata_path = pipeline_paths(resolved)["psf"]["metadata"]
    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )
    metadata[field] = value
    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="schema/type is unsupported or missing",
    ):
        load_empirical_psf(resolved)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("validation", "validation metadata is missing"),
        ("provenance", "provenance metadata is missing"),
    ],
)
def test_load_empirical_psf_rejects_incomplete_metadata(
    tmp_path,
    field,
    message,
):
    """Legacy sidecars must fail closed instead of reaching inference."""
    resolved, _, _ = _save_valid_empirical_psf_bundle(
        tmp_path
    )
    metadata_path = pipeline_paths(resolved)["psf"]["metadata"]
    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )
    del metadata[field]
    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        load_empirical_psf(resolved)


def test_extract_centered_cutout_returns_expected_shape():
    image = np.arange(100).reshape(10, 10)

    cutout = extract_centered_cutout(image, x=5, y=5, half_size=2)

    assert cutout.shape == (5, 5)
    assert cutout[2, 2] == image[5, 5]


def test_extract_centered_cutout_raises_at_edge():
    image = np.zeros((10, 10))

    with pytest.raises(ValueError, match="outside the image boundaries"):
        extract_centered_cutout(image, x=1, y=1, half_size=3)


def test_subtract_outer_background_removes_border_level():
    cutout = np.ones((9, 9)) * 5
    cutout[4, 4] = 15

    corrected = subtract_outer_background(cutout, border_width=2)

    assert np.isclose(np.median(corrected[:2, :]), 0.0)
    assert np.isclose(corrected[4, 4], 10.0)


def test_stack_psf_cutouts_returns_normalized_stack():
    cutouts = []

    for amp in (1.0, 2.0, 3.0):
        cutout = np.ones((5, 5)) * 0.01
        cutout[2, 2] = amp
        cutouts.append(cutout)

    psf = stack_psf_cutouts(cutouts)

    assert psf.shape == (5, 5)
    assert np.isclose(np.sum(psf), 1.0)


def test_centroid_from_flux_recovers_peak_position():
    cutout = np.zeros((7, 7))
    cutout[2, 4] = 10.0

    x, y = centroid_from_flux(cutout)

    assert np.isclose(x, 4.0)
    assert np.isclose(y, 2.0)


def test_centroid_from_flux_rejects_empty_cutout():
    with pytest.raises(ValueError, match="non-positive flux"):
        centroid_from_flux(np.zeros((5, 5)))


def test_recenter_cutout_moves_peak_toward_center():
    cutout = np.zeros((9, 9))
    cutout[2, 6] = 10.0

    recentered = recenter_cutout(cutout)

    x, y = centroid_from_flux(recentered)

    assert np.isclose(x, 4.0, atol=0.5)
    assert np.isclose(y, 4.0, atol=0.5)


def test_save_empirical_psf_metadata(tmp_path):
    config = {
        "object": {"name": "example_galaxy"},
        "data": {"image_path": "data/image.fits"},
        "outputs": {
            "root": str(tmp_path / "outputs"),
        },
    }

    resolved = resolve_config(config)

    metadata = {
        "n_candidates_input": 2,
        "n_candidates_used": 2,
        "psf_shape": [9, 9],
        "psf_sum": 1.0,
    }

    path = save_empirical_psf_metadata(
        resolved,
        metadata,
    )

    assert path == pipeline_paths(resolved)["psf"]["metadata"]
    assert path.exists()

    with path.open("r") as f:
        loaded = json.load(f)

    assert loaded == metadata


def test_crop_center_returns_expected_shape_and_center():
    image = np.arange(100).reshape(10, 10)

    cropped = crop_center(image, half_size=2)

    assert cropped.shape == (5, 5)
    assert cropped[2, 2] == image[5, 5]


def test_crop_center_raises_if_too_large():
    image = np.zeros((5, 5))

    with pytest.raises(ValueError, match="outside the image boundaries"):
        crop_center(image, half_size=4)

def test_equivalent_gaussian_fwhm_recovers_sampled_gaussian_width():
    """Moment-based FWHM must recover the width of the pixelated Gaussian.

    The kernel of a Gaussian PSF is the Gaussian integrated over the pixels,
    whose second moment exceeds that of the Gaussian by 1/12 px^2 per axis:
    its equivalent Gaussian has the FWHM ``sqrt(fwhm**2 + 8 ln 2 / 12)``.
    """
    import numpy as np
    import pytest

    from baymorph.pipeline.psf_construction import estimate_psf_equivalent_gaussian_fwhm
    from baymorph.simulation.psf import GaussianPSF

    for nominal_fwhm in (2.5, 4.0):
        psf = GaussianPSF(fwhm=nominal_fwhm).kernel()

        equivalent_gaussian_fwhm = estimate_psf_equivalent_gaussian_fwhm(psf)

        assert equivalent_gaussian_fwhm == pytest.approx(
            np.sqrt(nominal_fwhm**2 + 8.0 * np.log(2.0) / 12.0),
            abs=0.05,
        )


def test_equivalent_gaussian_fwhm_is_invariant_to_normalization():
    """Multiplicative PSF normalization must not change the width."""
    import pytest

    from baymorph.pipeline.psf_construction import estimate_psf_equivalent_gaussian_fwhm
    from baymorph.simulation.psf import GaussianPSF

    psf = GaussianPSF(fwhm=2.5).kernel()

    reference = estimate_psf_equivalent_gaussian_fwhm(psf)
    rescaled = estimate_psf_equivalent_gaussian_fwhm(100.0 * psf)

    assert rescaled == pytest.approx(
        reference,
        rel=1.0e-12,
        abs=1.0e-12,
    )


def test_equivalent_gaussian_fwhm_rejects_invalid_inputs():
    """Invalid or degenerate PSF arrays must return ``None``."""
    import numpy as np

    from baymorph.pipeline.psf_construction import estimate_psf_equivalent_gaussian_fwhm

    assert estimate_psf_equivalent_gaussian_fwhm(np.ones(10)) is None
    assert estimate_psf_equivalent_gaussian_fwhm(np.zeros((9, 9))) is None
    assert estimate_psf_equivalent_gaussian_fwhm(
        np.full((9, 9), np.nan)
    ) is None



def test_empirical_psf_peak_snr_default_is_resolved():
    """Empirical PSF construction must use an explicit S/N quality threshold."""
    config = {
        "object": {"name": "example_galaxy"},
        "data": {"image_path": "data/image.fits"},
        "outputs": {"root": "outputs"},
    }

    resolved = resolve_config(config)

    assert (
        resolved["psf"]["empirical"]
        ["candidate_selection"]["min_peak_snr"]
        == 30.0
    )


def test_estimate_cutout_peak_snr_uses_robust_border_noise():
    """Peak S/N must be based on a robust local border-noise estimate."""
    from baymorph.pipeline.psf_construction import (
        estimate_cutout_peak_snr,
    )

    rng = np.random.default_rng(42)
    cutout = rng.normal(
        0.0,
        2.0,
        size=(25, 25),
    )
    cutout[12, 12] += 100.0

    peak_snr = estimate_cutout_peak_snr(
        cutout
    )

    assert peak_snr is not None
    assert 30.0 < peak_snr < 70.0


def test_psf_construction_rejects_low_snr_candidates(
    monkeypatch,
):
    """Construction must stack only candidates above the configured S/N."""
    from types import SimpleNamespace

    import baymorph.pipeline.psf_construction as module

    image = np.zeros(
        (31, 31),
        dtype=float,
    )
    image[10, 10] = 100.0
    image[20, 20] = 10.0

    candidates = [
        SimpleNamespace(
            label=1,
            x=10.0,
            y=10.0,
            half_size=3,
        ),
        SimpleNamespace(
            label=2,
            x=20.0,
            y=20.0,
            half_size=3,
        ),
    ]

    observation = SimpleNamespace(
        image=SimpleNamespace(
            data=image,
            region=None,
            # Stored in integers, so its zeros are data (AD-053).
            floating_point=False,
        )
    )

    monkeypatch.setattr(
        module,
        "open_configured_observation",
        lambda data, declarations=True: observation,
    )
    monkeypatch.setattr(
        module,
        "load_psf_candidates",
        lambda _: candidates,
    )
    monkeypatch.setattr(
        module,
        "estimate_cutout_peak_snr",
        lambda cutout: float(
            np.max(
                cutout
            )
        ),
    )
    monkeypatch.setattr(
        module,
        "observation_metadata_dict",
        lambda _: {},
    )
    monkeypatch.setattr(
        module,
        "save_empirical_psf_diagnostics",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        module,
        "save_empirical_psf",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        module,
        "build_empirical_psf_provenance",
        lambda *_: {
            "schema_version": 1,
            "input_fits": {"sha256": "input"},
            "candidate_catalog": {"sha256": "candidates"},
            "psf_fits": {"sha256": "psf"},
            "empirical_config_sha256": "config",
        },
    )

    captured = {}

    def fake_build(image, used, labels, settings, no_data=None):
        captured["n_used"] = len(used)
        psf = np.zeros(
            (7, 7),
            dtype=float,
        )
        psf[3, 3] = 1.0
        return SimpleNamespace(
            native=psf,
            subpixel_kernels=_replicated_phases(psf),
            wing_profile={"radius": [], "value": [], "error": []},
            stars=[{"label": candidate["label"]} for candidate in used],
            windows=[psf],
            dropped=[],
        )

    def fake_save_metadata(
        config,
        metadata,
    ):
        captured["metadata"] = metadata

    monkeypatch.setattr(
        module,
        "build_empirical_psf",
        fake_build,
    )
    monkeypatch.setattr(
        module,
        "detect_real_fits_sources",
        lambda image, **kwargs: SimpleNamespace(segmentation=None),
    )
    monkeypatch.setattr(
        module,
        "save_empirical_psf_metadata",
        fake_save_metadata,
    )

    config = {
        "data": {
            "image_path": "unused.fits",
        },
        "psf": {
            "empirical": {
                "candidate_selection": {
                    "min_peak_snr": 30.0,
                    # The mocked candidates were not screened for point
                    # sources, so they have no screen record.
                    "point_source_screen": "none",
                },
            },
        },
    }

    module.run_psf_construction_from_config(
        config
    )

    assert captured["n_used"] == 1

    metadata = captured[
        "metadata"
    ]

    assert metadata[
        "n_candidates_input"
    ] == 2
    assert metadata[
        "n_candidates_used"
    ] == 1
    assert metadata[
        "n_candidates_rejected_snr"
    ] == 1
    assert metadata[
        "used_candidates"
    ][0]["label"] == 1
    assert metadata[
        "rejected_candidates"
    ][0]["label"] == 2
    assert metadata[
        "rejected_candidates"
    ][0]["reason"] == (
        "peak_snr_below_threshold"
    )
    assert metadata["type"] == "empirical"
    assert metadata["schema_version"] == EMPIRICAL_PSF_PRODUCT_SCHEMA_VERSION
    assert metadata["builder"]["decision"] == "AD-046"
    assert metadata["validation"][
        "centroid_offset_pixels"
    ] == pytest.approx(0.0)
    assert metadata["provenance"][
        "empirical_config_sha256"
    ] == "config"


def test_the_metadata_lists_the_stars_the_builder_left_out(monkeypatch):
    """A star that the builder cannot cut is listed, in whole-image pixels.

    The image is a working region whose origin is (100, 200) in the whole
    image; the builder, given the positions in the region, leaves out the
    second star by its cut ``window_off_image``. The metadata lists it under
    ``dropped_stars`` at its position in the whole image, with its cut and
    reason, its warnings name it, and a ``UserWarning`` does too.
    """
    from types import SimpleNamespace

    import baymorph.pipeline.psf_construction as module

    image = np.zeros((31, 31), dtype=float)
    image[10, 10] = 100.0
    image[20, 20] = 100.0
    candidates = [
        SimpleNamespace(label=1, x=110.0, y=210.0, half_size=3),
        SimpleNamespace(label=2, x=120.0, y=220.0, half_size=3),
    ]
    region = SimpleNamespace(xmin=100, ymin=200)
    observation = SimpleNamespace(
        image=SimpleNamespace(data=image, region=region, floating_point=False)
    )
    captured = {}

    def fake_build(image, used, labels, settings, no_data=None):
        captured["used"] = used
        psf = np.zeros((7, 7), dtype=float)
        psf[3, 3] = 1.0
        kept, left = used

        return SimpleNamespace(
            native=psf,
            subpixel_kernels=_replicated_phases(psf),
            wing_profile={"radius": [], "value": [], "error": []},
            stars=[
                {
                    "label": kept["label"],
                    "x": kept["x"],
                    "y": kept["y"],
                    "centroid_x": kept["x"],
                    "centroid_y": kept["y"],
                }
            ],
            windows=[psf],
            dropped=[
                {
                    "label": left["label"],
                    "x": left["x"],
                    "y": left["y"],
                    "half_size": 3,
                    "cut": "window_off_image",
                    "reason": "its window, one pixel beyond its cutout, leaves "
                    "the image",
                }
            ],
        )

    patches = {
        "open_configured_observation": lambda data, declarations=True: observation,
        "load_psf_candidates": lambda _: candidates,
        "estimate_cutout_peak_snr": lambda cutout: float(np.max(cutout)),
        "observation_metadata_dict": lambda _: {},
        "save_empirical_psf_diagnostics": lambda *args, **kwargs: None,
        "save_empirical_psf": lambda *args, **kwargs: None,
        "build_empirical_psf_provenance": lambda *_: {"empirical_config_sha256": "c"},
        "build_empirical_psf": fake_build,
        "detect_real_fits_sources": lambda image, **kwargs: SimpleNamespace(
            segmentation=None
        ),
        "save_empirical_psf_metadata": lambda config, metadata: captured.update(
            metadata=metadata
        ),
    }

    for name, value in patches.items():
        monkeypatch.setattr(module, name, value)

    config = {
        "data": {"image_path": "unused.fits"},
        "psf": {
            "empirical": {
                "candidate_selection": {
                    "min_peak_snr": 30.0,
                    "point_source_screen": "none",
                },
            },
        },
    }

    with pytest.warns(UserWarning, match="label 2, window_off_image"):
        module.run_psf_construction_from_config(config)

    metadata = captured["metadata"]

    assert [(star["x"], star["y"]) for star in captured["used"]] == [
        (10.0, 10.0),
        (20.0, 20.0),
    ]
    assert metadata["dropped_stars"] == [
        {
            "label": 2,
            "x": 120.0,
            "y": 220.0,
            "half_size": 3,
            "cut": "window_off_image",
            "reason": "its window, one pixel beyond its cutout, leaves the image",
        }
    ]
    assert metadata["n_candidates_used"] == 1
    assert len(metadata["used_candidates"]) == 2
    assert any("label 2, window_off_image" in text for text in metadata["warnings"])
    assert metadata["schema_version"] == EMPIRICAL_PSF_PRODUCT_SCHEMA_VERSION == 2


def test_psf_construction_fails_when_all_candidates_fail_snr(
    monkeypatch,
):
    """Construction must fail rather than create a PSF from invalid candidates."""
    from types import SimpleNamespace

    import baymorph.pipeline.psf_construction as module

    observation = SimpleNamespace(
        image=SimpleNamespace(
            data=np.ones(
                (21, 21),
                dtype=float,
            ),
            region=None,
            floating_point=True,
        )
    )

    candidate = SimpleNamespace(
        label=1,
        x=10.0,
        y=10.0,
        half_size=3,
    )

    monkeypatch.setattr(
        module,
        "open_configured_observation",
        lambda data, declarations=True: observation,
    )
    monkeypatch.setattr(
        module,
        "load_psf_candidates",
        lambda _: [candidate],
    )
    monkeypatch.setattr(
        module,
        "estimate_cutout_peak_snr",
        lambda cutout: 5.0,
    )

    config = {
        "data": {
            "image_path": "unused.fits",
        },
        "psf": {
            "empirical": {
                "candidate_selection": {
                    "min_peak_snr": 30.0,
                    # The mocked candidates were not screened for point
                    # sources, so they have no screen record.
                    "point_source_screen": "none",
                },
            },
        },
    }

    with pytest.raises(
        ValueError,
        match="No PSF candidates satisfy min_peak_snr=30",
    ):
        module.run_psf_construction_from_config(
            config
        )


def test_psf_core_fwhm_recovers_sampled_gaussian_width():
    """Sub-pixel core FWHM must recover sampled Gaussian widths."""
    from baymorph.pipeline.psf_construction import (
        estimate_psf_core_fwhm,
    )
    from baymorph.simulation.psf import GaussianPSF

    for nominal_fwhm in (
        2.5,
        4.0,
    ):
        psf = GaussianPSF(
            fwhm=nominal_fwhm
        ).kernel()

        core_fwhm = estimate_psf_core_fwhm(
            psf
        )

        # The half maximum of the Gaussian integrated over the pixels:
        # 2.5938 px for 2.5 px and 4.0581 px for 4 px.
        expected = {2.5: 2.5938, 4.0: 4.0581}[nominal_fwhm]

        assert core_fwhm == pytest.approx(
            expected,
            abs=0.05,
        )


def test_psf_core_fwhm_is_invariant_to_normalization():
    """Multiplicative normalization must not change the core FWHM."""
    from baymorph.pipeline.psf_construction import (
        estimate_psf_core_fwhm,
    )
    from baymorph.simulation.psf import GaussianPSF

    psf = GaussianPSF(
        fwhm=3.5
    ).kernel()

    reference = estimate_psf_core_fwhm(
        psf
    )

    rescaled = estimate_psf_core_fwhm(
        100.0 * psf
    )

    assert rescaled == pytest.approx(
        reference,
        rel=1.0e-12,
        abs=1.0e-12,
    )


def test_psf_core_fwhm_rejects_invalid_inputs():
    """Invalid or degenerate PSF arrays must not produce a core width."""
    from baymorph.pipeline.psf_construction import (
        estimate_psf_core_fwhm,
    )

    assert estimate_psf_core_fwhm(
        np.ones(10)
    ) is None

    assert estimate_psf_core_fwhm(
        np.zeros((9, 9))
    ) is None

    assert estimate_psf_core_fwhm(
        np.full(
            (9, 9),
            np.nan,
        )
    ) is None


def test_psf_core_fwhm_validates_sampling_parameters():
    """Core-FWHM sampling controls must reject invalid values."""
    from baymorph.pipeline.psf_construction import (
        estimate_psf_core_fwhm,
    )

    psf = np.ones(
        (9, 9)
    )

    with pytest.raises(
        ValueError,
        match="radial_step must be positive",
    ):
        estimate_psf_core_fwhm(
            psf,
            radial_step=0.0,
        )

    with pytest.raises(
        ValueError,
        match="n_angles must be at least 8",
    ):
        estimate_psf_core_fwhm(
            psf,
            n_angles=4,
        )


# The psf.empirical section of an accepted ground-based r-band run, copied
# from its resolved configuration; no data are read.
GROUND_EMPIRICAL = {
    "candidate_selection": {
        "auto": True,
        "edge_margin": 30,
        "galaxy_exclusion_box": None,
        "isolation_margin": 2,
        "max_area": 800,
        "max_eccentricity": 0.8,
        "max_elongation": 2.5,
        "max_half_size": 30,
        "max_peak": 20000.0,
        "min_area": 10,
        "min_half_size": 12,
        "min_peak": 20,
        "min_peak_snr": 30.0,
        "sigma_factor": 4.0,
        "size_margin": 4,
        "target_n_candidates": 30,
    },
    "construction": {
        "centroid_tolerance_pixels": 0.05,
        "mask_growth_pixels": 5,
        "sky_inner_radius": 80.0,
        "sky_outer_radius": 160.0,
        "support_half_size": 64,
    },
}


def _ground_provenance_config(tmp_path, screen):
    """Return a configuration with the ground-based settings and PSF files."""
    image = tmp_path / "image.fits"

    if not image.exists():
        fits.writeto(image, np.zeros((8, 8)))

    empirical = json.loads(json.dumps(GROUND_EMPIRICAL))
    empirical["candidate_selection"]["point_source_screen"] = screen
    config = resolve_config(
        {
            "object": {"name": "ground"},
            "data": {"image_path": str(image)},
            "psf": {"empirical": empirical},
            "outputs": {"root": str(tmp_path / "runs")},
        }
    )
    paths = pipeline_paths(config)["psf"]
    paths["dir"].mkdir(parents=True, exist_ok=True)

    for name in ("candidates", "psf_fits"):
        if not paths[name].exists():
            paths[name].write_bytes(b"product")

    return config


def test_the_neutral_screen_keeps_the_identity_of_accepted_psfs(tmp_path):
    """Under none the PSF digest is that of earlier releases."""
    neutral = build_empirical_psf_provenance(
        _ground_provenance_config(tmp_path, "none")
    )
    screened = build_empirical_psf_provenance(
        _ground_provenance_config(tmp_path, "size_sequence_v1")
    )

    assert neutral["empirical_config_sha256"] == (
        "18ff40364e008139ecc208dbe084214f011b0ced6b85f58d432c19c4b8756bf7"
    )
    assert "point_source_screen" not in neutral
    assert screened["empirical_config_sha256"] != neutral["empirical_config_sha256"]
    assert screened["point_source_screen"]["rule"] == "size_sequence_v1"


def test_a_psf_of_one_screen_is_refused_under_the_other(tmp_path):
    """A PSF without the marker, or with it, binds its own rule only."""
    from baymorph.pipeline.psf_construction import validate_empirical_psf_provenance

    neutral = _ground_provenance_config(tmp_path, "none")
    screened = _ground_provenance_config(tmp_path, "size_sequence_v1")
    unmarked = {"provenance": build_empirical_psf_provenance(neutral)}
    marked = {"provenance": build_empirical_psf_provenance(screened)}

    validate_empirical_psf_provenance(neutral, unmarked)
    validate_empirical_psf_provenance(screened, marked)

    with pytest.raises(PointSourceScreenChangeError) as error:
        validate_empirical_psf_provenance(screened, unmarked)

    # Only the screen differs: the refusal names the declaration that reuses
    # the PSF, and never asks to rebuild an accepted PSF in place.
    assert "selected without the point-source screen" in str(error.value)
    assert "point_source_screen: none to reuse them unchanged" in str(error.value)
    assert "overwrite" not in str(error.value)
    assert "rebuild" not in str(error.value)

    with pytest.raises(PointSourceScreenChangeError, match="size_sequence_v1 to"):
        validate_empirical_psf_provenance(neutral, marked)


def test_a_psf_of_other_inputs_names_the_screen_among_the_differences(tmp_path):
    """When more than the screen differs, the usual refusal names it too."""
    from baymorph.pipeline.psf_construction import validate_empirical_psf_provenance

    neutral = _ground_provenance_config(tmp_path, "none")
    screened = _ground_provenance_config(tmp_path, "size_sequence_v1")
    recorded = build_empirical_psf_provenance(neutral)
    recorded["input_fits"] = {**recorded["input_fits"], "sha256": "0" * 64}

    with pytest.raises(ValueError) as error:
        validate_empirical_psf_provenance(screened, {"provenance": recorded})

    assert not isinstance(error.value, PointSourceScreenChangeError)
    assert "Mismatched fields: empirical_config_sha256, input_fits" in str(
        error.value
    )
    assert "also selected with no point-source screen" in str(error.value)


def test_the_metadata_of_a_screened_psf_summarizes_its_screen(monkeypatch):
    """psf_metadata.json carries the rule, its digest and the counts."""
    from types import SimpleNamespace

    import baymorph.pipeline.psf_construction as module

    image = np.zeros((31, 31), dtype=float)
    image[10, 10] = 100.0
    candidates = [SimpleNamespace(label=1, x=10.0, y=10.0, half_size=3)]
    observation = SimpleNamespace(
        image=SimpleNamespace(data=image, region=None, floating_point=False)
    )
    record = {
        "n_pool": 41,
        "n_members": 9,
        "n_kept": 9,
        "sequence": {"size_pix": 1.33, "tau_hat": 0.004},
    }
    checked = []
    captured = {}

    def fake_build(image, used, labels, settings, no_data=None):
        psf = np.zeros((7, 7), dtype=float)
        psf[3, 3] = 1.0

        return SimpleNamespace(
            native=psf,
            subpixel_kernels=_replicated_phases(psf),
            wing_profile={"radius": [], "value": [], "error": []},
            stars=[{"label": candidate["label"]} for candidate in used],
            windows=[psf],
            dropped=[],
        )

    patches = {
        "open_configured_observation": lambda data, declarations=True: observation,
        "load_psf_candidates": lambda _: candidates,
        "load_psf_candidate_screen": lambda _: record,
        "validate_psf_candidate_screen": lambda r, c: checked.append((r, c)),
        "estimate_cutout_peak_snr": lambda cutout: float(np.max(cutout)),
        "observation_metadata_dict": lambda _: {},
        "save_empirical_psf_diagnostics": lambda *args, **kwargs: None,
        "save_empirical_psf": lambda *args, **kwargs: None,
        "build_empirical_psf_provenance": lambda *_: {"empirical_config_sha256": "c"},
        "build_empirical_psf": fake_build,
        "detect_real_fits_sources": lambda image, **kwargs: SimpleNamespace(
            segmentation=None
        ),
        "save_empirical_psf_metadata": lambda config, metadata: captured.update(
            metadata=metadata
        ),
    }

    for name, value in patches.items():
        monkeypatch.setattr(module, name, value)

    config = {
        "data": {"image_path": "unused.fits"},
        "psf": {
            "empirical": {
                "candidate_selection": {
                    "min_peak_snr": 30.0,
                    "point_source_screen": "size_sequence_v1",
                }
            }
        },
    }

    module.run_psf_construction_from_config(config)

    assert checked == [(record, candidates)]
    assert captured["metadata"]["point_source_screen"] == {
        "rule": "size_sequence_v1",
        "constants_sha256": SIZE_SEQUENCE_V1_SHA256,
        "n_pool": 41,
        "n_members": 9,
        "n_kept": 9,
        "sequence_size_pix": 1.33,
    }


def test_construction_of_screened_candidates_needs_their_record(tmp_path):
    """Without the record of their screen, screened stars build no PSF."""
    import baymorph.pipeline.psf_construction as module

    config = _ground_provenance_config(tmp_path, "size_sequence_v1")
    pipeline_paths(config)["psf"]["candidates"].write_text(
        json.dumps([{"x": 4.0, "y": 4.0, "half_size": 3}])
    )

    with pytest.raises(ValueError, match="psf_candidate_screen.json is missing"):
        module.run_psf_construction_from_config(config)
