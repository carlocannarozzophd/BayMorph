"""The inputs of a fit, read from the stored products of the new preparation.

One chain of the stages runs once for the module, on a synthetic image of an
exponential galaxy written to FITS, with a PSF from a file of a Gaussian, and
saves its products; each test works on a copy of that project. The variants
that a test needs, a product of another sky or a gain stage in another state,
are written into the copy as products whose records differ. The tests check:

- that the fit receives exactly what the stages made, bit for bit;
- that a product altered, missing, of another chain or of another version,
  and a configuration that does not describe the products, are refused before
  the fit;
- that saving the products writes nothing when one of them is refused;
- the likelihood that the fit builds: the order of its factorization, the
  gain of the gain stage, the strict ``fit.likelihood`` section, and the
  calibration that the widths of a large-scale sky field take.
"""

from __future__ import annotations

import dataclasses
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from scipy.special import gammaincinv

from baymorph.analysis.sky_field import _require_field_separated
from baymorph.core.correlated_noise import CorrelatedGaussianNoiseCalibration
from baymorph.likelihood import make_likelihood
from baymorph.pipeline.vecchia_factorization import PRODUCTION_VECCHIA_NEIGHBORS
from baymorph.preparation import fit_inputs as adapter
from baymorph.preparation.cutout import resolve_cutout
from baymorph.preparation.gain import measure_gain
from baymorph.preparation.masks import excluded_pixels, fitting_mask
from baymorph.preparation.noise import measure_noise
from baymorph.preparation.opening import forget_kept_headers, open_image
from baymorph.preparation.profile import Ellipse
from baymorph.preparation.psf import PSFFile, psf_from_file
from baymorph.preparation.schema import describe_keys
from baymorph.preparation.sky import measure_sky
from baymorph.preparation.store import ProductError, ProductStore, StageProduct
from baymorph.preparation.target import resolve_target

SHAPE = (401, 401)
"""Shape of the synthetic image."""

CENTRE = (200.3, 199.8)
"""The centre of the galaxy and the target position."""

PIXEL_SCALE = 0.2
"""The declared pixel scale, in arcsec per pixel."""

OVERSAMPLING = 3
"""Samples per pixel of the file of the PSF."""

CONFIG = {
    "object": {"name": "galaxy"},
    "data": {
        "image_path": "galaxy.fits",
        "pixel_scale": PIXEL_SCALE,
        "target_position": {"x": CENTRE[0], "y": CENTRE[1]},
    },
    "outputs": {"root": "runs"},
}
"""The configuration that describes the products of the chain."""


def _galaxy() -> np.ndarray:
    """Return an exponential galaxy on a sky of level 100 and unit noise."""
    radius, _ = Ellipse(x0=CENTRE[0], y0=CENTRE[1], q=0.8, theta=0.4).coordinates(SHAPE)
    b = gammaincinv(2.0, 0.5)
    light = 15.0 * np.exp(-b * (radius / 6.0 - 1.0))

    return 100.0 + light + np.random.default_rng(1).normal(0.0, 1.0, SHAPE)


def _psf_file(folder: Path, psf_reference) -> Path:
    """Write the file of a Gaussian PSF of 2.5 px, three samples per pixel."""
    side = 2 * math.ceil(6.5 * OVERSAMPLING) + 1
    values = psf_reference.samples(
        psf_reference.gaussian(2.5),
        step=1.0 / OVERSAMPLING,
        size=side,
        shifts=[(0.0, 0.0)],
        aliases=0,
        period=64 * OVERSAMPLING,
    )[0]
    path = folder / "psf.fits"
    fits.PrimaryHDU(np.clip(values, 0.0, None)).writeto(path)

    return path


@pytest.fixture(scope="module")
def chain(tmp_path_factory, psf_reference):
    """Run the stages once on the synthetic image and save their products."""
    forget_kept_headers()
    root = tmp_path_factory.mktemp("chain")
    fits.PrimaryHDU(_galaxy().astype(np.float32)).writeto(root / "galaxy.fits")
    _psf_file(root, psf_reference)
    opened = open_image("galaxy.fits", project_root=root, pixel_scale=PIXEL_SCALE)
    target = resolve_target(opened, CONFIG["data"]["target_position"])
    cutout = resolve_cutout(opened, target, mode="auto")
    excluded = excluded_pixels(opened, cutout)
    sky = measure_sky(opened, cutout, excluded)
    mask = fitting_mask(cutout, excluded, sky)
    noise = measure_noise(
        opened, cutout, excluded, sky, mask, replicas=39, order_replicas=1
    )
    gain = measure_gain(
        opened,
        cutout,
        excluded,
        sky,
        noise,
        declaration={"gain": 2.0, "reason": "the gain of the synthetic image"},
    )
    declarations = PSFFile(
        path="psf.fits",
        hdu=0,
        pixel_response="none",
        sampling="point",
        oversampling=OVERSAMPLING,
        normalisation="total",
        centre=None,
        rotation=0,
        flip=False,
        provenance={"model": "a Gaussian of 2.5 px", "maker": "the tests"},
        position=CENTRE,
        wings="file",
        pixel_scale=PIXEL_SCALE / OVERSAMPLING,
        pixel_scale_source="the tests",
        accept_outside_domain=True,
    )
    psf = psf_from_file(
        declarations,
        project_root=root,
        image_pixel_scale=PIXEL_SCALE,
        resampling="native",
        support=41,
        target_position=CENTRE,
    )
    stages = SimpleNamespace(
        opened=opened,
        target=target,
        cutout=cutout,
        excluded=excluded,
        sky=sky,
        mask=mask,
        noise=noise,
        gain=gain,
        psf=psf,
    )
    store = adapter.preparation_store(CONFIG, project_root=root)
    actions = adapter.save_preparation(store, **vars(stages))
    forget_kept_headers()

    return SimpleNamespace(root=root, stages=stages, actions=actions)


@pytest.fixture
def project(chain, tmp_path) -> Path:
    """Return a copy of the project of the chain, for one test."""
    forget_kept_headers()
    copy = tmp_path / "project"
    shutil.copytree(chain.root, copy)

    yield copy

    forget_kept_headers()


def _store(project: Path) -> ProductStore:
    return adapter.preparation_store(CONFIG, project_root=project)


def _rewrite(project: Path, stage: str, change) -> None:
    """Replace one stored product by one whose record ``change`` edits."""
    store = _store(project)
    product = store.load(stage)
    record = _thawed(product.record)
    arrays = {name: np.array(value) for name, value in product.arrays.items()}
    change(record, arrays)
    store.save(
        StageProduct(
            stage=product.stage,
            version=product.version,
            identity=product.identity,
            record=record,
            arrays=arrays,
            images={name: np.array(value) for name, value in product.images.items()},
        ),
        overwrite=True,
    )


def _thawed(value):
    """Return a mutable deep copy of a read-only record."""
    if isinstance(value, dict) or hasattr(value, "items"):
        return {key: _thawed(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_thawed(item) for item in value]

    return value


# --- What the fit receives ------------------------------------------------------


def test_the_inputs_are_the_products_of_the_stages_bit_for_bit(chain, project):
    # Independent answer: the results of the stage functions themselves, held
    # in memory by the chain; tolerance zero.
    stages = chain.stages
    inputs = adapter.load_fit_inputs(CONFIG, project_root=project)
    rows, columns = stages.mask.slices
    bounds = stages.cutout.bounds
    peak = stages.cutout.selection.segment.peak

    assert chain.actions == {stage: "written" for stage in adapter.FIT_STAGES}
    assert np.array_equal(
        inputs.data, stages.opened.pixels[rows, columns] - stages.sky.level
    )
    assert np.array_equal(inputs.fitting_mask, stages.mask.pixels)
    assert np.array_equal(inputs.noise, np.full(stages.mask.shape, stages.sky.scale))
    assert np.array_equal(inputs.correlation_kernel, stages.noise.kernel)
    assert np.array_equal(inputs.target_segment, stages.mask.target_segment)
    assert np.array_equal(inputs.image_psf.cube, stages.psf.cube)
    assert np.array_equal(inputs.psf.kernel_array, stages.psf.native)
    assert dict(inputs.cutout_bounds) == bounds
    assert inputs.references == {
        "target_x": CENTRE[0] - bounds["xmin"],
        "target_y": CENTRE[1] - bounds["ymin"],
    }
    assert inputs.centre == (peak[0] - bounds["xmin"], peak[1] - bounds["ymin"])
    assert np.array_equal(
        inputs.sky_square, stages.opened.pixels[stages.sky.box.slices]
    )
    assert np.array_equal(inputs.sky_region, stages.sky.region)
    assert inputs.gain["value"] == stages.gain.value == 2.0
    assert inputs.gain["state"] == "declared"
    assert inputs.identities == {
        stage: getattr(stages, name).identity
        for stage, name in zip(
            adapter.FIT_STAGES,
            ("opened", "target", "cutout", "excluded", "sky", "mask", "noise", "gain"),
        )
    } | {"psf": stages.psf.identity}
    assert inputs.provenance["psf"]["bound"] == adapter.BOUND_BY_SCALE_AND_TARGET
    assert all(len(digest) == 64 for digest in inputs.manifests.values())
    for array in (inputs.data, inputs.fitting_mask, inputs.noise, inputs.sky_square):
        assert not array.flags.writeable

    # The noise stage chose 24 neighbours here, and the domain of its
    # diagnostic of the order, a square of 128 px, holds the whole cutout: the
    # factorization of the fit is the one the stage built.
    section, state = adapter.fit_likelihood(inputs)
    order = stages.noise.record["order"]

    assert order["chosen"] == 24
    assert order["domain"]["valid_pixels"] == int((~stages.mask.pixels).sum())
    assert (
        state.metadata["vecchia_correlation_logdet"]
        == (order["factorization"]["correlation_logdet"])
    )
    assert (
        state.metadata["vecchia_factorization_valid_mask_sha256"]
        == (order["factorization"]["valid_mask_sha256"])
    )


def test_saving_the_same_products_again_keeps_them(chain, project):
    actions = adapter.save_preparation(_store(project), **vars(chain.stages))

    assert actions == {stage: "kept" for stage in adapter.FIT_STAGES}


# --- Refusals ---------------------------------------------------------------------


@pytest.mark.parametrize("stage", adapter.FIT_STAGES)
def test_a_changed_byte_of_any_product_is_refused(project, stage):
    directory = _store(project).stage_dir(stage)
    target = next(
        path
        for path in sorted(directory.iterdir())
        if path.name not in ("COMPLETE.json", "MANIFEST.json")
    )
    payload = bytearray(target.read_bytes())
    payload[-2] ^= 0x01
    target.write_bytes(bytes(payload))

    with pytest.raises((ProductError, ValueError)):
        adapter.load_fit_inputs(CONFIG, project_root=project)


def test_a_missing_product_is_refused_naming_it(project):
    shutil.rmtree(_store(project).stage_dir("gain"))

    with pytest.raises(FileNotFoundError, match="no gain product"):
        adapter.load_fit_inputs(CONFIG, project_root=project)


def test_a_product_of_another_version_is_refused(project):
    store = _store(project)
    product = store.load("sky")
    store.save(
        StageProduct(
            stage="sky",
            version=product.version + 1,
            identity=product.identity,
            record=_thawed(product.record),
            arrays=dict(product.arrays),
        ),
        overwrite=True,
    )

    with pytest.raises(ValueError, match="version"):
        adapter.load_fit_inputs(CONFIG, project_root=project)


@pytest.mark.parametrize(
    ("stage", "key"),
    [
        ("cutout", "target_identity"),
        ("excluded_pixels", "cutout_identity"),
        ("sky", "excluded_identity"),
        ("fitting_mask", "sky_identity"),
        ("noise", "mask_identity"),
        ("gain", "noise_identity"),
    ],
)
def test_products_of_another_chain_are_refused(project, stage, key):
    def change(record, arrays):
        record[key] = "0" * 64

    _rewrite(project, stage, change)

    with pytest.raises(ValueError, match="do not belong together"):
        adapter.load_fit_inputs(CONFIG, project_root=project)


def test_the_sky_scale_must_be_the_same_in_every_record(project):
    def change(record, arrays):
        record["sky_scale"] = record["sky_scale"] * (1.0 + 1.0e-15) + 1.0e-12

    _rewrite(project, "noise", change)

    with pytest.raises(ValueError, match="sky scale differs"):
        adapter.load_fit_inputs(CONFIG, project_root=project)


@pytest.mark.parametrize(
    ("section", "key", "value", "words"),
    [
        ("data", "pixel_scale", 0.21, "not the image of the products"),
        ("data", "target_position", {"x": 201.0, "y": 199.8}, "not the target"),
        ("data", "cutout", {"mode": "fixed", "size": 101}, "data.cutout.mode"),
        ("data", "cutout", {"initial_factor": 4.0}, "data.cutout.initial_factor"),
        ("preparation", "detection", {"n_sigma": 2.5}, "n_sigma"),
        ("preparation", "noise", {"sky_correlation": "field_separated"}, "leave"),
        ("preparation", "masking", {"contaminant_growth_pixels": 10}, "growth"),
        (
            "psf",
            "empirical",
            {"candidate_selection": {"min_area": 12}},
            "psf.empirical",
        ),
    ],
)
def test_a_configuration_that_does_not_describe_the_products_is_refused(
    project, section, key, value, words
):
    config = {name: dict(part) for name, part in CONFIG.items()}
    config.setdefault(section, {})[key] = value

    with pytest.raises(ValueError, match=words):
        adapter.load_fit_inputs(config, project_root=project)


def test_every_key_of_the_configuration_has_a_rule_of_agreement():
    for row in describe_keys():
        key = row["key"]

        assert key in adapter.AGREEMENT or (
            key.split(".", 1)[0] in adapter.DEFAULT_ONLY_SECTIONS
        ), key


def test_a_refused_save_writes_nothing(chain, tmp_path):
    forget_kept_headers()
    store = ProductStore(tmp_path / "store")
    sky = chain.stages.sky
    store.save(
        StageProduct(
            stage="sky",
            version=1,
            identity="1" * 64,
            record={"other": True},
        )
    )

    with pytest.raises(FileExistsError, match="Nothing was written"):
        adapter.save_preparation(store, **vars(chain.stages))

    assert sorted(path.name for path in store.root.iterdir()) == ["sky"]
    assert store.load("sky").identity == "1" * 64 != sky.identity


def test_results_of_the_wrong_kind_or_of_another_chain_are_not_saved(chain, tmp_path):
    stages = dict(vars(chain.stages))
    stages["gain"] = SimpleNamespace(**vars(chain.stages.gain))

    with pytest.raises(TypeError, match="Gain"):
        adapter.save_preparation(ProductStore(tmp_path / "store"), **stages)

    record = _thawed(chain.stages.gain.record)
    record["noise_identity"] = "4" * 64
    stages["gain"] = dataclasses.replace(chain.stages.gain, record=record)

    with pytest.raises(ValueError, match="do not belong together"):
        adapter.save_preparation(ProductStore(tmp_path / "store"), **stages)

    assert not (tmp_path / "store").exists()


# --- The likelihood --------------------------------------------------------------


def test_the_fit_builds_its_order_whatever_the_stage_chose(project):
    # Independent answer: the order of the fit path that the noise stage
    # records in its rule.
    def change(record, arrays):
        record["order"]["chosen"] = 48

    _rewrite(project, "noise", change)
    inputs = adapter.load_fit_inputs(CONFIG, project_root=project)
    noise = _store(project).load("noise").record
    section, state = adapter.fit_likelihood(inputs)

    assert inputs.vecchia_order_chosen == 48
    assert adapter.fit_vecchia_order(inputs) == PRODUCTION_VECCHIA_NEIGHBORS == 24
    assert noise["settings"]["rule"]["fit_path_neighbors"] == 24
    assert section["factorization"] == {"type": "nearest_neighbor", "max_neighbors": 24}
    assert state.metadata["vecchia_max_neighbors"] == 24
    assert state.metadata["vecchia_order_chosen"] == 48
    assert state.vecchia_factorization.max_neighbors == 24


def test_the_gain_reaches_the_likelihood_as_the_gain_stage_decided(project):
    inputs = adapter.load_fit_inputs(CONFIG, project_root=project)
    section, state = adapter.fit_likelihood(inputs)
    likelihood = make_likelihood(
        section,
        data=inputs.data,
        noise=state.noise,
        mask=inputs.fitting_mask,
        correlation_kernel=state.correlation_kernel,
        vecchia_factorization=state.vecchia_factorization,
        effective_gain=state.effective_gain,
    )

    assert section["effective_gain"] == {"source": "declared", "gain": 2.0}
    assert state.effective_gain.value == likelihood.effective_gain == 2.0
    assert state.metadata["effective_gain_origin"]["state"] == "declared"
    assert state.metadata["normalization_complete"] is True

    def absent(record, arrays):
        record["state"], record["value"], record["route"] = "absent", None, None

    _rewrite(project, "gain", absent)
    section, state = adapter.fit_likelihood(
        adapter.load_fit_inputs(CONFIG, project_root=project)
    )

    assert section["effective_gain"] == {"source": "absent"}
    assert state.effective_gain.source == "absent"
    assert state.effective_gain.value is None

    def unsettled(record, arrays):
        record["state"] = "declaration_required"

    _rewrite(project, "gain", unsettled)

    with pytest.raises(ValueError, match="holds no decision"):
        adapter.load_fit_inputs(CONFIG, project_root=project)


@pytest.mark.parametrize(
    ("likelihood", "words"),
    [
        ({"effective_gain": {"source": "declared", "gain": 2.0}}, "gain stage"),
        ({"type": "gaussian"}, "correlated_gaussian"),
        ({"include_normalization": False}, "complete normalization"),
        (
            {"factorization": {"type": "nearest_neighbor", "max_neighbors": 48}},
            "24 neighbours",
        ),
        ({"factorization": {"type": "exact"}}, "nearest_neighbor"),
        ({"noise": 1.0}, "does not read"),
    ],
)
def test_the_likelihood_section_holds_only_what_the_fit_reads(
    project, likelihood, words
):
    inputs = adapter.load_fit_inputs(CONFIG, project_root=project)

    with pytest.raises(ValueError, match=words):
        adapter.fit_likelihood(inputs, likelihood)


def test_the_field_calibration_is_that_of_the_field_separated_kernel(project):
    inputs = adapter.load_fit_inputs(CONFIG, project_root=project)

    with pytest.raises(ValueError, match="hold only for the field-separated"):
        adapter.field_calibration(inputs)

    def separated(record, arrays):
        record["kernel"]["estimator"] = "field_separated"
        record["kernel"]["field_widths_mandatory"] = True
        record["kernel"]["trigger"] = ["plateau"]
        arrays["kernel"] = arrays["kernel_field_separated"]

    _rewrite(project, "noise", separated)
    inputs = adapter.load_fit_inputs(CONFIG, project_root=project)
    section, state = adapter.fit_likelihood(inputs)
    likelihood = make_likelihood(
        section,
        data=inputs.data,
        noise=state.noise,
        mask=inputs.fitting_mask,
        correlation_kernel=state.correlation_kernel,
        vecchia_factorization=state.vecchia_factorization,
        effective_gain=state.effective_gain,
    )
    calibration = adapter.field_calibration(inputs)

    assert inputs.field_widths_mandatory
    _require_field_separated(likelihood, calibration)

    autocovariance = CorrelatedGaussianNoiseCalibration(
        correlation_kernel=np.array(inputs.correlation_kernel),
        metadata=dict(
            _store(project)
            .load("noise")
            .record["calibrations"]["autocovariance"]["metadata"]
        ),
    )

    with pytest.raises(ValueError, match="counted twice"):
        _require_field_separated(likelihood, autocovariance)


def test_a_psf_from_a_file_of_another_image_is_refused(project):
    def change(record, arrays):
        record["pixel_scale"]["image"] = 0.3

    _rewrite(project, "psf", change)

    with pytest.raises(ValueError, match="another image"):
        adapter.load_fit_inputs(CONFIG, project_root=project)


def test_a_check_of_another_psf_is_not_read(project):
    _store(project).save(
        StageProduct(
            stage="psf_check",
            version=1,
            identity="2" * 64,
            record={
                "route": "file",
                "stars": [],
                "modes": {},
                "decision": "pass",
                "psf": {"identity": "3" * 64, "width": 2.6},
            },
        )
    )
    inputs = adapter.load_fit_inputs(CONFIG, project_root=project)

    assert inputs.provenance["psf_check"] is None
    assert "psf_check" not in inputs.identities
    assert any("another PSF" in warning for warning in inputs.warnings)
