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
- the likelihood that the fit builds: the order of its factorization, the one
  that the noise stage chose, refused before any output when its record fails
  the rule of the stage, judged on the numbers of the record and not on its
  verdicts, or does not show it to be the first order that passes, or when
  the configuration states an order; the gain of the gain stage, the strict
  ``fit.likelihood`` section, and the calibration that the widths of a
  large-scale sky field take, without which a product that makes them
  mandatory is refused before any output;
- the binding of the PSF to the image, with the warning of a PSF from a file
  that is bound by its pixel scale alone.
"""

from __future__ import annotations

import copy
import dataclasses
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from baymorph.analysis.sky_field import _require_field_separated
from baymorph.core.correlated_noise import CorrelatedGaussianNoiseCalibration
from baymorph.likelihood import make_likelihood
from baymorph.likelihood.vecchia_gaussian import build_vecchia_factorization
from baymorph.pipeline import real_fit
from baymorph.pipeline.vecchia_factorization import DEFAULT_MIN_CONDITIONAL_VARIANCE
from baymorph.preparation import fit_inputs as adapter
from baymorph.preparation.noise import VECCHIA_TOLERANCE, order_templates
from baymorph.preparation.opening import forget_kept_headers
from baymorph.preparation.schema import describe_keys
from baymorph.preparation.store import ProductError, ProductStore, StageProduct

from preparation_chain import (  # noqa: E402
    CENTRE,
    CONFIG,
    CURATED_BOX,
    FIT,
    build_chain,
    write_curated_mask,
)

TEMPLATES = tuple(order_templates((3, 3), 1.0, 1.0))
"""The names of the templates of the factors of an order, as the stage names
them; they do not depend on the shape or the centre."""


@pytest.fixture(scope="module")
def chain(tmp_path_factory, psf_reference):
    """Run the stages once on the synthetic image and save their products."""
    return build_chain(tmp_path_factory.mktemp("chain"), psf_reference)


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


REPLICA_KERNELS = 20
"""Replica kernels of the entry of the order that a test makes the stage
choose."""


def _failing(entry: dict) -> dict:
    """Return the entry of an order whose kernel fails, as the stage records
    one: the factor 1.08 for the template ``constant``, above the tolerance,
    and no replica kernel tried."""
    factors = dict(entry["factors"], constant=1.08)

    return {
        "factors": factors,
        "smallest": min(factors.values()),
        "largest": max(factors.values()),
        "passes": False,
        "replica_share": None,
    }


def _choosing(order: int, *, passing: int = REPLICA_KERNELS):
    """Return a change of the noise record that chooses ``order``.

    As on an image where the orders before ``order`` fail on the kernel,
    their entries are those of :func:`_failing`. The entry of ``order`` among
    the orders tried is the stage's own entry at 24 with the factors
    ``1 + 0.001 k`` on the kernel for the k-th template of the stage, within
    the tolerance on both sides, their smallest and their largest, and
    :data:`REPLICA_KERNELS` accepted replica kernels, of which ``passing``
    have the largest factor 1.0 and the others 1.06, above the tolerance; the
    share that the entry states is that of the kernels that pass.
    """
    factors = {name: 1.0 + 0.001 * index for index, name in enumerate(TEMPLATES)}
    largest = [1.0] * passing + [1.06] * (REPLICA_KERNELS - passing)

    def change(record, arrays):
        orders = record["order"]["orders"]
        stage_entry = copy.deepcopy(orders["24"])

        for key in list(orders):
            if int(key) < order:
                orders[key] = _failing(orders[key])

        orders[str(order)] = {
            **stage_entry,
            "factors": dict(factors),
            "smallest": min(factors.values()),
            "largest": max(factors.values()),
            "passes": True,
            "replica_share": passing / REPLICA_KERNELS,
            "replica_smallest": [1.0] * REPLICA_KERNELS,
            "replica_largest": list(largest),
            "replicas": REPLICA_KERNELS,
            "replicas_accepted": REPLICA_KERNELS,
            "replicas_passed": passing,
            "replicas_rejected": 0,
            "replicas_refused": 0,
            "rejected_replicas": [],
            "refused_replicas": [],
            "refusal_messages": [],
        }
        record["order"]["chosen"] = order

    return change


def _fit_config() -> dict:
    """Return the configuration of the chain with the fit section of a fast fit."""
    config = copy.deepcopy(CONFIG)
    config["fit"] = copy.deepcopy(FIT)

    return config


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


def test_the_fit_builds_the_order_that_the_noise_stage_chose(project):
    # Independent answer: the factorization that the likelihood module builds
    # with 48 neighbours on the fitting mask and the kernel of the products,
    # compared fingerprint by fingerprint and array by array; tolerance zero.
    # The noise product is edited to choose 48, with an entry whose factors,
    # for the templates of the stage, lie within the tolerance on both sides
    # and whose accepted replica kernels all pass.
    _rewrite(project, "noise", _choosing(48))
    inputs = adapter.load_fit_inputs(CONFIG, project_root=project)
    section, state = adapter.fit_likelihood(inputs)
    built = state.vecchia_factorization
    direct = build_vecchia_factorization(
        inputs.fitting_mask,
        inputs.correlation_kernel,
        max_neighbors=48,
        min_conditional_variance=DEFAULT_MIN_CONDITIONAL_VARIANCE,
    )

    assert inputs.vecchia_order_chosen == 48
    assert adapter.fit_vecchia_order(inputs) == 48
    assert section["factorization"] == {"type": "nearest_neighbor", "max_neighbors": 48}
    assert state.metadata["vecchia_max_neighbors"] == 48
    assert state.metadata["vecchia_order_chosen"] == 48
    assert built.max_neighbors == direct.max_neighbors == 48
    assert built.correlation_logdet == direct.correlation_logdet
    assert built.correlation_kernel_sha256 == direct.correlation_kernel_sha256
    assert built.valid_mask_sha256 == direct.valid_mask_sha256
    assert built.n_valid_pixels == direct.n_valid_pixels

    for name in (
        "neighbor_indptr",
        "neighbor_indices",
        "weights",
        "conditional_variances",
    ):
        assert np.array_equal(getattr(built, name), getattr(direct, name))


def test_the_factors_at_the_order_chosen_and_at_24_are_recorded(project):
    # Independent answer: the smallest and the largest of the factors written
    # into the record, and the share counted by hand from the largest factors
    # of the replica kernels written at 48, 19 of 20 at most 1.05; exact. As
    # on an image where 24 fails on the kernel and 48 passes, the entry at 24
    # has a factor above the tolerance and no replica kernel tried, and the
    # stage chose 48. The share that the entry at 48 states, 1.0, is not the
    # one shown: the share is counted from the largest factors.
    choose_48 = _choosing(48, passing=19)

    def states_another_share(record, arrays):
        choose_48(record, arrays)
        record["order"]["orders"]["48"]["replica_share"] = 1.0

    _rewrite(project, "noise", states_another_share)
    stored = _store(project).load("noise").record["order"]
    inputs = adapter.load_fit_inputs(CONFIG, project_root=project)
    _, state = adapter.fit_likelihood(inputs)
    expected = {
        order: {
            "smallest": min(entry["factors"].values()),
            "largest": max(entry["factors"].values()),
            "replica_share": None if order == "24" else 19 / 20,
        }
        for order, entry in stored["orders"].items()
    }

    assert list(stored["orders"]) == ["24", "48"]
    assert expected["24"]["largest"] == 1.08
    assert "replica_largest" not in stored["orders"]["24"]
    assert stored["orders"]["48"]["replica_share"] == 1.0
    assert expected["48"] == {"smallest": 1.0, "largest": 1.009, "replica_share": 0.95}
    assert inputs.provenance["noise"]["vecchia_orders_tried"] == expected
    assert state.metadata["vecchia_order_factors"] == expected["48"]

    # The record that the order is checked against is the stored one, and it
    # cannot be changed after it was read.
    assert _thawed(inputs.vecchia_order_record) == _thawed(stored)

    with pytest.raises(TypeError):
        inputs.vecchia_order_record["orders"]["48"]["factors"]["constant"] = 2.0


def _outside_the_list(record, arrays):
    _choosing(32)(record, arrays)


def _without_its_entry(record, arrays):
    record["order"]["chosen"] = 48


def _a_factor_below_the_lower_bound(record, arrays):
    # Only the factor changes: the smallest, the largest and the verdict that
    # the entry states still say that the kernel passes.
    record["order"]["orders"]["24"]["factors"]["constant"] = 0.95


def _a_share_below_the_rule(record, arrays):
    # The share that the entry states still says that every replica kernel
    # passes, and 17 of the 20 largest factors are at most 1.05.
    entry = record["order"]["orders"]["24"]
    entry["replica_largest"] = [1.0] * 17 + [1.06] * 3
    entry["replica_share"] = 1.0


def _too_few_accepted_kernels(record, arrays):
    # None marks a replica kernel that was not accepted: 9 of 20 accepted,
    # below the half on which the stage judges an order.
    record["order"]["orders"]["24"]["replica_largest"] = [None] * 11 + [1.0] * 9


def _a_largest_factor_that_is_not_a_number(record, arrays):
    record["order"]["orders"]["24"]["replica_largest"] = ["1.0"]


def _an_earlier_order_that_passes(record, arrays):
    # The entry at 24 stays the stage's own, which passes on both sides of
    # the kernel and on its replica kernel.
    stage_entry = copy.deepcopy(record["order"]["orders"]["24"])
    _choosing(48)(record, arrays)
    record["order"]["orders"]["24"] = stage_entry


def _an_earlier_order_missing(record, arrays):
    _choosing(48)(record, arrays)
    del record["order"]["orders"]["24"]


def _an_earlier_order_without_its_replica_kernels(record, arrays):
    # Every factor of the entry at 24 lies within the tolerance, and its
    # replica kernels are not recorded: the record cannot tell whether 24
    # passes.
    stage_entry = copy.deepcopy(record["order"]["orders"]["24"])
    _choosing(48)(record, arrays)
    del stage_entry["replica_largest"]
    record["order"]["orders"]["24"] = stage_entry


def _an_earlier_order_without_accepted_kernels(record, arrays):
    # Every factor of the entry at 24 lies within the tolerance, and none of
    # its replica kernels was accepted: the stage would have stopped at 24.
    stage_entry = copy.deepcopy(record["order"]["orders"]["24"])
    _choosing(48)(record, arrays)
    stage_entry["replica_largest"] = [None] * len(stage_entry["replica_largest"])
    record["order"]["orders"]["24"] = stage_entry


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (
            _outside_the_list,
            "chose the Vecchia order 32, which is not one of the orders that the "
            "noise stage tries, [24, 48, 64, 96].",
        ),
        (
            _without_its_entry,
            "chose the Vecchia order 48, and its record holds no entry for that "
            "order among the orders it tried",
        ),
        (
            _a_factor_below_the_lower_bound,
            "At the Vecchia order 24 that the noise product chose, every "
            "calibration factor of the templates on the kernel must lie within "
            "[1/1.05, 1.05]; outside it: constant 0.95.",
        ),
        (
            _a_share_below_the_rule,
            "At the Vecchia order 24 that the noise product chose, the largest "
            "factor is at most 1.05 on 17 of the 20 accepted replica kernels, a "
            "share of 0.85, below 0.9; the share is counted from the largest "
            "factors of the replica kernels, whatever share the record states "
            "(1.0).",
        ),
        (
            _too_few_accepted_kernels,
            "At the Vecchia order 24 that the noise product chose, the accepted "
            "replica kernels are 9 of 20, below the 50% on which the noise stage "
            "judges an order.",
        ),
        (
            _a_largest_factor_that_is_not_a_number,
            "At the Vecchia order 24 that the noise product chose, the record does "
            "not hold the largest factor of each replica kernel as a finite "
            "number, or None for a kernel not accepted: ('1.0',).",
        ),
        (
            _an_earlier_order_that_passes,
            "The noise product chose the Vecchia order 48, but by its own record "
            "the noise stage would have chosen 24: at that order every calibration "
            "factor of the templates on the kernel lies within [1/1.05, 1.05], ",
        ),
        (
            _an_earlier_order_missing,
            "The noise product chose the Vecchia order 48, and its record holds no "
            "entry for the order 24, which the noise stage tries before it: the "
            "record is incomplete.",
        ),
        (
            _an_earlier_order_without_its_replica_kernels,
            "so it cannot tell whether that order passes: the record is "
            "incomplete.",
        ),
        (
            _an_earlier_order_without_accepted_kernels,
            "and the accepted replica kernels are 0 of 1, below the 50% on which "
            "the noise stage judges an order: by its own record the stage would "
            "have stopped there.",
        ),
    ],
)
def test_an_order_that_fails_the_rule_of_the_stage_is_refused_before_any_output(
    project, change, words
):
    # The checks read the factors and the largest factors of the replica
    # kernels of the entries against the constants of the stage, never the
    # verdicts or the share that an entry states: 1/1.05 = 0.952..., above
    # the factor 0.95; 0.9, above the share 17/20 = 0.85; a half of the 20
    # replica kernels, above the 9 accepted. The order chosen must be the
    # first that passes: the stage's own entry at 24, every factor within
    # [1.0015, 1.0202] and its one replica kernel passing, would have been
    # chosen before 48, and an entry at 24 that is missing or that cannot be
    # judged leaves the choice of 48 unproved. A fit of the products stops
    # before it writes anything.
    _rewrite(project, "noise", change)

    with pytest.raises(ValueError) as refusal:
        real_fit.run_real_fit_from_preparation(_fit_config(), project_root=project)

    assert 0.95 < 1.0 / VECCHIA_TOLERANCE
    assert words in str(refusal.value)
    assert str(refusal.value).endswith(
        "Run the noise stage again (measure_noise) and save its product with "
        "save_preparation."
    )
    assert not (project / "runs" / "galaxy" / "fits").exists()


def test_a_noise_product_of_version_1_is_refused_naming_the_versions(project):
    # Version 2 of the noise stage judges the order on both sides of the
    # kernel; a product of version 1 is read by no fit.
    store = _store(project)
    product = store.load("noise")
    store.save(
        StageProduct(
            stage="noise",
            version=1,
            identity=product.identity,
            record=_thawed(product.record),
            arrays=dict(product.arrays),
        ),
        overwrite=True,
    )

    assert adapter.STAGE_VERSIONS["noise"] == 2

    with pytest.raises(
        ValueError,
        match="noise product was made by version 1 of its stage, and this fit "
        "reads version 2",
    ):
        adapter.load_fit_inputs(CONFIG, project_root=project)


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
    assert state.metadata["correlation_estimator"] == "masked_sky_autocovariance_v1"
    assert state.metadata["correlation_estimator_label"] == "autocovariance"
    assert state.metadata["correlation_model"] == "stationary_sky_autocovariance"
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

    def agreed(record, arrays):
        record["state"], record["value"], record["route"] = "agree", 2.5, "drizzle"
        record["sigma"] = 0.02

    _rewrite(project, "gain", agreed)
    section, state = adapter.fit_likelihood(
        adapter.load_fit_inputs(CONFIG, project_root=project)
    )

    assert section["effective_gain"] == {"source": "declared", "gain": 2.5}
    assert state.metadata["effective_gain_origin"]["state"] == "agree"
    assert state.metadata["effective_gain_origin"]["route"] == "drizzle"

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
            "max_neighbors is 48, but a fit of the products of the preparation "
            "builds the order that the noise stage chose, 24: leave the key out",
        ),
        (
            {"factorization": {"type": "nearest_neighbor", "max_neighbors": 24}},
            "max_neighbors is 24, but a fit of the products of the preparation "
            "builds the order that the noise stage chose, 24: leave the key out",
        ),
        (
            {"factorization": {"max_neighbors": 24}},
            "the noise stage chose, 24: leave the key out",
        ),
        (
            {
                "factorization": {
                    "type": "nearest_neighbor",
                    "min_conditional_variance": 1.0e-12,
                }
            },
            "holds only type: nearest_neighbor",
        ),
        ({"factorization": {"type": "exact"}}, "nearest_neighbor"),
        ({"noise": 1.0}, "does not read"),
    ],
)
def test_the_likelihood_section_holds_only_what_the_fit_reads(
    project, likelihood, words
):
    # The chain chose 24 neighbours: an order in the configuration is refused
    # even when it is that one, and a factorization without its type takes
    # the nearest-neighbour type, as the configuration resolves it.
    inputs = adapter.load_fit_inputs(CONFIG, project_root=project)

    with pytest.raises(ValueError, match=words):
        adapter.fit_likelihood(inputs, likelihood)


def test_the_field_calibration_is_that_of_the_field_separated_kernel(project):
    inputs = adapter.load_fit_inputs(CONFIG, project_root=project)

    with pytest.raises(
        ValueError,
        match="The fit uses the autocovariance kernel: the widths of the "
        "large-scale sky field hold only for the field-separated kernel.",
    ):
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

    # Inputs of the field-separated kernel without its calibration, which
    # load_fit_inputs never returns: the message says that the calibration
    # is missing, not that the kernel is another.
    with pytest.raises(ValueError) as refusal:
        adapter.field_calibration(dataclasses.replace(inputs, field_calibration=None))

    assert str(refusal.value) == (
        "The fit uses the field-separated kernel, and the noise product holds no "
        "accepted calibration of it, which the widths of the large-scale sky "
        "field take. Run the noise stage again (measure_noise) and save its "
        "product with save_preparation."
    )


@pytest.mark.parametrize("as_the_stage_records_it", [False, True])
def test_mandatory_widths_without_their_calibration_are_refused_before_any_output(
    project, as_the_stage_records_it
):
    # The noise stage stops when the kernel that its rule needs was rejected,
    # so a product that makes the widths of the large-scale sky field
    # mandatory holds the accepted calibration of the field-separated kernel.
    # One edited to lack it, rejected with its metadata kept or as the stage
    # records a rejection, without metadata, is refused when it is read, and
    # a fit of it stops before it writes anything.
    def change(record, arrays):
        record["kernel"]["estimator"] = "field_separated"
        record["kernel"]["field_widths_mandatory"] = True
        record["kernel"]["trigger"] = ["plateau"]
        arrays["kernel"] = arrays["kernel_field_separated"]

        if as_the_stage_records_it:
            record["calibrations"]["field_separated"] = {
                "status": "rejected",
                "message": "The sky region was rejected.",
            }
        else:
            record["calibrations"]["field_separated"]["status"] = "rejected"

    _rewrite(project, "noise", change)

    with pytest.raises(ValueError) as refusal:
        adapter.load_fit_inputs(CONFIG, project_root=project)

    assert str(refusal.value) == (
        "The noise product makes the widths of the large-scale sky field "
        "mandatory, and it holds no accepted calibration of the field-separated "
        "kernel, which those widths take (its status: 'rejected'). The noise "
        "stage never makes such a product, since it stops when the kernel that "
        "its rule needs was rejected. Run the noise stage again (measure_noise) "
        "and save its product with save_preparation."
    )

    with pytest.raises(ValueError) as fit_refusal:
        real_fit.run_real_fit_from_preparation(_fit_config(), project_root=project)

    assert str(fit_refusal.value) == str(refusal.value)
    assert not (project / "runs" / "galaxy" / "fits").exists()


def test_a_psf_from_a_file_of_another_image_is_refused(project):
    def change(record, arrays):
        record["pixel_scale"]["image"] = 0.3

    _rewrite(project, "psf", change)

    with pytest.raises(ValueError, match="another image"):
        adapter.load_fit_inputs(CONFIG, project_root=project)


def test_a_psf_from_a_file_without_a_target_position_is_read_with_a_warning(
    project,
):
    # The PSF of the chain records the target position; without it, the PSF
    # is bound by its pixel scale alone, which the inputs record and whose
    # warning they carry, so that the fit shows it when it starts.
    inputs = adapter.load_fit_inputs(CONFIG, project_root=project)

    assert inputs.provenance["psf"]["bound"] == adapter.BOUND_BY_SCALE_AND_TARGET
    assert adapter.PSF_SCALE_BINDING_WARNING not in inputs.warnings

    def change(record, arrays):
        record["position"]["target"] = None

    _rewrite(project, "psf", change)
    inputs = adapter.load_fit_inputs(CONFIG, project_root=project)

    assert inputs.provenance["psf"]["bound"] == adapter.BOUND_BY_SCALE
    assert inputs.warnings.count(adapter.PSF_SCALE_BINDING_WARNING) == 1
    assert adapter.PSF_SCALE_BINDING_WARNING in inputs.provenance["warnings"]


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


# --- A curated mask and a working region ------------------------------------------


@pytest.fixture(scope="module")
def curated_chain(tmp_path_factory, psf_reference):
    """The chain with a curated mask, ``data.mask_path``."""
    return build_chain(tmp_path_factory.mktemp("curated"), psf_reference, curated=True)


def test_a_curated_mask_is_saved_and_read_back(curated_chain, tmp_path):
    forget_kept_headers()
    project = tmp_path / "project"
    shutil.copytree(curated_chain.root, project)
    config = curated_chain.config
    inputs = adapter.load_fit_inputs(config, project_root=project)

    assert inputs.identities["curated_mask"] == curated_chain.curated.identity
    assert np.array_equal(inputs.fitting_mask, curated_chain.stages.mask.pixels)

    # The curated pixels, inside the cutout, reach the support of the fit.
    bounds = curated_chain.stages.cutout.bounds
    rows, columns = CURATED_BOX
    inside = (
        slice(rows.start - bounds["ymin"], rows.stop - bounds["ymin"]),
        slice(columns.start - bounds["xmin"], columns.stop - bounds["xmin"]),
    )
    stored = adapter.preparation_store(config, project_root=project).load(
        "fitting_mask"
    )

    assert inputs.fitting_mask[inside].all()
    assert int(np.count_nonzero(stored.arrays["curated"])) == 128

    without = {name: dict(section) for name, section in config.items()}
    del without["data"]["mask_path"]

    with pytest.raises(ValueError, match="declares no curated mask"):
        adapter.load_fit_inputs(without, project_root=project)

    with pytest.raises(ValueError, match="no curated_mask product"):
        adapter.save_preparation(
            ProductStore(tmp_path / "other"), **vars(curated_chain.stages)
        )

    write_curated_mask(project, box=(slice(10, 20), slice(10, 20)))
    forget_kept_headers()

    with pytest.raises(ValueError, match="not the curated mask of the products"):
        adapter.load_fit_inputs(config, project_root=project)


@pytest.fixture(scope="module")
def region_chain(tmp_path_factory, psf_reference):
    """The chain on a working region of 70 arcsec about the target."""
    return build_chain(
        tmp_path_factory.mktemp("region"), psf_reference, region={"size": 70.0}
    )


def test_a_working_region_moves_every_frame_together(region_chain, tmp_path):
    # Independent answer: the results of the stage functions on the region.
    forget_kept_headers()
    project = tmp_path / "project"
    shutil.copytree(region_chain.root, project)
    stages = region_chain.stages
    inputs = adapter.load_fit_inputs(region_chain.config, project_root=project)
    rows, columns = stages.mask.slices
    bounds = stages.cutout.bounds
    peak = stages.cutout.selection.segment.peak

    assert stages.cutout.origin != (0, 0)
    assert np.array_equal(
        inputs.data, stages.opened.pixels[rows, columns] - stages.sky.level
    )
    assert np.array_equal(inputs.fitting_mask, stages.mask.pixels)
    assert np.array_equal(
        inputs.sky_square, stages.opened.pixels[stages.sky.box.slices]
    )
    assert np.array_equal(inputs.sky_region, stages.sky.region)
    assert inputs.centre == (peak[0] - bounds["xmin"], peak[1] - bounds["ymin"])
    assert inputs.references == {
        "target_x": CENTRE[0] - bounds["xmin"],
        "target_y": CENTRE[1] - bounds["ymin"],
    }


# --- The binding of the PSF, the versions, a corrupt product -------------------


def test_the_binding_of_the_psf_follows_its_record():
    pixels = np.arange(12.0).reshape(3, 4)
    segments = np.ones((3, 4), dtype=np.int32)
    opened = SimpleNamespace(pixels=pixels, pixel_scale=SimpleNamespace(value=0.2))
    target = SimpleNamespace(x=1.5, y=2.5)

    def stars(image, labels):
        return SimpleNamespace(
            route="stars", record={"inputs": {"image": image, "labels": labels}}
        )

    bound, warnings = adapter._psf_binding(
        stars(adapter.array_sha256(pixels), adapter.array_sha256(segments)),
        opened,
        segments,
        target,
    )

    assert (bound, warnings) == (adapter.BOUND_BY_IDENTITY, [])

    bound, warnings = adapter._psf_binding(
        stars("0" * 64, adapter.array_sha256(segments)), opened, segments, target
    )

    assert (bound, warnings) == (
        adapter.BOUND_BY_SCRIPT,
        [adapter.PSF_BINDING_WARNING],
    )

    def from_file(scale, position):
        return SimpleNamespace(
            route="file",
            record={"pixel_scale": {"image": scale}, "position": {"target": position}},
        )

    assert adapter._psf_binding(
        from_file(0.2, [1.5, 2.5]), opened, segments, target
    ) == (adapter.BOUND_BY_SCALE_AND_TARGET, [])
    assert adapter._psf_binding(from_file(0.2, None), opened, segments, target) == (
        adapter.BOUND_BY_SCALE,
        [adapter.PSF_SCALE_BINDING_WARNING],
    )

    with pytest.raises(ValueError, match="target position"):
        adapter._psf_binding(from_file(0.2, [1.5, 3.0]), opened, segments, target)

    with pytest.raises(ValueError, match="another image"):
        adapter._psf_binding(from_file(0.21, [1.5, 2.5]), opened, segments, target)


def test_the_versions_read_are_those_the_stages_make():
    from baymorph.preparation import cutout, gain, masks, noise, opening, sky, target
    from baymorph.preparation.psf import checks, product

    assert dict(adapter.STAGE_VERSIONS) == {
        opening.OPENING_STAGE: opening.OPENING_VERSION,
        target.TARGET_STAGE: target.TARGET_VERSION,
        cutout.CUTOUT_STAGE: cutout.CUTOUT_VERSION,
        masks.CURATED_STAGE: masks.CURATED_VERSION,
        masks.EXCLUDED_STAGE: masks.EXCLUDED_VERSION,
        sky.SKY_STAGE: sky.SKY_VERSION,
        masks.FITTING_MASK_STAGE: masks.FITTING_MASK_VERSION,
        noise.NOISE_STAGE: noise.NOISE_VERSION,
        gain.GAIN_STAGE: gain.GAIN_VERSION,
        product.PSF_STAGE: product.PSF_VERSION,
        checks.PSF_CHECK_STAGE: checks.PSF_CHECK_VERSION,
    }


def test_a_corrupt_product_of_the_same_identity_is_replaced_only_on_request(
    chain, project
):
    store = _store(project)
    target = store.stage_dir("sky") / "spikes.npy"
    payload = bytearray(target.read_bytes())
    payload[-1] ^= 0x01
    target.write_bytes(bytes(payload))

    with pytest.raises(FileExistsError, match="Nothing was written"):
        adapter.save_preparation(store, **vars(chain.stages))

    actions = adapter.save_preparation(store, **vars(chain.stages), overwrite=True)

    assert actions["sky"] == "replaced"
    assert actions["noise"] == "kept"
    assert store.load("sky").identity == chain.stages.sky.identity
