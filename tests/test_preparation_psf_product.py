"""The product of the PSF stage, the check of its structure and its use by the fit.

These tests check:

- the check of the structure on the exact sub-pixel kernels of a Gaussian PSF
  seen through square pixels, with its zero phase as the native kernel, and
  its refusals, each with a record: an even side, a cube of the wrong shape, a
  negative value, a value that is not finite, a phase whose sum is off by
  1e-8, a zero phase that differs from the native kernel, arrays that are not
  float64, and a native kernel that is not finite, negative or without flux;
- the assembly of the product: the five sections of its record, the
  centring of the phases among them, the normalised native kernel, read-only
  arrays and record, the stops that carry the record built so far, the
  warning of a width outside the domain when it is declared, and the refusal
  of invalid arguments and fields; and the rules of the checks, the centring
  included, which enter the identities;
- the round trip through the product store: bit-identical float64 arrays, the
  same identity and record, the refusal of a tampered width, of a record of
  another identity or without one, of a record without its centring or with a
  failed one, and of other altered products, and a kernel at the default
  support through the whole chain;
- the empirical PSF that the fit reads, whose kernel at zero phase is the
  native kernel;
- the azimuthal profile of the stars, checked, copied and recorded;
- the stop of the stage, whose record is read-only and survives pickling, and
  which a record that JSON cannot hold does not replace;
- the exact references of the tests of PSF products in ``tests/conftest.py``,
  against closed forms.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle

import numpy as np
import pytest

from baymorph.preparation.psf import (
    DEFAULT_SUPPORT,
    PSF_STAGE,
    PSF_VERSION,
    ImagePSF,
    PSFStageError,
    StarProfile,
    as_empirical_psf,
    check_structure,
    half_maximum_width,
    psf_from_product,
)
from baymorph.preparation.psf.checks import centring_rule, check_centring
from baymorph.preparation.psf.domain import rule as domain_rule
from baymorph.preparation.psf.product import assemble_psf, checks_rule
from baymorph.preparation.store import ProductStore, StageProduct
from baymorph.rendering.effective_psf import RENDERING_CONVENTION, SUBPIXEL_FACTOR
from baymorph.simulation.psf import EmpiricalPSF, GaussianPSF

SIDE = 41
"""Side of the kernels of these tests, in pixels."""

CENTRE = (SUBPIXEL_FACTOR - 1) // 2
"""Index of the zero phase along each axis of a cube."""

IDENTITY = hashlib.sha256(b"a PSF of the tests").hexdigest()


def _gaussian_kernels(
    fwhm: float = 2.6, side: int = SIDE
) -> tuple[np.ndarray, np.ndarray]:
    """Return the native kernel and the cube of a Gaussian PSF through pixels.

    The cube holds the Gaussian integrated over the pixels at every phase,
    each phase of unit sum; the native kernel is its zero phase.
    """
    cube = GaussianPSF(fwhm).subpixel_kernels(side)

    return cube[CENTRE, CENTRE].copy(), cube


def _assembled(fwhm: float = 2.6, **settings) -> ImagePSF:
    """Return the product of a Gaussian PSF, assembled with ``settings``.

    Its record holds the identity of the product, as both routes write it.
    """
    native, cube = _gaussian_kernels(fwhm)
    arguments = {
        "route": "stars",
        "identity": IDENTITY,
        "record": {"identity": IDENTITY},
        **settings,
    }

    return assemble_psf(native, cube, **arguments)


# --- The check of the structure ------------------------------------------------


def test_the_structure_check_accepts_the_kernels_of_a_gaussian_psf() -> None:
    native, cube = _gaussian_kernels()

    record = check_structure(native, cube)

    assert record["side"] == SIDE
    assert record["native_shape"] == [SIDE, SIDE]
    assert record["cube_shape"] == [SUBPIXEL_FACTOR, SUBPIXEL_FACTOR, SIDE, SIDE]
    assert record["non_finite"] == {"native": 0, "cube": 0}
    assert record["native_sum"] == pytest.approx(1.0, abs=1e-12)
    assert 0.0 <= record["largest_sum_deviation"] <= 1e-9
    assert 0.0 <= record["zero_phase_difference"] <= 1e-12
    assert record["smallest_value"] >= 0.0
    assert record["tolerances"] == {"sum": 1e-9, "zero_phase": 1e-12}
    json.dumps(record, allow_nan=False)


def _even_side(native, cube):
    return native[:-1, :-1].copy(), cube[:, :, :-1, :-1].copy()


def _wrong_cube_shape(native, cube):
    return native, cube[:, :-1].copy()


def _negative_value(native, cube):
    changed = cube.copy()
    changed[3, 7, 0, 0] = -1e-12

    return native, changed


def _value_not_finite(native, cube):
    changed = cube.copy()
    changed[2, 4, SIDE // 2, SIDE // 2] = np.nan

    return native, changed


def _phase_sum_off(native, cube):
    changed = cube.copy()
    changed[1, 9] *= 1.0 + 1e-8

    return native, changed


def _zero_phase_differs(native, cube):
    changed = native.copy()
    changed[SIDE // 2, SIDE // 2 + 1] *= 1.0 + 1e-6

    return changed, cube


def _float32(native, cube):
    return native.astype(np.float32), cube.astype(np.float32)


def _native_not_finite(native, cube):
    changed = native.copy()
    changed[0, 0] = np.inf

    return changed, cube


def _native_negative(native, cube):
    changed = native.copy()
    changed[0, 0] = -1e-15

    return changed, cube


def _native_without_flux(native, cube):
    return np.zeros_like(native), cube


REFUSALS = {
    "an even side": (
        _even_side,
        "odd number of pixels",
        lambda record: record["side"] == SIDE - 1,
    ),
    "a cube of the wrong shape": (
        _wrong_cube_shape,
        "must have shape",
        lambda record: record["largest_sum_deviation"] is None,
    ),
    "a negative value": (
        _negative_value,
        "non-negative values",
        lambda record: record["smallest_value"] == -1e-12,
    ),
    "a value that is not finite": (
        _value_not_finite,
        "only finite values",
        lambda record: record["non_finite"] == {"native": 0, "cube": 1}
        and record["largest_sum_deviation"] is None,
    ),
    "a phase whose sum is off by 1e-8": (
        _phase_sum_off,
        "unit sum",
        lambda record: record["largest_sum_deviation"]
        == pytest.approx(1e-8, rel=1e-4),
    ),
    "a zero phase that differs from the native kernel": (
        _zero_phase_differs,
        "zero-phase sub-pixel kernel differs",
        lambda record: record["zero_phase_difference"] > 1e-12,
    ),
    "arrays of float32": (
        _float32,
        "must be float64",
        lambda record: record["dtype"] == {"native": "float32", "cube": "float32"},
    ),
    "a native kernel that is not finite": (
        _native_not_finite,
        "values that are not finite",
        lambda record: record["non_finite"]["native"] == 1
        and record["native_sum"] is None,
    ),
    "a negative native kernel": (
        _native_negative,
        "negative values",
        lambda record: record["native_smallest_value"] == -1e-15,
    ),
    "a native kernel without flux": (
        _native_without_flux,
        "cannot be normalised",
        lambda record: record["native_sum"] == 0.0,
    ),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_the_structure_check_refuses_each_fault_with_a_record(case) -> None:
    change, message, holds = REFUSALS[case]
    native, cube = change(*_gaussian_kernels())

    with pytest.raises(PSFStageError, match=message) as caught:
        check_structure(native, cube)

    record = dict(caught.value.record)

    assert record["native_shape"] == list(native.shape)
    assert record["cube_shape"] == list(cube.shape)
    assert holds(record)
    json.dumps(record, allow_nan=False)


# --- The assembly ----------------------------------------------------------------


def test_the_assembled_product_has_five_sections_and_is_frozen() -> None:
    native, cube = _gaussian_kernels()
    route_record = {"stars": {"count": 12, "kept": (1, 2, 3)}}

    psf = assemble_psf(
        3.0 * native,
        cube,
        route="stars",
        identity=IDENTITY,
        record=route_record,
        warnings=("A warning of the route.",),
    )

    assert (psf.route, psf.identity) == ("stars", IDENTITY)
    assert psf.warnings == ("A warning of the route.",)
    assert psf.width == half_maximum_width(cube)
    assert dict(psf.record) == {
        "stars": {"count": 12, "kept": [1, 2, 3]},
        "route": "stars",
        "warnings": ["A warning of the route."],
        "structure": check_structure(3.0 * native, cube),
        "centring": check_centring(cube)[0],
        "domain": {
            "width": psf.width,
            "low": 2.5,
            "high": 3.61,
            "tolerance": 0.002,
            "state": "inside",
        },
    }
    assert list(psf.record) == sorted(psf.record)
    assert psf.native.sum() == pytest.approx(1.0, abs=1e-14)
    assert np.max(np.abs(psf.native - native / native.sum())) <= 1e-17

    for array in (psf.native, psf.cube):
        assert array.dtype == np.float64
        assert array.flags.c_contiguous
        assert not array.flags.writeable

    assert not np.shares_memory(psf.cube, cube)

    with pytest.raises(ValueError, match="read-only"):
        psf.cube[0, 0, 0, 0] = 1.0

    with pytest.raises(TypeError):
        psf.record["route"] = "file"


def test_a_width_outside_the_domain_stops_with_the_record_unless_declared() -> None:
    # A Gaussian of 1.5 px before the pixel measures 1.66 px through it.
    native, cube = _gaussian_kernels(fwhm=1.5)
    settings = {
        "route": "file",
        "identity": IDENTITY,
        "record": {"file": "a model"},
        "warnings": ("A warning of the route.",),
    }

    with pytest.raises(PSFStageError, match="accept_outside_domain") as caught:
        assemble_psf(native, cube, **settings)

    record = caught.value.record

    assert record["file"] == "a model"
    assert record["route"] == "file"
    assert record["warnings"] == ["A warning of the route."]
    assert record["structure"] == check_structure(native, cube)
    assert record["centring"]["state"] == "pass"
    assert record["domain"]["state"] == "outside"
    assert record["domain"]["width"] == half_maximum_width(cube)

    psf = assemble_psf(native, cube, **settings, accept_outside_domain=True)

    assert psf.record["domain"]["state"] == "outside_declared"
    assert len(psf.warnings) == 2
    assert psf.warnings[0] == "A warning of the route."
    assert "accept_outside_domain was declared" in psf.warnings[1]
    assert psf.record["warnings"] == list(psf.warnings)


def test_a_stop_of_the_structure_carries_the_record_of_the_route() -> None:
    native, cube = _gaussian_kernels()
    broken = cube.copy()
    broken[4, 4, 0, 0] = -1e-9

    with pytest.raises(PSFStageError, match="non-negative") as caught:
        assemble_psf(
            native, broken, route="stars", identity=IDENTITY, record={"stars": 7}
        )

    record = caught.value.record

    assert record["stars"] == 7
    assert record["route"] == "stars"
    assert record["warnings"] == []
    assert record["structure"]["smallest_value"] == -1e-9
    assert "centring" not in record
    assert "domain" not in record


def test_the_rules_of_the_checks_hold_their_tolerances_and_the_domain() -> None:
    rules = checks_rule()

    assert json.loads(json.dumps(rules)) == rules
    assert rules["structure"] == {
        "sum_tolerance": 1e-9,
        "zero_phase_tolerance": 1e-12,
        "subpixel_factor": SUBPIXEL_FACTOR,
    }
    assert rules["centring"] == centring_rule()
    assert rules["centring"]["tolerance"] == 0.05
    assert rules["domain"] == domain_rule()


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"route": "drawn"}, ValueError, "'stars' or 'file'"),
        ({"identity": "not a digest"}, ValueError, "SHA-256"),
        ({"warnings": ["a list"]}, TypeError, "tuple of strings"),
        ({"warnings": ("text", 3)}, TypeError, "tuple of strings"),
        ({"accept_outside_domain": 1}, TypeError, "True or False"),
        ({"record": {"domain": {}}}, ValueError, "writes itself"),
        ({"record": {"centring": {}}}, ValueError, "writes itself"),
        ({"kernel_variance": np.ones((11, 11, 4, 4))}, ValueError, "kernel_variance"),
        ({"record": {"value": float("nan")}}, ValueError, "not finite"),
        ({"record": [("value", 1.0)]}, TypeError, "mapping"),
    ],
)
def test_the_assembly_refuses_invalid_arguments(arguments, error, message) -> None:
    with pytest.raises(error, match=message) as caught:
        _assembled(**arguments)

    assert not isinstance(caught.value, PSFStageError)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("native", "a kernel", TypeError),
        ("native", np.ones((3, 3), dtype=np.float32), TypeError),
        ("cube", np.ones((11, 11, 5, 5)), ValueError),
        ("route", "drawn", ValueError),
        ("width", float("nan"), ValueError),
        ("width", True, ValueError),
        ("identity", "ABC", ValueError),
        ("warnings", ["a list"], TypeError),
        ("record", [("value", 1.0)], TypeError),
    ],
)
def test_the_product_refuses_fields_of_the_wrong_kind(field, value, error) -> None:
    native, cube = _gaussian_kernels()
    fields = {
        "native": native,
        "cube": cube,
        "route": "stars",
        "width": 2.69,
        "identity": IDENTITY,
        "warnings": (),
        "record": {},
    }
    ImagePSF(**fields)

    with pytest.raises(error):
        ImagePSF(**{**fields, field: value})


# --- The store and the fit ------------------------------------------------------


def test_the_product_survives_the_store_and_a_tampered_width_is_refused(
    tmp_path,
) -> None:
    # The route from a file writes the identity of the product in its record.
    psf = _assembled(
        route="file",
        record={"declarations": {"oversampling": 4}, "identity": IDENTITY},
        warnings=("A warning of the route.",),
    )
    store = ProductStore(tmp_path / "preparation")
    store.save(psf.product())
    product = store.load(PSF_STAGE, identity=IDENTITY)

    loaded = psf_from_product(product)

    for name in ("native", "cube"):
        before, after = getattr(psf, name), getattr(loaded, name)

        assert after.dtype == np.float64
        assert after.shape == before.shape
        assert after.tobytes() == before.tobytes()

    assert loaded.identity == psf.identity
    assert loaded.record == psf.record
    assert (loaded.route, loaded.width, loaded.warnings) == (
        psf.route,
        psf.width,
        psf.warnings,
    )

    record = json.loads(json.dumps(dict(product.record)))
    record["domain"]["width"] += 1e-9
    tampered = StageProduct(
        stage=PSF_STAGE,
        version=PSF_VERSION,
        identity=product.identity,
        record=record,
        images=dict(product.images),
    )

    with pytest.raises(PSFStageError, match="differs from the width") as caught:
        psf_from_product(tampered)

    assert caught.value.record["difference"] == pytest.approx(1e-9, rel=1e-3)


def _altered(product: StageProduct, **changes) -> StageProduct:
    """Return ``product`` with some of its parts replaced."""
    parts = {
        "stage": product.stage,
        "version": product.version,
        "identity": product.identity,
        "record": json.loads(json.dumps(dict(product.record))),
        "arrays": dict(product.arrays),
        "images": dict(product.images),
    }
    parts.update(changes)

    return StageProduct(**parts)


def _record_without_domain(product):
    record = json.loads(json.dumps(dict(product.record)))
    del record["domain"]

    return _altered(product, record=record)


def _record_without_centring(product):
    record = json.loads(json.dumps(dict(product.record)))
    del record["centring"]

    return _altered(product, record=record)


def _record_with_a_failed_centring(product):
    record = json.loads(json.dumps(dict(product.record)))
    record["centring"]["state"] = "fail"

    return _altered(product, record=record)


def _record_with_route(product):
    record = json.loads(json.dumps(dict(product.record)))
    record["route"] = "drawn"

    return _altered(product, record=record)


def _record_declaring_the_domain(product):
    record = json.loads(json.dumps(dict(product.record)))
    record["domain"]["state"] = "outside_declared"

    return _altered(product, record=record)


def _record_of_another_identity(product):
    record = json.loads(json.dumps(dict(product.record)))
    record["identity"] = hashlib.sha256(b"another PSF").hexdigest()

    return _altered(product, record=record)


def _record_without_identity(product):
    record = json.loads(json.dumps(dict(product.record)))
    del record["identity"]

    return _altered(product, record=record)


def _negative_cube(product):
    cube = np.array(product.images["cube"], copy=True)
    cube[0, 0, 0, 0] = -1e-9

    return _altered(product, images={"kernel": product.images["kernel"], "cube": cube})


ALTERED = {
    "another stage": (lambda product: _altered(product, stage="sky"), "not of the"),
    "another version": (lambda product: _altered(product, version=2), "version 2"),
    "a missing cube": (
        lambda product: _altered(
            product, images={"kernel": product.images["kernel"]}
        ),
        "must hold the images",
    ),
    "an extra array": (
        lambda product: _altered(product, arrays={"extra": np.zeros(3)}),
        "and no array",
    ),
    "a record without its domain": (_record_without_domain, "no valid domain"),
    "a record without its centring": (_record_without_centring, "no valid centring"),
    "a record with a failed centring": (
        _record_with_a_failed_centring,
        "no valid centring",
    ),
    "an unknown route": (_record_with_route, "no valid route"),
    "an altered state of the domain": (
        _record_declaring_the_domain,
        "domain section",
    ),
    "a record of another identity": (
        _record_of_another_identity,
        "not the identity of the product",
    ),
    "a record without its identity": (_record_without_identity, "holds no identity"),
    "a cube that fails its structure": (_negative_cube, "non-negative"),
}


@pytest.mark.parametrize("case", list(ALTERED))
def test_an_altered_product_is_refused(case) -> None:
    alter, message = ALTERED[case]
    product = _assembled().product()

    with pytest.raises(PSFStageError, match=message):
        psf_from_product(alter(product))


def test_the_fit_reads_an_empirical_psf_with_the_sub_pixel_phases() -> None:
    psf = _assembled()

    fitted = as_empirical_psf(psf)

    assert isinstance(fitted, EmpiricalPSF)
    assert fitted.has_subpixel_kernels
    assert fitted.rendering_convention == RENDERING_CONVENTION
    # A cubic spline reproduces the samples it interpolates, so the kernel at
    # zero phase is the native kernel up to rounding.
    assert np.max(np.abs(fitted.kernel_at(0.0, 0.0) - psf.native)) <= (
        1e-12 * psf.native.max()
    )
    assert np.array_equal(fitted.subpixel_kernels, psf.cube)
    assert not np.shares_memory(fitted.subpixel_kernels, psf.cube)
    assert not np.shares_memory(fitted.kernel_array, psf.native)

    with pytest.raises(TypeError, match="ImagePSF"):
        as_empirical_psf(fitted)


def test_a_kernel_at_the_default_support_goes_through_the_whole_chain(
    tmp_path, psf_reference
) -> None:
    # The upper PSF of the validated domain, a Moffat profile of index 2.5 and
    # width 3.5 px before the pixel, measures 3.6103 px through it.
    cube = psf_reference.effective_cube(
        psf_reference.moffat(3.5), support=DEFAULT_SUPPORT
    )

    psf = assemble_psf(
        cube[CENTRE, CENTRE],
        cube,
        route="file",
        identity=IDENTITY,
        record={"identity": IDENTITY},
    )
    store = ProductStore(tmp_path / "preparation")
    store.save(psf.product())
    loaded = psf_from_product(store.load(PSF_STAGE, identity=IDENTITY))
    fitted = as_empirical_psf(loaded)

    assert psf.native.shape == (DEFAULT_SUPPORT, DEFAULT_SUPPORT)
    assert psf.width == pytest.approx(3.6103, abs=0.0015)
    assert psf.record["domain"]["state"] == "inside"
    assert loaded.cube.tobytes() == psf.cube.tobytes()
    assert loaded.width == psf.width
    assert np.max(np.abs(fitted.kernel_at(0.0, 0.0) - loaded.native)) <= (
        1e-12 * loaded.native.max()
    )


# --- The profile of the stars and the stop ------------------------------------------


def _star_profile_fields() -> dict:
    """Return the fields of a valid profile: four rings, with a gap."""
    return {
        "radius": np.array([8.52, 9.51, 11.06, 13.9]),
        "value": np.array([2.1e-3, 1.6e-3, 1.1e-3, 0.6e-3]),
        "error": np.array([1.0e-4, 1.0e-4, 8.0e-5, 6.0e-5]),
        "window_half_size": 10,
        "correlation_factor": 1.4,
        "n_stars": 12,
        "inner": np.array([8.0, 9.0, 10.0, 12.5]),
        "outer": np.array([9.0, 10.0, 12.0, 15.0]),
    }


def test_a_star_profile_is_checked_copied_and_recorded() -> None:
    fields = _star_profile_fields()

    profile = StarProfile(**fields)

    for name in ("radius", "value", "error", "inner", "outer"):
        array = getattr(profile, name)

        assert array.dtype == np.float64
        assert not array.flags.writeable
        assert np.array_equal(array, fields[name])
        assert not np.shares_memory(array, fields[name])

    record = profile.as_record()

    assert record == {
        "radius": [8.52, 9.51, 11.06, 13.9],
        "value": [2.1e-3, 1.6e-3, 1.1e-3, 0.6e-3],
        "error": [1.0e-4, 1.0e-4, 8.0e-5, 6.0e-5],
        "window_half_size": 10,
        "correlation_factor": 1.4,
        "n_stars": 12,
        "inner": [8.0, 9.0, 10.0, 12.5],
        "outer": [9.0, 10.0, 12.0, 15.0],
    }
    assert list(record) == sorted(record)
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize(
    ("field", "index", "value", "message"),
    [
        ("radius", 2, 9.51, "increase strictly"),
        ("error", 1, 0.0, "must be positive"),
        ("correlation_factor", None, 0.9, "at least 1"),
        ("outer", 1, 10.5, "overlap"),
        ("radius", 3, 15.0, "does not contain its radius"),
        ("inner", 0, 8.6, "does not contain its radius"),
    ],
)
def test_a_star_profile_refuses_rings_and_numbers_that_break_its_rules(
    field, index, value, message
) -> None:
    fields = _star_profile_fields()

    if index is None:
        fields[field] = value
    else:
        fields[field] = fields[field].copy()
        fields[field][index] = value

    with pytest.raises(ValueError, match=message):
        StarProfile(**fields)


def test_a_stop_keeps_a_read_only_record_across_pickling() -> None:
    error = PSFStageError("A stop.", record={"b": (1, 2.0), "a": {"c": None}})

    assert isinstance(error, ValueError)
    assert dict(PSFStageError("A stop.").record) == {}
    assert dict(error.record) == {"a": {"c": None}, "b": [1, 2.0]}
    assert list(error.record) == ["a", "b"]

    with pytest.raises(TypeError):
        error.record["a"] = 1

    copy = pickle.loads(pickle.dumps(error))

    assert type(copy) is PSFStageError
    assert str(copy) == "A stop."
    assert copy.record == error.record


@pytest.mark.parametrize(
    ("record", "error"),
    [({"value": float("nan")}, "ValueError"), ({"date": object()}, "TypeError")],
    ids=["a number that is not finite", "a value that JSON cannot hold"],
)
def test_a_record_that_json_cannot_hold_does_not_replace_the_stop(
    record, error
) -> None:
    stop = PSFStageError("A stop.", record=record)

    assert str(stop) == "A stop."
    assert list(stop.record) == ["record_error"]
    assert stop.record["record_error"].startswith(f"{error}: PSFStageError.record")
    assert pickle.loads(pickle.dumps(stop)).record == stop.record

    with pytest.raises(TypeError, match="is a mapping"):
        PSFStageError("A stop.", record=[("value", 1.0)])


# --- The references of the tests --------------------------------------------------


def test_the_psf_references_agree_with_closed_forms(psf_reference) -> None:
    """The exact references of the tests of PSF products, against closed forms.

    The truth tests of the PSF stage compare kernels with the exact effective
    cubes and samples of ``psf_reference`` in ``tests/conftest.py``, which sum
    a transfer function over its aliases. Independent answers: for a Gaussian
    of 2.6 px seen through square pixels, its integral over each pixel by the
    normal distribution function at every phase, the kernels of
    :class:`~baymorph.simulation.psf.GaussianPSF`; for a Moffat profile of
    index beta = 2.5 and 2.8 px moved by (0.3, -0.2) px, its closed form
    (beta - 1) / (pi alpha^2) (1 + r^2 / alpha^2)^-beta at the samples, with
    alpha = 2.8 px / (2 sqrt(2^(1 / beta) - 1)). Tolerance: 1e-10 of the
    peak, against differences of about 2e-11.
    """
    exact = psf_reference.effective_cube(psf_reference.gaussian(2.6), support=25)
    closed = GaussianPSF(2.6).subpixel_kernels(25)

    assert np.abs(exact - closed).max() <= 1e-10 * closed.max()

    fwhm, beta = 2.8, 2.5
    alpha = fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    samples = psf_reference.samples(
        psf_reference.moffat(fwhm),
        step=1.0,
        size=SIDE,
        shifts=[(0.3, -0.2)],
        aliases=2,
        period=512,
    )[0]
    offsets = np.arange(SIDE) - SIDE // 2
    x = offsets[None, :] + 0.3
    y = offsets[:, None] - 0.2
    profile = (
        (beta - 1.0)
        / (math.pi * alpha**2)
        * (1.0 + (x**2 + y**2) / alpha**2) ** (-beta)
    )

    assert np.abs(samples - profile).max() <= 1e-10 * profile.max()
