"""The joint checkpoint signature covers the couplings and the astrometry."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.wcs import WCS, DistortionLookupTable, Sip

from baymorph.fitting.multi_observation import (
    MultiObservationParameterLayout,
    MultiObservationParameterSpec,
)
from baymorph.fitting.priors import UniformPrior
from baymorph.models.geometry import get_model_geometry
from baymorph.observation.model_parameter_transforms import SkyModelParameterTransform
from baymorph.pipeline.multi_observation_fit import (
    _coupling_checkpoint_state,
    _multi_observation_problem_signature,
)

OBSERVATIONS = ("g", "r")


def _layout(coupling: str, *, lower: float = 0.5, upper: float = 6.0, red=620.0):
    """Return a two-observation layout with one coupled Sersic index."""
    prior = UniformPrior(lower=lower, upper=upper)

    if coupling == "hierarchical":
        return MultiObservationParameterLayout(
            observations=OBSERVATIONS,
            specifications=[
                MultiObservationParameterSpec.hierarchical("n", prior=prior)
            ],
        )

    centre = 0.5 * (np.log(480.0) + np.log(red))

    return MultiObservationParameterLayout(
        observations=OBSERVATIONS,
        specifications=[MultiObservationParameterSpec.wavelength("n", prior=prior)],
        wavelength_coordinates={
            "g": float(np.log(480.0) - centre),
            "r": float(np.log(red) - centre),
        },
    )


def _signature(layout, transforms=None) -> str:
    """Return the joint problem signature of a layout and its sky transforms."""
    context = SimpleNamespace(
        problem=SimpleNamespace(
            parameter_layout=layout,
            representation_factory=SimpleNamespace(
                factory=object(), parameter_transforms=transforms or {}
            ),
        ),
        image_products={},
        likelihood_states={},
        psfs={},
        likelihoods={},
        likelihood_configs={},
    )

    return _multi_observation_problem_signature(
        model_name="single_sersic", context=context
    )


@pytest.mark.parametrize("coupling", ["hierarchical", "wavelength"])
def test_the_sampled_state_alone_does_not_see_the_physical_prior(coupling):
    first = _layout(coupling)
    second = _layout(coupling, lower=2.0, upper=3.0)

    names = [p.name for p in first.parameter_set.all_parameters]

    assert names == [p.name for p in second.parameter_set.all_parameters]
    assert [repr(p.prior) for p in first.parameter_set.all_parameters] == [
        repr(p.prior) for p in second.parameter_set.all_parameters
    ]


@pytest.mark.parametrize("coupling", ["hierarchical", "wavelength"])
def test_a_changed_physical_prior_changes_the_signature(coupling):
    first = _layout(coupling)
    same = _layout(coupling)
    narrowed = _layout(coupling, lower=2.0, upper=3.0)

    assert _coupling_checkpoint_state(first) == _coupling_checkpoint_state(same)
    assert _signature(first) == _signature(same)
    assert _coupling_checkpoint_state(first) != _coupling_checkpoint_state(narrowed)
    assert _signature(first) != _signature(narrowed)


def test_a_changed_wavelength_changes_the_signature():
    first = _layout("wavelength")
    moved = _layout("wavelength", red=900.0)

    assert first.wavelength_coordinates != moved.wavelength_coordinates
    assert _signature(first) != _signature(moved)


def test_the_coupling_state_records_each_parameter_and_the_coordinates():
    state = _coupling_checkpoint_state(_layout("wavelength"))

    assert [entry["name"] for entry in state["parameters"]] == ["n"]
    assert state["parameters"][0]["coupling"] == "wavelength"
    assert state["parameters"][0]["physical_prior"] is not None
    assert state["parameters"][0]["correlation_prior"] is not None
    assert sorted(state["wavelength_coordinates"]) == ["g", "r"]
    assert (
        _coupling_checkpoint_state(_layout("hierarchical"))["wavelength_coordinates"]
        is None
    )


def _sky_transform(*, moved=0.0, sip=0.0, table=0.0, model="single_sersic", **options):
    """Return the transform from the sky to a cutout of 0.2 arcsec per pixel.

    ``moved`` moves the reference position by these arcseconds towards the
    east, ``sip`` is a quadratic SIP term of the x axis and ``table`` the
    offset, in pixels, of a distortion table of the same axis.
    """
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
    wcs.wcs.crval = [10.0 + moved / 3600.0 / np.cos(np.radians(30.0)), -30.0]
    wcs.wcs.crpix = [60.0, 60.0]
    wcs.wcs.cd = np.diag([-0.2, 0.2]) / 3600.0
    terms, none = np.zeros((3, 3)), np.zeros((3, 3))
    terms[2, 0] = sip
    wcs.sip = Sip(terms, none, none, none, [60.0, 60.0])

    if table:
        wcs.cpdis1 = DistortionLookupTable(
            np.full((2, 2), table, dtype=np.float32), (1, 1), (1, 1), (120, 120)
        )

    return SkyModelParameterTransform(
        wcs=wcs, geometry=get_model_geometry(model), **options
    )


def test_an_astrometric_shift_is_another_problem():
    """One arcsecond moves the galaxy by five pixels under the same data."""
    layout = _layout("hierarchical")
    galaxy = {
        "ra": 10.0,
        "dec": -30.0,
        "re_arcsec": 2.0,
        "q": 0.7,
        "position_angle": 0.1,
    }
    here, moved = _sky_transform(), _sky_transform(moved=1.0)

    assert moved(galaxy)["x0"] - here(galaxy)["x0"] == pytest.approx(5.0, abs=1e-6)
    assert _signature(layout, {"g": here}) != _signature(layout, {"g": moved})


@pytest.mark.parametrize(
    "change",
    [
        {"sip": 1.0e-5},
        {"table": 0.5},
        {"model": "bulge_disk"},
        {"step_arcsec": 0.02},
    ],
    ids=("sip", "distortion-table", "geometry", "step"),
)
def test_the_signature_covers_all_that_a_transform_reads(change):
    layout = _layout("hierarchical")
    reference = _signature(layout, {"g": _sky_transform(), "r": _sky_transform()})

    # The same astrometry, built again, gives the same signature.
    assert reference == _signature(
        layout, {"r": _sky_transform(), "g": _sky_transform()}
    )
    assert reference != _signature(
        layout, {"g": _sky_transform(), "r": _sky_transform(**change)}
    )
    # The detector frame has no transform.
    assert reference != _signature(layout)
