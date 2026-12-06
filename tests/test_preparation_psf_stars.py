"""The selection of the stars of an image for its PSF.

The tests place exact effective PSFs, Moffat profiles of index 2.5 seen
through square pixels (the ``psf_reference`` fixture of ``tests/conftest.py``),
on a constant sky, with or without Gaussian noise, and segment them by a
threshold on the image without noise. They check:

- the cut of the peak in units of the noise of the sky, the maximum peak from
  the saturation limit or a declaration, and the stop of an empty pool, which
  names the cut in both units;
- the cuts of the coverage: a shallow region, a hole in the core of a star,
  and a step across a star, which is flagged and kept; the coverage of the
  target;
- the size class of the target from a map of the size of the PSF, and the
  radius, both ordered by the distance to the target;
- the point-source screen, which keeps the stellar sequence, and its stop,
  which carries its record and its own message;
- the fate of every candidate, with the cut that dropped it;
- the settings, the arguments and the digest of the selection.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy import ndimage

from baymorph.pipeline.psf_candidate_screen import screen_stop_message
from baymorph.preparation.psf import (
    PSFStageError,
    StarSelection,
    StarSelectionSettings,
    select_psf_stars,
)
from baymorph.preparation.psf.stars import COVERAGE_BINS, rule

SKY = 100.0
"""Level of the sky of the images of these tests."""

FWHM = 2.8
"""Width of the Moffat profiles before the pixel, in pixels."""


def _stamp(psf_reference, dx, dy, *, fwhm=FWHM, size=41, period=128):
    """Return the exact effective PSF of unit flux centred (dx, dy) from the
    middle pixel of a stamp of side ``size``."""
    return psf_reference.samples(
        psf_reference.with_pixel(psf_reference.moffat(fwhm)),
        step=1.0,
        size=size,
        shifts=[(-dx, -dy)],
        aliases=1,
        period=period,
    )[0]


def _field(psf_reference, stars, shape, *, noise=None, seed=0, threshold=1.0):
    """Return an image, its light without the sky, and its labels.

    ``stars`` holds ``(x, y, flux)`` or ``(x, y, flux, fwhm)``; the labels are
    the connected areas of the light above ``threshold``.
    """
    clean = np.zeros(shape)

    for star in stars:
        x, y, flux = star[:3]
        fwhm = star[3] if len(star) > 3 else FWHM
        column, row = int(math.floor(x + 0.5)), int(math.floor(y + 0.5))
        stamp = _stamp(psf_reference, x - column, y - row, fwhm=fwhm)
        half = stamp.shape[0] // 2
        clean[row - half : row + half + 1, column - half : column + half + 1] += (
            flux * stamp
        )

    image = SKY + clean

    if noise is not None:
        image = image + np.random.default_rng(seed).normal(0.0, noise, shape)

    labels, _ = ndimage.label(clean > threshold)

    return image, clean, labels.astype(np.int32)


def _flux_for_peak(psf_reference, peak):
    """Return the flux of a star centred on a pixel whose peak is ``peak``."""
    return peak / _stamp(psf_reference, 0.0, 0.0).max()


def _select(image, labels, *, target, settings, scale=1.0, limit=None, **maps):
    """Run the selection on an image without excluded pixels."""
    return select_psf_stars(
        image,
        labels=labels,
        excluded=np.zeros(image.shape, dtype=bool),
        sky_level=SKY,
        sky_scale=scale,
        target=target,
        saturation_limit=limit,
        settings=settings,
        **maps,
    )


def _fates(selection_or_record):
    """Return the fate and the cut of every candidate, by label."""
    record = (
        selection_or_record.record
        if isinstance(selection_or_record, StarSelection)
        else selection_or_record
    )

    return {
        entry["label"]: (entry["fate"], entry["cut"])
        for entry in record["candidates"]
    }


def _label_at(labels, x, y):
    """Return the label of the segment under ``(x, y)``."""
    return int(labels[int(np.rint(y)), int(np.rint(x))])


# --- The peak -------------------------------------------------------------------


def _peak_field(psf_reference, peaks, scale):
    """Return a field without noise of stars of the given peaks, in units of s."""
    stars = [
        (60.0 + 70.0 * index, 80.0, _flux_for_peak(psf_reference, peak * scale))
        for index, peak in enumerate(peaks)
    ]
    shape = (160, 70 * len(peaks) + 60)

    return _field(psf_reference, stars, shape), stars


def test_the_peak_is_cut_in_units_of_the_noise_of_the_sky(psf_reference) -> None:
    scale = 2.0
    (image, _, labels), stars = _peak_field(psf_reference, [29.0, 31.0, 200.0], scale)
    settings = StarSelectionSettings(screen="none")

    selection = _select(
        image,
        labels,
        target=(150.0, 80.0),
        settings=settings,
        scale=scale,
        limit=SKY + 300.0,
    )

    fates = _fates(selection)
    names = [_label_at(labels, x, y) for x, y, _ in stars]

    assert fates[names[0]] == ("dropped", "peak_below_minimum")
    assert fates[names[1]] == ("kept", None)
    assert fates[names[2]] == ("dropped", "peak_above_maximum")
    assert [star["label"] for star in selection.stars] == [names[1]]
    assert selection.stars[0]["peak_sigma"] == pytest.approx(31.0, rel=1e-9)
    maximum = selection.record["maximum_peak"]
    assert maximum["source"] == "the saturation limit less the sky level"
    assert maximum["value"] == pytest.approx(300.0)
    assert maximum["value_sigma"] == pytest.approx(150.0)
    assert selection.record["sky"] == {"level": SKY, "scale": scale}


def test_an_empty_pool_names_the_cut_and_its_value_in_both_units(
    psf_reference,
) -> None:
    scale = 2.0
    (image, _, labels), _ = _peak_field(psf_reference, [29.0, 31.0, 40.0], scale)

    with pytest.raises(PSFStageError, match="cuts of the peak") as stop:
        _select(
            image,
            labels,
            target=(150.0, 80.0),
            settings=StarSelectionSettings(screen="none", min_peak_sigma=50.0),
            scale=scale,
            limit=SKY + 300.0,
        )

    message = str(stop.value)

    assert "50 s = 100" in message
    assert "300 = 150 s" in message
    assert "in the units of the image (s = 2)" in message
    assert "3 candidates lie below and 0 above" in message
    assert stop.value.record["counts"]["peak_below_minimum"] == 3


def test_the_maximum_peak_is_declared_or_comes_from_the_saturation_limit(
    psf_reference,
) -> None:
    (image, _, labels), _ = _peak_field(psf_reference, [40.0, 60.0], 1.0)
    target = (100.0, 80.0)

    with pytest.raises(PSFStageError, match="no_saturation_limit_declared") as stop:
        _select(image, labels, target=target, settings=StarSelectionSettings())

    assert "max_peak" in str(stop.value)
    assert stop.value.record["maximum_peak"]["saturation_limit"] is None

    declared = _select(
        image,
        labels,
        target=target,
        settings=StarSelectionSettings(
            screen="none", no_saturation_limit_declared=True
        ),
    )

    assert declared.record["maximum_peak"]["value"] is None
    assert declared.record["limitations"] == [
        {
            "declaration": "no_saturation_limit_declared",
            "reason": "no maximum peak: the image has no saturation limit",
        }
    ]
    assert len(declared.warnings) == 1
    assert len(declared.stars) == 2

    capped = _select(
        image,
        labels,
        target=target,
        settings=StarSelectionSettings(screen="none", max_peak=50.0),
        limit=SKY + 1000.0,
    )

    assert capped.record["maximum_peak"]["source"] == "declared max_peak"
    assert len(capped.stars) == 1
    assert capped.warnings == ()

    with pytest.raises(PSFStageError, match="at or below the sky level") as stop:
        _select(
            image,
            labels,
            target=target,
            settings=StarSelectionSettings(screen="none"),
            limit=SKY,
        )

    assert stop.value.record["maximum_peak"]["saturation_limit"] == SKY


# --- The coverage ---------------------------------------------------------------


def test_the_coverage_drops_shallow_stars_and_holes_and_flags_steps(
    psf_reference,
) -> None:
    positions = [(60.0, 60.0), (140.0, 60.0), (220.0, 60.0), (60.0, 160.0)]
    positions += [(140.0, 160.0), (220.0, 160.0)]
    flux = _flux_for_peak(psf_reference, 200.0)
    image, _, labels = _field(
        psf_reference, [(x, y, flux) for x, y in positions], (220, 280)
    )
    coverage = np.ones(image.shape)
    # A shallow region about the first star, at half of the mode.
    coverage[40:80, 40:80] = 0.5
    # A hole of three pixels in the core of the second star.
    coverage[60, 139:142] = 0.3
    # A step across the third star, two pixels to its right.
    coverage[45:76, 222:236] = 0.7
    # The target lies in a shallow region too.
    coverage[150:171, 50:71] = 0.6
    settings = StarSelectionSettings(
        screen="none",
        min_coverage=0.75,
        core_coverage_fraction=0.6,
        coverage_ratio_limit=1.3,
    )

    selection = _select(
        image,
        labels,
        target=(60.0, 160.0),
        settings=settings,
        limit=SKY + 1e6,
        coverage=coverage,
    )

    fates = _fates(selection)
    names = [_label_at(labels, x, y) for x, y in positions]
    section = selection.record["coverage"]
    width = section["bin_width"]

    assert section["bins"] == COVERAGE_BINS
    assert section["range"] == [0.3, 1.0]
    assert width == pytest.approx(0.7 / COVERAGE_BINS)
    # The mode is the centre of the most populated bin, the last one.
    assert section["mode"] == pytest.approx(1.0 - width / 2.0)
    assert section["target"]["box_median"] == 0.6
    assert fates[names[0]] == ("dropped", "coverage")
    assert fates[names[1]] == ("dropped", "core_coverage")
    assert fates[names[2]] == ("kept", None)
    # The target's own star lies in the shallow region of the target.
    assert fates[names[3]] == ("dropped", "coverage")

    stars = {star["label"]: star for star in selection.stars}
    stepped = stars[names[2]]["coverage"]

    assert stepped["ratio_flag"] is True
    assert stepped["ratio"] == pytest.approx(1.0 / 0.7)
    assert stepped["core_fraction"] == pytest.approx(0.7)
    assert stars[names[4]]["coverage"]["ratio_flag"] is False
    holed = next(
        entry
        for entry in selection.record["candidates"]
        if entry["label"] == names[1]
    )

    assert holed["coverage"]["core_fraction"] == pytest.approx(0.3)
    assert any("below min_coverage" in text for text in selection.warnings)
    assert any("changes across it" in text for text in selection.warnings)


# --- The size class and the order ---------------------------------------------


def test_the_size_class_keeps_the_stars_of_the_target_in_order_of_distance(
    psf_reference,
) -> None:
    offsets = [-125.0, -95.0, -40.0, 30.0, 60.0, 110.0]
    target = (200.0, 100.0)
    positions = [
        (target[0] + dx, 60.0 + 20.0 * index) for index, dx in enumerate(offsets)
    ]
    flux = _flux_for_peak(psf_reference, 200.0)
    image, _, labels = _field(
        psf_reference, [(x, y, flux) for x, y in positions], (200, 400)
    )
    columns = np.arange(image.shape[1], dtype=float)
    # ln psfsize grows by 1e-4 per pixel along x: 0.005 at 50 px from the
    # target.
    size_map = np.broadcast_to(
        1.3 * np.exp(1.0e-4 * (columns - target[0])), image.shape
    ).copy()
    exposures = np.full(image.shape, 4.0)
    exposures[:, :180] = 3.0
    settings = StarSelectionSettings(screen="none", psfsize_tolerance=0.005)

    selection = _select(
        image,
        labels,
        target=target,
        settings=settings,
        limit=SKY + 1e6,
        psf_size=size_map,
        psf_size_exposures=exposures,
    )

    fates = _fates(selection)
    names = [_label_at(labels, x, y) for x, y in positions]
    kept = [names[2], names[3]]
    distances = [math.hypot(x - target[0], y - target[1]) for x, y in positions]
    by_distance = sorted(kept, key=lambda name: distances[names.index(name)])

    assert [star["label"] for star in selection.stars] == by_distance
    assert [fates[name][1] for name in names] == [
        "psf_size_class",
        "psf_size_class",
        None,
        None,
        "psf_size_class",
        "psf_size_class",
    ]
    section = selection.record["psf_size"]

    assert section["target"] == pytest.approx(1.3)
    assert section["target_exposures"] == 4.0
    assert "never the sizes of the stars" in section["rule"]
    assert "0.33 per cent" in section["rule"]
    stars = {star["label"]: star for star in selection.stars}

    assert stars[names[2]]["psf_size_exposures"] == 3.0
    assert stars[names[3]]["psf_size_exposures"] == 4.0
    assert stars[names[2]]["psf_size"] == pytest.approx(1.3 * math.exp(-0.004))


def test_the_radius_keeps_the_nearest_stars_in_order_of_distance(
    psf_reference,
) -> None:
    target = (150.0, 150.0)
    positions = [(60.0, 60.0), (150.0, 90.0), (235.0, 150.0), (150.0, 240.0)]
    positions += [(110.0, 180.0)]
    flux = _flux_for_peak(psf_reference, 200.0)
    image, _, labels = _field(
        psf_reference, [(x, y, flux) for x, y in positions], (300, 300)
    )

    selection = _select(
        image,
        labels,
        target=target,
        settings=StarSelectionSettings(screen="none", radius=95.0),
        limit=SKY + 1e6,
    )

    names = [_label_at(labels, x, y) for x, y in positions]
    fates = _fates(selection)

    assert fates[names[0]] == ("dropped", "radius")
    assert [star["label"] for star in selection.stars] == [
        names[4],
        names[1],
        names[2],
        names[3],
    ]
    assert [star["distance"] for star in selection.stars] == sorted(
        star["distance"] for star in selection.stars
    )
    assert selection.record["psf_size"] is None
    assert selection.record["coverage"] is None


# --- The screen -----------------------------------------------------------------


def test_the_screen_keeps_the_stellar_sequence_and_drops_larger_sources(
    psf_reference,
) -> None:
    positions = [(50.0 + 60.0 * (k % 5), 50.0 + 60.0 * (k // 5)) for k in range(15)]
    rng = np.random.default_rng(3)
    stars = []

    for index, (x, y) in enumerate(positions):
        x += rng.uniform(-0.5, 0.5)
        y += rng.uniform(-0.5, 0.5)
        peak = rng.uniform(150.0, 1500.0)

        if index in (6, 12):
            # Two galaxies: profiles of the same kind, nearly twice as wide.
            flux = 300.0 / _stamp(psf_reference, 0.0, 0.0, fwhm=5.0).max()
            stars.append((x, y, flux, 5.0))
        else:
            stars.append((x, y, _flux_for_peak(psf_reference, peak)))

    image, _, labels = _field(
        psf_reference, stars, (290, 350), noise=1.0, seed=4, threshold=3.0
    )

    selection = _select(
        image,
        labels,
        target=(170.0, 140.0),
        settings=StarSelectionSettings(edge_margin=20),
        limit=SKY + 1e6,
    )

    names = [_label_at(labels, star[0], star[1]) for star in stars]
    galaxies = {names[6], names[12]}
    fates = _fates(selection)
    screen = selection.record["screen"]

    assert screen["outcome"] == "found"
    assert selection.record["screen_rule"] == "size_sequence_v1"
    assert {star["label"] for star in selection.stars} == set(names) - galaxies

    for name in galaxies:
        assert fates[name] == ("dropped", "screen")

    reasons = {
        entry["label"]: entry.get("screen_reason")
        for entry in selection.record["candidates"]
    }

    assert all(reasons[name] not in (None, "member") for name in galaxies)


def test_a_stop_of_the_screen_carries_its_record_and_its_message(
    psf_reference,
) -> None:
    flux = _flux_for_peak(psf_reference, 400.0)
    stars = [(60.0 + 70.0 * index, 70.0, flux) for index in range(4)]
    image, _, labels = _field(
        psf_reference, stars, (140, 340), noise=1.0, seed=5, threshold=3.0
    )

    with pytest.raises(PSFStageError) as stop:
        _select(
            image,
            labels,
            target=(170.0, 70.0),
            settings=StarSelectionSettings(),
            limit=SKY + 1e6,
        )

    record = stop.value.record

    assert record["screen"]["outcome"] == "too_few"
    assert str(stop.value) == screen_stop_message(dict(record["screen"]))
    assert record["counts"]["pool"] == 4


# --- Every candidate --------------------------------------------------------------


def test_every_candidate_is_recorded_with_the_cut_that_dropped_it(
    psf_reference,
) -> None:
    flux = _flux_for_peak(psf_reference, 200.0)
    shape = (240, 420)
    named = {
        "kept_1": (100.0, 60.0, flux),
        "kept_2": (180.0, 60.0, flux),
        "kept_3": (260.0, 60.0, flux),
        "edge": (20.0, 120.0, flux),
        "box": (340.0, 60.0, flux),
        "pair_1": (100.0, 180.0, flux),
        "pair_2": (118.0, 180.0, flux),
        "excluded": (200.0, 180.0, flux),
        "faint": (280.0, 180.0, _flux_for_peak(psf_reference, 10.0)),
    }
    image, clean, labels = _field(psf_reference, list(named.values()), shape)
    # An elongated source: a Gaussian of axis ratio 0.25.
    yy, xx = np.indices(shape)
    elongated = 300.0 * np.exp(
        -0.5 * (((xx - 360.0) / 6.0) ** 2 + ((yy - 180.0) / 1.5) ** 2)
    )
    # A source of four pixels.
    tiny = np.zeros(shape)
    tiny[120:122, 300:302] = 50.0
    image = image + elongated + tiny
    labels, _ = ndimage.label((clean + elongated + tiny) > 1.0)
    excluded = np.zeros(shape, dtype=bool)
    excluded[180, 210] = True
    image[180, 210] = np.nan
    settings = StarSelectionSettings(
        screen="none",
        galaxy_exclusion_box={"xmin": 320.0, "xmax": 360.0, "ymin": 40.0, "ymax": 80.0},
    )

    selection = select_psf_stars(
        image,
        labels=labels,
        excluded=excluded,
        sky_level=SKY,
        sky_scale=1.0,
        target=(200.0, 120.0),
        saturation_limit=SKY + 1e6,
        settings=settings,
    )

    fates = _fates(selection)
    label = {name: _label_at(labels, x, y) for name, (x, y, _) in named.items()}
    label["elongated"] = _label_at(labels, 360.0, 180.0)
    label["tiny"] = _label_at(labels, 300.5, 120.5)

    assert fates[label["kept_1"]] == ("kept", None)
    assert fates[label["kept_2"]] == ("kept", None)
    assert fates[label["kept_3"]] == ("kept", None)
    assert fates[label["edge"]] == ("dropped", "edge")
    assert fates[label["box"]] == ("dropped", "exclusion_box")
    assert fates[label["pair_1"]] == ("dropped", "isolation")
    assert fates[label["pair_2"]] == ("dropped", "isolation")
    assert fates[label["excluded"]] == ("dropped", "excluded_pixels")
    assert fates[label["faint"]] == ("dropped", "peak_below_minimum")
    assert fates[label["elongated"]] == ("dropped", "eccentricity")
    assert fates[label["tiny"]] == ("dropped", "area")
    assert len(fates) == labels.max()
    counts = selection.record["counts"]

    assert counts["sources"] == labels.max()
    assert counts["kept"] == 3
    assert counts["isolation"] == 2
    assert sum(value for key, value in counts.items() if key != "sources") == (
        labels.max()
    )
    assert json.loads(json.dumps(dict(selection.record))) == dict(selection.record)

    for star in selection.stars:
        assert star["half_size"] == 12
        assert star["coverage"] is None


# --- Settings, arguments and digest -------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"min_peak_sigma": 0.0}, ValueError, "positive finite"),
        ({"max_peak": -1.0}, ValueError, "positive finite"),
        ({"max_eccentricity": 1.5}, ValueError, "must not exceed 1"),
        ({"max_elongation": 1.0}, ValueError, "must exceed 1"),
        ({"min_area": 900.0}, ValueError, "below max_area"),
        ({"min_half_size": 20, "max_half_size": 10}, ValueError, "exceeds"),
        ({"isolation_margin": 1.5}, TypeError, "integer"),
        ({"edge_margin": -1}, ValueError, "at least 0"),
        ({"target_n_candidates": 0}, ValueError, "at least 1"),
        ({"core_coverage_fraction": 1.5}, ValueError, r"\(0, 1\]"),
        ({"coverage_ratio_limit": 0.5}, ValueError, "at least 1"),
        ({"screen": "stars"}, ValueError, "must be one of"),
        ({"no_saturation_limit_declared": 1}, TypeError, "bool"),
        ({"galaxy_exclusion_box": {"xmin": 0.0}}, ValueError, "exactly"),
        (
            {
                "galaxy_exclusion_box": {
                    "xmin": 5.0,
                    "xmax": 1.0,
                    "ymin": 0.0,
                    "ymax": 1.0,
                }
            },
            ValueError,
            "xmin <= xmax",
        ),
    ],
)
def test_the_settings_refuse_values_outside_their_range(
    changes, error, message
) -> None:
    with pytest.raises(error, match=message):
        StarSelectionSettings(**changes)


def test_the_settings_and_the_rules_are_records() -> None:
    settings = StarSelectionSettings(
        galaxy_exclusion_box={"xmin": 1, "xmax": 2, "ymin": 3, "ymax": 4}
    )
    words = rule()

    assert json.loads(json.dumps(settings.as_record())) == settings.as_record()
    assert settings.as_record()["galaxy_exclusion_box"] == {
        "xmin": 1.0,
        "xmax": 2.0,
        "ymin": 3.0,
        "ymax": 4.0,
    }
    assert settings.as_record()["target_n_candidates"] == 30
    assert settings.as_record()["min_half_size"] == 12
    assert json.loads(json.dumps(words)) == words
    assert words["coverage_box"] == 5 and words["coverage_bins"] == 256
    assert words["shape_cuts"] == [
        "edge",
        "exclusion_box",
        "area",
        "eccentricity",
        "elongation",
    ]


def test_the_selection_refuses_invalid_arguments(psf_reference) -> None:
    (image, _, labels), _ = _peak_field(psf_reference, [40.0, 60.0], 1.0)
    settings = StarSelectionSettings(screen="none")
    base = {
        "labels": labels,
        "excluded": np.zeros(image.shape, dtype=bool),
        "sky_level": SKY,
        "sky_scale": 1.0,
        "target": (100.0, 80.0),
        "saturation_limit": SKY + 1e6,
        "settings": settings,
    }
    broken = image.copy()
    broken[3, 3] = np.nan

    cases = [
        ({"labels": labels[:, :-1]}, ValueError, "shape of the image"),
        ({"excluded": np.zeros(image.shape)}, TypeError, "booleans"),
        ({"sky_scale": 0.0}, ValueError, "positive finite"),
        ({"target": (1.0, 2.0, 3.0)}, ValueError, "pair"),
        ({"settings": {"screen": "none"}}, TypeError, "StarSelectionSettings"),
        (
            {"settings": StarSelectionSettings(min_coverage=0.5)},
            ValueError,
            "needs a coverage map",
        ),
        ({"psf_size": np.ones(image.shape)}, ValueError, "go together"),
    ]

    for changes, error, message in cases:
        with pytest.raises(error, match=message):
            select_psf_stars(image, **{**base, **changes})

    with pytest.raises(ValueError, match="not finite outside the excluded"):
        select_psf_stars(broken, **base)


def test_the_digest_follows_the_kept_stars(psf_reference) -> None:
    (image, _, labels), _ = _peak_field(psf_reference, [40.0, 60.0, 80.0], 1.0)
    target = (150.0, 80.0)

    def select(**changes):
        settings = StarSelectionSettings(screen="none", **changes)

        return _select(
            image, labels, target=target, settings=settings, limit=SKY + 1e6
        )

    first = select()

    assert select().digest() == first.digest()
    assert select(min_area=11.0).digest() == first.digest()
    assert select(target_n_candidates=2).digest() != first.digest()
    assert len(first.stars) == 3

    with pytest.raises(TypeError):
        first.stars[0]["x"] = 0.0
