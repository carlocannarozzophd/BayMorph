"""The cut of a star on the common footprint of the empirical PSF builder.

The tests place exact effective PSFs, Moffat profiles of index 2.5 seen
through square pixels (the ``psf_reference`` fixture of ``tests/conftest.py``),
on images with a known sky, and cut them with ``star_window``. They check:

- a star listed across a pixel boundary from its true centre, with a cutout
  as large as its window, is cut about the pixel of its true centre, at its
  true phase (a truth test);
- a window that lies inside its cutout is the slice of the cutout, as it has
  always been;
- each star that cannot be cut is cut by name, never left in with a window
  that is not finite, and a star with room in its cutout is kept up to one
  pixel beyond it;
- the empirical PSF builder records the stars it leaves out, and its stop
  names their cuts.
"""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

from baymorph.pipeline.empirical_psf_builder import (
    WINDOW_CUTS,
    BuilderSettings,
    StarWindowCut,
    build_empirical_psf,
    star_window,
)

SKY = 1000.0
"""Level of the sky of the images."""

STAMP = 20
"""Half-size, in pixels, of the light of each placed star."""


def _light(psf_reference, x, y, *, flux=1.0e4, fwhm=2.8, scale=1.0):
    """Return the light of an exact star centred at ``(x, y)``, and its pixel.

    The light is ``flux`` times the exact effective PSF of a Moffat profile of
    FWHM ``fwhm`` px dilated by ``scale``, on ``2 STAMP + 1`` px about the
    pixel nearest ``(x, y)``.
    """
    column, row = int(math.floor(x + 0.5)), int(math.floor(y + 0.5))
    stamp = psf_reference.samples(
        psf_reference.with_pixel(psf_reference.moffat(fwhm * scale)),
        step=1.0,
        size=2 * STAMP + 1,
        shifts=[(column - x, row - y)],
        aliases=1,
        period=128,
    )[0]

    return flux * stamp, column, row


def _image(psf_reference, stars, shape, **options):
    """Return an image of the sky and exact stars ``(x, y)``, without noise."""
    image = np.full(shape, SKY)

    for x, y in stars:
        light, column, row = _light(psf_reference, x, y, **options)
        top, left = row - STAMP, column - STAMP
        rows = slice(max(top, 0), min(top + 2 * STAMP + 1, shape[0]))
        columns = slice(max(left, 0), min(left + 2 * STAMP + 1, shape[1]))
        image[rows, columns] += light[
            rows.start - top : rows.stop - top,
            columns.start - left : columns.stop - left,
        ]

    return image


def _cut(image, x, y, half_size, half, **options):
    """Return the window of the star listed at ``(x, y)``, or its cut."""
    candidate = {"label": 1, "x": x, "y": y, "half_size": half_size}

    try:
        return star_window(image, candidate, half, (SKY, 1.0), **options)
    except StarWindowCut as cut:
        return cut


def test_a_star_listed_across_a_pixel_boundary_is_cut_about_its_true_centre(
    psf_reference,
) -> None:
    """Exact stars, each listed in a pixel next to that of its true centre.

    25 exact effective Moffat profiles of FWHM 2.8 px at the 5 x 5 true phases
    -0.4 to 0.4 px, each alone on its image without noise, listed 0.6 px from
    the true centre along x, along y or along both, towards the nearer side
    of its pixel, so that the pixel nearest the listed position is a
    neighbour of the pixel of the true centre; the cutout has the half-size
    of the window, 12 px, so the window leaves it by one pixel. Independent
    answer: the true centre and the light placed about its pixel. Each star
    is kept; its window centroid lies within 2e-3 px of the true centre, about
    eight times the largest error of the window centroid on these exact stars,
    2.4e-4 px; its window is centred on the pixel of the true centre, at the
    true phase, and holds the placed light within 1e-9 of its peak (it differs
    by 2e-16).
    """
    half = 12
    grid = [-0.4, -0.2, 0.0, 0.2, 0.4]
    moves = [(0.6, 0.0), (0.0, 0.6), (0.6, 0.6)]

    for index in range(25):
        x = 40.0 - grid[index % 5]
        y = 40.0 - grid[index // 5]
        move_x, move_y = moves[index % 3]
        listed_x = x + math.copysign(move_x, x - round(x)) if move_x else x
        listed_y = y + math.copysign(move_y, y - round(y)) if move_y else y
        image = _image(psf_reference, [(x, y)], (81, 81))
        light, column, row = _light(psf_reference, x, y)
        expected = light[
            STAMP - half : STAMP + half + 1, STAMP - half : STAMP + half + 1
        ]

        assert (round(listed_x), round(listed_y)) != (column, row)

        star = _cut(image, listed_x, listed_y, half, half, excluded=None)

        assert not isinstance(star, StarWindowCut), star
        assert math.hypot(star["x"] - x, star["y"] - y) <= 2.0e-3
        assert star["x"] + star["phase"][0] == pytest.approx(column, abs=1.0e-12)
        assert star["y"] + star["phase"][1] == pytest.approx(row, abs=1.0e-12)
        assert star["phase"][0] == pytest.approx(column - x, abs=2.0e-3)
        assert star["phase"][1] == pytest.approx(row - y, abs=2.0e-3)
        assert np.abs(star["window"] - expected).max() <= 1.0e-9 * expected.max()
        assert star["flux"] == star["window"].sum()


def test_a_window_inside_its_cutout_is_the_slice_of_the_cutout(psf_reference) -> None:
    """A star whose window lies inside its cutout is cut as it always was.

    A star at (40.3, 39.8), listed at its centre, with a cutout of half-size
    14 and a window of 12, and the same star listed 1.4 px away along x, whose
    window still lies inside its cutout: each window is exactly the slice of
    the cutout less the sky about the pixel nearest the centroid, and its flux
    is exactly its sum.
    """
    image = _image(psf_reference, [(40.3, 39.8)], (81, 81))

    for listed_x in (40.3, 41.7):
        star = _cut(image, listed_x, 39.8, 14, 12, excluded=None)
        column, row = int(round(listed_x)), 40
        stamp = np.asarray(image[row - 14 : row + 15, column - 14 : column + 15]) - SKY
        window_x = int(round(star["x"] - column + 14))
        window_y = int(round(star["y"] - row + 14))

        assert np.array_equal(
            star["window"],
            stamp[window_y - 12 : window_y + 13, window_x - 12 : window_x + 13],
        )
        assert star["flux"] == star["window"].sum()


def test_each_star_that_cannot_be_cut_is_cut_by_name(psf_reference) -> None:
    """Each cut of a star, with the star that just escapes it.

    The stars are exact, without noise; the cutout has the half-size of the
    window unless said otherwise, so that a window centred one pixel from the
    centre of the cutout leaves it by one pixel.
    """
    assert WINDOW_CUTS == (
        "cutout_off_image",
        "window_shift",
        "window_off_image",
        "window_excluded",
        "window_isolation",
        "window_flux",
    )

    # The cutout of a star listed 4 px from the edge leaves the image.
    image = _image(psf_reference, [(4.2, 40.0)], (81, 81))

    assert _cut(image, 4.2, 40.0, 12, 12, excluded=None).cut == "cutout_off_image"

    # A centroid two pixels from the listed pixel, with no room: the window
    # would reach two pixels beyond the cutout.
    image = _image(psf_reference, [(40.0, 40.0)], (81, 81))
    cut = _cut(image, 42.0, 40.0, 12, 12, excluded=None)

    assert cut.cut == "window_shift"
    assert "2 px" in cut.reason

    # With two pixels of room the same star is kept up to three pixels from the
    # listed pixel, and cut at four.
    kept = _cut(image, 43.0, 40.0, 14, 12, excluded=None)

    assert not isinstance(kept, StarWindowCut)
    assert kept["x"] == pytest.approx(40.0, abs=2.0e-3)
    assert _cut(image, 44.0, 40.0, 14, 12, excluded=None).cut == "window_shift"

    # A window one pixel beyond its cutout, which starts at column 0, would
    # start at column -1: cut, not wrapped round the image.
    image = _image(psf_reference, [(11.3, 40.0)], (81, 81))
    cut = _cut(image, 11.6, 40.0, 12, 12, excluded=None)

    assert cut.cut == "window_off_image"

    # An excluded pixel without data, NaN, in column 28, that of the window
    # beyond the cutout of columns 29 to 53: cut by name, never a window that is
    # not finite.
    image = _image(psf_reference, [(40.3, 40.0)], (81, 81))
    excluded = np.zeros(image.shape, dtype=bool)
    image[45, 28] = np.nan
    excluded[45, 28] = True
    cut = _cut(image, 40.6, 40.0, 12, 12, excluded=excluded)

    assert cut.cut == "window_excluded"
    assert cut.reason.endswith("excluded pixels: 1")

    # The same pixel not declared excluded: the window holds no finite flux.
    cut = _cut(image, 40.6, 40.0, 12, 12, excluded=None)

    assert cut.cut == "window_flux"
    assert "nan" in cut.reason

    # Another detected source in that column: cut beyond the cutout alone.
    image = _image(psf_reference, [(40.3, 40.0)], (81, 81))
    labels = np.zeros(image.shape, dtype=np.int32)
    labels[36:45, 36:45] = 1
    labels[30:33, 28] = 2
    cut = _cut(image, 40.6, 40.0, 12, 12, excluded=None, labels=labels)

    assert cut.cut == "window_isolation"
    assert cut.reason.endswith("another detected source: 3")
    assert not isinstance(
        _cut(image, 40.3, 40.0, 12, 12, excluded=None, labels=labels), StarWindowCut
    )

    # A source inside the cutout is judged as for every star, whatever the
    # phase: kept.
    labels[30:33, 28] = 0
    labels[30:33, 50] = 2

    assert not isinstance(
        _cut(image, 40.6, 40.0, 12, 12, excluded=None, labels=labels), StarWindowCut
    )

    # A window less the sky with a negative sum: a sky set one unit too high
    # over the 625 pixels of the window, against a star of flux 300.
    image = _image(psf_reference, [(40.0, 40.0)], (81, 81), flux=300.0) - 1.0
    cut = _cut(image, 40.0, 40.0, 12, 12, excluded=None)

    assert cut.cut == "window_flux"

    # A cut survives a copy, as across processes.
    copied = pickle.loads(pickle.dumps(cut))

    assert (copied.cut, copied.reason, str(copied)) == (cut.cut, cut.reason, cut.reason)

    with pytest.raises(ValueError, match="Unknown cut"):
        StarWindowCut("window", "a name that is not a cut")


def test_the_old_builder_records_the_stars_it_leaves_out(psf_reference) -> None:
    """The empirical PSF builder names each star it cannot cut, and why.

    Eight exact stars with a little noise in their sky rings, each with a
    cutout of half-size 12; two of them sit so near the edge that the window
    of the one leaves the image and the cutout of the other does. The build
    keeps six and records the two with their positions, cuts and reasons;
    without its first star five stars are usable, so the build stops, and the
    stop counts the cuts in the order of ``WINDOW_CUTS``, as it does when the
    first star, listed 2 px from its centre, is cut by ``window_shift``.
    """
    rng = np.random.default_rng(712)
    centres = [(30.0 + 40.0 * (k % 3), 30.0 + 40.0 * (k // 3)) for k in range(6)]
    centres = [
        (x + rng.uniform(-0.4, 0.4), y + rng.uniform(-0.4, 0.4)) for x, y in centres
    ]
    edges = [(11.3, 110.2), (8.0, 60.0)]
    image = _image(psf_reference, centres + edges, (125, 125))
    yy, xx = np.indices(image.shape)
    far = np.ones(image.shape, dtype=bool)

    for x, y in centres + edges:
        far &= np.hypot(xx - x, yy - y) > 16.0

    image = image + far * rng.normal(0.0, 1.0e-3, image.shape)
    labels = np.zeros(image.shape, dtype=np.int32)
    settings = BuilderSettings(
        sky_inner_radius=17.0, sky_outer_radius=19.0, support_half_size=14
    )
    listed = [(x, y) for x, y in centres] + [(11.6, 110.2), (8.0, 60.0)]
    candidates = [
        {"label": index + 1, "x": x, "y": y, "half_size": 12}
        for index, (x, y) in enumerate(listed)
    ]

    build = build_empirical_psf(image, candidates, labels, settings)

    assert len(build.stars) == 6
    assert [(item["label"], item["cut"]) for item in build.dropped] == [
        (7, "window_off_image"),
        (8, "cutout_off_image"),
    ]
    assert build.dropped[0]["x"] == 11.6
    assert build.dropped[0]["half_size"] == 12
    assert all(item["reason"] for item in build.dropped)

    with pytest.raises(ValueError) as stop:
        build_empirical_psf(image, candidates[1:], labels, settings)

    assert "Only 5 stars" in str(stop.value)
    assert "1 by cutout_off_image, 1 by window_off_image" in str(stop.value)

    # The counts follow the order of the cuts, not the alphabet: the first
    # star listed 2 px from its centre is cut by window_shift.
    shifted = {**candidates[0], "x": candidates[0]["x"] + 2.0}

    with pytest.raises(ValueError) as stop:
        build_empirical_psf(image, [shifted, *candidates[2:7]], labels, settings)

    assert "Only 4 stars" in str(stop.value)
    assert "1 by window_shift, 1 by window_off_image" in str(stop.value)
