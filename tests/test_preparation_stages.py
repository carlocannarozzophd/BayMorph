"""The stages of the new preparation, from the opening to the fitting mask.

These tests run the stages in their order on synthetic images written to FITS
files: the opening, the target, the cutout, the excluded pixels, the sky and
the fitting mask. They check:

- the script of the documentation, run as it is written there;
- that each stage takes only the products of the same image and cutout;
- the products, through the product store and twice from the same file;
- a saturated star with a zeroed core and six plus two diffraction spikes on
  the body of the target: its zeros are excluded, from the detection too, the
  star is never released, and every piece of its spikes that its own light
  lifts above the local excess of the release is masked, as a kept segment or
  as a target source.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import gaussian_filter, label
from scipy.special import gammaincinv

import baymorph.preparation.opening as opening
from baymorph.preparation.contaminants import light_level, local_excess
from baymorph.preparation.cutout import resolve_cutout
from baymorph.preparation.detection import SMOOTHING_SIGMA
from baymorph.preparation.masks import (
    EXCLUDED_STAGE,
    FITTING_MASK_STAGE,
    FittingMask,
    excluded_pixels,
    fitting_mask,
    rebuild_fitting_mask,
)
from baymorph.preparation.opening import open_image
from baymorph.preparation.profile import Ellipse
from baymorph.preparation.sky import SKY_STAGE, Sky, measure_sky
from baymorph.preparation.store import ProductStore
from baymorph.preparation.target import resolve_target

CENTRE = (300.27, 299.87)
"""The target position of the 601-pixel scenes, near the pixel (300, 300)."""

NEIGHBOUR = (25, -20)
"""Offset, in pixels, of the compact neighbour from the target position,
inside the cutout."""

DOCS = Path(__file__).resolve().parents[1] / "docs" / "reference" / "API.md"
"""The page of the documentation that holds the script of the stages."""

SECTION = "## The stages of the new preparation"
"""The heading of the section of that page."""


@pytest.fixture(autouse=True)
def _fresh_headers():
    """Start and end every test without headers kept for reuse."""
    opening.forget_kept_headers()
    yield
    opening.forget_kept_headers()


def _sersic(shape, x0, y0, *, level=15.0, re=8.0, n=1.0, q=0.8, theta=0.4):
    """Return a Sérsic galaxy of ``level`` sky scales at ``re``, noise-free."""
    radius, _ = Ellipse(x0=x0, y0=y0, q=q, theta=theta).coordinates(shape)
    b = gammaincinv(2.0 * n, 0.5)

    return level * np.exp(-b * ((radius / re) ** (1.0 / n) - 1.0))


def _galaxy(seed=1, centre=CENTRE):
    """Return a 601-pixel scene: an exponential galaxy, a compact neighbour
    and noise of unit scale."""
    shape = (601, 601)
    image = _sersic(shape, *centre)
    neighbour = (centre[0] + NEIGHBOUR[0], centre[1] + NEIGHBOUR[1])
    image += _sersic(shape, *neighbour, level=20.0, re=2.0)

    return image + np.random.default_rng(seed).normal(0.0, 1.0, shape)


def _stages(tmp_path: Path, image, position=CENTRE, *, name="image.fits", **cutout):
    """Write ``image`` and run the stages up to the sky."""
    path = tmp_path / name
    fits.PrimaryHDU(np.asarray(image, np.float32)).writeto(path)
    opened = open_image(path, project_root=tmp_path)
    target = resolve_target(opened, {"x": position[0], "y": position[1]})
    settings = {"mode": "auto", **cutout}
    made = resolve_cutout(opened, target, **settings)
    excluded = excluded_pixels(opened, made)
    sky = measure_sky(opened, made, excluded)

    return opened, made, excluded, sky


# --- The script of the documentation ------------------------------------------


def _documented_script() -> str:
    """Return the script of the section on the stages of the documentation."""
    text = DOCS.read_text(encoding="utf-8")
    assert SECTION in text, f"{DOCS} has no section {SECTION!r}."
    section = text.split(SECTION, 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```python\n(.*?)```", section, flags=re.DOTALL)
    assert len(blocks) == 1, "The section on the stages holds one script."

    return blocks[0]


def test_the_documented_script_runs(tmp_path, monkeypatch) -> None:
    # The script runs as written, in a project folder that holds galaxy.fits
    # with a galaxy at the target position it names.
    image = _galaxy(seed=3, centre=(300.0, 300.0))
    fits.PrimaryHDU(image.astype(np.float32)).writeto(tmp_path / "galaxy.fits")
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}

    exec(compile(_documented_script(), str(DOCS), "exec"), namespace)

    opened, mask, sky = namespace["opened"], namespace["mask"], namespace["sky"]
    data, excluded, scale = (
        namespace["data"],
        namespace["excluded_from_fit"],
        namespace["scale"],
    )
    rows, columns = mask.slices

    assert isinstance(mask, FittingMask)
    assert isinstance(sky, Sky)
    assert data.shape == excluded.shape == namespace["cutout"].shape
    assert excluded.dtype == bool
    assert np.array_equal(data, opened.pixels[rows, columns] - sky.level)
    assert np.all(np.isfinite(data[~excluded]))
    # The neighbour, inside the cutout, is masked; the galaxy is not.
    assert excluded[300 + NEIGHBOUR[1] - rows.start, 300 + NEIGHBOUR[0] - columns.start]
    assert not excluded[300 - rows.start, 300 - columns.start]
    # Unit noise on a sky of 0: the tolerances of the sky on pure sky.
    assert scale == sky.scale == pytest.approx(1.0, rel=0.02)
    assert abs(sky.level) < 0.02


# --- The inputs of each stage --------------------------------------------------


def test_each_stage_takes_the_products_of_the_same_image_and_cutout(
    tmp_path,
) -> None:
    opened, made, excluded, sky = _stages(tmp_path, _galaxy())
    other_opened, other, other_excluded, other_sky = _stages(
        tmp_path, _galaxy(seed=2), name="other.fits"
    )

    with pytest.raises(TypeError, match="Cutout"):
        excluded_pixels(opened, made.product())

    with pytest.raises(ValueError, match="other pixels"):
        excluded_pixels(opened, other)

    with pytest.raises(ValueError, match="other pixels"):
        measure_sky(opened, other, excluded)

    with pytest.raises(ValueError, match="another opening or cutout"):
        measure_sky(opened, made, other_excluded)

    with pytest.raises(TypeError, match="ExcludedPixels"):
        measure_sky(opened, made, excluded.product())

    with pytest.raises(ValueError, match="another cutout"):
        fitting_mask(made, other_excluded, sky)

    with pytest.raises(ValueError, match="another cutout or other excluded"):
        fitting_mask(made, excluded, other_sky)

    with pytest.raises(TypeError, match="Sky"):
        fitting_mask(made, excluded, sky.product())

    assert fitting_mask(other, other_excluded, other_sky).identity != (
        fitting_mask(made, excluded, sky).identity
    )


# --- The products ---------------------------------------------------------------


def test_the_products_round_trip_through_the_store(tmp_path) -> None:
    _, made, excluded, sky = _stages(tmp_path, _galaxy())
    mask = fitting_mask(made, excluded, sky)
    store = ProductStore(tmp_path / "products")

    for product in (excluded.product(), sky.product(), mask.product()):
        store.save(product)
        loaded = store.load(product.stage, identity=product.identity)

        assert loaded.identity == product.identity
        assert dict(loaded.record) == dict(product.record)
        assert sorted(loaded.arrays) == sorted(product.arrays)

        for name, array in product.arrays.items():
            assert np.array_equal(loaded.arrays[name], array)

    loaded = store.load(FITTING_MASK_STAGE, identity=mask.identity)

    assert np.array_equal(rebuild_fitting_mask(loaded), mask.pixels)
    assert np.array_equal(loaded.images["fitting_mask"] == 1, mask.pixels)
    assert store.load(EXCLUDED_STAGE, identity=excluded.identity).arrays == {}
    assert sorted(store.load(SKY_STAGE, identity=sky.identity).arrays) == [
        "cutout_negative_outliers",
        "region_negative_outliers",
        "sky_region",
        "spikes",
    ]


def test_the_same_file_gives_the_same_products(tmp_path) -> None:
    image = _galaxy()
    products = []

    for folder in ("first", "second"):
        root = tmp_path / folder
        root.mkdir()
        opening.forget_kept_headers()
        _, made, excluded, sky = _stages(root, image)
        products.append(
            (excluded.product(), sky.product(), fitting_mask(made, excluded, sky))
        )

    (excluded_a, sky_a, mask_a), (excluded_b, sky_b, mask_b) = products

    assert excluded_a.identity == excluded_b.identity
    assert sky_a.identity == sky_b.identity
    assert mask_a.identity == mask_b.identity
    assert dict(sky_a.record) == dict(sky_b.record)
    assert dict(mask_a.record) == dict(mask_b.record)

    for name, array in mask_a.product().arrays.items():
        assert np.array_equal(array, mask_b.product().arrays[name])

    for name, array in sky_a.arrays.items():
        assert np.array_equal(array, sky_b.arrays[name])


# --- A saturated star with diffraction spikes on the target ----------------------

STAR_DISTANCE = 70.0
"""Distance, in pixels, of the star from the target position, inside the
detection of the target."""

STAR_SATURATION = 1000.0
"""The level, in sky scales, at which the light of the star is cut flat."""

ZEROED_SIDE = 5
"""Side, in pixels, of the zeroed core of the star: 25 zeros, fewer than the
pixels without data of the opening need."""


def _spiked_star_on_a_galaxy() -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple]:
    """Return a galaxy with a saturated star on its body.

    The galaxy is a Sérsic of index 4, 2 sky scales at an effective radius
    of 40 pixels. The star, 70 pixels from the target position, has a Moffat
    core cut flat at 1000 sky scales and zeroed over 5 x 5 pixels, as a
    pipeline zeroes a saturated core, and eight diffraction spikes: six of
    60 pixels at 30 + 60 k degrees and two of 30 pixels along x, each a line
    of Gaussian width 0.7 pixels whose light falls as the distance to the
    power -1.5 from 3 pixels out. Unit noise on a sky of 0.

    Returns
    -------
    image, spikes, zeros, star
        The image, the noise-free light of the spikes, the zeroed pixels and
        the star pixel ``(x, y)``.
    """
    shape = (601, 601)
    star = (
        round(CENTRE[0] + STAR_DISTANCE * math.cos(1.0)),
        round(CENTRE[1] + STAR_DISTANCE * math.sin(1.0)),
    )
    rows, columns = np.indices(shape, dtype=float)
    dx, dy = columns - star[0], rows - star[1]
    core = 2000.0 * (1.0 + (dx**2 + dy**2) / (2.0 * 1.6**2)) ** -2.5
    spikes = np.zeros(shape)
    arms = [(math.radians(30.0 + 60.0 * k), 200.0, 60.0) for k in range(6)]
    arms += [(0.0, 60.0, 30.0), (math.pi, 60.0, 30.0)]

    for angle, amplitude, length in arms:
        along = dx * math.cos(angle) + dy * math.sin(angle)
        across = -dx * math.sin(angle) + dy * math.cos(angle)
        on = (along >= 3.0) & (along <= length)
        spikes += np.where(
            on,
            amplitude
            * (np.clip(along, 3.0, None) / 3.0) ** -1.5
            * np.exp(-(across**2) / (2.0 * 0.7**2)),
            0.0,
        )

    zeros = np.zeros(shape, dtype=bool)
    half = ZEROED_SIDE // 2
    zeros[star[1] - half : star[1] + half + 1, star[0] - half : star[0] + half + 1] = (
        True
    )
    image = _sersic(shape, *CENTRE, level=2.0, re=40.0, n=4.0)
    image += np.minimum(core + spikes, STAR_SATURATION)
    image += np.random.default_rng(88).normal(0.0, 1.0, shape)
    image[zeros] = 0.0

    return image, np.where(zeros, 0.0, spikes), zeros, star


def test_a_zeroed_star_with_spikes_on_the_target_is_masked_and_never_released(
    tmp_path,
) -> None:
    image, spikes, zeros, star = _spiked_star_on_a_galaxy()
    _, made, excluded, sky = _stages(tmp_path, image)
    mask = fitting_mask(made, excluded, sky)
    detection, release = made.detection, made.release
    labels = detection.labels
    rows, columns = mask.slices

    # The zeros are excluded from the detection and from the fit.
    assert np.all(detection.excluded[zeros])
    assert np.all(excluded.zeros[zeros])
    assert np.all(mask.components["zeros"][zeros[rows, columns]])

    # The star never leaves the masks: the segments of the ring about its
    # zeroed core are kept, and they are not the target.
    pixel_rows, pixel_columns = np.indices(labels.shape)
    distance = np.hypot(pixel_columns - star[0], pixel_rows - star[1])
    ring = (distance <= 4.5) & ~zeros
    ring_labels = set(np.unique(labels[ring]).tolist())

    assert 0 not in ring_labels
    assert made.selection.label not in ring_labels
    assert ring_labels <= set(release.kept)

    # The pieces of the spikes that their own light, smoothed as the
    # detection smooths, lifts above the local excess of the release, in
    # groups of at least n_pixels, are masked, by a kept segment or as a
    # target source.
    level = light_level(
        detection.smoothed,
        release.ellipse,
        release.level_mask,
        sky=release.sky_plane,
        sky_radius=release.sky_radius,
    )
    excess = local_excess(
        detection.smoothed,
        level,
        release.level_mask,
        release.ellipse,
        noise=detection.noise,
        n_sigma=detection.settings["n_sigma"],
        sky_radius=release.sky_radius,
    ).values
    above = (gaussian_filter(spikes, SMOOTHING_SIGMA) > excess) & ~zeros
    groups, _ = label(above, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(groups.ravel())
    large = np.flatnonzero(sizes >= detection.settings["n_pixels"])
    pieces = np.isin(groups, large[large > 0])[rows, columns]
    covered = mask.components["segments"] | mask.components["target_sources"]

    assert np.count_nonzero(pieces) > 0
    assert np.all(covered[pieces])
