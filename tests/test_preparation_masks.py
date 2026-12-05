"""The masks of the preparation: the curated mask, the zeros and the saturation.

The cases of the curated mask, ``data.mask_path``, are those that the reader
of 0.6 had to meet: a mask of known pixels, a box and a bad column, written as
0/1 bytes, floats, integers with -1 flags, in an extension behind an empty
primary HDU or behind a table, and compressed; masks that are not finite,
three-dimensional, of another shape or missing; a relative path, which is
relative to the project and not to the current directory; and a mask that
marks the good pixels, which is warned about.

The zeros are checked on synthetic files: a floating-point image with a
zeroed core of 49 pixels, a single zero and a zeroed area of 121 pixels, as
it is, tile-compressed by each quantization of Astropy, without ZQUANTIZ and
without loss; an image in integers, plain and scaled by BSCALE; and counts
stored in floating point, with and without one value that is not an integer;
each test states which zeros the file brings back. The saturation limit is
checked on readings built directly, since no configuration declares a sky
level, and on one read from a header.

The masks stage runs after the opening, the target and the cutout, on
synthetic images written to FITS files:

- a galaxy with a saturated star whose core is zeroed over 49 or 121 pixels,
  with a curated mask, with bleeds, without dither and with a saturation less
  a sky level: every zero is excluded, from the detection too, and the star
  is never released;
- a galaxy whose core is cut flat, in a header that gives no saturation: the
  core enters the fit as data, as the record states;
- the modes of ``data.mask_mode``, pixel for pixel, with a zero, a saturated
  pixel, a negative outlier and a pixel without data that the curated mask
  forgets;
- target supports that hold no morphology to fit: a sliver of one row left by
  a curated mask, fewer pixels than the detection accepts, and strips one and
  two pixels wide; and a trail one pixel wide in the image, which the
  smoothing of the detection widens beyond a line, a known limitation;
- the fitting mask rebuilt from its product, the kept segments of the cutout
  stage, the same bytes from two runs and a product altered on disk;
- isolated pixels without data, in every mode.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import gaussian_filter
from scipy.special import gamma, gammaincinv

import baymorph.preparation.opening as opening
from baymorph.core.correlated_noise import FIELD_SEPARATED_GROWTH_PIXELS
from baymorph.preparation.cutout import resolve_cutout
from baymorph.preparation.header import (
    IMAGE_UNIT,
    USABLE_STATUSES,
    HeaderQuantity,
    HeaderReading,
    read_header,
    validate_declarations,
)
from baymorph.preparation.masks import (
    ALWAYS_EXCLUDED,
    CURATED_STAGE,
    EVIDENCE_STATEMENT,
    EXCLUDED_STAGE,
    FITTING_MASK_STAGE,
    NO_SATURATION_LIMIT,
    QUANTIZATION_METHODS,
    SATURATION_ALONE,
    SATURATION_LESS_SKY,
    SATURATION_PROTECTION,
    CuratedMask,
    ExcludedPixels,
    FittingMask,
    ZeroPixels,
    _degenerate_support,
    _quantization_of_header,
    curated_from_settings,
    excluded_pixels,
    fitting_mask,
    quantization,
    read_curated_mask,
    rebuild_fitting_mask,
    saturation_limit,
    zero_pixels,
)
from baymorph.preparation.opening import NO_DATA_MIN_ZERO_PIXELS, open_image
from baymorph.preparation.profile import Ellipse, grown
from baymorph.preparation.schema import read_preparation_settings
from baymorph.preparation.sky import measure_sky
from baymorph.preparation.store import CorruptProductError, ProductStore, StageProduct
from baymorph.preparation.target import resolve_target

SHAPE = (120, 100)


@pytest.fixture(autouse=True)
def _fresh_headers():
    """Start and end every test without headers kept for reuse."""
    opening.forget_kept_headers()
    yield
    opening.forget_kept_headers()


def _truth() -> np.ndarray:
    """Return the curated pixels: a box over a star and a bad column."""
    mask = np.zeros(SHAPE, dtype=bool)
    mask[30:45, 70:85] = True
    mask[:, 12:14] = True

    return mask


REGION = {
    "region": {"size": 70.0},
    "target_position": {"x": 50.0, "y": 65.0},
    "pixel_scale": 1.0,
}
"""A working region of 70 pixels about (50, 65), at 1 arcsec per pixel."""


def _opened(tmp_path: Path, **settings):
    """Write an image of noise, unless it exists, and open it."""
    path = tmp_path / "image.fits"

    if not path.exists():
        image = np.random.default_rng(1).normal(0.0, 1.0, SHAPE).astype(np.float32)
        fits.PrimaryHDU(image).writeto(path)

    return open_image(path, project_root=tmp_path, **settings)


def _window(opened):
    """Return the slices of the working region in the whole image."""
    region = opened.region

    return slice(region.ymin, region.ymax), slice(region.xmin, region.xmax)


def _write(path: Path, values, *, layout: str = "primary") -> Path:
    """Write a mask as the primary HDU, behind an empty primary, or a table."""
    image = np.asarray(values)

    if layout == "primary":
        fits.PrimaryHDU(image).writeto(path)
    elif layout == "extension":
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(image, name="MASK")]).writeto(
            path
        )
    else:
        table = fits.BinTableHDU.from_columns(
            [fits.Column(name="a", format="E", array=np.zeros(3))], name="TAB"
        )
        fits.HDUList(
            [fits.PrimaryHDU(), table, fits.ImageHDU(image, name="MASK")]
        ).writeto(path)

    return path


@pytest.mark.parametrize(
    "values",
    [
        _truth().astype(np.uint8),
        _truth().astype(np.float32),
        np.where(_truth(), -1, 0).astype(np.int16),
    ],
    ids=["uint8", "float32", "int16_minus_one"],
)
def test_non_zero_pixels_are_excluded(tmp_path, values) -> None:
    opened = _opened(tmp_path)
    path = _write(tmp_path / "mask.fits", values)

    curated = read_curated_mask(path, opened, project_root=tmp_path)

    assert isinstance(curated, CuratedMask)
    assert np.array_equal(curated.pixels, _truth())
    assert curated.pixels.dtype == bool
    assert not curated.pixels.flags.writeable
    assert curated.excluded_pixels == int(_truth().sum())
    assert curated.hdu_index == 0
    assert curated.warnings == ()


@pytest.mark.parametrize("layout", ["extension", "behind_a_table"])
def test_the_hdu_is_chosen_as_for_the_image(tmp_path, layout) -> None:
    opened = _opened(tmp_path)
    path = _write(tmp_path / "mask.fits", _truth().astype(np.uint8), layout=layout)

    curated = read_curated_mask(path, opened, project_root=tmp_path)

    assert np.array_equal(curated.pixels, _truth())
    assert curated.hdu_index == (1 if layout == "extension" else 2)
    assert curated.record["hdu"]["name"] == "MASK"


def test_a_compressed_mask_is_read_on_the_working_region(tmp_path) -> None:
    opened = _opened(tmp_path, **REGION)
    plain = _write(tmp_path / "mask.fits", _truth().astype(np.uint8))
    compressed = tmp_path / "mask.fits.gz"

    with plain.open("rb") as source, gzip.open(compressed, "wb") as target:
        shutil.copyfileobj(source, target)

    curated = read_curated_mask(compressed, opened, project_root=tmp_path)

    assert opened.region is not None
    assert curated.pixels.shape == opened.pixels.shape
    assert np.array_equal(curated.pixels, _truth()[_window(opened)])
    assert np.any(curated.pixels) and not np.all(curated.pixels)
    assert curated.record["region"] == opened.region.as_dict()


@pytest.mark.parametrize(
    "values, message",
    [
        (np.where(_truth(), np.nan, 0.0).astype(np.float32), "not finite"),
        (_truth().astype(np.uint8)[None, :, :], "no two-dimensional image"),
        (_truth().astype(np.uint8)[:100, :90], "shape of the whole image"),
    ],
    ids=["nan", "three_dimensional", "other_shape"],
)
def test_a_mask_that_cannot_be_used_is_refused(tmp_path, values, message) -> None:
    opened = _opened(tmp_path)
    path = _write(tmp_path / "mask.fits", values)

    with pytest.raises(ValueError, match=message):
        read_curated_mask(path, opened, project_root=tmp_path)


def test_a_missing_mask_names_the_project_folder(tmp_path) -> None:
    opened = _opened(tmp_path)

    with pytest.raises(FileNotFoundError, match="relative to the project folder"):
        read_curated_mask("data/none.fits", opened, project_root=tmp_path)


def test_a_relative_path_is_relative_to_the_project(tmp_path, monkeypatch) -> None:
    project = tmp_path / "project"
    elsewhere = tmp_path / "elsewhere"
    (project / "data").mkdir(parents=True)
    (elsewhere / "data").mkdir(parents=True)
    opened = _opened(project)
    _write(project / "data" / "mask.fits", _truth().astype(np.uint8))
    decoy = np.zeros(SHAPE, dtype=np.uint8)
    _write(elsewhere / "data" / "mask.fits", decoy)
    monkeypatch.chdir(elsewhere)

    curated = read_curated_mask("data/mask.fits", opened, project_root=project)

    assert np.array_equal(curated.pixels, _truth())
    assert curated.record["file"]["path"] == "data/mask.fits"


def test_a_mask_that_excludes_most_of_the_region_is_warned_about(tmp_path) -> None:
    opened = _opened(tmp_path)
    path = _write(tmp_path / "mask.fits", (~_truth()).astype(np.uint8))

    curated = read_curated_mask(path, opened, project_root=tmp_path)

    assert len(curated.warnings) == 1
    assert "must be inverted" in curated.warnings[0]
    assert curated.record["warnings"] == list(curated.warnings)


def test_the_identity_follows_the_content_and_the_region(tmp_path) -> None:
    opened = _opened(tmp_path)
    first = _write(tmp_path / "first.fits", _truth().astype(np.uint8))
    copy = tmp_path / "copy.fits"
    shutil.copyfile(first, copy)
    other = _truth().copy()
    other[0, 0] = True
    changed = _write(tmp_path / "changed.fits", other.astype(np.uint8))

    identity = read_curated_mask(first, opened, project_root=tmp_path).identity
    region = _opened(tmp_path, **REGION)

    assert read_curated_mask(copy, opened, project_root=tmp_path).identity == identity
    assert (
        read_curated_mask(changed, opened, project_root=tmp_path).identity != identity
    )
    assert read_curated_mask(first, region, project_root=tmp_path).identity != identity


def test_the_record_is_json_serializable(tmp_path) -> None:
    opened = _opened(tmp_path)
    path = _write(tmp_path / "mask.fits", _truth().astype(np.uint8))

    record = json.loads(
        json.dumps(dict(read_curated_mask(path, opened, project_root=tmp_path).record))
    )

    assert record["stage"] == CURATED_STAGE
    assert record["excluded_pixels"] == int(_truth().sum())
    assert record["rule"] == "non-zero pixels are excluded"


def test_a_configuration_without_a_mask_reads_none(tmp_path) -> None:
    opened = _opened(tmp_path)
    settings = read_preparation_settings(
        {
            "object": {"name": "galaxy"},
            "data": {"image_path": "image.fits", "target_position": "center"},
            "outputs": {"root": "runs"},
        }
    )

    assert curated_from_settings(settings, opened, project_root=tmp_path) is None


def test_a_configuration_with_a_mask_reads_it(tmp_path) -> None:
    opened = _opened(tmp_path)
    _write(tmp_path / "mask.fits", _truth().astype(np.uint8))
    settings = read_preparation_settings(
        {
            "object": {"name": "galaxy"},
            "data": {
                "image_path": "image.fits",
                "target_position": "center",
                "mask_path": "mask.fits",
            },
            "outputs": {"root": "runs"},
        }
    )

    curated = curated_from_settings(settings, opened, project_root=tmp_path)

    assert np.array_equal(curated.pixels, _truth())


def test_the_reader_takes_the_product_of_the_opening(tmp_path) -> None:
    path = _write(tmp_path / "mask.fits", _truth().astype(np.uint8))

    with pytest.raises(TypeError, match="OpenedObservation"):
        read_curated_mask(path, object(), project_root=tmp_path)


# --- The zeros -------------------------------------------------------------------


def _zeroed() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return an image of noise with zeroed areas, and the areas.

    A zeroed core of 49 pixels and a single zero lie inside the working
    region of ``REGION``; an area of 121 pixels, which the opening makes
    pixels without data, lies outside it.
    """
    image = np.random.default_rng(31).normal(0.0, 1.0, SHAPE).astype(np.float32)
    areas = {name: np.zeros(SHAPE, dtype=bool) for name in ("core", "single", "large")}
    areas["core"][40:47, 60:67] = True
    areas["single"][90, 20] = True
    areas["large"][10:21, 10:21] = True

    for area in areas.values():
        image[area] = 0.0

    return image, areas


AS_WRITTEN = "as written"
"""The card ZQUANTIZ of a compressed image as Astropy writes it."""


def _set_zquantiz(path: Path, value: str | None) -> None:
    """Set the card ZQUANTIZ of the compressed image of a file, or remove it
    when None. Astropy 8.0.1 writes ZQUANTIZ = 'NO_DITHER' for a quantization
    without dither and for a floating-point image compressed without loss;
    8.0.3 writes no card, which its reader takes as NO_DITHER."""
    with fits.open(path, mode="update", disable_image_compression=True) as hdul:
        if value is None:
            hdul[1].header.pop("ZQUANTIZ", None)
        else:
            hdul[1].header["ZQUANTIZ"] = value


def _open_zeroed(
    tmp_path: Path, name: str, compression=None, zquantiz=AS_WRITTEN, **settings
):
    """Write the zeroed image, tile-compressed by ``compression`` when given,
    with the card ZQUANTIZ set to ``zquantiz`` unless it is :data:`AS_WRITTEN`,
    and open it."""
    image, areas = _zeroed()
    path = tmp_path / name

    if compression is None:
        fits.PrimaryHDU(image).writeto(path)
    else:
        fits.HDUList(
            [fits.PrimaryHDU(), fits.CompImageHDU(image, **compression)]
        ).writeto(path)

        if zquantiz != AS_WRITTEN:
            _set_zquantiz(path, zquantiz)

    return open_image(path, project_root=tmp_path, **settings), image, areas


NO_DITHER = {"compression_type": "RICE_1", "quantize_method": -1, "dither_seed": 7}
"""Astropy's default quantization, without dither; the seed is not used."""


def test_the_zeros_of_a_floating_point_image_are_excluded_whatever_their_area(
    tmp_path,
) -> None:
    opened, image, areas = _open_zeroed(tmp_path, "image.fits")
    data_pixels = SHAPE[0] * SHAPE[1] - 121

    zeros = zero_pixels(opened)

    # The file brings back every zero; the opening makes the area of 121
    # pixels pixels without data, and the zeros of the rule are the others.
    assert np.array_equal(opened.pixels == 0.0, image == 0.0)
    assert np.array_equal(opened.no_data, areas["large"])
    assert quantization(opened) is None
    assert isinstance(zeros, ZeroPixels)
    assert zeros.excluded
    assert np.array_equal(zeros.pixels, areas["core"] | areas["single"])
    assert zeros.pixels.dtype == bool
    assert not zeros.pixels.flags.writeable
    assert (zeros.zeros, zeros.data_pixels) == (50, data_pixels)
    assert zeros.share == pytest.approx(50 / data_pixels, rel=1e-12)
    assert zeros.limit is None and zeros.warning is None

    record = json.loads(json.dumps(zeros.as_dict()))

    assert record["excluded"] is True
    assert record["excluded_pixels"] == 50
    assert record["quantization"] is None


def test_the_zeros_are_found_on_the_working_region(tmp_path) -> None:
    opened, _, areas = _open_zeroed(tmp_path, "image.fits", **REGION)

    zeros = zero_pixels(opened)

    assert opened.region is not None
    assert zeros.pixels.shape == opened.pixels.shape
    assert np.array_equal(
        zeros.pixels, (areas["core"] | areas["single"])[_window(opened)]
    )
    assert zeros.zeros == 50


@pytest.mark.parametrize("compressed", [False, True], ids=["plain", "tile_compressed"])
def test_an_integer_image_keeps_its_zeros_as_data(tmp_path, compressed) -> None:
    image = np.random.default_rng(5).poisson(3.0, SHAPE).astype(np.int16)
    path = tmp_path / "counts.fits"

    if compressed:
        fits.HDUList(
            [fits.PrimaryHDU(), fits.CompImageHDU(image, compression_type="RICE_1")]
        ).writeto(path)
    else:
        fits.PrimaryHDU(image).writeto(path)

    opened = open_image(path, project_root=tmp_path)

    zeros = zero_pixels(opened)

    assert not opened.floating_point
    assert quantization(opened) is None
    assert not zeros.excluded
    assert not np.any(zeros.pixels)
    assert zeros.zeros == int(np.count_nonzero(image == 0)) > 0
    assert zeros.share == pytest.approx(zeros.zeros / image.size, rel=1e-12)
    assert "integers" in zeros.reason
    # The zeros kept are warned about: in an image stored in integers the
    # opening takes no area of zeros as pixels without data, so a zeroed area
    # of any size would enter the fit.
    assert f"its {zeros.zeros} exact zeros" in zeros.warning
    assert "of any size" in zeros.warning and "data.mask_path" in zeros.warning


def test_an_integer_image_scaled_by_bscale_keeps_its_zeros_as_data(tmp_path) -> None:
    # Integers scaled by BSCALE 0.25 come back from Astropy as quarters in
    # floating point: the type stored in the header, BITPIX 16, decides, and
    # the zeros, about a tenth of the pixels, stay data with the warning.
    stored = np.round(4.0 * np.random.default_rng(5).normal(0.0, 1.0, SHAPE))
    hdu = fits.PrimaryHDU((0.25 * stored).astype(np.float32))
    hdu.scale("int16", bscale=0.25, bzero=0.0)
    hdu.writeto(tmp_path / "scaled.fits")

    with fits.open(tmp_path / "scaled.fits", do_not_scale_image_data=True) as hdul:
        assert (hdul[0].header["BITPIX"], hdul[0].header["BSCALE"]) == (16, 0.25)
        assert np.array_equal(hdul[0].data, stored)

    opened = open_image(tmp_path / "scaled.fits", project_root=tmp_path)

    zeros = zero_pixels(opened)

    assert not opened.floating_point
    assert np.array_equal(opened.pixels, 0.25 * stored)
    assert not np.all(np.floor(opened.pixels) == opened.pixels)
    assert not zeros.excluded and not np.any(zeros.pixels)
    assert zeros.zeros == int(np.count_nonzero(stored == 0)) > 0
    assert "BSCALE" in zeros.reason
    assert f"its {zeros.zeros} exact zeros" in zeros.warning
    assert "of any size" in zeros.warning


def test_a_float_image_with_one_non_integer_value_excludes_its_zeros(tmp_path) -> None:
    # Counts of 3 per pixel stored in floating point hold only integer values,
    # so their zeros, about e**-3 = 5 % of the pixels, stay data with the
    # warning; half a count added to one pixel makes the values continuous,
    # and the zeros are excluded without a warning.
    counts = np.random.default_rng(5).poisson(3.0, SHAPE).astype(np.float32)
    shifted = counts.copy()
    shifted[np.unravel_index(np.flatnonzero(counts)[0], SHAPE)] += 0.5
    fits.PrimaryHDU(counts).writeto(tmp_path / "counts.fits")
    fits.PrimaryHDU(shifted).writeto(tmp_path / "shifted.fits")

    kept = zero_pixels(open_image(tmp_path / "counts.fits", project_root=tmp_path))
    opened = open_image(tmp_path / "shifted.fits", project_root=tmp_path)
    zeros = zero_pixels(opened)

    assert kept.integer_valued is True and kept.excluded is False
    assert not np.any(kept.pixels)
    assert kept.zeros == int(np.count_nonzero(counts == 0)) > 0.04 * counts.size
    assert f"its {kept.zeros} exact zeros" in kept.warning
    assert "only integer values" in kept.warning
    assert opened.floating_point and quantization(opened) is None
    assert not np.any(opened.no_data)
    assert zeros.integer_valued is False and zeros.excluded is True
    assert zeros.warning is None
    assert np.array_equal(zeros.pixels, shifted == 0.0)
    assert zeros.zeros == kept.zeros
    assert json.loads(json.dumps(zeros.as_dict()))["integer_valued"] is False


@pytest.mark.parametrize("zquantiz", ["NO_DITHER", None])
def test_without_dither_the_zeros_are_kept_as_data_with_a_warning(
    tmp_path, zquantiz
) -> None:
    # With the card ZQUANTIZ = 'NO_DITHER' and without it, as Astropy writes
    # either: the reader takes both as a quantization without dither.
    opened, image, areas = _open_zeroed(
        tmp_path, "no_dither.fits", NO_DITHER, zquantiz=zquantiz
    )
    written = image == 0.0
    read = opened.pixels == 0.0

    zeros = zero_pixels(opened)

    # Every zero written comes back as a zero, and so do real values near 0.
    assert np.all(read[written])
    real = int(np.count_nonzero(read & ~written))
    assert real > 0
    assert np.array_equal(opened.no_data, areas["large"])
    assert quantization(opened) == "NO_DITHER"
    assert zeros.zquantiz == zquantiz
    assert not zeros.excluded
    assert not np.any(zeros.pixels)
    assert zeros.zeros == 50 + real
    assert zeros.share == pytest.approx((50 + real) / zeros.data_pixels, rel=1e-12)
    assert zeros.warning.startswith("The image is quantized without dither (")
    assert ("ZQUANTIZ = 'NO_DITHER'" in zeros.warning) == (zquantiz is not None)
    assert ("no ZQUANTIZ" in zeros.warning) == (zquantiz is None)
    assert f"fewer than {NO_DATA_MIN_ZERO_PIXELS} pixels" in zeros.warning
    assert json.loads(json.dumps(zeros.as_dict()))["warning"] == zeros.warning


def test_subtractive_dither_1_keeps_no_zero_and_the_record_states_the_limit(
    tmp_path,
) -> None:
    dither_1 = {"compression_type": "RICE_1", "quantize_method": 1, "dither_seed": 7}
    opened, image, _ = _open_zeroed(tmp_path, "dither_1.fits", dither_1)

    zeros = zero_pixels(opened)

    # No zero comes back: the zeroed areas, the area of 121 pixels included,
    # come back as small values that no rule finds.
    assert not np.any(opened.pixels == 0.0)
    assert not np.any(opened.no_data)
    assert np.max(np.abs(opened.pixels[image == 0.0])) < 0.1
    assert quantization(opened) == "SUBTRACTIVE_DITHER_1"
    assert zeros.excluded
    assert zeros.zeros == 0
    assert not np.any(zeros.pixels)
    assert "SUBTRACTIVE_DITHER_1" in zeros.limit
    assert zeros.warning is None


def test_subtractive_dither_2_keeps_the_zeros_and_they_are_excluded(tmp_path) -> None:
    dither_2 = {"compression_type": "RICE_1", "quantize_method": 2, "dither_seed": 7}
    opened, image, areas = _open_zeroed(tmp_path, "dither_2.fits", dither_2)

    zeros = zero_pixels(opened)

    # Exactly the zeros written come back as zeros.
    assert np.array_equal(opened.pixels == 0.0, image == 0.0)
    assert np.array_equal(opened.no_data, areas["large"])
    assert quantization(opened) == "SUBTRACTIVE_DITHER_2"
    assert zeros.excluded
    assert np.array_equal(zeros.pixels, areas["core"] | areas["single"])
    assert zeros.limit is None and zeros.warning is None


def test_a_quantized_image_without_zquantiz_is_read_without_dither(tmp_path) -> None:
    original, _, _ = _open_zeroed(tmp_path, "no_dither.fits", NO_DITHER)
    path = tmp_path / "no_zquantiz.fits"
    shutil.copyfile(tmp_path / "no_dither.fits", path)

    _set_zquantiz(path, None)

    with fits.open(path, disable_image_compression=True) as hdul:
        assert "ZQUANTIZ" not in hdul[1].header

    opened = open_image(path, project_root=tmp_path)

    zeros = zero_pixels(opened)

    assert np.array_equal(opened.pixels, original.pixels)
    assert quantization(opened) == "NO_DITHER"
    assert zeros.zquantiz is None
    assert not zeros.excluded
    assert zeros.zeros == zero_pixels(original).zeros
    assert "no ZQUANTIZ" in zeros.warning


@pytest.mark.parametrize("zquantiz", ["NO_DITHER", None])
def test_a_floating_point_image_compressed_without_loss_is_not_quantized(
    tmp_path, zquantiz
) -> None:
    lossless = {"compression_type": "GZIP_1", "quantize_level": 0.0}
    opened, image, areas = _open_zeroed(
        tmp_path, "lossless.fits", lossless, zquantiz=zquantiz
    )

    # Astropy 8.0.1 writes ZQUANTIZ = 'NO_DITHER' there too and 8.0.3 no
    # card; neither writes the scales of a quantization, and every value is
    # kept, so the image is not quantized either way.
    with fits.open(tmp_path / "lossless.fits", disable_image_compression=True) as hdul:
        header = hdul[1].header
        columns = [
            header[f"TTYPE{number}"] for number in range(1, header["TFIELDS"] + 1)
        ]

    zeros = zero_pixels(opened)

    assert header.get("ZQUANTIZ") == zquantiz
    assert "ZSCALE" not in columns
    assert np.array_equal(opened.pixels, image)
    assert quantization(opened) is None
    assert zeros.zquantiz == zquantiz
    assert zeros.excluded
    assert np.array_equal(zeros.pixels, areas["core"] | areas["single"])


def _compressed_header(**cards) -> fits.Header:
    """Return the header of a tile-compressed floating-point image without
    scales; a card given as None is removed."""
    header = fits.Header()
    header["ZIMAGE"] = True
    header["ZBITPIX"] = -32
    header["TFIELDS"] = 1
    header["TTYPE1"] = "COMPRESSED_DATA"

    for key, value in cards.items():
        if value is None:
            del header[key]
        else:
            header[key] = value

    return header


@pytest.mark.parametrize(
    "cards, expected",
    [
        (
            {"ZQUANTIZ": "SUBTRACTIVE_DITHER_2", "TFIELDS": 2, "TTYPE2": "ZSCALE"},
            ("SUBTRACTIVE_DITHER_2", "SUBTRACTIVE_DITHER_2"),
        ),
        ({"ZSCALE": 0.05}, ("NO_DITHER", None)),
        ({"ZQUANTIZ": "NONE"}, (None, "NONE")),
        ({"ZQUANTIZ": "NO_DITHER"}, (None, "NO_DITHER")),
        (
            {"ZBITPIX": 16, "ZSCALE": 0.05, "ZQUANTIZ": "SUBTRACTIVE_DITHER_1"},
            (None, "SUBTRACTIVE_DITHER_1"),
        ),
    ],
    ids=[
        "scale_column",
        "scale_keyword_without_zquantiz",
        "none",
        "lossless",
        "integer_image",
    ],
)
def test_the_quantization_is_read_from_the_compressed_header(cards, expected) -> None:
    assert QUANTIZATION_METHODS == (
        "NO_DITHER",
        "SUBTRACTIVE_DITHER_1",
        "SUBTRACTIVE_DITHER_2",
    )
    assert _quantization_of_header(_compressed_header(**cards), "a header") == expected


@pytest.mark.parametrize(
    "cards, message",
    [
        ({"ZQUANTIZ": "NONE", "ZSCALE": 0.05}, "declares no quantization"),
        ({"ZQUANTIZ": "DITHER", "ZSCALE": 0.05}, "none of NO_DITHER"),
        ({"ZQUANTIZ": 1, "ZSCALE": 0.05}, "name of a method"),
        ({"ZBITPIX": None}, "integer ZBITPIX"),
        ({"ZIMAGE": None}, "ZIMAGE"),
    ],
    ids=["none_with_scales", "unknown", "not_a_name", "no_zbitpix", "no_zimage"],
)
def test_a_compressed_header_that_cannot_be_read_is_refused(cards, message) -> None:
    with pytest.raises(ValueError, match=message):
        _quantization_of_header(_compressed_header(**cards), "a header")


def test_the_zeros_take_the_product_of_the_opening() -> None:
    with pytest.raises(TypeError, match="OpenedObservation"):
        zero_pixels(object())

    with pytest.raises(TypeError, match="OpenedObservation"):
        quantization(object())


# --- The saturation --------------------------------------------------------------


def _quantity(
    name: str, value: float, *, status: str = "explicit", unit: str | None = IMAGE_UNIT
) -> HeaderQuantity:
    """Return a quantity as a reading holds it: a value only when usable."""
    usable = status in USABLE_STATUSES

    return HeaderQuantity(
        name=name,
        status=status,
        value=value if usable else None,
        unit=unit if usable else None,
        keyword=name.upper(),
        raw_value=value,
    )


def _reading(saturation: HeaderQuantity, sky_level: HeaderQuantity) -> HeaderReading:
    """Return a reading that holds the two quantities of the limit."""
    return HeaderReading(
        conventions=("synthetic",),
        quantities={"saturation": saturation, "sky_level": sky_level},
    )


def test_the_saturation_limit_is_the_saturation_less_the_sky_level() -> None:
    reading = _reading(_quantity("saturation", 50000.0), _quantity("sky_level", 1200.0))

    limit, record = saturation_limit(reading)

    assert limit == 48800.0
    assert record["case"] == SATURATION_LESS_SKY
    assert (record["limit"], record["unit"]) == (48800.0, IMAGE_UNIT)
    assert record["saturation"]["used"] and record["sky_level"]["used"]
    assert json.loads(json.dumps(record)) == record


@pytest.mark.parametrize("status", ["ambiguous", "missing"])
def test_a_sky_level_that_is_not_usable_counts_as_zero(status) -> None:
    reading = _reading(
        _quantity("saturation", 50000.0), _quantity("sky_level", 1200.0, status=status)
    )

    limit, record = saturation_limit(reading)

    assert limit == 50000.0
    assert record["case"] == SATURATION_ALONE
    assert f"its status is {status!r}" in record["why"]
    assert record["saturation"]["used"] and not record["sky_level"]["used"]


def test_without_a_usable_saturation_there_is_no_limit() -> None:
    reading = _reading(
        _quantity("saturation", 50000.0, status="ambiguous"),
        _quantity("sky_level", 1200.0),
    )

    limit, record = saturation_limit(reading)

    assert limit is None
    assert record["case"] == NO_SATURATION_LIMIT
    assert record["limit"] is None
    assert "only protection" in record["why"]
    assert not record["saturation"]["used"] and not record["sky_level"]["used"]


def test_a_value_in_another_unit_than_that_of_the_image_does_not_count() -> None:
    in_adu = {"status": "convention", "unit": "adu"}

    # A saturation in ADU gives no limit; a sky level in ADU counts as 0.
    limit, record = saturation_limit(
        _reading(
            _quantity("saturation", 65535.0, **in_adu), _quantity("sky_level", 1.0)
        )
    )

    assert limit is None
    assert record["case"] == NO_SATURATION_LIMIT
    assert "its unit is 'adu'" in record["why"]

    limit, record = saturation_limit(
        _reading(
            _quantity("saturation", 50000.0), _quantity("sky_level", 1.0, **in_adu)
        )
    )

    assert limit == 50000.0
    assert record["case"] == SATURATION_ALONE
    assert "its unit is 'adu'" in record["why"]


def test_the_saturation_of_a_header_counts_only_in_the_unit_of_the_image() -> None:
    def header(**cards) -> fits.Header:
        written = fits.Header()
        written["NAXIS"] = 2
        written["NAXIS1"] = 10
        written["NAXIS2"] = 10

        for key, value in cards.items():
            written[key] = value

        return written

    # SATURATE is a level of an image in counts, not of one in electrons per
    # second; a declared saturation is in the unit of the image.
    counts, record = saturation_limit(
        read_header(header(BUNIT="ADU", SATURATE=60000.0))
    )

    assert counts == 60000.0
    assert record["case"] == SATURATION_ALONE
    assert record["saturation"]["keyword"] == "SATURATE"
    assert record["sky_level"]["status"] == "missing"

    rate, record = saturation_limit(
        read_header(header(BUNIT="ELECTRONS/S", SATURATE=60000.0))
    )

    assert rate is None
    assert record["case"] == NO_SATURATION_LIMIT

    declared, record = saturation_limit(
        read_header(
            header(BUNIT="ELECTRONS/S", SATURATE=6.0),
            declarations=validate_declarations({"saturation": 5000.0}),
        )
    )

    assert declared == 5000.0
    assert record["saturation"]["status"] == "declared"


@pytest.mark.parametrize("sky", [50000.0, 60000.0])
def test_a_saturation_at_or_below_the_sky_level_is_refused(sky) -> None:
    reading = _reading(_quantity("saturation", 50000.0), _quantity("sky_level", sky))

    with pytest.raises(ValueError, match="not a positive level"):
        saturation_limit(reading)


def test_the_saturation_limit_reads_a_whole_header_reading() -> None:
    with pytest.raises(TypeError, match="HeaderReading"):
        saturation_limit({"saturation": 50000.0})

    lacking = HeaderReading(
        conventions=(), quantities={"saturation": _quantity("saturation", 50000.0)}
    )

    with pytest.raises(ValueError, match="sky_level"):
        saturation_limit(lacking)


# --- The masks stage: scenes -----------------------------------------------------


def _sersic_flux(shape, *, x0, y0, flux, re, n, q=1.0, theta=0.0) -> np.ndarray:
    """Return a Sérsic galaxy of total flux ``flux``, averaged over 3 x 3
    subpixels of each pixel."""
    factor = 3
    rows, columns = np.indices((shape[0] * factor, shape[1] * factor), dtype=float)
    x = (columns + 0.5) / factor - 0.5 - x0
    y = (rows + 0.5) / factor - 0.5 - y0
    major = x * math.cos(theta) + y * math.sin(theta)
    minor = -x * math.sin(theta) + y * math.cos(theta)
    radius = np.hypot(major, minor / q)
    b = float(gammaincinv(2.0 * n, 0.5))
    total = (
        2.0 * math.pi * q * n * re**2 * math.exp(b) * b ** (-2.0 * n) * gamma(2.0 * n)
    )
    image = flux / total * np.exp(-b * ((radius / re) ** (1.0 / n) - 1.0))

    return image.reshape(shape[0], factor, shape[1], factor).mean(axis=(1, 3))


def _seen(image: np.ndarray, fwhm: float) -> np.ndarray:
    """Return an image seen through a Gaussian PSF of FWHM ``fwhm`` pixels."""
    return gaussian_filter(image, fwhm / 2.3548, mode="nearest")


def _point_source(shape, *, x, y, flux, fwhm) -> np.ndarray:
    """Return a Gaussian point source of total flux ``flux``."""
    sigma = fwhm / 2.3548
    rows, columns = np.indices(shape, dtype=float)
    squared = (columns - x) ** 2 + (rows - y) ** 2

    return flux / (2.0 * math.pi * sigma**2) * np.exp(-0.5 * squared / sigma**2)


def _light(shape, x0, y0, *, level, re, n=1.0, q=0.8, theta=0.4) -> np.ndarray:
    """Return a Sérsic galaxy of ``level`` at ``re``, noise-free."""
    radius, _ = Ellipse(x0=x0, y0=y0, q=q, theta=theta).coordinates(shape)
    b = gammaincinv(2.0 * n, 0.5)

    return level * np.exp(-b * ((radius / re) ** (1.0 / n) - 1.0))


CENTRE = (300.27, 299.87)
"""The target position of the 601-pixel scenes, near the pixel (300, 300)."""

NEIGHBOUR = (25.0, -20.0)
"""Offset, in pixels, of the compact neighbour from the target position."""


def _galaxy(seed: int = 1, *, neighbour: bool = True) -> np.ndarray:
    """Return a 601-pixel scene of unit noise: an exponential galaxy of 15
    sky scales at its R_e of 8 pixels and, unless told otherwise, a compact
    neighbour inside the cutout."""
    shape = (601, 601)
    image = _light(shape, *CENTRE, level=15.0, re=8.0)

    if neighbour:
        x, y = CENTRE[0] + NEIGHBOUR[0], CENTRE[1] + NEIGHBOUR[1]
        image += _light(shape, x, y, level=20.0, re=2.0)

    return image + np.random.default_rng(seed).normal(0.0, 1.0, shape)


def _stages(
    tmp_path: Path,
    image,
    position,
    *,
    name: str = "image.fits",
    dtype=np.float32,
    compression=None,
    header: fits.Header | None = None,
    curated: np.ndarray | None = None,
    reading=None,
    **cutout,
):
    """Write ``image`` and run the stages up to the sky.

    ``compression`` tile-compresses the image, ``header`` is written with it,
    ``curated`` is written as the curated mask and read, and ``reading`` maps
    the reading of the header to the one that the stages use. Returns the
    opening, the cutout, the excluded pixels and the sky.
    """
    path = tmp_path / name
    data = np.asarray(image, dtype)

    if compression is None:
        fits.PrimaryHDU(data, header=header).writeto(path)
    else:
        fits.HDUList(
            [fits.PrimaryHDU(), fits.CompImageHDU(data, **compression)]
        ).writeto(path)

    opened = open_image(path, project_root=tmp_path)

    if reading is not None:
        headers = dataclasses.replace(opened.headers, reading=reading(opened.reading))
        opened = dataclasses.replace(opened, headers=headers)

    target = resolve_target(opened, {"x": position[0], "y": position[1]})
    read = None

    if curated is not None:
        mask_path = tmp_path / f"mask_{name}"
        fits.PrimaryHDU(np.asarray(curated, np.uint8)).writeto(mask_path)
        read = read_curated_mask(mask_path, opened, project_root=tmp_path)

    made = resolve_cutout(opened, target, curated=read, **{"mode": "auto", **cutout})
    excluded = excluded_pixels(opened, made)
    sky = measure_sky(opened, made, excluded)

    return opened, made, excluded, sky


# --- The masks stage: the zeros and the saturation of a star --------------------


GALAXY = (350.0, 350.0)
"""The target position of the scenes of a saturated star: the centre of the
galaxy."""

STAR = (500, 310)
"""The pixel ``(x, y)`` of the saturated star, 150 pixels from the galaxy
along x and 40 along y."""

FLAT = 2000.0
"""The level, in the unit of the image, at which the light of the star is cut
flat."""


def _saturated_star(
    zero_side: int,
    *,
    bleed: bool = False,
    peak: float = 5000.0,
    cut_after_noise: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return a galaxy with a saturated star, and the areas of the star.

    A VST-like image of 700 x 700 pixels: a galaxy of index 4, R_e 25 pixels
    and flux 3e5 at the centre, seen through a Gaussian PSF of FWHM 2.74
    pixels; a star 150 pixels away, a Moffat core of amplitude ``peak`` and a
    halo of amplitude 100, cut flat at :data:`FLAT`; a zeroed square of
    ``zero_side`` pixels on its core, as a pipeline zeroes the core of a
    saturated star; white noise of scale 2.598 on a sky of -0.461. With
    ``cut_after_noise`` the whole image is cut flat after the noise, as a
    detector records saturated pixels, the peak pixel of the galaxy included;
    otherwise the star alone is cut, before the noise.
    ``bleed`` adds a negative bleed strip of 2 x 9 pixels at -800 beside the
    core and a column of 40 pixels at the flat level through it.

    Returns
    -------
    image, areas
        The image and the boolean maps ``zeros``, ``strip`` and ``column``
        (the last two empty without ``bleed``).
    """
    shape = (700, 700)
    galaxy = _seen(
        _sersic_flux(
            shape,
            x0=GALAXY[0],
            y0=GALAXY[1],
            flux=3.0e5,
            re=25.0,
            n=4.0,
            q=0.85,
            theta=0.4,
        ),
        2.74,
    )
    rows, columns = np.indices(shape, dtype=float)
    squared = (columns - STAR[0]) ** 2 + (rows - STAR[1]) ** 2
    star = peak * (1.0 + squared / (2.0 * 1.6**2)) ** -2.5
    star += 100.0 * (1.0 + squared / 40.0**2) ** -1.5
    noise = np.random.default_rng(505).normal(0.0, 2.598, shape)

    if cut_after_noise:
        image = np.minimum(galaxy + star - 0.461 + noise, FLAT)
    else:
        image = galaxy + np.minimum(star, FLAT) - 0.461 + noise

    x, y = STAR
    areas = {name: np.zeros(shape, dtype=bool) for name in ("zeros", "strip", "column")}

    if bleed:
        areas["column"][y - 20 : y + 20, x] = True
        areas["strip"][y + 4 : y + 6, x + 3 : x + 12] = True
        image[areas["column"]] = FLAT
        image[areas["strip"]] = -800.0

    half = zero_side // 2
    areas["zeros"][y - half : y - half + zero_side, x - half : x - half + zero_side] = (
        True
    )
    image[areas["zeros"]] = 0.0

    return image, areas


def _frame(area: np.ndarray, width: int) -> np.ndarray:
    """Return the pixels within ``width`` pixels of the bounding box of
    ``area`` and outside it."""
    rows, columns = np.nonzero(area)
    frame = np.zeros(area.shape, dtype=bool)
    frame[
        rows.min() - width : rows.max() + width + 1,
        columns.min() - width : columns.max() + width + 1,
    ] = True

    return frame & ~area


@pytest.mark.parametrize(
    "zero_side, bleed, curated",
    [(7, False, False), (11, False, False), (11, False, True), (7, True, False)],
    ids=["49_zeros", "121_zeros", "121_zeros_curated", "49_zeros_and_bleeds"],
)
def test_the_zeros_of_a_saturated_star_are_excluded_and_the_star_never_released(
    tmp_path, zero_side, bleed, curated
) -> None:
    image, areas = _saturated_star(zero_side, bleed=bleed)
    zeros = areas["zeros"]
    opened, made, excluded, sky = _stages(
        tmp_path,
        image,
        GALAXY,
        curated=zeros if curated else None,
        mode="fixed",
        size=600,
    )

    mask = fitting_mask(made, excluded, sky)
    rows, columns = mask.slices

    # Every zero is excluded, from the detection too, whatever the size of
    # its area: 49 zeros as zeros, 121 as pixels without data (AD-053).
    assert np.all(made.detection.excluded[zeros])
    assert np.all(excluded.pixels[zeros])

    if zero_side**2 < NO_DATA_MIN_ZERO_PIXELS:
        assert np.all(excluded.zeros[zeros])
        assert not np.any(opened.no_data[zeros])
    else:
        assert np.all(opened.no_data[zeros])

    assert np.all(mask.pixels[zeros[rows, columns]])
    assert not np.any(sky.region[zeros[sky.box.slices]])

    if curated:
        assert np.all(mask.components["curated"][zeros[rows, columns]])

    # The star is never released: the segments of the frame of two pixels
    # about its zeroed core are kept, and none of them is the target. With the
    # bleeds, the frame is read on the side away from the strip.
    frame = _frame(zeros, 2)

    if bleed:
        frame[STAR[1] :, :] = False

    labels = set(np.unique(made.detection.labels[frame]).tolist())

    assert 0 not in labels
    assert made.selection.label not in labels
    assert labels <= set(made.release.kept)

    if bleed:
        # The strip at -800 is excluded as negative outliers; the column at
        # the flat level lies inside the grown segments of the star.
        strip, column = areas["strip"][rows, columns], areas["column"][rows, columns]

        assert np.all(mask.components["negative_outliers"][strip])
        assert np.all(mask.components["segments"][column])


def test_a_curated_mask_over_121_zeros_gives_the_sky_of_49_zeros(tmp_path) -> None:
    skies = []

    for zero_side, curated in ((7, False), (11, True)):
        folder = tmp_path / f"zeros_{zero_side}"
        folder.mkdir()
        image, areas = _saturated_star(zero_side)
        *_, sky = _stages(
            folder,
            image,
            GALAXY,
            curated=areas["zeros"] if curated else None,
            mode="fixed",
            size=600,
        )
        skies.append(sky)

    # The level within 0.05 sky scales and the scale within 2 %.
    assert abs(skies[1].level - skies[0].level) <= 0.05 * skies[0].scale
    assert skies[1].scale == pytest.approx(skies[0].scale, rel=0.02)


def test_without_dither_the_zeros_of_a_star_stay_data_and_the_stages_warn(
    tmp_path,
) -> None:
    image, areas = _saturated_star(7)
    zeros = areas["zeros"]
    opened, made, excluded, sky = _stages(
        tmp_path, image, GALAXY, compression=NO_DITHER, mode="fixed", size=600
    )

    mask = fitting_mask(made, excluded, sky)
    rows, columns = mask.slices
    warning = excluded.zero_pixels.warning

    # The zeroed core comes back as zeros, which the quantization without
    # dither may give to real values: they stay data, for the detection too.
    assert np.all(opened.pixels[zeros] == 0.0)
    assert not np.any(excluded.zeros)
    assert not np.any(made.detection.excluded[zeros])
    assert not np.any(mask.components["zeros"])
    # The warning and the share of the zeros reach the record of the fitting
    # mask; here the grown segment of the star covers the core. Its source,
    # the card ZQUANTIZ or its absence, follows the version of Astropy.
    assert warning.startswith("The image is quantized without dither (")
    assert excluded.warnings == mask.warnings == (warning,)
    assert excluded.record["warnings"] == mask.record["warnings"] == [warning]
    assert excluded.record["zeros"]["share"] == excluded.zero_pixels.share > 0.0
    assert np.all(mask.components["segments"][zeros[rows, columns]])


def test_the_saturation_less_the_sky_level_excludes_the_flat_core_of_a_star(
    tmp_path,
) -> None:
    # A star 40 times brighter, whose flat core reaches beyond its zeros.
    image, areas = _saturated_star(7, peak=2.0e5, cut_after_noise=True)
    zeros = areas["zeros"]
    flat = (image >= FLAT) & ~zeros
    pixel_rows, pixel_columns = np.indices(image.shape)
    star = flat & (np.hypot(pixel_columns - STAR[0], pixel_rows - STAR[1]) <= 20.0)

    def declared(reading: HeaderReading) -> HeaderReading:
        # A saturation of 2500 less a sky level of 500, in the unit of the
        # image: the limit is the flat level.
        quantities = dict(reading.quantities)
        quantities["saturation"] = _quantity("saturation", FLAT + 500.0)
        quantities["sky_level"] = _quantity("sky_level", 500.0)

        return dataclasses.replace(reading, quantities=quantities)

    _, made, excluded, sky = _stages(
        tmp_path,
        image,
        GALAXY,
        dtype=np.float64,
        reading=declared,
        mode="fixed",
        size=600,
    )

    mask = fitting_mask(made, excluded, sky)
    rows, columns = mask.slices
    record = dict(excluded.record)

    # Every pixel at the flat level counts as saturated: the flat core of the
    # star about its zeros, and the peak pixel of the galaxy.
    assert isinstance(excluded, ExcludedPixels)
    assert excluded.limit == FLAT
    assert excluded.saturation["case"] == SATURATION_LESS_SKY
    assert np.count_nonzero(star) > 0
    assert np.array_equal(excluded.saturated, flat)
    assert (excluded.cutout_maximum, excluded.maximum_over_limit) == (FLAT, 1.0)
    assert np.array_equal(mask.components["saturated"], flat[rows, columns])
    assert record["limitations"] == []
    assert record["saturation"]["pixels"] == np.count_nonzero(flat)
    assert record["cutout"]["saturated"] == np.count_nonzero(flat[rows, columns])
    assert json.loads(json.dumps(record)) == record
    assert excluded.product().stage == EXCLUDED_STAGE

    # Without a limit no pixel counts as saturated, the record says that the
    # kept segment of the star is its only protection, and that segment,
    # grown, covers the flat core of the star.
    other = tmp_path / "undeclared"
    other.mkdir()
    _, made, excluded, sky = _stages(
        other, image, GALAXY, dtype=np.float64, mode="fixed", size=600
    )
    mask = fitting_mask(made, excluded, sky)

    assert excluded.limit is None
    assert not np.any(excluded.saturated)
    assert excluded.record["limitations"] == [SATURATION_PROTECTION]
    assert np.all(mask.components["segments"][star[rows, columns]])


def test_without_a_saturation_the_flat_core_of_the_target_enters_the_fit(
    tmp_path,
) -> None:
    # The galaxy of the 601-pixel scenes, cut flat at 40 sky scales after the
    # noise, as a detector records saturated pixels, in a header that gives
    # no saturation.
    level = 40.0
    image = np.minimum(_galaxy(neighbour=False), level).astype(np.float32)
    core = image == level
    _, made, excluded, sky = _stages(tmp_path, image, CENTRE)
    mask = fitting_mask(made, excluded, sky)
    rows, columns = mask.slices

    # The flat core lies inside the cutout, in the target segment.
    assert np.count_nonzero(core) >= 9
    assert np.count_nonzero(core[rows, columns]) == np.count_nonzero(core)
    assert np.all(made.detection.labels[core] == made.selection.label)

    # No pixel counts as saturated. The record says that the core of the
    # target enters the fit as data and names the two remedies, and the
    # fitting mask leaves the core to the fit.
    assert excluded.limit is None
    assert not np.any(excluded.saturated)
    assert excluded.record["limitations"] == [SATURATION_PROTECTION]

    for text in (SATURATION_PROTECTION, excluded.saturation["why"]):
        assert "a saturated core of the target enters the fit as data" in text
        assert "data.calibration.saturation" in text
        assert "data.mask_path" in text

    assert not np.any(mask.pixels[core[rows, columns]])


# --- The masks stage: the modes -------------------------------------------------


FORGOTTEN = {
    "zeros": (268, 268),
    "saturated": (332, 332),
    "negative_outliers": (268, 332),
    "no_data": (295, 336),
}
"""Pixels ``(x, y)`` inside the cutout of :func:`_galaxy` that the curated
mask forgets, by the component that excludes each."""


def _forgetful_scene() -> tuple[np.ndarray, fits.Header, np.ndarray]:
    """Return the galaxy with a zero, a saturated pixel, a negative outlier
    and a pixel without data, its header, and a curated mask over the
    neighbour only."""
    image = _galaxy()
    values = {"zeros": 0.0, "saturated": 600.0, "negative_outliers": -50.0}
    values["no_data"] = np.nan

    for name, (x, y) in FORGOTTEN.items():
        image[y, x] = values[name]

    header = fits.Header()
    header["BUNIT"] = "ADU"
    header["SATURATE"] = 500.0
    curated = np.zeros(image.shape, dtype=bool)
    x, y = round(CENTRE[0] + NEIGHBOUR[0]), round(CENTRE[1] + NEIGHBOUR[1])
    curated[y - 10 : y + 11, x - 10 : x + 11] = True

    return image, header, curated


@pytest.mark.parametrize(
    "mode, rule",
    [
        ("union", "local_excess"),
        ("union", "all_segments"),
        ("exact", "local_excess"),
        ("replace", "local_excess"),
    ],
)
def test_each_mode_composes_the_fitting_mask_pixel_for_pixel(
    tmp_path, mode, rule
) -> None:
    image, header, curated = _forgetful_scene()
    opened, made, excluded, sky = _stages(
        tmp_path, image, CENTRE, header=header, curated=curated
    )

    mask = fitting_mask(made, excluded, sky, mode=mode, contaminant_rule=rule)
    rows, columns = mask.slices
    labels = made.detection.labels
    release = made.release

    for x, y in FORGOTTEN.values():
        assert rows.start <= y < rows.stop and columns.start <= x < columns.stop

    # The composition, rebuilt from the products of the stages.
    expected = {
        "no_data": opened.no_data[rows, columns],
        "zeros": excluded.zeros[rows, columns],
        "saturated": excluded.saturated[rows, columns],
        "negative_outliers": sky.negative_outliers,
    }

    if mode == "union":
        if rule == "local_excess":
            segments = release.kept_segments(labels)
        else:
            segments = (labels > 0) & (labels != made.selection.label)

        growth = FIELD_SEPARATED_GROWTH_PIXELS
        expected["segments"] = grown(segments, growth)[rows, columns]
        sources = release.target_sources
        expected["target_sources"] = (
            np.zeros(mask.shape, dtype=bool)
            if sources is None
            else sources.mask(sources.growth)[rows, columns]
        )

    expected["curated"] = curated[rows, columns]
    union = np.logical_or.reduce(list(expected.values()))

    assert isinstance(mask, FittingMask)
    assert mask.record["composition"]["union_of"] == list(expected)
    assert np.array_equal(mask.pixels, union)

    for name, component in expected.items():
        assert np.array_equal(mask.components[name], component), name

    # Each forgotten pixel stays excluded, by its own component, in every mode.
    for name, (x, y) in FORGOTTEN.items():
        assert not curated[y, x]
        assert mask.components[name][y - rows.start, x - columns.start], name

    assert mask.record["mode"]["always_excluded"] == list(ALWAYS_EXCLUDED)
    assert mask.record["contaminants"]["used"] == (mode == "union")
    assert mask.record["evidence"] == EVIDENCE_STATEMENT
    assert (mask.record["mode"]["replaced"] is None) == (mode == "union")


def test_a_growth_under_exact_or_replace_is_refused_and_both_need_a_curated_mask(
    tmp_path,
) -> None:
    image, header, curated = _forgetful_scene()
    _, made, excluded, sky = _stages(
        tmp_path, image, CENTRE, header=header, curated=curated
    )

    union = fitting_mask(made, excluded, sky)
    read = made.curated

    assert union.growth == FIELD_SEPARATED_GROWTH_PIXELS == 20
    assert union.record["settings"]["growth_source"] == (
        "the default of data.mask_mode 'union'"
    )
    assert isinstance(read, CuratedMask)
    assert union.record["curated_mask"] == read.identity

    for mode in ("exact", "replace"):
        refusal = f"which data.mask_mode '{mode}' does not use: set it to 0"

        with pytest.raises(ValueError, match=re.escape(refusal)):
            fitting_mask(made, excluded, sky, mode=mode, growth=5.0)

        declared = fitting_mask(made, excluded, sky, mode=mode, growth=0.0)
        derived = fitting_mask(made, excluded, sky, mode=mode)

        assert declared.growth == derived.growth == 0.0
        assert declared.record["settings"]["growth_source"] == "declared"
        assert np.array_equal(declared.pixels, derived.pixels)

    # The two names of one rule give the same mask under their own identity.
    exact = fitting_mask(made, excluded, sky, mode="exact")
    replaced = fitting_mask(made, excluded, sky, mode="replace")

    assert np.array_equal(exact.pixels, replaced.pixels)
    assert exact.identity != replaced.identity != union.identity

    for growth in (-1.0, math.nan, math.inf, True, "20"):
        with pytest.raises(ValueError, match="contaminant_growth_pixels"):
            fitting_mask(made, excluded, sky, growth=growth)

    with pytest.raises(ValueError, match="data.mask_mode is one of"):
        fitting_mask(made, excluded, sky, mode="intersection")

    with pytest.raises(ValueError, match="contaminant_rule is one of"):
        fitting_mask(made, excluded, sky, contaminant_rule="nearest")

    # Without a curated mask, exact and replace have nothing to put in place
    # of the contaminant mask; and the curated mask is the one that the
    # cutout stage read.
    plain = tmp_path / "plain"
    plain.mkdir()
    _, made, excluded, sky = _stages(plain, image, CENTRE, header=header)

    for mode in ("exact", "replace"):
        with pytest.raises(ValueError, match="this preparation has none"):
            fitting_mask(made, excluded, sky, mode=mode)

    with pytest.raises(ValueError, match="read once"):
        fitting_mask(made, excluded, sky, curated=read)


# --- The masks stage: a target support without morphology -----------------------


def test_a_one_row_sliver_of_the_target_stops_in_seconds_with_the_remedy(
    tmp_path,
) -> None:
    # A Roman-like galaxy whose curated mask covers 120 x 120 pixels about it
    # but the row through its centre.
    shape = (500, 500)
    image = _seen(
        _sersic_flux(
            shape, x0=250.0, y0=250.0, flux=40.0, re=12.0, n=2.5, q=0.7, theta=1.0
        ),
        1.5,
    )
    image += 0.2091 + np.random.default_rng(606).normal(0.0, 0.00326, shape)
    curated = np.zeros(shape, dtype=bool)
    curated[190:310, 190:310] = True
    curated[250, 190:310] = False
    start = time.perf_counter()

    _, made, excluded, sky = _stages(
        tmp_path, image, (250.0, 250.0), curated=curated, mode="fixed", size=400
    )

    with pytest.raises(ValueError, match="is a line") as stop:
        fitting_mask(made, excluded, sky)

    assert time.perf_counter() - start < 20.0
    assert "spread by 0.00 pixels" in str(stop.value)
    assert "data.mask_path" in str(stop.value)
    assert "data.target_position" in str(stop.value)
    # The curated mask, not a neighbour, takes the target here.
    assert "beside the target" not in str(stop.value)


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason=(
        "A known limitation of this version: the smoothing of the detection "
        "widens a trail one pixel wide in the image to a target segment of 642 "
        "pixels over 12 rows and 68 columns, whose pixel centres spread by 2.84 "
        "pixels along their minor axis, above the 0.5 of the line rule, so the "
        "stages complete and the fitting mask leaves the trail to the fit."
    ),
)
def test_a_one_pixel_trail_stops_with_the_remedy(tmp_path) -> None:
    # A trail one pixel wide and 60 long, at 50 sky scales per pixel, on a
    # VST-like sky without a galaxy, with the target position on it.
    shape = (601, 601)
    image = -0.461 + np.random.default_rng(808).normal(0.0, 2.598, shape)
    image[300, 270:330] += 50.0 * 2.598
    _, made, excluded, sky = _stages(tmp_path, image, (300.0, 300.0))

    with pytest.raises(ValueError, match="is a line") as stop:
        fitting_mask(made, excluded, sky)

    assert "data.mask_path" in str(stop.value)
    assert "data.target_position" in str(stop.value)


def _on_support(made, support: np.ndarray):
    """Return the cutout with its target segment moved onto ``support``."""
    labels = np.array(made.detection.labels)
    target = made.selection.label
    labels[labels == target] = 0
    labels[support] = target

    return dataclasses.replace(
        made, detection=dataclasses.replace(made.detection, labels=labels)
    )


def test_a_support_below_n_pixels_or_one_pixel_wide_stops_and_two_wide_does_not(
    tmp_path,
) -> None:
    _, made, excluded, sky = _stages(tmp_path, _galaxy(neighbour=False), CENTRE)
    n_pixels = made.detection.settings["n_pixels"]
    row, column = 300 - made.origin[1], 300 - made.origin[0]

    def support(rows, columns) -> np.ndarray:
        area = np.zeros(made.detection.labels.shape, dtype=bool)
        area[rows, columns] = True

        return area

    block = support(slice(row, row + 4), slice(column, column + n_pixels // 4))
    fewer = block.copy()
    fewer[row, column] = False
    diagonal = np.zeros(block.shape, dtype=bool)
    steps = np.arange(40)
    diagonal[row - 20 + steps, column - 20 + steps] = True

    assert np.count_nonzero(block) == n_pixels == 20

    # Fewer pixels than the smallest source that the detection accepts.
    with pytest.raises(ValueError, match="holds 19 pixels, fewer than the 20"):
        fitting_mask(_on_support(made, fewer), excluded, sky)

    # A strip one pixel wide, along a row or a diagonal, is a line.
    for line in (support(row, slice(column - 20, column + 20)), diagonal):
        with pytest.raises(ValueError, match="is a line"):
            fitting_mask(_on_support(made, line), excluded, sky)

    # A block of n_pixels and a strip two pixels wide of 40 pixels are kept:
    # the spread of the strip across it is exactly 0.5 pixels.
    strip = support(slice(row, row + 2), slice(column - 10, column + 10))

    for area, spread in ((block, None), (strip, 0.5)):
        mask = fitting_mask(_on_support(made, area), excluded, sky)
        record = mask.record["support"]

        assert record["pixels"] == np.count_nonzero(area)
        assert np.count_nonzero(mask.target_support) == np.count_nonzero(area)

        if spread is not None:
            assert record["minor_axis_spread"] == spread


def test_a_target_under_the_grown_mask_of_a_neighbour_stops_naming_it(
    tmp_path,
) -> None:
    # A small target segment of 20 pixels that lies, whole, within 10 pixels
    # of the kept compact neighbour: the neighbour's segment grown by 20
    # pixels takes the whole target, as on small targets beside a near
    # neighbour or a star. The stop names the grown segments, the growth and
    # the curated mask as the remedies.
    _, made, excluded, sky = _stages(tmp_path, _galaxy(), CENTRE)
    labels = np.asarray(made.detection.labels)
    kept = made.release.kept_segments(labels)

    assert np.any(kept)

    inside = np.zeros(labels.shape, dtype=bool)
    left, bottom = made.origin
    band = slice(made.ymin - bottom, made.ymax - bottom)
    inside[band, made.xmin - left : made.xmax - left] = True
    ring = grown(kept, 10.0) & ~kept & inside & (labels != made.selection.label)
    rows, columns = np.nonzero(ring)
    x0, y0 = CENTRE[0] - made.origin[0], CENTRE[1] - made.origin[1]
    seed = int(np.argmin(np.hypot(columns - x0, rows - y0)))
    nearest = np.argsort(
        np.hypot(rows - rows[seed], columns - columns[seed]), kind="stable"
    )
    block = np.zeros(labels.shape, dtype=bool)
    block[rows[nearest[:20]], columns[nearest[:20]]] = True

    assert np.count_nonzero(block) == 20

    with pytest.raises(ValueError, match="holds 0 pixels") as stop:
        fitting_mask(_on_support(made, block), excluded, sky)

    message = str(stop.value)

    assert "segments 20, target sources 0" in message
    assert "the segments that the release keeps beside the target" in message
    assert "grown by 20 pixels" in message
    assert "preparation.masking.contaminant_growth_pixels" in message
    assert "data.mask_mode 'exact' or 'replace'" in message


def test_the_stop_names_the_grown_segments_only_when_they_take_the_most() -> None:
    # The sentence on the segments beside the target comes only when they
    # take more of the target segment than every other mask, and names the
    # contaminant rule that chose them.
    target = np.zeros((10, 10), dtype=bool)
    target[2:7, 2:6] = True
    none = np.zeros_like(target)

    def message(segments, curated, rule="local_excess"):
        components = {"no_data": none, "segments": segments, "target_sources": none}
        if curated is not None:
            components["curated"] = curated
        return _degenerate_support(
            support_pixels=0,
            n_pixels=20,
            spread=None,
            line=False,
            target=target,
            components=components,
            mode="union",
            growth=20.0,
            contaminant_rule=rule,
        )

    alone = message(target, None)
    tied = message(target, target)
    other = message(target, None, rule="all_segments")

    assert "the segments that the release keeps beside the target" in alone
    assert "beside the target" not in tied
    assert "every segment beside the target" in other
    assert "contaminant_rule 'local_excess'" in other
    assert "beside the target" not in message(none, target)


# --- The masks stage: the fitting mask rebuilt and reproduced ------------------


HST = (250.0, 250.0)
"""The target position of the HST-like scene."""


def _hst_scene() -> np.ndarray:
    """Return the HST-like scene of 500 x 500 pixels.

    A galaxy of index 4, R_e 20 pixels and flux 8 at the centre and six point
    sources at 90 to 215 pixels from it, of 10 to 210 sky scales at their
    peak, seen through a Gaussian PSF of FWHM 2 pixels, on a tilted sky of
    3.52e-5 with white noise of scale 8e-4, in electrons per second.
    """
    scale, fwhm = 8.0e-4, 2.0
    shape = (500, 500)
    image = _seen(
        _sersic_flux(
            shape, x0=HST[0], y0=HST[1], flux=8.0, re=20.0, n=4.0, q=0.6, theta=0.9
        ),
        fwhm,
    )
    area = 2.0 * math.pi * (fwhm / 2.3548) ** 2

    for index in range(6):
        angle, radius = 1.1 * index, 90.0 + 25.0 * index
        image += _point_source(
            shape,
            x=HST[0] + radius * math.cos(angle),
            y=HST[1] + radius * math.sin(angle),
            flux=(10.0 + 40.0 * index) * scale * area,
            fwhm=fwhm,
        )

    rows, columns = np.indices(shape, dtype=float)
    image += 3.52e-5 + 5.0e-7 * (columns - 249.5) - 3.0e-7 * (rows - 249.5)

    return image + np.random.default_rng(909).normal(0.0, scale, shape)


def test_the_fitting_mask_is_rebuilt_from_its_product_and_keeps_the_kept_set(
    tmp_path,
) -> None:
    _, made, excluded, sky = _stages(
        tmp_path, _hst_scene(), HST, mode="fixed", size=400
    )

    mask = fitting_mask(made, excluded, sky)
    rows, columns = mask.slices
    release = made.release
    kept = release.kept_segments(made.detection.labels)
    sources = release.target_sources

    # The kept set of the masks is that of the cutout stage, and the
    # contaminant mask is those segments grown within the cutout.
    assert len(release.kept) > 0
    assert mask.record["contaminants"]["kept_labels"] == list(release.kept)
    assert mask.record["contaminants"]["masked_labels"] == list(release.kept)
    assert np.array_equal(
        mask.components["segments"],
        grown(kept, FIELD_SEPARATED_GROWTH_PIXELS)[rows, columns],
    )
    assert np.any(mask.components["segments"])
    assert np.array_equal(
        mask.components["target_sources"],
        np.zeros(mask.shape, dtype=bool)
        if sources is None
        else sources.mask(sources.growth)[rows, columns],
    )

    # The fitting mask is rebuilt from the components and the record, as made
    # and as read from the store.
    store = ProductStore(tmp_path / "products")
    store.save(mask.product())
    loaded = store.load(FITTING_MASK_STAGE, identity=mask.identity)

    assert np.array_equal(mask.rebuild(), mask.pixels)
    assert np.array_equal(rebuild_fitting_mask(loaded), mask.pixels)
    assert np.array_equal(loaded.images["fitting_mask"] == 1, mask.pixels)
    assert json.loads(json.dumps(dict(loaded.record))) == dict(mask.record)

    # A component that the record names and the product lacks is refused.
    product = mask.product()
    arrays = {name: array for name, array in product.arrays.items()}
    del arrays["segments"]
    lacking = StageProduct(
        stage=product.stage,
        version=product.version,
        identity=product.identity,
        record=dict(product.record),
        arrays=arrays,
    )

    with pytest.raises(ValueError, match="names the component 'segments'"):
        rebuild_fitting_mask(lacking)

    with pytest.raises(ValueError, match="not of 'fitting_mask'"):
        rebuild_fitting_mask(excluded.product())

    with pytest.raises(TypeError, match="StageProduct"):
        rebuild_fitting_mask(mask)


def test_two_runs_give_the_same_bytes_and_an_altered_product_is_refused(
    tmp_path,
) -> None:
    image = _hst_scene()
    runs = []

    for name in ("first", "second"):
        folder = tmp_path / name
        folder.mkdir()
        opening.forget_kept_headers()
        _, made, excluded, sky = _stages(folder, image, HST, mode="fixed", size=400)
        mask = fitting_mask(made, excluded, sky)
        store = ProductStore(folder / "preparation")
        saved = [store.save(item.product()) for item in (excluded, sky, mask)]
        runs.append((store, saved, mask))

    # Every file of the three products holds the same bytes in the two
    # namespaces, but the completion marker, which records when.
    for first, second in zip(runs[0][1], runs[1][1], strict=True):
        names = sorted(path.name for path in first.iterdir())

        assert names == sorted(path.name for path in second.iterdir())

        for name in names:
            if name != "COMPLETE.json":
                assert (first / name).read_bytes() == (second / name).read_bytes()

    # One masked pixel readmitted on disk is refused when the product is read.
    store, saved, mask = runs[0]
    path = saved[2] / "segments.npy"
    altered = np.load(path)
    altered[tuple(np.argwhere(altered)[0])] = False
    np.save(path, altered)

    with pytest.raises(CorruptProductError):
        store.load(FITTING_MASK_STAGE, identity=mask.identity)

    # Under exact, the curated mask and the excluded pixels make the mask,
    # with a growth of 0, and its product reads back.
    curated = np.zeros(image.shape, dtype=bool)
    curated[100:140, 320:360] = True
    folder = tmp_path / "exact"
    folder.mkdir()
    _, made, excluded, sky = _stages(
        folder, image, HST, curated=curated, mode="fixed", size=400
    )
    exact = fitting_mask(made, excluded, sky, mode="exact")
    rows, columns = exact.slices
    always = excluded.pixels[rows, columns] | sky.negative_outliers
    store = ProductStore(folder / "preparation")
    store.save(exact.product())

    assert exact.growth == 0.0
    assert list(exact.components) == [*ALWAYS_EXCLUDED, "curated"]
    assert np.array_equal(exact.pixels, always | curated[rows, columns])
    assert np.array_equal(
        rebuild_fitting_mask(store.load(FITTING_MASK_STAGE, identity=exact.identity)),
        exact.pixels,
    )


# --- The masks stage: isolated pixels without data -------------------------------


JWST = (200.0, 200.0)
"""The target position of the JWST-like scene."""

JWST_SCALE = 0.0031
"""The scale of the noise of the JWST-like scene, in the unit of the image."""


def _jwst_scene() -> tuple[np.ndarray, list[tuple[int, int]], list[tuple[int, int]]]:
    """Return the JWST-like scene of 400 x 400 pixels, without its NaNs, and
    the pixels ``(row, column)`` of the 12 NaNs inside the cutout and of the 6
    outside it.

    A galaxy of index 2, R_e 15 pixels and flux 3 at the centre and three
    point sources 90 pixels from it, of 20 to 80 sky scales at their peak,
    seen through a Gaussian PSF of FWHM 2.3 pixels, on a sky of 0.00301 with
    white noise of scale 0.0031.
    """
    fwhm = 2.3
    shape = (400, 400)
    rng = np.random.default_rng(1010)
    image = _seen(
        _sersic_flux(
            shape, x0=JWST[0], y0=JWST[1], flux=3.0, re=15.0, n=2.0, q=0.6, theta=0.7
        ),
        fwhm,
    )
    area = 2.0 * math.pi * (fwhm / 2.3548) ** 2

    for index in range(3):
        angle = 0.9 + 2.0 * index
        image += _point_source(
            shape,
            x=JWST[0] + 90.0 * math.cos(angle),
            y=JWST[1] + 90.0 * math.sin(angle),
            flux=(20.0 + 30.0 * index) * JWST_SCALE * area,
            fwhm=fwhm,
        )

    image += 0.00301 + rng.normal(0.0, JWST_SCALE, shape)
    inside = [(int(y), int(x)) for y, x in rng.uniform(60, 340, size=(12, 2))]
    outside = [(5, 5), (10, 390), (395, 200), (390, 390), (2, 200), (200, 3)]

    return image, inside, outside


def test_isolated_pixels_without_data_are_excluded_in_every_mode(tmp_path) -> None:
    clean, inside, outside = _jwst_scene()
    image = clean.copy()

    for pixel in inside + outside:
        image[pixel] = np.nan

    nans = np.isnan(image)
    partial = nans.copy()
    partial[inside[0]] = False
    runs = {
        "clean": (clean, None, ("union",)),
        "without_mask": (image, None, ("union",)),
        "with_mask": (image, nans, ("union",)),
        "forgetful_mask": (image, partial, ("exact", "replace")),
    }
    skies = {}

    for name, (pixels, curated, modes) in runs.items():
        folder = tmp_path / name
        folder.mkdir()
        opened, made, excluded, sky = _stages(
            folder, pixels, JWST, curated=curated, mode="fixed", size=300
        )
        skies[name] = sky

        for mode in modes:
            mask = fitting_mask(made, excluded, sky, mode=mode)
            rows, columns = mask.slices
            data = opened.pixels[rows, columns]

            assert np.all(np.isfinite(data[~mask.pixels]))

            if name == "clean":
                continue

            # The 12 NaNs inside the cutout are excluded, the one that the
            # curated mask forgets too; none lies in a segment or the sky.
            in_cutout = nans[rows, columns]

            assert np.count_nonzero(in_cutout) == 12
            assert np.all(mask.components["no_data"][in_cutout])
            assert not np.any(made.detection.labels[nans])
            assert not np.any(sky.region[nans[sky.box.slices]])

    # The level within 0.05 sky scales and the scale within 2 %.
    for name in ("without_mask", "with_mask", "forgetful_mask"):
        assert abs(skies[name].level - skies["clean"].level) <= 0.05 * JWST_SCALE
        assert skies[name].scale == pytest.approx(skies["clean"].scale, rel=0.02)
