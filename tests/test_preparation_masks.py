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
without loss, and an image in integers; each test states which zeros the
file brings back. The saturation limit is checked on readings built directly,
since no configuration declares a sky level, and on one read from a header.
"""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import baymorph.preparation.opening as opening
from baymorph.preparation.header import (
    IMAGE_UNIT,
    USABLE_STATUSES,
    HeaderQuantity,
    HeaderReading,
    read_header,
    validate_declarations,
)
from baymorph.preparation.masks import (
    CURATED_STAGE,
    NO_SATURATION_LIMIT,
    QUANTIZATION_METHODS,
    SATURATION_ALONE,
    SATURATION_LESS_SKY,
    CuratedMask,
    ZeroPixels,
    _quantization_of_header,
    curated_from_settings,
    quantization,
    read_curated_mask,
    saturation_limit,
    zero_pixels,
)
from baymorph.preparation.opening import NO_DATA_MIN_ZERO_PIXELS, open_image
from baymorph.preparation.schema import read_preparation_settings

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


def _open_zeroed(tmp_path: Path, name: str, compression=None, **settings):
    """Write the zeroed image, tile-compressed by ``compression`` when given,
    and open it."""
    image, areas = _zeroed()
    path = tmp_path / name

    if compression is None:
        fits.PrimaryHDU(image).writeto(path)
    else:
        fits.HDUList(
            [fits.PrimaryHDU(), fits.CompImageHDU(image, **compression)]
        ).writeto(path)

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
    assert zeros.warning is None


def test_without_dither_the_zeros_are_kept_as_data_with_a_warning(tmp_path) -> None:
    opened, image, areas = _open_zeroed(tmp_path, "no_dither.fits", NO_DITHER)
    written = image == 0.0
    read = opened.pixels == 0.0

    zeros = zero_pixels(opened)

    # Every zero written comes back as a zero, and so do real values near 0.
    assert np.all(read[written])
    real = int(np.count_nonzero(read & ~written))
    assert real > 0
    assert np.array_equal(opened.no_data, areas["large"])
    assert quantization(opened) == "NO_DITHER" == zeros.zquantiz
    assert not zeros.excluded
    assert not np.any(zeros.pixels)
    assert zeros.zeros == 50 + real
    assert zeros.share == pytest.approx((50 + real) / zeros.data_pixels, rel=1e-12)
    assert "ZQUANTIZ = 'NO_DITHER'" in zeros.warning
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

    with fits.open(path, mode="update", disable_image_compression=True) as hdul:
        del hdul[1].header["ZQUANTIZ"]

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


def test_a_floating_point_image_compressed_without_loss_is_not_quantized(
    tmp_path,
) -> None:
    lossless = {"compression_type": "GZIP_1", "quantize_level": 0.0}
    opened, image, areas = _open_zeroed(tmp_path, "lossless.fits", lossless)

    # Astropy writes ZQUANTIZ = 'NO_DITHER' there too, without the scales of a
    # quantization, and keeps every value.
    with fits.open(tmp_path / "lossless.fits", disable_image_compression=True) as hdul:
        header = hdul[1].header
        columns = [
            header[f"TTYPE{number}"] for number in range(1, header["TFIELDS"] + 1)
        ]

    zeros = zero_pixels(opened)

    assert header["ZQUANTIZ"] == "NO_DITHER"
    assert "ZSCALE" not in columns
    assert np.array_equal(opened.pixels, image)
    assert quantization(opened) is None
    assert zeros.zquantiz == "NO_DITHER"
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
