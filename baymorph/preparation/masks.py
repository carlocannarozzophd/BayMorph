"""The masks of the preparation: the curated mask, the zeros and the saturation.

The curated mask, ``data.mask_path``, is a FITS image of the shape of the
whole image whose non-zero pixels are excluded, ``True`` = excluded: 1, -1
or any other finite non-zero value marks a pixel to leave out. It is read
once, on the working region of the opening, so it reaches the sky far from
the target as well as the cutout. A relative path is relative to the folder
of the project, never to the current directory.

The HDU is chosen by the rule of the image: the primary HDU when it holds an
image, otherwise the single extension named ``SCI`` or ``IMAGE``, or the single
two-dimensional image extension. A mask with a pixel that is not finite, of
another shape than the image, or without a two-dimensional image is refused.
A mask that excludes most of the working region is warned about, since a
mask that marks the good pixels with 1 must be inverted first.

The stages that detect sources leave the curated pixels out of the detection,
as the pixels without data, and out of their measurements.

The exact zeros of an image stored in floating point hold no data, whatever
the size of their area: a pipeline writes 0 in the zeroed core of a
saturated star or along a bad column, while a measured value in floating
point is almost never an exact zero. The opening makes the areas of at least
100 connected zeros pixels without data (AD-053); :func:`zero_pixels` finds
the others. A tile-compressed image quantized without dither is the
exception: there real values near 0 come back as exact zeros, so its zeros
are kept as data, with a warning. Leaving real zeros out would raise the
scale of the sky by about 5 % for a quantization step of a quarter of the
scale of the noise, and by about 11 % for half of it (computed for Gaussian
noise about a level of 0). :func:`quantization` reads the method of the
quantization from the header of the compressed HDU, without its data.

:func:`saturation_limit` gives the level, in the unit of the image, at or
above which a pixel counts as saturated, from the reading of the header.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from astropy.io import fits
from numpy.typing import NDArray

from baymorph.preparation.header import IMAGE_UNIT, HeaderQuantity, HeaderReading
from baymorph.preparation.identity import FileIdentity, file_identity, stage_identity
from baymorph.preparation.opening import (
    NO_DATA_MIN_ZERO_PIXELS,
    OpenedObservation,
    WorkingRegion,
    image_hdu,
    read_hdu_pixels,
)

CURATED_STAGE = "curated_mask"
"""Name of the curated mask among the inputs of the stages."""

CURATED_VERSION = 1
"""Version of the rules of the reading; raising it changes every identity."""

MOST_OF_THE_REGION = 0.5
"""Fraction of the working region above which a curated mask is warned about."""

QUANTIZATION_METHODS = ("NO_DITHER", "SUBTRACTIVE_DITHER_1", "SUBTRACTIVE_DITHER_2")
"""The methods that quantize a floating-point image in a tile-compressed HDU,
as its keyword ``ZQUANTIZ`` names them. They keep different exact zeros, as
Astropy writes and reads the HDU: without dither, ``NO_DITHER``, exact zeros
come back as zeros, and so do real values within about half a quantization
step of 0; ``SUBTRACTIVE_DITHER_1`` adds a known random offset to every pixel
before the rounding and removes it after, so an exact zero comes back as a
small value; ``SUBTRACTIVE_DITHER_2`` does the same to every pixel but the
exact zeros, which come back as zeros."""

SATURATION_LESS_SKY = "saturation less the sky level"
"""Case of :func:`saturation_limit`: the saturation and the sky level that a
pipeline subtracted before the image reached BayMorph are both usable in the
unit of the image, so the limit is their difference, the level at which a
saturated pixel stands after the subtraction."""

SATURATION_ALONE = "saturation alone"
"""Case of :func:`saturation_limit`: the saturation is usable in the unit of
the image and the sky level is not, so the sky level counts as 0."""

NO_SATURATION_LIMIT = "no saturation limit"
"""Case of :func:`saturation_limit`: the saturation is not usable in the unit
of the image, so no pixel counts as saturated."""


@dataclass(frozen=True, eq=False)
class CuratedMask:
    """The curated mask of an observation, on its working region.

    Parameters
    ----------
    file : FileIdentity
        Identity of the content of the file, with its path relative to the
        project as information.
    hdu_index : int
        The HDU that holds the mask.
    region : WorkingRegion or None
        The working region of the opening, or None for the whole image.
    pixels : ndarray of bool
        The excluded pixels of the working region, ``True`` = excluded;
        read-only.
    identity : str
        Identity of the mask on the region.
    warnings : tuple of str
        What the stages that use the mask record and show.
    record : Mapping
        What the reading found, JSON-serializable.
    """

    file: FileIdentity
    hdu_index: int
    region: WorkingRegion | None
    pixels: NDArray[np.bool_] = field(repr=False)
    identity: str
    warnings: tuple[str, ...]
    record: Mapping[str, Any] = field(repr=False)

    @property
    def excluded_pixels(self) -> int:
        """int : The pixels of the working region that the mask excludes."""
        return int(np.count_nonzero(self.pixels))


def read_curated_mask(
    path: str | Path, opened: OpenedObservation, *, project_root: str | Path
) -> CuratedMask:
    """Read the curated mask of an observation on its working region.

    Parameters
    ----------
    path : str or pathlib.Path
        ``data.mask_path``; a relative path is relative to ``project_root``.
    opened : OpenedObservation
        The product of the opening, whose image and working region the mask
        must match.
    project_root : str or pathlib.Path
        The folder of the project.

    Returns
    -------
    CuratedMask
        The excluded pixels of the working region, with their identity.

    Raises
    ------
    TypeError
        If ``opened`` is not the product of the opening.
    FileNotFoundError
        If the file or the project folder does not exist.
    ValueError
        If the file holds no usable two-dimensional image, the mask does not
        have the shape of the whole image, or a pixel of the working region
        is not finite.
    """
    if not isinstance(opened, OpenedObservation):
        raise TypeError(
            "read_curated_mask takes the OpenedObservation of the opening stage, "
            f"not {type(opened).__name__}."
        )

    root = Path(project_root).expanduser().resolve()

    if not root.is_dir():
        raise FileNotFoundError(f"Project folder not found: {root}")

    location = Path(path).expanduser()

    if not location.is_absolute():
        location = root / location

    location = location.resolve()

    if not location.is_file():
        raise FileNotFoundError(
            f"The curated mask (data.mask_path) was not found: {location}. A "
            f"relative path is relative to the project folder, {root}."
        )

    try:
        chosen = image_hdu(location)
    except ValueError as error:
        raise ValueError(
            f"The curated mask {location} (data.mask_path) cannot be used: {error}"
        ) from error

    shape = (int(chosen.header["NAXIS2"]), int(chosen.header["NAXIS1"]))

    if shape != tuple(opened.image_shape):
        raise ValueError(
            f"The curated mask {location} (data.mask_path), HDU {chosen.index}, has "
            f"the shape {shape} and the image {tuple(opened.image_shape)}: a "
            "curated mask has the shape of the whole image, pixel for pixel."
        )

    values, _ = read_hdu_pixels(location, chosen.index, shape, opened.region)
    bad = int(np.count_nonzero(~np.isfinite(values)))

    if bad:
        raise ValueError(
            f"The curated mask {location} (data.mask_path) holds {bad} pixels that "
            "are not finite in the working region: a curated mask holds 0 for the "
            "pixels used and a finite non-zero value for the pixels excluded."
        )

    pixels = values != 0
    pixels.flags.writeable = False
    identity_of_file = file_identity(location, project_root=root)
    region = opened.region
    region_record = None if region is None else region.as_dict()
    identity = stage_identity(
        stage=CURATED_STAGE,
        version=CURATED_VERSION,
        settings={"hdu_index": chosen.index, "region": region_record},
        inputs={"mask": identity_of_file},
    )
    excluded = int(np.count_nonzero(pixels))
    fraction = excluded / pixels.size
    warnings = []

    if fraction > MOST_OF_THE_REGION:
        warnings.append(
            f"The curated mask (data.mask_path) excludes {100.0 * fraction:.0f} % "
            "of the working region. Its non-zero pixels are excluded: a mask "
            "whose 1 marks the good pixels must be inverted."
        )

    record = {
        "stage": CURATED_STAGE,
        "version": CURATED_VERSION,
        "file": identity_of_file.as_record(),
        "hdu": {"index": chosen.index, "name": chosen.extension_name},
        "region": region_record,
        "excluded_pixels": excluded,
        "excluded_fraction": fraction,
        "rule": "non-zero pixels are excluded",
        "warnings": list(warnings),
        "identity": identity,
    }

    return CuratedMask(
        file=identity_of_file,
        hdu_index=chosen.index,
        region=region,
        pixels=pixels,
        identity=identity,
        warnings=tuple(warnings),
        record=MappingProxyType(record),
    )


def curated_from_settings(
    settings: Any, opened: OpenedObservation, *, project_root: str | Path
) -> CuratedMask | None:
    """Read the curated mask of a configuration, or None when it declares none.

    Parameters
    ----------
    settings : PreparationSettings
        The configuration as :func:`baymorph.preparation.schema.
        read_preparation_settings` reads it.
    opened : OpenedObservation
        The product of the opening.
    project_root : str or pathlib.Path
        The folder of the project; ``data.mask_path`` is relative to it.

    Returns
    -------
    CuratedMask or None
        As :func:`read_curated_mask`.
    """
    path = settings.get("data.mask_path")

    if path is None:
        return None

    return read_curated_mask(path, opened, project_root=project_root)


# --- The zeros ----------------------------------------------------------------


def quantization(opened: OpenedObservation) -> str | None:
    """Return the method that quantized the image of a tile-compressed HDU.

    A tile-compressed HDU holds a quantized image when its image is in
    floating point (``ZBITPIX < 0``) and its table holds the scales of the
    quantization, as a ``ZSCALE`` column or keyword. The method is the value
    of ``ZQUANTIZ`` in the header of the compressed HDU, which the opening
    does not keep, so that header is read again, without the data. A
    quantized image without ``ZQUANTIZ`` is read as ``NO_DITHER``, the
    method that Astropy's reader of tile-compressed images assumes when the
    keyword is missing. A floating-point image compressed without loss holds
    no scales and is not quantized, whatever method ``ZQUANTIZ`` names:
    Astropy writes ``NO_DITHER`` there too, and ``NONE`` declares no
    quantization.

    Parameters
    ----------
    opened : OpenedObservation
        The product of the opening.

    Returns
    -------
    str or None
        One of :data:`QUANTIZATION_METHODS`, or None when the HDU is not
        tile-compressed or its image is not quantized.

    Raises
    ------
    TypeError
        If ``opened`` is not the product of the opening.
    ValueError
        If the header of the compressed HDU cannot be read, is not that of a
        tile-compressed image, holds no integer ``ZBITPIX`` or a ``ZQUANTIZ``
        that is not a name, or names for a quantized image a method that is
        not one of :data:`QUANTIZATION_METHODS`, or ``NONE`` beside the scales
        of a quantization.
    """
    if not isinstance(opened, OpenedObservation):
        raise TypeError(
            "quantization takes the OpenedObservation of the opening stage, not "
            f"{type(opened).__name__}."
        )

    method, _ = _quantization_and_keyword(opened)

    return method


def _quantization_and_keyword(
    opened: OpenedObservation,
) -> tuple[str | None, str | None]:
    """Return the method of the quantization and ``ZQUANTIZ`` as written.

    ``ZQUANTIZ`` is None when the keyword is absent or the HDU is not
    tile-compressed.
    """
    headers = opened.headers

    if headers.hdu.kind != "compressed_image":
        return None, None

    index = headers.hdu.index
    where = f"HDU {index} of {headers.path}"

    try:
        with fits.open(
            headers.path, disable_image_compression=True, lazy_load_hdus=True
        ) as hdul:
            header = hdul[index].header.copy()
    except (OSError, EOFError, IndexError, ValueError) as error:
        raise ValueError(
            f"BayMorph cannot read the compressed header of {where}: "
            f"{type(error).__name__}: {error}"
        ) from error

    return _quantization_of_header(header, where)


def _quantization_of_header(
    header: fits.Header, where: str
) -> tuple[str | None, str | None]:
    """Return the method of the quantization of a compressed header and
    ``ZQUANTIZ`` as written, None when it is absent."""
    if header.get("ZIMAGE") is not True:
        raise ValueError(
            f"The header of {where} is not that of a tile-compressed image: it "
            "has no ZIMAGE = T."
        )

    bitpix = header.get("ZBITPIX")

    if isinstance(bitpix, bool) or not isinstance(bitpix, Integral):
        raise ValueError(
            f"The compressed header of {where} holds no integer ZBITPIX; got "
            f"{bitpix!r}."
        )

    written = header.get("ZQUANTIZ")

    if written is not None and not isinstance(written, str):
        raise ValueError(
            f"The compressed header of {where} gives ZQUANTIZ as {written!r}, not "
            "as the name of a method."
        )

    fields = header.get("TFIELDS", 0)

    if isinstance(fields, bool) or not isinstance(fields, Integral) or fields < 0:
        raise ValueError(
            f"The compressed header of {where} holds no valid TFIELDS; got {fields!r}."
        )

    scaled = "ZSCALE" in header or any(
        str(header.get(f"TTYPE{number}", "")).strip() == "ZSCALE"
        for number in range(1, int(fields) + 1)
    )

    if bitpix > 0:
        # An image in integers is compressed without loss.
        return None, written

    if written == "NONE":
        if scaled:
            raise ValueError(
                f"The compressed header of {where} declares no quantization "
                "(ZQUANTIZ = 'NONE') beside the scales of one (ZSCALE)."
            )

        return None, written

    if not scaled:
        return None, written

    if written is None:
        return "NO_DITHER", None

    if written not in QUANTIZATION_METHODS:
        raise ValueError(
            f"The compressed header of {where} names the quantization {written!r} "
            f"(ZQUANTIZ), which is none of {', '.join(QUANTIZATION_METHODS)}."
        )

    return written, written


@dataclass(frozen=True, eq=False)
class ZeroPixels:
    """The exact zeros of the image of an observation, on its working region.

    Parameters
    ----------
    pixels : ndarray of bool
        The zeros excluded, ``True`` = excluded, of the shape of the working
        region; read-only. All False when the zeros are kept as data.
    quantization : str or None
        The method that quantized the image (:func:`quantization`), or None.
    zquantiz : str or None
        ``ZQUANTIZ`` as the compressed header writes it; None when the
        keyword is absent or the HDU is not tile-compressed.
    excluded : bool
        Whether the zeros are excluded.
    zeros : int
        The exact zeros of the working region outside the pixels without data
        of the opening.
    data_pixels : int
        The pixels of the working region that hold data: outside the pixels
        without data of the opening.
    share : float
        ``zeros / data_pixels``.
    reason : str
        Why the zeros are excluded or kept as data.
    limit : str or None
        The zeros that the rule cannot see in this image, or None.
    warning : str or None
        The warning that the stages record and show, or None.
    """

    pixels: NDArray[np.bool_] = field(repr=False)
    quantization: str | None
    zquantiz: str | None
    excluded: bool
    zeros: int
    data_pixels: int
    share: float
    reason: str
    limit: str | None
    warning: str | None

    def as_dict(self) -> dict[str, Any]:
        """Return the zeros for a record, JSON-serializable."""
        return {
            "rule": (
                "the exact zeros of an image stored in floating point, outside "
                "the pixels without data of the opening"
            ),
            "quantization": self.quantization,
            "zquantiz": self.zquantiz,
            "excluded": self.excluded,
            "excluded_pixels": int(np.count_nonzero(self.pixels)),
            "zeros": self.zeros,
            "data_pixels": self.data_pixels,
            "share": self.share,
            "share_of": "the pixels of the working region that hold data",
            "reason": self.reason,
            "limit": self.limit,
            "warning": self.warning,
        }


def zero_pixels(opened: OpenedObservation) -> ZeroPixels:
    """Return the exact zeros of the image of an observation, to exclude.

    The zeros are the exact zeros of the working region outside the pixels
    without data of the opening, whatever the size of their area. The opening
    has made the areas of at least
    :data:`~baymorph.preparation.opening.NO_DATA_MIN_ZERO_PIXELS` connected
    zeros pixels without data (AD-053), and they are not counted again here:
    an area of zeros that touches the border of the working region thus stays
    outside the image in the completeness of the annuli of the profile.

    - In an image stored in floating point the zeros hold no data and are
      excluded: a measured value is almost never an exact zero.
    - In a tile-compressed image quantized without dither, ``ZQUANTIZ =
      'NO_DITHER'`` or no ``ZQUANTIZ`` on a quantized floating-point HDU,
      real values near 0 come back as exact zeros. The zeros are kept as
      data, their share is recorded, and a warning names the risk: a zeroed
      area of fewer than ``NO_DATA_MIN_ZERO_PIXELS`` pixels, such as the core
      of a saturated star, then enters the fit as data.
    - Under ``SUBTRACTIVE_DITHER_1`` the quantization does not keep exact
      zeros: a zeroed area comes back as small values, which neither this
      rule nor the rule of the opening finds. The record states this limit.
    - In an image stored in integers, zeros may be real values, such as
      counts of zero: they are kept as data.

    Parameters
    ----------
    opened : OpenedObservation
        The product of the opening.

    Returns
    -------
    ZeroPixels
        The zeros excluded, of the shape of the working region, with the
        share of zeros among the pixels that hold data and the reason of the
        rule applied.

    Raises
    ------
    TypeError
        If ``opened`` is not the product of the opening.
    ValueError
        If the working region holds no pixel with data, or as
        :func:`quantization`.
    """
    if not isinstance(opened, OpenedObservation):
        raise TypeError(
            "zero_pixels takes the OpenedObservation of the opening stage, not "
            f"{type(opened).__name__}."
        )

    method, written = _quantization_and_keyword(opened)
    with_data = ~np.asarray(opened.no_data, dtype=bool)
    data_pixels = int(np.count_nonzero(with_data))

    if data_pixels == 0:
        raise ValueError(
            "The working region holds no pixel with data: there is nothing to prepare."
        )

    zeros = with_data & (np.asarray(opened.pixels) == 0.0)
    count = int(np.count_nonzero(zeros))
    share = count / data_pixels
    limit = None
    warning = None

    if not opened.floating_point:
        excluded = False
        reason = (
            "The image is stored in integers, which may hold real zeros, such as "
            "counts of zero: its zeros are kept as data."
        )
    elif method == "NO_DITHER":
        excluded = False
        source = (
            "ZQUANTIZ = 'NO_DITHER'"
            if written is not None
            else "no ZQUANTIZ, which Astropy's reader takes as NO_DITHER"
        )
        reason = (
            f"The image is quantized without dither ({source}), so real values "
            "near 0 come back as exact zeros: its zeros are kept as data."
        )

        if count:
            warning = (
                f"The image is quantized without dither ({source}), so its "
                f"{count} exact zeros, {100.0 * share:.2f} % of the pixels with "
                "data of the working region, may be real values and are kept as "
                f"data. A zeroed area of fewer than {NO_DATA_MIN_ZERO_PIXELS} "
                "pixels, such as the core of a saturated star, then enters the "
                "fit as data: exclude it with a curated mask (data.mask_path)."
            )
    else:
        excluded = True

        if method == "SUBTRACTIVE_DITHER_2":
            reason = (
                "The image is quantized with SUBTRACTIVE_DITHER_2, which keeps "
                "exact zeros and dithers every other value: its exact zeros hold "
                "no data and are excluded."
            )
        else:
            reason = (
                "A measured value stored in floating point is almost never an "
                "exact zero: the exact zeros hold no data and are excluded."
            )

        if method == "SUBTRACTIVE_DITHER_1":
            limit = (
                "The image is quantized with SUBTRACTIVE_DITHER_1, which does not "
                "keep exact zeros: a zeroed area, such as the core of a saturated "
                "star, comes back as small values that neither this rule nor the "
                f"rule of the opening ({NO_DATA_MIN_ZERO_PIXELS} connected zeros) "
                "finds."
            )

    pixels = zeros if excluded else np.zeros(zeros.shape, dtype=bool)
    pixels.flags.writeable = False

    return ZeroPixels(
        pixels=pixels,
        quantization=method,
        zquantiz=written,
        excluded=excluded,
        zeros=count,
        data_pixels=data_pixels,
        share=share,
        reason=reason,
        limit=limit,
        warning=warning,
    )


# --- The saturation -----------------------------------------------------------


def saturation_limit(reading: HeaderReading) -> tuple[float | None, dict[str, Any]]:
    """Return the level at or above which a pixel counts as saturated.

    The limit is the saturation of the header less the sky level that a
    pipeline subtracted before the image reached BayMorph, since a saturated
    pixel stands at the saturation less that level after the subtraction.
    A value counts only when its status is usable and its unit is the unit
    of the image: a saturation in the counts of the detector is not a level
    in an image in counts per second. A sky level that does not count is
    taken as 0; without a saturation that counts there is no limit, and the
    kept segment of a saturated star is then its only protection.

    Parameters
    ----------
    reading : HeaderReading
        The reading of the header, with the declarations, whose quantities
        ``saturation`` and ``sky_level`` are read.

    Returns
    -------
    limit : float or None
        The limit, in the unit of the image, or None without a saturation
        that counts.
    record : dict
        JSON-serializable: ``case``, one of :data:`SATURATION_LESS_SKY`,
        :data:`SATURATION_ALONE` and :data:`NO_SATURATION_LIMIT`; ``why``;
        ``limit``; ``unit``; ``saturation`` and ``sky_level``, the readings
        of the two quantities, with ``used`` saying whether each entered the
        limit.

    Raises
    ------
    TypeError
        If ``reading`` is not a HeaderReading.
    ValueError
        If the reading lacks either quantity, or the limit is not a positive
        finite number, so that every pixel would count as saturated.
    """
    if not isinstance(reading, HeaderReading):
        raise TypeError(
            f"saturation_limit reads a HeaderReading, not {type(reading).__name__}."
        )

    saturation = _reading_of(reading, "saturation")
    sky = _reading_of(reading, "sky_level")
    saturation_counts, saturation_why = _in_image_unit(saturation)
    sky_counts, sky_why = _in_image_unit(sky)
    record: dict[str, Any] = {
        "unit": IMAGE_UNIT,
        "saturation": {**saturation.as_dict(), "used": saturation_counts},
        "sky_level": {**sky.as_dict(), "used": saturation_counts and sky_counts},
    }

    if not saturation_counts:
        record.update(
            case=NO_SATURATION_LIMIT,
            why=(
                f"The saturation is {saturation_why}, so no pixel counts as "
                "saturated: the kept segment of a saturated star is then its only "
                "protection."
            ),
            limit=None,
        )

        return None, record

    level = float(saturation.value)
    offset = float(sky.value) if sky_counts else 0.0
    limit = level - offset

    if not (math.isfinite(limit) and limit > 0.0):
        raise ValueError(
            f"The saturation, {level:g}, less the sky level, {offset:g}, is "
            f"{limit:g}, not a positive level: every pixel would count as "
            "saturated. Check the saturation and the sky level of the header, or "
            "declare the saturation in the unit of the image "
            "(data.calibration.saturation)."
        )

    if sky_counts:
        case = SATURATION_LESS_SKY
        why = (
            "The saturation and the sky level are both usable in the unit of the "
            "image: the limit is the saturation less the sky level."
        )
    else:
        case = SATURATION_ALONE
        why = (
            f"The saturation is usable in the unit of the image and the sky level "
            f"is {sky_why}, so it counts as 0: the limit is the saturation."
        )

    record.update(case=case, why=why, limit=limit)

    return limit, record


def _reading_of(reading: HeaderReading, name: str) -> HeaderQuantity:
    """Return one quantity of a reading, or stop when the reading lacks it."""
    try:
        quantity = reading.quantities[name]
    except KeyError:
        raise ValueError(
            f"The reading of the header holds no quantity {name!r}: a reading of "
            "read_header holds every quantity."
        ) from None

    if not isinstance(quantity, HeaderQuantity):
        raise TypeError(
            f"The quantity {name!r} of the reading is a "
            f"{type(quantity).__name__}, not a HeaderQuantity."
        )

    return quantity


def _in_image_unit(quantity: HeaderQuantity) -> tuple[bool, str]:
    """Return whether a quantity counts in the unit of the image, and why."""
    if not quantity.usable:
        return False, (
            f"not usable in the unit of the image: its status is {quantity.status!r}"
        )

    if quantity.unit != IMAGE_UNIT:
        return False, (
            f"not usable in the unit of the image: its unit is {quantity.unit!r}"
        )

    value = quantity.value

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"The {quantity.name} read as usable is {value!r}, not a finite number."
        )

    return True, "usable in the unit of the image"


__all__ = [
    "CURATED_STAGE",
    "CURATED_VERSION",
    "MOST_OF_THE_REGION",
    "NO_SATURATION_LIMIT",
    "QUANTIZATION_METHODS",
    "SATURATION_ALONE",
    "SATURATION_LESS_SKY",
    "CuratedMask",
    "ZeroPixels",
    "curated_from_settings",
    "quantization",
    "read_curated_mask",
    "saturation_limit",
    "zero_pixels",
]
