"""The masks of the preparation: the curated mask, the zeros, the saturation and
the masks stage.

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

The exact zeros of an image whose stored values are continuous hold no data,
whatever the size of their area: a pipeline writes 0 in the zeroed core of a
saturated star or along a bad column, while a measured value in floating
point is almost never an exact zero. The opening makes the areas of at least
100 connected zeros pixels without data (AD-053); :func:`zero_pixels` finds
the others. In an image whose stored values are quantized a zero can be a
real value, so its zeros are kept as data, with a warning: an image stored in
integers, a tile-compressed image quantized without dither, where real values
near 0 come back as exact zeros, and an image stored in floating point whose
pixels with data all hold integer values, as an image of counts does.
Leaving real zeros out would raise the scale of the sky by about 5 % for a
quantization step of a quarter of the scale of the noise, and by about 11 %
for half of it (computed for Gaussian noise about a level of 0), and lowers
it by about 11 % in an image of 3 counts per pixel (measured).
:func:`quantization` reads the method of the quantization from the header of
the compressed HDU, without its data.

:func:`saturation_limit` gives the level, in the unit of the image, at or
above which a pixel counts as saturated, from the reading of the header.

The masks stage is made of two functions, one before and one after the sky
stage, so that the sky is measured without the pixels that hold no data and
the fitting mask leaves out the negative outliers that the sky finds:

- :func:`excluded_pixels`, the pixels excluded in every mode, on the working
  region: the pixels without data, the zeros and the saturated pixels;
- :func:`fitting_mask`, the support of the likelihood on the cutout: the
  contaminant mask, the curated mask as ``data.mask_mode`` combines them,
  the excluded pixels and the negative outliers of the sky, with the share
  of the target and of its light that each mask takes. It stops when the
  support left to the target holds no morphology to fit.

Each returns a product for the product store. A masked pixel is never data:
no mode returns an excluded pixel to the fit.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from astropy.io import fits
from numpy.typing import NDArray

from baymorph.core.correlated_noise import FIELD_SEPARATED_GROWTH_PIXELS
from baymorph.preparation.contaminants import TARGET_SOURCE_GROWTH_WIDTHS, light_level
from baymorph.preparation.header import IMAGE_UNIT, HeaderQuantity, HeaderReading
from baymorph.preparation.identity import FileIdentity, file_identity, stage_identity
from baymorph.preparation.opening import (
    NO_DATA_MIN_ZERO_PIXELS,
    OpenedObservation,
    WorkingRegion,
    image_hdu,
    read_hdu_pixels,
)
from baymorph.preparation.profile import grown
from baymorph.preparation.store import StageProduct

if TYPE_CHECKING:
    # cutout.py imports this module, and sky.py imports cutout.py: the types
    # of their products are named here for the annotations only.
    from baymorph.preparation.cutout import Cutout
    from baymorph.preparation.sky import Sky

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

EXCLUDED_STAGE = "excluded_pixels"
"""Name of the product of :func:`excluded_pixels` in the product store."""

EXCLUDED_VERSION = 1
"""Version of the rules of :func:`excluded_pixels`; raising it changes every
identity."""

SATURATION_PROTECTION = (
    "No pixel counts as saturated, since the header gives no saturation in the "
    "unit of the image: the kept segment of a saturated star, grown, is then its "
    "only protection, and a saturated core of the target enters the fit as data: "
    "declare data.calibration.saturation in the unit of the image, or cover the "
    "core with a curated mask (data.mask_path)."
)
"""What the record of the excluded pixels states when there is no saturation
limit."""

FITTING_MASK_STAGE = "fitting_mask"
"""Name of the product of :func:`fitting_mask` in the product store."""

FITTING_MASK_VERSION = 1
"""Version of the rules of :func:`fitting_mask`; raising it changes every
identity."""

MASK_MODES = ("union", "exact", "replace")
"""The values of ``data.mask_mode``. ``union`` excludes the curated mask and the
contaminant mask; ``exact`` and ``replace``, two names of one rule, put the
curated mask in place of the contaminant mask, the target sources included.
In every mode the excluded pixels and the negative outliers are excluded."""

CONTAMINANT_RULES = ("local_excess", "all_segments")
"""The values of ``preparation.masking.contaminant_rule``: the segments that the
release keeps, which hold a source above the light of the target (AD-050), or
every segment but the target."""

FITTING_MASK_COMPONENTS = (
    "no_data",
    "zeros",
    "saturated",
    "negative_outliers",
    "segments",
    "target_sources",
    "curated",
)
"""The components of the fitting mask, in the order of the record. The first
four are excluded in every mode; the contaminant mask, ``segments`` and
``target_sources``, is made under ``union`` only, and ``curated`` when a curated
mask is declared."""

ALWAYS_EXCLUDED = ("no_data", "zeros", "saturated", "negative_outliers")
"""The components of the fitting mask that every mode excludes: a masked pixel
is never data, and a pixel that the curated mask forgets stays excluded."""

LINE_SPREAD_PIXELS = 0.5
"""Smallest standard deviation, in pixels, of the pixel centres of the target
support along their minor principal axis: a support below it is a line, such
as a sliver of the target left between masks, which holds no two-dimensional
morphology to fit. A strip one pixel wide has a standard deviation of 0 across
it, and a strip two pixels wide exactly 0.5, which is not a line. A trail or a
bad column one pixel wide in the image is not a line here: the smoothing of
the detection widens its segment to about 12 pixels (a trail of 60 pixels at
50 sky scales spreads by 2.84 pixels), so the rule stops on it only when masks
cut its segment to a line."""

EVIDENCE_STATEMENT = (
    "The release and the target sources choose the support from the same data, "
    "identically for every model of one preparation. Target sources are "
    "departures from an elliptically symmetric level: an evidence computed with "
    "target_sources true is conditional on that selection, which removes compact "
    "non-elliptical structure and with it part of the evidence for a bar, an arm, "
    "a ring or a broken disc (AD-048). Relative evidences are comparable within a "
    "preparation among elliptically symmetric models. A comparison with an AD-048 "
    "family uses target_sources false or a curated mask declared before the fit. "
    "Across preparations they are not comparable."
)
"""What an evidence computed on the fitting mask is conditional on, which the
record of every fitting mask states."""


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

    def product(self) -> StageProduct:
        """Return the curated mask as a product of the store.

        The pixels are not stored: they follow from the file of the mask,
        whose content the identity covers, and the fitting mask stores them on
        the cutout.
        """
        return StageProduct(
            stage=CURATED_STAGE,
            version=CURATED_VERSION,
            identity=self.identity,
            record=dict(self.record),
        )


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
    Astropy up to 8.0.1 writes ``NO_DITHER`` there too (from 8.0.2 it writes
    no ``ZQUANTIZ``), and ``NONE`` declares no quantization.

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
    integer_valued : bool
        Whether every pixel with data holds an integer value, which keeps the
        zeros as data. It is tested only in an image stored in floating point
        and not quantized, and is False in every other image.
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
    integer_valued: bool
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
                "the exact zeros of an image whose stored values are continuous, "
                "outside the pixels without data of the opening; the zeros of an "
                "image whose stored values are quantized are kept as data"
            ),
            "quantization": self.quantization,
            "zquantiz": self.zquantiz,
            "excluded": self.excluded,
            "integer_valued": self.integer_valued,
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

    The zeros of an image whose stored values are continuous hold no data and
    are excluded. In an image whose stored values are quantized a zero can be
    a real value: the zeros are kept as data, their share is recorded, and a
    warning names the risk.

    - In an image stored in floating point the zeros hold no data and are
      excluded: a measured value is almost never an exact zero. Under
      ``SUBTRACTIVE_DITHER_2`` the exact zeros come back as zeros and every
      other value is dithered, so they are excluded as well.
    - In an image stored in integers, ``BITPIX > 0`` in the header of the
      image (for a tile-compressed HDU, the type of the image before its
      compression, ``ZBITPIX``), zeros may be real values, such as counts of
      zero, whether or not ``BSCALE`` and ``BZERO`` scale the integers to
      floating point: the stored type decides, not the type of the pixels in
      memory. The zeros are kept as data, and the warning says that a zeroed
      area of any size, such as the core of a saturated star, then enters the
      fit as data, since the opening takes areas of zeros as pixels without
      data only in an image stored in floating point.
    - In a tile-compressed image quantized without dither, ``ZQUANTIZ =
      'NO_DITHER'`` or no ``ZQUANTIZ`` on a quantized floating-point HDU,
      real values near 0 come back as exact zeros. The zeros are kept as
      data, and the warning says that a zeroed area of fewer than
      ``NO_DATA_MIN_ZERO_PIXELS`` pixels, such as the core of a saturated
      star, then enters the fit as data.
    - In an image stored in floating point and not quantized whose pixels
      with data all hold integer values, as an image of counts does, the
      zeros may be counts of zero. They are kept as data, with the warning
      of the zeroed areas of fewer than ``NO_DATA_MIN_ZERO_PIXELS`` pixels.
      One pixel with data that is not an integer is enough for the zeros to
      be excluded. Below about 0.5 counts per pixel the zeros are so many
      that they join into large connected areas, which the opening takes as
      pixels without data whatever this rule decides, so such an image loses
      part of its real zeros; below about 0.4 counts per pixel the cutout
      stage stops on it, as quantized more coarsely than its noise.
    - Under ``SUBTRACTIVE_DITHER_1`` the quantization does not keep exact
      zeros: a zeroed area comes back as small values, which neither this
      rule nor the rule of the opening finds. The record states this limit.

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
    integer_valued = False

    if not opened.floating_point:
        # The stored type of the header decides, BITPIX > 0, whatever BSCALE
        # and BZERO make of the integers in memory.
        excluded = False
        reason = (
            "The image is stored in integers, which may hold real zeros, such as "
            "counts of zero, whether or not BSCALE and BZERO scale them to "
            "floating point: its zeros are kept as data."
        )

        if count:
            warning = (
                f"The image is stored in integers, so its {count} exact zeros, "
                f"{100.0 * share:.2f} % of the pixels with data of the working "
                "region, may be real values and are kept as data. A zeroed area "
                "of any size, such as the core of a saturated star, then enters "
                "the fit as data, since the opening takes areas of zeros as pixels "
                "without data only in an image stored in floating point: exclude "
                "it with a curated mask (data.mask_path)."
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
    elif method is None and _integer_valued(opened.pixels, with_data):
        excluded = False
        integer_valued = True
        reason = (
            "The image is stored in floating point but holds only integer values, "
            "as an image of counts does, so its zeros may be real values: they are "
            "kept as data."
        )

        if count:
            warning = (
                "The image holds only integer values, as an image of counts does, "
                f"so its {count} exact zeros, {100.0 * share:.2f} % of the pixels "
                "with data of the working region, may be real values and are kept "
                f"as data. A zeroed area of fewer than {NO_DATA_MIN_ZERO_PIXELS} "
                "pixels, such as the core of a saturated star, then enters the fit "
                "as data: exclude it with a curated mask (data.mask_path)."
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
        integer_valued=integer_valued,
        zeros=count,
        data_pixels=data_pixels,
        share=share,
        reason=reason,
        limit=limit,
        warning=warning,
    )


def _integer_valued(pixels: NDArray[np.float64], with_data: NDArray[np.bool_]) -> bool:
    """Return whether every pixel with data holds an integer value.

    The pixels with data are finite: the pixels without data of the opening
    hold the others.
    """
    values = np.asarray(pixels)[with_data]

    return bool(np.all(np.floor(values) == values))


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
    kept segment of a saturated star is then its only protection, and a
    saturated core of the target enters the fit as data: declare
    data.calibration.saturation in the unit of the image, or cover the core
    with a curated mask (data.mask_path).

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
                "protection, and a saturated core of the target enters the fit as "
                "data: declare data.calibration.saturation in the unit of the "
                "image, or cover the core with a curated mask (data.mask_path)."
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


# --- The excluded pixels: the masks stage before the sky ---------------------


@dataclass(frozen=True, eq=False)
class ExcludedPixels:
    """The pixels excluded from the fit in every mode, on the working region.

    Parameters
    ----------
    no_data : ndarray of bool
        The pixels without data of the opening, ``True`` = excluded;
        read-only.
    zeros : ndarray of bool
        The exact zeros excluded by :func:`zero_pixels`, outside the pixels
        without data; read-only.
    saturated : ndarray of bool
        The pixels with data at or above the saturation limit; read-only, all
        False without a limit.
    pixels : ndarray of bool
        Their union, read-only.
    zero_pixels : ZeroPixels
        The zeros, with the rule applied and its reason.
    saturation : Mapping
        The record of :func:`saturation_limit`.
    limit : float or None
        The saturation limit, in the unit of the image, or None.
    cutout_maximum : float or None
        The largest value of the pixels with data inside the cutout; None
        when the cutout holds none.
    maximum_over_limit : float or None
        ``cutout_maximum / limit``; None without a limit.
    opening_identity : str
        Identity of the opening whose pixels and header were read.
    cutout_identity : str
        Identity of the cutout whose maximum was read.
    identity : str
        Identity of the product.
    warnings : tuple of str
        What the stages that use the pixels record and show.
    record : Mapping
        What the stage found, JSON-serializable.
    """

    no_data: NDArray[np.bool_] = field(repr=False)
    zeros: NDArray[np.bool_] = field(repr=False)
    saturated: NDArray[np.bool_] = field(repr=False)
    pixels: NDArray[np.bool_] = field(repr=False)
    zero_pixels: ZeroPixels = field(repr=False)
    saturation: Mapping[str, Any] = field(repr=False)
    limit: float | None
    cutout_maximum: float | None
    maximum_over_limit: float | None
    opening_identity: str
    cutout_identity: str
    identity: str
    warnings: tuple[str, ...]
    record: Mapping[str, Any] = field(repr=False)

    def as_dict(self) -> dict[str, Any]:
        """Return the excluded pixels of the working region for a record,
        JSON-serializable."""
        return {
            "rule": (
                "the pixels without data of the opening, the exact zeros and the "
                "saturated pixels, excluded in every mode of data.mask_mode"
            ),
            "pixels": int(np.count_nonzero(self.pixels)),
            "no_data": int(np.count_nonzero(self.no_data)),
            "zeros": self.zero_pixels.as_dict(),
            "saturation": {
                **copy.deepcopy(dict(self.saturation)),
                "pixels": int(np.count_nonzero(self.saturated)),
                "cutout_maximum": self.cutout_maximum,
                "maximum_over_limit": self.maximum_over_limit,
            },
        }

    def product(self) -> StageProduct:
        """Return the product of the stage, for the product store.

        The arrays are not stored: they follow from the file and the header,
        whose content the identity covers, and the fitting mask stores them
        on the cutout.
        """
        return StageProduct(
            stage=EXCLUDED_STAGE,
            version=EXCLUDED_VERSION,
            identity=self.identity,
            record=dict(self.record),
        )


def excluded_pixels(opened: OpenedObservation, cutout: Cutout) -> ExcludedPixels:
    """Return the pixels excluded from the fit in every mode, as the masks stage.

    The excluded pixels are, on the working region:

    - the pixels without data of the opening;
    - the exact zeros of :func:`zero_pixels`, whatever the size of their area;
    - the saturated pixels: the pixels with data at or above the limit of
      :func:`saturation_limit`, the saturation of the header less the sky
      level that a pipeline subtracted, both in the unit of the image.
      Without a limit no pixel counts as saturated, as the record states:
      the kept segment of a saturated star, grown, is then its only
      protection, and a saturated core of the target enters the fit as data:
      declare data.calibration.saturation in the unit of the image, or cover
      the core with a curated mask (data.mask_path).

    No mode of ``data.mask_mode`` and no curated mask returns them to the
    fit: a masked pixel is never data. The record holds the largest value of
    the pixels with data inside the cutout and its ratio to the limit, so
    that a limit that the image never reaches, such as the saturation of a
    detector in counts on an image in count rates, shows.

    Parameters
    ----------
    opened : OpenedObservation
        The product of the opening.
    cutout : Cutout
        The product of the cutout stage, made on the same pixels.

    Returns
    -------
    ExcludedPixels
        The three kinds of excluded pixels and their union, with the record
        and the identity.

    Raises
    ------
    TypeError
        If ``opened`` or ``cutout`` is not the product of its stage.
    ValueError
        If the cutout was made on other pixels, or as :func:`zero_pixels`
        and :func:`saturation_limit`.
    """
    # cutout.py imports this module, so its product is imported here.
    from baymorph.preparation.cutout import Cutout

    if not isinstance(opened, OpenedObservation):
        raise TypeError(
            "excluded_pixels takes the OpenedObservation of the opening stage, not "
            f"{type(opened).__name__}."
        )

    if not isinstance(cutout, Cutout):
        raise TypeError(
            "excluded_pixels takes the Cutout of the cutout stage, not "
            f"{type(cutout).__name__}."
        )

    if cutout.record.get("image_identity") != opened.image_identity:
        raise ValueError(
            "The cutout was measured on other pixels than those of this opening: "
            "run the cutout stage on this opening."
        )

    zeros = zero_pixels(opened)
    limit, saturation = saturation_limit(opened.reading)
    image = np.asarray(opened.pixels, dtype=float)
    no_data = np.array(opened.no_data, dtype=bool)
    with_data = ~no_data

    if limit is None:
        saturated = np.zeros(image.shape, dtype=bool)
    else:
        saturated = with_data & (np.where(with_data, image, -np.inf) >= limit)

    pixels = no_data | zeros.pixels | saturated
    rows, columns = _cutout_slices(cutout)
    inside = image[rows, columns][with_data[rows, columns]]
    maximum = float(np.max(inside)) if inside.size else None
    ratio = None if limit is None or maximum is None else maximum / limit
    warnings = [] if zeros.warning is None else [zeros.warning]
    limitations = [SATURATION_PROTECTION] if limit is None else []

    for array in (no_data, saturated, pixels):
        array.flags.writeable = False

    identity = stage_identity(
        stage=EXCLUDED_STAGE,
        version=EXCLUDED_VERSION,
        settings={},
        upstream={"opening": opened.identity, "cutout": cutout.identity},
    )
    excluded = ExcludedPixels(
        no_data=no_data,
        zeros=zeros.pixels,
        saturated=saturated,
        pixels=pixels,
        zero_pixels=zeros,
        saturation=MappingProxyType(saturation),
        limit=limit,
        cutout_maximum=maximum,
        maximum_over_limit=ratio,
        opening_identity=opened.identity,
        cutout_identity=cutout.identity,
        identity=identity,
        warnings=tuple(warnings),
        record=MappingProxyType({}),
    )
    record = {
        "stage": EXCLUDED_STAGE,
        "version": EXCLUDED_VERSION,
        "frame": "the working region of the opening",
        **excluded.as_dict(),
        "cutout": {
            "bounds": dict(cutout.bounds),
            "pixels": int(np.count_nonzero(pixels[rows, columns])),
            "no_data": int(np.count_nonzero(no_data[rows, columns])),
            "zeros": int(np.count_nonzero(zeros.pixels[rows, columns])),
            "saturated": int(np.count_nonzero(saturated[rows, columns])),
            "maximum": maximum,
            "maximum_over_limit": ratio,
        },
        "warnings": list(warnings),
        "limitations": limitations,
        "opening_identity": opened.identity,
        "cutout_identity": cutout.identity,
        "identity": identity,
    }

    return replace(excluded, record=MappingProxyType(record))


# --- The fitting mask: the masks stage after the sky --------------------------


@dataclass(frozen=True, eq=False)
class FittingMask:
    """The fitting mask of an observation: the support of the likelihood.

    Every array lies on the cutout, ``[ymin:ymax, xmin:xmax]`` of the whole
    image, ``True`` = excluded for the masks.

    Parameters
    ----------
    mode : str
        ``data.mask_mode``, one of :data:`MASK_MODES`.
    contaminant_rule : str
        ``preparation.masking.contaminant_rule``, one of
        :data:`CONTAMINANT_RULES`.
    growth : float
        The growth of the contaminant segments, in pixels.
    xmin, xmax, ymin, ymax : int
        The bounds of the cutout, half-open, in pixels of the whole image.
    origin : tuple of int
        The pixel ``(x, y)`` of the whole image at the first element of the
        arrays of the working region.
    components : Mapping of str to ndarray of bool
        The components that the mode uses, among
        :data:`FITTING_MASK_COMPONENTS`, each read-only.
    pixels : ndarray of bool
        The fitting mask: the union of the components that the record names;
        read-only.
    target_segment : ndarray of bool
        The target segment inside the cutout; read-only.
    light : ndarray of float
        The light level of the release on the cutout, from which the record
        measures the light under each mask; read-only.
    identity : str
        Identity of the product.
    warnings : tuple of str
        What the stage records and shows.
    record : Mapping
        What the stage decided and measured, JSON-serializable.
    """

    mode: str
    contaminant_rule: str
    growth: float
    xmin: int
    xmax: int
    ymin: int
    ymax: int
    origin: tuple[int, int]
    components: Mapping[str, NDArray[np.bool_]] = field(repr=False)
    pixels: NDArray[np.bool_] = field(repr=False)
    target_segment: NDArray[np.bool_] = field(repr=False)
    light: NDArray[np.float64] = field(repr=False)
    identity: str
    warnings: tuple[str, ...]
    record: Mapping[str, Any] = field(repr=False)

    @property
    def shape(self) -> tuple[int, int]:
        """tuple of int : Shape of the cutout as ``(ny, nx)``."""
        return (self.ymax - self.ymin, self.xmax - self.xmin)

    @property
    def slices(self) -> tuple[slice, slice]:
        """tuple of slice : The rows and the columns of the cutout in the
        arrays of the working region, such as ``opened.pixels``."""
        return (
            slice(self.ymin - self.origin[1], self.ymax - self.origin[1]),
            slice(self.xmin - self.origin[0], self.xmax - self.origin[0]),
        )

    @property
    def target_support(self) -> NDArray[np.bool_]:
        """ndarray of bool : The target segment inside the cutout less the
        fitting mask, ``True`` = in the support."""
        return self.target_segment & ~self.pixels

    def rebuild(self) -> NDArray[np.bool_]:
        """Return the fitting mask rebuilt from its product
        (:func:`rebuild_fitting_mask`)."""
        return rebuild_fitting_mask(self.product())

    def product(self) -> StageProduct:
        """Return the product of the stage, for the product store.

        The components, the target segment and the light level are saved as
        arrays, and the fitting mask as an image, ``fitting_mask``, 1 =
        excluded, that a viewer of FITS files opens.
        """
        arrays = {name: array for name, array in self.components.items()}
        arrays["target_segment"] = self.target_segment
        arrays["light_level"] = self.light

        return StageProduct(
            stage=FITTING_MASK_STAGE,
            version=FITTING_MASK_VERSION,
            identity=self.identity,
            record=dict(self.record),
            arrays=arrays,
            images={"fitting_mask": self.pixels.astype(np.uint8)},
        )


def rebuild_fitting_mask(product: StageProduct) -> NDArray[np.bool_]:
    """Rebuild a fitting mask from the components and the record of its product.

    The fitting mask is the union of the components that its record names
    under ``composition`` and ``union_of``; the stored image is not read.

    Parameters
    ----------
    product : StageProduct
        The product of :func:`fitting_mask`, as made or as read from the
        store.

    Returns
    -------
    ndarray of bool
        The fitting mask, ``True`` = excluded, on the cutout.

    Raises
    ------
    TypeError
        If ``product`` is not a StageProduct.
    ValueError
        If it is not the product of the fitting mask, or a component that the
        record names is missing or has another shape than the cutout.
    """
    if not isinstance(product, StageProduct):
        raise TypeError(
            f"rebuild_fitting_mask takes a StageProduct, not {type(product).__name__}."
        )

    if product.stage != FITTING_MASK_STAGE:
        raise ValueError(
            f"The product is that of the stage {product.stage!r}, not of "
            f"{FITTING_MASK_STAGE!r}."
        )

    shape = tuple(product.record["cutout"]["shape"])
    rebuilt = np.zeros(shape, dtype=bool)

    for name in product.record["composition"]["union_of"]:
        if name not in product.arrays:
            raise ValueError(
                f"The record of the fitting mask names the component {name!r}, "
                "which its product does not hold."
            )

        component = np.asarray(product.arrays[name], dtype=bool)

        if component.shape != shape:
            raise ValueError(
                f"The component {name!r} has the shape {component.shape}, the "
                f"cutout {shape}."
            )

        rebuilt |= component

    return rebuilt


def fitting_mask(
    cutout: Cutout,
    excluded: ExcludedPixels,
    sky: Sky,
    *,
    mode: str = "union",
    contaminant_rule: str = "local_excess",
    growth: float | None = None,
    curated: CuratedMask | None = None,
) -> FittingMask:
    """Return the fitting mask of the cutout, as the masks stage after the sky.

    The fitting mask is the union of, on the cutout:

    - the contaminant mask, under ``union``: with ``local_excess``, the
      segments that the release of the cutout stage keeps (AD-050), grown by
      ``growth`` pixels (AD-051); with ``all_segments``, every segment but
      the target, grown likewise; and, under either rule, the target sources
      of the release, the compact sources inside the target segment, grown
      by :data:`~baymorph.preparation.contaminants.TARGET_SOURCE_GROWTH_WIDTHS`
      widths of a point source in the smoothed image, each source whole and
      its growth limited to the radii beyond their inner radius;
    - the curated mask, ``data.mask_path``: added to the contaminant mask
      under ``union``, in its place under ``exact`` and ``replace``, two
      names of one rule, so that the user's mask then decides alone which
      sources are masked, the target sources included;
    - in every mode, the excluded pixels (:func:`excluded_pixels`) and the
      negative outliers of the sky on the cutout
      (:func:`baymorph.preparation.sky.measure_sky`, AD-043): a pixel that
      the curated mask forgets stays excluded.

    The target support, the target segment inside the cutout less the
    fitting mask, must hold at least the ``n_pixels`` of the detection, the
    smallest source it accepts, and must not be a line: the standard
    deviation of its pixel centres along their minor principal axis must be
    at least :data:`LINE_SPREAD_PIXELS`. Otherwise the stage stops with the
    remedy, since such a support holds no morphology to fit.

    The record holds, for each mask and for the fitting mask, its pixels and
    its share of the cutout, of the target segment inside the cutout, and of
    the light of the galaxy in the cutout. The light is the light level of
    the last pass of the release, read at every pixel whatever the masks: a
    mask's share is the sum of the positive light level over its pixels
    divided by that sum over the cutout. The masks overlap, so their shares
    do not add up. The record also holds the composition that
    :func:`rebuild_fitting_mask` follows, the segments that the release kept,
    :data:`EVIDENCE_STATEMENT`, and the warnings of the excluded pixels, such
    as zeros kept as data.

    Parameters
    ----------
    cutout : Cutout
        The product of the cutout stage.
    excluded : ExcludedPixels
        The excluded pixels of the same cutout.
    sky : Sky
        The product of the sky stage on the same cutout and excluded pixels.
    mode : {"union", "exact", "replace"}, default="union"
        ``data.mask_mode``.
    contaminant_rule : {"local_excess", "all_segments"}, default="local_excess"
        ``preparation.masking.contaminant_rule``.
    growth : float, optional
        ``preparation.masking.contaminant_growth_pixels``, at least 0. None
        takes the default of the configuration: 20 pixels under ``union`` and
        0 otherwise. A growth above 0 under ``exact`` or ``replace`` is
        refused, as the configuration refuses it, since those modes do not
        use the contaminant segments.
    curated : CuratedMask, optional
        The curated mask; it must be the one that the cutout stage read,
        which is taken when None is given.

    Returns
    -------
    FittingMask
        The fitting mask, its components, the target segment, the light
        level, the identity and the record.

    Raises
    ------
    TypeError
        If an input is not the product of its stage.
    ValueError
        If the products were made on different cutouts, a setting is not
        valid, ``exact`` or ``replace`` lacks a curated mask, or the target
        support is degenerate.
    """
    # cutout.py imports this module, and sky.py imports cutout.py, so their
    # products are imported here.
    from baymorph.preparation.cutout import Cutout
    from baymorph.preparation.sky import Sky

    if not isinstance(cutout, Cutout):
        raise TypeError(
            "fitting_mask takes the Cutout of the cutout stage, not "
            f"{type(cutout).__name__}."
        )

    if not isinstance(excluded, ExcludedPixels):
        raise TypeError(
            "fitting_mask takes the ExcludedPixels of excluded_pixels, not "
            f"{type(excluded).__name__}."
        )

    if not isinstance(sky, Sky):
        raise TypeError(
            f"fitting_mask takes the Sky of measure_sky, not {type(sky).__name__}."
        )

    if excluded.cutout_identity != cutout.identity:
        raise ValueError(
            "The excluded pixels were found for another cutout: run excluded_pixels "
            "on this cutout."
        )

    if sky.cutout_identity != cutout.identity or (
        sky.excluded_identity != excluded.identity
    ):
        raise ValueError(
            "The sky was measured on another cutout or other excluded pixels: run "
            "measure_sky on this cutout and these excluded pixels."
        )

    if not isinstance(mode, str) or mode not in MASK_MODES:
        raise ValueError(f"data.mask_mode is one of {MASK_MODES}; got {mode!r}.")

    if not isinstance(contaminant_rule, str) or (
        contaminant_rule not in CONTAMINANT_RULES
    ):
        raise ValueError(
            "preparation.masking.contaminant_rule is one of "
            f"{CONTAMINANT_RULES}; got {contaminant_rule!r}."
        )

    growth_value, growth_source = _checked_growth(growth, mode)
    declared = _checked_curated(curated, cutout)

    if mode != "union" and declared is None:
        raise ValueError(
            f"data.mask_mode {mode!r} puts the curated mask in place of the "
            "contaminant mask, and this preparation has none: declare it in "
            "data.mask_path and pass it to the cutout stage, or use mask_mode "
            "'union'."
        )

    rows, columns = _cutout_slices(cutout)
    shape = (cutout.ymax - cutout.ymin, cutout.xmax - cutout.xmin)

    if sky.negative_outliers.shape != shape:
        raise ValueError(
            f"The negative outliers of the sky have the shape "
            f"{sky.negative_outliers.shape}, the cutout {shape}."
        )

    labels = np.asarray(cutout.detection.labels)
    release = cutout.release
    target_label = int(cutout.selection.label)
    components: dict[str, NDArray[np.bool_]] = {
        "no_data": excluded.no_data[rows, columns],
        "zeros": excluded.zeros[rows, columns],
        "saturated": excluded.saturated[rows, columns],
        "negative_outliers": np.asarray(sky.negative_outliers, dtype=bool),
    }

    if mode == "union":
        if contaminant_rule == "local_excess":
            segments = release.kept_segments(labels)
            masked_labels = list(release.kept)
        else:
            segments = (labels > 0) & (labels != target_label)
            masked_labels = [int(number) for number in np.unique(labels[segments])]

        components["segments"] = _grown_on(segments, growth_value, rows, columns)
        sources = release.target_sources
        components["target_sources"] = (
            np.zeros(shape, dtype=bool)
            if sources is None
            else sources.mask(sources.growth)[rows, columns]
        )
    else:
        masked_labels = []

    if declared is not None:
        components["curated"] = declared.pixels[rows, columns]

    components = {
        name: _read_only(components[name])
        for name in FITTING_MASK_COMPONENTS
        if name in components
    }
    union_of = list(components)
    pixels = np.zeros(shape, dtype=bool)

    for name in union_of:
        pixels |= components[name]

    target = _read_only(labels[rows, columns] == target_label)
    support = target & ~pixels
    n_pixels = int(cutout.detection.settings["n_pixels"])
    spread, line = _minor_spread(support)
    support_pixels = int(np.count_nonzero(support))

    if support_pixels < n_pixels or line:
        raise ValueError(
            _degenerate_support(
                support_pixels=support_pixels,
                n_pixels=n_pixels,
                spread=spread,
                line=support_pixels >= n_pixels,
                target=target,
                components=components,
                mode=mode,
                growth=growth_value,
                contaminant_rule=contaminant_rule,
            )
        )

    if release.level_mask is None:
        raise ValueError(
            "The release of the cutout holds no mask of its light level, so the "
            "light under the masks cannot be measured: run the cutout stage."
        )

    level = light_level(
        cutout.detection.smoothed,
        release.ellipse,
        release.level_mask,
        sky=release.sky_plane,
        sky_radius=release.sky_radius,
    )
    light = _read_only(np.array(level[rows, columns], dtype=float))
    pixels.flags.writeable = False
    exclusion = _exclusion_record(components, pixels, target, light)
    settings = {
        "mode": mode,
        "contaminant_rule": contaminant_rule,
        "growth": growth_value,
        "target_source_growth_widths": TARGET_SOURCE_GROWTH_WIDTHS,
        "line_spread_pixels": LINE_SPREAD_PIXELS,
    }
    identity = stage_identity(
        stage=FITTING_MASK_STAGE,
        version=FITTING_MASK_VERSION,
        settings=settings,
        upstream={
            "cutout": cutout.identity,
            "excluded_pixels": excluded.identity,
            "sky": sky.identity,
        },
    )
    replaced = (
        None
        if mode == "union"
        else (
            "the contaminant mask, the segments kept by the release and the target "
            "sources, which the curated mask replaces"
        )
    )
    record = {
        "stage": FITTING_MASK_STAGE,
        "version": FITTING_MASK_VERSION,
        "settings": {**settings, "growth_source": growth_source},
        "mode": {
            "value": mode,
            "rule": (
                "the curated mask, when declared, and the contaminant mask"
                if mode == "union"
                else (
                    "the curated mask in place of the contaminant mask, the target "
                    "sources included; exact and replace are two names of one rule"
                )
            ),
            "replaced": replaced,
            "always_excluded": list(ALWAYS_EXCLUDED),
        },
        "composition": {
            "union_of": union_of,
            "rule": (
                "the fitting mask is the union of the components named here, "
                "True = excluded"
            ),
        },
        "contaminants": {
            "rule": contaminant_rule,
            "kept_labels": list(release.kept),
            "masked_labels": masked_labels,
            "growth": growth_value,
            "target_sources": (
                None if release.target_sources is None else release.target_sources.count
            ),
            "target_source_growth": (
                None
                if release.target_sources is None
                else release.target_sources.growth
            ),
            "target_source_growth_widths": TARGET_SOURCE_GROWTH_WIDTHS,
            "target_source_rule": (
                "the target sources, whole, grown, their growth limited to the "
                "radii beyond their inner radius"
            ),
            "used": mode == "union",
        },
        "curated_mask": None if declared is None else declared.identity,
        "cutout": {
            "bounds": dict(cutout.bounds),
            "shape": list(shape),
            "origin": {"x": cutout.origin[0], "y": cutout.origin[1]},
            "frame": "every array of the product lies on the cutout",
        },
        "support": {
            "target_segment_pixels": int(np.count_nonzero(target)),
            "pixels": support_pixels,
            "minimum_pixels": n_pixels,
            "minor_axis_spread": spread,
            "line_below": LINE_SPREAD_PIXELS,
            "rule": (
                "the target segment inside the cutout less the fitting mask; it "
                "holds at least the n_pixels of the detection and its pixel "
                "centres spread by at least line_below pixels along their minor "
                "principal axis"
            ),
        },
        "exclusion": exclusion,
        "evidence": EVIDENCE_STATEMENT,
        "cutout_identity": cutout.identity,
        "excluded_identity": excluded.identity,
        "sky_identity": sky.identity,
        "warnings": list(excluded.warnings),
        "identity": identity,
    }

    return FittingMask(
        mode=mode,
        contaminant_rule=contaminant_rule,
        growth=growth_value,
        xmin=cutout.xmin,
        xmax=cutout.xmax,
        ymin=cutout.ymin,
        ymax=cutout.ymax,
        origin=cutout.origin,
        components=MappingProxyType(components),
        pixels=pixels,
        target_segment=target,
        light=light,
        identity=identity,
        warnings=tuple(excluded.warnings),
        record=MappingProxyType(record),
    )


def _cutout_slices(cutout: Cutout) -> tuple[slice, slice]:
    """Return the rows and the columns of a cutout in the working region."""
    left, bottom = cutout.origin

    return (
        slice(cutout.ymin - bottom, cutout.ymax - bottom),
        slice(cutout.xmin - left, cutout.xmax - left),
    )


def _read_only(array: NDArray[Any]) -> NDArray[Any]:
    """Return a read-only copy of an array."""
    copied = np.array(array, copy=True)
    copied.flags.writeable = False

    return copied


def _checked_growth(growth: Any, mode: str) -> tuple[float, str]:
    """Return the growth of the contaminant segments and where it comes from."""
    if growth is None:
        # The derived default of the configuration.
        value = float(FIELD_SEPARATED_GROWTH_PIXELS) if mode == "union" else 0.0

        return value, f"the default of data.mask_mode {mode!r}"

    if (
        isinstance(growth, bool)
        or not isinstance(growth, Real)
        or not math.isfinite(growth)
        or growth < 0
    ):
        raise ValueError(
            "preparation.masking.contaminant_growth_pixels must be a finite number "
            f"of at least 0; got {growth!r}."
        )

    if growth > 0 and mode != "union":
        raise ValueError(
            "preparation.masking.contaminant_growth_pixels grows the detected "
            f"contaminant segments, which data.mask_mode {mode!r} does not use: set "
            "it to 0, or use mask_mode 'union'."
        )

    return float(growth), "declared"


def _checked_curated(curated: Any, cutout: Cutout) -> CuratedMask | None:
    """Return the curated mask of the cutout stage, or refuse another one."""
    if curated is None:
        return cutout.curated

    if not isinstance(curated, CuratedMask):
        raise TypeError(
            "fitting_mask takes the CuratedMask of read_curated_mask, not "
            f"{type(curated).__name__}."
        )

    if cutout.curated is None or curated.identity != cutout.curated.identity:
        raise ValueError(
            "The curated mask is read once and left out of every measurement of "
            "the cutout stage: pass the curated mask that the cutout stage read, "
            "or run the cutout stage with this one."
        )

    return curated


def _grown_on(
    mask: NDArray[np.bool_], growth: float, rows: slice, columns: slice
) -> NDArray[np.bool_]:
    """Return a mask of the working region grown by ``growth``, on a box.

    The mask is grown on the box padded by more than the growth, which gives
    on the box the pixels of the mask grown on the whole working region: a
    pixel of the mask within the growth of a pixel of the box lies inside the
    padding.
    """
    pad = math.ceil(growth) + 1 if growth > 0 else 0
    height, width = mask.shape
    top, bottom = max(rows.start - pad, 0), min(rows.stop + pad, height)
    left, right = max(columns.start - pad, 0), min(columns.stop + pad, width)
    part = grown(mask[top:bottom, left:right], growth)

    return part[
        rows.start - top : rows.stop - top, columns.start - left : columns.stop - left
    ]


def _minor_spread(support: NDArray[np.bool_]) -> tuple[float | None, bool]:
    """Return the spread of the pixel centres along their minor principal axis,
    and whether the support is a line.

    The spread is the square root of the smaller eigenvalue of the covariance
    of the pixel centres, with weight 1 each. Whether it lies below
    :data:`LINE_SPREAD_PIXELS` is decided in integers, exactly, so that a
    strip two pixels wide, whose spread is exactly 0.5, is never taken for a
    line by a rounding: with ``n`` pixels, ``n**2`` times the covariance is a
    matrix of integers ``[[a, b], [b, c]]``, and the spread lies below 1/2
    when ``4 [[a, b], [b, c]] - n**2 I`` is not positive semi-definite.
    """
    rows, columns = np.nonzero(support)
    count = int(rows.size)

    if count == 0:
        return None, True

    x = columns.astype(np.int64)
    y = rows.astype(np.int64)
    sum_x, sum_y = int(x.sum()), int(y.sum())
    a = count * int((x * x).sum()) - sum_x * sum_x
    b = count * int((x * y).sum()) - sum_x * sum_y
    c = count * int((y * y).sum()) - sum_y * sum_y
    p = 4 * a - count * count
    t = 4 * c - count * count
    line = not (p >= 0 and t >= 0 and p * t >= (4 * b) * (4 * b))
    smallest = (a + c - math.sqrt(float(a - c) ** 2 + 4.0 * float(b) ** 2)) / 2.0

    return math.sqrt(max(smallest, 0.0)) / count, line


def _degenerate_support(
    *,
    support_pixels: int,
    n_pixels: int,
    spread: float | None,
    line: bool,
    target: NDArray[np.bool_],
    components: Mapping[str, NDArray[np.bool_]],
    mode: str,
    growth: float,
    contaminant_rule: str,
) -> str:
    """Return the message of a target support that holds no morphology.

    When the grown segments beside the target take more of the target
    segment than every other mask, the message names them, under the
    contaminant rule that chose them, and their remedies, since the trail,
    the bad column and the curated mask of the general remedy are then not
    the cause.
    """
    segment = int(np.count_nonzero(target))
    taken_by = {
        name: int(np.count_nonzero(array & target))
        for name, array in components.items()
    }

    if line:
        problem = (
            f"is a line: its {support_pixels} pixel centres spread by "
            f"{spread:.2f} pixels along their minor axis, less than "
            f"{LINE_SPREAD_PIXELS:g} (a strip one pixel wide spreads by 0, two "
            "pixels wide by 0.5), so it holds no two-dimensional morphology to fit"
        )
    else:
        problem = (
            f"holds {support_pixels} pixels, fewer than the {n_pixels} of the "
            "smallest source that the detection accepts "
            "(preparation.detection.n_pixels), so it holds no morphology to fit"
        )

    taken = ", ".join(
        f"{name.replace('_', ' ')} {count}" for name, count in taken_by.items()
    )
    others = max(
        (count for name, count in taken_by.items() if name != "segments"), default=0
    )
    neighbours = ""

    if taken_by.get("segments", 0) > others:
        if contaminant_rule == "all_segments":
            which = (
                "every segment beside the target (preparation.masking."
                "contaminant_rule 'all_segments')"
            )
            rule_remedy = ", or use contaminant_rule 'local_excess'"
        else:
            which = "the segments that the release keeps beside the target"
            rule_remedy = ""

        neighbours = (
            f" Here {which}, grown by {growth:g} pixels "
            "(preparation.masking.contaminant_growth_pixels), take more of it than "
            "any other mask: a neighbour, a star, or a source on the galaxy that "
            "the deblending split from the target's own detection lies within the "
            "growth of the target segment, and a segment split from that "
            "detection may also hold part of the light of the galaxy. When a "
            "warning says that the deblending split the target from a brighter "
            "source, moving the target position helps only if that source is the "
            "galaxy. Declare a curated mask (data.mask_path) that leaves the "
            "galaxy to the fit, with data.mask_mode 'exact' or 'replace' so that it "
            "alone decides which sources are masked, or lower the growth, which "
            "leaves more of the light of the neighbours in the fit (the "
            "field-separated estimate of the sky correlation needs "
            f"{FIELD_SEPARATED_GROWTH_PIXELS:g}){rule_remedy}."
        )

    return (
        "The target support, the pixels of the target segment inside the cutout "
        f"that the fitting mask leaves to the fit, {problem}. The target segment "
        f"holds {segment} pixels inside the cutout, of which the masks take: "
        f"{taken} (data.mask_mode {mode!r}).{neighbours} Check that "
        "data.target_position lies on the galaxy and not on a trail, a bad column "
        "or a spike, and that the curated mask (data.mask_path) does not cover the "
        "galaxy."
    )


def _exclusion_record(
    components: Mapping[str, NDArray[np.bool_]],
    pixels: NDArray[np.bool_],
    target: NDArray[np.bool_],
    light: NDArray[np.float64],
) -> dict[str, Any]:
    """Return the share of the cutout, of the target and of its light that
    each mask and the fitting mask take."""
    positive = np.maximum(light, 0.0)
    total = float(positive.sum())
    segment = int(np.count_nonzero(target))
    cutout_pixels = int(pixels.size)

    def shares(mask: NDArray[np.bool_]) -> dict[str, Any]:
        count = int(np.count_nonzero(mask))
        on_target = int(np.count_nonzero(mask & target))

        return {
            "pixels": count,
            "cutout_share": count / cutout_pixels,
            "target_pixels": on_target,
            "target_share": on_target / segment if segment else None,
            "light_share": float(positive[mask].sum()) / total if total > 0 else None,
        }

    return {
        "masks": {name: shares(mask) for name, mask in components.items()},
        "fitting_mask": shares(pixels),
        "cutout_pixels": cutout_pixels,
        "target_segment_pixels": segment,
        "light_total": total,
        "shares": (
            "cutout_share: the share of the pixels of the cutout; target_share: "
            "the share of the pixels of the target segment inside the cutout; "
            "light_share: the sum of the positive light level of the release over "
            "the pixels of the mask, divided by that sum over the cutout"
        ),
        "light_level": (
            "the light level of the last pass of the release on the smoothed image "
            "of the detection, read at every pixel whatever the masks"
        ),
        "overlap": (
            "the masks overlap, so their shares do not add up; the fitting mask "
            "counts each pixel once"
        ),
    }


__all__ = [
    "ALWAYS_EXCLUDED",
    "CONTAMINANT_RULES",
    "CURATED_STAGE",
    "CURATED_VERSION",
    "EVIDENCE_STATEMENT",
    "EXCLUDED_STAGE",
    "EXCLUDED_VERSION",
    "FITTING_MASK_COMPONENTS",
    "FITTING_MASK_STAGE",
    "FITTING_MASK_VERSION",
    "LINE_SPREAD_PIXELS",
    "MASK_MODES",
    "MOST_OF_THE_REGION",
    "NO_SATURATION_LIMIT",
    "QUANTIZATION_METHODS",
    "SATURATION_ALONE",
    "SATURATION_LESS_SKY",
    "SATURATION_PROTECTION",
    "CuratedMask",
    "ExcludedPixels",
    "FittingMask",
    "ZeroPixels",
    "curated_from_settings",
    "excluded_pixels",
    "fitting_mask",
    "quantization",
    "read_curated_mask",
    "rebuild_fitting_mask",
    "saturation_limit",
    "zero_pixels",
]
