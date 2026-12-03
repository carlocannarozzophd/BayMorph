"""Package adapter of the BayMorph browser application.

This is the only module of the application that imports BayMorph's science
API. Every other module of the application reaches the package through the
functions below, which take absolute paths and return plain data.

Configurations
--------------
A configuration is read from the ``configs/`` folder of a project and
resolved with the rule of :class:`baymorph.BayMorphRunner`, which anchors
``outputs.root``, ``data.image_path`` and ``data.mask_path`` to the project
when the YAML file sits in ``<project>/configs/``. The loaders of the package
receive that resolved mapping, never the path, so a configuration reads the
same products whatever the working directory of the server. A mapping for one
inference mode is built as the command line builds it, through
:meth:`baymorph.BayMorphRunner.set_inference_mode`.

Arrays on the wire
------------------
Every array the page draws is an :class:`ArrayPayload`. Its ``array`` is
C-contiguous and little-endian: ``'<f4'`` for images and ``'|u1'`` for masks,
where 1 marks a pixel excluded from the likelihood. Row 0 comes first, NumPy
``[y, x]`` order. Its ``origin`` is the Python tuple ``(x, y)``: the zero-based
whole-image pixel of ``array[0, 0]``, in scientific order, x along columns.
Its ``frame`` is ``"whole_image"``, ``"working_region"`` or ``"cutout"``, and
its ``block`` is 1, or the side of the blocks averaged into a display-only
preview.

Dictionaries
------------
Every dictionary returned here is JSON-safe: NaN and infinities become None,
NumPy scalars become Python scalars and paths become strings, so that
``json.dumps(..., allow_nan=False)`` accepts it. Pairs are never bare: an
origin is ``{"x": int, "y": int}`` and a shape is
``{"rows": int, "columns": int}``. The pixels of :func:`open_image` are the
only member that is not JSON: an :class:`ArrayPayload`.

Summaries, gain drafts and figures
----------------------------------
:func:`config_summary` describes a resolved configuration for the page
(models, priors as declared, settings, effective gain, labels), without
writing it. :func:`set_effective_gain` returns the text of a configuration
with a new ``fit.likelihood.effective_gain`` and writes nothing: the page
saves the draft through :func:`save_config_text`. :func:`corner_png` draws
the package's corner figure to PNG in memory, at the two resolutions of
:data:`CORNER_PNG_DPI`, and keeps the last :data:`CORNER_CACHE_SIZE` images
in memory.

Errors
------
- :class:`PackageError`: a package call refused the request; its message is
  ``"<ExceptionType>: <message>"`` of the package's exception, verbatim.
- :class:`ProductsUnavailable`: products were asked for a model whose fit has
  not finished in the requested mode.
- :class:`FileChangedOnDisk`: a save was refused because the file changed on
  disk since it was loaded.
- ``ValueError``, ``PermissionError`` and ``FileNotFoundError``: the
  arguments were refused before any package call.

Thread safety
-------------
The functions may be called from several threads at once. One reentrant
module lock serializes every package call and every Matplotlib call.
"""

from __future__ import annotations

import copy
import hashlib
import io
import itertools
import json
import math
import os
import re
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yaml
from astropy.stats import mad_std, sigma_clip

from baymorph.core.effective_gain import EFFECTIVE_GAIN_SOURCES
from baymorph.core.image import ImageData
from baymorph.fitting.fast import (
    FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC,
    FLAG_HESSIAN,
    FLAG_HESSIAN_SUPPORT,
    FLAG_INTERVALS_IMPRECISE,
    FLAG_OPTIMIZER,
    FLAG_OUTSIDE_EXTENSION_DOMAIN,
    FLAG_PARETO,
    FLAG_SEVERAL_MODES,
    UNRELIABLE_FLAGS,
)
from baymorph.models import get_model
from baymorph.models.labels import latex_parameter_label
from baymorph.observation.background import background_parameter_names
from baymorph.pipeline.config import validate_fit_priors
from baymorph.pipeline.image_preparation import load_image_preparation_products
from baymorph.pipeline.outputs import object_output_dir, pipeline_paths
from baymorph.pipeline.prior_config import prior_config_for_parameter
from baymorph.pipeline.real_fit import fit_status, load_real_fit_products
from baymorph.results.inference import InferenceResult
from baymorph.runner import BayMorphRunner

matplotlib.use("Agg")

__all__ = [
    "CORNER_CACHE_SIZE",
    "CORNER_PNG_DPI",
    "GAIN_SOURCES",
    "ArrayPayload",
    "FileChangedOnDisk",
    "PackageError",
    "ProductsUnavailable",
    "config_summary",
    "corner_png",
    "corner_svg",
    "load_config_text",
    "open_image",
    "product_file",
    "resolve_config_file",
    "result_array",
    "results",
    "run_outcome",
    "save_config_text",
    "set_effective_gain",
    "suggest_namespace",
    "validate_text",
]

GAIN_SOURCES: tuple[str, ...] = tuple(EFFECTIVE_GAIN_SOURCES)
"""Sources of the effective gain that a configuration may declare."""

FACT_NAMES: tuple[str, ...] = (
    "telescope",
    "instrument",
    "filter",
    "image_unit",
    "exposure_time",
    "gain",
)
"""Header quantities summarized as the facts of an opened image."""

RESULT_ARRAYS: tuple[str, ...] = (
    "data",
    "model",
    "residual",
    "norm_residual",
    "fitting_mask",
)
"""Arrays of the finished products that :func:`result_array` returns."""

PRODUCT_FILE_KEYS: tuple[str, ...] = (
    "config_resolved",
    "fit_summary",
    "fit_summary_text",
    "posterior",
    "corner",
    "residual",
    "radial_profile",
)
"""Keys of the per-model output paths whose files :func:`product_file` serves."""

FINISHED_STATUSES: tuple[str, ...] = ("complete", "unreliable")
"""Marker statuses of a model fit whose products may be shown."""

# The package's corner figure is 30 x 30 in. On the 8-parameter posterior of
# a real fit (2000 weighted samples), measured with Matplotlib's mathtext:
# 11 dpi gives 330 x 330 px and 67 385 bytes (twice the 164 px thumbnail),
# 52 dpi gives 1560 x 1560 px and 463 087 bytes (twice a 768 px view); these
# are the smallest whole dpi that reach those sides.
CORNER_PNG_DPI: dict[str, int] = {"small": 11, "large": 52}
"""Resolution of :func:`corner_png` for each size, in dots per inch."""

CORNER_CACHE_SIZE = 8
"""Corner images kept in memory by :func:`corner_png`, least recent dropped."""

# A 4096 x 4096 frame took 3.6 s and 290 MiB more to open with every pixel in
# the clip. A sample of 2**20 pixels sets the same display stretch: on such a
# synthetic frame (Gaussian sky and one source) it took 0.16 s instead of
# 3.0 s and moved the median by 0.001 sigma and the scale by 0.2 %. The sample
# is random, so that a column pattern of the detector cannot alias into it,
# and seeded, so that an image always gets one stretch.
DISPLAY_SAMPLE_PIXELS = 2**20
"""Most finite pixels the display statistics read: a larger image gives a
sample of that many, drawn with replacement by a generator seeded with
:data:`DISPLAY_SAMPLE_SEED`."""

DISPLAY_SAMPLE_SEED = 0
"""Seed of the generator that draws the display sample of a large image."""

_FAST_FLAGS = (
    FLAG_PARETO,
    FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC,
    FLAG_SEVERAL_MODES,
    FLAG_HESSIAN,
    FLAG_OPTIMIZER,
    FLAG_HESSIAN_SUPPORT,
    FLAG_INTERVALS_IMPRECISE,
    FLAG_OUTSIDE_EXTENSION_DOMAIN,
)
_PRIOR_KEYS = ("type", "lower", "upper", "relative_to")
_GAIN_VALUE_KEYS = {"declared": "gain", "sky_level": "sky_level"}

_PACKAGE_ERRORS = (OSError, RuntimeError, TypeError, ValueError)
_LOCK = threading.RLock()
_CORNER_CACHE: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
_VERSION_SUFFIX = re.compile(r"(?P<base>.+)_v(?P<number>[0-9]+)")
_COMMENT = re.compile(r"(?:^|\s)#", re.MULTILINE)
_HASH_BLOCK = 1 << 20

_NO_EVIDENCE_NOTE = (
    "The fast mode computes no Bayesian evidence, so it gives no Bayes factor."
)
_NO_COMPARISON_NOTE = "There is no model-comparison file."
_STALE_COMPARISON_NOTE = (
    "The comparison file does not match the current evidence fits."
)


def _process_umask() -> int:
    """Return the umask of the process, read once at import."""
    mask = os.umask(0)
    os.umask(mask)
    return mask


_NEW_FILE_MODE = 0o666 & ~_process_umask()


class PackageError(Exception):
    """A package call refused the request.

    Its message is ``"<ExceptionType>: <message>"`` of the package's
    exception, verbatim, and the package's exception is its cause.
    """


class ProductsUnavailable(LookupError):
    """Products were asked for a model whose fit has not finished.

    Results, arrays, figures and product files are served only when the
    completion marker of the model reads complete or unreliable in the
    requested mode. The message names the outcome status and its reason.
    """


class FileChangedOnDisk(Exception):
    """A save was refused because the file on disk is not the one loaded."""


@dataclass(frozen=True)
class ArrayPayload:
    """An array the page draws, with its frame and origin.

    Parameters
    ----------
    array : numpy.ndarray
        Two-dimensional, C-contiguous, little-endian ``'<f4'`` for images
        or ``'|u1'`` for masks (1 = excluded), row 0 first.
    frame : {"whole_image", "working_region", "cutout"}
        Frame of the array.
    origin : tuple of int
        Zero-based whole-image pixel ``(x, y)`` of ``array[0, 0]``.
    block : int
        1, or the side of the blocks averaged into a display-only preview.
    """

    array: np.ndarray
    frame: str
    origin: tuple[int, int]
    block: int


@contextmanager
def _package_call() -> Iterator[None]:
    """Serialize package calls and report their refusals as PackageError."""
    with _LOCK:
        try:
            yield
        except _PACKAGE_ERRORS as error:
            raise PackageError(f"{type(error).__name__}: {error}") from error


def _json_safe(value: Any) -> Any:
    """Return ``value`` with NaN, NumPy scalars and paths made JSON-safe."""
    if value is None or isinstance(value, (bool, str)):
        return value

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, (int, np.integer)):
        return int(value)

    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())

    raise TypeError(
        f"A value of type {type(value).__name__} cannot be sent as JSON."
    )


def _absolute_path(path: Path, what: str) -> Path:
    """Return ``path`` as a Path after checking that it is absolute."""
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"The {what} path must be a path, not {path!r}.")

    path = Path(path)

    if not path.is_absolute():
        raise ValueError(f"The {what} path must be absolute: {path}.")

    return path


def _existing_file(path: Path, what: str) -> Path:
    """Return ``path`` after checking that it is an absolute existing file."""
    path = _absolute_path(path, what)

    if not path.is_file():
        raise FileNotFoundError(f"The {what} file does not exist: {path}.")

    return path


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 of the bytes of a file."""
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(_HASH_BLOCK), b""):
            digest.update(block)

    return digest.hexdigest()


def _config_runner(path: Path) -> BayMorphRunner:
    """Return the runner of a single-observation project configuration."""
    path = _existing_file(path, "configuration")
    resolved = path.resolve()

    if resolved.parent.name != "configs":
        raise ValueError(
            f"The configuration {path} is not in the configs/ folder of a "
            "project: the application reads configurations from "
            "<project>/configs/, where BayMorph anchors their relative paths "
            "to the project."
        )

    with _package_call():
        runner = BayMorphRunner(resolved, verbose=False)

    if runner.is_multi_observation:
        raise ValueError(
            f"The configuration {path} describes several observations: the "
            "application runs single-observation fits, and joint fits run "
            "from the terminal."
        )

    return runner


def _mode_config(config: Path, mode: str, model: str) -> dict[str, Any]:
    """Return the resolved mapping of ``config`` for one mode and model."""
    runner = _config_runner(config)

    with _package_call():
        runner.set_inference_mode(mode)
        mapping = copy.deepcopy(runner.config)

    models = [str(name) for name in mapping["fit"]["models"]]

    if not isinstance(model, str) or model not in models:
        raise ValueError(
            f"Unknown model {model!r}: the configuration fits "
            f"{', '.join(models)}."
        )

    return mapping


def _model_paths(mapping: dict[str, Any], model: str) -> dict[str, Path]:
    """Return the output paths of one model in the mapping's mode."""
    with _package_call():
        paths = pipeline_paths(mapping)["fits"][model]

    return {key: Path(value) for key, value in paths.items()}


def _marker_outcome(
    mapping: dict[str, Any], model: str, marker_path: Path
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Read the completion marker of one model: its outcome and content."""
    mode = str(mapping["fit"]["mode"])
    outcome: dict[str, Any] = {
        "model": model,
        "mode": mode,
        "status": "mismatch",
        "reason": None,
        "marker": str(marker_path),
        "marker_mode": None,
        "marker_status": None,
        "config_sha256": None,
    }

    if not marker_path.exists():
        outcome["status"] = "missing"
        outcome["reason"] = (
            f"No completion marker: the {mode} fit of model {model!r} has not "
            "finished."
        )
        return outcome, None

    try:
        marker = json.loads(marker_path.read_bytes().decode("utf-8"))
    except (OSError, ValueError) as error:
        outcome["reason"] = (
            "The completion marker cannot be read: "
            f"{type(error).__name__}: {error}"
        )
        return outcome, None

    if not isinstance(marker, dict):
        outcome["reason"] = "The completion marker is not a JSON object."
        return outcome, None

    outcome["marker_mode"] = _json_safe(marker.get("mode"))
    outcome["marker_status"] = _json_safe(marker.get("status"))
    outcome["config_sha256"] = _json_safe(marker.get("config_sha256"))

    if marker.get("model") != model:
        outcome["reason"] = (
            f"The completion marker names the model {marker.get('model')!r}, "
            f"not {model!r}."
        )
    elif "mode" not in marker:
        outcome["reason"] = "The completion marker records no mode."
    elif marker["mode"] != mode:
        outcome["reason"] = (
            f"The completion marker records the {marker['mode']!r} mode, not "
            f"{mode!r}."
        )
    elif marker.get("status") not in FINISHED_STATUSES:
        outcome["reason"] = (
            f"The completion marker records the status {marker.get('status')!r}."
        )
    else:
        outcome["status"] = marker["status"]

    return outcome, marker


def _finished_outcome(mapping: dict[str, Any], model: str) -> dict[str, Any]:
    """Return the outcome of a finished model, or raise ProductsUnavailable."""
    paths = _model_paths(mapping, model)
    outcome, _ = _marker_outcome(mapping, model, paths["complete"])

    if outcome["status"] not in FINISHED_STATUSES:
        raise ProductsUnavailable(
            f"No finished products of model {model!r} in the "
            f"{outcome['mode']} mode: the outcome is {outcome['status']}. "
            f"{outcome['reason']}"
        )

    return outcome


def _cutout_footprint(prepared: Any) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return the origin ``(x, y)`` and shape of the prepared cutout."""
    shape = tuple(int(side) for side in np.shape(prepared.prepared_data))

    if len(shape) != 2:
        raise RuntimeError("The prepared data are not a two-dimensional image.")

    bounds = prepared.cutout_bounds

    if bounds is None:
        return (0, 0), (shape[0], shape[1])

    values = {name: bounds[name] for name in ("xmin", "xmax", "ymin", "ymax")}

    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise RuntimeError(f"The cutout bound {name!r} is not an integer.")

    bounded = (
        int(values["ymax"]) - int(values["ymin"]),
        int(values["xmax"]) - int(values["xmin"]),
    )

    if bounded != shape:
        raise RuntimeError(
            f"The cutout bounds describe a {bounded[0]} x {bounded[1]} cutout, "
            f"but the prepared data are {shape[0]} x {shape[1]} pixels."
        )

    return (int(values["xmin"]), int(values["ymin"])), (shape[0], shape[1])


def _load_products(mapping: dict[str, Any], model: str) -> tuple[Any, Any]:
    """Load the fit and preparation products of one finished model."""
    with _package_call():
        products = load_real_fit_products(mapping, model, allow_unreliable=True)
        prepared = load_image_preparation_products(mapping)

    return products, prepared


def _block_mean(data: np.ndarray, block: int) -> np.ndarray:
    """Average ``block`` x ``block`` blocks, ignoring NaN, without warnings."""
    rows, columns = data.shape
    padded_rows = -(-rows // block) * block
    padded_columns = -(-columns // block) * block
    padded = np.full((padded_rows, padded_columns), np.nan, dtype=float)
    padded[:rows, :columns] = data
    blocks = padded.reshape(
        padded_rows // block, block, padded_columns // block, block
    )
    finite = np.isfinite(blocks)
    sums = np.where(finite, blocks, 0.0).sum(axis=(1, 3))
    counts = finite.sum(axis=(1, 3))
    means = np.full(sums.shape, np.nan, dtype=float)
    np.divide(sums, counts, out=means, where=counts > 0)
    return means


def _image_array(array: Any) -> np.ndarray:
    """Return an image as a C-contiguous little-endian float32 array."""
    return np.ascontiguousarray(np.asarray(array, dtype=np.dtype("<f4")))


def _display_statistics(finite: np.ndarray) -> dict[str, float | None]:
    """Return the display statistics of the finite pixels of an image.

    The median and the scale are those of the pixels kept by a 3-sigma clip
    around the median, with the MAD standard deviation (1.4826 x MAD) as the
    scale, for at most 5 iterations; black is the median - 2 scale and white
    the 99.97th percentile of every finite pixel. Above
    :data:`DISPLAY_SAMPLE_PIXELS` finite pixels, the four values are those of
    a sample of that many, drawn with replacement by a generator seeded with
    :data:`DISPLAY_SAMPLE_SEED`. They set the stretch of the page only: no
    fit, prior or product uses them.

    The four values are None together when no pixel is finite, when the scale
    is not finite and positive, or when white is not above black (or either
    is not finite).
    """
    undefined: dict[str, float | None] = dict.fromkeys(
        ("median", "scale", "black", "white")
    )

    # An empty median warns: return before any statistic.
    if finite.size == 0:
        return undefined

    if finite.size > DISPLAY_SAMPLE_PIXELS:
        generator = np.random.default_rng(DISPLAY_SAMPLE_SEED)
        finite = finite[generator.integers(0, finite.size, DISPLAY_SAMPLE_PIXELS)]

    kept = sigma_clip(
        finite,
        sigma=3.0,
        maxiters=5,
        cenfunc="median",
        stdfunc="mad_std",
        masked=False,
    )

    # The clip keeps at least half of the values unless its centre overflowed,
    # which also makes the scale infinite.
    if kept.size == 0:
        return undefined

    median = float(np.median(kept))
    scale = float(mad_std(kept))

    if not (math.isfinite(scale) and scale > 0.0):
        return undefined

    white = float(np.percentile(finite, 99.97))
    black = median - 2.0 * scale

    if not (math.isfinite(black) and math.isfinite(white) and white > black):
        return undefined

    return {"median": median, "scale": scale, "black": black, "white": white}


def resolve_config_file(path: Path) -> dict[str, Any]:
    """Resolve a project configuration with the runner's rule.

    Parameters
    ----------
    path : pathlib.Path
        Absolute path of an existing single-observation YAML file in the
        ``configs/`` folder of a project.

    Returns
    -------
    dict
        A deep copy of ``BayMorphRunner(path, verbose=False).config``, with
        ``outputs.root``, ``data.image_path`` and ``data.mask_path`` anchored
        to the project.

    Raises
    ------
    ValueError
        If the path is not absolute, if its folder is not named ``configs``,
        or if the configuration describes several observations.
    FileNotFoundError
        If the file does not exist.
    PackageError
        If the package refuses the configuration.
    """
    runner = _config_runner(path)
    return copy.deepcopy(runner.config)


def open_image(
    path: Path, hdu: int | str | None, *, max_side: int = 2048
) -> dict[str, Any]:
    """Read a FITS image offline for display.

    Parameters
    ----------
    path : pathlib.Path
        Absolute path of the FITS file.
    hdu : int, str or None
        Index or ``EXTNAME`` of the HDU that holds the image; None applies
        the package's default choice.
    max_side : int, default=2048
        Largest side sent at full resolution. A larger image is sent as a
        block-mean preview for display only.

    Returns
    -------
    dict
        ``path``, ``sha256`` (of the file's bytes), ``hdu_index``,
        ``hdu_name``, ``shape`` (``{"rows", "columns"}`` of the whole image),
        ``display_percentiles`` (``{"p0.5", "p99.5"}`` of the finite
        full-resolution pixels, None when no pixel is finite), ``display``
        (``{"median", "scale", "black", "white"}``: the sigma-clipped median
        and MAD scale, 1.4826 x MAD, of the finite full-resolution pixels,
        with 3-sigma clipping and at most 5 iterations; ``black`` at the
        median - 2 scale and ``white`` at the 99.97th percentile of those
        pixels, read from a seeded random sample of them above
        :data:`DISPLAY_SAMPLE_PIXELS`; display only, never used by a fit and
        never written into a product; all four None when no pixel is finite,
        when the scale is not finite and positive, or when white is not above
        black), ``facts``
        (usable header values of :data:`FACT_NAMES`, else None), ``header``
        (the structured header reading) and ``pixels``, an
        :class:`ArrayPayload` on the frame ``"whole_image"`` with origin
        ``(0, 0)``. When a side exceeds ``max_side`` the pixels are the means
        of blocks of side ``ceil(max(rows, columns) / max_side)``; an edge
        block is the mean of the pixels it holds, NaN pixels are ignored and
        a block without a finite pixel is NaN.

    Raises
    ------
    ValueError
        If the path is not absolute, or ``hdu`` or ``max_side`` is invalid.
    FileNotFoundError
        If the file does not exist.
    PackageError
        If the package refuses the file or the HDU.
    """
    path = _existing_file(path, "FITS")

    if hdu is not None and (isinstance(hdu, bool) or not isinstance(hdu, (int, str))):
        raise ValueError(f"The HDU must be an index, a name or None, not {hdu!r}.")

    if isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < 1:
        raise ValueError(f"max_side must be a positive integer, not {max_side!r}.")

    sha256 = _sha256_file(path)

    with _package_call():
        image = ImageData.from_fits(path, hdu)
        reading = image.header_reading

    if reading is None:
        raise RuntimeError(f"The package returned no header reading for {path}.")

    data = np.asarray(image.data, dtype=float)

    if data.ndim != 2:
        raise RuntimeError(f"The image of {path} is not two-dimensional.")

    rows, columns = (int(side) for side in data.shape)
    finite = data[np.isfinite(data)]

    if finite.size:
        low, high = np.percentile(finite, [0.5, 99.5])
        percentiles = {"p0.5": float(low), "p99.5": float(high)}
    else:
        percentiles = {"p0.5": None, "p99.5": None}

    display = _display_statistics(finite)
    del finite

    block = 1

    if max(rows, columns) > max_side:
        block = math.ceil(max(rows, columns) / max_side)
        pixels = _image_array(_block_mean(data, block))
    else:
        pixels = _image_array(data)

    with _package_call():
        facts = {name: reading.value(name) for name in FACT_NAMES}
        header = reading.as_dict()

    record = {
        "path": str(path),
        "sha256": sha256,
        "hdu_index": int(image.hdu_index),
        "hdu_name": image.hdu_name,
        "shape": {"rows": rows, "columns": columns},
        "display_percentiles": percentiles,
        "display": display,
        "facts": facts,
        "header": header,
    }
    safe = _json_safe(record)
    safe["pixels"] = ArrayPayload(
        array=pixels, frame="whole_image", origin=(0, 0), block=block
    )
    return safe


def validate_text(text: str) -> dict[str, Any]:
    """Validate configuration text structurally, without touching a file.

    The text is parsed with ``yaml.safe_load``, resolved by
    ``BayMorphRunner(mapping, verbose=False)`` and its priors checked by
    ``validate_fit_priors``. Paths are not anchored to a project and no file
    is read: a fit can still be refused later, for example by a missing
    image or an absent effective gain.

    Parameters
    ----------
    text : str
        YAML text of a single-observation configuration.

    Returns
    -------
    dict
        ``{"valid", "message", "models", "kind": "structural"}``. An invalid
        text has ``"models": []`` and the message
        ``"<ExceptionType>: <message>"`` of the YAML parser or of the
        package, verbatim, or the application's own message for an empty
        text, a text that is not a mapping, or a joint configuration.

    Raises
    ------
    ValueError
        If ``text`` is not a string.

    Notes
    -----
    Only ``yaml.YAMLError`` and the four types the command line reports
    (``OSError``, ``RuntimeError``, ``TypeError``, ``ValueError``) make the
    text invalid. Any other exception propagates: a defect must not look
    like an invalid configuration.
    """
    if not isinstance(text, str):
        raise ValueError("The configuration text must be a string.")

    def invalid(message: str) -> dict[str, Any]:
        return {"valid": False, "message": message, "models": [], "kind": "structural"}

    try:
        mapping = yaml.safe_load(text)
    except yaml.YAMLError as error:
        return invalid(f"{type(error).__name__}: {error}")

    if mapping is None:
        return invalid("The configuration is empty.")

    if not isinstance(mapping, dict):
        return invalid("The configuration must be a YAML mapping.")

    try:
        with _LOCK:
            runner = BayMorphRunner(mapping, verbose=False)

            if runner.is_multi_observation:
                return invalid(
                    "The configuration describes several observations: the "
                    "application runs single-observation fits, and joint fits "
                    "run from the terminal."
                )

            config = runner.config
            validate_fit_priors(config)
            models = [str(name) for name in config["fit"]["models"]]
    except _PACKAGE_ERRORS as error:
        return invalid(f"{type(error).__name__}: {error}")

    return {
        "valid": True,
        "message": "The configuration is structurally valid.",
        "models": models,
        "kind": "structural",
    }


def load_config_text(path: Path) -> dict[str, Any]:
    """Read a configuration file with its hash and its validation.

    Parameters
    ----------
    path : pathlib.Path
        Absolute path of the YAML file.

    Returns
    -------
    dict
        ``path``; ``text``, the file's bytes decoded as strict UTF-8;
        ``sha256`` of those same bytes; ``has_comments``, True when any ``#``
        starts a line or follows whitespace (conservative: a ``#`` inside a
        quoted value also counts); and ``validation``, the result of
        :func:`validate_text`.

    Raises
    ------
    ValueError
        If the path is not absolute or the file is not UTF-8 text.
    FileNotFoundError
        If the file does not exist.
    """
    path = _existing_file(path, "configuration")
    raw = path.read_bytes()

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(
            f"The configuration {path} is not UTF-8 text: {error}."
        ) from error

    return {
        "path": str(path),
        "text": text,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "has_comments": _COMMENT.search(text) is not None,
        "validation": validate_text(text),
    }


def save_config_text(
    path: Path, text: str, *, base_sha256: str | None
) -> dict[str, Any]:
    """Validate configuration text and write it atomically.

    Parameters
    ----------
    path : pathlib.Path
        Absolute path of the YAML file, in an existing folder.
    text : str
        The text to write, encoded as UTF-8 verbatim, without newline
        translation.
    base_sha256 : str or None
        SHA-256 of the file's bytes when the edit started, as given by
        :func:`load_config_text`; None for a new file.

    Returns
    -------
    dict
        :func:`load_config_text` of the written file.

    Raises
    ------
    ValueError
        If an argument is invalid or the text cannot be encoded as UTF-8.
    FileNotFoundError
        If the folder of the file does not exist.
    PackageError
        If the text is not a valid configuration; nothing is written.
    FileChangedOnDisk
        If the file on disk is not the one the edit started from: it exists
        and its SHA-256 differs from ``base_sha256`` (also when
        ``base_sha256`` is None), or it was removed after it was loaded.
        Nothing is written.

    Notes
    -----
    The text goes to a temporary file in the same folder, which takes the
    permissions of the file it replaces (or ``0o666`` masked by the process
    umask for a new file) and then replaces it with ``os.replace``, under the
    module lock.
    """
    path = _absolute_path(path, "configuration")

    if not isinstance(text, str):
        raise ValueError("The configuration text must be a string.")

    if base_sha256 is not None and not isinstance(base_sha256, str):
        raise ValueError("base_sha256 must be a string or None.")

    if not path.parent.is_dir():
        raise FileNotFoundError(f"The folder {path.parent} does not exist.")

    if path.exists() and not path.is_file():
        raise ValueError(f"{path} exists and is not a file.")

    try:
        payload = text.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError(
            f"The configuration text cannot be encoded as UTF-8: {error}."
        ) from error

    validation = validate_text(text)

    if not validation["valid"]:
        raise PackageError(validation["message"])

    # A link is written through, so the file it names gets the new text.
    target = path.resolve()

    with _LOCK:
        if target.exists():
            current = _sha256_file(target)

            if base_sha256 is None or current != base_sha256:
                raise FileChangedOnDisk(
                    f"The file {path} changed on disk since it was loaded: "
                    "reload it before saving, or save under another name."
                )

            mode = os.stat(target).st_mode & 0o7777
        else:
            if base_sha256 is not None:
                raise FileChangedOnDisk(
                    f"The file {path} was removed from disk since it was "
                    "loaded: save it under a name of your choice to create it."
                )

            mode = _NEW_FILE_MODE

        descriptor, temporary_name = tempfile.mkstemp(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
        )
        temporary = Path(temporary_name)

        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())

            os.chmod(temporary, mode)
            os.replace(temporary, target)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

        return load_config_text(path)


def _lookup(mapping: Mapping[str, Any], dotted: str) -> Any:
    """Return the entry at a dotted key, or None when a key is absent."""
    value: Any = mapping
    walked: list[str] = []

    for key in dotted.split("."):
        if value is None:
            return None

        if not isinstance(value, Mapping):
            raise ValueError(
                f"The configuration entry {'.'.join(walked)} is not a mapping."
            )

        value = value.get(key)
        walked.append(key)

    return value


def _prior_record(prior: Any, name: str) -> dict[str, Any]:
    """Return a declared prior with ``type``, bounds and reference first."""
    if not isinstance(prior, Mapping):
        raise ValueError(f"The prior of {name!r} is not a mapping.")

    record = {key: prior.get(key) for key in _PRIOR_KEYS}

    for key, value in prior.items():
        if key not in _PRIOR_KEYS:
            record[str(key)] = value

    return record


def config_summary(path: Path) -> dict[str, Any]:
    """Describe a project configuration as the runner resolves it.

    Nothing is written: the summary is read from a deep copy of
    ``BayMorphRunner(path, verbose=False).config``.

    Parameters
    ----------
    path : pathlib.Path
        Absolute path of an existing single-observation YAML file in the
        ``configs/`` folder of a project.

    Returns
    -------
    dict
        In this order: ``object_name``; ``image_path`` (``data.image_path``
        anchored to the project, or None); ``hdu`` (``data.hdu``);
        ``target_position`` (``data.target_position`` as resolved);
        ``cutout_mode`` (``data.cutout.mode``); ``psf_type``
        (``psf.type``); ``models`` (``fit.models``); ``mode``
        (``fit.mode``); ``priors``, ``{model: {parameter: prior}}`` in the
        parameter order of the model; ``background``, ``{"model",
        "priors"}`` with the priors of the sampled background parameters in
        their order; ``fast`` (``fit.fast``); ``sampler`` (``fit.sampler``,
        with its ``name``); ``comparison_enabled``
        (``fit.comparison.enabled``); ``effective_gain``
        (``fit.likelihood.effective_gain``, or None); ``outputs_root``
        (``outputs.root``, anchored); and ``labels``,
        ``{model: {parameter: LaTeX label}}`` for the parameters of each
        model followed by the background parameters.

        A prior is ``{"type", "lower", "upper", "relative_to", ...}``: its
        four common keys first, None when absent, then every other declared
        key. Bounds are as declared (a number, or a string such as
        ``"-pi/2"``), and ``relative_to`` names its reference without adding
        it: ``x0`` keeps the bounds relative to ``target_x``. Absent entries
        are None.

    Raises
    ------
    ValueError
        If the path is refused (see :func:`resolve_config_file`), a section
        that holds a summarized entry is not a mapping, a prior is not a
        mapping, a background parameter has no prior, or
        ``fit.comparison.enabled`` is not a boolean.
    FileNotFoundError
        If the file does not exist.
    PackageError
        If the package refuses the configuration, a model or a prior.
    """
    runner = _config_runner(path)
    mapping = copy.deepcopy(runner.config)
    models = [str(name) for name in mapping["fit"]["models"]]
    declared_by_model = {}

    for model in models:
        declared = _lookup(mapping, f"fit.priors.{model}")

        if declared is not None and not isinstance(declared, Mapping):
            raise ValueError(f"fit.priors.{model} is not a mapping.")

        declared_by_model[model] = {} if declared is None else declared

    # The package's own reading of the background (real_fit): constant
    # unless declared, and its priors under fit.background.priors.
    background_model = str(_lookup(mapping, "fit.background.model") or "constant")
    declared_background = _lookup(mapping, "fit.background.priors")

    if declared_background is None:
        declared_background = {}

    if not isinstance(declared_background, Mapping):
        raise ValueError("fit.background.priors is not a mapping.")

    with _package_call():
        background_names = [
            str(name) for name in background_parameter_names(background_model)
        ]
        model_names = {
            model: [str(name) for name in get_model(model).parameter_names]
            for model in models
        }
        model_priors = {
            model: {
                name: prior_config_for_parameter(name, declared_by_model[model])
                for name in model_names[model]
            }
            for model in models
        }
        labels = {
            model: {
                name: latex_parameter_label(name)
                for name in (*model_names[model], *background_names)
            }
            for model in models
        }

    priors = {
        model: {name: _prior_record(prior, name) for name, prior in declared.items()}
        for model, declared in model_priors.items()
    }
    background_priors = {}

    for name in background_names:
        if name not in declared_background:
            raise ValueError(f"fit.background.priors declares no prior for {name!r}.")

        background_priors[name] = _prior_record(declared_background[name], name)

    comparison_enabled = _lookup(mapping, "fit.comparison.enabled")

    if comparison_enabled is None:
        comparison_enabled = False

    if not isinstance(comparison_enabled, bool):
        raise ValueError(
            "fit.comparison.enabled must be true or false, not "
            f"{comparison_enabled!r}."
        )

    image_path = _lookup(mapping, "data.image_path")

    return _json_safe(
        {
            "object_name": _lookup(mapping, "object.name"),
            "image_path": None if image_path is None else str(image_path),
            "hdu": _lookup(mapping, "data.hdu"),
            "target_position": _lookup(mapping, "data.target_position"),
            "cutout_mode": _lookup(mapping, "data.cutout.mode"),
            "psf_type": _lookup(mapping, "psf.type"),
            "models": models,
            "mode": mapping["fit"]["mode"],
            "priors": priors,
            "background": {"model": background_model, "priors": background_priors},
            "fast": _lookup(mapping, "fit.fast"),
            "sampler": _lookup(mapping, "fit.sampler"),
            "comparison_enabled": comparison_enabled,
            "effective_gain": _lookup(mapping, "fit.likelihood.effective_gain"),
            "outputs_root": str(mapping["outputs"]["root"]),
            "labels": labels,
        }
    )


def set_effective_gain(
    path: Path, *, source: str, value: Any, base_sha256: str
) -> dict[str, Any]:
    """Return a configuration's text with a new effective gain, unsaved.

    The file is read and parsed with ``yaml.safe_load``, as written: no
    default is added and relative paths stay relative. Its
    ``fit.likelihood.effective_gain`` becomes exactly ``{"source": source}``
    plus ``gain`` for ``"declared"`` or ``sky_level`` for ``"sky_level"``;
    ``fit`` and ``fit.likelihood`` are created when absent and every other
    key keeps its place. The mapping is dumped with
    ``yaml.safe_dump(sort_keys=False, allow_unicode=True)``, so the comments
    of the file are not kept. Nothing is written: the page saves the text
    through :func:`save_config_text`.

    Parameters
    ----------
    path : pathlib.Path
        Absolute path of the YAML file.
    source : str
        One of :data:`GAIN_SOURCES`.
    value : int, float or None
        The gain for ``"declared"``, the sky level for ``"sky_level"``, both
        positive and finite; None for ``"measured_sky"`` and ``"absent"``.
        The gain is never fitted and has no default.
    base_sha256 : str
        SHA-256 of the file's bytes when the page loaded it.

    Returns
    -------
    dict
        ``{"text", "comments_dropped"}``: the whole new YAML text, and
        whether the file holds comments by the rule of
        :func:`load_config_text`, which the text drops.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    FileChangedOnDisk
        If the SHA-256 of the file's bytes is not ``base_sha256``.
    ValueError
        If the path is not absolute, ``base_sha256`` is not a non-empty
        string, the file is not UTF-8 text or not a YAML mapping, the source
        is unknown, the value is missing, extra, not a number, not finite or
        not positive, or ``fit`` or ``fit.likelihood`` is not a mapping.
    PackageError
        If the file is not valid YAML, or the new text is not a valid
        configuration; the message is ``"<ExceptionType>: <message>"`` of the
        YAML parser or the package's, verbatim.
    """
    if not isinstance(base_sha256, str) or not base_sha256:
        raise ValueError("base_sha256 must be a non-empty string.")

    path = _existing_file(path, "configuration")
    raw = path.read_bytes()

    if hashlib.sha256(raw).hexdigest() != base_sha256:
        raise FileChangedOnDisk(
            f"The file {path} changed on disk since it was loaded: reload it "
            "before changing its effective gain."
        )

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(
            f"The configuration {path} is not UTF-8 text: {error}."
        ) from error

    try:
        mapping = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise PackageError(f"{type(error).__name__}: {error}") from error

    if not isinstance(mapping, dict):
        raise ValueError("The configuration must be a YAML mapping.")

    if not isinstance(source, str) or source not in GAIN_SOURCES:
        raise ValueError(
            f"Unknown effective-gain source {source!r}: choose one of "
            f"{', '.join(GAIN_SOURCES)}."
        )

    key = _GAIN_VALUE_KEYS.get(source)

    if key is None:
        if value is not None:
            raise ValueError(
                f"The effective-gain source {source!r} takes no value, not "
                f"{value!r}."
            )
    else:
        message = f"effective_gain.{key} must be a positive finite number."

        if value is None:
            raise ValueError(
                f"The effective-gain source {source!r} needs a value: {message}"
            )

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(message)

        try:
            number = float(value)
        except OverflowError:
            raise ValueError(message) from None

        if not math.isfinite(number) or number <= 0.0:
            raise ValueError(message)

    if "fit" in mapping and not isinstance(mapping["fit"], dict):
        raise ValueError(
            "The configuration's fit is not a mapping: the effective gain "
            "cannot be set in it."
        )

    fit = mapping.setdefault("fit", {})

    if "likelihood" in fit and not isinstance(fit["likelihood"], dict):
        raise ValueError(
            "The configuration's fit.likelihood is not a mapping: the effective "
            "gain cannot be set in it."
        )

    likelihood = fit.setdefault("likelihood", {})
    gain: dict[str, Any] = {"source": source}

    if key is not None:
        gain[key] = value

    likelihood["effective_gain"] = gain
    dumped = yaml.safe_dump(mapping, sort_keys=False, allow_unicode=True)
    validation = validate_text(dumped)

    if not validation["valid"]:
        raise PackageError(validation["message"])

    return _json_safe(
        {"text": dumped, "comments_dropped": _COMMENT.search(text) is not None}
    )


def run_outcome(config: Path, model: str, mode: str) -> dict[str, Any]:
    """Read the completion marker of one model in one mode.

    Parameters
    ----------
    config : pathlib.Path
        Absolute path of the project configuration.
    model : str
        One of the configuration's ``fit.models``.
    mode : str
        Inference mode, ``"fast"`` or ``"evidence"``.

    Returns
    -------
    dict
        ``model``, ``mode`` (normalized), ``status``, ``reason``, ``marker``
        (the marker's path), ``marker_mode``, ``marker_status`` and
        ``config_sha256`` (the marker's values, or None). ``status`` is
        ``"complete"`` or ``"unreliable"`` when the marker names this model,
        records exactly the requested mode and one of those statuses;
        ``"missing"`` when there is no marker; and ``"mismatch"`` otherwise,
        including a marker that cannot be read, is not an object, names
        another model, records no mode or another one, or another status.
        ``reason`` says why for missing and mismatch, and is None otherwise.

    Raises
    ------
    ValueError
        If the configuration path is refused or ``model`` is not one of its
        models.
    PackageError
        If the package refuses the configuration or the mode.
    """
    mapping = _mode_config(config, mode, model)
    paths = _model_paths(mapping, model)
    outcome, _ = _marker_outcome(mapping, model, paths["complete"])
    return _json_safe(outcome)


def _bayes_factor(mapping: dict[str, Any]) -> tuple[Any, str | None]:
    """Return the Bayes-factor record when it matches the evidence fits."""
    if mapping["fit"]["mode"] != "evidence":
        return None, _NO_EVIDENCE_NOTE

    models = [str(name) for name in mapping["fit"]["models"]]

    with _package_call():
        paths = pipeline_paths(mapping)

    comparison_path = Path(paths["model_comparison"]["bayes_factor"])

    if not comparison_path.exists():
        return None, _NO_COMPARISON_NOTE

    try:
        comparison = json.loads(comparison_path.read_bytes().decode("utf-8"))
    except (OSError, ValueError):
        return None, _STALE_COMPARISON_NOTE

    if not isinstance(comparison, dict):
        return None, _STALE_COMPARISON_NOTE

    logz = comparison.get("logz")

    if not isinstance(logz, dict) or not logz:
        return None, _STALE_COMPARISON_NOTE

    for name, value in logz.items():
        if name not in models:
            return None, _STALE_COMPARISON_NOTE

        marker_path = Path(paths["fits"][name]["complete"])
        outcome, marker = _marker_outcome(mapping, name, marker_path)

        if outcome["status"] != "complete" or marker is None:
            return None, _STALE_COMPARISON_NOTE

        recorded = marker.get("logz")

        if not (
            isinstance(recorded, float)
            and isinstance(value, float)
            and recorded == value
        ):
            return None, _STALE_COMPARISON_NOTE

    return _json_safe(comparison), None


def results(config: Path, model: str, mode: str) -> dict[str, Any]:
    """Summarize the finished products of one model.

    Parameters
    ----------
    config : pathlib.Path
        Absolute path of the project configuration.
    model : str
        One of the configuration's ``fit.models``.
    mode : str
        Inference mode, ``"fast"`` or ``"evidence"``.

    Returns
    -------
    dict
        ``model``, ``mode``, ``outcome`` (:func:`run_outcome`),
        ``fit_status``, ``inference``, ``prior_boundary`` (the whole
        ``prior_boundary_diagnostics`` block of ``fit_summary.json``),
        ``reduced_chi2``, ``logz``, ``logzerr`` (from ``fit_summary.json``),
        ``bayes_factor`` and ``bayes_factor_note``, ``table``, ``footprint``,
        ``products_dir``, ``fast_flags``, ``modes``, ``products``,
        ``image_path`` and ``image_hdu``.

        ``table`` has one row per posterior parameter, in sampling order:
        ``{"parameter", "label", "q16", "median", "q84"}``, where ``label``
        is the package's LaTeX label of the parameter
        (:func:`baymorph.models.labels.latex_parameter_label`) and the
        quantiles come from
        :meth:`baymorph.results.inference.InferenceResult.summary`, which puts
        a periodic parameter on the branch of its posterior, plus ``period``
        and ``constrained`` when the package returns them. It is None when
        the products hold no posterior.

        ``fast_flags`` is ``{"names", "unreliable"}``: the names of the six
        reliability flags of the fast mode, in the order of
        :mod:`baymorph.fitting.fast`, and those of them that make a fast
        posterior unreliable. ``modes`` is the number of modes the fast
        search kept, the length of the ``modes`` list of the posterior
        diagnostics, or None when the diagnostics hold no such list or the
        products hold no posterior.

        ``products`` lists the per-model product files of
        :data:`PRODUCT_FILE_KEYS`, in that order, as ``{"key", "name",
        "exists"}``: ``name`` is the file name in the configuration's
        ``diagnostics.format`` and ``exists`` says whether the file is there.

        ``image_path`` is the configuration's ``data.image_path`` anchored to
        the project, as a string, or None; ``image_hdu`` is its ``data.hdu``,
        or None. They name the image these results belong to.

        ``bayes_factor`` is the content of ``bayes_factor.json`` only in the
        evidence mode, when the file exists and every model of its ``logz``
        is a model of the configuration whose evidence marker reads complete
        with exactly that ``logz``. Otherwise it is None and
        ``bayes_factor_note`` says why.

        ``footprint`` is ``{"frame": "cutout", "origin": {"x", "y"},
        "shape": {"rows", "columns"}}``: the whole-image pixel of the first
        cutout pixel, and the shape of the prepared data.

    Raises
    ------
    ProductsUnavailable
        If the model's outcome is not complete or unreliable.
    ValueError
        If the configuration path is refused or ``model`` is unknown.
    PackageError
        If the package refuses the configuration, the mode or the products.
    RuntimeError
        If the products are inconsistent.
    """
    mapping = _mode_config(config, mode, model)
    outcome = _finished_outcome(mapping, model)
    paths = _model_paths(mapping, model)
    products, prepared = _load_products(mapping, model)

    posterior = products.posterior

    if posterior is not None and not isinstance(posterior, InferenceResult):
        raise RuntimeError(
            f"The posterior of model {model!r} is a {type(posterior).__name__}, "
            "not an InferenceResult."
        )

    with _package_call():
        status = fit_status(products)
        summary = json.loads(paths["fit_summary"].read_bytes().decode("utf-8"))
        table = None
        modes = None

        if posterior is not None:
            table = []

            for name in posterior.parameter_names:
                statistics = posterior.summary(name)
                row = {
                    "parameter": name,
                    "label": latex_parameter_label(name),
                    "q16": statistics["q16"],
                    "median": statistics["median"],
                    "q84": statistics["q84"],
                }

                for key in ("period", "constrained"):
                    if key in statistics:
                        row[key] = statistics[key]

                table.append(row)

            listed = posterior.diagnostics.get("modes")

            if isinstance(listed, list):
                modes = len(listed)

    if not isinstance(summary, dict):
        raise RuntimeError(f"{paths['fit_summary']} does not hold a JSON object.")

    bayes_factor, bayes_factor_note = _bayes_factor(mapping)
    (x, y), (rows, columns) = _cutout_footprint(prepared)
    data = mapping["data"]
    image_path = data.get("image_path")

    return _json_safe(
        {
            "model": model,
            "mode": mapping["fit"]["mode"],
            "outcome": outcome,
            "fit_status": status,
            "inference": summary.get("inference"),
            "prior_boundary": summary.get("prior_boundary_diagnostics"),
            "reduced_chi2": summary.get("reduced_chi2"),
            "logz": summary.get("logz"),
            "logzerr": summary.get("logzerr"),
            "bayes_factor": bayes_factor,
            "bayes_factor_note": bayes_factor_note,
            "table": table,
            "footprint": {
                "frame": "cutout",
                "origin": {"x": x, "y": y},
                "shape": {"rows": rows, "columns": columns},
            },
            "products_dir": paths["dir"],
            "fast_flags": {
                "names": list(_FAST_FLAGS),
                "unreliable": list(UNRELIABLE_FLAGS),
            },
            "modes": modes,
            "products": [
                {
                    "key": key,
                    "name": paths[key].name,
                    "exists": paths[key].is_file(),
                }
                for key in PRODUCT_FILE_KEYS
            ],
            "image_path": None if image_path is None else str(image_path),
            "image_hdu": data.get("hdu"),
        }
    )


def result_array(config: Path, model: str, mode: str, which: str) -> ArrayPayload:
    """Return one array of the finished products of one model.

    Parameters
    ----------
    config : pathlib.Path
        Absolute path of the project configuration.
    model : str
        One of the configuration's ``fit.models``.
    mode : str
        Inference mode, ``"fast"`` or ``"evidence"``.
    which : {"data", "model", "residual", "norm_residual", "fitting_mask"}
        ``"data"`` is the prepared data, ``"model"`` the best-fit model image,
        ``"residual"`` and ``"norm_residual"`` the residuals of the fit, and
        ``"fitting_mask"`` the likelihood's own mask of the preparation
        products, as loaded (1 = excluded).

    Returns
    -------
    ArrayPayload
        The array on the frame ``"cutout"``, with the origin of the cutout
        in the whole image and block 1.

    Raises
    ------
    ValueError
        If ``which``, the configuration path or ``model`` is refused.
    ProductsUnavailable
        If the model's outcome is not complete or unreliable.
    PackageError
        If the package refuses the configuration, the mode or the products.
    RuntimeError
        If the array does not have the shape of the prepared data, or the
        fitting mask is not boolean.
    """
    if which not in RESULT_ARRAYS:
        raise ValueError(
            f"Unknown array {which!r}: choose one of {', '.join(RESULT_ARRAYS)}."
        )

    mapping = _mode_config(config, mode, model)
    _finished_outcome(mapping, model)
    products, prepared = _load_products(mapping, model)
    (x, y), shape = _cutout_footprint(prepared)

    if which == "fitting_mask":
        mask = np.asarray(prepared.fitting_mask)

        if mask.dtype != np.bool_:
            raise RuntimeError(
                f"The fitting mask has dtype {mask.dtype}, not bool."
            )

        array = np.ascontiguousarray(mask.astype(np.dtype("|u1")))
    else:
        source = {
            "data": prepared.prepared_data,
            "model": products.best_model_image,
            "residual": products.residual,
            "norm_residual": products.norm_residual,
        }[which]
        array = _image_array(source)

    if array.shape != shape:
        raise RuntimeError(
            f"The array {which!r} has the shape {array.shape}, not the shape "
            f"{shape} of the prepared data."
        )

    return ArrayPayload(array=array, frame="cutout", origin=(x, y), block=1)


def corner_svg(config: Path, model: str, mode: str) -> bytes:
    """Draw the corner plot of one model to SVG in memory.

    The figure is the package's own, from
    :meth:`baymorph.results.fit.RealFitProducts.corner`; nothing is written
    to the products.

    Parameters
    ----------
    config : pathlib.Path
        Absolute path of the project configuration.
    model : str
        One of the configuration's ``fit.models``.
    mode : str
        Inference mode, ``"fast"`` or ``"evidence"``.

    Returns
    -------
    bytes
        The SVG document.

    Raises
    ------
    ProductsUnavailable
        If the model's outcome is not complete or unreliable.
    ValueError
        If the configuration path or ``model`` is refused.
    PackageError
        If the package refuses the configuration, the mode or the products,
        or cannot draw the figure.
    """
    mapping = _mode_config(config, mode, model)
    _finished_outcome(mapping, model)
    products, _ = _load_products(mapping, model)

    with _package_call():
        before = set(plt.get_fignums())
        figure = None

        try:
            figure = products.corner()[0]
            buffer = io.BytesIO()
            figure.savefig(buffer, format="svg")
        finally:
            if figure is not None:
                plt.close(figure)

            for number in sorted(set(plt.get_fignums()) - before):
                plt.close(number)

    return buffer.getvalue()


def _corner_key(
    config: Path,
    model: str,
    mapping: dict[str, Any],
    size: str,
    paths: dict[str, Path],
) -> tuple[Any, ...] | None:
    """Return the cache key of a corner image, or None without a posterior file."""
    try:
        posterior = paths["posterior"].stat()
    except FileNotFoundError:
        return None

    marker = hashlib.sha256(paths["complete"].read_bytes()).hexdigest()

    return (
        str(Path(config).resolve()),
        model,
        str(mapping["fit"]["mode"]),
        size,
        marker,
        (posterior.st_size, posterior.st_mtime_ns),
    )


def corner_png(config: Path, model: str, mode: str, *, size: str) -> bytes:
    """Draw the corner plot of one model to PNG in memory.

    The figure is the package's own, drawn as :func:`corner_svg` draws it,
    and saved at :data:`CORNER_PNG_DPI` of ``size``; nothing is written to
    the products.

    The last :data:`CORNER_CACHE_SIZE` images are kept in memory, keyed by
    the resolved configuration path, the model, the mode, the size, the
    SHA-256 of the model's completion marker and the size and modification
    time of its ``posterior.npz``: a new fit draws again, and a cached image
    is returned without loading the products. Without a ``posterior.npz``
    nothing is cached.

    Parameters
    ----------
    config : pathlib.Path
        Absolute path of the project configuration.
    model : str
        One of the configuration's ``fit.models``.
    mode : str
        Inference mode, ``"fast"`` or ``"evidence"``.
    size : {"small", "large"}
        ``"small"`` for the thumbnail, ``"large"`` for the full view.

    Returns
    -------
    bytes
        The PNG image.

    Raises
    ------
    ValueError
        If ``size`` is unknown (checked first), or the configuration path or
        ``model`` is refused.
    ProductsUnavailable
        If the model's outcome is not complete or unreliable.
    PackageError
        If the package refuses the configuration, the mode or the products,
        or cannot draw the figure.
    """
    if not isinstance(size, str) or size not in CORNER_PNG_DPI:
        raise ValueError(
            f"Unknown corner size {size!r}: choose one of "
            f"{', '.join(CORNER_PNG_DPI)}."
        )

    mapping = _mode_config(config, mode, model)
    _finished_outcome(mapping, model)
    paths = _model_paths(mapping, model)
    key = _corner_key(config, model, mapping, size, paths)

    if key is not None:
        with _LOCK:
            cached = _CORNER_CACHE.get(key)

            if cached is not None:
                _CORNER_CACHE.move_to_end(key)
                return cached

    products, _ = _load_products(mapping, model)

    with _package_call():
        before = set(plt.get_fignums())
        figure = None

        try:
            figure = products.corner()[0]
            buffer = io.BytesIO()
            figure.savefig(buffer, format="png", dpi=CORNER_PNG_DPI[size])
        finally:
            if figure is not None:
                plt.close(figure)

            for number in sorted(set(plt.get_fignums()) - before):
                plt.close(number)

    image = buffer.getvalue()

    if key is not None:
        with _LOCK:
            _CORNER_CACHE[key] = image
            _CORNER_CACHE.move_to_end(key)

            while len(_CORNER_CACHE) > CORNER_CACHE_SIZE:
                _CORNER_CACHE.popitem(last=False)

    return image


def product_file(config: Path, model: str, mode: str, name: str) -> Path:
    """Return the path of one product file of one finished model.

    Parameters
    ----------
    config : pathlib.Path
        Absolute path of the project configuration.
    model : str
        One of the configuration's ``fit.models``.
    mode : str
        Inference mode, ``"fast"`` or ``"evidence"``.
    name : str
        File name of one of the per-model products of
        :data:`PRODUCT_FILE_KEYS`; with the default ``diagnostics.format``
        these are ``config_resolved.yaml``, ``fit_summary.json``,
        ``fit_summary.txt``, ``posterior.npz``, ``corner.pdf``,
        ``data_model_residual.pdf`` and ``radial_profile.pdf``.

    Returns
    -------
    pathlib.Path
        The path of the existing file. Nothing is written.

    Raises
    ------
    ValueError
        If ``name`` is not one of the allowed names, or the configuration path
        or ``model`` is refused.
    ProductsUnavailable
        If the model's outcome is not complete or unreliable.
    FileNotFoundError
        If the allowed file is absent.
    PackageError
        If the package refuses the configuration or the mode.
    """
    mapping = _mode_config(config, mode, model)
    paths = _model_paths(mapping, model)
    allowed = {paths[key].name: paths[key] for key in PRODUCT_FILE_KEYS}

    if not isinstance(name, str) or name not in allowed:
        raise ValueError(
            f"Unknown product {name!r}: choose one of {', '.join(sorted(allowed))}."
        )

    _finished_outcome(mapping, model)
    target = allowed[name]

    if not target.is_file():
        raise FileNotFoundError(f"The product {name} does not exist: {target}.")

    return target


def suggest_namespace(config: Path) -> str:
    """Propose the next free output namespace of a configuration.

    Let K be the number of a trailing ``_v<K>`` of ``object.name`` (K = 0
    without one) and the base the name without that suffix. The proposal is
    ``<base>_v<N>`` for the first N >= max(2, K + 1) whose output folder,
    ``<outputs.root>/<base>_v<N>``, does not exist as a folder, a file or a
    link: ``galaxy`` gives ``galaxy_v2`` and ``galaxy_v5`` gives
    ``galaxy_v6`` when those are free, never the current name and never a
    lower number.

    Parameters
    ----------
    config : pathlib.Path
        Absolute path of the project configuration.

    Returns
    -------
    str
        The proposed ``object.name``.

    Raises
    ------
    ValueError
        If the configuration path is refused or ``object.name`` is not a
        non-empty string.
    PackageError
        If the package refuses the configuration.
    """
    mapping = resolve_config_file(config)
    name = mapping["object"]["name"]

    if not isinstance(name, str) or not name:
        raise ValueError(f"object.name must be a non-empty string, not {name!r}.")

    match = _VERSION_SUFFIX.fullmatch(name)
    base, current = (
        (match["base"], int(match["number"])) if match else (name, 0)
    )

    for number in itertools.count(max(2, current + 1)):
        candidate = f"{base}_v{number}"
        probe = {**mapping, "object": {**mapping["object"], "name": candidate}}

        with _package_call():
            folder = object_output_dir(probe)

        if not os.path.lexists(folder):
            return candidate

    raise AssertionError("unreachable")  # pragma: no cover
