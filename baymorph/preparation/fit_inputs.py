"""The inputs of a fit, read from the products of the new preparation.

The stages of the new preparation each return a product with an identity, and
:mod:`baymorph.preparation.store` keeps them under
``<outputs.root>/<object.name>/preparation/<stage>/``. This module is the one
adapter between those products and the fit of one observation: it reads the
nine products that a fit needs, checks that they belong together and to the
configuration, and gives the fit what it takes, in the form it takes it.

- :func:`save_preparation` writes the products of the stages into the store,
  after checking that they come from one opening, one target, one cutout, one
  sky and one noise model; it reads the state of every product first, so that
  a refusal leaves the store as it was.
- :func:`load_fit_inputs` reads the products back, every byte checked by the
  store, opens the image again from the ``data`` section of the configuration
  and resolves the target again, whose identities must be those stored, checks
  the chain of identities that the records hold and the agreement of every key
  of the configuration with the products (:data:`AGREEMENT`), and returns
  :class:`FitInputs`.
- :func:`fit_likelihood` turns :class:`FitInputs` and the ``fit.likelihood``
  section into the fixed inputs of the likelihood, with the nearest-neighbour
  factorization of the order that the noise stage chose, which
  :func:`fit_vecchia_order` checks against the rule of the stage.

The fit receives the pixels of the cutout less the level of the sky at the
target position, the fitting mask, a noise map constant at the sky scale, the
correlation kernel that the noise stage chose, the effective gain that the
gain stage decided, and the PSF of the PSF stage. These inputs are fixed: they
are never fitted, and their uncertainty, which the records give, is not
propagated into the fit.

Nothing here is used by :class:`baymorph.runner.BayMorphRunner` or by the
command-line interface: a script or a notebook runs the stages, saves their
products and calls the fit.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from baymorph.core.correlated_noise import CorrelatedGaussianNoiseCalibration
from baymorph.core.effective_gain import EffectiveGain
from baymorph.likelihood.vecchia_gaussian import (
    VecchiaFactorization,
    build_vecchia_factorization,
)
from baymorph.pipeline.likelihood_state import RealFitLikelihoodState
from baymorph.pipeline.vecchia_factorization import DEFAULT_MIN_CONDITIONAL_VARIANCE
from baymorph.preparation.cutout import CUTOUT_STAGE, Cutout
from baymorph.preparation.gain import (
    COMPUTED_ROUTES,
    GAIN_STAGE,
    SETTLED_STATES,
    Gain,
)
from baymorph.preparation.identity import array_sha256
from baymorph.preparation.masks import (
    CURATED_STAGE,
    EXCLUDED_STAGE,
    FITTING_MASK_STAGE,
    CuratedMask,
    ExcludedPixels,
    FittingMask,
    curated_from_settings,
    rebuild_fitting_mask,
)
from baymorph.preparation.noise import (
    NOISE_STAGE,
    ORDER_ACCEPTED_SHARE,
    ORDER_SHARE,
    VECCHIA_ORDERS,
    VECCHIA_TOLERANCE,
    Noise,
)
from baymorph.preparation.opening import (
    OPENING_STAGE,
    OpenedObservation,
    open_observation,
)
from baymorph.preparation.psf import (
    PSF_STAGE,
    ImagePSF,
    as_empirical_psf,
    psf_from_product,
)
from baymorph.preparation.psf.checks import (
    PSF_CHECK_STAGE,
    PSFCheck,
)
from baymorph.preparation.schema import (
    PreparationSettings,
    describe_keys,
    read_preparation_settings,
)
from baymorph.preparation.sky import SKY_STAGE, Sky
from baymorph.preparation.store import (
    COMPLETE_NAME,
    ProductError,
    ProductStatus,
    ProductStore,
    StageProduct,
)
from baymorph.preparation.target import (
    TARGET_STAGE,
    Target,
    resolve_target,
)
from baymorph.simulation.psf import EmpiricalPSF

FIT_STAGES = (
    OPENING_STAGE,
    TARGET_STAGE,
    CUTOUT_STAGE,
    EXCLUDED_STAGE,
    SKY_STAGE,
    FITTING_MASK_STAGE,
    NOISE_STAGE,
    GAIN_STAGE,
    PSF_STAGE,
)
"""The products that every fit reads, in the order of the stages."""

STAGE_VERSIONS: Mapping[str, int] = MappingProxyType(
    {
        OPENING_STAGE: 1,
        TARGET_STAGE: 1,
        CUTOUT_STAGE: 4,
        CURATED_STAGE: 1,
        EXCLUDED_STAGE: 1,
        SKY_STAGE: 1,
        FITTING_MASK_STAGE: 1,
        NOISE_STAGE: 2,
        GAIN_STAGE: 1,
        PSF_STAGE: 1,
        PSF_CHECK_STAGE: 1,
    }
)
"""The version of each stage whose products this adapter reads. A new version
of a stage must be read here on purpose: a test compares these with the
versions that the stages make."""

PREPARATION_KIND = "stages"
"""How the fit records that its inputs are the products of these stages."""

COMPARED = "compared"
DEFAULT_ONLY = "default"
BY_IDENTITY = "identity"
NAMESPACE = "namespace"
"""The four rules of :data:`AGREEMENT`."""

AGREEMENT: Mapping[str, tuple[str, str | None, tuple[str, ...]]] = MappingProxyType(
    {
        "object.name": (NAMESPACE, None, ()),
        "outputs.root": (NAMESPACE, None, ()),
        "outputs.overwrite": (NAMESPACE, None, ()),
        "data.image_path": (BY_IDENTITY, OPENING_STAGE, ()),
        "data.hdu": (BY_IDENTITY, OPENING_STAGE, ()),
        "data.calibration": (BY_IDENTITY, OPENING_STAGE, ()),
        "data.region": (BY_IDENTITY, OPENING_STAGE, ()),
        "data.pixel_scale": (BY_IDENTITY, OPENING_STAGE, ()),
        "data.target_position": (BY_IDENTITY, TARGET_STAGE, ()),
        "data.cutout.mode": (COMPARED, CUTOUT_STAGE, ("settings", "mode")),
        "data.cutout.size": (COMPARED, CUTOUT_STAGE, ("settings", "size")),
        "data.cutout.min_size": (COMPARED, CUTOUT_STAGE, ("settings", "min_size")),
        "data.cutout.max_size": (COMPARED, CUTOUT_STAGE, ("settings", "max_size")),
        "data.cutout.initial_factor": (DEFAULT_ONLY, None, ()),
        "data.cutout.light_threshold": (
            COMPARED,
            CUTOUT_STAGE,
            ("settings", "cutout_threshold"),
        ),
        "data.cutout.sky_margin": (COMPARED, CUTOUT_STAGE, ("settings", "sky_margin")),
        "data.mask_path": (BY_IDENTITY, CURATED_STAGE, ()),
        "data.mask_mode": (COMPARED, FITTING_MASK_STAGE, ("settings", "mode")),
        "preparation.background.box_size": (DEFAULT_ONLY, None, ()),
        "preparation.background.filter_size": (DEFAULT_ONLY, None, ()),
        "preparation.noise.sky_correlation": (DEFAULT_ONLY, None, ()),
        "preparation.noise.light_threshold": (
            COMPARED,
            CUTOUT_STAGE,
            ("settings", "noise_threshold"),
        ),
        "preparation.masking.negative_threshold_sigma": (
            COMPARED,
            SKY_STAGE,
            ("settings", "negative_threshold_sigma"),
        ),
        "preparation.masking.contaminant_rule": (
            COMPARED,
            FITTING_MASK_STAGE,
            ("settings", "contaminant_rule"),
        ),
        "preparation.masking.contaminant_growth_pixels": (
            COMPARED,
            FITTING_MASK_STAGE,
            ("settings", "growth"),
        ),
        "preparation.masking.target_sources": (
            COMPARED,
            CUTOUT_STAGE,
            ("settings", "target_sources"),
        ),
        "preparation.detection.n_sigma": (
            COMPARED,
            CUTOUT_STAGE,
            ("settings", "detection", "n_sigma"),
        ),
        "preparation.detection.n_levels": (
            COMPARED,
            CUTOUT_STAGE,
            ("settings", "detection", "n_levels"),
        ),
        "preparation.detection.n_pixels": (
            COMPARED,
            CUTOUT_STAGE,
            ("settings", "detection", "n_pixels"),
        ),
    }
)
"""How each key of the configuration agrees with the products.

``namespace``: the key places the store and the fit. ``identity``: the stage
is run again from the configuration, or its product is named by identity,
and must give the product stored. ``compared``: the resolved value must equal
the setting at the path of the record of the stage. ``default``: no stage
that a fit of these products reads takes the key, so it must hold its
default. The keys of the ``psf`` section, which configure the PSF of the
preparation that the runner runs, must hold their defaults too; the settings
of the PSF stage, of the gain stage and of the replicas of the noise stage
are recorded in their products."""

DEFAULT_ONLY_SECTIONS = ("psf",)
"""Sections whose every key must hold its default."""

REFUSED_FIT_SECTIONS = ("simulation", "diagnostics")
"""Sections without effect on a fit of these products, refused."""

FIT_LIKELIHOOD_KEYS = ("type", "include_normalization", "factorization")
"""The keys of ``fit.likelihood`` that a fit of these products accepts."""

PIXEL_SCALE_TOLERANCE = 1.0e-9
"""Largest relative difference of the pixel scale of a PSF from a file and
the pixel scale of the opening."""

POSITION_TOLERANCE = 1.0e-9
"""Largest difference, in pixels, of the target position that a PSF from a
file records and the target position."""

PSF_BINDING_WARNING = (
    "The PSF made from the stars was not made on the pixels of this opening "
    "and the segments of this cutout, so nothing here proves that it is the "
    "PSF of this image: the script that made it answers for it."
)
"""The warning of a PSF made from the stars that is bound by the script."""

PSF_SCALE_BINDING_WARNING = (
    "The PSF from a file records no target position, so it is bound to this "
    "image by its pixel scale alone: a PSF made for another image of the same "
    "pixel scale would pass as well. Make the PSF again with the target "
    "position (target_position of psf_from_file), so that the fit checks it "
    "against the target."
)
"""The warning of a PSF from a file that is bound by its pixel scale alone."""

BOUND_BY_IDENTITY = "by identity"
BOUND_BY_SCALE_AND_TARGET = "by its pixel scale and target position"
BOUND_BY_SCALE = "by its pixel scale"
BOUND_BY_SCRIPT = "by the script"
"""How the PSF is bound to the image. A PSF made from the stars whose record
names the digests of the pixels of this opening and of the segments of this
cutout is bound by identity; a PSF from a file is bound by the pixel scale of
the image and, when it records one, by the target position, and by its pixel
scale alone, with :data:`PSF_SCALE_BINDING_WARNING`, when it records none;
otherwise the script that made the PSF answers for it."""


# --- The namespace ------------------------------------------------------------


def _settings(config: Any) -> PreparationSettings:
    """Return the preparation settings of a configuration or of settings."""
    if isinstance(config, PreparationSettings):
        return config

    return read_preparation_settings(config)


def _project_root(project_root: str | Path) -> Path:
    """Return the project folder, which must exist."""
    root = Path(project_root).expanduser().resolve()

    if not root.is_dir():
        raise FileNotFoundError(f"The project folder {root} does not exist.")

    return root


def preparation_namespace(config: Any, *, project_root: str | Path) -> Path:
    """Return the folder of the products of one object, ``<root>/<name>``.

    ``outputs.root`` is relative to the project folder unless it is absolute,
    so the folder does not depend on the working directory.

    Parameters
    ----------
    config : Mapping or PreparationSettings
        The configuration, or its preparation settings.
    project_root : str or pathlib.Path
        The folder of the project.

    Returns
    -------
    pathlib.Path
        The absolute folder of the object.
    """
    settings = _settings(config)
    root = _project_root(project_root)
    outputs = Path(str(settings.get("outputs.root"))).expanduser()
    base = outputs if outputs.is_absolute() else root / outputs

    return base / str(settings.get("object.name"))


def _path_record(path: Path, root: Path) -> dict[str, Any]:
    """Return a path for a record: relative to the project when inside it."""
    try:
        relative = path.resolve().relative_to(root)
    except ValueError:
        return {"path": str(path.resolve()), "inside_project": False}

    return {"path": relative.as_posix(), "inside_project": True}


def preparation_store(config: Any, *, project_root: str | Path) -> ProductStore:
    """Return the store of the preparation of one object.

    Parameters
    ----------
    config : Mapping or PreparationSettings
        The configuration, or its preparation settings.
    project_root : str or pathlib.Path
        The folder of the project.

    Returns
    -------
    ProductStore
        The store at ``<outputs.root>/<object.name>/preparation``.
    """
    return ProductStore(
        preparation_namespace(config, project_root=project_root) / "preparation"
    )


# --- The chain of identities ----------------------------------------------------


def _record_value(record: Mapping[str, Any], path: tuple[str, ...], stage: str) -> Any:
    """Return the value at ``path`` of a record, or stop naming what lacks."""
    value: Any = record

    for part in path:
        if not isinstance(value, Mapping) or part not in value:
            raise ValueError(
                f"The record of the {stage} product holds no {'.'.join(path)}: it "
                "was not made by the stage this fit reads. Prepare the image again."
            )

        value = value[part]

    return value


def _require_same(stage: str, what: str, recorded: Any, expected: Any) -> None:
    """Stop when a product records another upstream identity."""
    if recorded != expected:
        raise ValueError(
            f"The {stage} product was made from another {what}: it records "
            f"{recorded!r}, the {what} read here is {expected!r}. The products "
            "do not belong together; prepare the image again from the opening, "
            "and save every product of that run."
        )


def _check_chain(products: Mapping[str, StageProduct]) -> None:
    """Check the upstream identities that the records of the products name."""
    opening = products[OPENING_STAGE]
    target = products[TARGET_STAGE]
    cutout = products[CUTOUT_STAGE]
    excluded = products[EXCLUDED_STAGE]
    sky = products[SKY_STAGE]
    mask = products[FITTING_MASK_STAGE]
    noise = products[NOISE_STAGE]
    gain = products[GAIN_STAGE]
    image = _record_value(opening.record, ("image_identity",), OPENING_STAGE)

    _require_same(
        TARGET_STAGE,
        "image",
        _record_value(target.record, ("image_identity",), TARGET_STAGE),
        image,
    )
    _require_same(
        CUTOUT_STAGE,
        "image",
        _record_value(cutout.record, ("image_identity",), CUTOUT_STAGE),
        image,
    )
    _require_same(
        CUTOUT_STAGE,
        "target",
        _record_value(cutout.record, ("target_identity",), CUTOUT_STAGE),
        target.identity,
    )
    upstream = {
        EXCLUDED_STAGE: (
            excluded,
            {"opening_identity": opening, "cutout_identity": cutout},
        ),
        SKY_STAGE: (sky, {"cutout_identity": cutout, "excluded_identity": excluded}),
        FITTING_MASK_STAGE: (
            mask,
            {
                "cutout_identity": cutout,
                "excluded_identity": excluded,
                "sky_identity": sky,
            },
        ),
        NOISE_STAGE: (
            noise,
            {
                "cutout_identity": cutout,
                "excluded_identity": excluded,
                "sky_identity": sky,
                "mask_identity": mask,
            },
        ),
        GAIN_STAGE: (
            gain,
            {
                "cutout_identity": cutout,
                "excluded_identity": excluded,
                "sky_identity": sky,
                "noise_identity": noise,
            },
        ),
    }

    for stage, (product, names) in upstream.items():
        for key, source in names.items():
            _require_same(
                stage,
                f"{source.stage} product",
                _record_value(product.record, (key,), stage),
                source.identity,
            )

    curated = _record_value(cutout.record, ("curated_mask",), CUTOUT_STAGE)
    named = _record_value(mask.record, ("curated_mask",), FITTING_MASK_STAGE)
    stored = products.get(CURATED_STAGE)

    if (curated is None) != (named is None):
        raise ValueError(
            "The cutout and the fitting mask disagree on the curated mask: one "
            "used it and the other did not. Prepare the image again."
        )

    if named is not None:
        if stored is None:
            raise ValueError(
                "The fitting mask used a curated mask, and the store holds no "
                "curated_mask product. Save the curated mask with the products: "
                "save_preparation(..., curated=curated_from_settings(settings, "
                "opened, project_root=...))."
            )

        _require_same(FITTING_MASK_STAGE, "curated mask", named, stored.identity)
        _require_same(
            CUTOUT_STAGE,
            "curated mask",
            curated.get("identity") if isinstance(curated, Mapping) else curated,
            stored.identity,
        )

    scales = {
        SKY_STAGE: _record_value(sky.record, ("final", "scale"), SKY_STAGE),
        NOISE_STAGE: _record_value(noise.record, ("sky_scale",), NOISE_STAGE),
    }
    gain_scales = _gain_sky_scales(gain.record)

    if len({float(scale) for scale in scales.values()} | gain_scales) != 1:
        raise ValueError(
            "The sky scale differs between the sky, the noise and the gain "
            f"products ({scales}, gain {sorted(gain_scales)}): they do not belong "
            "together. Prepare the image again."
        )


def _gain_sky_scales(record: Mapping[str, Any]) -> set[float]:
    """Return the sky scales of the routes that the gain stage computes."""
    scales: set[float] = set()

    for route in record.get("routes", []):
        inputs = route.get("inputs") if isinstance(route, Mapping) else None

        if isinstance(inputs, Mapping) and route.get("name") in COMPUTED_ROUTES:
            scale = inputs.get("sky_scale")

            if scale is not None:
                scales.add(float(scale))

    return scales


# --- Saving --------------------------------------------------------------------


def _products_of_stages(
    opened: OpenedObservation,
    target: Target,
    cutout: Cutout,
    excluded: ExcludedPixels,
    sky: Sky,
    mask: FittingMask,
    noise: Noise,
    gain: Gain,
    psf: ImagePSF,
    curated: CuratedMask | None,
    check: PSFCheck | None,
) -> dict[str, StageProduct]:
    """Return the products of the stages, checked by type."""
    expected = (
        (opened, OpenedObservation, "opened"),
        (target, Target, "target"),
        (cutout, Cutout, "cutout"),
        (excluded, ExcludedPixels, "excluded"),
        (sky, Sky, "sky"),
        (mask, FittingMask, "mask"),
        (noise, Noise, "noise"),
        (gain, Gain, "gain"),
        (psf, ImagePSF, "psf"),
    )

    for value, kind, name in expected:
        if not isinstance(value, kind):
            raise TypeError(
                f"{name} must be the {kind.__name__} that its stage returns, not "
                f"{type(value).__name__}."
            )

    if curated is not None and not isinstance(curated, CuratedMask):
        raise TypeError("curated must be a CuratedMask or None.")

    if check is not None and not isinstance(check, PSFCheck):
        raise TypeError("check must be a PSFCheck or None.")

    products = {}

    for value, _, _ in expected:
        product = value.product()
        products[product.stage] = product

    if curated is not None:
        products[CURATED_STAGE] = curated.product()

    if check is not None:
        products[PSF_CHECK_STAGE] = check.product()
        _checked_psf_identity(products[PSF_CHECK_STAGE], products[PSF_STAGE])

    return products


def save_preparation(
    store: ProductStore,
    *,
    opened: OpenedObservation,
    target: Target,
    cutout: Cutout,
    excluded: ExcludedPixels,
    sky: Sky,
    mask: FittingMask,
    noise: Noise,
    gain: Gain,
    psf: ImagePSF,
    curated: CuratedMask | None = None,
    check: PSFCheck | None = None,
    overwrite: bool = False,
) -> dict[str, str]:
    """Save the products of the stages of one preparation into its store.

    The products must come from one opening, one target, one cutout, one sky
    and one noise model, as their records say. The state of every product in
    the store is read before anything is written: a product of the same
    identity whose bytes pass the checks of the store is kept as it is; a
    product of another identity, an incomplete one or a corrupt one is
    replaced only with ``overwrite``, and otherwise the call stops before
    writing any product.

    Parameters
    ----------
    store : ProductStore
        The store of the preparation, :func:`preparation_store`.
    opened, target, cutout, excluded, sky, mask, noise, gain, psf
        The results of the stages: :class:`OpenedObservation`,
        :class:`Target`, :class:`Cutout`, :class:`ExcludedPixels`,
        :class:`Sky`, :class:`FittingMask`, :class:`Noise`, :class:`Gain` and
        :class:`ImagePSF`.
    curated : CuratedMask, optional
        The curated mask, when ``data.mask_path`` declares one.
    check : PSFCheck, optional
        The comparison of the PSF with the stars of the image, when it was
        made; it must be the check of ``psf``.
    overwrite : bool, default=False
        ``outputs.overwrite``: replace products of another identity.

    Returns
    -------
    dict of str to str
        For each stage, ``"kept"``, ``"written"`` or ``"replaced"``.

    Raises
    ------
    TypeError
        If a result is not of the type its stage returns.
    ValueError
        If the products do not belong together.
    FileExistsError
        If a product of another identity, or an incomplete one, is in the
        store and ``overwrite`` is False.
    """
    if not isinstance(store, ProductStore):
        raise TypeError("store must be a ProductStore, from preparation_store.")

    products = _products_of_stages(
        opened, target, cutout, excluded, sky, mask, noise, gain, psf, curated, check
    )
    _check_chain(products)
    actions: dict[str, str] = {}
    refused = []

    for stage, product in products.items():
        corrupt = False

        try:
            status = store.status(stage, product.identity)
        except ProductError:
            status, corrupt = ProductStatus.INCOMPLETE, True

        if status is ProductStatus.COMPLETE:
            try:
                store.load(stage, identity=product.identity)
            except ProductError:
                status, corrupt = ProductStatus.INCOMPLETE, True

        if status is ProductStatus.COMPLETE:
            actions[stage] = "kept"
        elif status is ProductStatus.MISSING:
            actions[stage] = "written"
        elif overwrite:
            actions[stage] = "replaced"
        else:
            refused.append(f"{stage} ({'corrupt' if corrupt else status.value})")

    if refused:
        raise FileExistsError(
            f"The store {store.root} holds other products of {', '.join(refused)}. "
            "Nothing was written. Set outputs.overwrite: true to replace them, or "
            "use a new object.name."
        )

    for stage, product in products.items():
        if actions[stage] != "kept":
            store.save(product, overwrite=actions[stage] == "replaced")

    return actions


# --- Loading -------------------------------------------------------------------


@dataclass(frozen=True)
class FitInputs:
    """The inputs of the fit of one observation, from the stored products.

    Every array lies on the cutout, rows first, and is read-only.

    Parameters
    ----------
    data : ndarray
        The pixels of the cutout less the level of the sky at the target
        position.
    fitting_mask : ndarray of bool
        The support of the likelihood, ``True`` = excluded.
    noise : ndarray
        The sky scale ``s`` on every pixel.
    correlation_kernel : ndarray
        The correlation of the noise of the sky that the noise stage chose,
        17 x 17, unit at its centre.
    psf : EmpiricalPSF
        The PSF of the fit, from the PSF product.
    image_psf : ImagePSF
        The PSF product itself.
    references : Mapping
        ``target_x`` and ``target_y``, the target position in pixels of the
        cutout.
    centre : tuple of float
        The brightest pixel of the target segment in the smoothed image of
        the detection, in pixels of the cutout: the centre that the priors of
        the centre must hold.
    target_segment : ndarray of bool
        The target segment on the cutout.
    cutout_bounds : Mapping
        ``xmin``, ``xmax``, ``ymin`` and ``ymax`` in pixels of the whole image.
    pixel_scale : float or None
        The pixel scale of the opening, in arcsec per pixel.
    sky_level, sky_scale : float
        The level subtracted and the scale ``s`` of the sky.
    sky_square : ndarray
        The raw pixels of the square of the sky stage.
    sky_region : ndarray of bool
        The final sky region on that square, ``True`` = in the region.
    estimator : str
        The estimator of the kernel, ``"autocovariance"`` or
        ``"field_separated"``.
    field_widths_mandatory : bool
        Whether the widths of the large-scale sky field are mandatory for a
        fit of this image.
    field_calibration : Mapping or None
        The calibration record of the field-separated estimator, when it
        accepted the sky region.
    kernel_calibration : Mapping
        The calibration record of the estimator of the kernel of the fit.
    vecchia_order_chosen : int
        The order of the factorization that the noise stage chose, which the
        fit builds once :func:`fit_vecchia_order` has checked it.
    vecchia_order_record : Mapping
        The block ``order`` of the record of the noise product, read-only:
        every order that the stage tried, with the calibration factors of the
        templates on the kernel and the share of the accepted replica kernels
        on which it passes, and the order chosen.
    gain : Mapping
        The ``value``, ``state``, ``route``, ``sigma`` and ``identity`` of the
        gain stage.
    identities, manifests, versions : Mapping
        For each product read, its identity, the digest of its manifest and
        the version of its stage.
    warnings : tuple of str
        The warnings of the stages and of this adapter.
    provenance : Mapping
        What the fit records about its inputs, JSON-serializable.
    """

    data: NDArray[np.float64] = field(repr=False)
    fitting_mask: NDArray[np.bool_] = field(repr=False)
    noise: NDArray[np.float64] = field(repr=False)
    correlation_kernel: NDArray[np.float64] = field(repr=False)
    psf: EmpiricalPSF = field(repr=False)
    image_psf: ImagePSF = field(repr=False)
    references: Mapping[str, float]
    centre: tuple[float, float]
    target_segment: NDArray[np.bool_] = field(repr=False)
    cutout_bounds: Mapping[str, int]
    pixel_scale: float | None
    sky_level: float
    sky_scale: float
    sky_square: NDArray[np.float64] = field(repr=False)
    sky_region: NDArray[np.bool_] = field(repr=False)
    estimator: str
    field_widths_mandatory: bool
    field_calibration: Mapping[str, Any] | None = field(repr=False)
    kernel_calibration: Mapping[str, Any] = field(repr=False)
    vecchia_order_chosen: int
    vecchia_order_record: Mapping[str, Any] = field(repr=False)
    gain: Mapping[str, Any]
    identities: Mapping[str, str]
    manifests: Mapping[str, str]
    versions: Mapping[str, int]
    warnings: tuple[str, ...]
    provenance: Mapping[str, Any] = field(repr=False)

    @property
    def shape(self) -> tuple[int, int]:
        """tuple of int : Shape of the cutout as ``(ny, nx)``."""
        return (int(self.data.shape[0]), int(self.data.shape[1]))

    @property
    def target_x(self) -> float:
        """float : The measured centre ``x`` of the target, in the cutout."""
        return float(self.centre[0])

    @property
    def target_y(self) -> float:
        """float : The measured centre ``y`` of the target, in the cutout."""
        return float(self.centre[1])


def _read_only(array: NDArray[Any]) -> NDArray[Any]:
    """Return a read-only C-contiguous copy."""
    copy = np.array(array, copy=True, order="C")
    copy.setflags(write=False)

    return copy


def _read_only_record(value: Any) -> Any:
    """Return a read-only copy of a record: its mappings read-only, its lists
    tuples."""
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _read_only_record(item) for key, item in value.items()}
        )

    if isinstance(value, (list, tuple)):
        return tuple(_read_only_record(item) for item in value)

    return value


def _manifest_digest(store: ProductStore, stage: str) -> str:
    """Return the digest of the manifest that the completion marker names."""
    marker = store.stage_dir(stage) / COMPLETE_NAME
    digest = json.loads(marker.read_text(encoding="utf-8")).get("manifest_sha256")

    if not isinstance(digest, str):
        raise ValueError(
            f"The completion marker of the {stage} product names no manifest "
            "digest. Prepare the image again."
        )

    return digest


def _load(store: ProductStore, stage: str) -> StageProduct:
    """Read one product, checked by the store, of the version this reads."""
    if not store.stage_dir(stage).exists():
        raise FileNotFoundError(
            f"The store {store.root} holds no {stage} product. Run the stages "
            "and save their products with save_preparation before the fit."
        )

    product = store.load(stage)

    if product.version != STAGE_VERSIONS[stage]:
        raise ValueError(
            f"The {stage} product was made by version {product.version} of its "
            f"stage, and this fit reads version {STAGE_VERSIONS[stage]}. Prepare "
            "the image again."
        )

    return product


def _checked_psf_identity(check: StageProduct, psf: StageProduct) -> None:
    """Stop when a PSF check names another PSF than the PSF product."""
    record = check.record
    named = None

    for section in ("build", "psf"):
        value = record.get(section)

        if isinstance(value, Mapping) and value.get("identity") is not None:
            named = value["identity"]

    if named != psf.identity:
        raise ValueError(
            f"The PSF check names the PSF {named!r}, and the PSF product is "
            f"{psf.identity!r}: the check is of another PSF. Check this PSF "
            "against the stars again, or save the products without the check."
        )


def _agreement(
    settings: PreparationSettings, products: Mapping[str, StageProduct]
) -> None:
    """Stop when a key of the configuration disagrees with the products."""
    defaults = {row["key"]: row["default"] for row in describe_keys()}
    differences = []

    for key in defaults:
        section = key.split(".", 1)[0]
        rule, stage, path = AGREEMENT.get(key, (None, None, ()))

        if section in DEFAULT_ONLY_SECTIONS or rule == DEFAULT_ONLY:
            if settings.sources.get(key) == "user":
                differences.append(
                    f"{key} is declared, and no stage that this fit reads takes it; "
                    "leave it out"
                )

            continue

        if rule == COMPARED:
            value = settings.get(key)
            recorded = _record_value(products[stage].record, path, stage)

            if not _same_setting(value, recorded):
                differences.append(
                    f"{key} is {value!r}, and the {stage} product was made with "
                    f"{recorded!r}"
                )

            continue

        if rule is None:
            raise ValueError(
                f"The key {key} of the configuration has no rule of agreement with "
                "the products; the adapter must be updated with the schema."
            )

    if settings.get("data.mask_path") is None and CURATED_STAGE in products:
        named = _record_value(
            products[FITTING_MASK_STAGE].record, ("curated_mask",), FITTING_MASK_STAGE
        )

        if named is not None:
            differences.append(
                "data.mask_path declares no curated mask, and the fitting mask used one"
            )

    if settings.get("data.mask_path") is not None and CURATED_STAGE not in products:
        differences.append(
            "data.mask_path declares a curated mask, and the store holds none"
        )

    if differences:
        raise ValueError(
            "The configuration does not describe the products in the store: "
            + "; ".join(differences)
            + ". State in the configuration the settings with which the stages "
            "ran, or prepare the image again with these."
        )


def _same_setting(value: Any, recorded: Any) -> bool:
    """Return whether a resolved setting equals the setting of a record."""
    if isinstance(value, bool) or isinstance(recorded, bool):
        return value == recorded

    if isinstance(value, (int, float)) and isinstance(recorded, (int, float)):
        return float(value) == float(recorded)

    return value == recorded


def _kernel_sum_sd(record: Mapping[str, Any], estimator: str) -> float | None:
    """Return the standard deviation of the kernel sum of the estimator used."""
    uncertainty = record.get("uncertainty")

    if not isinstance(uncertainty, Mapping):
        return None

    entry = uncertainty.get("estimators", {}).get(estimator)

    return None if not isinstance(entry, Mapping) else entry.get("sd")


def _finite_number(value: Any) -> bool:
    """Return whether ``value`` is a finite real number, and not a boolean."""
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _template_factors(entry: Any) -> dict[str, float] | None:
    """Return the calibration factors of the templates of one order that the
    noise stage tried, or None when its record does not hold them as a
    mapping, not empty, of finite numbers."""
    factors = entry.get("factors") if isinstance(entry, Mapping) else None

    if not isinstance(factors, Mapping) or not factors:
        return None

    if not all(_finite_number(value) for value in factors.values()):
        return None

    return {str(name): float(value) for name, value in factors.items()}


def _replica_counts(entry: Any) -> tuple[int, int, int] | None:
    """Return the replica kernels of one order that the noise stage tried,
    counted from the largest factor of each: all of them, the accepted ones,
    whose largest factor is a finite number, and those among them that pass,
    with a largest factor at most ``VECCHIA_TOLERANCE``, as the stage judges
    them. None when the record of the order holds no list of those factors,
    or one with a value that is neither a finite number nor None, the mark of
    a kernel not accepted."""
    largest = entry.get("replica_largest") if isinstance(entry, Mapping) else None

    if not isinstance(largest, (list, tuple)):
        return None

    if not all(value is None or _finite_number(value) for value in largest):
        return None

    accepted = [float(value) for value in largest if value is not None]
    passed = sum(1 for value in accepted if value <= VECCHIA_TOLERANCE)

    return len(largest), len(accepted), passed


def _order_summary(entry: Any) -> dict[str, Any]:
    """Return the smallest and the largest calibration factor of one order on
    the kernel, from its factors, None when its record does not hold them,
    and the share of the accepted replica kernels on which it passes, derived
    from the largest factors of the replica kernels and not read from the
    share that the record states, None when the replica kernels were not
    tried or none was accepted."""
    factors = _template_factors(entry)
    counts = _replica_counts(entry)

    return {
        "smallest": None if factors is None else min(factors.values()),
        "largest": None if factors is None else max(factors.values()),
        "replica_share": (
            None if counts is None or counts[1] == 0 else counts[2] / counts[1]
        ),
    }


def _earlier_order_refusal(
    tried: Mapping[str, Any], earlier: int, order: int
) -> str | None:
    """Return why an order that the noise stage tries before the order it
    chose contradicts that choice, or None when the order fails the rule of
    the stage, as it must: a calibration factor of the templates on the
    kernel outside ``[1 / VECCHIA_TOLERANCE, VECCHIA_TOLERANCE]`` or, with
    every factor inside, a share of the accepted replica kernels below
    ``ORDER_SHARE``, over accepted kernels that are at least
    ``ORDER_ACCEPTED_SHARE`` of them. The factors and the share are derived
    from the numbers of its entry, never from the verdicts that it states."""
    chose = f"The noise product chose the Vecchia order {order}"
    before = f"the order {earlier}, which the noise stage tries before it"
    entry = tried.get(str(earlier))

    if not isinstance(entry, Mapping):
        return (
            f"{chose}, and its record holds no entry for {before}: the record is "
            "incomplete."
        )

    factors = _template_factors(entry)

    if factors is None:
        return (
            f"{chose}, and the entry of {before} does not hold the calibration "
            "factors of the templates as finite numbers: the record is "
            "incomplete."
        )

    lower = 1.0 / VECCHIA_TOLERANCE

    if not all(lower <= value <= VECCHIA_TOLERANCE for value in factors.values()):
        return None

    inside = (
        "every calibration factor of the templates on the kernel lies within "
        f"[1/{VECCHIA_TOLERANCE:g}, {VECCHIA_TOLERANCE:g}], from "
        f"{min(factors.values()):.4f} to {max(factors.values()):.4f}"
    )
    counts = _replica_counts(entry)

    if counts is None:
        return (
            f"{chose}, and at {before}, {inside}, but the record does not hold the "
            "largest factor of each replica kernel as a finite number, or None for "
            "a kernel not accepted, so it cannot tell whether that order passes: "
            "the record is incomplete."
        )

    kernels, accepted, passed = counts

    if accepted == 0 or accepted < ORDER_ACCEPTED_SHARE * kernels:
        return (
            f"{chose}, but at {before}, {inside}, and the accepted replica kernels "
            f"are {accepted} of {kernels}, below the {ORDER_ACCEPTED_SHARE:.0%} on "
            "which the noise stage judges an order: by its own record the stage "
            "would have stopped there."
        )

    if passed / accepted < ORDER_SHARE:
        return None

    return (
        f"{chose}, but by its own record the noise stage would have chosen "
        f"{earlier}: at that order {inside}, and the largest factor is at most "
        f"{VECCHIA_TOLERANCE:g} on {passed} of the {accepted} accepted replica "
        f"kernels, a share of {passed / accepted:.4g}, at least {ORDER_SHARE:g}."
    )


def _psf_binding(
    psf: ImagePSF, opened: OpenedObservation, segments: NDArray[Any], target: Target
) -> tuple[str, list[str]]:
    """Return how the PSF is bound to the image, with its warnings."""
    record = psf.record
    warnings: list[str] = []

    if psf.route == "file":
        scale = _record_value(record, ("pixel_scale", "image"), PSF_STAGE)
        opened_scale = opened.pixel_scale.value

        if opened_scale is None or not math.isclose(
            float(scale), float(opened_scale), rel_tol=PIXEL_SCALE_TOLERANCE
        ):
            raise ValueError(
                f"The PSF from a file was made for a pixel scale of {scale} "
                f"arcsec, and the image has {opened_scale}: it is the PSF of "
                "another image. Make the PSF again for this image."
            )

        position = record.get("position", {}).get("target")

        if position is not None and (
            abs(float(position[0]) - target.x) > POSITION_TOLERANCE
            or abs(float(position[1]) - target.y) > POSITION_TOLERANCE
        ):
            raise ValueError(
                f"The PSF from a file was made for the target position {position}, "
                f"and the target is at ({target.x}, {target.y}). Make the PSF "
                "again at this target."
            )

        if position is None:
            warnings.append(PSF_SCALE_BINDING_WARNING)

            return BOUND_BY_SCALE, warnings

        return BOUND_BY_SCALE_AND_TARGET, warnings

    inputs = record.get("inputs", {})

    if inputs.get("image") == array_sha256(opened.pixels) and inputs.get(
        "labels"
    ) == array_sha256(segments):
        return BOUND_BY_IDENTITY, warnings

    warnings.append(PSF_BINDING_WARNING)

    return BOUND_BY_SCRIPT, warnings


def load_fit_inputs(
    config: Any, *, project_root: str | Path, store: ProductStore | None = None
) -> FitInputs:
    """Read the inputs of a fit from the products of the preparation.

    Every product is read by the store, which checks every byte; the image is
    opened again from the ``data`` section and the target resolved again, and
    both must give the identities stored; the records must name the same
    upstream products; every key of the configuration must agree with the
    products (:data:`AGREEMENT`); the PSF from a file must be that of the
    pixel scale of the image and, when it records one, of the target position,
    and one that records none is read with a warning; a noise product that
    makes the widths of the large-scale sky field mandatory must hold the
    accepted calibration of the field-separated kernel, which they take.

    Parameters
    ----------
    config : Mapping or PreparationSettings
        The configuration of the fit, or its preparation settings.
    project_root : str or pathlib.Path
        The folder of the project.
    store : ProductStore, optional
        The store; by default :func:`preparation_store`.

    Returns
    -------
    FitInputs
        The inputs of the fit.

    Raises
    ------
    FileNotFoundError
        If a product, the image or the project folder is missing.
    ValueError
        If the products are corrupt, of another version, do not belong
        together, disagree with the configuration, or make the widths of the
        large-scale sky field mandatory without the calibration they take.
    """
    settings = _settings(config)
    root = _project_root(project_root)

    if store is None:
        store = preparation_store(settings, project_root=root)

    products = {stage: _load(store, stage) for stage in FIT_STAGES}
    named_curated = products[FITTING_MASK_STAGE].record.get("curated_mask")

    if named_curated is not None:
        products[CURATED_STAGE] = _load(store, CURATED_STAGE)

    if store.stage_dir(PSF_CHECK_STAGE).exists():
        products[PSF_CHECK_STAGE] = _load(store, PSF_CHECK_STAGE)

    manifests = {stage: _manifest_digest(store, stage) for stage in products}
    opened = open_observation(settings, project_root=root)

    if opened.identity != products[OPENING_STAGE].identity:
        raise ValueError(
            "The image opened from the data section of the configuration is not "
            "the image of the products: its file, HDU, working region, declared "
            "calibration or declared pixel scale differ (data.image_path, "
            "data.hdu, data.region, data.calibration, data.pixel_scale). State "
            "them as the preparation used them, or prepare the image again."
        )

    target = resolve_target(opened, settings.get("data.target_position"))

    if target.identity != products[TARGET_STAGE].identity:
        raise ValueError(
            "The target position of the configuration (data.target_position) is "
            "not the target of the products. State it as the preparation used "
            "it, or prepare the image again."
        )

    _check_chain(products)
    _agreement(settings, products)

    if CURATED_STAGE in products:
        curated = curated_from_settings(settings, opened, project_root=root)

        if curated is None or curated.identity != products[CURATED_STAGE].identity:
            raise ValueError(
                "The curated mask of the configuration (data.mask_path) is not the "
                "curated mask of the products. State it as the preparation used "
                "it, or prepare the image again."
            )

    warnings: list[str] = []
    psf_check = None

    if PSF_CHECK_STAGE in products:
        try:
            _checked_psf_identity(products[PSF_CHECK_STAGE], products[PSF_STAGE])
        except ValueError as error:
            warnings.append(f"{error} The check in the store was not read.")
            del products[PSF_CHECK_STAGE]
            del manifests[PSF_CHECK_STAGE]
        else:
            psf_check = products[PSF_CHECK_STAGE].record

    cutout = products[CUTOUT_STAGE]
    mask_product = products[FITTING_MASK_STAGE]
    bounds = dict(_record_value(cutout.record, ("cutout", "bounds"), CUTOUT_STAGE))
    origin = _record_value(cutout.record, ("origin",), CUTOUT_STAGE)
    mask_bounds = _record_value(
        mask_product.record, ("cutout", "bounds"), FITTING_MASK_STAGE
    )

    if dict(mask_bounds) != bounds:
        raise ValueError(
            f"The fitting mask lies on {dict(mask_bounds)}, the cutout on "
            f"{bounds}. Prepare the image again."
        )

    mask = rebuild_fitting_mask(mask_product)

    if not np.array_equal(mask, mask_product.images["fitting_mask"] == 1):
        raise ValueError(
            "The fitting mask rebuilt from its components is not the image it "
            "stored. Prepare the image again."
        )

    rows = slice(bounds["ymin"] - origin["y"], bounds["ymax"] - origin["y"])
    columns = slice(bounds["xmin"] - origin["x"], bounds["xmax"] - origin["x"])
    sky_record = products[SKY_STAGE].record
    level = float(_record_value(sky_record, ("final", "level"), SKY_STAGE))
    scale = float(_record_value(sky_record, ("final", "scale"), SKY_STAGE))
    data = opened.pixels[rows, columns] - level

    if data.shape != mask.shape:
        raise ValueError(
            f"The cutout of the image has the shape {data.shape}, the fitting "
            f"mask {mask.shape}. Prepare the image again."
        )

    if not np.all(np.isfinite(data[~mask])):
        raise ValueError(
            "A pixel of the support of the likelihood is not finite; the fitting "
            "mask must exclude it. Prepare the image again."
        )

    segment = np.asarray(mask_product.arrays["target_segment"], dtype=bool)

    if segment.shape != mask.shape:
        raise ValueError("The target segment does not lie on the cutout.")

    selection = _record_value(cutout.record, ("target_segment",), CUTOUT_STAGE)
    peak = selection.get("segment", {}).get("peak")

    if peak is None:
        raise ValueError(
            "The target segment has no brightest pixel, so its centre cannot be "
            "checked against the priors of the centre. Prepare the image again."
        )

    # The brightest pixel of the target segment in the smoothed image of the
    # detection marks the centre of the galaxy within a pixel or two, which is
    # all the check of the priors of the centre, a window of several pixels
    # about the target position, needs.
    centre = (
        float(peak["x"]) - bounds["xmin"],
        float(peak["y"]) - bounds["ymin"],
    )
    references = {
        "target_x": float(target.x) - bounds["xmin"],
        "target_y": float(target.y) - bounds["ymin"],
    }
    box = _record_value(sky_record, ("box",), SKY_STAGE)
    square = opened.pixels[
        box["rows"][0] : box["rows"][1], box["columns"][0] : box["columns"][1]
    ]
    region = np.asarray(products[SKY_STAGE].arrays["sky_region"], dtype=bool)

    if region.shape != square.shape:
        raise ValueError(
            "The sky region of the sky product does not lie on the square that "
            "its record names. Prepare the image again."
        )

    noise_product = products[NOISE_STAGE]
    kernel_record = _record_value(noise_product.record, ("kernel",), NOISE_STAGE)
    estimator = str(_record_value(kernel_record, ("estimator",), NOISE_STAGE))
    kernel = np.asarray(noise_product.arrays["kernel"], dtype=float)

    if not np.array_equal(kernel, noise_product.arrays.get(f"kernel_{estimator}")):
        raise ValueError(
            f"The kernel of the noise product is not its {estimator} kernel. "
            "Prepare the image again."
        )

    mandatory = bool(
        _record_value(kernel_record, ("field_widths_mandatory",), NOISE_STAGE)
    )

    if mandatory != (estimator == "field_separated"):
        raise ValueError(
            "The noise product makes the widths of the large-scale sky field "
            f"{'mandatory' if mandatory else 'optional'} with the {estimator} "
            "kernel. Prepare the image again."
        )

    calibrations = noise_product.record.get("calibrations")
    calibration = (
        calibrations.get("field_separated")
        if isinstance(calibrations, Mapping)
        else None
    )
    status = calibration.get("status") if isinstance(calibration, Mapping) else None
    metadata = calibration.get("metadata") if isinstance(calibration, Mapping) else None
    field_calibration = (
        dict(metadata)
        if status == "accepted" and isinstance(metadata, Mapping)
        else None
    )

    if mandatory and field_calibration is None:
        raise ValueError(
            "The noise product makes the widths of the large-scale sky field "
            "mandatory, and it holds no accepted calibration of the "
            "field-separated kernel, which those widths take (its status: "
            f"{status!r}). The noise stage never makes such a product, since it "
            "stops when the kernel that its rule needs was rejected. Run the "
            "noise stage again (measure_noise) and save its product with "
            "save_preparation."
        )

    used = _record_value(
        noise_product.record, ("calibrations", estimator, "metadata"), NOISE_STAGE
    )
    order = _record_value(noise_product.record, ("order", "chosen"), NOISE_STAGE)
    order_record = _record_value(noise_product.record, ("order",), NOISE_STAGE)
    tried = order_record.get("orders")
    gain_record = products[GAIN_STAGE].record
    gain = {
        "value": gain_record.get("value"),
        "state": gain_record.get("state"),
        "route": gain_record.get("route"),
        "sigma": gain_record.get("sigma"),
        "identity": products[GAIN_STAGE].identity,
    }

    if gain["state"] in SETTLED_STATES:
        value = gain["value"]

        if not isinstance(value, (int, float)) or not (
            math.isfinite(value) and value > 0.0
        ):
            raise ValueError(
                f"The gain product is {gain['state']!r} without a positive gain. "
                "Prepare the image again."
            )
    elif gain["state"] == "absent":
        if gain["value"] is not None:
            raise ValueError(
                "The gain product finds the source variance absent and "
                "still holds a gain. Prepare the image again."
            )
    else:
        raise ValueError(
            f"The gain product is in the state {gain['state']!r}, which holds no "
            "decision. Settle the gain, with a declaration if no route votes."
        )

    image_psf = psf_from_product(products[PSF_STAGE])
    segments = products[CUTOUT_STAGE].images["segments"]
    binding, binding_warnings = _psf_binding(image_psf, opened, segments, target)
    warnings.extend(binding_warnings)

    for stage in FIT_STAGES:
        stage_warnings = products[stage].record.get("warnings")

        if isinstance(stage_warnings, list):
            warnings.extend(str(item) for item in stage_warnings)

    warnings.extend(image_psf.warnings)
    identities = {stage: product.identity for stage, product in products.items()}
    versions = {stage: product.version for stage, product in products.items()}
    namespace = preparation_namespace(settings, project_root=root)
    file_record = _record_value(
        products[OPENING_STAGE].record, ("file",), OPENING_STAGE
    )
    provenance = {
        "kind": PREPARATION_KIND,
        "store": _path_record(store.root, root),
        "namespace": _path_record(namespace, root),
        "products": {
            stage: {
                "version": versions[stage],
                "identity": identities[stage],
                "manifest_sha256": manifests[stage],
            }
            for stage in products
        },
        "opening": {
            "file": {
                "path": file_record.get("path"),
                "sha256": file_record.get("sha256"),
                "inside_project": file_record.get("inside_project"),
            },
            "hdu": products[OPENING_STAGE].record.get("hdu"),
            "region": products[OPENING_STAGE].record.get("region"),
            "pixel_scale": opened.pixel_scale.as_dict(),
            "reading": products[OPENING_STAGE].record.get("reading"),
        },
        "cutout": {"bounds": bounds, "origin": dict(origin)},
        "sky": {
            "level": level,
            "scale": scale,
            "gradient": list(
                _record_value(sky_record, ("final", "gradient"), SKY_STAGE)
            ),
        },
        "noise": {
            "estimator": estimator,
            "trigger": list(kernel_record.get("trigger", [])),
            "field_widths_mandatory": mandatory,
            "kernel_sum": kernel_record.get("kernel_sum"),
            "kernel_sum_sd": _kernel_sum_sd(noise_product.record, estimator),
            "vecchia_order_chosen": int(order),
            "vecchia_orders_tried": (
                {str(key): _order_summary(entry) for key, entry in tried.items()}
                if isinstance(tried, Mapping)
                else {}
            ),
        },
        "gain": dict(gain),
        "psf": {
            "route": image_psf.route,
            "width": image_psf.width,
            "identity": image_psf.identity,
            "domain": image_psf.record.get("domain"),
            "flux_convention": image_psf.record.get("flux_convention"),
            "bound": binding,
        },
        "psf_check": (
            None
            if psf_check is None
            else {
                "identity": identities[PSF_CHECK_STAGE],
                "decision": psf_check.get("decision"),
                "modes": {
                    name: mode.get("state")
                    for name, mode in psf_check.get("modes", {}).items()
                    if isinstance(mode, Mapping)
                },
            }
        ),
        "fixed_inputs": (
            "The sky level and scale, the correlation kernel and the effective "
            "gain are fixed inputs of the likelihood: they are never fitted, and "
            "their uncertainty, which the records give, is not propagated."
        ),
        "warnings": list(warnings),
    }

    return FitInputs(
        data=_read_only(data),
        fitting_mask=_read_only(mask),
        noise=_read_only(np.full(mask.shape, scale)),
        correlation_kernel=_read_only(kernel),
        psf=as_empirical_psf(image_psf),
        image_psf=image_psf,
        references=MappingProxyType(references),
        centre=centre,
        target_segment=_read_only(segment),
        cutout_bounds=MappingProxyType(bounds),
        pixel_scale=opened.pixel_scale.value,
        sky_level=level,
        sky_scale=scale,
        sky_square=_read_only(square),
        sky_region=_read_only(region),
        estimator=estimator,
        field_widths_mandatory=mandatory,
        field_calibration=(
            None if field_calibration is None else MappingProxyType(field_calibration)
        ),
        kernel_calibration=MappingProxyType(dict(used)),
        vecchia_order_chosen=int(order),
        vecchia_order_record=_read_only_record(order_record),
        gain=MappingProxyType(gain),
        identities=MappingProxyType(identities),
        manifests=MappingProxyType(manifests),
        versions=MappingProxyType(versions),
        warnings=tuple(warnings),
        provenance=MappingProxyType(provenance),
    )


# --- The likelihood ----------------------------------------------------------


def fit_vecchia_order(inputs: FitInputs) -> int:
    """Return the order of the nearest-neighbour factorization of the fit.

    It is the order that the noise stage chose, once the record of the order,
    :attr:`FitInputs.vecchia_order_record`, passes the rule of the stage
    again and shows that order to be the first that passes. The checks use
    the constants of :mod:`baymorph.preparation.noise`, never the values that
    the record holds, such as its tolerance or its share, and they derive
    every verdict from the numbers of the record, never from the verdicts
    that it states: the order is one of
    :data:`~baymorph.preparation.noise.VECCHIA_ORDERS` and the order that the
    record chose; the record holds its entry among the orders tried; every
    calibration factor of the templates on the kernel at that order lies
    within ``[1 / VECCHIA_TOLERANCE, VECCHIA_TOLERANCE]``, both bounds
    included, read from the factors of the entry and not from the smallest,
    the largest or the verdict that it states; the share of the accepted
    replica kernels on which the order passes is at least
    :data:`~baymorph.preparation.noise.ORDER_SHARE`, derived from the largest
    factor of each replica kernel, a finite number, or None for a kernel not
    accepted, and not read from the share that the entry states, over
    accepted kernels that are at least
    :data:`~baymorph.preparation.noise.ORDER_ACCEPTED_SHARE` of them; and the
    record holds an entry for every order that the stage tries before that
    one, which fails the same rule, by a factor on the kernel outside the
    bounds or, with every factor inside, by a share below ``ORDER_SHARE``
    over enough accepted kernels, both derived in the same way.

    Parameters
    ----------
    inputs : FitInputs
        The inputs of the fit, from :func:`load_fit_inputs`.

    Returns
    -------
    int
        The order.

    Raises
    ------
    TypeError
        If ``inputs`` is not :class:`FitInputs`.
    ValueError
        If the record of the order fails a check: the message gives the order
        and the numbers that fail.
    """
    if not isinstance(inputs, FitInputs):
        raise TypeError("inputs must be FitInputs, from load_fit_inputs.")

    order = inputs.vecchia_order_chosen
    record = inputs.vecchia_order_record
    remedy = (
        "Run the noise stage again (measure_noise) and save its product with "
        "save_preparation."
    )

    if order not in VECCHIA_ORDERS:
        raise ValueError(
            f"The noise product chose the Vecchia order {order!r}, which is not "
            "one of the orders that the noise stage tries, "
            f"{list(VECCHIA_ORDERS)}. {remedy}"
        )

    try:
        recorded = int(record["chosen"])
    except (KeyError, TypeError, ValueError):
        recorded = None

    if recorded != order:
        raise ValueError(
            f"The inputs of the fit name the Vecchia order {order}, and the record "
            f"of the noise product names {record.get('chosen')!r} as the order it "
            f"chose. {remedy}"
        )

    tried = record.get("orders")
    entry = tried.get(str(order)) if isinstance(tried, Mapping) else None

    if not isinstance(entry, Mapping):
        raise ValueError(
            f"The noise product chose the Vecchia order {order}, and its record "
            "holds no entry for that order among the orders it tried, so the "
            f"factors of the order cannot be checked. {remedy}"
        )

    factors = _template_factors(entry)

    if factors is None:
        raise ValueError(
            f"The entry of the Vecchia order {order} in the record of the noise "
            "product does not hold the calibration factors of the templates as "
            f"finite numbers: {entry.get('factors')!r}. {remedy}"
        )

    lower = 1.0 / VECCHIA_TOLERANCE
    outside = [
        f"{name} {value!r}"
        for name, value in factors.items()
        if not lower <= value <= VECCHIA_TOLERANCE
    ]

    if outside:
        raise ValueError(
            f"At the Vecchia order {order} that the noise product chose, every "
            "calibration factor of the templates on the kernel must lie within "
            f"[1/{VECCHIA_TOLERANCE:g}, {VECCHIA_TOLERANCE:g}]; outside it: "
            f"{', '.join(outside)}. A factor above the upper bound means that the "
            "fit would report widths narrower than the true ones, and one below "
            f"the lower bound wider. {remedy}"
        )

    counts = _replica_counts(entry)

    if counts is None:
        raise ValueError(
            f"At the Vecchia order {order} that the noise product chose, the record "
            "does not hold the largest factor of each replica kernel as a finite "
            "number, or None for a kernel not accepted: "
            f"{entry.get('replica_largest')!r}. {remedy}"
        )

    kernels, accepted, passed = counts

    if accepted == 0 or accepted < ORDER_ACCEPTED_SHARE * kernels:
        raise ValueError(
            f"At the Vecchia order {order} that the noise product chose, the "
            f"accepted replica kernels are {accepted} of {kernels}, below the "
            f"{ORDER_ACCEPTED_SHARE:.0%} on which the noise stage judges an order. "
            f"{remedy}"
        )

    if passed / accepted < ORDER_SHARE:
        raise ValueError(
            f"At the Vecchia order {order} that the noise product chose, the "
            f"largest factor is at most {VECCHIA_TOLERANCE:g} on {passed} of the "
            f"{accepted} accepted replica kernels, a share of "
            f"{passed / accepted:.4g}, below {ORDER_SHARE:g}; the share is "
            "counted from the largest factors of the replica kernels, whatever "
            f"share the record states ({entry.get('replica_share')!r}). {remedy}"
        )

    for earlier in VECCHIA_ORDERS[: VECCHIA_ORDERS.index(order)]:
        refusal = _earlier_order_refusal(tried, earlier, order)

        if refusal is not None:
            raise ValueError(f"{refusal} {remedy}")

    return int(order)


def field_calibration(inputs: FitInputs) -> CorrelatedGaussianNoiseCalibration:
    """Return the calibration of the field-separated kernel of the fit.

    It is the calibration that the widths of the large-scale sky field take:
    the kernel of the fit, with the metadata that the field-separated
    estimator recorded in the noise product.

    Raises
    ------
    ValueError
        If the kernel of the fit is not the field-separated one, or the noise
        product holds no accepted calibration of it.
    """
    if inputs.estimator != "field_separated":
        raise ValueError(
            f"The fit uses the {inputs.estimator} kernel: the widths of the "
            "large-scale sky field hold only for the field-separated kernel."
        )

    if inputs.field_calibration is None:
        raise ValueError(
            "The fit uses the field-separated kernel, and the noise product holds "
            "no accepted calibration of it, which the widths of the large-scale "
            "sky field take. Run the noise stage again (measure_noise) and save "
            "its product with save_preparation."
        )

    return CorrelatedGaussianNoiseCalibration(
        correlation_kernel=np.array(inputs.correlation_kernel, copy=True),
        metadata=json.loads(json.dumps(dict(inputs.field_calibration))),
    )


def _checked_likelihood(likelihood: Any) -> dict[str, Any]:
    """Return the ``fit.likelihood`` section that a fit of these products takes.

    A key left out takes its default, as the configuration resolves it: the
    normalized correlated Gaussian with the nearest-neighbour factorization.
    The order of the factorization is passed on to :func:`fit_likelihood`,
    which refuses it.
    """
    if likelihood is None:
        likelihood = {}

    if isinstance(likelihood, str):
        likelihood = {"type": likelihood}

    if not isinstance(likelihood, Mapping):
        raise TypeError("fit.likelihood must be a mapping.")

    options = dict(likelihood)

    if "effective_gain" in options:
        raise ValueError(
            "fit.likelihood.effective_gain is not read here: the gain stage "
            "decides the gain. Declare it to the gain stage, "
            'measure_gain(..., declaration={"gain": value, "reason": "..."}), '
            "and leave it out of the configuration."
        )

    unknown = sorted(set(options) - set(FIT_LIKELIHOOD_KEYS))

    if unknown:
        raise ValueError(
            f"fit.likelihood holds {unknown}, which a fit of the products of the "
            "preparation does not read: the noise and its correlation come from "
            f"the noise product. Accepted keys: {list(FIT_LIKELIHOOD_KEYS)}."
        )

    if str(options.get("type", "correlated_gaussian")) != "correlated_gaussian":
        raise ValueError(
            "A fit of the products of the preparation uses the correlated "
            "Gaussian likelihood: fit.likelihood.type must be correlated_gaussian."
        )

    if options.get("include_normalization", True) is not True:
        raise ValueError(
            "fit.likelihood.include_normalization must be true: every fit needs "
            "the complete normalization of its likelihood."
        )

    factorization = options.get("factorization") or {"type": "nearest_neighbor"}

    if not isinstance(factorization, Mapping):
        raise TypeError("fit.likelihood.factorization must be a mapping.")

    unknown = sorted(set(factorization) - {"type", "max_neighbors"})

    if unknown or factorization.get("type", "nearest_neighbor") != "nearest_neighbor":
        raise ValueError(
            "fit.likelihood.factorization holds only type: nearest_neighbor, or "
            "is left out: the order of the factorization is the one that the "
            "noise stage chose, and its other options are fixed; got "
            f"{dict(factorization)}."
        )

    return {
        "type": "correlated_gaussian",
        "include_normalization": True,
        "factorization": {"type": "nearest_neighbor", **dict(factorization)},
    }


def fit_likelihood(
    inputs: FitInputs, likelihood: Any = None
) -> tuple[dict[str, Any], RealFitLikelihoodState]:
    """Return the likelihood section and the fixed inputs of the likelihood.

    The likelihood is the correlated Gaussian of the noise model, normalized,
    through its nearest-neighbour factorization of the order that the noise
    stage chose, once :func:`fit_vecchia_order` has checked it, built here
    from the kernel and the fitting mask. The order is never configured: the
    configuration states no ``max_neighbors``, and the section returned
    carries the order, which the likelihood checks against the
    factorization. The effective gain of the gain stage is handed to the
    likelihood as a declared gain, or as absent; the record of the gain stage
    is kept beside it as its origin.

    Parameters
    ----------
    inputs : FitInputs
        The inputs of the fit.
    likelihood : Mapping or None
        The ``fit.likelihood`` section as the configuration states it, with
        the keys ``type``, ``include_normalization`` and ``factorization``
        only; the factorization holds its ``type`` alone.

    Returns
    -------
    tuple
        The likelihood section that the likelihood factory takes, with the
        order of its factorization, ``max_neighbors``, and its
        ``effective_gain`` entry; and the :class:`RealFitLikelihoodState`,
        whose metadata give the order used, ``vecchia_max_neighbors``, the
        order chosen, ``vecchia_order_chosen``, and at that order the smallest
        and the largest calibration factor of the templates on the kernel and
        the share of the accepted replica kernels on which it passes,
        ``vecchia_order_factors``.

    Raises
    ------
    ValueError
        If the section asks for anything but the normalized correlated
        Gaussian with the nearest-neighbour factorization, states the order of
        the factorization or declares the gain, or the record of the order
        fails a check of :func:`fit_vecchia_order`.
    """
    if not isinstance(inputs, FitInputs):
        raise TypeError("inputs must be FitInputs, from load_fit_inputs.")

    section = _checked_likelihood(likelihood)
    order = fit_vecchia_order(inputs)

    if "max_neighbors" in section["factorization"]:
        raise ValueError(
            "fit.likelihood.factorization.max_neighbors is "
            f"{section['factorization']['max_neighbors']!r}, but a fit of the "
            "products of the preparation builds the order that the noise stage "
            f"chose, {order}: leave the key out."
        )

    section["factorization"]["max_neighbors"] = order
    gain = inputs.gain

    if gain["state"] == "absent":
        effective = EffectiveGain(
            source="absent", value=None, sky_level=None, sky_scale=inputs.sky_scale
        )
        section["effective_gain"] = {"source": "absent"}
    else:
        effective = EffectiveGain(
            source="declared",
            value=float(gain["value"]),
            sky_level=None,
            sky_scale=inputs.sky_scale,
        )
        section["effective_gain"] = {"source": "declared", "gain": float(gain["value"])}

    factorization: VecchiaFactorization = build_vecchia_factorization(
        inputs.fitting_mask,
        inputs.correlation_kernel,
        max_neighbors=order,
        min_conditional_variance=DEFAULT_MIN_CONDITIONAL_VARIANCE,
    )
    chosen = inputs.vecchia_order_chosen
    entry = inputs.vecchia_order_record["orders"][str(order)]
    metadata = {
        "type": "correlated_gaussian",
        "factorization": "nearest_neighbor_conditional_gaussian",
        "approximate_likelihood": True,
        "correlation_estimator": inputs.kernel_calibration.get("estimator"),
        "correlation_estimator_label": inputs.estimator,
        "correlation_model": inputs.kernel_calibration.get("correlation_model"),
        "marginal_model": (
            "prepared_sky_scale"
            if effective.value is None
            else "prepared_sky_scale_with_source_variance"
        ),
        "effective_gain": effective.metadata(),
        "effective_gain_origin": {
            "stage": GAIN_STAGE,
            "state": gain["state"],
            "route": gain["route"],
            "sigma": gain["sigma"],
            "identity": gain["identity"],
        },
        "max_lag": int(inputs.correlation_kernel.shape[0] // 2),
        "vecchia_max_neighbors": int(factorization.max_neighbors),
        "vecchia_order_chosen": int(chosen),
        "vecchia_order_factors": _order_summary(entry),
        "vecchia_factorization_valid_mask_sha256": factorization.valid_mask_sha256,
        "vecchia_factorization_kernel_sha256": factorization.correlation_kernel_sha256,
        "vecchia_valid_pixels": int(factorization.n_valid_pixels),
        "vecchia_correlation_logdet": float(factorization.correlation_logdet),
        "noise_identity": inputs.identities[NOISE_STAGE],
        "gain_identity": inputs.identities[GAIN_STAGE],
        "normalization_complete": True,
        "evidence_scope": "approximate_absolute",
        "normalization_reason": (
            "complete normalized nearest-neighbour approximate correlated "
            "Gaussian likelihood"
        ),
        "fit_statistic": "nearest_neighbor_innovation_quadratic",
        "residual_diagnostic": "marginal_standardized",
    }
    state = RealFitLikelihoodState(
        likelihood_type="correlated_gaussian",
        noise=inputs.noise,
        correlation_kernel=inputs.correlation_kernel,
        vecchia_factorization=factorization,
        metadata=metadata,
        effective_gain=effective,
    )

    return section, state


__all__ = [
    "AGREEMENT",
    "FIT_STAGES",
    "FitInputs",
    "PREPARATION_KIND",
    "STAGE_VERSIONS",
    "field_calibration",
    "fit_likelihood",
    "fit_vecchia_order",
    "load_fit_inputs",
    "preparation_namespace",
    "preparation_store",
    "save_preparation",
]
