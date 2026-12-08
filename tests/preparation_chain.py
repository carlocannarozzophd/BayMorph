"""A chain of the stages of the new preparation, for the tests of the fit.

:func:`build_chain` runs the stages once on a synthetic image of an
exponential galaxy written to FITS, with a PSF from a file of a Gaussian, and
saves their products in the store of :data:`CONFIG`; the tests copy the
project it makes. The noise stage runs with its smallest number of simulated
skies, so the chain takes a few seconds.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from scipy.special import gammaincinv

from baymorph.preparation import fit_inputs as adapter
from baymorph.preparation.cutout import resolve_cutout
from baymorph.preparation.gain import measure_gain
from baymorph.preparation.masks import (
    excluded_pixels,
    fitting_mask,
    read_curated_mask,
)
from baymorph.preparation.noise import measure_noise
from baymorph.preparation.opening import forget_kept_headers, open_image
from baymorph.preparation.profile import Ellipse
from baymorph.preparation.psf import PSFFile, psf_from_file
from baymorph.preparation.sky import measure_sky
from baymorph.preparation.target import resolve_target

SHAPE = (401, 401)
"""Shape of the synthetic image."""

CENTRE = (200.3, 199.8)
"""The centre of the galaxy and the target position."""

PIXEL_SCALE = 0.2
"""The declared pixel scale, in arcsec per pixel."""

OVERSAMPLING = 3
"""Samples per pixel of the file of the PSF."""

CONFIG = {
    "object": {"name": "galaxy"},
    "data": {
        "image_path": "galaxy.fits",
        "pixel_scale": PIXEL_SCALE,
        "target_position": {"x": CENTRE[0], "y": CENTRE[1]},
    },
    "outputs": {"root": "runs"},
}
"""The configuration that describes the products of the chain."""

FIT = {
    "models": ["single_sersic"],
    "mode": "fast",
    "fast": {
        "draws": 400,
        "starts": 2,
        "scan": 64,
        "execution": {"processes": 1, "progress": False},
    },
    "priors": {
        "single_sersic": {
            "flux": {"type": "log_uniform", "lower": 100.0, "upper": 1.0e5},
            "re": {"type": "log_uniform", "lower": 0.5, "upper": 50.0},
            "n": {"type": "uniform", "lower": 0.5, "upper": 6.0},
            "q": {"type": "uniform", "lower": 0.25, "upper": 1.0},
            "theta": {"type": "uniform", "lower": "-pi/2", "upper": "pi/2"},
            "x0": {
                "type": "uniform",
                "lower": -3.0,
                "upper": 3.0,
                "relative_to": "target_x",
            },
            "y0": {
                "type": "uniform",
                "lower": -3.0,
                "upper": 3.0,
                "relative_to": "target_y",
            },
        }
    },
    "background": {
        "model": "constant",
        "priors": {
            "background_level": {"type": "uniform", "lower": -1.0, "upper": 1.0}
        },
    },
}
"""A fast fit of one model, small enough for the fast gate."""


def galaxy() -> np.ndarray:
    """Return an exponential galaxy on a sky of level 100 and unit noise."""
    radius, _ = Ellipse(x0=CENTRE[0], y0=CENTRE[1], q=0.8, theta=0.4).coordinates(SHAPE)
    b = gammaincinv(2.0, 0.5)
    light = 15.0 * np.exp(-b * (radius / 6.0 - 1.0))

    return 100.0 + light + np.random.default_rng(1).normal(0.0, 1.0, SHAPE)


def write_psf_file(folder: Path, psf_reference) -> Path:
    """Write the file of a Gaussian PSF of 2.5 px, three samples per pixel."""
    side = 2 * math.ceil(6.5 * OVERSAMPLING) + 1
    values = psf_reference.samples(
        psf_reference.gaussian(2.5),
        step=1.0 / OVERSAMPLING,
        size=side,
        shifts=[(0.0, 0.0)],
        aliases=0,
        period=64 * OVERSAMPLING,
    )[0]
    path = folder / "psf.fits"
    fits.PrimaryHDU(np.clip(values, 0.0, None)).writeto(path)

    return path


CURATED_BOX = (slice(226, 234), slice(168, 184))
"""The pixels that the curated mask of :func:`build_chain` excludes, rows and
columns of the whole image, 128 pixels inside the cutout of the chain, which
spans 165 to 236 on both axes."""


def write_curated_mask(root: Path, box=CURATED_BOX, name: str = "mask.fits") -> Path:
    """Write a curated mask of the whole image that excludes ``box``."""
    mask = np.zeros(SHAPE, dtype=np.uint8)
    mask[box] = 1
    path = root / name
    fits.PrimaryHDU(mask).writeto(path, overwrite=True)

    return path


def build_chain(
    root: Path, psf_reference, *, region=None, curated: bool = False
) -> SimpleNamespace:
    """Run the stages on the synthetic image in ``root`` and save their products.

    ``region`` is the ``data.region`` of the opening; ``curated`` adds the
    curated mask of :func:`write_curated_mask` as ``data.mask_path``. Returns
    the folder, the configuration that describes the products, the result of
    every stage and what the save did.
    """
    forget_kept_headers()
    config = {name: dict(section) for name, section in CONFIG.items()}
    fits.PrimaryHDU(galaxy().astype(np.float32)).writeto(root / "galaxy.fits")
    write_psf_file(root, psf_reference)
    opened = open_image(
        "galaxy.fits",
        project_root=root,
        pixel_scale=PIXEL_SCALE,
        region=region,
        target_position=CONFIG["data"]["target_position"],
    )
    curated_mask = None

    if region is not None:
        config["data"]["region"] = region

    if curated:
        write_curated_mask(root)
        config["data"]["mask_path"] = "mask.fits"
        curated_mask = read_curated_mask("mask.fits", opened, project_root=root)

    target = resolve_target(opened, CONFIG["data"]["target_position"])
    cutout = resolve_cutout(opened, target, mode="auto", curated=curated_mask)
    excluded = excluded_pixels(opened, cutout)
    sky = measure_sky(opened, cutout, excluded)
    mask = fitting_mask(cutout, excluded, sky, curated=curated_mask)
    noise = measure_noise(
        opened, cutout, excluded, sky, mask, replicas=39, order_replicas=1
    )
    gain = measure_gain(
        opened,
        cutout,
        excluded,
        sky,
        noise,
        declaration={"gain": 2.0, "reason": "the gain of the synthetic image"},
    )
    declarations = PSFFile(
        path="psf.fits",
        hdu=0,
        pixel_response="none",
        sampling="point",
        oversampling=OVERSAMPLING,
        normalisation="total",
        centre=None,
        rotation=0,
        flip=False,
        provenance={"model": "a Gaussian of 2.5 px", "maker": "the tests"},
        position=CENTRE,
        wings="file",
        pixel_scale=PIXEL_SCALE / OVERSAMPLING,
        pixel_scale_source="the tests",
        accept_outside_domain=True,
    )
    psf = psf_from_file(
        declarations,
        project_root=root,
        image_pixel_scale=PIXEL_SCALE,
        resampling="native",
        support=41,
        target_position=CENTRE,
    )
    stages = SimpleNamespace(
        opened=opened,
        target=target,
        cutout=cutout,
        excluded=excluded,
        sky=sky,
        mask=mask,
        noise=noise,
        gain=gain,
        psf=psf,
    )
    store = adapter.preparation_store(config, project_root=root)
    actions = adapter.save_preparation(store, **vars(stages), curated=curated_mask)
    forget_kept_headers()

    return SimpleNamespace(
        root=root, config=config, stages=stages, curated=curated_mask, actions=actions
    )
