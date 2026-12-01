"""The model screening excludes the pixels without data, as every other stage.

``SingleObservationModelAdvisor.screen_models`` passed the image to the
feature extraction with its pixels without data, so the areas of exact zeros
that a drizzled or rotated image holds outside its footprint entered the
border that gives the background and the noise, and every feature changed.
The screening now marks them with ``no_data_mask``, the rule of the
preparation, so zero corners give the features of NaN corners; the zeros of
an integer image stay data, as in the preparation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from baymorph.analysis.model_screening_features import (
    extract_model_screening_features,
)
from baymorph.pipeline.model_screening_advisor import SingleObservationModelAdvisor


class _Capture:
    """Classifier stand-in: the features are the result under test."""

    def screen(self, features):
        return None


def _galaxy() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.indices((120, 120), dtype=float)
    image = 100.0 + 400.0 * np.exp(-np.hypot(x - 60.0, y - 60.0) / 6.0)
    image += np.random.default_rng(3).normal(scale=3.0, size=image.shape)
    outside = np.abs(x - 60.0) + np.abs(y - 60.0) > 75.0

    return image, outside


def _screen(path: Path):
    return SingleObservationModelAdvisor(
        path, target_position="center"
    ).screen_models(_Capture(), psf_fwhm_pixels=3.0)


def test_zero_corners_give_the_features_of_nan_corners(tmp_path: Path) -> None:
    image, outside = _galaxy()
    features = {}

    for label, fill in (("zeros", 0.0), ("nan", np.nan)):
        filled = image.copy()
        filled[outside] = fill
        fits.writeto(tmp_path / f"{label}.fits", filled)
        features[label] = _screen(tmp_path / f"{label}.fits").features

    assert features["zeros"].names == features["nan"].names
    np.testing.assert_array_equal(features["zeros"].values, features["nan"].values)


def test_the_zeros_of_an_integer_image_stay_data(tmp_path: Path) -> None:
    image, outside = _galaxy()
    counts = np.round(image).astype(np.int32)
    counts[outside] = 0
    fits.writeto(tmp_path / "counts.fits", counts)

    screened = _screen(tmp_path / "counts.fits")
    direct = extract_model_screening_features(
        counts.astype(float),
        target_x=screened.target_x,
        target_y=screened.target_y,
        psf_fwhm=3.0,
    )

    np.testing.assert_array_equal(screened.features.values, direct.values)
