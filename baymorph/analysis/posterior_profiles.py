"""Posterior radial-profile summaries for model-agnostic fit results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from baymorph.analysis.radial_profiles import (
    elliptical_annulus_indices,
    radial_profile_from_annuli,
)


@dataclass(frozen=True)
class ProfileBand:
    """Percentile bands for one radial profile."""

    p16: np.ndarray
    p50: np.ndarray
    p84: np.ndarray


@dataclass(frozen=True)
class PosteriorProfileResult:
    """Posterior radial-profile summaries.

    ``residual`` is the band of the galaxy less a reference image, measured as
    the residual of the data is; None when no reference was given.
    """

    radius: np.ndarray
    total: ProfileBand
    components: dict[str, ProfileBand]
    residual: ProfileBand | None = None


def equal_weight_samples(posterior) -> np.ndarray:
    """Return the samples of equal weight of a posterior, one row per sample.

    Parameters
    ----------
    posterior : InferenceResult, PosteriorSamples, object or array-like
        A fit or its posterior, or any object with an ``equal_weight_samples``
        attribute. An array is read as samples that have equal weights already.

    Returns
    -------
    ndarray
        Samples with shape ``(n_samples, n_parameters)``.

    Raises
    ------
    TypeError
        If the object neither has ``equal_weight_samples`` nor is an array.
        The result of a sampler, for instance, holds weighted samples, whose
        percentiles would be wrong without the weights.
    ValueError
        If the samples are not a non-empty two-dimensional array of finite
        values.
    """
    nested = getattr(posterior, "posterior", None)

    if hasattr(nested, "equal_weight_samples"):
        posterior = nested.equal_weight_samples
    elif hasattr(posterior, "equal_weight_samples"):
        posterior = posterior.equal_weight_samples
    elif not (
        hasattr(posterior, "__array__") or isinstance(posterior, (list, tuple))
    ):
        raise TypeError(
            f"A {type(posterior).__name__} object does not give samples of equal "
            "weight, and the weights of its samples would be ignored. Pass an "
            "InferenceResult, a PosteriorSamples, an object with an "
            "equal_weight_samples attribute, or a two-dimensional array of "
            "samples of equal weight."
        )

    samples = np.asarray(
        posterior,
        dtype=float,
    )

    if samples.ndim != 2:
        raise ValueError(
            "posterior samples must be a two-dimensional array"
        )

    if samples.shape[0] == 0:
        raise ValueError(
            "posterior samples must not be empty"
        )

    if not np.all(
        np.isfinite(
            samples
        )
    ):
        raise ValueError(
            "posterior samples must contain only finite values"
        )

    return samples


def _select_sample_indices(
    n_samples: int,
    *,
    max_samples: int | None,
    random_state: int | np.random.Generator | None,
) -> np.ndarray:
    """Return posterior-sample indices used for profile estimation."""
    indices = np.arange(
        n_samples
    )

    if (
        max_samples is None
        or max_samples >= n_samples
    ):
        return indices

    if max_samples <= 0:
        raise ValueError(
            "max_samples must be positive when provided"
        )

    if isinstance(
        random_state,
        np.random.Generator,
    ):
        rng = random_state
    else:
        rng = np.random.default_rng(
            random_state
        )

    return np.sort(
        rng.choice(
            indices,
            size=max_samples,
            replace=False,
        )
    )


def _profile_band(
    profile_stack: np.ndarray,
) -> ProfileBand:
    """Return 16th, 50th, and 84th percentile profile bands.

    An annulus whose value is NaN in every sample, for instance one that holds
    no unmasked pixel, gets NaN in every band; the percentiles of the other
    annuli are those of :func:`numpy.nanpercentile`.
    """
    stack = np.asarray(
        profile_stack,
        dtype=float,
    )
    measured = ~np.all(
        np.isnan(stack),
        axis=0,
    )
    bands = np.full(
        (3, *stack.shape[1:]),
        np.nan,
    )

    if np.any(measured):
        bands[:, measured] = np.nanpercentile(
            stack[:, measured],
            [
                16.0,
                50.0,
                84.0,
            ],
            axis=0,
        )

    p16, p50, p84 = bands

    return ProfileBand(
        p16=p16,
        p50=p50,
        p84=p84,
    )


def compute_posterior_profile_bands(
    posterior,
    model_factory: Callable[[np.ndarray], object],
    image_shape: tuple[int, int],
    radii: np.ndarray,
    *,
    center_x: float,
    center_y: float,
    axis_ratio: float = 1.0,
    position_angle: float = 0.0,
    mask: np.ndarray | None = None,
    reference_image: np.ndarray | None = None,
    max_samples: int | None = 500,
    random_state: int | np.random.Generator | None = 0,
) -> PosteriorProfileResult:
    """Compute posterior percentile bands on fixed elliptical annuli.

    For every selected posterior sample, galaxy components are rendered
    individually and summed explicitly. Additive sky terms provided by model
    wrappers are therefore excluded.

    All posterior samples are measured on the same reference annuli defined
    by ``center_x``, ``center_y``, ``axis_ratio``, and ``position_angle``.
    This keeps the radial coordinate physically comparable between samples.

    Parameters
    ----------
    posterior : InferenceResult, PosteriorSamples, object or array-like
        The posterior, read by :func:`equal_weight_samples`: a fit, its
        posterior, any object with an ``equal_weight_samples`` attribute, or a
        two-dimensional array of samples of equal weight. Any other object is
        refused.
    model_factory : callable
        Callable accepting one posterior sample and returning a model exposing
        ``render_components``.
    image_shape : tuple of int
        Output image shape as ``(ny, nx)``.
    radii : ndarray
        Semi-major-axis radial-bin edges in pixels.
    center_x, center_y : float
        Detector-space centre of the reference annuli.
    axis_ratio : float, default=1
        Minor-to-major axis ratio of the fixed reference annuli.
    position_angle : float, default=0
        Counter-clockwise major-axis angle of the fixed reference annuli from
        the positive detector x-axis, in radians.
    mask : ndarray of bool, optional
        Pixels excluded from profile measurements.
    reference_image : ndarray, optional
        Galaxy of the best model, without its background. When given, it is
        subtracted from the galaxy of every sample, and the medians of the
        difference in the annuli give the band ``residual``.
    max_samples : int, optional
        Maximum number of posterior samples used for profile estimation.
    random_state : int or numpy.random.Generator, optional
        Random-number state used for reproducible posterior subsampling.

    Returns
    -------
    PosteriorProfileResult
        Posterior percentile bands for the total galaxy profile and each
        named component.
    """
    samples = equal_weight_samples(
        posterior
    )

    radii = np.asarray(
        radii,
        dtype=float,
    )

    sample_indices = _select_sample_indices(
        samples.shape[0],
        max_samples=max_samples,
        random_state=random_state,
    )

    radius = 0.5 * (
        radii[:-1]
        + radii[1:]
    )

    annulus_indices = elliptical_annulus_indices(
        image_shape,
        radii,
        center_x=center_x,
        center_y=center_y,
        axis_ratio=axis_ratio,
        position_angle=position_angle,
        mask=mask,
    )

    total_profiles = []
    residual_profiles = []
    component_profiles: dict[
        str,
        list[np.ndarray],
    ] = {}

    component_names: tuple[
        str,
        ...,
    ] | None = None

    for sample_index in sample_indices:
        model = model_factory(
            samples[
                sample_index
            ]
        )

        components = model.render_components(
            image_shape
        )

        if not components:
            raise ValueError(
                "model returned no components"
            )

        current_names = tuple(
            components
        )

        if component_names is None:
            component_names = current_names

            component_profiles = {
                name: []
                for name in component_names
            }

        elif current_names != component_names:
            raise ValueError(
                "model component names changed between posterior samples"
            )

        component_images = {
            name: np.asarray(
                image,
                dtype=float,
            )
            for name, image in components.items()
        }

        sample_component_profiles = {}

        for name, image in component_images.items():
            profile = radial_profile_from_annuli(
                image,
                image_shape=image_shape,
                annulus_indices=annulus_indices,
            )

            component_profiles[
                name
            ].append(
                profile
            )

            sample_component_profiles[
                name
            ] = profile

        if len(
            component_images
        ) == 1:
            total_image = next(iter(component_images.values()))
            total_profiles.append(
                next(
                    iter(
                        sample_component_profiles.values()
                    )
                )
            )
        else:
            total_image = np.zeros(
                image_shape,
                dtype=float,
            )

            for image in component_images.values():
                total_image += image

            total_profiles.append(
                radial_profile_from_annuli(
                    total_image,
                    image_shape=image_shape,
                    annulus_indices=annulus_indices,
                )
            )

        if reference_image is not None:
            residual_profiles.append(
                radial_profile_from_annuli(
                    total_image - reference_image,
                    image_shape=image_shape,
                    annulus_indices=annulus_indices,
                )
            )

    return PosteriorProfileResult(
        radius=radius,
        total=_profile_band(
            np.asarray(
                total_profiles,
                dtype=float,
            )
        ),
        components={
            name: _profile_band(
                np.asarray(
                    profiles,
                    dtype=float,
                )
            )
            for name, profiles in component_profiles.items()
        },
        residual=_profile_band(residual_profiles) if residual_profiles else None,
    )
