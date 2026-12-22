"""Radial-profile analysis utilities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

OUTSKIRTS_SHARE = 0.1
"""Share of the light of a model that its outskirts hold: the light beyond the
isophote of 90 per cent, as beyond the radius R90 of a round galaxy."""


@dataclass(frozen=True)
class RadialProfileStatistics:
    """Summary statistics measured in concentric elliptical annuli.

    Parameters
    ----------
    radius : ndarray
        Semi-major-axis radial-bin centres in pixels.
    median : ndarray
        Median pixel intensity in each annulus.
    mean : ndarray
        Mean pixel intensity in each annulus.
    p16, p84 : ndarray
        Sixteenth and eighty-fourth percentiles of the pixel intensities.
    n_pixels : ndarray
        Number of valid pixels contributing to each annulus.

    Notes
    -----
    The interval between ``p16`` and ``p84`` describes the pixel-value
    distribution within an annulus. It is not, in general, an uncertainty
    interval for the median estimator.
    """

    radius: np.ndarray
    median: np.ndarray
    mean: np.ndarray
    p16: np.ndarray
    p84: np.ndarray
    n_pixels: np.ndarray


@dataclass(frozen=True)
class RadialResidual:
    """Residual image measured in concentric elliptical annuli, with its errors.

    Parameters
    ----------
    median, mean : ndarray
        Median and mean of the residual pixels of each annulus.
    median_error, mean_error : ndarray
        Standard error of each of them, from the noise of the pixels.

    Notes
    -----
    Every value of an annulus without pixels is NaN.
    """

    median: np.ndarray
    mean: np.ndarray
    median_error: np.ndarray
    mean_error: np.ndarray


def _validate_axis_ratio(
    axis_ratio: float,
) -> float:
    """Validate and return an elliptical axis ratio."""
    axis_ratio = float(
        axis_ratio
    )

    if (
        not np.isfinite(
            axis_ratio
        )
        or axis_ratio <= 0.0
        or axis_ratio > 1.0
    ):
        raise ValueError(
            "axis_ratio must be finite and satisfy 0 < axis_ratio <= 1."
        )

    return axis_ratio


def _validate_radii(
    radii: np.ndarray,
) -> np.ndarray:
    """Validate and return semi-major-axis radial-bin edges as floats."""
    radii = np.asarray(
        radii,
        dtype=float,
    )

    if radii.ndim != 1:
        raise ValueError(
            "radii must be 1D."
        )

    if radii.size < 2:
        raise ValueError(
            "radii must contain at least two edges."
        )

    if not np.all(
        np.isfinite(
            radii
        )
    ):
        raise ValueError(
            "radii must contain only finite values."
        )

    if np.any(
        np.diff(
            radii
        )
        <= 0.0
    ):
        raise ValueError(
            "radii must be strictly increasing."
        )

    return radii


def outskirts_light(
    component_images: Mapping[str, np.ndarray],
) -> dict[str, float]:
    """Return the share of each component in the light of the outskirts.

    The outskirts are the faintest pixels of the whole model that together
    hold ``OUTSKIRTS_SHARE`` of its light on the image: those outside the
    isophote that holds the rest. An isophote needs no ellipse, so the
    outskirts are known before the ellipse of the annuli is chosen.

    Parameters
    ----------
    component_images : mapping of str to ndarray
        Image of each component of the model, all on one grid, without the
        background.

    Returns
    -------
    dict of str to float
        Share of each component. The shares add up to 1.

    Raises
    ------
    ValueError
        If the model has no light on the image.
    """
    images = {name: np.ravel(image) for name, image in component_images.items()}
    total = sum(images.values())
    faintest_first = np.argsort(total, kind="stable")
    light = np.cumsum(total[faintest_first])

    if not light[-1] > 0.0:
        raise ValueError(
            "The model has no light on the image, so it has no outskirts."
        )

    count = np.searchsorted(light, OUTSKIRTS_SHARE * light[-1]) + 1
    outskirts = faintest_first[:count]

    return {
        name: float(image[outskirts].sum() / total[outskirts].sum())
        for name, image in images.items()
    }


def elliptical_radius_map(
    shape: tuple[int, int],
    *,
    center_x: float,
    center_y: float,
    axis_ratio: float = 1.0,
    position_angle: float = 0.0,
) -> np.ndarray:
    """Return the semi-major-axis elliptical radius of every image pixel.

    Parameters
    ----------
    shape : tuple of int
        Image shape as ``(ny, nx)``.
    center_x, center_y : float
        Ellipse centre in detector pixel coordinates.
    axis_ratio : float, default=1
        Minor-to-major axis ratio ``q = b / a``.
    position_angle : float, default=0
        Counter-clockwise major-axis angle from the positive detector x-axis,
        in radians.

    Returns
    -------
    ndarray
        Elliptical radius map in pixels.

    Notes
    -----
    A constant-radius contour is an ellipse whose semi-major axis equals the
    returned radius and whose semi-minor axis is ``q`` times that radius.
    """
    if (
        len(
            shape
        )
        != 2
        or int(
            shape[0]
        )
        <= 0
        or int(
            shape[1]
        )
        <= 0
    ):
        raise ValueError(
            "shape must contain two positive dimensions."
        )

    center_x = float(
        center_x
    )
    center_y = float(
        center_y
    )
    position_angle = float(
        position_angle
    )
    axis_ratio = _validate_axis_ratio(
        axis_ratio
    )

    if not (
        np.isfinite(
            center_x
        )
        and np.isfinite(
            center_y
        )
    ):
        raise ValueError(
            "Ellipse centre coordinates must be finite."
        )

    if not np.isfinite(
        position_angle
    ):
        raise ValueError(
            "position_angle must be finite."
        )

    yy, xx = np.indices(
        shape,
        dtype=float,
    )

    dx = xx - center_x
    dy = yy - center_y

    cos_theta = np.cos(
        position_angle
    )
    sin_theta = np.sin(
        position_angle
    )

    major_coordinate = (
        dx * cos_theta
        + dy * sin_theta
    )

    minor_coordinate = (
        -dx * sin_theta
        + dy * cos_theta
    )

    return np.sqrt(
        major_coordinate**2
        + (
            minor_coordinate
            / axis_ratio
        )
        ** 2
    )


def elliptical_annulus_indices(
    shape: tuple[int, int],
    radii: np.ndarray,
    *,
    center_x: float,
    center_y: float,
    axis_ratio: float = 1.0,
    position_angle: float = 0.0,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    """Return the pixels of each concentric elliptical annulus.

    Parameters
    ----------
    shape : tuple of int
        Image shape as ``(ny, nx)``.
    radii : ndarray
        Semi-major-axis radial-bin edges in pixels, strictly increasing.
    center_x, center_y : float
        Ellipse centre in detector pixel coordinates.
    axis_ratio : float, default=1
        Minor-to-major axis ratio of the annuli.
    position_angle : float, default=0
        Counter-clockwise major-axis angle from the positive detector x-axis,
        in radians.
    mask : ndarray of bool, optional
        Pixels excluded from every annulus (``True`` = excluded).

    Returns
    -------
    tuple of ndarray
        One integer array per annulus, ``len(radii) - 1`` in total. Array
        ``i`` holds, in increasing order, the flat row-major indices into
        ``image.ravel()`` of the unmasked pixels of annulus ``i``.

    Notes
    -----
    The annuli are half-open, ``radii[i] <= r < radii[i + 1]``, where ``r``
    is the semi-major-axis radius returned by :func:`elliptical_radius_map`.
    Membership is purely geometric: it depends on the shape, the radii, the
    ellipse, and the mask, never on pixel values. Non-finite pixel values
    are dropped when the values of an annulus are extracted, not here, so
    the same indices serve every image on the same grid.
    """
    radii = _validate_radii(
        radii
    )

    radius_map = elliptical_radius_map(
        shape,
        center_x=center_x,
        center_y=center_y,
        axis_ratio=axis_ratio,
        position_angle=position_angle,
    )

    valid_geometry = np.ones(
        shape,
        dtype=bool,
    )

    if mask is not None:
        mask = np.asarray(
            mask,
            dtype=bool,
        )

        if mask.shape != shape:
            raise ValueError(
                "mask must have the same shape as image."
            )

        valid_geometry &= ~mask

    return tuple(
        np.flatnonzero(
            (
                valid_geometry
                & (
                    radius_map
                    >= radii[index]
                )
                & (
                    radius_map
                    < radii[index + 1]
                )
            ).ravel()
        )
        for index in range(
            radii.size - 1
        )
    )


def _finite_annulus_values(
    flat_image: np.ndarray,
    pixel_indices: np.ndarray,
) -> np.ndarray:
    """Return the finite values of one annulus in row-major order."""
    values = flat_image[
        pixel_indices
    ]

    return values[
        np.isfinite(
            values
        )
    ]


def radial_profile_from_annuli(
    image: np.ndarray,
    *,
    image_shape: tuple[int, int],
    annulus_indices: tuple[np.ndarray, ...],
) -> np.ndarray:
    """Return the median profile of an image on precomputed annuli.

    Parameters
    ----------
    image : ndarray
        Image on the grid of the annuli.
    image_shape : tuple of int
        Shape the annuli were computed for; ``image`` must have this shape.
    annulus_indices : tuple of ndarray
        Flat row-major pixel indices of each annulus, as returned by
        :func:`elliptical_annulus_indices`.

    Returns
    -------
    ndarray
        Median of the finite values in each annulus, or NaN for an annulus
        without finite values.
    """
    image = np.asarray(
        image,
        dtype=float,
    )

    if image.shape != image_shape:
        raise ValueError(
            "rendered image shape does not match image_shape."
        )

    flat_image = image.ravel()

    profile = np.full(
        len(
            annulus_indices
        ),
        np.nan,
        dtype=float,
    )

    for index, pixel_indices in enumerate(
        annulus_indices
    ):
        values = _finite_annulus_values(
            flat_image,
            pixel_indices,
        )

        if values.size:
            profile[
                index
            ] = np.median(
                values
            )

    return profile


def radial_profile_statistics_from_image(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radii: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    axis_ratio: float = 1.0,
    position_angle: float = 0.0,
) -> RadialProfileStatistics:
    """Measure pixel statistics in concentric elliptical annuli.

    Parameters
    ----------
    image : ndarray
        Input image.
    center_x, center_y : float
        Ellipse centre in detector pixel coordinates.
    radii : ndarray
        Semi-major-axis radial-bin edges in pixels.
    mask : ndarray of bool, optional
        Pixels excluded from the profile measurement.
    axis_ratio : float, default=1
        Minor-to-major axis ratio of the annuli.
    position_angle : float, default=0
        Counter-clockwise major-axis angle from the positive detector x-axis,
        in radians.

    Returns
    -------
    RadialProfileStatistics
        Median, mean, percentile range, and valid-pixel count in each annulus.
    """
    image = np.asarray(
        image,
        dtype=float,
    )

    radii = np.asarray(
        radii,
        dtype=float,
    )

    if image.ndim != 2:
        raise ValueError(
            "image must be 2D."
        )

    annulus_indices = elliptical_annulus_indices(
        image.shape,
        radii,
        center_x=center_x,
        center_y=center_y,
        axis_ratio=axis_ratio,
        position_angle=position_angle,
        mask=mask,
    )

    flat_image = image.ravel()

    n_bins = radii.size - 1

    median = np.full(
        n_bins,
        np.nan,
        dtype=float,
    )
    mean = np.full(
        n_bins,
        np.nan,
        dtype=float,
    )
    p16 = np.full(
        n_bins,
        np.nan,
        dtype=float,
    )
    p84 = np.full(
        n_bins,
        np.nan,
        dtype=float,
    )
    n_pixels = np.zeros(
        n_bins,
        dtype=int,
    )

    for index, pixel_indices in enumerate(
        annulus_indices
    ):
        values = _finite_annulus_values(
            flat_image,
            pixel_indices,
        )

        n_pixels[
            index
        ] = values.size

        if values.size == 0:
            continue

        median[
            index
        ] = np.median(
            values
        )

        mean[
            index
        ] = np.mean(
            values
        )

        p16[
            index
        ], p84[
            index
        ] = np.percentile(
            values,
            [
                16.0,
                84.0,
            ],
        )

    radius = 0.5 * (
        radii[:-1]
        + radii[1:]
    )

    return RadialProfileStatistics(
        radius=radius,
        median=median,
        mean=mean,
        p16=p16,
        p84=p84,
        n_pixels=n_pixels,
    )


def _sums_over_pairs(
    annuli: tuple[np.ndarray, ...],
    noise: np.ndarray,
    kernel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return two sums over the pairs of pixels of each annulus.

    The sum of ``arcsin(rho_ij)`` and that of ``s_i s_j rho_ij``, over the
    ordered pairs, each pixel with itself included.
    """
    margin = [(size // 2, size // 2) for size in kernel.shape]
    owner = np.full(noise.size, -1)

    for index, pixels in enumerate(annuli):
        owner[pixels] = index

    # The margin holds the pixels at every lag of the kernel, in no annulus.
    padded = np.pad(owner.reshape(noise.shape), margin, constant_values=-1)
    width = padded.shape[1]
    owner = padded.ravel()
    noise = np.pad(noise, margin).ravel()
    pixels = np.flatnonzero(owner >= 0)
    count = len(annuli)
    signs = np.zeros(count)
    products = np.zeros(count)

    # A lag and its opposite join the same pairs: half of the lags are read,
    # and count twice. The last one read is the lag zero.
    for index, rho in enumerate(kernel.ravel()[: kernel.size // 2 + 1]):
        rho = np.clip(rho, -1.0, 1.0)
        row, column = divmod(index, kernel.shape[1])
        lag = (row - margin[0][0]) * width + column - margin[1][0]
        times = 1.0 if lag == 0 else 2.0
        first = pixels[owner[pixels + lag] == owner[pixels]]
        pairs = np.bincount(owner[first], minlength=count)
        noises = noise[first] * noise[first + lag]
        signs += times * np.arcsin(rho) * pairs
        products += times * rho * np.bincount(owner[first], noises, minlength=count)

    return signs, products


def radial_residual_from_image(
    residual: np.ndarray,
    center_x: float,
    center_y: float,
    radii: np.ndarray,
    *,
    noise: np.ndarray,
    correlation_kernel: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    axis_ratio: float = 1.0,
    position_angle: float = 0.0,
) -> RadialResidual:
    """Measure a residual image in concentric elliptical annuli, with its errors.

    Parameters
    ----------
    residual : ndarray
        The data less the model.
    center_x, center_y : float
        Ellipse centre in detector pixel coordinates.
    radii : ndarray
        Semi-major-axis radial-bin edges in pixels.
    noise : ndarray
        Standard deviation of the noise of each pixel, positive.
    correlation_kernel : ndarray, optional
        Correlation of the noise of two pixels by their lag ``[dy, dx]``, with
        odd sides and the lag zero at the centre, symmetric about it. If None,
        the noise of the pixels is independent.
    mask : ndarray of bool, optional
        Pixels excluded from the measurement.
    axis_ratio : float, default=1
        Minor-to-major axis ratio of the annuli.
    position_angle : float, default=0
        Counter-clockwise major-axis angle from the positive detector x-axis,
        in radians.

    Returns
    -------
    RadialResidual
        Median and mean of each annulus, with their standard errors.

    Notes
    -----
    For Gaussian noise of standard deviation ``s_i`` and correlation
    ``rho_ij``, the variance of the mean of ``N`` pixels is the sum of
    ``s_i s_j rho_ij`` over their pairs divided by ``N**2``, and that of their
    median, for many pixels, the sum of ``arcsin(rho_ij)`` over the pairs
    divided by the square of the sum of ``1 / s_i``. For independent pixels of
    equal noise ``s`` they are ``s**2 / N`` and ``(pi / 2) s**2 / N``. The error
    of the median is up to a quarter too large in an annulus of a few pixels.
    """
    residual = np.asarray(residual, dtype=float)
    noise = np.asarray(noise, dtype=float)
    kernel = np.ones((1, 1))

    if correlation_kernel is not None:
        kernel = np.asarray(correlation_kernel, dtype=float)

    if noise.shape != residual.shape:
        raise ValueError("noise must have the same shape as the residual image.")

    if kernel.ndim != 2 or any(size % 2 == 0 for size in kernel.shape):
        raise ValueError("correlation_kernel must be 2D, with odd sides.")

    annuli = tuple(
        pixels[np.isfinite(residual.ravel()[pixels])]
        for pixels in elliptical_annulus_indices(
            residual.shape,
            radii,
            center_x=center_x,
            center_y=center_y,
            axis_ratio=axis_ratio,
            position_angle=position_angle,
            mask=mask,
        )
    )
    signs, products = _sums_over_pairs(annuli, noise, kernel)
    measured = np.full((4, len(annuli)), np.nan)

    for index, pixels in enumerate(annuli):
        if pixels.size:
            values = residual.ravel()[pixels]
            measured[:, index] = (
                np.median(values),
                np.mean(values),
                np.sqrt(signs[index]) / np.sum(1.0 / noise.ravel()[pixels]),
                np.sqrt(products[index]) / pixels.size,
            )

    return RadialResidual(*measured)


def radial_profile_from_image(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radii: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    axis_ratio: float = 1.0,
    position_angle: float = 0.0,
) -> np.ndarray:
    """Compute the median profile in concentric elliptical annuli.

    This compatibility interface returns only the median profile. Use
    :func:`radial_profile_statistics_from_image` when the mean, percentile
    range, or contributing-pixel count is also required.
    """
    return radial_profile_statistics_from_image(
        image,
        center_x=center_x,
        center_y=center_y,
        radii=radii,
        mask=mask,
        axis_ratio=axis_ratio,
        position_angle=position_angle,
    ).median


def radial_bins(
    max_radius,
    *,
    mode="fixed",
    dr=1.0,
    min_pixels=50,
    log_n_bins=40,
    axis_ratio=1.0,
):
    """Construct semi-major-axis radial-bin edges.

    Parameters
    ----------
    max_radius : float
        Maximum semi-major-axis radius in pixels.
    mode : {"fixed", "adaptive", "logarithmic"}, default="fixed"
        Radial-binning strategy.
    dr : float, default=1
        Minimum radial-bin width in pixels.
    min_pixels : int, default=50
        Approximate minimum number of pixels in a complete elliptical annulus
        for adaptive binning.
    log_n_bins : int, default=40
        Number of logarithmically spaced bins.
    axis_ratio : float, default=1
        Minor-to-major axis ratio used to estimate elliptical-annulus areas
        in adaptive binning.

    Returns
    -------
    ndarray
        Semi-major-axis radial-bin edges in pixels.
    """
    max_radius = float(
        max_radius
    )
    dr = float(
        dr
    )
    axis_ratio = _validate_axis_ratio(
        axis_ratio
    )

    if (
        not np.isfinite(
            max_radius
        )
        or max_radius <= 0.0
    ):
        raise ValueError(
            "max_radius must be finite and positive."
        )

    if (
        not np.isfinite(
            dr
        )
        or dr <= 0.0
    ):
        raise ValueError(
            "dr must be finite and positive."
        )

    if mode == "fixed":
        edges = np.arange(
            0.0,
            max_radius,
            dr,
            dtype=float,
        )

        return np.unique(
            np.concatenate(
                (
                    edges,
                    [
                        max_radius,
                    ],
                )
            )
        )

    if mode == "logarithmic":
        inner = max(
            dr,
            1.0,
        )

        if inner >= max_radius:
            return np.asarray(
                [
                    0.0,
                    max_radius,
                ],
                dtype=float,
            )

        bins = np.geomspace(
            inner,
            max_radius,
            int(
                log_n_bins
            ),
        )

        return np.unique(
            np.concatenate(
                (
                    [
                        0.0,
                    ],
                    bins,
                )
            )
        )

    if mode == "adaptive":
        edges = [
            0.0,
        ]
        radius = 0.0

        while radius < max_radius:
            circumference_scale = (
                2.0
                * np.pi
                * axis_ratio
                * max(
                    radius,
                    1.0,
                )
            )

            dr_current = max(
                dr,
                float(
                    min_pixels
                )
                / max(
                    circumference_scale,
                    1.0,
                ),
            )

            radius = min(
                radius
                + dr_current,
                max_radius,
            )

            edges.append(
                radius
            )

        return np.asarray(
            edges,
            dtype=float,
        )

    raise ValueError(
        "Unknown radial binning mode "
        f"'{mode}'. Expected one of "
        "'fixed', 'adaptive', or 'logarithmic'."
    )
