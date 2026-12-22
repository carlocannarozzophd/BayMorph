"""Radial-profile plotting utilities."""

from __future__ import annotations

from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np

from baymorph.plotting.style import (
    InnerLocator,
    computer_modern_text,
    style_axes,
)

COMPONENT_COLORS = ("#d62728", "#9467bd", "#bcbd22", "#009e73")
"""Colour of each component, by its place in the model: a component keeps its
colour from one figure to the next. They were chosen to stay apart for readers
with a colour-vision deficiency too."""


def _safe_log10(values):
    """Return base-10 logarithms with invalid values masked as NaN."""
    values = np.asarray(
        values,
        dtype=float,
    )

    logged = np.full_like(
        values,
        np.nan,
        dtype=float,
    )

    valid = (
        np.isfinite(
            values
        )
        & (
            values > 0.0
        )
    )

    logged[
        valid
    ] = np.log10(
        values[
            valid
        ]
    )

    return logged


def _profile_band_values(
    profile_band,
):
    """Return log-scaled p16, p50, and p84 arrays from a profile band."""
    return (
        _safe_log10(
            profile_band.p16
        ),
        _safe_log10(
            profile_band.p50
        ),
        _safe_log10(
            profile_band.p84
        ),
    )


def _same_radius_grid(
    radius_a,
    radius_b,
) -> bool:
    """Return True if two radius grids are compatible."""
    radius_a = np.asarray(
        radius_a,
        dtype=float,
    )
    radius_b = np.asarray(
        radius_b,
        dtype=float,
    )

    return (
        radius_a.shape
        == radius_b.shape
        and np.allclose(
            radius_a,
            radius_b,
            equal_nan=True,
        )
    )


def _style_radial_axis(
    ax,
):
    """Apply BayMorph radial-profile axis styling."""
    style_axes(
        ax
    )

    for spine in ax.spines.values():
        spine.set_linewidth(
            3
        )

    ax.tick_params(
        which="both",
        direction="out",
        top=False,
        right=False,
        width=3,
    )

    ax.tick_params(
        which="major",
        length=10,
        width=3,
    )

    ax.tick_params(
        which="minor",
        length=5,
        width=3,
    )

    ax.minorticks_on()


def _plot_residual_points(
    ax,
    radius,
    residual,
    limit,
    *,
    edge_color,
    **marker_style,
) -> bool:
    """Plot residual points, marking those beyond the axis range on its edge.

    Returns
    -------
    bool
        Whether any point lies beyond the range and was marked on the edge.
    """
    inside = (
        np.abs(
            residual
        )
        <= limit
    )

    ax.plot(
        radius[
            inside
        ],
        residual[
            inside
        ],
        linestyle="none",
        **marker_style,
    )

    clipped = False

    for sign, marker in (
        (
            1.0,
            "^",
        ),
        (
            -1.0,
            "v",
        ),
    ):
        beyond = (
            sign
            * residual
            > limit
        )

        if not np.any(
            beyond
        ):
            continue

        clipped = True

        ax.plot(
            radius[
                beyond
            ],
            np.full(
                int(
                    np.sum(
                        beyond
                    )
                ),
                sign
                * limit,
            ),
            marker=marker,
            linestyle="none",
            markerfacecolor="none",
            markeredgecolor=edge_color,
            markeredgewidth=2,
            ms=14,
            clip_on=False,
        )

    return clipped


def plot_radial_profile_diagnostics(
    radius,
    profile_data,
    profile_model,
    posterior_profiles=None,
    component_profiles=None,
    *,
    profile_data_p16=None,
    profile_data_p84=None,
    profile_data_mean=None,
    profile_data_error=None,
    ellipse_component=None,
    legend_title=None,
    title=None,
    ax=None,
):
    """Plot elliptical radial-profile diagnostics.

    Parameters
    ----------
    radius : array-like
        Semi-major-axis radial-bin centres.
    profile_data : array-like
        Median observed intensity in each annulus.
    profile_model : array-like
        Maximum-likelihood model radial profile.
    posterior_profiles : PosteriorProfileResult, optional
        Posterior radial-profile summaries.
    component_profiles : dict, optional
        Maximum-likelihood component radial profiles.
    profile_data_p16, profile_data_p84 : array-like, optional
        Sixteenth and eighty-fourth percentiles of observed pixel values in
        each annulus. When both are supplied, they are shown as asymmetric
        error bars around the median.
    profile_data_mean : array-like, optional
        Mean observed intensity in each annulus.
    profile_data_error : array-like, optional
        Standard error of the median observed intensity of each annulus.
        When supplied, the residual panel is drawn in units of it.
    ellipse_component : str, optional
        Component of the model whose ellipses the annuli are, named beside
        the unit on the radius axis. For a model with several components,
        each with its own ellipse.
    legend_title : str, optional
        Legend title.
    title : str, optional
        Object label displayed above standalone radial diagnostics.
    ax : matplotlib.axes.Axes, optional
        Existing axis replaced by the two-panel diagnostic layout.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Output figure.
    axes : tuple of matplotlib.axes.Axes
        Profile and residual axes.

    Raises
    ------
    ValueError
        If ``radius``, ``profile_data`` or ``profile_model`` is not a
        non-empty one-dimensional array, as for a profile that was never
        measured (None), or if their shapes differ.

    Notes
    -----
    The observed p16--p84 range describes pixel scatter within each annulus.
    It should not generally be interpreted as the sampling uncertainty of the
    median estimator.

    The upper panel is logarithmic, so an annulus whose median is at or below
    zero is marked by an open triangle just above its lower edge.
    Its range ends one dex below the faintest median and the model; the curve
    of a component that is fainter leaves the panel. Where the sixteenth
    percentile is at or below zero, its error bar goes down to the edge.

    With ``profile_data_error``, the lower panel shows the residual of every
    annulus in units of the error of its median, ``(I - I_ML) / sigma``,
    whatever the sign of the data; the band marks one unit. The mean is drawn
    in units of its own error, ``sigma`` divided by ``sqrt(pi / 2)``, and the
    posterior band in units of ``sigma``. The range covers every residual, at
    least 3.5 and at most 10 units. The residuals of a correct model scatter
    about zero only where the model is constant along the annuli, as for one
    component. Where it varies, as for a bulge on the ellipses of a disc, the
    median and the mean of noisy pixels lie off the median of the model, by
    more units the more pixels the annulus has.

    Without it, the lower panel shows the fractional residual
    ``(I - I_ML) / I_ML`` of every annulus where the model is positive. Its
    range covers the residuals out to the largest radius where the model
    exceeds the noise: half the p16--p84 pixel range of its annulus when
    supplied, otherwise ten times the robust scatter of the median
    residuals.

    A residual beyond the range is marked by an open triangle on the edge it
    points to. The legend is drawn beside the panels, so it covers no data.
    """

    label_size = 35
    tick_size = 35
    legend_size = 35

    observed_marker_size = 25
    observed_alpha = 0.65

    ml_color = "mediumvioletred"
    ml_linestyle = "--"
    ml_linewidth = 3

    posterior_color = "black"
    posterior_linewidth = 3

    band_color = "0.75"
    band_alpha = 0.75

    radius = np.asarray(
        radius,
        dtype=float,
    )

    profile_data = np.asarray(
        profile_data,
        dtype=float,
    )

    profile_model = np.asarray(
        profile_model,
        dtype=float,
    )

    # A profile that was never measured (None) would become a 0-d NaN array
    # and pass the shape comparison below, drawing an empty figure.
    for name, values in (
        ("radius", radius),
        ("profile_data", profile_data),
        ("profile_model", profile_model),
    ):
        if values.ndim != 1 or values.size == 0:
            raise ValueError(
                f"{name} must be a non-empty one-dimensional array, one value "
                f"per radial bin; got shape {values.shape}."
            )

    if (
        radius.shape
        != profile_data.shape
        or radius.shape
        != profile_model.shape
    ):
        raise ValueError(
            "radius, profile_data, and profile_model must have matching "
            "shapes."
        )

    in_error_units = profile_data_error is not None

    if in_error_units:
        profile_data_error = np.asarray(
            profile_data_error,
            dtype=float,
        )

        if profile_data_error.shape != radius.shape:
            raise ValueError(
                "profile_data_error must match the shape of radius."
            )

    log_data = _safe_log10(
        profile_data
    )
    log_model = _safe_log10(
        profile_model
    )

    log_data_p16 = None
    log_data_p84 = None

    if (
        profile_data_p16 is None
    ) != (
        profile_data_p84 is None
    ):
        raise ValueError(
            "profile_data_p16 and profile_data_p84 must be supplied together."
        )

    if profile_data_p16 is not None:
        profile_data_p16 = np.asarray(
            profile_data_p16,
            dtype=float,
        )
        profile_data_p84 = np.asarray(
            profile_data_p84,
            dtype=float,
        )

        if (
            profile_data_p16.shape
            != radius.shape
            or profile_data_p84.shape
            != radius.shape
        ):
            raise ValueError(
                "Observed percentile profiles must match the radius shape."
            )

        log_data_p16 = _safe_log10(
            profile_data_p16
        )
        log_data_p84 = _safe_log10(
            profile_data_p84
        )

    log_data_mean = None

    if profile_data_mean is not None:
        profile_data_mean = np.asarray(
            profile_data_mean,
            dtype=float,
        )

        if profile_data_mean.shape != radius.shape:
            raise ValueError(
                "profile_data_mean must match the radius shape."
            )

        log_data_mean = _safe_log10(
            profile_data_mean
        )

    # The model and the residuals are drawn wherever the model is defined; the
    # sign of the data selects nothing but which medians the log panel can show.
    valid = (
        np.isfinite(
            radius
        )
        & np.isfinite(
            log_model
        )
    )

    posterior_total = None

    if posterior_profiles is not None:
        posterior_radius = np.asarray(
            posterior_profiles.radius,
            dtype=float,
        )

        p16, p50, p84 = _profile_band_values(
            posterior_profiles.total
        )

        posterior_total = {
            "radius": posterior_radius,
            "p16": p16,
            "p50": p50,
            "p84": p84,
        }

        posterior_valid = (
            np.isfinite(
                posterior_radius
            )
            & np.isfinite(
                p16
            )
            & np.isfinite(
                p50
            )
            & np.isfinite(
                p84
            )
        )

        if _same_radius_grid(
            posterior_radius,
            radius,
        ):
            valid &= posterior_valid

    if not np.any(
        valid
    ):
        valid = (
            np.isfinite(
                radius
            )
            & np.isfinite(
                log_model
            )
        )

    data_valid = (
        valid
        & np.isfinite(
            log_data
        )
    )
    nonpositive_data = (
        valid
        & np.isfinite(
            profile_data
        )
        & (
            profile_data
            <= 0.0
        )
    )
    residual_valid = (
        valid
        & np.isfinite(
            profile_data
        )
    )

    if in_error_units:
        # The residual of an annulus needs a finite positive error.
        residual_valid &= (
            np.isfinite(
                profile_data_error
            )
            & (
                profile_data_error
                > 0.0
            )
        )
        median_scale = profile_data_error
        mean_scale = profile_data_error / np.sqrt(
            0.5 * np.pi
        )
    else:
        median_scale = profile_model
        mean_scale = profile_model

    radius_plot = radius[
        valid
    ]
    log_model_plot = log_model[
        valid
    ]

    if ax is None:
        fig, (
            ax1,
            ax2,
        ) = plt.subplots(
            2,
            1,
            figsize=(
                30,
                15,
            ),
            sharex=True,
            gridspec_kw={
                "height_ratios": [
                    3,
                    1,
                ],
                "hspace": 0.0,
            },
        )

    else:
        fig = ax.figure

        gs = (
            ax
            .get_subplotspec()
            .subgridspec(
                2,
                1,
                height_ratios=[
                    3,
                    1,
                ],
                hspace=0.0,
            )
        )

        ax.remove()

        ax1 = fig.add_subplot(
            gs[
                0
            ]
        )

        ax2 = fig.add_subplot(
            gs[
                1
            ],
            sharex=ax1,
        )

    if title is not None:
        title = computer_modern_text(
            title
        )

    if title and ax is None:
        fig.suptitle(
            str(title),
            fontsize=42,
            y=0.985,
        )

        fig.subplots_adjust(
            top=0.90,
        )

    ax1.plot(
        radius[
            data_valid
        ],
        log_data[
            data_valid
        ],
        marker="o",
        linestyle="none",
        markerfacecolor="royalblue",
        markeredgecolor="white",
        markeredgewidth=1.5,
        alpha=observed_alpha,
        ms=observed_marker_size,
        label="Observed median",
    )

    if np.any(
        nonpositive_data
    ):
        # A median at or below zero has no logarithm: it is marked just above
        # the lower edge of the log panel, never dropped without a mark.
        ax1.plot(
            radius[
                nonpositive_data
            ],
            np.full(
                int(
                    np.sum(
                        nonpositive_data
                    )
                ),
                0.03,
            ),
            marker="v",
            linestyle="none",
            markerfacecolor="none",
            markeredgecolor="royalblue",
            markeredgewidth=2,
            ms=14,
            transform=ax1.get_xaxis_transform(),
            label=r"Observed median $\leq 0$",
        )

    if (
        log_data_p16 is not None
        and log_data_p84 is not None
    ):
        interval_valid = (
            data_valid
            & np.isfinite(
                log_data_p16
            )
            & np.isfinite(
                log_data_p84
            )
            & (
                log_data_p16
                <= log_data
            )
            & (
                log_data
                <= log_data_p84
            )
        )

        if np.any(
            interval_valid
        ):
            lower = (
                log_data[
                    interval_valid
                ]
                - log_data_p16[
                    interval_valid
                ]
            )

            upper = (
                log_data_p84[
                    interval_valid
                ]
                - log_data[
                    interval_valid
                ]
            )

            ax1.errorbar(
                radius[
                    interval_valid
                ],
                log_data[
                    interval_valid
                ],
                yerr=np.vstack(
                    (
                        lower,
                        upper,
                    )
                ),
                fmt="none",
                ecolor="royalblue",
                elinewidth=2,
                capsize=4,
                alpha=0.65,
                label=computer_modern_text(
                    "Observed 16--84% pixel range"
                ),
            )

    if log_data_mean is not None:
        mean_valid = (
            valid
            & np.isfinite(
                log_data_mean
            )
        )

        ax1.plot(
            radius[
                mean_valid
            ],
            log_data_mean[
                mean_valid
            ],
            marker="D",
            linestyle="none",
            markerfacecolor="none",
            markeredgecolor="darkorange",
            markeredgewidth=2,
            ms=14,
            label="Observed mean",
        )

    if posterior_total is not None:
        if _same_radius_grid(
            posterior_total[
                "radius"
            ],
            radius,
        ):
            posterior_plot_valid = valid
        else:
            posterior_plot_valid = (
                np.isfinite(
                    posterior_total[
                        "radius"
                    ]
                )
                & np.isfinite(
                    posterior_total[
                        "p16"
                    ]
                )
                & np.isfinite(
                    posterior_total[
                        "p50"
                    ]
                )
                & np.isfinite(
                    posterior_total[
                        "p84"
                    ]
                )
            )

        posterior_radius_plot = posterior_total[
            "radius"
        ][
            posterior_plot_valid
        ]

        posterior_p16_plot = posterior_total[
            "p16"
        ][
            posterior_plot_valid
        ]

        posterior_p50_plot = posterior_total[
            "p50"
        ][
            posterior_plot_valid
        ]

        posterior_p84_plot = posterior_total[
            "p84"
        ][
            posterior_plot_valid
        ]

        ax1.fill_between(
            posterior_radius_plot,
            posterior_p16_plot,
            posterior_p84_plot,
            color=band_color,
            alpha=band_alpha,
            linewidth=0,
            label=computer_modern_text(
                "68% posterior interval"
            ),
        )

        ax1.plot(
            posterior_radius_plot,
            posterior_p50_plot,
            color=posterior_color,
            lw=posterior_linewidth,
            label="Posterior median",
        )

    if component_profiles is not None:
        for (
            name,
            component_profile,
        ), color in zip(
            component_profiles.items(),
            cycle(COMPONENT_COLORS),
        ):
            component_profile = np.asarray(
                component_profile,
                dtype=float,
            )

            if component_profile.shape != radius.shape:
                continue

            component_log = _safe_log10(
                component_profile
            )

            component_valid = (
                valid
                & np.isfinite(
                    component_log
                )
            )

            ax1.plot(
                radius[
                    component_valid
                ],
                component_log[
                    component_valid
                ],
                color=color,
                lw=3,
                alpha=0.85,
                label=name.replace("_", " ").capitalize(),
            )

    ax1.plot(
        radius_plot,
        log_model_plot,
        color=ml_color,
        linestyle=ml_linestyle,
        lw=ml_linewidth,
        label="Maximum likelihood",
    )

    # A component far fainter than the galaxy, such as a ring away from its
    # crest, leaves the panel rather than set its range.
    bottom, top = ax1.get_ylim()
    drawn = np.concatenate((log_model_plot, log_data[data_valid]))

    if drawn.size and np.min(drawn) - 1.0 > bottom:
        bottom = np.min(drawn) - 1.0
        highest = ax1.dataLim.y1
        top = highest + ax1.margins()[1] * (highest - bottom)

    ax1.set_ylim(bottom, top)

    if log_data_p16 is not None:
        # A percentile at or below zero has no logarithm: its bar goes down to
        # the edge of the panel, never dropped without a mark.
        to_the_edge = (
            data_valid
            & (profile_data_p16 <= 0.0)
            & (log_data_p84 >= log_data)
        )
        ax1.errorbar(
            radius[to_the_edge],
            log_data[to_the_edge],
            yerr=(
                log_data[to_the_edge] - bottom,
                (log_data_p84 - log_data)[to_the_edge],
            ),
            fmt="none",
            ecolor="royalblue",
            elinewidth=2,
            capsize=4,
            alpha=0.65,
        )

    # Residual of every annulus, in units of the error of its median or as a
    # fraction of the model. It is linear in the data, so a median at or below
    # zero keeps its place and its sign.
    radius_residual = radius[
        residual_valid
    ]
    data_residual = (
        profile_data[
            residual_valid
        ]
        - profile_model[
            residual_valid
        ]
    ) / median_scale[
        residual_valid
    ]

    if in_error_units:
        ax2.axhspan(
            -1.0,
            1.0,
            color="0.88",
            zorder=0,
            linewidth=0,
        )
        # Named in the legend, which lists what the upper panel holds.
        ax1.fill_between(
            [],
            [],
            color="0.88",
            linewidth=0,
            label=r"$\pm 1\,\sigma$",
        )

    ax2.axhline(
        0.0,
        color=ml_color,
        linestyle=ml_linestyle,
        lw=ml_linewidth,
    )

    # The vertical range covers the residuals out to the largest radius where
    # the model exceeds the noise: half the 16--84% pixel range of its
    # annulus when it is supplied, otherwise ten times the robust scatter of
    # the median residuals (1.4826 times their median absolute value). When
    # no annulus qualifies, it covers every annulus.
    range_radius = np.inf

    if in_error_units:
        above_noise = np.zeros(
            radius.shape,
            dtype=bool,
        )
    elif (
        profile_data_p16 is not None
        and profile_data_p84 is not None
    ):
        above_noise = (
            residual_valid
            & np.isfinite(
                profile_data_p16
            )
            & np.isfinite(
                profile_data_p84
            )
            & (
                profile_model
                > 0.5
                * (
                    profile_data_p84
                    - profile_data_p16
                )
            )
        )
    elif np.any(
        residual_valid
    ):
        median_scatter = 1.4826 * float(
            np.median(
                np.abs(
                    profile_data[
                        residual_valid
                    ]
                    - profile_model[
                        residual_valid
                    ]
                )
            )
        )
        above_noise = (
            residual_valid
            & (
                profile_model
                > 10.0
                * median_scatter
            )
        )
    else:
        above_noise = residual_valid

    if np.any(
        above_noise
    ):
        range_radius = float(
            np.max(
                radius[
                    above_noise
                ]
            )
        )

    residual_values = [
        data_residual[
            radius_residual
            <= range_radius
        ],
    ]

    mean_residual = None

    if profile_data_mean is not None:
        mean_valid = (
            valid
            & np.isfinite(
                profile_data_mean
            )
            & np.isfinite(
                mean_scale
            )
            & (
                mean_scale
                > 0.0
            )
        )
        radius_mean = radius[
            mean_valid
        ]
        mean_residual = (
            profile_data_mean[
                mean_valid
            ]
            - profile_model[
                mean_valid
            ]
        ) / mean_scale[
            mean_valid
        ]

        residual_values.append(
            mean_residual[
                radius_mean
                <= range_radius
            ]
        )

    if posterior_total is not None:
        if _same_radius_grid(
            posterior_total[
                "radius"
            ],
            radius,
        ):
            posterior_residual_valid = valid

            posterior_model_reference = profile_model[
                posterior_residual_valid
            ]
            posterior_scale = median_scale[
                posterior_residual_valid
            ]

        else:
            posterior_residual_valid = (
                np.isfinite(
                    posterior_total[
                        "radius"
                    ]
                )
                & np.isfinite(
                    posterior_total[
                        "p16"
                    ]
                )
                & np.isfinite(
                    posterior_total[
                        "p50"
                    ]
                )
                & np.isfinite(
                    posterior_total[
                        "p84"
                    ]
                )
            )

            posterior_model_reference = 10.0 ** np.interp(
                posterior_total[
                    "radius"
                ][
                    posterior_residual_valid
                ],
                radius_plot,
                log_model_plot,
            )
            if not in_error_units:
                posterior_scale = posterior_model_reference
            elif np.any(
                residual_valid
            ):
                posterior_scale = np.interp(
                    posterior_total[
                        "radius"
                    ][
                        posterior_residual_valid
                    ],
                    radius[
                        residual_valid
                    ],
                    median_scale[
                        residual_valid
                    ],
                )
            else:
                posterior_scale = np.full(
                    posterior_model_reference.shape,
                    np.nan,
                )

        posterior_radius_res = posterior_total[
            "radius"
        ][
            posterior_residual_valid
        ]

        posterior_low_residual, posterior_med_residual, posterior_high_residual = (
            (
                10.0
                ** posterior_total[
                    key
                ][
                    posterior_residual_valid
                ]
                - posterior_model_reference
            )
            / posterior_scale
            for key in (
                "p16",
                "p50",
                "p84",
            )
        )

        ax2.fill_between(
            posterior_radius_res,
            posterior_low_residual,
            posterior_high_residual,
            color=band_color,
            alpha=band_alpha,
            linewidth=0,
        )

        ax2.plot(
            posterior_radius_res,
            posterior_med_residual,
            color=posterior_color,
            lw=posterior_linewidth,
        )

        residual_values.extend(
            values[
                posterior_radius_res
                <= range_radius
            ]
            for values in (
                posterior_low_residual,
                posterior_med_residual,
                posterior_high_residual,
            )
        )

    finite_residuals = [
        values[
            np.isfinite(
                values
            )
        ]
        for values in residual_values
        if np.any(
            np.isfinite(
                values
            )
        )
    ]

    residual_limit = np.inf

    if finite_residuals:
        ymax = np.nanmax(
            np.abs(
                np.concatenate(
                    finite_residuals
                )
            )
        )

        if (
            np.isfinite(
                ymax
            )
            and ymax > 0.0
        ):
            residual_limit = 1.05 * ymax

            if in_error_units:
                residual_limit = min(
                    max(
                        residual_limit,
                        3.5,
                    ),
                    10.0,
                )

            ax2.set_ylim(
                -residual_limit,
                residual_limit,
            )

    clipped = _plot_residual_points(
        ax2,
        radius_residual,
        data_residual,
        residual_limit,
        marker="o",
        markerfacecolor="royalblue",
        markeredgecolor="white",
        markeredgewidth=1.5,
        alpha=observed_alpha,
        ms=observed_marker_size,
        edge_color="royalblue",
    )

    if (
        not in_error_units
        and profile_data_p16 is not None
        and profile_data_p84 is not None
    ):
        interval_valid = (
            residual_valid
            & np.isfinite(
                profile_data_p16
            )
            & np.isfinite(
                profile_data_p84
            )
            & (
                profile_data_p16
                <= profile_data
            )
            & (
                profile_data
                <= profile_data_p84
            )
        )
        interval_valid[
            interval_valid
        ] = (
            np.abs(
                (
                    profile_data[
                        interval_valid
                    ]
                    - profile_model[
                        interval_valid
                    ]
                )
                / profile_model[
                    interval_valid
                ]
            )
            <= residual_limit
        )

        if np.any(
            interval_valid
        ):
            interval_model = profile_model[
                interval_valid
            ]

            ax2.errorbar(
                radius[
                    interval_valid
                ],
                (
                    profile_data[
                        interval_valid
                    ]
                    - interval_model
                )
                / interval_model,
                yerr=np.vstack(
                    (
                        (
                            profile_data[
                                interval_valid
                            ]
                            - profile_data_p16[
                                interval_valid
                            ]
                        )
                        / interval_model,
                        (
                            profile_data_p84[
                                interval_valid
                            ]
                            - profile_data[
                                interval_valid
                            ]
                        )
                        / interval_model,
                    )
                ),
                fmt="none",
                ecolor="royalblue",
                elinewidth=2,
                capsize=4,
                alpha=0.65,
            )

    if mean_residual is not None:
        clipped |= _plot_residual_points(
            ax2,
            radius_mean,
            mean_residual,
            residual_limit,
            marker="D",
            markerfacecolor="none",
            markeredgecolor="darkorange",
            markeredgewidth=2,
            ms=14,
            edge_color="darkorange",
        )

    if clipped:
        ax1.plot(
            [],
            [],
            marker="^",
            linestyle="none",
            markerfacecolor="none",
            markeredgecolor="royalblue",
            markeredgewidth=2,
            ms=14,
            label="Residual beyond the axis",
        )

    ax1.set_ylabel(
        r"$\log_{10} I$",
        fontsize=label_size,
    )

    ax2.set_ylabel(
        (
            r"$\Delta I / \sigma$"
            if in_error_units
            else r"$\Delta I / I_{\rm ML}$"
        ),
        fontsize=label_size,
    )

    radius_label = r"$R_{\rm ell}\,[\mathrm{pix}]$"

    if ellipse_component is not None:
        radius_label += f" ({ellipse_component} ellipses)"

    ax2.set_xlabel(
        radius_label,
        fontsize=label_size,
    )

    ax1.tick_params(
        axis="x",
        which="both",
        labelbottom=False,
    )

    _style_radial_axis(
        ax1
    )
    _style_radial_axis(
        ax2
    )

    ax1.tick_params(
        labelsize=tick_size
    )

    ax2.tick_params(
        labelsize=tick_size
    )

    # The panels touch, so neither has a tick near their common edge.
    ax1.yaxis.set_major_locator(
        InnerLocator(
            "auto",
            steps=[1, 2, 2.5, 5, 10],
        )
    )
    ax2.yaxis.set_major_locator(
        InnerLocator(
            5,
        )
    )

    # Beside the panels, so that the legend covers no data point.
    ax1.legend(
        loc="upper left",
        bbox_to_anchor=(
            1.02,
            1.0,
        ),
        borderaxespad=0.0,
        fontsize=legend_size,
        frameon=False,
        title=legend_title,
        title_fontsize=legend_size + 5,
    )

    return (
        fig,
        (
            ax1,
            ax2,
        ),
    )
