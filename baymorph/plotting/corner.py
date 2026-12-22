"""Corner-plot utilities for BayMorph."""

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import scipy.special as ss
from matplotlib import colormaps
from matplotlib.colors import Colormap
from matplotlib.ticker import (
    AutoMinorLocator,
    NullLocator,
    ScalarFormatter,
)
from scipy.interpolate import RegularGridInterpolator, interp1d
from scipy.ndimage import convolve, gaussian_filter1d
from scipy.stats import gaussian_kde

from baymorph.models.labels import latex_parameter_label
from baymorph.plotting.style import InnerLocator
from baymorph.stats.weighted import periodic_branch_values


def erf_sigma_to_percentiles(
    sigma,
):
    """Convert Gaussian sigma levels to enclosed percentile bounds."""
    sigma = np.asarray(
        sigma,
        dtype=float,
    )

    p_hi = 0.5 * (
        1.0 + ss.erf(sigma / np.sqrt(2.0))
    )
    p_lo = 1.0 - p_hi

    return p_lo, p_hi


def _as_cmap(
    cmap,
):
    """Return a Matplotlib colormap instance."""
    if cmap is None:
        return colormaps.get_cmap("bone_r")

    if isinstance(cmap, Colormap):
        return cmap

    return colormaps.get_cmap(cmap)


def _sigma_colors(
    cmap,
    n,
    vmin=0.20,
    vmax=0.90,
):
    """Sample contour colors from a colormap."""
    vals = np.linspace(
        vmin,
        vmax,
        n,
    )

    return [
        cmap(value)
        for value in vals
    ]


def _style_corner_axis(
    ax,
    spine_width=3,
    major_length=10,
    minor_length=5,
    max_n_ticks=4,
):
    """Apply BayMorph corner-plot styling to one axis."""
    for spine in ax.spines.values():
        spine.set_linewidth(spine_width)

    ax.tick_params(
        axis="x",
        rotation=45,
        labelsize=30,
    )
    ax.tick_params(
        axis="y",
        rotation=45,
        labelsize=30,
    )
    ax.tick_params(
        which="major",
        length=major_length,
        width=spine_width,
        direction="out",
    )
    ax.tick_params(
        which="minor",
        length=minor_length,
        width=spine_width,
        direction="out",
    )

    if max_n_ticks == 0:
        ax.xaxis.set_major_locator(NullLocator())
        ax.yaxis.set_major_locator(NullLocator())
    else:
        ax.xaxis.set_major_locator(InnerLocator(max_n_ticks + 1))
        ax.yaxis.set_major_locator(InnerLocator(max_n_ticks + 1))
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())


def _bin_edges(
    values,
    bins,
    smooth_sigma,
    bounds,
):
    """Return the edges of the bins on which one parameter is drawn.

    The samples span ``bins`` of them. Beyond the samples lie the bins that
    the smoothing reaches and one more, where the density falls to zero, so
    that its contours close. A bound of the prior ends the bins, because the
    posterior does not go beyond it.
    """
    edges = np.histogram_bin_edges(values, bins)
    width = edges[1] - edges[0]
    margin = (np.ceil(4.0 * (smooth_sigma or 0.0)) + 1.0) * width
    lower = max(edges[0] - margin, min(bounds[0], edges[0]))
    upper = min(edges[-1] + margin, max(bounds[1], edges[-1]))

    return np.linspace(lower, upper, round((upper - lower) / width) + 1)


def _smooth_counts(
    counts,
    width,
):
    """Smooth a histogram with a Gaussian of ``width`` bins along each axis.

    The posterior of two correlated parameters is a narrow ridge, which a
    round Gaussian would widen, so the Gaussian takes the correlation of the
    density itself. It is read from the gradient ``(gx, gy)`` of the smoothed
    density, in a few passes: for a normal density the correlation is
    ``-sum(gx gy) / sqrt(sum(gx^2) sum(gy^2))``. The correlation of the
    samples would not do: for a posterior with two modes it is that of the
    line which joins them, and would stretch both along it.

    Near an end of the range the sum is divided by the share of the Gaussian
    that lies inside it, so that the density keeps its height at a prior bound
    and a ridge its direction, which a mirror image of the counts would bend.
    """
    reach = int(np.ceil(4.0 * width))
    x, y = np.mgrid[-reach : reach + 1, -reach : reach + 1] / width
    correlation = 0.0

    for _ in range(4):
        kernel = np.exp(
            -0.5
            * (x**2 - 2.0 * correlation * x * y + y**2)
            / (1.0 - correlation**2)
        )
        density = convolve(counts, kernel, mode="constant")
        density /= convolve(np.ones_like(counts), kernel, mode="constant")
        gx, gy = np.gradient(density)
        scale = np.sqrt(np.sum(gx**2) * np.sum(gy**2))
        correlation = -np.sum(gx * gy) / max(scale, np.finfo(float).tiny)
        # Beyond this value the Gaussian is narrower than a bin.
        correlation = np.clip(correlation, -0.99, 0.99)

    return density


def _hist2d_smoothed(
    x,
    y,
    bins=20,
    smooth_sigma=0.0,
    range_xy=None,
    bounds=((-np.inf, np.inf), (-np.inf, np.inf)),
):
    """Compute a smoothed two-dimensional histogram.

    Its range is ``range_xy`` when it is given; otherwise it holds the samples
    and the margin of :func:`_bin_edges`, up to the ``bounds`` of the prior of
    each parameter.

    Returns
    -------
    x_grid, y_grid : ndarray
        Where the density is given: the centres of the bins and the two ends
        of the range.
    density : ndarray
        Smoothed counts, with shape ``(x_grid.size, y_grid.size)``; at an end
        of the range, those of the nearest bin.
    """
    if range_xy is None:
        edges = [
            _bin_edges(values, bins, smooth_sigma, ends)
            for values, ends in zip((x, y), bounds, strict=True)
        ]
    else:
        edges = [np.linspace(*ends, bins + 1) for ends in range_xy]

    counts, _, _ = np.histogram2d(x, y, bins=edges)

    if smooth_sigma and smooth_sigma > 0:
        counts = _smooth_counts(
            counts,
            smooth_sigma,
        )

    x_grid, y_grid = (
        np.concatenate((one[:1], 0.5 * (one[:-1] + one[1:]), one[-1:]))
        for one in edges
    )

    return x_grid, y_grid, np.pad(counts, 1, mode="edge")


def _highest_density_levels(
    x,
    y,
    x_grid,
    y_grid,
    density,
    sigma,
):
    """Return the densities whose contours hold stated shares of the samples.

    The density is read at every sample, on the grid on which it is drawn. The
    level of a share ``P`` is the value that a fraction ``P`` of the samples
    exceeds, so its contour holds that fraction whatever the smoothing does to
    the density.

    Parameters
    ----------
    x, y : ndarray
        Samples of equal weight.
    x_grid, y_grid, density : ndarray
        Density drawn, from :func:`_hist2d_smoothed`.
    sigma : ndarray
        Gaussian-equivalent levels, increasing: ``P = erf(sigma / sqrt(2))``.

    Returns
    -------
    ndarray
        Level of each ``sigma``, from the last to the first: increasing, as
        Matplotlib wants them, so the largest region comes first.
    """
    at_samples = RegularGridInterpolator(
        (x_grid, y_grid),
        density,
        bounds_error=False,
        fill_value=0.0,
    )((x, y))
    tail, _ = erf_sigma_to_percentiles(sigma[::-1])
    levels = np.quantile(at_samples, 2.0 * tail)

    # Few distinct samples can give equal levels, which Matplotlib refuses.
    for i in range(1, levels.size):
        levels[i] = max(levels[i], np.nextafter(levels[i - 1], np.inf))

    return levels


def _widened(
    limits,
    grid,
    inside,
):
    """Return the limits of a panel widened to hold its outermost contour.

    ``inside`` tells which points of ``grid`` lie in the outermost region; its
    contour lies before the next point on each side.
    """
    reached = np.flatnonzero(inside)

    return (
        min(limits[0], grid[max(reached[0] - 1, 0)]),
        max(limits[1], grid[min(reached[-1] + 1, grid.size - 1)]),
    )


def _resolve_corner_grid(
    n_params,
    fig=None,
    ax=None,
):
    """Resolve or create the axes grid used by a corner plot."""
    if ax is not None and fig is not None:
        raise ValueError("Pass either `fig` or `ax`, not both.")

    if ax is not None:
        ax.axis("off")
        subfig = ax.figure
        bbox = ax.get_position()
        grid_spec = subfig.add_gridspec(
            n_params,
            n_params,
            left=bbox.x0,
            right=bbox.x1,
            bottom=bbox.y0,
            top=bbox.y1,
            wspace=0.05,
            hspace=0.05,
        )
        ax_grid = np.empty(
            (n_params, n_params),
            dtype=object,
        )

        for i in range(n_params):
            for j in range(n_params):
                ax_grid[i, j] = subfig.add_subplot(
                    grid_spec[i, j]
                )

        return subfig, ax_grid

    if fig is None:
        fig, ax_grid = plt.subplots(
            n_params,
            n_params,
            figsize=(30,30),
        )
        return fig, ax_grid

    axes = np.array(fig.axes)

    if axes.size != n_params * n_params:
        raise ValueError(
            f"Provided figure has {axes.size} axes, "
            f"but n_params={n_params} requires "
            f"{n_params * n_params}."
        )

    ax_grid = axes.reshape(
        (n_params, n_params)
    )

    return fig, ax_grid


def _resolve_periods(
    periods,
    n_params,
):
    """Return the period and the lower end of each column, or None."""
    if periods is None:
        return [None] * n_params

    periods = list(periods)

    if len(periods) != n_params:
        raise ValueError(
            "`periods` length must match "
            "the number of parameters."
        )

    resolved = []

    for entry in periods:
        if entry is None:
            resolved.append(None)
            continue

        if (
            not isinstance(entry, Mapping)
            or "period" not in entry
            or "lower" not in entry
        ):
            raise ValueError(
                "Each entry of `periods` must be None or a mapping "
                "with 'period' and 'lower'."
            )

        period = float(entry["period"])
        lower = float(entry["lower"])

        if not (
            np.isfinite(period)
            and period > 0.0
            and np.isfinite(lower)
        ):
            raise ValueError(
                "Each period of `periods` must be finite and "
                "positive, and its lower end finite."
            )

        resolved.append((period, lower))

    return resolved


def _resolve_bounds(
    bounds,
    n_params,
    column_periods,
):
    """Return the two prior bounds of each column, infinite where it has none.

    The range of a periodic column is the support of its prior, so its ends
    are the bounds when none are given.
    """
    bounds = [None] * n_params if bounds is None else list(bounds)

    if len(bounds) != n_params:
        raise ValueError(
            "`bounds` length must match "
            "the number of parameters."
        )

    resolved = []

    for entry, period in zip(bounds, column_periods, strict=True):
        if entry is None and period is not None:
            entry = (period[1], period[1] + period[0])

        lower, upper = (-np.inf, np.inf) if entry is None else map(float, entry)

        if not lower < upper:
            raise ValueError(
                "Each entry of `bounds` must be None or a lower and an "
                f"upper bound, in this order; got {entry}."
            )

        resolved.append((lower, upper))

    return resolved


def _band_selection(
    xgrid,
    low,
    high,
    period,
):
    """Return the points of the drawing grid inside one credible interval.

    For a linear column the interval is ``[low, high]``. For a periodic
    column the interval is taken on the branch of the posterior, so it may
    extend beyond the declared range, on which the marginal is drawn; the
    points selected are those within the interval modulo the period, which
    may form one run at each end of the range.
    """
    if period is None:
        return (xgrid >= low) & (xgrid <= high)

    return np.mod(xgrid - low, period[0]) <= (high - low)


def _summary_samples(
    x,
    period,
):
    """Return the samples on which the median of one column is taken.

    The samples of a periodic column are moved by whole periods onto the
    branch of their median, the branch of
    :func:`baymorph.stats.posterior_summary`; those of a linear column are
    returned as they are.
    """
    if period is None:
        return x

    return periodic_branch_values(
        x,
        np.ones_like(x),
        period=period[0],
        lower=period[1],
    )


def _equal_weight_params(
    params,
    weights,
):
    """Return every sample set in its representation of equal weight."""
    # Imported here: the results import this module.
    from baymorph.results.samples import PosteriorSamples

    names = [str(i) for i in range(params.shape[1])]

    return np.stack(
        [
            PosteriorSamples(samples.T, weight, names).equal_weight_samples.T
            for samples, weight in zip(
                params, np.atleast_2d(weights), strict=True
            )
        ]
    )


def recorded_ranges(
    diagnostics,
    parameter_names,
):
    """Return the ``periods`` and the ``bounds`` that a fit records for its plot.

    ``diagnostics`` are those of the result of the fit. An option of
    :func:`corner_plot` is left out when the fit records it for none of the
    parameters.
    """
    options = {}

    for option, record in (
        ("periods", "periodic_parameters"),
        ("bounds", "prior_bounds"),
    ):
        recorded = (diagnostics or {}).get(record) or {}
        values = [recorded.get(name) for name in parameter_names]

        if any(value is not None for value in values):
            options[option] = values

    return options


def corner_plot(
    parameters,
    sigma=None,
    parameter_labels=None,
    title=None,
    bins=50,
    fill_contours=True,
    cmap="bone_r",
    density1d="kde",
    kde_bw_method="scott",
    smooth_1d=0.0,
    smooth_2d=3.0,
    show_medians=True,
    write_medians=False,
    hist_color=None,
    max_n_ticks=4,
    fig=None,
    ax=None,
    range_xy=None,
    alpha_2d=0.95,
    alpha_1d=0.90,
    alpha_lines=1.0,
    cmap_min=0.20,
    cmap_max=0.90,
    truths=None,
    truth_color="darkorange",
    truth_linewidth=3.0,
    periods=None,
    bounds=None,
    weights=None,
):
    """Create a publication-style corner plot.

    Parameters
    ----------
    parameters : array-like
        Posterior samples with shape ``(n_params, n_samples)`` or
        ``(n_sets, n_params, n_samples)``.
    sigma : sequence of float, optional
        Gaussian-equivalent levels: ``sigma`` stands for the probability
        ``erf(sigma / sqrt(2))``, 68.27, 95.45 and 99.73 per cent for 1, 2
        and 3. In the two-dimensional panels it is the share of the samples
        inside a contour; in the one-dimensional panels it is the probability
        of a central credible interval. If None, ``[1, 2, 3]`` is used.
    parameter_labels : sequence of str, optional
        Labels displayed on the plot axes.
    title : str, optional
        Object label displayed in the unused upper-right corner region.
    bins : int, default=50
        Number of histogram bins across the range of the samples.
    fill_contours : bool, default=True
        If True, draw filled two-dimensional contour regions.
    cmap : str or matplotlib.colors.Colormap, default="bone_r"
        Colormap used for credible regions.
    density1d : {"hist", "kde"}, default="kde"
        Method used for one-dimensional marginal distributions.
    kde_bw_method : str, scalar, or callable, default="scott"
        Bandwidth method passed to :class:`scipy.stats.gaussian_kde`.
    smooth_1d : float, default=0.0
        Gaussian smoothing scale applied to one-dimensional histograms.
    smooth_2d : float, default=3.0
        Gaussian smoothing scale applied to two-dimensional histograms, in
        bins along each axis. A mode narrower than about three bins is drawn
        as wide as the smoothing: raise ``bins`` to see its width. Without
        smoothing the contours cut through a rough histogram, and the share of
        the samples inside them is only approximate.
    show_medians : bool, default=True
        If True, draw median markers and median lines.
    write_medians : bool, default=False
        If True, write median and one-sigma interval values in diagonal panel
        titles.
    hist_color : color-like, optional
        Color used for one-dimensional histogram lines. If None, the inner
        contour color is used.
    max_n_ticks : int, default=4
        Maximum number of major ticks per axis. If zero, major ticks are
        hidden.
    fig : matplotlib.figure.Figure, optional
        Existing figure containing an ``n_params`` by ``n_params`` axes grid.
    ax : matplotlib.axes.Axes, optional
        Existing axis whose bounding box is replaced by an embedded corner
        grid.
    range_xy : sequence, optional
        Range passed to two-dimensional histograms.
    alpha_2d : float, default=0.95
        Alpha value for filled two-dimensional contours.
    alpha_1d : float, default=0.90
        Alpha value for one-dimensional credible-region fills.
    alpha_lines : float, default=1.0
        Alpha value for contour and marginal-distribution lines.
    cmap_min : float, default=0.20
        Lower colormap sampling value.
    cmap_max : float, default=0.90
        Upper colormap sampling value.
    truths : sequence, optional
        Known parameter values marked on the plot, ordered as
        ``parameter_labels``. Entries that are None or NaN are skipped, which
        allows marking only the parameters whose true value is known. Truth
        markers are meaningful only for simulated data.
    truth_color : color-like, default="darkorange"
        Color of the truth marker lines.
    truth_linewidth : float, default=3.0
        Line width of the truth marker lines.
    periods : sequence, optional
        For each parameter, ordered as ``parameter_labels``, None or a
        mapping ``{"period": ..., "lower": ...}``, the form of
        :func:`baymorph.fitting.parameters.periodic_parameter_ranges`, for a
        periodic parameter whose prior is uniform over
        ``[lower, lower + period)``. If None, every parameter is linear.
    bounds : sequence, optional
        For each parameter, ordered as ``parameter_labels``, the lower and the
        upper bound of its prior, or None for a prior without bounds. The
        densities end at a bound and keep their height there, and the contours
        of a posterior pressed on it end on it. If None, only the ends of the
        range of a periodic parameter are bounds.
    weights : array-like, optional
        Weight of each sample, with shape ``(n_samples,)`` or
        ``(n_sets, n_samples)``. The plot is then drawn from the samples of
        equal weight that a :class:`~baymorph.results.samples.PosteriorSamples`
        derives from them. If None, the samples have equal weights.

    Notes
    -----
    Each contour bounds a highest-density region: the region of highest
    smoothed density that holds the stated share of the samples. Its level is
    read on the samples, so the share is right whatever the smoothing does to
    the density. The 68.27 per cent region of two parameters is wider than
    their one-dimensional intervals: for a Gaussian posterior it reaches 1.52
    standard deviations along each parameter, and the ellipse of one standard
    deviation holds 39.35 per cent.

    The shaded intervals of the one-dimensional panels are central, between
    two quantiles, as those of the tables, also when the posterior has several
    solutions. They may then shade the empty gap between two of them, which
    the contours leave out.

    The smoothing follows the correlation of the two parameters, so that the
    narrow ridge of two correlated ones is not widened: for a Gaussian
    posterior of any correlation up to 0.98 the area of the region is right
    within 3 per cent, from 4000 samples. It still widens a curved ridge. It
    affects only the displayed density estimates and the shape of the
    contours. Posterior summaries, median markers, credible-interval
    boundaries, and Bayesian evidence remain defined by the unsmoothed
    posterior samples.

    Contours close inside the panel, except at a bound given in ``bounds``: a
    contour that ends on the edge of the panel belongs to a posterior pressed
    on that bound.

    The median of a periodic parameter, its median lines and marker, and the
    median and one-sigma interval written by ``write_medians`` are taken on
    the branch of its posterior, as in
    :func:`baymorph.stats.posterior_summary`: a posterior that straddles the
    end of the declared range has its median on the side of the range where
    it lies, and its interval may extend beyond the range by less than one
    period. So are the shaded credible intervals of its one-dimensional
    panel, which are drawn on the declared range modulo the period: an
    interval that crosses an end of the range is shaded at both ends. Its
    one- and two-dimensional densities and its two-dimensional contours are
    still drawn on the declared range. With several sample sets, each set
    has its own branch.

    Truth markers are a visualization overlay drawn on top of the posterior.
    They do not enter any posterior summary, credible interval, median marker,
    or Bayesian evidence value, and they do not alter the displayed density.

    Axis limits hold the posterior samples and the contours, and are not
    expanded to include truth values. A truth value outside them is
    therefore clipped and not visible, which is the case where the posterior
    fails to recover it. Compare truth against the reported credible interval
    numerically rather than relying on the plot alone.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the corner plot.
    ax_grid : ndarray
        Two-dimensional array of Matplotlib axes.
    params : ndarray
        Parameter array used internally, always with shape
        ``(n_sets, n_params, n_samples)``.

    Raises
    ------
    ValueError
        If the input parameter array has an invalid shape, if the number of
        labels does not match the number of parameters, if ``periods`` does
        not give one valid entry per parameter, if ``bounds`` does not give
        None or an increasing pair per parameter, if ``weights`` does not give
        one valid weight per sample, or if incompatible figure/axis arguments
        are supplied.
    """
    from .style import computer_modern_text, set_plot_style

    set_plot_style()

    params = np.asarray(
        parameters,
        dtype=float,
    )

    if params.ndim == 2:
        params = np.expand_dims(
            params,
            axis=0,
        )

    if params.ndim != 3:
        raise ValueError(
            "`parameters` must have shape "
            "(n_params, n_samples) or "
            "(n_sets, n_params, n_samples)."
        )

    n_sets, n_params, _ = params.shape

    if weights is not None:
        params = _equal_weight_params(params, weights)

    if sigma is None:
        sigma = [1, 2, 3]

    sigma_sorted = np.sort(
        np.asarray(
            sigma,
            dtype=float,
        )
    )

    cmap = _as_cmap(cmap)

    band_colors = _sigma_colors(
        cmap,
        len(sigma_sorted),
        vmin=cmap_min,
        vmax=cmap_max,
    )

    inner_color = band_colors[-1]

    if parameter_labels is None:
        parameter_labels = [
            f"par{i + 1}"
            for i in range(n_params)
        ]

    if len(parameter_labels) != n_params:
        raise ValueError(
            "`parameter_labels` length must match "
            "the number of parameters."
        )

    if truths is None:
        truth_values = [None] * n_params
    else:
        truth_values = list(truths)

        if len(truth_values) != n_params:
            raise ValueError(
                "`truths` length must match "
                "the number of parameters."
            )

        truth_values = [
            None
            if value is None or not np.isfinite(float(value))
            else float(value)
            for value in truth_values
        ]

    column_periods = _resolve_periods(
        periods,
        n_params,
    )
    column_bounds = _resolve_bounds(
        bounds,
        n_params,
        column_periods,
    )

    summary_params = [
        [
            _summary_samples(
                params[s, j],
                column_periods[j],
            )
            for j in range(n_params)
        ]
        for s in range(n_sets)
    ]

    parameter_names = [
        str(label)
        for label in parameter_labels
    ]

    parameter_labels = [
        latex_parameter_label(label)
        for label in parameter_names
    ]

    fig, ax_grid = _resolve_corner_grid(
        n_params=n_params,
        fig=fig,
        ax=ax,
    )

    # The limits of each parameter: its samples, and the contours as they come.
    limits = [
        (np.min(params[:, j]), np.max(params[:, j]))
        for j in range(n_params)
    ]

    for i in range(n_params):
        for j in range(n_params):
            axis = ax_grid[i, j]
            _style_corner_axis(
                axis,
                max_n_ticks=max_n_ticks,
            )

            if parameter_names[j] in {
                "x0",
                "y0",
            }:
                x_formatter = ScalarFormatter(
                    useOffset=False
                )
                x_formatter.set_scientific(
                    False
                )
                axis.xaxis.set_major_formatter(
                    x_formatter
                )

            if parameter_names[i] in {
                "x0",
                "y0",
            }:
                y_formatter = ScalarFormatter(
                    useOffset=False
                )
                y_formatter.set_scientific(
                    False
                )
                axis.yaxis.set_major_formatter(
                    y_formatter
                )

            if j > i:
                axis.axis("off")
                continue

            if i < n_params - 1:
                axis.set_xticklabels([])

            if j > 0:
                axis.set_yticklabels([])

            if j < i:
                for s in range(n_sets):
                    x = params[s, j]
                    y = params[s, i]

                    x_grid, y_grid, density = _hist2d_smoothed(
                        x,
                        y,
                        bins=bins,
                        smooth_sigma=smooth_2d,
                        range_xy=range_xy,
                        bounds=(column_bounds[j], column_bounds[i]),
                    )
                    levels = _highest_density_levels(
                        x,
                        y,
                        x_grid,
                        y_grid,
                        density,
                        sigma_sorted,
                    )
                    inside = density >= levels[0]
                    limits[j] = _widened(limits[j], x_grid, inside.any(axis=1))
                    limits[i] = _widened(limits[i], y_grid, inside.any(axis=0))

                    if fill_contours:
                        axis.contourf(
                            x_grid,
                            y_grid,
                            density.T,
                            levels=[*levels, density.max() + 1.0],
                            colors=band_colors,
                            alpha=alpha_2d,
                            antialiased=True,
                        )

                    axis.contour(
                        x_grid,
                        y_grid,
                        density.T,
                        levels=levels,
                        colors=[inner_color],
                        linewidths=3,
                        alpha=alpha_lines,
                    )

                    if show_medians:
                        xm = np.median(summary_params[s][j])
                        ym = np.median(summary_params[s][i])

                        axis.axvline(
                            xm,
                            color=inner_color,
                            lw=3,
                        )
                        axis.axhline(
                            ym,
                            color=inner_color,
                            lw=3,
                        )
                        axis.scatter(
                            xm,
                            ym,
                            marker="X",
                            color=inner_color,
                            s=150,
                            lw=3,
                            edgecolor="white",
                            zorder=5,
                        )

                if truth_values[j] is not None:
                    axis.axvline(
                        truth_values[j],
                        color=truth_color,
                        lw=truth_linewidth,
                        zorder=6,
                    )

                if truth_values[i] is not None:
                    axis.axhline(
                        truth_values[i],
                        color=truth_color,
                        lw=truth_linewidth,
                        zorder=6,
                    )

                if j == 0:
                    axis.set_ylabel(
                        parameter_labels[i],
                        fontsize=35,
                    )

            if j == i:
                xmin = np.min(
                    [
                        np.min(params[s, j])
                        for s in range(n_sets)
                    ]
                )
                xmax = np.max(
                    [
                        np.max(params[s, j])
                        for s in range(n_sets)
                    ]
                )

                for s in range(n_sets):
                    x = params[s, j]

                    if density1d.lower() == "kde":
                        kde = gaussian_kde(
                            x,
                            bw_method=kde_bw_method,
                        )
                        edges = _bin_edges(
                            x,
                            bins,
                            smooth_2d,
                            column_bounds[j],
                        )
                        xgrid = np.linspace(
                            edges[0],
                            edges[-1],
                            1200,
                        )
                        ygrid = kde.evaluate(xgrid)

                        # Reflected at a bound, where the posterior ends.
                        for bound in column_bounds[j]:
                            if edges[0] <= bound <= edges[-1]:
                                ygrid += kde.evaluate(2.0 * bound - xgrid)

                        axis.plot(
                            xgrid,
                            ygrid,
                            lw=3,
                            c=inner_color,
                            alpha=alpha_lines,
                        )

                        for k, sig in enumerate(
                            sigma_sorted[::-1]
                        ):
                            plo, phi = erf_sigma_to_percentiles(
                                sig
                            )
                            xl = np.percentile(
                                summary_params[s][j],
                                100 * plo,
                            )
                            xr = np.percentile(
                                summary_params[s][j],
                                100 * phi,
                            )
                            sel = _band_selection(
                                xgrid,
                                xl,
                                xr,
                                column_periods[j],
                            )

                            if np.any(sel):
                                axis.fill_between(
                                    xgrid,
                                    ygrid,
                                    0.0,
                                    where=sel,
                                    facecolor=band_colors[k],
                                    alpha=alpha_1d,
                                    edgecolor=None,
                                )

                    else:
                        counts, edges = np.histogram(
                            x,
                            bins=bins,
                            range=(xmin, xmax),
                        )
                        centers = 0.5 * (
                            edges[:-1] + edges[1:]
                        )

                        if smooth_1d and smooth_1d > 0:
                            counts = gaussian_filter1d(
                                counts.astype(float),
                                smooth_1d,
                            )

                        line_color = (
                            hist_color
                            if hist_color is not None
                            else inner_color
                        )

                        axis.plot(
                            centers,
                            counts,
                            lw=3,
                            c=line_color,
                            alpha=alpha_lines,
                        )

                        interp = interp1d(
                            centers,
                            counts,
                            kind="linear",
                            bounds_error=False,
                            fill_value=0.0,
                        )
                        xgrid = np.linspace(
                            xmin,
                            xmax,
                            1000,
                        )
                        ygrid = interp(xgrid)

                        for k, sig in enumerate(
                            sigma_sorted[::-1]
                        ):
                            plo, phi = erf_sigma_to_percentiles(
                                sig
                            )
                            xl = np.percentile(
                                summary_params[s][j],
                                100 * plo,
                            )
                            xr = np.percentile(
                                summary_params[s][j],
                                100 * phi,
                            )
                            sel = _band_selection(
                                xgrid,
                                xl,
                                xr,
                                column_periods[j],
                            )

                            if np.any(sel):
                                axis.fill_between(
                                    xgrid,
                                    ygrid,
                                    0.0,
                                    where=sel,
                                    facecolor=band_colors[k],
                                    alpha=alpha_1d,
                                    edgecolor=None,
                                )

                    summary = summary_params[s][j]
                    med = float(np.median(summary))
                    plo1, phi1 = erf_sigma_to_percentiles(
                        1.0
                    )
                    q16 = med - float(
                        np.percentile(
                            summary,
                            100 * plo1,
                        )
                    )
                    q84 = float(
                        np.percentile(
                            summary,
                            100 * phi1,
                        )
                    ) - med

                    if show_medians:
                        axis.axvline(
                            med,
                            color=inner_color,
                            lw=3,
                            ls="--",
                        )

                    if write_medians:

                        def fmt(val):
                            return f"{val:.3f}"

                        median_title = (
                            rf"${fmt(med)}"
                            rf"_{{-{fmt(q16)}}}"
                            rf"^{{+{fmt(q84)}}}$"
                        )

                        axis.set_title(
                            median_title,
                            fontsize=25,
                        )

                if truth_values[j] is not None:
                    axis.axvline(
                        truth_values[j],
                        color=truth_color,
                        lw=truth_linewidth,
                        zorder=6,
                    )

                axis.set_ylim(bottom=0)
                ax_grid[-1, j].set_xlabel(
                    parameter_labels[j],
                    fontsize=35,
                )

    # Every panel of a parameter has its limits, whatever a marker line does.
    for i in range(n_params):
        for j in range(i):
            x_limits, y_limits = (
                (limits[j], limits[i])
                if range_xy is None
                else range_xy
            )
            ax_grid[i, j].set_xlim(x_limits)
            ax_grid[i, j].set_ylim(y_limits)

    for k in range(n_params):
        axis = ax_grid[k, k]
        axis.set_xlim(limits[k])
        axis.set_yticks([])
        axis.set_yticklabels([])
        axis.yaxis.set_visible(False)
        axis.spines["left"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["top"].set_visible(False)

    if ax is None:
        plt.subplots_adjust(
            left=0.08,
            right=0.98,
            bottom=0.08,
            top=0.98,
            wspace=0.05,
            hspace=0.05,
        )

    if title is not None:
        title = computer_modern_text(
            title
        )

    if title and ax is None:
        upper_triangle_centres = []

        for i in range(n_params):
            for j in range(i + 1, n_params):
                bbox = ax_grid[
                    i,
                    j,
                ].get_position()

                upper_triangle_centres.append(
                    (
                        0.5 * (
                            bbox.x0
                            + bbox.x1
                        ),
                        0.5 * (
                            bbox.y0
                            + bbox.y1
                        ),
                    )
                )

        if upper_triangle_centres:
            title_x = float(
                np.mean(
                    [
                        centre[0]
                        for centre
                        in upper_triangle_centres
                    ]
                )
            )

            title_y = float(
                np.mean(
                    [
                        centre[1]
                        for centre
                        in upper_triangle_centres
                    ]
                )
            )

            fig.text(
                title_x,
                title_y,
                str(title),
                ha="center",
                va="center",
                fontsize=42,
            )

    fig.align_labels(ax_grid)

    return fig, ax_grid, params