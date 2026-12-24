# Plotting

## The diagnostic figures

```python
runner.diagnostics()
```

`diagnostics()` writes three figures for each fitted model to
`fits/<model>/` in the run directory (`fits/<model>/fast/` for a fit of the
fast mode):

| File | Shows |
| --- | --- |
| `corner.pdf` | the one- and two-dimensional marginal posteriors of every parameter |
| `data_model_residual.pdf` | the data, the best model, the residual and the normalized residual |
| `radial_profile.pdf` | the elliptical radial profile of the data and of the model, with posterior bands |

The configuration chooses which figures are drawn and their format:

```yaml
diagnostics:
  format: pdf                     # or png
  corner: true
  residual: true
  radial_profile: true
  posterior_profile_bands: true   # posterior bands on the radial profile
  titles:
    single_sersic: "My galaxy"
```

`runner.corner()`, `runner.residual_maps()` and `runner.radial_profile()`
draw one figure each. All of them need a fit run in the same session; a
saved one is [drawn again](#drawing-a-saved-fit-again) by the functions of the
next section. Every call draws the figures again from the fit that it is
given and replaces the earlier files, whatever `outputs.overwrite` says.
`build_psf()` draws the diagnostics of the PSF by itself, in
`psf/diagnostics/`, when it builds a PSF rather than loading an accepted one,
and `simulate()` draws there the profile of the Gaussian PSF of a simulation.

## Drawing a saved fit again

The figures of a finished fit of one image are drawn again without fitting it
again, also those of a fit made by version 0.8.0:

```python
from baymorph.pipeline import (
    load_real_fit_products,
    run_corner_diagnostics,
    run_radial_profile_diagnostics,
    run_residual_map_diagnostics,
)

config = "configs/galaxy.yaml"
fit = load_real_fit_products(config, "single_sersic")

run_corner_diagnostics(config, fit)
run_residual_map_diagnostics(config, fit)
run_radial_profile_diagnostics(config, fit)
```

Each function replaces its figure in the folder of the fit and touches none of
the results. `config` is the configuration of the fit (see
[Results](RESULTS.md#reading-results-later)). For a fit made with
`baymorph run --mode fast` give the `config_resolved.yaml` saved in its folder,
which records the mode; `allow_unreliable=True` reads a fast fit that failed its
checks. `baymorph run` does not draw the fit of another version again: it
stops, or fits the model again when `outputs.overwrite` is true.

A fit made before version 0.8.1 does not record the bounds of its priors, so
the contours of a posterior that presses on one of them go on a little beyond
it. Give the bounds to `fit.corner`, one pair or None for each parameter in the
order of `fit.posterior.parameter_names`; the centre is in pixels of the cutout:

```python
bounds = {"n": (0.5, 6.0)}

fig, axes, _ = fit.corner(
    bounds=[bounds.get(name) for name in fit.posterior.parameter_names]
)
fig.savefig("corner_with_bounds.pdf", bbox_inches="tight")
```

Three kinds of fit have only their corner plot drawn again. For a joint fit of
several images, and for a fit of version 0.7.0 or earlier, whose preparation is
refused, use `corner_plot` with their `posterior.npz`, as below; the
hierarchical and wavelength parameters of a joint fit are then drawn in their
sampled coordinates. For the fit of a project that was moved to another
directory, whose preparation is refused too, load it with
`allow_other_configuration=True` and call `fit.corner()`.

The radial profile of a fit of version 0.7.1 with a Gaussian PSF must not be
drawn again: its model would be drawn with the present PSF, which includes the
response of the pixel, and would not be the model that was fitted. Fit such an
image again.

## Plotting in a notebook

The functions of `baymorph.plotting` draw the same figures in a notebook
and return the Matplotlib figure, so that you can change it or save it.

**An image**, on a logarithmic scale:

```python
from baymorph.plotting import plot_log_image

fig, ax = plot_log_image(image.prepared_data, title="Prepared cutout", show=True)
```

**Data, model and residuals**, over the pixels used by the fit:

```python
import numpy as np
from baymorph.plotting import plot_log_data_model_residual

used = np.isfinite(fit.norm_residual)
data = np.where(used, fit.best_model_image + fit.residual, np.nan)

fig, axes = plot_log_data_model_residual(
    data,
    fit.best_model_image,
    norm_residual=fit.norm_residual,
    title="galaxy",
    show=True,
)
```

**The corner plot** of the posterior, with LaTeX labels for the parameters:

```python
fig, axes, _ = fit.corner()
```

or, from any posterior, including one loaded from disk:

```python
from baymorph.plotting import corner_plot

bounds = posterior.diagnostics.get("prior_bounds", {})

fig, axes, _ = corner_plot(
    posterior.equal_weight_samples.T,
    parameter_labels=posterior.parameter_names,
    bounds=[bounds.get(name) for name in posterior.parameter_names],
    truths=None,          # or a list of true values, for a simulation
    title="galaxy",
)
```

The contours of a two-dimensional panel bound highest-density regions: the
regions of highest density that hold 68.27, 95.45 and 99.73 per cent of the
samples, from the darkest to the lightest. These are the probabilities of a
Gaussian within one, two and three standard deviations, and `sigma` chooses
others. The 68.27 per cent region of two parameters is wider than their two
intervals: for a Gaussian posterior it reaches 1.52 standard deviations along
each parameter, and the ellipse of one standard deviation holds 39.35 per
cent. The shaded intervals of the diagonal panels hold the same probabilities
in one dimension, but they are the central intervals of the tables, between two
quantiles, also when the posterior has several solutions: they may then shade
the empty gap between two of them, which the contours leave out. State both
definitions in the caption of the figure, and say there that a gap is shaded
when one is.

The share is counted on the samples, so it is right whatever the shape of the
posterior. The probability of the posterior itself inside a contour is as good
as the samples are many: on simulated posteriors it was up to 3 points below
the stated one with 400 independent samples, and within 1 point from 1000.

The shape of the regions is that of a histogram smoothed over three bins along
each parameter (`smooth_2d`). The smoothing follows the correlation of the two
parameters, so that the narrow ridge of two correlated ones, such as the flux
and the effective radius, is not widened: for Gaussian posteriors of any
correlation up to 0.98 the regions had the right area within 3 per cent, from
4000 samples. Two kinds of posterior are still drawn too wide. A curved ridge:
the first two regions of a simulated one had 1.3 and 2.0 times their true
area. And a mode narrower than about three bins, as when another mode lies far
away, which is drawn as wide as the smoothing: raise `bins` to see its width.
The curve of a diagonal panel has the same limit, set by `kde_bw_method`.
Without any smoothing the shares are only approximate.

A contour closes inside the panel, unless the posterior presses on a bound of
its prior: it then ends on the edge of the panel, which is that bound, and
there the curve of the diagonal panel keeps its height. `fit.corner()` and
the corner plot of `diagnostics()` take the bounds that the fit records in its
diagnostics; `corner_plot` takes them as `bounds`, a pair or None for each
parameter. Without them, as for a fit saved by an earlier version, the
contours go on a little beyond a bound.

Samples that have weights, as those of another code, are drawn with
`corner_plot(samples.T, weights=weights)`, one sample in each row of `samples`.

The limits of every panel hold the samples and the contours: a true value
outside them is clipped and does not widen the panels, so each marginal lines
up with the contours below it. `write_medians=True` writes the median and the
one-sigma interval of each parameter in the title of its diagonal panel,
and keeps the label given by `title`. For a periodic parameter, one whose
prior is uniform over the period that the model declares (see
[Results](RESULTS.md#parameter-estimates)), the median, its lines and the
written interval are taken on the branch of the posterior, as in its
summary: a position angle whose posterior straddles the end of the range
has its median where the posterior lies, not between the two ends. The
shaded credible intervals of its diagonal panel are taken on the same
branch and shaded modulo the period, so an interval that crosses an end of
the range is shaded at both ends. `fit.corner()` and the corner plot of
`diagnostics()` pass the periods that the fit records; `corner_plot` takes
them as `periods`, one entry per parameter, either None or
`{"period": ..., "lower": ...}`. The one- and two-dimensional marginals
and the contours are still drawn on the range of the prior, so a posterior
that straddles its end appears at both ends. For a simulated image, the corner
plot of `diagnostics()` marks the true values. For a parameter whose
period the model declares, a position angle or the phase of the spiral arms
(see [Fitting](FITTING.md#the-inference-mode)), a true value is moved onto
the period that starts at the lower bound of its prior, where the
posterior of a correct recovery lies. The corner plot of a joint fit of
several images marks no true values, and draws each hierarchical or
wavelength parameter once per image, as `<name>__<image>` (see
[Several Observations](MULTI_OBSERVATION.md#results)).

**The radial profile**, once `runner.radial_profile()` or
`runner.diagnostics()` has measured it:

```python
fig, axes = fit.radial_profile()
```

Before either has run, `fit.radial_profile()` raises an error that names the two
methods. For products loaded with `load_real_fit_products`, call
`run_radial_profile_diagnostics` first, which measures it too.

The annuli are ellipses about the centre of the best model, and the radius is
their semi-major axis. Each component of a model has its own ellipse. When
there are several, the annuli take the axis ratio and the position angle of
the component that gives the most light to the outskirts, the pixels outside
the isophote that holds 90 per cent of the light of the best model on the
image. The light decides and not the radius, because a larger component, such
as a ring, may be too faint to dominate there. When two components are nearly
equal there, a larger cutout can change the choice. The rule was tested on
simulated galaxies without PSF and noise, against the component that is the
brightest at most radii between the half-light radius of the galaxy and twice
the radius that holds 90 per cent of its light. It chose that component in
92.9 per cent of 532 galaxies with a bulge and a disc, and in 89.35 per cent of
10640 with a ring too, just below the target of 90 per cent.

The radius axis names the component, as in `(disk ellipses)`, and so does
`fit.profile_component`; the title in the metadata of the PDF, PNG or SVG file
of `diagnostics()` gives it with the centre, the axis ratio and the position
angle. In a joint fit each image has its own choice, since the light of the
components changes with the band.

The upper panel shows the median of each annulus on a logarithmic scale; an
annulus whose median is zero or negative, common in the outskirts where the
noise dominates, cannot be drawn there and is marked by an open triangle
just above its lower edge. The bar of the pixel range goes down to that edge
where the 16th percentile is zero or negative. The panel ends one dex below
the faintest median and the model: the curve of a component that is fainter,
such as a ring away from its crest, leaves it. The curve of the best model is
its median in each annulus. Where the light changes along an annulus the mean
lies off that curve, also for a correct model: above it by up to 0.1 dex for a
simulated bulge on the ellipses of an inclined disc. Compare the data with the
model in the lower panel, whose points are measured on the residual image and
are not the distances between the points and the curve above.

The lower panel shows the data less the best model. The residual image is
measured on the same annuli as the upper panel, and the median and the mean of
its pixels are drawn in units of their errors, whatever the sign of the median
above; the light grey band marks one unit, `±1σ` in the legend. A correct model
lies at zero, also where its light changes along an annulus, as where a round
bulge crosses the ellipses of an inclined disc. The darker band, with its median
in black, is that of the posterior, measured in the same way: the galaxy of
every posterior sample less that of the best model, without the residual
background, in units of the error of the median. The vertical range covers every
residual up to 10 units, and never less than 3. A larger residual is drawn at
10, as a triangle that points outwards with the colour and the fill of its
point.

`σ` is the standard error of the quantity drawn, for the noise of the
likelihood. The noise `s` of a pixel is that of the sky and, with an effective
gain, the Poisson noise of the best model, and the noise of two pixels has the
correlation `ρ` of the sky (see [Sky and Noise](SKY_AND_NOISE.md)). For an
annulus of `N` pixels, with the sums over all its pairs of pixels, each pixel
with itself included:

- the error of the mean is the square root of the sum of `s_i s_j ρ_ij`,
  divided by `N`;
- the error of the median is the square root of the sum of `arcsin(ρ_ij)`,
  divided by the sum of `1/s_i`.

For independent pixels of equal noise they are `s/√N` and `√(π/2) s/√N`. The
second holds for many pixels, and is up to a quarter too large for a few. On
simulated galaxies drawn with their true parameters, with one, two and three
components and with white and correlated noise, the points scattered about zero
by 0.99 to 1.02 units at small, middle and large radii.

The figure is drawn at the best fit, which follows part of the noise: in the
first annuli the points of a correct model scatter by 0.5 to 0.9 units, less
than one. The posterior band measures that same part, so do not add its width
to `σ`. With some fifty annuli, one of the means lies beyond 3 units by chance
in about one figure of seven. With correlated noise neighbouring points are
correlated too, by 0.25 to 0.5 in simulations, so several in a row on the same
side are not independent signs of a wrong model.

Three things that `σ` does not hold move the points of a real galaxy:

- a component that the model lacks. In three images of a simulated bulge and
  disc, each with a quarter of the sky noise of the one before, the best single
  Sérsic profile left points at up to 3, 9 and 19 units;
- structure of the sky wider than its correlation kernel, which ends at 8
  pixels. With an rms of a tenth of the noise of a pixel it raised the scatter
  of the outer points to 1.2 units in the median and 1.3 in the mean; with half
  of that, to 1.05 at most;
- the uncertainty of the sky scale, of its correlation and of the gain, which
  the likelihood takes as fixed.

Points at zero do not prove that the model is right: look at the residual image
too. An annulus averages over its whole ellipse, and what is brighter on one
side and fainter on the other cancels: at the noise of the second image, two
spiral arms of 30 per cent of the disc, or a dust lane on one side, moved no
point by more than 3 units, although the arms were visible in the residual
image. Nor do they prove the PSF: one 3 per cent too wide moved no point by more
than 2 units, because the radius, the index and the light of a nucleus take up
the difference.

In a paper, give the figure the full width of the page (`figure*`): its text is
then about 7 pt high, and 3.5 pt in one column.

`fit.radial_profile()` shows the same residuals, without the pixel ranges, the
means and the posterior band. `plot_radial_profile_diagnostics` draws them when
it is given `profile_residual`, which `radial_residual_from_image` of
`baymorph.analysis.radial_profiles` measures. Without it, the lower panel is
the fractional residual of the medians, `(I - I_ML) / I_ML`, which departs from
zero also for a correct model of several components: judge such a galaxy on the
residuals in units of their errors.

## The BayMorph style

Every BayMorph figure uses the same style: text typeset with LaTeX in
Computer Modern, thick axes, ticks pointing outwards with minor ticks, and
panels of 15 x 15 inches with 35-point text, which keeps the proportions of a
figure in a paper. BayMorph therefore needs a TeX distribution (`latex` and
`dvipng` on the `PATH`) to draw figures. They are drawn by the diagnostics,
which `baymorph run` draws unless `--no-diagnostics` is given and
`runner.run()` only with `diagnostics=True`, by `build_psf()` and by the
observation advisor when it builds a PSF, and by `simulate()`: a run
without diagnostics still needs LaTeX when it builds a PSF or simulates an
image with one. Where LaTeX is not available, set the environment variable
`BAYMORPH_USETEX=0` (or pass `usetex=False` to `make_plot`): the figures
then use Matplotlib's own Computer Modern fonts.
Use the style for your own figures with `make_plot`, which works like
`matplotlib.pyplot.subplots`:

```python
from baymorph.plotting import make_plot

fig, ax = make_plot()                     # one panel
fig, axes = make_plot(nrows=1, ncols=3)   # three panels, axes flattened

ax.plot(radius, profile)
ax.set_xlabel(r"$R\,/\,R_e$")
```

`set_plot_style()` applies the style to Matplotlib, and `style_axes(ax)`
styles existing axes.
