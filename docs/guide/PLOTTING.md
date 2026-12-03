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
fit loaded from disk is plotted with the functions below. `build_psf()`
draws the diagnostics of the PSF by itself, in `psf/diagnostics/`, when it
builds a PSF rather than loading an accepted one, and `simulate()` draws
there the profile of the Gaussian PSF of a simulation.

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

fig, axes, _ = corner_plot(
    posterior.equal_weight_samples.T,
    parameter_labels=posterior.parameter_names,
    truths=None,          # or a list of true values, for a simulation
    title="galaxy",
)
```

The limits of every panel are set by the samples: a true value outside
them is clipped and does not widen the panels, so each marginal lines up
with the contours below it. `write_medians=True` writes the median and the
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

Before either has run, and for products loaded with
`load_real_fit_products`, `fit.radial_profile()` raises an error that names
the two methods.

The upper panel shows the median of each annulus on a logarithmic scale; an
annulus whose median is zero or negative, common in the outskirts where the
noise dominates, cannot be drawn there and is marked by an open triangle
just above its lower edge. In the figure of `diagnostics()` the lower panel
shows the residual of every annulus in units of the error of its median,
`(I - I_ML) / sigma`, whatever the sign of the median, so the residuals of a
correct model scatter about zero within a few units at every radius; the
grey band marks one unit. The error is that of the median of the annulus
pixels taken as independent, `sqrt(pi/2)` times half their 16-84 % range over
the square root of their number: pixels correlated by the PSF or by the noise
make it too small, and the light gradient across an inner annulus makes it
too large. The residual of the mean of each annulus is drawn in units of its
own error, `sigma / sqrt(pi/2)`, and the posterior band in units of `sigma`.
The vertical range covers every residual, from 3.5 to at most 10 units.
`fit.radial_profile()`, which has no pixel ranges, shows the fractional
residual `(I - I_ML) / I_ML` of every annulus where the model is positive
instead. A residual beyond the range is marked by an open triangle on the
edge it points to, and the legend sits beside the panels.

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
