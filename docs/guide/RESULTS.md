# Results

`fit()` returns the fit products of the model. The posterior is in
`fit.posterior`:

```python
fit = runner.fit()
posterior = fit.posterior

posterior.parameter_names
# ['flux', 're', 'n', 'q', 'theta', 'x0', 'y0', 'background_level']
```

## Parameter estimates

```python
posterior.summary("re")
# {'q16': 14.80, 'median': 15.01, 'q84': 15.22}
```

`summary()` gives the weighted median and the 16th and 84th percentiles of
the marginal posterior, the usual 68 percent credible interval. On the
example image, whose galaxy has a true effective radius of 15 px, the fit
gives `re` = 15.01 (+0.21/−0.21) px.

The quantiles place each sample at the middle of its weight in the
cumulative distribution and interpolate linearly between samples (with equal
weights, this is the Hazen rule of `numpy.quantile`). The validation helpers
of `baymorph.validation` use the same rule. Samples and weights must be
finite: a posterior with a NaN or infinite sample is refused when it is
built, with the names of the parameters that hold one.

Every model declares the period of its position angles, π, and
`bulge_disk_spiral` also that of the phase of its arms, π. The fit of one
image gives it to each of these parameters. A joint fit of several images
gives it to a shared angle and to the angle of each image of an independent
coupling, such as `position_angle` and `position_angle__g` in the sky frame,
but not to an angle with a hierarchical or wavelength coupling (see
[Several Observations](MULTI_OBSERVATION.md#limits)). A
parameter with a declared period whose prior is uniform over one period,
such as `theta` from −π/2 to π/2, is periodic: a posterior near the ends of
the range lies on both of them, where linear quantiles mean nothing. Its summary is taken on the branch of the posterior: the
circle is cut opposite the shortest arc that holds 99.9 percent of the
weight, the median is given in the range of the prior, and `q16` and `q84`
on either side of it, so a bound may fall outside the range. The summary of
such a parameter also gives `period`, `resultant_length`, the modulus of the
weighted mean of exp(2πi(θ − lower)/period), and `constrained`. A posterior
that does not cross the end of the range keeps its linear quantiles.
`constrained` is a flag only: it is false when the resultant length is
below 0.5, a posterior spread over the period, whose summary is still taken
on a branch but locates nothing, and true otherwise. The fit records the period and
the range of these parameters with its result, in `posterior.npz`. A result
saved by an earlier version of BayMorph records none, so its summaries stay
linear.

A table of every parameter:

```python
from astropy.table import Table

Table(rows=[
    {"parameter": name, **posterior.summary(name)}
    for name in posterior.parameter_names
])
```

| Attribute | Content |
| --- | --- |
| `posterior.median_parameters` | the posterior median of every parameter, the median of `summary()` |
| `posterior.best_parameters` | the sample of highest likelihood |
| `posterior.samples`, `posterior.weights` | the weighted posterior samples and their normalized weights |
| `posterior.equal_weight_samples` | samples of equal weight, derived from the weighted ones, for plotting |
| `posterior.effective_sample_size` | the effective number of independent samples |

Units follow the parameter: fluxes and the background in image units, radii
and positions in pixels of the cutout, angles in radians. The
[Models](../models/index.md) pages give each one.

!!! note "Weighted samples"

    The samplers and the fast mode return samples with weights.
    Summaries, intervals and evidences are computed from the weighted
    samples, which are the result of the fit; the equal-weight samples are
    a convenience for plots.

## Evidence and goodness of fit

```python
posterior.logz, posterior.logz_error   # natural log of the evidence
fit.reduced_chi2, fit.ndof             # 0.994 with 62160 degrees of freedom
```

The log-evidence is used to compare models fitted to the same image (see
[Bayesian Inference](../theory/BAYESIAN_INFERENCE.md#the-evidence-and-model-comparison));
on its own it has no meaning. It also depends on the priors: when the
posterior of a parameter lies well inside its prior, a prior narrower by a
factor raises the evidence by the logarithm of that factor. Compare models
with the same priors on the parameters they share; where the default priors
of two models differ, the model pages say so. The
reduced chi-square is the quadratic form of the noise model divided by the
degrees of freedom: close to 1 when the model and the noise model describe
the image, larger when the galaxy has structure the model lacks or the
noise model misses something.

A fit of the [fast mode](FITTING.md#the-inference-mode) computes no
evidence: `posterior.logz` and `posterior.logz_error` are `None`. It carries
instead the verdict on its approximation, in
`posterior.diagnostics["reliable"]` and `posterior.diagnostics["flags"]`,
the same verdict that `fit_summary.txt` and `fit_summary.json` record.

## Posteriors against a prior bound

When the posterior of a parameter presses against a bound of its prior, its
median, its interval and the evidence depend on where the bound was put.
After the fit of one image run from a configuration, in either inference
mode, BayMorph checks every parameter and writes the verdict in
`fit.summary()["prior_boundary_diagnostics"]` and in `fit_summary.json`.
A parameter is flagged, with a warning, when posterior mass lies outside
the prior, when at least 1 % of it lies within 0.1 % of the prior range
from a bound, or when the posterior density next to a bound reaches
exp(−2), about 0.14, of its peak. The last test compares the
posterior with itself, so it flags a posterior cut by a bound however wide it
is: a Gaussian posterior is flagged when its peak lies within about 2.3
standard deviations of a bound. Positions are measured in the coordinates of
the prior, linear for a uniform prior and logarithmic for a log-uniform one,
and the bounds are read as the fit reads them, so `5e3` written in YAML is
the number 5000. A parameter that cannot be checked against a bound, for
instance one with a normal prior, is listed under `not_evaluated_parameters`
with the reason; so is a periodic position angle whose prior covers its
whole period, whose bounds are not boundaries.

A normal prior has no bound, but a posterior far in one of its tails means
that the data contradict it. For every normal prior BayMorph records the
posterior weight more than 7 standard deviations below its mean and the
weight more than 7 standard deviations above it, under `prior_data_conflict`
in the same diagnostics, with its own status and its own flagged
parameters, and warns when either weight reaches 1 %. The threshold lies
below the reach of the samplers that map the unit cube, Nautilus, Dynesty
and the fast mode: a double resolves 1 − u only down to 2⁻⁵³, so they reach
from −38.47 to +8.21 standard deviations about the mean, and above about +8
the values they can draw are few and coarsely spaced. pocoMC samples the
normal distribution itself and has no such limit. The flag sees only a
conflict of 7 standard deviations or more: its absence does not show that
prior and data agree. For a posterior close to Gaussian and no wider than
the prior, a parameter that is not flagged has at most 2e-4 of its weight
beyond the reach of +8.21 standard deviations.

The joint fit of several images runs both checks too, with the same
warnings, on the posterior that its corner plot draws. A shared parameter is
checked under its name, and an independent one as `<name>__<image>` against
the prior of that image. A hierarchical or wavelength-coupled parameter is
checked as its value in each image, `<name>__<image>`, against its declared
prior, which is the prior of that value in every image. Its correlation and
latent coordinates are not checked. A position angle whose prior covers its
whole period is left out in every coupling. The verdict is in
`result.summary()["prior_boundary_diagnostics"]`, in
`result.posterior.diagnostics["prior_boundary_diagnostics"]` and in the
joint `posterior.npz` and `fit_summary.json`.

## Images

| Attribute | Content |
| --- | --- |
| `fit.best_model_image` | the model at the best sample, on the cutout |
| `fit.residual` | data minus model |
| `fit.norm_residual` | the residual divided by the noise of each pixel; `NaN` on masked pixels |

`fit.summary()` collects the model name, the fit statistics, the evidence,
the best parameters and the noise model that was used.

## Correlated parameters

The flux, the effective radius and the Sérsic index are strongly correlated:
a brighter, larger, more concentrated profile can look much like a fainter,
smaller one. Read them together, with the corner plot of
[Plotting](PLOTTING.md), rather than one at a time. When you know the truth,
as in a simulation, `mahalanobis_distance` measures how far it lies from the
posterior while accounting for the correlations:

```python
truth = {"flux": 4.0e5, "re": 15.0, "n": 2.5}
posterior.mahalanobis_distance(truth)
# {'parameters': [...], 'distance_squared': ..., 'distance': ...,
#  'dof': 3, 'p_value': ...}
```

A position angle whose period the fit records is measured on the branch of its
posterior, as in `summary()`, so its true value may be written with any number
of half turns.

## Reading results later

Every fit writes its products to `fits/<model>/` in the run directory
(`fits/<model>/fast/` in the fast mode), and the weighted posterior to
`posterior.npz`. In a new session, load it with:

```python
from baymorph import InferenceResult

posterior = InferenceResult.load("runs/galaxy/fits/single_sersic/posterior.npz")
```

`posterior.save(path)` writes the same archive elsewhere and returns its
path. A name without `.npz` gets the suffix, and the returned path
includes it: `posterior.save("galaxy_fit")` writes and returns
`galaxy_fit.npz`.

To read back all that `fit()` returned, give the configuration of the fit and
the name of the model:

```python
from baymorph.pipeline import load_real_fit_products

fit = load_real_fit_products("configs/galaxy.yaml", "single_sersic")
```

It reads only a fit that was completed, one with its `COMPLETE.json`, and made
with this configuration: when the configuration was changed after the fit, it
stops and names the entries that differ from the `config_resolved.yaml` saved
with the fit. What cannot change the fit of the model is not compared: the
other models and their priors, the figures, the output directory and the
settings of the other inference mode. The image and the mask must be the same
files, reached through a link or not, and the preparation still that of the
image.

`allow_other_configuration=True` reads the fit anyway, without a look at the
preparation. The fit of a project that was moved to another directory needs it,
because its files are no longer those that the fit names, and so may a fit of
an earlier version, when a default has changed since.

The images are NumPy files in the same directory, read with `numpy.load`,
and `fit_summary.json` holds the statistics and the evidence. Every file is
described in [Output Files](../reference/OUTPUT_FILES.md).
