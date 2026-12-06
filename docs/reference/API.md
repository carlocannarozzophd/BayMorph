# Python API

Everything an analysis needs is imported from the top-level `baymorph`
package, and the figures from `baymorph.plotting`. The other modules, such
as `baymorph.pipeline`, `baymorph.fitting` or `baymorph.rendering`, are the
internals of the package and may change between versions.

## Running an analysis

**`BayMorphRunner(config, *, verbose=True)`** runs an analysis from a YAML
path or a configuration dictionary. See [The Runner](../guide/RUNNER.md).

| Member | Description |
| --- | --- |
| `run(*, diagnostics=False)` | Run every stage; returns the fit products. |
| `simulate()` | Make the synthetic image of a `simulation` section. |
| `prepare_image()` | Cut out, mask, subtract the sky, measure the noise. |
| `select_psf_candidates()`, `build_psf()` | Select the PSF stars and build the kernel. |
| `fit()` | Fit every model of `fit.models`; unless `outputs.overwrite` is true, a finished fit made with the same configuration, BayMorph source and library versions is reloaded instead. A dictionary by model name for several models. |
| `set_inference_mode(mode)` | Select the inference mode of the next fit, `"evidence"` or `"fast"`, in place of `fit.mode`; `"fast"` is refused for a joint analysis and with an enabled model comparison. `baymorph run --mode` calls it. |
| `diagnostics()`, `corner()`, `residual_maps()`, `radial_profile()` | Write the diagnostic figures. |
| `image`, `psf_candidates`, `psf`, `results`, `simulation` | The products of the stages already run. |
| `run_dir` | The run directory, `outputs.root/object.name`. |

## Writing configurations

**`make_config_from_fits(fits_path, *, target_position, ...)`** returns a
configuration for one FITS image, and writes it when `output_path` is
given. Its keyword arguments are `hdu`, `calibration`, `region`, `output_path`,
`object_name`, `model_name`, `model_priors`, `likelihood`, `background`,
`sampler`, `outputs_root`, `overwrite`, `cutout_mode`, `fixed_size`,
`psf_type`, `gaussian_fwhm_pixels`, `psf_max_peak`, `psf_min_peak`,
`psf_point_source_screen` and `preparation`. See
[Writing a Configuration](../guide/CONFIGURING.md).

**`ObservationAdvisor(fits_path, *, target_position=None, hdu=None, calibration=None, online=True, region=None)`**
inspects one image and proposes a configuration for review. `target_position`
is `(x, y)` or `{"x": ..., "y": ...}` in pixels of the whole image, `"center"`,
or `{"ra": ..., "dec": ...}` on the sky (ICRS), which the advisor converts to
pixels through the celestial WCS of the header; `make_config_from_fits`
takes the same forms and writes pixels. `calibration`
declares calibration quantities, `online=False` keeps it from asking a
calibration service for a quantity that the header lacks, and `region` sets
the working region of a large image, as `data.region`: the inspection reads
only that region, about the target or, before a target is set, about the
centre of the image.

| Member | Description |
| --- | --- |
| `ObservationAdvisor.from_project(fits_path)` | Create an advisor, with paths relative to the project, which is searched for from `start`, by default the current directory, toward its parents; it takes the same keyword arguments. |
| `header_report()` | The quantities read from the header, with their values, units, statuses and sources, as a table to print, and what each calibration service that serves the image was asked and answered. |
| `select_target()`, `set_target_position(x, y)` | Choose the target, by clicking or explicitly. |
| `inspect()`, `summary()` | Measure header metadata and image diagnostics, as an `ObservationInspection`, and summarize them as text to print. |
| `prior_guidance(model_name)` | The prior family of every parameter of any of the ten models and the rule that proposes it, as a dictionary of `PriorGuidance` objects by parameter. |
| `measure_fixed_inputs(...)` | Prepare the image and build its PSF, and return the sky scale, the measured sky level, the cutout, and the FWHM and noise-equivalent area of the PSF as `FixedInputs`. |
| `propose_config(...)` | Propose every prior of one model (`model_name`) or of several (`models`) from the header, physics and the fixed inputs, and build an `ObservationConfigProposal` in memory. |

`ObservationConfigProposal.summary()` lists the proposal, the source of
every prior and its warnings, `config` holds it, `models` names its
models, `provenance` records where each value comes from, and
`write(accept=True)` writes the YAML with the report `report_path` beside
it. Writing again keeps a report that differs only in when a calibration
service was asked, in the verbatim text of the error a failed request met,
or in whether the advisor was online; an existing different file is
replaced only with `overwrite=True`, and the refusal names the keys that
differ.

**`make_multi_parameters(model, observations, *, target_centers, prior_bounds, shared, ...)`**
and **`make_multi_observation_config(observations, *, target_positions, parameters, output_dir, ...)`**
build a joint analysis. See [Several Observations](../guide/MULTI_OBSERVATION.md).

## Results

**`RealFitProducts`** is what `fit()` returns for one model.

| Member | Description |
| --- | --- |
| `posterior` | The `InferenceResult`. |
| `best_parameters` | The parameters of the sample of highest likelihood. |
| `best_model_image`, `residual`, `norm_residual`, `noise` | The model, the residuals and the sky noise, on the cutout. |
| `chi2`, `ndof`, `reduced_chi2` | The goodness of fit. |
| `summary()` | Model, statistics, evidence, best parameters and noise model. |
| `corner(parameter_labels=None, **kwargs)` | Draw the corner plot. |
| `radial_profile(ax=None)` | Draw the radial profile, once the diagnostics have measured it. |

**`InferenceResult`** holds the weighted posterior and the evidence, whatever
the sampler.

| Member | Description |
| --- | --- |
| `parameter_names` | The parameters, in sampling order. |
| `samples`, `weights` | The weighted samples and their normalized weights. |
| `equal_weight_samples` | Equal-weight samples derived from them, for plots. |
| `summary(name)` | Weighted median and 16th and 84th percentiles of one parameter. A position angle whose range the fit recorded with the result, because its model declares its period and its prior is uniform over that period, is summarized on the branch of its posterior, with its period and resultant length. |
| `median_parameters`, `best_parameters` | Posterior medians, periodic angles on their branch, and the sample of highest likelihood. |
| `effective_sample_size` | The effective number of independent samples. |
| `logz`, `logz_error`, `evidence_method` | The natural log of the evidence, its uncertainty and how it was computed. |
| `mahalanobis_distance(reference)` | The distance of a reference point, such as a simulation truth, from the posterior, accounting for correlations. |
| `diagnostics`, `provenance` | Mappings of what the fit measured about itself, such as whether a fast fit is reliable and its flags, and of how it was made, such as the sampler settings and the seed. |
| `save(path)`, `InferenceResult.load(path)` | Write and read a posterior file, such as `posterior.npz`. `save` returns the path of the file written, which ends in `.npz`: the name is kept when it ends so, and `.npz` is appended otherwise. |

`PosteriorSamples` and `EvidenceEstimate` are the two parts of an
`InferenceResult`, available as its `posterior` and `evidence` attributes.

## Simulations

| Name | Description |
| --- | --- |
| `SyntheticSersic(flux, re, n, q, theta, x0, y0)` | A Sérsic galaxy to simulate; `theta` in radians. |
| `make_observation(galaxy, shape, sky, psf_fwhm, poisson_noise, read_noise_sigma, seed)` | A synthetic image, returned as a `SyntheticObservation`. |
| `SyntheticObservation` | The image, its noise-free stages and the truth; `to_fits(path)` writes it. |
| `GaussianPSF(fwhm)`, `EmpiricalPSF(kernel_array, ...)` | PSF objects. |

See [Simulated Images](../guide/SIMULATIONS.md).

## Plotting

From `baymorph.plotting`; see [Plotting](../guide/PLOTTING.md).

| Function | Draws |
| --- | --- |
| `plot_log_image(image, title="", ...)` | One image on a logarithmic scale. |
| `plot_log_data_model_residual(data, model, noise=None, ..., *, norm_residual=None)` | Data, model and residuals. |
| `corner_plot(parameters, sigma=None, parameter_labels=None, ..., truths=None, ...)` | A corner plot. |
| `plot_radial_profile_diagnostics(radius, profile_data, profile_model, ...)` | A radial profile with its residuals. |
| `make_plot(nrows=1, ncols=1, ...)` | A figure in the BayMorph style. |
| `set_plot_style()`, `style_axes(ax)` | Apply the BayMorph style. |

## Advanced

The model and data classes `SersicModel`, `DoubleSersicModel`,
`CompositeModel`, `ConvolvedModel`, `Observation`, `ObservationMetadata` and
`ImageData` let you render models and handle images directly, outside a
configured analysis.

The model-screening interface, `SingleObservationModelAdvisor` with
`SingleObservationScreeningResult`, `ModelScreeningReport`,
`ModelScreeningScore`, `ModelScreeningClassifierArtifact` and
`load_model_screening_classifier`, ranks models from image features with a
trained classifier. No validated classifier is distributed with BayMorph,
and a screening score is never a Bayesian evidence: the model to fit stays
your decision.

`interval_precision`, with its result `IntervalPrecision`, in
`baymorph.fitting.fast`, estimates by a bootstrap the Monte Carlo error of the
ends of the 68 % and 95 % credible intervals of any weighted draws, as the
fast mode does for its own draws (see
[Fitting](../guide/FITTING.md#the-inference-mode)). An inference problem
declares through its `extension_domain` method the domain in which the fast
mode may draw flagged first draws again. The problem that the pipeline
builds for the fit of one image declares that of `fast_extension_domain`, in
`baymorph.models.validated_domains`. Any other problem, a joint one or an
`ImageInferenceProblem` built without its `extension_domain` argument,
declares none, and its flagged first draws are never drawn again.
Through its `precision_quantities` method, which returns a
`PrecisionQuantities` (in `baymorph.fitting.problem`) or None, a problem
declares the quantities whose interval ends the fast mode judges; with None,
the default, every parameter is judged. An `ImageInferenceProblem` built
with `ellipses`, pairs of a sampled axis ratio and position angle, declares
for each the two components of its ellipticity in place of the angle. The
problem that the pipeline builds for the fit of one image takes the
ellipses of the geometry contract of its model (`sampled_ellipses`, in
`baymorph.models.geometry`, beside `ellipticity_components` and
`ellipticity_names`).

`baymorph.analysis.sky_field` gives the widths that a large-scale sky field
adds to the values of the fit of one image whose sky correlation was
estimated by `field_separated`: `estimate_sky_field` measures the field on a
region about the target, and `sky_field_uncertainty` finds the
maximum-likelihood estimate from the posterior median and returns its widths
with the field and without it (see
[Noise Models](../models/NOISE.md#widths-with-a-large-scale-sky-field)).

## The stages of the new preparation

The modules of `baymorph.preparation` hold the stages of a new preparation
of the image: each stage is a function that takes the products of the
stages before it and returns its own, with a record of what it measured and
decided. The configuration, the runner and the command line still use the
current preparation: these stages are reached only from a script.

The script below runs them on one image, from the opening to the fitting
mask and the sky. Positions are in pixels of the whole image, counted from
0, `x` along the columns.

```python
from baymorph.preparation.cutout import resolve_cutout
from baymorph.preparation.masks import excluded_pixels, fitting_mask
from baymorph.preparation.opening import open_image
from baymorph.preparation.sky import measure_sky
from baymorph.preparation.target import resolve_target

opened = open_image("galaxy.fits", project_root=".")
target = resolve_target(opened, {"x": 300.0, "y": 300.0})
cutout = resolve_cutout(opened, target, mode="auto")
excluded = excluded_pixels(opened, cutout)
sky = measure_sky(opened, cutout, excluded)
mask = fitting_mask(cutout, excluded, sky)

rows, columns = mask.slices
data = opened.pixels[rows, columns] - sky.level
excluded_from_fit = mask.pixels
scale = sky.scale
```

A fit takes three things from these stages: `data`, the pixels of the
cutout less the level of the sky at the target position (the gradient of
the sky, `sky.gradient`, is measured but not subtracted);
`excluded_from_fit`, the fitting mask on the same pixels, `True` =
excluded; and `scale`, the scale `s` of the noise of the sky. The noise
model of a fit also needs the correlation of the sky noise and the
effective gain, which these stages do not measure. The `record` of each
stage's result says what it measured and decided, and `product()` returns
it for the product store; the `warnings` of the cutout, the excluded
pixels, the sky and the fitting mask say what to check before a fit.

## Stability

BayMorph is a work in progress (pre-1.0): the names on this page are its
public interface, but they, their arguments and defaults, and the output
files may still change between versions, and the changelog of the repository
records every notable change. A change that corrects a scientifically wrong
behaviour takes priority over compatibility.
