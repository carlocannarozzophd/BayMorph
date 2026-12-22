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
| `corner_plot(parameters, sigma=None, parameter_labels=None, ..., truths=None, ..., periods=None, bounds=None, weights=None)` | A corner plot. |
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

An inference problem can also help
[the search of the fast mode](../guide/FITTING.md#the-search-of-the-fast-mode),
through five methods of `InferenceProblem`, in `baymorph.fitting.problem`. The
fast mode only asks, and every default means that the problem does not say.
They decide where the climbs start and how fast they go, and never change the
prior, the likelihood or the posterior.

| Method | Returns | By default |
| --- | --- | --- |
| `whitened_residuals(theta)` | `(w, c)`: the residuals of a Gaussian likelihood, transformed to unit variance and no correlation, in one dimension and always in the same order, and its normalization, so that `log_likelihood(theta)` is `-0.5 * w @ w + c` up to rounding. A climb is then a least-squares fit. | None: the climbs use BFGS |
| `signal_to_noise()` | the absolute value of every datum over its noise, in the order of the residuals, which weights the first steps of a climb | None: those steps are not weighted |
| `whitened_derivatives(theta, displaced)` | the first-order changes of `w`, one column for each row of `displaced`, and of `c`, from `theta` to the vectors of parameters in `displaced`, very near to it | None: finite differences of `whitened_residuals` |
| `starting_points(rng, count)` | at most `count` points inside the unit cube, read from the data, where climbs start | None: every climb starts from the prior |
| `alternatives(cube, rng)` | points inside the unit cube, from each of which one climb may leave the maximum at `cube` | an empty list: the maximum is not challenged |

`ImageInferenceProblem` gives the whitened residuals for the independent
Gaussian likelihood and for the correlated one with the nearest-neighbour
factorization, and `MultiObservationInferenceProblem` gives them when the
likelihood of every observation does. The likelihoods have a method of the
same name, `whitened_residuals(model, source=None)`, and say in
`has_whitened_residuals` whether they give them. `ImageInferenceProblem` gives
the derivatives, from `baymorph.fitting.derivatives`, for the models of
BayMorph seen through a PSF with sub-pixel kernels, under the correlated
likelihood with the nearest-neighbour factorization, and None otherwise. A
model of your own that adds up several galaxies, each about its own centre,
gets them too when a method `observed_sources()` returns the sources that its
`render(shape)` adds up. The derivatives come from an approximate render and
only direct the steps of a climb: every value of the likelihood comes from the
exact one.

Which parameter is the flux, a size, the axis ratio, the position angle, the
index or the centre of which component is declared by the model, in
`ModelDefinition.components`, a tuple of `ComponentRoles`, both in
`baymorph.models.definition`. The ten models of BayMorph declare their
components, and `ImageInferenceProblem` takes those of the model that its
factory names, or those of its argument `components`. A model that declares
none starts all its climbs from the prior and its best solution is not
challenged.

`baymorph.analysis.sky_field` gives the widths that a large-scale sky field
adds to the values of the fit of one image whose sky correlation was
estimated by `field_separated`: `estimate_sky_field` measures the field on a
region about the target, and `sky_field_uncertainty` finds the
maximum-likelihood estimate from the posterior median and returns its widths
with the field and without it (see
[Noise Models](../models/NOISE.md#widths-with-a-large-scale-sky-field)).
These widths are validated only for one simulated galaxy. In a test on real
and simulated skies those of the radius were too narrow, and on the real skies
those of the flux too (see the limits and the validation of that section).

`baymorph.analysis.factorization_widths`, which `baymorph.analysis` does not
export, checks the widths that the nearest-neighbour factorization of the
likelihood reports, on the problem of the fit of one image.
`factorization_widths(problem, theta)` returns, at one point, a
`FactorizationWidths` with the width of each parameter that the factorized
likelihood reports, its true width under the exact correlation of the
likelihood's kernel, up to lag 8, from the sandwich covariance of the
estimate, and the ratio of the true to the reported width: above 1 the
reported width is too narrow, below 1 too wide. With an effective gain the
variance of a pixel follows the source, and the information that this adds
is left out of both widths.
`factorization_check(problem, posterior, tolerance=...)`, whose tolerance has
no default, computes the ratios at the posterior median and returns a record
with the status `computed`; `at_prior_bound`, without ratios, when the median
lies on a bound of its prior; or `not_computed`, with the reason, when the
ratios are undefined there, where `factorization_widths` raises
`FactorizationWidthsError`. The record lists under `outside` the parameters
whose ratio lies outside `[1/tolerance, tolerance]`. The ratios measure the
factorization against the kernel of the likelihood only: neither correlation
beyond lag 8 nor an error of the estimated kernel enters them. The fit of the
products of the new preparation makes this check after each fit (see
[Fitting the products of the new preparation](#fitting-the-products-of-the-new-preparation)).

## The stages of the new preparation

The modules of `baymorph.preparation` hold the stages of a new preparation
of the image: each stage is a function that takes the products of the
stages before it and returns its own, with a record of what it measured and
decided. The configuration, the runner and the command line still use the
current preparation: these stages are reached only from a script.

The script below runs them on one image, from the opening to the fitting
mask, the sky, the noise and the gain. Positions are in pixels of the whole
image, counted from 0, `x` along the columns.

```python
from baymorph.preparation.cutout import resolve_cutout
from baymorph.preparation.gain import measure_gain
from baymorph.preparation.masks import excluded_pixels, fitting_mask
from baymorph.preparation.noise import measure_noise
from baymorph.preparation.opening import open_image
from baymorph.preparation.sky import measure_sky
from baymorph.preparation.target import resolve_target

opened = open_image("galaxy.fits", project_root=".")
target = resolve_target(opened, {"x": 300.0, "y": 300.0})
cutout = resolve_cutout(opened, target, mode="auto")
excluded = excluded_pixels(opened, cutout)
sky = measure_sky(opened, cutout, excluded)
mask = fitting_mask(cutout, excluded, sky)
noise = measure_noise(opened, cutout, excluded, sky, mask)
gain = measure_gain(
    opened,
    cutout,
    excluded,
    sky,
    noise,
    declaration={"gain": 2.5, "reason": "the gain of the camera, from its handbook"},
)

rows, columns = mask.slices
data = opened.pixels[rows, columns] - sky.level
excluded_from_fit = mask.pixels
scale = sky.scale
correlation = noise.kernel
neighbours = noise.vecchia_order
effective_gain = gain.value
```

A fit takes these things from the stages: `data`, the pixels of the cutout
less the level of the sky at the target position (the gradient of the sky,
`sky.gradient`, is measured but not subtracted); `excluded_from_fit`, the
fitting mask on the same pixels, `True` = excluded; `scale`, the scale `s`
of the noise of the sky; `correlation`, the stationary correlation of the
sky noise up to lag 8, with `neighbours`, the order of its Vecchia
factorization; and `effective_gain`, the gain `g` of the variance
`s**2 + max(m, 0) / g` of a pixel whose model is `m`, in the units of the
image, or None when the gain stage finds the source variance negligible.
These numbers are fixed inputs of the noise model: they are never fitted,
and their uncertainty, which the records give, is not propagated into the
fit. The script declares the gain, as one does when the image records no
route to it: the declaration settles the gain and is recorded beside the
routes that apply; without it the stage decides from the routes, as below,
or stops with their numbers.

The noise stage estimates the correlation with both estimators of the sky
correlation, `autocovariance` and `field_separated`. On simulated skies of
the same region it tests whether light of sources beyond their masks
changes the correlation (its sum up to lag 2 on three nested sky regions)
and whether a
large-scale sky field lies beyond lag 8 (its mean at the lags 9 to 16); when
the first test does not pass, an inconclusive result included, or the second
fires, the fit uses the `field_separated` kernel and
`noise.field_widths_mandatory` is True: the widths of the large-scale sky
field are then mandatory for a fit of the image. The order is the first of
24, 48, 64 and 96 neighbours at which every calibration factor of a set of
templates on the kernel, the ratio of the true width of the amplitude of a
template to the width that the factorization reports, lies within
[1/1.05, 1.05], so that the widths that the factorization reports for those
templates lie within about 5 per cent of their true widths under the exact
correlation of the kernel, on either side, and at which the largest factor
is at most 1.05 for 90 per cent of the kernels estimated again on its
simulated skies. Those kernels take the bound above alone: their estimation
noise can push a factor below the lower bound, which only makes the reported
widths wider. The record keeps, for every order tried, the smallest and the
largest factor on the kernel, `smallest` and `largest`, and, at an order whose
kernel passes, on each kernel estimated again, `replica_smallest` and
`replica_largest`. When no order passes, the stage stops with every factor,
the side on which each order fails, the kernel sum, its standard deviation
over the simulated skies and the pixels of the sky region (see the limits in
[Noise Models](../models/NOISE.md)). The fit of the products of the new
preparation builds the factorization with the order chosen.

The gain stage compares every route to the effective gain that the image
allows. A script computes the routes that a product records, with
`baymorph.preparation.gain_routes`: `drizzle_gain` for an HST image
drizzled from calibrated exposures, `coadd_gain` for a coadd of the Legacy
Surveys, `sdss_frame_gain` for a corrected SDSS frame and
`jwst_resample_gain` for a resampled JWST image, and passes them as
`measure_gain(..., routes=[...])`. The stage adds the gain measured from
the photon noise of the sources and, as a lower bound, the gain from the
level of the sky; two routes that vote must agree within 10 per cent. When
the routes disagree, are inconclusive, a witness vetoes their gain or none
votes, the stage stops with every route's numbers; a declaration settles the
gain and is recorded, `declaration={"gain": value, "reason": "..."}` or
`declaration={"route": name, "reason": "..."}`. When no route applies at
all and no gain is declared, a lower bound of the gain,
`gain_lower_bound={"value": g_min, "reason": "..."}`, tells whether the
source variance can be neglected: if, under that bound, it stays below one
per cent of the sky variance at the brightest pixel of the target, the stage
gives no gain, `gain.value` None in the state `absent`, with a warning;
otherwise it stops. The measured route needs a gain to start from, the gain
of another route that applies, that of the level of the sky or
`gain_lower_bound`, and the FWHM of the PSF, from the header or
`psf_fwhm={"pixels": value, "reason": "..."}`.
The measured route leaves out the windows near compact structure on the
scale of the PSF (knots, star clusters, a nucleus, a dark spot), which it
would otherwise read as photon noise, giving a gain that is too low. On
fainter galaxies imaged from the ground and on the default path, where the
pixels of the target are left out, it will often not vote: pass the route
of the product or declare the gain.

The gain from the level of the sky, `sky.level / sky.scale**2`, is the gain of
the fit when a declaration names its route, `measured_sky`. It has a small bias,
for which one check of this version failed: on 200 simulated skies about a faint
galaxy it came out too high by 0.052 per cent on average (standard error 0.013),
above the limit of 0.050 per cent set before the check. The scale of the sky came
out too low by 0.027 per cent (standard error 0.006), within its limit of 0.030.
The limit was not changed, and the gain is not corrected. The bias is less than a
third of the scatter of this gain from one image to another, 0.18 per cent.

The `record` of each stage's result says what it measured and decided, and
`product()` returns it for the product store; the `warnings` of every stage
say what to check before a fit.

The automatic cutout, `mode="auto"`, reaches, along the major axis of the
galaxy, the radius at which its light falls below `cutout_threshold` sky
scales, 1 by default, plus `sky_margin` pixels, 20 by default. For a galaxy
of high Sérsic index and of low surface brightness against the noise of the
sky, that radius can lie inside its effective radius, and the cutout then
leaves out much of its outer light. On simulated skies with the PSF and a
model of the noise of a DECam coadd, and a large-scale field of 1 or 10
per cent of the sky variance, three galaxies of index 4.3 to 5.8 whose light
fell below one sky scale within 0.8 to 0.9 effective radii came out of a fit
in the fast mode with an effective radius 29 to 51 per cent too small, their
flux and index too small with it, and the fast mode called all three fits
reliable. A fixed cutout reaching three effective radii made two of these
errors smaller without removing them, and left the third unchanged. For a
galaxy of high index, compare the result with that of a larger fixed
cutout, `mode="fixed"` with `size`. The effective radius of the fit is no
guide to whether the automatic cutout was large enough, since a cutout that
is too small makes it too small as well: in the three fits above,
`cutout.cutout_radius` was 1.3 to 1.7 times the fitted effective radius.

## The PSF stage of the new preparation

The PSF stage, `baymorph.preparation.psf`, makes the effective PSF of an
image, the optical PSF seen through its pixels, at the 11 × 11 sub-pixel
phases that the fit reads: an `ImagePSF`, whose `cube` holds the kernel at
every phase, `width` its half-maximum width and `record` what was measured,
and which `as_empirical_psf` turns into the `EmpiricalPSF` of a fit. It
takes arrays: the image of a region about the target, sky included, the
segmentation of its detection, `labels`, and its excluded pixels, `True` =
excluded. The script below makes the PSF from the stars of the image and
gives the uncertainty of its size at the target.

```python
from baymorph.preparation.psf import (
    StarCheckSettings,
    StarSelectionSettings,
    StarsBuildSettings,
    as_empirical_psf,
    build_psf_from_stars,
    check_psf_against_stars,
    psf_at_target,
    select_psf_stars,
)

target = (300.0, 300.0)
selection = select_psf_stars(
    image,
    labels=labels,
    excluded=excluded,
    sky_level=level,
    sky_scale=scale,
    target=target,
    saturation_limit=saturation,
    settings=StarSelectionSettings(),
)
settings = StarsBuildSettings(
    gain=gain, gain_source="the header", noise_correlation=None, seed=1
)
build = build_psf_from_stars(
    image, selection, labels=labels, excluded=excluded, settings=settings
)
check = check_psf_against_stars(
    image,
    selection.stars,
    build=build,
    labels=labels,
    excluded=excluded,
    sky=settings.builder_settings(),
    gain=settings.gain,
    noise_correlation=settings.correlation,
    settings=StarCheckSettings(),
)
at_target = psf_at_target(check, target=target)
psf = as_empirical_psf(build.psf)
```

Here `level` and `scale` are the level and the scale of the sky,
`saturation` the level at which a pixel saturates, and `gain` the effective
gain, declared with its source. The correlation of the noise of the image
has no default either: `None` declares white noise, and a resampled image
declares the correlation of its noise. The seed is that of the bootstrap of
the floor of the stars. The package exports 39 names:

| Name | Description |
| --- | --- |
| `psf_from_file(declarations, *, project_root, image_pixel_scale, resampling, ...)` | The PSF from a model in a FITS file, whose content `PSFFile` declares: what the file holds besides the optics (`PIXEL_RESPONSES`), its sampling (`SAMPLINGS`), its normalisation (`NORMALISATIONS`), its centre, its orientation (`ROTATIONS`) and where its wings come from (`WINGS`). `image_resampling`, `wings_from_stars` and the declarations of the wings and of the flux are explained [below](#a-psf-from-a-file). |
| `select_psf_stars(image, *, labels, excluded, sky_level, sky_scale, target, saturation_limit, settings, ...)` | The stars of the image for its PSF, with `StarSelectionSettings`, as a `StarSelection` that records the fate of every candidate; `SCREENS` names the point-source screens. |
| `build_psf_from_stars(image, selection, *, labels, excluded, settings)` | The PSF from the stars, with `StarsBuildSettings`, which declare the gain and the correlation of the noise, as a `StarsBuild`: its `psf` and the state of its `fit`, which the checks read. |
| `check_structure`, `check_centring`, `half_maximum_width`, `check_domain` | The checks that end both ways: the structure of the kernel; the centring of every phase within 0.05 px, an offset that the noise of a kernel made from the stars explains giving a warning; and the half-maximum width within the domain where the rendering was validated, `DOMAIN_LOW` to `DOMAIN_HIGH` px give or take `DOMAIN_TOLERANCE`, outside which the stage stops unless the limit is declared. A stop raises `PSFStageError`, with its cause, its numbers, its remedy and the record built so far. |
| `check_psf_against_stars(image, stars, *, psf=None, build=None, models=None, labels, excluded, sky, gain, noise_correlation, settings)` | The comparison of a PSF with the stars of the image by its size, two shears and the light of its wings, each mode passing, failing or inconclusive against the tolerances of `StarCheckSettings`, as a `PSFCheck`. Only the size mode stops: a size mode that fails, and an inconclusive one of a PSF from a file unless `accept_inconclusive` declares it. The shears and the wings, whose tolerances are interim, and an inconclusive size mode of a PSF made from the stars give a warning with the mode, its state, its mean and its standard error, and are recorded as limitations. |
| `psf_at_target(check, *, target, ...)` | The uncertainty of the size of the PSF at the target, from the scatter of the sizes of the stars, carried as its one-sided 80 per cent upper bound, and the mean size mode, with its standard error for a PSF from a file and without it for a PSF made from the stars, since that standard error holds the scatter already carried; for a PSF made from the stars, also the variance at the target of a plane through the sizes across the field and the change of that plane from the effective position of its kernel to the target. Each mode that does not pass is marked with whether that uncertainty holds it and whether the uncertainties of a result must still carry it; those uncertainties read these kept modes alone. |
| `psf_variants(source, *, check=None, seed=None, splits=50)`, `jackknife_sd(values, kind, n, d=None)` | The variants of a PSF, and the standard deviation that the PSF carries into a result measured with each of them. |
| `ImagePSF`, `StarProfile`, `as_empirical_psf`, `psf_from_product`, `PSF_STAGE`, `PSF_VERSION`, `DEFAULT_SUPPORT` | The product; the azimuthal profile of the stars; the empirical PSF of a fit; the product rebuilt from the store and checked again; the name and the version of the stage; and the side of the kernel, 129 px by default. |

### A PSF from a file

`image_resampling(opened)` reads from the opening whether the image was
resampled, and returns `"unknown"` when its header does not tell, which
`psf_from_file` refuses until `resampling` is declared (`RESAMPLINGS`).

`wings_from_stars` rescales the wings of a PSF to the profile of the stars that
`star_profile` measures, out to the `reach` of the file, the radius out to
which a file padded with zeros holds the PSF, and blends that profile in beyond
it, on every support when the reach is declared, per unit flux of the kernel
itself in the window of the stars, so that the file enters only within its
reach; the profile of the stars, which sit at random sub-pixel phases, is
compared with the file's mean over the annulus of each of its rings, from the
121 phases of the kernel, not with its zero phase alone; a file that holds a
sample exactly equal to zero within its reach, or, without a declared reach,
where the stars are compared with it or the kernel takes it, stops the stage,
which names the largest reach that leaves those zeros out.

The route warns when setting the negative rings of that profile to zero adds
more than 1e-3 of the flux, as the way from the stars does.

A declared `far_wing` continues the PSF beyond the reach of the stars, on a
support that may be larger than their profile, such as 257 px, from a published
encircled energy that the caller gives with its source and its effective
wavelength, or the reason none is given, for example a table of Sirianni et al.
(2005, PASP 117, 1049); its amplitude is set so that the kernel holds the
encircled energy at its start, and the route warns when the far wing and the
kernel inside it differ there by more than a quarter in surface brightness.

Every product records its flux convention, `flux_convention`, with the same
keys in every case: with a far wing, the share `factor` of the flux in the
reference aperture of the table that falls within the support, by which the
fitted flux is divided in the reporting; with a declared `flux_reference`, its
declared share as `factor`; otherwise `factor` None, and the fitted flux is the
flux within the support, as for the way from the stars.

## Fitting the products of the new preparation

A script or a notebook that has run the stages of the new preparation, from
the opening to the PSF as the scripts above do, saves their products and
fits them. The script below fits the galaxy of a project whose image,
`galaxy.fits`, was opened with a declared pixel scale of 0.2 arcsec and whose
target position is (200.3, 199.8); `fit` is the `fit` section of a
configuration, its models, its mode and its priors, as for any fit.

```python
from baymorph.pipeline.real_fit import run_real_fit_from_preparation
from baymorph.preparation.fit_inputs import preparation_store, save_preparation

config = {
    "object": {"name": "galaxy"},
    "data": {
        "image_path": "galaxy.fits",
        "pixel_scale": 0.2,
        "target_position": {"x": 200.3, "y": 199.8},
    },
    "outputs": {"root": "runs"},
    "fit": fit,
}
store = preparation_store(config, project_root=".")
save_preparation(
    store,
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
products = run_real_fit_from_preparation(config, project_root=".")
```

`save_preparation` writes the product of every stage into
`<outputs.root>/<object.name>/preparation/`, relative to the project folder,
after checking that the products come from one opening, one target, one
cutout, one sky and one noise model; a product of the same identity already
there is kept once its bytes pass the checks of the store, and one of another
identity, or a corrupt one, is replaced only with `overwrite=True`, otherwise
nothing is written. An image with a curated mask, `data.mask_path`, saves it
too: `save_preparation(..., curated=curated)`, with the `CuratedMask` that
`curated_from_settings`, in `baymorph.preparation.masks`, reads and that the
cutout and the fitting mask took. `run_real_fit_from_preparation`
reads the products back with `load_fit_inputs`, in
`baymorph.preparation.fit_inputs`, which checks every byte of them, opens the
image again from the `data` section and resolves the target again, and stops
when they are not those of the products, when the products do not belong
together, or when a key of the configuration disagrees with the settings with
which a stage ran: the configuration must describe the products. The fit
then runs as `baymorph run` does, in the mode of `fit.mode`, and writes the
same products into `<outputs.root>/<object.name>/fits/`, with a section
`preparation` in `fit_summary.json` that gives the identity of every product
it read, the sky, the noise, the gain and the PSF. A sampler checkpoint and the
completion marker carry those identities: a fit is never resumed or reused on
other products. `load_prepared_fit_products(config, model, project_root=...)`
reads a fit back, only when its completion marker names the products it read
and, unless `allow_other_configuration=True`, when `config` is the
configuration it was made with.

What the fit takes from the products: the pixels of the cutout less the level
of the sky at the target position; the fitting mask; the sky scale; the
correlation kernel that the noise stage chose; the effective gain that the
gain stage decided, or none when it found the source variance negligible; the
PSF of the PSF stage. These inputs are fixed: they are never fitted, and their
uncertainty, which the products record, is not propagated. So the gain is not
declared in the configuration: `fit.likelihood.effective_gain` is refused, and
the gain is declared to the gain stage. The fit builds the nearest-neighbour
factorization of the likelihood from the kernel and the fitting mask of the
products, with the order that the noise stage chose, after checking that
order against the rule of the stage: one of the orders that the stage tries,
every calibration factor of the kernel at that order within its tolerance,
enough of its simulated kernels passing, and every order that the stage
tries before it failing that rule. A record that fails the check stops the
fit before any output, and so does a noise product made by an earlier
version of the rules of the noise stage. The order is never
configured on this path: `fit.likelihood.factorization.max_neighbors` is
refused, whatever its value. The factorization, with its order, the digests
of its kernel and of its mask and the log determinant of the correlation that
it factorizes, is recorded under `preparation` in `fit_summary.json` and in
the completion marker, and a sampler checkpoint is signed with it. After the
fit of each model, in either mode, `fit_summary.json` holds the section
`factorization_check`, the check of `baymorph.analysis.factorization_widths`
at the posterior median: the ratio of the true width of each parameter,
under the exact correlation of the likelihood's kernel, up to lag 8, to the
width that the factorization reports. A ratio outside [1/1.05, 1.05], the
tolerance of the noise stage, or a check that could not be made gives a
`RuntimeWarning`; the check never stops the fit, and the widths of the fit
are not corrected by it. Every warning that the stages recorded is shown
once when the fit starts and listed in `fit_summary.txt`. The sections
`simulation` and `diagnostics` are refused, since this path runs no
simulation and draws no figure: draw the figures from the products with the
plotting functions. A folder that holds products of the preparation that
`baymorph run` makes is refused too, so that the two never mix.

When the noise stage uses the `field_separated` kernel, the widths of the
large-scale sky field are mandatory: the fit computes them for every model,
with the field measured on the square of the sky stage, and writes them to
`sky_field_widths.json` beside the products of the model, with a section
`sky_field` in `fit_summary.json`; they are the intervals of the reported
values (see [Noise Models](../models/NOISE.md#widths-with-a-large-scale-sky-field)).
When the sky of the image or the fit cannot give the widths, the fit is
completed with the status `failed` and its reason, a `RuntimeWarning` says
so, and `load_prepared_fit_products` reads such a fit only with
`allow_without_field_widths=True`.

The PSF from a file is checked against the pixel scale of the image and, when
it records one, against the target position; without one, the fit warns that
the PSF is bound by its pixel scale alone. A PSF made from the stars is
checked against the pixels of the opening and the segments of the cutout when
it was made from them, and otherwise the script that made it answers for it,
which the summary says with a warning.

## Stability

BayMorph is a work in progress (pre-1.0): the names on this page are its
public interface, but they, their arguments and defaults, and the output
files may still change between versions, and the changelog of the repository
records every notable change. A change that corrects a scientifically wrong
behaviour takes priority over compatibility.
