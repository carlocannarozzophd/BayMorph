# Configuration Reference

A BayMorph analysis is a YAML mapping. BayMorph merges it with its defaults,
validates it, and writes the resolved configuration into the run directory as
`config_resolved.yaml`. This page lists every section and key of a
single-observation configuration. The joint configuration of several
observations is described in
[Several Observations](../guide/MULTI_OBSERVATION.md).

Three keys are required: `object.name`, `data.image_path` and `outputs.root`.
The top-level sections are `object`, `data`, `outputs`, `preparation`, `psf`,
`fit`, `diagnostics` and `simulation`; any other section is rejected, so a
`sampler` block written at the top level, or a misspelt `fitt`, stops the run
with the accepted sections. The same holds for an unknown entry of `object`,
`data`, `data.cutout`, `outputs`, `preparation` and each of its subsections,
`psf`, `psf.gaussian`, `psf.empirical` and its two subsections, `fit`,
`fit.comparison`, `fit.background`, `fit.fast`, `fit.sampler`,
`fit.sampler.execution` and `fit.fast.execution`: a misspelt key would
otherwise leave its default in force. The entries of `fit.sampler` are `name`,
`seed`, `execution`, `init` and `run`, and `mode` for Dynesty; another entry
is rejected in either inference mode, although a fit of the fast mode does not
read `fit.sampler`. Under the `correlated_gaussian` type, the only one that a
fit run from a configuration accepts, an unknown entry of `fit.likelihood` or
of its `factorization` is rejected as well; the fit rejects the other types,
and the entries `noise`, `correlation_logdet` and `calibration`, each with its
own reason. The rule does not cover the other sections, such as `diagnostics`
and `simulation`, nor the native sampler options of `fit.sampler.init` and
`fit.sampler.run`, which BayMorph passes unchanged to the sampler. Every
top-level section is a mapping of its entries: a section written as a list, a
number, a string, a boolean or `null`, such as a `fit:` line with nothing
under it, is rejected with the type found, and so are a `fit.sampler` and a
`fit.likelihood.factorization` that are not mappings.

The completion marker of a fit records a digest of its configuration, and
the whole file is held to the rule of that digest: every key must be a
string and every number finite, anywhere in the file:
an unquoted date such as `2024-05-01`, a set, `.inf`, `.nan` or a key such as
`1:` is rejected with its key path before any work. Quote a date to keep it
as a string, and omit a native sampler option whose default is unlimited,
such as the Nautilus `timeout`, instead of writing `.inf`. `null` stays
accepted.

## What a change invalidates

| Keys | Enter | Effect of a change |
| --- | --- | --- |
| `object.name`, `data.*` except `data.calibration`, `preparation.*` | the identity of the prepared products | the products of the namespace no longer match and are rejected; use a new namespace or `outputs.overwrite` |
| `psf.empirical.*` | the identity of the empirical PSF | as above, for the PSF product |
| `fit.*` | the signature of the fit checkpoint, except `execution.progress`, `init.resume` and `init.filepath` of `fit.sampler`, and the digest of a completed fit except `fit.models`, `fit.comparison`, the `progress` flags and the priors of the other models | a checkpoint made with other settings is not resumed, and a completed fit is not reloaded |
| `diagnostics.*` | nothing scientific | only how completed products are displayed |

With `outputs.overwrite: false`, a completed fit is reloaded only when its
`COMPLETE.json` records the same BayMorph source and library versions and
the same configuration, all of it except what cannot change the fit:
`fit.models`, `fit.comparison`, the priors of the other models under
`fit.priors`, `fit.sampler.execution.progress`,
`fit.fast.execution.progress`, `outputs.overwrite` and `diagnostics`. After
any other change the run stops with `FileExistsError` before it samples any
model. With `outputs.overwrite: true` every model is fitted again.

## `object`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `object.name` | string | required | Name of the analysis. Products are written to `outputs.root/object.name/`, so the name is one directory name: an empty name, `.`, `..`, or a name with `/` or `\`, such as an absolute path, is rejected. |

## `data`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `data.image_path` | path | required | FITS image to analyse. |
| `data.hdu` | integer, string or `null` | `null` | HDU that holds the image, by index or `EXTNAME`. `null` selects the primary HDU when it holds an image, otherwise the single `SCI` or `IMAGE` extension or the single image extension. Not accepted in a joint configuration. |
| `data.region` | `null`, `whole` or `{size}` | `null` | Part of the image that BayMorph reads. `null` reads the whole image when no side exceeds 4096 pixels, otherwise a square of 4096 pixels about `data.target_position`; `whole` always reads the whole image; `{size: S}` reads a square of S arcsec about the target. The square is shifted inside the image and never padded, and every position, of the target, of the cutout or of the PSF stars, stays in pixels of the whole image. A cutout, or an `auto` target, that leaves the region stops with the side to declare. What would cover the whole image covers the region: the first detection of an `auto` cutout and the search of the PSF stars. The region enters the identity of the prepared products and of the PSF only when it is not the whole image. |
| `data.target_position` | `{x, y}`, `[x, y]` or `center` | `null` | Centre of the galaxy in zero-based full-image pixel coordinates, or the detector centre. A list holds `x` first, as in `[1523.4, 987.1]`, and is read as `{x: 1523.4, y: 987.1}`; `center` may be written in any case. Required to prepare and fit; the preparation refuses a position outside the image, which covers `x` from −0.5 to its width minus 0.5 and `y` likewise, before it writes any file. It selects the target, and it is the reference of the priors declared with `relative_to`, such as the default priors of the centre; the fit stops when the centre that the preparation measures on the target lies outside the priors of `x0` and `y0`. A position on the sky is converted to pixels by `baymorph config --target-ra --target-dec` or by the observation advisor; the configuration itself takes pixels. |
| `data.cutout` | mapping | | Cutout of the target. |
| `data.cutout.mode` | `fixed` or `auto` | `fixed` | `fixed` cuts `data.cutout.size` pixels about the target seed; `auto` cuts a preliminary region, measures where the radial profile of the target reaches the sky plateau, and cuts the plateau plus a margin. `baymorph config` writes `auto` unless given `--cutout-mode fixed`. |
| `data.cutout.size` | integer | `null` | Cutout size in pixels, required for `fixed`. |
| `data.cutout.initial_factor` | number | 4.0 | `auto`: size of the preliminary region in units of the detected target extent. |
| `data.cutout.min_size` | integer | 100 for the preliminary region | `auto`: smallest cutout. |
| `data.cutout.max_size` | integer | none | `auto`: largest cutout. |
| `data.cutout.sky_margin` | number | 20.0 | `auto`: pixels added beyond the plateau radius. |
| `data.mask_path` | path | `null` | External FITS mask, `True` (non-zero) for excluded pixels, on the grid of the image. It may exclude pixels without data inside the cutout, which the preparation otherwise refuses. |
| `data.mask_mode` | `union`, `exact`, `replace` | `union` | `union` excludes the detected contaminants and the external mask; `exact` and `replace`, which are equivalent, use the external mask instead of the detected contaminants and require `data.mask_path`. |
| `data.pixel_scale` | number, `auto` or `null` | `null` | Pixel scale in arcsec. `null` or `auto` reads it from the celestial WCS of the header; declare it when the header has none. It is used for reporting and to convert `data.region.size` into pixels, not by the fit. |
| `data.calibration` | mapping | none | Calibration quantities declared where the header does not give them, or gives them wrongly. A declared value takes the place of the header reading, which stays recorded beside it; declarations change no prepared product. The observation advisor may write `zeropoint` and `photometric_system` from a calibration service, and its report records the source of each value. Not accepted in a joint configuration. See [Opening an Image](../guide/OPENING.md#declaring-what-the-header-lacks) and [Supported Images](SUPPORTED_IMAGES.md). |
| `data.calibration.image_unit` | string | | Unit of the pixel values, such as `ADU/s` or `electron/s`. A unit that differs from the header leaves the header values given in the units of the image unestablished. |
| `data.calibration.zeropoint` | number | | Zeropoint in magnitudes, with m = zeropoint − 2.5 log10(flux in image units). The system and the zeropoint error of the header are then set aside. |
| `data.calibration.photometric_system` | `AB` or `Vega` | | System of the declared zeropoint; only together with `zeropoint`. |
| `data.calibration.exposure_time` | number | | Exposure time in seconds. |
| `data.calibration.gain` | number | | Gain of the detector in electrons per ADU, the meaning of the `GAIN` keyword; not the effective gain of `fit.likelihood.effective_gain`. |
| `data.calibration.saturation` | number | | Saturation level in the units of the image. |

Rejected: `data.noise_map_path` and `data.psf_path`, which the
single-observation workflow does not support, and `data.external_mask_path`,
replaced by `data.mask_path`.

## `outputs`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `outputs.root` | path | required | Root of the run directories. A relative path, here and in `data.image_path` and `data.mask_path`, is read from the working directory; when the configuration file lives in a `configs/` directory, it is read from the parent of `configs/`, the project directory. A leading `~` in these paths is the home directory, wherever the configuration lives. |
| `outputs.overwrite` | boolean | `false` | Allow the products of an existing run to be rebuilt. With `false`, completed preparation and PSF products are reused, and so is a completed fit made with the same configuration and the same BayMorph code and libraries; any other completed fit raises `FileExistsError`. Only `true` or `false` is accepted: a quoted `"false"` is rejected. A signed sampler checkpoint is not removed, nor are the sky-correlation calibration and its factorizations, which stop the fit when the rebuilt preparation differs; see [The Runner](../guide/RUNNER.md#running-again). |

## `preparation`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `preparation.detection.n_sigma` | number | 3.0 | Detection threshold above the background, in units of its noise. |
| `preparation.detection.n_levels` | integer | 32 | Deblending levels of the segmentation. |
| `preparation.detection.n_pixels` | integer | 20 | Minimum number of connected pixels of a source. |
| `preparation.masking.contaminant_rule` | `local_excess` or `all_segments` | `local_excess` | Which detected segments are masked: with `local_excess`, only those that still hold a source with the detection threshold raised by the smooth light of the target; with `all_segments`, every segment other than the target. |
| `preparation.masking.contaminant_growth_pixels` | integer | 20; 0 with `data.mask_mode: exact` or `replace` | Every pixel within this distance, in pixels, of a masked segment is excluded from the sky region and from the likelihood support; the target, its geometry and the plateau keep the segments as detected. Only the detected segments are grown, so a growth above 0 requires `data.mask_mode: union`; 0 keeps the segments as detected. |
| `preparation.masking.negative_threshold_sigma` | number or `null` | 5.0 | Pixels below `−k` times the noise scale after background subtraction leave the likelihood support; `null` disables the criterion. |
| `preparation.background.box_size` | integer | 30 | Inert: kept only because the section enters the preparation identity. |
| `preparation.background.filter_size` | integer | 3 | Inert, as above. |
| `preparation.noise.sky_correlation` | `autocovariance` or `field_separated` | `autocovariance` | How the correlation of the sky is estimated. `field_separated` first removes a correlation on large scales, for a sky on which `autocovariance` is rejected, and requires `preparation.masking.contaminant_growth_pixels: 20`, the default with `data.mask_mode: union`. |

`preparation.detection.npixels` (now `n_pixels`), a top-level `masking`
section, a `method` under `preparation.background` or
`preparation.noise`, and any other entry of `preparation` or of its
subsections are rejected.

## `psf`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `psf.type` | `empirical` or `gaussian` | `empirical` | An empirical PSF is built from stars of the image; a Gaussian PSF is analytic. |
| `psf.gaussian.fwhm` | number | | FWHM in pixels of a Gaussian PSF before the pixel, required with `gaussian`; a star of the image is broader by the pixel (see [PSF](../models/PSF.md)). Outside 2 to 6 px, the range in which its rendering is tested, validation warns and the configuration stays valid. |
| `psf.empirical.candidate_selection.auto` | boolean | `true` | Not read by the current code. |
| `psf.empirical.candidate_selection.target_n_candidates` | integer | 30 | Largest number of candidates kept. |
| `psf.empirical.candidate_selection.min_area` | integer | 10 | Smallest segment area of a candidate, in pixels. |
| `psf.empirical.candidate_selection.max_area` | integer | 800 | Largest segment area of a candidate, in pixels. |
| `psf.empirical.candidate_selection.min_peak` | number | 20 | Lowest peak of a candidate, in image units; not scaled to the image, and below `max_peak`. |
| `psf.empirical.candidate_selection.max_peak` | number | 80000 | Highest peak of a candidate, in image units; not scaled to the image, and `auto` is rejected. |
| `psf.empirical.candidate_selection.min_peak_snr` | number | 30.0 | Lowest peak signal-to-noise ratio of a star used to build the PSF. |
| `psf.empirical.candidate_selection.max_eccentricity` | number | 0.8 | Largest eccentricity. |
| `psf.empirical.candidate_selection.max_elongation` | number | 2.5 | Largest elongation. |
| `psf.empirical.candidate_selection.edge_margin` | integer | 30 | Distance from the image edge, in pixels. |
| `psf.empirical.candidate_selection.galaxy_exclusion_box` | mapping or `null` | `null` | Box in which candidates are rejected. |
| `psf.empirical.candidate_selection.sigma_factor` | number | 4.0 | Factor converting the catalogue width of a candidate into its stamp half-size. |
| `psf.empirical.candidate_selection.size_margin` | integer | 4 | Pixels added to the stamp half-size. |
| `psf.empirical.candidate_selection.min_half_size` | integer | 12 | Smallest stamp half-size. |
| `psf.empirical.candidate_selection.max_half_size` | integer | 30 | Largest stamp half-size. |
| `psf.empirical.candidate_selection.isolation_margin` | integer | 2 | Extra margin, in pixels, of the isolation check. |
| `psf.empirical.candidate_selection.point_source_screen` | `size_sequence_v1` or `none` | `size_sequence_v1` | Screens the candidates before the first `target_n_candidates` are kept: only those that form the stellar sequence of their sizes are kept, and the selection stops when there is none. `none` selects by shape only and keeps the selection and the identity of products of earlier releases. |
| `psf.empirical.construction.centroid_tolerance_pixels` | number | 0.05 | Tolerance, in pixels, of the validation of the kernel centroid. |
| `psf.empirical.construction.sky_inner_radius` | number | 80.0 | Inner radius, in pixels, of the ring where the sky of each star is measured. |
| `psf.empirical.construction.sky_outer_radius` | number | 160.0 | Outer radius of that ring. |
| `psf.empirical.construction.mask_growth_pixels` | integer | 5 | Growth of the masks of other detected sources. |
| `psf.empirical.construction.support_half_size` | integer | 64 | Half-size of the kernel, which continues the stars' measured wings. It must satisfy `support_half_size < sky_inner_radius < sky_outer_radius`. |

## `fit`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `fit.models` | list | `[single_sersic]` | Registered morphology models to fit, each in its own fit directory. An empty list, a name written outside a list, an unknown model or a model named twice is rejected. |
| `fit.mode` | `evidence` or `fast` | `evidence` | Inference mode. `evidence` runs the nested sampler of `fit.sampler` and gives the Bayesian evidence; `fast` approximates the same posterior with the settings of `fit.fast`, in minutes, and gives no evidence. `baymorph run --mode` overrides it. See below and [Fitting](../guide/FITTING.md#the-inference-mode). |
| `fit.likelihood.type` | string | `correlated_gaussian` | Image likelihood; see below. |
| `fit.likelihood.include_normalization` | boolean | `true` | Normalize the correlated Gaussian likelihood, which every fit requires. |
| `fit.likelihood.factorization.type` | string | `nearest_neighbor` | Factorization of the sky correlation. |
| `fit.likelihood.factorization.max_neighbors` | integer | `24` | Neighbours of the factorization: a fit of `baymorph run`, of one image or joint, accepts only 24. The fit of the products of the new preparation takes the order that its noise stage chose and refuses this key (see [Python API](API.md#fitting-the-products-of-the-new-preparation)). |
| `fit.likelihood.factorization.min_conditional_variance` | number | `1e-12` | Smallest variance of a pixel given its neighbours, as a fraction of its marginal variance, that the factorization accepts: a pixel at or below it stops the build of the factorization. It lies between 0 and 1, both excluded. |
| `fit.likelihood.effective_gain` | mapping | required, no default | Source of the effective gain of the noise model; see below. The fit of the products of the new preparation takes the gain that its gain stage decided, or none when that stage found the source variance negligible, and refuses this key (see [Python API](API.md#fitting-the-products-of-the-new-preparation)). |
| `fit.sampler.name` | `nautilus`, `dynesty`, `pocomc` | `nautilus` | Nested sampler of the evidence mode. |
| `fit.comparison.enabled` | boolean | `false` | Compare the models of `fit.models`, two or more, by the Bayes factor of every pair of them (see [Fitting](../guide/FITTING.md#comparing-models)); needs the evidence mode. Only `true` or `false` is accepted: `1` or a quoted `"true"` is rejected. |
| `fit.comparison.metric` | string | `bayes_factor` | Comparison metric; only `bayes_factor` is supported. |
| `fit.background.model` | `constant` or `plane` | `constant` | Residual background fitted with the morphology. |
| `fit.background.priors` | mapping | | Priors of the background parameters. |
| `fit.priors` | mapping | | Priors of the morphology parameters, by model. |

### Likelihood

| Type | Options | Note |
| --- | --- | --- |
| `correlated_gaussian` | `include_normalization` (default `true`), `factorization` (`type: nearest_neighbor`, `max_neighbors: 24`, the defaults), `effective_gain` (required, except in the fit of the products of the new preparation, which refuses it and takes the gain that its gain stage decided, or none) | The noise model of BayMorph and the default: the variance of each pixel is the prepared sky scale squared plus the source part of the model over the effective gain, and the stationary sky correlation, estimated on the whole sky region with one plane removed, no taper and lags up to 8, enters through a nearest-neighbour factorization with 24 neighbours, or, in the fit of the products of the new preparation, with the order that its noise stage chose. The estimators are fixed, `preparation.noise.sky_correlation` declares which one applies, and a `calibration` block is rejected. |
| `gaussian` | `include_normalization` | Independent pixels with the prepared noise scale. Rejected for every fit run from a configuration; it remains for simulations and tests through the Python API. |
| `cash` | `include_data_term`, `require_integer_data`, `integer_tolerance` | Poisson likelihood of images in counts. Rejected for every fit run from a configuration, since the prepared image is the science cutout minus a constant background, with no conversion to counts; it remains for the Python API. |
| `poisson_gaussian` | `read_noise`, `tail_probability`, `minimum_terms`, `maximum_terms` | Marginalized Poisson-Gaussian likelihood of images in counts. Rejected for every fit run from a configuration, as `cash`; it remains for the Python API. |

`effective_gain` declares where the effective gain of the source Poisson
variance comes from, in the units of the image; it has no default and is
never fitted:

| `source` | Further key | Gain |
| --- | --- | --- |
| `declared` | `gain` | the declared gain |
| `sky_level` | `sky_level` | the level of a sky subtracted before BayMorph, over the square of the prepared sky scale |
| `measured_sky` | | the background level measured by the preparation, over the square of the prepared sky scale |
| `absent` | | none: the source variance is not modelled |

Both sky sources require the sky level to be at least ten times the prepared
sky scale; a smaller ratio means that the level is not a sky or was already
subtracted, and the gain must then be declared. In a joint fit each
observation declares its own gain in its own `fit.likelihood`, which takes the
place of that of the joint configuration: an entry of the joint one that
differs from it is refused.

Every fit requires a completely normalized likelihood and is rejected before
any product of the fit is written otherwise: `include_normalization: false`
is refused.

### Sampler

```yaml
fit:
  sampler:
    name: nautilus          # nautilus, dynesty or pocomc
    seed: 42                # optional: without it, a seed is drawn for each fit
    mode: static            # dynesty only: static or dynamic
    execution:
      processes: auto       # auto or a positive integer
      progress: true
    init: {}                # native keyword arguments of the sampler constructor
    run: {}                 # native keyword arguments of its run method
```

| Key | Default | Meaning |
| --- | --- | --- |
| `fit.sampler.seed` | drawn for each fit | Integer from 0 to `2**32 - 1` that seeds Nautilus, Dynesty or pocoMC. The seed used, its source (configured or drawn) and whether the fit resumed a checkpoint are written in `fit_summary.json` and `posterior.npz`. With Nautilus and Dynesty a seed repeats a fit only with the same number of processes, which `processes: auto` takes from the machine; the number used is written beside the seed, under `sampler.execution.processes`. pocoMC repeats a seeded fit with any number of processes. A declared seed is part of the checkpoint signature. It replaces Nautilus `init.seed` and pocoMC `init.random_state`, which are still read when it is absent (declaring both is an error); Dynesty `init.rstate` is refused. |
| `fit.sampler.mode` | `static` | Dynesty only: `static` uses `dynesty.NestedSampler`, `dynamic` uses `dynesty.DynamicNestedSampler`. |
| `fit.sampler.execution.processes` | `auto` | Worker processes; `auto` uses the available CPUs minus two, at most ten. |
| `fit.sampler.execution.progress` | `true` | Show the sampler's progress. |
| `fit.sampler.init` | `{}` | Passed unchanged to the sampler constructor, with its native names. |
| `fit.sampler.run` | `{}` | Passed to the sampler's run method; for Nautilus, BayMorph sets `discard_exploration: true` unless it is declared. |

BayMorph keeps the native names of each sampler and does not translate them;
see the documentation of the installed Nautilus, Dynesty or pocoMC version.
The likelihood, prior transform, parameter order and dimension belong to
BayMorph and cannot be overridden there, and `execution` owns the parallel
pool and the progress output: a configuration that sets one of them in
`init` or `run` is refused when it is validated, before the fit changes
any of its outputs. `init.filepath` for Nautilus accepts `auto`, a signed
checkpoint inside the run directory. `run.resume_state_path` for pocoMC is
refused: a state that pocoMC saves does not say with which data and priors it
was made, so a fit could resume that of another problem.

### Fast mode

```yaml
fit:
  mode: fast
  fast:
    seed: 42                # makes the fit reproducible
    starts: 64              # largest number of climbs of the search
    scan: 256               # points of the prior examined in every round
    draws: 2000             # weighted draws of the posterior
    max_iterations: 500     # largest number of iterations of a climb
    execution:
      processes: auto       # auto or a positive integer
      progress: true
```

| Key | Default | Meaning |
| --- | --- | --- |
| `fit.fast.seed` | `42` | Seed of the starting points of the climbs and of the draws, an integer of at least 0. The same seed gives the same draws, in one process or in several. |
| `fit.fast.starts` | `64` | Largest number of climbs of the search, at least 1; those of the challenges are not counted. The climbs come in rounds of 8, and the search stops at the first round after which it is sure (see [the search of the fast mode](../guide/FITTING.md#the-search-of-the-fast-mode)). It is never sure with fewer than 24 converged climbs: with a value below 24 the fit warns when it begins, and it is always unreliable, flagged `search_not_sure`. |
| `fit.fast.scan` | `256` | Points of the prior examined in every round, shared equally by the climbs of the round that start from the best of their own points. With the default these are 2 in a full round of a model of BayMorph, with 128 points each, and 4 for a problem that proposes no starts, with 64 each. The other climbs from the prior start from one point each. At least 8, or `fit.fast.starts` when that is smaller. |
| `fit.fast.draws` | `2000` | Draws from the approximation of the posterior, each weighted with the exact likelihood; at least 400. First draws with an effective sample size below 400 are flagged, and that size is always smaller than the number of draws: for an exactly Gaussian posterior it is about 0.9 times it with 2 parameters, 0.75 with 8 and 0.6 with 17, so such a fit of 8 parameters is flagged below about 530 draws, and one of 17 below about 660. When the ends of a fit are not precise enough, the fit draws again once with four times as many draws (see [Fitting](../guide/FITTING.md#the-inference-mode)). |
| `fit.fast.max_iterations` | `500` | Largest number of iterations of each climb, counted again when a climb goes on from a turned angle or is taken up again. With a Gaussian likelihood, that of every fit run from a configuration, a climb begins with a first stage of at most 25 iterations, which only chooses where the climb proper begins and which this key does not limit. The climb proper takes at most 2 iterations more than this value, the last ones on the exact residuals, and a value above 60 counts as 60. |
| `fit.fast.execution.processes` | `auto` | Worker processes, as for `fit.sampler.execution.processes`. The result does not depend on it. On a large image each process needs about 100 bytes for each pixel and each parameter, beside what it holds at rest: see [how much memory the search needs](../guide/FITTING.md#how-much-memory-the-search-needs). |
| `fit.fast.execution.progress` | `true` | Show the progress of the fit. |

`fit.fast` configures only the fast mode and `fit.sampler` only the evidence
mode; both are validated in either mode, and an unknown key of `fit.fast` is
refused. The fast mode refuses `fit.comparison`, since it computes no
evidence, and a joint configuration refuses `fit.mode: fast` and any
`fit.fast`. A fast fit is written to `fits/<model>/fast/` and reports whether
its approximation is reliable; the flags that make it unreliable are listed
in [Fitting](../guide/FITTING.md#the-inference-mode).

### Priors

Every sampled parameter needs a typed prior. A prior is a mapping with exactly
the keys of its type:

| Type | Keys |
| --- | --- |
| `uniform` | `lower`, `upper`, optionally `relative_to: target_x` or `target_y` |
| `log_uniform` | `lower`, `upper` |
| `normal` | `mean`, `sigma`; an unbounded prior. Nautilus, Dynesty and the fast mode map it from the unit cube, clipped to the doubles next to 0 and 1, and so reach about −38.47 to +8.21 standard deviations about the mean; pocoMC samples the normal itself |
| `beta` | `alpha`, `beta`, and optionally both `lower` and `upper` |
| `fixed` | `value`; refused by the fit of a single observation, which does not yet reconstruct fixed parameters |

A declared prior replaces the default prior of its parameter entirely, under
`fit.priors.<model>` and under `fit.background.priors`: no key of the default
is kept. `q: {type: beta, alpha: 2, beta: 2}` is a beta prior on 0–1, not on
the bounds of the default prior of `q`; under an empirical PSF, the default,
or a Gaussian PSF it is refused, since `q` must be at least 0.25 there (see
below), and
`q: {type: beta, alpha: 2, beta: 2, lower: 0.25, upper: 1}` keeps that bound.
A prior of `x0` or `y0` is about the target only when it declares
`relative_to`. The parameters without a declared
prior keep their defaults.

pocoMC accepts the `uniform`, `log_uniform`, `normal` and `beta` priors of
the sampled parameters.

Angles may be written as `pi`, `pi/2`, `-pi/2` or `-pi`. A prior with
`relative_to` is centred on the target seed transformed to cutout
coordinates, which is a deterministic change of coordinates, not information
taken from the pixels.

The defaults are uniform priors, with lengths and centres in pixels and
angles in radians. No model has a default prior for its fluxes, which must
always be declared.

| Model | Parameters | Default priors |
| --- | --- | --- |
| `single_sersic` | `flux`, `re`, `n`, `q`, `theta`, `x0`, `y0` | `re` 1–120, `n` 0.5–6, `q` 0.4–1, `theta` −π/2–π/2, `x0` and `y0` ±8 about the target seed |
| `double_sersic` | `flux_bulge`, `re_bulge`, `n_bulge`, `q_bulge`, `theta_bulge`, `flux_disk`, `re_disk`, `n_disk`, `q_disk`, `theta_disk`, `x0`, `y0` | `re_bulge` 1–30, `n_bulge` 1.5–6, `re_disk` 10–120, `n_disk` 0.5–3, `q` 0.4–1, `theta` −π/2–π/2, centre ±8 |
| `sersic_point_source` | `flux_sersic`, `re`, `n`, `q`, `theta`, `flux_point_source`, `x0`, `y0` | as `single_sersic` |
| `bulge_disk` | `flux_bulge`, `re_bulge`, `n_bulge`, `q_bulge`, `theta_bulge`, `flux_disk`, `re_disk`, `q_disk`, `theta_disk`, `x0`, `y0` | `re_bulge` 1–30, `n_bulge` 1.5–6, `q_bulge` and `q_disk` 0.4–1, `theta_bulge` and `theta_disk` −π/2–π/2, `re_disk` 10–120, centre ±8 |
| `boxy_sersic` | `flux`, `re`, `n`, `q`, `c0`, `theta`, `x0`, `y0` | as `single_sersic`, and `c0` −0.5–1 |
| `core_sersic` | `flux`, `re`, `n`, `rb`, `gamma`, `alpha`, `q`, `theta`, `x0`, `y0` | as `single_sersic` but `n` 1.5–6, and `rb` 0.5–20, `gamma` 0–0.9, `alpha` 0.5–2 |
| `bulge_broken_disk` | `flux_bulge`, `re_bulge`, `n_bulge`, `q_bulge`, `theta_bulge`, `flux_disk`, `h_in_disk`, `h_out_disk`, `rb_disk`, `wb_disk`, `q_disk`, `theta_disk`, `x0`, `y0` | the bulge as `bulge_disk`; `h_in_disk` and `h_out_disk` 2–80, `rb_disk` 5–300, `wb_disk` 0.5–20, `q_disk` 0.4–1, `theta_disk` −π/2–π/2, centre ±8 |
| `bulge_disk_bar` | `flux_bulge`, `re_bulge`, `n_bulge`, `q_bulge`, `theta_bulge`, `flux_disk`, `re_disk`, `q_disk`, `theta_disk`, `flux_bar`, `a_bar`, `alpha_bar`, `c0_bar`, `q_bar`, `theta_bar`, `x0`, `y0` | the bulge and the disc as `bulge_disk`; `a_bar` 5–100, `alpha_bar` 2–5, `c0_bar` 0–3.5, `q_bar` 0.3–0.7, `theta_bar` −π/2–π/2, centre ±8 |
| `bulge_disk_ring` | `flux_bulge`, `re_bulge`, `n_bulge`, `q_bulge`, `theta_bulge`, `flux_disk`, `re_disk`, `q_disk`, `theta_disk`, `flux_ring`, `r_ring`, `sigma_ring`, `q_ring`, `theta_ring`, `x0`, `y0` | the bulge and the disc as `bulge_disk`; `r_ring` 5–200, `sigma_ring` 2–20, `q_ring` 0.5–1, `theta_ring` −π/2–π/2, centre ±8 |
| `bulge_disk_spiral` | `flux_bulge`, `re_bulge`, `n_bulge`, `q_bulge`, `theta_bulge`, `flux_disk`, `re_disk`, `q_disk`, `theta_disk`, `amplitude_spiral`, `winding_spiral`, `phase_spiral`, `r_in_spiral`, `x0`, `y0` | the bulge and the disc as `bulge_disk`; `amplitude_spiral` 0–1, `winding_spiral` −6–6, `phase_spiral` 0–π, `r_in_spiral` 1–60, centre ±8 |

The models `boxy_sersic`, `core_sersic`, `bulge_broken_disk`,
`bulge_disk_bar`, `bulge_disk_ring` and `bulge_disk_spiral` are validated for
single-observation fits within a rendering domain:

| Model | Validated domain |
| --- | --- |
| `boxy_sersic` | `c0` at most 1 and at least −0.8 from a lowest `q` of 0.7, −0.5 from 0.4, −0.35 from 0.3 and 0 below, `n` up to 6, `re` at least 1 |
| `core_sersic` | `n` up to 6, `re` at least 1, `rb` at least 0.5, `gamma` 0–0.9, `alpha` 0.5–2, and a core scale of at least 0.02 over the whole prior |
| `bulge_broken_disk` | `re_bulge` at least 1, `n_bulge` up to 6, `wb_disk` at least 0.5 |
| `bulge_disk_bar` | `re_bulge` at least 1, `n_bulge` up to 6, `re_disk` at least 1, `a_bar` at least 5, `alpha_bar` at least 2, `c0_bar` 0–3.5, `q_bar` at least 0.3 |
| `bulge_disk_ring` | `re_bulge` at least 1, `n_bulge` up to 6, `re_disk` at least 1, `sigma_ring` at least 2, `q_ring` at least 0.5 |
| `bulge_disk_spiral` | `re_bulge` at least 1, `n_bulge` up to 6, `winding_spiral` −6–6, `re_disk` at least 10, `q_disk` at least 0.4, `r_in_spiral` at least 1 |

A prior whose support leaves the domain is rejected, and so is a joint
multi-observation fit with any of these models. The core scale of
`core_sersic`, $R_s = R_b [(1 + 1/K)^{\alpha n} - 1]^{1/\alpha}$ with
$K = b_n (R_b/R_e)^{1/n}$, is the radius about which the light of the core
lies when `rb` exceeds `re`; its smallest value over the prior box of `re`,
`n`, `rb` and `alpha` is found on a grid of nine values per parameter, and
a prior that reaches below 0.02 px is refused with the point where it does.
The bounds that raise it are the lower bounds of `n`, `alpha` and `re`, and
the upper bound of `rb`. The lowest `c0` of `boxy_sersic` depends on the
lowest `q` of its prior, so the corner of the prior box at both lowest values
is checked: more discy isophotes have corners along the rows of pixels whose
flux changes with the sub-pixel position of the centre.

Under an empirical PSF, `psf.type: empirical`, the default, and under a
Gaussian PSF, `psf.type: gaussian`, the axis ratio of every Sérsic-type
component must be at least 0.25, in every model, the four
original ones included: `q` of `single_sersic`, `sersic_point_source`,
`boxy_sersic` and `core_sersic`, and `q_bulge` and `q_disk` of the models with
a bulge and a disc, where `q_disk` of `bulge_disk_spiral` keeps its own bound
of 0.4. Outside the window of the effective-PSF rendering the profile is
sampled at pixel centres, and a thinner component aliases on the pixel grid;
the bound was measured at 18 position angles about the rows, columns and
diagonals of the pixels, for indices of 1 and 4 and effective radii from 5 to
60 px. A Gaussian PSF is rendered the same way, through its exact effective
PSF, and keeps the same bound. A joint fit applies it to the shared and
independent priors of an axis ratio: a shared prior keeps it when any image
has an empirical or a Gaussian PSF, and an independent prior keeps it for
each such image. A hierarchical or wavelength-coupled axis ratio takes in
every image a value with the support of its prior, so that prior keeps the
bound when any image has such a PSF, as a shared prior does. A joint
configuration that
breaks the bound is refused when it is read, by every stage of the runner
before any image is prepared, and `make_multi_observation_config` refuses it
before writing any file. Within the domain, the rendering of a bright bar, or
of a compact bright bulge, can still reach the noise of a very deep image; the
page of each model states where.

For `double_sersic`, a prior declared under `q` or `theta` applies to both
components (`q_bulge` and `q_disk`, `theta_bulge` and `theta_disk`) unless a
component-specific prior is declared. The two components remain separate
parameters. For `bulge_disk`, `bulge_broken_disk`, `bulge_disk_bar`,
`bulge_disk_ring` and `bulge_disk_spiral`, whose components have default
priors of their own, a prior declared under `q` or `theta` is refused: declare
priors under `q_bulge` and `q_disk`, or `theta_bulge` and `theta_disk`,
instead. A prior under any other name that is not a parameter of the model,
such as `n` for `double_sersic` or a misspelt `re_bulge`, is refused with the
parameters of the model, because it would have no effect.

The background priors are declared under `fit.background.priors`:

| Key | Default |
| --- | --- |
| `fit.background.priors.background_level` | uniform −50 to 50, in image units, not scaled to the image |
| `fit.background.priors.background_gradient_x` | uniform −0.1 to 0.1 per pixel, used by `plane` |
| `fit.background.priors.background_gradient_y` | uniform −0.1 to 0.1 per pixel, used by `plane` |

A `sky` prior under `fit.priors.<model>` is rejected: the residual background
belongs to `fit.background`. `fit.background` is a mapping that accepts only
`model` and `priors`, and `priors` is a mapping too. A prior under
`fit.background.priors` that the background model does not read, such as a
misspelt `background_level`, is rejected with the parameters of the model,
and so is a gradient prior with `constant` that differs from the default:
every resolved configuration carries the default gradient priors, which
`constant` does not use.

## `diagnostics`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `diagnostics.format` | string | `pdf` | File format of the figures. |
| `diagnostics.corner` | boolean | `true` | Corner plot of the weighted posterior. |
| `diagnostics.residual` | boolean | `true` | Data, model and residual images. |
| `diagnostics.radial_profile` | boolean or mapping | `true` | Radial profile of data and model. A mapping draws it with its bins: `binning`, `fixed` (the default), `adaptive` or `logarithmic`; `dr`, the bin width in pixels (the smallest with `adaptive`, the first edge with `logarithmic`), by default half the FWHM of the PSF and at least 1; `min_pixels`, 50, for `adaptive`; `log_n_bins`, 40, for `logarithmic`. |
| `diagnostics.posterior_profile_bands` | boolean | `true` | Posterior percentile bands on the radial profile. |
| `diagnostics.titles` | mapping | none | Figure title by model name. |

## `simulation`

Present only in a configuration that generates its own synthetic image, as
the example `simulated_galaxy.yaml` does. `BayMorphRunner.simulate()` and
`baymorph run` write the image to `data.image_path` and the truth to the
`truth/` directory of the run. Under `outputs.overwrite: false` they keep a
saved image that the section makes again pixel by pixel, which needs a `seed`,
and refuse to replace any other.

| Key | Meaning |
| --- | --- |
| `simulation.shape` | Image shape `[ny, nx]`. |
| `simulation.seed` | Random seed of the noise. |
| `simulation.truth` | True parameters: `flux`, `re`, `n`, `q`, `theta_deg`, `x0`, `y0`. |
| `simulation.psf` | PSF of the simulation: `type: gaussian`, the only type it renders, `fwhm` in pixels and optionally `size`, the odd side of the saved kernel. Another type is rejected before anything is written. |
| `simulation.noise` | `sky` level, `poisson_noise` on or off, and `read_noise`. |
