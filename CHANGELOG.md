# Changelog

All notable changes to BayMorph are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project follows Semantic Versioning in spirit.

---

## [Unreleased]

---

## [0.8.2] - 2026-12-25

This release corrects one fault: on a Mac, a fit with two or more processes
could stop for ever, without a message, before its first result, as the fast
mode did with NumPy as pip installs it. On every system, a worker process that
dies now ends the fit with an error, instead of leaving it waiting. The results
of a fit do not change.

### Fixed

* On a Mac, a fit with two or more processes no longer stops for ever, without
  a message, before its first result. It happened in the fast mode, with NumPy
  as pip installs it, unless the terminal set `VECLIB_MAXIMUM_THREADS=1`; from
  macOS 15 nothing has to be set. On any system, a worker process that dies,
  for lack of memory for example, now ends the fit with an error that says so,
  instead of leaving it waiting.

### Upgrading from 0.8.1

* No configuration and no code has to be changed. A finished fit does not have
  to be made again: `load_real_fit_products` reads it. `baymorph run` does not
  reuse it, as after every change of version: it stops, or fits the model again
  when `outputs.overwrite` is true.
* Finish an interrupted fit with the version that began it: a checkpoint of
  Nautilus made by 0.8.1 is refused, as after every change of version.

---

## [0.8.1] - 2026-12-24

This release corrects two figures of a fit, the corner plot and the radial
profile. The contours of every corner plot made by an earlier version do not
hold 68.27, 95.45 and 99.73 per cent of the samples, the probabilities of one,
two and three standard deviations: on four simulated posteriors the first held
between 38 and 61 per cent. The contours now hold these shares. The radial
profile of `double_sersic` and of the models with a bulge and a disc is now
measured on the ellipses of one of their components instead of circles, and the
lower panel of every radial profile on the residual image, so that the points
of a correct model scatter about zero. The posterior of a fit does not change,
nor do the medians and the intervals of its tables, and the figures of a saved
fit of one image can be drawn again without fitting it again. The release also
stops a fit from being taken for that of other data: a finished fit is not
reused when the preparation or the PSF was built again with another result, a
saved fit is read only with the configuration it was made with, and a joint fit
does not resume a checkpoint made under another astrometry. Any two or more
models can now be compared by their evidences. Some configurations and some
code must be updated: see "Upgrading from 0.8.0" below.

### Added

* `fit.comparison.enabled: true` compares any two or more models of
  `fit.models`; it accepted only `single_sersic` with `double_sersic`.
  `model_comparison/bayes_factor.json` holds the Bayes factor of every pair of
  them with its error, as `<model>_over_<model>` in alphabetical order, so the
  entries of `double_sersic` over `single_sersic` keep their names, and
  `ranking` lists the models against the one of largest evidence. The file also
  holds the prior of every parameter of each model with its volume, the digests
  of the inputs that the fits share, the digest of the configuration of each
  fit, as its `COMPLETE.json` records it, the BayMorph source and the versions.
  The priors of `baymorph.fitting.priors` give their volume in `volume`.
* The result of every fit of one image records, in its provenance under
  `inputs`, the digests of the data, the mask, the noise, the likelihood and
  the PSF it was made with, and of the products of the new preparation that it
  read.
* `load_real_fit_products` and `load_prepared_fit_products` take
  `allow_other_configuration=True`, which reads a fit made with another
  configuration than the one given, without a look at the preparation.
* `corner_plot` takes the bounds of the priors in `bounds`: the densities
  keep their height at a bound that the posterior presses on, and the contours
  end on it. A fit records the bounds in its diagnostics under `prior_bounds`,
  and `fit.corner()` and the figures of `diagnostics()` pass them.
  `corner_plot` also takes the weights of its samples in `weights`, and draws
  the samples of equal weight derived from them, as the corner plot of a fit
  does.
* `RealFitProducts.profile_component` names the component whose ellipses the
  radial profile of a model with several components follows, and
  `profile_residual` holds the residual image measured on them, with its
  errors. `radial_residual_from_image`, in
  `baymorph.analysis.radial_profiles`, measures them on any residual image, and
  `compute_posterior_profile_bands` takes a `reference_image` that it
  subtracts from the galaxy of every sample, for the band `residual`.

### Changed

* `load_real_fit_products` and `load_prepared_fit_products` read a fit only for
  the configuration it was made with: when an entry that can change the fit of
  the model differs from the `config_resolved.yaml` saved with it, they stop
  and name the entry. They returned the earlier fit for a configuration whose
  priors had been changed since. `load_real_fit_products` also refuses a fit
  without its `COMPLETE.json`, one interrupted while its products were being
  written.
* Every function that takes the path of a configuration reads the relative
  paths of a file in a `configs/` directory, its `outputs.root`,
  `data.image_path` and `data.mask_path`, from the project directory, the
  parent of `configs/`, as the runner and `baymorph run` do. They were read
  from the working directory by the functions of `baymorph.pipeline`, such as
  `run_real_fit_from_config`, and by a joint fit, for its own file and for
  those of its images: a joint fit started from a notebook looked for its
  images and wrote its products in another place than the fit of one of them
  alone. `~` at the start of a joint `outputs.root` is now the home directory.
  `make_multi_observation_config` writes absolute paths, as the files made for
  one image already hold.
* An entry of the joint `fit.likelihood` that differs from that of an
  observation is refused, with both values. The likelihood of an observation,
  where its effective gain is declared, takes the place of the joint one, so
  the joint entry had no effect and nothing said so.
* An interrupted fit resumes its Nautilus checkpoint after a change of
  `fit.sampler.execution.progress` or `fit.sampler.init.resume`, and after its
  output root was moved: the result does not depend on them, and the signature
  of the checkpoint no longer holds them. It still holds the number of
  processes, since a seed repeats a Nautilus fit only with the same number.
* `compute_posterior_profile_bands`, the corner plot and the radial profiles
  refuse an object that holds samples without saying that they have equal
  weights, such as the result of a sampler. They read its weighted samples as
  if they had equal weights: for a posterior of 1.00 ± 0.07 in a prior from 0
  to 8 the three percentiles of the profile were 1.3, 4.0 and 6.7. An
  `InferenceResult`, a `PosteriorSamples`, any object with
  `equal_weight_samples` and an array of samples of equal weight are read as
  before.
* `PosteriorSamples` refuses a log-likelihood that is NaN or plus infinity and
  a log-prior density that is NaN. A sample with such a likelihood was taken
  as the one of highest likelihood, and so as the best parameters of the fit.
* The panels of the corner plot hold its contours as well as the samples, so
  every contour closes unless it ends on a bound of the prior, and their ticks
  stay clear of the next panel. `fit.corner()` writes the ticks of `x0` and
  `y0` without an offset, as the saved figure does. The documentation says
  that the diagonal panels shade the central intervals of the tables also when
  the posterior has several solutions, so they may shade the empty gap between
  two of them.
* In the figure of the radial profile each component keeps its colour, red,
  purple and olive in the order of the model: the colours moved when a median
  was zero or negative. The upper panel ends one dex below the faintest median
  and the model instead of following a faint ring down to 1e-20, the bar of an
  annulus whose 16th percentile is zero or negative goes down to its edge
  instead of being left out, and the legend names the grey band of one unit.
  The lower panel holds the whole marker of its farthest point, which its frame
  cut in half, and has its labels at whole units. A residual beyond 10 units is
  drawn as a triangle with the colour and the fill of its point: all were open
  triangles, and that of the mean covered that of the median.
* The band of the posterior in the radial profile is darker, so that it stands
  out from the light grey band of one unit.

### Removed

* `fit.sampler.run.resume_state_path` of pocoMC, which never worked: with
  `auto` the first run stopped on a file that pocoMC does not write, and a
  state that pocoMC had written was refused because it had no signature. A
  configuration that sets it is refused with the reason. Nautilus resumes an
  interrupted fit, with `fit.sampler.init.filepath: auto`.

### Fixed

* A finished fit is no longer reused when the preparation or the PSF was built
  again with another result since it was made. The run returned the fit of the
  earlier data as that of the present ones, because the completion marker
  covers the configuration only, and compared its evidence with those of fits
  made on the new products. It now stops with `FileExistsError`, before it
  samples any model, and names the input that differs. The fit of the products
  of the new preparation already refused such a fit.
* `model_comparison/bayes_factor.json` follows `outputs.overwrite`. With
  `false`, a saved comparison is replaced only by one that holds all its
  evidences unchanged, with further models or not; a run that would lose it
  stops before it samples. A new evidence fit of a model removes the comparison
  that holds its earlier evidence, which used to stay beside the new fit when
  that model was fitted alone.
* A Bayes factor below exp(−700) is written as `null`, as one above exp(700)
  already was, and its logarithm holds it. Below about exp(−745) it was written
  as 0.
* `EvidenceEstimate` refuses an infinite log-evidence; it refused only NaN.
* `InferenceResult.mahalanobis_distance` measures a position angle, and the
  phase of the spiral arms, on the branch of its posterior and from the nearest
  turn of the reference value. For a posterior 0.02 rad wide across the end of
  the range, the distance of the true angle was 0.85 instead of 0.01, and that
  of an angle 25 widths away 0.87 instead of 25.2; near the end of the range an
  angle 5 widths away could have a distance of 153. Distances without a
  position angle, or with one far from the ends of its range, do not change.
* The contours of the corner plot now hold 68.27, 95.45 and 99.73 per cent of
  the samples for the levels 1, 2 and 3, in the region of highest density. They
  were drawn at exp(−1/2), exp(−2) and exp(−9/2) of the peak of a smoothed
  histogram, which for a Gaussian posterior hold 39, 86 and 99 per cent even
  without the smoothing: on four simulated posteriors the first contour held
  between 38 and 61 per cent of the samples and the second between 87 and 97.
  The smoothing now follows the correlation of the two parameters, so it no
  longer widens the narrow ridge of two correlated ones, such as the flux and
  the index of a galaxy. The histogram also lost its outer rows and columns, so
  the contours of a posterior pressed on a prior bound left out the bins at the
  bound, where it is densest, and the contours were stretched about the middle
  of the panel by up to half a bin. The curve of a diagonal panel no longer
  falls to about half its height at such a bound. Colours, fills and fonts do
  not change.
* The radial profile of `double_sersic`, `bulge_disk`, `bulge_broken_disk`,
  `bulge_disk_bar`, `bulge_disk_ring` and `bulge_disk_spiral` was measured on
  circles, although its axis said ellipses. It is now measured on the ellipses
  of the component that gives the most light to the outskirts of the best
  model, which the radius axis and the metadata of the file name. In 92.9 per
  cent of the simulated galaxies with a bulge and a disc, and in 89.35 per cent
  of those with a ring too, it is the brightest component at most radii of the
  outskirts. For an inclined disc of axis ratio 0.35 the profile on
  circles was a quarter of the brightness on the major axis at 0.8 half-light
  radii and a hundredth at 3, and a correct model showed false residuals of up
  to 8 units. The profiles of the other models and the parameters of every fit
  do not change.
* The lower panel of the radial profile is measured on the residual image, the
  data less the best model, on the annuli of the upper panel, so a correct
  model lies at zero. It compared the median of the noisy pixels with that of
  the model, which differ where the light changes along an annulus: a correct
  model of a bulge, a disc and a ring showed residuals of up to 5 units in the
  median and 9 in the mean. The posterior band is measured in the same way, and
  `fit.radial_profile()` draws the same residuals in the same units instead of
  fractional ones. The documentation says what the panel shows, such as a
  missing component, and what it cannot, such as spiral arms, which cancel along
  an annulus, or a PSF slightly too wide.
* The unit of that panel is the error of the point drawn for the noise of the
  likelihood, the Poisson noise of the galaxy and the correlation of the pixels
  included. It was read from the scatter of the pixels of the annulus, taken as
  independent: with noise whose neighbouring pixels have a correlation of 0.45
  or 0.78, that error made the residuals of a correct model scatter by 1.2 to
  2.4 units outside the inner annuli, and they scatter by 1 now. It was also
  zero for an annulus of one pixel, so the quick start printed
  `RuntimeWarning: divide by zero encountered in divide`.
* The radial profile of a fit whose PSF file is missing now stops with an error
  that names the file.
* The box of the cutout on the original image, in the figure of the data, the
  model and the residuals, lies on the edges of its pixels. It was drawn half a
  pixel too far in x and in y.
* A joint fit in the sky frame no longer resumes a checkpoint made under
  another astrometry. The signature of the checkpoint left out the WCS of the
  images: with pixels of 0.2 arcsec, a WCS moved by one arcsecond, which moves
  the model by five pixels under the same data, had the same signature. It now
  holds the WCS of every cutout, with its distortion terms, the geometry of
  the model and the step of the transform.
* A fit stopped before its sampler had written a first checkpoint no longer
  blocks the next one. The signature that it left behind refused every run
  with another prior or another setting, although there was no checkpoint to
  protect.
* An analysis of a simulated galaxy that was interrupted continues when it is
  run again with `outputs.overwrite: false`. It stopped at its first stage,
  because the simulated image existed. The simulation is now made again and
  compared with the saved one: when every pixel and the truth are the same,
  which needs a `simulation.seed`, the files are kept; any other saved
  simulation is still refused.
* A configuration file that is not valid YAML, of one image or of a joint fit,
  gives an error on one line with the file, the line and the column.
  `baymorph run` ended with a Python traceback.
* A Sérsic profile whose centre lies 16 pixels or more outside the image is
  drawn. `SersicModel.render` and `make_observation` stopped with "did not
  converge", although nothing in such an image needs the refinement that had
  not converged. Fits, whose models are drawn through a PSF, were not affected
  and do not change.
* The documentation gave the accuracy of the `hybrid` integrator as 6e-9 of
  the total flux. Over 300 profiles the largest error of a pixel is 4.7e-5,
  for a compact and flat profile, and 1.6e-6 for an axis ratio of at least 0.5
  and an effective radius of at least 1 px.
* The preparation-free validation campaigns, that of the simulation-based
  calibration included, record the period of the position angle, so its error
  is taken on the circle: over 60 simulated cases with posteriors 0.05 rad
  wide the scatter of the error was 0.39 rad instead of 0.04. The rank of a
  true angle no longer depends on the half turn on which it is written. Results
  saved by earlier versions keep the linear error.
* The workspace of the joint validation cases takes the owner of each
  parameter from the parameter layout, as the fit does, instead of reading it
  from the end of its name, and refuses a truth that holds a parameter outside
  the recovery contract. A value of the shared position angle for one image
  alone changed that image or not, depending on the order of the entries, and
  one for an image that does not exist was ignored.

### Upgrading from 0.8.0

* Draw every corner plot again before you read its contours as probabilities
  or publish it. The contours of the corner plots made by 0.8.0 and by every
  earlier version do not hold 68.27, 95.45 and 99.73 per cent of the samples:
  the first held between 38 and 61 per cent on four simulated posteriors, and
  between 36 and 64 in the 94 panels of the fits of two simulated galaxies. The
  medians and the intervals in the tables of a fit of 0.8.0 do not change. Draw
  the radial profiles again too: those of `double_sersic` and of the models
  with a bulge and a disc were measured on circles, and the lower panel has
  changed for every model. A saved fit of one image is not fitted again for
  that: it is read from its folder, and its figures there are replaced:

  ```python
  from baymorph.pipeline import (
      load_real_fit_products,
      run_corner_diagnostics,
      run_radial_profile_diagnostics,
  )

  config = "configs/galaxy.yaml"
  fit = load_real_fit_products(config, "single_sersic")

  run_corner_diagnostics(config, fit)
  run_radial_profile_diagnostics(config, fit)
  ```

  For a fit made with `baymorph run --mode fast`, give the
  `config_resolved.yaml` saved in its folder in place of the configuration.
  `baymorph run` does not draw a saved fit again: as after every change of
  version, it stops at a finished fit made by another one, and with
  `outputs.overwrite: true` it fits the model again. See
  [Drawing a saved fit again](docs/guide/PLOTTING.md#drawing-a-saved-fit-again)
  for a joint fit, a project that was moved and a posterior that presses on a
  bound of its prior.
* Finish an interrupted fit with the version that began it: a checkpoint of
  Nautilus made by 0.8.0 is refused, as after every change of version.
* `load_real_fit_products` stops when the configuration was changed after the
  fit, or when the project was moved to another directory: pass
  `allow_other_configuration=True` to read the fit. Of the fit of a moved
  project only the corner plot can be drawn again, with `fit.corner()`: the
  other two figures need the preparation, which is refused there. A fit of an
  earlier version is read as before when its configuration, completed with the
  present defaults, is the same. Products written by `save_real_fit_products`
  alone, without the run of a fit, are no longer read: they have no
  `COMPLETE.json`.
* `save_bayesian_model_comparison`, in `baymorph.pipeline.real_fit`, is
  replaced by `save_model_comparison`, in `baymorph.pipeline.outputs`, which
  takes the path of the file and `overwrite`.
* A configuration in a `configs/` directory whose relative paths were written
  for another working directory than the project, for a joint fit or for a
  function of `baymorph.pipeline`, must be corrected, or made again; the
  products of a fit that was started from another directory lie under that
  directory.
* Remove `fit.sampler.run.resume_state_path` from a configuration of pocoMC.
* Remove from the `fit.likelihood` of a joint configuration every entry that an
  observation declares with another value.
* `plot_radial_profile_diagnostics` takes `profile_residual`, from
  `radial_residual_from_image`, in place of `profile_data_error`.
* In code that calls `compute_posterior_profile_bands` with the result of a
  sampler, pass its samples of equal weight, for example `samples_equal()` of
  a Dynesty result, or a `PosteriorSamples` with the samples and the weights.

---

## [0.8.0] - 2026-12-22

This release changes how the fast mode searches the posterior: it makes many
climbs from different starting points, some of them read from the image,
stops when enough of them agree on the best solution, and calls a fit
unreliable when they do not. A fast fit also judges the precision of the
ends of its credible intervals, and draws again once when they are not
precise. A Gaussian PSF now includes the response of the pixel, as an
empirical PSF does, so a fit with a Gaussian PSF gives other values than
before. The release adds the stages of the new preparation that follow the
cutout: the masks, the sky, the correlation of the noise, the gain and the
PSF, from the stars of the image or from a model in a file. A fit can read
their stored products, in either mode; the stages and this fit are reached
only from a script. One check of the gain failed: on simulated skies the
gain from the level of the sky was 0.052 per cent too high on average,
against a limit of 0.050 set before the check. The release also gives the
widths that a large-scale sky field adds to the values of the fit of one
image. They are validated for one simulated galaxy only: in a test on
galaxies injected into other skies they were too narrow for the radius and,
on the real skies, for the flux too. BayMorph now requires Astropy 8.0.3 or
later, and some code, configurations and products must be updated: see
"Upgrading from 0.7.1" below.

### Added

* The fit reads the products of the stages of the new preparation.
  `save_preparation`, in `baymorph.preparation.fit_inputs`, writes the
  products of the stages into `<outputs.root>/<object.name>/preparation/`
  after checking that they belong together, and writes nothing when one of
  them is refused; `load_fit_inputs` reads them back, every byte checked,
  opens the image and resolves the target again from the configuration, and
  stops when the products do not belong together or when the configuration
  does not describe them. `run_real_fit_from_preparation`, in
  `baymorph.pipeline.real_fit`, fits every model on them in either mode and
  writes the products of the fit of `baymorph run`, without its figures, with
  the identity of every product read in `fit_summary.json`, in the completion
  marker and in the signature of a sampler checkpoint;
  `load_prepared_fit_products` reads such a fit back. The gain is the gain
  stage's, so `fit.likelihood.effective_gain` is refused there. The
  nearest-neighbour factorization takes the order that the noise stage chose,
  once the fit has checked it against the rule of the stage, so
  `fit.likelihood.factorization.max_neighbors` is refused there too; its
  order, the digests of its kernel and of its mask and its log determinant are
  recorded with the identities. After the fit of each model, in either mode,
  `fit_summary.json` holds `factorization_check`: at the posterior median,
  the ratio of the true width of each parameter, under the exact correlation
  of the likelihood's kernel, up to lag 8, to the width that the factorization
  reports, from the new module `baymorph.analysis.factorization_widths`, with
  a `RuntimeWarning` when a ratio lies outside the tolerance of the noise
  stage, [1/1.05, 1.05], or the check cannot be made; the check never stops
  the fit and corrects no width. When the noise stage uses the
  `field_separated` kernel, the widths of a large-scale sky field are computed
  for every model and written to `sky_field_widths.json`, and a fit whose
  widths cannot be computed is written with the status `failed`, with a
  warning, which `load_prepared_fit_products` reads only when told to. The
  warnings of the stages are shown when the fit starts. `CuratedMask` gains
  `product()`, so that a curated mask is saved with the products. The runner
  and the command line are unchanged.
* The diagnostics of a fast fit record its search under `search`: the climbs
  and those that converged, those that led to the best maximum (`hits`), the
  distinct maxima, the rounds, the challenges, whether the search is sure and
  why, and `missed_share`, the 95 % upper limit on the share of climbs that
  would have found a better solution, if the search missed one.
* An inference problem can help the search of the fast mode through five new
  methods of `InferenceProblem`, whose defaults say nothing:
  `whitened_residuals`, `signal_to_noise` and `whitened_derivatives`, with
  which a climb is a least-squares fit, `starting_points`, points read from the
  data where climbs start, and `alternatives`, points from which a climb may
  leave a false maximum. The likelihoods gain `whitened_residuals`,
  `whitened_images` and `signal_to_noise`, which the independent Gaussian
  likelihood and the correlated one with the nearest-neighbour factorization
  give, and `has_whitened_residuals`, which says whether a likelihood gives
  them. The values of the likelihoods do not change. A model from outside the
  package that adds up several galaxies, each with its own centre, gets the fast
  derivatives by listing them with a method `observed_sources()`.
* A model declares its components in `ModelDefinition.components`, a tuple of
  the new `ComponentRoles`: which parameter is the flux, a size, the axis
  ratio, the position angle, the index or the centre of each. The ten built-in
  models declare theirs, and `ImageInferenceProblem` takes them from the model
  that its factory names or from its new argument `components`.
* The diagnostics of a fast fit record the precision of the ends of its
  credible intervals under `precision`: the ratio of the calibrated error of
  each end to the half-width of its interval, for every parameter, the
  largest ratio and the verdict. They also record the number of draws of
  the returned run as `draws_total`, the likelihood evaluations of draws
  made again under `evaluations["extension"]`, the extension domain under
  `extension_domain` when it was judged, and, when the draws were made
  again, the reason and the first run under `extension`. The `inference`
  entry of `fit_summary.json` gives the largest ratio, the number of draws
  of the returned run and whether the draws were made again;
  `fit_summary.txt` gives the largest ratio and, when the draws were made
  again, their number.
  `interval_precision`, in `baymorph.fitting.fast`, computes the same
  estimate from any weighted draws, such as those of a stored fit. An
  inference problem declares, through its new `extension_domain` method, the
  domain in which flagged first draws may be drawn again. The problem that
  the pipeline builds for the fit of one image declares that of
  `fast_extension_domain`, in `baymorph.models.validated_domains`. Any other
  problem, a joint one or an `ImageInferenceProblem` built without its new
  `extension_domain` argument, declares none, and its flagged first draws are
  never drawn again.
* `baymorph.analysis.sky_field` gives the uncertainty that a large-scale sky
  field adds to the values of the fit of one image whose sky correlation was
  estimated by `field_separated`, a field that the likelihood leaves out.
  `estimate_sky_field` fits a stationary exponential field to the sky of a
  region about the target, and `sky_field_uncertainty` maximizes the
  likelihood from the posterior median and returns the widths of that
  estimate from its sandwich covariance, with the field and without it,
  beside the posterior standard deviations. An estimate on a bound of its
  prior gets no width, and a fit whose sky correlation was estimated by
  `autocovariance` is refused, because its noise already holds the field.
  The widths are validated only for one simulated galaxy. In a test on
  galaxies injected into real HST ACS and DECam skies and into simulated skies
  with a known field, those of the radius were too narrow, and on the real
  skies those of the flux too. No correction factor is applied.
* A configuration whose Gaussian PSF has a FWHM outside 2 to 6 px, the range
  in which its rendering is tested, raises a `UserWarning` when it is made
  or validated for a fit, of one image or joint, and stays valid. Below 2 px
  the error of the rendering grows, on Sérsic profiles of index up to 6,
  from 1.8e-3 of the peak at 2 px to 3.3e-3 at 1 px; above 6 px the 25 px
  kernel leaves out part of the Gaussian, 5.2e-5 of its flux at 7 px and
  4.7e-4 at 8 px.
* `baymorph.preparation.masks` and `baymorph.preparation.sky`, the masks and
  sky stages of the new preparation, under construction like the rest of
  `baymorph.preparation`: neither the runner nor the command line uses them
  yet. `excluded_pixels` gives the pixels excluded in every mode of
  `data.mask_mode`: those without data; the exact zeros of an image whose
  stored values are continuous, which hold no data whatever the size of their
  area (`zero_pixels`); and the saturated pixels, at or above the saturation
  of the header less the sky level that a pipeline subtracted
  (`saturation_limit`). Without a saturation in the unit of the image, from
  the header or `data.calibration.saturation`, no pixel counts as saturated,
  as the record states. The zeros of an image whose stored values are
  quantized, such as an image stored in integers, a tile-compressed image
  quantized without dither (`quantization`) or an image of counts, are kept as
  data, with a warning. `measure_sky` measures, on the region of the sky about
  the target, the level of the sky at the target position and the scale of its
  noise about a plane, in one pass that takes out of the region the pixels far
  below a preliminary plane, which the fitting mask then leaves out, and the
  positive outliers of a single pixel, such as cosmic rays; its record holds a
  lower bound of the light of the galaxy left in the region, which is never
  subtracted. `fitting_mask` gives the pixels of the cutout that the
  likelihood leaves out: the masks of the other sources, by default also those
  of the compact or bright sources inside the segment of the target, and the
  curated mask, as `data.mask_mode` combines them; the excluded pixels; and
  the negative outliers of the sky. Its record gives the share of the target
  and of its light that each mask takes, and it stops when the support left to
  the target holds no morphology to fit.
* `baymorph.preparation.psf`, the PSF stage of the new preparation, under
  construction like the rest of `baymorph.preparation`: neither the runner
  nor the command line uses it yet. It makes the effective PSF of an image,
  the optical PSF seen through its pixels, at the 11 × 11 sub-pixel phases
  that the fit reads, in two ways. From a model of the PSF in a FITS file
  (`psf_from_file`), whose content is declared (`PSFFile`): what it holds
  besides the optics, its sampling and normalisation, its centre and its
  orientation, which the stage never guesses; the file is refused when it
  samples its PSF too coarsely, and checked for its negative values and for
  the light it misses. From the stars of the image (`select_psf_stars`,
  `build_psf_from_stars`): a weighted regression of their cores on the
  sub-pixel phase, with a floor for the scatter of the stars about it,
  bounds on the leverage of a star and on the coverage of the phases, a
  robust clipping of outlying pixels such as cosmic rays, tested only where
  at least eight stars are left, with a warning that counts the pixels of
  the core where fewer are left, and wings from the azimuthal profile of the
  stars; the gain and the correlation of the noise of the image have no
  default and are declared, `None` declaring white noise; the share of each
  phase that setting its negative values to zero removes is recorded, with
  a warning above 0.005. Both ways warn when setting the negative rings of
  the profile of the stars to zero adds more than 1e-3 of the flux. Both
  ways end in the same checks: the structure of the kernel; the centring of
  every phase within 0.05 px, where an offset that the noise of a kernel
  made from the stars explains warns instead of stopping; and the
  half-maximum width against the domain in which the rendering was
  validated, 2.50 to 3.61 px, outside which the stage stops unless
  `accept_outside_domain` is declared, which the record keeps as a
  limitation. A PSF is then compared with the stars of the image
  (`check_psf_against_stars`) by its size, two shears and the light of its
  wings, each mode passing, failing or inconclusive. Only the size mode
  stops a PSF: when it fails, and, for a PSF from a file, when it is
  inconclusive and not declared; the shears and the wings, whose tolerances
  are interim, and an inconclusive size mode of a PSF made from the stars
  warn and are recorded when they do not pass. `psf_at_target` gives the
  uncertainty of its size at the target, from the scatter of the sizes of
  the stars, carried as its one-sided 80 per cent upper bound, and the mean
  size mode: for a PSF from a file with its standard error, and for a PSF
  made from the stars, whatever its state, without it, since that mean is
  the offset common to its kernels, which the scatter does not see, and its
  standard error holds the scatter already carried; for a PSF made from the
  stars it adds the variance at the target of a plane through the sizes of
  the stars across the field and the change of that plane from the
  effective position of its kernel to the target. Each mode that does not
  pass is marked with whether that uncertainty already holds it and whether
  the uncertainties of a result must still carry it, and those uncertainties
  read these kept modes alone, so that no mode is counted twice; and
  `psf_variants` with `jackknife_sd` give the spread that the PSF carries
  into a result. The
  products of the stage have version 1 (`PSF_VERSION`): no earlier version
  made a PSF product, so none is invalidated. `psf_from_product` refuses a
  stored product whose record lacks its identity or the centring of its
  phases. `image_resampling` returns `"unknown"` where the header of an
  image does not tell whether it was resampled, and `psf_from_file` refuses
  such an image until its resampling is declared.
* The way from a file of the PSF stage takes three new declarations of
  `PSFFile`. `reach` is the radius out to which a file padded with zeros
  beyond its model holds the PSF: the ratio of the profile of the stars to
  the file is fitted only inside it, and the profile of the stars is blended
  in at it, by radius, on every support, out to the corners of the square.
  The profile of the stars, per unit flux in their window, is taken per unit
  flux of the kernel itself in that window, so that the file enters the
  kernel only within its reach; taken per unit window flux of the file,
  which holds its padding or its taper there, it would scale every wing by
  the share of the window's light that the file holds. The stars sit at
  random positions within their pixels, so their profile is compared, on the
  rings inside the square of the support, with the file's mean over the whole
  of each ring about its centre, which the 121 sub-pixel positions of the
  kernel give, a position whose cell of 1/11 px straddles the edge of a ring
  counted in it by the share of the cell inside. Compared with the file at
  its centred position alone, whose pixels lie closer to the centre within
  each ring, the ratio came out about 5 per cent too low on the PSF of HST
  ACS in F814W, for stars that sit anywhere in their pixels, and tilted,
  falling with the radius where it should be flat; the light of the kernel
  from 8 px out to the reach of the file, about 16 px there, came out about
  4 per cent too faint. Without a far wing, the wings record the radius
  beyond which the kernel is zero, so that the flux within the support is the
  flux within that radius. A file that holds a sample exactly equal to zero
  within its reach, or, without a declared reach, where the stars are
  compared with it or the kernel takes it, stops the stage, which names the
  largest reach that leaves those zeros out; the search stops on any exact
  zero and catches a file padded with zeros, not one tapered to zero. Three
  limits: the profile of the stars, interpolated linearly between the means
  of its rings, puts too much light in a convex wing, in both ways, about one
  per cent beyond 16 px for an HST wing falling as `r^-2.9` and up to 2.6 per
  cent for a steeper one, as `r^-4.5`, and, beyond the reach of the file
  inside the window of the stars, that excess enters the window flux of the
  kernel and lifts the fitted c0 by about 0.05 per cent on the PSF of HST ACS
  in F814W, even when the file is right; its sigma-clipped rings lower its
  ratio to a file, most at 8 to 10 px, and the fitted c0 the more the
  brighter the stars: on the PSF of HST ACS in F814W by 1.4 per cent for
  noiseless stars, 1.1 per cent at a peak signal-to-noise ratio of 3000 per
  pixel, 0.3 per cent at 1000 and not measurably at 300; and the ratio takes
  the stars to sit at positions spread evenly over their pixels, so that a
  few stars carry the scatter of their own positions, about 0.8 per cent for
  one star on that PSF, which the errors of the ratio do not hold. `far_wing`
  continues the PSF beyond the reach of the stars from a published encircled
  energy that the caller declares, with its source, its effective wavelength
  or the reason none is given, and the radius where the far wing starts; the
  package holds no table. The far wing is the surface brightness `EE'(r) / (2
  pi r)` of a monotone interpolation of the table, its amplitude set so that
  the kernel holds the encircled energy of the table within that radius, the
  far wing inside it counted by its integral, and the profile of the stars is
  used only out to it, so that a kernel of 257 px can take the profile
  measured with the settings of the 129 px kernel. The record keeps the
  surface brightness of the kernel and of the far wing where they meet, with
  a warning when they differ by more than a quarter, and the light beyond the
  support, with a warning above 0.005; an alternative table gives its share
  of the flux and the digest of its kernel beside the first. Every product of
  the stage records its flux convention, `flux_convention`, with the same
  keys in every form: `reference_aperture_arcsec`, `source`, `factor`,
  `factor_alternative`, `applied` and `declared`. With a far wing, `factor`
  is the share of the flux in the reference aperture of the table that falls
  within the support, by which the fitted flux is divided in the reporting;
  with a declared `flux_reference`, `factor` is its declared share, applied
  in the same way; otherwise, as for the way from the stars, `factor` is None
  and the fitted flux is the flux within the support. The rules of the wings,
  which enter the identities of the products of both ways, change with them.
* `baymorph.preparation.noise`, the noise stage of the new preparation, under
  construction like the rest of `baymorph.preparation`: neither the runner
  nor the command line uses it yet. `measure_noise` sets, for one image, the
  stationary correlation of the sky that the noise model of the likelihood
  uses and the order of its Vecchia factorization. It estimates the
  correlation with both estimators of the sky correlation, `autocovariance`
  and `field_separated`, and tests on simulated skies of the same region
  whether light of sources beyond their masks changes the correlation (its
  sum up to lag 2 on three nested sky regions) and whether a large-scale sky
  field lies beyond lag 8 (its mean at the lags 9 to 16). When the first test
  does not pass, an inconclusive result included, or the second fires, the
  kernel of the fit is the `field_separated` one and `field_widths_mandatory`
  is True: the widths of the large-scale sky field are then mandatory for a
  fit of the image. Otherwise the kernel is the `autocovariance` one. The
  record gives the standard deviation of the sum of the kernel. The order is
  the first of 24, 48, 64 and 96 neighbours at which the widths that the
  factorization reports for a set of templates lie within about 5 per cent
  of their true widths under the exact correlation of the kernel, on either
  side, and fall short by at most 5 per cent for 90 per cent of the kernels
  estimated again on its simulated skies. When no order passes, the stage
  stops and gives every factor of every order, the side on which it fails,
  the kernel sum, its standard deviation over the simulated skies and the
  pixels of the sky region. The fit of the products of the new preparation
  builds the factorization with the order chosen.
* `baymorph.preparation.gain` and `baymorph.preparation.gain_routes`, the
  gain stage of the new preparation, also reached only from a script.
  `measure_gain` compares every route to the effective gain of the noise
  model that the image allows and gives the gain with its route, or stops
  with every route's numbers. A script computes the routes that a product
  records: `drizzle_gain` for an HST image drizzled from calibrated
  exposures, `coadd_gain` for a coadd of the Legacy Surveys,
  `sdss_frame_gain` for a corrected SDSS frame and `jwst_resample_gain` for a
  resampled JWST image. The stage adds the gain measured from the photon
  noise of the sources and, as lower bounds, the gains from the level of the
  sky. A route votes when its own checks pass and its standard deviation of
  `ln g` is at most 5 per cent. Two routes that vote agree when the 90 per cent
  interval of their ratio lies within 10 per cent, and stop the stage when they
  differ by more than 10 per cent and by more than three combined standard
  deviations. A single route that votes gives an unconfirmed gain. A witness
  that contradicts the gain on the side its rule names stops it. With no route
  that votes, the stage asks for a declaration,
  `{"gain": value, "reason": ...}` or `{"route": name, "reason": ...}`, which
  settles the gain in every state and is recorded beside the routes. When no
  route applies at all and no gain is declared, a lower bound of the gain,
  `gain_lower_bound`, tells whether the source variance can be neglected:
  when, under that bound, it stays below one per cent of the sky variance at
  the brightest pixel of the target, the product holds no gain, in the state
  `absent`, with a warning; otherwise the stage stops.
  - The drizzle route is judged against two witnesses of its gain: the
    weight map read as an inverse variance, once the median level of the sky
    region is taken off the image, and the sum of the sky correlation over a
    sky of at least 10 000 pixels. Each side of this bracket is judged with
    the combined standard deviation of the route and of its witness,
    `hypot(sigma, sigma_w)`, where `sigma_w` is the scatter of the witness
    over `WITNESS_SKIES` (50) simulated skies with the measured correlation of
    the sky region, drawn with the seed `witness_seed`, an argument of
    `drizzle_gain` (by default `WITNESS_SEED`, 161 803). The `bracket` of its
    record holds `lower_sigmas` and `upper_sigmas`, the combined standard
    deviation of each side and the ratio of the gain to its witness in its
    units; `witness_scatter`, the mapping of how the scatter was simulated;
    and `inside`, which is False when the gain lies beyond three combined
    standard deviations of a witness or when the scatter of a witness that
    is judged cannot be computed. A note says when the simulated skies cannot
    hold the measured correlation, because their circulant embedding raises
    their variance by more than `EMBEDDING_CLIPPING_NOTE` (5 per cent). With
    the square kernel, a declared scale ratio within `LOCAL_SCALE_RANGE`
    (7 per cent) of the nominal ratio of the header is the local scale the
    kernel takes; beyond it, or beyond 1 per cent with the Gaussian kernel, a
    note asks to check the declared pixel scales.
  - By default the measured route leaves out the pixels of the target, grown by
    two FWHM of the PSF. With `use_target=True` they enter the route, which is
    then a witness while another route votes. When only witnesses stand beside
    it, such as the gains from the level of the sky, which never vote, it votes
    alone and its gain is unconfirmed.
  - The measured route leaves out the windows near compact structure on the
    scale of the PSF, such as knots, star clusters, a nucleus or a dark spot,
    which it would otherwise read as photon noise, giving a gain that is too
    low. It looks for such structure in what a Gaussian smoothing of standard
    deviation 2 pixels takes from the image, filtered by the difference of
    Gaussians of standard deviation 1 and 4 pixels: a pixel is detected where
    this signal, brighter or darker, exceeds both five standard deviations of
    its noise and two per cent of the local smooth light, and the detections
    are grown by two FWHM of the PSF. On simulated galaxies of Sérsic index 4
    and an effective radius of 15 pixels, 300 times the sky variance at 6
    pixels from the centre, on resampled images with a PSF of FWHM 3 pixels
    and knots about the size of the PSF at 1.6 times the local light,
    the gain came out about 3 per cent low without the exclusion: the route's
    own check of the structure refused it in 147 of 200 images, and in the 17
    where it voted the gain was 3.1 per cent low on average. With the exclusion
    the route applied in all 400 images and voted in 396, with a mean
    `ln(g / g_true)` of -0.004 (standard error 0.001), as on the same galaxies
    without knots. Without knots, on native pixels with a PSF of FWHM 2.5
    pixels, the cusp of the galaxy lowers the gain by about 3.4 per cent
    without the exclusion, and the route voted in none of 12 images, its
    check of the structure refusing it in 11; with the exclusion the route
    voted in 389 of 400 images, with a mean of -0.006 (standard error 0.001).
    The exclusion has limits. At 100 and 30 times the sky variance, started
    from a tenth of the gain, the route voted in 99 and 64 of 100 images of the
    galaxies with knots, with gains 1.0 and 2.4 per cent low on average. With a
    PSF of FWHM about 5 pixels, as from the ground, the exclusion leaves out 35
    to 44 per cent of the information on the gain of a galaxy with compact
    structure in a noise-free emulation. On the simulated galaxies with knots
    it left out 42 per cent, and the route still voted in 93 of 100 images. On
    the default path, with the target left out, compact neighbours lose much of
    their information, and this path has not been tested on simulations. On
    fainter galaxies with such a PSF, and on the default path, the measured
    route will often not vote, and the routes that the product records, or a
    declaration, carry the gain. Leaving out the core of a bright galaxy also
    leaves out its brightest windows, where a variance that is not linear in
    the signal shows most, so the route's check of a quadratic term in the
    variance has less power: on simulated galaxies whose source variance in the
    brightest bin of the core exceeded the linear law by 40 and 60 per cent, it
    flagged 7 and 13 of 100 images, against 63 and 91 without the exclusion,
    and where the route voted the gain was 1.3 and 1.7 per cent low on average.
    Compact structure whose filtered signal stays below two per cent of the
    local smooth light still lowers the gain at very high signal to noise, and
    the detector, which is isotropic, misses charge-transfer trails and faint
    unmasked columns, which act along one axis.
  - One check of the gain failed. On 200 simulated skies about a faint galaxy,
    the gain from the level of the sky, `sky.level / sky.scale**2`, came out too
    high by 0.052 per cent on average (standard error 0.013), above the limit of
    0.050 per cent set before the check; the scale of the sky came out too low
    by 0.027 per cent, within its limit of 0.030. The limit was not changed, and
    the gain is not corrected. From one image to another this gain scatters by
    0.18 per cent.

### Changed

* The fast mode searches the posterior in another way. It made 4 long local
  searches, from the best of 256 points of the prior, and on a model with
  several components it could stop on a wrong galaxy and call the fit
  reliable. It now makes climbs in rounds of 8: for the built-in models 4
  start from the centre, sizes, axis ratios and angles read from the image and
  4 from the prior, 2 of these from one random point each and 2 from the best
  of 128; for a problem that proposes no starts, all 8 from the prior. With a
  Gaussian likelihood a climb is a least-squares fit on the whitened
  residuals. Once 24 climbs have converged, every distinct maximum of a model
  with several components, up to 8, is challenged by climbs from the same
  solution with two components exchanged and with its faintest component drawn
  again. The search is sure, and stops, when at least 24 climbs converged, at
  least 4 of them led to the best maximum, its challenge found nothing higher
  and no point evaluated anywhere is better than that maximum by more than 0.5
  in the logarithm of the posterior; it stops in any case after
  `fit.fast.starts` climbs, whose default goes from 4 to 64. `fit.fast.scan` is
  now the number of points of the prior examined in every round. Two new flags
  make a fit unreliable: `search_not_sure`, when the climbs ended before the
  search was sure, and `better_point_than_modes`, when a point of the search or
  of the draws is better than the modes kept by more than 0.5. The priors, the
  likelihood and the precision rule do not change with the search. On 37
  simulated galaxies of several components kept out of its development, every
  search was sure and ended on the right solution, although 28 of the 37 fits
  were unreliable, because their draws failed a check or because they had a
  second solution. On the 19 of them that the former search also fitted, the
  new one took 0.37 times the evaluations of the likelihood (median; the
  approximate renders of its derivatives are not counted), and the former one
  was wrong once. Being sure is evidence and not proof: the Fitting guide gives
  the chance that a better solution is missed, and says why the best solution
  of a model that does not describe the galaxy may not be the galaxy. On a
  large image a climb needs more memory than the former search, about 100 bytes
  for each pixel and each parameter in every worker process: lower
  `fit.fast.execution.processes` when the memory is short.
* A fast fit whose approximation was adapted to fewer than 10 effective draws
  per parameter is unreliable, with the new flag `adapted_from_few_draws`: its
  draws can miss a part of the posterior while their Pareto shape looks good.
* The central pixels of a Sérsic profile are integrated many at a time: an
  evaluation of the likelihood of an 81 x 81 px image takes less time with the
  models that use this integration, from 13.7 to 8.8 ms for `single_sersic` and
  from 21.9 to 11.5 ms for `bulge_disk` on an Apple M2 Pro. The images are the
  same to rounding.
* The reliability of a fast fit now rests on a precision rule for the ends
  of its credible intervals. A bootstrap of the weighted draws estimates the
  Monte Carlo error of the ends of the 68 % and 95 % intervals of every
  parameter, a periodic position angle on the branch of its posterior, and
  the fit is precise when 1.25 times the error of each end is at most 0.10
  of the half-width of its interval. A fit draws again once, with four
  times the draws, 8000 by default, when its first draws are flagged, with a
  Pareto shape above 0.7 or an effective sample size below 400, or when no
  flag makes them unreliable but their ends are not precise. The new draws
  come from the same approximation and the same state of the random
  generator, adapting the approximation again when its Pareto shape exceeds
  0.5: with the same seed, these are the draws of the first run of a fit
  with four times the draws. The fit returns them, and its flags and its
  precision are judged on them; ends still imprecise make it unreliable,
  with the new flag `interval_ends_imprecise`. First draws with a Pareto
  shape above 0.9, an effective sample size of at most 100, several modes
  or a fallback curvature, or from a search that is not sure or that saw a
  better point than its modes, are never drawn again. Flagged first draws are
  drawn again only inside the domain in which this was developed and scored
  offline against the evidence mode on simulated galaxies, not yet validated
  on fresh galaxies: the model `single_sersic`, an image of at most 401
  pixels a side, and first draws that put the median of `n` at 5 or more or
  the median of `q` at 0.85 or more. Outside it, every other model included,
  the fit is unreliable, with the new flag `outside_extension_domain`. The flag
  `effective_sample_size_below_400` is no longer raised, and an effective
  sample size of at most 100 makes a fit unreliable with the new flag
  `effective_sample_size_at_most_100`. The rule bounds how much the ends
  would move with other draws, not their bias: the Fitting guide lists the
  known limits of the fast mode, among them the ends that can stop short of
  a prior bound near which the posterior is skewed, and whose Monte Carlo
  error the bootstrap understates there. With the new search, the method is
  recorded as `multistart_logit_laplace_psis_v4`.
* `baymorph config --psf gaussian`, `make_config_from_fits` and
  `make_multi_observation_config` now convert the FWHM they read from the
  FITS header to the Gaussian before the pixel, the meaning of
  `psf.gaussian.fwhm`. The FWHM of the header describes the point sources of
  the image, which include the pixel, and was written unchanged, so the PSF
  was broader than the stars of the image by the pixel: by 5.9 % in FWHM at
  a header FWHM of 2 px and by 10.7 % at 1.5 px.
  A header FWHM of `F` px is now written as `sqrt(F**2 - 0.462)` px, the
  Gaussian of the same second moment. Both values are stated in a comment
  above the `psf` section of the written file and printed by
  `baymorph config`, or, with `--advise`, given among the warnings of the
  proposal and of its report. A header FWHM of at most 0.68 px, which cannot
  include the pixel, is refused. A FWHM given with `--gaussian-fwhm-pixels`
  or `gaussian_fwhm_pixels` is the Gaussian before the pixel and is written
  as given.
* The cutout stage of the new preparation, `resolve_cutout`, reached only from
  a script like the rest of `baymorph.preparation`, is now at version 4
  (`CUTOUT_VERSION`). It detects the sources in one pass, as version 3 did,
  its threshold measured on the whole working region, where the light of a
  galaxy that fills the region raises it and faint sources about the galaxy
  may stay undetected; a pass on the sky alone is an option of `detect`
  (`threshold_passes`). It leaves the exact zeros of an image whose stored
  values are continuous out of the detection, the profile, the far sky and the
  noise region, and counts the areas without data that the data enclose as
  masked, not as outside the image, in the completeness of the annuli; keeps
  another segment masked in the profile only when it holds a source above the
  light of the target by the local excess, `n_sigma` times the larger of the
  noise of the detection and the scatter of the smoothed image about that
  light; masks in the profile, by default (`target_sources` of
  `resolve_cutout`), the compact or bright sources inside the segment of the
  target beyond an inner radius about its position; and stops, with the
  remedy, on an image that holds no noise, or none between adjacent pixels, as
  when it is quantized more coarsely than its noise or its noise is correlated
  over more than about 12 pixels. Its automatic cutout can be too small for a
  galaxy of high Sérsic index and low surface brightness: on simulated skies
  with the PSF and a model of the noise of a DECam coadd, three galaxies of
  index 4.3 to 5.8 came out of fits in the fast mode with effective radii 29
  to 51 per cent too small, and the fast mode called all three fits reliable.
  For such a galaxy, compare the result with that of a larger fixed cutout
  (`mode="fixed"` with `size`): on those skies a fixed cutout reaching three
  effective radii made two of the three errors smaller without removing them
  and left the third unchanged.
* The noise stage of the new preparation, `measure_noise`, now bounds the
  calibration factors of an order on its kernel on both sides: an order passes
  when every factor of the templates on the kernel lies within [1/1.05, 1.05],
  so that the widths that the factorization reports for those templates lie
  within about 5 per cent of their true widths under the exact correlation of
  the kernel, on either side, where only the largest factor was bounded
  before. The kernels estimated again on the simulated skies keep the
  bound above alone, at least 90 per cent of them passing: their estimation
  noise can push a factor below the lower bound, which only makes the reported
  widths wider. An order that passed on its largest factor alone can now fail
  on its smallest; the stage then tries the next order, or stops with every
  factor and the side on which each order fails. The record of every order
  tried keeps its smallest factor on the kernel, `smallest`, beside `largest`,
  and, where the kernels estimated again were tried, their smallest factors,
  `replica_smallest`, beside `replica_largest`. The stage no longer warns when
  it chooses more than 24 neighbours, and its record and its rules no longer
  hold `fit_path` and `fit_path_neighbors`: the fit of its products builds the
  order chosen. The rules of the stage are at version 2 (`NOISE_VERSION`), so
  the identity of every noise product changes.

### Fixed

* The weighted quantiles of draws that hold equal values with different
  weights, and the smoothed weights of draws of equal weight, no longer depend
  on the platform: equal values keep the order of the draws.
* BayMorph now requires Astropy 8.0.3 or later. Astropy 8.0.0 to 8.0.2, and
  the releases before 7.2.4, did not apply a `BLANK` of 0, nor the `BLANK` of
  unsigned integers stored with an offset `BZERO`, so the pixels that an image
  stored in integers marks as undefined in these ways were read as values,
  zero in an unscaled image, and entered the analysis as data. Astropy 8.0.3
  reads them as NaN: they are pixels without data, and a cutout that holds
  them stops the preparation unless a mask excludes them, as for any pixel
  without data. BayMorph also requires a Photutils earlier than 4.0, which
  will remove the `progress_bar` argument of `deblend_sources` that BayMorph
  passes.
* The pocoMC backend now accepts a `log_uniform` prior, the prior that the
  observation advisor proposes for the flux and the effective radius. A fit
  with one stopped with a `TypeError` as soon as pocoMC was given the prior,
  so pocoMC could not fit those priors at all. The prior is given to pocoMC
  as the log-uniform distribution of SciPy on the same bounds, whose quantile
  function is the transform of the prior.
* A Gaussian PSF now includes the response of the pixel. Its kernel was the
  Gaussian sampled at the pixel centres, convolved with the profile
  integrated over the pixels, which left the pixel out for light that a
  pixel does not resolve: a point source, a cusp, a component thinner than a
  pixel. At 2.5 px FWHM a centred point source came out 7.6 % too peaked, and
  the peak of a Sérsic profile of index 4 was 4.1 % too high at an effective
  radius of 1 px and 1.6 % at 8 px; at 1.5 px FWHM the point source was 21.6 %
  too peaked. Every kernel of `GaussianPSF` is now the Gaussian integrated
  over the pixel, exact at any sub-pixel position, and a model follows the
  effective-PSF rendering of empirical PSFs; a point source is the effective
  PSF at its exact position. A simulated observation (`make_observation`) is
  drawn the same way, on a domain extended by the half side of the kernel,
  so a fit renders exactly the model that simulated the image. `fwhm` keeps
  its meaning, the FWHM of the Gaussian before the pixel, so a star in the
  image is broader by the pixel, 3.8 % in FWHM at 2.5 px. A fit with a
  Gaussian PSF to a real image or to an image made by another program gives
  other values than before, and its evidence and checkpoints are not
  comparable with those of earlier versions. This version fits exactly the
  model with which it simulates an image; images simulated by earlier
  versions keep the old rendering. The noise-equivalent area of a Gaussian
  PSF in the observation advisor now includes the pixel too: 7.5 % larger
  at 2.5 px FWHM, 12 % at 2 px and 26 % at 1.5 px.
* A sky without noise stored in double precision, as in a mock image, now has
  a scale of 0 on every platform: in `estimate_background_constant` with
  `detrend=True`, in the far sky of the cutout stage and in `sky_scale`, which
  then stops with its own message, "The sky region holds no noise". Fitted
  with a plane, such a sky scatters only by the rounding of its values and of
  the fit, which some linear-algebra libraries make a few units in the last
  place: the clipping took that rounding for noise, and on those libraries the
  truncation correction could not invert the clip and stopped with a message
  about the correction instead. The clipping now stops once the scatter does
  not exceed a bound on that rounding, the machine epsilon times the number of
  values times their largest absolute value (`rounding_tolerance`, in
  `baymorph.stats.robust`), the bound that the sky plane of the detection and
  `sky_scale` already applied, and no correction is made. Values whose scatter
  stays above the bound through the clipping give the same results as before.
  A noise below it, under about 1e-11 of the largest absolute value in a sky
  of 40 000 pixels, which only values in double precision can hold, is now
  taken for rounding too, as `sky_scale` already took it. A sky without noise
  that varies across its region, such as a tilted plane, stored in single
  precision as in a mock written as 32-bit floats, still scatters about its
  plane by the rounding of its values to 32 bits, far above the bound, and
  keeps a small positive scale.
* A star of a PSF made from the stars is no longer lost when its centre lies
  in a pixel next to that of its listed position. Each star is cut on a
  window about the pixel nearest its window centroid, which is measured in
  the star's own cutout about its listed position. When the cutout was no
  larger than the window, as for every star when the stars share one cutout
  size, such a star was left out: silently by the empirical PSF builder of
  the pipeline and by `star_profile`, and with the cut `window` in the
  records of `build_psf_from_stars` and of `check_psf_against_stars` against
  models. On synthetic fields with positions listed off by 0.09 ± 0.11 px
  along x and 0.19 ± 0.13 px along y, 46 of 160 stars were lost. On
  synthetic fields with exact positions, at the peak signal-to-noise ratios
  of the stars of an HST ACS tile, 12 of 400 stars were lost, 10 of them
  within 0.02 px of the edge of their pixel, so the loss fell mostly on the
  stars at the extreme sub-pixel phases. The window is now cut about the
  pixel of the centroid from the image and may reach one pixel beyond the
  cutout; every star kept before is cut exactly as before. A star that still
  cannot be cut is left out with its cut, `cutout_off_image`,
  `window_shift`, `window_off_image`, `window_excluded`, `window_isolation`
  or `window_flux`, and the reason: in the records of `build_psf_from_stars`
  and `check_psf_against_stars`, in the new `dropped` of `EmpiricalPSFBuild`
  and `dropped_stars` of `psf_metadata.json`, and in a warning, which
  `star_profile` gives too. The identities of the PSFs made from the stars
  and of the checks of a PSF against the stars now hold the rule of the cut,
  so they change once.

### Upgrading from 0.7.1

* Install BayMorph again in an environment made for an earlier version, for
  example with `python -m pip install -e ".[dev]"` in a clone: pip then
  upgrades Astropy to 8.0.3 or later, which a `git pull` alone leaves as it
  was.
* Delete `starts: 4` under `fit.fast` from the configurations made by an
  earlier version. Every `config_resolved.yaml` holds it, that of an evidence
  fit too. The value is still accepted, but it is now the largest number of
  climbs of the search, which is never sure with fewer than 24: a fast fit with
  it warns when it begins and is always unreliable, flagged `search_not_sure`.
  Without the key, the fit uses the new default, 64. An evidence fit does not
  use it.
* In code that reads the flags of a fast fit, read the new flags
  `search_not_sure`, `better_point_than_modes` and `adapted_from_few_draws`,
  all of which make a fit unreliable, and read `interval_ends_imprecise`,
  `effective_sample_size_at_most_100` and `outside_extension_domain` in
  place of `effective_sample_size_below_400`. A fast fit that draws again
  spends about five times the likelihood evaluations of its first draws on
  its draws.
* Under a Gaussian PSF, as under an empirical one, the axis ratio of every
  Sérsic-type component must now be at least 0.25: a configuration whose
  prior of `q` reaches below it is refused. A FWHM measured on the stars of
  an image, or read from a seeing keyword, includes the pixel: declare
  `sqrt(fwhm**2 - 0.462)` px as `psf.gaussian.fwhm`. A configuration that an
  earlier version made from the FWHM of the header holds that FWHM: make it
  again, or declare the converted value. `ImageInferenceProblem`
  refuses a `psf` that includes the pixel response, a `GaussianPSF` or an
  `EmpiricalPSF`, which it would apply to an image the model has already
  integrated over the pixels: bind the PSF to the model with
  `ConvolvedModel` or the model factory. For the same reason,
  `convolve_with_psf(model.render(shape), GaussianPSF(fwhm))` now applies the
  pixel twice: draw a model through a Gaussian PSF with `ConvolvedModel` or
  `make_observation`. A model drawn through a Gaussian PSF by
  `ConvolvedModel` must now declare its centre and render on a finer grid,
  `centre()` and `scaled()`, as under an empirical PSF; the built-in models
  do. A checkpoint of a fit with a Gaussian PSF made by an earlier version is
  not resumed.
* An empirical PSF built by an earlier version whose `n_candidates_used` is
  smaller than the number of its `used_candidates` left stars out: build it
  again in a new output folder or with `outputs.overwrite: true`.
  `star_window`, in `baymorph.pipeline.empirical_psf_builder`, now requires
  the keyword `excluded` and raises `StarWindowCut`, with the cut and the
  reason, where it returned None.
* A cutout of the new preparation made by 0.7.1 or earlier, by version 3 of
  the rules of its stage, has another identity than one made now: make it
  again with `resolve_cutout`.
* A noise product made by version 1 of the rules of the noise stage is
  refused by the fit of the products of the new preparation. Run
  `measure_noise` again, then `measure_gain`, whose product names the noise
  product, and save them with `save_preparation`, with `overwrite=True` to
  replace the earlier products in the same store.

---

## [0.7.1] - 2026-12-03

This release refuses a preparation made by 0.7.0 or earlier, so every image
must be prepared again: 0.7.0 reused without a word a preparation made by
0.6.0 of an image in small physical units, whose sky it computes
differently. A joint fit of several images now checks its posterior against
its declared priors, and takes the summary of a shared or independent
periodic position angle on the branch of its posterior, as the fit of one
image does. Configuration entries that a fit refused only after the
preparation or the sampling, or ignored, are now refused when the
configuration is read, and the preparation refuses a target outside the
image before it writes any file. A finished fit of one image is reloaded
after a change that cannot alter it, such as the format of the figures, and
the corner plot takes the median and the credible intervals of a periodic
parameter on the branch of its posterior. Some configurations must be
updated: see "Upgrading from 0.7.0" below.

### Added

* A joint fit of several images now checks its posterior against its
  declared priors, as the fit of one image does: the contact with a prior
  bound and the prior-data conflict of each normal prior, with the same
  warnings. The values checked are those of the joint corner plot: a shared
  parameter under its name, an independent one as `<name>__<image>`, and a
  hierarchical or wavelength-coupled parameter as its value in each image,
  `<name>__<image>`, against its declared prior. The verdict is recorded
  under `prior_boundary_diagnostics` in the diagnostics of the joint
  posterior, in `summary()` of the joint result, in `posterior.npz` and in
  the joint `fit_summary.json`. A position angle or the phase of the spiral
  arms whose prior is uniform over its period has no bound to touch and is
  listed as not evaluated, in every coupling. Before, a joint fit ran
  neither check.

### Changed

* The observation advisor raises the lower bound it proposes for `c0` of
  `boxy_sersic` to the lowest value for which the rendering is validated
  over the prior of `q`, and says so in the proposal: with a declared `q`
  from 0.25, the proposed `c0` starts at 0 instead of -0.5, which
  configuration validation refused. A declared `c0` is never changed.
* Three entries that a fit refused late are now refused when the
  configuration is validated, before any work and in either inference
  mode: a `fit.comparison.metric` other than `bayes_factor`, an unknown
  entry of `fit.likelihood` or of its `factorization` under the
  `correlated_gaussian` likelihood, and an entry of `fit.sampler` other
  than `name`, `seed`, `execution`, `init` and `run`, and `mode` for
  Dynesty. The metric was refused only after every model had been fitted,
  and only when the comparison was enabled; the likelihood entries only
  when the fit built the likelihood, after the preparation and the PSF;
  the sampler entries only when a fit of the evidence mode built its
  sampler. A `fit.likelihood` that is neither a mapping nor a string, the
  type, is refused alike.
* A target given on the sky, to `baymorph config --target-ra
  --target-dec`, `make_config_from_fits` or the observation advisor, and a
  target in pixels given to the advisor by `set_target_position(x, y)` or
  by clicking with `select_target()`, is now accepted over the same extent
  as a target in pixels of `baymorph config`: x from -0.5 to the width
  minus 0.5, and y likewise. They were accepted only from 0 to the width
  minus 1, so a position on the outer half of an edge pixel was refused
  there and accepted by `baymorph config`.
* A finished fit of one image is now reloaded after a change that cannot
  alter it. The digest of the configuration that `COMPLETE.json` records, and that a
  later run compares before it reuses the fit, no longer covers the
  `diagnostics` section, `outputs.overwrite`, the `progress` flags of
  `fit.sampler.execution` and `fit.fast.execution`, or the priors of the
  other models under `fit.priors`. Changing the format of the figures, or
  running with `outputs.overwrite: false` an analysis made with `true`,
  therefore reuses the fitted models instead of stopping with
  `FileExistsError`; any other change of the configuration is still
  refused. A finished fit made by another BayMorph source or other library
  versions is refused, as before, and the error now gives that reason
  rather than a change of configuration. A joint fit is never reloaded:
  with `outputs.overwrite: false` it still stops with `FileExistsError`,
  and its `COMPLETE.json` still digests the whole joint configuration.
* A joint configuration now refuses an unknown entry of its `fit.sampler`
  or of its `fit.likelihood` when it is read, by every stage of the runner
  and by the joint fit, before any image is prepared, with the rules of the
  fit of one image. Its sampler entries were refused only when the fit
  built the sampler, after every image was prepared, and an unknown entry
  of its likelihood block only through an image that inherited the block;
  when every image declared its own block, the entry was ignored.
* Error messages and printed hints, the tutorial notebooks and the example
  configuration no longer cite the identifiers of internal design decisions
  (`AD-` and three digits): each states its rule in plain words. Product
  metadata still records the identifier of its decision, and five messages
  of the sky-correlation calibration and of its nearest-neighbour
  factorization still cite one, because the source of those two modules is
  part of the identity of the products they compute. When the sky of an
  image is below ten times its scale, `baymorph config` now also says that
  `measured_sky` is not offered, because it is the source that failed.

### Fixed

* A top-level section of a configuration written as a list, a number, a
  string, a boolean or `null`, such as a `fit:` line with nothing under
  it, is refused before any work with the section and the type found, and
  so are a `fit.sampler` and a `fit.likelihood.factorization` that are not
  mappings. `fit: []` stopped the reading of the configuration with an
  `AttributeError`, a `diagnostics` section that was not a mapping was
  accepted and then stopped the first stage of the run, `fit.sampler: []`
  was replaced by the default sampler, and a factorization that was not a
  mapping was refused only when the fit built the likelihood.
* The preparation now refuses a `data.target_position` outside the image,
  written by hand in a configuration, before it writes any file, with the
  size of the image and the extent it covers, as `baymorph config` does.
  It used to shift the cutout inside the image and take the detected
  source nearest to the position: a 201 x 201 image with its galaxy at
  (100, 100) and the target at (250, 100) was prepared, with the target 25
  pixels from the centre of the cutout. The output folders are now made
  only once the image is open and the target checked.
* The corner plot now takes the median of a periodic parameter, a position
  angle or the phase of the spiral arms whose prior is uniform over its
  period, on the branch of its posterior, as its summary does. The dashed
  median line, the median lines and marker of the two-dimensional panels
  and the median and one-sigma interval written by `write_medians=True`
  used linear quantiles, which put the median of an angle whose posterior
  straddles the end of its range between the two ends, where the posterior
  has no weight. `corner_plot` takes the periods as `periods`, one entry
  per parameter; `fit.corner()` and the corner plot of the diagnostics
  pass those that the fit records. The shaded credible intervals of its
  diagonal panel are taken on the same branch, and an interval that crosses
  an end of the range is shaded at both ends. The one- and two-dimensional
  marginals are still drawn on the range of the prior.
* The models of `boxy_sersic`, `core_sersic`, `bulge_broken_disk`,
  `bulge_disk_bar`, `bulge_disk_ring` and `bulge_disk_spiral` now accept
  `allow_unconverged` in `render` and `render_components`, as the other
  families did; they raised `TypeError` when it was given. It acts on the
  Sérsic bulge and the exponential discs, whose image with the `adaptive`
  validation renderer can now be kept when some pixels were not converged.
  The boxy and core-Sérsic profiles, the broken disc, the bar, the ring and
  the arms accept it and still raise `ValueError` when their adaptive
  integration does not converge, so it changes nothing for `boxy_sersic`
  and `core_sersic`. It must be True or False.
* The disc with spiral arms of `bulge_disk_spiral` now renders its
  exponential disc with the controls given to `render`. `integration_order`,
  `rtol`, `atol`, `max_depth` and `allow_unconverged` reached only the arms,
  so a disc whose centre the `adaptive` validation renderer could not
  converge at its default depth raised `ValueError` whatever was asked. A
  control that is not given keeps the default of each part, so the
  rendering of a fit, which gives none, is unchanged.
* Every stage of the runner, the preparation and the PSF included, now
  resolves a joint configuration as the fit does, before any image is
  prepared: a `fit.multi_observation.parameters` that does not declare
  exactly the parameters of the model, an invalid coupling or prior, a
  prior that leaves the validated domain of the PSF of an image, such as an
  axis-ratio prior below 0.25 in an image with an empirical PSF, or a model
  without a geometry contract, is refused there.
  `make_multi_observation_config` also refuses a prior outside the
  validated domain of the PSF before it writes any file. Before,
  `baymorph run` prepared every image, built the PSFs and measured the
  noise, and only the fit refused such a configuration; the configuration
  maker wrote a joint configuration that the fit then refused.
* In a joint fit of several images, the posterior summary of a shared or
  independent position angle whose prior is uniform over its period is now
  taken on the branch of its posterior, as in the fit of one image. The
  joint result records the period and the range of these angles, which
  `InferenceResult.summary` and `median_parameters` read. Before, every
  joint summary was linear, and a posterior near +/- pi/2, which lies on
  both ends of the range, gave a median near the middle of the range with a
  very wide interval. A hierarchical or wavelength-coupled angle is still
  not periodic, and the posteriors of each image that `physical_posterior`
  returns record no period. The sampling is unchanged. A joint result saved
  by an earlier version records no periodic parameters, so its summaries
  stay linear.
* A preparation made by 0.6.0 is no longer reused. 0.7.0 corrected the sky
  scale and the sky plateau that the preparation computes for an image in
  small physical units, such as erg/s/cm2/A, yet it reused without a word
  the preparation of such an image made by 0.6.0: on a simulated image
  scaled to such values, the background of that preparation was 0.32
  percent high and its noise map 1.68 percent high at every pixel. The prepared products now
  record a new version of their identity, and a preparation of an earlier
  version, made by 0.7.0 or earlier, is refused before it is used, with a
  message that names its version.

### Upgrading from 0.7.0

* Write `fit.comparison.metric` as `bayes_factor`, or omit it, also when
  the comparison is disabled. Move a native sampler option written beside
  `name` in `fit.sampler`, such as `nlive`, under `fit.sampler.init` or
  `fit.sampler.run`, and remove `correlation_logdet_fingerprint` from
  `fit.likelihood`, which 0.7.0 ignored: each is refused before any work,
  also by a fit of the fast mode. `make_likelihood` refuses
  `correlation_logdet_fingerprint` too, which it dropped without a word.
* In a joint configuration, move a native sampler option written beside
  `name` in `fit.sampler`, such as `nlive`, under `fit.sampler.init` or
  `fit.sampler.run`, as in the configuration of one image, and remove an
  unknown entry of the joint `fit.likelihood` block, which 0.7.0 ignored
  when every image declared its own block.
* In a joint configuration, declare the complete
  `fit.multi_observation.parameters`, with valid couplings and priors,
  before running any stage: the preparation, PSF and noise stages now
  refuse a configuration that the fit would refuse, which 0.7.0 prepared.
* Correct a `data.target_position` that lies outside the image, which 0.7.0
  accepted by preparing the detected source nearest to it: the preparation
  now refuses it before it writes any file.
* Prepare every image again: a preparation made by 0.7.0 or earlier is
  refused, also when its image, mask and settings are unchanged. Give the
  analysis a new `object.name`, so that the earlier products stay as they
  are, or set `outputs.overwrite: true`. The background and the noise map
  of an image in small physical units prepared by 0.6.0 change, and so do
  the fits made on them. Under `outputs.overwrite: true`, `fit()` then
  refuses the sky correlation `correlated_gaussian_noise.npz` and the
  factorizations in `correlated_gaussian_vecchia/` measured on the earlier
  preparation: delete both from `image_preparation/`, or use a new
  `object.name`.

---

## [0.7.0] - 2026-12-02

This release adds a fast inference mode, which approximates the posterior in
minutes without the evidence and flags an approximation that fails its
checks. It also adds `fit.sampler.seed`, one seed for the three nested
samplers. Many configurations that were accepted and then misread, or that
failed only after the sampling, are now refused before any work. An
interrupted run of several models continues, and reloads the models already
fitted with the same configuration and code. In the fit of one image, the
posterior summary of a periodic position angle is taken on the branch of its
posterior. The radial residual panel of the diagnostics is in units of the
error of each annulus median, and the joint corner plot draws a
hierarchical or wavelength-coupled parameter as its value in each image.
The observation advisor's readings of the gain and the saturation level of
combined images, and of the pixel scale of a celestial WCS, are corrected.
Some configurations and products of 0.6.0 must be updated: see "Upgrading
from 0.6.0" below.

### Added

* The validation campaigns of several observations have a read-only
  `read_results()`: it reads every saved case of a finished campaign without
  running, preparing or writing anything. `run` and `load_case` still reuse a
  result only when its whole identity matches, so after any change of the
  BayMorph source a finished campaign could no longer be read; `read_results`
  also accepts a result made by another BayMorph source or other library
  versions, and records in the metadata of each recovery result which of them
  differ. A result of another campaign, case, truth or sampler settings is
  still refused. Each saved result now records the digest of each part of its
  identity beside the overall one; for a result saved earlier, which parts
  differ cannot be told, and they are recorded as unverified. Missing and
  unreadable results are listed.
* The summary of a periodic parameter now says whether it locates the
  posterior: `constrained` is false when the resultant length is below
  0.5, a posterior spread over the period whose median and interval
  locate nothing, and true otherwise. It is a flag only: the summary is
  taken on the branch of the posterior either way. `InferenceResult.summary`,
  `PosteriorSamples.summary` and the validation adapter, in its metadata
  beside `periods`, carry it.
* The prior-boundary diagnostics of a fit now test every normal prior for
  a conflict with the data: the posterior weight more than 7 standard
  deviations below its mean and the weight more than 7 above it are
  recorded under `prior_data_conflict` in
  `fit.summary()["prior_boundary_diagnostics"]` and in `fit_summary.json`,
  with their own status and flagged parameters, and the fit warns when
  either reaches 1 %. The boundary tests are unchanged. The documentation
  of the normal prior now states the reach of its unit-cube transform in
  double precision, from -38.47 to +8.21 standard deviations about the
  mean for Nautilus, Dynesty and the fast mode; pocoMC samples the normal
  distribution itself.
* A fast inference mode. With `fit.mode: fast`, or `baymorph run --mode
  fast`, BayMorph approximates the posterior in minutes instead of running a
  nested sampler. It finds the posterior modes from several starting points,
  measures their curvature, and reweights draws from that approximation with
  the exact likelihood, with Pareto-smoothed importance weights. The priors,
  the likelihood and the parameters are those of the default mode, now
  called `evidence`, which stays the default. The fast mode computes no
  Bayesian evidence, so it refuses model comparison, and it is not yet
  available for joint fits of several observations. Each fast fit is written
  to `fits/<model>/fast/` and reports whether its approximation is reliable.
  It is not when its weighted draws are too poor, when the posterior has
  several modes of non-negligible mass, or when the curvature at a mode
  could not be measured inside the posterior support. Then `baymorph run`
  ends with exit status 3, and the evidence mode is the one to run. On a
  strongly curved posterior its intervals can still come out too narrow
  without a flag: the Fitting guide lists its limits. Its settings live in
  `fit.fast`.
  `fit.fast.draws` must be at least 400: a fast fit whose effective sample
  size is below 400 is flagged unreliable, and the effective sample size
  cannot exceed the number of draws, so a configuration with fewer draws is
  refused before the fit runs.
* `fit.sampler.seed`, one seed for the three nested samplers, Nautilus,
  Dynesty and pocoMC. Without it BayMorph draws a seed for each fit. The
  seed used, whether it was declared or drawn, and whether the fit resumed a
  checkpoint are written in `fit_summary.json` and `posterior.npz`, so every
  fit of the evidence mode can be run again with its seed. A seed repeats a
  Nautilus or Dynesty fit only with the same number of processes, which
  `processes: auto` takes from the machine, and the number used is written
  beside the seed, under `sampler.execution.processes`. pocoMC repeats a
  seeded fit with any number of processes. The guide and the configuration
  reference say so.
* `MultiObservationParameterLayout.physical_posterior` turns the weighted
  joint posterior into the weighted posterior of each image's physical
  values. A hierarchical or wavelength-coupled parameter is sampled through
  latent coordinates; each sample is mapped through the same routing the
  likelihood evaluated, and keeps its weight, so the value of that
  parameter in each image can be summarized like any other.
* `baymorph.preparation`, a new preparation of observations, under
  construction. Neither the runner nor the command line uses it yet.

### Changed

* The Sersic 'adaptive' validation renderer now refuses an image in which
  some pixels are not converged at max_depth: it raises ValueError giving
  their number, max_depth, rtol and atol, and the remedies, a larger
  max_depth, a looser tolerance or the production 'hybrid' renderer. It used
  to return the image with a RuntimeWarning for each such pixel. With
  render(..., allow_unconverged=True), or the same keyword of
  render_components, the image is returned as before, with one
  RuntimeWarning that gives the number of pixels. integrate_adaptively keeps
  its contract, a flagged result and one RuntimeWarning per call; its new
  keyword warn_unconverged=False leaves the warning to the caller.
* The lowest c0 of boxy_sersic now depends on the lowest axis ratio its prior
  of q allows: -0.8 from q = 0.7, -0.5 from 0.4, -0.35 from 0.3 and 0 below,
  instead of -1 at any q; the validated domain of the bar of bulge_disk_bar
  starts at q_bar = 0.3 instead of 0.2. The default priors start at c0 = -0.5,
  with q from 0.4, and at q_bar = 0.3 (q_bar from 0.3 to 0.7). The corners of
  more discy isophotes, and the edge of a thinner boxy bar, are sampled at
  pixel centres outside the window of the effective-PSF rendering and alias
  when they run along the rows of pixels, which the validation of these
  families, at one position angle, did not see; measured at 18 position angles
  about the rows, columns and diagonals of the pixels, their flux then changes
  with the sub-pixel position of the centre by more than 0.1 percent. A
  configuration that declares a prior beyond these bounds is refused; a fit
  with the former defaults has another prior volume and evidence.
* Under an empirical PSF, the default, the prior of the axis ratio of every
  Sérsic-type component must now stay at or above 0.25, in every model, the
  four original ones included: q, or q_bulge and q_disk. A thinner component,
  sampled at pixel centres outside the window of the effective-PSF rendering,
  aliases on the pixel grid: measured at 18 position angles about the rows,
  columns and diagonals of the pixels for indices of 1 and 4 and effective
  radii from 5 to 60 px, at 0.2 its flux changes with the sub-pixel position
  of the centre by more than 1e-5, or its largest pixel error exceeds twice
  that of round isophotes. A flattened compact core keeps a larger error at
  its centre, up to 1.3e-4 of the peak at q = 0.25 for n = 4 and an effective
  radius of 5 px, against 4.5e-5 when round. A Gaussian PSF, whose pixels are
  integrated adaptively, has no such bound. A joint fit applies it to shared
  priors, when any image has an empirical PSF, to the independent prior of
  each such image, and to the prior of a hierarchical or wavelength-coupled
  axis ratio, whose value in every image has the support of that prior. A beta
  prior on 0 to 1 for q is therefore refused under an empirical PSF; declare
  lower: 0.25.
* The observation advisor lowers the upper bound it proposes for the
  break radius of core_sersic, when needed, to the largest value that
  keeps the core scale at least 0.02 px over the proposed priors, and
  says so in the provenance of the prior. From 0.1 to 120 arcsec through
  the pixel scale, rb would otherwise reach a spike below the validated
  domain at pixel scales between about 0.04 and 2 arcsec, and the
  advisor refused its own proposal; at 0.2 arcsec per pixel the bound
  falls from 600 to 59.75 px, about 12 arcsec, and from 0.1 to 2 arcsec
  per pixel it is 59.75 px wherever the proposed re starts at 1 px. A
  declared rb is never changed.
* A core_sersic prior is now refused when its core scale, the radius
  about which the light of the core lies, falls below 0.02 px anywhere in
  the prior box of re, n, rb and alpha. A break radius far above re,
  with a low index and a soft transition, gathers that light into a spike
  far below a pixel, outside the domain in which the rendering is
  validated: at a core scale of 0.01 px the steepest spikes (alpha 0.7
  to 0.8, gamma 0.9) err by up to 1.4 percent of their peak, beyond the
  1 percent to which the rendering of the families is validated, and
  from 0.02 px they stay within it. The smallest core scale is found on
  a grid of nine values per parameter, and the message names where it
  falls and the bounds to move. The default prior of n for core_sersic is now uniform from 1.5 to
  6 instead of 0.5 to 6: the smallest core scale of the default priors
  rises from 1.6e-5 px to 0.029 px, at re = 1, n = 1.5, rb = 20 and
  alpha = 0.5. A configuration that declares n from 0.5 is refused; its
  fit and its evidence differ from one made with the new default.
* The recovery prior of the multi-observation validation workspace now
  gives the position angle one axial period, uniform from -pi/2 to pi/2,
  as the packaged priors of `theta` do, instead of -1.5 to 1.5. A truth
  between 1.5 and pi/2 in absolute value, a valid orientation, was
  refused; a truth outside the period is still refused before any file
  is written.
* The flux review of the observation advisor no longer blocks a flux
  prior you declare, through `flux_prior`, `model_priors` or the
  `--uniform-prior` option of `baymorph config --advise`. When the flux
  measured on the target lies outside that prior, or within the first or
  last 5 percent of its prior probability, the proposal warns, says where
  the measured flux falls in the prior, and keeps the prior as declared;
  `proposal.write(accept=True)` writes it, and the new
  `declared_flux_prior_reported` attribute of the proposal records the
  warning. A flux prior the advisor proposes still blocks the write until
  it is reviewed.
* Dynesty's `fit.sampler.init.rstate` is no longer accepted: declare
  `fit.sampler.seed` instead. Nautilus's `init.seed` and pocoMC's
  `init.random_state` still work when `fit.sampler.seed` is absent;
  declaring both is an error. The example configuration declares
  `fit.sampler.seed`.
* The Cash and Poisson-Gaussian likelihoods are rejected for every fit
  run from a configuration, as the independent Gaussian already was. Both
  model an image in detector counts, while the prepared image is the
  science cutout minus a constant background, with no conversion to
  counts. They remain available through the Python API.
* The help and the error of `baymorph init` now say that `--force`
  replaces the packaged example configurations and tutorial notebooks
  already in the directory, edits included, and keeps every other file.
* When the sky correlation of an image is rejected because its kernel is
  not positive definite, the message now says where the spectrum reaches
  its minimum and how strong the correlation beyond the kernel is, and
  names the likely cause: a large-scale field, for which it advises the
  field-separated estimator, or band-limited noise, as in resampled or
  drizzled images, for which no estimator setting helps. The rule itself is
  unchanged.
* The residual panel of the radial-profile figure of `diagnostics()` shows
  the residual of each annulus in units of the error of its median, instead
  of Δlog10 I, so a correct model scatters within a few units at every
  radius; `fit.radial_profile()`, which has no pixel ranges, shows the
  fractional residual. Medians the logarithmic panel cannot draw, and
  residuals beyond the axis range, are marked with triangles, and the
  legend sits beside the panels.
* The corner plot of a joint fit draws each hierarchical or
  wavelength-coupled parameter as its value in each image, named
  `<name>__<image>` like an independent parameter, with the weights of the
  joint posterior, in place of its sampled correlation and latent
  coordinates, which have no direct physical meaning.
* The resampling variance factor that the observation advisor takes, and
  `baymorph config --resampling-variance-factor`, is now described for
  every combined image: the ratio of the variance of a pixel to the
  variance that the gain of the detector gives at the same signal, 1 for
  one exposure that was not resampled or for a sum of exposures, 1/N for
  the mean of N exposures and about pi/(2N) for their median when N is
  large, times the factor of any resampling. Read as a factor of the resampling alone, it
  led to declaring 1 for an averaged stack, whose effective gain is then N
  times too small.
* `run_corner_diagnostics`, `run_residual_map_diagnostics` and
  `run_radial_profile_diagnostics` take a `base_dir` keyword, the folder
  against which the configuration of each image is found, for a joint
  configuration given as a mapping, and refuse such a mapping without it.

### Fixed

* The radial-profile diagnostics no longer print the NumPy warning
  "All-NaN slice encountered" after a fit, also when an accepted fit is
  reused: an annulus that holds no measured value, for instance no unmasked
  pixel, gets NaN in its posterior bands, as before, without the warning.
* Figures typeset with LaTeX lost the minus sign of negative numbers, such
  as the tick labels of a logarithmic axis, when Matplotlib 3.11.0 was
  installed: that release maps the minus of the TeX symbol font to nothing
  in the fonts it embeds in a PDF, so "-1" read as "1". BayMorph now
  requires a Matplotlib other than 3.11.0 and refuses to typeset a figure
  with LaTeX under it, naming the remedy: upgrade Matplotlib, or set
  `BAYMORPH_USETEX=0`.
* With outputs.overwrite: false, a simulation now also stops before writing
  anything when the figure of its PSF,
  psf/diagnostics/empirical_psf_diagnostic.pdf, exists already. The figure
  was the only product of the simulation that the check did not cover, so
  a second realization replaced the figure of the first while it refused
  to replace the image, the PSF, the truth and the resolved configuration.
  The path is now defined once, beside the other PSF products.
* The position angles of boxy_sersic, core_sersic and the four composite
  families, and the phase of the spiral arms of bulge_disk_spiral, are
  now declared periodic with period pi, in the model definition
  (ModelDefinition.periods), as the position angle of single_sersic
  already was; the winding of the arms is not periodic. With their
  default priors, uniform over one period, the fast mode now moves the
  cut of the period away from the posterior, where a posterior near the
  ends of the range was split or partly lost; the prior-boundary
  diagnostics no longer report these angles at a bound; their summaries
  are taken on the branch of the posterior; and a simulation truth is
  drawn on their period in the corner plot. The nested samplers, their
  posterior and the evidence are unchanged.
* The recovery summary of `baymorph.validation` (`summarize_recovery`) and
  the calibration diagnostics (`calibration_from_inference_result`,
  `summarize_calibration`) compare the truth of a periodic parameter on
  the branch of its estimate, as the recovery of one case already did: the
  bias, the scatter and the median error use the truth moved by whole
  periods next to the estimate, the 68 % coverage treats the interval as an
  arc of the circle, which holds the truth when one of its representatives
  lies in it, and the calibration takes the median and the 68 % interval of
  the periodic summary. The calibration also takes the posterior mean and
  the 95 % interval of a periodic parameter on the branch of its summary:
  the mean error uses the truth moved next to the median, and the 95 %
  coverage treats the interval as an arc too. A true angle
  near one end of the range, recovered at the other, counted as an error
  of about pi.
* The logarithmic image panels (plot_log_image, the data and model panels
  of plot_log_data_model_residual, the residual-map report and its PSF
  panel) set their lower limit relative to the brightest pixels, at
  1e-4 of the 99.9th percentile, instead of at an absolute 1e-3. An image
  in small units, such as Jy per pixel, was drawn as one uniform value;
  the PSF panel now shows four decades of its wings.
* A fast fit now flags `hessian_outside_support`, and so is unreliable,
  when any mode it found has a fallback covariance, also a mode then
  dropped for its small Laplace mass. That mass comes from the fallback
  covariance, of unknown quality, so a mode could be dropped without the
  flag and the fit reported reliable.
* An unknown top-level section, or an unknown entry of `object`,
  `outputs`, `data.cutout`, `preparation` and its subsections, `psf`,
  `psf.gaussian`, `psf.empirical` or `fit.comparison`, is now rejected with
  the accepted names. Before, a misspelt key such as
  `preparation.detection.nsigma` was ignored and its default used.
  `outputs.overwrite` accepts only `true` or `false`: a quoted `"false"`
  used to turn the overwrite on.
* `fit.comparison.enabled` must be `true` or `false`: a value such as `1` or
  a quoted `"true"` used to pass the checks of an enabled comparison, which
  tested for `true`, and still start the comparison after the fits, so a
  fast fit of two models ended with an error after both fits were saved. It
  is now refused at validation, and the run and the runner test the flag in
  the same way.
* `object.name` must be one directory name: an empty name, `.`, `..`, or a
  name with `/` or `\`, such as an absolute path, is rejected at validation,
  before any directory is made, and so is such a name given to `baymorph
  config --object-name`. The products of a target are written to
  `outputs.root/object.name`, and these names used to put them into the root
  itself, its parent, deeper inside it or anywhere on disk.
* `fit.models` is now validated before any work: an empty list, a model name
  written outside a list, an unknown model or a model named twice is
  rejected, with the available models. An empty list used to report a
  completed fit and completed diagnostics without fitting anything, a single
  name outside a list was read one character at a time, and a repeated model
  stopped on the completion marker of its own first fit.
* A prior under `fit.background.priors` that the background model does not
  read, such as a misspelt `background_level`, `sky`, or a gradient prior
  with the `constant` model, was accepted and had no effect: the fit kept
  the default prior of `background_level`, or fitted no gradient. It is now
  refused with the parameters of the model; a gradient prior equal to the
  default, which every resolved configuration carries, is still accepted.
  An unknown entry of `fit.background`, such as `prior`, is refused too, and
  so is a `fit.background` or `fit.background.priors` that is not a mapping.
* In a joint fit, a background prior declared in an image's own
  configuration, under `fit.background.priors`, was ignored without a word:
  the joint fit reads its background priors from
  `fit.multi_observation.parameters`. Such a prior is now refused, unless it
  equals the default that every resolved configuration carries.
* A joint configuration without an `outputs` section is refused before
  any image is prepared. Before, `baymorph run` prepared the images and ran
  the whole joint sampling, then saved nothing. Fitting in memory only
  needs `require_outputs=False` in `run_multi_observation_fit_from_config`.
* The validated rendering domains of bulge_broken_disk, bulge_disk_bar,
  bulge_disk_ring and bulge_disk_spiral now include the domain of their
  Sersic bulge (re_bulge at least 1 px, n_bulge at most 6) and, for the bar
  and ring families, of their exponential disc (re_disk at least 1 px), so
  configuration validation refuses priors outside it, as it already did for
  boxy_sersic and core_sersic. The default priors and the packaged
  configuration still validate. The table of validated domains in the
  configuration reference lists them too.
* A native sampler option that BayMorph owns, such as Nautilus's `pool`,
  which `execution.processes` sets, or Dynesty's `print_progress`, is now
  refused when the configuration is validated and when the backend is
  built. It used to be refused only when the sampler started, after a fit
  under `outputs.overwrite: true` had removed the completion marker and the
  figures of the earlier fit.
* A configuration that a fit cannot record in its completion marker is now
  refused before sampling. An unquoted date, a set, `.inf`, `.nan` or a
  non-string key is rejected with its key path before any work. A Python
  object passed as a native sampler option is refused before the sampling of
  one image, and before any work of a joint fit, which also refuses a NaN.
  Before, the fit sampled to the end and then failed to write its completion
  marker, and a joint fit had saved its products first.
* `data.target_position` written as a list `[x, y]`, or as `center` in
  another case such as `Center`, is now resolved to `{x, y}` and `center`,
  the forms that the preparation and the fit read. The image opener accepted
  both forms, so the image was opened and the preparation then stopped with
  a bare `TypeError` that did not name the entry. A list gives the same
  prepared products, with the same identity, as the equivalent `{x, y}`
  mapping.
* When the configuration lives in a `configs/` folder, a relative
  `data.mask_path` is now read from the project directory, like
  `data.image_path` and `outputs.root`. It used to be read from the working
  directory, so a run from `notebooks/` found the image but not the curated
  mask that defines the likelihood support, or took another file of the same
  name.
* A leading `~` of `outputs.root` and of `data.mask_path` is now the home
  directory wherever the configuration comes from. Only a configuration kept
  in a `configs/` folder used to expand it: from any other file, or from a
  dictionary, the run made a folder named `~` in the working directory while
  the FITS files went to the real home, and a curated mask under `~` was not
  found. `baymorph config --outputs-root` expands it too, as `--advise`
  already did.
* `baymorph config` no longer replaces an existing YAML file: the file is
  meant to be edited by hand, for example to declare the effective gain, and
  repeating the command used to overwrite those edits silently. It now stops
  with status 1, leaves the file as it is and asks to remove it or to choose
  another path with `--output`. `--overwrite`, which only writes
  `outputs.overwrite: true`, does not change this.
* `make_config_from_fits` and `baymorph config --target-x --target-y`
  refuse a target position outside the image, with the size of the
  image; such a position was written, and the preparation then took
  the detected source nearest to it.
* `make_multi_observation_config` refuses, before writing any file, an
  observation whose YAML file would be the joint YAML (an observation
  named `joint`, or a `joint_output_path` equal to the file of an
  observation); the joint file used to replace that configuration.
* `make_config_from_fits` and `make_multi_observation_config` accept
  prior bounds computed with NumPy and write them as plain numbers;
  they used to fail while writing and leave an empty file in place of
  an existing configuration.
* The configuration maker now writes each YAML file in one step, after
  serializing all of them, so a failed call leaves earlier files as
  they were and writes no partial set of joint configurations.
* The simulation workflow now checks `simulation.psf` and
  `outputs.overwrite` before it generates or writes anything. A PSF type
  other than `gaussian` used to be simulated as a Gaussian, and the error
  came only after the image and a truth naming the other PSF were on disk;
  it is now refused first, and so are a `fwhm` that is not a positive number
  and an even kernel `size`. With `outputs.overwrite: false` the simulation
  stops before writing when its image, PSF, truth or the
  `config_resolved.yaml` of the run exists already: a second realization
  under the same object name used to replace the truth and the resolved
  configuration of the first. The truth is now written last, and the earlier
  truth is removed first under `outputs.overwrite: true`, so a run stopped
  on the way leaves no truth beside an image it does not describe. A leading
  `~` of `data.image_path` no longer makes a folder named `~` in the working
  directory.
* `BayMorphRunner.diagnostics()` of a joint analysis, and so `baymorph run`
  with diagnostics, now finds the configuration of each image beside the
  joint file from any working directory; before, it looked in the working
  directory and stopped when the file was not there.
* A run of several models interrupted after its first model could not
  continue: running it again stopped with `FileExistsError` at the finished
  model, so the models after it were never fitted, although the tutorial
  and the runner guide say that an interrupted analysis continues. `fit()`
  now reloads the finished fit of a model whose `COMPLETE.json` records the
  same configuration and the same BayMorph source and library versions,
  says so, and goes on with the models not yet fitted; a rerun of a
  finished analysis reloads its results. A finished fit made with another
  configuration or code, or recorded by an earlier BayMorph, is still
  refused.
* A fit refused by its priors, its inputs or its sampler checkpoint now
  leaves the earlier products of the model unchanged: `COMPLETE.json` and
  `config_resolved.yaml` are replaced only after every check has passed, and
  the refusal says how to fit anew. A joint fit refused by its sampler
  checkpoint or its sampler settings likewise leaves the products of the
  earlier joint fit unchanged: its `COMPLETE.json` is removed only once
  every check has passed, just before the sampling, and the refusal says how
  to fit anew, under a new `outputs.analysis_name`. The runner guide now
  says the same: a joint fit refused by its checkpoint is fitted anew under
  a new `outputs.analysis_name`, not a new `object.name`.
* When `outputs.overwrite: true` rebuilds a preparation that differs from
  the earlier one, the fit now stops before writing anything with a message
  that names the stale sky-correlation calibration and its nearest-neighbour
  factorizations and says what to do: write the analysis under a new
  `object.name`, or delete both to build them from the new preparation.
  These products are immutable and are not rebuilt; the fit used to stop
  with a bare mismatch message. A rebuilt preparation that is the same keeps
  them as before.
* The checkpoint signature of a joint fit now covers the physical prior of
  each hierarchical or wavelength-coupled parameter, its correlation prior
  and the wavelength of each image. Before, a joint fit interrupted and run
  again with another physical prior, or with a corrected wavelength,
  resumed the old checkpoint and mixed two different models in one
  posterior and one evidence.
* A joint fit in the `detector` frame now stops, before sampling and
  before writing anything, when the centre the preparation measured in a
  cutout lies outside the priors of `x0` or `y0`, which are pixels of the
  cutout. Before, priors written in whole-image pixels confined the model
  far from the galaxy, and the fit converged on its wings or on the sky
  without a warning.
* In the fit of one image, the posterior summary of a periodic position
  angle, one whose prior is uniform over its period, is now taken on the
  branch of its posterior; so is that of the phase of the spiral arms of
  `bulge_disk_spiral`. A
  posterior near +/- pi/2 lies on both ends
  of the range, and its linear quantiles gave a median near 0 with a very
  wide interval. The circle is now cut opposite the shortest arc that holds
  99.9 percent of the weight; the median is given in the range of the prior
  and q16 and q84 on either side of it, with the period and the resultant
  length. A fit records the range of such parameters with its result, which
  InferenceResult.summary and median_parameters read. A posterior that does
  not cross the end of the range keeps its linear quantiles, bit for bit. A
  posterior spread over the period, whose resultant length is below 0.5, is
  also summarized on a branch, flagged as not constrained. A
  result saved by an earlier version records no periodic parameters, so its
  summaries stay linear.
* A fast fit no longer stops with an empty error when the finite
  differences of the curvature at a mode leave the posterior support twice,
  as on a posterior piled against a prior bound or a hard limit: the mode
  keeps a fallback covariance, and the fit is written with the flag
  `hessian_outside_support`, which makes it unreliable.
* A local search of the fast mode that stalls on a flat stretch of the
  posterior and drifts to the edge of the logit coordinates, where the cube
  coordinate rounds to a bound in double precision, is now set aside before
  its curvature is measured, and counted in the diagnostics as
  `starts_parked`; the finite-difference steps of the curvature are capped
  at 3 in the logit coordinates, so none leaves the range that double
  precision represents, and the steps the cap shortens are counted as
  `hessian_steps_capped`. Such a search used to give a mode with a fallback
  covariance, which flagged the fit `hessian_outside_support` although its
  small mass then dropped it, or stopped an earlier version of the fast
  mode. When every search stalls at the edge, the best is kept with a
  fallback covariance and the fit is flagged as before. Ordinary modes are
  unchanged, bit for bit: a fit with both counts at 0 draws exactly as
  before.
* A Dynesty fit stopped by `maxiter`, `maxcall`, `logl_max` or, in
  dynamic mode, `maxbatch` before reaching its convergence target now stops
  with an error and saves no result, as a Nautilus fit already did.
* The pocoMC backend kept only the particles that survive pocoMC's
  default trimming of small importance weights, which cuts the posterior
  at a likelihood contour and drops part of its tails. Every weighted
  particle is now kept, as with Nautilus and Dynesty.
* The prior-boundary check now flags a posterior that presses against a
  bound of its prior however wide it is; before, only posteriors narrower
  than about 8 % of the prior range were flagged. It reads bounds written in
  YAML as `5e3` as numbers instead of skipping the parameter, lists every
  parameter it cannot check with the reason, and leaves out position angles
  whose prior covers their whole period.
* When Nautilus or pocoMC cannot be imported, the error now names the
  package to install, `nautilus-sampler` or `pocomc`, both dependencies
  of BayMorph. It named `baymorph[nautilus]` and `baymorph[pocomc]`,
  extras that do not exist, so pip installed nothing.
* BayMorph depends on scikit-image, which Photutils 3.0, the newest
  Photutils for Python 3.11, needs to deblend sources. Before, on Python
  3.11 without scikit-image, the preparation of an image stopped with an
  error as soon as the detection had to split blended sources.
* `truncated_gaussian_sigma`, the noise scale of a clipped sample (the
  `corrected_std` scale of `estimate_background_constant`), which the
  preparation uses for the sky scale of the noise model, now stops on a
  relative tolerance. Its absolute floor of 1e-12 in data units stopped the
  correction after its first step for images in small units, such as
  erg/s/cm2/A, so their sky scale was about 0.17 percent low (from 1e-11
  data units down; 3e-6 low at 1e-8). It now also raises `ValueError`, as
  documented, when its fixed-point iteration does not converge, and when the
  clipped sample is too wide for any truncated Gaussian (standard deviation
  at or above threshold / sqrt(3)). It used to return the last unconverged
  iterate, 4 to 70 percent too small for clips of 1.5 sigma or less. The
  iteration budget grows from 100 to 1000 steps, so truncations down to
  about 0.45 sigma now converge. A case that converged before returns the
  same value, bit for bit, for a scale of 1 or more, and a value that
  changes by less than 1e-9 relative for a scale between 1e-4 and 1.
* The sky plateau of an image in small physical units, for example
  erg/s/cm²/Å per pixel, is no longer found at radius 0.
* A point source under a Gaussian PSF is now the Gaussian centred at its
  position and evaluated at the pixel centres, the convention with which
  the extended components are convolved. Before, it was placed by a spline
  shift of the kernel, which failed at some sub-pixel positions for a FWHM
  of 1.6-1.7 px and was off by up to a few percent of the peak elsewhere.
* A core-Sérsic model with an inner cusp, rendered under an empirical PSF
  with its centre on or next to a pixel centre, no longer gains a spurious
  flux in that pixel, which reached 0.1 percent of the total within the
  default priors: the outer samples of the cusp are taken at an elliptical
  radius of at least 0.01 cell, so the rendering is continuous in the
  centre and renders as at any neighbouring centre.
* A core-Sérsic profile whose break radius is far larger than its
  effective radius, with small n and alpha, no longer renders as an empty
  image under an analytic PSF: the cells about its centre are split down
  to the scale of its spike, and a cusp too steep to converge there
  raises an error instead of losing the light.
* The semi-analytic integral of a Sersic profile over a pixel, which the
  hybrid renderer uses for the pixels about the centre, now resolves the
  narrow layer of its angular integrand when the centre lies within 1e-3
  pixel of the line of a pixel edge without lying on it. The quadrature
  used to leave that layer unresolved, often without a warning: the pixels
  on either side of the edge were off by up to about 1e-5 of their value,
  in opposite directions, as when a fit with an empirical PSF put the
  centre less than 1e-5 of a fine cell away from one of its edges. The
  angular intervals of those pixels are now split at points graded toward
  their ends, at three to five times the former cost of such a render;
  every other pixel is computed exactly as before.
* The truth of a synthetic observation (make_observation,
  make_observation_from_config, and so truth.json and the corner plot of a
  simulation) now records theta reduced onto [-pi/2, pi/2), the period of
  the profile and the support of the default prior. A theta_deg of 120 used
  to be recorded as 2.094 rad, pi away from a correct recovery at -1.047
  rad; the image is unchanged, and an angle already inside the interval is
  recorded bit for bit as before.
* When a model is fitted again, for example under `outputs.overwrite: true`,
  the corner plot, the residual maps and the radial profile of its earlier
  fit, and for a joint fit the residual maps and radial profiles of each
  image, are now removed, in any figure format, together with its completion
  marker, once every check of the new fit has passed. They used to stay
  beside the new posterior and its completion marker whenever the
  diagnostics were not drawn again, as with `runner.run()`, `baymorph run
  --no-diagnostics`, a disabled figure or a changed `diagnostics.format`. A
  fit refused by its checks, single or joint, keeps them as they were.
* The radial-profile figure no longer hides annuli whose median is zero
  or negative, which made the outskirts of a correct fit look brighter than
  the model.
* `plot_radial_profile_diagnostics` and `RealFitProducts.radial_profile()`
  no longer return an empty two-panel figure without error.
  `plot_radial_profile_diagnostics` raises `ValueError` when the radius, the
  data profile or the model profile is not a non-empty one-dimensional
  array, as for a profile that was never measured (`None`).
  `RealFitProducts.radial_profile()` raises `ValueError`, naming
  `runner.radial_profile()` and `runner.diagnostics()`, when the radii and
  the data and model profiles were never measured, as for products loaded
  with `load_real_fit_products`.
* corner_plot(write_medians=True) now keeps the title it is given. It used
  to print the median and interval of the last parameter in its place, and
  as a figure title when none was given.
* A truth value outside the posterior samples no longer widens the
  two-dimensional panels of corner_plot: every panel keeps the limits set
  by the samples, as the diagonal panels already did and as documented, so
  each marginal lines up with the contours below it.
* The corner plot of a simulated fit marks the true position angle on the
  period of its declared prior, where the posterior of a correct recovery
  lies, for every parameter the model declares periodic. A truth recorded
  before the simulator reduced the angle, or a prior declared on another
  period such as [0, pi), used to put the marker half a turn away.
* The observation advisor proposed the gain of the detector as the
  effective gain of images that combine several exposures: a stack whose
  `NCOMBINE` is above 1, an HST image drizzled to counts, and any image in
  ADU per second. It now reads `NCOMBINE` in every header and the drizzle
  kernel `D001KERN` of HST images, and for such images, as already for
  images in electrons per second, proposes the gain of the detector only
  with a declared resampling variance factor. When no keyword records a
  combination, its note says so, instead of stating that the header
  records none.
* The observation advisor no longer multiplies by the exposure time the
  equivalent gain that SWarp writes for a coadd in ADU per second. SWarp
  computes that gain after scaling and stacking the inputs, so it is
  already in electrons per unit of the coadd; with a summed EXPTIME of
  3600 s and GAIN 7200, the proposed gain was 3600 times too large and
  the source variance as many times too small.
* The header reader of the observation advisor, `baymorph config` and the
  metadata of every observation takes `SATURATE` or `SATLEVEL` as a level in
  the units of the image only when the image is in counts: ADU, DN, counts
  or electrons. For an image in counts per second, in a calibrated unit or
  of unknown unit, the level is now ambiguous, so the advisor no longer sets
  the ceiling on the peak of the PSF stars to half of it and warns that the
  default ceiling is unchecked. The saturation level of the single
  exposures, kept in the header of a coadd normalized to one second, used to
  give a ceiling hundreds of times above the real saturation, recorded as
  coming from the header.
* The header reader of the observation advisor, `open_observation` and
  `ObservationMetadata` no longer builds a celestial WCS that the header
  declares without its scale, with neither a complete, non-singular CD
  matrix, nor both CDELT1 and CDELT2, nor a PC matrix that carries the
  scale. Such a header used to give a derived scale of 3600 arcsec per
  pixel, the one degree of the WCS standard, which the advisor printed,
  wrote to `data.pixel_scale` and used to convert a working region in
  arcsec. The pixel scale is now ambiguous, with a note asking for
  `data.pixel_scale`. A target in RA and Dec, or a working region in arcsec,
  on such an image is refused with a message that says so, names the CD and
  PC matrices and names `data.pixel_scale`, instead of one saying that the
  header has no celestial WCS. The scale is taken from a CD matrix only when
  both of its diagonal terms are present and the matrix is not singular: a
  header with one CD card used to give a derived scale of 1800 arcsec per
  pixel, since Astropy takes a missing diagonal term as one degree. A PC
  matrix that carries the scale without CDELT, as the WCS standard allows,
  now gives it when both of its diagonal terms are given and neither axis
  keeps one degree per pixel, instead of being refused.
* The header reader of the observation advisor, open_observation and
  ObservationMetadata now reads a keyword that the header writes more than
  once with different values as conflicting, and its note lists the values.
  It used to take the first card as usable without a note, so with two GAIN
  cards of 2 and 40 the advisor proposed an effective gain of 2. Repeated
  cards with the same value, and repeated HISTORY or COMMENT cards, are read
  as before.
* ObservationAdvisor, and so baymorph config --advise, now refuses a
  target given in pixels outside the image when it is created, with the
  rule and the message of the configuration maker. It used to accept it,
  inspect the image about it and announce the preparation before the
  configuration maker stopped it.
* ObservationAdvisor.propose_config now checks the priors of x0 and y0 in
  pixels of the cutout, the frame in which the fit reads them, as the fit
  does before it writes anything. A window declared without relative_to
  through model_priors used to be checked in pixels of the whole image, so
  for a cutout that does not start at pixel (0, 0) the advisor wrote a
  window that the fit then refused, and refused the window that the fit
  would accept. The fixed inputs of a proposal now record the origin of
  the cutout.
* After a request to a calibration service fails, the outcome now says
  what asks again: a new ObservationAdvisor, or the command run again,
  since an advisor asks once for an image and its calibration. It used to
  say "propose again online", which the same advisor never does: proposing
  again returned the stored failure without sending a request. When the
  service is asked is unchanged.
* The model screening no longer measures its background, noise and
  features on pixels without data: areas of exact zeros of a
  floating-point image, such as the empty corners of a drizzled or
  rotated image, are excluded as in the preparation.
* `PosteriorSamples` accepted a sample that is NaN or infinite, which then
  reached the posterior summaries and the equal-weight samples. It is now
  refused, with the names of the parameters that hold one.
* mahalanobis_distance_squared (and InferenceResult.mahalanobis_distance)
  now tests singularity on the posterior correlation matrix and solves in
  standardized coordinates, so the result and the test no longer depend on
  parameter units; a posterior whose standard deviations differ by more than
  about 1e8 (for example a flux in image units beside an axis ratio) was
  refused as singular. A parameter whose posterior spread is not resolved by
  floating-point precision is still refused as fixed. weighted_quantile, and
  so posterior_summary, now refuses non-finite values, non-finite weights
  and a total weight that overflows; a NaN sample used to come back as
  finite, wrong quantiles. Valid quantiles are unchanged bit for bit.
* `InferenceResult.save` writes the archive to a temporary file and renames
  it, so an interrupted save leaves the earlier file or none, never a
  truncated archive. It now returns the path of the archive it wrote. For a
  path whose name does not end in .npz, NumPy appends the suffix, and save
  used to return the path as given, which pointed to no file; it now writes
  and returns the name with .npz appended. Paths ending in .npz, as the
  pipeline uses, are unchanged.
* `TimedInferenceProblem` now reports the cyclic coordinates of the
  problem it wraps. It reported none, so a fast fit timed through it
  searched a position angle at the cut of its period as two modes, unlike
  the same fit run by the pipeline.
* A Cash likelihood on non-integer data was recorded as completely
  normalized, although its continuous extension is not a normalized
  density; it is now recorded as incomplete.
* A PSF kernel with an even side, which has no central pixel, is now refused
  by `convolve_with_psf` (and so `PSFEffect.apply`), by
  `normalized_psf_kernel` (and so `PSFEffect` and `ConvolvedModel` at
  construction) and by the placement of a point source. The convolution
  centred such a kernel on pixel (K - 1) // 2 while the extended domain and
  the point-source placement used K // 2, so an even kernel passed through a
  custom PSF object or an `EmpiricalPSF` without sub-pixel kernels shifted
  the extended components by one pixel in x and y, silently, and a point
  source drawn with it was centred on another pixel than the extended
  components convolved with the same PSF. Kernels from a configuration were
  already odd.
* estimate_background_constant and estimate_noise now accept only a boolean
  mask of the image shape and raise TypeError otherwise. An integer 0/1
  mask, as read from a FITS file, was read as row indices and silently
  selected two rows instead of the unmasked pixels; the detrended branch
  used to convert any mask to boolean and now applies the same check.
* make_constant_noise_map now raises ValueError for a NaN or infinite sigma,
  as its docstring requires a finite, strictly positive scale; it used to
  return a map of NaN or inf.
* connected_source_mask and star_halo_mask now raise ValueError when the
  seed is not finite or its nearest pixel lies outside the image. A seed
  left of or below the image used to read the segmentation label through a
  wrapped index and mask (or, with operation unmask, re-admit) a source on
  the opposite side of the window; a seed beyond the other edges failed with
  a bare IndexError.
* integrate_adaptively, and so the Sersic 'adaptive' validation renderer,
  now flags a value that is not converged to the requested tolerance: when
  cells reach max_depth above their local tolerance and the summed error
  indicator exceeds atol + rtol * |value|, the result has converged = False
  and a RuntimeWarning is issued. The value itself is unchanged; it used to
  be returned without any sign, for example 2e-4 off for a central n = 6
  pixel at the default rtol of 1e-6. The result also reports
  unconverged_cells, the number of cells stopped by the depth limit.
* The target selector now tells a user without Plotly, ipywidgets or
  anywidget to install baymorph[interactive]; it named baymorph[notebooks],
  an extra that does not exist, so following the advice installed nothing.
* The recovery diagnostics of baymorph.validation compare the truth of a
  periodic parameter on the branch of its estimate, at the representative
  nearest to it: the bias lies within half a period, and the interval is an
  arc of the circle, which holds the truth when one of its representatives
  lies in it. The adapter of an InferenceResult passes
  the periods the fit recorded. A true angle near one end of the range,
  recovered at the other, used to count as a bias of about pi and as not
  covered.
* `weighted_credible_interval` and `calibration_from_inference_result` now
  use the weighted quantile of the posterior summaries, so for one posterior
  they report the same median and credible intervals as
  `PosteriorSamples.summary()`. Before, they interpolated the plain
  cumulative weights, which placed the median and the interval bounds
  slightly lower, by about half the spacing between neighbouring samples
  with equal weights. The rule is documented in `weighted_quantile` and in
  the Results guide.
* The multi-observation validation workspace, which writes the images of
  the real preparation, now honours a `crval` in the metadata of an
  observation, the sky position of its reference pixel, as the
  preparation-free builder does; it used to take the ra and dec of the
  truth whatever the metadata said.
* The multi-observation validation workspace and the preparation-free
  builder refuse a truth that lies outside the priors of the recovery
  contract, naming the parameter, its value and the bounds, before any
  file is written; such a case used to be built and fitted.
* The multi-observation validation workspace gives each observation
  without a seed of its own a distinct seed, the truth's `random_seed`
  plus its position, so the observations no longer share one noise
  realization; a case with a missing or repeated seed is refused.
* `with_validation_seed` now seeds the fast backend through its own
  `seed` entry, refuses a seed already in its configuration, and adds
  no `init` section, which the fast backend refuses.
* In the preparation-free SBC of two observations, a drawn centre now
  moves the source on the detector. The world coordinates of every image
  used to follow the drawn ra and dec, so the source sat on the same pixel
  in every case and the sub-pixel phase, the offset from the image centre
  and the registration of the two images were never varied. The sky
  position of the reference pixel is now the ra and dec of the reference
  truth, which must lie inside the prior of the centre.
* The repeated-noise campaign through the image preparation,
  MultiObservationNoiseCampaign, now builds for each observation the
  calibration of the sky correlation and its nearest-neighbour
  factorization, as baymorph run does, after the preparation and before
  the fit. Every case used to fail before sampling, because the
  likelihood of a configuration fit needs both.
* A multi-observation validation campaign resumed in the same root took
  any saved result as a completed case, whatever campaign, truth, noise,
  sampler or code had made it, and an empty or truncated result stopped
  the whole run. Each case result now records the identity of its case:
  its truth with the observation setup and noise seeds, the sampler
  settings, and the BayMorph source and library versions. Only the same
  case of the same campaign reuses it; any other result is refused, with a
  new root as the remedy, and one that cannot be read counts as a failed
  case. The driver of the simulation-based calibration checks the same. The
  identity is computed before the fit, so a case whose settings cannot be
  recorded stops before sampling.
* A validation campaign now writes the failure record of a case whose
  workspace or saved result could not be written, as it already did for a
  failed preparation or fit; it used to report the failure without a
  record.
* A validation campaign whose cases all failed now raises an error caused
  by the first failure, instead of returning an empty list. A run with at
  least one completed case returns the completed cases as before.
* The SBC driver script, scripts/run_multi_observation_sbc_case.py, now
  passes its --pool value as fit.sampler.execution.processes. It used to
  put it under the pocoMC init options, which BayMorph refuses, so the
  default command stopped before sampling, and --pool 1 still ran ten
  processes.

### Upgrading from 0.6.0

* Correct or remove any unknown top-level section, and any unknown entry
  of the sections that the configuration reference lists, such as a
  misspelt key: it is refused. A fit made by 0.6.0 with such an entry
  ignored it and used the default, so correcting a misspelt key can
  change the result.
* Write `outputs.overwrite` and `fit.comparison.enabled` as `true` or
  `false`: any other value, such as `1` or a quoted `"false"`, is refused.
  Under 0.6.0 a quoted `"false"` turned the overwrite on.
* Make `object.name` one directory name: an empty name, `.`, `..`, or a name
  with `/` or `\`, such as an absolute path, is refused, also by `baymorph
  config --object-name`.
* Write `fit.models` as a list of distinct registered models: an empty list,
  a name outside a list, an unknown model or a model named twice is refused.
* Correct or remove a prior under `fit.background.priors` that the
  background model does not read, such as `sky`, a misspelt
  `background_level`, or a gradient prior that differs from the default
  with the `constant` model: it is
  refused. A fit made by 0.6.0 with such a prior ignored it. To fit a
  gradient, set `fit.background.model: plane`.
* Move a background prior declared in the configuration of an image of a
  joint fit, under `fit.background.priors`, to
  `fit.multi_observation.parameters`, with coupling `independent` and one
  prior per observation: it is refused unless it equals the default. A joint
  fit made by 0.6.0 ignored it.
* Give a joint configuration an `outputs` section, with `outputs.root` and
  `outputs.analysis_name`: without it the configuration is refused before
  any image is prepared. To fit in memory only, call
  `run_multi_observation_fit_from_config` with `require_outputs=False`.
* Keep the priors of `bulge_broken_disk`, `bulge_disk_bar`,
  `bulge_disk_ring` and `bulge_disk_spiral` within the validated rendering
  domain of their Sérsic bulge (`re_bulge` at least 1 px, `n_bulge` at most
  6) and, for the bar and ring families, of their exponential disc
  (`re_disk` at least 1 px): a prior outside it is refused.
* Under an empirical PSF, the default, keep the prior of every Sérsic-type
  axis ratio, `q` or `q_bulge` and `q_disk`, at or above 0.25, in every
  model: a thinner prior, such as a beta prior on 0 to 1, is refused;
  declare `lower: 0.25`. A joint fit applies the bound to a shared,
  hierarchical or wavelength-coupled prior of an axis ratio when any image
  has an empirical PSF, and to the independent prior of each such image.
  Under a Gaussian PSF there is no such bound.
* Keep `c0` of `boxy_sersic` within the bound of the lowest `q` of its prior,
  at or above -0.8 from `q` = 0.7, -0.5 from 0.4, -0.35 from 0.3 and 0
  below, and `q_bar` of `bulge_disk_bar` at or above 0.3, under any PSF: the
  former defaults, `c0` from -1 and `q_bar` from 0.2, are refused.
* Keep the priors of `core_sersic` within its core-scale domain: the core
  scale must stay at least 0.02 px over the prior box of `re`, `n`, `rb` and
  `alpha`, and a prior that reaches below it is refused, with the point
  where it does. The default prior of `n` now starts at 1.5, and the former
  default from 0.5 is refused with the other default priors: raise the
  lower bound of `n`, `alpha` or `re`, or lower the upper bound of `rb`.
* Pass `allow_unconverged=True` to `render` or `render_components` of the
  Sérsic `adaptive` validation renderer to keep an image whose pixels are
  not all converged at `max_depth`: it now raises `ValueError`.
* Install a Matplotlib release other than 3.11.0, or set
  `BAYMORPH_USETEX=0`, to draw figures: under 3.11.0 BayMorph refuses to
  typeset a figure with LaTeX.
* Replace the Cash or Poisson-Gaussian likelihood in a configuration with
  the correlated Gaussian, `type: correlated_gaussian` with
  `factorization.type: nearest_neighbor` and a declared `effective_gain`:
  both are refused for every fit run from a configuration. They remain
  available through the Python API.
* Replace Dynesty's `fit.sampler.init.rstate` with `fit.sampler.seed`: it is
  refused.
* Raise or remove `maxiter`, `maxcall`, `logl_max` or, in dynamic mode,
  `maxbatch` when they stop a Dynesty fit before its convergence target:
  such a fit now stops with an error and saves no result.
* Write a relative `data.mask_path` of a configuration kept in a `configs/`
  folder relative to the project directory, like `data.image_path`: it is
  now read from there, not from the working directory.
* To simulate again under the same `object.name`, set `outputs.overwrite:
  true`, or write the simulation under a new `object.name` and
  `data.image_path`: with `outputs.overwrite: false` the simulation now
  stops before writing when its image, PSF, figure of the PSF, truth or
  `config_resolved.yaml` exists already.
* Remove an existing configuration file, or choose another path with
  `--output`, before running `baymorph config` again: it no longer replaces
  an existing YAML file, also with `--overwrite`, and stops with status 1.
* Write the priors of `x0` and `y0` of a joint fit in the `detector` frame
  in pixels of the cutout: the fit now stops, before sampling, when the
  centre that the preparation measured in a cutout lies outside them. A
  joint fit made by 0.6.0 with priors in whole-image pixels confined the
  model far from the galaxy.
* Fit again, under a new `object.name` (a new `outputs.analysis_name` for a
  joint fit) or with `outputs.overwrite: true`, a model whose finished fit
  was written by 0.6.0: its `COMPLETE.json` records no BayMorph source and
  library versions, so it is not reloaded, and the run stops at it with
  `FileExistsError`, as under 0.6.0.
* Delete a checkpoint written by 0.6.0, with its `.target.json` signature,
  or write the analysis under a new `object.name` (a new
  `outputs.analysis_name` for a joint fit): a checkpoint resumes only under
  the BayMorph source and library versions that wrote it, and
  `outputs.overwrite` does not remove it. The signature of a joint
  checkpoint now also covers the physical prior of each
  hierarchical or wavelength-coupled parameter, its correlation prior and
  the wavelength of each image.
* A result saved by 0.6.0 records no periodic parameters, so
  `InferenceResult.summary` and `median_parameters` keep the linear
  quantiles of its position angles. Fit the model again to summarize a
  position angle on the branch of its posterior.
* Give an odd side to a PSF kernel passed through a custom PSF object or an
  `EmpiricalPSF` without sub-pixel kernels: a kernel with an even side is
  refused.
* Pass a boolean mask of the image shape to `estimate_background_constant`
  and `estimate_noise`: any other mask raises `TypeError`, such as an
  integer 0/1 mask read from a FITS file, which 0.6.0 read as row indices.
* Pass `base_dir`, the folder against which the configuration of each image
  is found, to `run_corner_diagnostics`, `run_residual_map_diagnostics` and
  `run_radial_profile_diagnostics` with a joint configuration given as a
  mapping, or pass the path of the joint file: such a mapping is refused
  without it.
* Resume a multi-observation validation campaign of 0.6.0 in a new root, or
  move its results away: a saved result that records no case identity is
  refused.

---

## [0.6.0] - 2026-11-03

This release extends what BayMorph reads from an image and how it selects
the stars of an empirical PSF. BayMorph now takes from the configuration
the calibration that a header lacks or gives wrongly, and the observation
advisor can ask the ACS Zeropoint Calculator of STScI for the zeropoint of
a drizzled ACS image whose header gives no usable one. New header
conventions cover HST images drizzled to counts per second, grizli mosaics
and two High Level Science Products of MAST. A large mosaic is read by
default only within a working region about the target, pixels without data
are accepted outside the cutout, and the target can be given in RA and
Dec. The stars of an empirical PSF are screened by default to reject
galaxies, cosmic rays and hot pixels. The target position must now be the
centre of the galaxy: the observation advisor and the fit of a single
observation stop when the centre of the detected target lies outside the
priors of `x0` and `y0`. Two executed example notebooks show fits of
simulated Roman images. Some configurations and products of 0.5.1 must be
updated: see "Upgrading from 0.5.1" below.

### Added

* `data.calibration` declares the calibration quantities that the header
  does not give, or gives wrongly: the image unit, the zeropoint and its
  photometric system, the exposure time, the gain of the detector and the
  saturation level. A declared value takes the place of the header reading
  with the status `declared`, the header reading stays recorded beside it,
  and a declared unit reaches the quantities that depend on it, such as the
  zeropoint of an HST image. Declarations change no prepared product. A
  joint configuration does not accept them yet.
* `baymorph config` declares them with the options `--image-unit`,
  `--zeropoint`, `--photometric-system`, `--exposure-time`, `--gain` and
  `--saturation`, with or without `--advise`, and `make_config_from_fits`
  with its argument `calibration`.
* `ObservationAdvisor(..., calibration=...)` and
  `ObservationAdvisor.from_project(..., calibration=...)` take the same
  declarations. The header report, the inspection and the proposal read the
  header with them, and the proposed configuration and its report carry them,
  each with its source.
* Without a usable zeropoint, the advisor proposes every flux prior instead
  of stopping: log-uniform in image units, from the flux of a point source at
  signal-to-noise 1 on the prepared sky, the sky scale times the square root
  of the noise-equivalent area of the PSF, to 22 magnitudes above it. The
  noise-equivalent area of the PSF is a new fixed input
  (`FixedInputs.psf_noise_equivalent_area`).
* Two header conventions. HST images drizzled to counts per second
  (`D001OUUN = 'cps'`) from exposures in electrons are read in electrons
  per second even when their `BUNIT` says `ELECTRONS`, and their AB
  zeropoint is derived from `PHOTFLAM` and `PHOTPLAM` whatever their
  `FILENAME`. The mosaics of grizli, such as those of the DAWN JWST Archive,
  take their AB zeropoint from `PHOTFNU`, 28.9 for pixels of 10 nJy. The
  filter of an ACS image is read from `FILTER1` and `FILTER2`, leaving out a
  `CLEAR` element.
* Two more header conventions, for High Level Science Products of MAST that
  document their zeropoints by filter: the Hubble eXtreme Deep Field
  (`XDFVER`; for example 24.87 AB in F850LP) and the HST/ACS Coma Cluster
  Treasury Survey (25.937 AB in F814W, 26.068 in F475W). The XDF headers
  carry no `PHOTFLAM`; the Coma headers record `PHOTCORR = OMIT`, some with a
  `PHOTFLAM` of 0, and where `PHOTFLAM` is valid it agrees with the survey
  zeropoint within 0.001 mag, and the survey value is kept. A convention may
  now tabulate a quantity by a text quantity read before, such as a zeropoint
  by filter (`by` and `table`), and a reading that overrides another records
  the overridden value in its note.
* The observation advisor asks an online calibration service for a
  calibration quantity that the header lacks and that is not declared, and
  writes the answer to `data.calibration`, so the fit still reads it from the
  YAML alone, offline. The first service is the ACS Zeropoint Calculator of
  STScI: for an ACS image of the WFC or HRC detector drizzled to electrons
  per second whose header gives no usable zeropoint, and not two readings of
  it that disagree, the advisor asks once, over HTTPS and following no
  redirection, for the AB zeropoint of its detector and filter on the date of
  the middle of the observation, between `EXPSTART` and `EXPEND`, accepts the
  answer only when its AB and ST zeropoints agree with its `PHOTFLAM` and
  pivot wavelength, and declares it with `photometric_system: AB`. For an
  observation over several dates it also asks for its first and last dates,
  and declares nothing when their zeropoints differ from that of the middle
  date by more than 0.002 mag, as across the step of July 2006 of WFC. It does
  not ask for an image without observation dates, such as a mosaic of
  several epochs, nor for dates that span more than a year or do not cover
  the exposure time. A zeropoint read from the header or declared is never
  replaced. The header report, the summary and the report of the proposal
  state what was asked, the answer and when it was asked, or why the
  service was not asked; without a usable answer the flux priors follow the
  rule without a zeropoint, so the evidences of proposals made with and
  without it are not comparable. `ObservationAdvisor(..., online=False)` and
  `baymorph config --advise --offline` ask no service.
* The header reading has three new quantities, `detector`,
  `observation_start` and `observation_end`, which HST images give in
  `DETECTOR`, `EXPSTART` and `EXPEND`, the last two as Modified Julian Dates.
* `data.region` reads a large image within a working region about the
  target. By default an image with a side larger than 4096 pixels is read
  within a square of 4096 pixels about `data.target_position`, about 134 MB
  in double precision whatever the size of the mosaic; `whole` reads the
  whole image, and `{size: S}` a square of S arcsec. Only the pixels of the
  region are read: the bytes that hold them in an uncompressed file and the
  tiles that cross it in a tile-compressed one. A file compressed as a
  whole, gzip or bzip2, has no random access: BayMorph decompresses it from
  its start every time it reads it, for its header as for its pixels, so a
  large mosaic opens more slowly than the same file uncompressed.
  Every position stays in pixels of the whole image: the target, the cutout
  bounds, the PSF stars, and the axes of the first panel of the fit report.
  A cutout, or a target of an automatic cutout, that leaves the region stops
  with the side to declare. A fixed cutout inside the region gives the same
  prepared products as the whole image. The region enters the identity of
  the prepared products and of the PSF only when it is not the whole image,
  so products of images read whole keep their identity.
* `baymorph config` declares the region with `--region-size` or
  `--whole-image` and says how much of the image will be read;
  `make_config_from_fits(..., region=...)`,
  `ObservationAdvisor(..., region=...)` and
  `ObservationAdvisor.from_project(..., region=...)` take the same values.
* `baymorph.core.no_data_mask` returns the pixels without data of an image,
  and `detect_sources_segmentation(..., mask=...)` leaves pixels out of a
  detection.
* The target can be given on the sky, as the position of a catalogue:
  `ObservationAdvisor(..., target_position={"ra": ..., "dec": ...})`,
  `make_config_from_fits` with the same mapping, and `baymorph config
  --target-ra RA --target-dec DEC`. Right ascension and declination are in
  the ICRS, in degrees or as texts with their units, such as
  `"00h14m05.69s"`; a text without a unit is refused. BayMorph converts the
  position to pixels of the whole image through the celestial WCS of the
  header, stops when it falls outside the image, and writes the pixels in
  the configuration, which takes the target in pixels only. The summary of
  the advisor, and its report, record the position on the sky.
* The stars of an empirical PSF are screened before they are kept. Every
  candidate that passes the shape and isolation cuts is measured on its own
  cutout: its size, the second moment of its light within an elliptical
  Gaussian window matched to it, which does not grow with its brightness,
  and the fourth moment of its profile. The stars are the smallest dense,
  narrow group of sizes that stands out from the sizes next to it. Sources
  sharper than any point source, such as cosmic rays and hot pixels, larger
  sources, such as galaxies, and sources unlike the group are rejected, and
  the next candidates take their places. When the candidates hold no such
  group, or two, the selection stops and saves no candidate; the error
  holds the measurement and verdict of every candidate and names the
  remedies that can help, and `baymorph` prints an account of them. The
  rule is
  `psf.empirical.candidate_selection.point_source_screen: size_sequence_v1`;
  its limits, such as stops in fields rich in barely resolved galaxies, are
  in the PSF guide.
* `psf/psf_candidate_screen.json` records the rule, the group found and the
  verdict of every candidate.
* `make_config_from_fits(psf_point_source_screen=...)` and
  `baymorph config --psf-point-source-screen` declare the rule; `none`
  selects the stars by shape only, as before.
* The observation advisor reports what the screen found, the stars kept
  against those sought and the size and scatter of their sequence, and
  passes on its stops with their remedies; `FixedInputs.psf_star_screen`
  holds the same.
* `examples/roman_cases.ipynb`, an executed example: it simulates a galaxy as
  Roman WFI would see it in F158, with an undersampled PSF rendered at
  sub-pixel phases, fits it by nested sampling and compares the posterior with
  the truth.
* `examples/roman_isim_fits.ipynb`, an executed example: it shows the
  diagnostics of a single-Sérsic and a bulge plus disc fit of one galaxy in an
  STScI Roman I-Sim exposure (F184), with the CRDS reference PSF, and what the
  pre-registered comparison with the input catalogue found. It reads the
  products of a local run and does not fit.
* Two pages of documentation: Opening an Image, the first page of the user
  guide, on what BayMorph reads from a header, how to declare what it does
  not establish, and how it reads large mosaics, compressed files and pixels
  without data; and Supported Images, which says for each family of
  products what BayMorph reads from its header and what you declare.

### Changed

* The stars of an empirical PSF are screened by default. Selected by shape
  alone, they also included galaxies, which broaden the kernel, and cosmic
  rays and hot pixels, which narrow it, and the check of the kernel's
  centroid did not detect them. A configuration that declares
  `point_source_screen: none` keeps the selection and the identity of the
  products of earlier releases. Any other configuration no longer reuses the
  stars or PSF saved by earlier releases, and says so: declare
  `point_source_screen: none` to keep reusing them, or use a new output
  namespace to select screened stars.
* An unknown entry under `psf.empirical.candidate_selection` or
  `psf.empirical.construction` is refused; before, it was ignored.
* The target position is the centre of the galaxy. The priors of the centre
  stay about it, so that no prior depends on the image, and BayMorph now
  checks them: the observation advisor, once it has prepared the image, and
  the fit of a single observation, before it writes anything, stop when the
  centre of the detected target, measured from the moments of its light,
  lies outside the priors of `x0` and `y0`, with the distance and the
  remedy. Before, a position anywhere on the galaxy was accepted, and the
  posterior of the centre could press on an edge of its prior. The summary
  of the observation advisor gives the measured centre and its distance
  from the target position, and says when the position lies on no detected
  source.
* The observation advisor proposes the effective gain of an image in
  electrons, 1, as it proposes the gain keyword of an image in ADU, and of an
  image in electrons per second, its exposure time divided by the declared
  resampling variance factor, which you declare as 1 for a single exposure
  that was not resampled. Before, it proposed no gain for these images when
  their sky had been subtracted, such as a drizzled HST image.
* When several header conventions read the same quantity, the value of the
  one that decides is compared with the others, and two values that disagree
  make the quantity `conflicting`, with both sources in its note, unless the
  deciding convention declares that it `overrides` the other. Before, the
  first convention decided without looking at the others. A user convention
  that reads a quantity differently from the FITS standard, such as a gain
  from another keyword than `GAIN`, now needs `overrides: [generic]`. Two
  zeropoints agree when they differ by at most 0.001 mag, and the note of
  the reading names the other one.
* Every flux prior that the advisor proposes states its rule and its numbers
  in the summary and in the report: the zeropoint and the bounds in image
  units, or, without a zeropoint, the sky scale, the noise-equivalent area of
  the PSF and the bounds. A prior from a declared zeropoint, and a PSF
  ceiling from a declared saturation level, have the source `declaration`;
  a prior from a zeropoint that a calibration service gave names the
  service in its detail.
* The report of a proposal has `schema_version` 6. It records the declared
  calibration with the source of each value, the user or a calibration
  service, whether the advisor was online, and, under `bridges`, every
  calibration service that serves the image with what it was asked and
  answered. It also records the rule that screens the PSF stars and the
  floor on their peaks, each with its source. Its fixed inputs record the
  centre of the prepared target, the target position, whether the position
  lies on the target, and what the screen of the PSF stars found. A report
  written by an earlier version differs, so replacing it needs
  `overwrite=True` once in Python, or removing it before
  `baymorph config --advise --accept`.
* Writing a proposal again keeps an existing report that differs only in
  when a calibration service was asked, in the verbatim text of the error a
  failed request met, or in whether the advisor was online; another answer,
  or a failure for another reason, is another proposal. A refusal to replace
  a configuration or a report names the keys that differ.
* `baymorph config --advise --accept` writes neither the configuration nor
  its report when a request to a calibration service that the proposal
  needed failed, with no answer or an answer that fails its checks; run it
  again, or add `--offline` to write the proposal without it. A refusal, when
  the image allows no request or the answers hold no single value, is
  written with the priors that do without it.
* A proposal stops with an error when the image, its HDU or the declared
  calibration changes while it is built, instead of mixing two answers of a
  calibration service.
* The metadata of an observation (`ObservationMetadata`) hold only values
  that the header reading establishes or that are declared. A value whose
  unit or meaning the header leaves open, such as a saturation level in ADU
  in an image in ADU/s, is `None` there and stays in the header reading with
  its raw value; it is no longer used as if it were in the units of the
  image.
* A command that fails while it runs prints its error on one line,
  `baymorph: error: …`, and exits with status 1, also when a file is not
  FITS. Options that are invalid or do not go together still exit with
  status 2, now after the usage of their own command rather than of
  `baymorph`.
* A FITS file of 16 MiB or more is read and hashed once per session and
  shared by every stage, instead of five times and eight times for one
  saved preparation. The shared image is read-only.
* `ObservationAdvisor.header_report()` reads only the header of the image,
  never its pixels, so the report of an uncompressed mosaic of several
  gigabytes costs about the same as the report of a small stamp. A mosaic
  compressed as a whole, with gzip or bzip2, is decompressed to read its
  header, which takes seconds for a large file.
* A configuration that still holds the retired `data.external_mask_path`
  is refused as soon as it is read, by every command, rather than only
  when the image is prepared. Declare the curated mask under
  `data.mask_path`.
* Unknown entries in the `data` section are refused, as those of `fit`
  already were, so a misspelt key no longer passes unnoticed.
* On an image read within a working region, what covered the whole image
  covers the region: the first detection of an automatic cutout, the search
  of the PSF stars, the inspection of the observation advisor and of the
  model screening, and the check that decides whether the sky can give the
  effective gain. The interactive selection of the target still shows the
  whole image.
* The steps of a joint fit that use only the celestial WCS of an image, and
  `ObservationAdvisor.set_target_position`, read its header, not its pixels.
* Pixels without data are accepted outside the cutout: the NaN or infinite
  pixels and, in an image stored in floating point, the areas of at least
  100 connected exact zeros that mosaics and drizzled images leave where no
  exposure falls. They take no part in the detection of the sources, in the
  statistics of the observation advisor, in the check that decides whether
  the sky can give the effective gain, or in the stars of the empirical PSF:
  a star whose window touches them is not used, and they are left out of
  the sky and of the wings of the other stars. Inside the cutout they stop
  the preparation, which says where they are and how to leave them out,
  unless the curated mask of `data.mask_path` excludes them; the prepared
  image then keeps them, outside the likelihood. Before, one NaN anywhere
  in the image, or in its working region, stopped the preparation, and
  areas of zeros entered the detection threshold and the sky. An image
  without such pixels gives the same products as before. The summary of the
  observation advisor gives the fraction of pixels without data instead of
  the fraction of finite pixels.
* SIP distortion terms that the `CTYPE` of a header does not declare with
  the `-SIP` suffix, as in some drizzled HST images, are left out of the
  celestial WCS, as the SIP convention requires: drizzling has already
  corrected the distortion. Before, they were applied, as Astropy applies
  them, and on a drizzled ACS image of the Coma cluster they moved a
  position given in RA and Dec, and the sky centre that a joint fit shares
  among its observations, by up to 3 arcsec. Astropy no longer prints
  a long message at every opening of such an image: the header report says
  it once, in the note of the pixel scale.
* Figures are typeset with LaTeX by default, which needs `latex` and
  `dvipng` on the `PATH`. Without them, drawing a figure stops and names the
  environment variable `BAYMORPH_USETEX=0`, which, like `usetex=False` in
  `make_plot`, keeps Matplotlib's own Computer Modern fonts.
* The observation advisor proposes the faintest peak of a star of the
  empirical PSF: 30 times the noise sigma of the image, the peak
  signal-to-noise that the construction of the PSF demands of every star.
  Before, the default of 20 in image units applied, which on an HST image in
  electrons per second, with a sky noise near 0.01, rejected nearly every
  star that is not saturated. A floor you declare is kept, through
  `psf_min_peak` or `baymorph config --psf-min-peak`, and a configuration
  whose `min_peak` is not below its `max_peak` is refused.

### Fixed

* The stars selected for an empirical PSF are reused only when the image,
  its HDU and the detection and selection settings are unchanged; they
  record them in `psf/psf_candidates_provenance.json`. Before, a run
  reused the saved stars after any change of these settings. Stars saved
  by an earlier release are reused only while the accepted PSF built from
  them still matches the current inputs.
* An accepted PSF records a declared `data.hdu`, so it is no longer reused
  for another HDU of the same file.
* The user guide, the reference and the model pages now describe what the
  code does where they had fallen behind it, such as the bins of the radial
  profile, the `discard_exploration: true` that BayMorph sets for Nautilus
  unless it is declared, and the restriction of pocoMC to uniform, normal
  and beta priors.
* A prior declared under `q` or `theta` for `bulge_disk`,
  `bulge_broken_disk`, `bulge_disk_bar`, `bulge_disk_ring` or
  `bulge_disk_spiral` is refused, and the error names the priors to declare
  instead, `q_bulge` and `q_disk` or `theta_bulge` and `theta_disk`. Before,
  such a prior was accepted but ignored, because the default priors of the
  components took precedence. The documentation said that such a prior
  applied to both components of `bulge_disk`. For `double_sersic`, a prior
  declared under `q` or `theta` still applies to both components unless a
  component-specific prior is declared.
* A declared prior replaces the default prior of its parameter entirely,
  under `fit.priors.<model>` and under `fit.background.priors`. Before, it
  was merged key by key with the default, so a prior took the keys of the
  default that it did not declare: `q: {type: beta, alpha: 2, beta: 2}`
  became a beta prior on the 0.4–1 bounds of the default prior of `q`
  without a message, a prior of `x0` or `y0` without `relative_to` became
  relative to the target, and a normal or fixed prior of a parameter with a
  default was refused for the `lower` and `upper` it had not declared. A
  prior of `x0` or `y0` given to `baymorph config --uniform-prior` is still
  about the target, and the configuration now says so with its
  `relative_to`.
* A prior under a name that is not a parameter of the model, such as `n`
  for `double_sersic`, `sersic_index` or a misspelt `re_bulge`, is refused,
  also by `make_config_from_fits` and `baymorph config` before they write a
  file, and the error names the parameters of the model. Before, it was accepted and
  ignored, and the parameter kept its default prior.
* The fit of a single observation refuses a fixed prior before it reads or
  writes anything. Before, a fixed prior was accepted and the fit stopped
  after the sampling, with a `KeyError`, because its results are built from
  the sampled parameters only.

### Upgrading from 0.5.1

* A configuration with an empirical PSF that does not declare
  `psf.empirical.candidate_selection.point_source_screen` screens the
  stars, and so refuses those that 0.5.1 saved, with their PSF. Declare
  `point_source_screen: none` to keep reusing them, together with the rest
  of the preparation of 0.5.1 when its inputs are unchanged. A new output
  namespace instead prepares the image again under the rules of this
  release, among them the screen and the treatment of pixels without data.
  Each observation of a joint configuration follows the same rule.
* Give the centre of the galaxy as `data.target_position`: the fit of a
  single observation now stops, before it writes anything, when the centre
  of the detected target lies outside the priors of `x0` and `y0`.
* Install `latex` and `dvipng`, or set `BAYMORPH_USETEX=0`, to draw
  figures: they are typeset with LaTeX by default.
* Remove any unknown entry under `data`,
  `psf.empirical.candidate_selection` or `psf.empirical.construction`,
  such as a misspelt key: it is refused.
* For `bulge_disk`, `bulge_broken_disk`, `bulge_disk_bar`,
  `bulge_disk_ring` and `bulge_disk_spiral`, replace a prior declared
  under `q` or `theta` with priors under `q_bulge` and `q_disk`, or
  `theta_bulge` and `theta_disk`: it is refused. A fit made by 0.5.1 with
  such a prior ignored it.
* Write every key of a declared prior: the keys it omits are no longer
  taken from the default prior. Add `relative_to: target_x` or `target_y`
  to a prior of `x0` or `y0` that is meant about the target, and `lower`
  and `upper` to a beta prior whose support is not 0–1. A fit made by 0.5.1
  with such a prior used the keys of the default.
* Remove or rename a prior under a name that is not a parameter of its
  model: it is refused. A fit made by 0.5.1 with such a prior ignored it.
* Replace a fixed prior in the configuration of a single observation with
  a sampled prior: it is refused.
* Declare `data.region: whole` to keep reusing the preparation that 0.5.1
  made of an image with a side larger than 4096 pixels, which it read
  whole. Such an image is now read by default within a square of 4096
  pixels about the target, and the region enters the identity of its
  products.
* Prepare again, in a new output namespace, an image whose header holds
  SIP terms that its `CTYPE` does not declare with the `-SIP` suffix. Its
  celestial WCS now leaves them out, so the preparation that 0.5.1 made of
  it is refused.
* Add `overrides: [generic]` to a header convention of your own that reads
  a quantity differently from the FITS standard, such as a gain from
  another keyword than `GAIN`. Without it, the quantity becomes
  `conflicting` when the two readings disagree.
* To replace a report of a proposal written by 0.5.1, pass
  `overwrite=True` in Python, or remove the report before
  `baymorph config --advise --accept`.
* Checkpoints written by 0.5.1 do not resume: a checkpoint resumes only
  under the release that wrote it.

---

## [0.5.1] - 2026-10-08

This release lets BayMorph use the noise products of a preparation made by
an earlier release when the code that computes them is unchanged.
Configurations and products of 0.5.0 run unchanged; a checkpoint still
resumes only under the release that wrote it.

### Fixed

* A new BayMorph release no longer rejects, by itself, the sky correlation
  of a preparation and its nearest-neighbour factorization. They are
  accepted when the code that computes them and the versions of NumPy and
  SciPy are unchanged, and the BayMorph version that made them stays
  recorded with them. Products of an earlier schema, or computed by other
  code, are still rejected.

---

## [0.5.0] - 2026-10-07

This release completes the observation advisor. It reads the FITS header,
prepares the image and builds its PSF, and proposes every prior of one or
several models from the header, from physics and from those fixed inputs,
never from the image it is about to fit; nothing is written before you
review and accept the proposal. The advisor works from Python, from
`baymorph config --advise` and in the observed-image tutorials.
Configurations written for 0.4.0 run unchanged.

### Added

* `ObservationAdvisor.propose_config` proposes every prior of the
  configuration from the header, from physics and from the fixed inputs of
  the observation model, never from the image it is about to fit: a flux
  from the magnitudes 8 to 30 through the zeropoint of the header, a length
  of a one-component model from 0.1 to 120 arcsec through the pixel scale,
  the centre within three times the FWHM of the PSF, and the residual
  background within five times the sky scale. The lengths of models with
  several components keep the ranges that tell their components apart.
  The advisor also proposes the source of the effective gain, with a
  cross-check of the gain keyword, and the ceiling on the peak of the PSF
  stars from the saturation level when its unit is known. Declared priors
  and settings are kept as they are.
* `ObservationAdvisor.measure_fixed_inputs` prepares the image and builds
  its PSF before the priors are proposed; the fit reuses these products.
* Writing a proposal also writes a JSON report beside the YAML that records
  where every proposed value comes from.
* `make_config_from_fits(preparation=...)` writes a `preparation` section.
* `baymorph.models.labels.PARAMETER_KINDS`: the kind of every parameter of
  the ten models (flux, length, position, angle or dimensionless).
* `ObservationAdvisor.propose_config(models=[...])` proposes one
  configuration for several models. Each model receives its priors by the
  same rules, `model_priors` maps each model to the priors declared for
  it, and the fit runs one fit per model, each with its own evidence.
* `ObservationAdvisor.header_report()` lists what the header holds: each
  quantity with its value, unit, status and source.
* `ObservationAdvisor.prior_guidance` covers the ten models.
* `baymorph config --advise` prints the header report and the proposal of
  the advisor, and writes the configuration and its report only with
  `--accept`. With `--advise`, `--model` may be repeated, and
  `--background-model` and `--resampling-variance-factor` reach the
  advisor.
* `baymorph config --hdu`, `--psf-max-peak` and `--sky-correlation`.
* Tutorial 02A guides the advisor from the header to the reviewed
  configuration, and prepares the image and the PSF; tutorial 02B reuses
  them and shows the posterior, residuals and evidence of each model.

### Changed

* `ObservationAdvisor.propose_config` no longer requires a flux prior when
  the header gives a zeropoint, and it prepares the image and builds the
  PSF unless `fixed_inputs=` is supplied.
* Generated configurations no longer write the unused key
  `psf.empirical.candidate_selection.auto`.
* `baymorph config --uniform-prior` accepts a parameter written as
  `MODEL.PARAMETER`, which it requires when several models are chosen.

### Fixed

* `ObservationAdvisor.measure_fixed_inputs` sets the ceiling on the peak of
  the PSF stars from the saturation level of the header, as
  `propose_config` does. Fixed inputs measured first are therefore accepted
  by a proposal with the same options.
* The advisor proposes the axis ratios and position angles of the two
  components of `double_sersic` from the defaults the fit uses, instead of
  refusing to propose them.

---

## [0.4.0] - 2026-10-06

This release changes how BayMorph models the noise, the background and the
PSF of a real image, adds fits of several observations of one object and
six morphology models, and rewrites the documentation. Configurations and
products of 0.3.0 must be updated: see "Upgrading from 0.3.0" below.

### Added

* A noise model for real images: a normalized Gaussian likelihood whose
  variance in each pixel is the sky variance plus the Poisson variance of
  the source, `s^2 + max(m, 0) / g`, with the correlation of the sky
  measured on the sky region of the preparation and a nearest-neighbour
  factorization of 24 neighbours. The effective gain `g` is declared in
  `fit.likelihood.effective_gain` as `declared`, `sky_level`,
  `measured_sky` or `absent`; it is never fitted and has no default.
* `preparation.noise.sky_correlation: field_separated`, an estimator of the
  sky correlation for skies that hold a large-scale field. It is declared
  in the configuration, never chosen automatically.
* Effective-PSF rendering: an empirical PSF carries its kernels at
  sub-pixel offsets, and models are convolved with them instead of being
  sampled at pixel centres. The empirical-PSF builder measures the stars at
  each sub-pixel phase.
* Six morphology models for single-observation fits, beside
  `single_sersic`, `double_sersic`, `sersic_point_source` and `bulge_disk`:
  `boxy_sersic`, `core_sersic`, `bulge_broken_disk`, `bulge_disk_bar`,
  `bulge_disk_ring` and `bulge_disk_spiral`. Configuration validation
  rejects priors outside the domain in which their rendering is validated,
  which the page of each model states.
* Fits of several observations of one object: one configuration, the
  preparation of each observation on its own grid with its own PSF, mask
  and noise, joint inference and joint products, with explicit coupling of
  the parameters across observations (shared, per observation, fixed,
  hierarchical or wavelength-dependent).
* A residual background fitted with the galaxy, `fit.background`, constant
  or a plane, with its priors under `fit.background.priors`.
* Nautilus, the default sampler, and pocoMC, beside Dynesty.
* The header of a FITS image is read through conventions: the FITS
  standard, ESO products, SWarp and VST-Tube coadds, SDSS, the Legacy
  Surveys, HST, JWST, DECam, hscPipe, Pan-STARRS and astrocut cutouts.
  `data.hdu` selects an image stored in an extension.
* The summary of a preparation records the fraction of the detected target
  that the fitting mask excludes.
* `InferenceResult.equal_weight_samples` for plots, beside the weighted
  samples that remain the statistical result, and
  `InferenceResult.mahalanobis_distance()`.
* Truth markers in the corner plots of simulated fits, and a diagnostic of
  posteriors that reach the bounds of their priors.
* Tutorial notebooks for a simulated galaxy and for an observed galaxy, in
  two parts: its assessment and configuration, and its fit. `baymorph init`
  copies them.
* A documentation site written for users: a User Guide with one page for
  each stage of an analysis, a Theory section, a page for each model and
  component with its figures and references, and a Reference section for
  the command line, the configuration, the output files and the Python API.

### Changed

* Every fit run from a configuration uses the noise model above and
  requires a declared effective gain. `baymorph config` declares
  `effective_gain: {source: measured_sky}` only when the sky of the image
  allows it, and says so otherwise.
* The preparation masks a detected segment only when it holds a source
  above the light of the target (`preparation.masking.contaminant_rule:
  local_excess`, the default; `all_segments` keeps the previous masks),
  grows the masked segments by 20 px for the sky region and the likelihood
  support (`contaminant_growth_pixels`, 0 for a curated mask used as it
  is), and excludes pixels more than 5 sky scales below zero
  (`negative_threshold_sigma`). On simulated images of a galaxy among
  neighbours, the light of the neighbours beyond their detected segments
  biased the flux, the effective radius and the Sérsic index by up to 5
  percent; the grown masks keep these biases within 0.2 percent on a flat
  sky.
* The noise scale of the preparation is a Gaussian scale corrected for the
  truncation and measured about a plane fitted to the sky region.
* FITS images whose pixel values are not linear in flux, such as
  Pan-STARRS stacks compressed with `asinh`, are refused.
* `DEFAULT_CONFIG` proposes `single_sersic` instead of `double_sersic`.
* Faster fits: the PSF convolution keeps the transform of its kernel, and
  Nautilus installs the problem in each worker once instead of sending it
  with every task.
* BayMorph depends on Nautilus, pocoMC, h5py, multiprocess and
  threadpoolctl, besides Dynesty; the interactive and development tools
  are optional extras.
* The documentation site is built with Zensical.

### Removed

* The independent Gaussian likelihood for fits run from a configuration; it
  remains in the library for simulations and tests.
* The model parameter `sky`: the residual background is `fit.background` in
  a single fit and a parameter of `fit.multi_observation.parameters` in a
  joint fit.
* `data.cutout_size`: a fixed cutout is declared as `data.cutout` with
  `mode: fixed` and `size`.

### Fixed

* Source detection no longer falls back silently to a background that
  ignores the detection mask.
* Fixes in the preparation, the selection of PSF stars, the masks, the
  estimation of the background, the diagnostics and the saved products.

### Upgrading from 0.3.0

* Declare `fit.likelihood.effective_gain` in every configuration.
* Remove the `sky` parameter, and give the background priors under
  `fit.background.priors`, or under `fit.multi_observation.parameters` in
  a joint fit.
* Replace `data.cutout_size` by `data.cutout` with `mode: fixed` and
  `size`.
* Prepare the images and build the PSFs again in new output namespaces:
  the preparation products, PSFs and checkpoints of 0.3.0 are rejected,
  never converted.
* Remove `data.noise_map_path` and `data.psf_path`, even when they are
  null: external noise maps and PSF files are not supported yet.

---

## [0.3.0] - 2026-07-23

### Added

* Stable layered architecture separating core, models, fitting, pipeline,
  plotting, simulation, results, and high-level orchestration.
* High-level `BayMorphRunner` interface for end-to-end workflows.
* `Observation`, `ImageData`, and observation metadata abstractions.
* Configuration-driven workflows for simulation, image preparation, PSF
  handling, Bayesian fitting, and diagnostics.
* Modular single- and double-Sérsic model infrastructure with model-agnostic
  rendering interfaces.
* Bayesian inference based on Dynesty nested sampling.
* Bayesian evidence infrastructure for objective model comparison.
* Automatic plateau-based cutout determination.
* Target-specific sky-region construction with empirical background and noise
  estimation.
* Empirical PSF selection, construction, validation, persistence, and loading
  workflows.
* Comprehensive diagnostic products, posterior summaries, and plotting
  utilities.
* Command-line utilities for project initialization and packaged example
  installation.
* Complete project documentation, including API reference and citation
  metadata.
* Extensive automated test suite covering scientific workflows, packaging,
  command-line interfaces, and resource consistency.

### Changed

* Consolidated notebook implementations into reusable package modules.
* Standardized configuration loading, validation, resolution, and persistence.
* Standardized output directory structure and generated scientific products.
* Unified model, likelihood, and sampler abstractions to simplify future
  backend extensions.

### Fixed

* Improved robustness of source detection, masking, cutout generation,
  background estimation, PSF normalization, and real-image preparation
  workflows.
* Resolved multiple packaging and resource-distribution inconsistencies.
* Improved reliability of diagnostic generation and posterior summary
  products.

---

[Unreleased]: https://github.com/carlocannarozzophd/BayMorph/compare/v0.8.2...HEAD
[0.8.2]: https://github.com/carlocannarozzophd/BayMorph/releases/tag/v0.8.2
[0.8.1]: https://github.com/carlocannarozzophd/BayMorph/releases/tag/v0.8.1
[0.8.0]: https://github.com/carlocannarozzophd/BayMorph/releases/tag/v0.8.0
[0.7.1]: https://github.com/carlocannarozzophd/BayMorph/releases/tag/v0.7.1
[0.7.0]: https://github.com/carlocannarozzophd/BayMorph/releases/tag/v0.7.0
[0.6.0]: https://github.com/carlocannarozzophd/BayMorph/releases/tag/v0.6.0
[0.5.1]: https://github.com/carlocannarozzophd/BayMorph/releases/tag/v0.5.1
[0.5.0]: https://github.com/carlocannarozzophd/BayMorph/releases/tag/v0.5.0
[0.4.0]: https://github.com/carlocannarozzophd/BayMorph/releases/tag/v0.4.0
[0.3.0]: https://github.com/carlocannarozzophd/BayMorph/releases/tag/v0.3.0
