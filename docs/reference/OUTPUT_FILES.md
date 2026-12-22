# Output Files

Every product of an analysis is written under `outputs.root/object.name/`,
the run directory. Each product is written once and then reused by later
runs of the same configuration: the preparation and the PSF, and a finished
fit when it was also made by the same BayMorph source and library versions.
A finished fit is never overwritten unless `outputs.overwrite` is true.

```text
runs/galaxy/
├── config_resolved.yaml        the complete configuration, defaults included
├── runtime_report.yaml         the configuration and what preparation measured
├── image_preparation/          the cutout, masks, sky and noise
├── psf/                        the empirical PSF
├── fits/
│   └── single_sersic/          one directory per fitted model
│       └── fast/               the fit of the fast mode, when one was run
└── model_comparison/           the Bayes factors of the models, when enabled
```

## Beside the configuration

A configuration that the observation advisor proposed, and that you
accepted with `baymorph config --advise --accept` or
`proposal.write(accept=True)`, comes with a report beside it,
`<stem>.advisor.json`. It records where every proposed value comes from, the
declared calibration with the source of each value, and what every
calibration service that serves the image was asked and answered.

## `image_preparation/`

| File | Content |
| --- | --- |
| `prepared_image.fits` | the cutout with the sky subtracted: the data of the fit |
| `noise_map.fits` | the noise scale of the sky in every pixel |
| `fitting_mask.fits` | the mask of the fit, non-zero for excluded pixels |
| `mask.fits` | the contaminants: the detected sources other than the target that the contaminant rule keeps masked, before their growth |
| `segmentation.npy`, `target_segment.npy` | the detected sources and the target |
| `radial_profile.npz`, `sky_region.npz` | the radial profile of the target and the sky region |
| `image_preparation_metadata.json` | the cutout, the target, the subtracted sky level, the plateau, the sky gradient, the contaminant rule with the segments it left unmasked, the growth of the masks, and the working region when the image was read within one |
| `original_image.npy` | the image as read: the whole image, or its working region |
| `correlated_gaussian_noise.npz` | the correlation of the sky, measured before the first fit, and the estimator that measured it |
| `correlated_gaussian_vecchia/m24/` | the nearest-neighbour factorization of that correlation used by the likelihood |
| `image_preparation_artifacts.json` | the size and checksum of every product, checked before the products are reused |
| `IMAGE_PREPARATION_COMPLETE.json` | written last, when every product is valid |

The directory also holds intermediate arrays used by the diagnostics.

## `psf/`

| File | Content |
| --- | --- |
| `psf.fits` | the PSF kernel; for an empirical PSF, its `SUBPIXEL` extension holds the kernel at eleven sub-pixel phases per axis |
| `psf_metadata.json` | how the kernel was built, and its properties |
| `psf_candidates.json` | the stars selected for the PSF |
| `psf_candidates_provenance.json` | the image, its HDU when declared, its working region when there is one, and the detection and selection settings the stars were selected with; a later run reuses the stars only when these are unchanged |
| `psf_candidate_screen.json` | the screen of the candidate stars: the rule, the stellar sequence of sizes it found, and the size, profile and verdict of every candidate; absent when `point_source_screen` is `none` |
| `diagnostics/` | the stamps of the stars and the profile of the kernel, in PDF, drawn when the PSF is built, also with `--no-diagnostics` |

## `fits/<model>/`

| File | Content |
| --- | --- |
| `posterior.npz` | the weighted posterior samples: the result of the fit; load it with `InferenceResult.load`. Beside the samples it holds their log-likelihood, the evidence when the fit computed one, the diagnostics of the fit and its provenance. The diagnostics include the prior-boundary diagnostics, the bounds of the priors under `prior_bounds`, in pixels of the cutout for the centre, the range and period of each periodic position angle (see [Results](../guide/RESULTS.md#parameter-estimates)) and, for a fast fit, the record of its search under `search` (see [Fitting](../guide/FITTING.md#the-search-of-the-fast-mode)). The provenance holds the sampler settings, in the evidence mode the seed used, its source and whether the fit resumed a checkpoint, and, under `inputs`, the digests of the data, the mask, the noise, the likelihood and the PSF of the fit |
| `best_parameters.json` | the parameters of the sample of highest likelihood |
| `fit_summary.json` | the observation, the goodness of fit, the evidence and how it was estimated, the noise model used (`likelihood`) and the prior-boundary diagnostics. `sampler` holds the sampler settings and, in the evidence mode, the seed used (`seed`), whether it was configured or drawn (`seed_source`), whether the fit resumed a checkpoint (`resumed_from_checkpoint`) and the number of processes (`execution.processes`). `inference` holds the inference mode and, for a fast fit, whether its approximation is reliable, its flags, the number of draws of the run it returns (`draws_total`), whether they were drawn again with four times the configured number (`extended`) and the largest ratio of its precision rule (`interval_precision`) |
| `fit_summary.txt` | the same in short, as text: the inference mode and, for a fast fit, whether it is reliable, the likelihood, the goodness of fit, the evidence and the best parameters |
| `best_model_image.npy` | the model image at the best sample |
| `residual.npy` | data minus model |
| `norm_residual.npy` | the residual divided by the marginal standard deviation of each pixel under the noise model, `NaN` on masked pixels |
| `noise.npy` | the noise scale of the sky |
| `config_resolved.yaml` | the configuration of this fit |
| `corner.pdf`, `data_model_residual.pdf`, `radial_profile.pdf` | the diagnostic figures, in the format of `diagnostics.format`; absent when they were not drawn: `baymorph run --no-diagnostics`, `BayMorphRunner.run()` without `diagnostics=True`, or a figure turned off in `diagnostics` |
| `nautilus_checkpoint.hdf5` | the checkpoint, when `auto` was requested, with its signature in a `.target.json` file |
| `COMPLETE.json` | written when the other products of the fit are saved, before the figures. It records the model, the inference mode, the status of the fit (`complete`, or `unreliable` for a fast fit that failed its checks), the evidence, a digest of the configuration of the model, a hash of the BayMorph source, and the versions of Python, BayMorph, NumPy, SciPy, Astropy and Photutils |

A later run reloads a finished fit, instead of fitting the model again, only
when its `COMPLETE.json` records the same digest, source and versions, and its
`posterior.npz` the digests of the same inputs, which change when the
preparation or the PSF is built again with another result; any other finished
fit stops the run with `FileExistsError` unless `outputs.overwrite` is true.
When a model is fitted again, its `COMPLETE.json` and its figures, in every
format, are removed and its `config_resolved.yaml` is replaced once every check
of the new fit has passed, just before the sampling; a fit refused by its
checks leaves the earlier products as they were.

A fit of the fast mode is written to `fits/<model>/fast/`, so it never
replaces the fit of the evidence mode of the same model. It writes the same
files, except the sampler checkpoint: the fast mode keeps none and starts
again from the beginning. It has no evidence. A fast fit that failed its
checks is still written, with the status `unreliable` in its
`COMPLETE.json`; see [Fitting](../guide/FITTING.md#the-inference-mode).

## `model_comparison/`

With `fit.comparison.enabled`, `bayes_factor.json` compares the models of
`fit.models` by their evidences:

| Entry | Content |
| --- | --- |
| `ranking` | the models from the largest evidence to the smallest, each with the logarithm of the Bayes factor of the best model over it, `log_bayes_factor_of_best`, and its error, `log_bayes_factor_error` |
| `log_bayes_factor`, `bayes_factor` | the Bayes factor of every pair of models, as `<model>_over_<model>`, the two in alphabetical order. A Bayes factor above exp(700) or below exp(−700) is `null`, and its logarithm holds it |
| `delta_logz`, `delta_logz_error` | the difference of the two log-evidences of every pair, as `<model>_minus_<model>`, which is the logarithm of the Bayes factor, and its error, the two errors added in quadrature |
| `logz`, `logz_error`, `evidence_method`, `uncertainty_kind` | the log-evidence of each model, its error, the sampler that gave it and what its error is |
| `priors` | for each model, the prior of every sampled parameter as the fit reads it, with its `volume` |
| `inputs` | the digests of the inputs that the fits share: the data, the mask, the noise, the likelihood, the PSF and, for the fits of the products of the new preparation, those products |
| `config_sha256`, `baymorph_source`, `runtime_versions` | the digest of the configuration of each fit, the hash of the BayMorph source and the versions, as in the `COMPLETE.json` of the fits |

The volume of a prior is the inverse of its largest density: the width of a
uniform prior and √(2π) σ for a normal one, in the units of the parameter, and,
for a log-uniform one, whose density is that of the logarithm of the
parameter, the logarithm of the ratio of its bounds; it is `null` for a beta
prior whose density has no maximum. When the posterior lies well inside a
uniform or a log-uniform prior, the evidence is inversely proportional to its
volume, so a volume larger by a factor lowers the log-evidence of the model by
the logarithm of that factor. The volumes have the units of their parameters,
so the sums of their logarithms are not to be compared between two models.

With `outputs.overwrite: false`, a saved comparison is replaced only by one
that holds all its evidences unchanged, the same one or one with further
models; a run that would lose it stops with `FileExistsError` before it
samples. A new evidence fit of a model removes the comparison that holds its
earlier evidence.

## Simulations

A configuration with a `simulation` section also writes the synthetic image
to `data.image_path`, usually under `input/` in the run directory, the true
parameters to `truth/truth.json` and, when `simulation.psf` is set, its
Gaussian kernel to `psf/psf.fits`, with `psf_metadata.json` and the profile
in `diagnostics/`. The corner plot marks the truth when that file exists.

## Joint analyses

A joint analysis writes the preparation and the PSF of every image in the
run directory of that image, and its own products under
`outputs.root/outputs.analysis_name/`:

```text
runs/galaxy_joint/
└── fits/
    └── single_sersic/
        ├── posterior.npz, best_parameters.json, fit_summary.json, COMPLETE.json
        ├── corner.pdf
        └── observations/
            ├── g/    best_model_image.npy, residual.npy, norm_residual.npy,
            │         fit_summary.json, data_model_residual.pdf, radial_profile.pdf
            └── r/    ...
```

The posterior, the evidence and the corner plot belong to the joint fit and
exist once; the images and residuals belong to each observation. As for one
image, the joint `posterior.npz` and `fit_summary.json` hold the
prior-boundary diagnostics of the joint posterior, under
`prior_boundary_diagnostics` (see
[Results](../guide/RESULTS.md#posteriors-against-a-prior-bound)). When the
joint fit is run again, for example under `outputs.overwrite: true`, its
`COMPLETE.json`, its corner plot and the figures of each image, in every
format, are removed once every check of the new fit has passed; a joint fit
refused by its checks leaves them as they were.
