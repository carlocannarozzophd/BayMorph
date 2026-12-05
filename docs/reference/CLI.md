# Command-Line Interface

The `baymorph` command has four subcommands. `baymorph --version` prints the
installed version and `baymorph <subcommand> --help` lists the options below.

## `baymorph init`

```bash
baymorph init [--force] project_name
```

Creates a project directory with `configs/`, `notebooks/`, `data/` and
`runs/`, and copies the packaged example configuration and tutorial
notebooks into it.

| Option | Meaning |
| --- | --- |
| `project_name` | Directory to create. |
| `--force` | Write into an existing non-empty directory, replacing the packaged example configurations and tutorial notebooks already there, edits included; other files are kept. |

## `baymorph examples`

```bash
baymorph examples [--force] [destination]
```

Copies only the packaged example configurations, into the `configs/`
directory of `destination`.

| Option | Meaning |
| --- | --- |
| `destination` | Destination directory; default `./baymorph_examples`. |
| `--force` | Overwrite existing example files. |

## `baymorph config`

```bash
baymorph config fits_path (--target-center | --target-x X --target-y Y | --target-ra RA --target-dec DEC) [options]
```

Writes a single-observation configuration for one FITS image. The centre of
the galaxy is required: either `--target-center`, or `--target-x` and
`--target-y` together, or `--target-ra` and `--target-dec` together.

| Option | Meaning | Default |
| --- | --- | --- |
| `fits_path` | Input FITS image. | required |
| `--target-x`, `--target-y` | Centre of the galaxy in zero-based full-image pixel coordinates; the fit samples the centre within a window about it. | |
| `--target-ra`, `--target-dec` | Centre of the galaxy on the sky (ICRS), in degrees or as texts with their units, such as `00h14m05.69s` and `-30d22m20.7s`. It is converted to pixels through the celestial WCS of the header, and the configuration holds the pixels. | |
| `--target-center` | Use the detector centre as the centre of the galaxy; cannot be combined with the other target options. | |
| `--hdu` | Index or `EXTNAME` of the HDU that holds the image, written to `data.hdu`. | selected by BayMorph |
| `--region-size` | Side, in arcsec, of the square about the target within which the image is read, written to `data.region`. | the whole image up to 4096 pixels on a side, otherwise a square of 4096 pixels about the target |
| `--whole-image` | Read the whole image, whatever its size: `data.region: whole`. Cannot be combined with `--region-size`. | |
| `--output` | Path of the YAML file to write. An existing file is never replaced, since it may hold your edits: the command stops with status 1 and leaves it as it is; remove it, or choose another path. `--overwrite` does not change this. With `--advise --accept`, an existing file identical to the proposal is kept as it is and not refused. | `<FITS stem>.yaml` in the current directory |
| `--object-name` | Name of the analysis object, which names its output directory: one directory name, without `/` or `\`, and neither `.` nor `..`. | FITS file name without extension |
| `--model` | Registered morphology model, one of the ten of the [Models](../models/index.md) section, such as `single_sersic`, `bulge_disk` or `core_sersic`. Repeat it with `--advise` for a configuration of several models. | `single_sersic` |
| `--sampler` | Inference backend: `nautilus`, `dynesty` or `pocomc`. | `nautilus` |
| `--uniform-prior PARAMETER LOWER UPPER` | Uniform prior of one model parameter; repeat it for several. Without `--advise` it is required for every parameter without a default prior, such as `flux`, or `flux_bulge` and `flux_disk`. With several `--model` options, write the parameter as `MODEL.PARAMETER`, such as `double_sersic.q_bulge`. | |
| `--cutout-mode` | Cutout mode written to `data.cutout`: `auto` derives the cutout from the sky plateau of the target; `fixed` uses `--cutout-size`. | `auto` |
| `--cutout-size` | Cutout size in pixels, required with `--cutout-mode fixed` and refused otherwise. | |
| `--psf` | PSF strategy: `empirical` or `gaussian`. | `empirical` |
| `--gaussian-fwhm-pixels` | FWHM of a Gaussian PSF before the pixel, in pixels, written as given; needed only when the FITS metadata do not provide a FWHM. A FWHM read from the header describes the point sources of the image, which include the pixel: it is written as `sqrt(FWHM**2 - 0.462)` px, the Gaussian before the pixel of the same second moment, both values are stated in a comment above the `psf` section, or with `--advise` among the warnings of the proposal, and a header FWHM of at most 0.68 px is refused. | from the FITS header |
| `--psf-max-peak` | Brightest peak pixel accepted for a star of the empirical PSF, in image units; keep it below the saturation level. | BayMorph default; with `--advise`, half the saturation level of the header when its unit is known |
| `--psf-min-peak` | Faintest peak pixel accepted for a star of the empirical PSF, in image units. | BayMorph default; with `--advise`, 30 times the noise sigma of the image |
| `--psf-point-source-screen` | Screen of the stars of the empirical PSF: `size_sequence_v1` keeps the candidates that form the stellar sequence of their sizes, `none` selects them by shape only. With `--advise` the screen is written and what it found is reported. | `size_sequence_v1` |
| `--image-unit` | Unit of the pixel values, such as `ADU/s` or `electron/s`, declared in `data.calibration`. | read from the header |
| `--zeropoint` | Zeropoint in magnitudes, with m = zeropoint − 2.5 log10(flux in image units), declared in `data.calibration`. | read from the header |
| `--photometric-system` | `AB` or `Vega`, the system of the declared zeropoint; only together with `--zeropoint`. | |
| `--exposure-time` | Exposure time in seconds, declared in `data.calibration`. | read from the header |
| `--gain` | Gain of the detector in electrons per ADU, the meaning of the `GAIN` keyword, declared in `data.calibration`; not the effective gain of the noise model. | read from the header |
| `--saturation` | Saturation level in the units of the image, declared in `data.calibration`. | read from the header |
| `--sky-correlation` | Estimator of the sky correlation of the noise model: `autocovariance`, or `field_separated` for a sky that holds a large-scale field; see [Noise Models](../models/NOISE.md). | `autocovariance` |
| `--outputs-root` | Root directory of the run products. A leading `~` is written as the home directory. | `runs` |
| `--overwrite` | Write `outputs.overwrite: true`, which allows products of existing runs to be replaced. | off |
| `--advise` | Let the observation advisor propose the configuration, as described below. | off |
| `--accept` | With `--advise`, write the reviewed proposal. | off |
| `--offline` | With `--advise`, ask no calibration service online. Without it, the advisor asks the ACS Zeropoint Calculator of STScI for the zeropoint of a drizzled ACS image whose header gives no usable one, unless two readings of it disagree, and for which none is declared. | online |
| `--background-model` | With `--advise`, the residual background model whose priors are proposed: `constant` or `plane`. | `constant` |
| `--resampling-variance-factor` | With `--advise`, the ratio of the variance of a pixel to the variance that the gain of the detector gives at the same signal: 1 for one exposure that was not resampled or for a sum of exposures, 1/N for the mean of N exposures, about π/(2N) for their median when N is large, times the variance factor of any resampling. It lets the gain of the detector of a resampled or combined image, its gain keyword or its exposure time, be proposed as the effective gain. | |

The generated file is a starting point to review, not a finished analysis:
[Writing a Configuration](../guide/CONFIGURING.md) lists the choices that are
yours, such as the defaults that are not scaled to the units of the image.
The command says how much of the image BayMorph will read: the whole image,
or a working region about the target, with its bounds in pixels of the whole
image. When the sky of the image, measured after three-sigma clipping in the
part that is read, is at least
ten times its noise, the file declares `effective_gain` with
`source: measured_sky`; otherwise it leaves the gain undeclared, the command
says so, and the fit refuses to start until `fit.likelihood.effective_gain`
is declared (see [Sky and Noise](../guide/SKY_AND_NOISE.md)).

### With the observation advisor

With `--advise`, the command prints what the header holds, with the
calibration you declared in place of the header readings, prepares the
image and builds its PSF in the run directory, where the fit reuses them,
and prints a proposal of every prior of every `--model`, with its source:
the header, a declared calibration, the prepared sky scale and PSF, the
BayMorph defaults, or a `--uniform-prior` you declared. When the header of a
drizzled ACS image gives no usable zeropoint, and not two readings of it that
disagree, and you declare none, the advisor first asks the ACS Zeropoint
Calculator of STScI for it, when the image allows a request, sending only the detector, the filter and the
dates of the observation, and prints the answer in a section of its own;
`--offline` asks nothing. Without a zeropoint, read, declared or given by the
calculator, the flux priors come from the sky and the PSF, and the proposal
states the rule and its numbers. The configuration is not written yet: run
the same command again with `--accept` to write the YAML and, beside it, a
report
`<stem>.advisor.json` of where every proposed value comes from. With
`--accept` the command writes neither the YAML nor its report, and exits with
status 1, when a request to the calculator failed: no answer, or an answer
that cannot be read or is not consistent with itself. It has then prepared
the image as usual; run it again, or add `--offline` to write the proposal
without the zeropoint. When the image allows no request, or the answers hold
no single zeropoint for an observation over several dates, the proposal is
written with the flux priors that need no zeropoint, and the summary says
why. The rules of the proposal are those of
[Writing a Configuration](../guide/CONFIGURING.md#interactively-in-a-notebook).

The image path and the output root of the written file are absolute, so
the fit finds the products of the advisor wherever it is run from.

To read what the header holds without preparing the image, print the header
report of the advisor from Python, as
[Opening an Image](../guide/OPENING.md#what-the-header-says) shows.

## `baymorph run`

```bash
baymorph run [--mode {evidence,fast}] [--no-diagnostics] config_path
```

Executes the configured workflow, as
`BayMorphRunner(config_path).run(diagnostics=True)` does: simulation when the
configuration has a `simulation` section, image preparation, empirical-PSF
construction when the PSF is empirical, the measurement of the sky correlation
for the noise model, fitting and diagnostics. See
[The Runner](../guide/RUNNER.md).

| Option | Meaning |
| --- | --- |
| `config_path` | YAML configuration to execute. |
| `--mode` | Inference mode, `evidence` or `fast`, in place of the `fit.mode` of the configuration, as `BayMorphRunner.set_inference_mode` sets it; see [Fitting](../guide/FITTING.md#the-inference-mode). `fast` is refused for a joint configuration and when `fit.comparison.enabled` is true. Without the option, `fit.mode` applies. |
| `--no-diagnostics` | Fit without generating the configured diagnostics. |

The figures are typeset with LaTeX, which needs `latex` and `dvipng` on the
`PATH`; without them, set the environment variable `BAYMORPH_USETEX=0`, as
[Plotting](../guide/PLOTTING.md) describes. The figures of the PSF are drawn
whenever an empirical PSF is built or a simulation with a PSF is run, even
with `--no-diagnostics`, and `baymorph config --advise` draws those of the
PSF it builds.

## Exit status

| Status | Meaning |
| --- | --- |
| `0` | The command succeeded. |
| `1` | The command failed while it ran, for example because a file is missing or is not a FITS file, a configuration is invalid, or a request to a calibration service that a proposal to write needed failed. The error is printed on one line, `baymorph: error: …`; when the screen of the PSF stars stops, an account of the candidates follows it: their verdicts counted by reason, the smallest groups of sizes, and the group taken for the stars. |
| `2` | The options are invalid or do not go together, for example `--target-center` with `--target-x`. The error is printed after the usage of the command. |
| `3` | `baymorph run` completed, but the fast fit of at least one model is unreliable: its posterior approximation failed its checks. Its products are written and marked unreliable, and the message names the models and asks for the evidence mode, `--mode evidence`, for this target. |
