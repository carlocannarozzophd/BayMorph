# Several Observations

When the same galaxy is observed several times, in different bands, with
different instruments or at different epochs, BayMorph can fit all the
images together. Each image keeps its own pixel grid, PSF, mask, noise and
residual background; the model parameters can be shared between images or
left free in each. A single image is simply the one-image case of the same
analysis.

## How parameters are tied

For every parameter you choose a *coupling*:

| Coupling | Meaning | Typical use |
| --- | --- | --- |
| `shared` | one value for all images | the centre; the shape, when it is the same in every band |
| `independent` | one value per image, each with its own prior | the flux; the residual background, which is always independent |
| `hierarchical` | one value per image, correlated with the others through a correlation inferred from the data | a radius or an index that changes little between bands |
| `wavelength` | like `hierarchical`, with a correlation that decreases with the distance in wavelength | a property that varies smoothly with wavelength |

With `hierarchical` and `wavelength`, the images share information without
being forced to agree: if they agree, the values are pulled together; if
they do not, they stay apart. Each image's value keeps exactly the prior you
declare. The priors of the residual background, too, are declared here, one
per image: a `fit.background.priors` entry in an image's own configuration
that differs from the default is refused, because the joint fit would not
read it. [Hierarchical Models](../theory/HIERARCHICAL_MODELS.md) explains
how.

## Sky coordinates

With `parameter_frame: sky`, which `make_multi_parameters` and
`make_multi_observation_config` write by default, the joint parameters live
on the sky, so that images with different pixel grids describe the same
galaxy (a joint configuration that does not declare `parameter_frame` uses
`detector`, the pixel parameters of the model):

| Parameter | Meaning | Units |
| --- | --- | --- |
| `ra`, `dec` | the centre | degrees |
| `re_arcsec` | the effective radius | arcseconds |
| `position_angle` | the major axis, measured from local east towards local north | radians |

The other parameters, such as `n` and `q`, keep their meaning. Every image
needs a celestial WCS in its FITS header. Note that `position_angle` is not
the astronomical position angle, which is measured from north through east.

In the `detector` frame, `x0` and `y0` are pixels of each prepared cutout,
as in a fit of one image, so their priors must be written in cutout pixels:
the target position minus the cutout origin. Before sampling, the joint fit
checks that the centre the preparation measured in each cutout lies within
them, and otherwise stops before writing anything, with a message that
gives the priors in cutout pixels and in whole-image pixels.

## Building the configuration

A joint analysis has one configuration per image and one joint
configuration that ties them. `make_multi_parameters` builds the coupling of
every parameter, and `make_multi_observation_config` writes all the files:

```python
from baymorph import make_multi_observation_config, make_multi_parameters

observations = {
    "g": "data/galaxy_g.fits",
    "r": "data/galaxy_r.fits",
}

parameters = make_multi_parameters(
    "single_sersic",
    observations,
    target_centers={"g": (100, 100), "r": (100, 100)},
    prior_bounds={
        "flux": (1.0e3, 1.0e6),
        "re_arcsec": (0.5, 5.0),
        "background_level": (-10.0, 10.0),
    },
    shared=["ra", "dec", "re_arcsec", "n", "q", "position_angle"],
)

make_multi_observation_config(
    observations,
    target_positions={"g": {"x": 100, "y": 100}, "r": {"x": 100, "y": 100}},
    parameters=parameters,
    output_dir="configs/joint",
    analysis_name="galaxy_joint",
)
```

Parameters not listed in `shared` are `independent`. `prior_bounds` gives
uniform priors; parameters without one keep their defaults, and a parameter
with no default, such as the flux, must have one, as must a shared
`re_arcsec`. The function writes `configs/joint/g.yaml`,
`configs/joint/r.yaml` and `configs/joint/joint.yaml`, with absolute paths of
the images and of the output root, so that the fit runs from any directory.
In files written by hand a relative path is read as in the configuration of
one image: from the project directory when the file lives in `configs/`, and
otherwise from the working directory. `joint_output_path` names another joint
file. The joint file must not be the file of an image,
as it would be for an image named `joint` with the default joint file: such
a call is refused before any file is written. A prior that the fit would
refuse, such as an axis ratio below 0.25 in an image with an empirical PSF
(see the [priors](../reference/CONFIGURATION.md#priors) of the configuration
reference), is refused too, by `make_multi_observation_config` before any
file is written and by the runner before any image is prepared.
`observation_options` sets the PSF, the cutout or the likelihood of each
image, for example
`{"g": {"psf_type": "gaussian", "gaussian_fwhm_pixels": 3.0}}`.

The joint file lists the images and the coupling of every parameter:

```yaml
observations:
  g:
    config_path: g.yaml
  r:
    config_path: r.yaml

outputs:
  root: runs
  analysis_name: galaxy_joint

fit:
  models: [single_sersic]
  background:
    model: constant
  multi_observation:
    parameter_frame: sky
    parameters:
      flux:
        coupling: independent
        priors:
          g: {type: uniform, lower: 1000, upper: 1000000}
          r: {type: uniform, lower: 1000, upper: 1000000}
      n:
        coupling: shared
        prior: {type: uniform, lower: 0.5, upper: 6}
      # ...one entry for every parameter
```

The `outputs` section is required: the joint fit writes its products and
its completion marker under `outputs.root`, in the folder
`outputs.analysis_name`, and a joint configuration without it is refused
before any image is prepared. A joint configuration that holds a value its
completion marker cannot record, such as a NaN or a Python object given as
a native sampler option, is refused before any work too, and so is an
unknown entry of its `fit.sampler` or `fit.likelihood`, by the rules of the
fit of one image (see the [configuration reference](../reference/CONFIGURATION.md)):
a native sampler option goes under `fit.sampler.init` or
`fit.sampler.run`. The `fit.likelihood` of an image, where its effective gain
is declared, takes the place of that of the joint file, so an entry of the
joint one that differs from the one of an image is refused rather than
ignored.

To make a parameter hierarchical, write `coupling: hierarchical` with one
`prior`, the prior of each image's value. For `coupling: wavelength`, also
give each image its wavelength:

```yaml
observations:
  g:
    config_path: g.yaml
    covariates:
      wavelength: {value: 477, unit: nm}
  r:
    config_path: r.yaml
    covariates:
      wavelength: {value: 623, unit: nm}
```

BayMorph never guesses a wavelength, a filter or a coupling from the name of
an image: `g` and `r` are just labels.

## Running it

The same runner runs a joint analysis:

```python
from baymorph import BayMorphRunner

runner = BayMorphRunner("configs/joint/joint.yaml")
result = runner.run()
```

or `baymorph run configs/joint/joint.yaml`. The runner
prepares every image and builds every PSF in the run directory of that
image, then fits them together. The joint posterior and the evidence are
written once, under `runs/galaxy_joint/fits/<model>/`; the model and the
residuals of each image are written under `observations/<name>/` in the
same directory.

`runner.diagnostics()` draws the corner plot of the joint posterior under
`fits/<model>/` and the figures of each image under `observations/<name>/`;
it finds the configuration of each image beside the joint file, from any
working directory. `run_corner_diagnostics`,
`run_residual_map_diagnostics` and `run_radial_profile_diagnostics`, in
`baymorph.pipeline`, draw the same figures; given the joint configuration
as a mapping rather than a path, they need `base_dir`, the folder in which
the configuration of each image is found. A joint fit run again, for
example under `outputs.overwrite: true`, removes those figures of its
earlier fit, in any format, together with its completion marker, once
every check of the new fit has passed; a fit refused by its checks keeps
them.

A joint fit resumes the checkpoint of its sampler only when the problem has
not changed. Otherwise it is refused before any of its products change, and
the changed problem is fitted under a new `outputs.analysis_name` (see
[The Runner](RUNNER.md#running-again)). The checkpoint signature covers,
besides the images, their PSFs, masks and noise models, the coupling and
the prior of every parameter, the correlation prior of a hierarchical or
wavelength parameter, the wavelength of each image and, in the `sky` frame,
its WCS: the same pixels under a corrected astrometry are another problem.

## Results

A shared parameter has one name; an independent one has one name per image,
with the name of the image after two underscores:

```python
result.posterior.parameter_names
# ['flux__g', 'flux__r', 're_arcsec', 'n', 'q', 'position_angle',
#  'ra', 'dec', 'background_level__g', 'background_level__r']

result.posterior.summary("re_arcsec")      # one radius for both bands
result.logz, result.reduced_chi2

result.observations["g"].best_model_image  # the model of the g image
result.observations["g"].norm_residual     # its normalized residual
```

`result.posterior` is the same `InferenceResult` as for one image (see
[Results](RESULTS.md)), and `result.observations` holds, for each image,
the best model, the residuals and the parameters in the pixel frame of that
image. A hierarchical parameter appears in the posterior through its sampled
coordinates, `<name>__rho` (`<name>__rstar` with `coupling: wavelength`) and
one latent value `<name>__z__<image>` per image; its value in each image at
the best sample is in `result.observations`. The parameter layout turns
every weighted sample into the physical values of each image, with the same
weights and no resampling:

```python
from baymorph.pipeline.multi_observation_config import (
    build_multi_observation_parameter_layout,
)

layout = build_multi_observation_parameter_layout(runner.config)
physical = layout.physical_posterior(result.posterior.posterior)
physical["g"].summary("n")                 # the index in the g image
```

`runner.config` is the joint configuration as read from its file. The joint
corner plot of `diagnostics()` draws the same values: each hierarchical or
wavelength parameter appears once per image, as `<name>__<image>` like an
independent parameter, with the weights of the joint posterior, in place of
its sampled coordinates. The joint fit checks these values against their
priors as the fit of one image checks its posterior, and records the
verdict in `result.posterior.diagnostics["prior_boundary_diagnostics"]`
(see [Results](RESULTS.md#posteriors-against-a-prior-bound)).

A shared or independent position angle whose prior is uniform over one
period is summarized by `result.posterior.summary` on the branch of its
posterior, as in the fit of one image (see
[Results](RESULTS.md#parameter-estimates)). The posteriors that
`physical_posterior` returns record no period, so their summaries are linear
unless the period and the lower end of the range are given, as in
`physical["g"].summary("position_angle", period=np.pi, lower=-np.pi / 2)`.

## Limits

- The noise of different images is assumed independent: the joint
  likelihood is the product of the likelihoods of the images.
- Each image declares its own effective gain, in its own configuration.
- The six models with bars, rings, spiral arms, broken discs, boxy
  isophotes or cores are single-image models: a joint analysis refuses them.
- A joint analysis fits one model. The configuration of an image may not
  declare `data.hdu` or `data.calibration`: each image is the one BayMorph
  selects by default in its file, and its header is read as it is.
- The posterior holds the latent coordinates of a hierarchical or
  wavelength parameter; `physical_posterior` gives the value of that
  parameter in each image, and the joint corner plot draws these values.
- The fast inference mode is not yet available: its validation covers
  single observations. A joint configuration with `fit.mode: fast` or with
  any `fit.fast` section is refused, and so is `baymorph run --mode fast` on
  a joint configuration.
- A position angle with a hierarchical or wavelength coupling is not
  periodic, and the values of each image that `physical_posterior` returns
  carry no period. Their summaries are linear unless the period and the
  range are given (see [Results](#results)): a posterior that lies on both
  ends of the range of its angle gives a median near the middle of the
  range and a very wide interval.
