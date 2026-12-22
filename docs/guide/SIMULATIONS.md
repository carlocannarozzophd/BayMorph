# Simulated Images

A simulated galaxy, whose parameters you know, is the way to test a model, a
prior or a configuration before trusting it on real data.

## A synthetic image in Python

```python
import numpy as np
from baymorph import SyntheticSersic, make_observation

galaxy = SyntheticSersic(
    flux=2.0e4, re=6.0, n=2.0, q=0.75,
    theta=np.deg2rad(25.0),          # radians
    x0=100.0, y0=100.0,              # pixels
)

observation = make_observation(
    galaxy,
    shape=(201, 201),                # (ny, nx)
    sky=20.0,                        # constant sky level
    psf_fwhm=2.0,                    # Gaussian PSF before the pixel, pixels
    poisson_noise=False,
    read_noise_sigma=2.0,
    seed=42,
)

observation.to_fits("data/simulated.fits")
```

`make_observation` renders the galaxy through a Gaussian PSF exactly as a
fit renders a model, the Gaussian integrated over the pixels on a domain
extended by the half side of its kernel, adds the sky and the noise, and
returns every stage: `observation.intrinsic_image`,
`observation.convolved_image`, `observation.image`, the final noisy image,
and `observation.truth`, the true parameters. `flux` is the total flux of
the profile, of which the image holds the part that falls inside it. A
Sérsic profile is unchanged by a rotation of π, so the truth records
`theta` reduced onto [−π/2, π/2), the interval of the default prior, where
the fit recovers it: a `theta` of 120 degrees is recorded as −60 degrees,
−1.047 rad. The image is rendered with the angle as given, which draws the
same profile.

## A simulation in the configuration

A configuration with a `simulation` section makes its own image before
fitting it. The packaged example, `configs/simulated_galaxy.yaml`, written
by `baymorph init`, is one:

```yaml
simulation:
  shape: [201, 201]
  seed: 42
  truth: {flux: 20000.0, re: 6.0, n: 2.0, q: 0.75, theta_deg: 25.0,
          x0: 100.0, y0: 100.0}
  psf: {type: gaussian, fwhm: 2.0}
  noise: {sky: 20.0, poisson_noise: false, read_noise: 2.0}
```

Here the angle is given in degrees, `theta_deg`. `runner.simulate()`, or
`baymorph run`, writes the image to `data.image_path`, the truth to
`truth/truth.json` in the run directory and the Gaussian PSF, with a figure
of it, to `psf/`; the corner plot of the fit marks the true values.

The simulation renders only a Gaussian PSF: another `simulation.psf.type`,
a `fwhm` that is not a positive number of pixels, or a kernel `size` that is
not a positive odd number of pixels, is refused before anything is written.
With `outputs.overwrite: false` the simulation replaces none of its files
that already exist: the image, the PSF, its metadata, its figure
`psf/diagnostics/empirical_psf_diagnostic.pdf`, the truth or the
`config_resolved.yaml` of the run. When the configuration, with its `seed`,
makes the saved image again, pixel by pixel, and the saved truth, the files
are kept and the analysis goes on, so an interrupted one is simply run again.
Otherwise the simulation stops before writing, so a second realization never
replaces the truth of the first; write it under a new `object.name` and
`data.image_path`. With `true` the files are replaced. The truth is written
last, so a simulation stopped on the way leaves no truth beside an image that
it does not describe.

```python
runner = BayMorphRunner("configs/simulated_galaxy.yaml")
simulation = runner.simulate()
runner.prepare_image()
fit = runner.fit()
```

## Did the fit recover the truth?

Compare each true value with its credible interval. The true `x0` and `y0`
are in pixels of the full image, the fitted ones in pixels of the cutout:
shift them by the origin of the cutout first.

```python
truth = runner.simulation.truth

for name in ("flux", "re", "n", "q"):
    print(name, truth[name], fit.posterior.summary(name))
```

One run is a check, not a test: with 68 percent intervals, about one
parameter in three falls outside its interval by chance. Because the flux,
the radius and the index are correlated, judge them together with
`fit.posterior.mahalanobis_distance(truth)` (see [Results](RESULTS.md)),
and repeat the simulation with different noise seeds before concluding that
a model is biased.

The sky of the simulation is removed by the preparation like the sky of a
real image, so the fitted `background_level` is the residual left after
that, close to zero, and not the simulated sky level.
