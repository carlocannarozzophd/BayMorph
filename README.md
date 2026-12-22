<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/baymorph-lockup-dark.svg">
    <img alt="BayMorph" src="docs/assets/logo/baymorph-lockup-light.svg" width="640">
  </picture>
</h1>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-%E2%89%A53.11-green">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey"></a>
  <img alt="Status: work in progress" src="https://img.shields.io/badge/status-work%20in%20progress-orange">
</p>

<p align="center">
  <a href="https://carlocannarozzophd.github.io/BayMorph/">Documentation</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="docs/reference/API.md">API</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

<p align="center">
  <a href="https://carlocannarozzophd.github.io/BayMorph/#baymorph-in-one-minute">
    <img alt="BayMorph in one minute: its architecture and the four ways to use it, from the terminal, a script, a notebook and the browser application, which is in development" src="docs/assets/video/baymorph-explainer.gif" width="720">
  </a>
  <br>
  <em>BayMorph in one minute. The browser application shown at the end is in development.</em>
</p>

---

> **Need galaxy morphology?**
>
> **BayMorph.**
>
> Need Bayesian inference?
>
> **BayMorph.**
>
> Need a relaxing afternoon by the bay?
>
> Sorry. We only borrowed part of the name.

---

> [!IMPORTANT]
>
> BayMorph is a work in progress (pre-1.0): its interfaces, defaults and
> output files may change between versions. It has been tested on simulated
> images, most thoroughly for the single Sérsic model, and the
> [model pages](docs/models/index.md) state what has been validated for each
> model. No fit of a real image has yet been validated scientifically.

## What is BayMorph?

BayMorph is an open-source Python package for the Bayesian inference of
galaxy morphology from one or more images of the same object. It models how
an intrinsic light distribution becomes the measured detector data, through
the PSF, the pixels, the sky and the noise, and returns the posterior
distribution of the parameters of a morphology model together with the
Bayesian evidence, or, in its fast mode, an approximate posterior without
the evidence.

> **Galaxy morphology is fundamentally an inference problem, not merely an
> optimization problem.**

From a FITS image and one configuration file, BayMorph:

- reads the header through the conventions of the main telescopes and
  pipelines, and asks you to declare only what the header does not
  establish;
- cuts out the target, masks the other sources, and measures the sky and the
  noise;
- builds the PSF from the stars of the same image;
- fits one of ten morphology models, from a single Sérsic profile to a bulge
  and a disc with a bar, a ring or two spiral arms, with a likelihood that
  describes the noise of the sky, the Poisson noise of the galaxy and the
  correlation of neighbouring pixels;
- in the default `evidence` mode, samples the posterior with a nested
  sampler (Nautilus, Dynesty or pocoMC) and computes the Bayesian evidence;
  the choice of backend changes neither the model, nor the prior, nor the
  likelihood;
- in the `fast` mode (`fit.mode: fast` or `baymorph run --mode fast`),
  gives an approximate posterior without evidence, not yet for joint fits
  (see [Fitting](docs/guide/FITTING.md#the-inference-mode));
- fits several images of the same galaxy jointly, with a single or a double
  Sérsic, a Sérsic and a point source, or a bulge and a disc, with the
  coupling of every parameter across the images stated in the configuration.

It does not cover stellar populations, spectral energy distributions, dust,
radiative transfer, residual covariance between observations, or the
inference of galaxy populations.

## Documentation

<p align="center">
  <a href="https://carlocannarozzophd.github.io/BayMorph/">
    <img alt="Read the BayMorph documentation" src="https://img.shields.io/badge/Read%20the%20Documentation-%E2%86%92-2ea44f?style=for-the-badge&logo=readthedocs&logoColor=white" width="360">
  </a>
</p>

<p align="center">
  <em>From your first fit to the statistics behind it.</em>
</p>

<table>
  <tr>
    <td align="center" valign="top" width="20%">
      <a href="https://carlocannarozzophd.github.io/BayMorph/guide/INSTALLATION/"><b>Getting started</b></a><br>
      <sub>Install BayMorph and run a first fit on a simulated galaxy.</sub>
    </td>
    <td align="center" valign="top" width="20%">
      <a href="https://carlocannarozzophd.github.io/BayMorph/guide/"><b>User guide</b></a><br>
      <sub>Each step of an analysis, with the code to run it and inspect the results.</sub>
    </td>
    <td align="center" valign="top" width="20%">
      <a href="https://carlocannarozzophd.github.io/BayMorph/models/"><b>Models</b></a><br>
      <sub>Galaxy models, components, PSFs, noise models and sky, with their default priors.</sub>
    </td>
    <td align="center" valign="top" width="20%">
      <a href="https://carlocannarozzophd.github.io/BayMorph/theory/BAYESIAN_INFERENCE/"><b>Theory</b></a><br>
      <sub>Bayesian inference, nested sampling and hierarchical models for several images.</sub>
    </td>
    <td align="center" valign="top" width="20%">
      <a href="https://carlocannarozzophd.github.io/BayMorph/reference/CLI/"><b>Reference</b></a><br>
      <sub>Commands, configuration keys, output files and the Python API.</sub>
    </td>
  </tr>
</table>

## Installation

BayMorph requires Python 3.11 or later. It is not on PyPI; install it from
GitHub:

~~~bash
conda create -n baymorph -c conda-forge python=3.11 -y
conda activate baymorph
python -m pip install "git+https://github.com/carlocannarozzophd/BayMorph.git@main"
baymorph --version
~~~

The installation includes the three inference backends;
[Installation](docs/guide/INSTALLATION.md) gives the optional extras. BayMorph
distributes software, example configurations, tutorial notebooks and tests.
It does not include observational data, and it does not include generated
results such as run directories, posteriors, benchmark tables or figures.

BayMorph typesets its figures with LaTeX, which needs `latex` and `dvipng`
on the `PATH`. Without them, `baymorph run`, even with `--no-diagnostics`,
and `baymorph config --advise` stop at the first figure they draw, unless
the environment variable `BAYMORPH_USETEX=0` is set; the figures are then
drawn with Matplotlib's own fonts.

## Quick start

Fit a simulated galaxy, packaged with BayMorph:

~~~bash
baymorph init my_analysis
cd my_analysis
baymorph run configs/simulated_galaxy.yaml
~~~

Fit an image of your own. The observation advisor reads its header, prepares
it, builds its PSF and proposes a configuration with the source of every
prior; `--accept` writes it after your review, and `run` fits it:

~~~bash
baymorph config data/galaxy.fits --target-ra 150.1 --target-dec 2.2 --advise
baymorph config data/galaxy.fits --target-ra 150.1 --target-dec 2.2 --advise --accept
baymorph run galaxy.yaml
~~~

The configuration is written to `galaxy.yaml`, named after the image, in
the current directory. If the proposal says `Effective gain: not proposed`,
`run` stops before sampling until you declare `fit.likelihood.effective_gain`
in that file, as
[Sky and Noise](docs/guide/SKY_AND_NOISE.md#the-effective-gain) explains.
Without `--offline`, the advisor may ask the ACS Zeropoint Calculator of
STScI online for the zeropoint of a drizzled ACS image whose header gives
no usable one.

The same fit from Python:

~~~python
from baymorph import BayMorphRunner

fit = BayMorphRunner("galaxy.yaml").run(diagnostics=True)
print(fit.posterior.summary("re"))
~~~

## In development and planned

BayMorph is meant to be an all-in-one Bayesian model of galaxy images, which
goes from reading the image to the comparison of models, with every step in
between, and which others can use. These are the latest steps and the next
ones, and why they serve that aim.

### Done

- **Two inference modes on the same problem**, released in version 0.7.0.
  `evidence` samples the posterior and computes the evidence. `fast` gives
  an approximate posterior in minutes, without evidence, and flags it when
  it fails its checks ([Fitting](docs/guide/FITTING.md#the-inference-mode)).
  Since version 0.8.0 `fast` looks for the best solution from many starting
  points, and flags a fit in which [too few of them
  agree](docs/guide/FITTING.md#the-search-of-the-fast-mode).
  *Why:* a posterior should be quick to get, while the choice between models
  still rests on the evidence.

### In development

- **A new preparation of the image**, from the FITS file to the image that
  the fit reads: the cutout, the masks of the other sources, the sky and the
  inputs of the noise model, and the PSF from the stars or from a model of
  the PSF in a file. [Its
  stages](docs/reference/API.md#the-stages-of-the-new-preparation), and [a fit
  of their stored
  products](docs/reference/API.md#fitting-the-products-of-the-new-preparation)
  in either mode, are in the package and run from a script; the runner and
  the command line do not use them yet. *Why:* ideally, any image
  should reach the final result. The observation advisor is there to make
  that work, so that the fit itself can stay strict.
- **A trained proposal for the fast mode** (simulation-based inference), a
  prototype being tested outside the package. A network trained on
  simulated galaxies looks at the image and proposes where the posterior
  lies, and BayMorph weighs every proposal with its exact likelihood and
  priors. It would enter the fast mode as an option, never as the default
  before it is validated. *Why:* the network proposes, the likelihood
  decides.
- **A head-to-head comparison with other tools**, GALFIT and pysersic first,
  on simulated galaxies of known parameters, and next on galaxies injected
  into public fields. *Why:* every version is judged by the parameters it
  recovers, beside the tools that astronomers use today.
- **An application in the browser**, being designed: open a FITS file, see
  what the advisor proposes, correct the masks with the mouse, run `fast` or
  `evidence`, and look at the residuals and the posterior, in layouts that
  you choose and with colour maps of BayMorph's own. *Why:* an all-in-one
  tool should also be simple to use.

### Planned

- **Version 1.0, for one image**, from the FITS file to the result: the new
  preparation, the two modes, uncertainties that also include the
  large-scale variations of the sky, the application in the browser, and two
  example notebooks, one on a simulated galaxy and one on a public observed
  image. It will be released once it passes a final test on public fields.
- **Version 1.1, for several images of the same galaxy**: joint fits on the
  new preparation, external weight maps for drizzled images and coadds, the
  comparison extended to AstroPhot and Imfit and to several images, and an
  installable application that includes Python and BayMorph.
- **A model classifier**, trained on simulated images, which looks at an
  image and ranks the most promising models before any fit. *Why:* machine
  learning proposes the models, and the evidence on the real images decides.
- **A first paper describing BayMorph, on one image**; a second paper will
  describe the fits to several images, with version 1.1.

## Contributing

Contributions are welcome: open an issue or a pull request on GitHub.
Changes to scientific models, priors, likelihoods, rendering, inference,
results or public interfaces must come with their tests, their validation
and their documentation, and pass `ruff check .` and `python -m pytest`.

## Citation

If you use BayMorph in your research, please cite it with the metadata in
[`CITATION.cff`](CITATION.cff), which GitHub also offers through "Cite this
repository". When using a development version of BayMorph in scientific
work, record the BayMorph version, the Git commit, the resolved
configuration, the provenance of the input data, and the inference and
rendering configuration. A paper describing BayMorph is in preparation; its
citation will be added when the manuscript is released.

## License

BayMorph is distributed under the MIT License; see [`LICENSE`](LICENSE).

## Contact

Questions, bug reports and suggestions are welcome as
[GitHub issues](https://github.com/carlocannarozzophd/BayMorph/issues).
Any question can also be sent by email to [carlo.cannarozzo@nyu.edu](mailto:carlo.cannarozzo@nyu.edu).
BayMorph is developed by [Carlo Cannarozzo](https://carlocannarozzoastro.com).
