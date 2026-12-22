---
title: BayMorph
---

<h1 align="center">
  <img alt="BayMorph" src="assets/logo/baymorph-lockup-light.svg#gh-light-mode-only" width="640">
  <img alt="BayMorph" src="assets/logo/baymorph-lockup-dark.svg#gh-dark-mode-only" width="640">
</h1>

BayMorph fits models of galaxy morphology, such as a Sérsic profile or a
bulge and a disc, to astronomical images, and returns the full posterior
distribution of their parameters together with the Bayesian evidence, or,
in its fast mode, an approximate posterior without the evidence. It fits
one image or several images of the same galaxy at once, and runs from a
single configuration file, from the command line or from Python.

<figure id="baymorph-in-one-minute">
  <video autoplay muted loop playsinline controls preload="metadata" width="100%" poster="assets/video/baymorph-explainer-poster.png">
    <source src="assets/video/baymorph-explainer.mp4" type="video/mp4">
  </video>
  <figcaption>BayMorph in one minute. The browser application shown at the end is in development.</figcaption>
</figure>

```python
from baymorph import BayMorphRunner

fit = BayMorphRunner("configs/galaxy.yaml").run(diagnostics=True)
print(fit.posterior.summary("re"))
```

!!! warning "Status"

    BayMorph is a work in progress (pre-1.0): its interfaces, defaults and
    output files may change between versions. It has been tested on simulated
    images, most thoroughly for the single Sérsic model, and the
    [model pages](models/index.md) state what has been validated for each
    model. No fit of a real image has yet been validated scientifically.

![Four images: an intrinsic Sérsic galaxy, the same galaxy convolved with the PSF, plus a residual background plane, and with noise added](models/figures/forward_model-light.png#gh-light-mode-only)
![Four images: an intrinsic Sérsic galaxy, the same galaxy convolved with the PSF, plus a residual background plane, and with noise added](models/figures/forward_model-dark.png#gh-dark-mode-only)

*How BayMorph sees a galaxy: the intrinsic profile, blurred by the PSF, on
top of the residual background, and observed with noise. The fit runs this
chain backwards.*

## What it does

- **Reads the header** through the conventions of the main telescopes and
  pipelines, and asks you to declare only what the header does not
  establish.
- **Prepares the image**: cuts out the target, masks the other sources,
  subtracts the sky and measures the noise.
- **Builds the PSF** from the stars of the same image.
- **Fits the model** with a likelihood that describes the noise of the sky,
  the Poisson noise of the galaxy and the correlation of neighbouring
  pixels. The default `evidence` mode samples the posterior with a nested
  sampler, Nautilus by default, or Dynesty or pocoMC, and computes the
  evidence. `fit.mode: fast`, or `baymorph run --mode fast`, gives an
  approximate posterior without evidence, not yet for joint fits (see
  [Fitting](guide/FITTING.md#the-inference-mode)).
- **Reports** the posterior of every parameter, the evidence for comparing
  models in the evidence mode, and diagnostic figures of the residuals and
  the radial profile.

## Where to start

<div class="grid cards" markdown>

-   **Getting Started**

    ---

    Install BayMorph from GitHub and run a first fit on a simulated galaxy.

    [Quick Start](guide/QUICK_START.md)

-   **User Guide**

    ---

    Every step of an analysis, with the code to run it and to look at what
    it produced.

    [User Guide](guide/index.md)

-   **Models**

    ---

    The galaxy models and their components, the PSF, the noise and the sky,
    with their parameters and default priors.

    [Models](models/index.md)

-   **Theory**

    ---

    Bayesian inference, nested sampling and hierarchical models for several
    observations.

    [Theory](theory/BAYESIAN_INFERENCE.md)

-   **Reference**

    ---

    Every command, every configuration key, every output file.

    [Configuration](reference/CONFIGURATION.md)

</div>

## In development and planned

BayMorph is meant to be an all-in-one Bayesian model of galaxy images, which
goes from reading the image to the comparison of models, with every step in
between, and which others can use. These are the latest steps and the next
ones, and why they serve that aim.

### Done

- **Two inference modes on the same problem**, released in version 0.7.0.
  `evidence` samples the posterior and computes the evidence. `fast` gives
  an approximate posterior in minutes, without evidence, and flags it when
  it fails its checks ([Fitting](guide/FITTING.md#the-inference-mode)).
  Since version 0.8.0 `fast` looks for the best solution from many starting
  points, and flags a fit in which [too few of them
  agree](guide/FITTING.md#the-search-of-the-fast-mode).
  *Why:* a posterior should be quick to get, while the choice between models
  still rests on the evidence.

### In development

- **A new preparation of the image**, from the FITS file to the image that
  the fit reads: the cutout, the masks of the other sources, the sky and the
  inputs of the noise model, and the PSF from the stars or from a model of
  the PSF in a file. [Its
  stages](reference/API.md#the-stages-of-the-new-preparation), and [a fit of
  their stored
  products](reference/API.md#fitting-the-products-of-the-new-preparation) in
  either mode, are in the package and run from a script; the runner and the
  command line do not use them yet. *Why:* ideally, any image should
  reach the final result. The observation advisor is there to make that
  work, so that the fit itself can stay strict.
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

## Scope

BayMorph covers the morphology of galaxies in images, fitted to one image or
jointly to several. It does not model stellar populations, spectral energy
distributions, dust or radiative transfer, and it does not infer the
properties of galaxy populations.

## Links

- [Source code on GitHub](https://github.com/carlocannarozzophd/BayMorph)
- [Changelog](https://github.com/carlocannarozzophd/BayMorph/blob/main/CHANGELOG.md)
