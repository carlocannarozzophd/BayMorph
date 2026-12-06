# Fitting

```python
fit = runner.fit()
```

`fit()` samples the posterior of the model parameters given the prepared
image, the PSF, the priors and the noise model, and writes the results to
`fits/<model>/` in the run directory (`fits/<model>/fast/` in the fast
mode). This page covers the choices that define a fit: the model, the
priors, the inference mode and the sampler.

## The model

```yaml
fit:
  models: [single_sersic]
```

`fit.models` lists the morphology models to fit; each is fitted separately,
in its own directory. With several models, `fit()` returns a dictionary of
fit products by model name. The available models are:

| Model | Describes |
| --- | --- |
| [`single_sersic`](../models/SINGLE_SERSIC.md) | one Sérsic profile: the baseline description of a galaxy |
| [`double_sersic`](../models/DOUBLE_SERSIC.md) | two Sérsic profiles with a common centre |
| [`sersic_point_source`](../models/SERSIC_POINT_SOURCE.md) | a Sérsic profile and an unresolved nucleus |
| [`bulge_disk`](../models/BULGE_DISK.md) | a Sérsic bulge and an exponential disc |
| [`boxy_sersic`](../models/BOXY_SERSIC.md) | a Sérsic profile with boxy or discy isophotes |
| [`core_sersic`](../models/CORE_SERSIC.md) | a Sérsic profile with a depleted core |
| [`bulge_broken_disk`](../models/BULGE_BROKEN_DISK.md) | a bulge and a disc whose slope changes at a break radius |
| [`bulge_disk_bar`](../models/BULGE_DISK_BAR.md) | a bulge, a disc and a bar |
| [`bulge_disk_ring`](../models/BULGE_DISK_RING.md) | a bulge, a disc and a ring |
| [`bulge_disk_spiral`](../models/BULGE_DISK_SPIRAL.md) | a bulge and a disc with two spiral arms |

Each page of the [Models](../models/index.md) section lists the parameters
of the model, their units and their default priors.

## The priors

Every sampled parameter has a prior. The defaults are wide uniform ranges in
pixels, except for the fluxes, which have none and must always be declared:

```yaml
fit:
  priors:
    single_sersic:
      flux: {type: log_uniform, lower: 1.0e3, upper: 1.0e7}
      re: {type: uniform, lower: 2, upper: 60}       # pixels
      n: {type: uniform, lower: 0.5, upper: 6}
      theta: {type: uniform, lower: -pi/2, upper: pi/2}
      x0: {type: uniform, lower: -5, upper: 5, relative_to: target_x}
      y0: {type: uniform, lower: -5, upper: 5, relative_to: target_y}
```

| Type | Keys |
| --- | --- |
| `uniform` | `lower`, `upper` |
| `log_uniform` | `lower`, `upper`; uniform in the logarithm, for a scale such as a flux or a radius spanning decades |
| `normal` | `mean`, `sigma`; an unbounded prior. Nautilus, Dynesty and the fast mode map it from the unit cube, clipped to the doubles next to 0 and 1, and so reach about −38.47 to +8.21 standard deviations about the mean; pocoMC samples the normal itself |
| `beta` | `alpha`, `beta`, and optionally `lower` and `upper` |

Angles can be written as `pi`, `pi/2`, `-pi/2` or `-pi`.
`relative_to: target_x` or `target_y` centres a uniform prior on the target
position, so `x0` above may lie within 5 pixels of the position given in
`data.target_position`. The fit stops before it writes anything when the
centre that the preparation measures on the target lies outside the priors
of `x0` and `y0`. Parameters not listed keep their defaults, which every
model page gives.

The residual background has its own priors, under `fit.background`: see
[Sky and Noise](SKY_AND_NOISE.md).

## The noise model

```yaml
fit:
  likelihood:
    type: correlated_gaussian
    effective_gain:
      source: measured_sky
```

The likelihood is a Gaussian that describes the noise of the sky, the
Poisson noise of the galaxy and the correlation of neighbouring sky pixels.
The only choice it asks of you is the effective gain, explained in
[Sky and Noise](SKY_AND_NOISE.md).

## The inference mode

```yaml
fit:
  mode: evidence            # evidence (default) or fast
```

BayMorph infers the same posterior in two ways. The priors, the
likelihood and the parameters are identical; only the numerical method
changes.

| Mode | What you get | When to use it |
| --- | --- | --- |
| `evidence` (default) | the posterior and the Bayesian evidence, from a nested sampler | final results, model comparison |
| `fast` | an approximate posterior, without evidence, in minutes | first looks, many galaxies, tests of a configuration |

On the command line, `baymorph run config.yaml --mode fast` overrides
`fit.mode`.

The fast mode works in the coordinates of the prior cube, where every
prior is uniform, so it respects any prior you declare. It searches the
posterior from several starting points, takes the curvature at each
mode, draws from that approximation and reweights every draw with the
exact likelihood. The approximation is drawn in the cube itself for every
parameter whose curvature the data dominate: there the shape of the
likelihood is close to a Gaussian, even for a posterior pressed against a
bound of its prior, such as `n = 6`, whose Gaussian may peak beyond the
bound. Draws that fall outside the prior are discarded before the
likelihood is computed, so they cost no time in the model. A parameter that
the data barely constrain is drawn in the logit of the cube coordinate
instead. Every position angle, of a galaxy or of one of its
components, has period `pi`, and so has the phase of the spiral arms of
`bulge_disk_spiral`. Such a parameter with a uniform prior over its whole
period, `-pi/2` to `pi/2` for a position angle and `0` to `pi` for the
phase, is treated as an angle: the cut of the period is moved half a period
away from the first mode found, so the posterior of a galaxy whose
orientation lies near the ends of the interval is not split in two. Of the
draws of each mode, 10 percent take one such angle uniform over its period,
in equal parts when there are several: they cover the orientation of a
nearly round galaxy, which the data leave free. The weights are smoothed
with Pareto-smoothed importance sampling, whose shape parameter `k`
measures how good the approximation is: below 0.5 it is good, above 0.7 it
is not to be trusted.

```yaml
fit:
  mode: fast
  fast:
    seed: 42                # makes the fit reproducible
    starts: 4               # local searches of the posterior
    scan: 256               # points of the initial scan of the prior
    draws: 2000             # weighted draws of the posterior
    max_iterations: 500     # per local search
    execution:
      processes: auto
```

The values under `fast` are the defaults, so a fast fit is seeded even
when `fit.fast` is absent: the same seed gives the same draws, with one
process or several. `draws` must be at least 400: the ends of the credible
intervals need several hundred effective draws to be precise, and the
effective sample size cannot exceed the number of draws.

The ends of the credible intervals of a fast fit come from weighted draws,
so they carry a Monte Carlo error: other draws would move them a little. A
bootstrap of the weighted draws estimates that error for the ends of the
68 % and 95 % intervals of every parameter, except the position angles of
the ellipses of the model: each is replaced by the two components of the
ellipticity, `e1 = g cos 2 theta` and `e2 = g sin 2 theta`, with
`g = (1 - q) / (1 + q)`. The orientation of a nearly round galaxy is free,
so the ends of its angle move with every draw however well its shape is
measured, while its ellipticity, close to zero, is well measured. The
ellipses are those of `single_sersic`, `sersic_point_source`,
`double_sersic` and `bulge_disk`; the families with further shape
parameters keep their angles, and these, like the phase of the spiral arms,
are judged on the branch of their posterior. The fit is precise when 1.25
times the error of each end is at most 0.10 of the half-width of its
interval.

A fit draws again once, with four times as many draws, 8000 by default, when
its first draws are flagged, with a Pareto shape above 0.7 or an effective
sample size below 400, or when no flag makes them unreliable but their ends
are not precise. The new draws come from the same approximation and the
same state of the random generator, adapting the approximation again when
its Pareto shape exceeds 0.5: with the same seed, these are the draws of
the first run of a fit with `draws: 8000`. The fit returns them, and its
flags and precision are judged on them: it is reliable when they are not
flagged and their ends are precise, and otherwise unreliable, for example
with `interval_ends_imprecise`. First draws that are catastrophic, with a
Pareto shape above 0.9, an effective sample size of at most 100, several
modes or a fallback curvature, are never drawn again. Flagged first draws
are drawn again only inside the domain in which drawing again was developed
and scored offline against the evidence mode on simulated galaxies; it is
not yet validated on fresh galaxies. That domain is the model
`single_sersic`, an image of at most 401 pixels a side, and first draws
that put the median of `n` at 5 or more, or the median of `q` at 0.85 or
more. Outside it, every other model included, a fit with flagged first
draws is unreliable and flagged `outside_extension_domain`. The rule bounds how much the ends would move with other draws,
not how far they lie from the exact ones: a bias of the approximation is
outside it (see the known limits below). The diagnostics of the result
record the ratio of each end under `precision`, by quantity in
`quantities` (`e1` and `e2` in place of `theta`, `e1_bulge` and
`e2_bulge` in place of `theta_bulge`), the number of draws of the
returned run as `draws_total`, the domain under `extension_domain` when it
was judged, and, when the draws were made again, the reason and the first
run under `extension`. Under `proposal` they record, for each mode, the
parameters drawn in the cube, those left in the logit coordinates because
the data barely constrain them, any moved back because the approximation
could not be built in the cube, and the share of its draws that fell inside
the prior.

A fast fit is written to `fits/<model>/fast/`, so it never replaces an
evidence fit of the same model. It writes whether its approximation is
reliable, in `fit_summary.txt` and in the `inference` entry of
`fit_summary.json`, with its flags:

| Flag | Meaning |
| --- | --- |
| `pareto_k_above_0.7` | the importance weights of the returned draws have a heavy tail: the approximation is unreliable |
| `effective_sample_size_at_most_100` | nearly all the weight of the returned draws lies on a few of them |
| `several_modes` | more than one mode of non-negligible mass was found: the share of the posterior in each may be wrong |
| `interval_ends_imprecise` | the ends of the credible intervals of the returned draws are imprecise |
| `outside_extension_domain` | the first draws were flagged, and the fit lies outside the domain in which drawing again was developed and scored |
| `hessian_not_positive_definite` | the curvature at a mode is not that of a maximum |
| `optimizer_not_converged` | a local search stopped before converging |
| `hessian_outside_support` | the curvature at a mode could not be measured inside the posterior support, so its approximation is a fallback |

Every flag but `hessian_not_positive_definite` and `optimizer_not_converged`
makes the fit unreliable: for that target, run the evidence mode. A mode
whose curvature is a fallback raises `hessian_outside_support` even when it
is then dropped for its small mass. A local search that stalls on a flat
stretch of the posterior and drifts to the edge of the logit coordinates,
where the cube coordinate
rounds to a bound in double precision, is set aside before its curvature is
measured, and counted in the diagnostics of the result as `starts_parked`;
when every search stalls there, the best is kept with a fallback curvature
and flagged `hessian_outside_support`. The finite-difference steps of the
curvature are at most 3 in the logit coordinates, so none leaves the range
that double precision represents; the steps this cap shortens are counted as
`hessian_steps_capped`. A fit with both counts at 0 is computed exactly as
without these two rules. An unreliable fit is still written, but it is marked
so: `baymorph run` then ends with exit status 3, and
`load_real_fit_products`
(from `baymorph.pipeline`) refuses to read it unless you pass
`allow_unreliable=True`. The fast mode has been validated on
single-component models such as `single_sersic`; for models with several
components, check its result with the evidence mode.
It computes no evidence, so it refuses `fit.comparison`, and it is not yet
available for the joint fit of several observations.

The fast mode has known limits. With its earlier approximation, drawn in
the logit coordinates of the cube, on simulated single-Sérsic galaxies its
medians agreed with those of the evidence mode to 0.1 posterior standard
deviations or better on average, and its interval widths to better than 7
percent in median; with the approximation drawn in the cube, that comparison
with the evidence mode has not yet been repeated on simulated galaxies. On a
strongly curved posterior its intervals can come out too narrow without a
flag, and a mode that none of its local searches reaches is missed without a
flag.

Near a prior bound where the posterior is skewed, such as `n = 6` or
`q = 1`, the end of an interval on the side of the bound used to stop short
of the exact one. On 100 simulated posteriors shaped like single-Sérsic
fits near those bounds, each fitted ten times with 2000 draws, the ends of
the 68 % and 95 % intervals of `n` on the side of the bound now lie within
0.002 of the half-width of the exact ones on average, against 0.05 short
with the earlier approximation. Those of `q` still fall short, by about
0.02 of the half-width on average (0.06 before): `q` enters the shape of a
galaxy together with its position angle, and near `q = 1` the posterior is
not close to a Gaussian in the cube. Neither the flags nor the precision
rule see such a shortfall. Near a bound the bootstrap now comes close to the
Monte Carlo error of the ends: on posteriors not used to build the method,
for ends within two half-widths of the 68 % interval from the bound, their
scatter over repeated draws was 1.10 times the estimate on average, against
1.36 times with the earlier approximation, so the ratios recorded under
`precision` for such ends are about 10 percent too small. The ends of the
position angle of a nearly round galaxy are not judged, so they can be
imprecise without a flag: read its ellipticity. For final results, run the
evidence mode.

A proposal trained on simulated galaxies, which the fast mode could use as
an option in place of the approximation found by its local searches, is in
development outside the package (see
[In development and planned](../index.md#in-development-and-planned)).

## The sampler

```yaml
fit:
  sampler:
    name: nautilus          # nautilus, dynesty or pocomc
    seed: 42                # makes the run reproducible; drawn when absent
    execution:
      processes: auto       # number of parallel processes
    init:                   # options of the sampler, with their native names
      n_live: 2000
      filepath: auto        # keep a checkpoint, so an interrupted fit resumes
    run:
      n_eff: 10000
```

| Sampler | What it is |
| --- | --- |
| `nautilus` (default) | [Nautilus](https://nautilus-sampler.readthedocs.io/), nested sampling boosted by neural networks |
| `dynesty` | [Dynesty](https://dynesty.readthedocs.io/), static or, with `mode: dynamic`, dynamic nested sampling |
| `pocomc` | [pocoMC](https://pocomc.readthedocs.io/), preconditioned Monte Carlo with normalizing flows |

The options under `init` and `run` are passed unchanged to the sampler, with
the names and defaults of its own documentation: for Nautilus, `n_live`
live points, 2000 by default, and `n_eff`, the effective number of
posterior samples at which it stops, 10000 by default. The one exception
is Nautilus's `discard_exploration`, which BayMorph sets to `true` unless
you declare it. BayMorph owns the likelihood, the priors and the
parameters, which cannot be overridden there, and `execution` owns the
parallel pool and the progress output: a configuration that sets one of
them under `init` or `run`, such as Nautilus's `pool` or Dynesty's
`print_progress`, is refused when it is validated, before the fit changes
any of its outputs. `processes: auto` uses the available processors minus
two, at most ten.

A Nautilus or Dynesty run that stops before its convergence target, for
example on Dynesty's `maxiter` or `maxcall`, ends with an error and saves
no result.

`seed` belongs to BayMorph, not to the sampler: an integer from 0 to
`2**32 - 1` that seeds Nautilus, Dynesty and pocoMC alike. Without it
BayMorph draws a seed for each fit. Either way the seed used is written in
`fit_summary.json` and `posterior.npz`, under `sampler`, with `seed_source:
configured` or `drawn`, so a fit can be run again with the same seed. With
Nautilus and Dynesty the seed repeats a fit only with the same number of
processes, because the way both draw their random numbers depends on the
size of the pool; `processes: auto` takes that number from the machine, and
the number used is written beside the seed, under
`sampler.execution.processes`. pocoMC repeats a seeded fit with any number
of processes. A fit that resumed a checkpoint records
`resumed_from_checkpoint: true`: its random state continued from the
checkpoint, and the seed alone does not repeat it. A declared seed is part
of the checkpoint signature, so a checkpoint resumes only with the same
seed; a drawn seed is not, so an interrupted fit without a seed still
resumes. Nautilus's `init.seed` and pocoMC's `init.random_state` are still
read as the seed when `seed` is absent, and declaring both is an error;
Dynesty's `init.rstate` is refused, and `seed` replaces it.

pocoMC accepts the `uniform`, `log_uniform`, `normal` and `beta` priors of
the sampled parameters; each is given to it as the SciPy distribution whose
quantile function is the transform of the prior.

All three samplers, in the evidence mode, return the same result: weighted
posterior samples and the Bayesian evidence. With pocoMC every weighted
particle is kept, without the trimming of the smallest weights that pocoMC
applies by default. The choice of sampler changes how the posterior is
computed, never the scientific problem.
[Nested Sampling](../theory/NESTED_SAMPLING.md) explains how they work.

### How long a fit takes

The cost grows with the number of pixels in the cutout and with the number
of parameters. On an Apple M2 Pro with ten processes, the simulated example
of the [Quick Start](QUICK_START.md) takes about a minute and a half, and a
single Sérsic fit of a 251 x 251 px cutout with an empirical PSF took about
four minutes with `n_live: 300`. A first look with fewer live points, or
with the [fast mode](#the-inference-mode), is a good way to check a
configuration before a full run.

## Comparing models

The evidence of each fit measures how well its model explains the image,
penalized by the volume of its prior. Two models fitted to the same
prepared image, with the same mask, PSF and noise model, can be compared by
the difference of their log-evidences, the logarithm of the Bayes factor.
With `fit.comparison.enabled: true`, which requires exactly
`fit.models: [single_sersic, double_sersic]`, BayMorph computes that Bayes
factor and writes it to `model_comparison/bayes_factor.json`; other models
are compared from the log-evidences of their fits. BayMorph ranks models;
it never picks one for you. [Bayesian Inference](../theory/BAYESIAN_INFERENCE.md#the-evidence-and-model-comparison)
explains how to read a Bayes factor.

The fast mode computes no evidence, so a configuration that sets both
`fit.mode: fast` and `fit.comparison.enabled: true` is refused, as is
`baymorph run --mode fast` on such a configuration. A posterior that
presses against a bound of its prior makes the evidence depend on where the
bound was put: the fit of one image run from a configuration checks for
it, as [Results](RESULTS.md#posteriors-against-a-prior-bound) explains.
