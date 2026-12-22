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
prior is uniform, so it respects any prior you declare. It looks for the
best solution with many climbs from different starting points, until enough
of them agree (see [the search](#the-search-of-the-fast-mode)), takes the
curvature there, draws from that approximation and reweights every draw with
the exact likelihood. Every position angle, of a galaxy or of one of its
components, has period `pi`, and so has the phase of the spiral arms of
`bulge_disk_spiral`. Such a parameter with a uniform prior over its whole
period, `-pi/2` to `pi/2` for a position angle and `0` to `pi` for the
phase, is treated as an angle: the cut of the period is moved half a period
away from the first mode found, so the posterior of a galaxy whose
orientation lies near the ends of the interval is not split in two. The
weights are smoothed with Pareto-smoothed importance sampling, whose shape
parameter `k` measures how good the approximation is: below 0.5 it is good,
above 0.7 it is not to be trusted.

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
68 % and 95 % intervals of every parameter, a periodic position angle on
the branch of its posterior. The fit is precise when 1.25 times the error of
each end is at most 0.10 of the half-width of its interval.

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
modes or a fallback curvature, are never drawn again, and neither are those
of a search that is not sure or that saw a better point than its modes.
Flagged first draws are drawn again only inside the domain in which drawing
again was developed and scored offline against the evidence mode on simulated
galaxies; it is not yet validated on fresh galaxies. That domain is the model
`single_sersic`, an image of at most 401 pixels a side, and first draws
that put the median of `n` at 5 or more, or the median of `q` at 0.85 or
more. Outside it, every other model included, a fit with flagged first
draws is unreliable and flagged `outside_extension_domain`. The rule bounds how much the ends would move with other draws,
not how far they lie from the exact ones: a bias of the approximation is
outside it (see the known limits below). The diagnostics of the result
record the ratio of each end under `precision`, the number of draws of the
returned run as `draws_total`, the domain under `extension_domain` when it
was judged, and, when the draws were made again, the reason and the first
run under `extension`.

A fast fit is written to `fits/<model>/fast/`, so it never replaces an
evidence fit of the same model. It writes whether its approximation is
reliable, in `fit_summary.txt` and in the `inference` entry of
`fit_summary.json`, with its flags:

| Flag | Meaning |
| --- | --- |
| `pareto_k_above_0.7` | the importance weights of the returned draws have a heavy tail: the approximation is unreliable |
| `effective_sample_size_at_most_100` | nearly all the weight of the returned draws lies on a few of them |
| `several_modes` | more than one mode of non-negligible mass was found: the share of the posterior in each may be wrong |
| `search_not_sure` | the climbs ended before enough of them agreed on the best solution: a better one may exist (see [below](#the-search-of-the-fast-mode)) |
| `better_point_than_modes` | a point evaluated in the search or among the draws is better than the modes kept by more than 0.5 in the logarithm of the posterior: a better solution exists |
| `adapted_from_few_draws` | the approximation was adapted to its first draws, whose Pareto shape exceeded 0.5, when they were worth fewer than 10 effective draws per parameter: the returned draws can miss a part of the posterior |
| `interval_ends_imprecise` | the ends of the credible intervals of the returned draws are imprecise |
| `outside_extension_domain` | the first draws were flagged, and the fit lies outside the domain in which drawing again was developed and scored |
| `hessian_not_positive_definite` | the curvature at a mode is not that of a maximum |
| `optimizer_not_converged` | no climb converged: the modes are where the climbs stopped, and the search is not sure either |
| `hessian_outside_support` | the curvature at a mode could not be measured inside the posterior support, so its approximation is a fallback |

Every flag but `hessian_not_positive_definite` and `optimizer_not_converged`
makes the fit unreliable: for that target, run the evidence mode, or, when
`search_not_sure` is its only flag, run the fast mode again with a larger
`starts`, a multiple of 8, and the same `seed`, never with one seed after
another until a fit says that it is sure (see [the
search](#the-search-of-the-fast-mode)). A mode whose curvature is a fallback
raises `hessian_outside_support` even when it is then dropped for its small
mass. A maximum at the edge of the logit coordinates, where the cube
coordinate rounds to a bound in double precision, is set aside before its
curvature is measured, and the climbs that ended there are counted in the
diagnostics of the result as `starts_parked`; when it is better than the modes
kept by more than 0.5 in the logarithm of the posterior, the fit is flagged
`better_point_than_modes`. When every maximum lies there, the best is kept
with a fallback curvature and flagged `hessian_outside_support`. The
finite-difference steps of the curvature are at most 3 in the logit
coordinates, so none leaves the range that double precision represents; the
steps this cap shortens are counted as `hessian_steps_capped`. A fit with both
counts at 0 is computed exactly as without these two rules. An unreliable fit
is still written, but it is marked so: `baymorph run` then ends with exit
status 3, and `load_real_fit_products` (from `baymorph.pipeline`) refuses to
read it unless you pass `allow_unreliable=True`. The fast mode has been
validated on single-component models such as `single_sersic`; for models with
several components, check its result with the evidence mode. It computes no
evidence, so it refuses `fit.comparison`, and it is not yet available for the
joint fit of several observations.

The fast mode has known limits. On simulated single-Sérsic galaxies its
medians agree with those of the evidence mode to 0.1 posterior standard
deviations or better on average, and its interval widths to better than 7
percent in median. Both were measured with the search of the releases before
0.8.0; on six simulated single-Sérsic galaxies the present one gave the same
posterior to 0.001 standard deviations. On a strongly curved posterior its
intervals can come out too narrow without a flag. A better solution that few
climbs would find can be missed without a flag, with the chances given
[below](#the-search-of-the-fast-mode). Its flags judge how well it
approximates the posterior of the problem it is given, not the problem itself:
a fit biased by a cutout too small for its galaxy can be called reliable, and
the evidence mode, which samples the same posterior, does not remove such a
bias (see [The stages of the new
preparation](../reference/API.md#the-stages-of-the-new-preparation)). Near a
prior bound where the posterior is skewed, such as `n = 6`, the end of an
interval on the side of the bound can stop short of the exact one: on
simulated posteriors near the bound of `n`, the ends of the 68 % and 95 %
intervals on that side fell short by 0.03 to 0.05 of the half-width on
average, and neither the flags nor the precision rule see it. There the
bootstrap also understates the Monte Carlo error of the ends on the side of
the bound, so the ratios recorded under `precision` for them are too small: in
tests on simulated posteriors shaped like single-Sérsic fits, for ends within
two half-widths of the 68 % interval from the bound, their scatter over
repeated draws was on average about 1.2 times the estimate, and up to about
1.35 times closest to the bound. The fits that the rule accepted still met its
tolerance there: with other draws, the root-mean-square movement of their ends
was at most about 0.07 of the half-width. For final results, run the evidence
mode.

A proposal trained on simulated galaxies, which the fast mode could use as
an option in place of the approximation found by its search, is in
development outside the package (see
[In development and planned](../index.md#in-development-and-planned)).

### The search of the fast mode

The posterior of a model with several components often has more than one
maximum: the bulge can take the place of the disc, or a component can settle
on the light of another. A search that stops on a lower maximum returns a
wrong galaxy. The fast mode therefore makes many climbs, each from its own
starting point up to a maximum, and stops when enough of them agree.

The climbs come in rounds of 8. For the ten models of BayMorph, 4 of them
start from the image: the centre is read from the light of the target, the
sizes, the axis ratios and the angles of the components are drawn around the
values read there, the fluxes and the background are solved for, and the
other parameters come from the prior. The other 4 start from the prior: 2 from
one random point each, whatever its height, and 2 from the best of their own
128 random points. A narrow maximum is easily missed by starts that are all
chosen for their height. For a problem that proposes no starts of its own, such
as a model without declared components, all 8 start from the prior, 4 from one
random point each and 4 from the best of their own 64. The starting points say
only where a climb begins: the priors, the likelihood and the posterior do not
depend on them.

Where a climb stops, each of its angles is turned by a quarter, a half and
three quarters of its period. If one of these points is higher, the climb had
stopped on a saddle and not on a maximum, and it goes on from there.

Once 24 climbs converged, every different maximum that they found is
challenged once, the best first and then the others from the highest, at most 8
in one search: one climb starts from the same solution with the places of two of
its components exchanged, the best pair when there are more, and one from the
same solution with its faintest component drawn again, the best of 62 new
shapes. An end higher than the best maximum takes its place and is challenged
in its turn. When the climbs reach their largest number before 24 converged,
only the best maximum is challenged. A model with one component has nothing to
exchange, so its best maximum has no climb to pass; a point source has no size,
so with it only the second climb is made.

The search is sure when all of these hold:

- at least 24 climbs converged on a maximum;
- at least 4 of them ended on the best one, or on one whose challenge led to
  it;
- the best one was challenged and nothing higher was found;
- no point evaluated anywhere is better than the best maximum by more than
  0.5 in the logarithm of the posterior. Climbs that ended on the same maximum
  differed by 0.051 at most, over 543 pairs.

When the best point evaluated stands above the best maximum by more than 0.1,
one climb starts from it before the rule is asked. This climb and those of the
challenges are not counted among the 24, and neither is a climb that did not
converge; one that stopped above the best maximum is taken up again, up to 3
times. The search stops as soon as it is sure, or after
`starts` climbs, 64 by default. When it stops without being sure, the fit is
unreliable, with the flag `search_not_sure`. With a `starts` below 24 it can
never be sure: such a fit warns when it begins, and is always flagged. The
numbers are the same for every model, and the result does not depend on the
number of processes. A second solution of comparable weight, such as the same
galaxy with the labels of two components exchanged, still makes the fit
unreliable, with the flag `several_modes`.

Sure is evidence, not proof. A better solution that one climb in five would
find is missed by 24 climbs once in 200 searches, one that one climb in ten
would find once in 12, one that one climb in twenty would find three times in
ten, and one that almost no climb finds is missed without a sign. These are
shares of all the searches on such a galaxy. Among the searches that say sure
the share of wrong ones can be larger: on a galaxy whose best solution one climb
in twenty would find, almost half of the searches that say sure are wrong.

These chances are those of independent climbs that converge. The starts read
from the image share what they read, so a better solution that the image does
not suggest is left to the climbs from the prior, 12 of the 24: it is missed in
7, 28 and 54 % of the searches when one in five, one in ten and one in twenty of
those climbs would find it. How far the climbs from the 4 starts of one round
depend on each other is not measured on images. When `hits` equals
`hits_credited` in the diagnostics, no climb reached the kept solution by
itself: the challenge alone found it, and a better one may be as hard to reach.

The chances hold for one search, also when it goes on to a larger `starts` with
the same `seed`, because its first climbs are then the same ones. They do not
hold when new seeds are tried until one search says sure: a best solution that
one climb in twenty would find is then missed in up to 45 % of the cases, not
in 29 %.

How often a sure search is wrong was measured once, with criteria written
before the first run, on 37 simulated galaxies that had no part in the
development: 81 px wide, made with six of the built-in models of several
components, and each fitted with the model that made it. Every search was sure
and none was wrong: the best draw of every fit came within 1.5, in the logarithm
of the likelihood, of the maximum reached from the true parameters. No failure
in 37 still allows 7.8 % of failures (95 %) on galaxies of this kind, and says
nothing of galaxies that the model does not describe. A right solution is not
yet a reliable fit: 28 of the 37 fits were unreliable, 23 because their draws
failed a check and 5 only because they had two solutions of comparable weight.

In another test a sure search was wrong. On a simulated galaxy with four clumps,
which `bulge_disk` does not describe, 6 of 216 climbs, over four seeds, found the
best solution. With one of the seeds all 24 climbs ended on another one, lower
by 15.6 in the logarithm of the posterior: the search said sure and the fit was
called reliable, with a bulge of 5.7 px for 1.1.

The best solution of a model that does not describe the galaxy may not be the
galaxy. On a simulated galaxy with a bulge, a disc and a ring, the best
`bulge_disk` solution gave the light of the disc and of the ring to the
"bulge" and that of the bulge to the "disc"; the sensible solution was lower
by 2025 in the logarithm of the posterior. A more complete search finds such
a solution more often, not less often, and no flag tells it. What tells it is
the reduced chi-square, 2.1 there instead of about 1: look at it and at the
residuals before you read the parameters, and compare models with the
evidence mode.

The diagnostics of the result record the search under `search`:

| Key | Content |
| --- | --- |
| `climbs`, `ceiling`, `converged` | the climbs made without those of the challenges, the largest number allowed, and those that converged |
| `converged_data`, `converged_prior` | the converged climbs that started from the image, and those that started from the prior |
| `hits`, `hits_credited` | the converged climbs that led to the best maximum, and those among them that ended on another one, whose challenge led to it |
| `modes` | the number of different maxima found |
| `rounds`, `challenges`, `challenges_gained`, `maxima_not_challenged` | the rounds made, the challenges, those that found a higher maximum, and the different maxima that were not challenged |
| `sure`, `reason` | whether the search is sure, and why, in words |
| `missed_share` | the share of climbs that the best solution, if it was missed, may still have (95 %): `1 - 0.05**(1 / converged)`, 0.12 for 24 climbs. For a solution that only the climbs from the prior find, `converged_prior` takes the place of `converged`: 0.22 for 12. It says nothing of several missed solutions together |
| `kept_log_posterior`, `best_point` | the logarithm of the posterior at the best maximum, and the best point evaluated, with its excess over the modes kept and the margin of 0.5 |
| `ends`, `method` | one entry for every climb, those that are not counted included: its round, whether it started from the image (`data`), the prior (`prior`), a challenge (`challenge`) or the best point evaluated (`best_point`), the logarithm of the posterior and the maximum where it ended, whether it converged, its iterations and its evaluations; and the kind of climb |

The diagnostics count the evaluations of the likelihood in `evaluations` and
`calls`. Under `scan` they include the renders that choose the starts read from
the image, 64 for a round, and those that prepare a challenge, about 65 for
each. The approximate renders of the derivatives are not counted.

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
