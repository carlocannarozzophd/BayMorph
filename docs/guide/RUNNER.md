# The Runner

`BayMorphRunner` runs a BayMorph analysis from its configuration. It is the
only object most analyses need.

## Run everything

```python
from baymorph import BayMorphRunner

runner = BayMorphRunner("configs/galaxy.yaml")
fit = runner.run(diagnostics=True)
```

`run()` executes the stages in order and returns the fit products, or, when
`fit.models` lists several models, a dictionary of them by model name;
`diagnostics=True` also writes the diagnostic figures. The
command line does the same, diagnostic figures included unless
`--no-diagnostics` is given; the PSF stage draws its own figures whenever it
builds a PSF (see [Plotting](PLOTTING.md#the-baymorph-style)):

```bash
baymorph run configs/galaxy.yaml
```

The fit runs in the inference mode of `fit.mode`: `evidence`, the default,
samples the posterior with a nested sampler and computes the evidence;
`fast` gives an approximate posterior without evidence (see
[Fitting](FITTING.md#the-inference-mode)). Neither `BayMorphRunner` nor
`run()` takes a mode. `baymorph run --mode fast` overrides `fit.mode` for
one run, and in Python `set_inference_mode` does the same for the runner,
before `run()` or `fit()`:

```python
runner = BayMorphRunner("configs/galaxy.yaml")
runner.set_inference_mode("fast")
fit = runner.run(diagnostics=True)
```

Both refuse the fast mode for a joint fit of several observations, and,
since it computes no evidence, when `fit.comparison` is enabled.
A fast fit that is unreliable is still written, marked so, and
`baymorph run` then ends with exit status 3 instead of 0: for that target,
run the evidence mode.

## Run one stage at a time

In a notebook it is often clearer to run the stages separately and look at
each product before going on:

```python
runner = BayMorphRunner("configs/galaxy.yaml")

image = runner.prepare_image()        # cutout, masks, sky and noise
runner.select_psf_candidates()        # stars for the empirical PSF
psf = runner.build_psf()              # the PSF kernel
fit = runner.fit()                    # the posterior
runner.diagnostics()                  # corner plot, residuals, profile
```

| Method | Returns | Guide page |
| --- | --- | --- |
| `simulate()` | the synthetic observation; only for a configuration with a `simulation` section, and before `prepare_image()` | [Simulated Images](SIMULATIONS.md) |
| `prepare_image()` | the prepared observation: cutout, masks, sky, noise | [Target and Cutout](IMAGE.md) |
| `select_psf_candidates()` | the list of selected stars | [Point-Spread Function](PSF.md) |
| `build_psf()` | the PSF kernel, a 2D array | [Point-Spread Function](PSF.md) |
| `fit()` | the fit products; a dictionary by model name for several models | [Fitting](FITTING.md), [Results](RESULTS.md) |
| `diagnostics()` | writes the figures enabled in the configuration | [Plotting](PLOTTING.md) |
| `corner()`, `residual_maps()`, `radial_profile()` | write one diagnostic figure each | [Plotting](PLOTTING.md) |

`select_psf_candidates()` and `build_psf()` apply only to an empirical PSF.
With an analytic PSF, such as `psf.type: gaussian`, skip them.

After a stage has run, its product is also available as an attribute:
`runner.image`, `runner.psf_candidates`, `runner.psf`, `runner.results` and,
for a simulation, `runner.simulation`. `runner.run_dir` is the directory of
the analysis, `outputs.root/object.name/`.

## Where files go

Every product of an analysis is written under `outputs.root/object.name/`.
When the configuration file lives in a directory called `configs/`, as in a
project created by `baymorph init`, the relative paths `data.image_path`,
`data.mask_path` and `outputs.root` are read relative to the project
directory, the parent of `configs/`, so the same configuration works from a
notebook in `notebooks/` and from a terminal in the project. The joint
configuration of several images, and that of each of them, follow the same
rule, and so does every function of `baymorph.pipeline` that takes the path of
a configuration. The files themselves are listed in
[Output Files](../reference/OUTPUT_FILES.md).

## Running again

The preparation and PSF stages can be run again at no cost: when the
products of the same configuration already exist and still match their
inputs, the runner loads them and says so instead of rebuilding them; when
they no longer match, it stops with an error rather than use them. An
interrupted analysis therefore continues by running it again. So does that of
a simulated galaxy: a saved simulation is kept when its configuration, which
needs a `simulation.seed`, makes the same image again, pixel by pixel. A
preparation that records another version of the identity of the prepared
products is refused too, with an error that names both versions: a release
raises that version when its preparation makes other products from the
same inputs, and every preparation made by 0.7.0 or earlier records an
earlier one. Prepare the image again under a new `object.name`, or with
`outputs.overwrite: true`, which keeps the measured sky correlation (see
below).

A finished fit is never overwritten by accident. With
`outputs.overwrite: false`, the default, `fit()` reloads the finished fit of
a model made with the same configuration and the same BayMorph code and
libraries, which its `COMPLETE.json` records, instead of fitting it again,
says so, and goes on with the models not yet fitted: an interrupted run of
several models continues where it stopped. It raises `FileExistsError`
when the finished fit was made with another configuration, before the
preparation or the PSF was built again with another result, with other
BayMorph source code, or with other versions of Python, NumPy, SciPy,
Astropy or Photutils, or when its `COMPLETE.json` was written by an
earlier BayMorph, which did not record them. The configuration it compares
leaves out what cannot change the fit: `fit.models`, `fit.comparison`,
`diagnostics`, `outputs.overwrite`, the `progress` flags of
`fit.sampler.execution` and `fit.fast.execution`, and the priors of the
other models (see
[What a change invalidates](../reference/CONFIGURATION.md#what-a-change-invalidates)).
A fit made under `outputs.overwrite: true` is therefore reloaded by a later
run under `false`, and so is a fit whose figures are asked in another
format. To fit again, set
`outputs.overwrite: true`, or, better, give the analysis a new
`object.name`, so that the earlier results stay as they are. A joint fit of
several images is never reloaded: with `outputs.overwrite: false` it stops
with `FileExistsError` whenever its `COMPLETE.json` exists.

A fit interrupted before it finished resumes from its checkpoint with
Nautilus: set `fit.sampler.init.filepath: auto`. A checkpoint made with
different data, priors or sampler settings is refused rather than resumed.
Three settings may change, because the result does not depend on them:
`fit.sampler.execution.progress`, `fit.sampler.init.resume` and the path of
the checkpoint, so an interrupted fit goes on after its `outputs.root` was
moved, while the image stays where it is. A finished fit does not: its
`COMPLETE.json` covers `outputs.root`, and under another one the run stops with
`FileExistsError`. The number of processes may not change, because a seed
repeats a Nautilus fit only with the same number. The other samplers, and the
fast mode, start again from the beginning. A configuration that sets pocoMC's
`fit.sampler.run.resume_state_path` is refused: a state that pocoMC saves does
not say with which data and priors it was made.

`outputs.overwrite: true` rebuilds the preparation and the PSF, but not the
measured sky correlation of the noise model, `correlated_gaussian_noise.npz`,
nor its nearest-neighbour factorizations, in `correlated_gaussian_vecchia/`,
both in `image_preparation/`: they are immutable. While the rebuilt
preparation is the same, they are used as before; when it changed, `fit()`
stops before writing anything and names them. Write the analysis under a new
`object.name`, or delete both to build them from the new preparation.

`outputs.overwrite: true` does not remove a checkpoint. When the model was
fitted with a checkpoint, an unchanged configuration resumes the checkpoint
of the earlier fit instead of starting anew, and a changed one, such as a
wider prior, is refused, as is an existing Nautilus checkpoint with
`fit.sampler.init.resume: false`. To fit the changed problem, give the
analysis a new `object.name`, or delete the checkpoint and its `.target.json`
signature, both in the directory of the model fit. A joint fit keeps its
checkpoint in the fit directory of the joint analysis, so there the new name
is the `outputs.analysis_name` of the joint configuration.

A fit of one observation stopped before its sampling starts, by its priors,
its inputs or its checkpoint, leaves the earlier products of the model as
they were: the completion marker `COMPLETE.json` and the
`config_resolved.yaml` of the model are replaced only once every check has
passed. At that point the diagnostic figures of the earlier fit of the model,
`corner`, `data_model_residual` and `radial_profile` in any format, are
removed too, since they were drawn from the posterior that the new fit
replaces; `diagnostics=True`, `runner.diagnostics()` or `baymorph run` draws
those of the new fit. A joint fit stopped before its sampling starts keeps
the `COMPLETE.json` and the figures of its earlier fit in the same way,
removing them only once every check has passed; to fit a changed joint
problem anew, write it under a new `outputs.analysis_name`.

!!! note "Changing the configuration"

    The image, the cutout, the masks, the PSF and the priors define the
    scientific problem. When you change one of them, write the analysis
    under a new `object.name`: products made with the old settings are then
    kept, and never mixed with the new ones.

## Quiet mode

The runner prints one line per completed stage. To silence it:

```python
runner = BayMorphRunner("configs/galaxy.yaml", verbose=False)
```

A configuration can also be passed as a Python dictionary instead of a path.
