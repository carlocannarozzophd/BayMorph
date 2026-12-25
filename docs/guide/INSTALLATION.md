# Installation

## Requirements

BayMorph requires Python 3.11 or later. Installing the package also installs
its scientific and inference dependencies: NumPy, SciPy, Astropy 8.0.3 or
later, Photutils 3.0 or later but earlier than 4.0, scikit-image,
Matplotlib, PyYAML, and the three supported inference backends, Nautilus
(the default), Dynesty and pocoMC, with h5py, multiprocess and
threadpoolctl. pocoMC requires PyTorch, which pip installs with it.

BayMorph typesets its figures with LaTeX: the `latex` and `dvipng` programs
of a TeX distribution must be on the `PATH`. Without them, drawing a figure
stops with an error that names the environment variable
`BAYMORPH_USETEX=0`; set it to draw the figures with Matplotlib's own
Computer Modern fonts instead:

```bash
export BAYMORPH_USETEX=0
```

Matplotlib 3.11.0 drops the minus sign from text typeset with LaTeX in PDF
figures, so a negative tick label would read as positive. BayMorph requires
another release, and refuses to typeset with LaTeX under 3.11.0; in an
environment that holds it, upgrade Matplotlib
(`python -m pip install --upgrade matplotlib`) or set `BAYMORPH_USETEX=0`.

`baymorph run` draws the diagnostics of the fit, as in the packaged
example, unless given `--no-diagnostics`, and the figures of every
empirical PSF it builds; `baymorph config --advise` draws those of the
empirical PSF it builds.
[The BayMorph style](PLOTTING.md#the-baymorph-style) describes the
typesetting.

Before macOS 15 the parallel processes of a fit can crash, and the fit then
stops with an error, because the linear algebra of the system does not let
BayMorph set its threads. A warning asks to run
`export VECLIB_MAXIMUM_THREADS=1` in the terminal before starting Python. From
macOS 15 there is nothing to set.

## Install the package

BayMorph is not on PyPI: install it from its GitHub repository. A dedicated
environment is recommended:

```bash
conda create -n baymorph -c conda-forge python=3.11 -y
conda activate baymorph

python -m pip install --upgrade pip
python -m pip install "git+https://github.com/carlocannarozzophd/BayMorph.git@main"
```

On Linux, pip may install the CUDA build of PyTorch, which takes several
gigabytes; to avoid it, install the CPU build in the new environment before
BayMorph:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Verify the installation:

```bash
baymorph --version
baymorph --help
```

## Optional extras

| Extra | Installs | Use |
| --- | --- | --- |
| `interactive` | anywidget, IPython, ipywidgets, Plotly | interactive tools in notebooks, such as clicking on the target |
| `dev` | pytest, Jupyter, ipykernel, Black, Ruff, scikit-learn, build, Twine | development and tests |

```bash
python -m pip install "baymorph[interactive] @ git+https://github.com/carlocannarozzophd/BayMorph.git@main"
```

The [tutorial notebooks](TUTORIALS.md) also need Jupyter, for example
`python -m pip install jupyterlab`.

## Install from a clone

To install BayMorph from a clone of the repository, with the development
tools:

```bash
git clone https://github.com/carlocannarozzophd/BayMorph.git
cd BayMorph
python -m pip install -e ".[dev]"
```

## Data

BayMorph distributes no observational data: you supply your own FITS images
and choose where BayMorph writes its results. The packaged example simulates
its own image.
