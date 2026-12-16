# Installation

hdprovi needs Python 3.12 or newer.
We recommend [uv][], which installs Python for you and keeps each project’s dependencies in their own virtual environment.

## Release

hdprovi is not on PyPI yet. Install the 2.0.0 release from its GitHub tag:

```bash
pip install git+https://github.com/mdmanurung/hdprovi.git@v2.0.0
```

2.0.0 defaults to `protein_noise_model="ambient_isotype"` (1.0.0 defaulted to `"auto"`). Pass `protein_noise_model="totalvi"` if you do not have empty droplets or isotype controls.

## Development version

Install the latest development version from GitHub:

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add git+https://github.com/mdmanurung/hdprovi.git
```
::::

::::{tab-item} Pip
:sync: pip

```bash
pip install git+https://github.com/mdmanurung/hdprovi.git
```
::::
:::::

## Optional extras

  | Extra      | Adds                                                                                                                      | Install                                                                           |
  | ---------- | ------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
  | `autotune` | hyperparameter search with {func}`hdprovi.run_autotune` (Ray Tune, hyperopt, scib-metrics through `scvi-tools[autotune]`) | `pip install "hdprovi[autotune] @ git+https://github.com/mdmanurung/hdprovi.git"` |
  | `plots`    | diagnostic and decontamination figures with {func}`hdprovi.diagnostics.plot_diagnostic_report` and {func}`hdprovi.diagnostics.plot_decontamination_diff` (`matplotlib`) | `pip install "hdprovi[plots] @ git+https://github.com/mdmanurung/hdprovi.git"`    |

With uv, add the extra in brackets: `uv add "hdprovi[autotune] @ git+https://github.com/mdmanurung/hdprovi.git"`.
On a shared machine, start Ray with a CPU cap first, for example `ray.init(num_cpus=4)`, and pass `ignore_reinit_error=True` to `run_autotune`. Left alone, Ray claims every CPU on the node and can stall at startup.

## PyTorch

hdprovi depends on scvi-tools, which pulls in PyTorch.
For a GPU or CPU-only build, install PyTorch first by following the [PyTorch install guide][pytorch].

[uv]: https://docs.astral.sh/uv/
[pytorch]: https://pytorch.org/get-started/locally/
