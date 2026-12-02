# Installation

hdprovi needs Python 3.12 or newer.
We recommend [uv][], which installs Python for you and keeps each project’s dependencies in their own virtual environment.

## Release

Install the release from PyPI with `uv add hdprovi` or `pip install hdprovi`.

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

  | Extra      | Adds                                                                                                                        | Install                                                                               |
  | ---------- | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
  | `autotune` | hyperparameter search with {func}`hdprovi.run_autotune` (Ray Tune, hyperopt, scib-metrics through `scvi-tools[autotune]`) | `pip install "hdprovi[autotune] @ git+https://github.com/mdmanurung/hdprovi.git"` |
  | `lamin`    | [lamindb][] support                                                                                                         | `pip install "hdprovi[lamin] @ git+https://github.com/mdmanurung/hdprovi.git"`    |

With uv, add the extra in brackets: `uv add "hdprovi[autotune] @ git+https://github.com/mdmanurung/hdprovi.git"`.
On a shared machine, start Ray with a CPU cap first, for example `ray.init(num_cpus=4)`, and pass `ignore_reinit_error=True` to `run_autotune`. Left alone, Ray claims every CPU on the node and can stall at startup.

## PyTorch

hdprovi depends on scvi-tools, which pulls in PyTorch.
For a GPU or CPU-only build, install PyTorch first by following the [PyTorch install guide][pytorch].

To work on hdprovi itself, see {doc}`contributing`.

[uv]: https://docs.astral.sh/uv/
[lamindb]: https://docs.lamin.ai/
[pytorch]: https://pytorch.org/get-started/locally/
