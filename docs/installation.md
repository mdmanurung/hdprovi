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

## Time and memory

Mean of three runs per size, with the default model and schedule (150 epochs). The GPU was one 24 GB slice of an NVIDIA RTX PRO 6000 Blackwell, with 4 CPU cores.

| Cells | Training | Protein decomposition | Differential expression | Peak GPU memory | Peak host memory |
| --- | --- | --- | --- | --- | --- |
| 5,000 | 13 s | 0.2 s | 1 s | 0.5 GiB | 2.8 GiB |
| 15,000 | 27 s | 0.6 s | 3 s | 0.5 GiB | 2.8 GiB |
| 50,000 | 95 s | 2 s | 10 s | 0.9 GiB | 3.3 GiB |
| 100,000 | 186 s | 4 s | 21 s | 1.6 GiB | 4.1 GiB |

These are subsets of one public blood data set with 4,000 genes and 87 proteins; the largest was resampled with repeated cells. `get_sample_divergence()` took 14 to 60 s and did not follow the number of cells. Figure: `experiments/2026-12-22-release-checks/fig_resources.png`.

`get_feature_correlation_matrix()` needs far more memory than training. It stops above 4 GiB; pass a random subset of cells or raise `max_gb`.

[uv]: https://docs.astral.sh/uv/
[pytorch]: https://pytorch.org/get-started/locally/
