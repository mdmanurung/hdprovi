# Installation

hdprovi needs Python 3.12 or newer.
We recommend [uv][], which installs Python for you and keeps each project’s dependencies in their own virtual environment.

## Release

hdprovi is not on PyPI yet. Install the 4.1.0 release from its GitHub tag:

```bash
pip install git+https://github.com/mdmanurung/hdprovi.git@v4.1.0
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
  | `autotune` | hyperparameter search with {func}`hdprovi.run_autotune` (Ray Tune, hyperopt, scib-metrics through `scvi-tools[autotune]`, plus `muon` for `MuData` tuning) | `pip install "hdprovi[autotune] @ git+https://github.com/mdmanurung/hdprovi.git"` |
  | `plots`    | diagnostic and decontamination figures with {func}`hdprovi.diagnostics.plot_diagnostic_report` and {func}`hdprovi.diagnostics.plot_decontamination_diff` (`matplotlib`) | `pip install "hdprovi[plots] @ git+https://github.com/mdmanurung/hdprovi.git"`    |

With uv, add the extra in brackets: `uv add "hdprovi[autotune] @ git+https://github.com/mdmanurung/hdprovi.git"`.
On a shared machine, start Ray with a CPU cap first, for example `ray.init(num_cpus=4)`, and pass `ignore_reinit_error=True` to `run_autotune`. Left alone, Ray claims every CPU on the node and can stall at startup.

## PyTorch

hdprovi depends on scvi-tools, which pulls in PyTorch.
For a GPU or CPU-only build, install PyTorch first by following the [PyTorch install guide][pytorch].

## Time and memory

Single-seed end-to-end setup and training times (150 epochs, `n_epochs_kl_warmup=100`, `batch_size=256`, default `ambient_isotype` model) and peak allocated CUDA memory (`torch.cuda.max_memory_allocated()`) on one GPU (`experiments/figures/output/tables/fig3_scaling.tsv`):

| Cells | HDProVI (`ambient_isotype`) time | Peak GPU VRAM | `totalVI` time | `MrVI` time |
| --- | --- | --- | --- | --- |
| 5,000 | 12 s | 191 MiB (0.19 GiB) | 26 s | 24 s |
| 15,000 | 23 s | 404 MiB (0.39 GiB) | 70 s | 68 s |
| 30,000 | 52 s | 696 MiB (0.68 GiB) | 135 s | 136 s |
| 53,201 | 101 s | 1,115 MiB (1.09 GiB) | 239 s | 244 s |
| 100,000 *(resampled)* | 193 s | 1,903 MiB (1.86 GiB) | 441 s | 454 s |

These are subsets of the stained Mulè et al. (2022) PBMC cohort (`53,201` stained cells, 4,000 genes, and 87 proteins); the 100,000-cell point was resampled with replacement. Peak VRAM reflects `device_cache=True` (default), which caches dense training tensors on GPU when free memory allows (`device_cache=False` keeps them on host memory).

`get_feature_correlation_matrix()` needs far more memory than training. It stops above 4 GiB; pass a random subset of cells or raise `max_gb`.

[uv]: https://docs.astral.sh/uv/
[pytorch]: https://pytorch.org/get-started/locally/
