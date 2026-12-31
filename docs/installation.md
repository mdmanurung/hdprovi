# Installation

HDProVI requires **Python 3.12 or newer**. We recommend [uv][], which manages Python versions and isolates each project's dependencies cleanly.

## Release version

HDProVI is not on PyPI yet. Install the `v4.1.0` release directly from its GitHub tag:

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add git+https://github.com/mdmanurung/hdprovi.git@v4.1.0
```
::::

::::{tab-item} pip
:sync: pip

```bash
pip install git+https://github.com/mdmanurung/hdprovi.git@v4.1.0
```
::::
:::::

```{note}
Since v2.0.0, HDProVI defaults to `protein_noise_model="ambient_isotype"` (which requires `ambient_profile` and `isotype_names`). Pass `protein_noise_model="totalvi"` if your dataset lacks empty droplets and isotype controls.
```

## Development version

To install the latest development commit from `main`:

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add git+https://github.com/mdmanurung/hdprovi.git
```
::::

::::{tab-item} pip
:sync: pip

```bash
pip install git+https://github.com/mdmanurung/hdprovi.git
```
::::
:::::

## Optional extras

Install optional extras when you need Ray Tune hyperparameter search or built-in diagnostic plots:

| Extra | Adds | Install (`pip` / `uv`) |
| --- | --- | --- |
| `autotune` | Hyperparameter search with {func}`~hdprovi.run_autotune` (Ray Tune, hyperopt, `scib-metrics` via `scvi-tools[autotune]`, plus `muon` for `MuData`) | `pip install "hdprovi[autotune] @ git+https://github.com/mdmanurung/hdprovi.git"` |
| `plots` | Diagnostic and decontamination figures with {func}`~hdprovi.diagnostics.plot_diagnostic_report` and {func}`~hdprovi.diagnostics.plot_decontamination_diff` (`matplotlib`) | `pip install "hdprovi[plots] @ git+https://github.com/mdmanurung/hdprovi.git"` |

With `uv`, pass the extra in brackets (for example, `uv add "hdprovi[autotune] @ git+https://github.com/mdmanurung/hdprovi.git"`).

```{warning}
On shared machines or HPC compute nodes, initialize Ray with an explicit CPU cap (`ray.init(num_cpus=4, ignore_reinit_error=True)`) before calling {func}`~hdprovi.run_autotune`. Otherwise Ray attempts to claim every CPU on the node and can stall at startup (see [Hyperparameter tuning](guides/autotune.md)).
```

## PyTorch

HDProVI builds on `scvi-tools`, which depends on PyTorch. If you need a specific CUDA or CPU-only build, install PyTorch first following the [PyTorch install guide][pytorch].

## Time and memory

The table below reports single-seed setup and training times alongside peak allocated CUDA VRAM (`torch.cuda.max_memory_allocated()`) on one GPU under default settings (150 epochs, 100-epoch KL warm-up, `batch_size=256`, `protein_noise_model="ambient_isotype"`, benchmarked on subsets of the 53,201 stained Mulè PBMCs with 4,000 genes and 87 proteins; `experiments/figures/output/tables/fig3_scaling.tsv`):

| Cells | HDProVI (`ambient_isotype`) time | Peak GPU VRAM | `totalVI` time | `MrVI` time |
| --- | --- | --- | --- | --- |
| 5,000 | 12 s | 191 MiB (0.19 GiB) | 26 s | 24 s |
| 15,000 | 23 s | 404 MiB (0.39 GiB) | 70 s | 68 s |
| 30,000 | 52 s | 696 MiB (0.68 GiB) | 135 s | 136 s |
| 53,201 | 101 s | 1,115 MiB (1.09 GiB) | 239 s | 244 s |
| 100,000 *(resampled)* | 193 s | 1,903 MiB (1.86 GiB) | 441 s | 454 s |

The 100,000-cell row was resampled with replacement. Peak VRAM reflects `device_cache=True` (default), which caches dense training tensors on CUDA when free memory allows (`device_cache=False` keeps them in host RAM).

```{note}
{meth}`~hdprovi.HDProVI.get_feature_correlation_matrix` requires significantly more memory than training and stops by default above `4 GiB`; pass a random cell subset or raise `max_gb` when running on large cohorts.
```

## Next steps

- **[Scope and limits](scope.md):** Check assumptions, tested dataset ranges, and where other tools fit better.
- **[Quickstart](quickstart.md):** Run a synthetic sanity check or fit your first 10x PBMC CITE-seq dataset.
- **[Tutorials & guides](user_guide.md):** Jump directly to multi-donor denoising, RNA workflows, cohort DE, or query mapping.

[uv]: https://docs.astral.sh/uv/
[pytorch]: https://pytorch.org/get-started/locally/
