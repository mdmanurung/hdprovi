# Installation

HDProVI requires **Python 3.12 or newer**. We recommend [uv][], which manages Python versions and isolates project dependencies.

## Release version

HDProVI is not on PyPI yet. Install the `v4.2.0` release directly from its GitHub tag:

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
uv add git+https://github.com/mdmanurung/hdprovi.git@v4.2.0
```
::::

::::{tab-item} pip
:sync: pip

```bash
pip install git+https://github.com/mdmanurung/hdprovi.git@v4.2.0
```
::::
:::::

```{note}
Since v2.0.0, HDProVI defaults to `protein_noise_model="ambient_isotype"`, which requires both `ambient_profile` and `isotype_names`. Pass `protein_noise_model="totalvi"` if your dataset lacks empty droplets and isotype controls.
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
| `plots` | Diagnostic, decontamination, and DRVI split-activity figures with {func}`~hdprovi.diagnostics.plot_diagnostic_report`, {func}`~hdprovi.diagnostics.plot_decontamination_diff`, and {func}`~hdprovi.diagnostics.plot_latent_dimension_stats` (`matplotlib`) | `pip install "hdprovi[plots] @ git+https://github.com/mdmanurung/hdprovi.git"` |

With `uv`, specify the extra in brackets, for example: `uv add "hdprovi[autotune] @ git+https://github.com/mdmanurung/hdprovi.git"`.

```{warning}
On shared machines or HPC compute nodes, initialize Ray with an explicit CPU cap (`ray.init(num_cpus=4, ignore_reinit_error=True)`) before calling {func}`~hdprovi.run_autotune`. Otherwise, Ray attempts to claim every CPU on the node and can stall at startup (see [Hyperparameter tuning](guides/autotune.md)).
```

## PyTorch

HDProVI builds on `scvi-tools`, which depends on PyTorch. If you need a specific CUDA or CPU-only build, install PyTorch first following the [PyTorch install guide][pytorch].

## Time and memory

Under default settings (150 epochs, 100-epoch KL warm-up, `batch_size=256`, 4,000 highly variable genes, `protein_noise_model="ambient_isotype"`), single-GPU training typically takes **10–25 seconds (< 0.5 GiB VRAM)** for 5,000–15,000 cells and **1–3 minutes (~1–2 GiB VRAM)** for 50,000–100,000 cells.

By default, `device_cache=True` caches dense training and validation tensors on CUDA when free GPU memory allows; pass `device_cache=False` to keep them in host RAM on smaller GPUs.

```{note}
{meth}`~hdprovi.HDProVI.get_feature_correlation_matrix` requires substantially more memory than training and stops by default above `4 GiB`; pass a random cell subset or raise `max_gb` on large cohorts.
```

## Next steps

- **[Scope and limits](scope.md):** Check modeling assumptions, empirical limits, and when to choose another tool.
- **[Quickstart](quickstart.md):** Run a synthetic sanity check or fit your first 10x PBMC CITE-seq dataset.
- **[Tutorials & guides](user_guide.md):** Jump directly to multi-donor denoising, RNA workflows, cohort DE, or query mapping.

[uv]: https://docs.astral.sh/uv/
[pytorch]: https://pytorch.org/get-started/locally/
