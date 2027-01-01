# Installation

HDProVI requires **Python 3.12 or newer** and is installed directly from GitHub (not yet on PyPI). We recommend [uv][] for managing Python versions and environments.

:::::{tab-set}
::::{tab-item} uv
:sync: uv

```bash
# Release (v4.2.0)
uv add git+https://github.com/mdmanurung/hdprovi.git@v4.2.0

# Development (main)
uv add git+https://github.com/mdmanurung/hdprovi.git
```
::::

::::{tab-item} pip
:sync: pip

```bash
# Release (v4.2.0)
pip install git+https://github.com/mdmanurung/hdprovi.git@v4.2.0

# Development (main)
pip install git+https://github.com/mdmanurung/hdprovi.git
```
::::
:::::

```{note}
HDProVI defaults to `protein_noise_model="ambient_isotype"`, which requires both `ambient_profile` and `isotype_names`. Pass `protein_noise_model="totalvi"` if your dataset lacks empty droplets and isotype controls.
```

## Optional extras

| Extra | Adds | Install (`pip`; use `uv add` for `uv`) |
| --- | --- | --- |
| `autotune` | {func}`~hdprovi.run_autotune` (Ray Tune, hyperopt, `scib-metrics` via `scvi-tools[autotune]`, `muon`) | `pip install "hdprovi[autotune] @ git+https://github.com/mdmanurung/hdprovi.git"` |
| `plots` | Diagnostic and DRVI plots ({func}`~hdprovi.diagnostics.plot_diagnostic_report`, {func}`~hdprovi.diagnostics.plot_decontamination_diff`, {func}`~hdprovi.diagnostics.plot_latent_dimension_stats`; `matplotlib`) | `pip install "hdprovi[plots] @ git+https://github.com/mdmanurung/hdprovi.git"` |

```{warning}
On shared machines or HPC nodes, cap Ray CPUs (`ray.init(num_cpus=4, ignore_reinit_error=True)`) before calling {func}`~hdprovi.run_autotune`. Otherwise Ray claims every CPU on the node and can stall at startup (see [Hyperparameter tuning](guides/autotune.md)).
```

## PyTorch

HDProVI builds on `scvi-tools` and PyTorch. If you need a specific CUDA or CPU-only build, install PyTorch first via the [PyTorch install guide][pytorch].

## Hardware sizing

Under default settings (150 epochs, 100-epoch KL warm-up, `batch_size=256`, 4,000 HVGs, `ambient_isotype`), single-GPU training typically takes **10–25 s (<0.5 GiB VRAM)** for 5,000–15,000 cells and **1–3 min (~1–2 GiB VRAM)** for 50,000–100,000 cells.

By default, `device_cache=True` caches dense training tensors on CUDA; pass `device_cache=False` to keep them in host RAM on smaller GPUs.

```{note}
{meth}`~hdprovi.HDProVI.get_feature_correlation_matrix` requires more memory than training and stops above `4 GiB` by default; pass a random cell subset or raise `max_gb` on large cohorts.
```

## Next steps

- [Scope and limits](scope.md) — modeling assumptions, validated range, and alternative tools.
- [Quickstart](quickstart.md) — synthetic check and 10x 5k PBMC walkthrough.
- [Tutorials & guides](user_guide.md) — multi-donor denoising, RNA workflows, cohort DE, and query mapping.

[uv]: https://docs.astral.sh/uv/
[pytorch]: https://pytorch.org/get-started/locally/
