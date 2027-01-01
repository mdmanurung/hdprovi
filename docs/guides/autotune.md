# Hyperparameter tuning

Tune HDProVI hyperparameters (`n_latent`, `n_latent_u`, learning rate, batch size) with {func}`~hdprovi.run_autotune` and Ray Tune. `run_autotune()` automatically forwards `protein_noise_model`, `ambient_profile`, `rna_ambient_profile`, `isotype_names`, and `measured_proteins_by_sample` to every worker for both `AnnData` and `MuData` inputs.

## Prerequisites and Ray setup

Install the optional `autotune` extra ([Installation](../installation.md)) and register your data with `HDProVI.setup_anndata()` (or `HDProVI.setup_mudata()`):

```python
import ray
from ray import tune
from hdprovi import HDProVI, run_autotune

HDProVI.setup_anndata(
    adata, layer="counts", protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch",
)
```

```{warning}
On shared workstations or HPC nodes, initialize Ray with an explicit CPU cap (`ray.init(num_cpus=..., ignore_reinit_error=True, include_dashboard=False)`) before calling `run_autotune()`; otherwise Ray may claim all cores on the node and stall at startup.
```

## Tunable parameters

Core protein-noise and regularization constants are locked internally; focus sweeps on the public parameters below:

| Parameter | Default | Role |
| --- | --- | --- |
| `n_latent`, `n_latent_u`, `n_latent_sample` | `30`, `10`, `16` | Dimensions of `z`, `u`, and sample embedding |
| `max_epochs`, `n_epochs_kl_warmup` | `150`, `100` | Training epochs and linear KL warm-up |
| `batch_size`, `lr` | `256`, `2e-3` | Minibatch size and Adam learning rate |

## Running a sweep and inspecting results

```python
ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
try:
    experiment = run_autotune(
        adata,
        metrics="elbo_validation", mode="min", num_samples=4,
        search_space={
            "model_params": {"sample_key": "donor", "n_latent": tune.choice([16, 30]), "n_latent_u": tune.choice([8, 10])},
            "train_params": {"max_epochs": 150, "batch_size": 128},
        },
        protein_noise_model="ambient_isotype", ambient_profile=ambient,
        isotype_names=isotype_names, rna_ambient_profile=rna_ambient,  # optional
        measured_proteins_by_sample=measured_by_donor,  # optional
        resources={"cpu": 2, "gpu": 0}, ignore_reinit_error=True,
    )
finally:
    ray.shutdown()
```

```python
results_df = experiment.result_grid.get_dataframe()
cols = [
    "elbo_validation", "residual_active_units_validation", "residual_share_validation",
    "config/model_params/n_latent", "config/model_params/n_latent_u",
]
print(results_df[[c for c in cols if c in results_df.columns]].sort_values("elbo_validation"))
best = experiment.result_grid.get_best_result(metric="elbo_validation", mode="min")
best_model_params = best.config["model_params"]
```

Reject low-ELBO trials whose `residual_active_units_validation` drops to `0` or whose `residual_share_validation` collapses near zero, which indicates that donor variation was discarded from `z`.

## Collapse monitoring and ASHA safeguards

- **Automatic collapse tracking:** When `metrics` targets validation or training (`"elbo_validation"`, `"validation_loss"`, etc.), `run_autotune()` automatically logs `residual_active_units_<stage>` and `residual_share_<stage>`.
- **ASHA KL warm-up grace period:** Under `scheduler="asha"`, omitting `grace_period` in `scheduler_kwargs` warns and aligns `grace_period` and `max_t` to `n_epochs_kl_warmup` so trials are not pruned while `kl_weight < 1.0`. Pass explicit `scheduler_kwargs` or `scheduler="fifo"` to override (setting `grace_period < kl_warmup` or `grace_period >= max_t` also warns).

```{tip}
`rna_ambient_profile` (from {func}`~hdprovi.estimate_rna_ambient` or {func}`~hdprovi.estimate_rna_ambient_per_sample`) and `MuData` objects registered via `HDProVI.setup_mudata()` work identically in `run_autotune()`.
```

## Next steps

- **[How the ambient-isotype model works](../ambient_isotype.md):** Conceptual overview, noise decomposition outputs, and interval calibration.
- **[PBMC cohort walkthrough](pbmc_showcase.md):** Audit your selected fit with `run_diagnostics()` and `get_decontamination_diff()`.
