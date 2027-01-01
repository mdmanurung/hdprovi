# Hyperparameter tuning

In this guide, we show how to tune HDProVI hyperparameters, including latent dimensions (`n_latent`, `n_latent_u`), learning rate, and batch size, using {func}`~hdprovi.run_autotune` with Ray Tune.

Unlike generic `scvi.autotune` calls, {func}`~hdprovi.run_autotune` automatically forwards HDProVI's physical priors and panel masks (`protein_noise_model`, `ambient_profile`, `rna_ambient_profile`, `isotype_names`, and `measured_proteins_by_sample`) to every Ray worker for both `AnnData` and `MuData` inputs. It also prevents premature ASHA pruning of trials during KL warm-up.

## Prerequisites and Ray setup

First, install the optional `autotune` extra (see [Installation](../installation.md)), which bundles `ray[tune]`, `hyperopt`, `scib-metrics`, and `muon` for `MuData` tuning.

Register your `AnnData` object with `HDProVI.setup_anndata()` (or a `MuData` object with `HDProVI.setup_mudata()`) before launching Ray:

```python
import ray
from ray import tune
from hdprovi import HDProVI, run_autotune

HDProVI.setup_anndata(
    adata,
    layer="counts",
    protein_expression_obsm_key="protein",
    sample_key="donor",
    batch_key="batch",
)
```

```{warning}
On shared workstations or HPC compute nodes, always initialize Ray with an explicit CPU budget (`ray.init(num_cpus=..., ignore_reinit_error=True, include_dashboard=False)`) before calling `run_autotune()`. Without a cap, Ray attempts to claim every core on the node and can stall at startup.
```

## Tunable defaults

Core protein-noise and regularization constants (`fore_scale_min_margin`, `outlier_bg_prob`, hierarchical efficiency priors, and modality dropout) are locked internally to prevent collapse. Focus sweeps on the public model and training parameters below:

| Parameter | Default | Role |
| --- | --- | --- |
| `n_latent`, `n_latent_u`, `n_latent_sample` | `30`, `10`, `16` | Dimensions of donor-aware `z`, cell-state `u`, and sample embedding |
| `max_epochs`, `n_epochs_kl_warmup` | `150`, `100` | Training duration and linear KL warm-up schedule |
| `batch_size`, `lr` | `256`, `2e-3` | Minibatch size and Adam learning rate |

## Running a hyperparameter sweep

Next, we define a `search_space` with separate `model_params` and `train_params` entries, pass our ambient profiles and panel controls, and run the sweep inside a `try / finally` block so Ray shuts down cleanly:

```python
ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
try:
    experiment = run_autotune(
        adata,
        metrics="elbo_validation",
        mode="min",
        search_space={
            "model_params": {
                "sample_key": "donor",
                "n_latent": tune.choice([16, 30]),
                "n_latent_u": tune.choice([8, 10]),
            },
            "train_params": {
                "max_epochs": 150,
                "batch_size": 128,
            },
        },
        num_samples=4,
        protein_noise_model="ambient_isotype",
        ambient_profile=ambient,
        rna_ambient_profile=rna_ambient,  # optional, for ambient RNA removal
        isotype_names=isotype_names,
        measured_proteins_by_sample=measured_by_donor,  # optional, for partial-panel cohorts
        resources={"cpu": 2, "gpu": 0},
        ignore_reinit_error=True,
    )
finally:
    ray.shutdown()
```

## Inspecting results and selecting a configuration

After the sweep completes, inspect the Ray Tune `result_grid` to evaluate validation ELBO alongside the automatically logged donor-residual collapse metrics (`residual_active_units_validation` and `residual_share_validation`), then refit the model with the best non-collapsed configuration:

```python
results_df = experiment.result_grid.get_dataframe()
cols = [
    "elbo_validation",
    "residual_active_units_validation",
    "residual_share_validation",
    "config/model_params/n_latent",
    "config/model_params/n_latent_u",
]
print(results_df[[c for c in cols if c in results_df.columns]].sort_values("elbo_validation"))

best = experiment.result_grid.get_best_result(metric="elbo_validation", mode="min")
best_model_params = best.config["model_params"]
```

Reject any low-ELBO trial whose `residual_active_units_validation` drops to `0` or whose `residual_share_validation` collapses near zero, because this indicates that donor variation was discarded from `z`.

## Understanding collapse monitoring and ASHA warm-up safety

HDProVI adds two safeguards tailored to hierarchical VAEs with KL warm-up:

- **Automatic donor-residual collapse tracking:** Whenever the primary `metrics` target the validation or training stage (using either suffix names such as `"elbo_validation"` or prefix names such as `"validation_loss"`), `run_autotune()` automatically appends `residual_active_units_<stage>` and `residual_share_<stage>`. You can then verify that donor residuals `eps` did not collapse in top-scoring trials.
- **ASHA scheduling aligned to KL warm-up:** Under the default `scheduler="asha"`, if `scheduler_kwargs` omits `grace_period`, `run_autotune()` warns and sets `grace_period` and `max_t` defaults aligned with the KL warm-up schedule so promising trials are not stopped while `kl_weight < 1.0`. Pass explicit `scheduler_kwargs` or `scheduler="fifo"` to override this behavior; setting `grace_period < kl_warmup` or `grace_period >= max_t` also emits a warning.

```{tip}
Both `rna_ambient_profile` (estimated with {func}`~hdprovi.estimate_rna_ambient` or {func}`~hdprovi.estimate_rna_ambient_per_sample`) and `MuData` objects registered via `HDProVI.setup_mudata()` work identically in `run_autotune()`.
```

## Next steps

- **[How the ambient-isotype model works](../ambient_isotype.md):** Read the equations and locked architectural priors behind the protein likelihood.
- **[PBMC cohort showcase](pbmc_showcase.md):** Audit your selected fit with `run_diagnostics()` and `get_decontamination_diff()`.
